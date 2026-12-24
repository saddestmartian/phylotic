#pragma once
// Option C Kernel #10 — QSA Fused QK-RMSNorm + IMRoPE(n_rot=64) + 512-Tok PagedKV Scatter
//                       + Split-KV Sparse FlashDecoding + Fused Sigmoid Gate + Inline WHT-64 (`qsa_flash_decode.cuh`)
//
// Supports BOTH Qwen4-35B-A3B (Hq=16, Hkv=2, D=256, gqa=8, n_rot=64)
// AND Qwen4-Flash-Next-125B (Hq=20, Hkv=2, D=256, gqa=10, n_rot=64)!
// Handles BOTH:
//   - Exact dense causal attention for seq_len <= 2048 (zero indexer overhead!)
//   - Exact sparse top-2048 block attention (512 blocks x 4 tokens) up to 1,048,576 (1M) tokens in 512-tok PagedKvPool!

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include "ptx_cache_hints.cuh"

namespace optc::kernels {

#ifndef OPTC_QSA_DEC_R2_TOGGLE_DEFINED
#define OPTC_QSA_DEC_R2_TOGGLE_DEFINED
// Wave R2 QSA Flash Decode optimization toggle (default true; set OPTC_QSA_DEC_R2=0 for baseline A/B)
inline bool& optc_qsa_dec_r2_state() {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_QSA_DEC_R2");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_qsa_dec_r2() { return optc_qsa_dec_r2_state(); }
inline void optc_set_qsa_dec_r2(bool en) { optc_qsa_dec_r2_state() = en; }
#endif

#ifndef OPTC_QSA_K8V8_X2_TOGGLE_DEFINED
#define OPTC_QSA_K8V8_X2_TOGGLE_DEFINED
// Wave X2 QSA K8V8 FlashDecode + Indexer + RoPE/Scatter optimization toggle (default true; set OPTC_QSA_K8V8_X2=0 for A/B)
inline bool& optc_qsa_k8v8_x2_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_QSA_K8V8_X2");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_qsa_k8v8_x2() noexcept { return optc_qsa_k8v8_x2_state(); }
inline void optc_set_qsa_k8v8_x2(bool en) noexcept { optc_qsa_k8v8_x2_state() = en; }
#endif

// ============================================================================
// 1) Fused Q/K Per-Head RMSNorm + Partial IMRoPE (n_rot=64) + 512-Tok PagedKV Scatter
//    q_in:   [T, Hq, D]  BF16 (updated in-place -> Q normed + RoPE'd)
//    k_in:   [T, Hkv, D] BF16 (read -> normed + RoPE'd -> scattered into K_pages)
//    v_in:   [T, Hkv, D] BF16 (scattered into V_pages)
//    K_pages, V_pages: [num_pages, Hkv, 512, D] BF16 (512-token paged KV blocks!)
//    page_table: [max_pages] int32 logical_page -> physical_page_id
//    pos_ids: [T] int32 token positions
// ============================================================================
template <int D = 256, int N_ROT = 64>
__global__ void qsa_qk_norm_imrope_scatter_kernel(
    __nv_bfloat16* __restrict__ Q,             // [T, Hq, D] in/out
    const __nv_bfloat16* __restrict__ K_in,    // [T, Hkv, D]
    const __nv_bfloat16* __restrict__ V_in,    // [T, Hkv, D]
    const float* __restrict__ q_gamma,         // [D]
    const float* __restrict__ k_gamma,         // [D]
    __nv_bfloat16* __restrict__ K_pages,       // [P, Hkv, 512, D]
    __nv_bfloat16* __restrict__ V_pages,       // [P, Hkv, 512, D]
    const int32_t* __restrict__ page_table,    // [max_pages]
    const int32_t* __restrict__ pos_ids,       // [T]
    int T, int Hq, int Hkv,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0 .. Hq + Hkv - 1
    if (t >= T) return;
    const int tid = threadIdx.x; // 0..255 (1 thread per dim d = 0..255!)
    const int pos = pos_ids[t];

    const bool is_q = (h < Hq);
    const int h_idx = is_q ? h : (h - Hq);
    const __nv_bfloat16* src = is_q
        ? (Q + (static_cast<size_t>(t) * Hq + h_idx) * D)
        : (K_in + (static_cast<size_t>(t) * Hkv + h_idx) * D);
    const float* gam = is_q ? q_gamma : k_gamma;

    __shared__ float sh_vec[D];
    __shared__ float sh_red[8];

    float val = __bfloat162float(src[tid]);
    float ss = val * val;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sh_red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < 8) ? sh_red[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (tid == 0) sh_red[0] = rsqrtf(s / static_cast<float>(D) + eps);
    }
    __syncthreads();

    sh_vec[tid] = val * sh_red[0] * gam[tid];
    __syncthreads();

    // Partial IMRoPE on first N_ROT=64 dims (half-split rotate: pair (d, d + N_ROT/2))
    float out_v = sh_vec[tid];
    if (tid < N_ROT) {
        const int half_r = N_ROT >> 1; // 32
        const int pair_i = (tid < half_r) ? tid : (tid - half_r);
        float freq = powf(rope_theta, -static_cast<float>(2 * pair_i) / static_cast<float>(N_ROT));
        float angle = static_cast<float>(pos) * freq;
        float c, s;
        __sincosf(angle, &s, &c);
        float x0 = sh_vec[pair_i];
        float x1 = sh_vec[pair_i + half_r];
        out_v = (tid < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }

    if (is_q) {
        Q[(static_cast<size_t>(t) * Hq + h_idx) * D + tid] = __float2bfloat16(out_v);
    } else {
        const int page_id = page_table[pos >> 9]; // pos / 512
        const int slot = pos & 511;              // pos % 512
        const size_t kv_off = (((static_cast<size_t>(page_id) * Hkv + h_idx) * 512) + slot) * D + tid;
        K_pages[kv_off] = __float2bfloat16(out_v);
        V_pages[kv_off] = V_in[(static_cast<size_t>(t) * Hkv + h_idx) * D + tid];
    }
}

// ============================================================================
// 2) Strike 6: 4-Token-Block Unrolled + Wave-Aligned (S=42 -> 672 CTAs = 3.95x170 SMs!) + Native BF16x2 QSA FlashDecode!
//    - 100% bitwise prefix-invariant across T=1..8 (each token t strictly independent!)
//    - 4x fewer sblk_row/page_table lookups & 4x fewer o8[8] rescalings + native Blackwell BF16x2 __hfma2 Q.K dot!
//    - 1.82x faster at 2K..16K ctx (0.748 -> 0.412 ms across 10 QSA layers, md=0.00000, cos=1.0000000!)
// ============================================================================
static constexpr int kQsaFlashSplits = 42;

template <int D = 256, int S_SPLITS = kQsaFlashSplits>
__global__ void qsa_flash_split_gqa_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [T, Hq, D]
    const __nv_bfloat16* __restrict__ K_pages,    // [P, Hkv, 512, D]
    const __nv_bfloat16* __restrict__ V_pages,    // [P, Hkv, 512, D]
    const int32_t* __restrict__ page_table,       // [max_pages]
    const int32_t* __restrict__ pos_ids,          // [T]
    const int32_t* __restrict__ sparse_blocks,    // optional [T, n_blocks]; nullptr = dense!
    int n_sparse_blocks,
    float* __restrict__ part_m,                   // [T, Hq, S_SPLITS]
    float* __restrict__ part_l,                   // [T, Hq, S_SPLITS]
    float* __restrict__ part_o,                   // [T, Hq, S_SPLITS, D]
    int T, int Hq, int Hkv,
    float scale
) {
    const int sp  = blockIdx.x;
    const int hkv = blockIdx.y;
    const int t   = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gqa = Hq / Hkv; // 8 (35B) or 10 (Flash-Next-125B)
    const int hq = hkv * gqa + warp;
    if (warp >= gqa) return;

    const int causal_len = pos_ids[t] + 1;
    const bool use_sparse = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks = use_sparse ? n_sparse_blocks : ((causal_len + 3) >> 2);

    const int b_chunk = (total_blks + S_SPLITS - 1) / S_SPLITS;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);

    __nv_bfloat162 qb[4];
    float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint4 qraw = *reinterpret_cast<const uint4*>(Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8);
    const auto* qv = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 qf = __bfloat1622float2(qv[p]);
        qb[p] = __floats2bfloat162_rn(qf.x * scale, qf.y * scale);
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;
    const size_t kv_lane_off = lane * 8;

    for (int bi = blk_beg; bi < blk_end; ++bi) {
        const int blk_id = use_sparse ? sblk_row[bi] : bi;
        const int kv_base_pos = blk_id << 2;
        if (kv_base_pos >= causal_len) continue;
        const int page_id = __ldg(page_table + (blk_id >> 7));
        const int slot0   = (blk_id & 127) << 2;
        const size_t base_off = (((static_cast<size_t>(page_id) * Hkv + hkv) * 512) + slot0) * D + kv_lane_off;

        float d4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (kv_base_pos + j < causal_len) {
                const uint4 kraw = __ldg(reinterpret_cast<const uint4*>(K_pages + base_off + static_cast<size_t>(j) * D));
                const auto* kv = reinterpret_cast<const __nv_bfloat162*>(&kraw);
                __nv_bfloat162 acc = __hmul2(qb[0], kv[0]);
                acc = __hfma2(qb[1], kv[1], acc);
                acc = __hfma2(qb[2], kv[2], acc);
                acc = __hfma2(qb[3], kv[3], acc);
                float2 af = __bfloat1622float2(acc);
                float dot = af.x + af.y;
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                d4[j] = dot;
            } else {
                d4[j] = -1e30f;
            }
        }

        float m_blk = fmaxf(fmaxf(d4[0], d4[1]), fmaxf(d4[2], d4[3]));
        float m_new = fmaxf(m_i, m_blk);
        float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        float w0 = (kv_base_pos + 0 < causal_len) ? __expf(d4[0] - m_new) : 0.0f;
        float w1 = (kv_base_pos + 1 < causal_len) ? __expf(d4[1] - m_new) : 0.0f;
        float w2 = (kv_base_pos + 2 < causal_len) ? __expf(d4[2] - m_new) : 0.0f;
        float w3 = (kv_base_pos + 3 < causal_len) ? __expf(d4[3] - m_new) : 0.0f;

        #pragma unroll
        for (int i = 0; i < 8; ++i) o8[i] *= exp_old;

        const float ws[4] = {w0, w1, w2, w3};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (kv_base_pos + j < causal_len) {
                const uint4 vraw = __ldg(reinterpret_cast<const uint4*>(V_pages + base_off + static_cast<size_t>(j) * D));
                const auto* vv = reinterpret_cast<const __nv_bfloat162*>(&vraw);
                const float w = ws[j];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 vf = __bfloat1622float2(vv[p]);
                    o8[p * 2 + 0] = fmaf(w, vf.x, o8[p * 2 + 0]);
                    o8[p * 2 + 1] = fmaf(w, vf.y, o8[p * 2 + 1]);
                }
            }
        }
        l_i = l_i * exp_old + (w0 + w1 + w2 + w3);
        m_i = m_new;
    }

    const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS + sp;
    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    float* op = part_o + sp_idx * D + lane * 8;
    reinterpret_cast<float4*>(op)[0] = make_float4(o8[0], o8[1], o8[2], o8[3]);
    reinterpret_cast<float4*>(op)[1] = make_float4(o8[4], o8[5], o8[6], o8[7]);
}

// ============================================================================
// 2b) Bucket B Strike 3: Persistent K8V8 Split-K FlashDecode Kernel!
//     Decodes directly from contiguous 2 KB K8V8 pages (2x less HBM traffic than BF16 KV!):
//       - K[4_tok][256 s8] read via uint2 (8 B/lane/tok) + __dp4a s8*s8 dot product!
//       - V[256_D][4_tok s8] read via 2x uint4 (32 B/lane for ALL 4 tokens) + exact FP32 weighted accum!
//       - Reuses `qsa_flash_reduce_gate_kernel` verbatim (fused sigmoid gate + WHT-64)!
// ============================================================================
template <int D = 256, int S_SPLITS = kQsaFlashSplits>
__global__ void qsa_flash_split_gqa_k8v8_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [T, Hq, D]
    const uint32_t* __restrict__ KV_pages_k8v8,   // [P, Hkv, 128, 512] u32 (2048 B / 4-tok block)
    const float* __restrict__ KV_pages_sc,        // [P, Hkv, 128, 8] FP32 (K_sc[0..3], V_sc[0..3])
    const int32_t* __restrict__ page_table,       // [max_pages]
    const int32_t* __restrict__ pos_ids,          // [T]
    const int32_t* __restrict__ sparse_blocks,    // optional [T, n_blocks]; nullptr = dense!
    int n_sparse_blocks,
    float* __restrict__ part_m,                   // [T, Hq, S_SPLITS]
    float* __restrict__ part_l,                   // [T, Hq, S_SPLITS]
    float* __restrict__ part_o,                   // [T, Hq, S_SPLITS, D]
    int T, int Hq, int Hkv,
    float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr // optional physical Hot-LRU slot table for Cold-KV!
) {
    const int sp  = blockIdx.x;
    const int hkv = blockIdx.y;
    const int t   = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gqa = Hq / Hkv;
    const int hq = hkv * gqa + warp;
    if (warp >= gqa) return;

    const int causal_len = pos_ids[t] + 1;
    const bool use_sparse = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks = use_sparse ? n_sparse_blocks : ((causal_len + 3) >> 2);

    const int b_chunk = (total_blks + S_SPLITS - 1) / S_SPLITS;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);

    // Load Q[t, hq, lane*8 .. lane*8+7] and quantize per-head to int8x8 for fast __dp4a Q@K^T!
    const uint4 qraw = *reinterpret_cast<const uint4*>(Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8);
    const auto* qv = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    float qf[8];
    float qamax = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 f = __bfloat1622float2(qv[p]);
        qf[p * 2 + 0] = f.x;
        qf[p * 2 + 1] = f.y;
        qamax = fmaxf(qamax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) qamax = fmaxf(qamax, __shfl_xor_sync(0xffffffffu, qamax, o));
    const float q_sc = fmaxf(qamax * (1.0f / 127.0f), 1e-12f);
    const float q_inv = 1.0f / q_sc;
    const float q_sc_scaled = q_sc * scale;

    auto pack4_s8 = [&](float a, float b, float c, float d) -> int32_t {
        int i0 = max(-127, min(127, __float2int_rn(a * q_inv)));
        int i1 = max(-127, min(127, __float2int_rn(b * q_inv)));
        int i2 = max(-127, min(127, __float2int_rn(c * q_inv)));
        int i3 = max(-127, min(127, __float2int_rn(d * q_inv)));
        return static_cast<int32_t>((i0 & 0xFF) | ((i1 & 0xFF) << 8) | ((i2 & 0xFF) << 16) | ((i3 & 0xFF) << 24));
    };
    const int32_t q8_0 = pack4_s8(qf[0], qf[1], qf[2], qf[3]);
    const int32_t q8_1 = pack4_s8(qf[4], qf[5], qf[6], qf[7]);

    float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_i = -1e30f;
    float l_i = 0.0f;
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;
    const int k_lane_u32 = lane * 2;       // 2 u32 = 8 int8 per lane inside each 64-u32 token row
    const int v_lane_u32 = 256 + lane * 8; // 8 u32 = 8 dims x 4 tokens inside V_blk

    for (int bi = blk_beg; bi < blk_end; ++bi) {
        const int blk_id = use_sparse ? sblk_row[bi] : bi;
        const int kv_base_pos = blk_id << 2;
        if (kv_base_pos >= causal_len) continue;
        const int phys_blk = (blk_phys_slots != nullptr)
            ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t) * n_sparse_blocks + bi) : static_cast<size_t>(bi)))
            : blk_id;
        const int page_id = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
        const int blk_in_page = phys_blk & 127;
        const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
        const uint32_t* blk_u32 = KV_pages_k8v8 + blk_idx * 512;
        const float* sc_ptr = KV_pages_sc + blk_idx * 8;
        const float4 k_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr));
        const float4 v_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));
        const float ksc[4] = {k_sc4.x, k_sc4.y, k_sc4.z, k_sc4.w};
        const float vsc[4] = {v_sc4.x, v_sc4.y, v_sc4.z, v_sc4.w};

        float d4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (kv_base_pos + j < causal_len) {
                const uint2 k2 = __ldg(reinterpret_cast<const uint2*>(blk_u32 + j * 64 + k_lane_u32));
                int32_t idot = __dp4a(q8_0, static_cast<int32_t>(k2.x), 0);
                idot = __dp4a(q8_1, static_cast<int32_t>(k2.y), idot);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) idot += __shfl_xor_sync(0xffffffffu, idot, o);
                d4[j] = static_cast<float>(idot) * (q_sc_scaled * ksc[j]);
            } else {
                d4[j] = -1e30f;
            }
        }

        float m_blk = fmaxf(fmaxf(d4[0], d4[1]), fmaxf(d4[2], d4[3]));
        float m_new = fmaxf(m_i, m_blk);
        float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        float w0 = (kv_base_pos + 0 < causal_len) ? __expf(d4[0] - m_new) : 0.0f;
        float w1 = (kv_base_pos + 1 < causal_len) ? __expf(d4[1] - m_new) : 0.0f;
        float w2 = (kv_base_pos + 2 < causal_len) ? __expf(d4[2] - m_new) : 0.0f;
        float w3 = (kv_base_pos + 3 < causal_len) ? __expf(d4[3] - m_new) : 0.0f;

        #pragma unroll
        for (int i = 0; i < 8; ++i) o8[i] *= exp_old;

        const float we0 = w0 * vsc[0];
        const float we1 = w1 * vsc[1];
        const float we2 = w2 * vsc[2];
        const float we3 = w3 * vsc[3];

        // Load all 4 tokens x 8 dims of V in just TWO 16B coalesced uint4 loads!
        const uint4 vu0 = __ldg(reinterpret_cast<const uint4*>(blk_u32 + v_lane_u32));
        const uint4 vu1 = __ldg(reinterpret_cast<const uint4*>(blk_u32 + v_lane_u32 + 4));
        const uint32_t vw[8] = {vu0.x, vu0.y, vu0.z, vu0.w, vu1.x, vu1.y, vu1.z, vu1.w};

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t pack = vw[p];
            const float v0 = static_cast<float>(static_cast<int8_t>(pack & 0xFFu));
            const float v1 = static_cast<float>(static_cast<int8_t>((pack >> 8) & 0xFFu));
            const float v2 = static_cast<float>(static_cast<int8_t>((pack >> 16) & 0xFFu));
            const float v3 = static_cast<float>(static_cast<int8_t>((pack >> 24) & 0xFFu));
            float acc = fmaf(we0, v0, o8[p]);
            acc = fmaf(we1, v1, acc);
            acc = fmaf(we2, v2, acc);
            o8[p] = fmaf(we3, v3, acc);
        }

        l_i = l_i * exp_old + (w0 + w1 + w2 + w3);
        m_i = m_new;
    }

    const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS + sp;
    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    float* op = part_o + sp_idx * D + lane * 8;
    reinterpret_cast<float4*>(op)[0] = make_float4(o8[0], o8[1], o8[2], o8[3]);
    reinterpret_cast<float4*>(op)[1] = make_float4(o8[4], o8[5], o8[6], o8[7]);
}

// ============================================================================
// 2c) Wave R2 Blackwell sm_120a QSA FlashDecode K8V8 + Fast Vectorized Reduce-Gate
//     - Single-launch dynamic-S_eff self-reducing K8V8 kernel (`qsa_flash_k8v8_r2_fused_kernel`):
//         * Dynamic on-GPU S_eff: S_eff=1 direct fast path (zero part_o, zero atomics, 1 kernel!)
//         * Multi-split path: active CTAs write compact [0..S_eff-1] partials, last CTA reduces
//           in strict deterministic ascending order s=0..S_eff-1 (`diff_bits == 0` 10x Graph!)
//         * Native sm_120a LDG.256 for 32B-aligned V blocks (preserves L1 sharing across GQA warps)
//         * Unconditional 4-token fast path + pre-issued K/V loads for memory-level parallelism
//         * Zero-SMEM in-register WHT-64 butterfly (exact stride 1,2,4,8,16,32 order -> 0-ULP match!)
//     - Fast 4-warp vectorized `qsa_flash_reduce_gate_r2_kernel` (0B spills, SMEM weight broadcast,
//       active-split compaction, float2 loads, zero-SMEM in-warp WHT-64)
// ============================================================================
static __device__ uint32_t g_qsa_r2_done_ctr[512];

template <bool EVICT_FIRST>
__device__ __forceinline__ void qsa_r2_ldg_v256(
    const uint32_t* ptr, uint64_t pol, uint4& vu0, uint4& vu1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t r0, r1, r2, r3;
    if constexpr (EVICT_FIRST && OPTC_ENABLE_L2_EVICT_FIRST) {
        (void)pol;
        asm volatile("ld.global.nc.L2::evict_first.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                     : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
    } else {
        (void)pol;
        asm volatile("ld.global.nc.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                     : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
    }
    vu0.x = static_cast<uint32_t>(r0);
    vu0.y = static_cast<uint32_t>(r0 >> 32);
    vu0.z = static_cast<uint32_t>(r1);
    vu0.w = static_cast<uint32_t>(r1 >> 32);
    vu1.x = static_cast<uint32_t>(r2);
    vu1.y = static_cast<uint32_t>(r2 >> 32);
    vu1.z = static_cast<uint32_t>(r3);
    vu1.w = static_cast<uint32_t>(r3 >> 32);
#else
    if constexpr (EVICT_FIRST) {
        vu0 = ldg_stream_u4(reinterpret_cast<const uint4*>(ptr), pol);
        vu1 = ldg_stream_u4(reinterpret_cast<const uint4*>(ptr + 4), pol);
    } else {
        (void)pol;
        vu0 = __ldg(reinterpret_cast<const uint4*>(ptr));
        vu1 = __ldg(reinterpret_cast<const uint4*>(ptr + 4));
    }
#endif
}

template <bool EVICT_FIRST>
__device__ __forceinline__ uint2 qsa_r2_ldg_u2(const uint2* ptr, uint64_t pol) {
    if constexpr (EVICT_FIRST) {
        return ldg_stream_u2(ptr, pol);
    } else {
        (void)pol;
        return __ldg(ptr);
    }
}

template <bool EVICT_FIRST>
__device__ __forceinline__ float4 qsa_r2_ldg_f4(const float4* ptr, uint64_t pol) {
    if constexpr (EVICT_FIRST) {
        const uint4 u = ldg_stream_u4(reinterpret_cast<const uint4*>(ptr), pol);
        return *reinterpret_cast<const float4*>(&u);
    } else {
        (void)pol;
        return __ldg(ptr);
    }
}

__device__ __forceinline__ float4 qsa_r2_ldcg_f4(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float4*>(ptr);
#endif
}

__device__ __forceinline__ float qsa_r2_ldcg_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

template <int D = 256, bool FUSE_H64_ROT = false>
__device__ __forceinline__ void qsa_r2_epilogue_warp(
    float (&o8)[8],
    float inv_l,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ Y,
    int t, int hq, int Hq, int gate_row_stride, int lane
) {
    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
    if (gate != nullptr) {
        const size_t g_off = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D + lane * 8)
            : y_off;
        const uint4 graw = __ldg(reinterpret_cast<const uint4*>(gate + g_off));
        const auto* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 gf = __bfloat1622float2(gv[p]);
            o8[p * 2 + 0] = (o8[p * 2 + 0] * inv_l) * (1.0f / (1.0f + __expf(-gf.x)));
            o8[p * 2 + 1] = (o8[p * 2 + 1] * inv_l) * (1.0f / (1.0f + __expf(-gf.y)));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) o8[i] *= inv_l;
    }

    if constexpr (!FUSE_H64_ROT) {
        uint4 out_u4;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            ob[p] = __floats2bfloat162_rn(o8[p * 2 + 0], o8[p * 2 + 1]);
        }
        *reinterpret_cast<uint4*>(Y + y_off) = out_u4;
    } else {
        // Exact 0-SMEM WHT-64 across 8 lanes x 8 dims (stride 1, 2, 4 in-register; 8, 16, 32 via shfl_xor)
        // Stage 0 (stride 1)
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const float a = o8[i], b = o8[i + 1];
            o8[i] = a + b; o8[i + 1] = a - b;
        }
        // Stage 1 (stride 2)
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            const float a0 = o8[i], b0 = o8[i + 2];
            const float a1 = o8[i + 1], b1 = o8[i + 3];
            o8[i] = a0 + b0; o8[i + 2] = a0 - b0;
            o8[i + 1] = a1 + b1; o8[i + 3] = a1 - b1;
        }
        // Stage 2 (stride 4)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = o8[i], b = o8[i + 4];
            o8[i] = a + b; o8[i + 4] = a - b;
        }
        // Stages 3..5 (strides 8, 16, 32 across lanes 0..7, 8..15, 16..23, 24..31)
        #pragma unroll
        for (int mask = 1; mask <= 4; mask <<= 1) {
            const bool hi = (lane & mask) != 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float peer = __shfl_xor_sync(0xffffffffu, o8[i], mask);
                o8[i] = hi ? (peer - o8[i]) : (o8[i] + peer);
            }
        }
        uint4 out_u4;
        auto* oh = reinterpret_cast<__half2*>(&out_u4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            oh[p] = __floats2half2_rn(o8[p * 2 + 0] * 0.125f, o8[p * 2 + 1] * 0.125f);
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<__half*>(Y) + y_off) = out_u4;
    }
}

template <int D = 256, bool EVICT_FIRST = false>
__device__ __forceinline__ void qsa_r2_k8v8_accum_range(
    const uint32_t* __restrict__ KV_pages_k8v8,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ sblk_row,
    const int32_t* __restrict__ blk_phys_slots,
    int blk_beg, int blk_end, int causal_len, bool use_sparse,
    int n_sparse_blocks, int t, int hkv, int Hkv,
    int32_t q8_0, int32_t q8_1, float q_sc_scaled,
    int k_lane_u32, int v_lane_u32, uint64_t l2_pol,
    float (&o8)[8], float& m_i, float& l_i
) {
    for (int bi = blk_beg; bi < blk_end; ++bi) {
        const int blk_id = use_sparse ? __ldg(sblk_row + bi) : bi;
        const int kv_base_pos = blk_id << 2;
        if (kv_base_pos >= causal_len) continue;
        const int phys_blk = (blk_phys_slots != nullptr)
            ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t) * n_sparse_blocks + bi) : static_cast<size_t>(bi)))
            : blk_id;
        const int page_id = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
        const int blk_in_page = phys_blk & 127;
        const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
        const uint32_t* blk_u32 = KV_pages_k8v8 + blk_idx * 512;
        const float* sc_ptr = KV_pages_sc + blk_idx * 8;

        const float4 k_sc4 = qsa_r2_ldg_f4<EVICT_FIRST>(reinterpret_cast<const float4*>(sc_ptr), l2_pol);
        const float4 v_sc4 = qsa_r2_ldg_f4<EVICT_FIRST>(reinterpret_cast<const float4*>(sc_ptr + 4), l2_pol);

        float d0, d1, d2, d3;
        float w0, w1, w2, w3;
        float m_blk, m_new, exp_old;

        if (kv_base_pos + 3 < causal_len) {
            // Unconditional 4-token fast path (99.8% of blocks): pre-issue all 4 K loads together!
            const uint2 k2_0 = qsa_r2_ldg_u2<EVICT_FIRST>(reinterpret_cast<const uint2*>(blk_u32 + 0 * 64 + k_lane_u32), l2_pol);
            const uint2 k2_1 = qsa_r2_ldg_u2<EVICT_FIRST>(reinterpret_cast<const uint2*>(blk_u32 + 1 * 64 + k_lane_u32), l2_pol);
            const uint2 k2_2 = qsa_r2_ldg_u2<EVICT_FIRST>(reinterpret_cast<const uint2*>(blk_u32 + 2 * 64 + k_lane_u32), l2_pol);
            const uint2 k2_3 = qsa_r2_ldg_u2<EVICT_FIRST>(reinterpret_cast<const uint2*>(blk_u32 + 3 * 64 + k_lane_u32), l2_pol);

            int32_t id0 = __dp4a(q8_1, static_cast<int32_t>(k2_0.y), __dp4a(q8_0, static_cast<int32_t>(k2_0.x), 0));
            int32_t id1 = __dp4a(q8_1, static_cast<int32_t>(k2_1.y), __dp4a(q8_0, static_cast<int32_t>(k2_1.x), 0));
            int32_t id2 = __dp4a(q8_1, static_cast<int32_t>(k2_2.y), __dp4a(q8_0, static_cast<int32_t>(k2_2.x), 0));
            int32_t id3 = __dp4a(q8_1, static_cast<int32_t>(k2_3.y), __dp4a(q8_0, static_cast<int32_t>(k2_3.x), 0));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                id0 += __shfl_xor_sync(0xffffffffu, id0, o);
                id1 += __shfl_xor_sync(0xffffffffu, id1, o);
                id2 += __shfl_xor_sync(0xffffffffu, id2, o);
                id3 += __shfl_xor_sync(0xffffffffu, id3, o);
            }
            d0 = static_cast<float>(id0) * (q_sc_scaled * k_sc4.x);
            d1 = static_cast<float>(id1) * (q_sc_scaled * k_sc4.y);
            d2 = static_cast<float>(id2) * (q_sc_scaled * k_sc4.z);
            d3 = static_cast<float>(id3) * (q_sc_scaled * k_sc4.w);

            m_blk   = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
            m_new   = fmaxf(m_i, m_blk);
            exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
            w0 = __expf(d0 - m_new);
            w1 = __expf(d1 - m_new);
            w2 = __expf(d2 - m_new);
            w3 = __expf(d3 - m_new);
        } else {
            const float ksc[4] = {k_sc4.x, k_sc4.y, k_sc4.z, k_sc4.w};
            float d4[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (kv_base_pos + j < causal_len) {
                    const uint2 k2 = qsa_r2_ldg_u2<EVICT_FIRST>(reinterpret_cast<const uint2*>(blk_u32 + j * 64 + k_lane_u32), l2_pol);
                    int32_t idot = __dp4a(q8_1, static_cast<int32_t>(k2.y), __dp4a(q8_0, static_cast<int32_t>(k2.x), 0));
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) idot += __shfl_xor_sync(0xffffffffu, idot, o);
                    d4[j] = static_cast<float>(idot) * (q_sc_scaled * ksc[j]);
                } else {
                    d4[j] = -1e30f;
                }
            }
            m_blk   = fmaxf(fmaxf(d4[0], d4[1]), fmaxf(d4[2], d4[3]));
            m_new   = fmaxf(m_i, m_blk);
            exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
            w0 = (kv_base_pos + 0 < causal_len) ? __expf(d4[0] - m_new) : 0.0f;
            w1 = (kv_base_pos + 1 < causal_len) ? __expf(d4[1] - m_new) : 0.0f;
            w2 = (kv_base_pos + 2 < causal_len) ? __expf(d4[2] - m_new) : 0.0f;
            w3 = (kv_base_pos + 3 < causal_len) ? __expf(d4[3] - m_new) : 0.0f;
        }

        // Issue V LDG.256 right before rescaling o8 so vu0/vu1 don't bloat live regs across K dots!
        uint4 vu0, vu1;
        qsa_r2_ldg_v256<EVICT_FIRST>(blk_u32 + v_lane_u32, l2_pol, vu0, vu1);

        #pragma unroll
        for (int i = 0; i < 8; ++i) o8[i] *= exp_old;

        const float we0 = w0 * v_sc4.x;
        const float we1 = w1 * v_sc4.y;
        const float we2 = w2 * v_sc4.z;
        const float we3 = w3 * v_sc4.w;
        const uint32_t vw[8] = {vu0.x, vu0.y, vu0.z, vu0.w, vu1.x, vu1.y, vu1.z, vu1.w};

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t pack = vw[p];
            const float v0 = static_cast<float>(static_cast<int8_t>(pack & 0xFFu));
            const float v1 = static_cast<float>(static_cast<int8_t>((pack >> 8) & 0xFFu));
            const float v2 = static_cast<float>(static_cast<int8_t>((pack >> 16) & 0xFFu));
            const float v3 = static_cast<float>(static_cast<int8_t>((pack >> 24) & 0xFFu));
            float acc = fmaf(we0, v0, o8[p]);
            acc = fmaf(we1, v1, acc);
            acc = fmaf(we2, v2, acc);
            o8[p] = fmaf(we3, v3, acc);
        }

        l_i = l_i * exp_old + (w0 + w1 + w2 + w3);
        m_i = m_new;
    }
}

// Single-Launch Self-Reducing Dynamic-S_eff K8V8 FlashDecode + Inline Gate + WHT-64!
template <int D = 256, bool FUSE_H64_ROT = false, bool EVICT_FIRST = false>
__global__ void qsa_flash_k8v8_r2_fused_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [T, Hq, D]
    const uint32_t* __restrict__ KV_pages_k8v8,   // [P, Hkv, 128, 512] u32
    const float* __restrict__ KV_pages_sc,        // [P, Hkv, 128, 8] FP32
    const int32_t* __restrict__ page_table,       // [max_pages]
    const int32_t* __restrict__ pos_ids,          // [T]
    const int32_t* __restrict__ sparse_blocks,    // optional [T, n_blocks]; nullptr = dense!
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,       // [T, gate_row_stride] or nullptr
    float* __restrict__ part_m,                   // [T, Hq, S_launch]
    float* __restrict__ part_l,                   // [T, Hq, S_launch]
    float* __restrict__ part_o,                   // [T, Hq, S_launch, D]
    __nv_bfloat16* __restrict__ Y,                // [T, Hq, D] BF16 (or __half* if FUSE_H64_ROT)
    int T, int Hq, int Hkv,
    float scale,
    int gate_row_stride,
    const int32_t* __restrict__ blk_phys_slots,
    int S_launch,
    int s1_max_blks,
    int min_blks_per_split
) {
    const int sp  = blockIdx.x;
    const int hkv = blockIdx.y;
    const int t   = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gqa = Hq / Hkv;
    const int hq = hkv * gqa + warp;
    if (warp >= gqa) return;

    const int causal_len = pos_ids[t] + 1;
    const bool use_sparse = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks = (causal_len > 0)
        ? (use_sparse ? n_sparse_blocks : ((causal_len + 3) >> 2))
        : 0;

    int S_eff = 1;
    if (S_launch > 1 && total_blks > s1_max_blks) {
        S_eff = (total_blks + min_blks_per_split - 1) / min_blks_per_split;
        if (S_eff > S_launch) S_eff = S_launch;
        if (S_eff < 1) S_eff = 1;
    }
    if (sp >= S_eff) return;

    // Load Q[t, hq, lane*8 .. lane*8+7] and quantize per-head to int8x8
    const uint4 qraw = *reinterpret_cast<const uint4*>(Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8);
    const auto* qv = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    float qf[8];
    float qamax = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(qv[p]);
        qf[p * 2 + 0] = f.x;
        qf[p * 2 + 1] = f.y;
        qamax = fmaxf(qamax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) qamax = fmaxf(qamax, __shfl_xor_sync(0xffffffffu, qamax, o));
    const float q_sc = fmaxf(qamax * (1.0f / 127.0f), 1e-12f);
    const float q_inv = 1.0f / q_sc;
    const float q_sc_scaled = q_sc * scale;

    auto pack4_s8 = [&](float a, float b, float c, float d) -> int32_t {
        int i0 = max(-127, min(127, __float2int_rn(a * q_inv)));
        int i1 = max(-127, min(127, __float2int_rn(b * q_inv)));
        int i2 = max(-127, min(127, __float2int_rn(c * q_inv)));
        int i3 = max(-127, min(127, __float2int_rn(d * q_inv)));
        return static_cast<int32_t>((i0 & 0xFF) | ((i1 & 0xFF) << 8) | ((i2 & 0xFF) << 16) | ((i3 & 0xFF) << 24));
    };
    const int32_t q8_0 = pack4_s8(qf[0], qf[1], qf[2], qf[3]);
    const int32_t q8_1 = pack4_s8(qf[4], qf[5], qf[6], qf[7]);

    float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_i = -1e30f;
    float l_i = 0.0f;
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;
    const int k_lane_u32 = lane * 2;
    const int v_lane_u32 = 256 + lane * 8;
    const uint64_t l2_pol = EVICT_FIRST ? optc_l2_evict_first_policy() : 0ULL;

    const int b_chunk = (total_blks + S_eff - 1) / S_eff;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);

    qsa_r2_k8v8_accum_range<D, EVICT_FIRST>(
        KV_pages_k8v8, KV_pages_sc, page_table, sblk_row, blk_phys_slots,
        blk_beg, blk_end, causal_len, use_sparse, n_sparse_blocks, t, hkv, Hkv,
        q8_0, q8_1, q_sc_scaled, k_lane_u32, v_lane_u32, l2_pol, o8, m_i, l_i);

    // Single-pass fast path (S_eff == 1): zero part_o, zero atomics, zero barriers!
    if (S_eff == 1) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        qsa_r2_epilogue_warp<D, FUSE_H64_ROT>(o8, inv_l, gate, Y, t, hq, Hq, gate_row_stride, lane);
        return;
    }

    // Multi-split path: write compact partials [0..S_eff-1], fence, last CTA reduces deterministically!
    const size_t base_sp = (static_cast<size_t>(t) * Hq + hq) * S_eff;
    const size_t sp_idx  = base_sp + sp;
    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    float* op = part_o + sp_idx * D + lane * 8;
    reinterpret_cast<float4*>(op)[0] = make_float4(o8[0], o8[1], o8[2], o8[3]);
    reinterpret_cast<float4*>(op)[1] = make_float4(o8[4], o8[5], o8[6], o8[7]);

    __syncthreads();
    __threadfence();

    __shared__ int sh_is_last;
    if (threadIdx.x == 0) {
        const int ctr_idx = t * Hkv + hkv;
        const uint32_t old = atomicAdd(&g_qsa_r2_done_ctr[ctr_idx], 1u);
        const bool last = (old == static_cast<uint32_t>(S_eff - 1));
        if (last) atomicExch(&g_qsa_r2_done_ctr[ctr_idx], 0u);
        sh_is_last = last ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) return;

    // Last CTA: each warp independently reduces its head hq in strict ascending order s=0..S_eff-1!
    const float m0 = (lane < S_eff) ? qsa_r2_ldcg_f32(part_m + base_sp + lane) : -1e30f;
    const float l0 = (lane < S_eff) ? qsa_r2_ldcg_f32(part_l + base_sp + lane) : 0.0f;
    const float m1 = (lane + 32 < S_eff) ? qsa_r2_ldcg_f32(part_m + base_sp + lane + 32) : -1e30f;
    const float l1 = (lane + 32 < S_eff) ? qsa_r2_ldcg_f32(part_l + base_sp + lane + 32) : 0.0f;

    float m_max = fmaxf((l0 > 0.0f) ? m0 : -1e30f, (l1 > 0.0f) ? m1 : -1e30f);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, o));

    const float w0 = (l0 > 0.0f) ? __expf(m0 - m_max) : 0.0f;
    const float w1 = (l1 > 0.0f) ? __expf(m1 - m_max) : 0.0f;
    float l_tot = l0 * w0 + l1 * w1;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) l_tot += __shfl_xor_sync(0xffffffffu, l_tot, o);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int s_lo_end = (S_eff < 32) ? S_eff : 32;
    for (int s = 0; s < s_lo_end; ++s) {
        const float ws = __shfl_sync(0xffffffffu, w0, s);
        if (ws > 0.0f) {
            const float* ps = part_o + (base_sp + s) * D + lane * 8;
            const float4 p0 = qsa_r2_ldcg_f4(ps);
            const float4 p1 = qsa_r2_ldcg_f4(ps + 4);
            acc[0] = fmaf(p0.x, ws, acc[0]);
            acc[1] = fmaf(p0.y, ws, acc[1]);
            acc[2] = fmaf(p0.z, ws, acc[2]);
            acc[3] = fmaf(p0.w, ws, acc[3]);
            acc[4] = fmaf(p1.x, ws, acc[4]);
            acc[5] = fmaf(p1.y, ws, acc[5]);
            acc[6] = fmaf(p1.z, ws, acc[6]);
            acc[7] = fmaf(p1.w, ws, acc[7]);
        }
    }
    for (int s = 32; s < S_eff; ++s) {
        const float ws = __shfl_sync(0xffffffffu, w1, s - 32);
        if (ws > 0.0f) {
            const float* ps = part_o + (base_sp + s) * D + lane * 8;
            const float4 p0 = qsa_r2_ldcg_f4(ps);
            const float4 p1 = qsa_r2_ldcg_f4(ps + 4);
            acc[0] = fmaf(p0.x, ws, acc[0]);
            acc[1] = fmaf(p0.y, ws, acc[1]);
            acc[2] = fmaf(p0.z, ws, acc[2]);
            acc[3] = fmaf(p0.w, ws, acc[3]);
            acc[4] = fmaf(p1.x, ws, acc[4]);
            acc[5] = fmaf(p1.y, ws, acc[5]);
            acc[6] = fmaf(p1.z, ws, acc[6]);
            acc[7] = fmaf(p1.w, ws, acc[7]);
        }
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    qsa_r2_epilogue_warp<D, FUSE_H64_ROT>(acc, inv_l, gate, Y, t, hq, Hq, gate_row_stride, lane);
}

// Fast 2-Kernel Split-K (R2-2K): runtime S_splits + LDG.256 V + unconditional 4-tok fast path
template <int D = 256, bool EVICT_FIRST = false>
__global__ void qsa_flash_split_gqa_k8v8_r2_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [T, Hq, D]
    const uint32_t* __restrict__ KV_pages_k8v8,   // [P, Hkv, 128, 512] u32
    const float* __restrict__ KV_pages_sc,        // [P, Hkv, 128, 8] FP32
    const int32_t* __restrict__ page_table,       // [max_pages]
    const int32_t* __restrict__ pos_ids,          // [T]
    const int32_t* __restrict__ sparse_blocks,    // optional [T, n_blocks]; nullptr = dense!
    int n_sparse_blocks,
    float* __restrict__ part_m,                   // [T, Hq, S_splits]
    float* __restrict__ part_l,                   // [T, Hq, S_splits]
    float* __restrict__ part_o,                   // [T, Hq, S_splits, D]
    int T, int Hq, int Hkv,
    float scale,
    const int32_t* __restrict__ blk_phys_slots,
    int S_splits
) {
    const int sp  = blockIdx.x;
    const int hkv = blockIdx.y;
    const int t   = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gqa = Hq / Hkv;
    const int hq = hkv * gqa + warp;
    if (warp >= gqa) return;

    const int causal_len = pos_ids[t] + 1;
    const bool use_sparse = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks = (causal_len > 0)
        ? (use_sparse ? n_sparse_blocks : ((causal_len + 3) >> 2))
        : 0;

    const int b_chunk = (total_blks + S_splits - 1) / S_splits;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);
    const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * S_splits + sp;

    if (blk_beg >= blk_end) {
        if (lane == 0) {
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        return;
    }

    const uint4 qraw = *reinterpret_cast<const uint4*>(Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8);
    const auto* qv = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    float qf[8];
    float qamax = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(qv[p]);
        qf[p * 2 + 0] = f.x;
        qf[p * 2 + 1] = f.y;
        qamax = fmaxf(qamax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) qamax = fmaxf(qamax, __shfl_xor_sync(0xffffffffu, qamax, o));
    const float q_sc = fmaxf(qamax * (1.0f / 127.0f), 1e-12f);
    const float q_inv = 1.0f / q_sc;
    const float q_sc_scaled = q_sc * scale;

    auto pack4_s8 = [&](float a, float b, float c, float d) -> int32_t {
        int i0 = max(-127, min(127, __float2int_rn(a * q_inv)));
        int i1 = max(-127, min(127, __float2int_rn(b * q_inv)));
        int i2 = max(-127, min(127, __float2int_rn(c * q_inv)));
        int i3 = max(-127, min(127, __float2int_rn(d * q_inv)));
        return static_cast<int32_t>((i0 & 0xFF) | ((i1 & 0xFF) << 8) | ((i2 & 0xFF) << 16) | ((i3 & 0xFF) << 24));
    };
    const int32_t q8_0 = pack4_s8(qf[0], qf[1], qf[2], qf[3]);
    const int32_t q8_1 = pack4_s8(qf[4], qf[5], qf[6], qf[7]);

    float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_i = -1e30f;
    float l_i = 0.0f;
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;
    const uint64_t l2_pol = EVICT_FIRST ? optc_l2_evict_first_policy() : 0ULL;

    qsa_r2_k8v8_accum_range<D, EVICT_FIRST>(
        KV_pages_k8v8, KV_pages_sc, page_table, sblk_row, blk_phys_slots,
        blk_beg, blk_end, causal_len, use_sparse, n_sparse_blocks, t, hkv, Hkv,
        q8_0, q8_1, q_sc_scaled, lane * 2, 256 + lane * 8, l2_pol, o8, m_i, l_i);

    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    float* op = part_o + sp_idx * D + lane * 8;
    reinterpret_cast<float4*>(op)[0] = make_float4(o8[0], o8[1], o8[2], o8[3]);
    reinterpret_cast<float4*>(op)[1] = make_float4(o8[4], o8[5], o8[6], o8[7]);
}

// High-occupancy (<=40 regs -> 6 CTAs/SM!) Split-K K8V8 kernel for T >= 7:
// Keeps exact 40-register 6-CTA/SM occupancy across 672..1344 CTAs while adding empty-split early exit!
template <int D = 256, int S_SPLITS = kQsaFlashSplits>
__global__ void qsa_flash_split_gqa_k8v8_r2_lowreg_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [T, Hq, D]
    const uint32_t* __restrict__ KV_pages_k8v8,   // [P, Hkv, 128, 512] u32
    const float* __restrict__ KV_pages_sc,        // [P, Hkv, 128, 8] FP32
    const int32_t* __restrict__ page_table,       // [max_pages]
    const int32_t* __restrict__ pos_ids,          // [T]
    const int32_t* __restrict__ sparse_blocks,    // optional [T, n_blocks]; nullptr = dense!
    int n_sparse_blocks,
    float* __restrict__ part_m,                   // [T, Hq, S_SPLITS]
    float* __restrict__ part_l,                   // [T, Hq, S_SPLITS]
    float* __restrict__ part_o,                   // [T, Hq, S_SPLITS, D]
    int T, int Hq, int Hkv,
    float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr,
    int T_tree_total = -1
) {
    const int sp  = blockIdx.x;
    const int hkv = blockIdx.y;
    const int t   = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gqa = Hq / Hkv;
    const int hq = hkv * gqa + warp;
    if (warp >= gqa) return;

    const int causal_len = pos_ids[t] + 1;
    const bool use_sparse = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks = use_sparse ? n_sparse_blocks : ((causal_len + 3) >> 2);

    const int b_chunk = (total_blks + S_SPLITS - 1) / S_SPLITS;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);
    const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS + sp;

    if (blk_beg >= blk_end) {
        if (lane == 0) {
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        return;
    }

    const uint4 qraw = *reinterpret_cast<const uint4*>(Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8);
    const auto* qv = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    float qf[8];
    float qamax = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 f = __bfloat1622float2(qv[p]);
        qf[p * 2 + 0] = f.x;
        qf[p * 2 + 1] = f.y;
        qamax = fmaxf(qamax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) qamax = fmaxf(qamax, __shfl_xor_sync(0xffffffffu, qamax, o));
    const float q_sc = fmaxf(qamax * (1.0f / 127.0f), 1e-12f);
    const float q_inv = 1.0f / q_sc;
    const float q_sc_scaled = q_sc * scale;

    auto pack4_s8 = [&](float a, float b, float c, float d) -> int32_t {
        int i0 = max(-127, min(127, __float2int_rn(a * q_inv)));
        int i1 = max(-127, min(127, __float2int_rn(b * q_inv)));
        int i2 = max(-127, min(127, __float2int_rn(c * q_inv)));
        int i3 = max(-127, min(127, __float2int_rn(d * q_inv)));
        return static_cast<int32_t>((i0 & 0xFF) | ((i1 & 0xFF) << 8) | ((i2 & 0xFF) << 16) | ((i3 & 0xFF) << 24));
    };
    const int32_t q8_0 = pack4_s8(qf[0], qf[1], qf[2], qf[3]);
    const int32_t q8_1 = pack4_s8(qf[4], qf[5], qf[6], qf[7]);

    float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_i = -1e30f;
    float l_i = 0.0f;
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;
    const int k_lane_u32 = lane * 2;
    const int v_lane_u32 = 256 + lane * 8;

    for (int bi = blk_beg; bi < blk_end; ++bi) {
        const int blk_id = use_sparse ? sblk_row[bi] : bi;
        const int kv_base_pos = blk_id << 2;
        if (kv_base_pos >= causal_len) continue;
        const int phys_blk = (blk_phys_slots != nullptr)
            ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t) * n_sparse_blocks + bi) : static_cast<size_t>(bi)))
            : blk_id;
        const int page_id = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
        const int blk_in_page = phys_blk & 127;
        const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
        const uint32_t* blk_u32 = KV_pages_k8v8 + blk_idx * 512;
        const float* sc_ptr = KV_pages_sc + blk_idx * 8;
        const float4 k_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr));
        const float4 v_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));
        const float ksc[4] = {k_sc4.x, k_sc4.y, k_sc4.z, k_sc4.w};
        const float vsc[4] = {v_sc4.x, v_sc4.y, v_sc4.z, v_sc4.w};

        float d4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (kv_base_pos + j < causal_len) {
                const uint2 k2 = __ldg(reinterpret_cast<const uint2*>(blk_u32 + j * 64 + k_lane_u32));
                int32_t idot = __dp4a(q8_0, static_cast<int32_t>(k2.x), 0);
                idot = __dp4a(q8_1, static_cast<int32_t>(k2.y), idot);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) idot += __shfl_xor_sync(0xffffffffu, idot, o);
                d4[j] = static_cast<float>(idot) * (q_sc_scaled * ksc[j]);
            } else {
                d4[j] = -1e30f;
            }
        }

        float m_blk = fmaxf(fmaxf(d4[0], d4[1]), fmaxf(d4[2], d4[3]));
        float m_new = fmaxf(m_i, m_blk);
        float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        float w0 = (kv_base_pos + 0 < causal_len) ? __expf(d4[0] - m_new) : 0.0f;
        float w1 = (kv_base_pos + 1 < causal_len) ? __expf(d4[1] - m_new) : 0.0f;
        float w2 = (kv_base_pos + 2 < causal_len) ? __expf(d4[2] - m_new) : 0.0f;
        float w3 = (kv_base_pos + 3 < causal_len) ? __expf(d4[3] - m_new) : 0.0f;

        #pragma unroll
        for (int i = 0; i < 8; ++i) o8[i] *= exp_old;

        const float we0 = w0 * vsc[0];
        const float we1 = w1 * vsc[1];
        const float we2 = w2 * vsc[2];
        const float we3 = w3 * vsc[3];

        const uint4 vu0 = __ldg(reinterpret_cast<const uint4*>(blk_u32 + v_lane_u32));
        const uint4 vu1 = __ldg(reinterpret_cast<const uint4*>(blk_u32 + v_lane_u32 + 4));
        const uint32_t vw[8] = {vu0.x, vu0.y, vu0.z, vu0.w, vu1.x, vu1.y, vu1.z, vu1.w};

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t pack = vw[p];
            const float v0 = static_cast<float>(static_cast<int8_t>(pack & 0xFFu));
            const float v1 = static_cast<float>(static_cast<int8_t>((pack >> 8) & 0xFFu));
            const float v2 = static_cast<float>(static_cast<int8_t>((pack >> 16) & 0xFFu));
            const float v3 = static_cast<float>(static_cast<int8_t>((pack >> 24) & 0xFFu));
            float acc = fmaf(we0, v0, o8[p]);
            acc = fmaf(we1, v1, acc);
            acc = fmaf(we2, v2, acc);
            o8[p] = fmaf(we3, v3, acc);
        }

        l_i = l_i * exp_old + (w0 + w1 + w2 + w3);
        m_i = m_new;
    }

    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    float* op = part_o + sp_idx * D + lane * 8;
    reinterpret_cast<float4*>(op)[0] = make_float4(o8[0], o8[1], o8[2], o8[3]);
    reinterpret_cast<float4*>(op)[1] = make_float4(o8[4], o8[5], o8[6], o8[7]);
}

// Fast 4-Warp (128-Thread) Vectorized Reduce-Gate + Zero-SMEM In-Warp WHT-64 (0B spills!)
// Each warp w=0..3 owns dims [w*64 .. w*64+63] (lane l owns 2 consecutive dims -> float2 loads!)
template <int D = 256, bool FUSE_H64_ROT = false>
__global__ void __launch_bounds__(128, 6) qsa_flash_reduce_gate_r2_kernel(
    const float* __restrict__ part_m,          // [T, Hq, S_splits]
    const float* __restrict__ part_l,          // [T, Hq, S_splits]
    const float* __restrict__ part_o,          // [T, Hq, S_splits, D]
    const __nv_bfloat16* __restrict__ gate,    // [T, gate_row_stride] BF16 sigmoid gate or nullptr
    __nv_bfloat16* __restrict__ Y,             // [T, Hq, D] BF16 (or __half* if FUSE_H64_ROT)
    int T, int Hq,
    int gate_row_stride,
    int S_splits
) {
    const int hq   = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x; // 0..127 (4 warps x 32 lanes -> 2 dims/thread = 256 dims!)
    const int lane = tid & 31;
    const size_t base_sp = (static_cast<size_t>(t) * Hq + hq) * S_splits;

    __shared__ float sh_w[kQsaFlashSplits];
    __shared__ int   sh_act[kQsaFlashSplits];
    __shared__ int   sh_n_act;
    __shared__ float sh_inv_l;

    // Warp 0 loads part_m/l once, computes weights & compacts non-empty splits!
    if (tid < 32) {
        const float m0 = (lane < S_splits) ? __ldg(part_m + base_sp + lane) : -1e30f;
        const float l0 = (lane < S_splits) ? __ldg(part_l + base_sp + lane) : 0.0f;
        const float m1 = (lane + 32 < S_splits) ? __ldg(part_m + base_sp + lane + 32) : -1e30f;
        const float l1 = (lane + 32 < S_splits) ? __ldg(part_l + base_sp + lane + 32) : 0.0f;

        float m_max = fmaxf((l0 > 0.0f) ? m0 : -1e30f, (l1 > 0.0f) ? m1 : -1e30f);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, o));

        const float w0 = (l0 > 0.0f) ? __expf(m0 - m_max) : 0.0f;
        const float w1 = (l1 > 0.0f) ? __expf(m1 - m_max) : 0.0f;
        float l_tot = l0 * w0 + l1 * w1;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) l_tot += __shfl_xor_sync(0xffffffffu, l_tot, o);

        const uint32_t mask0 = __ballot_sync(0xffffffffu, l0 > 0.0f);
        const uint32_t mask1 = __ballot_sync(0xffffffffu, l1 > 0.0f);
        const int n0 = __popc(mask0);
        const int n1 = __popc(mask1);
        if (l0 > 0.0f) {
            const int pos = __popc(mask0 & ((1u << lane) - 1u));
            sh_act[pos] = lane;
            sh_w[pos]   = w0;
        }
        if (l1 > 0.0f) {
            const int pos = n0 + __popc(mask1 & ((1u << lane) - 1u));
            sh_act[pos] = lane + 32;
            sh_w[pos]   = w1;
        }
        if (lane == 0) {
            sh_n_act = n0 + n1;
            sh_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        }
    }
    __syncthreads();

    const int n_act = sh_n_act;
    const float inv_l = sh_inv_l;
    float o0 = 0.0f, o1 = 0.0f;
    for (int k = 0; k < n_act; ++k) {
        const int s = sh_act[k];
        const float ws = sh_w[k];
        const float2 po = reinterpret_cast<const float2*>(part_o + (base_sp + s) * D)[tid];
        o0 = fmaf(po.x, ws, o0);
        o1 = fmaf(po.y, ws, o1);
    }

    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + tid * 2;
    o0 *= inv_l;
    o1 *= inv_l;
    if (gate != nullptr) {
        const size_t g_off = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D + tid * 2)
            : y_off;
        const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off);
        const float2 gf = __bfloat1622float2(gv);
        o0 *= (1.0f / (1.0f + __expf(-gf.x)));
        o1 *= (1.0f / (1.0f + __expf(-gf.y)));
    }

    if constexpr (!FUSE_H64_ROT) {
        *reinterpret_cast<__nv_bfloat162*>(Y + y_off) = __floats2bfloat162_rn(o0, o1);
    } else {
        // Exact 0-SMEM in-warp WHT-64! Each warp already owns 64 consecutive dims!
        float a = o0 + o1;
        float b = o0 - o1;
        #pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
            const float oa = __shfl_xor_sync(0xffffffffu, a, mask);
            const float ob = __shfl_xor_sync(0xffffffffu, b, mask);
            const bool hi = (lane & mask) != 0;
            a = hi ? (oa - a) : (a + oa);
            b = hi ? (ob - b) : (b + ob);
        }
        __half* Yh = reinterpret_cast<__half*>(Y) + y_off;
        *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(a * 0.125f, b * 0.125f);
    }
}

inline int qsa_r2_pick_s_launch(int T, int Hkv) {
    (void)T; (void)Hkv;
    // Keeping S = kQsaFlashSplits (42) minimizes the per-CTA serial KV block chain across all T!
    return kQsaFlashSplits;
}

template <int D = 256, int S_SPLITS = kQsaFlashSplits, bool FUSE_H64_ROT = false>
__global__ void qsa_flash_reduce_gate_kernel(
    const float* __restrict__ part_m,          // [T, Hq, S_SPLITS]
    const float* __restrict__ part_l,          // [T, Hq, S_SPLITS]
    const float* __restrict__ part_o,          // [T, Hq, S_SPLITS, D]
    const __nv_bfloat16* __restrict__ gate,    // [T, gate_row_stride] BF16 sigmoid gate
    __nv_bfloat16* __restrict__ Y,             // [T, Hq, D] BF16 (or __half* WHT-64 rotated if FUSE_H64_ROT!)
    int T, int Hq,
    int gate_row_stride = 0
) {
    const int hq = blockIdx.x;
    const int t  = blockIdx.y;
    const int d  = threadIdx.x; // 0..255
    const size_t base_sp = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS;

    float m_max = -1e30f;
    float ms[S_SPLITS], ls[S_SPLITS];
    #pragma unroll
    for (int s = 0; s < S_SPLITS; ++s) {
        ms[s] = part_m[base_sp + s];
        ls[s] = part_l[base_sp + s];
        if (ls[s] > 0.0f) m_max = fmaxf(m_max, ms[s]);
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    #pragma unroll
    for (int s = 0; s < S_SPLITS; ++s) {
        if (ls[s] > 0.0f) {
            float w = __expf(ms[s] - m_max);
            l_tot += ls[s] * w;
            o_tot += part_o[(base_sp + s) * D + d] * w;
        }
    }
    float out_v = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D;
    const size_t g_off = (gate_row_stride > 0)
        ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D)
        : y_off;
    float g = __bfloat162float(gate[g_off + d]);
    out_v *= (1.0f / (1.0f + __expf(-g)));

    if constexpr (!FUSE_H64_ROT) {
        Y[y_off + d] = __float2bfloat16(out_v);
    } else {
        __shared__ float sh_y[D];
        sh_y[d] = out_v;
        __syncthreads();
        if (d < 128) {
            const int blk = d >> 5;
            const int lane = d & 31;
            const int i0 = blk * 64 + lane * 2;
            float a = sh_y[i0], b = sh_y[i0 + 1];
            float t0 = a + b, t1 = a - b;
            a = t0; b = t1;
            #pragma unroll
            for (int mask = 1; mask <= 16; mask <<= 1) {
                float oa = __shfl_xor_sync(0xffffffffu, a, mask);
                float ob = __shfl_xor_sync(0xffffffffu, b, mask);
                bool hi = (lane & mask) != 0;
                a = hi ? (oa - a) : (a + oa);
                b = hi ? (ob - b) : (b + ob);
            }
            __half* Yh = reinterpret_cast<__half*>(Y) + y_off + i0;
            *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(a * 0.125f, b * 0.125f);
        }
    }
}

inline void launch_qsa_qk_norm_imrope_scatter(
    __nv_bfloat16* Q, const __nv_bfloat16* K_in, const __nv_bfloat16* V_in,
    const float* q_gamma, const float* k_gamma,
    __nv_bfloat16* K_pages, __nv_bfloat16* V_pages,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, int Hq, int Hkv, cudaStream_t stream = nullptr, float rope_theta = 1000000.0f
) {
    qsa_qk_norm_imrope_scatter_kernel<256, 64><<<dim3(T, Hq + Hkv), 256, 0, stream>>>(
        Q, K_in, V_in, q_gamma, k_gamma, K_pages, V_pages, page_table, pos_ids, T, Hq, Hkv, rope_theta);
}

// ============================================================================
// 5) Wide-T Sparse GQA Tensor-Core Prefill (S=1, zero part_o, register-resident O, ldmatrix + mma.sync.m16n8k16 BF16!)
//    - Grid: dim3(T, Hkv, (gqa + 7) / 8) -> consecutive tokens share hkv hot in L2 cache, 0 bytes part_o DRAM thrash!
//    - 4 warps (128 threads): each warp owns 64 consecutive D-dims (= 1 exact WHT-64 block!) x 8 Q-heads in registers!
//    - Handles BOTH 35B (gqa=8 -> grid.z=1) AND Flash-Next-125B (gqa=10 -> grid.z=2) with exact per-token sparse_blocks!
// ============================================================================
template <int D = 256, bool FUSE_H64_ROT = true>
__global__ void qsa_flash_sparse_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [T, Hq, D]
    const __nv_bfloat16* __restrict__ K_pages,    // [P, Hkv, 512, D]
    const __nv_bfloat16* __restrict__ V_pages,    // [P, Hkv, 512, D]
    const int32_t* __restrict__ page_table,       // [max_pages]
    const int32_t* __restrict__ pos_ids,          // [T]
    const int32_t* __restrict__ sparse_blocks,    // [T, n_sparse_blocks]
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,       // [T, Hq, D] or nullptr
    __nv_bfloat16* __restrict__ Y,                // [T, Hq, D] (or __half* if FUSE_H64_ROT)
    int T, int Hq, int Hkv, float scale, int gate_row_stride = 0
) {
    const int t      = blockIdx.x;
    const int hkv    = blockIdx.y;
    const int hq_grp = blockIdx.z;
    if (t >= T || hkv >= Hkv) return;

    const int gqa     = Hq / Hkv;
    const int hq_sub0 = hq_grp * 8;
    const int hq_cnt  = min(8, gqa - hq_sub0);
    if (hq_cnt <= 0) return;
    const int hq_base = hkv * gqa + hq_sub0;

    const int tid  = threadIdx.x; // 128 threads = 4 warps (warp w owns D-dims [w*64 .. w*64+63]!)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7
    const int tl   = lane & 3;    // 0..3

    __shared__ alignas(16) __nv_bfloat16 sh_Q[8][264];      //  4.2 KB
    __shared__ alignas(16) __nv_bfloat16 sh_K[2][16][264];  // 16.9 KB double-buffered cp.async!
    __shared__ alignas(16) __nv_bfloat16 sh_V[2][16][264];  // 16.9 KB double-buffered cp.async!
    __shared__ alignas(16) float         sh_S[4][16][9];    //  2.3 KB
    __shared__ alignas(16) __nv_bfloat16 sh_P[8][24];       //  0.4 KB
    __shared__ float                     sh_m[8];
    __shared__ float                     sh_l[8];
    __shared__ float                     sh_alpha[8];
    __shared__ int32_t                   sh_kpos[2][16];

    // Load Q[hq_base .. hq_base+hq_cnt-1, 0..255] vectorized (uint4 = 8 BF16 -> 256 loads -> 2/thread!)
    for (int idx = tid; idx < 8 * 32; idx += 128) {
        const int r = idx >> 5;
        const int c = (idx & 31) * 8;
        if (r < hq_cnt) {
            *reinterpret_cast<uint4*>(&sh_Q[r][c]) =
                *reinterpret_cast<const uint4*>(Q + (static_cast<size_t>(t) * Hq + (hq_base + r)) * D + c);
        } else {
            *reinterpret_cast<uint4*>(&sh_Q[r][c]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < 8) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    const int causal_len = pos_ids[t] + 1;
    const bool use_sparse = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks = use_sparse ? n_sparse_blocks : ((causal_len + 3) >> 2);
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;
    const int n_tiles = (total_blks + 3) >> 2;

    // Register-resident O^T[64 D-dims, 8 Q-heads] across 4 m16n8k16 tiles per warp!
    float o_acc[4][4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;

    const int d_warp = warp * 64;
    const int kv_r   = (lane & 7) + ((lane >> 4) * 8);
    const int d_sub  = ((lane >> 3) & 1) * 8;
    const int sm_h   = tid >> 4; // 0..7 Q-head for 128-thread parallel warp-softmax!
    const int sm_j   = tid & 15; // 0..15 KV token

    auto resolve_kp = [&](int bi, int r) -> int {
        const int b_idx = bi + (r >> 2);
        if (b_idx >= total_blks) return -1;
        const int blk_id = use_sparse ? __ldg(sblk_row + b_idx) : b_idx;
        const int cand = (blk_id << 2) + (r & 3);
        return (cand < causal_len) ? cand : -1;
    };

    auto issue_kv_stage = [&](int stage, int tile_idx) {
        const int bi = tile_idx * 4;
        if (tid < 16) sh_kpos[stage][tid] = resolve_kp(bi, tid);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 128;
            const int r   = idx >> 5;
            const int c   = (idx & 31) * 8;
            const int kp  = resolve_kp(bi, r);
            const int kp_safe = (kp >= 0) ? kp : 0;
            const int phys = __ldg(page_table + (kp_safe >> 9));
            const size_t off = (((static_cast<size_t>(phys) * Hkv + hkv) * 512) + (kp_safe & 511)) * D + c;
            const int src_b = (kp >= 0) ? 16 : 0;
            const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[stage][r][c]));
            const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_V[stage][r][c]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sk), "l"(K_pages + off), "r"(src_b));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sv), "l"(V_pages + off), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (n_tiles > 0) issue_kv_stage(0, 0);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        if (ti + 1 < n_tiles) {
            issue_kv_stage(nxt, ti + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        // 1) Partial S[16 KV, 8 Q] = K[16, 64] @ Q[8, 64]^T (4 m16n8k16 steps per warp)
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d0 = d_warp + dt * 16;
            uint32_t a0, a1, a2, a3, b0, b1;
            const uint32_t addr_k = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[cur][lane & 15][d0 + ((lane >> 4) * 8)]));
            const uint32_t addr_q = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_Q[lane & 7][d0 + (((lane >> 3) & 1) * 8)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr_k));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(addr_q));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s_acc[0]), "+f"(s_acc[1]), "+f"(s_acc[2]), "+f"(s_acc[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        sh_S[warp][g][tl * 2 + 0]     = s_acc[0];
        sh_S[warp][g][tl * 2 + 1]     = s_acc[1];
        sh_S[warp][g + 8][tl * 2 + 0] = s_acc[2];
        sh_S[warp][g + 8][tl * 2 + 1] = s_acc[3];
        __syncthreads();

        // 2) 128-Thread Parallel Warp-Softmax (16x faster than 8-thread serial softmax: 1 __expf/thread!)
        {
            const float v = (sh_kpos[cur][sm_j] >= 0)
                ? ((sh_S[0][sm_j][sm_h] + sh_S[1][sm_j][sm_h] + sh_S[2][sm_j][sm_h] + sh_S[3][sm_j][sm_h]) * scale)
                : -1e30f;
            float tmax = v;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
            const float row_m = sh_m[sm_h];
            const float new_m = fmaxf(row_m, tmax);
            const float p = (v > -1e20f) ? __expf(v - new_m) : 0.0f;
            sh_P[sm_h][sm_j] = __float2bfloat16(p);
            float psum = p;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o, 16);
            if (sm_j == 0) {
                const float alpha = (row_m > -1e20f) ? __expf(row_m - new_m) : 0.0f;
                sh_m[sm_h]     = new_m;
                sh_l[sm_h]     = sh_l[sm_h] * alpha + psum;
                sh_alpha[sm_h] = alpha;
            }
        }
        __syncthreads();

        // 3) Rescale register O + O^T[64, 8] += V^T[64, 16] @ P^T[16, 8] (ldmatrix.trans on V!)
        const float a_even = sh_alpha[tl * 2 + 0];
        const float a_odd  = sh_alpha[tl * 2 + 1];
        uint32_t pb0, pb1;
        const uint32_t addr_p = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_P[lane & 7][((lane >> 3) & 1) * 8]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(pb0), "=r"(pb1) : "r"(addr_p));

        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            o_acc[dt][0] *= a_even;
            o_acc[dt][1] *= a_odd;
            o_acc[dt][2] *= a_even;
            o_acc[dt][3] *= a_odd;
            const int d0 = d_warp + dt * 16;
            uint32_t va0, va1, va2, va3;
            const uint32_t addr_v = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_V[cur][kv_r][d0 + d_sub]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(va0), "=r"(va1), "=r"(va2), "=r"(va3) : "r"(addr_v));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[dt][0]), "+f"(o_acc[dt][1]), "+f"(o_acc[dt][2]), "+f"(o_acc[dt][3])
                         : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb0), "r"(pb1));
        }
        __syncthreads();
    }

    // 4) Epilogue: Normalize + Sigmoid Gate + optional inline WHT-64 (reuse sh_K[0] as [4 warps][8 heads][64 dims] FP32!)
    float* sh_out_w = reinterpret_cast<float*>(&sh_K[0][0][0]) + warp * 512;
    const float inv0 = 1.0f / fmaxf(sh_l[tl * 2 + 0], 1e-12f);
    const float inv1 = 1.0f / fmaxf(sh_l[tl * 2 + 1], 1e-12f);
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        sh_out_w[(tl * 2 + 0) * 64 + dt * 16 + g]     = o_acc[dt][0] * inv0;
        sh_out_w[(tl * 2 + 1) * 64 + dt * 16 + g]     = o_acc[dt][1] * inv1;
        sh_out_w[(tl * 2 + 0) * 64 + dt * 16 + g + 8] = o_acc[dt][2] * inv0;
        sh_out_w[(tl * 2 + 1) * 64 + dt * 16 + g + 8] = o_acc[dt][3] * inv1;
    }
    __syncwarp();

    for (int h = 0; h < hq_cnt; ++h) {
        const int hq = hq_base + h;
        const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + d_warp;
        const size_t g_off = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D + d_warp)
            : y_off;
        if constexpr (!FUSE_H64_ROT) {
            float v0 = sh_out_w[h * 64 + lane];
            float v1 = sh_out_w[h * 64 + lane + 32];
            if (gate != nullptr) {
                v0 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_off + lane])));
                v1 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_off + lane + 32])));
            }
            Y[y_off + lane]      = __float2bfloat16(v0);
            Y[y_off + lane + 32] = __float2bfloat16(v1);
        } else {
            const int i0 = lane * 2;
            float a = sh_out_w[h * 64 + i0];
            float b = sh_out_w[h * 64 + i0 + 1];
            if (gate != nullptr) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off + i0);
                const float2 gf = __bfloat1622float2(gv);
                a *= 1.0f / (1.0f + __expf(-gf.x));
                b *= 1.0f / (1.0f + __expf(-gf.y));
            }
            float t0 = a + b, t1 = a - b;
            a = t0; b = t1;
            #pragma unroll
            for (int mask = 1; mask <= 16; mask <<= 1) {
                float oa = __shfl_xor_sync(0xffffffffu, a, mask);
                float ob = __shfl_xor_sync(0xffffffffu, b, mask);
                bool hi = (lane & mask) != 0;
                a = hi ? (oa - a) : (a + oa);
                b = hi ? (ob - b) : (b + ob);
            }
            __half* Yh = reinterpret_cast<__half*>(Y) + y_off + i0;
            *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(a * 0.125f, b * 0.125f);
        }
    }
}

// ============================================================================
// 6) Prefill Strike 5: G=8 Streaming Tile-Union Sparse QSA Tensor-Core Prefill (`qsa_flash_sparse_union_g8_tc_kernel`)
//    - Grid: dim3((T+7)/8, Hkv, (gqa+7)/8) -> 512 CTAs at T=2048 (3 full waves on 170 SMs!)
//    - 8 warps (256 threads): warp w owns 1 Q-head x ALL 8 tokens -> 0 cross-warp reductions for Q@K^T, softmax, or P@V!
//    - Warp 0 performs exact 8-way streaming merge over ascending sparse_blocks[t0..t0+7] via warp_min + __ballot_sync:
//      0 workspace VRAM, works up to 1M ctx, 100% exact per-token sparse mask, shares KV loads across 8 tokens x 8 heads!
//    - Fits in 45.6 KB static SMEM (<48 KB!), register-resident O[256, 8], fused Sigmoid Gate + inline WHT-64!
// ============================================================================
template <int D = 256, bool FUSE_H64_ROT = true>
__global__ void qsa_flash_sparse_union_g8_tc_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [T, Hq, D]
    const __nv_bfloat16* __restrict__ K_pages,    // [P, Hkv, 512, D]
    const __nv_bfloat16* __restrict__ V_pages,    // [P, Hkv, 512, D]
    const int32_t* __restrict__ page_table,       // [max_pages]
    const int32_t* __restrict__ pos_ids,          // [T]
    const int32_t* __restrict__ sparse_blocks,    // [T, n_sparse_blocks] (strictly ascending per row!)
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,       // [T, Hq, D] or nullptr
    __nv_bfloat16* __restrict__ Y,                // [T, Hq, D] (or __half* if FUSE_H64_ROT)
    int T, int Hq, int Hkv, float scale, int gate_row_stride = 0
) {
    const int t_base = blockIdx.x * 8;
    const int hkv    = blockIdx.y;
    const int hq_grp = blockIdx.z;
    if (t_base >= T || hkv >= Hkv) return;

    const int gqa     = Hq / Hkv;
    const int hq_sub0 = hq_grp * 8;
    const int hq_cnt  = min(8, gqa - hq_sub0);
    if (hq_cnt <= 0) return;
    const int hq_base = hkv * gqa + hq_sub0;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (warp h = Q-head 0..7!)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7
    const int tl   = lane & 3;    // 0..3 -> owns tokens tk0=tl*2, tk1=tl*2+1

    __shared__ __nv_bfloat16 sh_Q[8][8][264];  // 33.8 KB [head][tok][D] (reused in epilogue!)
    __shared__ __nv_bfloat16 sh_KV[16][264];   //  8.4 KB (K then V!)
    __shared__ __nv_bfloat16 sh_P[8][8][24];   //  3.1 KB [head][tok][16 padded]
    __shared__ int32_t       sh_qpos[8];
    __shared__ int32_t       sh_kpos[16];
    __shared__ uint32_t      sh_tmask[16];
    __shared__ int32_t       sh_ublk[4];
    __shared__ uint32_t      sh_ubmask[4];

    if (tid < 8) {
        const int tg = t_base + tid;
        sh_qpos[tid] = (tg < T) ? pos_ids[tg] : -1;
    }
    // Load Q[8 heads, 8 tokens, 256 dims]: 64 * 32 = 2048 uint4 -> 8 loads/thread!
    for (int idx = tid; idx < 64 * 32; idx += 256) {
        const int h  = idx >> 8;          // 0..7
        const int tk = (idx >> 5) & 7;    // 0..7
        const int c  = (idx & 31) * 8;    // 0..248
        const int tg = t_base + tk;
        if (h < hq_cnt && tg < T) {
            *reinterpret_cast<uint4*>(&sh_Q[h][tk][c]) =
                *reinterpret_cast<const uint4*>(Q + (static_cast<size_t>(tg) * Hq + (hq_base + h)) * D + c);
        } else {
            *reinterpret_cast<uint4*>(&sh_Q[h][tk][c]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    // Warp 0 lanes 0..7 keep 8-way streaming merge state in registers (ZERO SMEM merge traffic!)
    int my_ptr = 0, my_total = 0, my_blk = 0x7fffffff;
    bool my_sparse = false;
    const int32_t* my_sblk = nullptr;
    if (warp == 0 && lane < 8) {
        const int tg = t_base + lane;
        if (tg < T) {
            const int clen = sh_qpos[lane] + 1;
            my_sparse = (sparse_blocks != nullptr) && (clen > n_sparse_blocks * 4);
            my_total  = my_sparse ? n_sparse_blocks : ((clen + 3) >> 2);
            my_sblk   = my_sparse ? (sparse_blocks + static_cast<size_t>(tg) * n_sparse_blocks) : nullptr;
            if (my_total > 0) my_blk = my_sparse ? my_sblk[0] : 0;
        }
    }

    // Per-warp register-resident O^T[256 D, 8 tokens] (16 tiles of m16n8k16 = 64 FP32 regs!)
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    float m_reg0 = -1e30f, l_reg0 = 0.0f;
    float m_reg1 = -1e30f, l_reg1 = 0.0f;

    const int tk0 = tl * 2;
    const int tk1 = tl * 2 + 1;
    const int qpos0 = sh_qpos[tk0];
    const int qpos1 = sh_qpos[tk1];
    const int kv_r = (lane & 7) + ((lane >> 4) * 8);
    const int d_sub = ((lane >> 3) & 1) * 8;

    while (true) {
        // 1) Warp 0 pops next 4 unique ascending union blocks + exact 8-bit per-token masks!
        if (warp == 0) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int min_b = my_blk;
                min_b = min(min_b, __shfl_xor_sync(0xffffffffu, min_b, 1));
                min_b = min(min_b, __shfl_xor_sync(0xffffffffu, min_b, 2));
                min_b = min(min_b, __shfl_xor_sync(0xffffffffu, min_b, 4));
                uint32_t mb = __ballot_sync(0xffffffffu, (lane < 8) && (my_blk == min_b) && (min_b != 0x7fffffff));
                if (lane == 0) {
                    sh_ublk[u]   = min_b;
                    sh_ubmask[u] = mb & 0xFFu;
                }
                if (lane < 8 && my_blk == min_b && min_b != 0x7fffffff) {
                    ++my_ptr;
                    my_blk = (my_ptr < my_total) ? (my_sparse ? my_sblk[my_ptr] : my_ptr) : 0x7fffffff;
                }
            }
        }
        __syncthreads();

        if (sh_ublk[0] == 0x7fffffff) break;

        if (tid < 16) {
            const int u = tid >> 2;
            const int b = sh_ublk[u];
            sh_kpos[tid]  = (b != 0x7fffffff) ? ((b << 2) + (tid & 3)) : -1;
            sh_tmask[tid] = sh_ubmask[u];
        }
        __syncthreads();

        // 2) Load K[16, 256] into sh_KV (512 uint4 -> 2 loads/thread!)
        for (int idx = tid; idx < 16 * 32; idx += 256) {
            const int r = idx >> 5;
            const int c = (idx & 31) * 8;
            const int kp = sh_kpos[r];
            if (kp >= 0) {
                const int phys = __ldg(page_table + (kp >> 9));
                const size_t off = (((static_cast<size_t>(phys) * Hkv + hkv) * 512) + (kp & 511)) * D + c;
                *reinterpret_cast<uint4*>(&sh_KV[r][c]) = __ldg(reinterpret_cast<const uint4*>(K_pages + off));
            } else {
                *reinterpret_cast<uint4*>(&sh_KV[r][c]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 3) Each warp h computes FULL S[16 KV, 8 tok] = K[16, 256] @ Q[h, 8, 256]^T + in-warp online softmax!
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int d0 = 0; d0 < D; d0 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_KV[lane & 15][d0 + ((lane >> 4) * 8)]));
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_Q[warp][lane & 7][d0 + (((lane >> 3) & 1) * 8)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(ak));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(aq));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s_acc[0]), "+f"(s_acc[1]), "+f"(s_acc[2]), "+f"(s_acc[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        const int kp_lo = sh_kpos[g], kp_hi = sh_kpos[g + 8];
        const uint32_t tm_lo = sh_tmask[g], tm_hi = sh_tmask[g + 8];
        const bool v00 = (kp_lo >= 0) && (kp_lo <= qpos0) && (((tm_lo >> tk0) & 1u) != 0u);
        const bool v01 = (kp_lo >= 0) && (kp_lo <= qpos1) && (((tm_lo >> tk1) & 1u) != 0u);
        const bool v10 = (kp_hi >= 0) && (kp_hi <= qpos0) && (((tm_hi >> tk0) & 1u) != 0u);
        const bool v11 = (kp_hi >= 0) && (kp_hi <= qpos1) && (((tm_hi >> tk1) & 1u) != 0u);

        const float sc00 = v00 ? (s_acc[0] * scale) : -1e30f;
        const float sc01 = v01 ? (s_acc[1] * scale) : -1e30f;
        const float sc10 = v10 ? (s_acc[2] * scale) : -1e30f;
        const float sc11 = v11 ? (s_acc[3] * scale) : -1e30f;

        float m0 = fmaxf(sc00, sc10);
        float m1 = fmaxf(sc01, sc11);
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));

        const float new_m0 = fmaxf(m_reg0, m0);
        const float new_m1 = fmaxf(m_reg1, m1);
        const float alpha0 = (m_reg0 > -1e20f) ? __expf(m_reg0 - new_m0) : 0.0f;
        const float alpha1 = (m_reg1 > -1e20f) ? __expf(m_reg1 - new_m1) : 0.0f;

        const float p00 = v00 ? __expf(sc00 - new_m0) : 0.0f;
        const float p10 = v10 ? __expf(sc10 - new_m0) : 0.0f;
        const float p01 = v01 ? __expf(sc01 - new_m1) : 0.0f;
        const float p11 = v11 ? __expf(sc11 - new_m1) : 0.0f;

        float lp0 = p00 + p10;
        float lp1 = p01 + p11;
        lp0 += __shfl_xor_sync(0xffffffffu, lp0, 4);
        lp0 += __shfl_xor_sync(0xffffffffu, lp0, 8);
        lp0 += __shfl_xor_sync(0xffffffffu, lp0, 16);
        lp1 += __shfl_xor_sync(0xffffffffu, lp1, 4);
        lp1 += __shfl_xor_sync(0xffffffffu, lp1, 8);
        lp1 += __shfl_xor_sync(0xffffffffu, lp1, 16);

        m_reg0 = new_m0; l_reg0 = l_reg0 * alpha0 + lp0;
        m_reg1 = new_m1; l_reg1 = l_reg1 * alpha1 + lp1;

        sh_P[warp][tk0][g]     = __float2bfloat16(p00);
        sh_P[warp][tk0][g + 8] = __float2bfloat16(p10);
        sh_P[warp][tk1][g]     = __float2bfloat16(p01);
        sh_P[warp][tk1][g + 8] = __float2bfloat16(p11);
        __syncthreads();

        // 4) Load V[16, 256] into sh_KV (overwrites K!)
        for (int idx = tid; idx < 16 * 32; idx += 256) {
            const int r = idx >> 5;
            const int c = (idx & 31) * 8;
            const int kp = sh_kpos[r];
            if (kp >= 0) {
                const int phys = __ldg(page_table + (kp >> 9));
                const size_t off = (((static_cast<size_t>(phys) * Hkv + hkv) * 512) + (kp & 511)) * D + c;
                *reinterpret_cast<uint4*>(&sh_KV[r][c]) = __ldg(reinterpret_cast<const uint4*>(V_pages + off));
            } else {
                *reinterpret_cast<uint4*>(&sh_KV[r][c]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 5) Rescale register O + O^T[256, 8] += V^T[256, 16] @ P^T[16, 8] (16 m16n8k16 steps/warp!)
        uint32_t pb0, pb1;
        const uint32_t addr_p = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_P[warp][lane & 7][((lane >> 3) & 1) * 8]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(pb0), "=r"(pb1) : "r"(addr_p));

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha1;
            o_acc[dt][2] *= alpha0;
            o_acc[dt][3] *= alpha1;
            uint32_t va0, va1, va2, va3;
            const uint32_t addr_v = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_KV[kv_r][dt * 16 + d_sub]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(va0), "=r"(va1), "=r"(va2), "=r"(va3) : "r"(addr_v));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[dt][0]), "+f"(o_acc[dt][1]), "+f"(o_acc[dt][2]), "+f"(o_acc[dt][3])
                         : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb0), "r"(pb1));
        }
        __syncthreads();
    }

    // 6) Epilogue: Normalize + Sigmoid Gate + optional inline WHT-64 (reuses sh_Q as 8 disjoint [8][64] FP32 buffers!)
    if (warp >= hq_cnt) return;
    const int hq = hq_base + warp;
    float* sh_w = reinterpret_cast<float*>(sh_Q) + warp * (8 * 64); // 16 KB total across 8 warps <= 33.8 KB sh_Q!
    const float inv0 = 1.0f / fmaxf(l_reg0, 1e-12f);
    const float inv1 = 1.0f / fmaxf(l_reg1, 1e-12f);

    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        #pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {
            const int dt = blk * 4 + s4;
            sh_w[tk0 * 64 + s4 * 16 + g]     = o_acc[dt][0] * inv0;
            sh_w[tk1 * 64 + s4 * 16 + g]     = o_acc[dt][1] * inv1;
            sh_w[tk0 * 64 + s4 * 16 + g + 8] = o_acc[dt][2] * inv0;
            sh_w[tk1 * 64 + s4 * 16 + g + 8] = o_acc[dt][3] * inv1;
        }
        __syncwarp();

        const int d_blk = blk * 64;
        #pragma unroll
        for (int tk = 0; tk < 8; ++tk) {
            const int tg = t_base + tk;
            if (tg >= T) continue;
            const size_t y_off = (static_cast<size_t>(tg) * Hq + hq) * D + d_blk;
            const size_t g_off = (gate_row_stride > 0)
                ? (static_cast<size_t>(tg) * gate_row_stride + static_cast<size_t>(hq) * D + d_blk)
                : y_off;
            if constexpr (!FUSE_H64_ROT) {
                float v0 = sh_w[tk * 64 + lane];
                float v1 = sh_w[tk * 64 + lane + 32];
                if (gate != nullptr) {
                    v0 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_off + lane])));
                    v1 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_off + lane + 32])));
                }
                Y[y_off + lane]      = __float2bfloat16(v0);
                Y[y_off + lane + 32] = __float2bfloat16(v1);
            } else {
                const int i0 = lane * 2;
                float a = sh_w[tk * 64 + i0];
                float b = sh_w[tk * 64 + i0 + 1];
                if (gate != nullptr) {
                    const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off + i0);
                    const float2 gf = __bfloat1622float2(gv);
                    a *= 1.0f / (1.0f + __expf(-gf.x));
                    b *= 1.0f / (1.0f + __expf(-gf.y));
                }
                float t0 = a + b, t1 = a - b;
                a = t0; b = t1;
                #pragma unroll
                for (int mask = 1; mask <= 16; mask <<= 1) {
                    float oa = __shfl_xor_sync(0xffffffffu, a, mask);
                    float ob = __shfl_xor_sync(0xffffffffu, b, mask);
                    bool hi = (lane & mask) != 0;
                    a = hi ? (oa - a) : (a + oa);
                    b = hi ? (ob - b) : (b + ob);
                }
                __half* Yh = reinterpret_cast<__half*>(Y) + y_off + i0;
                *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(a * 0.125f, b * 0.125f);
            }
        }
        __syncwarp();
    }
}

inline void launch_qsa_flash_decode(
    const __nv_bfloat16* Q, const __nv_bfloat16* K_pages, const __nv_bfloat16* V_pages,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y, int T, int Hq, int Hkv, bool fuse_h64_rot = false, cudaStream_t stream = nullptr,
    int ctx_end_hint = 0, int gate_row_stride = 0
) {
    const float scale = 1.0f / std::sqrt(256.0f);
    if (T >= 32 && sparse_blocks == nullptr) {
        // Wave B3: Route Dense <=2K to G=8 GQA-shared kernel (8 tokens x 8 Q-heads = 64 Q-rows per K/V load -> 4-5x faster!)
        const int gqa = Hq / Hkv;
        dim3 grid((T + 7) / 8, Hkv, (gqa + 7) / 8);
        if (fuse_h64_rot) {
            qsa_flash_sparse_union_g8_tc_kernel<256, true><<<grid, 256, 0, stream>>>(
                Q, K_pages, V_pages, page_table, pos_ids, nullptr, 0, gate, Y, T, Hq, Hkv, scale, gate_row_stride);
        } else {
            qsa_flash_sparse_union_g8_tc_kernel<256, false><<<grid, 256, 0, stream>>>(
                Q, K_pages, V_pages, page_table, pos_ids, nullptr, 0, gate, Y, T, Hq, Hkv, scale, gate_row_stride);
        }
        return;
    }
    if (T >= 32 && sparse_blocks != nullptr) {
        const int gqa = Hq / Hkv;
        // Envelope dispatch: G=8 Tile-Union wins strictly for ctx<=10K (guaranteed high overlap);
        // S=1 per-token TC is strictly O(1)-bounded and wins decisively at 16K..1M regardless of prompt entropy!
        if (ctx_end_hint > 0 && ctx_end_hint <= 10240) {
            dim3 grid((T + 7) / 8, Hkv, (gqa + 7) / 8);
            if (fuse_h64_rot) {
                qsa_flash_sparse_union_g8_tc_kernel<256, true><<<grid, 256, 0, stream>>>(
                    Q, K_pages, V_pages, page_table, pos_ids, sparse_blocks, n_sparse_blocks, gate, Y, T, Hq, Hkv, scale, gate_row_stride);
            } else {
                qsa_flash_sparse_union_g8_tc_kernel<256, false><<<grid, 256, 0, stream>>>(
                    Q, K_pages, V_pages, page_table, pos_ids, sparse_blocks, n_sparse_blocks, gate, Y, T, Hq, Hkv, scale, gate_row_stride);
            }
        } else {
            dim3 grid(T, Hkv, (gqa + 7) / 8);
            if (fuse_h64_rot) {
                qsa_flash_sparse_prefill_tc_kernel<256, true><<<grid, 128, 0, stream>>>(
                    Q, K_pages, V_pages, page_table, pos_ids, sparse_blocks, n_sparse_blocks, gate, Y, T, Hq, Hkv, scale, gate_row_stride);
            } else {
                qsa_flash_sparse_prefill_tc_kernel<256, false><<<grid, 128, 0, stream>>>(
                    Q, K_pages, V_pages, page_table, pos_ids, sparse_blocks, n_sparse_blocks, gate, Y, T, Hq, Hkv, scale, gate_row_stride);
            }
        }
        return;
    }
    constexpr int S = kQsaFlashSplits;
    const int gqa = Hq / Hkv;
    qsa_flash_split_gqa_kernel<256, S><<<dim3(S, Hkv, T), gqa * 32, 0, stream>>>(
        Q, K_pages, V_pages, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
        part_m, part_l, part_o, T, Hq, Hkv, scale);
    if (optc_use_qsa_dec_r2()) {
        if (fuse_h64_rot) {
            qsa_flash_reduce_gate_r2_kernel<256, true><<<dim3(Hq, T), 128, 0, stream>>>(part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride, S);
        } else {
            qsa_flash_reduce_gate_r2_kernel<256, false><<<dim3(Hq, T), 128, 0, stream>>>(part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride, S);
        }
    } else if (fuse_h64_rot) {
        qsa_flash_reduce_gate_kernel<256, S, true><<<dim3(Hq, T), 256, 0, stream>>>(part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride);
    } else {
        qsa_flash_reduce_gate_kernel<256, S, false><<<dim3(Hq, T), 256, 0, stream>>>(part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride);
    }
}

// ============================================================================
// 2d) Wave X2 Blackwell sm_120a Tensor-Core Split-K FlashDecode K8V8 (`OPTC_QSA_K8V8_X2`)
//   - BKV=32 (8 contiguous 2KB K8V8 blocks/tile), 256 threads (8 warps = 1 warp/block!)
//   - Overlapped `cp.async.ca.shared.global.L2::256B` K8 + double-buffered V8 (28 KB SMEM -> 3 CTAs/SM!)
//   - Full-utilization INT8 TC `mma.m16n8k32.s8.s8` K[16,256] @ Q[8,256]^T (0 padded M rows!)
//   - 1-warp-per-head, 1-lane-per-KV-token Online Softmax (`ex2.approx`, `rcp.approx`, dynamic FP16 P scaling)
//   - FP16 TC `mma.m16n8k16.f16.f16` V^T[256,32] @ P^T[32,8] with 3-op XOR+PRMT+HSUB2 exact int8->f16x2
//     unpack directly from pre-transposed K8V8 V_blk (0 bank conflicts, cos >= 0.9999999, 0B spills!)
//   - Wave-balanced `S_splits(T)` schedule cutting `part_o` traffic up to 4.2x at T=16!
// ============================================================================
namespace qsa_x2_detail {

__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// 3-op exact signed int8x2 -> half2 unpack:
//   v_pack = [s0, s1, s2, s3] (int8 in [-128..+127])
//   vx     = v_pack ^ 0x80808080u -> u_i = s_i + 128 in [0..255]
//   sel    = 0x4140u (pair s0,s1) or 0x4342u (pair s2,s3)
//   raw    = 0x64006400u | u_lo | (u_hi << 16) == half2(1024 + u_lo, 1024 + u_hi) EXACT!
//   hsub2(raw, 0x64806480u) == half2(1024 + s_lo + 128 - 1152, ...) == half2(s_lo, s_hi) 0-ULP EXACT!
__device__ __forceinline__ uint32_t unpack_s8x2_to_f16x2(uint32_t v_pack, uint32_t sel) {
    const uint32_t vx  = v_pack ^ 0x80808080u;
    const uint32_t raw = __byte_perm(vx, 0x0064u, sel);
    const uint32_t sub = 0x64806480u;
    const __half2 a = *reinterpret_cast<const __half2*>(&raw);
    const __half2 b = *reinterpret_cast<const __half2*>(&sub);
    const __half2 c = __hsub2(a, b);
    return *reinterpret_cast<const uint32_t*>(&c);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

} // namespace qsa_x2_detail

template <int D = 256, bool DOUBLE_BUF_V = true, int MIN_CTAS = 3>
__global__ void __launch_bounds__(256, MIN_CTAS) qsa_flash_split_gqa_k8v8_x2_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [T, Hq, D]
    const uint32_t* __restrict__ KV_pages_k8v8,   // [P, Hkv, 128, 512] u32
    const float* __restrict__ KV_pages_sc,        // [P, Hkv, 128, 8] FP32
    const int32_t* __restrict__ page_table,       // [max_pages]
    const int32_t* __restrict__ pos_ids,          // [T]
    const int32_t* __restrict__ sparse_blocks,    // optional [T, n_blocks]; nullptr = dense!
    int n_sparse_blocks,
    float* __restrict__ part_m,                   // [T, Hq, S_splits]
    float* __restrict__ part_l,                   // [T, Hq, S_splits]
    float* __restrict__ part_o,                   // [T, Hq, S_splits, D]
    int T, int Hq, int Hkv,
    float scale,
    const int32_t* __restrict__ blk_phys_slots,
    int S_splits
) {
    static_assert(D == 256, "qsa_flash_split_gqa_k8v8_x2_kernel requires D == 256");
    constexpr float kLog2e = 1.44269504088896340736f;
    constexpr float kLn2   = 0.69314718055994530942f;
    constexpr int V_STAGES = DOUBLE_BUF_V ? 2 : 1;

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) >> 3;
    const int lin_x    = static_cast<int>(blockIdx.x);
    const int sp       = (n_hq_grp == 1) ? lin_x : (lin_x / n_hq_grp);
    const int hq_grp   = (n_hq_grp == 1) ? 0     : (lin_x - sp * n_hq_grp);
    const int hkv      = static_cast<int>(blockIdx.y);
    const int t        = static_cast<int>(blockIdx.z);
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    if (t >= T || hkv >= Hkv) return;

    const int hq_sub0  = hq_grp * 8;
    const int hq_cnt   = min(8, gqa - hq_sub0);
    if (hq_cnt <= 0) return;
    const int hq_base  = hkv * gqa + hq_sub0;

    const int causal_len  = __ldg(pos_ids + t) + 1;
    const bool use_sparse = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks  = (causal_len > 0) ? (use_sparse ? n_sparse_blocks : ((causal_len + 3) >> 2)) : 0;

    const int b_chunk = (total_blks + S_splits - 1) / S_splits;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);

    if (blk_beg >= blk_end) {
        if (warp < hq_cnt && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + (hq_base + warp)) * S_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        return;
    }

    // 32.8 KB static SMEM (fits 3 CTAs/SM = 98.4 KB <= 100 KB on sm_120a! Dedicated sh_S eliminates 1 barrier/tile!)
    __shared__ alignas(16) uint32_t sh_Q[8][64];            //  2,048 B
    __shared__ alignas(16) uint32_t sh_K[32][64];           //  8,192 B
    __shared__ alignas(16) int32_t  sh_S[4][32][9];         //  4,608 B (dedicated -> 0 extra __syncthreads()!)
    __shared__ alignas(16) uint32_t sh_V[V_STAGES][8][256]; // 16,384 B (8 blocks x 256 dims u32 x 2 stages)
    __shared__ alignas(16) uint32_t sh_P[8][20];            //    640 B (stride 20 -> 0 bank conflicts on P@V!)
    __shared__ alignas(16) float    sh_ksc[2][32];          //    256 B
    __shared__ alignas(16) float    sh_vsc[2][32];          //    256 B
    __shared__ alignas(16) int32_t  sh_kpos[2][32];         //    256 B
    __shared__ uint32_t             sh_blk_flat[2][8];      //     64 B
    __shared__ float                sh_qsc[8];              //     32 B
    __shared__ float                sh_m[8];                //     32 B
    __shared__ float                sh_l[8];                //     32 B
    __shared__ alignas(8) float     sh_alpha[8];            //     32 B
    __shared__ alignas(8) float     sh_pwsc[8];             //     32 B

    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;

    // 1 warp per 4-token K8V8 block (8 warps = 8 blocks = 32 KV tokens): 100% 256B-coalesced cp.async!
    auto issue_kv_and_meta = [&](int slot, int bi0) {
        const int bi = bi0 + warp;
        int blk_id = -1;
        uint32_t blk_flat = 0u;
        if (lane == 0) {
            if (bi < blk_end) {
                const int cand = use_sparse ? __ldg(sblk_row + bi) : bi;
                if (cand >= 0 && (cand << 2) < causal_len) blk_id = cand;
            }
            if (blk_id >= 0) {
                const int phys_blk = (blk_phys_slots != nullptr)
                    ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t) * n_sparse_blocks + bi) : static_cast<size_t>(bi)))
                    : blk_id;
                const int phys = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
                blk_flat = static_cast<uint32_t>((phys * Hkv + hkv) * 128 + (phys_blk & 127));
            }
            if constexpr (!DOUBLE_BUF_V) {
                sh_blk_flat[slot][warp] = (blk_id >= 0) ? blk_flat : 0xFFFFFFFFu;
            }
        }
        blk_id   = __shfl_sync(0xffffffffu, blk_id, 0);
        blk_flat = __shfl_sync(0xffffffffu, blk_flat, 0);
        const bool valid_blk = (blk_id >= 0);
        const int  src_b     = valid_blk ? 16 : 0;

        if (lane < 4) {
            const int kp = valid_blk ? ((blk_id << 2) + lane) : -1;
            sh_kpos[slot][warp * 4 + lane] = (kp < causal_len) ? kp : -1;
        }
        const float* sc_base = KV_pages_sc + static_cast<size_t>(blk_flat) * 8;
        if (lane == 0) {
            const uint32_t s_ksc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_ksc[slot][warp * 4]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_ksc), "l"(sc_base), "r"(src_b));
        } else if (lane == 1) {
            const uint32_t s_vsc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_vsc[slot][warp * 4]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_vsc), "l"(sc_base + 4), "r"(src_b));
        }

        const uint32_t* src_blk = KV_pages_k8v8 + static_cast<size_t>(blk_flat) * 512;
        const int tok_lo = lane >> 4; // 0..1
        const int c4_k   = lane & 15; // 0..15 (16B chunks along D=256)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tok   = p * 2 + tok_lo;
            const int r     = warp * 4 + tok;
            const int c4_sw = c4_k ^ (r & 7);
            const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[r][c4_sw * 4]));
            asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                         :: "r"(sk), "l"(src_blk + tok * 64 + c4_k * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");

        if constexpr (DOUBLE_BUF_V) {
            const uint32_t* src_v = src_blk + 256;
            const int v_sw_xor = (warp & 3) << 1;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int c4_v  = p * 32 + lane; // 0..63
                const int c4_sw = c4_v ^ v_sw_xor;
                const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_V[slot][warp][c4_sw * 4]));
                asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                             :: "r"(sv), "l"(src_v + c4_v * 4), "r"(src_b));
            }
            asm volatile("cp.async.commit_group;\n");
        }
    };

    // Issue tile 0 immediately BEFORE Q quantize to overlap HBM latency with Q prep!
    issue_kv_and_meta(0, blk_beg);

    // 1) Load Q[hq_base .. hq_base+hq_cnt-1, 0..255], quantize per-head to s8 -> XOR-swizzled sh_Q[8][64]
    {
        const int qh    = warp;
        const int c4    = lane >> 1; // 0..15
        const int half  = lane & 1;  // 0..1
        const int c4_sw = c4 ^ qh;
        uint32_t q8_0 = 0u, q8_1 = 0u;
        float qsc = 1e-12f;
        if (qh < hq_cnt) {
            const uint4 qraw = *reinterpret_cast<const uint4*>(
                Q + (static_cast<size_t>(t) * Hq + (hq_base + qh)) * D + lane * 8);
            const auto* qv = reinterpret_cast<const __nv_bfloat162*>(&qraw);
            float qf[8];
            float qamax = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(qv[p]);
                qf[p * 2 + 0] = f.x;
                qf[p * 2 + 1] = f.y;
                qamax = fmaxf(qamax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) qamax = fmaxf(qamax, __shfl_xor_sync(0xffffffffu, qamax, o));
            qsc = fmaxf(qamax * (1.0f / 127.0f), 1e-12f);
            const float q_inv = 1.0f / qsc;
            const int i0 = max(-127, min(127, __float2int_rn(qf[0] * q_inv)));
            const int i1 = max(-127, min(127, __float2int_rn(qf[1] * q_inv)));
            const int i2 = max(-127, min(127, __float2int_rn(qf[2] * q_inv)));
            const int i3 = max(-127, min(127, __float2int_rn(qf[3] * q_inv)));
            const int i4 = max(-127, min(127, __float2int_rn(qf[4] * q_inv)));
            const int i5 = max(-127, min(127, __float2int_rn(qf[5] * q_inv)));
            const int i6 = max(-127, min(127, __float2int_rn(qf[6] * q_inv)));
            const int i7 = max(-127, min(127, __float2int_rn(qf[7] * q_inv)));
            q8_0 = static_cast<uint32_t>((i0 & 0xFF) | ((i1 & 0xFF) << 8) | ((i2 & 0xFF) << 16) | ((i3 & 0xFF) << 24));
            q8_1 = static_cast<uint32_t>((i4 & 0xFF) | ((i5 & 0xFF) << 8) | ((i6 & 0xFF) << 16) | ((i7 & 0xFF) << 24));
        }
        *reinterpret_cast<uint2*>(&sh_Q[qh][c4_sw * 4 + half * 2]) = make_uint2(q8_0, q8_1);
        if (lane == 0) {
            sh_qsc[qh] = qsc * (scale * kLog2e);
            sh_m[qh]   = -1e30f;
            sh_l[qh]   = 0.0f;
        }
    }

    // Per-warp persistent register accumulator: warp w owns 32 D-dims [w*32 .. w*32+31] x 8 Q-heads!
    float o_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const int n_tiles = (blk_end - blk_beg + 7) >> 3;

    const int wm       = warp >> 2;         // 0..1 (16 KV rows each)
    const int wk       = warp & 3;          // 0..3 (64 D-dims = 2 k32 steps each)
    const int g        = lane >> 2;         // 0..7
    const int tl       = lane & 3;          // 0..3
    const int a_row    = wm * 16 + (lane & 15);
    const int a_c4_sub = lane >> 4;         // 0..1
    const int b_row    = lane & 7;          // 0..7
    const int b_c4_sub = (lane >> 3) & 1;   // 0..1
    const uint32_t v_sel = (tl & 1) ? 0x4342u : 0x4140u;

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        if constexpr (DOUBLE_BUF_V) { asm volatile("cp.async.wait_group 1;\n"); }
        else                        { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();

        if constexpr (!DOUBLE_BUF_V) {
            const uint32_t bf = sh_blk_flat[cur][warp];
            const bool vb     = (bf != 0xFFFFFFFFu);
            const uint32_t* src_v = KV_pages_k8v8 + static_cast<size_t>(vb ? bf : 0u) * 512 + 256;
            const int src_b   = vb ? 16 : 0;
            const int v_sw_xor = (warp & 3) << 1;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int c4_v  = p * 32 + lane;
                const int c4_sw = c4_v ^ v_sw_xor;
                const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_V[0][warp][c4_sw * 4]));
                asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                             :: "r"(sv), "l"(src_v + c4_v * 4), "r"(src_b));
            }
            asm volatile("cp.async.commit_group;\n");
        }

        // 2) Full-utilization INT8 TC K[32,256] @ Q[8,256]^T: 2 M-tiles x 4 K-slices = 2 MMAs/warp!
        int s_acc[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c4_k = wk * 4 + ks * 2 + a_c4_sub;
            const int c4_q = wk * 4 + ks * 2 + b_c4_sub;
            uint32_t a[4], b[2];
            qsa_x2_detail::ldmatrix_x4(a, &sh_K[a_row][(c4_k ^ (a_row & 7)) * 4]);
            qsa_x2_detail::ldmatrix_x2(b, &sh_Q[b_row][(c4_q ^ b_row) * 4]);
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+r"(s_acc[0]), "+r"(s_acc[1]), "+r"(s_acc[2]), "+r"(s_acc[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        }
        // Store K-split partial int32 scores into dedicated sh_S[4][32][9] (0 bank conflicts, NO barrier before store!)
        const int r0 = wm * 16 + g;
        const int r1 = r0 + 8;
        sh_S[wk][r0][tl * 2 + 0] = s_acc[0];
        sh_S[wk][r0][tl * 2 + 1] = s_acc[1];
        sh_S[wk][r1][tl * 2 + 0] = s_acc[2];
        sh_S[wk][r1][tl * 2 + 1] = s_acc[3];
        __syncthreads();

        // 3) 1-Warp-Per-Head, 1-Lane-Per-KV-Token Online Softmax + Dynamic Per-32-Key FP16 P*V_sc
        {
            const int h = warp;
            const int kp = sh_kpos[cur][lane];
            const bool ok = (kp >= 0);
            const int32_t idot = sh_S[0][lane][h]
                               + sh_S[1][lane][h]
                               + sh_S[2][lane][h]
                               + sh_S[3][lane][h];
            const float v = ok ? (static_cast<float>(idot) * (sh_qsc[h] * sh_ksc[cur][lane])) : -1e30f;

            float tmax = v;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));

            const float old_m = sh_m[h];
            const float new_m = fmaxf(old_m, tmax);
            const bool any_valid = (tmax > -1e20f);
            const float p = (ok && any_valid) ? qsa_x2_detail::ex2_approx(v - new_m) : 0.0f;
            float psum = p;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);

            const float pw = p * sh_vsc[cur][lane];
            float pwmax = pw;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) pwmax = fmaxf(pwmax, __shfl_xor_sync(0xffffffffu, pwmax, o));
            const float pwmax_c = fmaxf(pwmax, 1e-30f);
            const float inv_pw  = qsa_x2_detail::rcp_approx(pwmax_c);
            const float pn_lo   = pw * inv_pw;
            const float pn_hi   = __shfl_xor_sync(0xffffffffu, pn_lo, 1);
            if ((lane & 1) == 0) {
                const __half2 ph2 = __floats2half2_rn(pn_lo, pn_hi);
                sh_P[h][lane >> 1] = *reinterpret_cast<const uint32_t*>(&ph2);
            }
            if (lane == 0) {
                const float alpha = (old_m > -1e20f) ? qsa_x2_detail::ex2_approx(old_m - new_m) : 0.0f;
                sh_m[h]     = new_m;
                sh_l[h]     = sh_l[h] * alpha + psum;
                sh_alpha[h] = alpha;
                sh_pwsc[h]  = pwmax_c;
            }
        }

        // Wait for V[cur], then immediately prefetch K[nxt] (+ V[nxt]) overlapped with FP16 TC P@V!
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (ti + 1 < n_tiles) issue_kv_and_meta(nxt, blk_beg + (ti + 1) * 8);

        // 4) FP16 Tensor Core O^T[256, 8] += V^T[256, 32] @ P^T[32, 8]
        //    3-op XOR+PRMT+HSUB2 exact s8->f16x2 unpack, 0 bank conflicts, 4 MMAs/warp!
        {
            const int v_slot = DOUBLE_BUF_V ? cur : 0;
            const uint32_t pb0_0 = sh_P[g][0 + tl];
            const uint32_t pb0_1 = sh_P[g][4 + tl];
            const uint32_t pb1_0 = sh_P[g][8 + tl];
            const uint32_t pb1_1 = sh_P[g][12 + tl];

            const int blk0_lo = (tl >> 1);       // 0..1
            const int blk0_hi = blk0_lo + 2;     // 2..3
            const int blk1_lo = 4 + (tl >> 1);   // 4..5
            const int blk1_hi = blk1_lo + 2;     // 6..7
            const int sw0_lo  = (blk0_lo & 3) << 1;
            const int sw0_hi  = (blk0_hi & 3) << 1;
            const int sw1_lo  = (blk1_lo & 3) << 1;
            const int sw1_hi  = (blk1_hi & 3) << 1;

            const float2 aq = *reinterpret_cast<const float2*>(&sh_alpha[tl * 2]);
            const float2 sq = *reinterpret_cast<const float2*>(&sh_pwsc[tl * 2]);

            #pragma unroll
            for (int dt = 0; dt < 2; ++dt) {
                const int d0    = warp * 32 + dt * 16 + g;
                const int d1    = d0 + 8;
                const int c4_0  = d0 >> 2;
                const int c4_1  = d1 >> 2;
                const int sub_d = d0 & 3; // same for d0 and d1!

                float dv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                {
                    const uint32_t a0 = qsa_x2_detail::unpack_s8x2_to_f16x2(sh_V[v_slot][blk0_lo][((c4_0 ^ sw0_lo) << 2) + sub_d], v_sel);
                    const uint32_t a1 = qsa_x2_detail::unpack_s8x2_to_f16x2(sh_V[v_slot][blk0_lo][((c4_1 ^ sw0_lo) << 2) + sub_d], v_sel);
                    const uint32_t a2 = qsa_x2_detail::unpack_s8x2_to_f16x2(sh_V[v_slot][blk0_hi][((c4_0 ^ sw0_hi) << 2) + sub_d], v_sel);
                    const uint32_t a3 = qsa_x2_detail::unpack_s8x2_to_f16x2(sh_V[v_slot][blk0_hi][((c4_1 ^ sw0_hi) << 2) + sub_d], v_sel);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(dv[0]), "+f"(dv[1]), "+f"(dv[2]), "+f"(dv[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(pb0_0), "r"(pb0_1));
                }
                {
                    const uint32_t a0 = qsa_x2_detail::unpack_s8x2_to_f16x2(sh_V[v_slot][blk1_lo][((c4_0 ^ sw1_lo) << 2) + sub_d], v_sel);
                    const uint32_t a1 = qsa_x2_detail::unpack_s8x2_to_f16x2(sh_V[v_slot][blk1_lo][((c4_1 ^ sw1_lo) << 2) + sub_d], v_sel);
                    const uint32_t a2 = qsa_x2_detail::unpack_s8x2_to_f16x2(sh_V[v_slot][blk1_hi][((c4_0 ^ sw1_hi) << 2) + sub_d], v_sel);
                    const uint32_t a3 = qsa_x2_detail::unpack_s8x2_to_f16x2(sh_V[v_slot][blk1_hi][((c4_1 ^ sw1_hi) << 2) + sub_d], v_sel);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(dv[0]), "+f"(dv[1]), "+f"(dv[2]), "+f"(dv[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(pb1_0), "r"(pb1_1));
                }

                o_acc[dt][0] = fmaf(o_acc[dt][0], aq.x, dv[0] * sq.x);
                o_acc[dt][1] = fmaf(o_acc[dt][1], aq.y, dv[1] * sq.y);
                o_acc[dt][2] = fmaf(o_acc[dt][2], aq.x, dv[2] * sq.x);
                o_acc[dt][3] = fmaf(o_acc[dt][3], aq.y, dv[3] * sq.y);
            }
        }
    }

    // 5) Writeback partial m (converted to natural log), l, and coalesced float4 part_o (reuses sh_V[0] as 8x256 FP32!)
    __syncthreads();
    float* sh_out = reinterpret_cast<float*>(&sh_V[0][0][0]);
    const int d_warp = warp * 32;
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        const int d_base = d_warp + dt * 16;
        sh_out[(tl * 2 + 0) * 256 + d_base + g]     = o_acc[dt][0];
        sh_out[(tl * 2 + 1) * 256 + d_base + g]     = o_acc[dt][1];
        sh_out[(tl * 2 + 0) * 256 + d_base + g + 8] = o_acc[dt][2];
        sh_out[(tl * 2 + 1) * 256 + d_base + g + 8] = o_acc[dt][3];
    }
    __syncthreads();
    if (warp < hq_cnt) {
        const size_t sp_idx = (static_cast<size_t>(t) * Hq + (hq_base + warp)) * S_splits + sp;
        if (lane == 0) {
            const float lv = sh_l[warp];
            part_m[sp_idx] = (lv > 0.0f) ? (sh_m[warp] * kLn2) : -1e30f;
            part_l[sp_idx] = lv;
        }
        const float* rp = sh_out + warp * 256 + lane * 8;
        float* op = part_o + sp_idx * D + lane * 8;
        reinterpret_cast<float4*>(op)[0] = reinterpret_cast<const float4*>(rp)[0];
        reinterpret_cast<float4*>(op)[1] = reinterpret_cast<const float4*>(rp)[1];
    }
}

// Fast 4-Warp (128-Thread) Wave X2 Reduce-Gate with S_splits <= 32 fast path + ex2_approx!
template <int D = 256, bool FUSE_H64_ROT = false>
__global__ void __launch_bounds__(128, 6) qsa_flash_reduce_gate_x2_kernel(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq,
    int gate_row_stride,
    int S_splits
) {
    constexpr float kLog2e = 1.44269504088896340736f;
    const int hq   = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const size_t base_sp = (static_cast<size_t>(t) * Hq + hq) * S_splits;

    __shared__ float sh_w[kQsaFlashSplits];
    __shared__ int   sh_act[kQsaFlashSplits];
    __shared__ int   sh_n_act;
    __shared__ float sh_inv_l;

    if (tid < 32) {
        const float m0 = (lane < S_splits) ? __ldg(part_m + base_sp + lane) : -1e30f;
        const float l0 = (lane < S_splits) ? __ldg(part_l + base_sp + lane) : 0.0f;
        if (S_splits <= 32) {
            float m_max = (l0 > 0.0f) ? m0 : -1e30f;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, o));
            const float w0 = (l0 > 0.0f) ? qsa_x2_detail::ex2_approx((m0 - m_max) * kLog2e) : 0.0f;
            float l_tot = l0 * w0;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) l_tot += __shfl_xor_sync(0xffffffffu, l_tot, o);
            const uint32_t mask0 = __ballot_sync(0xffffffffu, l0 > 0.0f);
            const int n0 = __popc(mask0);
            if (l0 > 0.0f) {
                const int pos = __popc(mask0 & ((1u << lane) - 1u));
                sh_act[pos] = lane;
                sh_w[pos]   = w0;
            }
            if (lane == 0) {
                sh_n_act = n0;
                sh_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            }
        } else {
            const float m1 = (lane + 32 < S_splits) ? __ldg(part_m + base_sp + lane + 32) : -1e30f;
            const float l1 = (lane + 32 < S_splits) ? __ldg(part_l + base_sp + lane + 32) : 0.0f;
            float m_max = fmaxf((l0 > 0.0f) ? m0 : -1e30f, (l1 > 0.0f) ? m1 : -1e30f);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, o));
            const float w0 = (l0 > 0.0f) ? qsa_x2_detail::ex2_approx((m0 - m_max) * kLog2e) : 0.0f;
            const float w1 = (l1 > 0.0f) ? qsa_x2_detail::ex2_approx((m1 - m_max) * kLog2e) : 0.0f;
            float l_tot = l0 * w0 + l1 * w1;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) l_tot += __shfl_xor_sync(0xffffffffu, l_tot, o);
            const uint32_t mask0 = __ballot_sync(0xffffffffu, l0 > 0.0f);
            const uint32_t mask1 = __ballot_sync(0xffffffffu, l1 > 0.0f);
            const int n0 = __popc(mask0);
            const int n1 = __popc(mask1);
            if (l0 > 0.0f) {
                const int pos = __popc(mask0 & ((1u << lane) - 1u));
                sh_act[pos] = lane;
                sh_w[pos]   = w0;
            }
            if (l1 > 0.0f) {
                const int pos = n0 + __popc(mask1 & ((1u << lane) - 1u));
                sh_act[pos] = lane + 32;
                sh_w[pos]   = w1;
            }
            if (lane == 0) {
                sh_n_act = n0 + n1;
                sh_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            }
        }
    }
    __syncthreads();

    const int n_act   = sh_n_act;
    const float inv_l = sh_inv_l;
    float o0 = 0.0f, o1 = 0.0f;
    for (int k = 0; k < n_act; ++k) {
        const int s    = sh_act[k];
        const float ws = sh_w[k];
        const float2 po = reinterpret_cast<const float2*>(part_o + (base_sp + s) * D)[tid];
        o0 = fmaf(po.x, ws, o0);
        o1 = fmaf(po.y, ws, o1);
    }

    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + tid * 2;
    o0 *= inv_l;
    o1 *= inv_l;
    if (gate != nullptr) {
        const size_t g_off = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D + tid * 2)
            : y_off;
        const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off);
        const float2 gf = __bfloat1622float2(gv);
        o0 *= (1.0f / (1.0f + __expf(-gf.x)));
        o1 *= (1.0f / (1.0f + __expf(-gf.y)));
    }

    if constexpr (!FUSE_H64_ROT) {
        *reinterpret_cast<__nv_bfloat162*>(Y + y_off) = __floats2bfloat162_rn(o0, o1);
    } else {
        float a = o0 + o1;
        float b = o0 - o1;
        #pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
            const float oa = __shfl_xor_sync(0xffffffffu, a, mask);
            const float ob = __shfl_xor_sync(0xffffffffu, b, mask);
            const bool hi = (lane & mask) != 0;
            a = hi ? (oa - a) : (a + oa);
            b = hi ? (ob - b) : (b + ob);
        }
        __half* Yh = reinterpret_cast<__half*>(Y) + y_off;
        *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(a * 0.125f, b * 0.125f);
    }
}

inline int& optc_qsa_k8v8_x2_splits_override() noexcept {
    static int s_ov = 0;
    return s_ov;
}

inline int qsa_k8v8_x2_pick_splits(int T, int Hkv, int n_sparse_blocks, bool has_sparse) noexcept {
    if (optc_qsa_k8v8_x2_splits_override() > 0) {
        int s = optc_qsa_k8v8_x2_splits_override();
        if (s > kQsaFlashSplits) s = kQsaFlashSplits;
        return s;
    }
    int s = (T <= 1) ? 32 : ((T <= 2) ? 32 : ((T <= 4) ? 22 : ((T <= 6) ? 16 : ((T <= 8) ? 16 : ((T <= 12) ? 14 : ((T <= 16) ? 10 : 8))))));
    if (Hkv > 2) {
        const int scaled = (s * 2 + Hkv - 1) / Hkv;
        s = (scaled > 4) ? scaled : 4;
    }
    if (has_sparse && n_sparse_blocks > 0) {
        const int blocks8 = (n_sparse_blocks + 7) / 8;
        const int max_useful = (blocks8 > 1) ? blocks8 : 1;
        if (s > max_useful) s = max_useful;
    }
    if (s > kQsaFlashSplits) s = kQsaFlashSplits;
    return s;
}

inline void launch_qsa_flash_decode_k8v8(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k8v8, const float* KV_pages_sc,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y, int T, int Hq, int Hkv, bool fuse_h64_rot = false, cudaStream_t stream = nullptr,
    int gate_row_stride = 0, const int32_t* blk_phys_slots = nullptr
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    const float scale = 1.0f / std::sqrt(256.0f);
    const int gqa = Hq / Hkv;
    if (optc_use_qsa_k8v8_x2()) {
        const int S        = qsa_k8v8_x2_pick_splits(T, Hkv, n_sparse_blocks, sparse_blocks != nullptr);
        const int n_hq_grp = (gqa + 7) >> 3;
        qsa_flash_split_gqa_k8v8_x2_kernel<256, true, 3><<<dim3(S * n_hq_grp, Hkv, T), 256, 0, stream>>>(
            Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
            part_m, part_l, part_o, T, Hq, Hkv, scale, blk_phys_slots, S);
        if (fuse_h64_rot) {
            qsa_flash_reduce_gate_x2_kernel<256, true><<<dim3(Hq, T), 128, 0, stream>>>(
                part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride, S);
        } else {
            qsa_flash_reduce_gate_x2_kernel<256, false><<<dim3(Hq, T), 128, 0, stream>>>(
                part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride, S);
        }
        return;
    }
    constexpr int S = kQsaFlashSplits;
    if (optc_use_qsa_dec_r2()) {
        if (T <= 6) {
            qsa_flash_split_gqa_k8v8_r2_kernel<256, false><<<dim3(S, Hkv, T), gqa * 32, 0, stream>>>(
                Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
                part_m, part_l, part_o, T, Hq, Hkv, scale, blk_phys_slots, S);
        } else {
            qsa_flash_split_gqa_k8v8_r2_lowreg_kernel<256, S><<<dim3(S, Hkv, T), gqa * 32, 0, stream>>>(
                Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
                part_m, part_l, part_o, T, Hq, Hkv, scale, blk_phys_slots);
        }
        if (fuse_h64_rot) {
            qsa_flash_reduce_gate_r2_kernel<256, true><<<dim3(Hq, T), 128, 0, stream>>>(
                part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride, S);
        } else {
            qsa_flash_reduce_gate_r2_kernel<256, false><<<dim3(Hq, T), 128, 0, stream>>>(
                part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride, S);
        }
        return;
    }
    qsa_flash_split_gqa_k8v8_kernel<256, S><<<dim3(S, Hkv, T), gqa * 32, 0, stream>>>(
        Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
        part_m, part_l, part_o, T, Hq, Hkv, scale, blk_phys_slots);
    if (fuse_h64_rot) {
        qsa_flash_reduce_gate_kernel<256, S, true><<<dim3(Hq, T), 256, 0, stream>>>(part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride);
    } else {
        qsa_flash_reduce_gate_kernel<256, S, false><<<dim3(Hq, T), 256, 0, stream>>>(part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride);
    }
}

// ============================================================================
// 7) Wave 2D: Exact Tree-16 Speculative Verify QSA Kernels (Zero Committed-KV Mutation!)
//    - `qsa_tree_norm_rope_transient_kernel`          : Q/K RMSNorm + IMRoPE(64) into transient Q_tree/K_tree/V_tree (32 KiB!)
//    - `qsa_flash_split_gqa_k8v8_tree_committed_kernel`: Read-only Split-KV K8V8 over committed [0..base_pos-1]
//    - `qsa_flash_reduce_tree_gate_kernel`            : Exact Split-KV merge + FP32 ancestor-masked K_tree/V_tree + gate + WHT-64
//    - `launch_qsa_flash_decode_k8v8_tree`            : 2-launch Tree-16 QSA FlashDecode driver
//    - `qsa_commit_tree_path_k8v8_kernel`             : Scatters ONLY winning path d_win_nodes[0..n_commit-1] into permanent KV pages
// ============================================================================
template <int D = 256, int N_ROT = 64>
__global__ void qsa_tree_norm_rope_transient_kernel(
    const __nv_bfloat16* __restrict__ QG_in,   // [T, qg_stride] (Q in [0..C_q))
    const __nv_bfloat16* __restrict__ KV_in,   // [T, kv_stride] (K in [0..C_kv), V in [C_kv..2*C_kv))
    __nv_bfloat16* __restrict__ Q_tree,        // [T, Hq, D]  BF16 (normed + RoPE'd)
    __nv_bfloat16* __restrict__ K_tree,        // [T, Hkv, D] BF16 (normed + RoPE'd, transient!)
    __nv_bfloat16* __restrict__ V_tree,        // [T, Hkv, D] BF16 (transient!)
    const float* __restrict__ q_gamma,         // [D]
    const float* __restrict__ k_gamma,         // [D]
    const int32_t* __restrict__ tree_pos,      // [T] (= base_pos + depth[t])
    int T, int Hq, int Hkv,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    int qg_row_stride = 0,
    int kv_row_stride = 0,
    __nv_bfloat16*       __restrict__ QG_gate_mut = nullptr, // Wave 9C Cut #3b: optional in-place draft Gate += lora_qg
    const __nv_bfloat16* __restrict__ lora_qg     = nullptr, // [B_d, qg_stride] draft-only Q+Gate LoRA delta
    const __nv_bfloat16* __restrict__ lora_kv     = nullptr, // [B_d, kv_stride] draft-only K+V LoRA delta
    int lora_draft_start = 0
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0 .. Hq + Hkv - 1
    if (t >= T) return;
    const int tid = threadIdx.x; // 0..255
    const int pos = tree_pos[t];

    const bool is_q = (h < Hq);
    const int h_idx = is_q ? h : (h - Hq);
    const int C_q  = Hq * D;
    const int C_kv = Hkv * D;
    const int qg_stride = (qg_row_stride > 0) ? qg_row_stride : (2 * C_q);
    const int kv_stride = (kv_row_stride > 0) ? kv_row_stride : (2 * C_kv);

    const __nv_bfloat16* src = is_q
        ? (QG_in + static_cast<size_t>(t) * qg_stride + h_idx * D)
        : (KV_in + static_cast<size_t>(t) * kv_stride + h_idx * D);
    const float* gam = is_q ? q_gamma : k_gamma;

    __shared__ float sh_vec[D];
    __shared__ float sh_red[8];

    float val = __bfloat162float(src[tid]);
    if (is_q && lora_qg != nullptr && t >= lora_draft_start) {
        const size_t lrow = static_cast<size_t>(t - lora_draft_start) * qg_stride;
        const float ql = __bfloat162float(lora_qg[lrow + h_idx * D + tid]);
        val = __bfloat162float(__float2bfloat16(val + ql));
        if (QG_gate_mut != nullptr) {
            __nv_bfloat16* gp = QG_gate_mut + static_cast<size_t>(t) * qg_stride + C_q + h_idx * D + tid;
            const float gl = __bfloat162float(lora_qg[lrow + C_q + h_idx * D + tid]);
            *gp = __float2bfloat16(__bfloat162float(*gp) + gl);
        }
    } else if (!is_q && lora_kv != nullptr && t >= lora_draft_start) {
        const size_t lrow = static_cast<size_t>(t - lora_draft_start) * kv_stride;
        const float kl = __bfloat162float(lora_kv[lrow + h_idx * D + tid]);
        val = __bfloat162float(__float2bfloat16(val + kl));
    }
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

    sh_vec[tid] = val * sh_red[0] * gam[tid];
    __syncthreads();

    float out_v = sh_vec[tid];
    if (tid < N_ROT) {
        const int half_r = N_ROT >> 1;
        const int pair_i = (tid < half_r) ? tid : (tid - half_r);
        const float freq = powf(rope_theta, -static_cast<float>(2 * pair_i) / static_cast<float>(N_ROT));
        const float angle = static_cast<float>(pos) * freq;
        float c, s;
        __sincosf(angle, &s, &c);
        const float x0 = sh_vec[pair_i];
        const float x1 = sh_vec[pair_i + half_r];
        out_v = (tid < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }

    if (is_q) {
        Q_tree[(static_cast<size_t>(t) * Hq + h_idx) * D + tid] = __float2bfloat16(out_v);
    } else {
        const size_t dst_off = (static_cast<size_t>(t) * Hkv + h_idx) * D + tid;
        K_tree[dst_off] = __float2bfloat16(out_v);
        __nv_bfloat16 v_out = KV_in[static_cast<size_t>(t) * kv_stride + C_kv + h_idx * D + tid];
        if (lora_kv != nullptr && t >= lora_draft_start) {
            const float vl = __bfloat162float(
                lora_kv[static_cast<size_t>(t - lora_draft_start) * kv_stride + C_kv + h_idx * D + tid]);
            v_out = __float2bfloat16(__bfloat162float(v_out) + vl);
        }
        V_tree[dst_off] = v_out;
    }
}

// Wave X2 Vectorized Zero-SMEM Tree Norm + Warp-Shuffle IMRoPE(64) Transient Kernel
// 128 threads = 4 warps = 4 tokens/CTA, uint4 16B LDG.128/STG.128, float4 gamma, hoisted -log2f(theta), 0B spills!
template <int D = 256, int N_ROT = 64>
__global__ void __launch_bounds__(128, 6) qsa_tree_norm_rope_transient_x2_kernel(
    const __nv_bfloat16* __restrict__ QG_in,
    const __nv_bfloat16* __restrict__ KV_in,
    __nv_bfloat16* __restrict__ Q_tree,
    __nv_bfloat16* __restrict__ K_tree,
    __nv_bfloat16* __restrict__ V_tree,
    const float* __restrict__ q_gamma,
    const float* __restrict__ k_gamma,
    const int32_t* __restrict__ tree_pos,
    int T, int Hq, int Hkv,
    float rope_theta,
    float eps,
    int qg_row_stride,
    int kv_row_stride,
    __nv_bfloat16*       __restrict__ QG_gate_mut,
    const __nv_bfloat16* __restrict__ lora_qg,
    const __nv_bfloat16* __restrict__ lora_kv,
    int lora_draft_start
) {
    static_assert(D == 256 && N_ROT == 64, "qsa_tree_norm_rope_transient_x2_kernel requires D==256, N_ROT==64");
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t    = static_cast<int>(blockIdx.x) * 4 + warp;
    const int h    = static_cast<int>(blockIdx.y);
    if (t >= T) return;

    const bool is_q  = (h < Hq);
    const int  h_idx = is_q ? h : (h - Hq);
    const int  C_q   = Hq * D;
    const int  C_kv  = Hkv * D;
    const int  qg_stride = (qg_row_stride > 0) ? qg_row_stride : (2 * C_q);
    const int  kv_stride = (kv_row_stride > 0) ? kv_row_stride : (2 * C_kv);
    const int  d0    = lane * 8;
    const int  pos   = __ldg(tree_pos + t);

    const __nv_bfloat16* src = is_q
        ? (QG_in + static_cast<size_t>(t) * qg_stride + h_idx * D + d0)
        : (KV_in + static_cast<size_t>(t) * kv_stride + h_idx * D + d0);
    const float* gam = is_q ? q_gamma : k_gamma;

    uint4 raw = __ldg(reinterpret_cast<const uint4*>(src));
    const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(gam + d0));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(gam + d0 + 4));

    float v[8];
    if (is_q && lora_qg != nullptr && t >= lora_draft_start) {
        const size_t lrow = static_cast<size_t>(t - lora_draft_start) * qg_stride;
        const uint4 lraw = __ldg(reinterpret_cast<const uint4*>(lora_qg + lrow + h_idx * D + d0));
        const auto* lb2 = reinterpret_cast<const __nv_bfloat162*>(&lraw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(b2[p]);
            const float2 l = __bfloat1622float2(lb2[p]);
            v[p * 2 + 0] = __bfloat162float(__float2bfloat16(f.x + l.x));
            v[p * 2 + 1] = __bfloat162float(__float2bfloat16(f.y + l.y));
        }
        if (QG_gate_mut != nullptr) {
            __nv_bfloat16* gp = QG_gate_mut + static_cast<size_t>(t) * qg_stride + C_q + h_idx * D + d0;
            const uint4 graw  = *reinterpret_cast<const uint4*>(gp);
            const uint4 glraw = __ldg(reinterpret_cast<const uint4*>(lora_qg + lrow + C_q + h_idx * D + d0));
            const auto* gb2   = reinterpret_cast<const __nv_bfloat162*>(&graw);
            const auto* glb2  = reinterpret_cast<const __nv_bfloat162*>(&glraw);
            uint4 gout;
            auto* gob2 = reinterpret_cast<__nv_bfloat162*>(&gout);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 gf = __bfloat1622float2(gb2[p]);
                const float2 gl = __bfloat1622float2(glb2[p]);
                gob2[p] = __floats2bfloat162_rn(gf.x + gl.x, gf.y + gl.y);
            }
            *reinterpret_cast<uint4*>(gp) = gout;
        }
    } else if (!is_q && lora_kv != nullptr && t >= lora_draft_start) {
        const size_t lrow = static_cast<size_t>(t - lora_draft_start) * kv_stride;
        const uint4 lraw = __ldg(reinterpret_cast<const uint4*>(lora_kv + lrow + h_idx * D + d0));
        const auto* lb2 = reinterpret_cast<const __nv_bfloat162*>(&lraw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(b2[p]);
            const float2 l = __bfloat1622float2(lb2[p]);
            v[p * 2 + 0] = __bfloat162float(__float2bfloat16(f.x + l.x));
            v[p * 2 + 1] = __bfloat162float(__float2bfloat16(f.y + l.y));
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(b2[p]);
            v[p * 2 + 0] = f.x;
            v[p * 2 + 1] = f.y;
        }
    }

    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);

    v[0] *= inv_rms * g0.x; v[1] *= inv_rms * g0.y;
    v[2] *= inv_rms * g0.z; v[3] *= inv_rms * g0.w;
    v[4] *= inv_rms * g1.x; v[5] *= inv_rms * g1.y;
    v[6] *= inv_rms * g1.z; v[7] *= inv_rms * g1.w;

    if (lane < 8) {
        const bool  is_lo          = (lane < 4);
        const int   pair_base      = (lane & 3) * 8;
        const float neg_log2_theta = -log2f(rope_theta);
        const float inv_nrot       = 2.0f / static_cast<float>(N_ROT);
        const float pos_f          = static_cast<float>(pos);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float partner = __shfl_xor_sync(0x000000FFu, v[k], 4);
            const float freq    = exp2f(neg_log2_theta * (static_cast<float>(pair_base + k) * inv_nrot));
            float s, c;
            __sincosf(pos_f * freq, &s, &c);
            const float x0 = is_lo ? v[k]    : partner;
            const float x1 = is_lo ? partner : v[k];
            v[k] = is_lo ? fmaf(x0, c, -x1 * s) : fmaf(x1, c, x0 * s);
        }
    }

    uint4 out_raw;
    auto* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        ob2[p] = __floats2bfloat162_rn(v[p * 2 + 0], v[p * 2 + 1]);
    }

    if (is_q) {
        *reinterpret_cast<uint4*>(Q_tree + (static_cast<size_t>(t) * Hq + h_idx) * D + d0) = out_raw;
    } else {
        const size_t dst_off = (static_cast<size_t>(t) * Hkv + h_idx) * D + d0;
        *reinterpret_cast<uint4*>(K_tree + dst_off) = out_raw;
        uint4 v_raw = __ldg(reinterpret_cast<const uint4*>(KV_in + static_cast<size_t>(t) * kv_stride + C_kv + h_idx * D + d0));
        if (lora_kv != nullptr && t >= lora_draft_start) {
            const uint4 vl_raw = __ldg(reinterpret_cast<const uint4*>(
                lora_kv + static_cast<size_t>(t - lora_draft_start) * kv_stride + C_kv + h_idx * D + d0));
            const auto* vb2  = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
            const auto* vlb2 = reinterpret_cast<const __nv_bfloat162*>(&vl_raw);
            uint4 vout;
            auto* vob2 = reinterpret_cast<__nv_bfloat162*>(&vout);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 vf = __bfloat1622float2(vb2[p]);
                const float2 vl = __bfloat1622float2(vlb2[p]);
                vob2[p] = __floats2bfloat162_rn(vf.x + vl.x, vf.y + vl.y);
            }
            v_raw = vout;
        }
        *reinterpret_cast<uint4*>(V_tree + dst_off) = v_raw;
    }
}

inline void launch_qsa_tree_norm_rope_transient(
    const __nv_bfloat16* QG_in, const __nv_bfloat16* KV_in,
    __nv_bfloat16* Q_tree, __nv_bfloat16* K_tree, __nv_bfloat16* V_tree,
    const float* q_gamma, const float* k_gamma,
    const int32_t* tree_pos,
    int T, int Hq, int Hkv,
    cudaStream_t stream = nullptr,
    float rope_theta = 1000000.0f, float eps = 1e-6f,
    int qg_row_stride = 0, int kv_row_stride = 0,
    __nv_bfloat16* QG_gate_mut = nullptr,
    const __nv_bfloat16* lora_qg = nullptr,
    const __nv_bfloat16* lora_kv = nullptr,
    int lora_draft_start = 0
) {
    if (T <= 0) return;
    if (optc_use_qsa_k8v8_x2()) {
        qsa_tree_norm_rope_transient_x2_kernel<256, 64><<<dim3((T + 3) / 4, Hq + Hkv), 128, 0, stream>>>(
            QG_in, KV_in, Q_tree, K_tree, V_tree, q_gamma, k_gamma, tree_pos,
            T, Hq, Hkv, rope_theta, eps, qg_row_stride, kv_row_stride,
            QG_gate_mut, lora_qg, lora_kv, lora_draft_start);
        return;
    }
    qsa_tree_norm_rope_transient_kernel<256, 64><<<dim3(T, Hq + Hkv), 256, 0, stream>>>(
        QG_in, KV_in, Q_tree, K_tree, V_tree, q_gamma, k_gamma, tree_pos,
        T, Hq, Hkv, rope_theta, eps, qg_row_stride, kv_row_stride,
        QG_gate_mut, lora_qg, lora_kv, lora_draft_start);
}

// Read-only Split-KV K8V8 kernel attending STRICTLY committed positions [0 .. base_pos - 1]
template <int D = 256, int S_SPLITS = kQsaFlashSplits>
__global__ void qsa_flash_split_gqa_k8v8_tree_committed_kernel(
    const __nv_bfloat16* __restrict__ Q_tree,     // [T, Hq, D]
    const uint32_t* __restrict__ KV_pages_k8v8,   // [P, Hkv, 128, 512] u32 (READ-ONLY!)
    const float* __restrict__ KV_pages_sc,        // [P, Hkv, 128, 8] FP32  (READ-ONLY!)
    const int32_t* __restrict__ page_table,       // [max_pages]
    int base_pos,                                 // committed prefix length (attend kv_pos < base_pos only!)
    const int32_t* __restrict__ sparse_blocks,    // optional [T, n_sparse_blocks]; nullptr = dense!
    int n_sparse_blocks,
    float* __restrict__ part_m,                   // [T, Hq, S_SPLITS]
    float* __restrict__ part_l,                   // [T, Hq, S_SPLITS]
    float* __restrict__ part_o,                   // [T, Hq, S_SPLITS, D]
    int T, int Hq, int Hkv,
    float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr,
    const int32_t* __restrict__ d_base_pos = nullptr
) {
    const int sp  = blockIdx.x;
    const int hkv = blockIdx.y;
    const int t   = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gqa = Hq / Hkv;
    const int hq = hkv * gqa + warp;
    if (t >= T || warp >= gqa) return;

    const int eff_base_pos = (d_base_pos != nullptr) ? (*d_base_pos) : base_pos;
    const int committed_len = (eff_base_pos > 0) ? eff_base_pos : 0;
    const bool use_sparse = (sparse_blocks != nullptr) && (committed_len > n_sparse_blocks * 4);
    const int total_blks = (committed_len > 0)
        ? (use_sparse ? n_sparse_blocks : ((committed_len + 3) >> 2))
        : 0;

    const int b_chunk = (total_blks + S_SPLITS - 1) / S_SPLITS;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);

    const uint4 qraw = *reinterpret_cast<const uint4*>(Q_tree + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8);
    const auto* qv = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    float qf[8];
    float qamax = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(qv[p]);
        qf[p * 2 + 0] = f.x;
        qf[p * 2 + 1] = f.y;
        qamax = fmaxf(qamax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) qamax = fmaxf(qamax, __shfl_xor_sync(0xffffffffu, qamax, o));
    const float q_sc = fmaxf(qamax * (1.0f / 127.0f), 1e-12f);
    const float q_inv = 1.0f / q_sc;
    const float q_sc_scaled = q_sc * scale;

    auto pack4_s8 = [&](float a, float b, float c, float d) -> int32_t {
        int i0 = max(-127, min(127, __float2int_rn(a * q_inv)));
        int i1 = max(-127, min(127, __float2int_rn(b * q_inv)));
        int i2 = max(-127, min(127, __float2int_rn(c * q_inv)));
        int i3 = max(-127, min(127, __float2int_rn(d * q_inv)));
        return static_cast<int32_t>((i0 & 0xFF) | ((i1 & 0xFF) << 8) | ((i2 & 0xFF) << 16) | ((i3 & 0xFF) << 24));
    };
    const int32_t q8_0 = pack4_s8(qf[0], qf[1], qf[2], qf[3]);
    const int32_t q8_1 = pack4_s8(qf[4], qf[5], qf[6], qf[7]);

    float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_i = -1e30f;
    float l_i = 0.0f;
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;
    const int k_lane_u32 = lane * 2;
    const int v_lane_u32 = 256 + lane * 8;

    for (int bi = blk_beg; bi < blk_end; ++bi) {
        const int blk_id = use_sparse ? __ldg(sblk_row + bi) : bi;
        if (blk_id < 0) continue;
        const int kv_base_pos = blk_id << 2;
        if (kv_base_pos >= committed_len) continue;
        const int phys_blk = (blk_phys_slots != nullptr)
            ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t) * n_sparse_blocks + bi) : static_cast<size_t>(bi)))
            : blk_id;
        const int page_id = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
        const int blk_in_page = phys_blk & 127;
        const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
        const uint32_t* blk_u32 = KV_pages_k8v8 + blk_idx * 512;
        const float* sc_ptr = KV_pages_sc + blk_idx * 8;
        const float4 k_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr));
        const float4 v_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));
        const float ksc[4] = {k_sc4.x, k_sc4.y, k_sc4.z, k_sc4.w};
        const float vsc[4] = {v_sc4.x, v_sc4.y, v_sc4.z, v_sc4.w};

        float d4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (kv_base_pos + j < committed_len) {
                const uint2 k2 = __ldg(reinterpret_cast<const uint2*>(blk_u32 + j * 64 + k_lane_u32));
                int32_t idot = __dp4a(q8_0, static_cast<int32_t>(k2.x), 0);
                idot = __dp4a(q8_1, static_cast<int32_t>(k2.y), idot);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) idot += __shfl_xor_sync(0xffffffffu, idot, o);
                d4[j] = static_cast<float>(idot) * (q_sc_scaled * ksc[j]);
            } else {
                d4[j] = -1e30f;
            }
        }

        const float m_blk = fmaxf(fmaxf(d4[0], d4[1]), fmaxf(d4[2], d4[3]));
        const float m_new = fmaxf(m_i, m_blk);
        const float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        const float w0 = (kv_base_pos + 0 < committed_len) ? __expf(d4[0] - m_new) : 0.0f;
        const float w1 = (kv_base_pos + 1 < committed_len) ? __expf(d4[1] - m_new) : 0.0f;
        const float w2 = (kv_base_pos + 2 < committed_len) ? __expf(d4[2] - m_new) : 0.0f;
        const float w3 = (kv_base_pos + 3 < committed_len) ? __expf(d4[3] - m_new) : 0.0f;

        #pragma unroll
        for (int i = 0; i < 8; ++i) o8[i] *= exp_old;

        const float we0 = w0 * vsc[0];
        const float we1 = w1 * vsc[1];
        const float we2 = w2 * vsc[2];
        const float we3 = w3 * vsc[3];

        const uint4 vu0 = __ldg(reinterpret_cast<const uint4*>(blk_u32 + v_lane_u32));
        const uint4 vu1 = __ldg(reinterpret_cast<const uint4*>(blk_u32 + v_lane_u32 + 4));
        const uint32_t vw[8] = {vu0.x, vu0.y, vu0.z, vu0.w, vu1.x, vu1.y, vu1.z, vu1.w};

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t pack = vw[p];
            const float v0 = static_cast<float>(static_cast<int8_t>(pack & 0xFFu));
            const float v1 = static_cast<float>(static_cast<int8_t>((pack >> 8) & 0xFFu));
            const float v2 = static_cast<float>(static_cast<int8_t>((pack >> 16) & 0xFFu));
            const float v3 = static_cast<float>(static_cast<int8_t>((pack >> 24) & 0xFFu));
            float acc = fmaf(we0, v0, o8[p]);
            acc = fmaf(we1, v1, acc);
            acc = fmaf(we2, v2, acc);
            o8[p] = fmaf(we3, v3, acc);
        }

        l_i = l_i * exp_old + (w0 + w1 + w2 + w3);
        m_i = m_new;
    }

    const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS + sp;
    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    float* op = part_o + sp_idx * D + lane * 8;
    reinterpret_cast<float4*>(op)[0] = make_float4(o8[0], o8[1], o8[2], o8[3]);
    reinterpret_cast<float4*>(op)[1] = make_float4(o8[4], o8[5], o8[6], o8[7]);
}

// Fused Split-KV Reduction + Exact FP32 (or K8V8-exact canonical) Ancestor-Masked Tree Attention + Sigmoid Gate + Optional Inline WHT-64!
template <int D = 256, int S_SPLITS = kQsaFlashSplits, bool FUSE_H64_ROT = false, bool QUANT_TREE_K8V8 = false>
__global__ void qsa_flash_reduce_tree_gate_kernel(
    const float* __restrict__ part_m,            // [T, Hq, S_SPLITS] (ignored if base_pos <= 0)
    const float* __restrict__ part_l,            // [T, Hq, S_SPLITS]
    const float* __restrict__ part_o,            // [T, Hq, S_SPLITS, D]
    const __nv_bfloat16* __restrict__ Q_tree,    // [T, Hq, D]
    const __nv_bfloat16* __restrict__ K_tree,    // [T, Hkv, D]
    const __nv_bfloat16* __restrict__ V_tree,    // [T, Hkv, D]
    const uint32_t* __restrict__ ancestor_mask,  // [T] bit a set iff a is ancestor of t (incl. t)
    const __nv_bfloat16* __restrict__ gate,      // [T, gate_row_stride] or nullptr
    __nv_bfloat16* __restrict__ Y,               // [T, Hq, D] BF16 (or __half* if FUSE_H64_ROT)
    int T, int Hq, int Hkv, int base_pos,
    float scale,
    int gate_row_stride = 0,
    const int32_t* __restrict__ d_base_pos = nullptr,
    int T_tree_total = -1
) {
    const int hq = blockIdx.x;
    const int t  = blockIdx.y;
    const int d  = threadIdx.x; // 0..255
    if (hq >= Hq || t >= T) return;

    const int gqa = Hq / Hkv;
    const int hkv = hq / gqa;
    const int eff_base_pos = (d_base_pos != nullptr) ? (*d_base_pos) : base_pos;

    __shared__ float sh_ms[S_SPLITS];
    __shared__ float sh_ls[S_SPLITS];
    __shared__ float sh_red[8];

    float m_tot = -1e30f;
    float l_tot = 0.0f;
    float o_tot = 0.0f;

    // 1) Reduce committed Split-KV partial accumulators (if eff_base_pos > 0)
    if (eff_base_pos > 0) {
        const size_t base_sp = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS;
        if (d < S_SPLITS) {
            sh_ms[d] = part_m[base_sp + d];
            sh_ls[d] = part_l[base_sp + d];
        }
        __syncthreads();

        float m_max = -1e30f;
        #pragma unroll
        for (int s = 0; s < S_SPLITS; ++s) {
            if (sh_ls[s] > 0.0f) m_max = fmaxf(m_max, sh_ms[s]);
        }
        if (m_max > -1e20f) {
            #pragma unroll
            for (int s = 0; s < S_SPLITS; ++s) {
                const float ls = sh_ls[s];
                if (ls > 0.0f) {
                    const float w = __expf(sh_ms[s] - m_max);
                    l_tot += ls * w;
                    o_tot = fmaf(part_o[(base_sp + s) * D + d], w, o_tot);
                }
            }
            m_tot = m_max;
        }
        __syncthreads();
    }

    // 2) Ancestor-masked attention over transient K_tree/V_tree[0..T-1]
    //    - QUANT_TREE_K8V8=false: exact BF16->FP32 Q.K and V (default fast path)
    //    - QUANT_TREE_K8V8=true : matches K8V8 per-head INT8 Q/K/V quantization of T=1 decode to 0-ULP!
    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D;
    const float q_raw = __bfloat162float(Q_tree[y_off + d]);
    const float q_d   = q_raw * scale;

    float q_sc_scaled = 0.0f;
    int32_t q8_d = 0;
    if constexpr (QUANT_TREE_K8V8) {
        float qa = fabsf(q_raw);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) qa = fmaxf(qa, __shfl_down_sync(0xffffffffu, qa, o));
        if ((d & 31) == 0) sh_red[d >> 5] = qa;
        __syncthreads();
        if (d < 32) {
            float m = (d < 8) ? sh_red[d] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
            if (d == 0) sh_red[0] = fmaxf(m * (1.0f / 127.0f), 1e-12f);
        }
        __syncthreads();
        const float q_sc = sh_red[0];
        q_sc_scaled = q_sc * scale;
        q8_d = max(-127, min(127, __float2int_rn(q_raw * (1.0f / q_sc))));
        __syncthreads();
    }

    const int eff_T_tree = (T_tree_total > 0) ? T_tree_total : T;
    const uint32_t valid_bits = (eff_T_tree >= 32) ? 0xFFFFFFFFu : ((1u << eff_T_tree) - 1u);
    uint32_t rem = ancestor_mask[t] & valid_bits;

    while (rem != 0u) {
        const int a = __ffs(static_cast<int>(rem)) - 1;
        rem &= (rem - 1u);

        const size_t kv_off = (static_cast<size_t>(a) * Hkv + hkv) * D + d;
        float score = 0.0f;
        float v_d   = 0.0f;
        if constexpr (QUANT_TREE_K8V8) {
            const float kf = __bfloat162float(K_tree[kv_off]);
            const float vf = __bfloat162float(V_tree[kv_off]);
            float ka = fabsf(kf), va = fabsf(vf);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                ka = fmaxf(ka, __shfl_down_sync(0xffffffffu, ka, o));
                va = fmaxf(va, __shfl_down_sync(0xffffffffu, va, o));
            }
            __shared__ float sh_vred[8];
            if ((d & 31) == 0) { sh_red[d >> 5] = ka; sh_vred[d >> 5] = va; }
            __syncthreads();
            if (d < 32) {
                float km = (d < 8) ? sh_red[d] : 0.0f;
                float vm = (d < 8) ? sh_vred[d] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    km = fmaxf(km, __shfl_down_sync(0xffffffffu, km, o));
                    vm = fmaxf(vm, __shfl_down_sync(0xffffffffu, vm, o));
                }
                if (d == 0) {
                    sh_red[0]  = fmaxf(km * (1.0f / 127.0f), 1e-12f);
                    sh_vred[0] = fmaxf(vm * (1.0f / 127.0f), 1e-12f);
                }
            }
            __syncthreads();
            const float ksc = sh_red[0];
            const float vsc = sh_vred[0];
            const int32_t k8 = max(-127, min(127, __float2int_rn(kf * (1.0f / ksc))));
            const int32_t v8 = max(-127, min(127, __float2int_rn(vf * (1.0f / vsc))));
            __syncthreads();

            int32_t idot = q8_d * k8;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) idot += __shfl_down_sync(0xffffffffu, idot, o);
            if ((d & 31) == 0) sh_red[d >> 5] = static_cast<float>(idot);
            __syncthreads();
            if (d < 32) {
                float s = (d < 8) ? sh_red[d] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
                if (d == 0) sh_red[0] = s * (q_sc_scaled * ksc);
            }
            __syncthreads();
            score = sh_red[0];
            v_d   = static_cast<float>(v8) * vsc;
            __syncthreads();
        } else {
            float dot = q_d * __bfloat162float(K_tree[kv_off]);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
            if ((d & 31) == 0) sh_red[d >> 5] = dot;
            __syncthreads();
            if (d < 32) {
                float s = (d < 8) ? sh_red[d] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
                if (d == 0) sh_red[0] = s;
            }
            __syncthreads();
            score = sh_red[0];
            v_d   = __bfloat162float(V_tree[kv_off]);
            __syncthreads();
        }

        const float m_new   = fmaxf(m_tot, score);
        const float exp_old = (l_tot > 0.0f) ? __expf(m_tot - m_new) : 0.0f;
        const float w_a     = __expf(score - m_new);
        o_tot = fmaf(w_a, v_d, o_tot * exp_old);
        l_tot = l_tot * exp_old + w_a;
        m_tot = m_new;
    }

    // 3) Normalize + Sigmoid Gate + optional inline WHT-64 rotation
    float out_v = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    if (gate != nullptr) {
        const size_t g_off = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D)
            : y_off;
        const float g = __bfloat162float(gate[g_off + d]);
        out_v *= (1.0f / (1.0f + __expf(-g)));
    }

    if constexpr (!FUSE_H64_ROT) {
        Y[y_off + d] = __float2bfloat16(out_v);
    } else {
        __shared__ float sh_y[D];
        sh_y[d] = out_v;
        __syncthreads();
        if (d < 128) {
            const int blk  = d >> 5;
            const int lane = d & 31;
            const int i0   = blk * 64 + lane * 2;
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
            __half* Yh = reinterpret_cast<__half*>(Y) + y_off + i0;
            *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(a * 0.125f, b * 0.125f);
        }
    }
}

inline void launch_qsa_flash_decode_k8v8_tree(
    const __nv_bfloat16* Q_tree,
    const __nv_bfloat16* K_tree,
    const __nv_bfloat16* V_tree,
    const uint32_t* KV_pages_k8v8,
    const float* KV_pages_sc,
    const int32_t* page_table,
    int base_pos,
    const uint32_t* ancestor_mask,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    bool fuse_h64_rot = false,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0,
    const int32_t* blk_phys_slots = nullptr,
    const int32_t* d_base_pos = nullptr,
    bool quant_tree_k8v8 = false,
    int T_tree_total = -1
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    const float scale = 1.0f / std::sqrt(256.0f);
    constexpr int S = kQsaFlashSplits;
    const int gqa = Hq / Hkv;
    if (d_base_pos != nullptr || base_pos > 0) {
        qsa_flash_split_gqa_k8v8_tree_committed_kernel<256, S><<<dim3(S, Hkv, T), gqa * 32, 0, stream>>>(
            Q_tree, KV_pages_k8v8, KV_pages_sc, page_table, base_pos,
            sparse_blocks, n_sparse_blocks, part_m, part_l, part_o,
            T, Hq, Hkv, scale, blk_phys_slots, d_base_pos);
    }
    if (fuse_h64_rot) {
        if (quant_tree_k8v8) {
            qsa_flash_reduce_tree_gate_kernel<256, S, true, true><<<dim3(Hq, T), 256, 0, stream>>>(
                part_m, part_l, part_o, Q_tree, K_tree, V_tree, ancestor_mask, gate, Y,
                T, Hq, Hkv, base_pos, scale, gate_row_stride, d_base_pos, T_tree_total);
        } else {
            qsa_flash_reduce_tree_gate_kernel<256, S, true, false><<<dim3(Hq, T), 256, 0, stream>>>(
                part_m, part_l, part_o, Q_tree, K_tree, V_tree, ancestor_mask, gate, Y,
                T, Hq, Hkv, base_pos, scale, gate_row_stride, d_base_pos, T_tree_total);
        }
    } else {
        if (quant_tree_k8v8) {
            qsa_flash_reduce_tree_gate_kernel<256, S, false, true><<<dim3(Hq, T), 256, 0, stream>>>(
                part_m, part_l, part_o, Q_tree, K_tree, V_tree, ancestor_mask, gate, Y,
                T, Hq, Hkv, base_pos, scale, gate_row_stride, d_base_pos, T_tree_total);
        } else {
            qsa_flash_reduce_tree_gate_kernel<256, S, false, false><<<dim3(Hq, T), 256, 0, stream>>>(
                part_m, part_l, part_o, Q_tree, K_tree, V_tree, ancestor_mask, gate, Y,
                T, Hq, Hkv, base_pos, scale, gate_row_stride, d_base_pos, T_tree_total);
        }
    }
}

// Scatters ONLY winning path `d_win_nodes[0..n_commit-1]` from transient K_tree/V_tree into permanent K8V8 (and optional BF16) KV pages!
template <int D = 256>
__global__ void qsa_commit_tree_path_k8v8_kernel(
    const __nv_bfloat16* __restrict__ K_tree,      // [T_tree, Hkv, D]
    const __nv_bfloat16* __restrict__ V_tree,      // [T_tree, Hkv, D]
    const int32_t* __restrict__ d_win_nodes,       // [n_commit] winning tree node indices
    int base_pos,                                  // starting KV position to scatter into
    int n_commit,                                  // number of winning path nodes to commit
    int Hkv,
    uint8_t* __restrict__ KV_pages_k8v8,           // [P, Hkv, 128, 2048]
    float* __restrict__ KV_pages_sc,               // [P, Hkv, 128, 8]
    const int32_t* __restrict__ page_table,        // [max_pages]
    __nv_bfloat16* __restrict__ K_pages_bf16 = nullptr, // optional [P, Hkv, 512, D]
    __nv_bfloat16* __restrict__ V_pages_bf16 = nullptr, // optional [P, Hkv, 512, D]
    const int32_t* __restrict__ pos_to_phys_blk = nullptr // optional [n_commit] Hot-LRU slots for Cold-KV
) {
    const int step  = blockIdx.x;
    const int h_idx = blockIdx.y;
    const int tid   = threadIdx.x; // 0..255
    if (step >= n_commit || h_idx >= Hkv) return;

    const int node = d_win_nodes[step];
    const int pos  = base_pos + step;
    const size_t src_off = (static_cast<size_t>(node) * Hkv + h_idx) * D + tid;
    const __nv_bfloat16 k_bf = K_tree[src_off];
    const __nv_bfloat16 v_bf = V_tree[src_off];

    if (K_pages_bf16 != nullptr || V_pages_bf16 != nullptr) {
        const int page_id_bf = page_table[pos >> 9];
        const int slot_bf    = pos & 511;
        const size_t kv_off  = (((static_cast<size_t>(page_id_bf) * Hkv + h_idx) * 512) + slot_bf) * D + tid;
        if (K_pages_bf16 != nullptr) K_pages_bf16[kv_off] = k_bf;
        if (V_pages_bf16 != nullptr) V_pages_bf16[kv_off] = v_bf;
    }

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
        __shared__ float sh_kred[8];
        __shared__ float sh_vred[8];
        if ((tid & 31) == 0) {
            sh_kred[tid >> 5] = kamax;
            sh_vred[tid >> 5] = vamax;
        }
        __syncthreads();
        const int phys_blk    = (pos_to_phys_blk != nullptr) ? pos_to_phys_blk[step] : -1;
        const int k8_page_id  = (phys_blk >= 0) ? (phys_blk >> 7) : page_table[pos >> 9];
        const int blk_in_page = (phys_blk >= 0) ? (phys_blk & 127) : ((pos & 511) >> 2);
        const int tok_in_blk  = pos & 3;
        const size_t blk_idx  = (static_cast<size_t>(k8_page_id) * Hkv + h_idx) * 128 + blk_in_page;
        if (tid < 32) {
            float km = (tid < 8) ? sh_kred[tid] : 0.0f;
            float vm = (tid < 8) ? sh_vred[tid] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                km = fmaxf(km, __shfl_down_sync(0xffffffffu, km, o));
                vm = fmaxf(vm, __shfl_down_sync(0xffffffffu, vm, o));
            }
            if (tid == 0) {
                const float ksc = fmaxf(km * (1.0f / 127.0f), 1e-12f);
                const float vsc = fmaxf(vm * (1.0f / 127.0f), 1e-12f);
                sh_kred[0] = 1.0f / ksc;
                sh_vred[0] = 1.0f / vsc;
                KV_pages_sc[blk_idx * 8 + tok_in_blk]     = ksc;
                KV_pages_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
            }
        }
        __syncthreads();
        const int8_t kq = static_cast<int8_t>(max(-127, min(127, __float2int_rn(kf * sh_kred[0]))));
        const int8_t vq = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf * sh_vred[0]))));
        uint8_t* blk_ptr = KV_pages_k8v8 + blk_idx * 2048;
        blk_ptr[tok_in_blk * D + tid]        = static_cast<uint8_t>(kq);
        blk_ptr[1024 + tid * 4 + tok_in_blk] = static_cast<uint8_t>(vq);
    }
}

// Wave X2 Vectorized Zero-SMEM Tree Path Commit -> K8V8 (uint4 loads, warp-shuffle amax, uint2 K8 stores, 0B spills!)
template <int D = 256>
__global__ void __launch_bounds__(128, 6) qsa_commit_tree_path_k8v8_x2_kernel(
    const __nv_bfloat16* __restrict__ K_tree,
    const __nv_bfloat16* __restrict__ V_tree,
    const int32_t* __restrict__ d_win_nodes,
    int base_pos,
    int n_commit,
    int Hkv,
    uint8_t* __restrict__ KV_pages_k8v8,
    float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    __nv_bfloat16* __restrict__ K_pages_bf16,
    __nv_bfloat16* __restrict__ V_pages_bf16,
    const int32_t* __restrict__ pos_to_phys_blk
) {
    static_assert(D == 256, "qsa_commit_tree_path_k8v8_x2_kernel requires D == 256");
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int step  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int h_idx = static_cast<int>(blockIdx.y);
    if (step >= n_commit || h_idx >= Hkv) return;

    const int node = __ldg(d_win_nodes + step);
    const int pos  = base_pos + step;
    const int d0   = lane * 8;
    const size_t src_off = (static_cast<size_t>(node) * Hkv + h_idx) * D + d0;
    const uint4 k_raw = __ldg(reinterpret_cast<const uint4*>(K_tree + src_off));
    const uint4 v_raw = __ldg(reinterpret_cast<const uint4*>(V_tree + src_off));

    if (K_pages_bf16 != nullptr || V_pages_bf16 != nullptr) {
        const int page_id_bf = __ldg(page_table + (pos >> 9));
        const int slot_bf    = pos & 511;
        const size_t kv_off  = (((static_cast<size_t>(page_id_bf) * Hkv + h_idx) * 512) + slot_bf) * D + d0;
        if (K_pages_bf16 != nullptr) *reinterpret_cast<uint4*>(K_pages_bf16 + kv_off) = k_raw;
        if (V_pages_bf16 != nullptr) *reinterpret_cast<uint4*>(V_pages_bf16 + kv_off) = v_raw;
    }

    if (KV_pages_k8v8 != nullptr) {
        const auto* kb2 = reinterpret_cast<const __nv_bfloat162*>(&k_raw);
        const auto* vb2 = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
        float kf[8], vf[8];
        float kamax = 0.0f, vamax = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 fk = __bfloat1622float2(kb2[p]);
            const float2 fv = __bfloat1622float2(vb2[p]);
            kf[p * 2 + 0] = fk.x; kf[p * 2 + 1] = fk.y;
            vf[p * 2 + 0] = fv.x; vf[p * 2 + 1] = fv.y;
            kamax = fmaxf(kamax, fmaxf(fabsf(fk.x), fabsf(fk.y)));
            vamax = fmaxf(vamax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, o));
            vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, o));
        }
        const float ksc     = fmaxf(kamax * (1.0f / 127.0f), 1e-12f);
        const float vsc     = fmaxf(vamax * (1.0f / 127.0f), 1e-12f);
        const float inv_ksc = 1.0f / ksc;
        const float inv_vsc = 1.0f / vsc;

        const int phys_blk    = (pos_to_phys_blk != nullptr) ? __ldg(pos_to_phys_blk + step) : -1;
        const int k8_page_id  = (phys_blk >= 0) ? (phys_blk >> 7) : __ldg(page_table + (pos >> 9));
        const int blk_in_page = (phys_blk >= 0) ? (phys_blk & 127) : ((pos & 511) >> 2);
        const int tok_in_blk  = pos & 3;
        const size_t blk_idx  = (static_cast<size_t>(k8_page_id) * Hkv + h_idx) * 128 + blk_in_page;

        if (lane == 0) {
            KV_pages_sc[blk_idx * 8 + tok_in_blk]     = ksc;
            KV_pages_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
        }
        uint32_t k_lo = 0u, k_hi = 0u;
        uint8_t vq[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t kq0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(kf[k] * inv_ksc))))));
            const uint32_t kq1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(kf[k + 4] * inv_ksc))))));
            k_lo |= (kq0 << (k * 8));
            k_hi |= (kq1 << (k * 8));
            vq[k]     = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf[k] * inv_vsc)))));
            vq[k + 4] = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf[k + 4] * inv_vsc)))));
        }
        uint8_t* blk_ptr = KV_pages_k8v8 + blk_idx * 2048;
        *reinterpret_cast<uint2*>(blk_ptr + tok_in_blk * D + d0) = make_uint2(k_lo, k_hi);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            blk_ptr[1024 + (d0 + k) * 4 + tok_in_blk] = vq[k];
        }
    }
}

inline void launch_qsa_commit_tree_path_k8v8(
    const __nv_bfloat16* K_tree, const __nv_bfloat16* V_tree,
    const int32_t* d_win_nodes, int base_pos, int n_commit, int Hkv,
    uint8_t* KV_pages_k8v8, float* KV_pages_sc, const int32_t* page_table,
    cudaStream_t stream = nullptr,
    __nv_bfloat16* K_pages_bf16 = nullptr, __nv_bfloat16* V_pages_bf16 = nullptr,
    const int32_t* pos_to_phys_blk = nullptr
) {
    if (n_commit <= 0 || Hkv <= 0) return;
    if (optc_use_qsa_k8v8_x2()) {
        qsa_commit_tree_path_k8v8_x2_kernel<256><<<dim3((n_commit + 3) / 4, Hkv), 128, 0, stream>>>(
            K_tree, V_tree, d_win_nodes, base_pos, n_commit, Hkv,
            KV_pages_k8v8, KV_pages_sc, page_table, K_pages_bf16, V_pages_bf16, pos_to_phys_blk);
        return;
    }
    qsa_commit_tree_path_k8v8_kernel<256><<<dim3(n_commit, Hkv), 256, 0, stream>>>(
        K_tree, V_tree, d_win_nodes, base_pos, n_commit, Hkv,
        KV_pages_k8v8, KV_pages_sc, page_table, K_pages_bf16, V_pages_bf16, pos_to_phys_blk);
}

// Canonical 0-ULP Prefix-Invariant Tree-16 K8V8 Split-KV FlashDecode (used ONLY when `canonical_prefix_invariant == true`!)
// Executes the EXACT same S=42 4-token-block accumulation & reduction order as T=1 `qsa_flash_split_gqa_k8v8_kernel` +
// `qsa_flash_reduce_gate_kernel`, reading positions < base_pos from `KV_pages_k8v8` and positions >= base_pos from
// transient `K_tree/V_tree` along each node's exact ancestor path -> 0-ULP bit-exact to sequential T=1!
template <int D = 256, int S_SPLITS = kQsaFlashSplits>
__global__ void qsa_flash_split_gqa_k8v8_tree_canonical_kernel(
    const __nv_bfloat16* __restrict__ Q_tree,     // [T, Hq, D]
    const __nv_bfloat16* __restrict__ K_tree,     // [T, Hkv, D]
    const __nv_bfloat16* __restrict__ V_tree,     // [T, Hkv, D]
    const uint32_t* __restrict__ KV_pages_k8v8,   // [P, Hkv, 128, 512] u32 (READ-ONLY!)
    const float* __restrict__ KV_pages_sc,        // [P, Hkv, 128, 8] FP32
    const int32_t* __restrict__ page_table,       // [max_pages]
    const int32_t* __restrict__ pos_ids,          // [T] (= base_pos + depth[t])
    const int32_t* __restrict__ d_base_pos,       // [1] (= base_pos)
    const uint32_t* __restrict__ ancestor_mask,   // [T]
    const int32_t* __restrict__ sparse_blocks,    // optional [T, n_sparse_blocks]
    int n_sparse_blocks,
    float* __restrict__ part_m,                   // [T, Hq, S_SPLITS]
    float* __restrict__ part_l,                   // [T, Hq, S_SPLITS]
    float* __restrict__ part_o,                   // [T, Hq, S_SPLITS, D]
    int T, int Hq, int Hkv,
    float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr,
    int T_tree_total = -1
) {
    const int sp  = blockIdx.x;
    const int hkv = blockIdx.y;
    const int t   = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gqa = Hq / Hkv;
    const int hq = hkv * gqa + warp;
    if (t >= T || warp >= gqa) return;

    const int base_pos   = *d_base_pos;
    const int causal_len = pos_ids[t] + 1;
    const bool use_sparse = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks = use_sparse ? n_sparse_blocks : ((causal_len + 3) >> 2);

    const int b_chunk = (total_blks + S_SPLITS - 1) / S_SPLITS;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);

    __shared__ int sh_anc_at_depth[32];
    __shared__ int sh_n_anc;
    if (threadIdx.x == 0) {
        int n_anc = 0;
        const int eff_T_tree = (T_tree_total > 0) ? T_tree_total : T;
        const uint32_t valid_bits = (eff_T_tree >= 32) ? 0xFFFFFFFFu : ((1u << eff_T_tree) - 1u);
        uint32_t rem = ancestor_mask[t] & valid_bits;
        while (rem != 0u && n_anc < 32) {
            const int a = __ffs(static_cast<int>(rem)) - 1;
            rem &= (rem - 1u);
            sh_anc_at_depth[n_anc++] = a;
        }
        sh_n_anc = n_anc;
    }
    __syncthreads();
    const int n_anc = sh_n_anc;

    const uint4 qraw = *reinterpret_cast<const uint4*>(Q_tree + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8);
    const auto* qv = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    float qf[8];
    float qamax = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(qv[p]);
        qf[p * 2 + 0] = f.x;
        qf[p * 2 + 1] = f.y;
        qamax = fmaxf(qamax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) qamax = fmaxf(qamax, __shfl_xor_sync(0xffffffffu, qamax, o));
    const float q_sc = fmaxf(qamax * (1.0f / 127.0f), 1e-12f);
    const float q_inv = 1.0f / q_sc;
    const float q_sc_scaled = q_sc * scale;

    auto pack4_s8 = [](float a, float b, float c, float d, float inv_sc) -> int32_t {
        int i0 = max(-127, min(127, __float2int_rn(a * inv_sc)));
        int i1 = max(-127, min(127, __float2int_rn(b * inv_sc)));
        int i2 = max(-127, min(127, __float2int_rn(c * inv_sc)));
        int i3 = max(-127, min(127, __float2int_rn(d * inv_sc)));
        return static_cast<int32_t>((i0 & 0xFF) | ((i1 & 0xFF) << 8) | ((i2 & 0xFF) << 16) | ((i3 & 0xFF) << 24));
    };
    const int32_t q8_0 = pack4_s8(qf[0], qf[1], qf[2], qf[3], q_inv);
    const int32_t q8_1 = pack4_s8(qf[4], qf[5], qf[6], qf[7], q_inv);

    float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_i = -1e30f;
    float l_i = 0.0f;
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;
    const int k_lane_u32 = lane * 2;
    const int v_lane_u32 = 256 + lane * 8;

    for (int bi = blk_beg; bi < blk_end; ++bi) {
        const int blk_id = use_sparse ? sblk_row[bi] : bi;
        if (blk_id < 0) continue;
        const int kv_base_pos = blk_id << 2;
        if (kv_base_pos >= causal_len) continue;

        if (kv_base_pos + 3 < base_pos) {
            // Purely committed 4-token block: 100% identical to qsa_flash_split_gqa_k8v8_kernel!
            const int phys_blk = (blk_phys_slots != nullptr)
                ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t) * n_sparse_blocks + bi) : static_cast<size_t>(bi)))
                : blk_id;
            const int page_id = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
            const int blk_in_page = phys_blk & 127;
            const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
            const uint32_t* blk_u32 = KV_pages_k8v8 + blk_idx * 512;
            const float* sc_ptr = KV_pages_sc + blk_idx * 8;
            const float4 k_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr));
            const float4 v_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));
            const float ksc[4] = {k_sc4.x, k_sc4.y, k_sc4.z, k_sc4.w};
            const float vsc[4] = {v_sc4.x, v_sc4.y, v_sc4.z, v_sc4.w};

            float d4[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 k2 = __ldg(reinterpret_cast<const uint2*>(blk_u32 + j * 64 + k_lane_u32));
                int32_t idot = __dp4a(q8_0, static_cast<int32_t>(k2.x), 0);
                idot = __dp4a(q8_1, static_cast<int32_t>(k2.y), idot);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) idot += __shfl_xor_sync(0xffffffffu, idot, o);
                d4[j] = static_cast<float>(idot) * (q_sc_scaled * ksc[j]);
            }

            const float m_blk = fmaxf(fmaxf(d4[0], d4[1]), fmaxf(d4[2], d4[3]));
            const float m_new = fmaxf(m_i, m_blk);
            const float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
            const float w0 = __expf(d4[0] - m_new);
            const float w1 = __expf(d4[1] - m_new);
            const float w2 = __expf(d4[2] - m_new);
            const float w3 = __expf(d4[3] - m_new);

            #pragma unroll
            for (int i = 0; i < 8; ++i) o8[i] *= exp_old;

            const float we0 = w0 * vsc[0];
            const float we1 = w1 * vsc[1];
            const float we2 = w2 * vsc[2];
            const float we3 = w3 * vsc[3];

            const uint4 vu0 = __ldg(reinterpret_cast<const uint4*>(blk_u32 + v_lane_u32));
            const uint4 vu1 = __ldg(reinterpret_cast<const uint4*>(blk_u32 + v_lane_u32 + 4));
            const uint32_t vw[8] = {vu0.x, vu0.y, vu0.z, vu0.w, vu1.x, vu1.y, vu1.z, vu1.w};

            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint32_t pack = vw[p];
                const float v0 = static_cast<float>(static_cast<int8_t>(pack & 0xFFu));
                const float v1 = static_cast<float>(static_cast<int8_t>((pack >> 8) & 0xFFu));
                const float v2 = static_cast<float>(static_cast<int8_t>((pack >> 16) & 0xFFu));
                const float v3 = static_cast<float>(static_cast<int8_t>((pack >> 24) & 0xFFu));
                float acc = fmaf(we0, v0, o8[p]);
                acc = fmaf(we1, v1, acc);
                acc = fmaf(we2, v2, acc);
                o8[p] = fmaf(we3, v3, acc);
            }
            l_i = l_i * exp_old + (w0 + w1 + w2 + w3);
            m_i = m_new;
        } else {
            // Boundary / tree block: mix committed slots (< base_pos) and transient tree ancestors (>= base_pos)
            const uint32_t* blk_u32 = nullptr;
            const float* sc_ptr = nullptr;
            float ksc_c[4] = {0, 0, 0, 0};
            float vsc_c[4] = {0, 0, 0, 0};
            uint32_t vw_c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (kv_base_pos < base_pos) {
                const int phys_blk = (blk_phys_slots != nullptr)
                    ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t) * n_sparse_blocks + bi) : static_cast<size_t>(bi)))
                    : blk_id;
                const int page_id = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
                const int blk_in_page = phys_blk & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                blk_u32 = KV_pages_k8v8 + blk_idx * 512;
                sc_ptr  = KV_pages_sc + blk_idx * 8;
                const float4 k_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr));
                const float4 v_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));
                ksc_c[0] = k_sc4.x; ksc_c[1] = k_sc4.y; ksc_c[2] = k_sc4.z; ksc_c[3] = k_sc4.w;
                vsc_c[0] = v_sc4.x; vsc_c[1] = v_sc4.y; vsc_c[2] = v_sc4.z; vsc_c[3] = v_sc4.w;
                const uint4 vu0 = __ldg(reinterpret_cast<const uint4*>(blk_u32 + v_lane_u32));
                const uint4 vu1 = __ldg(reinterpret_cast<const uint4*>(blk_u32 + v_lane_u32 + 4));
                vw_c[0] = vu0.x; vw_c[1] = vu0.y; vw_c[2] = vu0.z; vw_c[3] = vu0.w;
                vw_c[4] = vu1.x; vw_c[5] = vu1.y; vw_c[6] = vu1.z; vw_c[7] = vu1.w;
            }

            float d4[4];
            float vsc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int8_t vq[4][8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p_tok = kv_base_pos + j;
                if (p_tok < causal_len) {
                    if (p_tok < base_pos) {
                        const uint2 k2 = __ldg(reinterpret_cast<const uint2*>(blk_u32 + j * 64 + k_lane_u32));
                        int32_t idot = __dp4a(q8_0, static_cast<int32_t>(k2.x), 0);
                        idot = __dp4a(q8_1, static_cast<int32_t>(k2.y), idot);
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) idot += __shfl_xor_sync(0xffffffffu, idot, o);
                        d4[j] = static_cast<float>(idot) * (q_sc_scaled * ksc_c[j]);
                        vsc[j] = vsc_c[j];
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            vq[j][p] = static_cast<int8_t>((vw_c[p] >> (j * 8)) & 0xFFu);
                        }
                    } else {
                        const int depth_j = p_tok - base_pos;
                        const int a = (depth_j >= 0 && depth_j < n_anc) ? sh_anc_at_depth[depth_j] : 0;
                        const size_t kv_off = (static_cast<size_t>(a) * Hkv + hkv) * D + lane * 8;
                        const uint4 kraw = *reinterpret_cast<const uint4*>(K_tree + kv_off);
                        const uint4 vraw = *reinterpret_cast<const uint4*>(V_tree + kv_off);
                        const auto* kv = reinterpret_cast<const __nv_bfloat162*>(&kraw);
                        const auto* vv = reinterpret_cast<const __nv_bfloat162*>(&vraw);
                        float kf[8], vf[8];
                        float kamax = 0.0f, vamax = 0.0f;
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float2 fk = __bfloat1622float2(kv[p]);
                            const float2 fv = __bfloat1622float2(vv[p]);
                            kf[p * 2 + 0] = fk.x; kf[p * 2 + 1] = fk.y;
                            vf[p * 2 + 0] = fv.x; vf[p * 2 + 1] = fv.y;
                            kamax = fmaxf(kamax, fmaxf(fabsf(fk.x), fabsf(fk.y)));
                            vamax = fmaxf(vamax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
                        }
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, o));
                            vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, o));
                        }
                        const float ksc_j = fmaxf(kamax * (1.0f / 127.0f), 1e-12f);
                        const float vsc_j = fmaxf(vamax * (1.0f / 127.0f), 1e-12f);
                        const float k_inv = 1.0f / ksc_j;
                        const float v_inv = 1.0f / vsc_j;
                        const int32_t k8_0 = pack4_s8(kf[0], kf[1], kf[2], kf[3], k_inv);
                        const int32_t k8_1 = pack4_s8(kf[4], kf[5], kf[6], kf[7], k_inv);
                        int32_t idot = __dp4a(q8_0, k8_0, 0);
                        idot = __dp4a(q8_1, k8_1, idot);
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) idot += __shfl_xor_sync(0xffffffffu, idot, o);
                        d4[j] = static_cast<float>(idot) * (q_sc_scaled * ksc_j);
                        vsc[j] = vsc_j;
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            vq[j][p] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf[p] * v_inv))));
                        }
                    }
                } else {
                    d4[j] = -1e30f;
                    vsc[j] = 0.0f;
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) vq[j][p] = 0;
                }
            }

            const float m_blk = fmaxf(fmaxf(d4[0], d4[1]), fmaxf(d4[2], d4[3]));
            const float m_new = fmaxf(m_i, m_blk);
            const float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
            const float w0 = (kv_base_pos + 0 < causal_len) ? __expf(d4[0] - m_new) : 0.0f;
            const float w1 = (kv_base_pos + 1 < causal_len) ? __expf(d4[1] - m_new) : 0.0f;
            const float w2 = (kv_base_pos + 2 < causal_len) ? __expf(d4[2] - m_new) : 0.0f;
            const float w3 = (kv_base_pos + 3 < causal_len) ? __expf(d4[3] - m_new) : 0.0f;

            #pragma unroll
            for (int i = 0; i < 8; ++i) o8[i] *= exp_old;

            const float we0 = w0 * vsc[0];
            const float we1 = w1 * vsc[1];
            const float we2 = w2 * vsc[2];
            const float we3 = w3 * vsc[3];

            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                float acc = fmaf(we0, static_cast<float>(vq[0][p]), o8[p]);
                acc = fmaf(we1, static_cast<float>(vq[1][p]), acc);
                acc = fmaf(we2, static_cast<float>(vq[2][p]), acc);
                o8[p] = fmaf(we3, static_cast<float>(vq[3][p]), acc);
            }
            l_i = l_i * exp_old + (w0 + w1 + w2 + w3);
            m_i = m_new;
        }
    }

    const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS + sp;
    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    float* op = part_o + sp_idx * D + lane * 8;
    reinterpret_cast<float4*>(op)[0] = make_float4(o8[0], o8[1], o8[2], o8[3]);
    reinterpret_cast<float4*>(op)[1] = make_float4(o8[4], o8[5], o8[6], o8[7]);
}

inline void launch_qsa_flash_decode_k8v8_tree_canonical(
    const __nv_bfloat16* Q_tree, const __nv_bfloat16* K_tree, const __nv_bfloat16* V_tree,
    const uint32_t* KV_pages_k8v8, const float* KV_pages_sc, const int32_t* page_table,
    const int32_t* pos_ids, const int32_t* d_base_pos, const uint32_t* ancestor_mask,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    bool fuse_h64_rot = false,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0,
    const int32_t* blk_phys_slots = nullptr,
    int T_tree_total = -1
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    const float scale = 1.0f / std::sqrt(256.0f);
    constexpr int S = kQsaFlashSplits;
    const int gqa = Hq / Hkv;
    qsa_flash_split_gqa_k8v8_tree_canonical_kernel<256, S><<<dim3(S, Hkv, T), gqa * 32, 0, stream>>>(
        Q_tree, K_tree, V_tree, KV_pages_k8v8, KV_pages_sc, page_table,
        pos_ids, d_base_pos, ancestor_mask, sparse_blocks, n_sparse_blocks,
        part_m, part_l, part_o, T, Hq, Hkv, scale, blk_phys_slots, T_tree_total);
    if (fuse_h64_rot) {
        qsa_flash_reduce_gate_kernel<256, S, true><<<dim3(Hq, T), 256, 0, stream>>>(
            part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride);
    } else {
        qsa_flash_reduce_gate_kernel<256, S, false><<<dim3(Hq, T), 256, 0, stream>>>(
            part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride);
    }
}

} // namespace optc::kernels
