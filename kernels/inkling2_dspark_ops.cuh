#pragma once
// Phylotic Runner #5 — Inkling-2-Mini 3-Layer DSpark Block-8 Markov Drafter Kernels (`kernels/inkling2_dspark_ops.cuh`)
// Target: NVIDIA RTX 5090 (Blackwell sm_120a, CUDA 13.2), 0B stack frame, 0B spills.
//
// Implements exact vLLM/Thinking-Machines DSpark speculative drafter primitives:
//   1. `dspark_mix_rmsnorm_kernel`           — DFlare softmax-weighted 4-tap fusion + RMSNorm
//   2. `dspark_embed_block_dev_kernel`       — Device-pointer anchor target embed+norm + mask_embed rows
//   3. `dspark_k_ctx_norm_rope_store_kernel` — Context K per-head RMSNorm + neox RoPE + KV cache store
//   4. `dspark_qk_norm_rope_store_block_dev_kernel` — Block Q/K norm + neox RoPE + temp KV cache store
//   5. `dspark_block_attn_split_dev_kernel`  — Shared-KV Split-KV bidirectional block attention over [ctx_kv || block_kv]
//   6. `dspark_add_rmsnorm_kernel` / `dspark_swiglu_kernel`
//   7. `dspark_markov_context_kernel` / `dspark_markov_step_rnn_fast_kernel` / `dspark_markov_logits_fp8_kernel`
//   8. `inkling2_lm_head_fp8_batch_kernel`   — 1-read multi-token (T<=8) FP8 LM head (+ optional softcap)
//   9. `inkling2_sconv_verify_rollback_kernel` — 100% bit-exact conv_state rollback after verify accept k in 1..8

#include "inkling2_ops.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace optc::inkling2 {

// 1. DFlare 4-tap weighted mix + RMSNorm
//    taps: [4, T_stride, H] BF16, alpha: [4] FP32, norm_w: [H] FP32 -> out: [T, H] BF16
__global__ void dspark_mix_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ taps,   // [4, T_stride, H]
    int T_stride,
    int t_offset,
    const float*         __restrict__ alpha,  // [4]
    const float*         __restrict__ norm_w, // [H]
    __nv_bfloat16*       __restrict__ out,    // [T, H]
    int H, float eps
) {
    __shared__ float s_w[8];
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const int ts  = t_offset + t;
    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2], a3 = alpha[3];

    const __nv_bfloat16* p0 = taps + (static_cast<size_t>(0) * T_stride + ts) * H;
    const __nv_bfloat16* p1 = taps + (static_cast<size_t>(1) * T_stride + ts) * H;
    const __nv_bfloat16* p2 = taps + (static_cast<size_t>(2) * T_stride + ts) * H;
    const __nv_bfloat16* p3 = taps + (static_cast<size_t>(3) * T_stride + ts) * H;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float m = a0 * __bfloat162float(p0[i])
                + a1 * __bfloat162float(p1[i])
                + a2 * __bfloat162float(p2[i])
                + a3 * __bfloat162float(p3[i]);
        ss += m * m;
    }
    const float inv = rsqrtf(block_sum_256(ss, s_w) / static_cast<float>(H) + eps);
    for (int i = tid; i < H; i += blockDim.x) {
        float m = a0 * __bfloat162float(p0[i])
                + a1 * __bfloat162float(p1[i])
                + a2 * __bfloat162float(p2[i])
                + a3 * __bfloat162float(p3[i]);
        dst[i] = __float2bfloat16(m * inv * norm_w[i]);
    }
}

// 3. Context K per-head RMSNorm + neox RoPE + Store (K_ctx, V_ctx) into DSpark BF16 KV cache
//    Grid: (T, n_kv=8), Block: 64 (2 warps = 64 pairs of D=128!)
__global__ void dspark_k_ctx_norm_rope_store_kernel(
    const __nv_bfloat16* __restrict__ K_in,    // [T, 8, 128]
    const __nv_bfloat16* __restrict__ V_in,    // [T, 8, 128]
    const float*         __restrict__ k_norm,  // [128]
    __nv_bfloat16*       __restrict__ K_cache, // [cap, 8, 128]
    __nv_bfloat16*       __restrict__ V_cache, // [cap, 8, 128]
    int pos_offset, int cap, bool is_ring,
    float rope_theta, float eps
) {
    constexpr int n_kv = 8;
    constexpr int D    = 128;
    constexpr int HALF = 64;
    __shared__ float s_w[2];

    const int t   = blockIdx.x;
    const int h   = blockIdx.y;
    const int tid = threadIdx.x; // 0..63
    const int pos = pos_offset + t;
    const int slot = is_ring ? (pos % cap) : pos;

    const __nv_bfloat16* kr = K_in + (static_cast<size_t>(t) * n_kv + h) * D;
    const __nv_bfloat16* vr = V_in + (static_cast<size_t>(t) * n_kv + h) * D;
    __nv_bfloat16* kd = K_cache + (static_cast<size_t>(slot) * n_kv + h) * D;
    __nv_bfloat16* vd = V_cache + (static_cast<size_t>(slot) * n_kv + h) * D;

    float x1 = __bfloat162float(kr[tid]);
    float x2 = __bfloat162float(kr[tid + HALF]);
    float ss = warp_sum(x1 * x1 + x2 * x2);
    if ((tid & 31) == 0) s_w[tid >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(D) + eps);

    // Exact match to vLLM `_qk_norm_rope_kernel`: round normed x to BF16 before RoPE
    float n1 = __bfloat162float(__float2bfloat16(x1 * inv * k_norm[tid]));
    float n2 = __bfloat162float(__float2bfloat16(x2 * inv * k_norm[tid + HALF]));

    const float inv_freq = powf(rope_theta, -static_cast<float>(2 * tid) / static_cast<float>(D));
    const float angle    = static_cast<float>(pos) * inv_freq;
    float s, c;
    __sincosf(angle, &s, &c);

    kd[tid]        = __float2bfloat16(n1 * c - n2 * s);
    kd[tid + HALF] = __float2bfloat16(n2 * c + n1 * s);
    vd[tid]        = vr[tid];
    vd[tid + HALF] = vr[tid + HALF];
}

// 5. Reference Bidirectional DSpark Block Attention (Grid = (B=8, n_q=24) = 192 CTAs, Block = 128)
//    All B queries attend bidirectionally to [kv_start .. anchor_pos + B - 1]
__global__ void dspark_block_attn_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [B, 24, 128]
    const __nv_bfloat16* __restrict__ K_cache, // [cap, 8, 128]
    const __nv_bfloat16* __restrict__ V_cache, // [cap, 8, 128]
    __nv_bfloat16*       __restrict__ out,     // [B, 24, 128]
    int B, int anchor_pos, int cap, int swa_win, bool is_ring
) {
    constexpr int n_q  = 24;
    constexpr int n_kv = 8;
    constexpr int D    = 128;
    constexpr float attn_scale = 0.08838834764831845f;

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * D];

    const int b    = blockIdx.x;
    const int qh   = blockIdx.y;
    const int kvh  = qh / 3;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int kv_start = (is_ring && anchor_pos >= swa_win) ? (anchor_pos - swa_win) : 0;
    const int kv_end   = anchor_pos + B;

    const __nv_bfloat16* qrow = Q + (static_cast<size_t>(b) * n_q + qh) * D;
    float q0 = __bfloat162float(qrow[lane]);
    float q1 = __bfloat162float(qrow[lane + 32]);
    float q2 = __bfloat162float(qrow[lane + 64]);
    float q3 = __bfloat162float(qrow[lane + 96]);

    float m_i = -1e30f, l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int kv_pos = kv_start + wid; kv_pos < kv_end; kv_pos += 4) {
        const int slot = is_ring ? (kv_pos % cap) : kv_pos;
        const size_t base = (static_cast<size_t>(slot) * n_kv + kvh) * D;
        float k0 = __bfloat162float(K_cache[base + lane]);
        float k1 = __bfloat162float(K_cache[base + lane + 32]);
        float k2 = __bfloat162float(K_cache[base + lane + 64]);
        float k3 = __bfloat162float(K_cache[base + lane + 96]);
        float v0 = __bfloat162float(V_cache[base + lane]);
        float v1 = __bfloat162float(V_cache[base + lane + 32]);
        float v2 = __bfloat162float(V_cache[base + lane + 64]);
        float v3 = __bfloat162float(V_cache[base + lane + 96]);

        float dot   = warp_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * attn_scale;
        float m_new = fmaxf(m_i, dot);
        float alpha = expf(m_i - m_new);
        float p     = expf(dot - m_new);
        l_i = l_i * alpha + p;
        o0  = o0 * alpha + p * v0;
        o1  = o1 * alpha + p * v1;
        o2  = o2 * alpha + p * v2;
        o3  = o3 * alpha + p * v3;
        m_i = m_new;
    }

    if (lane == 0) {
        s_m[wid] = m_i;
        s_l[wid] = l_i;
    }
    s_o[wid * D + lane]      = o0;
    s_o[wid * D + lane + 32] = o1;
    s_o[wid * D + lane + 64] = o2;
    s_o[wid * D + lane + 96] = o3;
    __syncthreads();

    if (wid == 0) {
        float m_all = s_m[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) m_all = fmaxf(m_all, s_m[w]);
        float l_all = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = expf(s_m[w] - m_all);
                l_all += s_l[w] * sc;
                a0 += s_o[w * D + lane]      * sc;
                a1 += s_o[w * D + lane + 32] * sc;
                a2 += s_o[w * D + lane + 64] * sc;
                a3 += s_o[w * D + lane + 96] * sc;
            }
        }
        float inv_l = 1.0f / l_all;
        __nv_bfloat16* dst = out + (static_cast<size_t>(b) * n_q + qh) * D;
        dst[lane]      = __float2bfloat16(a0 * inv_l);
        dst[lane + 32] = __float2bfloat16(a1 * inv_l);
        dst[lane + 64] = __float2bfloat16(a2 * inv_l);
        dst[lane + 96] = __float2bfloat16(a3 * inv_l);
    }
}

// 6. Fused residual add + RMSNorm & SwiGLU (safe for in-place `x == out` and `gate == out`)
__global__ void dspark_add_rmsnorm_kernel(
    const __nv_bfloat16* x,        // [B, H] (may alias out)
    __nv_bfloat16*       __restrict__ residual, // [B, H] (updated in-place: residual += x)
    const float*         __restrict__ norm_w,   // [H]
    __nv_bfloat16*       out,      // [B, H] (may alias x)
    int H, float eps
) {
    __shared__ float s_w[8];
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(t) * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(residual[base + i]) + __bfloat162float(x[base + i]);
        residual[base + i] = __float2bfloat16(v);
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum_256(ss, s_w) / static_cast<float>(H) + eps);
    for (int i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(residual[base + i]);
        out[base + i] = __float2bfloat16(v * inv * norm_w[i]);
    }
}

__global__ void dspark_swiglu_kernel(
    const __nv_bfloat16* gate, // [N] (may alias out)
    const __nv_bfloat16* __restrict__ up,   // [N]
    __nv_bfloat16*       out,  // [N] (may alias gate)
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __bfloat162float(gate[i]);
        float u = __bfloat162float(up[i]);
        out[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
    }
}

// 7. Markov Head: pack [head_hidden[1..n_spec], f_rnn] -> [n_spec, 2*H] BF16,
//    then compute context[n_spec, 3*R] = rnn_b + pack @ rnn_w[:, 2*R:]^T!
__global__ void dspark_markov_context_kernel(
    const __nv_bfloat16* __restrict__ head_hidden, // [B, H] (uses rows 1..n_spec)
    const __nv_bfloat16* __restrict__ f_rnn,       // [H]
    const __nv_bfloat16* __restrict__ rnn_w,       // [3*R, 2*R + 2*H] (uses cols [2*R .. 2*R+2*H-1])
    const float*         __restrict__ rnn_b,       // [3*R]
    float*               __restrict__ ctx_out,     // [n_spec, 3*R]
    int n_spec, int H, int R
) {
    // Grid = ((3*R + 3) / 4, n_spec), Block = 128 (4 warps = 4 rows!)
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    const int step = blockIdx.y;
    const int threeR = 3 * R;
    if (row >= threeR || step >= n_spec) return;

    const int full_cols = 2 * R + 2 * H;
    const __nv_bfloat16* wr = rnn_w + static_cast<size_t>(row) * full_cols + 2 * R;
    const __nv_bfloat16* hh = head_hidden + static_cast<size_t>(step + 1) * H;
    float acc = 0.0f;
    for (int i = lane; i < H; i += 32) {
        acc += __bfloat162float(wr[i]) * __bfloat162float(hh[i])
             + __bfloat162float(wr[H + i]) * __bfloat162float(f_rnn[i]);
    }
    acc = warp_sum(acc);
    if (lane == 0) ctx_out[static_cast<size_t>(step) * threeR + row] = acc + rnn_b[row];
}

// 8. Multi-CTA Markov Recurrent Step (Grid=(R/4=64 CTAs), Block=128 = 4 warps/CTA, LDG.128)
//    Uses ping-pong `state_in` -> `state_out` (zero cross-CTA race).
__global__ void dspark_markov_step_rnn_fast_kernel(
    const __nv_bfloat16* __restrict__ state_in,   // [R]
    __nv_bfloat16*       __restrict__ state_out,  // [R] (distinct buffer from state_in!)
    const int32_t*       __restrict__ prev_tok,   // [1] device token ID
    const __nv_bfloat16* __restrict__ markov_w1,  // [V_unpad, R]
    const __nv_bfloat16* __restrict__ rnn_w,      // [3*R, 2*R + 2*H]
    const float*         __restrict__ ctx_step,   // [3*R]
    __nv_bfloat16*       __restrict__ latent_out, // [R]
    int H, int R
) {
    alignas(16) __shared__ __nv_bfloat16 s_in[512]; // [state(256), emb(256)] (R == 256)
    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int32_t pt = prev_tok[0];

    // 128 threads load all 512 BF16 inputs via coalesced uint2 (4 BF16s/thread -> 1 load!)
    const uint2* st4 = reinterpret_cast<const uint2*>(state_in);
    const uint2* w14 = reinterpret_cast<const uint2*>(markov_w1 + static_cast<size_t>(pt) * R);
    uint2*       si4 = reinterpret_cast<uint2*>(s_in);
    if (tid < (R >> 2)) {
        si4[tid]            = st4[tid];
        si4[(R >> 2) + tid] = w14[tid];
    }
    __syncthreads();

    const int i = blockIdx.x * 4 + wid;
    if (i >= R) return;

    const int full_cols = 2 * R + 2 * H;
    const int twoR8     = (2 * R) >> 3; // 64 uint4 chunks for R=256 (2 per lane!)
    const uint4* s8     = reinterpret_cast<const uint4*>(s_in);

    // Preload lane's 16 BF16 input values once and reuse across all 3 gates (g=0,1,2)!
    float in0[8], in1[8];
    auto unpack_u4 = [](uint4 v, float (&out)[8]) {
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    };
    const bool exact_r256 = (twoR8 == 64 && (full_cols & 7) == 0);
    if (exact_r256) {
        unpack_u4(s8[lane],      in0);
        unpack_u4(s8[lane + 32], in1);
    }

    float raw_v[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int r = g * R + i;
        const __nv_bfloat16* wr = rnn_w + static_cast<size_t>(r) * full_cols;
        float acc = 0.0f;
        if (exact_r256) {
            const uint4* w8 = reinterpret_cast<const uint4*>(wr);
            float w0[8], w1[8];
            unpack_u4(w8[lane],      w0);
            unpack_u4(w8[lane + 32], w1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc += w0[j] * in0[j] + w1[j] * in1[j];
            }
        } else {
            const int twoR = 2 * R;
            for (int k = lane; k < twoR; k += 32) {
                acc += __bfloat162float(wr[k]) * __bfloat162float(s_in[k]);
            }
        }
        acc = warp_sum(acc) + ctx_step[r];
        raw_v[g] = __bfloat162float(__float2bfloat16(acc));
    }

    if (lane == 0) {
        float gate = 1.0f / (1.0f + expf(-raw_v[0]));
        float cand = tanhf(raw_v[1]);
        float st   = __bfloat162float(s_in[i]);
        float nst  = gate * st + (1.0f - gate) * cand;
        state_out[i]  = __float2bfloat16(nst);
        latent_out[i] = __float2bfloat16(tanhf(raw_v[2]));
    }
}

// 9. Markov Folded Bias + Base Logits -> Final Draft Logits (Grid = (V_unpad + 3) / 4, Block = 128)
//    Reads fold_w[V_unpad, 256] FP8 (only 51 MB -> 34 us!) and adds base_logits[step, v] + fold_b[v]!
__global__ void dspark_markov_logits_fp8_kernel(
    const float*         __restrict__ base_logits_row, // [V_unpad]
    const __nv_bfloat16* __restrict__ latent,          // [256]
    const uint8_t*       __restrict__ fold_w_fp8,      // [V_unpad, 256]
    const float*         __restrict__ fold_w_sc,       // [V_unpad]
    const float*         __restrict__ fold_b,          // [V_unpad]
    float*               __restrict__ out_logits,      // [V_unpad]
    int V_unpad
) {
    constexpr int R = 256;
    __shared__ float s_lat[R];
    const int tid = threadIdx.x;
    s_lat[tid]       = __bfloat162float(latent[tid]);
    s_lat[tid + 128] = __bfloat162float(latent[tid + 128]);
    __syncthreads();

    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int v    = blockIdx.x * 4 + wid;
    if (v >= V_unpad) return;

    // R = 256 = 32 lanes x 8 bytes (uint2 per lane!)
    const uint2 w8 = *reinterpret_cast<const uint2*>(fold_w_fp8 + static_cast<size_t>(v) * R + lane * 8);
    float2 f0 = cvt_e4m3x2_f32(static_cast<uint16_t>(w8.x & 0xFFFFu));
    float2 f1 = cvt_e4m3x2_f32(static_cast<uint16_t>(w8.x >> 16));
    float2 f2 = cvt_e4m3x2_f32(static_cast<uint16_t>(w8.y & 0xFFFFu));
    float2 f3 = cvt_e4m3x2_f32(static_cast<uint16_t>(w8.y >> 16));
    const int b = lane * 8;
    float acc = f0.x * s_lat[b + 0] + f0.y * s_lat[b + 1]
              + f1.x * s_lat[b + 2] + f1.y * s_lat[b + 3]
              + f2.x * s_lat[b + 4] + f2.y * s_lat[b + 5]
              + f3.x * s_lat[b + 6] + f3.y * s_lat[b + 7];
    float bias = warp_sum(acc) * fold_w_sc[v] + fold_b[v];
    if (lane == 0) {
        out_logits[v] = base_logits_row[v] + bias;
    }
}

// 10. Multi-token (T <= 8) Single-Read FP8 LM Head (+ optional softcap)!
//     LDG.128 (uint4 = 16 FP8 weights/load) + L1-cached uint4 h_in
template <int MAX_T>
__global__ void inkling2_lm_head_fp8_batch_kernel(
    const __nv_bfloat16* __restrict__ h_in,   // [T, H]
    const uint8_t*       __restrict__ W_fp8,  // [V_unpad, H]
    const float*         __restrict__ W_sc,   // [V_unpad]
    float*               __restrict__ logits, // [T, V_unpad]
    int T, int V_unpad, int H, float softcap
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v    = blockIdx.x * 4 + wid;
    if (v >= V_unpad) return;

    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    if ((H & 15) == 0) {
        const uint4* w16 = reinterpret_cast<const uint4*>(W_fp8 + static_cast<size_t>(v) * H);
        const int H16 = H >> 4;
        const int H8  = H >> 3;
        const uint4* h8_base = reinterpret_cast<const uint4*>(h_in);
        for (int i = lane; i < H16; i += 32) {
            const uint4 wv = w16[i];
            float2 w0  = cvt_e4m3x2_f32(static_cast<uint16_t>(wv.x & 0xFFFFu));
            float2 w1  = cvt_e4m3x2_f32(static_cast<uint16_t>(wv.x >> 16));
            float2 w2  = cvt_e4m3x2_f32(static_cast<uint16_t>(wv.y & 0xFFFFu));
            float2 w3  = cvt_e4m3x2_f32(static_cast<uint16_t>(wv.y >> 16));
            float2 w4  = cvt_e4m3x2_f32(static_cast<uint16_t>(wv.z & 0xFFFFu));
            float2 w5  = cvt_e4m3x2_f32(static_cast<uint16_t>(wv.z >> 16));
            float2 w6  = cvt_e4m3x2_f32(static_cast<uint16_t>(wv.w & 0xFFFFu));
            float2 w7  = cvt_e4m3x2_f32(static_cast<uint16_t>(wv.w >> 16));

            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < T) {
                    const uint4* ht = h8_base + static_cast<size_t>(t) * H8 + (i << 1);
                    const uint4 ha = __ldg(ht);
                    const uint4 hb = __ldg(ht + 1);
                    float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ha.x));
                    float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ha.y));
                    float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ha.z));
                    float2 h3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ha.w));
                    float2 h4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hb.x));
                    float2 h5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hb.y));
                    float2 h6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hb.z));
                    float2 h7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hb.w));
                    acc[t] += w0.x * h0.x + w0.y * h0.y + w1.x * h1.x + w1.y * h1.y
                            + w2.x * h2.x + w2.y * h2.y + w3.x * h3.x + w3.y * h3.y
                            + w4.x * h4.x + w4.y * h4.y + w5.x * h5.x + w5.y * h5.y
                            + w6.x * h6.x + w6.y * h6.y + w7.x * h7.x + w7.y * h7.y;
                }
            }
        }
    } else {
        const uint32_t* w4 = reinterpret_cast<const uint32_t*>(W_fp8 + static_cast<size_t>(v) * H);
        const int H4 = H >> 2;
        for (int i = lane; i < H4; i += 32) {
            uint32_t packed = w4[i];
            float2 f01 = cvt_e4m3x2_f32(static_cast<uint16_t>(packed & 0xFFFFu));
            float2 f23 = cvt_e4m3x2_f32(static_cast<uint16_t>(packed >> 16));
            const int base = i << 2;
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < T) {
                    const __nv_bfloat16* hr = h_in + static_cast<size_t>(t) * H + base;
                    acc[t] += f01.x * __bfloat162float(hr[0])
                            + f01.y * __bfloat162float(hr[1])
                            + f23.x * __bfloat162float(hr[2])
                            + f23.y * __bfloat162float(hr[3]);
                }
            }
        }
    }
    const float sc = W_sc[v];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float val = warp_sum(acc[t]) * sc;
            if (lane == 0) {
                if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
                logits[static_cast<size_t>(t) * V_unpad + v] = val;
            }
        }
    }
}

// 11. Exact sconv rollback after verify of B=8 tokens when only `n_accept` (1..8) are committed!
//     Each conv channel c restores conv_state[c, 0..2] from (backup[c, 0..2], pre_conv_x[0..n_accept-1, c]).
__global__ void inkling2_sconv_verify_rollback_kernel(
    const float*         __restrict__ backup_state, // [C, 3]
    const __nv_bfloat16* __restrict__ pre_x,        // [B, C] (saved pre-conv inputs from verify)
    float*               __restrict__ conv_state,   // [C, 3]
    int n_accept, int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = backup_state[c * 3 + 0];
    float s1 = backup_state[c * 3 + 1];
    float s2 = backup_state[c * 3 + 2];
    auto fetch = [&](int idx) -> float {
        if (idx == -3) return s0;
        if (idx == -2) return s1;
        if (idx == -1) return s2;
        return __bfloat162float(pre_x[static_cast<size_t>(idx) * C + c]);
    };
    conv_state[c * 3 + 0] = fetch(n_accept - 3);
    conv_state[c * 3 + 1] = fetch(n_accept - 2);
    conv_state[c * 3 + 2] = fetch(n_accept - 1);
}

// Helper: copy draft_toks[step] = out_tok[0] on device (zero host sync inside 7-step Markov loop!)
__global__ void dspark_store_draft_tok_kernel(
    const int32_t* __restrict__ src_tok,
    int32_t*       __restrict__ dst_arr,
    int idx
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        dst_arr[idx] = src_tok[0];
    }
}

// ============================================================================
// 12. CUDA-GRAPHABLE DEVICE-POS VERIFY KERNELS (T = B in 2..8, ZERO HOST OVERHEAD!)
// ============================================================================
__global__ void inkling2_scaled_l2_clip_batch_dev_kernel(
    __nv_bfloat16*       __restrict__ x,
    const float*         __restrict__ scale_w,
    const int32_t*       __restrict__ d_pos,
    int T, int n_heads, int head_dim,
    float threshold, bool do_log_scale,
    float log_n_floor, float log_alpha
) {
    const int idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (idx >= T * n_heads) return;
    const int lane = threadIdx.x & 31;
    const int t = idx / n_heads;
    const int h = idx % n_heads;
    const int pos_offset = d_pos[0];
    __nv_bfloat16* row = x + (static_cast<size_t>(t) * n_heads + h) * head_dim;
    const float* sc = scale_w + static_cast<size_t>(h) * head_dim;

    float ss = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float v = __bfloat162float(row[d]) * sc[d];
        ss += v * v;
    }
    float mult = fminf(1.0f, threshold / (sqrtf(warp_sum(ss)) + 1e-6f));
    if (do_log_scale) {
        float pos1 = static_cast<float>(pos_offset + t + 1);
        float ratio = fmaxf(pos1 / log_n_floor, 1.0f);
        mult *= (1.0f + log_alpha * logf(ratio));
    }
    for (int d = lane; d < head_dim; d += 32) {
        row[d] = __float2bfloat16(__bfloat162float(row[d]) * sc[d] * mult);
    }
}

__global__ void inkling2_kv_norm_store_bf16_batch_dev_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    __nv_bfloat16*       __restrict__ K_cache,
    __nv_bfloat16*       __restrict__ V_cache,
    const int32_t*       __restrict__ d_pos,
    int T, int n_kv, int head_dim, int cap, bool is_ring,
    float k_clip_thr, float eps
) {
    const int idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (idx >= T * n_kv) return;
    const int lane = threadIdx.x & 31;
    const int t = idx / n_kv;
    const int h = idx % n_kv;
    const int pos = d_pos[0] + t;
    const int slot = is_ring ? (pos % cap) : pos;

    const __nv_bfloat16* kr = K_in + (static_cast<size_t>(t) * n_kv + h) * head_dim;
    const __nv_bfloat16* vr = V_in + (static_cast<size_t>(t) * n_kv + h) * head_dim;
    __nv_bfloat16* kd = K_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;
    __nv_bfloat16* vd = V_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;

    float ssk = 0.0f, ssv = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float kv = __bfloat162float(kr[d]);
        float vv = __bfloat162float(vr[d]);
        ssk += kv * kv;
        ssv += vv * vv;
    }
    float k_mult = fminf(1.0f, k_clip_thr / (sqrtf(warp_sum(ssk)) + 1e-6f));
    float v_mult = rsqrtf(warp_sum(ssv) / static_cast<float>(head_dim) + eps);
    for (int d = lane; d < head_dim; d += 32) {
        kd[d] = __float2bfloat16(__bfloat162float(kr[d]) * k_mult);
        vd[d] = __float2bfloat16(__bfloat162float(vr[d]) * v_mult);
    }
}

__global__ void inkling2_kv_norm_store_fp8_batch_dev_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    uint8_t*             __restrict__ K_cache,
    float*               __restrict__ K_sc,
    uint8_t*             __restrict__ V_cache,
    float*               __restrict__ V_sc,
    const int32_t*       __restrict__ d_pos,
    int T, int n_kv, int head_dim, int cap, bool is_ring,
    float k_clip_thr, float eps
) {
    const int idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (idx >= T * n_kv) return;
    const int lane = threadIdx.x & 31;
    const int t = idx / n_kv;
    const int h = idx % n_kv;
    const int pos = d_pos[0] + t;
    const int slot = is_ring ? (pos % cap) : pos;

    const __nv_bfloat16* kr = K_in + (static_cast<size_t>(t) * n_kv + h) * head_dim;
    const __nv_bfloat16* vr = V_in + (static_cast<size_t>(t) * n_kv + h) * head_dim;

    float ssk = 0.0f, ssv = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float kv = __bfloat162float(kr[d]);
        float vv = __bfloat162float(vr[d]);
        ssk += kv * kv;
        ssv += vv * vv;
    }
    float k_mult = fminf(1.0f, k_clip_thr / (sqrtf(warp_sum(ssk)) + 1e-6f));
    float v_mult = rsqrtf(warp_sum(ssv) / static_cast<float>(head_dim) + eps);

    float kmax = 0.0f, vmax = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        kmax = fmaxf(kmax, fabsf(__bfloat162float(kr[d]) * k_mult));
        vmax = fmaxf(vmax, fabsf(__bfloat162float(vr[d]) * v_mult));
    }
    float ksc = fmaxf(warp_max(kmax) / 448.0f, 1e-8f);
    float vsc = fmaxf(warp_max(vmax) / 448.0f, 1e-8f);
    if (lane == 0) {
        K_sc[static_cast<size_t>(slot) * n_kv + h] = ksc;
        V_sc[static_cast<size_t>(slot) * n_kv + h] = vsc;
    }
    uint8_t* kd = K_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;
    uint8_t* vd = V_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;
    float iksc = 1.0f / ksc, ivsc = 1.0f / vsc;
    for (int d = lane; d < head_dim; d += 32) {
        kd[d] = fast_f32_to_fp8_e4m3(__bfloat162float(kr[d]) * k_mult * iksc);
        vd[d] = fast_f32_to_fp8_e4m3(__bfloat162float(vr[d]) * v_mult * ivsc);
    }
}

// Fused 1-kernel rollback of ALL 48 effective layers x 4 conv_states (replaces 192 launches -> 0.02ms!)
__global__ void inkling2_sconv_verify_rollback_all_kernel(
    const uint8_t* __restrict__ backup_slab,
    const uint8_t* __restrict__ hist_slab,
    uint8_t*       __restrict__ conv_slab,
    int n_accept, int n_eff, int C_kv, int H,
    size_t per_conv_sl, size_t off_v_c, size_t off_attn_c, size_t off_mlp_c,
    size_t per_hist_sl, size_t off_v_h, size_t off_attn_h, size_t off_mlp_h
) {
    // blockIdx.y = eff_li * 4 + which (0..191), blockIdx.x = channel chunk
    const int ew    = blockIdx.y;
    const int eff   = ew >> 2;
    const int which = ew & 3;
    if (eff >= n_eff) return;

    const int C = (which < 2) ? C_kv : H;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const size_t c_off = (which == 0) ? 0ULL : (which == 1 ? off_v_c : (which == 2 ? off_attn_c : off_mlp_c));
    const size_t h_off = (which == 0) ? 0ULL : (which == 1 ? off_v_h : (which == 2 ? off_attn_h : off_mlp_h));

    const float*         bk = reinterpret_cast<const float*>(backup_slab + static_cast<size_t>(eff) * per_conv_sl + c_off);
    const __nv_bfloat16* px = reinterpret_cast<const __nv_bfloat16*>(hist_slab + static_cast<size_t>(eff) * per_hist_sl + h_off);
    float*               cs = reinterpret_cast<float*>(conv_slab + static_cast<size_t>(eff) * per_conv_sl + c_off);

    float s0 = bk[c * 3 + 0];
    float s1 = bk[c * 3 + 1];
    float s2 = bk[c * 3 + 2];
    auto fetch = [&](int idx) -> float {
        if (idx == -3) return s0;
        if (idx == -2) return s1;
        if (idx == -1) return s2;
        return __bfloat162float(px[static_cast<size_t>(idx) * C + c]);
    };
    cs[c * 3 + 0] = fetch(n_accept - 3);
    cs[c * 3 + 1] = fetch(n_accept - 2);
    cs[c * 3 + 2] = fetch(n_accept - 1);
}

// Fused sconv + save pre-conv input (eliminates 192 separate cudaMemcpyAsync calls inside verify!)
__global__ void inkling2_static_sconv_record_kernel(
    __nv_bfloat16* __restrict__ x,          // [T, C] (in-place)
    float*         __restrict__ conv_state, // [C, 3]
    const float*   __restrict__ w,          // [C, 4]
    __nv_bfloat16* __restrict__ pre_x_out,  // [T, C]
    int T, int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = conv_state[c * 3 + 0];
    float s1 = conv_state[c * 3 + 1];
    float s2 = conv_state[c * 3 + 2];
    const float w0 = w[c * 4 + 0];
    const float w1 = w[c * 4 + 1];
    const float w2 = w[c * 4 + 2];
    const float w3 = w[c * 4 + 3];
    for (int t = 0; t < T; ++t) {
        __nv_bfloat16 raw = x[static_cast<size_t>(t) * C + c];
        pre_x_out[static_cast<size_t>(t) * C + c] = raw;
        float cur = __bfloat162float(raw);
        float y   = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        x[static_cast<size_t>(t) * C + c] = __float2bfloat16((y + cur) * 0.4472135955f);
        s0 = s1; s1 = s2; s2 = cur;
    }
    conv_state[c * 3 + 0] = s0;
    conv_state[c * 3 + 1] = s1;
    conv_state[c * 3 + 2] = s2;
}

__global__ void inkling2_dynamic_sconv_record_kernel(
    __nv_bfloat16* __restrict__ x,
    float*         __restrict__ conv_state,
    const float*   __restrict__ static_w,
    const float*   __restrict__ dyn_w,
    __nv_bfloat16* __restrict__ pre_x_out,
    int T, int C, int head_dim
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int h = c / head_dim;
    const int n_heads = C / head_dim;
    float s0 = conv_state[c * 3 + 0];
    float s1 = conv_state[c * 3 + 1];
    float s2 = conv_state[c * 3 + 2];
    const float sw0 = static_w[0 * C + c];
    const float sw1 = static_cast<float>(static_w[1 * C + c]);
    const float sw2 = static_cast<float>(static_w[2 * C + c]);
    const float sw3 = static_cast<float>(static_w[3 * C + c]);
    for (int t = 0; t < T; ++t) {
        const float* dw = dyn_w + (static_cast<size_t>(t) * n_heads + h) * 4;
        __nv_bfloat16 raw = x[static_cast<size_t>(t) * C + c];
        pre_x_out[static_cast<size_t>(t) * C + c] = raw;
        float cur = __bfloat162float(raw);
        float y   = (sw0 + dw[0]) * cur + (sw1 + dw[1]) * s2 + (sw2 + dw[2]) * s1 + (sw3 + dw[3]) * s0;
        x[static_cast<size_t>(t) * C + c] = __float2bfloat16((y + cur) * 0.3333333433f);
        s0 = s1; s1 = s2; s2 = cur;
    }
    conv_state[c * 3 + 0] = s0;
    conv_state[c * 3 + 1] = s1;
    conv_state[c * 3 + 2] = s2;
}

// Device-pos T=1 DSpark Context K/V Norm + RoPE + Store (for 100% graphed Adaptive T=1 tap-sync!)
__global__ void dspark_k_ctx_norm_rope_store_t1_dev_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    const float*         __restrict__ k_norm_w,
    __nv_bfloat16*       __restrict__ K_cache,
    __nv_bfloat16*       __restrict__ V_cache,
    const int32_t*       __restrict__ d_pos,
    int cap, bool is_ring, float rope_theta, float eps
) {
    constexpr int D = 128;
    constexpr int half = 64;
    constexpr int n_kv = 8;
    const int h = blockIdx.x;
    const int i = threadIdx.x; // 0..63
    const int pos = d_pos[0];
    const int slot = is_ring ? (pos % cap) : pos;

    const __nv_bfloat16* kr = K_in + static_cast<size_t>(h) * D;
    const __nv_bfloat16* vr = V_in + static_cast<size_t>(h) * D;
    __nv_bfloat16* kd = K_cache + (static_cast<size_t>(slot) * n_kv + h) * D;
    __nv_bfloat16* vd = V_cache + (static_cast<size_t>(slot) * n_kv + h) * D;

    __shared__ float s_w[2];
    float k0 = __bfloat162float(kr[i]);
    float k1 = __bfloat162float(kr[i + half]);
    float ss = k0 * k0 + k1 * k1;
    float wsum = warp_sum(ss);
    if ((i & 31) == 0) s_w[i >> 5] = wsum;
    __syncthreads();
    float inv = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(D) + eps);

    k0 = __bfloat162float(__float2bfloat16(k0 * inv * k_norm_w[i]));
    k1 = __bfloat162float(__float2bfloat16(k1 * inv * k_norm_w[i + half]));

    float freq = powf(rope_theta, -static_cast<float>(2 * i) / static_cast<float>(D));
    float ang = static_cast<float>(pos) * freq;
    float s, c;
    __sincosf(ang, &s, &c);
    kd[i]        = __float2bfloat16(k0 * c - k1 * s);
    kd[i + half] = __float2bfloat16(k1 * c + k0 * s);
    vd[i]        = vr[i];
    vd[i + half] = vr[i + half];
}

// ============================================================================
// 13. Device-Pointer DSpark Propose Kernels (1-Graph Propose+Verify)
//     + Shared-KV Split-KV T<=8 Attention (8x less KV HBM reads + 8-split long-ctx)
// ============================================================================
__global__ void dspark_embed_block_dev_kernel(
    const int32_t*       __restrict__ d_anchor_tok, // [1]
    const __nv_bfloat16* __restrict__ embed_w,      // [V, H]
    const float*         __restrict__ embed_norm,   // [H]
    const __nv_bfloat16* __restrict__ mask_embed,   // [H]
    __nv_bfloat16*       __restrict__ out,          // [B, H]
    int H, float eps
) {
    __shared__ float s_w[8];
    const int b   = blockIdx.x;
    const int tid = threadIdx.x;
    __nv_bfloat16* dst = out + static_cast<size_t>(b) * H;
    if (b == 0) {
        const int32_t anchor_tok = d_anchor_tok[0];
        const __nv_bfloat16* row = embed_w + static_cast<size_t>(anchor_tok) * H;
        float ss = 0.0f;
        for (int i = tid; i < H; i += blockDim.x) {
            float v = __bfloat162float(row[i]);
            ss += v * v;
        }
        const float inv = rsqrtf(block_sum_256(ss, s_w) / static_cast<float>(H) + eps);
        for (int i = tid; i < H; i += blockDim.x) {
            dst[i] = __float2bfloat16(__bfloat162float(row[i]) * inv * embed_norm[i]);
        }
    } else {
        for (int i = tid; i < H; i += blockDim.x) {
            dst[i] = mask_embed[i];
        }
    }
}

__global__ void dspark_qk_norm_rope_store_block_dev_kernel(
    __nv_bfloat16*       __restrict__ Q_io,    // [B, 24, 128]
    const __nv_bfloat16* __restrict__ K_in,    // [B, 8, 128]
    const __nv_bfloat16* __restrict__ V_in,    // [B, 8, 128]
    const float*         __restrict__ q_norm,  // [128]
    const float*         __restrict__ k_norm,  // [128]
    __nv_bfloat16*       __restrict__ K_cache, // [cap, 8, 128]
    __nv_bfloat16*       __restrict__ V_cache, // [cap, 8, 128]
    const int32_t*       __restrict__ d_pos,   // [1]
    int cap, bool is_ring, float rope_theta, float eps
) {
    constexpr int n_q  = 24;
    constexpr int n_kv = 8;
    constexpr int D    = 128;
    constexpr int HALF = 64;
    __shared__ float s_w[2];

    const int b   = blockIdx.x;
    const int h   = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = d_pos[0] + b;

    const bool is_q = (h < n_q);
    const int kh    = h - n_q;
    const __nv_bfloat16* src = is_q
        ? (Q_io + (static_cast<size_t>(b) * n_q + h) * D)
        : (K_in + (static_cast<size_t>(b) * n_kv + kh) * D);
    const float* nw = is_q ? q_norm : k_norm;

    float x1 = __bfloat162float(src[tid]);
    float x2 = __bfloat162float(src[tid + HALF]);
    float ss = warp_sum(x1 * x1 + x2 * x2);
    if ((tid & 31) == 0) s_w[tid >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(D) + eps);

    float n1 = __bfloat162float(__float2bfloat16(x1 * inv * nw[tid]));
    float n2 = __bfloat162float(__float2bfloat16(x2 * inv * nw[tid + HALF]));

    const float inv_freq = powf(rope_theta, -static_cast<float>(2 * tid) / static_cast<float>(D));
    const float angle    = static_cast<float>(pos) * inv_freq;
    float s, c;
    __sincosf(angle, &s, &c);

    __nv_bfloat16 o1 = __float2bfloat16(n1 * c - n2 * s);
    __nv_bfloat16 o2 = __float2bfloat16(n2 * c + n1 * s);

    if (is_q) {
        __nv_bfloat16* qd = Q_io + (static_cast<size_t>(b) * n_q + h) * D;
        qd[tid]        = o1;
        qd[tid + HALF] = o2;
    } else {
        const int slot = is_ring ? (pos % cap) : pos;
        __nv_bfloat16* kd = K_cache + (static_cast<size_t>(slot) * n_kv + kh) * D;
        __nv_bfloat16* vd = V_cache + (static_cast<size_t>(slot) * n_kv + kh) * D;
        const __nv_bfloat16* vr = V_in + (static_cast<size_t>(b) * n_kv + kh) * D;
        kd[tid]        = o1;
        kd[tid + HALF] = o2;
        vd[tid]        = vr[tid];
        vd[tid + HALF] = vr[tid + HALF];
    }
}

// Shared-KV Split-KV Bidirectional DSpark Block Attention (Grid = (N_SPLITS=8, n_q=24), Block = 128)
// Reads each KV slot ONCE across all B<=8 queries (8x less HBM!) + 8-way KV split for long context!
template <int N_SPLITS, int MAX_B>
__global__ void dspark_block_attn_split_dev_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [B, 24, 128]
    const __nv_bfloat16* __restrict__ K_cache, // [cap, 8, 128]
    const __nv_bfloat16* __restrict__ V_cache, // [cap, 8, 128]
    float*               __restrict__ part_m,  // [B, 24, N_SPLITS]
    float*               __restrict__ part_l,  // [B, 24, N_SPLITS]
    float*               __restrict__ part_o,  // [B, 24, N_SPLITS, 128]
    const int32_t*       __restrict__ d_pos,   // [1]
    int B, int cap, int swa_win, bool is_ring
) {
    constexpr int n_q  = 24;
    constexpr int n_kv = 8;
    constexpr int D    = 128;
    constexpr float attn_scale = 0.08838834764831845f;

    alignas(16) __shared__ __nv_bfloat16 s_Q[MAX_B * D]; // 2 KiB
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * D];

    const int sp   = blockIdx.x;
    const int qh   = blockIdx.y;
    const int kvh  = qh / 3;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int anchor_pos = d_pos[0];
    const int kv_start   = (is_ring && anchor_pos >= swa_win) ? (anchor_pos - swa_win) : 0;
    const int kv_end     = anchor_pos + B;
    const int total_kv   = kv_end - kv_start;
    const int chunk      = (total_kv + N_SPLITS - 1) / N_SPLITS;
    const int my_start   = kv_start + sp * chunk;
    const int my_end     = min(kv_end, my_start + chunk);

    if (my_start >= my_end) {
        if (tid < B) {
            const size_t idx = (static_cast<size_t>(tid) * n_q + qh) * N_SPLITS + sp;
            part_m[idx] = -1e30f;
            part_l[idx] = 0.0f;
        }
        return;
    }

    // Load Q[0..B-1, qh, 0..127] into SMEM once
    for (int idx = tid; idx < B * (D / 4); idx += 128) {
        const int b  = idx / (D / 4);
        const int d4 = (idx % (D / 4)) * 4;
        *reinterpret_cast<uint2*>(&s_Q[b * D + d4]) =
            *reinterpret_cast<const uint2*>(Q + (static_cast<size_t>(b) * n_q + qh) * D + d4);
    }
    __syncthreads();

    float m_i[MAX_B], l_i[MAX_B], o0[MAX_B], o1[MAX_B], o2[MAX_B], o3[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        m_i[b] = -1e30f; l_i[b] = 0.0f;
        o0[b] = 0.0f; o1[b] = 0.0f; o2[b] = 0.0f; o3[b] = 0.0f;
    }

    for (int kv_pos = my_start + wid; kv_pos < my_end; kv_pos += 4) {
        const int slot = is_ring ? (kv_pos % cap) : kv_pos;
        const size_t base = (static_cast<size_t>(slot) * n_kv + kvh) * D + lane * 4;
        const uint2 kv2 = *reinterpret_cast<const uint2*>(K_cache + base);
        const uint2 vv2 = *reinterpret_cast<const uint2*>(V_cache + base);
        float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv2.x));
        float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv2.y));
        float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv2.x));
        float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv2.y));

        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                const uint2 qv = *reinterpret_cast<const uint2*>(&s_Q[b * D + lane * 4]);
                float2 qf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
                float2 qf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
                float dot   = warp_sum(qf0.x * kf0.x + qf0.y * kf0.y + qf1.x * kf1.x + qf1.y * kf1.y) * attn_scale;
                float m_new = fmaxf(m_i[b], dot);
                float alpha = expf(m_i[b] - m_new);
                float p     = expf(dot - m_new);
                l_i[b] = l_i[b] * alpha + p;
                o0[b]  = o0[b] * alpha + p * vf0.x;
                o1[b]  = o1[b] * alpha + p * vf0.y;
                o2[b]  = o2[b] * alpha + p * vf1.x;
                o3[b]  = o3[b] * alpha + p * vf1.y;
                m_i[b] = m_new;
            }
        }
    }

    // Merge 4 warps per b using shared s_o[4*D] (only 2 KiB SMEM!)
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < B) {
            if (lane == 0) { s_m[wid] = m_i[b]; s_l[wid] = l_i[b]; }
            s_o[wid * D + lane * 4 + 0] = o0[b];
            s_o[wid * D + lane * 4 + 1] = o1[b];
            s_o[wid * D + lane * 4 + 2] = o2[b];
            s_o[wid * D + lane * 4 + 3] = o3[b];
            __syncthreads();
            if (wid == 0) {
                float m_sp = -3.402823466e+38f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (s_l[w] > 0.0f) m_sp = fmaxf(m_sp, s_m[w]);
                }
                float l_sp = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (s_l[w] > 0.0f) {
                        float sc = expf(s_m[w] - m_sp);
                        l_sp += s_l[w] * sc;
                        a0 += s_o[w * D + lane * 4 + 0] * sc;
                        a1 += s_o[w * D + lane * 4 + 1] * sc;
                        a2 += s_o[w * D + lane * 4 + 2] * sc;
                        a3 += s_o[w * D + lane * 4 + 3] * sc;
                    }
                }
                const size_t idx = (static_cast<size_t>(b) * n_q + qh) * N_SPLITS + sp;
                if (lane == 0) {
                    part_m[idx] = m_sp;
                    part_l[idx] = l_sp;
                }
                *reinterpret_cast<float4*>(part_o + idx * D + lane * 4) = make_float4(a0, a1, a2, a3);
            }
            __syncthreads();
        }
    }
}

template <int N_SPLITS>
__global__ void dspark_block_attn_split_reduce_kernel(
    const float*   __restrict__ part_m, // [B, 24, N_SPLITS]
    const float*   __restrict__ part_l, // [B, 24, N_SPLITS]
    const float*   __restrict__ part_o, // [B, 24, N_SPLITS, 128]
    __nv_bfloat16* __restrict__ out     // [B, 24, 128]
) {
    constexpr int n_q = 24;
    constexpr int D   = 128;
    const int b  = blockIdx.x;
    const int qh = blockIdx.y;
    const int d  = threadIdx.x; // 0..127
    const size_t base = (static_cast<size_t>(b) * n_q + qh) * N_SPLITS;

    float m_all = -3.402823466e+38f;
    #pragma unroll
    for (int s = 0; s < N_SPLITS; ++s) {
        if (part_l[base + s] > 0.0f) m_all = fmaxf(m_all, part_m[base + s]);
    }
    float l_all = 0.0f, acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < N_SPLITS; ++s) {
        float ls = part_l[base + s];
        if (ls > 0.0f) {
            float sc = expf(part_m[base + s] - m_all);
            l_all += ls * sc;
            acc   += part_o[(base + s) * D + d] * sc;
        }
    }
    out[(static_cast<size_t>(b) * n_q + qh) * D + d] = __float2bfloat16((l_all > 0.0f) ? (acc / l_all) : 0.0f);
}

// Shared-KV Split-KV Target Verify Attention (Grid = (N_SPLITS=8, n_q=24), Block = 128)
// Reads KV cache ONCE across all T<=8 verify tokens (8x less HBM + 8-way long-context split!)
template <bool USE_FP8_KV, int N_SPLITS, int MAX_T>
__global__ void inkling2_attn_split_batch_dev_kernel(
    const __nv_bfloat16* __restrict__ Q,        // [T, 24, 128]
    const __nv_bfloat16* __restrict__ R,        // [T, 24, 16]
    const __nv_bfloat16* __restrict__ rel_proj, // [16, 1024]
    const void*          __restrict__ K_cache,
    const float*         __restrict__ K_sc,
    const void*          __restrict__ V_cache,
    const float*         __restrict__ V_sc,
    float*               __restrict__ part_m,   // [T, 24, N_SPLITS]
    float*               __restrict__ part_l,   // [T, 24, N_SPLITS]
    float*               __restrict__ part_o,   // [T, 24, N_SPLITS, 128]
    const int32_t*       __restrict__ d_pos,    // [1]
    int T, int cap, int window_size, bool is_ring
) {
    constexpr int n_q  = 24;
    constexpr int n_kv = 8;
    constexpr int D    = 128;
    constexpr int d_rel = 16;
    constexpr int rel_ext = 1024;
    constexpr float attn_scale = 0.08838834764831845f;

    alignas(16) __shared__ __nv_bfloat16 s_Q[MAX_T * D];     // 2 KiB
    __shared__ float s_R[MAX_T * d_rel];                     // 512 B
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * D];                             // 2 KiB

    const int sp   = blockIdx.x;
    const int qh   = blockIdx.y;
    const int kvh  = qh / 3;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int q_pos0   = d_pos[0];
    const int kv_start = (window_size > 0 && q_pos0 >= window_size) ? (q_pos0 - window_size + 1) : 0;
    const int kv_end   = q_pos0 + T;
    const int total_kv = kv_end - kv_start;
    const int chunk    = (total_kv + N_SPLITS - 1) / N_SPLITS;
    const int my_start = kv_start + sp * chunk;
    const int my_end   = min(kv_end, my_start + chunk);

    if (my_start >= my_end) {
        if (tid < T) {
            const size_t idx = (static_cast<size_t>(tid) * n_q + qh) * N_SPLITS + sp;
            part_m[idx] = -1e30f;
            part_l[idx] = 0.0f;
        }
        return;
    }

    for (int idx = tid; idx < T * (D / 4); idx += 128) {
        const int t  = idx / (D / 4);
        const int d4 = (idx % (D / 4)) * 4;
        *reinterpret_cast<uint2*>(&s_Q[t * D + d4]) =
            *reinterpret_cast<const uint2*>(Q + (static_cast<size_t>(t) * n_q + qh) * D + d4);
    }
    for (int idx = tid; idx < T * d_rel; idx += 128) {
        const int t = idx / d_rel;
        const int r = idx % d_rel;
        s_R[idx] = __bfloat162float(R[(static_cast<size_t>(t) * n_q + qh) * d_rel + r]);
    }
    __syncthreads();

    float m_i[MAX_T], l_i[MAX_T], o0[MAX_T], o1[MAX_T], o2[MAX_T], o3[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        m_i[t] = -1e30f; l_i[t] = 0.0f;
        o0[t] = 0.0f; o1[t] = 0.0f; o2[t] = 0.0f; o3[t] = 0.0f;
    }

    const __nv_bfloat16* K_bf = reinterpret_cast<const __nv_bfloat16*>(K_cache);
    const __nv_bfloat16* V_bf = reinterpret_cast<const __nv_bfloat16*>(V_cache);
    const uint8_t*       K_u8 = reinterpret_cast<const uint8_t*>(K_cache);
    const uint8_t*       V_u8 = reinterpret_cast<const uint8_t*>(V_cache);

    for (int kv_pos = my_start + wid; kv_pos < my_end; kv_pos += 4) {
        const int slot = is_ring ? (kv_pos % cap) : kv_pos;
        const size_t base = (static_cast<size_t>(slot) * n_kv + kvh) * D + lane * 4;
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if constexpr (USE_FP8_KV) {
            const float ks = K_sc[static_cast<size_t>(slot) * n_kv + kvh];
            const float vs = V_sc[static_cast<size_t>(slot) * n_kv + kvh];
            const uint32_t kp = *reinterpret_cast<const uint32_t*>(K_u8 + base);
            const uint32_t vp = *reinterpret_cast<const uint32_t*>(V_u8 + base);
            float2 kf0 = cvt_e4m3x2_f32(static_cast<uint16_t>(kp & 0xFFFFu));
            float2 kf1 = cvt_e4m3x2_f32(static_cast<uint16_t>(kp >> 16));
            float2 vf0 = cvt_e4m3x2_f32(static_cast<uint16_t>(vp & 0xFFFFu));
            float2 vf1 = cvt_e4m3x2_f32(static_cast<uint16_t>(vp >> 16));
            k0 = kf0.x * ks; k1 = kf0.y * ks; k2 = kf1.x * ks; k3 = kf1.y * ks;
            v0 = vf0.x * vs; v1 = vf0.y * vs; v2 = vf1.x * vs; v3 = vf1.y * vs;
        } else {
            const uint2 kv2 = *reinterpret_cast<const uint2*>(K_bf + base);
            const uint2 vv2 = *reinterpret_cast<const uint2*>(V_bf + base);
            float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv2.x));
            float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv2.y));
            float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv2.x));
            float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv2.y));
            k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
            v0 = vf0.x; v1 = vf0.y; v2 = vf1.x; v3 = vf1.y;
        }

        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const int dist = (q_pos0 + t) - kv_pos;
                if (dist >= 0 && (window_size <= 0 || dist < window_size)) {
                    const uint2 qv = *reinterpret_cast<const uint2*>(&s_Q[t * D + lane * 4]);
                    float2 qf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
                    float2 qf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
                    float dot = warp_sum(qf0.x * k0 + qf0.y * k1 + qf1.x * k2 + qf1.y * k3) * attn_scale;
                    if (dist < rel_ext) {
                        float rb = 0.0f;
                        if (lane < 16) rb = s_R[t * d_rel + lane] * __bfloat162float(rel_proj[lane * rel_ext + dist]);
                        dot += warp_sum(rb);
                    }
                    float m_new = fmaxf(m_i[t], dot);
                    float alpha = expf(m_i[t] - m_new);
                    float p     = expf(dot - m_new);
                    l_i[t] = l_i[t] * alpha + p;
                    o0[t]  = o0[t] * alpha + p * v0;
                    o1[t]  = o1[t] * alpha + p * v1;
                    o2[t]  = o2[t] * alpha + p * v2;
                    o3[t]  = o3[t] * alpha + p * v3;
                    m_i[t] = m_new;
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            if (lane == 0) { s_m[wid] = m_i[t]; s_l[wid] = l_i[t]; }
            s_o[wid * D + lane * 4 + 0] = o0[t];
            s_o[wid * D + lane * 4 + 1] = o1[t];
            s_o[wid * D + lane * 4 + 2] = o2[t];
            s_o[wid * D + lane * 4 + 3] = o3[t];
            __syncthreads();
            if (wid == 0) {
                float m_sp = -3.402823466e+38f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (s_l[w] > 0.0f) m_sp = fmaxf(m_sp, s_m[w]);
                }
                float l_sp = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (s_l[w] > 0.0f) {
                        float sc = expf(s_m[w] - m_sp);
                        l_sp += s_l[w] * sc;
                        a0 += s_o[w * D + lane * 4 + 0] * sc;
                        a1 += s_o[w * D + lane * 4 + 1] * sc;
                        a2 += s_o[w * D + lane * 4 + 2] * sc;
                        a3 += s_o[w * D + lane * 4 + 3] * sc;
                    }
                }
                const size_t idx = (static_cast<size_t>(t) * n_q + qh) * N_SPLITS + sp;
                if (lane == 0) {
                    part_m[idx] = m_sp;
                    part_l[idx] = l_sp;
                }
                *reinterpret_cast<float4*>(part_o + idx * D + lane * 4) = make_float4(a0, a1, a2, a3);
            }
            __syncthreads();
        }
    }
}

template <int N_SPLITS>
__global__ void inkling2_attn_split_reduce_batch_kernel(
    const float*   __restrict__ part_m, // [T, 24, N_SPLITS]
    const float*   __restrict__ part_l, // [T, 24, N_SPLITS]
    const float*   __restrict__ part_o, // [T, 24, N_SPLITS, 128]
    const float*   __restrict__ sinks,  // [T, 24]
    __nv_bfloat16* __restrict__ out     // [T, 24, 128]
) {
    constexpr int n_q = 24;
    constexpr int D   = 128;
    const int t  = blockIdx.x;
    const int qh = blockIdx.y;
    const int d  = threadIdx.x; // 0..127
    const size_t th   = static_cast<size_t>(t) * n_q + qh;
    const size_t base = th * N_SPLITS;

    const float sink_logit = sinks[th];
    float m_all = sink_logit;
    #pragma unroll
    for (int s = 0; s < N_SPLITS; ++s) {
        if (part_l[base + s] > 0.0f) m_all = fmaxf(m_all, part_m[base + s]);
    }
    float l_all = expf(sink_logit - m_all);
    float acc   = 0.0f;
    #pragma unroll
    for (int s = 0; s < N_SPLITS; ++s) {
        float ls = part_l[base + s];
        if (ls > 0.0f) {
            float sc = expf(part_m[base + s] - m_all);
            l_all += ls * sc;
            acc   += part_o[(base + s) * D + d] * sc;
        }
    }
    out[th * D + d] = __float2bfloat16(acc / l_all);
}

} // namespace optc::inkling2
