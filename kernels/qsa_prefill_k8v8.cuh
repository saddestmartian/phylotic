#pragma once
// PoC-A: High-Throughput Persistent Scaled-K8V8 Sparse QSA Prefill (`qsa_prefill_k8v8.cuh`)
// Target: RTX 5090 (sm_120a Blackwell)
//
// Contiguous 2 KB per-4-token-block Persistent K8V8 PagedKV Layout:
//   KV_pages_k8v8 : [max_pages, Hkv, 128_blks, 512] uint32_t  (2048 B / block)
//     - u32 [  0..255] : K_i8[4_toks][64_u32]   (4 tokens x 256 s8 = 1024 B)
//     - u32 [256..511] : V_blk[256_D]           (256 dims x 4 packed tok s8 = 1024 B, exact m16n8k32 A-layout!)
//   KV_pages_sc   : [max_pages, Hkv, 128_blks, 8] float       (32 B / block)
//     - f32 [0..3] : K_sc[0..3]
//     - f32 [4..7] : V_sc[0..3]
//
// Kernels:
//   1. `qsa_fused_norm_rope_scatter_k8v8_kernel`    — eliminates `qsa_split_qg_kv`, writes BF16 + K8V8 in 1 pass
//   2. `qsa_quantize_bf16_pages_to_k8v8_v2_kernel`  — converts BF16 KV pages to K8V8 on PrefixSnapshot restore
//   3. `qsa_flash_sparse_k8v8_s1_4cta_kernel`       — 23.6 KB SMEM (4 CTAs/SM), overlapped cp.async.cg, XOR-swizzled
//                                                     m16n8k32 s8*s8 (Q@K^T) + s8*u8 (P@V with folded V_sc)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cmath>
#include <cstdlib>

namespace optc::kernels {

// ============================================================================
// Wave H Runtime Env Knobs (cached once per process, 100% CUDA-Graph safe)
// ============================================================================
inline bool optc_qsa_env_flag(const char* name, bool default_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    return !(v[0] == '0' && v[1] == '\0') &&
           !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

// Item #7: Vectorized uint4 + warp-shuffle RoPE + packed 4-token V-block K8V8 scatter (default ON)
inline bool optc_qsa_rope_vec() noexcept {
    static const bool enabled = optc_qsa_env_flag("OPTC_QSA_ROPE_VEC", true);
    return enabled;
}

// Item #3: Zero-merge shared-index G=2/G=4 QSA sparse K8V8 prefill kernel (default ON)
inline bool optc_qsa_prefill_g2() noexcept {
    static const bool enabled = optc_qsa_env_flag("OPTC_QSA_PREFILL_G2", true);
    return enabled;
}

// Wave H3: 256-thread (8-warp) BKV=64 2-CTA/SM (16 warps/SM) QSA sparse K8V8 prefill (default ON)
// - Halves main-loop iterations (64 -> 32 for B=512) & __syncthreads() barriers (192 -> 96)
// - Aliases sh_S inside sh_K (0 B extra SMEM, 0 bank conflicts, vectorized STS.64/LDS.64)
// - ldmatrix.x4/x2 for Q@K^T, 1-warp-per-head Softmax with folded-log2e ex2.approx + rcp.approx
// - 1-shuffle sh_PW2 packing, 100% cp.async K/V/scales, L2-friendly (t_grp, hq_grp) grid swizzle
inline bool optc_qsa_sparse_h3() noexcept {
    static const bool enabled = optc_qsa_env_flag("OPTC_QSA_SPARSE_H3", true);
    return enabled;
}

// Wave Y3: Blackwell sm_120a Direct-LDG.256 Zero-KV-SMEM G=2 QSA Sparse K8V8 Prefill (default ON)
// - Eliminates sh_K (8 KB) and sh_V (8 KB) completely via coalesced 2x LDG.256
//   (`ld.global.nc.L1::no_allocate.L2::256B.v4.b64`: bypasses L1 thrash, preserves L2 reuse + 256B prefetch)
//   using exact K-dim permutation invariance for Q@K^T and epilogue D-unpermutation for P@V
// - Drops static SMEM from 24,200 B -> 8,288 B (5-6 CTAs/SM = 20-24 warps/SM, 0B spills)
// - Cuts CTA barriers from 3 -> 2 per tile (192 -> 128 for B=512) with zero cp.async.wait stalls on KV
// - ldmatrix.x4 Q loads, folded-LOG2E ex2.approx + rcp.approx softmax, 2-shfl sh_PW2 pack,
//   hoisted 6x LDS.64 P@V, and 1-thread/16 async metadata/scale prefetch
inline bool optc_qsa_prefill_y3() noexcept {
    static const bool enabled = optc_qsa_env_flag("OPTC_QSA_PREFILL_Y3", true);
    return enabled;
}

// ============================================================================
// 1) Fused Q/K Per-Head RMSNorm + Partial IMRoPE(64) + BF16 + Contiguous-2KB K8V8 Scatter
//    Reads Q directly from QG_in [T, 2*C_q] and K,V directly from KV_in [T, 2*C_kv] -> eliminates qsa_split_qg_kv!
// ============================================================================
template <int D = 256, int N_ROT = 64>
__global__ void qsa_fused_norm_rope_scatter_k8v8_kernel(
    const __nv_bfloat16* __restrict__ QG_in,   // [T, 2*Hq*D] (Q in [0..C_q), Gate in [C_q..2*C_q))
    const __nv_bfloat16* __restrict__ KV_in,   // [T, 2*Hkv*D] (K in [0..C_kv), V in [C_kv..2*C_kv))
    __nv_bfloat16* __restrict__ Q_out,         // [T, Hq, D] BF16 (normed + RoPE'd)
    const float* __restrict__ q_gamma,         // [D]
    const float* __restrict__ k_gamma,         // [D]
    __nv_bfloat16* __restrict__ K_pages_bf16,  // [P, Hkv, 512, D] BF16
    __nv_bfloat16* __restrict__ V_pages_bf16,  // [P, Hkv, 512, D] BF16
    uint8_t* __restrict__ KV_pages_k8v8,       // [P, Hkv, 128, 2048] (nullptr to skip K8V8)
    float* __restrict__ KV_pages_sc,           // [P, Hkv, 128, 8]    (nullptr to skip K8V8)
    const int32_t* __restrict__ page_table,    // [max_pages]
    const int32_t* __restrict__ pos_ids,       // [T]
    int T, int Hq, int Hkv,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    const int32_t* __restrict__ pos_to_phys_blk = nullptr // optional [T] physical Hot-LRU block slot for Cold-KV!
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0 .. Hq + Hkv - 1
    if (t >= T) return;
    const int tid = threadIdx.x; // 0..255
    const int pos = pos_ids[t];

    const bool is_q = (h < Hq);
    const int h_idx = is_q ? h : (h - Hq);
    const int C_q  = Hq * D;
    const int C_kv = Hkv * D;

    const __nv_bfloat16* src = is_q
        ? (QG_in + static_cast<size_t>(t) * (2 * C_q) + h_idx * D)
        : (KV_in + static_cast<size_t>(t) * (2 * C_kv) + h_idx * D);
    const float* gam = is_q ? q_gamma : k_gamma;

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

    sh_vec[tid] = val * sh_red[0] * gam[tid];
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

    if (is_q) {
        Q_out[(static_cast<size_t>(t) * Hq + h_idx) * D + tid] = __float2bfloat16(out_v);
    } else {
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
            const int blk_in_page = (phys_blk >= 0) ? (phys_blk & 127) : ((pos & 511) >> 2); // 0..127
            const int tok_in_blk  = pos & 3;  // 0..3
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
            // K_i8[tok_in_blk][tid] at bytes [0..1023]
            blk_ptr[tok_in_blk * D + tid] = static_cast<uint8_t>(kq);
            // V_blk[tid][tok_in_blk] at bytes [1024..2047]
            blk_ptr[1024 + tid * 4 + tok_in_blk] = static_cast<uint8_t>(vq);
        }
    }
}

// ============================================================================
// 1b) Wave H Item #7: Vectorized Fused Q/K RMSNorm + Warp-Shuffle IMRoPE(64)
//     + Coalesced BF16 & Packed 4-Token V-Block K8V8 Scatter (`OPTC_QSA_ROPE_VEC=1`)
//     - 128 threads/CTA = 4 warps = 4 consecutive tokens of head `h` (D=256 -> 8 elems/lane)
//     - `uint4` (16B) BF16 loads/stores, `float4` gamma loads, ZERO SMEM for Q heads!
//     - Hoisted `log2f(rope_theta)` + `__exp2f` (eliminates 5.19M per-token `powf()` calls)
//     - Aligned 4-token K/V blocks pack `V_blk[256][4]` via 1 KB SMEM into coalesced `uint2` stores (4x fewer V stores)
//     - Unaligned / tail tokens fall back seamlessly per-warp with 100% bit-exact K8V8 parity!
// ============================================================================
template <int D = 256, int N_ROT = 64>
__global__ void __launch_bounds__(128, 4) qsa_fused_norm_rope_scatter_k8v8_vec_kernel(
    const __nv_bfloat16* __restrict__ QG_in,   // [T, 2*Hq*D] (Q in [0..C_q), Gate in [C_q..2*C_q))
    const __nv_bfloat16* __restrict__ KV_in,   // [T, 2*Hkv*D] (K in [0..C_kv), V in [C_kv..2*C_kv))
    __nv_bfloat16* __restrict__ Q_out,         // [T, Hq, D] BF16 (normed + RoPE'd)
    const float* __restrict__ q_gamma,         // [D]
    const float* __restrict__ k_gamma,         // [D]
    __nv_bfloat16* __restrict__ K_pages_bf16,  // [P, Hkv, 512, D] BF16
    __nv_bfloat16* __restrict__ V_pages_bf16,  // [P, Hkv, 512, D] BF16
    uint8_t* __restrict__ KV_pages_k8v8,       // [P, Hkv, 128, 2048] (nullptr to skip K8V8)
    float* __restrict__ KV_pages_sc,           // [P, Hkv, 128, 8]    (nullptr to skip K8V8)
    const int32_t* __restrict__ page_table,    // [max_pages]
    const int32_t* __restrict__ pos_ids,       // [T]
    int T, int Hq, int Hkv,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    const int32_t* __restrict__ pos_to_phys_blk = nullptr
) {
    static_assert(D == 256 && N_ROT == 64, "qsa_fused_norm_rope_scatter_k8v8_vec_kernel requires D==256, N_ROT==64");

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3 (token offset within 4-token CTA)
    const int lane = tid & 31;    // 0..31 (8 consecutive dims per lane -> 32*8 = 256)
    const int t0   = static_cast<int>(blockIdx.x) * 4;
    const int t    = t0 + warp;
    const int h    = static_cast<int>(blockIdx.y); // 0 .. Hq + Hkv - 1
    const bool is_q  = (h < Hq);
    const int  h_idx = is_q ? h : (h - Hq);
    const int  C_q   = Hq * D;
    const int  C_kv  = Hkv * D;
    const int  d0    = lane * 8;

    // Q-head fast path: ZERO SMEM, ZERO __syncthreads()!
    if (is_q) {
        if (t >= T) return;
        const int pos = __ldg(pos_ids + t);
        const __nv_bfloat16* src = QG_in + static_cast<size_t>(t) * (2 * C_q) + h_idx * D + d0;
        const uint4 raw = *reinterpret_cast<const uint4*>(src);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float4 g0 = *reinterpret_cast<const float4*>(q_gamma + d0);
        const float4 g1 = *reinterpret_cast<const float4*>(q_gamma + d0 + 4);

        float v[8];
        float ss = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(b2[p]);
            v[p * 2 + 0] = f.x;
            v[p * 2 + 1] = f.y;
            ss = fmaf(f.x, f.x, ss);
            ss = fmaf(f.y, f.y, ss);
        }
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
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            ob2[p] = __floats2bfloat162_rn(v[p * 2 + 0], v[p * 2 + 1]);
        }
        *reinterpret_cast<uint4*>(Q_out + (static_cast<size_t>(t) * Hq + h_idx) * D + d0) = out_raw;
        return;
    }

    // K/V-head path: 4 warps = 4 consecutive tokens; packs aligned 4-token V-blocks via 1 KB SMEM
    __shared__ alignas(16) uint8_t sh_v[4][256];
    __shared__ size_t  sh_blk[4];
    __shared__ int32_t sh_tok[4];
    __shared__ int32_t sh_valid[4];
    __shared__ float   sh_ksc[4];
    __shared__ float   sh_vsc[4];

    const bool active = (t < T);
    size_t  my_blk_idx    = 0;
    int32_t my_tok_in_blk = 0;
    float   my_ksc        = 0.0f;
    float   my_vsc        = 0.0f;
    uint8_t my_vq[8]      = {0, 0, 0, 0, 0, 0, 0, 0};

    if (active) {
        const int pos = __ldg(pos_ids + t);
        const __nv_bfloat16* k_src = KV_in + static_cast<size_t>(t) * (2 * C_kv) + h_idx * D + d0;
        const __nv_bfloat16* v_src = k_src + C_kv;

        const uint4 k_raw = *reinterpret_cast<const uint4*>(k_src);
        const uint4 v_raw = *reinterpret_cast<const uint4*>(v_src);
        const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&k_raw);
        const float4 g0 = *reinterpret_cast<const float4*>(k_gamma + d0);
        const float4 g1 = *reinterpret_cast<const float4*>(k_gamma + d0 + 4);

        float kv[8];
        float ss = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(kb2[p]);
            kv[p * 2 + 0] = f.x;
            kv[p * 2 + 1] = f.y;
            ss = fmaf(f.x, f.x, ss);
            ss = fmaf(f.y, f.y, ss);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);

        kv[0] *= inv_rms * g0.x; kv[1] *= inv_rms * g0.y;
        kv[2] *= inv_rms * g0.z; kv[3] *= inv_rms * g0.w;
        kv[4] *= inv_rms * g1.x; kv[5] *= inv_rms * g1.y;
        kv[6] *= inv_rms * g1.z; kv[7] *= inv_rms * g1.w;

        if (lane < 8) {
            const bool  is_lo          = (lane < 4);
            const int   pair_base      = (lane & 3) * 8;
            const float neg_log2_theta = -log2f(rope_theta);
            const float inv_nrot       = 2.0f / static_cast<float>(N_ROT);
            const float pos_f          = static_cast<float>(pos);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float partner = __shfl_xor_sync(0x000000FFu, kv[k], 4);
                const float freq    = exp2f(neg_log2_theta * (static_cast<float>(pair_base + k) * inv_nrot));
                float s, c;
                __sincosf(pos_f * freq, &s, &c);
                const float x0 = is_lo ? kv[k]   : partner;
                const float x1 = is_lo ? partner : kv[k];
                kv[k] = is_lo ? fmaf(x0, c, -x1 * s) : fmaf(x1, c, x0 * s);
            }
        }

        uint4 k_out_raw;
        __nv_bfloat162* kob2 = reinterpret_cast<__nv_bfloat162*>(&k_out_raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            kob2[p] = __floats2bfloat162_rn(kv[p * 2 + 0], kv[p * 2 + 1]);
        }

        if (K_pages_bf16 != nullptr || V_pages_bf16 != nullptr) {
            const int page_id_bf   = __ldg(page_table + (pos >> 9));
            const int slot_bf      = pos & 511;
            const size_t slot_base = (static_cast<size_t>(page_id_bf) * Hkv + h_idx) * 512 + slot_bf;
            const size_t kv_off    = slot_base * D + d0;
            if (K_pages_bf16 != nullptr) *reinterpret_cast<uint4*>(K_pages_bf16 + kv_off) = k_out_raw;
            if (V_pages_bf16 != nullptr) *reinterpret_cast<uint4*>(V_pages_bf16 + kv_off) = v_raw;
        }

        if (KV_pages_k8v8 != nullptr) {
            const __nv_bfloat162* vb2 = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
            float kf[8], vf[8];
            float kamax = 0.0f, vamax = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 fk = __bfloat1622float2(kob2[p]);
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

            const int phys_blk    = (pos_to_phys_blk != nullptr) ? __ldg(pos_to_phys_blk + t) : -1;
            const int k8_page_id  = (phys_blk >= 0) ? (phys_blk >> 7) : __ldg(page_table + (pos >> 9));
            const int blk_in_page = (phys_blk >= 0) ? (phys_blk & 127) : ((pos & 511) >> 2);
            my_tok_in_blk = pos & 3;
            my_blk_idx    = (static_cast<size_t>(k8_page_id) * Hkv + h_idx) * 128 + blk_in_page;
            my_ksc        = ksc;
            my_vsc        = vsc;

            uint32_t k_lo = 0u, k_hi = 0u;
            uint32_t v_lo = 0u, v_hi = 0u;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t kq0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(kf[k] * inv_ksc))))));
                const uint32_t kq1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(kf[k + 4] * inv_ksc))))));
                const uint32_t vq0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf[k] * inv_vsc))))));
                const uint32_t vq1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf[k + 4] * inv_vsc))))));
                k_lo |= (kq0 << (k * 8));
                k_hi |= (kq1 << (k * 8));
                v_lo |= (vq0 << (k * 8));
                v_hi |= (vq1 << (k * 8));
                my_vq[k]     = static_cast<uint8_t>(vq0);
                my_vq[k + 4] = static_cast<uint8_t>(vq1);
            }

            // Coalesced 8B K_i8 store (32 lanes x 8B = 256B = 2 full cache lines!)
            uint8_t* blk_ptr = KV_pages_k8v8 + my_blk_idx * 2048;
            *reinterpret_cast<uint2*>(blk_ptr + my_tok_in_blk * D + d0) = make_uint2(k_lo, k_hi);

            // Stage V_i8 into 1 KB SMEM for coalesced 4-token V-block pack
            *reinterpret_cast<uint2*>(&sh_v[warp][d0]) = make_uint2(v_lo, v_hi);
            if (lane == 0) {
                sh_valid[warp] = 1;
                sh_tok[warp]   = my_tok_in_blk;
                sh_blk[warp]   = my_blk_idx;
                sh_ksc[warp]   = ksc;
                sh_vsc[warp]   = vsc;
            }
        }
    } else if (KV_pages_k8v8 != nullptr && lane == 0) {
        sh_valid[warp] = 0;
    }

    if (KV_pages_k8v8 != nullptr) {
        __syncthreads();
        const bool fast_blk4 = (sh_valid[0] & sh_valid[1] & sh_valid[2] & sh_valid[3]) != 0
                            && (sh_tok[0] == 0) && (sh_tok[1] == 1) && (sh_tok[2] == 2) && (sh_tok[3] == 3)
                            && (sh_blk[0] == sh_blk[1]) && (sh_blk[0] == sh_blk[2]) && (sh_blk[0] == sh_blk[3]);
        if (fast_blk4) {
            // Packed 4-token V-block store: 128 threads x 8B = 1024B coalesced full-cache-line writes!
            const uint32_t s0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sh_v[0][tid * 2]));
            const uint32_t s1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sh_v[1][tid * 2]));
            const uint32_t s2 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sh_v[2][tid * 2]));
            const uint32_t s3 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sh_v[3][tid * 2]));
            const uint32_t u0 = (s0 & 0xFFu) | ((s1 & 0xFFu) << 8) | ((s2 & 0xFFu) << 16) | ((s3 & 0xFFu) << 24);
            const uint32_t u1 = (s0 >> 8) | ((s1 >> 8) << 8) | ((s2 >> 8) << 16) | ((s3 >> 8) << 24);
            uint8_t* blk_ptr0 = KV_pages_k8v8 + sh_blk[0] * 2048;
            *reinterpret_cast<uint2*>(blk_ptr0 + 1024 + tid * 8) = make_uint2(u0, u1);
            if (tid == 0) {
                float* sc_dst = KV_pages_sc + sh_blk[0] * 8;
                *reinterpret_cast<float4*>(sc_dst)     = make_float4(sh_ksc[0], sh_ksc[1], sh_ksc[2], sh_ksc[3]);
                *reinterpret_cast<float4*>(sc_dst + 4) = make_float4(sh_vsc[0], sh_vsc[1], sh_vsc[2], sh_vsc[3]);
            }
        } else if (active) {
            uint8_t* blk_ptr = KV_pages_k8v8 + my_blk_idx * 2048;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                blk_ptr[1024 + (d0 + k) * 4 + my_tok_in_blk] = my_vq[k];
            }
            if (lane == 0) {
                KV_pages_sc[my_blk_idx * 8 + my_tok_in_blk]     = my_ksc;
                KV_pages_sc[my_blk_idx * 8 + 4 + my_tok_in_blk] = my_vsc;
            }
        }
    }
}

template <int D = 256, int N_ROT = 64>
inline void launch_qsa_fused_norm_rope_scatter_k8v8(
    const __nv_bfloat16* QG_in,
    const __nv_bfloat16* KV_in,
    __nv_bfloat16* Q_out,
    const float* q_gamma,
    const float* k_gamma,
    __nv_bfloat16* K_pages_bf16,
    __nv_bfloat16* V_pages_bf16,
    uint8_t* KV_pages_k8v8,
    float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    int T, int Hq, int Hkv,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    cudaStream_t stream = nullptr,
    const int32_t* pos_to_phys_blk = nullptr
) {
    if (T <= 0 || (Hq + Hkv) <= 0) return;
    if constexpr (D == 256 && N_ROT == 64) {
        if (optc_qsa_rope_vec()) {
            dim3 grid((T + 3) / 4, Hq + Hkv);
            qsa_fused_norm_rope_scatter_k8v8_vec_kernel<256, 64><<<grid, 128, 0, stream>>>(
                QG_in, KV_in, Q_out, q_gamma, k_gamma,
                K_pages_bf16, V_pages_bf16, KV_pages_k8v8, KV_pages_sc,
                page_table, pos_ids, T, Hq, Hkv, rope_theta, eps, pos_to_phys_blk);
            return;
        }
    }
    dim3 grid(T, Hq + Hkv);
    qsa_fused_norm_rope_scatter_k8v8_kernel<D, N_ROT><<<grid, 256, 0, stream>>>(
        QG_in, KV_in, Q_out, q_gamma, k_gamma,
        K_pages_bf16, V_pages_bf16, KV_pages_k8v8, KV_pages_sc,
        page_table, pos_ids, T, Hq, Hkv, rope_theta, eps, pos_to_phys_blk);
}

// ============================================================================
// 2) Quantize existing BF16 K_pages/V_pages into contiguous 2 KB K8V8 pages
//    (used on PrefixSnapshot restore so zero extra host RAM is required!)
// ============================================================================
template <int D = 256>
__global__ void qsa_quantize_bf16_pages_to_k8v8_v2_kernel(
    const __nv_bfloat16* __restrict__ K_pages_bf16,
    const __nv_bfloat16* __restrict__ V_pages_bf16,
    uint8_t* __restrict__ KV_pages_k8v8,
    float* __restrict__ KV_pages_sc,
    int n_pages, int Hkv
) {
    const int page_id = blockIdx.x;
    const int hkv     = blockIdx.y;
    const int slot    = blockIdx.z; // 0..511
    const int tid     = threadIdx.x; // 0..255
    if (page_id >= n_pages || hkv >= Hkv || slot >= 512) return;

    const size_t slot_base = (static_cast<size_t>(page_id) * Hkv + hkv) * 512 + slot;
    const size_t kv_off = slot_base * D + tid;
    const float kf = __bfloat162float(K_pages_bf16[kv_off]);
    const float vf = __bfloat162float(V_pages_bf16[kv_off]);

    float kamax = fabsf(kf), vamax = fabsf(vf);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        kamax = fmaxf(kamax, __shfl_down_sync(0xffffffffu, kamax, o));
        vamax = fmaxf(vamax, __shfl_down_sync(0xffffffffu, vamax, o));
    }
    __shared__ float sk[8], sv[8];
    if ((tid & 31) == 0) { sk[tid >> 5] = kamax; sv[tid >> 5] = vamax; }
    __syncthreads();
    const int blk_in_page = slot >> 2;
    const int tok_in_blk  = slot & 3;
    const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
    if (tid < 32) {
        float km = (tid < 8) ? sk[tid] : 0.0f;
        float vm = (tid < 8) ? sv[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            km = fmaxf(km, __shfl_down_sync(0xffffffffu, km, o));
            vm = fmaxf(vm, __shfl_down_sync(0xffffffffu, vm, o));
        }
        if (tid == 0) {
            float ksc = fmaxf(km * (1.0f / 127.0f), 1e-12f);
            float vsc = fmaxf(vm * (1.0f / 127.0f), 1e-12f);
            sk[0] = 1.0f / ksc; sv[0] = 1.0f / vsc;
            KV_pages_sc[blk_idx * 8 + tok_in_blk]     = ksc;
            KV_pages_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
        }
    }
    __syncthreads();
    const int8_t kq = static_cast<int8_t>(max(-127, min(127, __float2int_rn(kf * sk[0]))));
    const int8_t vq = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf * sv[0]))));
    uint8_t* blk_ptr = KV_pages_k8v8 + blk_idx * 2048;
    blk_ptr[tok_in_blk * D + tid]         = static_cast<uint8_t>(kq);
    blk_ptr[1024 + tid * 4 + tok_in_blk]  = static_cast<uint8_t>(vq);
}

// ============================================================================
// 2b) WT-5A1: Inline Blackwell MXF4-1T (`E2M1 + UE4M3 g16`) Quantizer Helpers for QSA Prefill Epilogues
//     - 8 consecutive lanes x 2 elems/lane = 1 exact g16 block (4 g16 blocks per 64-dim warp chunk!)
//     - Exact 0-bit diff vs BF16 output + `quant_bf16_to_mxf4_1t_kernel` when `ROUND_BF16 = true`.
// ============================================================================
__device__ __forceinline__ uint32_t qsa_mxf4_quant_e2m1_nib_sw(float v) {
    const uint32_t sign = signbit(v) ? 8u : 0u;
    const float av = fabsf(v);
    uint32_t mag;
    if (av <= 0.25f)      mag = 0u;
    else if (av < 0.75f)  mag = 1u;
    else if (av <= 1.25f) mag = 2u;
    else if (av < 1.75f)  mag = 3u;
    else if (av <= 2.50f) mag = 4u;
    else if (av < 3.50f)  mag = 5u;
    else if (av <= 5.00f) mag = 6u;
    else                  mag = 7u;
    return sign | mag;
}

__device__ __forceinline__ uint32_t qsa_mxf4_quant_e2m1x2_nodeq(float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    unsigned short packed_u16;
    asm("{ .reg .b8 __qsa_e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __qsa_e2m1_b, %2, %1;\n"
        "  mov.b16 %0, {__qsa_e2m1_b, 0};                   }\n"
        : "=h"(packed_u16)
        : "f"(v0), "f"(v1));
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    return qsa_mxf4_quant_e2m1_nib_sw(v0) | (qsa_mxf4_quant_e2m1_nib_sw(v1) << 4);
#endif
}

__device__ __forceinline__ void qsa_emit_mxf4_g16_lane8(
    float a, float b,
    int lane8,
    size_t gid,
    uint32_t* __restrict__ X_mxf4_q4,
    uint8_t*  __restrict__ X_mxf4_s1
) {
    float ax = fmaxf(fabsf(a), fabsf(b));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 4, 8));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 8));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 8));

    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8(sc_raw);
    const float inv_sc = (ax > 0.0f) ? (1.0f / static_cast<float>(fp8)) : 0.0f;

    const uint32_t b_hi = qsa_mxf4_quant_e2m1x2_nodeq(a * inv_sc, b * inv_sc);
    uint32_t pack_hi = b_hi << ((lane8 & 3) * 8);
    pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, 2, 4);
    pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, 1, 4);
    const uint32_t pack_hi_other = __shfl_xor_sync(0xffffffffu, pack_hi, 4, 8);
    if (lane8 == 0) {
        *reinterpret_cast<uint2*>(X_mxf4_q4 + gid * 2) = make_uint2(pack_hi, pack_hi_other);
        X_mxf4_s1[gid] = (ax > 0.0f) ? fp8.__x : static_cast<uint8_t>(0);
    }
}

// ============================================================================
// 3) S=1 4-CTA/SM Contiguous-2KB Overlapped K8V8 Kernel (`qsa_flash_sparse_k8v8_s1_4cta_kernel`)
//    - 23.6 KB static SMEM -> 4 CTAs/SM (16 warps/SM) on sm_120a!
//    - Single-buffered K (8 KB) + V (8 KB) with full overlap (V[ti] loads during Q@K^T, K[ti+1] loads during P@V)
//    - 16 threads/block coalesced 256B cp.async.cg + ZERO redundant sblk_row/page_table lookups!
//    - XOR-swizzled 0-bank-conflict SMEM + m16n8k32 s8*s8 (Q@K^T) + s8*u8 (P@V with folded per-token V_sc)
// ============================================================================
template <int D = 256, bool FUSE_H64_ROT = true, bool EMIT_MXF4_1T = false, bool ROUND_BF16 = true>
__global__ void __launch_bounds__(128, 4) qsa_flash_sparse_k8v8_s1_4cta_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k8v8,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr, // optional physical Hot-LRU slot table for Cold-KV!
    uint32_t* __restrict__ X_mxf4_q4 = nullptr,           // [T, Hq*D/8] E2M1 packed (used iff EMIT_MXF4_1T)
    uint8_t*  __restrict__ X_mxf4_s1 = nullptr            // [T, Hq*D/16] UE4M3 g16  (used iff EMIT_MXF4_1T)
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

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    // 23.6 KB static SMEM -> 4 CTAs/SM (16 warps/SM) on sm_120a!
    __shared__ alignas(16) uint32_t sh_Q[8][68];        //  2.18 KB
    __shared__ alignas(16) uint32_t sh_K[32][64];       //  8.19 KB (XOR-swizzled)
    __shared__ alignas(16) uint32_t sh_V[8][256];       //  8.19 KB (XOR-swizzled)
    __shared__ alignas(16) int32_t  sh_S[4][32][8];     //  4.10 KB
    __shared__ alignas(16) uint32_t sh_PW[8][8];        //  0.26 KB
    __shared__ uint32_t             sh_blk_flat[2][8];  //  0.06 KB (phys*Hkv+hkv)*128 + slot, 0xFFFFFFFF if invalid
    __shared__ float                sh_qsc[8];
    __shared__ float                sh_ksc[2][32];
    __shared__ float                sh_vsc[2][32];
    __shared__ int32_t              sh_kpos[2][32];
    __shared__ float                sh_m[8];
    __shared__ float                sh_l[8];
    __shared__ float                sh_alpha[8];
    __shared__ float                sh_pwsc[8];

    {
        const int qh = tid >> 4;
        const int ql = tid & 15;
        float qv[16];
        float amax = 0.0f;
        if (qh < hq_cnt) {
            const __nv_bfloat16* qp = Q + (static_cast<size_t>(t) * Hq + (hq_base + qh)) * D + ql * 16;
            const uint4 r0 = *reinterpret_cast<const uint4*>(qp);
            const uint4 r1 = *reinterpret_cast<const uint4*>(qp + 8);
            const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f0 = __bfloat1622float2(b0[p]);
                float2 f1 = __bfloat1622float2(b1[p]);
                qv[p * 2 + 0]     = f0.x; qv[p * 2 + 1]     = f0.y;
                qv[8 + p * 2 + 0] = f1.x; qv[8 + p * 2 + 1] = f1.y;
                amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) qv[i] = 0.0f;
        }
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
        const float qsc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
        const float inv_qsc = 1.0f / qsc;
        if (ql == 0) {
            sh_qsc[qh] = qsc * scale;
            sh_m[qh]   = -1e30f;
            sh_l[qh]   = 0.0f;
        }
        #pragma unroll
        for (int w4 = 0; w4 < 4; ++w4) {
            int q0 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 0] * inv_qsc)));
            int q1 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 1] * inv_qsc)));
            int q2 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 2] * inv_qsc)));
            int q3 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 3] * inv_qsc)));
            sh_Q[qh][ql * 4 + w4] = (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8)
                                  | ((uint32_t)(q2 & 0xFF) << 16) | ((uint32_t)(q3 & 0xFF) << 24);
        }
    }
    __syncthreads();

    const int causal_len = pos_ids[t] + 1;
    const bool use_sparse = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks = use_sparse ? n_sparse_blocks : ((causal_len + 3) >> 2);
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;
    const int n_tiles = (total_blks + 7) >> 3;

    float o_acc[4][4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;

    const int d_warp = warp * 64;
    const int k_warp = warp * 16;
    const int sm_h   = tid >> 4;
    const int sm_b   = (tid >> 2) & 3;
    const int sm_tb  = tid & 3;
    const int sm_j0  = sm_b * 4 + sm_tb;
    const int sm_j1  = (sm_b + 4) * 4 + sm_tb;
    const int ld_b   = tid >> 4; // 0..7
    const int ld_l16 = tid & 15; // 0..15

    auto issue_k_and_meta = [&](int slot, int tile_idx) {
        const int b_idx = tile_idx * 8 + ld_b;
        int blk_id = -1;
        if (b_idx < total_blks) {
            int cand = use_sparse ? __ldg(sblk_row + b_idx) : b_idx;
            if ((cand << 2) < causal_len) blk_id = cand;
        }
        const bool valid_blk = (blk_id >= 0);
        const int safe_blk = valid_blk ? blk_id : 0;
        const int phys_blk = (blk_phys_slots != nullptr && valid_blk)
            ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t) * n_sparse_blocks + b_idx) : static_cast<size_t>(b_idx)))
            : safe_blk;
        const int phys = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (safe_blk >> 7));
        const uint32_t blk_flat = static_cast<uint32_t>((phys * Hkv + hkv) * 128 + (phys_blk & 127));
        const uint32_t* src_blk = KV_pages_k8v8 + static_cast<size_t>(blk_flat) * 512;
        const int src_b = valid_blk ? 16 : 0;

        if (ld_l16 == 0) sh_blk_flat[slot][ld_b] = valid_blk ? blk_flat : 0xFFFFFFFFu;
        if (ld_l16 < 4) {
            const int kp = valid_blk ? ((blk_id << 2) + ld_l16) : -1;
            sh_kpos[slot][ld_b * 4 + ld_l16] = (kp < causal_len) ? kp : -1;
            sh_ksc[slot][ld_b * 4 + ld_l16]  = valid_blk ? __ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + ld_l16) : 0.0f;
        } else if (ld_l16 < 8) {
            const int tj = ld_l16 - 4;
            sh_vsc[slot][ld_b * 4 + tj] = valid_blk ? __ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + 4 + tj) : 0.0f;
        }
        #pragma unroll
        for (int tok = 0; tok < 4; ++tok) {
            const int r = ld_b * 4 + tok;
            const int c4_sw = ld_l16 ^ (r & 7);
            const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[r][c4_sw * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(sk), "l"(src_blk + tok * 64 + ld_l16 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_v_from_meta = [&](int slot) {
        const uint32_t bf = sh_blk_flat[slot][ld_b];
        const bool valid_blk = (bf != 0xFFFFFFFFu);
        const uint32_t* src_blk = KV_pages_k8v8 + static_cast<size_t>(valid_blk ? bf : 0u) * 512 + 256;
        const int src_b = valid_blk ? 16 : 0;
        const int v_sw = (ld_b & 3) << 1;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int d4 = p * 16 + ld_l16;
            const int d4_sw = d4 ^ v_sw;
            const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_V[ld_b][d4_sw * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(sv), "l"(src_blk + d4 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (n_tiles > 0) issue_k_and_meta(0, 0);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        issue_v_from_meta(cur);

        int s0[4] = {0, 0, 0, 0};
        int s1[4] = {0, 0, 0, 0};
        const int g_sw = g & 7;
        #pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            const uint32_t b0 = sh_Q[g][k_warp + ks + tl];
            const uint32_t b1 = sh_Q[g][k_warp + ks + 4 + tl];
            const int c4_0 = ((k_warp + ks) >> 2) ^ g_sw;
            const int c4_1 = ((k_warp + ks + 4) >> 2) ^ g_sw;
            {
                const uint32_t a0 = sh_K[g][c4_0 * 4 + tl];
                const uint32_t a1 = sh_K[g + 8][c4_0 * 4 + tl];
                const uint32_t a2 = sh_K[g][c4_1 * 4 + tl];
                const uint32_t a3 = sh_K[g + 8][c4_1 * 4 + tl];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(s0[0]), "+r"(s0[1]), "+r"(s0[2]), "+r"(s0[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            {
                const uint32_t a0 = sh_K[16 + g][c4_0 * 4 + tl];
                const uint32_t a1 = sh_K[24 + g][c4_0 * 4 + tl];
                const uint32_t a2 = sh_K[16 + g][c4_1 * 4 + tl];
                const uint32_t a3 = sh_K[24 + g][c4_1 * 4 + tl];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(s1[0]), "+r"(s1[1]), "+r"(s1[2]), "+r"(s1[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        sh_S[warp][g][tl * 2 + 0]      = s0[0];
        sh_S[warp][g][tl * 2 + 1]      = s0[1];
        sh_S[warp][g + 8][tl * 2 + 0]  = s0[2];
        sh_S[warp][g + 8][tl * 2 + 1]  = s0[3];
        sh_S[warp][16 + g][tl * 2 + 0] = s1[0];
        sh_S[warp][16 + g][tl * 2 + 1] = s1[1];
        sh_S[warp][24 + g][tl * 2 + 0] = s1[2];
        sh_S[warp][24 + g][tl * 2 + 1] = s1[3];
        __syncthreads();

        {
            const float qsc = sh_qsc[sm_h];
            const int d0 = sh_S[0][sm_j0][sm_h] + sh_S[1][sm_j0][sm_h] + sh_S[2][sm_j0][sm_h] + sh_S[3][sm_j0][sm_h];
            const int d1 = sh_S[0][sm_j1][sm_h] + sh_S[1][sm_j1][sm_h] + sh_S[2][sm_j1][sm_h] + sh_S[3][sm_j1][sm_h];
            const float v0 = (sh_kpos[cur][sm_j0] >= 0) ? (static_cast<float>(d0) * qsc * sh_ksc[cur][sm_j0]) : -1e30f;
            const float v1 = (sh_kpos[cur][sm_j1] >= 0) ? (static_cast<float>(d1) * qsc * sh_ksc[cur][sm_j1]) : -1e30f;

            float tmax = fmaxf(v0, v1);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
            const float row_m = sh_m[sm_h];
            const float new_m = fmaxf(row_m, tmax);
            const float p0 = (v0 > -1e20f) ? __expf(v0 - new_m) : 0.0f;
            const float p1 = (v1 > -1e20f) ? __expf(v1 - new_m) : 0.0f;

            float psum = p0 + p1;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o, 16);

            const float pw0 = p0 * sh_vsc[cur][sm_j0];
            const float pw1 = p1 * sh_vsc[cur][sm_j1];
            float pwmax = fmaxf(pw0, pw1);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) pwmax = fmaxf(pwmax, __shfl_xor_sync(0xffffffffu, pwmax, o, 16));

            const float pw_sc = fmaxf(pwmax * (1.0f / 255.0f), 1e-20f);
            const float inv_pw = 1.0f / pw_sc;
            const uint32_t b0 = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw0 * inv_pw))));
            const uint32_t b1 = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw1 * inv_pw))));

            const uint32_t p0_1 = __shfl_down_sync(0xffffffffu, b0, 1, 4);
            const uint32_t p0_2 = __shfl_down_sync(0xffffffffu, b0, 2, 4);
            const uint32_t p0_3 = __shfl_down_sync(0xffffffffu, b0, 3, 4);
            const uint32_t p1_1 = __shfl_down_sync(0xffffffffu, b1, 1, 4);
            const uint32_t p1_2 = __shfl_down_sync(0xffffffffu, b1, 2, 4);
            const uint32_t p1_3 = __shfl_down_sync(0xffffffffu, b1, 3, 4);
            if (sm_tb == 0) {
                sh_PW[sm_h][sm_b]     = b0 | (p0_1 << 8) | (p0_2 << 16) | (p0_3 << 24);
                sh_PW[sm_h][sm_b + 4] = b1 | (p1_1 << 8) | (p1_2 << 16) | (p1_3 << 24);
            }
            if ((tid & 15) == 0) {
                const float alpha = (row_m > -1e20f) ? __expf(row_m - new_m) : 0.0f;
                sh_m[sm_h]     = new_m;
                sh_l[sm_h]     = sh_l[sm_h] * alpha + psum;
                sh_alpha[sm_h] = alpha;
                sh_pwsc[sm_h]  = pw_sc;
            }
        }

        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (ti + 1 < n_tiles) issue_k_and_meta(nxt, ti + 1);

        const float a_even = sh_alpha[tl * 2 + 0];
        const float a_odd  = sh_alpha[tl * 2 + 1];
        const float s_even = sh_pwsc[tl * 2 + 0];
        const float s_odd  = sh_pwsc[tl * 2 + 1];
        const uint32_t pb0 = sh_PW[g][tl];
        const uint32_t pb1 = sh_PW[g][tl + 4];
        const int v_sw = tl << 1;
        const int g_lo4 = g & 3;
        const int g_hi4 = g >> 2;

        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d0_4  = (d_warp + dt * 16) >> 2;
            const int d4_lo = ((d0_4 + g_hi4) ^ v_sw) * 4 + g_lo4;
            const int d4_hi = ((d0_4 + 2 + g_hi4) ^ v_sw) * 4 + g_lo4;
            const uint32_t va0 = sh_V[tl][d4_lo];
            const uint32_t va1 = sh_V[tl][d4_hi];
            const uint32_t va2 = sh_V[tl + 4][d4_lo];
            const uint32_t va3 = sh_V[tl + 4][d4_hi];
            int dv[4] = {0, 0, 0, 0};
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+r"(dv[0]), "+r"(dv[1]), "+r"(dv[2]), "+r"(dv[3])
                : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb0), "r"(pb1));
            o_acc[dt][0] = fmaf(o_acc[dt][0], a_even, static_cast<float>(dv[0]) * s_even);
            o_acc[dt][1] = fmaf(o_acc[dt][1], a_odd,  static_cast<float>(dv[1]) * s_odd);
            o_acc[dt][2] = fmaf(o_acc[dt][2], a_even, static_cast<float>(dv[2]) * s_even);
            o_acc[dt][3] = fmaf(o_acc[dt][3], a_odd,  static_cast<float>(dv[3]) * s_odd);
        }
    }

    __syncthreads();
    float* sh_out_w = reinterpret_cast<float*>(&sh_V[0][0]) + warp * 512;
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
        const size_t g_off = static_cast<size_t>(t) * gate_row_stride + hq * D + d_warp;
        if constexpr (EMIT_MXF4_1T) {
            const int i0 = lane * 2;
            float a = sh_out_w[h * 64 + i0];
            float b = sh_out_w[h * 64 + i0 + 1];
            if (gate != nullptr) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off + i0);
                const float2 gf = __bfloat1622float2(gv);
                a *= 1.0f / (1.0f + __expf(-gf.x));
                b *= 1.0f / (1.0f + __expf(-gf.y));
            }
            if constexpr (ROUND_BF16) {
                const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
                if (Y != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y + y_off + i0) = y2;
                const float2 yf = __bfloat1622float2(y2);
                a = yf.x; b = yf.y;
            } else if (Y != nullptr) {
                *reinterpret_cast<__nv_bfloat162*>(Y + y_off + i0) = __floats2bfloat162_rn(a, b);
            }
            const size_t gid = (static_cast<size_t>(t) * Hq + hq) * (D >> 4)
                             + static_cast<size_t>(d_warp >> 4) + static_cast<size_t>(lane >> 3);
            qsa_emit_mxf4_g16_lane8(a, b, lane & 7, gid, X_mxf4_q4, X_mxf4_s1);
        } else if constexpr (!FUSE_H64_ROT) {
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
// Internal BF16 Tensor-Core MMA & K8V8 Dequant Helpers for Rank 1A & Rank 1B
// ============================================================================
namespace qsa_detail {

// Every signed int8 in [-128, 127] is 100% exact in BF16 (8-bit significand).
// Unpacks 4 packed s8 bytes into 4 BF16 values packed in uint2 (lo: [b0,b1], hi: [b2,b3]).
__device__ __forceinline__ uint2 unpack_s8x4_to_bf16x4(uint32_t u) {
    const int32_t s0 = static_cast<int8_t>(u & 0xFFu);
    const int32_t s1 = static_cast<int8_t>((u >> 8) & 0xFFu);
    const int32_t s2 = static_cast<int8_t>((u >> 16) & 0xFFu);
    const int32_t s3 = static_cast<int8_t>((u >> 24) & 0xFFu);
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(static_cast<float>(s0), static_cast<float>(s1));
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(static_cast<float>(s2), static_cast<float>(s3));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b01);
    out.y = *reinterpret_cast<const uint32_t*>(&b23);
    return out;
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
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

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int D, bool FUSE_H64_ROT, bool EMIT_MXF4_1T = false, bool ROUND_BF16 = true>
__device__ __forceinline__ void qsa_epilogue_row_chunk64(
    const float* sh_row,
    const __nv_bfloat16* gate,
    int gate_row_stride,
    __nv_bfloat16* Y,
    int t_idx, int Hq, int hq, int lane,
    uint32_t* X_mxf4_q4 = nullptr,
    uint8_t*  X_mxf4_s1 = nullptr
) {
    const size_t y_base = (static_cast<size_t>(t_idx) * Hq + hq) * D;
    const size_t g_base = static_cast<size_t>(t_idx) * gate_row_stride + hq * D;
    const size_t g16_head_base = (static_cast<size_t>(t_idx) * Hq + hq) * (D >> 4);
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        const int d_off = ch * 64;
        if constexpr (EMIT_MXF4_1T) {
            const int i0 = lane * 2;
            float a = sh_row[d_off + i0];
            float b = sh_row[d_off + i0 + 1];
            if (gate != nullptr) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_base + d_off + i0);
                const float2 gf = __bfloat1622float2(gv);
                a *= 1.0f / (1.0f + __expf(-gf.x));
                b *= 1.0f / (1.0f + __expf(-gf.y));
            }
            if constexpr (ROUND_BF16) {
                const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
                if (Y != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y + y_base + d_off + i0) = y2;
                const float2 yf = __bfloat1622float2(y2);
                a = yf.x; b = yf.y;
            } else if (Y != nullptr) {
                *reinterpret_cast<__nv_bfloat162*>(Y + y_base + d_off + i0) = __floats2bfloat162_rn(a, b);
            }
            const size_t gid = g16_head_base + static_cast<size_t>(ch) * 4 + static_cast<size_t>(lane >> 3);
            qsa_emit_mxf4_g16_lane8(a, b, lane & 7, gid, X_mxf4_q4, X_mxf4_s1);
        } else if constexpr (!FUSE_H64_ROT) {
            float v0 = sh_row[d_off + lane];
            float v1 = sh_row[d_off + lane + 32];
            if (gate != nullptr) {
                v0 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_base + d_off + lane])));
                v1 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_base + d_off + lane + 32])));
            }
            Y[y_base + d_off + lane]      = __float2bfloat16(v0);
            Y[y_base + d_off + lane + 32] = __float2bfloat16(v1);
        } else {
            const int i0 = lane * 2;
            float a = sh_row[d_off + i0];
            float b = sh_row[d_off + i0 + 1];
            if (gate != nullptr) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_base + d_off + i0);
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
            __half* Yh = reinterpret_cast<__half*>(Y) + y_base + d_off + i0;
            *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(a * 0.125f, b * 0.125f);
        }
    }
}

} // namespace qsa_detail

// ============================================================================
// 4) Rank 1A: Multi-Query BM Dense-Causal K8V8 FlashAttention (`qsa_flash_dense_k8v8_bm_kernel`)
//    - Each CTA handles BM_Q consecutive queries x HQ_TILE GQA heads (64 or 128 query rows/CTA)
//    - Loads each 4-token K8V8 block ONCE into XOR-swizzled SMEM (exact s8->BF16 dequant),
//      multiplying against all BM_ROWS queries via `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
//    - Register-resident softmax & P*V_sc fragment packing (ZERO sh_P SMEM, ZERO softmax barriers)
//    - Reversed causal CTA schedule (longest causal rows launch first) + exact sigmoid(gate) + WHT-64 epilogue
// ============================================================================
template <int D = 256, int BM_Q = 16, int HQ_TILE = 8, bool FUSE_H64_ROT = true, bool EMIT_MXF4_1T = false, bool ROUND_BF16 = true>
__global__ void __launch_bounds__((BM_Q * HQ_TILE / 16) * 32, (BM_Q * HQ_TILE <= 64) ? 2 : 1)
qsa_flash_dense_k8v8_bm_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k8v8,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr,
    uint32_t* __restrict__ X_mxf4_q4 = nullptr,
    uint8_t*  __restrict__ X_mxf4_s1 = nullptr
) {
    static_assert(D == 256, "qsa_flash_dense_k8v8_bm_kernel requires D == 256");
    constexpr int BM_ROWS   = BM_Q * HQ_TILE;
    constexpr int N_WARPS   = BM_ROWS / 16;
    constexpr int N_THREADS = N_WARPS * 32;
    static_assert((BM_ROWS % 16) == 0, "BM_Q * HQ_TILE must be a multiple of 16");

    // Reverse q_tile scheduling: longest causal rows launch first to eliminate tail wave imbalance
    const int q_tile = (static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x);
    const int t0     = q_tile * BM_Q;
    const int hkv    = blockIdx.y;
    const int hq_grp = blockIdx.z;
    if (t0 >= T || hkv >= Hkv) return;

    const int gqa     = Hq / Hkv;
    const int hq_sub0 = hq_grp * HQ_TILE;
    const int hq_cnt  = min(HQ_TILE, gqa - hq_sub0);
    if (hq_cnt <= 0) return;
    const int hq_base = hkv * gqa + hq_sub0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int tl   = lane & 3;  // 0..3

    extern __shared__ uint4 sh_dyn[];
    uint4* sh_Q  = sh_dyn;                  // [BM_ROWS][32] uint4 (32 KB for 64 rows, 64 KB for 128 rows)
    uint4* sh_KV = sh_Q + BM_ROWS * 32;     // [512] uint4 (8 KB): sh_K[32][16] or sh_V[128][4]

    __shared__ uint32_t sh_blk_flat[8];
    __shared__ float    sh_ksc[32];
    __shared__ float    sh_vsc[32];
    __shared__ int32_t  sh_kpos[32];
    __shared__ int32_t  sh_qpos[BM_Q];

    // Load Q tile into XOR-swizzled SMEM (zero bank conflicts for ldmatrix.x4)
    for (int idx = tid; idx < BM_ROWS * 32; idx += N_THREADS) {
        const int r  = idx >> 5;
        const int c8 = idx & 31;
        const int ql = r / HQ_TILE;
        const int hl = r - ql * HQ_TILE;
        const int t_idx = t0 + ql;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (t_idx < T && hl < hq_cnt) {
            val = *reinterpret_cast<const uint4*>(
                Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + hl)) * D + c8 * 8);
        }
        sh_Q[r * 32 + (c8 ^ (r & 7))] = val;
    }
    if (tid < BM_Q) {
        sh_qpos[tid] = (t0 + tid < T) ? pos_ids[t0 + tid] : -1;
    }
    __syncthreads();

    int max_qpos = -1;
    #pragma unroll
    for (int q = 0; q < BM_Q; ++q) {
        max_qpos = max(max_qpos, sh_qpos[q]);
    }
    const int max_causal_len = max_qpos + 1;
    const int total_blks     = (max_causal_len > 0) ? ((max_causal_len + 3) >> 2) : 0;
    const int n_tiles        = (total_blks + 7) >> 3; // 8 K8V8 blocks = 32 KV tokens per tile

    const int row_lo  = warp * 16 + g;
    const int row_hi  = row_lo + 8;
    const int qpos_lo = sh_qpos[row_lo / HQ_TILE];
    const int qpos_hi = sh_qpos[row_hi / HQ_TILE];

    float row_m0 = -1e30f, row_m1 = -1e30f;
    float row_l0 = 0.0f,   row_l1 = 0.0f;
    float o_acc[32][4];
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const int a_row     = warp * 16 + (lane & 15);
    const int a_c8_off  = (lane >> 4);       // 0 or 1
    const int b_row_off = (lane & 7);        // 0..7
    const int b_c8_off  = (lane >> 3) & 1;   // 0 or 1

    for (int ti = 0; ti < n_tiles; ++ti) {
        // 1) Resolve 8 blocks (32 KV tokens) metadata + scales
        if (tid < 32) {
            const int b_local    = tid >> 2;
            const int tok_in_blk = tid & 3;
            const int blk_id     = ti * 8 + b_local;
            const bool valid_blk = (blk_id < total_blks);
            const int safe_blk   = valid_blk ? blk_id : 0;
            const int phys_blk   = (blk_phys_slots != nullptr && valid_blk)
                ? __ldg(blk_phys_slots + static_cast<size_t>(blk_id))
                : safe_blk;
            const int phys = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (safe_blk >> 7));
            const uint32_t blk_flat = static_cast<uint32_t>((phys * Hkv + hkv) * 128 + (phys_blk & 127));
            if (tok_in_blk == 0) sh_blk_flat[b_local] = valid_blk ? blk_flat : 0xFFFFFFFFu;
            const int kp = valid_blk ? ((blk_id << 2) + tok_in_blk) : -1;
            sh_kpos[tid] = (kp < max_causal_len) ? kp : -1;
            sh_ksc[tid]  = valid_blk ? (__ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + tok_in_blk) * scale) : 0.0f;
            sh_vsc[tid]  = valid_blk ? __ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + 4 + tok_in_blk) : 0.0f;
        }
        __syncthreads();

        // 2) Q @ K^T across 2 D-halves (128 dims each) using 8 KB sh_KV buffer
        float s_acc[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
        }

        #pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            // Coalesced load of 32 tokens x 128 s8 dims (256 uint4) + exact s8->BF16 dequant into sh_K[32][16]
            for (int idx = tid; idx < 256; idx += N_THREADS) {
                const int r       = idx >> 3; // 0..31 token
                const int c16     = idx & 7;  // 0..7 chunk of 16 dims
                const int b_local = r >> 2;
                const int tok     = r & 3;
                const uint32_t bf = sh_blk_flat[b_local];
                uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                if (bf != 0xFFFFFFFFu) {
                    const uint32_t* src = KV_pages_k8v8 + static_cast<size_t>(bf) * 512 + tok * 64 + dh * 32 + c16 * 4;
                    raw = *reinterpret_cast<const uint4*>(src);
                }
                const uint2 p0 = qsa_detail::unpack_s8x4_to_bf16x4(raw.x);
                const uint2 p1 = qsa_detail::unpack_s8x4_to_bf16x4(raw.y);
                const uint2 p2 = qsa_detail::unpack_s8x4_to_bf16x4(raw.z);
                const uint2 p3 = qsa_detail::unpack_s8x4_to_bf16x4(raw.w);
                sh_KV[r * 16 + ((c16 * 2)     ^ (r & 7))] = make_uint4(p0.x, p0.y, p1.x, p1.y);
                sh_KV[r * 16 + ((c16 * 2 + 1) ^ (r & 7))] = make_uint4(p2.x, p2.y, p3.x, p3.y);
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 16; ks += 2) {
                uint32_t a[4];
                qsa_detail::ldmatrix_x4(a, &sh_Q[a_row * 32 + ((dh * 16 + ks + a_c8_off) ^ (a_row & 7))]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int b_row = ni * 8 + b_row_off;
                    uint32_t b[2];
                    qsa_detail::ldmatrix_x2(b, &sh_KV[b_row * 16 + ((ks + b_c8_off) ^ (b_row & 7))]);
                    qsa_detail::mma_bf16_m16n8k16(s_acc[ni], a, b);
                }
            }
            __syncthreads();
        }

        // 3) Causal mask + K_sc scaling + register-resident online softmax + P*V_sc BF16 fragment packing
        float tmax0 = -1e30f, tmax1 = -1e30f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int j0 = ni * 8 + tl * 2 + 0;
            const int j1 = j0 + 1;
            const int kp0 = sh_kpos[j0], kp1 = sh_kpos[j1];
            const float ksc0 = sh_ksc[j0], ksc1 = sh_ksc[j1];
            s_acc[ni][0] = (kp0 >= 0 && kp0 <= qpos_lo) ? (s_acc[ni][0] * ksc0) : -1e30f;
            s_acc[ni][1] = (kp1 >= 0 && kp1 <= qpos_lo) ? (s_acc[ni][1] * ksc1) : -1e30f;
            s_acc[ni][2] = (kp0 >= 0 && kp0 <= qpos_hi) ? (s_acc[ni][2] * ksc0) : -1e30f;
            s_acc[ni][3] = (kp1 >= 0 && kp1 <= qpos_hi) ? (s_acc[ni][3] * ksc1) : -1e30f;
            tmax0 = fmaxf(tmax0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            tmax1 = fmaxf(tmax1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1, 4));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2, 4));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1, 4));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2, 4));

        const float new_m0 = fmaxf(row_m0, tmax0);
        const float new_m1 = fmaxf(row_m1, tmax1);
        const float alpha0 = (row_m0 > -1e20f) ? __expf(row_m0 - new_m0) : 0.0f;
        const float alpha1 = (row_m1 > -1e20f) ? __expf(row_m1 - new_m1) : 0.0f;

        float psum0 = 0.0f, psum1 = 0.0f;
        float p_val[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            p_val[ni][0] = (s_acc[ni][0] > -1e20f) ? __expf(s_acc[ni][0] - new_m0) : 0.0f;
            p_val[ni][1] = (s_acc[ni][1] > -1e20f) ? __expf(s_acc[ni][1] - new_m0) : 0.0f;
            p_val[ni][2] = (s_acc[ni][2] > -1e20f) ? __expf(s_acc[ni][2] - new_m1) : 0.0f;
            p_val[ni][3] = (s_acc[ni][3] > -1e20f) ? __expf(s_acc[ni][3] - new_m1) : 0.0f;
            psum0 += p_val[ni][0] + p_val[ni][1];
            psum1 += p_val[ni][2] + p_val[ni][3];
        }
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1, 4);
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2, 4);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1, 4);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2, 4);

        row_m0 = new_m0;
        row_m1 = new_m1;
        row_l0 = row_l0 * alpha0 + psum0;
        row_l1 = row_l1 * alpha1 + psum1;

        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }

        uint32_t a_p[2][4];
        #pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
            const int n0 = kc * 2;
            const int n1 = n0 + 1;
            const float v00 = sh_vsc[n0 * 8 + tl * 2 + 0];
            const float v01 = sh_vsc[n0 * 8 + tl * 2 + 1];
            const float v10 = sh_vsc[n1 * 8 + tl * 2 + 0];
            const float v11 = sh_vsc[n1 * 8 + tl * 2 + 1];
            a_p[kc][0] = qsa_detail::pack_bf16x2_u32(p_val[n0][0] * v00, p_val[n0][1] * v01);
            a_p[kc][1] = qsa_detail::pack_bf16x2_u32(p_val[n0][2] * v00, p_val[n0][3] * v01);
            a_p[kc][2] = qsa_detail::pack_bf16x2_u32(p_val[n1][0] * v10, p_val[n1][1] * v11);
            a_p[kc][3] = qsa_detail::pack_bf16x2_u32(p_val[n1][2] * v10, p_val[n1][3] * v11);
        }

        // 4) P @ V across 2 D-halves (128 dims each) using sh_V[128][4] in sh_KV (zero transpose!)
        #pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            for (int idx = tid; idx < 256; idx += N_THREADS) {
                const int b_local = idx >> 5; // 0..7
                const int d4      = idx & 31; // 0..31 -> 4 consecutive dims
                const uint32_t bf = sh_blk_flat[b_local];
                uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                if (bf != 0xFFFFFFFFu) {
                    const uint32_t* src = KV_pages_k8v8 + static_cast<size_t>(bf) * 512 + 256 + dh * 128 + d4 * 4;
                    raw = *reinterpret_cast<const uint4*>(src);
                }
                const int c8   = b_local >> 1; // 0..3
                const int half = b_local & 1;  // 0 or 1
                const int d0   = d4 * 4;
                const uint2 v0 = qsa_detail::unpack_s8x4_to_bf16x4(raw.x);
                const uint2 v1 = qsa_detail::unpack_s8x4_to_bf16x4(raw.y);
                const uint2 v2 = qsa_detail::unpack_s8x4_to_bf16x4(raw.z);
                const uint2 v3 = qsa_detail::unpack_s8x4_to_bf16x4(raw.w);
                reinterpret_cast<uint2*>(&sh_KV[(d0 + 0) * 4 + (c8 ^ (((d0 + 0) >> 1) & 3))])[half] = v0;
                reinterpret_cast<uint2*>(&sh_KV[(d0 + 1) * 4 + (c8 ^ (((d0 + 1) >> 1) & 3))])[half] = v1;
                reinterpret_cast<uint2*>(&sh_KV[(d0 + 2) * 4 + (c8 ^ (((d0 + 2) >> 1) & 3))])[half] = v2;
                reinterpret_cast<uint2*>(&sh_KV[(d0 + 3) * 4 + (c8 ^ (((d0 + 3) >> 1) & 3))])[half] = v3;
            }
            __syncthreads();

            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                const int d_row = ni * 8 + b_row_off;
                const int sw    = (d_row >> 1) & 3;
                #pragma unroll
                for (int kc = 0; kc < 2; ++kc) {
                    uint32_t b[2];
                    qsa_detail::ldmatrix_x2(b, &sh_KV[d_row * 4 + ((kc * 2 + b_c8_off) ^ sw)]);
                    qsa_detail::mma_bf16_m16n8k16(o_acc[dh * 16 + ni], a_p[kc], b);
                }
            }
            __syncthreads();
        }
    }

    // 5) Epilogue: reuse sh_Q (BM_ROWS * 512 B == N_WARPS * 8 * 256 * 4 B) for normalize + gate + WHT-64
    __syncthreads();
    float* sh_out_w = reinterpret_cast<float*>(sh_Q) + warp * (8 * D);
    const float inv_l0 = 1.0f / fmaxf(row_l0, 1e-12f);
    const float inv_l1 = 1.0f / fmaxf(row_l1, 1e-12f);

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const float inv_l = (half == 0) ? inv_l0 : inv_l1;
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            sh_out_w[g * D + dt * 8 + tl * 2 + 0] = o_acc[dt][half * 2 + 0] * inv_l;
            sh_out_w[g * D + dt * 8 + tl * 2 + 1] = o_acc[dt][half * 2 + 1] * inv_l;
        }
        __syncwarp();
        for (int r = 0; r < 8; ++r) {
            const int row = warp * 16 + half * 8 + r;
            const int ql  = row / HQ_TILE;
            const int hl  = row - ql * HQ_TILE;
            const int t_idx = t0 + ql;
            if (t_idx < T && hl < hq_cnt) {
                qsa_detail::qsa_epilogue_row_chunk64<D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16>(
                    sh_out_w + r * D, gate, gate_row_stride, Y, t_idx, Hq, hq_base + hl, lane, X_mxf4_q4, X_mxf4_s1);
            }
        }
        __syncwarp();
    }
}

using QsaA5DenseBkv64Fn = bool (*)(
    const __nv_bfloat16*, const uint32_t*, const float*,
    const int32_t*, const int32_t*,
    const __nv_bfloat16*, int, __nv_bfloat16*,
    int, int, int, float, cudaStream_t,
    const int32_t*, uint32_t*, uint8_t*,
    bool, bool, uint64_t);

inline std::atomic<QsaA5DenseBkv64Fn>& qsa_a5_dense_bkv64_hook() noexcept {
    static std::atomic<QsaA5DenseBkv64Fn> fn{nullptr};
    return fn;
}

inline bool optc_qsa_dense_a5_tma() noexcept {
    static const bool enabled = optc_qsa_env_flag("OPTC_QSA_DENSE_A5_TMA", false);
    return enabled;
}

template <int D = 256, bool FUSE_H64_ROT = true, bool EMIT_MXF4_1T = false, bool ROUND_BF16 = true>
inline void launch_qsa_flash_dense_k8v8_prefill(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k8v8,
    const float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const __nv_bfloat16* gate,
    int gate_row_stride,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv, float scale,
    cudaStream_t stream = nullptr,
    const int32_t* blk_phys_slots = nullptr,
    uint32_t* X_mxf4_q4 = nullptr,
    uint8_t*  X_mxf4_s1 = nullptr,
    uint64_t  kv_total_blocks = 0ULL
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    const int gqa = Hq / Hkv;
    if constexpr (D == 256 && ROUND_BF16) {
        if (gqa >= 8 && T >= 32 && optc_qsa_dense_a5_tma()) {
            if (auto fn = qsa_a5_dense_bkv64_hook().load(std::memory_order_acquire)) {
                if (fn(Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids, gate, gate_row_stride, Y,
                       T, Hq, Hkv, scale, stream, blk_phys_slots, X_mxf4_q4, X_mxf4_s1,
                       FUSE_H64_ROT, EMIT_MXF4_1T, kv_total_blocks)) {
                    return;
                }
            }
        }
    }
    if (gqa >= 8 && T >= 1536) {
        // BM_Q = 16, HQ_TILE = 8 (128 rows/CTA, 16x K8V8 BW reduction, >=256 CTAs at T>=2048)
        constexpr int kBMQ = 16;
        constexpr int kHQT = 8;
        constexpr size_t kSmemBytes = static_cast<size_t>(kBMQ * kHQT * 32 + 512) * sizeof(uint4); // 73,728 B
        static bool s_attr_set = false;
        if (!s_attr_set) {
            cudaFuncSetAttribute(
                qsa_flash_dense_k8v8_bm_kernel<D, kBMQ, kHQT, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(kSmemBytes));
            s_attr_set = true;
        }
        dim3 grid((T + kBMQ - 1) / kBMQ, Hkv, (gqa + kHQT - 1) / kHQT);
        qsa_flash_dense_k8v8_bm_kernel<D, kBMQ, kHQT, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16><<<grid, 256, kSmemBytes, stream>>>(
            Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
    } else if (gqa >= 8) {
        // BM_Q = 8, HQ_TILE = 8 (64 rows/CTA, 41 KB SMEM, 2 CTAs/SM, 256 CTAs at T=1024)
        constexpr int kBMQ = 8;
        constexpr int kHQT = 8;
        constexpr size_t kSmemBytes = static_cast<size_t>(kBMQ * kHQT * 32 + 512) * sizeof(uint4); // 40,960 B
        dim3 grid((T + kBMQ - 1) / kBMQ, Hkv, (gqa + kHQT - 1) / kHQT);
        qsa_flash_dense_k8v8_bm_kernel<D, kBMQ, kHQT, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16><<<grid, 128, kSmemBytes, stream>>>(
            Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
    } else {
        // BM_Q = 16, HQ_TILE = 4 (64 rows/CTA, 41 KB SMEM, 2 CTAs/SM) for smaller GQA
        constexpr int kBMQ = 16;
        constexpr int kHQT = 4;
        constexpr size_t kSmemBytes = static_cast<size_t>(kBMQ * kHQT * 32 + 512) * sizeof(uint4); // 40,960 B
        dim3 grid((T + kBMQ - 1) / kBMQ, Hkv, (gqa + kHQT - 1) / kHQT);
        qsa_flash_dense_k8v8_bm_kernel<D, kBMQ, kHQT, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16><<<grid, 128, kSmemBytes, stream>>>(
            Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
    }
}

// ============================================================================
// 5) Rank 1B: G=8 Block-Union Sparse K8V8 FlashAttention (`qsa_flash_sparse_k8v8_g8_kernel`)
//    - Each CTA handles G=8 consecutive queries x 8 GQA heads (64 rows/CTA, 4 warps = 128 threads, 2 CTAs/SM)
//    - Lightweight 8-way streaming k-way merge in warp 0 (lanes 0..7) over ascending-sorted `sparse_blocks`
//    - ZERO extra union buffer, ZERO extra kernel launch, 3-4x less K8V8 DRAM traffic at 4K-64K!
//    - Seamlessly handles mixed dense/sparse boundaries, Cold-KV `blk_phys_slots`, exact causal masking,
//      per-query block membership mask, register-resident softmax, output gate + WHT-64 epilogue!
// ============================================================================
template <int D = 256, bool FUSE_H64_ROT = true>
__global__ void __launch_bounds__(128, 2)
qsa_flash_sparse_k8v8_g8_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k8v8,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr
) {
    static_assert(D == 256, "qsa_flash_sparse_k8v8_g8_kernel requires D == 256");
    constexpr int G         = 8;
    constexpr int HQ_TILE   = 8;
    constexpr int BM_ROWS   = G * HQ_TILE; // 64
    constexpr int N_THREADS = 128;
    constexpr int kInfBlk   = 0x7fffffff;

    const int q_grp  = blockIdx.x;
    const int t0     = q_grp * G;
    const int hkv    = blockIdx.y;
    const int hq_grp = blockIdx.z;
    if (t0 >= T || hkv >= Hkv) return;

    const int gqa     = Hq / Hkv;
    const int hq_sub0 = hq_grp * HQ_TILE;
    const int hq_cnt  = min(HQ_TILE, gqa - hq_sub0);
    if (hq_cnt <= 0) return;
    const int hq_base = hkv * gqa + hq_sub0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;  // 0..3 -> owns 2 queries: q_lo = warp*2, q_hi = warp*2+1
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7 -> GQA head index within HQ_TILE!
    const int tl   = lane & 3;  // 0..3

    // 41.5 KB static SMEM -> 2 CTAs/SM on sm_120a!
    __shared__ alignas(16) uint4 sh_Q[BM_ROWS * 32]; // 32 KB (reused at epilogue as float[4][8][256])
    __shared__ alignas(16) uint4 sh_KV[512];         //  8 KB (sh_K[32][16] / sh_V[128][4])
    __shared__ uint32_t          sh_blk_flat[8];
    __shared__ float             sh_ksc[32];
    __shared__ float             sh_vsc[32];
    __shared__ int32_t           sh_kpos[32];
    __shared__ int32_t           sh_qpos[G];
    __shared__ int32_t           sh_tile_blk[8];
    __shared__ int32_t           sh_tile_phys[8];
    __shared__ uint8_t           sh_tile_qmask[8];
    __shared__ int32_t           sh_n_got;

    // Load Q[8 queries x 8 heads x 256] into XOR-swizzled SMEM
    for (int idx = tid; idx < BM_ROWS * 32; idx += N_THREADS) {
        const int r  = idx >> 5;
        const int c8 = idx & 31;
        const int ql = r >> 3;
        const int hl = r & 7;
        const int t_idx = t0 + ql;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (t_idx < T && hl < hq_cnt) {
            val = *reinterpret_cast<const uint4*>(
                Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + hl)) * D + c8 * 8);
        }
        sh_Q[r * 32 + (c8 ^ (r & 7))] = val;
    }
    if (tid < G) {
        sh_qpos[tid] = (t0 + tid < T) ? pos_ids[t0 + tid] : -1;
    }
    __syncthreads();

    // Initialize 8-way streaming k-way merge state in warp 0, lanes 0..7
    int my_ptr        = 0;
    int my_total_blks = 0;
    int my_causal_len = 0;
    int my_next_blk   = kInfBlk;
    int my_phys_blk   = 0;
    bool my_use_sparse = false;
    const int32_t* my_sblk_row = nullptr;
    const int32_t* my_phys_row = nullptr;

    if (warp == 0 && lane < G) {
        const int t_idx = t0 + lane;
        const int qp    = sh_qpos[lane];
        if (t_idx < T && qp >= 0) {
            my_causal_len = qp + 1;
            my_use_sparse = (sparse_blocks != nullptr) && (my_causal_len > n_sparse_blocks * 4);
            my_total_blks = my_use_sparse ? n_sparse_blocks : ((my_causal_len + 3) >> 2);
            my_sblk_row   = my_use_sparse ? (sparse_blocks + static_cast<size_t>(t_idx) * n_sparse_blocks) : nullptr;
            if (blk_phys_slots != nullptr) {
                my_phys_row = my_use_sparse
                    ? (blk_phys_slots + static_cast<size_t>(t_idx) * n_sparse_blocks)
                    : blk_phys_slots;
            }
            while (my_ptr < my_total_blks) {
                const int cand = my_use_sparse ? __ldg(my_sblk_row + my_ptr) : my_ptr;
                if (cand >= 0 && (cand << 2) < my_causal_len) {
                    my_next_blk = cand;
                    my_phys_blk = (my_phys_row != nullptr) ? __ldg(my_phys_row + my_ptr) : cand;
                    break;
                }
                my_ptr++;
            }
        }
    }

    const int q_lo    = warp * 2;
    const int q_hi    = q_lo + 1;
    const int qpos_lo = sh_qpos[q_lo];
    const int qpos_hi = sh_qpos[q_hi];

    float row_m0 = -1e30f, row_m1 = -1e30f;
    float row_l0 = 0.0f,   row_l1 = 0.0f;
    float o_acc[32][4];
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const int a_row     = warp * 16 + (lane & 15);
    const int a_c8_off  = (lane >> 4);
    const int b_row_off = (lane & 7);
    const int b_c8_off  = (lane >> 3) & 1;

    // Streaming union-tile loop: gather up to 8 unique blocks per iteration via 8-lane warp shuffle
    while (true) {
        if (warp == 0 && lane < G) {
            int n_got = 0;
            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) {
                int b_min = my_next_blk;
                b_min = min(b_min, __shfl_xor_sync(0xFFu, b_min, 1, 8));
                b_min = min(b_min, __shfl_xor_sync(0xFFu, b_min, 2, 8));
                b_min = min(b_min, __shfl_xor_sync(0xFFu, b_min, 4, 8));
                if (b_min == kInfBlk) {
                    if (lane == 0) {
                        sh_tile_blk[bi]   = -1;
                        sh_tile_qmask[bi] = 0u;
                        sh_tile_phys[bi]  = 0;
                    }
                    continue;
                }
                const bool match = (my_next_blk == b_min);
                const uint32_t qmask = __ballot_sync(0xFFu, match) & 0xFFu;
                const int first_q = __ffs(static_cast<int>(qmask)) - 1;
                const int phys_b  = __shfl_sync(0xFFu, my_phys_blk, first_q, 8);
                if (lane == 0) {
                    sh_tile_blk[bi]   = b_min;
                    sh_tile_qmask[bi] = static_cast<uint8_t>(qmask);
                    sh_tile_phys[bi]  = phys_b;
                }
                n_got = bi + 1;
                if (match) {
                    my_ptr++;
                    int nb = kInfBlk;
                    int pb = 0;
                    while (my_ptr < my_total_blks) {
                        const int cand = my_use_sparse ? __ldg(my_sblk_row + my_ptr) : my_ptr;
                        if (cand >= 0 && (cand << 2) < my_causal_len) {
                            nb = cand;
                            pb = (my_phys_row != nullptr) ? __ldg(my_phys_row + my_ptr) : cand;
                            break;
                        }
                        my_ptr++;
                    }
                    my_next_blk = nb;
                    my_phys_blk = pb;
                }
            }
            if (lane == 0) sh_n_got = n_got;
        }
        __syncthreads();

        if (sh_n_got == 0) break;

        // 1) Resolve block addresses & scales for the 8 union blocks
        if (tid < 32) {
            const int b_local    = tid >> 2;
            const int tok_in_blk = tid & 3;
            const int blk_id     = sh_tile_blk[b_local];
            const bool valid_blk = (blk_id >= 0);
            const int safe_blk   = valid_blk ? blk_id : 0;
            const int phys_blk   = (blk_phys_slots != nullptr && valid_blk) ? sh_tile_phys[b_local] : safe_blk;
            const int phys       = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (safe_blk >> 7));
            const uint32_t blk_flat = static_cast<uint32_t>((phys * Hkv + hkv) * 128 + (phys_blk & 127));
            if (tok_in_blk == 0) sh_blk_flat[b_local] = valid_blk ? blk_flat : 0xFFFFFFFFu;
            sh_kpos[tid] = valid_blk ? ((blk_id << 2) + tok_in_blk) : -1;
            sh_ksc[tid]  = valid_blk ? (__ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + tok_in_blk) * scale) : 0.0f;
            sh_vsc[tid]  = valid_blk ? __ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + 4 + tok_in_blk) : 0.0f;
        }
        __syncthreads();

        const uint8_t tile_or = static_cast<uint8_t>(
            sh_tile_qmask[0] | sh_tile_qmask[1] | sh_tile_qmask[2] | sh_tile_qmask[3] |
            sh_tile_qmask[4] | sh_tile_qmask[5] | sh_tile_qmask[6] | sh_tile_qmask[7]);
        const bool warp_active = ((tile_or >> q_lo) & 3u) != 0u;

        // 2) Q @ K^T across 2 D-halves (128 dims each)
        float s_acc[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
        }

        #pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            for (int idx = tid; idx < 256; idx += N_THREADS) {
                const int r       = idx >> 3;
                const int c16     = idx & 7;
                const int b_local = r >> 2;
                const int tok     = r & 3;
                const uint32_t bf = sh_blk_flat[b_local];
                uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                if (bf != 0xFFFFFFFFu) {
                    const uint32_t* src = KV_pages_k8v8 + static_cast<size_t>(bf) * 512 + tok * 64 + dh * 32 + c16 * 4;
                    raw = *reinterpret_cast<const uint4*>(src);
                }
                const uint2 p0 = qsa_detail::unpack_s8x4_to_bf16x4(raw.x);
                const uint2 p1 = qsa_detail::unpack_s8x4_to_bf16x4(raw.y);
                const uint2 p2 = qsa_detail::unpack_s8x4_to_bf16x4(raw.z);
                const uint2 p3 = qsa_detail::unpack_s8x4_to_bf16x4(raw.w);
                sh_KV[r * 16 + ((c16 * 2)     ^ (r & 7))] = make_uint4(p0.x, p0.y, p1.x, p1.y);
                sh_KV[r * 16 + ((c16 * 2 + 1) ^ (r & 7))] = make_uint4(p2.x, p2.y, p3.x, p3.y);
            }
            __syncthreads();

            if (warp_active) {
                #pragma unroll
                for (int ks = 0; ks < 16; ks += 2) {
                    uint32_t a[4];
                    qsa_detail::ldmatrix_x4(a, &sh_Q[a_row * 32 + ((dh * 16 + ks + a_c8_off) ^ (a_row & 7))]);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int b_row = ni * 8 + b_row_off;
                        uint32_t b[2];
                        qsa_detail::ldmatrix_x2(b, &sh_KV[b_row * 16 + ((ks + b_c8_off) ^ (b_row & 7))]);
                        qsa_detail::mma_bf16_m16n8k16(s_acc[ni], a, b);
                    }
                }
            }
            __syncthreads();
        }

        // 3) Per-query block membership mask + causal mask + online softmax + P*V_sc fragment packing
        uint32_t a_p[2][4];
        if (warp_active) {
            float tmax0 = -1e30f, tmax1 = -1e30f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int j0 = ni * 8 + tl * 2 + 0;
                const int j1 = j0 + 1;
                const int bi = ni * 2 + (tl >> 1); // Both j0 and j1 belong to the same 4-token block bi!
                const uint8_t qm = sh_tile_qmask[bi];
                const bool m_lo  = ((qm >> q_lo) & 1u) != 0u;
                const bool m_hi  = ((qm >> q_hi) & 1u) != 0u;
                const int kp0 = sh_kpos[j0], kp1 = sh_kpos[j1];
                const float ksc0 = sh_ksc[j0], ksc1 = sh_ksc[j1];
                s_acc[ni][0] = (m_lo && kp0 >= 0 && kp0 <= qpos_lo) ? (s_acc[ni][0] * ksc0) : -1e30f;
                s_acc[ni][1] = (m_lo && kp1 >= 0 && kp1 <= qpos_lo) ? (s_acc[ni][1] * ksc1) : -1e30f;
                s_acc[ni][2] = (m_hi && kp0 >= 0 && kp0 <= qpos_hi) ? (s_acc[ni][2] * ksc0) : -1e30f;
                s_acc[ni][3] = (m_hi && kp1 >= 0 && kp1 <= qpos_hi) ? (s_acc[ni][3] * ksc1) : -1e30f;
                tmax0 = fmaxf(tmax0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
                tmax1 = fmaxf(tmax1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
            }
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1, 4));
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2, 4));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1, 4));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2, 4));

            const float new_m0 = fmaxf(row_m0, tmax0);
            const float new_m1 = fmaxf(row_m1, tmax1);
            const float alpha0 = (row_m0 > -1e20f) ? __expf(row_m0 - new_m0) : 0.0f;
            const float alpha1 = (row_m1 > -1e20f) ? __expf(row_m1 - new_m1) : 0.0f;

            float psum0 = 0.0f, psum1 = 0.0f;
            float p_val[4][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                p_val[ni][0] = (s_acc[ni][0] > -1e20f) ? __expf(s_acc[ni][0] - new_m0) : 0.0f;
                p_val[ni][1] = (s_acc[ni][1] > -1e20f) ? __expf(s_acc[ni][1] - new_m0) : 0.0f;
                p_val[ni][2] = (s_acc[ni][2] > -1e20f) ? __expf(s_acc[ni][2] - new_m1) : 0.0f;
                p_val[ni][3] = (s_acc[ni][3] > -1e20f) ? __expf(s_acc[ni][3] - new_m1) : 0.0f;
                psum0 += p_val[ni][0] + p_val[ni][1];
                psum1 += p_val[ni][2] + p_val[ni][3];
            }
            psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1, 4);
            psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2, 4);
            psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1, 4);
            psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2, 4);

            row_m0 = new_m0;
            row_m1 = new_m1;
            row_l0 = row_l0 * alpha0 + psum0;
            row_l1 = row_l1 * alpha1 + psum1;

            #pragma unroll
            for (int dt = 0; dt < 32; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

            #pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int n0 = kc * 2;
                const int n1 = n0 + 1;
                const float v00 = sh_vsc[n0 * 8 + tl * 2 + 0];
                const float v01 = sh_vsc[n0 * 8 + tl * 2 + 1];
                const float v10 = sh_vsc[n1 * 8 + tl * 2 + 0];
                const float v11 = sh_vsc[n1 * 8 + tl * 2 + 1];
                a_p[kc][0] = qsa_detail::pack_bf16x2_u32(p_val[n0][0] * v00, p_val[n0][1] * v01);
                a_p[kc][1] = qsa_detail::pack_bf16x2_u32(p_val[n0][2] * v00, p_val[n0][3] * v01);
                a_p[kc][2] = qsa_detail::pack_bf16x2_u32(p_val[n1][0] * v10, p_val[n1][1] * v11);
                a_p[kc][3] = qsa_detail::pack_bf16x2_u32(p_val[n1][2] * v10, p_val[n1][3] * v11);
            }
        }

        // 4) P @ V across 2 D-halves (128 dims each)
        #pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            for (int idx = tid; idx < 256; idx += N_THREADS) {
                const int b_local = idx >> 5;
                const int d4      = idx & 31;
                const uint32_t bf = sh_blk_flat[b_local];
                uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                if (bf != 0xFFFFFFFFu) {
                    const uint32_t* src = KV_pages_k8v8 + static_cast<size_t>(bf) * 512 + 256 + dh * 128 + d4 * 4;
                    raw = *reinterpret_cast<const uint4*>(src);
                }
                const int c8   = b_local >> 1;
                const int half = b_local & 1;
                const int d0   = d4 * 4;
                const uint2 v0 = qsa_detail::unpack_s8x4_to_bf16x4(raw.x);
                const uint2 v1 = qsa_detail::unpack_s8x4_to_bf16x4(raw.y);
                const uint2 v2 = qsa_detail::unpack_s8x4_to_bf16x4(raw.z);
                const uint2 v3 = qsa_detail::unpack_s8x4_to_bf16x4(raw.w);
                reinterpret_cast<uint2*>(&sh_KV[(d0 + 0) * 4 + (c8 ^ (((d0 + 0) >> 1) & 3))])[half] = v0;
                reinterpret_cast<uint2*>(&sh_KV[(d0 + 1) * 4 + (c8 ^ (((d0 + 1) >> 1) & 3))])[half] = v1;
                reinterpret_cast<uint2*>(&sh_KV[(d0 + 2) * 4 + (c8 ^ (((d0 + 2) >> 1) & 3))])[half] = v2;
                reinterpret_cast<uint2*>(&sh_KV[(d0 + 3) * 4 + (c8 ^ (((d0 + 3) >> 1) & 3))])[half] = v3;
            }
            __syncthreads();

            if (warp_active) {
                #pragma unroll
                for (int ni = 0; ni < 16; ++ni) {
                    const int d_row = ni * 8 + b_row_off;
                    const int sw    = (d_row >> 1) & 3;
                    #pragma unroll
                    for (int kc = 0; kc < 2; ++kc) {
                        uint32_t b[2];
                        qsa_detail::ldmatrix_x2(b, &sh_KV[d_row * 4 + ((kc * 2 + b_c8_off) ^ sw)]);
                        qsa_detail::mma_bf16_m16n8k16(o_acc[dh * 16 + ni], a_p[kc], b);
                    }
                }
            }
            __syncthreads();
        }
    }

    // 5) Epilogue: normalize + sigmoid(gate) + WHT-64 rotation
    __syncthreads();
    float* sh_out_w = reinterpret_cast<float*>(sh_Q) + warp * (8 * D);
    const float inv_l0 = 1.0f / fmaxf(row_l0, 1e-12f);
    const float inv_l1 = 1.0f / fmaxf(row_l1, 1e-12f);

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const float inv_l = (half == 0) ? inv_l0 : inv_l1;
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            sh_out_w[g * D + dt * 8 + tl * 2 + 0] = o_acc[dt][half * 2 + 0] * inv_l;
            sh_out_w[g * D + dt * 8 + tl * 2 + 1] = o_acc[dt][half * 2 + 1] * inv_l;
        }
        __syncwarp();
        const int t_idx = t0 + q_lo + half;
        if (t_idx < T) {
            for (int hl = 0; hl < hq_cnt; ++hl) {
                qsa_detail::qsa_epilogue_row_chunk64<D, FUSE_H64_ROT>(
                    sh_out_w + hl * D, gate, gate_row_stride, Y, t_idx, Hq, hq_base + hl, lane);
            }
        }
        __syncwarp();
    }
}

template <int D = 256, bool FUSE_H64_ROT = true>
inline void launch_qsa_flash_sparse_k8v8_g8_prefill(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k8v8,
    const float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const int32_t* sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* gate,
    int gate_row_stride,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv, float scale,
    cudaStream_t stream = nullptr,
    const int32_t* blk_phys_slots = nullptr
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    const int gqa = Hq / Hkv;
    dim3 grid((T + 7) / 8, Hkv, (gqa + 7) / 8);
    qsa_flash_sparse_k8v8_g8_kernel<D, FUSE_H64_ROT><<<grid, 128, 0, stream>>>(
        Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks,
        gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots);
}

// ============================================================================
// 6) Wave 2D: 2-Stage Software-Pipelined S=1 Sparse K8V8 Kernel (`qsa_flash_sparse_k8v8_s1_v2_kernel`)
//    - Double-buffered `sh_K[2][32][64]` (16 KB) + `sh_V[8][256]` (8 KB) = 31.3 KB static SMEM -> 3 CTAs/SM!
//    - Full iteration overlap: `K[ti+1]` streams concurrently with `Q@K^T[ti] + Softmax[ti] + P@V[ti]`
//      via `cp.async.wait_group 1` (drains V[ti] only while K[ti+1] remains in flight!)
//    - Uses `cp.async.ca.shared.global.L2::128B` (L1 + L2 normal caching) so adjacent-token CTAs resident
//      on the same SM hit each other's shared K8V8 blocks directly in L1 instead of bypassing to L2!
// ============================================================================
template <int D = 256, bool FUSE_H64_ROT = true, bool EMIT_MXF4_1T = false, bool ROUND_BF16 = true>
__global__ void __launch_bounds__(128, 3) qsa_flash_sparse_k8v8_s1_v2_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k8v8,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr,
    uint32_t* __restrict__ X_mxf4_q4 = nullptr,
    uint8_t*  __restrict__ X_mxf4_s1 = nullptr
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

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    // 31.35 KB static SMEM -> 3 CTAs/SM (12 warps/SM) on sm_120a (99 KB SMEM/SM)!
    __shared__ alignas(16) uint32_t sh_Q[8][68];        //  2.18 KB
    __shared__ alignas(16) uint32_t sh_K[2][32][64];    // 16.38 KB (2-stage double-buffered XOR-swizzled)
    __shared__ alignas(16) uint32_t sh_V[8][256];       //  8.19 KB (XOR-swizzled)
    __shared__ alignas(16) int32_t  sh_S[4][32][8];     //  4.10 KB
    __shared__ alignas(16) uint32_t sh_PW[8][8];        //  0.26 KB
    __shared__ uint32_t             sh_blk_flat[2][8];
    __shared__ float                sh_qsc[8];
    __shared__ float                sh_ksc[2][32];
    __shared__ float                sh_vsc[2][32];
    __shared__ int32_t              sh_kpos[2][32];
    __shared__ float                sh_m[8];
    __shared__ float                sh_l[8];
    __shared__ float                sh_alpha[8];
    __shared__ float                sh_pwsc[8];

    // Quantize Q[t, hq_base..hq_base+hq_cnt-1, 0..255] to per-head int8 in sh_Q
    {
        const int qh = tid >> 4;
        const int ql = tid & 15;
        float qv[16];
        float amax = 0.0f;
        if (qh < hq_cnt) {
            const __nv_bfloat16* qp = Q + (static_cast<size_t>(t) * Hq + (hq_base + qh)) * D + ql * 16;
            const uint4 r0 = *reinterpret_cast<const uint4*>(qp);
            const uint4 r1 = *reinterpret_cast<const uint4*>(qp + 8);
            const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f0 = __bfloat1622float2(b0[p]);
                float2 f1 = __bfloat1622float2(b1[p]);
                qv[p * 2 + 0]     = f0.x; qv[p * 2 + 1]     = f0.y;
                qv[8 + p * 2 + 0] = f1.x; qv[8 + p * 2 + 1] = f1.y;
                amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) qv[i] = 0.0f;
        }
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
        const float qsc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
        const float inv_qsc = 1.0f / qsc;
        if (ql == 0) {
            sh_qsc[qh] = qsc * scale;
            sh_m[qh]   = -1e30f;
            sh_l[qh]   = 0.0f;
        }
        #pragma unroll
        for (int w4 = 0; w4 < 4; ++w4) {
            int q0 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 0] * inv_qsc)));
            int q1 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 1] * inv_qsc)));
            int q2 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 2] * inv_qsc)));
            int q3 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 3] * inv_qsc)));
            sh_Q[qh][ql * 4 + w4] = static_cast<uint32_t>(q0 & 0xFF)
                                  | (static_cast<uint32_t>(q1 & 0xFF) << 8)
                                  | (static_cast<uint32_t>(q2 & 0xFF) << 16)
                                  | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        }
    }
    __syncthreads();

    const int causal_len = pos_ids[t] + 1;
    const bool use_sparse = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks = use_sparse ? n_sparse_blocks : ((causal_len + 3) >> 2);
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;
    const int n_tiles = (total_blks + 7) >> 3;

    float o_acc[4][4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;

    const int d_warp = warp * 64;
    const int k_warp = warp * 16;
    const int sm_h   = tid >> 4;
    const int sm_b   = (tid >> 2) & 3;
    const int sm_tb  = tid & 3;
    const int sm_j0  = sm_b * 4 + sm_tb;
    const int sm_j1  = (sm_b + 4) * 4 + sm_tb;
    const int ld_b   = tid >> 4; // 0..7
    const int ld_l16 = tid & 15; // 0..15

    auto issue_k_and_meta = [&](int slot, int tile_idx) {
        const int b_idx = tile_idx * 8 + ld_b;
        int blk_id = -1;
        if (b_idx < total_blks) {
            int cand = use_sparse ? __ldg(sblk_row + b_idx) : b_idx;
            if (cand >= 0 && (cand << 2) < causal_len) blk_id = cand;
        }
        const bool valid_blk = (blk_id >= 0);
        const int safe_blk = valid_blk ? blk_id : 0;
        const int phys_blk = (blk_phys_slots != nullptr && valid_blk)
            ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t) * n_sparse_blocks + b_idx) : static_cast<size_t>(b_idx)))
            : safe_blk;
        const int phys = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (safe_blk >> 7));
        const uint32_t blk_flat = static_cast<uint32_t>((phys * Hkv + hkv) * 128 + (phys_blk & 127));
        const uint32_t* src_blk = KV_pages_k8v8 + static_cast<size_t>(blk_flat) * 512;
        const int src_b = valid_blk ? 16 : 0;

        if (ld_l16 == 0) sh_blk_flat[slot][ld_b] = valid_blk ? blk_flat : 0xFFFFFFFFu;
        if (ld_l16 < 4) {
            const int kp = valid_blk ? ((blk_id << 2) + ld_l16) : -1;
            sh_kpos[slot][ld_b * 4 + ld_l16] = (kp < causal_len) ? kp : -1;
            sh_ksc[slot][ld_b * 4 + ld_l16]  = valid_blk ? __ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + ld_l16) : 0.0f;
        } else if (ld_l16 < 8) {
            const int tj = ld_l16 - 4;
            sh_vsc[slot][ld_b * 4 + tj] = valid_blk ? __ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + 4 + tj) : 0.0f;
        }
        #pragma unroll
        for (int tok = 0; tok < 4; ++tok) {
            const int r = ld_b * 4 + tok;
            const int c4_sw = ld_l16 ^ (r & 7);
            const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[slot][r][c4_sw * 4]));
            asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                         :: "r"(sk), "l"(src_blk + tok * 64 + ld_l16 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_v_from_meta = [&](int slot) {
        const uint32_t bf = sh_blk_flat[slot][ld_b];
        const bool valid_blk = (bf != 0xFFFFFFFFu);
        const uint32_t* src_blk = KV_pages_k8v8 + static_cast<size_t>(valid_blk ? bf : 0u) * 512 + 256;
        const int src_b = valid_blk ? 16 : 0;
        const int v_sw = (ld_b & 3) << 1;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int d4 = p * 16 + ld_l16;
            const int d4_sw = d4 ^ v_sw;
            const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_V[ld_b][d4_sw * 4]));
            asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                         :: "r"(sv), "l"(src_blk + d4 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (n_tiles > 0) {
        issue_k_and_meta(0, 0);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
    }

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (ti + 1 < n_tiles);

        // Issue V[ti] (group A) AND K[ti+1] (group B) concurrently before Q@K^T!
        issue_v_from_meta(cur);
        if (has_next) issue_k_and_meta(nxt, ti + 1);

        int s0[4] = {0, 0, 0, 0};
        int s1[4] = {0, 0, 0, 0};
        const int g_sw = g & 7;
        #pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            const uint32_t b0 = sh_Q[g][k_warp + ks + tl];
            const uint32_t b1 = sh_Q[g][k_warp + ks + 4 + tl];
            const int c4_0 = ((k_warp + ks) >> 2) ^ g_sw;
            const int c4_1 = ((k_warp + ks + 4) >> 2) ^ g_sw;
            {
                const uint32_t a0 = sh_K[cur][g][c4_0 * 4 + tl];
                const uint32_t a1 = sh_K[cur][g + 8][c4_0 * 4 + tl];
                const uint32_t a2 = sh_K[cur][g][c4_1 * 4 + tl];
                const uint32_t a3 = sh_K[cur][g + 8][c4_1 * 4 + tl];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(s0[0]), "+r"(s0[1]), "+r"(s0[2]), "+r"(s0[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            {
                const uint32_t a0 = sh_K[cur][16 + g][c4_0 * 4 + tl];
                const uint32_t a1 = sh_K[cur][24 + g][c4_0 * 4 + tl];
                const uint32_t a2 = sh_K[cur][16 + g][c4_1 * 4 + tl];
                const uint32_t a3 = sh_K[cur][24 + g][c4_1 * 4 + tl];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(s1[0]), "+r"(s1[1]), "+r"(s1[2]), "+r"(s1[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        sh_S[warp][g][tl * 2 + 0]      = s0[0];
        sh_S[warp][g][tl * 2 + 1]      = s0[1];
        sh_S[warp][g + 8][tl * 2 + 0]  = s0[2];
        sh_S[warp][g + 8][tl * 2 + 1]  = s0[3];
        sh_S[warp][16 + g][tl * 2 + 0] = s1[0];
        sh_S[warp][16 + g][tl * 2 + 1] = s1[1];
        sh_S[warp][24 + g][tl * 2 + 0] = s1[2];
        sh_S[warp][24 + g][tl * 2 + 1] = s1[3];
        __syncthreads();

        {
            const float qsc = sh_qsc[sm_h];
            const int d0 = sh_S[0][sm_j0][sm_h] + sh_S[1][sm_j0][sm_h] + sh_S[2][sm_j0][sm_h] + sh_S[3][sm_j0][sm_h];
            const int d1 = sh_S[0][sm_j1][sm_h] + sh_S[1][sm_j1][sm_h] + sh_S[2][sm_j1][sm_h] + sh_S[3][sm_j1][sm_h];
            const float v0 = (sh_kpos[cur][sm_j0] >= 0) ? (static_cast<float>(d0) * qsc * sh_ksc[cur][sm_j0]) : -1e30f;
            const float v1 = (sh_kpos[cur][sm_j1] >= 0) ? (static_cast<float>(d1) * qsc * sh_ksc[cur][sm_j1]) : -1e30f;

            float tmax = fmaxf(v0, v1);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
            const float row_m = sh_m[sm_h];
            const float new_m = fmaxf(row_m, tmax);
            const float p0 = (v0 > -1e20f) ? __expf(v0 - new_m) : 0.0f;
            const float p1 = (v1 > -1e20f) ? __expf(v1 - new_m) : 0.0f;

            float psum = p0 + p1;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o, 16);

            const float pw0 = p0 * sh_vsc[cur][sm_j0];
            const float pw1 = p1 * sh_vsc[cur][sm_j1];
            float pwmax = fmaxf(pw0, pw1);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) pwmax = fmaxf(pwmax, __shfl_xor_sync(0xffffffffu, pwmax, o, 16));

            const float pw_sc = fmaxf(pwmax * (1.0f / 255.0f), 1e-20f);
            const float inv_pw = 1.0f / pw_sc;
            const uint32_t b0 = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw0 * inv_pw))));
            const uint32_t b1 = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw1 * inv_pw))));

            const uint32_t p0_1 = __shfl_down_sync(0xffffffffu, b0, 1, 4);
            const uint32_t p0_2 = __shfl_down_sync(0xffffffffu, b0, 2, 4);
            const uint32_t p0_3 = __shfl_down_sync(0xffffffffu, b0, 3, 4);
            const uint32_t p1_1 = __shfl_down_sync(0xffffffffu, b1, 1, 4);
            const uint32_t p1_2 = __shfl_down_sync(0xffffffffu, b1, 2, 4);
            const uint32_t p1_3 = __shfl_down_sync(0xffffffffu, b1, 3, 4);
            if (sm_tb == 0) {
                sh_PW[sm_h][sm_b]     = b0 | (p0_1 << 8) | (p0_2 << 16) | (p0_3 << 24);
                sh_PW[sm_h][sm_b + 4] = b1 | (p1_1 << 8) | (p1_2 << 16) | (p1_3 << 24);
            }
            if ((tid & 15) == 0) {
                const float alpha = (row_m > -1e20f) ? __expf(row_m - new_m) : 0.0f;
                sh_m[sm_h]     = new_m;
                sh_l[sm_h]     = sh_l[sm_h] * alpha + psum;
                sh_alpha[sm_h] = alpha;
                sh_pwsc[sm_h]  = pw_sc;
            }
        }

        // Wait ONLY for V[ti] (keep K[ti+1] in flight across P@V!)
        if (has_next) {
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const float a_even = sh_alpha[tl * 2 + 0];
        const float a_odd  = sh_alpha[tl * 2 + 1];
        const float s_even = sh_pwsc[tl * 2 + 0];
        const float s_odd  = sh_pwsc[tl * 2 + 1];
        const uint32_t pb0 = sh_PW[g][tl];
        const uint32_t pb1 = sh_PW[g][tl + 4];
        const int v_sw = tl << 1;
        const int g_lo4 = g & 3;
        const int g_hi4 = g >> 2;

        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d0_4  = (d_warp + dt * 16) >> 2;
            const int d4_lo = ((d0_4 + g_hi4) ^ v_sw) * 4 + g_lo4;
            const int d4_hi = ((d0_4 + 2 + g_hi4) ^ v_sw) * 4 + g_lo4;
            const uint32_t va0 = sh_V[tl][d4_lo];
            const uint32_t va1 = sh_V[tl][d4_hi];
            const uint32_t va2 = sh_V[tl + 4][d4_lo];
            const uint32_t va3 = sh_V[tl + 4][d4_hi];
            int dv[4] = {0, 0, 0, 0};
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+r"(dv[0]), "+r"(dv[1]), "+r"(dv[2]), "+r"(dv[3])
                : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb0), "r"(pb1));
            o_acc[dt][0] = fmaf(o_acc[dt][0], a_even, static_cast<float>(dv[0]) * s_even);
            o_acc[dt][1] = fmaf(o_acc[dt][1], a_odd,  static_cast<float>(dv[1]) * s_odd);
            o_acc[dt][2] = fmaf(o_acc[dt][2], a_even, static_cast<float>(dv[2]) * s_even);
            o_acc[dt][3] = fmaf(o_acc[dt][3], a_odd,  static_cast<float>(dv[3]) * s_odd);
        }

        if (has_next) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }

    __syncthreads();
    float* sh_out_w = reinterpret_cast<float*>(&sh_V[0][0]) + warp * 512;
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
        const size_t g_off = static_cast<size_t>(t) * gate_row_stride + hq * D + d_warp;
        if constexpr (EMIT_MXF4_1T) {
            const int i0 = lane * 2;
            float a = sh_out_w[h * 64 + i0];
            float b = sh_out_w[h * 64 + i0 + 1];
            if (gate != nullptr) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off + i0);
                const float2 gf = __bfloat1622float2(gv);
                a *= 1.0f / (1.0f + __expf(-gf.x));
                b *= 1.0f / (1.0f + __expf(-gf.y));
            }
            if constexpr (ROUND_BF16) {
                const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
                if (Y != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y + y_off + i0) = y2;
                const float2 yf = __bfloat1622float2(y2);
                a = yf.x; b = yf.y;
            } else if (Y != nullptr) {
                *reinterpret_cast<__nv_bfloat162*>(Y + y_off + i0) = __floats2bfloat162_rn(a, b);
            }
            const size_t gid = (static_cast<size_t>(t) * Hq + hq) * (D >> 4)
                             + static_cast<size_t>(d_warp >> 4) + static_cast<size_t>(lane >> 3);
            qsa_emit_mxf4_g16_lane8(a, b, lane & 7, gid, X_mxf4_q4, X_mxf4_s1);
        } else if constexpr (!FUSE_H64_ROT) {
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

template <int D = 256, bool FUSE_H64_ROT = true>
inline void launch_qsa_flash_sparse_k8v8_s1_v2(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k8v8,
    const float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const int32_t* sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* gate,
    int gate_row_stride,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv, float scale,
    cudaStream_t stream = nullptr,
    const int32_t* blk_phys_slots = nullptr
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    const int gqa = Hq / Hkv;
    dim3 grid(T, Hkv, (gqa + 7) / 8);
    qsa_flash_sparse_k8v8_s1_v2_kernel<D, FUSE_H64_ROT><<<grid, 128, 0, stream>>>(
        Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks,
        gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots);
}

// ============================================================================
// 7) Wave 2D: G=2 Fast 2-Pointer-Merge INT8 Sparse K8V8 Kernel (`qsa_flash_sparse_k8v8_g2_kernel`)
//    - 2 consecutive queries x 8 GQA heads = 16 rows/CTA, 128 threads (4 warps), 30.1 KB SMEM -> 3 CTAs/SM!
//    - 1024 CTAs @ T=1024, Hkv=2 (6 full waves on 170 SMs); 4096 CTAs @ T=4096 (24 full waves!)
//    - Native INT8 `m16n8k32` (s8*s8 Q@K^T + s8*u8 P@V) reusing sh_K / sh_V loads across BOTH queries (0 SW unpack!)
//    - Trivial O(1) 2-pointer merge in SMEM (0 registers in other 127 threads, 0 extra barriers!)
//    - Cuts L2/DRAM K8V8 traffic by ~1.67x at 80% consecutive-query overlap + L1 caching via `cp.async.ca.L2::128B`!
// ============================================================================
template <int D = 256, bool FUSE_H64_ROT = true>
__global__ void __launch_bounds__(128, 3) qsa_flash_sparse_k8v8_g2_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k8v8,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr
) {
    static_assert(D == 256, "qsa_flash_sparse_k8v8_g2_kernel requires D == 256");
    constexpr int kInfBlk = 0x7fffffff;

    const int t0     = blockIdx.x * 2;
    const int hkv    = blockIdx.y;
    const int hq_grp = blockIdx.z;
    if (t0 >= T || hkv >= Hkv) return;

    const int gqa     = Hq / Hkv;
    const int hq_sub0 = hq_grp * 8;
    const int hq_cnt  = min(8, gqa - hq_sub0);
    if (hq_cnt <= 0) return;
    const int hq_base = hkv * gqa + hq_sub0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    // 30.05 KB static SMEM -> 3 CTAs/SM (12 warps/SM) on sm_120a!
    __shared__ alignas(16) uint32_t sh_Q[2][8][68];        //  4.35 KB
    __shared__ alignas(16) uint32_t sh_K[32][64];          //  8.19 KB (XOR-swizzled)
    __shared__ alignas(16) uint32_t sh_V[8][256];          //  8.19 KB (XOR-swizzled)
    __shared__ alignas(16) int32_t  sh_S[2][4][32][8];     //  8.19 KB
    __shared__ alignas(16) uint32_t sh_PW[2][8][8];        //  0.51 KB
    __shared__ uint32_t             sh_blk_flat[2][8];
    __shared__ int32_t              sh_tile_blk[2][8];
    __shared__ int32_t              sh_tile_phys[2][8];
    __shared__ uint8_t              sh_tile_qmask[2][8];
    __shared__ int32_t              sh_n_got[2];
    __shared__ uint32_t             sh_tile_qor[2];
    __shared__ float                sh_qsc[2][8];
    __shared__ float                sh_ksc[2][32];
    __shared__ float                sh_vsc[2][32];
    __shared__ int32_t              sh_kpos[2][32];
    __shared__ float                sh_m[2][8];
    __shared__ float                sh_l[2][8];
    __shared__ float                sh_alpha[2][8];
    __shared__ float                sh_pwsc[2][8];
    // Keep 2-pointer merge state in SMEM (24 B) so warps 1..3 waste ZERO registers!
    __shared__ int32_t              sh_m_ptr[2];
    __shared__ int32_t              sh_m_blk[2];
    __shared__ int32_t              sh_m_phys[2];
    __shared__ int32_t              sh_qpos[2];

    // Quantize both queries q = 0, 1 into sh_Q[q][8][68]
    {
        const int qh = tid >> 4;
        const int ql = tid & 15;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int t_idx = t0 + q;
            float qv[16];
            float amax = 0.0f;
            if (t_idx < T && qh < hq_cnt) {
                const __nv_bfloat16* qp = Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + qh)) * D + ql * 16;
                const uint4 r0 = *reinterpret_cast<const uint4*>(qp);
                const uint4 r1 = *reinterpret_cast<const uint4*>(qp + 8);
                const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
                const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 f0 = __bfloat1622float2(b0[p]);
                    float2 f1 = __bfloat1622float2(b1[p]);
                    qv[p * 2 + 0]     = f0.x; qv[p * 2 + 1]     = f0.y;
                    qv[8 + p * 2 + 0] = f1.x; qv[8 + p * 2 + 1] = f1.y;
                    amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                    amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) qv[i] = 0.0f;
            }
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
            const float qsc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            const float inv_qsc = 1.0f / qsc;
            if (ql == 0) {
                sh_qsc[q][qh] = qsc * scale;
                sh_m[q][qh]   = -1e30f;
                sh_l[q][qh]   = 0.0f;
            }
            #pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                int i0 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 0] * inv_qsc)));
                int i1 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 1] * inv_qsc)));
                int i2 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 2] * inv_qsc)));
                int i3 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 3] * inv_qsc)));
                sh_Q[q][qh][ql * 4 + w4] = static_cast<uint32_t>(i0 & 0xFF)
                                         | (static_cast<uint32_t>(i1 & 0xFF) << 8)
                                         | (static_cast<uint32_t>(i2 & 0xFF) << 16)
                                         | (static_cast<uint32_t>(i3 & 0xFF) << 24);
            }
        }
    }
    if (tid < 2) {
        sh_qpos[tid] = (t0 + tid < T) ? pos_ids[t0 + tid] : -1;
    }
    __syncthreads();

    const int qpos0 = sh_qpos[0];
    const int qpos1 = sh_qpos[1];
    const int clen0 = (qpos0 >= 0) ? (qpos0 + 1) : 0;
    const int clen1 = (qpos1 >= 0) ? (qpos1 + 1) : 0;
    const bool use_sp0 = (sparse_blocks != nullptr) && (clen0 > n_sparse_blocks * 4);
    const bool use_sp1 = (sparse_blocks != nullptr) && (clen1 > n_sparse_blocks * 4);
    const int tot0 = (clen0 > 0) ? (use_sp0 ? n_sparse_blocks : ((clen0 + 3) >> 2)) : 0;
    const int tot1 = (clen1 > 0) ? (use_sp1 ? n_sparse_blocks : ((clen1 + 3) >> 2)) : 0;
    const int32_t* sblk0 = use_sp0 ? (sparse_blocks + static_cast<size_t>(t0) * n_sparse_blocks) : nullptr;
    const int32_t* sblk1 = use_sp1 ? (sparse_blocks + static_cast<size_t>(t0 + 1) * n_sparse_blocks) : nullptr;
    const int32_t* phys0_row = (blk_phys_slots != nullptr)
        ? (use_sp0 ? (blk_phys_slots + static_cast<size_t>(t0) * n_sparse_blocks) : blk_phys_slots) : nullptr;
    const int32_t* phys1_row = (blk_phys_slots != nullptr)
        ? (use_sp1 ? (blk_phys_slots + static_cast<size_t>(t0 + 1) * n_sparse_blocks) : blk_phys_slots) : nullptr;

    auto advance_q = [&](int q, int& ptr, int& blk, int& pblk) {
        const int tot  = (q == 0) ? tot0 : tot1;
        const int clen = (q == 0) ? clen0 : clen1;
        const bool usp = (q == 0) ? use_sp0 : use_sp1;
        const int32_t* srow = (q == 0) ? sblk0 : sblk1;
        const int32_t* prow = (q == 0) ? phys0_row : phys1_row;
        blk  = kInfBlk;
        pblk = 0;
        while (ptr < tot) {
            const int cand = usp ? __ldg(srow + ptr) : ptr;
            if (cand >= 0 && (cand << 2) < clen) {
                blk  = cand;
                pblk = (prow != nullptr) ? __ldg(prow + ptr) : cand;
                return;
            }
            ++ptr;
        }
    };

    auto merge_next_tile = [&](int slot) {
        if (tid != 0) return;
        int p0 = sh_m_ptr[0], p1 = sh_m_ptr[1];
        int b0 = sh_m_blk[0], b1 = sh_m_blk[1];
        int pb0 = sh_m_phys[0], pb1 = sh_m_phys[1];
        int n_got = 0;
        uint32_t qor = 0u;
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            if (b0 == kInfBlk && b1 == kInfBlk) {
                sh_tile_blk[slot][bi]   = -1;
                sh_tile_phys[slot][bi]  = 0;
                sh_tile_qmask[slot][bi] = 0u;
                continue;
            }
            const int b_min = (b0 < b1) ? b0 : b1;
            const bool m0 = (b0 == b_min);
            const bool m1 = (b1 == b_min);
            const uint8_t qm = static_cast<uint8_t>((m0 ? 1u : 0u) | (m1 ? 2u : 0u));
            sh_tile_blk[slot][bi]   = b_min;
            sh_tile_phys[slot][bi]  = m0 ? pb0 : pb1;
            sh_tile_qmask[slot][bi] = qm;
            qor |= qm;
            n_got = bi + 1;
            if (m0) { ++p0; advance_q(0, p0, b0, pb0); }
            if (m1) { ++p1; advance_q(1, p1, b1, pb1); }
        }
        sh_m_ptr[0] = p0; sh_m_ptr[1] = p1;
        sh_m_blk[0] = b0; sh_m_blk[1] = b1;
        sh_m_phys[0] = pb0; sh_m_phys[1] = pb1;
        sh_n_got[slot]    = n_got;
        sh_tile_qor[slot] = qor;
    };

    if (tid == 0) {
        int p0 = 0, b0 = kInfBlk, pb0 = 0;
        int p1 = 0, b1 = kInfBlk, pb1 = 0;
        advance_q(0, p0, b0, pb0);
        advance_q(1, p1, b1, pb1);
        sh_m_ptr[0] = p0; sh_m_blk[0] = b0; sh_m_phys[0] = pb0;
        sh_m_ptr[1] = p1; sh_m_blk[1] = b1; sh_m_phys[1] = pb1;
    }
    merge_next_tile(0);
    __syncthreads();

    float o_acc0[4][4];
    float o_acc1[4][4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        o_acc0[dt][0] = o_acc0[dt][1] = o_acc0[dt][2] = o_acc0[dt][3] = 0.0f;
        o_acc1[dt][0] = o_acc1[dt][1] = o_acc1[dt][2] = o_acc1[dt][3] = 0.0f;
    }

    const int d_warp = warp * 64;
    const int k_warp = warp * 16;
    const int sm_h   = tid >> 4;
    const int sm_b   = (tid >> 2) & 3;
    const int sm_tb  = tid & 3;
    const int sm_j0  = sm_b * 4 + sm_tb;
    const int sm_j1  = (sm_b + 4) * 4 + sm_tb;
    const int ld_b   = tid >> 4; // 0..7
    const int ld_l16 = tid & 15; // 0..15

    auto issue_k_and_meta = [&](int slot) {
        const int blk_id = sh_tile_blk[slot][ld_b];
        const bool valid_blk = (blk_id >= 0);
        const int safe_blk = valid_blk ? blk_id : 0;
        const int phys_blk = (blk_phys_slots != nullptr && valid_blk) ? sh_tile_phys[slot][ld_b] : safe_blk;
        const int phys = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (safe_blk >> 7));
        const uint32_t blk_flat = static_cast<uint32_t>((phys * Hkv + hkv) * 128 + (phys_blk & 127));
        const uint32_t* src_blk = KV_pages_k8v8 + static_cast<size_t>(blk_flat) * 512;
        const int src_b = valid_blk ? 16 : 0;

        if (ld_l16 == 0) sh_blk_flat[slot][ld_b] = valid_blk ? blk_flat : 0xFFFFFFFFu;
        if (ld_l16 < 4) {
            sh_kpos[slot][ld_b * 4 + ld_l16] = valid_blk ? ((blk_id << 2) + ld_l16) : -1;
            sh_ksc[slot][ld_b * 4 + ld_l16]  = valid_blk ? __ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + ld_l16) : 0.0f;
        } else if (ld_l16 < 8) {
            const int tj = ld_l16 - 4;
            sh_vsc[slot][ld_b * 4 + tj] = valid_blk ? __ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + 4 + tj) : 0.0f;
        }
        #pragma unroll
        for (int tok = 0; tok < 4; ++tok) {
            const int r = ld_b * 4 + tok;
            const int c4_sw = ld_l16 ^ (r & 7);
            const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[r][c4_sw * 4]));
            asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                         :: "r"(sk), "l"(src_blk + tok * 64 + ld_l16 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_v_from_meta = [&](int slot) {
        const uint32_t bf = sh_blk_flat[slot][ld_b];
        const bool valid_blk = (bf != 0xFFFFFFFFu);
        const uint32_t* src_blk = KV_pages_k8v8 + static_cast<size_t>(valid_blk ? bf : 0u) * 512 + 256;
        const int src_b = valid_blk ? 16 : 0;
        const int v_sw = (ld_b & 3) << 1;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int d4 = p * 16 + ld_l16;
            const int d4_sw = d4 ^ v_sw;
            const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_V[ld_b][d4_sw * 4]));
            asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                         :: "r"(sv), "l"(src_blk + d4 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (sh_n_got[0] > 0) issue_k_and_meta(0);

    int cur = 0;
    while (sh_n_got[cur] > 0) {
        const int nxt = cur ^ 1;
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        issue_v_from_meta(cur);

        const uint32_t qor = sh_tile_qor[cur];
        const bool q0_act = (qor & 1u) != 0u;
        const bool q1_act = (qor & 2u) != 0u;

        // 1) Q @ K^T reusing sh_K loads across BOTH queries simultaneously!
        int s0_0[4] = {0, 0, 0, 0}, s1_0[4] = {0, 0, 0, 0};
        int s0_1[4] = {0, 0, 0, 0}, s1_1[4] = {0, 0, 0, 0};
        const int g_sw = g & 7;
        #pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            const int c4_0 = ((k_warp + ks) >> 2) ^ g_sw;
            const int c4_1 = ((k_warp + ks + 4) >> 2) ^ g_sw;
            const uint32_t b0_0 = q0_act ? sh_Q[0][g][k_warp + ks + tl]     : 0u;
            const uint32_t b1_0 = q0_act ? sh_Q[0][g][k_warp + ks + 4 + tl] : 0u;
            const uint32_t b0_1 = q1_act ? sh_Q[1][g][k_warp + ks + tl]     : 0u;
            const uint32_t b1_1 = q1_act ? sh_Q[1][g][k_warp + ks + 4 + tl] : 0u;
            {
                const uint32_t a0 = sh_K[g][c4_0 * 4 + tl];
                const uint32_t a1 = sh_K[g + 8][c4_0 * 4 + tl];
                const uint32_t a2 = sh_K[g][c4_1 * 4 + tl];
                const uint32_t a3 = sh_K[g + 8][c4_1 * 4 + tl];
                if (q0_act) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+r"(s0_0[0]), "+r"(s0_0[1]), "+r"(s0_0[2]), "+r"(s0_0[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b1_0));
                }
                if (q1_act) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+r"(s0_1[0]), "+r"(s0_1[1]), "+r"(s0_1[2]), "+r"(s0_1[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1), "r"(b1_1));
                }
            }
            {
                const uint32_t a0 = sh_K[16 + g][c4_0 * 4 + tl];
                const uint32_t a1 = sh_K[24 + g][c4_0 * 4 + tl];
                const uint32_t a2 = sh_K[16 + g][c4_1 * 4 + tl];
                const uint32_t a3 = sh_K[24 + g][c4_1 * 4 + tl];
                if (q0_act) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+r"(s1_0[0]), "+r"(s1_0[1]), "+r"(s1_0[2]), "+r"(s1_0[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b1_0));
                }
                if (q1_act) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+r"(s1_1[0]), "+r"(s1_1[1]), "+r"(s1_1[2]), "+r"(s1_1[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1), "r"(b1_1));
                }
            }
        }
        if (q0_act) {
            sh_S[0][warp][g][tl * 2 + 0]      = s0_0[0];
            sh_S[0][warp][g][tl * 2 + 1]      = s0_0[1];
            sh_S[0][warp][g + 8][tl * 2 + 0]  = s0_0[2];
            sh_S[0][warp][g + 8][tl * 2 + 1]  = s0_0[3];
            sh_S[0][warp][16 + g][tl * 2 + 0] = s1_0[0];
            sh_S[0][warp][16 + g][tl * 2 + 1] = s1_0[1];
            sh_S[0][warp][24 + g][tl * 2 + 0] = s1_0[2];
            sh_S[0][warp][24 + g][tl * 2 + 1] = s1_0[3];
        }
        if (q1_act) {
            sh_S[1][warp][g][tl * 2 + 0]      = s0_1[0];
            sh_S[1][warp][g][tl * 2 + 1]      = s0_1[1];
            sh_S[1][warp][g + 8][tl * 2 + 0]  = s0_1[2];
            sh_S[1][warp][g + 8][tl * 2 + 1]  = s0_1[3];
            sh_S[1][warp][16 + g][tl * 2 + 0] = s1_1[0];
            sh_S[1][warp][16 + g][tl * 2 + 1] = s1_1[1];
            sh_S[1][warp][24 + g][tl * 2 + 0] = s1_1[2];
            sh_S[1][warp][24 + g][tl * 2 + 1] = s1_1[3];
        }
        // Prepare next union tile in `nxt` slot before the post-Q@K^T barrier (zero extra barrier!)
        merge_next_tile(nxt);
        __syncthreads();

        // 2) Parallel 128-thread Softmax + uint8 sh_PW[q][8][8] for active queries
        auto run_softmax_q = [&](int q, int qpos_q) {
            const float qsc = sh_qsc[q][sm_h];
            const int d0 = sh_S[q][0][sm_j0][sm_h] + sh_S[q][1][sm_j0][sm_h] + sh_S[q][2][sm_j0][sm_h] + sh_S[q][3][sm_j0][sm_h];
            const int d1 = sh_S[q][0][sm_j1][sm_h] + sh_S[q][1][sm_j1][sm_h] + sh_S[q][2][sm_j1][sm_h] + sh_S[q][3][sm_j1][sm_h];
            const int kp0 = sh_kpos[cur][sm_j0];
            const int kp1 = sh_kpos[cur][sm_j1];
            const bool ok0 = (((sh_tile_qmask[cur][sm_b]     >> q) & 1u) != 0u) && (kp0 >= 0) && (kp0 <= qpos_q);
            const bool ok1 = (((sh_tile_qmask[cur][sm_b + 4] >> q) & 1u) != 0u) && (kp1 >= 0) && (kp1 <= qpos_q);
            const float v0 = ok0 ? (static_cast<float>(d0) * qsc * sh_ksc[cur][sm_j0]) : -1e30f;
            const float v1 = ok1 ? (static_cast<float>(d1) * qsc * sh_ksc[cur][sm_j1]) : -1e30f;

            float tmax = fmaxf(v0, v1);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
            const float row_m = sh_m[q][sm_h];
            const float new_m = fmaxf(row_m, tmax);
            const float p0 = (v0 > -1e20f) ? __expf(v0 - new_m) : 0.0f;
            const float p1 = (v1 > -1e20f) ? __expf(v1 - new_m) : 0.0f;

            float psum = p0 + p1;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o, 16);

            const float pw0 = p0 * sh_vsc[cur][sm_j0];
            const float pw1 = p1 * sh_vsc[cur][sm_j1];
            float pwmax = fmaxf(pw0, pw1);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) pwmax = fmaxf(pwmax, __shfl_xor_sync(0xffffffffu, pwmax, o, 16));

            const float pw_sc = fmaxf(pwmax * (1.0f / 255.0f), 1e-20f);
            const float inv_pw = 1.0f / pw_sc;
            const uint32_t b0 = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw0 * inv_pw))));
            const uint32_t b1 = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw1 * inv_pw))));

            const uint32_t p0_1 = __shfl_down_sync(0xffffffffu, b0, 1, 4);
            const uint32_t p0_2 = __shfl_down_sync(0xffffffffu, b0, 2, 4);
            const uint32_t p0_3 = __shfl_down_sync(0xffffffffu, b0, 3, 4);
            const uint32_t p1_1 = __shfl_down_sync(0xffffffffu, b1, 1, 4);
            const uint32_t p1_2 = __shfl_down_sync(0xffffffffu, b1, 2, 4);
            const uint32_t p1_3 = __shfl_down_sync(0xffffffffu, b1, 3, 4);
            if (sm_tb == 0) {
                sh_PW[q][sm_h][sm_b]     = b0 | (p0_1 << 8) | (p0_2 << 16) | (p0_3 << 24);
                sh_PW[q][sm_h][sm_b + 4] = b1 | (p1_1 << 8) | (p1_2 << 16) | (p1_3 << 24);
            }
            if ((tid & 15) == 0) {
                const float alpha = (row_m > -1e20f) ? __expf(row_m - new_m) : 0.0f;
                sh_m[q][sm_h]     = new_m;
                sh_l[q][sm_h]     = sh_l[q][sm_h] * alpha + psum;
                sh_alpha[q][sm_h] = alpha;
                sh_pwsc[q][sm_h]  = pw_sc;
            }
        };

        if (q0_act) run_softmax_q(0, qpos0);
        if (q1_act) run_softmax_q(1, qpos1);

        // Wait for V[cur] to arrive in sh_V, then immediately prefetch K[nxt] during P@V!
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (sh_n_got[nxt] > 0) issue_k_and_meta(nxt);

        // 3) P @ V reusing sh_V loads across BOTH queries simultaneously!
        const float a0_even = q0_act ? sh_alpha[0][tl * 2 + 0] : 1.0f;
        const float a0_odd  = q0_act ? sh_alpha[0][tl * 2 + 1] : 1.0f;
        const float s0_even = q0_act ? sh_pwsc[0][tl * 2 + 0]  : 0.0f;
        const float s0_odd  = q0_act ? sh_pwsc[0][tl * 2 + 1]  : 0.0f;
        const uint32_t pb0_0 = q0_act ? sh_PW[0][g][tl]     : 0u;
        const uint32_t pb1_0 = q0_act ? sh_PW[0][g][tl + 4] : 0u;

        const float a1_even = q1_act ? sh_alpha[1][tl * 2 + 0] : 1.0f;
        const float a1_odd  = q1_act ? sh_alpha[1][tl * 2 + 1] : 1.0f;
        const float s1_even = q1_act ? sh_pwsc[1][tl * 2 + 0]  : 0.0f;
        const float s1_odd  = q1_act ? sh_pwsc[1][tl * 2 + 1]  : 0.0f;
        const uint32_t pb0_1 = q1_act ? sh_PW[1][g][tl]     : 0u;
        const uint32_t pb1_1 = q1_act ? sh_PW[1][g][tl + 4] : 0u;

        const int v_sw  = tl << 1;
        const int g_lo4 = g & 3;
        const int g_hi4 = g >> 2;

        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d0_4  = (d_warp + dt * 16) >> 2;
            const int d4_lo = ((d0_4 + g_hi4) ^ v_sw) * 4 + g_lo4;
            const int d4_hi = ((d0_4 + 2 + g_hi4) ^ v_sw) * 4 + g_lo4;
            const uint32_t va0 = sh_V[tl][d4_lo];
            const uint32_t va1 = sh_V[tl][d4_hi];
            const uint32_t va2 = sh_V[tl + 4][d4_lo];
            const uint32_t va3 = sh_V[tl + 4][d4_hi];
            if (q0_act) {
                int dv[4] = {0, 0, 0, 0};
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(dv[0]), "+r"(dv[1]), "+r"(dv[2]), "+r"(dv[3])
                    : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb0_0), "r"(pb1_0));
                o_acc0[dt][0] = fmaf(o_acc0[dt][0], a0_even, static_cast<float>(dv[0]) * s0_even);
                o_acc0[dt][1] = fmaf(o_acc0[dt][1], a0_odd,  static_cast<float>(dv[1]) * s0_odd);
                o_acc0[dt][2] = fmaf(o_acc0[dt][2], a0_even, static_cast<float>(dv[2]) * s0_even);
                o_acc0[dt][3] = fmaf(o_acc0[dt][3], a0_odd,  static_cast<float>(dv[3]) * s0_odd);
            }
            if (q1_act) {
                int dv[4] = {0, 0, 0, 0};
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(dv[0]), "+r"(dv[1]), "+r"(dv[2]), "+r"(dv[3])
                    : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb0_1), "r"(pb1_1));
                o_acc1[dt][0] = fmaf(o_acc1[dt][0], a1_even, static_cast<float>(dv[0]) * s1_even);
                o_acc1[dt][1] = fmaf(o_acc1[dt][1], a1_odd,  static_cast<float>(dv[1]) * s1_odd);
                o_acc1[dt][2] = fmaf(o_acc1[dt][2], a1_even, static_cast<float>(dv[2]) * s1_even);
                o_acc1[dt][3] = fmaf(o_acc1[dt][3], a1_odd,  static_cast<float>(dv[3]) * s1_odd);
            }
        }
        cur = nxt;
    }

    // Epilogue: reuse sh_V (8 KB) sequentially for q=0 and q=1 (zero extra SMEM!)
    __syncthreads();
    float* sh_out_w = reinterpret_cast<float*>(&sh_V[0][0]) + warp * 512;

    auto emit_epilogue_q = [&](int q, float (&o_acc)[4][4]) {
        const int t_idx = t0 + q;
        if (t_idx >= T) return;
        const float inv0 = 1.0f / fmaxf(sh_l[q][tl * 2 + 0], 1e-12f);
        const float inv1 = 1.0f / fmaxf(sh_l[q][tl * 2 + 1], 1e-12f);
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
            const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + d_warp;
            const size_t g_off = static_cast<size_t>(t_idx) * gate_row_stride + hq * D + d_warp;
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
                float t_a = a + b, t_b = a - b;
                a = t_a; b = t_b;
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
    };

    emit_epilogue_q(0, o_acc0);
    emit_epilogue_q(1, o_acc1);
}

template <int D = 256, bool FUSE_H64_ROT = true>
inline void launch_qsa_flash_sparse_k8v8_g2(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k8v8,
    const float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const int32_t* sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* gate,
    int gate_row_stride,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv, float scale,
    cudaStream_t stream = nullptr,
    const int32_t* blk_phys_slots = nullptr
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    const int gqa = Hq / Hkv;
    dim3 grid((T + 1) / 2, Hkv, (gqa + 7) / 8);
    qsa_flash_sparse_k8v8_g2_kernel<D, FUSE_H64_ROT><<<grid, 128, 0, stream>>>(
        Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks,
        gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots);
}

// ============================================================================
// 8) Wave 2D: Mixed `pos < idx_budget` Dense / `pos >= idx_budget` Sparse QSA K8V8 Prefill Splitter
//    - When `start_pos < idx_budget && start_pos + T > idx_budget` (e.g. T=4096, start_pos=0, idx_budget=2048):
//        1. First `t_split = idx_budget - start_pos` tokens run `launch_qsa_flash_dense_k8v8_prefill` (NO indexer!)
//        2. Remaining `T - t_split` tokens run fast sparse K8V8 (`g2` by default, or `s1_v2` if `use_g2_sparse=false`)
//           on offset pointers `(Q + t_split*C_q, pos_ids + t_split, sparse_blocks, gate + t_split*gate_row_stride, Y + t_split*C_q)`.
//    - Also handles pure-dense (`start_pos + T <= idx_budget`) and pure-sparse (`start_pos >= idx_budget`) cleanly!
//    - `sparse_blocks_starts_at_split`:
//        true  (default): `sparse_blocks` has shape `[T - t_split, n_sparse_blocks]` (indexer skipped dense prefix!)
//        false          : `sparse_blocks` has shape `[T, n_sparse_blocks]` (rows `0..t_split-1` ignored; offset by `t_split*n_sparse_blocks`)
// ============================================================================
template <int D = 256, bool FUSE_H64_ROT = true>
inline void launch_qsa_flash_mixed_k8v8_prefill(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k8v8,
    const float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const int32_t* sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* gate,
    int gate_row_stride,
    __nv_bfloat16* Y,
    int T, int start_pos, int idx_budget,
    int Hq, int Hkv, float scale,
    cudaStream_t stream = nullptr,
    const int32_t* blk_phys_slots = nullptr,
    bool sparse_blocks_starts_at_split = true,
    bool use_g2_sparse = true
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    const size_t C_q = static_cast<size_t>(Hq) * D;
    const int end_pos = start_pos + T;

    auto dispatch_sparse = [&](
        const __nv_bfloat16* Q_s, const int32_t* pos_s, const int32_t* sp_s,
        const __nv_bfloat16* gate_s, __nv_bfloat16* Y_s, int T_s, const int32_t* phys_s
    ) {
        if (use_g2_sparse) {
            launch_qsa_flash_sparse_k8v8_g2<D, FUSE_H64_ROT>(
                Q_s, KV_pages_k8v8, KV_pages_sc, page_table, pos_s,
                sp_s, n_sparse_blocks, gate_s, gate_row_stride, Y_s,
                T_s, Hq, Hkv, scale, stream, phys_s);
        } else {
            launch_qsa_flash_sparse_k8v8_s1_v2<D, FUSE_H64_ROT>(
                Q_s, KV_pages_k8v8, KV_pages_sc, page_table, pos_s,
                sp_s, n_sparse_blocks, gate_s, gate_row_stride, Y_s,
                T_s, Hq, Hkv, scale, stream, phys_s);
        }
    };

    // Case 1: Pure dense (all tokens strictly below idx_budget, or sparse_blocks == nullptr)
    if (end_pos <= idx_budget || sparse_blocks == nullptr) {
        launch_qsa_flash_dense_k8v8_prefill<D, FUSE_H64_ROT>(
            Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, stream, blk_phys_slots);
        return;
    }

    // Case 2: Pure sparse (all tokens at or above idx_budget)
    if (start_pos >= idx_budget) {
        dispatch_sparse(Q, pos_ids, sparse_blocks, gate, Y, T, blk_phys_slots);
        return;
    }

    // Case 3: Mixed boundary (`start_pos < idx_budget < start_pos + T`)
    const int t_split = idx_budget - start_pos;
    const int t_rem   = T - t_split;

    // 3a) Dense prefix `[0 .. t_split - 1]` (zero indexer overhead!)
    launch_qsa_flash_dense_k8v8_prefill<D, FUSE_H64_ROT>(
        Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
        gate, gate_row_stride, Y, t_split, Hq, Hkv, scale, stream, blk_phys_slots);

    // 3b) Sparse tail `[t_split .. T - 1]` on offset pointers
    const __nv_bfloat16* Q_rem    = Q + static_cast<size_t>(t_split) * C_q;
    const int32_t*       pos_rem  = pos_ids + t_split;
    const int32_t*       sp_rem   = sparse_blocks_starts_at_split
        ? sparse_blocks
        : (sparse_blocks + static_cast<size_t>(t_split) * n_sparse_blocks);
    const __nv_bfloat16* gate_rem = (gate != nullptr)
        ? (gate + static_cast<size_t>(t_split) * gate_row_stride)
        : nullptr;
    __nv_bfloat16*       Y_rem    = Y + static_cast<size_t>(t_split) * C_q;
    const int32_t*       phys_rem = (blk_phys_slots != nullptr && !sparse_blocks_starts_at_split)
        ? (blk_phys_slots + static_cast<size_t>(t_split) * n_sparse_blocks)
        : blk_phys_slots;

    dispatch_sparse(Q_rem, pos_rem, sp_rem, gate_rem, Y_rem, t_rem, phys_rem);
}

// ============================================================================
// 9) Wave H Item #3: Zero-Merge Shared-Index G=2 / G=4 QSA Sparse K8V8 Prefill Kernel
//    (`qsa_flash_sparse_k8v8_g2_4cta_kernel<G, D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, EMIT_FP8>`)
//    - Exploits `prefill_idx_group == G` (G in {2, 4}): all G consecutive query tokens in each CTA share
//      the EXACT SAME `sparse_blocks` list -> ZERO 2-pointer merge overhead, ZERO extra barriers!
//    - `G=2 x 8 GQA heads = 16 Q-rows` fills ONE full `m16n8k32` INT8 Tensor Core M-tile with ZERO padding waste!
//    - `Q @ K^T` splits 32 K-tokens across 4 warps (8 K-toks/warp, full D=256 in registers -> 4x smaller `sh_S`!):
//        * G=2: 23.6 KB static SMEM -> 4 CTAs/SM (16 warps/SM) on sm_120a, cuts L2 K8V8 traffic 2x!
//        * G=4: 30.5 KB static SMEM -> 3 CTAs/SM (12 warps/SM) on sm_120a, cuts L2 K8V8 traffic 4x!
//    - Uses `cp.async.ca.shared.global.L2::128B` to preserve L1 KV block reuse across co-resident CTAs!
//    - Exact per-query causal mask (`kpos <= pos_ids[t0 + q]`) -> 0-bit diff vs `s1_4cta_kernel` even across
//      4-token block boundaries!
//    - Optional fused FP8-E4M3 epilogue (`EMIT_FP8=true`, `fp8_out`, `fp8_sc_out`, `act_max`):
//        * Writes `fp8_out[(t_idx * Hq + hq) * D + d]` (E4M3FN) and `fp8_sc_out[(t_idx * Hkv + hkv) * n_hq_grp + hq_grp]`
//          (exact per-token `[T]` scale when `Hkv == 1 && gqa <= 8`, or per-KV-head `[T, Hkv * ceil(gqa/8)]` when `Hkv > 1`).
// ============================================================================
__device__ __forceinline__ uint16_t qsa_f32x2_to_e4m3x2_u16(float x0, float x1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(x0), "f"(x1));
    return out;
#else
    return __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
#endif
}

template <
    int G = 2,
    int D = 256,
    bool FUSE_H64_ROT = true,
    bool EMIT_MXF4_1T = false,
    bool ROUND_BF16 = true,
    bool EMIT_FP8 = false
>
__global__ void __launch_bounds__(128, (G == 2) ? 4 : 3) qsa_flash_sparse_k8v8_g2_4cta_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k8v8,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr,
    uint32_t* __restrict__ X_mxf4_q4 = nullptr,
    uint8_t*  __restrict__ X_mxf4_s1 = nullptr,
    uint8_t*  __restrict__ fp8_out = nullptr,
    float*    __restrict__ fp8_sc_out = nullptr,
    float act_max = 7.0f
) {
    static_assert(G == 2 || G == 4, "qsa_flash_sparse_k8v8_g2_4cta_kernel supports G in {2, 4}");
    static_assert(D == 256, "qsa_flash_sparse_k8v8_g2_4cta_kernel requires D == 256");
    constexpr int G_PAIRS = G / 2;

    const int t0     = static_cast<int>(blockIdx.x) * G;
    const int hkv    = static_cast<int>(blockIdx.y);
    const int hq_grp = static_cast<int>(blockIdx.z);
    if (t0 >= T || hkv >= Hkv) return;

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) >> 3;
    const int hq_sub0  = hq_grp * 8;
    const int hq_cnt   = min(8, gqa - hq_sub0);
    if (hq_cnt <= 0) return;
    const int hq_base  = hkv * gqa + hq_sub0;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int tl   = lane & 3;    // 0..3

    // G=2: 24,200 B = 23.63 KB static SMEM -> 4 CTAs/SM on sm_120a!
    // G=4: 31,184 B = 30.45 KB static SMEM -> 3 CTAs/SM on sm_120a!
    __shared__ alignas(16) uint32_t sh_Q[G * 8][64];     //  4.0 KB (G=2) / 8.0 KB (G=4), XOR-swizzled
    __shared__ alignas(16) uint32_t sh_K[32][64];        //  8.0 KB (XOR-swizzled)
    __shared__ alignas(16) uint32_t sh_V[8][256];        //  8.0 KB (XOR-swizzled)
    __shared__ alignas(16) int32_t  sh_S[G][8][32];      //  2.0 KB (G=2) / 4.0 KB (G=4), XOR-swizzled
    __shared__ alignas(16) uint32_t sh_PW[G][8][8];      //  0.5 KB (G=2) / 1.0 KB (G=4)
    __shared__ uint32_t             sh_blk_flat[2][8];
    __shared__ float                sh_qsc[G][8];
    __shared__ float                sh_ksc[2][32];
    __shared__ float                sh_vsc[2][32];
    __shared__ int32_t              sh_kpos[2][32];
    __shared__ float                sh_m[G][8];
    __shared__ float                sh_l[G][8];
    __shared__ float                sh_alpha[G][8];
    __shared__ float                sh_pwsc[G][8];
    __shared__ int32_t              sh_qpos[G];

    // 1) Quantize all G query tokens into XOR-swizzled sh_Q[q*8 + qh][c4_sw*4 + w4]
    {
        const int qh    = tid >> 4; // 0..7
        const int ql    = tid & 15; // 0..15 (c4 index along D=256)
        const int c4_sw = ql ^ qh;  // 0-bank-conflict XOR swizzle matching m16n8k32 A-loads!
        #pragma unroll 1
        for (int q = 0; q < G; ++q) {
            const int t_idx = t0 + q;
            float qv[16];
            float amax = 0.0f;
            if (t_idx < T && qh < hq_cnt) {
                const __nv_bfloat16* qp = Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + qh)) * D + ql * 16;
                const uint4 r0 = *reinterpret_cast<const uint4*>(qp);
                const uint4 r1 = *reinterpret_cast<const uint4*>(qp + 8);
                const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
                const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f0 = __bfloat1622float2(b0[p]);
                    const float2 f1 = __bfloat1622float2(b1[p]);
                    qv[p * 2 + 0]     = f0.x; qv[p * 2 + 1]     = f0.y;
                    qv[8 + p * 2 + 0] = f1.x; qv[8 + p * 2 + 1] = f1.y;
                    amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                    amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) qv[i] = 0.0f;
            }
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
            const float qsc     = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            const float inv_qsc = 1.0f / qsc;
            if (ql == 0) {
                sh_qsc[q][qh] = qsc * scale;
                sh_m[q][qh]   = -1e30f;
                sh_l[q][qh]   = 0.0f;
            }
            #pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                const int i0 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 0] * inv_qsc)));
                const int i1 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 1] * inv_qsc)));
                const int i2 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 2] * inv_qsc)));
                const int i3 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 3] * inv_qsc)));
                sh_Q[q * 8 + qh][c4_sw * 4 + w4] = static_cast<uint32_t>(i0 & 0xFF)
                                                 | (static_cast<uint32_t>(i1 & 0xFF) << 8)
                                                 | (static_cast<uint32_t>(i2 & 0xFF) << 16)
                                                 | (static_cast<uint32_t>(i3 & 0xFF) << 24);
            }
        }
    }
    if (tid < G) {
        sh_qpos[tid] = (t0 + tid < T) ? __ldg(pos_ids + t0 + tid) : -1;
    }
    __syncthreads();

    int max_pos = -1;
    #pragma unroll
    for (int q = 0; q < G; ++q) {
        max_pos = max(max_pos, sh_qpos[q]);
    }
    const int max_causal_len = max_pos + 1;
    const bool use_sparse    = (sparse_blocks != nullptr) && (max_causal_len > n_sparse_blocks * 4);
    const int total_blks     = (max_causal_len > 0) ? (use_sparse ? n_sparse_blocks : ((max_causal_len + 3) >> 2)) : 0;
    const int32_t* sblk_row  = use_sparse ? (sparse_blocks + static_cast<size_t>(t0) * n_sparse_blocks) : nullptr;
    const int n_tiles        = (total_blks + 7) >> 3;

    float o_acc[G][4][4];
    #pragma unroll
    for (int q = 0; q < G; ++q) {
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            o_acc[q][dt][0] = 0.0f;
            o_acc[q][dt][1] = 0.0f;
            o_acc[q][dt][2] = 0.0f;
            o_acc[q][dt][3] = 0.0f;
        }
    }

    const int d_warp = warp * 64;
    const int sm_h   = tid >> 4;
    const int sm_b   = (tid >> 2) & 3;
    const int sm_tb  = tid & 3;
    const int sm_j0  = sm_b * 4 + sm_tb;
    const int sm_j1  = (sm_b + 4) * 4 + sm_tb;
    const int sj0_sw = sm_j0 ^ ((sm_h & 1) << 4);
    const int sj1_sw = sm_j1 ^ ((sm_h & 1) << 4);
    const int ld_b   = tid >> 4; // 0..7
    const int ld_l16 = tid & 15; // 0..15

    auto issue_k_and_meta = [&](int slot, int tile_idx) {
        const int b_idx = tile_idx * 8 + ld_b;
        int blk_id = -1;
        if (b_idx < total_blks) {
            const int cand = use_sparse ? __ldg(sblk_row + b_idx) : b_idx;
            if (cand >= 0 && (cand << 2) < max_causal_len) blk_id = cand;
        }
        const bool valid_blk = (blk_id >= 0);
        const int  safe_blk  = valid_blk ? blk_id : 0;
        const int  phys_blk  = (blk_phys_slots != nullptr && valid_blk)
            ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t0) * n_sparse_blocks + b_idx) : static_cast<size_t>(b_idx)))
            : safe_blk;
        const int phys = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (safe_blk >> 7));
        const uint32_t blk_flat = static_cast<uint32_t>((phys * Hkv + hkv) * 128 + (phys_blk & 127));
        const uint32_t* src_blk = KV_pages_k8v8 + static_cast<size_t>(blk_flat) * 512;
        const int src_b = valid_blk ? 16 : 0;

        if (ld_l16 == 0) sh_blk_flat[slot][ld_b] = valid_blk ? blk_flat : 0xFFFFFFFFu;
        if (ld_l16 < 4) {
            const int kp = valid_blk ? ((blk_id << 2) + ld_l16) : -1;
            sh_kpos[slot][ld_b * 4 + ld_l16] = (kp < max_causal_len) ? kp : -1;
            sh_ksc[slot][ld_b * 4 + ld_l16]  = valid_blk ? __ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + ld_l16) : 0.0f;
        } else if (ld_l16 < 8) {
            const int tj = ld_l16 - 4;
            sh_vsc[slot][ld_b * 4 + tj] = valid_blk ? __ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + 4 + tj) : 0.0f;
        }
        #pragma unroll
        for (int tok = 0; tok < 4; ++tok) {
            const int r = ld_b * 4 + tok;
            const int c4_sw = ld_l16 ^ (r & 7);
            const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[r][c4_sw * 4]));
            asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                         :: "r"(sk), "l"(src_blk + tok * 64 + ld_l16 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_v_from_meta = [&](int slot) {
        const uint32_t bf = sh_blk_flat[slot][ld_b];
        const bool valid_blk = (bf != 0xFFFFFFFFu);
        const uint32_t* src_blk = KV_pages_k8v8 + static_cast<size_t>(valid_blk ? bf : 0u) * 512 + 256;
        const int src_b = valid_blk ? 16 : 0;
        const int v_sw  = (ld_b & 3) << 1;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int d4    = p * 16 + ld_l16;
            const int d4_sw = d4 ^ v_sw;
            const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_V[ld_b][d4_sw * 4]));
            asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                         :: "r"(sv), "l"(src_blk + d4 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (n_tiles > 0) issue_k_and_meta(0, 0);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        issue_v_from_meta(cur);

        // 2) Full-D Q @ K^T: A = Q[16 x 32] (2 tokens x 8 GQA heads = 1 full m16n8k32 M-tile!),
        //    B = K[8 x 32] (warp w owns 8 K-tokens [w*8..w*8+7]) -> ZERO Split-K reduction!
        int s_acc[G_PAIRS][4];
        #pragma unroll
        for (int qp = 0; qp < G_PAIRS; ++qp) {
            s_acc[qp][0] = 0; s_acc[qp][1] = 0; s_acc[qp][2] = 0; s_acc[qp][3] = 0;
        }
        const int k_row = warp * 8 + g;
        #pragma unroll 2
        for (int ks = 0; ks < 8; ++ks) {
            const int c4_0 = (ks * 2)     ^ g;
            const int c4_1 = (ks * 2 + 1) ^ g;
            const uint32_t b0 = sh_K[k_row][c4_0 * 4 + tl];
            const uint32_t b1 = sh_K[k_row][c4_1 * 4 + tl];
            #pragma unroll
            for (int qp = 0; qp < G_PAIRS; ++qp) {
                const int r0 = qp * 16 + g;
                const uint32_t a0 = sh_Q[r0    ][c4_0 * 4 + tl];
                const uint32_t a1 = sh_Q[r0 + 8][c4_0 * 4 + tl];
                const uint32_t a2 = sh_Q[r0    ][c4_1 * 4 + tl];
                const uint32_t a3 = sh_Q[r0 + 8][c4_1 * 4 + tl];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(s_acc[qp][0]), "+r"(s_acc[qp][1]), "+r"(s_acc[qp][2]), "+r"(s_acc[qp][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }

        const int k_col0 = (warp * 8 + tl * 2 + 0) ^ ((g & 1) << 4);
        const int k_col1 = (warp * 8 + tl * 2 + 1) ^ ((g & 1) << 4);
        #pragma unroll
        for (int qp = 0; qp < G_PAIRS; ++qp) {
            sh_S[qp * 2 + 0][g][k_col0] = s_acc[qp][0];
            sh_S[qp * 2 + 0][g][k_col1] = s_acc[qp][1];
            sh_S[qp * 2 + 1][g][k_col0] = s_acc[qp][2];
            sh_S[qp * 2 + 1][g][k_col1] = s_acc[qp][3];
        }
        __syncthreads();

        // 3) Online Softmax + u8 P*V_sc quant for all G queries (individual per-query causal mask!)
        const int   kp0   = sh_kpos[cur][sm_j0];
        const int   kp1   = sh_kpos[cur][sm_j1];
        const float ksc0  = sh_ksc[cur][sm_j0];
        const float ksc1  = sh_ksc[cur][sm_j1];
        const float vsc0  = sh_vsc[cur][sm_j0];
        const float vsc1  = sh_vsc[cur][sm_j1];

        #pragma unroll 1
        for (int q = 0; q < G; ++q) {
            const int   qpos = sh_qpos[q];
            const float qsc  = sh_qsc[q][sm_h];
            const int   d0   = sh_S[q][sm_h][sj0_sw];
            const int   d1   = sh_S[q][sm_h][sj1_sw];
            const bool  ok0  = (kp0 >= 0) && (kp0 <= qpos);
            const bool  ok1  = (kp1 >= 0) && (kp1 <= qpos);
            const float v0   = ok0 ? (static_cast<float>(d0) * qsc * ksc0) : -1e30f;
            const float v1   = ok1 ? (static_cast<float>(d1) * qsc * ksc1) : -1e30f;

            float tmax = fmaxf(v0, v1);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
            const float row_m = sh_m[q][sm_h];
            const float new_m = fmaxf(row_m, tmax);
            const float p0    = (v0 > -1e20f) ? __expf(v0 - new_m) : 0.0f;
            const float p1    = (v1 > -1e20f) ? __expf(v1 - new_m) : 0.0f;

            float psum = p0 + p1;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o, 16);

            const float pw0 = p0 * vsc0;
            const float pw1 = p1 * vsc1;
            float pwmax = fmaxf(pw0, pw1);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) pwmax = fmaxf(pwmax, __shfl_xor_sync(0xffffffffu, pwmax, o, 16));

            const float pw_sc  = fmaxf(pwmax * (1.0f / 255.0f), 1e-20f);
            const float inv_pw = 1.0f / pw_sc;
            const uint32_t b0  = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw0 * inv_pw))));
            const uint32_t b1  = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw1 * inv_pw))));

            const uint32_t p0_1 = __shfl_down_sync(0xffffffffu, b0, 1, 4);
            const uint32_t p0_2 = __shfl_down_sync(0xffffffffu, b0, 2, 4);
            const uint32_t p0_3 = __shfl_down_sync(0xffffffffu, b0, 3, 4);
            const uint32_t p1_1 = __shfl_down_sync(0xffffffffu, b1, 1, 4);
            const uint32_t p1_2 = __shfl_down_sync(0xffffffffu, b1, 2, 4);
            const uint32_t p1_3 = __shfl_down_sync(0xffffffffu, b1, 3, 4);
            if (sm_tb == 0) {
                sh_PW[q][sm_h][sm_b]     = b0 | (p0_1 << 8) | (p0_2 << 16) | (p0_3 << 24);
                sh_PW[q][sm_h][sm_b + 4] = b1 | (p1_1 << 8) | (p1_2 << 16) | (p1_3 << 24);
            }
            if ((tid & 15) == 0) {
                const float alpha = (row_m > -1e20f) ? __expf(row_m - new_m) : 0.0f;
                sh_m[q][sm_h]     = new_m;
                sh_l[q][sm_h]     = sh_l[q][sm_h] * alpha + psum;
                sh_alpha[q][sm_h] = alpha;
                sh_pwsc[q][sm_h]  = pw_sc;
            }
        }

        // Wait for V[cur] to arrive, then prefetch K[nxt] overlapped with P@V!
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (ti + 1 < n_tiles) issue_k_and_meta(nxt, ti + 1);

        // 4) P @ V reusing sh_V loads across all G queries (0B register spills for G=2 & G=4!)
        const int v_sw  = tl << 1;
        const int g_lo4 = g & 3;
        const int g_hi4 = g >> 2;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d0_4  = (d_warp + dt * 16) >> 2;
            const int d4_lo = ((d0_4 + g_hi4) ^ v_sw) * 4 + g_lo4;
            const int d4_hi = ((d0_4 + 2 + g_hi4) ^ v_sw) * 4 + g_lo4;
            const uint32_t va0 = sh_V[tl][d4_lo];
            const uint32_t va1 = sh_V[tl][d4_hi];
            const uint32_t va2 = sh_V[tl + 4][d4_lo];
            const uint32_t va3 = sh_V[tl + 4][d4_hi];
            #pragma unroll
            for (int q = 0; q < G; ++q) {
                const uint32_t pb0    = sh_PW[q][g][tl];
                const uint32_t pb1    = sh_PW[q][g][tl + 4];
                const float    a_even = sh_alpha[q][tl * 2 + 0];
                const float    a_odd  = sh_alpha[q][tl * 2 + 1];
                const float    s_even = sh_pwsc[q][tl * 2 + 0];
                const float    s_odd  = sh_pwsc[q][tl * 2 + 1];
                int dv[4] = {0, 0, 0, 0};
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(dv[0]), "+r"(dv[1]), "+r"(dv[2]), "+r"(dv[3])
                    : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb0), "r"(pb1));
                o_acc[q][dt][0] = fmaf(o_acc[q][dt][0], a_even, static_cast<float>(dv[0]) * s_even);
                o_acc[q][dt][1] = fmaf(o_acc[q][dt][1], a_odd,  static_cast<float>(dv[1]) * s_odd);
                o_acc[q][dt][2] = fmaf(o_acc[q][dt][2], a_even, static_cast<float>(dv[2]) * s_even);
                o_acc[q][dt][3] = fmaf(o_acc[q][dt][3], a_odd,  static_cast<float>(dv[3]) * s_odd);
            }
        }
    }

    // 5) Epilogue: reuse sh_V (8 KB = 8 heads x 256 dims) sequentially for q = 0..G-1
    __syncthreads();
    float* sh_out_w   = reinterpret_cast<float*>(&sh_V[0][0]) + warp * 512;
    float* sh_amax_w  = reinterpret_cast<float*>(&sh_S[0][0][0]); // dead after main loop!

    #pragma unroll
    for (int q = 0; q < G; ++q) {
        const int t_idx = t0 + q;
        if (t_idx >= T) break;

        const float inv0 = 1.0f / fmaxf(sh_l[q][tl * 2 + 0], 1e-12f);
        const float inv1 = 1.0f / fmaxf(sh_l[q][tl * 2 + 1], 1e-12f);
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            sh_out_w[(tl * 2 + 0) * 64 + dt * 16 + g]     = o_acc[q][dt][0] * inv0;
            sh_out_w[(tl * 2 + 1) * 64 + dt * 16 + g]     = o_acc[q][dt][1] * inv1;
            sh_out_w[(tl * 2 + 0) * 64 + dt * 16 + g + 8] = o_acc[q][dt][2] * inv0;
            sh_out_w[(tl * 2 + 1) * 64 + dt * 16 + g + 8] = o_acc[q][dt][3] * inv1;
        }
        __syncwarp();

        if constexpr (EMIT_FP8) {
            float amax = 0.0f;
            for (int h = 0; h < hq_cnt; ++h) {
                const int hq = hq_base + h;
                const int i0 = lane * 2;
                float a = sh_out_w[h * 64 + i0];
                float b = sh_out_w[h * 64 + i0 + 1];
                if (gate != nullptr) {
                    const size_t g_off = static_cast<size_t>(t_idx) * gate_row_stride + hq * D + d_warp + i0;
                    const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off);
                    const float2 gf = __bfloat1622float2(gv);
                    a *= 1.0f / (1.0f + __expf(-gf.x));
                    b *= 1.0f / (1.0f + __expf(-gf.y));
                }
                if constexpr (ROUND_BF16) {
                    const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
                    if (Y != nullptr) {
                        const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + d_warp + i0;
                        *reinterpret_cast<__nv_bfloat162*>(Y + y_off) = y2;
                    }
                    const float2 yf = __bfloat1622float2(y2);
                    a = yf.x; b = yf.y;
                } else if (Y != nullptr) {
                    const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + d_warp + i0;
                    *reinterpret_cast<__nv_bfloat162*>(Y + y_off) = __floats2bfloat162_rn(a, b);
                }
                sh_out_w[h * 64 + i0]     = a;
                sh_out_w[h * 64 + i0 + 1] = b;
                amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            if (lane == 0) sh_amax_w[warp] = amax;
            __syncthreads();
            const float block_amax = fmaxf(fmaxf(sh_amax_w[0], sh_amax_w[1]), fmaxf(sh_amax_w[2], sh_amax_w[3]));
            const float sc     = fmaxf(block_amax / act_max, 1e-12f);
            const float inv_sc = 1.0f / sc;
            if (tid == 0 && fp8_sc_out != nullptr) {
                fp8_sc_out[(static_cast<size_t>(t_idx) * Hkv + hkv) * n_hq_grp + hq_grp] = sc;
            }
            if (fp8_out != nullptr) {
                for (int h = 0; h < hq_cnt; ++h) {
                    const int hq = hq_base + h;
                    const int i0 = lane * 2;
                    const float a = sh_out_w[h * 64 + i0]     * inv_sc;
                    const float b = sh_out_w[h * 64 + i0 + 1] * inv_sc;
                    const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + d_warp + i0;
                    *reinterpret_cast<uint16_t*>(fp8_out + y_off) = qsa_f32x2_to_e4m3x2_u16(a, b);
                }
            }
            __syncthreads();
        } else {
            for (int h = 0; h < hq_cnt; ++h) {
                const int hq = hq_base + h;
                const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + d_warp;
                const size_t g_off = static_cast<size_t>(t_idx) * gate_row_stride + hq * D + d_warp;
                if constexpr (EMIT_MXF4_1T) {
                    const int i0 = lane * 2;
                    float a = sh_out_w[h * 64 + i0];
                    float b = sh_out_w[h * 64 + i0 + 1];
                    if (gate != nullptr) {
                        const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off + i0);
                        const float2 gf = __bfloat1622float2(gv);
                        a *= 1.0f / (1.0f + __expf(-gf.x));
                        b *= 1.0f / (1.0f + __expf(-gf.y));
                    }
                    if constexpr (ROUND_BF16) {
                        const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
                        if (Y != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y + y_off + i0) = y2;
                        const float2 yf = __bfloat1622float2(y2);
                        a = yf.x; b = yf.y;
                    } else if (Y != nullptr) {
                        *reinterpret_cast<__nv_bfloat162*>(Y + y_off + i0) = __floats2bfloat162_rn(a, b);
                    }
                    const size_t gid = (static_cast<size_t>(t_idx) * Hq + hq) * (D >> 4)
                                     + static_cast<size_t>(d_warp >> 4) + static_cast<size_t>(lane >> 3);
                    qsa_emit_mxf4_g16_lane8(a, b, lane & 7, gid, X_mxf4_q4, X_mxf4_s1);
                } else if constexpr (!FUSE_H64_ROT) {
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
                    float t_a = a + b, t_b = a - b;
                    a = t_a; b = t_b;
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
}

// ============================================================================
// 10) Wave H3: 256-Thread (8-Warp) BKV=64 2-CTA/SM (16 warps/SM) QSA Sparse K8V8 Prefill
//     (`qsa_flash_sparse_k8v8_h3_g4_kernel` & `qsa_flash_sparse_k8v8_h3_g2_kernel`,
//      controlled by `OPTC_QSA_SPARSE_H3`, default ON)
//     - Solves G=4 occupancy drop (12 -> 16 warps/SM, +33% active warps/SM) AND cuts:
//       * Main-loop iterations & __syncthreads() barriers in HALF (BKV=64 = 16 blks/iter: 64 -> 32 iters)
//       * o_acc registers in HALF (8 warps x 32 D-cols/warp -> 32 regs for G=4, 16 regs for G=2 -> 0 B spills)
//       * sh_S SMEM to 0 B (aliased inside each warp's own 2 KB slice of sh_K, 0 extra barriers, 0 bank conflicts)
//       * Q@K^T SMEM loads by 3.3x via ldmatrix.x4/x2
//       * Softmax exp/div overhead via folded-LOG2E ex2.approx.ftz.f32 + rcp.approx.ftz.f32 + 1-shuffle PW pack
//       * Index/page-table loads by 16x (1 thread/16 + warp shuffle) + 100% async cp.async for KV_pages_sc
//       * P@V SMEM loads by 6.2x via preloaded uint2 sh_PW2 + float2 alpha/pwsc
//       * Preserves exact per-32-key u8 P*V_sc quantization granularity -> cos >= 0.99999 vs g2_4cta_kernel<G>
// ============================================================================
__device__ __forceinline__ float qsa_h3_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float qsa_h3_rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

template <
    int G,
    int D = 256,
    bool FUSE_H64_ROT = true,
    bool EMIT_MXF4_1T = false,
    bool ROUND_BF16 = true,
    bool EMIT_FP8 = false
>
__device__ __forceinline__ void qsa_flash_sparse_k8v8_h3_impl(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k8v8,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots,
    uint32_t* __restrict__ X_mxf4_q4,
    uint8_t*  __restrict__ X_mxf4_s1,
    uint8_t*  __restrict__ fp8_out,
    float*    __restrict__ fp8_sc_out,
    float act_max
) {
    static_assert(G == 2 || G == 4, "qsa_flash_sparse_k8v8_h3_impl supports G in {2, 4}");
    static_assert(D == 256, "qsa_flash_sparse_k8v8_h3_impl requires D == 256");
    constexpr int G_PAIRS = G / 2;
    constexpr float kLog2e = 1.44269504088896340736f;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    // Static SMEM (2 CTAs/SM = 16 warps/SM on sm_120a, budget <= 50,688 B):
    //   G=4: 8,192 (Q) + 16,384 (K/S) + 16,384 (V/out) + 2,048 (PW2) + 2,484 (meta) = 45,492 B (44.43 KB)
    //   G=2: 4,096 (Q) + 16,384 (K/S) + 16,384 (V/out) + 1,024 (PW2) + 2,100 (meta) = 39,988 B (39.05 KB)
    __shared__ alignas(16) uint32_t sh_Q[G * 8][64];     // 8 KB (G=4) / 4 KB (G=2), XOR-swizzled
    __shared__ alignas(16) uint32_t sh_K[64][64];        // 16 KB (aliased with sh_S per warp slice!)
    __shared__ alignas(16) uint32_t sh_V[16][256];       // 16 KB (aliased with sh_out in epilogue!)
    __shared__ alignas(16) uint2    sh_PW2[2][G][8][4];  // 2 KB (G=4) / 1 KB (G=2)
    __shared__ alignas(16) float    sh_ksc[2][64];       // 512 B (16B-aligned for cp.async)
    __shared__ alignas(16) float    sh_vsc[2][64];       // 512 B (16B-aligned for cp.async)
    __shared__ alignas(16) int32_t  sh_kpos[2][64];      // 512 B
    __shared__ uint32_t             sh_blk_flat[2][16];  // 128 B
    __shared__ float                sh_qsc[G][8];        // 128 B / 64 B (pre-multiplied by scale * LOG2E!)
    __shared__ float                sh_m[G][8];          // 128 B / 64 B
    __shared__ float                sh_l[G][8];          // 128 B / 64 B
    __shared__ alignas(8)  float    sh_alpha[G][8];      // 128 B / 64 B
    __shared__ alignas(8)  float    sh_pwsc[2][G][8];    // 256 B / 128 B
    __shared__ int32_t              sh_qpos[G];          // 16 B / 8 B
    __shared__ int32_t              sh_cfg[8];           // [0]=t0 [1]=hkv [2]=hq_grp [3]=gqa [4]=n_hq_grp [5]=max_causal_len [6]=total_blks [7]=use_sparse

    // 1) Quantize all G query tokens into XOR-swizzled sh_Q[q*8 + warp][c4_sw*4 + half*2]
    //    Warp `warp` (0..7) owns head `warp`, and stores `qsc * scale * LOG2E` into sh_qsc[q][warp].
    {
        const int gqa_0      = Hq / Hkv;
        const int n_hq_grp_0 = (gqa_0 + 7) >> 3;
        const int hkv_0      = static_cast<int>(blockIdx.y);
        int t_grp_0, hq_grp_0;
        if (gridDim.z > 1u) {
            t_grp_0  = static_cast<int>(blockIdx.x);
            hq_grp_0 = static_cast<int>(blockIdx.z);
        } else {
            const int lin_x = static_cast<int>(blockIdx.x);
            hq_grp_0 = (n_hq_grp_0 == 1) ? 0 : (lin_x % n_hq_grp_0);
            t_grp_0  = (n_hq_grp_0 == 1) ? lin_x : (lin_x / n_hq_grp_0);
        }
        const int t0_0 = t_grp_0 * G;
        if (t0_0 >= T || hkv_0 >= Hkv || hq_grp_0 * 8 >= gqa_0) return;

        if (tid == 0) {
            sh_cfg[0] = t0_0;
            sh_cfg[1] = hkv_0;
            sh_cfg[2] = hq_grp_0;
            sh_cfg[3] = gqa_0;
            sh_cfg[4] = n_hq_grp_0;
        }
        if (tid < G) {
            sh_qpos[tid] = (t0_0 + tid < T) ? __ldg(pos_ids + t0_0 + tid) : -1;
        }

        const int hq_sub0 = hq_grp_0 * 8;
        const int hq_cnt  = min(8, gqa_0 - hq_sub0);
        const int hq_base = hkv_0 * gqa_0 + hq_sub0;
        const int qh    = warp;         // 0..7
        const int c4    = lane >> 1;    // 0..15
        const int half  = lane & 1;     // 0..1
        const int c4_sw = c4 ^ qh;      // 0-bank-conflict XOR swizzle matching ldmatrix/m16n8k32
        #pragma unroll 1
        for (int q = 0; q < G; ++q) {
            const int t_idx = t0_0 + q;
            float qv[8];
            float amax = 0.0f;
            if (t_idx < T && qh < hq_cnt) {
                const __nv_bfloat16* qp = Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + qh)) * D + lane * 8;
                const uint4 r0 = *reinterpret_cast<const uint4*>(qp);
                const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f0 = __bfloat1622float2(b0[p]);
                    qv[p * 2 + 0] = f0.x;
                    qv[p * 2 + 1] = f0.y;
                    amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) qv[i] = 0.0f;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float qsc     = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            const float inv_qsc = 1.0f / qsc;
            if (lane == 0) {
                sh_qsc[q][qh] = qsc * (scale * kLog2e);
                sh_m[q][qh]   = -1e30f;
                sh_l[q][qh]   = 0.0f;
            }
            const int i0 = max(-127, min(127, __float2int_rn(qv[0] * inv_qsc)));
            const int i1 = max(-127, min(127, __float2int_rn(qv[1] * inv_qsc)));
            const int i2 = max(-127, min(127, __float2int_rn(qv[2] * inv_qsc)));
            const int i3 = max(-127, min(127, __float2int_rn(qv[3] * inv_qsc)));
            const int i4 = max(-127, min(127, __float2int_rn(qv[4] * inv_qsc)));
            const int i5 = max(-127, min(127, __float2int_rn(qv[5] * inv_qsc)));
            const int i6 = max(-127, min(127, __float2int_rn(qv[6] * inv_qsc)));
            const int i7 = max(-127, min(127, __float2int_rn(qv[7] * inv_qsc)));
            const uint32_t w0 = static_cast<uint32_t>(i0 & 0xFF)
                              | (static_cast<uint32_t>(i1 & 0xFF) << 8)
                              | (static_cast<uint32_t>(i2 & 0xFF) << 16)
                              | (static_cast<uint32_t>(i3 & 0xFF) << 24);
            const uint32_t w1 = static_cast<uint32_t>(i4 & 0xFF)
                              | (static_cast<uint32_t>(i5 & 0xFF) << 8)
                              | (static_cast<uint32_t>(i6 & 0xFF) << 16)
                              | (static_cast<uint32_t>(i7 & 0xFF) << 24);
            *reinterpret_cast<uint2*>(&sh_Q[q * 8 + qh][c4_sw * 4 + half * 2]) = make_uint2(w0, w1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int max_pos = -1;
        #pragma unroll
        for (int q = 0; q < G; ++q) max_pos = max(max_pos, sh_qpos[q]);
        const int mcl = max_pos + 1;
        const int usp = ((sparse_blocks != nullptr) && (mcl > n_sparse_blocks * 4)) ? 1 : 0;
        const int tbl = (mcl > 0) ? (usp ? n_sparse_blocks : ((mcl + 3) >> 2)) : 0;
        sh_cfg[5] = mcl;
        sh_cfg[6] = tbl;
        sh_cfg[7] = usp;
    }
    __syncthreads();
    const int n_tiles = (sh_cfg[6] + 15) >> 4; // 16 K8V8 blocks = 64 KV tokens per tile!

    // Per-warp P@V accumulators (warp owns 32 D-cols -> only 32 regs for G=4, 16 regs for G=2!)
    float o_acc[G][2][4];
    #pragma unroll
    for (int q = 0; q < G; ++q) {
        #pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            o_acc[q][dt][0] = 0.0f;
            o_acc[q][dt][1] = 0.0f;
            o_acc[q][dt][2] = 0.0f;
            o_acc[q][dt][3] = 0.0f;
        }
    }

    // Compute phase-local coordinates inside each stage so ptxas does not pin derived regs across the main loop!
    auto issue_k_and_meta = [&](int slot, int tile_idx) {
        const int ld_b           = tid >> 4;  // 0..15 (16 blocks/tile)
        const int ld_l16         = tid & 15;  // 0..15 (16 threads/block)
        const int lane_b0        = lane & 16; // broadcast root lane (0 or 16) within warp
        const int t0_k           = sh_cfg[0];
        const int hkv_k          = sh_cfg[1];
        const int max_causal_len = sh_cfg[5];
        const int total_blks     = sh_cfg[6];
        const bool use_sparse    = (sh_cfg[7] != 0);
        const int b_idx          = tile_idx * 16 + ld_b;
        int blk_id = -1;
        uint32_t blk_flat = 0u;
        if (ld_l16 == 0) {
            if (b_idx < total_blks) {
                const int cand = use_sparse
                    ? __ldg(sparse_blocks + static_cast<size_t>(t0_k) * n_sparse_blocks + b_idx)
                    : b_idx;
                if (cand >= 0 && (cand << 2) < max_causal_len) blk_id = cand;
            }
            if (blk_id >= 0) {
                const int phys_blk = (blk_phys_slots != nullptr)
                    ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t0_k) * n_sparse_blocks + b_idx) : static_cast<size_t>(b_idx)))
                    : blk_id;
                const int phys = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
                blk_flat = static_cast<uint32_t>((phys * Hkv + hkv_k) * 128 + (phys_blk & 127));
            }
            sh_blk_flat[slot][ld_b] = (blk_id >= 0) ? blk_flat : 0xFFFFFFFFu;
        }
        blk_id   = __shfl_sync(0xffffffffu, blk_id,   lane_b0);
        blk_flat = __shfl_sync(0xffffffffu, blk_flat, lane_b0);
        const bool valid_blk = (blk_id >= 0);
        const int  src_b     = valid_blk ? 16 : 0;

        if (ld_l16 < 4) {
            const int kp = valid_blk ? ((blk_id << 2) + ld_l16) : -1;
            sh_kpos[slot][ld_b * 4 + ld_l16] = (kp < max_causal_len) ? kp : -1;
        }
        const float* sc_base = KV_pages_sc + static_cast<size_t>(blk_flat) * 8;
        if (ld_l16 == 0) {
            const uint32_t s_ksc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_ksc[slot][ld_b * 4]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(s_ksc), "l"(sc_base), "r"(src_b));
        } else if (ld_l16 == 1) {
            const uint32_t s_vsc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_vsc[slot][ld_b * 4]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(s_vsc), "l"(sc_base + 4), "r"(src_b));
        }

        const uint32_t* src_blk = KV_pages_k8v8 + static_cast<size_t>(blk_flat) * 512;
        #pragma unroll 1
        for (int tok = 0; tok < 4; ++tok) {
            const int r     = ld_b * 4 + tok;
            const int c4_sw = ld_l16 ^ (r & 7);
            const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[r][c4_sw * 4]));
            asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                         :: "r"(sk), "l"(src_blk + tok * 64 + ld_l16 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_v_from_meta = [&](int slot) {
        const int ld_b   = tid >> 4;
        const int ld_l16 = tid & 15;
        const uint32_t bf    = sh_blk_flat[slot][ld_b];
        const bool valid_blk = (bf != 0xFFFFFFFFu);
        const uint32_t* src_blk = KV_pages_k8v8 + static_cast<size_t>(valid_blk ? bf : 0u) * 512 + 256;
        const int src_b = valid_blk ? 16 : 0;
        const int v_sw  = (ld_b & 3) << 1;
        #pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int d4    = p * 16 + ld_l16;
            const int d4_sw = d4 ^ v_sw;
            const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_V[ld_b][d4_sw * 4]));
            asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                         :: "r"(sv), "l"(src_blk + d4 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (n_tiles > 0) issue_k_and_meta(0, 0);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        issue_v_from_meta(cur);

        // 2) Full-D Q @ K^T: 8 warps x 8 K-tokens = 64 K-tokens, ldmatrix.x4/x2, ZERO Split-K!
        {
            const int a_row_off = lane & 15;
            const int a_c4_off  = lane >> 4;
            const int b_row_off = lane & 7;
            const int b_c4_off  = (lane >> 3) & 1;
            const int k_row_ldm = warp * 8 + b_row_off;
            int s_acc[G_PAIRS][4];
            #pragma unroll
            for (int qp = 0; qp < G_PAIRS; ++qp) {
                s_acc[qp][0] = 0; s_acc[qp][1] = 0; s_acc[qp][2] = 0; s_acc[qp][3] = 0;
            }
            #pragma unroll 1
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b[2];
                qsa_detail::ldmatrix_x2(b, &sh_K[k_row_ldm][((ks * 2 + b_c4_off) ^ b_row_off) * 4]);
                #pragma unroll
                for (int qp = 0; qp < G_PAIRS; ++qp) {
                    uint32_t a[4];
                    qsa_detail::ldmatrix_x4(a, &sh_Q[qp * 16 + a_row_off][((ks * 2 + a_c4_off) ^ b_row_off) * 4]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+r"(s_acc[qp][0]), "+r"(s_acc[qp][1]), "+r"(s_acc[qp][2]), "+r"(s_acc[qp][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
                }
            }

            // Warp `warp` exclusively overwrites its own 2 KB slice of sh_K with sh_S (0 extra barrier, 0 bank conflicts!)
            __syncwarp();
            const int g_w    = lane >> 2;
            const int tl_w   = lane & 3;
            const int h_sw_w = g_w ^ warp;
            int2* sh_S_wk = reinterpret_cast<int2*>(&sh_K[warp * 8][0]);
            #pragma unroll
            for (int qp = 0; qp < G_PAIRS; ++qp) {
                sh_S_wk[(qp * 2 + 0) * 32 + h_sw_w * 4 + tl_w] = make_int2(s_acc[qp][0], s_acc[qp][1]);
                sh_S_wk[(qp * 2 + 1) * 32 + h_sw_w * 4 + tl_w] = make_int2(s_acc[qp][2], s_acc[qp][3]);
            }
        }
        __syncthreads();

        // 3) 1-Warp-Per-Head Online Softmax + Per-32-Key u8 P*V_sc Quantization (folded LOG2E + ex2.approx + rcp.approx)
        {
            const int    sm_wk     = lane >> 2;
            const int    tl_s      = lane & 3;
            const int    h_sw_r    = warp ^ sm_wk;
            const int    kv_half_s = lane >> 4;
            const int    pw_col_s  = (lane >> 1) & 3;
            const int2   kp2       = *reinterpret_cast<const int2*>(&sh_kpos[cur][lane * 2]);
            const float2 ksc2      = *reinterpret_cast<const float2*>(&sh_ksc[cur][lane * 2]);
            const float2 vsc2      = *reinterpret_cast<const float2*>(&sh_vsc[cur][lane * 2]);
            const int2*  sh_S_r    = reinterpret_cast<const int2*>(&sh_K[sm_wk * 8][0]);

            #pragma unroll 1
            for (int q = 0; q < G; ++q) {
                const int   qpos = sh_qpos[q];
                const float qsc2 = sh_qsc[q][warp];
                const int2  dd   = sh_S_r[q * 32 + h_sw_r * 4 + tl_s];
                const bool  ok0  = (kp2.x >= 0) && (kp2.x <= qpos);
                const bool  ok1  = (kp2.y >= 0) && (kp2.y <= qpos);
                const float v0   = ok0 ? (static_cast<float>(dd.x) * (qsc2 * ksc2.x)) : -1e30f;
                const float v1   = ok1 ? (static_cast<float>(dd.y) * (qsc2 * ksc2.y)) : -1e30f;

                float tmax = fmaxf(v0, v1);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
                const float old_m = sh_m[q][warp];
                const float new_m = fmaxf(old_m, tmax);

                const float p0 = ok0 ? qsa_h3_ex2_approx(v0 - new_m) : 0.0f;
                const float p1 = ok1 ? qsa_h3_ex2_approx(v1 - new_m) : 0.0f;

                float psum = p0 + p1;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);

                const float pw0 = p0 * vsc2.x;
                const float pw1 = p1 * vsc2.y;
                // Exact per-32-key pwmax (16-lane butterfly: lanes 0..15 = kv_half 0, lanes 16..31 = kv_half 1!)
                float pwmax = fmaxf(pw0, pw1);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) pwmax = fmaxf(pwmax, __shfl_xor_sync(0xffffffffu, pwmax, o, 16));

                const float pwmax_c = fmaxf(pwmax, 1e-20f * 255.0f);
                const float pw_sc   = pwmax_c * (1.0f / 255.0f);
                const float inv_pw  = 255.0f * qsa_h3_rcp_approx(pwmax_c);
                const uint32_t b0   = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw0 * inv_pw))));
                const uint32_t b1   = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw1 * inv_pw))));

                const uint32_t pair16 = b0 | (b1 << 8);
                const uint32_t next16 = __shfl_down_sync(0xffffffffu, pair16, 1);
                const uint32_t packed = pair16 | (next16 << 16);
                const uint32_t hi_pk  = __shfl_down_sync(0xffffffffu, packed, 8);
                if ((lane & 9) == 0) {
                    sh_PW2[kv_half_s][q][warp][pw_col_s] = make_uint2(packed, hi_pk);
                }
                if (lane == 0) {
                    const float alpha = (old_m > -1e20f) ? qsa_h3_ex2_approx(old_m - new_m) : 0.0f;
                    sh_m[q][warp]       = new_m;
                    sh_l[q][warp]       = sh_l[q][warp] * alpha + psum;
                    sh_alpha[q][warp]   = alpha;
                    sh_pwsc[0][q][warp] = pw_sc;
                } else if (lane == 16) {
                    sh_pwsc[1][q][warp] = pw_sc;
                }
            }
        }

        // Wait for V[cur] to arrive, then prefetch K[nxt] + scales[nxt] overlapped with P@V!
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (ti + 1 < n_tiles) issue_k_and_meta(nxt, ti + 1);

        // 4) P @ V across 2 kv_halves (64 K-tokens) x 2 D-tiles (32 D-cols/warp)
        //    __syncwarp() between kv_half=0 and kv_half=1 prevents ptxas from hoisting kv_half=1 LDS into kv_half=0!
        {
            const int d_warp  = warp * 32;
            const int g_p     = lane >> 2;
            const int tl_p    = lane & 3;
            const int v_sw_rd = tl_p << 1;
            const int g_lo4   = g_p & 3;
            const int g_hi4   = g_p >> 2;
            #pragma unroll
            for (int dt = 0; dt < 2; ++dt) {
                const int d0_4  = (d_warp + dt * 16) >> 2;
                const int d4_lo = ((d0_4 + g_hi4) ^ v_sw_rd) * 4 + g_lo4;
                const int d4_hi = ((d0_4 + 2 + g_hi4) ^ v_sw_rd) * 4 + g_lo4;
                const uint32_t va0 = sh_V[tl_p    ][d4_lo];
                const uint32_t va1 = sh_V[tl_p    ][d4_hi];
                const uint32_t va2 = sh_V[tl_p + 4][d4_lo];
                const uint32_t va3 = sh_V[tl_p + 4][d4_hi];
                #pragma unroll
                for (int q = 0; q < G; ++q) {
                    const uint2  pb = sh_PW2[0][q][g_p][tl_p];
                    const float2 aq = *reinterpret_cast<const float2*>(&sh_alpha[q][tl_p * 2]);
                    const float2 sq = *reinterpret_cast<const float2*>(&sh_pwsc[0][q][tl_p * 2]);
                    int dv[4] = {0, 0, 0, 0};
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+r"(dv[0]), "+r"(dv[1]), "+r"(dv[2]), "+r"(dv[3])
                        : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb.x), "r"(pb.y));
                    o_acc[q][dt][0] = fmaf(o_acc[q][dt][0], aq.x, static_cast<float>(dv[0]) * sq.x);
                    o_acc[q][dt][1] = fmaf(o_acc[q][dt][1], aq.y, static_cast<float>(dv[1]) * sq.y);
                    o_acc[q][dt][2] = fmaf(o_acc[q][dt][2], aq.x, static_cast<float>(dv[2]) * sq.x);
                    o_acc[q][dt][3] = fmaf(o_acc[q][dt][3], aq.y, static_cast<float>(dv[3]) * sq.y);
                }
                __syncwarp();
            }
            #pragma unroll
            for (int dt = 0; dt < 2; ++dt) {
                const int d0_4  = (d_warp + dt * 16) >> 2;
                const int d4_lo = ((d0_4 + g_hi4) ^ v_sw_rd) * 4 + g_lo4;
                const int d4_hi = ((d0_4 + 2 + g_hi4) ^ v_sw_rd) * 4 + g_lo4;
                const uint32_t va0 = sh_V[tl_p +  8][d4_lo];
                const uint32_t va1 = sh_V[tl_p +  8][d4_hi];
                const uint32_t va2 = sh_V[tl_p + 12][d4_lo];
                const uint32_t va3 = sh_V[tl_p + 12][d4_hi];
                #pragma unroll
                for (int q = 0; q < G; ++q) {
                    const uint2  pb = sh_PW2[1][q][g_p][tl_p];
                    const float2 sq = *reinterpret_cast<const float2*>(&sh_pwsc[1][q][tl_p * 2]);
                    int dv[4] = {0, 0, 0, 0};
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+r"(dv[0]), "+r"(dv[1]), "+r"(dv[2]), "+r"(dv[3])
                        : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb.x), "r"(pb.y));
                    o_acc[q][dt][0] = fmaf(static_cast<float>(dv[0]), sq.x, o_acc[q][dt][0]);
                    o_acc[q][dt][1] = fmaf(static_cast<float>(dv[1]), sq.y, o_acc[q][dt][1]);
                    o_acc[q][dt][2] = fmaf(static_cast<float>(dv[2]), sq.x, o_acc[q][dt][2]);
                    o_acc[q][dt][3] = fmaf(static_cast<float>(dv[3]), sq.y, o_acc[q][dt][3]);
                }
                __syncwarp();
            }
        }
    }

    // 5) Epilogue: reuse sh_V (16 KB) as float sh_out[8][256] (8 KB) sequentially per q
    //    8 warps split into 4 x 64-dim chunks x 2 head-halves (4 heads/warp -> 2x faster epilogue + exact WHT-64!)
    __syncthreads();

    const int t0       = sh_cfg[0];
    const int hkv      = sh_cfg[1];
    const int hq_grp   = sh_cfg[2];
    const int gqa      = sh_cfg[3];
    const int n_hq_grp = sh_cfg[4];
    const int hq_sub0  = hq_grp * 8;
    const int hq_cnt   = min(8, gqa - hq_sub0);
    const int hq_base  = hkv * gqa + hq_sub0;
    const int d_warp  = warp * 32;
    const int g_e     = lane >> 2;
    const int tl_e    = lane & 3;
    float* sh_out    = reinterpret_cast<float*>(&sh_V[0][0]); // [8 heads][256 D] = 8,192 B
    float* sh_amax_w = reinterpret_cast<float*>(&sh_K[0][0]); // [8 warps] = 32 B, dead after main loop!
    const int ep_d64 = (warp & 3) * 64;
    const int ep_h0  = (warp >> 2) * 4;
    const int ep_h1  = min(hq_cnt, ep_h0 + 4);

    #pragma unroll
    for (int q = 0; q < G; ++q) {
        const int t_idx = t0 + q;
        if (t_idx >= T) break;

        const float inv0 = 1.0f / fmaxf(sh_l[q][tl_e * 2 + 0], 1e-12f);
        const float inv1 = 1.0f / fmaxf(sh_l[q][tl_e * 2 + 1], 1e-12f);
        #pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            const int d_base = d_warp + dt * 16;
            sh_out[(tl_e * 2 + 0) * 256 + d_base + g_e]     = o_acc[q][dt][0] * inv0;
            sh_out[(tl_e * 2 + 1) * 256 + d_base + g_e]     = o_acc[q][dt][1] * inv1;
            sh_out[(tl_e * 2 + 0) * 256 + d_base + g_e + 8] = o_acc[q][dt][2] * inv0;
            sh_out[(tl_e * 2 + 1) * 256 + d_base + g_e + 8] = o_acc[q][dt][3] * inv1;
        }
        __syncthreads();

        if constexpr (EMIT_FP8) {
            float amax = 0.0f;
            #pragma unroll 1
            for (int h = ep_h0; h < ep_h1; ++h) {
                const int hq = hq_base + h;
                const int i0 = lane * 2;
                float a = sh_out[h * 256 + ep_d64 + i0];
                float b = sh_out[h * 256 + ep_d64 + i0 + 1];
                if (gate != nullptr) {
                    const size_t g_off = static_cast<size_t>(t_idx) * gate_row_stride + hq * D + ep_d64 + i0;
                    const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off);
                    const float2 gf = __bfloat1622float2(gv);
                    a *= 1.0f / (1.0f + __expf(-gf.x));
                    b *= 1.0f / (1.0f + __expf(-gf.y));
                }
                if constexpr (ROUND_BF16) {
                    const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
                    if (Y != nullptr) {
                        const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + ep_d64 + i0;
                        *reinterpret_cast<__nv_bfloat162*>(Y + y_off) = y2;
                    }
                    const float2 yf = __bfloat1622float2(y2);
                    a = yf.x; b = yf.y;
                } else if (Y != nullptr) {
                    const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + ep_d64 + i0;
                    *reinterpret_cast<__nv_bfloat162*>(Y + y_off) = __floats2bfloat162_rn(a, b);
                }
                sh_out[h * 256 + ep_d64 + i0]     = a;
                sh_out[h * 256 + ep_d64 + i0 + 1] = b;
                amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            if (lane == 0) sh_amax_w[warp] = amax;
            __syncthreads();
            const float am0 = fmaxf(fmaxf(sh_amax_w[0], sh_amax_w[1]), fmaxf(sh_amax_w[2], sh_amax_w[3]));
            const float am1 = fmaxf(fmaxf(sh_amax_w[4], sh_amax_w[5]), fmaxf(sh_amax_w[6], sh_amax_w[7]));
            const float block_amax = fmaxf(am0, am1);
            const float sc     = fmaxf(block_amax / act_max, 1e-12f);
            const float inv_sc = 1.0f / sc;
            if (tid == 0 && fp8_sc_out != nullptr) {
                fp8_sc_out[(static_cast<size_t>(t_idx) * Hkv + hkv) * n_hq_grp + hq_grp] = sc;
            }
            if (fp8_out != nullptr) {
                #pragma unroll 1
                for (int h = ep_h0; h < ep_h1; ++h) {
                    const int hq = hq_base + h;
                    const int i0 = lane * 2;
                    const float a = sh_out[h * 256 + ep_d64 + i0]     * inv_sc;
                    const float b = sh_out[h * 256 + ep_d64 + i0 + 1] * inv_sc;
                    const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + ep_d64 + i0;
                    *reinterpret_cast<uint16_t*>(fp8_out + y_off) = qsa_f32x2_to_e4m3x2_u16(a, b);
                }
            }
        } else {
            #pragma unroll 1
            for (int h = ep_h0; h < ep_h1; ++h) {
                const int hq = hq_base + h;
                const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + ep_d64;
                const size_t g_off = static_cast<size_t>(t_idx) * gate_row_stride + hq * D + ep_d64;
                const int i0 = lane * 2;
                float a = sh_out[h * 256 + ep_d64 + i0];
                float b = sh_out[h * 256 + ep_d64 + i0 + 1];
                if (gate != nullptr) {
                    const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off + i0);
                    const float2 gf = __bfloat1622float2(gv);
                    a *= 1.0f / (1.0f + __expf(-gf.x));
                    b *= 1.0f / (1.0f + __expf(-gf.y));
                }
                if constexpr (EMIT_MXF4_1T) {
                    if constexpr (ROUND_BF16) {
                        const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
                        if (Y != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y + y_off + i0) = y2;
                        const float2 yf = __bfloat1622float2(y2);
                        a = yf.x; b = yf.y;
                    } else if (Y != nullptr) {
                        *reinterpret_cast<__nv_bfloat162*>(Y + y_off + i0) = __floats2bfloat162_rn(a, b);
                    }
                    const size_t gid = (static_cast<size_t>(t_idx) * Hq + hq) * (D >> 4)
                                     + static_cast<size_t>(ep_d64 >> 4) + static_cast<size_t>(lane >> 3);
                    qsa_emit_mxf4_g16_lane8(a, b, lane & 7, gid, X_mxf4_q4, X_mxf4_s1);
                } else if constexpr (!FUSE_H64_ROT) {
                    *reinterpret_cast<__nv_bfloat162*>(Y + y_off + i0) = __floats2bfloat162_rn(a, b);
                } else {
                    float t_a = a + b, t_b = a - b;
                    a = t_a; b = t_b;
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
        if (q + 1 < G) __syncthreads();
    }
}

template <
    int D = 256,
    bool FUSE_H64_ROT = true,
    bool EMIT_MXF4_1T = false,
    bool ROUND_BF16 = true,
    bool EMIT_FP8 = false
>
__global__ void __launch_bounds__(256, 2) qsa_flash_sparse_k8v8_h3_g4_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k8v8,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr,
    uint32_t* __restrict__ X_mxf4_q4 = nullptr,
    uint8_t*  __restrict__ X_mxf4_s1 = nullptr,
    uint8_t*  __restrict__ fp8_out = nullptr,
    float*    __restrict__ fp8_sc_out = nullptr,
    float act_max = 7.0f
) {
    qsa_flash_sparse_k8v8_h3_impl<4, D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, EMIT_FP8>(
        Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
        T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1,
        fp8_out, fp8_sc_out, act_max);
}

template <
    int D = 256,
    bool FUSE_H64_ROT = true,
    bool EMIT_MXF4_1T = false,
    bool ROUND_BF16 = true,
    bool EMIT_FP8 = false
>
__global__ void __launch_bounds__(256, 2) qsa_flash_sparse_k8v8_h3_g2_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k8v8,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr,
    uint32_t* __restrict__ X_mxf4_q4 = nullptr,
    uint8_t*  __restrict__ X_mxf4_s1 = nullptr,
    uint8_t*  __restrict__ fp8_out = nullptr,
    float*    __restrict__ fp8_sc_out = nullptr,
    float act_max = 7.0f
) {
    qsa_flash_sparse_k8v8_h3_impl<2, D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, EMIT_FP8>(
        Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
        T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1,
        fp8_out, fp8_sc_out, act_max);
}

// ============================================================================
// 11) Wave Y3: Blackwell sm_120a Direct-LDG.256 Zero-KV-SMEM G=2 QSA Sparse K8V8 Prefill
//     (`qsa_flash_sparse_k8v8_y3_g2_kernel`, controlled by `OPTC_QSA_PREFILL_Y3`, default ON)
// ============================================================================
__device__ __forceinline__ void qsa_y3_ldg256_u64x4(const uint32_t* ptr, uint64_t (&out)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(out[0]), "=l"(out[1]), "=l"(out[2]), "=l"(out[3]) : "l"(ptr));
#else
    const ulonglong2 v0 = __ldg(reinterpret_cast<const ulonglong2*>(ptr));
    const ulonglong2 v1 = __ldg(reinterpret_cast<const ulonglong2*>(ptr + 4));
    out[0] = v0.x; out[1] = v0.y; out[2] = v1.x; out[3] = v1.y;
#endif
}

__device__ __forceinline__ void qsa_y3_u64_to_u32x2(uint64_t v, uint32_t& lo, uint32_t& hi) {
    asm("mov.b64 {%0, %1}, %2;\n" : "=r"(lo), "=r"(hi) : "l"(v));
}

template <
    int D = 256,
    bool FUSE_H64_ROT = true,
    bool EMIT_MXF4_1T = false,
    bool ROUND_BF16 = true,
    bool EMIT_FP8 = false
>
__global__ void __launch_bounds__(128, 5) qsa_flash_sparse_k8v8_y3_g2_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k8v8,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr,
    uint32_t* __restrict__ X_mxf4_q4 = nullptr,
    uint8_t*  __restrict__ X_mxf4_s1 = nullptr,
    uint8_t*  __restrict__ fp8_out = nullptr,
    float*    __restrict__ fp8_sc_out = nullptr,
    float act_max = 7.0f
) {
    static_assert(D == 256, "qsa_flash_sparse_k8v8_y3_g2_kernel requires D == 256");
    constexpr float kLog2e = 1.44269504088896340736f;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31

    // 8,400 B (~8.20 KB) total static SMEM -> 6 CTAs/SM = 49.2 KB SMEM (leaves 64 KB L1 data cache!)
    union alignas(16) Y3SmemUnion {
        struct {
            alignas(16) uint32_t sh_Q[16][64];      // 4,096 B (K-permuted + XOR-swizzled for ldmatrix.x4)
            alignas(16) int2     sh_S[2][8][16];    // 2,048 B (XOR-swizzled int2 -> 0 bank conflicts!)
            alignas(16) uint2    sh_PW2[2][8][4];   //   512 B (packed u8 P*V_sc)
            alignas(16) float    sh_ksc[2][32];     //   256 B (16B-aligned for cp.async)
            alignas(16) float    sh_vsc[2][32];     //   256 B (16B-aligned for cp.async)
            alignas(16) int32_t  sh_kpos[2][32];    //   256 B
            alignas(16) uint32_t sh_blk_flat[2][8]; //    64 B
            alignas(8)  float    sh_qsc[2][8];      //    64 B (pre-multiplied by scale * LOG2E!)
            alignas(8)  float    sh_m[2][8];        //    64 B
            alignas(8)  float    sh_alpha[2][8];    //    64 B
            alignas(8)  float    sh_pwsc[2][8];     //    64 B
            int32_t              sh_qpos[2];        //     8 B
        } m;
        alignas(16) float sh_out[4][512];           // 8,192 B (epilogue reuse)
    };
    __shared__ Y3SmemUnion sh;
    __shared__ alignas(8)  float   sh_l[2][8];      // 64 B (persistent across loop -> epilogue)
    __shared__ alignas(16) int32_t sh_cfg[12];      // 48 B: [0]=t0 [1]=hkv [2]=hq_grp [3]=gqa [4]=n_hq_grp [5]=mcl [6]=total_blks [7]=use_sparse
    __shared__ alignas(16) float   sh_amax_w[4];    // 16 B (for EMIT_FP8 epilogue)

    // 1) Quantize G=2 query tokens into K-permuted, XOR-swizzled sh.m.sh_Q[q*8 + qh][c4_sw*4 + tl_q]
    //    Matches direct LDG.256 K lane layout (exact int32 dot-product permutation invariance!)
    {
        const int gqa_0      = Hq / Hkv;
        const int n_hq_grp_0 = (gqa_0 + 7) >> 3;
        const int hkv_0      = static_cast<int>(blockIdx.y);
        int t_grp_0, hq_grp_0;
        if (gridDim.z > 1u) {
            t_grp_0  = static_cast<int>(blockIdx.x);
            hq_grp_0 = static_cast<int>(blockIdx.z);
        } else {
            const int lin_x = static_cast<int>(blockIdx.x);
            hq_grp_0 = (n_hq_grp_0 == 1) ? 0 : (lin_x % n_hq_grp_0);
            t_grp_0  = (n_hq_grp_0 == 1) ? lin_x : (lin_x / n_hq_grp_0);
        }
        const int t0_0 = t_grp_0 * 2;
        if (t0_0 >= T || hkv_0 >= Hkv || hq_grp_0 * 8 >= gqa_0) return;

        if (tid == 0) {
            sh_cfg[0] = t0_0;
            sh_cfg[1] = hkv_0;
            sh_cfg[2] = hq_grp_0;
            sh_cfg[3] = gqa_0;
            sh_cfg[4] = n_hq_grp_0;
        }
        if (tid < 2) {
            sh.m.sh_qpos[tid] = (t0_0 + tid < T) ? __ldg(pos_ids + t0_0 + tid) : -1;
        }

        const int hq_sub0 = hq_grp_0 * 8;
        const int hq_cnt  = min(8, gqa_0 - hq_sub0);
        const int hq_base = hkv_0 * gqa_0 + hq_sub0;
        const int qh    = tid >> 4;        // 0..7
        const int ql    = tid & 15;        // 0..15
        const int half  = ql >> 3;         // 0..1
        const int tl_q  = (ql >> 1) & 3;   // 0..3
        const int chunk = ql & 1;          // 0..1
        const int d_u32 = half * 32 + tl_q * 8 + chunk * 4;
        const int ks0   = half * 4 + chunk * 2 + 0;
        const int ks1   = half * 4 + chunk * 2 + 1;
        const int c4_0  = (ks0 * 2 + 0) ^ qh;
        const int c4_1  = (ks0 * 2 + 1) ^ qh;
        const int c4_2  = (ks1 * 2 + 0) ^ qh;
        const int c4_3  = (ks1 * 2 + 1) ^ qh;

        #pragma unroll 1
        for (int q = 0; q < 2; ++q) {
            const int t_idx = t0_0 + q;
            float qv[16];
            float amax = 0.0f;
            if (t_idx < T && qh < hq_cnt) {
                const __nv_bfloat16* qp = Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + qh)) * D + d_u32 * 4;
                const uint4 r0 = *reinterpret_cast<const uint4*>(qp);
                const uint4 r1 = *reinterpret_cast<const uint4*>(qp + 8);
                const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
                const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f0 = __bfloat1622float2(b0[p]);
                    const float2 f1 = __bfloat1622float2(b1[p]);
                    qv[p * 2 + 0]     = f0.x; qv[p * 2 + 1]     = f0.y;
                    qv[8 + p * 2 + 0] = f1.x; qv[8 + p * 2 + 1] = f1.y;
                    amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                    amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) qv[i] = 0.0f;
            }
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
            const float qsc     = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            const float inv_qsc = 1.0f / qsc;
            if (ql == 0) {
                sh.m.sh_qsc[q][qh] = qsc * (scale * kLog2e);
                sh.m.sh_m[q][qh]   = -1e30f;
                sh_l[q][qh]        = 0.0f;
            }
            uint32_t w[4];
            #pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                const int i0 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 0] * inv_qsc)));
                const int i1 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 1] * inv_qsc)));
                const int i2 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 2] * inv_qsc)));
                const int i3 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 3] * inv_qsc)));
                w[w4] = static_cast<uint32_t>(i0 & 0xFF)
                      | (static_cast<uint32_t>(i1 & 0xFF) << 8)
                      | (static_cast<uint32_t>(i2 & 0xFF) << 16)
                      | (static_cast<uint32_t>(i3 & 0xFF) << 24);
            }
            sh.m.sh_Q[q * 8 + qh][c4_0 * 4 + tl_q] = w[0];
            sh.m.sh_Q[q * 8 + qh][c4_1 * 4 + tl_q] = w[1];
            sh.m.sh_Q[q * 8 + qh][c4_2 * 4 + tl_q] = w[2];
            sh.m.sh_Q[q * 8 + qh][c4_3 * 4 + tl_q] = w[3];
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int max_pos = max(sh.m.sh_qpos[0], sh.m.sh_qpos[1]);
        const int mcl     = max_pos + 1;
        const int usp     = ((sparse_blocks != nullptr) && (mcl > n_sparse_blocks * 4)) ? 1 : 0;
        const int tbl     = (mcl > 0) ? (usp ? n_sparse_blocks : ((mcl + 3) >> 2)) : 0;
        sh_cfg[5] = mcl;
        sh_cfg[6] = tbl;
        sh_cfg[7] = usp;
    }
    __syncthreads();
    const int n_tiles = (sh_cfg[6] + 7) >> 3;

    float o_acc[2][4][4];
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            o_acc[q][dt][0] = 0.0f;
            o_acc[q][dt][1] = 0.0f;
            o_acc[q][dt][2] = 0.0f;
            o_acc[q][dt][3] = 0.0f;
        }
    }

    auto prepare_meta = [&](int slot, int tile_idx) {
        const int ld_b           = tid >> 4;  // 0..7
        const int ld_l16         = tid & 15;  // 0..15
        const int lane_b0        = lane & 16; // broadcast root lane (0 or 16)
        const int t0_k           = sh_cfg[0];
        const int hkv_k          = sh_cfg[1];
        const int max_causal_len = sh_cfg[5];
        const int total_blks     = sh_cfg[6];
        const bool use_sparse    = (sh_cfg[7] != 0);
        const int b_idx          = tile_idx * 8 + ld_b;
        int blk_id = -1;
        uint32_t blk_flat = 0u;
        if (ld_l16 == 0) {
            if (b_idx < total_blks) {
                const int cand = use_sparse
                    ? __ldg(sparse_blocks + static_cast<size_t>(t0_k) * n_sparse_blocks + b_idx)
                    : b_idx;
                if (cand >= 0 && (cand << 2) < max_causal_len) blk_id = cand;
            }
            if (blk_id >= 0) {
                const int phys_blk = (blk_phys_slots != nullptr)
                    ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t0_k) * n_sparse_blocks + b_idx) : static_cast<size_t>(b_idx)))
                    : blk_id;
                const int phys = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
                blk_flat = static_cast<uint32_t>((phys * Hkv + hkv_k) * 128 + (phys_blk & 127));
            }
            sh.m.sh_blk_flat[slot][ld_b] = (blk_id >= 0) ? blk_flat : 0xFFFFFFFFu;
        }
        blk_id   = __shfl_sync(0xffffffffu, blk_id,   lane_b0);
        blk_flat = __shfl_sync(0xffffffffu, blk_flat, lane_b0);
        const bool valid_blk = (blk_id >= 0);
        const int  src_b     = valid_blk ? 16 : 0;

        if (ld_l16 < 4) {
            const int kp = valid_blk ? ((blk_id << 2) + ld_l16) : -1;
            sh.m.sh_kpos[slot][ld_b * 4 + ld_l16] = (kp < max_causal_len) ? kp : -1;
        }
        const float* sc_base = KV_pages_sc + static_cast<size_t>(blk_flat) * 8;
        if (ld_l16 == 0) {
            const uint32_t s_ksc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.m.sh_ksc[slot][ld_b * 4]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(s_ksc), "l"(sc_base), "r"(src_b));
        } else if (ld_l16 == 1) {
            const uint32_t s_vsc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.m.sh_vsc[slot][ld_b * 4]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(s_vsc), "l"(sc_base + 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    uint64_t kv0_reg[4], kv1_reg[4]; // Shared 16-reg buffer for K[ti] (during Q@K^T) and V[ti] (during Softmax+P@V)!
    auto load_k_regs = [&](int slot) {
        const int g_k  = lane >> 2;
        const int tl_k = lane & 3;
        const uint32_t bf = sh.m.sh_blk_flat[slot][warp * 2 + (g_k >> 2)];
        if (bf != 0xFFFFFFFFu) {
            const uint32_t* p = KV_pages_k8v8 + static_cast<size_t>(bf) * 512 + (g_k & 3) * 64 + tl_k * 8;
            qsa_y3_ldg256_u64x4(p, kv0_reg);
            qsa_y3_ldg256_u64x4(p + 32, kv1_reg);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) { kv0_reg[i] = 0ULL; kv1_reg[i] = 0ULL; }
        }
    };

    if (n_tiles > 0) {
        prepare_meta(0, 0);
        __syncthreads();
        load_k_regs(0);
    }

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;

        // 2) Full-D Q @ K^T: ldmatrix.x4(sh_Q) x direct-register kv0_reg/kv1_reg (ZERO sh_K!)
        {
            const int a_row_off = lane & 15;
            const int a_row_sw  = a_row_off & 7;
            const int a_c4_off  = lane >> 4;
            int s_acc[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a[4], b0, b1;
                qsa_y3_u64_to_u32x2(kv0_reg[ks], b0, b1);
                qsa_detail::ldmatrix_x4(a, &sh.m.sh_Q[a_row_off][((ks * 2 + a_c4_off) ^ a_row_sw) * 4]);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(s_acc[0]), "+r"(s_acc[1]), "+r"(s_acc[2]), "+r"(s_acc[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
            }
            __syncwarp();
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a[4], b0, b1;
                qsa_y3_u64_to_u32x2(kv1_reg[ks], b0, b1);
                qsa_detail::ldmatrix_x4(a, &sh.m.sh_Q[a_row_off][(((ks + 4) * 2 + a_c4_off) ^ a_row_sw) * 4]);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(s_acc[0]), "+r"(s_acc[1]), "+r"(s_acc[2]), "+r"(s_acc[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
            }
            const int g_s      = lane >> 2;
            const int tl_s     = lane & 3;
            const int s_wr_col = (warp * 4 + tl_s) ^ ((g_s & 3) << 2);
            sh.m.sh_S[0][g_s][s_wr_col] = make_int2(s_acc[0], s_acc[1]);
            sh.m.sh_S[1][g_s][s_wr_col] = make_int2(s_acc[2], s_acc[3]);
        }

        // Reuse kv0_reg/kv1_reg for direct-register 2x LDG.256 V[cur] -> overlaps Barrier #1 + Softmax!
        {
            const int g_v    = lane >> 2;
            const int tl_v   = lane & 3;
            const int d_off  = warp * 64 + g_v * 8;
            const uint32_t bf0 = sh.m.sh_blk_flat[cur][tl_v];
            const uint32_t bf1 = sh.m.sh_blk_flat[cur][tl_v + 4];
            if (bf0 != 0xFFFFFFFFu) {
                qsa_y3_ldg256_u64x4(KV_pages_k8v8 + static_cast<size_t>(bf0) * 512 + 256 + d_off, kv0_reg);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) kv0_reg[i] = 0ULL;
            }
            if (bf1 != 0xFFFFFFFFu) {
                qsa_y3_ldg256_u64x4(KV_pages_k8v8 + static_cast<size_t>(bf1) * 512 + 256 + d_off, kv1_reg);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) kv1_reg[i] = 0ULL;
            }
        }

        // Barrier #1 of 2: sh_S + async sh_ksc[cur]/sh_vsc[cur] ready
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        // 3) Online Softmax + 2-shfl u8 P*V_sc quant (folded LOG2E ex2.approx + rcp.approx, low reg pressure!)
        {
            const int    sm_h     = tid >> 4;
            const int    sm_l16   = tid & 15;
            const int    s_rd_col = sm_l16 ^ ((sm_h & 3) << 2);
            const int2   kp2      = *reinterpret_cast<const int2*>(&sh.m.sh_kpos[cur][sm_l16 * 2]);
            const float2 ksc2     = *reinterpret_cast<const float2*>(&sh.m.sh_ksc[cur][sm_l16 * 2]);
            const float2 vsc2     = *reinterpret_cast<const float2*>(&sh.m.sh_vsc[cur][sm_l16 * 2]);

            #pragma unroll 1
            for (int q = 0; q < 2; ++q) {
                const int   qpos = sh.m.sh_qpos[q];
                const float qsc  = sh.m.sh_qsc[q][sm_h];
                const int2  dd   = sh.m.sh_S[q][sm_h][s_rd_col];
                const bool  ok0  = (kp2.x >= 0) && (kp2.x <= qpos);
                const bool  ok1  = (kp2.y >= 0) && (kp2.y <= qpos);
                const float v0   = ok0 ? (static_cast<float>(dd.x) * (qsc * ksc2.x)) : -1e30f;
                const float v1   = ok1 ? (static_cast<float>(dd.y) * (qsc * ksc2.y)) : -1e30f;

                float tmax = fmaxf(v0, v1);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
                const float old_m = sh.m.sh_m[q][sm_h];
                const float new_m = fmaxf(old_m, tmax);

                const float p0 = ok0 ? qsa_h3_ex2_approx(v0 - new_m) : 0.0f;
                const float p1 = ok1 ? qsa_h3_ex2_approx(v1 - new_m) : 0.0f;

                const float pw0 = p0 * vsc2.x;
                const float pw1 = p1 * vsc2.y;
                float psum  = p0 + p1;
                float pwmax = fmaxf(pw0, pw1);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    psum  += __shfl_xor_sync(0xffffffffu, psum,  o, 16);
                    pwmax  = fmaxf(pwmax, __shfl_xor_sync(0xffffffffu, pwmax, o, 16));
                }

                const float pwmax_c = fmaxf(pwmax, 1e-20f * 255.0f);
                const float pw_sc   = pwmax_c * (1.0f / 255.0f);
                const float inv_pw  = 255.0f * qsa_h3_rcp_approx(pwmax_c);
                const uint32_t b0   = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw0 * inv_pw))));
                const uint32_t b1   = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw1 * inv_pw))));

                const uint32_t pair = b0 | (b1 << 8);
                const uint32_t nxtp = __shfl_down_sync(0xffffffffu, pair, 1, 16);
                const uint32_t pk   = pair | (nxtp << 16);
                const uint32_t hi   = __shfl_down_sync(0xffffffffu, pk, 8, 16);
                if ((sm_l16 & 9) == 0) {
                    sh.m.sh_PW2[q][sm_h][sm_l16 >> 1] = make_uint2(pk, hi);
                }
                if (sm_l16 == 0) {
                    const float alpha = (old_m > -1e20f) ? qsa_h3_ex2_approx(old_m - new_m) : 0.0f;
                    sh.m.sh_m[q][sm_h]     = new_m;
                    sh_l[q][sm_h]          = sh_l[q][sm_h] * alpha + psum;
                    sh.m.sh_alpha[q][sm_h] = alpha;
                    sh.m.sh_pwsc[q][sm_h]  = pw_sc;
                }
            }
        }

        // Prefetch tile (ti+1) metadata + async scales BEFORE Barrier #2 so sh_blk_flat[nxt] is visible to all warps!
        if (ti + 1 < n_tiles) prepare_meta(nxt, ti + 1);

        // Barrier #2 of 2: sh_PW2, sh_alpha, sh_pwsc, sh_blk_flat[nxt], sh_kpos[nxt] ready!
        __syncthreads();

        // 4) P @ V: 6x hoisted LDS.64 (vs 48x LDS.32), direct-register kv0_reg/kv1_reg (ZERO sh_V!),
        //    split q=0 then q=1 so peak regs stay <= 80 (0B spills @ 6 CTAs/SM = 24 warps/SM!)
        {
            const int g_p  = lane >> 2;
            const int tl_p = lane & 3;
            {
                const uint2  pb0 = sh.m.sh_PW2[0][g_p][tl_p];
                const float2 aq0 = *reinterpret_cast<const float2*>(&sh.m.sh_alpha[0][tl_p * 2]);
                const float2 sq0 = *reinterpret_cast<const float2*>(&sh.m.sh_pwsc[0][tl_p * 2]);
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    uint32_t va0, va1, va2, va3;
                    qsa_y3_u64_to_u32x2(kv0_reg[dt], va0, va1);
                    qsa_y3_u64_to_u32x2(kv1_reg[dt], va2, va3);
                    int dv[4] = {0, 0, 0, 0};
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+r"(dv[0]), "+r"(dv[1]), "+r"(dv[2]), "+r"(dv[3])
                        : "r"(va0), "r"(va1), "r"(va2), "r"(va3),
                          "r"(pb0.x), "r"(pb0.y));
                    o_acc[0][dt][0] = fmaf(static_cast<float>(dv[0]), sq0.x, o_acc[0][dt][0] * aq0.x);
                    o_acc[0][dt][1] = fmaf(static_cast<float>(dv[1]), sq0.y, o_acc[0][dt][1] * aq0.y);
                    o_acc[0][dt][2] = fmaf(static_cast<float>(dv[2]), sq0.x, o_acc[0][dt][2] * aq0.x);
                    o_acc[0][dt][3] = fmaf(static_cast<float>(dv[3]), sq0.y, o_acc[0][dt][3] * aq0.y);
                }
            }
            {
                const uint2  pb1 = sh.m.sh_PW2[1][g_p][tl_p];
                const float2 aq1 = *reinterpret_cast<const float2*>(&sh.m.sh_alpha[1][tl_p * 2]);
                const float2 sq1 = *reinterpret_cast<const float2*>(&sh.m.sh_pwsc[1][tl_p * 2]);
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    uint32_t va0, va1, va2, va3;
                    qsa_y3_u64_to_u32x2(kv0_reg[dt], va0, va1);
                    qsa_y3_u64_to_u32x2(kv1_reg[dt], va2, va3);
                    int dv[4] = {0, 0, 0, 0};
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+r"(dv[0]), "+r"(dv[1]), "+r"(dv[2]), "+r"(dv[3])
                        : "r"(va0), "r"(va1), "r"(va2), "r"(va3),
                          "r"(pb1.x), "r"(pb1.y));
                    o_acc[1][dt][0] = fmaf(static_cast<float>(dv[0]), sq1.x, o_acc[1][dt][0] * aq1.x);
                    o_acc[1][dt][1] = fmaf(static_cast<float>(dv[1]), sq1.y, o_acc[1][dt][1] * aq1.y);
                    o_acc[1][dt][2] = fmaf(static_cast<float>(dv[2]), sq1.x, o_acc[1][dt][2] * aq1.x);
                    o_acc[1][dt][3] = fmaf(static_cast<float>(dv[3]), sq1.y, o_acc[1][dt][3] * aq1.y);
                }
            }
            __syncwarp();
            if (ti + 1 < n_tiles) load_k_regs(nxt);
        }
    }

    // 5) Epilogue: reuse sh.sh_out[4][512] (8 KB), un-permute D!
    __syncthreads();
    const int t0       = sh_cfg[0];
    const int hkv      = sh_cfg[1];
    const int hq_grp   = sh_cfg[2];
    const int gqa      = sh_cfg[3];
    const int n_hq_grp = sh_cfg[4];
    const int hq_sub0  = hq_grp * 8;
    const int hq_cnt   = min(8, gqa - hq_sub0);
    const int hq_base  = hkv * gqa + hq_sub0;
    const int d_warp   = warp * 64;
    const int g        = lane >> 2;
    const int tl       = lane & 3;
    float* sh_out_w    = &sh.sh_out[warp][0];

    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int t_idx = t0 + q;
        if (t_idx >= T) break;

        const float inv0 = 1.0f / fmaxf(sh_l[q][tl * 2 + 0], 1e-12f);
        const float inv1 = 1.0f / fmaxf(sh_l[q][tl * 2 + 1], 1e-12f);
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d_loc = g * 8 + dt * 2;
            sh_out_w[(tl * 2 + 0) * 64 + d_loc + 0] = o_acc[q][dt][0] * inv0;
            sh_out_w[(tl * 2 + 1) * 64 + d_loc + 0] = o_acc[q][dt][1] * inv1;
            sh_out_w[(tl * 2 + 0) * 64 + d_loc + 1] = o_acc[q][dt][2] * inv0;
            sh_out_w[(tl * 2 + 1) * 64 + d_loc + 1] = o_acc[q][dt][3] * inv1;
        }
        __syncwarp();

        if constexpr (EMIT_FP8) {
            float amax = 0.0f;
            for (int h = 0; h < hq_cnt; ++h) {
                const int hq = hq_base + h;
                const int i0 = lane * 2;
                float a = sh_out_w[h * 64 + i0];
                float b = sh_out_w[h * 64 + i0 + 1];
                if (gate != nullptr) {
                    const size_t g_off = static_cast<size_t>(t_idx) * gate_row_stride + hq * D + d_warp + i0;
                    const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off);
                    const float2 gf = __bfloat1622float2(gv);
                    a *= 1.0f / (1.0f + __expf(-gf.x));
                    b *= 1.0f / (1.0f + __expf(-gf.y));
                }
                if constexpr (ROUND_BF16) {
                    const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
                    if (Y != nullptr) {
                        const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + d_warp + i0;
                        *reinterpret_cast<__nv_bfloat162*>(Y + y_off) = y2;
                    }
                    const float2 yf = __bfloat1622float2(y2);
                    a = yf.x; b = yf.y;
                } else if (Y != nullptr) {
                    const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + d_warp + i0;
                    *reinterpret_cast<__nv_bfloat162*>(Y + y_off) = __floats2bfloat162_rn(a, b);
                }
                sh_out_w[h * 64 + i0]     = a;
                sh_out_w[h * 64 + i0 + 1] = b;
                amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            if (lane == 0) sh_amax_w[warp] = amax;
            __syncthreads();
            const float block_amax = fmaxf(fmaxf(sh_amax_w[0], sh_amax_w[1]), fmaxf(sh_amax_w[2], sh_amax_w[3]));
            const float sc     = fmaxf(block_amax / act_max, 1e-12f);
            const float inv_sc = 1.0f / sc;
            if (tid == 0 && fp8_sc_out != nullptr) {
                fp8_sc_out[(static_cast<size_t>(t_idx) * Hkv + hkv) * n_hq_grp + hq_grp] = sc;
            }
            if (fp8_out != nullptr) {
                for (int h = 0; h < hq_cnt; ++h) {
                    const int hq = hq_base + h;
                    const int i0 = lane * 2;
                    const float a = sh_out_w[h * 64 + i0]     * inv_sc;
                    const float b = sh_out_w[h * 64 + i0 + 1] * inv_sc;
                    const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + d_warp + i0;
                    *reinterpret_cast<uint16_t*>(fp8_out + y_off) = qsa_f32x2_to_e4m3x2_u16(a, b);
                }
            }
            __syncthreads();
        } else {
            for (int h = 0; h < hq_cnt; ++h) {
                const int hq = hq_base + h;
                const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + d_warp;
                const size_t g_off = static_cast<size_t>(t_idx) * gate_row_stride + hq * D + d_warp;
                if constexpr (EMIT_MXF4_1T) {
                    const int i0 = lane * 2;
                    float a = sh_out_w[h * 64 + i0];
                    float b = sh_out_w[h * 64 + i0 + 1];
                    if (gate != nullptr) {
                        const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off + i0);
                        const float2 gf = __bfloat1622float2(gv);
                        a *= 1.0f / (1.0f + __expf(-gf.x));
                        b *= 1.0f / (1.0f + __expf(-gf.y));
                    }
                    if constexpr (ROUND_BF16) {
                        const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
                        if (Y != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y + y_off + i0) = y2;
                        const float2 yf = __bfloat1622float2(y2);
                        a = yf.x; b = yf.y;
                    } else if (Y != nullptr) {
                        *reinterpret_cast<__nv_bfloat162*>(Y + y_off + i0) = __floats2bfloat162_rn(a, b);
                    }
                    const size_t gid = (static_cast<size_t>(t_idx) * Hq + hq) * (D >> 4)
                                     + static_cast<size_t>(d_warp >> 4) + static_cast<size_t>(lane >> 3);
                    qsa_emit_mxf4_g16_lane8(a, b, lane & 7, gid, X_mxf4_q4, X_mxf4_s1);
                } else if constexpr (!FUSE_H64_ROT) {
                    const int i0 = lane * 2;
                    float a = sh_out_w[h * 64 + i0];
                    float b = sh_out_w[h * 64 + i0 + 1];
                    if (gate != nullptr) {
                        const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off + i0);
                        const float2 gf = __bfloat1622float2(gv);
                        a *= 1.0f / (1.0f + __expf(-gf.x));
                        b *= 1.0f / (1.0f + __expf(-gf.y));
                    }
                    *reinterpret_cast<__nv_bfloat162*>(Y + y_off + i0) = __floats2bfloat162_rn(a, b);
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
                    float t_a = a + b, t_b = a - b;
                    a = t_a; b = t_b;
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
}

template <
    int D = 256,
    bool FUSE_H64_ROT = true,
    bool EMIT_MXF4_1T = false,
    bool ROUND_BF16 = true
>
inline void launch_qsa_flash_sparse_k8v8_shared_idx(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k8v8,
    const float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const int32_t* sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* gate,
    int gate_row_stride,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv, float scale,
    int idx_group = 2,
    cudaStream_t stream = nullptr,
    const int32_t* blk_phys_slots = nullptr,
    uint32_t* X_mxf4_q4 = nullptr,
    uint8_t*  X_mxf4_s1 = nullptr,
    uint8_t*  fp8_out = nullptr,
    float*    fp8_sc_out = nullptr,
    float     act_max = 7.0f
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    const int gqa = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) / 8;
    const bool emit_fp8 = (!FUSE_H64_ROT && !EMIT_MXF4_1T && fp8_out != nullptr && fp8_sc_out != nullptr);

    if constexpr (D == 256) {
        if (optc_qsa_prefill_g2() && (idx_group == 2 || idx_group == 4)) {
            if (optc_qsa_sparse_h3() && idx_group == 4) {
                {
                    const int n_t = (T + 3) / 4;
                    dim3 grid(n_t * n_hq_grp, Hkv, 1);
                    if (emit_fp8) {
                        qsa_flash_sparse_k8v8_h3_g4_kernel<256, false, false, ROUND_BF16, true><<<grid, 256, 0, stream>>>(
                            Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
                            sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                            T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1,
                            fp8_out, fp8_sc_out, act_max);
                    } else {
                        qsa_flash_sparse_k8v8_h3_g4_kernel<256, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, false><<<grid, 256, 0, stream>>>(
                            Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
                            sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                            T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
                    }
                    return;
                }
                const int n_t = (T + 1) / 2;
                dim3 grid(n_t * n_hq_grp, Hkv, 1);
                if (emit_fp8) {
                    qsa_flash_sparse_k8v8_h3_g2_kernel<256, false, false, ROUND_BF16, true><<<grid, 256, 0, stream>>>(
                        Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
                        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                        T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1,
                        fp8_out, fp8_sc_out, act_max);
                } else {
                    qsa_flash_sparse_k8v8_h3_g2_kernel<256, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, false><<<grid, 256, 0, stream>>>(
                        Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
                        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                        T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
                }
                return;
            }
            if (idx_group == 4) {
                dim3 grid((T + 3) / 4, Hkv, n_hq_grp);
                if (emit_fp8) {
                    qsa_flash_sparse_k8v8_g2_4cta_kernel<4, 256, false, false, ROUND_BF16, true><<<grid, 128, 0, stream>>>(
                        Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
                        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                        T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1,
                        fp8_out, fp8_sc_out, act_max);
                } else {
                    qsa_flash_sparse_k8v8_g2_4cta_kernel<4, 256, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, false><<<grid, 128, 0, stream>>>(
                        Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
                        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                        T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
                }
                return;
            }
            if (optc_qsa_prefill_y3()) {
                const int n_t = (T + 1) / 2;
                dim3 grid(n_t * n_hq_grp, Hkv, 1);
                if (emit_fp8) {
                    qsa_flash_sparse_k8v8_y3_g2_kernel<256, false, false, ROUND_BF16, true><<<grid, 128, 0, stream>>>(
                        Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
                        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                        T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1,
                        fp8_out, fp8_sc_out, act_max);
                } else {
                    qsa_flash_sparse_k8v8_y3_g2_kernel<256, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, false><<<grid, 128, 0, stream>>>(
                        Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
                        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                        T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
                }
                return;
            }
            dim3 grid((T + 1) / 2, Hkv, n_hq_grp);
            if (emit_fp8) {
                qsa_flash_sparse_k8v8_g2_4cta_kernel<2, 256, false, false, ROUND_BF16, true><<<grid, 128, 0, stream>>>(
                    Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
                    sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                    T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1,
                    fp8_out, fp8_sc_out, act_max);
            } else {
                qsa_flash_sparse_k8v8_g2_4cta_kernel<2, 256, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, false><<<grid, 128, 0, stream>>>(
                    Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
                    sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                    T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
            }
            return;
        }
    }

    // Fallback: S=1 4-CTA/SM kernel (`OPTC_QSA_PREFILL_G2=0` or `idx_group == 1`)
    dim3 grid(T, Hkv, n_hq_grp);
    qsa_flash_sparse_k8v8_s1_4cta_kernel<D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16><<<grid, 128, 0, stream>>>(
        Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
        T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
}

} // namespace optc::kernels
