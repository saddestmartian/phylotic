#pragma once
// Wave 6D — `M3-SoloSpec-MoE` CUDA Engine Adapter (`solospec_m3.hpp`)
// Self-contained loader, synthetic initializer, zero-spill Blackwell sm_120a Fused Row-Selective BF16 LoRA GEMM
// (fused QSA `q+k+v`, fused GDN `qkv+z+a+b`, inline WHT-64 `out_proj`/`o_proj`, 128-CTA high-occupancy Stage 2),
// `[MASK]` + `pos_embed[16]` + Soft-Carry Top-8 embedding mixer, GPU Top-20 / Soft-Carry extractor,
// and `OnePassLiteTreeHead` scorer + best-first Tree-16 builder!
//
// Binary format compatibility: matches `tools/optc-train/train_solospec_m1_colab.py:export_solospec_optc_lora`
// byte-for-byte (`OPTCLORA` v1, 64-byte aligned tensors + JSON metadata):
//   - `solospec.mask_embed`: [H]
//   - `solospec.pos_embed`:  [block_size, H]
//   - QSA per-layer LoRA:    `q_proj` (deinterleaved at load time -> [Q_all, Gate_all] matching pack_optc.py!),
//                            `k_proj`, `v_proj`, `o_proj`
//   - GDN per-layer LoRA:    BOTH split HF (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`)
//                            AND fused (`in_proj_qkvz`, `in_proj_ba`, `out_proj`) layouts!
//   - Optional `litetree.*`: full `OnePassLiteTreeHead` weights (18 FP32 tensors).

#include "optc/model_shape.hpp"
#include "optc/tree_verify_plan.hpp"
#include "ptx_cache_hints.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace optc {

// ============================================================================
// 1. Binary Container Structures (`OPTCLORA` v1, exact match to Python struct)
// ============================================================================

static constexpr char     kOptcLoraMagic[8] = {'O', 'P', 'T', 'C', 'L', 'O', 'R', 'A'};
static constexpr uint32_t kOptcLoraVersion  = 1u;
static constexpr int      kSoloSpecMaxBlock = 32;
static constexpr int      kSoloSpecMaxCarry = 8;
static constexpr int      kSoloSpecMaxTopK  = 20;
static constexpr int      kSoloSpecTopKMaxBlocks = 680; // Wave 9C Cut #5a: covers LM-Head 680 persistent CTAs!

#ifndef OPTC_USE_W8C2_LORA_TAIL_HELPER_DEFINED
#define OPTC_USE_W8C2_LORA_TAIL_HELPER_DEFINED
inline bool optc_use_w8c2_lora_tail() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_USE_W8C2_LORA_TAIL");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w8c2_lora() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w8c2_lora_tail()) return false;
        const char* v = std::getenv("OPTC_W8C2_LORA");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w8c2_tail() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w8c2_lora_tail()) return false;
        const char* v = std::getenv("OPTC_W8C2_TAIL");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
#endif

#ifndef OPTC_USE_W9C_LORA_TAIL_HELPER_DEFINED
#define OPTC_USE_W9C_LORA_TAIL_HELPER_DEFINED
inline bool optc_use_w9c_lora_tail() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_USE_W9C_LORA_TAIL");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w9c_lora() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w9c_lora_tail()) return false;
        const char* v = std::getenv("OPTC_W9C_LORA");
        if (!v || !*v) return false;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w9c_lm_topk() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w9c_lora_tail()) return false;
        const char* v = std::getenv("OPTC_W9C_LM_TOPK");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w9c_litetree() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w9c_lora_tail()) return false;
        const char* v = std::getenv("OPTC_W9C_LITETREE");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w9c_gdn_norm() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w9c_lora_tail()) return false;
        const char* v = std::getenv("OPTC_W9C_GDN_NORM");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
#endif

#ifndef OPTC_USE_W10A_FAST_2P_HELPER_DEFINED
#define OPTC_USE_W10A_FAST_2P_HELPER_DEFINED
inline bool optc_use_w10a_fast_2p() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_USE_W10A_FAST_2P");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
#endif

#pragma pack(push, 1)
struct OptcLoraFileHeader {
    char     magic[8];
    uint32_t version;
    uint32_t num_tensors;
    uint64_t dir_off;
    uint64_t data_off;
    uint64_t meta_off;
    uint64_t meta_bytes;
    uint64_t total_bytes;
};

struct OptcLoraFileEntry {
    char     name[128];
    uint8_t  dtype_code; // 0=fp32, 1=bf16, 2=fp16
    uint8_t  ndim;
    uint16_t reserved;
    uint32_t shape[4];
    uint64_t offset;
    uint64_t nbytes;
};
#pragma pack(pop)

static_assert(sizeof(OptcLoraFileHeader) == 56, "OptcLoraFileHeader must be 56 bytes (<8sIIQQQQQ)");
static_assert(sizeof(OptcLoraFileEntry) == 164, "OptcLoraFileEntry must be 164 bytes (<128sBBH4IQQ)");

// Device-side carry metadata uploaded via 1 small pinned async H2D before CUDA-graphed One-Pass forward!
struct alignas(16) SoloSpecCarryDeviceMeta {
    int32_t carry_k;                                      // 0 = pure [MASK]+pos_embed; 1..8 = soft-carry top-K
    int32_t block_d;                                      // active draft rows B_d (<= kSoloSpecMaxBlock)
    int32_t pad0;
    int32_t pad1;
    int32_t carry_ids[kSoloSpecMaxBlock * kSoloSpecMaxCarry];
    float   carry_probs[kSoloSpecMaxBlock * kSoloSpecMaxCarry];
};

// Compact pinned/mapped host output written directly by `solospec_gpu_build_tree16_kernel`!
struct alignas(16) SoloSpecGpuTreeOut {
    int32_t bonus_a;                         // d_out_tokens[0] (after_bonus mode) or root_tok (shifted_root mode)
    int32_t size;                            // tree size (1..kTreeVerifyMaxNodes)
    int32_t bonus_slot;                      // rank of bonus_a in row 0 (0..K) for after_bonus, or K for shifted_root
    int32_t pad0;
    int32_t token_ids[kTreeVerifyMaxNodes];  // [32]
    int32_t parent_idx[kTreeVerifyMaxNodes]; // [32]
    int32_t depth[kTreeVerifyMaxNodes];      // [32]
};

// Wave 8C2: 16-byte dynamic post-commit parameters read by captured `LiteTree + Tree16` CUDA Graph!
struct alignas(16) SoloSpecPostCommitParams {
    int32_t row_offset; // committed shift
    int32_t live_rows;  // active draft rows (e.g. B_d - committed)
    int32_t root_tok;   // bonus token ID
    int32_t src_rows;   // B_d (e.g. 15)
};

// Wave 9C Cut #5b: Compact pinned/mapped output written by 1-warp GPU Greedy Tree-Verify kernel!
struct alignas(16) SoloSpecGpuGreedyVerifyOut {
    int32_t n_accept;
    int32_t n_commit;
    int32_t bonus_token;
    int32_t live_rows;
    int32_t win_path[kTreeVerifyMaxNodes];
    int32_t emitted_tokens[kTreeVerifyMaxNodes];
};

// ============================================================================
// 2. Zero-Spill Blackwell sm_120a CUDA Kernels for M3-SoloSpec-MoE
// ============================================================================

namespace solospec_kernels {

// Streaming L2::evict_first 16-byte global load for one-shot LoRA weights (preserves L2 residency for X & KV!)
__device__ __forceinline__ uint4 solospec_ldg_stream_u4(const void* ptr, uint64_t pol) {
    return optc::kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(ptr), pol);
}

__device__ __forceinline__ int8_t solospec_quant_s8(float v, float inv) {
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ uint32_t solospec_pack_s8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(a)))
         | (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ uint32_t solospec_f32_to_tf32(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
#else
    uint32_t r = 0u;
    memcpy(&r, &v, 4);
    return r & 0xFFFFE000u;
#endif
}

// 2a) Draft-Row-Only Embedding Injection (`[MASK] + pos_embed` OR Soft-Carry Top-K mix) into 4-Stream HC `dX[T_tot, 4, H]`!
//     STRICTLY writes rows `T_ver .. T_ver + B_d - 1` ONLY -> verifier rows `0 .. T_ver - 1` are NEVER touched!
__global__ __launch_bounds__(256, 4)
void solospec_inject_draft_embed_hc4_kernel(
    const __nv_bfloat16* __restrict__ embed_w,      // [V, H] BF16 (frozen target embedding table)
    const __nv_bfloat16* __restrict__ mask_embed,   // [H]    BF16
    const __nv_bfloat16* __restrict__ pos_embed,    // [max_B_d, H] BF16
    const SoloSpecCarryDeviceMeta* __restrict__ meta,
    __nv_bfloat16* __restrict__ X_hc4,              // [T_tot, 4, H] BF16 (modified ONLY on rows T_ver..T_ver+B_d-1!)
    int T_ver,
    int B_d,
    int H,
    int V,
    int pos_rows
) {
    const int d = static_cast<int>(blockIdx.x); // 0 .. B_d - 1
    if (d >= B_d) return;
    const int t       = T_ver + d;
    const int pos_row = (d < pos_rows) ? d : (pos_rows - 1);
    const int carry_k = (meta != nullptr) ? meta->carry_k : 0;
    const int k_eff   = (carry_k > kSoloSpecMaxCarry) ? kSoloSpecMaxCarry : carry_k;

    const __nv_bfloat16* pos_ptr = pos_embed + static_cast<size_t>(pos_row) * H;

    if (k_eff <= 0) {
        for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
            const float v = __bfloat162float(mask_embed[i]) + __bfloat162float(pos_ptr[i]);
            const __nv_bfloat16 bf = __float2bfloat16(v);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                X_hc4[(static_cast<size_t>(t) * 4 + s) * H + i] = bf;
            }
        }
        return;
    }

    // Soft-carry Top-K embedding mix: sum_k p_k * E[id_k] + clamp(1 - sum_k p_k, 0, 1) * mask_embed + pos_embed[d]
    const int32_t* ids_row = meta->carry_ids   + static_cast<size_t>(d) * kSoloSpecMaxCarry;
    const float*   prb_row = meta->carry_probs + static_cast<size_t>(d) * kSoloSpecMaxCarry;

    float sum_p = 0.0f;
    for (int k = 0; k < k_eff; ++k) {
        const float pk = fminf(fmaxf(prb_row[k], 0.0f), 1.0f);
        sum_p += pk;
    }
    const float rem = fminf(fmaxf(1.0f - sum_p, 0.0f), 1.0f);

    for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
        float acc = rem * __bfloat162float(mask_embed[i]) + __bfloat162float(pos_ptr[i]);
        for (int k = 0; k < k_eff; ++k) {
            const float pk = fminf(fmaxf(prb_row[k], 0.0f), 1.0f);
            if (pk > 0.0f) {
                int tid_k = ids_row[k];
                if (tid_k < 0) tid_k = 0;
                if (tid_k >= V) tid_k = V - 1;
                acc = fmaf(pk, __bfloat162float(embed_w[static_cast<size_t>(tid_k) * H + i]), acc);
            }
        }
        const __nv_bfloat16 bf = __float2bfloat16(acc);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            X_hc4[(static_cast<size_t>(t) * 4 + s) * H + i] = bf;
        }
    }
}

// 2b) Draft-Row-Only Inverse WHT-64 Fallback (only used if arbitrary non-TC fallback rank is hit on H64-INT6!)
__global__ __launch_bounds__(128, 8)
void solospec_fp16_wht64_inv_rows_to_bf16_kernel(
    const __half* __restrict__ src_fp16,
    __nv_bfloat16* __restrict__ dst_bf16,
    int total_elems
) {
    const int blk  = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int i0   = blk * 64 + lane * 2;
    if (i0 + 1 >= total_elems) return;

    const __half2 h2 = *reinterpret_cast<const __half2*>(src_fp16 + i0);
    const float2  f2 = __half22float2(h2);
    float r0 = f2.x + f2.y;
    float r1 = f2.x - f2.y;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, r0, mask);
        const float ob = __shfl_xor_sync(0xffffffffu, r1, mask);
        const bool  hi = (lane & mask) != 0;
        r0 = hi ? (oa - r0) : (r0 + oa);
        r1 = hi ? (ob - r1) : (r1 + ob);
    }
    *reinterpret_cast<__nv_bfloat162*>(dst_bf16 + i0) = __floats2bfloat162_rn(r0 * 0.125f, r1 * 0.125f);
}

// 2c) Blazing-Fast Zero-Spill Blackwell Tensor-Core LoRA Stage 1 (with optional INLINE Inverse WHT-64 for H64-INT6!):
//     Computes `H_part[sk, m, r] = sum_{k in chunk(sk)} X[m, k] * A[r, k]` across arbitrary fused `R_tot`
//     (e.g., `R_tot=256` for fused GDN `qkv+z+a+b`, `R_tot=192` for fused QSA `q+k+v`, `R_tot=64` for `out_proj`/`o_proj`!).
//     When `INPUT_H64_FP16 == true`: reads H64-rotated `__half` directly and runs warp-level 64-pt inverse WHT-64
//     into SMEM BF16 -> ELIMINATES 40 separate WHT-64 launches and 40 global scratch roundtrips!
//     Grid: dim3(R_tot / 8, SK, (T_dr + 15) / 16), Block: 128 threads (4 warps), BK=128, 0 atomics, 0 spills!
template <bool INPUT_H64_FP16 = false>
__global__ __launch_bounds__(128, 4)
void solospec_lora_stage1_tc_kernel(
    const __nv_bfloat16* __restrict__ X,      // [*, K] BF16 (or H64-rotated __half when INPUT_H64_FP16==true)
    const __nv_bfloat16* __restrict__ A,      // [R_tot, K] BF16
    float* __restrict__ H_part,               // [SK, T_dr, R_tot] FP32
    int T_dr,
    int K,
    int R_tot,
    int SK
) {
    const int r_base = static_cast<int>(blockIdx.x) * 8;
    const int sk     = static_cast<int>(blockIdx.y);
    const int m_base = static_cast<int>(blockIdx.z) * 16;
    if (r_base >= R_tot || m_base >= T_dr) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int tl   = lane & 3;  // 0..3

    const int n_k_tot = K >> 7; // K / 128
    const int k_beg   = (sk * n_k_tot) / SK;
    const int k_end   = ((sk + 1) * n_k_tot) / SK;

    union alignas(16) ShS1 {
        struct {
            __nv_bfloat16 x[16][128]; // 4 KB
            __nv_bfloat16 a[8][128];  // 2 KB
        } k;
        float red[4][16][9];          // 2.3 KB (stride 9 -> 0 bank conflicts!)
    };
    __shared__ alignas(16) ShS1 sh;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int ld_r = tid >> 4;       // 0..7
    const int ld_c = (tid & 15) * 8; // 0, 8, .., 120
    const uint64_t l2_pol = optc::kernels::optc_l2_evict_first_policy();

    for (int ki = k_beg; ki < k_end; ++ki) {
        const int k0 = ki * 128;

        // Load A[8, 128] via streaming L2::evict_first 16B loads (100% coalesced!)
        const int rg = r_base + ld_r;
        if (rg < R_tot) {
            *reinterpret_cast<uint4*>(&sh.k.a[ld_r][ld_c]) =
                solospec_ldg_stream_u4(A + static_cast<size_t>(rg) * K + k0 + ld_c, l2_pol);
        } else {
            *reinterpret_cast<uint4*>(&sh.k.a[ld_r][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
        }

        // Load X[16, 128] (either direct coalesced BF16 or inline warp-level inverse WHT-64 from __half!)
        if constexpr (!INPUT_H64_FP16) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int mr = p * 8 + ld_r;
                const int mg = m_base + mr;
                if (mg < T_dr) {
                    *reinterpret_cast<uint4*>(&sh.k.x[mr][ld_c]) =
                        *reinterpret_cast<const uint4*>(X + static_cast<size_t>(mg) * K + k0 + ld_c);
                } else {
                    *reinterpret_cast<uint4*>(&sh.k.x[mr][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const __half* Xh = reinterpret_cast<const __half*>(X);
            // 32 blocks of 64 elements (16 rows x 2 halves); 4 warps -> 8 blocks/warp, 1 warp/block!
            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) {
                const int blk = warp + bi * 4; // 0..31
                const int mr  = blk >> 1;      // 0..15
                const int h64 = (blk & 1) * 64;
                const int mg  = m_base + mr;
                __nv_bfloat162 out_bf2;
                if (mg < T_dr) {
                    const __half2 h2 = *reinterpret_cast<const __half2*>(Xh + static_cast<size_t>(mg) * K + k0 + h64 + lane * 2);
                    const float2  f2 = __half22float2(h2);
                    float r0 = f2.x + f2.y;
                    float r1 = f2.x - f2.y;
                    #pragma unroll
                    for (int mask = 1; mask <= 16; mask <<= 1) {
                        const float oa = __shfl_xor_sync(0xffffffffu, r0, mask);
                        const float ob = __shfl_xor_sync(0xffffffffu, r1, mask);
                        const bool  hi = (lane & mask) != 0;
                        r0 = hi ? (oa - r0) : (r0 + oa);
                        r1 = hi ? (ob - r1) : (r1 + ob);
                    }
                    out_bf2 = __floats2bfloat162_rn(r0 * 0.125f, r1 * 0.125f);
                } else {
                    out_bf2 = __floats2bfloat162_rn(0.0f, 0.0f);
                }
                *reinterpret_cast<__nv_bfloat162*>(&sh.k.x[mr][h64 + lane * 2]) = out_bf2;
            }
        }
        __syncthreads();

        // Each warp owns 32 K = 2 x k16 MMAs: D[16, 8] += X[16, 16] @ A[8, 16]^T
        const int wk = warp * 32;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int kc = wk + ks;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g][kc + tl * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g + 8][kc + tl * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g][kc + 8 + tl * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g + 8][kc + 8 + tl * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.a[g][kc + tl * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.a[g][kc + 8 + tl * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
        __syncthreads();
    }

    sh.red[warp][g][tl * 2 + 0]     = d0;
    sh.red[warp][g][tl * 2 + 1]     = d1;
    sh.red[warp][g + 8][tl * 2 + 0] = d2;
    sh.red[warp][g + 8][tl * 2 + 1] = d3;
    __syncthreads();

    // Coalesced write of 16 * 8 = 128 outputs (1 output per thread!)
    const int mr = tid >> 3; // 0..15
    const int rl = tid & 7;  // 0..7
    const int mg = m_base + mr;
    const int rg = r_base + rl;
    if (mg < T_dr && rg < R_tot) {
        const float sum = (sh.red[0][mr][rl] + sh.red[1][mr][rl])
                        + (sh.red[2][mr][rl] + sh.red[3][mr][rl]);
        H_part[(static_cast<size_t>(sk) * T_dr + mg) * R_tot + rg] = sum;
    }
}

// 2d) Blazing-Fast Zero-Spill Blackwell Tensor-Core LoRA Stage 2 (Supports 1, 2, or 3 Fused Output Segments!):
//     - `WARPS == 4` (BN=32, 128 threads): used for wide fused `GDN qkv+z` (N=12288 -> 384 CTAs) and `QSA q+k+v` (N=9216 -> 288 CTAs)!
//     - `WARPS == 2` (BN=16, 64 threads):  used for `out_proj`/`o_proj` (N=2048 -> 128 CTAs, 2x higher SM utilization on 170 SMs)!
//     Each CTA lies strictly inside ONE segment (n0, n1 are multiples of BN) -> ZERO warp divergence, 0 spills!
template <int WARPS = 4>
__global__ __launch_bounds__(WARPS * 32, 4)
void solospec_lora_stage2_multi_tc_kernel(
    const float* __restrict__ H_part,         // [SK, T_dr, R_tot] FP32
    const __nv_bfloat16* __restrict__ B_cat,  // [n0 + n1 + n2, R] BF16 (packed contiguously!)
    __nv_bfloat16* __restrict__ Y0, int ld0, int n0, int r_off0,
    __nv_bfloat16* __restrict__ Y1, int ld1, int n1, int r_off1,
    __nv_bfloat16* __restrict__ Y2, int ld2, int n2, int r_off2,
    int T_dr,
    int R,
    int R_tot,
    int SK,
    float scale
) {
    static_assert(WARPS == 2 || WARPS == 4, "solospec_lora_stage2_multi_tc_kernel supports WARPS in {2, 4}");
    constexpr int BN      = WARPS * 8;
    constexpr int THREADS = WARPS * 32;

    const int n_cta  = static_cast<int>(blockIdx.x) * BN;
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    const int n_all  = n0 + n1 + n2;
    if (n_cta >= n_all || m_base >= T_dr) return;

    int            seg_r_off   = r_off0;
    __nv_bfloat16* Y_seg       = Y0;
    int            ld_seg      = ld0;
    int            n_local     = n_cta;
    int            n_seg_limit = n0;
    if (n_cta >= n0 + n1) {
        seg_r_off   = r_off2;
        Y_seg       = Y2;
        ld_seg      = ld2;
        n_local     = n_cta - (n0 + n1);
        n_seg_limit = n2;
    } else if (n_cta >= n0) {
        seg_r_off   = r_off1;
        Y_seg       = Y1;
        ld_seg      = ld1;
        n_local     = n_cta - n0;
        n_seg_limit = n1;
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    const int n_warp_cat = n_cta   + warp * 8;
    const int n_warp_loc = n_local + warp * 8;

    __shared__ alignas(16) __nv_bfloat16 sh_H[16][64];        // 2 KB
    __shared__ alignas(16) __nv_bfloat16 sh_B[WARPS][8][64];  // 2 KB (W=2) or 4 KB (W=4)

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint64_t l2_pol = optc::kernels::optc_l2_evict_first_policy();

    for (int r0 = 0; r0 < R; r0 += 64) {
        const int r_blk = (R - r0 < 64) ? (R - r0) : 64;

        // 1) Cooperatively reduce H_part[0..SK-1, m_base..m_base+15, seg_r_off + r0..+63] -> sh_H[16][64] (pre-scaled!)
        for (int idx = tid; idx < 16 * 64; idx += THREADS) {
            const int mr = idx >> 6;
            const int rc = idx & 63;
            const int mg = m_base + mr;
            if (mg < T_dr && rc < r_blk) {
                float acc = 0.0f;
                const size_t base_col = static_cast<size_t>(seg_r_off + r0 + rc);
                for (int sk = 0; sk < SK; ++sk) {
                    acc += H_part[(static_cast<size_t>(sk) * T_dr + mg) * R_tot + base_col];
                }
                sh_H[mr][rc] = __float2bfloat16(acc * scale);
            } else {
                sh_H[mr][rc] = __float2bfloat16(0.0f);
            }
        }

        // 2) Each warp loads B_cat[n_warp_cat..+7, r0..+63] -> sh_B[warp][8][64] via streaming L2::evict_first loads!
        if (r_blk == 64 && (R & 7) == 0) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int nr = (lane >> 3) + p * 4;
                const int rc = (lane & 7) * 8;
                const int ng = n_warp_cat + nr;
                if (ng < n_all) {
                    *reinterpret_cast<uint4*>(&sh_B[warp][nr][rc]) =
                        solospec_ldg_stream_u4(B_cat + static_cast<size_t>(ng) * R + r0 + rc, l2_pol);
                } else {
                    *reinterpret_cast<uint4*>(&sh_B[warp][nr][rc]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            for (int idx = lane; idx < 8 * 64; idx += 32) {
                const int nr = idx >> 6;
                const int rc = idx & 63;
                const int ng = n_warp_cat + nr;
                sh_B[warp][nr][rc] = (ng < n_all && rc < r_blk)
                    ? B_cat[static_cast<size_t>(ng) * R + (r0 + rc)]
                    : __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        // 3) 4 x m16n8k16 MMAs: D[16, 8] += sh_H[16, 16] @ sh_B[warp][8, 16]^T
        for (int ks = 0; ks < r_blk; ks += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_H[g][ks + tl * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_H[g + 8][ks + tl * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_H[g][ks + 8 + tl * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_H[g + 8][ks + 8 + tl * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_B[warp][g][ks + tl * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_B[warp][g][ks + 8 + tl * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
        __syncthreads();
    }

    // 4) Vectorized BF16x2 in-place add to Y_seg[m_base + g, n_warp_loc + tl*2..+1]
    const int nc = n_warp_loc + tl * 2;
    if (nc + 1 < n_seg_limit) {
        const int mg0 = m_base + g;
        if (mg0 < T_dr) {
            __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(Y_seg + static_cast<size_t>(mg0) * ld_seg + nc);
            const float2 prev  = __bfloat1622float2(*yp);
            *yp = __floats2bfloat162_rn(prev.x + d0, prev.y + d1);
        }
        const int mg1 = m_base + g + 8;
        if (mg1 < T_dr) {
            __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(Y_seg + static_cast<size_t>(mg1) * ld_seg + nc);
            const float2 prev  = __bfloat1622float2(*yp);
            *yp = __floats2bfloat162_rn(prev.x + d2, prev.y + d3);
        }
    }
}

// ============================================================================
// 2d-w8c2) Wave 8C2 Zero-Spill Per-Row INT8 Blackwell IMMA (`m16n8k32.s32.s8.s8.s32`) LoRA Kernels:
//   - Halves LoRA HBM (`r=64: 130->65 MB`, `r=128: 260->130 MB`), doubles TC K-width (k16->k32)!
//   - Stage 1 (`BK=256`, per-256-group dynamic X quant + optional inline inverse WHT-64!) runs on `st_lora`
//     overlapped with base Dense GEMM!
//   - `solospec_lora_reduce_quant_h_kernel` reduces `H_part` ONCE on `st_lora` -> `H_f32` (for GDN a/b) +
//     per-segment-per-row `H_i8` & `H_sc` (pre-scaled by `lora_scale`), eliminating Stage-2 SK=16 loops!
//   - Stage 2 (`WARPS=1` 256-CTA for `N<=2048`; `WARPS=4` 288-384 CTA for `N>2048`) uses register-prefetched
//     `ldg_stream_u4` + 0-bank-conflict SMEM + `m16n8k32` INT8 IMMA!
// ============================================================================
template <bool INPUT_H64_FP16 = false, bool FUSE_TURNSTILE_QUANT = false>
__global__ __launch_bounds__(128, 4)
void solospec_lora_stage1_i8_tc_kernel(
    const __nv_bfloat16* __restrict__ X,      // [*, K] BF16 (or H64-rotated __half when INPUT_H64_FP16==true)
    const int8_t*        __restrict__ A_i8,   // [R_tot, K] INT8
    const float*         __restrict__ A_sc,   // [R_tot] FP32 per-row weight scale
    float*               __restrict__ H_part, // [SK, T_dr, R_tot] FP32
    int T_dr,
    int K,
    int R_tot,
    int SK,
    int       R_seg  = 0,
    float     scale  = 1.0f,
    uint32_t* __restrict__ d_done = nullptr,
    float*    __restrict__ H_f32  = nullptr,
    int8_t*   __restrict__ H_i8   = nullptr,
    float*    __restrict__ H_sc   = nullptr
) {
    const int r_base = static_cast<int>(blockIdx.x) * 8;
    const int sk     = static_cast<int>(blockIdx.y);
    const int m_base = static_cast<int>(blockIdx.z) * 16;
    if (r_base >= R_tot || m_base >= T_dr) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int tl   = lane & 3;  // 0..3

    const int n_k_tot = K >> 8; // K / 256
    const int k_beg   = (sk * n_k_tot) / SK;
    const int k_end   = ((sk + 1) * n_k_tot) / SK;

    union alignas(16) ShS1I8 {
        struct {
            int8_t x[16][272]; // 4,352 B (stride 272 -> 16B aligned, 0 bank conflicts!)
            int8_t a[8][272];  // 2,176 B
            float  xsc[16];    //    64 B
        } k;
        float red[4][16][9];   // 2,304 B
    };
    __shared__ alignas(16) ShS1I8 sh;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int ld_r = tid >> 4;        // 0..7
    const int ld_c = (tid & 15) * 16; // 0, 16, .., 240
    const uint64_t l2_pol = optc::kernels::optc_l2_evict_first_policy();

    for (int ki = k_beg; ki < k_end; ++ki) {
        const int k0 = ki * 256;

        // 1) Coalesced L2::evict_first 16B load of A_i8[8, 256] (1 uint4 / thread!)
        const int rg = r_base + ld_r;
        if (rg < R_tot) {
            *reinterpret_cast<uint4*>(&sh.k.a[ld_r][ld_c]) =
                solospec_ldg_stream_u4(A_i8 + static_cast<size_t>(rg) * K + k0 + ld_c, l2_pol);
        } else {
            *reinterpret_cast<uint4*>(&sh.k.a[ld_r][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
        }

        // 2) Load & per-256-group dynamic INT8 quantize X[16, 256] (4 rows / warp!)
        if constexpr (!INPUT_H64_FP16) {
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int mr = warp * 4 + ri;
                const int mg = m_base + mr;
                if (mg < T_dr) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(mg) * K + k0 + lane * 8);
                    const auto* bv  = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 f0 = __bfloat1622float2(bv[0]);
                    const float2 f1 = __bfloat1622float2(bv[1]);
                    const float2 f2 = __bfloat1622float2(bv[2]);
                    const float2 f3 = __bfloat1622float2(bv[3]);
                    float amax = fmaxf(
                        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    const float xsc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                    if (lane == 0) sh.k.xsc[mr] = xsc;
                    const uint32_t w0 = solospec_pack_s8x4(
                        solospec_quant_s8(f0.x, inv), solospec_quant_s8(f0.y, inv),
                        solospec_quant_s8(f1.x, inv), solospec_quant_s8(f1.y, inv));
                    const uint32_t w1 = solospec_pack_s8x4(
                        solospec_quant_s8(f2.x, inv), solospec_quant_s8(f2.y, inv),
                        solospec_quant_s8(f3.x, inv), solospec_quant_s8(f3.y, inv));
                    *reinterpret_cast<uint2*>(&sh.k.x[mr][lane * 8]) = make_uint2(w0, w1);
                } else {
                    if (lane == 0) sh.k.xsc[mr] = 0.0f;
                    *reinterpret_cast<uint2*>(&sh.k.x[mr][lane * 8]) = make_uint2(0u, 0u);
                }
            }
        } else {
            const __half* Xh = reinterpret_cast<const __half*>(X);
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int mr = warp * 4 + ri;
                const int mg = m_base + mr;
                if (mg < T_dr) {
                    float w0[4], w1[4];
                    float amax = 0.0f;
                    #pragma unroll
                    for (int b64 = 0; b64 < 4; ++b64) {
                        const __half2 h2 = *reinterpret_cast<const __half2*>(
                            Xh + static_cast<size_t>(mg) * K + k0 + b64 * 64 + lane * 2);
                        const float2 f2 = __half22float2(h2);
                        float r0 = f2.x + f2.y;
                        float r1 = f2.x - f2.y;
                        #pragma unroll
                        for (int mask = 1; mask <= 16; mask <<= 1) {
                            const float oa = __shfl_xor_sync(0xffffffffu, r0, mask);
                            const float ob = __shfl_xor_sync(0xffffffffu, r1, mask);
                            const bool  hi = (lane & mask) != 0;
                            r0 = hi ? (oa - r0) : (r0 + oa);
                            r1 = hi ? (ob - r1) : (r1 + ob);
                        }
                        w0[b64] = r0 * 0.125f;
                        w1[b64] = r1 * 0.125f;
                        amax = fmaxf(amax, fmaxf(fabsf(w0[b64]), fabsf(w1[b64])));
                    }
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    const float xsc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                    if (lane == 0) sh.k.xsc[mr] = xsc;
                    #pragma unroll
                    for (int b64 = 0; b64 < 4; ++b64) {
                        const int8_t q0 = solospec_quant_s8(w0[b64], inv);
                        const int8_t q1 = solospec_quant_s8(w1[b64], inv);
                        sh.k.x[mr][b64 * 64 + lane * 2 + 0] = q0;
                        sh.k.x[mr][b64 * 64 + lane * 2 + 1] = q1;
                    }
                } else {
                    if (lane == 0) sh.k.xsc[mr] = 0.0f;
                    *reinterpret_cast<uint2*>(&sh.k.x[mr][lane * 8]) = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        // 3) Each warp owns 64 K = 2 x k32 INT8 IMMA (`m16n8k32.row.col.s32.s8.s8.s32`)!
        int32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
        const int wk = warp * 64;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 32) {
            const int kc = wk + ks;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g][kc + tl * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g + 8][kc + tl * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g][kc + 16 + tl * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g + 8][kc + 16 + tl * 4]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.a[g][kc + tl * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.a[g][kc + 16 + tl * 4]);
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(q0), "+r"(q1), "+r"(q2), "+r"(q3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
        const float xsc0 = sh.k.xsc[g];
        const float xsc1 = sh.k.xsc[g + 8];
        d0 = fmaf(static_cast<float>(q0), xsc0, d0);
        d1 = fmaf(static_cast<float>(q1), xsc0, d1);
        d2 = fmaf(static_cast<float>(q2), xsc1, d2);
        d3 = fmaf(static_cast<float>(q3), xsc1, d3);
        __syncthreads();
    }

    sh.red[warp][g][tl * 2 + 0]     = d0;
    sh.red[warp][g][tl * 2 + 1]     = d1;
    sh.red[warp][g + 8][tl * 2 + 0] = d2;
    sh.red[warp][g + 8][tl * 2 + 1] = d3;
    __syncthreads();

    const int mr = tid >> 3; // 0..15
    const int rl = tid & 7;  // 0..7
    const int mg = m_base + mr;
    const int rg = r_base + rl;
    if (mg < T_dr && rg < R_tot) {
        const float sum = ((sh.red[0][mr][rl] + sh.red[1][mr][rl])
                         + (sh.red[2][mr][rl] + sh.red[3][mr][rl])) * A_sc[rg];
        H_part[(static_cast<size_t>(sk) * T_dr + mg) * R_tot + rg] = sum;
    }

    // Wave 9C Cut #3b: Self-resetting per-segment turnstile last-CTA reduction + INT8 quantization!
    // Eliminates all 40 `solospec_lora_reduce_quant_h_kernel` launches/pass on `st_lora`!
    if constexpr (FUSE_TURNSTILE_QUANT) {
        __shared__ int sh_is_last;
        __threadfence();
        __syncthreads();
        const int seg = r_base / R_seg;
        if (tid == 0) {
            const uint32_t expected = static_cast<uint32_t>((R_seg >> 3) * SK);
            const uint32_t prev = atomicAdd(&d_done[seg], 1u);
            sh_is_last = (prev == expected - 1u) ? 1 : 0;
            if (sh_is_last) atomicExch(&d_done[seg], 0u);
        }
        __syncthreads();
        if (sh_is_last) {
            const int seg_r0   = seg * R_seg;
            const int n_chunks = (R_seg + 31) >> 5; // <= 4 for R_seg <= 128
            for (int m = warp; m < T_dr; m += 4) {
                float vals[4];
                float amax = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int r = c * 32 + lane;
                    if (c < n_chunks && r < R_seg) {
                        const size_t col = static_cast<size_t>(seg_r0 + r);
                        float acc = 0.0f;
                        for (int s = 0; s < SK; ++s) {
                            acc += __ldcg(&H_part[(static_cast<size_t>(s) * T_dr + m) * R_tot + col]);
                        }
                        const float v = acc * scale;
                        vals[c] = v;
                        H_f32[static_cast<size_t>(m) * R_tot + col] = v;
                        amax = fmaxf(amax, fabsf(v));
                    } else {
                        vals[c] = 0.0f;
                    }
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float hsc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                if (lane == 0) H_sc[static_cast<size_t>(seg) * T_dr + m] = hsc;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int r = c * 32 + lane;
                    if (c < n_chunks && r < R_seg) {
                        H_i8[static_cast<size_t>(m) * R_tot + static_cast<size_t>(seg_r0 + r)] = solospec_quant_s8(vals[c], inv);
                    }
                }
            }
        }
    }
}

// Pre-reduce `H_part[SK, T_dr, R_tot]` ONCE on `st_lora` -> `H_f32[T_dr, R_tot]` (pre-scaled!) +
// per-segment-per-row `H_i8[T_dr, R_tot]` & `H_sc[n_segs, T_dr]`! Eliminates Stage-2 SK loops!
__global__ __launch_bounds__(128, 8)
void solospec_lora_reduce_quant_h_kernel(
    const float* __restrict__ H_part, // [SK, T_dr, R_tot]
    float*       __restrict__ H_f32,  // [T_dr, R_tot] (pre-scaled by lora_scale!)
    int8_t*      __restrict__ H_i8,   // [T_dr, R_tot]
    float*       __restrict__ H_sc,   // [n_segs, T_dr]
    int T_dr,
    int R,
    int R_tot,
    int SK,
    float scale
) {
    const int seg = static_cast<int>(blockIdx.x);
    const int m   = static_cast<int>(blockIdx.y);
    if (m >= T_dr) return;
    const int r_base = seg * R;
    if (r_base >= R_tot) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sh_max[4];

    if (R <= 128) {
        float val = 0.0f;
        if (tid < R) {
            const size_t col = static_cast<size_t>(r_base + tid);
            float acc = 0.0f;
            for (int sk = 0; sk < SK; ++sk) {
                acc += H_part[(static_cast<size_t>(sk) * T_dr + m) * R_tot + col];
            }
            val = acc * scale;
            H_f32[static_cast<size_t>(m) * R_tot + col] = val;
        }
        float amax = fabsf(val);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
        if (lane == 0) sh_max[warp] = amax;
        __syncthreads();
        if (warp == 0) {
            float m0 = (lane < 4) ? sh_max[lane] : 0.0f;
            #pragma unroll
            for (int o = 2; o > 0; o >>= 1) m0 = fmaxf(m0, __shfl_down_sync(0xffffffffu, m0, o));
            if (lane == 0) sh_max[0] = m0;
        }
        __syncthreads();
        const float seg_amax = sh_max[0];
        const float hsc = (seg_amax > 1e-12f) ? (seg_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (seg_amax > 1e-12f) ? (127.0f / seg_amax) : 0.0f;
        if (tid == 0) H_sc[static_cast<size_t>(seg) * T_dr + m] = hsc;
        if (tid < R) {
            H_i8[static_cast<size_t>(m) * R_tot + static_cast<size_t>(r_base + tid)] = solospec_quant_s8(val, inv);
        }
        return;
    }

    // General R > 128 path
    float local_max = 0.0f;
    for (int r = tid; r < R; r += 128) {
        const size_t col = static_cast<size_t>(r_base + r);
        float acc = 0.0f;
        for (int sk = 0; sk < SK; ++sk) {
            acc += H_part[(static_cast<size_t>(sk) * T_dr + m) * R_tot + col];
        }
        const float v = acc * scale;
        H_f32[static_cast<size_t>(m) * R_tot + col] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, o));
    if (lane == 0) sh_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m0 = (lane < 4) ? sh_max[lane] : 0.0f;
        #pragma unroll
        for (int o = 2; o > 0; o >>= 1) m0 = fmaxf(m0, __shfl_down_sync(0xffffffffu, m0, o));
        if (lane == 0) sh_max[0] = m0;
    }
    __syncthreads();
    const float seg_amax = sh_max[0];
    const float hsc = (seg_amax > 1e-12f) ? (seg_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (seg_amax > 1e-12f) ? (127.0f / seg_amax) : 0.0f;
    if (tid == 0) H_sc[static_cast<size_t>(seg) * T_dr + m] = hsc;
    for (int r = tid; r < R; r += 128) {
        const size_t col = static_cast<size_t>(r_base + r);
        H_i8[static_cast<size_t>(m) * R_tot + col] = solospec_quant_s8(H_f32[static_cast<size_t>(m) * R_tot + col], inv);
    }
}

// High-Occupancy INT8 IMMA Stage-2 Multi-Segment Kernel (`SK == 1`, pre-quantized `H_i8` + `B_cat_i8`!):
//   - `WARPS == 1` (`BN=8`, 32 threads): legacy W8C2 `N=2048` 256-CTA
//   - `WARPS == 4` (`BN=32`, 128 threads): W9C all-4-proj `ldmatrix` + 4-warp `sh_H` reuse!
//   - `WRITE_ONLY == true` (W9C Cut #3b): writes purely to small L2-hot `d_lora_out` scratch (0 HBM RMW, concurrent on `st_lora`!)
template <int WARPS = 4, bool WRITE_ONLY = false>
__global__ __launch_bounds__(WARPS * 32, (WARPS == 1) ? 8 : 4)
void solospec_lora_stage2_multi_i8_tc_kernel(
    const int8_t* __restrict__ H_i8,          // [T_dr, R_tot] INT8
    const float*  __restrict__ H_sc,          // [n_segs, T_dr] FP32 (pre-scaled by lora_scale!)
    const int8_t* __restrict__ B_cat_i8,      // [n0 + n1 + n2, R] INT8
    const float*  __restrict__ B_cat_sc,      // [n0 + n1 + n2] FP32
    __nv_bfloat16* __restrict__ Y0, int ld0, int n0, int r_off0, int seg0,
    __nv_bfloat16* __restrict__ Y1, int ld1, int n1, int r_off1, int seg1,
    __nv_bfloat16* __restrict__ Y2, int ld2, int n2, int r_off2, int seg2,
    int T_dr,
    int R,
    int R_tot
) {
    static_assert(WARPS == 1 || WARPS == 4, "solospec_lora_stage2_multi_i8_tc_kernel supports WARPS in {1, 4}");
    constexpr int BN      = WARPS * 8;
    constexpr int THREADS = WARPS * 32;

    const int n_cta  = static_cast<int>(blockIdx.x) * BN;
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    const int n_all  = n0 + n1 + n2;
    if (n_cta >= n_all || m_base >= T_dr) return;

    int            seg_r_off   = r_off0;
    int            seg_id      = seg0;
    __nv_bfloat16* Y_seg       = Y0;
    int            ld_seg      = ld0;
    int            n_local     = n_cta;
    int            n_seg_limit = n0;
    if (n_cta >= n0 + n1) {
        seg_r_off   = r_off2;
        seg_id      = seg2;
        Y_seg       = Y2;
        ld_seg      = ld2;
        n_local     = n_cta - (n0 + n1);
        n_seg_limit = n2;
    } else if (n_cta >= n0) {
        seg_r_off   = r_off1;
        seg_id      = seg1;
        Y_seg       = Y1;
        ld_seg      = ld1;
        n_local     = n_cta - n0;
        n_seg_limit = n1;
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int tl   = lane & 3;  // 0..3

    const int n_warp_cat = n_cta   + warp * 8;
    const int n_warp_loc = n_local + warp * 8;
    const int ng_b       = n_warp_cat + g;

    // Padded stride 80 B = 20 banks -> 16B aligned AND 0-way bank conflicts for all 32 lanes!
    __shared__ alignas(16) int8_t sh_H[16][80];        // 1,280 B
    __shared__ alignas(16) int8_t sh_B[WARPS][8][80];  // 640 B (W=1) or 2,560 B (W=4)

    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    const uint64_t l2_pol = optc::kernels::optc_l2_evict_first_policy();

    if ((R & 63) == 0) {
        uint4 b_cur = (ng_b < n_all)
            ? solospec_ldg_stream_u4(B_cat_i8 + static_cast<size_t>(ng_b) * R + tl * 16, l2_pol)
            : make_uint4(0u, 0u, 0u, 0u);

        for (int r0 = 0; r0 < R; r0 += 64) {
            #pragma unroll
            for (int idx = tid; idx < 64; idx += THREADS) {
                const int mr = idx >> 2;       // 0..15
                const int rc = (idx & 3) * 16; // 0, 16, 32, 48
                const int mg = m_base + mr;
                if (mg < T_dr) {
                    *reinterpret_cast<uint4*>(&sh_H[mr][rc]) =
                        *reinterpret_cast<const uint4*>(H_i8 + static_cast<size_t>(mg) * R_tot + seg_r_off + r0 + rc);
                } else {
                    *reinterpret_cast<uint4*>(&sh_H[mr][rc]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }

            *reinterpret_cast<uint4*>(&sh_B[warp][g][tl * 16]) = b_cur;

            uint4 b_next = make_uint4(0u, 0u, 0u, 0u);
            if (r0 + 64 < R && ng_b < n_all) {
                b_next = solospec_ldg_stream_u4(B_cat_i8 + static_cast<size_t>(ng_b) * R + (r0 + 64) + tl * 16, l2_pol);
            }

            if constexpr (WARPS > 1) { __syncthreads(); } else { __syncwarp(); }

            #pragma unroll
            for (int ks = 0; ks < 64; ks += 32) {
                uint32_t a0, a1, a2, a3, b0, b1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                const int h_row = ((lane & 8) ? 8 : 0) + (lane & 7);
                const int h_col = ks + ((lane & 16) ? 16 : 0);
                const uint32_t addr_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_H[h_row][h_col]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr_a));
                const int b_row = lane & 7;
                const int b_col = ks + ((lane & 8) ? 16 : 0);
                const uint32_t addr_b = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_B[warp][b_row][b_col]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b0), "=r"(b1) : "r"(addr_b));
#else
                a0 = *reinterpret_cast<const uint32_t*>(&sh_H[g][ks + tl * 4]);
                a1 = *reinterpret_cast<const uint32_t*>(&sh_H[g + 8][ks + tl * 4]);
                a2 = *reinterpret_cast<const uint32_t*>(&sh_H[g][ks + 16 + tl * 4]);
                a3 = *reinterpret_cast<const uint32_t*>(&sh_H[g + 8][ks + 16 + tl * 4]);
                b0 = *reinterpret_cast<const uint32_t*>(&sh_B[warp][g][ks + tl * 4]);
                b1 = *reinterpret_cast<const uint32_t*>(&sh_B[warp][g][ks + 16 + tl * 4]);
#endif
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }

            if (r0 + 64 < R) {
                b_cur = b_next;
                if constexpr (WARPS > 1) { __syncthreads(); } else { __syncwarp(); }
            }
        }
    } else {
        for (int r0 = 0; r0 < R; r0 += 64) {
            const int r_blk = (R - r0 < 64) ? (R - r0) : 64;
            for (int idx = tid; idx < 16 * 64; idx += THREADS) {
                const int mr = idx >> 6;
                const int rc = idx & 63;
                const int mg = m_base + mr;
                sh_H[mr][rc] = (mg < T_dr && rc < r_blk)
                    ? H_i8[static_cast<size_t>(mg) * R_tot + seg_r_off + r0 + rc]
                    : static_cast<int8_t>(0);
            }
            for (int idx = lane; idx < 8 * 64; idx += 32) {
                const int nr = idx >> 6;
                const int rc = idx & 63;
                const int ng = n_warp_cat + nr;
                sh_B[warp][nr][rc] = (ng < n_all && rc < r_blk)
                    ? B_cat_i8[static_cast<size_t>(ng) * R + r0 + rc]
                    : static_cast<int8_t>(0);
            }
            if constexpr (WARPS > 1) { __syncthreads(); } else { __syncwarp(); }
            for (int ks = 0; ks < r_blk; ks += 32) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_H[g][ks + tl * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_H[g + 8][ks + tl * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_H[g][ks + 16 + tl * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_H[g + 8][ks + 16 + tl * 4]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_B[warp][g][ks + tl * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_B[warp][g][ks + 16 + tl * 4]);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
            if (r0 + 64 < R) {
                if constexpr (WARPS > 1) { __syncthreads(); } else { __syncwarp(); }
            }
        }
    }

    const int nc    = n_warp_loc + tl * 2;
    const int ncat0 = n_warp_cat + tl * 2;
    if (nc + 1 < n_seg_limit) {
        const float bsc0 = B_cat_sc[ncat0];
        const float bsc1 = B_cat_sc[ncat0 + 1];
        const int mg0 = m_base + g;
        if (mg0 < T_dr) {
            const float hsc0 = H_sc[static_cast<size_t>(seg_id) * T_dr + mg0];
            __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(Y_seg + static_cast<size_t>(mg0) * ld_seg + nc);
            if constexpr (WRITE_ONLY) {
                *yp = __floats2bfloat162_rn(
                    static_cast<float>(d0) * (hsc0 * bsc0),
                    static_cast<float>(d1) * (hsc0 * bsc1));
            } else {
                const float2 prev = __bfloat1622float2(*yp);
                *yp = __floats2bfloat162_rn(
                    fmaf(static_cast<float>(d0), hsc0 * bsc0, prev.x),
                    fmaf(static_cast<float>(d1), hsc0 * bsc1, prev.y));
            }
        }
        const int mg1 = m_base + g + 8;
        if (mg1 < T_dr) {
            const float hsc1 = H_sc[static_cast<size_t>(seg_id) * T_dr + mg1];
            __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(Y_seg + static_cast<size_t>(mg1) * ld_seg + nc);
            if constexpr (WRITE_ONLY) {
                *yp = __floats2bfloat162_rn(
                    static_cast<float>(d2) * (hsc1 * bsc0),
                    static_cast<float>(d3) * (hsc1 * bsc1));
            } else {
                const float2 prev = __bfloat1622float2(*yp);
                *yp = __floats2bfloat162_rn(
                    fmaf(static_cast<float>(d2), hsc1 * bsc0, prev.x),
                    fmaf(static_cast<float>(d3), hsc1 * bsc1, prev.y));
            }
        }
    }
}

// Tiny fallback consumer for non-fused HC paths: Y[draft_start + d, :] += d_lora_out[d, :]
__global__ __launch_bounds__(256, 4)
void solospec_add_lora_out_rows_bf16_kernel(
    __nv_bfloat16*       __restrict__ Y,
    const __nv_bfloat16* __restrict__ lora_out,
    int draft_start,
    int B_d,
    int H
) {
    const int d = static_cast<int>(blockIdx.x);
    if (d >= B_d) return;
    __nv_bfloat16*       yr = Y + static_cast<size_t>(draft_start + d) * H;
    const __nv_bfloat16* lr = lora_out + static_cast<size_t>(d) * H;
    for (int i = static_cast<int>(threadIdx.x) * 8; i + 7 < H; i += 256 * 8) {
        uint4 yraw = *reinterpret_cast<const uint4*>(yr + i);
        uint4 lraw = *reinterpret_cast<const uint4*>(lr + i);
        auto*       yv = reinterpret_cast<__nv_bfloat162*>(&yraw);
        const auto* lv = reinterpret_cast<const __nv_bfloat162*>(&lraw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 yf = __bfloat1622float2(yv[p]);
            const float2 lf = __bfloat1622float2(lv[p]);
            yv[p] = __floats2bfloat162_rn(yf.x + lf.x, yf.y + lf.y);
        }
        *reinterpret_cast<uint4*>(yr + i) = yraw;
    }
}

// Smart split-K picker for INT8 Stage-1 (`BK=256`, targeting 128..256 CTAs on 170 SMs; SK cost is 0 on Stage 2!)
inline int choose_lora_sk_i8(int R_tot, int K) {
    const int r_tiles = (R_tot + 7) / 8;
    const int n_k256  = K >> 8;
    if (r_tiles >= 128 || n_k256 <= 1) return 1;
    if (r_tiles * 2 >= 128 && n_k256 >= 2) return 2;
    if (r_tiles * 4 >= 128 && n_k256 >= 4) return 4;
    if (r_tiles * 8 >= 128 && n_k256 >= 8) return 8;
    if (n_k256 >= 16) return 16;
    if (n_k256 >= 8)  return 8;
    if (n_k256 >= 4)  return 4;
    if (n_k256 >= 2)  return 2;
    return 1;
}

// 2e) General Fallback Zero-Spill LoRA Stage 1 + Stage 2 (for arbitrary R/K/N, e.g., non-multiple-of-16 rank!)
__global__ __launch_bounds__(128, 4)
void solospec_lora_stage1_gemv_kernel(
    const __nv_bfloat16* __restrict__ X, // [T_dr, K]
    const __nv_bfloat16* __restrict__ A, // [R, K]
    float* __restrict__ H_mid,           // [T_dr, R]
    int T_dr, int K, int R
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r    = static_cast<int>(blockIdx.x) * 4 + warp;
    const int m    = static_cast<int>(blockIdx.y);
    if (r >= R || m >= T_dr) return;

    const __nv_bfloat16* xr = X + static_cast<size_t>(m) * K;
    const __nv_bfloat16* ar = A + static_cast<size_t>(r) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(__bfloat162float(xr[k]), __bfloat162float(ar[k]), acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) H_mid[static_cast<size_t>(m) * R + r] = acc;
}

__global__ __launch_bounds__(256, 4)
void solospec_lora_stage2_add_gemv_kernel(
    const float* __restrict__ H_mid,     // [T_dr, R]
    const __nv_bfloat16* __restrict__ B, // [N, R]
    __nv_bfloat16* __restrict__ Y,       // [T_dr, ld_y]
    int T_dr, int N, int R, int ld_y, float scale
) {
    const int n = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (n >= N || m >= T_dr) return;

    const float*         hm = H_mid + static_cast<size_t>(m) * R;
    const __nv_bfloat16* br = B     + static_cast<size_t>(n) * R;
    float acc = 0.0f;
    for (int r = 0; r < R; ++r) {
        acc = fmaf(hm[r], __bfloat162float(br[r]), acc);
    }
    __nv_bfloat16* yp = Y + static_cast<size_t>(m) * ld_y + n;
    *yp = __float2bfloat16(__bfloat162float(*yp) + acc * scale);
}

// 2f) Fast Warp-Parallel Exact Pre-Activation Draft-Row-Only GDN a/b LoRA Kernel!
//     Consumes `H_a`/`H_b` directly from either the fused `H_cat` (`R_tot_a`, `r_off_a`) OR standalone Stage 1,
//     uses parallel warps for BOTH the base `W_a`/`W_b` GEMV AND the LoRA `H @ B^T` dot product (~2 us/layer!),
//     and modifies STRICTLY `decay_out[T_ver..T_ver+T_dr-1, h]` & `beta_out[T_ver..T_ver+T_dr-1, h]`!
__global__ __launch_bounds__(256, 4)
void solospec_gdn_ab_lora_recompute_rows_kernel(
    const __nv_bfloat16* __restrict__ X,       // [T_tot, H] BF16
    const __nv_bfloat16* __restrict__ W_a,     // [Hv, H] BF16
    const __nv_bfloat16* __restrict__ W_b,     // [Hv, H] BF16
    const float* __restrict__ A_log,           // [Hv]
    const float* __restrict__ dt_bias,         // [Hv]
    const float* __restrict__ H_a,             // [SK_a, T_dr, R_tot_a] FP32 (or nullptr)
    const __nv_bfloat16* __restrict__ B_a,     // [Hv, R_a] BF16 (or nullptr)
    int R_a, int R_tot_a, int r_off_a, int SK_a, float scale_a,
    const float* __restrict__ H_b,             // [SK_b, T_dr, R_tot_b] FP32 (or nullptr)
    const __nv_bfloat16* __restrict__ B_b,     // [Hv, R_b] BF16 (or nullptr)
    int R_b, int R_tot_b, int r_off_b, int SK_b, float scale_b,
    float* __restrict__ decay_out,             // [T_tot, Hv] FP32 (modified ONLY on rows T_ver..T_ver+T_dr-1!)
    float* __restrict__ beta_out,              // [T_tot, Hv] FP32 (modified ONLY on rows T_ver..T_ver+T_dr-1!)
    int T_ver, int T_dr, int Hv, int H
) {
    const int h  = static_cast<int>(blockIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * 4;
    if (h >= Hv || m0 >= T_dr) return;
    const int nm = (m0 + 4 <= T_dr) ? 4 : (T_dr - m0);

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* wa = W_a + static_cast<size_t>(h) * H;
    const __nv_bfloat16* wb = W_b + static_cast<size_t>(h) * H;

    float acc_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_b[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = tid * 8; i < H; i += 256 * 8) {
        const uint4 waraw = *reinterpret_cast<const uint4*>(wa + i);
        const auto* wav   = reinterpret_cast<const __nv_bfloat162*>(&waraw);
        const float2 wa0  = __bfloat1622float2(wav[0]), wa1 = __bfloat1622float2(wav[1]);
        const float2 wa2  = __bfloat1622float2(wav[2]), wa3 = __bfloat1622float2(wav[3]);

        const uint4 wbraw = *reinterpret_cast<const uint4*>(wb + i);
        const auto* wbv   = reinterpret_cast<const __nv_bfloat162*>(&wbraw);
        const float2 wb0  = __bfloat1622float2(wbv[0]), wb1 = __bfloat1622float2(wbv[1]);
        const float2 wb2  = __bfloat1622float2(wbv[2]), wb3 = __bfloat1622float2(wbv[3]);

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < nm) {
                const uint4 xraw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(T_ver + m0 + m) * H + i);
                const auto* xv   = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                const float2 x0  = __bfloat1622float2(xv[0]), x1 = __bfloat1622float2(xv[1]);
                const float2 x2  = __bfloat1622float2(xv[2]), x3 = __bfloat1622float2(xv[3]);

                acc_a[m] = fmaf(x0.x, wa0.x, acc_a[m]); acc_a[m] = fmaf(x0.y, wa0.y, acc_a[m]);
                acc_a[m] = fmaf(x1.x, wa1.x, acc_a[m]); acc_a[m] = fmaf(x1.y, wa1.y, acc_a[m]);
                acc_a[m] = fmaf(x2.x, wa2.x, acc_a[m]); acc_a[m] = fmaf(x2.y, wa2.y, acc_a[m]);
                acc_a[m] = fmaf(x3.x, wa3.x, acc_a[m]); acc_a[m] = fmaf(x3.y, wa3.y, acc_a[m]);

                acc_b[m] = fmaf(x0.x, wb0.x, acc_b[m]); acc_b[m] = fmaf(x0.y, wb0.y, acc_b[m]);
                acc_b[m] = fmaf(x1.x, wb1.x, acc_b[m]); acc_b[m] = fmaf(x1.y, wb1.y, acc_b[m]);
                acc_b[m] = fmaf(x2.x, wb2.x, acc_b[m]); acc_b[m] = fmaf(x2.y, wb2.y, acc_b[m]);
                acc_b[m] = fmaf(x3.x, wb3.x, acc_b[m]); acc_b[m] = fmaf(x3.y, wb3.y, acc_b[m]);
            }
        }
    }

    __shared__ float sm_a[4][8];
    __shared__ float sm_b[4][8];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < nm) {
            float va = acc_a[m], vb = acc_b[m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                va += __shfl_down_sync(0xffffffffu, va, o);
                vb += __shfl_down_sync(0xffffffffu, vb, o);
            }
            if (lane == 0) { sm_a[m][warp] = va; sm_b[m][warp] = vb; }
        }
    }
    __syncthreads();

    // Warp-parallel LoRA dot product: warp m (0..3) computes delta_a & delta_b for token m0+m in 32-way parallel!
    if (warp < nm) {
        const int m  = warp;
        const int mg = m0 + m;

        float da = 0.0f;
        if (H_a != nullptr && B_a != nullptr && R_a > 0) {
            const __nv_bfloat16* ba_row = B_a + static_cast<size_t>(h) * R_a;
            for (int r = lane; r < R_a; r += 32) {
                float hr = 0.0f;
                for (int sk = 0; sk < SK_a; ++sk) {
                    hr += H_a[(static_cast<size_t>(sk) * T_dr + mg) * R_tot_a + (r_off_a + r)];
                }
                da = fmaf(hr, __bfloat162float(ba_row[r]), da);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) da += __shfl_down_sync(0xffffffffu, da, o);
        }

        float db = 0.0f;
        if (H_b != nullptr && B_b != nullptr && R_b > 0) {
            const __nv_bfloat16* bb_row = B_b + static_cast<size_t>(h) * R_b;
            for (int r = lane; r < R_b; r += 32) {
                float hr = 0.0f;
                for (int sk = 0; sk < SK_b; ++sk) {
                    hr += H_b[(static_cast<size_t>(sk) * T_dr + mg) * R_tot_b + (r_off_b + r)];
                }
                db = fmaf(hr, __bfloat162float(bb_row[r]), db);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) db += __shfl_down_sync(0xffffffffu, db, o);
        }

        if (lane == 0) {
            float va = 0.0f, vb = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { va += sm_a[m][w]; vb += sm_b[m][w]; }
            va += da * scale_a;
            vb += db * scale_b;

            const int t_out = T_ver + mg;
            const float a   = __bfloat162float(__float2bfloat16(va)) + dt_bias[h];
            const float sp  = (a > 20.0f) ? a : log1pf(__expf(a));
            decay_out[static_cast<size_t>(t_out) * Hv + h] = -__expf(A_log[h]) * sp;
            const float b   = __bfloat162float(__float2bfloat16(vb));
            beta_out[static_cast<size_t>(t_out) * Hv + h]  = 1.0f / (1.0f + __expf(-b));
        }
    }
}

// 2g) Blazing-Fast 2-Stage Single-Pass 256-CTA/Row GPU Top-K (K <= 20) + Log-Softmax Extractor (`< 0.03 ms`!)
//     - Stage 1 (`dim3(256, B_d)`, 256 threads): reads `[B_d, V]` FP32 STRICTLY ONCE across 4,096 CTAs
//       (4 registers/thread covers V <= 262,144!) -> per-block max, sum_exp, and exact Top-K in registers!
//     - Stage 2 (`B_d`, 256 threads): exact global logsumexp + 256-way Top-K merge + `none_lp`!
//     - Optional `mask_id >= 0` masks out `[MASK]` logit to `-inf` (matching NVIDIA PackedTree.build!).
//     - Fallback `solospec_draft_topk_logsoftmax_kernel` retained only for V > 262,144.
template <typename LogitT = float>
__global__ __launch_bounds__(256, 2)
void solospec_draft_topk_stage1_kernel(
    const LogitT* __restrict__ draft_logits, // [B_d, V] FP32 or FP16
    float*        __restrict__ blk_max,      // [B_d, 256]
    float*        __restrict__ blk_sum,      // [B_d, 256]
    float*        __restrict__ blk_val,      // [B_d, 256, K]
    int32_t*      __restrict__ blk_idx,      // [B_d, 256, K]
    int B_d,
    int V,
    int K,
    int mask_id
) {
    const int d   = static_cast<int>(blockIdx.y);
    const int b   = static_cast<int>(blockIdx.x); // 0..255
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    if (d >= B_d) return;

    const LogitT* row = draft_logits + static_cast<size_t>(d) * V;
    const int base = b * 256 + tid;
    constexpr int stride = 256 * 256;

    float   r_v[4];
    int32_t r_i[4];
    float   local_max = -3.402823466e+38f;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int idx = base + m * stride;
        if (idx < V && idx != mask_id) {
            float lv;
            if constexpr (sizeof(LogitT) == 2) {
                lv = __half2float(row[idx]);
            } else {
                lv = row[idx];
            }
            r_v[m] = lv;
            r_i[m] = idx;
            if (lv > local_max) local_max = lv;
        } else {
            r_v[m] = -3.402823466e+38f;
            r_i[m] = 0x7fffffff;
        }
    }

    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_win_i;

    // 1) Block max
    float bm = local_max;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_down_sync(0xffffffffu, bm, o));
    if ((tid & 31) == 0) sh_v[tid >> 5] = bm;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sh_v[tid] : -3.402823466e+38f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (tid == 0) {
            sh_v[0] = v;
            blk_max[static_cast<size_t>(d) * 256 + b] = v;
        }
    }
    __syncthreads();
    const float b_max = sh_v[0];

    // 2) Block sum_exp relative to b_max (strictly from registers -> ZERO extra global loads!)
    float bs = 0.0f;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (r_i[m] != 0x7fffffff && b_max > -1e30f) {
            bs += __expf(r_v[m] - b_max);
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) bs += __shfl_down_sync(0xffffffffu, bs, o);
    if ((tid & 31) == 0) sh_v[tid >> 5] = bs;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < 8) ? sh_v[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (tid == 0) blk_sum[static_cast<size_t>(d) * 256 + b] = s;
    }
    __syncthreads();

    // 3) Exact per-block Top-K strictly from registers
    const int k_eff = (K > kSoloSpecMaxTopK) ? kSoloSpecMaxTopK : K;
    const size_t out_base = (static_cast<size_t>(d) * 256 + b) * K;
    for (int k = 0; k < k_eff; ++k) {
        float   bv = r_v[0];
        int32_t bi = r_i[0];
        #pragma unroll
        for (int m = 1; m < 4; ++m) {
            if (r_v[m] > bv || (r_v[m] == bv && r_i[m] < bi)) { bv = r_v[m]; bi = r_i[m]; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; }
        __syncthreads();
        if (tid < 32) {
            float   v   = (tid < 8) ? sh_v[tid] : -3.402823466e+38f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, v, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (tid == 0) {
                blk_val[out_base + k] = v;
                blk_idx[out_base + k] = idx;
                sh_win_i = idx;
            }
        }
        __syncthreads();
        if (k + 1 < k_eff) {
            const int32_t win = sh_win_i;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (r_i[m] == win) { r_v[m] = -3.402823466e+38f; r_i[m] = 0x7fffffff; }
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void solospec_draft_topk_stage2_kernel(
    const float*   __restrict__ blk_max,     // [B_d, 256]
    const float*   __restrict__ blk_sum,     // [B_d, 256]
    const float*   __restrict__ blk_val,     // [B_d, 256, K]
    const int32_t* __restrict__ blk_idx,     // [B_d, 256, K]
    int32_t*       __restrict__ out_ids,     // [B_d, K]
    float*         __restrict__ out_lp,      // [B_d, K]
    float*         __restrict__ out_none_lp, // [B_d]
    int B_d,
    int K
) {
    const int d   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..255 (1 thread per Stage-1 block)
    if (d >= B_d) return;

    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_b[8];
    __shared__ int32_t sh_win_b;
    __shared__ int32_t sh_top_i[kSoloSpecMaxTopK];
    __shared__ float   sh_top_lp[kSoloSpecMaxTopK];

    // 1) Global max & global logsumexp across 256 Stage-1 blocks
    const float my_max = blk_max[static_cast<size_t>(d) * 256 + tid];
    const float my_sum = blk_sum[static_cast<size_t>(d) * 256 + tid];

    float gm = my_max;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) gm = fmaxf(gm, __shfl_down_sync(0xffffffffu, gm, o));
    if ((tid & 31) == 0) sh_v[tid >> 5] = gm;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sh_v[tid] : -3.402823466e+38f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (tid == 0) sh_v[0] = v;
    }
    __syncthreads();
    const float g_max = sh_v[0];

    float gs = (my_max > -1e30f && g_max > -1e30f) ? (my_sum * __expf(my_max - g_max)) : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) gs += __shfl_down_sync(0xffffffffu, gs, o);
    if ((tid & 31) == 0) sh_v[tid >> 5] = gs;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < 8) ? sh_v[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (tid == 0) sh_v[0] = g_max + logf(fmaxf(s, 1e-30f));
    }
    __syncthreads();
    const float lse = sh_v[0];

    // 2) Exact 256-way merge for global Top-K
    const int k_eff = (K > kSoloSpecMaxTopK) ? kSoloSpecMaxTopK : K;
    const size_t my_base = (static_cast<size_t>(d) * 256 + tid) * K;
    int     ptr   = 0;
    float   cur_v = blk_val[my_base];
    int32_t cur_i = blk_idx[my_base];

    for (int k = 0; k < k_eff; ++k) {
        float   bv = cur_v;
        int32_t bi = cur_i;
        int32_t bb = tid;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            const int32_t ob = __shfl_down_sync(0xffffffffu, bb, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bb = ob; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; sh_b[tid >> 5] = bb; }
        __syncthreads();
        if (tid < 32) {
            float   v   = (tid < 8) ? sh_v[tid] : -3.402823466e+38f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            int32_t blk = (tid < 8) ? sh_b[tid] : 0;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, v, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                const int32_t ob = __shfl_down_sync(0xffffffffu, blk, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; blk = ob; }
            }
            if (tid == 0) {
                sh_top_i[k]  = (idx == 0x7fffffff) ? 0 : idx;
                sh_top_lp[k] = v - lse;
                sh_win_b     = blk;
            }
        }
        __syncthreads();
        if (k + 1 < k_eff && tid == sh_win_b) {
            ++ptr;
            if (ptr < k_eff) {
                cur_v = blk_val[my_base + ptr];
                cur_i = blk_idx[my_base + ptr];
            } else {
                cur_v = -3.402823466e+38f;
                cur_i = 0x7fffffff;
            }
        }
    }

    if (tid < k_eff) {
        out_ids[static_cast<size_t>(d) * K + tid] = sh_top_i[tid];
        out_lp[static_cast<size_t>(d) * K + tid]  = sh_top_lp[tid];
    }
    if (tid == 0) {
        float top_mass = 0.0f;
        for (int k = 0; k < k_eff; ++k) top_mass += __expf(sh_top_lp[k]);
        top_mass = fminf(fmaxf(top_mass, 0.0f), 1.0f - 1e-7f);
        out_none_lp[d] = logf(fmaxf(1.0f - top_mass, 1e-7f));
    }
}

// Wave 9C Cut #5a: Arbitrary `n_blocks <= 1024` Stage-2 Top-K + Log-Softmax merge (consumes LM-Head online partials!)
__global__ __launch_bounds__(256, 4)
void solospec_draft_topk_stage2_nblk_kernel(
    const float*   __restrict__ blk_max,     // [B_d, n_blocks]
    const float*   __restrict__ blk_sum,     // [B_d, n_blocks]
    const float*   __restrict__ blk_val,     // [B_d, n_blocks, K]
    const int32_t* __restrict__ blk_idx,     // [B_d, n_blocks, K]
    int32_t*       __restrict__ out_ids,     // [B_d, K]
    float*         __restrict__ out_lp,      // [B_d, K]
    float*         __restrict__ out_none_lp, // [B_d]
    int B_d,
    int n_blocks,
    int K
) {
    const int d   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    if (d >= B_d) return;

    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_b[8];
    __shared__ int32_t sh_win_b;
    __shared__ int32_t sh_top_i[kSoloSpecMaxTopK];
    __shared__ float   sh_top_lp[kSoloSpecMaxTopK];

    // 1) Global max & global logsumexp across all n_blocks
    float my_max = -3.402823466e+38f;
    for (int b = tid; b < n_blocks; b += 256) {
        const float bm = blk_max[static_cast<size_t>(d) * n_blocks + b];
        if (bm > my_max) my_max = bm;
    }
    float gm = my_max;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) gm = fmaxf(gm, __shfl_down_sync(0xffffffffu, gm, o));
    if ((tid & 31) == 0) sh_v[tid >> 5] = gm;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sh_v[tid] : -3.402823466e+38f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (tid == 0) sh_v[0] = v;
    }
    __syncthreads();
    const float g_max = sh_v[0];

    float gs = 0.0f;
    if (g_max > -1e30f) {
        for (int b = tid; b < n_blocks; b += 256) {
            const float bm = blk_max[static_cast<size_t>(d) * n_blocks + b];
            const float bs = blk_sum[static_cast<size_t>(d) * n_blocks + b];
            if (bm > -1e30f) gs += bs * __expf(bm - g_max);
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) gs += __shfl_down_sync(0xffffffffu, gs, o);
    if ((tid & 31) == 0) sh_v[tid >> 5] = gs;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < 8) ? sh_v[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (tid == 0) sh_v[0] = g_max + logf(fmaxf(s, 1e-30f));
    }
    __syncthreads();
    const float lse = sh_v[0];

    // 2) Exact n_blocks-way merge for global Top-K (up to 4 blocks/thread -> supports n_blocks <= 1024!)
    const int k_eff = (K > kSoloSpecMaxTopK) ? kSoloSpecMaxTopK : K;
    int     ptr[4] = {0, 0, 0, 0};
    float   cv[4];
    int32_t ci[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int b = tid + c * 256;
        if (b < n_blocks) {
            const size_t base = (static_cast<size_t>(d) * n_blocks + b) * K;
            cv[c] = blk_val[base];
            ci[c] = blk_idx[base];
        } else {
            cv[c] = -3.402823466e+38f;
            ci[c] = 0x7fffffff;
        }
    }

    for (int k = 0; k < k_eff; ++k) {
        float   bv = cv[0];
        int32_t bi = ci[0];
        int32_t bb = tid;
        #pragma unroll
        for (int c = 1; c < 4; ++c) {
            if (cv[c] > bv || (cv[c] == bv && ci[c] < bi)) {
                bv = cv[c];
                bi = ci[c];
                bb = tid + c * 256;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            const int32_t ob = __shfl_down_sync(0xffffffffu, bb, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bb = ob; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; sh_b[tid >> 5] = bb; }
        __syncthreads();
        if (tid < 32) {
            float   v   = (tid < 8) ? sh_v[tid] : -3.402823466e+38f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            int32_t blk = (tid < 8) ? sh_b[tid] : 0;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, v, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                const int32_t ob = __shfl_down_sync(0xffffffffu, blk, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; blk = ob; }
            }
            if (tid == 0) {
                sh_top_i[k]  = (idx == 0x7fffffff) ? 0 : idx;
                sh_top_lp[k] = v - lse;
                sh_win_b     = blk;
            }
        }
        __syncthreads();
        if (k + 1 < k_eff) {
            const int32_t wb = sh_win_b;
            if (tid == (wb & 255)) {
                const int wc = wb >> 8;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c == wc) {
                        ++ptr[c];
                        if (ptr[c] < k_eff) {
                            const size_t base = (static_cast<size_t>(d) * n_blocks + wb) * K;
                            cv[c] = blk_val[base + ptr[c]];
                            ci[c] = blk_idx[base + ptr[c]];
                        } else {
                            cv[c] = -3.402823466e+38f;
                            ci[c] = 0x7fffffff;
                        }
                    }
                }
            }
        }
    }

    if (tid < k_eff) {
        out_ids[static_cast<size_t>(d) * K + tid] = sh_top_i[tid];
        out_lp[static_cast<size_t>(d) * K + tid]  = sh_top_lp[tid];
    }
    if (tid == 0) {
        float top_mass = 0.0f;
        for (int k = 0; k < k_eff; ++k) top_mass += __expf(sh_top_lp[k]);
        top_mass = fminf(fmaxf(top_mass, 0.0f), 1.0f - 1e-7f);
        out_none_lp[d] = logf(fmaxf(1.0f - top_mass, 1e-7f));
    }
}

// Legacy fallback for V > 262,144
template <typename LogitT = float>
__global__ __launch_bounds__(256, 2)
void solospec_draft_topk_logsoftmax_kernel(
    const LogitT* __restrict__ draft_logits, // [B_d, V] FP32 or FP16
    int32_t* __restrict__ out_ids,           // [B_d, K]
    float*   __restrict__ out_lp,            // [B_d, K]
    float*   __restrict__ out_none_lp,       // [B_d]
    int B_d,
    int V,
    int K,
    int mask_id = -1
) {
    const int d = static_cast<int>(blockIdx.x);
    if (d >= B_d) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const LogitT* row = draft_logits + static_cast<size_t>(d) * V;

    auto load_logit = [&](int v) -> float {
        if constexpr (sizeof(LogitT) == 2) {
            return __half2float(row[v]);
        } else {
            return row[v];
        }
    };

    __shared__ float   sh_val[8];
    __shared__ int32_t sh_idx[8];
    __shared__ int32_t sh_chosen[kSoloSpecMaxTopK];
    __shared__ float   sh_chosen_v[kSoloSpecMaxTopK];

    float local_max = -3.402823466e+38f;
    for (int v = tid; v < V; v += 256) {
        if (v == mask_id) continue;
        const float lv = load_logit(v);
        if (lv > local_max) local_max = lv;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    if (lane == 0) sh_val[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? sh_val[lane] : -3.402823466e+38f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) sh_val[0] = m;
    }
    __syncthreads();
    const float row_max = sh_val[0];

    float local_sum = 0.0f;
    for (int v = tid; v < V; v += 256) {
        if (v == mask_id) continue;
        local_sum += __expf(load_logit(v) - row_max);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) local_sum += __shfl_xor_sync(0xffffffffu, local_sum, o);
    if (lane == 0) sh_val[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sh_val[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) sh_val[0] = row_max + logf(fmaxf(s, 1e-30f));
    }
    __syncthreads();
    const float lse = sh_val[0];

    const int k_eff = (K > kSoloSpecMaxTopK) ? kSoloSpecMaxTopK : K;
    for (int k = 0; k < k_eff; ++k) {
        float   bv = -3.402823466e+38f;
        int32_t bi = 0;
        for (int v = tid; v < V; v += 256) {
            if (v == mask_id) continue;
            bool already = false;
            for (int prev = 0; prev < k; ++prev) {
                if (sh_chosen[prev] == v) { already = true; break; }
            }
            if (!already) {
                const float lv = load_logit(v);
                if (lv > bv || (lv == bv && v < bi)) { bv = lv; bi = v; }
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sh_val[warp] = bv; sh_idx[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float   wv = (lane < 8) ? sh_val[lane] : -3.402823466e+38f;
            int32_t wi = (lane < 8) ? sh_idx[lane] : V;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, wv, o);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, o);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                sh_chosen[k]   = wi;
                sh_chosen_v[k] = wv - lse;
            }
        }
        __syncthreads();
    }

    if (tid < k_eff) {
        out_ids[static_cast<size_t>(d) * K + tid] = sh_chosen[tid];
        out_lp[static_cast<size_t>(d) * K + tid]  = sh_chosen_v[tid];
    }
    if (tid == 0) {
        float top_mass = 0.0f;
        for (int k = 0; k < k_eff; ++k) top_mass += __expf(sh_chosen_v[k]);
        top_mass = fminf(fmaxf(top_mass, 0.0f), 1.0f - 1e-7f);
        out_none_lp[d] = logf(fmaxf(1.0f - top_mass, 1e-7f));
    }
}

// ============================================================================
// 2h) Wave 6E Zero-Spill GPU Kernels for `OnePassLiteTreeHeadGpu` (< 0.10 ms/rd!)
// ============================================================================

// Prep shifted ids/lp/none_lp (with optional `row_offset` & `src_rows` for True One-Pass!)
__global__ __launch_bounds__(256, 4)
void litetree_prep_shift_meta_kernel(
    const int32_t* __restrict__ in_ids,     // [src_rows, K]
    const float*   __restrict__ in_lp,      // [src_rows, K]
    const float*   __restrict__ in_none_lp, // [src_rows]
    int32_t*       __restrict__ eff_ids,    // [D, K]
    float*         __restrict__ eff_lp,     // [D, K]
    float*         __restrict__ eff_none,   // [D]
    int D, int K, int row_offset, int src_rows, int safe_mask,
    const SoloSpecPostCommitParams* __restrict__ d_params = nullptr
) {
    if (d_params != nullptr) {
        row_offset = d_params->row_offset;
        src_rows   = d_params->src_rows;
    }
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < D * K) {
        const int d = idx / K;
        const int k = idx - d * K;
        const int src_d = d + row_offset;
        if (src_d >= 0 && src_d < src_rows) {
            eff_ids[idx] = in_ids[static_cast<size_t>(src_d) * K + k];
            eff_lp[idx]  = in_lp[static_cast<size_t>(src_d) * K + k];
        } else {
            eff_ids[idx] = safe_mask;
            eff_lp[idx]  = -60.0f;
        }
    }
    if (idx < D) {
        const int src_d = idx + row_offset;
        eff_none[idx] = (src_d >= 0 && src_d < src_rows) ? in_none_lp[src_d] : -60.0f;
    }
}

// RMSNorm embeddings (row 0 = root_tok, rows 1..D*K = eff_ids[0..D*K-1]) + fused `wt = dot(emb_norm, w_tok)`
// AND RMSNorm draft hidden states (rows D*K+1 .. D*K+D -> h_norm[0..D-1], zeroed for d >= live_rows!)
__global__ __launch_bounds__(256, 4)
void litetree_rmsnorm_emb_and_hidden_kernel(
    const __nv_bfloat16* __restrict__ embed_tokens, // [V, H] BF16
    const __nv_bfloat16* __restrict__ draft_hidden, // [src_rows, H] BF16
    const int32_t*       __restrict__ eff_ids,      // [D * K]
    const float*         __restrict__ w_tok,        // [H] FP32
    float*               __restrict__ emb_norm,     // [1 + D * K, H] FP32
    float*               __restrict__ wt_out,       // [D * K] FP32
    float*               __restrict__ h_norm,       // [D, H] FP32
    int D, int K, int H, int V, int live_rows, int row_offset, int src_rows, int32_t root_tok,
    const SoloSpecPostCommitParams* __restrict__ d_params = nullptr
) {
    if (d_params != nullptr) {
        row_offset = d_params->row_offset;
        src_rows   = d_params->src_rows;
        int rem    = src_rows - row_offset;
        if (rem < 0) rem = 0;
        int lv     = d_params->live_rows;
        if (lv < 0) lv = 0;
        if (lv > D) lv = D;
        if (lv > rem) lv = rem;
        live_rows  = lv;
        root_tok   = d_params->root_tok;
    }
    const int row_id = static_cast<int>(blockIdx.x);
    const int n_emb  = 1 + D * K;
    if (row_id >= n_emb + D) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sh_red[8];

    if (row_id >= n_emb) {
        const int d = row_id - n_emb;
        float* dst = h_norm + static_cast<size_t>(d) * H;
        const int src_d = d + row_offset;
        if (d >= live_rows || src_d < 0 || src_d >= src_rows || draft_hidden == nullptr) {
            for (int i = tid; i < H; i += 256) dst[i] = 0.0f;
            return;
        }
        const __nv_bfloat16* src = draft_hidden + static_cast<size_t>(src_d) * H;
        float ss = 0.0f;
        for (int i = tid; i < H; i += 256) {
            const float v = __bfloat162float(src[i]);
            ss = fmaf(v, v, ss);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) sh_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? sh_red[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
            if (lane == 0) sh_red[0] = rsqrtf(s / static_cast<float>(H) + 1e-6f);
        }
        __syncthreads();
        const float inv = sh_red[0];
        for (int i = tid; i < H; i += 256) {
            dst[i] = __bfloat162float(src[i]) * inv;
        }
        return;
    }

    int32_t tok = (row_id == 0) ? root_tok : eff_ids[row_id - 1];
    if (tok < 0) tok = 0;
    if (V > 0 && tok >= V) tok = V - 1;
    const __nv_bfloat16* src = embed_tokens + static_cast<size_t>(tok) * H;
    float* dst = emb_norm + static_cast<size_t>(row_id) * H;

    float ss = 0.0f;
    float wt_raw = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = __bfloat162float(src[i]);
        ss = fmaf(v, v, ss);
        if (row_id > 0) wt_raw = fmaf(v, w_tok[i], wt_raw);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss     += __shfl_down_sync(0xffffffffu, ss, o);
        wt_raw += __shfl_down_sync(0xffffffffu, wt_raw, o);
    }
    if (lane == 0) sh_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) sh_red[0] = rsqrtf(s / static_cast<float>(H) + 1e-6f);
    }
    __syncthreads();
    const float inv = sh_red[0];
    for (int i = tid; i < H; i += 256) {
        dst[i] = __bfloat162float(src[i]) * inv;
    }
    if (row_id > 0) {
        __syncthreads();
        if (lane == 0) sh_red[warp] = wt_raw;
        __syncthreads();
        if (warp == 0) {
            float wsum = (lane < 8) ? sh_red[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) wsum += __shfl_down_sync(0xffffffffu, wsum, o);
            if (lane == 0) wt_out[row_id - 1] = wsum * inv;
        }
    }
}

// Reusable Zero-Spill Exact FP32 Tiled GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (+ optional bias[N])
// Tile: BM=16, BN=32, BK=16, 128 threads (8x16), 3.27 KB SMEM -> 100% SM saturation, 0 spills!
__global__ __launch_bounds__(128, 6)
void litetree_gemm_f32_nt_kernel(
    const float* __restrict__ X,    // [M, K]
    const float* __restrict__ W,    // [N, K]
    const float* __restrict__ bias, // [N] or nullptr
    float*       __restrict__ Y,    // [M, N]
    int M, int N, int K
) {
    const int n_base = static_cast<int>(blockIdx.x) * 32;
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    if (n_base >= N || m_base >= M) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int tx  = tid & 15; // 0..15 (cols: tx and tx+16)
    const int ty  = tid >> 4; // 0..7  (rows: ty and ty+8)

    __shared__ float sh_x[16][17];
    __shared__ float sh_w[32][17];

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        // Load sh_x[16][16] (2 loads/thread)
        {
            const int mr0 = ty;
            const int mr1 = ty + 8;
            const int kg  = k0 + tx;
            sh_x[mr0][tx] = (m_base + mr0 < M && kg < K) ? X[static_cast<size_t>(m_base + mr0) * K + kg] : 0.0f;
            sh_x[mr1][tx] = (m_base + mr1 < M && kg < K) ? X[static_cast<size_t>(m_base + mr1) * K + kg] : 0.0f;
        }
        // Load sh_w[32][16] (4 loads/thread)
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int nr = ty + p * 8;
            const int kg = k0 + tx;
            sh_w[nr][tx] = (n_base + nr < N && kg < K) ? W[static_cast<size_t>(n_base + nr) * K + kg] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float x0 = sh_x[ty][k];
            const float x1 = sh_x[ty + 8][k];
            const float w0 = sh_w[tx][k];
            const float w1 = sh_w[tx + 16][k];
            c00 = fmaf(x0, w0, c00);
            c01 = fmaf(x0, w1, c01);
            c10 = fmaf(x1, w0, c10);
            c11 = fmaf(x1, w1, c11);
        }
        __syncthreads();
    }

    const float b0 = (bias != nullptr && n_base + tx < N)      ? bias[n_base + tx]      : 0.0f;
    const float b1 = (bias != nullptr && n_base + tx + 16 < N) ? bias[n_base + tx + 16] : 0.0f;

    if (m_base + ty < M) {
        if (n_base + tx < N)      Y[static_cast<size_t>(m_base + ty) * N + (n_base + tx)]      = c00 + b0;
        if (n_base + tx + 16 < N) Y[static_cast<size_t>(m_base + ty) * N + (n_base + tx + 16)] = c01 + b1;
    }
    if (m_base + ty + 8 < M) {
        if (n_base + tx < N)      Y[static_cast<size_t>(m_base + ty + 8) * N + (n_base + tx)]      = c10 + b0;
        if (n_base + tx + 16 < N) Y[static_cast<size_t>(m_base + ty + 8) * N + (n_base + tx + 16)] = c11 + b1;
    }
}

// Wave 8C2: Zero-Spill TF32 Tensor-Core GEMM (`mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`) for LiteTree!
//   - `litetree_gemm_tf32_nt_kernel`: `BM=16, BN=32, BK=32`, 128 threads (4 warps), 0 bank conflicts -> 160 CTAs for Wv/Wu!
//   - `litetree_gemm_tf32_smallm_kernel`: `BM=16, BN=8, BK=128`, 128 threads (4 warps split-K) -> 4x CTAs for Wh/M/Wm!
//   - 10-bit mantissa + full FP32 exponent -> Gate 5B `max_abs < 1e-3` & 16/16 Tree16 parity with ~8x faster GEMMs!
__global__ __launch_bounds__(128, 4)
void litetree_gemm_tf32_nt_kernel(
    const float* __restrict__ X,    // [M, K]
    const float* __restrict__ W,    // [N, K]
    const float* __restrict__ bias, // [N] or nullptr
    float*       __restrict__ Y,    // [M, N]
    int M, int N, int K
) {
    const int n_base = static_cast<int>(blockIdx.x) * 32;
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    if (n_base >= N || m_base >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int tl   = lane & 3;  // 0..3

    // Stride 36 u32 = 144 B (16B aligned, 36 % 32 == 4 -> 0 bank conflicts!)
    __shared__ alignas(16) uint32_t sh_x[16][36];
    __shared__ alignas(16) uint32_t sh_w[32][36];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int lr  = tid >> 3;       // 0..15
    const int lc4 = (tid & 7) * 4;  // 0, 4, .., 28

    for (int k0 = 0; k0 < K; k0 += 32) {
        // Load sh_x[16][32] as TF32 (1 float4 / thread!)
        {
            const int mg = m_base + lr;
            const int kg = k0 + lc4;
            if (mg < M && kg + 3 < K) {
                const float4 fx = *reinterpret_cast<const float4*>(X + static_cast<size_t>(mg) * K + kg);
                *reinterpret_cast<uint4*>(&sh_x[lr][lc4]) = make_uint4(
                    solospec_f32_to_tf32(fx.x), solospec_f32_to_tf32(fx.y),
                    solospec_f32_to_tf32(fx.z), solospec_f32_to_tf32(fx.w));
            } else {
                uint32_t tmp[4] = {0u, 0u, 0u, 0u};
                if (mg < M) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (kg + j < K) tmp[j] = solospec_f32_to_tf32(X[static_cast<size_t>(mg) * K + kg + j]);
                    }
                }
                *reinterpret_cast<uint4*>(&sh_x[lr][lc4]) = make_uint4(tmp[0], tmp[1], tmp[2], tmp[3]);
            }
        }
        // Load sh_w[32][32] as TF32 (2 float4 / thread!)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int wr = p * 16 + lr;
            const int ng = n_base + wr;
            const int kg = k0 + lc4;
            if (ng < N && kg + 3 < K) {
                const float4 fw = *reinterpret_cast<const float4*>(W + static_cast<size_t>(ng) * K + kg);
                *reinterpret_cast<uint4*>(&sh_w[wr][lc4]) = make_uint4(
                    solospec_f32_to_tf32(fw.x), solospec_f32_to_tf32(fw.y),
                    solospec_f32_to_tf32(fw.z), solospec_f32_to_tf32(fw.w));
            } else {
                uint32_t tmp[4] = {0u, 0u, 0u, 0u};
                if (ng < N) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (kg + j < K) tmp[j] = solospec_f32_to_tf32(W[static_cast<size_t>(ng) * K + kg + j]);
                    }
                }
                *reinterpret_cast<uint4*>(&sh_w[wr][lc4]) = make_uint4(tmp[0], tmp[1], tmp[2], tmp[3]);
            }
        }
        __syncthreads();

        const int wr_base = warp * 8;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            const uint32_t a0 = sh_x[g][ks + tl];
            const uint32_t a1 = sh_x[g + 8][ks + tl];
            const uint32_t a2 = sh_x[g][ks + tl + 4];
            const uint32_t a3 = sh_x[g + 8][ks + tl + 4];
            const uint32_t b0 = sh_w[wr_base + g][ks + tl];
            const uint32_t b1 = sh_w[wr_base + g][ks + tl + 4];
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
        __syncthreads();
    }

    const int nc0 = n_base + warp * 8 + tl * 2;
    const int nc1 = nc0 + 1;
    const float b0 = (bias != nullptr && nc0 < N) ? bias[nc0] : 0.0f;
    const float b1 = (bias != nullptr && nc1 < N) ? bias[nc1] : 0.0f;
    const int mg0 = m_base + g;
    const int mg1 = m_base + g + 8;
    if (mg0 < M) {
        if (nc0 < N) Y[static_cast<size_t>(mg0) * N + nc0] = d0 + b0;
        if (nc1 < N) Y[static_cast<size_t>(mg0) * N + nc1] = d1 + b1;
    }
    if (mg1 < M) {
        if (nc0 < N) Y[static_cast<size_t>(mg1) * N + nc0] = d2 + b0;
        if (nc1 < N) Y[static_cast<size_t>(mg1) * N + nc1] = d3 + b1;
    }
}

__global__ __launch_bounds__(128, 4)
void litetree_gemm_tf32_smallm_kernel(
    const float* __restrict__ X,    // [M, K]
    const float* __restrict__ W,    // [N, K]
    const float* __restrict__ bias, // [N] or nullptr
    float*       __restrict__ Y,    // [M, N]
    int M, int N, int K
) {
    const int n_base = static_cast<int>(blockIdx.x) * 8;
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    if (n_base >= N || m_base >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (4 warps split K by 32!)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int tl   = lane & 3;  // 0..3

    union alignas(16) ShLtSm {
        struct {
            uint32_t x[16][132]; // 8,448 B (stride 132 -> 16B aligned, 0 bank conflicts!)
            uint32_t w[8][132];  // 4,224 B
        } k;
        float red[4][16][9];     // 2,304 B
    };
    __shared__ alignas(16) ShLtSm sh;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    // 128 threads load [16][128] = 512 float4s (4/thread) and [8][128] = 256 float4s (2/thread)
    const int lc4_row = tid >> 5;       // 0..3
    const int lc4_col = (tid & 31) * 4; // 0, 4, .., 124

    for (int k0 = 0; k0 < K; k0 += 128) {
        const int kg = k0 + lc4_col;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int mr = p * 4 + lc4_row;
            const int mg = m_base + mr;
            if (mg < M && kg + 3 < K) {
                const float4 fx = *reinterpret_cast<const float4*>(X + static_cast<size_t>(mg) * K + kg);
                *reinterpret_cast<uint4*>(&sh.k.x[mr][lc4_col]) = make_uint4(
                    solospec_f32_to_tf32(fx.x), solospec_f32_to_tf32(fx.y),
                    solospec_f32_to_tf32(fx.z), solospec_f32_to_tf32(fx.w));
            } else {
                uint32_t tmp[4] = {0u, 0u, 0u, 0u};
                if (mg < M) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (kg + j < K) tmp[j] = solospec_f32_to_tf32(X[static_cast<size_t>(mg) * K + kg + j]);
                    }
                }
                *reinterpret_cast<uint4*>(&sh.k.x[mr][lc4_col]) = make_uint4(tmp[0], tmp[1], tmp[2], tmp[3]);
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int nr = p * 4 + lc4_row;
            const int ng = n_base + nr;
            if (ng < N && kg + 3 < K) {
                const float4 fw = *reinterpret_cast<const float4*>(W + static_cast<size_t>(ng) * K + kg);
                *reinterpret_cast<uint4*>(&sh.k.w[nr][lc4_col]) = make_uint4(
                    solospec_f32_to_tf32(fw.x), solospec_f32_to_tf32(fw.y),
                    solospec_f32_to_tf32(fw.z), solospec_f32_to_tf32(fw.w));
            } else {
                uint32_t tmp[4] = {0u, 0u, 0u, 0u};
                if (ng < N) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (kg + j < K) tmp[j] = solospec_f32_to_tf32(W[static_cast<size_t>(ng) * K + kg + j]);
                    }
                }
                *reinterpret_cast<uint4*>(&sh.k.w[nr][lc4_col]) = make_uint4(tmp[0], tmp[1], tmp[2], tmp[3]);
            }
        }
        __syncthreads();

        const int wk = warp * 32;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            const int kc = wk + ks;
            const uint32_t a0 = sh.k.x[g][kc + tl];
            const uint32_t a1 = sh.k.x[g + 8][kc + tl];
            const uint32_t a2 = sh.k.x[g][kc + tl + 4];
            const uint32_t a3 = sh.k.x[g + 8][kc + tl + 4];
            const uint32_t b0 = sh.k.w[g][kc + tl];
            const uint32_t b1 = sh.k.w[g][kc + tl + 4];
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
        __syncthreads();
    }

    sh.red[warp][g][tl * 2 + 0]     = d0;
    sh.red[warp][g][tl * 2 + 1]     = d1;
    sh.red[warp][g + 8][tl * 2 + 0] = d2;
    sh.red[warp][g + 8][tl * 2 + 1] = d3;
    __syncthreads();

    const int mr = tid >> 3; // 0..15
    const int nl = tid & 7;  // 0..7
    const int mg = m_base + mr;
    const int ng = n_base + nl;
    if (mg < M && ng < N) {
        const float sum = (sh.red[0][mr][nl] + sh.red[1][mr][nl])
                        + (sh.red[2][mr][nl] + sh.red[3][mr][nl]);
        const float b = (bias != nullptr) ? bias[ng] : 0.0f;
        Y[static_cast<size_t>(mg) * N + ng] = sum + b;
    }
}

// Reusable Zero-Spill Exact FP32 LayerNorm: out[r, :] = LN(in[r, :], w, b, eps=1e-5f)
__global__ __launch_bounds__(256, 4)
void litetree_layernorm_rows_kernel(
    const float* __restrict__ in,  // [M, P]
    const float* __restrict__ w,   // [P]
    const float* __restrict__ b,   // [P]
    float*       __restrict__ out, // [M, P]
    int M, int P
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sh_red[8];

    const float* xr = in  + static_cast<size_t>(r) * P;
    float*       yr = out + static_cast<size_t>(r) * P;

    float sum = 0.0f;
    for (int i = tid; i < P; i += 256) sum += xr[i];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0) sh_red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) sh_red[0] = s / static_cast<float>(P);
    }
    __syncthreads();
    const float mean = sh_red[0];

    float var = 0.0f;
    for (int i = tid; i < P; i += 256) {
        const float df = xr[i] - mean;
        var = fmaf(df, df, var);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) var += __shfl_down_sync(0xffffffffu, var, o);
    if (lane == 0) sh_red[warp] = var;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) sh_red[0] = rsqrtf(s / static_cast<float>(P) + 1e-5f);
    }
    __syncthreads();
    const float inv = sh_red[0];

    for (int i = tid; i < P; i += 256) {
        yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
}

// Compute unary[d, k] = wt[d, k] + cross[r_prev] + cross[slots + r_next]
__global__ __launch_bounds__(32, 8)
void litetree_unary_kernel(
    const int32_t* __restrict__ eff_ids, // [D, K]
    const float*   __restrict__ wt,      // [D, K]
    const float*   __restrict__ cross,   // [2 * (K + 1)]
    float*         __restrict__ unary,   // [D, K]
    int D, int K, int32_t root_tok, int safe_mask,
    const SoloSpecPostCommitParams* __restrict__ d_params = nullptr
) {
    if (d_params != nullptr) root_tok = d_params->root_tok;
    const int d = static_cast<int>(blockIdx.x);
    const int k = static_cast<int>(threadIdx.x);
    if (d >= D || k >= K) return;
    const int slots = K + 1;
    const int32_t tok = eff_ids[static_cast<size_t>(d) * K + k];

    int r_prev = K;
    if (d == 0) {
        if (tok == root_tok) {
            r_prev = 0;
        } else if (K > 1 && tok == safe_mask) {
            r_prev = 1;
        }
    } else {
        const int32_t* prev_row = eff_ids + static_cast<size_t>(d - 1) * K;
        for (int j = 0; j < K; ++j) {
            if (prev_row[j] == tok) { r_prev = j; break; }
        }
    }

    int r_next = K;
    if (d + 1 < D) {
        const int32_t* nxt_row = eff_ids + static_cast<size_t>(d + 1) * K;
        for (int j = 0; j < K; ++j) {
            if (nxt_row[j] == tok) { r_next = j; break; }
        }
    }

    unary[static_cast<size_t>(d) * K + k] = wt[static_cast<size_t>(d) * K + k] + cross[r_prev] + cross[slots + r_next];
}

// Score all `(d, s)` slots (`D * (K + 1)` CTAs x 256 threads): MLP1+SiLU -> MLP2 -> q_vec -> sim -> Softmax!
__global__ __launch_bounds__(256, 4)
void litetree_score_slots_kernel(
    const int32_t* __restrict__ eff_ids,   // [D, K]
    const float*   __restrict__ eff_lp,    // [D, K]
    const float*   __restrict__ eff_none,  // [D]
    const float*   __restrict__ proj_h,    // [D, P]
    const float*   __restrict__ comp_h,    // [D, C]
    const float*   __restrict__ mod_v,     // [D, P]
    const float*   __restrict__ child_p,   // [D * K, P]
    const float*   __restrict__ u_ln,      // [1 + (D - 1) * K, P]
    const float*   __restrict__ unary,     // [D, K]
    const float*   __restrict__ gh,        // [P]
    const float*   __restrict__ mlp1_w,    // [M_dim, feat_dim]
    const float*   __restrict__ mlp1_b,    // [M_dim]
    const float*   __restrict__ mlp2_w,    // [K + 2, M_dim]
    const float*   __restrict__ mlp2_b,    // [K + 2]
    const float*   __restrict__ log_a,     // [D]
    const float*   __restrict__ T_tab,     // [D, K + 1, K]
    const float*   __restrict__ eq_tab,    // [D]
    const float*   __restrict__ bn_tab,    // [D]
    float*         __restrict__ out_scores,// [D, K + 1, K]
    int D, int K, int P, int C, int M_dim, int soft_carry_k, int32_t root_tok,
    const SoloSpecPostCommitParams* __restrict__ d_params = nullptr
) {
    if (d_params != nullptr) root_tok = d_params->root_tok;
    const int slots = K + 1;
    const int ds    = static_cast<int>(blockIdx.x);
    if (ds >= D * slots) return;
    const int d = ds / slots;
    const int s = ds - d * slots;
    const int tid = static_cast<int>(threadIdx.x);

    const size_t t_base = static_cast<size_t>(ds) * K;
    const bool valid_slot = ((d == 0) == (s == K));
    if (!valid_slot) {
        if (tid < K) out_scores[t_base + tid] = -1e9f;
        return;
    }

    const int feat_dim = (2 * K + 1 + D) + slots + 1 + slots + C;
    const int32_t par_tok = (d == 0) ? root_tok : eff_ids[static_cast<size_t>(d - 1) * K + s];
    const float   par_lp  = (d == 0) ? 0.0f     : eff_lp[static_cast<size_t>(d - 1) * K + s];
    const int     par_idx = (d == 0) ? 0        : (1 + (d - 1) * K + s);

    __shared__ float sh_feat[256];
    __shared__ float sh_m1[256];
    __shared__ float sh_m2[32];
    __shared__ float sh_q[512];
    __shared__ float sh_logits[32];
    __shared__ int   sh_par_rank;
    __shared__ float sh_soft_missing;

    if (tid == 0) {
        const int32_t* row_ids = eff_ids + static_cast<size_t>(d) * K;
        int pr = K;
        for (int k = 0; k < K; ++k) {
            if (row_ids[k] == par_tok) { pr = k; break; }
        }
        sh_par_rank = pr;

        const int k_soft = (soft_carry_k < K) ? soft_carry_k : K;
        float ssum = 0.0f;
        for (int k = 0; k < k_soft; ++k) ssum += __expf(eff_lp[static_cast<size_t>(d) * K + k]);
        sh_soft_missing = logf(fmaxf(1.0f - ssum, 1e-7f));
    }
    __syncthreads();

    // 1) Parallel feature vector assembly (exact layout matching score_host!)
    const int off_prev_lp  = K;
    const int off_soft     = 2 * K;
    const int off_d_oh     = 2 * K + 1;
    const int off_s_oh     = off_d_oh + D;
    const int off_par_lp   = off_s_oh + slots;
    const int off_pr_oh    = off_par_lp + 1;
    const int off_comp     = off_pr_oh + slots;

    if (tid < feat_dim) {
        float fv = 0.0f;
        if (tid < off_prev_lp) {
            fv = eff_lp[static_cast<size_t>(d) * K + tid];
        } else if (tid < off_soft) {
            const int k = tid - off_prev_lp;
            fv = (d == 0) ? 0.0f : eff_lp[static_cast<size_t>(d - 1) * K + k];
        } else if (tid == off_soft) {
            fv = sh_soft_missing;
        } else if (tid < off_s_oh) {
            fv = ((tid - off_d_oh) == d) ? 1.0f : 0.0f;
        } else if (tid < off_par_lp) {
            fv = ((tid - off_s_oh) == s) ? 1.0f : 0.0f;
        } else if (tid == off_par_lp) {
            fv = par_lp;
        } else if (tid < off_comp) {
            fv = ((tid - off_pr_oh) == sh_par_rank) ? 1.0f : 0.0f;
        } else {
            fv = comp_h[static_cast<size_t>(d) * C + (tid - off_comp)];
        }
        sh_feat[tid] = fv;
    }

    // 2) Parallel q_vec = u_ln[par_idx] * mod_v[d] + gh * proj_h[d]
    for (int i = tid; i < P; i += 256) {
        sh_q[i] = u_ln[static_cast<size_t>(par_idx) * P + i] * mod_v[static_cast<size_t>(d) * P + i]
                + gh[i] * proj_h[static_cast<size_t>(d) * P + i];
    }
    __syncthreads();

    // 3) MLP1 + SiLU (1 thread per output neuron)
    for (int o = tid; o < M_dim; o += 256) {
        const float* wr = mlp1_w + static_cast<size_t>(o) * feat_dim;
        float acc = mlp1_b[o];
        for (int i = 0; i < feat_dim; ++i) acc = fmaf(sh_feat[i], wr[i], acc);
        sh_m1[o] = acc / (1.0f + __expf(-acc));
    }
    __syncthreads();

    // 4) MLP2 (threads 0..K+1)
    if (tid < K + 2) {
        const float* wr = mlp2_w + static_cast<size_t>(tid) * M_dim;
        float acc = mlp2_b[tid];
        for (int i = 0; i < M_dim; ++i) acc = fmaf(sh_m1[i], wr[i], acc);
        sh_m2[tid] = acc;
    }
    __syncthreads();

    // 5) 8-warp parallel dot(sh_q, child_p[d, k]) + logit assembly
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_sqrt_p = rsqrtf(static_cast<float>(P));
    const float temp = __expf(fmaxf(-4.0f, fminf(4.0f, log_a[d] + sh_m2[K + 1])));

    for (int k = warp; k < K; k += 8) {
        const float* cp = child_p + (static_cast<size_t>(d) * K + k) * P;
        float dot = 0.0f;
        for (int i = lane; i < P; i += 32) {
            dot = fmaf(sh_q[i], cp[i], dot);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        if (lane == 0) {
            const float sim = dot * inv_sqrt_p;
            const float eq_term = (par_tok == eff_ids[static_cast<size_t>(d) * K + k]) ? eq_tab[d] : 0.0f;
            sh_logits[k] = eff_lp[static_cast<size_t>(d) * K + k] * temp
                         + sh_m2[k]
                         + T_tab[t_base + k]
                         + unary[static_cast<size_t>(d) * K + k]
                         + eq_term
                         + sim;
        }
    }
    if (tid == 0) {
        sh_logits[K] = eff_none[d] + bn_tab[d] + sh_m2[K];
    }
    __syncthreads();

    // 6) Exact log-softmax over slots = K + 1 entries (1 warp!)
    if (warp == 0) {
        const float lv = (lane < slots) ? sh_logits[lane] : -1e30f;
        float mx = lv;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float ex = (lane < slots) ? __expf(lv - mx) : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ex += __shfl_xor_sync(0xffffffffu, ex, o);
        const float lse = mx + logf(fmaxf(ex, 1e-30f));
        if (lane < K) {
            out_scores[t_base + lane] = lv - lse;
        }
    }
}

// ============================================================================
// 2h-w9c) Wave 9C Cut #5b — 4-Launch BF16 LiteTree + 1-Warp GPU Greedy Tree-Verify!
//   Drops LiteTree from 11 FP32/TF32 launches (`0.219 ms`) to 4 BF16 launches (`~0.06 ms`),
//   and moves greedy tree-verify + LiteTree + Tree-16 INSIDE the single main DualLane CUDA Graph!
// ============================================================================

// Launch 1/4: Fuses `prep_shift_meta` + `rmsnorm_emb_and_hidden (BF16)` + `unary` into ONE 337-CTA kernel!
__global__ __launch_bounds__(256, 4)
void litetree_w9c_prep_rmsnorm_bf16_kernel(
    const int32_t*       __restrict__ in_ids,        // [src_rows, K]
    const float*         __restrict__ in_lp,         // [src_rows, K]
    const float*         __restrict__ in_none_lp,    // [src_rows]
    const __nv_bfloat16* __restrict__ embed_tokens,  // [V, H] BF16
    const __nv_bfloat16* __restrict__ draft_hidden,  // [src_rows, H] BF16
    const float*         __restrict__ w_tok,         // [H] FP32
    const float*         __restrict__ cross,         // [2 * (K + 1)] FP32
    int32_t*             __restrict__ eff_ids,       // [D, K]
    float*               __restrict__ eff_lp,        // [D, K]
    float*               __restrict__ eff_none,      // [D]
    __nv_bfloat16*       __restrict__ emb_norm_bf16, // [1 + D * K, H] BF16
    float*               __restrict__ unary_out,     // [D, K] FP32
    __nv_bfloat16*       __restrict__ h_norm_bf16,   // [D, H] BF16
    int D, int K, int H, int V, int live_rows, int row_offset, int src_rows, int32_t root_tok, int safe_mask,
    const SoloSpecPostCommitParams* __restrict__ d_params = nullptr
) {
    if (d_params != nullptr) {
        row_offset = d_params->row_offset;
        src_rows   = d_params->src_rows;
        int rem    = src_rows - row_offset;
        if (rem < 0) rem = 0;
        int lv     = d_params->live_rows;
        if (lv < 0) lv = 0;
        if (lv > D) lv = D;
        if (lv > rem) lv = rem;
        live_rows  = lv;
        root_tok   = d_params->root_tok;
    }
    const int row_id = static_cast<int>(blockIdx.x);
    const int n_emb  = 1 + D * K;
    if (row_id >= n_emb + D) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sh_red[8];

    if (row_id >= n_emb) {
        const int d = row_id - n_emb;
        __nv_bfloat16* dst = h_norm_bf16 + static_cast<size_t>(d) * H;
        const int src_d = d + row_offset;
        if (d >= live_rows || src_d < 0 || src_d >= src_rows || draft_hidden == nullptr) {
            for (int i = tid * 8; i + 7 < H; i += 256 * 8) {
                *reinterpret_cast<uint4*>(dst + i) = make_uint4(0u, 0u, 0u, 0u);
            }
            return;
        }
        const __nv_bfloat16* src = draft_hidden + static_cast<size_t>(src_d) * H;
        float ss = 0.0f;
        for (int i = tid * 8; i + 7 < H; i += 256 * 8) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src + i));
            const auto* bv  = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(bv[p]);
                ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) sh_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? sh_red[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
            if (lane == 0) sh_red[0] = rsqrtf(s / static_cast<float>(H) + 1e-6f);
        }
        __syncthreads();
        const float inv = sh_red[0];
        for (int i = tid * 8; i + 7 < H; i += 256 * 8) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src + i));
            const auto* bv  = reinterpret_cast<const __nv_bfloat162*>(&raw);
            uint4 out_u4;
            auto* ov = reinterpret_cast<__nv_bfloat162*>(&out_u4);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(bv[p]);
                ov[p] = __floats2bfloat162_rn(f.x * inv, f.y * inv);
            }
            *reinterpret_cast<uint4*>(dst + i) = out_u4;
        }
        return;
    }

    int32_t tok = root_tok;
    int d_row = -1, k_col = -1;
    if (row_id > 0) {
        const int idx = row_id - 1;
        d_row = idx / K;
        k_col = idx - d_row * K;
        const int src_d = d_row + row_offset;
        const bool in_range = (src_d >= 0 && src_d < src_rows);
        tok = in_range ? in_ids[static_cast<size_t>(src_d) * K + k_col] : safe_mask;
        if (tid == 0) {
            eff_ids[idx] = tok;
            eff_lp[idx]  = in_range ? in_lp[static_cast<size_t>(src_d) * K + k_col] : -60.0f;
            if (k_col == 0) {
                eff_none[d_row] = in_range ? in_none_lp[src_d] : -60.0f;
            }
        }
    }
    int32_t clamped_tok = (tok < 0) ? 0 : ((V > 0 && tok >= V) ? (V - 1) : tok);
    const __nv_bfloat16* src = embed_tokens + static_cast<size_t>(clamped_tok) * H;
    __nv_bfloat16* dst = emb_norm_bf16 + static_cast<size_t>(row_id) * H;

    float ss = 0.0f;
    float wt_raw = 0.0f;
    for (int i = tid * 8; i + 7 < H; i += 256 * 8) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src + i));
        const auto* bv  = reinterpret_cast<const __nv_bfloat162*>(&raw);
        if (row_id > 0) {
            const float4 w0 = __ldg(reinterpret_cast<const float4*>(w_tok + i));
            const float4 w1 = __ldg(reinterpret_cast<const float4*>(w_tok + i + 4));
            const float2 f0 = __bfloat1622float2(bv[0]);
            const float2 f1 = __bfloat1622float2(bv[1]);
            const float2 f2 = __bfloat1622float2(bv[2]);
            const float2 f3 = __bfloat1622float2(bv[3]);
            ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss))));
            ss = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss))));
            wt_raw = fmaf(f0.x, w0.x, fmaf(f0.y, w0.y, fmaf(f1.x, w0.z, fmaf(f1.y, w0.w, wt_raw))));
            wt_raw = fmaf(f2.x, w1.x, fmaf(f2.y, w1.y, fmaf(f3.x, w1.z, fmaf(f3.y, w1.w, wt_raw))));
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(bv[p]);
                ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
            }
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss     += __shfl_down_sync(0xffffffffu, ss, o);
        wt_raw += __shfl_down_sync(0xffffffffu, wt_raw, o);
    }
    if (lane == 0) sh_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) sh_red[0] = rsqrtf(s / static_cast<float>(H) + 1e-6f);
    }
    __syncthreads();
    const float inv = sh_red[0];
    for (int i = tid * 8; i + 7 < H; i += 256 * 8) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src + i));
        const auto* bv  = reinterpret_cast<const __nv_bfloat162*>(&raw);
        uint4 out_u4;
        auto* ov = reinterpret_cast<__nv_bfloat162*>(&out_u4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(bv[p]);
            ov[p] = __floats2bfloat162_rn(f.x * inv, f.y * inv);
        }
        *reinterpret_cast<uint4*>(dst + i) = out_u4;
    }
    if (row_id > 0) {
        __syncthreads();
        if (lane == 0) sh_red[warp] = wt_raw;
        __syncthreads();
        if (warp == 0) {
            float wsum = (lane < 8) ? sh_red[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) wsum += __shfl_down_sync(0xffffffffu, wsum, o);
            if (lane == 0) {
                const int slots = K + 1;
                int r_prev = K;
                if (d_row == 0) {
                    if (tok == root_tok) r_prev = 0;
                    else if (K > 1 && tok == safe_mask) r_prev = 1;
                } else {
                    const int src_prev = (d_row - 1) + row_offset;
                    if (src_prev >= 0 && src_prev < src_rows) {
                        const int32_t* pr = in_ids + static_cast<size_t>(src_prev) * K;
                        for (int j = 0; j < K; ++j) { if (pr[j] == tok) { r_prev = j; break; } }
                    } else if (tok == safe_mask) {
                        r_prev = 0;
                    }
                }
                int r_next = K;
                if (d_row + 1 < D) {
                    const int src_next = (d_row + 1) + row_offset;
                    if (src_next >= 0 && src_next < src_rows) {
                        const int32_t* nr = in_ids + static_cast<size_t>(src_next) * K;
                        for (int j = 0; j < K; ++j) { if (nr[j] == tok) { r_next = j; break; } }
                    } else if (tok == safe_mask) {
                        r_next = 0;
                    }
                }
                unary_out[row_id - 1] = wsum * inv + cross[r_prev] + cross[slots + r_next];
            }
        }
    }
}

// Launch 2/4: Fused `[Wh; Wm]` BF16 Tensor-Core GEMM (`BM=16, BN=8, BK=128`, 4 warps split-K -> 0 spills!)
__global__ __launch_bounds__(128, 4)
void litetree_w9c_gemm_whm_bf16_kernel(
    const __nv_bfloat16* __restrict__ h_norm_bf16, // [D, H] BF16
    const __nv_bfloat16* __restrict__ Whm_bf16,    // [P + C, H] BF16
    float*               __restrict__ wh_tmp,      // [D, P] FP32
    float*               __restrict__ comp_h,      // [D, C] FP32
    int D, int P, int C, int H
) {
    const int n_base = static_cast<int>(blockIdx.x) * 8;
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    const int N_tot  = P + C;
    if (n_base >= N_tot || m_base >= D) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (4 warps split K by 32)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    union alignas(16) ShWhm {
        struct {
            __nv_bfloat16 x[16][136]; // 4,352 B (16B aligned, 0 bank conflicts!)
            __nv_bfloat16 w[8][136];  // 2,176 B
        } k;
        float red[4][16][9];          // 2,304 B
    };
    __shared__ alignas(16) ShWhm sh;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int ld_r = tid >> 4;       // 0..7
    const int ld_c = (tid & 15) * 8; // 0, 8, .., 120

    for (int k0 = 0; k0 < H; k0 += 128) {
        const int ng = n_base + ld_r;
        if (ng < N_tot && k0 + ld_c + 7 < H) {
            *reinterpret_cast<uint4*>(&sh.k.w[ld_r][ld_c]) =
                __ldg(reinterpret_cast<const uint4*>(Whm_bf16 + static_cast<size_t>(ng) * H + k0 + ld_c));
        } else {
            *reinterpret_cast<uint4*>(&sh.k.w[ld_r][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int mr = p * 8 + ld_r;
            const int mg = m_base + mr;
            if (mg < D && k0 + ld_c + 7 < H) {
                *reinterpret_cast<uint4*>(&sh.k.x[mr][ld_c]) =
                    __ldg(reinterpret_cast<const uint4*>(h_norm_bf16 + static_cast<size_t>(mg) * H + k0 + ld_c));
            } else {
                *reinterpret_cast<uint4*>(&sh.k.x[mr][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int wk = warp * 32;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int kc = wk + ks;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g][kc + tl * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g + 8][kc + tl * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g][kc + 8 + tl * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g + 8][kc + 8 + tl * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g][kc + tl * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g][kc + 8 + tl * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }

    sh.red[warp][g][tl * 2 + 0]     = d0;
    sh.red[warp][g][tl * 2 + 1]     = d1;
    sh.red[warp][g + 8][tl * 2 + 0] = d2;
    sh.red[warp][g + 8][tl * 2 + 1] = d3;
    __syncthreads();

    const int mr = tid >> 3; // 0..15
    const int nl = tid & 7;  // 0..7
    const int mg = m_base + mr;
    const int ng = n_base + nl;
    if (mg < D && ng < N_tot) {
        const float sum = (sh.red[0][mr][nl] + sh.red[1][mr][nl])
                        + (sh.red[2][mr][nl] + sh.red[3][mr][nl]);
        if (ng < P) {
            wh_tmp[static_cast<size_t>(mg) * P + ng] = sum;
        } else {
            comp_h[static_cast<size_t>(mg) * C + (ng - P)] = sum;
        }
    }
}

// Launch 3/4: Fused `[Wv; Wu]` BF16 TC GEMM (reads `emb_norm_bf16` ONCE for both!) + parallel `LN(wh_tmp) + M` CTAs!
__global__ __launch_bounds__(128, 4)
void litetree_w9c_gemm_wvu_and_m_bf16_kernel(
    const __nv_bfloat16* __restrict__ emb_norm_bf16, // [1 + D*K, H] BF16
    const __nv_bfloat16* __restrict__ Wvu_bf16,      // [2*P, H] BF16 ([Wv; Wu])
    float*               __restrict__ child_p,       // [D*K, P] FP32 (rows 1..D*K of emb_norm @ Wv^T)
    float*               __restrict__ u_tmp,         // [1+(D-1)*K, P] FP32 (rows 0..(D-1)*K of emb_norm @ Wu^T)
    const float*         __restrict__ wh_tmp,        // [D, P] FP32
    const float*         __restrict__ ln_h_w,        // [P] FP32
    const float*         __restrict__ ln_h_b,        // [P] FP32
    const __nv_bfloat16* __restrict__ M_bf16,        // [P, P] BF16
    const float*         __restrict__ g_bias,        // [P] FP32
    float*               __restrict__ proj_h,        // [D, P] FP32
    float*               __restrict__ mod_v,         // [D, P] FP32
    int D, int K, int P, int H, int n_m_tiles
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    union alignas(16) ShWvu {
        struct {
            __nv_bfloat16 x[16][72];  // 2,304 B
            __nv_bfloat16 wv[32][72]; // 4,608 B
            __nv_bfloat16 wu[32][72]; // 4,608 B
        } g;
        struct {
            float ph[256];            // 1,024 B
            float red[4];             //    16 B
        } ln;
    };
    __shared__ alignas(16) ShWvu sh;

    // Parallel tail band `blockIdx.y == n_m_tiles`: computes exact FP32 LN(wh_tmp) -> proj_h AND proj_h @ M^T + g -> mod_v!
    if (static_cast<int>(blockIdx.y) >= n_m_tiles) {
        for (int d = static_cast<int>(blockIdx.x); d < D; d += static_cast<int>(gridDim.x)) {
            const float* xr = wh_tmp + static_cast<size_t>(d) * P;
            float*       pr = proj_h + static_cast<size_t>(d) * P;
            float*       mr = mod_v  + static_cast<size_t>(d) * P;

            float sum = 0.0f;
            for (int i = tid; i < P; i += 128) {
                const float v = xr[i];
                sh.ln.ph[i] = v;
                sum += v;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
            if (lane == 0) sh.ln.red[warp] = sum;
            __syncthreads();
            if (warp == 0) {
                float s = (lane < 4) ? sh.ln.red[lane] : 0.0f;
                #pragma unroll
                for (int o = 2; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
                if (lane == 0) sh.ln.red[0] = s / static_cast<float>(P);
            }
            __syncthreads();
            const float mean = sh.ln.red[0];

            float var = 0.0f;
            for (int i = tid; i < P; i += 128) {
                const float df = sh.ln.ph[i] - mean;
                var = fmaf(df, df, var);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) var += __shfl_down_sync(0xffffffffu, var, o);
            if (lane == 0) sh.ln.red[warp] = var;
            __syncthreads();
            if (warp == 0) {
                float s = (lane < 4) ? sh.ln.red[lane] : 0.0f;
                #pragma unroll
                for (int o = 2; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
                if (lane == 0) sh.ln.red[0] = rsqrtf(s / static_cast<float>(P) + 1e-5f);
            }
            __syncthreads();
            const float inv = sh.ln.red[0];

            for (int i = tid; i < P; i += 128) {
                const float phv = (sh.ln.ph[i] - mean) * inv * ln_h_w[i] + ln_h_b[i];
                sh.ln.ph[i] = phv;
                pr[i]       = phv;
            }
            __syncthreads();

            for (int o = tid; o < P; o += 128) {
                const __nv_bfloat16* mw = M_bf16 + static_cast<size_t>(o) * P;
                float acc = g_bias[o];
                for (int i = 0; i + 7 < P; i += 8) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(mw + i));
                    const auto* bv  = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 w0 = __bfloat1622float2(bv[0]);
                    const float2 w1 = __bfloat1622float2(bv[1]);
                    const float2 w2 = __bfloat1622float2(bv[2]);
                    const float2 w3 = __bfloat1622float2(bv[3]);
                    acc = fmaf(sh.ln.ph[i + 0], w0.x, fmaf(sh.ln.ph[i + 1], w0.y, acc));
                    acc = fmaf(sh.ln.ph[i + 2], w1.x, fmaf(sh.ln.ph[i + 3], w1.y, acc));
                    acc = fmaf(sh.ln.ph[i + 4], w2.x, fmaf(sh.ln.ph[i + 5], w2.y, acc));
                    acc = fmaf(sh.ln.ph[i + 6], w3.x, fmaf(sh.ln.ph[i + 7], w3.y, acc));
                }
                mr[o] = acc;
            }
            __syncthreads();
        }
        return;
    }

    const int n_emb  = 1 + D * K;
    const int n_par  = 1 + (D - 1) * K;
    const int n_base = static_cast<int>(blockIdx.x) * 32;
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    if (n_base >= P || m_base >= n_emb) return;

    const int g  = lane >> 2;
    const int tl = lane & 3;
    const __nv_bfloat16* Wv_bf16 = Wvu_bf16;
    const __nv_bfloat16* Wu_bf16 = Wvu_bf16 + static_cast<size_t>(P) * H;

    float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;

    const int lr  = tid >> 3;      // 0..15
    const int lc8 = (tid & 7) * 8; // 0, 8, .., 56

    for (int k0 = 0; k0 < H; k0 += 64) {
        const int mg = m_base + lr;
        if (mg < n_emb && k0 + lc8 + 7 < H) {
            *reinterpret_cast<uint4*>(&sh.g.x[lr][lc8]) =
                __ldg(reinterpret_cast<const uint4*>(emb_norm_bf16 + static_cast<size_t>(mg) * H + k0 + lc8));
        } else {
            *reinterpret_cast<uint4*>(&sh.g.x[lr][lc8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int nr = p * 16 + lr;
            const int ng = n_base + nr;
            if (ng < P && k0 + lc8 + 7 < H) {
                *reinterpret_cast<uint4*>(&sh.g.wv[nr][lc8]) =
                    __ldg(reinterpret_cast<const uint4*>(Wv_bf16 + static_cast<size_t>(ng) * H + k0 + lc8));
                *reinterpret_cast<uint4*>(&sh.g.wu[nr][lc8]) =
                    __ldg(reinterpret_cast<const uint4*>(Wu_bf16 + static_cast<size_t>(ng) * H + k0 + lc8));
            } else {
                *reinterpret_cast<uint4*>(&sh.g.wv[nr][lc8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh.g.wu[nr][lc8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int wr = warp * 8;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const uint32_t a0  = *reinterpret_cast<const uint32_t*>(&sh.g.x[g][ks + tl * 2]);
            const uint32_t a1  = *reinterpret_cast<const uint32_t*>(&sh.g.x[g + 8][ks + tl * 2]);
            const uint32_t a2  = *reinterpret_cast<const uint32_t*>(&sh.g.x[g][ks + 8 + tl * 2]);
            const uint32_t a3  = *reinterpret_cast<const uint32_t*>(&sh.g.x[g + 8][ks + 8 + tl * 2]);
            const uint32_t bv0 = *reinterpret_cast<const uint32_t*>(&sh.g.wv[wr + g][ks + tl * 2]);
            const uint32_t bv1 = *reinterpret_cast<const uint32_t*>(&sh.g.wv[wr + g][ks + 8 + tl * 2]);
            const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&sh.g.wu[wr + g][ks + tl * 2]);
            const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&sh.g.wu[wr + g][ks + 8 + tl * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(dv0), "+f"(dv1), "+f"(dv2), "+f"(dv3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bv0), "r"(bv1));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(du0), "+f"(du1), "+f"(du2), "+f"(du3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bu0), "r"(bu1));
        }
        __syncthreads();
    }

    const int nc0 = n_base + warp * 8 + tl * 2;
    const int nc1 = nc0 + 1;
    const int mg0 = m_base + g;
    const int mg1 = m_base + g + 8;
    if (mg0 >= 1 && mg0 < n_emb) {
        if (nc0 < P) child_p[static_cast<size_t>(mg0 - 1) * P + nc0] = dv0;
        if (nc1 < P) child_p[static_cast<size_t>(mg0 - 1) * P + nc1] = dv1;
    }
    if (mg1 >= 1 && mg1 < n_emb) {
        if (nc0 < P) child_p[static_cast<size_t>(mg1 - 1) * P + nc0] = dv2;
        if (nc1 < P) child_p[static_cast<size_t>(mg1 - 1) * P + nc1] = dv3;
    }
    if (mg0 < n_par) {
        if (nc0 < P) u_tmp[static_cast<size_t>(mg0) * P + nc0] = du0;
        if (nc1 < P) u_tmp[static_cast<size_t>(mg0) * P + nc1] = du1;
    }
    if (mg1 < n_par) {
        if (nc0 < P) u_tmp[static_cast<size_t>(mg1) * P + nc0] = du2;
        if (nc1 < P) u_tmp[static_cast<size_t>(mg1) * P + nc1] = du3;
    }
}

// Launch 4/4: Inline `LN(u_tmp[par_idx])` + MLP1+SiLU + MLP2 + sim + log-softmax -> `d_scores`!
__global__ __launch_bounds__(256, 4)
void litetree_w9c_score_slots_lnu_kernel(
    const int32_t* __restrict__ eff_ids,   // [D, K]
    const float*   __restrict__ eff_lp,    // [D, K]
    const float*   __restrict__ eff_none,  // [D]
    const float*   __restrict__ proj_h,    // [D, P]
    const float*   __restrict__ comp_h,    // [D, C]
    const float*   __restrict__ mod_v,     // [D, P]
    const float*   __restrict__ child_p,   // [D * K, P]
    const float*   __restrict__ u_tmp,     // [1 + (D - 1) * K, P]
    const float*   __restrict__ ln_u_w,    // [P]
    const float*   __restrict__ ln_u_b,    // [P]
    const float*   __restrict__ unary,     // [D, K]
    const float*   __restrict__ gh,        // [P]
    const float*   __restrict__ mlp1_w,    // [M_dim, feat_dim]
    const float*   __restrict__ mlp1_b,    // [M_dim]
    const float*   __restrict__ mlp2_w,    // [K + 2, M_dim]
    const float*   __restrict__ mlp2_b,    // [K + 2]
    const float*   __restrict__ log_a,     // [D]
    const float*   __restrict__ T_tab,     // [D, K + 1, K]
    const float*   __restrict__ eq_tab,    // [D]
    const float*   __restrict__ bn_tab,    // [D]
    float*         __restrict__ out_scores,// [D, K + 1, K]
    int D, int K, int P, int C, int M_dim, int soft_carry_k, int32_t root_tok,
    const SoloSpecPostCommitParams* __restrict__ d_params = nullptr
) {
    if (d_params != nullptr) root_tok = d_params->root_tok;
    const int slots = K + 1;
    const int ds    = static_cast<int>(blockIdx.x);
    if (ds >= D * slots) return;
    const int d = ds / slots;
    const int s = ds - d * slots;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t t_base = static_cast<size_t>(ds) * K;
    const bool valid_slot = ((d == 0) == (s == K));
    if (!valid_slot) {
        if (tid < K) out_scores[t_base + tid] = -1e9f;
        return;
    }

    const int feat_dim = (2 * K + 1 + D) + slots + 1 + slots + C;
    const int32_t par_tok = (d == 0) ? root_tok : eff_ids[static_cast<size_t>(d - 1) * K + s];
    const float   par_lp  = (d == 0) ? 0.0f     : eff_lp[static_cast<size_t>(d - 1) * K + s];
    const int     par_idx = (d == 0) ? 0        : (1 + (d - 1) * K + s);

    __shared__ float sh_feat[256];
    __shared__ float sh_m1[256];
    __shared__ float sh_m2[32];
    __shared__ float sh_q[512];
    __shared__ float sh_logits[32];
    __shared__ float sh_red[8];
    __shared__ int   sh_par_rank;
    __shared__ float sh_soft_missing;

    if (tid == 0) {
        const int32_t* row_ids = eff_ids + static_cast<size_t>(d) * K;
        int pr = K;
        for (int k = 0; k < K; ++k) {
            if (row_ids[k] == par_tok) { pr = k; break; }
        }
        sh_par_rank = pr;
        const int k_soft = (soft_carry_k < K) ? soft_carry_k : K;
        float ssum = 0.0f;
        for (int k = 0; k < k_soft; ++k) ssum += __expf(eff_lp[static_cast<size_t>(d) * K + k]);
        sh_soft_missing = logf(fmaxf(1.0f - ssum, 1e-7f));
    }

    // Inline exact FP32 LayerNorm on `u_tmp[par_idx, 0..P-1]` -> `sh_q`!
    const float* ur = u_tmp + static_cast<size_t>(par_idx) * P;
    float usum = 0.0f;
    for (int i = tid; i < P; i += 256) {
        const float v = ur[i];
        sh_q[i] = v;
        usum += v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) usum += __shfl_down_sync(0xffffffffu, usum, o);
    if (lane == 0) sh_red[warp] = usum;
    __syncthreads();
    if (warp == 0) {
        float sv = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) sv += __shfl_down_sync(0xffffffffu, sv, o);
        if (lane == 0) sh_red[0] = sv / static_cast<float>(P);
    }
    __syncthreads();
    const float umean = sh_red[0];

    float uvar = 0.0f;
    for (int i = tid; i < P; i += 256) {
        const float df = sh_q[i] - umean;
        uvar = fmaf(df, df, uvar);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) uvar += __shfl_down_sync(0xffffffffu, uvar, o);
    if (lane == 0) sh_red[warp] = uvar;
    __syncthreads();
    if (warp == 0) {
        float sv = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) sv += __shfl_down_sync(0xffffffffu, sv, o);
        if (lane == 0) sh_red[0] = rsqrtf(sv / static_cast<float>(P) + 1e-5f);
    }
    __syncthreads();
    const float uinv = sh_red[0];

    // 1) Parallel feature vector assembly + fused `q_vec = LN(u_tmp) * mod_v + gh * proj_h`
    const int off_prev_lp  = K;
    const int off_soft     = 2 * K;
    const int off_d_oh     = 2 * K + 1;
    const int off_s_oh     = off_d_oh + D;
    const int off_par_lp   = off_s_oh + slots;
    const int off_pr_oh    = off_par_lp + 1;
    const int off_comp     = off_pr_oh + slots;

    if (tid < feat_dim) {
        float fv = 0.0f;
        if (tid < off_prev_lp) {
            fv = eff_lp[static_cast<size_t>(d) * K + tid];
        } else if (tid < off_soft) {
            const int k = tid - off_prev_lp;
            fv = (d == 0) ? 0.0f : eff_lp[static_cast<size_t>(d - 1) * K + k];
        } else if (tid == off_soft) {
            fv = sh_soft_missing;
        } else if (tid < off_s_oh) {
            fv = ((tid - off_d_oh) == d) ? 1.0f : 0.0f;
        } else if (tid < off_par_lp) {
            fv = ((tid - off_s_oh) == s) ? 1.0f : 0.0f;
        } else if (tid == off_par_lp) {
            fv = par_lp;
        } else if (tid < off_comp) {
            fv = ((tid - off_pr_oh) == sh_par_rank) ? 1.0f : 0.0f;
        } else {
            fv = comp_h[static_cast<size_t>(d) * C + (tid - off_comp)];
        }
        sh_feat[tid] = fv;
    }
    for (int i = tid; i < P; i += 256) {
        const float uln = (sh_q[i] - umean) * uinv * ln_u_w[i] + ln_u_b[i];
        sh_q[i] = uln * mod_v[static_cast<size_t>(d) * P + i]
                + gh[i] * proj_h[static_cast<size_t>(d) * P + i];
    }
    __syncthreads();

    // 2) MLP1 + SiLU
    for (int o = tid; o < M_dim; o += 256) {
        const float* wr = mlp1_w + static_cast<size_t>(o) * feat_dim;
        float acc = mlp1_b[o];
        for (int i = 0; i < feat_dim; ++i) acc = fmaf(sh_feat[i], wr[i], acc);
        sh_m1[o] = acc / (1.0f + __expf(-acc));
    }
    __syncthreads();

    // 3) MLP2
    if (tid < K + 2) {
        const float* wr = mlp2_w + static_cast<size_t>(tid) * M_dim;
        float acc = mlp2_b[tid];
        for (int i = 0; i < M_dim; ++i) acc = fmaf(sh_m1[i], wr[i], acc);
        sh_m2[tid] = acc;
    }
    __syncthreads();

    // 4) 8-warp parallel dot(sh_q, child_p[d, k]) + logit assembly
    const float inv_sqrt_p = rsqrtf(static_cast<float>(P));
    const float temp = __expf(fmaxf(-4.0f, fminf(4.0f, log_a[d] + sh_m2[K + 1])));

    for (int k = warp; k < K; k += 8) {
        const float* cp = child_p + (static_cast<size_t>(d) * K + k) * P;
        float dot = 0.0f;
        for (int i = lane; i < P; i += 32) {
            dot = fmaf(sh_q[i], cp[i], dot);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        if (lane == 0) {
            const float sim = dot * inv_sqrt_p;
            const float eq_term = (par_tok == eff_ids[static_cast<size_t>(d) * K + k]) ? eq_tab[d] : 0.0f;
            sh_logits[k] = eff_lp[static_cast<size_t>(d) * K + k] * temp
                         + sh_m2[k]
                         + T_tab[t_base + k]
                         + unary[static_cast<size_t>(d) * K + k]
                         + eq_term
                         + sim;
        }
    }
    if (tid == 0) {
        sh_logits[K] = eff_none[d] + bn_tab[d] + sh_m2[K];
    }
    __syncthreads();

    // 5) Exact log-softmax over slots = K + 1 entries (1 warp!)
    if (warp == 0) {
        const float lv = (lane < slots) ? sh_logits[lane] : -1e30f;
        float mx = lv;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float ex = (lane < slots) ? __expf(lv - mx) : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ex += __shfl_xor_sync(0xffffffffu, ex, o);
        const float lse = mx + logf(fmaxf(ex, 1e-30f));
        if (lane < K) {
            out_scores[t_base + lane] = lv - lse;
        }
    }
}

// Wave 9C Cut #5b-2: 1-Warp (`<<<1, 32>>>`) In-Graph GPU Greedy Tree-Verify!
// Bit-identical to `TreeVerifyPlan::verify_tree_greedy(d_ver_preds)`: populates `d_post_params`
// AND mapped `d_greedy_out` so LiteTree + Tree-16 run INSIDE the single main DualLane CUDA Graph!
__global__ __launch_bounds__(32, 1)
void solospec_gpu_greedy_tree_verify_kernel(
    const int32_t* __restrict__ d_ver_preds, // [T_ver] LM-Head argmax predictions
    const int32_t* __restrict__ d_tok_in,    // [T_ver] plan.token_ids
    const int32_t* __restrict__ d_parent,    // [T_ver] plan.parent_idx
    int T_ver,
    int B_d,
    SoloSpecPostCommitParams*   __restrict__ d_post_params,
    SoloSpecGpuGreedyVerifyOut* __restrict__ d_greedy_out
) {
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int32_t my_tok  = (lane < T_ver) ? d_tok_in[lane]    : -1;
    const int32_t my_par  = (lane < T_ver) ? d_parent[lane]    : -2;
    const int32_t my_pred = (lane < T_ver) ? d_ver_preds[lane] : -1;

    int32_t cur      = 0;
    int32_t n_acc    = 0;
    int32_t bonus    = 0;
    int32_t out_wp   = (lane == 0) ? 0 : 0;
    int32_t out_emit = 0;

    for (int step = 0; step < kTreeVerifyMaxNodes; ++step) {
        const int32_t want = __shfl_sync(0xffffffffu, my_pred, cur);
        const bool match = (lane > cur) && (lane < T_ver) && (my_par == cur) && (my_tok == want);
        const uint32_t m = __ballot_sync(0xffffffffu, match);
        if (lane == n_acc) out_emit = want;
        if (m == 0u) {
            bonus = want;
            break;
        }
        const int32_t child = __ffs(m) - 1;
        ++n_acc;
        if (lane == n_acc) out_wp = child;
        cur = child;
    }

    const int32_t n_commit = n_acc + 1;
    const int32_t live     = (B_d > n_commit) ? (B_d - n_commit) : 0;

    if (lane == 0) {
        if (d_post_params != nullptr) {
            d_post_params->row_offset = n_commit;
            d_post_params->live_rows  = live;
            d_post_params->root_tok   = bonus;
            d_post_params->src_rows   = B_d;
        }
        if (d_greedy_out != nullptr) {
            d_greedy_out->n_accept    = n_acc;
            d_greedy_out->n_commit    = n_commit;
            d_greedy_out->bonus_token = bonus;
            d_greedy_out->live_rows   = live;
        }
    }
    if (d_greedy_out != nullptr && lane < kTreeVerifyMaxNodes) {
        d_greedy_out->win_path[lane]       = (lane < n_commit) ? out_wp   : 0;
        d_greedy_out->emitted_tokens[lane] = (lane < n_commit) ? out_emit : 0;
    }
}

// ============================================================================
// 2i) Wave 6G Zero-Spill 1-CTA (256-thread) Exact Deterministic GPU Tree-16 Builder!
//     Bit-exact parity with CPU `build_solospec_tree16_after_bonus` (`after_bonus_mode=1`)
//     AND `OnePassLiteTreeHeadHost::best_first_tree_build` (`after_bonus_mode=0`)!
//     Writes compact 208-byte `SoloSpecGpuTreeOut` directly to mapped/pinned host memory!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void solospec_gpu_build_tree16_kernel(
    const float*   __restrict__ scores,         // [D, K+1, K] when use_litetree!=0 (else unused)
    const float*   __restrict__ marg_lp,        // [src_rows, K] when use_litetree==0 (else unused)
    const int32_t* __restrict__ cand_ids,       // [src_rows, K] (0-indexed from row_offset)
    const int32_t* __restrict__ d_bonus_tok,    // optional [1] device pointer for bonus_a (after_bonus_mode)
    int32_t                     root_tok_arg,   // fallback/explicit root token when d_bonus_tok == nullptr
    int                         D,              // max depth rows in scores
    int                         K,              // top-K (<= kSoloSpecMaxTopK)
    int                         live_rows,      // active rows (e.g. B_d for after_bonus, B_d - committed for shifted)
    int                         after_bonus_mode, // 1 = 2P after_bonus (expand next_d = depth+1 in 1..live-1); 0 = 1P shifted_root (expand level = depth in 0..live-1)
    int                         use_litetree,   // 1 = conditional scores[row, slot, r]; 0 = marginal marg_lp[row, r]
    int                         tree_size,      // target tree size (<= kTreeVerifyMaxNodes = 32)
    int32_t                     mask_id,
    SoloSpecGpuTreeOut* __restrict__ out,
    const SoloSpecPostCommitParams* __restrict__ d_params = nullptr
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int k_eff = (K < 1) ? 1 : ((K > kSoloSpecMaxTopK) ? kSoloSpecMaxTopK : K);
    if (d_params != nullptr) {
        live_rows    = d_params->live_rows;
        root_tok_arg = d_params->root_tok;
        if (use_litetree == 0 && after_bonus_mode == 0) {
            const int ro = d_params->row_offset;
            if (ro > 0) {
                if (marg_lp  != nullptr) marg_lp  += static_cast<size_t>(ro) * k_eff;
                if (cand_ids != nullptr) cand_ids += static_cast<size_t>(ro) * k_eff;
            }
        }
    }
    const int slots = k_eff + 1;
    const int cap   = (tree_size < 1) ? 1 : ((tree_size > kTreeVerifyMaxNodes) ? kTreeVerifyMaxNodes : tree_size);
    const int live  = (live_rows < D) ? live_rows : D;
    const int max_e = kTreeVerifyMaxNodes * kSoloSpecMaxTopK;

    __shared__ float   sh_edge_cost[kTreeVerifyMaxNodes * kSoloSpecMaxTopK];
    __shared__ uint8_t sh_edge_valid[kTreeVerifyMaxNodes * kSoloSpecMaxTopK];
    __shared__ int32_t sh_tok[kTreeVerifyMaxNodes];
    __shared__ int32_t sh_par[kTreeVerifyMaxNodes];
    __shared__ int32_t sh_dep[kTreeVerifyMaxNodes];
    __shared__ int32_t sh_slot[kTreeVerifyMaxNodes];
    __shared__ float   sh_cost[kTreeVerifyMaxNodes];
    __shared__ float   sh_red_c[8];
    __shared__ int32_t sh_red_i[8];
    __shared__ int32_t sh_win_i;
    __shared__ float   sh_win_c;
    __shared__ int32_t sh_cur_size;
    __shared__ int32_t sh_bonus_a;
    __shared__ int32_t sh_bonus_slot;

    for (int i = tid; i < max_e; i += 256) {
        sh_edge_valid[i] = 0u;
    }
    if (tid == 0) {
        const int32_t root_tok = (d_bonus_tok != nullptr) ? d_bonus_tok[0] : root_tok_arg;
        int bslot = k_eff;
        if (after_bonus_mode != 0 && use_litetree != 0 && live >= 1) {
            for (int k = 0; k < k_eff; ++k) {
                if (cand_ids[k] == root_tok) { bslot = k; break; }
            }
        }
        sh_bonus_a    = root_tok;
        sh_bonus_slot = bslot;
        sh_tok[0]     = root_tok;
        sh_par[0]     = -1;
        sh_dep[0]     = 0;
        sh_slot[0]    = bslot;
        sh_cost[0]    = 0.0f;
        sh_cur_size   = 1;
    }
    __syncthreads();

    auto offer_node = [&](int p) {
        const int row_d = (after_bonus_mode != 0) ? (sh_dep[p] + 1) : sh_dep[p];
        const bool row_ok = (after_bonus_mode != 0) ? (row_d >= 1 && row_d < live) : (row_d >= 0 && row_d < live);
        if (row_ok && tid < k_eff) {
            const float sc = (use_litetree != 0)
                ? scores[(static_cast<size_t>(row_d) * slots + sh_slot[p]) * k_eff + tid]
                : marg_lp[static_cast<size_t>(row_d) * k_eff + tid];
            if (sc > -1e8f) {
                sh_edge_cost[p * k_eff + tid]  = sh_cost[p] - sc;
                sh_edge_valid[p * k_eff + tid] = 1u;
            }
        }
    };

    // Offer children of root node 0
    offer_node(0);
    __syncthreads();

    // Deterministic best-first expansion up to `cap` nodes (tie-break: min cost, then min parent, then min rank!)
    // Since `idx = parent * k_eff + rank`, `idx < best_idx` is mathematically identical to `(parent, rank)` order!
    for (int step = 1; step < cap; ++step) {
        const int n_edges = step * k_eff;
        float   best_c = 3.402823466e+38f;
        int32_t best_i = 0x7fffffff;
        for (int idx = tid; idx < n_edges; idx += 256) {
            if (sh_edge_valid[idx] != 0u) {
                const float c = sh_edge_cost[idx];
                if (c < best_c || (c == best_c && idx < best_i)) {
                    best_c = c;
                    best_i = idx;
                }
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   oc = __shfl_down_sync(0xffffffffu, best_c, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, o);
            if (oc < best_c || (oc == best_c && oi < best_i)) {
                best_c = oc;
                best_i = oi;
            }
        }
        if (lane == 0) {
            sh_red_c[warp] = best_c;
            sh_red_i[warp] = best_i;
        }
        __syncthreads();
        if (warp == 0) {
            float   vc = (lane < 8) ? sh_red_c[lane] : 3.402823466e+38f;
            int32_t vi = (lane < 8) ? sh_red_i[lane] : 0x7fffffff;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float   oc = __shfl_down_sync(0xffffffffu, vc, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, vi, o);
                if (oc < vc || (oc == vc && oi < vi)) {
                    vc = oc;
                    vi = oi;
                }
            }
            if (lane == 0) {
                sh_win_i = vi;
                sh_win_c = vc;
            }
        }
        __syncthreads();

        const int32_t win_i = sh_win_i;
        if (win_i == 0x7fffffff) break;

        if (tid == 0) {
            const int best_p = win_i / k_eff;
            const int best_r = win_i - best_p * k_eff;
            const int row_d  = (after_bonus_mode != 0) ? (sh_dep[best_p] + 1) : sh_dep[best_p];
            sh_tok[step]         = cand_ids[static_cast<size_t>(row_d) * k_eff + best_r];
            sh_par[step]         = best_p;
            sh_dep[step]         = sh_dep[best_p] + 1;
            sh_slot[step]        = best_r;
            sh_cost[step]        = sh_win_c;
            sh_edge_valid[win_i] = 0u;
            sh_cur_size          = step + 1;
        }
        __syncthreads();

        offer_node(step);
        __syncthreads();
    }

    if (tid == 0) {
        int sz = sh_cur_size;
        while (sz < cap) {
            const int par = (sz - 1) / k_eff;
            sh_tok[sz] = mask_id;
            sh_par[sz] = par;
            sh_dep[sz] = sh_dep[par] + 1;
            ++sz;
        }
        sh_cur_size = sz;
        out->bonus_a    = sh_bonus_a;
        out->size       = sz;
        out->bonus_slot = sh_bonus_slot;
        out->pad0       = 0;
    }
    __syncthreads();

    if (tid < kTreeVerifyMaxNodes) {
        out->token_ids[tid]  = (tid < cap) ? sh_tok[tid] : mask_id;
        out->parent_idx[tid] = (tid < cap) ? sh_par[tid] : 0;
        out->depth[tid]      = (tid < cap) ? sh_dep[tid] : 0;
    }
}

// Smart split-K picker targeting ~128..256 CTAs (1-1.5 waves on 170 SMs) with minimum SK!
inline int choose_lora_sk(int R_tot, int K) {
    const int r_tiles = (R_tot + 7) / 8;
    const int n_k128  = K >> 7;
    if (r_tiles >= 128 || n_k128 <= 1) return 1;
    if (r_tiles * 2 >= 128 && n_k128 >= 2) return 2;
    if (r_tiles * 4 >= 128 && n_k128 >= 4) return 4;
    if (r_tiles * 8 >= 128 && n_k128 >= 8) return 8;
    if (n_k128 >= 16) return 16;
    if (n_k128 >= 8)  return 8;
    if (n_k128 >= 4)  return 4;
    if (n_k128 >= 2)  return 2;
    return 1;
}

// Unified launcher: BF16 Row-Selective LoRA (supports inline WHT-64 FP16 input & high-occupancy WARPS=2 for N<=2048!)
inline void solospec_lora_add_rows_bf16(
    const __nv_bfloat16* X,
    int x_row_start,
    const __nv_bfloat16* A, // [R, K]
    const __nv_bfloat16* B, // [N, R]
    __nv_bfloat16* Y,
    int y_row_start,
    int T_dr,
    int K,
    int N,
    int R,
    int col_offset,
    int ld_y,
    float scale,
    float* h_part_scratch,
    cudaStream_t stream,
    bool input_is_h64_fp16 = false,
    __nv_bfloat16* unrot_fallback = nullptr
) {
    if (T_dr <= 0 || R <= 0 || K <= 0 || N <= 0 || A == nullptr || B == nullptr) return;
    const __nv_bfloat16* xp = X + static_cast<size_t>(x_row_start) * K;
    __nv_bfloat16*       yp = Y + static_cast<size_t>(y_row_start) * ld_y + col_offset;

    const bool can_tc = ((K & 127) == 0) && ((R & 15) == 0) && ((N & 1) == 0)
                     && ((col_offset & 1) == 0) && ((ld_y & 1) == 0);
    if (can_tc) {
        const int sk      = choose_lora_sk(R, K);
        const int m_tiles = (T_dr + 15) / 16;
        const dim3 g1(static_cast<unsigned int>((R + 7) / 8), static_cast<unsigned int>(sk), static_cast<unsigned int>(m_tiles));
        if (input_is_h64_fp16) {
            solospec_lora_stage1_tc_kernel<true><<<g1, 128, 0, stream>>>(xp, A, h_part_scratch, T_dr, K, R, sk);
        } else {
            solospec_lora_stage1_tc_kernel<false><<<g1, 128, 0, stream>>>(xp, A, h_part_scratch, T_dr, K, R, sk);
        }
        if (N <= 2048) {
            const dim3 g2(static_cast<unsigned int>((N + 15) / 16), static_cast<unsigned int>(m_tiles));
            solospec_lora_stage2_multi_tc_kernel<2><<<g2, 64, 0, stream>>>(
                h_part_scratch, B, yp, ld_y, N, 0, nullptr, 0, 0, 0, nullptr, 0, 0, 0,
                T_dr, R, R, sk, scale);
        } else {
            const dim3 g2(static_cast<unsigned int>((N + 31) / 32), static_cast<unsigned int>(m_tiles));
            solospec_lora_stage2_multi_tc_kernel<4><<<g2, 128, 0, stream>>>(
                h_part_scratch, B, yp, ld_y, N, 0, nullptr, 0, 0, 0, nullptr, 0, 0, 0,
                T_dr, R, R, sk, scale);
        }
    } else {
        const __nv_bfloat16* x_use = xp;
        if (input_is_h64_fp16 && unrot_fallback != nullptr) {
            const int n_el = T_dr * K;
            solospec_fp16_wht64_inv_rows_to_bf16_kernel<<<((n_el >> 6) + 3) / 4, 128, 0, stream>>>(
                reinterpret_cast<const __half*>(xp), unrot_fallback, n_el);
            x_use = unrot_fallback;
        }
        solospec_lora_stage1_gemv_kernel<<<dim3(static_cast<unsigned int>((R + 3) / 4), static_cast<unsigned int>(T_dr)), 128, 0, stream>>>(
            x_use, A, h_part_scratch, T_dr, K, R);
        solospec_lora_stage2_add_gemv_kernel<<<dim3(static_cast<unsigned int>((N + 255) / 256), static_cast<unsigned int>(T_dr)), 256, 0, stream>>>(
            h_part_scratch, B, yp, T_dr, N, R, ld_y, scale);
    }
}

// ============================================================================
// 2k) Option B: Zero-Spill Blackwell sm_120a Early-Exit Draft Bridge Kernels
//     Exact 1:1 math parity with `EarlyExitDraftBridge.forward` in `train_solospec_m1_colab.py`:
//       1. `h_in   = sum_{s=0..3} (x4[:, s, :] * hc_gate[s, :])`   (FP32)
//       2. `h_norm = rms_norm_f32(h_in, 1e-6) * in_norm`           (FP32 + BF16 copy)
//       3. `mid    = bf16(silu(h_norm_bf @ W_gate^T) * (h_norm_bf @ W_up^T))`
//       4. `h      = h_norm + (mid @ W_down^T)`                    (FP32 residual)
//       5. `y_out  = bf16(rms_norm_f32(h, 1e-6) * out_norm)`       (BF16)
// ============================================================================

__global__ __launch_bounds__(256, 4)
void solospec_bridge_hc4_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x4,         // [B_d, 4, H] BF16
    const __nv_bfloat16* __restrict__ hc_gate,    // [4, H] BF16
    const float*         __restrict__ in_norm,    // [H] FP32
    float*               __restrict__ h_norm_f32, // [B_d, H] FP32
    __nv_bfloat16*       __restrict__ h_norm_bf,  // [B_d, H] BF16
    int B_d,
    int H,
    float eps
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B_d) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* xb = x4 + static_cast<size_t>(b) * 4 * H;
    float*               hf = h_norm_f32 + static_cast<size_t>(b) * H;
    __nv_bfloat16*       hb = h_norm_bf  + static_cast<size_t>(b) * H;

    float sum_sq = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            acc = fmaf(__bfloat162float(xb[static_cast<size_t>(s) * H + i]),
                       __bfloat162float(hc_gate[static_cast<size_t>(s) * H + i]),
                       acc);
        }
        hf[i] = acc;
        sum_sq = fmaf(acc, acc, sum_sq);
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
    }
    __shared__ float sh_warp[8];
    if (lane == 0) sh_warp[warp] = sum_sq;
    __syncthreads();

    float tot_sq = (lane < 8) ? sh_warp[lane] : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tot_sq += __shfl_xor_sync(0xffffffffu, tot_sq, o);
    }
    const float inv_rms = rsqrtf(tot_sq / static_cast<float>(H) + eps);

    for (int i = tid; i < H; i += 256) {
        const float v = hf[i] * inv_rms * in_norm[i];
        hf[i] = v;
        hb[i] = __float2bfloat16(v);
    }
}

// Fused Gate + Up BF16 Tensor-Core GEMM + SwiGLU: `mid[B_d, M] = bf16(silu(X @ Wg^T) * (X @ Wu^T))`
// Grid: dim3(M / 16, (B_d + 15) / 16), Block: 64 threads (2 warps, BN=16, BK=64), 0 B spills!
__global__ __launch_bounds__(64, 8)
void solospec_bridge_swiglu_gate_up_tc_kernel(
    const __nv_bfloat16* __restrict__ X,   // [B_d, K] BF16
    const __nv_bfloat16* __restrict__ Wg,  // [M, K] BF16
    const __nv_bfloat16* __restrict__ Wu,  // [M, K] BF16
    __nv_bfloat16*       __restrict__ Mid, // [B_d, M] BF16
    int B_d,
    int K,
    int M
) {
    const int n_cta  = static_cast<int>(blockIdx.x) * 16;
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    if (n_cta >= M || m_base >= B_d) return;

    const int tid    = static_cast<int>(threadIdx.x); // 0..63
    const int warp   = tid >> 5;                      // 0..1
    const int lane   = tid & 31;
    const int g      = lane >> 2;                     // 0..7
    const int tl     = lane & 3;                      // 0..3
    const int n_warp = n_cta + warp * 8;

    __shared__ alignas(16) __nv_bfloat16 sh_X[16][64];    // 2 KB
    __shared__ alignas(16) __nv_bfloat16 sh_Wg[2][8][64]; // 2 KB
    __shared__ alignas(16) __nv_bfloat16 sh_Wu[2][8][64]; // 2 KB

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    const uint64_t l2_pol = optc::kernels::optc_l2_evict_first_policy();

    for (int k0 = 0; k0 < K; k0 += 64) {
        // 1) 64 threads load sh_X[16][64] (128 uint4 -> 2 uint4 / thread, 100% coalesced)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 64 + tid;
            const int mr  = idx >> 3;
            const int kc  = (idx & 7) * 8;
            const int mg  = m_base + mr;
            if (mg < B_d) {
                *reinterpret_cast<uint4*>(&sh_X[mr][kc]) =
                    *reinterpret_cast<const uint4*>(X + static_cast<size_t>(mg) * K + k0 + kc);
            } else {
                *reinterpret_cast<uint4*>(&sh_X[mr][kc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // 2) Each warp loads sh_Wg[warp][8][64] & sh_Wu[warp][8][64] via streaming L2::evict_first loads
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 32 + lane;
            const int nr  = idx >> 3;
            const int kc  = (idx & 7) * 8;
            const int ng  = n_warp + nr;
            if (ng < M) {
                *reinterpret_cast<uint4*>(&sh_Wg[warp][nr][kc]) =
                    solospec_ldg_stream_u4(Wg + static_cast<size_t>(ng) * K + k0 + kc, l2_pol);
                *reinterpret_cast<uint4*>(&sh_Wu[warp][nr][kc]) =
                    solospec_ldg_stream_u4(Wu + static_cast<size_t>(ng) * K + k0 + kc, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(&sh_Wg[warp][nr][kc]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_Wu[warp][nr][kc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 3) 4 x m16n8k16 MMAs sharing sh_X loads across Gate & Up!
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const uint32_t a0  = *reinterpret_cast<const uint32_t*>(&sh_X[g][ks + tl * 2]);
            const uint32_t a1  = *reinterpret_cast<const uint32_t*>(&sh_X[g + 8][ks + tl * 2]);
            const uint32_t a2  = *reinterpret_cast<const uint32_t*>(&sh_X[g][ks + 8 + tl * 2]);
            const uint32_t a3  = *reinterpret_cast<const uint32_t*>(&sh_X[g + 8][ks + 8 + tl * 2]);
            const uint32_t bg0 = *reinterpret_cast<const uint32_t*>(&sh_Wg[warp][g][ks + tl * 2]);
            const uint32_t bg1 = *reinterpret_cast<const uint32_t*>(&sh_Wg[warp][g][ks + 8 + tl * 2]);
            const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&sh_Wu[warp][g][ks + tl * 2]);
            const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&sh_Wu[warp][g][ks + 8 + tl * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(g0), "+f"(g1), "+f"(g2), "+f"(g3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bg0), "r"(bg1)
            );
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(u0), "+f"(u1), "+f"(u2), "+f"(u3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bu0), "r"(bu1)
            );
        }
        __syncthreads();
    }

    auto swiglu_fn = [](float gv, float uv) -> float {
        const float gf = __bfloat162float(__float2bfloat16(gv));
        const float uf = __bfloat162float(__float2bfloat16(uv));
        return (gf / (1.0f + expf(-gf))) * uf;
    };

    const int nc = n_warp + tl * 2;
    if (nc + 1 < M) {
        const int mg0 = m_base + g;
        if (mg0 < B_d) {
            *reinterpret_cast<__nv_bfloat162*>(Mid + static_cast<size_t>(mg0) * M + nc) =
                __floats2bfloat162_rn(swiglu_fn(g0, u0), swiglu_fn(g1, u1));
        }
        const int mg1 = m_base + g + 8;
        if (mg1 < B_d) {
            *reinterpret_cast<__nv_bfloat162*>(Mid + static_cast<size_t>(mg1) * M + nc) =
                __floats2bfloat162_rn(swiglu_fn(g2, u2), swiglu_fn(g3, u3));
        }
    }
}

// Down-Projection BF16 Tensor-Core GEMM + In-Place FP32 Residual Add:
//   `h_res_f32[B_d, H] += (Mid[B_d, M] @ W_down[H, M]^T)`
// Grid: dim3(H / 8, (B_d + 15) / 16) -> 256 CTAs @ H=2048, Block: 32 threads (1 warp, BN=8, BK=64), 0 B spills!
__global__ __launch_bounds__(32, 16)
void solospec_bridge_down_res_tc_kernel(
    const __nv_bfloat16* __restrict__ Mid,       // [B_d, M] BF16
    const __nv_bfloat16* __restrict__ Wd,        // [H, M] BF16
    float*               __restrict__ h_res_f32, // [B_d, H] FP32 (in-place residual add!)
    int B_d,
    int M,
    int H
) {
    const int n_cta  = static_cast<int>(blockIdx.x) * 8;
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    if (n_cta >= H || m_base >= B_d) return;

    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    __shared__ alignas(16) __nv_bfloat16 sh_X[16][64]; // 2 KB
    __shared__ alignas(16) __nv_bfloat16 sh_W[8][64];  // 1 KB

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint64_t l2_pol = optc::kernels::optc_l2_evict_first_policy();

    for (int k0 = 0; k0 < M; k0 += 64) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = p * 32 + lane;
            const int mr  = idx >> 3;
            const int kc  = (idx & 7) * 8;
            const int mg  = m_base + mr;
            if (mg < B_d) {
                *reinterpret_cast<uint4*>(&sh_X[mr][kc]) =
                    *reinterpret_cast<const uint4*>(Mid + static_cast<size_t>(mg) * M + k0 + kc);
            } else {
                *reinterpret_cast<uint4*>(&sh_X[mr][kc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 32 + lane;
            const int nr  = idx >> 3;
            const int kc  = (idx & 7) * 8;
            const int ng  = n_cta + nr;
            if (ng < H) {
                *reinterpret_cast<uint4*>(&sh_W[nr][kc]) =
                    solospec_ldg_stream_u4(Wd + static_cast<size_t>(ng) * M + k0 + kc, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(&sh_W[nr][kc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncwarp();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_X[g][ks + tl * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_X[g + 8][ks + tl * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_X[g][ks + 8 + tl * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_X[g + 8][ks + 8 + tl * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_W[g][ks + tl * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_W[g][ks + 8 + tl * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
        __syncwarp();
    }

    const int nc = n_cta + tl * 2;
    if (nc + 1 < H) {
        const int mg0 = m_base + g;
        if (mg0 < B_d) {
            float2* hp = reinterpret_cast<float2*>(h_res_f32 + static_cast<size_t>(mg0) * H + nc);
            const float2 prev = *hp;
            *hp = make_float2(prev.x + __bfloat162float(__float2bfloat16(d0)),
                              prev.y + __bfloat162float(__float2bfloat16(d1)));
        }
        const int mg1 = m_base + g + 8;
        if (mg1 < B_d) {
            float2* hp = reinterpret_cast<float2*>(h_res_f32 + static_cast<size_t>(mg1) * H + nc);
            const float2 prev = *hp;
            *hp = make_float2(prev.x + __bfloat162float(__float2bfloat16(d2)),
                              prev.y + __bfloat162float(__float2bfloat16(d3)));
        }
    }
}

// General fallback kernels for arbitrary non-multiple-of-64 mini-model test dimensions
__global__ __launch_bounds__(128, 4)
void solospec_bridge_swiglu_gate_up_fallback_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Wg,
    const __nv_bfloat16* __restrict__ Wu,
    __nv_bfloat16*       __restrict__ Mid,
    int B_d, int K, int M
) {
    const int n = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int b = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (b >= B_d || n >= M) return;

    const __nv_bfloat16* xb  = X  + static_cast<size_t>(b) * K;
    const __nv_bfloat16* wgb = Wg + static_cast<size_t>(n) * K;
    const __nv_bfloat16* wub = Wu + static_cast<size_t>(n) * K;
    float ag = 0.0f, au = 0.0f;
    for (int k = lane; k < K; k += 32) {
        const float xv = __bfloat162float(xb[k]);
        ag = fmaf(xv, __bfloat162float(wgb[k]), ag);
        au = fmaf(xv, __bfloat162float(wub[k]), au);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ag += __shfl_xor_sync(0xffffffffu, ag, o);
        au += __shfl_xor_sync(0xffffffffu, au, o);
    }
    if (lane == 0) {
        const float gf = __bfloat162float(__float2bfloat16(ag));
        const float uf = __bfloat162float(__float2bfloat16(au));
        Mid[static_cast<size_t>(b) * M + n] = __float2bfloat16((gf / (1.0f + expf(-gf))) * uf);
    }
}

__global__ __launch_bounds__(128, 4)
void solospec_bridge_down_res_fallback_kernel(
    const __nv_bfloat16* __restrict__ Mid,
    const __nv_bfloat16* __restrict__ Wd,
    float*               __restrict__ h_res_f32,
    int B_d, int M, int H
) {
    const int n = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int b = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (b >= B_d || n >= H) return;

    const __nv_bfloat16* mb  = Mid + static_cast<size_t>(b) * M;
    const __nv_bfloat16* wdb = Wd  + static_cast<size_t>(n) * M;
    float acc = 0.0f;
    for (int k = lane; k < M; k += 32) {
        acc = fmaf(__bfloat162float(mb[k]), __bfloat162float(wdb[k]), acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, o);
    }
    if (lane == 0) {
        h_res_f32[static_cast<size_t>(b) * H + n] += __bfloat162float(__float2bfloat16(acc));
    }
}

// Final Bridge RMSNorm: `y_out[b, i] = bf16(rms_norm_f32(h_res_f32[b, :], eps) * out_norm[i])`
__global__ __launch_bounds__(256, 4)
void solospec_bridge_out_rmsnorm_kernel(
    const float*   __restrict__ h_res_f32, // [B_d, H] FP32
    const float*   __restrict__ out_norm,  // [H] FP32
    __nv_bfloat16* __restrict__ y_out,     // [B_d, H] BF16
    int B_d,
    int H,
    float eps
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B_d) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float*   hf = h_res_f32 + static_cast<size_t>(b) * H;
    __nv_bfloat16* yo = y_out     + static_cast<size_t>(b) * H;

    float sum_sq = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = hf[i];
        sum_sq = fmaf(v, v, sum_sq);
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
    }
    __shared__ float sh_warp[8];
    if (lane == 0) sh_warp[warp] = sum_sq;
    __syncthreads();

    float tot_sq = (lane < 8) ? sh_warp[lane] : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tot_sq += __shfl_xor_sync(0xffffffffu, tot_sq, o);
    }
    const float inv_rms = rsqrtf(tot_sq / static_cast<float>(H) + eps);

    for (int i = tid; i < H; i += 256) {
        yo[i] = __float2bfloat16(hf[i] * inv_rms * out_norm[i]);
    }
}

inline void launch_early_exit_bridge_kernels(
    const __nv_bfloat16* d_x4,
    const __nv_bfloat16* d_hc_gate,
    const float*         d_in_norm,
    const __nv_bfloat16* d_w_gate,
    const __nv_bfloat16* d_w_up,
    const __nv_bfloat16* d_w_down,
    const float*         d_out_norm,
    float*               d_h_norm_f32,
    __nv_bfloat16*       d_h_norm_bf,
    __nv_bfloat16*       d_mlp_mid,
    __nv_bfloat16*       d_y_out,
    int B_d,
    int H,
    int M,
    cudaStream_t stream,
    float eps = 1e-6f
) {
    if (B_d <= 0 || H <= 0 || M <= 0) return;
    solospec_bridge_hc4_rmsnorm_kernel<<<B_d, 256, 0, stream>>>(
        d_x4, d_hc_gate, d_in_norm, d_h_norm_f32, d_h_norm_bf, B_d, H, eps);

    const bool can_tc_gu = ((H & 63) == 0) && ((M & 15) == 0);
    const bool can_tc_dn = ((M & 63) == 0) && ((H & 7) == 0);
    const int  m_tiles   = (B_d + 15) / 16;

    if (can_tc_gu) {
        const dim3 grid_gu(static_cast<unsigned int>(M / 16), static_cast<unsigned int>(m_tiles));
        solospec_bridge_swiglu_gate_up_tc_kernel<<<grid_gu, 64, 0, stream>>>(
            d_h_norm_bf, d_w_gate, d_w_up, d_mlp_mid, B_d, H, M);
    } else {
        const dim3 grid_gu(static_cast<unsigned int>((M + 3) / 4), static_cast<unsigned int>(B_d));
        solospec_bridge_swiglu_gate_up_fallback_kernel<<<grid_gu, 128, 0, stream>>>(
            d_h_norm_bf, d_w_gate, d_w_up, d_mlp_mid, B_d, H, M);
    }

    if (can_tc_dn) {
        const dim3 grid_dn(static_cast<unsigned int>(H / 8), static_cast<unsigned int>(m_tiles));
        solospec_bridge_down_res_tc_kernel<<<grid_dn, 32, 0, stream>>>(
            d_mlp_mid, d_w_down, d_h_norm_f32, B_d, M, H);
    } else {
        const dim3 grid_dn(static_cast<unsigned int>((H + 3) / 4), static_cast<unsigned int>(B_d));
        solospec_bridge_down_res_fallback_kernel<<<grid_dn, 128, 0, stream>>>(
            d_mlp_mid, d_w_down, d_h_norm_f32, B_d, M, H);
    }

    solospec_bridge_out_rmsnorm_kernel<<<B_d, 256, 0, stream>>>(
        d_h_norm_f32, d_out_norm, d_y_out, B_d, H, eps);
}

} // namespace solospec_kernels

// ============================================================================
// 3. `OnePassLiteTreeHead` Host Scorer + Best-First Tree-16 Builder
// ============================================================================

struct SoloSpecLiteTreeConfig {
    int depth        = 16;
    int top_k        = 20;
    int hidden_size  = 2048;
    int proj_dim     = 256;
    int comp_dim     = 32;
    int mlp_dim      = 128;
    int soft_carry_k = 8;
    int mask_id      = 248063;
};

struct OnePassLiteTreeHeadHost {
    bool loaded = false;
    SoloSpecLiteTreeConfig cfg{};

    std::vector<float> Wh;          // [P, H]
    std::vector<float> ln_h_w;      // [P]
    std::vector<float> ln_h_b;      // [P]
    std::vector<float> Wm;          // [C, H]
    std::vector<float> Wu;          // [P, H]
    std::vector<float> ln_u_w;      // [P]
    std::vector<float> ln_u_b;      // [P]
    std::vector<float> Wv;          // [P, H]
    std::vector<float> M;           // [P, P]
    std::vector<float> g;           // [P]
    std::vector<float> gh;          // [P]
    std::vector<float> w_tok;       // [H]
    std::vector<float> cross;       // [2 * (K + 1)]
    std::vector<float> mlp1_w;      // [M_dim, feat_dim]
    std::vector<float> mlp1_b;      // [M_dim]
    std::vector<float> mlp2_w;      // [K + 2, M_dim]
    std::vector<float> mlp2_b;      // [K + 2]
    std::vector<float> log_a;       // [D]
    std::vector<float> T;           // [D, K + 1, K]
    std::vector<float> eq;          // [D]
    std::vector<float> bn;          // [D]

    size_t param_count() const {
        return Wh.size() + ln_h_w.size() + ln_h_b.size() + Wm.size()
             + Wu.size() + ln_u_w.size() + ln_u_b.size() + Wv.size()
             + M.size() + g.size() + gh.size() + w_tok.size() + cross.size()
             + mlp1_w.size() + mlp1_b.size() + mlp2_w.size() + mlp2_b.size()
             + log_a.size() + T.size() + eq.size() + bn.size();
    }

    void init_identity(const SoloSpecLiteTreeConfig& c) {
        cfg = c;
        const int D = cfg.depth, K = cfg.top_k, H = cfg.hidden_size;
        const int P = cfg.proj_dim, C = cfg.comp_dim, M_dim = cfg.mlp_dim;
        const int slots = K + 1;
        const int feat_dim = (2 * K + 1 + D) + slots + 1 + slots + C;
        Wh.assign(static_cast<size_t>(P) * H, 0.0f);
        ln_h_w.assign(P, 1.0f);
        ln_h_b.assign(P, 0.0f);
        Wm.assign(static_cast<size_t>(C) * H, 0.0f);
        Wu.assign(static_cast<size_t>(P) * H, 0.0f);
        ln_u_w.assign(P, 1.0f);
        ln_u_b.assign(P, 0.0f);
        Wv.assign(static_cast<size_t>(P) * H, 0.0f);
        M.assign(static_cast<size_t>(P) * P, 0.0f);
        g.assign(P, 1.0f);
        gh.assign(P, 0.0f);
        w_tok.assign(H, 0.0f);
        cross.assign(2 * slots, 0.0f);
        mlp1_w.assign(static_cast<size_t>(M_dim) * feat_dim, 0.0f);
        mlp1_b.assign(M_dim, 0.0f);
        mlp2_w.assign(static_cast<size_t>(K + 2) * M_dim, 0.0f);
        mlp2_b.assign(K + 2, 0.0f);
        log_a.assign(D, 0.0f);
        T.assign(static_cast<size_t>(D) * slots * K, 0.0f);
        eq.assign(D, 0.0f);
        bn.assign(D, 0.0f);
        loaded = true;
    }

    static inline void rms_norm_vec(const float* in, float* out, int n, float eps = 1e-6f) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += static_cast<double>(in[i]) * static_cast<double>(in[i]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
        for (int i = 0; i < n; ++i) out[i] = in[i] * inv;
    }

    static inline void layer_norm_vec(const float* in, const float* w, const float* b, float* out, int n, float eps = 1e-5f) {
        double mean = 0.0;
        for (int i = 0; i < n; ++i) mean += static_cast<double>(in[i]);
        mean /= static_cast<double>(n);
        double var = 0.0;
        for (int i = 0; i < n; ++i) {
            const double d = static_cast<double>(in[i]) - mean;
            var += d * d;
        }
        var /= static_cast<double>(n);
        const float inv = 1.0f / std::sqrt(static_cast<float>(var) + eps);
        for (int i = 0; i < n; ++i) {
            out[i] = (in[i] - static_cast<float>(mean)) * inv * w[i] + b[i];
        }
    }

    static inline void linear_vec(const float* x, const float* W, const float* bias, float* y, int out_f, int in_f) {
        for (int o = 0; o < out_f; ++o) {
            const float* wr = W + static_cast<size_t>(o) * in_f;
            float acc = (bias != nullptr) ? bias[o] : 0.0f;
            for (int i = 0; i < in_f; ++i) acc += x[i] * wr[i];
            y[o] = acc;
        }
    }

    template <typename EmbedLookupFn>
    std::vector<float> score_host(
        const int32_t* ids,
        const float*   lp,
        const float*   none_lp,
        const float*   hidden,
        int            live_rows,
        int32_t        root_tok,
        int            vocab_size,
        EmbedLookupFn&& embed_lookup
    ) const {
        const int D     = cfg.depth;
        const int K     = cfg.top_k;
        const int H     = cfg.hidden_size;
        const int P     = cfg.proj_dim;
        const int C     = cfg.comp_dim;
        const int M_dim = cfg.mlp_dim;
        const int slots = K + 1;
        const int feat_dim = (2 * K + 1 + D) + slots + 1 + slots + C;
        const int safe_mask = (vocab_size > 0) ? (cfg.mask_id % vocab_size) : 0;

        std::vector<float> out_scores(static_cast<size_t>(D) * slots * K, -1e9f);
        if (!loaded) {
            for (int d = 0; d < std::min(D, live_rows); ++d) {
                for (int s = 0; s < slots; ++s) {
                    const bool valid = ((d == 0) == (s == K));
                    if (!valid) continue;
                    for (int k = 0; k < K; ++k) {
                        out_scores[(static_cast<size_t>(d) * slots + s) * K + k] = lp[static_cast<size_t>(d) * K + k];
                    }
                }
            }
            return out_scores;
        }

        std::vector<int32_t> prev_ids(static_cast<size_t>(D) * K, safe_mask);
        std::vector<float>   prev_lp(static_cast<size_t>(D) * K, 0.0f);
        prev_ids[0] = root_tok;
        for (int d = 1; d < D; ++d) {
            for (int k = 0; k < K; ++k) {
                prev_ids[static_cast<size_t>(d) * K + k] = ids[static_cast<size_t>(d - 1) * K + k];
                prev_lp[static_cast<size_t>(d) * K + k]  = lp[static_cast<size_t>(d - 1) * K + k];
            }
        }

        std::vector<int32_t> parents(static_cast<size_t>(D) * slots, root_tok);
        std::vector<float>   parent_logp(static_cast<size_t>(D) * slots, 0.0f);
        for (int d = 1; d < D; ++d) {
            for (int k = 0; k < K; ++k) {
                parents[static_cast<size_t>(d) * slots + k]     = prev_ids[static_cast<size_t>(d) * K + k];
                parent_logp[static_cast<size_t>(d) * slots + k] = prev_lp[static_cast<size_t>(d) * K + k];
            }
            parents[static_cast<size_t>(d) * slots + K]     = root_tok;
            parent_logp[static_cast<size_t>(d) * slots + K] = 0.0f;
        }

        std::unordered_map<int32_t, std::vector<float>> emb_cache;
        auto get_norm_emb = [&](int32_t tok) -> const std::vector<float>& {
            int32_t t = std::max(0, std::min(tok, std::max(0, vocab_size - 1)));
            auto it = emb_cache.find(t);
            if (it != emb_cache.end()) return it->second;
            std::vector<float> raw(H), normed(H);
            embed_lookup(t, raw.data());
            rms_norm_vec(raw.data(), normed.data(), H);
            return emb_cache.emplace(t, std::move(normed)).first->second;
        };

        auto token_rank = [&](int32_t tok, const int32_t* row_k) -> int {
            for (int k = 0; k < K; ++k) {
                if (row_k[k] == tok) return k;
            }
            return K;
        };

        std::vector<float> h_norm(H), wh_tmp(P), proj_h(P), comp_h(C), mod_v(P), feat(feat_dim), m1(M_dim), m2(K + 2);
        std::vector<float> child_p(static_cast<size_t>(K) * P), unary(K), u_tmp(P), u_ln(P), q_vec(P);
        std::vector<float> neigh(2 * slots), logits_row(slots);
        const float inv_sqrt_p = 1.0f / std::sqrt(static_cast<float>(P));

        for (int d = 0; d < D; ++d) {
            const float h_gate = (d < live_rows) ? 1.0f : 0.0f;
            if (h_gate > 0.0f) {
                rms_norm_vec(hidden + static_cast<size_t>(d) * H, h_norm.data(), H);
            } else {
                std::fill(h_norm.begin(), h_norm.end(), 0.0f);
            }
            linear_vec(h_norm.data(), Wh.data(), nullptr, wh_tmp.data(), P, H);
            layer_norm_vec(wh_tmp.data(), ln_h_w.data(), ln_h_b.data(), proj_h.data(), P);
            linear_vec(h_norm.data(), Wm.data(), nullptr, comp_h.data(), C, H);
            linear_vec(proj_h.data(), M.data(), g.data(), mod_v.data(), P, P);

            const int32_t* row_ids = ids + static_cast<size_t>(d) * K;
            const int32_t* prv_row = prev_ids.data() + static_cast<size_t>(d) * K;
            const int32_t* nxt_row = (d + 1 < D) ? (ids + static_cast<size_t>(d + 1) * K) : nullptr;
            for (int k = 0; k < K; ++k) {
                const auto& ek = get_norm_emb(row_ids[k]);
                linear_vec(ek.data(), Wv.data(), nullptr, child_p.data() + static_cast<size_t>(k) * P, P, H);

                float wt = 0.0f;
                for (int i = 0; i < H; ++i) wt += ek[i] * w_tok[i];

                std::fill(neigh.begin(), neigh.end(), 0.0f);
                const int r_prev = token_rank(row_ids[k], prv_row);
                const int r_next = (nxt_row != nullptr) ? token_rank(row_ids[k], nxt_row) : K;
                neigh[r_prev]         = 1.0f;
                neigh[slots + r_next] = 1.0f;
                float cr = 0.0f;
                for (int i = 0; i < 2 * slots; ++i) cr += neigh[i] * cross[i];
                unary[k] = wt + cr;
            }

            const int k_soft = std::min(cfg.soft_carry_k, K);
            float soft_sum = 0.0f;
            for (int k = 0; k < k_soft; ++k) soft_sum += std::exp(lp[static_cast<size_t>(d) * K + k]);
            const float soft_missing = std::log(std::max(1.0f - soft_sum, 1e-7f));

            for (int s = 0; s < slots; ++s) {
                const bool valid_slot = ((d == 0) == (s == K));
                if (!valid_slot) continue;

                int p = 0;
                for (int k = 0; k < K; ++k) feat[p++] = lp[static_cast<size_t>(d) * K + k];
                for (int k = 0; k < K; ++k) feat[p++] = prev_lp[static_cast<size_t>(d) * K + k];
                feat[p++] = soft_missing;
                for (int dd = 0; dd < D; ++dd) feat[p++] = (dd == d) ? 1.0f : 0.0f;
                for (int ss = 0; ss < slots; ++ss) feat[p++] = (ss == s) ? 1.0f : 0.0f;
                feat[p++] = parent_logp[static_cast<size_t>(d) * slots + s];
                const int32_t par_tok = parents[static_cast<size_t>(d) * slots + s];
                const int par_rank = token_rank(par_tok, row_ids);
                for (int ss = 0; ss < slots; ++ss) feat[p++] = (ss == par_rank) ? 1.0f : 0.0f;
                for (int c = 0; c < C; ++c) feat[p++] = comp_h[c];

                linear_vec(feat.data(), mlp1_w.data(), mlp1_b.data(), m1.data(), M_dim, feat_dim);
                for (int i = 0; i < M_dim; ++i) m1[i] = m1[i] / (1.0f + std::exp(-m1[i]));
                linear_vec(m1.data(), mlp2_w.data(), mlp2_b.data(), m2.data(), K + 2, M_dim);

                const auto& ep = get_norm_emb(par_tok);
                linear_vec(ep.data(), Wu.data(), nullptr, u_tmp.data(), P, H);
                layer_norm_vec(u_tmp.data(), ln_u_w.data(), ln_u_b.data(), u_ln.data(), P);
                for (int i = 0; i < P; ++i) q_vec[i] = u_ln[i] * mod_v[i] + gh[i] * proj_h[i];

                const float temp = std::exp(std::max(-4.0f, std::min(4.0f, log_a[d] + m2[K + 1])));
                const size_t t_base = (static_cast<size_t>(d) * slots + s) * K;
                float mx = -1e30f;
                for (int k = 0; k < K; ++k) {
                    const float* cp = child_p.data() + static_cast<size_t>(k) * P;
                    float sim = 0.0f;
                    for (int i = 0; i < P; ++i) sim += q_vec[i] * cp[i];
                    sim *= inv_sqrt_p;
                    const float eq_term = (par_tok == row_ids[k]) ? eq[d] : 0.0f;
                    const float lg = lp[static_cast<size_t>(d) * K + k] * temp + m2[k] + T[t_base + k] + unary[k] + eq_term + sim;
                    logits_row[k] = lg;
                    if (lg > mx) mx = lg;
                }
                const float res_lg = none_lp[d] + bn[d] + m2[K];
                logits_row[K] = res_lg;
                if (res_lg > mx) mx = res_lg;

                double sum_e = 0.0;
                for (int c = 0; c < slots; ++c) sum_e += std::exp(static_cast<double>(logits_row[c] - mx));
                const float lse = mx + static_cast<float>(std::log(std::max(sum_e, 1e-30)));

                for (int k = 0; k < K; ++k) {
                    out_scores[t_base + k] = logits_row[k] - lse;
                }
            }
        }
        return out_scores;
    }

    static TreeVerifyPlan best_first_tree_build(
        const float*   scores,
        const int32_t* candidates,
        int            D,
        int            K,
        int            live_rows,
        int32_t        root_tok,
        int            tree_size = 16,
        int32_t        mask_id   = 248063
    ) {
        const int live  = std::min(live_rows, D);
        const int slots = K + 1;
        const int cap   = std::max(1, std::min(tree_size, kTreeVerifyMaxNodes));

        std::vector<int32_t> tokens;
        std::vector<int32_t> parents;
        std::vector<int32_t> depths;
        tokens.reserve(cap);
        parents.reserve(cap);
        depths.reserve(cap);
        tokens.push_back(root_tok);
        parents.push_back(-1);
        depths.push_back(0);

        struct HeapItem {
            float cost;
            int   parent;
            int   rank;
            bool operator>(const HeapItem& o) const {
                if (cost != o.cost) return cost > o.cost;
                if (parent != o.parent) return parent > o.parent;
                return rank > o.rank;
            }
        };
        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;

        auto offer = [&](int parent, int slot, float cost) {
            const int level = depths[static_cast<size_t>(parent)];
            if (level < live) {
                const float* row = scores + (static_cast<size_t>(level) * slots + slot) * K;
                for (int r = 0; r < K; ++r) {
                    if (row[r] > -1e8f) {
                        pq.push(HeapItem{cost - row[r], parent, r});
                    }
                }
            }
        };

        offer(0, K, 0.0f);
        while (!pq.empty() && static_cast<int>(tokens.size()) < cap) {
            const HeapItem cur = pq.top();
            pq.pop();
            const int level = depths[static_cast<size_t>(cur.parent)];
            tokens.push_back(candidates[static_cast<size_t>(level) * K + cur.rank]);
            parents.push_back(cur.parent);
            depths.push_back(level + 1);
            offer(static_cast<int>(tokens.size()) - 1, cur.rank, cur.cost);
        }
        while (static_cast<int>(tokens.size()) < cap) {
            const int par = (static_cast<int>(tokens.size()) - 1) / std::max(K, 1);
            tokens.push_back(mask_id);
            parents.push_back(par);
            depths.push_back(depths[static_cast<size_t>(par)] + 1);
        }
        return TreeVerifyPlan::from_topology(tokens, parents);
    }
};

// ============================================================================
// 3b. Wave 6E GPU-Resident `OnePassLiteTreeHeadGpu` (`118 ms -> < 0.15 ms`, ~1000x!)
//     Exact FP32 parity with `OnePassLiteTreeHeadHost::score_host` (`max_abs < 1e-4`),
//     supports shifted True One-Pass inputs (`row_offset`, `src_rows`, `live_rows < D`)!
// ============================================================================
struct OnePassLiteTreeHeadGpu {
    bool loaded = false;
    SoloSpecLiteTreeConfig cfg{};

    // Single contiguous FP32 GPU weight slab (~6.9 MiB) + Wave 9C BF16 packed weight slab (~3.4 MiB)
    float*         d_weight_slab      = nullptr;
    size_t         weight_bytes       = 0;
    __nv_bfloat16* d_bf16_weight_slab = nullptr;
    size_t         bf16_weight_bytes  = 0;
    const __nv_bfloat16* d_Whm_bf16   = nullptr; // [P + C, H] BF16 = [Wh; Wm]
    const __nv_bfloat16* d_Wvu_bf16   = nullptr; // [2 * P, H] BF16 = [Wv; Wu]
    const __nv_bfloat16* d_M_bf16     = nullptr; // [P, P]     BF16 = M

    const float* d_Wh     = nullptr;
    const float* d_ln_h_w = nullptr;
    const float* d_ln_h_b = nullptr;
    const float* d_Wm     = nullptr;
    const float* d_Wu     = nullptr;
    const float* d_ln_u_w = nullptr;
    const float* d_ln_u_b = nullptr;
    const float* d_Wv     = nullptr;
    const float* d_M      = nullptr;
    const float* d_g      = nullptr;
    const float* d_gh     = nullptr;
    const float* d_w_tok  = nullptr;
    const float* d_cross  = nullptr;
    const float* d_mlp1_w = nullptr;
    const float* d_mlp1_b = nullptr;
    const float* d_mlp2_w = nullptr;
    const float* d_mlp2_b = nullptr;
    const float* d_log_a  = nullptr;
    const float* d_T      = nullptr;
    const float* d_eq     = nullptr;
    const float* d_bn     = nullptr;

    // Single contiguous GPU scratch slab (~3.8 MiB) + pinned host score buffer (27 KiB)
    uint8_t* d_scratch_slab  = nullptr;
    size_t   scratch_bytes   = 0;
    int32_t* d_eff_ids       = nullptr; // [D, K]
    float*   d_eff_lp        = nullptr; // [D, K]
    float*   d_eff_none      = nullptr; // [D]
    float*   d_emb_norm      = nullptr; // [1 + D * K, H]
    float*   d_wt            = nullptr; // [D * K]
    float*   d_h_norm        = nullptr; // [D, H]
    float*   d_wh_tmp        = nullptr; // [D, P]
    float*   d_proj_h        = nullptr; // [D, P]
    float*   d_comp_h        = nullptr; // [D, C]
    float*   d_mod_v         = nullptr; // [D, P]
    float*   d_child_p       = nullptr; // [D * K, P]
    float*   d_u_tmp         = nullptr; // [1 + (D - 1) * K, P]
    float*   d_u_ln          = nullptr; // [1 + (D - 1) * K, P]
    float*   d_unary         = nullptr; // [D, K]
    float*   d_scores        = nullptr; // [D, K + 1, K]
    float*   h_scores_pinned = nullptr; // [D, K + 1, K]

    OnePassLiteTreeHeadGpu() = default;
    ~OnePassLiteTreeHeadGpu() { release(); }
    OnePassLiteTreeHeadGpu(const OnePassLiteTreeHeadGpu&) = delete;
    OnePassLiteTreeHeadGpu& operator=(const OnePassLiteTreeHeadGpu&) = delete;

    size_t vram_bytes() const { return weight_bytes + bf16_weight_bytes + scratch_bytes; }

    void release() {
        if (d_weight_slab)      { cudaFree(d_weight_slab);       d_weight_slab = nullptr; }
        if (d_bf16_weight_slab) { cudaFree(d_bf16_weight_slab);  d_bf16_weight_slab = nullptr; }
        if (d_scratch_slab)     { cudaFree(d_scratch_slab);      d_scratch_slab = nullptr; }
        if (h_scores_pinned)    { cudaFreeHost(h_scores_pinned); h_scores_pinned = nullptr; }
        d_Wh = d_ln_h_w = d_ln_h_b = d_Wm = d_Wu = d_ln_u_w = d_ln_u_b = d_Wv = nullptr;
        d_M = d_g = d_gh = d_w_tok = d_cross = d_mlp1_w = d_mlp1_b = d_mlp2_w = d_mlp2_b = nullptr;
        d_log_a = d_T = d_eq = d_bn = nullptr;
        d_Whm_bf16 = d_Wvu_bf16 = d_M_bf16 = nullptr;
        d_eff_ids = nullptr;
        d_eff_lp = d_eff_none = d_emb_norm = d_wt = d_h_norm = d_wh_tmp = d_proj_h = d_comp_h = nullptr;
        d_mod_v = d_child_p = d_u_tmp = d_u_ln = d_unary = d_scores = nullptr;
        weight_bytes      = 0;
        bf16_weight_bytes = 0;
        scratch_bytes     = 0;
        loaded            = false;
    }

    void upload_from_host(const OnePassLiteTreeHeadHost& host) {
        release();
        if (!host.loaded) return;
        cfg = host.cfg;
        const int D     = cfg.depth;
        const int K     = cfg.top_k;
        const int H     = cfg.hidden_size;
        const int P     = cfg.proj_dim;
        const int C     = cfg.comp_dim;
        const int M_dim = cfg.mlp_dim;
        const int slots = K + 1;
        const int feat_dim = (2 * K + 1 + D) + slots + 1 + slots + C;
        if (D <= 0 || K <= 0 || K > 24 || P <= 0 || P > 512 || M_dim <= 0 || M_dim > 256 || feat_dim > 256) {
            return; // Out of SMEM bounds -> stay unloaded (CPU fallback)
        }

        struct WItem {
            const std::vector<float>* src;
            const float**             dst;
            size_t                    off;
        };
        std::vector<WItem> items;
        items.reserve(21);
        auto align16_f = [](size_t n) -> size_t { return (n + 15ULL) & ~15ULL; };
        size_t w_cur = 0;
        auto push_w = [&](const std::vector<float>& v, const float** dst) {
            w_cur = align16_f(w_cur);
            items.push_back(WItem{&v, dst, w_cur});
            w_cur += v.size();
        };

        push_w(host.Wh,     &d_Wh);
        push_w(host.ln_h_w, &d_ln_h_w);
        push_w(host.ln_h_b, &d_ln_h_b);
        push_w(host.Wm,     &d_Wm);
        push_w(host.Wu,     &d_Wu);
        push_w(host.ln_u_w, &d_ln_u_w);
        push_w(host.ln_u_b, &d_ln_u_b);
        push_w(host.Wv,     &d_Wv);
        push_w(host.M,      &d_M);
        push_w(host.g,      &d_g);
        push_w(host.gh,     &d_gh);
        push_w(host.w_tok,  &d_w_tok);
        push_w(host.cross,  &d_cross);
        push_w(host.mlp1_w, &d_mlp1_w);
        push_w(host.mlp1_b, &d_mlp1_b);
        push_w(host.mlp2_w, &d_mlp2_w);
        push_w(host.mlp2_b, &d_mlp2_b);
        push_w(host.log_a,  &d_log_a);
        push_w(host.T,      &d_T);
        push_w(host.eq,     &d_eq);
        push_w(host.bn,     &d_bn);

        const size_t total_f = align16_f(w_cur);
        std::vector<float> h_blob(total_f, 0.0f);
        for (const auto& it : items) {
            if (!it.src->empty()) {
                std::memcpy(h_blob.data() + it.off, it.src->data(), it.src->size() * sizeof(float));
            }
        }
        weight_bytes = total_f * sizeof(float);
        auto ck = [](cudaError_t e, const char* what) {
            if (e != cudaSuccess) {
                throw std::runtime_error(std::string("OnePassLiteTreeHeadGpu CUDA error (") + what + "): " + cudaGetErrorString(e));
            }
        };
        ck(cudaMalloc(&d_weight_slab, weight_bytes), "d_weight_slab");
        ck(cudaMemcpy(d_weight_slab, h_blob.data(), weight_bytes, cudaMemcpyHostToDevice), "upload weights");
        for (const auto& it : items) {
            *it.dst = d_weight_slab + it.off;
        }

        // Wave 9C Cut #5b: Pack BF16 copies of `[Wh; Wm]`, `[Wv; Wu]`, and `M` for 4-launch BF16 TC LiteTree!
        {
            auto f32_to_bf16_u16 = [](float f) -> uint16_t {
                uint32_t bits = 0;
                std::memcpy(&bits, &f, 4);
                const uint32_t lsb = (bits >> 16) & 1u;
                bits += 0x7FFFu + lsb;
                return static_cast<uint16_t>(bits >> 16);
            };
            auto align32_u16 = [](size_t n) -> size_t { return (n + 31ULL) & ~31ULL; };
            const size_t n_whm = static_cast<size_t>(P + C) * H;
            const size_t n_wvu = static_cast<size_t>(2 * P) * H;
            const size_t n_m   = static_cast<size_t>(P) * P;
            const size_t off_whm = 0;
            const size_t off_wvu = align32_u16(off_whm + n_whm);
            const size_t off_m   = align32_u16(off_wvu + n_wvu);
            const size_t tot_bf  = align32_u16(off_m + n_m);
            std::vector<uint16_t> h_bf(tot_bf, 0u);
            for (size_t i = 0; i < host.Wh.size(); ++i) h_bf[off_whm + i] = f32_to_bf16_u16(host.Wh[i]);
            for (size_t i = 0; i < host.Wm.size(); ++i) h_bf[off_whm + static_cast<size_t>(P) * H + i] = f32_to_bf16_u16(host.Wm[i]);
            for (size_t i = 0; i < host.Wv.size(); ++i) h_bf[off_wvu + i] = f32_to_bf16_u16(host.Wv[i]);
            for (size_t i = 0; i < host.Wu.size(); ++i) h_bf[off_wvu + static_cast<size_t>(P) * H + i] = f32_to_bf16_u16(host.Wu[i]);
            for (size_t i = 0; i < host.M.size();  ++i) h_bf[off_m   + i] = f32_to_bf16_u16(host.M[i]);
            bf16_weight_bytes = tot_bf * sizeof(uint16_t);
            ck(cudaMalloc(&d_bf16_weight_slab, bf16_weight_bytes), "d_bf16_weight_slab");
            ck(cudaMemcpy(d_bf16_weight_slab, h_bf.data(), bf16_weight_bytes, cudaMemcpyHostToDevice), "upload bf16 weights");
            d_Whm_bf16 = d_bf16_weight_slab + off_whm;
            d_Wvu_bf16 = d_bf16_weight_slab + off_wvu;
            d_M_bf16   = d_bf16_weight_slab + off_m;
        }

        // Scratch slab layout (256B aligned)
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        const int n_emb = 1 + D * K;
        const int n_par = 1 + (D - 1) * K;
        const size_t b_eff_ids  = align256(static_cast<size_t>(D) * K * sizeof(int32_t));
        const size_t b_eff_lp   = align256(static_cast<size_t>(D) * K * sizeof(float));
        const size_t b_eff_none = align256(static_cast<size_t>(D) * sizeof(float));
        const size_t b_emb_norm = align256(static_cast<size_t>(n_emb) * H * sizeof(float));
        const size_t b_wt       = align256(static_cast<size_t>(D) * K * sizeof(float));
        const size_t b_h_norm   = align256(static_cast<size_t>(D) * H * sizeof(float));
        const size_t b_wh_tmp   = align256(static_cast<size_t>(D) * P * sizeof(float));
        const size_t b_proj_h   = align256(static_cast<size_t>(D) * P * sizeof(float));
        const size_t b_comp_h   = align256(static_cast<size_t>(D) * C * sizeof(float));
        const size_t b_mod_v    = align256(static_cast<size_t>(D) * P * sizeof(float));
        const size_t b_child_p  = align256(static_cast<size_t>(D) * K * P * sizeof(float));
        const size_t b_u_tmp    = align256(static_cast<size_t>(n_par) * P * sizeof(float));
        const size_t b_u_ln     = align256(static_cast<size_t>(n_par) * P * sizeof(float));
        const size_t b_unary    = align256(static_cast<size_t>(D) * K * sizeof(float));
        const size_t b_scores   = align256(static_cast<size_t>(D) * slots * K * sizeof(float));

        scratch_bytes = b_eff_ids + b_eff_lp + b_eff_none + b_emb_norm + b_wt + b_h_norm
                      + b_wh_tmp + b_proj_h + b_comp_h + b_mod_v + b_child_p + b_u_tmp
                      + b_u_ln + b_unary + b_scores;
        ck(cudaMalloc(&d_scratch_slab, scratch_bytes), "d_scratch_slab");
        uintptr_t cur = reinterpret_cast<uintptr_t>(d_scratch_slab);
        auto carve = [&](size_t bytes) -> void* {
            void* p = reinterpret_cast<void*>(cur);
            cur += bytes;
            return p;
        };
        d_eff_ids  = static_cast<int32_t*>(carve(b_eff_ids));
        d_eff_lp   = static_cast<float*>(carve(b_eff_lp));
        d_eff_none = static_cast<float*>(carve(b_eff_none));
        d_emb_norm = static_cast<float*>(carve(b_emb_norm));
        d_wt       = static_cast<float*>(carve(b_wt));
        d_h_norm   = static_cast<float*>(carve(b_h_norm));
        d_wh_tmp   = static_cast<float*>(carve(b_wh_tmp));
        d_proj_h   = static_cast<float*>(carve(b_proj_h));
        d_comp_h   = static_cast<float*>(carve(b_comp_h));
        d_mod_v    = static_cast<float*>(carve(b_mod_v));
        d_child_p  = static_cast<float*>(carve(b_child_p));
        d_u_tmp    = static_cast<float*>(carve(b_u_tmp));
        d_u_ln     = static_cast<float*>(carve(b_u_ln));
        d_unary    = static_cast<float*>(carve(b_unary));
        d_scores   = static_cast<float*>(carve(b_scores));

        ck(cudaHostAlloc(&h_scores_pinned, static_cast<size_t>(D) * slots * K * sizeof(float), cudaHostAllocDefault), "h_scores_pinned");
        loaded = true;
    }

    // Score on GPU matching `OnePassLiteTreeHeadHost::score_host` to `max_abs < 1e-4`!
    // Supports optional `row_offset` & `src_rows` for True One-Pass shifted realignment (`draft[committed..B_d-1]`).
    // Asynchronous GPU-only entry point (`score_gpu_async`) leaves `d_scores` & `d_eff_ids` on GPU with ZERO host sync!
    void score_gpu_async(
        const int32_t*       d_ids,
        const float*         d_lp,
        const float*         d_none_lp,
        const __nv_bfloat16* d_draft_hidden,
        const __nv_bfloat16* d_embed_tokens,
        int                  live_rows,
        int32_t              root_tok,
        int                  vocab_size,
        cudaStream_t         stream,
        int                  row_offset = 0,
        int                  src_rows   = -1
    ) const {
        score_gpu(d_ids, d_lp, d_none_lp, d_draft_hidden, d_embed_tokens,
                  live_rows, root_tok, vocab_size, nullptr, stream, row_offset, src_rows);
    }

    // If `h_scores_out != nullptr`, copies `[D, K+1, K]` scores to host and synchronizes `stream`.
    void score_gpu(
        const int32_t*       d_ids,
        const float*         d_lp,
        const float*         d_none_lp,
        const __nv_bfloat16* d_draft_hidden,
        const __nv_bfloat16* d_embed_tokens,
        int                  live_rows,
        int32_t              root_tok,
        int                  vocab_size,
        float*               h_scores_out,
        cudaStream_t         stream,
        int                  row_offset = 0,
        int                  src_rows   = -1,
        const SoloSpecPostCommitParams* d_params = nullptr
    ) const {
        if (!loaded) return;
        const int D     = cfg.depth;
        const int K     = cfg.top_k;
        const int H     = cfg.hidden_size;
        const int P     = cfg.proj_dim;
        const int C     = cfg.comp_dim;
        const int M_dim = cfg.mlp_dim;
        const int slots = K + 1;
        const int safe_mask = (vocab_size > 0) ? (cfg.mask_id % vocab_size) : 0;
        const int eff_src_rows = (src_rows >= 0) ? src_rows : (row_offset + std::max(live_rows, D));
        const int eff_live     = std::max(0, std::min(live_rows, std::min(D, std::max(0, eff_src_rows - row_offset))));

        // Wave 9C Cut #5b: 4-Launch BF16 Tensor-Core LiteTree (~0.06 ms, 11 -> 4 launches!)
        const bool can_w9c_bf16 = optc_use_w9c_litetree()
                               && d_Whm_bf16 != nullptr && d_Wvu_bf16 != nullptr && d_M_bf16 != nullptr
                               && ((H & 63) == 0) && ((P & 31) == 0) && (P <= 256) && ((C & 7) == 0);
        if (can_w9c_bf16) {
            const int n_emb = 1 + D * K;
            auto* d_emb_bf16 = reinterpret_cast<__nv_bfloat16*>(d_emb_norm);
            auto* d_h_bf16   = reinterpret_cast<__nv_bfloat16*>(d_h_norm);

            // Launch 1/4: Fused prep_shift_meta + RMSNorm(emb & hidden -> BF16) + unary
            solospec_kernels::litetree_w9c_prep_rmsnorm_bf16_kernel<<<n_emb + D, 256, 0, stream>>>(
                d_ids, d_lp, d_none_lp, d_embed_tokens, d_draft_hidden, d_w_tok, d_cross,
                d_eff_ids, d_eff_lp, d_eff_none, d_emb_bf16, d_unary, d_h_bf16,
                D, K, H, vocab_size, eff_live, row_offset, eff_src_rows, root_tok, safe_mask, d_params);

            // Launch 2/4: Fused [Wh; Wm] BF16 TC GEMM -> d_wh_tmp[D, P] + d_comp_h[D, C]
            solospec_kernels::litetree_w9c_gemm_whm_bf16_kernel<<<
                dim3(static_cast<unsigned int>((P + C + 7) / 8), static_cast<unsigned int>((D + 15) / 16)),
                128, 0, stream>>>(
                d_h_bf16, d_Whm_bf16, d_wh_tmp, d_comp_h, D, P, C, H);

            // Launch 3/4: Fused [Wv; Wu] BF16 TC GEMM (reads emb_norm ONCE!) + parallel LN(wh_tmp) + M!
            const int n_m_tiles = (n_emb + 15) / 16;
            solospec_kernels::litetree_w9c_gemm_wvu_and_m_bf16_kernel<<<
                dim3(static_cast<unsigned int>((P + 31) / 32), static_cast<unsigned int>(n_m_tiles + 1)),
                128, 0, stream>>>(
                d_emb_bf16, d_Wvu_bf16, d_child_p, d_u_tmp,
                d_wh_tmp, d_ln_h_w, d_ln_h_b, d_M_bf16, d_g, d_proj_h, d_mod_v,
                D, K, P, H, n_m_tiles);

            // Launch 4/4: Inline LN(u_tmp) + MLP1 + SiLU + MLP2 + sim + log-softmax -> d_scores
            solospec_kernels::litetree_w9c_score_slots_lnu_kernel<<<D * slots, 256, 0, stream>>>(
                d_eff_ids, d_eff_lp, d_eff_none, d_proj_h, d_comp_h, d_mod_v,
                d_child_p, d_u_tmp, d_ln_u_w, d_ln_u_b, d_unary, d_gh,
                d_mlp1_w, d_mlp1_b, d_mlp2_w, d_mlp2_b,
                d_log_a, d_T, d_eq, d_bn, d_scores,
                D, K, P, C, M_dim, cfg.soft_carry_k, root_tok, d_params);

            if (h_scores_out != nullptr) {
                const size_t n_sc = static_cast<size_t>(D) * slots * K;
                if (h_scores_pinned != nullptr) {
                    cudaMemcpyAsync(h_scores_pinned, d_scores, n_sc * sizeof(float), cudaMemcpyDeviceToHost, stream);
                    cudaStreamSynchronize(stream);
                    std::memcpy(h_scores_out, h_scores_pinned, n_sc * sizeof(float));
                } else {
                    cudaMemcpyAsync(h_scores_out, d_scores, n_sc * sizeof(float), cudaMemcpyDeviceToHost, stream);
                    cudaStreamSynchronize(stream);
                }
            }
            return;
        }

        // 1) Prep shifted metadata (d_eff_ids, d_eff_lp, d_eff_none)
        const int n_meta = std::max(D * K, D);
        solospec_kernels::litetree_prep_shift_meta_kernel<<<(n_meta + 255) / 256, 256, 0, stream>>>(
            d_ids, d_lp, d_none_lp, d_eff_ids, d_eff_lp, d_eff_none,
            D, K, row_offset, eff_src_rows, safe_mask, d_params);

        // 2) RMSNorm all (1 + D*K) token embeddings + fused w_tok dot + RMSNorm D draft hidden states
        const int n_emb = 1 + D * K;
        solospec_kernels::litetree_rmsnorm_emb_and_hidden_kernel<<<n_emb + D, 256, 0, stream>>>(
            d_embed_tokens, d_draft_hidden, d_eff_ids, d_w_tok,
            d_emb_norm, d_wt, d_h_norm,
            D, K, H, vocab_size, eff_live, row_offset, eff_src_rows, root_tok, d_params);

        // 3) Hidden projections: Wh -> LN -> proj_h, Wm -> comp_h, proj_h @ M^T + g -> mod_v
        const bool use_tf32_tc = optc_use_w8c2_tail();
        auto launch_gemm = [&](const float* X, const float* W, const float* bias, float* Y, int M_r, int N_c, int K_c) {
            if (M_r <= 0 || N_c <= 0 || K_c <= 0) return;
            if (use_tf32_tc && (K_c & 3) == 0) {
                if (M_r <= 16) {
                    const dim3 grid(static_cast<unsigned int>((N_c + 7) / 8), static_cast<unsigned int>((M_r + 15) / 16));
                    solospec_kernels::litetree_gemm_tf32_smallm_kernel<<<grid, 128, 0, stream>>>(X, W, bias, Y, M_r, N_c, K_c);
                } else {
                    const dim3 grid(static_cast<unsigned int>((N_c + 31) / 32), static_cast<unsigned int>((M_r + 15) / 16));
                    solospec_kernels::litetree_gemm_tf32_nt_kernel<<<grid, 128, 0, stream>>>(X, W, bias, Y, M_r, N_c, K_c);
                }
            } else {
                const dim3 grid(static_cast<unsigned int>((N_c + 31) / 32), static_cast<unsigned int>((M_r + 15) / 16));
                solospec_kernels::litetree_gemm_f32_nt_kernel<<<grid, 128, 0, stream>>>(X, W, bias, Y, M_r, N_c, K_c);
            }
        };
        launch_gemm(d_h_norm, d_Wh, nullptr, d_wh_tmp, D, P, H);
        solospec_kernels::litetree_layernorm_rows_kernel<<<D, 256, 0, stream>>>(d_wh_tmp, d_ln_h_w, d_ln_h_b, d_proj_h, D, P);
        launch_gemm(d_h_norm, d_Wm, nullptr, d_comp_h, D, C, H);
        launch_gemm(d_proj_h, d_M,  d_g,     d_mod_v,  D, P, P);

        // 4) Embedding projections: Wv (children rows 1..D*K) & Wu (parents rows 0..(D-1)*K) + LN
        const int n_par = 1 + (D - 1) * K;
        launch_gemm(d_emb_norm + H, d_Wv, nullptr, d_child_p, D * K, P, H);
        launch_gemm(d_emb_norm,     d_Wu, nullptr, d_u_tmp,   n_par, P, H);
        solospec_kernels::litetree_layernorm_rows_kernel<<<n_par, 256, 0, stream>>>(d_u_tmp, d_ln_u_w, d_ln_u_b, d_u_ln, n_par, P);

        // 5) Unary cross terms
        solospec_kernels::litetree_unary_kernel<<<D, 32, 0, stream>>>(
            d_eff_ids, d_wt, d_cross, d_unary, D, K, root_tok, safe_mask, d_params);

        // 6) Score all (d, s) slots -> d_scores[D, K+1, K]
        solospec_kernels::litetree_score_slots_kernel<<<D * slots, 256, 0, stream>>>(
            d_eff_ids, d_eff_lp, d_eff_none, d_proj_h, d_comp_h, d_mod_v,
            d_child_p, d_u_ln, d_unary, d_gh,
            d_mlp1_w, d_mlp1_b, d_mlp2_w, d_mlp2_b,
            d_log_a, d_T, d_eq, d_bn, d_scores,
            D, K, P, C, M_dim, cfg.soft_carry_k, root_tok, d_params);

        if (h_scores_out != nullptr) {
            const size_t n_sc = static_cast<size_t>(D) * slots * K;
            if (h_scores_pinned != nullptr) {
                cudaMemcpyAsync(h_scores_pinned, d_scores, n_sc * sizeof(float), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                std::memcpy(h_scores_out, h_scores_pinned, n_sc * sizeof(float));
            } else {
                cudaMemcpyAsync(h_scores_out, d_scores, n_sc * sizeof(float), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
            }
        }
    }
};

// ============================================================================
// 4. `SoloSpecM3Adapter`: Owns All Contiguous Fused Device LoRA + Scratch Buffers
// ============================================================================

struct SoloSpecLoRAMat {
    __nv_bfloat16* A    = nullptr; // [R, in_f]
    __nv_bfloat16* B    = nullptr; // [out_f, R]
    int8_t*        A_i8 = nullptr; // [R, in_f] per-row INT8 (Wave 8C2)
    float*         A_sc = nullptr; // [R]       FP32 row scale
    int8_t*        B_i8 = nullptr; // [out_f, R] per-row INT8 (Wave 8C2)
    float*         B_sc = nullptr; // [out_f]    FP32 row scale
    int in_f  = 0;
    int out_f = 0;
    int rank  = 0;
    bool valid() const { return A != nullptr && B != nullptr && rank > 0 && in_f > 0 && out_f > 0; }
    size_t num_params() const { return valid() ? (static_cast<size_t>(rank) * (in_f + out_f)) : 0ULL; }
};

// Zero-extra-VRAM fused descriptors pointing straight into contiguous `d_weight_blob` & `d_qweight_blob`!
struct SoloSpecQsaFusedPack {
    bool           enabled  = false;
    __nv_bfloat16* A_cat    = nullptr; // [3 * R, H]    = [A_q; A_k; A_v]
    __nv_bfloat16* B_cat    = nullptr; // [2*Cq+2*Ckv, R] = [B_q; B_k; B_v]
    int8_t*        A_cat_i8 = nullptr; // [3 * R, H]
    float*         A_cat_sc = nullptr; // [3 * R]
    int8_t*        B_cat_i8 = nullptr; // [2*Cq+2*Ckv, R]
    float*         B_cat_sc = nullptr; // [2*Cq+2*Ckv]
    int            rank     = 0;
    int            in_f     = 0;
    int            n_q      = 0;
    int            n_k      = 0;
    int            n_v      = 0;
};

struct SoloSpecGdnFusedPack {
    bool           enabled   = false;
    __nv_bfloat16* A_cat     = nullptr; // [R_tot, H] = [A_qkv; A_z; A_a; A_b] (split) or [A_qkvz; A_ba] (fused)
    __nv_bfloat16* B_qkvz    = nullptr; // [C_qkv + C_v, R] = [B_qkv; B_z] (split) or B_qkvz (fused)
    __nv_bfloat16* B_a       = nullptr; // [Hv, R]
    __nv_bfloat16* B_b       = nullptr; // [Hv, R]
    int8_t*        A_cat_i8  = nullptr; // [R_tot, H]
    float*         A_cat_sc  = nullptr; // [R_tot]
    int8_t*        B_qkvz_i8 = nullptr; // [C_qkv + C_v, R]
    float*         B_qkvz_sc = nullptr; // [C_qkv + C_v]
    int            rank      = 0;
    int            r_tot     = 0;
    int            in_f      = 0;
    int            n_qkv     = 0;
    int            n_z       = 0;
    int            r_off_qkv = 0;
    int            r_off_z   = 0;
    int            r_off_a   = 0;
    int            r_off_b   = 0;
};

struct SoloSpecLayerLoRA {
    // QSA projections (q_proj.B is pre-deinterleaved at load time -> [Q_all, Gate_all]!)
    SoloSpecLoRAMat qsa_q_proj;
    SoloSpecLoRAMat qsa_k_proj;
    SoloSpecLoRAMat qsa_v_proj;
    SoloSpecLoRAMat qsa_o_proj;

    // GDN projections — supports BOTH split HF (`in_proj_qkv/z/a/b`) AND fused (`in_proj_qkvz/ba`)!
    SoloSpecLoRAMat gdn_in_proj_qkvz;
    SoloSpecLoRAMat gdn_in_proj_qkv;
    SoloSpecLoRAMat gdn_in_proj_z;
    SoloSpecLoRAMat gdn_in_proj_ba;
    SoloSpecLoRAMat gdn_in_proj_a;
    SoloSpecLoRAMat gdn_in_proj_b;
    SoloSpecLoRAMat gdn_out_proj;

    // Auto-populated fused packs (0 extra VRAM — direct pointers into packed `d_weight_blob`!)
    SoloSpecQsaFusedPack qsa_fused;
    SoloSpecGdnFusedPack gdn_fused;

    bool has_gdn_ab() const {
        return gdn_in_proj_ba.valid() || gdn_in_proj_a.valid() || gdn_in_proj_b.valid();
    }
};

// ============================================================================
// 4b. Option B: Early-Exit Draft Bridge GPU Weights & Runtime Scratch
// ============================================================================
struct EarlyExitBridgeGpu {
    bool   loaded        = false;
    int    hidden_size   = 0;
    int    mlp_dim       = 0;
    size_t weight_bytes  = 0;
    size_t scratch_bytes = 0;
    size_t num_params    = 0;

    // Contiguous GPU weight blobs (0 extra VRAM when exit_layer == 0!)
    __nv_bfloat16* d_bf16_blob = nullptr;
    float*         d_f32_blob  = nullptr;

    // Typed device weight pointers into blobs
    const __nv_bfloat16* d_hc_gate  = nullptr; // [4, H] BF16
    const __nv_bfloat16* d_w_gate   = nullptr; // [M, H] BF16
    const __nv_bfloat16* d_w_up     = nullptr; // [M, H] BF16
    const __nv_bfloat16* d_w_down   = nullptr; // [H, M] BF16
    const float*         d_in_norm  = nullptr; // [H] FP32
    const float*         d_out_norm = nullptr; // [H] FP32

    // Runtime scratch (allocated ONLY when loaded == true, sized for kSoloSpecMaxBlock rows!)
    __nv_bfloat16* d_draft_exit_x4 = nullptr; // [kSoloSpecMaxBlock, 4 * H] BF16
    float*         d_h_norm_f32    = nullptr; // [kSoloSpecMaxBlock, H] FP32
    __nv_bfloat16* d_h_norm_bf     = nullptr; // [kSoloSpecMaxBlock, H] BF16
    __nv_bfloat16* d_mlp_mid       = nullptr; // [kSoloSpecMaxBlock, M] BF16
    __nv_bfloat16* d_bridge_out    = nullptr; // [kSoloSpecMaxBlock, H] BF16

    EarlyExitBridgeGpu() = default;
    ~EarlyExitBridgeGpu() { release(); }
    EarlyExitBridgeGpu(const EarlyExitBridgeGpu&) = delete;
    EarlyExitBridgeGpu& operator=(const EarlyExitBridgeGpu&) = delete;

    size_t vram_bytes()  const { return weight_bytes + scratch_bytes; }
    size_t param_count() const { return num_params; }

    void release() {
        if (d_bf16_blob)     { cudaFree(d_bf16_blob);     d_bf16_blob = nullptr; }
        if (d_f32_blob)      { cudaFree(d_f32_blob);      d_f32_blob = nullptr; }
        if (d_draft_exit_x4) { cudaFree(d_draft_exit_x4); d_draft_exit_x4 = nullptr; }
        if (d_h_norm_f32)    { cudaFree(d_h_norm_f32);    d_h_norm_f32 = nullptr; }
        if (d_h_norm_bf)     { cudaFree(d_h_norm_bf);     d_h_norm_bf = nullptr; }
        if (d_mlp_mid)       { cudaFree(d_mlp_mid);       d_mlp_mid = nullptr; }
        if (d_bridge_out)    { cudaFree(d_bridge_out);    d_bridge_out = nullptr; }
        d_hc_gate = d_w_gate = d_w_up = d_w_down = nullptr;
        d_in_norm = d_out_norm = nullptr;
        loaded        = false;
        hidden_size   = 0;
        mlp_dim       = 0;
        weight_bytes  = 0;
        scratch_bytes = 0;
        num_params    = 0;
    }

    void upload(
        int H,
        int M,
        const std::vector<uint16_t>& hc_gate,
        const std::vector<float>&    in_norm,
        const std::vector<uint16_t>& w_gate,
        const std::vector<uint16_t>& w_up,
        const std::vector<uint16_t>& w_down,
        const std::vector<float>&    out_norm
    ) {
        release();
        if (H <= 0 || M <= 0) {
            throw std::runtime_error("EarlyExitBridgeGpu::upload: invalid H/M dimensions");
        }
        const size_t sz_hc  = static_cast<size_t>(4) * H;
        const size_t sz_nrm = static_cast<size_t>(H);
        const size_t sz_mh  = static_cast<size_t>(M) * H;
        if (hc_gate.size() != sz_hc || in_norm.size() != sz_nrm || out_norm.size() != sz_nrm
            || w_gate.size() != sz_mh || w_up.size() != sz_mh || w_down.size() != sz_mh) {
            throw std::runtime_error(
                "EarlyExitBridgeGpu::upload: tensor size mismatch (expected H=" + std::to_string(H)
                + ", M=" + std::to_string(M) + ")");
        }

        auto align64_u16 = [](size_t n) -> size_t { return (n + 31ULL) & ~31ULL; };
        auto align16_f32 = [](size_t n) -> size_t { return (n + 15ULL) & ~15ULL; };

        const size_t off_hc   = 0ULL;
        const size_t off_wg   = align64_u16(off_hc + sz_hc);
        const size_t off_wu   = align64_u16(off_wg + sz_mh);
        const size_t off_wd   = align64_u16(off_wu + sz_mh);
        const size_t tot_u16  = align64_u16(off_wd + sz_mh);

        const size_t off_in   = 0ULL;
        const size_t off_out  = align16_f32(off_in + sz_nrm);
        const size_t tot_f32  = align16_f32(off_out + sz_nrm);

        std::vector<uint16_t> host_bf(tot_u16, 0u);
        std::memcpy(host_bf.data() + off_hc, hc_gate.data(), sz_hc * sizeof(uint16_t));
        std::memcpy(host_bf.data() + off_wg, w_gate.data(),  sz_mh * sizeof(uint16_t));
        std::memcpy(host_bf.data() + off_wu, w_up.data(),    sz_mh * sizeof(uint16_t));
        std::memcpy(host_bf.data() + off_wd, w_down.data(),  sz_mh * sizeof(uint16_t));

        std::vector<float> host_f32(tot_f32, 0.0f);
        std::memcpy(host_f32.data() + off_in,  in_norm.data(),  sz_nrm * sizeof(float));
        std::memcpy(host_f32.data() + off_out, out_norm.data(), sz_nrm * sizeof(float));

        auto ck = [](cudaError_t e, const char* what) {
            if (e != cudaSuccess) {
                throw std::runtime_error(std::string("EarlyExitBridgeGpu CUDA error (") + what + "): " + cudaGetErrorString(e));
            }
        };

        const size_t bf_bytes  = tot_u16 * sizeof(uint16_t);
        const size_t f32_bytes = tot_f32 * sizeof(float);
        ck(cudaMalloc(&d_bf16_blob, bf_bytes),  "d_bf16_blob");
        ck(cudaMalloc(&d_f32_blob,  f32_bytes), "d_f32_blob");
        ck(cudaMemcpy(d_bf16_blob, host_bf.data(),  bf_bytes,  cudaMemcpyHostToDevice), "memcpy d_bf16_blob");
        ck(cudaMemcpy(d_f32_blob,  host_f32.data(), f32_bytes, cudaMemcpyHostToDevice), "memcpy d_f32_blob");

        d_hc_gate  = d_bf16_blob + off_hc;
        d_w_gate   = d_bf16_blob + off_wg;
        d_w_up     = d_bf16_blob + off_wu;
        d_w_down   = d_bf16_blob + off_wd;
        d_in_norm  = d_f32_blob  + off_in;
        d_out_norm = d_f32_blob  + off_out;

        const size_t x4_bytes  = static_cast<size_t>(kSoloSpecMaxBlock) * 4 * H * sizeof(__nv_bfloat16);
        const size_t hnf_bytes = static_cast<size_t>(kSoloSpecMaxBlock) * H * sizeof(float);
        const size_t hnb_bytes = static_cast<size_t>(kSoloSpecMaxBlock) * H * sizeof(__nv_bfloat16);
        const size_t mid_bytes = static_cast<size_t>(kSoloSpecMaxBlock) * M * sizeof(__nv_bfloat16);
        const size_t out_bytes = static_cast<size_t>(kSoloSpecMaxBlock) * H * sizeof(__nv_bfloat16);
        ck(cudaMalloc(&d_draft_exit_x4, x4_bytes),  "d_draft_exit_x4");
        ck(cudaMalloc(&d_h_norm_f32,    hnf_bytes), "d_h_norm_f32");
        ck(cudaMalloc(&d_h_norm_bf,     hnb_bytes), "d_h_norm_bf");
        ck(cudaMalloc(&d_mlp_mid,       mid_bytes), "d_mlp_mid");
        ck(cudaMalloc(&d_bridge_out,    out_bytes), "d_bridge_out");

        hidden_size   = H;
        mlp_dim       = M;
        weight_bytes  = bf_bytes + f32_bytes;
        scratch_bytes = x4_bytes + hnf_bytes + hnb_bytes + mid_bytes + out_bytes;
        num_params    = sz_hc + 2 * sz_nrm + 3 * sz_mh;
        loaded        = true;
    }

    void launch(
        const __nv_bfloat16* d_x4,
        __nv_bfloat16*       d_y_out,
        int B_d,
        int H,
        cudaStream_t stream
    ) const {
        if (!loaded || B_d <= 0) return;
        solospec_kernels::launch_early_exit_bridge_kernels(
            d_x4, d_hc_gate, d_in_norm, d_w_gate, d_w_up, d_w_down, d_out_norm,
            d_h_norm_f32, d_h_norm_bf, d_mlp_mid, d_y_out,
            B_d, H, mlp_dim, stream, 1e-6f);
    }
};

class SoloSpecM3Adapter {
public:
    bool  loaded_             = false;
    bool  zero_ple_draft      = true;
    int   lora_rank           = 64;
    float lora_alpha          = 128.0f;
    float lora_scale          = 2.0f;
    int   block_size          = 16;
    int   hidden_size         = 2048;
    int   vocab_size          = 248320;
    int   mask_token_id       = 248063;
    int   draft_shared_topk_meta = 0;
    int   exit_layer          = 0;
    int   bridge_mlp_dim      = 0;
    int   n_layers            = 0;
    std::string metadata_json;

    // Single contiguous GPU weight blob (ordered so fused A_cat / B_cat are zero-copy contiguous!)
    __nv_bfloat16* d_weight_blob      = nullptr;
    size_t         weight_blob_bytes  = 0;
    // Wave 8C2: Load-time per-row INT8 LoRA weights + FP32 row scales (zero .optc-lora format change!)
    int8_t*        d_qweight_blob     = nullptr;
    float*         d_qscale_blob      = nullptr;
    size_t         qweight_blob_bytes = 0;
    size_t         qscale_blob_bytes  = 0;
    size_t         total_lora_params  = 0;
    size_t         total_embed_params = 0;
    int            num_loaded_projs   = 0;

    __nv_bfloat16* d_mask_embed     = nullptr; // [H]
    __nv_bfloat16* d_pos_embed      = nullptr; // [block_size, H]

    // Disjoint scratch buffers: sized for up to `4 * max_R` fused Stage-1 (`[16, max_B_d, 4 * max_R]`!)
    float*         d_h_part_main    = nullptr;
    float*         d_h_part_aux     = nullptr;
    float*         d_h_part_aux2    = nullptr;
    float*         d_h_f32_main     = nullptr; // Wave 8C2: pre-reduced [max_B_d, 4 * max_R] FP32
    int8_t*        d_h_i8_main      = nullptr; // Wave 8C2: pre-quantized [max_B_d, 4 * max_R] INT8
    float*         d_h_sc_main      = nullptr; // Wave 8C2: [4, max_B_d] FP32 segment scales
    __nv_bfloat16* d_lora_out       = nullptr; // Wave 9C Cut #3b: [16, 12288] BF16 (384 KB) concurrent Stage-2 scratch!
    size_t         lora_out_bytes   = 0;
    uint32_t*      d_s1_done        = nullptr; // Wave 9C Cut #3b: [4] self-resetting Stage-1 turnstile counters!
    __nv_bfloat16* d_unrot_scratch  = nullptr; // fallback only when non-TC rank used with H64-INT6
    size_t         scratch_bytes    = 0;

    // Wave 8C2 + 9C: Dedicated CUDA-Graph-capturable LoRA stream + lightweight events (0 collisions with st_aux!)
    cudaStream_t   st_lora          = nullptr;
    cudaEvent_t    ev_lora_fork     = nullptr;
    cudaEvent_t    ev_lora_s1_done  = nullptr;
    cudaEvent_t    ev_lora_s2_done  = nullptr; // Wave 9C Cut #3b: Stage-2 write to d_lora_out done!
    cudaEvent_t    ev_lora_ab_done  = nullptr;
    cudaEvent_t    ev_bridge_fork   = nullptr; // Option B: fork EarlyExitDraftBridge onto st_lora at li == exit_layer
    cudaEvent_t    ev_bridge_done   = nullptr; // Option B: join EarlyExitDraftBridge before final lm_head

    SoloSpecCarryDeviceMeta* h_carry_meta = nullptr;
    SoloSpecCarryDeviceMeta* d_carry_meta = nullptr;

    // Wave 8C2: Pinned/device 16-byte post-commit params + captured `LiteTree + Tree16` CUDA Graph cache!
    SoloSpecPostCommitParams* h_post_params = nullptr;
    SoloSpecPostCommitParams* d_post_params = nullptr;
    mutable std::unordered_map<uint64_t, cudaGraphExec_t> post_commit_graphs;

    // Wave 8C2: In-graph DualLane Top-20 precompute tag (avoids duplicate eager Top-20 launch!)
    mutable bool         precomputed_topk_valid   = false;
    mutable const float* precomputed_topk_tag_ptr = nullptr;
    mutable int          precomputed_topk_bd      = 0;
    mutable int          precomputed_topk_k       = 0;
    mutable int          precomputed_topk_mask_id = -1;

    int32_t* d_topk_ids     = nullptr;
    float*   d_topk_lp      = nullptr;
    float*   d_topk_none_lp = nullptr;
    float*   d_topk_blk_max = nullptr;
    float*   d_topk_blk_sum = nullptr;
    float*   d_topk_blk_val = nullptr;
    int32_t* d_topk_blk_idx = nullptr;

    // Wave 6G: Zero-copy mapped/pinned host output for GPU Tree-16 builder (208 bytes!)
    SoloSpecGpuTreeOut* h_tree_out        = nullptr;
    SoloSpecGpuTreeOut* d_tree_out        = nullptr;
    bool                tree_out_is_mapped = false;

    // Wave 9C Cut #5b-2: Zero-copy mapped/pinned GPU Greedy Tree-Verify output + pinned Top-K copy for soft-carry!
    SoloSpecGpuGreedyVerifyOut* h_greedy_out        = nullptr;
    SoloSpecGpuGreedyVerifyOut* d_greedy_out        = nullptr;
    bool                        greedy_out_is_mapped = false;
    int32_t*                    h_topk_ids_pinned   = nullptr;
    float*                      h_topk_lp_pinned    = nullptr;
    mutable bool                precomputed_tree16_valid  = false;
    mutable bool                precomputed_tree16_use_lt = false;
    mutable int                 precomputed_tree16_bd     = 0;
    mutable int                 precomputed_tree16_k      = 0;

    std::vector<SoloSpecLayerLoRA> layers;
    OnePassLiteTreeHeadHost        litetree;
    OnePassLiteTreeHeadGpu         litetree_gpu;
    EarlyExitBridgeGpu             bridge_gpu;

    SoloSpecM3Adapter() = default;
    ~SoloSpecM3Adapter() { release(); }

    SoloSpecM3Adapter(const SoloSpecM3Adapter&) = delete;
    SoloSpecM3Adapter& operator=(const SoloSpecM3Adapter&) = delete;

    bool   is_loaded()      const { return loaded_; }
    bool   has_early_exit() const noexcept { return loaded_ && exit_layer > 0 && exit_layer < n_layers && bridge_gpu.loaded; }
    size_t vram_bytes()     const { return weight_blob_bytes + qweight_blob_bytes + qscale_blob_bytes + scratch_bytes + litetree_gpu.vram_bytes() + bridge_gpu.vram_bytes(); }
    size_t param_count()    const { return total_lora_params + total_embed_params + bridge_gpu.param_count(); }

    void release() {
        for (auto& kv : post_commit_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        post_commit_graphs.clear();
        if (ev_bridge_done)  { cudaEventDestroy(ev_bridge_done);   ev_bridge_done = nullptr; }
        if (ev_bridge_fork)  { cudaEventDestroy(ev_bridge_fork);   ev_bridge_fork = nullptr; }
        if (ev_lora_ab_done) { cudaEventDestroy(ev_lora_ab_done);  ev_lora_ab_done = nullptr; }
        if (ev_lora_s2_done) { cudaEventDestroy(ev_lora_s2_done);  ev_lora_s2_done = nullptr; }
        if (ev_lora_s1_done) { cudaEventDestroy(ev_lora_s1_done);  ev_lora_s1_done = nullptr; }
        if (ev_lora_fork)    { cudaEventDestroy(ev_lora_fork);     ev_lora_fork = nullptr; }
        if (st_lora)         { cudaStreamDestroy(st_lora);         st_lora = nullptr; }
        if (d_weight_blob)   { cudaFree(d_weight_blob);   d_weight_blob = nullptr; }
        if (d_qweight_blob)  { cudaFree(d_qweight_blob);  d_qweight_blob = nullptr; }
        if (d_qscale_blob)   { cudaFree(d_qscale_blob);   d_qscale_blob = nullptr; }
        if (d_h_part_main)   { cudaFree(d_h_part_main);   d_h_part_main = nullptr; }
        if (d_h_part_aux)    { cudaFree(d_h_part_aux);    d_h_part_aux = nullptr; }
        if (d_h_part_aux2)   { cudaFree(d_h_part_aux2);   d_h_part_aux2 = nullptr; }
        if (d_h_f32_main)    { cudaFree(d_h_f32_main);    d_h_f32_main = nullptr; }
        if (d_h_i8_main)     { cudaFree(d_h_i8_main);     d_h_i8_main = nullptr; }
        if (d_h_sc_main)     { cudaFree(d_h_sc_main);     d_h_sc_main = nullptr; }
        if (d_lora_out)      { cudaFree(d_lora_out);      d_lora_out = nullptr; lora_out_bytes = 0; }
        if (d_s1_done)       { cudaFree(d_s1_done);       d_s1_done = nullptr; }
        if (d_unrot_scratch) { cudaFree(d_unrot_scratch); d_unrot_scratch = nullptr; }
        if (d_carry_meta)    { cudaFree(d_carry_meta);    d_carry_meta = nullptr; }
        if (h_carry_meta)    { cudaFreeHost(h_carry_meta); h_carry_meta = nullptr; }
        if (d_post_params)   { cudaFree(d_post_params);   d_post_params = nullptr; }
        if (h_post_params)   { cudaFreeHost(h_post_params); h_post_params = nullptr; }
        if (d_topk_ids)      { cudaFree(d_topk_ids);      d_topk_ids = nullptr; }
        if (d_topk_lp)       { cudaFree(d_topk_lp);       d_topk_lp = nullptr; }
        if (d_topk_none_lp)  { cudaFree(d_topk_none_lp);  d_topk_none_lp = nullptr; }
        if (d_topk_blk_max)  { cudaFree(d_topk_blk_max);  d_topk_blk_max = nullptr; }
        if (d_topk_blk_sum)  { cudaFree(d_topk_blk_sum);  d_topk_blk_sum = nullptr; }
        if (d_topk_blk_val)  { cudaFree(d_topk_blk_val);  d_topk_blk_val = nullptr; }
        if (d_topk_blk_idx)  { cudaFree(d_topk_blk_idx);  d_topk_blk_idx = nullptr; }
        if (d_tree_out && !tree_out_is_mapped) { cudaFree(d_tree_out); }
        d_tree_out = nullptr;
        if (h_tree_out)      { cudaFreeHost(h_tree_out);  h_tree_out = nullptr; }
        tree_out_is_mapped = false;
        if (d_greedy_out && !greedy_out_is_mapped) { cudaFree(d_greedy_out); }
        d_greedy_out = nullptr;
        if (h_greedy_out)    { cudaFreeHost(h_greedy_out); h_greedy_out = nullptr; }
        greedy_out_is_mapped = false;
        if (h_topk_ids_pinned) { cudaFreeHost(h_topk_ids_pinned); h_topk_ids_pinned = nullptr; }
        if (h_topk_lp_pinned)  { cudaFreeHost(h_topk_lp_pinned);  h_topk_lp_pinned = nullptr; }
        precomputed_tree16_valid = false;
        precomputed_topk_valid = false;
        precomputed_topk_tag_ptr = nullptr;
        d_mask_embed = nullptr;
        d_pos_embed  = nullptr;
        layers.clear();
        bridge_gpu.release();
        exit_layer = 0;
        bridge_mlp_dim = 0;
        litetree_gpu.release();
        litetree = OnePassLiteTreeHeadHost{};
        loaded_ = false;
        weight_blob_bytes = 0;
        qweight_blob_bytes = 0;
        qscale_blob_bytes = 0;
        scratch_bytes = 0;
        total_lora_params = 0;
        total_embed_params = 0;
        num_loaded_projs = 0;
    }

    static bool json_extract_double(const std::string& js, const char* key, double& out) {
        const std::string needle = std::string("\"") + key + "\"";
        size_t pos = js.find(needle);
        if (pos == std::string::npos) return false;
        pos = js.find(':', pos + needle.size());
        if (pos == std::string::npos) return false;
        ++pos;
        while (pos < js.size() && (js[pos] == ' ' || js[pos] == '\t' || js[pos] == '\n' || js[pos] == '\r')) ++pos;
        if (pos >= js.size()) return false;
        char* end = nullptr;
        const double v = std::strtod(js.c_str() + pos, &end);
        if (end == js.c_str() + pos) return false;
        out = v;
        return true;
    }

    static inline float fp16_bits_to_f32(uint16_t h) {
        const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
        const uint32_t exp  = (h & 0x7C00u) >> 10;
        const uint32_t man  = (h & 0x03FFu);
        uint32_t bits = 0;
        if (exp == 0) {
            if (man == 0) {
                bits = sign;
            } else {
                uint32_t m = man;
                int e = -14;
                while ((m & 0x0400u) == 0) { m <<= 1; --e; }
                m &= 0x03FFu;
                bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
            }
        } else if (exp == 31) {
            bits = sign | 0x7F800000u | (man << 13);
        } else {
            bits = sign | ((exp + 112u) << 23) | (man << 13);
        }
        float f = 0.0f;
        std::memcpy(&f, &bits, 4);
        return f;
    }

    static inline float bf16_bits_to_f32(uint16_t b) {
        const uint32_t bits = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &bits, 4);
        return f;
    }

    static inline uint16_t f32_to_bf16_bits(float f) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, 4);
        const uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return static_cast<uint16_t>(bits >> 16);
    }

    static std::vector<uint16_t> decode_to_bf16_u16(const uint8_t* raw, size_t nbytes, uint8_t dtype_code) {
        if (dtype_code == 1) {
            const size_t n = nbytes / 2;
            std::vector<uint16_t> out(n);
            std::memcpy(out.data(), raw, n * 2);
            return out;
        } else if (dtype_code == 0) {
            const size_t n = nbytes / 4;
            std::vector<uint16_t> out(n);
            const float* fp = reinterpret_cast<const float*>(raw);
            for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_bits(fp[i]);
            return out;
        } else if (dtype_code == 2) {
            const size_t n = nbytes / 2;
            std::vector<uint16_t> out(n);
            const uint16_t* hp = reinterpret_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_bits(fp16_bits_to_f32(hp[i]));
            return out;
        }
        throw std::runtime_error("SoloSpecM3Adapter: unsupported dtype_code=" + std::to_string(dtype_code));
    }

    static std::vector<float> decode_to_f32(const uint8_t* raw, size_t nbytes, uint8_t dtype_code) {
        if (dtype_code == 0) {
            const size_t n = nbytes / 4;
            std::vector<float> out(n);
            std::memcpy(out.data(), raw, n * 4);
            return out;
        } else if (dtype_code == 1) {
            const size_t n = nbytes / 2;
            std::vector<float> out(n);
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < n; ++i) out[i] = bf16_bits_to_f32(bp[i]);
            return out;
        } else if (dtype_code == 2) {
            const size_t n = nbytes / 2;
            std::vector<float> out(n);
            const uint16_t* hp = reinterpret_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < n; ++i) out[i] = fp16_bits_to_f32(hp[i]);
            return out;
        }
        throw std::runtime_error("SoloSpecM3Adapter: unsupported dtype_code=" + std::to_string(dtype_code));
    }

    static void deinterleave_q_gate_rows_u16(std::vector<uint16_t>& buf, int hq, int head_dim, int R) {
        const size_t expected = static_cast<size_t>(hq) * 2 * head_dim * R;
        if (buf.size() != expected) return;
        std::vector<uint16_t> dst(expected);
        const size_t half_rows = static_cast<size_t>(hq) * head_dim;
        for (int h = 0; h < hq; ++h) {
            for (int d = 0; d < head_dim; ++d) {
                const size_t src_q = (static_cast<size_t>(h) * 2 * head_dim + d) * R;
                const size_t src_g = (static_cast<size_t>(h) * 2 * head_dim + head_dim + d) * R;
                const size_t dst_q = (static_cast<size_t>(h) * head_dim + d) * R;
                const size_t dst_g = (half_rows + static_cast<size_t>(h) * head_dim + d) * R;
                std::memcpy(dst.data() + dst_q, buf.data() + src_q, static_cast<size_t>(R) * sizeof(uint16_t));
                std::memcpy(dst.data() + dst_g, buf.data() + src_g, static_cast<size_t>(R) * sizeof(uint16_t));
            }
        }
        buf.swap(dst);
    }

    void allocate_runtime_scratch(const ModelShape& shape, int max_rank) {
        const int r_cap  = std::max(64, max_rank);
        const int max_dm = std::max(
            shape.gdn_v_heads * shape.gdn_head_dim,
            shape.qsa_q_heads * shape.qsa_head_dim);
        // Main scratch sized for up to `4 * r_cap` fused GDN Stage-1!
        const size_t h_main_bytes = static_cast<size_t>(16) * kSoloSpecMaxBlock * (4 * r_cap) * sizeof(float);
        const size_t h_aux_bytes  = static_cast<size_t>(16) * kSoloSpecMaxBlock * r_cap * sizeof(float);
        const size_t h_f32_bytes  = static_cast<size_t>(kSoloSpecMaxBlock) * (4 * r_cap) * sizeof(float);
        const size_t h_i8_bytes   = static_cast<size_t>(kSoloSpecMaxBlock) * (4 * r_cap) * sizeof(int8_t);
        const size_t h_sc_bytes   = static_cast<size_t>(4) * kSoloSpecMaxBlock * sizeof(float);
        const size_t unrot_bytes  = static_cast<size_t>(kSoloSpecMaxBlock) * max_dm * sizeof(__nv_bfloat16);
        const int C_k_s  = shape.gdn_k_heads * shape.gdn_head_dim;
        const int C_v_s  = shape.gdn_v_heads * shape.gdn_head_dim;
        const int C_q_s  = shape.qsa_q_heads * shape.qsa_head_dim;
        const int C_kv_s = shape.qsa_kv_heads * shape.qsa_head_dim;
        const int max_lora_cols = std::max({2 * C_k_s + 2 * C_v_s, 2 * C_q_s + 2 * C_kv_s, shape.hidden_size});
        lora_out_bytes = static_cast<size_t>(16) * static_cast<size_t>(max_lora_cols) * sizeof(__nv_bfloat16);
        const size_t s1_done_bytes = 4ULL * sizeof(uint32_t);
        const size_t topk_ids_b   = static_cast<size_t>(kSoloSpecMaxBlock) * kSoloSpecMaxTopK * sizeof(int32_t);
        const size_t topk_lp_b    = static_cast<size_t>(kSoloSpecMaxBlock) * kSoloSpecMaxTopK * sizeof(float);
        const size_t topk_none_b  = static_cast<size_t>(kSoloSpecMaxBlock) * sizeof(float);
        const size_t topk_bmax_b  = static_cast<size_t>(kSoloSpecMaxBlock) * kSoloSpecTopKMaxBlocks * sizeof(float);
        const size_t topk_bval_b  = static_cast<size_t>(kSoloSpecMaxBlock) * kSoloSpecTopKMaxBlocks * kSoloSpecMaxTopK * sizeof(float);
        const size_t topk_bidx_b  = static_cast<size_t>(kSoloSpecMaxBlock) * kSoloSpecTopKMaxBlocks * kSoloSpecMaxTopK * sizeof(int32_t);

        auto ck = [](cudaError_t e, const char* what) {
            if (e != cudaSuccess) {
                throw std::runtime_error(std::string("SoloSpecM3Adapter CUDA error (") + what + "): " + cudaGetErrorString(e));
            }
        };
        ck(cudaMalloc(&d_h_part_main,   h_main_bytes), "d_h_part_main");
        ck(cudaMalloc(&d_h_part_aux,    h_aux_bytes),  "d_h_part_aux");
        ck(cudaMalloc(&d_h_part_aux2,   h_aux_bytes),  "d_h_part_aux2");
        ck(cudaMalloc(&d_h_f32_main,    h_f32_bytes),  "d_h_f32_main");
        ck(cudaMalloc(&d_h_i8_main,     h_i8_bytes),   "d_h_i8_main");
        ck(cudaMalloc(&d_h_sc_main,     h_sc_bytes),   "d_h_sc_main");
        ck(cudaMalloc(&d_lora_out,      lora_out_bytes), "d_lora_out");
        ck(cudaMalloc(&d_s1_done,       s1_done_bytes), "d_s1_done");
        ck(cudaMemset(d_s1_done, 0,     s1_done_bytes), "zero d_s1_done");
        ck(cudaMalloc(&d_unrot_scratch, unrot_bytes),  "d_unrot_scratch");
        ck(cudaMalloc(&d_carry_meta,    sizeof(SoloSpecCarryDeviceMeta)), "d_carry_meta");
        ck(cudaHostAlloc(&h_carry_meta, sizeof(SoloSpecCarryDeviceMeta), cudaHostAllocDefault), "h_carry_meta");
        std::memset(h_carry_meta, 0, sizeof(SoloSpecCarryDeviceMeta));
        ck(cudaMemcpy(d_carry_meta, h_carry_meta, sizeof(SoloSpecCarryDeviceMeta), cudaMemcpyHostToDevice), "init d_carry_meta");
        ck(cudaMalloc(&d_post_params,    sizeof(SoloSpecPostCommitParams)), "d_post_params");
        ck(cudaHostAlloc(&h_post_params, sizeof(SoloSpecPostCommitParams), cudaHostAllocDefault), "h_post_params");
        std::memset(h_post_params, 0, sizeof(SoloSpecPostCommitParams));
        ck(cudaMemcpy(d_post_params, h_post_params, sizeof(SoloSpecPostCommitParams), cudaMemcpyHostToDevice), "init d_post_params");
        ck(cudaStreamCreateWithFlags(&st_lora, cudaStreamNonBlocking), "st_lora");
        ck(cudaEventCreateWithFlags(&ev_lora_fork,    cudaEventDisableTiming), "ev_lora_fork");
        ck(cudaEventCreateWithFlags(&ev_lora_s1_done, cudaEventDisableTiming), "ev_lora_s1_done");
        ck(cudaEventCreateWithFlags(&ev_lora_s2_done, cudaEventDisableTiming), "ev_lora_s2_done");
        ck(cudaEventCreateWithFlags(&ev_lora_ab_done, cudaEventDisableTiming), "ev_lora_ab_done");
        ck(cudaEventCreateWithFlags(&ev_bridge_fork,  cudaEventDisableTiming), "ev_bridge_fork");
        ck(cudaEventCreateWithFlags(&ev_bridge_done,  cudaEventDisableTiming), "ev_bridge_done");
        ck(cudaMalloc(&d_topk_ids,      topk_ids_b),   "d_topk_ids");
        ck(cudaMalloc(&d_topk_lp,       topk_lp_b),    "d_topk_lp");
        ck(cudaMalloc(&d_topk_none_lp,  topk_none_b),  "d_topk_none_lp");
        ck(cudaMalloc(&d_topk_blk_max,  topk_bmax_b),  "d_topk_blk_max");
        ck(cudaMalloc(&d_topk_blk_sum,  topk_bmax_b),  "d_topk_blk_sum");
        ck(cudaMalloc(&d_topk_blk_val,  topk_bval_b),  "d_topk_blk_val");
        ck(cudaMalloc(&d_topk_blk_idx,  topk_bidx_b),  "d_topk_blk_idx");
        ck(cudaHostAlloc(&h_topk_ids_pinned, topk_ids_b, cudaHostAllocDefault), "h_topk_ids_pinned");
        ck(cudaHostAlloc(&h_topk_lp_pinned,  topk_lp_b,  cudaHostAllocDefault), "h_topk_lp_pinned");

        // Wave 6G: 208-byte mapped pinned host struct for zero-sync GPU Tree-16 builder (fallback to D2H if unmapped)
        tree_out_is_mapped = false;
        if (cudaHostAlloc(&h_tree_out, sizeof(SoloSpecGpuTreeOut), cudaHostAllocMapped) == cudaSuccess) {
            std::memset(h_tree_out, 0, sizeof(SoloSpecGpuTreeOut));
            if (cudaHostGetDevicePointer(&d_tree_out, h_tree_out, 0) == cudaSuccess) {
                tree_out_is_mapped = true;
            } else {
                cudaFreeHost(h_tree_out);
                h_tree_out = nullptr;
                d_tree_out = nullptr;
            }
        }
        if (!tree_out_is_mapped) {
            ck(cudaHostAlloc(&h_tree_out, sizeof(SoloSpecGpuTreeOut), cudaHostAllocDefault), "h_tree_out");
            std::memset(h_tree_out, 0, sizeof(SoloSpecGpuTreeOut));
            ck(cudaMalloc(&d_tree_out, sizeof(SoloSpecGpuTreeOut)), "d_tree_out");
        }

        // Wave 9C Cut #5b-2: Mapped pinned host struct for 1-warp GPU Greedy Tree-Verify output!
        greedy_out_is_mapped = false;
        if (cudaHostAlloc(&h_greedy_out, sizeof(SoloSpecGpuGreedyVerifyOut), cudaHostAllocMapped) == cudaSuccess) {
            std::memset(h_greedy_out, 0, sizeof(SoloSpecGpuGreedyVerifyOut));
            if (cudaHostGetDevicePointer(&d_greedy_out, h_greedy_out, 0) == cudaSuccess) {
                greedy_out_is_mapped = true;
            } else {
                cudaFreeHost(h_greedy_out);
                h_greedy_out = nullptr;
                d_greedy_out = nullptr;
            }
        }
        if (!greedy_out_is_mapped) {
            ck(cudaHostAlloc(&h_greedy_out, sizeof(SoloSpecGpuGreedyVerifyOut), cudaHostAllocDefault), "h_greedy_out");
            std::memset(h_greedy_out, 0, sizeof(SoloSpecGpuGreedyVerifyOut));
            ck(cudaMalloc(&d_greedy_out, sizeof(SoloSpecGpuGreedyVerifyOut)), "d_greedy_out");
        }

        scratch_bytes = h_main_bytes + 2 * h_aux_bytes + h_f32_bytes + h_i8_bytes + h_sc_bytes
                      + lora_out_bytes + s1_done_bytes
                      + unrot_bytes + sizeof(SoloSpecCarryDeviceMeta) + sizeof(SoloSpecPostCommitParams)
                      + topk_ids_b + topk_lp_b + topk_none_b + 2 * topk_bmax_b + topk_bval_b + topk_bidx_b
                      + (tree_out_is_mapped ? 0ULL : sizeof(SoloSpecGpuTreeOut))
                      + (greedy_out_is_mapped ? 0ULL : sizeof(SoloSpecGpuGreedyVerifyOut));
    }

    // Helper: pack a layer's host BF16 matrices in exact contiguous order so fused A_cat/B_cat use ZERO extra VRAM!
    struct StagedLayerHost {
        std::vector<uint16_t> q_A, q_B, k_A, k_B, v_A, v_B, o_A, o_B;
        std::vector<uint16_t> qkvz_A, qkvz_B, qkv_A, qkv_B, z_A, z_B, ba_A, ba_B, a_A, a_B, b_A, b_B, out_A, out_B;
    };

    void finalize_upload_and_fuse(
        const ModelShape& shape,
        std::vector<uint16_t>& mask_bf,
        std::vector<uint16_t>& pos_bf,
        std::vector<StagedLayerHost>& staged,
        int max_seen_rank
    ) {
        struct CopyJob {
            const std::vector<uint16_t>* src = nullptr;
            size_t                       off = 0;
            __nv_bfloat16**              dst = nullptr;
        };
        struct QuantJob {
            const std::vector<uint16_t>* src    = nullptr;
            int                          rows   = 0;
            int                          cols   = 0;
            size_t                       q_off  = 0;
            size_t                       s_off  = 0;
            int8_t**                     dst_q  = nullptr;
            float**                      dst_s  = nullptr;
        };
        std::vector<CopyJob> jobs;
        jobs.reserve(static_cast<size_t>(n_layers) * 14 + 4);
        std::vector<QuantJob> qjobs;
        const bool build_i8 = optc_use_w8c2_lora() || optc_use_w9c_lora();
        if (build_i8) qjobs.reserve(static_cast<size_t>(n_layers) * 14);

        auto align64_u16 = [](size_t n_u16) -> size_t { return (n_u16 + 31ULL) & ~31ULL; };
        auto align64_i8  = [](size_t n_i8)  -> size_t { return (n_i8  + 63ULL) & ~63ULL; };
        auto align16_f32 = [](size_t n_f32) -> size_t { return (n_f32 + 15ULL) & ~15ULL; };
        size_t cursor   = 0;
        size_t q_cursor = 0;
        size_t s_cursor = 0;

        auto push_aligned = [&](const std::vector<uint16_t>& v, __nv_bfloat16** dst) {
            if (v.empty()) return;
            cursor = align64_u16(cursor);
            jobs.push_back(CopyJob{&v, cursor, dst});
            cursor += v.size();
        };
        auto push_packed = [&](const std::vector<uint16_t>& v, __nv_bfloat16** dst) {
            if (v.empty()) return;
            jobs.push_back(CopyJob{&v, cursor, dst});
            cursor += v.size();
        };
        auto align_q = [&]() {
            q_cursor = align64_i8(q_cursor);
            s_cursor = align16_f32(s_cursor);
        };
        auto push_quant = [&](const std::vector<uint16_t>& v, int rows, int cols, int8_t** dq, float** ds, bool align_first) {
            if (!build_i8 || v.empty() || rows <= 0 || cols <= 0) return;
            if (static_cast<size_t>(rows) * static_cast<size_t>(cols) != v.size()) return;
            if (align_first) align_q();
            qjobs.push_back(QuantJob{&v, rows, cols, q_cursor, s_cursor, dq, ds});
            q_cursor += v.size();
            s_cursor += static_cast<size_t>(rows);
        };

        push_aligned(mask_bf, &d_mask_embed);
        push_aligned(pos_bf,  &d_pos_embed);
        total_embed_params = mask_bf.size() + pos_bf.size();

        const int Hv = shape.gdn_v_heads;

        for (int li = 0; li < n_layers; ++li) {
            auto& L  = layers[static_cast<size_t>(li)];
            auto& st = staged[static_cast<size_t>(li)];

            // QSA: pack [A_q; A_k; A_v] contiguously and [B_q; B_k; B_v] contiguously for 1-launch fused QSA QKV!
            const bool can_fuse_qsa = !st.q_A.empty() && !st.q_B.empty()
                                   && !st.k_A.empty() && !st.k_B.empty()
                                   && !st.v_A.empty() && !st.v_B.empty()
                                   && (L.qsa_q_proj.rank == L.qsa_k_proj.rank)
                                   && (L.qsa_q_proj.rank == L.qsa_v_proj.rank)
                                   && (L.qsa_q_proj.in_f == L.qsa_k_proj.in_f)
                                   && (L.qsa_q_proj.in_f == L.qsa_v_proj.in_f)
                                   && ((L.qsa_q_proj.in_f & 127) == 0)
                                   && ((L.qsa_q_proj.rank & 15) == 0)
                                   && ((L.qsa_q_proj.out_f & 31) == 0)
                                   && ((L.qsa_k_proj.out_f & 31) == 0)
                                   && ((L.qsa_v_proj.out_f & 31) == 0);
            if (can_fuse_qsa) {
                cursor = align64_u16(cursor);
                push_packed(st.q_A, &L.qsa_q_proj.A);
                push_packed(st.k_A, &L.qsa_k_proj.A);
                push_packed(st.v_A, &L.qsa_v_proj.A);
                cursor = align64_u16(cursor);
                push_packed(st.q_B, &L.qsa_q_proj.B);
                push_packed(st.k_B, &L.qsa_k_proj.B);
                push_packed(st.v_B, &L.qsa_v_proj.B);
                if (build_i8) {
                    align_q();
                    push_quant(st.q_A, L.qsa_q_proj.rank,  L.qsa_q_proj.in_f, &L.qsa_q_proj.A_i8, &L.qsa_q_proj.A_sc, false);
                    push_quant(st.k_A, L.qsa_k_proj.rank,  L.qsa_k_proj.in_f, &L.qsa_k_proj.A_i8, &L.qsa_k_proj.A_sc, false);
                    push_quant(st.v_A, L.qsa_v_proj.rank,  L.qsa_v_proj.in_f, &L.qsa_v_proj.A_i8, &L.qsa_v_proj.A_sc, false);
                    align_q();
                    push_quant(st.q_B, L.qsa_q_proj.out_f, L.qsa_q_proj.rank, &L.qsa_q_proj.B_i8, &L.qsa_q_proj.B_sc, false);
                    push_quant(st.k_B, L.qsa_k_proj.out_f, L.qsa_k_proj.rank, &L.qsa_k_proj.B_i8, &L.qsa_k_proj.B_sc, false);
                    push_quant(st.v_B, L.qsa_v_proj.out_f, L.qsa_v_proj.rank, &L.qsa_v_proj.B_i8, &L.qsa_v_proj.B_sc, false);
                }
            } else {
                push_aligned(st.q_A, &L.qsa_q_proj.A); push_aligned(st.q_B, &L.qsa_q_proj.B);
                push_aligned(st.k_A, &L.qsa_k_proj.A); push_aligned(st.k_B, &L.qsa_k_proj.B);
                push_aligned(st.v_A, &L.qsa_v_proj.A); push_aligned(st.v_B, &L.qsa_v_proj.B);
            }
            push_aligned(st.o_A, &L.qsa_o_proj.A);
            push_aligned(st.o_B, &L.qsa_o_proj.B);
            push_quant(st.o_A, L.qsa_o_proj.rank,  L.qsa_o_proj.in_f, &L.qsa_o_proj.A_i8, &L.qsa_o_proj.A_sc, true);
            push_quant(st.o_B, L.qsa_o_proj.out_f, L.qsa_o_proj.rank, &L.qsa_o_proj.B_i8, &L.qsa_o_proj.B_sc, true);

            // GDN: pack [A_qkv; A_z; A_a; A_b] + [B_qkv; B_z] (split) OR [A_qkvz; A_ba] (fused) contiguously!
            const bool can_fuse_gdn_split = !st.qkv_A.empty() && !st.qkv_B.empty()
                                         && !st.z_A.empty()   && !st.z_B.empty()
                                         && !st.a_A.empty()   && !st.a_B.empty()
                                         && !st.b_A.empty()   && !st.b_B.empty()
                                         && (L.gdn_in_proj_qkv.rank == L.gdn_in_proj_z.rank)
                                         && (L.gdn_in_proj_qkv.rank == L.gdn_in_proj_a.rank)
                                         && (L.gdn_in_proj_qkv.rank == L.gdn_in_proj_b.rank)
                                         && (L.gdn_in_proj_qkv.in_f == L.gdn_in_proj_z.in_f)
                                         && (L.gdn_in_proj_qkv.in_f == L.gdn_in_proj_a.in_f)
                                         && (L.gdn_in_proj_qkv.in_f == L.gdn_in_proj_b.in_f)
                                         && ((L.gdn_in_proj_qkv.in_f & 127) == 0)
                                         && ((L.gdn_in_proj_qkv.rank & 15) == 0)
                                         && ((L.gdn_in_proj_qkv.out_f & 31) == 0)
                                         && ((L.gdn_in_proj_z.out_f & 31) == 0);
            const bool can_fuse_gdn_fused = !can_fuse_gdn_split
                                         && !st.qkvz_A.empty() && !st.qkvz_B.empty()
                                         && !st.ba_A.empty()   && !st.ba_B.empty()
                                         && (L.gdn_in_proj_qkvz.rank == L.gdn_in_proj_ba.rank)
                                         && (L.gdn_in_proj_qkvz.in_f == L.gdn_in_proj_ba.in_f)
                                         && ((L.gdn_in_proj_qkvz.in_f & 127) == 0)
                                         && ((L.gdn_in_proj_qkvz.rank & 15) == 0)
                                         && ((L.gdn_in_proj_qkvz.out_f & 31) == 0);
            if (can_fuse_gdn_split) {
                cursor = align64_u16(cursor);
                push_packed(st.qkv_A, &L.gdn_in_proj_qkv.A);
                push_packed(st.z_A,   &L.gdn_in_proj_z.A);
                push_packed(st.a_A,   &L.gdn_in_proj_a.A);
                push_packed(st.b_A,   &L.gdn_in_proj_b.A);
                cursor = align64_u16(cursor);
                push_packed(st.qkv_B, &L.gdn_in_proj_qkv.B);
                push_packed(st.z_B,   &L.gdn_in_proj_z.B);
                push_aligned(st.a_B,  &L.gdn_in_proj_a.B);
                push_aligned(st.b_B,  &L.gdn_in_proj_b.B);
                if (build_i8) {
                    align_q();
                    push_quant(st.qkv_A, L.gdn_in_proj_qkv.rank,  L.gdn_in_proj_qkv.in_f, &L.gdn_in_proj_qkv.A_i8, &L.gdn_in_proj_qkv.A_sc, false);
                    push_quant(st.z_A,   L.gdn_in_proj_z.rank,    L.gdn_in_proj_z.in_f,   &L.gdn_in_proj_z.A_i8,   &L.gdn_in_proj_z.A_sc,   false);
                    push_quant(st.a_A,   L.gdn_in_proj_a.rank,    L.gdn_in_proj_a.in_f,   &L.gdn_in_proj_a.A_i8,   &L.gdn_in_proj_a.A_sc,   false);
                    push_quant(st.b_A,   L.gdn_in_proj_b.rank,    L.gdn_in_proj_b.in_f,   &L.gdn_in_proj_b.A_i8,   &L.gdn_in_proj_b.A_sc,   false);
                    align_q();
                    push_quant(st.qkv_B, L.gdn_in_proj_qkv.out_f, L.gdn_in_proj_qkv.rank, &L.gdn_in_proj_qkv.B_i8, &L.gdn_in_proj_qkv.B_sc, false);
                    push_quant(st.z_B,   L.gdn_in_proj_z.out_f,   L.gdn_in_proj_z.rank,   &L.gdn_in_proj_z.B_i8,   &L.gdn_in_proj_z.B_sc,   false);
                }
            } else if (can_fuse_gdn_fused) {
                cursor = align64_u16(cursor);
                push_packed(st.qkvz_A, &L.gdn_in_proj_qkvz.A);
                push_packed(st.ba_A,   &L.gdn_in_proj_ba.A);
                push_aligned(st.qkvz_B, &L.gdn_in_proj_qkvz.B);
                push_aligned(st.ba_B,   &L.gdn_in_proj_ba.B);
                if (build_i8) {
                    align_q();
                    push_quant(st.qkvz_A, L.gdn_in_proj_qkvz.rank,  L.gdn_in_proj_qkvz.in_f, &L.gdn_in_proj_qkvz.A_i8, &L.gdn_in_proj_qkvz.A_sc, false);
                    push_quant(st.ba_A,   L.gdn_in_proj_ba.rank,    L.gdn_in_proj_ba.in_f,   &L.gdn_in_proj_ba.A_i8,   &L.gdn_in_proj_ba.A_sc,   false);
                    push_quant(st.qkvz_B, L.gdn_in_proj_qkvz.out_f, L.gdn_in_proj_qkvz.rank, &L.gdn_in_proj_qkvz.B_i8, &L.gdn_in_proj_qkvz.B_sc, true);
                }
            } else {
                push_aligned(st.qkvz_A, &L.gdn_in_proj_qkvz.A); push_aligned(st.qkvz_B, &L.gdn_in_proj_qkvz.B);
                push_aligned(st.qkv_A,  &L.gdn_in_proj_qkv.A);  push_aligned(st.qkv_B,  &L.gdn_in_proj_qkv.B);
                push_aligned(st.z_A,    &L.gdn_in_proj_z.A);    push_aligned(st.z_B,    &L.gdn_in_proj_z.B);
                push_aligned(st.ba_A,   &L.gdn_in_proj_ba.A);   push_aligned(st.ba_B,   &L.gdn_in_proj_ba.B);
                push_aligned(st.a_A,    &L.gdn_in_proj_a.A);    push_aligned(st.a_B,    &L.gdn_in_proj_a.B);
                push_aligned(st.b_A,    &L.gdn_in_proj_b.A);    push_aligned(st.b_B,    &L.gdn_in_proj_b.B);
            }
            push_aligned(st.out_A, &L.gdn_out_proj.A);
            push_aligned(st.out_B, &L.gdn_out_proj.B);
            push_quant(st.out_A, L.gdn_out_proj.rank,  L.gdn_out_proj.in_f, &L.gdn_out_proj.A_i8, &L.gdn_out_proj.A_sc, true);
            push_quant(st.out_B, L.gdn_out_proj.out_f, L.gdn_out_proj.rank, &L.gdn_out_proj.B_i8, &L.gdn_out_proj.B_sc, true);

            // Remember eligibility flags to bind GPU pointers right after cudaMalloc!
            L.qsa_fused.enabled = can_fuse_qsa;
            L.gdn_fused.enabled = can_fuse_gdn_split || can_fuse_gdn_fused;
        }

        const size_t total_u16 = align64_u16(cursor);
        std::vector<uint16_t> host_blob(total_u16, 0u);
        for (const auto& j : jobs) {
            std::memcpy(host_blob.data() + j.off, j.src->data(), j.src->size() * sizeof(uint16_t));
        }

        weight_blob_bytes = total_u16 * sizeof(uint16_t);
        if (cudaMalloc(&d_weight_blob, weight_blob_bytes) != cudaSuccess) {
            throw std::runtime_error("SoloSpecM3Adapter: cudaMalloc weight blob failed");
        }
        if (cudaMemcpy(d_weight_blob, host_blob.data(), weight_blob_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            throw std::runtime_error("SoloSpecM3Adapter: cudaMemcpy weight blob failed");
        }
        for (const auto& j : jobs) {
            *j.dst = d_weight_blob + j.off;
        }

        // Wave 8C2: Load-time per-row symmetric INT8 quantization (zero .optc-lora format change!)
        if (build_i8 && !qjobs.empty()) {
            const size_t total_q = align64_i8(q_cursor);
            const size_t total_s = align16_f32(s_cursor);
            std::vector<int8_t> host_q(total_q, 0);
            std::vector<float>  host_s(total_s, 0.0f);
            for (const auto& qj : qjobs) {
                const uint16_t* src = qj.src->data();
                int8_t* dst_q       = host_q.data() + qj.q_off;
                float*  dst_s       = host_s.data() + qj.s_off;
                const int rows = qj.rows;
                const int cols = qj.cols;
                for (int r = 0; r < rows; ++r) {
                    const uint16_t* srow = src + static_cast<size_t>(r) * cols;
                    int8_t*         drow = dst_q + static_cast<size_t>(r) * cols;
                    float amax = 0.0f;
                    for (int c = 0; c < cols; ++c) {
                        const float v = std::fabs(bf16_bits_to_f32(srow[c]));
                        if (v > amax) amax = v;
                    }
                    const float sc  = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
                    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                    dst_s[r] = sc;
                    if (inv > 0.0f) {
                        for (int c = 0; c < cols; ++c) {
                            const float v = bf16_bits_to_f32(srow[c]) * inv;
                            int q = static_cast<int>(std::lrintf(v));
                            if (q > 127) q = 127;
                            if (q < -127) q = -127;
                            drow[c] = static_cast<int8_t>(q);
                        }
                    } else {
                        std::memset(drow, 0, static_cast<size_t>(cols));
                    }
                }
            }
            qweight_blob_bytes = total_q * sizeof(int8_t);
            qscale_blob_bytes  = total_s * sizeof(float);
            if (cudaMalloc(&d_qweight_blob, qweight_blob_bytes) != cudaSuccess) {
                throw std::runtime_error("SoloSpecM3Adapter: cudaMalloc qweight blob failed");
            }
            if (cudaMalloc(&d_qscale_blob, qscale_blob_bytes) != cudaSuccess) {
                throw std::runtime_error("SoloSpecM3Adapter: cudaMalloc qscale blob failed");
            }
            if (cudaMemcpy(d_qweight_blob, host_q.data(), qweight_blob_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                throw std::runtime_error("SoloSpecM3Adapter: cudaMemcpy qweight blob failed");
            }
            if (cudaMemcpy(d_qscale_blob, host_s.data(), qscale_blob_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                throw std::runtime_error("SoloSpecM3Adapter: cudaMemcpy qscale blob failed");
            }
            for (const auto& qj : qjobs) {
                *qj.dst_q = d_qweight_blob + qj.q_off;
                *qj.dst_s = d_qscale_blob  + qj.s_off;
            }
        }

        // Bind fused descriptors & tally exact loaded params (NOW that all A/B GPU pointers are bound!)
        total_lora_params = 0;
        num_loaded_projs  = 0;
        auto tally = [&](const SoloSpecLoRAMat& m) {
            if (m.valid()) { total_lora_params += m.num_params(); ++num_loaded_projs; }
        };

        for (int li = 0; li < n_layers; ++li) {
            auto& L = layers[static_cast<size_t>(li)];
            tally(L.qsa_q_proj); tally(L.qsa_k_proj); tally(L.qsa_v_proj); tally(L.qsa_o_proj);
            tally(L.gdn_in_proj_qkvz); tally(L.gdn_in_proj_qkv); tally(L.gdn_in_proj_z);
            tally(L.gdn_in_proj_ba); tally(L.gdn_in_proj_a); tally(L.gdn_in_proj_b); tally(L.gdn_out_proj);

            if (L.qsa_fused.enabled) {
                L.qsa_fused.A_cat    = L.qsa_q_proj.A;
                L.qsa_fused.B_cat    = L.qsa_q_proj.B;
                L.qsa_fused.A_cat_i8 = L.qsa_q_proj.A_i8;
                L.qsa_fused.A_cat_sc = L.qsa_q_proj.A_sc;
                L.qsa_fused.B_cat_i8 = L.qsa_q_proj.B_i8;
                L.qsa_fused.B_cat_sc = L.qsa_q_proj.B_sc;
                L.qsa_fused.rank     = L.qsa_q_proj.rank;
                L.qsa_fused.in_f     = L.qsa_q_proj.in_f;
                L.qsa_fused.n_q      = L.qsa_q_proj.out_f;
                L.qsa_fused.n_k      = L.qsa_k_proj.out_f;
                L.qsa_fused.n_v      = L.qsa_v_proj.out_f;
            }
            if (L.gdn_fused.enabled) {
                if (L.gdn_in_proj_qkv.valid()) {
                    const int r = L.gdn_in_proj_qkv.rank;
                    L.gdn_fused.A_cat     = L.gdn_in_proj_qkv.A;
                    L.gdn_fused.B_qkvz    = L.gdn_in_proj_qkv.B;
                    L.gdn_fused.A_cat_i8  = L.gdn_in_proj_qkv.A_i8;
                    L.gdn_fused.A_cat_sc  = L.gdn_in_proj_qkv.A_sc;
                    L.gdn_fused.B_qkvz_i8 = L.gdn_in_proj_qkv.B_i8;
                    L.gdn_fused.B_qkvz_sc = L.gdn_in_proj_qkv.B_sc;
                    L.gdn_fused.B_a       = L.gdn_in_proj_a.B;
                    L.gdn_fused.B_b       = L.gdn_in_proj_b.B;
                    L.gdn_fused.rank      = r;
                    L.gdn_fused.r_tot     = 4 * r;
                    L.gdn_fused.in_f      = L.gdn_in_proj_qkv.in_f;
                    L.gdn_fused.n_qkv     = L.gdn_in_proj_qkv.out_f;
                    L.gdn_fused.n_z       = L.gdn_in_proj_z.out_f;
                    L.gdn_fused.r_off_qkv = 0;
                    L.gdn_fused.r_off_z   = r;
                    L.gdn_fused.r_off_a   = 2 * r;
                    L.gdn_fused.r_off_b   = 3 * r;
                } else {
                    const int r = L.gdn_in_proj_qkvz.rank;
                    L.gdn_fused.A_cat     = L.gdn_in_proj_qkvz.A;
                    L.gdn_fused.B_qkvz    = L.gdn_in_proj_qkvz.B;
                    L.gdn_fused.A_cat_i8  = L.gdn_in_proj_qkvz.A_i8;
                    L.gdn_fused.A_cat_sc  = L.gdn_in_proj_qkvz.A_sc;
                    L.gdn_fused.B_qkvz_i8 = L.gdn_in_proj_qkvz.B_i8;
                    L.gdn_fused.B_qkvz_sc = L.gdn_in_proj_qkvz.B_sc;
                    L.gdn_fused.B_b       = L.gdn_in_proj_ba.B;
                    L.gdn_fused.B_a       = L.gdn_in_proj_ba.B + static_cast<size_t>(Hv) * r;
                    L.gdn_fused.rank      = r;
                    L.gdn_fused.r_tot     = 2 * r;
                    L.gdn_fused.in_f      = L.gdn_in_proj_qkvz.in_f;
                    L.gdn_fused.n_qkv     = L.gdn_in_proj_qkvz.out_f;
                    L.gdn_fused.n_z       = 0;
                    L.gdn_fused.r_off_qkv = 0;
                    L.gdn_fused.r_off_z   = 0;
                    L.gdn_fused.r_off_a   = r;
                    L.gdn_fused.r_off_b   = r;
                }
            }
        }

        allocate_runtime_scratch(shape, max_seen_rank);
        if (litetree.loaded) {
            litetree_gpu.upload_from_host(litetree);
        }
        loaded_ = true;
    }

    // ------------------------------------------------------------------------
    // Load Real Trained `.optc-lora` Checkpoint Exported by `train_solospec_m1_colab.py`
    // ------------------------------------------------------------------------
    void load_optc_lora(const std::string& path, const ModelShape& shape) {
        release();
        std::ifstream fh(path, std::ios::binary);
        if (!fh) {
            throw std::runtime_error("SoloSpecM3Adapter::load_optc_lora: cannot open " + path);
        }

        OptcLoraFileHeader hdr{};
        fh.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!fh || std::memcmp(hdr.magic, kOptcLoraMagic, 8) != 0 || hdr.version != kOptcLoraVersion) {
            throw std::runtime_error("SoloSpecM3Adapter::load_optc_lora: invalid OPTCLORA header in " + path);
        }

        metadata_json.resize(static_cast<size_t>(hdr.meta_bytes));
        if (hdr.meta_bytes > 0) {
            fh.seekg(static_cast<std::streamoff>(hdr.meta_off), std::ios::beg);
            fh.read(metadata_json.data(), static_cast<std::streamsize>(hdr.meta_bytes));
        }

        double dv = 0.0;
        lora_rank  = json_extract_double(metadata_json, "r", dv) ? static_cast<int>(dv) : 64;
        lora_alpha = json_extract_double(metadata_json, "lora_alpha", dv) ? static_cast<float>(dv) : 128.0f;
        block_size = json_extract_double(metadata_json, "block_size", dv) ? static_cast<int>(dv) : 16;
        mask_token_id = json_extract_double(metadata_json, "mask_token_id", dv) ? static_cast<int>(dv) : 248063;
        draft_shared_topk_meta = json_extract_double(metadata_json, "draft_shared_topk", dv) ? static_cast<int>(dv) : 0;
        exit_layer     = json_extract_double(metadata_json, "exit_layer", dv) ? static_cast<int>(dv) : 0;
        bridge_mlp_dim = json_extract_double(metadata_json, "bridge_mlp_dim", dv) ? static_cast<int>(dv) : 0;
        lora_scale  = lora_alpha / static_cast<float>(std::max(lora_rank, 1));
        hidden_size = shape.hidden_size;
        vocab_size  = shape.vocab_size;
        n_layers    = shape.n_layers;
        layers.assign(static_cast<size_t>(n_layers), SoloSpecLayerLoRA{});

        std::vector<OptcLoraFileEntry> entries(hdr.num_tensors);
        fh.seekg(static_cast<std::streamoff>(hdr.dir_off), std::ios::beg);
        fh.read(reinterpret_cast<char*>(entries.data()), static_cast<std::streamsize>(entries.size() * sizeof(OptcLoraFileEntry)));
        if (!fh) {
            throw std::runtime_error("SoloSpecM3Adapter::load_optc_lora: truncated directory in " + path);
        }

        std::vector<uint16_t> mask_bf, pos_bf;
        std::vector<uint16_t> br_hc_gate, br_w_gate, br_w_up, br_w_down;
        std::vector<float>    br_in_norm, br_out_norm;
        int                   br_inferred_mlp_dim = 0;
        std::vector<StagedLayerHost> staged(static_cast<size_t>(n_layers));
        std::vector<uint8_t> raw_tmp;
        int max_seen_rank = lora_rank;
        bool has_any_litetree = false;
        SoloSpecLiteTreeConfig lt_cfg{};
        lt_cfg.depth = block_size;
        lt_cfg.hidden_size = hidden_size;
        lt_cfg.mask_id = mask_token_id;

        auto store_proj = [&](int li, const std::string& proj, bool is_A, int r0, int r1, std::vector<uint16_t>&& bf) {
            if (li < 0 || li >= n_layers) return;
            auto& L  = layers[static_cast<size_t>(li)];
            auto& st = staged[static_cast<size_t>(li)];
            SoloSpecLoRAMat*      mat = nullptr;
            std::vector<uint16_t>* dst = nullptr;
            bool is_qsa_q = false;
            if      (proj == "q_proj")       { mat = &L.qsa_q_proj;       dst = is_A ? &st.q_A    : &st.q_B;    is_qsa_q = true; }
            else if (proj == "k_proj")       { mat = &L.qsa_k_proj;       dst = is_A ? &st.k_A    : &st.k_B; }
            else if (proj == "v_proj")       { mat = &L.qsa_v_proj;       dst = is_A ? &st.v_A    : &st.v_B; }
            else if (proj == "o_proj")       { mat = &L.qsa_o_proj;       dst = is_A ? &st.o_A    : &st.o_B; }
            else if (proj == "in_proj_qkvz") { mat = &L.gdn_in_proj_qkvz; dst = is_A ? &st.qkvz_A : &st.qkvz_B; }
            else if (proj == "in_proj_qkv")  { mat = &L.gdn_in_proj_qkv;  dst = is_A ? &st.qkv_A  : &st.qkv_B; }
            else if (proj == "in_proj_z")    { mat = &L.gdn_in_proj_z;    dst = is_A ? &st.z_A    : &st.z_B; }
            else if (proj == "in_proj_ba")   { mat = &L.gdn_in_proj_ba;   dst = is_A ? &st.ba_A   : &st.ba_B; }
            else if (proj == "in_proj_a")    { mat = &L.gdn_in_proj_a;    dst = is_A ? &st.a_A    : &st.a_B; }
            else if (proj == "in_proj_b")    { mat = &L.gdn_in_proj_b;    dst = is_A ? &st.b_A    : &st.b_B; }
            else if (proj == "out_proj")     { mat = &L.gdn_out_proj;     dst = is_A ? &st.out_A  : &st.out_B; }
            else return;

            if (is_A) {
                mat->rank = r0;
                mat->in_f = r1;
                max_seen_rank = std::max(max_seen_rank, r0);
            } else {
                mat->out_f = r0;
                mat->rank  = r1;
                max_seen_rank = std::max(max_seen_rank, r1);
                if (is_qsa_q && r0 == 2 * shape.qsa_q_heads * shape.qsa_head_dim) {
                    deinterleave_q_gate_rows_u16(bf, shape.qsa_q_heads, shape.qsa_head_dim, r1);
                }
            }
            *dst = std::move(bf);
        };

        for (const auto& e : entries) {
            char nbuf[129];
            std::memcpy(nbuf, e.name, 128);
            nbuf[128] = '\0';
            const std::string name(nbuf);

            raw_tmp.resize(static_cast<size_t>(e.nbytes));
            if (e.nbytes > 0) {
                fh.seekg(static_cast<std::streamoff>(e.offset), std::ios::beg);
                fh.read(reinterpret_cast<char*>(raw_tmp.data()), static_cast<std::streamsize>(e.nbytes));
            }

            if (name == "solospec.mask_embed") {
                mask_bf = decode_to_bf16_u16(raw_tmp.data(), raw_tmp.size(), e.dtype_code);
                continue;
            }
            if (name == "solospec.pos_embed") {
                if (e.ndim >= 1 && e.shape[0] > 0) block_size = static_cast<int>(e.shape[0]);
                pos_bf = decode_to_bf16_u16(raw_tmp.data(), raw_tmp.size(), e.dtype_code);
                continue;
            }
            if (name.rfind("solospec.bridge.", 0) == 0) {
                const std::string sub = name.substr(16);
                if      (sub == "hc_gate")  { br_hc_gate  = decode_to_bf16_u16(raw_tmp.data(), raw_tmp.size(), e.dtype_code); }
                else if (sub == "in_norm")  { br_in_norm  = decode_to_f32(raw_tmp.data(), raw_tmp.size(), e.dtype_code); }
                else if (sub == "w_gate")   {
                    if (e.ndim >= 1 && e.shape[0] > 0) br_inferred_mlp_dim = static_cast<int>(e.shape[0]);
                    br_w_gate = decode_to_bf16_u16(raw_tmp.data(), raw_tmp.size(), e.dtype_code);
                }
                else if (sub == "w_up")     { br_w_up     = decode_to_bf16_u16(raw_tmp.data(), raw_tmp.size(), e.dtype_code); }
                else if (sub == "w_down")   { br_w_down   = decode_to_bf16_u16(raw_tmp.data(), raw_tmp.size(), e.dtype_code); }
                else if (sub == "out_norm") { br_out_norm = decode_to_f32(raw_tmp.data(), raw_tmp.size(), e.dtype_code); }
                continue;
            }
            if (name.rfind("litetree.", 0) == 0) {
                has_any_litetree = true;
                const std::string sub = name.substr(9);
                auto fv = decode_to_f32(raw_tmp.data(), raw_tmp.size(), e.dtype_code);
                if      (sub == "Wh.weight")    { lt_cfg.proj_dim = static_cast<int>(e.shape[0]); lt_cfg.hidden_size = static_cast<int>(e.shape[1]); litetree.Wh = std::move(fv); }
                else if (sub == "ln_h.weight")  { litetree.ln_h_w = std::move(fv); }
                else if (sub == "ln_h.bias")    { litetree.ln_h_b = std::move(fv); }
                else if (sub == "Wm.weight")    { lt_cfg.comp_dim = static_cast<int>(e.shape[0]); litetree.Wm = std::move(fv); }
                else if (sub == "Wu.weight")    { litetree.Wu = std::move(fv); }
                else if (sub == "ln_u.weight")  { litetree.ln_u_w = std::move(fv); }
                else if (sub == "ln_u.bias")    { litetree.ln_u_b = std::move(fv); }
                else if (sub == "Wv.weight")    { litetree.Wv = std::move(fv); }
                else if (sub == "M")            { litetree.M = std::move(fv); }
                else if (sub == "g")            { litetree.g = std::move(fv); }
                else if (sub == "gh")           { litetree.gh = std::move(fv); }
                else if (sub == "w_tok.weight") { litetree.w_tok = std::move(fv); }
                else if (sub == "cross.weight") { litetree.cross = std::move(fv); }
                else if (sub == "mlp1.weight")  { lt_cfg.mlp_dim = static_cast<int>(e.shape[0]); litetree.mlp1_w = std::move(fv); }
                else if (sub == "mlp1.bias")    { litetree.mlp1_b = std::move(fv); }
                else if (sub == "mlp2.weight")  { lt_cfg.top_k = static_cast<int>(e.shape[0]) - 2; litetree.mlp2_w = std::move(fv); }
                else if (sub == "mlp2.bias")    { litetree.mlp2_b = std::move(fv); }
                else if (sub == "log_a")        { lt_cfg.depth = static_cast<int>(e.shape[0]); litetree.log_a = std::move(fv); }
                else if (sub == "T")            { litetree.T = std::move(fv); }
                else if (sub == "eq")           { litetree.eq = std::move(fv); }
                else if (sub == "bn")           { litetree.bn = std::move(fv); }
                continue;
            }

            const size_t lpos = name.find("layers.");
            if (lpos == std::string::npos) continue;
            const size_t dot_after_li = name.find('.', lpos + 7);
            if (dot_after_li == std::string::npos) continue;
            const int li = std::atoi(name.substr(lpos + 7, dot_after_li - (lpos + 7)).c_str());

            bool is_A = false;
            size_t lora_pos = name.rfind(".lora_A.weight");
            if (lora_pos != std::string::npos) {
                is_A = true;
            } else {
                lora_pos = name.rfind(".lora_B.weight");
                if (lora_pos == std::string::npos) continue;
                is_A = false;
            }
            const size_t proj_dot = name.rfind('.', lora_pos - 1);
            if (proj_dot == std::string::npos) continue;
            const std::string proj = name.substr(proj_dot + 1, lora_pos - proj_dot - 1);

            auto bf = decode_to_bf16_u16(raw_tmp.data(), raw_tmp.size(), e.dtype_code);
            store_proj(li, proj, is_A, static_cast<int>(e.shape[0]), static_cast<int>(e.shape[1]), std::move(bf));
        }

        if (mask_bf.empty()) mask_bf.assign(static_cast<size_t>(hidden_size), 0u);
        if (pos_bf.empty())  pos_bf.assign(static_cast<size_t>(block_size) * hidden_size, 0u);

        if (has_any_litetree && !litetree.Wh.empty() && !litetree.mlp2_w.empty()) {
            litetree.cfg = lt_cfg;
            litetree.loaded = true;
        }

        if (exit_layer > 0) {
            if (exit_layer >= n_layers) {
                throw std::runtime_error(
                    "SoloSpecM3Adapter::load_optc_lora: exit_layer=" + std::to_string(exit_layer)
                    + " must be < n_layers=" + std::to_string(n_layers));
            }
            if (bridge_mlp_dim <= 0 && br_inferred_mlp_dim > 0) {
                bridge_mlp_dim = br_inferred_mlp_dim;
            }
            if (br_hc_gate.empty() || br_in_norm.empty() || br_w_gate.empty()
                || br_w_up.empty() || br_w_down.empty() || br_out_norm.empty()) {
                throw std::runtime_error(
                    "SoloSpecM3Adapter::load_optc_lora: exit_layer=" + std::to_string(exit_layer)
                    + " requires all 6 solospec.bridge.* tensors in " + path);
            }
            bridge_gpu.upload(hidden_size, bridge_mlp_dim,
                              br_hc_gate, br_in_norm, br_w_gate, br_w_up, br_w_down, br_out_norm);
        }

        finalize_upload_and_fuse(shape, mask_bf, pos_bf, staged, max_seen_rank);
    }

    // ------------------------------------------------------------------------
    // Synthetic Authentic `r=64` (~65.04M-param) BF16 LoRA Init for RTX 5090 Benchmarking!
    // ------------------------------------------------------------------------
    void init_synthetic(
        const ModelShape& shape,
        int rank = 64,
        float alpha = 128.0f,
        int blk_size = 16,
        uint64_t seed = 42,
        bool fused_gdn = false,
        bool with_litetree = true,
        int exit_layer_in = 0,
        int bridge_mlp_dim_in = 4096
    ) {
        release();
        lora_rank     = rank;
        lora_alpha    = alpha;
        lora_scale    = alpha / static_cast<float>(std::max(rank, 1));
        block_size    = blk_size;
        hidden_size   = shape.hidden_size;
        vocab_size    = shape.vocab_size;
        mask_token_id = std::min(248063, std::max(0, shape.vocab_size - 1));
        n_layers      = shape.n_layers;
        exit_layer    = (exit_layer_in > 0 && exit_layer_in < n_layers) ? exit_layer_in : 0;
        bridge_mlp_dim = (exit_layer > 0) ? bridge_mlp_dim_in : 0;
        layers.assign(static_cast<size_t>(n_layers), SoloSpecLayerLoRA{});

        const int H     = shape.hidden_size;
        const int C_q   = shape.qsa_q_heads * shape.qsa_head_dim;
        const int C_kv  = shape.qsa_kv_heads * shape.qsa_head_dim;
        const int C_k   = shape.gdn_k_heads * shape.gdn_head_dim;
        const int C_v   = shape.gdn_v_heads * shape.gdn_head_dim;
        const int C_qkv = 2 * C_k + C_v;
        const int Hv    = shape.gdn_v_heads;

        uint64_t rng = seed ^ 0x9E3779B97F4A7C15ULL;
        auto fill_rand = [&](std::vector<uint16_t>& dst, size_t elems, float sd) {
            dst.resize(elems);
            for (size_t i = 0; i < elems; ++i) {
                rng += 0x9E3779B97F4A7C15ULL;
                uint64_t z = rng;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                z = z ^ (z >> 31);
                const float f = static_cast<float>(static_cast<int32_t>(z >> 40)) * (1.0f / 8388608.0f) * sd;
                dst[i] = f32_to_bf16_bits(f);
            }
        };

        auto init_mat = [&](SoloSpecLoRAMat& m, std::vector<uint16_t>& a_buf, std::vector<uint16_t>& b_buf, int out_f, int in_f) {
            m.in_f  = in_f;
            m.out_f = out_f;
            m.rank  = rank;
            fill_rand(a_buf, static_cast<size_t>(rank) * in_f,  0.02f);
            fill_rand(b_buf, static_cast<size_t>(out_f) * rank, 0.005f);
        };

        std::vector<uint16_t> mask_bf, pos_bf;
        fill_rand(mask_bf, static_cast<size_t>(H), 0.02f);
        fill_rand(pos_bf,  static_cast<size_t>(block_size) * H, 0.01f);

        std::vector<StagedLayerHost> staged(static_cast<size_t>(n_layers));
        const int lora_layer_limit = (exit_layer > 0) ? exit_layer : n_layers;
        for (int li = 0; li < lora_layer_limit; ++li) {
            auto& L  = layers[static_cast<size_t>(li)];
            auto& st = staged[static_cast<size_t>(li)];
            if (shape.layer_types[li] == LayerType::QSA) {
                init_mat(L.qsa_q_proj, st.q_A, st.q_B, 2 * C_q, H);
                init_mat(L.qsa_k_proj, st.k_A, st.k_B, C_kv,    H);
                init_mat(L.qsa_v_proj, st.v_A, st.v_B, C_kv,    H);
                init_mat(L.qsa_o_proj, st.o_A, st.o_B, H,       C_q);
            } else {
                if (fused_gdn) {
                    init_mat(L.gdn_in_proj_qkvz, st.qkvz_A, st.qkvz_B, C_qkv + C_v, H);
                    init_mat(L.gdn_in_proj_ba,   st.ba_A,   st.ba_B,   2 * Hv,      H);
                } else {
                    init_mat(L.gdn_in_proj_qkv, st.qkv_A, st.qkv_B, C_qkv, H);
                    init_mat(L.gdn_in_proj_z,   st.z_A,   st.z_B,   C_v,   H);
                    init_mat(L.gdn_in_proj_a,   st.a_A,   st.a_B,   Hv,    H);
                    init_mat(L.gdn_in_proj_b,   st.b_A,   st.b_B,   Hv,    H);
                }
                init_mat(L.gdn_out_proj, st.out_A, st.out_B, H, C_v);
            }
        }

        if (with_litetree) {
            SoloSpecLiteTreeConfig ltc{};
            ltc.depth = block_size;
            ltc.hidden_size = H;
            ltc.mask_id = mask_token_id;
            litetree.init_identity(ltc);
        }

        if (exit_layer > 0) {
            std::vector<uint16_t> br_hc(static_cast<size_t>(4) * H, f32_to_bf16_bits(0.25f));
            std::vector<float>    br_in(static_cast<size_t>(H), 1.0f);
            std::vector<float>    br_out(static_cast<size_t>(H), 1.0f);
            std::vector<uint16_t> br_wg, br_wu, br_wd;
            fill_rand(br_wg, static_cast<size_t>(bridge_mlp_dim) * H, 0.02f);
            fill_rand(br_wu, static_cast<size_t>(bridge_mlp_dim) * H, 0.02f);
            fill_rand(br_wd, static_cast<size_t>(H) * bridge_mlp_dim, 0.01f);
            bridge_gpu.upload(H, bridge_mlp_dim, br_hc, br_in, br_wg, br_wu, br_wd, br_out);
        }

        finalize_upload_and_fuse(shape, mask_bf, pos_bf, staged, rank);
    }

    // ------------------------------------------------------------------------
    // Runtime Launch Helpers (Fused Fast Path + General Fallback, 100% CUDA-Graph Safe!)
    // ------------------------------------------------------------------------

    bool layer_uses_fused_gdn(int li) const {
        return loaded_ && li >= 0 && li < n_layers && layers[static_cast<size_t>(li)].gdn_fused.enabled;
    }

    void upload_carry_meta_async(
        const int32_t* carry_ids,
        const float*   carry_probs,
        int B_d,
        int carry_k,
        cudaStream_t stream
    ) {
        if (!loaded_ || h_carry_meta == nullptr || d_carry_meta == nullptr) return;
        const int bd = std::max(0, std::min(B_d, kSoloSpecMaxBlock));
        const int ck = (carry_ids != nullptr && carry_probs != nullptr)
            ? std::max(0, std::min(carry_k, kSoloSpecMaxCarry))
            : 0;
        h_carry_meta->carry_k = ck;
        h_carry_meta->block_d = bd;
        if (ck > 0 && bd > 0) {
            for (int d = 0; d < bd; ++d) {
                for (int k = 0; k < ck; ++k) {
                    h_carry_meta->carry_ids[d * kSoloSpecMaxCarry + k]   = carry_ids[d * carry_k + k];
                    h_carry_meta->carry_probs[d * kSoloSpecMaxCarry + k] = carry_probs[d * carry_k + k];
                }
            }
            cudaMemcpyAsync(d_carry_meta, h_carry_meta, sizeof(SoloSpecCarryDeviceMeta), cudaMemcpyHostToDevice, stream);
        } else {
            cudaMemcpyAsync(d_carry_meta, h_carry_meta, 16, cudaMemcpyHostToDevice, stream);
        }
    }

    void launch_inject_draft_embed_hc4(
        const __nv_bfloat16* embed_tokens,
        __nv_bfloat16* dX_hc4,
        int T_ver,
        int B_d,
        int H,
        cudaStream_t stream
    ) const {
        if (!loaded_ || B_d <= 0 || d_mask_embed == nullptr || d_pos_embed == nullptr) return;
        solospec_kernels::solospec_inject_draft_embed_hc4_kernel<<<B_d, 256, 0, stream>>>(
            embed_tokens, d_mask_embed, d_pos_embed, d_carry_meta, dX_hc4,
            T_ver, B_d, H, vocab_size, block_size);
    }

    // Option B: Direct synchronous-stream Early-Exit Draft Bridge launch (for standalone / unit tests)
    void launch_early_exit_bridge(
        const __nv_bfloat16* d_x4,
        __nv_bfloat16*       d_y_out,
        int B_d,
        int H,
        cudaStream_t stream
    ) const {
        if (!has_early_exit() || B_d <= 0) return;
        bridge_gpu.launch(d_x4, d_y_out, B_d, H, stream);
    }

    // Option B: Snapshot dX[draft_start..draft_start+B_d-1, 4, H] on st_main and fork EarlyExitDraftBridge
    // onto st_lora so it overlaps 100% with verifier layers exit_layer..n_layers-1 (CUDA-Graph capture safe!).
    void launch_early_exit_bridge_async(
        const __nv_bfloat16* d_x4_src,
        int B_d,
        int H,
        cudaStream_t st_main
    ) const {
        if (!has_early_exit() || B_d <= 0) return;
        const size_t x4_bytes = static_cast<size_t>(B_d) * 4 * static_cast<size_t>(H) * sizeof(__nv_bfloat16);
        cudaMemcpyAsync(bridge_gpu.d_draft_exit_x4, d_x4_src, x4_bytes, cudaMemcpyDeviceToDevice, st_main);
        if (st_lora != nullptr && ev_bridge_fork != nullptr && ev_bridge_done != nullptr) {
            cudaEventRecord(ev_bridge_fork, st_main);
            cudaStreamWaitEvent(st_lora, ev_bridge_fork, 0);
            bridge_gpu.launch(bridge_gpu.d_draft_exit_x4, bridge_gpu.d_bridge_out, B_d, H, st_lora);
            cudaEventRecord(ev_bridge_done, st_lora);
        } else {
            bridge_gpu.launch(bridge_gpu.d_draft_exit_x4, bridge_gpu.d_bridge_out, B_d, H, st_main);
        }
    }

    // Option B: Join st_lora bridge completion back onto st_main and copy bridged rows -> d_y_dst[B_d, H]!
    void wait_and_copy_early_exit_bridge(
        __nv_bfloat16* d_y_dst,
        int B_d,
        int H,
        cudaStream_t st_main
    ) const {
        if (!has_early_exit() || B_d <= 0) return;
        if (st_lora != nullptr && ev_bridge_done != nullptr) {
            cudaStreamWaitEvent(st_main, ev_bridge_done, 0);
        }
        const size_t y_bytes = static_cast<size_t>(B_d) * static_cast<size_t>(H) * sizeof(__nv_bfloat16);
        cudaMemcpyAsync(d_y_dst, bridge_gpu.d_bridge_out, y_bytes, cudaMemcpyDeviceToDevice, st_main);
    }

    // Fused GDN `in_proj_qkv + in_proj_z + in_proj_a + in_proj_b`:
    //   - Stage 1 computes ALL 4 (or 2 fused) projections in ONE 128-CTA launch reading `dY_in` ONCE!
    //   - Stage 2 updates BOTH `qkv` and `z` in `dTmp` in ONE 384-CTA launch!
    //   - Follow after `ev_join` with `launch_gdn_ab_lora_from_fused_h(...)` reading `d_h_part_main` from L2!
    void launch_gdn_qkvz_lora(
        int li, const __nv_bfloat16* dY_in, __nv_bfloat16* dTmp,
        int T_ver, int T_msk, int C_qkv, int C_v, cudaStream_t stream
    ) const {
        if (!loaded_ || T_msk <= 0 || li < 0 || li >= n_layers) return;
        const auto& L = layers[static_cast<size_t>(li)];
        const int ld_y = C_qkv + C_v;

        if (L.gdn_fused.enabled) {
            const auto& f = L.gdn_fused;
            const int sk      = solospec_kernels::choose_lora_sk(f.r_tot, f.in_f);
            const int m_tiles = (T_msk + 15) / 16;
            const dim3 g1(static_cast<unsigned int>((f.r_tot + 7) / 8), static_cast<unsigned int>(sk), static_cast<unsigned int>(m_tiles));
            solospec_kernels::solospec_lora_stage1_tc_kernel<false><<<g1, 128, 0, stream>>>(
                dY_in + static_cast<size_t>(T_ver) * f.in_f, f.A_cat, d_h_part_main, T_msk, f.in_f, f.r_tot, sk);

            __nv_bfloat16* y_qkv = dTmp + static_cast<size_t>(T_ver) * ld_y;
            __nv_bfloat16* y_z   = (f.n_z > 0) ? (y_qkv + f.n_qkv) : nullptr;
            const int n_all      = f.n_qkv + f.n_z;
            const dim3 g2(static_cast<unsigned int>((n_all + 31) / 32), static_cast<unsigned int>(m_tiles));
            solospec_kernels::solospec_lora_stage2_multi_tc_kernel<4><<<g2, 128, 0, stream>>>(
                d_h_part_main, f.B_qkvz,
                y_qkv, ld_y, f.n_qkv, f.r_off_qkv,
                y_z,   ld_y, f.n_z,   f.r_off_z,
                nullptr, 0, 0, 0,
                T_msk, f.rank, f.r_tot, sk, lora_scale);
            return;
        }

        // General non-fused fallback (partial checkpoints or arbitrary rank)
        if (L.gdn_in_proj_qkvz.valid()) {
            const auto& m = L.gdn_in_proj_qkvz;
            solospec_kernels::solospec_lora_add_rows_bf16(
                dY_in, T_ver, m.A, m.B, dTmp, T_ver, T_msk, m.in_f, m.out_f, m.rank,
                0, ld_y, lora_scale, d_h_part_main, stream);
        } else {
            if (L.gdn_in_proj_qkv.valid()) {
                const auto& m = L.gdn_in_proj_qkv;
                solospec_kernels::solospec_lora_add_rows_bf16(
                    dY_in, T_ver, m.A, m.B, dTmp, T_ver, T_msk, m.in_f, m.out_f, m.rank,
                    0, ld_y, lora_scale, d_h_part_main, stream);
            }
            if (L.gdn_in_proj_z.valid()) {
                const auto& m = L.gdn_in_proj_z;
                solospec_kernels::solospec_lora_add_rows_bf16(
                    dY_in, T_ver, m.A, m.B, dTmp, T_ver, T_msk, m.in_f, m.out_f, m.rank,
                    C_qkv, ld_y, lora_scale, d_h_part_main, stream);
            }
        }
    }

    // Fused GDN a/b patch consuming `d_h_part_main` ALREADY computed by `launch_gdn_qkvz_lora` (ZERO extra Stage-1!)
    void launch_gdn_ab_lora_from_fused_h(
        int li, const __nv_bfloat16* dY_in,
        const __nv_bfloat16* W_a, const __nv_bfloat16* W_b,
        const float* A_log, const float* dt_bias,
        float* dDec, float* dBeta,
        int T_ver, int T_msk, int Hv, int H, cudaStream_t stream
    ) const {
        if (!loaded_ || T_msk <= 0 || li < 0 || li >= n_layers) return;
        const auto& f = layers[static_cast<size_t>(li)].gdn_fused;
        if (!f.enabled) return;
        const int sk = solospec_kernels::choose_lora_sk(f.r_tot, f.in_f);
        solospec_kernels::solospec_gdn_ab_lora_recompute_rows_kernel<<<
            dim3(static_cast<unsigned int>(Hv), static_cast<unsigned int>((T_msk + 3) / 4)),
            256, 0, stream>>>(
            dY_in, W_a, W_b, A_log, dt_bias,
            d_h_part_main, f.B_a, f.rank, f.r_tot, f.r_off_a, sk, lora_scale,
            d_h_part_main, f.B_b, f.rank, f.r_tot, f.r_off_b, sk, lora_scale,
            dDec, dBeta, T_ver, T_msk, Hv, H);
    }

    // Fallback non-fused GDN a/b patch (used only when `!layer_uses_fused_gdn(li)`)
    void launch_gdn_ab_lora_patch(
        int li, const __nv_bfloat16* dY_in,
        const __nv_bfloat16* W_a, const __nv_bfloat16* W_b,
        const float* A_log, const float* dt_bias,
        float* dDec, float* dBeta,
        int T_ver, int T_msk, int Hv, int H, cudaStream_t stream
    ) const {
        if (!loaded_ || T_msk <= 0 || li < 0 || li >= n_layers) return;
        const auto& L = layers[static_cast<size_t>(li)];
        if (L.gdn_fused.enabled || !L.has_gdn_ab()) return;

        auto run_stage1 = [&](const SoloSpecLoRAMat& m, float* h_buf, int& out_sk) {
            const bool can_tc = ((m.in_f & 127) == 0) && ((m.rank & 15) == 0);
            if (can_tc) {
                out_sk = solospec_kernels::choose_lora_sk(m.rank, m.in_f);
                const int m_tiles = (T_msk + 15) / 16;
                solospec_kernels::solospec_lora_stage1_tc_kernel<false><<<
                    dim3(static_cast<unsigned int>((m.rank + 7) / 8), static_cast<unsigned int>(out_sk), static_cast<unsigned int>(m_tiles)),
                    128, 0, stream>>>(
                    dY_in + static_cast<size_t>(T_ver) * m.in_f, m.A, h_buf, T_msk, m.in_f, m.rank, out_sk);
            } else {
                out_sk = 1;
                solospec_kernels::solospec_lora_stage1_gemv_kernel<<<
                    dim3(static_cast<unsigned int>((m.rank + 3) / 4), static_cast<unsigned int>(T_msk)),
                    128, 0, stream>>>(
                    dY_in + static_cast<size_t>(T_ver) * m.in_f, m.A, h_buf, T_msk, m.in_f, m.rank);
            }
        };

        const float*         H_a = nullptr;
        const __nv_bfloat16* B_a = nullptr;
        int                  R_a = 0, SK_a = 1;
        const float*         H_b = nullptr;
        const __nv_bfloat16* B_b = nullptr;
        int                  R_b = 0, SK_b = 1;

        if (L.gdn_in_proj_ba.valid()) {
            const auto& m = L.gdn_in_proj_ba;
            run_stage1(m, d_h_part_aux, SK_b);
            H_b = d_h_part_aux;
            B_b = m.B;
            R_b = m.rank;
            H_a = d_h_part_aux;
            B_a = m.B + static_cast<size_t>(Hv) * m.rank;
            R_a = m.rank;
            SK_a = SK_b;
        } else {
            if (L.gdn_in_proj_a.valid()) {
                run_stage1(L.gdn_in_proj_a, d_h_part_aux, SK_a);
                H_a = d_h_part_aux;
                B_a = L.gdn_in_proj_a.B;
                R_a = L.gdn_in_proj_a.rank;
            }
            if (L.gdn_in_proj_b.valid()) {
                run_stage1(L.gdn_in_proj_b, d_h_part_aux2, SK_b);
                H_b = d_h_part_aux2;
                B_b = L.gdn_in_proj_b.B;
                R_b = L.gdn_in_proj_b.rank;
            }
        }

        solospec_kernels::solospec_gdn_ab_lora_recompute_rows_kernel<<<
            dim3(static_cast<unsigned int>(Hv), static_cast<unsigned int>((T_msk + 3) / 4)),
            256, 0, stream>>>(
            dY_in, W_a, W_b, A_log, dt_bias,
            H_a, B_a, R_a, R_a, 0, SK_a, lora_scale,
            H_b, B_b, R_b, R_b, 0, SK_b, lora_scale,
            dDec, dBeta, T_ver, T_msk, Hv, H);
    }

    // GDN `out_proj` LoRA with INLINE WHT-64 in Stage 1 (0 extra launch!) + 128-CTA WARPS=2 Stage 2!
    void launch_gdn_out_proj_lora(
        int li, const __nv_bfloat16* dAttnRot, __nv_bfloat16* dY,
        int T_ver, int T_msk, int /*C_v*/, bool input_is_h64_fp16, cudaStream_t stream
    ) const {
        if (!loaded_ || T_msk <= 0 || li < 0 || li >= n_layers) return;
        const auto& m = layers[static_cast<size_t>(li)].gdn_out_proj;
        if (!m.valid()) return;
        solospec_kernels::solospec_lora_add_rows_bf16(
            dAttnRot, T_ver, m.A, m.B, dY, T_ver, T_msk, m.in_f, m.out_f, m.rank,
            0, m.out_f, lora_scale, d_h_part_main, stream, input_is_h64_fp16, d_unrot_scratch);
    }

    // Fused QSA `q_proj + k_proj + v_proj` LoRA:
    //   - ONE 192-CTA Stage-1 launch reading `dY_in` ONCE!
    //   - ONE 288-CTA Stage-2 launch updating `dTmp_qgate` (q) AND `dTmp2_kv` (k, v) simultaneously!
    void launch_qsa_qkv_lora(
        int li, const __nv_bfloat16* dY_in, __nv_bfloat16* dTmp_qgate, __nv_bfloat16* dTmp2_kv,
        int T_ver, int T_msk, int C_q, int C_kv, cudaStream_t stream
    ) const {
        if (!loaded_ || T_msk <= 0 || li < 0 || li >= n_layers) return;
        const auto& L = layers[static_cast<size_t>(li)];

        if (L.qsa_fused.enabled) {
            const auto& f = L.qsa_fused;
            const int r_tot   = 3 * f.rank;
            const int sk      = solospec_kernels::choose_lora_sk(r_tot, f.in_f);
            const int m_tiles = (T_msk + 15) / 16;
            const dim3 g1(static_cast<unsigned int>((r_tot + 7) / 8), static_cast<unsigned int>(sk), static_cast<unsigned int>(m_tiles));
            solospec_kernels::solospec_lora_stage1_tc_kernel<false><<<g1, 128, 0, stream>>>(
                dY_in + static_cast<size_t>(T_ver) * f.in_f, f.A_cat, d_h_part_main, T_msk, f.in_f, r_tot, sk);

            __nv_bfloat16* y_q = dTmp_qgate + static_cast<size_t>(T_ver) * (2 * C_q);
            __nv_bfloat16* y_k = dTmp2_kv   + static_cast<size_t>(T_ver) * (2 * C_kv);
            __nv_bfloat16* y_v = y_k + C_kv;
            const int n_all    = f.n_q + f.n_k + f.n_v;
            const dim3 g2(static_cast<unsigned int>((n_all + 31) / 32), static_cast<unsigned int>(m_tiles));
            solospec_kernels::solospec_lora_stage2_multi_tc_kernel<4><<<g2, 128, 0, stream>>>(
                d_h_part_main, f.B_cat,
                y_q, 2 * C_q,  f.n_q, 0,
                y_k, 2 * C_kv, f.n_k, f.rank,
                y_v, 2 * C_kv, f.n_v, 2 * f.rank,
                T_msk, f.rank, r_tot, sk, lora_scale);
            return;
        }

        if (L.qsa_q_proj.valid()) {
            const auto& m = L.qsa_q_proj;
            solospec_kernels::solospec_lora_add_rows_bf16(
                dY_in, T_ver, m.A, m.B, dTmp_qgate, T_ver, T_msk, m.in_f, m.out_f, m.rank,
                0, 2 * C_q, lora_scale, d_h_part_main, stream);
        }
        if (L.qsa_k_proj.valid()) {
            const auto& m = L.qsa_k_proj;
            solospec_kernels::solospec_lora_add_rows_bf16(
                dY_in, T_ver, m.A, m.B, dTmp2_kv, T_ver, T_msk, m.in_f, m.out_f, m.rank,
                0, 2 * C_kv, lora_scale, d_h_part_main, stream);
        }
        if (L.qsa_v_proj.valid()) {
            const auto& m = L.qsa_v_proj;
            solospec_kernels::solospec_lora_add_rows_bf16(
                dY_in, T_ver, m.A, m.B, dTmp2_kv, T_ver, T_msk, m.in_f, m.out_f, m.rank,
                C_kv, 2 * C_kv, lora_scale, d_h_part_main, stream);
        }
    }

    // QSA `o_proj` LoRA with INLINE WHT-64 in Stage 1 (0 extra launch!) + 128-CTA WARPS=2 Stage 2!
    void launch_qsa_o_proj_lora(
        int li, const __nv_bfloat16* dAttnRot, __nv_bfloat16* dY,
        int T_ver, int T_msk, int /*C_q*/, bool input_is_h64_fp16, cudaStream_t stream
    ) const {
        if (!loaded_ || T_msk <= 0 || li < 0 || li >= n_layers) return;
        const auto& m = layers[static_cast<size_t>(li)].qsa_o_proj;
        if (!m.valid()) return;
        solospec_kernels::solospec_lora_add_rows_bf16(
            dAttnRot, T_ver, m.A, m.B, dY, T_ver, T_msk, m.in_f, m.out_f, m.rank,
            0, m.out_f, lora_scale, d_h_part_main, stream, input_is_h64_fp16, d_unrot_scratch);
    }

    // ------------------------------------------------------------------------
    // Wave 8C2: Overlapped + Load-Time INT8 IMMA LoRA Launch Helpers (100% CUDA-Graph Safe!)
    //   - Uses dedicated `st_lora` stream + `ev_lora_fork`/`ev_lora_s1_done`/`ev_lora_ab_done` events!
    //   - Hides 110/190 LoRA launches off `st_main` (40 Stage-1 + 30 GDN a/b recompute + 40 reduce/quant)!
    //   - Works cleanly for BOTH `r=64` (H100) AND `r=128` (B300), split HF AND fused GDN!
    // ------------------------------------------------------------------------
    bool can_fast_gdn_in(int li) const {
        if (!loaded_ || st_lora == nullptr || li < 0 || li >= n_layers) return false;
        const auto& f = layers[static_cast<size_t>(li)].gdn_fused;
        return f.enabled && f.A_cat_i8 != nullptr && f.A_cat_sc != nullptr
            && f.B_qkvz_i8 != nullptr && f.B_qkvz_sc != nullptr
            && ((f.in_f & 255) == 0) && ((f.rank & 31) == 0);
    }
    bool can_fast_gdn_out(int li) const {
        if (!loaded_ || st_lora == nullptr || li < 0 || li >= n_layers) return false;
        const auto& m = layers[static_cast<size_t>(li)].gdn_out_proj;
        return m.valid() && m.A_i8 != nullptr && m.A_sc != nullptr
            && m.B_i8 != nullptr && m.B_sc != nullptr
            && ((m.in_f & 255) == 0) && ((m.rank & 31) == 0) && ((m.out_f & 7) == 0);
    }
    bool can_fast_qsa_qkv(int li) const {
        if (!loaded_ || st_lora == nullptr || li < 0 || li >= n_layers) return false;
        const auto& f = layers[static_cast<size_t>(li)].qsa_fused;
        return f.enabled && f.A_cat_i8 != nullptr && f.A_cat_sc != nullptr
            && f.B_cat_i8 != nullptr && f.B_cat_sc != nullptr
            && ((f.in_f & 255) == 0) && ((f.rank & 31) == 0);
    }
    bool can_fast_qsa_o(int li) const {
        if (!loaded_ || st_lora == nullptr || li < 0 || li >= n_layers) return false;
        const auto& m = layers[static_cast<size_t>(li)].qsa_o_proj;
        return m.valid() && m.A_i8 != nullptr && m.A_sc != nullptr
            && m.B_i8 != nullptr && m.B_sc != nullptr
            && ((m.in_f & 255) == 0) && ((m.rank & 31) == 0) && ((m.out_f & 7) == 0);
    }

    // Site 1a: Fork `st_lora` BEFORE `lw.gdn_qkvz` -> runs INT8 Stage-1 + reduce/quant -> signals `ev_lora_s1_done`
    // -> immediately runs `gdn_ab_lora_recompute` (SK=1, overlapped with Stage-2 & `gdn_conv1d`) -> signals `ev_lora_ab_done`!
    void launch_gdn_in_stage1_and_ab_overlap(
        int li, const __nv_bfloat16* dY_in,
        const __nv_bfloat16* W_a, const __nv_bfloat16* W_b,
        const float* A_log, const float* dt_bias,
        float* dDec, float* dBeta,
        int T_ver, int T_msk, int Hv, int H, cudaStream_t st_main
    ) const {
        const auto& f = layers[static_cast<size_t>(li)].gdn_fused;
        const int sk      = solospec_kernels::choose_lora_sk_i8(f.r_tot, f.in_f);
        const int m_tiles = (T_msk + 15) / 16;
        const int n_segs  = f.r_tot / f.rank;

        cudaEventRecord(ev_lora_fork, st_main);
        cudaStreamWaitEvent(st_lora, ev_lora_fork, 0);

        const dim3 g1(static_cast<unsigned int>((f.r_tot + 7) / 8), static_cast<unsigned int>(sk), static_cast<unsigned int>(m_tiles));
        solospec_kernels::solospec_lora_stage1_i8_tc_kernel<false><<<g1, 128, 0, st_lora>>>(
            dY_in + static_cast<size_t>(T_ver) * f.in_f, f.A_cat_i8, f.A_cat_sc,
            d_h_part_main, T_msk, f.in_f, f.r_tot, sk);
        solospec_kernels::solospec_lora_reduce_quant_h_kernel<<<dim3(static_cast<unsigned int>(n_segs), static_cast<unsigned int>(T_msk)), 128, 0, st_lora>>>(
            d_h_part_main, d_h_f32_main, d_h_i8_main, d_h_sc_main, T_msk, f.rank, f.r_tot, sk, lora_scale);
        cudaEventRecord(ev_lora_s1_done, st_lora);

        solospec_kernels::solospec_gdn_ab_lora_recompute_rows_kernel<<<
            dim3(static_cast<unsigned int>(Hv), static_cast<unsigned int>((T_msk + 3) / 4)),
            256, 0, st_lora>>>(
            dY_in, W_a, W_b, A_log, dt_bias,
            d_h_f32_main, f.B_a, f.rank, f.r_tot, f.r_off_a, 1, 1.0f,
            d_h_f32_main, f.B_b, f.rank, f.r_tot, f.r_off_b, 1, 1.0f,
            dDec, dBeta, T_ver, T_msk, Hv, H);
        cudaEventRecord(ev_lora_ab_done, st_lora);
    }

    // Site 1b: Join `ev_lora_s1_done` on `st_main` after `lw.gdn_qkvz` -> 384-CTA INT8 Stage-2!
    void launch_gdn_qkvz_stage2_fast(
        int li, __nv_bfloat16* dTmp,
        int T_ver, int T_msk, int C_qkv, int C_v, cudaStream_t st_main
    ) const {
        const auto& f = layers[static_cast<size_t>(li)].gdn_fused;
        const int ld_y    = C_qkv + C_v;
        const int m_tiles = (T_msk + 15) / 16;
        __nv_bfloat16* y_qkv = dTmp + static_cast<size_t>(T_ver) * ld_y;
        __nv_bfloat16* y_z   = (f.n_z > 0) ? (y_qkv + f.n_qkv) : nullptr;
        const int n_all      = f.n_qkv + f.n_z;
        const dim3 g2(static_cast<unsigned int>((n_all + 31) / 32), static_cast<unsigned int>(m_tiles));

        cudaStreamWaitEvent(st_main, ev_lora_s1_done, 0);
        solospec_kernels::solospec_lora_stage2_multi_i8_tc_kernel<4><<<g2, 128, 0, st_main>>>(
            d_h_i8_main, d_h_sc_main, f.B_qkvz_i8, f.B_qkvz_sc,
            y_qkv, ld_y, f.n_qkv, f.r_off_qkv, f.r_off_qkv / f.rank,
            y_z,   ld_y, f.n_z,   f.r_off_z,   f.r_off_z   / f.rank,
            nullptr, 0, 0, 0, 0,
            T_msk, f.rank, f.r_tot);
    }

    void wait_gdn_ab_overlap(cudaStream_t st_main) const {
        cudaStreamWaitEvent(st_main, ev_lora_ab_done, 0);
    }

    // Site 2 & 4: Fork `st_lora` BEFORE `gdn_out_proj` / `qsa_o_proj` -> INT8 Stage-1 (with inline WHT-64!) + reduce/quant!
    void launch_single_proj_stage1_overlap(
        const SoloSpecLoRAMat& m, const __nv_bfloat16* dAttnRot,
        int T_ver, int T_msk, bool input_is_h64_fp16, cudaStream_t st_main
    ) const {
        const int sk      = solospec_kernels::choose_lora_sk_i8(m.rank, m.in_f);
        const int m_tiles = (T_msk + 15) / 16;

        cudaEventRecord(ev_lora_fork, st_main);
        cudaStreamWaitEvent(st_lora, ev_lora_fork, 0);

        const dim3 g1(static_cast<unsigned int>((m.rank + 7) / 8), static_cast<unsigned int>(sk), static_cast<unsigned int>(m_tiles));
        if (input_is_h64_fp16) {
            solospec_kernels::solospec_lora_stage1_i8_tc_kernel<true><<<g1, 128, 0, st_lora>>>(
                dAttnRot + static_cast<size_t>(T_ver) * m.in_f, m.A_i8, m.A_sc,
                d_h_part_main, T_msk, m.in_f, m.rank, sk);
        } else {
            solospec_kernels::solospec_lora_stage1_i8_tc_kernel<false><<<g1, 128, 0, st_lora>>>(
                dAttnRot + static_cast<size_t>(T_ver) * m.in_f, m.A_i8, m.A_sc,
                d_h_part_main, T_msk, m.in_f, m.rank, sk);
        }
        solospec_kernels::solospec_lora_reduce_quant_h_kernel<<<dim3(1u, static_cast<unsigned int>(T_msk)), 128, 0, st_lora>>>(
            d_h_part_main, d_h_f32_main, d_h_i8_main, d_h_sc_main, T_msk, m.rank, m.rank, sk, lora_scale);
        cudaEventRecord(ev_lora_s1_done, st_lora);
    }

    // Site 2 & 4 Stage-2: 256-CTA (`WARPS=1`, `BN=8` -> saturates all 170 SMs!) INT8 Stage-2!
    void launch_single_proj_stage2_fast(
        const SoloSpecLoRAMat& m, __nv_bfloat16* dY,
        int T_ver, int T_msk, cudaStream_t st_main
    ) const {
        const int m_tiles = (T_msk + 15) / 16;
        __nv_bfloat16* yp = dY + static_cast<size_t>(T_ver) * m.out_f;
        cudaStreamWaitEvent(st_main, ev_lora_s1_done, 0);
        if (m.out_f <= 2048) {
            const dim3 g2(static_cast<unsigned int>((m.out_f + 7) / 8), static_cast<unsigned int>(m_tiles));
            solospec_kernels::solospec_lora_stage2_multi_i8_tc_kernel<1><<<g2, 32, 0, st_main>>>(
                d_h_i8_main, d_h_sc_main, m.B_i8, m.B_sc,
                yp, m.out_f, m.out_f, 0, 0,
                nullptr, 0, 0, 0, 0,
                nullptr, 0, 0, 0, 0,
                T_msk, m.rank, m.rank);
        } else {
            const dim3 g2(static_cast<unsigned int>((m.out_f + 31) / 32), static_cast<unsigned int>(m_tiles));
            solospec_kernels::solospec_lora_stage2_multi_i8_tc_kernel<4><<<g2, 128, 0, st_main>>>(
                d_h_i8_main, d_h_sc_main, m.B_i8, m.B_sc,
                yp, m.out_f, m.out_f, 0, 0,
                nullptr, 0, 0, 0, 0,
                nullptr, 0, 0, 0, 0,
                T_msk, m.rank, m.rank);
        }
    }

    void launch_gdn_out_proj_stage1_overlap(
        int li, const __nv_bfloat16* dAttnRot, int T_ver, int T_msk, bool input_is_h64_fp16, cudaStream_t st_main
    ) const {
        launch_single_proj_stage1_overlap(layers[static_cast<size_t>(li)].gdn_out_proj, dAttnRot, T_ver, T_msk, input_is_h64_fp16, st_main);
    }
    void launch_gdn_out_proj_stage2_fast(
        int li, __nv_bfloat16* dY, int T_ver, int T_msk, cudaStream_t st_main
    ) const {
        launch_single_proj_stage2_fast(layers[static_cast<size_t>(li)].gdn_out_proj, dY, T_ver, T_msk, st_main);
    }

    // Site 3: Fork `st_lora` BEFORE `qsa_q_gate + qsa_kv` -> INT8 Stage-1 + reduce/quant -> join after `qsa_kv`!
    void launch_qsa_qkv_stage1_overlap(
        int li, const __nv_bfloat16* dY_in, int T_ver, int T_msk, cudaStream_t st_main
    ) const {
        const auto& f = layers[static_cast<size_t>(li)].qsa_fused;
        const int r_tot   = 3 * f.rank;
        const int sk      = solospec_kernels::choose_lora_sk_i8(r_tot, f.in_f);
        const int m_tiles = (T_msk + 15) / 16;

        cudaEventRecord(ev_lora_fork, st_main);
        cudaStreamWaitEvent(st_lora, ev_lora_fork, 0);

        const dim3 g1(static_cast<unsigned int>((r_tot + 7) / 8), static_cast<unsigned int>(sk), static_cast<unsigned int>(m_tiles));
        solospec_kernels::solospec_lora_stage1_i8_tc_kernel<false><<<g1, 128, 0, st_lora>>>(
            dY_in + static_cast<size_t>(T_ver) * f.in_f, f.A_cat_i8, f.A_cat_sc,
            d_h_part_main, T_msk, f.in_f, r_tot, sk);
        solospec_kernels::solospec_lora_reduce_quant_h_kernel<<<dim3(3u, static_cast<unsigned int>(T_msk)), 128, 0, st_lora>>>(
            d_h_part_main, d_h_f32_main, d_h_i8_main, d_h_sc_main, T_msk, f.rank, r_tot, sk, lora_scale);
        cudaEventRecord(ev_lora_s1_done, st_lora);
    }

    void launch_qsa_qkv_stage2_fast(
        int li, __nv_bfloat16* dTmp_qgate, __nv_bfloat16* dTmp2_kv,
        int T_ver, int T_msk, int C_q, int C_kv, cudaStream_t st_main
    ) const {
        const auto& f = layers[static_cast<size_t>(li)].qsa_fused;
        const int r_tot   = 3 * f.rank;
        const int m_tiles = (T_msk + 15) / 16;
        __nv_bfloat16* y_q = dTmp_qgate + static_cast<size_t>(T_ver) * (2 * C_q);
        __nv_bfloat16* y_k = dTmp2_kv   + static_cast<size_t>(T_ver) * (2 * C_kv);
        __nv_bfloat16* y_v = y_k + C_kv;
        const int n_all    = f.n_q + f.n_k + f.n_v;
        const dim3 g2(static_cast<unsigned int>((n_all + 31) / 32), static_cast<unsigned int>(m_tiles));

        cudaStreamWaitEvent(st_main, ev_lora_s1_done, 0);
        solospec_kernels::solospec_lora_stage2_multi_i8_tc_kernel<4><<<g2, 128, 0, st_main>>>(
            d_h_i8_main, d_h_sc_main, f.B_cat_i8, f.B_cat_sc,
            y_q, 2 * C_q,  f.n_q, 0,          0,
            y_k, 2 * C_kv, f.n_k, f.rank,     1,
            y_v, 2 * C_kv, f.n_v, 2 * f.rank, 2,
            T_msk, f.rank, r_tot);
    }

    void launch_qsa_o_proj_stage1_overlap(
        int li, const __nv_bfloat16* dAttnRot, int T_ver, int T_msk, bool input_is_h64_fp16, cudaStream_t st_main
    ) const {
        launch_single_proj_stage1_overlap(layers[static_cast<size_t>(li)].qsa_o_proj, dAttnRot, T_ver, T_msk, input_is_h64_fp16, st_main);
    }
    void launch_qsa_o_proj_stage2_fast(
        int li, __nv_bfloat16* dY, int T_ver, int T_msk, cudaStream_t st_main
    ) const {
        launch_single_proj_stage2_fast(layers[static_cast<size_t>(li)].qsa_o_proj, dY, T_ver, T_msk, st_main);
    }

    // ------------------------------------------------------------------------
    // Wave 9C Cut #3b: Concurrent LoRA Stage-1 (Turnstile Quant!) + Stage-2 (`WRITE_ONLY` -> `d_lora_out`) on `st_lora`!
    //   - Eliminates ALL 40 `reduce_quant_h` launches AND ALL 40 serial Stage-2 launches from `st_main`!
    //   - `d_lora_out` (<= 384 KB, L2-resident!) is consumed inline by `gdn_split_conv1d`, `qsa_norm_rope`, and `hc_wb`!
    // ------------------------------------------------------------------------
    void launch_gdn_in_w9c_overlap(
        int li, const __nv_bfloat16* dY_in,
        const __nv_bfloat16* W_a, const __nv_bfloat16* W_b,
        const float* A_log, const float* dt_bias,
        float* dDec, float* dBeta,
        int T_ver, int T_msk, int C_qkv, int C_v, int Hv, int H, cudaStream_t st_main
    ) const {
        const auto& f = layers[static_cast<size_t>(li)].gdn_fused;
        const int sk      = solospec_kernels::choose_lora_sk_i8(f.r_tot, f.in_f);
        const int m_tiles = (T_msk + 15) / 16;
        const int n_segs  = f.r_tot / f.rank;
        const int ld_y    = C_qkv + C_v;
        const bool fuse_t = (m_tiles == 1) && (f.rank <= 128) && (n_segs <= 4) && (d_s1_done != nullptr);

        cudaEventRecord(ev_lora_fork, st_main);
        cudaStreamWaitEvent(st_lora, ev_lora_fork, 0);

        const dim3 g1(static_cast<unsigned int>((f.r_tot + 7) / 8), static_cast<unsigned int>(sk), static_cast<unsigned int>(m_tiles));
        if (fuse_t) {
            solospec_kernels::solospec_lora_stage1_i8_tc_kernel<false, true><<<g1, 128, 0, st_lora>>>(
                dY_in + static_cast<size_t>(T_ver) * f.in_f, f.A_cat_i8, f.A_cat_sc,
                d_h_part_main, T_msk, f.in_f, f.r_tot, sk,
                f.rank, lora_scale, d_s1_done, d_h_f32_main, d_h_i8_main, d_h_sc_main);
        } else {
            solospec_kernels::solospec_lora_stage1_i8_tc_kernel<false, false><<<g1, 128, 0, st_lora>>>(
                dY_in + static_cast<size_t>(T_ver) * f.in_f, f.A_cat_i8, f.A_cat_sc,
                d_h_part_main, T_msk, f.in_f, f.r_tot, sk);
            solospec_kernels::solospec_lora_reduce_quant_h_kernel<<<dim3(static_cast<unsigned int>(n_segs), static_cast<unsigned int>(T_msk)), 128, 0, st_lora>>>(
                d_h_part_main, d_h_f32_main, d_h_i8_main, d_h_sc_main, T_msk, f.rank, f.r_tot, sk, lora_scale);
        }

        __nv_bfloat16* y_qkv = d_lora_out;
        __nv_bfloat16* y_z   = (f.n_z > 0) ? (d_lora_out + f.n_qkv) : nullptr;
        const int n_all      = f.n_qkv + f.n_z;
        const dim3 g2(static_cast<unsigned int>((n_all + 31) / 32), static_cast<unsigned int>(m_tiles));
        solospec_kernels::solospec_lora_stage2_multi_i8_tc_kernel<4, true><<<g2, 128, 0, st_lora>>>(
            d_h_i8_main, d_h_sc_main, f.B_qkvz_i8, f.B_qkvz_sc,
            y_qkv, ld_y, f.n_qkv, f.r_off_qkv, f.r_off_qkv / f.rank,
            y_z,   ld_y, f.n_z,   f.r_off_z,   f.r_off_z   / f.rank,
            nullptr, 0, 0, 0, 0,
            T_msk, f.rank, f.r_tot);
        cudaEventRecord(ev_lora_s2_done, st_lora);

        solospec_kernels::solospec_gdn_ab_lora_recompute_rows_kernel<<<
            dim3(static_cast<unsigned int>(Hv), static_cast<unsigned int>((T_msk + 3) / 4)),
            256, 0, st_lora>>>(
            dY_in, W_a, W_b, A_log, dt_bias,
            d_h_f32_main, f.B_a, f.rank, f.r_tot, f.r_off_a, 1, 1.0f,
            d_h_f32_main, f.B_b, f.rank, f.r_tot, f.r_off_b, 1, 1.0f,
            dDec, dBeta, T_ver, T_msk, Hv, H);
        cudaEventRecord(ev_lora_ab_done, st_lora);
    }

    void launch_qsa_qkv_w9c_overlap(
        int li, const __nv_bfloat16* dY_in,
        int T_ver, int T_msk, int C_q, int C_kv, cudaStream_t st_main
    ) const {
        const auto& f = layers[static_cast<size_t>(li)].qsa_fused;
        const int r_tot   = 3 * f.rank;
        const int sk      = solospec_kernels::choose_lora_sk_i8(r_tot, f.in_f);
        const int m_tiles = (T_msk + 15) / 16;
        const bool fuse_t = (m_tiles == 1) && (f.rank <= 128) && (d_s1_done != nullptr);

        cudaEventRecord(ev_lora_fork, st_main);
        cudaStreamWaitEvent(st_lora, ev_lora_fork, 0);

        const dim3 g1(static_cast<unsigned int>((r_tot + 7) / 8), static_cast<unsigned int>(sk), static_cast<unsigned int>(m_tiles));
        if (fuse_t) {
            solospec_kernels::solospec_lora_stage1_i8_tc_kernel<false, true><<<g1, 128, 0, st_lora>>>(
                dY_in + static_cast<size_t>(T_ver) * f.in_f, f.A_cat_i8, f.A_cat_sc,
                d_h_part_main, T_msk, f.in_f, r_tot, sk,
                f.rank, lora_scale, d_s1_done, d_h_f32_main, d_h_i8_main, d_h_sc_main);
        } else {
            solospec_kernels::solospec_lora_stage1_i8_tc_kernel<false, false><<<g1, 128, 0, st_lora>>>(
                dY_in + static_cast<size_t>(T_ver) * f.in_f, f.A_cat_i8, f.A_cat_sc,
                d_h_part_main, T_msk, f.in_f, r_tot, sk);
            solospec_kernels::solospec_lora_reduce_quant_h_kernel<<<dim3(3u, static_cast<unsigned int>(T_msk)), 128, 0, st_lora>>>(
                d_h_part_main, d_h_f32_main, d_h_i8_main, d_h_sc_main, T_msk, f.rank, r_tot, sk, lora_scale);
        }

        __nv_bfloat16* y_q = d_lora_out;
        __nv_bfloat16* y_k = d_lora_out + static_cast<size_t>(T_msk) * (2 * C_q);
        __nv_bfloat16* y_v = y_k + C_kv;
        const int n_all    = f.n_q + f.n_k + f.n_v;
        const dim3 g2(static_cast<unsigned int>((n_all + 31) / 32), static_cast<unsigned int>(m_tiles));
        solospec_kernels::solospec_lora_stage2_multi_i8_tc_kernel<4, true><<<g2, 128, 0, st_lora>>>(
            d_h_i8_main, d_h_sc_main, f.B_cat_i8, f.B_cat_sc,
            y_q, 2 * C_q,  f.n_q, 0,          0,
            y_k, 2 * C_kv, f.n_k, f.rank,     1,
            y_v, 2 * C_kv, f.n_v, 2 * f.rank, 2,
            T_msk, f.rank, r_tot);
        cudaEventRecord(ev_lora_s2_done, st_lora);
    }

    void launch_single_proj_w9c_overlap(
        const SoloSpecLoRAMat& m, const __nv_bfloat16* dAttnRot,
        int T_ver, int T_msk, bool input_is_h64_fp16, cudaStream_t st_main
    ) const {
        const int sk      = solospec_kernels::choose_lora_sk_i8(m.rank, m.in_f);
        const int m_tiles = (T_msk + 15) / 16;
        const bool fuse_t = (m_tiles == 1) && (m.rank <= 128) && (d_s1_done != nullptr);

        cudaEventRecord(ev_lora_fork, st_main);
        cudaStreamWaitEvent(st_lora, ev_lora_fork, 0);

        const dim3 g1(static_cast<unsigned int>((m.rank + 7) / 8), static_cast<unsigned int>(sk), static_cast<unsigned int>(m_tiles));
        if (fuse_t) {
            if (input_is_h64_fp16) {
                solospec_kernels::solospec_lora_stage1_i8_tc_kernel<true, true><<<g1, 128, 0, st_lora>>>(
                    dAttnRot + static_cast<size_t>(T_ver) * m.in_f, m.A_i8, m.A_sc,
                    d_h_part_main, T_msk, m.in_f, m.rank, sk,
                    m.rank, lora_scale, d_s1_done, d_h_f32_main, d_h_i8_main, d_h_sc_main);
            } else {
                solospec_kernels::solospec_lora_stage1_i8_tc_kernel<false, true><<<g1, 128, 0, st_lora>>>(
                    dAttnRot + static_cast<size_t>(T_ver) * m.in_f, m.A_i8, m.A_sc,
                    d_h_part_main, T_msk, m.in_f, m.rank, sk,
                    m.rank, lora_scale, d_s1_done, d_h_f32_main, d_h_i8_main, d_h_sc_main);
            }
        } else {
            if (input_is_h64_fp16) {
                solospec_kernels::solospec_lora_stage1_i8_tc_kernel<true, false><<<g1, 128, 0, st_lora>>>(
                    dAttnRot + static_cast<size_t>(T_ver) * m.in_f, m.A_i8, m.A_sc,
                    d_h_part_main, T_msk, m.in_f, m.rank, sk);
            } else {
                solospec_kernels::solospec_lora_stage1_i8_tc_kernel<false, false><<<g1, 128, 0, st_lora>>>(
                    dAttnRot + static_cast<size_t>(T_ver) * m.in_f, m.A_i8, m.A_sc,
                    d_h_part_main, T_msk, m.in_f, m.rank, sk);
            }
            solospec_kernels::solospec_lora_reduce_quant_h_kernel<<<dim3(1u, static_cast<unsigned int>(T_msk)), 128, 0, st_lora>>>(
                d_h_part_main, d_h_f32_main, d_h_i8_main, d_h_sc_main, T_msk, m.rank, m.rank, sk, lora_scale);
        }

        const dim3 g2(static_cast<unsigned int>((m.out_f + 31) / 32), static_cast<unsigned int>(m_tiles));
        solospec_kernels::solospec_lora_stage2_multi_i8_tc_kernel<4, true><<<g2, 128, 0, st_lora>>>(
            d_h_i8_main, d_h_sc_main, m.B_i8, m.B_sc,
            d_lora_out, m.out_f, m.out_f, 0, 0,
            nullptr, 0, 0, 0, 0,
            nullptr, 0, 0, 0, 0,
            T_msk, m.rank, m.rank);
        cudaEventRecord(ev_lora_s2_done, st_lora);
    }

    void launch_gdn_out_w9c_overlap(
        int li, const __nv_bfloat16* dAttnRot, int T_ver, int T_msk, bool input_is_h64_fp16, cudaStream_t st_main
    ) const {
        launch_single_proj_w9c_overlap(layers[static_cast<size_t>(li)].gdn_out_proj, dAttnRot, T_ver, T_msk, input_is_h64_fp16, st_main);
    }
    void launch_qsa_o_w9c_overlap(
        int li, const __nv_bfloat16* dAttnRot, int T_ver, int T_msk, bool input_is_h64_fp16, cudaStream_t st_main
    ) const {
        launch_single_proj_w9c_overlap(layers[static_cast<size_t>(li)].qsa_o_proj, dAttnRot, T_ver, T_msk, input_is_h64_fp16, st_main);
    }
    void wait_lora_s2_done(cudaStream_t st_main) const {
        cudaStreamWaitEvent(st_main, ev_lora_s2_done, 0);
    }
    void launch_add_lora_out_fallback(__nv_bfloat16* dY, int draft_start, int B_d, int H, cudaStream_t st_main) const {
        if (B_d <= 0 || d_lora_out == nullptr) return;
        solospec_kernels::solospec_add_lora_out_rows_bf16_kernel<<<B_d, 256, 0, st_main>>>(
            dY, d_lora_out, draft_start, B_d, H);
    }

    // Wave 9C Cut #5a: Launch Stage-2 merge over `n_blocks` online partials produced by LM-Head!
    void launch_draft_topk_stage2_nblk_async(int B_d, int n_blocks, int K, cudaStream_t stream) const {
        const int bd = std::max(0, std::min(B_d, kSoloSpecMaxBlock));
        const int ke = std::max(1, std::min(K, kSoloSpecMaxTopK));
        if (bd <= 0 || n_blocks <= 0 || d_topk_ids == nullptr) return;
        solospec_kernels::solospec_draft_topk_stage2_nblk_kernel<<<bd, 256, 0, stream>>>(
            d_topk_blk_max, d_topk_blk_sum, d_topk_blk_val, d_topk_blk_idx,
            d_topk_ids, d_topk_lp, d_topk_none_lp, bd, n_blocks, ke);
    }

    // Wave 9C Cut #5b-2: In-Graph 1-Warp GPU Greedy Tree-Verify + 4-Launch BF16 LiteTree + Tree-16 Builder!
    void launch_in_graph_greedy_verify_and_tree16(
        const int32_t*       d_ver_preds,
        const int32_t*       d_tok_in,
        const int32_t*       d_parent,
        const __nv_bfloat16* d_draft_hidden,
        const __nv_bfloat16* d_embed_tokens,
        int T_ver, int B_d, int V, int K,
        bool use_litetree, int tree_size,
        cudaStream_t stream
    ) const {
        if (!loaded_ || d_post_params == nullptr || d_tree_out == nullptr) return;
        const bool lt_on = use_litetree && litetree_gpu.loaded;
        const int  ke    = std::max(1, std::min(K, kSoloSpecMaxTopK));

        solospec_kernels::solospec_gpu_greedy_tree_verify_kernel<<<1, 32, 0, stream>>>(
            d_ver_preds, d_tok_in, d_parent, T_ver, B_d, d_post_params, d_greedy_out);

        if (lt_on) {
            litetree_gpu.score_gpu(
                d_topk_ids, d_topk_lp, d_topk_none_lp,
                d_draft_hidden, d_embed_tokens,
                B_d, 0, V, nullptr, stream, 0, B_d, d_post_params);
        }

        const int D_eff = lt_on ? litetree_gpu.cfg.depth : std::max(B_d, 1);
        const float*   scores_ptr = lt_on ? litetree_gpu.d_scores : nullptr;
        const float*   marg_ptr   = lt_on ? nullptr : d_topk_lp;
        const int32_t* cands_ptr  = lt_on ? litetree_gpu.d_eff_ids : d_topk_ids;
        solospec_kernels::solospec_gpu_build_tree16_kernel<<<1, 256, 0, stream>>>(
            scores_ptr, marg_ptr, cands_ptr, nullptr, 0,
            D_eff, ke, B_d, /*after_bonus_mode=*/0, lt_on ? 1 : 0,
            tree_size, mask_token_id, d_tree_out, d_post_params);

        if (!tree_out_is_mapped && h_tree_out != nullptr) {
            cudaMemcpyAsync(h_tree_out, d_tree_out, sizeof(SoloSpecGpuTreeOut), cudaMemcpyDeviceToHost, stream);
        }
        if (!greedy_out_is_mapped && h_greedy_out != nullptr && d_greedy_out != nullptr) {
            cudaMemcpyAsync(h_greedy_out, d_greedy_out, sizeof(SoloSpecGpuGreedyVerifyOut), cudaMemcpyDeviceToHost, stream);
        }
        if (h_topk_ids_pinned != nullptr && h_topk_lp_pinned != nullptr && B_d > 0) {
            const size_t nk = static_cast<size_t>(B_d) * static_cast<size_t>(ke);
            cudaMemcpyAsync(h_topk_ids_pinned, d_topk_ids, nk * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h_topk_lp_pinned,  d_topk_lp,  nk * sizeof(float),   cudaMemcpyDeviceToHost, stream);
        }
    }

    // Wave 10A: In-Graph 2P Pass-A Tail (`d_post_params` H2D + 4-Launch BF16 LiteTree + Tree-16/32 Builder)!
    //   - Reads dynamic `anchor` (`root_tok`) & `B_d` (`live_rows`, `src_rows`) from `h_post_params -> d_post_params`
    //     so the ENTIRE Pass-A + Online Top-20 + LiteTree + Tree-16/32 runs inside ONE single CUDA Graph!
    //   - `after_bonus_mode = 1`: reads `bonus_a = d_bonus_tok[0]` directly on GPU (0 intermediate syncs!).
    void launch_in_graph_pass_a_tree_tail(
        const int32_t*       d_bonus_tok,
        const __nv_bfloat16* d_draft_hidden,
        const __nv_bfloat16* d_embed_tokens,
        int B_d, int V, int K,
        bool use_litetree, int tree_size,
        cudaStream_t stream
    ) const {
        if (!loaded_ || d_post_params == nullptr || h_post_params == nullptr || d_tree_out == nullptr) return;
        const bool lt_on = use_litetree && litetree_gpu.loaded;
        const int  ke    = std::max(1, std::min(K, kSoloSpecMaxTopK));

        cudaMemcpyAsync(d_post_params, h_post_params, sizeof(SoloSpecPostCommitParams), cudaMemcpyHostToDevice, stream);

        if (lt_on) {
            litetree_gpu.score_gpu(
                d_topk_ids, d_topk_lp, d_topk_none_lp,
                d_draft_hidden, d_embed_tokens,
                B_d, 0, V, nullptr, stream, 0, B_d, d_post_params);
        }

        const int D_eff = lt_on ? litetree_gpu.cfg.depth : std::max(B_d, 1);
        const float*   scores_ptr = lt_on ? litetree_gpu.d_scores : nullptr;
        const float*   marg_ptr   = lt_on ? nullptr : d_topk_lp;
        const int32_t* cands_ptr  = lt_on ? litetree_gpu.d_eff_ids : d_topk_ids;
        solospec_kernels::solospec_gpu_build_tree16_kernel<<<1, 256, 0, stream>>>(
            scores_ptr, marg_ptr, cands_ptr, d_bonus_tok, 0,
            D_eff, ke, B_d, /*after_bonus_mode=*/1, lt_on ? 1 : 0,
            tree_size, mask_token_id, d_tree_out, d_post_params);

        if (!tree_out_is_mapped && h_tree_out != nullptr) {
            cudaMemcpyAsync(h_tree_out, d_tree_out, sizeof(SoloSpecGpuTreeOut), cudaMemcpyDeviceToHost, stream);
        }
    }

    void mark_precomputed_tree16(bool use_lt, int B_d, int K) const {
        precomputed_tree16_valid  = true;
        precomputed_tree16_use_lt = use_lt;
        precomputed_tree16_bd     = B_d;
        precomputed_tree16_k      = K;
    }
    void clear_precomputed_tree16() const {
        precomputed_tree16_valid = false;
    }
    SoloSpecGpuTreeOut read_precomputed_tree16() const {
        SoloSpecGpuTreeOut res{};
        if (h_tree_out != nullptr) {
            if (tree_out_is_mapped) std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(&res, h_tree_out, sizeof(SoloSpecGpuTreeOut));
        }
        return res;
    }
    SoloSpecGpuGreedyVerifyOut read_precomputed_greedy_verify() const {
        SoloSpecGpuGreedyVerifyOut res{};
        if (h_greedy_out != nullptr) {
            if (greedy_out_is_mapped) std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(&res, h_greedy_out, sizeof(SoloSpecGpuGreedyVerifyOut));
        }
        return res;
    }

    void mark_precomputed_topk(const float* tag_ptr, int B_d, int K, int mask_id) const {
        precomputed_topk_valid   = true;
        precomputed_topk_tag_ptr = tag_ptr;
        precomputed_topk_bd      = std::max(0, std::min(B_d, kSoloSpecMaxBlock));
        precomputed_topk_k       = std::max(1, std::min(K, kSoloSpecMaxTopK));
        precomputed_topk_mask_id = mask_id;
    }

    void clear_precomputed_topk() const {
        precomputed_topk_valid   = false;
        precomputed_topk_tag_ptr = nullptr;
    }

    // Wave 8C2: Draft-Only FP16 Logits Top-K Extractor (2x less HBM read, L2-resident inside DualLane CUDA Graph!)
    void extract_draft_topk_f16_gpu_async(
        const __half* d_draft_logits_f16,
        int B_d,
        int V,
        int K,
        cudaStream_t stream,
        int mask_id = -1
    ) const {
        const int bd = std::max(0, std::min(B_d, kSoloSpecMaxBlock));
        const int ke = std::max(1, std::min(K, kSoloSpecMaxTopK));
        if (bd <= 0 || d_topk_ids == nullptr) return;
        if (V <= 256 * 256 * 4 && d_topk_blk_max != nullptr) {
            solospec_kernels::solospec_draft_topk_stage1_kernel<__half><<<dim3(256, static_cast<unsigned int>(bd)), 256, 0, stream>>>(
                d_draft_logits_f16, d_topk_blk_max, d_topk_blk_sum, d_topk_blk_val, d_topk_blk_idx,
                bd, V, ke, mask_id);
            solospec_kernels::solospec_draft_topk_stage2_kernel<<<bd, 256, 0, stream>>>(
                d_topk_blk_max, d_topk_blk_sum, d_topk_blk_val, d_topk_blk_idx,
                d_topk_ids, d_topk_lp, d_topk_none_lp, bd, ke);
        } else {
            solospec_kernels::solospec_draft_topk_logsoftmax_kernel<__half><<<bd, 256, 0, stream>>>(
                d_draft_logits_f16, d_topk_ids, d_topk_lp, d_topk_none_lp, bd, V, ke, mask_id);
        }
    }

    void extract_draft_topk_gpu_async(
        const float* d_draft_logits,
        int B_d,
        int V,
        int K,
        cudaStream_t stream,
        int mask_id = -1
    ) const {
        const int bd = std::max(0, std::min(B_d, kSoloSpecMaxBlock));
        const int ke = std::max(1, std::min(K, kSoloSpecMaxTopK));
        if (bd <= 0 || d_topk_ids == nullptr) return;
        if (precomputed_topk_valid
            && d_draft_logits == precomputed_topk_tag_ptr
            && bd == precomputed_topk_bd
            && ke == precomputed_topk_k
            && mask_id == precomputed_topk_mask_id) {
            precomputed_topk_valid = false;
            return; // Already computed in FP16 inside the DualLane CUDA Graph!
        }
        precomputed_topk_valid = false;
        if (V <= 256 * 256 * 4 && d_topk_blk_max != nullptr) {
            solospec_kernels::solospec_draft_topk_stage1_kernel<float><<<dim3(256, static_cast<unsigned int>(bd)), 256, 0, stream>>>(
                d_draft_logits, d_topk_blk_max, d_topk_blk_sum, d_topk_blk_val, d_topk_blk_idx,
                bd, V, ke, mask_id);
            solospec_kernels::solospec_draft_topk_stage2_kernel<<<bd, 256, 0, stream>>>(
                d_topk_blk_max, d_topk_blk_sum, d_topk_blk_val, d_topk_blk_idx,
                d_topk_ids, d_topk_lp, d_topk_none_lp, bd, ke);
        } else {
            solospec_kernels::solospec_draft_topk_logsoftmax_kernel<float><<<bd, 256, 0, stream>>>(
                d_draft_logits, d_topk_ids, d_topk_lp, d_topk_none_lp, bd, V, ke, mask_id);
        }
    }

    void extract_draft_topk_gpu(
        const float* d_draft_logits,
        int B_d,
        int V,
        int K,
        std::vector<int32_t>& h_ids,
        std::vector<float>&   h_lp,
        std::vector<float>&   h_none_lp,
        cudaStream_t stream,
        int mask_id = -1
    ) const {
        const int bd = std::max(0, std::min(B_d, kSoloSpecMaxBlock));
        const int ke = std::max(1, std::min(K, kSoloSpecMaxTopK));
        if (bd <= 0 || d_topk_ids == nullptr) return;
        extract_draft_topk_gpu_async(d_draft_logits, bd, V, ke, stream, mask_id);
        h_ids.resize(static_cast<size_t>(bd) * ke);
        h_lp.resize(static_cast<size_t>(bd) * ke);
        h_none_lp.resize(static_cast<size_t>(bd));
        cudaMemcpyAsync(h_ids.data(),     d_topk_ids,     h_ids.size() * sizeof(int32_t),   cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_lp.data(),      d_topk_lp,      h_lp.size() * sizeof(float),      cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_none_lp.data(), d_topk_none_lp, h_none_lp.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
    }

    // Wave 6G: Asynchronous 1-CTA GPU best-first Tree-16 builder (ZERO intermediate host syncs!)
    //   - `after_bonus_mode == true`  (2P `1A+15D`): reads `bonus_a = d_bonus_tok[0]` on GPU, expands `next_d = 1..live_rows-1`.
    //   - `after_bonus_mode == false` (1P Dual-Lane): starts from `root_tok_arg`, expands `level = 0..live_rows-1`
    //     (when `use_litetree`, reads `litetree_gpu.d_scores` & shifted `litetree_gpu.d_eff_ids`; else `d_topk_lp/ids + row_offset*K`).
    void build_tree16_gpu_async(
        int live_rows,
        int K,
        bool after_bonus_mode,
        bool use_litetree,
        const int32_t* d_bonus_tok,
        int32_t root_tok_arg,
        cudaStream_t stream,
        int row_offset = 0,
        int tree_size = 16
    ) const {
        if (!loaded_ || d_tree_out == nullptr) return;
        const bool lt_on = use_litetree && litetree_gpu.loaded;
        const int ke = std::max(1, std::min(K, kSoloSpecMaxTopK));
        const int D_eff = lt_on ? litetree_gpu.cfg.depth : std::max(live_rows, 1);
        const float*   scores_ptr = lt_on ? litetree_gpu.d_scores : nullptr;
        const float*   marg_ptr   = lt_on ? nullptr : (d_topk_lp + static_cast<size_t>(row_offset) * ke);
        const int32_t* cands_ptr  = lt_on ? litetree_gpu.d_eff_ids : (d_topk_ids + static_cast<size_t>(row_offset) * ke);
        solospec_kernels::solospec_gpu_build_tree16_kernel<<<1, 256, 0, stream>>>(
            scores_ptr, marg_ptr, cands_ptr, d_bonus_tok, root_tok_arg,
            D_eff, ke, live_rows, after_bonus_mode ? 1 : 0, lt_on ? 1 : 0,
            tree_size, mask_token_id, d_tree_out);
        if (!tree_out_is_mapped && h_tree_out != nullptr) {
            cudaMemcpyAsync(h_tree_out, d_tree_out, sizeof(SoloSpecGpuTreeOut), cudaMemcpyDeviceToHost, stream);
        }
    }

    // Synchronize stream ONCE and return the 208-byte `SoloSpecGpuTreeOut` written by `build_tree16_gpu_async`!
    SoloSpecGpuTreeOut sync_and_read_tree16(cudaStream_t stream) const {
        SoloSpecGpuTreeOut res{};
        if (!loaded_ || h_tree_out == nullptr) return res;
        cudaStreamSynchronize(stream);
        if (tree_out_is_mapped) {
            std::atomic_thread_fence(std::memory_order_acquire);
        }
        std::memcpy(&res, h_tree_out, sizeof(SoloSpecGpuTreeOut));
        return res;
    }

    // Wave 8C2: Single-Graph Captured Post-Commit `LiteTree (TF32 TC) + Tree-16 Builder` (0 eager WDDM launches/rd!)
    // Reads dynamic `(row_offset, live_rows, root_tok, src_rows)` from 16-byte pinned/device `d_post_params`!
    SoloSpecGpuTreeOut run_post_commit_tree16_graphed(
        const __nv_bfloat16* d_draft_hidden,
        const __nv_bfloat16* d_embed_tokens,
        int live_rows,
        int row_offset,
        int src_rows,
        int32_t root_tok,
        int V,
        int K,
        bool use_litetree,
        int tree_size,
        cudaStream_t stream
    ) const {
        if (!loaded_ || d_tree_out == nullptr || h_post_params == nullptr || d_post_params == nullptr) {
            return SoloSpecGpuTreeOut{};
        }
        const bool lt_on = use_litetree && litetree_gpu.loaded;
        const int  ke    = std::max(1, std::min(K, kSoloSpecMaxTopK));

        // Build deterministic 64-bit cache key for this static pointer/shape configuration
        uint64_t key = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { key ^= v; key *= 1099511628211ULL; };
        mix(reinterpret_cast<uintptr_t>(d_draft_hidden));
        mix(reinterpret_cast<uintptr_t>(d_embed_tokens));
        mix(static_cast<uint64_t>(V));
        mix(static_cast<uint64_t>(ke));
        mix(static_cast<uint64_t>(tree_size));
        mix(static_cast<uint64_t>(lt_on ? 1 : 0));

        auto it = post_commit_graphs.find(key);
        if (it == post_commit_graphs.end()) {
            cudaStreamSynchronize(stream);
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess) {
                cudaMemcpyAsync(d_post_params, h_post_params, sizeof(SoloSpecPostCommitParams), cudaMemcpyHostToDevice, stream);
                if (lt_on) {
                    litetree_gpu.score_gpu(
                        d_topk_ids, d_topk_lp, d_topk_none_lp,
                        d_draft_hidden, d_embed_tokens,
                        src_rows, 0, V, nullptr, stream, 0, src_rows, d_post_params);
                }
                const int D_eff = lt_on ? litetree_gpu.cfg.depth : std::max(src_rows, 1);
                const float*   scores_ptr = lt_on ? litetree_gpu.d_scores : nullptr;
                const float*   marg_ptr   = lt_on ? nullptr : d_topk_lp;
                const int32_t* cands_ptr  = lt_on ? litetree_gpu.d_eff_ids : d_topk_ids;
                solospec_kernels::solospec_gpu_build_tree16_kernel<<<1, 256, 0, stream>>>(
                    scores_ptr, marg_ptr, cands_ptr, nullptr, 0,
                    D_eff, ke, src_rows, /*after_bonus_mode=*/0, lt_on ? 1 : 0,
                    tree_size, mask_token_id, d_tree_out, d_post_params);
                if (!tree_out_is_mapped && h_tree_out != nullptr) {
                    cudaMemcpyAsync(h_tree_out, d_tree_out, sizeof(SoloSpecGpuTreeOut), cudaMemcpyDeviceToHost, stream);
                }
                if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g != nullptr) {
                    cudaGraphExec_t ex = nullptr;
                    if (cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0) == cudaSuccess && ex != nullptr) {
                        post_commit_graphs[key] = ex;
                        it = post_commit_graphs.find(key);
                    }
                    cudaGraphDestroy(g);
                }
            }
            cudaStreamSynchronize(stream);
        }

        h_post_params->row_offset = row_offset;
        h_post_params->live_rows  = live_rows;
        h_post_params->root_tok   = root_tok;
        h_post_params->src_rows   = src_rows;
        std::atomic_thread_fence(std::memory_order_release);

        if (it != post_commit_graphs.end() && it->second != nullptr) {
            cudaGraphLaunch(it->second, stream);
            return sync_and_read_tree16(stream);
        }

        // Eager fallback if capture failed for any reason
        if (lt_on) {
            litetree_gpu.score_gpu_async(
                d_topk_ids, d_topk_lp, d_topk_none_lp,
                d_draft_hidden, d_embed_tokens,
                live_rows, root_tok, V, stream, row_offset, src_rows);
        }
        build_tree16_gpu_async(live_rows, ke, false, lt_on, nullptr, root_tok, stream, row_offset, tree_size);
        return sync_and_read_tree16(stream);
    }

    static TreeVerifyPlan tree_plan_from_gpu_out(const SoloSpecGpuTreeOut& out) {
        const int n = std::max(1, std::min(out.size, kTreeVerifyMaxNodes));
        std::vector<int32_t> toks(out.token_ids, out.token_ids + n);
        std::vector<int32_t> pars(out.parent_idx, out.parent_idx + n);
        return TreeVerifyPlan::from_topology(toks, pars);
    }

    static void build_shifted_soft_carry(
        const std::vector<int32_t>& topk_ids,
        const std::vector<float>&   topk_lp,
        int B_d,
        int K,
        int shift,
        int carry_k,
        std::vector<int32_t>& out_carry_ids,
        std::vector<float>&   out_carry_probs
    ) {
        const int ck = std::max(1, std::min(carry_k, std::min(K, kSoloSpecMaxCarry)));
        out_carry_ids.assign(static_cast<size_t>(B_d) * ck, 0);
        out_carry_probs.assign(static_cast<size_t>(B_d) * ck, 0.0f);
        for (int d = 0; d < B_d; ++d) {
            const int src = d + shift;
            if (src >= 0 && src < B_d) {
                for (int k = 0; k < ck; ++k) {
                    out_carry_ids[static_cast<size_t>(d) * ck + k]   = topk_ids[static_cast<size_t>(src) * K + k];
                    out_carry_probs[static_cast<size_t>(d) * ck + k] = std::exp(topk_lp[static_cast<size_t>(src) * K + k]);
                }
            }
        }
    }
};

} // namespace optc
