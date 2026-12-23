#pragma once
// Blackwell sm_120a Batched DFlash-2 Speculative Drafter Kernels (`kernels/dflash2_batch_drafter.cuh`)
// Shared Phase-1 frozen primitives for concurrent batched speculation (`c = 2..8`, `T_draft <= 32`)
// across Muse-30B (`K_conv=2, RoPE=true, Top-16`), Mistral5-Nano-95B (`K_conv=4, RoPE=true/false, Top-32`),
// and Flash-Next-125B (`K_conv in {2,4}, RoPE=true, Top-16/32, optional vocab_ids`).
//
// Primitives:
//   1. `launch_dflash2_batch_pack_draft_inputs`       (0 B SMEM): packs `[anchor_i, MASK...]` + abs_pos + CSR map.
//   2. `launch_dflash2_batch_embed_norm0`             (0 B SMEM): fused embed lookup + Layer-0 RMSNorm (`std w`).
//   3. `launch_dflash2_batch_ingest_ctx_kv_varlen`    (0 B SMEM): varlen multi-layer K-Norm + optional RoPE -> VMM slabs.
//   4. `launch_dflash2_batch_dyn_conv_varlen`         (0 B SMEM): `<K_CONV in {2,4}>` causal within slot block, 0 bleed.
//   5. `launch_dflash2_batch_qkv_prep_block`          (1.5 KiB SMEM): `<APPLY_ROPE>` QK-Norm + optional RoPE + QKV split.
//   6. `launch_dflash2_batch_swa_attn_varlen`         (40.0 KiB SMEM, BM_Q=32, 0 B dyn): causal ctx + bidir block SWA.
//   7. `launch_dflash2_batch_conv_res_norm_bf16`      (<= 64 B SMEM): fused conv(side=1) + residual + optional RMSNorm.
//   8. `launch_dflash2_batch_selector_topk` / `_walk` (<= 4.3 KiB SMEM): `<TOP_K in {16,32}>` + optional `vocab_ids`.
//   9. `launch_dflash2_batch_extract_draft_tokens`    (0 B SMEM): packs `[anchor_i, d_0..d_{K_i-1}]` for verify.
//
// Hard Invariants (sm_120a):
//   - ALL `__global__` kernels are `static __global__` (zero LNK2005 in `-rdc=false` multi-TU builds).
//   - `0 B` PTXAS spills, `0 B` stack frame, `0 B` lmem, `0 B` dynamic SMEM, `0` `[R+UR]` SASS instructions.
//   - Static SMEM: `<= 40 KiB` (`40,960 B`) for SWA attn, `<= 16 KiB` selector, `<= 8 KiB` dyn_conv.

#include "dflash2_drafter.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace optc::kernels {

static constexpr int kDFlash2BatchMaxSlots       = 8;
static constexpr int kDFlash2BatchMaxLayers      = 8;
static constexpr int kDFlash2BatchMaxTokens      = 32;
static constexpr int kDFlash2BatchSwaSplits      = 4;
static constexpr int kDFlash2BatchTopKBlocks     = 64;

// Per-layer descriptor for multi-layer varlen context KV ingestion into per-slot VMM slabs.
// Layout inside each slot's contiguous slab `d_slot_kv_ptrs[slot_id]`:
//   Layer `l` starts at `layer_elem_off` BF16 elements = sum_{k < l} 2 * Hkv * rcap_k * 128
//   - K_ring[l]: `[Hkv, rcap_l, 128]` BF16 at `slot_base + layer_elem_off`
//   - V_ring[l]: `[Hkv, rcap_l, 128]` BF16 at `slot_base + layer_elem_off + Hkv * rcap_l * 128`
struct DFlash2BatchIngestDesc {
    int          n_layers                            = 0;
    int          Hkv                                 = 0;
    int          uniform_ring_cap                    = 0;
    float        rope_theta                          = 500000.0f;
    float        eps                                 = 1e-6f;
    const float* k_norm_w[kDFlash2BatchMaxLayers]    = {}; // [128] FP32 per layer (standard `w`, NO +1.0)
    int          ring_caps[kDFlash2BatchMaxLayers]   = {}; // 0 -> use `uniform_ring_cap`
    uint8_t      apply_rope[kDFlash2BatchMaxLayers]  = {}; // 1 = NeoX RoPE, 0 = NoPE
};

namespace dflash2_batch_detail {

// Safe `cp.async.cg.shared.global.L2::256B` with GPR materialization to prevent sm_120a `[R+UR]` SASS traps.
__device__ __forceinline__ void cp_async_cg_16_pred_safe(
    void* smem_dst, const void* gmem_src, int src_bytes
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("" : "+r"(saddr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes >= 16) *reinterpret_cast<uint4*>(smem_dst) = __ldg(reinterpret_cast<const uint4*>(gmem_src));
    else                 *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

// Find sequence index `s in [0..n_seqs-1]` owning row `r` (`seq_row_start[s] <= r < seq_row_start[s+1]`).
// `n_seqs <= 8` in all batched speculation steps (bounded linear scan in registers, 0 SMEM).
__device__ __forceinline__ int find_seq_for_row(
    const int32_t* __restrict__ seq_row_start, int n_seqs, int r
) {
    int seq = 0;
    for (int s = 0; s < n_seqs; ++s) {
        const int end_r = __ldg(seq_row_start + s + 1);
        if (r < end_r) {
            seq = s;
            break;
        }
    }
    return seq;
}

__device__ __forceinline__ uint32_t smem_ptr_u32_safe(const void* p) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("" : "+r"(saddr));
#endif
    return saddr;
}

} // namespace dflash2_batch_detail

// ============================================================================
// 1. Pack Draft Inputs: `[anchor_i, MASK, ..., MASK]` + `abs_pos` + CSR maps (0 B SMEM)
// ============================================================================
static __global__ __launch_bounds__(32, 1)
void dflash2_batch_pack_draft_inputs_kernel(
    const int32_t* __restrict__ seq_anchor_tok, // [n_seqs]
    const int32_t* __restrict__ seq_start_pos,  // [n_seqs]
    const int32_t* __restrict__ seq_row_start,  // [n_seqs + 1]
    int32_t*       __restrict__ out_tok_ids,    // [T_draft]
    int32_t*       __restrict__ out_abs_pos,    // [T_draft]
    int32_t*       __restrict__ out_row_seq,    // optional [T_draft]
    int32_t*       __restrict__ out_row_local,  // optional [T_draft]
    int n_seqs, int T_draft, int32_t mask_token_id
) {
    dflash2_detail::pdl_wait();
    for (int r = threadIdx.x; r < T_draft; r += 32) {
        const int s       = dflash2_batch_detail::find_seq_for_row(seq_row_start, n_seqs, r);
        const int r0      = __ldg(seq_row_start + s);
        const int local_b = r - r0;
        const int32_t tok = (local_b == 0) ? __ldg(seq_anchor_tok + s) : mask_token_id;
        const int32_t pos = __ldg(seq_start_pos + s) + local_b;
        out_tok_ids[r] = tok;
        if (out_abs_pos   != nullptr) out_abs_pos[r]   = pos;
        if (out_row_seq   != nullptr) out_row_seq[r]   = s;
        if (out_row_local != nullptr) out_row_local[r] = local_b;
    }
    dflash2_detail::pdl_trigger();
}

inline void launch_dflash2_batch_pack_draft_inputs(
    const int32_t* seq_anchor_tok,
    const int32_t* seq_start_pos,
    const int32_t* seq_row_start,
    int32_t*       out_tok_ids,
    int32_t*       out_abs_pos,
    int n_seqs, int T_draft, int32_t mask_token_id,
    cudaStream_t stream = nullptr,
    int32_t* out_row_seq = nullptr,
    int32_t* out_row_local = nullptr
) {
    if (n_seqs <= 0 || T_draft <= 0) return;
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), dim3(1), dim3(32), 0, stream,
        dflash2_batch_pack_draft_inputs_kernel,
        seq_anchor_tok, seq_start_pos, seq_row_start,
        out_tok_ids, out_abs_pos, out_row_seq, out_row_local,
        n_seqs, T_draft, mask_token_id);
}

// ============================================================================
// 2. Fused Packed Embed Lookup + Layer-0 RMSNorm (`std w`, NO +1.0) — 0 B SMEM!
//    - When `W_embed != nullptr`: embeds `tok_ids[r]` into `H_out[r]` and optionally norms into `X_norm_out[r]`.
//    - When `W_embed == nullptr`: reads pre-embedded `H_out[r]` (e.g. EXL3/NVFP4 embed) and norms into `X_norm_out[r]`.
//    - Pure warp-shuffle reduction (`blockDim = 32`, `gridDim = T_draft`) -> strictly `0 B` static SMEM!
// ============================================================================
static __global__ __launch_bounds__(32, 8)
void dflash2_batch_embed_norm0_kernel(
    const __nv_bfloat16* __restrict__ W_embed,    // optional [V, H] BF16 (nullptr -> norm existing H_out)
    const float*         __restrict__ norm0_w,    // optional [H] FP32 (standard `w`, nullptr -> 1.0f)
    const int32_t*       __restrict__ tok_ids,    // [T_draft] (used when W_embed != nullptr)
    __nv_bfloat16*       __restrict__ H_out,      // [T_draft, H] BF16
    __nv_bfloat16*       __restrict__ X_norm_out, // optional [T_draft, H] BF16
    int T_draft, int H, int V, float eps
) {
    const int r    = static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x; // 0..31
    if (r >= T_draft) return;

    dflash2_detail::pdl_wait();

    __nv_bfloat16* dst_h = H_out + static_cast<size_t>(r) * H;
    const __nv_bfloat16* src_emb = nullptr;
    if (W_embed != nullptr) {
        int32_t tok = __ldg(tok_ids + r);
        if (tok < 0 || tok >= V) tok = 0;
        src_emb = W_embed + static_cast<size_t>(tok) * H;
    }

    const bool do_norm = (X_norm_out != nullptr);
    const bool vec8_ok = ((H & 7) == 0)
                      && ((reinterpret_cast<uintptr_t>(H_out) & 15u) == 0u)
                      && (W_embed    == nullptr || ((reinterpret_cast<uintptr_t>(W_embed)    & 15u) == 0u))
                      && (X_norm_out == nullptr || ((reinterpret_cast<uintptr_t>(X_norm_out) & 15u) == 0u))
                      && (norm0_w    == nullptr || ((reinterpret_cast<uintptr_t>(norm0_w)    & 15u) == 0u));

    float ss = 0.0f;
    if (vec8_ok) {
        const int h8 = H >> 3;
        for (int blk = lane; blk < h8; blk += 32) {
            const uint4 xv = (src_emb != nullptr)
                ? __ldg(reinterpret_cast<const uint4*>(src_emb) + blk)
                : *reinterpret_cast<const uint4*>(dst_h + blk * 8);
            if (src_emb != nullptr) {
                *reinterpret_cast<uint4*>(dst_h + blk * 8) = xv;
            }
            if (do_norm) {
                const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f = __bfloat1622float2(bv[p]);
                    ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
                }
            }
        }
        if (do_norm) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ss += __shfl_xor_sync(0xffffffffu, ss, off);
            }
            const float inv = rsqrtf(ss / static_cast<float>(H) + eps);
            __nv_bfloat16* x_out = X_norm_out + static_cast<size_t>(r) * H;
            for (int blk = lane; blk < h8; blk += 32) {
                const int c_off = blk * 8;
                const uint4 xv  = *reinterpret_cast<const uint4*>(dst_h + c_off);
                const auto* bv  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float4 wa = make_float4(1.f, 1.f, 1.f, 1.f);
                float4 wb = make_float4(1.f, 1.f, 1.f, 1.f);
                if (norm0_w != nullptr) {
                    wa = __ldg(reinterpret_cast<const float4*>(norm0_w + c_off));
                    wb = __ldg(reinterpret_cast<const float4*>(norm0_w + c_off + 4));
                }
                uint4 out_u4;
                auto* ov = reinterpret_cast<__nv_bfloat162*>(&out_u4);
                const float2 f0 = __bfloat1622float2(bv[0]);
                const float2 f1 = __bfloat1622float2(bv[1]);
                const float2 f2 = __bfloat1622float2(bv[2]);
                const float2 f3 = __bfloat1622float2(bv[3]);
                ov[0] = __floats2bfloat162_rn(f0.x * inv * wa.x, f0.y * inv * wa.y);
                ov[1] = __floats2bfloat162_rn(f1.x * inv * wa.z, f1.y * inv * wa.w);
                ov[2] = __floats2bfloat162_rn(f2.x * inv * wb.x, f2.y * inv * wb.y);
                ov[3] = __floats2bfloat162_rn(f3.x * inv * wb.z, f3.y * inv * wb.w);
                *reinterpret_cast<uint4*>(x_out + c_off) = out_u4;
            }
        }
    } else {
        for (int c = lane; c < H; c += 32) {
            const __nv_bfloat16 v = (src_emb != nullptr) ? __ldg(src_emb + c) : dst_h[c];
            if (src_emb != nullptr) dst_h[c] = v;
            if (do_norm) {
                const float f = __bfloat162float(v);
                ss = fmaf(f, f, ss);
            }
        }
        if (do_norm) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ss += __shfl_xor_sync(0xffffffffu, ss, off);
            }
            const float inv = rsqrtf(ss / static_cast<float>(H) + eps);
            __nv_bfloat16* x_out = X_norm_out + static_cast<size_t>(r) * H;
            for (int c = lane; c < H; c += 32) {
                const float w = (norm0_w != nullptr) ? __ldg(norm0_w + c) : 1.0f;
                x_out[c] = __float2bfloat16(__bfloat162float(dst_h[c]) * inv * w);
            }
        }
    }
    dflash2_detail::pdl_trigger();
}

inline void launch_dflash2_batch_embed_norm0(
    const __nv_bfloat16* W_embed,
    const float*         norm0_w,
    const int32_t*       tok_ids,
    __nv_bfloat16*       H_out,
    __nv_bfloat16*       X_norm_out,
    int T_draft, int H, int V, float eps,
    cudaStream_t stream = nullptr
) {
    if (T_draft <= 0 || H <= 0) return;
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), dim3(T_draft), dim3(32), 0, stream,
        dflash2_batch_embed_norm0_kernel,
        W_embed, norm0_w, tok_ids, H_out, X_norm_out, T_draft, H, V, eps);
}

// ============================================================================
// 3. Varlen Multi-Layer Context KV Ingest -> Per-Slot VMM Draft KV Slabs (0 B SMEM!)
//    - Warp-per-(hkv, row, layer) (`blockDim = 32`, `grid = (Hkv, T_acc, n_layers)`) -> 0 B static SMEM!
//    - Weighted standard-`w` K-Norm (NO +1.0) + optional per-layer NeoX RoPE -> K/V ring scatter.
//    - Supports uniform `uniform_ring_cap` OR per-layer `ring_caps[l]`.
// ============================================================================
static __global__ __launch_bounds__(32, 8)
void dflash2_batch_ingest_ctx_kv_varlen_kernel(
    const __nv_bfloat16* __restrict__ KV_ctx_all,    // [n_layers, T_acc, 2 * Hkv * 128]
    DFlash2BatchIngestDesc desc,
    void* const*         __restrict__ d_slot_kv_ptrs,// [max_slots] device ptr table -> slot base ptr
    const int32_t*       __restrict__ seq_slot_id,   // [n_seqs]
    const int32_t*       __restrict__ seq_row_start, // [n_seqs + 1]
    const int32_t*       __restrict__ seq_start_pos, // [n_seqs]
    int n_seqs, int T_acc
) {
    constexpr int D = kDFlash2HeadDim;
    const int hkv   = static_cast<int>(blockIdx.x);
    const int t     = static_cast<int>(blockIdx.y);
    const int layer = static_cast<int>(blockIdx.z);
    const int lane  = threadIdx.x; // 0..31
    if (hkv >= desc.Hkv || t >= T_acc || layer >= desc.n_layers) return;

    dflash2_detail::pdl_wait();

    const int s   = dflash2_batch_detail::find_seq_for_row(seq_row_start, n_seqs, t);
    const int sid = __ldg(seq_slot_id + s);
    if (sid < 0) {
        dflash2_detail::pdl_trigger();
        return;
    }
    void* slot_raw = d_slot_kv_ptrs[sid];
    if (slot_raw == nullptr) {
        dflash2_detail::pdl_trigger();
        return;
    }

    const int local_j = t - __ldg(seq_row_start + s);
    const int pos     = __ldg(seq_start_pos + s) + local_j;

    // Compute per-layer ring capacity, base offset, k_norm_w, and apply_rope via compile-time
    // constant indices so ptxas keeps `desc` strictly in cmem/registers (`0 B` stack frame!).
    size_t layer_elem_off = 0ULL;
    int rcap = desc.uniform_ring_cap;
    const float* kn_w = nullptr;
    uint8_t do_rope = 1u;
    #pragma unroll
    for (int k = 0; k < kDFlash2BatchMaxLayers; ++k) {
        const int rck = (desc.ring_caps[k] > 0) ? desc.ring_caps[k] : desc.uniform_ring_cap;
        if (k < layer) {
            layer_elem_off += 2ULL * static_cast<size_t>(desc.Hkv) * static_cast<size_t>(rck) * D;
        }
        if (k == layer) {
            rcap    = rck;
            kn_w    = desc.k_norm_w[k];
            do_rope = desc.apply_rope[k];
        }
    }
    if (rcap <= 0) {
        dflash2_detail::pdl_trigger();
        return;
    }
    const int ring_slot = dflash2_detail::ring_slot_mod(pos, rcap);

    const size_t c_kv    = static_cast<size_t>(desc.Hkv) * D;
    const size_t row_off = (static_cast<size_t>(layer) * static_cast<size_t>(T_acc) + t) * (2ULL * c_kv);
    const int p0         = lane * 2;
    const int p1         = p0 + 1;

    const __nv_bfloat16* k_src = KV_ctx_all + row_off + static_cast<size_t>(hkv) * D;
    const __nv_bfloat162 lo_b2 = *reinterpret_cast<const __nv_bfloat162*>(k_src + p0);
    const __nv_bfloat162 hi_b2 = *reinterpret_cast<const __nv_bfloat162*>(k_src + 64 + p0);
    const float2 lo_f = __bfloat1622float2(lo_b2);
    const float2 hi_f = __bfloat1622float2(hi_b2);

    float ss = fmaf(lo_f.x, lo_f.x, fmaf(lo_f.y, lo_f.y, fmaf(hi_f.x, hi_f.x, hi_f.y * hi_f.y)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + desc.eps);
    const float w_lo0 = (kn_w != nullptr) ? __ldg(kn_w + p0)      : 1.0f;
    const float w_lo1 = (kn_w != nullptr) ? __ldg(kn_w + p1)      : 1.0f;
    const float w_hi0 = (kn_w != nullptr) ? __ldg(kn_w + 64 + p0) : 1.0f;
    const float w_hi1 = (kn_w != nullptr) ? __ldg(kn_w + 64 + p1) : 1.0f;

    const float x0 = lo_f.x * inv * w_lo0;
    const float x1 = lo_f.y * inv * w_lo1;
    const float y0 = hi_f.x * inv * w_hi0;
    const float y1 = hi_f.y * inv * w_hi1;

    __nv_bfloat162 rot_lo, rot_hi;
    if (do_rope != 0) {
        float c0, s0, c1, s1;
        dflash2_detail::neox_rope_cos_sin_128(pos, p0, desc.rope_theta, c0, s0);
        dflash2_detail::neox_rope_cos_sin_128(pos, p1, desc.rope_theta, c1, s1);
        rot_lo = __floats2bfloat162_rn(x0 * c0 - y0 * s0, x1 * c1 - y1 * s1);
        rot_hi = __floats2bfloat162_rn(y0 * c0 + x0 * s0, y1 * c1 + x1 * s1);
    } else {
        rot_lo = __floats2bfloat162_rn(x0, x1);
        rot_hi = __floats2bfloat162_rn(y0, y1);
    }

    __nv_bfloat16* k_ring = reinterpret_cast<__nv_bfloat16*>(slot_raw) + layer_elem_off;
    __nv_bfloat16* v_ring = k_ring + static_cast<size_t>(desc.Hkv) * static_cast<size_t>(rcap) * D;
    const size_t ring_base = (static_cast<size_t>(hkv) * static_cast<size_t>(rcap) + ring_slot) * D;

    *reinterpret_cast<__nv_bfloat162*>(k_ring + ring_base + p0)      = rot_lo;
    *reinterpret_cast<__nv_bfloat162*>(k_ring + ring_base + 64 + p0) = rot_hi;

    const __nv_bfloat16* v_src = KV_ctx_all + row_off + c_kv + static_cast<size_t>(hkv) * D;
    *reinterpret_cast<__nv_bfloat162*>(v_ring + ring_base + p0)      = *reinterpret_cast<const __nv_bfloat162*>(v_src + p0);
    *reinterpret_cast<__nv_bfloat162*>(v_ring + ring_base + 64 + p0) = *reinterpret_cast<const __nv_bfloat162*>(v_src + 64 + p0);
    dflash2_detail::pdl_trigger();
}

inline void launch_dflash2_batch_ingest_ctx_kv_varlen(
    const __nv_bfloat16*         KV_ctx_all,
    const DFlash2BatchIngestDesc& desc,
    void* const*                 d_slot_kv_ptrs,
    const int32_t*               seq_slot_id,
    const int32_t*               seq_row_start,
    const int32_t*               seq_start_pos,
    int n_seqs, int T_acc,
    cudaStream_t stream = nullptr
) {
    if (n_seqs <= 0 || T_acc <= 0 || desc.n_layers <= 0 || desc.Hkv <= 0) return;
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), dim3(desc.Hkv, T_acc, desc.n_layers), dim3(32), 0, stream,
        dflash2_batch_ingest_ctx_kv_varlen_kernel,
        KV_ctx_all, desc, d_slot_kv_ptrs, seq_slot_id, seq_row_start, seq_start_pos, n_seqs, T_acc);
}

// ============================================================================
// 4. Varlen Grouped Dynamic Causal Conv (`K_CONV in {2, 4}`) — 0 B SMEM (<= 8 KiB budget)!
//    Strictly causal within each slot's block `[seq_row_start[s] .. seq_row_start[s+1]-1]` (ZERO cross-slot bleed).
// ============================================================================
template <int K_CONV>
static __global__ __launch_bounds__(128, 6)
void dflash2_batch_dyn_conv_varlen_vec_kernel(
    const __nv_bfloat16* __restrict__ X,             // [T_draft, H] (16B aligned)
    const __nv_bfloat16* __restrict__ base_kernel,   // [2, K_CONV, H] (16B aligned)
    const __nv_bfloat16* __restrict__ delta,         // [T_draft, 2, K_CONV, G]
    __nv_bfloat16*       __restrict__ Y,             // [T_draft, H] (16B aligned, != X)
    const int32_t*       __restrict__ seq_row_start, // [n_seqs + 1]
    int n_seqs, int T_draft, int H, int conv_group_size, int side
) {
    static_assert(K_CONV == 2 || K_CONV == 4, "K_CONV must be 2 or 4");
    const int blk   = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int r     = static_cast<int>(blockIdx.y);
    const int c_off = blk * 8;
    if (r >= T_draft || c_off >= H) return;

    const int G = H / conv_group_size;
    const int g = c_off / conv_group_size;

    const uint4 b0_u4 = __ldg(reinterpret_cast<const uint4*>(
        base_kernel + static_cast<size_t>(side * K_CONV + 0) * H + c_off));

    dflash2_detail::pdl_wait();

    const int s       = dflash2_batch_detail::find_seq_for_row(seq_row_start, n_seqs, r);
    const int local_b = r - __ldg(seq_row_start + s);

    const float d0    = __bfloat162float(__ldg(delta + static_cast<size_t>((r * 2 + side) * K_CONV + 0) * G + g));
    const uint4 x0_u4 = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(r) * H + c_off));

    float y_acc[8];
    {
        const auto* b0v = reinterpret_cast<const __nv_bfloat162*>(&b0_u4);
        const auto* x0v = reinterpret_cast<const __nv_bfloat162*>(&x0_u4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 b0f = __bfloat1622float2(b0v[p]);
            const float2 x0f = __bfloat1622float2(x0v[p]);
            y_acc[p * 2 + 0] = (b0f.x + d0) * x0f.x;
            y_acc[p * 2 + 1] = (b0f.y + d0) * x0f.y;
        }
    }

    auto accum_tap = [&](int tap) {
        const uint4 bt_u4 = __ldg(reinterpret_cast<const uint4*>(
            base_kernel + static_cast<size_t>(side * K_CONV + tap) * H + c_off));
        const float dt    = __bfloat162float(__ldg(
            delta + static_cast<size_t>((r * 2 + side) * K_CONV + tap) * G + g));
        const uint4 xt_u4 = __ldg(reinterpret_cast<const uint4*>(
            X + static_cast<size_t>(r - tap) * H + c_off));
        const auto* btv = reinterpret_cast<const __nv_bfloat162*>(&bt_u4);
        const auto* xtv = reinterpret_cast<const __nv_bfloat162*>(&xt_u4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 btf = __bfloat1622float2(btv[p]);
            const float2 xtf = __bfloat1622float2(xtv[p]);
            y_acc[p * 2 + 0] = fmaf(btf.x + dt, xtf.x, y_acc[p * 2 + 0]);
            y_acc[p * 2 + 1] = fmaf(btf.y + dt, xtf.y, y_acc[p * 2 + 1]);
        }
    };

    if (local_b >= 1) accum_tap(1);
    if constexpr (K_CONV == 4) {
        if (local_b >= 2) accum_tap(2);
        if (local_b >= 3) accum_tap(3);
    }

    uint4 out_u4;
    auto* ov = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        ov[p] = __floats2bfloat162_rn(y_acc[p * 2 + 0], y_acc[p * 2 + 1]);
    }
    dflash2_detail::pdl_trigger();
    *reinterpret_cast<uint4*>(Y + static_cast<size_t>(r) * H + c_off) = out_u4;
}

template <int K_CONV>
static __global__ __launch_bounds__(256, 4)
void dflash2_batch_dyn_conv_varlen_scalar_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ delta,
    __nv_bfloat16*       __restrict__ Y,
    const int32_t*       __restrict__ seq_row_start,
    int n_seqs, int T_draft, int H, int conv_group_size, int side
) {
    static_assert(K_CONV == 2 || K_CONV == 4, "K_CONV must be 2 or 4");
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int r = static_cast<int>(blockIdx.y);
    if (r >= T_draft || c >= H) return;

    const int G = H / conv_group_size;
    const int g = c / conv_group_size;
    const float base0 = __bfloat162float(__ldg(base_kernel + (side * K_CONV + 0) * H + c));

    dflash2_detail::pdl_wait();

    const int s       = dflash2_batch_detail::find_seq_for_row(seq_row_start, n_seqs, r);
    const int local_b = r - __ldg(seq_row_start + s);

    const float delta0 = __bfloat162float(__ldg(delta + ((r * 2 + side) * K_CONV + 0) * G + g));
    float acc          = (base0 + delta0) * __bfloat162float(__ldg(X + static_cast<size_t>(r) * H + c));

    #pragma unroll
    for (int tap = 1; tap < K_CONV; ++tap) {
        if (local_b >= tap) {
            const float bt = __bfloat162float(__ldg(base_kernel + (side * K_CONV + tap) * H + c));
            const float dt = __bfloat162float(__ldg(delta + ((r * 2 + side) * K_CONV + tap) * G + g));
            acc = fmaf(bt + dt, __bfloat162float(__ldg(X + static_cast<size_t>(r - tap) * H + c)), acc);
        }
    }
    dflash2_detail::pdl_trigger();
    Y[static_cast<size_t>(r) * H + c] = __float2bfloat16(acc);
}

template <int K_CONV>
inline void launch_dflash2_batch_dyn_conv_varlen_t(
    const __nv_bfloat16* X,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta,
    __nv_bfloat16*       Y,
    const int32_t*       seq_row_start,
    int n_seqs, int T_draft, int H, int conv_group_size, int side,
    cudaStream_t stream = nullptr
) {
    static_assert(K_CONV == 2 || K_CONV == 4, "K_CONV must be 2 or 4");
    if (n_seqs <= 0 || T_draft <= 0 || H <= 0 || conv_group_size <= 0) return;
    const bool vec_ok = ((H & 7) == 0) && ((conv_group_size & 7) == 0)
                     && ((reinterpret_cast<uintptr_t>(X)           & 15u) == 0u)
                     && ((reinterpret_cast<uintptr_t>(base_kernel) & 15u) == 0u)
                     && ((reinterpret_cast<uintptr_t>(Y)           & 15u) == 0u);
    if (vec_ok) {
        const int h8 = H >> 3;
        dflash2_detail::launch_pdl(
            optc_muse_dflash_pdl(), dim3((h8 + 127) / 128, T_draft), dim3(128), 0, stream,
            dflash2_batch_dyn_conv_varlen_vec_kernel<K_CONV>,
            X, base_kernel, delta, Y, seq_row_start, n_seqs, T_draft, H, conv_group_size, side);
    } else {
        dflash2_detail::launch_pdl(
            optc_muse_dflash_pdl(), dim3((H + 255) / 256, T_draft), dim3(256), 0, stream,
            dflash2_batch_dyn_conv_varlen_scalar_kernel<K_CONV>,
            X, base_kernel, delta, Y, seq_row_start, n_seqs, T_draft, H, conv_group_size, side);
    }
}

inline void launch_dflash2_batch_dyn_conv_varlen(
    const __nv_bfloat16* X,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta,
    __nv_bfloat16*       Y,
    const int32_t*       seq_row_start,
    int n_seqs, int T_draft, int H, int conv_group_size, int side, int k_conv,
    cudaStream_t stream = nullptr
) {
    if (k_conv == 4) {
        launch_dflash2_batch_dyn_conv_varlen_t<4>(
            X, base_kernel, delta, Y, seq_row_start, n_seqs, T_draft, H, conv_group_size, side, stream);
    } else {
        launch_dflash2_batch_dyn_conv_varlen_t<2>(
            X, base_kernel, delta, Y, seq_row_start, n_seqs, T_draft, H, conv_group_size, side, stream);
    }
}

// ============================================================================
// 5. Batched Draft Block QKV Prep (`APPLY_ROPE in {true, false}`) — 1.5 KiB SMEM (<= 4 KiB budget)!
//    Weighted standard-`w` QK-Norm + optional NeoX RoPE on per-row `row_abs_pos[r]` + QKV split.
// ============================================================================
template <bool APPLY_ROPE = true>
static __global__ __launch_bounds__(128, 6)
void dflash2_batch_qkv_prep_block_kernel(
    const __nv_bfloat16* __restrict__ QKV_block,   // [T_draft, (Hq + 2*Hkv) * 128]
    const float*         __restrict__ q_norm_w,    // [128] FP32 (standard `w`, nullable -> 1.0f)
    const float*         __restrict__ k_norm_w,    // [128] FP32 (standard `w`, nullable -> 1.0f)
    const int32_t*       __restrict__ row_abs_pos, // [T_draft] absolute positions
    __nv_bfloat16*       __restrict__ Q_out,       // [T_draft, Hq, 128]
    __nv_bfloat16*       __restrict__ K_out,       // [T_draft, Hkv, 128]
    __nv_bfloat16*       __restrict__ V_out,       // [T_draft, Hkv, 128]
    int T_draft, int Hq, int Hkv, float rope_theta, float eps
) {
    constexpr int D    = kDFlash2HeadDim;
    const int h_cta    = static_cast<int>(blockIdx.x);
    const int n_h_ctas = static_cast<int>(gridDim.x);
    const int r        = static_cast<int>(blockIdx.y);
    const int tid      = threadIdx.x; // 0..127
    const int wp       = tid >> 5;    // 0..3
    const int lane     = tid & 31;    // 0..31
    if (r >= T_draft) return;

    __shared__ alignas(16) float sh_cos[64]; // 256 B
    __shared__ alignas(16) float sh_sin[64]; // 256 B
    __shared__ alignas(16) float sh_qn[D];   // 512 B
    __shared__ alignas(16) float sh_kn[D];   // 512 B (total = 1,536 B)

    sh_qn[tid] = (q_norm_w != nullptr) ? __ldg(q_norm_w + tid) : 1.0f;
    sh_kn[tid] = (k_norm_w != nullptr) ? __ldg(k_norm_w + tid) : 1.0f;

    dflash2_detail::pdl_wait();

    if constexpr (APPLY_ROPE) {
        const int pos = __ldg(row_abs_pos + r);
        if (tid < 64) {
            float c, s;
            dflash2_detail::neox_rope_cos_sin_128(pos, tid, rope_theta, c, s);
            sh_cos[tid] = c;
            sh_sin[tid] = s;
        }
    }
    __syncthreads();

    const int total_h    = Hq + Hkv;
    const size_t c_q     = static_cast<size_t>(Hq) * D;
    const size_t c_kv    = static_cast<size_t>(Hkv) * D;
    const size_t row_off = static_cast<size_t>(r) * (c_q + 2ULL * c_kv);

    const int p0   = lane * 2;
    const int p1   = p0 + 1;
    const float c0 = APPLY_ROPE ? sh_cos[p0] : 1.0f;
    const float s0 = APPLY_ROPE ? sh_sin[p0] : 0.0f;
    const float c1 = APPLY_ROPE ? sh_cos[p1] : 1.0f;
    const float s1 = APPLY_ROPE ? sh_sin[p1] : 0.0f;

    const int warp_gid = h_cta * 4 + wp;
    const int warp_str = n_h_ctas * 4;
    for (int head_gid = warp_gid; head_gid < total_h; head_gid += warp_str) {
        const bool is_q = (head_gid < Hq);
        const int h_idx = is_q ? head_gid : (head_gid - Hq);
        const __nv_bfloat16* src = is_q
            ? (QKV_block + row_off + static_cast<size_t>(h_idx) * D)
            : (QKV_block + row_off + c_q + static_cast<size_t>(h_idx) * D);
        const float* sw = is_q ? sh_qn : sh_kn;

        const __nv_bfloat162 lo_b2 = *reinterpret_cast<const __nv_bfloat162*>(src + p0);
        const __nv_bfloat162 hi_b2 = *reinterpret_cast<const __nv_bfloat162*>(src + 64 + p0);
        const float2 lo_f = __bfloat1622float2(lo_b2);
        const float2 hi_f = __bfloat1622float2(hi_b2);

        float ss = fmaf(lo_f.x, lo_f.x, fmaf(lo_f.y, lo_f.y, fmaf(hi_f.x, hi_f.x, hi_f.y * hi_f.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, off);
        }
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        const float x0 = lo_f.x * inv * sw[p0];
        const float x1 = lo_f.y * inv * sw[p1];
        const float y0 = hi_f.x * inv * sw[64 + p0];
        const float y1 = hi_f.y * inv * sw[64 + p1];

        __nv_bfloat162 rot_lo, rot_hi;
        if constexpr (APPLY_ROPE) {
            rot_lo = __floats2bfloat162_rn(x0 * c0 - y0 * s0, x1 * c1 - y1 * s1);
            rot_hi = __floats2bfloat162_rn(y0 * c0 + x0 * s0, y1 * c1 + x1 * s1);
        } else {
            rot_lo = __floats2bfloat162_rn(x0, x1);
            rot_hi = __floats2bfloat162_rn(y0, y1);
        }

        if (is_q) {
            __nv_bfloat16* qd = Q_out + (static_cast<size_t>(r) * Hq + h_idx) * D;
            *reinterpret_cast<__nv_bfloat162*>(qd + p0)      = rot_lo;
            *reinterpret_cast<__nv_bfloat162*>(qd + 64 + p0) = rot_hi;
        } else {
            const size_t kv_dst = (static_cast<size_t>(r) * Hkv + h_idx) * D;
            *reinterpret_cast<__nv_bfloat162*>(K_out + kv_dst + p0)      = rot_lo;
            *reinterpret_cast<__nv_bfloat162*>(K_out + kv_dst + 64 + p0) = rot_hi;
            const __nv_bfloat16* v_src = QKV_block + row_off + c_q + c_kv + static_cast<size_t>(h_idx) * D;
            *reinterpret_cast<__nv_bfloat162*>(V_out + kv_dst + p0)      = *reinterpret_cast<const __nv_bfloat162*>(v_src + p0);
            *reinterpret_cast<__nv_bfloat162*>(V_out + kv_dst + 64 + p0) = *reinterpret_cast<const __nv_bfloat162*>(v_src + 64 + p0);
        }
    }
    dflash2_detail::pdl_trigger();
}

template <bool APPLY_ROPE>
inline void launch_dflash2_batch_qkv_prep_block_t(
    const __nv_bfloat16* QKV_block,
    const float*         q_norm_w,
    const float*         k_norm_w,
    const int32_t*       row_abs_pos,
    __nv_bfloat16*       Q_out,
    __nv_bfloat16*       K_out,
    __nv_bfloat16*       V_out,
    int T_draft, int Hq, int Hkv, float rope_theta, float eps,
    cudaStream_t stream = nullptr
) {
    if (T_draft <= 0 || Hq <= 0 || Hkv <= 0) return;
    const int total_h    = Hq + Hkv;
    const int max_h_ctas = (total_h + 3) / 4;
    const int h_ctas     = (T_draft <= 16) ? max_h_ctas : ((max_h_ctas + 1) / 2);
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), dim3((h_ctas > 0) ? h_ctas : 1, T_draft), dim3(128), 0, stream,
        dflash2_batch_qkv_prep_block_kernel<APPLY_ROPE>,
        QKV_block, q_norm_w, k_norm_w, row_abs_pos, Q_out, K_out, V_out, T_draft, Hq, Hkv, rope_theta, eps);
}

inline void launch_dflash2_batch_qkv_prep_block(
    const __nv_bfloat16* QKV_block,
    const float*         q_norm_w,
    const float*         k_norm_w,
    const int32_t*       row_abs_pos,
    __nv_bfloat16*       Q_out,
    __nv_bfloat16*       K_out,
    __nv_bfloat16*       V_out,
    int T_draft, int Hq, int Hkv, float rope_theta, float eps,
    bool apply_rope = true,
    cudaStream_t stream = nullptr
) {
    if (apply_rope) {
        launch_dflash2_batch_qkv_prep_block_t<true>(
            QKV_block, q_norm_w, k_norm_w, row_abs_pos, Q_out, K_out, V_out, T_draft, Hq, Hkv, rope_theta, eps, stream);
    } else {
        launch_dflash2_batch_qkv_prep_block_t<false>(
            QKV_block, q_norm_w, k_norm_w, row_abs_pos, Q_out, K_out, V_out, T_draft, Hq, Hkv, rope_theta, eps, stream);
    }
}

// ============================================================================
// 6. Varlen Batched DFlash-2 SWA Attention (`BM_Q = 32` -> EXACTLY `40.0 KiB` static SMEM, `0 B` dyn SMEM!)
//    - Bidirectional within each sequence's draft block `[seq_row_start[s] .. seq_row_start[s+1]-1]`
//      + causal to `[max(kv_pos_base, start_pos + b - (swa_window - 1)) .. start_pos - 1]` in `draft_kv_slab_[sid]`!
//    - Scale = `1 / sqrt(128)` (NO output gate, NO 3.87).
//    - `m16n8k16` BF16 TC with 2-stage `cp.async` (`BKV = 32`), `BM_Q = 32` (`2` warps = `64` threads),
//      `40,960 B` (`40.0 KiB`) static SMEM (`2` CTAs/SM on sm_120a, `8 KiB` below `48 KiB` hard cap!).
//    - Supports `S_SPLITS = 1` (single launch, zero scratch) AND `S_SPLITS = 4` (high SM saturation on RTX 5090,
//      reusing `dflash2_detail::g_dflash2_swa_part_m/l/o` when `part_m == nullptr` -> 0 B extra VRAM!).
// ============================================================================
template <bool APPLY_ROPE, int S_SPLITS>
static __global__ __launch_bounds__(64, 2)
void dflash2_batch_swa_attn_varlen_kernel(
    const __nv_bfloat16* __restrict__ Q_block,         // [T_draft, Hq, 128]
    void* const*         __restrict__ d_slot_kv_ptrs,  // [max_slots] device ptr table -> slot base ptr
    const __nv_bfloat16* __restrict__ K_block,         // [T_draft, Hkv, 128]
    const __nv_bfloat16* __restrict__ V_block,         // [T_draft, Hkv, 128]
    __nv_bfloat16*       __restrict__ Out,             // [T_draft, Hq, 128] (used when S_SPLITS == 1)
    float*               __restrict__ part_m,          // [T_draft, Hq, S_SPLITS] (nullptr -> L2 static scratch)
    float*               __restrict__ part_l,          // [T_draft, Hq, S_SPLITS]
    float*               __restrict__ part_o,          // [T_draft, Hq, S_SPLITS, 128]
    const int32_t*       __restrict__ seq_slot_id,     // [n_seqs]
    const int32_t*       __restrict__ seq_row_start,   // [n_seqs + 1]
    const int32_t*       __restrict__ seq_start_pos,   // [n_seqs]
    const int32_t*       __restrict__ seq_kv_pos_base, // optional [n_seqs] min valid ctx pos (nullptr -> 0)
    int n_seqs, int Hq, int Hkv, int swa_window, int rcap, size_t layer_kv_elem_off
) {
    (void)APPLY_ROPE; // Compile-time specialization tag matching RoPE / NoPE layer dispatch
    constexpr int D             = kDFlash2HeadDim;
    constexpr int BM_Q          = 32;
    constexpr int kWarps        = 2;  // 2 warps x 16 Q-rows = 32 Q-rows
    constexpr int kThreads      = 64;
    constexpr int BKV           = 32;
    constexpr int kLoadRowsPerP = kThreads / 16;       // 4
    constexpr int kLoadPasses   = BKV / kLoadRowsPerP; // 8
    constexpr float kScaleLog2E = 0.08838834764831844f * 1.44269504088896340736f;

    const int q_tile  = static_cast<int>(blockIdx.x);
    const int seq_sp  = static_cast<int>(blockIdx.y);
    const int seq     = (S_SPLITS > 1) ? (seq_sp / S_SPLITS) : seq_sp;
    const int split   = (S_SPLITS > 1) ? (seq_sp - seq * S_SPLITS) : 0;
    const int hkv     = static_cast<int>(blockIdx.z);
    if (seq >= n_seqs || hkv >= Hkv) return;

    const int tid  = threadIdx.x; // 0..63
    const int wp   = tid >> 5;    // 0..1
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

    // Static SMEM = 8,192 B (sh_q) + 32,768 B (sh.kv, aliased with 16,384 B sh.ep) = 40,960 B (40.0 KiB)!
    __shared__ alignas(16) __nv_bfloat16 sh_q[kWarps][16][D];
    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 k[2][BKV][D];
            alignas(16) __nv_bfloat16 v[2][BKV][D];
        } kv;
        alignas(16) float ep[kWarps][16][D];
    } sh;

    float* pm = (part_m != nullptr) ? part_m : dflash2_detail::g_dflash2_swa_part_m;
    float* pl = (part_l != nullptr) ? part_l : dflash2_detail::g_dflash2_swa_part_l;
    float* po = (part_o != nullptr) ? part_o : dflash2_detail::g_dflash2_swa_part_o;

    dflash2_detail::pdl_wait();

    const int row_start = __ldg(seq_row_start + seq);
    const int row_end   = __ldg(seq_row_start + seq + 1);
    const int B_s       = row_end - row_start;
    const int gqa       = Hq / Hkv;
    const int total_q   = B_s * gqa;
    const int q_base    = q_tile * BM_Q;
    if (B_s <= 0 || q_base >= total_q) {
        dflash2_detail::pdl_trigger();
        return;
    }

    const int sid = __ldg(seq_slot_id + seq);
    const __nv_bfloat16* K_ctx_ring = nullptr;
    const __nv_bfloat16* V_ctx_ring = nullptr;
    if (sid >= 0 && d_slot_kv_ptrs != nullptr) {
        void* slot_raw = d_slot_kv_ptrs[sid];
        if (slot_raw != nullptr) {
            K_ctx_ring = reinterpret_cast<const __nv_bfloat16*>(slot_raw) + layer_kv_elem_off;
            V_ctx_ring = K_ctx_ring + static_cast<size_t>(Hkv) * static_cast<size_t>(rcap) * D;
        }
    }

    const int anchor_pos = __ldg(seq_start_pos + seq);
    const int pos_base   = (seq_kv_pos_base != nullptr) ? __ldg(seq_kv_pos_base + seq) : 0;
    const int min_ctx_p  = (pos_base > 0) ? pos_base : 0;

    const int b_first = q_base / gqa;
    int ctx_beg_cta   = anchor_pos + b_first - (swa_window - 1);
    if (ctx_beg_cta < min_ctx_p) ctx_beg_cta = min_ctx_p;
    if (ctx_beg_cta > anchor_pos) ctx_beg_cta = anchor_pos;
    // If slot slab pointer is null (no cached ctx KV yet), restrict attention strictly to draft block [0..B_s-1].
    if (K_ctx_ring == nullptr || rcap <= 0) {
        ctx_beg_cta = anchor_pos;
    }

    const int ctx_cnt_cta  = anchor_pos - ctx_beg_cta;
    const int total_kv_cta = ctx_cnt_cta + B_s;
    const int total_tiles  = (total_kv_cta + BKV - 1) / BKV;

    int tile_beg = 0;
    int tile_cnt = total_tiles;
    if constexpr (S_SPLITS > 1) {
        const int base_t = total_tiles / S_SPLITS;
        const int rem_t  = total_tiles - base_t * S_SPLITS;
        tile_beg = split * base_t + ((split < rem_t) ? split : rem_t);
        tile_cnt = base_t + ((split < rem_t) ? 1 : 0);
    }

    if (tile_cnt <= 0) {
        if constexpr (S_SPLITS > 1) {
            if (lane < 16) {
                const int q_idx = q_base + wp * 16 + lane;
                if (q_idx < total_q) {
                    const int qb = q_idx / gqa;
                    const int lq = q_idx - qb * gqa;
                    const int hq = hkv * gqa + lq;
                    const int r_glob = row_start + qb;
                    const size_t sp_idx = (static_cast<size_t>(r_glob) * Hq + hq) * S_SPLITS + split;
                    pm[sp_idx] = -1e30f;
                    pl[sp_idx] = 0.0f;
                }
            }
        } else {
            for (int r = 0; r < 16; ++r) {
                const int q_idx = q_base + wp * 16 + r;
                if (q_idx < total_q) {
                    const int qb = q_idx / gqa;
                    const int lq = q_idx - qb * gqa;
                    const int hq = hkv * gqa + lq;
                    const int r_glob = row_start + qb;
                    *reinterpret_cast<uint2*>(
                        Out + (static_cast<size_t>(r_glob) * Hq + hq) * D + lane * 4) = make_uint2(0u, 0u);
                }
            }
        }
        dflash2_detail::pdl_trigger();
        return;
    }

    const int ld_c8 = tid & 15; // 0..15 (16B chunk)
    const int ld_r0 = tid >> 4; // 0..3

    auto issue_kv_tile = [&](int stage, int tile_idx0, int slot_base) {
        const int tile_n = ((total_kv_cta - tile_idx0) < BKV) ? (total_kv_cta - tile_idx0) : BKV;
        #pragma unroll
        for (int p = 0; p < kLoadPasses; ++p) {
            const int tk     = p * kLoadRowsPerP + ld_r0;
            const bool valid = (tk < tile_n);
            const __nv_bfloat16* k_src = K_block;
            const __nv_bfloat16* v_src = V_block;
            if (valid) {
                const int idx = tile_idx0 + tk;
                if (idx < ctx_cnt_cta) {
                    int rslot = slot_base + tk;
                    if (rcap >= BKV) {
                        if (rslot >= rcap) rslot -= rcap;
                    } else {
                        rslot %= rcap;
                    }
                    const size_t off = (static_cast<size_t>(hkv) * static_cast<size_t>(rcap) + rslot) * D + ld_c8 * 8;
                    k_src = K_ctx_ring + off;
                    v_src = V_ctx_ring + off;
                } else {
                    const int kb     = idx - ctx_cnt_cta;
                    const int r_glob = row_start + kb;
                    const size_t off = (static_cast<size_t>(r_glob) * Hkv + hkv) * D + ld_c8 * 8;
                    k_src = K_block + off;
                    v_src = V_block + off;
                }
            }
            const int swz_c = dflash2_detail::swz128_chunk(tk, ld_c8);
            dflash2_batch_detail::cp_async_cg_16_pred_safe(&sh.kv.k[stage][tk][swz_c], k_src, valid ? 16 : 0);
            dflash2_batch_detail::cp_async_cg_16_pred_safe(&sh.kv.v[stage][tk][swz_c], v_src, valid ? 16 : 0);
        }
        dflash2_detail::cp_async_commit();
    };

    // 1. Issue tile 0 cp.async FIRST to overlap HBM latency with Q staging
    int cur_tile_idx0 = tile_beg * BKV;
    int cur_slot      = (rcap > 0) ? dflash2_detail::ring_slot_mod(ctx_beg_cta + cur_tile_idx0, rcap) : 0;
    issue_kv_tile(0, cur_tile_idx0, cur_slot);

    // 2. Stage each warp's 16 Q-rows into XOR-swizzled `sh_q[wp][16][128]`
    {
        const int c8   = lane & 15;
        const int r_hi = lane >> 4;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r     = p * 2 + r_hi;
            const int q_idx = q_base + wp * 16 + r;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (q_idx < total_q) {
                const int qb     = q_idx / gqa;
                const int lq     = q_idx - qb * gqa;
                const int hq     = hkv * gqa + lq;
                const int r_glob = row_start + qb;
                qv = __ldg(reinterpret_cast<const uint4*>(
                    Q_block + (static_cast<size_t>(r_glob) * Hq + hq) * D + c8 * 8));
            }
            *reinterpret_cast<uint4*>(&sh_q[wp][r][dflash2_detail::swz128_chunk(r, c8)]) = qv;
        }
    }

    // Per-lane exact SWA-W lower bound `min_valid_idx = ctx_beg(b) - ctx_beg_cta`
    const int q_idx_lo = q_base + wp * 16 + g;
    const int q_idx_hi = q_idx_lo + 8;
    int min_idx_lo = 0x3fffffff;
    int min_idx_hi = 0x3fffffff;
    if (q_idx_lo < total_q) {
        const int b_lo = q_idx_lo / gqa;
        int cb = anchor_pos + b_lo - (swa_window - 1);
        if (cb < min_ctx_p) cb = min_ctx_p;
        if (cb > anchor_pos) cb = anchor_pos;
        if (K_ctx_ring == nullptr || rcap <= 0) cb = anchor_pos;
        min_idx_lo = cb - ctx_beg_cta;
    }
    if (q_idx_hi < total_q) {
        const int b_hi = q_idx_hi / gqa;
        int cb = anchor_pos + b_hi - (swa_window - 1);
        if (cb < min_ctx_p) cb = min_ctx_p;
        if (cb > anchor_pos) cb = anchor_pos;
        if (K_ctx_ring == nullptr || rcap <= 0) cb = anchor_pos;
        min_idx_hi = cb - ctx_beg_cta;
    }

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int rq   = lane & 15;
    const int cq_h = lane >> 4;
    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;
    const int rv   = lane & 15;

    // 3. Main 2-stage pipelined BKV=32 KV tile loop
    int cur_stage = 0;
    for (int it = 0; it < tile_cnt; ++it) {
        const int tile_idx0 = cur_tile_idx0;
        const int tile_n    = ((total_kv_cta - tile_idx0) < BKV) ? (total_kv_cta - tile_idx0) : BKV;

        if (it + 1 < tile_cnt) {
            const int nxt_stage = cur_stage ^ 1;
            const int nxt_idx0  = tile_idx0 + BKV;
            int nxt_slot        = cur_slot + BKV;
            if (rcap >= BKV) {
                if (nxt_slot >= rcap) nxt_slot -= rcap;
            } else if (rcap > 0) {
                nxt_slot %= rcap;
            }
            issue_kv_tile(nxt_stage, nxt_idx0, nxt_slot);
            cur_tile_idx0 = nxt_idx0;
            cur_slot      = nxt_slot;
            dflash2_detail::cp_async_wait<1>();
        } else {
            dflash2_detail::cp_async_wait<0>();
        }
        __syncthreads();

        // S[16, 32] = Q[16, 128] @ K[32, 128]^T
        float s[4][4] = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const uint32_t aq = dflash2_batch_detail::smem_ptr_u32_safe(
                &sh_q[wp][rq][dflash2_detail::swz128_chunk(rq, kd * 2 + cq_h)]);
            dflash2_detail::ldmatrix_x4_bf16(a0, a1, a2, a3, aq);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                const int r_k = nt * 8 + rk;
                const uint32_t ak = dflash2_batch_detail::smem_ptr_u32_safe(
                    &sh.kv.k[cur_stage][r_k][dflash2_detail::swz128_chunk(r_k, kd * 2 + ck_h)]);
                dflash2_detail::ldmatrix_x2_bf16(b0, b1, ak);
                dflash2_detail::mma_m16n8k16_bf16(
                    s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        const bool full_valid = (tile_n == BKV) && (tile_idx0 >= min_idx_hi);
        float mt_lo = -1e30f;
        float mt_hi = -1e30f;
        if (full_valid) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] *= kScaleLog2E;
                s[nt][1] *= kScaleLog2E;
                s[nt][2] *= kScaleLog2E;
                s[nt][3] *= kScaleLog2E;
                mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tk0  = nt * 8 + t4 * 2;
                const int tk1  = tk0 + 1;
                const int idx0 = tile_idx0 + tk0;
                const int idx1 = tile_idx0 + tk1;
                const bool v0_lo = (tk0 < tile_n) && (idx0 >= min_idx_lo);
                const bool v1_lo = (tk1 < tile_n) && (idx1 >= min_idx_lo);
                const bool v0_hi = (tk0 < tile_n) && (idx0 >= min_idx_hi);
                const bool v1_hi = (tk1 < tile_n) && (idx1 >= min_idx_hi);
                s[nt][0] = v0_lo ? (s[nt][0] * kScaleLog2E) : -1e30f;
                s[nt][1] = v1_lo ? (s[nt][1] * kScaleLog2E) : -1e30f;
                s[nt][2] = v0_hi ? (s[nt][2] * kScaleLog2E) : -1e30f;
                s[nt][3] = v1_hi ? (s[nt][3] * kScaleLog2E) : -1e30f;
                mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
            }
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

        const bool any_lo = full_valid || (mt_lo > -1e29f);
        const bool any_hi = full_valid || (mt_hi > -1e29f);
        const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
        const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
        const float al_lo = any_lo ? ((l_lo > 0.0f) ? exp2f(m_lo - mn_lo) : 0.0f) : 1.0f;
        const float al_hi = any_hi ? ((l_hi > 0.0f) ? exp2f(m_hi - mn_hi) : 0.0f) : 1.0f;

        if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                o[dt][2] *= al_hi; o[dt][3] *= al_hi;
            }
        }

        float ps_lo = 0.0f, ps_hi = 0.0f;
        uint32_t pa[2][4];
        if (full_valid) {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int n0 = ks * 2;
                const int n1 = n0 + 1;
                const float p00 = exp2f(s[n0][0] - mn_lo);
                const float p01 = exp2f(s[n0][1] - mn_lo);
                const float p10 = exp2f(s[n1][0] - mn_lo);
                const float p11 = exp2f(s[n1][1] - mn_lo);
                ps_lo += (p00 + p01) + (p10 + p11);

                const float p02 = exp2f(s[n0][2] - mn_hi);
                const float p03 = exp2f(s[n0][3] - mn_hi);
                const float p12 = exp2f(s[n1][2] - mn_hi);
                const float p13 = exp2f(s[n1][3] - mn_hi);
                ps_hi += (p02 + p03) + (p12 + p13);

                pa[ks][0] = dflash2_detail::pack_f2_bf162_u32(p00, p01);
                pa[ks][1] = dflash2_detail::pack_f2_bf162_u32(p02, p03);
                pa[ks][2] = dflash2_detail::pack_f2_bf162_u32(p10, p11);
                pa[ks][3] = dflash2_detail::pack_f2_bf162_u32(p12, p13);
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int n0 = ks * 2;
                const int n1 = n0 + 1;
                const float p00 = (s[n0][0] > -1e29f) ? exp2f(s[n0][0] - mn_lo) : 0.0f;
                const float p01 = (s[n0][1] > -1e29f) ? exp2f(s[n0][1] - mn_lo) : 0.0f;
                const float p10 = (s[n1][0] > -1e29f) ? exp2f(s[n1][0] - mn_lo) : 0.0f;
                const float p11 = (s[n1][1] > -1e29f) ? exp2f(s[n1][1] - mn_lo) : 0.0f;
                ps_lo += (p00 + p01) + (p10 + p11);

                const float p02 = (s[n0][2] > -1e29f) ? exp2f(s[n0][2] - mn_hi) : 0.0f;
                const float p03 = (s[n0][3] > -1e29f) ? exp2f(s[n0][3] - mn_hi) : 0.0f;
                const float p12 = (s[n1][2] > -1e29f) ? exp2f(s[n1][2] - mn_hi) : 0.0f;
                const float p13 = (s[n1][3] > -1e29f) ? exp2f(s[n1][3] - mn_hi) : 0.0f;
                ps_hi += (p02 + p03) + (p12 + p13);

                pa[ks][0] = dflash2_detail::pack_f2_bf162_u32(p00, p01);
                pa[ks][1] = dflash2_detail::pack_f2_bf162_u32(p02, p03);
                pa[ks][2] = dflash2_detail::pack_f2_bf162_u32(p10, p11);
                pa[ks][3] = dflash2_detail::pack_f2_bf162_u32(p12, p13);
            }
        }
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        if (any_lo) {
            l_lo = l_lo * al_lo + ps_lo;
            m_lo = mn_lo;
        }
        if (any_hi) {
            l_hi = l_hi * al_hi + ps_hi;
            m_hi = mn_hi;
        }

        // O[16, 128] += P[16, 32] @ V[32, 128]
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int r_v = ks * 16 + rv;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb0, vb1;
                const uint32_t av = dflash2_batch_detail::smem_ptr_u32_safe(
                    &sh.kv.v[cur_stage][r_v][dflash2_detail::swz128_chunk(r_v, dt)]);
                dflash2_detail::ldmatrix_x2_trans_bf16(vb0, vb1, av);
                dflash2_detail::mma_m16n8k16_bf16(
                    o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                    pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
            }
        }

        if (it + 1 < tile_cnt) {
            __syncthreads();
        }
        cur_stage ^= 1;
    }

    // 4. Coalesced epilogue via aliased `sh.ep[2][16][128]`
    __syncthreads();
    dflash2_detail::pdl_trigger();
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        sh.ep[wp][g][dt * 8 + t4 * 2 + 0]     = o[dt][0];
        sh.ep[wp][g][dt * 8 + t4 * 2 + 1]     = o[dt][1];
        sh.ep[wp][g + 8][dt * 8 + t4 * 2 + 0] = o[dt][2];
        sh.ep[wp][g + 8][dt * 8 + t4 * 2 + 1] = o[dt][3];
    }
    __syncwarp();

    for (int r = 0; r < 16; ++r) {
        const int src_lane = (r & 7) * 4;
        const float m_r = __shfl_sync(0xffffffffu, (r < 8) ? m_lo : m_hi, src_lane);
        const float l_r = __shfl_sync(0xffffffffu, (r < 8) ? l_lo : l_hi, src_lane);
        const int q_idx = q_base + wp * 16 + r;
        if (q_idx >= total_q) continue;

        const int qb     = q_idx / gqa;
        const int lq     = q_idx - qb * gqa;
        const int hq     = hkv * gqa + lq;
        const int r_glob = row_start + qb;

        if constexpr (S_SPLITS == 1) {
            const float inv_l = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
            const float4 ov   = *reinterpret_cast<const float4*>(&sh.ep[wp][r][lane * 4]);
            uint2 out_raw;
            auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
            ob[0] = __floats2bfloat162_rn(ov.x * inv_l, ov.y * inv_l);
            ob[1] = __floats2bfloat162_rn(ov.z * inv_l, ov.w * inv_l);
            *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(r_glob) * Hq + hq) * D + lane * 4) = out_raw;
        } else {
            const size_t sp_idx = (static_cast<size_t>(r_glob) * Hq + hq) * S_SPLITS + split;
            if (lane == 0) {
                pm[sp_idx] = (l_r > 0.0f) ? m_r : -1e30f;
                pl[sp_idx] = l_r;
            }
            if (l_r > 0.0f) {
                *reinterpret_cast<float4*>(po + sp_idx * D + lane * 4) =
                    *reinterpret_cast<const float4*>(&sh.ep[wp][r][lane * 4]);
            }
        }
    }
}

template <int S_SPLITS>
static __global__ __launch_bounds__(128, 8)
void dflash2_batch_swa_attn_reduce_kernel(
    const float*   __restrict__ part_m, // [T_draft, Hq, S_SPLITS] (nullptr -> L2 scratch)
    const float*   __restrict__ part_l, // [T_draft, Hq, S_SPLITS]
    const float*   __restrict__ part_o, // [T_draft, Hq, S_SPLITS, 128]
    __nv_bfloat16* __restrict__ Out,    // [T_draft, Hq, 128]
    int T_draft, int Hq
) {
    static_assert(S_SPLITS <= 32, "S_SPLITS must be <= 32");
    constexpr int D = kDFlash2HeadDim;
    const int wp   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hq   = static_cast<int>(blockIdx.x) * 4 + wp;
    const int r    = static_cast<int>(blockIdx.y);
    if (hq >= Hq || r >= T_draft) return;

    const float* pm = (part_m != nullptr) ? part_m : dflash2_detail::g_dflash2_swa_part_m;
    const float* pl = (part_l != nullptr) ? part_l : dflash2_detail::g_dflash2_swa_part_l;
    const float* po = (part_o != nullptr) ? part_o : dflash2_detail::g_dflash2_swa_part_o;

    dflash2_detail::pdl_wait();

    const size_t base_ml = (static_cast<size_t>(r) * Hq + hq) * S_SPLITS;
    const size_t base_o  = base_ml * D + lane * 4;

    const float ls_lane = (lane < S_SPLITS) ? __ldg(pl + base_ml + lane) : 0.0f;
    const float ms_lane = (lane < S_SPLITS && ls_lane > 0.0f) ? __ldg(pm + base_ml + lane) : -1e30f;

    float m_max = ms_lane;
    #pragma unroll
    for (int off = (S_SPLITS >> 1); off > 0; off >>= 1) {
        m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, off));
    }
    m_max = __shfl_sync(0xffffffffu, m_max, 0);

    const float w_lane = (lane < S_SPLITS && ls_lane > 0.0f) ? exp2f(ms_lane - m_max) : 0.0f;
    float l_tot = ls_lane * w_lane;
    #pragma unroll
    for (int off = (S_SPLITS >> 1); off > 0; off >>= 1) {
        l_tot += __shfl_xor_sync(0xffffffffu, l_tot, off);
    }
    l_tot = __shfl_sync(0xffffffffu, l_tot, 0);
    const float inv_l   = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float sc_lane = w_lane * inv_l;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    #pragma unroll
    for (int s = 0; s < S_SPLITS; ++s) {
        const float sc = __shfl_sync(0xffffffffu, sc_lane, s);
        if (sc != 0.0f) {
            const float4 ov = __ldg(reinterpret_cast<const float4*>(po + base_o + static_cast<size_t>(s) * D));
            o0 = fmaf(sc, ov.x, o0);
            o1 = fmaf(sc, ov.y, o1);
            o2 = fmaf(sc, ov.z, o2);
            o3 = fmaf(sc, ov.w, o3);
        }
    }

    uint2 out_raw;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    ob[0] = __floats2bfloat162_rn(o0, o1);
    ob[1] = __floats2bfloat162_rn(o2, o3);
    dflash2_detail::pdl_trigger();
    *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(r) * Hq + hq) * D + lane * 4) = out_raw;
}

template <bool APPLY_ROPE>
inline void launch_dflash2_batch_swa_attn_varlen_t(
    const __nv_bfloat16* Q_block,
    void* const*         d_slot_kv_ptrs,
    const __nv_bfloat16* K_block,
    const __nv_bfloat16* V_block,
    __nv_bfloat16*       Out,
    const int32_t*       seq_slot_id,
    const int32_t*       seq_row_start,
    const int32_t*       seq_start_pos,
    int n_seqs, int T_draft, int max_b_per_seq,
    int Hq, int Hkv, int swa_window, int ring_cap,
    size_t layer_kv_elem_off,
    cudaStream_t stream = nullptr,
    const int32_t* seq_kv_pos_base = nullptr,
    float* part_m = nullptr,
    float* part_l = nullptr,
    float* part_o = nullptr,
    int max_splits = 0
) {
    if (n_seqs <= 0 || T_draft <= 0 || max_b_per_seq <= 0 || Hq <= 0 || Hkv <= 0 || swa_window <= 0) return;
    const int rcap     = (ring_cap > 0) ? ring_cap : swa_window;
    const int gqa      = Hq / Hkv;
    const int q_tiles  = (max_b_per_seq * gqa + 31) / 32;
    const bool use_pdl = optc_muse_dflash_pdl();

    const bool has_ext_4 = (part_m != nullptr && part_l != nullptr && part_o != nullptr && max_splits >= kDFlash2BatchSwaSplits);
    const bool has_int_4 = (T_draft <= kDFlash2MaxBlockSize && Hq <= kDFlash2AttnM3MaxHq);
    const bool use_split = (swa_window > 128) && (has_ext_4 || has_int_4);

    if (use_split) {
        float* pm = has_ext_4 ? part_m : nullptr;
        float* pl = has_ext_4 ? part_l : nullptr;
        float* po = has_ext_4 ? part_o : nullptr;
        dflash2_detail::launch_pdl(
            use_pdl, dim3(q_tiles, n_seqs * kDFlash2BatchSwaSplits, Hkv), dim3(64), 0, stream,
            dflash2_batch_swa_attn_varlen_kernel<APPLY_ROPE, kDFlash2BatchSwaSplits>,
            Q_block, d_slot_kv_ptrs, K_block, V_block, nullptr,
            pm, pl, po, seq_slot_id, seq_row_start, seq_start_pos, seq_kv_pos_base,
            n_seqs, Hq, Hkv, swa_window, rcap, layer_kv_elem_off);
        dflash2_detail::launch_pdl(
            use_pdl, dim3((Hq + 3) / 4, T_draft), dim3(128), 0, stream,
            dflash2_batch_swa_attn_reduce_kernel<kDFlash2BatchSwaSplits>,
            pm, pl, po, Out, T_draft, Hq);
    } else {
        dflash2_detail::launch_pdl(
            use_pdl, dim3(q_tiles, n_seqs, Hkv), dim3(64), 0, stream,
            dflash2_batch_swa_attn_varlen_kernel<APPLY_ROPE, 1>,
            Q_block, d_slot_kv_ptrs, K_block, V_block, Out,
            nullptr, nullptr, nullptr, seq_slot_id, seq_row_start, seq_start_pos, seq_kv_pos_base,
            n_seqs, Hq, Hkv, swa_window, rcap, layer_kv_elem_off);
    }
}

inline void launch_dflash2_batch_swa_attn_varlen(
    const __nv_bfloat16* Q_block,
    void* const*         d_slot_kv_ptrs,
    const __nv_bfloat16* K_block,
    const __nv_bfloat16* V_block,
    __nv_bfloat16*       Out,
    const int32_t*       seq_slot_id,
    const int32_t*       seq_row_start,
    const int32_t*       seq_start_pos,
    int n_seqs, int T_draft, int max_b_per_seq,
    int Hq, int Hkv, int swa_window, int ring_cap,
    size_t layer_kv_elem_off,
    bool apply_rope = true,
    cudaStream_t stream = nullptr,
    const int32_t* seq_kv_pos_base = nullptr,
    float* part_m = nullptr,
    float* part_l = nullptr,
    float* part_o = nullptr,
    int max_splits = 0
) {
    if (apply_rope) {
        launch_dflash2_batch_swa_attn_varlen_t<true>(
            Q_block, d_slot_kv_ptrs, K_block, V_block, Out,
            seq_slot_id, seq_row_start, seq_start_pos,
            n_seqs, T_draft, max_b_per_seq, Hq, Hkv, swa_window, ring_cap, layer_kv_elem_off,
            stream, seq_kv_pos_base, part_m, part_l, part_o, max_splits);
    } else {
        launch_dflash2_batch_swa_attn_varlen_t<false>(
            Q_block, d_slot_kv_ptrs, K_block, V_block, Out,
            seq_slot_id, seq_row_start, seq_start_pos,
            n_seqs, T_draft, max_b_per_seq, Hq, Hkv, swa_window, ring_cap, layer_kv_elem_off,
            stream, seq_kv_pos_base, part_m, part_l, part_o, max_splits);
    }
}

// ============================================================================
// 7. Varlen Fused `conv(side=1) + residual_add(H_res += conv) + optional RMSNorm` (`<= 64 B` SMEM!)
//    - Strictly causal within each slot's block `[seq_row_start[s] .. seq_row_start[s+1]-1]` (zero bleed).
//    - If `base_kernel == nullptr`: performs pure `H_res += X_in` + optional RMSNorm.
//    - If `compact_skip_anchors == true` (final layer!): skips `local_b == 0` anchor rows during norm write,
//      writing the `T_draft - n_seqs` draft rows contiguously into `X_norm_out[r - s - 1]`!
// ============================================================================
template <int THREADS, int K_CONV>
static __global__ __launch_bounds__(THREADS, (THREADS <= 256) ? 4 : 2)
void dflash2_batch_conv_res_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ X_in,          // [T_draft, H]
    const __nv_bfloat16* __restrict__ base_kernel,   // optional [2, K_CONV, H] (nullptr -> no conv)
    const __nv_bfloat16* __restrict__ delta,         // optional [T_draft, 2, K_CONV, G]
    __nv_bfloat16*       __restrict__ H_res,         // [T_draft, H] in-place residual
    const float*         __restrict__ norm_w,        // optional [H] FP32 (standard `w`)
    __nv_bfloat16*       __restrict__ X_norm_out,    // optional [T_draft or T_draft - n_seqs, H]
    const int32_t*       __restrict__ seq_row_start, // [n_seqs + 1]
    int n_seqs, int T_draft, int H, int conv_group_size, int side, float eps, int compact_skip_anchors
) {
    static_assert(K_CONV == 2 || K_CONV == 4, "K_CONV must be 2 or 4");
    constexpr int kWarps   = THREADS / 32;
    constexpr int kRedSpan = (kWarps <= 8) ? 4 : 8;
    const int r   = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int wp  = tid >> 5;
    const int ln  = tid & 31;
    if (r >= T_draft) return;

    dflash2_detail::pdl_wait();

    const int s       = dflash2_batch_detail::find_seq_for_row(seq_row_start, n_seqs, r);
    const int local_b = r - __ldg(seq_row_start + s);

    const bool do_conv = (base_kernel != nullptr && delta != nullptr && conv_group_size > 0);
    const bool do_norm = (norm_w != nullptr && X_norm_out != nullptr)
                      && (compact_skip_anchors == 0 || local_b > 0);
    const int norm_dst_row = (compact_skip_anchors != 0) ? (r - s - 1) : r;

    const int G = do_conv ? (H / conv_group_size) : 1;
    const bool vec8_ok = ((H & 7) == 0)
                      && (!do_conv || ((conv_group_size & 7) == 0))
                      && ((reinterpret_cast<uintptr_t>(X_in)  & 15u) == 0u)
                      && ((reinterpret_cast<uintptr_t>(H_res) & 15u) == 0u)
                      && (!do_conv || ((reinterpret_cast<uintptr_t>(base_kernel) & 15u) == 0u))
                      && (!do_norm || (((reinterpret_cast<uintptr_t>(norm_w)     & 15u) == 0u) &&
                                       ((reinterpret_cast<uintptr_t>(X_norm_out) & 15u) == 0u)));

    __nv_bfloat16* h_cur = H_res + static_cast<size_t>(r) * H;
    float ss = 0.0f;

    if (vec8_ok) {
        const int h8 = H >> 3;
        for (int blk = tid; blk < h8; blk += THREADS) {
            const int c_off = blk * 8;
            const uint4 x0_u4 = __ldg(reinterpret_cast<const uint4*>(X_in + static_cast<size_t>(r) * H + c_off));
            const uint4 hr_u4 = *reinterpret_cast<const uint4*>(h_cur + c_off);

            uint4 new_h_u4;
            auto* nhv = reinterpret_cast<__nv_bfloat162*>(&new_h_u4);
            const auto* hrv = reinterpret_cast<const __nv_bfloat162*>(&hr_u4);

            if (do_conv) {
                const int g = c_off / conv_group_size;
                const uint4 b0_u4 = __ldg(reinterpret_cast<const uint4*>(
                    base_kernel + static_cast<size_t>(side * K_CONV + 0) * H + c_off));
                const float d0 = __bfloat162float(__ldg(
                    delta + static_cast<size_t>((r * 2 + side) * K_CONV + 0) * G + g));

                float y_acc[8];
                {
                    const auto* b0v = reinterpret_cast<const __nv_bfloat162*>(&b0_u4);
                    const auto* x0v = reinterpret_cast<const __nv_bfloat162*>(&x0_u4);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 b0f = __bfloat1622float2(b0v[p]);
                        const float2 x0f = __bfloat1622float2(x0v[p]);
                        y_acc[p * 2 + 0] = (b0f.x + d0) * x0f.x;
                        y_acc[p * 2 + 1] = (b0f.y + d0) * x0f.y;
                    }
                }
                #pragma unroll
                for (int tap = 1; tap < K_CONV; ++tap) {
                    if (local_b >= tap) {
                        const uint4 bt_u4 = __ldg(reinterpret_cast<const uint4*>(
                            base_kernel + static_cast<size_t>(side * K_CONV + tap) * H + c_off));
                        const float dt = __bfloat162float(__ldg(
                            delta + static_cast<size_t>((r * 2 + side) * K_CONV + tap) * G + g));
                        const uint4 xt_u4 = __ldg(reinterpret_cast<const uint4*>(
                            X_in + static_cast<size_t>(r - tap) * H + c_off));
                        const auto* btv = reinterpret_cast<const __nv_bfloat162*>(&bt_u4);
                        const auto* xtv = reinterpret_cast<const __nv_bfloat162*>(&xt_u4);
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float2 btf = __bfloat1622float2(btv[p]);
                            const float2 xtf = __bfloat1622float2(xtv[p]);
                            y_acc[p * 2 + 0] = fmaf(btf.x + dt, xtf.x, y_acc[p * 2 + 0]);
                            y_acc[p * 2 + 1] = fmaf(btf.y + dt, xtf.y, y_acc[p * 2 + 1]);
                        }
                    }
                }
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const __nv_bfloat162 y_b2 = __floats2bfloat162_rn(y_acc[p * 2 + 0], y_acc[p * 2 + 1]);
                    const float2 yf = __bfloat1622float2(y_b2);
                    const float2 hf = __bfloat1622float2(hrv[p]);
                    const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + yf.x, hf.y + yf.y);
                    nhv[p] = nh;
                    if (do_norm) {
                        const float2 nf = __bfloat1622float2(nh);
                        ss = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, ss));
                    }
                }
            } else {
                const auto* x0v = reinterpret_cast<const __nv_bfloat162*>(&x0_u4);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 xf = __bfloat1622float2(x0v[p]);
                    const float2 hf = __bfloat1622float2(hrv[p]);
                    const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + xf.x, hf.y + xf.y);
                    nhv[p] = nh;
                    if (do_norm) {
                        const float2 nf = __bfloat1622float2(nh);
                        ss = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, ss));
                    }
                }
            }
            *reinterpret_cast<uint4*>(h_cur + c_off) = new_h_u4;
        }
    } else {
        for (int c = tid; c < H; c += THREADS) {
            float y_val;
            if (do_conv) {
                const int g = c / conv_group_size;
                const float k0 = __bfloat162float(__ldg(base_kernel + (side * K_CONV + 0) * H + c))
                               + __bfloat162float(__ldg(delta + ((r * 2 + side) * K_CONV + 0) * G + g));
                float acc = k0 * __bfloat162float(__ldg(X_in + static_cast<size_t>(r) * H + c));
                #pragma unroll
                for (int tap = 1; tap < K_CONV; ++tap) {
                    if (local_b >= tap) {
                        const float kt = __bfloat162float(__ldg(base_kernel + (side * K_CONV + tap) * H + c))
                                       + __bfloat162float(__ldg(delta + ((r * 2 + side) * K_CONV + tap) * G + g));
                        acc = fmaf(kt, __bfloat162float(__ldg(X_in + static_cast<size_t>(r - tap) * H + c)), acc);
                    }
                }
                y_val = __bfloat162float(__float2bfloat16(acc));
            } else {
                y_val = __bfloat162float(__ldg(X_in + static_cast<size_t>(r) * H + c));
            }
            const __nv_bfloat16 nh = __float2bfloat16(__bfloat162float(h_cur[c]) + y_val);
            h_cur[c] = nh;
            if (do_norm) {
                const float nf = __bfloat162float(nh);
                ss = fmaf(nf, nf, ss);
            }
        }
    }

    if (do_norm) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, off);
        }
        __shared__ alignas(16) float sh_red[kWarps]; // <= 64 B!
        if (ln == 0) sh_red[wp] = ss;
        __syncthreads();
        float tot = (ln < kWarps) ? sh_red[ln] : 0.0f;
        #pragma unroll
        for (int off = kRedSpan; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, off);
        }
        tot = __shfl_sync(0xffffffffu, tot, 0);
        const float inv = rsqrtf(tot / static_cast<float>(H) + eps);

        dflash2_detail::pdl_trigger();
        __nv_bfloat16* x_out = X_norm_out + static_cast<size_t>(norm_dst_row) * H;
        if (vec8_ok) {
            const int h8 = H >> 3;
            for (int blk = tid; blk < h8; blk += THREADS) {
                const int c_off = blk * 8;
                const uint4 hr  = *reinterpret_cast<const uint4*>(h_cur + c_off);
                const float4 wa = __ldg(reinterpret_cast<const float4*>(norm_w + c_off));
                const float4 wb = __ldg(reinterpret_cast<const float4*>(norm_w + c_off + 4));
                const auto* hv  = reinterpret_cast<const __nv_bfloat162*>(&hr);
                uint4 xr;
                auto* xv = reinterpret_cast<__nv_bfloat162*>(&xr);
                const float2 f0 = __bfloat1622float2(hv[0]);
                const float2 f1 = __bfloat1622float2(hv[1]);
                const float2 f2 = __bfloat1622float2(hv[2]);
                const float2 f3 = __bfloat1622float2(hv[3]);
                xv[0] = __floats2bfloat162_rn(f0.x * inv * wa.x, f0.y * inv * wa.y);
                xv[1] = __floats2bfloat162_rn(f1.x * inv * wa.z, f1.y * inv * wa.w);
                xv[2] = __floats2bfloat162_rn(f2.x * inv * wb.x, f2.y * inv * wb.y);
                xv[3] = __floats2bfloat162_rn(f3.x * inv * wb.z, f3.y * inv * wb.w);
                *reinterpret_cast<uint4*>(x_out + c_off) = xr;
            }
        } else {
            for (int c = tid; c < H; c += THREADS) {
                x_out[c] = __float2bfloat16(__bfloat162float(h_cur[c]) * inv * __ldg(norm_w + c));
            }
        }
    } else {
        dflash2_detail::pdl_trigger();
    }
}

template <int K_CONV>
inline void launch_dflash2_batch_conv_res_norm_bf16_t(
    const __nv_bfloat16* X_in,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta,
    __nv_bfloat16*       H_res,
    const float*         norm_w,
    __nv_bfloat16*       X_norm_out,
    const int32_t*       seq_row_start,
    int n_seqs, int T_draft, int H, int conv_group_size, int side, float eps,
    bool compact_skip_anchors = false,
    cudaStream_t stream = nullptr
) {
    static_assert(K_CONV == 2 || K_CONV == 4, "K_CONV must be 2 or 4");
    if (n_seqs <= 0 || T_draft <= 0 || H <= 0) return;
    const int skip_flag = compact_skip_anchors ? 1 : 0;
    if (H <= 4096) {
        dflash2_detail::launch_pdl(
            optc_muse_dflash_pdl(), dim3(T_draft), dim3(256), 0, stream,
            dflash2_batch_conv_res_norm_bf16_kernel<256, K_CONV>,
            X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
            seq_row_start, n_seqs, T_draft, H, conv_group_size, side, eps, skip_flag);
    } else {
        dflash2_detail::launch_pdl(
            optc_muse_dflash_pdl(), dim3(T_draft), dim3(512), 0, stream,
            dflash2_batch_conv_res_norm_bf16_kernel<512, K_CONV>,
            X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
            seq_row_start, n_seqs, T_draft, H, conv_group_size, side, eps, skip_flag);
    }
}

inline void launch_dflash2_batch_conv_res_norm_bf16(
    const __nv_bfloat16* X_in,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta,
    __nv_bfloat16*       H_res,
    const float*         norm_w,
    __nv_bfloat16*       X_norm_out,
    const int32_t*       seq_row_start,
    int n_seqs, int T_draft, int H, int conv_group_size, int side, float eps, int k_conv = 2,
    bool compact_skip_anchors = false,
    cudaStream_t stream = nullptr
) {
    if (k_conv == 4) {
        launch_dflash2_batch_conv_res_norm_bf16_t<4>(
            X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
            seq_row_start, n_seqs, T_draft, H, conv_group_size, side, eps, compact_skip_anchors, stream);
    } else {
        launch_dflash2_batch_conv_res_norm_bf16_t<2>(
            X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
            seq_row_start, n_seqs, T_draft, H, conv_group_size, side, eps, compact_skip_anchors, stream);
    }
}

// ============================================================================
// 8. Batched Selector Top-K (`TOP_K in {16, 32}`, optional `vocab_ids`) + Multi-Seq Bilinear Walk
//    - Stage 1: `2.0 KiB` static SMEM (`<= 16 KiB`), vectorized `float4` + warp bitonic merge.
//    - Stage 2: `2.125 KiB` static SMEM (`<= 16 KiB`), optional `vocab_ids` local->global remap + L2 prefetch.
//    - Walk:    `4.3 KiB` static SMEM (`<= 16 KiB`), 1 CTA per sequence in parallel (`n_seqs <= 8`).
// ============================================================================
template <int TOP_K>
static __global__ __launch_bounds__(256, 4)
void dflash2_batch_selector_topk_stage1_kernel(
    const float* __restrict__ U_logits, // [T_scored, V]
    float*       __restrict__ blk_val,  // [T_scored, kDFlash2BatchTopKBlocks, TOP_K]
    int32_t*     __restrict__ blk_idx,  // [T_scored, kDFlash2BatchTopKBlocks, TOP_K]
    int V, int K_sel
) {
    static_assert(TOP_K == 16 || TOP_K == 32, "TOP_K must be 16 or 32");
    constexpr int N_BLK = kDFlash2BatchTopKBlocks;
    const int s      = static_cast<int>(blockIdx.y);
    const int b      = static_cast<int>(blockIdx.x); // 0..N_BLK-1
    const int tid    = threadIdx.x; // 0..255
    const int wp     = tid >> 5;    // 0..7
    const int ln     = tid & 31;    // 0..31
    const int k_eff  = (K_sel > TOP_K) ? TOP_K : ((K_sel > 0) ? K_sel : 1);
    const int k_last = k_eff - 1;

    dflash2_detail::pdl_wait();

    const float* row = U_logits + static_cast<size_t>(s) * V;
    const bool vec4_ok = ((V & 3) == 0) && ((reinterpret_cast<uintptr_t>(U_logits) & 15u) == 0u);

    float   top_v    = -1e30f;
    int32_t top_i    = 0x7fffffff;
    float   thresh_v = -1e30f;
    int32_t thresh_i = 0x7fffffff;

    if (vec4_ok) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const int V4     = V >> 2;
        const int v4_beg = static_cast<int>((static_cast<int64_t>(b) * V4) / N_BLK);
        const int v4_end = static_cast<int>((static_cast<int64_t>(b + 1) * V4) / N_BLK);
        for (int base = v4_beg; base < v4_end; base += 256) {
            const int vi = base + tid;
            float4 f = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
            int32_t bi = 0x7fffffff;
            int32_t inc = 0;
            if (vi < v4_end) {
                f   = __ldg(row4 + vi);
                bi  = vi << 2;
                inc = 1;
            }
            if constexpr (TOP_K == 16) {
                dflash2_detail::warp_topk16_update_wave(top_v, top_i, thresh_v, thresh_i, f.x, bi,           ln, k_last);
                dflash2_detail::warp_topk16_update_wave(top_v, top_i, thresh_v, thresh_i, f.y, bi + inc,     ln, k_last);
                dflash2_detail::warp_topk16_update_wave(top_v, top_i, thresh_v, thresh_i, f.z, bi + 2 * inc, ln, k_last);
                dflash2_detail::warp_topk16_update_wave(top_v, top_i, thresh_v, thresh_i, f.w, bi + 3 * inc, ln, k_last);
            } else {
                dflash2_detail::warp_topk32_update_wave(top_v, top_i, thresh_v, thresh_i, f.x, bi,           ln, k_last);
                dflash2_detail::warp_topk32_update_wave(top_v, top_i, thresh_v, thresh_i, f.y, bi + inc,     ln, k_last);
                dflash2_detail::warp_topk32_update_wave(top_v, top_i, thresh_v, thresh_i, f.z, bi + 2 * inc, ln, k_last);
                dflash2_detail::warp_topk32_update_wave(top_v, top_i, thresh_v, thresh_i, f.w, bi + 3 * inc, ln, k_last);
            }
        }
    } else {
        const int v_beg = static_cast<int>((static_cast<int64_t>(b) * V) / N_BLK);
        const int v_end = static_cast<int>((static_cast<int64_t>(b + 1) * V) / N_BLK);
        for (int base = v_beg; base < v_end; base += 256) {
            const int vi = base + tid;
            const float   v = (vi < v_end) ? __ldg(row + vi) : -1e30f;
            const int32_t i = (vi < v_end) ? vi              : 0x7fffffff;
            if constexpr (TOP_K == 16) {
                dflash2_detail::warp_topk16_update_wave(top_v, top_i, thresh_v, thresh_i, v, i, ln, k_last);
            } else {
                dflash2_detail::warp_topk32_update_wave(top_v, top_i, thresh_v, thresh_i, v, i, ln, k_last);
            }
        }
    }

    __shared__ alignas(16) float   sh_v[8 * 32]; // 1,024 B
    __shared__ alignas(16) int32_t sh_i[8 * 32]; // 1,024 B (total = 2,048 B)

    sh_v[wp * 32 + ln] = (ln < TOP_K) ? top_v : -1e30f;
    sh_i[wp * 32 + ln] = (ln < TOP_K) ? top_i : 0x7fffffff;
    __syncthreads();

    if (wp < 4) {
        const int la = wp * 2;
        const int lb = la + 1;
        float   av = sh_v[la * 32 + ln];
        int32_t ai = sh_i[la * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(av, ai, sh_v[lb * 32 + ln], sh_i[lb * 32 + ln], ln);
        sh_v[wp * 32 + ln] = av;
        sh_i[wp * 32 + ln] = ai;
    }
    __syncthreads();

    if (wp == 0) {
        float   av = sh_v[0 * 32 + ln];
        int32_t ai = sh_i[0 * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(av, ai, sh_v[1 * 32 + ln], sh_i[1 * 32 + ln], ln);

        float   bv = sh_v[2 * 32 + ln];
        int32_t bi = sh_i[2 * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(bv, bi, sh_v[3 * 32 + ln], sh_i[3 * 32 + ln], ln);

        dflash2_detail::warp_merge_top32_desc(av, ai, bv, bi, ln);
        dflash2_detail::pdl_trigger();
        if (ln < TOP_K) {
            const size_t out_base = (static_cast<size_t>(s) * N_BLK + b) * TOP_K;
            blk_val[out_base + ln] = (ln < k_eff) ? av : -1e30f;
            blk_idx[out_base + ln] = (ln < k_eff) ? ai : 0x7fffffff;
        }
    } else {
        dflash2_detail::pdl_trigger();
    }
}

template <int TOP_K>
static __global__ __launch_bounds__(256, 4)
void dflash2_batch_selector_topk_stage2_kernel(
    const float*         __restrict__ blk_val,    // [T_scored, kDFlash2BatchTopKBlocks, TOP_K]
    const int32_t*       __restrict__ blk_idx,    // [T_scored, kDFlash2BatchTopKBlocks, TOP_K]
    float*               __restrict__ cand_unary, // [T_scored, K_sel]
    int32_t*             __restrict__ cand_ids,   // [T_scored, K_sel]
    int K_sel,
    const int32_t*       __restrict__ vocab_ids = nullptr,
    const __nv_bfloat16* __restrict__ succ_cb   = nullptr,
    int R = 0
) {
    static_assert(TOP_K == 16 || TOP_K == 32, "TOP_K must be 16 or 32");
    constexpr int N_BLK    = kDFlash2BatchTopKBlocks; // 64
    constexpr int kPerWarp = N_BLK / 8;               // 8
    const int s     = static_cast<int>(blockIdx.x);
    const int tid   = threadIdx.x; // 0..255
    const int wp    = tid >> 5;    // 0..7
    const int ln    = tid & 31;    // 0..31
    const int k_eff = (K_sel > TOP_K) ? TOP_K : ((K_sel > 0) ? K_sel : 1);

    dflash2_detail::pdl_wait();

    const int b0 = wp * kPerWarp;
    const size_t base0 = (static_cast<size_t>(s) * N_BLK + b0) * TOP_K;
    float   top_v = (ln < k_eff) ? __ldg(blk_val + base0 + ln) : -1e30f;
    int32_t top_i = (ln < k_eff) ? __ldg(blk_idx + base0 + ln) : 0x7fffffff;

    #pragma unroll
    for (int j = 1; j < kPerWarp; ++j) {
        const size_t bj = (static_cast<size_t>(s) * N_BLK + (b0 + j)) * TOP_K;
        const float   bv = (ln < k_eff) ? __ldg(blk_val + bj + ln) : -1e30f;
        const int32_t bi = (ln < k_eff) ? __ldg(blk_idx + bj + ln) : 0x7fffffff;
        dflash2_detail::warp_merge_top32_desc(top_v, top_i, bv, bi, ln);
    }

    __shared__ alignas(16) float   sh_v[8 * 32]; // 1,024 B
    __shared__ alignas(16) int32_t sh_i[8 * 32]; // 1,024 B
    __shared__ alignas(16) int32_t sh_gids[32];  //   128 B (total = 2,176 B)

    sh_v[wp * 32 + ln] = top_v;
    sh_i[wp * 32 + ln] = top_i;
    __syncthreads();

    if (wp < 4) {
        const int la = wp * 2;
        const int lb = la + 1;
        float   av = sh_v[la * 32 + ln];
        int32_t ai = sh_i[la * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(av, ai, sh_v[lb * 32 + ln], sh_i[lb * 32 + ln], ln);
        sh_v[wp * 32 + ln] = av;
        sh_i[wp * 32 + ln] = ai;
    }
    __syncthreads();

    if (wp == 0) {
        float   av = sh_v[0 * 32 + ln];
        int32_t ai = sh_i[0 * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(av, ai, sh_v[1 * 32 + ln], sh_i[1 * 32 + ln], ln);

        float   bv = sh_v[2 * 32 + ln];
        int32_t bi = sh_i[2 * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(bv, bi, sh_v[3 * 32 + ln], sh_i[3 * 32 + ln], ln);

        dflash2_detail::warp_merge_top32_desc(av, ai, bv, bi, ln);

        if (ln < k_eff) {
            const int32_t lid = (ai == 0x7fffffff) ? 0 : ai;
            const int32_t gid = (vocab_ids != nullptr) ? __ldg(vocab_ids + lid) : lid;
            cand_unary[static_cast<size_t>(s) * K_sel + ln] = av;
            cand_ids[static_cast<size_t>(s) * K_sel + ln]   = gid;
            sh_gids[ln] = gid;
        }
    }
    if (succ_cb != nullptr && R > 0) {
        __syncthreads();
        const int c      = tid >> 3;
        const int lane_c = tid & 7;
        if (c < k_eff) {
            const int32_t gid = sh_gids[c];
            if (gid >= 0) {
                const int row_bytes = R * 2;
                const char* row_p = reinterpret_cast<const char*>(succ_cb + static_cast<size_t>(gid) * R);
                for (int off = lane_c * 128; off < row_bytes; off += 8 * 128) {
                    dflash2_detail::prefetch_l2(row_p + off);
                }
            }
        }
    }
    dflash2_detail::pdl_trigger();
}

// Multi-sequence parallel bilinear candidate selector walk (1 CTA per sequence `s in [0..n_seqs-1]`).
// Produces greedy bilinear-selected tokens `[anchor_s, d_{s,0}, ..., d_{s,K_s-1}]` directly into
// `out_verify_toks[seq_row_start[s] .. seq_row_start[s+1]-1]`!
template <int TOP_K>
static __global__ __launch_bounds__(256, 2)
void dflash2_batch_selector_walk_kernel(
    const int32_t*       __restrict__ seq_anchor_tok, // [n_seqs]
    const int32_t*       __restrict__ seq_row_start,  // [n_seqs + 1] (verify/draft block offsets)
    const int32_t*       __restrict__ cand_ids,       // [T_scored, K_sel] (already global IDs if vocab_ids passed to stage2)
    const float*         __restrict__ cand_unary,     // [T_scored, K_sel]
    const __nv_bfloat16* __restrict__ Z_proj,         // [T_scored, R]
    const __nv_bfloat16* __restrict__ pred_cb,        // [V_global, R]
    const __nv_bfloat16* __restrict__ succ_cb,        // [V_global, R]
    int32_t*             __restrict__ out_verify_toks,// [T_draft] `[anchor_s, d_0..d_{K_s-1}]`
    int n_seqs, int K_sel, int R, int V_global, int scored_is_compacted
) {
    static_assert(TOP_K == 16 || TOP_K == 32, "TOP_K must be 16 or 32");
    constexpr int kMaxCachedR   = 1024;
    constexpr int kLanesPerCand = 256 / TOP_K; // 16 or 8
    constexpr int kCandShift    = (TOP_K == 16) ? 4 : 3;

    const int seq    = static_cast<int>(blockIdx.x);
    const int tid    = threadIdx.x; // 0..255
    const int c      = tid >> kCandShift;
    const int lane_c = tid & (kLanesPerCand - 1);
    if (seq >= n_seqs) return;

    __shared__ alignas(16) float   sh_scores[TOP_K];
    __shared__ alignas(16) int32_t sh_cids[TOP_K];
    __shared__ alignas(16) float   sh_pz[kMaxCachedR]; // 4,096 B
    __shared__ alignas(16) int32_t sh_prev_tok;

    dflash2_detail::pdl_wait();

    const int r0 = __ldg(seq_row_start + seq);
    const int r1 = __ldg(seq_row_start + seq + 1);
    const int B_s = r1 - r0;
    const int K_s = B_s - 1;
    if (tid == 0) {
        const int32_t a = __ldg(seq_anchor_tok + seq);
        sh_prev_tok = a;
        if (B_s > 0) out_verify_toks[r0] = a;
    }
    __syncthreads();

    if (K_s <= 0) {
        dflash2_detail::pdl_trigger();
        return;
    }

    const int scored_base = (scored_is_compacted != 0) ? (r0 - seq) : (r0 + 1);
    const bool use_smem_pz = (R <= kMaxCachedR);
    const bool use_vec8    = use_smem_pz && ((R & 7) == 0)
                          && ((reinterpret_cast<uintptr_t>(pred_cb) & 15u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(Z_proj)  & 15u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(succ_cb) & 15u) == 0u);
    const int r8_cnt = R >> 3;

    for (int step = 0; step < K_s; ++step) {
        const int srow = scored_base + step;
        int32_t prev_tok = sh_prev_tok;
        if (prev_tok < 0 || prev_tok >= V_global) prev_tok = 0;
        const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(prev_tok) * R;
        const __nv_bfloat16* z_row = Z_proj  + static_cast<size_t>(srow) * R;

        if (use_vec8) {
            for (int blk = tid; blk < r8_cnt; blk += 256) {
                const uint4 pr = __ldg(reinterpret_cast<const uint4*>(p_row) + blk);
                const uint4 zr = __ldg(reinterpret_cast<const uint4*>(z_row) + blk);
                const auto* pb = reinterpret_cast<const __nv_bfloat162*>(&pr);
                const auto* zb = reinterpret_cast<const __nv_bfloat162*>(&zr);
                const float2 p0 = __bfloat1622float2(pb[0]), z0 = __bfloat1622float2(zb[0]);
                const float2 p1 = __bfloat1622float2(pb[1]), z1 = __bfloat1622float2(zb[1]);
                const float2 p2 = __bfloat1622float2(pb[2]), z2 = __bfloat1622float2(zb[2]);
                const float2 p3 = __bfloat1622float2(pb[3]), z3 = __bfloat1622float2(zb[3]);
                *reinterpret_cast<float4*>(&sh_pz[blk * 8 + 0]) = make_float4(p0.x * z0.x, p0.y * z0.y, p1.x * z1.x, p1.y * z1.y);
                *reinterpret_cast<float4*>(&sh_pz[blk * 8 + 4]) = make_float4(p2.x * z2.x, p2.y * z2.y, p3.x * z3.x, p3.y * z3.y);
            }
            __syncthreads();
        } else if (use_smem_pz) {
            for (int r = tid; r < R; r += 256) {
                sh_pz[r] = __bfloat162float(__ldg(p_row + r)) * __bfloat162float(__ldg(z_row + r));
            }
            __syncthreads();
        }

        float dot = 0.0f;
        int32_t cid = 0;
        if (c < K_sel) {
            cid = __ldg(cand_ids + static_cast<size_t>(srow) * K_sel + c);
            if (cid < 0 || cid >= V_global) cid = 0;
            const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(cid) * R;
            if (use_vec8) {
                const uint4* s4 = reinterpret_cast<const uint4*>(s_row);
                for (int blk = lane_c; blk < r8_cnt; blk += kLanesPerCand) {
                    const uint4 sr   = __ldg(s4 + blk);
                    const auto* sb   = reinterpret_cast<const __nv_bfloat162*>(&sr);
                    const float4 pz0 = *reinterpret_cast<const float4*>(&sh_pz[blk * 8 + 0]);
                    const float4 pz1 = *reinterpret_cast<const float4*>(&sh_pz[blk * 8 + 4]);
                    const float2 s0  = __bfloat1622float2(sb[0]);
                    const float2 s1  = __bfloat1622float2(sb[1]);
                    const float2 s2  = __bfloat1622float2(sb[2]);
                    const float2 s3  = __bfloat1622float2(sb[3]);
                    dot = fmaf(pz0.x, s0.x, fmaf(pz0.y, s0.y, fmaf(pz0.z, s1.x, fmaf(pz0.w, s1.y, dot))));
                    dot = fmaf(pz1.x, s2.x, fmaf(pz1.y, s2.y, fmaf(pz1.z, s3.x, fmaf(pz1.w, s3.y, dot))));
                }
            } else if (use_smem_pz) {
                for (int r = lane_c; r < R; r += kLanesPerCand) {
                    dot = fmaf(sh_pz[r], __bfloat162float(__ldg(s_row + r)), dot);
                }
            } else {
                for (int r = lane_c; r < R; r += kLanesPerCand) {
                    const float pv = __bfloat162float(__ldg(p_row + r));
                    const float zv = __bfloat162float(__ldg(z_row + r));
                    const float sv = __bfloat162float(__ldg(s_row + r));
                    dot = fmaf(pv * zv, sv, dot);
                }
            }
        }
        #pragma unroll
        for (int off = (kLanesPerCand >> 1); off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        }
        if (c < K_sel && lane_c == 0) {
            sh_scores[c] = __ldg(cand_unary + static_cast<size_t>(srow) * K_sel + c) + dot;
            sh_cids[c]   = cid;
        }
        __syncthreads();

        if (tid < 32) {
            float   bv = (tid < K_sel) ? sh_scores[tid] : -1e30f;
            int32_t bi = (tid < K_sel) ? sh_cids[tid]   : 0x7fffffff;
            #pragma unroll
            for (int off = (TOP_K >> 1); off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (dflash2_detail::better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (step + 1 == K_s) {
                dflash2_detail::pdl_trigger();
            }
            if (tid == 0) {
                int32_t best_id = (bi == 0x7fffffff) ? sh_cids[0] : bi;
                if (best_id < 0 || best_id >= V_global) best_id = 0;
                sh_prev_tok = best_id;
                out_verify_toks[r0 + 1 + step] = best_id;
            }
        } else if (step + 1 == K_s) {
            dflash2_detail::pdl_trigger();
        }
        if (step + 1 < K_s) {
            __syncthreads();
        }
    }
}

template <int TOP_K>
inline void launch_dflash2_batch_selector_topk_t(
    const float*         U_logits,
    float*               blk_val_scratch,
    int32_t*             blk_idx_scratch,
    float*               cand_unary,
    int32_t*             cand_ids,
    int T_scored, int K_sel, int V,
    cudaStream_t stream = nullptr,
    const int32_t* vocab_ids = nullptr,
    const __nv_bfloat16* succ_cb_prefetch = nullptr,
    int R_prefetch = 0
) {
    static_assert(TOP_K == 16 || TOP_K == 32, "TOP_K must be 16 or 32");
    if (T_scored <= 0 || K_sel <= 0 || V <= 0) return;
    const bool use_pdl = optc_muse_dflash_pdl();
    dflash2_detail::launch_pdl(
        use_pdl, dim3(kDFlash2BatchTopKBlocks, T_scored), dim3(256), 0, stream,
        dflash2_batch_selector_topk_stage1_kernel<TOP_K>,
        U_logits, blk_val_scratch, blk_idx_scratch, V, K_sel);
    dflash2_detail::launch_pdl(
        use_pdl, dim3(T_scored), dim3(256), 0, stream,
        dflash2_batch_selector_topk_stage2_kernel<TOP_K>,
        blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids, K_sel, vocab_ids, succ_cb_prefetch, R_prefetch);
}

inline void launch_dflash2_batch_selector_topk(
    const float*         U_logits,
    float*               blk_val_scratch,
    int32_t*             blk_idx_scratch,
    float*               cand_unary,
    int32_t*             cand_ids,
    int T_scored, int K_sel, int V,
    cudaStream_t stream = nullptr,
    const int32_t* vocab_ids = nullptr,
    const __nv_bfloat16* succ_cb_prefetch = nullptr,
    int R_prefetch = 0
) {
    if (K_sel <= 16) {
        launch_dflash2_batch_selector_topk_t<16>(
            U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
            T_scored, K_sel, V, stream, vocab_ids, succ_cb_prefetch, R_prefetch);
    } else {
        launch_dflash2_batch_selector_topk_t<32>(
            U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
            T_scored, K_sel, V, stream, vocab_ids, succ_cb_prefetch, R_prefetch);
    }
}

template <int TOP_K>
inline void launch_dflash2_batch_selector_walk_t(
    const int32_t*       seq_anchor_tok,
    const int32_t*       seq_row_start,
    const int32_t*       cand_ids,
    const float*         cand_unary,
    const __nv_bfloat16* Z_proj,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    int32_t*             out_verify_toks,
    int n_seqs, int K_sel, int R, int V_global,
    bool scored_is_compacted = true,
    cudaStream_t stream = nullptr
) {
    static_assert(TOP_K == 16 || TOP_K == 32, "TOP_K must be 16 or 32");
    if (n_seqs <= 0 || K_sel <= 0 || R <= 0 || V_global <= 0) return;
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), dim3(n_seqs), dim3(256), 0, stream,
        dflash2_batch_selector_walk_kernel<TOP_K>,
        seq_anchor_tok, seq_row_start, cand_ids, cand_unary, Z_proj, pred_cb, succ_cb,
        out_verify_toks, n_seqs, K_sel, R, V_global, scored_is_compacted ? 1 : 0);
}

inline void launch_dflash2_batch_selector_walk(
    const int32_t*       seq_anchor_tok,
    const int32_t*       seq_row_start,
    const int32_t*       cand_ids,
    const float*         cand_unary,
    const __nv_bfloat16* Z_proj,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    int32_t*             out_verify_toks,
    int n_seqs, int K_sel, int R, int V_global,
    bool scored_is_compacted = true,
    cudaStream_t stream = nullptr
) {
    if (K_sel <= 16) {
        launch_dflash2_batch_selector_walk_t<16>(
            seq_anchor_tok, seq_row_start, cand_ids, cand_unary, Z_proj, pred_cb, succ_cb,
            out_verify_toks, n_seqs, K_sel, R, V_global, scored_is_compacted, stream);
    } else {
        launch_dflash2_batch_selector_walk_t<32>(
            seq_anchor_tok, seq_row_start, cand_ids, cand_unary, Z_proj, pred_cb, succ_cb,
            out_verify_toks, n_seqs, K_sel, R, V_global, scored_is_compacted, stream);
    }
}

// ============================================================================
// 9. Extract Drafted Tokens -> Verify Input `[anchor_i, d_0..d_{K_i-1}]` (0 B SMEM!)
//    Supports mixed-slot verify CSR (including `K_i == 0` non-spec slots -> `[anchor_i]`)
//    and optional `vocab_ids` local->global remap.
// ============================================================================
static __global__ __launch_bounds__(32, 1)
void dflash2_batch_extract_draft_tokens_kernel(
    const int32_t* __restrict__ seq_anchor_tok, // [n_seqs]
    const int32_t* __restrict__ seq_row_start,  // [n_seqs + 1]
    const int32_t* __restrict__ draft_toks_in,  // [T_scored] (compacted) or [T_verify] (full)
    int32_t*       __restrict__ out_verify_tok, // [T_verify]
    const int32_t* __restrict__ vocab_ids,      // optional [V_draft] local -> global remap
    int n_seqs, int T_verify, int input_is_compacted
) {
    dflash2_detail::pdl_wait();
    for (int r = threadIdx.x; r < T_verify; r += 32) {
        const int s       = dflash2_batch_detail::find_seq_for_row(seq_row_start, n_seqs, r);
        const int r0      = __ldg(seq_row_start + s);
        const int local_b = r - r0;
        int32_t tok;
        if (local_b == 0) {
            tok = __ldg(seq_anchor_tok + s);
        } else {
            const int src_idx = (input_is_compacted != 0) ? (r - s - 1) : r;
            const int32_t raw = __ldg(draft_toks_in + src_idx);
            tok = (vocab_ids != nullptr) ? __ldg(vocab_ids + raw) : raw;
        }
        out_verify_tok[r] = tok;
    }
    dflash2_detail::pdl_trigger();
}

inline void launch_dflash2_batch_extract_draft_tokens(
    const int32_t* seq_anchor_tok,
    const int32_t* seq_row_start,
    const int32_t* draft_toks_in,
    int32_t*       out_verify_tok,
    int n_seqs, int T_verify,
    bool input_is_compacted = true,
    const int32_t* vocab_ids = nullptr,
    cudaStream_t stream = nullptr
) {
    if (n_seqs <= 0 || T_verify <= 0) return;
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), dim3(1), dim3(32), 0, stream,
        dflash2_batch_extract_draft_tokens_kernel,
        seq_anchor_tok, seq_row_start, draft_toks_in, out_verify_tok, vocab_ids,
        n_seqs, T_verify, input_is_compacted ? 1 : 0);
}

} // namespace optc::kernels
