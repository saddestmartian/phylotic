#pragma once
// Cross-Layer KV Sharing (LastKV) CUDA Kernels (`kernels/qsa_lastkv.cuh`)
// Target: sm_120a Blackwell, CUDA 13.2 (0 B register spills, 0 B stack frame, 0 [R+UR])
//
// Generalized across ALL 4 Flagship Geometries (0 regression on Qwen4 <256, 64>):
//   - <D=256, ROPE_D= 64> : Qwen4 35B (Hq=16, Hkv=2) & Flash-Next 125B (Hq=24, Hkv=2)
//   - <D=128, ROPE_D=  0> : Muse 30B (13 GLOBAL_NOPE layers, Hq=32, Hkv=2, pure NoPE, kNopeD=128)
//   - <D=128, ROPE_D=128> : Optional full-RoPE D=128 variant
//   - <D=256, ROPE_D=  0> : Mistral 5 Nano 95B (8 QSA layers, Hq=16, Hkv=1 MQA, pure NoPE,
//                           dedicated per-token split KV loader matching NemoChonkRunner bit-for-bit!)
//
// Supports:
//   1. Cross-Head Dual-Subspace Adapter (`xhdual`, Hkv==2) + Bounded Gated SwiGLU Dynamic Residuals
//      (`DynQ` / `DynO` when `D - ROPE_D > 0`), matching `LastKV-Qwen4-Preview` (`10L -> 1L [L27]`, `sliding_1c`).
//   2. Per-Head Dual-Subspace Adapter (`Q_past = Q @ M_k^T`, `O_donor <- O_donor @ M_v`)
//      for pure-donor 0-byte consumer layers, Nano MQA (`Hkv=1`), and generic cross-layer KV sharing.
//   3. Dedicated Mistral 5 Nano per-token split MQA consumer attention (`LastKvNanoCacheDesc`)
//      across FP16, K8V8, unrotated K4V4, 144B NVFP4, and 64B DEFECT Mode 0.
//   4. Batched Paged-KV Consumer Attention (`c=1..64`, dummy-row NaN-isolated for CUDA-Graph buckets):
//      reads shared donor pages directly from `VmmPagedBlockPool` (`num_layers = num_donor_layers`,
//      10x smaller batch KV pool!) + O(1) per-slot `sliding_1c` sink+window own-KV ring!

#include "qsa_k4v4.cuh"
#include "qsa_nvfp4.cuh"
#include "qsa_defect_kv.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace optc::kernels::qsa_lastkv {

static constexpr int kLastKvDefaultSplits = 16;
static constexpr int kLastKvMaxSplits     = 64;
static constexpr int kLastKvMaxBlockId    = (1 << 29); // guards `blk_id << 2` against signed int32 overflow

enum class LastKvStorageKind : uint8_t {
    BF16   = 0,
    K8V8   = 1,
    K4V4   = 2,
    NVFP4  = 3,
    DEFECT = 4,
};

// Per-consumer-layer adapter descriptor (all pointers live in GPU VRAM; null when unused).
struct LastKvAdapterDesc {
    // RoPE-equivariant cross-head rotation [H_kv, H_kv, ROPE_D/2] FP32 (xhdual, when ROPE_D > 0)
    const float*         mk_rope_a = nullptr;
    const float*         mk_rope_b = nullptr;

    // Cross-head NoPE projection [H_kv, nope_d, H_kv * nope_d] BF16 (pre-permuted BMM layout, when nope_d > 0)
    // OR full per-head M_k [H_kv, D, D] BF16 (row-major [d_out, d_in] so Q_past = Q @ M_k^T) when !cross_head.
    const __nv_bfloat16* mk_nope   = nullptr;

    // Cross-head V output projection [H_kv, H_kv * D, D] BF16 (pre-permuted BMM layout)
    // OR per-head M_v [H_kv, D, D] BF16 (O_donor @ M_v) when !cross_head.
    const __nv_bfloat16* mv        = nullptr;

    // Optional rank-R gated SwiGLU dynamic residuals (xhdual, when nope_d > 0):
    //   dynq_w1: [H_q, nope_d, R] BF16, dynq_w3: [H_q, nope_d, R] BF16, dynq_w2: [H_q, R, H_kv * nope_d] BF16
    //   dyno_w1: [H_q, H_kv * D, R] BF16, dyno_wq: [H_q, nope_d, R] BF16, dyno_w2: [H_q, R, D] BF16
    const __nv_bfloat16* dynq_w1   = nullptr;
    const __nv_bfloat16* dynq_w3   = nullptr;
    const __nv_bfloat16* dynq_w2   = nullptr;
    const __nv_bfloat16* dyno_w1   = nullptr;
    const __nv_bfloat16* dyno_wq   = nullptr;
    const __nv_bfloat16* dyno_w2   = nullptr;

    // Optional per-KV-head prev-chunk blend alphas [H_kv] FP32 (used only when prev_chunk_mode != 1)
    const float*         alpha_k   = nullptr;
    const float*         alpha_v   = nullptr;

    bool cross_head = true;
    bool has_dyn    = false;
    int  dyn_rank   = 0;
    int  rope_dim   = 64;
    int  nope_dim   = 192;
};

// Zone boundary and consumer own-KV configuration for LastKV attention.
// Note: `batch_start_pos` is NEVER frozen as a host value — kernels read `pos_ids[0]`
// (or per-row `d_batch_start_pos[row]`) dynamically from device memory so captured CUDA Graphs
// stay exact across advancing decode/spec steps when `donor_after_consumer == true`.
struct LastKvZoneConfig {
    int  chunk_size           = 2048; // 0 => pure-donor mode (0 own KV)
    int  sink_tokens          = 1024; // 0 => no sink zone
    int  prev_chunk_mode      = 1;    // 0=blend, 1=sliding_1c, 2=sliding_1c_blend_1c
    bool donor_after_consumer = true; // true for layers before donor (e.g. L3..L23 with donor L27)
    int  own_cap_pages        = 0;    // 0 => pure-donor 0-byte consumer; >0 => bounded sink+ring pages
};

// Unified pointer bundle for any of the 5 Phylotic QSA/Global KV storage formats (Qwen4/Flash-Next/Muse).
struct LastKvCacheView {
    LastKvStorageKind    kind      = LastKvStorageKind::BF16;
    const __nv_bfloat16* bf16_k    = nullptr;
    const __nv_bfloat16* bf16_v    = nullptr;
    const uint32_t*      quant_kv  = nullptr;
    const float*         quant_sc  = nullptr;
    const int32_t*       page_tbl  = nullptr; // [max_pages] logical page -> physical page
    qsa_k4v4::RollingTailConstView<__half> tail{}; // optional donor Rolling FP16 Tail (tail_pages == 0 if unused)
};

// Dedicated Mistral 5 Nano (`NemoChonkRunner`) per-token split MQA (`Hkv=1, D=256`) KV descriptor.
struct LastKvNanoCacheDesc {
    LastKvStorageKind kind      = LastKvStorageKind::BF16; // BF16->FP16 f16, K8V8->i8, K4V4->u4 unrotated, NVFP4->144B, DEFECT->64B
    const void*       k_pages   = nullptr;
    const void*       v_pages   = nullptr;
    const float*      k_scales  = nullptr;
    const float*      v_scales  = nullptr;
    const int32_t*    page_tbl  = nullptr;
    int32_t           max_pages = 0;
};

// POD view over `VmmPagedBlockPool` for batched LastKV donor-read attention.
struct LastKvBatchPagedPoolDesc {
    LastKvStorageKind kind               = LastKvStorageKind::BF16;
    uint8_t*          pool_base          = nullptr;
    const int32_t*    d_block_tables     = nullptr; // [max_slots, bt_stride]
    int32_t           bt_stride          = 0;
    int32_t           max_slots          = 0;
    int32_t           num_layers         = 0;
    int32_t           donor_pool_layer   = 0;
    int32_t           page_tokens        = 512;
    uint64_t          page_stride_bytes  = 0;
    uint64_t          layer_stride_bytes = 0;
    uint64_t          sub0_offset        = 0;
    uint64_t          sub1_offset        = 0;

    __device__ __forceinline__ int32_t lookup_page(int32_t slot_id, int32_t lp) const noexcept {
        if (slot_id < 0 || (max_slots > 0 && slot_id >= max_slots) || lp < 0 || lp >= bt_stride || d_block_tables == nullptr) {
            return -1;
        }
        return __ldg(d_block_tables + static_cast<size_t>(slot_id) * static_cast<size_t>(bt_stride)
                     + static_cast<size_t>(lp));
    }

    __device__ __forceinline__ const uint8_t* page_sub0(int32_t phys_page) const noexcept {
        return pool_base
             + static_cast<size_t>(phys_page) * static_cast<size_t>(page_stride_bytes)
             + static_cast<size_t>(donor_pool_layer) * static_cast<size_t>(layer_stride_bytes)
             + static_cast<size_t>(sub0_offset);
    }

    __device__ __forceinline__ const uint8_t* page_sub1(int32_t phys_page) const noexcept {
        return pool_base
             + static_cast<size_t>(phys_page) * static_cast<size_t>(page_stride_bytes)
             + static_cast<size_t>(donor_pool_layer) * static_cast<size_t>(layer_stride_bytes)
             + static_cast<size_t>(sub1_offset);
    }
};

// Per-slot O(1) bounded `sliding_1c` own-KV ring descriptor for batched consumer layers.
struct LastKvBatchOwnRingDesc {
    LastKvStorageKind kind            = LastKvStorageKind::BF16;
    uint8_t*          sub0_base       = nullptr; // [max_slots, own_cap_pages, sub0_page_bytes]
    uint8_t*          sub1_base       = nullptr; // [max_slots, own_cap_pages, sub1_page_bytes]
    int32_t           max_slots       = 0;
    int32_t           own_cap_pages   = 0;       // 0 => pure-donor mode
    int32_t           sink_pages      = 0;
    int32_t           window_pages    = 0;
    uint64_t          sub0_page_bytes = 0;
    uint64_t          sub1_page_bytes = 0;

    __device__ __forceinline__ int32_t ring_page_index(int32_t slot_id, int32_t lp) const noexcept {
        const int32_t local_p = (lp < sink_pages)
            ? lp
            : ((window_pages > 0) ? (sink_pages + ((lp - sink_pages) % window_pages)) : 0);
        return slot_id * own_cap_pages + local_p;
    }

    __device__ __forceinline__ uint8_t* slot_page_sub0(int32_t slot_id, int32_t lp) const noexcept {
        if (sub0_base == nullptr || own_cap_pages <= 0 || slot_id < 0 || (max_slots > 0 && slot_id >= max_slots) || lp < 0) {
            return nullptr;
        }
        return sub0_base + static_cast<size_t>(ring_page_index(slot_id, lp)) * static_cast<size_t>(sub0_page_bytes);
    }

    __device__ __forceinline__ uint8_t* slot_page_sub1(int32_t slot_id, int32_t lp) const noexcept {
        if (sub1_base == nullptr || own_cap_pages <= 0 || slot_id < 0 || (max_slots > 0 && slot_id >= max_slots) || lp < 0) {
            return nullptr;
        }
        return sub1_base + static_cast<size_t>(ring_page_index(slot_id, lp)) * static_cast<size_t>(sub1_page_bytes);
    }
};

// Scratch workspace allocated ONCE only when `model_shape.lastkv.enabled == true` (0 B on standard `.jane`).
struct LastKvScratchView {
    __nv_bfloat16* q_hi0     = nullptr; // [max_T, Hq, D]
    __nv_bfloat16* q_hi1     = nullptr; // [max_T, Hq, D]
    __nv_bfloat16* qn_u      = nullptr; // [max_T, Hq, nope_d]
    float*         qn_flat   = nullptr; // [max_T, Hq, 2 * nope_d]
    __nv_bfloat16* out_own   = nullptr; // [max_T, Hq, D]
    __nv_bfloat16* out_h0    = nullptr; // [max_T, Hq, D]
    __nv_bfloat16* out_h1    = nullptr; // [max_T, Hq, D]
    float*         part_own  = nullptr; // [splits_cap, dec_T_cap, Hq, D]
    float*         part_h0   = nullptr; // [splits_cap, dec_T_cap, Hq, D]
    float*         part_h1   = nullptr; // [splits_cap, dec_T_cap, Hq, D]
    float*         part_lse  = nullptr; // [splits_cap, dec_T_cap, Hq]
    int            max_T     = 0;
    int            dec_T_cap = 0;
    int            splits_cap = 0;
};

namespace detail {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float tanh_clamped(float x) {
    const float c = fminf(fmaxf(x, -20.0f), 20.0f);
    return tanhf(c);
}

__device__ __forceinline__ float e2m1_nib_to_f32(uint32_t nib) {
    const float mag_lut = (nib & 4u)
        ? ((nib & 2u) ? ((nib & 1u) ? 6.0f : 4.0f) : ((nib & 1u) ? 3.0f : 2.0f))
        : ((nib & 2u) ? ((nib & 1u) ? 1.5f : 1.0f) : ((nib & 1u) ? 0.5f : 0.0f));
    return (nib & 8u) ? -mag_lut : mag_lut;
}

template <int N_ROT>
__device__ __forceinline__ double rope_inv_freq_f64(int pair_idx, float rope_theta) {
    if constexpr (N_ROT == 64) {
        return qsa_defect::detail::rope_inv_freq_d64_f64(pair_idx, rope_theta);
    } else if constexpr (N_ROT > 0) {
        return pow(static_cast<double>(rope_theta),
                   -2.0 * static_cast<double>(pair_idx) / static_cast<double>(N_ROT));
    } else {
        return 0.0;
    }
}

// Orthogonal H128 across all 32 lanes x 4 dims/lane (= 128 dims, ZERO SMEM, exact involution!)
__device__ __forceinline__ void wht128_warp_4(float (&v)[4], int lane, float extra_scale = 1.0f) {
    {
        const float a0 = v[0], b0 = v[1];
        const float a1 = v[2], b1 = v[3];
        v[0] = a0 + b0; v[1] = a0 - b0;
        v[2] = a1 + b1; v[3] = a1 - b1;
    }
    {
        const float a0 = v[0], b0 = v[2];
        const float a1 = v[1], b1 = v[3];
        v[0] = a0 + b0; v[2] = a0 - b0;
        v[1] = a1 + b1; v[3] = a1 - b1;
    }
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
    const float sc = 0.08838834764831845f * extra_scale; // 1 / sqrt(128)
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= sc;
}

__device__ __forceinline__ void apply_rademacher_4(float (&v)[4], int d0) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= qsa_defect::detail::rademacher_sign(d0 + i);
    }
}

// ============================================================================
// Unified Page-Local Single-Token KV Loaders (`D == 256` -> 8 dims/lane, `D == 128` -> 4 dims/lane)
// ============================================================================
template <LastKvStorageKind FMT, int D>
__device__ __forceinline__ void load_kv_page_token_vec(
    const uint8_t* sub0_page,
    const uint8_t* sub1_page,
    int tok_in_page, int hkv, int lane,
    bool load_v,
    float (&out)[D / 32]
) {
    const int blk = tok_in_page >> 2;
    const int sub = tok_in_page & 3;
    const size_t blk_in_page = static_cast<size_t>(hkv) * 128ULL + static_cast<size_t>(blk);

    if constexpr (D == 256) {
        if constexpr (FMT == LastKvStorageKind::BF16) {
            const __nv_bfloat16* base = reinterpret_cast<const __nv_bfloat16*>(load_v ? sub1_page : sub0_page)
                                      + (static_cast<size_t>(hkv) * 512ULL + static_cast<size_t>(tok_in_page)) * 256ULL
                                      + lane * 8;
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(base));
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f2 = __bfloat1622float2(bv[p]);
                out[2 * p + 0] = f2.x;
                out[2 * p + 1] = f2.y;
            }
        } else if constexpr (FMT == LastKvStorageKind::K8V8) {
            const uint32_t* bptr = reinterpret_cast<const uint32_t*>(sub0_page) + blk_in_page * 512ULL;
            const float sc = __ldg(reinterpret_cast<const float*>(sub1_page) + blk_in_page * 8ULL + (load_v ? 4 : 0) + sub);
            if (!load_v) {
                const uint32_t w0 = __ldg(bptr + sub * 64 + lane * 2 + 0);
                const uint32_t w1 = __ldg(bptr + sub * 64 + lane * 2 + 1);
                out[0] = static_cast<float>(static_cast<int8_t>((w0 >>  0) & 0xFFu)) * sc;
                out[1] = static_cast<float>(static_cast<int8_t>((w0 >>  8) & 0xFFu)) * sc;
                out[2] = static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu)) * sc;
                out[3] = static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu)) * sc;
                out[4] = static_cast<float>(static_cast<int8_t>((w1 >>  0) & 0xFFu)) * sc;
                out[5] = static_cast<float>(static_cast<int8_t>((w1 >>  8) & 0xFFu)) * sc;
                out[6] = static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu)) * sc;
                out[7] = static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu)) * sc;
            } else {
                const uint32_t* vptr = bptr + 256 + lane * 8;
                const int sh = sub * 8;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const uint32_t vw = __ldg(vptr + c);
                    out[c] = static_cast<float>(static_cast<int8_t>((vw >> sh) & 0xFFu)) * sc;
                }
            }
        } else if constexpr (FMT == LastKvStorageKind::K4V4) {
            const uint32_t* bptr = reinterpret_cast<const uint32_t*>(sub0_page) + blk_in_page * 256ULL + (load_v ? 128 : 0);
            const float sc = __ldg(reinterpret_cast<const float*>(sub1_page) + blk_in_page * 8ULL + (load_v ? 4 : 0) + sub);
            const uint32_t w = __ldg(bptr + sub * 32 + lane);
            out[0] = (static_cast<float>((w >>  0) & 0xFu) - 8.0f) * sc;
            out[2] = (static_cast<float>((w >>  4) & 0xFu) - 8.0f) * sc;
            out[4] = (static_cast<float>((w >>  8) & 0xFu) - 8.0f) * sc;
            out[6] = (static_cast<float>((w >> 12) & 0xFu) - 8.0f) * sc;
            out[1] = (static_cast<float>((w >> 16) & 0xFu) - 8.0f) * sc;
            out[3] = (static_cast<float>((w >> 20) & 0xFu) - 8.0f) * sc;
            out[5] = (static_cast<float>((w >> 24) & 0xFu) - 8.0f) * sc;
            out[7] = (static_cast<float>((w >> 28) & 0xFu) - 8.0f) * sc;
        } else if constexpr (FMT == LastKvStorageKind::NVFP4) {
            const uint32_t* bptr = reinterpret_cast<const uint32_t*>(sub0_page) + blk_in_page * 288ULL;
            const uint32_t w = __ldg(bptr + (load_v ? 128 : 0) + sub * 32 + lane);
            const int g16 = lane >> 1; // 0..15
            const uint32_t s1w = __ldg(bptr + (load_v ? 272 : 256) + sub * 4 + (g16 >> 2));
            const uint8_t s1b = static_cast<uint8_t>((s1w >> ((g16 & 3) * 8)) & 0xFFu);
            const float s2 = __ldg(reinterpret_cast<const float*>(sub1_page) + blk_in_page * 8ULL + (load_v ? 4 : 0) + sub);
            const float sc = qsa_nvfp4::detail::e4m3fn_to_f32(s1b) * s2;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t byte_v = (w >> (b * 8)) & 0xFFu;
                out[2 * b + 0] = e2m1_nib_to_f32(byte_v & 0xFu) * sc;
                out[2 * b + 1] = e2m1_nib_to_f32((byte_v >> 4) & 0xFu) * sc;
            }
        } else { // LastKvStorageKind::DEFECT (Mode 0 Zero-Cal H128*D128 LM2, 544 B/blk)
            const uint32_t* bptr = reinterpret_cast<const uint32_t*>(sub0_page) + blk_in_page * 136ULL;
            const uint32_t u16 = qsa_defect::detail::load_warp_u16_from_u32x16(
                bptr + (load_v ? 64 : 0) + sub * 16, lane);
            const uint32_t meta_w = __ldg(bptr + 128 + sub * 2 + (load_v ? 1 : 0));
            const __half2 h2 = *reinterpret_cast<const __half2*>(&meta_w);
            const float2 f2 = __half22float2(h2);
            const float sc = (lane < 16) ? f2.x : f2.y;
            qsa_defect::detail::unpack8_lm2(u16, sc, out);
        }
    } else { // D == 128 (Muse 30B exact paged KV layouts!)
        if constexpr (FMT == LastKvStorageKind::BF16) {
            const __nv_bfloat16* base = reinterpret_cast<const __nv_bfloat16*>(load_v ? sub1_page : sub0_page)
                                      + (static_cast<size_t>(hkv) * 512ULL + static_cast<size_t>(tok_in_page)) * 128ULL
                                      + lane * 4;
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base));
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(bv[0]);
            const float2 f1 = __bfloat1622float2(bv[1]);
            out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        } else if constexpr (FMT == LastKvStorageKind::K8V8) {
            const uint32_t* bptr = reinterpret_cast<const uint32_t*>(sub0_page) + blk_in_page * 256ULL;
            const float sc = __ldg(reinterpret_cast<const float*>(sub1_page) + blk_in_page * 8ULL + (load_v ? 4 : 0) + sub);
            if (!load_v) {
                const uint32_t w = __ldg(bptr + sub * 32 + lane);
                out[0] = static_cast<float>(static_cast<int8_t>((w >>  0) & 0xFFu)) * sc;
                out[1] = static_cast<float>(static_cast<int8_t>((w >>  8) & 0xFFu)) * sc;
                out[2] = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * sc;
                out[3] = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * sc;
            } else {
                const uint32_t* vptr = bptr + 128 + lane * 4;
                const int sh = sub * 8;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t vw = __ldg(vptr + c);
                    out[c] = static_cast<float>(static_cast<int8_t>((vw >> sh) & 0xFFu)) * sc;
                }
            }
        } else if constexpr (FMT == LastKvStorageKind::K4V4) {
            const uint16_t* blk_u16 = reinterpret_cast<const uint16_t*>(
                reinterpret_cast<const uint32_t*>(sub0_page) + blk_in_page * 128ULL);
            const float sc = __ldg(reinterpret_cast<const float*>(sub1_page) + blk_in_page * 8ULL + (load_v ? 4 : 0) + sub);
            const uint32_t u16 = static_cast<uint32_t>(__ldg(blk_u16 + (load_v ? 128 : 0) + sub * 32 + lane));
            out[0] = (static_cast<float>((u16 >>  0) & 0xFu) - 8.0f) * sc;
            out[1] = (static_cast<float>((u16 >>  4) & 0xFu) - 8.0f) * sc;
            out[2] = (static_cast<float>((u16 >>  8) & 0xFu) - 8.0f) * sc;
            out[3] = (static_cast<float>((u16 >> 12) & 0xFu) - 8.0f) * sc;
        } else if constexpr (FMT == LastKvStorageKind::NVFP4) {
            const uint16_t* blk_u16 = reinterpret_cast<const uint16_t*>(
                reinterpret_cast<const uint32_t*>(sub0_page) + blk_in_page * 128ULL);
            const uint32_t u16 = static_cast<uint32_t>(__ldg(blk_u16 + (load_v ? 128 : 0) + sub * 32 + lane));
            const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(
                reinterpret_cast<const float*>(sub1_page) + blk_in_page * 16ULL);
            const uint8_t s1b = __ldg(sc_bytes + (load_v ? 32 : 0) + sub * 8 + (lane >> 2));
            const float sc = qsa_nvfp4::detail::e4m3fn_to_f32(s1b);
            out[0] = e2m1_nib_to_f32((u16 >>  0) & 0xFu) * sc;
            out[1] = e2m1_nib_to_f32((u16 >>  4) & 0xFu) * sc;
            out[2] = e2m1_nib_to_f32((u16 >>  8) & 0xFu) * sc;
            out[3] = e2m1_nib_to_f32((u16 >> 12) & 0xFu) * sc;
        } else { // LastKvStorageKind::DEFECT (Mode 0 Zero-Cal H128*D128 LM2, 272 B/blk = 68 u32)
            const uint32_t* bptr = reinterpret_cast<const uint32_t*>(sub0_page) + blk_in_page * 68ULL;
            const uint32_t w = __ldg(bptr + (load_v ? 32 : 0) + sub * 8 + (lane >> 2));
            const uint32_t u8 = (w >> ((lane & 3) * 8)) & 0xFFu;
            const uint32_t meta_w = __ldg(bptr + 64 + sub);
            const __half2 h2 = *reinterpret_cast<const __half2*>(&meta_w);
            const float2 f2 = __half22float2(h2);
            const float sc = load_v ? f2.y : f2.x;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                out[c] = qsa_defect::detail::decode_lm2_1((u8 >> (2 * c)) & 3u) * sc;
            }
        }
    }
}

// ============================================================================
// Dedicated Mistral 5 Nano (`NemoChonkRunner`) Per-Token Split MQA Loader (`Hkv=1, D=256`)
// Matches `kernels/nemochonk_ops.cuh::nope_mqa_kv_scatter*` bit-for-bit across all 5 formats!
// ============================================================================
template <LastKvStorageKind FMT>
__device__ __forceinline__ void load_nano_mqa_token_vec8(
    const LastKvNanoCacheDesc& cv,
    int phys_page, int tok_in_page, int lane,
    bool load_v,
    float (&out)[8]
) {
    const size_t tok_idx = static_cast<size_t>(phys_page) * 512ULL + static_cast<size_t>(tok_in_page);
    const void*  pages   = load_v ? cv.v_pages : cv.k_pages;
    const float* scales  = load_v ? cv.v_scales : cv.k_scales;

    if constexpr (FMT == LastKvStorageKind::BF16) {
        // NemoChonkRunner stores uncompressed MQA KV as FP16 (`__half[P, 512, 256]`)
        const __half* base = reinterpret_cast<const __half*>(pages) + tok_idx * 256ULL + lane * 8;
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(base));
        const auto* hv = reinterpret_cast<const __half2*>(&raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f2 = __half22float2(hv[p]);
            out[2 * p + 0] = f2.x;
            out[2 * p + 1] = f2.y;
        }
    } else if constexpr (FMT == LastKvStorageKind::K8V8) {
        // NemoChonkRunner K8V8: `int8_t[P, 512, 256]` + per-token `float[P, 512]`
        const uint32_t* base = reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const int8_t*>(pages) + tok_idx * 256ULL) + lane * 2;
        const uint32_t w0 = __ldg(base + 0);
        const uint32_t w1 = __ldg(base + 1);
        const float sc = __ldg(scales + tok_idx);
        out[0] = static_cast<float>(static_cast<int8_t>((w0 >>  0) & 0xFFu)) * sc;
        out[1] = static_cast<float>(static_cast<int8_t>((w0 >>  8) & 0xFFu)) * sc;
        out[2] = static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu)) * sc;
        out[3] = static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu)) * sc;
        out[4] = static_cast<float>(static_cast<int8_t>((w1 >>  0) & 0xFFu)) * sc;
        out[5] = static_cast<float>(static_cast<int8_t>((w1 >>  8) & 0xFFu)) * sc;
        out[6] = static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu)) * sc;
        out[7] = static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu)) * sc;
    } else if constexpr (FMT == LastKvStorageKind::K4V4) {
        // NemoChonkRunner K4V4: UNROTATED offset-8 INT4, `uint8_t[P, 512, 128]` (2 nibbles/byte) + `float[P, 512]`
        const uint32_t* base = reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint8_t*>(pages) + tok_idx * 128ULL);
        const uint32_t w = __ldg(base + lane);
        const float sc = __ldg(scales + tok_idx);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t bv = (w >> (b * 8)) & 0xFFu;
            out[2 * b + 0] = (static_cast<float>(bv & 0xFu) - 8.0f) * sc;
            out[2 * b + 1] = (static_cast<float>((bv >> 4) & 0xFu) - 8.0f) * sc;
        }
    } else if constexpr (FMT == LastKvStorageKind::NVFP4) {
        // NemoChonkRunner NVFP4: `uint8_t[P, 512, 144]` (128B E2M1 + 16B E4M3FN) + `float[P, 512]`
        const uint8_t* tok_ptr = reinterpret_cast<const uint8_t*>(pages) + tok_idx * 144ULL;
        const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(tok_ptr) + lane);
        const uint8_t s1b = __ldg(tok_ptr + 128 + (lane >> 1));
        const float s2 = __ldg(scales + tok_idx);
        const float sc = qsa_nvfp4::detail::e4m3fn_to_f32(s1b) * s2;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t bv = (w >> (b * 8)) & 0xFFu;
            out[2 * b + 0] = e2m1_nib_to_f32(bv & 0xFu) * sc;
            out[2 * b + 1] = e2m1_nib_to_f32((bv >> 4) & 0xFu) * sc;
        }
    } else { // LastKvStorageKind::DEFECT (NemoChonkRunner Mode 0 Zero-Cal H128*D128 LM2)
        // `uint8_t[P, 512, 64]` (16 u32/tok) + `uint32_t __half2[P, 512]` half-scales
        const uint32_t* tok_u32 = reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint8_t*>(pages) + tok_idx * 64ULL);
        const uint32_t u16 = qsa_defect::detail::load_warp_u16_from_u32x16(tok_u32, lane);
        const uint32_t sc_w = __ldg(reinterpret_cast<const uint32_t*>(scales) + tok_idx);
        const __half2 h2 = *reinterpret_cast<const __half2*>(&sc_w);
        const float2 f2 = __half22float2(h2);
        const float sc = (lane < 16) ? f2.x : f2.y;
        qsa_defect::detail::unpack8_lm2(u16, sc, out);
    }
}

template <LastKvStorageKind FMT>
__device__ __forceinline__ void transform_to_nano_kv_space(float (&v)[8], int lane) {
    // Nano K4V4 is unrotated; ONLY DEFECT Mode 0 uses H128*D128 rotation!
    if constexpr (FMT == LastKvStorageKind::DEFECT) {
        qsa_defect::detail::apply_rademacher_8(v, lane * 8);
        qsa_defect::detail::wht128_half_warp_8(v, lane, 1.0f);
    }
}

template <LastKvStorageKind FMT>
__device__ __forceinline__ void transform_from_nano_kv_space(float (&v)[8], int lane) {
    if constexpr (FMT == LastKvStorageKind::DEFECT) {
        qsa_defect::detail::wht128_half_warp_8(v, lane, 1.0f);
        qsa_defect::detail::apply_rademacher_8(v, lane * 8);
    }
}

template <LastKvStorageKind FMT, int D>
__device__ __forceinline__ void load_kv_token_vec(
    const LastKvCacheView& cv,
    int phys_page, int tok_in_page, int hkv, int Hkv, int lane,
    bool load_v,
    float (&out)[D / 32]
) {
    const uint8_t* sub0_page = nullptr;
    const uint8_t* sub1_page = nullptr;
    if constexpr (FMT == LastKvStorageKind::BF16) {
        const size_t p_elems = static_cast<size_t>(phys_page) * Hkv * 512ULL * D;
        sub0_page = reinterpret_cast<const uint8_t*>(cv.bf16_k + p_elems);
        sub1_page = reinterpret_cast<const uint8_t*>(cv.bf16_v + p_elems);
    } else if constexpr (FMT == LastKvStorageKind::K8V8) {
        constexpr size_t kBlkU32 = (D == 128) ? 256ULL : 512ULL;
        sub0_page = reinterpret_cast<const uint8_t*>(cv.quant_kv + static_cast<size_t>(phys_page) * Hkv * 128ULL * kBlkU32);
        sub1_page = reinterpret_cast<const uint8_t*>(cv.quant_sc + static_cast<size_t>(phys_page) * Hkv * 128ULL * 8ULL);
    } else if constexpr (FMT == LastKvStorageKind::K4V4) {
        constexpr size_t kBlkU32 = (D == 128) ? 128ULL : 256ULL;
        sub0_page = reinterpret_cast<const uint8_t*>(cv.quant_kv + static_cast<size_t>(phys_page) * Hkv * 128ULL * kBlkU32);
        sub1_page = reinterpret_cast<const uint8_t*>(cv.quant_sc + static_cast<size_t>(phys_page) * Hkv * 128ULL * 8ULL);
    } else if constexpr (FMT == LastKvStorageKind::NVFP4) {
        constexpr size_t kBlkU32 = (D == 128) ? 128ULL : 288ULL;
        constexpr size_t kScF32  = (D == 128) ? 16ULL  : 8ULL;
        sub0_page = reinterpret_cast<const uint8_t*>(cv.quant_kv + static_cast<size_t>(phys_page) * Hkv * 128ULL * kBlkU32);
        sub1_page = reinterpret_cast<const uint8_t*>(cv.quant_sc + static_cast<size_t>(phys_page) * Hkv * 128ULL * kScF32);
    } else {
        constexpr size_t kBlkU32 = (D == 128) ? 68ULL : 136ULL;
        sub0_page = reinterpret_cast<const uint8_t*>(cv.quant_kv + static_cast<size_t>(phys_page) * Hkv * 128ULL * kBlkU32);
        sub1_page = nullptr;
    }
    load_kv_page_token_vec<FMT, D>(sub0_page, sub1_page, tok_in_page, hkv, lane, load_v, out);
}

// Optional donor Rolling FP16 Tail lookup (transforms into FMT's native dot-product space if hit).
template <LastKvStorageKind FMT, int D>
__device__ __forceinline__ bool try_load_tail_token_vec(
    const LastKvCacheView& cv,
    int logical_page, int tok_in_page, int hkv, int Hkv, int lane,
    bool load_v,
    float (&out)[D / 32]
) {
    if constexpr (FMT == LastKvStorageKind::BF16 || FMT == LastKvStorageKind::K8V8) {
        return false;
    } else {
        if (cv.tail.tail_pages <= 0 || cv.tail.tail_page_ids == nullptr) return false;
        const int slot = logical_page & (cv.tail.tail_pages - 1);
        if (__ldg(cv.tail.tail_page_ids + slot) != logical_page) return false;
        const __half* base = (load_v ? cv.tail.V_tail : cv.tail.K_tail)
                           + ((static_cast<size_t>(slot) * Hkv + static_cast<size_t>(hkv)) * 512ULL
                              + static_cast<size_t>(tok_in_page)) * static_cast<size_t>(D)
                           + lane * (D / 32);
        if constexpr (D == 256) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(base));
            const auto* hv = reinterpret_cast<const __half2*>(&raw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f2 = __half22float2(hv[p]);
                out[2 * p + 0] = f2.x;
                out[2 * p + 1] = f2.y;
            }
            if constexpr (FMT == LastKvStorageKind::K4V4) {
                qsa_k4v4_detail::wht256_warp_8(out, lane, 1.0f);
            } else if constexpr (FMT == LastKvStorageKind::DEFECT) {
                qsa_defect::detail::apply_rademacher_8(out, lane * 8);
                qsa_defect::detail::wht128_half_warp_8(out, lane, 1.0f);
            }
        } else {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base));
            const auto* hv = reinterpret_cast<const __half2*>(&raw);
            const float2 f0 = __half22float2(hv[0]);
            const float2 f1 = __half22float2(hv[1]);
            out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
            if constexpr (FMT == LastKvStorageKind::K4V4) {
                wht128_warp_4(out, lane, 1.0f);
            } else if constexpr (FMT == LastKvStorageKind::DEFECT) {
                apply_rademacher_4(out, lane * 4);
                wht128_warp_4(out, lane, 1.0f);
            }
        }
        return true;
    }
}

template <LastKvStorageKind FMT, int D>
__device__ __forceinline__ void load_kv_token_with_tail_vec(
    const LastKvCacheView& cv,
    int logical_page, int tok_in_page, int hkv, int Hkv, int lane,
    bool load_v,
    float (&out)[D / 32]
) {
    if (try_load_tail_token_vec<FMT, D>(cv, logical_page, tok_in_page, hkv, Hkv, lane, load_v, out)) {
        return;
    }
    const int phys_page = __ldg(cv.page_tbl + logical_page);
    load_kv_token_vec<FMT, D>(cv, phys_page, tok_in_page, hkv, Hkv, lane, load_v, out);
}

template <LastKvStorageKind FMT, int D>
__device__ __forceinline__ void transform_to_kv_space(float (&v)[D / 32], int lane) {
    if constexpr (D == 256) {
        if constexpr (FMT == LastKvStorageKind::K4V4) {
            qsa_k4v4_detail::wht256_warp_8(v, lane, 1.0f);
        } else if constexpr (FMT == LastKvStorageKind::DEFECT) {
            qsa_defect::detail::apply_rademacher_8(v, lane * 8);
            qsa_defect::detail::wht128_half_warp_8(v, lane, 1.0f);
        }
    } else {
        if constexpr (FMT == LastKvStorageKind::K4V4) {
            wht128_warp_4(v, lane, 1.0f);
        } else if constexpr (FMT == LastKvStorageKind::DEFECT) {
            apply_rademacher_4(v, lane * 4);
            wht128_warp_4(v, lane, 1.0f);
        }
    }
}

template <LastKvStorageKind FMT, int D>
__device__ __forceinline__ void transform_from_kv_space(float (&v)[D / 32], int lane) {
    if constexpr (D == 256) {
        if constexpr (FMT == LastKvStorageKind::K4V4) {
            qsa_k4v4_detail::wht256_warp_8(v, lane, 1.0f);
        } else if constexpr (FMT == LastKvStorageKind::DEFECT) {
            qsa_defect::detail::wht128_half_warp_8(v, lane, 1.0f);
            qsa_defect::detail::apply_rademacher_8(v, lane * 8);
        }
    } else {
        if constexpr (FMT == LastKvStorageKind::K4V4) {
            wht128_warp_4(v, lane, 1.0f);
        } else if constexpr (FMT == LastKvStorageKind::DEFECT) {
            wht128_warp_4(v, lane, 1.0f);
            apply_rademacher_4(v, lane * 4);
        }
    }
}

template <int D>
struct PackedBf16Vec;

template <>
struct PackedBf16Vec<256> {
    using Storage = uint4;
    __device__ __forceinline__ static Storage zero() { return make_uint4(0, 0, 0, 0); }
    __device__ __forceinline__ static Storage load(const __nv_bfloat16* p) {
        return __ldg(reinterpret_cast<const uint4*>(p));
    }
    __device__ __forceinline__ static void store(__nv_bfloat16* p, const Storage& s) {
        *reinterpret_cast<uint4*>(p) = s;
    }
    __device__ __forceinline__ static void pack(const float (&v)[8], Storage& dst) {
        auto* b = reinterpret_cast<__nv_bfloat162*>(&dst);
        #pragma unroll
        for (int p = 0; p < 4; ++p) b[p] = __floats2bfloat162_rn(v[2 * p + 0], v[2 * p + 1]);
    }
    __device__ __forceinline__ static void unpack(const Storage& src, float (&v)[8]) {
        const auto* b = reinterpret_cast<const __nv_bfloat162*>(&src);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f2 = __bfloat1622float2(b[p]);
            v[2 * p + 0] = f2.x;
            v[2 * p + 1] = f2.y;
        }
    }
    __device__ __forceinline__ static float dot_warp(const Storage& q_s, const float (&kv)[8]) {
        const auto* b = reinterpret_cast<const __nv_bfloat162*>(&q_s);
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 qf = __bfloat1622float2(b[p]);
            s = fmaf(qf.x, kv[2 * p + 0], s);
            s = fmaf(qf.y, kv[2 * p + 1], s);
        }
        return warp_reduce_sum(s);
    }
};

template <>
struct PackedBf16Vec<128> {
    using Storage = uint2;
    __device__ __forceinline__ static Storage zero() { return make_uint2(0, 0); }
    __device__ __forceinline__ static Storage load(const __nv_bfloat16* p) {
        return __ldg(reinterpret_cast<const uint2*>(p));
    }
    __device__ __forceinline__ static void store(__nv_bfloat16* p, const Storage& s) {
        *reinterpret_cast<uint2*>(p) = s;
    }
    __device__ __forceinline__ static void pack(const float (&v)[4], Storage& dst) {
        auto* b = reinterpret_cast<__nv_bfloat162*>(&dst);
        b[0] = __floats2bfloat162_rn(v[0], v[1]);
        b[1] = __floats2bfloat162_rn(v[2], v[3]);
    }
    __device__ __forceinline__ static void unpack(const Storage& src, float (&v)[4]) {
        const auto* b = reinterpret_cast<const __nv_bfloat162*>(&src);
        const float2 f0 = __bfloat1622float2(b[0]);
        const float2 f1 = __bfloat1622float2(b[1]);
        v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    }
    __device__ __forceinline__ static float dot_warp(const Storage& q_s, const float (&kv)[4]) {
        const auto* b = reinterpret_cast<const __nv_bfloat162*>(&q_s);
        const float2 q0 = __bfloat1622float2(b[0]);
        const float2 q1 = __bfloat1622float2(b[1]);
        float s = fmaf(q0.x, kv[0], fmaf(q0.y, kv[1], fmaf(q1.x, kv[2], q1.y * kv[3])));
        return warp_reduce_sum(s);
    }
};

} // namespace detail

// ============================================================================
// 1. Q-Only RMSNorm + Optional RoPE for Pure-Donor 0-Byte Consumer Layers
//    Supports ALL 4 flagship geometries:
//      - <256,  64>: Qwen4 & Flash-Next (Partial IMRoPE(64))
//      - <128,   0>: Muse 30B GLOBAL_NOPE (scaleless q_gamma==nullptr, pure NoPE — RoPE compiled out!)
//      - <128, 128>: Optional full-RoPE D=128 variant
//      - <256,   0>: Nano 95B (ungated q_row_stride=Hq*D, pure NoPE — RoPE compiled out!)
// ============================================================================
template <int D = 256, int N_ROT = 64>
__global__ void __launch_bounds__(D, 4) qsa_q_only_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ QG_in, // [T, row_stride]
    __nv_bfloat16* __restrict__ Q_out,       // [T, Hq, D]
    const float* __restrict__ q_gamma,       // [D] or nullptr (scaleless RMSNorm for Muse)
    const int32_t* __restrict__ pos_ids,     // [T] (unused when N_ROT == 0)
    int T, int Hq, float rope_theta = 10000000.0f, float eps = 1e-6f,
    int q_row_stride = 0                     // 0 => 2*Hq*D (gated); pass Hq*D for ungated (Nano)
) {
    constexpr int kWarps = D / 32;
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= T || h >= Hq) return;
    const int tid = threadIdx.x;
    const int stride = (q_row_stride > 0) ? q_row_stride : (2 * Hq * D);
    const __nv_bfloat16* src = QG_in + static_cast<size_t>(t) * stride + h * D;

    __shared__ float sh_v[D];
    __shared__ float sh_r[kWarps];
    const float x = __bfloat162float(src[tid]);
    float ss = detail::warp_reduce_sum(x * x);
    if ((tid & 31) == 0) sh_r[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float tot = (tid < kWarps) ? sh_r[tid] : 0.0f;
        tot = detail::warp_reduce_sum(tot);
        if (tid == 0) sh_r[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float g_w = (q_gamma != nullptr) ? q_gamma[tid] : 1.0f;
    const float normed = x * sh_r[0] * g_w;

    float out_v = normed;
    if constexpr (N_ROT > 0) {
        sh_v[tid] = normed;
        __syncthreads();
        if (tid < N_ROT) {
            constexpr int kHalf = N_ROT >> 1;
            const int pos = pos_ids[t];
            const int pi = (tid < kHalf) ? tid : (tid - kHalf);
            const double inv_f = detail::rope_inv_freq_f64<N_ROT>(pi, rope_theta);
            float sn, cs;
            qsa_defect::detail::rope_sincos_2m_safe(pos, inv_f, sn, cs);
            const float x0 = sh_v[pi];
            const float x1 = sh_v[pi + kHalf];
            out_v = (tid < kHalf) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
        }
    }
    Q_out[(static_cast<size_t>(t) * Hq + h) * D + tid] = __float2bfloat16(out_v);
}

// ============================================================================
// 2A. Cross-Head Dual-Q Linear Projection + NoPE RMSNorm (`xhdual`, Hkv == 2)
//     Supports ALL 4 geometry tuples:
//       - <256,  64>: kNopeD=192 (384 = 3x128), kHalfR=32  (Qwen4 & Flash-Next)
//       - <128,   0>: kNopeD=128 (256 = 2x128), kHalfR= 0  (Muse GLOBAL_NOPE!)
//       - <128, 128>: kNopeD=  0 (pure RoPE),   kHalfR=64  (Optional full-RoPE)
//       - <256,   0>: kNopeD=256 (512 = 4x128), kHalfR= 0  (NoPE D=256)
//     Dummy-row NaN-isolated when `d_row_to_slot != nullptr && d_row_to_slot[t] < 0`!
// ============================================================================
template <int D = 256, int ROPE_D = 64>
__global__ void __launch_bounds__(128, 4) lastkv_xhdual_q_linear_kernel(
    const __nv_bfloat16* __restrict__ Q_raw,     // [T, Hq, D]
    const float* __restrict__ mk_rope_a,         // [2, 2, ROPE_D/2] (unused if ROPE_D == 0)
    const float* __restrict__ mk_rope_b,         // [2, 2, ROPE_D/2]
    const __nv_bfloat16* __restrict__ mk_nope,   // [2, kNopeD, 2*kNopeD] (unused if kNopeD == 0)
    __nv_bfloat16* __restrict__ QN_u,            // [T, Hq, kNopeD]
    float* __restrict__ QN_flat,                 // [T, Hq, 2*kNopeD]
    __nv_bfloat16* __restrict__ Q_hi0,           // [T, Hq, D]
    __nv_bfloat16* __restrict__ Q_hi1,           // [T, Hq, D]
    int T, int Hq, bool write_qn_flat_only,
    const int32_t* __restrict__ d_row_to_slot = nullptr
) {
    constexpr int kHalfR = ROPE_D / 2;
    constexpr int kNopeD = D - ROPE_D;
    const int row = blockIdx.x;
    if (row >= T * Hq) return;
    const int t   = row / Hq;
    const int hq  = row % Hq;
    const int g   = Hq / 2;
    const int o_kv = hq / g;
    const int tid = threadIdx.x; // 0..127

    // Dummy-row NaN/Inf isolation: write exact zero without reading Q_raw!
    if (d_row_to_slot != nullptr && d_row_to_slot[t] < 0) {
        if constexpr (kNopeD > 0) {
            if (QN_u != nullptr) {
                __nv_bfloat16* qnu_row = QN_u + static_cast<size_t>(row) * kNopeD;
                for (int i = tid; i < kNopeD; i += 128) qnu_row[i] = __float2bfloat16(0.0f);
            }
            if (write_qn_flat_only && QN_flat != nullptr) {
                float* qnf = QN_flat + static_cast<size_t>(row) * (2 * kNopeD);
                qnf[tid]       = 0.0f;
                qnf[tid + 128] = 0.0f;
                if constexpr (kNopeD >= 192) qnf[tid + 256] = 0.0f;
                if constexpr (kNopeD == 256) qnf[tid + 384] = 0.0f;
                return;
            }
        }
        __nv_bfloat16* hi0 = Q_hi0 + static_cast<size_t>(row) * D;
        __nv_bfloat16* hi1 = Q_hi1 + static_cast<size_t>(row) * D;
        hi0[tid] = __float2bfloat16(0.0f);
        hi1[tid] = __float2bfloat16(0.0f);
        if constexpr (D == 256) {
            hi0[tid + 128] = __float2bfloat16(0.0f);
            hi1[tid + 128] = __float2bfloat16(0.0f);
        }
        return;
    }

    const __nv_bfloat16* q_row = Q_raw + static_cast<size_t>(row) * D;

    if constexpr (kNopeD == 0) {
        // Optional full-RoPE <128, 128>: pure cross-head complex RoPE rotation, zero SMEM!
        __nv_bfloat16* hi0 = Q_hi0 + static_cast<size_t>(row) * D;
        __nv_bfloat16* hi1 = Q_hi1 + static_cast<size_t>(row) * D;
        if (tid < kHalfR) {
            const float q0 = __bfloat162float(q_row[tid]);
            const float q1 = __bfloat162float(q_row[kHalfR + tid]);
            const float a0 = mk_rope_a[(0 * 2 + o_kv) * kHalfR + tid];
            const float b0 = mk_rope_b[(0 * 2 + o_kv) * kHalfR + tid];
            const float a1 = mk_rope_a[(1 * 2 + o_kv) * kHalfR + tid];
            const float b1 = mk_rope_b[(1 * 2 + o_kv) * kHalfR + tid];
            hi0[tid]          = __float2bfloat16(a0 * q0 + b0 * q1);
            hi0[kHalfR + tid] = __float2bfloat16(-b0 * q0 + a0 * q1);
            hi1[tid]          = __float2bfloat16(a1 * q0 + b1 * q1);
            hi1[kHalfR + tid] = __float2bfloat16(-b1 * q0 + a1 * q1);
        }
        return;
    } else {
        static_assert(kNopeD == 128 || kNopeD == 192 || kNopeD == 256, "Unsupported xhdual kNopeD");
        __shared__ float sh_qn[kNopeD];
        __shared__ float sh_red[4];

        float ss = 0.0f;
        for (int i = tid; i < kNopeD; i += 128) {
            const float v = __bfloat162float(q_row[ROPE_D + i]);
            sh_qn[i] = v;
            ss = fmaf(v, v, ss);
        }
        ss = detail::warp_reduce_sum(ss);
        if ((tid & 31) == 0) sh_red[tid >> 5] = ss;
        __syncthreads();
        if (tid < 32) {
            float tot = (tid < 4) ? sh_red[tid] : 0.0f;
            tot = detail::warp_reduce_sum(tot);
            if (tid == 0) sh_red[0] = rsqrtf(tot / static_cast<float>(kNopeD) + 1e-6f);
        }
        __syncthreads();

        const float inv_rms = sh_red[0];
        if (QN_u != nullptr) {
            __nv_bfloat16* qnu_row = QN_u + static_cast<size_t>(row) * kNopeD;
            for (int i = tid; i < kNopeD; i += 128) {
                qnu_row[i] = __float2bfloat16(sh_qn[i] * inv_rms);
            }
        }

        // Fixed scalar accumulators per 128-wide output stripe -> guaranteed 0 [R+UR] and 0 spills!
        //   kNopeD == 128 => 256 outputs = 2 stripes (tid, tid+128)            [Muse GLOBAL_NOPE]
        //   kNopeD == 192 => 384 outputs = 3 stripes (tid, tid+128, tid+256)   [Qwen4 & Flash-Next]
        //   kNopeD == 256 => 512 outputs = 4 stripes (tid..tid+384)            [NoPE D=256]
        const __nv_bfloat16* mk_base = mk_nope + static_cast<size_t>(o_kv) * (kNopeD * 2 * kNopeD);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int k = 0; k < kNopeD; ++k) {
            const float xk = sh_qn[k];
            const __nv_bfloat16* wrow = mk_base + static_cast<size_t>(k) * (2 * kNopeD);
            acc0 = fmaf(xk, __bfloat162float(wrow[tid]), acc0);
            acc1 = fmaf(xk, __bfloat162float(wrow[tid + 128]), acc1);
            if constexpr (kNopeD >= 192) acc2 = fmaf(xk, __bfloat162float(wrow[tid + 256]), acc2);
            if constexpr (kNopeD == 256) acc3 = fmaf(xk, __bfloat162float(wrow[tid + 384]), acc3);
        }

        if (write_qn_flat_only) {
            float* qnf = QN_flat + static_cast<size_t>(row) * (2 * kNopeD);
            qnf[tid]       = acc0;
            qnf[tid + 128] = acc1;
            if constexpr (kNopeD >= 192) qnf[tid + 256] = acc2;
            if constexpr (kNopeD == 256) qnf[tid + 384] = acc3;
            return;
        }

        __nv_bfloat16* hi0 = Q_hi0 + static_cast<size_t>(row) * D;
        __nv_bfloat16* hi1 = Q_hi1 + static_cast<size_t>(row) * D;
        if constexpr (ROPE_D > 0) {
            if (tid < kHalfR) {
                const float q0 = __bfloat162float(q_row[tid]);
                const float q1 = __bfloat162float(q_row[kHalfR + tid]);
                const float a0 = mk_rope_a[(0 * 2 + o_kv) * kHalfR + tid];
                const float b0 = mk_rope_b[(0 * 2 + o_kv) * kHalfR + tid];
                const float a1 = mk_rope_a[(1 * 2 + o_kv) * kHalfR + tid];
                const float b1 = mk_rope_b[(1 * 2 + o_kv) * kHalfR + tid];
                hi0[tid]          = __float2bfloat16(a0 * q0 + b0 * q1);
                hi0[kHalfR + tid] = __float2bfloat16(-b0 * q0 + a0 * q1);
                hi1[tid]          = __float2bfloat16(a1 * q0 + b1 * q1);
                hi1[kHalfR + tid] = __float2bfloat16(-b1 * q0 + a1 * q1);
            }
        }
        auto store_nope = [&](int c, float v) {
            if (c < kNopeD) hi0[ROPE_D + c] = __float2bfloat16(v);
            else            hi1[ROPE_D + (c - kNopeD)] = __float2bfloat16(v);
        };
        store_nope(tid, acc0);
        store_nope(tid + 128, acc1);
        if constexpr (kNopeD >= 192) store_nope(tid + 256, acc2);
        if constexpr (kNopeD == 256) store_nope(tid + 384, acc3);
    }
}

// ============================================================================
// 2B. Bounded Nonlinear Gated SwiGLU DynQ + RoPE Pack Kernel (`R <= 256`, kNopeD in {128,192,256})
// ============================================================================
template <int D = 256, int ROPE_D = 64>
__global__ void __launch_bounds__(128, 4) lastkv_xhdual_dynq_pack_kernel(
    const __nv_bfloat16* __restrict__ Q_raw,     // [T, Hq, D]
    const __nv_bfloat16* __restrict__ QN_u,      // [T, Hq, kNopeD]
    const float* __restrict__ QN_flat,           // [T, Hq, 2*kNopeD]
    const float* __restrict__ mk_rope_a,         // [2, 2, kHalfR]
    const float* __restrict__ mk_rope_b,         // [2, 2, kHalfR]
    const __nv_bfloat16* __restrict__ dynq_w1,   // [Hq, kNopeD, R]
    const __nv_bfloat16* __restrict__ dynq_w3,   // [Hq, kNopeD, R]
    const __nv_bfloat16* __restrict__ dynq_w2,   // [Hq, R, 2*kNopeD]
    __nv_bfloat16* __restrict__ Q_hi0,           // [T, Hq, D]
    __nv_bfloat16* __restrict__ Q_hi1,           // [T, Hq, D]
    int T, int Hq, int R,
    const int32_t* __restrict__ d_row_to_slot = nullptr
) {
    constexpr int kHalfR = ROPE_D / 2;
    constexpr int kNopeD = D - ROPE_D;
    if constexpr (kNopeD <= 0) {
        return;
    } else {
        static_assert(kNopeD == 128 || kNopeD == 192 || kNopeD == 256, "Unsupported dynq kNopeD");
        const int row = blockIdx.x;
        if (row >= T * Hq) return;
        const int t   = row / Hq;
        const int hq  = row % Hq;
        const int g   = Hq / 2;
        const int o_kv = hq / g;
        const int tid = threadIdx.x; // 0..127

        if (d_row_to_slot != nullptr && d_row_to_slot[t] < 0) {
            __nv_bfloat16* hi0 = Q_hi0 + static_cast<size_t>(row) * D;
            __nv_bfloat16* hi1 = Q_hi1 + static_cast<size_t>(row) * D;
            hi0[tid] = __float2bfloat16(0.0f);
            hi1[tid] = __float2bfloat16(0.0f);
            if constexpr (D == 256) {
                hi0[tid + 128] = __float2bfloat16(0.0f);
                hi1[tid + 128] = __float2bfloat16(0.0f);
            }
            return;
        }

        __shared__ float sh_qnu[kNopeD];
        __shared__ float sh_act[256]; // supports R <= 256
        __shared__ float sh_red[4];

        const __nv_bfloat16* qnu_row = QN_u + static_cast<size_t>(row) * kNopeD;
        for (int i = tid; i < kNopeD; i += 128) {
            sh_qnu[i] = __bfloat162float(qnu_row[i]);
        }
        __syncthreads();

        const __nv_bfloat16* w1_h = dynq_w1 + static_cast<size_t>(hq) * (kNopeD * R);
        const __nv_bfloat16* w3_h = dynq_w3 + static_cast<size_t>(hq) * (kNopeD * R);
        for (int r = tid; r < R; r += 128) {
            float h1 = 0.0f, h3 = 0.0f;
            for (int k = 0; k < kNopeD; ++k) {
                const float xk = sh_qnu[k];
                h1 = fmaf(xk, __bfloat162float(w1_h[static_cast<size_t>(k) * R + r]), h1);
                h3 = fmaf(xk, __bfloat162float(w3_h[static_cast<size_t>(k) * R + r]), h3);
            }
            sh_act[r] = detail::silu_f32(h1) * h3;
        }

        const float* qnf = QN_flat + static_cast<size_t>(row) * (2 * kNopeD);
        const float n0 = qnf[tid];
        const float n1 = qnf[tid + 128];
        const float n2 = (kNopeD >= 192) ? qnf[tid + 256] : 0.0f;
        const float n3 = (kNopeD == 256) ? qnf[tid + 384] : 0.0f;
        float ss = n0 * n0 + n1 * n1
                 + ((kNopeD >= 192) ? (n2 * n2) : 0.0f)
                 + ((kNopeD == 256) ? (n3 * n3) : 0.0f);
        ss = detail::warp_reduce_sum(ss);
        if ((tid & 31) == 0) sh_red[tid >> 5] = ss;
        __syncthreads();
        if (tid < 32) {
            float tot = (tid < 4) ? sh_red[tid] : 0.0f;
            tot = detail::warp_reduce_sum(tot);
            if (tid == 0) sh_red[0] = sqrtf(tot / static_cast<float>(2 * kNopeD) + 1e-6f);
        }
        __syncthreads();

        const float qn_rms = sh_red[0];
        const __nv_bfloat16* w2_h = dynq_w2 + static_cast<size_t>(hq) * (R * 2 * kNopeD);
        float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
        for (int r = 0; r < R; ++r) {
            const float ar = sh_act[r];
            const __nv_bfloat16* wrow = w2_h + static_cast<size_t>(r) * (2 * kNopeD);
            dq0 = fmaf(ar, __bfloat162float(wrow[tid]), dq0);
            dq1 = fmaf(ar, __bfloat162float(wrow[tid + 128]), dq1);
            if constexpr (kNopeD >= 192) dq2 = fmaf(ar, __bfloat162float(wrow[tid + 256]), dq2);
            if constexpr (kNopeD == 256) dq3 = fmaf(ar, __bfloat162float(wrow[tid + 384]), dq3);
        }

        __nv_bfloat16* hi0 = Q_hi0 + static_cast<size_t>(row) * D;
        __nv_bfloat16* hi1 = Q_hi1 + static_cast<size_t>(row) * D;
        if constexpr (ROPE_D > 0) {
            if (tid < kHalfR) {
                const __nv_bfloat16* q_row = Q_raw + static_cast<size_t>(row) * D;
                const float q0 = __bfloat162float(q_row[tid]);
                const float q1 = __bfloat162float(q_row[kHalfR + tid]);
                const float a0 = mk_rope_a[(0 * 2 + o_kv) * kHalfR + tid];
                const float b0 = mk_rope_b[(0 * 2 + o_kv) * kHalfR + tid];
                const float a1 = mk_rope_a[(1 * 2 + o_kv) * kHalfR + tid];
                const float b1 = mk_rope_b[(1 * 2 + o_kv) * kHalfR + tid];
                hi0[tid]          = __float2bfloat16(a0 * q0 + b0 * q1);
                hi0[kHalfR + tid] = __float2bfloat16(-b0 * q0 + a0 * q1);
                hi1[tid]          = __float2bfloat16(a1 * q0 + b1 * q1);
                hi1[kHalfR + tid] = __float2bfloat16(-b1 * q0 + a1 * q1);
            }
        }
        auto store_nope = [&](int c, float base_v, float d_v) {
            const float v = base_v + detail::tanh_clamped(d_v) * qn_rms;
            if (c < kNopeD) hi0[ROPE_D + c] = __float2bfloat16(v);
            else            hi1[ROPE_D + (c - kNopeD)] = __float2bfloat16(v);
        };
        store_nope(tid,       n0, dq0);
        store_nope(tid + 128, n1, dq1);
        if constexpr (kNopeD >= 192) store_nope(tid + 256, n2, dq2);
        if constexpr (kNopeD == 256) store_nope(tid + 384, n3, dq3);
    }
}

// ============================================================================
// 2C. Per-Head Dual-Q Projection (`Q_past = Q @ M_k^T`, non-xhdual mode, D in {128, 256})
// ============================================================================
template <int D = 256>
__global__ void __launch_bounds__(128, 4) lastkv_perhead_dual_q_kernel(
    const __nv_bfloat16* __restrict__ Q_raw, // [T, Hq, D]
    const __nv_bfloat16* __restrict__ M_k,   // [Hkv, D, D] row-major
    __nv_bfloat16* __restrict__ Q_past,      // [T, Hq, D]
    int T, int Hq, int Hkv,
    const int32_t* __restrict__ d_row_to_slot = nullptr
) {
    static_assert(D == 128 || D == 256, "Unsupported head dim D");
    const int row = blockIdx.x;
    if (row >= T * Hq) return;
    const int t   = row / Hq;
    const int hq  = row % Hq;
    const int g   = Hq / Hkv;
    const int hkv = hq / g;
    const int tid = threadIdx.x; // 0..127

    __nv_bfloat16* dst = Q_past + static_cast<size_t>(row) * D;
    if (d_row_to_slot != nullptr && d_row_to_slot[t] < 0) {
        dst[tid] = __float2bfloat16(0.0f);
        if constexpr (D == 256) dst[tid + 128] = __float2bfloat16(0.0f);
        return;
    }

    __shared__ float sh_q[D];
    const __nv_bfloat16* qr = Q_raw + static_cast<size_t>(row) * D;
    sh_q[tid] = __bfloat162float(qr[tid]);
    if constexpr (D == 256) sh_q[tid + 128] = __bfloat162float(qr[tid + 128]);
    __syncthreads();

    const __nv_bfloat16* mk_h = M_k + static_cast<size_t>(hkv) * (D * D);
    const __nv_bfloat16* r0 = mk_h + static_cast<size_t>(tid) * D;
    const __nv_bfloat16* r1 = (D == 256) ? (mk_h + static_cast<size_t>(tid + 128) * D) : nullptr;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = 0; k < D; ++k) {
        const float qk = sh_q[k];
        a0 = fmaf(qk, __bfloat162float(r0[k]), a0);
        if constexpr (D == 256) a1 = fmaf(qk, __bfloat162float(r1[k]), a1);
    }
    dst[tid] = __float2bfloat16(a0);
    if constexpr (D == 256) dst[tid + 128] = __float2bfloat16(a1);
}

// ============================================================================
// 3. Unified Multi-Format Online-Softmax LastKV Attention Kernel (Solo Path)
// ============================================================================
template <LastKvStorageKind FMT, bool XHDUAL, int D = 256>
__global__ void __launch_bounds__(128, 3) lastkv_attn_splitk_kernel(
    const __nv_bfloat16* __restrict__ Q_raw,         // [T, Hq, D]
    const __nv_bfloat16* __restrict__ Q_hi0,         // [T, Hq, D]
    const __nv_bfloat16* __restrict__ Q_hi1,         // [T, Hq, D]
    LastKvCacheView                   own_kv,
    LastKvCacheView                   donor_kv,
    const int32_t* __restrict__       pos_ids,       // [T]
    const int32_t* __restrict__       sparse_blocks, // [T, B_budget]
    int                               B_budget,
    const float* __restrict__         alpha_k,
    const float* __restrict__         alpha_v,
    LastKvZoneConfig                  zone,
    float* __restrict__               part_own,
    float* __restrict__               part_h0,
    float* __restrict__               part_h1,
    float* __restrict__               part_lse,
    __nv_bfloat16* __restrict__       out_own,
    __nv_bfloat16* __restrict__       out_h0,
    __nv_bfloat16* __restrict__       out_h1,
    int T, int Hq, int Hkv, int num_splits, float scale
) {
    constexpr int kVec = D / 32;
    using Pack = detail::PackedBf16Vec<D>;

    const int t        = blockIdx.x;
    const int hq_base  = blockIdx.y * 4;
    const int split_id = blockIdx.z;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int hq       = hq_base + warp;
    if (t >= T || hq >= Hq) return;

    const int q_pos = pos_ids[t];
    if (q_pos < 0) {
        if (num_splits == 1) {
            const size_t dst_off = (static_cast<size_t>(t) * Hq + hq) * D + lane * kVec;
            const auto z = Pack::zero();
            Pack::store(out_own + dst_off, z);
            Pack::store(out_h0  + dst_off, z);
            if constexpr (XHDUAL) Pack::store(out_h1 + dst_off, z);
        } else if (lane == 0) {
            part_lse[(static_cast<size_t>(split_id) * T + t) * Hq + hq] = -1.0e30f;
        }
        return;
    }

    const int g    = Hq / Hkv;
    const int o_kv = hq / g;
    const int batch_start_pos = pos_ids[0];
    const int total_blks = (q_pos + 4) >> 2;
    const bool use_sparse = (sparse_blocks != nullptr && B_budget > 0 && total_blks > B_budget);
    const int n_blks = use_sparse ? B_budget : total_blks;
    const int32_t* sp_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * B_budget) : nullptr;

    int own_cut = 0;
    int prev_cut = 0;
    const bool has_own_kv = (zone.own_cap_pages > 0);
    if (!has_own_kv) {
        own_cut  = q_pos + 1;
        prev_cut = q_pos + 1;
    } else if (zone.prev_chunk_mode == 0) {
        own_cut  = (zone.chunk_size > 0) ? ((q_pos / zone.chunk_size) * zone.chunk_size) : (q_pos + 1);
        prev_cut = (zone.chunk_size > 0) ? max(own_cut - zone.chunk_size, 0) : own_cut;
    } else if (zone.prev_chunk_mode == 1) {
        own_cut  = (zone.chunk_size > 0) ? max(q_pos - zone.chunk_size + 1, 0) : (q_pos + 1);
        prev_cut = own_cut;
    } else {
        own_cut  = (zone.chunk_size > 0) ? max(q_pos - zone.chunk_size + 1, 0) : (q_pos + 1);
        prev_cut = (zone.chunk_size > 0) ? max(q_pos - 2 * zone.chunk_size + 1, 0) : own_cut;
    }

    const float ak = (zone.prev_chunk_mode != 1 && alpha_k != nullptr) ? alpha_k[o_kv] : 0.0f;
    const float av = (zone.prev_chunk_mode != 1 && alpha_v != nullptr) ? alpha_v[o_kv] : 0.0f;

    const size_t q_off = (static_cast<size_t>(t) * Hq + hq) * D + lane * kVec;
    typename Pack::Storage q_own_s, q_h0_s, q_h1_s;
    {
        float tmp[kVec];
        Pack::unpack(Pack::load(Q_raw + q_off), tmp);
        detail::transform_to_kv_space<FMT, D>(tmp, lane);
        Pack::pack(tmp, q_own_s);

        Pack::unpack(Pack::load(Q_hi0 + q_off), tmp);
        detail::transform_to_kv_space<FMT, D>(tmp, lane);
        Pack::pack(tmp, q_h0_s);

        if constexpr (XHDUAL) {
            Pack::unpack(Pack::load(Q_hi1 + q_off), tmp);
            detail::transform_to_kv_space<FMT, D>(tmp, lane);
            Pack::pack(tmp, q_h1_s);
        } else {
            q_h1_s = Pack::zero();
        }
    }

    float acc_own[kVec];
    float acc_h0[kVec];
    float acc_h1[kVec];
    #pragma unroll
    for (int c = 0; c < kVec; ++c) {
        acc_own[c] = 0.0f;
        acc_h0[c]  = 0.0f;
        acc_h1[c]  = 0.0f;
    }
    float m_i = -1.0e20f;
    float l_i = 0.0f;

    const int blk_per_split = (n_blks + num_splits - 1) / num_splits;
    const int b_beg = split_id * blk_per_split;
    const int b_end = min(n_blks, b_beg + blk_per_split);

    for (int bi = b_beg; bi < b_end; ++bi) {
        const int blk_id = use_sparse ? sp_row[bi] : bi;
        if (blk_id < 0 || blk_id >= kLastKvMaxBlockId) continue;
        const int base_pos = blk_id << 2;
        if (base_pos > q_pos) continue;
        const int max_sub = min(4, q_pos - base_pos + 1);
        const int lp = base_pos >> 9;

        for (int sub = 0; sub < max_sub; ++sub) {
            const int tok_pos = base_pos + sub;
            const int tok_in_page = tok_pos & 511;

            bool is_cur = false;
            if (has_own_kv) {
                is_cur = (tok_pos >= own_cut);
                if (zone.donor_after_consumer && tok_pos >= batch_start_pos) is_cur = true;
                if (zone.sink_tokens > 0 && tok_pos < zone.sink_tokens) is_cur = true;
            }
            const bool is_prev = (has_own_kv && zone.prev_chunk_mode != 1 && !is_cur && tok_pos >= prev_cut);

            float kv_buf[kVec];
            float score = 0.0f;
            if (is_cur) {
                detail::load_kv_token_with_tail_vec<FMT, D>(own_kv, lp, tok_in_page, o_kv, Hkv, lane, false, kv_buf);
                score = Pack::dot_warp(q_own_s, kv_buf) * scale;
            } else if (!is_prev) {
                if constexpr (XHDUAL) {
                    detail::load_kv_token_with_tail_vec<FMT, D>(donor_kv, lp, tok_in_page, 0, Hkv, lane, false, kv_buf);
                    const float s0 = Pack::dot_warp(q_h0_s, kv_buf);
                    detail::load_kv_token_with_tail_vec<FMT, D>(donor_kv, lp, tok_in_page, 1, Hkv, lane, false, kv_buf);
                    const float s1 = Pack::dot_warp(q_h1_s, kv_buf);
                    score = (s0 + s1) * scale;
                } else {
                    detail::load_kv_token_with_tail_vec<FMT, D>(donor_kv, lp, tok_in_page, o_kv, Hkv, lane, false, kv_buf);
                    score = Pack::dot_warp(q_h0_s, kv_buf) * scale;
                }
            } else {
                detail::load_kv_token_with_tail_vec<FMT, D>(own_kv, lp, tok_in_page, o_kv, Hkv, lane, false, kv_buf);
                const float s_own = Pack::dot_warp(q_own_s, kv_buf);
                float s_don = 0.0f;
                if constexpr (XHDUAL) {
                    detail::load_kv_token_with_tail_vec<FMT, D>(donor_kv, lp, tok_in_page, 0, Hkv, lane, false, kv_buf);
                    s_don = Pack::dot_warp(q_h0_s, kv_buf);
                    detail::load_kv_token_with_tail_vec<FMT, D>(donor_kv, lp, tok_in_page, 1, Hkv, lane, false, kv_buf);
                    s_don += Pack::dot_warp(q_h1_s, kv_buf);
                } else {
                    detail::load_kv_token_with_tail_vec<FMT, D>(donor_kv, lp, tok_in_page, o_kv, Hkv, lane, false, kv_buf);
                    s_don = Pack::dot_warp(q_h0_s, kv_buf);
                }
                score = ((1.0f - ak) * s_don + ak * s_own) * scale;
            }

            const float m_new = fmaxf(m_i, score);
            const float alpha = __expf(m_i - m_new);
            const float prob  = __expf(score - m_new);
            l_i = l_i * alpha + prob;
            m_i = m_new;

            #pragma unroll
            for (int c = 0; c < kVec; ++c) {
                acc_own[c] *= alpha;
                acc_h0[c]  *= alpha;
                if constexpr (XHDUAL) acc_h1[c] *= alpha;
            }

            if (is_cur) {
                detail::load_kv_token_with_tail_vec<FMT, D>(own_kv, lp, tok_in_page, o_kv, Hkv, lane, true, kv_buf);
                #pragma unroll
                for (int c = 0; c < kVec; ++c) acc_own[c] = fmaf(prob, kv_buf[c], acc_own[c]);
            } else if (!is_prev) {
                if constexpr (XHDUAL) {
                    detail::load_kv_token_with_tail_vec<FMT, D>(donor_kv, lp, tok_in_page, 0, Hkv, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < kVec; ++c) acc_h0[c] = fmaf(prob, kv_buf[c], acc_h0[c]);
                    detail::load_kv_token_with_tail_vec<FMT, D>(donor_kv, lp, tok_in_page, 1, Hkv, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < kVec; ++c) acc_h1[c] = fmaf(prob, kv_buf[c], acc_h1[c]);
                } else {
                    detail::load_kv_token_with_tail_vec<FMT, D>(donor_kv, lp, tok_in_page, o_kv, Hkv, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < kVec; ++c) acc_h0[c] = fmaf(prob, kv_buf[c], acc_h0[c]);
                }
            } else {
                const float p_own = av * prob;
                const float p_don = (1.0f - av) * prob;
                detail::load_kv_token_with_tail_vec<FMT, D>(own_kv, lp, tok_in_page, o_kv, Hkv, lane, true, kv_buf);
                #pragma unroll
                for (int c = 0; c < kVec; ++c) acc_own[c] = fmaf(p_own, kv_buf[c], acc_own[c]);
                if constexpr (XHDUAL) {
                    detail::load_kv_token_with_tail_vec<FMT, D>(donor_kv, lp, tok_in_page, 0, Hkv, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < kVec; ++c) acc_h0[c] = fmaf(p_don, kv_buf[c], acc_h0[c]);
                    detail::load_kv_token_with_tail_vec<FMT, D>(donor_kv, lp, tok_in_page, 1, Hkv, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < kVec; ++c) acc_h1[c] = fmaf(p_don, kv_buf[c], acc_h1[c]);
                } else {
                    detail::load_kv_token_with_tail_vec<FMT, D>(donor_kv, lp, tok_in_page, o_kv, Hkv, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < kVec; ++c) acc_h0[c] = fmaf(p_don, kv_buf[c], acc_h0[c]);
                }
            }
        }
    }

    const bool has_val = (l_i > 0.0f);
    const float inv_l = has_val ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int c = 0; c < kVec; ++c) {
        acc_own[c] *= inv_l;
        acc_h0[c]  *= inv_l;
        if constexpr (XHDUAL) acc_h1[c] *= inv_l;
    }
    detail::transform_from_kv_space<FMT, D>(acc_own, lane);
    detail::transform_from_kv_space<FMT, D>(acc_h0, lane);
    if constexpr (XHDUAL) detail::transform_from_kv_space<FMT, D>(acc_h1, lane);

    if (num_splits == 1) {
        const size_t dst_off = (static_cast<size_t>(t) * Hq + hq) * D + lane * kVec;
        typename Pack::Storage u_own, u_h0, u_h1;
        Pack::pack(acc_own, u_own);
        Pack::pack(acc_h0,  u_h0);
        Pack::store(out_own + dst_off, u_own);
        Pack::store(out_h0  + dst_off, u_h0);
        if constexpr (XHDUAL) {
            Pack::pack(acc_h1, u_h1);
            Pack::store(out_h1 + dst_off, u_h1);
        }
    } else {
        const size_t p_row = (static_cast<size_t>(split_id) * T + t) * Hq + hq;
        if (lane == 0) {
            part_lse[p_row] = has_val ? (m_i + __logf(l_i)) : -1.0e30f;
        }
        const size_t p_off = p_row * D + lane * kVec;
        #pragma unroll
        for (int c = 0; c < kVec; ++c) {
            part_own[p_off + c] = acc_own[c];
            part_h0[p_off + c]  = acc_h0[c];
            if constexpr (XHDUAL) part_h1[p_off + c] = acc_h1[c];
        }
    }
}

// ============================================================================
// 3A-Nano. Dedicated Mistral 5 Nano Per-Token Split MQA LastKV Attention Kernel
//          Matches `NemoChonkRunner` per-token split KV pools bit-for-bit across all 5 formats!
//          Supports dense causal OR 1-token DSA `sparse_tok_ids[T, topk]`!
// ============================================================================
template <LastKvStorageKind FMT>
__global__ void __launch_bounds__(128, 3) lastkv_nano_mqa_attn_splitk_kernel(
    const __nv_bfloat16* __restrict__ Q_raw,         // [T, Hq, 256]
    const __nv_bfloat16* __restrict__ Q_past,        // [T, Hq, 256]
    LastKvNanoCacheDesc               own_kv,
    LastKvNanoCacheDesc               donor_kv,
    const int32_t* __restrict__       pos_ids,       // [T]
    const int32_t* __restrict__       sparse_tok_ids,// [T, topk] 1-token DSA indices (nullable => dense causal)
    int                               topk,
    const float* __restrict__         alpha_k,       // [1]
    const float* __restrict__         alpha_v,       // [1]
    LastKvZoneConfig                  zone,
    float* __restrict__               part_own,      // [splits, T, Hq, 256]
    float* __restrict__               part_h0,       // [splits, T, Hq, 256]
    float* __restrict__               part_lse,      // [splits, T, Hq]
    __nv_bfloat16* __restrict__       out_own,       // [T, Hq, 256]
    __nv_bfloat16* __restrict__       out_h0,        // [T, Hq, 256]
    int T, int Hq, int num_splits, float scale
) {
    using Pack = detail::PackedBf16Vec<256>;
    const int t        = blockIdx.x;
    const int hq_base  = blockIdx.y * 4;
    const int split_id = blockIdx.z;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int hq       = hq_base + warp;
    if (t >= T || hq >= Hq) return;

    const int q_pos = pos_ids[t];
    if (q_pos < 0) {
        if (num_splits == 1) {
            const size_t dst_off = (static_cast<size_t>(t) * Hq + hq) * 256 + lane * 8;
            const auto z = Pack::zero();
            Pack::store(out_own + dst_off, z);
            Pack::store(out_h0  + dst_off, z);
        } else if (lane == 0) {
            part_lse[(static_cast<size_t>(split_id) * T + t) * Hq + hq] = -1.0e30f;
        }
        return;
    }

    const int batch_start_pos = pos_ids[0];
    const int causal_len = q_pos + 1;
    const bool use_sparse = (sparse_tok_ids != nullptr && topk > 0 && causal_len > topk);
    const int n_items = use_sparse ? topk : causal_len;
    const int32_t* sp_row = use_sparse ? (sparse_tok_ids + static_cast<size_t>(t) * topk) : nullptr;

    int own_cut = 0, prev_cut = 0;
    const bool has_own_kv = (zone.own_cap_pages > 0 && own_kv.k_pages != nullptr && own_kv.page_tbl != nullptr);
    if (!has_own_kv) {
        own_cut  = q_pos + 1;
        prev_cut = q_pos + 1;
    } else if (zone.prev_chunk_mode == 0) {
        own_cut  = (zone.chunk_size > 0) ? ((q_pos / zone.chunk_size) * zone.chunk_size) : (q_pos + 1);
        prev_cut = (zone.chunk_size > 0) ? max(own_cut - zone.chunk_size, 0) : own_cut;
    } else if (zone.prev_chunk_mode == 1) {
        own_cut  = (zone.chunk_size > 0) ? max(q_pos - zone.chunk_size + 1, 0) : (q_pos + 1);
        prev_cut = own_cut;
    } else {
        own_cut  = (zone.chunk_size > 0) ? max(q_pos - zone.chunk_size + 1, 0) : (q_pos + 1);
        prev_cut = (zone.chunk_size > 0) ? max(q_pos - 2 * zone.chunk_size + 1, 0) : own_cut;
    }

    const float ak = (zone.prev_chunk_mode != 1 && alpha_k != nullptr) ? alpha_k[0] : 0.0f;
    const float av = (zone.prev_chunk_mode != 1 && alpha_v != nullptr) ? alpha_v[0] : 0.0f;

    const size_t q_off = (static_cast<size_t>(t) * Hq + hq) * 256 + lane * 8;
    typename Pack::Storage q_own_s, q_don_s;
    {
        float tmp[8];
        Pack::unpack(Pack::load(Q_raw + q_off), tmp);
        detail::transform_to_nano_kv_space<FMT>(tmp, lane);
        Pack::pack(tmp, q_own_s);

        Pack::unpack(Pack::load(Q_past + q_off), tmp);
        detail::transform_to_nano_kv_space<FMT>(tmp, lane);
        Pack::pack(tmp, q_don_s);
    }

    float acc_own[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_don[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_i = -1.0e20f, l_i = 0.0f;

    const int per_split = (n_items + num_splits - 1) / num_splits;
    const int i_beg = split_id * per_split;
    const int i_end = min(n_items, i_beg + per_split);

    for (int ii = i_beg; ii < i_end; ++ii) {
        const int tok_pos = use_sparse ? sp_row[ii] : ii;
        if (tok_pos < 0 || tok_pos > q_pos) continue;
        const int lp = tok_pos >> 9;
        const int tp = tok_pos & 511;

        bool is_cur = false;
        if (has_own_kv) {
            is_cur = (tok_pos >= own_cut);
            if (zone.donor_after_consumer && tok_pos >= batch_start_pos) is_cur = true;
            if (zone.sink_tokens > 0 && tok_pos < zone.sink_tokens) is_cur = true;
        }
        const bool is_prev = (has_own_kv && zone.prev_chunk_mode != 1 && !is_cur && tok_pos >= prev_cut);

        const int own_pp = (is_cur || is_prev)
            ? ((own_kv.max_pages <= 0 || lp < own_kv.max_pages) ? __ldg(own_kv.page_tbl + lp) : -1)
            : -1;
        const int don_pp = (!is_cur)
            ? ((donor_kv.page_tbl != nullptr && (donor_kv.max_pages <= 0 || lp < donor_kv.max_pages))
               ? __ldg(donor_kv.page_tbl + lp) : -1)
            : -1;
        if ((is_cur || is_prev) && own_pp < 0) continue;
        if (!is_cur && don_pp < 0) continue;

        float kv_buf[8];
        float score = 0.0f;
        if (is_cur) {
            detail::load_nano_mqa_token_vec8<FMT>(own_kv, own_pp, tp, lane, false, kv_buf);
            score = Pack::dot_warp(q_own_s, kv_buf) * scale;
        } else if (!is_prev) {
            detail::load_nano_mqa_token_vec8<FMT>(donor_kv, don_pp, tp, lane, false, kv_buf);
            score = Pack::dot_warp(q_don_s, kv_buf) * scale;
        } else {
            detail::load_nano_mqa_token_vec8<FMT>(own_kv, own_pp, tp, lane, false, kv_buf);
            const float s_own = Pack::dot_warp(q_own_s, kv_buf);
            detail::load_nano_mqa_token_vec8<FMT>(donor_kv, don_pp, tp, lane, false, kv_buf);
            const float s_don = Pack::dot_warp(q_don_s, kv_buf);
            score = ((1.0f - ak) * s_don + ak * s_own) * scale;
        }

        const float m_new = fmaxf(m_i, score);
        const float alpha = __expf(m_i - m_new);
        const float prob  = __expf(score - m_new);
        l_i = l_i * alpha + prob;
        m_i = m_new;

        #pragma unroll
        for (int c = 0; c < 8; ++c) { acc_own[c] *= alpha; acc_don[c] *= alpha; }

        if (is_cur) {
            detail::load_nano_mqa_token_vec8<FMT>(own_kv, own_pp, tp, lane, true, kv_buf);
            #pragma unroll
            for (int c = 0; c < 8; ++c) acc_own[c] = fmaf(prob, kv_buf[c], acc_own[c]);
        } else if (!is_prev) {
            detail::load_nano_mqa_token_vec8<FMT>(donor_kv, don_pp, tp, lane, true, kv_buf);
            #pragma unroll
            for (int c = 0; c < 8; ++c) acc_don[c] = fmaf(prob, kv_buf[c], acc_don[c]);
        } else {
            const float p_own = av * prob, p_don = (1.0f - av) * prob;
            detail::load_nano_mqa_token_vec8<FMT>(own_kv, own_pp, tp, lane, true, kv_buf);
            #pragma unroll
            for (int c = 0; c < 8; ++c) acc_own[c] = fmaf(p_own, kv_buf[c], acc_own[c]);
            detail::load_nano_mqa_token_vec8<FMT>(donor_kv, don_pp, tp, lane, true, kv_buf);
            #pragma unroll
            for (int c = 0; c < 8; ++c) acc_don[c] = fmaf(p_don, kv_buf[c], acc_don[c]);
        }
    }

    const bool has_val = (l_i > 0.0f);
    const float inv_l = has_val ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) { acc_own[c] *= inv_l; acc_don[c] *= inv_l; }
    detail::transform_from_nano_kv_space<FMT>(acc_own, lane);
    detail::transform_from_nano_kv_space<FMT>(acc_don, lane);

    if (num_splits == 1) {
        const size_t dst_off = (static_cast<size_t>(t) * Hq + hq) * 256 + lane * 8;
        typename Pack::Storage u_own, u_don;
        Pack::pack(acc_own, u_own);
        Pack::pack(acc_don, u_don);
        Pack::store(out_own + dst_off, u_own);
        Pack::store(out_h0  + dst_off, u_don);
    } else {
        const size_t p_row = (static_cast<size_t>(split_id) * T + t) * Hq + hq;
        if (lane == 0) part_lse[p_row] = has_val ? (m_i + __logf(l_i)) : -1.0e30f;
        const size_t p_off = p_row * 256 + lane * 8;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            part_own[p_off + c] = acc_own[c];
            part_h0[p_off + c]  = acc_don[c];
        }
    }
}

// ============================================================================
// 3B. Split-K LSE Reduction Kernel (merges num_splits > 1 -> out_own/out_h0/out_h1, D in {128, 256})
// ============================================================================
template <bool XHDUAL, int D = 256>
__global__ void __launch_bounds__(128, 4) lastkv_attn_reduce_kernel(
    const float* __restrict__   part_own, // [splits, T, Hq, D]
    const float* __restrict__   part_h0,  // [splits, T, Hq, D]
    const float* __restrict__   part_h1,  // [splits, T, Hq, D]
    const float* __restrict__   part_lse, // [splits, T, Hq]
    __nv_bfloat16* __restrict__ out_own,  // [T, Hq, D]
    __nv_bfloat16* __restrict__ out_h0,   // [T, Hq, D]
    __nv_bfloat16* __restrict__ out_h1,   // [T, Hq, D]
    int T, int Hq, int num_splits
) {
    static_assert(D == 128 || D == 256, "Unsupported head dim D");
    const int row = blockIdx.x;
    if (row >= T * Hq) return;
    const int tid = threadIdx.x; // 0..127

    __shared__ float sh_w[kLastKvMaxSplits];
    __shared__ float sh_inv_d;
    if (tid == 0) {
        float m_max = -1.0e29f;
        for (int s = 0; s < num_splits; ++s) {
            const float lse = part_lse[static_cast<size_t>(s) * (T * Hq) + row];
            if (lse > m_max) m_max = lse;
        }
        float denom = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float lse = part_lse[static_cast<size_t>(s) * (T * Hq) + row];
            const float w = (lse > -1.0e28f) ? __expf(lse - m_max) : 0.0f;
            sh_w[s] = w;
            denom += w;
        }
        sh_inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();

    const float inv_d = sh_inv_d;
    float o0 = 0.0f, o1 = 0.0f;
    float h0_0 = 0.0f, h0_1 = 0.0f;
    float h1_0 = 0.0f, h1_1 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float w = sh_w[s];
        if (w == 0.0f) continue;
        const size_t base = (static_cast<size_t>(s) * (T * Hq) + row) * D;
        o0   = fmaf(w, part_own[base + tid], o0);
        h0_0 = fmaf(w, part_h0[base + tid], h0_0);
        if constexpr (XHDUAL) h1_0 = fmaf(w, part_h1[base + tid], h1_0);
        if constexpr (D == 256) {
            o1   = fmaf(w, part_own[base + tid + 128], o1);
            h0_1 = fmaf(w, part_h0[base + tid + 128], h0_1);
            if constexpr (XHDUAL) h1_1 = fmaf(w, part_h1[base + tid + 128], h1_1);
        }
    }
    const size_t dst = static_cast<size_t>(row) * D;
    out_own[dst + tid] = __float2bfloat16(o0 * inv_d);
    out_h0[dst + tid]  = __float2bfloat16(h0_0 * inv_d);
    if constexpr (XHDUAL) out_h1[dst + tid] = __float2bfloat16(h1_0 * inv_d);
    if constexpr (D == 256) {
        out_own[dst + tid + 128] = __float2bfloat16(o1 * inv_d);
        out_h0[dst + tid + 128]  = __float2bfloat16(h0_1 * inv_d);
        if constexpr (XHDUAL) out_h1[dst + tid + 128] = __float2bfloat16(h1_1 * inv_d);
    }
}

// ============================================================================
// 4A. Cross-Head Dual-V Combine + Bounded DynO + Sigmoid Gate + Optional WHT-64
//     Dummy-row NaN-isolated when `d_row_to_slot != nullptr && d_row_to_slot[t] < 0`!
// ============================================================================
template <bool FUSE_H64_ROT, int D = 256, int ROPE_D = 64>
__global__ void __launch_bounds__(128, 4) lastkv_xhdual_combine_gate_kernel(
    const __nv_bfloat16* __restrict__ out_own,    // [T, Hq, D]
    const __nv_bfloat16* __restrict__ out_h0,     // [T, Hq, D]
    const __nv_bfloat16* __restrict__ out_h1,     // [T, Hq, D]
    const __nv_bfloat16* __restrict__ QN_u,       // [T, Hq, kNopeD] (nullable when !has_dyno or kNopeD==0)
    const __nv_bfloat16* __restrict__ mv,         // [2, 2*D, D] ([o_kv, 2*D, D])
    const __nv_bfloat16* __restrict__ dyno_w1,    // [Hq, 2*D, R]
    const __nv_bfloat16* __restrict__ dyno_wq,    // [Hq, kNopeD, R]
    const __nv_bfloat16* __restrict__ dyno_w2,    // [Hq, R, D]
    const __nv_bfloat16* __restrict__ gate,       // [T, gate_row_stride] (nullable!)
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y_out,            // [T, Hq, D] BF16 (or __half* WHT-64 if FUSE_H64_ROT)
    int T, int Hq, int R, bool has_dyno,
    const int32_t* __restrict__ d_row_to_slot = nullptr
) {
    static_assert(D == 128 || D == 256, "Unsupported head dim D");
    constexpr int kNopeD = D - ROPE_D;
    constexpr int kShQnu = (kNopeD > 0) ? kNopeD : 1;
    const int row = blockIdx.x;
    if (row >= T * Hq) return;
    const int t  = row / Hq;
    const int hq = row % Hq;
    const int g  = Hq / 2;
    const int o_kv = hq / g;
    const int tid = threadIdx.x; // 0..127
    const size_t base = static_cast<size_t>(row) * D;

    if (d_row_to_slot != nullptr && d_row_to_slot[t] < 0) {
        if constexpr (!FUSE_H64_ROT) {
            Y_out[base + tid] = __float2bfloat16(0.0f);
            if constexpr (D == 256) Y_out[base + tid + 128] = __float2bfloat16(0.0f);
        } else {
            auto* yh = reinterpret_cast<__half*>(Y_out);
            yh[base + tid] = __float2half(0.0f);
            if constexpr (D == 256) yh[base + tid + 128] = __float2half(0.0f);
        }
        return;
    }

    __shared__ float sh_oh[2 * D];   // 512 floats (D=256) or 256 floats (D=128)
    __shared__ float sh_qnu[kShQnu];
    __shared__ float sh_gact[256];   // up to R <= 256, reused for WHT-64 epilogue staging
    __shared__ float sh_red[4];

    const __nv_bfloat16* oh0_r = out_h0 + base;
    const __nv_bfloat16* oh1_r = out_h1 + base;
    sh_oh[tid]     = __bfloat162float(oh0_r[tid]);
    sh_oh[D + tid] = __bfloat162float(oh1_r[tid]);
    if constexpr (D == 256) {
        sh_oh[tid + 128]     = __bfloat162float(oh0_r[tid + 128]);
        sh_oh[D + tid + 128] = __bfloat162float(oh1_r[tid + 128]);
    }
    __syncthreads();

    const __nv_bfloat16* mv_base = mv + static_cast<size_t>(o_kv) * (2 * D * D);
    float olin0 = 0.0f, olin1 = 0.0f;
    for (int k = 0; k < 2 * D; ++k) {
        const float xk = sh_oh[k];
        const __nv_bfloat16* wrow = mv_base + static_cast<size_t>(k) * D;
        olin0 = fmaf(xk, __bfloat162float(wrow[tid]), olin0);
        if constexpr (D == 256) olin1 = fmaf(xk, __bfloat162float(wrow[tid + 128]), olin1);
    }

    float comb0 = __bfloat162float(out_own[base + tid]) + olin0;
    float comb1 = (D == 256) ? (__bfloat162float(out_own[base + tid + 128]) + olin1) : 0.0f;

    if constexpr (kNopeD > 0) {
        if (has_dyno && dyno_w2 != nullptr && R > 0) {
            float ss_oh = sh_oh[tid] * sh_oh[tid] + sh_oh[D + tid] * sh_oh[D + tid];
            if constexpr (D == 256) {
                ss_oh += sh_oh[tid + 128] * sh_oh[tid + 128] + sh_oh[D + tid + 128] * sh_oh[D + tid + 128];
            }
            ss_oh = detail::warp_reduce_sum(ss_oh);
            if ((tid & 31) == 0) sh_red[tid >> 5] = ss_oh;
            __syncthreads();
            if (tid < 32) {
                float tot = (tid < 4) ? sh_red[tid] : 0.0f;
                tot = detail::warp_reduce_sum(tot);
                if (tid == 0) sh_red[0] = rsqrtf(tot / static_cast<float>(2 * D) + 1e-6f);
            }
            __syncthreads();
            const float inv_oh = sh_red[0];
            sh_oh[tid]     *= inv_oh;
            sh_oh[D + tid] *= inv_oh;
            if constexpr (D == 256) {
                sh_oh[tid + 128]     *= inv_oh;
                sh_oh[D + tid + 128] *= inv_oh;
            }

            const __nv_bfloat16* qnu_r = QN_u + static_cast<size_t>(row) * kNopeD;
            for (int i = tid; i < kNopeD; i += 128) {
                sh_qnu[i] = __bfloat162float(qnu_r[i]);
            }
            __syncthreads();

            const __nv_bfloat16* dw1_h = dyno_w1 + static_cast<size_t>(hq) * (2 * D * R);
            const __nv_bfloat16* dwq_h = dyno_wq + static_cast<size_t>(hq) * (kNopeD * R);
            for (int r = tid; r < R; r += 128) {
                float g1 = 0.0f, gq = 0.0f;
                for (int k = 0; k < 2 * D; ++k) {
                    g1 = fmaf(sh_oh[k], __bfloat162float(dw1_h[static_cast<size_t>(k) * R + r]), g1);
                }
                for (int k = 0; k < kNopeD; ++k) {
                    gq = fmaf(sh_qnu[k], __bfloat162float(dwq_h[static_cast<size_t>(k) * R + r]), gq);
                }
                sh_gact[r] = detail::silu_f32(g1) * gq;
            }

            float ss_ol = olin0 * olin0 + ((D == 256) ? (olin1 * olin1) : 0.0f);
            ss_ol = detail::warp_reduce_sum(ss_ol);
            if ((tid & 31) == 0) sh_red[tid >> 5] = ss_ol;
            __syncthreads();
            if (tid < 32) {
                float tot = (tid < 4) ? sh_red[tid] : 0.0f;
                tot = detail::warp_reduce_sum(tot);
                if (tid == 0) sh_red[0] = sqrtf(tot / static_cast<float>(D) + 1e-6f);
            }
            __syncthreads();

            const float ol_rms = sh_red[0];
            const __nv_bfloat16* dw2_h = dyno_w2 + static_cast<size_t>(hq) * (R * D);
            float do0 = 0.0f, do1 = 0.0f;
            for (int r = 0; r < R; ++r) {
                const float gr = sh_gact[r];
                const __nv_bfloat16* wrow = dw2_h + static_cast<size_t>(r) * D;
                do0 = fmaf(gr, __bfloat162float(wrow[tid]), do0);
                if constexpr (D == 256) do1 = fmaf(gr, __bfloat162float(wrow[tid + 128]), do1);
            }
            comb0 += detail::tanh_clamped(do0) * ol_rms;
            if constexpr (D == 256) comb1 += detail::tanh_clamped(do1) * ol_rms;
        }
    }

    if (gate != nullptr) {
        const size_t g_base = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D)
            : base;
        comb0 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_base + tid])));
        if constexpr (D == 256) {
            comb1 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_base + tid + 128])));
        }
    }

    if constexpr (!FUSE_H64_ROT) {
        Y_out[base + tid] = __float2bfloat16(comb0);
        if constexpr (D == 256) Y_out[base + tid + 128] = __float2bfloat16(comb1);
    } else {
        __syncthreads();
        sh_gact[tid] = comb0;
        if constexpr (D == 256) sh_gact[tid + 128] = comb1;
        __syncthreads();
        const int warp = tid >> 5;
        const int lane = tid & 31;
        constexpr int kActiveWarps = D / 64;
        if (warp < kActiveWarps) {
            const int d0 = warp * 64 + lane * 2;
            float v0 = sh_gact[d0];
            float v1 = sh_gact[d0 + 1];
            qsa_k4v4_detail::wht64_warp_2_unscaled(v0, v1, lane);
            *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(Y_out) + base + d0) =
                __floats2half2_rn(v0 * 0.125f, v1 * 0.125f);
        }
    }
}

// ============================================================================
// 4B. Per-Head Dual-V Combine + Sigmoid Gate + Optional WHT-64 (`O_own + O_donor @ M_v`)
//     Dummy-row NaN-isolated when `d_row_to_slot != nullptr && d_row_to_slot[t] < 0`!
// ============================================================================
template <bool FUSE_H64_ROT, int D = 256>
__global__ void __launch_bounds__(128, 4) lastkv_perhead_combine_gate_kernel(
    const __nv_bfloat16* __restrict__ out_own, // [T, Hq, D]
    const __nv_bfloat16* __restrict__ out_don, // [T, Hq, D]
    const __nv_bfloat16* __restrict__ M_v,     // [Hkv, D, D] row-major (O_don @ M_v)
    const __nv_bfloat16* __restrict__ gate,    // [T, gate_row_stride] (nullable!)
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y_out,         // [T, Hq, D] BF16 (or __half* WHT-64)
    int T, int Hq, int Hkv,
    const int32_t* __restrict__ d_row_to_slot = nullptr
) {
    static_assert(D == 128 || D == 256, "Unsupported head dim D");
    const int row = blockIdx.x;
    if (row >= T * Hq) return;
    const int t   = row / Hq;
    const int hq  = row % Hq;
    const int hkv = hq / (Hq / Hkv);
    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(row) * D;

    if (d_row_to_slot != nullptr && d_row_to_slot[t] < 0) {
        if constexpr (!FUSE_H64_ROT) {
            Y_out[base + tid] = __float2bfloat16(0.0f);
            if constexpr (D == 256) Y_out[base + tid + 128] = __float2bfloat16(0.0f);
        } else {
            auto* yh = reinterpret_cast<__half*>(Y_out);
            yh[base + tid] = __float2half(0.0f);
            if constexpr (D == 256) yh[base + tid + 128] = __float2half(0.0f);
        }
        return;
    }

    __shared__ float sh_od[D];
    sh_od[tid] = __bfloat162float(out_don[base + tid]);
    if constexpr (D == 256) sh_od[tid + 128] = __bfloat162float(out_don[base + tid + 128]);
    __syncthreads();

    const __nv_bfloat16* mv_h = M_v + static_cast<size_t>(hkv) * (D * D);
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = 0; k < D; ++k) {
        const float ok = sh_od[k];
        const __nv_bfloat16* wrow = mv_h + static_cast<size_t>(k) * D;
        a0 = fmaf(ok, __bfloat162float(wrow[tid]), a0);
        if constexpr (D == 256) a1 = fmaf(ok, __bfloat162float(wrow[tid + 128]), a1);
    }
    float comb0 = __bfloat162float(out_own[base + tid]) + a0;
    float comb1 = (D == 256) ? (__bfloat162float(out_own[base + tid + 128]) + a1) : 0.0f;

    if (gate != nullptr) {
        const size_t g_base = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D)
            : base;
        comb0 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_base + tid])));
        if constexpr (D == 256) {
            comb1 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_base + tid + 128])));
        }
    }

    if constexpr (!FUSE_H64_ROT) {
        Y_out[base + tid] = __float2bfloat16(comb0);
        if constexpr (D == 256) Y_out[base + tid + 128] = __float2bfloat16(comb1);
    } else {
        __syncthreads();
        sh_od[tid] = comb0;
        if constexpr (D == 256) sh_od[tid + 128] = comb1;
        __syncthreads();
        const int warp = tid >> 5;
        const int lane = tid & 31;
        constexpr int kActiveWarps = D / 64;
        if (warp < kActiveWarps) {
            const int d0 = warp * 64 + lane * 2;
            float v0 = sh_od[d0];
            float v1 = sh_od[d0 + 1];
            qsa_k4v4_detail::wht64_warp_2_unscaled(v0, v1, lane);
            *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(Y_out) + base + d0) =
                __floats2half2_rn(v0 * 0.125f, v1 * 0.125f);
        }
    }
}

// ============================================================================
// 5. High-Level Unified Solo LastKV Consumer Attention Launcher (ALL 4 Flagship Geometries)
// ============================================================================
template <bool FUSE_H64_ROT, int D = 256, int ROPE_D = 64>
inline void launch_lastkv_consumer_attention(
    const __nv_bfloat16*     Q_raw,
    const LastKvCacheView&   own_kv,
    const LastKvCacheView&   donor_kv,
    const LastKvAdapterDesc& adapter,
    const LastKvZoneConfig&  zone,
    const LastKvScratchView& ws,
    const int32_t*           pos_ids,
    const int32_t*           sparse_blocks,
    int                      B_budget,
    const __nv_bfloat16*     gate,
    int                      gate_row_stride,
    __nv_bfloat16*           Y_out,
    int T, int Hq, int Hkv,
    cudaStream_t stream = nullptr,
    float attn_scale_override = 0.0f
) {
    if (T <= 0) return;
    constexpr int kNopeD = D - ROPE_D;
    const float scale = (attn_scale_override > 0.0f)
        ? attn_scale_override
        : (1.0f / std::sqrt(static_cast<float>(D)));
    const int max_splits = (ws.splits_cap < kLastKvMaxSplits) ? ws.splits_cap : kLastKvMaxSplits;
    const int num_splits = (T <= ws.dec_T_cap && max_splits > 1) ? max_splits : 1;
    const dim3 attn_grid(T, (Hq + 3) / 4, num_splits);

    if (adapter.cross_head) {
        const bool do_dynq = (kNopeD > 0) && adapter.has_dyn && adapter.dynq_w1 != nullptr &&
                             adapter.dynq_w3 != nullptr && adapter.dynq_w2 != nullptr && adapter.dyn_rank > 0;
        lastkv_xhdual_q_linear_kernel<D, ROPE_D><<<T * Hq, 128, 0, stream>>>(
            Q_raw, adapter.mk_rope_a, adapter.mk_rope_b, adapter.mk_nope,
            ws.qn_u, ws.qn_flat, ws.q_hi0, ws.q_hi1, T, Hq, do_dynq, nullptr);
        if constexpr (kNopeD > 0) {
            if (do_dynq) {
                lastkv_xhdual_dynq_pack_kernel<D, ROPE_D><<<T * Hq, 128, 0, stream>>>(
                    Q_raw, ws.qn_u, ws.qn_flat, adapter.mk_rope_a, adapter.mk_rope_b,
                    adapter.dynq_w1, adapter.dynq_w3, adapter.dynq_w2,
                    ws.q_hi0, ws.q_hi1, T, Hq, adapter.dyn_rank, nullptr);
            }
        }

        auto launch_attn = [&]<LastKvStorageKind FMT>() {
            lastkv_attn_splitk_kernel<FMT, true, D><<<attn_grid, 128, 0, stream>>>(
                Q_raw, ws.q_hi0, ws.q_hi1, own_kv, donor_kv, pos_ids, sparse_blocks, B_budget,
                adapter.alpha_k, adapter.alpha_v, zone,
                ws.part_own, ws.part_h0, ws.part_h1, ws.part_lse,
                ws.out_own, ws.out_h0, ws.out_h1, T, Hq, Hkv, num_splits, scale);
        };
        switch (donor_kv.kind) {
            case LastKvStorageKind::BF16:   launch_attn.template operator()<LastKvStorageKind::BF16>(); break;
            case LastKvStorageKind::K8V8:   launch_attn.template operator()<LastKvStorageKind::K8V8>(); break;
            case LastKvStorageKind::K4V4:   launch_attn.template operator()<LastKvStorageKind::K4V4>(); break;
            case LastKvStorageKind::NVFP4:  launch_attn.template operator()<LastKvStorageKind::NVFP4>(); break;
            case LastKvStorageKind::DEFECT: launch_attn.template operator()<LastKvStorageKind::DEFECT>(); break;
        }
        if (num_splits > 1) {
            lastkv_attn_reduce_kernel<true, D><<<T * Hq, 128, 0, stream>>>(
                ws.part_own, ws.part_h0, ws.part_h1, ws.part_lse,
                ws.out_own, ws.out_h0, ws.out_h1, T, Hq, num_splits);
        }
        const bool do_dyno = (kNopeD > 0) && adapter.has_dyn && adapter.dyno_w1 != nullptr &&
                             adapter.dyno_wq != nullptr && adapter.dyno_w2 != nullptr && adapter.dyn_rank > 0;
        lastkv_xhdual_combine_gate_kernel<FUSE_H64_ROT, D, ROPE_D><<<T * Hq, 128, 0, stream>>>(
            ws.out_own, ws.out_h0, ws.out_h1, ws.qn_u, adapter.mv,
            adapter.dyno_w1, adapter.dyno_wq, adapter.dyno_w2,
            gate, gate_row_stride, Y_out, T, Hq, adapter.dyn_rank, do_dyno, nullptr);
    } else {
        lastkv_perhead_dual_q_kernel<D><<<T * Hq, 128, 0, stream>>>(
            Q_raw, adapter.mk_nope, ws.q_hi0, T, Hq, Hkv, nullptr);
        auto launch_attn = [&]<LastKvStorageKind FMT>() {
            lastkv_attn_splitk_kernel<FMT, false, D><<<attn_grid, 128, 0, stream>>>(
                Q_raw, ws.q_hi0, nullptr, own_kv, donor_kv, pos_ids, sparse_blocks, B_budget,
                adapter.alpha_k, adapter.alpha_v, zone,
                ws.part_own, ws.part_h0, ws.part_h1, ws.part_lse,
                ws.out_own, ws.out_h0, ws.out_h1, T, Hq, Hkv, num_splits, scale);
        };
        switch (donor_kv.kind) {
            case LastKvStorageKind::BF16:   launch_attn.template operator()<LastKvStorageKind::BF16>(); break;
            case LastKvStorageKind::K8V8:   launch_attn.template operator()<LastKvStorageKind::K8V8>(); break;
            case LastKvStorageKind::K4V4:   launch_attn.template operator()<LastKvStorageKind::K4V4>(); break;
            case LastKvStorageKind::NVFP4:  launch_attn.template operator()<LastKvStorageKind::NVFP4>(); break;
            case LastKvStorageKind::DEFECT: launch_attn.template operator()<LastKvStorageKind::DEFECT>(); break;
        }
        if (num_splits > 1) {
            lastkv_attn_reduce_kernel<false, D><<<T * Hq, 128, 0, stream>>>(
                ws.part_own, ws.part_h0, ws.part_h1, ws.part_lse,
                ws.out_own, ws.out_h0, ws.out_h1, T, Hq, num_splits);
        }
        lastkv_perhead_combine_gate_kernel<FUSE_H64_ROT, D><<<T * Hq, 128, 0, stream>>>(
            ws.out_own, ws.out_h0, adapter.mv, gate, gate_row_stride, Y_out, T, Hq, Hkv, nullptr);
    }
}

// 5B. High-Level Dedicated Nano Per-Token Split MQA Consumer Attention Launcher
inline void launch_lastkv_nano_consumer_attention(
    const __nv_bfloat16*       Q_raw,
    const LastKvNanoCacheDesc& own_kv,
    const LastKvNanoCacheDesc& donor_kv,
    const LastKvAdapterDesc&   adapter,
    const LastKvZoneConfig&    zone,
    const LastKvScratchView&   ws,
    const int32_t*             pos_ids,
    const int32_t*             sparse_tok_ids,
    int                        topk,
    __nv_bfloat16*             Y_out,
    int T, int Hq,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || Hq <= 0) return;
    constexpr int D = 256;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int max_splits = (ws.splits_cap < kLastKvMaxSplits) ? ws.splits_cap : kLastKvMaxSplits;
    const int num_splits = (T <= ws.dec_T_cap && max_splits > 1) ? max_splits : 1;
    const dim3 attn_grid(T, (Hq + 3) / 4, num_splits);

    lastkv_perhead_dual_q_kernel<D><<<T * Hq, 128, 0, stream>>>(
        Q_raw, adapter.mk_nope, ws.q_hi0, T, Hq, /*Hkv=*/1, nullptr);

    auto launch_attn = [&]<LastKvStorageKind FMT>() {
        lastkv_nano_mqa_attn_splitk_kernel<FMT><<<attn_grid, 128, 0, stream>>>(
            Q_raw, ws.q_hi0, own_kv, donor_kv, pos_ids, sparse_tok_ids, topk,
            adapter.alpha_k, adapter.alpha_v, zone,
            ws.part_own, ws.part_h0, ws.part_lse,
            ws.out_own, ws.out_h0, T, Hq, num_splits, scale);
    };
    switch (donor_kv.kind) {
        case LastKvStorageKind::BF16:   launch_attn.template operator()<LastKvStorageKind::BF16>(); break;
        case LastKvStorageKind::K8V8:   launch_attn.template operator()<LastKvStorageKind::K8V8>(); break;
        case LastKvStorageKind::K4V4:   launch_attn.template operator()<LastKvStorageKind::K4V4>(); break;
        case LastKvStorageKind::NVFP4:  launch_attn.template operator()<LastKvStorageKind::NVFP4>(); break;
        case LastKvStorageKind::DEFECT: launch_attn.template operator()<LastKvStorageKind::DEFECT>(); break;
    }
    if (num_splits > 1) {
        lastkv_attn_reduce_kernel<false, D><<<T * Hq, 128, 0, stream>>>(
            ws.part_own, ws.part_h0, nullptr, ws.part_lse,
            ws.out_own, ws.out_h0, nullptr, T, Hq, num_splits);
    }
    lastkv_perhead_combine_gate_kernel<false, D><<<T * Hq, 128, 0, stream>>>(
        ws.out_own, ws.out_h0, adapter.mv, nullptr, 0, Y_out, T, Hq, /*Hkv=*/1, nullptr);
}

// ============================================================================
// 6. Batched Paged-KV LastKV Kernels (`c=1..64`, VmmPagedBlockPool Donor + O(1) Own Ring)
// ============================================================================

// 6A. Batched Fused Q/K RMSNorm + IMRoPE + Per-Slot O(1) `sliding_1c` Own-Ring Scatter
template <LastKvStorageKind FMT, int D = 256, int ROPE_D = 64>
__global__ void __launch_bounds__(32, 8) lastkv_batch_own_ring_scatter_kernel(
    const __nv_bfloat16* __restrict__ QG_in,         // [B_tok, 2*Hq*D]
    const __nv_bfloat16* __restrict__ KV_in,         // [B_tok, 2*Hkv*D]
    __nv_bfloat16* __restrict__       Q_out,         // [B_tok, Hq, D]
    const float* __restrict__         q_gamma,       // [D]
    const float* __restrict__         k_gamma,       // [D]
    LastKvBatchOwnRingDesc            own_ring,
    const int32_t* __restrict__       d_row_to_slot, // [B_tok], < 0 => dummy row
    const int32_t* __restrict__       d_pos_ids,     // [B_tok]
    int B_tok, int Hq, int Hkv, float rope_theta, float eps
) {
    static_assert(D == 256, "Batched Qwen4 own-ring scatter expects D == 256");
    using Pack = detail::PackedBf16Vec<D>;

    const int row  = blockIdx.x;
    const int hidx = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    if (row >= B_tok) return;

    const int slot_id = d_row_to_slot[row];
    if (slot_id < 0 || (own_ring.max_slots > 0 && slot_id >= own_ring.max_slots)) return;

    const int pos = d_pos_ids[row];
    if (pos < 0) return;

    auto apply_warp_rmsnorm_rope = [&](float (&x)[8], const float* gamma) {
        float ss = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) ss = fmaf(x[c], x[c], ss);
        ss = detail::warp_reduce_sum(ss);
        const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float gw = (gamma != nullptr) ? __ldg(gamma + lane * 8 + c) : 1.0f;
            x[c] *= inv * gw;
        }
        if constexpr (ROPE_D == 64) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float peer = __shfl_xor_sync(0xffffffffu, x[c], 4);
                if (lane < 8) {
                    const int pi = (lane & 3) * 8 + c;
                    const double inv_f = detail::rope_inv_freq_f64<64>(pi, rope_theta);
                    float sn, cs;
                    qsa_defect::detail::rope_sincos_2m_safe(pos, inv_f, sn, cs);
                    const bool is_lo = (lane < 4);
                    const float x0 = is_lo ? x[c] : peer;
                    const float x1 = is_lo ? peer : x[c];
                    x[c] = is_lo ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
                }
            }
        }
    };

    if (hidx < Hq) {
        const size_t src_off = static_cast<size_t>(row) * (2 * Hq * D) + static_cast<size_t>(hidx) * D + lane * 8;
        float qv[8];
        Pack::unpack(Pack::load(QG_in + src_off), qv);
        apply_warp_rmsnorm_rope(qv, q_gamma);
        typename Pack::Storage qs;
        Pack::pack(qv, qs);
        Pack::store(Q_out + (static_cast<size_t>(row) * Hq + hidx) * D + lane * 8, qs);
        return;
    }

    const int hkv = hidx - Hq;
    if (hkv >= Hkv || own_ring.own_cap_pages <= 0 || KV_in == nullptr) return;

    const int lp  = pos >> 9;
    const int tp  = pos & 511;
    const int blk = tp >> 2;
    const int sub = tp & 3;
    uint8_t* sub0_p = own_ring.slot_page_sub0(slot_id, lp);
    uint8_t* sub1_p = own_ring.slot_page_sub1(slot_id, lp);
    if (sub0_p == nullptr) return;
    if constexpr (FMT != LastKvStorageKind::DEFECT) {
        if (sub1_p == nullptr) return;
    }

    const size_t kv_row_base = static_cast<size_t>(row) * (2 * Hkv * D);
    float kf[8], vf[8];
    Pack::unpack(Pack::load(KV_in + kv_row_base + static_cast<size_t>(hkv) * D + lane * 8), kf);
    Pack::unpack(Pack::load(KV_in + kv_row_base + static_cast<size_t>(Hkv + hkv) * D + lane * 8), vf);
    apply_warp_rmsnorm_rope(kf, k_gamma);

    const size_t blk_in_page = static_cast<size_t>(hkv) * 128ULL + static_cast<size_t>(blk);

    if constexpr (FMT == LastKvStorageKind::BF16) {
        typename Pack::Storage ks, vs;
        Pack::pack(kf, ks);
        Pack::pack(vf, vs);
        const size_t off = (static_cast<size_t>(hkv) * 512ULL + static_cast<size_t>(tp)) * 256ULL + lane * 8;
        Pack::store(reinterpret_cast<__nv_bfloat16*>(sub0_p) + off, ks);
        Pack::store(reinterpret_cast<__nv_bfloat16*>(sub1_p) + off, vs);
    } else if constexpr (FMT == LastKvStorageKind::K8V8) {
        float ka = 0.0f, va = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) { ka = fmaxf(ka, fabsf(kf[c])); va = fmaxf(va, fabsf(vf[c])); }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, o));
            va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, o));
        }
        const float ksc = fmaxf(ka / 127.0f, 1e-8f);
        const float vsc = fmaxf(va / 127.0f, 1e-8f);
        const float ik = 1.0f / ksc, iv = 1.0f / vsc;
        uint32_t* bptr = reinterpret_cast<uint32_t*>(sub0_p) + blk_in_page * 512ULL;
        float*    sptr = reinterpret_cast<float*>(sub1_p) + blk_in_page * 8ULL;
        if (lane == 0) { sptr[sub] = ksc; sptr[4 + sub] = vsc; }
        uint32_t w0 = 0u, w1 = 0u;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int q0 = max(-127, min(127, __float2int_rn(kf[c] * ik)));
            const int q1 = max(-127, min(127, __float2int_rn(kf[c + 4] * ik)));
            w0 |= (static_cast<uint32_t>(q0 & 0xFF) << (c * 8));
            w1 |= (static_cast<uint32_t>(q1 & 0xFF) << (c * 8));
        }
        bptr[sub * 64 + lane * 2 + 0] = w0;
        bptr[sub * 64 + lane * 2 + 1] = w1;
        uint8_t* vbytes = reinterpret_cast<uint8_t*>(bptr + 256);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int8_t vq = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf[c] * iv))));
            vbytes[(lane * 8 + c) * 4 + sub] = static_cast<uint8_t>(vq);
        }
    } else if constexpr (FMT == LastKvStorageKind::K4V4) {
        qsa_k4v4_detail::wht256_warp_8(kf, lane, 1.0f);
        qsa_k4v4_detail::wht256_warp_8(vf, lane, 1.0f);
        const float ksc = qsa_k4v4_detail::compute_k4v4_scale_warp_8(kf);
        const float vsc = qsa_k4v4_detail::compute_k4v4_scale_warp_8(vf);
        uint32_t* bptr = reinterpret_cast<uint32_t*>(sub0_p) + blk_in_page * 256ULL;
        float*    sptr = reinterpret_cast<float*>(sub1_p) + blk_in_page * 8ULL;
        if (lane == 0) { sptr[sub] = ksc; sptr[4 + sub] = vsc; }
        bptr[sub * 32 + lane]       = qsa_k4v4_detail::pack8_s4_interleaved(kf, 1.0f / ksc);
        bptr[128 + sub * 32 + lane] = qsa_k4v4_detail::pack8_s4_interleaved(vf, 1.0f / vsc);
    } else if constexpr (FMT == LastKvStorageKind::NVFP4) {
        float ka = 0.0f, va = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) { ka = fmaxf(ka, fabsf(kf[c])); va = fmaxf(va, fabsf(vf[c])); }
        const float ka16 = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, 1));
        const float va16 = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, 1));
        float kat = ka16, vat = va16;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            kat = fmaxf(kat, __shfl_xor_sync(0xffffffffu, kat, o));
            vat = fmaxf(vat, __shfl_xor_sync(0xffffffffu, vat, o));
        }
        const float ks2 = fmaxf(kat / (6.0f * 448.0f), 1e-12f);
        const float vs2 = fmaxf(vat / (6.0f * 448.0f), 1e-12f);
        uint32_t* bptr = reinterpret_cast<uint32_t*>(sub0_p) + blk_in_page * 288ULL;
        float*    sptr = reinterpret_cast<float*>(sub1_p) + blk_in_page * 8ULL;
        if (lane == 0) { sptr[sub] = ks2; sptr[4 + sub] = vs2; }
        const uint8_t ks1_b = qsa_nvfp4::detail::f32_to_e4m3fn_rn(fmaxf(ka16 / (6.0f * ks2), 1e-6f));
        const uint8_t vs1_b = qsa_nvfp4::detail::f32_to_e4m3fn_rn(fmaxf(va16 / (6.0f * vs2), 1e-6f));
        const float keff = fmaxf(qsa_nvfp4::detail::e4m3fn_to_f32(ks1_b) * ks2, 1e-12f);
        const float veff = fmaxf(qsa_nvfp4::detail::e4m3fn_to_f32(vs1_b) * vs2, 1e-12f);
        bptr[sub * 32 + lane]       = qsa_nvfp4::detail::pack8_e2m1_u32(kf, 1.0f / keff);
        bptr[128 + sub * 32 + lane] = qsa_nvfp4::detail::pack8_e2m1_u32(vf, 1.0f / veff);
        const uint32_t kb = static_cast<uint32_t>(ks1_b);
        const uint32_t vb = static_cast<uint32_t>(vs1_b);
        const uint32_t kb1 = __shfl_xor_sync(0xffffffffu, kb, 2);
        const uint32_t kb2 = __shfl_xor_sync(0xffffffffu, kb, 4);
        const uint32_t kb3 = __shfl_xor_sync(0xffffffffu, kb, 6);
        const uint32_t vb1 = __shfl_xor_sync(0xffffffffu, vb, 2);
        const uint32_t vb2 = __shfl_xor_sync(0xffffffffu, vb, 4);
        const uint32_t vb3 = __shfl_xor_sync(0xffffffffu, vb, 6);
        if ((lane & 7) == 0) {
            const int widx = lane >> 3;
            bptr[256 + sub * 4 + widx] = kb | (kb1 << 8) | (kb2 << 16) | (kb3 << 24);
            bptr[272 + sub * 4 + widx] = vb | (vb1 << 8) | (vb2 << 16) | (vb3 << 24);
        }
    } else { // DEFECT Mode 0
        qsa_defect::detail::apply_rademacher_8(kf, lane * 8);
        qsa_defect::detail::wht128_half_warp_8(kf, lane, 1.0f);
        qsa_defect::detail::apply_rademacher_8(vf, lane * 8);
        qsa_defect::detail::wht128_half_warp_8(vf, lane, 1.0f);
        const float krms = qsa_defect::detail::compute_rms_half128(kf);
        const float vrms = qsa_defect::detail::compute_rms_half128(vf);
        const float krms_hi = __shfl_sync(0xffffffffu, krms, 16);
        const float vrms_hi = __shfl_sync(0xffffffffu, vrms, 16);
        uint32_t* bptr = reinterpret_cast<uint32_t*>(sub0_p) + blk_in_page * 136ULL;
        if (lane == 0) {
            bptr[128 + sub * 2 + 0] = qsa_defect::detail::pack_f2_half2_u32(krms, krms_hi);
            bptr[128 + sub * 2 + 1] = qsa_defect::detail::pack_f2_half2_u32(vrms, vrms_hi);
        }
        qsa_defect::detail::store_warp_u16_as_u32x16(
            bptr + sub * 16, qsa_defect::detail::pack8_lm2(kf, 1.0f / krms), lane);
        qsa_defect::detail::store_warp_u16_as_u32x16(
            bptr + 64 + sub * 16, qsa_defect::detail::pack8_lm2(vf, 1.0f / vrms), lane);
    }
}

// 6B. Batched Paged-KV LastKV Online-Softmax Attention Kernel (Donor VmmPagedBlockPool + Own Ring)
template <LastKvStorageKind FMT, bool XHDUAL, int D = 256>
__global__ void __launch_bounds__(128, 3) lastkv_batch_attn_splitk_kernel(
    const __nv_bfloat16* __restrict__ Q_raw,            // [B_tok, Hq, D]
    const __nv_bfloat16* __restrict__ Q_hi0,            // [B_tok, Hq, D]
    const __nv_bfloat16* __restrict__ Q_hi1,            // [B_tok, Hq, D]
    LastKvBatchOwnRingDesc            own_ring,
    LastKvBatchPagedPoolDesc          donor_pool,
    const int32_t* __restrict__       d_row_to_slot,    // [B_tok], < 0 => dummy padded row
    const int32_t* __restrict__       d_pos_ids,        // [B_tok]
    const int32_t* __restrict__       d_batch_start_pos,// [B_tok] or nullptr (nullptr => d_pos_ids[row])
    const int32_t* __restrict__       sparse_blocks,    // [B_tok, B_budget] or nullptr
    int                               B_budget,
    const float* __restrict__         alpha_k,          // [Hkv]
    const float* __restrict__         alpha_v,          // [Hkv]
    LastKvZoneConfig                  zone,
    float* __restrict__               part_own,         // [splits, B_tok, Hq, D]
    float* __restrict__               part_h0,          // [splits, B_tok, Hq, D]
    float* __restrict__               part_h1,          // [splits, B_tok, Hq, D]
    float* __restrict__               part_lse,         // [splits, B_tok, Hq]
    __nv_bfloat16* __restrict__       out_own,          // [B_tok, Hq, D]
    __nv_bfloat16* __restrict__       out_h0,           // [B_tok, Hq, D]
    __nv_bfloat16* __restrict__       out_h1,           // [B_tok, Hq, D]
    int B_tok, int Hq, int Hkv, int num_splits, float scale
) {
    constexpr int kVec = D / 32;
    using Pack = detail::PackedBf16Vec<D>;

    const int t        = blockIdx.x;
    const int hq_base  = blockIdx.y * 4;
    const int split_id = blockIdx.z;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int hq       = hq_base + warp;
    if (t >= B_tok || hq >= Hq) return;

    const bool has_own_kv = (zone.own_cap_pages > 0 && own_ring.own_cap_pages > 0);
    const int slot_id = d_row_to_slot[t];
    const bool bad_slot = (slot_id < 0)
                       || (donor_pool.max_slots > 0 && slot_id >= donor_pool.max_slots)
                       || (has_own_kv && own_ring.max_slots > 0 && slot_id >= own_ring.max_slots);
    const int q_pos = bad_slot ? -1 : d_pos_ids[t];
    if (bad_slot || q_pos < 0) {
        if (num_splits == 1) {
            const size_t dst_off = (static_cast<size_t>(t) * Hq + hq) * D + lane * kVec;
            const auto z = Pack::zero();
            Pack::store(out_own + dst_off, z);
            Pack::store(out_h0  + dst_off, z);
            if constexpr (XHDUAL) Pack::store(out_h1 + dst_off, z);
        } else if (lane == 0) {
            const size_t p_row = (static_cast<size_t>(split_id) * B_tok + t) * Hq + hq;
            part_lse[p_row] = -1.0e30f;
        }
        return;
    }

    const int g    = Hq / Hkv;
    const int o_kv = hq / g;
    const int batch_start_pos = (d_batch_start_pos != nullptr) ? d_batch_start_pos[t] : q_pos;
    const int total_blks = (q_pos + 4) >> 2;
    const bool use_sparse = (sparse_blocks != nullptr && B_budget > 0 && total_blks > B_budget);
    const int n_blks = use_sparse ? B_budget : total_blks;
    const int32_t* sp_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * B_budget) : nullptr;

    int own_cut = 0;
    int prev_cut = 0;
    if (!has_own_kv) {
        own_cut  = q_pos + 1;
        prev_cut = q_pos + 1;
    } else if (zone.prev_chunk_mode == 0) {
        own_cut  = (zone.chunk_size > 0) ? ((q_pos / zone.chunk_size) * zone.chunk_size) : (q_pos + 1);
        prev_cut = (zone.chunk_size > 0) ? max(own_cut - zone.chunk_size, 0) : own_cut;
    } else if (zone.prev_chunk_mode == 1) {
        own_cut  = (zone.chunk_size > 0) ? max(q_pos - zone.chunk_size + 1, 0) : (q_pos + 1);
        prev_cut = own_cut;
    } else {
        own_cut  = (zone.chunk_size > 0) ? max(q_pos - zone.chunk_size + 1, 0) : (q_pos + 1);
        prev_cut = (zone.chunk_size > 0) ? max(q_pos - 2 * zone.chunk_size + 1, 0) : own_cut;
    }

    const float ak = (zone.prev_chunk_mode != 1 && alpha_k != nullptr) ? alpha_k[o_kv] : 0.0f;
    const float av = (zone.prev_chunk_mode != 1 && alpha_v != nullptr) ? alpha_v[o_kv] : 0.0f;

    const size_t q_off = (static_cast<size_t>(t) * Hq + hq) * D + lane * kVec;
    typename Pack::Storage q_own_s, q_h0_s, q_h1_s;
    {
        float tmp[kVec];
        Pack::unpack(Pack::load(Q_raw + q_off), tmp);
        detail::transform_to_kv_space<FMT, D>(tmp, lane);
        Pack::pack(tmp, q_own_s);

        Pack::unpack(Pack::load(Q_hi0 + q_off), tmp);
        detail::transform_to_kv_space<FMT, D>(tmp, lane);
        Pack::pack(tmp, q_h0_s);

        if constexpr (XHDUAL) {
            Pack::unpack(Pack::load(Q_hi1 + q_off), tmp);
            detail::transform_to_kv_space<FMT, D>(tmp, lane);
            Pack::pack(tmp, q_h1_s);
        } else {
            q_h1_s = Pack::zero();
        }
    }

    float acc_own[kVec];
    float acc_h0[kVec];
    float acc_h1[kVec];
    #pragma unroll
    for (int c = 0; c < kVec; ++c) {
        acc_own[c] = 0.0f;
        acc_h0[c]  = 0.0f;
        acc_h1[c]  = 0.0f;
    }
    float m_i = -1.0e20f;
    float l_i = 0.0f;

    const int blk_per_split = (n_blks + num_splits - 1) / num_splits;
    const int b_beg = split_id * blk_per_split;
    const int b_end = min(n_blks, b_beg + blk_per_split);

    for (int bi = b_beg; bi < b_end; ++bi) {
        const int blk_id = use_sparse ? sp_row[bi] : bi;
        if (blk_id < 0 || blk_id >= kLastKvMaxBlockId) continue;
        const int base_pos = blk_id << 2;
        if (base_pos > q_pos) continue;
        const int max_sub = min(4, q_pos - base_pos + 1);
        const int lp = base_pos >> 9;

        const int32_t don_phys = donor_pool.lookup_page(slot_id, lp);
        const uint8_t* don_sub0 = (don_phys >= 0) ? donor_pool.page_sub0(don_phys) : nullptr;
        const uint8_t* don_sub1 = (don_phys >= 0) ? donor_pool.page_sub1(don_phys) : nullptr;
        const uint8_t* own_sub0 = has_own_kv ? own_ring.slot_page_sub0(slot_id, lp) : nullptr;
        const uint8_t* own_sub1 = has_own_kv ? own_ring.slot_page_sub1(slot_id, lp) : nullptr;

        for (int sub = 0; sub < max_sub; ++sub) {
            const int tok_pos = base_pos + sub;
            const int tok_in_page = tok_pos & 511;

            bool is_cur = false;
            if (has_own_kv) {
                is_cur = (tok_pos >= own_cut);
                if (zone.donor_after_consumer && tok_pos >= batch_start_pos) is_cur = true;
                if (zone.sink_tokens > 0 && tok_pos < zone.sink_tokens) is_cur = true;
            }
            const bool is_prev = (has_own_kv && zone.prev_chunk_mode != 1 && !is_cur && tok_pos >= prev_cut);

            // Fail-safe null-page guards (never dereference unmapped donor or own pages!)
            if (!is_cur && don_phys < 0) continue;
            if ((is_cur || is_prev) && (!has_own_kv || own_sub0 == nullptr)) continue;
            if constexpr (FMT != LastKvStorageKind::DEFECT) {
                if ((is_cur || is_prev) && own_sub1 == nullptr) continue;
            }

            float kv_buf[kVec];
            float score = 0.0f;
            if (is_cur) {
                detail::load_kv_page_token_vec<FMT, D>(own_sub0, own_sub1, tok_in_page, o_kv, lane, false, kv_buf);
                score = Pack::dot_warp(q_own_s, kv_buf) * scale;
            } else if (!is_prev) {
                if constexpr (XHDUAL) {
                    detail::load_kv_page_token_vec<FMT, D>(don_sub0, don_sub1, tok_in_page, 0, lane, false, kv_buf);
                    const float s0 = Pack::dot_warp(q_h0_s, kv_buf);
                    detail::load_kv_page_token_vec<FMT, D>(don_sub0, don_sub1, tok_in_page, 1, lane, false, kv_buf);
                    const float s1 = Pack::dot_warp(q_h1_s, kv_buf);
                    score = (s0 + s1) * scale;
                } else {
                    detail::load_kv_page_token_vec<FMT, D>(don_sub0, don_sub1, tok_in_page, o_kv, lane, false, kv_buf);
                    score = Pack::dot_warp(q_h0_s, kv_buf) * scale;
                }
            } else {
                detail::load_kv_page_token_vec<FMT, D>(own_sub0, own_sub1, tok_in_page, o_kv, lane, false, kv_buf);
                const float s_own = Pack::dot_warp(q_own_s, kv_buf);
                float s_don = 0.0f;
                if constexpr (XHDUAL) {
                    detail::load_kv_page_token_vec<FMT, D>(don_sub0, don_sub1, tok_in_page, 0, lane, false, kv_buf);
                    s_don = Pack::dot_warp(q_h0_s, kv_buf);
                    detail::load_kv_page_token_vec<FMT, D>(don_sub0, don_sub1, tok_in_page, 1, lane, false, kv_buf);
                    s_don += Pack::dot_warp(q_h1_s, kv_buf);
                } else {
                    detail::load_kv_page_token_vec<FMT, D>(don_sub0, don_sub1, tok_in_page, o_kv, lane, false, kv_buf);
                    s_don = Pack::dot_warp(q_h0_s, kv_buf);
                }
                score = ((1.0f - ak) * s_don + ak * s_own) * scale;
            }

            const float m_new = fmaxf(m_i, score);
            const float alpha = __expf(m_i - m_new);
            const float prob  = __expf(score - m_new);
            l_i = l_i * alpha + prob;
            m_i = m_new;

            #pragma unroll
            for (int c = 0; c < kVec; ++c) {
                acc_own[c] *= alpha;
                acc_h0[c]  *= alpha;
                if constexpr (XHDUAL) acc_h1[c] *= alpha;
            }

            if (is_cur) {
                detail::load_kv_page_token_vec<FMT, D>(own_sub0, own_sub1, tok_in_page, o_kv, lane, true, kv_buf);
                #pragma unroll
                for (int c = 0; c < kVec; ++c) acc_own[c] = fmaf(prob, kv_buf[c], acc_own[c]);
            } else if (!is_prev) {
                if constexpr (XHDUAL) {
                    detail::load_kv_page_token_vec<FMT, D>(don_sub0, don_sub1, tok_in_page, 0, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < kVec; ++c) acc_h0[c] = fmaf(prob, kv_buf[c], acc_h0[c]);
                    detail::load_kv_page_token_vec<FMT, D>(don_sub0, don_sub1, tok_in_page, 1, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < kVec; ++c) acc_h1[c] = fmaf(prob, kv_buf[c], acc_h1[c]);
                } else {
                    detail::load_kv_page_token_vec<FMT, D>(don_sub0, don_sub1, tok_in_page, o_kv, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < kVec; ++c) acc_h0[c] = fmaf(prob, kv_buf[c], acc_h0[c]);
                }
            } else {
                const float p_own = av * prob;
                const float p_don = (1.0f - av) * prob;
                detail::load_kv_page_token_vec<FMT, D>(own_sub0, own_sub1, tok_in_page, o_kv, lane, true, kv_buf);
                #pragma unroll
                for (int c = 0; c < kVec; ++c) acc_own[c] = fmaf(p_own, kv_buf[c], acc_own[c]);
                if constexpr (XHDUAL) {
                    detail::load_kv_page_token_vec<FMT, D>(don_sub0, don_sub1, tok_in_page, 0, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < kVec; ++c) acc_h0[c] = fmaf(p_don, kv_buf[c], acc_h0[c]);
                    detail::load_kv_page_token_vec<FMT, D>(don_sub0, don_sub1, tok_in_page, 1, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < kVec; ++c) acc_h1[c] = fmaf(p_don, kv_buf[c], acc_h1[c]);
                } else {
                    detail::load_kv_page_token_vec<FMT, D>(don_sub0, don_sub1, tok_in_page, o_kv, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < kVec; ++c) acc_h0[c] = fmaf(p_don, kv_buf[c], acc_h0[c]);
                }
            }
        }
    }

    const bool has_val = (l_i > 0.0f);
    const float inv_l = has_val ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int c = 0; c < kVec; ++c) {
        acc_own[c] *= inv_l;
        acc_h0[c]  *= inv_l;
        if constexpr (XHDUAL) acc_h1[c] *= inv_l;
    }
    detail::transform_from_kv_space<FMT, D>(acc_own, lane);
    detail::transform_from_kv_space<FMT, D>(acc_h0, lane);
    if constexpr (XHDUAL) detail::transform_from_kv_space<FMT, D>(acc_h1, lane);

    if (num_splits == 1) {
        const size_t dst_off = (static_cast<size_t>(t) * Hq + hq) * D + lane * kVec;
        typename Pack::Storage u_own, u_h0, u_h1;
        Pack::pack(acc_own, u_own);
        Pack::pack(acc_h0,  u_h0);
        Pack::store(out_own + dst_off, u_own);
        Pack::store(out_h0  + dst_off, u_h0);
        if constexpr (XHDUAL) {
            Pack::pack(acc_h1, u_h1);
            Pack::store(out_h1 + dst_off, u_h1);
        }
    } else {
        const size_t p_row = (static_cast<size_t>(split_id) * B_tok + t) * Hq + hq;
        if (lane == 0) {
            part_lse[p_row] = has_val ? (m_i + __logf(l_i)) : -1.0e30f;
        }
        const size_t p_off = p_row * D + lane * kVec;
        #pragma unroll
        for (int c = 0; c < kVec; ++c) {
            part_own[p_off + c] = acc_own[c];
            part_h0[p_off + c]  = acc_h0[c];
            if constexpr (XHDUAL) part_h1[p_off + c] = acc_h1[c];
        }
    }
}

// 6C. High-Level Batched Paged-KV Own-Ring Scatter Launcher
template <int D = 256, int ROPE_D = 64>
inline void launch_lastkv_batch_own_ring_scatter(
    const __nv_bfloat16*          QG_in,
    const __nv_bfloat16*          KV_in,
    __nv_bfloat16*                Q_out,
    const float*                  q_gamma,
    const float*                  k_gamma,
    const LastKvBatchOwnRingDesc& own_ring,
    const int32_t*                d_row_to_slot,
    const int32_t*                d_pos_ids,
    int B_tok, int Hq, int Hkv,
    float rope_theta, float eps,
    cudaStream_t stream = nullptr
) {
    if (B_tok <= 0 || Hq <= 0) return;
    const int total_heads = Hq + ((own_ring.own_cap_pages > 0 && KV_in != nullptr) ? Hkv : 0);
    const dim3 grid(B_tok, total_heads);
    auto go = [&]<LastKvStorageKind FMT>() {
        lastkv_batch_own_ring_scatter_kernel<FMT, D, ROPE_D><<<grid, 32, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma, own_ring,
            d_row_to_slot, d_pos_ids, B_tok, Hq, Hkv, rope_theta, eps);
    };
    switch (own_ring.kind) {
        case LastKvStorageKind::BF16:   go.template operator()<LastKvStorageKind::BF16>(); break;
        case LastKvStorageKind::K8V8:   go.template operator()<LastKvStorageKind::K8V8>(); break;
        case LastKvStorageKind::K4V4:   go.template operator()<LastKvStorageKind::K4V4>(); break;
        case LastKvStorageKind::NVFP4:  go.template operator()<LastKvStorageKind::NVFP4>(); break;
        case LastKvStorageKind::DEFECT: go.template operator()<LastKvStorageKind::DEFECT>(); break;
    }
}

// 6D. High-Level Batched Paged-KV LastKV Consumer Attention Launcher
template <bool FUSE_H64_ROT, int D = 256, int ROPE_D = 64>
inline void launch_lastkv_batch_consumer_attention(
    const __nv_bfloat16*            Q_raw,
    const LastKvBatchOwnRingDesc&   own_ring,
    const LastKvBatchPagedPoolDesc& donor_pool,
    const LastKvAdapterDesc&        adapter,
    const LastKvZoneConfig&         zone,
    const LastKvScratchView&        ws,
    const int32_t*                  d_row_to_slot,
    const int32_t*                  d_pos_ids,
    const int32_t*                  d_batch_start_pos,
    const int32_t*                  sparse_blocks,
    int                             B_budget,
    const __nv_bfloat16*            gate,
    int                             gate_row_stride,
    __nv_bfloat16*                  Y_out,
    int B_tok, int Hq, int Hkv,
    cudaStream_t stream = nullptr,
    float attn_scale_override = 0.0f
) {
    if (B_tok <= 0) return;
    constexpr int kNopeD = D - ROPE_D;
    const float scale = (attn_scale_override > 0.0f)
        ? attn_scale_override
        : (1.0f / std::sqrt(static_cast<float>(D)));
    const int max_splits = (ws.splits_cap < kLastKvMaxSplits) ? ws.splits_cap : kLastKvMaxSplits;
    const int num_splits = (B_tok <= ws.dec_T_cap && max_splits > 1) ? max_splits : 1;
    const dim3 attn_grid(B_tok, (Hq + 3) / 4, num_splits);

    if (adapter.cross_head) {
        const bool do_dynq = (kNopeD > 0) && adapter.has_dyn && adapter.dynq_w1 != nullptr &&
                             adapter.dynq_w3 != nullptr && adapter.dynq_w2 != nullptr && adapter.dyn_rank > 0;
        lastkv_xhdual_q_linear_kernel<D, ROPE_D><<<B_tok * Hq, 128, 0, stream>>>(
            Q_raw, adapter.mk_rope_a, adapter.mk_rope_b, adapter.mk_nope,
            ws.qn_u, ws.qn_flat, ws.q_hi0, ws.q_hi1, B_tok, Hq, do_dynq, d_row_to_slot);
        if constexpr (kNopeD > 0) {
            if (do_dynq) {
                lastkv_xhdual_dynq_pack_kernel<D, ROPE_D><<<B_tok * Hq, 128, 0, stream>>>(
                    Q_raw, ws.qn_u, ws.qn_flat, adapter.mk_rope_a, adapter.mk_rope_b,
                    adapter.dynq_w1, adapter.dynq_w3, adapter.dynq_w2,
                    ws.q_hi0, ws.q_hi1, B_tok, Hq, adapter.dyn_rank, d_row_to_slot);
            }
        }
        auto launch_attn = [&]<LastKvStorageKind FMT>() {
            lastkv_batch_attn_splitk_kernel<FMT, true, D><<<attn_grid, 128, 0, stream>>>(
                Q_raw, ws.q_hi0, ws.q_hi1, own_ring, donor_pool,
                d_row_to_slot, d_pos_ids, d_batch_start_pos, sparse_blocks, B_budget,
                adapter.alpha_k, adapter.alpha_v, zone,
                ws.part_own, ws.part_h0, ws.part_h1, ws.part_lse,
                ws.out_own, ws.out_h0, ws.out_h1, B_tok, Hq, Hkv, num_splits, scale);
        };
        switch (donor_pool.kind) {
            case LastKvStorageKind::BF16:   launch_attn.template operator()<LastKvStorageKind::BF16>(); break;
            case LastKvStorageKind::K8V8:   launch_attn.template operator()<LastKvStorageKind::K8V8>(); break;
            case LastKvStorageKind::K4V4:   launch_attn.template operator()<LastKvStorageKind::K4V4>(); break;
            case LastKvStorageKind::NVFP4:  launch_attn.template operator()<LastKvStorageKind::NVFP4>(); break;
            case LastKvStorageKind::DEFECT: launch_attn.template operator()<LastKvStorageKind::DEFECT>(); break;
        }
        if (num_splits > 1) {
            lastkv_attn_reduce_kernel<true, D><<<B_tok * Hq, 128, 0, stream>>>(
                ws.part_own, ws.part_h0, ws.part_h1, ws.part_lse,
                ws.out_own, ws.out_h0, ws.out_h1, B_tok, Hq, num_splits);
        }
        const bool do_dyno = (kNopeD > 0) && adapter.has_dyn && adapter.dyno_w1 != nullptr &&
                             adapter.dyno_wq != nullptr && adapter.dyno_w2 != nullptr && adapter.dyn_rank > 0;
        lastkv_xhdual_combine_gate_kernel<FUSE_H64_ROT, D, ROPE_D><<<B_tok * Hq, 128, 0, stream>>>(
            ws.out_own, ws.out_h0, ws.out_h1, ws.qn_u, adapter.mv,
            adapter.dyno_w1, adapter.dyno_wq, adapter.dyno_w2,
            gate, gate_row_stride, Y_out, B_tok, Hq, adapter.dyn_rank, do_dyno, d_row_to_slot);
    } else {
        lastkv_perhead_dual_q_kernel<D><<<B_tok * Hq, 128, 0, stream>>>(
            Q_raw, adapter.mk_nope, ws.q_hi0, B_tok, Hq, Hkv, d_row_to_slot);
        auto launch_attn = [&]<LastKvStorageKind FMT>() {
            lastkv_batch_attn_splitk_kernel<FMT, false, D><<<attn_grid, 128, 0, stream>>>(
                Q_raw, ws.q_hi0, nullptr, own_ring, donor_pool,
                d_row_to_slot, d_pos_ids, d_batch_start_pos, sparse_blocks, B_budget,
                adapter.alpha_k, adapter.alpha_v, zone,
                ws.part_own, ws.part_h0, ws.part_h1, ws.part_lse,
                ws.out_own, ws.out_h0, ws.out_h1, B_tok, Hq, Hkv, num_splits, scale);
        };
        switch (donor_pool.kind) {
            case LastKvStorageKind::BF16:   launch_attn.template operator()<LastKvStorageKind::BF16>(); break;
            case LastKvStorageKind::K8V8:   launch_attn.template operator()<LastKvStorageKind::K8V8>(); break;
            case LastKvStorageKind::K4V4:   launch_attn.template operator()<LastKvStorageKind::K4V4>(); break;
            case LastKvStorageKind::NVFP4:  launch_attn.template operator()<LastKvStorageKind::NVFP4>(); break;
            case LastKvStorageKind::DEFECT: launch_attn.template operator()<LastKvStorageKind::DEFECT>(); break;
        }
        if (num_splits > 1) {
            lastkv_attn_reduce_kernel<false, D><<<B_tok * Hq, 128, 0, stream>>>(
                ws.part_own, ws.part_h0, ws.part_h1, ws.part_lse,
                ws.out_own, ws.out_h0, ws.out_h1, B_tok, Hq, num_splits);
        }
        lastkv_perhead_combine_gate_kernel<FUSE_H64_ROT, D><<<B_tok * Hq, 128, 0, stream>>>(
            ws.out_own, ws.out_h0, adapter.mv, gate, gate_row_stride, Y_out, B_tok, Hq, Hkv, d_row_to_slot);
    }
}

} // namespace optc::kernels::qsa_lastkv
