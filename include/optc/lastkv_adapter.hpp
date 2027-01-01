#pragma once
// 4-Model Cross-Layer KV Sharing (LastKV) Adapter Contract, Validator & Batched Paged-KV API
// (`include/optc/lastkv_adapter.hpp`)
//
// ZERO `kernels/*.cuh` includes — pure C++20 header defining:
//   1. Flagship 4-Model Geometry Contract:
//        - <256,  64>: Qwen4 35B (10 QSA -> 1 donor) & Flash-Next 125B (12 QSA -> 1-2 donors)
//        - <128,   0>: Muse 30B (13 GLOBAL_NOPE -> 1-2 donors, pure NoPE, nope_dim=128)
//        - <128, 128>: Optional full-RoPE D=128 variant
//        - <256,   0>: Mistral 5 Nano 95B (8 QSA -> 1 donor, MQA Hkv=1, pure NoPE, per-token split KV)
//   2. Canonical `.jane` tensor contract & fail-closed validator shared across all 4 models
//      and bit-exact with `tools/pack_lastkv_jane.py`.
//   3. Batched Paged-KV (`VmmPagedBlockPool` donor-only pool + O(1) per-slot `sliding_1c` ring)
//      and Nano per-token split MQA POD descriptors + launcher declarations implemented in
//      `src/runners/qwen4_lastkv_kernels.cu`.

#include "loop_policy.hpp"
#include "model_shape.hpp"
#include "paged_kv_pool.hpp"
#include "../../src/runners/qwen4_lastkv_launchers.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace optc {

// Canonical 4-model LastKV attention geometry descriptor.
struct LastKvGeometrySpec {
    int head_dim    = 256; // 256 (Qwen4/Flash-Next/Nano) or 128 (Muse)
    int rope_rot    = 64;  // 64 (Qwen4/Flash-Next), 0 (Muse GLOBAL_NOPE & Nano NoPE), 128 (optional full-RoPE)
    int nope_dim    = 192; // head_dim - rope_rot
    int q_heads     = 16;  // 16 (Qwen4/Nano), 24 (Flash-Next), 32 (Muse)
    int kv_heads    = 2;   // 2 (Qwen4/Flash-Next/Muse), 1 (Nano MQA)
    bool has_gate   = true;
    bool scaleless_qk_norm = false;
    float qk_scale_factor  = 1.0f;

    static constexpr bool is_supported_tuple(int d, int rope_d) noexcept {
        return (d == 256 && rope_d == 64)  ||
               (d == 128 && rope_d == 0)   ||
               (d == 128 && rope_d == 128) ||
               (d == 256 && rope_d == 0);
    }

    static LastKvGeometrySpec from_model_shape(const ModelShape& s) {
        LastKvGeometrySpec g{};
        g.head_dim          = s.qsa_head_dim;
        g.rope_rot          = s.lastkv_effective_rope_rot_dim();
        g.nope_dim          = g.head_dim - g.rope_rot;
        g.q_heads           = s.qsa_q_heads;
        g.kv_heads          = s.qsa_kv_heads;
        g.has_gate          = (s.arch_family != ArchFamily::NEMOCHONK_LATENT_MOE);
        g.scaleless_qk_norm = s.qk_norm_scaleless;
        g.qk_scale_factor   = s.qk_scale_factor;
        return g;
    }
};

struct LastKvExpectedTensor {
    std::string          name;
    QuantFormat          format = QuantFormat::BF16;
    std::vector<int64_t> shape;
    size_t               nbytes = 0;
    bool                 required = true;
};

// Returns the exact list of `.jane` adapter tensors expected for a single consumer layer `layer_idx`.
// Matches `tools/pack_lastkv_jane.py` and `OptcEngine::load_optc()` byte-for-byte across all 4 models.
inline std::vector<LastKvExpectedTensor> expected_lastkv_consumer_tensors(
    const ModelShape& s, int layer_idx
) {
    if (!s.lastkv.enabled || !s.lastkv.is_consumer(layer_idx)) {
        return {};
    }
    const auto g = LastKvGeometrySpec::from_model_shape(s);
    if (!LastKvGeometrySpec::is_supported_tuple(g.head_dim, g.rope_rot)) {
        throw std::invalid_argument("expected_lastkv_consumer_tensors: unsupported LastKV geometry");
    }
    const std::string lkp = "layers." + std::to_string(layer_idx) + ".qsa.lastkv.";
    const int64_t Hq     = g.q_heads;
    const int64_t Hkv    = g.kv_heads;
    const int64_t D      = g.head_dim;
    const int64_t rope_d = g.rope_rot;
    const int64_t nope_d = g.nope_dim;
    const int64_t R      = s.lastkv.dyn_rank;

    std::vector<LastKvExpectedTensor> out;
    auto push = [&](const char* suffix, QuantFormat fmt, std::vector<int64_t> shp, bool req = true) {
        size_t elems = 1;
        for (int64_t d : shp) elems *= static_cast<size_t>(d);
        const size_t elem_b = (fmt == QuantFormat::FP32) ? sizeof(float) : sizeof(uint16_t);
        out.push_back(LastKvExpectedTensor{lkp + suffix, fmt, std::move(shp), elems * elem_b, req});
    };

    if (s.lastkv.use_cross_head_dual_donor) {
        if (rope_d > 0) {
            push("mk_rope_a", QuantFormat::FP32, {Hkv, Hkv, rope_d / 2}, true);
            push("mk_rope_b", QuantFormat::FP32, {Hkv, Hkv, rope_d / 2}, true);
        }
        if (nope_d > 0) {
            push("mk_nope", QuantFormat::BF16, {Hkv, nope_d, Hkv * nope_d}, true);
        }
        push("mv", QuantFormat::BF16, {Hkv, Hkv * D, D}, true);
        if (s.lastkv.use_dyn_adapter) {
            push("dynq_w1", QuantFormat::BF16, {Hq, nope_d, R}, true);
            push("dynq_w3", QuantFormat::BF16, {Hq, nope_d, R}, true);
            push("dynq_w2", QuantFormat::BF16, {Hq, R, Hkv * nope_d}, true);
            push("dyno_w1", QuantFormat::BF16, {Hq, Hkv * D, R}, true);
            push("dyno_wq", QuantFormat::BF16, {Hq, nope_d, R}, true);
            push("dyno_w2", QuantFormat::BF16, {Hq, R, D}, true);
        }
    } else {
        push("mk_nope", QuantFormat::BF16, {Hkv, D, D}, true);
        push("mv",      QuantFormat::BF16, {Hkv, D, D}, true);
    }

    const bool need_alphas = (s.lastkv.prev_chunk_mode != LastKvPrevChunkMode::SLIDING_1C);
    push("alpha_k", QuantFormat::FP32, {Hkv}, need_alphas);
    push("alpha_v", QuantFormat::FP32, {Hkv}, need_alphas);
    return out;
}

// Generic container validator usable from OptcEngine (`OptcReader`) or pure-CPU tests.
template <typename HasFn, typename NBytesFn>
inline void validate_lastkv_consumer_container_tensors(
    const ModelShape& s,
    int layer_idx,
    HasFn&& has_tensor,
    NBytesFn&& tensor_nbytes
) {
    if (!s.lastkv.enabled || !s.lastkv.is_consumer(layer_idx)) return;
    const auto g = LastKvGeometrySpec::from_model_shape(s);
    const std::string lkp = "layers." + std::to_string(layer_idx) + ".qsa.lastkv.";
    if (!s.lastkv.use_cross_head_dual_donor) {
        if (has_tensor(lkp + "mk_rope_a") || has_tensor(lkp + "mk_rope_b")) {
            throw std::runtime_error(
                "LastKV per-head consumer layer " + std::to_string(layer_idx) +
                " must not provide mk_rope_a/mk_rope_b when use_cross_head_dual_donor=false");
        }
    } else if (g.rope_rot == 0) {
        if (has_tensor(lkp + "mk_rope_a") || has_tensor(lkp + "mk_rope_b")) {
            throw std::runtime_error(
                "LastKV NoPE consumer layer " + std::to_string(layer_idx) +
                " must not provide mk_rope_a/mk_rope_b when effective rope_rot == 0");
        }
    }
    const auto specs = expected_lastkv_consumer_tensors(s, layer_idx);
    for (const auto& sp : specs) {
        const bool present = has_tensor(sp.name);
        if (sp.required && !present) {
            throw std::runtime_error(
                "LastKV consumer layer " + std::to_string(layer_idx) +
                " is missing required tensor '" + sp.name + "'");
        }
        if (present) {
            const size_t got = tensor_nbytes(sp.name);
            if (got != sp.nbytes) {
                throw std::runtime_error(
                    "LastKV tensor '" + sp.name + "' has " + std::to_string(got) +
                    " bytes, expected " + std::to_string(sp.nbytes));
            }
        }
    }
}

// Per-page sub-tensor byte sizes for a single donor/own KV layer across all 5 storage formats and D in {128, 256}.
inline void lastkv_kv_page_sub_bytes(
    q4_lastkv::LastKvStorageKind kind,
    int head_dim,
    int kv_heads,
    int page_tokens,
    size_t& out_sub0_bytes,
    size_t& out_sub1_bytes
) {
    if (page_tokens != 512) {
        throw std::invalid_argument("lastkv_kv_page_sub_bytes: page_tokens must be 512");
    }
    if (head_dim != 128 && head_dim != 256) {
        throw std::invalid_argument("lastkv_kv_page_sub_bytes: head_dim must be 128 or 256");
    }
    if (kv_heads <= 0) {
        throw std::invalid_argument("lastkv_kv_page_sub_bytes: kv_heads must be > 0");
    }
    const size_t hkv = static_cast<size_t>(kv_heads);
    const size_t p_tok = static_cast<size_t>(page_tokens);
    const size_t blks = p_tok / 4ULL;
    switch (kind) {
        case q4_lastkv::LastKvStorageKind::BF16:
            out_sub0_bytes = hkv * p_tok * static_cast<size_t>(head_dim) * sizeof(uint16_t);
            out_sub1_bytes = out_sub0_bytes;
            return;
        case q4_lastkv::LastKvStorageKind::K8V8:
            out_sub0_bytes = hkv * blks * ((head_dim == 128) ? 1024ULL : 2048ULL);
            out_sub1_bytes = hkv * blks * 8ULL * sizeof(float);
            return;
        case q4_lastkv::LastKvStorageKind::K4V4:
            out_sub0_bytes = hkv * blks * ((head_dim == 128) ? 512ULL : 1024ULL);
            out_sub1_bytes = hkv * blks * 8ULL * sizeof(float);
            return;
        case q4_lastkv::LastKvStorageKind::NVFP4:
            if (head_dim == 128) {
                out_sub0_bytes = hkv * blks * 512ULL;
                out_sub1_bytes = hkv * blks * 64ULL; // 16 float-sized slots = 64 E4M3FN bytes
            } else {
                out_sub0_bytes = hkv * blks * 1152ULL;
                out_sub1_bytes = hkv * blks * 8ULL * sizeof(float);
            }
            return;
        case q4_lastkv::LastKvStorageKind::DEFECT:
            out_sub0_bytes = hkv * blks * ((head_dim == 128) ? 272ULL : 544ULL);
            out_sub1_bytes = 0ULL;
            return;
    }
    throw std::invalid_argument("lastkv_kv_page_sub_bytes: unknown LastKvStorageKind");
}

// Builds a `PagedKvPoolConfig` sized ONLY for LastKV donor layers (`num_donor_global_attn_layers` instead of all
// global layers -> 10x smaller batch KV pool for Qwen4/Nano, 6.5x-13x smaller for Muse, 6x-12x smaller for Flash-Next!).
// Indexer sub-tensors (`idx_k`, `idx_sc`) are ALWAYS kept at fixed slots 2 and 3 (matching `qwen4_batch_kernels.cuh`)!
inline PagedKvPoolConfig build_lastkv_donor_paged_pool_config(
    const ModelShape& s,
    q4_lastkv::LastKvStorageKind kind,
    int max_slots,
    int max_pages_per_slot,
    int total_pages,
    size_t vram_budget_bytes = 0ULL,
    bool include_indexer_subtensors = false,
    bool force_cuda_malloc_fallback = false
) {
    size_t sub0 = 0, sub1 = 0;
    lastkv_kv_page_sub_bytes(kind, s.qsa_head_dim, s.qsa_kv_heads, s.kv_page_tokens, sub0, sub1);

    PagedKvPoolConfig cfg{};
    cfg.max_slots                  = max_slots;
    cfg.max_pages_per_slot         = max_pages_per_slot;
    cfg.total_pages                = total_pages;
    cfg.page_tokens                = s.kv_page_tokens;
    cfg.num_layers                 = (std::max)(1, s.num_donor_global_attn_layers());
    cfg.vram_budget_bytes          = vram_budget_bytes;
    cfg.force_cuda_malloc_fallback = force_cuda_malloc_fallback;
    cfg.enable_cow_prefix_cache    = true;

    const bool has_sub1 = (sub1 > 0ULL);
    cfg.sub_tensor_bytes[0] = sub0;
    if (include_indexer_subtensors && s.idx_n_heads > 0 && s.idx_head_dim > 0) {
        // Reserve minimal 256B placeholder at slot 1 for DEFECT so idx_k / idx_sc stay at fixed slots 2 & 3!
        cfg.sub_tensor_bytes[1] = has_sub1 ? sub1 : kPagedKvAlignBytes;
        const size_t blks = static_cast<size_t>(s.kv_page_tokens) / static_cast<size_t>((std::max)(1, s.idx_compress_ratio));
        cfg.sub_tensor_bytes[2] = blks * static_cast<size_t>(s.idx_head_dim);
        cfg.sub_tensor_bytes[3] = blks * sizeof(float);
        cfg.num_sub_tensors     = 4;
    } else if (has_sub1) {
        cfg.sub_tensor_bytes[1] = sub1;
        cfg.num_sub_tensors     = 2;
    } else {
        cfg.num_sub_tensors     = 1;
    }
    return cfg;
}

// 4-Model Fleet Unified `ReDAPT` x `LastKV` (Moonshot N2 Mode D) KV Slot Budget Contract.
// Counts full-context global attention layers (`QSA` for Qwen4 / Flash-Next / Nano; `GLOBAL_NOPE` for Muse)
// inside and outside `[core_start, core_end)` and computes exact uncollapsed vs collapsed physical donor slots.
inline LoopKvCollapseBudgetSummary compute_fleet_redapt_lastkv_budget(
    const ModelShape& s,
    int core_start,
    int core_end,
    int loop_depth,
    LoopKvCollapseMode mode
) noexcept {
    int base_global = 0;
    int core_global = 0;
    const int c0 = (std::max)(0, core_start);
    const int c1 = (std::min)(s.n_layers, core_end);
    for (int li = 0; li < s.n_layers; ++li) {
        const bool is_glob = (s.layer_types[li] == LayerType::QSA ||
                              s.layer_types[li] == LayerType::GLOBAL_NOPE);
        if (!is_glob) continue;
        ++base_global;
        if (li >= c0 && li < c1) ++core_global;
    }
    const int lastkv_donors = s.lastkv.enabled ? (std::max)(1, s.num_donor_global_attn_layers()) : 0;
    return compute_loop_kv_collapse_budget(base_global, core_global, loop_depth, mode, lastkv_donors);
}

namespace q4_lastkv {

// POD view over `optc::VmmPagedBlockPool` for batched LastKV donor-read attention.
struct LastKvBatchPagedPoolView {
    LastKvStorageKind kind               = LastKvStorageKind::BF16;
    uint8_t*          pool_base          = nullptr;
    const int32_t*    d_block_tables     = nullptr; // [max_slots, bt_stride]
    int32_t           bt_stride          = 0;
    int32_t           max_slots          = 0;
    int32_t           num_layers         = 0;
    int32_t           donor_pool_layer   = 0;       // Donor layer index inside `VmmPagedBlockPool` (0..num_donor_layers-1)
    int32_t           page_tokens        = 512;
    uint64_t          page_stride_bytes  = 0;
    uint64_t          layer_stride_bytes = 0;
    uint64_t          sub0_offset        = 0;
    uint64_t          sub1_offset        = 0;
};

inline LastKvBatchPagedPoolView make_batch_paged_pool_view(
    const PagedKvDeviceView& dv,
    LastKvStorageKind kind,
    int32_t donor_pool_layer
) noexcept {
    LastKvBatchPagedPoolView v{};
    v.kind               = kind;
    v.pool_base          = dv.pool_base;
    v.d_block_tables     = dv.d_block_tables;
    v.bt_stride          = dv.bt_stride;
    v.max_slots          = dv.max_slots;
    v.num_layers         = dv.num_layers;
    v.donor_pool_layer   = donor_pool_layer;
    v.page_tokens        = dv.page_tokens;
    v.page_stride_bytes  = dv.page_stride_bytes;
    v.layer_stride_bytes = dv.layer_stride_bytes;
    v.sub0_offset        = dv.sub_offsets[0];
    v.sub1_offset        = (dv.num_sub_tensors > 1) ? dv.sub_offsets[1] : 0ULL;
    return v;
}

// Per-slot O(1) bounded `sliding_1c` own-KV ring descriptor for batched consumer layers.
// `own_cap_pages == 0` => pure-donor 0-byte consumer mode!
struct LastKvBatchOwnRingView {
    LastKvStorageKind kind            = LastKvStorageKind::BF16;
    uint8_t*          sub0_base       = nullptr; // [max_slots, own_cap_pages, sub0_page_bytes]
    uint8_t*          sub1_base       = nullptr; // [max_slots, own_cap_pages, sub1_page_bytes] (nullptr for DEFECT)
    int32_t           max_slots       = 0;
    int32_t           own_cap_pages   = 0;       // sink_pages + window_pages (0 => pure-donor)
    int32_t           sink_pages      = 0;
    int32_t           window_pages    = 0;
    uint64_t          sub0_page_bytes = 0;
    uint64_t          sub1_page_bytes = 0;
};

// Dedicated Mistral 5 Nano (`NemoChonkRunner`) per-token split MQA (`Hkv=1, D=256`) KV view.
// Matches `kernels/nemochonk_ops.cuh::nope_mqa_kv_scatter*` bit-for-bit across all 5 formats:
//   - BF16 (Nano FP16): k_pages/v_pages = `__half[P, 512, 256]` (unrotated)
//   - K8V8:             k_pages/v_pages = `int8_t[P, 512, 256]` + `k_scales/v_scales = float[P, 512]`
//   - K4V4:             k_pages/v_pages = `uint8_t[P, 512, 128]` (UNROTATED offset-8) + `float[P, 512]`
//   - NVFP4:            k_pages/v_pages = `uint8_t[P, 512, 144]` (128B E2M1 + 16B E4M3FN) + `float[P, 512]`
//   - DEFECT (Mode 0):  k_pages/v_pages = `uint8_t[P, 512, 64]` (H128*D128 LM2) + `uint32_t __half2[P, 512]`
struct LastKvNanoCacheView {
    LastKvStorageKind kind      = LastKvStorageKind::BF16;
    const void*       k_pages   = nullptr;
    const void*       v_pages   = nullptr;
    const float*      k_scales  = nullptr;
    const float*      v_scales  = nullptr;
    const int32_t*    page_tbl  = nullptr; // [max_pages]
    int32_t           max_pages = 0;       // >0 enables logical-page bounds check
};

// ----------------------------------------------------------------------------
// 4-Model Fleet Launchers (dispatches <256,64>, <128,0>, <128,128>, <256,0>)
// ----------------------------------------------------------------------------
void launch_fleet_lastkv_q_only_norm_rope(
    const __nv_bfloat16* QG_in,
    __nv_bfloat16*       Q_out,
    const float*         q_gamma,      // nullable for scaleless QK-norm (Muse)
    const int32_t*       pos_ids,
    int T, int Hq, int head_dim, int rope_rot_dim,
    int q_row_stride,                  // 0 => 2*Hq*head_dim; Hq*head_dim for ungated Q (Nano)
    float rope_theta, float eps,
    cudaStream_t stream = nullptr);

void launch_fleet_lastkv_consumer_attention(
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
    int T, int Hq, int Hkv, int head_dim, int rope_rot_dim,
    bool fuse_h64_rot,
    float attn_scale_override = 0.0f,  // 0.0f => 1/sqrt(head_dim); Muse passes qk_scale_factor/sqrt(128)
    cudaStream_t stream = nullptr);

// Dedicated Mistral 5 Nano per-token split MQA (`Hkv=1, D=256, ROPE_D=0`) consumer attention launcher.
// Reads `NemoChonkRunner` per-token split KV pools directly across all 5 KV formats (zero repack!).
void launch_nano_lastkv_consumer_attention(
    const __nv_bfloat16*       Q_raw,
    const LastKvNanoCacheView& own_kv,
    const LastKvNanoCacheView& donor_kv,
    const LastKvAdapterDesc&   adapter,
    const LastKvZoneConfig&    zone,
    const LastKvScratchView&   ws,
    const int32_t*             pos_ids,
    const int32_t*             sparse_tok_ids, // [T, topk] 1-token DSA indices (nullable => dense causal)
    int                        topk,
    __nv_bfloat16*             Y_out,
    int T, int Hq,
    cudaStream_t stream = nullptr);

// ----------------------------------------------------------------------------
// Qwen4 Batched Paged-KV LastKV Launchers (c=1..64, VmmPagedBlockPool donor + O(1) own ring)
// ----------------------------------------------------------------------------
void launch_qwen4_batch_lastkv_own_ring_scatter(
    const __nv_bfloat16*          QG_in,          // [B_tok, 2*Hq*D]
    const __nv_bfloat16*          KV_in,          // [B_tok, 2*Hkv*D] (unused if own_ring.own_cap_pages == 0)
    __nv_bfloat16*                Q_out,          // [B_tok, Hq, D]
    const float*                  q_gamma,        // [D]
    const float*                  k_gamma,        // [D]
    const LastKvBatchOwnRingView& own_ring,
    const int32_t*                d_row_to_slot,  // [B_tok], < 0 => dummy padded row (no-op!)
    const int32_t*                d_pos_ids,      // [B_tok]
    int B_tok, int Hq, int Hkv,
    float rope_theta, float eps,
    cudaStream_t stream = nullptr);

void launch_qwen4_batch_lastkv_consumer_attention(
    const __nv_bfloat16*            Q_raw,             // [B_tok, Hq, D]
    const LastKvBatchOwnRingView&   own_ring,
    const LastKvBatchPagedPoolView& donor_pool,
    const LastKvAdapterDesc&        adapter,
    const LastKvZoneConfig&         zone,
    const LastKvScratchView&        ws,
    const int32_t*                  d_row_to_slot,     // [B_tok], < 0 => dummy padded row!
    const int32_t*                  d_pos_ids,         // [B_tok]
    const int32_t*                  d_batch_start_pos, // [B_tok] or nullptr (nullptr => d_pos_ids[row])
    const int32_t*                  sparse_blocks,     // [B_tok, B_budget] or nullptr
    int                             B_budget,
    const __nv_bfloat16*            gate,              // [B_tok, gate_row_stride] or nullptr
    int                             gate_row_stride,
    __nv_bfloat16*                  Y_out,             // [B_tok, Hq, D]
    int B_tok, int Hq, int Hkv,
    bool fuse_h64_rot,
    cudaStream_t stream = nullptr);

} // namespace q4_lastkv

} // namespace optc
