// Dense-Hybrid Continuous Batching (`c=2..64`) Kernel TU
// (`src/runners/dense_hybrid_batch_kernels.cu`, sm_120a, -rdc=false)
//
// Owns ONLY `kernels/dense_hybrid_batch_attn.cuh` (100% disjoint from
// `dense_hybrid_attn_kernels.cu` and `dense_hybrid_gemm_kernels.cu` -> zero LNK2005!).
// Implements all 10 Group C launchers in `namespace optc::dense_launch` and enforces
// compile-time ABI parity between `DenseBatchGlobalKvDesc` and `optc::PagedKvDeviceView`.

#include "dense_hybrid_launchers.hpp"
#include "optc/paged_kv_pool.hpp"
#include "dense_hybrid_batch_attn.cuh"
#include "dflash2_batch_drafter.cuh"
#include "gpu_top_logprobs.cuh"
#include "token_mask.cuh"

#include <cstddef>
#include <type_traits>

namespace optc::dense_launch {

namespace kb = ::optc::kernels::dense_batch;
namespace kd = ::optc::kernels;

// ============================================================================
// Compile-Time ABI & Layout Parity Checks
// ============================================================================
static_assert(kDenseBatchMaxSlots        == kb::kDenseBatchMaxSlots);
static_assert(kDenseBatchMaxSubTensors   == kb::kDenseBatchMaxSubTensors);
static_assert(kDenseBatchMaxTokBudget    == kb::kDenseBatchMaxTokBudget);
static_assert(kDenseBatchNumGraphBuckets == kb::kDenseBatchNumGraphBuckets);
static_assert(kDenseBatchMaxPenaltyToks  == kb::kDenseBatchMaxPenaltyToks);
static_assert(kDenseBatchMaxSlots        == ::optc::kPagedKvMaxSlots);
static_assert(kDenseBatchMaxSubTensors   == ::optc::kPagedKvMaxSubTensors);

static_assert(static_cast<int>(DENSE_KV_BF16)  == static_cast<int>(kb::DENSE_KV_BF16));
static_assert(static_cast<int>(DENSE_KV_K8V8)  == static_cast<int>(kb::DENSE_KV_K8V8));
static_assert(static_cast<int>(DENSE_KV_K4V4)  == static_cast<int>(kb::DENSE_KV_K4V4));
static_assert(static_cast<int>(DENSE_KV_NVFP4) == static_cast<int>(kb::DENSE_KV_NVFP4));

// Exact ABI parity: `DenseBatchGlobalKvDesc` <-> `optc::PagedKvDeviceView`
static_assert(std::is_standard_layout_v<DenseBatchGlobalKvDesc>);
static_assert(std::is_standard_layout_v<::optc::PagedKvDeviceView>);
static_assert(sizeof(DenseBatchGlobalKvDesc)  == sizeof(::optc::PagedKvDeviceView));
static_assert(alignof(DenseBatchGlobalKvDesc) == alignof(::optc::PagedKvDeviceView));
static_assert(offsetof(DenseBatchGlobalKvDesc, pool_base)          == offsetof(::optc::PagedKvDeviceView, pool_base));
static_assert(offsetof(DenseBatchGlobalKvDesc, d_block_tables)     == offsetof(::optc::PagedKvDeviceView, d_block_tables));
static_assert(offsetof(DenseBatchGlobalKvDesc, bt_stride)          == offsetof(::optc::PagedKvDeviceView, bt_stride));
static_assert(offsetof(DenseBatchGlobalKvDesc, max_slots)          == offsetof(::optc::PagedKvDeviceView, max_slots));
static_assert(offsetof(DenseBatchGlobalKvDesc, num_layers)         == offsetof(::optc::PagedKvDeviceView, num_layers));
static_assert(offsetof(DenseBatchGlobalKvDesc, page_tokens)        == offsetof(::optc::PagedKvDeviceView, page_tokens));
static_assert(offsetof(DenseBatchGlobalKvDesc, num_sub_tensors)    == offsetof(::optc::PagedKvDeviceView, num_sub_tensors));
static_assert(offsetof(DenseBatchGlobalKvDesc, page_stride_bytes)  == offsetof(::optc::PagedKvDeviceView, page_stride_bytes));
static_assert(offsetof(DenseBatchGlobalKvDesc, layer_stride_bytes) == offsetof(::optc::PagedKvDeviceView, layer_stride_bytes));
static_assert(offsetof(DenseBatchGlobalKvDesc, sub_offsets)        == offsetof(::optc::PagedKvDeviceView, sub_offsets));
static_assert(offsetof(DenseBatchGlobalKvDesc, sub_bytes)          == offsetof(::optc::PagedKvDeviceView, sub_bytes));

// Exact ABI parity: `optc::dense_launch::*` <-> `optc::kernels::dense_batch::*`
static_assert(sizeof(DenseBatchGlobalKvDesc)  == sizeof(kb::DenseBatchGlobalKvDesc));
static_assert(alignof(DenseBatchGlobalKvDesc) == alignof(kb::DenseBatchGlobalKvDesc));
static_assert(offsetof(DenseBatchGlobalKvDesc, pool_base)          == offsetof(kb::DenseBatchGlobalKvDesc, pool_base));
static_assert(offsetof(DenseBatchGlobalKvDesc, d_block_tables)     == offsetof(kb::DenseBatchGlobalKvDesc, d_block_tables));
static_assert(offsetof(DenseBatchGlobalKvDesc, bt_stride)          == offsetof(kb::DenseBatchGlobalKvDesc, bt_stride));
static_assert(offsetof(DenseBatchGlobalKvDesc, max_slots)          == offsetof(kb::DenseBatchGlobalKvDesc, max_slots));
static_assert(offsetof(DenseBatchGlobalKvDesc, num_layers)         == offsetof(kb::DenseBatchGlobalKvDesc, num_layers));
static_assert(offsetof(DenseBatchGlobalKvDesc, page_tokens)        == offsetof(kb::DenseBatchGlobalKvDesc, page_tokens));
static_assert(offsetof(DenseBatchGlobalKvDesc, num_sub_tensors)    == offsetof(kb::DenseBatchGlobalKvDesc, num_sub_tensors));
static_assert(offsetof(DenseBatchGlobalKvDesc, page_stride_bytes)  == offsetof(kb::DenseBatchGlobalKvDesc, page_stride_bytes));
static_assert(offsetof(DenseBatchGlobalKvDesc, layer_stride_bytes) == offsetof(kb::DenseBatchGlobalKvDesc, layer_stride_bytes));
static_assert(offsetof(DenseBatchGlobalKvDesc, sub_offsets)        == offsetof(kb::DenseBatchGlobalKvDesc, sub_offsets));
static_assert(offsetof(DenseBatchGlobalKvDesc, sub_bytes)          == offsetof(kb::DenseBatchGlobalKvDesc, sub_bytes));

static_assert(sizeof(DenseBatchSwaSlabDesc)  == sizeof(kb::DenseBatchSwaSlabDesc));
static_assert(alignof(DenseBatchSwaSlabDesc) == alignof(kb::DenseBatchSwaSlabDesc));
static_assert(offsetof(DenseBatchSwaSlabDesc, d_slot_ptrs)    == offsetof(kb::DenseBatchSwaSlabDesc, d_slot_ptrs));
static_assert(offsetof(DenseBatchSwaSlabDesc, swa_ring_bytes) == offsetof(kb::DenseBatchSwaSlabDesc, swa_ring_bytes));
static_assert(offsetof(DenseBatchSwaSlabDesc, n_swa_layers)   == offsetof(kb::DenseBatchSwaSlabDesc, n_swa_layers));
static_assert(offsetof(DenseBatchSwaSlabDesc, ring_cap)       == offsetof(kb::DenseBatchSwaSlabDesc, ring_cap));
static_assert(offsetof(DenseBatchSwaSlabDesc, swa_window)     == offsetof(kb::DenseBatchSwaSlabDesc, swa_window));
static_assert(offsetof(DenseBatchSwaSlabDesc, max_slots)      == offsetof(kb::DenseBatchSwaSlabDesc, max_slots));

static_assert(std::is_standard_layout_v<SparsePenaltyEntry>);
static_assert(std::is_standard_layout_v<kb::SparsePenaltyEntry>);
static_assert(sizeof(SparsePenaltyEntry)  == sizeof(kb::SparsePenaltyEntry));
static_assert(alignof(SparsePenaltyEntry) == alignof(kb::SparsePenaltyEntry));
static_assert(offsetof(SparsePenaltyEntry, token_id) == offsetof(kb::SparsePenaltyEntry, token_id));
static_assert(offsetof(SparsePenaltyEntry, count)    == offsetof(kb::SparsePenaltyEntry, count));

static_assert(sizeof(DenseBatchSparsePenalties)  == sizeof(kb::DenseBatchSparsePenalties));
static_assert(alignof(DenseBatchSparsePenalties) == alignof(kb::DenseBatchSparsePenalties));
static_assert(offsetof(DenseBatchSparsePenalties, entries)     == offsetof(kb::DenseBatchSparsePenalties, entries));
static_assert(offsetof(DenseBatchSparsePenalties, row_offsets) == offsetof(kb::DenseBatchSparsePenalties, row_offsets));
static_assert(offsetof(DenseBatchSparsePenalties, use_pen)     == offsetof(kb::DenseBatchSparsePenalties, use_pen));

static_assert(std::is_standard_layout_v<SampleParamsDevice>);
static_assert(std::is_standard_layout_v<kb::SampleParamsDevice>);
static_assert(sizeof(SampleParamsDevice)  == sizeof(kb::SampleParamsDevice));
static_assert(alignof(SampleParamsDevice) == alignof(kb::SampleParamsDevice));
static_assert(offsetof(SampleParamsDevice, top_k)             == offsetof(kb::SampleParamsDevice, top_k));
static_assert(offsetof(SampleParamsDevice, temperature)       == offsetof(kb::SampleParamsDevice, temperature));
static_assert(offsetof(SampleParamsDevice, top_p)             == offsetof(kb::SampleParamsDevice, top_p));
static_assert(offsetof(SampleParamsDevice, min_p)             == offsetof(kb::SampleParamsDevice, min_p));
static_assert(offsetof(SampleParamsDevice, seed)              == offsetof(kb::SampleParamsDevice, seed));
static_assert(offsetof(SampleParamsDevice, presence_penalty)   == offsetof(kb::SampleParamsDevice, presence_penalty));
static_assert(offsetof(SampleParamsDevice, frequency_penalty)  == offsetof(kb::SampleParamsDevice, frequency_penalty));
static_assert(offsetof(SampleParamsDevice, repetition_penalty) == offsetof(kb::SampleParamsDevice, repetition_penalty));

// Exact ABI parity: `optc::dense_launch::DFlash2BatchIngestDesc` <-> `optc::kernels::DFlash2BatchIngestDesc`
static_assert(kDFlash2BatchMaxSlots   == kd::kDFlash2BatchMaxSlots);
static_assert(kDFlash2BatchMaxLayers  == kd::kDFlash2BatchMaxLayers);
static_assert(kDFlash2BatchMaxTokens  == kd::kDFlash2BatchMaxTokens);
static_assert(kDFlash2BatchSwaSplits  == kd::kDFlash2BatchSwaSplits);
static_assert(kDFlash2BatchTopKBlocks == kd::kDFlash2BatchTopKBlocks);
static_assert(std::is_standard_layout_v<DFlash2BatchIngestDesc>);
static_assert(std::is_standard_layout_v<kd::DFlash2BatchIngestDesc>);
static_assert(sizeof(DFlash2BatchIngestDesc)  == sizeof(kd::DFlash2BatchIngestDesc));
static_assert(alignof(DFlash2BatchIngestDesc) == alignof(kd::DFlash2BatchIngestDesc));
static_assert(offsetof(DFlash2BatchIngestDesc, n_layers)         == offsetof(kd::DFlash2BatchIngestDesc, n_layers));
static_assert(offsetof(DFlash2BatchIngestDesc, Hkv)              == offsetof(kd::DFlash2BatchIngestDesc, Hkv));
static_assert(offsetof(DFlash2BatchIngestDesc, uniform_ring_cap) == offsetof(kd::DFlash2BatchIngestDesc, uniform_ring_cap));
static_assert(offsetof(DFlash2BatchIngestDesc, rope_theta)       == offsetof(kd::DFlash2BatchIngestDesc, rope_theta));
static_assert(offsetof(DFlash2BatchIngestDesc, eps)              == offsetof(kd::DFlash2BatchIngestDesc, eps));
static_assert(offsetof(DFlash2BatchIngestDesc, k_norm_w)         == offsetof(kd::DFlash2BatchIngestDesc, k_norm_w));
static_assert(offsetof(DFlash2BatchIngestDesc, ring_caps)        == offsetof(kd::DFlash2BatchIngestDesc, ring_caps));
static_assert(offsetof(DFlash2BatchIngestDesc, apply_rope)       == offsetof(kd::DFlash2BatchIngestDesc, apply_rope));

namespace {

inline kb::DenseBatchGlobalKvDesc to_kb(const DenseBatchGlobalKvDesc& d) noexcept {
    kb::DenseBatchGlobalKvDesc out{};
    out.pool_base          = d.pool_base;
    out.d_block_tables     = d.d_block_tables;
    out.bt_stride          = d.bt_stride;
    out.max_slots          = d.max_slots;
    out.num_layers         = d.num_layers;
    out.page_tokens        = d.page_tokens;
    out.num_sub_tensors    = d.num_sub_tensors;
    out.page_stride_bytes  = d.page_stride_bytes;
    out.layer_stride_bytes = d.layer_stride_bytes;
    for (int i = 0; i < kDenseBatchMaxSubTensors; ++i) {
        out.sub_offsets[i] = d.sub_offsets[i];
        out.sub_bytes[i]   = d.sub_bytes[i];
    }
    return out;
}

inline kb::DenseBatchSwaSlabDesc to_kb(const DenseBatchSwaSlabDesc& s) noexcept {
    kb::DenseBatchSwaSlabDesc out{};
    out.d_slot_ptrs    = s.d_slot_ptrs;
    out.swa_ring_bytes = s.swa_ring_bytes;
    out.n_swa_layers   = s.n_swa_layers;
    out.ring_cap       = s.ring_cap;
    out.swa_window     = s.swa_window;
    out.max_slots      = s.max_slots;
    return out;
}

inline kb::DenseBatchSparsePenalties to_kb(const DenseBatchSparsePenalties& p) noexcept {
    kb::DenseBatchSparsePenalties out{};
    out.entries     = reinterpret_cast<const kb::SparsePenaltyEntry*>(p.entries);
    out.row_offsets = p.row_offsets;
    out.use_pen     = p.use_pen;
    return out;
}

} // namespace

// ============================================================================
// Group C Launcher Implementations (10 Functions)
// ============================================================================

void launch_dense_batch_precompute_rope(
    const int32_t* d_row_pos,
    const int32_t* d_row_to_slot,
    float2*        d_rope_cos_sin,
    int n_rows, float rope_theta,
    cudaStream_t stream
) {
    kb::launch_dense_batch_precompute_rope(
        d_row_pos, d_row_to_slot, d_rope_cos_sin, n_rows, rope_theta, stream);
}

void launch_dense_batch_swa_decode(
    const __nv_bfloat16*         QKV_G,
    __nv_bfloat16*               Q_scratch,
    const DenseBatchSwaSlabDesc& swa_slab,
    int                          swa_layer_idx,
    __nv_bfloat16*               Attn_out,
    float*                       part_m,
    float*                       part_l,
    float*                       part_o,
    const int32_t*               d_row_to_slot,
    const int32_t*               d_row_pos,
    int bucket_seqs, int Hq, int Hkv, bool has_gate,
    float rope_theta, float qk_scale_factor, float eps,
    int max_splits,
    const float2*                d_rope_cos_sin,
    cudaStream_t                 stream
) {
    kb::launch_dense_batch_swa_decode(
        QKV_G, Q_scratch, to_kb(swa_slab), swa_layer_idx, Attn_out,
        part_m, part_l, part_o, d_row_to_slot, d_row_pos,
        bucket_seqs, Hq, Hkv, has_gate, rope_theta, qk_scale_factor, eps,
        max_splits, d_rope_cos_sin, stream);
}

void launch_dense_batch_swa_varlen(
    const __nv_bfloat16*         QKV_G,
    __nv_bfloat16*               Q_scratch,
    __nv_bfloat16*               K_chunk,
    __nv_bfloat16*               V_chunk,
    const DenseBatchSwaSlabDesc& swa_slab,
    int                          swa_layer_idx,
    __nv_bfloat16*               Attn_out,
    const int32_t*               d_row_to_slot,
    const int32_t*               d_row_pos,
    const int32_t*               d_seq_slots,
    const int32_t*               d_seq_cu_rows,
    const int32_t*               d_seq_start_pos,
    int n_rows, int n_seqs, int Hq, int Hkv, bool has_gate,
    float rope_theta, float qk_scale_factor, float eps,
    const float2*                d_rope_cos_sin,
    cudaStream_t                 stream
) {
    kb::launch_dense_batch_swa_varlen(
        QKV_G, Q_scratch, K_chunk, V_chunk, to_kb(swa_slab), swa_layer_idx, Attn_out,
        d_row_to_slot, d_row_pos, d_seq_slots, d_seq_cu_rows, d_seq_start_pos,
        n_rows, n_seqs, Hq, Hkv, has_gate, rope_theta, qk_scale_factor, eps,
        d_rope_cos_sin, stream);
}

void launch_dense_batch_global_prep_scatter(
    const __nv_bfloat16*          QKV_G,
    __nv_bfloat16*                Q_scratch,
    const DenseBatchGlobalKvDesc& kv_desc,
    int                           global_layer_idx,
    const int32_t*                d_row_to_slot,
    const int32_t*                d_row_pos,
    int n_rows, int Hq, int Hkv, DenseKvMode kv_mode,
    bool has_gate, float eps,
    cudaStream_t stream
) {
    kb::launch_dense_batch_global_prep_scatter(
        QKV_G, Q_scratch, to_kb(kv_desc), global_layer_idx,
        d_row_to_slot, d_row_pos, n_rows, Hq, Hkv,
        static_cast<kb::DenseKvMode>(kv_mode), has_gate, eps, stream);
}

void launch_dense_batch_global_decode(
    const __nv_bfloat16*          Q_scratch,
    const __nv_bfloat16*          QKV_G,
    const DenseBatchGlobalKvDesc& kv_desc,
    int                           global_layer_idx,
    __nv_bfloat16*                Attn_out,
    void*                         m3_scratch,
    size_t                        m3_scratch_bytes,
    const int32_t*                d_row_to_slot,
    const int32_t*                d_row_pos,
    int bucket_seqs, int Hq, int Hkv, DenseKvMode kv_mode,
    bool has_gate, float qk_scale_factor, int max_splits,
    cudaStream_t stream
) {
    kb::launch_dense_batch_global_decode(
        Q_scratch, QKV_G, to_kb(kv_desc), global_layer_idx, Attn_out,
        m3_scratch, m3_scratch_bytes, d_row_to_slot, d_row_pos,
        bucket_seqs, Hq, Hkv, static_cast<kb::DenseKvMode>(kv_mode),
        has_gate, qk_scale_factor, max_splits, stream);
}

void launch_dense_batch_global_varlen(
    const __nv_bfloat16*          Q_scratch,
    const __nv_bfloat16*          QKV_G,
    const DenseBatchGlobalKvDesc& kv_desc,
    int                           global_layer_idx,
    __nv_bfloat16*                Attn_out,
    const int32_t*                d_row_to_slot,
    const int32_t*                d_row_pos,
    int n_rows, int Hq, int Hkv, DenseKvMode kv_mode,
    bool has_gate, float qk_scale_factor,
    cudaStream_t stream
) {
    kb::launch_dense_batch_global_varlen(
        Q_scratch, QKV_G, to_kb(kv_desc), global_layer_idx, Attn_out,
        d_row_to_slot, d_row_pos, n_rows, Hq, Hkv,
        static_cast<kb::DenseKvMode>(kv_mode), has_gate, qk_scale_factor, stream);
}

void launch_dense_batch_gather_emit_rows(
    const __nv_bfloat16* X_all,
    const int32_t*       d_emit_idx,
    const int32_t*       d_emit_slot,
    __nv_bfloat16*       X_emit,
    int n_emit, int H,
    cudaStream_t stream
) {
    kb::launch_dense_batch_gather_emit_rows(
        X_all, d_emit_idx, d_emit_slot, X_emit, n_emit, H, stream);
}

void launch_dense_batch_sample_logits(
    const float*                     Logits,
    float*                           blk_val,
    int32_t*                         blk_idx,
    const SampleParamsDevice*        d_emit_params,
    const int32_t*                   d_emit_pos,
    const int32_t*                   d_emit_slot,
    const DenseBatchSparsePenalties& penalties,
    int32_t*                         out_tok,
    int32_t*                         out_tok_mapped,
    int n_emit, int V,
    cudaStream_t stream
) {
    kb::launch_dense_batch_sample_logits(
        Logits, blk_val, blk_idx,
        reinterpret_cast<const kb::SampleParamsDevice*>(d_emit_params),
        d_emit_pos, d_emit_slot, to_kb(penalties),
        out_tok, out_tok_mapped, n_emit, V, stream);
}

void launch_dense_copy_solo_global_to_paged(
    const uint8_t* const*         d_solo_a_ptrs,
    const uint8_t* const*         d_solo_b_ptrs,
    const DenseBatchGlobalKvDesc& kv_desc,
    int32_t                       slot_id,
    int32_t                       n_pages,
    size_t                        solo_page_bytes_a,
    size_t                        solo_page_bytes_b,
    cudaStream_t                  stream
) {
    kb::launch_dense_copy_solo_global_to_paged(
        d_solo_a_ptrs, d_solo_b_ptrs, to_kb(kv_desc), slot_id, n_pages,
        solo_page_bytes_a, solo_page_bytes_b, stream);
}

size_t dense_batch_swa_decode_scratch_bytes(int max_slots, int Hq, int max_splits) noexcept {
    return kb::dense_batch_swa_decode_scratch_bytes(max_slots, Hq, max_splits);
}

// ============================================================================
// Group D Launcher Implementations (PR #39 Batched DFlash-2, Muse `K=2, RoPE=true, Top-16`)
// ============================================================================

void launch_dflash2_batch_pack_draft_inputs(
    const int32_t* seq_anchor_tok,
    const int32_t* seq_start_pos,
    const int32_t* seq_row_start,
    int32_t*       out_tok_ids,
    int32_t*       out_abs_pos,
    int n_seqs, int T_draft, int32_t mask_token_id,
    cudaStream_t stream,
    int32_t* out_row_seq,
    int32_t* out_row_local
) {
    kd::launch_dflash2_batch_pack_draft_inputs(
        seq_anchor_tok, seq_start_pos, seq_row_start, out_tok_ids, out_abs_pos,
        n_seqs, T_draft, mask_token_id, stream, out_row_seq, out_row_local);
}

void launch_dflash2_batch_embed_norm0(
    const __nv_bfloat16* W_embed,
    const float*         norm0_w,
    const int32_t*       tok_ids,
    __nv_bfloat16*       H_out,
    __nv_bfloat16*       X_norm_out,
    int T_draft, int H, int V, float eps,
    cudaStream_t stream
) {
    kd::launch_dflash2_batch_embed_norm0(
        W_embed, norm0_w, tok_ids, H_out, X_norm_out, T_draft, H, V, eps, stream);
}

void launch_dflash2_batch_ingest_ctx_kv_varlen(
    const __nv_bfloat16*          KV_ctx_all,
    const DFlash2BatchIngestDesc& desc,
    void* const*                  d_slot_kv_ptrs,
    const int32_t*                seq_slot_id,
    const int32_t*                seq_row_start,
    const int32_t*                seq_start_pos,
    int n_seqs, int T_acc,
    cudaStream_t stream
) {
    kd::DFlash2BatchIngestDesc kd_desc{};
    kd_desc.n_layers         = desc.n_layers;
    kd_desc.Hkv              = desc.Hkv;
    kd_desc.uniform_ring_cap = desc.uniform_ring_cap;
    kd_desc.rope_theta       = desc.rope_theta;
    kd_desc.eps              = desc.eps;
    for (int i = 0; i < kDFlash2BatchMaxLayers; ++i) {
        kd_desc.k_norm_w[i]   = desc.k_norm_w[i];
        kd_desc.ring_caps[i]  = desc.ring_caps[i];
        kd_desc.apply_rope[i] = desc.apply_rope[i];
    }
    kd::launch_dflash2_batch_ingest_ctx_kv_varlen(
        KV_ctx_all, kd_desc, d_slot_kv_ptrs, seq_slot_id, seq_row_start, seq_start_pos,
        n_seqs, T_acc, stream);
}

void launch_dflash2_batch_dyn_conv_varlen(
    const __nv_bfloat16* X,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta,
    __nv_bfloat16*       Y,
    const int32_t*       seq_row_start,
    int n_seqs, int T_draft, int H, int conv_group_size, int side, int k_conv,
    cudaStream_t stream
) {
    (void)k_conv; // Muse DFlash-2 strictly uses `K_CONV = 2` (validated by `parse_dflash2_config`).
    kd::launch_dflash2_batch_dyn_conv_varlen_t<2>(
        X, base_kernel, delta, Y, seq_row_start, n_seqs, T_draft, H, conv_group_size, side, stream);
}

void launch_dflash2_batch_qkv_prep_block(
    const __nv_bfloat16* QKV_block,
    const float*         q_norm_w,
    const float*         k_norm_w,
    const int32_t*       row_abs_pos,
    __nv_bfloat16*       Q_out,
    __nv_bfloat16*       K_out,
    __nv_bfloat16*       V_out,
    int T_draft, int Hq, int Hkv, float rope_theta, float eps,
    bool apply_rope,
    cudaStream_t stream
) {
    (void)apply_rope; // Muse DFlash-2 strictly uses `APPLY_ROPE = true`.
    kd::launch_dflash2_batch_qkv_prep_block_t<true>(
        QKV_block, q_norm_w, k_norm_w, row_abs_pos, Q_out, K_out, V_out,
        T_draft, Hq, Hkv, rope_theta, eps, stream);
}

void launch_dflash2_batch_swa_attn_varlen(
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
    bool apply_rope,
    cudaStream_t stream,
    const int32_t* seq_kv_pos_base,
    float* part_m,
    float* part_l,
    float* part_o,
    int max_splits
) {
    (void)apply_rope; // Muse DFlash-2 strictly uses `APPLY_ROPE = true`.
    kd::launch_dflash2_batch_swa_attn_varlen_t<true>(
        Q_block, d_slot_kv_ptrs, K_block, V_block, Out,
        seq_slot_id, seq_row_start, seq_start_pos,
        n_seqs, T_draft, max_b_per_seq, Hq, Hkv, swa_window, ring_cap, layer_kv_elem_off,
        stream, seq_kv_pos_base, part_m, part_l, part_o, max_splits);
}

void launch_dflash2_batch_conv_res_norm_bf16(
    const __nv_bfloat16* X_in,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta,
    __nv_bfloat16*       H_res,
    const float*         norm_w,
    __nv_bfloat16*       X_norm_out,
    const int32_t*       seq_row_start,
    int n_seqs, int T_draft, int H, int conv_group_size, int side, float eps, int k_conv,
    bool compact_skip_anchors,
    cudaStream_t stream
) {
    (void)k_conv; // Muse DFlash-2 strictly uses `K_CONV = 2`.
    kd::launch_dflash2_batch_conv_res_norm_bf16_t<2>(
        X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
        seq_row_start, n_seqs, T_draft, H, conv_group_size, side, eps, compact_skip_anchors, stream);
}

void launch_dflash2_batch_selector_topk(
    const float*         U_logits,
    float*               blk_val_scratch,
    int32_t*             blk_idx_scratch,
    float*               cand_unary,
    int32_t*             cand_ids,
    int T_scored, int K_sel, int V,
    cudaStream_t stream,
    const int32_t* vocab_ids,
    const __nv_bfloat16* succ_cb_prefetch,
    int R_prefetch
) {
    kd::launch_dflash2_batch_selector_topk_t<16>(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        T_scored, K_sel, V, stream, vocab_ids, succ_cb_prefetch, R_prefetch);
}

void launch_dflash2_batch_selector_walk(
    const int32_t*       seq_anchor_tok,
    const int32_t*       seq_row_start,
    const int32_t*       cand_ids,
    const float*         cand_unary,
    const __nv_bfloat16* Z_proj,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    int32_t*             out_verify_toks,
    int n_seqs, int K_sel, int R, int V_global,
    bool scored_is_compacted,
    cudaStream_t stream
) {
    kd::launch_dflash2_batch_selector_walk_t<16>(
        seq_anchor_tok, seq_row_start, cand_ids, cand_unary, Z_proj, pred_cb, succ_cb,
        out_verify_toks, n_seqs, K_sel, R, V_global, scored_is_compacted, stream);
}

void launch_dflash2_batch_extract_draft_tokens(
    const int32_t* seq_anchor_tok,
    const int32_t* seq_row_start,
    const int32_t* draft_toks_in,
    int32_t*       out_verify_tok,
    int n_seqs, int T_verify,
    bool input_is_compacted,
    const int32_t* vocab_ids,
    cudaStream_t stream
) {
    kd::launch_dflash2_batch_extract_draft_tokens(
        seq_anchor_tok, seq_row_start, draft_toks_in, out_verify_tok,
        n_seqs, T_verify, input_is_compacted, vocab_ids, stream);
}

// ============================================================================
// Group E Launcher Implementation (Track D5 On-GPU Top-K Logprobs)
// ============================================================================

void launch_dense_gpu_top_logprobs(
    const float* d_logits,
    const int32_t* d_row_indices,
    const int32_t* d_chosen_ids,
    const int32_t* d_top_ks,
    optc::GpuTokenLogprobPod* d_out,
    int n_rows,
    int vocab_size,
    size_t row_stride,
    int uniform_top_k,
    cudaStream_t stream
) {
    kd::launch_gpu_top_logprobs(
        d_logits, d_row_indices, d_chosen_ids, d_top_ks, d_out,
        n_rows, vocab_size, row_stride, uniform_top_k, stream);
}

void launch_dense_apply_token_bitmask(
    float* d_logits,
    const uint32_t* d_bitmask,
    int vocab_size,
    cudaStream_t stream
) {
    kd::launch_apply_token_bitmask(d_logits, d_bitmask, vocab_size, stream);
}

void launch_dense_apply_token_bitmask_batch(
    float* d_logits,
    const uint32_t* d_bitmasks,
    int n_rows,
    int vocab_size,
    size_t logit_row_stride,
    size_t mask_row_stride_words,
    const uint8_t* d_row_active,
    cudaStream_t stream
) {
    kd::launch_apply_token_bitmask_batch(
        d_logits, d_bitmasks, n_rows, vocab_size,
        logit_row_stride, mask_row_stride_words, d_row_active, stream);
}

} // namespace optc::dense_launch
