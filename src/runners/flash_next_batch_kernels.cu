// Flash-Next-125B Continuous Batching (`c=2..64`) Kernel TU
// (`src/runners/flash_next_batch_kernels.cu`, sm_120a, -rdc=false)
//
// Owns ONLY `kernels/flash_next_batch_kernels.cuh` (100% disjoint from `flash_next_ops_kernels.cu`
// and `flash_next_gemm_kernels.cu` -> zero LNK2005 duplicate symbols, 0 B spills/stack/lmem,
// <= 48 KiB static SMEM, 0 B dynamic SMEM, 0 `[R+UR]` SASS).
// Implements all `optc::fn_batch::launch_*` wrappers + Split-KV scratch helper and enforces
// compile-time ABI parity with `optc::PagedKvDeviceView` and kernel descriptors.

#include "flash_next_batch_launchers.hpp"
#include "optc/paged_kv_pool.hpp"
#include "flash_next_batch_kernels.cuh"
#include "dflash2_batch_drafter.cuh"

#include <cstddef>
#include <type_traits>

namespace optc::fn_batch {

namespace kb = ::optc::kernels::fn_batch;

// ============================================================================
// Compile-Time ABI & Layout Parity Checks
// ============================================================================
static_assert(kFnBatchMaxSlots           == kb::kFnBatchMaxSlots);
static_assert(kFnBatchMaxSubTensors      == kb::kFnBatchMaxSubTensors);
static_assert(kFnBatchMaxTokBudget       == kb::kFnBatchMaxTokBudget);
static_assert(kFnBatchKvPageTokens       == kb::kFnBatchKvPageTokens);
static_assert(kFnBatchIdxBlockTokens     == kb::kFnBatchIdxBlockTokens);
static_assert(kFnBatchIdxBlocksPerPage   == kb::kFnBatchIdxBlocksPerPage);
static_assert(kFnBatchIdxBudgetBlocksMax == kb::kFnBatchIdxBudgetBlocksMax);
static_assert(kFnBatchIdxSlotCapMax      == kb::kFnBatchIdxSlotCapMax);
static_assert(kFnBatchIdxScoreTileRows   == kb::kFnBatchIdxScoreTileRows);
static_assert(kFnBatchGraphPenEntriesCap == kb::kFnBatchGraphPenEntriesCap);
static_assert(kFnBatchSamplerStage1Blks  == kb::kFnBatchSamplerStage1Blks);
static_assert(kFnBatchSamplerMaxTopK     == kb::kFnBatchSamplerMaxTopK);
static_assert(kFnBatchPleConvStateLen    == kb::kFnBatchPleConvStateLen);
static_assert(kFnBatchPleConvDilation    == kb::kFnBatchPleConvDilation);
static_assert(kFnBatchIdxKRawRows        == kb::kFnBatchIdxKRawRows);
static_assert(kFnBatchSpecMaxTokens      == kb::kFnBatchSpecMaxTokens);
static_assert(kFnBatchMaxQsaLayers       == kb::kFnBatchMaxQsaLayers);
static_assert(kFnBatchSpecMaxSlots       == ::optc::kernels::kDFlash2BatchMaxSlots);
static_assert(kFnBatchSpecMaxTokens      == ::optc::kernels::kDFlash2BatchMaxTokens);
static_assert(kFnBatchDFlash2MaxLayers   == ::optc::kernels::kDFlash2BatchMaxLayers);
static_assert(kFnBatchDFlash2TopKBlocks  == ::optc::kernels::kDFlash2BatchTopKBlocks);
static_assert(kFnBatchNumBuckets         == kb::kFnBatchNumBuckets);

// Exact ABI parity: `optc::fn_batch::*` <-> `optc::kernels::fn_batch::*`
static_assert(std::is_standard_layout_v<kb::FlashNextBatchQsaKvDesc>);
static_assert(sizeof(FlashNextBatchQsaKvDesc)  == sizeof(kb::FlashNextBatchQsaKvDesc));
static_assert(alignof(FlashNextBatchQsaKvDesc) == alignof(kb::FlashNextBatchQsaKvDesc));
static_assert(offsetof(FlashNextBatchQsaKvDesc, pool_base)          == offsetof(kb::FlashNextBatchQsaKvDesc, pool_base));
static_assert(offsetof(FlashNextBatchQsaKvDesc, d_block_tables)     == offsetof(kb::FlashNextBatchQsaKvDesc, d_block_tables));
static_assert(offsetof(FlashNextBatchQsaKvDesc, bt_stride)          == offsetof(kb::FlashNextBatchQsaKvDesc, bt_stride));
static_assert(offsetof(FlashNextBatchQsaKvDesc, max_slots)          == offsetof(kb::FlashNextBatchQsaKvDesc, max_slots));
static_assert(offsetof(FlashNextBatchQsaKvDesc, num_layers)         == offsetof(kb::FlashNextBatchQsaKvDesc, num_layers));
static_assert(offsetof(FlashNextBatchQsaKvDesc, page_tokens)        == offsetof(kb::FlashNextBatchQsaKvDesc, page_tokens));
static_assert(offsetof(FlashNextBatchQsaKvDesc, num_sub_tensors)    == offsetof(kb::FlashNextBatchQsaKvDesc, num_sub_tensors));
static_assert(offsetof(FlashNextBatchQsaKvDesc, page_stride_bytes)  == offsetof(kb::FlashNextBatchQsaKvDesc, page_stride_bytes));
static_assert(offsetof(FlashNextBatchQsaKvDesc, layer_stride_bytes) == offsetof(kb::FlashNextBatchQsaKvDesc, layer_stride_bytes));
static_assert(offsetof(FlashNextBatchQsaKvDesc, sub_offsets)        == offsetof(kb::FlashNextBatchQsaKvDesc, sub_offsets));
static_assert(offsetof(FlashNextBatchQsaKvDesc, sub_bytes)          == offsetof(kb::FlashNextBatchQsaKvDesc, sub_bytes));

static_assert(std::is_standard_layout_v<kb::FlashNextBatchStateSlabDesc>);
static_assert(sizeof(FlashNextBatchStateSlabDesc)  == sizeof(kb::FlashNextBatchStateSlabDesc));
static_assert(alignof(FlashNextBatchStateSlabDesc) == alignof(kb::FlashNextBatchStateSlabDesc));
static_assert(offsetof(FlashNextBatchStateSlabDesc, d_slot_ptrs)           == offsetof(kb::FlashNextBatchStateSlabDesc, d_slot_ptrs));
static_assert(offsetof(FlashNextBatchStateSlabDesc, off_gdn_S)             == offsetof(kb::FlashNextBatchStateSlabDesc, off_gdn_S));
static_assert(offsetof(FlashNextBatchStateSlabDesc, gdn_s_layer_bytes)     == offsetof(kb::FlashNextBatchStateSlabDesc, gdn_s_layer_bytes));
static_assert(offsetof(FlashNextBatchStateSlabDesc, off_gdn_conv)          == offsetof(kb::FlashNextBatchStateSlabDesc, off_gdn_conv));
static_assert(offsetof(FlashNextBatchStateSlabDesc, gdn_conv_layer_bytes)  == offsetof(kb::FlashNextBatchStateSlabDesc, gdn_conv_layer_bytes));
static_assert(offsetof(FlashNextBatchStateSlabDesc, off_ple_conv)          == offsetof(kb::FlashNextBatchStateSlabDesc, off_ple_conv));
static_assert(offsetof(FlashNextBatchStateSlabDesc, off_idx_k_raw)         == offsetof(kb::FlashNextBatchStateSlabDesc, off_idx_k_raw));
static_assert(offsetof(FlashNextBatchStateSlabDesc, idx_k_raw_layer_bytes) == offsetof(kb::FlashNextBatchStateSlabDesc, idx_k_raw_layer_bytes));
static_assert(offsetof(FlashNextBatchStateSlabDesc, n_gdn_layers)          == offsetof(kb::FlashNextBatchStateSlabDesc, n_gdn_layers));
static_assert(offsetof(FlashNextBatchStateSlabDesc, n_qsa_layers)          == offsetof(kb::FlashNextBatchStateSlabDesc, n_qsa_layers));
static_assert(offsetof(FlashNextBatchStateSlabDesc, max_slots)             == offsetof(kb::FlashNextBatchStateSlabDesc, max_slots));
static_assert(offsetof(FlashNextBatchStateSlabDesc, s_fp16)                == offsetof(kb::FlashNextBatchStateSlabDesc, s_fp16));

static_assert(std::is_standard_layout_v<kb::FlashNextBatchSampleParamsDevice>);
static_assert(sizeof(FlashNextBatchSampleParamsDevice)  == sizeof(kb::FlashNextBatchSampleParamsDevice));
static_assert(alignof(FlashNextBatchSampleParamsDevice) == alignof(kb::FlashNextBatchSampleParamsDevice));
static_assert(offsetof(FlashNextBatchSampleParamsDevice, temperature)        == offsetof(kb::FlashNextBatchSampleParamsDevice, temperature));
static_assert(offsetof(FlashNextBatchSampleParamsDevice, top_p)              == offsetof(kb::FlashNextBatchSampleParamsDevice, top_p));
static_assert(offsetof(FlashNextBatchSampleParamsDevice, min_p)              == offsetof(kb::FlashNextBatchSampleParamsDevice, min_p));
static_assert(offsetof(FlashNextBatchSampleParamsDevice, presence_penalty)   == offsetof(kb::FlashNextBatchSampleParamsDevice, presence_penalty));
static_assert(offsetof(FlashNextBatchSampleParamsDevice, frequency_penalty)  == offsetof(kb::FlashNextBatchSampleParamsDevice, frequency_penalty));
static_assert(offsetof(FlashNextBatchSampleParamsDevice, repetition_penalty) == offsetof(kb::FlashNextBatchSampleParamsDevice, repetition_penalty));
static_assert(offsetof(FlashNextBatchSampleParamsDevice, top_k)              == offsetof(kb::FlashNextBatchSampleParamsDevice, top_k));
static_assert(offsetof(FlashNextBatchSampleParamsDevice, pos)                == offsetof(kb::FlashNextBatchSampleParamsDevice, pos));
static_assert(offsetof(FlashNextBatchSampleParamsDevice, seed)               == offsetof(kb::FlashNextBatchSampleParamsDevice, seed));

static_assert(std::is_standard_layout_v<kb::FlashNextSparsePenaltyEntry>);
static_assert(sizeof(FlashNextSparsePenaltyEntry)  == sizeof(kb::FlashNextSparsePenaltyEntry));
static_assert(alignof(FlashNextSparsePenaltyEntry) == alignof(kb::FlashNextSparsePenaltyEntry));
static_assert(offsetof(FlashNextSparsePenaltyEntry, token_id) == offsetof(kb::FlashNextSparsePenaltyEntry, token_id));
static_assert(offsetof(FlashNextSparsePenaltyEntry, count)    == offsetof(kb::FlashNextSparsePenaltyEntry, count));

static_assert(std::is_standard_layout_v<kb::FlashNextBatchSparsePenalties>);
static_assert(sizeof(FlashNextBatchSparsePenalties)  == sizeof(kb::FlashNextBatchSparsePenalties));
static_assert(alignof(FlashNextBatchSparsePenalties) == alignof(kb::FlashNextBatchSparsePenalties));
static_assert(offsetof(FlashNextBatchSparsePenalties, entries)     == offsetof(kb::FlashNextBatchSparsePenalties, entries));
static_assert(offsetof(FlashNextBatchSparsePenalties, row_offsets) == offsetof(kb::FlashNextBatchSparsePenalties, row_offsets));
static_assert(offsetof(FlashNextBatchSparsePenalties, use_pen)     == offsetof(kb::FlashNextBatchSparsePenalties, use_pen));

static_assert(std::is_standard_layout_v<kb::FlashNextSoloQsaLayerSrc>);
static_assert(sizeof(FlashNextSoloQsaLayerSrc)  == sizeof(kb::FlashNextSoloQsaLayerSrc));
static_assert(alignof(FlashNextSoloQsaLayerSrc) == alignof(kb::FlashNextSoloQsaLayerSrc));
static_assert(offsetof(FlashNextSoloQsaLayerSrc, kv_k4v4)      == offsetof(kb::FlashNextSoloQsaLayerSrc, kv_k4v4));
static_assert(offsetof(FlashNextSoloQsaLayerSrc, kv_sc)        == offsetof(kb::FlashNextSoloQsaLayerSrc, kv_sc));
static_assert(offsetof(FlashNextSoloQsaLayerSrc, idx_k_i8)     == offsetof(kb::FlashNextSoloQsaLayerSrc, idx_k_i8));
static_assert(offsetof(FlashNextSoloQsaLayerSrc, idx_k_sc)     == offsetof(kb::FlashNextSoloQsaLayerSrc, idx_k_sc));
static_assert(offsetof(FlashNextSoloQsaLayerSrc, idx_k_raw)    == offsetof(kb::FlashNextSoloQsaLayerSrc, idx_k_raw));
static_assert(offsetof(FlashNextSoloQsaLayerSrc, k4_k_tail)    == offsetof(kb::FlashNextSoloQsaLayerSrc, k4_k_tail));
static_assert(offsetof(FlashNextSoloQsaLayerSrc, k4_v_tail)    == offsetof(kb::FlashNextSoloQsaLayerSrc, k4_v_tail));
static_assert(offsetof(FlashNextSoloQsaLayerSrc, k4_tail_pids) == offsetof(kb::FlashNextSoloQsaLayerSrc, k4_tail_pids));

static_assert(std::is_standard_layout_v<kb::FlashNextBatchIdxCommitDesc>);
static_assert(sizeof(FlashNextBatchIdxCommitDesc)  == sizeof(kb::FlashNextBatchIdxCommitDesc));
static_assert(alignof(FlashNextBatchIdxCommitDesc) == alignof(kb::FlashNextBatchIdxCommitDesc));
static_assert(offsetof(FlashNextBatchIdxCommitDesc, n_qsa_layers) == offsetof(kb::FlashNextBatchIdxCommitDesc, n_qsa_layers));
static_assert(offsetof(FlashNextBatchIdxCommitDesc, k_norm_w)     == offsetof(kb::FlashNextBatchIdxCommitDesc, k_norm_w));

static_assert(std::is_standard_layout_v<::optc::kernels::DFlash2BatchIngestDesc>);
static_assert(sizeof(FlashNextDFlash2IngestDesc)  == sizeof(::optc::kernels::DFlash2BatchIngestDesc));
static_assert(alignof(FlashNextDFlash2IngestDesc) == alignof(::optc::kernels::DFlash2BatchIngestDesc));
static_assert(offsetof(FlashNextDFlash2IngestDesc, n_layers)         == offsetof(::optc::kernels::DFlash2BatchIngestDesc, n_layers));
static_assert(offsetof(FlashNextDFlash2IngestDesc, Hkv)              == offsetof(::optc::kernels::DFlash2BatchIngestDesc, Hkv));
static_assert(offsetof(FlashNextDFlash2IngestDesc, uniform_ring_cap) == offsetof(::optc::kernels::DFlash2BatchIngestDesc, uniform_ring_cap));
static_assert(offsetof(FlashNextDFlash2IngestDesc, rope_theta)       == offsetof(::optc::kernels::DFlash2BatchIngestDesc, rope_theta));
static_assert(offsetof(FlashNextDFlash2IngestDesc, eps)              == offsetof(::optc::kernels::DFlash2BatchIngestDesc, eps));
static_assert(offsetof(FlashNextDFlash2IngestDesc, k_norm_w)         == offsetof(::optc::kernels::DFlash2BatchIngestDesc, k_norm_w));
static_assert(offsetof(FlashNextDFlash2IngestDesc, ring_caps)        == offsetof(::optc::kernels::DFlash2BatchIngestDesc, ring_caps));
static_assert(offsetof(FlashNextDFlash2IngestDesc, apply_rope)       == offsetof(::optc::kernels::DFlash2BatchIngestDesc, apply_rope));

namespace {

inline kb::FlashNextBatchQsaKvDesc to_kb(const FlashNextBatchQsaKvDesc& d) noexcept {
    kb::FlashNextBatchQsaKvDesc out{};
    out.pool_base          = d.pool_base;
    out.d_block_tables     = d.d_block_tables;
    out.bt_stride          = d.bt_stride;
    out.max_slots          = d.max_slots;
    out.num_layers         = d.num_layers;
    out.page_tokens        = d.page_tokens;
    out.num_sub_tensors    = d.num_sub_tensors;
    out.page_stride_bytes  = d.page_stride_bytes;
    out.layer_stride_bytes = d.layer_stride_bytes;
    for (int i = 0; i < kFnBatchMaxSubTensors; ++i) {
        out.sub_offsets[i] = d.sub_offsets[i];
        out.sub_bytes[i]   = d.sub_bytes[i];
    }
    return out;
}

inline kb::FlashNextBatchStateSlabDesc to_kb(const FlashNextBatchStateSlabDesc& s) noexcept {
    kb::FlashNextBatchStateSlabDesc out{};
    out.d_slot_ptrs           = s.d_slot_ptrs;
    out.off_gdn_S             = s.off_gdn_S;
    out.gdn_s_layer_bytes     = s.gdn_s_layer_bytes;
    out.off_gdn_conv          = s.off_gdn_conv;
    out.gdn_conv_layer_bytes  = s.gdn_conv_layer_bytes;
    out.off_ple_conv          = s.off_ple_conv;
    out.off_idx_k_raw         = s.off_idx_k_raw;
    out.idx_k_raw_layer_bytes = s.idx_k_raw_layer_bytes;
    out.n_gdn_layers          = s.n_gdn_layers;
    out.n_qsa_layers          = s.n_qsa_layers;
    out.max_slots             = s.max_slots;
    out.s_fp16                = s.s_fp16;
    return out;
}

inline kb::FlashNextBatchSparsePenalties to_kb(const FlashNextBatchSparsePenalties& p) noexcept {
    kb::FlashNextBatchSparsePenalties out{};
    out.entries     = reinterpret_cast<const kb::FlashNextSparsePenaltyEntry*>(p.entries);
    out.row_offsets = p.row_offsets;
    out.use_pen     = p.use_pen;
    return out;
}

inline kb::FlashNextBatchIdxCommitDesc to_kb(const FlashNextBatchIdxCommitDesc& d) noexcept {
    kb::FlashNextBatchIdxCommitDesc out{};
    out.n_qsa_layers = d.n_qsa_layers;
    for (int i = 0; i < kFnBatchMaxQsaLayers; ++i) {
        out.k_norm_w[i] = d.k_norm_w[i];
    }
    return out;
}

inline ::optc::kernels::DFlash2BatchIngestDesc to_df2(const FlashNextDFlash2IngestDesc& d) noexcept {
    ::optc::kernels::DFlash2BatchIngestDesc out{};
    out.n_layers         = d.n_layers;
    out.Hkv              = d.Hkv;
    out.uniform_ring_cap = d.uniform_ring_cap;
    out.rope_theta       = d.rope_theta;
    out.eps              = d.eps;
    for (int i = 0; i < kFnBatchDFlash2MaxLayers; ++i) {
        out.k_norm_w[i]   = d.k_norm_w[i];
        out.ring_caps[i]  = d.ring_caps[i];
        out.apply_rope[i] = d.apply_rope[i];
    }
    return out;
}

} // namespace

// ============================================================================
// Group A — Batched Layer-1 PLE Dilated Conv1d (Kernels 1 & 2)
// ============================================================================

void launch_fn_batch_ple_dilated_conv_decode(
    const float*                       gated,
    const __half*                      normed,
    const FlashNextBatchStateSlabDesc& slab,
    const __half*                      conv_w,
    __nv_bfloat16*                     X_hc4,
    const int32_t*                     d_row_to_slot,
    int B, int C,
    cudaStream_t stream
) {
    kb::launch_fn_batch_ple_dilated_conv_decode(
        gated, normed, to_kb(slab), conv_w, X_hc4, d_row_to_slot, B, C, stream);
}

void launch_fn_batch_ple_dilated_conv_varlen(
    const float*                       gated,
    const __half*                      normed,
    const FlashNextBatchStateSlabDesc& slab,
    const __half*                      conv_w,
    __nv_bfloat16*                     X_hc4,
    const int32_t*                     d_seq_slot_id,
    const int32_t*                     d_seq_row_start,
    int n_seqs, int C,
    cudaStream_t stream,
    bool spec_read_only,
    __half* d_ple_normed_spec
) {
    kb::launch_fn_batch_ple_dilated_conv_varlen(
        gated, normed, to_kb(slab), conv_w, X_hc4, d_seq_slot_id, d_seq_row_start, n_seqs, C,
        stream, spec_read_only, d_ple_normed_spec);
}

void launch_fn_batch_ple_spec_commit(
    const FlashNextBatchStateSlabDesc& slab,
    const __half*                      d_ple_normed_spec,
    const int32_t*                     d_seq_slot_id,
    const int32_t*                     d_seq_row_start,
    const int32_t*                     d_seq_n_commit,
    int n_seqs, int C,
    cudaStream_t stream
) {
    kb::launch_fn_batch_ple_spec_commit(
        to_kb(slab), d_ple_normed_spec, d_seq_slot_id, d_seq_row_start, d_seq_n_commit, n_seqs, C, stream);
}

// ============================================================================
// Group B — Batched GDN Conv1d + SiLU + L2-Norm & Recurrence (Kernels 3..6)
// ============================================================================

void launch_fn_batch_gdn_conv_silu_l2norm_decode(
    const __half*                      qkv_raw,
    const FlashNextBatchStateSlabDesc& slab,
    int                                gdn_layer_idx,
    const __nv_bfloat16*               conv_w,
    __nv_bfloat16*                     Q,
    __nv_bfloat16*                     K,
    __nv_bfloat16*                     V,
    const int32_t*                     d_row_to_slot,
    int B, int Hk, int Hv,
    float q_scale,
    float eps,
    cudaStream_t stream
) {
    kb::launch_fn_batch_gdn_conv_silu_l2norm_decode(
        qkv_raw, to_kb(slab), gdn_layer_idx, conv_w, Q, K, V,
        d_row_to_slot, B, Hk, Hv, q_scale, eps, stream);
}

void launch_fn_batch_gdn_conv_silu_l2norm_varlen(
    const __half*                      qkv_raw,
    const FlashNextBatchStateSlabDesc& slab,
    int                                gdn_layer_idx,
    const __nv_bfloat16*               conv_w,
    __nv_bfloat16*                     Q,
    __nv_bfloat16*                     K,
    __nv_bfloat16*                     V,
    const int32_t*                     d_seq_slot_id,
    const int32_t*                     d_seq_row_start,
    int n_seqs, int Hk, int Hv,
    float q_scale,
    float eps,
    cudaStream_t stream,
    bool spec_read_only,
    __nv_bfloat16* d_gdn_raw_spec_layer
) {
    kb::launch_fn_batch_gdn_conv_silu_l2norm_varlen(
        qkv_raw, to_kb(slab), gdn_layer_idx, conv_w, Q, K, V,
        d_seq_slot_id, d_seq_row_start, n_seqs, Hk, Hv, q_scale, eps, stream,
        spec_read_only, d_gdn_raw_spec_layer);
}

void launch_fn_batch_gdn_decode_step(
    const FlashNextBatchStateSlabDesc& slab,
    int                                gdn_layer_idx,
    const __nv_bfloat16*               Q,
    const __nv_bfloat16*               K,
    const __nv_bfloat16*               V,
    const __half*                      Z_in,
    const float*                       decay,
    const float*                       beta,
    const float*                       norm_w,
    __half*                            Y_out,
    const int32_t*                     d_row_to_slot,
    int B, int Hk, int Hv,
    float eps,
    cudaStream_t stream
) {
    kb::launch_fn_batch_gdn_decode_step(
        to_kb(slab), gdn_layer_idx, Q, K, V, Z_in, decay, beta, norm_w, Y_out,
        d_row_to_slot, B, Hk, Hv, eps, stream);
}

void launch_fn_batch_gdn_varlen_prefill(
    const FlashNextBatchStateSlabDesc& slab,
    int                                gdn_layer_idx,
    const __nv_bfloat16*               Q,
    const __nv_bfloat16*               K,
    const __nv_bfloat16*               V,
    const __half*                      Z_in,
    const float*                       decay,
    const float*                       beta,
    const float*                       norm_w,
    __half*                            Y_out,
    const int32_t*                     d_seq_slot_id,
    const int32_t*                     d_seq_row_start,
    int n_seqs, int Hk, int Hv,
    float eps,
    cudaStream_t stream,
    bool spec_read_only
) {
    kb::launch_fn_batch_gdn_varlen_prefill(
        to_kb(slab), gdn_layer_idx, Q, K, V, Z_in, decay, beta, norm_w, Y_out,
        d_seq_slot_id, d_seq_row_start, n_seqs, Hk, Hv, eps, stream, spec_read_only);
}

void launch_fn_batch_gdn_spec_commit(
    const FlashNextBatchStateSlabDesc& slab,
    const __nv_bfloat16*               d_gdn_K_spec,
    const __nv_bfloat16*               d_gdn_V_spec,
    const float*                       d_gdn_dec_spec,
    const float*                       d_gdn_beta_spec,
    const __nv_bfloat16*               d_gdn_raw_spec,
    const int32_t*                     d_seq_slot_id,
    const int32_t*                     d_seq_row_start,
    const int32_t*                     d_seq_n_commit,
    int n_seqs, int spec_cap, int n_gdn_layers, int Hk, int Hv,
    cudaStream_t stream
) {
    kb::launch_fn_batch_gdn_spec_commit(
        to_kb(slab), d_gdn_K_spec, d_gdn_V_spec, d_gdn_dec_spec, d_gdn_beta_spec, d_gdn_raw_spec,
        d_seq_slot_id, d_seq_row_start, d_seq_n_commit, n_seqs, spec_cap, n_gdn_layers, Hk, Hv, stream);
}

void launch_fn_batch_convert_solo_gdn_s_to_fp16(
    const uint8_t* solo_base,
    size_t         solo_s_layer_bytes,
    uint8_t*       dst_base,
    size_t         dst_s_layer_bytes,
    int            Hv,
    int            n_gdn_layers,
    cudaStream_t   stream
) {
    kb::launch_fn_batch_convert_solo_gdn_s_to_fp16(
        solo_base, solo_s_layer_bytes, dst_base, dst_s_layer_bytes, Hv, n_gdn_layers, stream);
}

// ============================================================================
// Group C — Batched QSA K4V4 Paged Scatter, Indexer & Attention (Kernels 7..15)
// ============================================================================

void launch_fn_batch_qsa_norm_rope_scatter_k4v4(
    const __half*                  qg_raw,
    const __half*                  k_raw,
    const __half*                  v_raw,
    __nv_bfloat16*                 Q_out,
    __nv_bfloat16*                 gate_out,
    const float*                   q_norm_w,
    const float*                   k_norm_w,
    const FlashNextBatchQsaKvDesc& kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    int n_rows, int Hq, int Hkv,
    float rope_theta,
    float eps,
    cudaStream_t stream
) {
    kb::launch_fn_batch_qsa_norm_rope_scatter_k4v4(
        qg_raw, k_raw, v_raw, Q_out, gate_out, q_norm_w, k_norm_w,
        to_kb(kv_desc), qsa_layer_idx, d_row_to_slot, d_row_pos,
        n_rows, Hq, Hkv, rope_theta, eps, stream);
}

void launch_fn_batch_qsa_idx_q_norm_rope(
    const __half*  qk_raw,
    const float*   q_norm_w,
    const int32_t* d_row_to_slot,
    const int32_t* d_row_pos,
    int32_t*       Q_i8x4,
    float*         Q_sc,
    int n_rows, int H_idx, int D_idx,
    float rope_theta,
    float eps,
    cudaStream_t stream
) {
    kb::launch_fn_batch_qsa_idx_q_norm_rope(
        qk_raw, q_norm_w, d_row_to_slot, d_row_pos, Q_i8x4, Q_sc,
        n_rows, H_idx, D_idx, rope_theta, eps, stream);
}

void launch_fn_batch_qsa_idx_k_pack_decode(
    const __half*                      qk_raw,
    const float*                       k_norm_w,
    const FlashNextBatchStateSlabDesc& slab,
    const FlashNextBatchQsaKvDesc&     kv_desc,
    int                                qsa_layer_idx,
    const int32_t*                     d_row_to_slot,
    const int32_t*                     d_row_pos,
    int B, int H_idx, int D_idx,
    float rope_theta,
    float eps,
    cudaStream_t stream
) {
    kb::launch_fn_batch_qsa_idx_k_pack_decode(
        qk_raw, k_norm_w, to_kb(slab), to_kb(kv_desc), qsa_layer_idx,
        d_row_to_slot, d_row_pos, B, H_idx, D_idx, rope_theta, eps, stream);
}

void launch_fn_batch_qsa_idx_k_pack_varlen(
    const __half*                      qk_raw,
    const float*                       k_norm_w,
    const FlashNextBatchStateSlabDesc& slab,
    const FlashNextBatchQsaKvDesc&     kv_desc,
    int                                qsa_layer_idx,
    const int32_t*                     d_seq_slot_id,
    const int32_t*                     d_seq_row_start,
    const int32_t*                     d_row_pos,
    int n_seqs, int H_idx, int D_idx,
    float rope_theta,
    float eps,
    cudaStream_t stream,
    bool save_trailing_raw,
    float* d_idx_k_raw_spec_layer
) {
    kb::launch_fn_batch_qsa_idx_k_pack_varlen(
        qk_raw, k_norm_w, to_kb(slab), to_kb(kv_desc), qsa_layer_idx,
        d_seq_slot_id, d_seq_row_start, d_row_pos, n_seqs, H_idx, D_idx,
        rope_theta, eps, stream, save_trailing_raw, d_idx_k_raw_spec_layer);
}

void launch_fn_batch_qsa_idx_k_spec_commit(
    const float*                       d_idx_k_raw_spec_all,
    const FlashNextBatchIdxCommitDesc& desc,
    const FlashNextBatchStateSlabDesc& slab,
    const FlashNextBatchQsaKvDesc&     kv_desc,
    const int32_t*                     d_seq_slot_id,
    const int32_t*                     d_seq_row_start,
    const int32_t*                     d_seq_start_pos,
    const int32_t*                     d_seq_n_commit,
    int n_seqs, int spec_cap, int n_qsa_layers, int D_idx,
    float rope_theta,
    float eps,
    cudaStream_t stream
) {
    kb::launch_fn_batch_qsa_idx_k_spec_commit(
        d_idx_k_raw_spec_all, to_kb(desc), to_kb(slab), to_kb(kv_desc),
        d_seq_slot_id, d_seq_row_start, d_seq_start_pos, d_seq_n_commit,
        n_seqs, spec_cap, n_qsa_layers, D_idx, rope_theta, eps, stream);
}

void launch_fn_batch_qsa_idx_k_save_tail_varlen(
    const __half*                      qk_raw,
    const FlashNextBatchStateSlabDesc& slab,
    int                                qsa_layer_idx,
    const int32_t*                     d_seq_slot_id,
    const int32_t*                     d_seq_row_start,
    const int32_t*                     d_row_pos,
    int n_seqs, int H_idx, int D_idx,
    cudaStream_t stream
) {
    kb::launch_fn_batch_qsa_idx_k_save_tail_varlen(
        qk_raw, to_kb(slab), qsa_layer_idx, d_seq_slot_id, d_seq_row_start,
        d_row_pos, n_seqs, H_idx, D_idx, stream);
}

void launch_fn_batch_qsa_idx_fix_self_block_score(
    const __half*                      qk_raw_full,
    const float*                       k_norm_w,
    const FlashNextBatchStateSlabDesc& slab,
    int                                qsa_layer_idx,
    const int32_t*                     d_row_to_slot_full,
    const int32_t*                     d_row_pos_full,
    const int32_t*                     Q_i8x4_tile,
    const float*                       Q_sc_tile,
    __half*                            d_scores_fp16,
    int row_offset, int tile_rows, int scores_stride,
    int idx_budget, int H_idx, int D_idx,
    float rope_theta,
    float eps,
    cudaStream_t stream
) {
    kb::launch_fn_batch_qsa_idx_fix_self_block_score(
        qk_raw_full, k_norm_w, to_kb(slab), qsa_layer_idx,
        d_row_to_slot_full, d_row_pos_full, Q_i8x4_tile, Q_sc_tile,
        d_scores_fp16, row_offset, tile_rows, scores_stride,
        idx_budget, H_idx, D_idx, rope_theta, eps, stream);
}

void launch_fn_batch_qsa_idx_score_paged(
    const int32_t*                 Q_i8x4,
    const float*                   Q_sc,
    const FlashNextBatchQsaKvDesc& kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    __half*                        d_scores_fp16,
    int n_rows, int scores_stride,
    int idx_budget, int H_idx, int D_idx,
    cudaStream_t stream
) {
    kb::launch_fn_batch_qsa_idx_score_paged(
        Q_i8x4, Q_sc, to_kb(kv_desc), qsa_layer_idx,
        d_row_to_slot, d_row_pos, d_scores_fp16,
        n_rows, scores_stride, idx_budget, H_idx, D_idx, stream);
}

void launch_fn_batch_qsa_idx_topk(
    const __half*  d_scores_fp16,
    const int32_t* d_row_to_slot,
    const int32_t* d_row_pos,
    int32_t*       d_sparse_blocks,
    int n_rows, int scores_stride,
    int B_budget,
    int idx_budget,
    cudaStream_t stream
) {
    kb::launch_fn_batch_qsa_idx_topk(
        d_scores_fp16, d_row_to_slot, d_row_pos, d_sparse_blocks,
        n_rows, scores_stride, B_budget, idx_budget, stream);
}

void launch_fn_batch_qsa_k4v4_decode(
    const __nv_bfloat16*           Q,
    const __nv_bfloat16*           gate,
    const __half*                  qg_raw_interleaved,
    const FlashNextBatchQsaKvDesc& kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    const int32_t*                 d_sparse_blocks,
    int                            idx_budget_blocks,
    void*                          split_scratch,
    size_t                         split_scratch_bytes,
    int                            max_splits,
    __nv_bfloat16*                 Y,
    int B, int Hq, int Hkv,
    cudaStream_t stream
) {
    kb::launch_fn_batch_qsa_k4v4_decode(
        Q, gate, qg_raw_interleaved, to_kb(kv_desc), qsa_layer_idx,
        d_row_to_slot, d_row_pos, d_sparse_blocks, idx_budget_blocks,
        split_scratch, split_scratch_bytes, max_splits, Y, B, Hq, Hkv, stream);
}

void launch_fn_batch_qsa_k4v4_varlen_prefill(
    const __nv_bfloat16*           Q,
    const __nv_bfloat16*           gate,
    const __half*                  qg_raw_interleaved,
    const FlashNextBatchQsaKvDesc& kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    const int32_t*                 d_sparse_blocks,
    int                            idx_budget_blocks,
    void*                          split_scratch,
    size_t                         split_scratch_bytes,
    int                            max_splits,
    __nv_bfloat16*                 Y,
    int n_rows, int Hq, int Hkv,
    cudaStream_t stream
) {
    kb::launch_fn_batch_qsa_k4v4_varlen_prefill(
        Q, gate, qg_raw_interleaved, to_kb(kv_desc), qsa_layer_idx,
        d_row_to_slot, d_row_pos, d_sparse_blocks, idx_budget_blocks,
        split_scratch, split_scratch_bytes, max_splits, Y, n_rows, Hq, Hkv, stream);
}

size_t fn_batch_qsa_split_scratch_bytes(int max_rows, int Hq, int max_splits) noexcept {
    return kb::fn_batch_qsa_split_scratch_bytes(max_rows, Hq, max_splits);
}

// ============================================================================
// Group D — Emit Gather, Sparse Penalties, Sampler & Solo Migration (Kernels 16..17)
// ============================================================================

void launch_fn_batch_gather_emit_hc4(
    const __nv_bfloat16* X_hc4,
    const int32_t*       d_emit_row_idx,
    const int32_t*       d_emit_slot_id,
    __nv_bfloat16*       X_emit_hc4,
    int n_emit, int H,
    cudaStream_t stream
) {
    kb::launch_fn_batch_gather_emit_hc4(
        X_hc4, d_emit_row_idx, d_emit_slot_id, X_emit_hc4, n_emit, H, stream);
}

void launch_fn_batch_apply_sparse_penalties(
    float*                                  Logits,
    const FlashNextBatchSampleParamsDevice* d_params,
    const int32_t*                          d_emit_slot_id,
    const FlashNextBatchSparsePenalties&    penalties,
    int n_emit, int V,
    cudaStream_t stream
) {
    kb::launch_fn_batch_apply_sparse_penalties(
        Logits, reinterpret_cast<const kb::FlashNextBatchSampleParamsDevice*>(d_params),
        d_emit_slot_id, to_kb(penalties), n_emit, V, stream);
}

void launch_fn_batch_sample(
    const float*                            Logits,
    float*                                  blk_val,
    int32_t*                                blk_idx,
    const FlashNextBatchSampleParamsDevice* d_params,
    const int32_t*                          d_emit_pos,
    const int32_t*                          d_emit_slot_id,
    int32_t*                                out_tokens,
    int32_t*                                out_tokens_mapped,
    int n_emit, int V,
    cudaStream_t stream
) {
    kb::launch_fn_batch_sample(
        Logits, blk_val, blk_idx,
        reinterpret_cast<const kb::FlashNextBatchSampleParamsDevice*>(d_params),
        d_emit_pos, d_emit_slot_id, out_tokens, out_tokens_mapped, n_emit, V, stream);
}

void launch_fn_migrate_solo_qsa_kv_to_paged(
    const FlashNextSoloQsaLayerSrc*    d_solo_layers,
    const FlashNextBatchQsaKvDesc&     kv_desc,
    const FlashNextBatchStateSlabDesc& slab,
    int32_t                            slot_id,
    int32_t                            committed_pos,
    int32_t                            Hkv,
    int32_t                            idx_head_dim,
    int32_t                            idx_raw_ring_mask,
    int32_t                            k4v4_tail_pages,
    cudaStream_t                       stream
) {
    kb::launch_fn_migrate_solo_qsa_kv_to_paged(
        reinterpret_cast<const kb::FlashNextSoloQsaLayerSrc*>(d_solo_layers),
        to_kb(kv_desc), to_kb(slab), slot_id, committed_pos, Hkv,
        idx_head_dim, idx_raw_ring_mask, k4v4_tail_pages, stream);
}

// ============================================================================
// Group E — PR #39 Batched DFlash-2 Speculation Launchers (`c = 2..8`, `T <= 32`)
// ============================================================================

void launch_fn_batch_compact_taps(
    const __nv_bfloat16* tap_src,
    const int32_t*       src_rows,
    __nv_bfloat16*       tap_dst,
    int T_acc, int row_elems,
    cudaStream_t stream
) {
    kb::launch_fn_batch_compact_taps(tap_src, src_rows, tap_dst, T_acc, row_elems, stream);
}

void launch_fn_dflash2_batch_pack_draft_inputs(
    const int32_t* seq_anchor_tok,
    const int32_t* seq_start_pos,
    const int32_t* seq_row_start,
    int32_t*       out_tok_ids,
    int32_t*       out_abs_pos,
    int n_seqs, int T_draft, int32_t mask_token_id,
    cudaStream_t stream
) {
    ::optc::kernels::launch_dflash2_batch_pack_draft_inputs(
        seq_anchor_tok, seq_start_pos, seq_row_start, out_tok_ids, out_abs_pos,
        n_seqs, T_draft, mask_token_id, stream);
}

void launch_fn_dflash2_batch_embed_norm0(
    const __nv_bfloat16* W_embed,
    const float*         norm0_w,
    const int32_t*       tok_ids,
    __nv_bfloat16*       H_out,
    __nv_bfloat16*       X_norm_out,
    int T_draft, int H, int V, float eps,
    cudaStream_t stream
) {
    ::optc::kernels::launch_dflash2_batch_embed_norm0(
        W_embed, norm0_w, tok_ids, H_out, X_norm_out, T_draft, H, V, eps, stream);
}

void launch_fn_dflash2_batch_ingest_ctx_kv_varlen(
    const __nv_bfloat16*            KV_ctx_all,
    const FlashNextDFlash2IngestDesc& desc,
    void* const*                    d_slot_kv_ptrs,
    const int32_t*                  seq_slot_id,
    const int32_t*                  seq_row_start,
    const int32_t*                  seq_start_pos,
    int n_seqs, int T_acc,
    cudaStream_t stream
) {
    ::optc::kernels::launch_dflash2_batch_ingest_ctx_kv_varlen(
        KV_ctx_all, to_df2(desc), d_slot_kv_ptrs, seq_slot_id, seq_row_start, seq_start_pos,
        n_seqs, T_acc, stream);
}

void launch_fn_dflash2_batch_dyn_conv_varlen(
    const __nv_bfloat16* X,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta,
    __nv_bfloat16*       Y,
    const int32_t*       seq_row_start,
    int n_seqs, int T_draft, int H, int conv_group_size, int side, int k_conv,
    cudaStream_t stream
) {
    ::optc::kernels::launch_dflash2_batch_dyn_conv_varlen(
        X, base_kernel, delta, Y, seq_row_start, n_seqs, T_draft, H, conv_group_size, side, k_conv, stream);
}

void launch_fn_dflash2_batch_qkv_prep_block(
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
    ::optc::kernels::launch_dflash2_batch_qkv_prep_block(
        QKV_block, q_norm_w, k_norm_w, row_abs_pos, Q_out, K_out, V_out,
        T_draft, Hq, Hkv, rope_theta, eps, apply_rope, stream);
}

void launch_fn_dflash2_batch_swa_attn_varlen(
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
    const int32_t* seq_kv_pos_base
) {
    ::optc::kernels::launch_dflash2_batch_swa_attn_varlen(
        Q_block, d_slot_kv_ptrs, K_block, V_block, Out,
        seq_slot_id, seq_row_start, seq_start_pos,
        n_seqs, T_draft, max_b_per_seq, Hq, Hkv, swa_window, ring_cap,
        layer_kv_elem_off, apply_rope, stream, seq_kv_pos_base);
}

void launch_fn_dflash2_batch_conv_res_norm_bf16(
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
    ::optc::kernels::launch_dflash2_batch_conv_res_norm_bf16(
        X_in, base_kernel, delta, H_res, norm_w, X_norm_out, seq_row_start,
        n_seqs, T_draft, H, conv_group_size, side, eps, k_conv, compact_skip_anchors, stream);
}

void launch_fn_dflash2_batch_selector_topk(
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
    ::optc::kernels::launch_dflash2_batch_selector_topk(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        T_scored, K_sel, V, stream, vocab_ids, succ_cb_prefetch, R_prefetch);
}

void launch_fn_dflash2_batch_selector_walk(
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
    ::optc::kernels::launch_dflash2_batch_selector_walk(
        seq_anchor_tok, seq_row_start, cand_ids, cand_unary, Z_proj, pred_cb, succ_cb,
        out_verify_toks, n_seqs, K_sel, R, V_global, scored_is_compacted, stream);
}

void launch_fn_dflash2_batch_extract_draft_tokens(
    const int32_t* seq_anchor_tok,
    const int32_t* seq_row_start,
    const int32_t* draft_toks_in,
    int32_t*       out_verify_tok,
    int n_seqs, int T_verify,
    bool input_is_compacted,
    const int32_t* vocab_ids,
    cudaStream_t stream
) {
    ::optc::kernels::launch_dflash2_batch_extract_draft_tokens(
        seq_anchor_tok, seq_row_start, draft_toks_in, out_verify_tok,
        n_seqs, T_verify, input_is_compacted, vocab_ids, stream);
}

// ============================================================================
// Group F — Track D3b (`A7-v2`) Batched Cold-KV + DeepSelect v2 + StrideKV Kernels
// ============================================================================
namespace {

namespace kbd = ::optc::kernels::fn_batch::detail;

static __global__ __launch_bounds__(128, 4)
void fn_batch_qsa_norm_rope_scatter_k4v4_cold_kernel(
    const __half*           __restrict__ qg_raw,
    const __half*           __restrict__ k_raw,
    const __half*           __restrict__ v_raw,
    __nv_bfloat16*          __restrict__ Q_out,
    __nv_bfloat16*          __restrict__ gate_out,
    const float*            __restrict__ q_norm_w,
    const float*            __restrict__ k_norm_w,
    kb::FlashNextBatchQsaKvDesc          kv_desc,
    FlashNextBatchColdKvDesc             cold_desc,
    const int32_t*          __restrict__ d_row_to_slot,
    const int32_t*          __restrict__ d_row_pos,
    int n_rows, int Hq, int Hkv,
    float rope_theta, float eps
) {
    constexpr int D = kbd::kQsaHeadDim; // 256
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r    = static_cast<int>(blockIdx.x) * 4 + warp;
    const int h    = static_cast<int>(blockIdx.y);
    if (r >= n_rows || h >= Hq + Hkv) return;

    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;

    const int  pos   = __ldg(d_row_pos + r);
    const bool is_q  = (h < Hq);
    const int  h_idx = is_q ? h : (h - Hq);
    const int  d0    = lane * 8;

    auto apply_rmsnorm_imrope = [&](float (&v)[8], const float* gam) {
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);

        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gam + d0));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gam + d0 + 4));
        v[0] *= inv_rms * g0.x; v[1] *= inv_rms * g0.y;
        v[2] *= inv_rms * g0.z; v[3] *= inv_rms * g0.w;
        v[4] *= inv_rms * g1.x; v[5] *= inv_rms * g1.y;
        v[6] *= inv_rms * g1.z; v[7] *= inv_rms * g1.w;

        const bool   is_lo     = (lane < 4);
        const int    pair_base = (lane & 3) * 8;
        const double pos_d     = static_cast<double>(pos);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float partner = __shfl_xor_sync(0xffffffffu, v[i], 4);
            if (lane < 8) {
                const double inv_f = kbd::inv_freq_nrot64_f64(pair_base + i, rope_theta);
                float sv, cv;
                kbd::rope_sincos_f32(pos_d, inv_f, sv, cv);
                v[i] = is_lo ? fmaf(v[i], cv, -partner * sv) : fmaf(v[i], cv, partner * sv);
            }
        }
    };

    if (is_q) {
        const size_t q_src_off = (static_cast<size_t>(r) * Hq + h_idx) * (2ULL * D) + d0;
        const uint4  q_raw_u4  = __ldg(reinterpret_cast<const uint4*>(qg_raw + q_src_off));
        const auto*  qh2       = reinterpret_cast<const __half2*>(&q_raw_u4);
        float qf[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __half22float2(qh2[p]);
            qf[p * 2 + 0] = f.x;
            qf[p * 2 + 1] = f.y;
        }
        if (gate_out != nullptr) {
            const uint4 g_raw_u4 = __ldg(reinterpret_cast<const uint4*>(qg_raw + q_src_off + D));
            const auto* gh2      = reinterpret_cast<const __half2*>(&g_raw_u4);
            uint4 g_out_u4;
            auto* gb2 = reinterpret_cast<__nv_bfloat162*>(&g_out_u4);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 fg = __half22float2(gh2[p]);
                gb2[p] = __floats2bfloat162_rn(fg.x, fg.y);
            }
            *reinterpret_cast<uint4*>(gate_out + (static_cast<size_t>(r) * Hq + h_idx) * D + d0) = g_out_u4;
        }
        apply_rmsnorm_imrope(qf, q_norm_w);
        uint4 out_u4;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) ob[p] = __floats2bfloat162_rn(qf[p * 2 + 0], qf[p * 2 + 1]);
        *reinterpret_cast<uint4*>(Q_out + (static_cast<size_t>(r) * Hq + h_idx) * D + d0) = out_u4;
        return;
    }

    const int32_t phys_page = kv_desc.lookup_page(slot, pos >> 9);
    if (phys_page < 0) return;
    const int blk_in_page = (pos & 511) >> 2;
    const int tok_in_blk  = pos & 3;
    const int global_blk  = phys_page * 128 + blk_in_page;
    if (global_blk < 0 || global_blk >= cold_desc.max_blocks) return;

    const size_t kv_off = (static_cast<size_t>(r) * Hkv + h_idx) * D + d0;
    const uint4  k_u4   = __ldg(reinterpret_cast<const uint4*>(k_raw + kv_off));
    const uint4  v_u4   = __ldg(reinterpret_cast<const uint4*>(v_raw + kv_off));
    const auto*  kh2    = reinterpret_cast<const __half2*>(&k_u4);
    const auto*  vh2    = reinterpret_cast<const __half2*>(&v_u4);

    float kf[8], vf[8];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 fk = __half22float2(kh2[p]);
        const float2 fv = __half22float2(vh2[p]);
        kf[p * 2 + 0] = fk.x; kf[p * 2 + 1] = fk.y;
        const __nv_bfloat162 vb = __floats2bfloat162_rn(fv.x, fv.y);
        const float2 fvb = __bfloat1622float2(vb);
        vf[p * 2 + 0] = fvb.x; vf[p * 2 + 1] = fvb.y;
    }
    apply_rmsnorm_imrope(kf, k_norm_w);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const __nv_bfloat162 kb = __floats2bfloat162_rn(kf[p * 2 + 0], kf[p * 2 + 1]);
        const float2 fkb = __bfloat1622float2(kb);
        kf[p * 2 + 0] = fkb.x; kf[p * 2 + 1] = fkb.y;
    }

    kbd::wht256_warp_8(kf, lane);
    kbd::wht256_warp_8(vf, lane);

    const float    ksc  = kbd::compute_k4v4_scale_warp_8(kf);
    const float    vsc  = kbd::compute_k4v4_scale_warp_8(vf);
    const uint32_t k_pk = kbd::pack8_s4_interleaved(kf, 1.0f / ksc);
    const uint32_t v_pk = kbd::pack8_s4_interleaved(vf, 1.0f / vsc);

    // 1) Write directly to Host-RAM UVA `[max_blocks, Hkv, 1024 B]` + `[max_blocks, Hkv, 8 f32]`
    const size_t host_bidx = static_cast<size_t>(global_blk) * Hkv + h_idx;
    uint32_t* host_u32 = reinterpret_cast<uint32_t*>(cold_desc.d_host_kv_uva) + host_bidx * 256ULL;
    host_u32[tok_in_blk * 32 + lane]       = k_pk;
    host_u32[128 + tok_in_blk * 32 + lane] = v_pk;
    if (lane == 0) {
        cold_desc.d_host_sc_uva[host_bidx * 8 + tok_in_blk]     = ksc;
        cold_desc.d_host_sc_uva[host_bidx * 8 + 4 + tok_in_blk] = vsc;
    }

    // 2) If resident in GPU Hot-LRU, mirror-write so Hot-LRU stays coherent AND 100% Read-Only (0 dirty evictions!)
    if (cold_desc.d_blk_to_slot != nullptr && cold_desc.d_hot_kv != nullptr && cold_desc.d_hot_sc != nullptr) {
        const int32_t hot_slot = __ldg(cold_desc.d_blk_to_slot + global_blk);
        if (hot_slot >= 0) {
            const int hp = hot_slot >> 7;
            const int hb = hot_slot & 127;
            const size_t hot_bidx = (static_cast<size_t>(hp) * Hkv + h_idx) * 128ULL + hb;
            uint32_t* hot_u32 = reinterpret_cast<uint32_t*>(cold_desc.d_hot_kv) + hot_bidx * 256ULL;
            hot_u32[tok_in_blk * 32 + lane]       = k_pk;
            hot_u32[128 + tok_in_blk * 32 + lane] = v_pk;
            if (lane == 0) {
                cold_desc.d_hot_sc[hot_bidx * 8 + tok_in_blk]     = ksc;
                cold_desc.d_hot_sc[hot_bidx * 8 + 4 + tok_in_blk] = vsc;
            }
        }
    }
}

static __global__ __launch_bounds__(32)
void fn_batch_qsa_idx_q_norm_rope_lerp_kernel(
    const __half*  __restrict__ qk_raw,
    const float*   __restrict__ q_norm_w,
    const int32_t* __restrict__ d_row_to_slot,
    const int32_t* __restrict__ d_row_pos,
    int32_t*       __restrict__ Q_i8x4,
    float*         __restrict__ Q_sc,
    __half*        __restrict__ d_q_prev_slots,       // [max_slots, H_idx, D_idx]
    int32_t*       __restrict__ d_q_prev_valid_slots, // [max_slots]
    int n_rows, int H_idx, int D_idx,
    float rope_theta, float eps,
    bool lerp_prev, bool save_prev
) {
    const int r    = static_cast<int>(blockIdx.x);
    const int h    = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (r >= n_rows || h >= H_idx) return;

    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;

    const int pos = __ldg(d_row_pos + r);
    const int d0  = lane * 4;
    const __half* src = qk_raw + static_cast<size_t>(r) * static_cast<size_t>((H_idx + 1) * D_idx) +
                        static_cast<size_t>(h) * D_idx + d0;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __half2float(src[i]);

    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D_idx)) + eps);
    const float4 gw = __ldg(reinterpret_cast<const float4*>(q_norm_w + d0));
    v[0] *= inv_rms * gw.x; v[1] *= inv_rms * gw.y;
    v[2] *= inv_rms * gw.z; v[3] *= inv_rms * gw.w;

    const bool   is_lo     = (lane < 8);
    const int    pair_base = (lane & 7) * 4;
    const double pos_d     = static_cast<double>(pos);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float partner = __shfl_xor_sync(0xffffffffu, v[i], 8);
        if (lane < 16) {
            const double inv_f = kbd::inv_freq_nrot64_f64(pair_base + i, rope_theta);
            float sv, cv;
            kbd::rope_sincos_f32(pos_d, inv_f, sv, cv);
            v[i] = is_lo ? fmaf(v[i], cv, -partner * sv) : fmaf(v[i], cv, partner * sv);
        }
    }

    if (save_prev && d_q_prev_slots != nullptr) {
        __half* dst = d_q_prev_slots + (static_cast<size_t>(slot) * H_idx + h) * D_idx + d0;
        *reinterpret_cast<__half2*>(dst + 0) = __floats2half2_rn(v[0], v[1]);
        *reinterpret_cast<__half2*>(dst + 2) = __floats2half2_rn(v[2], v[3]);
        if (h == 0 && lane == 0 && d_q_prev_valid_slots != nullptr) {
            d_q_prev_valid_slots[slot] = 1;
        }
    } else if (lerp_prev && d_q_prev_slots != nullptr) {
        const bool valid = (d_q_prev_valid_slots == nullptr) || (__ldg(d_q_prev_valid_slots + slot) != 0);
        if (valid) {
            const __half* prev = d_q_prev_slots + (static_cast<size_t>(slot) * H_idx + h) * D_idx + d0;
            const float2 p01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(prev + 0)));
            const float2 p23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(prev + 2)));
            v[0] = fmaf(0.5f, v[0], 0.5f * p01.x);
            v[1] = fmaf(0.5f, v[1], 0.5f * p01.y);
            v[2] = fmaf(0.5f, v[2], 0.5f * p23.x);
            v[3] = fmaf(0.5f, v[3], 0.5f * p23.y);
        }
    }

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc     = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
    const float inv_sc = 1.0f / sc;

    auto qi8 = [&](float x) -> uint32_t {
        const int q = max(-127, min(127, __float2int_rn(x * inv_sc)));
        return static_cast<uint32_t>(static_cast<int8_t>(q)) & 0xFFu;
    };
    const int32_t packed = static_cast<int32_t>(
        qi8(v[0]) | (qi8(v[1]) << 8) | (qi8(v[2]) << 16) | (qi8(v[3]) << 24));
    Q_i8x4[(static_cast<size_t>(r) * H_idx + h) * 32ULL + lane] = packed;
    if (lane == 0) {
        constexpr float kInvSqrt128 = 0.08838834764831845f;
        Q_sc[static_cast<size_t>(r) * H_idx + h] = sc * kInvSqrt128;
    }
}

static __global__ __launch_bounds__(256, 4)
void fn_batch_qsa_idx_add_residency_paged_kernel(
    __half*                     __restrict__ d_scores_fp16,
    kb::FlashNextBatchQsaKvDesc              kv_desc,
    const int32_t*              __restrict__ d_blk_to_slot,
    const float*                __restrict__ d_price,
    int qsa_layer_idx,
    const int32_t*              __restrict__ d_row_to_slot,
    const int32_t*              __restrict__ d_row_pos,
    int n_rows, int scores_stride, int max_blocks, int idx_budget, float base_scale
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;
    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;

    const int pos = __ldg(d_row_pos + r);
    const int nb  = (pos >= 0) ? ((pos + 1) >> 2) : 0;
    if (nb <= (idx_budget >> 2) || nb > scores_stride) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __half* srow = d_scores_fp16 + static_cast<size_t>(r) * scores_stride;

    float   sum = 0.0f;
    int32_t cnt = 0;
    for (int b = tid; b < nb; b += 256) {
        const float v = __half2float(__ldg(srow + b));
        if ((__float_as_uint(v) & 0x7F800000u) != 0x7F800000u) {
            sum += v;
            ++cnt;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
        cnt += __shfl_xor_sync(0xffffffffu, cnt, o);
    }
    __shared__ float   sh_sum[8];
    __shared__ int32_t sh_cnt[8];
    __shared__ float   sh_delta;
    if (lane == 0) { sh_sum[warp] = sum; sh_cnt[warp] = cnt; }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f; int32_t tc = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { ts += sh_sum[w]; tc += sh_cnt[w]; }
        const float mean = (tc > 0) ? (ts / static_cast<float>(tc)) : 0.0f;
        const float pq   = (d_price != nullptr) ? __ldg(d_price + qsa_layer_idx) : 0.0f;
        sh_delta = (base_scale + pq) * fmaxf(mean, 0.1f);
    }
    __syncthreads();
    const float delta = sh_delta;
    if (delta == 0.0f) return;

    for (int b = tid; b < nb; b += 256) {
        const int32_t pp = kv_desc.lookup_page(slot, b >> 7);
        if (pp >= 0) {
            const int gblk = pp * 128 + (b & 127);
            if (gblk >= 0 && gblk < max_blocks && __ldg(d_blk_to_slot + gblk) >= 0) {
                const float v = __half2float(__ldg(srow + b));
                srow[b] = __float2half_rn(v + delta);
            }
        }
    }
}

static __global__ __launch_bounds__(256, 4)
void fn_batch_qsa_idx_map_to_global_blks_kernel(
    const int32_t*              __restrict__ d_sparse_blocks,
    kb::FlashNextBatchQsaKvDesc              kv_desc,
    const int32_t*              __restrict__ d_row_to_slot,
    const int32_t*              __restrict__ d_row_pos,
    int32_t*                    __restrict__ d_global_blks,
    int32_t*                    __restrict__ d_row_valid_k,
    int n_rows, int sblk_stride, int B_budget, int max_blocks
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t slot = __ldg(d_row_to_slot + r);
    const int pos = (slot >= 0) ? __ldg(d_row_pos + r) : -1;
    const int causal_len = (slot >= 0 && pos >= 0) ? (pos + 1) : 0;
    const int nb_vis = causal_len >> 2;
    const bool use_sparse = (nb_vis > B_budget);
    const int valid_k = (slot < 0 || causal_len <= 0)
        ? 0
        : (use_sparse ? sblk_stride : min((causal_len + 3) >> 2, sblk_stride));
    if (tid == 0 && d_row_valid_k != nullptr) {
        d_row_valid_k[r] = valid_k;
    }

    const int32_t* srow = d_sparse_blocks + static_cast<size_t>(r) * sblk_stride;
    int32_t*       grow = d_global_blks   + static_cast<size_t>(r) * sblk_stride;
    for (int k = tid; k < sblk_stride; k += 256) {
        int32_t gblk = -1;
        if (k < valid_k) {
            const int32_t lb = use_sparse ? __ldg(srow + k) : k;
            if (lb >= 0 && (lb << 2) < causal_len) {
                const int32_t pp = kv_desc.lookup_page(slot, lb >> 7);
                if (pp >= 0) {
                    const int32_t cand = pp * 128 + (lb & 127);
                    if (cand >= 0 && cand < max_blocks) gblk = cand;
                }
            }
        }
        grow[k] = gblk;
    }
}

static __global__ __launch_bounds__(256, 4)
void fn_batch_qsa_idx_score_resident_paged_kernel(
    const int32_t*              __restrict__ Q_i8x4,
    const float*                __restrict__ Q_sc,
    kb::FlashNextBatchQsaKvDesc              kv_desc,
    const int32_t*              __restrict__ d_blk_to_slot,
    int qsa_layer_idx,
    const int32_t*              __restrict__ d_row_to_slot,
    const int32_t*              __restrict__ d_row_pos,
    __half*                     __restrict__ d_scores_fp16,
    int n_rows, int scores_stride, int max_blocks,
    int idx_budget, int H_idx,
    int stride_s, const int32_t* __restrict__ d_step_idx
) {
    if (stride_s > 1 && d_step_idx != nullptr && ((__ldg(d_step_idx) % stride_s) != 0)) return;
    const int r = static_cast<int>(blockIdx.y);
    if (r >= n_rows) return;
    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;

    const int pos = __ldg(d_row_pos + r);
    const int nb  = (pos >= 0) ? ((pos + 1) >> 2) : 0;
    if (nb <= (idx_budget >> 2)) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t q_row = static_cast<size_t>(r) * static_cast<size_t>(H_idx);
    const int32_t q0 = __ldg(Q_i8x4 + (q_row + 0) * 32ULL + lane);
    const int32_t q1 = __ldg(Q_i8x4 + (q_row + 1) * 32ULL + lane);
    const int32_t q2 = __ldg(Q_i8x4 + (q_row + 2) * 32ULL + lane);
    const int32_t q3 = __ldg(Q_i8x4 + (q_row + 3) * 32ULL + lane);
    const float qs0 = __ldg(Q_sc + q_row + 0);
    const float qs1 = __ldg(Q_sc + q_row + 1);
    const float qs2 = __ldg(Q_sc + q_row + 2);
    const float qs3 = __ldg(Q_sc + q_row + 3);

    __half* srow = d_scores_fp16 + static_cast<size_t>(r) * scores_stride;
    const __half neg_inf_h = __float2half_rn(-65504.0f);
    const int self_blk = pos >> 2;
    const int grid_step = static_cast<int>(gridDim.x) * 256;

    for (int j0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 32; j0 < nb; j0 += grid_step) {
        const int j = j0 + lane;
        const bool in_row = (j < nb);
        bool is_res = false;
        int32_t pp_j = -1;
        if (in_row) {
            pp_j = kv_desc.lookup_page(slot, j >> 7);
            if (pp_j >= 0) {
                const int gblk = pp_j * 128 + (j & 127);
                is_res = (j == self_blk) ||
                         (gblk >= 0 && gblk < max_blocks && __ldg(d_blk_to_slot + gblk) >= 0);
            }
        }
        if (in_row && !is_res) {
            srow[j] = neg_inf_h;
        }
        if (!__any_sync(0xffffffffu, is_res)) continue;

        uint32_t res_mask = __ballot_sync(0xffffffffu, is_res);
        while (res_mask != 0u) {
            const int bit = __ffs(static_cast<int>(res_mask)) - 1;
            res_mask &= (res_mask - 1u);
            const int jb = j0 + bit;
            const int32_t pp = __shfl_sync(0xffffffffu, pp_j, bit);
            const int bip = jb & 127;
            const int32_t* ki8 = reinterpret_cast<const int32_t*>(kv_desc.page_sub_ptr(pp, qsa_layer_idx, 2));
            const float*   ksc = reinterpret_cast<const float*>(kv_desc.page_sub_ptr(pp, qsa_layer_idx, 3));
            const int32_t kv = __ldg(ki8 + static_cast<size_t>(bip) * 32ULL + lane);
            int32_t d0 = __dp4a(q0, kv, 0);
            int32_t d1 = __dp4a(q1, kv, 0);
            int32_t d2 = __dp4a(q2, kv, 0);
            int32_t d3 = __dp4a(q3, kv, 0);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, o);
                d1 += __shfl_xor_sync(0xffffffffu, d1, o);
                d2 += __shfl_xor_sync(0xffffffffu, d2, o);
                d3 += __shfl_xor_sync(0xffffffffu, d3, o);
            }
            if (lane == 0) {
                const float ks = __ldg(ksc + bip);
                const float h0 = static_cast<float>(d0 > 0 ? d0 : 0) * qs0;
                const float h1 = static_cast<float>(d1 > 0 ? d1 : 0) * qs1;
                const float h2 = static_cast<float>(d2 > 0 ? d2 : 0) * qs2;
                const float h3 = static_cast<float>(d3 > 0 ? d3 : 0) * qs3;
                srow[jb] = __float2half_rn(((h0 + h1) + (h2 + h3)) * ks);
            }
        }
    }
}

static __global__ __launch_bounds__(384, 2)
void fn_batch_qsa_k4v4_split_cold_kernel(
    const __nv_bfloat16*    __restrict__ Q,
    const __nv_bfloat16*    __restrict__ gate,
    const __half*           __restrict__ qg_raw_interleaved,
    kb::FlashNextBatchQsaKvDesc          kv_desc,
    FlashNextBatchColdKvDesc             cold_desc,
    const int32_t*          __restrict__ d_row_to_slot,
    const int32_t*          __restrict__ d_row_pos,
    const int32_t*          __restrict__ d_sparse_blocks,
    const int32_t*          __restrict__ d_sparse_hot_slots,
    int                                  idx_budget_blocks,
    float*                  __restrict__ part_m,
    float*                  __restrict__ part_l,
    float*                  __restrict__ part_o,
    __nv_bfloat16*          __restrict__ Y,
    int n_rows, int Hq, int Hkv, int S_launch
) {
    constexpr int   D     = kbd::kQsaHeadDim; // 256
    constexpr float scale = 0.0625f;

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa <= 12) ? 1 : ((gqa + 7) >> 3);
    const int lin_x    = static_cast<int>(blockIdx.x);
    const int sp       = (n_hq_grp == 1) ? lin_x : (lin_x / n_hq_grp);
    const int hq_grp   = (n_hq_grp == 1) ? 0     : (lin_x - sp * n_hq_grp);
    const int hkv      = static_cast<int>(blockIdx.y);
    const int r        = static_cast<int>(blockIdx.z);
    if (r >= n_rows || hkv >= Hkv) return;

    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int hq_local = (n_hq_grp == 1) ? warp : (hq_grp * 8 + warp);
    if (hq_local >= gqa) return;
    const int hq = hkv * gqa + hq_local;

    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) {
        if (sp == 0) {
            const size_t y_off = (static_cast<size_t>(r) * Hq + hq) * D + lane * 8;
            *reinterpret_cast<uint4*>(Y + y_off) = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    const int  pos         = __ldg(d_row_pos + r);
    const int  causal_len  = pos + 1;
    const int  nb_vis      = (causal_len > 0) ? (causal_len >> 2) : 0;
    const int  sblk_stride = idx_budget_blocks + 1;
    const bool use_sparse  = (d_sparse_blocks != nullptr) && (idx_budget_blocks > 0) && (nb_vis > idx_budget_blocks);
    const int  total_blks  = (causal_len > 0)
        ? (use_sparse ? sblk_stride : ((causal_len + 3) >> 2))
        : 0;

    const int S_eff = kbd::qsa_compute_s_eff(total_blks, S_launch);
    if (sp >= S_eff) return;

    const int b_chunk = (total_blks + S_eff - 1) / S_eff;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);

    const uint4 qraw = __ldg(reinterpret_cast<const uint4*>(
        Q + (static_cast<size_t>(r) * Hq + hq) * D + lane * 8));
    const auto* qv = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    float qf[8];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(qv[p]);
        qf[p * 2 + 0] = f.x;
        qf[p * 2 + 1] = f.y;
    }
    kbd::wht256_warp_8(qf, lane);

    float qamax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) qamax = fmaxf(qamax, fabsf(qf[i]));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) qamax = fmaxf(qamax, __shfl_xor_sync(0xffffffffu, qamax, o));

    const float q_sc        = fmaxf(qamax * (1.0f / 127.0f), 1e-12f);
    const float q_inv       = 1.0f / q_sc;
    const float q_sc_scaled = q_sc * scale;

    const int i0 = max(-127, min(127, __float2int_rn(qf[0] * q_inv)));
    const int i1 = max(-127, min(127, __float2int_rn(qf[1] * q_inv)));
    const int i2 = max(-127, min(127, __float2int_rn(qf[2] * q_inv)));
    const int i3 = max(-127, min(127, __float2int_rn(qf[3] * q_inv)));
    const int i4 = max(-127, min(127, __float2int_rn(qf[4] * q_inv)));
    const int i5 = max(-127, min(127, __float2int_rn(qf[5] * q_inv)));
    const int i6 = max(-127, min(127, __float2int_rn(qf[6] * q_inv)));
    const int i7 = max(-127, min(127, __float2int_rn(qf[7] * q_inv)));

    const int32_t q8_a = static_cast<int32_t>((i0 & 0xFF) | ((i4 & 0xFF) << 8) | ((i1 & 0xFF) << 16) | ((i5 & 0xFF) << 24));
    const int32_t q8_b = static_cast<int32_t>((i2 & 0xFF) | ((i6 & 0xFF) << 8) | ((i3 & 0xFF) << 16) | ((i7 & 0xFF) << 24));

    int32_t q_sum = (i0 + i1 + i2 + i3) + (i4 + i5 + i6 + i7);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) q_sum += __shfl_xor_sync(0xffffffffu, q_sum, o);
    const int32_t q_bias = q_sum << 3;

    float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_i   = -1e30f;
    float l_i   = 0.0f;
    const int32_t* sblk_row = use_sparse ? (d_sparse_blocks + static_cast<size_t>(r) * sblk_stride) : nullptr;
    const int32_t* hlot_row = (use_sparse && d_sparse_hot_slots != nullptr)
        ? (d_sparse_hot_slots + static_cast<size_t>(r) * sblk_stride) : nullptr;

    for (int bi = blk_beg; bi < blk_end; ++bi) {
        const int blk_id = use_sparse ? __ldg(sblk_row + bi) : bi;
        if (blk_id < 0) continue;
        const int kv_base_pos = blk_id << 2;
        if (kv_base_pos >= causal_len) continue;

        const uint32_t* blk_u32 = nullptr;
        const float*    sc_ptr  = nullptr;

        int32_t hot_slot = -1;
        int32_t global_blk = -1;
        if (hlot_row != nullptr && bi < idx_budget_blocks) {
            hot_slot = __ldg(hlot_row + bi);
        } else {
            const int32_t pp = kv_desc.lookup_page(slot, blk_id >> 7);
            if (pp < 0) continue;
            global_blk = pp * 128 + (blk_id & 127);
            if (cold_desc.d_blk_to_slot != nullptr && global_blk >= 0 && global_blk < cold_desc.max_blocks) {
                hot_slot = __ldg(cold_desc.d_blk_to_slot + global_blk);
            }
        }

        if (hot_slot >= 0 && cold_desc.d_hot_kv != nullptr && cold_desc.d_hot_sc != nullptr) {
            const int hp = hot_slot >> 7;
            const int hb = hot_slot & 127;
            const size_t hot_bidx = (static_cast<size_t>(hp) * Hkv + hkv) * 128ULL + hb;
            blk_u32 = reinterpret_cast<const uint32_t*>(cold_desc.d_hot_kv) + hot_bidx * 256ULL;
            sc_ptr  = cold_desc.d_hot_sc + hot_bidx * 8ULL;
        } else {
            if (global_blk < 0) {
                const int32_t pp = kv_desc.lookup_page(slot, blk_id >> 7);
                if (pp < 0) continue;
                global_blk = pp * 128 + (blk_id & 127);
            }
            if (global_blk < 0 || global_blk >= cold_desc.max_blocks) continue;
            const size_t host_bidx = static_cast<size_t>(global_blk) * Hkv + hkv;
            blk_u32 = reinterpret_cast<const uint32_t*>(cold_desc.d_host_kv_uva) + host_bidx * 256ULL;
            sc_ptr  = cold_desc.d_host_sc_uva + host_bidx * 8ULL;
        }

        const float4 k_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr));
        const float4 v_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));

        const uint32_t v0 = __ldg(blk_u32 + 128 + lane);
        const uint32_t v1 = __ldg(blk_u32 + 160 + lane);
        const uint32_t v2 = __ldg(blk_u32 + 192 + lane);
        const uint32_t v3 = __ldg(blk_u32 + 224 + lane);

        float w0, w1, w2, w3;
        float we0, we1, we2, we3;
        float m_new, exp_old;

        if (kv_base_pos + 3 < causal_len) {
            const uint32_t k0 = __ldg(blk_u32 +  0 + lane);
            const uint32_t k1 = __ldg(blk_u32 + 32 + lane);
            const uint32_t k2 = __ldg(blk_u32 + 64 + lane);
            const uint32_t k3 = __ldg(blk_u32 + 96 + lane);

            int32_t id0 = __dp4a(q8_b, static_cast<int32_t>((k0 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k0 & 0x0F0F0F0Fu), 0));
            int32_t id1 = __dp4a(q8_b, static_cast<int32_t>((k1 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k1 & 0x0F0F0F0Fu), 0));
            int32_t id2 = __dp4a(q8_b, static_cast<int32_t>((k2 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k2 & 0x0F0F0F0Fu), 0));
            int32_t id3 = __dp4a(q8_b, static_cast<int32_t>((k3 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k3 & 0x0F0F0F0Fu), 0));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                id0 += __shfl_xor_sync(0xffffffffu, id0, o);
                id1 += __shfl_xor_sync(0xffffffffu, id1, o);
                id2 += __shfl_xor_sync(0xffffffffu, id2, o);
                id3 += __shfl_xor_sync(0xffffffffu, id3, o);
            }
            const float d0 = static_cast<float>(id0 - q_bias) * (q_sc_scaled * k_sc4.x);
            const float d1 = static_cast<float>(id1 - q_bias) * (q_sc_scaled * k_sc4.y);
            const float d2 = static_cast<float>(id2 - q_bias) * (q_sc_scaled * k_sc4.z);
            const float d3 = static_cast<float>(id3 - q_bias) * (q_sc_scaled * k_sc4.w);

            const float m_blk = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
            m_new   = fmaxf(m_i, m_blk);
            exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
            w0  = __expf(d0 - m_new); w1 = __expf(d1 - m_new);
            w2  = __expf(d2 - m_new); w3 = __expf(d3 - m_new);
            we0 = w0 * v_sc4.x; we1 = w1 * v_sc4.y;
            we2 = w2 * v_sc4.z; we3 = w3 * v_sc4.w;
        } else {
            const float ksc[4] = {k_sc4.x, k_sc4.y, k_sc4.z, k_sc4.w};
            float d4[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (kv_base_pos + j < causal_len) {
                    const uint32_t kj = __ldg(blk_u32 + j * 32 + lane);
                    int32_t idot = __dp4a(q8_b, static_cast<int32_t>((kj >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(kj & 0x0F0F0F0Fu), 0));
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) idot += __shfl_xor_sync(0xffffffffu, idot, o);
                    d4[j] = static_cast<float>(idot - q_bias) * (q_sc_scaled * ksc[j]);
                } else {
                    d4[j] = -1e30f;
                }
            }
            const float m_blk = fmaxf(fmaxf(d4[0], d4[1]), fmaxf(d4[2], d4[3]));
            m_new   = fmaxf(m_i, m_blk);
            exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
            const bool vld0 = (kv_base_pos + 0 < causal_len);
            const bool vld1 = (kv_base_pos + 1 < causal_len);
            const bool vld2 = (kv_base_pos + 2 < causal_len);
            const bool vld3 = (kv_base_pos + 3 < causal_len);
            w0  = vld0 ? __expf(d4[0] - m_new) : 0.0f;
            w1  = vld1 ? __expf(d4[1] - m_new) : 0.0f;
            w2  = vld2 ? __expf(d4[2] - m_new) : 0.0f;
            w3  = vld3 ? __expf(d4[3] - m_new) : 0.0f;
            we0 = vld0 ? (w0 * v_sc4.x) : 0.0f;
            we1 = vld1 ? (w1 * v_sc4.y) : 0.0f;
            we2 = vld2 ? (w2 * v_sc4.z) : 0.0f;
            we3 = vld3 ? (w3 * v_sc4.w) : 0.0f;
        }

        const float bias_blk = -8.0f * ((we0 + we1) + (we2 + we3));
        #pragma unroll
        for (int i = 0; i < 8; ++i) o8[i] = fmaf(o8[i], exp_old, bias_blk);

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int sh = (p & 1) ? (16 + ((p >> 1) << 2)) : ((p >> 1) << 2);
            float acc = fmaf(we0, static_cast<float>((v0 >> sh) & 0xFu), o8[p]);
            acc       = fmaf(we1, static_cast<float>((v1 >> sh) & 0xFu), acc);
            acc       = fmaf(we2, static_cast<float>((v2 >> sh) & 0xFu), acc);
            o8[p]     = fmaf(we3, static_cast<float>((v3 >> sh) & 0xFu), acc);
        }
        l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
        m_i = m_new;
    }

    if (S_eff == 1) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        kbd::qsa_k4v4_epilogue_warp(o8, inv_l, gate, qg_raw_interleaved, Y, r, hq, Hq, lane);
        return;
    }

    const size_t sp_idx = (static_cast<size_t>(r) * Hq + hq) * S_launch + sp;
    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    float* op = part_o + sp_idx * D + lane * 8;
    reinterpret_cast<float4*>(op)[0] = make_float4(o8[0], o8[1], o8[2], o8[3]);
    reinterpret_cast<float4*>(op)[1] = make_float4(o8[4], o8[5], o8[6], o8[7]);
}

static __global__ __launch_bounds__(256)
void fn_batch_stride_patch_tail_blk_kernel(
    kb::FlashNextBatchQsaKvDesc kv_desc,
    const int32_t* __restrict__ d_blk_to_slot,
    const int32_t* __restrict__ d_row_to_slot,
    const int32_t* __restrict__ d_row_pos,
    const int32_t* __restrict__ d_cur_sparse_blks,
    int32_t*       __restrict__ d_prev_sparse_blks,
    int32_t*       __restrict__ d_prev_hot_slots,
    int n_rows, int B_budget, int max_blocks,
    int stride_s, const int32_t* __restrict__ d_step_idx
) {
    const int r   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= n_rows) return;
    const int sblk_stride = B_budget + 1;
    const bool is_odd = (stride_s > 1 && d_step_idx != nullptr && ((__ldg(d_step_idx) % stride_s) != 0));
    if (!is_odd) {
        if (d_cur_sparse_blks != nullptr && d_cur_sparse_blks != d_prev_sparse_blks) {
            const int32_t* src = d_cur_sparse_blks  + static_cast<size_t>(r) * sblk_stride;
            int32_t*       dst = d_prev_sparse_blks + static_cast<size_t>(r) * sblk_stride;
            for (int k = tid; k < sblk_stride; k += 256) dst[k] = __ldg(src + k);
        }
        return;
    }
    if (tid != 0) return;
    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;
    const int pos = __ldg(d_row_pos + r);
    const int causal_len = (pos >= 0) ? (pos + 1) : 0;
    if ((causal_len >> 2) > B_budget) {
        const int cur_blk = pos >> 2;
        const size_t off = static_cast<size_t>(r) * static_cast<size_t>(sblk_stride) + static_cast<size_t>(B_budget);
        d_prev_sparse_blks[off] = cur_blk;
        if (d_prev_hot_slots != nullptr) {
            int32_t hs = -1;
            const int32_t pp = kv_desc.lookup_page(slot, cur_blk >> 7);
            if (pp >= 0 && d_blk_to_slot != nullptr) {
                const int gblk = pp * 128 + (cur_blk & 127);
                if (gblk >= 0 && gblk < max_blocks) hs = __ldg(d_blk_to_slot + gblk);
            }
            d_prev_hot_slots[off] = hs;
        }
    }
}

static __global__ __launch_bounds__(256)
void fn_migrate_solo_qsa_kv_to_paged_cold_kernel(
    const kb::FlashNextSoloQsaLayerSrc* __restrict__ d_solo_layers,
    uint8_t* const*                     __restrict__ d_solo_uva_kv_ptrs,
    float* const*                       __restrict__ d_solo_uva_sc_ptrs,
    uint8_t* const*                     __restrict__ d_batch_uva_kv_ptrs,
    float* const*                       __restrict__ d_batch_uva_sc_ptrs,
    kb::FlashNextBatchQsaKvDesc                      kv_desc,
    kb::FlashNextBatchStateSlabDesc                  slab,
    int32_t slot_id, int32_t committed_pos, int32_t Hkv,
    int32_t idx_head_dim, int32_t idx_raw_ring_mask, int32_t k4v4_tail_pages
) {
    const int qi = static_cast<int>(blockIdx.y);
    if (qi >= kv_desc.num_layers) return;
    const auto src = d_solo_layers[qi];
    const uint8_t* solo_uva_kv  = d_solo_uva_kv_ptrs[qi];
    const float*   solo_uva_sc  = d_solo_uva_sc_ptrs[qi];
    uint8_t*       batch_uva_kv = d_batch_uva_kv_ptrs[qi];
    float*         batch_uva_sc = d_batch_uva_sc_ptrs[qi];

    const int lp   = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_pages = (committed_pos + 511) >> 9;
    if (lp >= num_pages) return;

    const int32_t phys_page = kv_desc.lookup_page(slot_id, lp);
    if (phys_page < 0) return;

    // 1) Check if logical page `lp` is live in solo's rolling FP16 tail
    int tail_slot = -1;
    if (k4v4_tail_pages > 0 && src.k4_tail_pids != nullptr && src.k4_k_tail != nullptr && src.k4_v_tail != nullptr) {
        const int rslot = lp & (k4v4_tail_pages - 1);
        if (__ldg(src.k4_tail_pids + rslot) == lp) tail_slot = rslot;
    }

    const int p_tok_end = min(512, committed_pos - lp * 512);
    if (tail_slot >= 0) {
        // Quantize live FP16 tail page -> batch Host-RAM UVA `[phys_page*128 + blk, Hkv]`
        const int total_pairs = p_tok_end * Hkv;
        for (int idx = warp; idx < total_pairs; idx += 8) {
            const int tok = idx / Hkv;
            const int hkv = idx - tok * Hkv;
            const size_t t_off = (((static_cast<size_t>(tail_slot) * Hkv + hkv) * 512ULL) + tok) * 256ULL + lane * 8;
            const uint4 ku = __ldg(reinterpret_cast<const uint4*>(src.k4_k_tail + t_off));
            const uint4 vu = __ldg(reinterpret_cast<const uint4*>(src.k4_v_tail + t_off));
            const auto* kh2 = reinterpret_cast<const __half2*>(&ku);
            const auto* vh2 = reinterpret_cast<const __half2*>(&vu);
            float kf[8], vf[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 fk = __half22float2(kh2[p]);
                const float2 fv = __half22float2(vh2[p]);
                kf[p * 2] = fk.x; kf[p * 2 + 1] = fk.y;
                vf[p * 2] = fv.x; vf[p * 2 + 1] = fv.y;
            }
            kbd::wht256_warp_8(kf, lane);
            kbd::wht256_warp_8(vf, lane);
            const float ksc = kbd::compute_k4v4_scale_warp_8(kf);
            const float vsc = kbd::compute_k4v4_scale_warp_8(vf);
            const uint32_t k_pk = kbd::pack8_s4_interleaved(kf, 1.0f / ksc);
            const uint32_t v_pk = kbd::pack8_s4_interleaved(vf, 1.0f / vsc);

            const int gblk = phys_page * 128 + (tok >> 2);
            const int tib  = tok & 3;
            const size_t bidx = static_cast<size_t>(gblk) * Hkv + hkv;
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(batch_uva_kv) + bidx * 256ULL;
            dst_u32[tib * 32 + lane]       = k_pk;
            dst_u32[128 + tib * 32 + lane] = v_pk;
            if (lane == 0) {
                batch_uva_sc[bidx * 8 + tib]     = ksc;
                batch_uva_sc[bidx * 8 + 4 + tib] = vsc;
            }
        }
    } else if (solo_uva_kv != nullptr && batch_uva_kv != nullptr) {
        // Copy historical 128 blocks from solo UVA `[lp*128 + b, hkv]` -> batch UVA `[phys_page*128 + b, hkv]`
        const int n_blks = (p_tok_end + 3) >> 2;
        for (int b = 0; b < n_blks; ++b) {
            for (int hkv = 0; hkv < Hkv; ++hkv) {
                const size_t sb = static_cast<size_t>(lp * 128 + b) * Hkv + hkv;
                const size_t db = static_cast<size_t>(phys_page * 128 + b) * Hkv + hkv;
                if (tid < 64) {
                    reinterpret_cast<uint4*>(batch_uva_kv + db * 1024ULL)[tid] =
                        reinterpret_cast<const uint4*>(solo_uva_kv + sb * 1024ULL)[tid];
                }
                if (tid < 8 && solo_uva_sc != nullptr && batch_uva_sc != nullptr) {
                    batch_uva_sc[db * 8 + tid] = solo_uva_sc[sb * 8 + tid];
                }
            }
        }
    }

    // 2) Copy Indexer K blocks (`sub[2]` & `sub[3]`) into paged VRAM pool
    const int nb_page = min(128, max(0, (committed_pos >> 2) - lp * 128));
    int32_t* dst_ki8 = reinterpret_cast<int32_t*>(kv_desc.page_sub_ptr(phys_page, qi, 2));
    float*   dst_ksc = reinterpret_cast<float*>(kv_desc.page_sub_ptr(phys_page, qi, 3));
    for (int i = tid; i < nb_page * 32; i += 256) {
        const int b = i >> 5;
        const int d = i & 31;
        dst_ki8[i] = src.idx_k_i8[static_cast<size_t>(lp * 128 + b) * 32ULL + d];
    }
    for (int b = tid; b < nb_page; b += 256) {
        dst_ksc[b] = src.idx_k_sc[lp * 128 + b];
    }

    // 3) Copy trailing `committed_pos & 3` raw FP32 K rows into `slab.idx_k_raw[slot_id, qi]`
    if (lp == 0 && src.idx_k_raw != nullptr) {
        const int rem = committed_pos & 3;
        const int start_p = committed_pos & ~3;
        float* dst_raw = slab.idx_k_raw_ptr(slot_id, qi);
        for (int i = tid; i < rem * idx_head_dim; i += 256) {
            const int rr = i / idx_head_dim;
            const int d  = i - rr * idx_head_dim;
            const int rslot = (start_p + rr) & idx_raw_ring_mask;
            dst_raw[i] = src.idx_k_raw[static_cast<size_t>(rslot) * idx_head_dim + d];
        }
    }
}

} // anonymous namespace

void launch_fn_batch_qsa_norm_rope_scatter_k4v4_cold(
    const __half*                   qg_raw,
    const __half*                   k_raw,
    const __half*                   v_raw,
    __nv_bfloat16*                  Q_out,
    __nv_bfloat16*                  gate_out,
    const float*                    q_norm_w,
    const float*                    k_norm_w,
    const FlashNextBatchQsaKvDesc&  kv_desc,
    const FlashNextBatchColdKvDesc& cold_desc,
    const int32_t*                  d_row_to_slot,
    const int32_t*                  d_row_pos,
    int n_rows, int Hq, int Hkv,
    float rope_theta, float eps,
    cudaStream_t stream
) {
    if (n_rows <= 0 || Hq <= 0 || Hkv <= 0) return;
    const dim3 grid(static_cast<unsigned>((n_rows + 3) / 4), static_cast<unsigned>(Hq + Hkv));
    fn_batch_qsa_norm_rope_scatter_k4v4_cold_kernel<<<grid, 128, 0, stream>>>(
        qg_raw, k_raw, v_raw, Q_out, gate_out, q_norm_w, k_norm_w,
        to_kb(kv_desc), cold_desc, d_row_to_slot, d_row_pos, n_rows, Hq, Hkv, rope_theta, eps);
}

void launch_fn_batch_qsa_idx_q_norm_rope_lerp(
    const __half*  qk_raw,
    const float*   q_norm_w,
    const int32_t* d_row_to_slot,
    const int32_t* d_row_pos,
    int32_t*       Q_i8x4,
    float*         Q_sc,
    __half*        d_q_prev_slots,
    int32_t*       d_q_prev_valid_slots,
    int n_rows, int H_idx, int D_idx,
    float rope_theta, float eps,
    bool lerp_prev, bool save_prev,
    cudaStream_t stream
) {
    if (n_rows <= 0 || H_idx <= 0) return;
    fn_batch_qsa_idx_q_norm_rope_lerp_kernel<<<dim3(static_cast<unsigned>(n_rows), static_cast<unsigned>(H_idx)), 32, 0, stream>>>(
        qk_raw, q_norm_w, d_row_to_slot, d_row_pos, Q_i8x4, Q_sc,
        d_q_prev_slots, d_q_prev_valid_slots, n_rows, H_idx, D_idx,
        rope_theta, eps, lerp_prev, save_prev);
}

void launch_fn_batch_qsa_idx_add_residency_paged(
    __half*                        d_scores_fp16,
    const FlashNextBatchQsaKvDesc& kv_desc,
    const int32_t*                 d_blk_to_slot,
    const float*                   d_price,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    int n_rows, int scores_stride, int max_blocks,
    int idx_budget, float base_scale,
    cudaStream_t stream
) {
    if (n_rows <= 0 || scores_stride <= 0 || !d_blk_to_slot) return;
    fn_batch_qsa_idx_add_residency_paged_kernel<<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(
        d_scores_fp16, to_kb(kv_desc), d_blk_to_slot, d_price, qsa_layer_idx,
        d_row_to_slot, d_row_pos, n_rows, scores_stride, max_blocks, idx_budget, base_scale);
}

void launch_fn_batch_qsa_idx_map_to_global_blks(
    const int32_t*                 d_sparse_blocks,
    const FlashNextBatchQsaKvDesc& kv_desc,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    int32_t*                       d_global_blks,
    int32_t*                       d_row_valid_k,
    int n_rows, int sblk_stride, int B_budget, int max_blocks,
    cudaStream_t stream
) {
    if (n_rows <= 0 || sblk_stride <= 0) return;
    fn_batch_qsa_idx_map_to_global_blks_kernel<<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(
        d_sparse_blocks, to_kb(kv_desc), d_row_to_slot, d_row_pos,
        d_global_blks, d_row_valid_k, n_rows, sblk_stride, B_budget, max_blocks);
}

void launch_fn_batch_qsa_idx_score_resident_paged(
    const int32_t*                 Q_i8x4,
    const float*                   Q_sc,
    const FlashNextBatchQsaKvDesc& kv_desc,
    const int32_t*                 d_blk_to_slot,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    __half*                        d_scores_fp16,
    int n_rows, int scores_stride, int max_blocks,
    int idx_budget, int H_idx, int D_idx,
    int stride_s, const int32_t* d_step_idx,
    cudaStream_t stream
) {
    (void)D_idx;
    if (n_rows <= 0 || scores_stride <= 0 || !d_blk_to_slot) return;
    const int gx = (scores_stride + 255) / 256;
    const int gx_clamped = (gx < 1024) ? ((gx > 0) ? gx : 1) : 1024;
    fn_batch_qsa_idx_score_resident_paged_kernel<<<dim3(static_cast<unsigned>(gx_clamped), static_cast<unsigned>(n_rows)), 256, 0, stream>>>(
        Q_i8x4, Q_sc, to_kb(kv_desc), d_blk_to_slot, qsa_layer_idx,
        d_row_to_slot, d_row_pos, d_scores_fp16, n_rows, scores_stride, max_blocks,
        idx_budget, H_idx, stride_s, d_step_idx);
}

void launch_fn_batch_qsa_k4v4_decode_cold(
    const __nv_bfloat16*            Q,
    const __nv_bfloat16*            gate,
    const __half*                   qg_raw_interleaved,
    const FlashNextBatchQsaKvDesc&  kv_desc,
    const FlashNextBatchColdKvDesc& cold_desc,
    const int32_t*                  d_row_to_slot,
    const int32_t*                  d_row_pos,
    const int32_t*                  d_sparse_blocks,
    const int32_t*                  d_sparse_hot_slots,
    int                             idx_budget_blocks,
    void*                           split_scratch,
    size_t                          split_scratch_bytes,
    int                             max_splits,
    __nv_bfloat16*                  Y,
    int n_rows, int Hq, int Hkv,
    cudaStream_t stream
) {
    if (n_rows <= 0 || Hq <= 0 || Hkv <= 0) return;
    int S_launch = 1;
    kbd::SplitScratchViews sv{nullptr, nullptr, nullptr};
    if (split_scratch != nullptr && split_scratch_bytes > 0 && max_splits > 1) {
        S_launch = kbd::max_qsa_splits_fitting(n_rows, Hq, split_scratch_bytes, max_splits);
        if (S_launch > 1) {
            sv = kbd::bind_qsa_split_scratch(split_scratch, n_rows, Hq, S_launch);
        }
    }

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa <= 12) ? 1 : ((gqa + 7) >> 3);
    const int threads  = (n_hq_grp == 1) ? (gqa * 32) : 256;
    const dim3 grid_split(
        static_cast<unsigned>(S_launch * n_hq_grp),
        static_cast<unsigned>(Hkv),
        static_cast<unsigned>(n_rows));

    fn_batch_qsa_k4v4_split_cold_kernel<<<grid_split, static_cast<unsigned>(threads), 0, stream>>>(
        Q, gate, qg_raw_interleaved, to_kb(kv_desc), cold_desc,
        d_row_to_slot, d_row_pos, d_sparse_blocks, d_sparse_hot_slots, idx_budget_blocks,
        sv.part_m, sv.part_l, sv.part_o, Y, n_rows, Hq, Hkv, S_launch);

    if (S_launch > 1) {
        const dim3 grid_red(static_cast<unsigned>((Hq + 3) / 4), static_cast<unsigned>(n_rows));
        kb::fn_batch_qsa_k4v4_reduce_gate_kernel<<<grid_red, 128, 0, stream>>>(
            sv.part_m, sv.part_l, sv.part_o, gate, qg_raw_interleaved, Y,
            d_row_to_slot, d_row_pos, d_sparse_blocks, idx_budget_blocks,
            n_rows, Hq, S_launch);
    }
}

void launch_fn_batch_stride_patch_tail_blk(
    const FlashNextBatchQsaKvDesc& kv_desc,
    const int32_t*                 d_blk_to_slot,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    const int32_t*                 d_cur_sparse_blks,
    int32_t*                       d_prev_sparse_blks,
    int32_t*                       d_prev_hot_slots,
    int n_rows, int B_budget, int max_blocks,
    int stride_s, const int32_t* d_step_idx,
    cudaStream_t stream
) {
    if (n_rows <= 0 || !d_prev_sparse_blks) return;
    fn_batch_stride_patch_tail_blk_kernel<<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(
        to_kb(kv_desc), d_blk_to_slot, d_row_to_slot, d_row_pos,
        d_cur_sparse_blks, d_prev_sparse_blks, d_prev_hot_slots,
        n_rows, B_budget, max_blocks, stride_s, d_step_idx);
}

void launch_fn_migrate_solo_qsa_kv_to_paged_cold(
    const FlashNextSoloQsaLayerSrc*    d_solo_layers,
    uint8_t* const*                    d_solo_uva_kv_ptrs,
    float* const*                      d_solo_uva_sc_ptrs,
    uint8_t* const*                    d_batch_uva_kv_ptrs,
    float* const*                      d_batch_uva_sc_ptrs,
    const FlashNextBatchQsaKvDesc&     kv_desc,
    const FlashNextBatchStateSlabDesc& slab,
    int32_t                            slot_id,
    int32_t                            committed_pos,
    int32_t                            Hkv,
    int32_t                            idx_head_dim,
    int32_t                            idx_raw_ring_mask,
    int32_t                            k4v4_tail_pages,
    cudaStream_t                       stream
) {
    if (committed_pos <= 0 || kv_desc.num_layers <= 0) return;
    const int num_pages = (committed_pos + 511) >> 9;
    fn_migrate_solo_qsa_kv_to_paged_cold_kernel<<<dim3(static_cast<unsigned>(num_pages), static_cast<unsigned>(kv_desc.num_layers)), 256, 0, stream>>>(
        reinterpret_cast<const kb::FlashNextSoloQsaLayerSrc*>(d_solo_layers),
        d_solo_uva_kv_ptrs, d_solo_uva_sc_ptrs, d_batch_uva_kv_ptrs, d_batch_uva_sc_ptrs,
        to_kb(kv_desc), to_kb(slab), slot_id, committed_pos, Hkv,
        idx_head_dim, idx_raw_ring_mask, k4v4_tail_pages);
}

cudaError_t set_yarn_rope_params(float rope_theta, float factor, int orig_max_pos) {
    return optc::kernels::yarn_rope::upload_yarn_rope_params_this_tu(rope_theta, factor, orig_max_pos);
}

} // namespace optc::fn_batch
