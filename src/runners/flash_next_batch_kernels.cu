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

} // namespace optc::fn_batch
