// NemoChonk-Nano-95B-A7B Continuous Batching (`c=2..64`) Kernel TU
// (`src/runners/nemochonk_batch_kernels.cu`, sm_120a, `-rdc=false`)
//
// Isolated CUDA TU: includes ONLY `nemochonk_batch_launchers.hpp`, `optc/paged_kv_pool.hpp`,
// and `kernels/nemochonk_batch_kernels.cuh` (ZERO `nemochonk_ops.cuh`, ZERO `exl3_mul1_gemm.cuh`
// -> fast compile, zero LNK2005, <= 48 KiB static SMEM, 0 B spills/stack/lmem, 0 `[R+UR]` SASS).

#if defined(_MSC_VER) && !defined(CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#endif

#include "nemochonk_batch_launchers.hpp"
#include "optc/paged_kv_pool.hpp"
#include "nemochonk_batch_kernels.cuh"
#include "dflash2_batch_drafter.cuh"

#include <cstddef>
#include <type_traits>

namespace optc::nemo_batch {

namespace kb = ::optc::kernels::nemo_batch;

// ============================================================================
// Compile-Time ABI & Layout Parity Checks
// ============================================================================
static_assert(kNemoBatchMaxSlots                 == kb::kNemoBatchMaxSlots);
static_assert(kNemoBatchSpecMaxSlots             == kb::kNemoBatchSpecMaxSlots);
static_assert(kNemoBatchSpecMaxTokens            == kb::kNemoBatchSpecMaxTokens);
static_assert(kNemoBatchSpecMaxSlots             == ::optc::kernels::kDFlash2BatchMaxSlots);
static_assert(kNemoBatchSpecMaxTokens            == ::optc::kernels::kDFlash2BatchMaxTokens);
static_assert(kNemoBatchDFlash2MaxLayers         == ::optc::kernels::kDFlash2BatchMaxLayers);
static_assert(kNemoBatchDFlash2SwaSplits         == ::optc::kernels::kDFlash2BatchSwaSplits);
static_assert(kNemoBatchDFlash2TopKBlocks        == ::optc::kernels::kDFlash2BatchTopKBlocks);
static_assert(kNemoBatchMaxSubTensors            == kb::kNemoBatchMaxSubTensors);
static_assert(kNemoBatchMaxTokBudget             == kb::kNemoBatchMaxTokBudget);
static_assert(kNemoBatchKvPageTokens             == kb::kNemoBatchKvPageTokens);
static_assert(kNemoBatchGdpDk                    == kb::kNemoBatchGdpDk);
static_assert(kNemoBatchGdpDv                    == kb::kNemoBatchGdpDv);
static_assert(kNemoBatchGdpP                     == kb::kNemoBatchGdpP);
static_assert(kNemoBatchGdpConvK                 == kb::kNemoBatchGdpConvK);
static_assert(kNemoBatchQsaD                     == kb::kNemoBatchQsaD);
static_assert(kNemoBatchQsaHqMax                 == kb::kNemoBatchQsaHqMax);
static_assert(kNemoBatchIdxH                     == kb::kNemoBatchIdxH);
static_assert(kNemoBatchIdxD                     == kb::kNemoBatchIdxD);
static_assert(kNemoBatchSamplerStage1Blks        == kb::kNemoBatchSamplerStage1Blks);
static_assert(kNemoBatchSamplerMaxTopK           == kb::kNemoBatchSamplerMaxTopK);
static_assert(kNemoBatchMaxPenaltyEntriesPerSlot == kb::kNemoBatchMaxPenaltyEntriesPerSlot);
static_assert(kNemoBatchGraphPenEntriesCap       == kb::kNemoBatchGraphPenEntriesCap);
static_assert(kNemoBatchNumBuckets               == kb::kNemoBatchNumBuckets);
static_assert(kNemoBatchPhiloxSalt               == kb::kNemoBatchPhiloxSalt);
static_assert(kNemoBatchDefaultSeed              == kb::kNemoBatchDefaultSeed);

static_assert(kNemoBatchMaxSlots      == ::optc::kPagedKvMaxSlots);
static_assert(kNemoBatchMaxSubTensors == ::optc::kPagedKvMaxSubTensors);
static_assert(kNemoBatchKvPageTokens  == ::optc::kPagedKvPageTokens);

static_assert(static_cast<int>(NEMO_KV_FP16) == static_cast<int>(kb::NEMO_KV_FP16));
static_assert(static_cast<int>(NEMO_KV_K8V8) == static_cast<int>(kb::NEMO_KV_K8V8));
static_assert(static_cast<int>(NEMO_KV_K4V4) == static_cast<int>(kb::NEMO_KV_K4V4));

// Exact ABI parity: `NemoBatchKvPoolDesc` <-> `optc::PagedKvDeviceView`
static_assert(std::is_standard_layout_v<NemoBatchKvPoolDesc>);
static_assert(std::is_standard_layout_v<::optc::PagedKvDeviceView>);
static_assert(sizeof(NemoBatchKvPoolDesc)  == sizeof(::optc::PagedKvDeviceView));
static_assert(alignof(NemoBatchKvPoolDesc) == alignof(::optc::PagedKvDeviceView));
static_assert(offsetof(NemoBatchKvPoolDesc, pool_base)          == offsetof(::optc::PagedKvDeviceView, pool_base));
static_assert(offsetof(NemoBatchKvPoolDesc, d_block_tables)     == offsetof(::optc::PagedKvDeviceView, d_block_tables));
static_assert(offsetof(NemoBatchKvPoolDesc, bt_stride)          == offsetof(::optc::PagedKvDeviceView, bt_stride));
static_assert(offsetof(NemoBatchKvPoolDesc, max_slots)          == offsetof(::optc::PagedKvDeviceView, max_slots));
static_assert(offsetof(NemoBatchKvPoolDesc, num_layers)         == offsetof(::optc::PagedKvDeviceView, num_layers));
static_assert(offsetof(NemoBatchKvPoolDesc, page_tokens)        == offsetof(::optc::PagedKvDeviceView, page_tokens));
static_assert(offsetof(NemoBatchKvPoolDesc, num_sub_tensors)    == offsetof(::optc::PagedKvDeviceView, num_sub_tensors));
static_assert(offsetof(NemoBatchKvPoolDesc, page_stride_bytes)  == offsetof(::optc::PagedKvDeviceView, page_stride_bytes));
static_assert(offsetof(NemoBatchKvPoolDesc, layer_stride_bytes) == offsetof(::optc::PagedKvDeviceView, layer_stride_bytes));
static_assert(offsetof(NemoBatchKvPoolDesc, sub_offsets)        == offsetof(::optc::PagedKvDeviceView, sub_offsets));
static_assert(offsetof(NemoBatchKvPoolDesc, sub_bytes)          == offsetof(::optc::PagedKvDeviceView, sub_bytes));

// Exact ABI parity: `optc::nemo_batch::*` <-> `optc::kernels::nemo_batch::*`
static_assert(std::is_standard_layout_v<kb::NemoBatchKvPoolDesc>);
static_assert(sizeof(NemoBatchKvPoolDesc)  == sizeof(kb::NemoBatchKvPoolDesc));
static_assert(alignof(NemoBatchKvPoolDesc) == alignof(kb::NemoBatchKvPoolDesc));
static_assert(offsetof(NemoBatchKvPoolDesc, pool_base)          == offsetof(kb::NemoBatchKvPoolDesc, pool_base));
static_assert(offsetof(NemoBatchKvPoolDesc, d_block_tables)     == offsetof(kb::NemoBatchKvPoolDesc, d_block_tables));
static_assert(offsetof(NemoBatchKvPoolDesc, bt_stride)          == offsetof(kb::NemoBatchKvPoolDesc, bt_stride));
static_assert(offsetof(NemoBatchKvPoolDesc, max_slots)          == offsetof(kb::NemoBatchKvPoolDesc, max_slots));
static_assert(offsetof(NemoBatchKvPoolDesc, num_layers)         == offsetof(kb::NemoBatchKvPoolDesc, num_layers));
static_assert(offsetof(NemoBatchKvPoolDesc, page_tokens)        == offsetof(kb::NemoBatchKvPoolDesc, page_tokens));
static_assert(offsetof(NemoBatchKvPoolDesc, num_sub_tensors)    == offsetof(kb::NemoBatchKvPoolDesc, num_sub_tensors));
static_assert(offsetof(NemoBatchKvPoolDesc, page_stride_bytes)  == offsetof(kb::NemoBatchKvPoolDesc, page_stride_bytes));
static_assert(offsetof(NemoBatchKvPoolDesc, layer_stride_bytes) == offsetof(kb::NemoBatchKvPoolDesc, layer_stride_bytes));
static_assert(offsetof(NemoBatchKvPoolDesc, sub_offsets)        == offsetof(kb::NemoBatchKvPoolDesc, sub_offsets));
static_assert(offsetof(NemoBatchKvPoolDesc, sub_bytes)          == offsetof(kb::NemoBatchKvPoolDesc, sub_bytes));

static_assert(std::is_standard_layout_v<NemoBatchStateSlabDesc>);
static_assert(std::is_standard_layout_v<kb::NemoBatchStateSlabDesc>);
static_assert(sizeof(NemoBatchStateSlabDesc)  == sizeof(kb::NemoBatchStateSlabDesc));
static_assert(alignof(NemoBatchStateSlabDesc) == alignof(kb::NemoBatchStateSlabDesc));
static_assert(offsetof(NemoBatchStateSlabDesc, d_slot_ptrs)    == offsetof(kb::NemoBatchStateSlabDesc, d_slot_ptrs));
static_assert(offsetof(NemoBatchStateSlabDesc, off_gdp_S)      == offsetof(kb::NemoBatchStateSlabDesc, off_gdp_S));
static_assert(offsetof(NemoBatchStateSlabDesc, gdp_s_bytes)    == offsetof(kb::NemoBatchStateSlabDesc, gdp_s_bytes));
static_assert(offsetof(NemoBatchStateSlabDesc, off_gdp_conv)   == offsetof(kb::NemoBatchStateSlabDesc, off_gdp_conv));
static_assert(offsetof(NemoBatchStateSlabDesc, gdp_conv_bytes) == offsetof(kb::NemoBatchStateSlabDesc, gdp_conv_bytes));
static_assert(offsetof(NemoBatchStateSlabDesc, n_gdp_layers)   == offsetof(kb::NemoBatchStateSlabDesc, n_gdp_layers));
static_assert(offsetof(NemoBatchStateSlabDesc, max_slots)      == offsetof(kb::NemoBatchStateSlabDesc, max_slots));
static_assert(offsetof(NemoBatchStateSlabDesc, s_fp16)         == offsetof(kb::NemoBatchStateSlabDesc, s_fp16));

static_assert(std::is_standard_layout_v<NemoBatchSampleParamsDevice>);
static_assert(std::is_standard_layout_v<kb::NemoBatchSampleParamsDevice>);
static_assert(sizeof(NemoBatchSampleParamsDevice)  == sizeof(kb::NemoBatchSampleParamsDevice));
static_assert(alignof(NemoBatchSampleParamsDevice) == alignof(kb::NemoBatchSampleParamsDevice));
static_assert(offsetof(NemoBatchSampleParamsDevice, temperature)        == offsetof(kb::NemoBatchSampleParamsDevice, temperature));
static_assert(offsetof(NemoBatchSampleParamsDevice, top_p)              == offsetof(kb::NemoBatchSampleParamsDevice, top_p));
static_assert(offsetof(NemoBatchSampleParamsDevice, min_p)              == offsetof(kb::NemoBatchSampleParamsDevice, min_p));
static_assert(offsetof(NemoBatchSampleParamsDevice, presence_penalty)   == offsetof(kb::NemoBatchSampleParamsDevice, presence_penalty));
static_assert(offsetof(NemoBatchSampleParamsDevice, frequency_penalty)  == offsetof(kb::NemoBatchSampleParamsDevice, frequency_penalty));
static_assert(offsetof(NemoBatchSampleParamsDevice, repetition_penalty) == offsetof(kb::NemoBatchSampleParamsDevice, repetition_penalty));
static_assert(offsetof(NemoBatchSampleParamsDevice, top_k)              == offsetof(kb::NemoBatchSampleParamsDevice, top_k));
static_assert(offsetof(NemoBatchSampleParamsDevice, pos)                == offsetof(kb::NemoBatchSampleParamsDevice, pos));
static_assert(offsetof(NemoBatchSampleParamsDevice, seed)               == offsetof(kb::NemoBatchSampleParamsDevice, seed));

static_assert(std::is_standard_layout_v<NemoBatchPenaltyEntry>);
static_assert(std::is_standard_layout_v<kb::NemoBatchPenaltyEntry>);
static_assert(sizeof(NemoBatchPenaltyEntry)  == sizeof(kb::NemoBatchPenaltyEntry));
static_assert(alignof(NemoBatchPenaltyEntry) == alignof(kb::NemoBatchPenaltyEntry));
static_assert(offsetof(NemoBatchPenaltyEntry, token_id) == offsetof(kb::NemoBatchPenaltyEntry, token_id));
static_assert(offsetof(NemoBatchPenaltyEntry, count)    == offsetof(kb::NemoBatchPenaltyEntry, count));

static_assert(std::is_standard_layout_v<NemoBatchPenaltyCsrDesc>);
static_assert(std::is_standard_layout_v<kb::NemoBatchPenaltyCsrDesc>);
static_assert(sizeof(NemoBatchPenaltyCsrDesc)  == sizeof(kb::NemoBatchPenaltyCsrDesc));
static_assert(alignof(NemoBatchPenaltyCsrDesc) == alignof(kb::NemoBatchPenaltyCsrDesc));
static_assert(offsetof(NemoBatchPenaltyCsrDesc, entries)     == offsetof(kb::NemoBatchPenaltyCsrDesc, entries));
static_assert(offsetof(NemoBatchPenaltyCsrDesc, row_offsets) == offsetof(kb::NemoBatchPenaltyCsrDesc, row_offsets));
static_assert(offsetof(NemoBatchPenaltyCsrDesc, use_pen)     == offsetof(kb::NemoBatchPenaltyCsrDesc, use_pen));
static_assert(offsetof(NemoBatchPenaltyCsrDesc, overflow)    == offsetof(kb::NemoBatchPenaltyCsrDesc, overflow));

static_assert(std::is_standard_layout_v<NemoSoloQsaLayerSrc>);
static_assert(std::is_standard_layout_v<kb::NemoSoloQsaLayerSrc>);
static_assert(sizeof(NemoSoloQsaLayerSrc)  == sizeof(kb::NemoSoloQsaLayerSrc));
static_assert(alignof(NemoSoloQsaLayerSrc) == alignof(kb::NemoSoloQsaLayerSrc));
static_assert(offsetof(NemoSoloQsaLayerSrc, k_pages)            == offsetof(kb::NemoSoloQsaLayerSrc, k_pages));
static_assert(offsetof(NemoSoloQsaLayerSrc, v_pages)            == offsetof(kb::NemoSoloQsaLayerSrc, v_pages));
static_assert(offsetof(NemoSoloQsaLayerSrc, k_scales)           == offsetof(kb::NemoSoloQsaLayerSrc, k_scales));
static_assert(offsetof(NemoSoloQsaLayerSrc, v_scales)           == offsetof(kb::NemoSoloQsaLayerSrc, v_scales));
static_assert(offsetof(NemoSoloQsaLayerSrc, k_idx_pages)        == offsetof(kb::NemoSoloQsaLayerSrc, k_idx_pages));
static_assert(offsetof(NemoSoloQsaLayerSrc, k_idx_scales_ue8m0) == offsetof(kb::NemoSoloQsaLayerSrc, k_idx_scales_ue8m0));

static_assert(std::is_standard_layout_v<NemoBatchGdpCommitCacheDesc>);
static_assert(std::is_standard_layout_v<kb::NemoBatchGdpCommitCacheDesc>);
static_assert(sizeof(NemoBatchGdpCommitCacheDesc)  == sizeof(kb::NemoBatchGdpCommitCacheDesc));
static_assert(alignof(NemoBatchGdpCommitCacheDesc) == alignof(kb::NemoBatchGdpCommitCacheDesc));
static_assert(offsetof(NemoBatchGdpCommitCacheDesc, k_norm)           == offsetof(kb::NemoBatchGdpCommitCacheDesc, k_norm));
static_assert(offsetof(NemoBatchGdpCommitCacheDesc, v_tilde)          == offsetof(kb::NemoBatchGdpCommitCacheDesc, v_tilde));
static_assert(offsetof(NemoBatchGdpCommitCacheDesc, beta_decay)       == offsetof(kb::NemoBatchGdpCommitCacheDesc, beta_decay));
static_assert(offsetof(NemoBatchGdpCommitCacheDesc, conv_in)          == offsetof(kb::NemoBatchGdpCommitCacheDesc, conv_in));
static_assert(offsetof(NemoBatchGdpCommitCacheDesc, k_layer_elems)    == offsetof(kb::NemoBatchGdpCommitCacheDesc, k_layer_elems));
static_assert(offsetof(NemoBatchGdpCommitCacheDesc, v_layer_elems)    == offsetof(kb::NemoBatchGdpCommitCacheDesc, v_layer_elems));
static_assert(offsetof(NemoBatchGdpCommitCacheDesc, bd_layer_elems)   == offsetof(kb::NemoBatchGdpCommitCacheDesc, bd_layer_elems));
static_assert(offsetof(NemoBatchGdpCommitCacheDesc, conv_layer_elems) == offsetof(kb::NemoBatchGdpCommitCacheDesc, conv_layer_elems));
static_assert(offsetof(NemoBatchGdpCommitCacheDesc, n_layers)         == offsetof(kb::NemoBatchGdpCommitCacheDesc, n_layers));
static_assert(offsetof(NemoBatchGdpCommitCacheDesc, T_cap)            == offsetof(kb::NemoBatchGdpCommitCacheDesc, T_cap));
static_assert(offsetof(NemoBatchGdpCommitCacheDesc, H)                == offsetof(kb::NemoBatchGdpCommitCacheDesc, H));
static_assert(offsetof(NemoBatchGdpCommitCacheDesc, d_tot)            == offsetof(kb::NemoBatchGdpCommitCacheDesc, d_tot));

static_assert(std::is_standard_layout_v<NemoBatchDFlash2IngestDesc>);
static_assert(std::is_standard_layout_v<::optc::kernels::DFlash2BatchIngestDesc>);
static_assert(sizeof(NemoBatchDFlash2IngestDesc)  == sizeof(::optc::kernels::DFlash2BatchIngestDesc));
static_assert(alignof(NemoBatchDFlash2IngestDesc) == alignof(::optc::kernels::DFlash2BatchIngestDesc));
static_assert(offsetof(NemoBatchDFlash2IngestDesc, n_layers)         == offsetof(::optc::kernels::DFlash2BatchIngestDesc, n_layers));
static_assert(offsetof(NemoBatchDFlash2IngestDesc, Hkv)              == offsetof(::optc::kernels::DFlash2BatchIngestDesc, Hkv));
static_assert(offsetof(NemoBatchDFlash2IngestDesc, uniform_ring_cap) == offsetof(::optc::kernels::DFlash2BatchIngestDesc, uniform_ring_cap));
static_assert(offsetof(NemoBatchDFlash2IngestDesc, rope_theta)       == offsetof(::optc::kernels::DFlash2BatchIngestDesc, rope_theta));
static_assert(offsetof(NemoBatchDFlash2IngestDesc, eps)              == offsetof(::optc::kernels::DFlash2BatchIngestDesc, eps));
static_assert(offsetof(NemoBatchDFlash2IngestDesc, k_norm_w)         == offsetof(::optc::kernels::DFlash2BatchIngestDesc, k_norm_w));
static_assert(offsetof(NemoBatchDFlash2IngestDesc, ring_caps)        == offsetof(::optc::kernels::DFlash2BatchIngestDesc, ring_caps));
static_assert(offsetof(NemoBatchDFlash2IngestDesc, apply_rope)       == offsetof(::optc::kernels::DFlash2BatchIngestDesc, apply_rope));

namespace {

inline kb::NemoBatchKvPoolDesc to_kb(const NemoBatchKvPoolDesc& d) noexcept {
    kb::NemoBatchKvPoolDesc out{};
    out.pool_base          = d.pool_base;
    out.d_block_tables     = d.d_block_tables;
    out.bt_stride          = d.bt_stride;
    out.max_slots          = d.max_slots;
    out.num_layers         = d.num_layers;
    out.page_tokens        = d.page_tokens;
    out.num_sub_tensors    = d.num_sub_tensors;
    out.page_stride_bytes  = d.page_stride_bytes;
    out.layer_stride_bytes = d.layer_stride_bytes;
    for (int i = 0; i < kNemoBatchMaxSubTensors; ++i) {
        out.sub_offsets[i] = d.sub_offsets[i];
        out.sub_bytes[i]   = d.sub_bytes[i];
    }
    return out;
}

inline kb::NemoBatchStateSlabDesc to_kb(const NemoBatchStateSlabDesc& s) noexcept {
    kb::NemoBatchStateSlabDesc out{};
    out.d_slot_ptrs    = s.d_slot_ptrs;
    out.off_gdp_S      = s.off_gdp_S;
    out.gdp_s_bytes    = s.gdp_s_bytes;
    out.off_gdp_conv   = s.off_gdp_conv;
    out.gdp_conv_bytes = s.gdp_conv_bytes;
    out.n_gdp_layers   = s.n_gdp_layers;
    out.max_slots      = s.max_slots;
    out.s_fp16         = s.s_fp16;
    return out;
}

inline kb::NemoBatchPenaltyCsrDesc to_kb(const NemoBatchPenaltyCsrDesc& c) noexcept {
    kb::NemoBatchPenaltyCsrDesc out{};
    out.entries     = reinterpret_cast<const kb::NemoBatchPenaltyEntry*>(c.entries);
    out.row_offsets = c.row_offsets;
    out.use_pen     = c.use_pen;
    out.overflow    = c.overflow;
    return out;
}

inline kb::NemoBatchGdpCommitCacheDesc to_kb(const NemoBatchGdpCommitCacheDesc& c) noexcept {
    kb::NemoBatchGdpCommitCacheDesc out{};
    out.k_norm           = c.k_norm;
    out.v_tilde          = c.v_tilde;
    out.beta_decay       = c.beta_decay;
    out.conv_in          = c.conv_in;
    out.k_layer_elems    = c.k_layer_elems;
    out.v_layer_elems    = c.v_layer_elems;
    out.bd_layer_elems   = c.bd_layer_elems;
    out.conv_layer_elems = c.conv_layer_elems;
    out.n_layers         = c.n_layers;
    out.T_cap            = c.T_cap;
    out.H                = c.H;
    out.d_tot            = c.d_tot;
    return out;
}

inline ::optc::kernels::DFlash2BatchIngestDesc to_df2(const NemoBatchDFlash2IngestDesc& d) noexcept {
    ::optc::kernels::DFlash2BatchIngestDesc out{};
    out.n_layers         = d.n_layers;
    out.Hkv              = d.Hkv;
    out.uniform_ring_cap = d.uniform_ring_cap;
    out.rope_theta       = d.rope_theta;
    out.eps              = d.eps;
    for (int i = 0; i < kNemoBatchDFlash2MaxLayers; ++i) {
        out.k_norm_w[i]   = d.k_norm_w[i];
        out.ring_caps[i]  = d.ring_caps[i];
        out.apply_rope[i] = d.apply_rope[i];
    }
    return out;
}

inline size_t align256_local(size_t n) noexcept {
    return (n + 255ULL) & ~size_t(255);
}

} // namespace

// ============================================================================
// Group A — Batched GDP Conv1d+SiLU & P=3 Householder Recurrence (Kernels 1..4)
// ============================================================================

void launch_nemo_batch_gdp_conv1d_silu_decode(
    const __half*                 q_raw,
    const __half*                 k_raw,
    const __half*                 v_raw,
    const __nv_bfloat16*          conv_w,
    const float*                  conv_bias,
    const NemoBatchStateSlabDesc& slab,
    int                           gdp_layer_idx,
    const int32_t*                d_row_slot_ids,
    float*                        q_out,
    float*                        k_out,
    float*                        v_out,
    int B, int d_q, int d_k, int d_v,
    cudaStream_t stream
) {
    const int d_tot = d_q + d_k + d_v;
    if (B <= 0 || d_tot <= 0) return;
    dim3 grid((d_tot + 127) / 128, B);
    kb::nemo_batch_gdp_conv1d_silu_decode_kernel<<<grid, 128, 0, stream>>>(
        q_raw, k_raw, v_raw, conv_w, conv_bias, to_kb(slab), gdp_layer_idx,
        d_row_slot_ids, q_out, k_out, v_out, B, d_q, d_k, d_v);
}

void launch_nemo_batch_gdp_conv1d_silu_varlen(
    const __half*                 q_raw,
    const __half*                 k_raw,
    const __half*                 v_raw,
    const __nv_bfloat16*          conv_w,
    const float*                  conv_bias,
    const NemoBatchStateSlabDesc& slab,
    int                           gdp_layer_idx,
    const int32_t*                d_seq_slot_ids,
    const int32_t*                d_seq_row_offsets,
    const int32_t*                d_seq_row_lens,
    float*                        q_out,
    float*                        k_out,
    float*                        v_out,
    int n_seqs, int d_q, int d_k, int d_v,
    cudaStream_t stream,
    bool spec_read_only,
    __nv_bfloat16* conv_in_cache
) {
    const int d_tot = d_q + d_k + d_v;
    if (n_seqs <= 0 || d_tot <= 0) return;
    dim3 grid((d_tot + 127) / 128, n_seqs);
    kb::nemo_batch_gdp_conv1d_silu_varlen_kernel<<<grid, 128, 0, stream>>>(
        q_raw, k_raw, v_raw, conv_w, conv_bias, to_kb(slab), gdp_layer_idx,
        d_seq_slot_ids, d_seq_row_offsets, d_seq_row_lens,
        q_out, k_out, v_out, n_seqs, d_q, d_k, d_v,
        spec_read_only ? 1 : 0, conv_in_cache);
}

void launch_nemo_batch_gdp_decode_fused(
    const float*                  q_tilde,
    const float*                  k_tilde,
    const float*                  v_tilde,
    const __half*                 z_gate,
    const __half*                 b_raw,
    const __half*                 a_raw,
    const float*                  A_log,
    const float*                  dt_bias,
    const float*                  o_norm_w,
    const NemoBatchStateSlabDesc& slab,
    int                           gdp_layer_idx,
    const int32_t*                d_row_slot_ids,
    __half*                       out,
    int B, int H,
    float rms_norm_eps,
    bool  has_decay_lower_bound,
    float decay_lower_bound,
    cudaStream_t stream
) {
    if (B <= 0 || H <= 0) return;
    dim3 grid(H, B);
    if (slab.s_fp16 != 0) {
        kb::nemo_batch_gdp_decode_fused_kernel<true><<<grid, 256, 0, stream>>>(
            q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
            A_log, dt_bias, o_norm_w, to_kb(slab), gdp_layer_idx,
            d_row_slot_ids, out, B, H, rms_norm_eps,
            has_decay_lower_bound, decay_lower_bound);
    } else {
        kb::nemo_batch_gdp_decode_fused_kernel<false><<<grid, 256, 0, stream>>>(
            q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
            A_log, dt_bias, o_norm_w, to_kb(slab), gdp_layer_idx,
            d_row_slot_ids, out, B, H, rms_norm_eps,
            has_decay_lower_bound, decay_lower_bound);
    }
}

void launch_nemo_batch_gdp_varlen(
    const float*                  q_tilde,
    const float*                  k_tilde,
    const float*                  v_tilde,
    const __half*                 z_gate,
    const __half*                 b_raw,
    const __half*                 a_raw,
    const float*                  A_log,
    const float*                  dt_bias,
    const float*                  o_norm_w,
    const NemoBatchStateSlabDesc& slab,
    int                           gdp_layer_idx,
    const int32_t*                d_seq_slot_ids,
    const int32_t*                d_seq_row_offsets,
    const int32_t*                d_seq_row_lens,
    __half*                       out,
    int n_seqs, int H,
    float rms_norm_eps,
    bool  has_decay_lower_bound,
    float decay_lower_bound,
    cudaStream_t stream,
    bool  spec_read_only,
    float* k_norm_cache,
    float* v_tilde_cache,
    float* beta_decay_cache
) {
    if (n_seqs <= 0 || H <= 0) return;
    dim3 grid(H, n_seqs);
    if (slab.s_fp16 != 0) {
        kb::nemo_batch_gdp_varlen_kernel<true><<<grid, 256, 0, stream>>>(
            q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
            A_log, dt_bias, o_norm_w, to_kb(slab), gdp_layer_idx,
            d_seq_slot_ids, d_seq_row_offsets, d_seq_row_lens,
            out, n_seqs, H, rms_norm_eps,
            has_decay_lower_bound, decay_lower_bound,
            spec_read_only ? 1 : 0, k_norm_cache, v_tilde_cache, beta_decay_cache);
    } else {
        kb::nemo_batch_gdp_varlen_kernel<false><<<grid, 256, 0, stream>>>(
            q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
            A_log, dt_bias, o_norm_w, to_kb(slab), gdp_layer_idx,
            d_seq_slot_ids, d_seq_row_offsets, d_seq_row_lens,
            out, n_seqs, H, rms_norm_eps,
            has_decay_lower_bound, decay_lower_bound,
            spec_read_only ? 1 : 0, k_norm_cache, v_tilde_cache, beta_decay_cache);
    }
}

// ============================================================================
// Group B — Batched DSA Indexer K Scatter & QSA Paged KV Scatter (Kernels 5..7)
// ============================================================================

void launch_nemo_batch_dsa_k_ln_quant_scatter_fp8(
    const __half*              k_raw,
    const float*               weight,
    const float*               bias,
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_slot_ids,
    const int32_t*             d_row_pos_ids,
    int R_total,
    float eps,
    cudaStream_t stream
) {
    if (R_total <= 0) return;
    kb::nemo_batch_dsa_k_ln_quant_scatter_fp8_kernel<<<(R_total + 3) / 4, 128, 0, stream>>>(
        k_raw, weight, bias, to_kb(kv_desc), qsa_layer_idx,
        d_row_slot_ids, d_row_pos_ids, R_total, eps);
}

void launch_nemo_batch_dsa_k_ln_scatter_fp16(
    const __half*              k_raw,
    const float*               weight,
    const float*               bias,
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_slot_ids,
    const int32_t*             d_row_pos_ids,
    int R_total,
    float eps,
    cudaStream_t stream
) {
    if (R_total <= 0) return;
    kb::nemo_batch_dsa_k_ln_scatter_fp16_kernel<<<R_total, 128, 0, stream>>>(
        k_raw, weight, bias, to_kb(kv_desc), qsa_layer_idx,
        d_row_slot_ids, d_row_pos_ids, R_total, eps);
}

void launch_nemo_batch_qsa_kv_scatter(
    const __half*              K_in,
    const __half*              V_in,
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_slot_ids,
    const int32_t*             d_row_pos_ids,
    int R_total,
    NemoBatchKvMode kv_mode,
    cudaStream_t stream
) {
    if (R_total <= 0) return;
    const kb::NemoBatchKvPoolDesc kd = to_kb(kv_desc);
    if (kv_mode == NEMO_KV_FP16) {
        kb::nemo_batch_qsa_kv_scatter_kernel<kb::NEMO_KV_FP16><<<R_total, 256, 0, stream>>>(
            K_in, V_in, kd, qsa_layer_idx, d_row_slot_ids, d_row_pos_ids, R_total);
    } else if (kv_mode == NEMO_KV_K8V8) {
        kb::nemo_batch_qsa_kv_scatter_kernel<kb::NEMO_KV_K8V8><<<R_total, 256, 0, stream>>>(
            K_in, V_in, kd, qsa_layer_idx, d_row_slot_ids, d_row_pos_ids, R_total);
    } else {
        kb::nemo_batch_qsa_kv_scatter_kernel<kb::NEMO_KV_K4V4><<<R_total, 256, 0, stream>>>(
            K_in, V_in, kd, qsa_layer_idx, d_row_slot_ids, d_row_pos_ids, R_total);
    }
}

// ============================================================================
// Group C — Batched DSA Lightning Indexer Scoring & Radix Top-K (Kernels 8..10)
// ============================================================================

void launch_nemo_batch_dsa_score_fp8(
    const __half*              q_idx,
    const __half*              w_idx,
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_slot_ids,
    const int32_t*             d_row_pos_ids,
    float*                     scores,
    int R_tile, int max_kv_len, int score_stride,
    int   topk,
    float weight_scale,
    cudaStream_t stream
) {
    if (R_tile <= 0 || max_kv_len <= 0 || score_stride <= 0) return;
    const int eff_kv   = (max_kv_len < score_stride) ? max_kv_len : score_stride;
    const int k_tiles  = (eff_kv + 127) / 128;
    int k_blocks       = (512 + R_tile - 1) / R_tile;
    if (k_blocks > 170)     k_blocks = 170;
    if (k_blocks > k_tiles) k_blocks = k_tiles;
    if (k_blocks < 1)       k_blocks = 1;
    dim3 grid(k_blocks, R_tile);
    kb::nemo_batch_dsa_score_fp8_kernel<<<grid, 256, 0, stream>>>(
        q_idx, w_idx, to_kb(kv_desc), qsa_layer_idx,
        d_row_slot_ids, d_row_pos_ids, scores,
        R_tile, score_stride, topk, weight_scale);
}

void launch_nemo_batch_dsa_score_fp16(
    const __half*              q_idx,
    const __half*              w_idx,
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_slot_ids,
    const int32_t*             d_row_pos_ids,
    float*                     scores,
    int R_tile, int max_kv_len, int score_stride,
    int   topk,
    float weight_scale,
    cudaStream_t stream
) {
    if (R_tile <= 0 || max_kv_len <= 0 || score_stride <= 0) return;
    const int eff_kv   = (max_kv_len < score_stride) ? max_kv_len : score_stride;
    const int k_tiles  = (eff_kv + 63) / 64;
    int k_blocks       = (512 + R_tile - 1) / R_tile;
    if (k_blocks > 170)     k_blocks = 170;
    if (k_blocks > k_tiles) k_blocks = k_tiles;
    if (k_blocks < 1)       k_blocks = 1;
    dim3 grid(k_blocks, R_tile);
    kb::nemo_batch_dsa_score_fp16_kernel<<<grid, 256, 0, stream>>>(
        q_idx, w_idx, to_kb(kv_desc), qsa_layer_idx,
        d_row_slot_ids, d_row_pos_ids, scores,
        R_tile, score_stride, topk, weight_scale);
}

void launch_nemo_batch_dsa_topk_select(
    const float*   scores,
    const int32_t* d_row_slot_ids,
    const int32_t* d_row_pos_ids,
    int32_t*       topk_indices,
    int R_tile, int score_stride,
    int topk,
    int max_slots,
    cudaStream_t stream
) {
    if (R_tile <= 0 || score_stride <= 0 || topk <= 0) return;
    kb::nemo_batch_dsa_topk_select_kernel<<<R_tile, 256, 0, stream>>>(
        scores, d_row_slot_ids, d_row_pos_ids, topk_indices,
        R_tile, score_stride, topk, max_slots);
}

// ============================================================================
// Group D — Batched NoPE Sparse MQA Attention (Kernels 11..13)
// ============================================================================

size_t nemo_batch_qsa_decode_scratch_bytes(int B, int Hq, int n_splits) noexcept {
    if (B <= 0 || Hq <= 0 || n_splits <= 0) return 256ULL;
    const size_t elems = static_cast<size_t>(B) * static_cast<size_t>(Hq) *
                         static_cast<size_t>(n_splits) * (2ULL + static_cast<size_t>(kNemoBatchQsaD));
    return (elems * sizeof(float) + 255ULL) & ~size_t(255);
}

void launch_nemo_batch_qsa_decode(
    const __half*              Q,
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_slot_ids,
    const int32_t*             d_row_pos_ids,
    const int32_t*             d_sparse_idx,
    int                        topk,
    void*                      scratch,
    __half*                    out,
    int B, int Hq, int n_splits,
    NemoBatchKvMode kv_mode,
    float scale,
    cudaStream_t stream
) {
    if (B <= 0 || Hq <= 0) return;
    int eff_splits = (n_splits <= 0) ? nemo_batch_qsa_decode_splits(B) : n_splits;
    if (eff_splits < 1)   eff_splits = 1;
    if (eff_splits > 256) eff_splits = 256;

    const size_t ml_elems = static_cast<size_t>(B) * static_cast<size_t>(Hq) * static_cast<size_t>(eff_splits);
    float* part_m = reinterpret_cast<float*>(scratch);
    float* part_l = part_m + ml_elems;
    float* part_o = part_l + ml_elems;

    const kb::NemoBatchKvPoolDesc kd = to_kb(kv_desc);
    dim3 g_sp(eff_splits, B);
    if (kv_mode == NEMO_KV_FP16) {
        kb::nemo_batch_qsa_decode_split_kernel<kb::NEMO_KV_FP16><<<g_sp, 512, 0, stream>>>(
            Q, kd, qsa_layer_idx, d_row_slot_ids, d_row_pos_ids, d_sparse_idx,
            topk, eff_splits, part_m, part_l, part_o, B, Hq, scale);
    } else if (kv_mode == NEMO_KV_K8V8) {
        kb::nemo_batch_qsa_decode_split_kernel<kb::NEMO_KV_K8V8><<<g_sp, 512, 0, stream>>>(
            Q, kd, qsa_layer_idx, d_row_slot_ids, d_row_pos_ids, d_sparse_idx,
            topk, eff_splits, part_m, part_l, part_o, B, Hq, scale);
    } else {
        kb::nemo_batch_qsa_decode_split_kernel<kb::NEMO_KV_K4V4><<<g_sp, 512, 0, stream>>>(
            Q, kd, qsa_layer_idx, d_row_slot_ids, d_row_pos_ids, d_sparse_idx,
            topk, eff_splits, part_m, part_l, part_o, B, Hq, scale);
    }

    dim3 g_cb(Hq * 4, B);
    kb::nemo_batch_qsa_decode_combine_kernel<<<g_cb, 256, 0, stream>>>(
        part_m, part_l, part_o, d_row_slot_ids, d_row_pos_ids,
        (d_sparse_idx != nullptr) ? 1 : 0, topk,
        out, B, Hq, eff_splits, kv_desc.max_slots);
}

void launch_nemo_batch_qsa_varlen_prefill(
    const __half*              Q,
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_slot_ids,
    const int32_t*             d_row_pos_ids,
    const int32_t*             d_sparse_idx,
    int                        topk,
    __half*                    out,
    int R_total, int Hq,
    NemoBatchKvMode kv_mode,
    float scale,
    cudaStream_t stream
) {
    if (R_total <= 0 || Hq <= 0) return;
    const kb::NemoBatchKvPoolDesc kd = to_kb(kv_desc);
    if (kv_mode == NEMO_KV_FP16) {
        kb::nemo_batch_qsa_varlen_prefill_kernel<kb::NEMO_KV_FP16><<<R_total, 128, 0, stream>>>(
            Q, kd, qsa_layer_idx, d_row_slot_ids, d_row_pos_ids, d_sparse_idx,
            topk, out, R_total, Hq, scale);
    } else if (kv_mode == NEMO_KV_K8V8) {
        kb::nemo_batch_qsa_varlen_prefill_kernel<kb::NEMO_KV_K8V8><<<R_total, 128, 0, stream>>>(
            Q, kd, qsa_layer_idx, d_row_slot_ids, d_row_pos_ids, d_sparse_idx,
            topk, out, R_total, Hq, scale);
    } else {
        kb::nemo_batch_qsa_varlen_prefill_kernel<kb::NEMO_KV_K4V4><<<R_total, 128, 0, stream>>>(
            Q, kd, qsa_layer_idx, d_row_slot_ids, d_row_pos_ids, d_sparse_idx,
            topk, out, R_total, Hq, scale);
    }
}

// ============================================================================
// Group E — HC3 Emit Readout, Sparse CSR Penalties & Philox Sampler (Kernels 14..17)
// ============================================================================

void launch_nemo_batch_hc3_emit_read_rmsnorm(
    const float*   streams,
    const float*   read_logit,
    const float*   rmsnorm_weight,
    const int32_t* d_emit_row_indices,
    const int32_t* d_emit_slot_ids,
    __half*        out,
    int n_emit, int H,
    int   max_slots,
    float eps,
    cudaStream_t stream
) {
    if (n_emit <= 0 || H <= 0) return;
    kb::nemo_batch_hc3_emit_read_rmsnorm_kernel<<<n_emit, 256, 0, stream>>>(
        streams, read_logit, rmsnorm_weight,
        d_emit_row_indices, d_emit_slot_ids, out,
        n_emit, H, max_slots, eps);
}

void launch_nemo_batch_apply_sparse_penalties(
    float*                             logits,
    const NemoBatchSampleParamsDevice* d_sample_params,
    const int32_t*                     d_emit_slot_ids,
    const NemoBatchPenaltyCsrDesc&     csr,
    int n_emit, int V,
    int max_slots,
    cudaStream_t stream
) {
    if (n_emit <= 0 || V <= 0) return;
    kb::nemo_batch_apply_sparse_penalties_kernel<<<n_emit, 256, 0, stream>>>(
        logits,
        reinterpret_cast<const kb::NemoBatchSampleParamsDevice*>(d_sample_params),
        d_emit_slot_ids, to_kb(csr), n_emit, V, max_slots);
}

void launch_nemo_batch_sample_topk(
    const float*                       logits,
    float*                             blk_val,
    int32_t*                           blk_idx,
    const NemoBatchSampleParamsDevice* d_sample_params,
    const int32_t*                     d_emit_pos_ids,
    const int32_t*                     d_emit_slot_ids,
    int32_t*                           out_tokens,
    int32_t*                           out_tokens_mapped,
    int n_emit, int V,
    int max_slots,
    cudaStream_t stream
) {
    if (n_emit <= 0 || V <= 0) return;
    const auto* d_sp = reinterpret_cast<const kb::NemoBatchSampleParamsDevice*>(d_sample_params);
    dim3 g1(kNemoBatchSamplerStage1Blks, n_emit);
    kb::nemo_batch_sample_topk_stage1_kernel<<<g1, 256, 0, stream>>>(
        logits, d_sp, d_emit_slot_ids, blk_val, blk_idx, n_emit, V, max_slots);
    kb::nemo_batch_sample_topk_stage2_kernel<<<n_emit, 256, 0, stream>>>(
        blk_val, blk_idx, d_sp, d_emit_pos_ids, d_emit_slot_ids,
        out_tokens, out_tokens_mapped, n_emit, max_slots);
}

// ============================================================================
// Group F — Solo->Paged KV Migration & CoW Page Duplication (Kernels 18..19)
// ============================================================================

void launch_nemo_batch_migrate_solo_to_paged_kv(
    const NemoSoloQsaLayerSrc* d_solo_layers,
    const int32_t*             d_solo_page_table,
    const NemoBatchKvPoolDesc& kv_desc,
    const int32_t*             d_dst_pages,
    int32_t                    slot_id,
    int                        n_pages,
    int                        n_qsa_layers,
    NemoBatchKvMode            kv_mode,
    bool                       use_fp8_dsa,
    cudaStream_t stream
) {
    if (n_pages <= 0 || n_qsa_layers <= 0) return;
    const auto* solo_src = reinterpret_cast<const kb::NemoSoloQsaLayerSrc*>(d_solo_layers);
    const kb::NemoBatchKvPoolDesc kd = to_kb(kv_desc);
    dim3 grid(n_pages, n_qsa_layers);

    if (kv_mode == NEMO_KV_FP16) {
        if (use_fp8_dsa) {
            kb::nemo_batch_migrate_solo_to_paged_kv_kernel<kb::NEMO_KV_FP16, true><<<grid, 256, 0, stream>>>(
                solo_src, d_solo_page_table, kd, d_dst_pages, slot_id, n_pages, n_qsa_layers);
        } else {
            kb::nemo_batch_migrate_solo_to_paged_kv_kernel<kb::NEMO_KV_FP16, false><<<grid, 256, 0, stream>>>(
                solo_src, d_solo_page_table, kd, d_dst_pages, slot_id, n_pages, n_qsa_layers);
        }
    } else if (kv_mode == NEMO_KV_K8V8) {
        if (use_fp8_dsa) {
            kb::nemo_batch_migrate_solo_to_paged_kv_kernel<kb::NEMO_KV_K8V8, true><<<grid, 256, 0, stream>>>(
                solo_src, d_solo_page_table, kd, d_dst_pages, slot_id, n_pages, n_qsa_layers);
        } else {
            kb::nemo_batch_migrate_solo_to_paged_kv_kernel<kb::NEMO_KV_K8V8, false><<<grid, 256, 0, stream>>>(
                solo_src, d_solo_page_table, kd, d_dst_pages, slot_id, n_pages, n_qsa_layers);
        }
    } else {
        if (use_fp8_dsa) {
            kb::nemo_batch_migrate_solo_to_paged_kv_kernel<kb::NEMO_KV_K4V4, true><<<grid, 256, 0, stream>>>(
                solo_src, d_solo_page_table, kd, d_dst_pages, slot_id, n_pages, n_qsa_layers);
        } else {
            kb::nemo_batch_migrate_solo_to_paged_kv_kernel<kb::NEMO_KV_K4V4, false><<<grid, 256, 0, stream>>>(
                solo_src, d_solo_page_table, kd, d_dst_pages, slot_id, n_pages, n_qsa_layers);
        }
    }
}

void launch_nemo_batch_copy_paged_kv_pages(
    const NemoBatchKvPoolDesc& kv_desc,
    const int32_t*             d_src_pages,
    const int32_t*             d_dst_pages,
    int                        n_pages,
    int                        n_qsa_layers,
    cudaStream_t stream
) {
    if (n_pages <= 0 || n_qsa_layers <= 0) return;
    dim3 grid(n_pages, n_qsa_layers);
    kb::nemo_batch_copy_paged_kv_pages_kernel<<<grid, 256, 0, stream>>>(
        to_kb(kv_desc), d_src_pages, d_dst_pages, -1, -1, n_pages, n_qsa_layers);
}

void launch_nemo_batch_copy_paged_kv_page_single(
    const NemoBatchKvPoolDesc& kv_desc,
    int32_t                    src_page,
    int32_t                    dst_page,
    int                        n_qsa_layers,
    cudaStream_t stream
) {
    if (src_page < 0 || dst_page < 0 || src_page == dst_page || n_qsa_layers <= 0) return;
    dim3 grid(1, n_qsa_layers);
    kb::nemo_batch_copy_paged_kv_pages_kernel<<<grid, 256, 0, stream>>>(
        to_kb(kv_desc), nullptr, nullptr, src_page, dst_page, 1, n_qsa_layers);
}

// ============================================================================
// Group G — PR #39 Batched Speculation (`c=2..8`)
// ============================================================================

size_t nemo_batch_gdp_commit_cache_bytes(int n_layers, int T_cap, int H, int d_tot) noexcept {
    if (n_layers <= 0 || T_cap <= 0 || H <= 0 || d_tot <= 0) return 256ULL;
    const size_t k_layer  = static_cast<size_t>(T_cap) * static_cast<size_t>(H) * kNemoBatchGdpP * kNemoBatchGdpDk;
    const size_t v_layer  = static_cast<size_t>(T_cap) * static_cast<size_t>(H) * kNemoBatchGdpP * kNemoBatchGdpDv;
    const size_t bd_layer = static_cast<size_t>(T_cap) * static_cast<size_t>(H) * (kNemoBatchGdpP + 1);
    const size_t c_layer  = static_cast<size_t>(T_cap) * static_cast<size_t>(d_tot);
    size_t total = 0ULL;
    total += align256_local(static_cast<size_t>(n_layers) * k_layer  * sizeof(float));
    total += align256_local(static_cast<size_t>(n_layers) * v_layer  * sizeof(float));
    total += align256_local(static_cast<size_t>(n_layers) * bd_layer * sizeof(float));
    total += align256_local(static_cast<size_t>(n_layers) * c_layer  * sizeof(__nv_bfloat16));
    return total;
}

NemoBatchGdpCommitCacheDesc nemo_batch_gdp_bind_commit_cache(
    void* ptr, int n_layers, int T_cap, int H, int d_tot
) noexcept {
    NemoBatchGdpCommitCacheDesc desc{};
    if (ptr == nullptr || n_layers <= 0 || T_cap <= 0 || H <= 0 || d_tot <= 0) return desc;
    const size_t k_layer  = static_cast<size_t>(T_cap) * static_cast<size_t>(H) * kNemoBatchGdpP * kNemoBatchGdpDk;
    const size_t v_layer  = static_cast<size_t>(T_cap) * static_cast<size_t>(H) * kNemoBatchGdpP * kNemoBatchGdpDv;
    const size_t bd_layer = static_cast<size_t>(T_cap) * static_cast<size_t>(H) * (kNemoBatchGdpP + 1);
    const size_t c_layer  = static_cast<size_t>(T_cap) * static_cast<size_t>(d_tot);
    uint8_t* p = static_cast<uint8_t*>(ptr);
    desc.k_norm           = reinterpret_cast<float*>(p);
    p                    += align256_local(static_cast<size_t>(n_layers) * k_layer * sizeof(float));
    desc.v_tilde          = reinterpret_cast<float*>(p);
    p                    += align256_local(static_cast<size_t>(n_layers) * v_layer * sizeof(float));
    desc.beta_decay       = reinterpret_cast<float*>(p);
    p                    += align256_local(static_cast<size_t>(n_layers) * bd_layer * sizeof(float));
    desc.conv_in          = reinterpret_cast<__nv_bfloat16*>(p);
    desc.k_layer_elems    = k_layer;
    desc.v_layer_elems    = v_layer;
    desc.bd_layer_elems   = bd_layer;
    desc.conv_layer_elems = c_layer;
    desc.n_layers         = n_layers;
    desc.T_cap            = T_cap;
    desc.H                = H;
    desc.d_tot            = d_tot;
    return desc;
}

void launch_nemo_batch_gdp_spec_commit(
    const NemoBatchStateSlabDesc&      slab,
    const NemoBatchGdpCommitCacheDesc& cache,
    const int32_t*                     d_seq_slot_ids,
    const int32_t*                     d_seq_row_offsets,
    const int32_t*                     d_seq_n_commit,
    int n_seqs,
    cudaStream_t stream
) {
    if (n_seqs <= 0 || cache.n_layers <= 0 || cache.H <= 0 || cache.k_norm == nullptr) return;
    dim3 grid(cache.H, n_seqs, cache.n_layers);
    if (slab.s_fp16 != 0) {
        kb::nemo_batch_gdp_spec_commit_kernel<true><<<grid, 256, 0, stream>>>(
            to_kb(slab), to_kb(cache), d_seq_slot_ids, d_seq_row_offsets, d_seq_n_commit, n_seqs);
    } else {
        kb::nemo_batch_gdp_spec_commit_kernel<false><<<grid, 256, 0, stream>>>(
            to_kb(slab), to_kb(cache), d_seq_slot_ids, d_seq_row_offsets, d_seq_n_commit, n_seqs);
    }
}

void launch_nemo_batch_convert_solo_gdp_s_to_fp16(
    const uint8_t* solo_base,
    size_t         solo_s_stride_bytes,
    uint8_t*       dst_base,
    size_t         dst_s_stride_bytes,
    int            H,
    int            n_gdp_layers,
    cudaStream_t   stream
) {
    if (solo_base == nullptr || dst_base == nullptr || H <= 0 || n_gdp_layers <= 0) return;
    const size_t n_vec4 = (static_cast<size_t>(H) * kb::kNemoBatchGdpDv * kb::kNemoBatchGdpDk) / 4ULL;
    const unsigned blocks = static_cast<unsigned>((n_vec4 + 255ULL) / 256ULL);
    kb::nemo_batch_convert_solo_gdp_s_to_fp16_kernel<<<dim3(blocks, static_cast<unsigned>(n_gdp_layers)), 256, 0, stream>>>(
        solo_base, solo_s_stride_bytes, dst_base, dst_s_stride_bytes, n_vec4, n_gdp_layers);
}

void launch_nemo_batch_spec_scatter_verify_toks(
    const int32_t* verify_seq_row_start,
    const int32_t* verify_seq_anchor_tok,
    const int32_t* verify_seq_draft_row_start,
    const int32_t* d_draft_verify_toks,
    int32_t*       out_tok_in,
    int32_t*       out_tok_mapped,
    int n_verify_seqs, int T_verify, int V,
    cudaStream_t stream
) {
    if (n_verify_seqs <= 0 || T_verify <= 0 || V <= 0) return;
    kb::nemo_batch_spec_scatter_verify_toks_kernel<<<1, 32, 0, stream>>>(
        verify_seq_row_start, verify_seq_anchor_tok, verify_seq_draft_row_start,
        d_draft_verify_toks, out_tok_in, out_tok_mapped, n_verify_seqs, T_verify, V);
}

void launch_nemo_batch_gather_taps_bf16(
    const __nv_bfloat16* src_taps,
    const int32_t*       d_src_rows,
    __nv_bfloat16*       dst_taps,
    int T_acc, int row_elems,
    cudaStream_t stream
) {
    if (T_acc <= 0 || row_elems <= 0) return;
    const bool vec8_ok = ((row_elems & 7) == 0)
                      && ((reinterpret_cast<uintptr_t>(src_taps) & 15u) == 0u)
                      && ((reinterpret_cast<uintptr_t>(dst_taps) & 15u) == 0u);
    if (vec8_ok) {
        const int n8 = row_elems >> 3;
        dim3 grid((n8 + 127) / 128, T_acc);
        kb::nemo_batch_gather_taps_bf16_vec8_kernel<<<grid, 128, 0, stream>>>(
            src_taps, d_src_rows, dst_taps, T_acc, row_elems);
    } else {
        dim3 grid((row_elems + 255) / 256, T_acc);
        kb::nemo_batch_gather_taps_bf16_scalar_kernel<<<grid, 256, 0, stream>>>(
            src_taps, d_src_rows, dst_taps, T_acc, row_elems);
    }
}

void launch_nemo_batch_dflash2_pack_draft_inputs(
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
    ::optc::kernels::launch_dflash2_batch_pack_draft_inputs(
        seq_anchor_tok, seq_start_pos, seq_row_start, out_tok_ids, out_abs_pos,
        n_seqs, T_draft, mask_token_id, stream, out_row_seq, out_row_local);
}

void launch_nemo_batch_dflash2_embed_norm0(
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

void launch_nemo_batch_dflash2_ingest_ctx_kv_varlen(
    const __nv_bfloat16*              KV_ctx_all,
    const NemoBatchDFlash2IngestDesc& desc,
    void* const*                      d_slot_kv_ptrs,
    const int32_t*                    seq_slot_id,
    const int32_t*                    seq_row_start,
    const int32_t*                    seq_start_pos,
    int n_seqs, int T_acc,
    cudaStream_t stream
) {
    ::optc::kernels::launch_dflash2_batch_ingest_ctx_kv_varlen(
        KV_ctx_all, to_df2(desc), d_slot_kv_ptrs, seq_slot_id, seq_row_start, seq_start_pos,
        n_seqs, T_acc, stream);
}

void launch_nemo_batch_dflash2_dyn_conv_varlen(
    const __nv_bfloat16* X,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta,
    __nv_bfloat16*       Y,
    const int32_t*       seq_row_start,
    int n_seqs, int T_draft, int H, int conv_group_size, int side, int k_conv,
    cudaStream_t stream
) {
    ::optc::kernels::launch_dflash2_batch_dyn_conv_varlen(
        X, base_kernel, delta, Y, seq_row_start,
        n_seqs, T_draft, H, conv_group_size, side, k_conv, stream);
}

void launch_nemo_batch_dflash2_qkv_prep_block(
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

void launch_nemo_batch_dflash2_swa_attn_varlen(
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
    ::optc::kernels::launch_dflash2_batch_swa_attn_varlen(
        Q_block, d_slot_kv_ptrs, K_block, V_block, Out,
        seq_slot_id, seq_row_start, seq_start_pos,
        n_seqs, T_draft, max_b_per_seq, Hq, Hkv, swa_window, ring_cap,
        layer_kv_elem_off, apply_rope, stream, seq_kv_pos_base,
        part_m, part_l, part_o, max_splits);
}

void launch_nemo_batch_dflash2_conv_res_norm_bf16(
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

void launch_nemo_batch_dflash2_selector_topk(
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

void launch_nemo_batch_dflash2_selector_walk(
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

void launch_nemo_batch_dflash2_extract_draft_tokens(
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
// Group H — Track D3b (`A7-v2`): Batch StrideKV (`s=2`) & 8-Tok Micro-Page Cold-KV
// ============================================================================
namespace {

__device__ __forceinline__ bool batch_stride_should_skip(
    int stride_s, const int32_t* __restrict__ d_stride_step
) {
    return (stride_s > 1) && (d_stride_step != nullptr) && ((__ldg(d_stride_step) % stride_s) != 0);
}

__device__ __forceinline__ void batch_e4m3x4_to_f32x4(
    uint32_t packed, float& f0, float& f1, float& f2, float& f3
) {
    const __half2_raw hlo = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed & 0xFFFFu), __NV_E4M3);
    const __half2_raw hhi = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed >> 16), __NV_E4M3);
    const float2 flo = __half22float2(__half2(hlo));
    const float2 fhi = __half22float2(__half2(hhi));
    f0 = flo.x; f1 = flo.y; f2 = fhi.x; f3 = fhi.y;
}

static __global__ __launch_bounds__(64, 4)
void nemo_batch_stride_record_prev_pos_kernel(
    const int32_t* __restrict__ d_row_slot_ids,
    const int32_t* __restrict__ d_row_pos_ids,
    const int32_t* __restrict__ d_stride_step,
    int32_t*       __restrict__ d_slot_prev_pos,
    int B, int max_slots, int stride_s
) {
    if (batch_stride_should_skip(stride_s, d_stride_step)) return;
    const int r = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (r >= B || d_slot_prev_pos == nullptr) return;
    const int32_t slot = __ldg(d_row_slot_ids + r);
    if (slot >= 0 && slot < max_slots) {
        d_slot_prev_pos[slot] = __ldg(d_row_pos_ids + r);
    }
}

static __global__ __launch_bounds__(32, 1)
void nemo_batch_stride_advance_kernel(
    int32_t*       __restrict__ d_stride_step,
    const int32_t* __restrict__ d_row_slot_ids,
    const int32_t* __restrict__ d_row_pos_ids,
    int B, int max_slots, int topk
) {
    if (blockIdx.x != 0 || d_stride_step == nullptr) return;
    const int tid = static_cast<int>(threadIdx.x);
    bool over = false;
    for (int r = tid; r < B; r += 32) {
        const int32_t slot = __ldg(d_row_slot_ids + r);
        if (slot >= 0 && slot < max_slots && (__ldg(d_row_pos_ids + r) + 1) > topk) {
            over = true;
        }
    }
    const bool any_over = (__any_sync(0xffffffffu, over) != 0);
    if (tid == 0) {
        *d_stride_step = any_over ? (*d_stride_step + 1) : 0;
    }
}

static __global__ __launch_bounds__(256, 2)
void nemo_batch_stride_patch_self_tokens_kernel(
    int32_t*       __restrict__ d_topk,
    const int32_t* __restrict__ d_row_slot_ids,
    const int32_t* __restrict__ d_row_pos_ids,
    const int32_t* __restrict__ d_stride_step,
    const int32_t* __restrict__ d_slot_prev_pos,
    int B, int max_slots, int topk, int stride_s, bool force_patch
) {
    const int r   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= B || topk <= 0) return;

    const bool is_reuse = batch_stride_should_skip(stride_s, d_stride_step);
    if (!is_reuse && !force_patch) return;

    const int32_t slot = __ldg(d_row_slot_ids + r);
    if (slot < 0 || slot >= max_slots) return;

    const int32_t pos_r = __ldg(d_row_pos_ids + r);
    if (pos_r + 1 <= topk) return;

    int32_t beg_new = pos_r;
    if (is_reuse && d_slot_prev_pos != nullptr) {
        const int32_t prev_p = __ldg(d_slot_prev_pos + slot);
        if (prev_p >= 0 && prev_p + 1 < beg_new && (pos_r - prev_p) <= 32) {
            beg_new = prev_p + 1;
        }
    }
    int n_new = pos_r - beg_new + 1;
    if (n_new > 32) { beg_new = pos_r - 31; n_new = 32; }
    if (n_new <= 0) return;

    int32_t* row = d_topk + static_cast<size_t>(r) * static_cast<size_t>(topk);
    __shared__ uint32_t sh_present;
    if (tid == 0) sh_present = 0u;
    __syncthreads();

    uint32_t local_mask = 0u;
    for (int i = tid; i < topk; i += 256) {
        const int32_t v = row[i];
        if (v >= beg_new && v <= pos_r) {
            local_mask |= (1u << (v - beg_new));
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) local_mask |= __shfl_xor_sync(0xffffffffu, local_mask, o);
    if ((tid & 31) == 0 && local_mask != 0u) atomicOr(&sh_present, local_mask);
    __syncthreads();

    if (tid == 0) {
        const uint32_t present = sh_present;
        int write_k = topk - 1;
        for (int k = n_new - 1; k >= 0 && write_k >= 0; --k) {
            if (((present >> k) & 1u) == 0u) {
                const int32_t tok = beg_new + k;
                while (write_k >= 0) {
                    const int32_t cur_v = row[write_k];
                    if (cur_v < beg_new || cur_v > pos_r) {
                        row[write_k] = tok;
                        --write_k;
                        break;
                    }
                    --write_k;
                }
            }
        }
    }
}

static __global__ __launch_bounds__(256, 2)
void nemo_batch_dsa_score_fp8_strided_kernel(
    const __half* __restrict__ q_idx,
    const __half* __restrict__ w_idx,
    kb::NemoBatchKvPoolDesc kv_desc,
    int qsa_layer_idx,
    const int32_t* __restrict__ d_row_slot_ids,
    const int32_t* __restrict__ d_row_pos_ids,
    float* __restrict__ scores,
    int R_tile, int score_stride, int topk,
    float weight_scale,
    int stride_s, const int32_t* __restrict__ d_stride_step
) {
    if (batch_stride_should_skip(stride_s, d_stride_step)) return;

    constexpr int HI = kNemoBatchIdxH;
    constexpr int DI = kNemoBatchIdxD;

    const int r = static_cast<int>(blockIdx.y);
    if (r >= R_tile) return;
    const int32_t slot = __ldg(d_row_slot_ids + r);
    if (slot < 0 || slot >= kv_desc.max_slots) return;
    const int32_t pos_q = __ldg(d_row_pos_ids + r);
    if (pos_q < 0) return;

    const int max_pool_pos = kv_desc.bt_stride * kNemoBatchKvPageTokens;
    const int causal_len   = min(pos_q + 1, min(score_stride, max_pool_pos));
    if (topk > 0 && causal_len <= topk) return;

    const int tile0 = static_cast<int>(blockIdx.x) * 128;
    if (tile0 >= causal_len) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tr   = lane & 3;

    __shared__ alignas(16) uint8_t sh_q_fp8[HI][DI];
    __shared__ float sh_w[HI];

    if (warp < HI) {
        const __half* qptr = q_idx + (static_cast<size_t>(r) * HI + warp) * DI;
        const int c = lane * 4;
        const float q0 = __half2float(qptr[c + 0]);
        const float q1 = __half2float(qptr[c + 1]);
        const float q2 = __half2float(qptr[c + 2]);
        const float q3 = __half2float(qptr[c + 3]);
        float amax = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const uint8_t q_ue8 = kb::ue8m0_ceil_exp_from_amax_e4m3(amax);
        const float   q_inv = kb::ue8m0_inv_to_f32(q_ue8);
        *reinterpret_cast<uint32_t*>(&sh_q_fp8[warp][c]) =
            kb::f32x4_to_e4m3x4_u32(q0 * q_inv, q1 * q_inv, q2 * q_inv, q3 * q_inv);
        if (lane == 0) {
            sh_w[warp] = __half2float(w_idx[static_cast<size_t>(r) * HI + warp]) * weight_scale * kb::ue8m0_to_f32(q_ue8);
        }
    }
    __syncthreads();

    uint32_t qb00 = 0u, qb01 = 0u, qb10 = 0u, qb11 = 0u;
    uint32_t qb20 = 0u, qb21 = 0u, qb30 = 0u, qb31 = 0u;
    if (g < HI) {
        const uint4 qlo = *reinterpret_cast<const uint4*>(&sh_q_fp8[g][tr * 16]);
        const uint4 qhi = *reinterpret_cast<const uint4*>(&sh_q_fp8[g][64 + tr * 16]);
        qb00 = qlo.x; qb01 = qlo.y; qb10 = qlo.z; qb11 = qlo.w;
        qb20 = qhi.x; qb21 = qhi.y; qb30 = qhi.z; qb31 = qhi.w;
    }
    const float w0 = sh_w[0], w1 = sh_w[1], w2 = sh_w[2], w3 = sh_w[3];
    const uint64_t pol = ::optc::kernels::optc_l2_evict_first_policy();
    const int32_t* pt  = kv_desc.d_block_tables + static_cast<size_t>(slot) * kv_desc.bt_stride;
    float* srow        = scores + static_cast<size_t>(r) * score_stride;
    const int grid_step = static_cast<int>(gridDim.x) * 128;

    for (int tile_base = tile0; tile_base < causal_len; tile_base += grid_step) {
        const int s_base = tile_base + warp * 16;
        if (s_base >= causal_len) continue;
        const int s_lo = s_base + g;
        const int s_hi = s_base + g + 8;
        const bool v_lo = (s_lo < causal_len);
        const bool v_hi = (s_hi < causal_len);

        uint4 u0 = make_uint4(0u, 0u, 0u, 0u), u1 = u0, u2 = u0, u3 = u0;
        uint8_t sc_lo_u8 = 127u, sc_hi_u8 = 127u;
        const int32_t phys = __ldg(pt + (s_base >> 9));
        if (phys >= 0) {
            const size_t lbase    = kb::paged_layer_base(kv_desc, phys, qsa_layer_idx);
            const uint8_t* k_page = kv_desc.pool_base + lbase + kv_desc.sub_offsets[2];
            const uint8_t* s_page = kv_desc.pool_base + lbase + kv_desc.sub_offsets[3];
            const int p_slot_base = s_base & 511;
            const int ps_lo = p_slot_base + g;
            const int ps_hi = p_slot_base + g + 8;
            if (v_lo) {
                const uint8_t* kp_lo = k_page + static_cast<size_t>(ps_lo) * DI;
                u0 = ::optc::kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(kp_lo + tr * 16), pol);
                u1 = ::optc::kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(kp_lo + 64 + tr * 16), pol);
                if (tr == 0) sc_lo_u8 = __ldg(s_page + ps_lo);
            }
            if (v_hi) {
                const uint8_t* kp_hi = k_page + static_cast<size_t>(ps_hi) * DI;
                u2 = ::optc::kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(kp_hi + tr * 16), pol);
                u3 = ::optc::kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(kp_hi + 64 + tr * 16), pol);
                if (tr == 0) sc_hi_u8 = __ldg(s_page + ps_hi);
            }
        }

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(u0.x), "r"(u2.x), "r"(u0.y), "r"(u2.y), "r"(qb00), "r"(qb01));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(u0.z), "r"(u2.z), "r"(u0.w), "r"(u2.w), "r"(qb10), "r"(qb11));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(u1.x), "r"(u3.x), "r"(u1.y), "r"(u3.y), "r"(qb20), "r"(qb21));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(u1.z), "r"(u3.z), "r"(u1.w), "r"(u3.w), "r"(qb30), "r"(qb31));

        const float wa = (tr == 0) ? w0 : ((tr == 1) ? w2 : 0.0f);
        const float wb = (tr == 0) ? w1 : ((tr == 1) ? w3 : 0.0f);
        float p_lo = fmaf(wa, fmaxf(d0, 0.0f), wb * fmaxf(d1, 0.0f));
        float p_hi = fmaf(wa, fmaxf(d2, 0.0f), wb * fmaxf(d3, 0.0f));
        p_lo += __shfl_xor_sync(0xffffffffu, p_lo, 1);
        p_hi += __shfl_xor_sync(0xffffffffu, p_hi, 1);

        if (tr == 0) {
            if (v_lo) srow[s_lo] = p_lo * kb::ue8m0_to_f32(sc_lo_u8);
            if (v_hi) srow[s_hi] = p_hi * kb::ue8m0_to_f32(sc_hi_u8);
        }
    }
}

static __global__ __launch_bounds__(256, 2)
void nemo_batch_dsa_score_resident_fp8_kernel(
    const __half* __restrict__ q_idx,          // [R_tile, 4, 128]
    const __half* __restrict__ w_idx,          // [R_tile, 4]
    kb::NemoBatchKvPoolDesc kv_desc,
    int qsa_layer_idx,
    const int32_t* __restrict__ d_row_slot_ids,// [R_tile]
    const int32_t* __restrict__ d_row_pos_ids, // [R_tile]
    const int32_t* __restrict__ d_blk_to_slot, // [max_blocks]
    int blks_per_slot, int max_blocks,
    float* __restrict__ scores,                // [R_tile, score_stride]
    int R_tile, int score_stride, int topk,
    float weight_scale,
    int stride_s, const int32_t* __restrict__ d_stride_step
) {
    if (batch_stride_should_skip(stride_s, d_stride_step)) return;

    constexpr int HI = kNemoBatchIdxH;
    constexpr int DI = kNemoBatchIdxD;

    const int r = static_cast<int>(blockIdx.y);
    if (r >= R_tile) return;
    const int32_t slot = __ldg(d_row_slot_ids + r);
    if (slot < 0 || slot >= kv_desc.max_slots) return;
    const int32_t pos_q = __ldg(d_row_pos_ids + r);
    if (pos_q < 0) return;

    const int max_pool_pos = kv_desc.bt_stride * kNemoBatchKvPageTokens;
    const int causal_len   = min(pos_q + 1, min(score_stride, max_pool_pos));
    if (topk > 0 && causal_len <= topk) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) uint32_t sh_q_u32[HI][32]; // 512 B
    __shared__ float sh_w[HI];                        //  16 B

    if (warp < HI) {
        const __half* qptr = q_idx + (static_cast<size_t>(r) * HI + warp) * DI;
        const int c = lane * 4;
        const float q0 = __half2float(qptr[c + 0]);
        const float q1 = __half2float(qptr[c + 1]);
        const float q2 = __half2float(qptr[c + 2]);
        const float q3 = __half2float(qptr[c + 3]);
        float amax = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const uint8_t q_ue8 = kb::ue8m0_ceil_exp_from_amax_e4m3(amax);
        const float   q_inv = kb::ue8m0_inv_to_f32(q_ue8);
        sh_q_u32[warp][lane] = kb::f32x4_to_e4m3x4_u32(q0 * q_inv, q1 * q_inv, q2 * q_inv, q3 * q_inv);
        if (lane == 0) {
            sh_w[warp] = __half2float(w_idx[static_cast<size_t>(r) * HI + warp]) * weight_scale * kb::ue8m0_to_f32(q_ue8);
        }
    }
    __syncthreads();

    const uint32_t qp0 = sh_q_u32[0][lane];
    const uint32_t qp1 = sh_q_u32[1][lane];
    const uint32_t qp2 = sh_q_u32[2][lane];
    const uint32_t qp3 = sh_q_u32[3][lane];
    const float w0 = sh_w[0], w1 = sh_w[1], w2 = sh_w[2], w3 = sh_w[3];

    const int32_t  req_base = slot * blks_per_slot;
    const int32_t* pt       = kv_desc.d_block_tables + static_cast<size_t>(slot) * kv_desc.bt_stride;
    float* srow             = scores + static_cast<size_t>(r) * score_stride;
    const float neg_inf     = __uint_as_float(0xFF800000u);
    const int grid_step     = static_cast<int>(gridDim.x) * 256;

    for (int j0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 32; j0 < causal_len; j0 += grid_step) {
        const int j = j0 + lane;
        bool is_res = false;
        if (j < causal_len) {
            const int32_t dir_idx = req_base + (j >> 3);
            is_res = (dir_idx >= 0 && dir_idx < max_blocks && __ldg(d_blk_to_slot + dir_idx) >= 0);
        }
        if (j < causal_len && !is_res) {
            srow[j] = neg_inf;
        }
        if (!__any_sync(0xffffffffu, is_res)) continue;

        uint32_t res_mask = __ballot_sync(0xffffffffu, is_res);
        while (res_mask != 0u) {
            const int bit = __ffs(static_cast<int>(res_mask)) - 1;
            res_mask &= (res_mask - 1u);
            const int jt = j0 + bit;
            const int32_t phys = __ldg(pt + (jt >> 9));
            if (phys < 0) {
                if (lane == 0) srow[jt] = neg_inf;
                continue;
            }
            const size_t lbase    = kb::paged_layer_base(kv_desc, phys, qsa_layer_idx);
            const uint8_t* k_page = kv_desc.pool_base + lbase + kv_desc.sub_offsets[2];
            const uint8_t* s_page = kv_desc.pool_base + lbase + kv_desc.sub_offsets[3];
            const int ps = jt & 511;
            const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(k_page + static_cast<size_t>(ps) * DI) + lane);
            float kf0, kf1, kf2, kf3;
            batch_e4m3x4_to_f32x4(k4, kf0, kf1, kf2, kf3);

            float qf0, qf1, qf2, qf3;
            batch_e4m3x4_to_f32x4(qp0, qf0, qf1, qf2, qf3);
            float d0 = fmaf(qf0, kf0, fmaf(qf1, kf1, fmaf(qf2, kf2, qf3 * kf3)));
            batch_e4m3x4_to_f32x4(qp1, qf0, qf1, qf2, qf3);
            float d1 = fmaf(qf0, kf0, fmaf(qf1, kf1, fmaf(qf2, kf2, qf3 * kf3)));
            batch_e4m3x4_to_f32x4(qp2, qf0, qf1, qf2, qf3);
            float d2 = fmaf(qf0, kf0, fmaf(qf1, kf1, fmaf(qf2, kf2, qf3 * kf3)));
            batch_e4m3x4_to_f32x4(qp3, qf0, qf1, qf2, qf3);
            float d3 = fmaf(qf0, kf0, fmaf(qf1, kf1, fmaf(qf2, kf2, qf3 * kf3)));

            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, o);
                d1 += __shfl_xor_sync(0xffffffffu, d1, o);
                d2 += __shfl_xor_sync(0xffffffffu, d2, o);
                d3 += __shfl_xor_sync(0xffffffffu, d3, o);
            }
            if (lane == 0) {
                const float ksc = kb::ue8m0_to_f32(__ldg(s_page + ps));
                const float h0 = fmaxf(d0, 0.0f) * w0;
                const float h1 = fmaxf(d1, 0.0f) * w1;
                const float h2 = fmaxf(d2, 0.0f) * w2;
                const float h3 = fmaxf(d3, 0.0f) * w3;
                srow[jt] = ((h0 + h1) + (h2 + h3)) * ksc;
            }
        }
    }
}

template <bool IS_K4V4>
static __global__ __launch_bounds__(256, 2)
void nemo_batch_qsa_kv_scatter_cold8_kernel(
    const __half*  __restrict__ K_in,
    const __half*  __restrict__ V_in,
    uint8_t*       __restrict__ d_hot_kv,
    float*         __restrict__ d_hot_sc,
    const int32_t* __restrict__ d_scatter_phys_blk,
    const int32_t* __restrict__ d_row_slot_ids,
    const int32_t* __restrict__ d_row_pos_ids,
    int R_total, int max_slots
) {
    const int r   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= R_total) return;

    const int32_t slot = __ldg(d_row_slot_ids + r);
    if (slot < 0 || slot >= max_slots) return;
    const int32_t pos = __ldg(d_row_pos_ids + r);
    const int32_t phys_slot = __ldg(d_scatter_phys_blk + r);
    if (pos < 0 || phys_slot < 0) return;

    const int sub = pos & 7;
    const size_t sc_base = static_cast<size_t>(phys_slot) * 16ULL;

    if constexpr (!IS_K4V4) {
        const float kf = __half2float(K_in[static_cast<size_t>(r) * 256ULL + tid]);
        const float vf = __half2float(V_in[static_cast<size_t>(r) * 256ULL + tid]);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        __shared__ float sh_km[8], sh_vm[8];
        float km = fabsf(kf), vm = fabsf(vf);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            km = fmaxf(km, __shfl_down_sync(0xffffffffu, km, o));
            vm = fmaxf(vm, __shfl_down_sync(0xffffffffu, vm, o));
        }
        if (lane == 0) { sh_km[warp] = km; sh_vm[warp] = vm; }
        __syncthreads();
        if (warp == 0) {
            float kmax = (lane < 8) ? sh_km[lane] : 0.0f;
            float vmax = (lane < 8) ? sh_vm[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                kmax = fmaxf(kmax, __shfl_down_sync(0xffffffffu, kmax, o));
                vmax = fmaxf(vmax, __shfl_down_sync(0xffffffffu, vmax, o));
            }
            if (lane == 0) {
                const float ksc = fmaxf(kmax * (1.0f / 127.0f), 1e-12f);
                const float vsc = fmaxf(vmax * (1.0f / 127.0f), 1e-12f);
                d_hot_sc[sc_base + sub]     = ksc;
                d_hot_sc[sc_base + 8 + sub] = vsc;
                sh_km[0] = 1.0f / ksc;
                sh_vm[0] = 1.0f / vsc;
            }
        }
        __syncthreads();
        int8_t* k_dst = reinterpret_cast<int8_t*>(d_hot_kv + static_cast<size_t>(phys_slot) * 4096ULL) + static_cast<size_t>(sub) * 256ULL;
        int8_t* v_dst = reinterpret_cast<int8_t*>(d_hot_kv + static_cast<size_t>(phys_slot) * 4096ULL + 2048ULL) + static_cast<size_t>(sub) * 256ULL;
        k_dst[tid] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(kf * sh_km[0]))));
        v_dst[tid] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf * sh_vm[0]))));
    } else {
        if (tid >= 128) return;
        const size_t src_off = static_cast<size_t>(r) * 256ULL + static_cast<size_t>(tid) * 2ULL;
        const float k0 = __half2float(K_in[src_off + 0]);
        const float k1 = __half2float(K_in[src_off + 1]);
        const float v0 = __half2float(V_in[src_off + 0]);
        const float v1 = __half2float(V_in[src_off + 1]);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        __shared__ float sh_km[4], sh_vm[4];
        float km = fmaxf(fabsf(k0), fabsf(k1)), vm = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            km = fmaxf(km, __shfl_down_sync(0xffffffffu, km, o));
            vm = fmaxf(vm, __shfl_down_sync(0xffffffffu, vm, o));
        }
        if (lane == 0) { sh_km[warp] = km; sh_vm[warp] = vm; }
        __syncthreads();
        if (warp == 0) {
            float kmax = (lane < 4) ? sh_km[lane] : 0.0f;
            float vmax = (lane < 4) ? sh_vm[lane] : 0.0f;
            kmax = fmaxf(kmax, __shfl_down_sync(0xffffffffu, kmax, 2));
            kmax = fmaxf(kmax, __shfl_down_sync(0xffffffffu, kmax, 1));
            vmax = fmaxf(vmax, __shfl_down_sync(0xffffffffu, vmax, 2));
            vmax = fmaxf(vmax, __shfl_down_sync(0xffffffffu, vmax, 1));
            if (lane == 0) {
                const float ksc = fmaxf(kmax * (1.0f / 7.0f), 1e-12f);
                const float vsc = fmaxf(vmax * (1.0f / 7.0f), 1e-12f);
                d_hot_sc[sc_base + sub]     = ksc;
                d_hot_sc[sc_base + 8 + sub] = vsc;
                sh_km[0] = 1.0f / ksc;
                sh_vm[0] = 1.0f / vsc;
            }
        }
        __syncthreads();
        const int qk0 = max(-7, min(7, __float2int_rn(k0 * sh_km[0]))) + 8;
        const int qk1 = max(-7, min(7, __float2int_rn(k1 * sh_km[0]))) + 8;
        const int qv0 = max(-7, min(7, __float2int_rn(v0 * sh_vm[0]))) + 8;
        const int qv1 = max(-7, min(7, __float2int_rn(v1 * sh_vm[0]))) + 8;
        uint8_t* k_dst = d_hot_kv + static_cast<size_t>(phys_slot) * 2048ULL + static_cast<size_t>(sub) * 128ULL;
        uint8_t* v_dst = d_hot_kv + static_cast<size_t>(phys_slot) * 2048ULL + 1024ULL + static_cast<size_t>(sub) * 128ULL;
        k_dst[tid] = static_cast<uint8_t>((qk0 & 0xF) | ((qk1 & 0xF) << 4));
        v_dst[tid] = static_cast<uint8_t>((qv0 & 0xF) | ((qv1 & 0xF) << 4));
    }
}

template <bool IS_K4V4>
static __global__ __launch_bounds__(512)
void nemo_batch_qsa_decode_cold8_split_kernel(
    const __half*  __restrict__ Q,
    const uint8_t* __restrict__ d_hot_kv,
    const float*   __restrict__ d_hot_sc,
    const int32_t* __restrict__ d_blk_to_slot,
    int blks_per_slot, int max_blocks,
    const int32_t* __restrict__ d_row_slot_ids,
    const int32_t* __restrict__ d_row_pos_ids,
    const int32_t* __restrict__ d_sparse_idx,
    int topk, int n_splits,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int B, int Hq, int max_slots, float scale
) {
    constexpr int D  = 256;
    constexpr int BK = 16;

    const int sp = static_cast<int>(blockIdx.x);
    const int r  = static_cast<int>(blockIdx.y);
    if (r >= B || sp >= n_splits) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int hq   = tid >> 5;
    const int lane = tid & 31;

    const int32_t slot = __ldg(d_row_slot_ids + r);
    if (slot < 0 || slot >= max_slots) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(r) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        return;
    }

    const int causal_len    = __ldg(d_row_pos_ids + r) + 1;
    const bool use_sparse   = (d_sparse_idx != nullptr) && (causal_len > topk);
    const int total_items   = use_sparse ? topk : causal_len;
    const int active_splits = min(n_splits, max(1, (total_items + 15) / 16));

    if (sp >= active_splits) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(r) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        return;
    }

    const int chunk = (total_items + active_splits - 1) / active_splits;
    const int beg   = sp * chunk;
    const int end   = min(beg + chunk, total_items);
    if (beg >= end) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(r) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        return;
    }

    float4 q_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 q_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    if (hq < Hq) {
        const __half* qptr = Q + (static_cast<size_t>(r) * Hq + hq) * D + lane * 8;
        q_lo = make_float4(__half2float(qptr[0]) * scale, __half2float(qptr[1]) * scale,
                           __half2float(qptr[2]) * scale, __half2float(qptr[3]) * scale);
        q_hi = make_float4(__half2float(qptr[4]) * scale, __half2float(qptr[5]) * scale,
                           __half2float(qptr[6]) * scale, __half2float(qptr[7]) * scale);
    }

    float4 o_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 o_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    __shared__ float   sh_K[BK][D];
    __shared__ float   sh_V[BK][D];
    __shared__ int32_t sh_slot[BK];
    __shared__ int32_t sh_sub[BK];

    const int32_t  req_base = slot * blks_per_slot;
    const int32_t* srow     = use_sparse ? (d_sparse_idx + static_cast<size_t>(r) * topk) : nullptr;
    const uint64_t pol      = ::optc::kernels::optc_l2_evict_first_policy();

    for (int base = beg; base < end; base += BK) {
        const int n_cur = min(BK, end - base);
        if (tid < BK) {
            int32_t pslot = -1;
            int32_t sub   = -1;
            if (tid < n_cur) {
                const int32_t pos = use_sparse ? __ldg(srow + base + tid) : (base + tid);
                if (pos >= 0 && pos < causal_len) {
                    const int32_t dir_idx = req_base + (pos >> 3);
                    if (dir_idx >= 0 && dir_idx < max_blocks) {
                        pslot = __ldg(d_blk_to_slot + dir_idx);
                        if (pslot >= 0) sub = pos & 7;
                    }
                }
            }
            sh_slot[tid] = pslot;
            sh_sub[tid]  = sub;
        }
        __syncthreads();

        const int k_j = hq;
        const int sub = sh_sub[k_j];
        if (sub >= 0) {
            const int32_t phys_slot = sh_slot[k_j];
            const size_t sc_base = static_cast<size_t>(phys_slot) * 16ULL;
            const float ksc = __ldg(d_hot_sc + sc_base + sub);
            const float vsc = __ldg(d_hot_sc + sc_base + 8 + sub);
            const int d0 = lane * 8;
            if constexpr (!IS_K4V4) {
                const uint8_t* blk_p = d_hot_kv + static_cast<size_t>(phys_slot) * 4096ULL;
                const uint2 kr = ::optc::kernels::ldg_stream_u2(reinterpret_cast<const uint2*>(blk_p + static_cast<size_t>(sub) * 256ULL + d0), pol);
                const uint2 vr = ::optc::kernels::ldg_stream_u2(reinterpret_cast<const uint2*>(blk_p + 2048ULL + static_cast<size_t>(sub) * 256ULL + d0), pol);
                const char4 k0 = *reinterpret_cast<const char4*>(&kr.x);
                const char4 k1 = *reinterpret_cast<const char4*>(&kr.y);
                const char4 v0 = *reinterpret_cast<const char4*>(&vr.x);
                const char4 v1 = *reinterpret_cast<const char4*>(&vr.y);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) = make_float4(k0.x * ksc, k0.y * ksc, k0.z * ksc, k0.w * ksc);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) = make_float4(k1.x * ksc, k1.y * ksc, k1.z * ksc, k1.w * ksc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) = make_float4(v0.x * vsc, v0.y * vsc, v0.z * vsc, v0.w * vsc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) = make_float4(v1.x * vsc, v1.y * vsc, v1.z * vsc, v1.w * vsc);
            } else {
                const int b0 = lane * 4;
                const uint8_t* blk_p = d_hot_kv + static_cast<size_t>(phys_slot) * 2048ULL;
                const uint32_t kw = ::optc::kernels::ldg_stream_u32(reinterpret_cast<const uint32_t*>(blk_p + static_cast<size_t>(sub) * 128ULL + b0), pol);
                const uint32_t vw = ::optc::kernels::ldg_stream_u32(reinterpret_cast<const uint32_t*>(blk_p + 1024ULL + static_cast<size_t>(sub) * 128ULL + b0), pol);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) = make_float4(
                    static_cast<float>(static_cast<int>((kw >> 0)  & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 4)  & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 8)  & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 12) & 0xFu) - 8) * ksc);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) = make_float4(
                    static_cast<float>(static_cast<int>((kw >> 16) & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 20) & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 24) & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 28) & 0xFu) - 8) * ksc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) = make_float4(
                    static_cast<float>(static_cast<int>((vw >> 0)  & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 4)  & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 8)  & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 12) & 0xFu) - 8) * vsc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) = make_float4(
                    static_cast<float>(static_cast<int>((vw >> 16) & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 20) & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 24) & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 28) & 0xFu) - 8) * vsc);
            }
        }
        __syncthreads();

        if (hq < Hq) {
            #pragma unroll
            for (int j = 0; j < BK; ++j) {
                if (j >= n_cur || sh_sub[j] < 0) continue;
                const float4 k_lo = *reinterpret_cast<const float4*>(&sh_K[j][lane * 8 + 0]);
                const float4 k_hi = *reinterpret_cast<const float4*>(&sh_K[j][lane * 8 + 4]);
                float dot = fmaf(q_lo.x, k_lo.x, fmaf(q_lo.y, k_lo.y, fmaf(q_lo.z, k_lo.z, q_lo.w * k_lo.w)));
                dot = fmaf(q_hi.x, k_hi.x, fmaf(q_hi.y, k_hi.y, fmaf(q_hi.z, k_hi.z, fmaf(q_hi.w, k_hi.w, dot))));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);

                const float m_new = fmaxf(m_i, dot);
                const float alpha = expf(m_i - m_new);
                const float w     = expf(dot - m_new);
                l_i = fmaf(l_i, alpha, w);
                m_i = m_new;

                const float4 v_lo = *reinterpret_cast<const float4*>(&sh_V[j][lane * 8 + 0]);
                const float4 v_hi = *reinterpret_cast<const float4*>(&sh_V[j][lane * 8 + 4]);
                o_lo.x = fmaf(o_lo.x, alpha, w * v_lo.x);
                o_lo.y = fmaf(o_lo.y, alpha, w * v_lo.y);
                o_lo.z = fmaf(o_lo.z, alpha, w * v_lo.z);
                o_lo.w = fmaf(o_lo.w, alpha, w * v_lo.w);
                o_hi.x = fmaf(o_hi.x, alpha, w * v_hi.x);
                o_hi.y = fmaf(o_hi.y, alpha, w * v_hi.y);
                o_hi.z = fmaf(o_hi.z, alpha, w * v_hi.z);
                o_hi.w = fmaf(o_hi.w, alpha, w * v_hi.w);
            }
        }
        if (base + BK < end) __syncthreads();
    }

    if (hq < Hq) {
        const size_t sp_idx = (static_cast<size_t>(r) * Hq + hq) * n_splits + sp;
        if (lane == 0) { part_m[sp_idx] = m_i; part_l[sp_idx] = l_i; }
        float* op = part_o + sp_idx * D + lane * 8;
        *reinterpret_cast<float4*>(op + 0) = o_lo;
        *reinterpret_cast<float4*>(op + 4) = o_hi;
    }
}

static __global__ __launch_bounds__(256, 2)
void nemo_batch_dsa_topk_select_strided_kernel(
    const float*   __restrict__ scores,
    const int32_t* __restrict__ d_row_slot_ids,
    const int32_t* __restrict__ d_row_pos_ids,
    int32_t*       __restrict__ topk_indices,
    int R_tile, int score_stride, int topk, int max_slots,
    int stride_s, const int32_t* __restrict__ d_stride_step
) {
    if (batch_stride_should_skip(stride_s, d_stride_step)) return;
    // Delegate to the exact radix top-k logic for non-skipped steps!
    const int r = static_cast<int>(blockIdx.x);
    if (r >= R_tile) return;
    const int32_t slot = __ldg(d_row_slot_ids + r);
    if (slot < 0 || slot >= max_slots) return;
    const int32_t pos_q = __ldg(d_row_pos_ids + r);
    const int causal_len = min(pos_q + 1, score_stride);
    if (causal_len <= topk) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t sh_h12[4096];
    __shared__ uint32_t sh_h10a[1024];
    __shared__ uint32_t sh_h10b[1024];
    __shared__ uint32_t sh_wsum[8];
    __shared__ uint32_t sh_meta[8];

    const float* srow = scores + static_cast<size_t>(r) * score_stride;
    int32_t* out_row  = topk_indices + static_cast<size_t>(r) * topk;

    auto f32_to_ord = [](float v) -> uint32_t {
        const uint32_t u = __float_as_uint(v);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    };

    for (int b = tid; b < 4096; b += 256) sh_h12[b] = 0u;
    for (int b = tid; b < 1024; b += 256) { sh_h10a[b] = 0u; sh_h10b[b] = 0u; }
    __syncthreads();

    for (int j = tid; j < causal_len; j += 256) {
        const uint32_t key = f32_to_ord(__ldg(srow + j));
        atomicAdd(&sh_h12[key >> 20], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        uint32_t p12 = 0u;
        for (int b = 4095; b >= 0; --b) {
            const int c = static_cast<int>(sh_h12[b]);
            if (acc + c >= topk) { p12 = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        sh_meta[0] = p12;
        sh_meta[1] = static_cast<uint32_t>(topk - acc);
    }
    __syncthreads();
    const uint32_t p12 = sh_meta[0];

    for (int j = tid; j < causal_len; j += 256) {
        const uint32_t key = f32_to_ord(__ldg(srow + j));
        if ((key >> 20) == p12) {
            atomicAdd(&sh_h10a[(key >> 10) & 0x3FFu], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int rem = static_cast<int>(sh_meta[1]);
        int acc = 0;
        uint32_t p10a = 0u;
        for (int b = 1023; b >= 0; --b) {
            const int c = static_cast<int>(sh_h10a[b]);
            if (acc + c >= rem) { p10a = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        sh_meta[2] = p10a;
        sh_meta[3] = static_cast<uint32_t>(rem - acc);
    }
    __syncthreads();
    const uint32_t p22 = (p12 << 10) | sh_meta[2];

    for (int j = tid; j < causal_len; j += 256) {
        const uint32_t key = f32_to_ord(__ldg(srow + j));
        if ((key >> 10) == p22) {
            atomicAdd(&sh_h10b[key & 0x3FFu], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int rem = static_cast<int>(sh_meta[3]);
        int acc = 0;
        uint32_t p10b = 0u;
        for (int b = 1023; b >= 0; --b) {
            const int c = static_cast<int>(sh_h10b[b]);
            if (acc + c >= rem) { p10b = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        sh_meta[4] = (p22 << 10) | p10b;
        sh_meta[5] = 0u;
    }
    __syncthreads();
    const uint32_t thresh = sh_meta[4];

    for (int base = 0; base < causal_len; base += 256) {
        const int j = base + tid;
        const bool gt = (j < causal_len) && (f32_to_ord(__ldg(srow + j)) > thresh);
        const uint32_t m = __ballot_sync(0xffffffffu, gt);
        const int lc = __popc(m & ((1u << lane) - 1u));
        if (lane == 0) sh_wsum[warp] = static_cast<uint32_t>(__popc(m));
        __syncthreads();
        int boff = 0;
        for (int w = 0; w < warp; ++w) boff += static_cast<int>(sh_wsum[w]);
        const int cur = static_cast<int>(sh_meta[5]);
        if (gt) {
            const int pos = cur + boff + lc;
            if (pos < topk) out_row[pos] = j;
        }
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += static_cast<int>(sh_wsum[w]);
            sh_meta[5] = static_cast<uint32_t>(min(topk, cur + tot));
        }
        __syncthreads();
    }

    if (static_cast<int>(sh_meta[5]) < topk) {
        for (int base = 0; base < causal_len; base += 256) {
            if (static_cast<int>(sh_meta[5]) >= topk) break;
            const int j = base + tid;
            const bool eq = (j < causal_len) && (f32_to_ord(__ldg(srow + j)) == thresh);
            const uint32_t m = __ballot_sync(0xffffffffu, eq);
            const int lc = __popc(m & ((1u << lane) - 1u));
            if (lane == 0) sh_wsum[warp] = static_cast<uint32_t>(__popc(m));
            __syncthreads();
            int boff = 0;
            for (int w = 0; w < warp; ++w) boff += static_cast<int>(sh_wsum[w]);
            const int cur = static_cast<int>(sh_meta[5]);
            if (eq) {
                const int pos = cur + boff + lc;
                if (pos < topk) out_row[pos] = j;
            }
            __syncthreads();
            if (tid == 0) {
                int tot = 0;
                for (int w = 0; w < 8; ++w) tot += static_cast<int>(sh_wsum[w]);
                sh_meta[5] = static_cast<uint32_t>(min(topk, cur + tot));
            }
            __syncthreads();
        }
    }
}

} // anonymous namespace

void launch_nemo_batch_stride_record_prev_pos(
    const int32_t* d_row_slot_ids,
    const int32_t* d_row_pos_ids,
    const int32_t* d_stride_step,
    int32_t*       d_slot_prev_pos,
    int B, int max_slots, int stride_s,
    cudaStream_t stream
) {
    if (B <= 0 || stride_s <= 1 || d_slot_prev_pos == nullptr) return;
    nemo_batch_stride_record_prev_pos_kernel<<<(B + 63) / 64, 64, 0, stream>>>(
        d_row_slot_ids, d_row_pos_ids, d_stride_step, d_slot_prev_pos, B, max_slots, stride_s);
}

void launch_nemo_batch_stride_advance(
    int32_t*       d_stride_step,
    const int32_t* d_row_slot_ids,
    const int32_t* d_row_pos_ids,
    int B, int max_slots, int topk,
    cudaStream_t stream
) {
    if (B <= 0 || d_stride_step == nullptr) return;
    nemo_batch_stride_advance_kernel<<<1, 32, 0, stream>>>(
        d_stride_step, d_row_slot_ids, d_row_pos_ids, B, max_slots, topk);
}

void launch_nemo_batch_stride_patch_self_tokens(
    int32_t*       d_topk,
    const int32_t* d_row_slot_ids,
    const int32_t* d_row_pos_ids,
    const int32_t* d_stride_step,
    const int32_t* d_slot_prev_pos,
    int B, int max_slots, int topk, int stride_s, bool force_patch,
    cudaStream_t stream
) {
    if (B <= 0 || topk <= 0) return;
    if (!force_patch && stride_s <= 1) return;
    nemo_batch_stride_patch_self_tokens_kernel<<<B, 256, 0, stream>>>(
        d_topk, d_row_slot_ids, d_row_pos_ids, d_stride_step, d_slot_prev_pos,
        B, max_slots, topk, stride_s, force_patch);
}

void launch_nemo_batch_dsa_score_fp8_strided(
    const __half*              q_idx,
    const __half*              w_idx,
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_slot_ids,
    const int32_t*             d_row_pos_ids,
    float*                     scores,
    int R_tile, int max_kv_len, int score_stride,
    int   topk, float weight_scale,
    int   stride_s, const int32_t* d_stride_step,
    cudaStream_t stream
) {
    if (R_tile <= 0 || max_kv_len <= 0 || score_stride <= 0) return;
    if (stride_s <= 1 || d_stride_step == nullptr) {
        launch_nemo_batch_dsa_score_fp8(
            q_idx, w_idx, kv_desc, qsa_layer_idx, d_row_slot_ids, d_row_pos_ids,
            scores, R_tile, max_kv_len, score_stride, topk, weight_scale, stream);
        return;
    }
    const int eff_kv  = (max_kv_len < score_stride) ? max_kv_len : score_stride;
    const int k_tiles = (eff_kv + 127) / 128;
    int k_blocks      = (512 + R_tile - 1) / R_tile;
    if (k_blocks > 170)     k_blocks = 170;
    if (k_blocks > k_tiles) k_blocks = k_tiles;
    if (k_blocks < 1)       k_blocks = 1;
    nemo_batch_dsa_score_fp8_strided_kernel<<<dim3(k_blocks, R_tile), 256, 0, stream>>>(
        q_idx, w_idx, to_kb(kv_desc), qsa_layer_idx,
        d_row_slot_ids, d_row_pos_ids, scores,
        R_tile, score_stride, topk, weight_scale, stride_s, d_stride_step);
}

void launch_nemo_batch_dsa_topk_select_strided(
    const float*   scores,
    const int32_t* d_row_slot_ids,
    const int32_t* d_row_pos_ids,
    int32_t*       topk_indices,
    int R_tile, int score_stride,
    int topk, int max_slots,
    int stride_s, const int32_t* d_stride_step,
    cudaStream_t stream
) {
    if (R_tile <= 0 || score_stride <= 0 || topk <= 0) return;
    if (stride_s <= 1 || d_stride_step == nullptr) {
        launch_nemo_batch_dsa_topk_select(
            scores, d_row_slot_ids, d_row_pos_ids, topk_indices,
            R_tile, score_stride, topk, max_slots, stream);
        return;
    }
    nemo_batch_dsa_topk_select_strided_kernel<<<R_tile, 256, 0, stream>>>(
        scores, d_row_slot_ids, d_row_pos_ids, topk_indices,
        R_tile, score_stride, topk, max_slots, stride_s, d_stride_step);
}

void launch_nemo_batch_dsa_score_resident_fp8(
    const __half*              q_idx,
    const __half*              w_idx,
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_slot_ids,
    const int32_t*             d_row_pos_ids,
    const int32_t*             d_blk_to_slot,
    int                        blks_per_slot,
    int                        max_blocks,
    float*                     scores,
    int R_tile, int max_kv_len, int score_stride,
    int topk, float weight_scale,
    int stride_s, const int32_t* d_stride_step,
    cudaStream_t stream
) {
    if (R_tile <= 0 || max_kv_len <= 0 || score_stride <= 0) return;
    const int eff_kv  = (max_kv_len < score_stride) ? max_kv_len : score_stride;
    const int k_tiles = (eff_kv + 255) / 256;
    int k_blocks      = (512 + R_tile - 1) / R_tile;
    if (k_blocks > 170)     k_blocks = 170;
    if (k_blocks > k_tiles) k_blocks = k_tiles;
    if (k_blocks < 1)       k_blocks = 1;
    nemo_batch_dsa_score_resident_fp8_kernel<<<dim3(k_blocks, R_tile), 256, 0, stream>>>(
        q_idx, w_idx, to_kb(kv_desc), qsa_layer_idx,
        d_row_slot_ids, d_row_pos_ids, d_blk_to_slot, blks_per_slot, max_blocks,
        scores, R_tile, score_stride, topk, weight_scale, stride_s, d_stride_step);
}

void launch_nemo_batch_qsa_kv_scatter_cold8(
    const __half*  K_in,
    const __half*  V_in,
    uint8_t*       d_hot_kv,
    float*         d_hot_sc,
    const int32_t* d_scatter_phys_blk,
    const int32_t* d_row_slot_ids,
    const int32_t* d_row_pos_ids,
    int R_total, int max_slots, bool is_k4v4,
    cudaStream_t stream
) {
    if (R_total <= 0) return;
    if (is_k4v4) {
        nemo_batch_qsa_kv_scatter_cold8_kernel<true><<<R_total, 128, 0, stream>>>(
            K_in, V_in, d_hot_kv, d_hot_sc, d_scatter_phys_blk, d_row_slot_ids, d_row_pos_ids, R_total, max_slots);
    } else {
        nemo_batch_qsa_kv_scatter_cold8_kernel<false><<<R_total, 256, 0, stream>>>(
            K_in, V_in, d_hot_kv, d_hot_sc, d_scatter_phys_blk, d_row_slot_ids, d_row_pos_ids, R_total, max_slots);
    }
}

void launch_nemo_batch_qsa_decode_cold8(
    const __half*  Q,
    const uint8_t* d_hot_kv,
    const float*   d_hot_sc,
    const int32_t* d_blk_to_slot,
    int            blks_per_slot,
    int            max_blocks,
    const int32_t* d_row_slot_ids,
    const int32_t* d_row_pos_ids,
    const int32_t* d_sparse_idx,
    int            topk,
    void*          scratch,
    __half*        out,
    int B, int Hq, int n_splits, int max_slots, bool is_k4v4,
    float scale,
    cudaStream_t stream
) {
    if (B <= 0 || Hq <= 0 || Hq > 16) return;
    int eff_splits = (n_splits <= 0) ? nemo_batch_qsa_decode_splits(B) : n_splits;
    if (eff_splits < 1)   eff_splits = 1;
    if (eff_splits > 256) eff_splits = 256;

    const size_t ml_elems = static_cast<size_t>(B) * static_cast<size_t>(Hq) * static_cast<size_t>(eff_splits);
    float* part_m = reinterpret_cast<float*>(scratch);
    float* part_l = part_m + ml_elems;
    float* part_o = part_l + ml_elems;

    dim3 g_sp(eff_splits, B);
    if (is_k4v4) {
        nemo_batch_qsa_decode_cold8_split_kernel<true><<<g_sp, 512, 0, stream>>>(
            Q, d_hot_kv, d_hot_sc, d_blk_to_slot, blks_per_slot, max_blocks,
            d_row_slot_ids, d_row_pos_ids, d_sparse_idx, topk, eff_splits,
            part_m, part_l, part_o, B, Hq, max_slots, scale);
    } else {
        nemo_batch_qsa_decode_cold8_split_kernel<false><<<g_sp, 512, 0, stream>>>(
            Q, d_hot_kv, d_hot_sc, d_blk_to_slot, blks_per_slot, max_blocks,
            d_row_slot_ids, d_row_pos_ids, d_sparse_idx, topk, eff_splits,
            part_m, part_l, part_o, B, Hq, max_slots, scale);
    }

    dim3 g_cb(Hq * 4, B);
    kb::nemo_batch_qsa_decode_combine_kernel<<<g_cb, 256, 0, stream>>>(
        part_m, part_l, part_o, d_row_slot_ids, d_row_pos_ids,
        (d_sparse_idx != nullptr) ? 1 : 0, topk,
        out, B, Hq, eff_splits, max_slots);
}

} // namespace optc::nemo_batch
