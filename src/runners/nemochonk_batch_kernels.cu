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

#include <cstddef>
#include <type_traits>

namespace optc::nemo_batch {

namespace kb = ::optc::kernels::nemo_batch;

// ============================================================================
// Compile-Time ABI & Layout Parity Checks
// ============================================================================
static_assert(kNemoBatchMaxSlots                 == kb::kNemoBatchMaxSlots);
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
    cudaStream_t stream
) {
    const int d_tot = d_q + d_k + d_v;
    if (n_seqs <= 0 || d_tot <= 0) return;
    dim3 grid((d_tot + 127) / 128, n_seqs);
    kb::nemo_batch_gdp_conv1d_silu_varlen_kernel<<<grid, 128, 0, stream>>>(
        q_raw, k_raw, v_raw, conv_w, conv_bias, to_kb(slab), gdp_layer_idx,
        d_seq_slot_ids, d_seq_row_offsets, d_seq_row_lens,
        q_out, k_out, v_out, n_seqs, d_q, d_k, d_v);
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
    kb::nemo_batch_gdp_decode_fused_kernel<<<grid, 256, 0, stream>>>(
        q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
        A_log, dt_bias, o_norm_w, to_kb(slab), gdp_layer_idx,
        d_row_slot_ids, out, B, H, rms_norm_eps,
        has_decay_lower_bound, decay_lower_bound);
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
    cudaStream_t stream
) {
    if (n_seqs <= 0 || H <= 0) return;
    dim3 grid(H, n_seqs);
    kb::nemo_batch_gdp_varlen_kernel<<<grid, 256, 0, stream>>>(
        q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
        A_log, dt_bias, o_norm_w, to_kb(slab), gdp_layer_idx,
        d_seq_slot_ids, d_seq_row_offsets, d_seq_row_lens,
        out, n_seqs, H, rms_norm_eps,
        has_decay_lower_bound, decay_lower_bound);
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

} // namespace optc::nemo_batch
