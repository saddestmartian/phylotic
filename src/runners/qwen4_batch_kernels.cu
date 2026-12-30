// Qwen4 Continuous Batching (`c=2..64`) Kernel TU
// (`src/runners/qwen4_batch_kernels.cu`, sm_120a, -rdc=false)
//
// Owns ONLY `kernels/qwen4_batch_kernels.cuh` (100% disjoint from `qwen4_backend.cu`
// -> zero LNK2005 duplicate symbols, 0 B spills/stack/lmem, 0 `[R+UR]` SASS).
// Implements all 18 batched launchers + Split-KV scratch helper in `namespace optc::q4_batch`
// and enforces compile-time ABI parity with `optc::PagedKvDeviceView` and kernel descriptors.

#include "qwen4_batch_launchers.hpp"
#include "optc/paged_kv_pool.hpp"
#include "qwen4_batch_kernels.cuh"

#include <cstddef>
#include <type_traits>

namespace optc::q4_batch {

namespace kb = ::optc::kernels::q4_batch;

// ============================================================================
// Compile-Time ABI & Layout Parity Checks
// ============================================================================
static_assert(kQwen4BatchMaxSlots           == kb::kQwen4BatchMaxSlots);
static_assert(kQwen4BatchMaxSubTensors      == kb::kQwen4BatchMaxSubTensors);
static_assert(kQwen4BatchMaxTokBudget       == kb::kQwen4BatchMaxTokBudget);
static_assert(kQwen4BatchKvPageTokens       == kb::kQwen4BatchKvPageTokens);
static_assert(kQwen4BatchIdxBlockTokens     == kb::kQwen4BatchIdxBlockTokens);
static_assert(kQwen4BatchIdxBlocksPerPage   == kb::kQwen4BatchIdxBlocksPerPage);
static_assert(kQwen4BatchIdxBudgetBlocks    == kb::kQwen4BatchIdxBudgetBlocks);
static_assert(kQwen4BatchIdxScoreTileRows   == kb::kQwen4BatchIdxScoreTileRows);
static_assert(kQwen4BatchGraphPenEntriesCap == kb::kQwen4BatchGraphPenEntriesCap);
static_assert(kQwen4BatchSamplerStage1Blks  == kb::kQwen4BatchSamplerStage1Blks);
static_assert(kQwen4BatchSamplerMaxTopK     == kb::kQwen4BatchSamplerMaxTopK);
static_assert(kQwen4BatchNumBuckets         == kb::kQwen4BatchNumBuckets);
static_assert(kQwen4BatchMaxSlots           == ::optc::kPagedKvMaxSlots);
static_assert(kQwen4BatchMaxSubTensors      == ::optc::kPagedKvMaxSubTensors);

static_assert(static_cast<int>(QWEN4_KV_BF16) == static_cast<int>(kb::QWEN4_KV_BF16));
static_assert(static_cast<int>(QWEN4_KV_K8V8) == static_cast<int>(kb::QWEN4_KV_K8V8));
static_assert(static_cast<int>(QWEN4_KV_K4V4) == static_cast<int>(kb::QWEN4_KV_K4V4));

// Exact ABI parity: `Qwen4BatchQsaKvDesc` <-> `optc::PagedKvDeviceView`
static_assert(std::is_standard_layout_v<Qwen4BatchQsaKvDesc>);
static_assert(std::is_standard_layout_v<::optc::PagedKvDeviceView>);
static_assert(sizeof(Qwen4BatchQsaKvDesc)  == sizeof(::optc::PagedKvDeviceView));
static_assert(alignof(Qwen4BatchQsaKvDesc) == alignof(::optc::PagedKvDeviceView));
static_assert(offsetof(Qwen4BatchQsaKvDesc, pool_base)          == offsetof(::optc::PagedKvDeviceView, pool_base));
static_assert(offsetof(Qwen4BatchQsaKvDesc, d_block_tables)     == offsetof(::optc::PagedKvDeviceView, d_block_tables));
static_assert(offsetof(Qwen4BatchQsaKvDesc, bt_stride)          == offsetof(::optc::PagedKvDeviceView, bt_stride));
static_assert(offsetof(Qwen4BatchQsaKvDesc, max_slots)          == offsetof(::optc::PagedKvDeviceView, max_slots));
static_assert(offsetof(Qwen4BatchQsaKvDesc, num_layers)         == offsetof(::optc::PagedKvDeviceView, num_layers));
static_assert(offsetof(Qwen4BatchQsaKvDesc, page_tokens)        == offsetof(::optc::PagedKvDeviceView, page_tokens));
static_assert(offsetof(Qwen4BatchQsaKvDesc, num_sub_tensors)    == offsetof(::optc::PagedKvDeviceView, num_sub_tensors));
static_assert(offsetof(Qwen4BatchQsaKvDesc, page_stride_bytes)  == offsetof(::optc::PagedKvDeviceView, page_stride_bytes));
static_assert(offsetof(Qwen4BatchQsaKvDesc, layer_stride_bytes) == offsetof(::optc::PagedKvDeviceView, layer_stride_bytes));
static_assert(offsetof(Qwen4BatchQsaKvDesc, sub_offsets)        == offsetof(::optc::PagedKvDeviceView, sub_offsets));
static_assert(offsetof(Qwen4BatchQsaKvDesc, sub_bytes)          == offsetof(::optc::PagedKvDeviceView, sub_bytes));

// Exact ABI parity: `optc::q4_batch::*` <-> `optc::kernels::q4_batch::*`
static_assert(std::is_standard_layout_v<kb::Qwen4BatchQsaKvDesc>);
static_assert(sizeof(Qwen4BatchQsaKvDesc)  == sizeof(kb::Qwen4BatchQsaKvDesc));
static_assert(alignof(Qwen4BatchQsaKvDesc) == alignof(kb::Qwen4BatchQsaKvDesc));
static_assert(offsetof(Qwen4BatchQsaKvDesc, pool_base)          == offsetof(kb::Qwen4BatchQsaKvDesc, pool_base));
static_assert(offsetof(Qwen4BatchQsaKvDesc, d_block_tables)     == offsetof(kb::Qwen4BatchQsaKvDesc, d_block_tables));
static_assert(offsetof(Qwen4BatchQsaKvDesc, bt_stride)          == offsetof(kb::Qwen4BatchQsaKvDesc, bt_stride));
static_assert(offsetof(Qwen4BatchQsaKvDesc, max_slots)          == offsetof(kb::Qwen4BatchQsaKvDesc, max_slots));
static_assert(offsetof(Qwen4BatchQsaKvDesc, num_layers)         == offsetof(kb::Qwen4BatchQsaKvDesc, num_layers));
static_assert(offsetof(Qwen4BatchQsaKvDesc, page_tokens)        == offsetof(kb::Qwen4BatchQsaKvDesc, page_tokens));
static_assert(offsetof(Qwen4BatchQsaKvDesc, num_sub_tensors)    == offsetof(kb::Qwen4BatchQsaKvDesc, num_sub_tensors));
static_assert(offsetof(Qwen4BatchQsaKvDesc, page_stride_bytes)  == offsetof(kb::Qwen4BatchQsaKvDesc, page_stride_bytes));
static_assert(offsetof(Qwen4BatchQsaKvDesc, layer_stride_bytes) == offsetof(kb::Qwen4BatchQsaKvDesc, layer_stride_bytes));
static_assert(offsetof(Qwen4BatchQsaKvDesc, sub_offsets)        == offsetof(kb::Qwen4BatchQsaKvDesc, sub_offsets));
static_assert(offsetof(Qwen4BatchQsaKvDesc, sub_bytes)          == offsetof(kb::Qwen4BatchQsaKvDesc, sub_bytes));

static_assert(std::is_standard_layout_v<Qwen4BatchStateSlabDesc>);
static_assert(std::is_standard_layout_v<kb::Qwen4BatchStateSlabDesc>);
static_assert(sizeof(Qwen4BatchStateSlabDesc)  == sizeof(kb::Qwen4BatchStateSlabDesc));
static_assert(alignof(Qwen4BatchStateSlabDesc) == alignof(kb::Qwen4BatchStateSlabDesc));
static_assert(offsetof(Qwen4BatchStateSlabDesc, d_slot_ptrs)           == offsetof(kb::Qwen4BatchStateSlabDesc, d_slot_ptrs));
static_assert(offsetof(Qwen4BatchStateSlabDesc, off_gdn_S)             == offsetof(kb::Qwen4BatchStateSlabDesc, off_gdn_S));
static_assert(offsetof(Qwen4BatchStateSlabDesc, gdn_s_layer_bytes)     == offsetof(kb::Qwen4BatchStateSlabDesc, gdn_s_layer_bytes));
static_assert(offsetof(Qwen4BatchStateSlabDesc, off_gdn_conv)          == offsetof(kb::Qwen4BatchStateSlabDesc, off_gdn_conv));
static_assert(offsetof(Qwen4BatchStateSlabDesc, gdn_conv_layer_bytes)  == offsetof(kb::Qwen4BatchStateSlabDesc, gdn_conv_layer_bytes));
static_assert(offsetof(Qwen4BatchStateSlabDesc, off_ple_conv)          == offsetof(kb::Qwen4BatchStateSlabDesc, off_ple_conv));
static_assert(offsetof(Qwen4BatchStateSlabDesc, off_idx_k_raw)         == offsetof(kb::Qwen4BatchStateSlabDesc, off_idx_k_raw));
static_assert(offsetof(Qwen4BatchStateSlabDesc, idx_k_raw_layer_bytes) == offsetof(kb::Qwen4BatchStateSlabDesc, idx_k_raw_layer_bytes));
static_assert(offsetof(Qwen4BatchStateSlabDesc, n_gdn_layers)          == offsetof(kb::Qwen4BatchStateSlabDesc, n_gdn_layers));
static_assert(offsetof(Qwen4BatchStateSlabDesc, n_qsa_layers)          == offsetof(kb::Qwen4BatchStateSlabDesc, n_qsa_layers));
static_assert(offsetof(Qwen4BatchStateSlabDesc, max_slots)             == offsetof(kb::Qwen4BatchStateSlabDesc, max_slots));
static_assert(offsetof(Qwen4BatchStateSlabDesc, gdn_s_fp16)            == offsetof(kb::Qwen4BatchStateSlabDesc, gdn_s_fp16));

static_assert(std::is_standard_layout_v<Qwen4BatchSampleParamsDevice>);
static_assert(std::is_standard_layout_v<kb::Qwen4BatchSampleParamsDevice>);
static_assert(sizeof(Qwen4BatchSampleParamsDevice)  == sizeof(kb::Qwen4BatchSampleParamsDevice));
static_assert(alignof(Qwen4BatchSampleParamsDevice) == alignof(kb::Qwen4BatchSampleParamsDevice));
static_assert(offsetof(Qwen4BatchSampleParamsDevice, temperature)        == offsetof(kb::Qwen4BatchSampleParamsDevice, temperature));
static_assert(offsetof(Qwen4BatchSampleParamsDevice, top_p)              == offsetof(kb::Qwen4BatchSampleParamsDevice, top_p));
static_assert(offsetof(Qwen4BatchSampleParamsDevice, min_p)              == offsetof(kb::Qwen4BatchSampleParamsDevice, min_p));
static_assert(offsetof(Qwen4BatchSampleParamsDevice, presence_penalty)   == offsetof(kb::Qwen4BatchSampleParamsDevice, presence_penalty));
static_assert(offsetof(Qwen4BatchSampleParamsDevice, frequency_penalty)  == offsetof(kb::Qwen4BatchSampleParamsDevice, frequency_penalty));
static_assert(offsetof(Qwen4BatchSampleParamsDevice, repetition_penalty) == offsetof(kb::Qwen4BatchSampleParamsDevice, repetition_penalty));
static_assert(offsetof(Qwen4BatchSampleParamsDevice, top_k)              == offsetof(kb::Qwen4BatchSampleParamsDevice, top_k));
static_assert(offsetof(Qwen4BatchSampleParamsDevice, pos)                == offsetof(kb::Qwen4BatchSampleParamsDevice, pos));
static_assert(offsetof(Qwen4BatchSampleParamsDevice, seed)               == offsetof(kb::Qwen4BatchSampleParamsDevice, seed));

static_assert(std::is_standard_layout_v<Qwen4SparsePenaltyEntry>);
static_assert(std::is_standard_layout_v<kb::Qwen4SparsePenaltyEntry>);
static_assert(sizeof(Qwen4SparsePenaltyEntry)  == sizeof(kb::Qwen4SparsePenaltyEntry));
static_assert(alignof(Qwen4SparsePenaltyEntry) == alignof(kb::Qwen4SparsePenaltyEntry));
static_assert(offsetof(Qwen4SparsePenaltyEntry, token_id) == offsetof(kb::Qwen4SparsePenaltyEntry, token_id));
static_assert(offsetof(Qwen4SparsePenaltyEntry, count)    == offsetof(kb::Qwen4SparsePenaltyEntry, count));

static_assert(std::is_standard_layout_v<Qwen4BatchSparsePenalties>);
static_assert(std::is_standard_layout_v<kb::Qwen4BatchSparsePenalties>);
static_assert(sizeof(Qwen4BatchSparsePenalties)  == sizeof(kb::Qwen4BatchSparsePenalties));
static_assert(alignof(Qwen4BatchSparsePenalties) == alignof(kb::Qwen4BatchSparsePenalties));
static_assert(offsetof(Qwen4BatchSparsePenalties, entries)     == offsetof(kb::Qwen4BatchSparsePenalties, entries));
static_assert(offsetof(Qwen4BatchSparsePenalties, row_offsets) == offsetof(kb::Qwen4BatchSparsePenalties, row_offsets));
static_assert(offsetof(Qwen4BatchSparsePenalties, use_pen)     == offsetof(kb::Qwen4BatchSparsePenalties, use_pen));

static_assert(std::is_standard_layout_v<Qwen4SoloQsaLayerSrc>);
static_assert(std::is_standard_layout_v<kb::Qwen4SoloQsaLayerSrc>);
static_assert(sizeof(Qwen4SoloQsaLayerSrc)  == sizeof(kb::Qwen4SoloQsaLayerSrc));
static_assert(alignof(Qwen4SoloQsaLayerSrc) == alignof(kb::Qwen4SoloQsaLayerSrc));
static_assert(offsetof(Qwen4SoloQsaLayerSrc, kv_a)         == offsetof(kb::Qwen4SoloQsaLayerSrc, kv_a));
static_assert(offsetof(Qwen4SoloQsaLayerSrc, kv_b)         == offsetof(kb::Qwen4SoloQsaLayerSrc, kv_b));
static_assert(offsetof(Qwen4SoloQsaLayerSrc, idx_k_i8)     == offsetof(kb::Qwen4SoloQsaLayerSrc, idx_k_i8));
static_assert(offsetof(Qwen4SoloQsaLayerSrc, idx_k_sc)     == offsetof(kb::Qwen4SoloQsaLayerSrc, idx_k_sc));
static_assert(offsetof(Qwen4SoloQsaLayerSrc, idx_k_raw)    == offsetof(kb::Qwen4SoloQsaLayerSrc, idx_k_raw));
static_assert(offsetof(Qwen4SoloQsaLayerSrc, k4_k_tail)    == offsetof(kb::Qwen4SoloQsaLayerSrc, k4_k_tail));
static_assert(offsetof(Qwen4SoloQsaLayerSrc, k4_v_tail)    == offsetof(kb::Qwen4SoloQsaLayerSrc, k4_v_tail));
static_assert(offsetof(Qwen4SoloQsaLayerSrc, k4_tail_pids) == offsetof(kb::Qwen4SoloQsaLayerSrc, k4_tail_pids));

static_assert(std::is_standard_layout_v<Qwen4BatchColdKvDesc>);
static_assert(std::is_standard_layout_v<kb::Qwen4BatchColdKvDesc>);
static_assert(sizeof(Qwen4BatchColdKvDesc)  == sizeof(kb::Qwen4BatchColdKvDesc));
static_assert(alignof(Qwen4BatchColdKvDesc) == alignof(kb::Qwen4BatchColdKvDesc));
static_assert(offsetof(Qwen4BatchColdKvDesc, d_hot_kv)      == offsetof(kb::Qwen4BatchColdKvDesc, d_hot_kv));
static_assert(offsetof(Qwen4BatchColdKvDesc, d_hot_sc)      == offsetof(kb::Qwen4BatchColdKvDesc, d_hot_sc));
static_assert(offsetof(Qwen4BatchColdKvDesc, d_host_kv_uva) == offsetof(kb::Qwen4BatchColdKvDesc, d_host_kv_uva));
static_assert(offsetof(Qwen4BatchColdKvDesc, d_host_sc_uva) == offsetof(kb::Qwen4BatchColdKvDesc, d_host_sc_uva));
static_assert(offsetof(Qwen4BatchColdKvDesc, d_blk_to_slot) == offsetof(kb::Qwen4BatchColdKvDesc, d_blk_to_slot));
static_assert(offsetof(Qwen4BatchColdKvDesc, hot_cap)       == offsetof(kb::Qwen4BatchColdKvDesc, hot_cap));
static_assert(offsetof(Qwen4BatchColdKvDesc, max_blocks)    == offsetof(kb::Qwen4BatchColdKvDesc, max_blocks));
static_assert(offsetof(Qwen4BatchColdKvDesc, Hkv)           == offsetof(kb::Qwen4BatchColdKvDesc, Hkv));
static_assert(offsetof(Qwen4BatchColdKvDesc, kv_mode)       == offsetof(kb::Qwen4BatchColdKvDesc, kv_mode));

namespace {

inline kb::Qwen4BatchQsaKvDesc to_kb(const Qwen4BatchQsaKvDesc& d) noexcept {
    kb::Qwen4BatchQsaKvDesc out{};
    out.pool_base          = d.pool_base;
    out.d_block_tables     = d.d_block_tables;
    out.bt_stride          = d.bt_stride;
    out.max_slots          = d.max_slots;
    out.num_layers         = d.num_layers;
    out.page_tokens        = d.page_tokens;
    out.num_sub_tensors    = d.num_sub_tensors;
    out.page_stride_bytes  = d.page_stride_bytes;
    out.layer_stride_bytes = d.layer_stride_bytes;
    for (int i = 0; i < kQwen4BatchMaxSubTensors; ++i) {
        out.sub_offsets[i] = d.sub_offsets[i];
        out.sub_bytes[i]   = d.sub_bytes[i];
    }
    return out;
}

inline kb::Qwen4BatchStateSlabDesc to_kb(const Qwen4BatchStateSlabDesc& s) noexcept {
    kb::Qwen4BatchStateSlabDesc out{};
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
    out.gdn_s_fp16            = s.gdn_s_fp16;
    return out;
}

inline kb::Qwen4BatchSparsePenalties to_kb(const Qwen4BatchSparsePenalties& p) noexcept {
    kb::Qwen4BatchSparsePenalties out{};
    out.entries     = reinterpret_cast<const kb::Qwen4SparsePenaltyEntry*>(p.entries);
    out.row_offsets = p.row_offsets;
    out.use_pen     = p.use_pen;
    return out;
}

inline kb::Qwen4BatchColdKvDesc to_kb(const Qwen4BatchColdKvDesc& c) noexcept {
    kb::Qwen4BatchColdKvDesc out{};
    out.d_hot_kv      = c.d_hot_kv;
    out.d_hot_sc      = c.d_hot_sc;
    out.d_host_kv_uva = c.d_host_kv_uva;
    out.d_host_sc_uva = c.d_host_sc_uva;
    out.d_blk_to_slot = c.d_blk_to_slot;
    out.hot_cap       = c.hot_cap;
    out.max_blocks    = c.max_blocks;
    out.Hkv           = c.Hkv;
    out.kv_mode       = static_cast<kb::Qwen4BatchKvMode>(c.kv_mode);
    return out;
}

} // namespace

// ============================================================================
// Group A — Batched Layer-1 PLE Dilated Conv1d (Kernels 1 & 2)
// ============================================================================

void launch_qwen4_batch_ple_dilated_conv_decode(
    const __nv_bfloat16*           gv_raw,
    const __nv_bfloat16*           gv_norm,
    const Qwen4BatchStateSlabDesc& slab,
    const __nv_bfloat16*           conv_w,
    __nv_bfloat16*                 X_hc4,
    const int32_t*                 d_row_to_slot,
    int B, int C, int dilation,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_ple_dilated_conv_decode(
        gv_raw, gv_norm, to_kb(slab), conv_w, X_hc4, d_row_to_slot, B, C, dilation, stream);
}

void launch_qwen4_batch_ple_dilated_conv_varlen(
    const __nv_bfloat16*           gv_raw,
    const __nv_bfloat16*           gv_norm,
    const Qwen4BatchStateSlabDesc& slab,
    const __nv_bfloat16*           conv_w,
    __nv_bfloat16*                 X_hc4,
    const int32_t*                 d_seq_slot_id,
    const int32_t*                 d_seq_row_start,
    int n_seqs, int C, int dilation,
    cudaStream_t stream,
    bool spec_read_only,
    __nv_bfloat16* d_ple_conv_in_cache
) {
    kb::launch_qwen4_batch_ple_dilated_conv_varlen(
        gv_raw, gv_norm, to_kb(slab), conv_w, X_hc4,
        d_seq_slot_id, d_seq_row_start, n_seqs, C, dilation, stream,
        spec_read_only, d_ple_conv_in_cache);
}

void launch_qwen4_batch_ple_spec_commit(
    const __nv_bfloat16*           d_ple_conv_in_cache,
    const Qwen4BatchStateSlabDesc& slab,
    const int32_t*                 d_seq_slot_id,
    const int32_t*                 d_seq_row_start,
    const int32_t*                 d_seq_n_commit,
    int n_seqs, int C,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_ple_spec_commit(
        d_ple_conv_in_cache, to_kb(slab), d_seq_slot_id, d_seq_row_start,
        d_seq_n_commit, n_seqs, C, stream);
}

// ============================================================================
// Group B — Batched GDN Conv1d + SiLU + L2-Norm & Recurrence (Kernels 3..6)
// ============================================================================

void launch_qwen4_batch_gdn_conv_silu_l2norm_decode(
    const __nv_bfloat16*           qkvz_in,
    const Qwen4BatchStateSlabDesc& slab,
    int                            gdn_layer_idx,
    const __nv_bfloat16*           conv_w,
    __nv_bfloat16*                 Q,
    __nv_bfloat16*                 K,
    __nv_bfloat16*                 V,
    __nv_bfloat16*                 Z,
    const int32_t*                 d_row_to_slot,
    int B, int Hk, int Hv,
    float eps,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_gdn_conv_silu_l2norm_decode(
        qkvz_in, to_kb(slab), gdn_layer_idx, conv_w, Q, K, V, Z,
        d_row_to_slot, B, Hk, Hv, eps, stream);
}

void launch_qwen4_batch_gdn_conv_silu_l2norm_varlen(
    const __nv_bfloat16*           qkvz_in,
    const Qwen4BatchStateSlabDesc& slab,
    int                            gdn_layer_idx,
    const __nv_bfloat16*           conv_w,
    __nv_bfloat16*                 Q,
    __nv_bfloat16*                 K,
    __nv_bfloat16*                 V,
    __nv_bfloat16*                 Z,
    const int32_t*                 d_seq_slot_id,
    const int32_t*                 d_seq_row_start,
    int n_seqs, int Hk, int Hv,
    float eps,
    cudaStream_t stream,
    bool spec_read_only,
    __nv_bfloat16* spec_conv_in_dst
) {
    kb::launch_qwen4_batch_gdn_conv_silu_l2norm_varlen(
        qkvz_in, to_kb(slab), gdn_layer_idx, conv_w, Q, K, V, Z,
        d_seq_slot_id, d_seq_row_start, n_seqs, Hk, Hv, eps, stream,
        spec_read_only, spec_conv_in_dst);
}

void launch_qwen4_batch_gdn_decode_step(
    const Qwen4BatchStateSlabDesc& slab,
    int                            gdn_layer_idx,
    const __nv_bfloat16*           Q,
    const __nv_bfloat16*           K,
    const __nv_bfloat16*           V,
    const __nv_bfloat16*           Z,
    const float*                   decay,
    const float*                   beta,
    const float*                   gamma,
    __nv_bfloat16*                 Y,
    const int32_t*                 d_row_to_slot,
    int B, int Hk, int Hv,
    bool use_sigmoid,
    bool do_wht64,
    float eps,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_gdn_decode_step(
        to_kb(slab), gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y,
        d_row_to_slot, B, Hk, Hv, use_sigmoid, do_wht64, eps, stream);
}

void launch_qwen4_batch_gdn_varlen_prefill(
    const Qwen4BatchStateSlabDesc& slab,
    int                            gdn_layer_idx,
    const __nv_bfloat16*           Q,
    const __nv_bfloat16*           K,
    const __nv_bfloat16*           V,
    const __nv_bfloat16*           Z,
    const float*                   decay,
    const float*                   beta,
    const float*                   gamma,
    __nv_bfloat16*                 Y,
    const int32_t*                 d_seq_slot_id,
    const int32_t*                 d_seq_row_start,
    int n_seqs, int Hk, int Hv,
    bool use_sigmoid,
    bool do_wht64,
    float eps,
    cudaStream_t stream,
    bool spec_read_only
) {
    kb::launch_qwen4_batch_gdn_varlen_prefill(
        to_kb(slab), gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y,
        d_seq_slot_id, d_seq_row_start, n_seqs, Hk, Hv, use_sigmoid, do_wht64, eps, stream,
        spec_read_only);
}

void launch_qwen4_batch_gdn_spec_commit(
    const Qwen4BatchStateSlabDesc& slab,
    const __nv_bfloat16*           spec_gdn_K_all,
    const __nv_bfloat16*           spec_gdn_V_all,
    const float*                   spec_gdn_dec_all,
    const float*                   spec_gdn_beta_all,
    const __nv_bfloat16*           spec_gdn_conv_in_all,
    const int32_t*                 d_seq_slot_id,
    const int32_t*                 d_seq_row_start,
    const int32_t*                 d_seq_n_commit,
    int spec_T_stride, int n_seqs, int n_gdn_layers, int Hk, int Hv,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_gdn_spec_commit(
        to_kb(slab), spec_gdn_K_all, spec_gdn_V_all, spec_gdn_dec_all, spec_gdn_beta_all, spec_gdn_conv_in_all,
        d_seq_slot_id, d_seq_row_start, d_seq_n_commit, spec_T_stride, n_seqs, n_gdn_layers, Hk, Hv, stream);
}

void launch_qwen4_batch_convert_solo_gdn_s_to_fp16(
    const float*                   solo_gdn_S_all,
    const __nv_bfloat16*           solo_gdn_conv_all,
    const __nv_bfloat16*           solo_ple_conv,
    const Qwen4BatchStateSlabDesc& slab,
    int                            slot_id,
    int                            n_gdn_layers,
    int                            Hv,
    size_t                         gdn_conv_layer_elems,
    size_t                         ple_conv_elems,
    cudaStream_t                   stream
) {
    kb::launch_qwen4_batch_convert_solo_gdn_s_to_fp16(
        solo_gdn_S_all, solo_gdn_conv_all, solo_ple_conv, to_kb(slab),
        slot_id, n_gdn_layers, Hv, gdn_conv_layer_elems, ple_conv_elems, stream);
}

// ============================================================================
// Group C — Batched QSA Paged KV Scatter, Indexer & Attention (Kernels 7..12)
// ============================================================================

void launch_qwen4_batch_qsa_norm_rope_scatter(
    const __nv_bfloat16*       QG_in,
    const __nv_bfloat16*       KV_in,
    __nv_bfloat16*             Q_out,
    const float*               q_gamma,
    const float*               k_gamma,
    const Qwen4BatchQsaKvDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot,
    const int32_t*             d_row_pos,
    int n_rows, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    float rope_theta,
    float eps,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_qsa_norm_rope_scatter(
        QG_in, KV_in, Q_out, q_gamma, k_gamma, to_kb(kv_desc), qsa_layer_idx,
        d_row_to_slot, d_row_pos, n_rows, Hq, Hkv,
        static_cast<kb::Qwen4BatchKvMode>(kv_mode), rope_theta, eps, stream);
}

void launch_qwen4_batch_qsa_idx_q_norm_rope(
    const __nv_bfloat16* QK_raw,
    const float*         q_norm_w,
    const int32_t*       d_row_to_slot,
    const int32_t*       d_row_pos,
    int32_t*             Q_i8x4,
    float*               Q_sc,
    int n_rows, int H_idx, int D_idx,
    float rope_theta,
    float eps,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_qsa_idx_q_norm_rope(
        QK_raw, q_norm_w, d_row_to_slot, d_row_pos, Q_i8x4, Q_sc,
        n_rows, H_idx, D_idx, rope_theta, eps, stream);
}

void launch_qwen4_batch_qsa_idx_k_pack_decode(
    const __nv_bfloat16*           QK_raw,
    const float*                   k_norm_w,
    const Qwen4BatchStateSlabDesc& slab,
    const Qwen4BatchQsaKvDesc&     kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    int B, int H_idx, int D_idx,
    float rope_theta,
    float eps,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_qsa_idx_k_pack_decode(
        QK_raw, k_norm_w, to_kb(slab), to_kb(kv_desc), qsa_layer_idx,
        d_row_to_slot, d_row_pos, B, H_idx, D_idx, rope_theta, eps, stream);
}

void launch_qwen4_batch_qsa_idx_k_pack_varlen(
    const __nv_bfloat16*           QK_raw,
    const float*                   k_norm_w,
    const Qwen4BatchStateSlabDesc& slab,
    const Qwen4BatchQsaKvDesc&     kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_seq_slot_id,
    const int32_t*                 d_seq_row_start,
    const int32_t*                 d_row_pos,
    int n_seqs, int H_idx, int D_idx,
    float rope_theta,
    float eps,
    cudaStream_t stream,
    bool save_trailing_raw,
    float* spec_idx_k_raw_dst
) {
    kb::launch_qwen4_batch_qsa_idx_k_pack_varlen(
        QK_raw, k_norm_w, to_kb(slab), to_kb(kv_desc), qsa_layer_idx,
        d_seq_slot_id, d_seq_row_start, d_row_pos, n_seqs, H_idx, D_idx,
        rope_theta, eps, stream, save_trailing_raw, spec_idx_k_raw_dst);
}

void launch_qwen4_batch_qsa_idx_k_spec_commit(
    const float*                   spec_idx_k_raw_all,
    const float* const*            d_k_norm_ptrs,
    const Qwen4BatchStateSlabDesc& slab,
    const Qwen4BatchQsaKvDesc&     kv_desc,
    const int32_t*                 d_seq_slot_id,
    const int32_t*                 d_seq_row_start,
    const int32_t*                 d_row_pos,
    const int32_t*                 d_seq_n_commit,
    int spec_T_stride, int n_seqs, int n_qsa_layers,
    float rope_theta,
    float eps,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_qsa_idx_k_spec_commit(
        spec_idx_k_raw_all, d_k_norm_ptrs, to_kb(slab), to_kb(kv_desc),
        d_seq_slot_id, d_seq_row_start, d_row_pos, d_seq_n_commit,
        spec_T_stride, n_seqs, n_qsa_layers, rope_theta, eps, stream);
}

void launch_qwen4_batch_qsa_idx_k_save_tail_varlen(
    const __nv_bfloat16*           QK_raw,
    const Qwen4BatchStateSlabDesc& slab,
    int                            qsa_layer_idx,
    const int32_t*                 d_seq_slot_id,
    const int32_t*                 d_seq_row_start,
    const int32_t*                 d_row_pos,
    int n_seqs, int H_idx, int D_idx,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_qsa_idx_k_save_tail_varlen(
        QK_raw, to_kb(slab), qsa_layer_idx, d_seq_slot_id, d_seq_row_start,
        d_row_pos, n_seqs, H_idx, D_idx, stream);
}

void launch_qwen4_batch_qsa_idx_fix_self_block_score(
    const __nv_bfloat16*           QK_raw_full,
    const float*                   k_norm_w,
    const Qwen4BatchStateSlabDesc& slab,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot_full,
    const int32_t*                 d_row_pos_full,
    const int32_t*                 Q_i8x4_tile,
    const float*                   Q_sc_tile,
    __half*                        d_scores_fp16,
    int row_offset, int tile_rows, int scores_stride,
    int idx_budget, int H_idx, int D_idx,
    float rope_theta,
    float eps,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_qsa_idx_fix_self_block_score(
        QK_raw_full, k_norm_w, to_kb(slab), qsa_layer_idx,
        d_row_to_slot_full, d_row_pos_full, Q_i8x4_tile, Q_sc_tile,
        d_scores_fp16, row_offset, tile_rows, scores_stride,
        idx_budget, H_idx, D_idx, rope_theta, eps, stream);
}

void launch_qwen4_batch_qsa_idx_score_paged(
    const int32_t*             Q_i8x4,
    const float*               Q_sc,
    const Qwen4BatchQsaKvDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot,
    const int32_t*             d_row_pos,
    __half*                    d_scores_fp16,
    int n_rows, int scores_stride,
    int idx_budget, int H_idx, int D_idx,
    cudaStream_t stream,
    bool exclude_unwritten_self_blk
) {
    kb::launch_qwen4_batch_qsa_idx_score_paged(
        Q_i8x4, Q_sc, to_kb(kv_desc), qsa_layer_idx,
        d_row_to_slot, d_row_pos, d_scores_fp16,
        n_rows, scores_stride, idx_budget, H_idx, D_idx, stream,
        exclude_unwritten_self_blk);
}

void launch_qwen4_batch_qsa_idx_topk(
    const __half*  d_scores_fp16,
    const int32_t* d_row_to_slot,
    const int32_t* d_row_pos,
    int32_t*       d_sparse_blocks,
    int n_rows, int scores_stride,
    int B_budget,
    int idx_budget,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_qsa_idx_topk(
        d_scores_fp16, d_row_to_slot, d_row_pos, d_sparse_blocks,
        n_rows, scores_stride, B_budget, idx_budget, stream);
}

void launch_qwen4_batch_qsa_decode(
    const __nv_bfloat16*       Q,
    const __nv_bfloat16*       gate,
    int                        gate_row_stride,
    const Qwen4BatchQsaKvDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot,
    const int32_t*             d_row_pos,
    const int32_t*             d_sparse_blocks,
    int                        idx_budget_blocks,
    void*                      split_scratch,
    size_t                     split_scratch_bytes,
    int                        max_splits,
    __nv_bfloat16*             Y,
    int B, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    bool fuse_h64_rot,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_qsa_decode(
        Q, gate, gate_row_stride, to_kb(kv_desc), qsa_layer_idx,
        d_row_to_slot, d_row_pos, d_sparse_blocks, idx_budget_blocks,
        split_scratch, split_scratch_bytes, max_splits, Y,
        B, Hq, Hkv, static_cast<kb::Qwen4BatchKvMode>(kv_mode),
        fuse_h64_rot, stream);
}

void launch_qwen4_batch_qsa_varlen_prefill(
    const __nv_bfloat16*       Q,
    const __nv_bfloat16*       gate,
    int                        gate_row_stride,
    const Qwen4BatchQsaKvDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot,
    const int32_t*             d_row_pos,
    const int32_t*             d_sparse_blocks,
    int                        idx_budget_blocks,
    void*                      split_scratch,
    size_t                     split_scratch_bytes,
    int                        max_splits,
    __nv_bfloat16*             Y,
    int n_rows, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    bool fuse_h64_rot,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_qsa_varlen_prefill(
        Q, gate, gate_row_stride, to_kb(kv_desc), qsa_layer_idx,
        d_row_to_slot, d_row_pos, d_sparse_blocks, idx_budget_blocks,
        split_scratch, split_scratch_bytes, max_splits, Y,
        n_rows, Hq, Hkv, static_cast<kb::Qwen4BatchKvMode>(kv_mode),
        fuse_h64_rot, stream);
}

size_t qwen4_batch_qsa_split_scratch_bytes(int max_rows, int Hq, int max_splits) noexcept {
    return kb::qwen4_batch_qsa_split_scratch_bytes(max_rows, Hq, max_splits);
}

// ============================================================================
// Group D — Emit Gather, Sparse Penalties, Sampler & Solo Migration (Kernels 13..16)
// ============================================================================

void launch_qwen4_batch_gather_emit_hc4(
    const __nv_bfloat16* X_hc4,
    const int32_t*       d_emit_row_idx,
    const int32_t*       d_emit_slot_id,
    __nv_bfloat16*       X_emit_hc4,
    int n_emit, int H,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_gather_emit_hc4(
        X_hc4, d_emit_row_idx, d_emit_slot_id, X_emit_hc4, n_emit, H, stream);
}

void launch_qwen4_batch_apply_sparse_penalties(
    float*                              Logits,
    const Qwen4BatchSampleParamsDevice* d_params,
    const int32_t*                      d_emit_slot_id,
    const Qwen4BatchSparsePenalties&    penalties,
    int n_emit, int V,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_apply_sparse_penalties(
        Logits, reinterpret_cast<const kb::Qwen4BatchSampleParamsDevice*>(d_params),
        d_emit_slot_id, to_kb(penalties), n_emit, V, stream);
}

void launch_qwen4_batch_sample(
    const float*                        Logits,
    float*                              blk_val,
    int32_t*                            blk_idx,
    const Qwen4BatchSampleParamsDevice* d_params,
    const int32_t*                      d_emit_pos,
    const int32_t*                      d_emit_slot_id,
    int32_t*                            out_tokens,
    int32_t*                            out_tokens_mapped,
    int n_emit, int V,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_sample(
        Logits, blk_val, blk_idx,
        reinterpret_cast<const kb::Qwen4BatchSampleParamsDevice*>(d_params),
        d_emit_pos, d_emit_slot_id, out_tokens, out_tokens_mapped, n_emit, V, stream);
}

void launch_qwen4_migrate_solo_qsa_kv_to_paged(
    const Qwen4SoloQsaLayerSrc*    d_solo_layers,
    const Qwen4BatchQsaKvDesc&     kv_desc,
    const Qwen4BatchStateSlabDesc& slab,
    int32_t                        slot_id,
    int32_t                        committed_pos,
    int32_t                        Hkv,
    Qwen4BatchKvMode               kv_mode,
    bool                           any_qsa_idx,
    int32_t                        idx_head_dim,
    int32_t                        idx_raw_ring_mask,
    int32_t                        k4v4_tail_pages,
    cudaStream_t                   stream
) {
    kb::launch_qwen4_migrate_solo_qsa_kv_to_paged(
        reinterpret_cast<const kb::Qwen4SoloQsaLayerSrc*>(d_solo_layers),
        to_kb(kv_desc), to_kb(slab), slot_id, committed_pos, Hkv,
        static_cast<kb::Qwen4BatchKvMode>(kv_mode), any_qsa_idx,
        idx_head_dim, idx_raw_ring_mask, k4v4_tail_pages, stream);
}

// ============================================================================
// Group E — Track D3b A2: Batched Cold-KV DeepSelect-v2 (`K8V8` & `K4V4`)
// ============================================================================

void launch_qwen4_batch_qsa_norm_rope_scatter_cold(
    const __nv_bfloat16*        QG_in,
    const __nv_bfloat16*        KV_in,
    __nv_bfloat16*              Q_out,
    const float*                q_gamma,
    const float*                k_gamma,
    const Qwen4BatchQsaKvDesc&  kv_desc,
    const Qwen4BatchColdKvDesc& cold_desc,
    const int32_t*              d_row_to_slot,
    const int32_t*              d_row_pos,
    int n_rows, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    float rope_theta,
    float eps,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_qsa_norm_rope_scatter_cold(
        QG_in, KV_in, Q_out, q_gamma, k_gamma, to_kb(kv_desc), to_kb(cold_desc),
        d_row_to_slot, d_row_pos, n_rows, Hq, Hkv,
        static_cast<kb::Qwen4BatchKvMode>(kv_mode), rope_theta, eps, stream);
}

void launch_qwen4_batch_qsa_idx_q_norm_rope_lerp(
    const __nv_bfloat16* QK_raw,
    const float*         q_norm_w,
    const int32_t*       d_row_to_slot,
    const int32_t*       d_row_pos,
    int32_t*             Q_i8x4,
    float*               Q_sc,
    __half*              d_q_prev_slots,
    int32_t*             d_q_prev_valid_slots,
    int n_rows, int qk_row_stride, int H_idx, int D_idx,
    float rope_theta,
    float eps,
    bool lerp_prev,
    bool save_prev,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_qsa_idx_q_norm_rope_lerp(
        QK_raw, q_norm_w, d_row_to_slot, d_row_pos, Q_i8x4, Q_sc,
        d_q_prev_slots, d_q_prev_valid_slots, n_rows, qk_row_stride, H_idx, D_idx,
        rope_theta, eps, lerp_prev, save_prev, stream);
}

void launch_qwen4_batch_qsa_idx_add_residency_paged(
    __half*                    d_scores_fp16,
    const Qwen4BatchQsaKvDesc& kv_desc,
    const int32_t*             d_blk_to_slot,
    const float*               d_price,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot,
    const int32_t*             d_row_pos,
    int n_rows, int scores_stride, int max_blocks,
    int idx_budget, float base_scale,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_qsa_idx_add_residency_paged(
        d_scores_fp16, to_kb(kv_desc), d_blk_to_slot, d_price, qsa_layer_idx,
        d_row_to_slot, d_row_pos, n_rows, scores_stride, max_blocks,
        idx_budget, base_scale, stream);
}

void launch_qwen4_batch_qsa_idx_map_to_global_blks(
    const int32_t*             d_sparse_blocks,
    const Qwen4BatchQsaKvDesc& kv_desc,
    const int32_t*             d_row_to_slot,
    const int32_t*             d_row_pos,
    int32_t*                   d_global_blks,
    int32_t*                   d_row_valid_k,
    int n_rows, int B_budget, int max_blocks,
    int idx_budget,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_qsa_idx_map_to_global_blks(
        d_sparse_blocks, to_kb(kv_desc), d_row_to_slot, d_row_pos,
        d_global_blks, d_row_valid_k, n_rows, B_budget, max_blocks,
        idx_budget, stream);
}

void launch_qwen4_batch_qsa_idx_score_resident_paged(
    const int32_t*             Q_i8x4,
    const float*               Q_sc,
    const Qwen4BatchQsaKvDesc& kv_desc,
    const int32_t*             d_blk_to_slot,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot,
    const int32_t*             d_row_pos,
    __half*                    d_scores_fp16,
    int n_rows, int scores_stride, int max_blocks,
    int idx_budget, int H_idx, int D_idx,
    int stride_s, const int32_t* d_step_idx,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_qsa_idx_score_resident_paged(
        Q_i8x4, Q_sc, to_kb(kv_desc), d_blk_to_slot, qsa_layer_idx,
        d_row_to_slot, d_row_pos, d_scores_fp16, n_rows, scores_stride, max_blocks,
        idx_budget, H_idx, D_idx, stride_s, d_step_idx, stream);
}

void launch_qwen4_batch_qsa_decode_cold(
    const __nv_bfloat16*        Q,
    const __nv_bfloat16*        gate,
    int                         gate_row_stride,
    const Qwen4BatchQsaKvDesc&  kv_desc,
    const Qwen4BatchColdKvDesc& cold_desc,
    const int32_t*              d_row_to_slot,
    const int32_t*              d_row_pos,
    const int32_t*              d_sparse_blocks,
    const int32_t*              d_sparse_hot_slots,
    int                         idx_budget_blocks,
    void*                       split_scratch,
    size_t                      split_scratch_bytes,
    int                         max_splits,
    __nv_bfloat16*              Y,
    int B, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    bool fuse_h64_rot,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_qsa_decode_cold(
        Q, gate, gate_row_stride, to_kb(kv_desc), to_kb(cold_desc),
        d_row_to_slot, d_row_pos, d_sparse_blocks, d_sparse_hot_slots, idx_budget_blocks,
        split_scratch, split_scratch_bytes, max_splits, Y,
        B, Hq, Hkv, static_cast<kb::Qwen4BatchKvMode>(kv_mode), fuse_h64_rot, stream);
}

void launch_qwen4_batch_qsa_varlen_prefill_cold(
    const __nv_bfloat16*        Q,
    const __nv_bfloat16*        gate,
    int                         gate_row_stride,
    const Qwen4BatchQsaKvDesc&  kv_desc,
    const Qwen4BatchColdKvDesc& cold_desc,
    const int32_t*              d_row_to_slot,
    const int32_t*              d_row_pos,
    const int32_t*              d_sparse_blocks,
    const int32_t*              d_sparse_hot_slots,
    int                         idx_budget_blocks,
    void*                       split_scratch,
    size_t                      split_scratch_bytes,
    int                         max_splits,
    __nv_bfloat16*              Y,
    int n_rows, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    bool fuse_h64_rot,
    cudaStream_t stream
) {
    kb::launch_qwen4_batch_qsa_varlen_prefill_cold(
        Q, gate, gate_row_stride, to_kb(kv_desc), to_kb(cold_desc),
        d_row_to_slot, d_row_pos, d_sparse_blocks, d_sparse_hot_slots, idx_budget_blocks,
        split_scratch, split_scratch_bytes, max_splits, Y,
        n_rows, Hq, Hkv, static_cast<kb::Qwen4BatchKvMode>(kv_mode), fuse_h64_rot, stream);
}

} // namespace optc::q4_batch
