#pragma once
// Internal Pure-C++20 Launcher Interface for Flash-Next-125B Continuous Batching (`c=2..64`)
// (`src/runners/flash_next_batch_launchers.hpp`)
//
// ZERO `kernels/*.cuh` includes and ZERO `<<<>>>` launches — allows `flash_next_runner.cpp`
// and host C++20 TUs to compile cleanly under `cl.exe` while `src/runners/flash_next_batch_kernels.cu`
// compiles all sm_120a batched CUDA kernels under `-rdc=false` (zero LNK2005, 0 B spill/stack).

#include "optc/paged_kv_pool.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace optc::fn_batch {

// ============================================================================
// Compile-Time Constants (ABI-checked via static_assert in .cu)
// ============================================================================
static constexpr int   kFnBatchMaxSlots           = 64;
static constexpr int   kFnBatchMaxSubTensors      = 4;
static constexpr int   kFnBatchMaxTokBudget       = 2048; // Covers recommended_b_tok=512 & prefill_chunk=2048
static constexpr int   kFnBatchKvPageTokens       = 512;
static constexpr int   kFnBatchIdxBlockTokens     = 4;
static constexpr int   kFnBatchIdxBlocksPerPage   = 128;  // 512 / 4
static constexpr int   kFnBatchIdxBudgetBlocksMax = 512;  // 2048 / 4 (125B default; mini passes runtime budget)
static constexpr int   kFnBatchIdxSlotCapMax      = 513;  // 512 complete + 1 trailing partial block
static constexpr int   kFnBatchIdxScoreTileRows   = 64;   // Bounded d_batch_idx_scores_fp16 tile width
static constexpr int   kFnBatchGraphPenEntriesCap = 65536;
static constexpr int   kFnBatchSamplerStage1Blks  = 64;   // blk_val/blk_idx require [n_emit, 64, 64] = n_emit*4096
static constexpr int   kFnBatchSamplerMaxTopK     = 64;
static constexpr int   kFnBatchPleConvStateLen    = 9;    // dilation=3, k=4 -> (4-1)*3 = 9
static constexpr int   kFnBatchPleConvDilation    = 3;
static constexpr int   kFnBatchIdxKRawRows        = 3;    // Partial 4-tok remainder: 3 * 128 * 4 B = 1,536 B/layer
static constexpr int   kFnBatchSpecMaxSlots       = 8;    // PR #39 batched speculation max concurrent decode slots
static constexpr int   kFnBatchSpecMaxTokens      = 32;   // PR #39 batched speculation hard verify/draft ceiling
static constexpr int   kFnBatchMaxQsaLayers       = 16;   // Covers 12 QSA layers on 125B & 1 on mini
static constexpr int   kFnBatchDFlash2MaxLayers   = 8;    // Matches kDFlash2BatchMaxLayers
static constexpr int   kFnBatchDFlash2TopKBlocks  = 64;   // Matches kDFlash2BatchTopKBlocks
static constexpr float kFnBatchGdnDefaultQScale   = 0.08838834764831845f; // 1 / sqrt(128) (125B; mini uses 1.0f)
static constexpr int   kFnBatchNumBuckets         = 11;
static constexpr int   kFnBatchBuckets[kFnBatchNumBuckets] = {
    1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64
};

// ============================================================================
// POD Descriptors (ABI-checked against `optc::PagedKvDeviceView` & kernel views)
// ============================================================================

// ABI-identical mirror of `optc::PagedKvDeviceView` (`include/optc/paged_kv_pool.hpp`).
// 4-sub-tensor K4V4 + Indexer layout per QSA layer:
//   sub[0]: KV_pages_k4v4 (`[Hkv, 128 blks, 256 u32]`)
//   sub[1]: KV_pages_sc   (`[Hkv, 128 blks, 8 fp32]`)
//   sub[2]: idx_k_i8x4    (`[128 blks, 32 int32]`)
//   sub[3]: idx_k_sc      (`[128 blks] fp32`)
struct FlashNextBatchQsaKvDesc {
    uint8_t* pool_base          = nullptr;
    int32_t* d_block_tables     = nullptr; // [max_slots, bt_stride]
    int32_t  bt_stride          = 0;       // max_pages_per_slot
    int32_t  max_slots          = 0;
    int32_t  num_layers         = 0;       // n_qsa_layers (12 on 125B, 1 on mini)
    int32_t  page_tokens        = kFnBatchKvPageTokens; // 512
    int32_t  num_sub_tensors    = 0;       // 4 (K4V4 packed, K4V4 scales, idx_K_i8, idx_K_sc)
    uint64_t page_stride_bytes  = 0;
    uint64_t layer_stride_bytes = 0;
    uint64_t sub_offsets[kFnBatchMaxSubTensors] = {0, 0, 0, 0};
    uint64_t sub_bytes[kFnBatchMaxSubTensors]   = {0, 0, 0, 0};
};

static_assert(kFnBatchMaxSlots      == ::optc::kPagedKvMaxSlots);
static_assert(kFnBatchMaxSubTensors == ::optc::kPagedKvMaxSubTensors);
static_assert(kFnBatchKvPageTokens  == ::optc::kPagedKvPageTokens);
static_assert(std::is_standard_layout_v<FlashNextBatchQsaKvDesc>);
static_assert(std::is_standard_layout_v<::optc::PagedKvDeviceView>);
static_assert(sizeof(FlashNextBatchQsaKvDesc)  == sizeof(::optc::PagedKvDeviceView));
static_assert(alignof(FlashNextBatchQsaKvDesc) == alignof(::optc::PagedKvDeviceView));
static_assert(offsetof(FlashNextBatchQsaKvDesc, pool_base)          == offsetof(::optc::PagedKvDeviceView, pool_base));
static_assert(offsetof(FlashNextBatchQsaKvDesc, d_block_tables)     == offsetof(::optc::PagedKvDeviceView, d_block_tables));
static_assert(offsetof(FlashNextBatchQsaKvDesc, bt_stride)          == offsetof(::optc::PagedKvDeviceView, bt_stride));
static_assert(offsetof(FlashNextBatchQsaKvDesc, max_slots)          == offsetof(::optc::PagedKvDeviceView, max_slots));
static_assert(offsetof(FlashNextBatchQsaKvDesc, num_layers)         == offsetof(::optc::PagedKvDeviceView, num_layers));
static_assert(offsetof(FlashNextBatchQsaKvDesc, page_tokens)        == offsetof(::optc::PagedKvDeviceView, page_tokens));
static_assert(offsetof(FlashNextBatchQsaKvDesc, num_sub_tensors)    == offsetof(::optc::PagedKvDeviceView, num_sub_tensors));
static_assert(offsetof(FlashNextBatchQsaKvDesc, page_stride_bytes)  == offsetof(::optc::PagedKvDeviceView, page_stride_bytes));
static_assert(offsetof(FlashNextBatchQsaKvDesc, layer_stride_bytes) == offsetof(::optc::PagedKvDeviceView, layer_stride_bytes));
static_assert(offsetof(FlashNextBatchQsaKvDesc, sub_offsets)        == offsetof(::optc::PagedKvDeviceView, sub_offsets));
static_assert(offsetof(FlashNextBatchQsaKvDesc, sub_bytes)          == offsetof(::optc::PagedKvDeviceView, sub_bytes));

inline FlashNextBatchQsaKvDesc to_fn_batch_qsa_kv_desc(const ::optc::PagedKvDeviceView& v) noexcept {
    FlashNextBatchQsaKvDesc out{};
    out.pool_base          = v.pool_base;
    out.d_block_tables     = v.d_block_tables;
    out.bt_stride          = v.bt_stride;
    out.max_slots          = v.max_slots;
    out.num_layers         = v.num_layers;
    out.page_tokens        = v.page_tokens;
    out.num_sub_tensors    = v.num_sub_tensors;
    out.page_stride_bytes  = v.page_stride_bytes;
    out.layer_stride_bytes = v.layer_stride_bytes;
    for (int i = 0; i < kFnBatchMaxSubTensors; ++i) {
        out.sub_offsets[i] = v.sub_offsets[i];
        out.sub_bytes[i]   = v.sub_bytes[i];
    }
    return out;
}

// Per-slot contiguous 256B-aligned recurrent state slab descriptor (`LazySlotStateSlab`).
// Slot[0] zero-copy aliases solo's contiguous recurrent region (`d_gdn_S_all_`, `d_gdn_conv_all_`,
// `d_ple_conv_state_`, `d_solo_idx_k_raw_rem_` -> exact 115,660,800 B on 125B).
struct FlashNextBatchStateSlabDesc {
    void* const* d_slot_ptrs           = nullptr; // device array [max_slots] -> slot base ptr
    size_t       off_gdn_S             = 0;       // 0
    size_t       gdn_s_layer_bytes     = 0;       // Hv * 128 * 128 * 4 (3,145,728 B on 125B)
    size_t       off_gdn_conv          = 0;       // n_gdn * gdn_s_layer_bytes
    size_t       gdn_conv_layer_bytes  = 0;       // 3 * C_qkv * 2 (time-major BF16 [3, C_qkv]; 61,440 B on 125B)
    size_t       off_ple_conv          = 0;       // off_gdn_conv + n_gdn * gdn_conv_layer_bytes (__half [4*H, 9])
    size_t       off_idx_k_raw         = 0;       // off_ple_conv + ple_conv_bytes (float [n_qsa, 3, 128])
    size_t       idx_k_raw_layer_bytes = 0;       // 3 * 128 * 4 (1,536 B on 125B & mini)
    int32_t      n_gdn_layers          = 0;       // 36 on 125B, 3 on mini
    int32_t      n_qsa_layers          = 0;       // 12 on 125B, 1 on mini
    int32_t      max_slots             = kFnBatchMaxSlots;
    int32_t      s_fp16                = 0;       // 1 = FP16 __half2 S (default, opt-out OPTC_FLASH_NEXT_BATCH_STATE_FP16=0), 0 = FP32 S
};
static_assert(std::is_standard_layout_v<FlashNextBatchStateSlabDesc>);

// Device-resident per-step metadata uploaded once per batch step (fixed address for bucketed CUDA Graphs).
struct alignas(64) FlashNextBatchStepMetaDevice {
    int32_t row_to_slot[kFnBatchMaxTokBudget];   // slot_id in [0..max_slots-1], or -1 for dummy padded row
    int32_t row_pos[kFnBatchMaxTokBudget];       // absolute token position in slot's sequence
    int32_t seq_slot_id[kFnBatchMaxSlots];       // varlen prefill: slot_id per sequence q (-1 = dummy)
    int32_t seq_row_start[kFnBatchMaxSlots + 1]; // varlen prefill: CSR row offsets [0..n_seqs]
    int32_t emit_row_idx[kFnBatchMaxSlots];      // varlen prefill: row index in [0..n_rows-1] to emit
    int32_t emit_slot_id[kFnBatchMaxSlots];      // emit slot_id (or -1 if dummy)
    int32_t emit_pos[kFnBatchMaxSlots];          // emit abs_pos for Philox4x32-10 RNG
    int32_t n_rows;
    int32_t n_seqs;
    int32_t n_emit;
    int32_t pad0;
};
static_assert(std::is_standard_layout_v<FlashNextBatchStepMetaDevice>);

// Per-emit-row sampling parameters matching solo `fn_sample_topk_kernel` parity.
struct FlashNextBatchSampleParamsDevice {
    float    temperature        = 0.0f;
    float    top_p              = 1.0f;
    float    min_p              = 0.0f;
    float    presence_penalty   = 0.0f;
    float    frequency_penalty  = 0.0f;
    float    repetition_penalty = 1.0f;
    int32_t  top_k              = 1;
    int32_t  pos                = 0; // absolute token position for Philox4x32-10 parity
    uint64_t seed               = 0x517CC1B727220A95ULL;
};
static_assert(std::is_standard_layout_v<FlashNextBatchSampleParamsDevice>);

// Sparse CSR penalty entry (replaces dense [64, V] table).
struct FlashNextSparsePenaltyEntry {
    int32_t token_id = -1;
    int32_t count    = 0;
};
static_assert(std::is_standard_layout_v<FlashNextSparsePenaltyEntry>);

struct FlashNextBatchSparsePenalties {
    const FlashNextSparsePenaltyEntry* entries     = nullptr; // Flat CSR array of (token_id, count)
    const int32_t*                     row_offsets = nullptr; // [n_emit + 1] CSR offsets
    const int32_t*                     use_pen     = nullptr; // [n_emit] 0 or 1
};
static_assert(std::is_standard_layout_v<FlashNextBatchSparsePenalties>);

// Per-QSA-layer solo K4V4 + Indexer source pointers for `c=1 -> c=2` Slot[0] migration.
struct FlashNextSoloQsaLayerSrc {
    const uint8_t* kv_k4v4      = nullptr; // solo KV_pages_k4v4 (`[num_pages, Hkv, 128, 256*4 B]`)
    const float*   kv_sc        = nullptr; // solo KV_pages_sc   (`[num_pages, Hkv, 128, 8]`)
    const int32_t* idx_k_i8     = nullptr; // solo k_blk_i8x4    (`[max_blocks, 32]`)
    const float*   idx_k_sc     = nullptr; // solo k_blk_sc      (`[max_blocks]`)
    const float*   idx_k_raw    = nullptr; // solo k_raw_cache   (`[raw_ring_cap, 128]`)
    const __half*  k4_k_tail    = nullptr; // solo K_tail FP16   (`[tail_pages, Hkv, 512, 256]`)
    const __half*  k4_v_tail    = nullptr; // solo V_tail FP16   (`[tail_pages, Hkv, 512, 256]`)
    const int32_t* k4_tail_pids = nullptr; // solo tail_page_ids (`[tail_pages]`)
};
static_assert(std::is_standard_layout_v<FlashNextSoloQsaLayerSrc>);

// Per-QSA-layer K-norm weights for batched speculative Indexer K selective commit.
struct FlashNextBatchIdxCommitDesc {
    int32_t      n_qsa_layers                       = 0;
    const float* k_norm_w[kFnBatchMaxQsaLayers]     = {};
};
static_assert(std::is_standard_layout_v<FlashNextBatchIdxCommitDesc>);

// ABI-identical mirror of `optc::kernels::DFlash2BatchIngestDesc` (`kernels/dflash2_batch_drafter.cuh`).
struct FlashNextDFlash2IngestDesc {
    int          n_layers                             = 0;
    int          Hkv                                  = 0;
    int          uniform_ring_cap                     = 0;
    float        rope_theta                           = 500000.0f;
    float        eps                                  = 1e-6f;
    const float* k_norm_w[kFnBatchDFlash2MaxLayers]   = {};
    int          ring_caps[kFnBatchDFlash2MaxLayers]  = {};
    uint8_t      apply_rope[kFnBatchDFlash2MaxLayers] = {};
};
static_assert(std::is_standard_layout_v<FlashNextDFlash2IngestDesc>);

// Device-resident per-step metadata for PR #39 batched DFlash-2 draft, commit, and context-KV ingest.
struct alignas(64) FlashNextBatchSpecMetaDevice {
    // Phase 1: Batched DFlash-2 draft (`n_spec_seqs <= 8`, `T_draft <= 32`)
    int32_t draft_slot_id[kFnBatchSpecMaxSlots];
    int32_t draft_anchor_tok[kFnBatchSpecMaxSlots];
    int32_t draft_start_pos[kFnBatchSpecMaxSlots];
    int32_t draft_kv_pos_base[kFnBatchSpecMaxSlots];
    int32_t draft_row_start[kFnBatchSpecMaxSlots + 1];

    // Phase 3: Post-verify selective commit (`n_verify_seqs <= 8`)
    int32_t commit_start_pos[kFnBatchSpecMaxSlots];
    int32_t commit_n_tokens[kFnBatchSpecMaxSlots];

    // Phase 3B: Accepted tap compaction & varlen DFlash-2 context-KV ingest (`n_ingest <= 8`, `T_acc <= 32`)
    int32_t ingest_slot_id[kFnBatchSpecMaxSlots];
    int32_t ingest_start_pos[kFnBatchSpecMaxSlots];
    int32_t ingest_row_start[kFnBatchSpecMaxSlots + 1];
    int32_t ingest_src_rows[kFnBatchSpecMaxTokens];
};
static_assert(std::is_standard_layout_v<FlashNextBatchSpecMetaDevice>);

// ============================================================================
// Group A — Batched Layer-1 PLE Dilated Conv1d (`dilation=3, k=4`, Kernels 1 & 2)
// ============================================================================

// 1. Batched Decode (`B <= 64`, CUDA-Graph safe, dummy-row invariant):
//    `gated` is FP32 `[B, C]`, `normed` is FP16 `[B, C]`, `conv_w` is FP16 `[C, 4]`,
//    per-slot `conv_state` is FP16 `[C, 9]`. Updates `X_hc4[r, c] += gated + silu(conv)`.
extern void launch_fn_batch_ple_dilated_conv_decode(
    const float*                       gated,         // [B, C] FP32 (C = 4 * H)
    const __half*                      normed,        // [B, C] FP16
    const FlashNextBatchStateSlabDesc& slab,
    const __half*                      conv_w,        // [C, 4] FP16
    __nv_bfloat16*                     X_hc4,         // [B, C] BF16 updated in-place
    const int32_t*                     d_row_to_slot, // [B] (< 0 -> no-op)
    int B, int C,
    cudaStream_t stream = nullptr);

// 2. Batched Varlen Prefill / Read-Only Spec Verify (`n_seqs <= 64`, dummy-row invariant):
//    Loads `h[9]` once per sequence, streams `[seq_row_start[q] .. seq_row_start[q+1])`, writes final state once
//    (or leaves `slab.ple_conv` untouched & saves `normed` into `d_ple_normed_spec` when `spec_read_only == true`).
extern void launch_fn_batch_ple_dilated_conv_varlen(
    const float*                       gated,           // [n_rows, C] FP32
    const __half*                      normed,          // [n_rows, C] FP16
    const FlashNextBatchStateSlabDesc& slab,
    const __half*                      conv_w,          // [C, 4] FP16
    __nv_bfloat16*                     X_hc4,           // [n_rows, C] BF16 updated in-place
    const int32_t*                     d_seq_slot_id,   // [n_seqs] (< 0 -> no-op)
    const int32_t*                     d_seq_row_start, // [n_seqs + 1]
    int n_seqs, int C,
    cudaStream_t stream = nullptr,
    bool spec_read_only = false,
    __half* d_ple_normed_spec = nullptr);

// 2b. Batched PLE Dilated Conv1d Post-Verify Selective Commit (0 B SMEM, 0 B spills):
extern void launch_fn_batch_ple_spec_commit(
    const FlashNextBatchStateSlabDesc& slab,
    const __half*                      d_ple_normed_spec, // [T_verify <= 64, C] FP16
    const int32_t*                     d_seq_slot_id,     // [n_seqs]
    const int32_t*                     d_seq_row_start,   // [n_seqs + 1]
    const int32_t*                     d_seq_n_commit,    // [n_seqs]
    int n_seqs, int C,
    cudaStream_t stream = nullptr);

// ============================================================================
// Group B — Batched GDN Conv1d + SiLU + L2-Norm & Recurrence (Kernels 3..6)
// ============================================================================

// 3. Batched GDN Causal Conv1d(k=4) + SiLU + Q/K L2-Norm Decode (`B <= 64`, CUDA-Graph safe):
//    Separate FP16 `qkv_raw [B, C_qkv]`, time-major BF16 `conv_state [3, C_qkv]`, parameterized `q_scale`!
extern void launch_fn_batch_gdn_conv_silu_l2norm_decode(
    const __half*                      qkv_raw,       // [B, C_qkv] FP16 (C_qkv = (2*Hk + Hv) * 128)
    const FlashNextBatchStateSlabDesc& slab,
    int                                gdn_layer_idx, // [0 .. n_gdn_layers - 1]
    const __nv_bfloat16*               conv_w,        // [C_qkv, 4] BF16
    __nv_bfloat16*                     Q,             // [B, Hk, 128] BF16
    __nv_bfloat16*                     K,             // [B, Hk, 128] BF16
    __nv_bfloat16*                     V,             // [B, Hv, 128] BF16
    const int32_t*                     d_row_to_slot, // [B] (< 0 -> no-op)
    int B, int Hk, int Hv,
    float q_scale = kFnBatchGdnDefaultQScale,
    float eps     = 1e-6f,
    cudaStream_t stream = nullptr);

// 4. Batched GDN Causal Conv1d(k=4) + SiLU + Q/K L2-Norm Varlen Prefill / Read-Only Spec Verify (`n_seqs <= 64`):
extern void launch_fn_batch_gdn_conv_silu_l2norm_varlen(
    const __half*                      qkv_raw,         // [n_rows, C_qkv] FP16
    const FlashNextBatchStateSlabDesc& slab,
    int                                gdn_layer_idx,   // [0 .. n_gdn_layers - 1]
    const __nv_bfloat16*               conv_w,          // [C_qkv, 4] BF16
    __nv_bfloat16*                     Q,               // [n_rows, Hk, 128] BF16
    __nv_bfloat16*                     K,               // [n_rows, Hk, 128] BF16
    __nv_bfloat16*                     V,               // [n_rows, Hv, 128] BF16
    const int32_t*                     d_seq_slot_id,   // [n_seqs] (< 0 -> no-op)
    const int32_t*                     d_seq_row_start, // [n_seqs + 1]
    int n_seqs, int Hk, int Hv,
    float q_scale = kFnBatchGdnDefaultQScale,
    float eps     = 1e-6f,
    cudaStream_t stream = nullptr,
    bool spec_read_only = false,
    __nv_bfloat16* d_gdn_raw_spec_layer = nullptr);

// 5. Batched GDN Delta-Rule Decode Step + Plain-Weight RMSNorm + Sigmoid Gate (`B <= 64`, CUDA-Graph safe):
//    FP16 `Z_in [B, Hv, 128]` -> FP16 `Y_out [B, Hv, 128]`, NO WHT-64, plain FP32 `norm_w [128]` (NO +1).
extern void launch_fn_batch_gdn_decode_step(
    const FlashNextBatchStateSlabDesc& slab,
    int                                gdn_layer_idx,
    const __nv_bfloat16*               Q,             // [B, Hk, 128] BF16
    const __nv_bfloat16*               K,             // [B, Hk, 128] BF16
    const __nv_bfloat16*               V,             // [B, Hv, 128] BF16
    const __half*                      Z_in,          // [B, Hv, 128] FP16
    const float*                       decay,         // [B, Hv] FP32
    const float*                       beta,          // [B, Hv] FP32
    const float*                       norm_w,        // [128] FP32 (plain w, NO +1)
    __half*                            Y_out,         // [B, Hv, 128] FP16
    const int32_t*                     d_row_to_slot, // [B] (< 0 -> zero Y_out[b], untouched state)
    int B, int Hk, int Hv,
    float eps = 1e-6f,
    cudaStream_t stream = nullptr);

// 6. Batched GDN Varlen Prefill / Read-Only Spec Verify Recurrence + Plain-Weight RMSNorm + Sigmoid Gate:
//    Loads S[slot, gi, hv] ONCE into registers, loops over sequence's tokens, writes S ONCE at end
//    (or skips writing S when `spec_read_only == true`).
extern void launch_fn_batch_gdn_varlen_prefill(
    const FlashNextBatchStateSlabDesc& slab,
    int                                gdn_layer_idx,
    const __nv_bfloat16*               Q,               // [n_rows, Hk, 128] BF16
    const __nv_bfloat16*               K,               // [n_rows, Hk, 128] BF16
    const __nv_bfloat16*               V,               // [n_rows, Hv, 128] BF16
    const __half*                      Z_in,            // [n_rows, Hv, 128] FP16
    const float*                       decay,           // [n_rows, Hv] FP32
    const float*                       beta,            // [n_rows, Hv] FP32
    const float*                       norm_w,          // [128] FP32 (plain w, NO +1)
    __half*                            Y_out,           // [n_rows, Hv, 128] FP16
    const int32_t*                     d_seq_slot_id,   // [n_seqs] (< 0 -> zero rows, untouched state)
    const int32_t*                     d_seq_row_start, // [n_seqs + 1]
    int n_seqs, int Hk, int Hv,
    float eps = 1e-6f,
    cudaStream_t stream = nullptr,
    bool spec_read_only = false);

// 6b. Batched GDN State `S` + Conv `[3, C_qkv]` Post-Verify Selective Commit (0 B SMEM, 0 B spills):
extern void launch_fn_batch_gdn_spec_commit(
    const FlashNextBatchStateSlabDesc& slab,
    const __nv_bfloat16*               d_gdn_K_spec,    // [n_gdn_layers, spec_cap, Hk, 128]
    const __nv_bfloat16*               d_gdn_V_spec,    // [n_gdn_layers, spec_cap, Hv, 128]
    const float*                       d_gdn_dec_spec,  // [n_gdn_layers, spec_cap, Hv]
    const float*                       d_gdn_beta_spec, // [n_gdn_layers, spec_cap, Hv]
    const __nv_bfloat16*               d_gdn_raw_spec,  // [n_gdn_layers, spec_cap, C_qkv]
    const int32_t*                     d_seq_slot_id,   // [n_seqs]
    const int32_t*                     d_seq_row_start, // [n_seqs + 1]
    const int32_t*                     d_seq_n_commit,  // [n_seqs]
    int n_seqs, int spec_cap, int n_gdn_layers, int Hk, int Hv,
    cudaStream_t stream = nullptr);

extern void launch_fn_batch_convert_solo_gdn_s_to_fp16(
    const uint8_t* solo_base,
    size_t         solo_s_layer_bytes,
    uint8_t*       dst_base,
    size_t         dst_s_layer_bytes,
    int            Hv,
    int            n_gdn_layers,
    cudaStream_t   stream = nullptr);

// ============================================================================
// Group C — Batched QSA K4V4 Paged Scatter, Indexer & Attention (Kernels 7..15)
// ============================================================================

// 7. Unified QSA Interleaved QG Split + Pre-Folded QK-RMSNorm + Partial IMRoPE(64) + Paged K4V4 Scatter:
//    Reads interleaved FP16 `qg_raw [n_rows, Hq, 2, 256]` + separate FP16 `k_raw`/`v_raw [n_rows, Hkv, 256]`.
//    `q_norm_w` & `k_norm_w` are pre-folded `1+w` (`ADD_ONE=false`). `gate_out` is optional (nullable).
extern void launch_fn_batch_qsa_norm_rope_scatter_k4v4(
    const __half*                  qg_raw,        // [n_rows, Hq, 2, 256] FP16 interleaved [Q_h, Gate_h]
    const __half*                  k_raw,         // [n_rows, Hkv, 256] FP16
    const __half*                  v_raw,         // [n_rows, Hkv, 256] FP16
    __nv_bfloat16*                 Q_out,         // [n_rows, Hq, 256] BF16
    __nv_bfloat16*                 gate_out,      // optional [n_rows, Hq, 256] BF16 (nullptr to skip)
    const float*                   q_norm_w,      // [256] FP32 pre-folded 1+w
    const float*                   k_norm_w,      // [256] FP32 pre-folded 1+w
    const FlashNextBatchQsaKvDesc& kv_desc,
    int                            qsa_layer_idx, // [0 .. n_qsa_layers - 1]
    const int32_t*                 d_row_to_slot, // [n_rows] (< 0 -> skip)
    const int32_t*                 d_row_pos,     // [n_rows]
    int n_rows, int Hq, int Hkv,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr);

// 8. Batched QSA Indexer Q Pre-Folded RMSNorm + Partial IMRoPE(64) + Symmetric INT8 Quant (`D_idx=128`):
//    Reads FP16 `qk_raw [n_rows, (H_idx + 1) * 128]` and folds `1/sqrt(128)` into `Q_sc`!
extern void launch_fn_batch_qsa_idx_q_norm_rope(
    const __half*  qk_raw,        // [n_rows, (H_idx + 1) * D_idx] FP16
    const float*   q_norm_w,      // [D_idx] FP32 pre-folded 1+w
    const int32_t* d_row_to_slot, // [n_rows] (< 0 -> skip)
    const int32_t* d_row_pos,     // [n_rows]
    int32_t*       Q_i8x4,        // [n_rows, H_idx, D_idx / 4]
    float*         Q_sc,          // [n_rows, H_idx] (includes 1/sqrt(128))
    int n_rows, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr);

// 9. Batched QSA Indexer K Pack — Decode (`B <= 64`, CUDA-Graph safe):
//    Stores `rem = pos & 3 < 3` into 3-row `slab.idx_k_raw[slot, qi, rem]`; on `rem == 3`,
//    FP16-rounded 4-tok mean -> pre-folded `k_norm_w` -> IMRoPE(64, pos-3) -> INT8 pack into paged `sub[2..3]`.
extern void launch_fn_batch_qsa_idx_k_pack_decode(
    const __half*                      qk_raw,        // [B, (H_idx + 1) * D_idx] FP16
    const float*                       k_norm_w,      // [D_idx] FP32 pre-folded 1+w
    const FlashNextBatchStateSlabDesc& slab,
    const FlashNextBatchQsaKvDesc&     kv_desc,
    int                                qsa_layer_idx,
    const int32_t*                     d_row_to_slot, // [B] (< 0 -> skip)
    const int32_t*                     d_row_pos,     // [B]
    int B, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr);

// 10. Batched QSA Indexer K Pack — Varlen Prefill / Read-Only Spec Verify (`n_seqs <= 64`):
//     Packs every newly completed 4-token block (`4*b + 3 <= pos_end`) into paged `sub[2..3]`.
//     Set `save_trailing_raw = false` when followed by `fix_self_block_score` + `idx_k_save_tail_varlen`
//     (or during `spec_read_only` verify with `d_idx_k_raw_spec_layer != nullptr`)!
extern void launch_fn_batch_qsa_idx_k_pack_varlen(
    const __half*                      qk_raw,          // [n_rows, (H_idx + 1) * D_idx] FP16
    const float*                       k_norm_w,        // [D_idx] FP32 pre-folded 1+w
    const FlashNextBatchStateSlabDesc& slab,
    const FlashNextBatchQsaKvDesc&     kv_desc,
    int                                qsa_layer_idx,
    const int32_t*                     d_seq_slot_id,   // [n_seqs] (< 0 -> skip)
    const int32_t*                     d_seq_row_start, // [n_seqs + 1]
    const int32_t*                     d_row_pos,       // [n_rows]
    int n_seqs, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr,
    bool save_trailing_raw = true,
    float* d_idx_k_raw_spec_layer = nullptr);

// 11b. QSA Indexer K Post-Verify Selective Commit (completed 4-tok blocks + 3-row `slab.idx_k_raw`):
extern void launch_fn_batch_qsa_idx_k_spec_commit(
    const float*                       d_idx_k_raw_spec_all, // [n_qsa_layers, spec_cap, 128] FP32
    const FlashNextBatchIdxCommitDesc& desc,
    const FlashNextBatchStateSlabDesc& slab,
    const FlashNextBatchQsaKvDesc&     kv_desc,
    const int32_t*                     d_seq_slot_id,        // [n_seqs]
    const int32_t*                     d_seq_row_start,      // [n_seqs + 1]
    const int32_t*                     d_seq_start_pos,      // [n_seqs]
    const int32_t*                     d_seq_n_commit,       // [n_seqs]
    int n_seqs, int spec_cap, int n_qsa_layers, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr);

// 11. Save trailing `1..3` raw FP32 K vectors (`rem = (pos_end + 1) & 3`) into `slab.idx_k_raw[0..rem-1]`
//     AFTER `idx_fix_self_block_score` finishes reading pre-step `slab.idx_k_raw`!
extern void launch_fn_batch_qsa_idx_k_save_tail_varlen(
    const __half*                      qk_raw,          // [n_rows, (H_idx + 1) * D_idx] FP16
    const FlashNextBatchStateSlabDesc& slab,
    int                                qsa_layer_idx,
    const int32_t*                     d_seq_slot_id,   // [n_seqs] (< 0 -> skip)
    const int32_t*                     d_seq_row_start, // [n_seqs + 1]
    const int32_t*                     d_row_pos,       // [n_rows]
    int n_seqs, int H_idx = 4, int D_idx = 128,
    cudaStream_t stream = nullptr);

// 12. Varlen Prefill Self-Block Causal Score Fixup (past `idx_budget` with `idx_cr = 4`):
//     Masks incomplete self-block `b = pos >> 2` (`(pos & 3) < 3`) to `-inf`, and computes exact causal
//     4-tok FP16-rounded mean score when `(pos & 3) == 3`.
extern void launch_fn_batch_qsa_idx_fix_self_block_score(
    const __half*                      qk_raw_full,        // [T_full, (H_idx + 1) * D_idx] FP16
    const float*                       k_norm_w,           // [D_idx] FP32 pre-folded 1+w
    const FlashNextBatchStateSlabDesc& slab,
    int                                qsa_layer_idx,
    const int32_t*                     d_row_to_slot_full, // [T_full]
    const int32_t*                     d_row_pos_full,     // [T_full]
    const int32_t*                     Q_i8x4_tile,        // [tile_rows, H_idx, 32]
    const float*                       Q_sc_tile,          // [tile_rows, H_idx] (1/sqrt(128) folded)
    __half*                            d_scores_fp16,      // [tile_rows, scores_stride]
    int row_offset, int tile_rows, int scores_stride,
    int idx_budget = 2048, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr);

// 13. Batched QSA Paged Indexer Scorer (CUDA-Graph safe, per-row dense bypass when `((pos+1)>>2) <= idx_budget/4`):
//     Scores complete blocks `b < ((pos + 1) >> 2)` using `Q_sc` (1/sqrt(128) already folded!).
extern void launch_fn_batch_qsa_idx_score_paged(
    const int32_t*                 Q_i8x4,        // [n_rows, H_idx, D_idx / 4]
    const float*                   Q_sc,          // [n_rows, H_idx] (1/sqrt(128) already folded)
    const FlashNextBatchQsaKvDesc& kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot, // [n_rows] (< 0 -> skip)
    const int32_t*                 d_row_pos,     // [n_rows]
    __half*                        d_scores_fp16, // [n_rows, scores_stride]
    int n_rows, int scores_stride,
    int idx_budget = 2048, int H_idx = 4, int D_idx = 128,
    cudaStream_t stream = nullptr);

// 14. Batched QSA Indexer Top-K Block Selector (`B_budget = idx_budget / 4`, CUDA-Graph safe):
//     Writes `[n_rows, B_budget + 1]` (slot `B_budget` holds trailing incomplete block or `-1`).
//     Dense identity bypass when `nb_vis <= B_budget`; dummy `slot < 0` fills all `B_budget + 1` slots with `-1`.
extern void launch_fn_batch_qsa_idx_topk(
    const __half*  d_scores_fp16,   // [n_rows, scores_stride]
    const int32_t* d_row_to_slot,   // [n_rows] (< 0 -> fills -1)
    const int32_t* d_row_pos,       // [n_rows]
    int32_t*       d_sparse_blocks, // [n_rows, B_budget + 1]
    int n_rows, int scores_stride,
    int B_budget   = kFnBatchIdxBudgetBlocksMax, // 512 on 125B, 4 on mini
    int idx_budget = 2048,
    cudaStream_t stream = nullptr);

// 15a. Batched QSA K4V4 Decode Attention + Inverse WHT-256 + Sigmoid Gate (CUDA-Graph safe):
//      Supports BOTH 125B (`Hq=24, Hkv=2, GQA=12` -> 1 CTA x 384 threads!) AND mini (`Hq=4, Hkv=2, GQA=2` -> 64 threads!).
//      Pass contiguous BF16 `gate [B, Hq, 256]` OR `gate == nullptr` + interleaved FP16 `qg_raw [B, Hq, 2, 256]`.
//      `d_sparse_blocks` has row stride `idx_budget_blocks + 1` (e.g., 513 on 125B, 5 on mini).
extern void launch_fn_batch_qsa_k4v4_decode(
    const __nv_bfloat16*           Q,                   // [B, Hq, 256] BF16
    const __nv_bfloat16*           gate,                // optional [B, Hq, 256] BF16 (nullptr to use qg_raw_interleaved)
    const __half*                  qg_raw_interleaved,  // optional [B, Hq, 2, 256] FP16 (used if gate == nullptr)
    const FlashNextBatchQsaKvDesc& kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot,       // [B] (< 0 -> zeros Y[r])
    const int32_t*                 d_row_pos,           // [B]
    const int32_t*                 d_sparse_blocks,     // optional [B, idx_budget_blocks + 1] (nullptr -> dense)
    int                            idx_budget_blocks,   // 512 on 125B, 4 on mini (dense bypass when nb_vis <= this)
    void*                          split_scratch,       // optional Split-KV partials buffer (nullptr -> S=1)
    size_t                         split_scratch_bytes,
    int                            max_splits,
    __nv_bfloat16*                 Y,                   // [B, Hq, 256] BF16
    int B, int Hq, int Hkv,
    cudaStream_t stream = nullptr);

// 15b. Batched QSA K4V4 Varlen Prefill Attention + Inverse WHT-256 + Sigmoid Gate:
extern void launch_fn_batch_qsa_k4v4_varlen_prefill(
    const __nv_bfloat16*           Q,                   // [n_rows, Hq, 256] BF16
    const __nv_bfloat16*           gate,                // optional [n_rows, Hq, 256] BF16
    const __half*                  qg_raw_interleaved,  // optional [n_rows, Hq, 2, 256] FP16
    const FlashNextBatchQsaKvDesc& kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot,       // [n_rows] (< 0 -> zeros Y[r])
    const int32_t*                 d_row_pos,           // [n_rows]
    const int32_t*                 d_sparse_blocks,     // optional [n_rows, idx_budget_blocks + 1]
    int                            idx_budget_blocks,
    void*                          split_scratch,
    size_t                         split_scratch_bytes,
    int                            max_splits,
    __nv_bfloat16*                 Y,                   // [n_rows, Hq, 256] BF16
    int n_rows, int Hq, int Hkv,
    cudaStream_t stream = nullptr);

// Sizing helper for Split-KV partial scratch buffer (`part_m`, `part_l`, `part_o` for D=256).
extern size_t fn_batch_qsa_split_scratch_bytes(int max_rows, int Hq, int max_splits) noexcept;

// ============================================================================
// Group D — Emit Gather, Sparse Penalties, Sampler & Solo Migration (Kernels 16..17)
// ============================================================================

// 16. Gather `n_emit <= 64` 4-stream HC rows `X_hc4[emit_row_idx[e], 0..3, :] -> X_emit_hc4[e, 0..3, :]`.
//     Zeros emit row `e` when `d_emit_slot_id[e] < 0`.
extern void launch_fn_batch_gather_emit_hc4(
    const __nv_bfloat16* X_hc4,          // [n_rows, 4, H]
    const int32_t*       d_emit_row_idx, // [n_emit]
    const int32_t*       d_emit_slot_id, // [n_emit] (< 0 -> zero row)
    __nv_bfloat16*       X_emit_hc4,     // [n_emit, 4, H]
    int n_emit, int H,
    cudaStream_t stream = nullptr);

// 17a. In-place Sparse CSR Penalty Pass on `Logits[n_emit, V]` (CUDA-Graph safe!).
//      Skips row if `emit_slot_id[e] < 0 || use_pen[e] == 0 || temp <= 0 || top_k <= 1`.
//      Exact solo order: `repetition_penalty` -> `presence_penalty + frequency_penalty * count`.
extern void launch_fn_batch_apply_sparse_penalties(
    float*                                  Logits,         // [n_emit, V] updated in-place
    const FlashNextBatchSampleParamsDevice* d_params,       // [n_emit]
    const int32_t*                          d_emit_slot_id, // [n_emit] (< 0 -> skip)
    const FlashNextBatchSparsePenalties&    penalties,
    int n_emit, int V,
    cudaStream_t stream = nullptr);

// 17b. Batched 2-Stage Per-Row Sampler (CUDA-Graph safe!):
//      `blk_val` & `blk_idx` MUST each hold at least `n_emit * 64 * 64` (`n_emit * 4096`) elements!
//      Exact parity with solo `fn_sample_topk_kernel`: greedy tie-break (val DESC, tok ASC), Top-K (<=64),
//      `min_p`, `top_p`, and Philox4x32-10 `(seed, abs_pos, token_id)` Gumbel-max! Writes `-1` for dummy rows.
extern void launch_fn_batch_sample(
    const float*                            Logits,            // [n_emit, V]
    float*                                  blk_val,           // [n_emit, 64, 64] scratch
    int32_t*                                blk_idx,           // [n_emit, 64, 64] scratch
    const FlashNextBatchSampleParamsDevice* d_params,          // [n_emit]
    const int32_t*                          d_emit_pos,        // optional [n_emit] (overrides params[e].pos)
    const int32_t*                          d_emit_slot_id,    // [n_emit] (< 0 -> writes -1)
    int32_t*                                out_tokens,        // [n_emit]
    int32_t*                                out_tokens_mapped, // optional [n_emit] zero-copy mapped host out
    int n_emit, int V,
    cudaStream_t stream = nullptr);

// 17c. Solo -> Paged K4V4 QSA KV + Indexer K + 3-row Partial `idx_k_raw` Migration (`c=1 -> c=2` Promotion):
//      Copies cold K4V4 pages, quantizes live rolling FP16 `K_tail`/`V_tail` pages inline via exact WHT-256+INT4,
//      copies complete Indexer K blocks, and copies `committed_pos & 3` partial `k_raw_cache` rows into Slot[0] slab!
extern void launch_fn_migrate_solo_qsa_kv_to_paged(
    const FlashNextSoloQsaLayerSrc*    d_solo_layers,     // [n_qsa_layers] device array
    const FlashNextBatchQsaKvDesc&     kv_desc,
    const FlashNextBatchStateSlabDesc& slab,
    int32_t                            slot_id,           // 0
    int32_t                            committed_pos,     // total valid solo tokens [0 .. committed_pos - 1]
    int32_t                            Hkv,
    int32_t                            idx_head_dim,      // 128
    int32_t                            idx_raw_ring_mask, // solo's raw_ring_cap - 1
    int32_t                            k4v4_tail_pages,   // solo's tail_pages (0 if disabled)
    cudaStream_t                       stream = nullptr);

// ============================================================================
// Group E — PR #39 Batched DFlash-2 Speculation Launchers (`c = 2..8`, `T <= 32`)
// ============================================================================

// 18. Compact accepted multi-tap rows `[T_verify, row_elems] -> [T_acc, row_elems]` BF16 (0 B SMEM).
extern void launch_fn_batch_compact_taps(
    const __nv_bfloat16* tap_src,
    const int32_t*       src_rows,
    __nv_bfloat16*       tap_dst,
    int T_acc, int row_elems,
    cudaStream_t stream = nullptr);

// Frozen `kernels/dflash2_batch_drafter.cuh` wrappers (compiled in `flash_next_batch_kernels.cu`).
extern void launch_fn_dflash2_batch_pack_draft_inputs(
    const int32_t* seq_anchor_tok,
    const int32_t* seq_start_pos,
    const int32_t* seq_row_start,
    int32_t*       out_tok_ids,
    int32_t*       out_abs_pos,
    int n_seqs, int T_draft, int32_t mask_token_id,
    cudaStream_t stream = nullptr);

extern void launch_fn_dflash2_batch_embed_norm0(
    const __nv_bfloat16* W_embed,
    const float*         norm0_w,
    const int32_t*       tok_ids,
    __nv_bfloat16*       H_out,
    __nv_bfloat16*       X_norm_out,
    int T_draft, int H, int V, float eps,
    cudaStream_t stream = nullptr);

extern void launch_fn_dflash2_batch_ingest_ctx_kv_varlen(
    const __nv_bfloat16*            KV_ctx_all,
    const FlashNextDFlash2IngestDesc& desc,
    void* const*                    d_slot_kv_ptrs,
    const int32_t*                  seq_slot_id,
    const int32_t*                  seq_row_start,
    const int32_t*                  seq_start_pos,
    int n_seqs, int T_acc,
    cudaStream_t stream = nullptr);

extern void launch_fn_dflash2_batch_dyn_conv_varlen(
    const __nv_bfloat16* X,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta,
    __nv_bfloat16*       Y,
    const int32_t*       seq_row_start,
    int n_seqs, int T_draft, int H, int conv_group_size, int side, int k_conv,
    cudaStream_t stream = nullptr);

extern void launch_fn_dflash2_batch_qkv_prep_block(
    const __nv_bfloat16* QKV_block,
    const float*         q_norm_w,
    const float*         k_norm_w,
    const int32_t*       row_abs_pos,
    __nv_bfloat16*       Q_out,
    __nv_bfloat16*       K_out,
    __nv_bfloat16*       V_out,
    int T_draft, int Hq, int Hkv, float rope_theta, float eps,
    bool apply_rope = true,
    cudaStream_t stream = nullptr);

extern void launch_fn_dflash2_batch_swa_attn_varlen(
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
    const int32_t* seq_kv_pos_base = nullptr);

extern void launch_fn_dflash2_batch_conv_res_norm_bf16(
    const __nv_bfloat16* X_in,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta,
    __nv_bfloat16*       H_res,
    const float*         norm_w,
    __nv_bfloat16*       X_norm_out,
    const int32_t*       seq_row_start,
    int n_seqs, int T_draft, int H, int conv_group_size, int side, float eps, int k_conv = 2,
    bool compact_skip_anchors = false,
    cudaStream_t stream = nullptr);

extern void launch_fn_dflash2_batch_selector_topk(
    const float*         U_logits,
    float*               blk_val_scratch,
    int32_t*             blk_idx_scratch,
    float*               cand_unary,
    int32_t*             cand_ids,
    int T_scored, int K_sel, int V,
    cudaStream_t stream = nullptr,
    const int32_t* vocab_ids = nullptr,
    const __nv_bfloat16* succ_cb_prefetch = nullptr,
    int R_prefetch = 0);

extern void launch_fn_dflash2_batch_selector_walk(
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
    cudaStream_t stream = nullptr);

extern void launch_fn_dflash2_batch_extract_draft_tokens(
    const int32_t* seq_anchor_tok,
    const int32_t* seq_row_start,
    const int32_t* draft_toks_in,
    int32_t*       out_verify_tok,
    int n_seqs, int T_verify,
    bool input_is_compacted = true,
    const int32_t* vocab_ids = nullptr,
    cudaStream_t stream = nullptr);

// ============================================================================
// Group F — Track D3b (`A7-v2`) Batched Cold-KV + DeepSelect v2 + StrideKV (`c=2..64`)
// ============================================================================

struct FlashNextBatchColdKvDesc {
    uint8_t*       d_hot_kv      = nullptr; // [hot_pages, Hkv, 128, 1024 B] VRAM Hot-LRU
    float*         d_hot_sc      = nullptr; // [hot_pages, Hkv, 128, 8 f32]  VRAM Hot-LRU scales
    uint8_t*       d_host_kv_uva = nullptr; // [max_blocks, Hkv, 1024 B]     Host-RAM UVA
    float*         d_host_sc_uva = nullptr; // [max_blocks, Hkv, 8 f32]      Host-RAM UVA scales
    const int32_t* d_blk_to_slot = nullptr; // [max_blocks]                  DeepSelect v2 directory
    int32_t        hot_cap       = 0;
    int32_t        max_blocks    = 0;
    int32_t        Hkv           = 2;
};
static_assert(std::is_standard_layout_v<FlashNextBatchColdKvDesc>);

// F1. QSA Norm+RoPE + Cold-KV K4V4 Scatter directly into Host-RAM UVA at `global_blk = phys_page*128 + blk_in_page`
//     (mirror-writes to GPU Hot-LRU if `d_blk_to_slot[global_blk] >= 0` -> 100% Read-Only Hot-LRU, 0 dirty evictions!)
extern void launch_fn_batch_qsa_norm_rope_scatter_k4v4_cold(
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
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr);

// F2. Batched Indexer Q Norm+RoPE with L-3 `0.5` rotated-Q lerp (`lerp_prev=true`) OR Layer-L true-Q save (`save_prev=true`)
extern void launch_fn_batch_qsa_idx_q_norm_rope_lerp(
    const __half*  qk_raw,
    const float*   q_norm_w,
    const int32_t* d_row_to_slot,
    const int32_t* d_row_pos,
    int32_t*       Q_i8x4,
    float*         Q_sc,
    __half*        d_q_prev_slots,       // [max_slots, H_idx, D_idx] FP16
    int32_t*       d_q_prev_valid_slots, // [max_slots] int32
    int n_rows, int H_idx, int D_idx,
    float rope_theta, float eps,
    bool lerp_prev, bool save_prev,
    cudaStream_t stream = nullptr);

// F3. Batched L-3 Adaptive Residency Bonus over FP16 paged scores (`sub[2..3]` in VRAM, `d_blk_to_slot` global check!)
extern void launch_fn_batch_qsa_idx_add_residency_paged(
    __half*                        d_scores_fp16,
    const FlashNextBatchQsaKvDesc& kv_desc,
    const int32_t*                 d_blk_to_slot,
    const float*                   d_price,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    int n_rows, int scores_stride, int max_blocks,
    int idx_budget, float base_scale,
    cudaStream_t stream = nullptr);

// F4. Map per-row logical block IDs `[n_rows, sblk_stride]` -> global UVA block IDs `phys_page*128 + blk_in_page`
//     (and populate `d_row_valid_k[r]`) so DeepSelectV2 shares 1 Hot-LRU + CoW deduplication across all batch slots!
extern void launch_fn_batch_qsa_idx_map_to_global_blks(
    const int32_t*                 d_sparse_blocks, // [n_rows, sblk_stride]
    const FlashNextBatchQsaKvDesc& kv_desc,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    int32_t*                       d_global_blks,   // [n_rows, sblk_stride]
    int32_t*                       d_row_valid_k,   // [n_rows]
    int n_rows, int sblk_stride, int B_budget, int max_blocks,
    cudaStream_t stream = nullptr);

// F5. Layer-L Cold-Skipping Resident Paged Scorer (checks `d_blk_to_slot[global_blk] >= 0` BEFORE loading `sub[2..3]`,
//     always scores self-block `pos >> 2`, writes `-INF` for cold entries, 0 B spills!)
extern void launch_fn_batch_qsa_idx_score_resident_paged(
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
    cudaStream_t stream = nullptr);

// F6. Batched Cold-KV QSA K4V4 Decode / Varlen Prefill Attention (reads GPU Hot-LRU via `d_hot_slots` or
//     `d_blk_to_slot[global_blk]`, with automatic Host-RAM UVA fallback for freshly written self-blocks!)
extern void launch_fn_batch_qsa_k4v4_decode_cold(
    const __nv_bfloat16*            Q,
    const __nv_bfloat16*            gate,
    const __half*                   qg_raw_interleaved,
    const FlashNextBatchQsaKvDesc&  kv_desc,
    const FlashNextBatchColdKvDesc& cold_desc,
    const int32_t*                  d_row_to_slot,
    const int32_t*                  d_row_pos,
    const int32_t*                  d_sparse_blocks,   // optional [n_rows, idx_budget_blocks + 1]
    const int32_t*                  d_sparse_hot_slots,// optional [n_rows, idx_budget_blocks + 1]
    int                             idx_budget_blocks,
    void*                           split_scratch,
    size_t                          split_scratch_bytes,
    int                             max_splits,
    __nv_bfloat16*                  Y,
    int n_rows, int Hq, int Hkv,
    cudaStream_t stream = nullptr);

// F7. Batched StrideKV commit/patch: on even steps saves `d_cur_sparse_blks -> d_prev_sparse_blks`;
//     on odd steps keeps `d_prev_sparse_blks` and patches slot `B_budget` with current `pos >> 2`!
extern void launch_fn_batch_stride_patch_tail_blk(
    const FlashNextBatchQsaKvDesc& kv_desc,
    const int32_t*                 d_blk_to_slot,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    const int32_t*                 d_cur_sparse_blks,  // optional [n_rows, B_budget + 1]
    int32_t*                       d_prev_sparse_blks, // [n_rows, B_budget + 1]
    int32_t*                       d_prev_hot_slots,   // optional [n_rows, B_budget + 1]
    int n_rows, int B_budget, int max_blocks,
    int stride_s, const int32_t* d_step_idx,
    cudaStream_t stream = nullptr);

// F8. Solo -> Batch Cold-KV Slot[0] Migration (copies solo UVA K4V4 + quantizes live FP16 K_tail/V_tail -> batch UVA,
//     plus copies Indexer K blocks into paged `sub[2..3]` and 3-row partial `slab.idx_k_raw`!)
extern void launch_fn_migrate_solo_qsa_kv_to_paged_cold(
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
    cudaStream_t                       stream = nullptr);

// YaRN RoPE constant-memory initializer for batched kernels (`factor <= 1.0f` disables YaRN)
extern cudaError_t set_yarn_rope_params(float rope_theta, float factor, int orig_max_pos);

} // namespace optc::fn_batch
