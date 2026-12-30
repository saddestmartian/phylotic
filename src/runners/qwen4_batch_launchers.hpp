#pragma once
// Internal Pure-C++20 Launcher Interface for Qwen4 Continuous Batching (`c=2..64`)
// (`src/runners/qwen4_batch_launchers.hpp`)
//
// ZERO `kernels/*.cuh` includes — allows `qwen4_runner.cpp` and `include/optc/engine.hpp`
// to compile cleanly with host C++20 while `src/runners/qwen4_batch_kernels.cu` compiles
// all sm_120a batched CUDA kernels under `-rdc=false` (zero LNK2005, 0 B spill/stack).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace optc::q4_batch {

// ============================================================================
// Compile-Time Constants & Enums (ABI-checked via static_assert in .cu)
// ============================================================================
static constexpr int kQwen4BatchMaxSlots           = 64;
static constexpr int kQwen4BatchMaxSubTensors      = 4;
static constexpr int kQwen4BatchMaxTokBudget       = 4096;
static constexpr int kQwen4BatchKvPageTokens       = 512;
static constexpr int kQwen4BatchIdxBlockTokens     = 4;
static constexpr int kQwen4BatchIdxBlocksPerPage   = 128; // 512 / 4
static constexpr int kQwen4BatchIdxBudgetBlocks    = 512; // 2048 / 4
static constexpr int kQwen4BatchIdxScoreTileRows   = 64;  // Bounded dBatchIdxScores tile width
static constexpr int kQwen4BatchGraphPenEntriesCap = 65536;
static constexpr int kQwen4BatchSamplerStage1Blks  = 64;
static constexpr int kQwen4BatchSamplerMaxTopK     = 64;
static constexpr int kQwen4BatchNumBuckets         = 11;
static constexpr int kQwen4BatchBuckets[kQwen4BatchNumBuckets] = {
    1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64
};

enum Qwen4BatchKvMode : int32_t {
    QWEN4_KV_BF16 = 0,
    QWEN4_KV_K8V8 = 1,
    QWEN4_KV_K4V4 = 2,
};

// ============================================================================
// POD Descriptors (ABI-checked against `optc::PagedKvDeviceView` & kernel views)
// ============================================================================

// ABI-identical mirror of `optc::PagedKvDeviceView` (`include/optc/paged_kv_pool.hpp`).
// Verified with `static_assert` on sizeof/alignof/every field offset in `qwen4_batch_kernels.cu`.
struct Qwen4BatchQsaKvDesc {
    uint8_t* pool_base          = nullptr;
    int32_t* d_block_tables     = nullptr; // [max_slots, bt_stride]
    int32_t  bt_stride          = 0;       // max_pages_per_slot
    int32_t  max_slots          = 0;
    int32_t  num_layers         = 0;       // n_qsa_layers (10 on 35B, 1 on mini_m8)
    int32_t  page_tokens        = kQwen4BatchKvPageTokens; // 512
    int32_t  num_sub_tensors    = 0;       // 4 (KV0, KV1, idx_K_i8, idx_K_sc) or 2
    uint64_t page_stride_bytes  = 0;
    uint64_t layer_stride_bytes = 0;
    uint64_t sub_offsets[kQwen4BatchMaxSubTensors] = {0, 0, 0, 0};
    uint64_t sub_bytes[kQwen4BatchMaxSubTensors]   = {0, 0, 0, 0};
};

// Per-slot contiguous 256B-aligned recurrent state slab descriptor (`LazySlotStateSlab`).
// Slot[0] zero-copy aliases solo's contiguous recurrent region inside `rt.arena`.
struct Qwen4BatchStateSlabDesc {
    void* const* d_slot_ptrs           = nullptr; // device array [max_slots] -> slot base ptr
    size_t       off_gdn_S             = 0;       // 0
    size_t       gdn_s_layer_bytes     = 0;       // Hv * 128 * 128 * 4 (2,097,152 B on 35B)
    size_t       off_gdn_conv          = 0;       // n_gdn * gdn_s_layer_bytes
    size_t       gdn_conv_layer_bytes  = 0;       // C_qkv * 3 * 2 (49,152 B on 35B)
    size_t       off_ple_conv          = 0;       // off_gdn_conv + n_gdn * gdn_conv_layer_bytes
    size_t       off_idx_k_raw         = 0;       // off_ple_conv + ple_conv_bytes
    size_t       idx_k_raw_layer_bytes = 0;       // 4 * D_idx * 4 (2,048 B on 35B)
    int32_t      n_gdn_layers          = 0;       // 30 on 35B, 3 on mini_m8
    int32_t      n_qsa_layers          = 0;       // 10 on 35B, 1 on mini_m8
    int32_t      max_slots             = kQwen4BatchMaxSlots;
    int32_t      gdn_s_fp16            = 0;       // Wave D1b Q-D1: 1 => FP16 (__half2) GDN S storage (30 MiB/slot, FP32 in-reg)
};

// Device-resident per-step metadata uploaded once per batch step (fixed address for bucketed CUDA Graphs).
struct alignas(64) Qwen4BatchStepMetaDevice {
    int32_t row_to_slot[kQwen4BatchMaxTokBudget];   // slot_id in [0..max_slots-1], or -1 for dummy padded row
    int32_t row_pos[kQwen4BatchMaxTokBudget];       // absolute token position in slot's sequence
    int32_t seq_slot_id[kQwen4BatchMaxSlots];       // varlen prefill: slot_id per sequence q (-1 = dummy)
    int32_t seq_row_start[kQwen4BatchMaxSlots + 1]; // varlen prefill: CSR row offsets [0..n_seqs]
    int32_t emit_row_idx[kQwen4BatchMaxSlots];      // varlen prefill: row index in [0..n_rows-1] to emit
    int32_t emit_slot_id[kQwen4BatchMaxSlots];      // emit slot_id (or -1 if dummy)
    int32_t emit_pos[kQwen4BatchMaxSlots];          // emit abs_pos for Philox4x32-10 RNG
    int32_t n_rows;
    int32_t n_seqs;
    int32_t n_emit;
    int32_t pad0;
};

// Per-emit-row sampling parameters matching solo `kernels/sampler.cuh` parity.
struct Qwen4BatchSampleParamsDevice {
    float    temperature        = 0.0f;
    float    top_p              = 1.0f;
    float    min_p              = 0.0f;
    float    presence_penalty   = 0.0f;
    float    frequency_penalty  = 0.0f;
    float    repetition_penalty = 1.0f;
    int32_t  top_k              = 1;
    int32_t  pos                = 0;    // absolute token position for Philox4x32-10 parity
    uint64_t seed               = 0ULL;
};

// Sparse CSR penalty entry (replaces dense [64, V] table).
struct Qwen4SparsePenaltyEntry {
    int32_t token_id = -1;
    int32_t count    = 0;
};

struct Qwen4BatchSparsePenalties {
    const Qwen4SparsePenaltyEntry* entries     = nullptr; // Flat CSR array of (token_id, count)
    const int32_t*                 row_offsets = nullptr; // [n_emit + 1] CSR offsets
    const int32_t*                 use_pen     = nullptr; // [n_emit] 0 or 1
};

// Per-QSA-layer solo source pointers for `c=1 -> c=2` Slot[0] migration.
struct Qwen4SoloQsaLayerSrc {
    const uint8_t* kv_a         = nullptr; // solo K_pages_bf16, KV_pages_k8v8, or KV_pages_k4v4
    const uint8_t* kv_b         = nullptr; // solo V_pages_bf16, or KV_pages_sc
    const int32_t* idx_k_i8     = nullptr; // solo qsa_idx_K_i8[qi] (nullable if !any_qsa_idx)
    const float*   idx_k_sc     = nullptr; // solo qsa_idx_K_sc[qi] (nullable if !any_qsa_idx)
    const float*   idx_k_raw    = nullptr; // solo qsa_idx_K_raw[qi] (nullable if !any_qsa_idx)
    const __half*  k4_k_tail    = nullptr; // solo qsa_K_tail[qi] (nullable if tail_pages == 0)
    const __half*  k4_v_tail    = nullptr; // solo qsa_V_tail[qi] (nullable if tail_pages == 0)
    const int32_t* k4_tail_pids = nullptr; // solo qsa_tail_page_ids[qi] (nullable if tail_pages == 0)
};

// Track D3b A2: Per-QSA-layer Batched Cold-KV descriptor (VRAM Hot-LRU + Zero-Copy Host-RAM UVA).
struct Qwen4BatchColdKvDesc {
    uint8_t*         d_hot_kv      = nullptr; // [hot_pages, Hkv, 128, 2048|1024 B] VRAM Hot-LRU
    float*           d_hot_sc      = nullptr; // [hot_pages, Hkv, 128, 8]           VRAM Hot-LRU scales
    uint8_t*         d_host_kv_uva = nullptr; // [max_blocks, Hkv, 2048|1024 B]     Zero-copy Host-RAM UVA
    float*           d_host_sc_uva = nullptr; // [max_blocks, Hkv, 8]               Zero-copy Host-RAM UVA scales
    const int32_t*   d_blk_to_slot = nullptr; // [max_blocks] -> hot_slot [0..hot_cap-1] or -1
    int32_t          hot_cap       = 0;
    int32_t          max_blocks    = 0;
    int32_t          Hkv           = 2;
    Qwen4BatchKvMode kv_mode       = QWEN4_KV_K8V8;
};

// ============================================================================
// Group A — Batched Layer-1 PLE Dilated Conv1d (Kernels 1 & 2)
// ============================================================================

// 1. Batched Decode (`B <= 64`, CUDA-Graph safe, dummy-row invariant):
//    Updates X_hc4[r, c] += gv_raw[r, c] + silu(dilated_conv(gv_norm, state[slot])) and shifts state[slot].
void launch_qwen4_batch_ple_dilated_conv_decode(
    const __nv_bfloat16*           gv_raw,        // [B, C] (C = 4 * H)
    const __nv_bfloat16*           gv_norm,       // [B, C]
    const Qwen4BatchStateSlabDesc& slab,
    const __nv_bfloat16*           conv_w,        // [C, 4]
    __nv_bfloat16*                 X_hc4,         // [B, C] updated in-place
    const int32_t*                 d_row_to_slot, // [B] (< 0 -> no-op)
    int B, int C, int dilation,
    cudaStream_t stream = nullptr);

// 2. Batched Varlen Prefill / Spec Verify (`T <= 512`, `n_seqs <= 64`):
//    Loads h[12] once per sequence, streams [seq_row_start[q] .. seq_row_start[q+1]), writes final state once
//    unless `spec_read_only == true` (in which case `slab.ple_conv` is untouched and `d_ple_conv_in_cache` saves inputs).
void launch_qwen4_batch_ple_dilated_conv_varlen(
    const __nv_bfloat16*           gv_raw,          // [n_rows, C]
    const __nv_bfloat16*           gv_norm,         // [n_rows, C]
    const Qwen4BatchStateSlabDesc& slab,
    const __nv_bfloat16*           conv_w,          // [C, 4]
    __nv_bfloat16*                 X_hc4,           // [n_rows, C] updated in-place
    const int32_t*                 d_seq_slot_id,   // [n_seqs] (< 0 -> no-op)
    const int32_t*                 d_seq_row_start, // [n_seqs + 1]
    int n_seqs, int C, int dilation,
    cudaStream_t stream = nullptr,
    bool spec_read_only = false,
    __nv_bfloat16* d_ple_conv_in_cache = nullptr);

// 2b. Post-Verify PLE Dilated Conv1d Selective Commit (0 B SMEM, shifts exact a_i rows per sequence).
void launch_qwen4_batch_ple_spec_commit(
    const __nv_bfloat16*           d_ple_conv_in_cache, // [n_rows, C]
    const Qwen4BatchStateSlabDesc& slab,
    const int32_t*                 d_seq_slot_id,       // [n_seqs]
    const int32_t*                 d_seq_row_start,     // [n_seqs + 1]
    const int32_t*                 d_seq_n_commit,      // [n_seqs]
    int n_seqs, int C,
    cudaStream_t stream = nullptr);

// ============================================================================
// Group B — Batched GDN Conv1d + SiLU + L2-Norm & Recurrence (Kernels 3..6)
// ============================================================================

// 3. Batched GDN QKVZ Split + Causal Conv1d(k=4) + SiLU + Q/K L2-Norm Decode (`B <= 64`, CUDA-Graph safe).
void launch_qwen4_batch_gdn_conv_silu_l2norm_decode(
    const __nv_bfloat16*           qkvz_in,       // [B, C_qkv + C_v]
    const Qwen4BatchStateSlabDesc& slab,
    int                            gdn_layer_idx, // [0 .. n_gdn_layers - 1]
    const __nv_bfloat16*           conv_w,        // [C_qkv, 4]
    __nv_bfloat16*                 Q,             // [B, Hk, 128]
    __nv_bfloat16*                 K,             // [B, Hk, 128]
    __nv_bfloat16*                 V,             // [B, Hv, 128]
    __nv_bfloat16*                 Z,             // [B, Hv, 128]
    const int32_t*                 d_row_to_slot, // [B] (< 0 -> no-op)
    int B, int Hk, int Hv,
    float eps = 1e-6f,
    cudaStream_t stream = nullptr);

// 4. Batched GDN QKVZ Split + Causal Conv1d(k=4) + SiLU + Q/K L2-Norm Varlen Prefill / Spec Verify (`T <= 512`).
void launch_qwen4_batch_gdn_conv_silu_l2norm_varlen(
    const __nv_bfloat16*           qkvz_in,         // [n_rows, C_qkv + C_v]
    const Qwen4BatchStateSlabDesc& slab,
    int                            gdn_layer_idx,   // [0 .. n_gdn_layers - 1]
    const __nv_bfloat16*           conv_w,          // [C_qkv, 4]
    __nv_bfloat16*                 Q,               // [n_rows, Hk, 128]
    __nv_bfloat16*                 K,               // [n_rows, Hk, 128]
    __nv_bfloat16*                 V,               // [n_rows, Hv, 128]
    __nv_bfloat16*                 Z,               // [n_rows, Hv, 128]
    const int32_t*                 d_seq_slot_id,   // [n_seqs] (< 0 -> no-op)
    const int32_t*                 d_seq_row_start, // [n_seqs + 1]
    int n_seqs, int Hk, int Hv,
    float eps = 1e-6f,
    cudaStream_t stream = nullptr,
    bool spec_read_only = false,
    __nv_bfloat16* spec_conv_in_dst = nullptr);

// 5. Batched GDN Delta-Rule Decode Step + RMSNorm + Output Gate (+ optional WHT-64 FP16 output).
//    Exact 256T paired-row `s_reg[64]` FP32 parity with solo `fused_gdn_step_norm_kernel`, 0 B spill!
void launch_qwen4_batch_gdn_decode_step(
    const Qwen4BatchStateSlabDesc& slab,
    int                            gdn_layer_idx,
    const __nv_bfloat16*           Q,             // [B, Hk, 128]
    const __nv_bfloat16*           K,             // [B, Hk, 128]
    const __nv_bfloat16*           V,             // [B, Hv, 128]
    const __nv_bfloat16*           Z,             // [B, Hv, 128]
    const float*                   decay,         // [B, Hv]
    const float*                   beta,          // [B, Hv]
    const float*                   gamma,         // [128]
    __nv_bfloat16*                 Y,             // [B, Hv, 128] BF16 (or __half* if do_wht64)
    const int32_t*                 d_row_to_slot, // [B] (< 0 -> zero Y[b], untouched state)
    int B, int Hk, int Hv,
    bool use_sigmoid = true,
    bool do_wht64    = false,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr);

// 6. Batched GDN Varlen Prefill / Spec Verify Recurrence + RMSNorm + Output Gate (+ optional WHT-64 FP16 output).
//    Loads S[slot, gi, hv] ONCE into registers, loops over sequence's tokens, writes S ONCE at end (unless `spec_read_only`)!
void launch_qwen4_batch_gdn_varlen_prefill(
    const Qwen4BatchStateSlabDesc& slab,
    int                            gdn_layer_idx,
    const __nv_bfloat16*           Q,               // [n_rows, Hk, 128]
    const __nv_bfloat16*           K,               // [n_rows, Hk, 128]
    const __nv_bfloat16*           V,               // [n_rows, Hv, 128]
    const __nv_bfloat16*           Z,               // [n_rows, Hv, 128]
    const float*                   decay,           // [n_rows, Hv]
    const float*                   beta,            // [n_rows, Hv]
    const float*                   gamma,           // [128]
    __nv_bfloat16*                 Y,               // [n_rows, Hv, 128] BF16 (or __half* if do_wht64)
    const int32_t*                 d_seq_slot_id,   // [n_seqs] (< 0 -> zero rows, untouched state)
    const int32_t*                 d_seq_row_start, // [n_seqs + 1]
    int n_seqs, int Hk, int Hv,
    bool use_sigmoid = true,
    bool do_wht64    = false,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr,
    bool spec_read_only = false);

// 6b. Fused GDN Post-Verify Selective Commit (ALL n_gdn_layers x n_seqs x Hv, S + conv, 0 B SMEM).
void launch_qwen4_batch_gdn_spec_commit(
    const Qwen4BatchStateSlabDesc& slab,
    const __nv_bfloat16*           spec_gdn_K_all,       // [n_gdn, spec_T_stride, Hk, 128]
    const __nv_bfloat16*           spec_gdn_V_all,       // [n_gdn, spec_T_stride, Hv, 128]
    const float*                   spec_gdn_dec_all,     // [n_gdn, spec_T_stride, Hv]
    const float*                   spec_gdn_beta_all,    // [n_gdn, spec_T_stride, Hv]
    const __nv_bfloat16*           spec_gdn_conv_in_all, // [n_gdn, spec_T_stride, C_qkv]
    const int32_t*                 d_seq_slot_id,        // [n_seqs]
    const int32_t*                 d_seq_row_start,      // [n_seqs + 1]
    const int32_t*                 d_seq_n_commit,       // [n_seqs]
    int spec_T_stride, int n_seqs, int n_gdn_layers, int Hk, int Hv,
    cudaStream_t stream = nullptr);

// 6c. Wave D1b Lever Q-D1: Solo FP32 recurrent state -> Slot[0] FP16 batch slab migration
//     Converts solo `gdn_S_all` FP32 -> clamped FP16 in `slab.gdn_s_fp16_ptr(slot_id, gi)` AND copies
//     `gdn_conv_all` + `ple_conv` into `slab` so `supports_solo_promotion` stays ON with 0 TTFT stall!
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
    cudaStream_t                   stream = nullptr);

// ============================================================================
// Group C — Batched QSA Paged KV Scatter, Indexer & Attention (Kernels 7..12)
// ============================================================================

// 7. Unified QSA QK-RMSNorm + Partial IMRoPE(64) + Paged KV Scatter (`BF16`/`K8V8`/`K4V4`, D=256).
//    Skips rows with `d_row_to_slot[r] < 0` cleanly (never touches `d_block_tables` or `pool_base`).
void launch_qwen4_batch_qsa_norm_rope_scatter(
    const __nv_bfloat16*       QG_in,         // [n_rows, 2*Hq*256] (Q in [0..C_q), Gate in [C_q..2*C_q))
    const __nv_bfloat16*       KV_in,         // [n_rows, 2*Hkv*256] (K in [0..C_kv), V in [C_kv..2*C_kv))
    __nv_bfloat16*             Q_out,         // [n_rows, Hq, 256]
    const float*               q_gamma,       // [256]
    const float*               k_gamma,       // [256]
    const Qwen4BatchQsaKvDesc& kv_desc,
    int                        qsa_layer_idx, // [0 .. n_qsa_layers - 1]
    const int32_t*             d_row_to_slot, // [n_rows]
    const int32_t*             d_row_pos,     // [n_rows]
    int n_rows, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr);

// 8. Batched QSA Indexer Q RMSNorm + Partial IMRoPE(64) + Symmetric INT8 Quantization (`D_idx=128`).
void launch_qwen4_batch_qsa_idx_q_norm_rope(
    const __nv_bfloat16* QK_raw,        // [n_rows, (H_idx + 1) * D_idx]
    const float*         q_norm_w,      // [D_idx]
    const int32_t*       d_row_to_slot, // [n_rows] (< 0 -> skip)
    const int32_t*       d_row_pos,     // [n_rows]
    int32_t*             Q_i8x4,        // [n_rows, H_idx, D_idx / 4]
    float*               Q_sc,          // [n_rows, H_idx]
    int n_rows, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr);

// 9a. Batched QSA Indexer K Pack — Decode (`B <= 64`, CUDA-Graph safe):
//     Stores raw K into `slab.idx_k_raw[slot, qi, pos&3]`, packs mean-compressed INT8 block into paged `sub[2..3]`.
void launch_qwen4_batch_qsa_idx_k_pack_decode(
    const __nv_bfloat16*           QK_raw,        // [B, (H_idx + 1) * D_idx]
    const float*                   k_norm_w,      // [D_idx]
    const Qwen4BatchStateSlabDesc& slab,
    const Qwen4BatchQsaKvDesc&     kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot, // [B]
    const int32_t*                 d_row_pos,     // [B]
    int B, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr);

// 9b. Batched QSA Indexer K Pack — Varlen Prefill / Spec Verify (`T <= 512`, `n_seqs <= 64`):
//     Packs every touched 4-token block into paged `sub[2..3]` and optionally updates `slab.idx_k_raw`.
void launch_qwen4_batch_qsa_idx_k_pack_varlen(
    const __nv_bfloat16*           QK_raw,          // [n_rows, (H_idx + 1) * D_idx]
    const float*                   k_norm_w,        // [D_idx]
    const Qwen4BatchStateSlabDesc& slab,
    const Qwen4BatchQsaKvDesc&     kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_seq_slot_id,   // [n_seqs]
    const int32_t*                 d_seq_row_start, // [n_seqs + 1]
    const int32_t*                 d_row_pos,       // [n_rows]
    int n_seqs, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr,
    bool save_trailing_raw = true,
    float* spec_idx_k_raw_dst = nullptr);

// 9d. Post-Verify QSA Indexer Selective Commit across ALL QSA layers & seqs:
//     Repacks completed 4-token blocks in [start_pos .. start_pos + a_i - 1] and updates `slab.idx_k_raw[slot, qi]`.
void launch_qwen4_batch_qsa_idx_k_spec_commit(
    const float*                   spec_idx_k_raw_all, // [n_qsa_layers, spec_T_stride, 128]
    const float* const*            d_k_norm_ptrs,      // [n_qsa_layers]
    const Qwen4BatchStateSlabDesc& slab,
    const Qwen4BatchQsaKvDesc&     kv_desc,
    const int32_t*                 d_seq_slot_id,      // [n_seqs]
    const int32_t*                 d_seq_row_start,    // [n_seqs + 1]
    const int32_t*                 d_row_pos,          // [n_rows]
    const int32_t*                 d_seq_n_commit,     // [n_seqs]
    int spec_T_stride, int n_seqs, int n_qsa_layers,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr);

// 9c. Save trailing partial block into `slab.idx_k_raw` after varlen self-block scoring.
void launch_qwen4_batch_qsa_idx_k_save_tail_varlen(
    const __nv_bfloat16*           QK_raw,          // [n_rows, (H_idx + 1) * D_idx]
    const Qwen4BatchStateSlabDesc& slab,
    int                            qsa_layer_idx,
    const int32_t*                 d_seq_slot_id,   // [n_seqs]
    const int32_t*                 d_seq_row_start, // [n_seqs + 1]
    const int32_t*                 d_row_pos,       // [n_rows]
    int n_seqs, int H_idx = 4, int D_idx = 128,
    cudaStream_t stream = nullptr);

// 10c. Varlen Prefill Self-Block Causal Score Fixup (matches solo `qsa_indexer_fix_self_block_score_fp16_kernel`).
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
    int idx_budget = 2048, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr);

// 10a. Batched QSA Paged Indexer Scorer (CUDA-Graph safe, per-row dense bypass when `pos + 1 <= idx_budget`).
//      Call once for decode (`n_rows = B <= 64`), or tiled by `<= 64` rows for varlen prefill (offsetting ptrs by `t0`).
void launch_qwen4_batch_qsa_idx_score_paged(
    const int32_t*             Q_i8x4,        // [n_rows, H_idx, D_idx / 4]
    const float*               Q_sc,          // [n_rows, H_idx]
    const Qwen4BatchQsaKvDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot, // [n_rows]
    const int32_t*             d_row_pos,     // [n_rows]
    __half*                    d_scores_fp16, // [n_rows, scores_stride]
    int n_rows, int scores_stride,
    int idx_budget = 2048, int H_idx = 4, int D_idx = 128,
    cudaStream_t stream = nullptr,
    bool exclude_unwritten_self_blk = false);

// 10b. Batched QSA Indexer Top-K Block Selector (`B_budget = 512`, CUDA-Graph safe, per-row dense bypass).
//      Exact 9+7-bit radix histogram + deterministic ascending block-ID tie-break matching `qsa_topk_z2_single_reg_kernel`.
void launch_qwen4_batch_qsa_idx_topk(
    const __half*  d_scores_fp16,   // [n_rows, scores_stride]
    const int32_t* d_row_to_slot,   // [n_rows]
    const int32_t* d_row_pos,       // [n_rows]
    int32_t*       d_sparse_blocks, // [n_rows, B_budget]
    int n_rows, int scores_stride,
    int B_budget = kQwen4BatchIdxBudgetBlocks,
    int idx_budget = 2048,
    cudaStream_t stream = nullptr);

// 11. Batched QSA Decode Attention + Sigmoid Gate + Optional Inline WHT-64 (`BF16`/`K8V8`/`K4V4`, CUDA-Graph safe).
//     Zero BF16 7-bit dot truncation (exact FP32 / INT32 `__dp4a`!). Per-row dynamic `S_eff` (`S_eff = 1` skips scratch).
void launch_qwen4_batch_qsa_decode(
    const __nv_bfloat16*       Q,                   // [B, Hq, 256]
    const __nv_bfloat16*       gate,                // [B, gate_row_stride] (e.g. QG_in + Hq*256), or nullptr
    int                        gate_row_stride,     // e.g. 2*Hq*256, or 0 for contiguous [B, Hq, 256]
    const Qwen4BatchQsaKvDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot,       // [B]
    const int32_t*             d_row_pos,           // [B]
    const int32_t*             d_sparse_blocks,     // optional [B, idx_budget_blocks] (nullptr -> dense)
    int                        idx_budget_blocks,   // 512 (dense bypass when pos+1 <= idx_budget_blocks*4)
    void*                      split_scratch,       // optional Split-KV partials buffer (nullptr -> S=1)
    size_t                     split_scratch_bytes,
    int                        max_splits,
    __nv_bfloat16*             Y,                   // [B, Hq, 256] BF16 (or __half* if fuse_h64_rot)
    int B, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    bool fuse_h64_rot = false,
    cudaStream_t stream = nullptr);

// 12. Batched QSA Varlen Prefill Attention + Sigmoid Gate + Optional Inline WHT-64 (`BF16`/`K8V8`/`K4V4`).
//     Exact same FP32 / `__dp4a` math as decode for < 1e-4 / bit-exact prefill-vs-decode parity!
void launch_qwen4_batch_qsa_varlen_prefill(
    const __nv_bfloat16*       Q,                   // [n_rows, Hq, 256]
    const __nv_bfloat16*       gate,                // [n_rows, gate_row_stride], or nullptr
    int                        gate_row_stride,
    const Qwen4BatchQsaKvDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot,       // [n_rows]
    const int32_t*             d_row_pos,           // [n_rows]
    const int32_t*             d_sparse_blocks,     // optional [n_rows, idx_budget_blocks] (nullptr -> dense)
    int                        idx_budget_blocks,
    void*                      split_scratch,       // optional Split-KV partials buffer (nullptr -> S=1)
    size_t                     split_scratch_bytes,
    int                        max_splits,
    __nv_bfloat16*             Y,                   // [n_rows, Hq, 256] BF16 (or __half* if fuse_h64_rot)
    int n_rows, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    bool fuse_h64_rot = false,
    cudaStream_t stream = nullptr);

// Sizing helper for Split-KV partial scratch buffer (`part_m`, `part_l`, `part_o` for D=256).
size_t qwen4_batch_qsa_split_scratch_bytes(int max_rows, int Hq, int max_splits) noexcept;

// ============================================================================
// Group D — Emit Gather, Sparse Penalties, Sampler & Solo Migration (Kernels 13..16)
// ============================================================================

// 13. Gather `n_emit <= 64` 4-stream HC rows `X_hc4[emit_row_idx[e], 0..3, :] -> X_emit_hc4[e, 0..3, :]`.
//     Zeros emit row `e` when `d_emit_slot_id[e] < 0`.
void launch_qwen4_batch_gather_emit_hc4(
    const __nv_bfloat16* X_hc4,          // [n_rows, 4, H]
    const int32_t*       d_emit_row_idx, // [n_emit]
    const int32_t*       d_emit_slot_id, // [n_emit] (< 0 -> zero row)
    __nv_bfloat16*       X_emit_hc4,     // [n_emit, 4, H]
    int n_emit, int H,
    cudaStream_t stream = nullptr);

// 14. In-place Sparse CSR Penalty Pass on `Logits[n_emit, V]` (CUDA-Graph safe!).
//     Applies exact solo order (`repetition_penalty` -> `presence_penalty + frequency_penalty * count`).
void launch_qwen4_batch_apply_sparse_penalties(
    float*                              Logits,         // [n_emit, V] updated in-place
    const Qwen4BatchSampleParamsDevice* d_params,       // [n_emit]
    const int32_t*                      d_emit_slot_id, // [n_emit] (< 0 -> skip)
    const Qwen4BatchSparsePenalties&    penalties,
    int n_emit, int V,
    cudaStream_t stream = nullptr);

// 15. Batched 2-Stage Per-Row Sampler (reuses `rt.scratch.argmax_blk_val/idx`, CUDA-Graph safe!).
//     Exact solo parity: greedy tie-break (val DESC, tok ASC), Top-K (<=64), `min_p`, `top_p`,
//     and Philox4x32-10 `(seed, abs_pos, token_id)` Gumbel-max! Writes `-1` for `d_emit_slot_id[e] < 0`.
void launch_qwen4_batch_sample(
    const float*                        Logits,         // [n_emit, V]
    float*                              blk_val,        // [n_emit, 64, 64] scratch
    int32_t*                            blk_idx,        // [n_emit, 64, 64] scratch
    const Qwen4BatchSampleParamsDevice* d_params,       // [n_emit]
    const int32_t*                      d_emit_pos,     // optional [n_emit] (overrides params[e].pos if non-null)
    const int32_t*                      d_emit_slot_id, // [n_emit] (< 0 -> writes -1)
    int32_t*                            out_tokens,     // [n_emit]
    int32_t*                            out_tokens_mapped, // optional [n_emit] zero-copy mapped host out
    int n_emit, int V,
    cudaStream_t stream = nullptr);

// 16. Solo -> Paged QSA KV + Indexer K + Partial `idx_k_raw` Boundary Migration (`c=1 -> c=2` Promotion).
//     Supports `BF16`, `K8V8`, and `K4V4` (including inline H256+INT4 quantization of active solo K4V4 FP16 tail pages!).
void launch_qwen4_migrate_solo_qsa_kv_to_paged(
    const Qwen4SoloQsaLayerSrc*    d_solo_layers,     // [n_qsa_layers] device array
    const Qwen4BatchQsaKvDesc&     kv_desc,
    const Qwen4BatchStateSlabDesc& slab,
    int32_t                        slot_id,           // 0
    int32_t                        committed_pos,     // total valid solo tokens [0 .. committed_pos - 1]
    int32_t                        Hkv,
    Qwen4BatchKvMode               kv_mode,
    bool                           any_qsa_idx,
    int32_t                        idx_head_dim,      // 128
    int32_t                        idx_raw_ring_mask, // solo's idx_raw_ring_cap - 1
    int32_t                        k4v4_tail_pages,   // solo's qsa_k4v4_tail_pages (0 if disabled)
    cudaStream_t                   stream = nullptr);

// ============================================================================
// Group E — Track D3b A2: Batched Cold-KV DeepSelect-v2 (`K8V8` & `K4V4`)
// ============================================================================

// E1. Batched QSA QK-RMSNorm + Partial IMRoPE(64) + Cold-KV Write-Through Scatter (`K8V8` & `K4V4`).
//     Writes quantized KV + scales to `d_host_kv_uva`/`d_host_sc_uva` AND write-through mirrors into
//     `d_hot_kv`/`d_hot_sc` whenever `d_blk_to_slot[global_blk] >= 0` (0 dirty evictions!).
void launch_qwen4_batch_qsa_norm_rope_scatter_cold(
    const __nv_bfloat16*        QG_in,         // [n_rows, 2*Hq*256]
    const __nv_bfloat16*        KV_in,         // [n_rows, 2*Hkv*256]
    __nv_bfloat16*              Q_out,         // [n_rows, Hq, 256]
    const float*                q_gamma,       // [256]
    const float*                k_gamma,       // [256]
    const Qwen4BatchQsaKvDesc&  kv_desc,
    const Qwen4BatchColdKvDesc& cold_desc,
    const int32_t*              d_row_to_slot, // [n_rows] (< 0 -> skip)
    const int32_t*              d_row_pos,     // [n_rows]
    int n_rows, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr);

// E2. Batched QSA Indexer Q RMSNorm + Partial IMRoPE(64) + Optional 0.5 Rotated-Q Lerp (`D_idx=128`).
//     Supports both L-3 Q-only projection (`qk_row_stride = H_idx * D_idx`) and Layer-L QK projection
//     (`qk_row_stride = (H_idx + 1) * D_idx`).
void launch_qwen4_batch_qsa_idx_q_norm_rope_lerp(
    const __nv_bfloat16* QK_raw,               // [n_rows, qk_row_stride]
    const float*         q_norm_w,             // [D_idx]
    const int32_t*       d_row_to_slot,        // [n_rows] (< 0 -> skip)
    const int32_t*       d_row_pos,            // [n_rows]
    int32_t*             Q_i8x4,               // [n_rows, H_idx, D_idx / 4]
    float*               Q_sc,                 // [n_rows, H_idx]
    __half*              d_q_prev_slots,       // [max_slots, H_idx, D_idx] (nullable)
    int32_t*             d_q_prev_valid_slots, // [max_slots] (nullable)
    int n_rows, int qk_row_stride, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    bool lerp_prev   = false,
    bool save_prev   = false,
    cudaStream_t stream = nullptr);

// E3. Batched Paged Residency Bonus on FP16 Indexer Scores (`delta = (base_scale + price[qi]) * max(mean, 0.1)`).
void launch_qwen4_batch_qsa_idx_add_residency_paged(
    __half*                    d_scores_fp16, // [n_rows, scores_stride]
    const Qwen4BatchQsaKvDesc& kv_desc,
    const int32_t*             d_blk_to_slot, // [max_blocks]
    const float*               d_price,       // [n_qsa_layers] (nullable)
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot, // [n_rows]
    const int32_t*             d_row_pos,     // [n_rows]
    int n_rows, int scores_stride, int max_blocks,
    int idx_budget = 2048, float base_scale = 0.05f,
    cudaStream_t stream = nullptr);

// E4. Map Per-Row Logical Sparse Block IDs `[n_rows, B_budget]` -> Global Cold-KV Block IDs (`phys_page*128 + blk_in_page`).
void launch_qwen4_batch_qsa_idx_map_to_global_blks(
    const int32_t*             d_sparse_blocks, // [n_rows, B_budget]
    const Qwen4BatchQsaKvDesc& kv_desc,
    const int32_t*             d_row_to_slot,   // [n_rows]
    const int32_t*             d_row_pos,       // [n_rows]
    int32_t*                   d_global_blks,   // [n_rows, B_budget]
    int32_t*                   d_row_valid_k,   // [n_rows]
    int n_rows, int B_budget, int max_blocks,
    int idx_budget = 2048,
    cudaStream_t stream = nullptr);

// E5. Cold-Skipping Resident-Only Paged Indexer Scorer (writes `-inf` for cold blocks without reading `sub[2..3]`).
void launch_qwen4_batch_qsa_idx_score_resident_paged(
    const int32_t*             Q_i8x4,        // [n_rows, H_idx, D_idx / 4]
    const float*               Q_sc,          // [n_rows, H_idx]
    const Qwen4BatchQsaKvDesc& kv_desc,
    const int32_t*             d_blk_to_slot, // [max_blocks]
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot, // [n_rows]
    const int32_t*             d_row_pos,     // [n_rows]
    __half*                    d_scores_fp16, // [n_rows, scores_stride]
    int n_rows, int scores_stride, int max_blocks,
    int idx_budget = 2048, int H_idx = 4, int D_idx = 128,
    int stride_s = 1, const int32_t* d_step_idx = nullptr,
    cudaStream_t stream = nullptr);

// E6. Batched QSA Decode Attention over Cold-KV (`K8V8` & `K4V4`, `fuse_h64_rot` false/true, CUDA-Graph safe).
//     Reads `d_hot_kv` on Hot-LRU hit (`hot_slot >= 0`), transparently falls back to `d_host_kv_uva` on miss (`hot_slot < 0`)!
void launch_qwen4_batch_qsa_decode_cold(
    const __nv_bfloat16*        Q,                  // [B, Hq, 256]
    const __nv_bfloat16*        gate,               // [B, gate_row_stride] or nullptr
    int                         gate_row_stride,
    const Qwen4BatchQsaKvDesc&  kv_desc,
    const Qwen4BatchColdKvDesc& cold_desc,
    const int32_t*              d_row_to_slot,      // [B]
    const int32_t*              d_row_pos,          // [B]
    const int32_t*              d_sparse_blocks,    // optional [B, idx_budget_blocks]
    const int32_t*              d_sparse_hot_slots, // optional [B, idx_budget_blocks] (-1 -> UVA fallback)
    int                         idx_budget_blocks,
    void*                       split_scratch,
    size_t                      split_scratch_bytes,
    int                         max_splits,
    __nv_bfloat16*              Y,                  // [B, Hq, 256] BF16 (or __half* if fuse_h64_rot)
    int B, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    bool fuse_h64_rot = false,
    cudaStream_t stream = nullptr);

// E7. Batched QSA Varlen Prefill Attention over Cold-KV (`K8V8` & `K4V4`, `fuse_h64_rot` false/true).
void launch_qwen4_batch_qsa_varlen_prefill_cold(
    const __nv_bfloat16*        Q,                  // [n_rows, Hq, 256]
    const __nv_bfloat16*        gate,               // [n_rows, gate_row_stride] or nullptr
    int                         gate_row_stride,
    const Qwen4BatchQsaKvDesc&  kv_desc,
    const Qwen4BatchColdKvDesc& cold_desc,
    const int32_t*              d_row_to_slot,      // [n_rows]
    const int32_t*              d_row_pos,          // [n_rows]
    const int32_t*              d_sparse_blocks,    // optional [n_rows, idx_budget_blocks]
    const int32_t*              d_sparse_hot_slots, // optional [n_rows, idx_budget_blocks]
    int                         idx_budget_blocks,
    void*                       split_scratch,
    size_t                      split_scratch_bytes,
    int                         max_splits,
    __nv_bfloat16*              Y,                  // [n_rows, Hq, 256] BF16 (or __half* if fuse_h64_rot)
    int n_rows, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    bool fuse_h64_rot = false,
    cudaStream_t stream = nullptr);

} // namespace optc::q4_batch
