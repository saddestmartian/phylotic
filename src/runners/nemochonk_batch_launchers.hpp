#pragma once
// Pure-C++20 Launcher ABI Header for NemoChonk-Nano-95B-A7B Continuous Batching (`c=2..64`)
// (`src/runners/nemochonk_batch_launchers.hpp`)
//
// ZERO `kernels/*.cuh` includes and ZERO `<<<>>>` kernel launches — compiles cleanly under
// pure host C++20 (`cl.exe` / `g++` / `clang++`) while `src/runners/nemochonk_batch_kernels.cu`
// compiles all sm_120a batched CUDA kernels in an isolated `-rdc=false` TU (zero LNK2005,
// <= 48 KiB static SMEM, 0 B dynamic SMEM, 0 B spills/stack/lmem, 0 `[R+UR]` SASS).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace optc::nemo_batch {

// ============================================================================
// Compile-Time Constants & Enums (ABI-checked via static_assert in .cu)
// ============================================================================
static constexpr int      kNemoBatchMaxSlots                 = 64;
static constexpr int      kNemoBatchSpecMaxSlots             = 8;
static constexpr int      kNemoBatchSpecMaxTokens            = 32;
static constexpr int      kNemoBatchDFlash2MaxLayers         = 8;
static constexpr int      kNemoBatchDFlash2SwaSplits         = 4;
static constexpr int      kNemoBatchDFlash2TopKBlocks        = 64;
static constexpr int      kNemoBatchMaxSubTensors            = 4;
static constexpr int      kNemoBatchMaxTokBudget             = 2048;
static constexpr int      kNemoBatchKvPageTokens             = 512;
static constexpr int      kNemoBatchGdpDk                    = 128;
static constexpr int      kNemoBatchGdpDv                    = 64;
static constexpr int      kNemoBatchGdpP                     = 3;
static constexpr int      kNemoBatchGdpConvK                 = 4;
static constexpr int      kNemoBatchQsaD                     = 256;
static constexpr int      kNemoBatchQsaHqMax                 = 16;
static constexpr int      kNemoBatchIdxH                     = 4;
static constexpr int      kNemoBatchIdxD                     = 128;
static constexpr int      kNemoBatchSamplerStage1Blks        = 64;
static constexpr int      kNemoBatchSamplerMaxTopK           = 64;
static constexpr int      kNemoBatchMaxPenaltyEntriesPerSlot = 16384;
static constexpr int      kNemoBatchGraphPenEntriesCap       = 65536;
static constexpr int      kNemoBatchNumBuckets               = 11;
static constexpr int      kNemoBatchBuckets[kNemoBatchNumBuckets] = {
    1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64
};
static constexpr uint32_t kNemoBatchPhiloxSalt               = 0xA511E9B3u;
static constexpr uint64_t kNemoBatchDefaultSeed              = 0x517CC1B727220A95ULL;

enum NemoBatchKvMode : int32_t {
    NEMO_KV_FP16 = 0,
    NEMO_KV_K8V8 = 1,
    NEMO_KV_K4V4 = 2,
};

// ============================================================================
// Packed 4-Sub-Tensor Paged KV Geometry Helpers (page_tokens = 512, D = 256)
//   sub[0]: Packed [2, 512, D_store]  -> K at +0, V at +kv_half_bytes
//   sub[1]: Packed [2, 512] FP32 sc   -> K_sc at +0, V_sc at +2048 B (256 B stub in FP16)
//   sub[2]: DSA K_idx                 -> [512, 128] FP8 E4M3 (64 KiB) or FP16 (128 KiB)
//   sub[3]: DSA K_idx_scales_ue8m0    -> [512] uint8_t (512 B; omitted when !use_fp8_dsa)
// ============================================================================
inline constexpr size_t nemo_batch_kv_half_bytes(NemoBatchKvMode mode) noexcept {
    if (mode == NEMO_KV_FP16) return static_cast<size_t>(kNemoBatchKvPageTokens) * kNemoBatchQsaD * sizeof(__half);   // 262,144 B
    if (mode == NEMO_KV_K8V8) return static_cast<size_t>(kNemoBatchKvPageTokens) * kNemoBatchQsaD * sizeof(int8_t);   // 131,072 B
    return static_cast<size_t>(kNemoBatchKvPageTokens) * (kNemoBatchQsaD / 2) * sizeof(uint8_t);                       //  65,536 B
}

inline constexpr size_t nemo_batch_kv_scale_half_bytes() noexcept {
    return static_cast<size_t>(kNemoBatchKvPageTokens) * sizeof(float); // 2,048 B
}

inline constexpr size_t nemo_batch_kv_sub0_bytes(NemoBatchKvMode mode) noexcept {
    return 2ULL * nemo_batch_kv_half_bytes(mode);
}

inline constexpr size_t nemo_batch_kv_sub1_bytes(NemoBatchKvMode mode) noexcept {
    return (mode == NEMO_KV_FP16) ? 256ULL : (2ULL * nemo_batch_kv_scale_half_bytes()); // 256 B stub or 4,096 B
}

inline constexpr size_t nemo_batch_kv_sub2_bytes(bool use_fp8_dsa) noexcept {
    return static_cast<size_t>(kNemoBatchKvPageTokens) * kNemoBatchIdxD * (use_fp8_dsa ? 1ULL : sizeof(__half));
}

inline constexpr size_t nemo_batch_kv_sub3_bytes(bool use_fp8_dsa) noexcept {
    return use_fp8_dsa ? static_cast<size_t>(kNemoBatchKvPageTokens) : 0ULL;
}

inline constexpr int nemo_batch_kv_num_sub_tensors(bool use_fp8_dsa) noexcept {
    return use_fp8_dsa ? 4 : 3;
}

// Reuses solo `d_qsa_dec_scratch_` (16.125 MiB = 16*16*64*258*4 B) with 0 B extra VRAM:
// `B * n_splits <= 1024` across all 11 decode buckets `B in {1..64}`.
inline constexpr int nemo_batch_qsa_decode_splits(int B) noexcept {
    if (B <= 0) return 4;
    const int s = 1024 / B;
    return (s < 4) ? 4 : ((s > 64) ? 64 : s);
}

// ============================================================================
// POD Descriptors (ABI-checked via static_assert in `nemochonk_batch_kernels.cu`)
// ============================================================================

// Exact ABI mirror of `optc::PagedKvDeviceView` (`include/optc/paged_kv_pool.hpp`).
// Verified with `static_assert` on sizeof/alignof/every field offset in `nemochonk_batch_kernels.cu`.
struct NemoBatchKvPoolDesc {
    uint8_t* pool_base          = nullptr;
    int32_t* d_block_tables     = nullptr; // [max_slots, bt_stride]
    int32_t  bt_stride          = 0;       // max_pages_per_slot
    int32_t  max_slots          = 0;
    int32_t  num_layers         = 0;       // n_qsa_layers (8 on Nano-95B, 2 on mini)
    int32_t  page_tokens        = kNemoBatchKvPageTokens; // 512
    int32_t  num_sub_tensors    = 0;       // 4 (FP8-DSA) or 3 (FP16-DSA)
    uint64_t page_stride_bytes  = 0;
    uint64_t layer_stride_bytes = 0;
    uint64_t sub_offsets[kNemoBatchMaxSubTensors] = {0, 0, 0, 0};
    uint64_t sub_bytes[kNemoBatchMaxSubTensors]   = {0, 0, 0, 0};
};

// Per-slot contiguous 256B-aligned GDP recurrent state slab (`LazySlotStateSlab`).
//   [0 .. n_gdp_layers * gdp_s_bytes)                            : GDP S_live   [n_gdp_layers][H, 64, 128] FP32
//   [off_gdp_conv .. off_gdp_conv + n_gdp_layers*gdp_conv_bytes) : GDP conv_live[n_gdp_layers][3, d_tot]  BF16
// Slot[0] zero-copy aliases solo's contiguous `S_live`/`conv_live` region inside `runtime_arena_`.
struct NemoBatchStateSlabDesc {
    void* const* d_slot_ptrs    = nullptr; // [max_slots] device ptr table from LazySlotStateSlab::d_slot_ptrs()
    size_t       off_gdp_S      = 0;       // 0
    size_t       gdp_s_bytes    = 0;       // align256(H_gdp * 64 * 128 * 4): 786,432 (Nano) / 65,536 (Mini)
    size_t       off_gdp_conv   = 0;       // n_gdp_layers * gdp_s_bytes
    size_t       gdp_conv_bytes = 0;       // align256(3 * d_tot * 2): 101,376 (Nano) / 8,448 (Mini)
    int32_t      n_gdp_layers   = 0;       // 32 (Nano) / 2 (Mini)
    int32_t      max_slots      = kNemoBatchMaxSlots;
    int32_t      s_fp16         = 0;       // 1 = FP16 __half2 S (default, opt-out OPTC_NEMO_BATCH_STATE_FP16=0), 0 = FP32 S
};

// Dedicated batched-speculation GDP read-only commit cache (`T_cap = 32`, NEVER aliases solo SAM cache!).
struct NemoBatchGdpCommitCacheDesc {
    float*         k_norm           = nullptr; // [n_layers][T_cap, H, 3, 128] FP32
    float*         v_tilde          = nullptr; // [n_layers][T_cap, H, 3, 64]  FP32
    float*         beta_decay       = nullptr; // [n_layers][T_cap, H, 4]      FP32
    __nv_bfloat16* conv_in          = nullptr; // [n_layers][T_cap, d_tot]     BF16
    size_t         k_layer_elems    = 0;
    size_t         v_layer_elems    = 0;
    size_t         bd_layer_elems   = 0;
    size_t         conv_layer_elems = 0;
    int32_t        n_layers         = 0;
    int32_t        T_cap            = 0;
    int32_t        H                = 0;
    int32_t        d_tot            = 0;
};

// Exact ABI mirror of `optc::kernels::DFlash2BatchIngestDesc` (`kernels/dflash2_batch_drafter.cuh`).
struct NemoBatchDFlash2IngestDesc {
    int          n_layers                              = 0;
    int          Hkv                                   = 0;
    int          uniform_ring_cap                      = 0;
    float        rope_theta                            = 500000.0f;
    float        eps                                   = 1e-6f;
    const float* k_norm_w[kNemoBatchDFlash2MaxLayers]  = {};
    int          ring_caps[kNemoBatchDFlash2MaxLayers] = {};
    uint8_t      apply_rope[kNemoBatchDFlash2MaxLayers]= {};
};

// Per-step device metadata for batched DFlash-2 draft + mixed-slot verify scatter (1 H2D memcpy).
struct alignas(64) NemoBatchSpecDraftMetaDevice {
    int32_t draft_slot_id[kNemoBatchSpecMaxSlots];            // draft_kv_slab_id in [0..7]
    int32_t draft_row_start[kNemoBatchSpecMaxSlots + 1];      // [n_draft_seqs + 1]
    int32_t draft_start_pos[kNemoBatchSpecMaxSlots];          // [n_draft_seqs]
    int32_t draft_kv_pos_base[kNemoBatchSpecMaxSlots];        // [n_draft_seqs]
    int32_t draft_anchor_tok[kNemoBatchSpecMaxSlots];         // [n_draft_seqs]
    int32_t verify_row_start[kNemoBatchSpecMaxSlots + 1];     // [n_verify_seqs + 1]
    int32_t verify_anchor_tok[kNemoBatchSpecMaxSlots];        // [n_verify_seqs]
    int32_t verify_draft_row_start[kNemoBatchSpecMaxSlots];   // [n_verify_seqs] (-1 if K_i == 0)
};

// Per-step device metadata for post-verify GDP commit + compacted BF16 tap DFlash-2 ingest (1 H2D memcpy).
struct alignas(64) NemoBatchSpecCommitMetaDevice {
    int32_t gdp_seq_slot_ids[kNemoBatchSpecMaxSlots];         // real batch slot_id in [0..63]
    int32_t gdp_seq_row_offsets[kNemoBatchSpecMaxSlots];      // verify row start r0
    int32_t gdp_seq_n_commit[kNemoBatchSpecMaxSlots];         // exact a_i in [1..K_i+1]
    int32_t ingest_slot_id[kNemoBatchSpecMaxSlots];           // draft_kv_slab_id in [0..7]
    int32_t ingest_row_start[kNemoBatchSpecMaxSlots + 1];     // compacted tap CSR [0..n_ingest_seqs]
    int32_t ingest_start_pos[kNemoBatchSpecMaxSlots];         // start_pos of committed tokens
    int32_t gather_src_rows[kNemoBatchSpecMaxTokens];         // [T_acc] verify row indices -> compact taps
};

// Device-resident per-step metadata uploaded once per batch step (fixed address for 11-bucket CUDA Graphs).
struct alignas(64) NemoBatchStepDescDevice {
    int32_t row_slot_ids[kNemoBatchMaxTokBudget];    // slot_id in [0..max_slots-1], or -1 for dummy padded row
    int32_t row_pos_ids[kNemoBatchMaxTokBudget];     // absolute token position in slot's sequence
    int32_t seq_slot_ids[kNemoBatchMaxSlots];        // varlen prefill: slot_id per sequence (-1 = dummy)
    int32_t seq_row_offsets[kNemoBatchMaxSlots + 1]; // varlen prefill: CSR row start offsets [0..n_seqs]
    int32_t seq_row_lens[kNemoBatchMaxSlots];        // varlen prefill: token count per sequence
    int32_t emit_row_indices[kNemoBatchMaxSlots];    // emitting row index in [0..n_rows-1]
    int32_t emit_slot_ids[kNemoBatchMaxSlots];       // emitting slot_id (-1 = dummy)
    int32_t emit_pos_ids[kNemoBatchMaxSlots];        // emitting abs_pos for Philox4x32-10 RNG
    int32_t n_rows;
    int32_t n_seqs;
    int32_t n_emit;
    int32_t pad0;
};

// Per-emit-row sampling parameters matching solo `nemochonk_ops_kernels.cu` parity.
struct NemoBatchSampleParamsDevice {
    float    temperature        = 0.0f;
    float    top_p              = 1.0f;
    float    min_p              = 0.0f;
    float    presence_penalty   = 0.0f;
    float    frequency_penalty  = 0.0f;
    float    repetition_penalty = 1.0f;
    int32_t  top_k              = 1;
    int32_t  pos                = 0; // absolute token position for Philox4x32-10 parity
    uint64_t seed               = kNemoBatchDefaultSeed;
};

// Sparse CSR penalty entry (replaces dense [64, V] table).
struct NemoBatchPenaltyEntry {
    int32_t token_id = -1;
    int32_t count    = 0;
};

struct NemoBatchPenaltyCsrDesc {
    const NemoBatchPenaltyEntry* entries     = nullptr; // Flat CSR array of (token_id, count)
    const int32_t*               row_offsets = nullptr; // [n_emit + 1] CSR offsets
    const int32_t*               use_pen     = nullptr; // optional [n_emit] 0 or 1 (nullptr -> auto from params)
    const int32_t*               overflow    = nullptr; // optional [n_emit] 0 or 1 (1 -> bypass row cleanly!)
};

// Per-QSA-layer solo source pointers for `c=1 -> c=2` Slot[0] bit-lossless migration.
struct NemoSoloQsaLayerSrc {
    const uint8_t* k_pages            = nullptr; // solo K_pages_f16 / K_pages_i8 / K_pages_u4
    const uint8_t* v_pages            = nullptr; // solo V_pages_f16 / V_pages_i8 / V_pages_u4
    const float*   k_scales           = nullptr; // solo K_scales [P, 512] (nullptr for FP16)
    const float*   v_scales           = nullptr; // solo V_scales [P, 512] (nullptr for FP16)
    const uint8_t* k_idx_pages        = nullptr; // solo K_idx_pages_fp8 [P, 512, 128] or K_idx_pages FP16
    const uint8_t* k_idx_scales_ue8m0 = nullptr; // solo K_idx_scales_ue8m0 [P, 512] (nullptr for FP16-DSA)
};

// ============================================================================
// Group A — Batched GDP Conv1d+SiLU & P=3 Householder Recurrence (Kernels 1..4)
// ============================================================================

// 1. Batched GDP Causal Conv1d(k=4) + SiLU Decode (`B <= 64`, CUDA-Graph safe, `-1` dummy-row invariant).
extern void launch_nemo_batch_gdp_conv1d_silu_decode(
    const __half*                 q_raw,          // [B, d_q] (or packed [B, d_tot] if k_raw == nullptr)
    const __half*                 k_raw,          // [B, d_k] or nullptr
    const __half*                 v_raw,          // [B, d_v] or nullptr
    const __nv_bfloat16*          conv_w,         // [d_tot, 4]
    const float*                  conv_bias,      // optional [d_tot] FP32
    const NemoBatchStateSlabDesc& slab,
    int                           gdp_layer_idx,  // [0 .. n_gdp_layers - 1]
    const int32_t*                d_row_slot_ids, // [B] (< 0 || >= max_slots -> early exit)
    float*                        q_out,          // [B, d_q] (or packed [B, d_tot] if k_out == nullptr)
    float*                        k_out,          // [B, d_k] or nullptr
    float*                        v_out,          // [B, d_v] or nullptr
    int B, int d_q, int d_k, int d_v,
    cudaStream_t stream = nullptr);

// 2. Batched GDP Causal Conv1d(k=4) + SiLU Varlen Prefill (`R_total <= 512`, `n_seqs <= 64`).
//    If `d_seq_row_lens == nullptr`, computes `len = d_seq_row_offsets[s + 1] - d_seq_row_offsets[s]`.
extern void launch_nemo_batch_gdp_conv1d_silu_varlen(
    const __half*                 q_raw,           // [R_total, d_q] (or packed [R_total, d_tot])
    const __half*                 k_raw,           // [R_total, d_k] or nullptr
    const __half*                 v_raw,           // [R_total, d_v] or nullptr
    const __nv_bfloat16*          conv_w,          // [d_tot, 4]
    const float*                  conv_bias,       // optional [d_tot] FP32
    const NemoBatchStateSlabDesc& slab,
    int                           gdp_layer_idx,   // [0 .. n_gdp_layers - 1]
    const int32_t*                d_seq_slot_ids,  // [n_seqs] (< 0 || >= max_slots -> early exit)
    const int32_t*                d_seq_row_offsets, // [n_seqs + 1] (or [n_seqs] if d_seq_row_lens != nullptr)
    const int32_t*                d_seq_row_lens,  // optional [n_seqs]
    float*                        q_out,           // [R_total, d_q] (or packed [R_total, d_tot])
    float*                        k_out,           // [R_total, d_k] or nullptr
    float*                        v_out,           // [R_total, d_v] or nullptr
    int n_seqs, int d_q, int d_k, int d_v,
    cudaStream_t stream = nullptr,
    bool spec_read_only = false,
    __nv_bfloat16* conv_in_cache = nullptr);

// 3. Batched GDP P=3 Householder Decode + Gated SiLU + Per-Head RMSNorm (`B <= 64`, CUDA-Graph safe).
//    Single-CTA per `(h, r)` with register-resident `S[64, 128]` (32 FP32 regs/thr, ~3.5 KiB SMEM, 0 B spills).
//    Dummy rows (`slot < 0 || slot >= max_slots`) zero `out[r, h, :]` and exit before touching `d_slot_ptrs`.
extern void launch_nemo_batch_gdp_decode_fused(
    const float*                  q_tilde,               // [B, H, 128]
    const float*                  k_tilde,               // [B, H, 3, 128]
    const float*                  v_tilde,               // [B, H, 3, 64]
    const __half*                 z_gate,                // [B, H, 64]
    const __half*                 b_raw,                 // [B, H, 3]
    const __half*                 a_raw,                 // [B, H]
    const float*                  A_log,                 // [H] FP32
    const float*                  dt_bias,               // [H] FP32
    const float*                  o_norm_w,              // [H, 64] FP32
    const NemoBatchStateSlabDesc& slab,
    int                           gdp_layer_idx,
    const int32_t*                d_row_slot_ids,        // [B]
    __half*                       out,                   // [B, H, 64]
    int B, int H,
    float rms_norm_eps           = 1e-5f,
    bool  has_decay_lower_bound  = false,
    float decay_lower_bound      = 0.0f,
    cudaStream_t stream          = nullptr);

// 4. Batched GDP P=3 Householder Varlen Prefill (`R_total <= 512`, `n_seqs <= 64`).
//    Loads `S[64, 128]` ONCE into registers per `(h, seq)`, streams `len` tokens, writes `S` ONCE back to HBM.
extern void launch_nemo_batch_gdp_varlen(
    const float*                  q_tilde,               // [R_total, H, 128]
    const float*                  k_tilde,               // [R_total, H, 3, 128]
    const float*                  v_tilde,               // [R_total, H, 3, 64]
    const __half*                 z_gate,                // [R_total, H, 64]
    const __half*                 b_raw,                 // [R_total, H, 3]
    const __half*                 a_raw,                 // [R_total, H]
    const float*                  A_log,                 // [H] FP32
    const float*                  dt_bias,               // [H] FP32
    const float*                  o_norm_w,              // [H, 64] FP32
    const NemoBatchStateSlabDesc& slab,
    int                           gdp_layer_idx,
    const int32_t*                d_seq_slot_ids,        // [n_seqs]
    const int32_t*                d_seq_row_offsets,     // [n_seqs + 1]
    const int32_t*                d_seq_row_lens,        // optional [n_seqs]
    __half*                       out,                   // [R_total, H, 64]
    int n_seqs, int H,
    float rms_norm_eps           = 1e-5f,
    bool  has_decay_lower_bound  = false,
    float decay_lower_bound      = 0.0f,
    cudaStream_t stream          = nullptr,
    bool  spec_read_only         = false,
    float* k_norm_cache          = nullptr,
    float* v_tilde_cache         = nullptr,
    float* beta_decay_cache      = nullptr);

// ============================================================================
// Group B — Batched DSA Indexer K Scatter & QSA Paged KV Scatter (Kernels 5..7)
// ============================================================================

// 5. Batched DSA K LayerNorm(D=128) + FP8 E4M3 + UE8M0 Paged Scatter -> `sub[2]` & `sub[3]`.
extern void launch_nemo_batch_dsa_k_ln_quant_scatter_fp8(
    const __half*              k_raw,          // [R_total, 128]
    const float*               weight,         // [128] FP32
    const float*               bias,           // optional [128] FP32
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,  // [0 .. n_qsa_layers - 1]
    const int32_t*             d_row_slot_ids, // [R_total] (< 0 || >= max_slots -> early exit)
    const int32_t*             d_row_pos_ids,  // [R_total]
    int R_total,
    float eps           = 1e-6f,
    cudaStream_t stream = nullptr);

// 6. Batched DSA K LayerNorm(D=128) + FP16 Paged Scatter -> `sub[2]` (legacy `!use_fp8_dsa` fallback).
extern void launch_nemo_batch_dsa_k_ln_scatter_fp16(
    const __half*              k_raw,          // [R_total, 128]
    const float*               weight,         // [128] FP32
    const float*               bias,           // optional [128] FP32
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_slot_ids, // [R_total]
    const int32_t*             d_row_pos_ids,  // [R_total]
    int R_total,
    float eps           = 1e-6f,
    cudaStream_t stream = nullptr);

// 7. Batched NoPE MQA Paged KV Scatter (`FP16`, `K8V8`, `K4V4`) -> `sub[0]` (+ `sub[1]` scales).
extern void launch_nemo_batch_qsa_kv_scatter(
    const __half*              K_in,           // [R_total, 256]
    const __half*              V_in,           // [R_total, 256]
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_slot_ids, // [R_total]
    const int32_t*             d_row_pos_ids,  // [R_total]
    int R_total,
    NemoBatchKvMode kv_mode,
    cudaStream_t stream = nullptr);

// ============================================================================
// Group C — Batched DSA Lightning Indexer Scoring & Radix Top-K (Kernels 8..10)
// ============================================================================

// 8. Batched Blackwell FP8 TC DSA Indexer Scorer (`idx_cr=1`, short-ctx bypass `pos_q + 1 <= topk`).
extern void launch_nemo_batch_dsa_score_fp8(
    const __half*              q_idx,          // [R_tile, 4, 128]
    const __half*              w_idx,          // [R_tile, 4]
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_slot_ids, // [R_tile]
    const int32_t*             d_row_pos_ids,  // [R_tile]
    float*                     scores,         // [R_tile, score_stride] FP32
    int R_tile, int max_kv_len, int score_stride,
    int   topk          = 2048,
    float weight_scale  = 0.04419417382415922f, // (4 * 128)^-0.5
    cudaStream_t stream = nullptr);

// 9. Batched Legacy FP16 DSA Indexer Scorer (`!use_fp8_dsa` fallback, short-ctx bypass).
extern void launch_nemo_batch_dsa_score_fp16(
    const __half*              q_idx,          // [R_tile, 4, 128]
    const __half*              w_idx,          // [R_tile, 4]
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_slot_ids, // [R_tile]
    const int32_t*             d_row_pos_ids,  // [R_tile]
    float*                     scores,         // [R_tile, score_stride] FP32
    int R_tile, int max_kv_len, int score_stride,
    int   topk          = 2048,
    float weight_scale  = 0.04419417382415922f,
    cudaStream_t stream = nullptr);

// 10. Batched 12+10+10-bit Radix Top-K Selector (`<= 45.2 KiB` SMEM, lowest-index tie-break, short-ctx skip).
extern void launch_nemo_batch_dsa_topk_select(
    const float*   scores,         // [R_tile, score_stride] FP32
    const int32_t* d_row_slot_ids, // [R_tile] (< 0 || >= max_slots -> skip)
    const int32_t* d_row_pos_ids,  // [R_tile] (pos_q + 1 <= topk -> skip)
    int32_t*       topk_indices,   // [R_tile, topk]
    int R_tile, int score_stride,
    int topk            = 2048,
    int max_slots       = kNemoBatchMaxSlots,
    cudaStream_t stream = nullptr);

// ============================================================================
// Group D — Batched NoPE Sparse MQA Attention (Kernels 11..13)
//   Natively supports arbitrary `1 <= Hq <= 16` (`nemochonk_mini` Hq=2 & Nano-95B Hq=16)!
// ============================================================================

// Scratch sizing helper for Split-KV partials (`part_m`, `part_l`, `part_o` for D=256).
extern size_t nemo_batch_qsa_decode_scratch_bytes(int B, int Hq, int n_splits) noexcept;

// 11 & 12. Batched NoPE Sparse MQA Split-KV Decode + Adaptive Combine (`FP16`/`K8V8`/`K4V4`, CUDA-Graph safe).
//          Pass `n_splits <= 0` to auto-select `nemo_batch_qsa_decode_splits(B)`.
extern void launch_nemo_batch_qsa_decode(
    const __half*              Q,              // [B, Hq, 256]
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_slot_ids, // [B] (< 0 || >= max_slots -> zero out[r], skip KV)
    const int32_t*             d_row_pos_ids,  // [B]
    const int32_t*             d_sparse_idx,   // optional [B, topk] (nullptr -> dense)
    int                        topk,
    void*                      scratch,        // >= nemo_batch_qsa_decode_scratch_bytes(B, Hq, eff_splits)
    __half*                    out,            // [B, Hq, 256]
    int B, int Hq, int n_splits,
    NemoBatchKvMode kv_mode,
    float scale         = 0.0625f, // 256^-0.5
    cudaStream_t stream = nullptr);

// 13. Batched NoPE Sparse MQA Varlen Prefill Attention (`FP16`/`K8V8`/`K4V4`, Blackwell m16n8k16 TC).
extern void launch_nemo_batch_qsa_varlen_prefill(
    const __half*              Q,              // [R_total, Hq, 256]
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_slot_ids, // [R_total]
    const int32_t*             d_row_pos_ids,  // [R_total]
    const int32_t*             d_sparse_idx,   // optional [R_total, topk] (nullptr -> dense)
    int                        topk,
    __half*                    out,            // [R_total, Hq, 256]
    int R_total, int Hq,
    NemoBatchKvMode kv_mode,
    float scale         = 0.0625f,
    cudaStream_t stream = nullptr);

// ============================================================================
// Group E — HC3 Emit Readout, Sparse CSR Penalties & Philox Sampler (Kernels 14..17)
// ============================================================================

// 14. Gather `n_emit <= 64` rows from 3-stream FP32 WideResidual -> `sigmoid(read_logit)` sum + RMSNorm -> FP16.
//     Matches solo `wide_residual_read_rmsnorm` bit-for-bit. Pass `d_emit_row_indices = nullptr` for identity `e -> e`.
//     Dummy rows (`emit_slot_ids[e] < 0 || >= max_slots`) emit a clean zero row.
extern void launch_nemo_batch_hc3_emit_read_rmsnorm(
    const float*   streams,            // [R_total, 3, H] FP32
    const float*   read_logit,         // [3] FP32
    const float*   rmsnorm_weight,     // [H] FP32 (optional; nullptr skips RMSNorm)
    const int32_t* d_emit_row_indices, // optional [n_emit] (nullptr -> identity)
    const int32_t* d_emit_slot_ids,    // [n_emit]
    __half*        out,                // [n_emit, H] FP16
    int n_emit, int H,
    int   max_slots     = kNemoBatchMaxSlots,
    float eps           = 1e-5f,
    cudaStream_t stream = nullptr);

// 15. In-place Sparse CSR Penalty Pass on `logits[n_emit, V]` (CUDA-Graph safe!).
//     Skips row completely when `slot < 0 || >= max_slots`, `temperature <= 0 || top_k <= 1`,
//     no active penalty, `use_pen[e] == 0`, OR `overflow[e] != 0`.
extern void launch_nemo_batch_apply_sparse_penalties(
    float*                             logits,          // [n_emit, V] updated in-place
    const NemoBatchSampleParamsDevice* d_sample_params, // [n_emit]
    const int32_t*                     d_emit_slot_ids, // [n_emit]
    const NemoBatchPenaltyCsrDesc&     csr,
    int n_emit, int V,
    int max_slots       = kNemoBatchMaxSlots,
    cudaStream_t stream = nullptr);

// 16 & 17. Batched 2-Stage Top-K (`K <= 64`) + `min_p -> top_p -> inverse-CDF` Philox4x32-10 Sampler.
//          Exact solo parity (`salt = 0xA511E9B3u`, lowest-ID tie-break). Dummy rows (`slot < 0`) exit
//          immediately without touching `out_tokens` or `out_tokens_mapped`.
extern void launch_nemo_batch_sample_topk(
    const float*                       logits,            // [n_emit, V]
    float*                             blk_val,           // [n_emit, 64, 64] scratch
    int32_t*                           blk_idx,           // [n_emit, 64, 64] scratch
    const NemoBatchSampleParamsDevice* d_sample_params,   // [n_emit]
    const int32_t*                     d_emit_pos_ids,    // optional [n_emit] (overrides params[e].pos if non-null)
    const int32_t*                     d_emit_slot_ids,   // [n_emit]
    int32_t*                           out_tokens,        // optional [n_emit]
    int32_t*                           out_tokens_mapped, // optional [n_emit] zero-copy host out (st.release.sys)
    int n_emit, int V,
    int max_slots       = kNemoBatchMaxSlots,
    cudaStream_t stream = nullptr);

// ============================================================================
// Group F — Solo->Paged KV Migration & CoW Page Duplication (Kernels 18..19)
// ============================================================================

// 18. Single-launch bit-lossless Solo -> Paged QSA KV + DSA migration (`FP16`/`K8V8`/`K4V4`, `FP8`/`FP16` DSA).
//     If `d_solo_page_table == nullptr`, assumes identity solo page mapping `p -> p`.
//     If `d_dst_pages == nullptr`, resolves `dst_page = kv_desc.d_block_tables[slot_id * bt_stride + p]`.
extern void launch_nemo_batch_migrate_solo_to_paged_kv(
    const NemoSoloQsaLayerSrc* d_solo_layers,     // [n_qsa_layers] device array
    const int32_t*             d_solo_page_table, // optional [n_pages]
    const NemoBatchKvPoolDesc& kv_desc,
    const int32_t*             d_dst_pages,       // optional [n_pages]
    int32_t                    slot_id,           // used when d_dst_pages == nullptr
    int                        n_pages,           // ceil(cur_pos / 512)
    int                        n_qsa_layers,
    NemoBatchKvMode            kv_mode,
    bool                       use_fp8_dsa,
    cudaStream_t stream = nullptr);

// 19a. Batched CoW Page Duplicator inside `VmmPagedBlockPool` (`src_pages[i] -> dst_pages[i]`, all QSA layers).
extern void launch_nemo_batch_copy_paged_kv_pages(
    const NemoBatchKvPoolDesc& kv_desc,
    const int32_t*             d_src_pages, // [n_pages] device array
    const int32_t*             d_dst_pages, // [n_pages] device array
    int                        n_pages,
    int                        n_qsa_layers,
    cudaStream_t stream = nullptr);

// 19b. Single-Page CoW Fault Duplicator (zero H2D upload needed for 1-page CoW fault!).
extern void launch_nemo_batch_copy_paged_kv_page_single(
    const NemoBatchKvPoolDesc& kv_desc,
    int32_t                    src_page,
    int32_t                    dst_page,
    int                        n_qsa_layers,
    cudaStream_t stream = nullptr);

// ============================================================================
// Group G — PR #39 Batched Speculation (`c=2..8`): GDP Selective Commit,
//           Verify Scatter, BF16 Tap Gather & Batched DFlash-2 Drafter Wrappers
// ============================================================================

extern size_t nemo_batch_gdp_commit_cache_bytes(
    int n_layers, int T_cap, int H, int d_tot) noexcept;

extern NemoBatchGdpCommitCacheDesc nemo_batch_gdp_bind_commit_cache(
    void* ptr, int n_layers, int T_cap, int H, int d_tot) noexcept;

// 20. Single-launch all-layer GDP selective commit (0 B SMEM, replays exact `d_seq_n_commit[s]` rows).
extern void launch_nemo_batch_gdp_spec_commit(
    const NemoBatchStateSlabDesc&      slab,
    const NemoBatchGdpCommitCacheDesc& cache,
    const int32_t*                     d_seq_slot_ids,
    const int32_t*                     d_seq_row_offsets,
    const int32_t*                     d_seq_n_commit,
    int n_seqs,
    cudaStream_t stream = nullptr);

extern void launch_nemo_batch_convert_solo_gdp_s_to_fp16(
    const uint8_t* solo_base,
    size_t         solo_s_stride_bytes,
    uint8_t*       dst_base,
    size_t         dst_s_stride_bytes,
    int            H,
    int            n_gdp_layers,
    cudaStream_t   stream = nullptr);

// 21. Mixed-slot verify token pack + zero-copy mapped host mirror (0 B SMEM).
extern void launch_nemo_batch_spec_scatter_verify_toks(
    const int32_t* verify_seq_row_start,
    const int32_t* verify_seq_anchor_tok,
    const int32_t* verify_seq_draft_row_start,
    const int32_t* d_draft_verify_toks,
    int32_t*       out_tok_in,
    int32_t*       out_tok_mapped,
    int n_verify_seqs, int T_verify, int V,
    cudaStream_t stream = nullptr);

// 22. Compact accepted BF16 target tap rows `[T_verify, row_elems]` -> `[T_acc, row_elems]` (0 B SMEM).
extern void launch_nemo_batch_gather_taps_bf16(
    const __nv_bfloat16* src_taps,
    const int32_t*       d_src_rows,
    __nv_bfloat16*       dst_taps,
    int T_acc, int row_elems,
    cudaStream_t stream = nullptr);

// Frozen Phase-1 Batched DFlash-2 Drafter Wrappers (`kernels/dflash2_batch_drafter.cuh`)
extern void launch_nemo_batch_dflash2_pack_draft_inputs(
    const int32_t* seq_anchor_tok,
    const int32_t* seq_start_pos,
    const int32_t* seq_row_start,
    int32_t*       out_tok_ids,
    int32_t*       out_abs_pos,
    int n_seqs, int T_draft, int32_t mask_token_id,
    cudaStream_t stream = nullptr,
    int32_t* out_row_seq = nullptr,
    int32_t* out_row_local = nullptr);

extern void launch_nemo_batch_dflash2_embed_norm0(
    const __nv_bfloat16* W_embed,
    const float*         norm0_w,
    const int32_t*       tok_ids,
    __nv_bfloat16*       H_out,
    __nv_bfloat16*       X_norm_out,
    int T_draft, int H, int V, float eps,
    cudaStream_t stream = nullptr);

extern void launch_nemo_batch_dflash2_ingest_ctx_kv_varlen(
    const __nv_bfloat16*              KV_ctx_all,
    const NemoBatchDFlash2IngestDesc& desc,
    void* const*                      d_slot_kv_ptrs,
    const int32_t*                    seq_slot_id,
    const int32_t*                    seq_row_start,
    const int32_t*                    seq_start_pos,
    int n_seqs, int T_acc,
    cudaStream_t stream = nullptr);

extern void launch_nemo_batch_dflash2_dyn_conv_varlen(
    const __nv_bfloat16* X,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta,
    __nv_bfloat16*       Y,
    const int32_t*       seq_row_start,
    int n_seqs, int T_draft, int H, int conv_group_size, int side, int k_conv,
    cudaStream_t stream = nullptr);

extern void launch_nemo_batch_dflash2_qkv_prep_block(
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

extern void launch_nemo_batch_dflash2_swa_attn_varlen(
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
    const int32_t* seq_kv_pos_base = nullptr,
    float* part_m = nullptr,
    float* part_l = nullptr,
    float* part_o = nullptr,
    int max_splits = 0);

extern void launch_nemo_batch_dflash2_conv_res_norm_bf16(
    const __nv_bfloat16* X_in,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta,
    __nv_bfloat16*       H_res,
    const float*         norm_w,
    __nv_bfloat16*       X_norm_out,
    const int32_t*       seq_row_start,
    int n_seqs, int T_draft, int H, int conv_group_size, int side, float eps, int k_conv = 4,
    bool compact_skip_anchors = false,
    cudaStream_t stream = nullptr);

extern void launch_nemo_batch_dflash2_selector_topk(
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

extern void launch_nemo_batch_dflash2_selector_walk(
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

extern void launch_nemo_batch_dflash2_extract_draft_tokens(
    const int32_t* seq_anchor_tok,
    const int32_t* seq_row_start,
    const int32_t* draft_toks_in,
    int32_t*       out_verify_tok,
    int n_seqs, int T_verify,
    bool input_is_compacted = true,
    const int32_t* vocab_ids = nullptr,
    cudaStream_t stream = nullptr);

// ============================================================================
// Group H — Track D3b (`A7-v2`): Batch StrideKV (`s=2`) & 8-Tok Micro-Page Cold-KV
// ============================================================================

// Record per-slot prev_pos on even steps & advance batch `d_stride_step` at end of decode step.
extern void launch_nemo_batch_stride_record_prev_pos(
    const int32_t* d_row_slot_ids,
    const int32_t* d_row_pos_ids,
    const int32_t* d_stride_step,
    int32_t*       d_slot_prev_pos, // [max_slots]
    int B, int max_slots, int stride_s,
    cudaStream_t stream = nullptr);

extern void launch_nemo_batch_stride_advance(
    int32_t*       d_stride_step,
    const int32_t* d_row_slot_ids,
    const int32_t* d_row_pos_ids,
    int B, int max_slots, int topk,
    cudaStream_t stream = nullptr);

// Ensure newly-written self-token(s) [prev_pos+1 .. row_pos] are in `d_topk[r, 0..topk-1]`
// on odd StrideKV reuse steps (or always when `force_patch == true` for Cold-KV boundary safety).
extern void launch_nemo_batch_stride_patch_self_tokens(
    int32_t*       d_topk,          // [B, topk]
    const int32_t* d_row_slot_ids,  // [B]
    const int32_t* d_row_pos_ids,   // [B]
    const int32_t* d_stride_step,   // optional [1]
    const int32_t* d_slot_prev_pos, // optional [max_slots]
    int B, int max_slots, int topk, int stride_s, bool force_patch,
    cudaStream_t stream = nullptr);

// Stride-gated batch FP8 DSA score & radix top-k (1-instruction early exit on odd StrideKV steps!)
extern void launch_nemo_batch_dsa_score_fp8_strided(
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
    cudaStream_t stream = nullptr);

extern void launch_nemo_batch_dsa_topk_select_strided(
    const float*   scores,
    const int32_t* d_row_slot_ids,
    const int32_t* d_row_pos_ids,
    int32_t*       topk_indices,
    int R_tile, int score_stride,
    int topk, int max_slots,
    int stride_s, const int32_t* d_stride_step,
    cudaStream_t stream = nullptr);

// Cold-skipping batch resident FP8 DSA scorer over `kv_desc` `sub[2]`/`sub[3]` & `d_blk_to_slot` (`blk_shift=3`)
extern void launch_nemo_batch_dsa_score_resident_fp8(
    const __half*              q_idx,          // [R_tile, 4, 128]
    const __half*              w_idx,          // [R_tile, 4]
    const NemoBatchKvPoolDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_slot_ids, // [R_tile]
    const int32_t*             d_row_pos_ids,  // [R_tile]
    const int32_t*             d_blk_to_slot,  // [max_blocks]
    int                        blks_per_slot,  // req_base = slot * blks_per_slot
    int                        max_blocks,
    float*                     scores,         // [R_tile, score_stride]
    int R_tile, int max_kv_len, int score_stride,
    int topk, float weight_scale,
    int stride_s = 1, const int32_t* d_stride_step = nullptr,
    cudaStream_t stream = nullptr);

// Batch 8-token micro-page Cold-KV scatter (`K8V8` / `K4V4`)
extern void launch_nemo_batch_qsa_kv_scatter_cold8(
    const __half*  K_in,               // [R_total, 256]
    const __half*  V_in,               // [R_total, 256]
    uint8_t*       d_hot_kv,           // [hot_cap, 4096 or 2048]
    float*         d_hot_sc,           // [hot_cap, 16]
    const int32_t* d_scatter_phys_blk, // [R_total]
    const int32_t* d_row_slot_ids,     // [R_total] (< 0 || >= max_slots -> skip)
    const int32_t* d_row_pos_ids,      // [R_total]
    int R_total, int max_slots, bool is_k4v4,
    cudaStream_t stream = nullptr);

// Batch 8-token micro-page Cold-KV Split-KV FlashDecode (`K8V8` / `K4V4`, reuses combine kernel!)
extern void launch_nemo_batch_qsa_decode_cold8(
    const __half*  Q,              // [B, Hq, 256]
    const uint8_t* d_hot_kv,       // [hot_cap, 4096 or 2048]
    const float*   d_hot_sc,       // [hot_cap, 16]
    const int32_t* d_blk_to_slot,  // [max_blocks]
    int            blks_per_slot,
    int            max_blocks,
    const int32_t* d_row_slot_ids, // [B]
    const int32_t* d_row_pos_ids,  // [B]
    const int32_t* d_sparse_idx,   // optional [B, topk]
    int            topk,
    void*          scratch,
    __half*        out,            // [B, Hq, 256]
    int B, int Hq, int n_splits, int max_slots, bool is_k4v4,
    float scale         = 0.0625f,
    cudaStream_t stream = nullptr);

} // namespace optc::nemo_batch
