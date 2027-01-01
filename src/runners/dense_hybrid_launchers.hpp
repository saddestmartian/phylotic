#pragma once
// Internal Pure-C++20 Launcher Interface for Dense-Hybrid Runner (Muse-Glimmer-30B + DFlash-2)
// ZERO `kernels/*.cuh` includes — allows `dense_hybrid_runner.cpp` to compile cleanly with
// host MSVC `cl.exe` in seconds while `dense_hybrid_attn_kernels.cu` and
// `dense_hybrid_gemm_kernels.cu` compile all sm_120a CUDA kernels under `-rdc=false`.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace optc {
class OptcReader;
struct GpuTokenLogprobPod;
}

namespace optc::dense_launch {

struct DenseUploadJob {
    uint64_t    file_offset = 0;
    uint64_t    nbytes      = 0;
    void*       d_dst       = nullptr;
    uint64_t    fnv1a_64    = 0;
    std::string name;
};

struct DenseUploadStats {
    size_t   tensor_count   = 0;
    uint64_t total_bytes    = 0;
    size_t   batch_count    = 0;
    size_t   dma_copies     = 0;
    size_t   n_threads      = 0;
    size_t   n_slots        = 0;
    size_t   slot_bytes     = 0;
    bool     used_mmap      = false;
    bool     used_direct_io = false;
};

DenseUploadStats upload_optc_tensors_bulk(
    const OptcReader& rd,
    std::vector<DenseUploadJob> jobs,
    bool verify_checksum,
    cudaStream_t target_stream);

// ============================================================================
// Compile-Time Constants & POD Descriptors (ABI-checked via static_assert in .cu)
// ============================================================================
static constexpr int kDenseAttnHeadDim       = 128;
static constexpr int kDenseAttnGlobalSplits  = 32;

static constexpr int kDFlash2HeadDim         = 128;
static constexpr int kDFlash2MaxBlockSize    = 32;
static constexpr int kDFlash2MaxTopK         = 16;
static constexpr int kDFlash2MaxTopK32       = 32;
static constexpr int kDFlash2MaxLayers       = 8;

static constexpr int kMaxTopK                = 64;
static constexpr int kStage1Blocks           = 256;
static constexpr int kTopkStage1Blocks       = 64;
static constexpr int kWhileRingCap           = 128;
static constexpr int kMaxWhileEos            = 8;
static constexpr int kSpecWhileMaxRounds     = 16;
static constexpr int kMaxSamTokens           = 64;
static constexpr int kSamBuckets             = 7;
static constexpr int kSamBucketSizes[kSamBuckets] = {4, 8, 16, 24, 32, 48, 64};

constexpr int choose_sam_bucket_idx(int T) noexcept {
    if (T <= 4)  return 0;
    if (T <= 8)  return 1;
    if (T <= 16) return 2;
    if (T <= 24) return 3;
    if (T <= 32) return 4;
    if (T <= 48) return 5;
    if (T <= 64) return 6;
    return -1;
}
static constexpr int kTreeMaxNodes           = 32;
static constexpr int kRunnerMaxSpecBlock     =
    (kDFlash2MaxBlockSize > 32) ? kDFlash2MaxBlockSize : 32;

enum DenseKvMode : int {
    DENSE_KV_BF16  = 0,
    DENSE_KV_K8V8  = 1,
    DENSE_KV_K4V4  = 2,
    DENSE_KV_NVFP4 = 3,
    DENSE_KV_K6V4  = 4,
};

struct DFlash2Nvfp4KvSliceBatchDesc {
    int n_layers;
    const uint64_t* W_q4[kDFlash2MaxLayers];
    const uint8_t*  W_s1[kDFlash2MaxLayers];
    const float*    W_s2[kDFlash2MaxLayers];
};

struct DFlash2CtxKvRingBatchDesc {
    int n_layers;
    const float*   k_norm_w[kDFlash2MaxLayers];
    __nv_bfloat16* K_ring[kDFlash2MaxLayers];
    __nv_bfloat16* V_ring[kDFlash2MaxLayers];
    int32_t        rcap[kDFlash2MaxLayers];
    uint8_t        apply_rope[kDFlash2MaxLayers];
};

struct DFlash2IngestTreeDesc {
    int n_layers;
    int H;
    int Hkv;
    int n_taps;
    float rope_theta;
    float rms_norm_eps;
    bool fc_is_nvfp4;
    const uint64_t*      fc_q4;
    const uint8_t*       fc_s1;
    const float*         fc_s2;
    const __nv_bfloat16* fc_bf16;
    const float*         hidden_norm_w;
    bool kv_is_nvfp4;
    DFlash2Nvfp4KvSliceBatchDesc kv_nvfp4;
    const __nv_bfloat16* kv_bf16[kDFlash2MaxLayers];
    DFlash2CtxKvRingBatchDesc    rings;
};

struct alignas(16) DFlash2TreePlanDevice {
    int32_t  size;
    int32_t  num_forks;
    int32_t  token_ids[32];
    int32_t  parent_idx[32];
    int32_t  depth[32];
    int32_t  abs_pos[32];
    int32_t  kv_slot[32];
    uint32_t ancestor_mask[32];
    int32_t  conv_tap[32][3];
    int32_t  child_offsets[33];
    int32_t  children[32];
    int32_t  dfs_order[32];
    int8_t   dfs_load_slot[32];
    int8_t   dfs_save_slot[32];
};

struct SampleParamsDevice {
    int32_t  top_k;
    float    temperature;
    float    top_p;
    float    min_p;
    uint64_t seed;
    float    presence_penalty;
    float    frequency_penalty;
    float    repetition_penalty;
};

struct alignas(64) WhileControlDevice {
    uint32_t steps_executed;
    uint32_t max_steps;
    int32_t  vocab_size;
    int32_t  use_pen;
    int32_t  num_eos;
    int32_t  pad0;
    int32_t  eos_ids[kMaxWhileEos];
};

struct alignas(64) WhileIoMapped {
    alignas(64) int32_t host_cancel;
    alignas(64) int32_t out_ring[kWhileRingCap];
};

struct alignas(64) SpecWhileControlDevice {
    uint32_t rounds_executed;
    uint32_t max_rounds;
    int32_t  emitted_tokens;
    int32_t  max_emit_tokens;
    int32_t  max_ctx;
    int32_t  B;
    int32_t  vocab_size;
    int32_t  use_pen;
    int32_t  num_eos;
    int32_t  last_n_commit;
    int32_t  last_accepted;
    int32_t  hit_eos_or_stop;
    int32_t  next_anchor_tok;
    int32_t  next_anchor_pos;
    int32_t  eos_ids[kMaxWhileEos];
};

struct alignas(64) SpecWhileRoundRecord {
    int32_t draft_tok[kRunnerMaxSpecBlock];
    int32_t pred_tok[kRunnerMaxSpecBlock];
    int32_t start_pos;
    int32_t accepted_draft;
    alignas(64) int32_t n_commit_ready;
};

struct alignas(64) SpecWhileIoMapped {
    alignas(64) int32_t  host_cancel;
    alignas(64) uint32_t rounds_executed;
    int32_t              next_anchor_tok;
    int32_t              next_anchor_pos;
    int32_t              pad_summary;
    alignas(64) SpecWhileRoundRecord rounds[kSpecWhileMaxRounds];
};

struct alignas(64) MappedIoBlock {
    int32_t  tok_in[kMaxSamTokens];
    int32_t  pos_ids[kMaxSamTokens];
    int32_t  anchor_tok;
    int32_t  anchor_pos;
    int32_t  use_pen;
    int32_t  pad0;
    float    draft_temperature;
    uint32_t pad1;
    uint64_t draft_seed;
    SampleParamsDevice sample_params;
    alignas(64) int32_t draft_tok[kRunnerMaxSpecBlock];
    alignas(64) int32_t out_tok[kMaxSamTokens];
};

// ============================================================================
// Group A: Attention Kernel Launchers (`dense_hybrid_attn_kernels.cu`)
// ============================================================================
size_t dense_global_m3_scratch_bytes(int max_T, int Hq, int max_splits) noexcept;
bool   optc_muse_rope_cache() noexcept;
bool   optc_muse_swa_suffix_m4() noexcept;
void   optc_set_muse_swa_suffix_m4(bool en) noexcept;

void launch_dense_precompute_rope_chunk(
    const int32_t* pos_ids, float2* rope_cos_sin, int T, float rope_theta,
    cudaStream_t stream = nullptr);

void launch_dense_swa_attn(
    const __nv_bfloat16* QKV_G,
    __nv_bfloat16* Q_scratch,
    __nv_bfloat16* K_chunk_scratch,
    __nv_bfloat16* V_chunk_scratch,
    __nv_bfloat16* K_ring,
    __nv_bfloat16* V_ring,
    __nv_bfloat16* Attn_out,
    float* part_m, float* part_l, float* part_o,
    const int32_t* pos_ids,
    int T, int Hq, int Hkv, int swa_window,
    bool has_gate, float rope_theta, float qk_scale_factor, float eps,
    cudaStream_t stream = nullptr,
    const float* q_gamma = nullptr, const float* k_gamma = nullptr,
    int ring_cap = 0, const float2* rope_cos_sin = nullptr);

void launch_dense_swa_t16_tree_m3(
    const __nv_bfloat16* QKV_G,
    __nv_bfloat16* Q_scratch,
    __nv_bfloat16* K_tree_scratch,
    __nv_bfloat16* V_tree_scratch,
    const __nv_bfloat16* K_ring,
    const __nv_bfloat16* V_ring,
    __nv_bfloat16* Attn_out,
    const int32_t* d_abs_pos,
    const int32_t* d_anchor_pos,
    const uint32_t* d_ancestor_mask,
    int B, int Hq, int Hkv, int swa_window,
    bool has_gate, float rope_theta, float qk_scale_factor, float eps,
    cudaStream_t stream = nullptr,
    const float* q_gamma = nullptr, const float* k_gamma = nullptr,
    int ring_cap = 0, const float2* rope_cos_sin = nullptr,
    float* part_m = nullptr, float* part_l = nullptr, float* part_o = nullptr,
    int part_max_splits = 0);

void launch_dense_swa_commit_tree_all_layers(
    const __nv_bfloat16* const* K_tree_ptrs,
    const __nv_bfloat16* const* V_tree_ptrs,
    __nv_bfloat16* const* K_ring_ptrs,
    __nv_bfloat16* const* V_ring_ptrs,
    const int32_t* d_anchor_pos,
    const int32_t* d_n_commit,
    const int32_t* d_win_path,
    int n_swa_layers, int Hkv, int ring_cap,
    cudaStream_t stream = nullptr);

void launch_dense_global_nope_attn(
    const __nv_bfloat16* QKV_G,
    __nv_bfloat16* Q_scratch,
    __nv_bfloat16* K_pages_bf16,
    __nv_bfloat16* V_pages_bf16,
    uint32_t* KV_pages_q,
    float* KV_pages_sc,
    __nv_bfloat16* Attn_out,
    float* part_m, float* part_l, float* part_o,
    const int32_t* page_table,
    const int32_t* pos_ids,
    int T, int Hq, int Hkv, DenseKvMode kv_mode,
    bool has_gate, float qk_scale_factor, float eps,
    cudaStream_t stream = nullptr,
    const float* q_gamma = nullptr, const float* k_gamma = nullptr,
    void* global_m3_scratch = nullptr,
    size_t global_m3_scratch_bytes = 0,
    int global_m3_max_splits = 170);

bool launch_dense_global_prep_and_decode_tree_m3(
    const __nv_bfloat16* QKV_G,
    const __nv_bfloat16* Gate,
    __nv_bfloat16* Q_scratch,
    __nv_bfloat16* K_pages_bf16,
    __nv_bfloat16* V_pages_bf16,
    uint32_t* KV_pages_q,
    float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* d_kv_slot,
    const int32_t* d_anchor_pos,
    const uint32_t* d_ancestor_mask,
    __nv_bfloat16* Attn_out,
    int T, int Hq, int Hkv, int prep_h_blks, int row_stride,
    DenseKvMode kv_mode, float scale_g, float eps,
    int max_splits, void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream = nullptr) noexcept;

void launch_dense_global_compact_tree_all_layers(
    __nv_bfloat16* const* K_pages_bf16_ptrs,
    __nv_bfloat16* const* V_pages_bf16_ptrs,
    uint32_t* const* KV_pages_q_ptrs,
    float* const* KV_pages_sc_ptrs,
    const int32_t* page_table,
    const int32_t* d_anchor_pos,
    const int32_t* d_n_commit,
    const int32_t* d_win_path,
    int n_global_layers, int Hkv, int kv_mode,
    cudaStream_t stream = nullptr,
    int host_anchor_pos = 0, int host_n_commit = 0) noexcept;

void launch_dense_global_kv_only_scatter(
    const __nv_bfloat16* KV_only,
    __nv_bfloat16* K_pages_bf16, __nv_bfloat16* V_pages_bf16,
    uint32_t* KV_pages_q, float* KV_pages_sc,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, int Hkv, DenseKvMode kv_mode, float eps, cudaStream_t stream);

// ============================================================================
// Group B: NVFP4 GEMM, DFlash-2 Drafter & Control/Sampler Launchers
//          (`dense_hybrid_gemm_kernels.cu`)
// ============================================================================
void   ensure_m4_smem_configured();
void   ensure_m6_smem_configured();
bool   optc_use_muse_prefill_m4();
bool   optc_use_muse_prefill_m6_1t();
bool   optc_use_muse_fused_prequant();
bool   optc_use_muse_t16_m2() noexcept;
bool   optc_muse_single_pass_t32_active() noexcept;
bool   optc_muse_dflash_pdl() noexcept;
size_t nvfp4_prefill_m4_scratch_bytes(int max_T, int max_K, int max_splitk_N = 8704);
size_t nvfp4_prefill_m4_prequant_only_bytes(int max_T, int max_K);
size_t nvfp4_tma_m6_scratch_bytes(int max_T, int max_K);
size_t nvfp4_t16_m2_splitk_y_part_bytes(int max_T, int max_N) noexcept;
int    dflash2_tree_effective_steps(int S, int B_verify, int max_depth = 0) noexcept;

void launch_nvfp4_dense_linear(
    const __nv_bfloat16* X_bf16,
    const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_bf16,
    int T, int N, int K,
    cudaStream_t stream = nullptr,
    uint32_t* scratch_x_q4 = nullptr, uint8_t* scratch_x_s1 = nullptr,
    float* splitk_y_part = nullptr, uint32_t* splitk_done_ctr = nullptr,
    bool bf16_act_prefill = true,
    void* prequant_scratch = nullptr, size_t prequant_scratch_bytes = 0,
    bool x_is_prequantized = false,
    bool is_mlp_1term = false);

void launch_bf16_dense_linear(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream = nullptr);

void launch_nvfp4_embed_lookup_norm(
    const int32_t* tok_ids,
    const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* H_out,
    int T, int V, int H, bool apply_scaleless_norm, float eps = 1e-5f,
    cudaStream_t stream = nullptr);

void launch_bf16_embed_lookup_norm(
    const int32_t* tok_ids, const __nv_bfloat16* W_bf16, __nv_bfloat16* H_out,
    int T, int V, int H, bool apply_scaleless_norm, float eps = 1e-5f,
    cudaStream_t stream = nullptr);

void launch_nvfp4_lm_head_f32(
    const __nv_bfloat16* H_in,
    const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* Logits,
    int T, int V, int H,
    float output_multiplier = 1.0f, float softcap = 0.0f,
    cudaStream_t stream = nullptr);

void launch_bf16_lm_head_f32(
    const __nv_bfloat16* H_in, const __nv_bfloat16* W_bf16, float* Logits,
    int T, int V, int H,
    float output_multiplier = 1.0f, float softcap = 0.0f,
    cudaStream_t stream = nullptr);

void launch_rmsnorm_bf16_f32w(
    const __nv_bfloat16* X, const float* W_f32, __nv_bfloat16* Y,
    int T, int H, float eps, cudaStream_t stream = nullptr);

void launch_post_norm_res_pre_norm_f32w(
    __nv_bfloat16* H_res, const __nv_bfloat16* sub_out,
    const float* post_w, const float* pre_w, __nv_bfloat16* X_next,
    int T, int H, float post_eps, float pre_eps,
    cudaStream_t stream = nullptr, __nv_bfloat16* tap_dst = nullptr);

bool launch_post_norm_res_pre_norm_prequant_m4(
    __nv_bfloat16* H_res, const __nv_bfloat16* sub_out,
    const float* post_w, const float* pre_w, __nv_bfloat16* X_next,
    int T, int H, float post_eps, float pre_eps,
    void* prequant_scratch, size_t prequant_bytes,
    bool emit_prequant = true, cudaStream_t stream = nullptr,
    __nv_bfloat16* tap_dst = nullptr, int tap_slot = -1, int n_taps = 0);

bool launch_post_norm_res_pre_norm_prequant_1t_m6(
    __nv_bfloat16* H_res, const __nv_bfloat16* sub_out,
    const float* post_w, const float* pre_w, __nv_bfloat16* X_next,
    int T, int H, float post_eps, float pre_eps,
    void* prequant_scratch, size_t prequant_bytes,
    bool emit_prequant = true, cudaStream_t stream = nullptr,
    __nv_bfloat16* tap_dst = nullptr, int tap_slot = -1, int n_taps = 0);

void launch_swiglu_packed_bf16(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out, int T, int I,
    cudaStream_t stream = nullptr);

bool launch_swiglu_packed_prequant_m4(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out, int T, int I,
    void* prequant_scratch, size_t prequant_bytes,
    bool emit_prequant = true, cudaStream_t stream = nullptr);

bool launch_swiglu_packed_prequant_1t_m6(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out, int T, int I,
    void* prequant_scratch, size_t prequant_bytes,
    bool emit_prequant = true, cudaStream_t stream = nullptr);

void launch_dflash2_bf16_linear_b16(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream = nullptr);

void launch_dflash2_nvfp4_linear(
    const __nv_bfloat16* X_bf16,
    const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_bf16, int T, int N, int K,
    cudaStream_t stream = nullptr);

void launch_dflash2_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* X_bf16,
    const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_bf16, int T, int I, int K,
    cudaStream_t stream = nullptr);

void launch_dflash2_nvfp4_batched_kv_slice(
    const __nv_bfloat16* X_bf16,
    const DFlash2Nvfp4KvSliceBatchDesc& desc,
    __nv_bfloat16* Y_all, int T, int N_kv, int K,
    cudaStream_t stream = nullptr, const int32_t* d_n_commit = nullptr);

void launch_dflash2_rmsnorm_bf16_f32w(
    const __nv_bfloat16* X, const float* W_f32, __nv_bfloat16* Y,
    int T, int H, float eps, cudaStream_t stream = nullptr,
    const int32_t* d_n_commit = nullptr);

void launch_dflash2_grouped_conv_apply(
    const __nv_bfloat16* X, const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta, __nv_bfloat16* Y,
    int B, int H, int conv_group_size, int side,
    cudaStream_t stream = nullptr, int conv_kernel_size = 2);

void launch_dflash2_conv_res_norm_bf16(
    const __nv_bfloat16* X_in, const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta, __nv_bfloat16* H_res,
    const float* norm_w, __nv_bfloat16* X_norm_out,
    int B, int H, int conv_group_size, int side, float eps,
    cudaStream_t stream = nullptr, int norm_row_offset = 0,
    int conv_kernel_size = 2);

void launch_dflash2_qkv_prep_block(
    const __nv_bfloat16* QKV_block, const float* q_norm_w, const float* k_norm_w,
    const int32_t* d_anchor_pos,
    __nv_bfloat16* Q_out, __nv_bfloat16* K_out, __nv_bfloat16* V_out,
    int B, int Hq, int Hkv, float rope_theta, float eps,
    cudaStream_t stream = nullptr, bool apply_rope = true);

void launch_dflash2_noncausal_swa_attn(
    const __nv_bfloat16* Q_block,
    const __nv_bfloat16* K_ctx_ring, const __nv_bfloat16* V_ctx_ring,
    const __nv_bfloat16* K_block, const __nv_bfloat16* V_block,
    __nv_bfloat16* Out, const int32_t* d_anchor_pos,
    int B, int Hq, int Hkv, int swa_window,
    cudaStream_t stream = nullptr, int ring_cap = 0,
    float* part_m = nullptr, float* part_l = nullptr, float* part_o = nullptr,
    int max_splits = 0);

void launch_dflash2_ctx_kv_prep_ring(
    const __nv_bfloat16* KV_ctx, const float* k_norm_w, const int32_t* pos_ids,
    __nv_bfloat16* K_ring, __nv_bfloat16* V_ring,
    int T_ctx, int Hkv, int swa_window, float rope_theta, float eps,
    cudaStream_t stream = nullptr, int ring_cap = 0, bool apply_rope = true);

void launch_dflash2_ctx_kv_prep_ring_batched(
    const __nv_bfloat16* KV_ctx_all, const DFlash2CtxKvRingBatchDesc& desc,
    const int32_t* pos_ids, int T_ctx, int Hkv, float rope_theta, float eps,
    cudaStream_t stream = nullptr);

void launch_dflash2_ingest_ctx_kv_tree(
    const DFlash2IngestTreeDesc& desc,
    const __nv_bfloat16* d_tap_buf,
    const int32_t* d_win_path, const int32_t* d_n_commit, const int32_t* d_pos_ref,
    __nv_bfloat16* d_tap_compact, __nv_bfloat16* d_ctx_proj, __nv_bfloat16* d_ctx_kv_all,
    int T_cap, bool pos_is_post_commit = false, cudaStream_t stream = nullptr);

void launch_dflash2_candidate_selector(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    int32_t* out_block_toks,
    int S, int K_sel, int R, int V,
    float temperature = 0.0f, uint64_t seed = 0,
    cudaStream_t stream = nullptr,
    const int32_t* vocab_ids = nullptr, int V_global = 0);

void launch_dflash2_candidate_selector_dev(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    const float* d_temperature, const uint64_t* d_seed,
    int32_t* out_block_toks,
    int S, int K_sel, int R, int V,
    cudaStream_t stream = nullptr,
    const int32_t* vocab_ids = nullptr, int V_global = 0);

void launch_dflash2_candidate_selector_tree(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    DFlash2TreePlanDevice* out_plan,
    int S, int K_sel, int R, int V_draft, int B_verify,
    int max_depth = 0, int max_fanout = 6, float tau_tree = 1.0f,
    cudaStream_t stream = nullptr,
    const int32_t* vocab_ids = nullptr, int V_global = 0,
    int32_t* out_block_toks = nullptr, const float* d_tau_tree = nullptr);

void launch_dflash2_nvfp4_draft_head_selector_tree(
    const __nv_bfloat16* H_in,
    const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    DFlash2TreePlanDevice* out_plan,
    int S, int K_sel, int R, int V_draft, int H, int B_verify,
    int max_depth = 0, int max_fanout = 6, float tau_tree = 1.0f,
    float output_multiplier = 1.0f,
    cudaStream_t stream = nullptr,
    const int32_t* vocab_ids = nullptr, int V_global = 0,
    int32_t* out_block_toks = nullptr, const float* d_tau_tree = nullptr,
    float* logits_fallback = nullptr);

void launch_dflash2_swa_ring_backup(
    __nv_bfloat16* K_ring, __nv_bfloat16* V_ring,
    __nv_bfloat16* K_backup, __nv_bfloat16* V_backup,
    int pos_base, int n_slots, int Hkv, int swa_window,
    cudaStream_t stream = nullptr, int ring_cap = 0);

void launch_dflash2_swa_ring_backup_batched_dev(
    __nv_bfloat16* const* K_rings, __nv_bfloat16* const* V_rings,
    __nv_bfloat16* const* K_backups, __nv_bfloat16* const* V_backups,
    const int32_t* d_pos_base, int n_slots, int Hkv, int swa_window, int n_swa,
    cudaStream_t stream = nullptr, int ring_cap = 0);

void launch_dflash2_swa_ring_restore_tail(
    __nv_bfloat16* K_ring, __nv_bfloat16* V_ring,
    __nv_bfloat16* K_backup, __nv_bfloat16* V_backup,
    int pos_base, int n_commit, int total_slots, int Hkv, int swa_window,
    cudaStream_t stream = nullptr, int ring_cap = 0);

void launch_dflash2_swa_ring_restore_tail_batched(
    __nv_bfloat16* const* K_rings, __nv_bfloat16* const* V_rings,
    __nv_bfloat16* const* K_backups, __nv_bfloat16* const* V_backups,
    int pos_base, int n_commit, int total_slots, int Hkv, int swa_window, int n_swa,
    cudaStream_t stream = nullptr, int ring_cap = 0);

// Runner-local M3 & sampler/WHILE kernel launchers (`dense_hybrid_gemm_kernels.cu`)
void launch_dense_broadcast_mask_embed(
    const __nv_bfloat16* mask_embed, __nv_bfloat16* draft_h, int B, int H, cudaStream_t stream);

void launch_post_norm_res_pre_norm_with_tap(
    __nv_bfloat16* H_res, const __nv_bfloat16* sub_out,
    const float* post_w, const float* pre_w, __nv_bfloat16* X_next,
    __nv_bfloat16* Taps_dst, int T, int H, int tap_slot, int n_taps,
    float post_eps, float pre_eps, cudaStream_t stream);

void launch_dense_dflash2_ctx_kv_commit_batched(
    const __nv_bfloat16* KV_staged,
    const float* const* k_norm_ptrs,
    __nv_bfloat16* const* K_ring_ptrs,
    __nv_bfloat16* const* V_ring_ptrs,
    const int32_t* d_anchor_pos,
    const SpecWhileControlDevice* d_ctrl,
    int B_stride, int Hkv, int rcap, int n_layers, float rope_theta, float eps,
    cudaStream_t stream);

void launch_sample_logits(
    const float* Logits, float* blk_val, int32_t* blk_idx,
    const int32_t* pos_ids, int32_t* out_tok, int32_t* out_tok_mapped,
    int T, int V,
    const SampleParamsDevice* d_params,
    const int32_t* d_token_counts,
    const int32_t* d_use_pen,
    bool greedy_only,
    cudaStream_t stream,
    const int32_t* d_batch_toks = nullptr,
    int32_t apply_batch_pen = 0);

void launch_dense_while_init(
    WhileControlDevice* d_ctrl, SampleParamsDevice* d_sp, int32_t* d_use_pen,
    int32_t* d_tok_in, int32_t* d_pos_ids, int32_t* d_token_counts,
    SampleParamsDevice sp_val, WhileControlDevice ctrl_init,
    int32_t first_tok, int32_t first_pos, cudaStream_t stream);

void launch_dense_while_epilogue(
    const int32_t* d_out_tok, int32_t* d_tok_in, int32_t* d_pos_ids,
    int32_t* d_token_counts, WhileControlDevice* d_ctrl,
    int32_t* d_out_ring_mapped, const int32_t* d_host_cancel_mapped,
    cudaGraphConditionalHandle while_handle, cudaStream_t stream);

void launch_dense_spec_while_init(
    SpecWhileControlDevice* d_ctrl, SampleParamsDevice* d_sp, int32_t* d_use_pen,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos, float* d_draft_temp, uint64_t* d_draft_seed,
    int32_t* d_pos_ids, int32_t* d_token_counts,
    SampleParamsDevice sp_val, SpecWhileControlDevice ctrl_init,
    int32_t first_anchor, int32_t first_pos, cudaStream_t stream);

void launch_dense_tree_spec_while_init(
    SpecWhileControlDevice* d_ctrl, SampleParamsDevice* d_sp, int32_t* d_use_pen,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos, float* d_draft_temp, uint64_t* d_draft_seed,
    float* d_tree_tau, int32_t* d_token_counts,
    SampleParamsDevice sp_val, SpecWhileControlDevice ctrl_init,
    float draft_temp, uint64_t draft_seed, float tree_tau, cudaStream_t stream);

void launch_dense_spec_while_accept(
    const int32_t* d_draft_toks, const int32_t* d_pred_toks,
    int32_t* d_token_counts, SpecWhileControlDevice* d_ctrl, cudaStream_t stream);

void launch_dense_spec_while_epilogue(
    const int32_t* d_draft_toks, const int32_t* d_pred_toks,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos, int32_t* d_pos_ids,
    int32_t* d_token_counts, SpecWhileControlDevice* d_ctrl,
    SpecWhileIoMapped* d_io_mapped, cudaGraphConditionalHandle while_handle,
    cudaStream_t stream);

void launch_dense_tree_spec_while_verify_clamp_publish(
    bool use_pdl, bool emit_if_draft,
    const int32_t* d_out_tok, const DFlash2TreePlanDevice* d_plan,
    int32_t* d_win_path, int32_t* d_emit_tokens, int32_t* d_n_commit,
    int32_t* d_pre_anchor_pos, int32_t* d_anchor_tok, int32_t* d_anchor_pos,
    int32_t* d_token_counts, SpecWhileControlDevice* d_ctrl,
    SpecWhileIoMapped* d_io_mapped,
    cudaGraphConditionalHandle while_handle,
    cudaGraphConditionalHandle if_draft_handle,
    cudaStream_t stream);

void launch_dense_stage_t1_inputs(
    const MappedIoBlock* io, int32_t* d_tok_in, int32_t* d_pos_ids,
    SampleParamsDevice* d_sp, int32_t* d_use_pen, int32_t* d_token_counts,
    int V, cudaStream_t stream);

void launch_dense_stage_spec_inputs(
    const MappedIoBlock* io, int32_t* d_anchor_tok, int32_t* d_anchor_pos,
    float* d_draft_temp, uint64_t* d_draft_seed, int32_t* d_pos_ids,
    SampleParamsDevice* d_sp, int32_t* d_use_pen, int32_t* d_token_counts,
    int B, int V, cudaStream_t stream);

void launch_dense_copy_i32_vec(
    const int32_t* src, int32_t* dst, int n, cudaStream_t stream);

void launch_dense_publish_spec_out(
    const int32_t* d_draft_toks, const int32_t* d_pred_toks,
    MappedIoBlock* io, int B, cudaStream_t stream);

void launch_dense_increment_token_counts(
    int32_t* counts, const int32_t* toks, int n, int V, cudaStream_t stream);

// ============================================================================
// Group C: Phase 2 Continuous Batching (`c=2..64`) POD Descriptors & Launchers
//          (`src/runners/dense_hybrid_batch_kernels.cu`, sm_120a, -rdc=false)
// ============================================================================
static constexpr int kDenseBatchMaxSlots        = 64;
static constexpr int kDenseBatchMaxSubTensors   = 4;
static constexpr int kDenseBatchMaxTokBudget    = 4096;  // Max Sarathi B_tok (pure prefill up to 4096)
static constexpr int kDenseBatchNumGraphBuckets = 11;   // {1,2,4,8,16,24,32,40,48,56,64}
static constexpr int kDenseBatchMaxPenaltyToks  = 64;   // Sparse per-slot penalty cap (or overflow map)

// ABI-identical mirror of `optc::PagedKvDeviceView` (`include/optc/paged_kv_pool.hpp:97-109`).
// Static-asserted in `dense_hybrid_runner.cpp` and `dense_hybrid_batch_kernels.cu`.
struct DenseBatchGlobalKvDesc {
    uint8_t* pool_base          = nullptr;
    int32_t* d_block_tables     = nullptr; // [max_slots, bt_stride]
    int32_t  bt_stride          = 0;       // max_pages_per_slot
    int32_t  max_slots          = 0;
    int32_t  num_layers         = 0;
    int32_t  page_tokens        = 512;
    int32_t  num_sub_tensors    = 0;
    uint64_t page_stride_bytes  = 0;
    uint64_t layer_stride_bytes = 0;
    uint64_t sub_offsets[kDenseBatchMaxSubTensors] = {0, 0, 0, 0};
    uint64_t sub_bytes[kDenseBatchMaxSubTensors]   = {0, 0, 0, 0};
};

// Slot-indexed SWA-2048 ring slab descriptor backed by `LazySlotStateSlab`.
// Layout per slot (identical for Slot[0] solo alias AND Slots[1..63] VMM slabs!):
//   For SWA layer `s in [0..n_swa-1]`:
//     K_ring(slot, s) = slot_base + (2 * s + 0) * swa_ring_bytes
//     V_ring(slot, s) = slot_base + (2 * s + 1) * swa_ring_bytes
//   where `swa_ring_bytes = align_up_256(Hkv * ring_cap * 128 * sizeof(__nv_bfloat16))`.
// VERIFIED against `dense_hybrid_runner.cpp:4189-4192`: `StaticVramArena` allocates
// `d_swa_k_[0], d_swa_v_[0], d_swa_k_[1], d_swa_v_[1], ...` consecutively with `kAlign=256`,
// so `d_slot_ptrs[0] = d_swa_k_[0]` matches this layout with ZERO byte offset and ZERO copies!
struct DenseBatchSwaSlabDesc {
    void* const* d_slot_ptrs    = nullptr; // [max_slots] from `LazySlotStateSlab::d_slot_ptrs()`
    size_t       swa_ring_bytes = 0;       // align_up_256(Hkv * ring_cap * 128 * 2)
    int32_t      n_swa_layers   = 0;
    int32_t      ring_cap       = 0;       // swa_ring_cap_ (e.g. 2112 or 2048)
    int32_t      swa_window     = 2048;
    int32_t      max_slots      = kDenseBatchMaxSlots;
};

// Sparse per-slot repetition/presence/frequency penalty entry (replaces 49.3 MiB dense [64, V]!).
struct SparsePenaltyEntry {
    int32_t token_id = -1;
    int32_t count    = 0;
};

// Device view of per-emit-row sparse penalty slices (`n_emit <= 64`).
struct DenseBatchSparsePenalties {
    const SparsePenaltyEntry* entries     = nullptr; // Flat CSR array of (token_id, count)
    const int32_t*            row_offsets = nullptr; // [n_emit + 1] CSR offsets
    const int32_t*            use_pen     = nullptr; // [n_emit] 0 or 1
};

// Device-resident per-step batch metadata (uploaded once per step via single async H2D memcpy;
// fixed pointers allow pre-captured bucketed CUDA Graphs `{1,2,4,8,16,24,32,40,48,56,64}`!).
struct alignas(64) DenseBatchStepMetaDevice {
    int32_t n_rows;                                     // Real + padded rows (== bucket for graphed decode)
    int32_t n_seqs;                                     // Number of sequences in step (<= 64)
    int32_t n_emit;                                     // Number of emit rows sent to lm_head (<= 64)
    int32_t pad0;
    int32_t row_to_slot[kDenseBatchMaxTokBudget];       // [n_rows]: physical slot [0..63], or -1 for dummy padding!
    int32_t row_pos[kDenseBatchMaxTokBudget];           // [n_rows]: absolute token position (0 for dummy padding)
    int32_t seq_slots[kDenseBatchMaxSlots];             // [n_seqs]: physical slot [0..63], or -1 for dummy padding!
    int32_t seq_cu_rows[kDenseBatchMaxSlots + 1];       // [n_seqs + 1]: CSR row boundaries in [0..n_rows]
    int32_t seq_start_pos[kDenseBatchMaxSlots];         // [n_seqs]: starting pos of sequence's chunk in this step
    int32_t seq_kv_lens[kDenseBatchMaxSlots];           // [n_seqs]: total KV len AFTER this step (start_pos + len)
    int32_t emit_row_idx[kDenseBatchMaxSlots];          // [n_emit]: source row in [0..n_rows-1] to gather for lm_head
    int32_t emit_slot_id[kDenseBatchMaxSlots];          // [n_emit]: physical slot [0..63], or -1 for dummy padding
    int32_t emit_pos[kDenseBatchMaxSlots];              // [n_emit]: abs pos of emit row (for Philox4x32-10 RNG!)
    SampleParamsDevice emit_sample_params[kDenseBatchMaxSlots]; // [n_emit]: per-request sampling params
};

// 1. Batched RoPE cos/sin table precomputation (`[n_rows, 64] float2`; skips `row_to_slot[r] < 0`).
void launch_dense_batch_precompute_rope(
    const int32_t* d_row_pos,
    const int32_t* d_row_to_slot,
    float2*        d_rope_cos_sin,
    int n_rows, float rope_theta,
    cudaStream_t stream = nullptr);

// 2. Batched Decode-Only (`n_tokens == 1` per seq, bucketed CUDA-Graph safe!) SWA-2048 Attention:
//    Fuses QK-norm + NeoX RoPE + direct slot-ring write (skipping `slot_id < 0`!) +
//    slot-indexed Split-KV FlashDecode + fused `* sigmoid(Gate)`.
//    `grid` is fixed by `bucket_seqs` (`{1,2,4,8,16,24,32,40,48,56,64}`), reading `seq_slots`/`row_pos` on device!
void launch_dense_batch_swa_decode(
    const __nv_bfloat16*        QKV_G,          // [bucket_seqs, row_stride]
    __nv_bfloat16*              Q_scratch,      // [bucket_seqs, Hq, 128]
    const DenseBatchSwaSlabDesc& swa_slab,      // d_slot_ptrs + swa_ring_bytes + ring_cap + swa_window
    int                         swa_layer_idx,  // [0 .. n_swa-1]
    __nv_bfloat16*              Attn_out,       // [bucket_seqs, Hq, 128]
    float*                      part_m,         // [bucket_seqs, Hq, max_splits]
    float*                      part_l,         // [bucket_seqs, Hq, max_splits]
    float*                      part_o,         // [bucket_seqs, Hq, max_splits, 128]
    const int32_t*              d_row_to_slot,  // [bucket_seqs] (-1 = dummy no-op!)
    const int32_t*              d_row_pos,      // [bucket_seqs]
    int bucket_seqs, int Hq, int Hkv, bool has_gate,
    float rope_theta, float qk_scale_factor, float eps,
    int max_splits,
    const float2*               d_rope_cos_sin = nullptr,
    cudaStream_t                stream         = nullptr);

// 3. Batched Mixed / Varlen Sarathi SWA-2048 Attention (`any_prefill == true`, `n_rows <= B_tok`):
//    Lock #4 safe (ZERO ring overwrite aliasing!):
//      Step A: QK-norm + NeoX RoPE -> `Q_scratch [n_rows, Hq, 128]` + linear `K_chunk`/`V_chunk [n_rows, Hkv, 128]`.
//      Step B: Per-sequence causal SWA attention reading pre-chunk `swa_slab(slot, swa_layer_idx)` + linear chunk KV.
//      Step C: Commit trailing `min(seq_len_in_chunk, swa_window)` tokens per sequence into `swa_slab(slot, swa_layer_idx)`.
void launch_dense_batch_swa_varlen(
    const __nv_bfloat16*        QKV_G,          // [n_rows, row_stride]
    __nv_bfloat16*              Q_scratch,      // [n_rows, Hq, 128]
    __nv_bfloat16*              K_chunk,        // [n_rows, Hkv, 128]
    __nv_bfloat16*              V_chunk,        // [n_rows, Hkv, 128]
    const DenseBatchSwaSlabDesc& swa_slab,
    int                         swa_layer_idx,
    __nv_bfloat16*              Attn_out,       // [n_rows, Hq, 128]
    const int32_t*              d_row_to_slot,  // [n_rows]
    const int32_t*              d_row_pos,      // [n_rows]
    const int32_t*              d_seq_slots,    // [n_seqs]
    const int32_t*              d_seq_cu_rows,  // [n_seqs + 1]
    const int32_t*              d_seq_start_pos,// [n_seqs]
    int n_rows, int n_seqs, int Hq, int Hkv, bool has_gate,
    float rope_theta, float qk_scale_factor, float eps,
    const float2*               d_rope_cos_sin = nullptr,
    cudaStream_t                stream         = nullptr);

// 4. Batched Global NoPE QK-Norm + Multi-Slot `PagedKvDeviceView` Scatter (`BF16`/`K8V8`/`K4V4`/`NVFP4`):
//    Writes Q -> `Q_scratch [n_rows, Hq, 128]` and K/V -> `kv_desc.page_sub_ptr(lookup_page(slot, pos>>9), global_layer_idx, 0/1)`.
//    Skips any row with `d_row_to_slot[r] < 0` (100% CUDA-Graph bucket padding safe!).
void launch_dense_batch_global_prep_scatter(
    const __nv_bfloat16*          QKV_G,            // [n_rows, row_stride]
    __nv_bfloat16*                Q_scratch,        // [n_rows, Hq, 128]
    const DenseBatchGlobalKvDesc& kv_desc,
    int                           global_layer_idx, // [0 .. n_global-1]
    const int32_t*                d_row_to_slot,    // [n_rows]
    const int32_t*                d_row_pos,        // [n_rows]
    int n_rows, int Hq, int Hkv, DenseKvMode kv_mode,
    bool has_gate, float eps,
    cudaStream_t stream = nullptr);

// 5. Batched Decode-Only (`bucket_seqs in {1..64}`, CUDA-Graph safe!) Global NoPE Split-KV Attention:
//    Supports `BF16`, `K8V8`, `K4V4`, `NVFP4` via `kv_desc`, deterministic ascending Split-KV reduce
//    + fused `* sigmoid(Gate)`. Skips `d_row_to_slot[r] < 0` cleanly (zero NaN, zero OOB!).
void launch_dense_batch_global_decode(
    const __nv_bfloat16*          Q_scratch,        // [bucket_seqs, Hq, 128]
    const __nv_bfloat16*          QKV_G,            // [bucket_seqs, row_stride] (for Gate slice)
    const DenseBatchGlobalKvDesc& kv_desc,
    int                           global_layer_idx, // [0 .. n_global-1]
    __nv_bfloat16*                Attn_out,         // [bucket_seqs, Hq, 128]
    void*                         m3_scratch,       // Reuses `global_m3_scratch_` (32.5 MiB!)
    size_t                        m3_scratch_bytes,
    const int32_t*                d_row_to_slot,    // [bucket_seqs]
    const int32_t*                d_row_pos,        // [bucket_seqs]
    int bucket_seqs, int Hq, int Hkv, DenseKvMode kv_mode,
    bool has_gate, float qk_scale_factor, int max_splits,
    cudaStream_t stream = nullptr);

// 6. Batched Mixed / Varlen Sarathi Global NoPE Causal Attention (`n_rows <= B_tok`):
//    Must be called AFTER `launch_dense_batch_global_prep_scatter` has scattered all `n_rows` into `kv_desc`.
//    Each row `r` in sequence `s` attends causally over `[0 .. row_pos[r]]` via `kv_desc.lookup_page(slot, k>>9)`!
void launch_dense_batch_global_varlen(
    const __nv_bfloat16*          Q_scratch,        // [n_rows, Hq, 128]
    const __nv_bfloat16*          QKV_G,            // [n_rows, row_stride] (for Gate slice)
    const DenseBatchGlobalKvDesc& kv_desc,
    int                           global_layer_idx,
    __nv_bfloat16*                Attn_out,         // [n_rows, Hq, 128]
    const int32_t*                d_row_to_slot,    // [n_rows]
    const int32_t*                d_row_pos,        // [n_rows]
    int n_rows, int Hq, int Hkv, DenseKvMode kv_mode,
    bool has_gate, float qk_scale_factor,
    cudaStream_t stream = nullptr);

// 7. Gather ONLY `n_emit <= 64` rows from `X_all [n_rows, H]` into contiguous `X_emit [n_emit, H]`
//    before `run_lm_head(X_emit, n_emit)` (never runs lm_head on interior prefill chunk tokens!).
void launch_dense_batch_gather_emit_rows(
    const __nv_bfloat16* X_all,       // [n_rows, H]
    const int32_t*       d_emit_idx,  // [n_emit]
    const int32_t*       d_emit_slot, // [n_emit] (-1 -> zero row)
    __nv_bfloat16*       X_emit,      // [n_emit, H]
    int n_emit, int H,
    cudaStream_t stream = nullptr);

// 8. Batched Per-Row Sampler (`SampleParamsDevice[n_emit]` + `DenseBatchSparsePenalties`):
//    Exact greedy argmax tie-breaking (value desc, token_id asc) and exact Philox4x32-10 sampled parity
//    with solo `launch_sample_logits` (`dense_hybrid_gemm_kernels.cu:567-1484`).
//    Rows with `d_emit_slot[r] < 0` write `-1` to `out_tok[r]` / `out_tok_mapped[r]`.
void launch_dense_batch_sample_logits(
    const float*                     Logits,          // [n_emit, V] (reuses `d_logits_`!)
    float*                           blk_val,         // Reuses `d_argmax_val_`!
    int32_t*                         blk_idx,         // Reuses `d_argmax_idx_`!
    const SampleParamsDevice*        d_emit_params,   // [n_emit]
    const int32_t*                   d_emit_pos,      // [n_emit]
    const int32_t*                   d_emit_slot,     // [n_emit]
    const DenseBatchSparsePenalties& penalties,       // Sparse CSR penalties (nullable when inactive)
    int32_t*                         out_tok,         // [n_emit]
    int32_t*                         out_tok_mapped,  // optional [n_emit] zero-copy mapped host out
    int n_emit, int V,
    cudaStream_t stream = nullptr);

// 9. Solo -> Paged Global KV D2D Migration Kernel (used during `c=1 -> c=2` `try_promote_solo()`):
//    Copies `n_pages` from legacy solo per-layer arrays `d_solo_a_ptrs[n_global]` / `d_solo_b_ptrs[n_global]`
//    into `kv_desc` physical pages assigned to `slot_id = 0` (`~8.4 us` @ 4K ctx on RTX 5090!).
void launch_dense_copy_solo_global_to_paged(
    const uint8_t* const*         d_solo_a_ptrs, // [n_global] (K_bf16 or KV_q)
    const uint8_t* const*         d_solo_b_ptrs, // [n_global] (V_bf16 or KV_sc)
    const DenseBatchGlobalKvDesc& kv_desc,
    int32_t                       slot_id,       // 0
    int32_t                       n_pages,
    size_t                        solo_page_bytes_a,
    size_t                        solo_page_bytes_b,
    cudaStream_t                  stream = nullptr);

// 10. Optional Batch Scratch Sizing Helper for `launch_dense_batch_swa_decode` Split-KV partials
//     (fits in `64 * 32 * 8 * (2 + 128) * 4 B = 8.125 MiB` when `max_splits = 8`!).
size_t dense_batch_swa_decode_scratch_bytes(int max_slots, int Hq, int max_splits) noexcept;

// ============================================================================
// Group D: PR #39 Batched DFlash-2 Speculation (`c=2..8`, `T_draft <= 32`)
//          POD Descriptors & Launchers (`src/runners/dense_hybrid_batch_kernels.cu`)
// ============================================================================
static constexpr int kDFlash2BatchMaxSlots   = 8;
static constexpr int kDFlash2BatchMaxLayers  = 8;
static constexpr int kDFlash2BatchMaxTokens  = 32;
static constexpr int kDFlash2BatchSwaSplits  = 4;
static constexpr int kDFlash2BatchTopKBlocks = 64;

// ABI-identical mirror of `optc::kernels::DFlash2BatchIngestDesc` (`kernels/dflash2_batch_drafter.cuh`).
// Static-asserted in `src/runners/dense_hybrid_batch_kernels.cu`.
struct DFlash2BatchIngestDesc {
    int          n_layers                           = 0;
    int          Hkv                                = 0;
    int          uniform_ring_cap                   = 0;
    float        rope_theta                         = 500000.0f;
    float        eps                                = 1e-6f;
    const float* k_norm_w[kDFlash2BatchMaxLayers]   = {};
    int          ring_caps[kDFlash2BatchMaxLayers]  = {};
    uint8_t      apply_rope[kDFlash2BatchMaxLayers] = {};
};

void launch_dflash2_batch_pack_draft_inputs(
    const int32_t* seq_anchor_tok,
    const int32_t* seq_start_pos,
    const int32_t* seq_row_start,
    int32_t*       out_tok_ids,
    int32_t*       out_abs_pos,
    int n_seqs, int T_draft, int32_t mask_token_id,
    cudaStream_t stream = nullptr,
    int32_t* out_row_seq = nullptr,
    int32_t* out_row_local = nullptr);

void launch_dflash2_batch_embed_norm0(
    const __nv_bfloat16* W_embed,
    const float*         norm0_w,
    const int32_t*       tok_ids,
    __nv_bfloat16*       H_out,
    __nv_bfloat16*       X_norm_out,
    int T_draft, int H, int V, float eps,
    cudaStream_t stream = nullptr);

void launch_dflash2_batch_ingest_ctx_kv_varlen(
    const __nv_bfloat16*          KV_ctx_all,
    const DFlash2BatchIngestDesc& desc,
    void* const*                  d_slot_kv_ptrs,
    const int32_t*                seq_slot_id,
    const int32_t*                seq_row_start,
    const int32_t*                seq_start_pos,
    int n_seqs, int T_acc,
    cudaStream_t stream = nullptr);

void launch_dflash2_batch_dyn_conv_varlen(
    const __nv_bfloat16* X,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta,
    __nv_bfloat16*       Y,
    const int32_t*       seq_row_start,
    int n_seqs, int T_draft, int H, int conv_group_size, int side, int k_conv = 2,
    cudaStream_t stream = nullptr);

void launch_dflash2_batch_qkv_prep_block(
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
    bool apply_rope = true,
    cudaStream_t stream = nullptr,
    const int32_t* seq_kv_pos_base = nullptr,
    float* part_m = nullptr,
    float* part_l = nullptr,
    float* part_o = nullptr,
    int max_splits = 0);

void launch_dflash2_batch_conv_res_norm_bf16(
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

void launch_dflash2_batch_selector_topk(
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
    bool scored_is_compacted = true,
    cudaStream_t stream = nullptr);

void launch_dflash2_batch_extract_draft_tokens(
    const int32_t* seq_anchor_tok,
    const int32_t* seq_row_start,
    const int32_t* draft_toks_in,
    int32_t*       out_verify_tok,
    int n_seqs, int T_verify,
    bool input_is_compacted = true,
    const int32_t* vocab_ids = nullptr,
    cudaStream_t stream = nullptr);

// ============================================================================
// Group E: Track D5 On-GPU Top-K Logprobs Extractor (`gpu_top_logprobs.cuh`)
//          (`src/runners/dense_hybrid_batch_kernels.cu`, sm_120a, -rdc=false)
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
    cudaStream_t stream = nullptr);

void launch_dense_apply_token_bitmask(
    float* d_logits,
    const uint32_t* d_bitmask,
    int vocab_size,
    cudaStream_t stream = nullptr);

void launch_dense_apply_token_bitmask_batch(
    float* d_logits,
    const uint32_t* d_bitmasks,
    int n_rows,
    int vocab_size,
    size_t logit_row_stride,
    size_t mask_row_stride_words,
    const uint8_t* d_row_active,
    cudaStream_t stream = nullptr);

// ============================================================================
// Group F: Zero-Tax Inline Rank-1 Steering (`kernels/rank1_steering.cuh`)
//          (`src/runners/dense_hybrid_gemm_kernels.cu`, sm_120a, -rdc=false)
// ============================================================================
void launch_dense_rank1_add_bf16_inplace(
    const __nv_bfloat16* x_in,
    __nv_bfloat16*       out_io,
    const float*         a_vec,
    const float*         b_vec,
    const float*         d_row_scales,
    const float*         d_scalar_scale,
    float                host_scale,
    int                  num_tokens,
    int                  K,
    int                  N,
    int64_t              x_row_stride,
    int64_t              out_row_stride,
    int64_t              out_col_offset,
    cudaStream_t         stream = nullptr);

} // namespace optc::dense_launch
