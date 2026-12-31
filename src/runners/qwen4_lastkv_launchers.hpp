#pragma once
// Pure-C++20 Launcher Interface for Cross-Layer KV Sharing (LastKV)
// (`src/runners/qwen4_lastkv_launchers.hpp`)
//
// ZERO `kernels/*.cuh` includes — keeps `include/optc/engine.hpp` and `qwen4_backend.cu`
// fast to compile while `src/runners/qwen4_lastkv_kernels.cu` compiles all sm_120a LastKV
// kernels under `-rdc=false` (0 B spills, 0 B stack, 0 [R+UR]).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace optc::q4_lastkv {

static constexpr int kLastKvDefaultSplits = 16;

enum class LastKvStorageKind : uint8_t {
    BF16   = 0,
    K8V8   = 1,
    K4V4   = 2,
    NVFP4  = 3,
    DEFECT = 4,
};

struct LastKvAdapterDesc {
    const float*         mk_rope_a = nullptr;
    const float*         mk_rope_b = nullptr;
    const __nv_bfloat16* mk_nope   = nullptr;
    const __nv_bfloat16* mv        = nullptr;
    const __nv_bfloat16* dynq_w1   = nullptr;
    const __nv_bfloat16* dynq_w3   = nullptr;
    const __nv_bfloat16* dynq_w2   = nullptr;
    const __nv_bfloat16* dyno_w1   = nullptr;
    const __nv_bfloat16* dyno_wq   = nullptr;
    const __nv_bfloat16* dyno_w2   = nullptr;
    const float*         alpha_k   = nullptr;
    const float*         alpha_v   = nullptr;

    bool cross_head = true;
    bool has_dyn    = false;
    int  dyn_rank   = 0;
    int  rope_dim   = 64;
    int  nope_dim   = 192;
};

struct LastKvZoneConfig {
    int  chunk_size           = 2048;
    int  sink_tokens          = 1024;
    int  prev_chunk_mode      = 1;
    bool donor_after_consumer = true;
    int  batch_start_pos      = 0;
    int  own_cap_pages        = 0;
};

struct LastKvCacheView {
    LastKvStorageKind    kind          = LastKvStorageKind::BF16;
    const __nv_bfloat16* bf16_k        = nullptr;
    const __nv_bfloat16* bf16_v        = nullptr;
    const uint32_t*      quant_kv      = nullptr;
    const float*         quant_sc      = nullptr;
    const int32_t*       page_tbl      = nullptr;
    const __half*        tail_k        = nullptr;
    const __half*        tail_v        = nullptr;
    const int32_t*       tail_page_ids = nullptr;
    int                  tail_pages    = 0;
};

struct LastKvScratchView {
    __nv_bfloat16* q_hi0      = nullptr;
    __nv_bfloat16* q_hi1      = nullptr;
    __nv_bfloat16* qn_u       = nullptr;
    float*         qn_flat    = nullptr;
    __nv_bfloat16* out_own    = nullptr;
    __nv_bfloat16* out_h0     = nullptr;
    __nv_bfloat16* out_h1     = nullptr;
    float*         part_own   = nullptr;
    float*         part_h0    = nullptr;
    float*         part_h1    = nullptr;
    float*         part_lse   = nullptr;
    int            max_T      = 0;
    int            dec_T_cap  = 0;
    int            splits_cap = 0;
};

void launch_qwen4_lastkv_q_only_norm_rope(
    const __nv_bfloat16* QG_in,
    __nv_bfloat16*       Q_out,
    const float*         q_gamma,
    const int32_t*       pos_ids,
    int T, int Hq, float rope_theta, float eps,
    cudaStream_t stream = nullptr);

void launch_qwen4_lastkv_consumer_attention(
    const __nv_bfloat16*     Q_raw,
    const LastKvCacheView&   own_kv,
    const LastKvCacheView&   donor_kv,
    const LastKvAdapterDesc& adapter,
    const LastKvZoneConfig&  zone,
    const LastKvScratchView& ws,
    const int32_t*           pos_ids,
    const int32_t*           sparse_blocks,
    int                      B_budget,
    const __nv_bfloat16*     gate,
    int                      gate_row_stride,
    __nv_bfloat16*           Y_out,
    int T, int Hq, int Hkv,
    bool fuse_h64_rot,
    cudaStream_t stream = nullptr);

} // namespace optc::q4_lastkv
