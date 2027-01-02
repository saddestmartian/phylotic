#pragma once
// Isolated ExLlamaV3 `mcg` (0xCBAC1FED) Dense GEMM & M5 Tiered-MoE Bridge (`src/runners/exl3_mcg_ops.hpp`)
//
// Compiled in its own `-rdc=false` CUDA TU (`src/runners/exl3_mcg_ops.cu`) with
// `#define OPTC_EXL3_CODEBOOK_MCG 1`, guaranteeing ZERO register/compile/ODR impact
// on all 6 existing `mul1` (`0x83DCD12D`) runners!

#include "optc/tiered_moe_cache.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace optc::exl3_mcg {

size_t decode_workspace_bytes(int max_T, int max_K, int max_N, int max_sk = 16) noexcept;
size_t prefill_workspace_bytes(int max_T, int max_K, int max_N_slice = 2048) noexcept;
size_t tiered_moe_workspace_bytes(const optc::tiered_moe::TieredMoeShape& shape, int max_tokens) noexcept;

cudaError_t gemm_bf16(
    const __nv_bfloat16* X,
    const uint16_t*      trellis,
    const half*          suh,
    const half*          svh,
    __nv_bfloat16*       Y,
    int                  T,
    int                  K,
    int                  N,
    int                  bits_x2,
    void*                workspace,
    size_t               workspace_bytes,
    cudaStream_t         stream);

cudaError_t gemm_bf16_to_f32(
    const __nv_bfloat16* X,
    const uint16_t*      trellis,
    const half*          suh,
    const half*          svh,
    float*               Y,
    int                  T,
    int                  K,
    int                  N,
    int                  bits_x2,
    void*                workspace,
    size_t               workspace_bytes,
    cudaStream_t         stream);

// Test helper: decode all `N` 16-bit codebook states using exact GPU `decode_mcg_pair_u32` (for bit-exact unit test).
cudaError_t debug_decode_mcg_states(
    const uint16_t* d_states,
    half*           d_out_f16,
    int             N,
    cudaStream_t    stream);

class TieredExl3McgDispatcher {
public:
    TieredExl3McgDispatcher();
    ~TieredExl3McgDispatcher();

    TieredExl3McgDispatcher(const TieredExl3McgDispatcher&) = delete;
    TieredExl3McgDispatcher& operator=(const TieredExl3McgDispatcher&) = delete;

    void init(
        const optc::tiered_moe::TieredMoeShape& shape,
        const optc::tiered_moe::ExpertSlotLayout& layout,
        int max_tokens,
        int cold_scratch_slots);

    void release() noexcept;

    void run_layer(
        int layer,
        int T,
        const __nv_bfloat16* d_X,
        const int32_t*       d_top_idx,
        const int32_t*       h_top_idx_opt,
        __nv_bfloat16*       d_Y_slots,
        optc::tiered_moe::Tier0VramExpertPool&  pool,
        optc::tiered_moe::Tier1HostExpertStore& tier1,
        optc::tiered_moe::Tier2NvmeExpertStore* tier2_opt,
        cudaStream_t         st_compute,
        bool                 allow_zipf_swaps = true,
        optc::tiered_moe::TieredMoeStepStats* out_stats = nullptr);

    uint64_t bounce_copies() const noexcept;
    uint64_t mapped_poll_hits() const noexcept;
    uint64_t mapped_poll_fallbacks() const noexcept;
    uint64_t deferred_unpins() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace optc::exl3_mcg
