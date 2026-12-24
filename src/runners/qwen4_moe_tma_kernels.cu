// Dedicated sm_120a CUDA TU for Track A Rank 3 (A1 Remainder) Grouped MoE 3D TMA Prefill.
// Isolated from `qwen4_backend.cu` so `extern __shared__ __align__(128)` does not alter
// Qwen4 backend static SMEM / register budgets (zero golden PTXAS delta, fast incremental rebuild!).

#include "moe_nvfp4_tma_prefill.cuh"

#include <cstddef>
#include <type_traits>

namespace optc::kernels {

static_assert(std::is_standard_layout_v<MoeTcTile>, "MoeTcTile must be standard-layout");
static_assert(sizeof(MoeTcTile) == 12 && alignof(MoeTcTile) == 4, "MoeTcTile ABI mismatch");
static_assert(offsetof(MoeTcTile, u) == 0 && offsetof(MoeTcTile, m_start) == 4 && offsetof(MoeTcTile, m_count) == 8,
              "MoeTcTile field offset mismatch");

void qwen4_a1_ensure_moe_tma_ready() {
    int dev = 0;
    if (moe_tma_detail::device_supports_tma_sm120(&dev)) {
        (void)moe_tma_detail::ensure_moe_tma_smem_configured(dev, nullptr);
    }
}

bool qwen4_a1_launch_moe_tma_gu_1t(
    const uint32_t* X_q4_hi, const uint8_t* X_s1_hi,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    uint32_t* M_q4_hi, uint8_t* M_s1_hi,
    int max_tiles, int E, int H, int I,
    cudaStream_t stream, bool swizzle_l2
) {
    return moe_tma_detail::launch_moe_nvfp4_tma_gu_1t(
        X_q4_hi, X_s1_hi, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
        active_exp, tok_offsets, tok_ids, tiles, d_n_tiles,
        M_q4_hi, M_s1_hi, max_tiles, E, H, I, stream, swizzle_l2);
}

bool qwen4_a1_launch_moe_tma_down_1t(
    const uint32_t* M_q4_hi, const uint8_t* M_s1_hi,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    __nv_bfloat16* Y_moe_bf16,
    int max_tiles, int M_total, int E, int H, int I,
    cudaStream_t stream, bool swizzle_l2, bool write_out_slots, int h_beg, int out_stride
) {
    return moe_tma_detail::launch_moe_nvfp4_tma_down_1t(
        M_q4_hi, M_s1_hi, Wd_q4, Wd_s1, Wd_s2,
        active_exp, tok_offsets, tok_ids, tok_weights,
        tiles, d_n_tiles, Y_moe_bf16,
        max_tiles, M_total, E, H, I, stream, swizzle_l2, write_out_slots, h_beg, out_stride);
}

} // namespace optc::kernels
