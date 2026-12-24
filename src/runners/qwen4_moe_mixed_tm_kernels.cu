// Isolated sm_120a CUDA TU for Track A Rank 8 (`A2`): Mixed-TM (`BM=32 / BM=64 / BM=128`) 1-Term NVFP4 MoE Prefill.
// Zero includes of `moe_nvfp4_tc_prefill.cuh` -> 0 LNK2005, 0 golden PTXAS register delta on `qwen4_backend.cu`!

#include "moe_nvfp4_mixed_tm_prefill.cuh"

#include <cstddef>
#include <type_traits>

namespace optc::kernels {

static_assert(std::is_standard_layout_v<MoeTcTile>, "MoeTcTile must be standard-layout");
static_assert(sizeof(MoeTcTile) == 12 && alignof(MoeTcTile) == 4, "MoeTcTile ABI mismatch");
static_assert(offsetof(MoeTcTile, u) == 0 && offsetof(MoeTcTile, m_start) == 4 && offsetof(MoeTcTile, m_count) == 8,
              "MoeTcTile field offset mismatch");

void qwen4_a2_build_moe_mixed_tiles(
    const int32_t* d_U_active, const int32_t* tok_offsets,
    MoeTcTile* tiles_128, MoeTcTile* tiles_64, MoeTcTile* tiles_32,
    int32_t* d_n_tiles_128, int32_t* d_n_tiles_64, int32_t* d_n_tiles_32,
    int U_static, cudaStream_t stream
) {
    moe_mixed_a2::launch_build_mixed_tiles(
        d_U_active, tok_offsets, tiles_128, tiles_64, tiles_32,
        d_n_tiles_128, d_n_tiles_64, d_n_tiles_32, U_static, stream);
}

void qwen4_a2_launch_moe_gu_mixed_tail(
    const uint32_t* X_q4_hi, const uint8_t* X_s1_hi,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const MoeTcTile* tiles_64, const int32_t* d_n_tiles_64,
    const MoeTcTile* tiles_32, const int32_t* d_n_tiles_32,
    uint32_t* M_q4_hi, uint8_t* M_s1_hi,
    int U_grid, int H, int I, cudaStream_t stream, bool swizzle_l2
) {
    moe_mixed_a2::launch_gu_mixed_tail(
        X_q4_hi, X_s1_hi, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
        active_exp, tok_offsets, tok_ids,
        tiles_64, d_n_tiles_64, tiles_32, d_n_tiles_32,
        M_q4_hi, M_s1_hi, U_grid, H, I, stream, swizzle_l2);
}

void qwen4_a2_launch_moe_down_mixed_tail(
    const uint32_t* M_q4_hi, const uint8_t* M_s1_hi,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    const MoeTcTile* tiles_64, const int32_t* d_n_tiles_64,
    const MoeTcTile* tiles_32, const int32_t* d_n_tiles_32,
    __nv_bfloat16* Y_moe_bf16,
    int U_grid, int H, int I, cudaStream_t stream,
    bool swizzle_l2, bool write_out_slots, int h_beg, int out_stride
) {
    moe_mixed_a2::launch_down_mixed_tail(
        M_q4_hi, M_s1_hi, Wd_q4, Wd_s1, Wd_s2,
        active_exp, tok_offsets, tok_ids, tok_weights,
        tiles_64, d_n_tiles_64, tiles_32, d_n_tiles_32,
        Y_moe_bf16, U_grid, H, I, stream,
        swizzle_l2, write_out_slots, h_beg, out_stride);
}

void qwen4_a2_launch_moe_uniform_bm_1t(
    const uint32_t* X_q4_hi, const uint8_t* X_s1_hi,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* d_U_active, const int32_t* active_exp,
    const int32_t* tok_offsets, const int32_t* tok_ids, const float* tok_weights,
    MoeTcTile* tiles, int32_t* d_n_tiles,
    uint32_t* M_q4_hi, uint8_t* M_s1_hi,
    __nv_bfloat16* Y_moe_bf16,
    int M_total, int U_grid, int H, int I, int bm,
    cudaStream_t stream, bool swizzle_l2, bool write_out_slots,
    bool do_gu_only, int h_beg, int out_stride
) {
    const int max_tiles = U_grid + (M_total + bm - 1) / bm;
    if (do_gu_only) {
        moe_mixed_a2::launch_build_uniform_tiles(d_U_active, tok_offsets, tiles, d_n_tiles, U_grid, bm, stream);
        moe_mixed_a2::launch_gu_uniform(
            X_q4_hi, X_s1_hi, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
            active_exp, tok_offsets, tok_ids, tiles, d_n_tiles, M_q4_hi, M_s1_hi,
            max_tiles, H, I, bm, stream, swizzle_l2);
        return;
    }
    moe_mixed_a2::launch_down_uniform(
        M_q4_hi, M_s1_hi, Wd_q4, Wd_s1, Wd_s2,
        active_exp, tok_offsets, tok_ids, tok_weights,
        tiles, d_n_tiles, Y_moe_bf16, max_tiles, H, I, bm, stream,
        swizzle_l2, write_out_slots, h_beg, out_stride);
}

} // namespace optc::kernels
