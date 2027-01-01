// NemoChonk-Nano-95B-A7B EXL3 GEMM + DFlash-2 Drafter + NVFP4 Dense Kernel TU (`sm_120a`, `-rdc=false`)
// Disjoint from `nemochonk_ops_kernels.cu` — includes ONLY `nemochonk_launchers.hpp` +
// `exl3_mul1_gemm.cuh` + `dflash2_drafter.cuh` + `nvfp4_dense_gemm.cuh` (ZERO `nemochonk_ops.cuh`).

#if defined(_MSC_VER) && !defined(CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#endif

#include "nemochonk_launchers.hpp"

#include "dflash2_drafter.cuh"
#include "exl3_mul1_gemm.cuh"
#include "mxfp4_ue8m0_ops.cuh"
#include "nemochonk_rank1_f16.cuh"
#include "nvfp4_dense_gemm.cuh"

#include <atomic>
#include <cstdlib>
#include <cstddef>
#include <cstring>

namespace optc::nemo_launch {

// ============================================================================
// Compile-time ABI verification against kernels/*.cuh definitions
// ============================================================================
static_assert(kDFlash2MaxBlockSize == kernels::kDFlash2MaxBlockSize, "kDFlash2MaxBlockSize mismatch");
static_assert(kDFlash2MaxLayers    == kernels::kDFlash2MaxLayers,    "kDFlash2MaxLayers mismatch");
static_assert(kDFlash2MaxTopK32    == kernels::kDFlash2MaxTopK32,    "kDFlash2MaxTopK32 mismatch");
static_assert(kDFlash2TopKBlocks   == kernels::kDFlash2TopKBlocks,   "kDFlash2TopKBlocks mismatch");

static_assert(static_cast<int>(Exl3Epilogue::NONE)          == static_cast<int>(kernels::exl3::Exl3Epilogue::NONE));
static_assert(static_cast<int>(Exl3Epilogue::CLAMPED_RELU2) == static_cast<int>(kernels::exl3::Exl3Epilogue::CLAMPED_RELU2));
static_assert(static_cast<int>(PrefillMode::AUTO)           == static_cast<int>(kernels::exl3::PrefillMode::AUTO));
static_assert(static_cast<int>(PrefillMode::INT8_TC)        == static_cast<int>(kernels::exl3::PrefillMode::INT8_TC));
static_assert(static_cast<int>(PrefillMode::FP16_TC)        == static_cast<int>(kernels::exl3::PrefillMode::FP16_TC));

static_assert(sizeof(Exl3ExpertWeights) == sizeof(kernels::exl3::Exl3ExpertWeights), "Exl3ExpertWeights size mismatch");
static_assert(alignof(Exl3ExpertWeights) == alignof(kernels::exl3::Exl3ExpertWeights), "Exl3ExpertWeights align mismatch");
static_assert(sizeof(Exl3MoeCsrDesc) == sizeof(kernels::exl3::Exl3MoeCsrDesc), "Exl3MoeCsrDesc size mismatch");
static_assert(alignof(Exl3MoeCsrDesc) == alignof(kernels::exl3::Exl3MoeCsrDesc), "Exl3MoeCsrDesc align mismatch");
static_assert(sizeof(Exl3BatchedProjItemHalf) == sizeof(kernels::exl3::Exl3BatchedProjItem<__half>), "Exl3BatchedProjItem size mismatch");
static_assert(alignof(Exl3BatchedProjItemHalf) == alignof(kernels::exl3::Exl3BatchedProjItem<__half>), "Exl3BatchedProjItem align mismatch");

static_assert(sizeof(DFlash2TreePlanDevice) == sizeof(kernels::DFlash2TreePlanDevice), "DFlash2TreePlanDevice size mismatch");
static_assert(alignof(DFlash2TreePlanDevice) == alignof(kernels::DFlash2TreePlanDevice), "DFlash2TreePlanDevice align mismatch");
static_assert(offsetof(DFlash2TreePlanDevice, size)          == offsetof(kernels::DFlash2TreePlanDevice, size));
static_assert(offsetof(DFlash2TreePlanDevice, num_forks)     == offsetof(kernels::DFlash2TreePlanDevice, num_forks));
static_assert(offsetof(DFlash2TreePlanDevice, token_ids)     == offsetof(kernels::DFlash2TreePlanDevice, token_ids));
static_assert(offsetof(DFlash2TreePlanDevice, parent_idx)    == offsetof(kernels::DFlash2TreePlanDevice, parent_idx));
static_assert(offsetof(DFlash2TreePlanDevice, depth)         == offsetof(kernels::DFlash2TreePlanDevice, depth));
static_assert(offsetof(DFlash2TreePlanDevice, abs_pos)       == offsetof(kernels::DFlash2TreePlanDevice, abs_pos));
static_assert(offsetof(DFlash2TreePlanDevice, kv_slot)       == offsetof(kernels::DFlash2TreePlanDevice, kv_slot));
static_assert(offsetof(DFlash2TreePlanDevice, ancestor_mask) == offsetof(kernels::DFlash2TreePlanDevice, ancestor_mask));
static_assert(offsetof(DFlash2TreePlanDevice, conv_tap)      == offsetof(kernels::DFlash2TreePlanDevice, conv_tap));
static_assert(offsetof(DFlash2TreePlanDevice, child_offsets) == offsetof(kernels::DFlash2TreePlanDevice, child_offsets));
static_assert(offsetof(DFlash2TreePlanDevice, children)      == offsetof(kernels::DFlash2TreePlanDevice, children));
static_assert(offsetof(DFlash2TreePlanDevice, dfs_order)     == offsetof(kernels::DFlash2TreePlanDevice, dfs_order));
static_assert(offsetof(DFlash2TreePlanDevice, dfs_load_slot) == offsetof(kernels::DFlash2TreePlanDevice, dfs_load_slot));
static_assert(offsetof(DFlash2TreePlanDevice, dfs_save_slot) == offsetof(kernels::DFlash2TreePlanDevice, dfs_save_slot));

static_assert(sizeof(DFlash2Nvfp4KvSliceBatchDesc) == sizeof(kernels::DFlash2Nvfp4KvSliceBatchDesc), "DFlash2Nvfp4KvSliceBatchDesc size mismatch");
static_assert(alignof(DFlash2Nvfp4KvSliceBatchDesc) == alignof(kernels::DFlash2Nvfp4KvSliceBatchDesc), "DFlash2Nvfp4KvSliceBatchDesc align mismatch");
static_assert(sizeof(DFlash2CtxKvRingBatchDesc) == sizeof(kernels::DFlash2CtxKvRingBatchDesc), "DFlash2CtxKvRingBatchDesc size mismatch");
static_assert(alignof(DFlash2CtxKvRingBatchDesc) == alignof(kernels::DFlash2CtxKvRingBatchDesc), "DFlash2CtxKvRingBatchDesc align mismatch");
static_assert(sizeof(DFlash2IngestTreeDesc) == sizeof(kernels::DFlash2IngestTreeDesc), "DFlash2IngestTreeDesc size mismatch");
static_assert(alignof(DFlash2IngestTreeDesc) == alignof(kernels::DFlash2IngestTreeDesc), "DFlash2IngestTreeDesc align mismatch");

namespace {

inline kernels::exl3::Exl3Epilogue to_exl3_epilogue(Exl3Epilogue e) noexcept {
    return static_cast<kernels::exl3::Exl3Epilogue>(static_cast<int>(e));
}

inline kernels::exl3::PrefillMode to_exl3_prefill_mode(PrefillMode m) noexcept {
    return static_cast<kernels::exl3::PrefillMode>(static_cast<int>(m));
}

inline kernels::exl3::Exl3ExpertWeights to_exl3_expert_weights(const Exl3ExpertWeights& w) noexcept {
    kernels::exl3::Exl3ExpertWeights out{};
    out.trellis_base              = w.trellis_base;
    out.trellis_expert_stride_u16 = w.trellis_expert_stride_u16;
    out.suh_base                  = w.suh_base;
    out.svh_base                  = w.svh_base;
    out.trellis_ptrs              = w.trellis_ptrs;
    out.suh_ptrs                  = w.suh_ptrs;
    out.svh_ptrs                  = w.svh_ptrs;
    return out;
}

inline kernels::exl3::Exl3MoeCsrDesc to_exl3_moe_csr(const Exl3MoeCsrDesc& c) noexcept {
    kernels::exl3::Exl3MoeCsrDesc out{};
    out.d_u_active  = c.d_u_active;
    out.active_exp  = c.active_exp;
    out.tok_offsets = c.tok_offsets;
    out.tok_ids     = c.tok_ids;
    out.out_row_ids = c.out_row_ids;
    out.max_active  = c.max_active;
    return out;
}

inline kernels::DFlash2Nvfp4KvSliceBatchDesc to_dflash2_kv_slice_desc(
    const DFlash2Nvfp4KvSliceBatchDesc& d
) noexcept {
    kernels::DFlash2Nvfp4KvSliceBatchDesc out{};
    std::memcpy(&out, &d, sizeof(out));
    return out;
}

inline kernels::DFlash2CtxKvRingBatchDesc to_dflash2_ctx_kv_ring_desc(
    const DFlash2CtxKvRingBatchDesc& d
) noexcept {
    kernels::DFlash2CtxKvRingBatchDesc out{};
    std::memcpy(&out, &d, sizeof(out));
    return out;
}

inline kernels::DFlash2IngestTreeDesc to_dflash2_ingest_tree_desc(
    const DFlash2IngestTreeDesc& d
) noexcept {
    kernels::DFlash2IngestTreeDesc out{};
    std::memcpy(&out, &d, sizeof(out));
    return out;
}

} // namespace

// ============================================================================
// Wave N7-1: Fused Block-128 INT8 MoE W1 -> W2 Prefill Kernels (sm_120a, <=42 KB SMEM, 0B spills)
// ============================================================================
// Eliminates 167.8 MiB FP16 d_moe_w1_out_ HBM round-trip, 18.3M/chunk global atomicMaxes,
// 364/chunk quant_tile_win launches, and 13-window 384-CTA wave-quantization tail stalls!
// Per-128-chunk INT8 has 32x finer quantization granularity than per-4096-row INT8 (cos >= 0.99998).
template <int BITS_X2, int BM>
static __global__ __launch_bounds__(256, 2)
void nemo_n7_moe_w1_blk128_i8_kernel(
    const int8_t*                        __restrict__ X_q,        // [max_slots, K]
    const float*                         __restrict__ row_scales, // [max_slots]
    kernels::exl3::Exl3ExpertWeights                  w1_weights,
    kernels::exl3::Exl3MoeCsrDesc                     csr,
    const int32_t*                       __restrict__ d_total_tiles,
    const kernels::exl3::detail::MoeTileWork* __restrict__ work,
    int8_t*                              __restrict__ Y_q_blk,    // [max_slots, N]
    float*                               __restrict__ Y_sc_blk,   // [max_slots, N/128]
    const int                            K,
    const int                            N,
    const kernels::exl3::Exl3Epilogue    epilogue,
    const float                          epilogue_param,
    const float                          inv_epilogue_param,
    const kernels::exl3::detail::Exl3PostHadDesc post_had,
    const bool                           l2_evict_first = false
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    static_assert(BITS_X2 <= 10, "W1 blk128 i8 requires bits_x2 <= 10");
    static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");

    constexpr int BN        = 128;
    constexpr int BK        = 64;
    constexpr int STAGES_A  = (BM == 64) ? 3 : 2;
    constexpr int WM        = BM / 2;
    constexpr int WN        = 32;
    constexpr int MT        = WM / 16; // 2 (BM=64) or 4 (BM=128)
    constexpr int NT        = 4;
    constexpr int EP_STRIDE = 132;
    constexpr int kTileU16  = 8 * BITS_X2;
    constexpr int kTileU32  = 4 * BITS_X2;
    constexpr int kWarpU4   = 4 * BITS_X2;

    pdl_wait();

    const int t_idx = static_cast<int>(blockIdx.y);
    if (t_idx >= d_total_tiles[0]) {
        pdl_trigger();
        return;
    }
    const MoeTileWork tw = work[t_idx];
    const int nb    = static_cast<int>(blockIdx.x);
    const int u     = tw.u;
    const int m_off = tw.m_off;

    const int p_start = csr.tok_offsets[0];
    const int off0    = csr.tok_offsets[u];
    const int off1    = csr.tok_offsets[u + 1];
    const int m_u     = off1 - off0;
    if (m_off >= m_u) {
        pdl_trigger();
        return;
    }

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp >> 2; // 0..1
    const int wn     = warp & 3;  // 0..3
    const int k_sl   = warp & 3;
    const int n_half = warp >> 2;

    const int e        = csr.active_exp[u];
    const int n_tiles  = N >> 4;
    const int k_slices = K >> 4;
    const int KT       = K / BK;
    const size_t default_stride_u16 = static_cast<size_t>(k_slices) * n_tiles * kTileU16;
    const uint16_t* const trellis_e = get_expert_trellis(w1_weights, e, default_stride_u16);

    union alignas(64) ShMem {
        struct {
            int8_t A[STAGES_A][BM * BK];  // 12,288 B (BM=64) or 16,384 B (BM=128)
            int8_t B[2][BN * BK];         // 16,384 B
            uint4  packed[2][8][kWarpU4]; // 4,096..10,240 B (total <= 42 KB <= 48 KB!)
        } k;
        int32_t ep[32][EP_STRIDE];        // 16,896 B
    };
    __shared__ ShMem sh;

    const uint32_t sA_base = smem_u32(sh.k.A[0]);
    const uint32_t sB_base = smem_u32(sh.k.B[0]);

    const int lrow    = lane & 15;
    const int lchunk  = lane >> 4;
    const int sw_lrow = (lrow >> 1) & 3;
    const uint32_t sA_rd0 = sA_base + static_cast<uint32_t>((wm * WM + lrow) * BK + (lchunk ^ sw_lrow) * 16);
    const uint32_t sB_rd0 = sB_base + static_cast<uint32_t>((wn * WN + lrow) * BK + (lchunk ^ sw_lrow) * 16);

    const DqLaneMeta<BITS_X2> dq_meta(lane);
    const int slice_stride_u4 = n_tiles * BITS_X2;
    const uint4* const g_trellis_base = reinterpret_cast<const uint4*>(
        trellis_e + (static_cast<size_t>(k_sl) * n_tiles + nb * 8 + n_half * 4) * kTileU16
    );

    const int a_row0 = tid >> 2;
    const int a_grp  = tid & 3;
    const int a_sw0  = a_grp ^ ((a_row0 >> 1) & 3);
    const uint32_t sA_wr0 = sA_base + static_cast<uint32_t>(a_row0 * BK + a_sw0 * 16);

    const int a_row1 = a_row0 + 64;
    const int a_sw1  = a_grp ^ ((a_row1 >> 1) & 3);
    const uint32_t sA_wr1 = sA_base + static_cast<uint32_t>(a_row1 * BK + a_sw1 * 16);

    const int col0  = lane >> 2;
    const int u16_0 = lane & 3;
    const int u16_1 = u16_0 + 4;
    const int b_sw  = k_sl ^ ((col0 >> 1) & 3);

    const int cur_m        = min(BM, m_u - m_off);
    const int p_base       = off0 + m_off;
    const int local_p_base = p_base - p_start;
    const bool valid_a0    = (a_row0 < cur_m);
    const bool valid_a1    = (BM == 128) && (a_row1 < cur_m);

    const int8_t* const gAq0 = valid_a0
        ? (X_q + static_cast<size_t>(local_p_base + a_row0) * K + a_grp * 16)
        : nullptr;
    const int8_t* const gAq1 = valid_a1
        ? (X_q + static_cast<size_t>(local_p_base + a_row1) * K + a_grp * 16)
        : nullptr;

    const uint64_t trellis_l2_pol = l2_evict_first ? optc::kernels::optc_l2_evict_first_policy() : 0ULL;

    auto issue_stage = [&](int st_a, int st_b, int kt_idx) {
        if (kt_idx < KT) {
            cp_async_cg_16_u32(sA_wr0 + static_cast<uint32_t>(st_a * (BM * BK)), gAq0 + kt_idx * BK, valid_a0);
            if constexpr (BM == 128) {
                cp_async_cg_16_u32(sA_wr1 + static_cast<uint32_t>(st_a * (BM * BK)), gAq1 + kt_idx * BK, valid_a1);
            }
            const uint4* src = g_trellis_base + static_cast<size_t>(kt_idx * 4) * slice_stride_u4;
            uint4* dst = sh.k.packed[st_b][warp];
            #pragma unroll
            for (int idx = lane; idx < kWarpU4; idx += 32) {
                cp_async_cg_16_trellis_moe(dst + idx, src + idx, l2_evict_first, trellis_l2_pol);
            }
        }
        cp_async_commit();
    };

    auto dequant_b_range = [&](int sb_idx, int ni_beg, int ni_end) {
        const uint32_t* pk = reinterpret_cast<const uint32_t*>(sh.k.packed[sb_idx][warp]);
        int8_t* sB_st = sh.k.B[sb_idx];
        #pragma unroll 1
        for (int ni = ni_beg; ni < ni_end; ++ni) {
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            dq_extract_w8<BITS_X2>(pk + ni * kTileU32, dq_meta, w0, w1, w2, w3, w4, w5, w6, w7);
            const uint32_t p01 = decode_mul1_i8_pair_u16(w0, w1);
            const uint32_t p23 = decode_mul1_i8_pair_u16(w2, w3);
            const uint32_t p45 = decode_mul1_i8_pair_u16(w4, w5);
            const uint32_t p67 = decode_mul1_i8_pair_u16(w6, w7);
            const int rn0 = (n_half * 4 + ni) * 16 + col0;
            const int rn1 = rn0 + 8;
            uint16_t* d0 = reinterpret_cast<uint16_t*>(sB_st + rn0 * BK + b_sw * 16);
            uint16_t* d1 = reinterpret_cast<uint16_t*>(sB_st + rn1 * BK + b_sw * 16);
            d0[u16_0] = static_cast<uint16_t>(p01);
            d0[u16_1] = static_cast<uint16_t>(p23);
            d1[u16_0] = static_cast<uint16_t>(p45);
            d1[u16_1] = static_cast<uint16_t>(p67);
        }
    };

    int32_t acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    issue_stage(0, 0, 0);
    issue_stage(1, 1, 1);
    cp_async_wait<1>();
    __syncwarp();
    dequant_b_range(0, 0, 4);
    __syncthreads();

    const bool warp_has_m0 = (wm * WM < cur_m);

    if constexpr (BM == 64) {
        const bool warp_has_m1 = (wm * WM + 16 < cur_m);
        int st3_cur = 0, st3_nxt = 1, st3_wr = 2;
        for (int kt = 0; kt < KT; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            const uint32_t st_a_off = static_cast<uint32_t>(st3_cur * (BM * BK));
            const uint32_t st_b_off = static_cast<uint32_t>(cur * (BN * BK));

            if (kt + 1 < KT) {
                issue_stage(st3_wr, cur, kt + 2);
                cp_async_wait<1>();
                __syncwarp();
            }

            if (warp_has_m0) {
                uint32_t af[4];
                uint32_t bf[NT][2];
                auto load_b = [&](uint32_t b_base) {
                    uint32_t ra[4], rb[4];
                    ldmatrix_x4_u32(ra, b_base + st_b_off);
                    ldmatrix_x4_u32(rb, b_base + 16u * BK + st_b_off);
                    bf[0][0] = ra[0]; bf[0][1] = ra[2];
                    bf[1][0] = ra[1]; bf[1][1] = ra[3];
                    bf[2][0] = rb[0]; bf[2][1] = rb[2];
                    bf[3][0] = rb[1]; bf[3][1] = rb[3];
                };

                load_b(sB_rd0);
                ldmatrix_x4_u32(af, sA_rd0 + st_a_off);
                #pragma unroll
                for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[0][j], af, bf[j]);
                if (warp_has_m1) {
                    ldmatrix_x4_u32(af, sA_rd0 + 16u * BK + st_a_off);
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[1][j], af, bf[j]);
                }

                if (kt + 1 < KT) dequant_b_range(nxt, 0, 2);

                load_b(sB_rd0 ^ 32u);
                ldmatrix_x4_u32(af, (sA_rd0 ^ 32u) + st_a_off);
                #pragma unroll
                for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[0][j], af, bf[j]);
                if (warp_has_m1) {
                    ldmatrix_x4_u32(af, (sA_rd0 ^ 32u) + 16u * BK + st_a_off);
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[1][j], af, bf[j]);
                }

                if (kt + 1 < KT) dequant_b_range(nxt, 2, 4);
            } else if (kt + 1 < KT) {
                dequant_b_range(nxt, 0, 4);
            }

            if (kt + 1 < KT) {
                __syncthreads();
                const int old_cur = st3_cur;
                st3_cur = st3_nxt;
                st3_nxt = st3_wr;
                st3_wr  = old_cur;
            }
        }
    } else {
        // BM == 128: 2-stage A + 2-stage B/packed (cuts hot-expert weight reads & dequants in HALF!)
        for (int kt = 0; kt < KT; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            const uint32_t st_a_off = static_cast<uint32_t>(cur * (BM * BK));
            const uint32_t st_b_off = static_cast<uint32_t>(cur * (BN * BK));

            if (warp_has_m0) {
                uint32_t af[4];
                uint32_t bf[NT][2];
                auto load_b = [&](uint32_t b_base) {
                    uint32_t ra[4], rb[4];
                    ldmatrix_x4_u32(ra, b_base + st_b_off);
                    ldmatrix_x4_u32(rb, b_base + 16u * BK + st_b_off);
                    bf[0][0] = ra[0]; bf[0][1] = ra[2];
                    bf[1][0] = ra[1]; bf[1][1] = ra[3];
                    bf[2][0] = rb[0]; bf[2][1] = rb[2];
                    bf[3][0] = rb[1]; bf[3][1] = rb[3];
                };

                load_b(sB_rd0);
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if (wm * WM + i * 16 < cur_m) {
                        ldmatrix_x4_u32(af, sA_rd0 + static_cast<uint32_t>(i * 16 * BK) + st_a_off);
                        #pragma unroll
                        for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[i][j], af, bf[j]);
                    }
                }

                load_b(sB_rd0 ^ 32u);
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if (wm * WM + i * 16 < cur_m) {
                        ldmatrix_x4_u32(af, (sA_rd0 ^ 32u) + static_cast<uint32_t>(i * 16 * BK) + st_a_off);
                        #pragma unroll
                        for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[i][j], af, bf[j]);
                    }
                }
            }

            if (kt + 1 < KT) {
                __syncthreads();
                issue_stage(cur, cur, kt + 2);
                cp_async_wait<1>();
                __syncwarp();
                dequant_b_range(nxt, 0, 4);
                __syncthreads();
            }
        }
    }

    cp_async_wait<0>();
    pdl_trigger();
    __syncthreads();

    const half* const svh_e = get_expert_svh(w1_weights, e, N);
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh_e != nullptr) load4_f32(svh_e + nb * 128, lane, sv0, sv1, sv2, sv3);
    const half* next_suh_e = nullptr;
    float ns0 = 1.0f, ns1 = 1.0f, ns2 = 1.0f, ns3 = 1.0f;
    if (post_had.enabled) {
        if (post_had.suh_ptrs != nullptr)      next_suh_e = post_had.suh_ptrs[e];
        else if (post_had.suh_base != nullptr) next_suh_e = post_had.suh_base + static_cast<size_t>(e) * N;
        if (next_suh_e != nullptr) load4_f32(next_suh_e + nb * 128, lane, ns0, ns1, ns2, ns3);
    }

    constexpr float kI8HadScale = kMul1Int8Scale * kHad128Scale;
    const int n_kch = N >> 7;
    const int g = lane >> 2;
    const int t = lane & 3;

    // 32-row epilogue passes (MT=2 for BM=64, MT=4 for BM=128) -> emits Block-128 INT8 + FP32 chunk scale!
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        if (i > 0) {
            if (cur_m <= i * 16) break;
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int col = wn * WN + j * 8 + t * 2;
            const int r0  = wm * 16 + g;
            const int r1  = r0 + 8;
            *reinterpret_cast<int2*>(&sh.ep[r0][col]) = make_int2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<int2*>(&sh.ep[r1][col]) = make_int2(acc[i][j][2], acc[i][j][3]);
        }
        __syncthreads();

        #pragma unroll 1
        for (int rr = 0; rr < 4; ++rr) {
            const int r_ep = warp + rr * 8;
            const int r = (r_ep < 16) ? (i * 16 + r_ep) : (WM + i * 16 + (r_ep - 16));
            if (r >= cur_m) continue;
            const int4 vi = reinterpret_cast<const int4*>(sh.ep[r_ep])[lane];
            float4 vf = make_float4(
                static_cast<float>(vi.x), static_cast<float>(vi.y),
                static_cast<float>(vi.z), static_cast<float>(vi.w));
            const float sc = row_scales[local_p_base + r] * kI8HadScale;
            had_128_warp_f32(vf.x, vf.y, vf.z, vf.w, lane, sc);
            if (svh_e != nullptr) {
                vf.x *= sv0; vf.y *= sv1; vf.z *= sv2; vf.w *= sv3;
            }
            apply_epilogue4_f32(vf.x, vf.y, vf.z, vf.w, epilogue, epilogue_param, inv_epilogue_param);
            if (post_had.enabled) {
                vf.x = __half2float(__float2half_rn(vf.x));
                vf.y = __half2float(__float2half_rn(vf.y));
                vf.z = __half2float(__float2half_rn(vf.z));
                vf.w = __half2float(__float2half_rn(vf.w));
                if (next_suh_e != nullptr) {
                    vf.x *= ns0; vf.y *= ns1; vf.z *= ns2; vf.w *= ns3;
                }
                had_128_warp_f32(vf.x, vf.y, vf.z, vf.w, lane, kHad128Scale);
            }
            const half2 h01 = __floats2half2_rn(vf.x, vf.y);
            const half2 h23 = __floats2half2_rn(vf.z, vf.w);
            const half2 hm  = __hmax2(__habs2(h01), __habs2(h23));
            float am = fmaxf(__low2float(hm), __high2float(hm));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const float inv_sc = (am > 0.0f) ? (127.0f / am) : 0.0f;
            const uint32_t q4 = quant4_h2_to_i8_u32(
                *reinterpret_cast<const uint32_t*>(&h01),
                *reinterpret_cast<const uint32_t*>(&h23),
                inv_sc, true);
            const int out_row = local_p_base + r;
            reinterpret_cast<uint32_t*>(Y_q_blk + static_cast<size_t>(out_row) * N + nb * 128)[lane] = q4;
            if (lane == 0) {
                Y_sc_blk[static_cast<size_t>(out_row) * n_kch + nb] = am * (1.0f / 127.0f);
            }
        }
    }
}

template <int BITS_X2>
static __global__ __launch_bounds__(256, 2)
void nemo_n7_moe_w2_blk128_i8_kernel(
    const int8_t*                             __restrict__ X_q_blk,  // [max_slots, K]
    const float*                              __restrict__ X_sc_blk, // [max_slots, K/128]
    kernels::exl3::Exl3ExpertWeights                       w2_weights,
    kernels::exl3::Exl3MoeCsrDesc                          csr,
    const int32_t*                            __restrict__ d_total_tiles,
    const kernels::exl3::detail::MoeTileWork* __restrict__ work,
    __half*                                   __restrict__ Y,        // [max_slots, N]
    const int                                 K,
    const int                                 N,
    const bool                                l2_evict_first = false
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    static_assert(BITS_X2 <= 10, "W2 blk128 i8 requires bits_x2 <= 10");

    constexpr int BM        = 64;
    constexpr int BN        = 128;
    constexpr int BK        = 64;
    constexpr int WM        = 32;
    constexpr int WN        = 32;
    constexpr int MT        = 2;
    constexpr int NT        = 4;
    constexpr int EP_STRIDE = 132;
    constexpr int kTileU16  = 8 * BITS_X2;
    constexpr int kTileU32  = 4 * BITS_X2;
    constexpr int kWarpU4   = 4 * BITS_X2;

    pdl_wait();

    const int t_idx = static_cast<int>(blockIdx.y);
    if (t_idx >= d_total_tiles[0]) {
        pdl_trigger();
        return;
    }
    const MoeTileWork tw = work[t_idx];
    const int nb    = static_cast<int>(blockIdx.x);
    const int u     = tw.u;
    const int m_off = tw.m_off;

    const int p_start = csr.tok_offsets[0];
    const int off0    = csr.tok_offsets[u];
    const int off1    = csr.tok_offsets[u + 1];
    const int m_u     = off1 - off0;
    if (m_off >= m_u) {
        pdl_trigger();
        return;
    }

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp >> 2; // 0..1
    const int wn     = warp & 3;  // 0..3
    const int k_sl   = warp & 3;
    const int n_half = warp >> 2;
    const int g      = lane >> 2;
    const int t      = lane & 3;

    const int e        = csr.active_exp[u];
    const int n_tiles  = N >> 4;
    const int k_slices = K >> 4;
    const int n_kch    = K >> 7;
    const int KT       = K / BK;
    const size_t default_stride_u16 = static_cast<size_t>(k_slices) * n_tiles * kTileU16;
    const uint16_t* const trellis_e = get_expert_trellis(w2_weights, e, default_stride_u16);

    union alignas(64) ShMem {
        struct {
            int8_t A[3][BM * BK];         // 12,288 B
            int8_t B[2][BN * BK];         // 16,384 B
            uint4  packed[2][8][kWarpU4]; // 4,096..10,240 B
            float  sc[BM];                //    256 B (current 128-chunk per-row scale)
        } k;
        float ep[32][EP_STRIDE];          // 16,896 B (2 passes of 32 rows)
    };
    __shared__ ShMem sh;

    const uint32_t sA_base = smem_u32(sh.k.A[0]);
    const uint32_t sB_base = smem_u32(sh.k.B[0]);

    const int lrow    = lane & 15;
    const int lchunk  = lane >> 4;
    const int sw_lrow = (lrow >> 1) & 3;
    const uint32_t sA_rd0 = sA_base + static_cast<uint32_t>((wm * WM + lrow) * BK + (lchunk ^ sw_lrow) * 16);
    const uint32_t sB_rd0 = sB_base + static_cast<uint32_t>((wn * WN + lrow) * BK + (lchunk ^ sw_lrow) * 16);

    const DqLaneMeta<BITS_X2> dq_meta(lane);
    const int slice_stride_u4 = n_tiles * BITS_X2;
    const uint4* const g_trellis_base = reinterpret_cast<const uint4*>(
        trellis_e + (static_cast<size_t>(k_sl) * n_tiles + nb * 8 + n_half * 4) * kTileU16
    );

    const int a_row  = tid >> 2;
    const int a_grp  = tid & 3;
    const int a_sw   = a_grp ^ ((a_row >> 1) & 3);
    const uint32_t sA_wr0 = sA_base + static_cast<uint32_t>(a_row * BK + a_sw * 16);

    const int col0  = lane >> 2;
    const int u16_0 = lane & 3;
    const int u16_1 = u16_0 + 4;
    const int b_sw  = k_sl ^ ((col0 >> 1) & 3);

    const int cur_m        = min(BM, m_u - m_off);
    const int p_base       = off0 + m_off;
    const int local_p_base = p_base - p_start;
    const bool valid_a     = (a_row < cur_m);

    const int8_t* const gAq_row = valid_a
        ? (X_q_blk + static_cast<size_t>(local_p_base + a_row) * K + a_grp * 16)
        : nullptr;

    const uint64_t trellis_l2_pol = l2_evict_first ? optc::kernels::optc_l2_evict_first_policy() : 0ULL;

    auto issue_stage = [&](int st_a, int st_b, int kt_idx) {
        if (kt_idx < KT) {
            cp_async_cg_16_u32(sA_wr0 + static_cast<uint32_t>(st_a * (BM * BK)), gAq_row + kt_idx * BK, valid_a);
            const uint4* src = g_trellis_base + static_cast<size_t>(kt_idx * 4) * slice_stride_u4;
            uint4* dst = sh.k.packed[st_b][warp];
            #pragma unroll
            for (int idx = lane; idx < kWarpU4; idx += 32) {
                cp_async_cg_16_trellis_moe(dst + idx, src + idx, l2_evict_first, trellis_l2_pol);
            }
        }
        cp_async_commit();
    };

    auto dequant_b_range = [&](int sb_idx, int ni_beg, int ni_end) {
        const uint32_t* pk = reinterpret_cast<const uint32_t*>(sh.k.packed[sb_idx][warp]);
        int8_t* sB_st = sh.k.B[sb_idx];
        #pragma unroll 1
        for (int ni = ni_beg; ni < ni_end; ++ni) {
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            dq_extract_w8<BITS_X2>(pk + ni * kTileU32, dq_meta, w0, w1, w2, w3, w4, w5, w6, w7);
            const uint32_t p01 = decode_mul1_i8_pair_u16(w0, w1);
            const uint32_t p23 = decode_mul1_i8_pair_u16(w2, w3);
            const uint32_t p45 = decode_mul1_i8_pair_u16(w4, w5);
            const uint32_t p67 = decode_mul1_i8_pair_u16(w6, w7);
            const int rn0 = (n_half * 4 + ni) * 16 + col0;
            const int rn1 = rn0 + 8;
            uint16_t* d0 = reinterpret_cast<uint16_t*>(sB_st + rn0 * BK + b_sw * 16);
            uint16_t* d1 = reinterpret_cast<uint16_t*>(sB_st + rn1 * BK + b_sw * 16);
            d0[u16_0] = static_cast<uint16_t>(p01);
            d0[u16_1] = static_cast<uint16_t>(p23);
            d1[u16_0] = static_cast<uint16_t>(p45);
            d1[u16_1] = static_cast<uint16_t>(p67);
        }
    };

    float acc_f[MT][NT][4];
    int32_t sub[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc_f[i][j][0] = acc_f[i][j][1] = acc_f[i][j][2] = acc_f[i][j][3] = 0.0f;
            sub[i][j][0] = sub[i][j][1] = sub[i][j][2] = sub[i][j][3] = 0;
        }
    }

    issue_stage(0, 0, 0);
    issue_stage(1, 1, 1);
    cp_async_wait<1>();
    __syncwarp();
    dequant_b_range(0, 0, 4);
    __syncthreads();

    const bool warp_has_m0 = (wm * WM < cur_m);
    const bool warp_has_m1 = (wm * WM + 16 < cur_m);

    int st3_cur = 0, st3_nxt = 1, st3_wr = 2;

    for (int kt = 0; kt < KT; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const uint32_t st_a_off = static_cast<uint32_t>(st3_cur * (BM * BK));
        const uint32_t st_b_off = static_cast<uint32_t>(cur * (BN * BK));

        // On even kt (start of 128-element chunk ch = kt >> 1), zero sub and preload sh.k.sc[0..cur_m-1]!
        if (cur == 0) {
            if (tid < BM) {
                sh.k.sc[tid] = (tid < cur_m)
                    ? X_sc_blk[static_cast<size_t>(local_p_base + tid) * n_kch + (kt >> 1)]
                    : 0.0f;
            }
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                    sub[i][j][0] = sub[i][j][1] = sub[i][j][2] = sub[i][j][3] = 0;
        }

        if (kt + 1 < KT) {
            issue_stage(st3_wr, cur, kt + 2);
            cp_async_wait<1>();
            __syncwarp();
        }

        if (warp_has_m0) {
            uint32_t af[4];
            uint32_t bf[NT][2];
            auto load_b = [&](uint32_t b_base) {
                uint32_t ra[4], rb[4];
                ldmatrix_x4_u32(ra, b_base + st_b_off);
                ldmatrix_x4_u32(rb, b_base + 16u * BK + st_b_off);
                bf[0][0] = ra[0]; bf[0][1] = ra[2];
                bf[1][0] = ra[1]; bf[1][1] = ra[3];
                bf[2][0] = rb[0]; bf[2][1] = rb[2];
                bf[3][0] = rb[1]; bf[3][1] = rb[3];
            };

            load_b(sB_rd0);
            ldmatrix_x4_u32(af, sA_rd0 + st_a_off);
            #pragma unroll
            for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(sub[0][j], af, bf[j]);
            if (warp_has_m1) {
                ldmatrix_x4_u32(af, sA_rd0 + 16u * BK + st_a_off);
                #pragma unroll
                for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(sub[1][j], af, bf[j]);
            }

            if (kt + 1 < KT) dequant_b_range(nxt, 0, 2);

            load_b(sB_rd0 ^ 32u);
            ldmatrix_x4_u32(af, (sA_rd0 ^ 32u) + st_a_off);
            #pragma unroll
            for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(sub[0][j], af, bf[j]);
            if (warp_has_m1) {
                ldmatrix_x4_u32(af, (sA_rd0 ^ 32u) + 16u * BK + st_a_off);
                #pragma unroll
                for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(sub[1][j], af, bf[j]);
            }

            if (kt + 1 < KT) dequant_b_range(nxt, 2, 4);

            // On odd kt (end of 128-element chunk), fold exact chunk scale into FP32 accumulator!
            if (cur == 1) {
                const float sc0 = sh.k.sc[wm * WM + g];
                const float sc1 = sh.k.sc[wm * WM + g + 8];
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    acc_f[0][j][0] = fmaf(static_cast<float>(sub[0][j][0]), sc0, acc_f[0][j][0]);
                    acc_f[0][j][1] = fmaf(static_cast<float>(sub[0][j][1]), sc0, acc_f[0][j][1]);
                    acc_f[0][j][2] = fmaf(static_cast<float>(sub[0][j][2]), sc1, acc_f[0][j][2]);
                    acc_f[0][j][3] = fmaf(static_cast<float>(sub[0][j][3]), sc1, acc_f[0][j][3]);
                }
                if (warp_has_m1) {
                    const float sc2 = sh.k.sc[wm * WM + 16 + g];
                    const float sc3 = sh.k.sc[wm * WM + 16 + g + 8];
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        acc_f[1][j][0] = fmaf(static_cast<float>(sub[1][j][0]), sc2, acc_f[1][j][0]);
                        acc_f[1][j][1] = fmaf(static_cast<float>(sub[1][j][1]), sc2, acc_f[1][j][1]);
                        acc_f[1][j][2] = fmaf(static_cast<float>(sub[1][j][2]), sc3, acc_f[1][j][2]);
                        acc_f[1][j][3] = fmaf(static_cast<float>(sub[1][j][3]), sc3, acc_f[1][j][3]);
                    }
                }
            }
        } else if (kt + 1 < KT) {
            dequant_b_range(nxt, 0, 4);
        }

        if (kt + 1 < KT) {
            __syncthreads();
            const int old_cur = st3_cur;
            st3_cur = st3_nxt;
            st3_nxt = st3_wr;
            st3_wr  = old_cur;
        }
    }

    cp_async_wait<0>();
    pdl_trigger();
    __syncthreads();

    const half* const svh_e = get_expert_svh(w2_weights, e, N);
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh_e != nullptr) load4_f32(svh_e + nb * 128, lane, sv0, sv1, sv2, sv3);
    const int32_t* const out_row_ids_ptr = csr.out_row_ids;
    constexpr float kI8HadScale = kMul1Int8Scale * kHad128Scale;

    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        if (i > 0) {
            if (cur_m <= 16) break;
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int col = wn * WN + j * 8 + t * 2;
            const int r0  = wm * 16 + g;
            const int r1  = r0 + 8;
            *reinterpret_cast<float2*>(&sh.ep[r0][col]) = make_float2(acc_f[i][j][0], acc_f[i][j][1]);
            *reinterpret_cast<float2*>(&sh.ep[r1][col]) = make_float2(acc_f[i][j][2], acc_f[i][j][3]);
        }
        __syncthreads();

        #pragma unroll 1
        for (int rr = 0; rr < 4; ++rr) {
            const int r_ep = warp + rr * 8;
            const int r = (r_ep < 16) ? (i * 16 + r_ep) : (32 + i * 16 + (r_ep - 16));
            if (r >= cur_m) continue;
            float4 vf = reinterpret_cast<const float4*>(sh.ep[r_ep])[lane];
            had_128_warp_f32(vf.x, vf.y, vf.z, vf.w, lane, kI8HadScale);
            if (svh_e != nullptr) {
                vf.x *= sv0; vf.y *= sv1; vf.z *= sv2; vf.w *= sv3;
            }
            const int p_slot  = p_base + r;
            const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
            store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, vf.x, vf.y, vf.z, vf.w);
        }
    }
}

// ============================================================================
// Track E5: Native Blackwell MXFP4 (`823 TF` prefill / `1,093 GB/s` decode) +
// Wave N7-B EXL3 -> MXFP4/W4A8 Dense Prefill Helpers (0 B spills, <= 8 KB SMEM)
// ============================================================================
namespace {

inline size_t nemo_align256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

inline bool nemo_device_supports_sm120() noexcept {
    static const bool supported = []() -> bool {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return major >= 12;
    }();
    return supported;
}

inline int optc_nemo_exl3_mxfp4_prefill_mode() noexcept {
    static const int mode = []() -> int {
        if (!nemo_device_supports_sm120()) return 0; // mxf4.m16n8k64 requires Blackwell sm_120+
        const char* v = std::getenv("OPTC_NANO_EXL3_MXFP4_PREFILL");
        if (!v || !*v) return 1; // Wave N7 default ON: fused 0-SMEM 1T MXFP4 dense prefill (TF-KLD=1.7e-5, 100% Top1, 0 B spills!)
        const int p = std::atoi(v);
        return (p >= 0 && p <= 3) ? p : 1;
    }();
    return mode;
}

inline bool nemo_env_bool_flag(const char* name, bool def) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

// Wave N8-P1: Zero-FP64 (`cvt.rp.satfinite.ue8m0x2.f32` + 3-cycle INT32 `iamax`) +
// Horizontally-Batched (`{Q,K,V}` / `{q,k,v,z}`) + PDL EXL3->MXFP4 1T Dense Prefill (default ON on sm_120+, `=0` opt-out).
inline bool optc_nemo_n8_mxfp4_fast() noexcept {
    static const bool enabled = []() -> bool {
        if (!nemo_device_supports_sm120()) return false;
        return nemo_env_bool_flag("OPTC_NANO_N8_MXFP4_FAST", true);
    }();
    return enabled;
}

// Wave N8-P3: 1.5 KiB-SMEM L_dim=768 MoE `input_had_i8` (0 binary search, CTA-shared `s_suh`, 48 warps/SM)
// + Blackwell LDG.256.EF / STG.128 / `cvt.rni.sat.s8.f32` W2 `quant_tile_win` (both BM=64 & BM=128, default ON, `=0` opt-out).
inline bool optc_nemo_n8_moe_had_fast() noexcept {
    static const bool enabled = nemo_env_bool_flag("OPTC_NANO_N8_MOE_HAD_FAST", true);
    return enabled;
}

// Zero-VIMNMX Blackwell FP16x4 -> INT8x4 packed quantizer (`cvt.rni.sat.s8.f32` -> 1 F2I.S8 per elem, 0 VIMNMX!)
static __device__ __forceinline__ uint32_t nemo_n8_quant4_h2_to_i8_u32(uint32_t w0, uint32_t w1, float inv_sc) {
    const half2 h01 = *reinterpret_cast<const half2*>(&w0);
    const half2 h23 = *reinterpret_cast<const half2*>(&w1);
    const float2 f01 = __half22float2(h01);
    const float2 f23 = __half22float2(h23);
    int q0, q1, q2, q3;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q0) : "f"(f01.x * inv_sc));
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q1) : "f"(f01.y * inv_sc));
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q2) : "f"(f23.x * inv_sc));
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q3) : "f"(f23.y * inv_sc));
#else
    q0 = max(-127, min(127, __float2int_rn(f01.x * inv_sc)));
    q1 = max(-127, min(127, __float2int_rn(f01.y * inv_sc)));
    q2 = max(-127, min(127, __float2int_rn(f23.x * inv_sc)));
    q3 = max(-127, min(127, __float2int_rn(f23.y * inv_sc)));
#endif
    const uint32_t p01 = __byte_perm(static_cast<uint32_t>(q0), static_cast<uint32_t>(q1), 0x0040u);
    const uint32_t p23 = __byte_perm(static_cast<uint32_t>(q2), static_cast<uint32_t>(q3), 0x0040u);
    return __byte_perm(p01, p23, 0x5410u);
}

// Blackwell 256-bit L2::evict_first streaming load (reads read-once FP16 X_had without evicting X_q_win / W2 from L2!)
static __device__ __forceinline__ void nemo_n8_ldg256_ef_u32x8(const void* ptr, uint32_t (&out)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.L2::evict_first.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
    out[0] = static_cast<uint32_t>(r0);
    out[1] = static_cast<uint32_t>(r0 >> 32);
    out[2] = static_cast<uint32_t>(r1);
    out[3] = static_cast<uint32_t>(r1 >> 32);
    out[4] = static_cast<uint32_t>(r2);
    out[5] = static_cast<uint32_t>(r2 >> 32);
    out[6] = static_cast<uint32_t>(r3);
    out[7] = static_cast<uint32_t>(r3 >> 32);
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = p4[0];
    const uint4 b = p4[1];
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
#endif
}

// Coherent L2-cached int32 scalar load (for pre-PDL early exit on immutable `*d_total_tiles` when `tile_beg > 0`)
static __device__ __forceinline__ int nemo_n8_ld_cg_s32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    int v;
    asm volatile("ld.global.cg.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *ptr;
#endif
}

// Wave N8-P3 Kernel 1: 1.5 KiB-SMEM L_dim=768 MoE CSR Input Hadamard + INT8 Quantizer!
// Consumes `work[]` from `build_moe_tile_worklist_kernel<TILE_M>`:
//   - 1.5 KiB CTA-shared `s_suh[192]` (`9 KiB` @ 6 CTAs/SM = 48 warps/SM vs 16 warps/SM legacy, 0 B spills!)
//   - ZERO binary search over `tok_offsets[0..U]`
//   - `suh_e[0..767]` loaded ONCE per CTA into `s_suh` and reused across 32 rows/CTA!
//   - 100% coalesced 128B cacheline INT8 stores (`uint32_t[lane]` per 128-elem chunk)!
template <int TILE_M>
__global__ __launch_bounds__(256, 6)
void nemo_n8_moe_csr_input_had_i8_k768_tile_kernel(
    const __half*                             __restrict__ X,
    kernels::exl3::Exl3ExpertWeights                       weights,
    kernels::exl3::Exl3MoeCsrDesc                          csr,
    const int32_t*                            __restrict__ d_total_tiles,
    const kernels::exl3::detail::MoeTileWork* __restrict__ work,
    int8_t*                                   __restrict__ X_q,
    float*                                    __restrict__ row_scales
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    static_assert(TILE_M == 64 || TILE_M == 128, "TILE_M must be 64 or 128");
    constexpr int kSubCtas = TILE_M / 32; // 2 CTAs/tile for BM64, 4 CTAs/tile for BM128

    pdl_wait();
    const int bid   = static_cast<int>(blockIdx.x);
    const int t_idx = bid / kSubCtas;
    if (t_idx >= *d_total_tiles) {
        pdl_trigger();
        return;
    }

    const MoeTileWork tw = work[t_idx];
    const int off0   = csr.tok_offsets[tw.u];
    const int off1   = csr.tok_offsets[tw.u + 1];
    const int r_base = (bid % kSubCtas) * 32;
    if (off0 + tw.m_off + r_base >= off1) {
        pdl_trigger();
        return;
    }

    const int p_start = csr.tok_offsets[0];
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int e       = csr.active_exp[tw.u];
    const __half* const suh_e = get_expert_suh(weights, e, 768);

    // Cooperative 1.5 KiB CTA-shared suh_e[0..767] cache (loaded ONCE per 32 rows -> 9 KiB @ 6 CTAs/SM, 0 B spills!)
    __shared__ uint2 s_suh[192]; // 192 * 8 B = 1,536 B (6 chunks * 32 lanes)
    if (suh_e != nullptr && tid < 192) {
        s_suh[tid] = reinterpret_cast<const uint2*>(suh_e)[tid];
    }
    __syncthreads();

    #pragma unroll 1
    for (int rr = 0; rr < 4; ++rr) {
        const int p = off0 + tw.m_off + r_base + rr * 8 + warp;
        if (p >= off1) break;
        const int local_p = p - p_start;
        const int tok     = (csr.tok_ids != nullptr) ? csr.tok_ids[p] : p;
        const __half* const x_row = X + static_cast<size_t>(tok) * 768ULL;

        uint2 y_reg[6];
        half2 hmax_v = __float2half2_rn(0.0f);
        #pragma unroll
        for (int ch = 0; ch < 6; ++ch) {
            const uint2 xr = reinterpret_cast<const uint2*>(x_row + ch * 128)[lane];
            const float2 xf0 = __half22float2(*reinterpret_cast<const half2*>(&xr.x));
            const float2 xf1 = __half22float2(*reinterpret_cast<const half2*>(&xr.y));
            float v0 = xf0.x, v1 = xf0.y, v2 = xf1.x, v3 = xf1.y;
            if (suh_e != nullptr) {
                const uint2 sr = s_suh[ch * 32 + lane];
                const float2 sf0 = __half22float2(*reinterpret_cast<const half2*>(&sr.x));
                const float2 sf1 = __half22float2(*reinterpret_cast<const half2*>(&sr.y));
                v0 *= sf0.x; v1 *= sf0.y; v2 *= sf1.x; v3 *= sf1.y;
            }
            had_128_warp_f32(v0, v1, v2, v3, lane, kernels::exl3::kHad128Scale);
            const half2 h01 = __floats2half2_rn(v0, v1);
            const half2 h23 = __floats2half2_rn(v2, v3);
            hmax_v = __hmax2(hmax_v, __habs2(h01));
            hmax_v = __hmax2(hmax_v, __habs2(h23));
            y_reg[ch].x = *reinterpret_cast<const uint32_t*>(&h01);
            y_reg[ch].y = *reinterpret_cast<const uint32_t*>(&h23);
        }

        float am = fmaxf(__low2float(hmax_v), __high2float(hmax_v));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));

        if (lane == 0) row_scales[local_p] = am * (1.0f / 127.0f);
        const float inv_sc = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int8_t* const dst_row = X_q + static_cast<size_t>(local_p) * 768ULL;
        #pragma unroll
        for (int ch = 0; ch < 6; ++ch) {
            const uint32_t q4 = nemo_n8_quant4_h2_to_i8_u32(y_reg[ch].x, y_reg[ch].y, inv_sc);
            reinterpret_cast<uint32_t*>(dst_row + ch * 128)[lane] = q4;
        }
    }
    pdl_trigger();
}

// Wave N8-P3 Kernel 2: Blackwell LDG.256.EF + STG.128 + `cvt.rni.sat.s8.f32` L2-Hot Tile-Windowed W2 Quantizer!
// Supports BOTH BM=64 (`8` CTAs/tile) and BM=128 (`16` CTAs/tile) when `(K & 511) == 0` & `in_row_amax != nullptr`:
//   - Pre-PDL early exit & metadata prefetch when `tile_beg > 0` (eliminates empty-tail stall bubbles!)
//   - `ld.global.L2::evict_first.L2::256B.v4.b64` keeps 134 MB FP16 X_had from evicting X_q_win / W2 in L2!
//   - 16-byte `STG.E.128` stores (2x fewer store insns) + 0 VIMNMX (`cvt.rni.sat.s8.f32`)!
template <int TILE_M>
__global__ __launch_bounds__(256, 6)
void nemo_n8_moe_csr_quant_tile_win_fast_kernel(
    const __half*                             __restrict__ X_had,
    kernels::exl3::Exl3MoeCsrDesc                          csr,
    const int32_t*                            __restrict__ d_total_tiles,
    const kernels::exl3::detail::MoeTileWork* __restrict__ work,
    const float*                              __restrict__ in_row_amax,
    int8_t*                                   __restrict__ X_q_win,
    float*                                    __restrict__ row_scales,
    const int                                              tile_beg,
    const int                                              K
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    static_assert(TILE_M == 64 || TILE_M == 128, "TILE_M must be 64 or 128");
    constexpr int kSubShift = (TILE_M == 128) ? 4 : 3;
    constexpr int kSubMask  = (1 << kSubShift) - 1;

    if (tile_beg == 0) pdl_wait();

    const int local_t = static_cast<int>(blockIdx.x) >> kSubShift;
    const int t_idx   = tile_beg + local_t;
    const int tot_t   = (tile_beg > 0) ? nemo_n8_ld_cg_s32(d_total_tiles) : *d_total_tiles;
    if (t_idx >= tot_t) {
        pdl_trigger();
        return;
    }

    const MoeTileWork tw = work[t_idx];
    const int p_start = csr.tok_offsets[0];
    const int off0    = csr.tok_offsets[tw.u];
    const int off1    = csr.tok_offsets[tw.u + 1];
    const int warp    = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int r       = (static_cast<int>(blockIdx.x) & kSubMask) * 8 + warp;
    const int p       = off0 + tw.m_off + r;
    if (p >= off1) {
        pdl_trigger();
        return;
    }

    const int local_p  = p - p_start;
    const float am     = in_row_amax[local_p];
    const float inv_sc = (am > 0.0f) ? (127.0f / am) : 0.0f;

    // For `tile_beg > 0`, wait for prior window's W2 GEMM to finish reading `X_q_win`/`row_scales` before writing!
    if (tile_beg > 0) pdl_wait();

    if (lane == 0) row_scales[local_p] = am * (1.0f / 127.0f);

    const int dst_row      = local_t * TILE_M + r;
    const __half* src_row  = X_had + static_cast<size_t>(p) * static_cast<size_t>(K);
    uint4* const dst_u4    = reinterpret_cast<uint4*>(X_q_win + static_cast<size_t>(dst_row) * static_cast<size_t>(K));
    const int n_vec16      = K >> 4; // 16 elems per thread per iter -> 512 elems/warp/iter

    #pragma unroll 1
    for (int c = lane; c < n_vec16; c += 32) {
        uint32_t raw[8];
        nemo_n8_ldg256_ef_u32x8(src_row + static_cast<size_t>(c) * 16ULL, raw);
        uint4 q4;
        q4.x = nemo_n8_quant4_h2_to_i8_u32(raw[0], raw[1], inv_sc);
        q4.y = nemo_n8_quant4_h2_to_i8_u32(raw[2], raw[3], inv_sc);
        q4.z = nemo_n8_quant4_h2_to_i8_u32(raw[4], raw[5], inv_sc);
        q4.w = nemo_n8_quant4_h2_to_i8_u32(raw[6], raw[7], inv_sc);
        dst_u4[c] = q4;
    }
    pdl_trigger();
}

// Zero-FP64 Blackwell UE8M0 scale helpers (Wave N8-P1 dense MXFP4):
//   - `nemo_n8_ue8m0_from_amax_e2m1_fast`: 1-cycle HW `cvt.rp.satfinite.ue8m0x2.f32` (replaces 1/64-rate FP64 div!)
//   - `nemo_n8_ue8m0_from_iamax_i8`:       3-cycle bit-exact INT32 UE8M0 for `int8` EXL3 weights (`iamax in [0..128]`)
static __device__ __forceinline__ uint8_t nemo_n8_ue8m0_from_amax_e2m1_fast(float amax) {
    if (!(amax > 0.0f)) return 0x7Fu;
    if (isinf(amax))    return 0xFCu;
#if OPTC_MXFP4_HAS_HW_CVT
    const float raw = amax * (1.0f / 6.0f);
    unsigned short pair_u16 = 0u;
    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %1;\n" : "=h"(pair_u16) : "f"(raw));
    const uint32_t e = static_cast<uint32_t>(pair_u16) & 0xFFu;
    return (e > 0xFCu) ? static_cast<uint8_t>(0xFCu) : static_cast<uint8_t>(e);
#else
    return kernels::mxfp4::ue8m0_from_amax_e2m1_dev(amax);
#endif
}

static __device__ __forceinline__ uint8_t nemo_n8_ue8m0_from_iamax_i8(int iamax) {
    if (iamax <= 0) return 0x7Fu;
    if (iamax == 1) return 125u;
    const uint32_t q = (static_cast<uint32_t>(iamax - 1) * 43691u) >> 17;
    return static_cast<uint8_t>(126u + (32u - static_cast<uint32_t>(__clz(q))));
}

__global__ __launch_bounds__(256)
void nemo_f16_to_bf16_kernel(const __half* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x) * 4ULL;
    if (i + 3ULL < n) {
        const __half2 h0 = *reinterpret_cast<const __half2*>(src + i);
        const __half2 h1 = *reinterpret_cast<const __half2*>(src + i + 2ULL);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        *reinterpret_cast<__nv_bfloat162*>(dst + i)        = __floats2bfloat162_rn(f0.x, f0.y);
        *reinterpret_cast<__nv_bfloat162*>(dst + i + 2ULL) = __floats2bfloat162_rn(f1.x, f1.y);
    } else {
        for (size_t k = i; k < n && k < i + 4ULL; ++k) {
            dst[k] = __float2bfloat16(__half2float(src[k]));
        }
    }
}

__global__ __launch_bounds__(256)
void nemo_bf16_to_f16_epilogue_kernel(
    const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, size_t n,
    int epilogue, float clamp_c, float inv_clamp_c
) {
    auto apply = [&](float v) -> float {
        if (epilogue == 1) {
            if (v <= 0.0f) return 0.0f;
            const float t = (clamp_c > 0.0f) ? (clamp_c * tanhf(v * inv_clamp_c)) : v;
            return t * t;
        }
        return v;
    };
    const size_t i = (static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x) * 4ULL;
    if (i + 3ULL < n) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + i));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + i + 2ULL));
        *reinterpret_cast<__half2*>(dst + i)        = __floats2half2_rn(apply(f0.x), apply(f0.y));
        *reinterpret_cast<__half2*>(dst + i + 2ULL) = __floats2half2_rn(apply(f1.x), apply(f1.y));
    } else {
        for (size_t k = i; k < n && k < i + 4ULL; ++k) {
            dst[k] = __float2half_rn(apply(__bfloat162float(src[k])));
        }
    }
}

// EXL3 -> MXFP4 Step 1 (Fused 0-SMEM, 8-row suh-cached): FP16 X * suh * H_128 -> direct MXFP4 (E2M1 + UE8M0 g32)!
// Caches suh[col..col+127] ONCE in registers across 8 rows -> cuts suh traffic 8x!
__global__ __launch_bounds__(256)
void nemo_exl3_had_128_quant_mxfp4_1t_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ suh,
    uint32_t*     __restrict__ X_q4, // [M, K/8]
    uint8_t*      __restrict__ X_sc, // [M, K/32]
    int M, int K
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    using namespace kernels::mxfp4;
    const int row0 = static_cast<int>(blockIdx.y) * 8;
    const int blk  = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (row0 >= M || blk >= (K >> 7)) return;

    const int col = blk * 128;
    float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
    if (suh != nullptr) load4_f32(suh + col, lane, s0, s1, s2, s3);

    const int sub   = lane >> 3;
    const int sl    = lane & 7;
    const size_t gk = static_cast<size_t>(blk * 4 + sub);
    const size_t k_u32 = static_cast<size_t>(K >> 3);
    const size_t k_s4  = static_cast<size_t>(K >> 5);

    const int r_end = min(M, row0 + 8);
    for (int row = row0; row < r_end; ++row) {
        float x0, x1, x2, x3;
        load4_f32(X + static_cast<size_t>(row) * K + col, lane, x0, x1, x2, x3);
        if (suh != nullptr) {
            x0 *= s0; x1 *= s1; x2 *= s2; x3 *= s3;
        }
        had_128_warp_f32(x0, x1, x2, x3, lane, kHad128Scale);

        float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const uint8_t sc   = ue8m0_from_amax_e2m1_dev(amax);
        const float inv_sc = ue8m0_inv_to_f32_dev(sc);

        const uint32_t b01  = quant_e2m1x2_nodeq(x0 * inv_sc, x1 * inv_sc);
        const uint32_t b23  = quant_e2m1x2_nodeq(x2 * inv_sc, x3 * inv_sc);
        const uint32_t lo16 = b01 | (b23 << 8);
        const uint32_t hi16 = __shfl_xor_sync(0xffffffffu, lo16, 1);
        if ((sl & 1) == 0) {
            X_q4[static_cast<size_t>(row) * k_u32 + gk * 4ULL + (sl >> 1)] = lo16 | (hi16 << 16);
        }
        if (sl == 0) {
            X_sc[static_cast<size_t>(row) * k_s4 + gk] = sc;
        }
    }
}

struct BatchedMxfp4QuantDesc {
    const __half* suh[4];
    uint32_t*     xq[4];
    uint8_t*      xsc[4];
    int           n_uniq;
};

// Batched 0-SMEM X-quant: reads X[row] ONCE from HBM across up to 4 distinct suh projections (Q/K/V/Z)!
__global__ __launch_bounds__(256)
void nemo_exl3_had_128_quant_mxfp4_1t_batched_kernel(
    const __half* __restrict__ X,
    BatchedMxfp4QuantDesc desc,
    int M, int K
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    using namespace kernels::mxfp4;
    const int row0 = static_cast<int>(blockIdx.y) * 8;
    const int blk  = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (row0 >= M || blk >= (K >> 7)) return;

    const int col = blk * 128;
    float s0[4], s1[4], s2[4], s3[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (p < desc.n_uniq && desc.suh[p] != nullptr) {
            load4_f32(desc.suh[p] + col, lane, s0[p], s1[p], s2[p], s3[p]);
        } else {
            s0[p] = s1[p] = s2[p] = s3[p] = 1.0f;
        }
    }

    const int sub      = lane >> 3;
    const int sl       = lane & 7;
    const size_t gk    = static_cast<size_t>(blk * 4 + sub);
    const size_t k_u32 = static_cast<size_t>(K >> 3);
    const size_t k_s4  = static_cast<size_t>(K >> 5);

    const int r_end = min(M, row0 + 8);
    for (int row = row0; row < r_end; ++row) {
        float bx0, bx1, bx2, bx3;
        load4_f32(X + static_cast<size_t>(row) * K + col, lane, bx0, bx1, bx2, bx3);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p >= desc.n_uniq) break;
            float x0 = bx0 * s0[p], x1 = bx1 * s1[p], x2 = bx2 * s2[p], x3 = bx3 * s3[p];
            had_128_warp_f32(x0, x1, x2, x3, lane, kHad128Scale);
            float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const uint8_t sc    = ue8m0_from_amax_e2m1_dev(amax);
            const float inv_sc  = ue8m0_inv_to_f32_dev(sc);
            const uint32_t b01  = quant_e2m1x2_nodeq(x0 * inv_sc, x1 * inv_sc);
            const uint32_t b23  = quant_e2m1x2_nodeq(x2 * inv_sc, x3 * inv_sc);
            const uint32_t lo16 = b01 | (b23 << 8);
            const uint32_t hi16 = __shfl_xor_sync(0xffffffffu, lo16, 1);
            if ((sl & 1) == 0) {
                desc.xq[p][static_cast<size_t>(row) * k_u32 + gk * 4ULL + (sl >> 1)] = lo16 | (hi16 << 16);
            }
            if (sl == 0) {
                desc.xsc[p][static_cast<size_t>(row) * k_s4 + gk] = sc;
            }
        }
    }
}

// EXL3 -> MXFP4 Step 3 (Fused 823 TF GEMM + Hadamard-128 + svh + epilogue -> direct FP16 Y!)
// Eliminates Y_bf16 global buffer and post-had launch completely (`34.0 KiB` static SMEM, 2 CTAs/SM!).
__global__ __launch_bounds__(256, 2)
void nemo_exl3_mxfp4_had_epilogue_gemm_bm128_kernel(
    const uint32_t* __restrict__ X_q4,   // [M, K/8]
    const uint8_t*  __restrict__ X_sc,   // [M, K/32]
    const uint32_t* __restrict__ W_q4,   // [N_slice, K/8]
    const uint8_t*  __restrict__ W_sc,   // [N_slice, K/32]
    const __half*   __restrict__ svh,    // [N_slice] or nullptr
    __half*         __restrict__ Y_out,  // [M, ldy]
    int M, int N_slice, int K, int64_t ldy,
    float post_scale, int epilogue, float clamp_c, float inv_clamp_c
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    using namespace kernels::mxfp4;

    int n_idx, m_idx;
    l2_swizzle_2d(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, 8, n_idx, m_idx);
    const int m_block = m_idx * 128;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N_slice) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    union alignas(16) ShMemFused {
        struct {
            uint32_t a[2][128][16]; // 16,384 B
            uint32_t b[2][128][16]; // 16,384 B
            uint32_t sa[2][128];    //  1,024 B
            uint32_t sb[2][128];    //  1,024 B
        } k;                        // 34,816 B
        float ep[64][132];          // 33,792 B (2-pass exact FP32 Hadamard-128 epilogue!)
    };
    __shared__ alignas(16) ShMemFused sh;

    float dd[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            dd[mi][ni][0] = dd[mi][ni][1] = dd[mi][ni][2] = dd[mi][ni][3] = 0.0f;

    const int k_u32  = K >> 3;
    const int k_s4   = K >> 7;
    const int n_k128 = K >> 7;
    const uint32_t* X_s32 = reinterpret_cast<const uint32_t*>(X_sc);
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_sc);

    const int r64   = tid >> 2;
    const int c4    = (tid & 3) << 2;
    const int sw_c4 = c4 ^ (((r64 >> 1) & 3) << 2);
    const int mr0   = m_block + r64;
    const int mr1   = m_block + 64 + r64;
    const int nr0   = n_block + r64;
    const int nr1   = n_block + 64 + r64;
    const int mr0_b = (mr0 < M) ? 16 : 0;
    const int mr1_b = (mr1 < M) ? 16 : 0;
    const int nr0_b = (nr0 < N_slice) ? 16 : 0;
    const int nr1_b = (nr1 < N_slice) ? 16 : 0;

    const uint32_t* xp0 = X_q4 + static_cast<size_t>(mr0 < M ? mr0 : 0) * k_u32 + c4;
    const uint32_t* xp1 = X_q4 + static_cast<size_t>(mr1 < M ? mr1 : 0) * k_u32 + c4;
    const uint32_t* wp0 = W_q4 + static_cast<size_t>(nr0 < N_slice ? nr0 : 0) * k_u32 + c4;
    const uint32_t* wp1 = W_q4 + static_cast<size_t>(nr1 < N_slice ? nr1 : 0) * k_u32 + c4;

    const bool is_sa_thr = (tid < 128);
    const int  s_row     = tid & 127;
    const int  sg_row    = (is_sa_thr ? m_block : n_block) + s_row;
    const int  sg_lim    = is_sa_thr ? M : N_slice;
    const int  s_bytes   = (sg_row < sg_lim) ? 4 : 0;
    const uint32_t* sp   = (is_sa_thr ? X_s32 : W_s32) + static_cast<size_t>(sg_row < sg_lim ? sg_row : 0) * k_s4;

    auto issue_stage = [&](int stage, int k128) {
        const size_t ku = static_cast<size_t>(k128) << 4;
        cp_async_cg_16_pred(&sh.k.a[stage][r64][sw_c4],      xp0 + ku, mr0_b);
        cp_async_cg_16_pred(&sh.k.a[stage][64 + r64][sw_c4], xp1 + ku, mr1_b);
        cp_async_cg_16_pred(&sh.k.b[stage][r64][sw_c4],      wp0 + ku, nr0_b);
        cp_async_cg_16_pred(&sh.k.b[stage][64 + r64][sw_c4], wp1 + ku, nr1_b);
        if (is_sa_thr) cp_async_ca_4_pred(&sh.k.sa[stage][s_row], sp + k128, s_bytes);
        else           cp_async_ca_4_pred(&sh.k.sb[stage][s_row], sp + k128, s_bytes);
        kernels::mxfp4::cp_async_commit();
    };

    if (n_k128 > 0) {
        issue_stage(0, 0);
        kernels::mxfp4::cp_async_wait<0>();
        __syncthreads();
    }

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 64;
    const int n_wbase   = wn * 32;
    const int sa_off    = g + ((t & 1) << 3);

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; ++k128) {
        const int cur = k128 & 1;
        const int nxt = cur ^ 1;
        if (k128 + 1 < n_k128) issue_stage(nxt, k128 + 1);

        uint32_t sb[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) sb[ni] = sh.k.sb[cur][n_wbase + ni * 8 + g];
        uint32_t sa[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) sa[mi] = sh.k.sa[cur][m_wbase + mi * 16 + sa_off];

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int ko = kh << 3;
            uint32_t b[4][2];
            #pragma unroll
            for (int ni2 = 0; ni2 < 2; ++ni2) {
                const int ni0  = ni2 * 2;
                const int b_lr = n_wbase + ni2 * 16 + b_row_off;
                const int b_lc = (ko + b_sub) ^ (((b_lr >> 1) & 3) << 2);
                const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.b[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b[ni0][0]), "=r"(b[ni0][1]), "=r"(b[ni0 + 1][0]), "=r"(b[ni0 + 1][1]) : "r"(ab));
#else
                b[ni0][0] = b[ni0][1] = b[ni0 + 1][0] = b[ni0 + 1][1] = 0u;
#endif
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a[4];
                const int a_lr = m_wbase + mi * 16 + (lane & 15);
                const int a_lc = (ko + a_sub) ^ (((a_lr >> 1) & 3) << 2);
                const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.a[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(aa));
#else
                a[0] = a[1] = a[2] = a[3] = 0u;
#endif
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (kh == 0) mma_mxf4_ue8m0_m16n8k64<0>(dd[mi][ni], a, b[ni], sa[mi], sb[ni]);
                    else         mma_mxf4_ue8m0_m16n8k64<2>(dd[mi][ni], a, b[ni], sa[mi], sb[ni]);
                }
            }
        }
        if (k128 + 1 < n_k128) {
            kernels::mxfp4::cp_async_wait<0>();
            __syncthreads();
        }
    }

    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh != nullptr) load4_f32(svh + n_block, lane, sv0, sv1, sv2, sv3);

    // 2-pass exact FP32 Hadamard-128 + svh + epilogue (64 rows/pass -> direct FP16 Y_out!)
    #pragma unroll
    for (int half_p = 0; half_p < 2; ++half_p) {
        __syncthreads();
        #pragma unroll
        for (int mi_loc = 0; mi_loc < 2; ++mi_loc) {
            const int mi = half_p * 2 + mi_loc;
            const int r0 = wm * 32 + mi_loc * 16 + g;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col = n_wbase + ni * 8 + t * 2;
                *reinterpret_cast<float2*>(&sh.ep[r0][col]) = make_float2(dd[mi][ni][0], dd[mi][ni][1]);
                *reinterpret_cast<float2*>(&sh.ep[r1][col]) = make_float2(dd[mi][ni][2], dd[mi][ni][3]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int r_ep = warp + rr * 8;
            const int r_loc = (r_ep < 32) ? (half_p * 32 + r_ep) : (64 + half_p * 32 + (r_ep - 32));
            const int mg = m_block + r_loc;
            if (mg >= M) continue;
            float4 vf = reinterpret_cast<const float4*>(sh.ep[r_ep])[lane];
            had_128_warp_f32(vf.x, vf.y, vf.z, vf.w, lane, post_scale);
            if (svh != nullptr) {
                vf.x *= sv0; vf.y *= sv1; vf.z *= sv2; vf.w *= sv3;
            }
            if (epilogue == 1) {
                auto cl = [&](float v) -> float {
                    if (v <= 0.0f) return 0.0f;
                    const float tv = (clamp_c > 0.0f) ? (clamp_c * tanhf(v * inv_clamp_c)) : v;
                    return tv * tv;
                };
                vf.x = cl(vf.x); vf.y = cl(vf.y); vf.z = cl(vf.z); vf.w = cl(vf.w);
            }
            store4_from_f32(Y_out + static_cast<size_t>(mg) * static_cast<size_t>(ldy) + n_block, lane, vf.x, vf.y, vf.z, vf.w);
        }
    }
}

// EXL3 -> MXFP4 Step 1 (legacy BF16 path for 2T/W4A8 modes)
__global__ __launch_bounds__(256)
void nemo_exl3_had_128_to_bf16_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ suh,
    __nv_bfloat16* __restrict__ X_had_bf16,
    int M, int K
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    const int row   = static_cast<int>(blockIdx.y);
    const int blk   = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    const int lane  = static_cast<int>(threadIdx.x & 31);
    if (row >= M || blk >= (K >> 7)) return;

    const int col = blk * 128;
    float x0, x1, x2, x3;
    load4_f32(X + static_cast<size_t>(row) * K + col, lane, x0, x1, x2, x3);
    if (suh != nullptr) {
        float s0, s1, s2, s3;
        load4_f32(suh + col, lane, s0, s1, s2, s3);
        x0 *= s0; x1 *= s1; x2 *= s2; x3 *= s3;
    }
    had_128_warp_f32(x0, x1, x2, x3, lane, kHad128Scale);
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0, x1);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(x2, x3);
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<const uint32_t*>(&b0);
    out_u2.y = *reinterpret_cast<const uint32_t*>(&b1);
    reinterpret_cast<uint2*>(X_had_bf16 + static_cast<size_t>(row) * K + col)[lane] = out_u2;
}

// EXL3 -> MXFP4 Step 2: Reconstruct EXL3 trellis slice directly to MXFP4 (E2M1 + UE8M0 g32)
// Grid: (N_slice / 32, K / 128), Block: 256 threads.
template <int BITS_X2>
__global__ __launch_bounds__(256)
void nemo_exl3_reconstruct_mxfp4_nk_slice_kernel(
    const uint16_t* __restrict__ trellis,
    uint32_t*       __restrict__ W_q4,   // [N_slice, K/8]
    uint8_t*        __restrict__ W_sc,   // [N_slice, K/32]
    int n_tiles_full, int n_tile_offset, int K
) {
    using namespace kernels::exl3::detail;
    using namespace kernels::mxfp4;
    constexpr int kTileU16  = 8 * BITS_X2;
    constexpr int kTileU32  = 4 * BITS_X2;
    constexpr int kWarpInt4 = 2 * BITS_X2;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kb   = static_cast<int>(blockIdx.y);
    const int nb   = static_cast<int>(blockIdx.x);

    __shared__ uint32_t s_packed[8][2][kTileU32];
    __shared__ uint32_t s_out[32][36]; // 32 rows x 128 int8 bytes

    const uint16_t* gp = trellis +
        (static_cast<size_t>(kb * 8 + warp) * n_tiles_full + n_tile_offset + nb * 2) * kTileU16;
    if (lane < kWarpInt4) {
        reinterpret_cast<int4*>(s_packed[warp])[lane] = reinterpret_cast<const int4*>(gp)[lane];
    }
    __syncwarp();

    const DqLaneMeta<BITS_X2> meta(lane);
    const int col0    = lane >> 2;
    const int k_u16_0 = warp * 8 + (lane & 3);
    const int k_u16_1 = k_u16_0 + 4;

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        dq_extract_w8<BITS_X2>(s_packed[warp][ni], meta, w0, w1, w2, w3, w4, w5, w6, w7);
        const uint32_t p01 = decode_mul1_i8_pair_u16(w0, w1);
        const uint32_t p23 = decode_mul1_i8_pair_u16(w2, w3);
        const uint32_t p45 = decode_mul1_i8_pair_u16(w4, w5);
        const uint32_t p67 = decode_mul1_i8_pair_u16(w6, w7);

        const int row_n0 = ni * 16 + col0;
        const int row_n1 = row_n0 + 8;
        uint16_t* d0 = reinterpret_cast<uint16_t*>(s_out[row_n0]);
        uint16_t* d1 = reinterpret_cast<uint16_t*>(s_out[row_n1]);
        d0[k_u16_0] = static_cast<uint16_t>(p01);
        d0[k_u16_1] = static_cast<uint16_t>(p23);
        d1[k_u16_0] = static_cast<uint16_t>(p45);
        d1[k_u16_1] = static_cast<uint16_t>(p67);
    }
    __syncthreads();

    // 128 threads -> 32 rows x 4 g32 blocks (exact 1:1!)
    if (tid < 128) {
        const int row_n = tid >> 2;
        const int g     = tid & 3;
        const int8_t* src = reinterpret_cast<const int8_t*>(s_out[row_n]) + g * 32;
        float vals[32];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = static_cast<float>(src[i]);
            vals[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        const uint8_t sc = ue8m0_from_amax_e2m1_dev(amax);
        const float inv_sc = ue8m0_inv_to_f32_dev(sc);
        uint32_t q[4];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int b = w * 8;
            const uint32_t b0 = quant_e2m1x2_nodeq(vals[b + 0] * inv_sc, vals[b + 1] * inv_sc);
            const uint32_t b1 = quant_e2m1x2_nodeq(vals[b + 2] * inv_sc, vals[b + 3] * inv_sc);
            const uint32_t b2 = quant_e2m1x2_nodeq(vals[b + 4] * inv_sc, vals[b + 5] * inv_sc);
            const uint32_t b3 = quant_e2m1x2_nodeq(vals[b + 6] * inv_sc, vals[b + 7] * inv_sc);
            q[w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        const size_t gn = static_cast<size_t>(nb * 32 + row_n);
        const size_t gk = static_cast<size_t>(kb * 4 + g);
        *reinterpret_cast<uint4*>(W_q4 + gn * static_cast<size_t>(K >> 3) + gk * 4ULL) =
            make_uint4(q[0], q[1], q[2], q[3]);
        W_sc[gn * static_cast<size_t>(K >> 5) + gk] = sc;
    }
}

inline cudaError_t launch_nemo_exl3_reconstruct_mxfp4_nk_slice(
    const uint16_t* trellis, uint32_t* W_q4, uint8_t* W_sc,
    int K, int N_full, int n_start, int n_cur, int bits_x2, cudaStream_t stream
) {
    const dim3 grid(static_cast<unsigned>(n_cur / 32), static_cast<unsigned>(K / 128));
    const int n_tiles_full = N_full >> 4;
    const int n_tile_off   = n_start >> 4;
    switch (bits_x2) {
        case 4:  nemo_exl3_reconstruct_mxfp4_nk_slice_kernel<4><<<grid, 256, 0, stream>>>(trellis, W_q4, W_sc, n_tiles_full, n_tile_off, K); break;
        case 5:  nemo_exl3_reconstruct_mxfp4_nk_slice_kernel<5><<<grid, 256, 0, stream>>>(trellis, W_q4, W_sc, n_tiles_full, n_tile_off, K); break;
        case 6:  nemo_exl3_reconstruct_mxfp4_nk_slice_kernel<6><<<grid, 256, 0, stream>>>(trellis, W_q4, W_sc, n_tiles_full, n_tile_off, K); break;
        case 7:  nemo_exl3_reconstruct_mxfp4_nk_slice_kernel<7><<<grid, 256, 0, stream>>>(trellis, W_q4, W_sc, n_tiles_full, n_tile_off, K); break;
        case 8:  nemo_exl3_reconstruct_mxfp4_nk_slice_kernel<8><<<grid, 256, 0, stream>>>(trellis, W_q4, W_sc, n_tiles_full, n_tile_off, K); break;
        case 9:  nemo_exl3_reconstruct_mxfp4_nk_slice_kernel<9><<<grid, 256, 0, stream>>>(trellis, W_q4, W_sc, n_tiles_full, n_tile_off, K); break;
        case 10: nemo_exl3_reconstruct_mxfp4_nk_slice_kernel<10><<<grid, 256, 0, stream>>>(trellis, W_q4, W_sc, n_tiles_full, n_tile_off, K); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

// EXL3 -> MXFP4 Step 3: Post-GEMM 128-point Hadamard + svh + epilogue (BF16 -> FP16)
__global__ __launch_bounds__(256)
void nemo_exl3_post_had_svh_bf16_to_f16_kernel(
    const __nv_bfloat16* __restrict__ Y_bf16, // [M, N_slice]
    const __half*        __restrict__ svh,    // [N_slice] or nullptr
    __half*              __restrict__ Y_out,  // [M, ldy]
    int M, int N_slice, int64_t ldy,
    float post_scale, int epilogue, float clamp_c, float inv_clamp_c
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    const int row  = static_cast<int>(blockIdx.y);
    const int blk  = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (row >= M || blk >= (N_slice >> 7)) return;

    const int col = blk * 128;
    const uint2 raw = reinterpret_cast<const uint2*>(Y_bf16 + static_cast<size_t>(row) * N_slice + col)[lane];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
    had_128_warp_f32(v0, v1, v2, v3, lane, post_scale);
    if (svh != nullptr) {
        float s0, s1, s2, s3;
        load4_f32(svh + col, lane, s0, s1, s2, s3);
        v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
    }
    if (epilogue == 1) {
        auto cl = [&](float v) -> float {
            if (v <= 0.0f) return 0.0f;
            const float t = (clamp_c > 0.0f) ? (clamp_c * tanhf(v * inv_clamp_c)) : v;
            return t * t;
        };
        v0 = cl(v0); v1 = cl(v1); v2 = cl(v2); v3 = cl(v3);
    }
    store4_from_f32(Y_out + static_cast<size_t>(row) * static_cast<size_t>(ldy) + col, lane, v0, v1, v2, v3);
}

inline cudaError_t run_exl3_mxfp4_dense_prefill_f16(
    const __half* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    __half* Y, int T, int K, int N, int bits_x2,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    Exl3Epilogue epilogue, float epilogue_param, int mode,
    bool skip_x_quant = false
) {
    using namespace kernels::mxfp4;
    if ((K & 127) != 0 || (N & 127) != 0 || bits_x2 < 4 || bits_x2 > 10 || workspace == nullptr) {
        return cudaErrorInvalidValue;
    }
    const uintptr_t raw     = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
    const size_t pad        = static_cast<size_t>(aligned - raw);
    if (pad >= workspace_bytes) return cudaErrorInvalidValue;
    uint8_t* p = reinterpret_cast<uint8_t*>(aligned);
    size_t rem = workspace_bytes - pad;

    const float post_sc = kernels::exl3::kMul1Int8Scale * kernels::exl3::kHad128Scale;
    const int ep_i = (epilogue == Exl3Epilogue::CLAMPED_RELU2) ? 1 : 0;
    const float inv_ep = (epilogue_param > 0.0f) ? (1.0f / epilogue_param) : 0.0f;

    // Fast Zero-BF16 Fused 1-Term MXFP4 Path (`mode == 1`): 0 X_bf16, 0 Y_bf16, 2x fewer launches!
    if (mode == 1) {
        const size_t xq_b  = nemo_align256(static_cast<size_t>(T) * (K >> 1));
        const size_t xsc_b = nemo_align256(static_cast<size_t>(T) * (K >> 5));
        if (rem <= xq_b + xsc_b + (512ULL << 10)) return cudaErrorInvalidValue;
        uint32_t* xq0 = reinterpret_cast<uint32_t*>(p); p += xq_b; rem -= xq_b;
        uint8_t*  xs0 = p;                              p += xsc_b; rem -= xsc_b;
        if (!skip_x_quant) {
            const int n_blks = K >> 7;
            const dim3 g_q(static_cast<unsigned>((n_blks + 7) / 8), static_cast<unsigned>((T + 7) / 8));
            nemo_exl3_had_128_quant_mxfp4_1t_kernel<<<g_q, 256, 0, stream>>>(X, suh, xq0, xs0, T, K);
        }
        const size_t bytes_per_n = (static_cast<size_t>(K) >> 1) + (static_cast<size_t>(K) >> 5) + 64ULL;
        int max_slice_n = static_cast<int>((rem / bytes_per_n) & ~127ULL);
        if (max_slice_n < 128) return cudaErrorInvalidValue;
        if (max_slice_n > 32768) max_slice_n = 32768;
        int slice_n = N;
        if (N > max_slice_n) {
            const int ns = (N + max_slice_n - 1) / max_slice_n;
            slice_n = (((N + ns - 1) / ns + 127) / 128) * 128;
            if (slice_n > max_slice_n) slice_n = max_slice_n;
        }
        const size_t wq_b = nemo_align256(static_cast<size_t>(slice_n) * (K >> 1));
        uint32_t* wq  = reinterpret_cast<uint32_t*>(p);
        uint8_t*  wsc = p + wq_b;
        for (int n_start = 0; n_start < N; n_start += slice_n) {
            const int n_cur = (n_start + slice_n <= N) ? slice_n : (N - n_start);
            cudaError_t err = launch_nemo_exl3_reconstruct_mxfp4_nk_slice(
                trellis, wq, wsc, K, N, n_start, n_cur, bits_x2, stream);
            if (err != cudaSuccess) return err;
            const dim3 grid(static_cast<unsigned>(n_cur / 128), static_cast<unsigned>((T + 127) / 128));
            nemo_exl3_mxfp4_had_epilogue_gemm_bm128_kernel<<<grid, 256, 0, stream>>>(
                xq0, xs0, wq, wsc, (svh != nullptr) ? (svh + n_start) : nullptr,
                Y + n_start, T, n_cur, K, static_cast<int64_t>(N),
                post_sc, ep_i, epilogue_param, inv_ep);
        }
        return cudaGetLastError();
    }

    const size_t x_bf_b = nemo_align256(static_cast<size_t>(T) * K * sizeof(__nv_bfloat16));
    const size_t xq_b   = (mode == 3)
        ? nemo_align256(static_cast<size_t>(T) * K)
        : nemo_align256(static_cast<size_t>(T) * (K >> 1));
    const size_t xsc_b  = nemo_align256(static_cast<size_t>(T) * (K >> 5));
    const size_t x_need = x_bf_b + ((mode == 2) ? (2 * (xq_b + xsc_b)) : (xq_b + xsc_b));
    if (rem <= x_need + (1ULL << 20)) return cudaErrorInvalidValue;

    __nv_bfloat16* x_bf = reinterpret_cast<__nv_bfloat16*>(p); p += x_bf_b; rem -= x_bf_b;
    uint32_t* xq0 = reinterpret_cast<uint32_t*>(p); p += xq_b; rem -= xq_b;
    uint8_t*  xs0 = p;                              p += xsc_b; rem -= xsc_b;
    uint32_t* xq1 = nullptr;
    uint8_t*  xs1 = nullptr;
    if (mode == 2) {
        xq1 = reinterpret_cast<uint32_t*>(p); p += xq_b; rem -= xq_b;
        xs1 = p;                              p += xsc_b; rem -= xsc_b;
    }

    // Step 1: X * suh * H_128 -> BF16 -> MXFP4 / MXFP8
    if (!skip_x_quant) {
        const int n_blks = K >> 7;
        const dim3 grid(static_cast<unsigned>((n_blks + 7) / 8), static_cast<unsigned>(T));
        nemo_exl3_had_128_to_bf16_kernel<<<grid, 256, 0, stream>>>(X, suh, x_bf, T, K);
        if (mode == 2) launch_quant_bf16_to_mxfp4_2t(x_bf, xq0, xs0, xq1, xs1, T, K, stream);
        else           launch_quant_bf16_to_mxfp8_g32(x_bf, xq0, xs0, T, K, stream);
    }

    // Step 2+3: Slice N so W_q4 + W_sc + Y_bf16 fit cleanly in remaining workspace
    const size_t bytes_per_n = (static_cast<size_t>(K) >> 1) + (static_cast<size_t>(K) >> 5) +
                               static_cast<size_t>(T) * sizeof(__nv_bfloat16) + 256ULL;
    int max_slice_n = static_cast<int>((rem / bytes_per_n) & ~127ULL);
    if (max_slice_n < 128) return cudaErrorInvalidValue;
    if (max_slice_n > 16384) max_slice_n = 16384;
    int slice_n = N;
    if (N > max_slice_n) {
        const int ns = (N + max_slice_n - 1) / max_slice_n;
        slice_n = (((N + ns - 1) / ns + 127) / 128) * 128;
        if (slice_n > max_slice_n) slice_n = max_slice_n;
    }

    const size_t wq_b  = nemo_align256(static_cast<size_t>(slice_n) * (K >> 1));
    const size_t wsc_b = nemo_align256(static_cast<size_t>(slice_n) * (K >> 5));
    uint32_t*      wq  = reinterpret_cast<uint32_t*>(p);
    uint8_t*       wsc = p + wq_b;
    __nv_bfloat16* ybf = reinterpret_cast<__nv_bfloat16*>(p + wq_b + wsc_b);

    for (int n_start = 0; n_start < N; n_start += slice_n) {
        const int n_cur = (n_start + slice_n <= N) ? slice_n : (N - n_start);
        cudaError_t err = launch_nemo_exl3_reconstruct_mxfp4_nk_slice(
            trellis, wq, wsc, K, N, n_start, n_cur, bits_x2, stream);
        if (err != cudaSuccess) return err;
        if (mode == 2) launch_mxfp4_dense_prefill_2t(xq0, xs0, xq1, xs1, wq, wsc, ybf, T, n_cur, K, 1.0f, stream);
        else           launch_mxf8f6f4_dense_prefill(xq0, xs0, wq, wsc, ybf, T, n_cur, K, 1.0f, stream);
        const int nb_out = n_cur >> 7;
        const dim3 g_ep(static_cast<unsigned>((nb_out + 7) / 8), static_cast<unsigned>(T));
        nemo_exl3_post_had_svh_bf16_to_f16_kernel<<<g_ep, 256, 0, stream>>>(
            ybf, (svh != nullptr) ? (svh + n_start) : nullptr, Y + n_start,
            T, n_cur, static_cast<int64_t>(N), post_sc, ep_i, epilogue_param, inv_ep);
    }
    return cudaGetLastError();
}

// ============================================================================
// Wave N8-P1: Zero-FP64 + Horizontally-Batched + PDL EXL3 -> MXFP4 1T Dense Prefill
//   - Eliminates 1/64-rate FP64 `double / 6.0` in X-quant & W-reconstruct (0 FP64 ops in SASS!)
//   - 8x uint32_t int8 loads in W-reconstruct (`40 regs`, 0 B spills!)
//   - True horizontal batching across up to 8 projections (`{Q,K,V}`, `{q,k,v,z}`, `{latent_down,shared_w1}`)
//     including mixed `bits_x2` and per-projection `CLAMPED_RELU2` epilogue (`34.0 KiB` SMEM, 2 CTAs/SM, 0 B spills!)
// ============================================================================
struct NemoN8BatchedMxfp4ProjDesc {
    const uint16_t* trellis[8];
    const __half*   svh[8];
    __half*         Y[8];
    int             N[8];
    int             chunk_off[9]; // Prefix sum of `N[p] >> 7`
    int             proj_a_idx[8];
    int             epilogue[8];  // 0=NONE, 1=CLAMPED_RELU2
    float           clamp_c[8];
    float           inv_clamp_c[8];
    int             num_projs;
};

struct NemoN8BatchedMxfp4XPtrs {
    const uint32_t* xq[4];
    const uint8_t*  xsc[4];
};

// Step 1a (N8-P1): 0-SMEM 8-row suh-cached Zero-FP64 PDL `X * suh * H_128 -> MXFP4` (1 aligned u32 store / 4 scales)
static __global__ __launch_bounds__(256)
void nemo_n8_had_128_quant_mxfp4_1t_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ suh,
    uint32_t*     __restrict__ X_q4, // [M, K/8]
    uint8_t*      __restrict__ X_sc, // [M, K/32]
    int M, int K
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    using namespace kernels::mxfp4;
    pdl_wait();
    const int row0 = static_cast<int>(blockIdx.y) * 8;
    const int blk  = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (row0 >= M || blk >= (K >> 7)) {
        pdl_trigger();
        return;
    }

    const int col = blk * 128;
    float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
    if (suh != nullptr) load4_f32(suh + col, lane, s0, s1, s2, s3);

    const int sub      = lane >> 3;
    const int sl       = lane & 7;
    const size_t gk    = static_cast<size_t>(blk * 4 + sub);
    const size_t k_u32 = static_cast<size_t>(K >> 3);
    const size_t k_s32 = static_cast<size_t>(K >> 7);
    uint32_t* const X_s32 = reinterpret_cast<uint32_t*>(X_sc);

    const int r_end = min(M, row0 + 8);
    for (int row = row0; row < r_end; ++row) {
        float x0, x1, x2, x3;
        load4_f32(X + static_cast<size_t>(row) * K + col, lane, x0, x1, x2, x3);
        if (suh != nullptr) {
            x0 *= s0; x1 *= s1; x2 *= s2; x3 *= s3;
        }
        had_128_warp_f32(x0, x1, x2, x3, lane, kHad128Scale);

        float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const uint8_t sc    = nemo_n8_ue8m0_from_amax_e2m1_fast(amax);
        const float inv_sc  = (amax > 0.0f) ? ue8m0_inv_to_f32_dev(sc) : 0.0f;
        const uint32_t b01  = quant_e2m1x2_nodeq(x0 * inv_sc, x1 * inv_sc);
        const uint32_t b23  = quant_e2m1x2_nodeq(x2 * inv_sc, x3 * inv_sc);
        const uint32_t lo16 = b01 | (b23 << 8);
        const uint32_t hi16 = __shfl_xor_sync(0xffffffffu, lo16, 1);
        if ((sl & 1) == 0) {
            X_q4[static_cast<size_t>(row) * k_u32 + gk * 4ULL + (sl >> 1)] = lo16 | (hi16 << 16);
        }
        const uint32_t sc0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc), 0);
        const uint32_t sc1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc), 8);
        const uint32_t sc2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc), 16);
        const uint32_t sc3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc), 24);
        if (lane == 0) {
            X_s32[static_cast<size_t>(row) * k_s32 + static_cast<size_t>(blk)] =
                (sc0 & 0xFFu) | ((sc1 & 0xFFu) << 8) | ((sc2 & 0xFFu) << 16) | ((sc3 & 0xFFu) << 24);
        }
    }
    pdl_trigger();
}

// Step 1b (N8-P1): Batched 0-SMEM Zero-FP64 PDL X-quant reading X[row] ONCE across up to 4 unique suh pointers!
static __global__ __launch_bounds__(256)
void nemo_n8_had_128_quant_mxfp4_1t_batched_kernel(
    const __half* __restrict__ X,
    BatchedMxfp4QuantDesc desc,
    int M, int K
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    using namespace kernels::mxfp4;
    pdl_wait();
    const int row0 = static_cast<int>(blockIdx.y) * 8;
    const int blk  = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (row0 >= M || blk >= (K >> 7)) {
        pdl_trigger();
        return;
    }

    const int col = blk * 128;
    float s0[4], s1[4], s2[4], s3[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (p < desc.n_uniq && desc.suh[p] != nullptr) {
            load4_f32(desc.suh[p] + col, lane, s0[p], s1[p], s2[p], s3[p]);
        } else {
            s0[p] = s1[p] = s2[p] = s3[p] = 1.0f;
        }
    }

    const int sub      = lane >> 3;
    const int sl       = lane & 7;
    const size_t gk    = static_cast<size_t>(blk * 4 + sub);
    const size_t k_u32 = static_cast<size_t>(K >> 3);
    const size_t k_s32 = static_cast<size_t>(K >> 7);

    const int r_end = min(M, row0 + 8);
    for (int row = row0; row < r_end; ++row) {
        float bx0, bx1, bx2, bx3;
        load4_f32(X + static_cast<size_t>(row) * K + col, lane, bx0, bx1, bx2, bx3);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p >= desc.n_uniq) break;
            float x0 = bx0 * s0[p], x1 = bx1 * s1[p], x2 = bx2 * s2[p], x3 = bx3 * s3[p];
            had_128_warp_f32(x0, x1, x2, x3, lane, kHad128Scale);
            float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const uint8_t sc    = nemo_n8_ue8m0_from_amax_e2m1_fast(amax);
            const float inv_sc  = (amax > 0.0f) ? ue8m0_inv_to_f32_dev(sc) : 0.0f;
            const uint32_t b01  = quant_e2m1x2_nodeq(x0 * inv_sc, x1 * inv_sc);
            const uint32_t b23  = quant_e2m1x2_nodeq(x2 * inv_sc, x3 * inv_sc);
            const uint32_t lo16 = b01 | (b23 << 8);
            const uint32_t hi16 = __shfl_xor_sync(0xffffffffu, lo16, 1);
            if ((sl & 1) == 0) {
                desc.xq[p][static_cast<size_t>(row) * k_u32 + gk * 4ULL + (sl >> 1)] = lo16 | (hi16 << 16);
            }
            const uint32_t sc0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc), 0);
            const uint32_t sc1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc), 8);
            const uint32_t sc2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc), 16);
            const uint32_t sc3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc), 24);
            if (lane == 0) {
                reinterpret_cast<uint32_t*>(desc.xsc[p])[static_cast<size_t>(row) * k_s32 + static_cast<size_t>(blk)] =
                    (sc0 & 0xFFu) | ((sc1 & 0xFFu) << 8) | ((sc2 & 0xFFu) << 16) | ((sc3 & 0xFFu) << 24);
            }
        }
    }
    pdl_trigger();
}

// Step 2a (N8-P1): Zero-FP64 40-reg PDL EXL3 -> MXFP4 single-projection slice reconstruction
template <int BITS_X2>
static __global__ __launch_bounds__(256)
void nemo_n8_reconstruct_mxfp4_nk_slice_kernel(
    const uint16_t* __restrict__ trellis,
    uint32_t*       __restrict__ W_q4,   // [N_slice, K/8]
    uint8_t*        __restrict__ W_sc,   // [N_slice, K/32]
    int n_tiles_full, int n_tile_offset, int K
) {
    using namespace kernels::exl3::detail;
    using namespace kernels::mxfp4;
    static_assert(BITS_X2 >= 4 && BITS_X2 <= 10, "nemo_n8_reconstruct supports bits_x2 in [4..10]");
    constexpr int kTileU16  = 8 * BITS_X2;
    constexpr int kTileU32  = 4 * BITS_X2;
    constexpr int kWarpInt4 = 2 * BITS_X2;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kb   = static_cast<int>(blockIdx.y);
    const int nb   = static_cast<int>(blockIdx.x);

    __shared__ uint32_t s_packed[8][2][kTileU32];
    __shared__ uint32_t s_out[32][36];

    const uint16_t* gp = trellis +
        (static_cast<size_t>(kb * 8 + warp) * n_tiles_full + n_tile_offset + nb * 2) * kTileU16;
    if (lane < kWarpInt4) {
        reinterpret_cast<int4*>(s_packed[warp])[lane] = reinterpret_cast<const int4*>(gp)[lane];
    }
    __syncwarp();

    const DqLaneMeta<BITS_X2> meta(lane);
    const int col0    = lane >> 2;
    const int k_u16_0 = warp * 8 + (lane & 3);
    const int k_u16_1 = k_u16_0 + 4;

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        dq_extract_w8<BITS_X2>(s_packed[warp][ni], meta, w0, w1, w2, w3, w4, w5, w6, w7);
        const uint32_t p01 = decode_mul1_i8_pair_u16(w0, w1);
        const uint32_t p23 = decode_mul1_i8_pair_u16(w2, w3);
        const uint32_t p45 = decode_mul1_i8_pair_u16(w4, w5);
        const uint32_t p67 = decode_mul1_i8_pair_u16(w6, w7);

        const int row_n0 = ni * 16 + col0;
        const int row_n1 = row_n0 + 8;
        uint16_t* d0 = reinterpret_cast<uint16_t*>(s_out[row_n0]);
        uint16_t* d1 = reinterpret_cast<uint16_t*>(s_out[row_n1]);
        d0[k_u16_0] = static_cast<uint16_t>(p01);
        d0[k_u16_1] = static_cast<uint16_t>(p23);
        d1[k_u16_0] = static_cast<uint16_t>(p45);
        d1[k_u16_1] = static_cast<uint16_t>(p67);
    }
    __syncthreads();

    if (tid < 128) {
        const int row_n = tid >> 2;
        const int g     = tid & 3;
        const uint32_t* src_u32 = s_out[row_n] + g * 8;
        uint32_t u[8];
        int iamax = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t v = src_u32[k];
            u[k] = v;
            const int a0 = abs(static_cast<int>(static_cast<int8_t>(v & 0xFFu)));
            const int a1 = abs(static_cast<int>(static_cast<int8_t>((v >> 8) & 0xFFu)));
            const int a2 = abs(static_cast<int>(static_cast<int8_t>((v >> 16) & 0xFFu)));
            const int a3 = abs(static_cast<int>(static_cast<int8_t>((v >> 24) & 0xFFu)));
            iamax = max(iamax, max(max(a0, a1), max(a2, a3)));
        }
        const uint8_t sc   = nemo_n8_ue8m0_from_iamax_i8(iamax);
        const float inv_sc = (iamax > 0) ? ue8m0_inv_to_f32_dev(sc) : 0.0f;
        uint32_t q[4];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t lo = u[w * 2 + 0];
            const uint32_t hi = u[w * 2 + 1];
            const uint32_t b0 = quant_e2m1x2_nodeq(
                static_cast<float>(static_cast<int8_t>(lo & 0xFFu)) * inv_sc,
                static_cast<float>(static_cast<int8_t>((lo >> 8) & 0xFFu)) * inv_sc);
            const uint32_t b1 = quant_e2m1x2_nodeq(
                static_cast<float>(static_cast<int8_t>((lo >> 16) & 0xFFu)) * inv_sc,
                static_cast<float>(static_cast<int8_t>((lo >> 24) & 0xFFu)) * inv_sc);
            const uint32_t b2 = quant_e2m1x2_nodeq(
                static_cast<float>(static_cast<int8_t>(hi & 0xFFu)) * inv_sc,
                static_cast<float>(static_cast<int8_t>((hi >> 8) & 0xFFu)) * inv_sc);
            const uint32_t b3 = quant_e2m1x2_nodeq(
                static_cast<float>(static_cast<int8_t>((hi >> 16) & 0xFFu)) * inv_sc,
                static_cast<float>(static_cast<int8_t>((hi >> 24) & 0xFFu)) * inv_sc);
            q[w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        pdl_wait();
        const size_t gn = static_cast<size_t>(nb * 32 + row_n);
        const size_t gk = static_cast<size_t>(kb * 4 + g);
        *reinterpret_cast<uint4*>(W_q4 + gn * static_cast<size_t>(K >> 3) + gk * 4ULL) =
            make_uint4(q[0], q[1], q[2], q[3]);
        W_sc[gn * static_cast<size_t>(K >> 5) + gk] = sc;
    } else {
        pdl_wait();
    }
    pdl_trigger();
}

// Step 2b (N8-P1): Horizontally-batched Zero-FP64 40-reg PDL EXL3 -> MXFP4 across uniform-bits_x2 projections!
template <int BITS_X2>
static __global__ __launch_bounds__(256)
void nemo_n8_reconstruct_mxfp4_nk_batched_kernel(
    NemoN8BatchedMxfp4ProjDesc desc,
    uint32_t* __restrict__ W_q4, // [ch_cur * 128, K/8]
    uint8_t*  __restrict__ W_sc, // [ch_cur * 128, K/32]
    int ch_start, int K
) {
    using namespace kernels::exl3::detail;
    using namespace kernels::mxfp4;
    static_assert(BITS_X2 >= 4 && BITS_X2 <= 10, "nemo_n8_reconstruct_batched supports bits_x2 in [4..10]");
    constexpr int kTileU16  = 8 * BITS_X2;
    constexpr int kTileU32  = 4 * BITS_X2;
    constexpr int kWarpInt4 = 2 * BITS_X2;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kb   = static_cast<int>(blockIdx.y);
    const int nb   = static_cast<int>(blockIdx.x);

    const int global_ch = ch_start + (nb >> 2);
    const uint16_t* trellis = desc.trellis[0];
    int n_tiles_full = desc.N[0] >> 4;
    int proj_ch0     = desc.chunk_off[0];
    if (desc.num_projs > 1) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            if (p < desc.num_projs && global_ch >= desc.chunk_off[p] && global_ch < desc.chunk_off[p + 1]) {
                trellis      = desc.trellis[p];
                n_tiles_full = desc.N[p] >> 4;
                proj_ch0     = desc.chunk_off[p];
            }
        }
    }
    const int local_nb = (global_ch - proj_ch0) * 4 + (nb & 3);

    __shared__ uint32_t s_packed[8][2][kTileU32];
    __shared__ uint32_t s_out[32][36];

    const uint16_t* gp = trellis +
        (static_cast<size_t>(kb * 8 + warp) * n_tiles_full + local_nb * 2) * kTileU16;
    if (lane < kWarpInt4) {
        reinterpret_cast<int4*>(s_packed[warp])[lane] = reinterpret_cast<const int4*>(gp)[lane];
    }
    __syncwarp();

    const DqLaneMeta<BITS_X2> meta(lane);
    const int col0    = lane >> 2;
    const int k_u16_0 = warp * 8 + (lane & 3);
    const int k_u16_1 = k_u16_0 + 4;

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        dq_extract_w8<BITS_X2>(s_packed[warp][ni], meta, w0, w1, w2, w3, w4, w5, w6, w7);
        const uint32_t p01 = decode_mul1_i8_pair_u16(w0, w1);
        const uint32_t p23 = decode_mul1_i8_pair_u16(w2, w3);
        const uint32_t p45 = decode_mul1_i8_pair_u16(w4, w5);
        const uint32_t p67 = decode_mul1_i8_pair_u16(w6, w7);

        const int row_n0 = ni * 16 + col0;
        const int row_n1 = row_n0 + 8;
        uint16_t* d0 = reinterpret_cast<uint16_t*>(s_out[row_n0]);
        uint16_t* d1 = reinterpret_cast<uint16_t*>(s_out[row_n1]);
        d0[k_u16_0] = static_cast<uint16_t>(p01);
        d0[k_u16_1] = static_cast<uint16_t>(p23);
        d1[k_u16_0] = static_cast<uint16_t>(p45);
        d1[k_u16_1] = static_cast<uint16_t>(p67);
    }
    __syncthreads();

    if (tid < 128) {
        const int row_n = tid >> 2;
        const int g     = tid & 3;
        const uint32_t* src_u32 = s_out[row_n] + g * 8;
        uint32_t u[8];
        int iamax = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t v = src_u32[k];
            u[k] = v;
            const int a0 = abs(static_cast<int>(static_cast<int8_t>(v & 0xFFu)));
            const int a1 = abs(static_cast<int>(static_cast<int8_t>((v >> 8) & 0xFFu)));
            const int a2 = abs(static_cast<int>(static_cast<int8_t>((v >> 16) & 0xFFu)));
            const int a3 = abs(static_cast<int>(static_cast<int8_t>((v >> 24) & 0xFFu)));
            iamax = max(iamax, max(max(a0, a1), max(a2, a3)));
        }
        const uint8_t sc   = nemo_n8_ue8m0_from_iamax_i8(iamax);
        const float inv_sc = (iamax > 0) ? ue8m0_inv_to_f32_dev(sc) : 0.0f;
        uint32_t q[4];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t lo = u[w * 2 + 0];
            const uint32_t hi = u[w * 2 + 1];
            const uint32_t b0 = quant_e2m1x2_nodeq(
                static_cast<float>(static_cast<int8_t>(lo & 0xFFu)) * inv_sc,
                static_cast<float>(static_cast<int8_t>((lo >> 8) & 0xFFu)) * inv_sc);
            const uint32_t b1 = quant_e2m1x2_nodeq(
                static_cast<float>(static_cast<int8_t>((lo >> 16) & 0xFFu)) * inv_sc,
                static_cast<float>(static_cast<int8_t>((lo >> 24) & 0xFFu)) * inv_sc);
            const uint32_t b2 = quant_e2m1x2_nodeq(
                static_cast<float>(static_cast<int8_t>(hi & 0xFFu)) * inv_sc,
                static_cast<float>(static_cast<int8_t>((hi >> 8) & 0xFFu)) * inv_sc);
            const uint32_t b3 = quant_e2m1x2_nodeq(
                static_cast<float>(static_cast<int8_t>((hi >> 16) & 0xFFu)) * inv_sc,
                static_cast<float>(static_cast<int8_t>((hi >> 24) & 0xFFu)) * inv_sc);
            q[w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        pdl_wait();
        const size_t gn = static_cast<size_t>(nb * 32 + row_n);
        const size_t gk = static_cast<size_t>(kb * 4 + g);
        *reinterpret_cast<uint4*>(W_q4 + gn * static_cast<size_t>(K >> 3) + gk * 4ULL) =
            make_uint4(q[0], q[1], q[2], q[3]);
        W_sc[gn * static_cast<size_t>(K >> 5) + gk] = sc;
    } else {
        pdl_wait();
    }
    pdl_trigger();
}

// Step 3 (N8-P1): Horizontally-Batched PDL `823 TF` MXFP4 GEMM (`BM=128, BN=128, BK=128`) +
// Exact FP32 Hadamard-128 + `svh` + per-proj `CLAMPED_RELU2` -> direct FP16 `Y[p]` (`34.0 KiB` SMEM, 2 CTAs/SM, 0 B spills!)
static __global__ __launch_bounds__(256, 2)
void nemo_n8_batched_mxfp4_had_epilogue_gemm_bm128_kernel(
    NemoN8BatchedMxfp4XPtrs      xptrs,
    const uint32_t* __restrict__ W_q4,   // [ch_cur * 128, K/8]
    const uint8_t*  __restrict__ W_sc,   // [ch_cur * 128, K/32]
    NemoN8BatchedMxfp4ProjDesc   desc,
    int M, int ch_cur, int ch_start, int K,
    float post_scale
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    using namespace kernels::mxfp4;

    pdl_wait();

    int n_idx, m_idx;
    l2_swizzle_2d(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, 8, n_idx, m_idx);
    const int m_block = m_idx * 128;
    const int n_block = n_idx * 128;
    const int N_slice = ch_cur * 128;
    if (m_block >= M || n_block >= N_slice) {
        pdl_trigger();
        return;
    }

    const int global_ch   = ch_start + n_idx;
    const __half* svh     = desc.svh[0];
    __half*       Y_out   = desc.Y[0];
    int           proj_N  = desc.N[0];
    int           proj_ch0 = desc.chunk_off[0];
    int           u_idx   = desc.proj_a_idx[0];
    int           ep_i    = desc.epilogue[0];
    float         clamp_c = desc.clamp_c[0];
    float         inv_cc  = desc.inv_clamp_c[0];
    if (desc.num_projs > 1) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            if (p < desc.num_projs && global_ch >= desc.chunk_off[p] && global_ch < desc.chunk_off[p + 1]) {
                svh      = desc.svh[p];
                Y_out    = desc.Y[p];
                proj_N   = desc.N[p];
                proj_ch0 = desc.chunk_off[p];
                u_idx    = desc.proj_a_idx[p];
                ep_i     = desc.epilogue[p];
                clamp_c  = desc.clamp_c[p];
                inv_cc   = desc.inv_clamp_c[p];
            }
        }
    }
    const uint32_t* X_q4 = xptrs.xq[0];
    const uint8_t*  X_sc = xptrs.xsc[0];
    if (desc.num_projs > 1) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (u == u_idx) {
                X_q4 = xptrs.xq[u];
                X_sc = xptrs.xsc[u];
            }
        }
    }
    const int local_n = (global_ch - proj_ch0) * 128;
    const int64_t ldy = static_cast<int64_t>(proj_N);
    if (svh != nullptr) svh += local_n;
    Y_out += local_n;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    union alignas(16) ShMemFused {
        struct {
            uint32_t a[2][128][16]; // 16,384 B
            uint32_t b[2][128][16]; // 16,384 B
            uint32_t sa[2][128];    //  1,024 B
            uint32_t sb[2][128];    //  1,024 B
        } k;                        // 34,816 B (34.0 KiB <= 48 KiB -> 2 CTAs/SM!)
        float ep[64][132];          // 33,792 B (2-pass exact FP32 Hadamard-128 epilogue!)
    };
    __shared__ alignas(16) ShMemFused sh;

    float dd[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            dd[mi][ni][0] = dd[mi][ni][1] = dd[mi][ni][2] = dd[mi][ni][3] = 0.0f;

    const int k_u32  = K >> 3;
    const int k_s4   = K >> 7;
    const int n_k128 = K >> 7;
    const uint32_t* X_s32 = reinterpret_cast<const uint32_t*>(X_sc);
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_sc);

    const int r64   = tid >> 2;
    const int c4    = (tid & 3) << 2;
    const int sw_c4 = c4 ^ (((r64 >> 1) & 3) << 2);
    const int mr0   = m_block + r64;
    const int mr1   = m_block + 64 + r64;
    const int nr0   = n_block + r64;
    const int nr1   = n_block + 64 + r64;
    const int mr0_b = (mr0 < M) ? 16 : 0;
    const int mr1_b = (mr1 < M) ? 16 : 0;
    const int nr0_b = (nr0 < N_slice) ? 16 : 0;
    const int nr1_b = (nr1 < N_slice) ? 16 : 0;

    const uint32_t* xp0 = X_q4 + static_cast<size_t>(mr0 < M ? mr0 : 0) * k_u32 + c4;
    const uint32_t* xp1 = X_q4 + static_cast<size_t>(mr1 < M ? mr1 : 0) * k_u32 + c4;
    const uint32_t* wp0 = W_q4 + static_cast<size_t>(nr0 < N_slice ? nr0 : 0) * k_u32 + c4;
    const uint32_t* wp1 = W_q4 + static_cast<size_t>(nr1 < N_slice ? nr1 : 0) * k_u32 + c4;

    const bool is_sa_thr = (tid < 128);
    const int  s_row     = tid & 127;
    const int  sg_row    = (is_sa_thr ? m_block : n_block) + s_row;
    const int  sg_lim    = is_sa_thr ? M : N_slice;
    const int  s_bytes   = (sg_row < sg_lim) ? 4 : 0;
    const uint32_t* sp   = (is_sa_thr ? X_s32 : W_s32) + static_cast<size_t>(sg_row < sg_lim ? sg_row : 0) * k_s4;

    auto issue_stage = [&](int stage, int k128) {
        const size_t ku = static_cast<size_t>(k128) << 4;
        cp_async_cg_16_pred(&sh.k.a[stage][r64][sw_c4],      xp0 + ku, mr0_b);
        cp_async_cg_16_pred(&sh.k.a[stage][64 + r64][sw_c4], xp1 + ku, mr1_b);
        cp_async_cg_16_pred(&sh.k.b[stage][r64][sw_c4],      wp0 + ku, nr0_b);
        cp_async_cg_16_pred(&sh.k.b[stage][64 + r64][sw_c4], wp1 + ku, nr1_b);
        if (is_sa_thr) cp_async_ca_4_pred(&sh.k.sa[stage][s_row], sp + k128, s_bytes);
        else           cp_async_ca_4_pred(&sh.k.sb[stage][s_row], sp + k128, s_bytes);
        kernels::mxfp4::cp_async_commit();
    };

    if (n_k128 > 0) {
        issue_stage(0, 0);
        kernels::mxfp4::cp_async_wait<0>();
        __syncthreads();
    }

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 64;
    const int n_wbase   = wn * 32;
    const int sa_off    = g + ((t & 1) << 3);

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; ++k128) {
        const int cur = k128 & 1;
        const int nxt = cur ^ 1;
        if (k128 + 1 < n_k128) issue_stage(nxt, k128 + 1);

        uint32_t sb[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) sb[ni] = sh.k.sb[cur][n_wbase + ni * 8 + g];
        uint32_t sa[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) sa[mi] = sh.k.sa[cur][m_wbase + mi * 16 + sa_off];

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int ko = kh << 3;
            uint32_t b[4][2];
            #pragma unroll
            for (int ni2 = 0; ni2 < 2; ++ni2) {
                const int ni0  = ni2 * 2;
                const int b_lr = n_wbase + ni2 * 16 + b_row_off;
                const int b_lc = (ko + b_sub) ^ (((b_lr >> 1) & 3) << 2);
                const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.b[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b[ni0][0]), "=r"(b[ni0][1]), "=r"(b[ni0 + 1][0]), "=r"(b[ni0 + 1][1]) : "r"(ab));
#else
                b[ni0][0] = b[ni0][1] = b[ni0 + 1][0] = b[ni0 + 1][1] = 0u;
#endif
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a[4];
                const int a_lr = m_wbase + mi * 16 + (lane & 15);
                const int a_lc = (ko + a_sub) ^ (((a_lr >> 1) & 3) << 2);
                const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.a[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(aa));
#else
                a[0] = a[1] = a[2] = a[3] = 0u;
#endif
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (kh == 0) mma_mxf4_ue8m0_m16n8k64<0>(dd[mi][ni], a, b[ni], sa[mi], sb[ni]);
                    else         mma_mxf4_ue8m0_m16n8k64<2>(dd[mi][ni], a, b[ni], sa[mi], sb[ni]);
                }
            }
        }
        if (k128 + 1 < n_k128) {
            kernels::mxfp4::cp_async_wait<0>();
            __syncthreads();
        }
    }

    pdl_trigger();

    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh != nullptr) load4_f32(svh, lane, sv0, sv1, sv2, sv3);

    #pragma unroll
    for (int half_p = 0; half_p < 2; ++half_p) {
        __syncthreads();
        #pragma unroll
        for (int mi_loc = 0; mi_loc < 2; ++mi_loc) {
            const int mi = half_p * 2 + mi_loc;
            const int r0 = wm * 32 + mi_loc * 16 + g;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col = n_wbase + ni * 8 + t * 2;
                *reinterpret_cast<float2*>(&sh.ep[r0][col]) = make_float2(dd[mi][ni][0], dd[mi][ni][1]);
                *reinterpret_cast<float2*>(&sh.ep[r1][col]) = make_float2(dd[mi][ni][2], dd[mi][ni][3]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int r_ep  = warp + rr * 8;
            const int r_loc = (r_ep < 32) ? (half_p * 32 + r_ep) : (64 + half_p * 32 + (r_ep - 32));
            const int mg    = m_block + r_loc;
            if (mg >= M) continue;
            float4 vf = reinterpret_cast<const float4*>(sh.ep[r_ep])[lane];
            had_128_warp_f32(vf.x, vf.y, vf.z, vf.w, lane, post_scale);
            if (svh != nullptr) {
                vf.x *= sv0; vf.y *= sv1; vf.z *= sv2; vf.w *= sv3;
            }
            if (ep_i == 1) {
                auto cl = [&](float v) -> float {
                    if (v <= 0.0f) return 0.0f;
                    const float tv = (clamp_c > 0.0f) ? (clamp_c * tanhf(v * inv_cc)) : v;
                    return tv * tv;
                };
                vf.x = cl(vf.x); vf.y = cl(vf.y); vf.z = cl(vf.z); vf.w = cl(vf.w);
            }
            store4_from_f32(Y_out + static_cast<size_t>(mg) * static_cast<size_t>(ldy), lane, vf.x, vf.y, vf.z, vf.w);
        }
    }
}

static inline cudaError_t launch_nemo_n8_reconstruct_mxfp4_slice(
    const uint16_t* trellis, uint32_t* W_q4, uint8_t* W_sc,
    int K, int N_full, int n_start, int n_cur, int bits_x2, bool enable_pdl, cudaStream_t stream
) {
    const dim3 grid(static_cast<unsigned>(n_cur / 32), static_cast<unsigned>(K / 128));
    const int n_tiles_full = N_full >> 4;
    const int n_tile_off   = n_start >> 4;
    return kernels::exl3::detail::dispatch_bits_x2(bits_x2, [&](auto btag) -> cudaError_t {
        constexpr int BX2 = decltype(btag)::value;
        if constexpr (BX2 >= 4 && BX2 <= 10) {
            return kernels::exl3::detail::launch_exl3_kernel(
                enable_pdl, grid, dim3(256), 0, stream,
                nemo_n8_reconstruct_mxfp4_nk_slice_kernel<BX2>,
                trellis, W_q4, W_sc, n_tiles_full, n_tile_off, K);
        }
        return cudaErrorInvalidValue;
    });
}

static inline cudaError_t launch_nemo_n8_reconstruct_mxfp4_batched(
    const NemoN8BatchedMxfp4ProjDesc& desc, uint32_t* W_q4, uint8_t* W_sc,
    int ch_start, int ch_cur, int K, int bits_x2, bool enable_pdl, cudaStream_t stream
) {
    const dim3 grid(static_cast<unsigned>(ch_cur * 4), static_cast<unsigned>(K / 128));
    return kernels::exl3::detail::dispatch_bits_x2(bits_x2, [&](auto btag) -> cudaError_t {
        constexpr int BX2 = decltype(btag)::value;
        if constexpr (BX2 >= 4 && BX2 <= 10) {
            return kernels::exl3::detail::launch_exl3_kernel(
                enable_pdl, grid, dim3(256), 0, stream,
                nemo_n8_reconstruct_mxfp4_nk_batched_kernel<BX2>,
                desc, W_q4, W_sc, ch_start, K);
        }
        return cudaErrorInvalidValue;
    });
}

static inline cudaError_t launch_nemo_n8_batched_mxfp4_gemm(
    const NemoN8BatchedMxfp4XPtrs& xptrs, const uint32_t* W_q4, const uint8_t* W_sc,
    const NemoN8BatchedMxfp4ProjDesc& desc, int M, int ch_cur, int ch_start, int K,
    float post_scale, bool enable_pdl, cudaStream_t stream
) {
    static std::atomic<bool> s_carveout_done{false};
    if (!s_carveout_done.load(std::memory_order_relaxed)) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(nemo_n8_batched_mxfp4_had_epilogue_gemm_bm128_kernel,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            s_carveout_done.store(true, std::memory_order_relaxed);
        }
    }
    const dim3 grid(static_cast<unsigned>(ch_cur), static_cast<unsigned>((M + 127) / 128));
    return kernels::exl3::detail::launch_exl3_kernel(
        enable_pdl, grid, dim3(256), 0, stream,
        nemo_n8_batched_mxfp4_had_epilogue_gemm_bm128_kernel,
        xptrs, W_q4, W_sc, desc, M, ch_cur, ch_start, K, post_scale);
}

static inline cudaError_t run_nemo_n8_mxfp4_dense_single_1t(
    const __half* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    __half* Y, int T, int K, int N, int bits_x2,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    Exl3Epilogue epilogue, float epilogue_param, bool skip_x_quant = false
) {
    if (T <= 0 || K <= 0 || N <= 0 || (K & 127) != 0 || (N & 127) != 0 ||
        bits_x2 < 4 || bits_x2 > 10 || !kernels::exl3::is_supported_bits_x2(bits_x2) || workspace == nullptr) {
        return cudaErrorInvalidValue;
    }
    const uintptr_t raw     = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
    const size_t pad        = static_cast<size_t>(aligned - raw);
    if (pad >= workspace_bytes) return cudaErrorInvalidValue;
    uint8_t* p = reinterpret_cast<uint8_t*>(aligned);
    size_t rem = workspace_bytes - pad;

    const size_t xq_b  = nemo_align256(static_cast<size_t>(T) * (K >> 1));
    const size_t xsc_b = nemo_align256(static_cast<size_t>(T) * (K >> 5));
    if (rem <= xq_b + xsc_b + (512ULL << 10)) return cudaErrorInvalidValue;
    uint32_t* xq0 = reinterpret_cast<uint32_t*>(p); p += xq_b;  rem -= xq_b;
    uint8_t*  xs0 = p;                              p += xsc_b; rem -= xsc_b;

    const bool enable_pdl = (kernels::exl3::dispatch_control().enable_pdl != 0);
    const float post_sc   = kernels::exl3::kMul1Int8Scale * kernels::exl3::kHad128Scale;

    if (!skip_x_quant) {
        const int n_blks = K >> 7;
        const dim3 g_q(static_cast<unsigned>((n_blks + 7) / 8), static_cast<unsigned>((T + 7) / 8));
        cudaError_t eq = kernels::exl3::detail::launch_exl3_kernel(
            enable_pdl, g_q, dim3(256), 0, stream,
            nemo_n8_had_128_quant_mxfp4_1t_kernel, X, suh, xq0, xs0, T, K);
        if (eq != cudaSuccess) return eq;
    }

    const size_t bytes_per_ch = 128ULL * ((static_cast<size_t>(K) >> 1) + (static_cast<size_t>(K) >> 5)) + 512ULL;
    int max_slice_ch = static_cast<int>(rem / bytes_per_ch);
    if (max_slice_ch < 1) return cudaErrorInvalidValue;
    if (max_slice_ch > 256) max_slice_ch = 256;
    const int total_ch = N >> 7;
    int slice_ch = total_ch;
    if (total_ch > max_slice_ch) {
        const int ns = (total_ch + max_slice_ch - 1) / max_slice_ch;
        slice_ch = (total_ch + ns - 1) / ns;
        if (slice_ch > max_slice_ch) slice_ch = max_slice_ch;
    }

    const size_t wq_b = nemo_align256(static_cast<size_t>(slice_ch * 128) * (K >> 1));
    uint32_t* wq  = reinterpret_cast<uint32_t*>(p);
    uint8_t*  wsc = p + wq_b;

    NemoN8BatchedMxfp4XPtrs xptrs{};
    xptrs.xq[0]  = xq0;
    xptrs.xsc[0] = xs0;
    NemoN8BatchedMxfp4ProjDesc pdesc{};
    pdesc.num_projs      = 1;
    pdesc.trellis[0]     = trellis;
    pdesc.svh[0]         = svh;
    pdesc.Y[0]           = Y;
    pdesc.N[0]           = N;
    pdesc.chunk_off[0]   = 0;
    pdesc.chunk_off[1]   = total_ch;
    pdesc.proj_a_idx[0]  = 0;
    pdesc.epilogue[0]    = (epilogue == Exl3Epilogue::CLAMPED_RELU2) ? 1 : 0;
    pdesc.clamp_c[0]     = epilogue_param;
    pdesc.inv_clamp_c[0] = (epilogue_param > 0.0f) ? (1.0f / epilogue_param) : 0.0f;

    for (int ch_start = 0; ch_start < total_ch; ch_start += slice_ch) {
        const int ch_cur = (ch_start + slice_ch <= total_ch) ? slice_ch : (total_ch - ch_start);
        cudaError_t er = launch_nemo_n8_reconstruct_mxfp4_slice(
            trellis, wq, wsc, K, N, ch_start * 128, ch_cur * 128, bits_x2, enable_pdl, stream);
        if (er != cudaSuccess) return er;
        cudaError_t eg = launch_nemo_n8_batched_mxfp4_gemm(
            xptrs, wq, wsc, pdesc, T, ch_cur, ch_start, K, post_sc, enable_pdl, stream);
        if (eg != cudaSuccess) return eg;
    }
    return cudaSuccess;
}

} // namespace

// ============================================================================
// EXL3 GEMM Launchers
// ============================================================================
cudaError_t exl3_mul1_gemm_f16_f16(
    const __half* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    __half* Y, int T, int K, int N, int bits_x2,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    Exl3Epilogue epilogue, float epilogue_param, bool force_decode_t64,
    uint32_t* fsk_done,
    bool narrow_bm64,
    const int32_t* d_active_T
) {
    const auto ep = to_exl3_epilogue(epilogue);
    if (d_active_T != nullptr && T >= 2 && T <= 16) {
        return kernels::exl3::exl3_mul1_gemm_decode<__half, __half, true>(
            X, trellis, suh, svh, Y, T, K, N, bits_x2,
            workspace, workspace_bytes, stream, nullptr, false, ep, epilogue_param, fsk_done, d_active_T);
    }
    if (force_decode_t64 && T <= 64) {
        return kernels::exl3::exl3_mul1_gemm_decode<__half, __half>(
            X, trellis, suh, svh, Y, T, K, N, bits_x2,
            workspace, workspace_bytes, stream, nullptr, false, ep, epilogue_param, fsk_done);
    }
    const int mxf4_pf = optc_nemo_exl3_mxfp4_prefill_mode();
    if (!force_decode_t64 && T > 64 && mxf4_pf > 0) {
        if (mxf4_pf == 1 && optc_nemo_n8_mxfp4_fast()) {
            cudaError_t emx = run_nemo_n8_mxfp4_dense_single_1t(
                X, trellis, suh, svh, Y, T, K, N, bits_x2,
                workspace, workspace_bytes, stream, epilogue, epilogue_param);
            if (emx == cudaSuccess) return cudaSuccess;
            if (emx != cudaErrorInvalidValue) return emx;
        }
        cudaError_t emx = run_exl3_mxfp4_dense_prefill_f16(
            X, trellis, suh, svh, Y, T, K, N, bits_x2,
            workspace, workspace_bytes, stream, epilogue, epilogue_param, mxf4_pf);
        if (emx == cudaSuccess) return cudaSuccess;
        if (emx != cudaErrorInvalidValue) return emx;
    }
    // Wave N7-5b: Narrow-N (`N <= 1536`, e.g. latent_down `N=768`) uses BM=64 (36 KB, 2 CTAs/SM -> 192 CTAs vs 96!)
    if (narrow_bm64 && T > 64 && N <= 1536 && bits_x2 <= 10 && K <= 24576 &&
        (K & 127) == 0 && (N & 127) == 0 && workspace != nullptr) {
        using namespace kernels::exl3;
        const uintptr_t raw     = reinterpret_cast<uintptr_t>(workspace);
        const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
        const size_t pad        = static_cast<size_t>(aligned - raw);
        const size_t xq_bytes   = align_up_256(static_cast<size_t>(T) * static_cast<size_t>(K));
        const size_t rs_bytes   = align_up_256(static_cast<size_t>(T) * sizeof(float));
        const size_t min_wq     = static_cast<size_t>(128) * static_cast<size_t>(K);
        if (pad < workspace_bytes && (workspace_bytes - pad) >= xq_bytes + rs_bytes + min_wq) {
            uint8_t* base = reinterpret_cast<uint8_t*>(aligned);
            int8_t* xq    = reinterpret_cast<int8_t*>(base);
            float*  rs    = reinterpret_cast<float*>(base + xq_bytes);
            int8_t* wq    = reinterpret_cast<int8_t*>(base + xq_bytes + rs_bytes);
            const size_t rem = (workspace_bytes - pad) - (xq_bytes + rs_bytes);
            cudaError_t err = had_128_quant_int8<__half>(X, xq, rs, suh, T, K, stream);
            if (err != cudaSuccess) return err;
            int max_slice_n = static_cast<int>((rem / static_cast<size_t>(K)) & ~127ULL);
            if (max_slice_n > 32768) max_slice_n = 32768;
            int slice_n = N;
            if (N > max_slice_n) {
                const int n_slices = (N + max_slice_n - 1) / max_slice_n;
                slice_n = (((N + n_slices - 1) / n_slices + 127) / 128) * 128;
                if (slice_n > max_slice_n) slice_n = max_slice_n;
            }
            const bool enable_pdl = (dispatch_control().enable_pdl != 0);
            const float w_scale_r = kMul1Int8Scale * kHad128Scale;
            const float inv_ep_p  = (epilogue_param > 0.0f) ? (1.0f / epilogue_param) : 0.0f;
            for (int n_start = 0; n_start < N; n_start += slice_n) {
                const int n_cur = (n_start + slice_n <= N) ? slice_n : (N - n_start);
                err = reconstruct_int8_nk_slice(trellis, wq, K, N, n_start, n_cur, bits_x2, stream);
                if (err != cudaSuccess) return err;
                const dim3 grid(n_cur / 128, (T + 63) / 64);
                err = detail::launch_exl3_kernel(
                    enable_pdl, grid, dim3(256), 0, stream,
                    detail::igemm_had_dequant_pdl_kernel<64, __half>,
                    xq, wq, Y + n_start, rs,
                    (svh != nullptr) ? (svh + n_start) : nullptr,
                    static_cast<const __half*>(nullptr),
                    w_scale_r, T, n_cur, K, static_cast<int64_t>(N),
                    ep, epilogue_param, inv_ep_p);
                if (err != cudaSuccess) return err;
            }
            return cudaSuccess;
        }
    }
    return kernels::exl3::exl3_mul1_gemm<__half, __half>(
        X, trellis, suh, svh, Y, T, K, N, bits_x2,
        workspace, workspace_bytes, stream, nullptr,
        kernels::exl3::PrefillMode::AUTO, ep, epilogue_param, fsk_done);
}

cudaError_t exl3_mul1_gemm_decode_f16_f32(
    const __half* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    float* Y, int T, int K, int N, int bits_x2,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    const int32_t* d_active_T
) {
    if (d_active_T != nullptr && T >= 2 && T <= 16) {
        return kernels::exl3::exl3_mul1_gemm_decode<__half, float, true>(
            X, trellis, suh, svh, Y, T, K, N, bits_x2, workspace, workspace_bytes, stream,
            nullptr, false, kernels::exl3::Exl3Epilogue::NONE, 16.0f, nullptr, d_active_T);
    }
    return kernels::exl3::exl3_mul1_gemm_decode<__half, float>(
        X, trellis, suh, svh, Y, T, K, N, bits_x2, workspace, workspace_bytes, stream);
}

cudaError_t exl3_mul1_gemm_decode_bf16_f32(
    const __nv_bfloat16* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    float* Y, int T, int K, int N, int bits_x2,
    void* workspace, size_t workspace_bytes, cudaStream_t stream
) {
    return kernels::exl3::exl3_mul1_gemm_decode<__nv_bfloat16, float>(
        X, trellis, suh, svh, Y, T, K, N, bits_x2, workspace, workspace_bytes, stream);
}

cudaError_t exl3_mul1_gemm_batched_proj_f16(
    const __half* X, const Exl3BatchedProjItemHalf* projs, int num_projs,
    int T, int K, void* workspace, size_t workspace_bytes,
    cudaStream_t stream, PrefillMode prefill_mode,
    const int32_t* d_active_T
) {
    const int mxf4_pf = optc_nemo_exl3_mxfp4_prefill_mode();
    // Wave N8-P1: Zero-FP64 + Horizontally-Batched + PDL EXL3->MXFP4 1T (`OPTC_NANO_N8_MXFP4_FAST`, default ON on sm_120+)
    if (T > 64 && mxf4_pf == 1 && optc_nemo_n8_mxfp4_fast() && prefill_mode != PrefillMode::FP16_TC &&
        num_projs > 0 && num_projs <= 8 && K > 0 && (K & 127) == 0 && workspace != nullptr) {
        bool all_ok      = true;
        bool uniform_bx2 = true;
        const int bx2_0  = projs[0].bits_x2;
        int total_N      = 0;
        NemoN8BatchedMxfp4ProjDesc pdesc{};
        BatchedMxfp4QuantDesc      qdesc{};
        pdesc.num_projs    = num_projs;
        pdesc.chunk_off[0] = 0;
        qdesc.n_uniq       = 0;
        bool batch_q_ok    = true;

        // Validate EVERY projection without premature break when n_uniq >= 4!
        for (int i = 0; i < num_projs; ++i) {
            if (projs[i].bias != nullptr || projs[i].N <= 0 || (projs[i].N & 127) != 0 ||
                projs[i].bits_x2 < 4 || projs[i].bits_x2 > 10 ||
                !kernels::exl3::is_supported_bits_x2(projs[i].bits_x2)) {
                all_ok = false;
                break;
            }
            if (projs[i].bits_x2 != bx2_0) uniform_bx2 = false;
            pdesc.trellis[i]     = projs[i].trellis;
            pdesc.svh[i]         = projs[i].svh;
            pdesc.Y[i]           = projs[i].Y;
            pdesc.N[i]           = projs[i].N;
            pdesc.epilogue[i]    = (projs[i].epilogue == Exl3Epilogue::CLAMPED_RELU2) ? 1 : 0;
            pdesc.clamp_c[i]     = projs[i].epilogue_param;
            pdesc.inv_clamp_c[i] = (projs[i].epilogue_param > 0.0f) ? (1.0f / projs[i].epilogue_param) : 0.0f;
            total_N             += projs[i].N;
            pdesc.chunk_off[i + 1] = total_N >> 7;
            if (batch_q_ok) {
                int found = -1;
                for (int u = 0; u < qdesc.n_uniq; ++u) {
                    if (qdesc.suh[u] == projs[i].suh) { found = u; break; }
                }
                if (found < 0) {
                    if (qdesc.n_uniq >= 4) {
                        batch_q_ok = false;
                    } else {
                        found = qdesc.n_uniq;
                        qdesc.suh[qdesc.n_uniq++] = projs[i].suh;
                    }
                }
                if (batch_q_ok) pdesc.proj_a_idx[i] = found;
            }
        }

        if (all_ok && batch_q_ok) {
            const uintptr_t raw     = reinterpret_cast<uintptr_t>(workspace);
            const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
            const size_t pad        = static_cast<size_t>(aligned - raw);
            const size_t xq_b       = nemo_align256(static_cast<size_t>(T) * (K >> 1));
            const size_t xsc_b      = nemo_align256(static_cast<size_t>(T) * (K >> 5));
            const size_t all_x_b    = static_cast<size_t>(qdesc.n_uniq) * (xq_b + xsc_b);
            if (pad < workspace_bytes && (workspace_bytes - pad) > all_x_b + (512ULL << 10)) {
                uint8_t* p = reinterpret_cast<uint8_t*>(aligned);
                size_t rem = (workspace_bytes - pad) - all_x_b;
                NemoN8BatchedMxfp4XPtrs xptrs{};
                for (int u = 0; u < qdesc.n_uniq; ++u) {
                    qdesc.xq[u]  = reinterpret_cast<uint32_t*>(p); p += xq_b;
                    qdesc.xsc[u] = p;                              p += xsc_b;
                    xptrs.xq[u]  = qdesc.xq[u];
                    xptrs.xsc[u] = qdesc.xsc[u];
                }
                const size_t bytes_per_ch = 128ULL * ((static_cast<size_t>(K) >> 1) + (static_cast<size_t>(K) >> 5)) + 512ULL;
                int max_slice_ch = static_cast<int>(rem / bytes_per_ch);
                if (max_slice_ch >= 1) {
                    if (max_slice_ch > 256) max_slice_ch = 256;
                    const bool enable_pdl = (kernels::exl3::dispatch_control().enable_pdl != 0);
                    const float post_sc   = kernels::exl3::kMul1Int8Scale * kernels::exl3::kHad128Scale;
                    const int n_blks      = K >> 7;
                    const dim3 g_q(static_cast<unsigned>((n_blks + 7) / 8), static_cast<unsigned>((T + 7) / 8));
                    cudaError_t eq = (qdesc.n_uniq == 1)
                        ? kernels::exl3::detail::launch_exl3_kernel(
                              enable_pdl, g_q, dim3(256), 0, stream,
                              nemo_n8_had_128_quant_mxfp4_1t_kernel,
                              X, qdesc.suh[0], qdesc.xq[0], qdesc.xsc[0], T, K)
                        : kernels::exl3::detail::launch_exl3_kernel(
                              enable_pdl, g_q, dim3(256), 0, stream,
                              nemo_n8_had_128_quant_mxfp4_1t_batched_kernel,
                              X, qdesc, T, K);
                    if (eq != cudaSuccess) return eq;

                    const int total_ch = total_N >> 7;
                    int slice_ch = total_ch;
                    if (total_ch > max_slice_ch) {
                        const int ns = (total_ch + max_slice_ch - 1) / max_slice_ch;
                        slice_ch = (total_ch + ns - 1) / ns;
                        if (slice_ch > max_slice_ch) slice_ch = max_slice_ch;
                    }
                    const size_t wq_b = nemo_align256(static_cast<size_t>(slice_ch * 128) * (K >> 1));
                    uint32_t* wq  = reinterpret_cast<uint32_t*>(p);
                    uint8_t*  wsc = p + wq_b;
                    const size_t ch_wq_u32 = 128ULL * static_cast<size_t>(K >> 3);
                    const size_t ch_wsc_u8 = 128ULL * static_cast<size_t>(K >> 5);

                    for (int ch_start = 0; ch_start < total_ch; ch_start += slice_ch) {
                        const int ch_cur = (ch_start + slice_ch <= total_ch) ? slice_ch : (total_ch - ch_start);
                        if (uniform_bx2) {
                            cudaError_t er = launch_nemo_n8_reconstruct_mxfp4_batched(
                                pdesc, wq, wsc, ch_start, ch_cur, K, bx2_0, enable_pdl, stream);
                            if (er != cudaSuccess) return er;
                        } else {
                            const int ch_end = ch_start + ch_cur;
                            for (int i = 0; i < num_projs; ++i) {
                                const int ov_beg = (ch_start > pdesc.chunk_off[i]) ? ch_start : pdesc.chunk_off[i];
                                const int ov_end = (ch_end   < pdesc.chunk_off[i + 1]) ? ch_end : pdesc.chunk_off[i + 1];
                                if (ov_beg >= ov_end) continue;
                                const int loc_n_beg = (ov_beg - pdesc.chunk_off[i]) * 128;
                                const int loc_n_cur = (ov_end - ov_beg) * 128;
                                const size_t dst_ch = static_cast<size_t>(ov_beg - ch_start);
                                cudaError_t er = launch_nemo_n8_reconstruct_mxfp4_slice(
                                    projs[i].trellis,
                                    wq  + dst_ch * ch_wq_u32,
                                    wsc + dst_ch * ch_wsc_u8,
                                    K, projs[i].N, loc_n_beg, loc_n_cur, projs[i].bits_x2, enable_pdl, stream);
                                if (er != cudaSuccess) return er;
                            }
                        }
                        cudaError_t eg = launch_nemo_n8_batched_mxfp4_gemm(
                            xptrs, wq, wsc, pdesc, T, ch_cur, ch_start, K, post_sc, enable_pdl, stream);
                        if (eg != cudaSuccess) return eg;
                    }
                    return cudaSuccess;
                }
            }
        }
        if (all_ok) {
            const __half* last_suh = nullptr;
            bool has_quant = false;
            for (int i = 0; i < num_projs; ++i) {
                const bool reuse_x = has_quant && (projs[i].suh == last_suh);
                cudaError_t emx = run_nemo_n8_mxfp4_dense_single_1t(
                    X, projs[i].trellis, projs[i].suh, projs[i].svh, projs[i].Y,
                    T, K, projs[i].N, projs[i].bits_x2, workspace, workspace_bytes,
                    stream, projs[i].epilogue, projs[i].epilogue_param, reuse_x);
                if (emx == cudaErrorInvalidValue) { all_ok = false; break; }
                if (emx != cudaSuccess) return emx;
                last_suh = projs[i].suh;
                has_quant = true;
            }
            if (all_ok) return cudaSuccess;
        }
    }

    if (T > 64 && mxf4_pf > 0 && prefill_mode != PrefillMode::FP16_TC) {
        bool all_ok = (num_projs > 0 && num_projs <= 8);
        for (int i = 0; i < num_projs; ++i) {
            if (projs[i].bias != nullptr || (projs[i].N & 127) != 0 ||
                projs[i].bits_x2 < 4 || projs[i].bits_x2 > 10) { all_ok = false; break; }
        }
        if (all_ok && mxf4_pf == 1 && (K & 127) == 0 && workspace != nullptr) {
            // Fast 1-read batched X-quant across up to 4 unique suh pointers!
            BatchedMxfp4QuantDesc qdesc{};
            int proj_uidx[8];
            int n_uniq = 0;
            bool batch_quant_ok = true;
            for (int i = 0; i < num_projs; ++i) {
                int found = -1;
                for (int u = 0; u < n_uniq; ++u) {
                    if (qdesc.suh[u] == projs[i].suh) { found = u; break; }
                }
                if (found < 0) {
                    if (n_uniq >= 4) { batch_quant_ok = false; break; }
                    found = n_uniq;
                    qdesc.suh[n_uniq++] = projs[i].suh;
                }
                proj_uidx[i] = found;
            }
            const uintptr_t raw     = reinterpret_cast<uintptr_t>(workspace);
            const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
            const size_t pad        = static_cast<size_t>(aligned - raw);
            const size_t xq_b       = nemo_align256(static_cast<size_t>(T) * (K >> 1));
            const size_t xsc_b      = nemo_align256(static_cast<size_t>(T) * (K >> 5));
            const size_t all_x_b    = static_cast<size_t>(n_uniq) * (xq_b + xsc_b);
            if (batch_quant_ok && pad < workspace_bytes && (workspace_bytes - pad) > all_x_b + (2ULL << 20)) {
                uint8_t* p = reinterpret_cast<uint8_t*>(aligned);
                size_t rem = workspace_bytes - pad;
                qdesc.n_uniq = n_uniq;
                for (int u = 0; u < n_uniq; ++u) {
                    qdesc.xq[u]  = reinterpret_cast<uint32_t*>(p); p += xq_b;
                    qdesc.xsc[u] = p;                              p += xsc_b;
                }
                rem -= all_x_b;
                const int n_blks = K >> 7;
                const dim3 g_q(static_cast<unsigned>((n_blks + 7) / 8), static_cast<unsigned>((T + 7) / 8));
                if (n_uniq == 1) {
                    nemo_exl3_had_128_quant_mxfp4_1t_kernel<<<g_q, 256, 0, stream>>>(
                        X, qdesc.suh[0], qdesc.xq[0], qdesc.xsc[0], T, K);
                } else {
                    nemo_exl3_had_128_quant_mxfp4_1t_batched_kernel<<<g_q, 256, 0, stream>>>(
                        X, qdesc, T, K);
                }
                const float post_sc = kernels::exl3::kMul1Int8Scale * kernels::exl3::kHad128Scale;
                const size_t bytes_per_n = (static_cast<size_t>(K) >> 1) + (static_cast<size_t>(K) >> 5) + 64ULL;
                int max_slice_n = static_cast<int>((rem / bytes_per_n) & ~127ULL);
                if (max_slice_n >= 128) {
                    if (max_slice_n > 32768) max_slice_n = 32768;
                    for (int i = 0; i < num_projs; ++i) {
                        const int u   = proj_uidx[i];
                        const int N_i = projs[i].N;
                        int slice_n   = N_i;
                        if (N_i > max_slice_n) {
                            const int ns = (N_i + max_slice_n - 1) / max_slice_n;
                            slice_n = (((N_i + ns - 1) / ns + 127) / 128) * 128;
                            if (slice_n > max_slice_n) slice_n = max_slice_n;
                        }
                        const size_t wq_b = nemo_align256(static_cast<size_t>(slice_n) * (K >> 1));
                        uint32_t* wq  = reinterpret_cast<uint32_t*>(p);
                        uint8_t*  wsc = p + wq_b;
                        const int ep_i = (projs[i].epilogue == Exl3Epilogue::CLAMPED_RELU2) ? 1 : 0;
                        const float inv_ep = (projs[i].epilogue_param > 0.0f) ? (1.0f / projs[i].epilogue_param) : 0.0f;
                        for (int n_start = 0; n_start < N_i; n_start += slice_n) {
                            const int n_cur = (n_start + slice_n <= N_i) ? slice_n : (N_i - n_start);
                            cudaError_t err = launch_nemo_exl3_reconstruct_mxfp4_nk_slice(
                                projs[i].trellis, wq, wsc, K, N_i, n_start, n_cur, projs[i].bits_x2, stream);
                            if (err != cudaSuccess) return err;
                            const dim3 grid(static_cast<unsigned>(n_cur / 128), static_cast<unsigned>((T + 127) / 128));
                            nemo_exl3_mxfp4_had_epilogue_gemm_bm128_kernel<<<grid, 256, 0, stream>>>(
                                qdesc.xq[u], qdesc.xsc[u], wq, wsc,
                                (projs[i].svh != nullptr) ? (projs[i].svh + n_start) : nullptr,
                                projs[i].Y + n_start, T, n_cur, K, static_cast<int64_t>(N_i),
                                post_sc, ep_i, projs[i].epilogue_param, inv_ep);
                        }
                    }
                    return cudaGetLastError();
                }
            }
        }
        if (all_ok) {
            const __half* last_suh = nullptr;
            bool has_quant = false;
            for (int i = 0; i < num_projs; ++i) {
                const bool reuse_x = has_quant && (projs[i].suh == last_suh);
                cudaError_t emx = run_exl3_mxfp4_dense_prefill_f16(
                    X, projs[i].trellis, projs[i].suh, projs[i].svh, projs[i].Y,
                    T, K, projs[i].N, projs[i].bits_x2, workspace, workspace_bytes,
                    stream, projs[i].epilogue, projs[i].epilogue_param, mxf4_pf,
                    /*skip_x_quant=*/reuse_x);
                if (emx == cudaErrorInvalidValue) { all_ok = false; break; }
                if (emx != cudaSuccess) return emx;
                last_suh = projs[i].suh;
                has_quant = true;
            }
            if (all_ok) return cudaSuccess;
        }
    }
    kernels::exl3::Exl3BatchedProjItem<__half> items[8];
    const int n_copy = (num_projs > 8) ? 8 : num_projs;
    for (int i = 0; i < n_copy; ++i) {
        items[i].trellis        = projs[i].trellis;
        items[i].suh            = projs[i].suh;
        items[i].svh            = projs[i].svh;
        items[i].bias           = projs[i].bias;
        items[i].Y              = projs[i].Y;
        items[i].N              = projs[i].N;
        items[i].bits_x2        = projs[i].bits_x2;
        items[i].epilogue       = to_exl3_epilogue(projs[i].epilogue);
        items[i].epilogue_param = projs[i].epilogue_param;
    }
    if (d_active_T != nullptr && T >= 2 && T <= 16) {
        return kernels::exl3::exl3_mul1_gemm_batched_proj<__half, __half, true>(
            X, items, n_copy, T, K, workspace, workspace_bytes, stream, to_exl3_prefill_mode(prefill_mode), d_active_T);
    }
    return kernels::exl3::exl3_mul1_gemm_batched_proj<__half, __half>(
        X, items, n_copy, T, K, workspace, workspace_bytes, stream, to_exl3_prefill_mode(prefill_mode));
}

bool exl3_i8reg_active_for_slots(int max_slots) noexcept {
    const auto& ctrl = kernels::exl3::dispatch_control();
    if (!kernels::exl3::detail::optc_exl3_i8reg_enabled(ctrl.moe_i8reg_mode)) return false;
    const int min_slots = kernels::exl3::detail::optc_exl3_i8reg_min_slots(ctrl.moe_i8reg_min_slots);
    return (max_slots >= min_slots && max_slots <= 2048);
}

cudaError_t exl3_mul1_moe_csr_gemm_f16(
    const __half* X, const Exl3ExpertWeights& weights, const Exl3MoeCsrDesc& csr,
    __half* Y, int max_slots, int K, int N, int bits_x2,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    Exl3Epilogue epilogue, float epilogue_param, bool x_is_pre_rotated,
    const Exl3ExpertWeights* next_suh_weights, float* out_row_amax, const float* in_row_amax,
    int moe_w2_prefill_mode_ovr, bool* out_amax_emitted, bool allow_i8reg
) {
    if (out_amax_emitted != nullptr) *out_amax_emitted = false;
    const auto w_k   = to_exl3_expert_weights(weights);
    const auto csr_k = to_exl3_moe_csr(csr);
    kernels::exl3::Exl3ExpertWeights next_k{};
    const kernels::exl3::Exl3ExpertWeights* next_ptr = nullptr;
    if (next_suh_weights != nullptr) {
        next_k = to_exl3_expert_weights(*next_suh_weights);
        next_ptr = &next_k;
    }

    // Wave N8-P3: Fast BM=64 MoE prefill input_had (K=768) & L2-streaming W2 quant_tile_win (`OPTC_NANO_N8_MOE_HAD_FAST`, default ON)
    if (optc_nemo_n8_moe_had_fast() &&
        csr.max_active > 0 && max_slots >= 2048 && K > 0 && N > 0 &&
        (K & 127) == 0 && (N & 127) == 0 &&
        bits_x2 <= 10 && kernels::exl3::is_supported_bits_x2(bits_x2) && workspace != nullptr) {
        using namespace kernels::exl3;
        const auto& ctrl = dispatch_control();
        const int tc_mode_top = ctrl.moe_prefill_tc_mode;
        const bool use_rows8_top = (max_slots <= csr.max_active * 4);
        const uintptr_t raw     = reinterpret_cast<uintptr_t>(workspace);
        const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
        const size_t pad        = static_cast<size_t>(aligned - raw);
        const size_t ws_rem_top = (pad < workspace_bytes) ? (workspace_bytes - pad) : 0ULL;
        const auto plan_probe   = detail::choose_moe_sk_plan(K, N, csr.max_active, max_slots, ws_rem_top, ctrl.enable_cluster_sk);
        const bool tc_elig_top  = (plan_probe.sk == 1 && tc_mode_top != 0) &&
                                  ((tc_mode_top == 1) || (tc_mode_top < 0 && !use_rows8_top && max_slots >= 2048));
        if (tc_elig_top && pad < workspace_bytes) {
            {
                uint8_t* ws_base        = reinterpret_cast<uint8_t*>(aligned);
                const size_t ws_rem     = ws_rem_top;
                const int max_tiles     = csr.max_active + (max_slots / 64);
                const size_t wl_bytes   = align_up_256(16ULL + static_cast<size_t>(max_tiles) * sizeof(detail::MoeTileWork));
                const size_t xq_bytes   = align_up_256(static_cast<size_t>(max_slots) * static_cast<size_t>(K));
                const size_t sc_bytes   = align_up_256(static_cast<size_t>(max_slots) * sizeof(float));
                const bool enable_pdl   = (ctrl.enable_pdl != 0);
                const bool l2_evict     = detail::optc_exl3_moe_l2_evict_first_enabled();
                const auto ep_k         = to_exl3_epilogue(epilogue);
                const float inv_ep_p    = (epilogue_param > 0.0f) ? (1.0f / epilogue_param) : 0.0f;

                detail::Exl3PostHadDesc post_had{};
                if (next_ptr != nullptr && (next_ptr->suh_base != nullptr || next_ptr->suh_ptrs != nullptr)) {
                    post_had.suh_base = next_ptr->suh_base;
                    post_had.suh_ptrs = next_ptr->suh_ptrs;
                    post_had.enabled  = 1;
                }

                auto launch_bm64_pq = [&](auto ph_tag, int8_t* xq_p, float* sc_p,
                                          int32_t* d_tot, detail::MoeTileWork* d_wk, dim3 grid, int tile_beg) -> cudaError_t {
                    constexpr bool PH = decltype(ph_tag)::value;
                    return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
                        constexpr int BX2 = decltype(tag)::value;
                        if constexpr (BX2 <= 10) {
                            auto kfn = detail::exl3_mul1_moe_csr_i8tc_bm64_kernel<BX2, true, PH, __half>;
                            static std::atomic<bool> carveout_done{false};
                            if (!carveout_done.load(std::memory_order_relaxed)) {
                                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                                if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
                                    cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                         cudaSharedmemCarveoutMaxShared);
                                    carveout_done.store(true, std::memory_order_relaxed);
                                }
                            }
                            return detail::launch_exl3_kernel(
                                enable_pdl, grid, dim3(256), 0, stream,
                                kfn,
                                xq_p, static_cast<const __half*>(nullptr), sc_p, static_cast<float*>(nullptr),
                                w_k, csr_k, d_tot, d_wk, Y,
                                K, N, tile_beg, ep_k, epilogue_param, inv_ep_p, post_had,
                                out_row_amax, in_row_amax, l2_evict);
                        }
                        return cudaErrorInvalidValue;
                    });
                };

                // Case 1 (W1): 1.5 KiB-SMEM K=768 tile-driven input_had_i8 (0 binary search, CTA-shared s_suh, 48 warps/SM)
                if (!x_is_pre_rotated && K == 768 && ws_rem >= wl_bytes + sc_bytes + xq_bytes) {
                    int32_t* d_total_tiles      = reinterpret_cast<int32_t*>(ws_base);
                    detail::MoeTileWork* d_work = reinterpret_cast<detail::MoeTileWork*>(ws_base + 16ULL);
                    float*   scale_buf          = reinterpret_cast<float*>(ws_base + wl_bytes);
                    int8_t*  x_q_buf            = reinterpret_cast<int8_t*>(ws_base + wl_bytes + sc_bytes);

                    cudaError_t ew = detail::launch_exl3_kernel(
                        enable_pdl, dim3(1), dim3(512), 0, stream,
                        detail::build_moe_tile_worklist_kernel<64>,
                        csr_k, d_total_tiles, d_work, max_tiles, out_row_amax,
                        static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), 0, 0);
                    if (ew != cudaSuccess) return ew;

                    cudaError_t eq = detail::launch_exl3_kernel(
                        enable_pdl, dim3(static_cast<unsigned>(max_tiles * 2)), dim3(256), 0, stream,
                        nemo_n8_moe_csr_input_had_i8_k768_tile_kernel<64>,
                        X, w_k, csr_k, d_total_tiles, d_work, x_q_buf, scale_buf);
                    if (eq != cudaSuccess) return eq;

                    const dim3 grid(static_cast<unsigned>(N >> 7), static_cast<unsigned>(max_tiles), 1);
                    cudaError_t eg = post_had.enabled
                        ? launch_bm64_pq(std::true_type{},  x_q_buf, scale_buf, d_total_tiles, d_work, grid, -1)
                        : launch_bm64_pq(std::false_type{}, x_q_buf, scale_buf, d_total_tiles, d_work, grid, -1);
                    if (eg == cudaSuccess && out_amax_emitted != nullptr) *out_amax_emitted = (out_row_amax != nullptr);
                    return eg;
                }

                // Case 2 (W2): L2-streaming LDG.256.EF + STG.128 + zero-VIMNMX tile-windowed quantizer (capped at 64 tiles = 16 MiB L2-hot!)
                const int w2_mode = (moe_w2_prefill_mode_ovr >= 0) ? moe_w2_prefill_mode_ovr : ctrl.moe_w2_prefill_mode;
                const bool pq_fits = (ws_rem >= xq_bytes + sc_bytes + wl_bytes);
                const bool want_pq = pq_fits && !(x_is_pre_rotated && (w2_mode == 0 || w2_mode == 2));
                if (!want_pq && x_is_pre_rotated && w2_mode == 2 &&
                    in_row_amax != nullptr && (K & 511) == 0 &&
                    ((reinterpret_cast<uintptr_t>(X) & 31ULL) == 0)) {
                    const size_t tile_xq_bytes = static_cast<size_t>(64) * static_cast<size_t>(K);
                    const size_t win_overhead  = wl_bytes + sc_bytes;
                    const int max_win_tiles = (ws_rem > win_overhead + tile_xq_bytes)
                        ? static_cast<int>((ws_rem - win_overhead) / tile_xq_bytes) : 0;
                    const int cap_tiles     = (max_win_tiles < 64) ? max_win_tiles : 64;
                    const int win_tiles_eff = (max_tiles < cap_tiles) ? max_tiles : cap_tiles;
                    if (win_tiles_eff >= 32) {
                        int32_t* d_total_tiles      = reinterpret_cast<int32_t*>(ws_base);
                        detail::MoeTileWork* d_work = reinterpret_cast<detail::MoeTileWork*>(ws_base + 16ULL);
                        float*   scale_buf          = reinterpret_cast<float*>(ws_base + wl_bytes);
                        int8_t*  x_q_win            = reinterpret_cast<int8_t*>(ws_base + wl_bytes + sc_bytes);

                        cudaError_t ew = detail::launch_exl3_kernel(
                            enable_pdl, dim3(1), dim3(512), 0, stream,
                            detail::build_moe_tile_worklist_kernel<64>,
                            csr_k, d_total_tiles, d_work, max_tiles, out_row_amax,
                            static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), 0, 0);
                        if (ew != cudaSuccess) return ew;

                        for (int tb = 0; tb < max_tiles; tb += win_tiles_eff) {
                            const int cur_wt = (tb + win_tiles_eff <= max_tiles) ? win_tiles_eff : (max_tiles - tb);
                            cudaError_t eq = detail::launch_exl3_kernel(
                                enable_pdl, dim3(static_cast<unsigned>(cur_wt * 8)), dim3(256), 0, stream,
                                nemo_n8_moe_csr_quant_tile_win_fast_kernel<64>,
                                X, csr_k, d_total_tiles, d_work, in_row_amax, x_q_win, scale_buf, tb, K);
                            if (eq != cudaSuccess) return eq;
                            const dim3 grid(static_cast<unsigned>(N >> 7), static_cast<unsigned>(cur_wt), 1);
                            cudaError_t eg = post_had.enabled
                                ? launch_bm64_pq(std::true_type{},  x_q_win, scale_buf, d_total_tiles, d_work, grid, tb)
                                : launch_bm64_pq(std::false_type{}, x_q_win, scale_buf, d_total_tiles, d_work, grid, tb);
                            if (eg != cudaSuccess) return eg;
                        }
                        if (out_amax_emitted != nullptr) *out_amax_emitted = (out_row_amax != nullptr);
                        return cudaSuccess;
                    }
                }
            }
        }
    }

    return kernels::exl3::exl3_mul1_moe_csr_gemm<__half, __half>(
        X, w_k, csr_k, Y, max_slots, K, N, bits_x2,
        workspace, workspace_bytes, stream,
        to_exl3_epilogue(epilogue), epilogue_param, x_is_pre_rotated,
        next_ptr, out_row_amax, in_row_amax, moe_w2_prefill_mode_ovr, out_amax_emitted, allow_i8reg);
}

cudaError_t exl3_moe_csr_input_had_f16(
    const __half* X, const Exl3ExpertWeights& weights, const Exl3MoeCsrDesc& csr,
    __half* X_had, int K, cudaStream_t stream
) {
    const auto w_k   = to_exl3_expert_weights(weights);
    const auto csr_k = to_exl3_moe_csr(csr);
    return kernels::exl3::exl3_moe_csr_input_had<__half>(X, w_k, csr_k, X_had, K, stream);
}

cudaError_t exl3_mul1_moe_csr_w1_w2_blk128_i8_f16(
    const __half* X,
    const Exl3ExpertWeights& w1_weights, const Exl3ExpertWeights& w2_weights,
    const Exl3MoeCsrDesc& csr,
    void* blk128_buf, size_t blk128_buf_bytes,
    __half* Y_w2,
    int max_slots, int L_dim, int I_dim,
    int w1_bits_x2, int w2_bits_x2,
    void* workspace, size_t workspace_bytes,
    cudaStream_t stream,
    Exl3Epilogue w1_epilogue, float w1_epilogue_param,
    bool w1_bm128
) {
    using namespace kernels::exl3;
    if (csr.max_active <= 0 || max_slots <= 0 || L_dim <= 0 || I_dim <= 0) return cudaSuccess;
    if ((L_dim & 127) != 0 || (I_dim & 127) != 0 ||
        w1_bits_x2 > 10 || w2_bits_x2 > 10 ||
        !is_supported_bits_x2(w1_bits_x2) || !is_supported_bits_x2(w2_bits_x2) ||
        blk128_buf == nullptr || workspace == nullptr) {
        return cudaErrorInvalidValue;
    }

    const size_t yq_bytes  = align_up_256(static_cast<size_t>(max_slots) * static_cast<size_t>(I_dim));
    const size_t ysc_bytes = align_up_256(static_cast<size_t>(max_slots) * static_cast<size_t>(I_dim >> 7) * sizeof(float));
    if (blk128_buf_bytes < yq_bytes + ysc_bytes) return cudaErrorInvalidValue;

    const uintptr_t raw     = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
    const size_t pad        = static_cast<size_t>(aligned - raw);
    if (pad >= workspace_bytes) return cudaErrorInvalidValue;
    uint8_t* ws_base = reinterpret_cast<uint8_t*>(aligned);
    const size_t ws_rem = workspace_bytes - pad;

    const int max_tiles_64  = csr.max_active + (max_slots / 64);
    const int max_tiles_128 = csr.max_active + (max_slots / 128);
    const size_t xq_bytes   = align_up_256(static_cast<size_t>(max_slots) * static_cast<size_t>(L_dim));
    const size_t sc_bytes   = align_up_256(static_cast<size_t>(max_slots) * sizeof(float));
    const size_t wl64_bytes = align_up_256(16ULL + static_cast<size_t>(max_tiles_64) * sizeof(detail::MoeTileWork));
    const size_t wl128_bytes = w1_bm128
        ? align_up_256(16ULL + static_cast<size_t>(max_tiles_128) * sizeof(detail::MoeTileWork))
        : 0ULL;
    const size_t i8_smem = 4ULL * static_cast<size_t>(L_dim) * sizeof(__half);
    if (i8_smem > 49152ULL || ws_rem < xq_bytes + sc_bytes + wl64_bytes + wl128_bytes) {
        return cudaErrorInvalidValue;
    }

    const auto w1_k  = to_exl3_expert_weights(w1_weights);
    const auto w2_k  = to_exl3_expert_weights(w2_weights);
    const auto csr_k = to_exl3_moe_csr(csr);
    const bool enable_pdl = (dispatch_control().enable_pdl != 0);

    int8_t*  x_q_buf   = reinterpret_cast<int8_t*>(ws_base);
    float*   scale_buf = reinterpret_cast<float*>(ws_base + xq_bytes);
    uint8_t* wl64_ptr  = ws_base + xq_bytes + sc_bytes;
    int32_t* d_tot_64  = reinterpret_cast<int32_t*>(wl64_ptr);
    detail::MoeTileWork* d_wk_64 = reinterpret_cast<detail::MoeTileWork*>(wl64_ptr + 16ULL);

    // 1) Pre-rotate & quantize X[tok, L_dim] -> int8 X_q[local_p, L_dim] + row_scales
    {
        const dim3 hgrid((max_slots + 3) >> 2);
        cudaError_t eq = detail::launch_exl3_kernel(
            enable_pdl, hgrid, dim3(128), i8_smem, stream,
            detail::exl3_moe_csr_input_had_i8_kernel<__half>,
            X, w1_k, csr_k, x_q_buf, scale_buf, L_dim);
        if (eq != cudaSuccess) return eq;
    }

    // 2) Build BM=64 tile worklist (shared by W1 when !w1_bm128, ALWAYS used by W2!)
    {
        cudaError_t ew = detail::launch_exl3_kernel(
            enable_pdl, dim3(1), dim3(512), 0, stream,
            detail::build_moe_tile_worklist_kernel<64>,
            csr_k, d_tot_64, d_wk_64, max_tiles_64,
            static_cast<float*>(nullptr), static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), 0, 0);
        if (ew != cudaSuccess) return ew;
    }

    int32_t* d_tot_w1 = d_tot_64;
    detail::MoeTileWork* d_wk_w1 = d_wk_64;
    int max_tiles_w1 = max_tiles_64;
    if (w1_bm128) {
        uint8_t* wl128_ptr = wl64_ptr + wl64_bytes;
        d_tot_w1     = reinterpret_cast<int32_t*>(wl128_ptr);
        d_wk_w1      = reinterpret_cast<detail::MoeTileWork*>(wl128_ptr + 16ULL);
        max_tiles_w1 = max_tiles_128;
        cudaError_t ew1 = detail::launch_exl3_kernel(
            enable_pdl, dim3(1), dim3(512), 0, stream,
            detail::build_moe_tile_worklist_kernel<128>,
            csr_k, d_tot_w1, d_wk_w1, max_tiles_128,
            static_cast<float*>(nullptr), static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), 0, 0);
        if (ew1 != cudaSuccess) return ew1;
    }

    int8_t* Y_q_blk  = reinterpret_cast<int8_t*>(blk128_buf);
    float*  Y_sc_blk = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(blk128_buf) + yq_bytes);

    detail::Exl3PostHadDesc post_had{};
    post_had.suh_base = w2_k.suh_base;
    post_had.suh_ptrs = w2_k.suh_ptrs;
    post_had.enabled  = 1;

    const auto ep        = to_exl3_epilogue(w1_epilogue);
    const float inv_ep_p = (w1_epilogue_param > 0.0f) ? (1.0f / w1_epilogue_param) : 0.0f;

    // 3) W1 GEMM -> CLAMPED_RELU2 -> * W2.suh -> had_128 -> Block-128 INT8 + FP32 chunk scales
    {
        const dim3 grid_w1(I_dim >> 7, max_tiles_w1, 1);
        cudaError_t e1 = detail::dispatch_bits_x2(w1_bits_x2, [&](auto tag) -> cudaError_t {
            constexpr int BX2 = decltype(tag)::value;
            if constexpr (BX2 <= 10) {
                auto launch_w1 = [&](auto bm_tag) -> cudaError_t {
                    constexpr int BM_V = decltype(bm_tag)::value;
                    auto kfn = nemo_n7_moe_w1_blk128_i8_kernel<BX2, BM_V>;
                    static bool carveout_done = false;
                    if (!carveout_done) {
                        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
                            cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                 cudaSharedmemCarveoutMaxShared);
                            carveout_done = true;
                        }
                    }
                    return detail::launch_exl3_kernel(
                        enable_pdl, grid_w1, dim3(256), 0, stream,
                        kfn, x_q_buf, scale_buf, w1_k, csr_k, d_tot_w1, d_wk_w1,
                        Y_q_blk, Y_sc_blk, L_dim, I_dim, ep, w1_epilogue_param, inv_ep_p, post_had,
                        detail::optc_exl3_moe_l2_evict_first_enabled());
                };
                return w1_bm128 ? launch_w1(std::integral_constant<int, 128>{})
                                : launch_w1(std::integral_constant<int, 64>{});
            }
            return cudaErrorInvalidValue;
        });
        if (e1 != cudaSuccess) return e1;
    }

    // 4) Single-launch W2 GEMM directly consuming Block-128 INT8 + FP32 chunk scales!
    {
        const dim3 grid_w2(L_dim >> 7, max_tiles_64, 1);
        return detail::dispatch_bits_x2(w2_bits_x2, [&](auto tag) -> cudaError_t {
            constexpr int BX2 = decltype(tag)::value;
            if constexpr (BX2 <= 10) {
                auto kfn = nemo_n7_moe_w2_blk128_i8_kernel<BX2>;
                static bool carveout_done = false;
                if (!carveout_done) {
                    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
                        cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                             cudaSharedmemCarveoutMaxShared);
                        carveout_done = true;
                    }
                }
                return detail::launch_exl3_kernel(
                    enable_pdl, grid_w2, dim3(256), 0, stream,
                    kfn, Y_q_blk, Y_sc_blk, w2_k, csr_k, d_tot_64, d_wk_64,
                    Y_w2, I_dim, L_dim, detail::optc_exl3_moe_l2_evict_first_enabled());
            }
            return cudaErrorInvalidValue;
        });
    }
}

// ============================================================================
// Wave N7-BM128: Pure INT8-TC (`mma.s8.m16n8k32`) BM=128 MoE W1 -> W2 Prefill
// (36-38 KiB SMEM -> 2 CTAs/SM, 0 B spills, 1.67x fewer tiles at T=4096,
//  L2-hot tile-windowed PREQUANT_A=true for W2!)
// ============================================================================
namespace {

__global__ __launch_bounds__(256)
void nemo_exl3_moe_csr_quant_tile_win_bm128_kernel(
    const __half*                      __restrict__ X_had,
    kernels::exl3::Exl3MoeCsrDesc                   csr,
    const int32_t*                     __restrict__ d_total_tiles,
    const kernels::exl3::detail::MoeTileWork* __restrict__ work,
    const float*                       __restrict__ in_row_amax,
    int8_t*                            __restrict__ X_q_win,
    float*                             __restrict__ row_scales,
    const int tile_beg,
    const int K
) {
    using namespace kernels::exl3::detail;
    pdl_wait();
    const int local_t = static_cast<int>(blockIdx.x) >> 4; // 16 CTAs per BM=128 tile (8 rows/CTA)
    const int t_idx   = tile_beg + local_t;
    if (t_idx >= *d_total_tiles) {
        pdl_trigger();
        return;
    }
    const MoeTileWork tw = work[t_idx];
    const int p_start = csr.tok_offsets[0];
    const int off0    = csr.tok_offsets[tw.u];
    const int off1    = csr.tok_offsets[tw.u + 1];
    const int warp    = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int r       = (static_cast<int>(blockIdx.x) & 15) * 8 + warp;
    const int p       = off0 + tw.m_off + r;
    if (p >= off1) {
        pdl_trigger();
        return;
    }

    const int local_p = p - p_start;
    const int k_u4    = K >> 3;
    const uint4* const src = reinterpret_cast<const uint4*>(X_had + static_cast<size_t>(p) * K);

    const float am     = in_row_amax[local_p];
    if (lane == 0) row_scales[local_p] = am * (1.0f / 127.0f);
    const float inv_sc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    const int dst_row  = local_t * 128 + r;
    uint2* const dst   = reinterpret_cast<uint2*>(X_q_win + static_cast<size_t>(dst_row) * K);
    for (int c = lane; c < k_u4; c += 32) {
        const uint4 raw = src[c];
        uint2 q2;
        q2.x = quant4_h2_to_i8_u32(raw.x, raw.y, inv_sc, true);
        q2.y = quant4_h2_to_i8_u32(raw.z, raw.w, inv_sc, true);
        dst[c] = q2;
    }
    pdl_trigger();
}

template <int BITS_X2, bool POST_HAD>
__global__ __launch_bounds__(256, 2)
void nemo_exl3_moe_csr_i8tc_bm128_kernel(
    const int8_t*                      __restrict__ X_q,        // [max_slots or win_tiles*128, K]
    const float*                       __restrict__ row_scales, // [max_slots]
    kernels::exl3::Exl3ExpertWeights                weights,
    kernels::exl3::Exl3ExpertWeights                next_w,     // W2 (when POST_HAD)
    kernels::exl3::Exl3MoeCsrDesc                   csr,
    const int32_t*                     __restrict__ d_total_tiles,
    const kernels::exl3::detail::MoeTileWork* __restrict__ work,
    __half*                            __restrict__ Y,
    const int K, const int N, const int tile_beg,
    const kernels::exl3::Exl3Epilogue epilogue,
    const float epilogue_param, const float inv_epilogue_param,
    float* __restrict__ out_row_amax,
    const bool l2_evict_first
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    static_assert(BITS_X2 >= 4 && BITS_X2 <= 6, "bm128 supports 2.0-3.0 bpw (<= 38 KiB SMEM -> 2 CTAs/SM)");
    constexpr int BM = 128, BN = 128, BK = 64;
    constexpr int WM = 64,  WN = 32;
    constexpr int MT = 4,   NT = 4;
    constexpr int EP_STRIDE = 132;
    constexpr int kTileU16  = 8 * BITS_X2;
    constexpr int kTileU32  = 4 * BITS_X2;
    constexpr int kWarpU4   = 4 * BITS_X2;

    pdl_wait();

    const int local_t = static_cast<int>(blockIdx.y);
    const int t_idx   = (tile_beg >= 0) ? (tile_beg + local_t) : local_t;
    if (t_idx >= d_total_tiles[0]) {
        pdl_trigger();
        return;
    }
    const MoeTileWork tw = work[t_idx];
    const int nb    = static_cast<int>(blockIdx.x);
    const int u     = tw.u;
    const int m_off = tw.m_off;

    const int p_start = csr.tok_offsets[0];
    const int off0    = csr.tok_offsets[u];
    const int off1    = csr.tok_offsets[u + 1];
    const int m_u     = off1 - off0;
    if (m_off >= m_u) {
        pdl_trigger();
        return;
    }

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp >> 2;
    const int wn     = warp & 3;
    const int k_sl   = warp & 3;
    const int n_half = warp >> 2;

    const int e        = csr.active_exp[u];
    const int n_tiles  = N >> 4;
    const int k_slices = K >> 4;
    const int KT       = K / BK;
    const size_t default_stride_u16 = static_cast<size_t>(k_slices) * n_tiles * kTileU16;
    const uint16_t* const trellis_e = get_expert_trellis(weights, e, default_stride_u16);

    union alignas(64) ShMemBm128 {
        struct {
            int8_t A[2][BM * BK];         // 16,384 B
            int8_t B[2][BN * BK];         // 16,384 B
            uint4  packed[2][8][kWarpU4]; //  4,096..6,144 B (36..38 KiB -> 2 CTAs/SM!)
        } k;
        int32_t ep[32][EP_STRIDE];        // 16,896 B (4 passes of 32 rows)
    };
    __shared__ ShMemBm128 sh;

    const uint32_t sA_base = smem_u32(sh.k.A[0]);
    const uint32_t sB_base = smem_u32(sh.k.B[0]);

    const int lrow    = lane & 15;
    const int lchunk  = lane >> 4;
    const int sw_lrow = (lrow >> 1) & 3;
    const uint32_t sA_rd0 = sA_base + static_cast<uint32_t>((wm * WM + lrow) * BK + (lchunk ^ sw_lrow) * 16);
    const uint32_t sB_rd0 = sB_base + static_cast<uint32_t>((wn * WN + lrow) * BK + (lchunk ^ sw_lrow) * 16);

    const DqLaneMeta<BITS_X2> dq_meta(lane);
    const int slice_stride_u4 = n_tiles * BITS_X2;
    const uint4* const g_trellis_base = reinterpret_cast<const uint4*>(
        trellis_e + (static_cast<size_t>(k_sl) * n_tiles + nb * 8 + n_half * 4) * kTileU16
    );

    const int a_row0 = tid >> 2;
    const int a_row1 = a_row0 + 64;
    const int a_grp  = tid & 3;
    const int a_sw   = a_grp ^ ((a_row0 >> 1) & 3);
    const uint32_t sA_wr0 = sA_base + static_cast<uint32_t>(a_row0 * BK + a_sw * 16);
    const uint32_t sA_wr1 = sA_base + static_cast<uint32_t>(a_row1 * BK + a_sw * 16);

    const int col0  = lane >> 2;
    const int u16_0 = lane & 3;
    const int u16_1 = u16_0 + 4;
    const int b_sw  = k_sl ^ ((col0 >> 1) & 3);

    const int cur_m        = min(BM, m_u - m_off);
    const int p_base       = off0 + m_off;
    const int local_p_base = p_base - p_start;
    const bool valid_a0    = (a_row0 < cur_m);
    const bool valid_a1    = (a_row1 < cur_m);

    const int aq_base = (tile_beg >= 0) ? (local_t * BM) : local_p_base;
    const int8_t* const gAq_row0 = valid_a0
        ? (X_q + static_cast<size_t>(aq_base + a_row0) * K + a_grp * 16) : nullptr;
    const int8_t* const gAq_row1 = valid_a1
        ? (X_q + static_cast<size_t>(aq_base + a_row1) * K + a_grp * 16) : nullptr;

    const uint64_t trellis_l2_pol = l2_evict_first ? optc::kernels::optc_l2_evict_first_policy() : 0ULL;

    auto issue_stage = [&](int st, int kt_idx) {
        if (kt_idx < KT) {
            const uint32_t st_off = static_cast<uint32_t>(st * (BM * BK));
            cp_async_cg_16_u32(sA_wr0 + st_off, gAq_row0 + kt_idx * BK, valid_a0);
            cp_async_cg_16_u32(sA_wr1 + st_off, gAq_row1 + kt_idx * BK, valid_a1);
            const uint4* src = g_trellis_base + static_cast<size_t>(kt_idx * 4) * slice_stride_u4;
            uint4* dst = sh.k.packed[st][warp];
            #pragma unroll
            for (int idx = lane; idx < kWarpU4; idx += 32) {
                cp_async_cg_16_trellis_moe(dst + idx, src + idx, l2_evict_first, trellis_l2_pol);
            }
        }
        cp_async_commit();
    };

    auto dequant_b = [&](int sb_idx) {
        const uint32_t* pk = reinterpret_cast<const uint32_t*>(sh.k.packed[sb_idx][warp]);
        int8_t* sB_st = sh.k.B[sb_idx];
        #pragma unroll 1
        for (int ni = 0; ni < 4; ++ni) {
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            dq_extract_w8<BITS_X2>(pk + ni * kTileU32, dq_meta, w0, w1, w2, w3, w4, w5, w6, w7);
            const uint32_t p01 = decode_mul1_i8_pair_u16(w0, w1);
            const uint32_t p23 = decode_mul1_i8_pair_u16(w2, w3);
            const uint32_t p45 = decode_mul1_i8_pair_u16(w4, w5);
            const uint32_t p67 = decode_mul1_i8_pair_u16(w6, w7);
            const int rn0 = (n_half * 4 + ni) * 16 + col0;
            const int rn1 = rn0 + 8;
            uint16_t* d0 = reinterpret_cast<uint16_t*>(sB_st + rn0 * BK + b_sw * 16);
            uint16_t* d1 = reinterpret_cast<uint16_t*>(sB_st + rn1 * BK + b_sw * 16);
            d0[u16_0] = static_cast<uint16_t>(p01);
            d0[u16_1] = static_cast<uint16_t>(p23);
            d1[u16_0] = static_cast<uint16_t>(p45);
            d1[u16_1] = static_cast<uint16_t>(p67);
        }
    };

    int32_t acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    issue_stage(0, 0);
    cp_async_wait<0>();
    __syncwarp();
    dequant_b(0);
    __syncthreads();

    const bool warp_has_m0 = (wm * WM +  0 < cur_m);
    const bool warp_has_m1 = (wm * WM + 16 < cur_m);
    const bool warp_has_m2 = (wm * WM + 32 < cur_m);
    const bool warp_has_m3 = (wm * WM + 48 < cur_m);

    #pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const uint32_t st_a_off = static_cast<uint32_t>(cur * (BM * BK));
        const uint32_t st_b_off = static_cast<uint32_t>(cur * (BN * BK));

        if (kt + 1 < KT) issue_stage(nxt, kt + 1);

        if (warp_has_m0) {
            uint32_t af[4];
            uint32_t bf[NT][2];
            auto load_b = [&](uint32_t b_base) {
                uint32_t ra[4], rb[4];
                ldmatrix_x4_u32(ra, b_base + st_b_off);
                ldmatrix_x4_u32(rb, b_base + 16u * BK + st_b_off);
                bf[0][0] = ra[0]; bf[0][1] = ra[2];
                bf[1][0] = ra[1]; bf[1][1] = ra[3];
                bf[2][0] = rb[0]; bf[2][1] = rb[2];
                bf[3][0] = rb[1]; bf[3][1] = rb[3];
            };

            load_b(sB_rd0);
            ldmatrix_x4_u32(af, sA_rd0 + st_a_off);
            #pragma unroll
            for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[0][j], af, bf[j]);
            if (warp_has_m1) {
                ldmatrix_x4_u32(af, sA_rd0 + 16u * BK + st_a_off);
                #pragma unroll
                for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[1][j], af, bf[j]);
            }
            if (warp_has_m2) {
                ldmatrix_x4_u32(af, sA_rd0 + 32u * BK + st_a_off);
                #pragma unroll
                for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[2][j], af, bf[j]);
            }
            if (warp_has_m3) {
                ldmatrix_x4_u32(af, sA_rd0 + 48u * BK + st_a_off);
                #pragma unroll
                for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[3][j], af, bf[j]);
            }

            load_b(sB_rd0 ^ 32u);
            ldmatrix_x4_u32(af, (sA_rd0 ^ 32u) + st_a_off);
            #pragma unroll
            for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[0][j], af, bf[j]);
            if (warp_has_m1) {
                ldmatrix_x4_u32(af, (sA_rd0 ^ 32u) + 16u * BK + st_a_off);
                #pragma unroll
                for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[1][j], af, bf[j]);
            }
            if (warp_has_m2) {
                ldmatrix_x4_u32(af, (sA_rd0 ^ 32u) + 32u * BK + st_a_off);
                #pragma unroll
                for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[2][j], af, bf[j]);
            }
            if (warp_has_m3) {
                ldmatrix_x4_u32(af, (sA_rd0 ^ 32u) + 48u * BK + st_a_off);
                #pragma unroll
                for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[3][j], af, bf[j]);
            }
        }

        if (kt + 1 < KT) {
            cp_async_wait<0>();
            __syncwarp();
            dequant_b(nxt);
            __syncthreads();
        }
    }

    pdl_trigger();
    __syncthreads();

    const __half* const svh_e = get_expert_svh(weights, e, N);
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh_e != nullptr) load4_f32(svh_e + nb * 128, lane, sv0, sv1, sv2, sv3);
    const __half* next_suh_e = nullptr;
    float ns0 = 1.0f, ns1 = 1.0f, ns2 = 1.0f, ns3 = 1.0f;
    if constexpr (POST_HAD) {
        if (next_w.suh_ptrs != nullptr)      next_suh_e = next_w.suh_ptrs[e];
        else if (next_w.suh_base != nullptr) next_suh_e = next_w.suh_base + static_cast<size_t>(e) * N;
        if (next_suh_e != nullptr) load4_f32(next_suh_e + nb * 128, lane, ns0, ns1, ns2, ns3);
    }
    const int32_t* const out_row_ids_ptr = csr.out_row_ids;
    constexpr float kI8HadScale = kMul1Int8Scale * kHad128Scale;
    const int g = lane >> 2;
    const int t = lane & 3;

    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        if (i > 0) {
            if (i * 16 >= cur_m) break;
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int col = wn * WN + j * 8 + t * 2;
            const int r0  = wm * 16 + g;
            const int r1  = r0 + 8;
            *reinterpret_cast<int2*>(&sh.ep[r0][col]) = make_int2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<int2*>(&sh.ep[r1][col]) = make_int2(acc[i][j][2], acc[i][j][3]);
        }
        __syncthreads();

        #pragma unroll 1
        for (int rr_raw = 0; rr_raw < 4; ++rr_raw) {
            const int rr   = (out_row_amax != nullptr) ? ((rr_raw + (nb & 3)) & 3) : rr_raw;
            const int r_ep = warp + rr * 8;
            const int r    = (r_ep < 16) ? (i * 16 + r_ep) : (64 + i * 16 + (r_ep - 16));
            if (r >= cur_m) continue;
            const int4 vi = reinterpret_cast<const int4*>(sh.ep[r_ep])[lane];
            float4 vf = make_float4(
                static_cast<float>(vi.x), static_cast<float>(vi.y),
                static_cast<float>(vi.z), static_cast<float>(vi.w));
            const float sc = row_scales[local_p_base + r] * kI8HadScale;
            had_128_warp_f32(vf.x, vf.y, vf.z, vf.w, lane, sc);
            if (svh_e != nullptr) {
                vf.x *= sv0; vf.y *= sv1; vf.z *= sv2; vf.w *= sv3;
            }
            apply_epilogue4_f32(vf.x, vf.y, vf.z, vf.w, epilogue, epilogue_param, inv_epilogue_param);
            if constexpr (POST_HAD) {
                vf.x = __half2float(__float2half_rn(vf.x));
                vf.y = __half2float(__float2half_rn(vf.y));
                vf.z = __half2float(__float2half_rn(vf.z));
                vf.w = __half2float(__float2half_rn(vf.w));
                if (next_suh_e != nullptr) {
                    vf.x *= ns0; vf.y *= ns1; vf.z *= ns2; vf.w *= ns3;
                }
                had_128_warp_f32(vf.x, vf.y, vf.z, vf.w, lane, kHad128Scale);
            }
            if (out_row_amax != nullptr) {
                const half2 h01 = __floats2half2_rn(vf.x, vf.y);
                const half2 h23 = __floats2half2_rn(vf.z, vf.w);
                const half2 hm  = __hmax2(__habs2(h01), __habs2(h23));
                float am = fmaxf(__low2float(hm), __high2float(hm));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                if (lane == 0 && am > 0.0f) {
                    atomicMax(reinterpret_cast<int*>(&out_row_amax[local_p_base + r]), __float_as_int(am));
                }
            }
            const int p_slot  = p_base + r;
            const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
            store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, vf.x, vf.y, vf.z, vf.w);
        }
    }
}

template <bool POST_HAD>
cudaError_t launch_nemo_i8tc_bm128(
    int bits_x2, bool enable_pdl, dim3 grid, cudaStream_t stream,
    const int8_t* X_q, const float* row_scales,
    const kernels::exl3::Exl3ExpertWeights& w, const kernels::exl3::Exl3ExpertWeights& next_w,
    const kernels::exl3::Exl3MoeCsrDesc& csr,
    const int32_t* d_tot, const kernels::exl3::detail::MoeTileWork* d_wk,
    __half* Y, int K, int N, int tile_beg,
    kernels::exl3::Exl3Epilogue ep, float ep_p, float inv_ep_p,
    float* out_amax, bool l2_evict_first
) {
    auto run_one = [&](auto btag) -> cudaError_t {
        constexpr int BX2 = decltype(btag)::value;
        auto kfn = nemo_exl3_moe_csr_i8tc_bm128_kernel<BX2, POST_HAD>;
        static std::atomic<bool> carveout_done{false};
        if (!carveout_done.load(std::memory_order_relaxed)) {
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
                cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                carveout_done.store(true, std::memory_order_relaxed);
            }
        }
        return kernels::exl3::detail::launch_exl3_kernel(
            enable_pdl, grid, dim3(256), 0, stream,
            kfn, X_q, row_scales, w, next_w, csr, d_tot, d_wk, Y,
            K, N, tile_beg, ep, ep_p, inv_ep_p, out_amax, l2_evict_first);
    };
    switch (bits_x2) {
        case 4: return run_one(std::integral_constant<int, 4>{});
        case 5: return run_one(std::integral_constant<int, 5>{});
        case 6: return run_one(std::integral_constant<int, 6>{});
        default: return cudaErrorInvalidValue;
    }
}

} // namespace

cudaError_t exl3_mul1_moe_csr_i8tc_bm128_w1_w2_f16(
    const __half* X,
    const Exl3ExpertWeights& w1_weights, const Exl3ExpertWeights& w2_weights,
    const Exl3MoeCsrDesc& csr,
    __half* w1_out_buf, float* w1_row_amax,
    __half* Y_w2,
    int max_slots, int L_dim, int I_dim,
    int w1_bits_x2, int w2_bits_x2,
    void* workspace, size_t workspace_bytes,
    cudaStream_t stream,
    Exl3Epilogue w1_epilogue, float w1_epilogue_param
) {
    using namespace kernels::exl3;
    if (csr.max_active <= 0 || max_slots <= 0 || L_dim <= 0 || I_dim <= 0) return cudaSuccess;
    if ((L_dim & 127) != 0 || (I_dim & 127) != 0 ||
        w1_bits_x2 < 4 || w1_bits_x2 > 6 || w2_bits_x2 < 4 || w2_bits_x2 > 6 ||
        w1_out_buf == nullptr || w1_row_amax == nullptr || workspace == nullptr) {
        return cudaErrorInvalidValue;
    }

    const uintptr_t raw     = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
    const size_t pad        = static_cast<size_t>(aligned - raw);
    if (pad >= workspace_bytes) return cudaErrorInvalidValue;
    uint8_t* ws_base = reinterpret_cast<uint8_t*>(aligned);
    const size_t ws_rem = workspace_bytes - pad;

    const int max_tiles_128 = csr.max_active + (max_slots / 128);
    const size_t wl_bytes   = align_up_256(16ULL + static_cast<size_t>(max_tiles_128) * sizeof(detail::MoeTileWork));
    const size_t sc_bytes   = align_up_256(static_cast<size_t>(max_slots) * sizeof(float));
    const size_t xq_bytes   = align_up_256(static_cast<size_t>(max_slots) * static_cast<size_t>(L_dim));
    const size_t i8_smem    = 4ULL * static_cast<size_t>(L_dim) * sizeof(__half);
    const size_t tile_w2_b  = static_cast<size_t>(128) * static_cast<size_t>(I_dim);
    if (i8_smem > 49152ULL || ws_rem < wl_bytes + sc_bytes + xq_bytes ||
        ws_rem < wl_bytes + sc_bytes + 16ULL * tile_w2_b) {
        return cudaErrorInvalidValue;
    }

    int32_t* d_tot            = reinterpret_cast<int32_t*>(ws_base);
    detail::MoeTileWork* d_wk = reinterpret_cast<detail::MoeTileWork*>(ws_base + 16ULL);
    float*   scale_buf        = reinterpret_cast<float*>(ws_base + wl_bytes);
    int8_t*  x_q_buf          = reinterpret_cast<int8_t*>(ws_base + wl_bytes + sc_bytes);
    const size_t xq_avail     = ws_rem - wl_bytes - sc_bytes;

    const auto w1_k  = to_exl3_expert_weights(w1_weights);
    const auto w2_k  = to_exl3_expert_weights(w2_weights);
    const auto csr_k = to_exl3_moe_csr(csr);
    auto csr_w1_k    = csr_k;
    csr_w1_k.out_row_ids = nullptr; // W1 always writes CSR-indexed w1_out_buf consumed by W2 quant_tile_win
    const bool enable_pdl = (dispatch_control().enable_pdl != 0);
    const bool l2_evict   = detail::optc_exl3_moe_l2_evict_first_enabled();
    const bool use_n8_had = optc_nemo_n8_moe_had_fast();

    if (use_n8_had && L_dim == 768) {
        // Wave N8-P3: Build BM=128 tile worklist FIRST so 1.5 KiB-SMEM K=768 input_had_i8 skips binary search & caches s_suh!
        cudaError_t ew = detail::launch_exl3_kernel(
            enable_pdl, dim3(1), dim3(512), 0, stream,
            detail::build_moe_tile_worklist_kernel<128>,
            csr_w1_k, d_tot, d_wk, max_tiles_128,
            w1_row_amax, static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), 0, 0);
        if (ew != cudaSuccess) return ew;

        cudaError_t eq = detail::launch_exl3_kernel(
            enable_pdl, dim3(static_cast<unsigned>(max_tiles_128 * 4)), dim3(256), 0, stream,
            nemo_n8_moe_csr_input_had_i8_k768_tile_kernel<128>,
            X, w1_k, csr_w1_k, d_tot, d_wk, x_q_buf, scale_buf);
        if (eq != cudaSuccess) return eq;
    } else {
        // 1) Pre-rotate & quantize X[tok, L_dim] -> int8 X_q[local_p, L_dim] + row_scales
        {
            const dim3 hgrid((max_slots + 3) >> 2);
            cudaError_t eq = detail::launch_exl3_kernel(
                enable_pdl, hgrid, dim3(128), i8_smem, stream,
                detail::exl3_moe_csr_input_had_i8_kernel<__half>,
                X, w1_k, csr_w1_k, x_q_buf, scale_buf, L_dim);
            if (eq != cudaSuccess) return eq;
        }

        // 2) Single BM=128 tile worklist shared by W1 and W2 + zero w1_row_amax!
        {
            cudaError_t ew = detail::launch_exl3_kernel(
                enable_pdl, dim3(1), dim3(512), 0, stream,
                detail::build_moe_tile_worklist_kernel<128>,
                csr_w1_k, d_tot, d_wk, max_tiles_128,
                w1_row_amax, static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), 0, 0);
            if (ew != cudaSuccess) return ew;
        }
    }

    // 3) W1 BM=128 PREQUANT_A=true POST_HAD=true -> w1_out_buf + w1_row_amax
    const auto ep_k = to_exl3_epilogue(w1_epilogue);
    const float inv_ep = (w1_epilogue_param > 0.0f) ? (1.0f / w1_epilogue_param) : 0.0f;
    cudaError_t e1 = launch_nemo_i8tc_bm128<true>(
        w1_bits_x2, enable_pdl, dim3(I_dim >> 7, max_tiles_128), stream,
        x_q_buf, scale_buf, w1_k, w2_k, csr_w1_k, d_tot, d_wk,
        w1_out_buf, L_dim, I_dim, -1, ep_k, w1_epilogue_param, inv_ep,
        w1_row_amax, l2_evict);
    if (e1 != cudaSuccess) return e1;

    // 4) L2-hot tile-windowed W2 BM=128 PREQUANT_A=true -> Y_w2 (<= 40 MiB inside 96 MiB L2!)
    const bool use_fast_qwin = use_n8_had && ((I_dim & 511) == 0) &&
                               ((reinterpret_cast<uintptr_t>(w1_out_buf) & 31ULL) == 0);
    const int max_win_tiles = static_cast<int>(xq_avail / tile_w2_b);
    const int win_tiles_eff = (max_tiles_128 < (max_win_tiles < 80 ? max_win_tiles : 80))
        ? max_tiles_128 : (max_win_tiles < 80 ? max_win_tiles : 80);
    for (int tb = 0; tb < max_tiles_128; tb += win_tiles_eff) {
        const int cur_wt = (tb + win_tiles_eff <= max_tiles_128) ? win_tiles_eff : (max_tiles_128 - tb);
        cudaError_t eq = use_fast_qwin
            ? detail::launch_exl3_kernel(
                  enable_pdl, dim3(static_cast<unsigned>(cur_wt * 16)), dim3(256), 0, stream,
                  nemo_n8_moe_csr_quant_tile_win_fast_kernel<128>,
                  w1_out_buf, csr_k, d_tot, d_wk, w1_row_amax, x_q_buf, scale_buf, tb, I_dim)
            : detail::launch_exl3_kernel(
                  enable_pdl, dim3(static_cast<unsigned>(cur_wt * 16)), dim3(256), 0, stream,
                  nemo_exl3_moe_csr_quant_tile_win_bm128_kernel,
                  w1_out_buf, csr_k, d_tot, d_wk, w1_row_amax, x_q_buf, scale_buf, tb, I_dim);
        if (eq != cudaSuccess) return eq;
        cudaError_t eg = launch_nemo_i8tc_bm128<false>(
            w2_bits_x2, enable_pdl, dim3(L_dim >> 7, cur_wt), stream,
            x_q_buf, scale_buf, w2_k, w2_k, csr_k, d_tot, d_wk,
            Y_w2, I_dim, L_dim, tb, kernels::exl3::Exl3Epilogue::NONE, 16.0f, 1.0f / 16.0f,
            nullptr, l2_evict);
        if (eg != cudaSuccess) return eg;
    }
    return cudaSuccess;
}

// ============================================================================
// Track E5: Native Blackwell MXFP4 (`823 TF` prefill / `1,093 GB/s` decode) &
// H2-Protected BF16 Linear + Grouped MoE Launchers
// ============================================================================
cudaError_t mxfp4_dense_gemm_f16_f16(
    const __half* X, const uint32_t* W_q4, const uint8_t* W_sc,
    __half* Y, int T, int K, int N,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    Exl3Epilogue epilogue, float epilogue_param, int prefill_mode
) {
    using namespace kernels::mxfp4;
    if (T <= 0 || K <= 0 || N <= 0) return cudaSuccess;
    if ((K & 31) != 0 || workspace == nullptr) return cudaErrorInvalidValue;

    const uintptr_t raw     = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
    const size_t pad        = static_cast<size_t>(aligned - raw);
    if (pad >= workspace_bytes) return cudaErrorInvalidValue;
    uint8_t* base = reinterpret_cast<uint8_t*>(aligned);
    const size_t avail = workspace_bytes - pad;

    const int ep_i     = (epilogue == Exl3Epilogue::CLAMPED_RELU2) ? 1 : 0;
    const float inv_ep = (epilogue_param > 0.0f) ? (1.0f / epilogue_param) : 0.0f;

    const bool has_sm120 = nemo_device_supports_sm120();
    const size_t row_x_bf = static_cast<size_t>(K) * sizeof(__nv_bfloat16);
    const size_t row_y_bf = static_cast<size_t>(N) * sizeof(__nv_bfloat16);
    const size_t row_q    = (prefill_mode == 2)
        ? (static_cast<size_t>(K) + static_cast<size_t>(K >> 5))
        : ((prefill_mode == 1 ? 2ULL : 1ULL) * (static_cast<size_t>(K >> 1) + static_cast<size_t>(K >> 5)));
    const size_t row_tot  = row_x_bf + row_y_bf + ((T > 16 && has_sm120) ? row_q : 0ULL) + 64ULL;
    if (avail <= 4096ULL) return cudaErrorInvalidValue;
    int m_chunk = T;
    if (static_cast<size_t>(T) * row_tot + 4096ULL > avail) {
        const size_t chunk_sz = (avail - 4096ULL) / row_tot;
        if (chunk_sz < 1ULL) return cudaErrorInvalidValue;
        m_chunk = static_cast<int>(chunk_sz < static_cast<size_t>(T) ? chunk_sz : static_cast<size_t>(T));
        if (m_chunk > 128) m_chunk &= ~127;
    }

    for (int m0 = 0; m0 < T; m0 += m_chunk) {
        const int mc = (m0 + m_chunk <= T) ? m_chunk : (T - m0);
        uint8_t* p = base;
        const size_t xbf_b = nemo_align256(static_cast<size_t>(mc) * K * sizeof(__nv_bfloat16));
        const size_t ybf_b = nemo_align256(static_cast<size_t>(mc) * N * sizeof(__nv_bfloat16));
        __nv_bfloat16* x_bf = reinterpret_cast<__nv_bfloat16*>(p); p += xbf_b;
        __nv_bfloat16* y_bf = reinterpret_cast<__nv_bfloat16*>(p); p += ybf_b;

        const size_t nx = static_cast<size_t>(mc) * K;
        nemo_f16_to_bf16_kernel<<<static_cast<unsigned>((nx + 1023ULL) / 1024ULL), 256, 0, stream>>>(
            X + static_cast<size_t>(m0) * K, x_bf, nx);

        if (mc <= 16) {
            launch_mxfp4_dense_decode_gemv(x_bf, W_q4, W_sc, y_bf, mc, N, K, 1.0f, stream);
        } else if (has_sm120 && (K & 127) == 0 && prefill_mode == 0) {
            const size_t xq_b = nemo_align256(static_cast<size_t>(mc) * (K >> 1));
            uint32_t* xq = reinterpret_cast<uint32_t*>(p); p += xq_b;
            uint8_t*  xs = p;
            launch_quant_bf16_to_mxfp4_1t(x_bf, xq, xs, mc, K, stream);
            launch_mxfp4_dense_prefill_1t(xq, xs, W_q4, W_sc, y_bf, mc, N, K, 1.0f, stream);
        } else if (has_sm120 && (K & 127) == 0 && prefill_mode == 1) {
            const size_t xq_b = nemo_align256(static_cast<size_t>(mc) * (K >> 1));
            const size_t xs_b = nemo_align256(static_cast<size_t>(mc) * (K >> 5));
            uint32_t* xq0 = reinterpret_cast<uint32_t*>(p); p += xq_b;
            uint8_t*  xs0 = p;                              p += xs_b;
            uint32_t* xq1 = reinterpret_cast<uint32_t*>(p); p += xq_b;
            uint8_t*  xs1 = p;
            launch_quant_bf16_to_mxfp4_2t(x_bf, xq0, xs0, xq1, xs1, mc, K, stream);
            launch_mxfp4_dense_prefill_2t(xq0, xs0, xq1, xs1, W_q4, W_sc, y_bf, mc, N, K, 1.0f, stream);
        } else if (has_sm120 && (K & 63) == 0 && prefill_mode == 2) {
            const size_t xq_b = nemo_align256(static_cast<size_t>(mc) * K);
            uint32_t* xq = reinterpret_cast<uint32_t*>(p); p += xq_b;
            uint8_t*  xs = p;
            launch_quant_bf16_to_mxfp8_g32(x_bf, xq, xs, mc, K, stream);
            launch_mxf8f6f4_dense_prefill(xq, xs, W_q4, W_sc, y_bf, mc, N, K, 1.0f, stream);
        } else {
            launch_mxfp4_dense_prefill_fallback(x_bf, W_q4, W_sc, y_bf, mc, N, K, 1.0f, stream);
        }

        const size_t ny = static_cast<size_t>(mc) * N;
        nemo_bf16_to_f16_epilogue_kernel<<<static_cast<unsigned>((ny + 1023ULL) / 1024ULL), 256, 0, stream>>>(
            y_bf, Y + static_cast<size_t>(m0) * N, ny, ep_i, epilogue_param, inv_ep);
    }
    return cudaGetLastError();
}

cudaError_t mxfp4_dense_gemm_f16_f32(
    const __half* X, const uint32_t* W_q4, const uint8_t* W_sc,
    float* Y, int T, int K, int N,
    void* workspace, size_t workspace_bytes, cudaStream_t stream
) {
    using namespace kernels::mxfp4;
    if (T <= 0 || K <= 0 || N <= 0) return cudaSuccess;
    if ((K & 31) != 0 || workspace == nullptr) return cudaErrorInvalidValue;
    const uintptr_t raw     = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
    const size_t pad        = static_cast<size_t>(aligned - raw);
    if (pad >= workspace_bytes) return cudaErrorInvalidValue;
    const size_t avail = workspace_bytes - pad;
    const size_t row_b = static_cast<size_t>(K) * sizeof(__nv_bfloat16) + 64ULL;
    if (avail <= 512ULL) return cudaErrorInvalidValue;
    const size_t chunk_sz = (avail - 512ULL) / row_b;
    if (chunk_sz < 1ULL) return cudaErrorInvalidValue;
    const int m_chunk = static_cast<int>(chunk_sz < static_cast<size_t>(T) ? chunk_sz : static_cast<size_t>(T));
    __nv_bfloat16* x_bf = reinterpret_cast<__nv_bfloat16*>(aligned);
    for (int m0 = 0; m0 < T; m0 += m_chunk) {
        const int mc = (m0 + m_chunk <= T) ? m_chunk : (T - m0);
        const size_t nx = static_cast<size_t>(mc) * K;
        nemo_f16_to_bf16_kernel<<<static_cast<unsigned>((nx + 1023ULL) / 1024ULL), 256, 0, stream>>>(
            X + static_cast<size_t>(m0) * K, x_bf, nx);
        // Direct 24-bit FP32 output (zero BF16 truncation, zero y_bf workspace, zero convert pass!)
        launch_mxfp4_dense_decode_gemv<float>(
            x_bf, W_q4, W_sc, Y + static_cast<size_t>(m0) * N, mc, N, K, 1.0f, stream);
    }
    return cudaGetLastError();
}

cudaError_t mxfp4_dense_gemm_bf16_f32(
    const __nv_bfloat16* X, const uint32_t* W_q4, const uint8_t* W_sc,
    float* Y, int T, int K, int N,
    void* workspace, size_t workspace_bytes, cudaStream_t stream
) {
    using namespace kernels::mxfp4;
    (void)workspace;
    (void)workspace_bytes;
    if (T <= 0 || K <= 0 || N <= 0) return cudaSuccess;
    if ((K & 31) != 0) return cudaErrorInvalidValue;
    // Direct 24-bit FP32 output (zero workspace, zero BF16 truncation, zero convert pass!)
    launch_mxfp4_dense_decode_gemv<float>(X, W_q4, W_sc, Y, T, N, K, 1.0f, stream);
    return cudaGetLastError();
}

cudaError_t bf16_dense_gemm_f16_f16(
    const __half* X, const __nv_bfloat16* W_bf16,
    __half* Y, int T, int K, int N,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    Exl3Epilogue epilogue, float epilogue_param
) {
    if (T <= 0 || K <= 0 || N <= 0) return cudaSuccess;
    if ((K & 7) != 0 || workspace == nullptr) return cudaErrorInvalidValue;
    const uintptr_t raw     = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
    const size_t pad        = static_cast<size_t>(aligned - raw);
    if (pad >= workspace_bytes) return cudaErrorInvalidValue;
    uint8_t* base = reinterpret_cast<uint8_t*>(aligned);
    const size_t avail = workspace_bytes - pad;
    const int ep_i     = (epilogue == Exl3Epilogue::CLAMPED_RELU2) ? 1 : 0;
    const float inv_ep = (epilogue_param > 0.0f) ? (1.0f / epilogue_param) : 0.0f;

    const size_t row_b = (static_cast<size_t>(K) + static_cast<size_t>(N)) * sizeof(__nv_bfloat16) + 64ULL;
    if (avail <= 1024ULL) return cudaErrorInvalidValue;
    const size_t chunk_sz = (avail - 1024ULL) / row_b;
    if (chunk_sz < 1ULL) return cudaErrorInvalidValue;
    const int m_chunk = static_cast<int>(chunk_sz < static_cast<size_t>(T) ? chunk_sz : static_cast<size_t>(T));
    for (int m0 = 0; m0 < T; m0 += m_chunk) {
        const int mc = (m0 + m_chunk <= T) ? m_chunk : (T - m0);
        const size_t xbf_b = nemo_align256(static_cast<size_t>(mc) * K * sizeof(__nv_bfloat16));
        __nv_bfloat16* x_bf = reinterpret_cast<__nv_bfloat16*>(base);
        __nv_bfloat16* y_bf = reinterpret_cast<__nv_bfloat16*>(base + xbf_b);
        const size_t nx = static_cast<size_t>(mc) * K;
        const size_t ny = static_cast<size_t>(mc) * N;
        nemo_f16_to_bf16_kernel<<<static_cast<unsigned>((nx + 1023ULL) / 1024ULL), 256, 0, stream>>>(
            X + static_cast<size_t>(m0) * K, x_bf, nx);
        kernels::launch_bf16_dense_linear(x_bf, W_bf16, y_bf, mc, N, K, stream);
        nemo_bf16_to_f16_epilogue_kernel<<<static_cast<unsigned>((ny + 1023ULL) / 1024ULL), 256, 0, stream>>>(
            y_bf, Y + static_cast<size_t>(m0) * N, ny, ep_i, epilogue_param, inv_ep);
    }
    return cudaGetLastError();
}

cudaError_t bf16_dense_gemm_f16_f32(
    const __half* X, const __nv_bfloat16* W_bf16,
    float* Y, int T, int K, int N,
    void* workspace, size_t workspace_bytes, cudaStream_t stream
) {
    if (T <= 0 || K <= 0 || N <= 0) return cudaSuccess;
    if ((K & 7) != 0 || workspace == nullptr) return cudaErrorInvalidValue;
    const uintptr_t raw     = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
    const size_t pad        = static_cast<size_t>(aligned - raw);
    if (pad >= workspace_bytes) return cudaErrorInvalidValue;
    const size_t avail = workspace_bytes - pad;
    const size_t row_b = static_cast<size_t>(K) * sizeof(__nv_bfloat16) + 64ULL;
    if (avail <= 512ULL) return cudaErrorInvalidValue;
    const size_t chunk_sz = (avail - 512ULL) / row_b;
    if (chunk_sz < 1ULL) return cudaErrorInvalidValue;
    const int m_chunk = static_cast<int>(chunk_sz < static_cast<size_t>(T) ? chunk_sz : static_cast<size_t>(T));
    __nv_bfloat16* x_bf = reinterpret_cast<__nv_bfloat16*>(aligned);
    for (int m0 = 0; m0 < T; m0 += m_chunk) {
        const int mc = (m0 + m_chunk <= T) ? m_chunk : (T - m0);
        const size_t nx = static_cast<size_t>(mc) * K;
        nemo_f16_to_bf16_kernel<<<static_cast<unsigned>((nx + 1023ULL) / 1024ULL), 256, 0, stream>>>(
            X + static_cast<size_t>(m0) * K, x_bf, nx);
        // Direct 24-bit FP32 output (zero BF16 truncation, zero y_bf workspace, zero convert pass!)
        kernels::launch_bf16_dense_linear<float>(
            x_bf, W_bf16, Y + static_cast<size_t>(m0) * N, mc, N, K, stream);
    }
    return cudaGetLastError();
}

cudaError_t bf16_dense_gemm_bf16_f32(
    const __nv_bfloat16* X, const __nv_bfloat16* W_bf16,
    float* Y, int T, int K, int N,
    void* workspace, size_t workspace_bytes, cudaStream_t stream
) {
    (void)workspace;
    (void)workspace_bytes;
    if (T <= 0 || K <= 0 || N <= 0) return cudaSuccess;
    if ((K & 7) != 0) return cudaErrorInvalidValue;
    // Direct 24-bit FP32 output (zero workspace, zero BF16 truncation, zero convert pass!)
    kernels::launch_bf16_dense_linear<float>(X, W_bf16, Y, T, N, K, stream);
    return cudaGetLastError();
}

cudaError_t mxfp4_moe_csr_w1_w2_f16(
    const __half* X_lat,
    const uint32_t* W1_q4, const uint8_t* W1_sc,
    const uint32_t* W2_q4, const uint8_t* W2_sc,
    const Exl3MoeCsrDesc& csr,
    const int32_t* raw_exp_t1,
    void* w1_inter_buf, size_t w1_inter_bytes,
    __half* Y_w2,
    int T, int top_k, int L_dim, int I_dim,
    void* workspace, size_t workspace_bytes,
    cudaStream_t stream,
    float clamp_scale
) {
    using namespace kernels::mxfp4;
    if (T <= 0 || top_k <= 0 || L_dim <= 0 || I_dim <= 0) return cudaSuccess;
    if ((L_dim & 31) != 0 || (I_dim & 31) != 0 || workspace == nullptr || w1_inter_buf == nullptr) {
        return cudaErrorInvalidValue;
    }
    const int max_slots = T * top_k;
    const size_t y_w1_need = static_cast<size_t>(max_slots) * I_dim * sizeof(__nv_bfloat16);
    if (w1_inter_bytes < y_w1_need) return cudaErrorInvalidValue;

    const uintptr_t raw     = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
    const size_t pad        = static_cast<size_t>(aligned - raw);
    if (pad >= workspace_bytes) return cudaErrorInvalidValue;
    uint8_t* p = reinterpret_cast<uint8_t*>(aligned);
    size_t rem = workspace_bytes - pad;

    __nv_bfloat16* y_w1_bf = reinterpret_cast<__nv_bfloat16*>(w1_inter_buf);

    if (T == 1) {
        const size_t xbf_b = nemo_align256(static_cast<size_t>(L_dim) * sizeof(__nv_bfloat16));
        const size_t y2_b  = nemo_align256(static_cast<size_t>(top_k) * L_dim * sizeof(__nv_bfloat16));
        if (xbf_b + y2_b > rem) return cudaErrorInvalidValue;
        __nv_bfloat16* x_bf  = reinterpret_cast<__nv_bfloat16*>(p);
        __nv_bfloat16* y2_bf = reinterpret_cast<__nv_bfloat16*>(p + xbf_b);
        nemo_f16_to_bf16_kernel<<<static_cast<unsigned>((L_dim + 1023) / 1024), 256, 0, stream>>>(
            X_lat, x_bf, static_cast<size_t>(L_dim));
        const int32_t* exp_ids = (csr.active_exp != nullptr) ? csr.active_exp : raw_exp_t1;
        launch_mxfp4_moe_decode_gemv<2>(
            x_bf, W1_q4, W1_sc, exp_ids, nullptr, y_w1_bf, nullptr,
            top_k, I_dim, L_dim, /*per_slot_x=*/false, clamp_scale, stream, csr.d_u_active);
        launch_mxfp4_moe_decode_gemv<0>(
            y_w1_bf, W2_q4, W2_sc, exp_ids, nullptr, y2_bf, nullptr,
            top_k, L_dim, I_dim, /*per_slot_x=*/true, clamp_scale, stream, csr.d_u_active);
        const size_t ny2 = static_cast<size_t>(top_k) * L_dim;
        nemo_bf16_to_f16_epilogue_kernel<<<static_cast<unsigned>((ny2 + 1023ULL) / 1024ULL), 256, 0, stream>>>(
            y2_bf, Y_w2, ny2, 0, clamp_scale, 0.0f);
        return cudaGetLastError();
    }

    if (!nemo_device_supports_sm120()) return cudaErrorNotSupported;
    if ((L_dim & 127) != 0 || (I_dim & 127) != 0) return cudaErrorInvalidValue;
    const int max_tiles = csr.max_active + (max_slots + 63) / 64 + 1;
    const size_t tiles_b = nemo_align256(static_cast<size_t>(max_tiles) * sizeof(Mxfp4MoeTile));
    const size_t ntil_b  = 256ULL;
    const size_t xbf_b   = nemo_align256(static_cast<size_t>(T) * L_dim * sizeof(__nv_bfloat16));
    const size_t xq_b    = nemo_align256(static_cast<size_t>(T) * (L_dim >> 1));
    const size_t xs_b    = nemo_align256(static_cast<size_t>(T) * (L_dim >> 5));
    const size_t w1q_b   = nemo_align256(static_cast<size_t>(max_slots) * (I_dim >> 1));
    const size_t w1s_b   = nemo_align256(static_cast<size_t>(max_slots) * (I_dim >> 5));
    const size_t y2bf_b  = nemo_align256(static_cast<size_t>(max_slots) * L_dim * sizeof(__nv_bfloat16));
    const size_t need_ws = tiles_b + ntil_b + xbf_b + xq_b + xs_b + w1q_b + w1s_b + y2bf_b;
    if (need_ws > rem) return cudaErrorInvalidValue;

    Mxfp4MoeTile*  tiles   = reinterpret_cast<Mxfp4MoeTile*>(p);  p += tiles_b;
    int32_t*       d_ntil  = reinterpret_cast<int32_t*>(p);       p += ntil_b;
    __nv_bfloat16* x_bf    = reinterpret_cast<__nv_bfloat16*>(p); p += xbf_b;
    uint32_t*      x_q4    = reinterpret_cast<uint32_t*>(p);      p += xq_b;
    uint8_t*       x_sc    = p;                                   p += xs_b;
    uint32_t*      w1_q4   = reinterpret_cast<uint32_t*>(p);      p += w1q_b;
    uint8_t*       w1_sc   = p;                                   p += w1s_b;
    __nv_bfloat16* y2_bf   = reinterpret_cast<__nv_bfloat16*>(p);

    const size_t nx = static_cast<size_t>(T) * L_dim;
    nemo_f16_to_bf16_kernel<<<static_cast<unsigned>((nx + 1023ULL) / 1024ULL), 256, 0, stream>>>(
        X_lat, x_bf, nx);
    launch_quant_bf16_to_mxfp4_1t(x_bf, x_q4, x_sc, T, L_dim, stream);
    launch_build_mxfp4_moe_tiles(csr.d_u_active, csr.tok_offsets, tiles, d_ntil, csr.max_active, stream);
    launch_mxfp4_moe_grouped_prefill<2>(
        x_q4, x_sc, W1_q4, W1_sc,
        csr.active_exp, csr.tok_offsets, csr.tok_ids, nullptr,
        tiles, d_ntil, max_tiles, y_w1_bf, nullptr,
        I_dim, L_dim, /*index_x_by_sorted_tok=*/true, clamp_scale, stream);
    launch_quant_bf16_to_mxfp4_1t(y_w1_bf, w1_q4, w1_sc, max_slots, I_dim, stream);
    launch_mxfp4_moe_grouped_prefill<0>(
        w1_q4, w1_sc, W2_q4, W2_sc,
        csr.active_exp, csr.tok_offsets, nullptr, nullptr,
        tiles, d_ntil, max_tiles, y2_bf, nullptr,
        L_dim, I_dim, /*index_x_by_sorted_tok=*/false, clamp_scale, stream);
    const size_t ny2 = static_cast<size_t>(max_slots) * L_dim;
    nemo_bf16_to_f16_epilogue_kernel<<<static_cast<unsigned>((ny2 + 1023ULL) / 1024ULL), 256, 0, stream>>>(
        y2_bf, Y_w2, ny2, 0, clamp_scale, 0.0f);
    return cudaGetLastError();
}

// ============================================================================
// DFlash-2 Drafter + NVFP4 Dense Launchers
// ============================================================================
void launch_dflash2_nvfp4_linear(
    const __nv_bfloat16* X_bf16, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_bf16, int T, int N, int K, cudaStream_t stream
) {
    kernels::launch_dflash2_nvfp4_linear(X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K, stream);
}

void launch_nvfp4_dense_linear(
    const __nv_bfloat16* X_bf16, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_bf16, int T, int N, int K, cudaStream_t stream, bool bf16_act_prefill
) {
    kernels::launch_nvfp4_dense_linear(
        X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K, stream,
        nullptr, nullptr, nullptr, nullptr, bf16_act_prefill);
}

void launch_dflash2_bf16_linear_b16(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream
) {
    kernels::launch_dflash2_bf16_linear_b16(X, W, Y, T, N, K, stream);
}

void launch_bf16_dense_linear(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream
) {
    kernels::launch_bf16_dense_linear(X, W, Y, T, N, K, stream);
}

void launch_dflash2_rmsnorm_bf16_f32w(
    const __nv_bfloat16* X, const float* W_f32, __nv_bfloat16* Y,
    int T, int H, float eps, cudaStream_t stream
) {
    kernels::launch_dflash2_rmsnorm_bf16_f32w(X, W_f32, Y, T, H, eps, stream);
}

void launch_dflash2_nvfp4_batched_kv_slice(
    const __nv_bfloat16* X_bf16, const DFlash2Nvfp4KvSliceBatchDesc& desc,
    __nv_bfloat16* Y_all, int T, int N_kv, int K, cudaStream_t stream
) {
    const auto d_k = to_dflash2_kv_slice_desc(desc);
    kernels::launch_dflash2_nvfp4_batched_kv_slice(X_bf16, d_k, Y_all, T, N_kv, K, stream);
}

void launch_dflash2_ctx_kv_prep_ring_batched(
    const __nv_bfloat16* KV_ctx_all, const DFlash2CtxKvRingBatchDesc& desc,
    const int32_t* pos_ids, int T_ctx, int Hkv, float rope_theta, float eps,
    cudaStream_t stream
) {
    const auto d_k = to_dflash2_ctx_kv_ring_desc(desc);
    kernels::launch_dflash2_ctx_kv_prep_ring_batched(
        KV_ctx_all, d_k, pos_ids, T_ctx, Hkv, rope_theta, eps, stream);
}

void launch_dflash2_ctx_kv_prep_ring(
    const __nv_bfloat16* KV_ctx, const float* k_norm_w, const int32_t* pos_ids,
    __nv_bfloat16* K_ring, __nv_bfloat16* V_ring,
    int T_ctx, int Hkv, int swa_window, float rope_theta, float eps,
    cudaStream_t stream, int ring_cap, bool apply_rope
) {
    kernels::launch_dflash2_ctx_kv_prep_ring(
        KV_ctx, k_norm_w, pos_ids, K_ring, V_ring,
        T_ctx, Hkv, swa_window, rope_theta, eps, stream, ring_cap, apply_rope);
}

void launch_dflash2_prepare_embed_norm0(
    const __nv_bfloat16* W_embed, const float* norm0_w,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    __nv_bfloat16* H_out, __nv_bfloat16* X_norm_out,
    int B, int H, int V, int32_t mask_token_id, float eps,
    cudaStream_t stream, int32_t* out_block_tok, int32_t* out_block_pos
) {
    kernels::launch_dflash2_prepare_embed_norm0(
        W_embed, norm0_w, d_anchor_tok, d_anchor_pos,
        H_out, X_norm_out, B, H, V, mask_token_id, eps,
        stream, out_block_tok, out_block_pos);
}

void launch_dflash2_grouped_conv_apply(
    const __nv_bfloat16* X, const __nv_bfloat16* base_kernel, const __nv_bfloat16* delta,
    __nv_bfloat16* Y, int B, int H, int conv_group_size, int side,
    cudaStream_t stream, int conv_kernel_size
) {
    kernels::launch_dflash2_grouped_conv_apply(
        X, base_kernel, delta, Y, B, H, conv_group_size, side, stream, conv_kernel_size);
}

void launch_dflash2_qkv_prep_block(
    const __nv_bfloat16* QKV_block, const float* q_norm_w, const float* k_norm_w,
    const int32_t* d_anchor_pos,
    __nv_bfloat16* Q_out, __nv_bfloat16* K_out, __nv_bfloat16* V_out,
    int B, int Hq, int Hkv, float rope_theta, float eps,
    cudaStream_t stream, bool apply_rope
) {
    kernels::launch_dflash2_qkv_prep_block(
        QKV_block, q_norm_w, k_norm_w, d_anchor_pos,
        Q_out, K_out, V_out, B, Hq, Hkv, rope_theta, eps, stream, apply_rope);
}

void launch_dflash2_noncausal_swa_attn(
    const __nv_bfloat16* Q_block, const __nv_bfloat16* K_ctx_ring, const __nv_bfloat16* V_ctx_ring,
    const __nv_bfloat16* K_block, const __nv_bfloat16* V_block, __nv_bfloat16* Out,
    const int32_t* d_anchor_pos, int B, int Hq, int Hkv, int swa_window,
    cudaStream_t stream, int ring_cap
) {
    kernels::launch_dflash2_noncausal_swa_attn(
        Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, Out,
        d_anchor_pos, B, Hq, Hkv, swa_window, stream, ring_cap);
}

void launch_dflash2_conv_res_norm_bf16(
    const __nv_bfloat16* X_in, const __nv_bfloat16* base_kernel, const __nv_bfloat16* delta,
    __nv_bfloat16* H_res, const float* norm_w, __nv_bfloat16* X_norm_out,
    int B, int H, int conv_group_size, int side, float eps,
    cudaStream_t stream, int norm_row_offset, int conv_kernel_size
) {
    kernels::launch_dflash2_conv_res_norm_bf16(
        X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
        B, H, conv_group_size, side, eps, stream, norm_row_offset, conv_kernel_size);
}

void launch_dflash2_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* X_bf16, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_bf16, int T, int I, int K, cudaStream_t stream
) {
    kernels::launch_dflash2_nvfp4_gate_up_swiglu(X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, I, K, stream);
}

void launch_swiglu_packed_bf16(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out, int T, int I, cudaStream_t stream
) {
    kernels::launch_swiglu_packed_bf16(gate_up, out, T, I, stream);
}

int dflash2_tree_effective_steps(int S, int B_verify, int max_depth) noexcept {
    return kernels::dflash2_tree_effective_steps(S, B_verify, max_depth);
}

void launch_dflash2_nvfp4_draft_head_selector_tree(
    const __nv_bfloat16* H_in, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* blk_val_scratch, int32_t* blk_idx_scratch, float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, DFlash2TreePlanDevice* out_plan,
    int S, int K_sel, int R, int V_draft, int H, int B_verify,
    int max_depth, int max_fanout, float tau_tree, float output_multiplier,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global,
    int32_t* out_block_toks, const float* d_tau_tree, float* logits_fallback,
    DFlash2TreeDedcParamsPod dedc
) {
    kernels::DFlash2TreeDedcParams kd{dedc.min_nodes, dedc.c0_ms, dedc.slope_ms, dedc.margin_scale};
    kernels::launch_dflash2_nvfp4_draft_head_selector_tree(
        H_in, W_q4, W_s1, W_s2,
        blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb,
        d_anchor_tok, d_anchor_pos,
        reinterpret_cast<kernels::DFlash2TreePlanDevice*>(out_plan),
        S, K_sel, R, V_draft, H, B_verify,
        max_depth, max_fanout, tau_tree, output_multiplier,
        stream, vocab_ids, V_global, out_block_toks, d_tau_tree, logits_fallback, kd);
}

void launch_dflash2_candidate_selector_tree(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, DFlash2TreePlanDevice* out_plan,
    int S, int K_sel, int R, int V_draft, int B_verify,
    int max_depth, int max_fanout, float tau_tree,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global,
    int32_t* out_block_toks, const float* d_tau_tree,
    DFlash2TreeDedcParamsPod dedc
) {
    kernels::DFlash2TreeDedcParams kd{dedc.min_nodes, dedc.c0_ms, dedc.slope_ms, dedc.margin_scale};
    kernels::launch_dflash2_candidate_selector_tree(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb,
        d_anchor_tok, d_anchor_pos,
        reinterpret_cast<kernels::DFlash2TreePlanDevice*>(out_plan),
        S, K_sel, R, V_draft, B_verify,
        max_depth, max_fanout, tau_tree,
        stream, vocab_ids, V_global, out_block_toks, d_tau_tree, kd);
}

void launch_dflash2_nvfp4_draft_head_logits(
    const __nv_bfloat16* H_in, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* Logits, int T, int V_draft, int H, float output_multiplier, cudaStream_t stream
) {
    kernels::launch_dflash2_nvfp4_draft_head_logits(
        H_in, W_q4, W_s1, W_s2, Logits, T, V_draft, H, output_multiplier, stream);
}

void launch_dflash2_candidate_selector_dev(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    const float* d_temperature, const uint64_t* d_seed, int32_t* out_block_toks,
    int S, int K_sel, int R, int V, cudaStream_t stream,
    const int32_t* vocab_ids, int V_global
) {
    kernels::launch_dflash2_candidate_selector_dev(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos,
        d_temperature, d_seed, out_block_toks,
        S, K_sel, R, V, stream, vocab_ids, V_global);
}

void launch_dflash2_candidate_selector(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, int32_t* out_block_toks,
    int S, int K_sel, int R, int V, float temperature, uint64_t seed,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global
) {
    kernels::launch_dflash2_candidate_selector(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos, out_block_toks,
        S, K_sel, R, V, temperature, seed, stream, vocab_ids, V_global);
}

void launch_dflash2_ingest_ctx_kv_tree(
    const DFlash2IngestTreeDesc& desc,
    const __nv_bfloat16* d_tap_buf, const int32_t* d_win_path,
    const int32_t* d_n_commit, const int32_t* d_pos_ref,
    __nv_bfloat16* d_tap_compact, __nv_bfloat16* d_ctx_proj, __nv_bfloat16* d_ctx_kv_all,
    int T_cap, bool pos_is_post_commit, cudaStream_t stream
) {
    const auto d_k = to_dflash2_ingest_tree_desc(desc);
    kernels::launch_dflash2_ingest_ctx_kv_tree(
        d_k, d_tap_buf, d_win_path, d_n_commit, d_pos_ref,
        d_tap_compact, d_ctx_proj, d_ctx_kv_all, T_cap, pos_is_post_commit, stream);
}

void launch_nemo_rank1_add_f16_inplace(
    const __half*  x_in,
    __half*        out_io,
    const float*   a_vec,
    const float*   b_vec,
    const float*   d_row_scales,
    const float*   d_scalar_scale,
    float          host_scale,
    int            num_tokens,
    int            K,
    int            N,
    int64_t        x_row_stride,
    int64_t        out_row_stride,
    int64_t        out_col_offset,
    cudaStream_t   stream,
    const int32_t* d_active_T
) {
    kernels::nemochonk::launch_nemo_rank1_add_f16_inplace_inline(
        x_in, out_io, a_vec, b_vec,
        d_row_scales, d_scalar_scale, host_scale,
        num_tokens, K, N,
        x_row_stride, out_row_stride, out_col_offset,
        stream, d_active_T);
}

} // namespace optc::nemo_launch
