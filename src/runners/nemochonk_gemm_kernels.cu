// NemoChonk-Nano-95B-A7B EXL3 GEMM + DFlash-2 Drafter + NVFP4 Dense Kernel TU (`sm_120a`, `-rdc=false`)
// Disjoint from `nemochonk_ops_kernels.cu` — includes ONLY `nemochonk_launchers.hpp` +
// `exl3_mul1_gemm.cuh` + `dflash2_drafter.cuh` + `nvfp4_dense_gemm.cuh` (ZERO `nemochonk_ops.cuh`).

#if defined(_MSC_VER) && !defined(CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#endif

#include "nemochonk_launchers.hpp"

#include "dflash2_drafter.cuh"
#include "exl3_mul1_gemm.cuh"
#include "nvfp4_dense_gemm.cuh"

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
// EXL3 GEMM Launchers
// ============================================================================
cudaError_t exl3_mul1_gemm_f16_f16(
    const __half* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    __half* Y, int T, int K, int N, int bits_x2,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    Exl3Epilogue epilogue, float epilogue_param, bool force_decode_t64,
    uint32_t* fsk_done,
    bool narrow_bm64
) {
    const auto ep = to_exl3_epilogue(epilogue);
    if (force_decode_t64 && T <= 64) {
        return kernels::exl3::exl3_mul1_gemm_decode<__half, __half>(
            X, trellis, suh, svh, Y, T, K, N, bits_x2,
            workspace, workspace_bytes, stream, nullptr, false, ep, epilogue_param, fsk_done);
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
    void* workspace, size_t workspace_bytes, cudaStream_t stream
) {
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
    cudaStream_t stream, PrefillMode prefill_mode
) {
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
    return kernels::exl3::exl3_mul1_gemm_batched_proj<__half, __half>(
        X, items, n_copy, T, K, workspace, workspace_bytes, stream, to_exl3_prefill_mode(prefill_mode));
}

cudaError_t exl3_mul1_moe_csr_gemm_f16(
    const __half* X, const Exl3ExpertWeights& weights, const Exl3MoeCsrDesc& csr,
    __half* Y, int max_slots, int K, int N, int bits_x2,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    Exl3Epilogue epilogue, float epilogue_param, bool x_is_pre_rotated,
    const Exl3ExpertWeights* next_suh_weights, float* out_row_amax, const float* in_row_amax,
    int moe_w2_prefill_mode_ovr
) {
    const auto w_k   = to_exl3_expert_weights(weights);
    const auto csr_k = to_exl3_moe_csr(csr);
    kernels::exl3::Exl3ExpertWeights next_k{};
    const kernels::exl3::Exl3ExpertWeights* next_ptr = nullptr;
    if (next_suh_weights != nullptr) {
        next_k = to_exl3_expert_weights(*next_suh_weights);
        next_ptr = &next_k;
    }
    return kernels::exl3::exl3_mul1_moe_csr_gemm<__half, __half>(
        X, w_k, csr_k, Y, max_slots, K, N, bits_x2,
        workspace, workspace_bytes, stream,
        to_exl3_epilogue(epilogue), epilogue_param, x_is_pre_rotated,
        next_ptr, out_row_amax, in_row_amax, moe_w2_prefill_mode_ovr);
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

} // namespace optc::nemo_launch
