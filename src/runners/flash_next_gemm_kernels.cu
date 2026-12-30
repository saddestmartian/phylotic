// Flash-Next 125B EXL3 GEMM + DFlash-2 Drafter Kernel TU (`flash_next_gemm_kernels.cu`)
// Disjoint CUDA TU (`sm_120a`, `-rdc=false`, Windows `/MT`): includes ONLY
// `flash_next_launchers.hpp`, `exl3_mul1_gemm.cuh`, `mxfp4_ue8m0_ops.cuh`, and `dflash2_drafter.cuh`.

#include "flash_next_launchers.hpp"

#include "exl3_mul1_gemm.cuh"
#include "mxfp4_ue8m0_ops.cuh"
#include "dflash2_drafter.cuh"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>

namespace optc::fn_launch {

// ============================================================================
// Compile-Time ABI Parity Checks for Mirrored DFlash-2 POD Structs
// ============================================================================
static_assert(kDFlash2MaxBlockSize == kernels::kDFlash2MaxBlockSize, "kDFlash2MaxBlockSize mismatch");
static_assert(kDFlash2MaxLayers == kernels::kDFlash2MaxLayers, "kDFlash2MaxLayers mismatch");

static_assert(sizeof(DFlash2TreePlanPod) == sizeof(kernels::DFlash2TreePlanDevice),
              "DFlash2TreePlanPod size mismatch");
static_assert(alignof(DFlash2TreePlanPod) == alignof(kernels::DFlash2TreePlanDevice),
              "DFlash2TreePlanPod align mismatch");
static_assert(offsetof(DFlash2TreePlanPod, size) == offsetof(kernels::DFlash2TreePlanDevice, size));
static_assert(offsetof(DFlash2TreePlanPod, num_forks) == offsetof(kernels::DFlash2TreePlanDevice, num_forks));
static_assert(offsetof(DFlash2TreePlanPod, token_ids) == offsetof(kernels::DFlash2TreePlanDevice, token_ids));
static_assert(offsetof(DFlash2TreePlanPod, parent_idx) == offsetof(kernels::DFlash2TreePlanDevice, parent_idx));
static_assert(offsetof(DFlash2TreePlanPod, depth) == offsetof(kernels::DFlash2TreePlanDevice, depth));
static_assert(offsetof(DFlash2TreePlanPod, abs_pos) == offsetof(kernels::DFlash2TreePlanDevice, abs_pos));
static_assert(offsetof(DFlash2TreePlanPod, kv_slot) == offsetof(kernels::DFlash2TreePlanDevice, kv_slot));
static_assert(offsetof(DFlash2TreePlanPod, ancestor_mask) == offsetof(kernels::DFlash2TreePlanDevice, ancestor_mask));
static_assert(offsetof(DFlash2TreePlanPod, conv_tap) == offsetof(kernels::DFlash2TreePlanDevice, conv_tap));
static_assert(offsetof(DFlash2TreePlanPod, child_offsets) == offsetof(kernels::DFlash2TreePlanDevice, child_offsets));
static_assert(offsetof(DFlash2TreePlanPod, children) == offsetof(kernels::DFlash2TreePlanDevice, children));
static_assert(offsetof(DFlash2TreePlanPod, dfs_order) == offsetof(kernels::DFlash2TreePlanDevice, dfs_order));
static_assert(offsetof(DFlash2TreePlanPod, dfs_load_slot) == offsetof(kernels::DFlash2TreePlanDevice, dfs_load_slot));
static_assert(offsetof(DFlash2TreePlanPod, dfs_save_slot) == offsetof(kernels::DFlash2TreePlanDevice, dfs_save_slot));

static_assert(sizeof(DFlash2Nvfp4KvSliceBatchPod) == sizeof(kernels::DFlash2Nvfp4KvSliceBatchDesc),
              "DFlash2Nvfp4KvSliceBatchPod size mismatch");
static_assert(alignof(DFlash2Nvfp4KvSliceBatchPod) == alignof(kernels::DFlash2Nvfp4KvSliceBatchDesc),
              "DFlash2Nvfp4KvSliceBatchPod align mismatch");
static_assert(offsetof(DFlash2Nvfp4KvSliceBatchPod, W_q4) == offsetof(kernels::DFlash2Nvfp4KvSliceBatchDesc, W_q4));
static_assert(offsetof(DFlash2Nvfp4KvSliceBatchPod, W_s1) == offsetof(kernels::DFlash2Nvfp4KvSliceBatchDesc, W_s1));
static_assert(offsetof(DFlash2Nvfp4KvSliceBatchPod, W_s2) == offsetof(kernels::DFlash2Nvfp4KvSliceBatchDesc, W_s2));

static_assert(sizeof(DFlash2CtxKvRingBatchPod) == sizeof(kernels::DFlash2CtxKvRingBatchDesc),
              "DFlash2CtxKvRingBatchPod size mismatch");
static_assert(alignof(DFlash2CtxKvRingBatchPod) == alignof(kernels::DFlash2CtxKvRingBatchDesc),
              "DFlash2CtxKvRingBatchPod align mismatch");
static_assert(offsetof(DFlash2CtxKvRingBatchPod, k_norm_w) == offsetof(kernels::DFlash2CtxKvRingBatchDesc, k_norm_w));
static_assert(offsetof(DFlash2CtxKvRingBatchPod, K_ring) == offsetof(kernels::DFlash2CtxKvRingBatchDesc, K_ring));
static_assert(offsetof(DFlash2CtxKvRingBatchPod, V_ring) == offsetof(kernels::DFlash2CtxKvRingBatchDesc, V_ring));
static_assert(offsetof(DFlash2CtxKvRingBatchPod, rcap) == offsetof(kernels::DFlash2CtxKvRingBatchDesc, rcap));
static_assert(offsetof(DFlash2CtxKvRingBatchPod, apply_rope) == offsetof(kernels::DFlash2CtxKvRingBatchDesc, apply_rope));

static_assert(sizeof(DFlash2IngestTreePod) == sizeof(kernels::DFlash2IngestTreeDesc),
              "DFlash2IngestTreePod size mismatch");
static_assert(alignof(DFlash2IngestTreePod) == alignof(kernels::DFlash2IngestTreeDesc),
              "DFlash2IngestTreePod align mismatch");
static_assert(offsetof(DFlash2IngestTreePod, fc_q4) == offsetof(kernels::DFlash2IngestTreeDesc, fc_q4));
static_assert(offsetof(DFlash2IngestTreePod, kv_nvfp4) == offsetof(kernels::DFlash2IngestTreeDesc, kv_nvfp4));
static_assert(offsetof(DFlash2IngestTreePod, kv_bf16) == offsetof(kernels::DFlash2IngestTreeDesc, kv_bf16));
static_assert(offsetof(DFlash2IngestTreePod, rings) == offsetof(kernels::DFlash2IngestTreeDesc, rings));

namespace {

// DFlash-2 Helper: Fill `[anchor_tok, mask_tok x (B-1)]` into `d_draft_in_tok_`
static __global__ __launch_bounds__(32)
void fn_dflash2_fill_block_toks_kernel(
    const int32_t* __restrict__ d_anchor_tok,
    int32_t*       __restrict__ out_toks,
    int B, int32_t mask_tok
) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < B) {
        out_toks[i] = (i == 0) ? *d_anchor_tok : mask_tok;
    }
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
// Tree-DFlash2 SPEC_WHILE Verify + Clamp + Publish Epilogue (supports Phase-Rotated `if_draft_handle` + Split Root PLE!)
static __global__ __launch_bounds__(32)
void fn_tree_spec_while_epilogue_kernel(
    const int32_t*                        __restrict__ d_out_tok,      // [B_verify]
    const kernels::DFlash2TreePlanDevice* __restrict__ plan,
    int32_t*                              __restrict__ d_win_path,     // [B_verify]
    int32_t*                              __restrict__ d_n_commit,     // scalar
    int32_t*                              __restrict__ d_pre_anchor,   // scalar
    int32_t*                              __restrict__ d_anchor_tok,
    int32_t*                              __restrict__ d_anchor_pos,
    PleHistDevice*                        __restrict__ d_ple_hist,
    PleServiceMappedIO*                   __restrict__ d_ple_io_split_root,
    SpecWhileControlDevice*               __restrict__ d_ctrl,
    SpecWhileMappedIO*                    __restrict__ d_io,
    cudaGraphConditionalHandle                         while_handle,
    bool                                               is_while,
    cudaGraphConditionalHandle                         if_draft_handle,
    bool                                               use_if_draft
) {
    if (threadIdx.x != 0) return;
    const int B = plan->size;
    const int rem_emit = max(1, d_ctrl->max_emit_tokens - d_ctrl->emitted_tokens);
    const int max_take = min(B, rem_emit);
    const int pre_pos  = *d_anchor_pos;
    *d_pre_anchor      = pre_pos;

    int cur_u = 0;
    int n_commit = 0;
    bool hit_eos = false;
    int32_t last_pred = d_out_tok[0];

    for (int step = 0; step < max_take; ++step) {
        d_win_path[n_commit] = cur_u;
        const int32_t pt = d_out_tok[cur_u];
        last_pred = pt;
        n_commit += 1;

        bool is_e = false;
        for (int e = 0; e < d_ctrl->num_eos; ++e) {
            if (pt == d_ctrl->eos_ids[e]) { is_e = true; break; }
        }
        if (is_e) { hit_eos = true; break; }
        if (n_commit >= max_take) break;

        // Walk CSR children of `cur_u` looking for match `plan->token_ids[child] == pt`
        const int c_beg = plan->child_offsets[cur_u];
        const int c_end = plan->child_offsets[cur_u + 1];
        int next_u = -1;
        for (int ci = c_beg; ci < c_end; ++ci) {
            const int child = plan->children[ci];
            if (plan->token_ids[child] == pt) {
                next_u = child;
                break;
            }
        }
        if (next_u < 0) break;
        cur_u = next_u;
    }

    const int accepted = n_commit - 1;
    const int next_pos = pre_pos + n_commit;

    // Advance device PLE history over winning tree nodes `plan->token_ids[win_path[k]]`
    for (int k = 0; k < n_commit; ++k) {
        const int32_t fed = plan->token_ids[d_win_path[k]];
        d_ple_hist->prev2 = d_ple_hist->prev1;
        d_ple_hist->prev1 = fed;
    }

    *d_n_commit             = n_commit;
    d_ctrl->last_accepted   = accepted;
    d_ctrl->last_n_commit   = n_commit;
    d_ctrl->emitted_tokens += n_commit;
    d_ctrl->next_anchor_tok = last_pred;
    d_ctrl->next_anchor_pos = next_pos;
    *d_anchor_tok           = last_pred;
    *d_anchor_pos           = next_pos;

    const uint32_t rnd = d_ctrl->rounds_executed;
    d_ctrl->rounds_executed = rnd + 1u;

    if (rnd < kSpecWhileMaxRnd) {
        SpecWhileRoundRecord& rec = d_io->rounds[rnd];
        rec.accepted_draft = accepted;
        for (int k = 0; k < n_commit; ++k) {
            const int u = d_win_path[k];
            rec.draft_tok[k] = plan->token_ids[u];
            rec.pred_tok[k]  = d_out_tok[u];
        }
        d_io->rounds_executed = rnd + 1u;
        d_io->next_anchor_tok = last_pred;
        d_io->next_anchor_pos = next_pos;
        __threadfence_system();
        rec.n_commit_ready    = n_commit;
    }

    if (is_while) {
        bool stop = hit_eos ||
                    (rnd + 1u >= d_ctrl->max_rounds) ||
                    (d_ctrl->emitted_tokens >= d_ctrl->max_emit_tokens) ||
                    (next_pos + d_ctrl->B + 2 > d_ctrl->max_ctx);
        if (!stop) {
            int32_t cancel = 0;
            asm volatile("ld.acquire.sys.global.s32 %0, [%1];"
                         : "=r"(cancel)
                         : "l"(const_cast<int32_t*>(reinterpret_cast<volatile int32_t*>(&d_io->host_cancel)))
                         : "memory");
            if (cancel != 0) stop = true;
        }
        if (!stop && d_ple_io_split_root != nullptr) {
            const uint32_t next_rseq = d_ple_hist->root_req_seq + 1u;
            d_ple_hist->root_req_seq = next_rseq;
            d_ple_io_split_root->root_tok        = last_pred;
            d_ple_io_split_root->root_hist_prev1 = d_ple_hist->prev1;
            d_ple_io_split_root->root_hist_prev2 = d_ple_hist->prev2;
            __threadfence_system();
            uint32_t* rseq_raw = const_cast<uint32_t*>(&d_ple_io_split_root->root_req_seq);
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(rseq_raw), "r"(next_rseq) : "memory");
        }
        const unsigned int keep = stop ? 0u : 1u;
        cudaGraphSetConditional(while_handle, keep);
        if (use_if_draft) {
            cudaGraphSetConditional(if_draft_handle, keep);
        }
    }
}
#endif

static inline kernels::exl3::Exl3ExpertWeights to_exl3_ew(const Exl3ExpertWeightsPod& p) noexcept {
    kernels::exl3::Exl3ExpertWeights ew{};
    ew.trellis_base              = p.trellis_base;
    ew.trellis_expert_stride_u16 = p.trellis_expert_stride_u16;
    ew.suh_base                  = p.suh_base;
    ew.svh_base                  = p.svh_base;
    ew.trellis_ptrs              = p.trellis_ptrs;
    ew.suh_ptrs                  = p.suh_ptrs;
    ew.svh_ptrs                  = p.svh_ptrs;
    return ew;
}

static inline kernels::exl3::Exl3MoeCsrDesc to_exl3_csr(const Exl3MoeCsrDescPod& p) noexcept {
    kernels::exl3::Exl3MoeCsrDesc csr{};
    csr.d_u_active  = p.d_u_active;
    csr.active_exp  = p.active_exp;
    csr.tok_offsets = p.tok_offsets;
    csr.tok_ids     = p.tok_ids;
    csr.out_row_ids = p.out_row_ids;
    csr.max_active  = p.max_active;
    return csr;
}

// ============================================================================
// Wave F4/F5 Runtime Env Toggles (paired A/B on RTX 5090!)
//   - OPTC_FN_F4_ALL            (default 0): master opt-in for F4 MoE prefill levers
//   - OPTC_FN_F5_ALL            (default 0): master opt-in for F5 prefill levers (EXL3->MXFP4 1T + T_chunk=4096 auto-shrink w/ BM=64 MoE!)
//   - OPTC_FN_EXL3_MXFP4_PREFILL(default 0): F5-P1 fused horizontally-batched EXL3->MXFP4 dense prefill
//                                            (0=OFF INT8-TC, 1=1T 823TF fused batched, 2=2T residual, 3=W4A8)
//   - OPTC_FN_MOE_I8_FAST       (default 0): F5-P3b i8tc_bm64 structural salvage: 0-SMEM dual Gate+Up input_had_i8
//                                            (48 warps/SM, 1x X load) + direct L2-hot W1->W2 g128 INT8 + 1 worklist
//   - OPTC_FN_MOE_W2_WIN        (default 0): L2-hot <=16 MiB tile-windowed PREQUANT_A on MoE W2
//   - OPTC_FN_MOE_W1_WIN        (default 0): 4-warp L2-hot <=15 MiB tile-windowed PREQUANT_A on MoE W1 (auto ON if X_q > WS!)
//   - OPTC_FN_MOE_BM128         (default 0): wider BM=128 x BN=128 x BK=64 2-CTA/SM in-SMEM EXL3 MoE INT8-TC prefill
// ============================================================================
static inline bool fn_gemm_env_bool(const char* name, bool def_val) noexcept {
    const char* s = std::getenv(name);
    if (!s || !*s) return def_val;
    return std::atoi(s) != 0;
}

static inline bool fn_device_supports_sm120() noexcept {
    static const bool supported = []() -> bool {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return major >= 12;
    }();
    return supported;
}

static inline bool fn_f4_all_enabled() noexcept {
    static const bool v = fn_gemm_env_bool("OPTC_FN_F4_ALL", false);
    return v;
}

static inline bool fn_f5_all_enabled() noexcept {
    static const bool v = fn_gemm_env_bool("OPTC_FN_F5_ALL", false);
    return v;
}

static inline int fn_exl3_mxfp4_prefill_mode() noexcept {
    static const int mode = []() -> int {
        if (!fn_device_supports_sm120()) return 0; // kind::mxf4.m16n8k64 requires Blackwell sm_120+
        const char* s = std::getenv("OPTC_FN_EXL3_MXFP4_PREFILL");
        if (!s || !*s) return fn_f5_all_enabled() ? 1 : 0; // Default OFF until RTX 5090 gated!
        const int p = std::atoi(s);
        return (p >= 0 && p <= 3) ? p : 0;
    }();
    return mode;
}

static inline bool fn_moe_w2_win_enabled() noexcept {
    static const bool v = fn_gemm_env_bool("OPTC_FN_MOE_W2_WIN", fn_f4_all_enabled());
    return v;
}

static inline bool fn_moe_w1_win_enabled() noexcept {
    static const bool v = fn_gemm_env_bool("OPTC_FN_MOE_W1_WIN", fn_f4_all_enabled());
    return v;
}

static inline bool fn_moe_bm128_enabled() noexcept {
    static const bool v = fn_gemm_env_bool("OPTC_FN_MOE_BM128", fn_f4_all_enabled());
    return v;
}

static inline bool fn_moe_i8_fast_enabled() noexcept {
    static const bool v = fn_gemm_env_bool("OPTC_FN_MOE_I8_FAST", false);
    return v;
}

static inline size_t fn_align256_gemm(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

// ============================================================================
// Wave F5-P1: Fused Horizontally-Batched EXL3 -> Blackwell MXFP4 (`823 TF`) Dense Prefill
//   - Covers ALL Flash-Next dense EXL3 projections (`T > 64`, `K % 128 == 0`, `N % 128 == 0`,
//     `bits_x2 in {2,3,4,5,6,7,8,10}` incl. 1.5 bpw, both FP16 and BF16 inputs!):
//       * GDN `in_qkv + in_z` (`N=10240+6144=16384`) & `out_proj` (`K=6144, N=2560`)
//       * QSA `q + k + v + idx` (`N=12288+512+512+640=13952`) & `o_proj` (`BF16, K=6144, N=2560`)
//       * Shared `gate + up` (`N=640+640=1280`) & `down_proj` (`K=640, N=2560`)
//   - Strictly `34.0 KiB` static SMEM (`<= 48 KiB`, 2 CTAs/SM), `0 B` spills, `0 [R+UR]`, PDL-enabled!
//   - True horizontal batching across up to 8 projections (even with mixed `bits_x2`!) eliminates
//     64-CTA wave starvation on narrow `N=512/640` projections (`qsa_k/v/idx`, `shared_gate/up`).
// ============================================================================
struct FnBatchedMxfp4QuantDesc {
    const __half* suh[4];
    uint32_t*     xq[4];
    uint8_t*      xsc[4];
    int           n_uniq;
};

struct FnBatchedMxfp4ProjDesc {
    const uint16_t* trellis[8];
    const __half*   svh[8];
    __half*         Y[8];
    int             N[8];
    int             chunk_off[9]; // Prefix sum of `N[p] >> 7`
    int             proj_a_idx[8];
    int             num_projs;
};

struct FnBatchedMxfp4XPtrs {
    const uint32_t* xq[4];
    const uint8_t*  xsc[4];
};

// Zero-FP64 Blackwell UE8M0 scale helpers (shared by F5-P1 dense MXFP4 + F5-P3 MoE MXFP4!):
//   - `fn_ue8m0_from_amax_e2m1_fast`: 1-cycle HW `cvt.rp.satfinite.ue8m0x2.f32` (replaces 1/64-rate FP64 div!)
//   - `fn_ue8m0_from_iamax_i8`:       3-cycle bit-exact INT32 UE8M0 for `int8` EXL3 weights (`iamax in [0..128]`)
static __device__ __forceinline__ uint8_t fn_ue8m0_from_amax_e2m1_fast(float amax) {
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

static __device__ __forceinline__ uint8_t fn_ue8m0_from_iamax_i8(int iamax) {
    if (iamax <= 0) return 0x7Fu;
    if (iamax == 1) return 125u;
    const uint32_t q = (static_cast<uint32_t>(iamax - 1) * 43691u) >> 17;
    return static_cast<uint8_t>(126u + (32u - static_cast<uint32_t>(__clz(q))));
}

// Step 1a: Single-projection 0-SMEM 8-row `suh`-cached `X * suh * H_128 -> MXFP4` (FP16 or BF16 input)
template <typename InT>
static __global__ __launch_bounds__(256)
void fn_exl3_had_128_quant_mxfp4_1t_kernel(
    const InT*    __restrict__ X,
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
        const uint8_t sc    = fn_ue8m0_from_amax_e2m1_fast(amax);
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

// Step 1b: Batched 0-SMEM 8-row X-quant: reads `X[row]` ONCE across up to 4 unique `suh` pointers!
static __global__ __launch_bounds__(256)
void fn_exl3_had_128_quant_mxfp4_1t_batched_kernel(
    const __half* __restrict__ X,
    FnBatchedMxfp4QuantDesc desc,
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
            const uint8_t sc    = fn_ue8m0_from_amax_e2m1_fast(amax);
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

// Step 2a: Reconstruct EXL3 trellis slice (`bits_x2 <= 10`, incl. 1.5 bpw!) directly to MXFP4 (E2M1 + UE8M0 g32)
template <int BITS_X2>
static __global__ __launch_bounds__(256)
void fn_exl3_reconstruct_mxfp4_nk_slice_kernel(
    const uint16_t* __restrict__ trellis,
    uint32_t*       __restrict__ W_q4,   // [N_slice, K/8]
    uint8_t*        __restrict__ W_sc,   // [N_slice, K/32]
    int n_tiles_full, int n_tile_offset, int K
) {
    using namespace kernels::exl3::detail;
    using namespace kernels::mxfp4;
    static_assert(BITS_X2 <= 10, "reconstruct_mxfp4 supports bits_x2 <= 10");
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
        const uint8_t sc   = fn_ue8m0_from_iamax_i8(iamax);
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

// Step 2b: Horizontally-batched EXL3 -> MXFP4 reconstruction across uniform-`bits_x2` projections in ONE launch!
template <int BITS_X2>
static __global__ __launch_bounds__(256)
void fn_exl3_reconstruct_mxfp4_nk_batched_kernel(
    FnBatchedMxfp4ProjDesc desc,
    uint32_t* __restrict__ W_q4, // [ch_cur * 128, K/8]
    uint8_t*  __restrict__ W_sc, // [ch_cur * 128, K/32]
    int ch_start, int K
) {
    using namespace kernels::exl3::detail;
    using namespace kernels::mxfp4;
    static_assert(BITS_X2 <= 10, "reconstruct_mxfp4_batched supports bits_x2 <= 10");
    constexpr int kTileU16  = 8 * BITS_X2;
    constexpr int kTileU32  = 4 * BITS_X2;
    constexpr int kWarpInt4 = 2 * BITS_X2;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kb   = static_cast<int>(blockIdx.y);
    const int nb   = static_cast<int>(blockIdx.x);

    const int global_ch = ch_start + (nb >> 2);
    int proj = 0;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        if (p < desc.num_projs && global_ch >= desc.chunk_off[p] && global_ch < desc.chunk_off[p + 1]) {
            proj = p;
        }
    }
    const int n_tiles_full = desc.N[proj] >> 4;
    const int local_nb     = (global_ch - desc.chunk_off[proj]) * 4 + (nb & 3);
    const uint16_t* const trellis = desc.trellis[proj];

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
        const uint8_t sc   = fn_ue8m0_from_iamax_i8(iamax);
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

// Step 3: Horizontally-Batched Fused `823 TF` MXFP4 GEMM (`BM=128, BN=128, BK=128`) +
// Exact FP32 Hadamard-128 + `svh` -> direct FP16 `Y[p]` (`34.0 KiB` SMEM, 2 CTAs/SM, 0 B spills, 0 [R+UR]!)
static __global__ __launch_bounds__(256, 2)
void fn_exl3_batched_mxfp4_had_epilogue_gemm_bm128_kernel(
    FnBatchedMxfp4XPtrs          xptrs,
    const uint32_t* __restrict__ W_q4,   // [ch_cur * 128, K/8]
    const uint8_t*  __restrict__ W_sc,   // [ch_cur * 128, K/32]
    FnBatchedMxfp4ProjDesc       desc,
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
    const __half*   svh   = desc.svh[0];
    __half*         Y_out = desc.Y[0];
    int             proj_N   = desc.N[0];
    int             proj_ch0 = desc.chunk_off[0];
    int             u_idx    = desc.proj_a_idx[0];
    if (desc.num_projs > 1) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            if (p < desc.num_projs && global_ch >= desc.chunk_off[p] && global_ch < desc.chunk_off[p + 1]) {
                svh      = desc.svh[p];
                Y_out    = desc.Y[p];
                proj_N   = desc.N[p];
                proj_ch0 = desc.chunk_off[p];
                u_idx    = desc.proj_a_idx[p];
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
            store4_from_f32(Y_out + static_cast<size_t>(mg) * static_cast<size_t>(ldy), lane, vf.x, vf.y, vf.z, vf.w);
        }
    }
}

// Optional 2T / W4A8 ablation helpers (`OPTC_FN_EXL3_MXFP4_PREFILL=2` or `3`)
template <typename InT>
static __global__ __launch_bounds__(256)
void fn_exl3_had_128_to_bf16_kernel(
    const InT*     __restrict__ X,
    const __half*  __restrict__ suh,
    __nv_bfloat16* __restrict__ X_had_bf16,
    int M, int K
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    const int row  = static_cast<int>(blockIdx.y);
    const int blk  = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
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

static __global__ __launch_bounds__(256)
void fn_exl3_post_had_svh_bf16_to_f16_kernel(
    const __nv_bfloat16* __restrict__ Y_bf16,
    const __half*        __restrict__ svh,
    __half*              __restrict__ Y_out,
    int M, int N_slice, int64_t ldy,
    float post_scale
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
    store4_from_f32(Y_out + static_cast<size_t>(row) * static_cast<size_t>(ldy) + col, lane, v0, v1, v2, v3);
}

static inline cudaError_t launch_fn_exl3_reconstruct_mxfp4_slice(
    const uint16_t* trellis, uint32_t* W_q4, uint8_t* W_sc,
    int K, int N_full, int n_start, int n_cur, int bits_x2, bool enable_pdl, cudaStream_t stream
) {
    const dim3 grid(static_cast<unsigned>(n_cur / 32), static_cast<unsigned>(K / 128));
    const int n_tiles_full = N_full >> 4;
    const int n_tile_off   = n_start >> 4;
    return kernels::exl3::detail::dispatch_bits_x2(bits_x2, [&](auto btag) -> cudaError_t {
        constexpr int BX2 = decltype(btag)::value;
        if constexpr (BX2 <= 10) {
            return kernels::exl3::detail::launch_exl3_kernel(
                enable_pdl, grid, dim3(256), 0, stream,
                fn_exl3_reconstruct_mxfp4_nk_slice_kernel<BX2>,
                trellis, W_q4, W_sc, n_tiles_full, n_tile_off, K);
        }
        return cudaErrorInvalidValue;
    });
}

static inline cudaError_t launch_fn_exl3_reconstruct_mxfp4_batched(
    const FnBatchedMxfp4ProjDesc& desc, uint32_t* W_q4, uint8_t* W_sc,
    int ch_start, int ch_cur, int K, int bits_x2, bool enable_pdl, cudaStream_t stream
) {
    const dim3 grid(static_cast<unsigned>(ch_cur * 4), static_cast<unsigned>(K / 128));
    return kernels::exl3::detail::dispatch_bits_x2(bits_x2, [&](auto btag) -> cudaError_t {
        constexpr int BX2 = decltype(btag)::value;
        if constexpr (BX2 <= 10) {
            return kernels::exl3::detail::launch_exl3_kernel(
                enable_pdl, grid, dim3(256), 0, stream,
                fn_exl3_reconstruct_mxfp4_nk_batched_kernel<BX2>,
                desc, W_q4, W_sc, ch_start, K);
        }
        return cudaErrorInvalidValue;
    });
}

static inline cudaError_t launch_fn_exl3_batched_mxfp4_gemm(
    const FnBatchedMxfp4XPtrs& xptrs, const uint32_t* W_q4, const uint8_t* W_sc,
    const FnBatchedMxfp4ProjDesc& desc, int M, int ch_cur, int ch_start, int K,
    float post_scale, bool enable_pdl, cudaStream_t stream
) {
    static std::atomic<bool> s_carveout_done{false};
    if (!s_carveout_done.load(std::memory_order_relaxed)) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(fn_exl3_batched_mxfp4_had_epilogue_gemm_bm128_kernel,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            s_carveout_done.store(true, std::memory_order_relaxed);
        }
    }
    const dim3 grid(static_cast<unsigned>(ch_cur), static_cast<unsigned>((M + 127) / 128));
    return kernels::exl3::detail::launch_exl3_kernel(
        enable_pdl, grid, dim3(256), 0, stream,
        fn_exl3_batched_mxfp4_had_epilogue_gemm_bm128_kernel,
        xptrs, W_q4, W_sc, desc, M, ch_cur, ch_start, K, post_scale);
}

template <typename InT>
static inline cudaError_t run_fn_exl3_mxfp4_dense_single(
    const InT* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    __half* Y, int M, int K, int N, int bits_x2,
    void* ws, size_t ws_bytes, cudaStream_t stream, int mode, bool skip_x_quant = false
) {
    using namespace kernels::mxfp4;
    if ((K & 127) != 0 || (N & 127) != 0 || bits_x2 > 10 ||
        !kernels::exl3::is_supported_bits_x2(bits_x2) || ws == nullptr) {
        return cudaErrorInvalidValue;
    }
    const uintptr_t raw     = reinterpret_cast<uintptr_t>(ws);
    const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
    const size_t pad        = static_cast<size_t>(aligned - raw);
    if (pad >= ws_bytes) return cudaErrorInvalidValue;
    uint8_t* p = reinterpret_cast<uint8_t*>(aligned);
    size_t rem = ws_bytes - pad;

    const bool enable_pdl = (kernels::exl3::dispatch_control().enable_pdl != 0);
    const float post_sc   = kernels::exl3::kMul1Int8Scale * kernels::exl3::kHad128Scale;

    if (mode == 1) {
        const size_t xq_b  = fn_align256_gemm(static_cast<size_t>(M) * (K >> 1));
        const size_t xsc_b = fn_align256_gemm(static_cast<size_t>(M) * (K >> 5));
        if (rem <= xq_b + xsc_b + (512ULL << 10)) return cudaErrorInvalidValue;
        uint32_t* xq0 = reinterpret_cast<uint32_t*>(p); p += xq_b;  rem -= xq_b;
        uint8_t*  xs0 = p;                              p += xsc_b; rem -= xsc_b;
        if (!skip_x_quant) {
            const int n_blks = K >> 7;
            const dim3 g_q(static_cast<unsigned>((n_blks + 7) / 8), static_cast<unsigned>((M + 7) / 8));
            cudaError_t eq = kernels::exl3::detail::launch_exl3_kernel(
                enable_pdl, g_q, dim3(256), 0, stream,
                fn_exl3_had_128_quant_mxfp4_1t_kernel<InT>,
                X, suh, xq0, xs0, M, K);
            if (eq != cudaSuccess) return eq;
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
        const size_t wq_b = fn_align256_gemm(static_cast<size_t>(slice_n) * (K >> 1));
        uint32_t* wq  = reinterpret_cast<uint32_t*>(p);
        uint8_t*  wsc = p + wq_b;

        FnBatchedMxfp4XPtrs xptrs{};
        xptrs.xq[0]  = xq0;
        xptrs.xsc[0] = xs0;
        FnBatchedMxfp4ProjDesc desc{};
        desc.trellis[0]    = trellis;
        desc.svh[0]        = svh;
        desc.Y[0]          = Y;
        desc.N[0]          = N;
        desc.chunk_off[0]  = 0;
        desc.chunk_off[1]  = N >> 7;
        desc.proj_a_idx[0] = 0;
        desc.num_projs     = 1;

        for (int n_start = 0; n_start < N; n_start += slice_n) {
            const int n_cur = (n_start + slice_n <= N) ? slice_n : (N - n_start);
            cudaError_t err = launch_fn_exl3_reconstruct_mxfp4_slice(
                trellis, wq, wsc, K, N, n_start, n_cur, bits_x2, enable_pdl, stream);
            if (err != cudaSuccess) return err;
            err = launch_fn_exl3_batched_mxfp4_gemm(
                xptrs, wq, wsc, desc, M, n_cur >> 7, n_start >> 7, K, post_sc, enable_pdl, stream);
            if (err != cudaSuccess) return err;
        }
        return cudaSuccess;
    }

    // Modes 2 (2-Term Residual MXFP4) & 3 (W4A8 mxf8f6f4)
    const size_t x_bf_b = fn_align256_gemm(static_cast<size_t>(M) * K * sizeof(__nv_bfloat16));
    const size_t xq_b   = (mode == 3)
        ? fn_align256_gemm(static_cast<size_t>(M) * K)
        : fn_align256_gemm(static_cast<size_t>(M) * (K >> 1));
    const size_t xsc_b  = fn_align256_gemm(static_cast<size_t>(M) * (K >> 5));
    const size_t x_need = x_bf_b + ((mode == 2) ? (2ULL * (xq_b + xsc_b)) : (xq_b + xsc_b));
    if (rem <= x_need + (1ULL << 20)) return cudaErrorInvalidValue;

    __nv_bfloat16* x_bf = reinterpret_cast<__nv_bfloat16*>(p); p += x_bf_b; rem -= x_bf_b;
    uint32_t* xq0 = reinterpret_cast<uint32_t*>(p); p += xq_b;  rem -= xq_b;
    uint8_t*  xs0 = p;                              p += xsc_b; rem -= xsc_b;
    uint32_t* xq1 = nullptr;
    uint8_t*  xs1 = nullptr;
    if (mode == 2) {
        xq1 = reinterpret_cast<uint32_t*>(p); p += xq_b;  rem -= xq_b;
        xs1 = p;                              p += xsc_b; rem -= xsc_b;
    }
    if (!skip_x_quant) {
        const int n_blks = K >> 7;
        const dim3 grid(static_cast<unsigned>((n_blks + 7) / 8), static_cast<unsigned>(M));
        fn_exl3_had_128_to_bf16_kernel<InT><<<grid, 256, 0, stream>>>(X, suh, x_bf, M, K);
        if (mode == 2) launch_quant_bf16_to_mxfp4_2t(x_bf, xq0, xs0, xq1, xs1, M, K, stream);
        else           launch_quant_bf16_to_mxfp8_g32(x_bf, xq0, xs0, M, K, stream);
    }

    const size_t bytes_per_n = (static_cast<size_t>(K) >> 1) + (static_cast<size_t>(K) >> 5) +
                               static_cast<size_t>(M) * sizeof(__nv_bfloat16) + 256ULL;
    int max_slice_n = static_cast<int>((rem / bytes_per_n) & ~127ULL);
    if (max_slice_n < 128) return cudaErrorInvalidValue;
    if (max_slice_n > 16384) max_slice_n = 16384;
    int slice_n = N;
    if (N > max_slice_n) {
        const int ns = (N + max_slice_n - 1) / max_slice_n;
        slice_n = (((N + ns - 1) / ns + 127) / 128) * 128;
        if (slice_n > max_slice_n) slice_n = max_slice_n;
    }

    const size_t wq_b  = fn_align256_gemm(static_cast<size_t>(slice_n) * (K >> 1));
    const size_t wsc_b = fn_align256_gemm(static_cast<size_t>(slice_n) * (K >> 5));
    uint32_t*      wq  = reinterpret_cast<uint32_t*>(p);
    uint8_t*       wsc = p + wq_b;
    __nv_bfloat16* ybf = reinterpret_cast<__nv_bfloat16*>(p + wq_b + wsc_b);

    for (int n_start = 0; n_start < N; n_start += slice_n) {
        const int n_cur = (n_start + slice_n <= N) ? slice_n : (N - n_start);
        cudaError_t err = launch_fn_exl3_reconstruct_mxfp4_slice(
            trellis, wq, wsc, K, N, n_start, n_cur, bits_x2, false, stream);
        if (err != cudaSuccess) return err;
        if (mode == 2) launch_mxfp4_dense_prefill_2t(xq0, xs0, xq1, xs1, wq, wsc, ybf, M, n_cur, K, 1.0f, stream);
        else           launch_mxf8f6f4_dense_prefill(xq0, xs0, wq, wsc, ybf, M, n_cur, K, 1.0f, stream);
        const int nb_out = n_cur >> 7;
        const dim3 g_ep(static_cast<unsigned>((nb_out + 7) / 8), static_cast<unsigned>(M));
        fn_exl3_post_had_svh_bf16_to_f16_kernel<<<g_ep, 256, 0, stream>>>(
            ybf, (svh != nullptr) ? (svh + n_start) : nullptr, Y + n_start,
            M, n_cur, static_cast<int64_t>(N), post_sc);
    }
    return cudaGetLastError();
}

// Wave F4-1: 4-warp (128-thread, 16 warps/SM) L2-hot tile-windowed `input_had_i8` kernel.
// Eliminates the 9-step binary search over `tok_offsets[0..U]` (reads `work[t_idx]` directly!) and
// writes compact L2-resident `X_q_win[win_tiles * BM, K]` (<= 15 MiB << 96 MiB RTX 5090 L2!).
// Strictly respects Dead-End #40 (single-bank 4-warp, NEVER 2-warp dual_win, NEVER 100 MiB unwindowed!).
template <int BM>
static __global__ __launch_bounds__(128)
void fn_exl3_moe_input_had_i8_tile_win_kernel(
    const __half*                          __restrict__ X,
    kernels::exl3::Exl3ExpertWeights                    weights,
    kernels::exl3::Exl3MoeCsrDesc                       csr,
    const int32_t*                         __restrict__ d_total_tiles,
    const kernels::exl3::detail::MoeTileWork* __restrict__ work,
    int8_t*                                __restrict__ X_q_win,
    float*                                 __restrict__ row_scales,
    const int                                           tile_beg,
    const int                                           K
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    constexpr int kCtasPerTile = BM / 4;

    pdl_wait();
    const int local_t = static_cast<int>(blockIdx.x) / kCtasPerTile;
    const int t_idx   = tile_beg + local_t;
    if (t_idx >= *d_total_tiles) {
        pdl_trigger();
        return;
    }

    const MoeTileWork tw = work[t_idx];
    const int p_start = csr.tok_offsets[0];
    const int off0    = csr.tok_offsets[tw.u];
    const int off1    = csr.tok_offsets[tw.u + 1];
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int r       = (static_cast<int>(blockIdx.x) % kCtasPerTile) * 4 + warp;
    const int p       = off0 + tw.m_off + r;
    if (p >= off1) {
        pdl_trigger();
        return;
    }

    extern __shared__ half s_xh_dyn[];
    half* const sh_w = s_xh_dyn + static_cast<size_t>(warp) * K;
    const uint4* const sh_u4 = reinterpret_cast<const uint4*>(sh_w);

    const int e       = csr.active_exp[tw.u];
    const int n_ch    = K >> 7;
    const int k_u4    = K >> 3;
    const int local_p = p - p_start;
    const half* const suh_e = get_expert_suh(weights, e, K);
    const int tok = (csr.tok_ids != nullptr) ? csr.tok_ids[p] : p;
    const half* const x_row = X + static_cast<size_t>(tok) * K;

    half2 hmax_v = __float2half2_rn(0.0f);
    for (int ch = 0; ch < n_ch; ++ch) {
        float v0, v1, v2, v3;
        load4_f32(x_row + ch * 128, lane, v0, v1, v2, v3);
        if (suh_e != nullptr) {
            float s0, s1, s2, s3;
            load4_f32(suh_e + ch * 128, lane, s0, s1, s2, s3);
            v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
        }
        had_128_warp_f32(v0, v1, v2, v3, lane, kHad128Scale);
        const half2 h01 = __floats2half2_rn(v0, v1);
        const half2 h23 = __floats2half2_rn(v2, v3);
        hmax_v = __hmax2(hmax_v, __habs2(h01));
        hmax_v = __hmax2(hmax_v, __habs2(h23));
        uint2 raw2;
        raw2.x = *reinterpret_cast<const uint32_t*>(&h01);
        raw2.y = *reinterpret_cast<const uint32_t*>(&h23);
        reinterpret_cast<uint2*>(sh_w + ch * 128)[lane] = raw2;
    }
    float am = fmaxf(__low2float(hmax_v), __high2float(hmax_v));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    __syncwarp();

    if (lane == 0) row_scales[local_p] = am * (1.0f / 127.0f);
    const float inv_sc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    const int dst_row = local_t * BM + r;
    uint2* const dst = reinterpret_cast<uint2*>(X_q_win + static_cast<size_t>(dst_row) * K);
    for (int c = lane; c < k_u4; c += 32) {
        const uint4 raw = sh_u4[c];
        uint2 q2;
        q2.x = quant4_h2_to_i8_u32(raw.x, raw.y, inv_sc, true);
        q2.y = quant4_h2_to_i8_u32(raw.z, raw.w, inv_sc, true);
        dst[c] = q2;
    }
    pdl_trigger();
}

// Wave F4-1b: L2-hot tile-windowed W2 quantizer for `BM=128` (16 CTAs/tile, 8 rows/CTA, 1-pass with `in_row_amax`!)
static __global__ __launch_bounds__(256)
void fn_exl3_moe_quant_tile_win_bm128_kernel(
    const __half*                          __restrict__ X_had,
    kernels::exl3::Exl3MoeCsrDesc                       csr,
    const int32_t*                         __restrict__ d_total_tiles,
    const kernels::exl3::detail::MoeTileWork* __restrict__ work,
    const float*                           __restrict__ in_row_amax,
    int8_t*                                __restrict__ X_q_win,
    float*                                 __restrict__ row_scales,
    const int                                           tile_beg,
    const int                                           K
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
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int r       = (static_cast<int>(blockIdx.x) & 15) * 8 + warp;
    const int p       = off0 + tw.m_off + r;
    if (p >= off1) {
        pdl_trigger();
        return;
    }

    const int local_p = p - p_start;
    const int k_u4    = K >> 3;
    const uint4* const src = reinterpret_cast<const uint4*>(X_had + static_cast<size_t>(p) * K);

    float am = 0.0f;
    if (in_row_amax != nullptr) {
        am = in_row_amax[local_p];
    } else {
        half2 hmax_v = __float2half2_rn(0.0f);
        for (int c = lane; c < k_u4; c += 32) {
            const uint4 raw = src[c];
            hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&raw.x)));
            hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&raw.y)));
            hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&raw.z)));
            hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&raw.w)));
        }
        am = fmaxf(__low2float(hmax_v), __high2float(hmax_v));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    }

    if (lane == 0) row_scales[local_p] = am * (1.0f / 127.0f);
    const float inv_sc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    const int dst_row = local_t * 128 + r;
    uint2* const dst = reinterpret_cast<uint2*>(X_q_win + static_cast<size_t>(dst_row) * K);
    for (int c = lane; c < k_u4; c += 32) {
        const uint4 raw = src[c];
        uint2 q2;
        q2.x = quant4_h2_to_i8_u32(raw.x, raw.y, inv_sc, true);
        q2.y = quant4_h2_to_i8_u32(raw.z, raw.w, inv_sc, true);
        dst[c] = q2;
    }
    pdl_trigger();
}

// Wave F4-2: Wider `BM=128 x BN=128 x BK=64` In-SMEM EXL3 MoE INT8-TC Kernel (`36..42 KiB <= 48 KiB`, 0 B spills!).
// Halves EXL3 trellis HBM reads + dequant ALU on hot experts (T=2048 Zipf) and across ALL 512 experts at T=4096!
// Race-free 2-stage A/B/packed pipeline: `packed[cur]` issued before MMA, `A[cur]` issued after `__syncthreads()`.
template <int BITS_X2, bool POST_HAD, bool FUSE_SWIGLU>
static __global__ __launch_bounds__(256, 2)
void fn_exl3_moe_csr_i8tc_bm128_kernel(
    const int8_t*                          __restrict__ X_q_win,      // [win_tiles * 128, K] int8
    const float*                           __restrict__ row_scales,   // [slots]
    kernels::exl3::Exl3ExpertWeights                    weights,
    kernels::exl3::Exl3MoeCsrDesc                       csr,
    const int32_t*                         __restrict__ d_total_tiles,
    const kernels::exl3::detail::MoeTileWork* __restrict__ work,
    __half*                                __restrict__ Y,
    const int                                           K,
    const int                                           N,
    const int                                           tile_beg,
    const kernels::exl3::detail::Exl3PostHadDesc        post_had,
    float*                                 __restrict__ out_row_amax,
    const bool                                          l2_evict_first = false
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    static_assert(BITS_X2 <= 10, "fn_i8tc_bm128 is gated to bits_x2 <= 10");
    constexpr int BM = 128, BN = 128, BK = 64;
    constexpr int WM = 64, WN = 32;
    constexpr int MT = 4, NT = 4;
    constexpr int EP_STRIDE = 132;
    constexpr int kTileU16  = 8 * BITS_X2;
    constexpr int kTileU32  = 4 * BITS_X2;
    constexpr int kWarpU4   = 4 * BITS_X2;

    pdl_wait();

    const int local_t = static_cast<int>(blockIdx.y);
    const int t_idx   = tile_beg + local_t;
    if (t_idx >= *d_total_tiles) {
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
    const int wm     = warp >> 2; // 0..1 (64 rows/warp)
    const int wn     = warp & 3;  // 0..3 (32 cols/warp)
    const int k_sl   = warp & 3;  // 0..3
    const int n_half = warp >> 2; // 0..1

    const int e        = csr.active_exp[u];
    const int n_tiles  = N >> 4;
    const int k_slices = K >> 4;
    const int KT       = K / BK;
    const size_t default_stride_u16 = static_cast<size_t>(k_slices) * n_tiles * kTileU16;
    const uint16_t* const trellis_e = get_expert_trellis(weights, e, default_stride_u16);

    union alignas(64) ShMem {
        struct {
            int8_t A[2][BM * BK];         // 16,384 B (2-stage!)
            int8_t B[2][BN * BK];         // 16,384 B (2-stage!)
            uint4  packed[2][8][kWarpU4]; //  4,096..10,240 B (36..42 KiB <= 48 KiB!)
        } k;
        int32_t ep[32][EP_STRIDE];        // 16,896 B (4 passes x 32 rows)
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
    const int a_row1 = a_row0 + 64;
    const int a_grp  = tid & 3;
    const int a_sw   = a_grp ^ ((a_row0 >> 1) & 3);
    const uint32_t sA_wr0 = sA_base + static_cast<uint32_t>(a_row0 * BK + a_sw * 16);

    const int col0  = lane >> 2;
    const int u16_0 = lane & 3;
    const int u16_1 = u16_0 + 4;
    const int b_sw  = k_sl ^ ((col0 >> 1) & 3);

    const int cur_m        = min(BM, m_u - m_off);
    const int p_base       = off0 + m_off;
    const int local_p_base = p_base - p_start;
    const bool valid_a0    = (a_row0 < cur_m);
    const bool valid_a1    = (a_row1 < cur_m);

    const int8_t* const gAq_row0 = valid_a0
        ? (X_q_win + static_cast<size_t>(local_t * BM + a_row0) * K + a_grp * 16) : nullptr;
    const int8_t* const gAq_row1 = valid_a1
        ? (X_q_win + static_cast<size_t>(local_t * BM + a_row1) * K + a_grp * 16) : nullptr;

    const uint64_t trellis_l2_pol = l2_evict_first ? optc::kernels::optc_l2_evict_first_policy() : 0ULL;

    auto issue_a = [&](int st, int kt_idx) {
        const uint32_t dst_st = sA_wr0 + static_cast<uint32_t>(st * (BM * BK));
        cp_async_cg_16_u32(dst_st,         gAq_row0 + kt_idx * BK, valid_a0);
        cp_async_cg_16_u32(dst_st + 4096u, gAq_row1 + kt_idx * BK, valid_a1);
    };
    auto issue_packed = [&](int st, int kt_idx) {
        const uint4* src = g_trellis_base + static_cast<size_t>(kt_idx * 4) * slice_stride_u4;
        uint4* dst = sh.k.packed[st][warp];
        #pragma unroll
        for (int idx = lane; idx < kWarpU4; idx += 32) {
            cp_async_cg_16_trellis_moe(dst + idx, src + idx, l2_evict_first, trellis_l2_pol);
        }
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
    auto dequant_b = [&](int sb_idx) { dequant_b_range(sb_idx, 0, 4); };

    int32_t acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    // Prologue: stage 0 & stage 1 (A + packed)
    issue_a(0, 0);
    issue_packed(0, 0);
    cp_async_commit();
    if (KT > 1) {
        issue_a(1, 1);
        issue_packed(1, 1);
        cp_async_commit();
        cp_async_wait<1>();
    } else {
        cp_async_wait<0>();
    }
    __syncwarp();
    dequant_b(0);
    __syncthreads();

    const bool warp_has_m0 = (wm * WM      < cur_m);
    const bool warp_has_m1 = (wm * WM + 16 < cur_m);
    const bool warp_has_m2 = (wm * WM + 32 < cur_m);
    const bool warp_has_m3 = (wm * WM + 48 < cur_m);

    for (int kt = 0; kt < KT; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const uint32_t st_a_off = static_cast<uint32_t>(cur * (BM * BK));
        const uint32_t st_b_off = static_cast<uint32_t>(cur * (BN * BK));

        // 1) packed[cur] is already dead after previous __syncthreads(); issue packed[kt+2] now!
        if (kt + 2 < KT) {
            issue_packed(cur, kt + 2);
            cp_async_commit();
            cp_async_wait<1>(); // Completes {packed[kt+1], A[kt+1]}, leaving packed[kt+2] in flight!
            __syncwarp();
        } else if (kt + 1 < KT) {
            cp_async_wait<0>();
            __syncwarp();
        }

        // 2) Interleave pure INT8-TC MMA with kt+1 B-dequant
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
            auto mma_m4 = [&](uint32_t a_base) {
                ldmatrix_x4_u32(af, a_base);
                #pragma unroll
                for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[0][j], af, bf[j]);
                if (warp_has_m1) {
                    ldmatrix_x4_u32(af, a_base + 1024u);
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[1][j], af, bf[j]);
                }
                if (warp_has_m2) {
                    ldmatrix_x4_u32(af, a_base + 2048u);
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[2][j], af, bf[j]);
                }
                if (warp_has_m3) {
                    ldmatrix_x4_u32(af, a_base + 3072u);
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) mma_s8_m16n8k32_s32(acc[3][j], af, bf[j]);
                }
            };

            load_b(sB_rd0);
            mma_m4(sA_rd0 + st_a_off);
            if (kt + 1 < KT) dequant_b_range(nxt, 0, 2);

            load_b(sB_rd0 ^ 32u);
            mma_m4((sA_rd0 ^ 32u) + st_a_off);
            if (kt + 1 < KT) dequant_b_range(nxt, 2, 4);
        } else if (kt + 1 < KT) {
            dequant_b(nxt);
        }

        if (kt + 1 < KT) {
            __syncthreads(); // All warps finished reading A[cur] & writing B[nxt]!
            if (kt + 2 < KT) {
                issue_a(cur, kt + 2);
                cp_async_commit();
            }
        }
    }

    cp_async_wait<0>();
    pdl_trigger();
    __syncthreads();

    const half* const svh_e = get_expert_svh(weights, e, N);
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh_e != nullptr) load4_f32(svh_e + nb * 128, lane, sv0, sv1, sv2, sv3);
    const half* next_suh_e = nullptr;
    float ns0 = 1.0f, ns1 = 1.0f, ns2 = 1.0f, ns3 = 1.0f;
    if constexpr (POST_HAD) {
        if (post_had.enabled) {
            if (post_had.suh_ptrs != nullptr)      next_suh_e = post_had.suh_ptrs[e];
            else if (post_had.suh_base != nullptr) next_suh_e = post_had.suh_base + static_cast<size_t>(e) * N;
            if (next_suh_e != nullptr) load4_f32(next_suh_e + nb * 128, lane, ns0, ns1, ns2, ns3);
        }
    }
    const int32_t* const out_row_ids_ptr = csr.out_row_ids;
    constexpr float kI8HadScale = kMul1Int8Scale * kHad128Scale;
    const int g = lane >> 2;
    const int t = lane & 3;

    // 4-pass epilogue (32 rows/pass in 16.5 KB union SMEM, 0-bit identical to i8tc_bm64!)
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
            const int p_slot  = p_base + r;
            const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
            if constexpr (FUSE_SWIGLU) {
                float g0, g1, g2, g3;
                load4_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, g0, g1, g2, g3);
                const float u0 = __half2float(__float2half_rn(vf.x));
                const float u1 = __half2float(__float2half_rn(vf.y));
                const float u2 = __half2float(__float2half_rn(vf.z));
                const float u3 = __half2float(__float2half_rn(vf.w));
                vf.x = (g0 / (1.0f + __expf(-g0))) * u0;
                vf.y = (g1 / (1.0f + __expf(-g1))) * u1;
                vf.z = (g2 / (1.0f + __expf(-g2))) * u2;
                vf.w = (g3 / (1.0f + __expf(-g3))) * u3;
            }
            if constexpr (POST_HAD) {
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
            store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, vf.x, vf.y, vf.z, vf.w);
        }
    }
}

static inline cudaError_t launch_fn_moe_i8tc_bm128(
    const int8_t* X_q_win, const float* row_scales,
    const kernels::exl3::Exl3ExpertWeights& weights,
    const kernels::exl3::Exl3MoeCsrDesc& csr,
    const int32_t* d_total_tiles, const kernels::exl3::detail::MoeTileWork* d_work,
    __half* Y, int K, int N, int bits_x2, int grid_tiles, int tile_beg,
    const kernels::exl3::detail::Exl3PostHadDesc& post_had,
    float* out_row_amax, bool fuse_swiglu, bool enable_pdl, cudaStream_t stream
) {
    const int n_chunks = N >> 7;
    const dim3 grid(n_chunks, grid_tiles, 1);
    auto dispatch_ph_sw = [&](auto ph_tag, auto sw_tag) -> cudaError_t {
        constexpr bool PH = decltype(ph_tag)::value;
        constexpr bool SW = decltype(sw_tag)::value;
        return kernels::exl3::detail::dispatch_bits_x2(bits_x2, [&](auto btag) -> cudaError_t {
            constexpr int BX2 = decltype(btag)::value;
            if constexpr (BX2 <= 10) {
                auto kfn = fn_exl3_moe_csr_i8tc_bm128_kernel<BX2, PH, SW>;
                static bool carveout_done = false;
                if (!carveout_done) {
                    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                        cap_st == cudaStreamCaptureStatusNone) {
                        cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                             cudaSharedmemCarveoutMaxShared);
                        carveout_done = true;
                    }
                }
                return kernels::exl3::detail::launch_exl3_kernel(
                    enable_pdl, grid, dim3(256), 0, stream,
                    kfn, X_q_win, row_scales, weights, csr, d_total_tiles, d_work, Y,
                    K, N, tile_beg, post_had, out_row_amax,
                    kernels::exl3::detail::optc_exl3_moe_l2_evict_first_enabled());
            }
            return cudaErrorInvalidValue;
        });
    };
    if (post_had.enabled && fuse_swiglu) return dispatch_ph_sw(std::true_type{},  std::true_type{});
    if (post_had.enabled)                return dispatch_ph_sw(std::true_type{},  std::false_type{});
    if (fuse_swiglu)                     return dispatch_ph_sw(std::false_type{}, std::true_type{});
    return                                      dispatch_ph_sw(std::false_type{}, std::false_type{});
}

// ============================================================================
// Wave F5-P3b: `i8tc_bm64` Structural Salvage (`OPTC_FN_MOE_I8_FAST=1`, default OFF)
//   - `fn_exl3_moe_input_had_i8_dual_0smem_kernel`: 64 B SMEM (vs 20 KiB -> 48 warps/SM, 3x occupancy!),
//     4 warps/row, 0 binary search, reads `X[tok]` ONCE to produce BOTH L2-hot `X_q_gate_win` & `X_q_up_win`!
//   - `fn_exl3_moe_csr_i8tc_bm64_up_direct_w2_kernel`: fused `Up + SwiGLU + W2.suh + Had128` -> direct L2-hot
//     per-128-group INT8 (`w2_xq + w2_sc`) in persistent `d_exl3_ws_` (eliminates `Y_act` write, `out_row_amax`
//     `atomicMax`, `W2` quant kernel, `W2` worklist rebuild, and `W2` windowing!).
//   - `fn_exl3_moe_csr_i8tc_bm64_w2_g128_kernel`: single-launch `BM=64` INT8-TC W2 consuming persistent
//     `d_total_tiles + d_work + w2_xq + w2_sc` straight out of L2!
// ============================================================================
static inline bool fn_moe_i8_fast_ws_layout(
    int max_slots, int max_active, int H_hidden, int I_inter, size_t ws_rem,
    int& max_tiles_out, size_t& wl_b_out, size_t& w2_xq_b_out, size_t& w2_sc_b_out,
    size_t& sc_b_out, int& win_wt_out
) noexcept {
    constexpr int kBM64 = 64;
    if (H_hidden != 2560 && H_hidden != 2048 && H_hidden != 4096) return false;
    if ((I_inter & 127) != 0 || I_inter <= 0) return false;
    const auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    const int    max_tiles = max_active + (max_slots / kBM64);
    const size_t wl_b      = align256(16ULL + static_cast<size_t>(max_tiles) * sizeof(kernels::exl3::detail::MoeTileWork));
    const size_t w2_xq_b   = align256(static_cast<size_t>(max_slots) * static_cast<size_t>(I_inter));
    const size_t w2_sc_b   = align256(static_cast<size_t>(max_slots) * static_cast<size_t>(I_inter >> 7) * sizeof(float));
    const size_t sc_b      = align256(static_cast<size_t>(max_slots) * sizeof(float));
    const size_t fixed_b   = wl_b + w2_xq_b + w2_sc_b + 2ULL * sc_b;
    const size_t tile_dual = 2ULL * static_cast<size_t>(kBM64) * static_cast<size_t>(H_hidden);
    if (ws_rem <= fixed_b + tile_dual + 512ULL) return false;
    const int ws_wt  = static_cast<int>((ws_rem - fixed_b - 512ULL) / tile_dual);
    const int l2_wt  = (std::max)(1, static_cast<int>((14ULL << 20) / tile_dual)); // <= 14 MiB dual L2-hot!
    const int win_wt = (std::min)(max_tiles, (std::min)(ws_wt, l2_wt));
    if (win_wt < 16) return false;
    max_tiles_out = max_tiles;
    wl_b_out      = wl_b;
    w2_xq_b_out   = w2_xq_b;
    w2_sc_b_out   = w2_sc_b;
    sc_b_out      = sc_b;
    win_wt_out    = win_wt;
    return true;
}

template <int CH_PER_WARP>
static __global__ __launch_bounds__(256, (CH_PER_WARP <= 5) ? 4 : 2)
void fn_exl3_moe_input_had_i8_dual_0smem_kernel(
    const __half*                             __restrict__ X,
    kernels::exl3::Exl3ExpertWeights                       w_gate,
    kernels::exl3::Exl3ExpertWeights                       w_up,
    kernels::exl3::Exl3MoeCsrDesc                          csr,
    const int32_t*                            __restrict__ d_total_tiles,
    const kernels::exl3::detail::MoeTileWork* __restrict__ work,
    int8_t*                                   __restrict__ X_q_gate_win, // [win_tiles * 64, K]
    float*                                    __restrict__ sc_gate,      // [max_slots]
    int8_t*                                   __restrict__ X_q_up_win,   // [win_tiles * 64, K]
    float*                                    __restrict__ sc_up,        // [max_slots]
    const int                                              tile_beg
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    constexpr int K = CH_PER_WARP * 4 * 128;

    pdl_wait();
    const int local_t = static_cast<int>(blockIdx.x) >> 5; // 32 CTAs per BM=64 tile (2 rows/CTA, 4 warps/row)
    const int t_idx   = tile_beg + local_t;
    if (t_idx >= *d_total_tiles) {
        pdl_trigger();
        return;
    }

    const MoeTileWork tw = work[t_idx];
    const int p_start = csr.tok_offsets[0];
    const int off0    = csr.tok_offsets[tw.u];
    const int off1    = csr.tok_offsets[tw.u + 1];
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int row_loc = warp >> 2; // 0..1
    const int w4      = warp & 3;  // 0..3 (4 warps cooperating on 1 row!)
    const int r       = (static_cast<int>(blockIdx.x) & 31) * 2 + row_loc;
    const int p       = off0 + tw.m_off + r;
    const bool valid  = (p < off1);

    const int e       = csr.active_exp[tw.u];
    const int local_p = p - p_start;
    const size_t dst_r = static_cast<size_t>(local_t * 64 + r);
    const int ch0     = w4 * CH_PER_WARP;

    __shared__ float s_am[2][2][4]; // 64 B SMEM total -> 48 warps/SM (100% max occupancy!)

    uint2 x_in[CH_PER_WARP];
    if (valid) {
        const int tok = (csr.tok_ids != nullptr) ? csr.tok_ids[p] : p;
        const half* const x_row = X + static_cast<size_t>(tok) * K;
        #pragma unroll
        for (int c = 0; c < CH_PER_WARP; ++c) {
            x_in[c] = reinterpret_cast<const uint2*>(x_row + (ch0 + c) * 128)[lane];
        }
    } else {
        #pragma unroll
        for (int c = 0; c < CH_PER_WARP; ++c) x_in[c] = make_uint2(0u, 0u);
    }

    auto run_bank = [&](int bank_id, const Exl3ExpertWeights& w, int8_t* X_q_win, float* sc_out) {
        const half* const suh_e = valid ? get_expert_suh(w, e, K) : nullptr;
        uint2 h_buf[CH_PER_WARP];
        half2 hmax_v = __float2half2_rn(0.0f);
        if (valid) {
            #pragma unroll
            for (int c = 0; c < CH_PER_WARP; ++c) {
                const float2 fx01 = __half22float2(*reinterpret_cast<const half2*>(&x_in[c].x));
                const float2 fx23 = __half22float2(*reinterpret_cast<const half2*>(&x_in[c].y));
                float v0 = fx01.x, v1 = fx01.y, v2 = fx23.x, v3 = fx23.y;
                if (suh_e != nullptr) {
                    float s0, s1, s2, s3;
                    load4_f32(suh_e + (ch0 + c) * 128, lane, s0, s1, s2, s3);
                    v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
                }
                had_128_warp_f32(v0, v1, v2, v3, lane, kHad128Scale);
                const half2 h01 = __floats2half2_rn(v0, v1);
                const half2 h23 = __floats2half2_rn(v2, v3);
                hmax_v = __hmax2(hmax_v, __habs2(h01));
                hmax_v = __hmax2(hmax_v, __habs2(h23));
                h_buf[c].x = *reinterpret_cast<const uint32_t*>(&h01);
                h_buf[c].y = *reinterpret_cast<const uint32_t*>(&h23);
            }
        }
        float am_w = valid ? fmaxf(__low2float(hmax_v), __high2float(hmax_v)) : 0.0f;
        am_w = fmaxf(am_w, __shfl_xor_sync(0xffffffffu, am_w, 16));
        am_w = fmaxf(am_w, __shfl_xor_sync(0xffffffffu, am_w, 8));
        am_w = fmaxf(am_w, __shfl_xor_sync(0xffffffffu, am_w, 4));
        am_w = fmaxf(am_w, __shfl_xor_sync(0xffffffffu, am_w, 2));
        am_w = fmaxf(am_w, __shfl_xor_sync(0xffffffffu, am_w, 1));
        if (lane == 0) s_am[bank_id][row_loc][w4] = am_w;
        __syncthreads();

        if (valid) {
            const float am = fmaxf(
                fmaxf(s_am[bank_id][row_loc][0], s_am[bank_id][row_loc][1]),
                fmaxf(s_am[bank_id][row_loc][2], s_am[bank_id][row_loc][3]));
            if (w4 == 0 && lane == 0) sc_out[local_p] = am * (1.0f / 127.0f);
            const float inv_sc = (am > 0.0f) ? (127.0f / am) : 0.0f;
            int8_t* const dst_row = X_q_win + dst_r * K;
            #pragma unroll
            for (int c = 0; c < CH_PER_WARP; ++c) {
                reinterpret_cast<uint32_t*>(dst_row + (ch0 + c) * 128)[lane] =
                    quant4_h2_to_i8_u32(h_buf[c].x, h_buf[c].y, inv_sc, true);
            }
        }
    };

    run_bank(0, w_gate, X_q_gate_win, sc_gate);
    run_bank(1, w_up,   X_q_up_win,   sc_up);
    pdl_trigger();
}

// Fast `BM=64` INT8-TC Up + SwiGLU + W2.suh + Had128 -> direct L2-hot per-128-group INT8 (`w2_xq + w2_sc`)!
// Eliminates `Y_act` FP16 writeback, `out_row_amax` global `atomicMax`, W2 quant kernel, and W2 windowing!
template <int BITS_X2>
static __global__ __launch_bounds__(256, 2)
void fn_exl3_moe_csr_i8tc_bm64_up_direct_w2_kernel(
    const int8_t*                             __restrict__ X_q_win,    // [win_tiles * 64, K]
    const float*                              __restrict__ row_scales, // [max_slots]
    kernels::exl3::Exl3ExpertWeights                       weights,
    kernels::exl3::Exl3MoeCsrDesc                          csr,
    const int32_t*                            __restrict__ d_total_tiles,
    const kernels::exl3::detail::MoeTileWork* __restrict__ work,
    const __half*                             __restrict__ Y_gate,     // [max_slots, N] (read-only Gate output!)
    int8_t*                                   __restrict__ w2_xq_out,  // [max_slots, N] (direct L2-hot W2 input!)
    float*                                    __restrict__ w2_sc_out,  // [max_slots, N/128] (per-128 float scale!)
    const int                                              K,
    const int                                              N,
    const int                                              tile_beg,
    const kernels::exl3::detail::Exl3PostHadDesc           post_had,
    const bool                                             l2_evict_first = false
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    static_assert(BITS_X2 <= 10, "fn_i8tc_bm64_up_direct_w2 requires bits_x2 <= 10");
    constexpr int BM = 64, BN = 128, BK = 64;
    constexpr int WM = 32, WN = 32;
    constexpr int MT = 2,  NT = 4;
    constexpr int EP_STRIDE = 132;
    constexpr int kTileU16  = 8 * BITS_X2;
    constexpr int kTileU32  = 4 * BITS_X2;
    constexpr int kWarpU4   = 4 * BITS_X2;

    pdl_wait();

    const int local_t = static_cast<int>(blockIdx.y);
    const int t_idx   = tile_beg + local_t;
    if (t_idx >= *d_total_tiles) {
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

    union alignas(64) ShMem {
        struct {
            int8_t A[3][BM * BK];         // 12,288 B
            int8_t B[2][BN * BK];         // 16,384 B
            uint4  packed[2][8][kWarpU4]; //  4,096..10,240 B (32..38 KiB <= 48 KiB, 2 CTAs/SM!)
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
        ? (X_q_win + static_cast<size_t>(local_t * BM + a_row) * K + a_grp * 16) : nullptr;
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
    const bool warp_has_m1 = (wm * WM + 16 < cur_m);

    int st3_cur = 0, st3_nxt = 1, st3_wr = 2;
    #pragma unroll 1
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

    cp_async_wait<0>();
    pdl_trigger();
    __syncthreads();

    const half* const svh_e = get_expert_svh(weights, e, N);
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh_e != nullptr) load4_f32(svh_e + nb * 128, lane, sv0, sv1, sv2, sv3);
    const half* next_suh_e = nullptr;
    float ns0 = 1.0f, ns1 = 1.0f, ns2 = 1.0f, ns3 = 1.0f;
    if (post_had.enabled) {
        if (post_had.suh_ptrs != nullptr)      next_suh_e = post_had.suh_ptrs[e];
        else if (post_had.suh_base != nullptr) next_suh_e = post_had.suh_base + static_cast<size_t>(e) * N;
        if (next_suh_e != nullptr) load4_f32(next_suh_e + nb * 128, lane, ns0, ns1, ns2, ns3);
    }
    const int32_t* const out_row_ids_ptr = csr.out_row_ids;
    constexpr float kI8HadScale = kMul1Int8Scale * kHad128Scale;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int n_ch   = N >> 7;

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
            *reinterpret_cast<int2*>(&sh.ep[r0][col]) = make_int2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<int2*>(&sh.ep[r1][col]) = make_int2(acc[i][j][2], acc[i][j][3]);
        }
        __syncthreads();

        #pragma unroll 1
        for (int rr = 0; rr < 4; ++rr) {
            const int r_ep = warp + rr * 8;
            const int r    = (r_ep < 16) ? (i * 16 + r_ep) : (32 + i * 16 + (r_ep - 16));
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
            const int p_slot  = p_base + r;
            const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
            float g0, g1, g2, g3;
            load4_f32(Y_gate + static_cast<size_t>(out_row) * N + nb * 128, lane, g0, g1, g2, g3);
            const float u0 = __half2float(__float2half_rn(vf.x));
            const float u1 = __half2float(__float2half_rn(vf.y));
            const float u2 = __half2float(__float2half_rn(vf.z));
            const float u3 = __half2float(__float2half_rn(vf.w));
            vf.x = (g0 / (1.0f + __expf(-g0))) * u0;
            vf.y = (g1 / (1.0f + __expf(-g1))) * u1;
            vf.z = (g2 / (1.0f + __expf(-g2))) * u2;
            vf.w = (g3 / (1.0f + __expf(-g3))) * u3;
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
            // Direct per-128-group INT8 emission straight into persistent L2-hot `w2_xq_out + w2_sc_out`!
            const half2 h01 = __floats2half2_rn(vf.x, vf.y);
            const half2 h23 = __floats2half2_rn(vf.z, vf.w);
            const half2 hm  = __hmax2(__habs2(h01), __habs2(h23));
            float am = fmaxf(__low2float(hm), __high2float(hm));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const size_t dst_r = static_cast<size_t>(local_p_base + r);
            if (lane == 0) {
                w2_sc_out[dst_r * static_cast<size_t>(n_ch) + static_cast<size_t>(nb)] = am * (1.0f / 127.0f);
            }
            const float inv_sc = (am > 0.0f) ? (127.0f / am) : 0.0f;
            const uint32_t u01 = *reinterpret_cast<const uint32_t*>(&h01);
            const uint32_t u23 = *reinterpret_cast<const uint32_t*>(&h23);
            reinterpret_cast<uint32_t*>(w2_xq_out + dst_r * static_cast<size_t>(N) + nb * 128)[lane] =
                quant4_h2_to_i8_u32(u01, u23, inv_sc, true);
        }
    }
}

// Single-launch L2-hot `BM=64` INT8-TC W2 (`down_proj`) consuming per-128-group `w2_xq + w2_sc`!
// Reuses the exact `d_total_tiles + d_work` built ONCE by W1 (zero worklist rebuild, zero quant launch!).
template <int BITS_X2>
static __global__ __launch_bounds__(256, 2)
void fn_exl3_moe_csr_i8tc_bm64_w2_g128_kernel(
    const int8_t*                             __restrict__ w2_xq,      // [max_slots, K]
    const float*                              __restrict__ w2_sc,      // [max_slots, K/128]
    kernels::exl3::Exl3ExpertWeights                       weights,
    kernels::exl3::Exl3MoeCsrDesc                          csr,
    const int32_t*                            __restrict__ d_total_tiles,
    const kernels::exl3::detail::MoeTileWork* __restrict__ work,
    __half*                                   __restrict__ Y,
    const int                                              K,
    const int                                              N,
    const bool                                             l2_evict_first = false
) {
    using namespace kernels::exl3;
    using namespace kernels::exl3::detail;
    static_assert(BITS_X2 <= 10, "fn_i8tc_bm64_w2_g128 requires bits_x2 <= 10");
    constexpr int BM = 64, BN = 128, BK = 64;
    constexpr int WM = 32, WN = 32;
    constexpr int MT = 2,  NT = 4;
    constexpr int EP_STRIDE = 132;
    constexpr int kTileU16  = 8 * BITS_X2;
    constexpr int kTileU32  = 4 * BITS_X2;
    constexpr int kWarpU4   = 4 * BITS_X2;

    pdl_wait();

    const int t_idx = static_cast<int>(blockIdx.y);
    if (t_idx >= *d_total_tiles) {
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
    const int n_k128   = K >> 7;
    const size_t default_stride_u16 = static_cast<size_t>(k_slices) * n_tiles * kTileU16;
    const uint16_t* const trellis_e = get_expert_trellis(weights, e, default_stride_u16);

    union alignas(64) ShMem {
        struct {
            int8_t A[3][BM * BK];         // 12,288 B
            int8_t B[2][BN * BK];         // 16,384 B
            uint4  packed[2][8][kWarpU4]; //  4,096..10,240 B (32..38 KiB <= 48 KiB, 2 CTAs/SM!)
        } k;
        float ep[32][EP_STRIDE];          // 16,896 B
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
        ? (w2_xq + static_cast<size_t>(local_p_base + a_row) * K + a_grp * 16) : nullptr;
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

    float   f_acc[MT][NT][4];
    int32_t acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            f_acc[i][j][0] = f_acc[i][j][1] = f_acc[i][j][2] = f_acc[i][j][3] = 0.0f;
            acc[i][j][0]   = acc[i][j][1]   = acc[i][j][2]   = acc[i][j][3]   = 0;
        }

    issue_stage(0, 0, 0);
    issue_stage(1, 1, 1);
    cp_async_wait<1>();
    __syncwarp();
    dequant_b_range(0, 0, 4);
    __syncthreads();

    const bool warp_has_m0 = (wm * WM < cur_m);
    const bool warp_has_m1 = (wm * WM + 16 < cur_m);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0_m0 = wm * WM + g;
    const int r1_m0 = r0_m0 + 8;
    const int r0_m1 = wm * WM + 16 + g;
    const int r1_m1 = r0_m1 + 8;

    int st3_cur = 0, st3_nxt = 1, st3_wr = 2;
    #pragma unroll 1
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
            // Flush per-128-group INT32 accumulators into FP32 `f_acc` every 2 K-tiles (only 5x for K=640!)
            if ((kt & 1) != 0) {
                const int k128 = kt >> 1;
                const float sc0 = (r0_m0 < cur_m) ? w2_sc[static_cast<size_t>(local_p_base + r0_m0) * n_k128 + k128] : 0.0f;
                const float sc1 = (r1_m0 < cur_m) ? w2_sc[static_cast<size_t>(local_p_base + r1_m0) * n_k128 + k128] : 0.0f;
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    f_acc[0][j][0] = __fmaf_rn(static_cast<float>(acc[0][j][0]), sc0, f_acc[0][j][0]);
                    f_acc[0][j][1] = __fmaf_rn(static_cast<float>(acc[0][j][1]), sc0, f_acc[0][j][1]);
                    f_acc[0][j][2] = __fmaf_rn(static_cast<float>(acc[0][j][2]), sc1, f_acc[0][j][2]);
                    f_acc[0][j][3] = __fmaf_rn(static_cast<float>(acc[0][j][3]), sc1, f_acc[0][j][3]);
                    acc[0][j][0] = acc[0][j][1] = acc[0][j][2] = acc[0][j][3] = 0;
                }
                if (warp_has_m1) {
                    const float sc2 = (r0_m1 < cur_m) ? w2_sc[static_cast<size_t>(local_p_base + r0_m1) * n_k128 + k128] : 0.0f;
                    const float sc3 = (r1_m1 < cur_m) ? w2_sc[static_cast<size_t>(local_p_base + r1_m1) * n_k128 + k128] : 0.0f;
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        f_acc[1][j][0] = __fmaf_rn(static_cast<float>(acc[1][j][0]), sc2, f_acc[1][j][0]);
                        f_acc[1][j][1] = __fmaf_rn(static_cast<float>(acc[1][j][1]), sc2, f_acc[1][j][1]);
                        f_acc[1][j][2] = __fmaf_rn(static_cast<float>(acc[1][j][2]), sc3, f_acc[1][j][2]);
                        f_acc[1][j][3] = __fmaf_rn(static_cast<float>(acc[1][j][3]), sc3, f_acc[1][j][3]);
                        acc[1][j][0] = acc[1][j][1] = acc[1][j][2] = acc[1][j][3] = 0;
                    }
                }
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

    cp_async_wait<0>();
    pdl_trigger();
    __syncthreads();

    const half* const svh_e = get_expert_svh(weights, e, N);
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
            *reinterpret_cast<float2*>(&sh.ep[r0][col]) = make_float2(f_acc[i][j][0], f_acc[i][j][1]);
            *reinterpret_cast<float2*>(&sh.ep[r1][col]) = make_float2(f_acc[i][j][2], f_acc[i][j][3]);
        }
        __syncthreads();

        #pragma unroll 1
        for (int rr = 0; rr < 4; ++rr) {
            const int r_ep = warp + rr * 8;
            const int r    = (r_ep < 16) ? (i * 16 + r_ep) : (32 + i * 16 + (r_ep - 16));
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

static inline cudaError_t launch_fn_moe_i8tc_bm64_up_direct_w2(
    const int8_t* X_q_win, const float* row_scales,
    const kernels::exl3::Exl3ExpertWeights& weights,
    const kernels::exl3::Exl3MoeCsrDesc& csr,
    const int32_t* d_total_tiles, const kernels::exl3::detail::MoeTileWork* d_work,
    const __half* Y_gate, int8_t* w2_xq_out, float* w2_sc_out,
    int K, int N, int bits_x2, int grid_tiles, int tile_beg,
    const kernels::exl3::detail::Exl3PostHadDesc& post_had,
    bool enable_pdl, cudaStream_t stream
) {
    const dim3 grid(static_cast<unsigned>(N >> 7), static_cast<unsigned>(grid_tiles), 1);
    return kernels::exl3::detail::dispatch_bits_x2(bits_x2, [&](auto btag) -> cudaError_t {
        constexpr int BX2 = decltype(btag)::value;
        if constexpr (BX2 <= 10) {
            return kernels::exl3::detail::launch_exl3_kernel(
                enable_pdl, grid, dim3(256), 0, stream,
                fn_exl3_moe_csr_i8tc_bm64_up_direct_w2_kernel<BX2>,
                X_q_win, row_scales, weights, csr, d_total_tiles, d_work,
                Y_gate, w2_xq_out, w2_sc_out, K, N, tile_beg, post_had,
                kernels::exl3::detail::optc_exl3_moe_l2_evict_first_enabled());
        }
        return cudaErrorInvalidValue;
    });
}

static inline cudaError_t launch_fn_moe_i8tc_bm64_w2_g128(
    const int8_t* w2_xq, const float* w2_sc,
    const kernels::exl3::Exl3ExpertWeights& weights,
    const kernels::exl3::Exl3MoeCsrDesc& csr,
    const int32_t* d_total_tiles, const kernels::exl3::detail::MoeTileWork* d_work,
    __half* Y, int K, int N, int bits_x2, int grid_tiles,
    bool enable_pdl, cudaStream_t stream
) {
    const dim3 grid(static_cast<unsigned>(N >> 7), static_cast<unsigned>(grid_tiles), 1);
    return kernels::exl3::detail::dispatch_bits_x2(bits_x2, [&](auto btag) -> cudaError_t {
        constexpr int BX2 = decltype(btag)::value;
        if constexpr (BX2 <= 10) {
            return kernels::exl3::detail::launch_exl3_kernel(
                enable_pdl, grid, dim3(256), 0, stream,
                fn_exl3_moe_csr_i8tc_bm64_w2_g128_kernel<BX2>,
                w2_xq, w2_sc, weights, csr, d_total_tiles, d_work, Y, K, N,
                kernels::exl3::detail::optc_exl3_moe_l2_evict_first_enabled());
        }
        return cudaErrorInvalidValue;
    });
}

} // namespace

// ============================================================================
// EXL3 GEMM Launchers
// ============================================================================
cudaError_t exl3_gemm_f16_f16(
    const __half* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    __half* Y, int M, int K, int N, int bits_x2, void* ws, size_t ws_bytes, cudaStream_t stream
) {
    const int mxf4_pf = fn_exl3_mxfp4_prefill_mode();
    if (M > 64 && mxf4_pf > 0) {
        cudaError_t emx = run_fn_exl3_mxfp4_dense_single<__half>(
            X, trellis, suh, svh, Y, M, K, N, bits_x2, ws, ws_bytes, stream, mxf4_pf);
        if (emx == cudaSuccess) return cudaSuccess;
        if (emx != cudaErrorInvalidValue) return emx;
    }
    return kernels::exl3::exl3_mul1_gemm<__half, __half>(
        X, trellis, suh, svh, Y, M, K, N, bits_x2, ws, ws_bytes, stream);
}

cudaError_t exl3_gemm_bf16_f16(
    const __nv_bfloat16* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    __half* Y, int M, int K, int N, int bits_x2, void* ws, size_t ws_bytes, cudaStream_t stream
) {
    const int mxf4_pf = fn_exl3_mxfp4_prefill_mode();
    if (M > 64 && mxf4_pf > 0) {
        cudaError_t emx = run_fn_exl3_mxfp4_dense_single<__nv_bfloat16>(
            X, trellis, suh, svh, Y, M, K, N, bits_x2, ws, ws_bytes, stream, mxf4_pf);
        if (emx == cudaSuccess) return cudaSuccess;
        if (emx != cudaErrorInvalidValue) return emx;
    }
    return kernels::exl3::exl3_mul1_gemm<__nv_bfloat16, __half>(
        X, trellis, suh, svh, Y, M, K, N, bits_x2, ws, ws_bytes, stream);
}

cudaError_t exl3_gemm_batched_f16_f16(
    const __half* X, const Exl3BatchedProjItemPod* items, int n_items,
    int M, int K, void* ws, size_t ws_bytes, cudaStream_t stream
) {
    if (n_items <= 0 || n_items > 8) return cudaErrorInvalidValue;

    // Wave F5-P1: Horizontally-Batched EXL3 -> MXFP4 (`823 TF`) Dense Prefill (`M > 64`, default OFF!)
    const int mxf4_pf = fn_exl3_mxfp4_prefill_mode();
    if (M > 64 && mxf4_pf > 0 && (K & 127) == 0 && ws != nullptr) {
        bool all_ok      = true;
        bool uniform_bx2 = true;
        const int bx2_0  = items[0].bits_x2;
        int total_N      = 0;
        FnBatchedMxfp4ProjDesc pdesc{};
        FnBatchedMxfp4QuantDesc qdesc{};
        pdesc.num_projs    = n_items;
        pdesc.chunk_off[0] = 0;
        qdesc.n_uniq       = 0;
        bool batch_q_ok    = true;

        for (int i = 0; i < n_items; ++i) {
            if (items[i].bias != nullptr || items[i].N <= 0 || (items[i].N & 127) != 0 ||
                items[i].bits_x2 > 10 || !kernels::exl3::is_supported_bits_x2(items[i].bits_x2)) {
                all_ok = false;
                break;
            }
            if (items[i].bits_x2 != bx2_0) uniform_bx2 = false;
            pdesc.trellis[i]   = items[i].trellis;
            pdesc.svh[i]       = items[i].svh;
            pdesc.Y[i]         = items[i].Y;
            pdesc.N[i]         = items[i].N;
            total_N           += items[i].N;
            pdesc.chunk_off[i + 1] = total_N >> 7;
            int found = -1;
            for (int u = 0; u < qdesc.n_uniq; ++u) {
                if (qdesc.suh[u] == items[i].suh) { found = u; break; }
            }
            if (found < 0) {
                if (qdesc.n_uniq >= 4) { batch_q_ok = false; break; }
                found = qdesc.n_uniq;
                qdesc.suh[qdesc.n_uniq++] = items[i].suh;
            }
            pdesc.proj_a_idx[i] = found;
        }

        if (all_ok && mxf4_pf == 1 && batch_q_ok) {
            const uintptr_t raw     = reinterpret_cast<uintptr_t>(ws);
            const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
            const size_t pad        = static_cast<size_t>(aligned - raw);
            const size_t xq_b       = fn_align256_gemm(static_cast<size_t>(M) * (K >> 1));
            const size_t xsc_b      = fn_align256_gemm(static_cast<size_t>(M) * (K >> 5));
            const size_t all_x_b    = static_cast<size_t>(qdesc.n_uniq) * (xq_b + xsc_b);
            if (pad < ws_bytes && (ws_bytes - pad) > all_x_b + (512ULL << 10)) {
                uint8_t* p = reinterpret_cast<uint8_t*>(aligned);
                size_t rem = (ws_bytes - pad) - all_x_b;
                FnBatchedMxfp4XPtrs xptrs{};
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
                    const int n_blks = K >> 7;
                    const dim3 g_q(static_cast<unsigned>((n_blks + 7) / 8), static_cast<unsigned>((M + 7) / 8));
                    cudaError_t eq = (qdesc.n_uniq == 1)
                        ? kernels::exl3::detail::launch_exl3_kernel(
                              enable_pdl, g_q, dim3(256), 0, stream,
                              fn_exl3_had_128_quant_mxfp4_1t_kernel<__half>,
                              X, qdesc.suh[0], qdesc.xq[0], qdesc.xsc[0], M, K)
                        : kernels::exl3::detail::launch_exl3_kernel(
                              enable_pdl, g_q, dim3(256), 0, stream,
                              fn_exl3_had_128_quant_mxfp4_1t_batched_kernel,
                              X, qdesc, M, K);
                    if (eq != cudaSuccess) return eq;

                    const int total_ch = total_N >> 7;
                    int slice_ch = total_ch;
                    if (total_ch > max_slice_ch) {
                        const int ns = (total_ch + max_slice_ch - 1) / max_slice_ch;
                        slice_ch = (total_ch + ns - 1) / ns;
                        if (slice_ch > max_slice_ch) slice_ch = max_slice_ch;
                    }
                    const size_t wq_b = fn_align256_gemm(static_cast<size_t>(slice_ch * 128) * (K >> 1));
                    uint32_t* wq  = reinterpret_cast<uint32_t*>(p);
                    uint8_t*  wsc = p + wq_b;
                    const size_t ch_wq_u32 = 128ULL * static_cast<size_t>(K >> 3);
                    const size_t ch_wsc_u8 = 128ULL * static_cast<size_t>(K >> 5);

                    for (int ch_start = 0; ch_start < total_ch; ch_start += slice_ch) {
                        const int ch_cur = (ch_start + slice_ch <= total_ch) ? slice_ch : (total_ch - ch_start);
                        if (uniform_bx2) {
                            cudaError_t er = launch_fn_exl3_reconstruct_mxfp4_batched(
                                pdesc, wq, wsc, ch_start, ch_cur, K, bx2_0, enable_pdl, stream);
                            if (er != cudaSuccess) return er;
                        } else {
                            // Mixed bits_x2: reconstruct each overlapping projection directly into contiguous W_q4/W_sc,
                            // then run ONE single horizontally-batched MXFP4 GEMM across all projections!
                            const int ch_end = ch_start + ch_cur;
                            for (int i = 0; i < n_items; ++i) {
                                const int ov_beg = (std::max)(ch_start, pdesc.chunk_off[i]);
                                const int ov_end = (std::min)(ch_end,   pdesc.chunk_off[i + 1]);
                                if (ov_beg >= ov_end) continue;
                                const int loc_n_beg = (ov_beg - pdesc.chunk_off[i]) * 128;
                                const int loc_n_cur = (ov_end - ov_beg) * 128;
                                const size_t dst_ch = static_cast<size_t>(ov_beg - ch_start);
                                cudaError_t er = launch_fn_exl3_reconstruct_mxfp4_slice(
                                    items[i].trellis,
                                    wq  + dst_ch * ch_wq_u32,
                                    wsc + dst_ch * ch_wsc_u8,
                                    K, items[i].N, loc_n_beg, loc_n_cur, items[i].bits_x2, enable_pdl, stream);
                                if (er != cudaSuccess) return er;
                            }
                        }
                        cudaError_t eg = launch_fn_exl3_batched_mxfp4_gemm(
                            xptrs, wq, wsc, pdesc, M, ch_cur, ch_start, K, post_sc, enable_pdl, stream);
                        if (eg != cudaSuccess) return eg;
                    }
                    return cudaSuccess;
                }
            }
        }
        if (all_ok) {
            const __half* last_suh = nullptr;
            bool has_quant = false;
            for (int i = 0; i < n_items; ++i) {
                const bool reuse_x = has_quant && (items[i].suh == last_suh);
                cudaError_t emx = run_fn_exl3_mxfp4_dense_single<__half>(
                    X, items[i].trellis, items[i].suh, items[i].svh, items[i].Y,
                    M, K, items[i].N, items[i].bits_x2, ws, ws_bytes, stream, mxf4_pf, reuse_x);
                if (emx == cudaErrorInvalidValue) { all_ok = false; break; }
                if (emx != cudaSuccess) return emx;
                last_suh = items[i].suh;
                has_quant = true;
            }
            if (all_ok) return cudaSuccess;
        }
    }

    kernels::exl3::Exl3BatchedProjItem<__half> local[8];
    for (int i = 0; i < n_items; ++i) {
        local[i] = {items[i].trellis, items[i].suh, items[i].svh, items[i].bias,
                    items[i].Y, items[i].N, items[i].bits_x2};
    }
    return kernels::exl3::exl3_mul1_gemm_batched_proj<__half, __half>(
        X, local, n_items, M, K, ws, ws_bytes, stream);
}

cudaError_t exl3_gemm_decode_f16_f32(
    const __half* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    float* Y, int M, int K, int N, int bits_x2, void* ws, size_t ws_bytes, cudaStream_t stream
) {
    return kernels::exl3::exl3_mul1_gemm_decode<__half, float>(
        X, trellis, suh, svh, Y, M, K, N, bits_x2, ws, ws_bytes, stream);
}

cudaError_t exl3_gemm_decode_bf16_f32(
    const __nv_bfloat16* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    float* Y, int M, int K, int N, int bits_x2, void* ws, size_t ws_bytes, cudaStream_t stream
) {
    return kernels::exl3::exl3_mul1_gemm_decode<__nv_bfloat16, float>(
        X, trellis, suh, svh, Y, M, K, N, bits_x2, ws, ws_bytes, stream);
}

cudaError_t exl3_moe_csr_gate_up_swiglu_f16(
    const __half* X, const Exl3ExpertWeightsPod& ew_gate, const Exl3ExpertWeightsPod& ew_up,
    const Exl3MoeCsrDescPod& csr, __half* Y_act, int max_slots, int K, int I, int bits_x2,
    void* ws, size_t ws_bytes, cudaStream_t stream,
    const Exl3ExpertWeightsPod* ew_down_next, float* out_row_amax
) {
    const auto g = to_exl3_ew(ew_gate);
    const auto u = to_exl3_ew(ew_up);
    const auto c = to_exl3_csr(csr);
    kernels::exl3::Exl3ExpertWeights dn{};
    if (ew_down_next != nullptr) dn = to_exl3_ew(*ew_down_next);

    // Wave F4 MoE W1 Prefill Fast Paths (`max_slots >= 2048`, `bits_x2 <= 10`, `K % 128 == 0`, `I % 128 == 0`):
    //   1) `OPTC_FN_MOE_BM128=1` (or `OPTC_FN_F4_ALL=1`): Wider `BM=128 x BN=128 x BK=64` + 4-warp L2-hot <=15 MiB windows!
    //   2) `OPTC_FN_MOE_W1_WIN=1` OR when unwindowed `X_q` exceeds `ws_bytes` (e.g. T=4096 inside 64 MiB WS!):
    //      4-warp L2-hot <=15 MiB tile-windowed `BM=64` (keeps INT8-TC active at T=4096 with 0 B extra WS!).
    const auto& ctrl = kernels::exl3::dispatch_control();
    const bool enable_pdl = (ctrl.enable_pdl != 0);
    const int  tc_mode    = ctrl.moe_prefill_tc_mode;
    const bool use_rows8  = (max_slots <= c.max_active * 4);
    const bool tc_elig    = (tc_mode != 0) &&
                            ((tc_mode == 1) || (tc_mode < 0 && !use_rows8 && max_slots >= 2048));
    if (tc_elig && bits_x2 <= 10 && ws != nullptr && ws_bytes > 0 &&
        c.max_active > 0 && max_slots > 0 && K > 0 && I > 0 &&
        (K & 127) == 0 && (I & 127) == 0 && kernels::exl3::is_supported_bits_x2(bits_x2)) {
        const uintptr_t raw     = reinterpret_cast<uintptr_t>(ws);
        const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
        const size_t    pad     = static_cast<size_t>(aligned - raw);
        const size_t    ws_rem  = (pad < ws_bytes) ? (ws_bytes - pad) : 0ULL;
        uint8_t*        ws_base = (pad < ws_bytes) ? reinterpret_cast<uint8_t*>(aligned) : nullptr;
        const size_t    i8_smem = 4ULL * static_cast<size_t>(K) * sizeof(half);

        if (ws_base != nullptr && i8_smem <= 49152ULL) {
            kernels::exl3::detail::Exl3PostHadDesc post_had{};
            if (ew_down_next != nullptr) {
                post_had.suh_base = dn.suh_base;
                post_had.suh_ptrs = dn.suh_ptrs;
                post_had.enabled  = 1;
            }
            const auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };

            // Wave F5-P3b: `i8tc_bm64` Structural Salvage (`OPTC_FN_MOE_I8_FAST=1`, default OFF):
            //   - 1 shared worklist for Gate + Up + Down
            //   - 64 B SMEM 48-warp/SM dual Gate+Up `input_had_i8` reading `X[tok]` ONCE per window
            //   - Direct L2-hot `Up -> w2_xq + w2_sc` in `d_exl3_ws_` (eliminates `Y_act` write & `atomicMax`!)
            if (fn_moe_i8_fast_enabled() && ew_down_next != nullptr && out_row_amax != nullptr) {
                int max_tiles = 0, win_wt = 0;
                size_t wl_b = 0, w2_xq_b = 0, w2_sc_b = 0, sc_b = 0;
                if (fn_moe_i8_fast_ws_layout(max_slots, c.max_active, K, I, ws_rem,
                                             max_tiles, wl_b, w2_xq_b, w2_sc_b, sc_b, win_wt)) {
                    constexpr int kBM64 = 64;
                    int32_t* d_total_tiles = reinterpret_cast<int32_t*>(ws_base);
                    auto*    d_work        = reinterpret_cast<kernels::exl3::detail::MoeTileWork*>(ws_base + 16ULL);
                    int8_t*  w2_xq         = reinterpret_cast<int8_t*>(ws_base + wl_b);
                    float*   w2_sc         = reinterpret_cast<float*>(ws_base + wl_b + w2_xq_b);
                    float*   sc_gate       = reinterpret_cast<float*>(ws_base + wl_b + w2_xq_b + w2_sc_b);
                    float*   sc_up         = reinterpret_cast<float*>(ws_base + wl_b + w2_xq_b + w2_sc_b + sc_b);
                    const size_t xq_one_b  = align256(static_cast<size_t>(win_wt * kBM64) * static_cast<size_t>(K));
                    int8_t*  x_q_gate_win  = reinterpret_cast<int8_t*>(ws_base + wl_b + w2_xq_b + w2_sc_b + 2ULL * sc_b);
                    int8_t*  x_q_up_win    = x_q_gate_win + xq_one_b;
                    const int n_chunks     = I >> 7;

                    cudaError_t ew = kernels::exl3::detail::launch_exl3_kernel(
                        enable_pdl, dim3(1), dim3(512), 0, stream,
                        kernels::exl3::detail::build_moe_tile_worklist_kernel<kBM64>,
                        c, d_total_tiles, d_work, max_tiles, static_cast<float*>(nullptr),
                        static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), 0, 0);
                    if (ew != cudaSuccess) return ew;

                    for (int tb = 0; tb < max_tiles; tb += win_wt) {
                        const int cur_wt = (std::min)(win_wt, max_tiles - tb);
                        const dim3 hgrid(static_cast<unsigned>(cur_wt * 32));
                        cudaError_t eq = cudaErrorInvalidValue;
                        if (K == 2560) {
                            eq = kernels::exl3::detail::launch_exl3_kernel(
                                enable_pdl, hgrid, dim3(256), 0, stream,
                                fn_exl3_moe_input_had_i8_dual_0smem_kernel<5>,
                                X, g, u, c, d_total_tiles, d_work,
                                x_q_gate_win, sc_gate, x_q_up_win, sc_up, tb);
                        } else if (K == 2048) {
                            eq = kernels::exl3::detail::launch_exl3_kernel(
                                enable_pdl, hgrid, dim3(256), 0, stream,
                                fn_exl3_moe_input_had_i8_dual_0smem_kernel<4>,
                                X, g, u, c, d_total_tiles, d_work,
                                x_q_gate_win, sc_gate, x_q_up_win, sc_up, tb);
                        } else if (K == 4096) {
                            eq = kernels::exl3::detail::launch_exl3_kernel(
                                enable_pdl, hgrid, dim3(256), 0, stream,
                                fn_exl3_moe_input_had_i8_dual_0smem_kernel<8>,
                                X, g, u, c, d_total_tiles, d_work,
                                x_q_gate_win, sc_gate, x_q_up_win, sc_up, tb);
                        }
                        if (eq != cudaSuccess) return eq;

                        cudaError_t eg1 = kernels::exl3::detail::dispatch_bits_x2(bits_x2, [&](auto btag) -> cudaError_t {
                            constexpr int BX2 = decltype(btag)::value;
                            if constexpr (BX2 <= 10) {
                                auto kfn = kernels::exl3::detail::exl3_mul1_moe_csr_i8tc_bm64_kernel<BX2, true, false, __half, false>;
                                return kernels::exl3::detail::launch_exl3_kernel(
                                    enable_pdl, dim3(n_chunks, cur_wt, 1), dim3(256), 0, stream,
                                    kfn, x_q_gate_win, nullptr, sc_gate, nullptr, g, c,
                                    d_total_tiles, d_work, Y_act, K, I, tb,
                                    kernels::exl3::Exl3Epilogue::NONE, 16.0f, 1.0f / 16.0f,
                                    kernels::exl3::detail::Exl3PostHadDesc{}, nullptr, nullptr,
                                    kernels::exl3::detail::optc_exl3_moe_l2_evict_first_enabled());
                            }
                            return cudaErrorInvalidValue;
                        });
                        if (eg1 != cudaSuccess) return eg1;

                        cudaError_t eg2 = launch_fn_moe_i8tc_bm64_up_direct_w2(
                            x_q_up_win, sc_up, u, c, d_total_tiles, d_work, Y_act,
                            w2_xq, w2_sc, K, I, bits_x2, cur_wt, tb, post_had, enable_pdl, stream);
                        if (eg2 != cudaSuccess) return eg2;
                    }
                    return cudaSuccess;
                }
            }

            if (fn_moe_bm128_enabled()) {
                constexpr int kBM = 128;
                const int max_tiles   = c.max_active + (max_slots / kBM);
                const size_t wl_bytes = align256(16ULL + static_cast<size_t>(max_tiles) * sizeof(kernels::exl3::detail::MoeTileWork));
                const size_t sc_bytes = align256(static_cast<size_t>(max_slots) * sizeof(float));
                const size_t overhead = wl_bytes + sc_bytes;
                const size_t tile_xq  = static_cast<size_t>(kBM) * static_cast<size_t>(K);
                const int    ws_wt    = (ws_rem > overhead + tile_xq) ? static_cast<int>((ws_rem - overhead) / tile_xq) : 0;
                const int    l2_wt    = (std::max)(1, static_cast<int>((15ULL << 20) / tile_xq)); // <= 15 MiB L2-hot!
                const int    win_wt   = (std::min)(max_tiles, (std::min)(ws_wt, l2_wt));
                if (win_wt >= 8) {
                    int32_t* d_total_tiles = reinterpret_cast<int32_t*>(ws_base);
                    auto*    d_work        = reinterpret_cast<kernels::exl3::detail::MoeTileWork*>(ws_base + 16ULL);
                    float*   scale_buf     = reinterpret_cast<float*>(ws_base + wl_bytes);
                    int8_t*  x_q_win       = reinterpret_cast<int8_t*>(ws_base + overhead);

                    cudaError_t ew = kernels::exl3::detail::launch_exl3_kernel(
                        enable_pdl, dim3(1), dim3(512), 0, stream,
                        kernels::exl3::detail::build_moe_tile_worklist_kernel<kBM>,
                        c, d_total_tiles, d_work, max_tiles, out_row_amax,
                        static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), 0, 0);
                    if (ew != cudaSuccess) return ew;

                    for (int tb = 0; tb < max_tiles; tb += win_wt) {
                        const int cur_wt = (std::min)(win_wt, max_tiles - tb);
                        const dim3 hgrid(cur_wt * (kBM / 4));
                        cudaError_t eq1 = kernels::exl3::detail::launch_exl3_kernel(
                            enable_pdl, hgrid, dim3(128), i8_smem, stream,
                            fn_exl3_moe_input_had_i8_tile_win_kernel<kBM>,
                            X, g, c, d_total_tiles, d_work, x_q_win, scale_buf, tb, K);
                        if (eq1 != cudaSuccess) return eq1;

                        cudaError_t eg1 = launch_fn_moe_i8tc_bm128(
                            x_q_win, scale_buf, g, c, d_total_tiles, d_work, Y_act,
                            K, I, bits_x2, cur_wt, tb, kernels::exl3::detail::Exl3PostHadDesc{},
                            nullptr, /*fuse_swiglu=*/false, enable_pdl, stream);
                        if (eg1 != cudaSuccess) return eg1;

                        cudaError_t eq2 = kernels::exl3::detail::launch_exl3_kernel(
                            enable_pdl, hgrid, dim3(128), i8_smem, stream,
                            fn_exl3_moe_input_had_i8_tile_win_kernel<kBM>,
                            X, u, c, d_total_tiles, d_work, x_q_win, scale_buf, tb, K);
                        if (eq2 != cudaSuccess) return eq2;

                        cudaError_t eg2 = launch_fn_moe_i8tc_bm128(
                            x_q_win, scale_buf, u, c, d_total_tiles, d_work, Y_act,
                            K, I, bits_x2, cur_wt, tb, post_had,
                            out_row_amax, /*fuse_swiglu=*/true, enable_pdl, stream);
                        if (eg2 != cudaSuccess) return eg2;
                    }
                    return cudaSuccess;
                }
            }

            // BM=64 L2-hot <=15 MiB tile-windowed W1 (when explicitly toggled OR when X_q overflows 64 MiB WS at T=4096!)
            constexpr int kBM64 = 64;
            const int    max_tiles64 = c.max_active + (max_slots / kBM64);
            const size_t wl64_bytes  = align256(16ULL + static_cast<size_t>(max_tiles64) * sizeof(kernels::exl3::detail::MoeTileWork));
            const size_t sc64_bytes  = align256(static_cast<size_t>(max_slots) * sizeof(float));
            const size_t xq_full_b   = align256(static_cast<size_t>(max_slots) * static_cast<size_t>(K));
            const bool   need_win64  = fn_moe_w1_win_enabled() || (ws_rem < xq_full_b + sc64_bytes + wl64_bytes);
            if (need_win64) {
                const size_t overhead = wl64_bytes + sc64_bytes;
                const size_t tile_xq  = static_cast<size_t>(kBM64) * static_cast<size_t>(K);
                const int    ws_wt    = (ws_rem > overhead + tile_xq) ? static_cast<int>((ws_rem - overhead) / tile_xq) : 0;
                const int    l2_wt    = (std::max)(1, static_cast<int>((15ULL << 20) / tile_xq)); // <= 15 MiB L2-hot!
                const int    win_wt   = (std::min)(max_tiles64, (std::min)(ws_wt, l2_wt));
                if (win_wt >= 16) {
                    int32_t* d_total_tiles = reinterpret_cast<int32_t*>(ws_base);
                    auto*    d_work        = reinterpret_cast<kernels::exl3::detail::MoeTileWork*>(ws_base + 16ULL);
                    float*   scale_buf     = reinterpret_cast<float*>(ws_base + wl64_bytes);
                    int8_t*  x_q_win       = reinterpret_cast<int8_t*>(ws_base + overhead);
                    const int n_chunks     = I >> 7;

                    cudaError_t ew = kernels::exl3::detail::launch_exl3_kernel(
                        enable_pdl, dim3(1), dim3(512), 0, stream,
                        kernels::exl3::detail::build_moe_tile_worklist_kernel<kBM64>,
                        c, d_total_tiles, d_work, max_tiles64, out_row_amax,
                        static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), 0, 0);
                    if (ew != cudaSuccess) return ew;

                    auto launch_bm64 = [&](auto ph_tag, auto sw_tag,
                                           const kernels::exl3::Exl3ExpertWeights& w_use,
                                           const kernels::exl3::detail::Exl3PostHadDesc& ph_use,
                                           float* amax_use, int cur_wt, int tb) -> cudaError_t {
                        constexpr bool PH = decltype(ph_tag)::value;
                        constexpr bool SW = decltype(sw_tag)::value;
                        return kernels::exl3::detail::dispatch_bits_x2(bits_x2, [&](auto btag) -> cudaError_t {
                            constexpr int BX2 = decltype(btag)::value;
                            if constexpr (BX2 <= 10) {
                                auto kfn = kernels::exl3::detail::exl3_mul1_moe_csr_i8tc_bm64_kernel<BX2, true, PH, __half, SW>;
                                return kernels::exl3::detail::launch_exl3_kernel(
                                    enable_pdl, dim3(n_chunks, cur_wt, 1), dim3(256), 0, stream,
                                    kfn, x_q_win, nullptr, scale_buf, nullptr, w_use, c,
                                    d_total_tiles, d_work, Y_act, K, I, tb,
                                    kernels::exl3::Exl3Epilogue::NONE, 16.0f, 1.0f / 16.0f,
                                    ph_use, amax_use, nullptr,
                                    kernels::exl3::detail::optc_exl3_moe_l2_evict_first_enabled());
                            }
                            return cudaErrorInvalidValue;
                        });
                    };

                    for (int tb = 0; tb < max_tiles64; tb += win_wt) {
                        const int cur_wt = (std::min)(win_wt, max_tiles64 - tb);
                        const dim3 hgrid(cur_wt * (kBM64 / 4));
                        cudaError_t eq1 = kernels::exl3::detail::launch_exl3_kernel(
                            enable_pdl, hgrid, dim3(128), i8_smem, stream,
                            fn_exl3_moe_input_had_i8_tile_win_kernel<kBM64>,
                            X, g, c, d_total_tiles, d_work, x_q_win, scale_buf, tb, K);
                        if (eq1 != cudaSuccess) return eq1;

                        cudaError_t eg1 = launch_bm64(
                            std::false_type{}, std::false_type{}, g,
                            kernels::exl3::detail::Exl3PostHadDesc{}, nullptr, cur_wt, tb);
                        if (eg1 != cudaSuccess) return eg1;

                        cudaError_t eq2 = kernels::exl3::detail::launch_exl3_kernel(
                            enable_pdl, hgrid, dim3(128), i8_smem, stream,
                            fn_exl3_moe_input_had_i8_tile_win_kernel<kBM64>,
                            X, u, c, d_total_tiles, d_work, x_q_win, scale_buf, tb, K);
                        if (eq2 != cudaSuccess) return eq2;

                        cudaError_t eg2 = post_had.enabled
                            ? launch_bm64(std::true_type{},  std::true_type{}, u, post_had, out_row_amax, cur_wt, tb)
                            : launch_bm64(std::false_type{}, std::true_type{}, u, kernels::exl3::detail::Exl3PostHadDesc{}, out_row_amax, cur_wt, tb);
                        if (eg2 != cudaSuccess) return eg2;
                    }
                    return cudaSuccess;
                }
            }
        }
    }

    return kernels::exl3::exl3_mul1_moe_csr_gate_up_swiglu<__half, __half>(
        X, g, u, c, Y_act, max_slots, K, I, bits_x2, ws, ws_bytes, stream,
        ew_down_next != nullptr ? &dn : nullptr, out_row_amax);
}

cudaError_t exl3_moe_csr_gemm_f16(
    const __half* X, const Exl3ExpertWeightsPod& ew, const Exl3MoeCsrDescPod& csr,
    __half* Y, int max_slots, int K, int N, int bits_x2,
    void* ws, size_t ws_bytes, cudaStream_t stream,
    bool x_is_pre_rotated, const float* in_row_amax
) {
    const auto w = to_exl3_ew(ew);
    const auto c = to_exl3_csr(csr);

    // Wave F4-2: Wider `BM=128` L2-hot tile-windowed W2 (`down_proj`) when `OPTC_FN_MOE_BM128=1`!
    const auto& ctrl = kernels::exl3::dispatch_control();
    const bool enable_pdl = (ctrl.enable_pdl != 0);
    const int  tc_mode    = ctrl.moe_prefill_tc_mode;
    const bool use_rows8  = (max_slots <= c.max_active * 4);
    const bool tc_elig    = (tc_mode != 0) &&
                            ((tc_mode == 1) || (tc_mode < 0 && !use_rows8 && max_slots >= 2048));

    // Wave F5-P3b: Single-launch L2-hot `BM=64` INT8-TC W2 (`down_proj`) consuming `d_total_tiles + d_work + w2_xq + w2_sc`!
    if (fn_moe_i8_fast_enabled() && tc_elig && x_is_pre_rotated && in_row_amax != nullptr && bits_x2 <= 10 &&
        ws != nullptr && ws_bytes > 0 && c.max_active > 0 && max_slots > 0 &&
        K > 0 && N > 0 && (K & 127) == 0 && (N & 127) == 0 &&
        kernels::exl3::is_supported_bits_x2(bits_x2)) {
        const uintptr_t raw     = reinterpret_cast<uintptr_t>(ws);
        const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
        const size_t    pad     = static_cast<size_t>(aligned - raw);
        const size_t    ws_rem  = (pad < ws_bytes) ? (ws_bytes - pad) : 0ULL;
        uint8_t*        ws_base = (pad < ws_bytes) ? reinterpret_cast<uint8_t*>(aligned) : nullptr;
        int max_tiles = 0, win_wt = 0;
        size_t wl_b = 0, w2_xq_b = 0, w2_sc_b = 0, sc_b = 0;
        if (ws_base != nullptr &&
            fn_moe_i8_fast_ws_layout(max_slots, c.max_active, N, K, ws_rem,
                                     max_tiles, wl_b, w2_xq_b, w2_sc_b, sc_b, win_wt)) {
            const int32_t* d_total_tiles = reinterpret_cast<const int32_t*>(ws_base);
            const auto*    d_work        = reinterpret_cast<const kernels::exl3::detail::MoeTileWork*>(ws_base + 16ULL);
            const int8_t*  w2_xq         = reinterpret_cast<const int8_t*>(ws_base + wl_b);
            const float*   w2_sc         = reinterpret_cast<const float*>(ws_base + wl_b + w2_xq_b);
            return launch_fn_moe_i8tc_bm64_w2_g128(
                w2_xq, w2_sc, w, c, d_total_tiles, d_work, Y, K, N, bits_x2, max_tiles, enable_pdl, stream);
        }
    }

    if (fn_moe_bm128_enabled() && tc_elig && x_is_pre_rotated && bits_x2 <= 10 &&
        ws != nullptr && ws_bytes > 0 && c.max_active > 0 && max_slots > 0 &&
        K > 0 && N > 0 && (K & 127) == 0 && (N & 127) == 0 &&
        kernels::exl3::is_supported_bits_x2(bits_x2)) {
        const uintptr_t raw     = reinterpret_cast<uintptr_t>(ws);
        const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
        const size_t    pad     = static_cast<size_t>(aligned - raw);
        const size_t    ws_rem  = (pad < ws_bytes) ? (ws_bytes - pad) : 0ULL;
        uint8_t*        ws_base = (pad < ws_bytes) ? reinterpret_cast<uint8_t*>(aligned) : nullptr;
        const auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };

        constexpr int kBM = 128;
        const int max_tiles   = c.max_active + (max_slots / kBM);
        const size_t wl_bytes = align256(16ULL + static_cast<size_t>(max_tiles) * sizeof(kernels::exl3::detail::MoeTileWork));
        const size_t sc_bytes = align256(static_cast<size_t>(max_slots) * sizeof(float));
        const size_t overhead = wl_bytes + sc_bytes;
        const size_t tile_xq  = static_cast<size_t>(kBM) * static_cast<size_t>(K);
        const int    ws_wt    = (ws_base != nullptr && ws_rem > overhead + tile_xq)
            ? static_cast<int>((ws_rem - overhead) / tile_xq) : 0;
        const int    l2_wt    = (std::max)(1, static_cast<int>((10ULL << 20) / tile_xq)); // <= 10 MiB L2-hot for 20x N reuse!
        const int    win_wt   = (std::min)(max_tiles, (std::min)(ws_wt, l2_wt));
        if (win_wt >= 8) {
            int32_t* d_total_tiles = reinterpret_cast<int32_t*>(ws_base);
            auto*    d_work        = reinterpret_cast<kernels::exl3::detail::MoeTileWork*>(ws_base + 16ULL);
            float*   scale_buf     = reinterpret_cast<float*>(ws_base + wl_bytes);
            int8_t*  x_q_win       = reinterpret_cast<int8_t*>(ws_base + overhead);

            cudaError_t ew_err = kernels::exl3::detail::launch_exl3_kernel(
                enable_pdl, dim3(1), dim3(512), 0, stream,
                kernels::exl3::detail::build_moe_tile_worklist_kernel<kBM>,
                c, d_total_tiles, d_work, max_tiles, static_cast<float*>(nullptr),
                static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), 0, 0);
            if (ew_err != cudaSuccess) return ew_err;

            for (int tb = 0; tb < max_tiles; tb += win_wt) {
                const int cur_wt = (std::min)(win_wt, max_tiles - tb);
                cudaError_t eq = kernels::exl3::detail::launch_exl3_kernel(
                    enable_pdl, dim3(cur_wt * 16), dim3(256), 0, stream,
                    fn_exl3_moe_quant_tile_win_bm128_kernel,
                    X, c, d_total_tiles, d_work, in_row_amax, x_q_win, scale_buf, tb, K);
                if (eq != cudaSuccess) return eq;

                cudaError_t eg = launch_fn_moe_i8tc_bm128(
                    x_q_win, scale_buf, w, c, d_total_tiles, d_work, Y,
                    K, N, bits_x2, cur_wt, tb, kernels::exl3::detail::Exl3PostHadDesc{},
                    nullptr, /*fuse_swiglu=*/false, enable_pdl, stream);
                if (eg != cudaSuccess) return eg;
            }
            return cudaSuccess;
        }
    }

    // Wave F4-1: Default-ON L2-hot <=16 MiB tile-windowed PREQUANT_A (`w2_mode=2`, Wave N6 verified 0-bit exact!)
    const int w2_mode_ovr = (fn_moe_w2_win_enabled() && x_is_pre_rotated && max_slots >= 2048) ? 2 : -1;
    return kernels::exl3::exl3_mul1_moe_csr_gemm<__half, __half>(
        X, w, c, Y, max_slots, K, N, bits_x2, ws, ws_bytes, stream,
        kernels::exl3::Exl3Epilogue::NONE, 16.0f, x_is_pre_rotated,
        nullptr, nullptr, in_row_amax, w2_mode_ovr);
}

// ============================================================================
// DFlash-2 Drafter Launchers
// ============================================================================
int dflash2_tree_effective_steps(int S, int B_verify, int max_depth) noexcept {
    return kernels::dflash2_tree_effective_steps(S, B_verify, max_depth);
}

void dflash2_fill_block_toks(
    const int32_t* d_anchor_tok, int32_t* out_toks, int B, int32_t mask_tok, cudaStream_t stream
) {
    fn_dflash2_fill_block_toks_kernel<<<1, 32, 0, stream>>>(d_anchor_tok, out_toks, B, mask_tok);
}

void dflash2_nvfp4_linear(
    const __nv_bfloat16* X, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y, int T, int N, int K, cudaStream_t stream
) {
    kernels::launch_dflash2_nvfp4_linear(X, W_q4, W_s1, W_s2, Y, T, N, K, stream);
}

void dflash2_nvfp4_dense_linear_bf16(
    const __nv_bfloat16* X, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y, int T, int N, int K, cudaStream_t stream
) {
    kernels::launch_nvfp4_dense_linear(
        X, W_q4, W_s1, W_s2, Y, T, N, K, stream,
        nullptr, nullptr, nullptr, nullptr, /*bf16_act_prefill=*/true);
}

void dflash2_bf16_linear_b16(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream
) {
    kernels::launch_dflash2_bf16_linear_b16(X, W, Y, T, N, K, stream);
}

void dflash2_bf16_dense_linear(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream
) {
    kernels::launch_bf16_dense_linear(X, W, Y, T, N, K, stream);
}

void dflash2_rmsnorm_bf16_f32w(
    const __nv_bfloat16* X, const float* W, __nv_bfloat16* Y,
    int T, int H, float eps, cudaStream_t stream
) {
    kernels::launch_dflash2_rmsnorm_bf16_f32w(X, W, Y, T, H, eps, stream);
}

void dflash2_nvfp4_batched_kv_slice(
    const __nv_bfloat16* X, const DFlash2Nvfp4KvSliceBatchPod& desc,
    __nv_bfloat16* Y_all, int T, int N_kv, int K, cudaStream_t stream
) {
    kernels::launch_dflash2_nvfp4_batched_kv_slice(
        X, *reinterpret_cast<const kernels::DFlash2Nvfp4KvSliceBatchDesc*>(&desc),
        Y_all, T, N_kv, K, stream);
}

void dflash2_ctx_kv_prep_ring_batched(
    const __nv_bfloat16* KV_all, const DFlash2CtxKvRingBatchPod& desc, const int32_t* pos_ids,
    int T, int Hkv, float rope_theta, float eps, cudaStream_t stream
) {
    kernels::launch_dflash2_ctx_kv_prep_ring_batched(
        KV_all, *reinterpret_cast<const kernels::DFlash2CtxKvRingBatchDesc*>(&desc),
        pos_ids, T, Hkv, rope_theta, eps, stream);
}

void dflash2_ctx_kv_prep_ring(
    const __nv_bfloat16* KV_ctx, const float* k_norm_w, const int32_t* pos_ids,
    __nv_bfloat16* K_ring, __nv_bfloat16* V_ring,
    int T, int Hkv, int window, float rope_theta, float eps,
    cudaStream_t stream, int ring_cap, bool apply_rope
) {
    kernels::launch_dflash2_ctx_kv_prep_ring(
        KV_ctx, k_norm_w, pos_ids, K_ring, V_ring,
        T, Hkv, window, rope_theta, eps, stream, ring_cap, apply_rope);
}

void dflash2_ingest_ctx_kv_tree(
    const DFlash2IngestTreePod& desc, const __nv_bfloat16* d_tap_buf,
    const int32_t* d_win_path, const int32_t* d_n_commit, const int32_t* d_pos_ref,
    __nv_bfloat16* d_tap_compact, __nv_bfloat16* d_ctx_proj, __nv_bfloat16* d_ctx_kv_all,
    int T_cap, bool pos_is_post_commit, cudaStream_t stream
) {
    kernels::launch_dflash2_ingest_ctx_kv_tree(
        *reinterpret_cast<const kernels::DFlash2IngestTreeDesc*>(&desc),
        d_tap_buf, d_win_path, d_n_commit, d_pos_ref,
        d_tap_compact, d_ctx_proj, d_ctx_kv_all, T_cap, pos_is_post_commit, stream);
}

void dflash2_grouped_conv_apply(
    const __nv_bfloat16* X, const __nv_bfloat16* base_k, const __nv_bfloat16* delta_k,
    __nv_bfloat16* Y, int B, int H, int group_size, int side, cudaStream_t stream, int K_conv
) {
    kernels::launch_dflash2_grouped_conv_apply(X, base_k, delta_k, Y, B, H, group_size, side, stream, K_conv);
}

void dflash2_qkv_prep_block(
    const __nv_bfloat16* QKV, const float* q_norm_w, const float* k_norm_w,
    const int32_t* d_anchor_pos, __nv_bfloat16* Q_out, __nv_bfloat16* K_out, __nv_bfloat16* V_out,
    int B, int Hq, int Hkv, float rope_theta, float eps, cudaStream_t stream, bool apply_rope
) {
    kernels::launch_dflash2_qkv_prep_block(
        QKV, q_norm_w, k_norm_w, d_anchor_pos, Q_out, K_out, V_out,
        B, Hq, Hkv, rope_theta, eps, stream, apply_rope);
}

void dflash2_noncausal_swa_attn(
    const __nv_bfloat16* Q, const __nv_bfloat16* K_ring, const __nv_bfloat16* V_ring,
    const __nv_bfloat16* K_blk, const __nv_bfloat16* V_blk, __nv_bfloat16* Y_out,
    const int32_t* d_anchor_pos, int B, int Hq, int Hkv, int window,
    cudaStream_t stream, int ring_cap
) {
    kernels::launch_dflash2_noncausal_swa_attn(
        Q, K_ring, V_ring, K_blk, V_blk, Y_out, d_anchor_pos, B, Hq, Hkv, window, stream, ring_cap);
}

void dflash2_conv_res_norm_bf16(
    const __nv_bfloat16* X_sub, const __nv_bfloat16* base_k, const __nv_bfloat16* delta_k,
    __nv_bfloat16* H_res, const float* next_norm_w, __nv_bfloat16* norm_out,
    int B, int H, int group_size, int side, float eps,
    cudaStream_t stream, int norm_row_offset, int K_conv
) {
    kernels::launch_dflash2_conv_res_norm_bf16(
        X_sub, base_k, delta_k, H_res, next_norm_w, norm_out,
        B, H, group_size, side, eps, stream, norm_row_offset, K_conv);
}

void dflash2_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* X, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_act, int B, int I, int H, cudaStream_t stream
) {
    kernels::launch_dflash2_nvfp4_gate_up_swiglu(X, W_q4, W_s1, W_s2, Y_act, B, I, H, stream);
}

void dflash2_swiglu_packed_bf16(
    const __nv_bfloat16* GU, __nv_bfloat16* Y_act, int B, int I, cudaStream_t stream
) {
    kernels::launch_swiglu_packed_bf16(GU, Y_act, B, I, stream);
}

void dflash2_nvfp4_draft_head_selector_tree(
    const __nv_bfloat16* H_in, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* blk_val_scratch, int32_t* blk_idx_scratch, float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, DFlash2TreePlanPod* out_plan,
    int S, int K_sel, int R, int V_draft, int H, int B_verify,
    int max_depth, int max_fanout, float tau_tree, float output_multiplier,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global,
    int32_t* out_block_toks, const float* d_tau_tree, float* logits_fallback,
    DFlash2TreeDedcParamsPod dedc
) {
    kernels::DFlash2TreeDedcParams kd{dedc.min_nodes, dedc.c0_ms, dedc.slope_ms, dedc.margin_scale};
    kernels::launch_dflash2_nvfp4_draft_head_selector_tree(
        H_in, W_q4, W_s1, W_s2, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos,
        reinterpret_cast<kernels::DFlash2TreePlanDevice*>(out_plan),
        S, K_sel, R, V_draft, H, B_verify, max_depth, max_fanout, tau_tree,
        output_multiplier, stream, vocab_ids, V_global, out_block_toks, d_tau_tree, logits_fallback, kd);
}

void dflash2_candidate_selector_tree(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, DFlash2TreePlanPod* out_plan,
    int S, int K_sel, int R, int V_draft, int B_verify,
    int max_depth, int max_fanout, float tau_tree,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global,
    int32_t* out_block_toks, const float* d_tau_tree,
    DFlash2TreeDedcParamsPod dedc
) {
    kernels::DFlash2TreeDedcParams kd{dedc.min_nodes, dedc.c0_ms, dedc.slope_ms, dedc.margin_scale};
    kernels::launch_dflash2_candidate_selector_tree(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos,
        reinterpret_cast<kernels::DFlash2TreePlanDevice*>(out_plan),
        S, K_sel, R, V_draft, B_verify, max_depth, max_fanout, tau_tree,
        stream, vocab_ids, V_global, out_block_toks, d_tau_tree, kd);
}

void dflash2_nvfp4_draft_head_logits(
    const __nv_bfloat16* H_in, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* logits, int S, int V_draft, int H, float output_multiplier, cudaStream_t stream
) {
    kernels::launch_dflash2_nvfp4_draft_head_logits(
        H_in, W_q4, W_s1, W_s2, logits, S, V_draft, H, output_multiplier, stream);
}

void dflash2_candidate_selector_dev(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    const float* d_temp, const uint64_t* d_seed, int32_t* out_toks,
    int S, int K_sel, int R, int V_draft,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global
) {
    kernels::launch_dflash2_candidate_selector_dev(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos, d_temp, d_seed, out_toks,
        S, K_sel, R, V_draft, stream, vocab_ids, V_global);
}

void dflash2_candidate_selector(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, int32_t* out_toks,
    int S, int K_sel, int R, int V_draft, float temperature, uint64_t seed,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global
) {
    kernels::launch_dflash2_candidate_selector(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos, out_toks,
        S, K_sel, R, V_draft, temperature, seed, stream, vocab_ids, V_global);
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
void tree_spec_while_epilogue(
    const int32_t* d_out_tok, const DFlash2TreePlanPod* plan,
    int32_t* d_win_path, int32_t* d_n_commit, int32_t* d_pre_anchor,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos,
    PleHistDevice* d_ple_hist, PleServiceMappedIO* d_ple_io_split_root,
    SpecWhileControlDevice* d_ctrl, SpecWhileMappedIO* d_io,
    cudaGraphConditionalHandle while_handle, bool is_while,
    cudaGraphConditionalHandle if_draft_handle, bool use_if_draft,
    cudaStream_t stream
) {
    fn_tree_spec_while_epilogue_kernel<<<1, 32, 0, stream>>>(
        d_out_tok, reinterpret_cast<const kernels::DFlash2TreePlanDevice*>(plan),
        d_win_path, d_n_commit, d_pre_anchor, d_anchor_tok, d_anchor_pos,
        d_ple_hist, d_ple_io_split_root, d_ctrl, d_io,
        while_handle, is_while, if_draft_handle, use_if_draft);
}
#endif

} // namespace optc::fn_launch
