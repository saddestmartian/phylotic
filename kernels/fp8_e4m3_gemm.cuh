#pragma once
// Wave F1 — Native Blackwell `FP8-E4M3` Per-Row Dense GEMM + Dynamic HC Fused Kernels (`fp8_e4m3_gemm.cuh`)
// Target: RTX 5090 (`sm_120a`, CUDA 13.2), 0B register spills, 100% CUDA Graph capturable (zero host sync).
//
// Format (`QuantFormat::FP8_E4M3 = 9`):
//   - Weight matrix: `[N, K]` uint8 (float8_e4m3fn, 8.0 bpw) + `[N]` FP32 per-row scale (`amax / 448.0`)
//   - ZERO WHT-64 Hadamard rotation (eliminates ~120 WHT-64 launches/forward!)
//   - ZERO inner-loop group-scale loads/multiplies (single epilogue multiply by `W_sc[n]`!)
//
// Kernels:
//   1. `launch_fp8_e4m3_gemm_decode`  (T = 1..16):
//      - T=1 streaming GEMV (`fp8_e4m3_gemv_t1_kernel`) with `L2::evict_first`
//      - T=1..16 3-stage `cp.async.cg` + XOR-swizzled BF16-act x FP8-weight `m16n8k16.row.col.f32.bf16.bf16.f32`
//        (with self-resetting turnstile Split-K for small N, and `NOSK` for N>=2048!)
//      - Env `OPTC_FP8_DENSE_USE_M16N8K32` (default 0): optional FP8xFP8 `m16n8k32` on decode for A/B testing
//   2. `launch_fp8_e4m3_gemm_prefill` (T >= 17):
//      - Fused per-token BF16 -> FP8-E4M3 quantizer (`fp8_quantize_bf16_pertok_kernel`)
//      - Native Blackwell `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (3-stage `cp.async.cg` +
//        bank-conflict-free XOR swizzle, BM=64 x BN=128/64 x BK=64, single epilogue `W_sc[n] * X_sc[t]`)
//      - Env `OPTC_FP8_PREFILL_BF16ACT` (default 0): optional BF16-act `m16n8k16` fallback for A/B testing
//   3. `launch_hc_dynamic_fp8_fused<DO_WRITEBACK>`:
//      - T=1 streaming FP8 HC-Down/Inj + HC-Up/Mix
//      - T=2..16 (and T<=31) turnstile Split-K BF16-act x FP8 TC HC-Down/Inj (NO epilogue launch) + HC-Up/Mix (NO WHT-64)
//      - T>=32 zero-`X_norm` prefill: `hc_wb_invrms_inj_prefill_kernel` -> FP8 `m16n8k32` turnstile HC-Down -> FP8 `m16n8k32` HC-Up

#include "ptx_cache_hints.cuh"
#include "qwen4_exact_ops.cuh"
#include "fp8_prefill_u3.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace optc::kernels {

// ============================================================================
// Runtime Env Switches (cached once per process, 100% CUDA-Graph safe)
// ============================================================================
inline bool optc_fp8_env_flag(const char* name, bool default_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    return !(v[0] == '0' && v[1] == '\0') &&
           !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

inline bool optc_fp8_dense_use_m16n8k32() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_DENSE_USE_M16N8K32", false);
    return enabled;
}

inline bool optc_fp8_prefill_bf16act() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_PREFILL_BF16ACT", false);
    return enabled;
}

inline bool optc_fp8_out_nosk() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_OUT_NOSK", true);
    return enabled;
}

// Wave F4: 1-instruction `cvt.rn.f16x2.e4m3x2` + FP16-MMA decode (Dense + HC) & M32 high-reuse tile
inline bool optc_fp8_dec_fp16_mma() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_DEC_FP16_MMA", true);
    return enabled;
}

// Wave F4: Fast prefill HC (SK=16 170-SM saturation, 1-barrier pipeline, single_stream, tanh.approx.f16x2, 0-bank-conflict epilogue)
inline bool optc_fp8_hc_prefill_fast() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_HC_PREFILL_FAST", true);
    return enabled;
}

// Wave F4: BM=128 x BN=128 x BK=64 2x-W-reuse prefill Dense tile (default OFF — +0.127ms Cold-L2 T=512; opt-in via OPTC_FP8_PREFILL_BM128=1)
inline bool optc_fp8_prefill_bm128() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_PREFILL_BM128", false);
    return enabled;
}

// Wave G1a: K-chunked FP16-accumulate (`m16n8k32.row.col.f16.e4m3.e4m3.f16`, 2x consumer sm_120a TC throughput!)
inline bool optc_fp8_prefill_fp16_accum() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_PREFILL_FP16_ACCUM", true);
    return enabled;
}

// Wave G1b: Auto-enable BM=128 x BN=128 (4-warp 2-CTA/SM) on large prefill (T >= 2048 && >= 512 CTAs)
inline bool optc_fp8_prefill_bm128_large() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_PREFILL_BM128_LARGE", true);
    return enabled;
}

// Wave G1c: Prefill HC ldmatrix hoist (4x fewer SMEM loads) + FP16-accum
inline bool optc_fp8_hc_prefill_hoist() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_HC_PREFILL_HOIST", true);
    return enabled;
}

// Wave G1c A/B: SK=8 for T >= 2048 (default OFF — +0.52ms vs SK=4 at T=4096 due to 2x partial_bf16 HBM traffic; opt-in via OPTC_FP8_HC_PREFILL_SK8_LARGE=1)
inline bool optc_fp8_hc_prefill_sk8_large() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_HC_PREFILL_SK8_LARGE", false);
    return enabled;
}

inline int optc_fp8_env_int(const char* name, int default_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    const int parsed = std::atoi(v);
    return (parsed > 0) ? parsed : default_val;
}

// Wave H1 Item #1: Fused 1-pass WB + Deferred MoE + RMS + Down + Inj prefill kernel (default ON)
inline bool optc_fp8_hc_fused_wb_down() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_HC_FUSED_WB_DOWN", true);
    return enabled;
}

// Wave H2A: BM=64 fused 1-pass WB + Deferred MoE + RMS + Down + Inj prefill kernel (default ON; 2x W_down reuse!)
inline bool optc_fp8_hc_fused_bm64() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_HC_FUSED_BM64", true);
    return enabled;
}

// Wave H2A: Turnstile-fused FP8 emit inside `hc_up_mix_fp8_2stage_znorm_kernel` (default OFF!)
// When ON, turnstile kills 31/32 CTAs (19% SM util @ T_sub=2048 -> +15 ms regression).
// When OFF (default), launches fast full-SM warp-per-token FP8 quantizer immediately on L2-hot `Y_out`!
inline bool optc_fp8_hc_up_fused_emit() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_HC_UP_FUSED_EMIT", false);
    return enabled;
}

// Wave K2: Inline 1-Term MXF4 (E2M1 + UE4M3 g16) emit inside `hc_up_mix_fp8_2stage_znorm_kernel` (default ON; 0 disables for A/B!)
// Zero extra SMEM, zero barriers, zero turnstile — each warp quantizes 4x g16 groups in-register alongside `Y_out` store!
inline bool optc_fp8_hc_up_emit_mxf4() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_HC_UP_EMIT_MXF4", true);
    return enabled;
}

// Wave H2A: Warp-per-token register-only BF16 -> FP8 quantizer for K <= 2048 (default ON; 0B SMEM, 0 __syncthreads())
inline bool optc_fp8_quant_warp() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_QUANT_WARP", true);
    return enabled;
}

// Wave H1/H2A: L2-pinning sub-chunk size for FP8 HC prefill (default 4096 -> pairs with BM=64 for 256 CTAs & 2x fewer W_down/W_up reloads; clamped to [64, 4096])
inline int optc_fp8_hc_prefill_tsub() noexcept {
    static const int tsub = []() {
        int v = optc_fp8_env_int("OPTC_FP8_HC_PREFILL_TSUB", 4096);
        if (v < 64) v = 64;
        if (v > 4096) v = 4096;
        return (v & ~63);
    }();
    return tsub;
}

// Wave H1 Item #5a: K=256 FP16->FP32 promotion with act_max=3.5f (256*3.5 == 128*7.0 == 896 exact equivalence, 2x fewer promotions!)
inline bool optc_fp8_prefill_k256_promote() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_PREFILL_K256_PROMOTE", true);
    return enabled;
}

// Wave H1 Item #5b: Streaming non-allocating `st.global.cs.v4.u32` epilogue stores on large prefill GEMM outputs
inline bool optc_fp8_prefill_st_cs() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_PREFILL_ST_CS", true);
    return enabled;
}

// Wave H1 Item #5b A/B: Optional `cp.async.ca` (L1-cached) on X_fp8 in 4w_bm128_fp16 (default OFF -> `cp.async.cg`)
inline bool optc_fp8_prefill_x_cp_ca() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_PREFILL_X_CP_CA", false);
    return enabled;
}

// Wave H3A Target 1: HC prefill L2-pinning + 1-pass precomputed shared_expert_gate (`L2::evict_first` on mlp_x_in,
// `L2::evict_last` on X_hc4 across hc_wb_down -> hc_up, `L2::evict_first` on turnstile partial_bf16 reads) (default ON)
inline bool optc_fp8_hc_h3_l2pin() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_HC_H3_L2PIN", true);
    return enabled;
}

// Wave H3A Target 1 A/B: Precombine `moe_comb = moe_out + g_sh * shared_out` in 1 pass (default OFF; opt-in via OPTC_FP8_HC_H3_PRECOMBINE=1)
inline bool optc_fp8_hc_h3_precombine() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_HC_H3_PRECOMBINE", false);
    return enabled;
}

// Wave H3A Target 2: High-occupancy 4-warp Small-N (N <= 2048, T >= 1024) FP16-accum prefill kernel (default OFF; 4w_BM128x128 beat all 3 tiles on every shape)
inline bool optc_fp8_prefill_smalln_h3() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_PREFILL_SMALLN_H3", false);
    return enabled;
}

// Wave H3A Target 2 tile selector: 0 = BN128xBM64 4w 2-stage (default), 1 = BN64xBM128 4w 2-stage, 2 = BN64xBM64 4w 3-stage
inline int optc_fp8_prefill_smalln_mode() noexcept {
    static const int mode = []() {
        const char* v = std::getenv("OPTC_FP8_PREFILL_SMALLN_MODE");
        if (!v || !*v) return 0;
        const int parsed = std::atoi(v);
        return (parsed >= 0 && parsed <= 2) ? parsed : 0;
    }();
    return mode;
}

// Wave I1: Fused 2-kernel Zero-X_norm FP8 Dynamic HC Decode (`T = 1..16`, H=2048, R=256):
//   Default OFF (Wave I1 ablation: `up_mix` won -17 us/r, but `down_inj` regressed 0.370->0.630 ms/r @ T=8
//   and 0.401->0.976 ms/r @ T=16; opt-in via OPTC_FP8_HC_DEC_I1=1).
inline bool optc_fp8_hc_dec_i1() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_HC_DEC_I1", false);
    return enabled;
}

// Wave L2A: Standalone 512-CTA 4-K-warp FP8 Dynamic HC Up-Mix Decode kernel (`T = 1..16`, R=256, H%4==0):
//   Decouples the winning Wave I1 Up geometry (512 CTAs = 3.01 waves on 170 SMs, upfront L2::evict_first W_up burst,
//   single __syncthreads(), 0-bank-conflict swizzled sh_sm, 4-lane warp-shuffle stream mix) from the regressed I1 down_inj,
//   consuming `hc_down_inj_fp8_tc_splitk_kernel`'s exact BF16 `M_down` and L2-hot `X_norm` directly. (Default ON)
inline bool optc_fp8_hc_up_dec_l2() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_HC_UP_DEC_L2", true);
    return enabled;
}

// Wave L2B: 1-Warp-Per-Stream Zero-Barrier Register-Resident HC Writeback + Per-Stream RMSNorm Decode (`H == 2048`):
//   Replaces 256-thread 2-barrier 2-pass-X `hc_wb_per_stream_rmsnorm_kernel` with 32-thread (1 warp) per (t, s):
//   ZERO __syncthreads(), ZERO SMEM, single global read of X (8x uint4 kept in registers), upfront L2 prefetch +
//   L2::256B vectorized loads on cold gamma. (Default ON)
inline bool optc_fp8_hc_rms_dec_l2() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_HC_RMS_DEC_L2", true);
    return enabled;
}

// Wave M3: BM=64 HC-Down Prefill optimization (`OPTC_FP8_HC_BM64_M3`, default OFF -> mode 0):
//   0 = off (legacy Wave H2A/H3A `hc_wb_down_inj_fp8_bm64_prefill_kernel`, wins Cold-L2 MOE+INJ 80.85 vs 83.14ms)
//   1 = hoisted W_inj[0..3] + pre-MMA load_quant_x + L2::evict_first on dead branch/moe/shared reads (opt-in)
//   2 = hoisted W_inj[0..3] + MMA-overlapped X/branch/moe/shared HBM prefetch + L2::evict_first (opt-in; wins WB+INJ +3.8% @ 5376/6144)
inline int optc_fp8_hc_bm64_m3_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_FP8_HC_BM64_M3");
        if (!v || !*v) return 0;
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            return 0;
        }
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        return 2;
    }();
    return mode;
}

// Wave P3: High-Bandwidth FP8-E4M3 Dense Decode (`OPTC_FP8_DEC_P3`, default ON) &
//          HC-Down/Inj Decode (`OPTC_HC_DOWN_P3`, default ON) using K-permuted `A=X[16,K] x B=W[BN,K]`
//          `m16n8k16` (1 MMA handles all T<=16!), `L2::evict_first`, zero-SplitK BN=8 RegDir,
//          3-stage W+X cp.async BN=16, and native BF16 TC `W_inj` (eliminates T=12 scalar tail cliff!).
inline bool optc_fp8_dec_p3() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_DEC_P3", true);
    return enabled;
}

inline bool optc_fp8_hc_down_p3() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_HC_DOWN_P3", true);
    return enabled;
}

// Wave R3: FP8 HC Prefill (`OPTC_HC_PREFILL_R3`, default ON) & FP8 HC Decode (`OPTC_HC_DEC_R3`, default ON)
//   Prefill: `hc_up_mix_fp8_r3_bm64_kernel` (-13..18%, 0-bit diff, 0B spills across all T) +
//            `hc_wb_down_inj_fp8_bm32_r3_kernel` (170-SM balanced BM=32 STREAM_MAJOR @ tc<=2048, -22..30%, 0B spills)
//   Decode : `hc_wb_per_stream_rmsnorm_dec_r3_kernel<WB, 8>` (-33..39 us/r L1 / -65..78 us/r L2, 0B spills) +
//            `hc_up_mix_fp8_t1_r3_kernel` (-30 us/r @ T=1, 0-bit diff) +
//            `hc_up_mix_fp8_dec_r3_4kw_kernel` (1-inst LDG.256 @ T=2..16, 0-bit diff, 0B spills)
inline bool optc_hc_prefill_r3() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_HC_PREFILL_R3", true);
    return enabled;
}

inline bool optc_hc_dec_r3() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_HC_DEC_R3", true);
    return enabled;
}

// Wave Y1c: Blackwell sm_120a PDL (Programmatic Dependent Launch) T=1 FP8 Dynamic HC suite (`OPTC_HC_T1_Y1`, default ON)
//   - Overlaps 4-CTA cycle-0 gamma WB+RMSNorm -> 132-CTA 2-row LDG.256 Down+Inj -> 512-CTA 0-SMEM 0-barrier Up-Mix
//   - 0B spills, 0 atomics, 0 spin-wait, 0 deadlock risk, 100% CUDA-Graph safe (-51 us / 81L Cold-L2!)
inline bool& optc_hc_t1_y1_state() noexcept {
    static bool enabled = optc_fp8_env_flag("OPTC_HC_T1_Y1", true);
    return enabled;
}
inline bool optc_hc_t1_y1() noexcept { return optc_hc_t1_y1_state(); }
inline void optc_set_hc_t1_y1(bool en) noexcept { optc_hc_t1_y1_state() = en; }

// Wave Y3: Blackwell sm_120a LDG.256 + STG.256 + L1::no_allocate STREAM_MAJOR HC-Down/Inj Prefill
//   for Deferred-MoE & BM32 prefill paths (`OPTC_HC_BM64_PREFILL_Y3`, default ON = 1)
//   0 = legacy (`hc_wb_down_inj_fp8_bm32_r3_kernel` / `hc_wb_down_inj_fp8_bm64_prefill_kernel`)
//   1 = BM32 STREAM_MAJOR LDG.256(L1::no_allocate)+STG.256 k128 for tc <= 2048 (-5.0% Cold-L2 @ T=2048, 0B spills)
//   2 = opt-in BM32 Y3 for all tc <= 4096
inline int optc_hc_bm64_prefill_y3_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_HC_BM64_PREFILL_Y3");
        if (!v || !*v) return 1;
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            return 0;
        }
        const int parsed = std::atoi(v);
        return (parsed >= 0 && parsed <= 2) ? parsed : 1;
    }();
    return mode;
}

struct fp8_u32x8 {
    uint32_t x0, x1, x2, x3, x4, x5, x6, x7;
};

__device__ __forceinline__ fp8_u32x8 fp8_r3_ldg256_evict(const void* ptr) {
    fp8_u32x8 r;
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t q0, q1, q2, q3;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
        : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
    r.x0 = static_cast<uint32_t>(q0);       r.x1 = static_cast<uint32_t>(q0 >> 32);
    r.x2 = static_cast<uint32_t>(q1);       r.x3 = static_cast<uint32_t>(q1 >> 32);
    r.x4 = static_cast<uint32_t>(q2);       r.x5 = static_cast<uint32_t>(q2 >> 32);
    r.x6 = static_cast<uint32_t>(q3);       r.x7 = static_cast<uint32_t>(q3 >> 32);
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = __ldg(p);
    const uint4 b = __ldg(p + 1);
    r.x0 = a.x; r.x1 = a.y; r.x2 = a.z; r.x3 = a.w;
    r.x4 = b.x; r.x5 = b.y; r.x6 = b.z; r.x7 = b.w;
#endif
    return r;
}

__device__ __forceinline__ fp8_u32x8 fp8_r3_ld256_256b(const void* ptr) {
    fp8_u32x8 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t q0, q1, q2, q3;
    asm volatile(
        "ld.global.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
        : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
    r.x0 = static_cast<uint32_t>(q0);       r.x1 = static_cast<uint32_t>(q0 >> 32);
    r.x2 = static_cast<uint32_t>(q1);       r.x3 = static_cast<uint32_t>(q1 >> 32);
    r.x4 = static_cast<uint32_t>(q2);       r.x5 = static_cast<uint32_t>(q2 >> 32);
    r.x6 = static_cast<uint32_t>(q3);       r.x7 = static_cast<uint32_t>(q3 >> 32);
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = p[0], b = p[1];
    r.x0 = a.x; r.x1 = a.y; r.x2 = a.z; r.x3 = a.w;
    r.x4 = b.x; r.x5 = b.y; r.x6 = b.z; r.x7 = b.w;
#endif
    return r;
}

__device__ __forceinline__ fp8_u32x8 fp8_r3_ldg256_256b(const void* ptr) {
    fp8_u32x8 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t q0, q1, q2, q3;
    asm volatile(
        "ld.global.nc.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
        : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
    r.x0 = static_cast<uint32_t>(q0);       r.x1 = static_cast<uint32_t>(q0 >> 32);
    r.x2 = static_cast<uint32_t>(q1);       r.x3 = static_cast<uint32_t>(q1 >> 32);
    r.x4 = static_cast<uint32_t>(q2);       r.x5 = static_cast<uint32_t>(q2 >> 32);
    r.x6 = static_cast<uint32_t>(q3);       r.x7 = static_cast<uint32_t>(q3 >> 32);
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = __ldg(p), b = __ldg(p + 1);
    r.x0 = a.x; r.x1 = a.y; r.x2 = a.z; r.x3 = a.w;
    r.x4 = b.x; r.x5 = b.y; r.x6 = b.z; r.x7 = b.w;
#endif
    return r;
}

// Per-token FP8 activation quantization max:
//   - U3 unpromoted FP16-accum (`OPTC_FP8_PREFILL_U3=1`, default `0.875f` = 3.5f/4): headroom-scaled for K=2048 pure-FP16!
//   - 3.5f for K=256 FP16-accum (exact 1-bit power-of-2 exponent decrement from 7.0f; 256*3.5 == 128*7.0 == 896!)
//   - 7.0f for K=128 FP16-accum (`OPTC_FP8_PREFILL_K256_PROMOTE=0`)
//   - 448.0f for FP32-accum (`OPTC_FP8_PREFILL_FP16_ACCUM=0`)
inline float optc_fp8_prefill_act_max() noexcept {
    if (!optc_fp8_prefill_fp16_accum()) return 448.0f;
    if (!optc_fp8_prefill_k256_promote()) return 7.0f;
    if (optc_fp8_prefill_u3() && !optc_fp8_prefill_u3_safe_promo() && optc_fp8_prefill_u3_mode() != 4 && optc_fp8_prefill_u3_mode() != 5) {
        return optc_fp8_prefill_u3_act_max();
    }
    return 3.5f;
}

// ============================================================================
// Blackwell sm_120a FP8-E4M3 & cp.async Device Helpers
// ============================================================================
__device__ __forceinline__ void fp8_cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void fp8_cp_async_cg_16_l2_256b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void fp8_cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(gmem_src), "r"(src_bytes));
#else
    if (src_bytes >= 16) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else                 *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void fp8_cp_async_cg_16_l2_256b_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(gmem_src), "r"(src_bytes));
#else
    if (src_bytes >= 16) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else                 *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void fp8_cp_async_ca_16_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(gmem_src), "r"(src_bytes));
#else
    if (src_bytes >= 16) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else                 *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void fp8_st_global_cs_u4(void* dst, const uint4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}

// Wave H3A: Blackwell L2 cache-policy pinning helpers (`L2::evict_last` for persistent X_hc4;
// coherent `ld.global.cg.L2::cache_hint` with `L2::evict_first` for dead turnstile partials)
__device__ __forceinline__ uint64_t fp8_l2_evict_last_policy() {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ uint4 fp8_ld_global_l2_hint_u4(const void* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ void fp8_prefetch_global_l1(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("prefetch.global.L1 [%0];\n" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ uint4 fp8_ldcg_l2_hint_u4(const void* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.cg.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldcg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ void fp8_st_global_l2_hint_u4(void* dst, const uint4& v, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}

__device__ __forceinline__ uint32_t fp8_ldg_l2_hint_u32(const void* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;\n"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

// Wave L2B: 128-bit L2::256B prefetch-hinted global loads for decode RMSNorm
__device__ __forceinline__ uint4 fp8_ld_global_l2_256b_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ uint4 fp8_ldg_l2_256b_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm("ld.global.nc.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ float4 fp8_ldg_l2_256b_f4(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 v;
    asm("ld.global.nc.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];\n"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<const float4*>(ptr));
#endif
}

__device__ __forceinline__ void fp8_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void fp8_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (N_WAIT == 0)      asm volatile("cp.async.wait_group 0;\n");
    else if constexpr (N_WAIT == 1) asm volatile("cp.async.wait_group 1;\n");
    else                            asm volatile("cp.async.wait_group 2;\n");
#endif
}

// 1-instruction native sm_89+/sm_120a E4M3FNx2 -> FP16x2 (0-ULP exact: E4M3 max 448 << FP16 max 65504!)
__device__ __forceinline__ uint32_t fp8_e4m3x2_to_f16x2_u32(uint16_t raw_e4m3x2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(raw_e4m3x2));
    return h2;
#else
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(raw_e4m3x2, __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&hr);
#endif
}

// Fast 5-instruction BF16x2 -> FP16x2 clamped to [-65504, +65504] (guarantees ZERO Inf/NaN in FP16-MMA!)
__device__ __forceinline__ uint32_t fp8_bf16x2_to_f16x2_clamped_u32(uint32_t b2_u32) {
    const float f0 = __uint_as_float(b2_u32 << 16);
    const float f1 = __uint_as_float(b2_u32 & 0xFFFF0000u);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(h2_u32) : "f"(f0), "f"(f1));
    __half2 h2 = *reinterpret_cast<const __half2*>(&h2_u32);
    h2 = __hmax2(__float2half2_rn(-65504.0f), __hmin2(__float2half2_rn(65504.0f), h2));
    return *reinterpret_cast<const uint32_t*>(&h2);
#else
    const float c0 = fmaxf(-65504.0f, fminf(65504.0f, f0));
    const float c1 = fmaxf(-65504.0f, fminf(65504.0f, f1));
    const __half2 h2 = __floats2half2_rn(c0, c1);
    return *reinterpret_cast<const uint32_t*>(&h2);
#endif
}

// Blackwell fast hardware tanh.approx.f16x2 sigmoid: sigma(x) = 0.5 + 0.5 * tanh(0.5 * x)
// Expects pre-halved inputs `hx0 = 0.5 * x0`, `hx1 = 0.5 * x1` (4x fewer SFU ops than 2x exp+rcp!)
__device__ __forceinline__ __half2 fp8_fast_sigmoid_f16x2_from_halfx(float hx0, float hx1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __half2 h_half = __float2half2_rn(0.5f);
    const __half2 in2    = __floats2half2_rn(hx0, hx1);
    uint32_t out_u;
    asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(out_u) : "r"(*reinterpret_cast<const uint32_t*>(&in2)));
    return __hfma2(*reinterpret_cast<const __half2*>(&out_u), h_half, h_half);
#else
    return __floats2half2_rn(1.0f / (1.0f + __expf(-2.0f * hx0)),
                             1.0f / (1.0f + __expf(-2.0f * hx1)));
#endif
}

// 0-ULP exact E4M3FNx2 -> BF16x2 conversion via native sm_89+/sm_120a `cvt.rn.f16x2.e4m3x2`
__device__ __forceinline__ uint32_t fp8_e4m3x2_to_bf16x2_u32(uint16_t raw_e4m3x2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(raw_e4m3x2));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
    return *reinterpret_cast<const uint32_t*>(&b2);
#else
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(raw_e4m3x2, __NV_E4M3);
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hr));
    const __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
    return *reinterpret_cast<const uint32_t*>(&b2);
#endif
}

// Fast E4M3FNx2 -> FP32x2 conversion for streaming GEMV inner loops
__device__ __forceinline__ float2 fp8_e4m3x2_to_f32x2(uint16_t raw_e4m3x2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(raw_e4m3x2));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(raw_e4m3x2, __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&hr));
#endif
}

// Native sm_89+/sm_120a RNE saturating FP32x2 -> E4M3FNx2 (x0 -> low byte, x1 -> high byte)
__device__ __forceinline__ uint16_t fp8_f32x2_to_e4m3x2_u16(float x0, float x1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(x0), "f"(x1));
    return out;
#else
    return __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
#endif
}

__device__ __forceinline__ uint32_t fp8_f32x4_to_e4m3x4_u32(float x0, float x1, float x2, float x3) {
    const uint16_t lo = fp8_f32x2_to_e4m3x2_u16(x0, x1);
    const uint16_t hi = fp8_f32x2_to_e4m3x2_u16(x2, x3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// ============================================================================
// 1A) Decode T = 1 Streaming GEMV (`fp8_e4m3_gemv_t1_kernel`)
//     - 4 warps/CTA = 4 rows/CTA (512..2048 CTAs on Qwen4 dense shapes!)
//     - 16B `ldg_stream_u4` (`L2::evict_first`) on `W_fp8`, L1/L2 cached `X_bf16`
//     - ZERO WHT-64, ZERO SMEM, single epilogue `W_sc[row]` multiply, 0B spills!
// ============================================================================
__global__ __launch_bounds__(128, 4)
void fp8_e4m3_gemv_t1_kernel(
    const __nv_bfloat16* __restrict__ X,     // [1, K] BF16
    const uint8_t*       __restrict__ W_fp8, // [N, K] E4M3FN
    const float*         __restrict__ W_sc,  // [N] FP32
    __nv_bfloat16*       __restrict__ Y,     // [1, N] BF16
    int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const uint8_t* w_row  = W_fp8 + static_cast<size_t>(row) * K;
    float acc = 0.0f;

    for (int k = lane * 16; k < K; k += 512) {
        const uint4 w4  = ldg_stream_u4(reinterpret_cast<const uint4*>(w_row + k), l2_pol);
        const uint4 x4a = *reinterpret_cast<const uint4*>(X + k);
        const uint4 x4b = *reinterpret_cast<const uint4*>(X + k + 8);
        const __nv_bfloat162* xa = reinterpret_cast<const __nv_bfloat162*>(&x4a);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x4b);

        const uint32_t wu[4] = {w4.x, w4.y, w4.z, w4.w};
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] & 0xFFFFu));
            const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] >> 16));
            const float2 xf0 = __bfloat1622float2(xa[p * 2 + 0]);
            const float2 xf1 = __bfloat1622float2(xa[p * 2 + 1]);
            acc = fmaf(wf0.x, xf0.x, acc);
            acc = fmaf(wf0.y, xf0.y, acc);
            acc = fmaf(wf1.x, xf1.x, acc);
            acc = fmaf(wf1.y, xf1.y, acc);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[2 + p] & 0xFFFFu));
            const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[2 + p] >> 16));
            const float2 xf0 = __bfloat1622float2(xb[p * 2 + 0]);
            const float2 xf1 = __bfloat1622float2(xb[p * 2 + 1]);
            acc = fmaf(wf0.x, xf0.x, acc);
            acc = fmaf(wf0.y, xf0.y, acc);
            acc = fmaf(wf1.x, xf1.x, acc);
            acc = fmaf(wf1.y, xf1.y, acc);
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, o);
    }
    if (lane == 0) {
        float out = acc * __ldg(W_sc + row);
        if (residual != nullptr) out += __bfloat162float(residual[row]);
        Y[row] = __float2bfloat16(out);
    }
}

// ============================================================================
// Wave T2: Blackwell sm_120a Roofline T=1 FP8-E4M3 GEMV (`LDG.256` + X reuse + 16-lane K=512)
//   - Toggle `OPTC_FP8_T1_T2=0` for exact baseline `fp8_e4m3_gemv_t1_kernel`.
// ============================================================================
inline bool optc_fp8_t1_t2() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_FP8_T1_T2", true);
    return enabled;
}

__device__ __forceinline__ float fp8_t2_dot16_f32(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    const fp8_u32x8& x, float acc
) {
    const uint32_t wu[4] = {w0, w1, w2, w3};
    const uint32_t xu[8] = {x.x0, x.x1, x.x2, x.x3, x.x4, x.x5, x.x6, x.x7};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] & 0xFFFFu));
        const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] >> 16));
        const uint32_t x_lo = xu[p * 2 + 0];
        const uint32_t x_hi = xu[p * 2 + 1];
        acc = fmaf(wf0.x, __uint_as_float(x_lo << 16),         acc);
        acc = fmaf(wf0.y, __uint_as_float(x_lo & 0xFFFF0000u), acc);
        acc = fmaf(wf1.x, __uint_as_float(x_hi << 16),         acc);
        acc = fmaf(wf1.y, __uint_as_float(x_hi & 0xFFFF0000u), acc);
    }
    return acc;
}

__device__ __forceinline__ float fp8_t2_dot16_h2_f32(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    const __half2 (&xh)[8], float acc
) {
    const uint32_t wu[4] = {w0, w1, w2, w3};
    __half2 ha = __float2half2_rn(0.0f);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t h0_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[p] & 0xFFFFu));
        const uint32_t h1_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[p] >> 16));
        ha = __hfma2(*reinterpret_cast<const __half2*>(&h0_u), xh[p * 2 + 0], ha);
        ha = __hfma2(*reinterpret_cast<const __half2*>(&h1_u), xh[p * 2 + 1], ha);
    }
    const float2 f = __half22float2(ha);
    return acc + (f.x + f.y);
}

__device__ __forceinline__ void fp8_t2_x_to_h2(const fp8_u32x8& x, __half2 (&xh)[8]) {
    xh[0] = __floats2half2_rn(__uint_as_float(x.x0 << 16), __uint_as_float(x.x0 & 0xFFFF0000u));
    xh[1] = __floats2half2_rn(__uint_as_float(x.x1 << 16), __uint_as_float(x.x1 & 0xFFFF0000u));
    xh[2] = __floats2half2_rn(__uint_as_float(x.x2 << 16), __uint_as_float(x.x2 & 0xFFFF0000u));
    xh[3] = __floats2half2_rn(__uint_as_float(x.x3 << 16), __uint_as_float(x.x3 & 0xFFFF0000u));
    xh[4] = __floats2half2_rn(__uint_as_float(x.x4 << 16), __uint_as_float(x.x4 & 0xFFFF0000u));
    xh[5] = __floats2half2_rn(__uint_as_float(x.x5 << 16), __uint_as_float(x.x5 & 0xFFFF0000u));
    xh[6] = __floats2half2_rn(__uint_as_float(x.x6 << 16), __uint_as_float(x.x6 & 0xFFFF0000u));
    xh[7] = __floats2half2_rn(__uint_as_float(x.x7 << 16), __uint_as_float(x.x7 & 0xFFFF0000u));
}

template <int WARPS, int ROWS_PER_WP, int K_WARPS, bool USE_H2_DOT = false>
__global__ __launch_bounds__(WARPS * 32, (WARPS <= 2 ? 12 : 6))
void fp8_e4m3_gemv_t1_t2_kernel(
    const __nv_bfloat16* __restrict__ X,     // [1, K] BF16 (32B aligned)
    const uint8_t*       __restrict__ W_fp8, // [N, K] E4M3FN (32B aligned, K % 32 == 0)
    const float*         __restrict__ W_sc,  // [N] FP32
    __nv_bfloat16*       __restrict__ Y,     // [1, N] BF16
    int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    static_assert(ROWS_PER_WP == 1 || ROWS_PER_WP == 2, "ROWS_PER_WP must be 1 or 2");
    static_assert((WARPS % K_WARPS) == 0, "WARPS must be divisible by K_WARPS");
    constexpr int N_WP = WARPS / K_WARPS;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wp   = warp / K_WARPS;
    const int kw   = warp % K_WARPS;

    const int row0   = (blockIdx.x * N_WP + wp) * ROWS_PER_WP;
    const bool r0_ok = (row0 < N);
    const bool r1_ok = (ROWS_PER_WP == 2) && ((row0 + 1) < N);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (r0_ok) {
        const uint8_t* wr0 = W_fp8 + static_cast<size_t>(row0) * K;
        const uint8_t* wr1 = W_fp8 + static_cast<size_t>(r1_ok ? (row0 + 1) : row0) * K;
        const int stride_k = 1024 * K_WARPS;
        for (int k = kw * 1024 + lane * 32; k < K; k += stride_k) {
            const fp8_u32x8 w0 = fp8_r3_ldg256_evict(wr0 + k);
            fp8_u32x8 w1{};
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) w1 = fp8_r3_ldg256_evict(wr1 + k);
            }
            const fp8_u32x8 x0 = fp8_r3_ldg256_256b(X + k);
            const fp8_u32x8 x1 = fp8_r3_ldg256_256b(X + k + 16);

            if constexpr (USE_H2_DOT) {
                __half2 xh0[8], xh1[8];
                fp8_t2_x_to_h2(x0, xh0);
                fp8_t2_x_to_h2(x1, xh1);
                acc0 = fp8_t2_dot16_h2_f32(w0.x0, w0.x1, w0.x2, w0.x3, xh0, acc0);
                acc0 = fp8_t2_dot16_h2_f32(w0.x4, w0.x5, w0.x6, w0.x7, xh1, acc0);
                if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                    acc1 = fp8_t2_dot16_h2_f32(w1.x0, w1.x1, w1.x2, w1.x3, xh0, acc1);
                    acc1 = fp8_t2_dot16_h2_f32(w1.x4, w1.x5, w1.x6, w1.x7, xh1, acc1);
                }
            } else {
                acc0 = fp8_t2_dot16_f32(w0.x0, w0.x1, w0.x2, w0.x3, x0, acc0);
                acc0 = fp8_t2_dot16_f32(w0.x4, w0.x5, w0.x6, w0.x7, x1, acc0);
                if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                    acc1 = fp8_t2_dot16_f32(w1.x0, w1.x1, w1.x2, w1.x3, x0, acc1);
                    acc1 = fp8_t2_dot16_f32(w1.x4, w1.x5, w1.x6, w1.x7, x1, acc1);
                }
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        if constexpr (ROWS_PER_WP == 2) acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
    }

    if constexpr (K_WARPS == 1) {
        if (lane == 0 && r0_ok) {
            float out0 = acc0 * __ldg(W_sc + row0);
            if (residual != nullptr) out0 += __bfloat162float(__ldg(residual + row0));
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    float out1 = acc1 * __ldg(W_sc + row0 + 1);
                    if (residual != nullptr) out1 += __bfloat162float(__ldg(residual + row0 + 1));
                    *reinterpret_cast<__nv_bfloat162*>(Y + row0) = __floats2bfloat162_rn(out0, out1);
                } else {
                    Y[row0] = __float2bfloat16(out0);
                }
            } else {
                Y[row0] = __float2bfloat16(out0);
            }
        }
    } else {
        __shared__ float sh_kred[N_WP][ROWS_PER_WP][K_WARPS];
        if (lane == 0) {
            sh_kred[wp][0][kw] = acc0;
            if constexpr (ROWS_PER_WP == 2) sh_kred[wp][1][kw] = acc1;
        }
        __syncthreads();
        if (kw == 0 && lane == 0 && r0_ok) {
            float sum0 = sh_kred[wp][0][0];
            #pragma unroll
            for (int k = 1; k < K_WARPS; ++k) sum0 += sh_kred[wp][0][k];
            float out0 = sum0 * __ldg(W_sc + row0);
            if (residual != nullptr) out0 += __bfloat162float(__ldg(residual + row0));
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    float sum1 = sh_kred[wp][1][0];
                    #pragma unroll
                    for (int k = 1; k < K_WARPS; ++k) sum1 += sh_kred[wp][1][k];
                    float out1 = sum1 * __ldg(W_sc + row0 + 1);
                    if (residual != nullptr) out1 += __bfloat162float(__ldg(residual + row0 + 1));
                    *reinterpret_cast<__nv_bfloat162*>(Y + row0) = __floats2bfloat162_rn(out0, out1);
                } else {
                    Y[row0] = __float2bfloat16(out0);
                }
            } else {
                Y[row0] = __float2bfloat16(out0);
            }
        }
    }
}

// T2 K==512 Half-Warp Single-Shot LDG.256 Kernel (`shared_mlp down [2048, 512]`):
//   - 16 lanes x 32B `LDG.256` = ENTIRE 512B row in ONE instruction!
//   - ZERO K-loop, ZERO SMEM, ZERO __syncthreads(), only 4 half-warp shuffles!
template <int WARPS, int ROWS_PER_HW, bool USE_H2_DOT = false>
__global__ __launch_bounds__(WARPS * 32, (WARPS == 1 ? 16 : 12))
void fp8_e4m3_gemv_t1_t2_k512_kernel(
    const __nv_bfloat16* __restrict__ X,     // [1, 512] BF16 (32B aligned)
    const uint8_t*       __restrict__ W_fp8, // [N, 512] E4M3FN (32B aligned)
    const float*         __restrict__ W_sc,  // [N] FP32
    __nv_bfloat16*       __restrict__ Y,     // [1, N] BF16
    int N,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    static_assert(ROWS_PER_HW == 1 || ROWS_PER_HW == 2, "ROWS_PER_HW must be 1 or 2");
    constexpr int HWARPS = WARPS * 2;
    const int tid = threadIdx.x;
    const int hw  = tid >> 4;
    const int hl  = tid & 15;
    const int row0 = (blockIdx.x * HWARPS + hw) * ROWS_PER_HW;
    if (row0 >= N) return;
    const bool r1_ok = (ROWS_PER_HW == 2) && ((row0 + 1) < N);

    const int k = hl * 32;
    const fp8_u32x8 w0 = fp8_r3_ldg256_evict(W_fp8 + static_cast<size_t>(row0) * 512 + k);
    fp8_u32x8 w1{};
    if constexpr (ROWS_PER_HW == 2) {
        if (r1_ok) w1 = fp8_r3_ldg256_evict(W_fp8 + static_cast<size_t>(row0 + 1) * 512 + k);
    }
    const fp8_u32x8 x0 = fp8_r3_ldg256_256b(X + k);
    const fp8_u32x8 x1 = fp8_r3_ldg256_256b(X + k + 16);

    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (USE_H2_DOT) {
        __half2 xh0[8], xh1[8];
        fp8_t2_x_to_h2(x0, xh0);
        fp8_t2_x_to_h2(x1, xh1);
        acc0 = fp8_t2_dot16_h2_f32(w0.x0, w0.x1, w0.x2, w0.x3, xh0, acc0);
        acc0 = fp8_t2_dot16_h2_f32(w0.x4, w0.x5, w0.x6, w0.x7, xh1, acc0);
        if constexpr (ROWS_PER_HW == 2) if (r1_ok) {
            acc1 = fp8_t2_dot16_h2_f32(w1.x0, w1.x1, w1.x2, w1.x3, xh0, acc1);
            acc1 = fp8_t2_dot16_h2_f32(w1.x4, w1.x5, w1.x6, w1.x7, xh1, acc1);
        }
    } else {
        acc0 = fp8_t2_dot16_f32(w0.x0, w0.x1, w0.x2, w0.x3, x0, acc0);
        acc0 = fp8_t2_dot16_f32(w0.x4, w0.x5, w0.x6, w0.x7, x1, acc0);
        if constexpr (ROWS_PER_HW == 2) if (r1_ok) {
            acc1 = fp8_t2_dot16_f32(w1.x0, w1.x1, w1.x2, w1.x3, x0, acc1);
            acc1 = fp8_t2_dot16_f32(w1.x4, w1.x5, w1.x6, w1.x7, x1, acc1);
        }
    }

    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, o, 16);
        if constexpr (ROWS_PER_HW == 2) acc1 += __shfl_down_sync(0xffffffffu, acc1, o, 16);
    }
    if (hl == 0) {
        float out0 = acc0 * __ldg(W_sc + row0);
        if (residual != nullptr) out0 += __bfloat162float(__ldg(residual + row0));
        if constexpr (ROWS_PER_HW == 2) {
            if (r1_ok) {
                float out1 = acc1 * __ldg(W_sc + row0 + 1);
                if (residual != nullptr) out1 += __bfloat162float(__ldg(residual + row0 + 1));
                *reinterpret_cast<__nv_bfloat162*>(Y + row0) = __floats2bfloat162_rn(out0, out1);
            } else {
                Y[row0] = __float2bfloat16(out0);
            }
        } else {
            Y[row0] = __float2bfloat16(out0);
        }
    }
}

// Wave Z4b HC-1-PDL: default MoE-only (`OPTC_Z4B_PRODUCER_OUT_PDL=1`, -7.1 us, 0-bit exact);
// set `OPTC_Z4B_PRODUCER_OUT_PDL=2` to also enable opt-in MXF4/FP8 o_proj outgoing PDL.
inline bool optc_fp8_z4b_producer_out_pdl() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_Z4B_PRODUCER_OUT_PDL");
        if (!v || !*v) return false;
        return std::atoi(v) >= 2;
    }();
    return enabled;
}

// T2 Round-3: Cycle-0 Overlapped `LDG.256` + Coalesced `sh_x` FP8-E4M3 GEMV (K == 2048 or 4096)
template <int K_FIXED, int WARPS, int ROWS_PER_WP, bool OUT_PDL = false>
__global__ __launch_bounds__(WARPS * 32, (WARPS <= 2 ? 10 : 6))
void fp8_e4m3_gemv_t1_t2_smemx_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t*       __restrict__ W_fp8,
    const float*         __restrict__ W_sc,
    __nv_bfloat16*       __restrict__ Y,
    int N,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    static_assert(K_FIXED == 2048 || K_FIXED == 4096, "K_FIXED must be 2048 or 4096");
    static_assert(ROWS_PER_WP == 1 || ROWS_PER_WP == 2, "ROWS_PER_WP in {1,2}");
    constexpr int K_CHUNKS = K_FIXED / 1024;
    constexpr int BLOCK_T  = WARPS * 32;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * WARPS + warp) * ROWS_PER_WP;

    // 1) Fire chunk-0 LDG.256 BEFORE staging X!
    fp8_u32x8 w_cur[ROWS_PER_WP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WP; ++r) {
        const int row = row0 + r;
        w_cur[r] = (row < N) ? fp8_r3_ldg256_evict(W_fp8 + static_cast<size_t>(row) * K_FIXED + lane * 32) : fp8_u32x8{};
    }

    // 2) Stage X[0..K_FIXED-1] into bank-conflict-free SMEM (`sh_x[chk][pair=0..1][half=0..1][lane=0..31]`, 4/8 KB)
    __shared__ uint4 sh_x[K_CHUNKS][2][2][32];
    constexpr int N_VEC16 = K_FIXED >> 4;
    for (int v16 = tid; v16 < N_VEC16; v16 += BLOCK_T) {
        const fp8_u32x8 xv = fp8_r3_ldg256_256b(X + v16 * 16);
        const int chk = v16 >> 6;
        const int loc = v16 & 63;
        const int ln  = loc >> 1;
        const int pr  = loc & 1;
        sh_x[chk][pr][0][ln] = make_uint4(xv.x0, xv.x1, xv.x2, xv.x3);
        sh_x[chk][pr][1][ln] = make_uint4(xv.x4, xv.x5, xv.x6, xv.x7);
    }
    __syncthreads();

    float acc[ROWS_PER_WP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WP; ++r) acc[r] = 0.0f;

    #pragma unroll
    for (int chk = 0; chk < K_CHUNKS; ++chk) {
        fp8_u32x8 w_nxt[ROWS_PER_WP];
        if (chk + 1 < K_CHUNKS) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WP; ++r) {
                const int row = row0 + r;
                w_nxt[r] = (row < N) ? fp8_r3_ldg256_evict(W_fp8 + static_cast<size_t>(row) * K_FIXED + (chk + 1) * 1024 + lane * 32) : fp8_u32x8{};
            }
        }
        const uint4 x0a = sh_x[chk][0][0][lane];
        const uint4 x0b = sh_x[chk][0][1][lane];
        const fp8_u32x8 x0{x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w};
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WP; ++r) {
            acc[r] = fp8_t2_dot16_f32(w_cur[r].x0, w_cur[r].x1, w_cur[r].x2, w_cur[r].x3, x0, acc[r]);
        }
        const uint4 x1a = sh_x[chk][1][0][lane];
        const uint4 x1b = sh_x[chk][1][1][lane];
        const fp8_u32x8 x1{x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w};
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WP; ++r) {
            acc[r] = fp8_t2_dot16_f32(w_cur[r].x4, w_cur[r].x5, w_cur[r].x6, w_cur[r].x7, x1, acc[r]);
        }
        if (chk + 1 < K_CHUNKS) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WP; ++r) w_cur[r] = w_nxt[r];
        }
    }

    // Wave Z4b HC-1-PDL: all W_fp8 HBM loads consumed -> overlap next ST0_WB_RMS launch + cold gamma!
    if constexpr (OUT_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WP; ++r) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], o);
    }
    if (lane == 0 && row0 < N) {
        float out0 = acc[0] * __ldg(W_sc + row0);
        if (residual != nullptr) out0 += __bfloat162float(__ldg(residual + row0));
        if constexpr (ROWS_PER_WP == 2) {
            if (row0 + 1 < N) {
                float out1 = acc[1] * __ldg(W_sc + row0 + 1);
                if (residual != nullptr) out1 += __bfloat162float(__ldg(residual + row0 + 1));
                *reinterpret_cast<__nv_bfloat162*>(Y + row0) = __floats2bfloat162_rn(out0, out1);
            } else {
                Y[row0] = __float2bfloat16(out0);
            }
        } else {
            Y[row0] = __float2bfloat16(out0);
        }
    }
}

// T2 Round-5: 170-SM Wave-Balanced `LDG.256` + `sh_x` FP8-E4M3 GEMV (K == 4096 or 2048)
//   - Eliminates `512 = 3*170 + 2` (+33% 2-CTA tail wave) on `[2048, 4096]` (`qsa_o_proj`, `gdn_out_proj`)!
template <int K_FIXED, int WARPS, int K_WARPS, int N_CTAS>
__global__ __launch_bounds__(WARPS * 32, (WARPS <= 4 ? 6 : 4))
void fp8_e4m3_gemv_t1_t2_wb_smemx_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t*       __restrict__ W_fp8,
    const float*         __restrict__ W_sc,
    __nv_bfloat16*       __restrict__ Y,
    int N,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    static_assert(K_FIXED == 2048 || K_FIXED == 4096, "K_FIXED must be 2048 or 4096");
    static_assert(K_WARPS == 1 || K_WARPS == 2, "K_WARPS in {1,2}");
    static_assert((WARPS % K_WARPS) == 0, "WARPS divisible by K_WARPS");
    constexpr int K_CHUNKS     = K_FIXED / 1024;
    constexpr int CHKS_PER_KW  = K_CHUNKS / K_WARPS;
    constexpr int BLOCK_T      = WARPS * 32;
    constexpr int ROWS_STEP    = WARPS / K_WARPS;

    const int b = blockIdx.x;
    if (b >= N_CTAS) return;

    const int base_r  = N / N_CTAS;
    const int rem_r   = N - base_r * N_CTAS;
    const int r_start = (b < rem_r) ? (b * (base_r + 1)) : (rem_r * (base_r + 1) + (b - rem_r) * base_r);
    const int n_rows  = (b < rem_r) ? (base_r + 1) : base_r;
    if (n_rows <= 0) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wp   = warp / K_WARPS;
    const int kw   = warp % K_WARPS;
    const int chk0 = kw * CHKS_PER_KW;

    // 1) Fire first-row chunk-0 LDG.256 BEFORE staging sh_x!
    fp8_u32x8 w_cur = (wp < n_rows)
        ? fp8_r3_ldg256_evict(W_fp8 + static_cast<size_t>(r_start + wp) * K_FIXED + chk0 * 1024 + lane * 32)
        : fp8_u32x8{};

    // 2) Stage X[0..K_FIXED-1] into bank-conflict-free SMEM ONCE per CTA
    __shared__ uint4 sh_x[K_CHUNKS][2][2][32];
    __shared__ float sh_sk[ROWS_STEP][K_WARPS > 1 ? 2 : 1];
    constexpr int N_VEC16 = K_FIXED >> 4;
    for (int v16 = tid; v16 < N_VEC16; v16 += BLOCK_T) {
        const fp8_u32x8 xv = fp8_r3_ldg256_256b(X + v16 * 16);
        const int chk = v16 >> 6;
        const int loc = v16 & 63;
        const int ln  = loc >> 1;
        const int pr  = loc & 1;
        sh_x[chk][pr][0][ln] = make_uint4(xv.x0, xv.x1, xv.x2, xv.x3);
        sh_x[chk][pr][1][ln] = make_uint4(xv.x4, xv.x5, xv.x6, xv.x7);
    }
    __syncthreads();

    for (int off = 0; off < n_rows; off += ROWS_STEP) {
        const int rl  = off + wp;
        const int row = r_start + rl;
        float acc = 0.0f;

        #pragma unroll
        for (int c = 0; c < CHKS_PER_KW; ++c) {
            const int chk = chk0 + c;
            fp8_u32x8 w_nxt{};
            if (c + 1 < CHKS_PER_KW) {
                if (rl < n_rows) {
                    w_nxt = fp8_r3_ldg256_evict(W_fp8 + static_cast<size_t>(row) * K_FIXED + (chk + 1) * 1024 + lane * 32);
                }
            } else {
                const int rl_n = off + ROWS_STEP + wp;
                if (rl_n < n_rows) {
                    w_nxt = fp8_r3_ldg256_evict(W_fp8 + static_cast<size_t>(r_start + rl_n) * K_FIXED + chk0 * 1024 + lane * 32);
                }
            }
            if (rl < n_rows) {
                const uint4 x0a = sh_x[chk][0][0][lane];
                const uint4 x0b = sh_x[chk][0][1][lane];
                const fp8_u32x8 x0{x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w};
                acc = fp8_t2_dot16_f32(w_cur.x0, w_cur.x1, w_cur.x2, w_cur.x3, x0, acc);
                const uint4 x1a = sh_x[chk][1][0][lane];
                const uint4 x1b = sh_x[chk][1][1][lane];
                const fp8_u32x8 x1{x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w};
                acc = fp8_t2_dot16_f32(w_cur.x4, w_cur.x5, w_cur.x6, w_cur.x7, x1, acc);
            }
            w_cur = w_nxt;
        }

        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);

        if constexpr (K_WARPS == 2) {
            if (lane == 0) sh_sk[wp][kw] = acc;
            __syncthreads();
            if (kw == 0 && lane == 0 && rl < n_rows) {
                float out = (sh_sk[wp][0] + sh_sk[wp][1]) * __ldg(W_sc + row);
                if (residual != nullptr) out += __bfloat162float(__ldg(residual + row));
                Y[row] = __float2bfloat16(out);
            }
            if (off + ROWS_STEP < n_rows) __syncthreads();
        } else {
            if (lane == 0 && rl < n_rows) {
                float out = acc * __ldg(W_sc + row);
                if (residual != nullptr) out += __bfloat162float(__ldg(residual + row));
                Y[row] = __float2bfloat16(out);
            }
        }
    }
}

// ============================================================================
// 1B) Decode T = 1..16 FP16/BF16-Act x FP8-E4M3-Row 3-Stage `cp.async.cg` TC Kernel
//     - Wave F4 (`FP16_MMA = true`, default): 1-inst `cvt.rn.f16x2.e4m3x2` + clamped BF16->FP16 X
//       feeding `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`!
//     - `FP16_MMA = false` (`OPTC_FP8_DEC_FP16_MMA=0`): original BF16-MMA path for strict A/B.
//     - 3-stage pipeline for T_MAX=8 (24 KB SMEM -> 4 CTAs/SM!)
//     - 2-stage pipeline for T_MAX=16 (24 KB SMEM -> 4 CTAs/SM!)
//     - Bank-conflict-free 16B XOR swizzle on sh.k.w and sh.k.x
//     - Supports `!SPLIT_K`, `SPLIT_K + TURNSTILE` (zero extra launch!), and `SPLIT_K` fallback.
// ============================================================================
template <bool SPLIT_K, int T_MAX = 8, bool TURNSTILE = false, bool FP16_MMA = true>
__global__ __launch_bounds__(128, 4)
void fp8_e4m3_tc_decode_cpasync_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,    // [T, K] BF16 (direct, unrotated!)
    const uint8_t*       __restrict__ W_fp8,     // [N, K] E4M3FN
    const float*         __restrict__ W_sc,      // [N] FP32 per-row scale
    __nv_bfloat16*       __restrict__ Y_bf16,    // [T, N] BF16 output
    float*               __restrict__ Y_part,    // [N/16, SK, T, 16] (TURNSTILE) or [SK, T, N] (!TURNSTILE)
    uint32_t*            __restrict__ done_ctr,  // [N/16] zero-init self-resetting (TURNSTILE)
    int T, int N, int K, int k_per_split,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    constexpr int N_TILES = T_MAX / 8;
    constexpr int STAGES  = (T_MAX <= 8) ? 3 : 2;
    const int n_tile   = blockIdx.x;
    const int row_base = n_tile * 16;
    if (row_base >= N) return;

    const int sk_id   = SPLIT_K ? blockIdx.y : 0;
    const int SK      = SPLIT_K ? gridDim.y  : 1;
    const int k_start = sk_id * k_per_split;
    const int k_end   = min(K, k_start + k_per_split);
    const int n_k     = (k_start < k_end) ? ((k_end - k_start) >> 8) : 0;

    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wk   = warp * 64;

    union ShMem {
        struct {
            uint8_t       w[STAGES][16][256];      // 12 KB (3-stage) or  8 KB (2-stage)
            __nv_bfloat16 x[STAGES][T_MAX][256];   // 12 KB (3-stage) or 16 KB (2-stage)
        } k;
        struct {
            float sm[4][16][T_MAX];                // 2 KB or 4 KB epilogue reduction
            int   is_last;
        } ep;
    };
    __shared__ alignas(16) ShMem sh;

    float tot[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        tot[nt][0] = tot[nt][1] = tot[nt][2] = tot[nt][3] = 0.0f;
    }

    if (n_k > 0) {
        if (T < T_MAX) {
            #pragma unroll
            for (int s = 0; s < STAGES; ++s) {
                #pragma unroll
                for (int p = 0; p < 2 * N_TILES; ++p) {
                    const int idx = tid + p * 128;
                    const int xr  = idx >> 5;
                    if (xr >= T) {
                        const int c16 = idx & 31;
                        *reinterpret_cast<uint4*>(&sh.k.x[s][xr][c16 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }

        auto issue_tile = [&](int stage, int k0) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx    = tid + p * 128;
                const int wr     = idx >> 4;
                const int c16    = idx & 15;
                const int swz_wc = (c16 ^ (wr & 7)) * 16;
                fp8_cp_async_cg_16_l2_256b(
                    &sh.k.w[stage][wr][swz_wc],
                    W_fp8 + static_cast<size_t>(row_base + wr) * K + k0 + c16 * 16);
            }
            #pragma unroll
            for (int p = 0; p < 2 * N_TILES; ++p) {
                const int idx = tid + p * 128;
                const int xr  = idx >> 5;
                if (xr < T) {
                    const int c16    = idx & 31;
                    const int swz_xc = (c16 ^ (xr & 7)) * 8;
                    fp8_cp_async_cg_16_l2_256b(
                        &sh.k.x[stage][xr][swz_xc],
                        X_bf16 + static_cast<size_t>(xr) * K + k0 + c16 * 8);
                }
            }
            fp8_cp_async_commit();
        };

        issue_tile(0, k_start);
        if constexpr (STAGES == 3) {
            if (n_k > 1) {
                issue_tile(1, k_start + 256);
                fp8_cp_async_wait<1>();
            } else {
                fp8_cp_async_wait<0>();
            }
        } else {
            fp8_cp_async_wait<0>();
        }
        __syncthreads();

        int cur_stage = 0;
        int pf_stage  = STAGES - 1;
        for (int ki = 0; ki < n_k; ++ki) {
            const int pf_ki = ki + (STAGES - 1);
            if (pf_ki < n_k) {
                issue_tile(pf_stage, k_start + pf_ki * 256);
            }

            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const int kc    = wk + ks;
                const int sc_w  = ((kc >> 4) ^ g) * 16;
                const int c16_x = kc >> 3;
                const int sc_x0 = (c16_x ^ g) * 8;
                const int sc_x1 = ((c16_x + 1) ^ g) * 8;

                const uint16_t p0 = *reinterpret_cast<const uint16_t*>(&sh.k.w[cur_stage][g][sc_w + t * 2]);
                const uint16_t p1 = *reinterpret_cast<const uint16_t*>(&sh.k.w[cur_stage][g + 8][sc_w + t * 2]);
                const uint16_t p2 = *reinterpret_cast<const uint16_t*>(&sh.k.w[cur_stage][g][sc_w + 8 + t * 2]);
                const uint16_t p3 = *reinterpret_cast<const uint16_t*>(&sh.k.w[cur_stage][g + 8][sc_w + 8 + t * 2]);
                if constexpr (FP16_MMA) {
                    const uint32_t a0 = fp8_e4m3x2_to_f16x2_u32(p0);
                    const uint32_t a1 = fp8_e4m3x2_to_f16x2_u32(p1);
                    const uint32_t a2 = fp8_e4m3x2_to_f16x2_u32(p2);
                    const uint32_t a3 = fp8_e4m3x2_to_f16x2_u32(p3);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const uint32_t b0 = fp8_bf16x2_to_f16x2_clamped_u32(
                            *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][nt * 8 + g][sc_x0 + t * 2]));
                        const uint32_t b1 = fp8_bf16x2_to_f16x2_clamped_u32(
                            *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][nt * 8 + g][sc_x1 + t * 2]));
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(tot[nt][0]), "+f"(tot[nt][1]), "+f"(tot[nt][2]), "+f"(tot[nt][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                        );
                    }
                } else {
                    const uint32_t a0 = fp8_e4m3x2_to_bf16x2_u32(p0);
                    const uint32_t a1 = fp8_e4m3x2_to_bf16x2_u32(p1);
                    const uint32_t a2 = fp8_e4m3x2_to_bf16x2_u32(p2);
                    const uint32_t a3 = fp8_e4m3x2_to_bf16x2_u32(p3);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][nt * 8 + g][sc_x0 + t * 2]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][nt * 8 + g][sc_x1 + t * 2]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(tot[nt][0]), "+f"(tot[nt][1]), "+f"(tot[nt][2]), "+f"(tot[nt][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                        );
                    }
                }
            }

            if (ki + 1 < n_k) {
                if constexpr (STAGES == 3) {
                    if (pf_ki < n_k) fp8_cp_async_wait<1>();
                    else             fp8_cp_async_wait<0>();
                } else {
                    fp8_cp_async_wait<0>();
                }
                __syncthreads();
                if constexpr (STAGES == 3) {
                    cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
                    pf_stage  = (pf_stage  == 2) ? 0 : (pf_stage  + 1);
                } else {
                    cur_stage ^= 1;
                    pf_stage  ^= 1;
                }
            }
        }
    }

    __syncthreads(); // Ensure all warps finish reading sh.k before writing aliased sh.ep
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        sh.ep.sm[warp][g][nt * 8 + t * 2 + 0]     = tot[nt][0];
        sh.ep.sm[warp][g][nt * 8 + t * 2 + 1]     = tot[nt][1];
        sh.ep.sm[warp][g + 8][nt * 8 + t * 2 + 0] = tot[nt][2];
        sh.ep.sm[warp][g + 8][nt * 8 + t * 2 + 1] = tot[nt][3];
    }
    __syncthreads();

    if constexpr (!SPLIT_K) {
        const int rr  = tid & 15;
        const int tk0 = tid >> 4;
        const float sc = __ldg(W_sc + row_base + rr);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk = nt * 8 + tk0;
            if (tk < T) {
                float sum = ((sh.ep.sm[0][rr][tk] + sh.ep.sm[1][rr][tk]) + (sh.ep.sm[2][rr][tk] + sh.ep.sm[3][rr][tk])) * sc;
                const size_t out_idx = static_cast<size_t>(tk) * N + row_base + rr;
                if (residual != nullptr) sum += __bfloat162float(residual[out_idx]);
                Y_bf16[out_idx] = __float2bfloat16(sum);
            }
        }
    } else if constexpr (TURNSTILE) {
        const int rr  = tid & 15;
        const int tk0 = tid >> 4;
        float* tile_part = Y_part + (static_cast<size_t>(n_tile) * SK + sk_id) * static_cast<size_t>(T) * 16ULL;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk = nt * 8 + tk0;
            if (tk < T) {
                float sum = (sh.ep.sm[0][rr][tk] + sh.ep.sm[1][rr][tk]) + (sh.ep.sm[2][rr][tk] + sh.ep.sm[3][rr][tk]);
                tile_part[static_cast<size_t>(tk) * 16ULL + rr] = sum;
            }
        }
        __threadfence();
        __syncthreads();

        if (tid == 0) {
            uint32_t prev = atomicAdd(&done_ctr[n_tile], 1u);
            sh.ep.is_last = (prev + 1u == static_cast<uint32_t>(SK)) ? 1 : 0;
            if (sh.ep.is_last) done_ctr[n_tile] = 0u;
        }
        __syncthreads();

        if (sh.ep.is_last) {
            const float* n_base = Y_part + static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * static_cast<size_t>(T) * 16ULL;
            const float sc = __ldg(W_sc + row_base + rr);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int tk = nt * 8 + tk0;
                if (tk < T) {
                    float acc = 0.0f;
                    for (int s = 0; s < SK; ++s) {
                        acc += __ldcg(&n_base[(static_cast<size_t>(s) * T + tk) * 16ULL + rr]);
                    }
                    float out = acc * sc;
                    const size_t out_idx = static_cast<size_t>(tk) * N + row_base + rr;
                    if (residual != nullptr) out += __bfloat162float(residual[out_idx]);
                    Y_bf16[out_idx] = __float2bfloat16(out);
                }
            }
        }
    } else {
        const int rr  = tid & 15;
        const int tk0 = tid >> 4;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk = nt * 8 + tk0;
            if (tk < T) {
                float sum = (sh.ep.sm[0][rr][tk] + sh.ep.sm[1][rr][tk]) + (sh.ep.sm[2][rr][tk] + sh.ep.sm[3][rr][tk]);
                Y_part[(static_cast<size_t>(sk_id) * T + tk) * N + row_base + rr] = sum;
            }
        }
    }
}

// Wave F4 High-Reuse M=32 Decode FP16-MMA Kernel (`N >= 8192`, `K % 256 == 0`, `!SPLIT_K`):
//   - Computes 32 output rows per CTA (2x `m=16` weight tiles sharing the same X tile!)
//   - Cuts L2->SMEM `X` traffic by 2x AND amortizes BF16->FP16 `X` conversion across 2x weight rows!
//   - 2-stage pipeline: 24 KB SMEM (T_MAX=8 -> 4 CTAs/SM) or 32 KB SMEM (T_MAX=16 -> 3 CTAs/SM), 0B spills!
template <int T_MAX = 8>
__global__ __launch_bounds__(128, (T_MAX <= 8) ? 4 : 3)
void fp8_e4m3_tc_decode_m32_cpasync_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t*       __restrict__ W_fp8,
    const float*         __restrict__ W_sc,
    __nv_bfloat16*       __restrict__ Y_bf16,
    int T, int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    constexpr int N_TILES = T_MAX / 8;
    const int row_base = blockIdx.x * 32;
    if (row_base >= N) return;

    const int n_k  = K >> 8;
    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wk   = warp * 64;

    union ShMem32 {
        struct {
            uint8_t       w[2][32][256];      // 16 KB
            __nv_bfloat16 x[2][T_MAX][256];   //  8 KB (T_MAX=8) or 16 KB (T_MAX=16)
        } k;
        float sm[4][32][T_MAX];               //  4 KB or 8 KB epilogue reduction
    };
    __shared__ alignas(16) ShMem32 sh;

    float tot[2][N_TILES][4];
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            tot[rn][nt][0] = tot[rn][nt][1] = tot[rn][nt][2] = tot[rn][nt][3] = 0.0f;
        }
    }

    if (n_k > 0) {
        if (T < T_MAX) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                #pragma unroll
                for (int p = 0; p < 2 * N_TILES; ++p) {
                    const int idx = tid + p * 128;
                    const int xr  = idx >> 5;
                    if (xr >= T) {
                        const int c16 = idx & 31;
                        *reinterpret_cast<uint4*>(&sh.k.x[s][xr][c16 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }

        auto issue_tile = [&](int stage, int k0) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx    = tid + p * 128;
                const int wr     = idx >> 4;
                const int c16    = idx & 15;
                const int swz_wc = (c16 ^ (wr & 7)) * 16;
                fp8_cp_async_cg_16_l2_256b(
                    &sh.k.w[stage][wr][swz_wc],
                    W_fp8 + static_cast<size_t>(row_base + wr) * K + k0 + c16 * 16);
            }
            #pragma unroll
            for (int p = 0; p < 2 * N_TILES; ++p) {
                const int idx = tid + p * 128;
                const int xr  = idx >> 5;
                if (xr < T) {
                    const int c16    = idx & 31;
                    const int swz_xc = (c16 ^ (xr & 7)) * 8;
                    fp8_cp_async_cg_16_l2_256b(
                        &sh.k.x[stage][xr][swz_xc],
                        X_bf16 + static_cast<size_t>(xr) * K + k0 + c16 * 8);
                }
            }
            fp8_cp_async_commit();
        };

        issue_tile(0, 0);
        fp8_cp_async_wait<0>();
        __syncthreads();

        int cur_stage = 0;
        for (int ki = 0; ki < n_k; ++ki) {
            const int nxt_stage = cur_stage ^ 1;
            if (ki + 1 < n_k) {
                issue_tile(nxt_stage, (ki + 1) * 256);
            }

            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const int kc    = wk + ks;
                const int sc_w  = ((kc >> 4) ^ g) * 16;
                const int c16_x = kc >> 3;
                const int sc_x0 = (c16_x ^ g) * 8;
                const int sc_x1 = ((c16_x + 1) ^ g) * 8;

                uint32_t b0[N_TILES], b1[N_TILES];
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    b0[nt] = fp8_bf16x2_to_f16x2_clamped_u32(
                        *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][nt * 8 + g][sc_x0 + t * 2]));
                    b1[nt] = fp8_bf16x2_to_f16x2_clamped_u32(
                        *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][nt * 8 + g][sc_x1 + t * 2]));
                }

                #pragma unroll
                for (int rn = 0; rn < 2; ++rn) {
                    const int r0 = rn * 16 + g;
                    const uint16_t p0 = *reinterpret_cast<const uint16_t*>(&sh.k.w[cur_stage][r0][sc_w + t * 2]);
                    const uint16_t p1 = *reinterpret_cast<const uint16_t*>(&sh.k.w[cur_stage][r0 + 8][sc_w + t * 2]);
                    const uint16_t p2 = *reinterpret_cast<const uint16_t*>(&sh.k.w[cur_stage][r0][sc_w + 8 + t * 2]);
                    const uint16_t p3 = *reinterpret_cast<const uint16_t*>(&sh.k.w[cur_stage][r0 + 8][sc_w + 8 + t * 2]);
                    const uint32_t a0 = fp8_e4m3x2_to_f16x2_u32(p0);
                    const uint32_t a1 = fp8_e4m3x2_to_f16x2_u32(p1);
                    const uint32_t a2 = fp8_e4m3x2_to_f16x2_u32(p2);
                    const uint32_t a3 = fp8_e4m3x2_to_f16x2_u32(p3);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(tot[rn][nt][0]), "+f"(tot[rn][nt][1]), "+f"(tot[rn][nt][2]), "+f"(tot[rn][nt][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[nt]), "r"(b1[nt])
                        );
                    }
                }
            }

            if (ki + 1 < n_k) {
                fp8_cp_async_wait<0>();
                __syncthreads();
                cur_stage = nxt_stage;
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        const int r0 = rn * 16 + g;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            sh.sm[warp][r0][nt * 8 + t * 2 + 0]     = tot[rn][nt][0];
            sh.sm[warp][r0][nt * 8 + t * 2 + 1]     = tot[rn][nt][1];
            sh.sm[warp][r0 + 8][nt * 8 + t * 2 + 0] = tot[rn][nt][2];
            sh.sm[warp][r0 + 8][nt * 8 + t * 2 + 1] = tot[rn][nt][3];
        }
    }
    __syncthreads();

    const int rr0 = tid & 15;
    const int tk0 = tid >> 4;
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        const int rr = rn * 16 + rr0;
        const float sc = __ldg(W_sc + row_base + rr);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk = nt * 8 + tk0;
            if (tk < T) {
                float sum = ((sh.sm[0][rr][tk] + sh.sm[1][rr][tk]) + (sh.sm[2][rr][tk] + sh.sm[3][rr][tk])) * sc;
                const size_t out_idx = static_cast<size_t>(tk) * N + row_base + rr;
                if (residual != nullptr) sum += __bfloat162float(residual[out_idx]);
                Y_bf16[out_idx] = __float2bfloat16(sum);
            }
        }
    }
}

// ============================================================================
// Wave P3 Blackwell sm_120a Helpers & K-Permuted `A=X[16,K] x B=W[BN,K]` Decode Kernels
//   - 0B register spills across all instantiations (`ptxas -v` verified)
//   - 100% CUDA Graph safe (zero host sync, self-resetting turnstile on HC-Down)
//   - `L2::evict_first` + `L2::256B` on cold weight streams (preserves L2-hot X and GDN state!)
// ============================================================================
__device__ __forceinline__ void fp8_p3_cp_async_cg_16_stream(
    void* smem_dst, const void* gmem_src, uint64_t l2_pol
) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "l"(l2_pol));
#else
    (void)l2_pol;
    fp8_cp_async_cg_16_l2_256b(smem_dst, gmem_src);
#endif
}

__device__ __forceinline__ uint4 fp8_p3_ldg_evict_256b_u4(const void* ptr, uint64_t l2_pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L2::256B.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(l2_pol));
    return v;
#else
    (void)l2_pol;
    return fp8_ldg_l2_256b_u4(ptr);
#endif
}

__device__ __forceinline__ float fp8_p3_ldcg_f32_evict(const float* ptr, uint64_t l2_pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v;
    asm volatile("ld.global.cg.L2::cache_hint.f32 %0, [%1], %2;\n" : "=f"(v) : "l"(ptr), "l"(l2_pol));
    return v;
#else
    (void)l2_pol;
    return __ldcg(ptr);
#endif
}

__device__ __forceinline__ void fp8_p3_stg_cg_f32(float* ptr, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(ptr), "f"(v) : "memory");
#else
    *ptr = v;
#endif
}

template <int T_MAX>
__device__ __forceinline__ void fp8_p3_cvt_x_pair(
    bool valid_x0, bool valid_x1,
    const uint4& x0_lo, const uint4& x0_hi,
    const uint4& x1_lo, const uint4& x1_hi,
    uint32_t (&ax0)[4], uint32_t (&ax1)[4], uint32_t (&ax2)[4], uint32_t (&ax3)[4]
) {
    if (valid_x0) {
        ax0[0] = fp8_bf16x2_to_f16x2_clamped_u32(x0_lo.x); ax2[0] = fp8_bf16x2_to_f16x2_clamped_u32(x0_lo.y);
        ax0[1] = fp8_bf16x2_to_f16x2_clamped_u32(x0_lo.z); ax2[1] = fp8_bf16x2_to_f16x2_clamped_u32(x0_lo.w);
        ax0[2] = fp8_bf16x2_to_f16x2_clamped_u32(x0_hi.x); ax2[2] = fp8_bf16x2_to_f16x2_clamped_u32(x0_hi.y);
        ax0[3] = fp8_bf16x2_to_f16x2_clamped_u32(x0_hi.z); ax2[3] = fp8_bf16x2_to_f16x2_clamped_u32(x0_hi.w);
    } else {
        ax0[0] = ax0[1] = ax0[2] = ax0[3] = 0u;
        ax2[0] = ax2[1] = ax2[2] = ax2[3] = 0u;
    }
    if constexpr (T_MAX > 8) {
        if (valid_x1) {
            ax1[0] = fp8_bf16x2_to_f16x2_clamped_u32(x1_lo.x); ax3[0] = fp8_bf16x2_to_f16x2_clamped_u32(x1_lo.y);
            ax1[1] = fp8_bf16x2_to_f16x2_clamped_u32(x1_lo.z); ax3[1] = fp8_bf16x2_to_f16x2_clamped_u32(x1_lo.w);
            ax1[2] = fp8_bf16x2_to_f16x2_clamped_u32(x1_hi.x); ax3[2] = fp8_bf16x2_to_f16x2_clamped_u32(x1_hi.y);
            ax1[3] = fp8_bf16x2_to_f16x2_clamped_u32(x1_hi.z); ax3[3] = fp8_bf16x2_to_f16x2_clamped_u32(x1_hi.w);
        } else {
            ax1[0] = ax1[1] = ax1[2] = ax1[3] = 0u;
            ax3[0] = ax3[1] = ax3[2] = ax3[3] = 0u;
        }
    } else {
        ax1[0] = ax1[1] = ax1[2] = ax1[3] = 0u;
        ax3[0] = ax3[1] = ax3[2] = ax3[3] = 0u;
    }
}

__device__ __forceinline__ void fp8_p3_mma_k64_f16(
    float (&acc)[4], const uint4& wv,
    const uint32_t (&ax0)[4], const uint32_t (&ax1)[4],
    const uint32_t (&ax2)[4], const uint32_t (&ax3)[4]
) {
    const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const uint32_t b0 = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[ks] & 0xFFFFu));
        const uint32_t b1 = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[ks] >> 16));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(ax0[ks]), "r"(ax1[ks]), "r"(ax2[ks]), "r"(ax3[ks]), "r"(b0), "r"(b1)
        );
    }
}

// Wave P3A: Zero-K-Barrier Zero-SplitK Register-Direct `A=X[16,K] x B=W[8,K]` FP8 Decode Kernel
//   - N_WARPS = 2: large N (8192/12288 -> 1024/1536 CTAs, 95-99% HBM3 practical roof!)
//   - N_WARPS = 4: short K (`shared_down [2048,512]` -> 256 CTAs, 0 Split-K!)
//   - N_WARPS = 16: small N (`shared_gate_up`/`qsa_kv [1024,2048]` -> 128 CTAs, ZERO turnstile!)
template <int N_WARPS, int T_MAX>
__global__ __launch_bounds__(
    N_WARPS * 32,
    (N_WARPS == 2)  ? ((T_MAX <= 8) ? 8 : 6) :
    (N_WARPS == 4)  ? ((T_MAX <= 8) ? 6 : 4) :
    (N_WARPS == 8)  ? 3 :
                      ((T_MAX <= 8) ? 2 : 1)
)
void fp8_e4m3_tc_decode_regdir_bn8_p3_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t*       __restrict__ W_fp8,
    const float*         __restrict__ W_sc,
    __nv_bfloat16*       __restrict__ Y_bf16,
    int T, int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    const int row_base = blockIdx.x * 8;
    if (row_base >= N) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t* W_row = W_fp8 + static_cast<size_t>(row_base + g) * K + t * 16;
    const bool valid_x0 = (g < T);
    const bool valid_x1 = (T_MAX > 8) && ((g + 8) < T);
    const __nv_bfloat16* X_row0 = X_bf16 + static_cast<size_t>(valid_x0 ? g : 0) * K + t * 16;
    const __nv_bfloat16* X_row1 = X_bf16 + static_cast<size_t>(valid_x1 ? (g + 8) : 0) * K + t * 16;

    const int k_beg = warp * 64;
    constexpr int K_STEP = N_WARPS * 64;

    if (k_beg < K) {
        if constexpr (T_MAX <= 8) {
            // Software-pipelined W + X (0B spills @ <=64 regs, hides both HBM W and L1/L2 X latency!)
            uint4 w_cur = fp8_p3_ldg_evict_256b_u4(W_row + k_beg, l2_pol);
            uint4 x0l_c = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + k_beg))     : make_uint4(0u, 0u, 0u, 0u);
            uint4 x0h_c = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + k_beg + 8)) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (int k = k_beg; k < K; k += K_STEP) {
                const int kn = k + K_STEP;
                uint4 w_nxt, x0l_n, x0h_n;
                if (kn < K) {
                    w_nxt = fp8_p3_ldg_evict_256b_u4(W_row + kn, l2_pol);
                    x0l_n = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + kn))     : z4;
                    x0h_n = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + kn + 8)) : z4;
                }
                uint32_t ax0[4], ax1[4], ax2[4], ax3[4];
                fp8_p3_cvt_x_pair<8>(valid_x0, false, x0l_c, x0h_c, z4, z4, ax0, ax1, ax2, ax3);
                fp8_p3_mma_k64_f16(acc, w_cur, ax0, ax1, ax2, ax3);
                if (kn < K) {
                    w_cur = w_nxt; x0l_c = x0l_n; x0h_c = x0h_n;
                }
            }
        } else {
            // T_MAX=16: pipeline W + X for N_WARPS >= 4 (0B spills with tuned launch_bounds), W-only for N_WARPS==2 (high occ)
            if constexpr (N_WARPS >= 4) {
                uint4 w_cur = fp8_p3_ldg_evict_256b_u4(W_row + k_beg, l2_pol);
                uint4 x0l_c = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + k_beg))     : make_uint4(0u, 0u, 0u, 0u);
                uint4 x0h_c = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + k_beg + 8)) : make_uint4(0u, 0u, 0u, 0u);
                uint4 x1l_c = valid_x1 ? __ldg(reinterpret_cast<const uint4*>(X_row1 + k_beg))     : make_uint4(0u, 0u, 0u, 0u);
                uint4 x1h_c = valid_x1 ? __ldg(reinterpret_cast<const uint4*>(X_row1 + k_beg + 8)) : make_uint4(0u, 0u, 0u, 0u);
                for (int k = k_beg; k < K; k += K_STEP) {
                    const int kn = k + K_STEP;
                    uint4 w_nxt, x0l_n, x0h_n, x1l_n, x1h_n;
                    if (kn < K) {
                        w_nxt = fp8_p3_ldg_evict_256b_u4(W_row + kn, l2_pol);
                        x0l_n = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + kn))     : make_uint4(0u, 0u, 0u, 0u);
                        x0h_n = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + kn + 8)) : make_uint4(0u, 0u, 0u, 0u);
                        x1l_n = valid_x1 ? __ldg(reinterpret_cast<const uint4*>(X_row1 + kn))     : make_uint4(0u, 0u, 0u, 0u);
                        x1h_n = valid_x1 ? __ldg(reinterpret_cast<const uint4*>(X_row1 + kn + 8)) : make_uint4(0u, 0u, 0u, 0u);
                    }
                    uint32_t ax0[4], ax1[4], ax2[4], ax3[4];
                    fp8_p3_cvt_x_pair<16>(valid_x0, valid_x1, x0l_c, x0h_c, x1l_c, x1h_c, ax0, ax1, ax2, ax3);
                    fp8_p3_mma_k64_f16(acc, w_cur, ax0, ax1, ax2, ax3);
                    if (kn < K) {
                        w_cur = w_nxt; x0l_c = x0l_n; x0h_c = x0h_n; x1l_c = x1l_n; x1h_c = x1h_n;
                    }
                }
            } else {
                uint4 w_cur = fp8_p3_ldg_evict_256b_u4(W_row + k_beg, l2_pol);
                for (int k = k_beg; k < K; k += K_STEP) {
                    const int kn = k + K_STEP;
                    uint4 w_nxt;
                    if (kn < K) w_nxt = fp8_p3_ldg_evict_256b_u4(W_row + kn, l2_pol);
                    const uint4 x0l_c = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + k))     : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 x0h_c = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + k + 8)) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 x1l_c = valid_x1 ? __ldg(reinterpret_cast<const uint4*>(X_row1 + k))     : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 x1h_c = valid_x1 ? __ldg(reinterpret_cast<const uint4*>(X_row1 + k + 8)) : make_uint4(0u, 0u, 0u, 0u);
                    uint32_t ax0[4], ax1[4], ax2[4], ax3[4];
                    fp8_p3_cvt_x_pair<16>(valid_x0, valid_x1, x0l_c, x0h_c, x1l_c, x1h_c, ax0, ax1, ax2, ax3);
                    fp8_p3_mma_k64_f16(acc, w_cur, ax0, ax1, ax2, ax3);
                    if (kn < K) w_cur = w_nxt;
                }
            }
        }
    }

    __shared__ alignas(16) float sm[N_WARPS][T_MAX][8];
    sm[warp][g][t * 2 + 0] = acc[0];
    sm[warp][g][t * 2 + 1] = acc[1];
    if constexpr (T_MAX > 8) {
        sm[warp][g + 8][t * 2 + 0] = acc[2];
        sm[warp][g + 8][t * 2 + 1] = acc[3];
    }
    __syncthreads();

    constexpr int EP_PAIRS = T_MAX * 4;
    if (tid < EP_PAIRS) {
        const int tk = tid >> 2;
        const int c2 = (tid & 3) * 2;
        if (tk < T) {
            float s0 = sm[0][tk][c2], s1 = sm[0][tk][c2 + 1];
            #pragma unroll
            for (int w = 1; w < N_WARPS; ++w) {
                s0 += sm[w][tk][c2];
                s1 += sm[w][tk][c2 + 1];
            }
            const float2 sc = __ldg(reinterpret_cast<const float2*>(W_sc + row_base + c2));
            float v0 = s0 * sc.x, v1 = s1 * sc.y;
            const size_t oidx = static_cast<size_t>(tk) * N + row_base + c2;
            if (residual != nullptr) {
                const float2 r = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + oidx));
                v0 += r.x; v1 += r.y;
            }
            *reinterpret_cast<__nv_bfloat162*>(Y_bf16 + oidx) = __floats2bfloat162_rn(v0, v1);
        }
    }
}

// Wave P3B: 3-Stage `cp.async` `A=X[16,K] x B=W[16,K]` Decode Kernel (for `o_proj`/`gdn_out` [2048,4096]!)
//   - Single MMA covers all T<=16 (eliminates +2.3us T=12..16 cliff -> 1.34-1.35x speedup!)
//   - `L2::evict_first` on W + 0-bank-conflict `LDS.128` for both W and X + vectorized `bf16x2` epilogue!
template <int T_MAX>
__global__ __launch_bounds__(128, (T_MAX <= 8) ? 4 : 3)
void fp8_e4m3_tc_decode_cpasync_bn16_p3_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t*       __restrict__ W_fp8,
    const float*         __restrict__ W_sc,
    __nv_bfloat16*       __restrict__ Y_bf16,
    int T, int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    const int row_base = blockIdx.x * 16;
    if (row_base >= N) return;
    const int n_k  = K >> 8;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    union alignas(16) ShMem {
        struct {
            uint8_t       w[3][16][256];     // 12 KB
            __nv_bfloat16 x[3][T_MAX][256];  // 12 KB (T8) or 24 KB (T16)
        } k;
        float sm[4][2][T_MAX][8];            //  2 KB or 4 KB
    };
    __shared__ alignas(16) ShMem sh;

    constexpr int X_PASSES = (T_MAX * 32) / 128;
    auto issue_tile = [&](int stage, int k0) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int wr  = idx >> 4;
            const int c16 = idx & 15;
            fp8_p3_cp_async_cg_16_stream(
                &sh.k.w[stage][wr][(c16 ^ (wr & 7)) * 16],
                W_fp8 + static_cast<size_t>(row_base + wr) * K + k0 + c16 * 16,
                l2_pol);
        }
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            const int idx = tid + p * 128;
            const int xr  = idx >> 5;
            if (xr < T) {
                const int c8 = idx & 31;
                fp8_cp_async_cg_16_l2_256b(
                    &sh.k.x[stage][xr][(c8 ^ (xr & 7)) * 8],
                    X_bf16 + static_cast<size_t>(xr) * K + k0 + c8 * 8);
            }
        }
        fp8_cp_async_commit();
    };

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const bool valid_x0 = (g < T);
    const bool valid_x1 = (T_MAX > 8) && ((g + 8) < T);
    const int swz_w  = ((warp * 4 + t) ^ g) * 16;
    const int c8_x0  = warp * 8 + t * 2;
    const int swz_x0 = (c8_x0 ^ g) * 8;
    const int swz_x1 = ((c8_x0 + 1) ^ g) * 8;

    if (n_k > 0) {
        issue_tile(0, 0);
        if (n_k > 1) {
            issue_tile(1, 256);
            fp8_cp_async_wait<1>();
        } else {
            fp8_cp_async_wait<0>();
        }
        __syncthreads();

        int cur = 0, pf = 2;
        for (int ki = 0; ki < n_k; ++ki) {
            if (ki + 2 < n_k) issue_tile(pf, (ki + 2) * 256);
            const uint4 x0_lo = valid_x0 ? *reinterpret_cast<const uint4*>(&sh.k.x[cur][g][swz_x0]) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x0_hi = valid_x0 ? *reinterpret_cast<const uint4*>(&sh.k.x[cur][g][swz_x1]) : make_uint4(0u, 0u, 0u, 0u);
            uint4 x1_lo = make_uint4(0u, 0u, 0u, 0u), x1_hi = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (T_MAX > 8) {
                if (valid_x1) {
                    x1_lo = *reinterpret_cast<const uint4*>(&sh.k.x[cur][g + 8][swz_x0]);
                    x1_hi = *reinterpret_cast<const uint4*>(&sh.k.x[cur][g + 8][swz_x1]);
                }
            }
            uint32_t ax0[4], ax1[4], ax2[4], ax3[4];
            fp8_p3_cvt_x_pair<T_MAX>(valid_x0, valid_x1, x0_lo, x0_hi, x1_lo, x1_hi, ax0, ax1, ax2, ax3);
            #pragma unroll
            for (int bn = 0; bn < 2; ++bn) {
                const uint4 wv = *reinterpret_cast<const uint4*>(&sh.k.w[cur][bn * 8 + g][swz_w]);
                fp8_p3_mma_k64_f16(acc[bn], wv, ax0, ax1, ax2, ax3);
            }
            if (ki + 1 < n_k) {
                if (ki + 2 < n_k) fp8_cp_async_wait<1>();
                else              fp8_cp_async_wait<0>();
                cur = (cur == 2) ? 0 : (cur + 1);
                pf  = (pf  == 2) ? 0 : (pf  + 1);
                __syncthreads();
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int bn = 0; bn < 2; ++bn) {
        sh.sm[warp][bn][g][t * 2 + 0] = acc[bn][0];
        sh.sm[warp][bn][g][t * 2 + 1] = acc[bn][1];
        if constexpr (T_MAX > 8) {
            sh.sm[warp][bn][g + 8][t * 2 + 0] = acc[bn][2];
            sh.sm[warp][bn][g + 8][t * 2 + 1] = acc[bn][3];
        }
    }
    __syncthreads();

    constexpr int EP_PAIRS = T_MAX * 8;
    if (tid < EP_PAIRS) {
        const int tk = tid >> 3;
        const int bn = (tid >> 2) & 1;
        const int c2 = (tid & 3) * 2;
        if (tk < T) {
            const float s0 = (sh.sm[0][bn][tk][c2]     + sh.sm[1][bn][tk][c2])
                           + (sh.sm[2][bn][tk][c2]     + sh.sm[3][bn][tk][c2]);
            const float s1 = (sh.sm[0][bn][tk][c2 + 1] + sh.sm[1][bn][tk][c2 + 1])
                           + (sh.sm[2][bn][tk][c2 + 1] + sh.sm[3][bn][tk][c2 + 1]);
            const int c = row_base + bn * 8 + c2;
            const float2 sc = __ldg(reinterpret_cast<const float2*>(W_sc + c));
            float v0 = s0 * sc.x, v1 = s1 * sc.y;
            const size_t oidx = static_cast<size_t>(tk) * N + c;
            if (residual != nullptr) {
                const float2 r = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + oidx));
                v0 += r.x; v1 += r.y;
            }
            *reinterpret_cast<__nv_bfloat162*>(Y_bf16 + oidx) = __floats2bfloat162_rn(v0, v1);
        }
    }
}

// Generic K % 64 == 0 FP16/BF16-act x FP8 TC fallback (handles non-pow2 Flash-Next K=640 cleanly!)
template <int T_MAX = 8, bool FP16_MMA = true>
__global__ __launch_bounds__(128, 4)
void fp8_e4m3_tc_decode_k64_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t*       __restrict__ W_fp8,
    const float*         __restrict__ W_sc,
    __nv_bfloat16*       __restrict__ Y_bf16,
    int T, int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    constexpr int N_TILES = T_MAX / 8;
    const int row_base = blockIdx.x * 16;
    if (row_base >= N) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    // Padded row strides (80B = 20 banks, 144B = 36 banks -> 0-way SMEM bank conflicts!)
    __shared__ alignas(16) uint8_t       sh_w[16][80];
    __shared__ alignas(16) __nv_bfloat16 sh_x[T_MAX][72];
    __shared__ alignas(16) float         sh_sm[4][16][T_MAX];

    float tot[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) tot[nt][0] = tot[nt][1] = tot[nt][2] = tot[nt][3] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 64) {
        if (tid < 64) {
            const int wr = tid >> 2, wc = (tid & 3) * 16;
            *reinterpret_cast<uint4*>(&sh_w[wr][wc]) =
                *reinterpret_cast<const uint4*>(W_fp8 + static_cast<size_t>(row_base + wr) * K + k0 + wc);
        }
        if (tid < T_MAX * 8) {
            const int xr = tid >> 3, xc = (tid & 7) * 8;
            if (xr < T) {
                uint4 raw = *reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(xr) * K + k0 + xc);
                if constexpr (FP16_MMA) {
                    raw.x = fp8_bf16x2_to_f16x2_clamped_u32(raw.x);
                    raw.y = fp8_bf16x2_to_f16x2_clamped_u32(raw.y);
                    raw.z = fp8_bf16x2_to_f16x2_clamped_u32(raw.z);
                    raw.w = fp8_bf16x2_to_f16x2_clamped_u32(raw.w);
                }
                *reinterpret_cast<uint4*>(&sh_x[xr][xc]) = raw;
            } else {
                *reinterpret_cast<uint4*>(&sh_x[xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int kc = warp * 16;
        const uint16_t p0 = *reinterpret_cast<const uint16_t*>(&sh_w[g][kc + t * 2]);
        const uint16_t p1 = *reinterpret_cast<const uint16_t*>(&sh_w[g + 8][kc + t * 2]);
        const uint16_t p2 = *reinterpret_cast<const uint16_t*>(&sh_w[g][kc + 8 + t * 2]);
        const uint16_t p3 = *reinterpret_cast<const uint16_t*>(&sh_w[g + 8][kc + 8 + t * 2]);
        if constexpr (FP16_MMA) {
            const uint32_t a0 = fp8_e4m3x2_to_f16x2_u32(p0);
            const uint32_t a1 = fp8_e4m3x2_to_f16x2_u32(p1);
            const uint32_t a2 = fp8_e4m3x2_to_f16x2_u32(p2);
            const uint32_t a3 = fp8_e4m3x2_to_f16x2_u32(p3);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[nt * 8 + g][kc + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[nt * 8 + g][kc + 8 + t * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(tot[nt][0]), "+f"(tot[nt][1]), "+f"(tot[nt][2]), "+f"(tot[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        } else {
            const uint32_t a0 = fp8_e4m3x2_to_bf16x2_u32(p0);
            const uint32_t a1 = fp8_e4m3x2_to_bf16x2_u32(p1);
            const uint32_t a2 = fp8_e4m3x2_to_bf16x2_u32(p2);
            const uint32_t a3 = fp8_e4m3x2_to_bf16x2_u32(p3);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[nt * 8 + g][kc + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[nt * 8 + g][kc + 8 + t * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(tot[nt][0]), "+f"(tot[nt][1]), "+f"(tot[nt][2]), "+f"(tot[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        sh_sm[warp][g][nt * 8 + t * 2 + 0]     = tot[nt][0];
        sh_sm[warp][g][nt * 8 + t * 2 + 1]     = tot[nt][1];
        sh_sm[warp][g + 8][nt * 8 + t * 2 + 0] = tot[nt][2];
        sh_sm[warp][g + 8][nt * 8 + t * 2 + 1] = tot[nt][3];
    }
    __syncthreads();

    const int rr  = tid & 15;
    const int tk0 = tid >> 4;
    const float sc = __ldg(W_sc + row_base + rr);
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int tk = nt * 8 + tk0;
        if (tk < T) {
            float sum = ((sh_sm[0][rr][tk] + sh_sm[1][rr][tk]) + (sh_sm[2][rr][tk] + sh_sm[3][rr][tk])) * sc;
            const size_t out_idx = static_cast<size_t>(tk) * N + row_base + rr;
            if (residual != nullptr) sum += __bfloat162float(residual[out_idx]);
            Y_bf16[out_idx] = __float2bfloat16(sum);
        }
    }
}

__global__ void fp8_splitk_reduce_scale_vec4_kernel(
    const float*         __restrict__ Y_part,
    const float*         __restrict__ W_sc,
    __nv_bfloat16*       __restrict__ Y,
    int SK, int T, int N,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    const int n4   = N >> 2;
    const int tot4 = T * n4;
    const int i4   = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= tot4) return;
    const int col4 = (i4 % n4) << 2;
    const float4 sc4 = *reinterpret_cast<const float4*>(W_sc + col4);
    const float4* p4 = reinterpret_cast<const float4*>(Y_part);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < SK; ++s) {
        const float4 v = p4[static_cast<size_t>(s) * tot4 + i4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    acc.x *= sc4.x; acc.y *= sc4.y; acc.z *= sc4.z; acc.w *= sc4.w;
    if (residual != nullptr) {
        const uint2 rraw = reinterpret_cast<const uint2*>(residual)[i4];
        const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rraw.x));
        const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rraw.y));
        acc.x += r0.x; acc.y += r0.y; acc.z += r1.x; acc.w += r1.y;
    }
    const __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y);
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&o0);
    u.y = *reinterpret_cast<const uint32_t*>(&o1);
    reinterpret_cast<uint2*>(Y)[i4] = u;
}

// ============================================================================
// 2A) Per-Token Dynamic BF16 -> FP8-E4M3 Quantizer (`fp8_quantize_bf16_pertok_kernel`)
//     - Single global read pass for K <= 4096 (8 KB SMEM -> 12 CTAs/SM, < 5 us at T=512!)
//     - 2-pass L2-hot fallback for K > 4096
// ============================================================================
__global__ __launch_bounds__(256, 4)
void fp8_quantize_bf16_pertok_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [T, K] BF16
    uint8_t*             __restrict__ X_fp8,  // [T, K] E4M3FN
    float*               __restrict__ X_sc,   // [T] FP32
    int T, int K,
    float inv_max_val = (1.0f / 448.0f)
) {
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid  = threadIdx.x; // 256 threads
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* x_row = X_bf16 + static_cast<size_t>(tok) * K;
    uint8_t*             q_row = X_fp8  + static_cast<size_t>(tok) * K;

    __shared__ alignas(16) __nv_bfloat16 sh_x[4096]; // 8 KB SMEM
    __shared__ float sh_red[8];

    float amax = 0.0f;
    if (K <= 4096) {
        for (int k = tid * 8; k < K; k += 256 * 8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(x_row + k);
            *reinterpret_cast<uint4*>(&sh_x[k]) = raw;
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(bv[p]);
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    } else {
        for (int k = tid * 8; k < K; k += 256 * 8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(x_row + k);
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(bv[p]);
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    if (lane == 0) sh_red[warp] = amax;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sh_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (tid == 0) {
            const float sc = fmaxf(v * inv_max_val, 1e-12f);
            X_sc[tok] = sc;
            sh_red[0] = 1.0f / sc;
        }
    }
    __syncthreads();
    const float inv_sc = sh_red[0];

    if (K <= 4096) {
        for (int k = tid * 8; k < K; k += 256 * 8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(&sh_x[k]);
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(bv[0]);
            const float2 f1 = __bfloat1622float2(bv[1]);
            const float2 f2 = __bfloat1622float2(bv[2]);
            const float2 f3 = __bfloat1622float2(bv[3]);
            uint2 out;
            out.x = fp8_f32x4_to_e4m3x4_u32(f0.x * inv_sc, f0.y * inv_sc, f1.x * inv_sc, f1.y * inv_sc);
            out.y = fp8_f32x4_to_e4m3x4_u32(f2.x * inv_sc, f2.y * inv_sc, f3.x * inv_sc, f3.y * inv_sc);
            *reinterpret_cast<uint2*>(q_row + k) = out;
        }
    } else {
        for (int k = tid * 8; k < K; k += 256 * 8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(x_row + k);
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(bv[0]);
            const float2 f1 = __bfloat1622float2(bv[1]);
            const float2 f2 = __bfloat1622float2(bv[2]);
            const float2 f3 = __bfloat1622float2(bv[3]);
            uint2 out;
            out.x = fp8_f32x4_to_e4m3x4_u32(f0.x * inv_sc, f0.y * inv_sc, f1.x * inv_sc, f1.y * inv_sc);
            out.y = fp8_f32x4_to_e4m3x4_u32(f2.x * inv_sc, f2.y * inv_sc, f3.x * inv_sc, f3.y * inv_sc);
            *reinterpret_cast<uint2*>(q_row + k) = out;
        }
    }
}

// ============================================================================
// 2A-1) Wave H2A: Fast Warp-Per-Token Register-Only BF16 -> FP8-E4M3 Quantizer
//       - 0B SMEM, 0 `__syncthreads()`, 1 global read pass, 0B register spills!
//       - Stores packed BF16 `uint4 raw_buf[MAX_PASSES]` (32 regs @ K=2048 vs 64 for FP32!)
//       - Default 4 tokens/CTA (128 threads -> 512 CTAs @ T=2048 = 3.01 CTAs/SM, 0 wave tail!)
//       - 0-ULP bit-exact with `fp8_quantize_bf16_pertok_kernel`!
// ============================================================================
template <int MAX_PASSES, int WARPS_PER_CTA = 4>
__global__ __launch_bounds__(WARPS_PER_CTA * 32, (WARPS_PER_CTA <= 4) ? 6 : 4)
void fp8_quantize_bf16_pertok_warp_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [T, K] BF16
    uint8_t*             __restrict__ X_fp8,  // [T, K] E4M3FN
    float*               __restrict__ X_sc,   // [T] FP32
    int T, int K,
    float inv_max_val = (1.0f / 448.0f)
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok  = blockIdx.x * WARPS_PER_CTA + warp;
    if (tok >= T) return;

    const __nv_bfloat16* x_row = X_bf16 + static_cast<size_t>(tok) * K;
    uint8_t*             q_row = X_fp8  + static_cast<size_t>(tok) * K;

    uint4 raw_buf[MAX_PASSES];
    float amax = 0.0f;

    #pragma unroll
    for (int p = 0; p < MAX_PASSES; ++p) {
        const int col = p * 256 + lane * 8;
        if (col < K) {
            const uint4 raw = *reinterpret_cast<const uint4*>(x_row + col);
            raw_buf[p] = raw;
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(bv[q]);
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc     = fmaxf(amax * inv_max_val, 1e-12f);
    const float inv_sc = 1.0f / sc;
    if (lane == 0) X_sc[tok] = sc;

    #pragma unroll
    for (int p = 0; p < MAX_PASSES; ++p) {
        const int col = p * 256 + lane * 8;
        if (col < K) {
            const uint4 raw = raw_buf[p];
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(bv[0]);
            const float2 f1 = __bfloat1622float2(bv[1]);
            const float2 f2 = __bfloat1622float2(bv[2]);
            const float2 f3 = __bfloat1622float2(bv[3]);
            uint2 out;
            out.x = fp8_f32x4_to_e4m3x4_u32(f0.x * inv_sc, f0.y * inv_sc, f1.x * inv_sc, f1.y * inv_sc);
            out.y = fp8_f32x4_to_e4m3x4_u32(f2.x * inv_sc, f2.y * inv_sc, f3.x * inv_sc, f3.y * inv_sc);
            *reinterpret_cast<uint2*>(q_row + col) = out;
        }
    }
}

inline void launch_fp8_quantize_bf16_pertok(
    const __nv_bfloat16* X_bf16,
    uint8_t*             X_fp8,
    float*               X_sc,
    int T, int K,
    float inv_max_val = (1.0f / 448.0f),
    cudaStream_t st   = nullptr,
    int force_warp    = -1 // -1: env default (`OPTC_FP8_QUANT_WARP`), 0: CTA-per-tok, 1: warp-per-tok
) {
    if (T <= 0 || K <= 0) return;
    const bool use_warp = ((force_warp < 0) ? optc_fp8_quant_warp() : (force_warp != 0))
                       && (T >= 256) && (K <= 2048) && ((K & 7) == 0);
    if (use_warp) {
        const int blocks = (T + 3) / 4;
        if (K <= 256) {
            fp8_quantize_bf16_pertok_warp_kernel<1, 4><<<blocks, 128, 0, st>>>(X_bf16, X_fp8, X_sc, T, K, inv_max_val);
        } else if (K <= 512) {
            fp8_quantize_bf16_pertok_warp_kernel<2, 4><<<blocks, 128, 0, st>>>(X_bf16, X_fp8, X_sc, T, K, inv_max_val);
        } else if (K <= 1024) {
            fp8_quantize_bf16_pertok_warp_kernel<4, 4><<<blocks, 128, 0, st>>>(X_bf16, X_fp8, X_sc, T, K, inv_max_val);
        } else {
            fp8_quantize_bf16_pertok_warp_kernel<8, 4><<<blocks, 128, 0, st>>>(X_bf16, X_fp8, X_sc, T, K, inv_max_val);
        }
    } else {
        fp8_quantize_bf16_pertok_kernel<<<T, 256, 0, st>>>(X_bf16, X_fp8, X_sc, T, K, inv_max_val);
    }
}

// ============================================================================
// 2A-2) Wave H1 Item #5c: Fused SwiGLU -> Per-Token FP8-E4M3 Quantizer (40L Shared Expert!)
//       - Computes `silu(gate) * up` AND per-token FP8 quantization in ONE pass!
//       - Eliminates `swiglu_bf16_kernel` + BF16 intermediate write/read + `fp8_quantize_bf16_pertok_kernel`!
//       - Fast warp-per-token register-only path for `inter <= 1024 && (inter % 8) == 0`
//         (0B SMEM, 0 `__syncthreads()`, 8 tokens/CTA -> 512 CTAs @ T=4096, 0B spills!)
//       - General CTA-per-token SMEM fallback for `inter > 1024` or arbitrary `inter`.
// ============================================================================
template <int MAX_PASSES>
__global__ __launch_bounds__(256, 4)
void swiglu_to_fp8_pertok_warp_kernel(
    const __nv_bfloat16* __restrict__ gate_up_bf16, // [T, 2 * inter] BF16 (first half=gate, second half=up)
    uint8_t*             __restrict__ x_fp8,        // [T, inter] E4M3FN
    float*               __restrict__ x_sc,         // [T] FP32
    int T, int inter, float inv_max_val
) {
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31
    const int tok  = blockIdx.x * 8 + warp;
    if (tok >= T) return;

    const __nv_bfloat16* g_row = gate_up_bf16 + static_cast<size_t>(tok) * static_cast<size_t>(2 * inter);
    const __nv_bfloat16* u_row = g_row + inter;
    uint8_t*             q_row = x_fp8 + static_cast<size_t>(tok) * static_cast<size_t>(inter);

    float y[MAX_PASSES][8];
    float amax = 0.0f;

    #pragma unroll
    for (int p = 0; p < MAX_PASSES; ++p) {
        const int col = p * 256 + lane * 8;
        if (col < inter) {
            const uint4 graw = *reinterpret_cast<const uint4*>(g_row + col);
            const uint4 uraw = *reinterpret_cast<const uint4*>(u_row + col);
            const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
            const __nv_bfloat162* uv = reinterpret_cast<const __nv_bfloat162*>(&uraw);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 gf = __bfloat1622float2(gv[q]);
                const float2 uf = __bfloat1622float2(uv[q]);
                const float2 rf = __bfloat1622float2(__floats2bfloat162_rn(
                    (gf.x / (1.0f + __expf(-gf.x))) * uf.x,
                    (gf.y / (1.0f + __expf(-gf.y))) * uf.y));
                y[p][q * 2 + 0] = rf.x;
                y[p][q * 2 + 1] = rf.y;
                amax = fmaxf(amax, fmaxf(fabsf(rf.x), fabsf(rf.y)));
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc     = fmaxf(amax * inv_max_val, 1e-12f);
    const float inv_sc = 1.0f / sc;
    if (lane == 0) x_sc[tok] = sc;

    #pragma unroll
    for (int p = 0; p < MAX_PASSES; ++p) {
        const int col = p * 256 + lane * 8;
        if (col < inter) {
            uint2 out;
            out.x = fp8_f32x4_to_e4m3x4_u32(y[p][0] * inv_sc, y[p][1] * inv_sc, y[p][2] * inv_sc, y[p][3] * inv_sc);
            out.y = fp8_f32x4_to_e4m3x4_u32(y[p][4] * inv_sc, y[p][5] * inv_sc, y[p][6] * inv_sc, y[p][7] * inv_sc);
            *reinterpret_cast<uint2*>(q_row + col) = out;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void swiglu_to_fp8_pertok_kernel(
    const __nv_bfloat16* __restrict__ gate_up_bf16, // [T, 2 * inter] BF16
    uint8_t*             __restrict__ x_fp8,        // [T, inter] E4M3FN
    float*               __restrict__ x_sc,         // [T] FP32
    int T, int inter, float inv_max_val
) {
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* g_row = gate_up_bf16 + static_cast<size_t>(tok) * static_cast<size_t>(2 * inter);
    const __nv_bfloat16* u_row = g_row + inter;
    uint8_t*             q_row = x_fp8 + static_cast<size_t>(tok) * static_cast<size_t>(inter);

    __shared__ alignas(16) float sh_y[2048]; // 8 KB SMEM (single-pass for inter <= 2048)
    __shared__ float sh_red[8];

    float amax = 0.0f;
    if (inter <= 2048) {
        for (int c = tid; c < inter; c += 256) {
            const float g = __bfloat162float(g_row[c]);
            const float u = __bfloat162float(u_row[c]);
            const float v = __bfloat162float(__float2bfloat16((g / (1.0f + __expf(-g))) * u));
            sh_y[c] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    } else {
        for (int c = tid; c < inter; c += 256) {
            const float g = __bfloat162float(g_row[c]);
            const float u = __bfloat162float(u_row[c]);
            const float v = __bfloat162float(__float2bfloat16((g / (1.0f + __expf(-g))) * u));
            amax = fmaxf(amax, fabsf(v));
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    if (lane == 0) sh_red[warp] = amax;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sh_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (tid == 0) {
            const float sc = fmaxf(v * inv_max_val, 1e-12f);
            x_sc[tok] = sc;
            sh_red[0] = 1.0f / sc;
        }
    }
    __syncthreads();
    const float inv_sc = sh_red[0];

    if (inter <= 2048 && (inter & 3) == 0) {
        for (int c = tid * 4; c < inter; c += 256 * 4) {
            const float4 vf = *reinterpret_cast<const float4*>(&sh_y[c]);
            *reinterpret_cast<uint32_t*>(q_row + c) = fp8_f32x4_to_e4m3x4_u32(
                vf.x * inv_sc, vf.y * inv_sc, vf.z * inv_sc, vf.w * inv_sc);
        }
    } else if (inter <= 2048) {
        for (int c = tid; c < inter; c += 256) {
            q_row[c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sh_y[c] * inv_sc, __NV_SATFINITE, __NV_E4M3));
        }
    } else {
        for (int c = tid; c < inter; c += 256) {
            const float g = __bfloat162float(g_row[c]);
            const float u = __bfloat162float(u_row[c]);
            const float v = __bfloat162float(__float2bfloat16((g / (1.0f + __expf(-g))) * u));
            q_row[c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
        }
    }
}

inline void launch_swiglu_to_fp8_pertok(
    const __nv_bfloat16* gate_up_bf16, // [T, 2 * inter] BF16 (first half=gate, second half=up)
    uint8_t*             x_fp8,        // [T, inter] E4M3FN
    float*               x_sc,         // [T] FP32
    int T, int inter,
    float act_max = 0.0f,              // <= 0 -> optc_fp8_prefill_act_max()
    cudaStream_t st = nullptr
) {
    if (T <= 0 || inter <= 0) return;
    const float max_v   = (act_max > 0.0f) ? act_max : optc_fp8_prefill_act_max();
    const float inv_max = 1.0f / max_v;
    if ((inter & 7) == 0 && inter <= 512) {
        swiglu_to_fp8_pertok_warp_kernel<2><<<(T + 7) / 8, 256, 0, st>>>(
            gate_up_bf16, x_fp8, x_sc, T, inter, inv_max);
    } else if ((inter & 7) == 0 && inter <= 1024) {
        swiglu_to_fp8_pertok_warp_kernel<4><<<(T + 7) / 8, 256, 0, st>>>(
            gate_up_bf16, x_fp8, x_sc, T, inter, inv_max);
    } else {
        swiglu_to_fp8_pertok_kernel<<<T, 256, 0, st>>>(
            gate_up_bf16, x_fp8, x_sc, T, inter, inv_max);
    }
}

// ============================================================================
// 2B) Blackwell Native FP8xFP8 `m16n8k32.row.col.f32.e4m3.e4m3.f32` Prefill TC GEMM
//     - Templated over `(BM_TILE, BN_TILE)` in {(64,64), (64,128), (128,128)}, `BK = 64`
//     - 3-stage `cp.async.cg` + bank-conflict-free XOR swizzle `c16 ^ ((row >> 1) & 3)`
//       * (128,128): 48 KB static SMEM -> 2 CTAs/SM, 2x W reuse + 1.5x MMA/LDSM density (best for N>=8192, T>=256)
//       * (64, 128): 36 KB static SMEM -> 2 CTAs/SM, 2x X reuse (best for mid-size T/N >= 170 CTAs)
//       * (64,  64): 24 KB static SMEM -> 4 CTAs/SM, 2x grid CTAs (best for N<=2048 or < 170 CTAs)
//     - ZERO inner-loop scale loads/multiplies! Epilogue multiplies `acc * W_sc[n] * X_sc[t]` ONCE!
//     - Coalesced `uint4` (16B = 8 BF16) global epilogue stores, 0B spills!
// ============================================================================
template <int BN_TILE, int BM_TILE = 64>
__global__ __launch_bounds__(256, (BN_TILE == 128 || BM_TILE == 128) ? 2 : 4)
void fp8_e4m3_tc_prefill_m16n8k32_kernel(
    const uint8_t*       __restrict__ X_fp8,  // [T, K] E4M3FN
    const float*         __restrict__ X_sc,   // [T] FP32
    const uint8_t*       __restrict__ W_fp8,  // [N, K] E4M3FN
    const float*         __restrict__ W_sc,   // [N] FP32
    __nv_bfloat16*       __restrict__ Y_bf16, // [T, N] BF16
    int T, int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    static_assert(BN_TILE == 128 || BN_TILE == 64, "BN_TILE must be 64 or 128");
    static_assert(BM_TILE == 128 || BM_TILE == 64, "BM_TILE must be 64 or 128");
    constexpr int STAGES  = 3;
    constexpr int RN_IT   = (BN_TILE == 128) ? 4 : 2; // warps: 2 along N (wn=0..1) x 4 along M (wt=0..3)
    constexpr int TM_IT   = (BM_TILE == 128) ? 4 : 2; // 32 (BM=128) or 16 (BM=64) tokens/warp
    constexpr int W_PER_W = RN_IT * 16;               // 64 (BN=128) or 32 (BN=64)
    constexpr int M_PER_W = TM_IT * 8;                // 32 (BM=128) or 16 (BM=64)

    // L2-friendly CTA tile swizzle (group of 8 M-tiles)
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    constexpr int GRP_M = 8;
    const int lin    = blockIdx.y * num_n + blockIdx.x;
    const int grp_sz = GRP_M * num_n;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * GRP_M;
    const int gm     = min(GRP_M, num_m - first_m);
    const int in_grp = lin - grp_id * grp_sz;
    const int bm_idx = first_m + (in_grp % gm);
    const int bn_idx = in_grp / gm;

    const int row_base = bn_idx * BN_TILE;
    const int tok_base = bm_idx * BM_TILE;
    if (row_base >= N || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int wn   = warp >> 2;   // 0..1
    const int wt   = warp & 3;    // 0..3 -> M_PER_W tokens/warp
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb = K >> 6;      // K / 64

    union alignas(16) ShMem {
        struct {
            uint8_t w[STAGES][BN_TILE][64]; // 24 KB (BN=128) or 12 KB (BN=64)
            uint8_t x[STAGES][BM_TILE][64]; // 24 KB (BM=128) or 12 KB (BM=64)
        } k;
        __nv_bfloat16 y[BM_TILE][BN_TILE + 8]; // 34.8 KB (128x128) / 17.4 KB (64x128) / 9.2 KB (64x64)
    };
    __shared__ alignas(16) ShMem sh;

    float tot[RN_IT][TM_IT][4];
    #pragma unroll
    for (int rn = 0; rn < RN_IT; ++rn) {
        #pragma unroll
        for (int tm = 0; tm < TM_IT; ++tm) {
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;
        }
    }

    constexpr int W_PASSES = BN_TILE / 64;
    constexpr int X_PASSES = BM_TILE / 64;
    const int r0_ld  = tid >> 2; // 0..63
    const int c16_ld = tid & 3;  // 0..3
    int tg_safe[X_PASSES];
    int src_bx[X_PASSES];
    #pragma unroll
    for (int p = 0; p < X_PASSES; ++p) {
        const int tg_x = tok_base + r0_ld + p * 64;
        tg_safe[p] = (tg_x < T) ? tg_x : (T - 1);
        src_bx[p]  = (tg_x < T) ? 16 : 0;
    }

    auto issue_stage = [&](int stage, int kb) {
        const int k0 = kb << 6;
        #pragma unroll
        for (int p = 0; p < W_PASSES; ++p) {
            const int r    = r0_ld + p * 64;
            const int sc16 = c16_ld ^ ((r >> 1) & 3);
            fp8_cp_async_cg_16_l2_256b(
                &sh.k.w[stage][r][sc16 << 4],
                W_fp8 + static_cast<size_t>(row_base + r) * K + k0 + (c16_ld << 4));
        }
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            const int r    = r0_ld + p * 64;
            const int sc16 = c16_ld ^ ((r >> 1) & 3);
            fp8_cp_async_cg_16_pred(
                &sh.k.x[stage][r][sc16 << 4],
                X_fp8 + static_cast<size_t>(tg_safe[p]) * K + k0 + (c16_ld << 4),
                src_bx[p]);
        }
        fp8_cp_async_commit();
    };

    // Prime 3-stage pipeline (2 tiles in flight!)
    issue_stage(0, 0);
    if (n_kb > 1) {
        issue_stage(1, 1);
        fp8_cp_async_wait<1>();
    } else {
        fp8_cp_async_wait<0>();
    }
    __syncthreads();

    int cur = 0;
    int pf  = 2;
    #pragma unroll 1
    for (int kb = 0; kb < n_kb; ++kb) {
        const int pf_kb = kb + 2;
        if (pf_kb < n_kb) {
            issue_stage(pf, pf_kb);
        }

        #pragma unroll
        for (int k32 = 0; k32 < 2; ++k32) {
            const int c16_a = (k32 << 1) + (lane >> 4);
            const int c16_b = (k32 << 1) + ((lane >> 3) & 1);

            uint32_t b0[TM_IT], b1[TM_IT];
            #pragma unroll
            for (int tm = 0; tm < TM_IT; ++tm) {
                const int xr = wt * M_PER_W + tm * 8 + (lane & 7);
                const uint32_t ax = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.x[cur][xr][(c16_b ^ ((xr >> 1) & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0[tm]), "=r"(b1[tm]) : "r"(ax));
            }

            #pragma unroll
            for (int rn = 0; rn < RN_IT; ++rn) {
                const int wr = wn * W_PER_W + rn * 16 + (lane & 15);
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.w[cur][wr][(c16_a ^ ((wr >> 1) & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                #pragma unroll
                for (int tm = 0; tm < TM_IT; ++tm) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(tot[rn][tm][0]), "+f"(tot[rn][tm][1]), "+f"(tot[rn][tm][2]), "+f"(tot[rn][tm][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[tm]), "r"(b1[tm]));
                }
            }
        }

        if (kb + 1 < n_kb) {
            if (pf_kb < n_kb) fp8_cp_async_wait<1>();
            else              fp8_cp_async_wait<0>();
            __syncthreads();
            cur = (cur == 2) ? 0 : (cur + 1);
            pf  = (pf  == 2) ? 0 : (pf  + 1);
        }
    }

    __syncthreads(); // Ensure all warps finish reading sh.k before writing aliased sh.y

    float xsc0[TM_IT], xsc1[TM_IT];
    #pragma unroll
    for (int tm = 0; tm < TM_IT; ++tm) {
        const int tg0 = tok_base + wt * M_PER_W + tm * 8 + t * 2;
        xsc0[tm] = (tg0 + 0 < T) ? __ldg(X_sc + tg0 + 0) : 0.0f;
        xsc1[tm] = (tg0 + 1 < T) ? __ldg(X_sc + tg0 + 1) : 0.0f;
    }

    #pragma unroll
    for (int rn = 0; rn < RN_IT; ++rn) {
        const int c0    = wn * W_PER_W + rn * 16 + g;
        const int c1    = c0 + 8;
        const float ws0 = __ldg(W_sc + row_base + c0);
        const float ws1 = __ldg(W_sc + row_base + c1);
        #pragma unroll
        for (int tm = 0; tm < TM_IT; ++tm) {
            const int lt = wt * M_PER_W + tm * 8 + t * 2;
            sh.y[lt + 0][c0] = __float2bfloat16(tot[rn][tm][0] * ws0 * xsc0[tm]);
            sh.y[lt + 1][c0] = __float2bfloat16(tot[rn][tm][1] * ws0 * xsc1[tm]);
            sh.y[lt + 0][c1] = __float2bfloat16(tot[rn][tm][2] * ws1 * xsc0[tm]);
            sh.y[lt + 1][c1] = __float2bfloat16(tot[rn][tm][3] * ws1 * xsc1[tm]);
        }
    }
    __syncthreads();

    // Coalesced 16B (8 BF16) global stores
    constexpr int VEC8_PER_ROW = BN_TILE / 8; // 16 (BN=128) or 8 (BN=64)
    constexpr int ROWS_PER_IT  = 256 / VEC8_PER_ROW;
    constexpr int EP_ITERS     = BM_TILE / ROWS_PER_IT;
    const int lr0 = tid / VEC8_PER_ROW;
    const int ec  = (tid % VEC8_PER_ROW) * 8;

    #pragma unroll
    for (int p = 0; p < EP_ITERS; ++p) {
        const int lr = lr0 + p * ROWS_PER_IT;
        const int tg = tok_base + lr;
        if (tg < T) {
            uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ec]);
            const size_t dst_off = static_cast<size_t>(tg) * N + row_base + ec;
            if (residual != nullptr) {
                const uint4 r = *reinterpret_cast<const uint4*>(residual + dst_off);
                __nv_bfloat162*       vv = reinterpret_cast<__nv_bfloat162*>(&v);
                const __nv_bfloat162* rv = reinterpret_cast<const __nv_bfloat162*>(&r);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 fv = __bfloat1622float2(vv[q]);
                    const float2 fr = __bfloat1622float2(rv[q]);
                    vv[q] = __floats2bfloat162_rn(fv.x + fr.x, fv.y + fr.y);
                }
            }
            *reinterpret_cast<uint4*>(Y_bf16 + dst_off) = v;
        }
    }
}

// ============================================================================
// 2C) Wave G1a: Blackwell Native FP8xFP8 K-Chunked FP16-Accumulate Prefill GEMM
//     - `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` (2x consumer sm_120a TC rate: 838 TFLOPS peak!)
//     - Promotes FP16 accumulators into FP32 registers every `2` `BK=64` tiles (128 K-elements)
//       with `X_fp8` quantized to `[-7.0, +7.0]` -> ZERO FP16 overflow, cos >= 0.999999 vs FP32!
//     - 8-warp (256-thread) path for `(BN=64,BM=64)` (4 CTAs/SM) and `(BN=128,BM=64)` (2 CTAs/SM)
//     - 4-warp (128-thread) high-reuse `(BN=128,BM=128)` path (2 CTAs/SM, 254 regs, 0B spills -> ~675 TFLOPS!)
// ============================================================================
template <int BN_TILE, int BM_TILE = 64, bool K256_PROMOTE = false, bool USE_ST_CS = false>
__global__ __launch_bounds__(256, (BN_TILE == 128) ? 2 : 4)
void fp8_e4m3_tc_prefill_m16n8k32_fp16_kernel(
    const uint8_t*       __restrict__ X_fp8,  // [T, K] E4M3FN (quantized to [-3.5, +3.5] if K256 else [-7.0, +7.0])
    const float*         __restrict__ X_sc,   // [T] FP32
    const uint8_t*       __restrict__ W_fp8,  // [N, K] E4M3FN
    const float*         __restrict__ W_sc,   // [N] FP32
    __nv_bfloat16*       __restrict__ Y_bf16, // [T, N] BF16
    int T, int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    static_assert(BN_TILE == 128 || BN_TILE == 64, "BN_TILE must be 64 or 128");
    static_assert(BM_TILE == 64, "8-warp FP16-accum kernel uses BM_TILE=64 (use 4w kernel for BM=128)");
    constexpr int STAGES  = 3;
    constexpr int RN_IT   = (BN_TILE == 128) ? 4 : 2;
    constexpr int TM_IT   = 2;
    constexpr int W_PER_W = RN_IT * 16;
    constexpr int M_PER_W = TM_IT * 8;

    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    constexpr int GRP_M = 8;
    const int lin    = blockIdx.y * num_n + blockIdx.x;
    const int grp_sz = GRP_M * num_n;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * GRP_M;
    const int gm     = min(GRP_M, num_m - first_m);
    const int in_grp = lin - grp_id * grp_sz;
    const int bm_idx = first_m + (in_grp % gm);
    const int bn_idx = in_grp / gm;

    const int row_base = bn_idx * BN_TILE;
    const int tok_base = bm_idx * BM_TILE;
    if (row_base >= N || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int wn   = warp >> 2;   // 0..1
    const int wt   = warp & 3;    // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb = K >> 6;

    union alignas(16) ShMem {
        struct {
            uint8_t w[STAGES][BN_TILE][64];
            uint8_t x[STAGES][BM_TILE][64];
        } k;
        __nv_bfloat16 y[BM_TILE][BN_TILE + 8];
    };
    __shared__ alignas(16) ShMem sh;

    float    tot[RN_IT][TM_IT][4];
    uint32_t hacc[RN_IT][TM_IT][2];
    #pragma unroll
    for (int rn = 0; rn < RN_IT; ++rn) {
        #pragma unroll
        for (int tm = 0; tm < TM_IT; ++tm) {
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;
            hacc[rn][tm][0] = hacc[rn][tm][1] = 0u;
        }
    }

    constexpr int W_PASSES = BN_TILE / 64;
    const int r0_ld  = tid >> 2; // 0..63
    const int c16_ld = tid & 3;  // 0..3
    const int tg_x   = tok_base + r0_ld;
    const int tg_s   = (tg_x < T) ? tg_x : (T - 1);
    const int src_bx = (tg_x < T) ? 16 : 0;

    auto issue_stage = [&](int stage, int kb) {
        const int k0 = kb << 6;
        #pragma unroll
        for (int p = 0; p < W_PASSES; ++p) {
            const int r    = r0_ld + p * 64;
            const int sc16 = c16_ld ^ ((r >> 1) & 3);
            fp8_cp_async_cg_16_l2_256b(
                &sh.k.w[stage][r][sc16 << 4],
                W_fp8 + static_cast<size_t>(row_base + r) * K + k0 + (c16_ld << 4));
        }
        {
            const int sc16 = c16_ld ^ ((r0_ld >> 1) & 3);
            fp8_cp_async_cg_16_pred(
                &sh.k.x[stage][r0_ld][sc16 << 4],
                X_fp8 + static_cast<size_t>(tg_s) * K + k0 + (c16_ld << 4),
                src_bx);
        }
        fp8_cp_async_commit();
    };

    issue_stage(0, 0);
    if (n_kb > 1) {
        issue_stage(1, 1);
        fp8_cp_async_wait<1>();
    } else {
        fp8_cp_async_wait<0>();
    }
    __syncthreads();

    int cur = 0;
    int pf  = 2;
    #pragma unroll 1
    for (int kb = 0; kb < n_kb; ++kb) {
        const int pf_kb = kb + 2;
        if (pf_kb < n_kb) {
            issue_stage(pf, pf_kb);
        }

        #pragma unroll
        for (int k32 = 0; k32 < 2; ++k32) {
            const int c16_a = (k32 << 1) + (lane >> 4);
            const int c16_b = (k32 << 1) + ((lane >> 3) & 1);

            uint32_t b0[TM_IT], b1[TM_IT];
            #pragma unroll
            for (int tm = 0; tm < TM_IT; ++tm) {
                const int xr = wt * M_PER_W + tm * 8 + (lane & 7);
                const uint32_t ax = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.x[cur][xr][(c16_b ^ ((xr >> 1) & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0[tm]), "=r"(b1[tm]) : "r"(ax));
            }

            #pragma unroll
            for (int rn = 0; rn < RN_IT; ++rn) {
                const int wr = wn * W_PER_W + rn * 16 + (lane & 15);
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.w[cur][wr][(c16_a ^ ((wr >> 1) & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                #pragma unroll
                for (int tm = 0; tm < TM_IT; ++tm) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                        : "+r"(hacc[rn][tm][0]), "+r"(hacc[rn][tm][1])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[tm]), "r"(b1[tm]));
                }
            }
        }

        // Promote FP16 -> FP32 every 4 BK=64 tiles (K=256) or 2 BK=64 tiles (K=128)
        constexpr int PROMO_MASK = K256_PROMOTE ? 3 : 1;
        if (((kb + 1) & PROMO_MASK) == 0 || (kb + 1) == n_kb) {
            #pragma unroll
            for (int rn = 0; rn < RN_IT; ++rn) {
                #pragma unroll
                for (int tm = 0; tm < TM_IT; ++tm) {
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[rn][tm][0]));
                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[rn][tm][1]));
                    tot[rn][tm][0] += f01.x;
                    tot[rn][tm][1] += f01.y;
                    tot[rn][tm][2] += f23.x;
                    tot[rn][tm][3] += f23.y;
                    hacc[rn][tm][0] = 0u;
                    hacc[rn][tm][1] = 0u;
                }
            }
        }

        if (kb + 1 < n_kb) {
            if (pf_kb < n_kb) fp8_cp_async_wait<1>();
            else              fp8_cp_async_wait<0>();
            __syncthreads();
            cur = (cur == 2) ? 0 : (cur + 1);
            pf  = (pf  == 2) ? 0 : (pf  + 1);
        }
    }

    __syncthreads();

    float xsc0[TM_IT], xsc1[TM_IT];
    #pragma unroll
    for (int tm = 0; tm < TM_IT; ++tm) {
        const int tg0 = tok_base + wt * M_PER_W + tm * 8 + t * 2;
        xsc0[tm] = (tg0 + 0 < T) ? __ldg(X_sc + tg0 + 0) : 0.0f;
        xsc1[tm] = (tg0 + 1 < T) ? __ldg(X_sc + tg0 + 1) : 0.0f;
    }

    #pragma unroll
    for (int rn = 0; rn < RN_IT; ++rn) {
        const int c0    = wn * W_PER_W + rn * 16 + g;
        const int c1    = c0 + 8;
        const float ws0 = __ldg(W_sc + row_base + c0);
        const float ws1 = __ldg(W_sc + row_base + c1);
        #pragma unroll
        for (int tm = 0; tm < TM_IT; ++tm) {
            const int lt = wt * M_PER_W + tm * 8 + t * 2;
            sh.y[lt + 0][c0] = __float2bfloat16(tot[rn][tm][0] * ws0 * xsc0[tm]);
            sh.y[lt + 1][c0] = __float2bfloat16(tot[rn][tm][1] * ws0 * xsc1[tm]);
            sh.y[lt + 0][c1] = __float2bfloat16(tot[rn][tm][2] * ws1 * xsc0[tm]);
            sh.y[lt + 1][c1] = __float2bfloat16(tot[rn][tm][3] * ws1 * xsc1[tm]);
        }
    }
    __syncthreads();

    constexpr int VEC8_PER_ROW = BN_TILE / 8;
    constexpr int ROWS_PER_IT  = 256 / VEC8_PER_ROW;
    constexpr int EP_ITERS     = BM_TILE / ROWS_PER_IT;
    const int lr0 = tid / VEC8_PER_ROW;
    const int ec  = (tid % VEC8_PER_ROW) * 8;

    #pragma unroll
    for (int p = 0; p < EP_ITERS; ++p) {
        const int lr = lr0 + p * ROWS_PER_IT;
        const int tg = tok_base + lr;
        if (tg < T) {
            uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ec]);
            const size_t dst_off = static_cast<size_t>(tg) * N + row_base + ec;
            if (residual != nullptr) {
                const uint4 r = *reinterpret_cast<const uint4*>(residual + dst_off);
                __nv_bfloat162*       vv = reinterpret_cast<__nv_bfloat162*>(&v);
                const __nv_bfloat162* rv = reinterpret_cast<const __nv_bfloat162*>(&r);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 fv = __bfloat1622float2(vv[q]);
                    const float2 fr = __bfloat1622float2(rv[q]);
                    vv[q] = __floats2bfloat162_rn(fv.x + fr.x, fv.y + fr.y);
                }
            }
            if constexpr (USE_ST_CS) {
                fp8_st_global_cs_u4(Y_bf16 + dst_off, v);
            } else {
                *reinterpret_cast<uint4*>(Y_bf16 + dst_off) = v;
            }
        }
    }
}

// 4-warp (128-thread) BM=128 x BN=128 x BK=64, 3-stage, 2 CTAs/SM, 254 regs, 0B spills!
// Wave H1 Item #5: K=256 FP16->FP32 promotion (`act_max=3.5f`, 256*3.5 == 128*7.0 == 896 exact equivalence!)
// + streaming `st.global.cs.v4.u32` epilogue stores (non-allocating L2 evict-first!) + optional `cp.async.ca` on X_fp8!
template <bool K256_PROMOTE = false, bool USE_ST_CS = false, bool X_CP_CA = false>
__global__ __launch_bounds__(128, 2)
void fp8_e4m3_tc_prefill_m16n8k32_4w_bm128_fp16_kernel(
    const uint8_t*       __restrict__ X_fp8,  // [T, K] E4M3FN (quantized to [-3.5, +3.5] if K256 else [-7.0, +7.0])
    const float*         __restrict__ X_sc,   // [T] FP32
    const uint8_t*       __restrict__ W_fp8,  // [N, K] E4M3FN
    const float*         __restrict__ W_sc,   // [N] FP32
    __nv_bfloat16*       __restrict__ Y_bf16, // [T, N] BF16
    int T, int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    constexpr int STAGES  = 3;
    constexpr int BN_TILE = 128;
    constexpr int BM_TILE = 128;
    constexpr int RN_IT   = 4; // 2 warps along N (64 rows/warp)
    constexpr int TM_IT   = 8; // 2 warps along M (64 tokens/warp)

    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    constexpr int GRP_M = 8;
    const int lin    = blockIdx.y * num_n + blockIdx.x;
    const int grp_sz = GRP_M * num_n;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * GRP_M;
    const int gm     = min(GRP_M, num_m - first_m);
    const int in_grp = lin - grp_id * grp_sz;
    const int bm_idx = first_m + (in_grp % gm);
    const int bn_idx = in_grp / gm;

    const int row_base = bn_idx * BN_TILE;
    const int tok_base = bm_idx * BM_TILE;
    if (row_base >= N || tok_base >= T) return;

    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int wn   = warp >> 1;   // 0..1
    const int wt   = warp & 1;    // 0..1
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb = K >> 6;

    union alignas(16) ShMem {
        struct {
            uint8_t w[STAGES][BN_TILE][64]; // 24 KB
            uint8_t x[STAGES][BM_TILE][64]; // 24 KB -> 48 KB total (2 CTAs/SM!)
        } k;
        __nv_bfloat16 y[BM_TILE][BN_TILE + 8]; // 34.8 KB
    };
    __shared__ alignas(16) ShMem sh;

    float    tot[RN_IT][TM_IT][4];
    uint32_t hacc[RN_IT][TM_IT][2];
    #pragma unroll
    for (int rn = 0; rn < RN_IT; ++rn) {
        #pragma unroll
        for (int tm = 0; tm < TM_IT; ++tm) {
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;
            hacc[rn][tm][0] = hacc[rn][tm][1] = 0u;
        }
    }

    const int r0_ld  = tid >> 2; // 0..31
    const int c16_ld = tid & 3;  // 0..3
    auto issue_stage = [&](int stage, int kb) {
        const int k0 = kb << 6;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r    = r0_ld + p * 32;
            const int sc16 = c16_ld ^ ((r >> 1) & 3);
            fp8_cp_async_cg_16_l2_256b(
                &sh.k.w[stage][r][sc16 << 4],
                W_fp8 + static_cast<size_t>(row_base + r) * K + k0 + (c16_ld << 4));
            const int tg_x = tok_base + r;
            const int tg_s = (tg_x < T) ? tg_x : (T - 1);
            if constexpr (X_CP_CA) {
                fp8_cp_async_ca_16_pred(
                    &sh.k.x[stage][r][sc16 << 4],
                    X_fp8 + static_cast<size_t>(tg_s) * K + k0 + (c16_ld << 4),
                    (tg_x < T) ? 16 : 0);
            } else {
                fp8_cp_async_cg_16_pred(
                    &sh.k.x[stage][r][sc16 << 4],
                    X_fp8 + static_cast<size_t>(tg_s) * K + k0 + (c16_ld << 4),
                    (tg_x < T) ? 16 : 0);
            }
        }
        fp8_cp_async_commit();
    };

    issue_stage(0, 0);
    if (n_kb > 1) {
        issue_stage(1, 1);
        fp8_cp_async_wait<1>();
    } else {
        fp8_cp_async_wait<0>();
    }
    __syncthreads();

    int cur = 0;
    int pf  = 2;
    #pragma unroll 1
    for (int kb = 0; kb < n_kb; ++kb) {
        const int pf_kb = kb + 2;
        if (pf_kb < n_kb) {
            issue_stage(pf, pf_kb);
        }

        // Keep k32 unrolled=1 so b0/b1 live range stays <= 16 regs -> 254 regs, 0B spills!
        #pragma unroll 1
        for (int k32 = 0; k32 < 2; ++k32) {
            const int c16_a = (k32 << 1) + (lane >> 4);
            const int c16_b = (k32 << 1) + ((lane >> 3) & 1);
            uint32_t b0[TM_IT], b1[TM_IT];
            #pragma unroll
            for (int tm = 0; tm < TM_IT; ++tm) {
                const int xr = wt * 64 + tm * 8 + (lane & 7);
                const uint32_t ax = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.x[cur][xr][(c16_b ^ ((xr >> 1) & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0[tm]), "=r"(b1[tm]) : "r"(ax));
            }
            #pragma unroll
            for (int rn = 0; rn < RN_IT; ++rn) {
                const int wr = wn * 64 + rn * 16 + (lane & 15);
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.w[cur][wr][(c16_a ^ ((wr >> 1) & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                #pragma unroll
                for (int tm = 0; tm < TM_IT; ++tm) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                        : "+r"(hacc[rn][tm][0]), "+r"(hacc[rn][tm][1])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[tm]), "r"(b1[tm]));
                }
            }
        }

        constexpr int PROMO_MASK = K256_PROMOTE ? 3 : 1;
        if (((kb + 1) & PROMO_MASK) == 0 || (kb + 1) == n_kb) {
            #pragma unroll
            for (int rn = 0; rn < RN_IT; ++rn) {
                #pragma unroll
                for (int tm = 0; tm < TM_IT; ++tm) {
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[rn][tm][0]));
                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[rn][tm][1]));
                    tot[rn][tm][0] += f01.x;
                    tot[rn][tm][1] += f01.y;
                    tot[rn][tm][2] += f23.x;
                    tot[rn][tm][3] += f23.y;
                    hacc[rn][tm][0] = 0u;
                    hacc[rn][tm][1] = 0u;
                }
            }
        }

        if (kb + 1 < n_kb) {
            if (pf_kb < n_kb) fp8_cp_async_wait<1>();
            else              fp8_cp_async_wait<0>();
            __syncthreads();
            cur = (cur == 2) ? 0 : (cur + 1);
            pf  = (pf  == 2) ? 0 : (pf  + 1);
        }
    }

    __syncthreads();

    float xsc0[TM_IT], xsc1[TM_IT];
    #pragma unroll
    for (int tm = 0; tm < TM_IT; ++tm) {
        const int tg0 = tok_base + wt * 64 + tm * 8 + t * 2;
        xsc0[tm] = (tg0 + 0 < T) ? __ldg(X_sc + tg0 + 0) : 0.0f;
        xsc1[tm] = (tg0 + 1 < T) ? __ldg(X_sc + tg0 + 1) : 0.0f;
    }

    #pragma unroll
    for (int rn = 0; rn < RN_IT; ++rn) {
        const int c0    = wn * 64 + rn * 16 + g;
        const int c1    = c0 + 8;
        const float ws0 = __ldg(W_sc + row_base + c0);
        const float ws1 = __ldg(W_sc + row_base + c1);
        #pragma unroll
        for (int tm = 0; tm < TM_IT; ++tm) {
            const int lt = wt * 64 + tm * 8 + t * 2;
            sh.y[lt + 0][c0] = __float2bfloat16(tot[rn][tm][0] * ws0 * xsc0[tm]);
            sh.y[lt + 1][c0] = __float2bfloat16(tot[rn][tm][1] * ws0 * xsc1[tm]);
            sh.y[lt + 0][c1] = __float2bfloat16(tot[rn][tm][2] * ws1 * xsc0[tm]);
            sh.y[lt + 1][c1] = __float2bfloat16(tot[rn][tm][3] * ws1 * xsc1[tm]);
        }
    }
    __syncthreads();

    const int lr0 = tid >> 4;
    const int ec  = (tid & 15) * 8;
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int lr = lr0 + p * 8;
        const int tg = tok_base + lr;
        if (tg < T) {
            uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ec]);
            const size_t dst_off = static_cast<size_t>(tg) * N + row_base + ec;
            if (residual != nullptr) {
                const uint4 r = *reinterpret_cast<const uint4*>(residual + dst_off);
                __nv_bfloat162*       vv = reinterpret_cast<__nv_bfloat162*>(&v);
                const __nv_bfloat162* rv = reinterpret_cast<const __nv_bfloat162*>(&r);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 fv = __bfloat1622float2(vv[q]);
                    const float2 fr = __bfloat1622float2(rv[q]);
                    vv[q] = __floats2bfloat162_rn(fv.x + fr.x, fv.y + fr.y);
                }
            }
            if constexpr (USE_ST_CS) {
                fp8_st_global_cs_u4(Y_bf16 + dst_off, v);
            } else {
                *reinterpret_cast<uint4*>(Y_bf16 + dst_off) = v;
            }
        }
    }
}

// ============================================================================
// 2D) Wave H3A Target 2: High-Occupancy 4-Warp Small-N FP16-Accum Prefill GEMM
//     - Eliminates wave-tail idle on N <= 2048 (`N=1024`: 512 CTAs = 1.51w -> 1024/2048 CTAs @ 4 CTAs/SM!;
//       `N=2048`: 1024 CTAs = 3.01w -> 2048/4096 CTAs @ 4 CTAs/SM!)
//     - Static SMEM = EXACTLY 24 KB for ALL 3 tile shapes -> GUARANTEED 4 CTAs/SM (16 warps/SM)!
//       * (BN=128, BM= 64, 2-stage): 2N x 2M warps, RN_IT=4, TM_IT=4 -> 2.0 MMA/ldmatrix, 2x X reuse!
//       * (BN= 64, BM=128, 2-stage): 1N x 4M warps, RN_IT=4, TM_IT=4 -> 2.0 MMA/ldmatrix, 2x W reuse!
//       * (BN= 64, BM= 64, 3-stage): 2N x 2M warps, RN_IT=2, TM_IT=4 -> 3-stage pipeline, ~84 regs!
//     - Uses `cp.async.cg.L2::256B` on BOTH W_fp8 & X_fp8, K=256 FP16->FP32 promotion, 0B spills!
// ============================================================================
template <int BN_TILE, int BM_TILE, bool K256_PROMOTE = true, bool USE_ST_CS = false>
__global__ __launch_bounds__(128, 4)
void fp8_e4m3_tc_prefill_m16n8k32_4w_small_fp16_kernel(
    const uint8_t*       __restrict__ X_fp8,  // [T, K] E4M3FN (quantized to [-3.5, +3.5] if K256 else [-7.0, +7.0])
    const float*         __restrict__ X_sc,   // [T] FP32
    const uint8_t*       __restrict__ W_fp8,  // [N, K] E4M3FN
    const float*         __restrict__ W_sc,   // [N] FP32
    __nv_bfloat16*       __restrict__ Y_bf16, // [T, N] BF16
    int T, int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    static_assert(
        (BN_TILE == 128 && BM_TILE == 64) ||
        (BN_TILE == 64  && BM_TILE == 128) ||
        (BN_TILE == 64  && BM_TILE == 64),
        "4w_small_fp16 supports (128,64), (64,128), and (64,64)");
    constexpr int STAGES   = (BN_TILE == 64 && BM_TILE == 64) ? 3 : 2;
    constexpr int N_WARPS  = (BN_TILE == 64 && BM_TILE == 128) ? 1 : 2;
    constexpr int M_WARPS  = 4 / N_WARPS;
    constexpr int RN_IT    = (BN_TILE / N_WARPS) / 16; // 4 (128x64, 64x128) or 2 (64x64)
    constexpr int TM_IT    = (BM_TILE / M_WARPS) / 8;  // 4 for all 3 tiles
    constexpr int W_PER_W  = RN_IT * 16;               // 64 or 32
    constexpr int M_PER_W  = TM_IT * 8;                // 32
    constexpr int W_PASSES = BN_TILE / 32;             // 4 or 2
    constexpr int X_PASSES = BM_TILE / 32;             // 2 or 4

    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    constexpr int GRP_M = 8;
    const int lin     = blockIdx.y * num_n + blockIdx.x;
    const int grp_sz  = GRP_M * num_n;
    const int grp_id  = lin / grp_sz;
    const int first_m = grp_id * GRP_M;
    const int gm      = min(GRP_M, num_m - first_m);
    const int in_grp  = lin - grp_id * grp_sz;
    const int bm_idx  = first_m + (in_grp % gm);
    const int bn_idx  = in_grp / gm;

    const int row_base = bn_idx * BN_TILE;
    const int tok_base = bm_idx * BM_TILE;
    if (row_base >= N || tok_base >= T) return;

    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int wn   = (N_WARPS == 1) ? 0 : (warp >> 1);
    const int wt   = (N_WARPS == 1) ? warp : (warp & 1);
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb = K >> 6;

    // Exactly 24 KB static SMEM for all 3 tiles -> 4 CTAs/SM = 96 KB <= 99 KB sm_120a SMEM!
    union alignas(16) ShMemSmall {
        struct {
            uint8_t w[STAGES][BN_TILE][64];
            uint8_t x[STAGES][BM_TILE][64];
        } k;
        __nv_bfloat16 y[BM_TILE][BN_TILE + 8];
    };
    __shared__ alignas(16) ShMemSmall sh;

    float    tot[RN_IT][TM_IT][4];
    uint32_t hacc[RN_IT][TM_IT][2];
    #pragma unroll
    for (int rn = 0; rn < RN_IT; ++rn) {
        #pragma unroll
        for (int tm = 0; tm < TM_IT; ++tm) {
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;
            hacc[rn][tm][0] = hacc[rn][tm][1] = 0u;
        }
    }

    const int r0_ld  = tid >> 2; // 0..31
    const int c16_ld = tid & 3;  // 0..3
    auto issue_stage = [&](int stage, int kb) {
        const int k0 = kb << 6;
        #pragma unroll
        for (int p = 0; p < W_PASSES; ++p) {
            const int r    = r0_ld + p * 32;
            const int sc16 = c16_ld ^ ((r >> 1) & 3);
            fp8_cp_async_cg_16_l2_256b(
                &sh.k.w[stage][r][sc16 << 4],
                W_fp8 + static_cast<size_t>(row_base + r) * K + k0 + (c16_ld << 4));
        }
        #pragma unroll 1
        for (int p = 0; p < X_PASSES; ++p) {
            const int r    = r0_ld + p * 32;
            const int sc16 = c16_ld ^ ((r >> 1) & 3);
            const int tg_x = tok_base + r;
            const int tg_s = (tg_x < T) ? tg_x : (T - 1);
            fp8_cp_async_cg_16_l2_256b_pred(
                &sh.k.x[stage][r][sc16 << 4],
                X_fp8 + static_cast<size_t>(tg_s) * K + k0 + (c16_ld << 4),
                (tg_x < T) ? 16 : 0);
        }
        fp8_cp_async_commit();
    };

    issue_stage(0, 0);
    if constexpr (STAGES == 3) {
        if (n_kb > 1) {
            issue_stage(1, 1);
            fp8_cp_async_wait<1>();
        } else {
            fp8_cp_async_wait<0>();
        }
    } else {
        fp8_cp_async_wait<0>();
    }
    __syncthreads();

    int cur = 0;
    int pf  = STAGES - 1;
    #pragma unroll 1
    for (int kb = 0; kb < n_kb; ++kb) {
        const int pf_kb = kb + (STAGES - 1);
        if (pf_kb < n_kb) {
            issue_stage(pf, pf_kb);
        }

        // Keep k32 unrolled=1 so b0/b1 live range stays <= 8 regs -> <= 128 regs, 4 CTAs/SM, 0B spills!
        #pragma unroll 1
        for (int k32 = 0; k32 < 2; ++k32) {
            const int c16_a = (k32 << 1) + (lane >> 4);
            const int c16_b = (k32 << 1) + ((lane >> 3) & 1);
            uint32_t b0[TM_IT], b1[TM_IT];
            #pragma unroll
            for (int tm = 0; tm < TM_IT; ++tm) {
                const int xr = wt * M_PER_W + tm * 8 + (lane & 7);
                const uint32_t ax = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.x[cur][xr][(c16_b ^ ((xr >> 1) & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0[tm]), "=r"(b1[tm]) : "r"(ax));
            }
            #pragma unroll
            for (int rn = 0; rn < RN_IT; ++rn) {
                const int wr = wn * W_PER_W + rn * 16 + (lane & 15);
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.w[cur][wr][(c16_a ^ ((wr >> 1) & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                #pragma unroll
                for (int tm = 0; tm < TM_IT; ++tm) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                        : "+r"(hacc[rn][tm][0]), "+r"(hacc[rn][tm][1])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[tm]), "r"(b1[tm]));
                }
            }
        }

        constexpr int PROMO_MASK = K256_PROMOTE ? 3 : 1;
        if (((kb + 1) & PROMO_MASK) == 0 || (kb + 1) == n_kb) {
            #pragma unroll
            for (int rn = 0; rn < RN_IT; ++rn) {
                #pragma unroll
                for (int tm = 0; tm < TM_IT; ++tm) {
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[rn][tm][0]));
                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[rn][tm][1]));
                    tot[rn][tm][0] += f01.x;
                    tot[rn][tm][1] += f01.y;
                    tot[rn][tm][2] += f23.x;
                    tot[rn][tm][3] += f23.y;
                    hacc[rn][tm][0] = 0u;
                    hacc[rn][tm][1] = 0u;
                }
            }
        }

        if (kb + 1 < n_kb) {
            if constexpr (STAGES == 3) {
                if (pf_kb < n_kb) fp8_cp_async_wait<1>();
                else              fp8_cp_async_wait<0>();
                __syncthreads();
                cur = (cur == 2) ? 0 : (cur + 1);
                pf  = (pf  == 2) ? 0 : (pf  + 1);
            } else {
                fp8_cp_async_wait<0>();
                __syncthreads();
                cur ^= 1;
                pf  ^= 1;
            }
        }
    }

    __syncthreads();

    float xsc0[TM_IT], xsc1[TM_IT];
    #pragma unroll
    for (int tm = 0; tm < TM_IT; ++tm) {
        const int tg0 = tok_base + wt * M_PER_W + tm * 8 + t * 2;
        xsc0[tm] = (tg0 + 0 < T) ? __ldg(X_sc + tg0 + 0) : 0.0f;
        xsc1[tm] = (tg0 + 1 < T) ? __ldg(X_sc + tg0 + 1) : 0.0f;
    }

    #pragma unroll
    for (int rn = 0; rn < RN_IT; ++rn) {
        const int c0    = wn * W_PER_W + rn * 16 + g;
        const int c1    = c0 + 8;
        const float ws0 = __ldg(W_sc + row_base + c0);
        const float ws1 = __ldg(W_sc + row_base + c1);
        #pragma unroll
        for (int tm = 0; tm < TM_IT; ++tm) {
            const int lt = wt * M_PER_W + tm * 8 + t * 2;
            sh.y[lt + 0][c0] = __float2bfloat16(tot[rn][tm][0] * ws0 * xsc0[tm]);
            sh.y[lt + 1][c0] = __float2bfloat16(tot[rn][tm][1] * ws0 * xsc1[tm]);
            sh.y[lt + 0][c1] = __float2bfloat16(tot[rn][tm][2] * ws1 * xsc0[tm]);
            sh.y[lt + 1][c1] = __float2bfloat16(tot[rn][tm][3] * ws1 * xsc1[tm]);
        }
    }
    __syncthreads();

    constexpr int VEC8_PER_ROW = BN_TILE / 8;         // 16 (BN=128) or 8 (BN=64)
    constexpr int ROWS_PER_IT  = 128 / VEC8_PER_ROW;  // 8  (BN=128) or 16 (BN=64)
    constexpr int EP_ITERS     = BM_TILE / ROWS_PER_IT;
    const int lr0 = tid / VEC8_PER_ROW;
    const int ec  = (tid % VEC8_PER_ROW) * 8;

    #pragma unroll
    for (int p = 0; p < EP_ITERS; ++p) {
        const int lr = lr0 + p * ROWS_PER_IT;
        const int tg = tok_base + lr;
        if (tg < T) {
            uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ec]);
            const size_t dst_off = static_cast<size_t>(tg) * N + row_base + ec;
            if (residual != nullptr) {
                const uint4 r = *reinterpret_cast<const uint4*>(residual + dst_off);
                __nv_bfloat162*       vv = reinterpret_cast<__nv_bfloat162*>(&v);
                const __nv_bfloat162* rv = reinterpret_cast<const __nv_bfloat162*>(&r);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 fv = __bfloat1622float2(vv[q]);
                    const float2 fr = __bfloat1622float2(rv[q]);
                    vv[q] = __floats2bfloat162_rn(fv.x + fr.x, fv.y + fr.y);
                }
            }
            if constexpr (USE_ST_CS) {
                fp8_st_global_cs_u4(Y_bf16 + dst_off, v);
            } else {
                *reinterpret_cast<uint4*>(Y_bf16 + dst_off) = v;
            }
        }
    }
}

// ============================================================================
// Public Dense Dispatchers (`launch_fp8_e4m3_gemm_decode` & `launch_fp8_e4m3_gemm_prefill`)
// ============================================================================
inline int choose_fp8_decode_splitk(int N, int K, bool has_buf) {
    if (!has_buf || K < 1024 || (K % 512) != 0) return 1;
    if (N >= 2048 && optc_fp8_out_nosk()) return 1;
    const int n_tiles = N / 16;
    if (n_tiles <= 64 && (K % 1024) == 0) return 4;
    if (n_tiles <= 128 && (K % 512) == 0) return 2;
    return 1;
}

inline void launch_fp8_e4m3_gemm_prefill(
    const __nv_bfloat16* X_bf16,      // [T, K] BF16
    const uint8_t*       W_fp8,       // [N, K] E4M3FN
    const float*         W_sc,        // [N] FP32
    __nv_bfloat16*       Y_bf16,      // [T, N] BF16
    int T, int N, int K,
    cudaStream_t stream = nullptr,
    uint8_t* x_fp8_buf = nullptr,     // [T, K] scratch (if nullptr -> BF16-act fallback)
    float*   x_sc_buf  = nullptr,     // [T] scratch
    bool x_already_fp8 = false,
    const __nv_bfloat16* residual = nullptr
);

inline void launch_fp8_e4m3_gemm_decode(
    const __nv_bfloat16* X_bf16,      // [T, K] BF16 (direct, ZERO WHT-64!)
    const uint8_t*       W_fp8,       // [N, K] E4M3FN
    const float*         W_sc,        // [N] FP32
    __nv_bfloat16*       Y_bf16,      // [T, N] BF16
    int T, int N, int K,
    cudaStream_t stream = nullptr,
    float*    splitk_buf  = nullptr,
    uint32_t* splitk_done = nullptr,
    bool force_tc_t1 = false,
    uint8_t* x_fp8_buf = nullptr,
    float*   x_sc_buf  = nullptr,
    bool x_already_fp8 = false,
    const __nv_bfloat16* residual = nullptr,
    int force_dec_p3 = -1
) {
    if (T <= 0 || N <= 0 || K <= 0) return;

    // Optional A/B switch: route decode through FP8xFP8 m16n8k32
    if (!force_tc_t1 && optc_fp8_dense_use_m16n8k32() && x_fp8_buf != nullptr && x_sc_buf != nullptr
        && (N % 64) == 0 && (K % 64) == 0) {
        launch_fp8_e4m3_gemm_prefill(X_bf16, W_fp8, W_sc, Y_bf16, T, N, K, stream, x_fp8_buf, x_sc_buf, x_already_fp8, residual);
        return;
    }

    // T = 1 streaming GEMV (100% HBM saturation, 0 SMEM, 0 spills!)
    if (T == 1 && !force_tc_t1 && (K % 16) == 0) {
        const bool t2_aligned = ((K & 31) == 0)
                             && ((reinterpret_cast<uintptr_t>(W_fp8) & 31u) == 0u)
                             && ((reinterpret_cast<uintptr_t>(X_bf16) & 31u) == 0u);
        if (optc_fp8_t1_t2() && t2_aligned && K >= 1024) {
            if (K == 4096) {
                // Graph Cold-L2 verified winner on [2048,4096]: 6.60 us vs 6.78 us BASE (-0.18 us/call, 48 regs, 0B spills!)
                if (optc_fp8_z4b_producer_out_pdl()) {
                    fp8_e4m3_gemv_t1_t2_smemx_kernel<4096, 2, 1, true><<<(N + 1) / 2, 64, 0, stream>>>(X_bf16, W_fp8, W_sc, Y_bf16, N, residual);
                } else {
                    fp8_e4m3_gemv_t1_t2_smemx_kernel<4096, 2, 1, false><<<(N + 1) / 2, 64, 0, stream>>>(X_bf16, W_fp8, W_sc, Y_bf16, N, residual);
                }
            } else if (K == 2048 && N >= 8192 && N < 12288) {
                // Graph Cold-L2 verified winner on [8192,2048]: 11.70 us vs 12.08 us BASE (-0.38 us/call, 1,438 GB/s!)
                fp8_e4m3_gemv_t1_t2_smemx_kernel<2048, 2, 1><<<(N + 1) / 2, 64, 0, stream>>>(X_bf16, W_fp8, W_sc, Y_bf16, N, residual);
            } else if (K == 2048 && N <= 512) {
                // Graph Cold-L2 verified winner on [512,2048]: 2.09 us vs 2.24 us BASE (-0.15 us/call!)
                fp8_e4m3_gemv_t1_t2_smemx_kernel<2048, 4, 1><<<(N + 3) / 4, 128, 0, stream>>>(X_bf16, W_fp8, W_sc, Y_bf16, N, residual);
            } else {
                // Graph Cold-L2 verified winner on [12288/4096/1024,2048]: 16.81 / 6.57 / 2.64 us!
                fp8_e4m3_gemv_t1_t2_kernel<4, 1, 1, false><<<(N + 3) / 4, 128, 0, stream>>>(X_bf16, W_fp8, W_sc, Y_bf16, N, K, residual);
            }
            return;
        }
        fp8_e4m3_gemv_t1_kernel<<<(N + 3) / 4, 128, 0, stream>>>(X_bf16, W_fp8, W_sc, Y_bf16, N, K, residual);
        return;
    }

    const bool use_fp16_mma = optc_fp8_dec_fp16_mma();

    // Non-multiple-of-256 K fallback (e.g. Flash-Next K=640)
    if ((K % 256) != 0) {
        for (int off = 0; off < T; off += 16) {
            const int tc = (T - off > 16) ? 16 : (T - off);
            const __nv_bfloat16* xr = X_bf16 + static_cast<size_t>(off) * K;
            __nv_bfloat16*       yr = Y_bf16 + static_cast<size_t>(off) * N;
            const __nv_bfloat16* rr = residual ? (residual + static_cast<size_t>(off) * N) : nullptr;
            if (use_fp16_mma) {
                if (tc <= 8) {
                    fp8_e4m3_tc_decode_k64_kernel<8, true><<<N / 16, 128, 0, stream>>>(xr, W_fp8, W_sc, yr, tc, N, K, rr);
                } else {
                    fp8_e4m3_tc_decode_k64_kernel<16, true><<<N / 16, 128, 0, stream>>>(xr, W_fp8, W_sc, yr, tc, N, K, rr);
                }
            } else {
                if (tc <= 8) {
                    fp8_e4m3_tc_decode_k64_kernel<8, false><<<N / 16, 128, 0, stream>>>(xr, W_fp8, W_sc, yr, tc, N, K, rr);
                } else {
                    fp8_e4m3_tc_decode_k64_kernel<16, false><<<N / 16, 128, 0, stream>>>(xr, W_fp8, W_sc, yr, tc, N, K, rr);
                }
            }
        }
        return;
    }

    // Wave P3: K-permuted `A=X[16,K] x B=W[BN,K]` zero-SplitK FP8 decode (default ON; `OPTC_FP8_DEC_P3=0` disables)
    const bool enable_dec_p3 = (force_dec_p3 < 0) ? optc_fp8_dec_p3() : (force_dec_p3 != 0);
    if (enable_dec_p3 && !force_tc_t1 && use_fp16_mma && (N % 16) == 0 && (K % 256) == 0) {
        for (int off = 0; off < T; off += 16) {
            const int tc = (T - off > 16) ? 16 : (T - off);
            const __nv_bfloat16* xr = X_bf16 + static_cast<size_t>(off) * K;
            __nv_bfloat16*       yr = Y_bf16 + static_cast<size_t>(off) * N;
            const __nv_bfloat16* rr = residual ? (residual + static_cast<size_t>(off) * N) : nullptr;
            if (N >= 8192) {
                // qsa_q_gate [8192,2048] & gdn_qkvz [12288,2048]: 2w_bn8 -> 1024/1536 CTAs (95-99% HBM3 roof!)
                if (tc <= 8) {
                    fp8_e4m3_tc_decode_regdir_bn8_p3_kernel<2, 8><<<N / 8, 64, 0, stream>>>(xr, W_fp8, W_sc, yr, tc, N, K, rr);
                } else {
                    fp8_e4m3_tc_decode_regdir_bn8_p3_kernel<2, 16><<<N / 8, 64, 0, stream>>>(xr, W_fp8, W_sc, yr, tc, N, K, rr);
                }
            } else if (N >= 1536 && K >= 2048) {
                // qsa_o_proj & gdn_out_proj [2048,4096]: 3-stage W+X cp.async BN=16 (1.35x @ T=12..16, 1.03x @ T<=8!)
                if (tc <= 8) {
                    fp8_e4m3_tc_decode_cpasync_bn16_p3_kernel<8><<<N / 16, 128, 0, stream>>>(xr, W_fp8, W_sc, yr, tc, N, K, rr);
                } else {
                    fp8_e4m3_tc_decode_cpasync_bn16_p3_kernel<16><<<N / 16, 128, 0, stream>>>(xr, W_fp8, W_sc, yr, tc, N, K, rr);
                }
            } else if (N <= 1024 && K >= 1024) {
                // shared_gate_up & qsa_kv [1024,2048]: 16w_bn8 ZERO Split-K / ZERO turnstile!
                if (tc <= 8) {
                    fp8_e4m3_tc_decode_regdir_bn8_p3_kernel<16, 8><<<N / 8, 512, 0, stream>>>(xr, W_fp8, W_sc, yr, tc, N, K, rr);
                } else {
                    fp8_e4m3_tc_decode_regdir_bn8_p3_kernel<16, 16><<<N / 8, 512, 0, stream>>>(xr, W_fp8, W_sc, yr, tc, N, K, rr);
                }
            } else {
                // shared_down [2048,512] & compact shapes: 4w_bn8 ZERO Split-K (256 CTAs!)
                if (tc <= 8) {
                    fp8_e4m3_tc_decode_regdir_bn8_p3_kernel<4, 8><<<N / 8, 128, 0, stream>>>(xr, W_fp8, W_sc, yr, tc, N, K, rr);
                } else {
                    fp8_e4m3_tc_decode_regdir_bn8_p3_kernel<4, 16><<<N / 8, 128, 0, stream>>>(xr, W_fp8, W_sc, yr, tc, N, K, rr);
                }
            }
        }
        return;
    }

    const int n_tiles = N / 16;
    const int sk = force_tc_t1 ? 1 : choose_fp8_decode_splitk(N, K, splitk_buf != nullptr);
    const int k_per_split = ((K / sk) + 255) & ~255;

    for (int off = 0; off < T; off += 16) {
        const int tc = (T - off > 16) ? 16 : (T - off);
        const __nv_bfloat16* xr = X_bf16 + static_cast<size_t>(off) * K;
        __nv_bfloat16*       yr = Y_bf16 + static_cast<size_t>(off) * N;
        const __nv_bfloat16* rr = residual ? (residual + static_cast<size_t>(off) * N) : nullptr;
        if (sk == 1) {
            if (use_fp16_mma && N >= 8192 && (N % 32) == 0) {
                if (tc <= 8) {
                    fp8_e4m3_tc_decode_m32_cpasync_kernel<8><<<N / 32, 128, 0, stream>>>(
                        xr, W_fp8, W_sc, yr, tc, N, K, rr);
                } else {
                    fp8_e4m3_tc_decode_m32_cpasync_kernel<16><<<N / 32, 128, 0, stream>>>(
                        xr, W_fp8, W_sc, yr, tc, N, K, rr);
                }
            } else if (use_fp16_mma) {
                if (tc <= 8) {
                    fp8_e4m3_tc_decode_cpasync_kernel<false, 8, false, true><<<n_tiles, 128, 0, stream>>>(
                        xr, W_fp8, W_sc, yr, nullptr, nullptr, tc, N, K, K, rr);
                } else {
                    fp8_e4m3_tc_decode_cpasync_kernel<false, 16, false, true><<<n_tiles, 128, 0, stream>>>(
                        xr, W_fp8, W_sc, yr, nullptr, nullptr, tc, N, K, K, rr);
                }
            } else {
                if (tc <= 8) {
                    fp8_e4m3_tc_decode_cpasync_kernel<false, 8, false, false><<<n_tiles, 128, 0, stream>>>(
                        xr, W_fp8, W_sc, yr, nullptr, nullptr, tc, N, K, K, rr);
                } else {
                    fp8_e4m3_tc_decode_cpasync_kernel<false, 16, false, false><<<n_tiles, 128, 0, stream>>>(
                        xr, W_fp8, W_sc, yr, nullptr, nullptr, tc, N, K, K, rr);
                }
            }
        } else if (splitk_done != nullptr && n_tiles <= 256) {
            if (use_fp16_mma) {
                if (tc <= 8) {
                    fp8_e4m3_tc_decode_cpasync_kernel<true, 8, true, true><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                        xr, W_fp8, W_sc, yr, splitk_buf, splitk_done, tc, N, K, k_per_split, rr);
                } else {
                    fp8_e4m3_tc_decode_cpasync_kernel<true, 16, true, true><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                        xr, W_fp8, W_sc, yr, splitk_buf, splitk_done, tc, N, K, k_per_split, rr);
                }
            } else {
                if (tc <= 8) {
                    fp8_e4m3_tc_decode_cpasync_kernel<true, 8, true, false><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                        xr, W_fp8, W_sc, yr, splitk_buf, splitk_done, tc, N, K, k_per_split, rr);
                } else {
                    fp8_e4m3_tc_decode_cpasync_kernel<true, 16, true, false><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                        xr, W_fp8, W_sc, yr, splitk_buf, splitk_done, tc, N, K, k_per_split, rr);
                }
            }
        } else {
            if (use_fp16_mma) {
                if (tc <= 8) {
                    fp8_e4m3_tc_decode_cpasync_kernel<true, 8, false, true><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                        xr, W_fp8, W_sc, yr, splitk_buf, nullptr, tc, N, K, k_per_split, rr);
                } else {
                    fp8_e4m3_tc_decode_cpasync_kernel<true, 16, false, true><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                        xr, W_fp8, W_sc, yr, splitk_buf, nullptr, tc, N, K, k_per_split, rr);
                }
            } else {
                if (tc <= 8) {
                    fp8_e4m3_tc_decode_cpasync_kernel<true, 8, false, false><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                        xr, W_fp8, W_sc, yr, splitk_buf, nullptr, tc, N, K, k_per_split, rr);
                } else {
                    fp8_e4m3_tc_decode_cpasync_kernel<true, 16, false, false><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                        xr, W_fp8, W_sc, yr, splitk_buf, nullptr, tc, N, K, k_per_split, rr);
                }
            }
            const int tot4 = tc * (N >> 2);
            fp8_splitk_reduce_scale_vec4_kernel<<<(tot4 + 255) / 256, 256, 0, stream>>>(
                splitk_buf, W_sc, yr, sk, tc, N, rr);
        }
    }
}

inline void launch_fp8_e4m3_gemm_prefill(
    const __nv_bfloat16* X_bf16,
    const uint8_t*       W_fp8,
    const float*         W_sc,
    __nv_bfloat16*       Y_bf16,
    int T, int N, int K,
    cudaStream_t stream,
    uint8_t* x_fp8_buf,
    float*   x_sc_buf,
    bool x_already_fp8,
    const __nv_bfloat16* residual
) {
    if (T <= 0 || N <= 0 || K <= 0) return;

    // A/B fallback to BF16-act m16n8k16 if env override set or no scratch buffers supplied
    if (optc_fp8_prefill_bf16act() || x_fp8_buf == nullptr || x_sc_buf == nullptr || (N % 64) != 0 || (K % 64) != 0) {
        launch_fp8_e4m3_gemm_decode(X_bf16, W_fp8, W_sc, Y_bf16, T, N, K, stream, nullptr, nullptr, true, nullptr, nullptr, false, residual);
        return;
    }

    const bool use_fp16_acc = optc_fp8_prefill_fp16_accum();
    const bool use_k256     = use_fp16_acc && optc_fp8_prefill_k256_promote() && ((K % 256) == 0);
    const bool use_st_cs    = optc_fp8_prefill_st_cs();
    const bool use_x_ca     = optc_fp8_prefill_x_cp_ca();
    const int  num_m128     = (T + 127) / 128;
    const bool smalln_takes = use_fp16_acc && optc_fp8_prefill_smalln_h3() && T >= 1024 && N <= 2048 && ((N % 64) == 0);
    const bool use_u3       = optc_fp8_prefill_u3() && use_fp16_acc && use_k256 && !smalln_takes
                           && T >= 2048 && ((N % 128) == 0) && (((N / 128) * num_m128) >= 128);
    if (!x_already_fp8) {
        float act_max = use_k256 ? 3.5f : (use_fp16_acc ? 7.0f : 448.0f);
        if (use_u3 && !optc_fp8_prefill_u3_safe_promo() && optc_fp8_prefill_u3_mode() != 4 && optc_fp8_prefill_u3_mode() != 5) {
            const float u3_base = optc_fp8_prefill_u3_act_max();
            if (K >= 8192)     act_max = (u3_base * 0.25f < 0.25f) ? u3_base * 0.25f : 0.25f;
            else if (K > 2048) act_max = (u3_base * 0.5f  < 0.5f)  ? u3_base * 0.5f  : 0.5f;
            else               act_max = u3_base;
        }
        launch_fp8_quantize_bf16_pertok(
            X_bf16, x_fp8_buf, x_sc_buf, T, K, 1.0f / act_max, stream);
    }

    // Wave U3/V1: Blackwell sm_120a Cand-E 2/3-CTA/SM FP8-E4M3 Prefill TC
    if (use_u3) {
        if (launch_fp8_e4m3_prefill_u3(
                x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K,
                use_k256, use_st_cs, residual, stream, -1, x_already_fp8)) {
            return;
        }
    }

    const bool use_f4_bm128 = optc_fp8_prefill_bm128();
    const bool use_bm128_lg = optc_fp8_prefill_bm128_large();

    // Wave H3A Target 2: High-occupancy 4-warp Small-N FP16-accum path (`N <= 2048, T >= 1024`)
    // Eliminates 1.51w/3.01w tail waste of 2-CTA/SM `4w_bm128` on `shared_gate_up`, `qsa.kv`, `gdn.out`, `qsa.o`, `shared_down`!
    if (use_fp16_acc && optc_fp8_prefill_smalln_h3() && T >= 1024 && N <= 2048 && ((N % 64) == 0)) {
        const int mode = optc_fp8_prefill_smalln_mode();
        // Keep <= 16 MiB outputs (shared_gate_up, qsa.kv) L2-hot for immediate consumer; stream >= 32 MiB outputs (`st.cs`).
        const bool small_st_cs = use_st_cs && (static_cast<size_t>(T) * static_cast<size_t>(N) * 2ULL >= (32ULL << 20));
        auto launch_small = [&]<int BN_T, int BM_T>() {
            const dim3 grid_s(N / BN_T, (T + BM_T - 1) / BM_T);
            if (use_k256 && small_st_cs) {
                fp8_e4m3_tc_prefill_m16n8k32_4w_small_fp16_kernel<BN_T, BM_T, true, true><<<grid_s, 128, 0, stream>>>(
                    x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            } else if (use_k256) {
                fp8_e4m3_tc_prefill_m16n8k32_4w_small_fp16_kernel<BN_T, BM_T, true, false><<<grid_s, 128, 0, stream>>>(
                    x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            } else if (small_st_cs) {
                fp8_e4m3_tc_prefill_m16n8k32_4w_small_fp16_kernel<BN_T, BM_T, false, true><<<grid_s, 128, 0, stream>>>(
                    x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            } else {
                fp8_e4m3_tc_prefill_m16n8k32_4w_small_fp16_kernel<BN_T, BM_T, false, false><<<grid_s, 128, 0, stream>>>(
                    x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            }
        };
        if (mode == 0 && (N % 128) == 0) {
            launch_small.template operator()<128, 64>();
        } else if (mode == 2) {
            launch_small.template operator()<64, 64>();
        } else {
            launch_small.template operator()<64, 128>();
        }
        return;
    }

    const bool pick_bm128 = ((N % 128) == 0) && (
        (use_bm128_lg && T >= 2048 && ((N / 128) * num_m128) >= 512)
        || (use_f4_bm128 && T >= 256 && ((N / 128) * num_m128) >= 170)
    );
    if (pick_bm128) {
        if (use_fp16_acc) {
            const dim3 grid128(N / 128, num_m128);
            if (use_x_ca) {
                if (use_k256 && use_st_cs) {
                    fp8_e4m3_tc_prefill_m16n8k32_4w_bm128_fp16_kernel<true, true, true><<<grid128, 128, 0, stream>>>(
                        x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
                } else if (use_k256) {
                    fp8_e4m3_tc_prefill_m16n8k32_4w_bm128_fp16_kernel<true, false, true><<<grid128, 128, 0, stream>>>(
                        x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
                } else if (use_st_cs) {
                    fp8_e4m3_tc_prefill_m16n8k32_4w_bm128_fp16_kernel<false, true, true><<<grid128, 128, 0, stream>>>(
                        x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
                } else {
                    fp8_e4m3_tc_prefill_m16n8k32_4w_bm128_fp16_kernel<false, false, true><<<grid128, 128, 0, stream>>>(
                        x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
                }
            } else {
                if (use_k256 && use_st_cs) {
                    fp8_e4m3_tc_prefill_m16n8k32_4w_bm128_fp16_kernel<true, true, false><<<grid128, 128, 0, stream>>>(
                        x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
                } else if (use_k256) {
                    fp8_e4m3_tc_prefill_m16n8k32_4w_bm128_fp16_kernel<true, false, false><<<grid128, 128, 0, stream>>>(
                        x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
                } else if (use_st_cs) {
                    fp8_e4m3_tc_prefill_m16n8k32_4w_bm128_fp16_kernel<false, true, false><<<grid128, 128, 0, stream>>>(
                        x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
                } else {
                    fp8_e4m3_tc_prefill_m16n8k32_4w_bm128_fp16_kernel<false, false, false><<<grid128, 128, 0, stream>>>(
                        x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
                }
            }
        } else {
            fp8_e4m3_tc_prefill_m16n8k32_kernel<128, 128><<<dim3(N / 128, num_m128), 256, 0, stream>>>(
                x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
        }
        return;
    }

    const int num_m = (T + 63) / 64;
    const int min_bn128_ctas = use_f4_bm128 ? 170 : 128;
    const bool use_bn128 = ((N % 128) == 0) && (((N / 128) * num_m) >= min_bn128_ctas);
    if (use_fp16_acc) {
        const bool bm64_st_cs = use_st_cs && (static_cast<size_t>(T) * static_cast<size_t>(N) * 2ULL >= (16ULL << 20));
        if (use_bn128) {
            if (use_k256 && bm64_st_cs) {
                fp8_e4m3_tc_prefill_m16n8k32_fp16_kernel<128, 64, true, true><<<dim3(N / 128, num_m), 256, 0, stream>>>(
                    x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            } else if (use_k256) {
                fp8_e4m3_tc_prefill_m16n8k32_fp16_kernel<128, 64, true, false><<<dim3(N / 128, num_m), 256, 0, stream>>>(
                    x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            } else if (bm64_st_cs) {
                fp8_e4m3_tc_prefill_m16n8k32_fp16_kernel<128, 64, false, true><<<dim3(N / 128, num_m), 256, 0, stream>>>(
                    x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            } else {
                fp8_e4m3_tc_prefill_m16n8k32_fp16_kernel<128, 64, false, false><<<dim3(N / 128, num_m), 256, 0, stream>>>(
                    x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            }
        } else {
            if (use_k256 && bm64_st_cs) {
                fp8_e4m3_tc_prefill_m16n8k32_fp16_kernel<64, 64, true, true><<<dim3(N / 64, num_m), 256, 0, stream>>>(
                    x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            } else if (use_k256) {
                fp8_e4m3_tc_prefill_m16n8k32_fp16_kernel<64, 64, true, false><<<dim3(N / 64, num_m), 256, 0, stream>>>(
                    x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            } else if (bm64_st_cs) {
                fp8_e4m3_tc_prefill_m16n8k32_fp16_kernel<64, 64, false, true><<<dim3(N / 64, num_m), 256, 0, stream>>>(
                    x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            } else {
                fp8_e4m3_tc_prefill_m16n8k32_fp16_kernel<64, 64, false, false><<<dim3(N / 64, num_m), 256, 0, stream>>>(
                    x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            }
        }
    } else {
        if (use_bn128) {
            fp8_e4m3_tc_prefill_m16n8k32_kernel<128, 64><<<dim3(N / 128, num_m), 256, 0, stream>>>(
                x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
        } else {
            fp8_e4m3_tc_prefill_m16n8k32_kernel<64, 64><<<dim3(N / 64, num_m), 256, 0, stream>>>(
                x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, T, N, K, residual);
        }
    }
}

// Phase 2 D1c Iter-3: Split-K BN=32 High-Occupancy FP8 Dense TC Kernel for `T in [17..64], N <= 2048`
//   - Replaces 16-CTA (`N=1024`) and 32-CTA (`N=2048`) prefill launches on 170 SMs with 128-256 CTAs!
//   - 4 warps (128T), 3-stage cp.async, 18 KiB SMEM (5 CTAs/SM!), self-resetting turnstile on `splitk_done`.
//   - Fits 100% inside existing `dDenseSplitK_main/aux` (SK * T * N <= 262,144 <= 327,680 floats; 0 extra VRAM!).
#ifndef OPTC_D1C_ENV_PARSE_HELPER_DEFINED
#define OPTC_D1C_ENV_PARSE_HELPER_DEFINED
inline bool optc_d1c_parse_env_bool(const char* name, bool default_val) noexcept {
    const char* e = std::getenv(name);
    if (!e) return default_val;
    while (*e == ' ' || *e == '\t' || *e == '\r' || *e == '\n') ++e;
    const char* end = e;
    while (*end && *end != ' ' && *end != '\t' && *end != '\r' && *end != '\n') ++end;
    const char* tail = end;
    while (*tail == ' ' || *tail == '\t' || *tail == '\r' || *tail == '\n') ++tail;
    if (end == e || *tail != '\0') return default_val;
    const size_t len = static_cast<size_t>(end - e);
    auto eq_ci = [&](const char* lit, size_t n) noexcept -> bool {
        if (len != n) return false;
        for (size_t i = 0; i < n; ++i) {
            char c = e[i];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c != lit[i]) return false;
        }
        return true;
    };
    if (eq_ci("0", 1) || eq_ci("false", 5) || eq_ci("off", 3) || eq_ci("no", 2) || eq_ci("f", 1) || eq_ci("n", 1)) return false;
    if (eq_ci("1", 1) || eq_ci("true", 4)  || eq_ci("on", 2)  || eq_ci("yes", 3) || eq_ci("t", 1) || eq_ci("y", 1)) return true;
    return default_val;
}
#endif

inline bool optc_d1c_fp8_sk() noexcept {
    static const bool enabled = optc_d1c_parse_env_bool("OPTC_QWEN4_D1C_FP8_SK", true);
    return enabled;
}

template <bool K256_PROMOTE = false>
__global__ __launch_bounds__(128, 4)
void fp8_e4m3_tc_b64_sk_kernel(
    const uint8_t*       __restrict__ X_fp8,       // [T, K] E4M3FN
    const float*         __restrict__ X_sc,        // [T] FP32
    const uint8_t*       __restrict__ W_fp8,       // [N, K] E4M3FN
    const float*         __restrict__ W_sc,        // [N] FP32
    __nv_bfloat16*       __restrict__ Y_bf16,      // [T, N] BF16
    float*               __restrict__ splitk_buf,  // [N/32, SK, T, 32] FP32
    uint32_t*            __restrict__ splitk_done, // [N/32] zero-init, self-resetting
    int T, int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    constexpr int STAGES  = 3;
    constexpr int BN_TILE = 32;
    constexpr int BM_TILE = 64;
    constexpr int RN_IT   = 2; // 2 x 16 = 32 N-cols per warp
    constexpr int TM_IT   = 2; // 2 x 8  = 16 M-rows per warp
    constexpr int M_PER_W = TM_IT * 8;

    const int n_tile   = static_cast<int>(blockIdx.x);
    const int row_base = n_tile * BN_TILE;
    if (row_base >= N) return;

    const int sk_id      = static_cast<int>(blockIdx.y);
    const int SK         = static_cast<int>(gridDim.y);
    const int n_kb_total = K >> 6;
    const int kb_beg     = (sk_id * n_kb_total) / SK;
    const int kb_end     = ((sk_id + 1) * n_kb_total) / SK;
    const int n_kb_loc   = kb_end - kb_beg;

    const int tid  = threadIdx.x; // 0..127 (4 warps)
    const int wt   = tid >> 5;    // 0..3 -> 16 tokens each
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    union alignas(16) ShMem {
        struct {
            uint8_t w[STAGES][BN_TILE][64]; //  6,144 B
            uint8_t x[STAGES][BM_TILE][64]; // 12,288 B
        } k;
        float p[BM_TILE][BN_TILE + 4];      //  9,216 B
    };
    __shared__ alignas(16) ShMem sh;
    __shared__ int sh_is_last;

    float    tot[RN_IT][TM_IT][4];
    uint32_t hacc[RN_IT][TM_IT][2];
    #pragma unroll
    for (int rn = 0; rn < RN_IT; ++rn) {
        #pragma unroll
        for (int tm = 0; tm < TM_IT; ++tm) {
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;
            hacc[rn][tm][0] = hacc[rn][tm][1] = 0u;
        }
    }

    const int r0_ld  = tid >> 2; // 0..31
    const int c16_ld = tid & 3;  // 0..3
    const int sc_w   = c16_ld ^ ((r0_ld >> 1) & 3);
    const int tg0    = r0_ld;
    const int tg1    = r0_ld + 32;
    const int tg0_s  = (tg0 < T) ? tg0 : (T - 1);
    const int tg1_s  = (tg1 < T) ? tg1 : (T - 1);
    const int bx0    = (tg0 < T) ? 16 : 0;
    const int bx1    = (tg1 < T) ? 16 : 0;

    auto issue_stage = [&](int stage, int kb) {
        const int k0 = kb << 6;
        fp8_cp_async_cg_16_l2_256b(
            &sh.k.w[stage][r0_ld][sc_w << 4],
            W_fp8 + static_cast<size_t>(row_base + r0_ld) * K + k0 + (c16_ld << 4));
        fp8_cp_async_cg_16_pred(
            &sh.k.x[stage][tg0][sc_w << 4],
            X_fp8 + static_cast<size_t>(tg0_s) * K + k0 + (c16_ld << 4),
            bx0);
        fp8_cp_async_cg_16_pred(
            &sh.k.x[stage][tg1][sc_w << 4],
            X_fp8 + static_cast<size_t>(tg1_s) * K + k0 + (c16_ld << 4),
            bx1);
        fp8_cp_async_commit();
    };

    if (n_kb_loc > 0) {
        issue_stage(0, kb_beg);
        if (n_kb_loc > 1) {
            issue_stage(1, kb_beg + 1);
            fp8_cp_async_wait<1>();
        } else {
            fp8_cp_async_wait<0>();
        }
        __syncthreads();

        int cur = 0;
        int pf  = 2;
        #pragma unroll 1
        for (int ki = 0; ki < n_kb_loc; ++ki) {
            const int pf_ki = ki + 2;
            if (pf_ki < n_kb_loc) {
                issue_stage(pf, kb_beg + pf_ki);
            }

            #pragma unroll
            for (int k32 = 0; k32 < 2; ++k32) {
                const int c16_a = (k32 << 1) + (lane >> 4);
                const int c16_b = (k32 << 1) + ((lane >> 3) & 1);

                uint32_t b0[TM_IT], b1[TM_IT];
                #pragma unroll
                for (int tm = 0; tm < TM_IT; ++tm) {
                    const int xr = wt * M_PER_W + tm * 8 + (lane & 7);
                    const uint32_t ax = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh.k.x[cur][xr][(c16_b ^ ((xr >> 1) & 3)) << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                 : "=r"(b0[tm]), "=r"(b1[tm]) : "r"(ax));
                }

                #pragma unroll
                for (int rn = 0; rn < RN_IT; ++rn) {
                    const int wr = rn * 16 + (lane & 15);
                    uint32_t a0, a1, a2, a3;
                    const uint32_t aw = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh.k.w[cur][wr][(c16_a ^ ((wr >> 1) & 3)) << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                    #pragma unroll
                    for (int tm = 0; tm < TM_IT; ++tm) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                            "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                            : "+r"(hacc[rn][tm][0]), "+r"(hacc[rn][tm][1])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[tm]), "r"(b1[tm]));
                    }
                }
            }

            constexpr int PROMO_MASK = K256_PROMOTE ? 3 : 1;
            if (((ki + 1) & PROMO_MASK) == 0 || (ki + 1) == n_kb_loc) {
                #pragma unroll
                for (int rn = 0; rn < RN_IT; ++rn) {
                    #pragma unroll
                    for (int tm = 0; tm < TM_IT; ++tm) {
                        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[rn][tm][0]));
                        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[rn][tm][1]));
                        tot[rn][tm][0] += f01.x;
                        tot[rn][tm][1] += f01.y;
                        tot[rn][tm][2] += f23.x;
                        tot[rn][tm][3] += f23.y;
                        hacc[rn][tm][0] = 0u;
                        hacc[rn][tm][1] = 0u;
                    }
                }
            }

            if (ki + 1 < n_kb_loc) {
                if (pf_ki < n_kb_loc) fp8_cp_async_wait<1>();
                else                  fp8_cp_async_wait<0>();
                __syncthreads();
                cur = (cur == 2) ? 0 : (cur + 1);
                pf  = (pf  == 2) ? 0 : (pf  + 1);
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int rn = 0; rn < RN_IT; ++rn) {
        const int c0 = rn * 16 + g;
        const int c1 = c0 + 8;
        #pragma unroll
        for (int tm = 0; tm < TM_IT; ++tm) {
            const int lt = wt * M_PER_W + tm * 8 + t * 2;
            sh.p[lt + 0][c0] = tot[rn][tm][0];
            sh.p[lt + 1][c0] = tot[rn][tm][1];
            sh.p[lt + 0][c1] = tot[rn][tm][2];
            sh.p[lt + 1][c1] = tot[rn][tm][3];
        }
    }
    __syncthreads();

    if (SK == 1) {
        const int sr0 = tid >> 2;      // 0..31
        const int sc0 = (tid & 3) * 8; // 0, 8, 16, 24
        float wsc[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) wsc[q] = __ldg(W_sc + row_base + sc0 + q);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int lr = sr0 + p * 32;
            if (lr >= T) continue;
            const float xsc = __ldg(X_sc + lr);
            const float4 v0 = *reinterpret_cast<const float4*>(&sh.p[lr][sc0]);
            const float4 v1 = *reinterpret_cast<const float4*>(&sh.p[lr][sc0 + 4]);
            uint4 out_u4;
            auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
            ob[0] = __floats2bfloat162_rn(v0.x * wsc[0] * xsc, v0.y * wsc[1] * xsc);
            ob[1] = __floats2bfloat162_rn(v0.z * wsc[2] * xsc, v0.w * wsc[3] * xsc);
            ob[2] = __floats2bfloat162_rn(v1.x * wsc[4] * xsc, v1.y * wsc[5] * xsc);
            ob[3] = __floats2bfloat162_rn(v1.z * wsc[6] * xsc, v1.w * wsc[7] * xsc);
            const size_t dst_off = static_cast<size_t>(lr) * N + row_base + sc0;
            if (residual != nullptr) {
                const uint4 r = *reinterpret_cast<const uint4*>(residual + dst_off);
                const auto* rv = reinterpret_cast<const __nv_bfloat162*>(&r);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 fv = __bfloat1622float2(ob[q]);
                    const float2 fr = __bfloat1622float2(rv[q]);
                    ob[q] = __floats2bfloat162_rn(fv.x + fr.x, fv.y + fr.y);
                }
            }
            *reinterpret_cast<uint4*>(Y_bf16 + dst_off) = out_u4;
        }
        return;
    }

    // Write [T, 32] FP32 partial to splitk_buf[n_tile, sk_id, lr, c4]
    const size_t part_base = (static_cast<size_t>(n_tile) * SK + sk_id) * static_cast<size_t>(T) * BN_TILE;
    const int pr0 = tid >> 3;      // 0..15
    const int pc4 = (tid & 7) * 4; // 0, 4, ..., 28
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int lr = pr0 + p * 16;
        if (lr < T) {
            const float4 v = *reinterpret_cast<const float4*>(&sh.p[lr][pc4]);
            float* dst = splitk_buf + part_base + static_cast<size_t>(lr) * BN_TILE + pc4;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
            *reinterpret_cast<float4*>(dst) = v;
#endif
        }
    }
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        const uint32_t prev = atomicAdd(&splitk_done[n_tile], 1u);
        sh_is_last = (prev + 1u == static_cast<uint32_t>(SK)) ? 1 : 0;
        if (sh_is_last) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&splitk_done[n_tile]), "r"(0u) : "memory");
#else
            splitk_done[n_tile] = 0u;
#endif
        }
    }
    __syncthreads();
    if (!sh_is_last) return;

    // Last CTA reduces SK partials -> scales -> optional residual -> coalesced uint4 BF16 store
    const size_t tile_base = static_cast<size_t>(n_tile) * SK * static_cast<size_t>(T) * BN_TILE;
    const size_t sk_stride = static_cast<size_t>(T) * BN_TILE;
    const int sr0 = tid >> 2;      // 0..31
    const int sc0 = (tid & 3) * 8; // 0, 8, 16, 24
    float wsc[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) wsc[q] = __ldg(W_sc + row_base + sc0 + q);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = sr0 + p * 32;
        if (lr >= T) continue;
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const size_t off0 = tile_base + static_cast<size_t>(lr) * BN_TILE + sc0;
        for (int s = 0; s < SK; ++s) {
            float4 v0, v1;
            if (s == sk_id) {
                v0 = *reinterpret_cast<const float4*>(&sh.p[lr][sc0]);
                v1 = *reinterpret_cast<const float4*>(&sh.p[lr][sc0 + 4]);
            } else {
                const float* p0 = splitk_buf + off0 + static_cast<size_t>(s) * sk_stride;
                const float* p1 = p0 + 4;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(v0.x), "=f"(v0.y), "=f"(v0.z), "=f"(v0.w) : "l"(p0));
                asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(v1.x), "=f"(v1.y), "=f"(v1.z), "=f"(v1.w) : "l"(p1));
#else
                v0 = *reinterpret_cast<const float4*>(p0);
                v1 = *reinterpret_cast<const float4*>(p1);
#endif
            }
            a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
            a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
        }
        const float xsc = __ldg(X_sc + lr);
        uint4 out_u4;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
        ob[0] = __floats2bfloat162_rn(a0.x * wsc[0] * xsc, a0.y * wsc[1] * xsc);
        ob[1] = __floats2bfloat162_rn(a0.z * wsc[2] * xsc, a0.w * wsc[3] * xsc);
        ob[2] = __floats2bfloat162_rn(a1.x * wsc[4] * xsc, a1.y * wsc[5] * xsc);
        ob[3] = __floats2bfloat162_rn(a1.z * wsc[6] * xsc, a1.w * wsc[7] * xsc);
        const size_t dst_off = static_cast<size_t>(lr) * N + row_base + sc0;
        if (residual != nullptr) {
            const uint4 r = *reinterpret_cast<const uint4*>(residual + dst_off);
            const auto* rv = reinterpret_cast<const __nv_bfloat162*>(&r);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 fv = __bfloat1622float2(ob[q]);
                const float2 fr = __bfloat1622float2(rv[q]);
                ob[q] = __floats2bfloat162_rn(fv.x + fr.x, fv.y + fr.y);
            }
        }
        *reinterpret_cast<uint4*>(Y_bf16 + dst_off) = out_u4;
    }
}

// Unified Dense FP8 Entry Point (dispatches Decode T<=16 vs Prefill T>=17 cleanly!)
inline void launch_fp8_e4m3_dense_linear(
    const __nv_bfloat16* X_bf16,
    const uint8_t*       W_fp8,
    const float*         W_sc,
    __nv_bfloat16*       Y_bf16,
    int T, int N, int K,
    cudaStream_t stream = nullptr,
    float*    splitk_buf  = nullptr,
    uint32_t* splitk_done = nullptr,
    bool force_tc_t1 = false,
    uint8_t* x_fp8_buf = nullptr,
    float*   x_sc_buf  = nullptr,
    bool x_already_fp8 = false,
    const __nv_bfloat16* residual = nullptr,
    bool allow_small_n_sk = false
) {
    // Phase 2 D1c Iter-3/4: Split-K BN=32 FP8 TC for critical-path small-N batched decode (T=17..64, N<=2048, K>=1024)
    if (allow_small_n_sk && T >= 17 && T <= 64 && !force_tc_t1 && !optc_fp8_prefill_bf16act()
        && optc_d1c_fp8_sk() && optc_fp8_prefill_fp16_accum()
        && x_fp8_buf != nullptr && x_sc_buf != nullptr
        && splitk_buf != nullptr && splitk_done != nullptr
        && N <= 2048 && (N % 32) == 0 && K >= 1024 && (K % 64) == 0) {
        const int n_tiles = N / 32; // <= 64 <= 256 (dSplitKDone cap)
        const int max_sk_buf = 262144 / (T * N);
        const int max_sk_k   = K / 128;
        const int max_sk_cta = 256 / n_tiles;
        int sk = max_sk_buf;
        if (sk > max_sk_k)   sk = max_sk_k;
        if (sk > max_sk_cta) sk = max_sk_cta;
        if (sk >= 2) {
            const bool use_k256 = optc_fp8_prefill_k256_promote() && ((K % 256) == 0);
            if (!x_already_fp8) {
                const float act_max = use_k256 ? 3.5f : 7.0f;
                fp8_quantize_bf16_pertok_kernel<<<T, 256, 0, stream>>>(
                    X_bf16, x_fp8_buf, x_sc_buf, T, K, 1.0f / act_max);
            }
            if (use_k256) {
                fp8_e4m3_tc_b64_sk_kernel<true><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                    x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, splitk_buf, splitk_done, T, N, K, residual);
            } else {
                fp8_e4m3_tc_b64_sk_kernel<false><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                    x_fp8_buf, x_sc_buf, W_fp8, W_sc, Y_bf16, splitk_buf, splitk_done, T, N, K, residual);
            }
            return;
        }
    }
    if (T >= 17 && !force_tc_t1 && !optc_fp8_prefill_bf16act() && x_fp8_buf != nullptr && x_sc_buf != nullptr
        && (N % 64) == 0 && (K % 64) == 0) {
        launch_fp8_e4m3_gemm_prefill(X_bf16, W_fp8, W_sc, Y_bf16, T, N, K, stream, x_fp8_buf, x_sc_buf, x_already_fp8, residual);
    } else {
        launch_fp8_e4m3_gemm_decode(X_bf16, W_fp8, W_sc, Y_bf16, T, N, K, stream, splitk_buf, splitk_done, force_tc_t1, x_fp8_buf, x_sc_buf, x_already_fp8, residual);
    }
}

// ============================================================================
// 3A) Fused Dynamic HC FP8-E4M3 — T = 1 Streaming Decode Kernels
// ============================================================================
__global__ __launch_bounds__(256, 4)
void hc_down_inj_fp8_t1_kernel(
    const __nv_bfloat16* __restrict__ X_norm,    // [1, H4]
    const uint8_t*       __restrict__ W_down_fp8,// [R, H4]
    const float*         __restrict__ W_down_sc, // [R]
    const __nv_bfloat16* __restrict__ W_inj,     // [4, H4] or nullptr
    __nv_bfloat16*       __restrict__ M_down,    // [1, R]
    float*               __restrict__ Inj_out,   // [1, 4] or nullptr
    int H4, int R
) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float acc = 0.0f;
    if (row < R) {
        const uint8_t* w_row = W_down_fp8 + static_cast<size_t>(row) * H4;
        for (int i = tid * 16; i < H4; i += 256 * 16) {
            const uint4 w4  = ldg_stream_u4(reinterpret_cast<const uint4*>(w_row + i), l2_pol);
            const uint4 x4a = *reinterpret_cast<const uint4*>(X_norm + i);
            const uint4 x4b = *reinterpret_cast<const uint4*>(X_norm + i + 8);
            const __nv_bfloat162* xa = reinterpret_cast<const __nv_bfloat162*>(&x4a);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x4b);
            const uint32_t wu[4] = {w4.x, w4.y, w4.z, w4.w};
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] & 0xFFFFu));
                const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] >> 16));
                const float2 xf0 = __bfloat1622float2(xa[p * 2 + 0]);
                const float2 xf1 = __bfloat1622float2(xa[p * 2 + 1]);
                acc = fmaf(wf0.x, xf0.x, acc); acc = fmaf(wf0.y, xf0.y, acc);
                acc = fmaf(wf1.x, xf1.x, acc); acc = fmaf(wf1.y, xf1.y, acc);
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[2 + p] & 0xFFFFu));
                const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[2 + p] >> 16));
                const float2 xf0 = __bfloat1622float2(xb[p * 2 + 0]);
                const float2 xf1 = __bfloat1622float2(xb[p * 2 + 1]);
                acc = fmaf(wf0.x, xf0.x, acc); acc = fmaf(wf0.y, xf0.y, acc);
                acc = fmaf(wf1.x, xf1.x, acc); acc = fmaf(wf1.y, xf1.y, acc);
            }
        }
    } else if (W_inj != nullptr && (row - R) < 4) {
        const __nv_bfloat16* w_row = W_inj + static_cast<size_t>(row - R) * H4;
        for (int i = tid * 8; i < H4; i += 256 * 8) {
            const uint4 wraw = ldg_stream_u4(reinterpret_cast<const uint4*>(w_row + i), l2_pol);
            const uint4 xraw = *reinterpret_cast<const uint4*>(X_norm + i);
            const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
            const __nv_bfloat162* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 wf = __bfloat1622float2(wv[p]);
                const float2 xf = __bfloat1622float2(xv[p]);
                acc = fmaf(wf.x, xf.x, acc);
                acc = fmaf(wf.y, xf.y, acc);
            }
        }
    } else {
        return;
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    __shared__ float sh_red[8];
    if (lane == 0) sh_red[warp] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sh_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) {
            if (row < R) {
                const float scaled = v * __ldg(W_down_sc + row) * 0.25f;
                M_down[row] = __float2bfloat16(scaled / (1.0f + __expf(-scaled)));
            } else if (Inj_out != nullptr) {
                Inj_out[row - R] = v * 0.25f;
            }
        }
    }
}

// T = 1 Streaming HC-Up + Sigmoid-Gated Stream Mix -> Y_out (NO WHT-64!)
// Grid: H / 4 CTAs (512 CTAs @ H=2048), Block: 256 threads = 16 half-warps (4 channels x 4 streams!)
__global__ __launch_bounds__(256, 4)
void hc_up_mix_fp8_t1_kernel(
    const __nv_bfloat16* __restrict__ M_down,   // [1, R]
    const uint8_t*       __restrict__ W_up_fp8, // [4H, R]
    const float*         __restrict__ W_up_sc,  // [4H]
    const __nv_bfloat16* __restrict__ X_norm,   // [1, 4H]
    __nv_bfloat16*       __restrict__ Y_out,    // [1, H]
    int H, int R
) {
    const int ch_base = blockIdx.x * 4;
    if (ch_base >= H) return;
    const int tid  = threadIdx.x; // 256 threads = 16 half-warps
    const int hw   = tid >> 4;    // 0..15 -> 4 channels x 4 streams
    const int ch_l = hw >> 2;     // 0..3
    const int s    = hw & 3;      // 0..3
    const int hl   = tid & 15;    // 0..15 within half-warp

    __shared__ alignas(16) __nv_bfloat16 sh_m[320];
    for (int i = tid; i < R; i += 256) sh_m[i] = M_down[i];
    __syncthreads();

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const int row = s * H + ch_base + ch_l;
    const uint8_t* w_row = W_up_fp8 + static_cast<size_t>(row) * R;
    float acc = 0.0f;
    for (int k = hl * 16; k < R; k += 256) {
        const uint4 w4  = ldg_stream_u4(reinterpret_cast<const uint4*>(w_row + k), l2_pol);
        const uint4 m4a = *reinterpret_cast<const uint4*>(&sh_m[k]);
        const uint4 m4b = *reinterpret_cast<const uint4*>(&sh_m[k + 8]);
        const __nv_bfloat162* ma = reinterpret_cast<const __nv_bfloat162*>(&m4a);
        const __nv_bfloat162* mb = reinterpret_cast<const __nv_bfloat162*>(&m4b);
        const uint32_t wu[4] = {w4.x, w4.y, w4.z, w4.w};
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] & 0xFFFFu));
            const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] >> 16));
            const float2 mf0 = __bfloat1622float2(ma[p * 2 + 0]);
            const float2 mf1 = __bfloat1622float2(ma[p * 2 + 1]);
            acc = fmaf(wf0.x, mf0.x, acc); acc = fmaf(wf0.y, mf0.y, acc);
            acc = fmaf(wf1.x, mf1.x, acc); acc = fmaf(wf1.y, mf1.y, acc);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[2 + p] & 0xFFFFu));
            const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[2 + p] >> 16));
            const float2 mf0 = __bfloat1622float2(mb[p * 2 + 0]);
            const float2 mf1 = __bfloat1622float2(mb[p * 2 + 1]);
            acc = fmaf(wf0.x, mf0.x, acc); acc = fmaf(wf0.y, mf0.y, acc);
            acc = fmaf(wf1.x, mf1.x, acc); acc = fmaf(wf1.y, mf1.y, acc);
        }
    }

    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);

    __shared__ float sh_y[4][4]; // [ch_l][stream]
    if (hl == 0) {
        const float gate = 1.0f / (1.0f + __expf(-(acc * __ldg(W_up_sc + row))));
        sh_y[ch_l][s] = __bfloat162float(X_norm[row]) * gate;
    }
    __syncthreads();

    if (tid < 4) {
        const float sum = (sh_y[tid][0] + sh_y[tid][1] + sh_y[tid][2] + sh_y[tid][3]) * 0.25f;
        Y_out[ch_base + tid] = __float2bfloat16(sum);
    }
}

// ============================================================================
// 3B) Fused Dynamic HC FP8-E4M3 — Decode T = 1..16 Turnstile Split-K TC Kernels
//     - `hc_down_inj_fp8_tc_splitk_kernel`: 2-stage cp.async.cg + XOR swizzle,
//       Wave F4 1-inst FP16-MMA (`OPTC_FP8_DEC_FP16_MMA=1`) or BF16-MMA fallback,
//       self-resetting turnstile (NO epilogue launch!)
//     - `hc_up_mix_fp8_tc_kernel`: 0-bank-conflict XOR-swizzled W + padded FP16 sh_m +
//       1-inst FP16-MMA + fast `tanh.approx.f16x2` sigmoid -> direct Y_out (NO WHT-64!)
// ============================================================================
template <bool FULL_TILE = true, int T_MAX = 8, bool FP16_MMA = true>
__global__ __launch_bounds__(256, 3)
void hc_down_inj_fp8_tc_splitk_kernel(
    const __nv_bfloat16* __restrict__ X_norm,     // [nt, H4] BF16
    const uint8_t*       __restrict__ W_down_fp8, // [R, H4] E4M3FN
    const __nv_bfloat16* __restrict__ W_inj,      // [4, H4] BF16 or nullptr
    float*               __restrict__ partial,    // [SK, R_tot, nt]
    int H4, int R, int R_tot, int SK, int nt,
    const float*         __restrict__ W_down_sc,
    __nv_bfloat16*       __restrict__ M_down,
    float*               __restrict__ Inj_out,
    uint32_t*            __restrict__ sk_done
) {
    constexpr int N_TILES = T_MAX / 8;
    const int bx   = blockIdx.x;
    const int sk   = blockIdx.y;
    const int k_per_cta = H4 / SK;
    const int k_beg = sk * k_per_cta;
    const int k_end = k_beg + k_per_cta;
    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Optional last blockIdx.x == R/16 computes 4 BF16 W_inj rows in parallel!
    if (bx * 16 >= R) {
        if (W_inj == nullptr) return;
        if (warp < 4) {
            const int r = warp;
            const __nv_bfloat16* wr = W_inj + static_cast<size_t>(r) * H4;
            float acc[T_MAX];
            #pragma unroll
            for (int ti = 0; ti < T_MAX; ++ti) acc[ti] = 0.0f;
            for (int i = k_beg + lane * 8; i < k_end; i += 256) {
                const uint4 wraw = *reinterpret_cast<const uint4*>(wr + i);
                const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                const float2 w0 = __bfloat1622float2(wv[0]), w1 = __bfloat1622float2(wv[1]);
                const float2 w2 = __bfloat1622float2(wv[2]), w3 = __bfloat1622float2(wv[3]);
                #pragma unroll
                for (int ti = 0; ti < T_MAX; ++ti) {
                    if (FULL_TILE || ti < nt) {
                        const uint4 xraw = *reinterpret_cast<const uint4*>(X_norm + static_cast<size_t>(ti) * H4 + i);
                        const __nv_bfloat162* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                        const float2 x0 = __bfloat1622float2(xv[0]), x1 = __bfloat1622float2(xv[1]);
                        const float2 x2 = __bfloat1622float2(xv[2]), x3 = __bfloat1622float2(xv[3]);
                        acc[ti] = fmaf(x0.x, w0.x, acc[ti]); acc[ti] = fmaf(x0.y, w0.y, acc[ti]);
                        acc[ti] = fmaf(x1.x, w1.x, acc[ti]); acc[ti] = fmaf(x1.y, w1.y, acc[ti]);
                        acc[ti] = fmaf(x2.x, w2.x, acc[ti]); acc[ti] = fmaf(x2.y, w2.y, acc[ti]);
                        acc[ti] = fmaf(x3.x, w3.x, acc[ti]); acc[ti] = fmaf(x3.y, w3.y, acc[ti]);
                    }
                }
            }
            #pragma unroll
            for (int ti = 0; ti < T_MAX; ++ti) {
                if (FULL_TILE || ti < nt) {
                    float v = acc[ti];
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                    if (lane == 0) partial[(static_cast<size_t>(sk) * R_tot + (R + r)) * nt + ti] = v;
                }
            }
        }
        if (sk_done != nullptr) {
            __threadfence();
            __syncthreads();
            __shared__ int sh_is_last_inj;
            if (tid == 0) {
                uint32_t prev = atomicAdd(&sk_done[bx], 1u);
                sh_is_last_inj = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
                if (sh_is_last_inj) sk_done[bx] = 0u;
            }
            __syncthreads();
            if (sh_is_last_inj && Inj_out != nullptr && tid < 4 * T_MAX) {
                constexpr int TK_MASK = T_MAX - 1;
                constexpr int RR_SH   = (T_MAX == 16) ? 4 : 3;
                const int r = tid >> RR_SH, tk = tid & TK_MASK;
                if (FULL_TILE || tk < nt) {
                    float v = 0.0f;
                    for (int s = 0; s < SK; ++s) {
                        v += __ldcg(&partial[(static_cast<size_t>(s) * R_tot + (R + r)) * nt + tk]);
                    }
                    Inj_out[static_cast<size_t>(tk) * 4 + r] = v * 0.25f;
                }
            }
        }
        return;
    }

    const int r_base = bx * 16;
    const int g = lane >> 2, t = lane & 3;
    const int n_k = (k_end - k_beg) >> 8;

    union alignas(16) ShDown {
        struct {
            uint8_t       w[2][16][256];     //  8 KB
            __nv_bfloat16 x[2][T_MAX][256];  //  8 KB (T_MAX=8) or 16 KB (T_MAX=16)
        } k;
        struct {
            float sm[8][16][T_MAX];          //  4 KB or 8 KB
            int   is_last;
        } ep;
    };
    __shared__ alignas(16) ShDown sh;

    if (!FULL_TILE && nt < T_MAX) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            #pragma unroll
            for (int p = 0; p < N_TILES; ++p) {
                const int xr = (tid >> 5) + p * 8;
                if (xr >= nt) {
                    const int c16 = tid & 31;
                    *reinterpret_cast<uint4*>(&sh.k.x[s][xr][c16 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }

    auto issue_tile = [&](int stage, int k0) {
        const int wr     = tid >> 4;
        const int c16_w  = tid & 15;
        const int swz_wc = (c16_w ^ (wr & 7)) * 16;
        fp8_cp_async_cg_16_l2_256b(
            &sh.k.w[stage][wr][swz_wc],
            W_down_fp8 + static_cast<size_t>(r_base + wr) * H4 + k0 + c16_w * 16);

        #pragma unroll
        for (int p = 0; p < N_TILES; ++p) {
            const int xr = (tid >> 5) + p * 8;
            if (FULL_TILE || xr < nt) {
                const int c16_x  = tid & 31;
                const int swz_xc = (c16_x ^ (xr & 7)) * 8;
                fp8_cp_async_cg_16_l2_256b(
                    &sh.k.x[stage][xr][swz_xc],
                    X_norm + static_cast<size_t>(xr) * H4 + k0 + c16_x * 8);
            }
        }
        fp8_cp_async_commit();
    };

    float d[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;

    const int wk = warp * 32;
    if (n_k > 0) {
        issue_tile(0, k_beg);
        fp8_cp_async_wait<0>();
        __syncthreads();

        int cur = 0;
        for (int ki = 0; ki < n_k; ++ki) {
            const int nxt = cur ^ 1;
            if (ki + 1 < n_k) {
                issue_tile(nxt, k_beg + (ki + 1) * 256);
            }
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                const int kc    = wk + ks;
                const int sc_w  = ((kc >> 4) ^ g) * 16;
                const int c16_x = kc >> 3;
                const int sc_x0 = (c16_x ^ g) * 8;
                const int sc_x1 = ((c16_x + 1) ^ g) * 8;

                const uint16_t p0 = *reinterpret_cast<const uint16_t*>(&sh.k.w[cur][g][sc_w + t * 2]);
                const uint16_t p1 = *reinterpret_cast<const uint16_t*>(&sh.k.w[cur][g + 8][sc_w + t * 2]);
                const uint16_t p2 = *reinterpret_cast<const uint16_t*>(&sh.k.w[cur][g][sc_w + 8 + t * 2]);
                const uint16_t p3 = *reinterpret_cast<const uint16_t*>(&sh.k.w[cur][g + 8][sc_w + 8 + t * 2]);
                if constexpr (FP16_MMA) {
                    const uint32_t a0 = fp8_e4m3x2_to_f16x2_u32(p0);
                    const uint32_t a1 = fp8_e4m3x2_to_f16x2_u32(p1);
                    const uint32_t a2 = fp8_e4m3x2_to_f16x2_u32(p2);
                    const uint32_t a3 = fp8_e4m3x2_to_f16x2_u32(p3);
                    #pragma unroll
                    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                        const uint32_t b0 = fp8_bf16x2_to_f16x2_clamped_u32(
                            *reinterpret_cast<const uint32_t*>(&sh.k.x[cur][nt_i * 8 + g][sc_x0 + t * 2]));
                        const uint32_t b1 = fp8_bf16x2_to_f16x2_clamped_u32(
                            *reinterpret_cast<const uint32_t*>(&sh.k.x[cur][nt_i * 8 + g][sc_x1 + t * 2]));
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                        );
                    }
                } else {
                    const uint32_t a0 = fp8_e4m3x2_to_bf16x2_u32(p0);
                    const uint32_t a1 = fp8_e4m3x2_to_bf16x2_u32(p1);
                    const uint32_t a2 = fp8_e4m3x2_to_bf16x2_u32(p2);
                    const uint32_t a3 = fp8_e4m3x2_to_bf16x2_u32(p3);
                    #pragma unroll
                    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur][nt_i * 8 + g][sc_x0 + t * 2]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur][nt_i * 8 + g][sc_x1 + t * 2]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                        );
                    }
                }
            }
            if (ki + 1 < n_k) {
                fp8_cp_async_wait<0>();
                __syncthreads();
                cur = nxt;
            }
        }
    }

    __syncthreads(); // Finish reading sh.k before writing aliased sh.ep
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        sh.ep.sm[warp][g][nt_i * 8 + t * 2 + 0]     = d[nt_i][0];
        sh.ep.sm[warp][g][nt_i * 8 + t * 2 + 1]     = d[nt_i][1];
        sh.ep.sm[warp][g + 8][nt_i * 8 + t * 2 + 0] = d[nt_i][2];
        sh.ep.sm[warp][g + 8][nt_i * 8 + t * 2 + 1] = d[nt_i][3];
    }
    __syncthreads();

    if (tid < 16 * T_MAX) {
        constexpr int TK_MASK = T_MAX - 1;
        constexpr int RR_SH   = (T_MAX == 16) ? 4 : 3;
        const int rr = tid >> RR_SH, tk = tid & TK_MASK;
        if (FULL_TILE || tk < nt) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += sh.ep.sm[w][rr][tk];
            partial[(static_cast<size_t>(sk) * R_tot + (r_base + rr)) * nt + tk] = sum;
        }
    }
    if (sk_done != nullptr) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            uint32_t prev = atomicAdd(&sk_done[bx], 1u);
            sh.ep.is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
            if (sh.ep.is_last) sk_done[bx] = 0u;
        }
        __syncthreads();
        if (sh.ep.is_last && tid < 16 * T_MAX) {
            constexpr int TK_MASK = T_MAX - 1;
            constexpr int RR_SH   = (T_MAX == 16) ? 4 : 3;
            const int rr = tid >> RR_SH, tk = tid & TK_MASK;
            if (FULL_TILE || tk < nt) {
                const int r = r_base + rr;
                float v = 0.0f;
                for (int s = 0; s < SK; ++s) {
                    v += __ldcg(&partial[(static_cast<size_t>(s) * R_tot + r) * nt + tk]);
                }
                const float scaled = v * __ldg(W_down_sc + r) * 0.25f;
                M_down[static_cast<size_t>(tk) * R + r] = __float2bfloat16(scaled / (1.0f + __expf(-scaled)));
            }
        }
    }
}

__global__ void hc_down_inj_fp8_tc_epilogue_kernel(
    const float*   __restrict__ partial,
    const float*   __restrict__ W_down_sc,
    __nv_bfloat16* __restrict__ M_down,
    float*         __restrict__ Inj_out,
    int R, int R_tot, int SK, int nt
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= R_tot * nt) return;
    const int r  = idx / nt;
    const int tk = idx % nt;
    float v = 0.0f;
    for (int s = 0; s < SK; ++s) v += partial[(static_cast<size_t>(s) * R_tot + r) * nt + tk];
    if (r < R) {
        const float scaled = v * __ldg(W_down_sc + r) * 0.25f;
        M_down[static_cast<size_t>(tk) * R + r] = __float2bfloat16(scaled / (1.0f + __expf(-scaled)));
    } else if (Inj_out != nullptr) {
        Inj_out[static_cast<size_t>(tk) * 4 + (r - R)] = v * 0.25f;
    }
}

// Wave P3C: High-Bandwidth Register-Direct `A=X[16,K] x B=W[8,K]` HC-Down/Inj Decode Kernel (`OPTC_HC_DOWN_P3`)
//   - Grid: `dim3((R/8) + (has_inj ? 1 : 0), SK=8)` -> 264 CTAs on 170 SMs (vs 136 CTAs in baseline!)
//   - ZERO K-loop SMEM / ZERO K-loop barriers! Software-pipelined `LDG.128` (`L2::evict_first + L2::256B`) on W + X
//   - Native BF16 `m16n8k16` TC for `W_inj` (eliminates baseline's +2.9us T=12 scalar-FMA tail cliff!)
//   - 16-bit packed atomic turnstile inside existing `dHcSplitkDone[32]` (supports up to 64 tiles, 100% self-resetting!)
//   - Partial buffer layout: `[R/8, SK, nt, 8]` + `[SK, nt, 4]` = `SK * (R + 4) * nt` floats (exact fit in `dHcGate`!)
//   - 0B register spills on both T_MAX=8 and T_MAX=16!
template <int N_WARPS = 8, int T_MAX = 8>
__global__ __launch_bounds__(N_WARPS * 32, (N_WARPS == 8) ? ((T_MAX <= 8) ? 4 : 3) : 1)
void hc_down_inj_fp8_tc_regdir_p3_kernel(
    const __nv_bfloat16* __restrict__ X_norm,     // [nt, H4] BF16
    const uint8_t*       __restrict__ W_down_fp8, // [R, H4] E4M3FN
    const __nv_bfloat16* __restrict__ W_inj,      // [4, H4] BF16 or nullptr
    float*               __restrict__ partial,    // >= SK * (R + 4) * nt floats
    int H4, int R, int SK, int nt,
    const float*         __restrict__ W_down_sc,
    __nv_bfloat16*       __restrict__ M_down,
    float*               __restrict__ Inj_out,
    uint32_t*            __restrict__ sk_done     // [32] zero-init 16-bit packed self-resetting counters
) {
    const int bx    = blockIdx.x;
    const int sk_id = blockIdx.y;
    const int total_k64 = H4 >> 6;
    const int k64_beg = (sk_id * total_k64) / SK;
    const int k64_end = ((sk_id + 1) * total_k64) / SK;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const bool valid_x0 = (g < nt);
    const bool valid_x1 = (T_MAX > 8) && ((g + 8) < nt);
    const int k_beg = (k64_beg + warp) * 64;
    const int k_end = k64_end * 64;
    constexpr int K_STEP  = N_WARPS * 64;
    constexpr int THREADS = N_WARPS * 32;

    __shared__ alignas(16) float sm[N_WARPS][T_MAX][8];
    __shared__ int sh_is_last;

    // Optional final `bx == R/8` computes 4 BF16 `W_inj` rows via native `m16n8k16.bf16` TC!
    if (bx * 8 >= R) {
        if (W_inj == nullptr) return;
        float acc_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const bool valid_w = (g < 4);
        const __nv_bfloat16* Wi_row = W_inj  + static_cast<size_t>(valid_w ? g : 0) * H4 + t * 16;
        const __nv_bfloat16* X_row0 = X_norm + static_cast<size_t>(valid_x0 ? g : 0) * H4 + t * 16;
        const __nv_bfloat16* X_row1 = X_norm + static_cast<size_t>(valid_x1 ? (g + 8) : 0) * H4 + t * 16;
        for (int k = k_beg; k < k_end; k += K_STEP) {
            const uint4 w_lo  = valid_w  ? fp8_p3_ldg_evict_256b_u4(Wi_row + k,     l2_pol) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w_hi  = valid_w  ? fp8_p3_ldg_evict_256b_u4(Wi_row + k + 8, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x0_lo = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + k))     : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x0_hi = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + k + 8)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 x1_lo = make_uint4(0u, 0u, 0u, 0u), x1_hi = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (T_MAX > 8) {
                if (valid_x1) {
                    x1_lo = __ldg(reinterpret_cast<const uint4*>(X_row1 + k));
                    x1_hi = __ldg(reinterpret_cast<const uint4*>(X_row1 + k + 8));
                }
            }
            const uint32_t a0[4] = {x0_lo.x, x0_lo.z, x0_hi.x, x0_hi.z};
            const uint32_t a2[4] = {x0_lo.y, x0_lo.w, x0_hi.y, x0_hi.w};
            const uint32_t a1[4] = {x1_lo.x, x1_lo.z, x1_hi.x, x1_hi.z};
            const uint32_t a3[4] = {x1_lo.y, x1_lo.w, x1_hi.y, x1_hi.w};
            const uint32_t b0[4] = {w_lo.x,  w_lo.z,  w_hi.x,  w_hi.z};
            const uint32_t b1[4] = {w_lo.y,  w_lo.w,  w_hi.y,  w_hi.w};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc_i[0]), "+f"(acc_i[1]), "+f"(acc_i[2]), "+f"(acc_i[3])
                    : "r"(a0[ks]), "r"(a1[ks]), "r"(a2[ks]), "r"(a3[ks]), "r"(b0[ks]), "r"(b1[ks])
                );
            }
        }
        if (t < 2) {
            sm[warp][g][t * 2 + 0] = acc_i[0];
            sm[warp][g][t * 2 + 1] = acc_i[1];
            if constexpr (T_MAX > 8) {
                sm[warp][g + 8][t * 2 + 0] = acc_i[2];
                sm[warp][g + 8][t * 2 + 1] = acc_i[3];
            }
        }
        __syncthreads();
        float* inj_base = partial + static_cast<size_t>(SK) * R * nt;
        float* my_inj   = inj_base + static_cast<size_t>(sk_id) * nt * 4;
        if (tid < T_MAX * 4) {
            const int tk = tid >> 2, ir = tid & 3;
            if (tk < nt) {
                float sum = sm[0][tk][ir];
                #pragma unroll
                for (int w = 1; w < N_WARPS; ++w) sum += sm[w][tk][ir];
                fp8_p3_stg_cg_f32(my_inj + static_cast<size_t>(tk) * 4 + ir, sum);
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t inc  = (bx & 1) ? 0x10000u : 1u;
            const uint32_t prev = atomicAdd(&sk_done[bx >> 1], inc);
            const uint32_t cnt  = ((bx & 1) ? (prev >> 16) : (prev & 0xFFFFu)) + 1u;
            sh_is_last = (cnt == static_cast<uint32_t>(SK)) ? 1 : 0;
            if (sh_is_last) atomicSub(&sk_done[bx >> 1], static_cast<uint32_t>(SK) * inc);
        }
        __syncthreads();
        if (sh_is_last && Inj_out != nullptr && tid < T_MAX * 4) {
            const int tk = tid >> 2, ir = tid & 3;
            if (tk < nt) {
                float sum = 0.0f;
                for (int s = 0; s < SK; ++s) {
                    sum += fp8_p3_ldcg_f32_evict(inj_base + (static_cast<size_t>(s) * nt + tk) * 4 + ir, l2_pol);
                }
                Inj_out[static_cast<size_t>(tk) * 4 + ir] = sum * 0.25f;
            }
        }
        return;
    }

    const int r_base = bx * 8;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t* W_row = W_down_fp8 + static_cast<size_t>(r_base + g) * H4 + t * 16;
    const __nv_bfloat16* X_row0 = X_norm + static_cast<size_t>(valid_x0 ? g : 0) * H4 + t * 16;
    const __nv_bfloat16* X_row1 = X_norm + static_cast<size_t>(valid_x1 ? (g + 8) : 0) * H4 + t * 16;

    if (k_beg < k_end) {
        uint4 w_cur = fp8_p3_ldg_evict_256b_u4(W_row + k_beg, l2_pol);
        uint4 x0l_c = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + k_beg))     : make_uint4(0u, 0u, 0u, 0u);
        uint4 x0h_c = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + k_beg + 8)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 x1l_c = make_uint4(0u, 0u, 0u, 0u), x1h_c = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (T_MAX > 8) {
            if (valid_x1) {
                x1l_c = __ldg(reinterpret_cast<const uint4*>(X_row1 + k_beg));
                x1h_c = __ldg(reinterpret_cast<const uint4*>(X_row1 + k_beg + 8));
            }
        }
        for (int k = k_beg; k < k_end; k += K_STEP) {
            const int kn = k + K_STEP;
            uint4 w_nxt, x0l_n, x0h_n, x1l_n, x1h_n;
            if (kn < k_end) {
                w_nxt = fp8_p3_ldg_evict_256b_u4(W_row + kn, l2_pol);
                x0l_n = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + kn))     : make_uint4(0u, 0u, 0u, 0u);
                x0h_n = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + kn + 8)) : make_uint4(0u, 0u, 0u, 0u);
                if constexpr (T_MAX > 8) {
                    if (valid_x1) {
                        x1l_n = __ldg(reinterpret_cast<const uint4*>(X_row1 + kn));
                        x1h_n = __ldg(reinterpret_cast<const uint4*>(X_row1 + kn + 8));
                    } else {
                        x1l_n = x1h_n = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            uint32_t ax0[4], ax1[4], ax2[4], ax3[4];
            fp8_p3_cvt_x_pair<T_MAX>(valid_x0, valid_x1, x0l_c, x0h_c, x1l_c, x1h_c, ax0, ax1, ax2, ax3);
            fp8_p3_mma_k64_f16(acc, w_cur, ax0, ax1, ax2, ax3);
            if (kn < k_end) {
                w_cur = w_nxt; x0l_c = x0l_n; x0h_c = x0h_n;
                if constexpr (T_MAX > 8) { x1l_c = x1l_n; x1h_c = x1h_n; }
            }
        }
    }

    sm[warp][g][t * 2 + 0] = acc[0];
    sm[warp][g][t * 2 + 1] = acc[1];
    if constexpr (T_MAX > 8) {
        sm[warp][g + 8][t * 2 + 0] = acc[2];
        sm[warp][g + 8][t * 2 + 1] = acc[3];
    }
    __syncthreads();

    const size_t tile_stride = static_cast<size_t>(nt) * 8ULL;
    float* my_part = partial + (static_cast<size_t>(bx) * SK + sk_id) * tile_stride;
    constexpr int EP_ELEMS = T_MAX * 8;
    for (int idx = tid; idx < EP_ELEMS; idx += THREADS) {
        const int tk = idx >> 3, lc = idx & 7;
        if (tk < nt) {
            float sum = sm[0][tk][lc];
            #pragma unroll
            for (int w = 1; w < N_WARPS; ++w) sum += sm[w][tk][lc];
            fp8_p3_stg_cg_f32(my_part + static_cast<size_t>(tk) * 8ULL + lc, sum);
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t inc  = (bx & 1) ? 0x10000u : 1u;
        const uint32_t prev = atomicAdd(&sk_done[bx >> 1], inc);
        const uint32_t cnt  = ((bx & 1) ? (prev >> 16) : (prev & 0xFFFFu)) + 1u;
        sh_is_last = (cnt == static_cast<uint32_t>(SK)) ? 1 : 0;
        if (sh_is_last) atomicSub(&sk_done[bx >> 1], static_cast<uint32_t>(SK) * inc);
    }
    __syncthreads();
    if (sh_is_last) {
        const float* base_part = partial + static_cast<size_t>(bx) * SK * tile_stride;
        for (int idx = tid; idx < EP_ELEMS; idx += THREADS) {
            const int tk = idx >> 3, lc = idx & 7;
            if (tk < nt) {
                float sum = 0.0f;
                for (int s = 0; s < SK; ++s) {
                    sum += fp8_p3_ldcg_f32_evict(base_part + s * tile_stride + static_cast<size_t>(tk) * 8ULL + lc, l2_pol);
                }
                const float scaled = sum * __ldg(W_down_sc + r_base + lc) * 0.25f;
                M_down[static_cast<size_t>(tk) * R + r_base + lc] = __float2bfloat16(scaled / (1.0f + __expf(-scaled)));
            }
        }
    }
}

// Decode T = 1..16 HC-Up + Sigmoid-Gated Stream Mix -> Y_out directly (NO WHT-64!)
// Wave F4: 0-bank-conflict padded sh_m[T_MAX][328] (pre-converted to clamped FP16 ONCE on load!) +
//          0-bank-conflict XOR-swizzled sh.w + 1-inst `cvt.rn.f16x2.e4m3x2` + `tanh.approx.f16x2` sigmoid!
template <bool FULL_TILE = true, int T_MAX = 8, bool FP16_MMA = true>
__global__ __launch_bounds__(128, 4)
void hc_up_mix_fp8_tc_kernel(
    const __nv_bfloat16* __restrict__ M_down,   // [nt, R] BF16
    const uint8_t*       __restrict__ W_up_fp8, // [4H, R] E4M3FN
    const float*         __restrict__ W_up_sc,  // [4H] FP32
    const __nv_bfloat16* __restrict__ X_norm,   // [nt, 4H] BF16
    __nv_bfloat16*       __restrict__ Y_out,    // [nt, H] BF16
    int H, int R, int nt = T_MAX
) {
    constexpr int N_TILES = T_MAX / 8;
    const int i_base = blockIdx.x * 16;
    if (i_base >= H) return;
    const int tid  = threadIdx.x; // 128 threads = 4 warps (warp s = stream 0..3)
    const int s    = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    // 328 * 2B = 656B = 164 banks = 4 mod 32 -> 0-way SMEM bank conflicts across g=0..7 (16B aligned!)
    __shared__ alignas(16) __nv_bfloat16 sh_m[T_MAX][328]; // 5.1 KB or 10.2 KB
    union alignas(16) ShUp {
        uint8_t w[4][16][64];     // 4 KB (XOR-swizzled c16 ^ ((r >> 1) & 3) -> 0-way bank conflicts!)
        float   y[4][16][T_MAX];  // 2 KB or 4 KB
    };
    __shared__ alignas(16) ShUp sh;

    const int u4_per_row = R >> 3;
    const int tot_u4 = T_MAX * u4_per_row;
    for (int idx = tid; idx < tot_u4; idx += 128) {
        const int tk = idx / u4_per_row;
        const int ki = (idx % u4_per_row) * 8;
        if (FULL_TILE || tk < nt) {
            uint4 raw = *reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(tk) * R + ki);
            if constexpr (FP16_MMA) {
                // Convert M_down BF16 -> clamped FP16 ONCE here (amortized 4x across 4 stream warps!)
                raw.x = fp8_bf16x2_to_f16x2_clamped_u32(raw.x);
                raw.y = fp8_bf16x2_to_f16x2_clamped_u32(raw.y);
                raw.z = fp8_bf16x2_to_f16x2_clamped_u32(raw.z);
                raw.w = fp8_bf16x2_to_f16x2_clamped_u32(raw.w);
            }
            *reinterpret_cast<uint4*>(&sh_m[tk][ki]) = raw;
        } else {
            *reinterpret_cast<uint4*>(&sh_m[tk][ki]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const int row_base = s * H + i_base;
    const int ld_r0 = lane >> 2, ld_r1 = (lane >> 2) + 8, ld_c16 = lane & 3, ld_c = ld_c16 * 16;
    const int sc_ld = (ld_c16 ^ (ld_r0 >> 1)) * 16; // ((ld_r1 >> 1) & 3) == (ld_r0 >> 1)!
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    float d[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;

    auto mma_k64 = [&](int k0) {
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int sc_w = ((ks >> 4) ^ (g >> 1)) * 16;
            const uint16_t p0 = *reinterpret_cast<const uint16_t*>(&sh.w[s][g][sc_w + t * 2]);
            const uint16_t p1 = *reinterpret_cast<const uint16_t*>(&sh.w[s][g + 8][sc_w + t * 2]);
            const uint16_t p2 = *reinterpret_cast<const uint16_t*>(&sh.w[s][g][sc_w + 8 + t * 2]);
            const uint16_t p3 = *reinterpret_cast<const uint16_t*>(&sh.w[s][g + 8][sc_w + 8 + t * 2]);
            if constexpr (FP16_MMA) {
                const uint32_t a0 = fp8_e4m3x2_to_f16x2_u32(p0);
                const uint32_t a1 = fp8_e4m3x2_to_f16x2_u32(p1);
                const uint32_t a2 = fp8_e4m3x2_to_f16x2_u32(p2);
                const uint32_t a3 = fp8_e4m3x2_to_f16x2_u32(p3);
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_m[nt_i * 8 + g][k0 + ks + t * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_m[nt_i * 8 + g][k0 + ks + 8 + t * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            } else {
                const uint32_t a0 = fp8_e4m3x2_to_bf16x2_u32(p0);
                const uint32_t a1 = fp8_e4m3x2_to_bf16x2_u32(p1);
                const uint32_t a2 = fp8_e4m3x2_to_bf16x2_u32(p2);
                const uint32_t a3 = fp8_e4m3x2_to_bf16x2_u32(p3);
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_m[nt_i * 8 + g][k0 + ks + t * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_m[nt_i * 8 + g][k0 + ks + 8 + t * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
        }
    };

    if (R == 256) {
        // 4x upfront W_up prefetch BEFORE __syncthreads() (overlaps sh_m load + 4 DRAM RTTs -> 1!)
        uint4 wr0[4], wr1[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = p * 64;
            wr0[p] = ldg_stream_u4(reinterpret_cast<const uint4*>(W_up_fp8 + static_cast<size_t>(row_base + ld_r0) * 256 + k0 + ld_c), l2_pol);
            wr1[p] = ldg_stream_u4(reinterpret_cast<const uint4*>(W_up_fp8 + static_cast<size_t>(row_base + ld_r1) * 256 + k0 + ld_c), l2_pol);
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            *reinterpret_cast<uint4*>(&sh.w[s][ld_r0][sc_ld]) = wr0[p];
            *reinterpret_cast<uint4*>(&sh.w[s][ld_r1][sc_ld]) = wr1[p];
            __syncwarp();
            mma_k64(p * 64);
            __syncwarp();
        }
    } else {
        __syncthreads();
        for (int k0 = 0; k0 < R; k0 += 64) {
            *reinterpret_cast<uint4*>(&sh.w[s][ld_r0][sc_ld]) =
                ldg_stream_u4(reinterpret_cast<const uint4*>(W_up_fp8 + static_cast<size_t>(row_base + ld_r0) * R + k0 + ld_c), l2_pol);
            *reinterpret_cast<uint4*>(&sh.w[s][ld_r1][sc_ld]) =
                ldg_stream_u4(reinterpret_cast<const uint4*>(W_up_fp8 + static_cast<size_t>(row_base + ld_r1) * R + k0 + ld_c), l2_pol);
            __syncwarp();
            mma_k64(k0);
            __syncwarp();
        }
    }

    __syncthreads(); // Ensure all warps finish reading sh.w before writing aliased sh.y
    const int H4 = 4 * H;
    const int r0 = row_base + g, r1 = row_base + g + 8;
    const float sc0 = __ldg(W_up_sc + r0), sc1 = __ldg(W_up_sc + r1);
    if constexpr (FP16_MMA) {
        const float hs0 = sc0 * 0.5f, hs1 = sc1 * 0.5f;
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const int tk0 = nt_i * 8 + t * 2, tk1 = tk0 + 1;
            const float2 g01 = __half22float2(fp8_fast_sigmoid_f16x2_from_halfx(d[nt_i][0] * hs0, d[nt_i][1] * hs0));
            const float2 g23 = __half22float2(fp8_fast_sigmoid_f16x2_from_halfx(d[nt_i][2] * hs1, d[nt_i][3] * hs1));
            sh.y[s][g][tk0]     = (FULL_TILE || tk0 < nt) ? (__bfloat162float(X_norm[static_cast<size_t>(tk0) * H4 + r0]) * g01.x) : 0.0f;
            sh.y[s][g][tk1]     = (FULL_TILE || tk1 < nt) ? (__bfloat162float(X_norm[static_cast<size_t>(tk1) * H4 + r0]) * g01.y) : 0.0f;
            sh.y[s][g + 8][tk0] = (FULL_TILE || tk0 < nt) ? (__bfloat162float(X_norm[static_cast<size_t>(tk0) * H4 + r1]) * g23.x) : 0.0f;
            sh.y[s][g + 8][tk1] = (FULL_TILE || tk1 < nt) ? (__bfloat162float(X_norm[static_cast<size_t>(tk1) * H4 + r1]) * g23.y) : 0.0f;
        }
    } else {
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const int tk0 = nt_i * 8 + t * 2, tk1 = tk0 + 1;
            sh.y[s][g][tk0]     = (FULL_TILE || tk0 < nt) ? (__bfloat162float(X_norm[static_cast<size_t>(tk0) * H4 + r0]) / (1.0f + __expf(-(d[nt_i][0] * sc0)))) : 0.0f;
            sh.y[s][g][tk1]     = (FULL_TILE || tk1 < nt) ? (__bfloat162float(X_norm[static_cast<size_t>(tk1) * H4 + r0]) / (1.0f + __expf(-(d[nt_i][1] * sc0)))) : 0.0f;
            sh.y[s][g + 8][tk0] = (FULL_TILE || tk0 < nt) ? (__bfloat162float(X_norm[static_cast<size_t>(tk0) * H4 + r1]) / (1.0f + __expf(-(d[nt_i][2] * sc1)))) : 0.0f;
            sh.y[s][g + 8][tk1] = (FULL_TILE || tk1 < nt) ? (__bfloat162float(X_norm[static_cast<size_t>(tk1) * H4 + r1]) / (1.0f + __expf(-(d[nt_i][3] * sc1)))) : 0.0f;
        }
    }
    __syncthreads();

    const int ch = tid >> 3, tk0 = tid & 7;
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk = nt_i * 8 + tk0;
        if (FULL_TILE || tk < nt) {
            const float sum = (sh.y[0][ch][tk] + sh.y[1][ch][tk] + sh.y[2][ch][tk] + sh.y[3][ch][tk]) * 0.25f;
            Y_out[static_cast<size_t>(tk) * H + i_base + ch] = __float2bfloat16(sum);
        }
    }
}

// ============================================================================
// 3B-I1) Wave I1 — Fused 2-Kernel Zero-X_norm FP8 Dynamic HC Decode (T = 1..16)
//        Targets Qwen4-35B-A3B (`H = 2048`, `H4 = 8192`, `R = 256`, 81 calls/round).
//        - Kernel 1 (`hc_wb_rms_down_inj_fp8_dec_i1_kernel`):
//          * Grid: `dim3(16 + has_inj, 16)` = 256/272 CTAs (saturates all 170 SMs!)
//          * Block: 128 threads = 4 warps (64 cols/warp x 2 passes = 512 cols/CTA = H/4)
//          * Issues ALL 2.0 MB `W_down_fp8` (+ 64 KB `W_inj`) upfront via `ldg_stream_u4` (`L2::evict_first`)
//          * Overlaps on-the-fly WB + sum-of-squares + gamma + overflow-proof per-64-col FP16 scaling during HBM wait
//          * Uses 1-inst `cvt.rn.f16x2.e4m3x2` + `m16n8k16.row.col.f32.f16.f16.f32` for BOTH `W_down` AND `W_inj`!
//          * Self-resetting `sk_done[0..16]` turnstile applies per-stream `inv_rms[tk, s]`, emits FP16 `M_down`, `inv_rms`, `ws`, `Inj_out`
//          * Reads `X` strictly read-only (in-place `X` writeback deferred to disjoint CTAs of Kernel 2!)
//        - Kernel 2 (`hc_up_mix_wb_fp8_dec_i1_kernel`):
//          * Grid: `H / 4 = 512` CTAs (3.01 waves on 170 SMs — 99% wave balance!)
//          * Block: 128 threads = 4 K-warps (64 cols/warp across R=256), 16 M-rows = 4 streams x 4 channels!
//          * Issues ALL 2.0 MB `W_up_fp8` upfront via `ldg_stream_u4` (`L2::evict_first`), overlaps `M_down` FP16 load
//          * Single `__syncthreads()` in entire kernel! Warp-shuffle 4-stream mix + disjoint in-place `X` writeback -> `Y_out`!
// ============================================================================
template <bool DO_WRITEBACK, bool FULL_TILE, int T_MAX>
__global__ __launch_bounds__(128, 4)
void hc_wb_rms_down_inj_fp8_dec_i1_kernel(
    const __nv_bfloat16* __restrict__ X,           // [nt, 8192] BF16 (read-only!)
    const __nv_bfloat16* __restrict__ block_out,   // [nt, 2048] BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,    // [nt, 4]    FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ gamma,       // [8192]     FP32
    const uint8_t*       __restrict__ W_down_fp8,  // [256, 8192] E4M3FN
    const float*         __restrict__ W_down_sc,   // [256]      FP32
    const __nv_bfloat16* __restrict__ W_inj,       // [4, 8192]  BF16 or nullptr
    float*               __restrict__ partial_down,// [16, 16, nt, 16] FP32 (exact 16,384 B/tok in tc_partial_buf)
    float*               __restrict__ ss_part,     // [17, 16, nt] FP32 (in X_norm_tmp scratch)
    float*               __restrict__ inj_part,    // [16, nt, 4]  FP32 (in X_norm_tmp scratch)
    float*               __restrict__ inv_rms_out, // [nt, 4]      FP32 (in X_norm_tmp scratch)
    float*               __restrict__ ws_out,      // [nt, 4]      FP32 (in X_norm_tmp scratch; unused if !DO_WRITEBACK)
    __half*              __restrict__ M_down_fp16, // [nt, 256]    FP16 (in M_down_tmp scratch)
    float*               __restrict__ Inj_out,     // [nt, 4]      FP32 or nullptr
    uint32_t*            __restrict__ sk_done,     // [>=17] zero-init self-resetting turnstile
    int nt, float eps = 1e-6f
) {
    constexpr int H       = 2048;
    constexpr int H4      = 8192;
    constexpr int R       = 256;
    constexpr int SK      = 16;
    constexpr int N_TILES = T_MAX / 8;

    const int bx = blockIdx.x; // 0..15 (W_down) or 16 (W_inj)
    const int sk = blockIdx.y; // 0..15 (stream_s = sk >> 2, sub_s = sk & 3)
    if (bx >= 16 && W_inj == nullptr) return;

    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int w    = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    const int stream_s  = sk >> 2;      // 0..3
    const int sub_s     = sk & 3;       // 0..3
    const int k_loc_beg = sub_s * 512;  // 0, 512, 1024, 1536
    const int k_beg     = sk * 512;     // stream_s * 2048 + k_loc_beg

    const uint64_t l2_pol = optc_l2_evict_first_policy();

    // Precompute ws[0..nt-1] for stream_s inside every warp (ZERO SMEM, ZERO __syncthreads()!)
    float ws_lane = 0.0f;
    if constexpr (DO_WRITEBACK) {
        if (lane < T_MAX && (FULL_TILE || lane < nt)) {
            ws_lane = 2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(lane) * 4 + stream_s)));
            if (bx == 0 && sub_s == 0 && w == 0) {
                ws_out[static_cast<size_t>(lane) * 4 + stream_s] = ws_lane;
            }
        }
    }

    // 8.5 KiB (T_MAX=8) or 13.1 KiB (T_MAX=16) static SMEM -> 6+ CTAs/SM, 0-way bank conflicts!
    union alignas(16) ShI1Down {
        struct {
            union {
                uint8_t w_fp8[4][16][64];   // 4,096 B (XOR-swizzled)
                __half  w_inj[4][4][72];    // 2,304 B (padded 72 halfs = 144 B -> 0-way bank conflict!)
            } w;
            __half x_h[4][T_MAX][72];       // 4,608 B or 9,216 B (padded 72 halfs -> 0-way bank conflict!)
        } k;
        struct {
            float sm[4][T_MAX][17];         // 2,176 B or 4,352 B (odd stride 17 -> 0-way bank conflict!)
            float ir[T_MAX][4];             //   128 B or   256 B
            int   is_last;
        } ep;
    };
    __shared__ alignas(16) ShI1Down sh;
    __shared__ float sh_ss[4][T_MAX];       // 128 B or 256 B
    __shared__ float sh_xsc[4][T_MAX];      // 128 B or 256 B

    if (lane < T_MAX) {
        sh_ss[w][lane] = 0.0f;
    }

    // Helper: load 64 cols of X (+ optional BF16-rounded WB) * gamma for pass p, accumulate sh_ss[w],
    // scale per-token to [-256, +256] (100% overflow/underflow-proof!) -> store FP16 into sh.k.x_h[w]!
    auto load_x_pass = [&](int p) {
        const int k_w     = k_beg + p * 256 + w * 64;
        const int k_loc_w = k_loc_beg + p * 256 + w * 64;
        const float2 gm   = __ldg(reinterpret_cast<const float2*>(gamma + k_w + lane * 2));
        #pragma unroll 1
        for (int tk = 0; tk < T_MAX; ++tk) {
            if (FULL_TILE || tk < nt) {
                const uint32_t xr = *reinterpret_cast<const uint32_t*>(
                    X + static_cast<size_t>(tk) * H4 + k_w + lane * 2);
                float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr));
                if constexpr (DO_WRITEBACK) {
                    const float ws_tk = __shfl_sync(0xffffffffu, ws_lane, tk);
                    const uint32_t br = __ldg(reinterpret_cast<const uint32_t*>(
                        block_out + static_cast<size_t>(tk) * H + k_loc_w + lane * 2));
                    const float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&br));
                    const __nv_bfloat162 nx2 = __floats2bfloat162_rn(
                        fmaf(bf.x, ws_tk, xf.x), fmaf(bf.y, ws_tk, xf.y));
                    xf = __bfloat1622float2(nx2);
                }
                float ss_t = fmaf(xf.x, xf.x, xf.y * xf.y);
                const float v0 = xf.x * gm.x;
                const float v1 = xf.y * gm.y;
                float amax = fmaxf(fabsf(v0), fabsf(v1));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    ss_t += __shfl_xor_sync(0xffffffffu, ss_t, o);
                    amax  = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                }
                const float sc     = fmaxf(amax * (1.0f / 256.0f), 1e-30f);
                const float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) {
                    sh_ss[w][tk]  += ss_t;
                    sh_xsc[w][tk]  = sc;
                }
                const __half2 h2 = __floats2half2_rn(v0 * inv_sc, v1 * inv_sc);
                *reinterpret_cast<uint32_t*>(&sh.k.x_h[w][tk][lane * 2]) =
                    *reinterpret_cast<const uint32_t*>(&h2);
            } else {
                if (lane == 0) sh_xsc[w][tk] = 0.0f;
                *reinterpret_cast<uint32_t*>(&sh.k.x_h[w][tk][lane * 2]) = 0u;
            }
        }
    };

    float d[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;
    }

    if (bx < 16) {
        const int r_base = bx * 16;
        const int ld_r0  = lane >> 2;
        const int ld_r1  = ld_r0 + 8;
        const int ld_c16 = lane & 3;
        const int ld_c   = ld_c16 * 16;
        const int sc_ld  = (ld_c16 ^ (ld_r0 >> 1)) * 16;

        // Upfront non-blocking HBM burst of ALL 8 KB W_down_fp8 for both passes (`L2::evict_first`)!
        uint4 wr0[2], wr1[2];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int k_p = k_beg + p * 256 + w * 64 + ld_c;
            wr0[p] = ldg_stream_u4(reinterpret_cast<const uint4*>(
                W_down_fp8 + static_cast<size_t>(r_base + ld_r0) * H4 + k_p), l2_pol);
            wr1[p] = ldg_stream_u4(reinterpret_cast<const uint4*>(
                W_down_fp8 + static_cast<size_t>(r_base + ld_r1) * H4 + k_p), l2_pol);
        }

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            load_x_pass(p);
            *reinterpret_cast<uint4*>(&sh.k.w.w_fp8[w][ld_r0][sc_ld]) = wr0[p];
            *reinterpret_cast<uint4*>(&sh.k.w.w_fp8[w][ld_r1][sc_ld]) = wr1[p];
            __syncwarp();

            float dt[N_TILES][4];
            #pragma unroll
            for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                dt[nt_i][0] = dt[nt_i][1] = dt[nt_i][2] = dt[nt_i][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const int sc_w = ((ks >> 4) ^ (g >> 1)) * 16;
                const uint32_t a0 = fp8_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w.w_fp8[w][g][sc_w + t * 2]));
                const uint32_t a1 = fp8_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w.w_fp8[w][g + 8][sc_w + t * 2]));
                const uint32_t a2 = fp8_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w.w_fp8[w][g][sc_w + 8 + t * 2]));
                const uint32_t a3 = fp8_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w.w_fp8[w][g + 8][sc_w + 8 + t * 2]));
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.x_h[w][nt_i * 8 + g][ks + t * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.x_h[w][nt_i * 8 + g][ks + 8 + t * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(dt[nt_i][0]), "+f"(dt[nt_i][1]), "+f"(dt[nt_i][2]), "+f"(dt[nt_i][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            #pragma unroll
            for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                const float sc0 = sh_xsc[w][nt_i * 8 + t * 2 + 0];
                const float sc1 = sh_xsc[w][nt_i * 8 + t * 2 + 1];
                d[nt_i][0] = fmaf(dt[nt_i][0], sc0, d[nt_i][0]);
                d[nt_i][1] = fmaf(dt[nt_i][1], sc1, d[nt_i][1]);
                d[nt_i][2] = fmaf(dt[nt_i][2], sc0, d[nt_i][2]);
                d[nt_i][3] = fmaf(dt[nt_i][3], sc1, d[nt_i][3]);
            }
            __syncwarp();
        }
    } else {
        // bx == 16: Tensor-Core W_inj [4, 8192] BF16 -> ZERO scalar straggler tail!
        const int ij_r  = lane >> 3; // 0..3
        const int ij_c8 = lane & 7;  // 0..7 (cols 0, 8, ..., 56)

        uint4 wi[2];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int k_p = k_beg + p * 256 + w * 64 + ij_c8 * 8;
            wi[p] = ldg_stream_u4(reinterpret_cast<const uint4*>(
                W_inj + static_cast<size_t>(ij_r) * H4 + k_p), l2_pol);
        }

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            load_x_pass(p);
            uint4 wh;
            wh.x = fp8_bf16x2_to_f16x2_clamped_u32(wi[p].x);
            wh.y = fp8_bf16x2_to_f16x2_clamped_u32(wi[p].y);
            wh.z = fp8_bf16x2_to_f16x2_clamped_u32(wi[p].z);
            wh.w = fp8_bf16x2_to_f16x2_clamped_u32(wi[p].w);
            *reinterpret_cast<uint4*>(&sh.k.w.w_inj[w][ij_r][ij_c8 * 8]) = wh;
            __syncwarp();

            float dt[N_TILES][4];
            #pragma unroll
            for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                dt[nt_i][0] = dt[nt_i][1] = dt[nt_i][2] = dt[nt_i][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const uint32_t a0 = (g < 4) ? *reinterpret_cast<const uint32_t*>(&sh.k.w.w_inj[w][g][ks + t * 2]) : 0u;
                const uint32_t a2 = (g < 4) ? *reinterpret_cast<const uint32_t*>(&sh.k.w.w_inj[w][g][ks + 8 + t * 2]) : 0u;
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.x_h[w][nt_i * 8 + g][ks + t * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.x_h[w][nt_i * 8 + g][ks + 8 + t * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(dt[nt_i][0]), "+f"(dt[nt_i][1]), "+f"(dt[nt_i][2]), "+f"(dt[nt_i][3])
                        : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
                }
            }
            #pragma unroll
            for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                const float sc0 = sh_xsc[w][nt_i * 8 + t * 2 + 0];
                const float sc1 = sh_xsc[w][nt_i * 8 + t * 2 + 1];
                d[nt_i][0] = fmaf(dt[nt_i][0], sc0, d[nt_i][0]);
                d[nt_i][1] = fmaf(dt[nt_i][1], sc1, d[nt_i][1]);
            }
            __syncwarp();
        }
    }

    // Finish reading sh.k before writing aliased sh.ep
    __syncthreads();
    if (bx < 16) {
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const int tk0 = nt_i * 8 + t * 2;
            sh.ep.sm[w][tk0 + 0][g]     = d[nt_i][0];
            sh.ep.sm[w][tk0 + 1][g]     = d[nt_i][1];
            sh.ep.sm[w][tk0 + 0][g + 8] = d[nt_i][2];
            sh.ep.sm[w][tk0 + 1][g + 8] = d[nt_i][3];
        }
    } else if (g < 4) {
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const int tk0 = nt_i * 8 + t * 2;
            sh.ep.sm[w][tk0 + 0][g] = d[nt_i][0];
            sh.ep.sm[w][tk0 + 1][g] = d[nt_i][1];
        }
    }
    __syncthreads();

    // Flush 4-warp sums of ss_part and partial_down / inj_part (100% coalesced!)
    if (tid < T_MAX && (FULL_TILE || tid < nt)) {
        const float ss_sum = sh_ss[0][tid] + sh_ss[1][tid] + sh_ss[2][tid] + sh_ss[3][tid];
        ss_part[(static_cast<size_t>(bx) * SK + sk) * nt + tid] = ss_sum;
    }
    if (bx < 16) {
        const int rr = tid & 15;
        const int tl = tid >> 4; // 0..7
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const int tk = nt_i * 8 + tl;
            if (FULL_TILE || tk < nt) {
                const float sum = sh.ep.sm[0][tk][rr] + sh.ep.sm[1][tk][rr]
                                + sh.ep.sm[2][tk][rr] + sh.ep.sm[3][tk][rr];
                partial_down[((static_cast<size_t>(sk) * 16 + bx) * nt + tk) * 16 + rr] = sum;
            }
        }
    } else if (tid < 4 * T_MAX) {
        const int tk = tid >> 2;
        const int rr = tid & 3;
        if (FULL_TILE || tk < nt) {
            const float sum = sh.ep.sm[0][tk][rr] + sh.ep.sm[1][tk][rr]
                            + sh.ep.sm[2][tk][rr] + sh.ep.sm[3][tk][rr];
            inj_part[(static_cast<size_t>(sk) * nt + tk) * 4 + rr] = sum;
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done[bx], 1u);
        sh.ep.is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
        if (sh.ep.is_last) sk_done[bx] = 0u;
    }
    __syncthreads();
    if (!sh.ep.is_last) return;

    // Last CTA for bx: finalize per-stream inv_rms[tk, 0..3] from ss_part[bx, 0..15, tk]!
    if (tid < 4 * T_MAX) {
        const int tk   = tid >> 2;
        const int st_s = tid & 3;
        float ir = 0.0f;
        if (FULL_TILE || tk < nt) {
            const size_t base = (static_cast<size_t>(bx) * SK + st_s * 4) * nt + tk;
            const float ss_tot = __ldcg(&ss_part[base + 0 * nt])
                               + __ldcg(&ss_part[base + 1 * nt])
                               + __ldcg(&ss_part[base + 2 * nt])
                               + __ldcg(&ss_part[base + 3 * nt]);
            ir = rsqrtf(ss_tot * (1.0f / static_cast<float>(H)) + eps);
            if (bx == 0) {
                inv_rms_out[static_cast<size_t>(tk) * 4 + st_s] = ir;
            }
        }
        sh.ep.ir[tk][st_s] = ir;
    }
    __syncthreads();

    if (bx < 16) {
        const int rr = tid & 15;
        const int tl = tid >> 4;
        const int r  = bx * 16 + rr;
        const float wsc = __ldg(W_down_sc + r) * 0.25f;
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const int tk = nt_i * 8 + tl;
            if (FULL_TILE || tk < nt) {
                float v = 0.0f;
                #pragma unroll
                for (int st_s = 0; st_s < 4; ++st_s) {
                    const size_t pbase = ((static_cast<size_t>(st_s * 4) * 16 + bx) * nt + tk) * 16 + rr;
                    const size_t pstep = static_cast<size_t>(16) * nt * 16;
                    const float sv = __ldcg(&partial_down[pbase + 0 * pstep])
                                   + __ldcg(&partial_down[pbase + 1 * pstep])
                                   + __ldcg(&partial_down[pbase + 2 * pstep])
                                   + __ldcg(&partial_down[pbase + 3 * pstep]);
                    v = fmaf(sv, sh.ep.ir[tk][st_s], v);
                }
                const float scaled = v * wsc;
                const float silu   = scaled / (1.0f + __expf(-scaled));
                const float clamped = fmaxf(-65504.0f, fminf(65504.0f, silu));
                M_down_fp16[static_cast<size_t>(tk) * R + r] = __float2half(clamped);
            }
        }
    } else if (Inj_out != nullptr && tid < 4 * T_MAX) {
        const int tk = tid >> 2;
        const int rr = tid & 3;
        if (FULL_TILE || tk < nt) {
            float v = 0.0f;
            #pragma unroll
            for (int st_s = 0; st_s < 4; ++st_s) {
                const size_t ibase = (static_cast<size_t>(st_s * 4) * nt + tk) * 4 + rr;
                const size_t istep = static_cast<size_t>(nt) * 4;
                const float sv = __ldcg(&inj_part[ibase + 0 * istep])
                               + __ldcg(&inj_part[ibase + 1 * istep])
                               + __ldcg(&inj_part[ibase + 2 * istep])
                               + __ldcg(&inj_part[ibase + 3 * istep]);
                v = fmaf(sv, sh.ep.ir[tk][st_s], v);
            }
            Inj_out[static_cast<size_t>(tk) * 4 + rr] = v * 0.25f;
        }
    }
}

template <bool DO_WRITEBACK, bool FULL_TILE, int T_MAX>
__global__ __launch_bounds__(128, 4)
void hc_up_mix_wb_fp8_dec_i1_kernel(
    const __half*        __restrict__ M_down_fp16,// [nt, 256] FP16 (from Kernel 1!)
    const uint8_t*       __restrict__ W_up_fp8,   // [8192, 256] E4M3FN
    const float*         __restrict__ W_up_sc,    // [8192] FP32
    __nv_bfloat16*       __restrict__ X,          // [nt, 8192] BF16 (updated in-place if DO_WRITEBACK!)
    const __nv_bfloat16* __restrict__ block_out,  // [nt, 2048] BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ ws_in,      // [nt, 4]    FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ inv_rms_in, // [nt, 4]    FP32
    const float*         __restrict__ gamma,      // [8192]     FP32
    __nv_bfloat16*       __restrict__ Y_out,      // [nt, 2048] BF16
    int nt
) {
    constexpr int H       = 2048;
    constexpr int H4      = 8192;
    constexpr int R       = 256;
    constexpr int N_TILES = T_MAX / 8;

    const int ch_base = blockIdx.x * 4; // 512 CTAs = 3.01 waves on 170 SMs!
    if (ch_base >= H) return;

    const int tid  = threadIdx.x; // 128 threads = 4 K-warps (64 cols/warp across R=256)
    const int w    = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    // Upfront non-blocking HBM burst of ALL 4 KB W_up_fp8 (`L2::evict_first`)!
    // 16 M-rows = 4 streams x 4 channels: row r -> stream (r >> 2), local channel (r & 3)
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const int ld_r0  = lane >> 2; // 0..7
    const int ld_c16 = lane & 3;  // 0..3
    const int ld_c   = ld_c16 * 16;
    const int sc_ld  = (ld_c16 ^ (ld_r0 >> 1)) * 16;
    const int g_row0 = (ld_r0 >> 2) * H + ch_base + (ld_r0 & 3);
    const int g_row1 = (2 + (ld_r0 >> 2)) * H + ch_base + (ld_r0 & 3);
    const uint4 wr0 = ldg_stream_u4(reinterpret_cast<const uint4*>(
        W_up_fp8 + static_cast<size_t>(g_row0) * R + w * 64 + ld_c), l2_pol);
    const uint4 wr1 = ldg_stream_u4(reinterpret_cast<const uint4*>(
        W_up_fp8 + static_cast<size_t>(g_row1) * R + w * 64 + ld_c), l2_pol);

    // Non-aliased SMEM (10.7 KiB @ T_MAX=8, 17.2 KiB @ T_MAX=16 -> 5+ CTAs/SM) eliminates extra __syncthreads()!
    __shared__ alignas(16) uint8_t sh_w[4][16][64];          // 4,096 B (per-warp private)
    __shared__ alignas(16) __half  sh_m[4][T_MAX][72];       // 4,608 B or 9,216 B (0-way bank conflict!)
    __shared__ alignas(16) float   sh_sm[4][16][T_MAX + 1];  // 2,304 B or 4,352 B (odd stride -> 0-way bank conflict!)

    // Overlap M_down FP16 load (100% L2-hot, ZERO BF16->FP16 conversion!) under W_up HBM latency
    #pragma unroll
    for (int tk = 0; tk < T_MAX; ++tk) {
        const uint32_t mh = (FULL_TILE || tk < nt)
            ? __ldg(reinterpret_cast<const uint32_t*>(
                M_down_fp16 + static_cast<size_t>(tk) * R + w * 64 + lane * 2))
            : 0u;
        *reinterpret_cast<uint32_t*>(&sh_m[w][tk][lane * 2]) = mh;
    }

    *reinterpret_cast<uint4*>(&sh_w[w][ld_r0][sc_ld])     = wr0;
    *reinterpret_cast<uint4*>(&sh_w[w][ld_r0 + 8][sc_ld]) = wr1;
    __syncwarp();

    float d[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < 64; ks += 16) {
        const int sc_w = ((ks >> 4) ^ (g >> 1)) * 16;
        const uint32_t a0 = fp8_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[w][g][sc_w + t * 2]));
        const uint32_t a1 = fp8_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[w][g + 8][sc_w + t * 2]));
        const uint32_t a2 = fp8_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[w][g][sc_w + 8 + t * 2]));
        const uint32_t a3 = fp8_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[w][g + 8][sc_w + 8 + t * 2]));
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_m[w][nt_i * 8 + g][ks + t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_m[w][nt_i * 8 + g][ks + 8 + t * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk0 = nt_i * 8 + t * 2;
        sh_sm[w][g][tk0 + 0]     = d[nt_i][0];
        sh_sm[w][g][tk0 + 1]     = d[nt_i][1];
        sh_sm[w][g + 8][tk0 + 0] = d[nt_i][2];
        sh_sm[w][g + 8][tk0 + 1] = d[nt_i][3];
    }

    // THE ONLY __syncthreads() IN THE ENTIRE KERNEL!
    __syncthreads();

    // 128 threads = 8 tokens x 4 channels x 4 adjacent stream lanes -> warp-shuffle stream mix + disjoint X WB!
    const int tk_l  = tid >> 4;       // 0..7
    const int ch_l  = (tid >> 2) & 3; // 0..3
    const int st_s  = tid & 3;        // 0..3
    const int row   = st_s * 4 + ch_l;
    const int g_row = st_s * H + ch_base + ch_l;

    const float w_sc = __ldg(W_up_sc + g_row);
    const float gm_q = __ldg(gamma + g_row) * 0.25f;

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk = nt_i * 8 + tk_l;
        float contrib = 0.0f;
        if (FULL_TILE || tk < nt) {
            const float dot  = sh_sm[0][row][tk] + sh_sm[1][row][tk]
                             + sh_sm[2][row][tk] + sh_sm[3][row][tk];
            const float gate = 1.0f / (1.0f + __expf(-(dot * w_sc)));
            const size_t x_off = static_cast<size_t>(tk) * H4 + g_row;
            float xv = __bfloat162float(X[x_off]);
            if constexpr (DO_WRITEBACK) {
                const float bv = __bfloat162float(__ldg(block_out + static_cast<size_t>(tk) * H + ch_base + ch_l));
                const float ws = __ldg(ws_in + static_cast<size_t>(tk) * 4 + st_s);
                const __nv_bfloat16 xnew = __float2bfloat16(fmaf(bv, ws, xv));
                X[x_off] = xnew;
                xv = __bfloat162float(xnew);
            }
            const float ir = __ldg(inv_rms_in + static_cast<size_t>(tk) * 4 + st_s);
            contrib = xv * ir * gm_q * gate;
        }
        // Convergent across all 32 lanes even when nt is odd!
        contrib += __shfl_xor_sync(0xffffffffu, contrib, 1, 4);
        contrib += __shfl_xor_sync(0xffffffffu, contrib, 2, 4);
        if (st_s == 0 && (FULL_TILE || tk < nt)) {
            Y_out[static_cast<size_t>(tk) * H + ch_base + ch_l] = __float2bfloat16(contrib);
        }
    }
}

template <bool DO_WRITEBACK>
inline void launch_hc_dynamic_fp8_dec_i1_chunk(
    __nv_bfloat16* X_c, const __nv_bfloat16* blk_c, const float* prev_inj_c,
    const float* gamma, const optc::HcMatrixView& W_down, const optc::HcMatrixView& W_up,
    const __nv_bfloat16* W_inj,
    __nv_bfloat16* X_norm_scratch, __nv_bfloat16* M_down_c,
    float* Inj_c, __nv_bfloat16* Y_c,
    float* tc_partial_buf, uint32_t* sk_done_buf,
    int cnt, cudaStream_t st
) {
    auto align256 = [](uintptr_t p) -> uintptr_t { return (p + 255ULL) & ~255ULL; };
    uintptr_t cur = align256(reinterpret_cast<uintptr_t>(X_norm_scratch));
    float* inv_rms_buf = reinterpret_cast<float*>(cur);
    cur = align256(cur + static_cast<size_t>(cnt) * 4ULL * sizeof(float));
    float* ws_buf = reinterpret_cast<float*>(cur);
    cur = align256(cur + static_cast<size_t>(cnt) * 4ULL * sizeof(float));
    float* ss_part = reinterpret_cast<float*>(cur);
    cur = align256(cur + static_cast<size_t>(17) * 16ULL * static_cast<size_t>(cnt) * sizeof(float));
    float* inj_part = reinterpret_cast<float*>(cur);

    const bool has_inj = (W_inj != nullptr && Inj_c != nullptr);
    const int n_bx = 16 + (has_inj ? 1 : 0);
    __half* m_fp16 = reinterpret_cast<__half*>(M_down_c);

    if (cnt <= 8) {
        if (cnt == 8) {
            hc_wb_rms_down_inj_fp8_dec_i1_kernel<DO_WRITEBACK, true, 8><<<dim3(n_bx, 16), 128, 0, st>>>(
                X_c, blk_c, prev_inj_c, gamma, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                tc_partial_buf, ss_part, inj_part, inv_rms_buf, ws_buf, m_fp16, Inj_c, sk_done_buf, 8);
            hc_up_mix_wb_fp8_dec_i1_kernel<DO_WRITEBACK, true, 8><<<512, 128, 0, st>>>(
                m_fp16, W_up.fp8, W_up.fp8_sc, X_c, blk_c, ws_buf, inv_rms_buf, gamma, Y_c, 8);
        } else {
            hc_wb_rms_down_inj_fp8_dec_i1_kernel<DO_WRITEBACK, false, 8><<<dim3(n_bx, 16), 128, 0, st>>>(
                X_c, blk_c, prev_inj_c, gamma, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                tc_partial_buf, ss_part, inj_part, inv_rms_buf, ws_buf, m_fp16, Inj_c, sk_done_buf, cnt);
            hc_up_mix_wb_fp8_dec_i1_kernel<DO_WRITEBACK, false, 8><<<512, 128, 0, st>>>(
                m_fp16, W_up.fp8, W_up.fp8_sc, X_c, blk_c, ws_buf, inv_rms_buf, gamma, Y_c, cnt);
        }
    } else {
        if (cnt == 16) {
            hc_wb_rms_down_inj_fp8_dec_i1_kernel<DO_WRITEBACK, true, 16><<<dim3(n_bx, 16), 128, 0, st>>>(
                X_c, blk_c, prev_inj_c, gamma, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                tc_partial_buf, ss_part, inj_part, inv_rms_buf, ws_buf, m_fp16, Inj_c, sk_done_buf, 16);
            hc_up_mix_wb_fp8_dec_i1_kernel<DO_WRITEBACK, true, 16><<<512, 128, 0, st>>>(
                m_fp16, W_up.fp8, W_up.fp8_sc, X_c, blk_c, ws_buf, inv_rms_buf, gamma, Y_c, 16);
        } else {
            hc_wb_rms_down_inj_fp8_dec_i1_kernel<DO_WRITEBACK, false, 16><<<dim3(n_bx, 16), 128, 0, st>>>(
                X_c, blk_c, prev_inj_c, gamma, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                tc_partial_buf, ss_part, inj_part, inv_rms_buf, ws_buf, m_fp16, Inj_c, sk_done_buf, cnt);
            hc_up_mix_wb_fp8_dec_i1_kernel<DO_WRITEBACK, false, 16><<<512, 128, 0, st>>>(
                m_fp16, W_up.fp8, W_up.fp8_sc, X_c, blk_c, ws_buf, inv_rms_buf, gamma, Y_c, cnt);
        }
    }
}

// ============================================================================
// 3B-L2) Wave L2 — Lossless FP8 Dynamic HC Decode Optimizations (T = 1..16)
//        - L2B (`hc_wb_per_stream_rmsnorm_dec_l2_kernel`):
//          * Grid: `dim3(T, 4)` (1 warp = 32 threads per (t, s) stream, H == 2048)
//          * ZERO `__syncthreads()`, ZERO SMEM! 8x uint4 (64 BF16/thread) kept resident in registers
//            -> eliminates redundant second global pass over X and cuts 2x cross-warp barriers!
//          * Issues 2x `prefetch.global.L2` at cycle 0 to pull all 8 KiB of cold `gamma[s]` into L2
//            under X/block_out + warp-shuffle reduction, plus `L2::256B` 128-bit vectorized loads!
//        - L2A (`hc_up_mix_fp8_dec_l2_kernel`):
//          * Decouples winning Wave I1 Up geometry (512 CTAs = H/4, 4 K-warps, upfront L2::evict_first
//            W_up burst, single `__syncthreads()`, 4-lane warp-shuffle stream mix) from I1 `down_inj`!
//          * Consumes `hc_down_inj_fp8_tc_splitk_kernel`'s exact BF16 `M_down` (converting to clamped FP16
//            on load under W_up HBM latency) and L2-hot `X_norm` directly (0 extra gamma/inv_rms/WB work!).
//          * 0-way bank-conflict swizzled `sh_sm[4][T_MAX][16]` on BOTH write AND read!
// ============================================================================
template <bool DO_WRITEBACK>
__global__ __launch_bounds__(32, 16)
void hc_wb_per_stream_rmsnorm_dec_l2_kernel(
    __nv_bfloat16*       __restrict__ X,         // [T, 4, 2048] BF16 (updated in-place if DO_WRITEBACK)
    const __nv_bfloat16* __restrict__ block_out, // [T, 2048]    BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ inj,       // [T, 4]       FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ gamma,     // [4, 2048]    FP32
    __nv_bfloat16*       __restrict__ X_norm,    // [T, 4, 2048] BF16
    int T, float eps = 1e-6f
) {
    constexpr int H = 2048;
    const int t = blockIdx.x;
    const int s = blockIdx.y; // 0..3
    if (t >= T || s >= 4) return;
    const int lane = threadIdx.x; // 0..31

    // Kick off non-blocking L2 prefetch of ALL 8 KiB of cold gamma[s] (64 x 128B lines = 2 lines/lane)
    const float* gr_stream = gamma + static_cast<size_t>(s) * H;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(gr_stream + lane * 32));
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(gr_stream + 1024 + lane * 32));
#endif

    __nv_bfloat16* xr = X      + (static_cast<size_t>(t) * 4 + s) * H + lane * 8;
    const float*   gr = gr_stream + lane * 8;
    __nv_bfloat16* yr = X_norm + (static_cast<size_t>(t) * 4 + s) * H + lane * 8;

    // Issue all 8 x 16B loads of X upfront for full MLP; keep resident in registers for Pass 2!
    uint4 xbuf[8];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        xbuf[p] = fp8_ld_global_l2_256b_u4(xr + p * 256);
    }

    float ss = 0.0f;
    if constexpr (DO_WRITEBACK) {
        const float ws = 2.0f / (1.0f + __expf(-__ldg(inj + static_cast<size_t>(t) * 4 + s)));
        const __nv_bfloat16* br = block_out + static_cast<size_t>(t) * H + lane * 8;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint4 braw = fp8_ldg_l2_256b_u4(br + p * 256);
            auto*       xv   = reinterpret_cast<__nv_bfloat162*>(&xbuf[p]);
            const auto* bv   = reinterpret_cast<const __nv_bfloat162*>(&braw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(xv[j]);
                const float2 bf = __bfloat1622float2(bv[j]);
                const __nv_bfloat162 xn = __floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y));
                const float2 nf = __bfloat1622float2(xn);
                xv[j] = xn;
                ss = fmaf(nf.x, nf.x, ss);
                ss = fmaf(nf.y, nf.y, ss);
            }
            *reinterpret_cast<uint4*>(xr + p * 256) = xbuf[p];
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xbuf[p]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(xv[j]);
                ss = fmaf(xf.x, xf.x, ss);
                ss = fmaf(xf.y, xf.y, ss);
            }
        }
    }

    // Single-warp reduction: ZERO __syncthreads(), ZERO SMEM!
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    const float inv = rsqrtf(ss * (1.0f / static_cast<float>(H)) + eps);

    // Emit X_norm directly from register-resident xbuf (ZERO second X read!)
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const auto*  xv = reinterpret_cast<const __nv_bfloat162*>(&xbuf[p]);
        const float4 g0 = fp8_ldg_l2_256b_f4(gr + p * 256);
        const float4 g1 = fp8_ldg_l2_256b_f4(gr + p * 256 + 4);
        const float2 f0 = __bfloat1622float2(xv[0]);
        const float2 f1 = __bfloat1622float2(xv[1]);
        const float2 f2 = __bfloat1622float2(xv[2]);
        const float2 f3 = __bfloat1622float2(xv[3]);
        uint4 yraw;
        auto* yv = reinterpret_cast<__nv_bfloat162*>(&yraw);
        yv[0] = __floats2bfloat162_rn(f0.x * inv * g0.x, f0.y * inv * g0.y);
        yv[1] = __floats2bfloat162_rn(f1.x * inv * g0.z, f1.y * inv * g0.w);
        yv[2] = __floats2bfloat162_rn(f2.x * inv * g1.x, f2.y * inv * g1.y);
        yv[3] = __floats2bfloat162_rn(f3.x * inv * g1.z, f3.y * inv * g1.w);
        *reinterpret_cast<uint4*>(yr + p * 256) = yraw;
    }
}

template <bool FULL_TILE = true, int T_MAX = 8, bool FP16_MMA = true>
__global__ __launch_bounds__(128, 4)
void hc_up_mix_fp8_dec_l2_kernel(
    const __nv_bfloat16* __restrict__ M_down,   // [nt, 256] BF16
    const uint8_t*       __restrict__ W_up_fp8, // [4*H, 256] E4M3FN
    const float*         __restrict__ W_up_sc,  // [4*H] FP32
    const __nv_bfloat16* __restrict__ X_norm,   // [nt, 4*H] BF16
    __nv_bfloat16*       __restrict__ Y_out,    // [nt, H] BF16
    int H, int nt = T_MAX
) {
    constexpr int R       = 256;
    constexpr int N_TILES = T_MAX / 8;

    const int ch_base = blockIdx.x * 4; // H/4 = 512 CTAs (3.01 waves on 170 SMs!)
    if (ch_base >= H) return;

    const int tid  = threadIdx.x; // 128 threads = 4 K-warps (64 cols/warp across R=256)
    const int w    = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    // Upfront non-blocking HBM burst of ALL 4 KB W_up_fp8 (`L2::evict_first`)!
    // 16 M-rows = 4 streams x 4 channels: row r -> stream (r >> 2), local channel (r & 3)
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const int ld_r0  = lane >> 2; // 0..7
    const int ld_c16 = lane & 3;  // 0..3
    const int ld_c   = ld_c16 * 16;
    const int sc_ld  = (ld_c16 ^ (ld_r0 >> 1)) * 16;
    const int g_row0 = (ld_r0 >> 2) * H + ch_base + (ld_r0 & 3);
    const int g_row1 = (2 + (ld_r0 >> 2)) * H + ch_base + (ld_r0 & 3);
    const uint4 wr0 = ldg_stream_u4(reinterpret_cast<const uint4*>(
        W_up_fp8 + static_cast<size_t>(g_row0) * R + w * 64 + ld_c), l2_pol);
    const uint4 wr1 = ldg_stream_u4(reinterpret_cast<const uint4*>(
        W_up_fp8 + static_cast<size_t>(g_row1) * R + w * 64 + ld_c), l2_pol);

    // Non-aliased SMEM (10.5 KiB @ T_MAX=8, 17.0 KiB @ T_MAX=16 -> 5+ CTAs/SM) eliminates extra __syncthreads()!
    __shared__ alignas(16) uint8_t  sh_w[4][16][64];     // 4,096 B (per-warp private)
    __shared__ alignas(16) uint16_t sh_m[4][T_MAX][72];  // 4,608 B or 9,216 B (0-way bank conflict!)
    __shared__ alignas(16) float    sh_sm[4][T_MAX][16]; // 2,048 B or 4,096 B (XOR-swizzled -> 0-way R/W!)

    // Overlap M_down BF16 load (+ clamped FP16 conversion) under W_up HBM latency
    #pragma unroll
    for (int tk = 0; tk < T_MAX; ++tk) {
        uint32_t mv = (FULL_TILE || tk < nt)
            ? __ldg(reinterpret_cast<const uint32_t*>(
                M_down + static_cast<size_t>(tk) * R + w * 64 + lane * 2))
            : 0u;
        if constexpr (FP16_MMA) {
            mv = fp8_bf16x2_to_f16x2_clamped_u32(mv);
        }
        *reinterpret_cast<uint32_t*>(&sh_m[w][tk][lane * 2]) = mv;
    }

    *reinterpret_cast<uint4*>(&sh_w[w][ld_r0][sc_ld])     = wr0;
    *reinterpret_cast<uint4*>(&sh_w[w][ld_r0 + 8][sc_ld]) = wr1;
    __syncwarp();

    float d[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < 64; ks += 16) {
        const int sc_w = ((ks >> 4) ^ (g >> 1)) * 16;
        const uint16_t p0 = *reinterpret_cast<const uint16_t*>(&sh_w[w][g][sc_w + t * 2]);
        const uint16_t p1 = *reinterpret_cast<const uint16_t*>(&sh_w[w][g + 8][sc_w + t * 2]);
        const uint16_t p2 = *reinterpret_cast<const uint16_t*>(&sh_w[w][g][sc_w + 8 + t * 2]);
        const uint16_t p3 = *reinterpret_cast<const uint16_t*>(&sh_w[w][g + 8][sc_w + 8 + t * 2]);
        if constexpr (FP16_MMA) {
            const uint32_t a0 = fp8_e4m3x2_to_f16x2_u32(p0);
            const uint32_t a1 = fp8_e4m3x2_to_f16x2_u32(p1);
            const uint32_t a2 = fp8_e4m3x2_to_f16x2_u32(p2);
            const uint32_t a3 = fp8_e4m3x2_to_f16x2_u32(p3);
            #pragma unroll
            for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_m[w][nt_i * 8 + g][ks + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_m[w][nt_i * 8 + g][ks + 8 + t * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        } else {
            const uint32_t a0 = fp8_e4m3x2_to_bf16x2_u32(p0);
            const uint32_t a1 = fp8_e4m3x2_to_bf16x2_u32(p1);
            const uint32_t a2 = fp8_e4m3x2_to_bf16x2_u32(p2);
            const uint32_t a3 = fp8_e4m3x2_to_bf16x2_u32(p3);
            #pragma unroll
            for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_m[w][nt_i * 8 + g][ks + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_m[w][nt_i * 8 + g][ks + 8 + t * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
    }

    // 0-way bank-conflict swizzled store to sh_sm[w][tk_p][row_p]
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk0  = nt_i * 8 + t * 2;
        const int tk1  = tk0 + 1;
        const int tk0p = tk0 ^ ((tk0 & 4) >> 2);
        const int tk1p = tk1 ^ ((tk1 & 4) >> 2);
        const int r0p  = g ^ ((tk0 & 2) << 2);
        const int r1p  = (g + 8) ^ ((tk0 & 2) << 2);
        sh_sm[w][tk0p][r0p] = d[nt_i][0];
        sh_sm[w][tk1p][r0p] = d[nt_i][1];
        sh_sm[w][tk0p][r1p] = d[nt_i][2];
        sh_sm[w][tk1p][r1p] = d[nt_i][3];
    }

    // THE ONLY __syncthreads() IN THE ENTIRE KERNEL!
    __syncthreads();

    // 128 threads = 8 tokens x 4 channels x 4 adjacent stream lanes -> 0-bank-conflict read + warp-shuffle mix!
    const int tk_l  = tid >> 4;       // 0..7
    const int ch_l  = (tid >> 2) & 3; // 0..3
    const int st_s  = tid & 3;        // 0..3
    const int row   = st_s * 4 + ch_l;
    const int g_row = st_s * H + ch_base + ch_l;
    const int H4    = 4 * H;

    const float w_sc = __ldg(W_up_sc + g_row);

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk  = nt_i * 8 + tk_l;
        const int tkp = tk ^ ((tk & 4) >> 2);
        const int rp  = row ^ ((tk & 2) << 2);
        float contrib = 0.0f;
        if (FULL_TILE || tk < nt) {
            const float dot  = sh_sm[0][tkp][rp] + sh_sm[1][tkp][rp]
                             + sh_sm[2][tkp][rp] + sh_sm[3][tkp][rp];
            const float gate = 1.0f / (1.0f + __expf(-(dot * w_sc)));
            const float xnv  = __bfloat162float(__ldg(X_norm + static_cast<size_t>(tk) * H4 + g_row));
            contrib = xnv * gate;
        }
        // Convergent across all 32 lanes even when nt is odd!
        contrib += __shfl_xor_sync(0xffffffffu, contrib, 1, 4);
        contrib += __shfl_xor_sync(0xffffffffu, contrib, 2, 4);
        if (st_s == 0 && (FULL_TILE || tk < nt)) {
            Y_out[static_cast<size_t>(tk) * H + ch_base + ch_l] = __float2bfloat16(contrib * 0.25f);
        }
    }
}

// ============================================================================
// 3B-R3) Wave R3 — Blackwell sm_120a FP8 Dynamic HC Decode Optimizations (`OPTC_HC_DEC_R3`)
//   - `hc_wb_per_stream_rmsnorm_dec_r3_kernel<DO_WRITEBACK, N_WARPS>`:
//       8-warp (256 threads/stream) 256-bit `LDG.256` on cold `gamma` (`L1::no_allocate.L2::evict_first.L2::256B`)
//       + `uint4` X & block_out loads, 38 regs, 32B SMEM, 0B spills (-33..40 us/r L1 / -25..27%).
//   - `hc_up_mix_fp8_t1_r3_kernel`:
//       128-thread `LDG.256` `L2::evict_first` T=1 Up-Mix (32 regs, 512B SMEM, 0B spills, 0-bit diff, -30 us/r).
//   - `hc_up_mix_fp8_dec_r3_4kw_kernel<FULL_TILE, T_MAX>`:
//       4-K-warp batched Up-Mix using 1-inst `LDG.256` `L2::evict_first` on W_up (0B spills, 0-bit diff).
// ============================================================================
template <bool DO_WRITEBACK, int N_WARPS = 4>
__global__ __launch_bounds__(N_WARPS * 32, (N_WARPS == 1) ? 16 : ((N_WARPS <= 4) ? 8 : 4))
void hc_wb_per_stream_rmsnorm_dec_r3_kernel(
    __nv_bfloat16*       __restrict__ X,         // [T, 4, 2048] BF16
    const __nv_bfloat16* __restrict__ block_out, // [T, 2048]    BF16
    const float*         __restrict__ inj,       // [T, 4]       FP32
    const float*         __restrict__ gamma,     // [4, 2048]    FP32
    __nv_bfloat16*       __restrict__ X_norm,    // [T, 4, 2048] BF16
    int T, float eps = 1e-6f
) {
    static_assert(N_WARPS == 1 || N_WARPS == 2 || N_WARPS == 4 || N_WARPS == 8, "N_WARPS must be 1, 2, 4, or 8");
    constexpr int H = 2048;
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    if (t >= T || s >= 4) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* gr_stream = gamma + static_cast<size_t>(s) * H;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (N_WARPS == 1) {
        asm volatile("prefetch.global.L2 [%0];\n" :: "l"(gr_stream + lane * 32));
        asm volatile("prefetch.global.L2 [%0];\n" :: "l"(gr_stream + 1024 + lane * 32));
    } else if (tid < 64) {
        asm volatile("prefetch.global.L2 [%0];\n" :: "l"(gr_stream + tid * 32));
    }
#endif

    if constexpr (N_WARPS == 8) {
        // 256 threads/stream: 8 BF16 (16B) X/blk + 8 FP32 (32B LDG.256 evict_first) gamma per thread!
        __nv_bfloat16* xr = X      + (static_cast<size_t>(t) * 4 + s) * H + tid * 8;
        const float*   gr = gr_stream + tid * 8;
        __nv_bfloat16* yr = X_norm + (static_cast<size_t>(t) * 4 + s) * H + tid * 8;

        uint4 xraw = fp8_ld_global_l2_256b_u4(xr);
        float ss = 0.0f;
        if constexpr (DO_WRITEBACK) {
            const float ws = 2.0f / (1.0f + __expf(-__ldg(inj + static_cast<size_t>(t) * 4 + s)));
            const uint4 braw = fp8_ldg_l2_256b_u4(block_out + static_cast<size_t>(t) * H + tid * 8);
            auto*       xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&braw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(xv[j]);
                const float2 bf = __bfloat1622float2(bv[j]);
                const __nv_bfloat162 xn = __floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y));
                const float2 nf = __bfloat1622float2(xn);
                xv[j] = xn;
                ss = fmaf(nf.x, nf.x, ss);
                ss = fmaf(nf.y, nf.y, ss);
            }
            *reinterpret_cast<uint4*>(xr) = xraw;
        } else {
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(xv[j]);
                ss = fmaf(xf.x, xf.x, ss);
                ss = fmaf(xf.y, xf.y, ss);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        __shared__ float sh_w[8];
        if (lane == 0) sh_w[warp] = ss;
        __syncthreads();
        ss = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) ss += sh_w[w];
        const float inv = rsqrtf(ss * (1.0f / static_cast<float>(H)) + eps);

        const fp8_u32x8 g_a = fp8_r3_ldg256_evict(gr);
        const float*    ga  = reinterpret_cast<const float*>(&g_a);
        const auto*     xv  = reinterpret_cast<const __nv_bfloat162*>(&xraw);
        uint4 yraw;
        auto* yv = reinterpret_cast<__nv_bfloat162*>(&yraw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(xv[j]);
            yv[j] = __floats2bfloat162_rn(f.x * inv * ga[j * 2 + 0], f.y * inv * ga[j * 2 + 1]);
        }
        *reinterpret_cast<uint4*>(yr) = yraw;
    } else {
    constexpr int PASSES = 4 / N_WARPS; // 16 BF16/pass * 32 lanes * N_WARPS = 512*N_WARPS elems/pass
    constexpr int STEP   = 512 * N_WARPS;

    __nv_bfloat16* xr = X      + (static_cast<size_t>(t) * 4 + s) * H + tid * 16;
    const float*   gr = gr_stream + tid * 16;
    __nv_bfloat16* yr = X_norm + (static_cast<size_t>(t) * 4 + s) * H + tid * 16;

    fp8_u32x8 xbuf[PASSES];
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        xbuf[p] = fp8_r3_ld256_256b(xr + p * STEP);
    }

    float ss = 0.0f;
    if constexpr (DO_WRITEBACK) {
        const float ws = 2.0f / (1.0f + __expf(-__ldg(inj + static_cast<size_t>(t) * 4 + s)));
        const __nv_bfloat16* br = block_out + static_cast<size_t>(t) * H + tid * 16;
        fp8_u32x8 bbuf[PASSES];
        #pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            bbuf[p] = fp8_r3_ldg256_256b(br + p * STEP);
        }
        #pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            auto*       xv = reinterpret_cast<__nv_bfloat162*>(&xbuf[p]);
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&bbuf[p]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 xf = __bfloat1622float2(xv[j]);
                const float2 bf = __bfloat1622float2(bv[j]);
                const __nv_bfloat162 xn = __floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y));
                const float2 nf = __bfloat1622float2(xn);
                xv[j] = xn;
                ss = fmaf(nf.x, nf.x, ss);
                ss = fmaf(nf.y, nf.y, ss);
            }
            const uint4* xp = reinterpret_cast<const uint4*>(&xbuf[p]);
            *reinterpret_cast<uint4*>(xr + p * STEP)     = xp[0];
            *reinterpret_cast<uint4*>(xr + p * STEP + 8) = xp[1];
        }
    } else {
        #pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xbuf[p]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 xf = __bfloat1622float2(xv[j]);
                ss = fmaf(xf.x, xf.x, ss);
                ss = fmaf(xf.y, xf.y, ss);
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    if constexpr (N_WARPS > 1) {
        __shared__ float sh_w[N_WARPS];
        if (lane == 0) sh_w[warp] = ss;
        __syncthreads();
        ss = 0.0f;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) ss += sh_w[w];
    }
    const float inv = rsqrtf(ss * (1.0f / static_cast<float>(H)) + eps);

    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const auto*     xv  = reinterpret_cast<const __nv_bfloat162*>(&xbuf[p]);
        const fp8_u32x8 g_a = fp8_r3_ldg256_evict(gr + p * STEP);
        const fp8_u32x8 g_b = fp8_r3_ldg256_evict(gr + p * STEP + 8);
        const float*    ga  = reinterpret_cast<const float*>(&g_a);
        const float*    gb  = reinterpret_cast<const float*>(&g_b);
        uint4 y0, y1;
        auto* yv0 = reinterpret_cast<__nv_bfloat162*>(&y0);
        auto* yv1 = reinterpret_cast<__nv_bfloat162*>(&y1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(xv[j]);
            yv0[j] = __floats2bfloat162_rn(f.x * inv * ga[j * 2 + 0], f.y * inv * ga[j * 2 + 1]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(xv[4 + j]);
            yv1[j] = __floats2bfloat162_rn(f.x * inv * gb[j * 2 + 0], f.y * inv * gb[j * 2 + 1]);
        }
        *reinterpret_cast<uint4*>(yr + p * STEP)     = y0;
        *reinterpret_cast<uint4*>(yr + p * STEP + 8) = y1;
    }
    }
}

// Wave R3 T=1 LDG.256 HC-Up Decode (128 threads = 16 x 8-lane groups = 4 ch x 4 streams, 0 sh_y SMEM, 1 barrier!)
__global__ __launch_bounds__(128, 8)
void hc_up_mix_fp8_t1_r3_kernel(
    const __nv_bfloat16* __restrict__ M_down,   // [1, 256]
    const uint8_t*       __restrict__ W_up_fp8, // [4*H, 256]
    const float*         __restrict__ W_up_sc,  // [4*H]
    const __nv_bfloat16* __restrict__ X_norm,   // [1, 4*H]
    __nv_bfloat16*       __restrict__ Y_out,    // [1, H]
    int H
) {
    constexpr int R = 256;
    const int ch_base = blockIdx.x * 4;
    if (ch_base >= H) return;
    const int tid  = threadIdx.x; // 128 threads = 4 warps; each warp = 4 streams x 8 lanes = 1 channel!
    const int ch_l = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int s    = lane >> 3;   // 0..3 -> stream
    const int k8   = lane & 7;    // 0..7 -> 32 bytes/lane = full 256B row across 8 lanes!

    const int row = s * H + ch_base + ch_l;
    // Issue LDG.256 L1::no_allocate.L2::evict_first upfront!
    const fp8_u32x8 w256 = fp8_r3_ldg256_evict(W_up_fp8 + static_cast<size_t>(row) * R + k8 * 32);

    // Load M_down into SMEM once (256 BF16 = 512 B)
    __shared__ alignas(16) __nv_bfloat16 sh_m[256];
    *reinterpret_cast<uint32_t*>(&sh_m[tid * 2]) = __ldg(reinterpret_cast<const uint32_t*>(M_down + tid * 2));
    __syncthreads();

    const uint32_t wu[8] = {w256.x0, w256.x1, w256.x2, w256.x3, w256.x4, w256.x5, w256.x6, w256.x7};
    float acc = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint4 m4 = *reinterpret_cast<const uint4*>(&sh_m[k8 * 32 + p * 8]);
        const __nv_bfloat162* mv = reinterpret_cast<const __nv_bfloat162*>(&m4);
        const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p * 2 + 0] & 0xFFFFu));
        const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p * 2 + 0] >> 16));
        const float2 wf2 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p * 2 + 1] & 0xFFFFu));
        const float2 wf3 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p * 2 + 1] >> 16));
        const float2 mf0 = __bfloat1622float2(mv[0]);
        const float2 mf1 = __bfloat1622float2(mv[1]);
        const float2 mf2 = __bfloat1622float2(mv[2]);
        const float2 mf3 = __bfloat1622float2(mv[3]);
        acc = fmaf(wf0.x, mf0.x, fmaf(wf0.y, mf0.y, fmaf(wf1.x, mf1.x, fmaf(wf1.y, mf1.y, acc))));
        acc = fmaf(wf2.x, mf2.x, fmaf(wf2.y, mf2.y, fmaf(wf3.x, mf3.x, fmaf(wf3.y, mf3.y, acc))));
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4, 8);

    // k8 == 0 of each stream (lanes 0, 8, 16, 24) holds stream s's dot product -> mix in-warp (0 SMEM, 0 barrier!)
    float contrib = 0.0f;
    if (k8 == 0) {
        const float gate = 1.0f / (1.0f + __expf(-(acc * __ldg(W_up_sc + row))));
        contrib = __bfloat162float(__ldg(X_norm + row)) * gate;
    }
    contrib += __shfl_xor_sync(0xffffffffu, contrib, 8);
    contrib += __shfl_xor_sync(0xffffffffu, contrib, 16);
    if (lane == 0) {
        Y_out[ch_base + ch_l] = __float2bfloat16(contrib * 0.25f);
    }
}

// Wave R3 Batched LDG.256 4-K-Warp HC-Up Decode (512 CTAs x 128 threads = 4 K-warps x 64 cols!)
//   Upgrades `hc_up_mix_fp8_dec_l2_kernel` with ONE SINGLE native Blackwell `LDG.256`
//   (`ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v4.b64`) per thread loading ALL 4 KiB
//   of W_up_fp8 per CTA (ZERO `createpolicy`, HALF the LDG instructions!), keeping the exact
//   128-thread 1-barrier epilogue!
template <bool FULL_TILE = true, int T_MAX = 8>
__global__ __launch_bounds__(128, 4)
void hc_up_mix_fp8_dec_r3_4kw_kernel(
    const __nv_bfloat16* __restrict__ M_down,   // [nt, 256] BF16
    const uint8_t*       __restrict__ W_up_fp8, // [4*H, 256] E4M3FN
    const float*         __restrict__ W_up_sc,  // [4*H] FP32
    const __nv_bfloat16* __restrict__ X_norm,   // [nt, 4*H] BF16
    __nv_bfloat16*       __restrict__ Y_out,    // [nt, H] BF16
    int H, int nt = T_MAX
) {
    constexpr int R       = 256;
    constexpr int N_TILES = T_MAX / 8;

    const int ch_base = blockIdx.x * 4;
    if (ch_base >= H) return;

    const int tid  = threadIdx.x; // 128 threads = 4 K-warps (64 cols/warp across R=256)
    const int w    = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    // ONE SINGLE LDG.256 per thread loads ALL 16 rows x 64B = 1024B/warp = 4 KiB/CTA upfront!
    const int ld_r   = lane >> 1; // 0..15 (16 rows = 4 streams x 4 channels)
    const int ld_c32 = lane & 1;  // 0..1  (2 x 32B = 64B/row/warp)
    const int g_row  = (ld_r >> 2) * H + ch_base + (ld_r & 3);
    const fp8_u32x8 wr = fp8_r3_ldg256_evict(
        W_up_fp8 + static_cast<size_t>(g_row) * R + w * 64 + ld_c32 * 32);

    __shared__ alignas(16) uint8_t  sh_w[4][16][64];     // 4,096 B
    __shared__ alignas(16) uint16_t sh_m[4][T_MAX][72];  // 4,608 B or 9,216 B
    __shared__ alignas(16) float    sh_sm[4][T_MAX][16]; // 2,048 B or 4,096 B

    // Overlap M_down BF16 -> clamped FP16 conversion under W_up LDG.256 latency!
    #pragma unroll
    for (int tk = 0; tk < T_MAX; ++tk) {
        uint32_t mv = (FULL_TILE || tk < nt)
            ? __ldg(reinterpret_cast<const uint32_t*>(M_down + static_cast<size_t>(tk) * R + w * 64 + lane * 2))
            : 0u;
        mv = fp8_bf16x2_to_f16x2_clamped_u32(mv);
        *reinterpret_cast<uint32_t*>(&sh_m[w][tk][lane * 2]) = mv;
    }

    const int c16_a = ld_c32 * 2;
    const int c16_b = c16_a + 1;
    const int sc_a  = (c16_a ^ ((ld_r >> 1) & 3)) * 16;
    const int sc_b  = (c16_b ^ ((ld_r >> 1) & 3)) * 16;
    *reinterpret_cast<uint4*>(&sh_w[w][ld_r][sc_a]) = make_uint4(wr.x0, wr.x1, wr.x2, wr.x3);
    *reinterpret_cast<uint4*>(&sh_w[w][ld_r][sc_b]) = make_uint4(wr.x4, wr.x5, wr.x6, wr.x7);
    __syncwarp();

    float d[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;

    #pragma unroll
    for (int ks = 0; ks < 64; ks += 16) {
        const int sc_w = ((ks >> 4) ^ (g >> 1)) * 16;
        const uint16_t p0 = *reinterpret_cast<const uint16_t*>(&sh_w[w][g][sc_w + t * 2]);
        const uint16_t p1 = *reinterpret_cast<const uint16_t*>(&sh_w[w][g + 8][sc_w + t * 2]);
        const uint16_t p2 = *reinterpret_cast<const uint16_t*>(&sh_w[w][g][sc_w + 8 + t * 2]);
        const uint16_t p3 = *reinterpret_cast<const uint16_t*>(&sh_w[w][g + 8][sc_w + 8 + t * 2]);
        const uint32_t a0 = fp8_e4m3x2_to_f16x2_u32(p0);
        const uint32_t a1 = fp8_e4m3x2_to_f16x2_u32(p1);
        const uint32_t a2 = fp8_e4m3x2_to_f16x2_u32(p2);
        const uint32_t a3 = fp8_e4m3x2_to_f16x2_u32(p3);
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_m[w][nt_i * 8 + g][ks + t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_m[w][nt_i * 8 + g][ks + 8 + t * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk0  = nt_i * 8 + t * 2;
        const int tk1  = tk0 + 1;
        const int tk0p = tk0 ^ ((tk0 & 4) >> 2);
        const int tk1p = tk1 ^ ((tk1 & 4) >> 2);
        const int r0p  = g ^ ((tk0 & 2) << 2);
        const int r1p  = (g + 8) ^ ((tk0 & 2) << 2);
        sh_sm[w][tk0p][r0p] = d[nt_i][0];
        sh_sm[w][tk1p][r0p] = d[nt_i][1];
        sh_sm[w][tk0p][r1p] = d[nt_i][2];
        sh_sm[w][tk1p][r1p] = d[nt_i][3];
    }
    __syncthreads();

    const int tk_l     = tid >> 4;
    const int ch_l     = (tid >> 2) & 3;
    const int st_s     = tid & 3;
    const int row      = st_s * 4 + ch_l;
    const int ep_g_row = st_s * H + ch_base + ch_l;
    const int H4       = 4 * H;
    const float w_sc   = __ldg(W_up_sc + ep_g_row);

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk  = nt_i * 8 + tk_l;
        const int tkp = tk ^ ((tk & 4) >> 2);
        const int rp  = row ^ ((tk & 2) << 2);
        float contrib = 0.0f;
        if (FULL_TILE || tk < nt) {
            const float dot  = sh_sm[0][tkp][rp] + sh_sm[1][tkp][rp]
                             + sh_sm[2][tkp][rp] + sh_sm[3][tkp][rp];
            const float gate = 1.0f / (1.0f + __expf(-(dot * w_sc)));
            const float xnv  = __bfloat162float(__ldg(X_norm + static_cast<size_t>(tk) * H4 + ep_g_row));
            contrib = xnv * gate;
        }
        contrib += __shfl_xor_sync(0xffffffffu, contrib, 1, 4);
        contrib += __shfl_xor_sync(0xffffffffu, contrib, 2, 4);
        if (st_s == 0 && (FULL_TILE || tk < nt)) {
            Y_out[static_cast<size_t>(tk) * H + ch_base + ch_l] = __float2bfloat16(contrib * 0.25f);
        }
    }
}

// ============================================================================
// 3C) Fused Dynamic HC FP8-E4M3 — Prefill T >= 32 Zero-X_norm `m16n8k32` Kernels
//     - Reuses `hc_wb_invrms_inj_prefill_kernel` (1 pass writeback + inv_rms + W_inj!)
//     - `hc_down_1pass_sk_fp8_turnstile_kernel<FAST_PREFILL>`:
//       * Wave F4 (`FAST_PREFILL = true`, default): SK=16 (128 CTAs @ T=512 on 170 SMs!),
//         1 `__syncthreads()` per step (down from 2!), `single_stream` hoisting, unrolled `issue_w`
//         & `load_quant_x`, hoisted `xs0/xs1` (4x fewer SMEM loads), self-resetting turnstile -> `(M_fp8, M_sc)`!
//     - `hc_up_mix_fp8_2stage_znorm_kernel<FAST_PREFILL>`:
//       * Wave F4 (`FAST_PREFILL = true`, default): 2-stage cp.async + `m16n8k32` (`#pragma unroll 1`
//         for <= 96 regs!), Blackwell `tanh.approx.f16x2` sigmoid (4x fewer SFU ops!), 0-bank-conflict
//         1-token-per-warp coalesced epilogue -> `Y_out` directly (NO WHT-64!)
// ============================================================================
template <bool FAST_PREFILL = true, bool HOIST_FP16 = false>
__global__ __launch_bounds__(256, 2)
void hc_down_1pass_sk_fp8_turnstile_kernel(
    const __nv_bfloat16* __restrict__ X,             // [T_cur, 4H] BF16
    const float*         __restrict__ inv_rms,       // [T_cur, 4] FP32
    const float*         __restrict__ gamma,         // [4H] FP32
    const uint8_t*       __restrict__ W_down_fp8,    // [R, 4H] E4M3FN (R == 256)
    const float*         __restrict__ W_down_sc,     // [R] FP32
    __nv_bfloat16*       __restrict__ partial_bf16,  // [SK, T_cur, R] BF16
    uint8_t*             __restrict__ M_fp8,         // [T_cur, R] E4M3FN
    float*               __restrict__ M_sc,          // [T_cur] FP32
    uint32_t*            __restrict__ sk_done,       // [(T_cur+63)/64] zero-init self-resetting (or nullptr)
    int T_cur, int H, int R, int SK
) {
    const int t_blk    = blockIdx.x;
    const int tok_base = t_blk * 64;
    const int sk       = blockIdx.y;
    if (tok_base >= T_cur || sk >= SK) return;

    const int H4       = 4 * H;
    const int k_per_sk = ((H4 / SK) + 63) & ~63;
    const int k_beg    = sk * k_per_sk;
    const int k_end    = min(H4, k_beg + k_per_sk);
    if (k_beg >= k_end) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (4 R-warps x 2 T-warps)
    const int warp = tid >> 5;
    const int wn   = warp >> 1;   // 0..3 -> 64 R-rows each (4 x 16 = 256)
    const int wt   = warp & 1;    // 0..1 -> 32 tokens each (4 x 8 = 32)
    const int lane = tid & 31;

    // 41.75 KB static SMEM -> 2 CTAs/SM on sm_120a!
    union alignas(16) ShMem {
        uint8_t       w[2][256][64];   // 32,768 B
        __nv_bfloat16 out[64][256];    // 32,768 B (post-K-loop epilogue)
    };
    __shared__ alignas(16) ShMem   sh;
    __shared__ alignas(16) uint8_t sh_xq[2][64][64]; //  8,192 B
    __shared__ alignas(16) float   sh_xsc[2][64];    //    512 B
    __shared__ alignas(16) float   sh_ir[64][4];     //  1,024 B
    __shared__ int                 sh_is_last;
    __shared__ int                 sh_ep_st;

    if (tid == 0) {
        sh_ep_st = k_beg / H;
    }
    if (tid < 64) {
        const int tg = tok_base + tid;
        if (tg < T_cur) {
            *reinterpret_cast<float4*>(&sh_ir[tid][0]) =
                *reinterpret_cast<const float4*>(inv_rms + static_cast<size_t>(tg) * 4);
        } else {
            *reinterpret_cast<float4*>(&sh_ir[tid][0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    float tot[4][4][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;
        }
    }

    auto issue_w = [&](int stage, int k0) {
        const int w_r0  = tid >> 2;
        const int w_c16 = tid & 3;
        #pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int wr   = w_r0 + p * 64;
            const int sc16 = w_c16 ^ ((wr >> 1) & 3);
            if constexpr (FAST_PREFILL) {
                fp8_cp_async_cg_16(
                    &sh.w[stage][wr][sc16 << 4],
                    W_down_fp8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4));
            } else {
                fp8_cp_async_cg_16_l2_256b(
                    &sh.w[stage][wr][sc16 << 4],
                    W_down_fp8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4));
            }
        }
        fp8_cp_async_commit();
    };

    auto load_quant_x = [&](int stage, int k0) {
        const int x_r0  = tid >> 3;        // 0..31 (8 threads per token row across 64 cols!)
        const int x_c   = (tid & 7) * 8;   // 0, 8, ..., 56
        const int x_c16 = (tid & 7) >> 1;  // 0..3
        const int x_h8  = (tid & 1) << 3;  // 0 or 8

        if constexpr (!FAST_PREFILL) {
            const int st_s = (H == 2048) ? (k0 >> 11) : (k0 / H);
            #pragma unroll 1
            for (int p = 0; p < 2; ++p) {
                const int xr = x_r0 + p * 32;
                const int tg = tok_base + xr;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
                float amax = 0.0f;
                if (tg < T_cur) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(tg) * H4 + k0 + x_c);
                    const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float ir = sh_ir[xr][st_s];
                    {
                        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c));
                        const float2 f0 = __bfloat1622float2(bv[0]);
                        const float2 f1 = __bfloat1622float2(bv[1]);
                        v0 = f0.x * ir * g0.x; v1 = f0.y * ir * g0.y;
                        v2 = f1.x * ir * g0.z; v3 = f1.y * ir * g0.w;
                    }
                    {
                        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c + 4));
                        const float2 f2 = __bfloat1622float2(bv[2]);
                        const float2 f3 = __bfloat1622float2(bv[3]);
                        v4 = f2.x * ir * g1.x; v5 = f2.y * ir * g1.y;
                        v6 = f3.x * ir * g1.z; v7 = f3.y * ir * g1.w;
                    }
                    amax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                 fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
                const float sc     = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
                const float inv_sc = (tg < T_cur) ? (1.0f / sc) : 0.0f;
                if ((tid & 7) == 0) sh_xsc[stage][xr] = (tg < T_cur) ? sc : 0.0f;
                uint2 q2;
                q2.x = fp8_f32x4_to_e4m3x4_u32(v0 * inv_sc, v1 * inv_sc, v2 * inv_sc, v3 * inv_sc);
                q2.y = fp8_f32x4_to_e4m3x4_u32(v4 * inv_sc, v5 * inv_sc, v6 * inv_sc, v7 * inv_sc);
                const int sc16 = x_c16 ^ ((xr >> 1) & 3);
                *reinterpret_cast<uint2*>(&sh_xq[stage][xr][(sc16 << 4) + x_h8]) = q2;
            }
        } else {
            // FAST_PREFILL single-stream CTA ((H % 256)==0 && (SK % 4)==0): apply inv_rms ONCE in epilogue!
            #pragma unroll 1
            for (int p = 0; p < 2; ++p) {
                const int xr = x_r0 + p * 32;
                const int tg = tok_base + xr;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
                float amax = 0.0f;
                if (tg < T_cur) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(tg) * H4 + k0 + x_c);
                    const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    {
                        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c));
                        const float2 f0 = __bfloat1622float2(bv[0]);
                        const float2 f1 = __bfloat1622float2(bv[1]);
                        v0 = f0.x * g0.x; v1 = f0.y * g0.y;
                        v2 = f1.x * g0.z; v3 = f1.y * g0.w;
                    }
                    {
                        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c + 4));
                        const float2 f2 = __bfloat1622float2(bv[2]);
                        const float2 f3 = __bfloat1622float2(bv[3]);
                        v4 = f2.x * g1.x; v5 = f2.y * g1.y;
                        v6 = f3.x * g1.z; v7 = f3.y * g1.w;
                    }
                    amax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                 fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
                // HOIST_FP16: scale X tile (64 elems) to [-1.75, +1.75] -> 64*448*1.75 = 50,176 < 65,504 (100% overflow-proof!)
                constexpr float kInvXMax = HOIST_FP16 ? (1.0f / 1.75f) : (1.0f / 448.0f);
                const float sc     = fmaxf(amax * kInvXMax, 1e-12f);
                const float inv_sc = (tg < T_cur) ? (1.0f / sc) : 0.0f;
                if ((tid & 7) == 0) sh_xsc[stage][xr] = (tg < T_cur) ? sc : 0.0f;
                uint2 q2;
                q2.x = fp8_f32x4_to_e4m3x4_u32(v0 * inv_sc, v1 * inv_sc, v2 * inv_sc, v3 * inv_sc);
                q2.y = fp8_f32x4_to_e4m3x4_u32(v4 * inv_sc, v5 * inv_sc, v6 * inv_sc, v7 * inv_sc);
                const int sc16 = x_c16 ^ ((xr >> 1) & 3);
                *reinterpret_cast<uint2*>(&sh_xq[stage][xr][(sc16 << 4) + x_h8]) = q2;
            }
        }
    };

    if constexpr (FAST_PREFILL) {
        // 1-barrier-per-step 2-stage pipeline (cuts __syncthreads() in half, minimal live loop regs!)
        issue_w(0, k_beg);
        load_quant_x(0, k_beg);
        fp8_cp_async_wait<0>();
        __syncthreads();

        int cur = 0;
        #pragma unroll 1
        for (int k0 = k_beg; k0 < k_end; k0 += 64) {
            const int nxt = cur ^ 1;
            const int kn  = k0 + 64;
            if (kn < k_end) {
                issue_w(nxt, kn);
            }

            if constexpr (HOIST_FP16) {
                // Wave G1c: Hoist ldmatrix.x2 (X) + ldmatrix.x4 (W) + sh_xsc OUT of rn x tm double loop (4x fewer SMEM loads!)
                // + full-rate consumer sm_120a `m16n8k32.f16.e4m3.e4m3.f16` (promoted to FP32 every BK=64 tile -> 0 overflow!)
                float xs0[4], xs1[4];
                uint32_t b0_0[4], b1_0[4], b0_1[4], b1_1[4];
                const int c16_b0 = (lane >> 3) & 1;
                const int c16_b1 = 2 + c16_b0;
                #pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    const int lt = wt * 32 + tm * 8 + (lane & 3) * 2;
                    xs0[tm] = sh_xsc[cur][lt + 0];
                    xs1[tm] = sh_xsc[cur][lt + 1];
                    const int xr = wt * 32 + tm * 8 + (lane & 7);
                    const uint32_t ax0 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh_xq[cur][xr][(c16_b0 ^ ((xr >> 1) & 3)) << 4]));
                    const uint32_t ax1 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh_xq[cur][xr][(c16_b1 ^ ((xr >> 1) & 3)) << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                 : "=r"(b0_0[tm]), "=r"(b1_0[tm]) : "r"(ax0));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                 : "=r"(b0_1[tm]), "=r"(b1_1[tm]) : "r"(ax1));
                }
                const int c16_a0 = (lane >> 4);
                const int c16_a1 = 2 + c16_a0;
                #pragma unroll
                for (int rn = 0; rn < 4; ++rn) {
                    const int wr = wn * 64 + rn * 16 + (lane & 15);
                    uint32_t dh0[4] = {0u, 0u, 0u, 0u};
                    uint32_t dh1[4] = {0u, 0u, 0u, 0u};
                    uint32_t a0, a1, a2, a3;
                    const uint32_t aw0 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a0 ^ ((wr >> 1) & 3)) << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw0));
                    #pragma unroll
                    for (int tm = 0; tm < 4; ++tm) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                            "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                            : "+r"(dh0[tm]), "+r"(dh1[tm])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0[tm]), "r"(b1_0[tm]));
                    }
                    const uint32_t aw1 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a1 ^ ((wr >> 1) & 3)) << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw1));
                    #pragma unroll
                    for (int tm = 0; tm < 4; ++tm) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                            "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                            : "+r"(dh0[tm]), "+r"(dh1[tm])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1[tm]), "r"(b1_1[tm]));
                    }
                    #pragma unroll
                    for (int tm = 0; tm < 4; ++tm) {
                        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dh0[tm]));
                        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dh1[tm]));
                        tot[rn][tm][0] = fmaf(f01.x, xs0[tm], tot[rn][tm][0]);
                        tot[rn][tm][1] = fmaf(f01.y, xs1[tm], tot[rn][tm][1]);
                        tot[rn][tm][2] = fmaf(f23.x, xs0[tm], tot[rn][tm][2]);
                        tot[rn][tm][3] = fmaf(f23.y, xs1[tm], tot[rn][tm][3]);
                    }
                }
            } else {
                #pragma unroll
                for (int rn = 0; rn < 4; ++rn) {
                    const int wr = wn * 64 + rn * 16 + (lane & 15);
                    #pragma unroll
                    for (int tm = 0; tm < 4; ++tm) {
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        const int xr = wt * 32 + tm * 8 + (lane & 7);
                        #pragma unroll
                        for (int k32 = 0; k32 < 2; ++k32) {
                            const int c16_a = (k32 << 1) + (lane >> 4);
                            const int c16_b = (k32 << 1) + ((lane >> 3) & 1);
                            uint32_t a0, a1, a2, a3, b0, b1;
                            const uint32_t aw = static_cast<uint32_t>(
                                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a ^ ((wr >> 1) & 3)) << 4]));
                            const uint32_t ax = static_cast<uint32_t>(
                                __cvta_generic_to_shared(&sh_xq[cur][xr][(c16_b ^ ((xr >> 1) & 3)) << 4]));
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                         : "=r"(b0), "=r"(b1) : "r"(ax));
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                        }
                        const int lt = wt * 32 + tm * 8 + (lane & 3) * 2;
                        const float xs0 = sh_xsc[cur][lt + 0];
                        const float xs1 = sh_xsc[cur][lt + 1];
                        tot[rn][tm][0] = fmaf(d0, xs0, tot[rn][tm][0]);
                        tot[rn][tm][1] = fmaf(d1, xs1, tot[rn][tm][1]);
                        tot[rn][tm][2] = fmaf(d2, xs0, tot[rn][tm][2]);
                        tot[rn][tm][3] = fmaf(d3, xs1, tot[rn][tm][3]);
                    }
                }
            }

            if (kn < k_end) {
                load_quant_x(nxt, kn);
                fp8_cp_async_wait<0>();
                __syncthreads();
                cur = nxt;
            }
        }
    } else {
        const int n_steps = (k_end - k_beg) >> 6;
        issue_w(0, k_beg);
        load_quant_x(0, k_beg);

        #pragma unroll 1
        for (int step = 0; step < n_steps; ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            if (step + 1 < n_steps) {
                issue_w(nxt, k_beg + ((step + 1) << 6));
                fp8_cp_async_wait<1>();
            } else {
                fp8_cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int rn = 0; rn < 4; ++rn) {
                const int wr = wn * 64 + rn * 16 + (lane & 15);
                #pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    const int xr = wt * 32 + tm * 8 + (lane & 7);
                    #pragma unroll
                    for (int k32 = 0; k32 < 2; ++k32) {
                        const int c16_a = (k32 << 1) + (lane >> 4);
                        const int c16_b = (k32 << 1) + ((lane >> 3) & 1);
                        uint32_t a0, a1, a2, a3, b0, b1;
                        const uint32_t aw = static_cast<uint32_t>(
                            __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a ^ ((wr >> 1) & 3)) << 4]));
                        const uint32_t ax = static_cast<uint32_t>(
                            __cvta_generic_to_shared(&sh_xq[cur][xr][(c16_b ^ ((xr >> 1) & 3)) << 4]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                     : "=r"(b0), "=r"(b1) : "r"(ax));
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    }
                    const int lt = wt * 32 + tm * 8 + (lane & 3) * 2;
                    const float xs0 = sh_xsc[cur][lt + 0];
                    const float xs1 = sh_xsc[cur][lt + 1];
                    tot[rn][tm][0] = fmaf(d0, xs0, tot[rn][tm][0]);
                    tot[rn][tm][1] = fmaf(d1, xs1, tot[rn][tm][1]);
                    tot[rn][tm][2] = fmaf(d2, xs0, tot[rn][tm][2]);
                    tot[rn][tm][3] = fmaf(d3, xs1, tot[rn][tm][3]);
                }
            }

            if (step + 1 < n_steps) {
                load_quant_x(nxt, k_beg + ((step + 1) << 6));
                __syncthreads();
            }
        }
    }

    __syncthreads(); // Finish reading sh.w before writing aliased sh.out
    const int ep_st = FAST_PREFILL ? sh_ep_st : 0;
    const int g = lane >> 2;
    const int t = lane & 3;
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int r0 = wn * 64 + rn * 16 + g, r1 = r0 + 8;
        const float wsc0 = __ldg(W_down_sc + r0) * 0.25f;
        const float wsc1 = __ldg(W_down_sc + r1) * 0.25f;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int lt = wt * 32 + tm * 8 + t * 2;
            const float ir0 = FAST_PREFILL ? sh_ir[lt + 0][ep_st] : 1.0f;
            const float ir1 = FAST_PREFILL ? sh_ir[lt + 1][ep_st] : 1.0f;
            sh.out[lt + 0][r0] = __float2bfloat16(tot[rn][tm][0] * ir0 * wsc0);
            sh.out[lt + 1][r0] = __float2bfloat16(tot[rn][tm][1] * ir1 * wsc0);
            sh.out[lt + 0][r1] = __float2bfloat16(tot[rn][tm][2] * ir0 * wsc1);
            sh.out[lt + 1][r1] = __float2bfloat16(tot[rn][tm][3] * ir1 * wsc1);
        }
    }
    __syncthreads();

    // Store partial_bf16[sk, tok_base..+63, 256] via coalesced uint4 (8 BF16) stores!
    __nv_bfloat16* p_dst = partial_bf16 + static_cast<size_t>(sk) * T_cur * R;
    const int sr0 = tid >> 5;       // 0..7
    const int sc0 = (tid & 31) * 8; // 0, 8, ..., 248
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int lr = sr0 + p * 8;
        const int tg = tok_base + lr;
        if (tg < T_cur) {
            *reinterpret_cast<uint4*>(p_dst + static_cast<size_t>(tg) * R + sc0) =
                *reinterpret_cast<const uint4*>(&sh.out[lr][sc0]);
        }
    }

    if (sk_done == nullptr) return;

    __threadfence();
    __syncthreads();
    const int active_sk = min(SK, (H4 + k_per_sk - 1) / k_per_sk);
    if (tid == 0) {
        uint32_t prev = atomicAdd(&sk_done[t_blk], 1u);
        sh_is_last = (prev + 1u == static_cast<uint32_t>(active_sk)) ? 1 : 0;
        if (sh_is_last) sk_done[t_blk] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    // Last CTA reduces partial_bf16 across s=0..active_sk-1 -> SiLU -> per-token (M_fp8, M_sc)
    // 8 warps x 8 passes = 64 tokens; each warp reduces all 256 R-cols (8 cols/lane)!
    const int r_col = lane * 8;
    #pragma unroll 1
    for (int p = 0; p < 8; ++p) {
        const int lr = warp + p * 8;
        const int tg = tok_base + lr;
        if (tg >= T_cur) continue;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < active_sk; ++s) {
            uint4 raw;
            if (s == sk) {
                raw = *reinterpret_cast<const uint4*>(&sh.out[lr][r_col]);
            } else {
                const uint4* ptr = reinterpret_cast<const uint4*>(
                    partial_bf16 + (static_cast<size_t>(s) * T_cur + tg) * R + r_col);
                raw = __ldcg(ptr);
            }
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(bv[q]);
                acc[q * 2 + 0] += f.x;
                acc[q * 2 + 1] += f.y;
            }
        }
        float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            acc[q] = acc[q] / (1.0f + __expf(-acc[q])); // SiLU
            amax   = fmaxf(amax, fabsf(acc[q]));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        // When HOIST_FP16 is active, quantize M_fp8 to [-3.5, +3.5] for overflow-free FP16-accum in hc_up!
        constexpr float kInvMMax = HOIST_FP16 ? (1.0f / 3.5f) : (1.0f / 448.0f);
        const float sc     = fmaxf(amax * kInvMMax, 1e-12f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0) M_sc[tg] = sc;
        uint2 q2;
        q2.x = fp8_f32x4_to_e4m3x4_u32(acc[0] * inv_sc, acc[1] * inv_sc, acc[2] * inv_sc, acc[3] * inv_sc);
        q2.y = fp8_f32x4_to_e4m3x4_u32(acc[4] * inv_sc, acc[5] * inv_sc, acc[6] * inv_sc, acc[7] * inv_sc);
        *reinterpret_cast<uint2*>(M_fp8 + static_cast<size_t>(tg) * R + r_col) = q2;
    }
}

__global__ __launch_bounds__(256, 4)
void hc_down_sk_reduce_fp8_only_kernel(
    const __nv_bfloat16* __restrict__ partial_bf16,
    uint8_t*             __restrict__ M_fp8,
    float*               __restrict__ M_sc,
    int T_cur, int R, int SK,
    float inv_max_val = (1.0f / 448.0f)
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tg   = blockIdx.x * 8 + warp;
    if (tg >= T_cur) return;
    const int r_col = lane * 8;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < SK; ++s) {
        const uint4 raw = *reinterpret_cast<const uint4*>(
            partial_bf16 + (static_cast<size_t>(s) * T_cur + tg) * R + r_col);
        const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 f = __bfloat1622float2(bv[q]);
            acc[q * 2 + 0] += f.x;
            acc[q * 2 + 1] += f.y;
        }
    }
    float amax = 0.0f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        acc[q] = acc[q] / (1.0f + __expf(-acc[q]));
        amax   = fmaxf(amax, fabsf(acc[q]));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc     = fmaxf(amax * inv_max_val, 1e-12f);
    const float inv_sc = 1.0f / sc;
    if (lane == 0) M_sc[tg] = sc;
    uint2 q2;
    q2.x = fp8_f32x4_to_e4m3x4_u32(acc[0] * inv_sc, acc[1] * inv_sc, acc[2] * inv_sc, acc[3] * inv_sc);
    q2.y = fp8_f32x4_to_e4m3x4_u32(acc[4] * inv_sc, acc[5] * inv_sc, acc[6] * inv_sc, acc[7] * inv_sc);
    *reinterpret_cast<uint2*>(M_fp8 + static_cast<size_t>(tg) * R + r_col) = q2;
}

__global__ __launch_bounds__(256, 4)
void hc_inj_sk4_reduce_kernel(
    const float* __restrict__ inj_part, // [4, T_cur, 4] FP32
    float*       __restrict__ Inj_out,  // [T_cur, 4] FP32
    int T_cur
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T_cur * 4) return;
    const int tg = idx >> 2;
    const int r  = idx & 3;
    const size_t stride = static_cast<size_t>(T_cur) * 4ULL;
    const float v = inj_part[0 * stride + static_cast<size_t>(tg) * 4 + r]
                  + inj_part[1 * stride + static_cast<size_t>(tg) * 4 + r]
                  + inj_part[2 * stride + static_cast<size_t>(tg) * 4 + r]
                  + inj_part[3 * stride + static_cast<size_t>(tg) * 4 + r];
    Inj_out[static_cast<size_t>(tg) * 4 + r] = v;
}

// ============================================================================
// 3C-2) Wave H1 Item #1: Fused 1-Pass FP8 HC WB (+ Deferred MoE WB) + RMS + Down + Inj Prefill Kernel
//       - Exact algebraic 1-pass port of `hc_dyn_fused_wb_rms_down_inj_prefill_bm32_sk4_kernel` to FP8-E4M3!
//       - Each `SK=4` CTA owns 1 full stream `s = blockIdx.y in 0..3` (`BM=32`, `256` threads = `8` warps,
//         `36.6 KiB` SMEM -> 2 CTAs/SM, ~96 regs, 0B spills!)
//       - Single pass over `X_hc4[T_cur, 4, H]`: applies pending `branch_out` WB and/or deferred
//         `(moe_out + g_sh * shared_out)` WB in-place, simultaneously accumulates register-resident `ss`
//         and `W_inj` dot products AND `W_down` FP8 `m16n8k32` FP16-accum MMA (hoisted `ldmatrix.x2/x4`),
//         then multiplies final per-stream partials by `inv_rms = rsqrt(ss / H + eps)` (100% exact by linearity!).
//       - Self-resetting `sk_done[(T_cur+31)/32]` turnstile emits `(M_fp8, M_sc, Inj_out, inv_rms_out)` in 1 launch!
// ============================================================================
template <bool DO_WRITEBACK, bool HAS_DEFERRED_MOE, bool HAS_INJ>
__global__ __launch_bounds__(256, 2)
void hc_wb_down_inj_fp8_prefill_kernel(
    __nv_bfloat16*       __restrict__ X,              // [T_cur, 4*H] BF16 (updated in-place if WB or DEFERRED_MOE)
    const __nv_bfloat16* __restrict__ branch_out,     // [T_cur, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ beta,           // [T_cur, 4]   FP32 (unused if !DO_WRITEBACK)
    const __nv_bfloat16* __restrict__ moe_out,        // [T_cur, H]   BF16 (unused if !HAS_DEFERRED_MOE)
    const __nv_bfloat16* __restrict__ shared_out,     // [T_cur, H]   BF16 (nullable even if HAS_DEFERRED_MOE)
    const float*         __restrict__ moe_beta,       // [T_cur, 4]   FP32 (unused if !HAS_DEFERRED_MOE)
    const __nv_bfloat16* __restrict__ mlp_x_in,       // [T_cur, H]   BF16 (nullable -> g_sh=1.0)
    const __nv_bfloat16* __restrict__ w_sh_gate,      // [H]          BF16 (nullable -> g_sh=1.0)
    const float*         __restrict__ gamma,          // [4*H]        FP32
    const uint8_t*       __restrict__ W_down_fp8,     // [256, 4*H]   E4M3FN
    const float*         __restrict__ W_down_sc,      // [256]        FP32
    const __nv_bfloat16* __restrict__ W_inj,          // [4, 4*H]     BF16 (unused if !HAS_INJ)
    __nv_bfloat16*       __restrict__ partial_bf16,   // [4, T_cur, 256] BF16
    float*               __restrict__ inj_part,       // [4, T_cur, 4] FP32 (unused if !HAS_INJ)
    float*               __restrict__ inv_rms_out,    // [T_cur, 4]   FP32
    uint8_t*             __restrict__ M_fp8,          // [T_cur, 256] E4M3FN (quantized to [-3.5, +3.5])
    float*               __restrict__ M_sc,           // [T_cur]      FP32
    float*               __restrict__ Inj_out,        // [T_cur, 4]   FP32 (unused if !HAS_INJ)
    uint32_t*            __restrict__ sk_done,        // [(T_cur+31)/32] zero-init self-resetting (or nullptr)
    int T_cur, int H, float eps = 1e-6f
) {
    constexpr int R  = 256;
    constexpr int SK = 4;

    const int tok_base = static_cast<int>(blockIdx.x) * 32;
    const int sk       = static_cast<int>(blockIdx.y); // 0..3 == stream index!
    if (tok_base >= T_cur || sk >= SK) return;

    const int tid   = threadIdx.x; // 256 threads = 8 warps = 4 R-warps x 2 T-warps
    const int warp  = tid >> 5;
    const int wn    = warp >> 1;   // 0..3 -> 64 R-rows
    const int wt    = warp & 1;    // 0..1 -> 16 tokens
    const int lane  = tid & 31;
    const int H4    = H << 2;
    const int k_beg = sk * H;

    // 36.6 KiB static SMEM -> GUARANTEED 2 CTAs/SM on sm_120a!
    union alignas(16) ShMem {
        uint8_t       w[2][256][64]; // 32,768 B
        __nv_bfloat16 out[32][256];  // 16,384 B (post-K-loop epilogue)
    };
    __shared__ alignas(16) ShMem   sh;
    __shared__ alignas(16) uint8_t sh_xq[2][32][64]; // 4,096 B
    __shared__ alignas(16) float   sh_xsc[2][32];    //   256 B
    __shared__ alignas(16) float   sh_tok_s[32];     //   128 B (ws_br in prologue -> inv_rms in epilogue!)
    __shared__ alignas(16) float   sh_ws_moe[32];    //   128 B
    __shared__ alignas(16) float   sh_gsh[32];       //   128 B
    __shared__ int                 sh_is_last;

    const int xr    = tid >> 3;       // 0..31 (1-to-1 with 32 tokens — SINGLE PASS!)
    const int x_l8  = tid & 7;        // 0..7
    const int x_c   = x_l8 * 8;       // 0, 8, ..., 56
    const int x_c16 = x_l8 >> 1;      // 0..3
    const int x_h8  = (x_l8 & 1) << 3;// 0 or 8
    const int tg_x  = tok_base + xr;

    if constexpr (DO_WRITEBACK) {
        if (tid < 32) {
            const int tg = tok_base + tid;
            sh_tok_s[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
    }
    if constexpr (HAS_DEFERRED_MOE) {
        if (tid < 32) {
            const int tg = tok_base + tid;
            sh_ws_moe[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(moe_beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
        if (shared_out != nullptr && w_sh_gate != nullptr && mlp_x_in != nullptr) {
            float gdot = 0.0f;
            if (tg_x < T_cur) {
                const __nv_bfloat16* mx_row = mlp_x_in + static_cast<size_t>(tg_x) * H;
                for (int i = x_c; i < H; i += 64) {
                    const uint4 mxr = __ldg(reinterpret_cast<const uint4*>(mx_row + i));
                    const uint4 wgr = __ldg(reinterpret_cast<const uint4*>(w_sh_gate + i));
                    const __nv_bfloat162* mv = reinterpret_cast<const __nv_bfloat162*>(&mxr);
                    const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&wgr);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 mf = __bfloat1622float2(mv[q]);
                        const float2 wf = __bfloat1622float2(wv[q]);
                        gdot = fmaf(mf.x, wf.x, fmaf(mf.y, wf.y, gdot));
                    }
                }
            }
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 1, 8);
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 2, 8);
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 4, 8);
            if (x_l8 == 0) {
                sh_gsh[xr] = (tg_x < T_cur) ? (1.0f / (1.0f + __expf(-gdot))) : 0.0f;
            }
        } else {
            if (tid < 32) sh_gsh[tid] = 1.0f;
        }
    }
    if constexpr (DO_WRITEBACK || HAS_DEFERRED_MOE) {
        __syncthreads();
    }

    const float ws_br_x  = DO_WRITEBACK     ? sh_tok_s[xr]  : 0.0f;
    const float ws_moe_x = HAS_DEFERRED_MOE ? sh_ws_moe[xr] : 0.0f;
    const float gsh_x    = HAS_DEFERRED_MOE ? sh_gsh[xr]    : 0.0f;

    // ONLY 32 float accumulator regs/thread -> 0B spills!
    float tot[4][2][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;
        }
    }

    float ss_acc = 0.0f;
    float i0 = 0.0f, i1 = 0.0f, i2 = 0.0f, i3 = 0.0f;

    auto issue_w = [&](int stage, int k_loc) {
        const int w_r0  = tid >> 2; // 0..63 (4 passes -> 256 rows)
        const int w_c16 = tid & 3;
        const int k0    = k_beg + k_loc;
        #pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int wr   = w_r0 + p * 64;
            const int sc16 = w_c16 ^ ((wr >> 1) & 3);
            fp8_cp_async_cg_16(
                &sh.w[stage][wr][sc16 << 4],
                W_down_fp8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4));
        }
        fp8_cp_async_commit();
    };

    auto load_quant_x = [&](int stage, int k_loc) {
        const int k0 = k_beg + k_loc;
        uint4 raw = (tg_x < T_cur)
            ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(tg_x) * H4 + k0 + x_c)
            : make_uint4(0u, 0u, 0u, 0u);
        auto* bv = reinterpret_cast<__nv_bfloat162*>(&raw);

        if constexpr (HAS_DEFERRED_MOE) {
            if (tg_x < T_cur) {
                const size_t h_off = static_cast<size_t>(tg_x) * H + k_loc + x_c;
                const uint4 mraw = __ldg(reinterpret_cast<const uint4*>(moe_out + h_off));
                const auto* mb = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                if (shared_out != nullptr) {
                    const uint4 sraw = __ldg(reinterpret_cast<const uint4*>(shared_out + h_off));
                    const auto* sb = reinterpret_cast<const __nv_bfloat162*>(&sraw);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 mf = __bfloat1622float2(mb[q]);
                        const float2 sf = __bfloat1622float2(sb[q]);
                        const float c0 = fmaf(gsh_x, sf.x, mf.x);
                        const float c1 = fmaf(gsh_x, sf.y, mf.y);
                        bv[q] = __floats2bfloat162_rn(fmaf(c0, ws_moe_x, xf.x), fmaf(c1, ws_moe_x, xf.y));
                    }
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 mf = __bfloat1622float2(mb[q]);
                        bv[q] = __floats2bfloat162_rn(fmaf(mf.x, ws_moe_x, xf.x), fmaf(mf.y, ws_moe_x, xf.y));
                    }
                }
                if constexpr (!DO_WRITEBACK) {
                    *reinterpret_cast<uint4*>(X + static_cast<size_t>(tg_x) * H4 + k0 + x_c) = raw;
                }
            }
        }

        if constexpr (DO_WRITEBACK) {
            if (tg_x < T_cur) {
                const uint4 braw = __ldg(reinterpret_cast<const uint4*>(
                    branch_out + static_cast<size_t>(tg_x) * H + k_loc + x_c));
                const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&braw);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 xf = __bfloat1622float2(bv[q]);
                    const float2 bf = __bfloat1622float2(bb[q]);
                    bv[q] = __floats2bfloat162_rn(fmaf(bf.x, ws_br_x, xf.x), fmaf(bf.y, ws_br_x, xf.y));
                }
                *reinterpret_cast<uint4*>(X + static_cast<size_t>(tg_x) * H4 + k0 + x_c) = raw;
            }
        }

        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c + 4));
        float2 v0 = __bfloat1622float2(bv[0]);
        float2 v1 = __bfloat1622float2(bv[1]);
        float2 v2 = __bfloat1622float2(bv[2]);
        float2 v3 = __bfloat1622float2(bv[3]);
        ss_acc = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v1.x, v1.x, fmaf(v1.y, v1.y,
                 fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, ss_acc))))))));

        v0.x *= g0.x; v0.y *= g0.y; v1.x *= g0.z; v1.y *= g0.w;
        v2.x *= g1.x; v2.y *= g1.y; v3.x *= g1.z; v3.y *= g1.w;

        if constexpr (HAS_INJ) {
            auto acc_inj = [&](int r, float& acc) {
                const uint4 wir = __ldg(reinterpret_cast<const uint4*>(
                    W_inj + static_cast<size_t>(r) * H4 + k0 + x_c));
                const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wir);
                const float2 w0 = __bfloat1622float2(wv[0]);
                const float2 w1 = __bfloat1622float2(wv[1]);
                const float2 w2 = __bfloat1622float2(wv[2]);
                const float2 w3 = __bfloat1622float2(wv[3]);
                acc = fmaf(v0.x, w0.x, fmaf(v0.y, w0.y, fmaf(v1.x, w1.x, fmaf(v1.y, w1.y,
                      fmaf(v2.x, w2.x, fmaf(v2.y, w2.y, fmaf(v3.x, w3.x, fmaf(v3.y, w3.y, acc))))))));
            };
            acc_inj(0, i0);
            acc_inj(1, i1);
            acc_inj(2, i2);
            acc_inj(3, i3);
        }

        float amax = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))),
                           fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
        // Scale 64-elem X tile to [-1.75, +1.75] -> 64*448*1.75 = 50,176 < 65,504 (100% overflow-proof in FP16-MMA!)
        const float sc     = fmaxf(amax * (1.0f / 1.75f), 1e-12f);
        const float inv_sc = (tg_x < T_cur) ? (1.0f / sc) : 0.0f;
        if (x_l8 == 0) sh_xsc[stage][xr] = (tg_x < T_cur) ? sc : 0.0f;
        uint2 q2;
        q2.x = fp8_f32x4_to_e4m3x4_u32(v0.x * inv_sc, v0.y * inv_sc, v1.x * inv_sc, v1.y * inv_sc);
        q2.y = fp8_f32x4_to_e4m3x4_u32(v2.x * inv_sc, v2.y * inv_sc, v3.x * inv_sc, v3.y * inv_sc);
        const int sc16 = x_c16 ^ ((xr >> 1) & 3);
        *reinterpret_cast<uint2*>(&sh_xq[stage][xr][(sc16 << 4) + x_h8]) = q2;
    };

    // 1-Barrier 2-Stage Pipeline: issue_w(nxt) overlaps BOTH MMA(cur) AND load_quant_x(nxt)!
    issue_w(0, 0);
    load_quant_x(0, 0);
    fp8_cp_async_wait<0>();
    __syncthreads();

    const int tl = lane & 3;
    const int c16_a0 = (lane >> 4);
    const int c16_a1 = 2 + c16_a0;
    const int c16_b0 = (lane >> 3) & 1;
    const int c16_b1 = 2 + c16_b0;

    int cur = 0;
    #pragma unroll 1
    for (int k_loc = 0; k_loc < H; k_loc += 64) {
        const int nxt = cur ^ 1;
        const int kn  = k_loc + 64;
        if (kn < H) {
            issue_w(nxt, kn);
        }

        // Hoist ldmatrix.x2 (X) + sh_xsc OUT of rn loop (4x fewer X SMEM loads!)
        float xs0[2], xs1[2];
        uint32_t b0_0[2], b1_0[2], b0_1[2], b1_1[2];
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int lt = wt * 16 + tm * 8 + tl * 2;
            xs0[tm] = sh_xsc[cur][lt + 0];
            xs1[tm] = sh_xsc[cur][lt + 1];
            const int xr_m = wt * 16 + tm * 8 + (lane & 7);
            const uint32_t ax0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b0 ^ ((xr_m >> 1) & 3)) << 4]));
            const uint32_t ax1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b1 ^ ((xr_m >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_0[tm]), "=r"(b1_0[tm]) : "r"(ax0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_1[tm]), "=r"(b1_1[tm]) : "r"(ax1));
        }

        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int wr = wn * 64 + rn * 16 + (lane & 15);
            uint32_t dh0[2] = {0u, 0u};
            uint32_t dh1[2] = {0u, 0u};
            uint32_t a0, a1, a2, a3;
            const uint32_t aw0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a0 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw0));
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0[tm]), "r"(b1_0[tm]));
            }
            const uint32_t aw1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a1 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw1));
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1[tm]), "r"(b1_1[tm]));
            }
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dh0[tm]));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dh1[tm]));
                tot[rn][tm][0] = fmaf(f01.x, xs0[tm], tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(f01.y, xs1[tm], tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(f23.x, xs0[tm], tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(f23.y, xs1[tm], tot[rn][tm][3]);
            }
        }

        if (kn < H) {
            load_quant_x(nxt, kn);
            fp8_cp_async_wait<0>();
            __syncthreads();
            cur = nxt;
        }
    }

    // Reduce ss_acc & W_inj ONCE across 8-lane groups (ZERO inner-loop reductions!)
    __syncthreads();
    auto red8 = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
        return v;
    };
    const float ss_tot = red8(ss_acc);
    float ir_v = 0.0f;
    if (x_l8 == 0) {
        if (tg_x < T_cur) {
            ir_v = rsqrtf(ss_tot / static_cast<float>(H) + eps);
            inv_rms_out[static_cast<size_t>(tg_x) * 4 + sk] = ir_v;
        }
        sh_tok_s[xr] = ir_v;
    }
    if constexpr (HAS_INJ) {
        const float r0 = red8(i0), r1 = red8(i1), r2 = red8(i2), r3 = red8(i3);
        if (x_l8 == 0 && tg_x < T_cur) {
            const float sc = ir_v * 0.25f;
            *reinterpret_cast<float4*>(inj_part + (static_cast<size_t>(sk) * T_cur + tg_x) * 4) =
                make_float4(r0 * sc, r1 * sc, r2 * sc, r3 * sc);
        }
    }
    __syncthreads();

    // Stage BF16 partials into dead sh.w (16 KB = 32 x 256 BF16!) -> 100% coalesced uint4 flush!
    const int g = lane >> 2;
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
        const float wsc0 = __ldg(W_down_sc + rr0) * 0.25f;
        const float wsc1 = __ldg(W_down_sc + rr1) * 0.25f;
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int lt0 = wt * 16 + tm * 8 + tl * 2, lt1 = lt0 + 1;
            const float ir0 = sh_tok_s[lt0];
            const float ir1 = sh_tok_s[lt1];
            sh.out[lt0][rr0] = __float2bfloat16(tot[rn][tm][0] * ir0 * wsc0);
            sh.out[lt0][rr1] = __float2bfloat16(tot[rn][tm][2] * ir0 * wsc1);
            sh.out[lt1][rr0] = __float2bfloat16(tot[rn][tm][1] * ir1 * wsc0);
            sh.out[lt1][rr1] = __float2bfloat16(tot[rn][tm][3] * ir1 * wsc1);
        }
    }
    __syncthreads();

    const size_t sk_stride = static_cast<size_t>(T_cur) * R;
    const size_t sk_off    = static_cast<size_t>(sk) * sk_stride;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * 256;
        const int lt  = idx >> 5;       // 0..31
        const int c   = (idx & 31) * 8; // 0..248
        const int tg  = tok_base + lt;
        if (tg < T_cur) {
            *reinterpret_cast<uint4*>(partial_bf16 + sk_off + static_cast<size_t>(tg) * R + c) =
                *reinterpret_cast<const uint4*>(&sh.out[lt][c]);
        }
    }

    if (sk_done == nullptr) return;

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done[blockIdx.x], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
        if (sh_is_last) sk_done[blockIdx.x] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if constexpr (HAS_INJ) {
        if (tid < 128) {
            const int lt = tid >> 2;
            const int r  = tid & 3;
            const int tg = tok_base + lt;
            if (tg < T_cur && Inj_out != nullptr) {
                float iv = 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    iv += __ldcg(&inj_part[(static_cast<size_t>(s) * T_cur + tg) * 4 + r]);
                }
                Inj_out[static_cast<size_t>(tg) * 4 + r] = iv;
            }
        }
    }

    // Last CTA: 8 warps x 4 tokens/warp = 32 tokens -> SiLU -> per-token (M_fp8, M_sc) scaled to [-3.5, +3.5]
    const int r_col = lane * 8;
    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int lt = warp * 4 + j;
        const int tg = tok_base + lt;
        if (tg >= T_cur) break;

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const size_t base_off = static_cast<size_t>(tg) * R + r_col;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 raw;
            if (s == sk) {
                raw = *reinterpret_cast<const uint4*>(&sh.out[lt][r_col]);
            } else {
                raw = __ldcg(reinterpret_cast<const uint4*>(
                    partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off));
            }
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(bv[q]);
                acc[q * 2 + 0] += f.x;
                acc[q * 2 + 1] += f.y;
            }
        }
        float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            acc[q] = acc[q] / (1.0f + __expf(-acc[q])); // SiLU
            amax   = fmaxf(amax, fabsf(acc[q]));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc     = fmaxf(amax * (1.0f / 3.5f), 1e-12f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0) M_sc[tg] = sc;
        uint2 q2;
        q2.x = fp8_f32x4_to_e4m3x4_u32(acc[0] * inv_sc, acc[1] * inv_sc, acc[2] * inv_sc, acc[3] * inv_sc);
        q2.y = fp8_f32x4_to_e4m3x4_u32(acc[4] * inv_sc, acc[5] * inv_sc, acc[6] * inv_sc, acc[7] * inv_sc);
        *reinterpret_cast<uint2*>(M_fp8 + base_off) = q2;
    }
}


// ============================================================================
// 3C-3a) Wave H3A Target 1: 1-Pass Streaming Shared-Gate & MoE+Shared Precombine Kernels
//        - `hc_precompute_shared_gate_kernel`: computes `g_sh[tc] = sigmoid(dot(mlp_x_in, w_sh_gate))`
//          ONCE using `L2::evict_first` on `mlp_x_in` (eliminates 4x redundant reads in SK=4 HC-Down
//          = -50.3 MB HBM/L2 pollution per DeferredMoE layer, 0B SMEM, 0 __syncthreads(), 0B spills!)
//        - `hc_precombine_moe_shared_kernel`: optional 1-pass fused `g_sh` + `comb = moe_out + g_sh * shared_out`
//          using `L2::evict_first` on `mlp_x_in`, `moe_out`, `shared_out` so HC-Down reads ONLY 1 L2-hot
//          tensor `comb` (16.8 MB @ 4096 -> X_hc4 + comb + partial = 92 MB <= 96 MB L2!)
// ============================================================================
__global__ __launch_bounds__(128, 6)
void hc_precompute_shared_gate_kernel(
    const __nv_bfloat16* __restrict__ mlp_x_in,  // [T_cur, H] BF16
    const __nv_bfloat16* __restrict__ w_sh_gate, // [H]        BF16
    float*               __restrict__ g_sh_out,  // [T_cur]    FP32
    int T_cur, int H
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok  = static_cast<int>(blockIdx.x) * 4 + warp;
    if (tok >= T_cur) return;

    const uint64_t l2_evict = optc_l2_evict_first_policy();
    const __nv_bfloat16* mx_row = mlp_x_in + static_cast<size_t>(tok) * H;
    float gdot = 0.0f;
    for (int i = lane * 8; i < H; i += 256) {
        const uint4 mxr = ldg_stream_u4(reinterpret_cast<const uint4*>(mx_row + i), l2_evict);
        const uint4 wgr = __ldg(reinterpret_cast<const uint4*>(w_sh_gate + i));
        const __nv_bfloat162* mv = reinterpret_cast<const __nv_bfloat162*>(&mxr);
        const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&wgr);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 mf = __bfloat1622float2(mv[q]);
            const float2 wf = __bfloat1622float2(wv[q]);
            gdot = fmaf(mf.x, wf.x, fmaf(mf.y, wf.y, gdot));
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) gdot += __shfl_xor_sync(0xffffffffu, gdot, o);
    if (lane == 0) {
        g_sh_out[tok] = 1.0f / (1.0f + __expf(-gdot));
    }
}

__global__ __launch_bounds__(128, 6)
void hc_precombine_moe_shared_kernel(
    const __nv_bfloat16* __restrict__ moe_out,    // [T_cur, H] BF16
    const __nv_bfloat16* __restrict__ shared_out, // [T_cur, H] BF16
    const __nv_bfloat16* __restrict__ mlp_x_in,   // [T_cur, H] BF16 (nullable -> g_sh=1.0)
    const __nv_bfloat16* __restrict__ w_sh_gate,  // [H]        BF16 (nullable -> g_sh=1.0)
    __nv_bfloat16*       __restrict__ comb_out,   // [T_cur, H] BF16 (L2-hot output for HC-Down!)
    int T_cur, int H
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok  = static_cast<int>(blockIdx.x) * 4 + warp;
    if (tok >= T_cur) return;

    const uint64_t l2_evict = optc_l2_evict_first_policy();
    float g_sh = 1.0f;
    if (w_sh_gate != nullptr && mlp_x_in != nullptr) {
        const __nv_bfloat16* mx_row = mlp_x_in + static_cast<size_t>(tok) * H;
        float gdot = 0.0f;
        for (int i = lane * 8; i < H; i += 256) {
            const uint4 mxr = ldg_stream_u4(reinterpret_cast<const uint4*>(mx_row + i), l2_evict);
            const uint4 wgr = __ldg(reinterpret_cast<const uint4*>(w_sh_gate + i));
            const __nv_bfloat162* mv = reinterpret_cast<const __nv_bfloat162*>(&mxr);
            const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&wgr);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 mf = __bfloat1622float2(mv[q]);
                const float2 wf = __bfloat1622float2(wv[q]);
                gdot = fmaf(mf.x, wf.x, fmaf(mf.y, wf.y, gdot));
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) gdot += __shfl_xor_sync(0xffffffffu, gdot, o);
        g_sh = 1.0f / (1.0f + __expf(-gdot));
    }

    const size_t row_off = static_cast<size_t>(tok) * H;
    for (int i = lane * 8; i < H; i += 256) {
        const uint4 mraw = ldg_stream_u4(reinterpret_cast<const uint4*>(moe_out + row_off + i), l2_evict);
        const uint4 sraw = ldg_stream_u4(reinterpret_cast<const uint4*>(shared_out + row_off + i), l2_evict);
        const __nv_bfloat162* mb = reinterpret_cast<const __nv_bfloat162*>(&mraw);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sraw);
        uint4 out;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 mf = __bfloat1622float2(mb[q]);
            const float2 sf = __bfloat1622float2(sb[q]);
            ob[q] = __floats2bfloat162_rn(fmaf(g_sh, sf.x, mf.x), fmaf(g_sh, sf.y, mf.y));
        }
        *reinterpret_cast<uint4*>(comb_out + row_off + i) = out;
    }
}

} // namespace optc::kernels
#include "hc_prefill_fp8_s3.cuh"
namespace optc::kernels {

// ============================================================================
// 3C-3) Wave H2A + H3A: BM=64 Fused 1-Pass FP8 HC WB (+ Deferred MoE WB) + RMS + Down + Inj Prefill Kernel
//       - 2x higher W_down arithmetic intensity vs BM=32 (`hc_wb_down_inj_fp8_prefill_kernel`)!
//       - Each `SK=4` CTA owns 1 full stream `s = blockIdx.y in 0..3` (`BM=64`, `R=256`, `256` threads
//         = 8 warps = 4 R-warps (RN_IT=4) x 2 T-warps (TM_IT=4) -> 4x4 outer product reuse on BOTH A & B!)
//       - Static SMEM: `42,256 B` (41.27 KiB <= 48 KiB -> GUARANTEED 2 CTAs/SM on sm_120a, 0B spills!)
//       - Wave H3A (`L2_PIN = true`): accepts `precomputed_gsh`, pins `X` via `L2::evict_last` across
//         `hc_wb_down -> hc_up`, evicts dead turnstile `partial_bf16` via `ld.global.cg.L2::cache_hint`!
//       - `sh.out[64][256]` = 32,768 B fits EXACTLY inside the dead `sh.w[2][256][64]` union!
//       - Supports `T_sub <= 4096` with `n_t64 <= 64` (never overflows `dHcPrefillDone` [>= 64]!)
// ============================================================================
template <bool DO_WRITEBACK, bool HAS_DEFERRED_MOE, bool HAS_INJ, bool L2_PIN = false>
__global__ __launch_bounds__(256, 2)
void hc_wb_down_inj_fp8_bm64_prefill_kernel(
    __nv_bfloat16*       __restrict__ X,              // [T_cur, 4*H] BF16 (updated in-place if WB or DEFERRED_MOE)
    const __nv_bfloat16* __restrict__ branch_out,     // [T_cur, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ beta,           // [T_cur, 4]   FP32 (unused if !DO_WRITEBACK)
    const __nv_bfloat16* __restrict__ moe_out,        // [T_cur, H]   BF16 (unused if !HAS_DEFERRED_MOE)
    const __nv_bfloat16* __restrict__ shared_out,     // [T_cur, H]   BF16 (nullable even if HAS_DEFERRED_MOE)
    const float*         __restrict__ moe_beta,       // [T_cur, 4]   FP32 (unused if !HAS_DEFERRED_MOE)
    const __nv_bfloat16* __restrict__ mlp_x_in,       // [T_cur, H]   BF16 (nullable -> g_sh=1.0)
    const __nv_bfloat16* __restrict__ w_sh_gate,      // [H]          BF16 (nullable -> g_sh=1.0)
    const float*         __restrict__ gamma,          // [4*H]        FP32
    const uint8_t*       __restrict__ W_down_fp8,     // [256, 4*H]   E4M3FN
    const float*         __restrict__ W_down_sc,      // [256]        FP32
    const __nv_bfloat16* __restrict__ W_inj,          // [4, 4*H]     BF16 (unused if !HAS_INJ)
    __nv_bfloat16*       __restrict__ partial_bf16,   // [4, T_cur, 256] BF16
    float*               __restrict__ inj_part,       // [4, T_cur, 4] FP32 (unused if !HAS_INJ)
    float*               __restrict__ inv_rms_out,    // [T_cur, 4]   FP32
    uint8_t*             __restrict__ M_fp8,          // [T_cur, 256] E4M3FN (quantized to [-3.5, +3.5])
    float*               __restrict__ M_sc,           // [T_cur]      FP32
    float*               __restrict__ Inj_out,        // [T_cur, 4]   FP32 (unused if !HAS_INJ)
    uint32_t*            __restrict__ sk_done,        // [(T_cur+63)/64] zero-init self-resetting (or nullptr)
    int T_cur, int H, float eps = 1e-6f,
    const float*         __restrict__ precomputed_gsh = nullptr // [T_cur] FP32 (Wave H3A: skips 4x mlp_x_in reads!)
) {
    constexpr int R  = 256;
    constexpr int SK = 4;

    const int tok_base = static_cast<int>(blockIdx.x) * 64;
    const int sk       = static_cast<int>(blockIdx.y); // 0..3 == stream index!
    if (tok_base >= T_cur || sk >= SK) return;

    const int tid   = threadIdx.x; // 256 threads = 8 warps = 4 R-warps x 2 T-warps
    const int warp  = tid >> 5;
    const int wn    = warp >> 1;   // 0..3 -> 64 R-rows (RN_IT = 4)
    const int wt    = warp & 1;    // 0..1 -> 32 tokens (TM_IT = 4)
    const int lane  = tid & 31;
    const int H4    = H << 2;
    const int k_beg = sk * H;

    // 42.52 KiB static SMEM (<= 48 KiB) -> GUARANTEED 2 CTAs/SM on sm_120a, 0B register spills!
    union alignas(16) ShMem {
        uint8_t       w[2][256][64]; // 32,768 B
        __nv_bfloat16 out[64][256];  // 32,768 B (post-K-loop coalesced staging, exact fit!)
    };
    __shared__ alignas(16) ShMem   sh;
    __shared__ alignas(16) uint8_t sh_xq[2][64][64]; //  8,192 B
    __shared__ alignas(16) float   sh_xsc[2][64];    //    512 B
    __shared__ alignas(16) float   sh_tok_s[64];     //    256 B (ws_br in prologue -> inv_rms in epilogue!)
    __shared__ alignas(16) float   sh_ws_moe[64];    //    256 B
    __shared__ alignas(16) float   sh_gsh[64];       //    256 B
    __shared__ alignas(16) float   sh_ss[64];        //    256 B (saves 2 persistent regs across MMA loop!)
    __shared__ alignas(16) float   sh_inj[64][4];    //  1,024 B (saves 8 persistent regs across MMA loop!)
    __shared__ int                 sh_is_last;

    const int x_r0  = tid >> 3;        // 0..31 (2 passes -> 64 tokens!)
    const int x_l8  = tid & 7;         // 0..7
    const int x_c   = x_l8 * 8;        // 0, 8, ..., 56
    const int x_c16 = x_l8 >> 1;       // 0..3
    const int x_h8  = (x_l8 & 1) << 3; // 0 or 8

    // Each x_l8 == 0 thread exclusively owns sh_ss[x_r0 / +32] and sh_inj[x_r0 / +32] (no sync needed!)
    if (x_l8 == 0) {
        sh_ss[x_r0]      = 0.0f;
        sh_ss[x_r0 + 32] = 0.0f;
        if constexpr (HAS_INJ) {
            *reinterpret_cast<float4*>(&sh_inj[x_r0][0])      = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(&sh_inj[x_r0 + 32][0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    if constexpr (DO_WRITEBACK) {
        if (tid < 64) {
            const int tg = tok_base + tid;
            sh_tok_s[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
    }
    if constexpr (HAS_DEFERRED_MOE) {
        if (tid < 64) {
            const int tg = tok_base + tid;
            sh_ws_moe[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(moe_beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
        if (precomputed_gsh != nullptr) {
            if (tid < 64) {
                const int tg = tok_base + tid;
                sh_gsh[tid] = (tg < T_cur) ? __ldg(precomputed_gsh + tg) : 0.0f;
            }
        } else if (shared_out != nullptr && w_sh_gate != nullptr && mlp_x_in != nullptr) {
            const uint64_t l2_evict_mx = L2_PIN ? optc_l2_evict_first_policy() : 0ULL;
            #pragma unroll 1
            for (int p = 0; p < 2; ++p) {
                const int xr = x_r0 + p * 32;
                const int tg = tok_base + xr;
                float gdot = 0.0f;
                if (tg < T_cur) {
                    const __nv_bfloat16* mx_row = mlp_x_in + static_cast<size_t>(tg) * H;
                    for (int i = x_c; i < H; i += 64) {
                        const uint4 mxr = L2_PIN
                            ? ldg_stream_u4(reinterpret_cast<const uint4*>(mx_row + i), l2_evict_mx)
                            : __ldg(reinterpret_cast<const uint4*>(mx_row + i));
                        const uint4 wgr = __ldg(reinterpret_cast<const uint4*>(w_sh_gate + i));
                        const __nv_bfloat162* mv = reinterpret_cast<const __nv_bfloat162*>(&mxr);
                        const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&wgr);
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float2 mf = __bfloat1622float2(mv[q]);
                            const float2 wf = __bfloat1622float2(wv[q]);
                            gdot = fmaf(mf.x, wf.x, fmaf(mf.y, wf.y, gdot));
                        }
                    }
                }
                gdot += __shfl_xor_sync(0xffffffffu, gdot, 1, 8);
                gdot += __shfl_xor_sync(0xffffffffu, gdot, 2, 8);
                gdot += __shfl_xor_sync(0xffffffffu, gdot, 4, 8);
                if (x_l8 == 0) {
                    sh_gsh[xr] = (tg < T_cur) ? (1.0f / (1.0f + __expf(-gdot))) : 0.0f;
                }
            }
        } else {
            if (tid < 64) sh_gsh[tid] = 1.0f;
        }
    }
    if constexpr (DO_WRITEBACK || HAS_DEFERRED_MOE) {
        __syncthreads();
    }

    // 4 x 4 x 4 = 64 float accumulator regs/thread -> 4x register reuse on BOTH A and B!
    float tot[4][4][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;
        }
    }

    auto red8 = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
        return v;
    };

    auto issue_w = [&](int stage, int k_loc) {
        const int w_r0  = tid >> 2; // 0..63 (4 passes -> 256 rows)
        const int w_c16 = tid & 3;
        const int k0    = k_beg + k_loc;
        #pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int wr   = w_r0 + p * 64;
            const int sc16 = w_c16 ^ ((wr >> 1) & 3);
            if constexpr (L2_PIN) {
                fp8_cp_async_cg_16_l2_256b(
                    &sh.w[stage][wr][sc16 << 4],
                    W_down_fp8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4));
            } else {
                fp8_cp_async_cg_16(
                    &sh.w[stage][wr][sc16 << 4],
                    W_down_fp8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4));
            }
        }
        fp8_cp_async_commit();
    };

    auto load_quant_x = [&](int stage, int k_loc) {
        const int k0 = k_beg + k_loc;
        const uint64_t l2_keep = L2_PIN ? fp8_l2_evict_last_policy() : 0ULL;
        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c + 4));
        #pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const int xr = x_r0 + p * 32;
            const int tg = tok_base + xr;
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (tg < T_cur) {
                const void* xptr = X + static_cast<size_t>(tg) * H4 + k0 + x_c;
                if constexpr (L2_PIN) raw = fp8_ld_global_l2_hint_u4(xptr, l2_keep);
                else                  raw = *reinterpret_cast<const uint4*>(xptr);
            }
            auto* bv = reinterpret_cast<__nv_bfloat162*>(&raw);

            if constexpr (HAS_DEFERRED_MOE) {
                if (tg < T_cur) {
                    const float ws_moe_x = sh_ws_moe[xr];
                    const size_t h_off = static_cast<size_t>(tg) * H + k_loc + x_c;
                    const uint4 mraw = __ldg(reinterpret_cast<const uint4*>(moe_out + h_off));
                    const auto* mb = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                    if (shared_out != nullptr) {
                        const float gsh_x = sh_gsh[xr];
                        const uint4 sraw = __ldg(reinterpret_cast<const uint4*>(shared_out + h_off));
                        const auto* sb = reinterpret_cast<const __nv_bfloat162*>(&sraw);
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float2 xf = __bfloat1622float2(bv[q]);
                            const float2 mf = __bfloat1622float2(mb[q]);
                            const float2 sf = __bfloat1622float2(sb[q]);
                            const float c0 = fmaf(gsh_x, sf.x, mf.x);
                            const float c1 = fmaf(gsh_x, sf.y, mf.y);
                            bv[q] = __floats2bfloat162_rn(fmaf(c0, ws_moe_x, xf.x), fmaf(c1, ws_moe_x, xf.y));
                        }
                    } else {
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float2 xf = __bfloat1622float2(bv[q]);
                            const float2 mf = __bfloat1622float2(mb[q]);
                            bv[q] = __floats2bfloat162_rn(fmaf(mf.x, ws_moe_x, xf.x), fmaf(mf.y, ws_moe_x, xf.y));
                        }
                    }
                    if constexpr (!DO_WRITEBACK) {
                        void* xdst = X + static_cast<size_t>(tg) * H4 + k0 + x_c;
                        if constexpr (L2_PIN) fp8_st_global_l2_hint_u4(xdst, raw, l2_keep);
                        else                  *reinterpret_cast<uint4*>(xdst) = raw;
                    }
                }
            }

            if constexpr (DO_WRITEBACK) {
                if (tg < T_cur) {
                    const float ws_br_x = sh_tok_s[xr];
                    const uint4 braw = __ldg(reinterpret_cast<const uint4*>(
                        branch_out + static_cast<size_t>(tg) * H + k_loc + x_c));
                    const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&braw);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 bf = __bfloat1622float2(bb[q]);
                        bv[q] = __floats2bfloat162_rn(fmaf(bf.x, ws_br_x, xf.x), fmaf(bf.y, ws_br_x, xf.y));
                    }
                    void* xdst = X + static_cast<size_t>(tg) * H4 + k0 + x_c;
                    if constexpr (L2_PIN) fp8_st_global_l2_hint_u4(xdst, raw, l2_keep);
                    else                  *reinterpret_cast<uint4*>(xdst) = raw;
                }
            }

            float2 v0 = __bfloat1622float2(bv[0]);
            float2 v1 = __bfloat1622float2(bv[1]);
            float2 v2 = __bfloat1622float2(bv[2]);
            float2 v3 = __bfloat1622float2(bv[3]);
            const float ss_t = red8(
                fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v1.x, v1.x, fmaf(v1.y, v1.y,
                fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v3.x, v3.x, v3.y * v3.y))))))));
            if (x_l8 == 0) sh_ss[xr] += ss_t;

            v0.x *= g0.x; v0.y *= g0.y; v1.x *= g0.z; v1.y *= g0.w;
            v2.x *= g1.x; v2.y *= g1.y; v3.x *= g1.z; v3.y *= g1.w;

            if constexpr (HAS_INJ) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint4 wir = __ldg(reinterpret_cast<const uint4*>(
                        W_inj + static_cast<size_t>(r) * H4 + k0 + x_c));
                    const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wir);
                    const float2 w0 = __bfloat1622float2(wv[0]);
                    const float2 w1 = __bfloat1622float2(wv[1]);
                    const float2 w2 = __bfloat1622float2(wv[2]);
                    const float2 w3 = __bfloat1622float2(wv[3]);
                    const float jt = red8(
                        fmaf(v0.x, w0.x, fmaf(v0.y, w0.y, fmaf(v1.x, w1.x, fmaf(v1.y, w1.y,
                        fmaf(v2.x, w2.x, fmaf(v2.y, w2.y, fmaf(v3.x, w3.x, v3.y * w3.y))))))));
                    if (x_l8 == 0) sh_inj[xr][r] += jt;
                }
            }

            float amax = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))),
                               fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
            // Scale 64-elem X tile to [-1.75, +1.75] -> 64*448*1.75 = 50,176 < 65,504 (100% overflow-proof in FP16-MMA!)
            const float sc     = fmaxf(amax * (1.0f / 1.75f), 1e-12f);
            const float inv_sc = (tg < T_cur) ? (1.0f / sc) : 0.0f;
            if (x_l8 == 0) sh_xsc[stage][xr] = (tg < T_cur) ? sc : 0.0f;
            uint2 q2;
            q2.x = fp8_f32x4_to_e4m3x4_u32(v0.x * inv_sc, v0.y * inv_sc, v1.x * inv_sc, v1.y * inv_sc);
            q2.y = fp8_f32x4_to_e4m3x4_u32(v2.x * inv_sc, v2.y * inv_sc, v3.x * inv_sc, v3.y * inv_sc);
            const int sc16 = x_c16 ^ ((xr >> 1) & 3);
            *reinterpret_cast<uint2*>(&sh_xq[stage][xr][(sc16 << 4) + x_h8]) = q2;
        }
    };

    // 1-Barrier 2-Stage Pipeline: issue_w(nxt) overlaps BOTH MMA(cur) AND load_quant_x(nxt)!
    issue_w(0, 0);
    load_quant_x(0, 0);
    fp8_cp_async_wait<0>();
    __syncthreads();

    const int tl     = lane & 3;
    const int c16_a0 = (lane >> 4);
    const int c16_a1 = 2 + c16_a0;
    const int c16_b0 = (lane >> 3) & 1;
    const int c16_b1 = 2 + c16_b0;

    int cur = 0;
    #pragma unroll 1
    for (int k_loc = 0; k_loc < H; k_loc += 64) {
        const int nxt = cur ^ 1;
        const int kn  = k_loc + 64;
        if (kn < H) {
            issue_w(nxt, kn);
        }

        // Hoist ldmatrix.x2 (X) OUT of rn loop (4x fewer X SMEM loads, 4x4 outer product reuse!)
        uint32_t b0_0[4], b1_0[4], b0_1[4], b1_1[4];
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int xr_m = wt * 32 + tm * 8 + (lane & 7);
            const uint32_t ax0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b0 ^ ((xr_m >> 1) & 3)) << 4]));
            const uint32_t ax1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b1 ^ ((xr_m >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_0[tm]), "=r"(b1_0[tm]) : "r"(ax0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_1[tm]), "=r"(b1_1[tm]) : "r"(ax1));
        }

        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int wr = wn * 64 + rn * 16 + (lane & 15);
            uint32_t dh0[4] = {0u, 0u, 0u, 0u};
            uint32_t dh1[4] = {0u, 0u, 0u, 0u};
            uint32_t a0, a1, a2, a3;
            const uint32_t aw0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a0 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw0));
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0[tm]), "r"(b1_0[tm]));
            }
            const uint32_t aw1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a1 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw1));
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1[tm]), "r"(b1_1[tm]));
            }
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                const int lt = wt * 32 + tm * 8 + tl * 2;
                const float xs0 = sh_xsc[cur][lt + 0];
                const float xs1 = sh_xsc[cur][lt + 1];
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dh0[tm]));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dh1[tm]));
                tot[rn][tm][0] = fmaf(f01.x, xs0, tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(f01.y, xs1, tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(f23.x, xs0, tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(f23.y, xs1, tot[rn][tm][3]);
            }
        }

        if (kn < H) {
            load_quant_x(nxt, kn);
            fp8_cp_async_wait<0>();
            __syncthreads();
            cur = nxt;
        }
    }

    // Finalize inv_rms & W_inj from SMEM accumulators (64 tokens -> tid < 64)
    __syncthreads();
    if (tid < 64) {
        const int tg = tok_base + tid;
        float ir_v = 0.0f;
        if (tg < T_cur) {
            ir_v = rsqrtf(sh_ss[tid] / static_cast<float>(H) + eps);
            inv_rms_out[static_cast<size_t>(tg) * 4 + sk] = ir_v;
            if constexpr (HAS_INJ) {
                const float sc = ir_v * 0.25f;
                const float4 ij = *reinterpret_cast<const float4*>(&sh_inj[tid][0]);
                *reinterpret_cast<float4*>(inj_part + (static_cast<size_t>(sk) * T_cur + tg) * 4) =
                    make_float4(ij.x * sc, ij.y * sc, ij.z * sc, ij.w * sc);
            }
        }
        sh_tok_s[tid] = ir_v;
    }
    __syncthreads();

    // Stage BF16 partials into dead sh.w (32 KB = 64 x 256 BF16!) -> 100% coalesced uint4 flush!
    const int g = lane >> 2;
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
        const float wsc0 = __ldg(W_down_sc + rr0) * 0.25f;
        const float wsc1 = __ldg(W_down_sc + rr1) * 0.25f;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int lt0 = wt * 32 + tm * 8 + tl * 2, lt1 = lt0 + 1;
            const float ir0 = sh_tok_s[lt0];
            const float ir1 = sh_tok_s[lt1];
            sh.out[lt0][rr0] = __float2bfloat16(tot[rn][tm][0] * ir0 * wsc0);
            sh.out[lt0][rr1] = __float2bfloat16(tot[rn][tm][2] * ir0 * wsc1);
            sh.out[lt1][rr0] = __float2bfloat16(tot[rn][tm][1] * ir1 * wsc0);
            sh.out[lt1][rr1] = __float2bfloat16(tot[rn][tm][3] * ir1 * wsc1);
        }
    }
    __syncthreads();

    const size_t sk_stride = static_cast<size_t>(T_cur) * R;
    const size_t sk_off    = static_cast<size_t>(sk) * sk_stride;
    const int sr0 = tid >> 5;       // 0..7
    const int sc0 = (tid & 31) * 8; // 0, 8, ..., 248
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int lt = sr0 + p * 8;
        const int tg = tok_base + lt;
        if (tg < T_cur) {
            *reinterpret_cast<uint4*>(partial_bf16 + sk_off + static_cast<size_t>(tg) * R + sc0) =
                *reinterpret_cast<const uint4*>(&sh.out[lt][sc0]);
        }
    }

    if (sk_done == nullptr) return;

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done[blockIdx.x], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
        if (sh_is_last) sk_done[blockIdx.x] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if constexpr (HAS_INJ) {
        const int lt = tid >> 2; // 0..63
        const int r  = tid & 3;  // 0..3
        const int tg = tok_base + lt;
        if (tg < T_cur && Inj_out != nullptr) {
            float iv = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                iv += __ldcg(&inj_part[(static_cast<size_t>(s) * T_cur + tg) * 4 + r]);
            }
            Inj_out[static_cast<size_t>(tg) * 4 + r] = iv;
        }
    }

    // Last CTA: 8 warps x 8 tokens/warp = 64 tokens -> SiLU -> per-token (M_fp8, M_sc) scaled to [-3.5, +3.5]
    const uint64_t l2_evict_ep = L2_PIN ? optc_l2_evict_first_policy() : 0ULL;
    const int r_col = lane * 8;
    #pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        const int lt = warp * 8 + j;
        const int tg = tok_base + lt;
        if (tg >= T_cur) break;

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const size_t base_off = static_cast<size_t>(tg) * R + r_col;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 raw;
            if (s == sk) {
                raw = *reinterpret_cast<const uint4*>(&sh.out[lt][r_col]);
            } else if constexpr (L2_PIN) {
                raw = fp8_ldcg_l2_hint_u4(
                    partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off, l2_evict_ep);
            } else {
                raw = __ldcg(reinterpret_cast<const uint4*>(
                    partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off));
            }
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(bv[q]);
                acc[q * 2 + 0] += f.x;
                acc[q * 2 + 1] += f.y;
            }
        }
        float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            acc[q] = acc[q] / (1.0f + __expf(-acc[q])); // SiLU
            amax   = fmaxf(amax, fabsf(acc[q]));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc     = fmaxf(amax * (1.0f / 3.5f), 1e-12f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0) M_sc[tg] = sc;
        uint2 q2;
        q2.x = fp8_f32x4_to_e4m3x4_u32(acc[0] * inv_sc, acc[1] * inv_sc, acc[2] * inv_sc, acc[3] * inv_sc);
        q2.y = fp8_f32x4_to_e4m3x4_u32(acc[4] * inv_sc, acc[5] * inv_sc, acc[6] * inv_sc, acc[7] * inv_sc);
        *reinterpret_cast<uint2*>(M_fp8 + base_off) = q2;
    }
}

// ============================================================================
// Wave Y3 (Target 1): Blackwell sm_120a LDG.256 + STG.256 k128-amortized
//   STREAM_MAJOR HC-Down/Inj Prefill for Deferred-MoE & BM64 paths
//   1) `hc_wb_down_inj_fp8_bm32_y3_kernel`: BM=32, SK=4, 256T, 2 CTAs/SM (37.2 KB SMEM)
//      - 512 CTAs @ T=4096 (3.01 CTAs/SM -> eliminates BM64's 256-CTA 1.51-wave tail!)
//      - STREAM_MAJOR grid(4, n_tblk): sibling streams co-execute -> 100% L2 reuse of
//        moe_out (16 MiB) + shared_out (16 MiB) + branch_out + instant turnstile L2 hit!
//      - k128-amortized LDG.256 on X, moe_out, shared_out, branch_out, gamma, W_inj +
//        STG.256 on X writeback and partial_bf16 flush!
//      - Pre-MMA L1 prefetch of X/moe/shared/br + pre-barrier LDG.256 overlap!
//      - Register-resident ss_acc + inj_acc[4] (0 K-loop shuffles, 0 SMEM RMWs),
//        2-shuffle red4 amax, hoisted xs0/xs1, 16-bit packed sk_done (T_cur <= 4096).
// ============================================================================
__device__ __forceinline__ hc_y2_u64x4 hc_y3_ldg256_l1na(const void* ptr) {
    hc_y2_u64x4 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(r.a), "=l"(r.b), "=l"(r.c), "=l"(r.d) : "l"(ptr));
#else
    r = hc_y2_ldg256_l2(ptr);
#endif
    return r;
}
template <bool DO_WRITEBACK, bool HAS_DEFERRED_MOE, bool HAS_INJ, bool L2_PIN = true>
__global__ __launch_bounds__(256, 2)
void hc_wb_down_inj_fp8_bm32_y3_kernel(
    __nv_bfloat16*       __restrict__ X,
    const __nv_bfloat16* __restrict__ branch_out,
    const float*         __restrict__ beta,
    const __nv_bfloat16* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ shared_out,
    const float*         __restrict__ moe_beta,
    const __nv_bfloat16* __restrict__ mlp_x_in,
    const __nv_bfloat16* __restrict__ w_sh_gate,
    const float*         __restrict__ gamma,
    const uint8_t*       __restrict__ W_down_fp8,
    const float*         __restrict__ W_down_sc,
    const __nv_bfloat16* __restrict__ W_inj,
    __nv_bfloat16*       __restrict__ partial_bf16,
    float*               __restrict__ inj_part,
    float*               __restrict__ inv_rms_out,
    uint8_t*             __restrict__ M_fp8,
    float*               __restrict__ M_sc,
    float*               __restrict__ Inj_out,
    uint32_t*            __restrict__ sk_done,
    int T_cur, int H, float eps = 1e-6f,
    const float*         __restrict__ precomputed_gsh = nullptr
) {
    constexpr int R  = 256;
    constexpr int SK = 4;

    const int sk       = static_cast<int>(blockIdx.x);
    const int t_blk    = static_cast<int>(blockIdx.y);
    const int tok_base = t_blk * 32;
    if (tok_base >= T_cur || sk >= SK) return;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int wn    = warp >> 1;
    const int wt    = warp & 1;
    const int lane  = tid & 31;
    const int H4    = H << 2;
    const int k_beg = sk * H;

    union alignas(16) ShMem {
        uint8_t       w[2][256][64]; // 32,768 B
        __nv_bfloat16 out[32][256];  // 16,384 B
    };
    __shared__ alignas(16) ShMem   sh;
    __shared__ alignas(16) uint8_t sh_xq[2][32][64]; // 4,096 B
    __shared__ alignas(16) float   sh_xsc[2][32];    //   256 B
    __shared__ alignas(16) float   sh_tok_s[32];     //   128 B
    __shared__ alignas(16) float   sh_ws_moe[32];    //   128 B
    __shared__ alignas(16) float   sh_gsh[32];       //   128 B
    __shared__ int                 sh_is_last;

    const int xr    = tid >> 3;           // 0..31
    const int x_l8  = tid & 7;            // 0..7
    const int x_stg = x_l8 >> 2;          // 0 (k64_0) or 1 (k64_1)
    const int x_l4  = x_l8 & 3;           // 0..3 -> 16 BF16s (32B) per thread
    const int x_c16 = x_l8 * 16;          // 0, 16, ..., 112
    const int tg_x  = tok_base + xr;
    const bool x_ok = (tg_x < T_cur);
    const bool has_sh = (shared_out != nullptr);

    if constexpr (DO_WRITEBACK) {
        if (tid < 32) {
            const int tg = tok_base + tid;
            sh_tok_s[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
    }
    if constexpr (HAS_DEFERRED_MOE) {
        if (tid < 32) {
            const int tg = tok_base + tid;
            sh_ws_moe[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(moe_beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
        if (precomputed_gsh != nullptr) {
            if (tid < 32) {
                const int tg = tok_base + tid;
                sh_gsh[tid] = (tg < T_cur) ? __ldg(precomputed_gsh + tg) : 0.0f;
            }
        } else if (has_sh && w_sh_gate != nullptr && mlp_x_in != nullptr) {
            const uint64_t l2_evict_mx = L2_PIN ? optc_l2_evict_first_policy() : 0ULL;
            float gdot = 0.0f;
            if (x_ok) {
                const __nv_bfloat16* mx_row = mlp_x_in + static_cast<size_t>(tg_x) * H;
                for (int i = x_l8 * 8; i < H; i += 64) {
                    const uint4 mxr = L2_PIN
                        ? ldg_stream_u4(reinterpret_cast<const uint4*>(mx_row + i), l2_evict_mx)
                        : __ldg(reinterpret_cast<const uint4*>(mx_row + i));
                    const uint4 wgr = __ldg(reinterpret_cast<const uint4*>(w_sh_gate + i));
                    const auto* mv = reinterpret_cast<const __nv_bfloat162*>(&mxr);
                    const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wgr);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 mf = __bfloat1622float2(mv[q]);
                        const float2 wf = __bfloat1622float2(wv[q]);
                        gdot = fmaf(mf.x, wf.x, fmaf(mf.y, wf.y, gdot));
                    }
                }
            }
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 1, 8);
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 2, 8);
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 4, 8);
            if (x_l8 == 0) sh_gsh[xr] = x_ok ? (1.0f / (1.0f + __expf(-gdot))) : 0.0f;
        } else {
            if (tid < 32) sh_gsh[tid] = 1.0f;
        }
    }
    if constexpr (DO_WRITEBACK || HAS_DEFERRED_MOE) __syncthreads();
    const float ws_br_x  = DO_WRITEBACK     ? sh_tok_s[xr]  : 0.0f;
    const float ws_moe_x = HAS_DEFERRED_MOE ? sh_ws_moe[xr] : 0.0f;
    const float gsh_x    = HAS_DEFERRED_MOE ? sh_gsh[xr]    : 0.0f;

    float tot[4][2][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;
        }
    }
    float ss_acc = 0.0f;
    float inj_acc[HAS_INJ ? 4 : 1];
    if constexpr (HAS_INJ) { inj_acc[0] = inj_acc[1] = inj_acc[2] = inj_acc[3] = 0.0f; }

    auto red8 = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
        return v;
    };

    const int w_r0  = tid >> 2;
    const int w_c16 = tid & 3;
    auto issue_w = [&](int stage, int k_loc) {
        const int k0 = k_beg + k_loc;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int wr   = w_r0 + p * 64;
            const int sc16 = w_c16 ^ ((wr >> 1) & 3);
            fp8_cp_async_cg_16_l2_256b(
                &sh.w[stage][wr][sc16 << 4],
                W_down_fp8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4));
        }
        fp8_cp_async_commit();
    };

    const uint64_t l2_keep = L2_PIN ? fp8_l2_evict_last_policy() : 0ULL;
    const size_t safe_tg   = static_cast<size_t>(x_ok ? tg_x : 0);
    const size_t h_row_off = safe_tg * H + x_c16;
    __nv_bfloat16* x_row_base = X + safe_tg * H4 + k_beg + x_c16;

    auto fetch_inputs = [&](int k_loc, hc_y2_u64x4& x_raw, hc_y2_u64x4& aux_raw) {
        if (x_ok) {
            if constexpr (L2_PIN) x_raw = hc_y2_ldg256_hint(x_row_base + k_loc, l2_keep);
            else                  x_raw = hc_y3_ldg256_l1na(x_row_base + k_loc);
            if constexpr (HAS_DEFERRED_MOE) {
                aux_raw = hc_y3_ldg256_l1na(moe_out + h_row_off + k_loc);
            } else if constexpr (DO_WRITEBACK) {
                aux_raw = hc_y3_ldg256_l1na(branch_out + h_row_off + k_loc);
            }
        } else {
            x_raw   = {0ULL, 0ULL, 0ULL, 0ULL};
            aux_raw = {0ULL, 0ULL, 0ULL, 0ULL};
        }
    };

    auto process_quant_x128 = [&](int k_loc, hc_y2_u64x4 x_raw, const hc_y2_u64x4& aux_raw) {
        const int k0 = k_beg + k_loc;
        auto* bv = reinterpret_cast<__nv_bfloat162*>(&x_raw);
        if constexpr (HAS_DEFERRED_MOE) {
            if (x_ok) {
                const auto* mb = reinterpret_cast<const __nv_bfloat162*>(&aux_raw);
                if (has_sh) {
                    const hc_y2_u64x4 sraw = hc_y3_ldg256_l1na(shared_out + h_row_off + k_loc);
                    const auto* sb = reinterpret_cast<const __nv_bfloat162*>(&sraw);
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 mf = __bfloat1622float2(mb[q]);
                        const float2 sf = __bfloat1622float2(sb[q]);
                        const float c0 = fmaf(gsh_x, sf.x, mf.x);
                        const float c1 = fmaf(gsh_x, sf.y, mf.y);
                        bv[q] = __floats2bfloat162_rn(fmaf(c0, ws_moe_x, xf.x), fmaf(c1, ws_moe_x, xf.y));
                    }
                } else {
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 mf = __bfloat1622float2(mb[q]);
                        bv[q] = __floats2bfloat162_rn(fmaf(mf.x, ws_moe_x, xf.x), fmaf(mf.y, ws_moe_x, xf.y));
                    }
                }
                if constexpr (!DO_WRITEBACK) {
                    void* xdst = x_row_base + k_loc;
                    if constexpr (L2_PIN) hc_y2_stg256_hint(xdst, x_raw, l2_keep);
                    else                  hc_y2_stg256_plain(xdst, x_raw);
                }
            }
        }
        if constexpr (DO_WRITEBACK) {
            if (x_ok) {
                hc_y2_u64x4 br_local;
                const __nv_bfloat162* bb;
                if constexpr (HAS_DEFERRED_MOE) {
                    br_local = hc_y3_ldg256_l1na(branch_out + h_row_off + k_loc);
                    bb = reinterpret_cast<const __nv_bfloat162*>(&br_local);
                } else {
                    bb = reinterpret_cast<const __nv_bfloat162*>(&aux_raw);
                }
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float2 xf = __bfloat1622float2(bv[q]);
                    const float2 bf = __bfloat1622float2(bb[q]);
                    bv[q] = __floats2bfloat162_rn(fmaf(bf.x, ws_br_x, xf.x), fmaf(bf.y, ws_br_x, xf.y));
                }
                void* xdst = x_row_base + k_loc;
                if constexpr (L2_PIN) hc_y2_stg256_hint(xdst, x_raw, l2_keep);
                else                  hc_y2_stg256_plain(xdst, x_raw);
            }
        }

        float v[16];
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float2 f = __bfloat1622float2(bv[q]);
            v[q * 2 + 0] = f.x;
            v[q * 2 + 1] = f.y;
            ss_acc = fmaf(f.x, f.x, fmaf(f.y, f.y, ss_acc));
        }

        {
            const hc_y2_u64x4 g01_raw = hc_y2_ldg256_l2(gamma + k0 + x_c16 + 0);
            const float* gf0 = reinterpret_cast<const float*>(&g01_raw);
            #pragma unroll
            for (int q = 0; q < 8; ++q) v[q] *= gf0[q];
        }
        {
            const hc_y2_u64x4 g23_raw = hc_y2_ldg256_l2(gamma + k0 + x_c16 + 8);
            const float* gf1 = reinterpret_cast<const float*>(&g23_raw);
            #pragma unroll
            for (int q = 0; q < 8; ++q) v[q + 8] *= gf1[q];
        }

        if constexpr (HAS_INJ) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const hc_y2_u64x4 wir = hc_y2_ldg256_l2(W_inj + static_cast<size_t>(r) * H4 + k0 + x_c16);
                const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wir);
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float2 wf = __bfloat1622float2(wv[q]);
                    inj_acc[r] = fmaf(v[q * 2 + 0], wf.x, fmaf(v[q * 2 + 1], wf.y, inj_acc[r]));
                }
            }
        }

        float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 16; ++q) amax = fmaxf(amax, fabsf(v[q]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 4));
        const float sc     = fmaxf(amax * (1.0f / 1.75f), 1e-12f);
        const float inv_sc = x_ok ? (1.0f / sc) : 0.0f;
        if (x_l4 == 0) sh_xsc[x_stg][xr] = x_ok ? sc : 0.0f;

        uint4 q4;
        q4.x = fp8_f32x4_to_e4m3x4_u32(v[ 0] * inv_sc, v[ 1] * inv_sc, v[ 2] * inv_sc, v[ 3] * inv_sc);
        q4.y = fp8_f32x4_to_e4m3x4_u32(v[ 4] * inv_sc, v[ 5] * inv_sc, v[ 6] * inv_sc, v[ 7] * inv_sc);
        q4.z = fp8_f32x4_to_e4m3x4_u32(v[ 8] * inv_sc, v[ 9] * inv_sc, v[10] * inv_sc, v[11] * inv_sc);
        q4.w = fp8_f32x4_to_e4m3x4_u32(v[12] * inv_sc, v[13] * inv_sc, v[14] * inv_sc, v[15] * inv_sc);
        const int sc16 = x_l4 ^ ((xr >> 1) & 3);
        *reinterpret_cast<uint4*>(&sh_xq[x_stg][xr][sc16 << 4]) = q4;
    };

    const int tl     = lane & 3;
    const int c16_a0 = (lane >> 4);
    const int c16_a1 = 2 + c16_a0;
    const int c16_b0 = (lane >> 3) & 1;
    const int c16_b1 = 2 + c16_b0;

    auto compute_k64 = [&](int cur) {
        uint32_t b0_0[2], b1_0[2], b0_1[2], b1_1[2];
        float xs0[2], xs1[2];
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int xr_m = wt * 16 + tm * 8 + (lane & 7);
            const uint32_t ax0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b0 ^ ((xr_m >> 1) & 3)) << 4]));
            const uint32_t ax1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b1 ^ ((xr_m >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_0[tm]), "=r"(b1_0[tm]) : "r"(ax0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_1[tm]), "=r"(b1_1[tm]) : "r"(ax1));
            const int lt = wt * 16 + tm * 8 + tl * 2;
            xs0[tm] = sh_xsc[cur][lt + 0];
            xs1[tm] = sh_xsc[cur][lt + 1];
        }
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int wr = wn * 64 + rn * 16 + (lane & 15);
            uint32_t dh0[2] = {0u, 0u}, dh1[2] = {0u, 0u};
            uint32_t a0, a1, a2, a3;
            const uint32_t aw0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a0 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw0));
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0[tm]), "r"(b1_0[tm]));
            }
            const uint32_t aw1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a1 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw1));
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1[tm]), "r"(b1_1[tm]));
            }
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dh0[tm]));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dh1[tm]));
                tot[rn][tm][0] = fmaf(f01.x, xs0[tm], tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(f01.y, xs1[tm], tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(f23.x, xs0[tm], tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(f23.y, xs1[tm], tot[rn][tm][3]);
            }
        }
    };

    issue_w(0, 0);
    {
        hc_y2_u64x4 xr0, aux0;
        fetch_inputs(0, xr0, aux0);
        process_quant_x128(0, xr0, aux0);
    }
    fp8_cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int k_loc = 0; k_loc < H; k_loc += 128) {
        issue_w(1, k_loc + 64);
        const int kpf = k_loc + 128;
        if (kpf < H && x_ok) {
            hc_s3_prefetch_global<2>(x_row_base + kpf);
            if constexpr (HAS_DEFERRED_MOE) {
                hc_s3_prefetch_global<2>(moe_out + h_row_off + kpf);
                if (has_sh) hc_s3_prefetch_global<2>(shared_out + h_row_off + kpf);
            }
            if constexpr (DO_WRITEBACK) {
                hc_s3_prefetch_global<2>(branch_out + h_row_off + kpf);
            }
        }
        compute_k64(0);
        fp8_cp_async_wait<0>();
        __syncthreads();

        const int kn = k_loc + 128;
        if (kn < H) issue_w(0, kn);
        compute_k64(1);
        if (kn < H) {
            hc_y2_u64x4 xr_nxt, aux_nxt;
            fetch_inputs(kn, xr_nxt, aux_nxt);
            __syncthreads();
            process_quant_x128(kn, xr_nxt, aux_nxt);
            fp8_cp_async_wait<0>();
            __syncthreads();
        }
    }

    ss_acc = red8(ss_acc);
    if constexpr (HAS_INJ) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) inj_acc[r] = red8(inj_acc[r]);
    }
    if (x_l8 == 0) {
        float ir_v = 0.0f;
        if (x_ok) {
            ir_v = rsqrtf(ss_acc / static_cast<float>(H) + eps);
            inv_rms_out[static_cast<size_t>(tg_x) * 4 + sk] = ir_v;
            if constexpr (HAS_INJ) {
                const float sc = ir_v * 0.25f;
                *reinterpret_cast<float4*>(inj_part + (static_cast<size_t>(sk) * T_cur + tg_x) * 4) =
                    make_float4(inj_acc[0] * sc, inj_acc[1] * sc, inj_acc[2] * sc, inj_acc[3] * sc);
            }
        }
        sh_tok_s[xr] = ir_v;
    }
    __syncthreads();

    const int g = lane >> 2;
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
        const float wsc0 = __ldg(W_down_sc + rr0) * 0.25f;
        const float wsc1 = __ldg(W_down_sc + rr1) * 0.25f;
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int lt0 = wt * 16 + tm * 8 + tl * 2, lt1 = lt0 + 1;
            const float ir0 = sh_tok_s[lt0];
            const float ir1 = sh_tok_s[lt1];
            sh.out[lt0][rr0] = __float2bfloat16(tot[rn][tm][0] * ir0 * wsc0);
            sh.out[lt0][rr1] = __float2bfloat16(tot[rn][tm][2] * ir0 * wsc1);
            sh.out[lt1][rr0] = __float2bfloat16(tot[rn][tm][1] * ir1 * wsc0);
            sh.out[lt1][rr1] = __float2bfloat16(tot[rn][tm][3] * ir1 * wsc1);
        }
    }
    __syncthreads();

    // STG.256 coalesced partial_bf16 flush (16 threads x 32B = 512B/row, 2 passes!)
    const size_t sk_stride = static_cast<size_t>(T_cur) * R;
    const size_t sk_off    = static_cast<size_t>(sk) * sk_stride;
    const int sr0 = tid >> 4;        // 0..15
    const int sc0 = (tid & 15) * 16; // 0, 16, ..., 240
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lt = sr0 + p * 16;
        const int tg = tok_base + lt;
        if (tg < T_cur) {
            hc_y2_u64x4 v;
            const uint64_t* src = reinterpret_cast<const uint64_t*>(&sh.out[lt][sc0]);
            v.a = src[0]; v.b = src[1]; v.c = src[2]; v.d = src[3];
            hc_y2_stg256_plain(partial_bf16 + sk_off + static_cast<size_t>(tg) * R + sc0, v);
        }
    }

    if (sk_done == nullptr) return;

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t inc  = (t_blk & 1) ? 0x10000u : 1u;
        const uint32_t prev = atomicAdd(&sk_done[t_blk >> 1], inc);
        const uint32_t cnt  = ((t_blk & 1) ? (prev >> 16) : (prev & 0xFFFFu)) + 1u;
        sh_is_last = (cnt == static_cast<uint32_t>(SK)) ? 1 : 0;
        if (sh_is_last) atomicSub(&sk_done[t_blk >> 1], static_cast<uint32_t>(SK) * inc);
    }
    __syncthreads();
    if (!sh_is_last) return;

    if constexpr (HAS_INJ) {
        if (tid < 128) {
            const int lt = tid >> 2;
            const int r  = tid & 3;
            const int tg = tok_base + lt;
            if (tg < T_cur && Inj_out != nullptr) {
                float iv = 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) iv += __ldcg(&inj_part[(static_cast<size_t>(s) * T_cur + tg) * 4 + r]);
                Inj_out[static_cast<size_t>(tg) * 4 + r] = iv;
            }
        }
    }

    const uint64_t l2_evict_ep = L2_PIN ? optc_l2_evict_first_policy() : 0ULL;
    const int r_col = lane * 8;
    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int lt = warp * 4 + j;
        const int tg = tok_base + lt;
        if (tg >= T_cur) break;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const size_t base_off = static_cast<size_t>(tg) * R + r_col;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 raw;
            if (s == sk) {
                raw = *reinterpret_cast<const uint4*>(&sh.out[lt][r_col]);
            } else if constexpr (L2_PIN) {
                raw = fp8_ldcg_l2_hint_u4(partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off, l2_evict_ep);
            } else {
                raw = __ldcg(reinterpret_cast<const uint4*>(partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off));
            }
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(bv[q]);
                acc[q * 2 + 0] += f.x;
                acc[q * 2 + 1] += f.y;
            }
        }
        float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            acc[q] = acc[q] / (1.0f + __expf(-acc[q]));
            amax   = fmaxf(amax, fabsf(acc[q]));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc     = fmaxf(amax * (1.0f / 3.5f), 1e-12f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0) M_sc[tg] = sc;
        uint2 q2;
        q2.x = fp8_f32x4_to_e4m3x4_u32(acc[0] * inv_sc, acc[1] * inv_sc, acc[2] * inv_sc, acc[3] * inv_sc);
        q2.y = fp8_f32x4_to_e4m3x4_u32(acc[4] * inv_sc, acc[5] * inv_sc, acc[6] * inv_sc, acc[7] * inv_sc);
        *reinterpret_cast<uint2*>(M_fp8 + base_off) = q2;
    }
}

// ============================================================================
// 3C-3m3) Wave M3: Optimized BM=64 Fused 1-Pass FP8 HC WB (+ Deferred MoE WB) + RMS + Down + Inj Prefill Kernel
//         Attacks #1 Prefill Hotspot (`hc_wb_down_inj_fp8_bm64_prefill_kernel`, 72.28ms = 14.1% of 28.8K prefill):
//           1. Hoists `W_inj[0..3]` (`4 x uint4`) ONCE out of the `p = 0..1` token-pass loop (halves W_inj loads!)
//           2. `L2_PIN=true`: streams dead `branch_out` / `moe_out` / `shared_out` reads with `L2::evict_first`
//              while pinning persistent `X` with `L2::evict_last` (protects 64 MiB X_hc4 from L2 thrash!)
//           3. `M3_MODE == 1`: issues `load_quant_x(nxt, kn)` right after `issue_w(nxt, kn)` BEFORE `MMA(cur)`
//              so `X` global writeback + `W_down` cp.async overlap `MMA(cur)` with zero live MMA reg contention!
//           4. `M3_MODE == 2`: prefetches `X` (+ `branch_out`/`moe_out`/`shared_out`) for `nxt` into registers
//              BEFORE `MMA(cur)` so HBM reads overlap ALL 32 Tensor Core MMAs, then quantizes with hoisted `W_inj`!
//         Guaranteed <= 128 regs, 2 CTAs/SM, 0B register spills, 0-bit-diff exact parity vs Base!
// ============================================================================
template <bool DO_WRITEBACK, bool HAS_DEFERRED_MOE, bool HAS_INJ, bool L2_PIN = false, int M3_MODE = 2>
__global__ __launch_bounds__(256, 2)
void hc_wb_down_inj_fp8_bm64_prefill_m3_kernel(
    __nv_bfloat16*       __restrict__ X,              // [T_cur, 4*H] BF16 (updated in-place if WB or DEFERRED_MOE)
    const __nv_bfloat16* __restrict__ branch_out,     // [T_cur, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ beta,           // [T_cur, 4]   FP32 (unused if !DO_WRITEBACK)
    const __nv_bfloat16* __restrict__ moe_out,        // [T_cur, H]   BF16 (unused if !HAS_DEFERRED_MOE)
    const __nv_bfloat16* __restrict__ shared_out,     // [T_cur, H]   BF16 (nullable even if HAS_DEFERRED_MOE)
    const float*         __restrict__ moe_beta,       // [T_cur, 4]   FP32 (unused if !HAS_DEFERRED_MOE)
    const __nv_bfloat16* __restrict__ mlp_x_in,       // [T_cur, H]   BF16 (nullable -> g_sh=1.0)
    const __nv_bfloat16* __restrict__ w_sh_gate,      // [H]          BF16 (nullable -> g_sh=1.0)
    const float*         __restrict__ gamma,          // [4*H]        FP32
    const uint8_t*       __restrict__ W_down_fp8,     // [256, 4*H]   E4M3FN
    const float*         __restrict__ W_down_sc,      // [256]        FP32
    const __nv_bfloat16* __restrict__ W_inj,          // [4, 4*H]     BF16 (unused if !HAS_INJ)
    __nv_bfloat16*       __restrict__ partial_bf16,   // [4, T_cur, 256] BF16
    float*               __restrict__ inj_part,       // [4, T_cur, 4] FP32 (unused if !HAS_INJ)
    float*               __restrict__ inv_rms_out,    // [T_cur, 4]   FP32
    uint8_t*             __restrict__ M_fp8,          // [T_cur, 256] E4M3FN (quantized to [-3.5, +3.5])
    float*               __restrict__ M_sc,           // [T_cur]      FP32
    float*               __restrict__ Inj_out,        // [T_cur, 4]   FP32 (unused if !HAS_INJ)
    uint32_t*            __restrict__ sk_done,        // [(T_cur+63)/64] zero-init self-resetting (or nullptr)
    int T_cur, int H, float eps = 1e-6f,
    const float*         __restrict__ precomputed_gsh = nullptr
) {
    constexpr int R  = 256;
    constexpr int SK = 4;

    const int tok_base = static_cast<int>(blockIdx.x) * 64;
    const int sk       = static_cast<int>(blockIdx.y);
    if (tok_base >= T_cur || sk >= SK) return;

    const int tid   = threadIdx.x; // 256 threads = 8 warps = 4 R-warps x 2 T-warps
    const int warp  = tid >> 5;
    const int wn    = warp >> 1;   // 0..3 -> 64 R-rows (RN_IT = 4)
    const int wt    = warp & 1;    // 0..1 -> 32 tokens (TM_IT = 4)
    const int lane  = tid & 31;
    const int H4    = H << 2;
    const int k_beg = sk * H;

    // 42.52 KiB static SMEM (<= 48 KiB) -> GUARANTEED 2 CTAs/SM on sm_120a, 0B register spills!
    union alignas(16) ShMem {
        uint8_t       w[2][256][64]; // 32,768 B
        __nv_bfloat16 out[64][256];  // 32,768 B
    };
    __shared__ alignas(16) ShMem   sh;
    __shared__ alignas(16) uint8_t sh_xq[2][64][64]; //  8,192 B
    __shared__ alignas(16) float   sh_xsc[2][64];    //    512 B
    __shared__ alignas(16) float   sh_tok_s[64];     //    256 B
    __shared__ alignas(16) float   sh_ws_moe[64];    //    256 B
    __shared__ alignas(16) float   sh_gsh[64];       //    256 B
    __shared__ alignas(16) float   sh_ss[64];        //    256 B
    __shared__ alignas(16) float   sh_inj[64][4];    //  1,024 B
    __shared__ int                 sh_is_last;

    const int x_r0 = tid >> 3; // 0..31 (2 passes -> 64 tokens!)
    const int x_l8 = tid & 7;  // 0..7

    if (x_l8 == 0) {
        sh_ss[x_r0]      = 0.0f;
        sh_ss[x_r0 + 32] = 0.0f;
        if constexpr (HAS_INJ) {
            *reinterpret_cast<float4*>(&sh_inj[x_r0][0])      = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(&sh_inj[x_r0 + 32][0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    if constexpr (DO_WRITEBACK) {
        if (tid < 64) {
            const int tg = tok_base + tid;
            sh_tok_s[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
    }
    if constexpr (HAS_DEFERRED_MOE) {
        if (tid < 64) {
            const int tg = tok_base + tid;
            sh_ws_moe[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(moe_beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
        if (precomputed_gsh != nullptr) {
            if (tid < 64) {
                const int tg = tok_base + tid;
                sh_gsh[tid] = (tg < T_cur) ? __ldg(precomputed_gsh + tg) : 0.0f;
            }
        } else if (shared_out != nullptr && w_sh_gate != nullptr && mlp_x_in != nullptr) {
            const uint64_t l2_evict_mx = L2_PIN ? optc_l2_evict_first_policy() : 0ULL;
            #pragma unroll 1
            for (int p = 0; p < 2; ++p) {
                const int xr = x_r0 + p * 32;
                const int tg = tok_base + xr;
                float gdot = 0.0f;
                if (tg < T_cur) {
                    const __nv_bfloat16* mx_row = mlp_x_in + static_cast<size_t>(tg) * H;
                    for (int i = x_l8 * 8; i < H; i += 64) {
                        const uint4 mxr = L2_PIN
                            ? ldg_stream_u4(reinterpret_cast<const uint4*>(mx_row + i), l2_evict_mx)
                            : __ldg(reinterpret_cast<const uint4*>(mx_row + i));
                        const uint4 wgr = __ldg(reinterpret_cast<const uint4*>(w_sh_gate + i));
                        const __nv_bfloat162* mv = reinterpret_cast<const __nv_bfloat162*>(&mxr);
                        const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&wgr);
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float2 mf = __bfloat1622float2(mv[q]);
                            const float2 wf = __bfloat1622float2(wv[q]);
                            gdot = fmaf(mf.x, wf.x, fmaf(mf.y, wf.y, gdot));
                        }
                    }
                }
                gdot += __shfl_xor_sync(0xffffffffu, gdot, 1, 8);
                gdot += __shfl_xor_sync(0xffffffffu, gdot, 2, 8);
                gdot += __shfl_xor_sync(0xffffffffu, gdot, 4, 8);
                if (x_l8 == 0) {
                    sh_gsh[xr] = (tg < T_cur) ? (1.0f / (1.0f + __expf(-gdot))) : 0.0f;
                }
            }
        } else {
            if (tid < 64) sh_gsh[tid] = 1.0f;
        }
    }
    if constexpr (DO_WRITEBACK || HAS_DEFERRED_MOE) {
        __syncthreads();
    }

    // 4 x 4 x 4 = 64 float accumulator regs/thread -> 4x register reuse on BOTH A and B!
    float tot[4][4][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;
        }
    }

    auto red8 = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
        return v;
    };

    auto issue_w = [&](int stage, int k_loc) {
        const int w_r0  = tid >> 2;
        const int w_c16 = tid & 3;
        const int k0    = k_beg + k_loc;
        #pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int wr   = w_r0 + p * 64;
            const int sc16 = w_c16 ^ ((wr >> 1) & 3);
            if constexpr (L2_PIN) {
                fp8_cp_async_cg_16_l2_256b(
                    &sh.w[stage][wr][sc16 << 4],
                    W_down_fp8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4));
            } else {
                fp8_cp_async_cg_16(
                    &sh.w[stage][wr][sc16 << 4],
                    W_down_fp8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4));
            }
        }
        fp8_cp_async_commit();
    };

    auto prefetch_x_l1 = [&](int k_loc) {
        const int k0  = k_beg + k_loc;
        const int tg0 = tok_base + x_r0;
        const int tg1 = tg0 + 32;
        if (x_l8 == 0 && tg0 < T_cur) {
            fp8_prefetch_global_l1(X + static_cast<size_t>(tg0) * H4 + k0);
        } else if (x_l8 == 1 && tg1 < T_cur) {
            fp8_prefetch_global_l1(X + static_cast<size_t>(tg1) * H4 + k0);
        }
        if constexpr (DO_WRITEBACK) {
            if (x_l8 == 2 && tg0 < T_cur) {
                fp8_prefetch_global_l1(branch_out + static_cast<size_t>(tg0) * H + k_loc);
            } else if (x_l8 == 3 && tg1 < T_cur) {
                fp8_prefetch_global_l1(branch_out + static_cast<size_t>(tg1) * H + k_loc);
            }
        }
        if constexpr (HAS_DEFERRED_MOE) {
            if (x_l8 == 4 && tg0 < T_cur) {
                fp8_prefetch_global_l1(moe_out + static_cast<size_t>(tg0) * H + k_loc);
            } else if (x_l8 == 5 && tg1 < T_cur) {
                fp8_prefetch_global_l1(moe_out + static_cast<size_t>(tg1) * H + k_loc);
            } else if (shared_out != nullptr) {
                if (x_l8 == 6 && tg0 < T_cur) {
                    fp8_prefetch_global_l1(shared_out + static_cast<size_t>(tg0) * H + k_loc);
                } else if (x_l8 == 7 && tg1 < T_cur) {
                    fp8_prefetch_global_l1(shared_out + static_cast<size_t>(tg1) * H + k_loc);
                }
            }
        }
    };

    auto load_quant_x_m3 = [&](int stage, int k_loc) {
        const int x_c   = x_l8 * 8;
        const int x_c16 = x_l8 >> 1;
        const int x_h8  = (x_l8 & 1) << 3;
        const int k0 = k_beg + k_loc;
        const uint64_t l2_keep  = L2_PIN ? fp8_l2_evict_last_policy() : 0ULL;
        const uint64_t l2_evict = L2_PIN ? optc_l2_evict_first_policy() : 0ULL;
        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c + 4));
        // Wave M3(a): Hoist W_inj[0..3] ONCE outside p=0..1 loop (halves W_inj loads!)
        uint4 wi[HAS_INJ ? 4 : 1];
        if constexpr (HAS_INJ) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                wi[r] = __ldg(reinterpret_cast<const uint4*>(
                    W_inj + static_cast<size_t>(r) * H4 + k0 + x_c));
            }
        }
        #pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const int xr = x_r0 + p * 32;
            const int tg = tok_base + xr;
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (tg < T_cur) {
                const void* xptr = X + static_cast<size_t>(tg) * H4 + k0 + x_c;
                if constexpr (L2_PIN) raw = fp8_ld_global_l2_hint_u4(xptr, l2_keep);
                else                  raw = *reinterpret_cast<const uint4*>(xptr);
            }
            auto* bv = reinterpret_cast<__nv_bfloat162*>(&raw);

            if constexpr (HAS_DEFERRED_MOE) {
                if (tg < T_cur) {
                    const float ws_moe_x = sh_ws_moe[xr];
                    const size_t h_off = static_cast<size_t>(tg) * H + k_loc + x_c;
                    const uint4 mraw = L2_PIN
                        ? ldg_stream_u4(reinterpret_cast<const uint4*>(moe_out + h_off), l2_evict)
                        : __ldg(reinterpret_cast<const uint4*>(moe_out + h_off));
                    const auto* mb = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                    if (shared_out != nullptr) {
                        const float gsh_x = sh_gsh[xr];
                        const uint4 sraw = L2_PIN
                            ? ldg_stream_u4(reinterpret_cast<const uint4*>(shared_out + h_off), l2_evict)
                            : __ldg(reinterpret_cast<const uint4*>(shared_out + h_off));
                        const auto* sb = reinterpret_cast<const __nv_bfloat162*>(&sraw);
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float2 xf = __bfloat1622float2(bv[q]);
                            const float2 mf = __bfloat1622float2(mb[q]);
                            const float2 sf = __bfloat1622float2(sb[q]);
                            const float c0 = fmaf(gsh_x, sf.x, mf.x);
                            const float c1 = fmaf(gsh_x, sf.y, mf.y);
                            bv[q] = __floats2bfloat162_rn(fmaf(c0, ws_moe_x, xf.x), fmaf(c1, ws_moe_x, xf.y));
                        }
                    } else {
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float2 xf = __bfloat1622float2(bv[q]);
                            const float2 mf = __bfloat1622float2(mb[q]);
                            bv[q] = __floats2bfloat162_rn(fmaf(mf.x, ws_moe_x, xf.x), fmaf(mf.y, ws_moe_x, xf.y));
                        }
                    }
                    if constexpr (!DO_WRITEBACK) {
                        void* xdst = X + static_cast<size_t>(tg) * H4 + k0 + x_c;
                        if constexpr (L2_PIN) fp8_st_global_l2_hint_u4(xdst, raw, l2_keep);
                        else                  *reinterpret_cast<uint4*>(xdst) = raw;
                    }
                }
            }

            if constexpr (DO_WRITEBACK) {
                if (tg < T_cur) {
                    const float ws_br_x = sh_tok_s[xr];
                    const size_t h_off = static_cast<size_t>(tg) * H + k_loc + x_c;
                    const uint4 braw = L2_PIN
                        ? ldg_stream_u4(reinterpret_cast<const uint4*>(branch_out + h_off), l2_evict)
                        : __ldg(reinterpret_cast<const uint4*>(branch_out + h_off));
                    const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&braw);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 bf = __bfloat1622float2(bb[q]);
                        bv[q] = __floats2bfloat162_rn(fmaf(bf.x, ws_br_x, xf.x), fmaf(bf.y, ws_br_x, xf.y));
                    }
                    void* xdst = X + static_cast<size_t>(tg) * H4 + k0 + x_c;
                    if constexpr (L2_PIN) fp8_st_global_l2_hint_u4(xdst, raw, l2_keep);
                    else                  *reinterpret_cast<uint4*>(xdst) = raw;
                }
            }

            float2 v0 = __bfloat1622float2(bv[0]);
            float2 v1 = __bfloat1622float2(bv[1]);
            float2 v2 = __bfloat1622float2(bv[2]);
            float2 v3 = __bfloat1622float2(bv[3]);
            const float ss_t = red8(
                fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v1.x, v1.x, fmaf(v1.y, v1.y,
                fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v3.x, v3.x, v3.y * v3.y))))))));
            if (x_l8 == 0) sh_ss[xr] += ss_t;

            v0.x *= g0.x; v0.y *= g0.y; v1.x *= g0.z; v1.y *= g0.w;
            v2.x *= g1.x; v2.y *= g1.y; v3.x *= g1.z; v3.y *= g1.w;

            if constexpr (HAS_INJ) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wi[r]);
                    const float2 w0 = __bfloat1622float2(wv[0]);
                    const float2 w1 = __bfloat1622float2(wv[1]);
                    const float2 w2 = __bfloat1622float2(wv[2]);
                    const float2 w3 = __bfloat1622float2(wv[3]);
                    const float jt = red8(
                        fmaf(v0.x, w0.x, fmaf(v0.y, w0.y, fmaf(v1.x, w1.x, fmaf(v1.y, w1.y,
                        fmaf(v2.x, w2.x, fmaf(v2.y, w2.y, fmaf(v3.x, w3.x, v3.y * w3.y))))))));
                    if (x_l8 == 0) sh_inj[xr][r] += jt;
                }
            }

            float amax = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))),
                               fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
            const float sc     = fmaxf(amax * (1.0f / 1.75f), 1e-12f);
            const float inv_sc = (tg < T_cur) ? (1.0f / sc) : 0.0f;
            if (x_l8 == 0) sh_xsc[stage][xr] = (tg < T_cur) ? sc : 0.0f;
            uint2 q2;
            q2.x = fp8_f32x4_to_e4m3x4_u32(v0.x * inv_sc, v0.y * inv_sc, v1.x * inv_sc, v1.y * inv_sc);
            q2.y = fp8_f32x4_to_e4m3x4_u32(v2.x * inv_sc, v2.y * inv_sc, v3.x * inv_sc, v3.y * inv_sc);
            const int sc16 = x_c16 ^ ((xr >> 1) & 3);
            *reinterpret_cast<uint2*>(&sh_xq[stage][xr][(sc16 << 4) + x_h8]) = q2;
        }
    };

    // Prologue: load K=0 stage (and prefetch K=64 into L1 for M3_MODE == 1!)
    issue_w(0, 0);
    if constexpr (M3_MODE == 1) {
        if (64 < H) prefetch_x_l1(64);
    }
    load_quant_x_m3(0, 0);
    fp8_cp_async_wait<0>();
    __syncthreads();

    const int tl = lane & 3;

    int cur = 0;
    #pragma unroll 1
    for (int k_loc = 0; k_loc < H; k_loc += 64) {
        const int nxt = cur ^ 1;
        const int kn  = k_loc + 64;

        if (kn < H) {
            issue_w(nxt, kn);
            if constexpr (M3_MODE == 1) {
                // M3_MODE == 1: run hoisted load_quant_x BEFORE MMA(cur) (hits L1 from prior prefetch;
                // X writeback stores + W_down cp.async + kn+64 L1 prefetch all overlap MMA(cur)!)
                if (kn + 64 < H) prefetch_x_l1(kn + 64);
                load_quant_x_m3(nxt, kn);
            } else {
                // M3_MODE == 2: zero-register async L1+L2 prefetch of X/br/moe/sh[kn] BEFORE MMA(cur)
                // so HBM reads overlap all 32 Tensor Core MMAs with 0B register spills!
                prefetch_x_l1(kn);
            }
        }

        // Hoist ldmatrix.x2 (X) OUT of rn loop (4x fewer X SMEM loads, 4x4 outer product reuse!)
        const int c16_a0 = (lane >> 4);
        const int c16_b0 = (lane >> 3) & 1;
        uint32_t b0_0[4], b1_0[4], b0_1[4], b1_1[4];
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int xr_m = wt * 32 + tm * 8 + (lane & 7);
            const uint32_t ax0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b0 ^ ((xr_m >> 1) & 3)) << 4]));
            const uint32_t ax1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][((2 + c16_b0) ^ ((xr_m >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_0[tm]), "=r"(b1_0[tm]) : "r"(ax0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_1[tm]), "=r"(b1_1[tm]) : "r"(ax1));
        }

        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int wr = wn * 64 + rn * 16 + (lane & 15);
            uint32_t dh0[4] = {0u, 0u, 0u, 0u};
            uint32_t dh1[4] = {0u, 0u, 0u, 0u};
            uint32_t a0, a1, a2, a3;
            const uint32_t aw0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a0 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw0));
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0[tm]), "r"(b1_0[tm]));
            }
            const uint32_t aw1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][((2 + c16_a0) ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw1));
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1[tm]), "r"(b1_1[tm]));
            }
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                const int lt = wt * 32 + tm * 8 + tl * 2;
                const float xs0 = sh_xsc[cur][lt + 0];
                const float xs1 = sh_xsc[cur][lt + 1];
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dh0[tm]));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dh1[tm]));
                tot[rn][tm][0] = fmaf(f01.x, xs0, tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(f01.y, xs1, tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(f23.x, xs0, tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(f23.y, xs1, tot[rn][tm][3]);
            }
        }

        if (kn < H) {
            if constexpr (M3_MODE == 2) {
                load_quant_x_m3(nxt, kn);
            }
            fp8_cp_async_wait<0>();
            __syncthreads();
            cur = nxt;
        }
    }

    // Finalize inv_rms & W_inj from SMEM accumulators (64 tokens -> tid < 64)
    __syncthreads();
    if (tid < 64) {
        const int tg = tok_base + tid;
        float ir_v = 0.0f;
        if (tg < T_cur) {
            ir_v = rsqrtf(sh_ss[tid] / static_cast<float>(H) + eps);
            inv_rms_out[static_cast<size_t>(tg) * 4 + sk] = ir_v;
            if constexpr (HAS_INJ) {
                const float sc = ir_v * 0.25f;
                const float4 ij = *reinterpret_cast<const float4*>(&sh_inj[tid][0]);
                *reinterpret_cast<float4*>(inj_part + (static_cast<size_t>(sk) * T_cur + tg) * 4) =
                    make_float4(ij.x * sc, ij.y * sc, ij.z * sc, ij.w * sc);
            }
        }
        sh_tok_s[tid] = ir_v;
    }
    __syncthreads();

    // Stage BF16 partials into dead sh.w (32 KB = 64 x 256 BF16!) -> 100% coalesced uint4 flush!
    const int g = lane >> 2;
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
        const float wsc0 = __ldg(W_down_sc + rr0) * 0.25f;
        const float wsc1 = __ldg(W_down_sc + rr1) * 0.25f;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int lt0 = wt * 32 + tm * 8 + tl * 2, lt1 = lt0 + 1;
            const float ir0 = sh_tok_s[lt0];
            const float ir1 = sh_tok_s[lt1];
            sh.out[lt0][rr0] = __float2bfloat16(tot[rn][tm][0] * ir0 * wsc0);
            sh.out[lt0][rr1] = __float2bfloat16(tot[rn][tm][2] * ir0 * wsc1);
            sh.out[lt1][rr0] = __float2bfloat16(tot[rn][tm][1] * ir1 * wsc0);
            sh.out[lt1][rr1] = __float2bfloat16(tot[rn][tm][3] * ir1 * wsc1);
        }
    }
    __syncthreads();

    const size_t sk_stride = static_cast<size_t>(T_cur) * R;
    const size_t sk_off    = static_cast<size_t>(sk) * sk_stride;
    const int sr0 = tid >> 5;
    const int sc0 = (tid & 31) * 8;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int lt = sr0 + p * 8;
        const int tg = tok_base + lt;
        if (tg < T_cur) {
            *reinterpret_cast<uint4*>(partial_bf16 + sk_off + static_cast<size_t>(tg) * R + sc0) =
                *reinterpret_cast<const uint4*>(&sh.out[lt][sc0]);
        }
    }

    if (sk_done == nullptr) return;

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done[blockIdx.x], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
        if (sh_is_last) sk_done[blockIdx.x] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if constexpr (HAS_INJ) {
        const int lt = tid >> 2;
        const int r  = tid & 3;
        const int tg = tok_base + lt;
        if (tg < T_cur && Inj_out != nullptr) {
            float iv = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                iv += __ldcg(&inj_part[(static_cast<size_t>(s) * T_cur + tg) * 4 + r]);
            }
            Inj_out[static_cast<size_t>(tg) * 4 + r] = iv;
        }
    }

    // Last CTA: 8 warps x 8 tokens/warp = 64 tokens -> SiLU -> per-token (M_fp8, M_sc) scaled to [-3.5, +3.5]
    const uint64_t l2_evict_ep = L2_PIN ? optc_l2_evict_first_policy() : 0ULL;
    const int r_col = lane * 8;
    #pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        const int lt = warp * 8 + j;
        const int tg = tok_base + lt;
        if (tg >= T_cur) break;

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const size_t base_off = static_cast<size_t>(tg) * R + r_col;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 raw;
            if (s == sk) {
                raw = *reinterpret_cast<const uint4*>(&sh.out[lt][r_col]);
            } else if constexpr (L2_PIN) {
                raw = fp8_ldcg_l2_hint_u4(
                    partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off, l2_evict_ep);
            } else {
                raw = __ldcg(reinterpret_cast<const uint4*>(
                    partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off));
            }
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(bv[q]);
                acc[q * 2 + 0] += f.x;
                acc[q * 2 + 1] += f.y;
            }
        }
        float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            acc[q] = acc[q] / (1.0f + __expf(-acc[q]));
            amax   = fmaxf(amax, fabsf(acc[q]));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc     = fmaxf(amax * (1.0f / 3.5f), 1e-12f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0) M_sc[tg] = sc;
        uint2 q2;
        q2.x = fp8_f32x4_to_e4m3x4_u32(acc[0] * inv_sc, acc[1] * inv_sc, acc[2] * inv_sc, acc[3] * inv_sc);
        q2.y = fp8_f32x4_to_e4m3x4_u32(acc[4] * inv_sc, acc[5] * inv_sc, acc[6] * inv_sc, acc[7] * inv_sc);
        *reinterpret_cast<uint2*>(M_fp8 + base_off) = q2;
    }
}

// ============================================================================
// 3C-3r3b) Wave R3: 170-SM Balanced BM=32 Fused 1-Pass FP8 HC-Down/Inj Prefill Kernel
//   - Launches 256 CTAs @ T=2048, 384 CTAs @ T=3072, 512 CTAs @ T=4096 (= 3.01 waves on 170 SMs,
//     eliminating BM=64's 1.50-wave tail imbalance at T=4096 AND 0.75-wave under-utilization at T=2048!)
//   - HALF the accumulator registers (`tot[4][2][4]` = 32 regs vs 64 regs -> ~80 total regs, 0B spills!)
//   - Register-accumulated `ss_r` + `inj_r[4]` (eliminates ALL 960 warp shuffles + 320 SMEM RMWs in K-loop!)
//   - Single-pass `p = 0` (`32` tokens = 256 threads / 8 lanes/token!) -> ZERO token loop inside `load_quant_x`!
//   - 16-bit packed `sk_done[64]` supports up to 128 token blocks (`T_sub <= 4096`), 100% self-resetting!
//   - 37.5 KiB static SMEM -> GUARANTEED 2 CTAs/SM on sm_120a!
// ============================================================================
template <bool DO_WRITEBACK, bool HAS_DEFERRED_MOE, bool HAS_INJ, bool L2_PIN = true, bool STREAM_MAJOR = false>
__global__ __launch_bounds__(256, 2)
void hc_wb_down_inj_fp8_bm32_r3_kernel(
    __nv_bfloat16*       __restrict__ X,
    const __nv_bfloat16* __restrict__ branch_out,
    const float*         __restrict__ beta,
    const __nv_bfloat16* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ shared_out,
    const float*         __restrict__ moe_beta,
    const __nv_bfloat16* __restrict__ mlp_x_in,
    const __nv_bfloat16* __restrict__ w_sh_gate,
    const float*         __restrict__ gamma,
    const uint8_t*       __restrict__ W_down_fp8,
    const float*         __restrict__ W_down_sc,
    const __nv_bfloat16* __restrict__ W_inj,
    __nv_bfloat16*       __restrict__ partial_bf16,
    float*               __restrict__ inj_part,
    float*               __restrict__ inv_rms_out,
    uint8_t*             __restrict__ M_fp8,
    float*               __restrict__ M_sc,
    float*               __restrict__ Inj_out,
    uint32_t*            __restrict__ sk_done,
    int T_cur, int H, float eps = 1e-6f,
    const float*         __restrict__ precomputed_gsh = nullptr
) {
    constexpr int R  = 256;
    constexpr int SK = 4;

    const int sk       = STREAM_MAJOR ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
    const int t_blk    = STREAM_MAJOR ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int tok_base = t_blk * 32;
    if (tok_base >= T_cur || sk >= SK) return;

    const int tid   = threadIdx.x; // 256 threads = 8 warps = 4 R-warps x 2 T-warps (16 tokens/T-warp -> TM_IT=2!)
    const int warp  = tid >> 5;
    const int wn    = warp >> 1;   // 0..3 -> 64 R-rows
    const int wt    = warp & 1;    // 0..1 -> 16 tokens
    const int lane  = tid & 31;
    const int H4    = H << 2;
    const int k_beg = sk * H;

    union alignas(16) ShMem {
        uint8_t       w[2][256][64]; // 32,768 B
        __nv_bfloat16 out[32][256];  // 16,384 B
    };
    __shared__ alignas(16) ShMem   sh;
    __shared__ alignas(16) uint8_t sh_xq[2][32][64]; //  4,096 B
    __shared__ alignas(16) float   sh_xsc[2][32];    //    256 B
    __shared__ alignas(16) float   sh_tok_s[32];     //    128 B
    __shared__ alignas(16) float   sh_ws_moe[32];    //    128 B
    __shared__ alignas(16) float   sh_gsh[32];       //    128 B
    __shared__ int                 sh_is_last;

    const int xr    = tid >> 3;        // 0..31 (1:1 exact mapping, NO p=0..1 loop!)
    const int x_l8  = tid & 7;         // 0..7
    const int x_c   = x_l8 * 8;        // 0..56
    const int x_c16 = x_l8 >> 1;       // 0..3
    const int x_h8  = (x_l8 & 1) << 3; // 0 or 8
    const int tg_x  = tok_base + xr;
    const bool x_ok = (tg_x < T_cur);

    if constexpr (DO_WRITEBACK) {
        if (tid < 32) {
            const int tg = tok_base + tid;
            sh_tok_s[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
    }
    if constexpr (HAS_DEFERRED_MOE) {
        if (tid < 32) {
            const int tg = tok_base + tid;
            sh_ws_moe[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(moe_beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
        if (precomputed_gsh != nullptr) {
            if (tid < 32) {
                const int tg = tok_base + tid;
                sh_gsh[tid] = (tg < T_cur) ? __ldg(precomputed_gsh + tg) : 0.0f;
            }
        } else if (shared_out != nullptr && w_sh_gate != nullptr && mlp_x_in != nullptr) {
            float gdot = 0.0f;
            if (x_ok) {
                const __nv_bfloat16* mx_row = mlp_x_in + static_cast<size_t>(tg_x) * H;
                for (int i = x_c; i < H; i += 64) {
                    const uint4 mxr = __ldg(reinterpret_cast<const uint4*>(mx_row + i));
                    const uint4 wgr = __ldg(reinterpret_cast<const uint4*>(w_sh_gate + i));
                    const __nv_bfloat162* mv = reinterpret_cast<const __nv_bfloat162*>(&mxr);
                    const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&wgr);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 mf = __bfloat1622float2(mv[q]);
                        const float2 wf = __bfloat1622float2(wv[q]);
                        gdot = fmaf(mf.x, wf.x, fmaf(mf.y, wf.y, gdot));
                    }
                }
            }
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 1, 8);
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 2, 8);
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 4, 8);
            if (x_l8 == 0) sh_gsh[xr] = x_ok ? (1.0f / (1.0f + __expf(-gdot))) : 0.0f;
        } else {
            if (tid < 32) sh_gsh[tid] = 1.0f;
        }
    }
    if constexpr (DO_WRITEBACK || HAS_DEFERRED_MOE) {
        __syncthreads();
    }

    const float ws_br_x  = DO_WRITEBACK     ? sh_tok_s[xr]  : 0.0f;
    const float ws_moe_x = HAS_DEFERRED_MOE ? sh_ws_moe[xr] : 0.0f;
    const float gsh_x    = HAS_DEFERRED_MOE ? sh_gsh[xr]    : 0.0f;

    // Only 32 accumulator regs + 5 register-resident ss/inj accs (ZERO K-loop red8 shuffles & SMEM RMWs!)
    float tot[4][2][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;
        }
    }
    float ss_acc = 0.0f;
    float inj_acc[HAS_INJ ? 4 : 1];
    if constexpr (HAS_INJ) { inj_acc[0] = inj_acc[1] = inj_acc[2] = inj_acc[3] = 0.0f; }

    auto red8 = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
        return v;
    };

    auto issue_w = [&](int stage, int k_loc) {
        const int w_r0  = tid >> 2;
        const int w_c16 = tid & 3;
        const int k0    = k_beg + k_loc;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int wr   = w_r0 + p * 64;
            const int sc16 = w_c16 ^ ((wr >> 1) & 3);
            fp8_cp_async_cg_16_l2_256b(
                &sh.w[stage][wr][sc16 << 4],
                W_down_fp8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4));
        }
        fp8_cp_async_commit();
    };

    const uint64_t l2_keep = L2_PIN ? fp8_l2_evict_last_policy() : 0ULL;
    auto load_quant_x = [&](int stage, int k_loc) {
        const int k0 = k_beg + k_loc;
        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c + 4));

        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (x_ok) {
            const void* xptr = X + static_cast<size_t>(tg_x) * H4 + k0 + x_c;
            if constexpr (L2_PIN) raw = fp8_ld_global_l2_hint_u4(xptr, l2_keep);
            else                  raw = *reinterpret_cast<const uint4*>(xptr);
        }
        auto* bv = reinterpret_cast<__nv_bfloat162*>(&raw);

        if constexpr (HAS_DEFERRED_MOE) {
            if (x_ok) {
                const size_t h_off = static_cast<size_t>(tg_x) * H + k_loc + x_c;
                const uint4 mraw = __ldg(reinterpret_cast<const uint4*>(moe_out + h_off));
                const auto* mb = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                if (shared_out != nullptr) {
                    const uint4 sraw = __ldg(reinterpret_cast<const uint4*>(shared_out + h_off));
                    const auto* sb = reinterpret_cast<const __nv_bfloat162*>(&sraw);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 mf = __bfloat1622float2(mb[q]);
                        const float2 sf = __bfloat1622float2(sb[q]);
                        const float c0 = fmaf(gsh_x, sf.x, mf.x);
                        const float c1 = fmaf(gsh_x, sf.y, mf.y);
                        bv[q] = __floats2bfloat162_rn(fmaf(c0, ws_moe_x, xf.x), fmaf(c1, ws_moe_x, xf.y));
                    }
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 mf = __bfloat1622float2(mb[q]);
                        bv[q] = __floats2bfloat162_rn(fmaf(mf.x, ws_moe_x, xf.x), fmaf(mf.y, ws_moe_x, xf.y));
                    }
                }
                if constexpr (!DO_WRITEBACK) {
                    void* xdst = X + static_cast<size_t>(tg_x) * H4 + k0 + x_c;
                    if constexpr (L2_PIN) fp8_st_global_l2_hint_u4(xdst, raw, l2_keep);
                    else                  *reinterpret_cast<uint4*>(xdst) = raw;
                }
            }
        }
        if constexpr (DO_WRITEBACK) {
            if (x_ok) {
                const uint4 braw = __ldg(reinterpret_cast<const uint4*>(branch_out + static_cast<size_t>(tg_x) * H + k_loc + x_c));
                const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&braw);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 xf = __bfloat1622float2(bv[q]);
                    const float2 bf = __bfloat1622float2(bb[q]);
                    bv[q] = __floats2bfloat162_rn(fmaf(bf.x, ws_br_x, xf.x), fmaf(bf.y, ws_br_x, xf.y));
                }
                void* xdst = X + static_cast<size_t>(tg_x) * H4 + k0 + x_c;
                if constexpr (L2_PIN) fp8_st_global_l2_hint_u4(xdst, raw, l2_keep);
                else                  *reinterpret_cast<uint4*>(xdst) = raw;
            }
        }

        float2 v0 = __bfloat1622float2(bv[0]);
        float2 v1 = __bfloat1622float2(bv[1]);
        float2 v2 = __bfloat1622float2(bv[2]);
        float2 v3 = __bfloat1622float2(bv[3]);
        ss_acc = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v1.x, v1.x, fmaf(v1.y, v1.y,
                 fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, ss_acc))))))));

        v0.x *= g0.x; v0.y *= g0.y; v1.x *= g0.z; v1.y *= g0.w;
        v2.x *= g1.x; v2.y *= g1.y; v3.x *= g1.z; v3.y *= g1.w;

        if constexpr (HAS_INJ) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint4 wir = __ldg(reinterpret_cast<const uint4*>(
                    W_inj + static_cast<size_t>(r) * H4 + k0 + x_c));
                const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wir);
                const float2 w0 = __bfloat1622float2(wv[0]);
                const float2 w1 = __bfloat1622float2(wv[1]);
                const float2 w2 = __bfloat1622float2(wv[2]);
                const float2 w3 = __bfloat1622float2(wv[3]);
                inj_acc[r] = fmaf(v0.x, w0.x, fmaf(v0.y, w0.y, fmaf(v1.x, w1.x, fmaf(v1.y, w1.y,
                             fmaf(v2.x, w2.x, fmaf(v2.y, w2.y, fmaf(v3.x, w3.x, fmaf(v3.y, w3.y, inj_acc[r]))))))));
            }
        }

        float amax = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))),
                           fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
        const float sc     = fmaxf(amax * (1.0f / 1.75f), 1e-12f);
        const float inv_sc = x_ok ? (1.0f / sc) : 0.0f;
        if (x_l8 == 0) sh_xsc[stage][xr] = x_ok ? sc : 0.0f;
        uint2 q2;
        q2.x = fp8_f32x4_to_e4m3x4_u32(v0.x * inv_sc, v0.y * inv_sc, v1.x * inv_sc, v1.y * inv_sc);
        q2.y = fp8_f32x4_to_e4m3x4_u32(v2.x * inv_sc, v2.y * inv_sc, v3.x * inv_sc, v3.y * inv_sc);
        const int sc16 = x_c16 ^ ((xr >> 1) & 3);
        *reinterpret_cast<uint2*>(&sh_xq[stage][xr][(sc16 << 4) + x_h8]) = q2;
    };

    issue_w(0, 0);
    load_quant_x(0, 0);
    fp8_cp_async_wait<0>();
    __syncthreads();

    const int tl     = lane & 3;
    const int c16_a0 = (lane >> 4);
    const int c16_a1 = 2 + c16_a0;
    const int c16_b0 = (lane >> 3) & 1;
    const int c16_b1 = 2 + c16_b0;

    int cur = 0;
    #pragma unroll 1
    for (int k_loc = 0; k_loc < H; k_loc += 64) {
        const int nxt = cur ^ 1;
        const int kn  = k_loc + 64;
        if (kn < H) issue_w(nxt, kn);

        uint32_t b0_0[2], b1_0[2], b0_1[2], b1_1[2];
        float xs0[2], xs1[2];
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int xr_m = wt * 16 + tm * 8 + (lane & 7);
            const uint32_t ax0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b0 ^ ((xr_m >> 1) & 3)) << 4]));
            const uint32_t ax1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b1 ^ ((xr_m >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_0[tm]), "=r"(b1_0[tm]) : "r"(ax0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_1[tm]), "=r"(b1_1[tm]) : "r"(ax1));
            const int lt = wt * 16 + tm * 8 + tl * 2;
            xs0[tm] = sh_xsc[cur][lt + 0];
            xs1[tm] = sh_xsc[cur][lt + 1];
        }

        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int wr = wn * 64 + rn * 16 + (lane & 15);
            uint32_t dh0[2] = {0u, 0u}, dh1[2] = {0u, 0u};
            uint32_t a0, a1, a2, a3;
            const uint32_t aw0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a0 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw0));
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0[tm]), "r"(b1_0[tm]));
            }
            const uint32_t aw1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a1 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw1));
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1[tm]), "r"(b1_1[tm]));
            }
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dh0[tm]));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dh1[tm]));
                tot[rn][tm][0] = fmaf(f01.x, xs0[tm], tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(f01.y, xs1[tm], tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(f23.x, xs0[tm], tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(f23.y, xs1[tm], tot[rn][tm][3]);
            }
        }

        if (kn < H) {
            load_quant_x(nxt, kn);
            fp8_cp_async_wait<0>();
            __syncthreads();
            cur = nxt;
        }
    }

    // Reduce ss_acc & inj_acc ONCE after K-loop!
    ss_acc = red8(ss_acc);
    if constexpr (HAS_INJ) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) inj_acc[r] = red8(inj_acc[r]);
    }
    if (x_l8 == 0) {
        float ir_v = 0.0f;
        if (x_ok) {
            ir_v = rsqrtf(ss_acc / static_cast<float>(H) + eps);
            inv_rms_out[static_cast<size_t>(tg_x) * 4 + sk] = ir_v;
            if constexpr (HAS_INJ) {
                const float sc = ir_v * 0.25f;
                *reinterpret_cast<float4*>(inj_part + (static_cast<size_t>(sk) * T_cur + tg_x) * 4) =
                    make_float4(inj_acc[0] * sc, inj_acc[1] * sc, inj_acc[2] * sc, inj_acc[3] * sc);
            }
        }
        sh_tok_s[xr] = ir_v;
    }
    __syncthreads();

    const int g = lane >> 2;
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
        const float wsc0 = __ldg(W_down_sc + rr0) * 0.25f;
        const float wsc1 = __ldg(W_down_sc + rr1) * 0.25f;
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int lt0 = wt * 16 + tm * 8 + tl * 2, lt1 = lt0 + 1;
            const float ir0 = sh_tok_s[lt0];
            const float ir1 = sh_tok_s[lt1];
            sh.out[lt0][rr0] = __float2bfloat16(tot[rn][tm][0] * ir0 * wsc0);
            sh.out[lt0][rr1] = __float2bfloat16(tot[rn][tm][2] * ir0 * wsc1);
            sh.out[lt1][rr0] = __float2bfloat16(tot[rn][tm][1] * ir1 * wsc0);
            sh.out[lt1][rr1] = __float2bfloat16(tot[rn][tm][3] * ir1 * wsc1);
        }
    }
    __syncthreads();

    const size_t sk_stride = static_cast<size_t>(T_cur) * R;
    const size_t sk_off    = static_cast<size_t>(sk) * sk_stride;
    const int sr0 = tid >> 5;
    const int sc0 = (tid & 31) * 8;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int lt = sr0 + p * 8;
        const int tg = tok_base + lt;
        if (tg < T_cur) {
            *reinterpret_cast<uint4*>(partial_bf16 + sk_off + static_cast<size_t>(tg) * R + sc0) =
                *reinterpret_cast<const uint4*>(&sh.out[lt][sc0]);
        }
    }

    if (sk_done == nullptr) return;

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        // 16-bit packed turnstile inside sk_done[>=64] -> supports up to 128 BM=32 blocks (T_sub <= 4096)!
        const uint32_t inc  = (t_blk & 1) ? 0x10000u : 1u;
        const uint32_t prev = atomicAdd(&sk_done[t_blk >> 1], inc);
        const uint32_t cnt  = ((t_blk & 1) ? (prev >> 16) : (prev & 0xFFFFu)) + 1u;
        sh_is_last = (cnt == static_cast<uint32_t>(SK)) ? 1 : 0;
        if (sh_is_last) atomicSub(&sk_done[t_blk >> 1], static_cast<uint32_t>(SK) * inc);
    }
    __syncthreads();
    if (!sh_is_last) return;

    if constexpr (HAS_INJ) {
        if (tid < 128) {
            const int lt = tid >> 2;
            const int r  = tid & 3;
            const int tg = tok_base + lt;
            if (tg < T_cur && Inj_out != nullptr) {
                float iv = 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    iv += __ldcg(&inj_part[(static_cast<size_t>(s) * T_cur + tg) * 4 + r]);
                }
                Inj_out[static_cast<size_t>(tg) * 4 + r] = iv;
            }
        }
    }

    const uint64_t l2_evict_ep = L2_PIN ? optc_l2_evict_first_policy() : 0ULL;
    const int r_col = lane * 8;
    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int lt = warp * 4 + j;
        const int tg = tok_base + lt;
        if (tg >= T_cur) break;

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const size_t base_off = static_cast<size_t>(tg) * R + r_col;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 raw;
            if (s == sk) {
                raw = *reinterpret_cast<const uint4*>(&sh.out[lt][r_col]);
            } else if constexpr (L2_PIN) {
                raw = fp8_ldcg_l2_hint_u4(
                    partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off, l2_evict_ep);
            } else {
                raw = __ldcg(reinterpret_cast<const uint4*>(
                    partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off));
            }
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(bv[q]);
                acc[q * 2 + 0] += f.x;
                acc[q * 2 + 1] += f.y;
            }
        }
        float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            acc[q] = acc[q] / (1.0f + __expf(-acc[q]));
            amax   = fmaxf(amax, fabsf(acc[q]));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc     = fmaxf(amax * (1.0f / 3.5f), 1e-12f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0) M_sc[tg] = sc;
        uint2 q2;
        q2.x = fp8_f32x4_to_e4m3x4_u32(acc[0] * inv_sc, acc[1] * inv_sc, acc[2] * inv_sc, acc[3] * inv_sc);
        q2.y = fp8_f32x4_to_e4m3x4_u32(acc[4] * inv_sc, acc[5] * inv_sc, acc[6] * inv_sc, acc[7] * inv_sc);
        *reinterpret_cast<uint2*>(M_fp8 + base_off) = q2;
    }
}

// Clean launcher for Wave H1/H2A/H3A: Fused 1-pass FP8 HC WB (+ optional Deferred MoE WB) + RMS + Down + Inj!
// Automatically sub-chunks `T > t_max` (BM64: <= 4096 -> n_t64 <= 64; BM32: <= 2048 -> n_t32 <= 64)
// so `sk_done` (size >= 64) NEVER overflows!
// Scratch layout inside `tc_partial_buf` (needs >= 2,560 B/tok [or 6,656 B/tok w/ precombine], << 16,384 B/tok dHcGate!):
//   - `partial_bf16`: [4, T_cur, 256] BF16
//   - `inj_part`:     [4, T_cur, 4]   FP32 (aligned 256B)
//   - `gsh_buf`:      [T_cur]         FP32 (aligned 256B, Wave H3A precomputed shared_expert_gate)
//   - `moe_comb`:     [T_cur, H]      BF16 (aligned 256B, optional Wave H3A precombine)
inline void launch_hc_dyn_fused_wb_rms_down_inj_fp8_prefill(
    __nv_bfloat16*       X_hc4,           // [T, 4, H] BF16 (updated in-place if do_writeback or has_deferred_moe)
    const __nv_bfloat16* branch_out,      // [T, H]    BF16 (nullable if !do_writeback)
    const float*         beta,            // [T, 4]    FP32 (nullable if !do_writeback)
    bool                 do_writeback,
    bool                 has_deferred_moe,
    const __nv_bfloat16* moe_out,         // [T, H]    BF16 (nullable if !has_deferred_moe)
    const __nv_bfloat16* shared_out,      // [T, H]    BF16 (nullable even if has_deferred_moe)
    const float*         moe_beta,        // [T, 4]    FP32 (nullable if !has_deferred_moe)
    const float*         gamma,           // [4*H]     FP32
    const uint8_t*       W_down_fp8,      // [256, 4*H] E4M3FN
    const float*         W_down_sc,       // [256]     FP32
    const __nv_bfloat16* W_inj,           // [4, 4*H]  BF16 (nullable -> !has_inj)
    float*               inv_rms_out,     // [T, 4]    FP32
    uint8_t*             M_fp8,           // [T, 256]  E4M3FN (quantized to [-3.5, +3.5])
    float*               M_sc,            // [T]       FP32
    float*               Inj_out,         // [T, 4]    FP32 (nullable -> !has_inj)
    void*                partial_scratch, // scratch >= (4 * T_sub * 256 * 2 + 4 * T_sub * 4 * 4 + T_sub * 4 + 1024) B (+ T_sub * H * 2 if precombine)
    uint32_t*            sk_done,         // [(T_sub+63)/64] (BM64) or [(T_sub+31)/32] (BM32) zero-init self-resetting
    int T, int H, int R = 256,
    cudaStream_t st = nullptr,
    float eps = 1e-6f,
    const __nv_bfloat16* mlp_x_in  = nullptr, // [T, H] BF16 for exact Qwen4 shared_expert_gate (nullable -> g_sh=1.0)
    const __nv_bfloat16* w_sh_gate = nullptr, // [H]    BF16 shared_expert_gate weight (nullable -> g_sh=1.0)
    int force_bm64     = -1,                  // -1: env default (`OPTC_FP8_HC_FUSED_BM64`), 0: BM32, 1: BM64
    int t_sub_override = 0,                   // <= 0 -> optc_fp8_hc_prefill_tsub()
    int force_l2pin    = -1,                  // -1: env (`OPTC_FP8_HC_H3_L2PIN`), 0: off, 1: precompute_gsh+L2Pin, 2: precombine+L2Pin
    int force_m3       = -1,                  // -1: env (`OPTC_FP8_HC_BM64_M3`), 0: legacy BM64 Base, 1: M3 mode 1, 2: M3 mode 2
    int force_r3       = -1,                  // -1: env (`OPTC_HC_PREFILL_R3`), 0: off, 1: R3 BM32 (T<=2048 or !MOE)
    int force_y3       = -1,                  // -1: env (`OPTC_HC_BM64_PREFILL_Y3`), 0: off, 1: Y3 BM32 LDG256, 2: Y3 BM64 LDG256
    const float* precomputed_gsh_in = nullptr // [T] FP32 optional router-fused g_sh (skips hc_precompute_shared_gate_kernel!)
) {
    if (T <= 0 || H <= 0 || R != 256) return;
    const bool do_wb          = do_writeback && (branch_out != nullptr) && (beta != nullptr);
    const bool do_moe         = has_deferred_moe && (moe_out != nullptr) && (moe_beta != nullptr);
    const bool do_inj         = (W_inj != nullptr) && (Inj_out != nullptr);
    const bool use_bm64       = (force_bm64 < 0) ? optc_fp8_hc_fused_bm64() : (force_bm64 != 0);
    const bool use_l2pin      = use_bm64 && ((force_l2pin < 0) ? optc_fp8_hc_h3_l2pin() : (force_l2pin > 0));
    const bool use_precombine = use_l2pin && ((force_l2pin < 0) ? optc_fp8_hc_h3_precombine() : (force_l2pin == 2));
    const int  m3_mode        = use_bm64 ? ((force_m3 < 0) ? optc_fp8_hc_bm64_m3_mode() : force_m3) : 0;
    const bool use_r3_pre     = (force_r3 < 0) ? optc_hc_prefill_r3() : (force_r3 != 0);
    const int  y3_mode        = (force_y3 < 0) ? optc_hc_bm64_prefill_y3_mode() : force_y3;
    const int H4 = 4 * H;
    int t_max = (t_sub_override > 0) ? ((t_sub_override + 63) & ~63) : optc_fp8_hc_prefill_tsub();
    if (t_max < 64) t_max = 64;
    const int t_cap = use_bm64 ? 4096 : 2048; // Guarantees blockIdx.x < 64 for sk_done[>=64]!
    if (t_max > t_cap) t_max = t_cap;

    auto align256 = [](uintptr_t p) -> uintptr_t { return (p + 255ULL) & ~255ULL; };

    for (int off = 0; off < T; off += t_max) {
        const int tc     = ((T - off) > t_max) ? t_max : (T - off);
        const int n_tblk = use_bm64 ? ((tc + 63) / 64) : ((tc + 31) / 32);

        uintptr_t cur = align256(reinterpret_cast<uintptr_t>(partial_scratch));
        __nv_bfloat16* part_bf16 = reinterpret_cast<__nv_bfloat16*>(cur);
        cur = align256(cur + static_cast<size_t>(4) * static_cast<size_t>(tc) * 256ULL * sizeof(__nv_bfloat16));
        float* inj_part = reinterpret_cast<float*>(cur);
        cur = align256(cur + static_cast<size_t>(4) * static_cast<size_t>(tc) * 4ULL * sizeof(float));
        float* gsh_buf = reinterpret_cast<float*>(cur);
        cur = align256(cur + static_cast<size_t>(tc) * sizeof(float));
        __nv_bfloat16* moe_comb_buf = reinterpret_cast<__nv_bfloat16*>(cur);

        __nv_bfloat16*       Xc   = X_hc4 + static_cast<size_t>(off) * H4;
        const __nv_bfloat16* brc  = do_wb  ? (branch_out + static_cast<size_t>(off) * H) : nullptr;
        const float*         betc = do_wb  ? (beta       + static_cast<size_t>(off) * 4) : nullptr;
        const __nv_bfloat16* moec = do_moe ? (moe_out    + static_cast<size_t>(off) * H) : nullptr;
        const __nv_bfloat16* shc  = (do_moe && shared_out != nullptr) ? (shared_out + static_cast<size_t>(off) * H) : nullptr;
        const float*         mbc  = do_moe ? (moe_beta   + static_cast<size_t>(off) * 4) : nullptr;
        const __nv_bfloat16* mxc  = (do_moe && mlp_x_in != nullptr) ? (mlp_x_in + static_cast<size_t>(off) * H) : nullptr;
        float*               irc  = inv_rms_out + static_cast<size_t>(off) * 4;
        uint8_t*             mfc  = M_fp8       + static_cast<size_t>(off) * 256ULL;
        float*               msc  = M_sc        + static_cast<size_t>(off);
        float*               ioc  = do_inj ? (Inj_out + static_cast<size_t>(off) * 4) : nullptr;

        const dim3 grid(n_tblk, 4);

        // Wave H3A Mode 2 (opt-in): 1-pass precombine `moe_comb = moe_out + g_sh * shared_out` (evict_first on all 3 inputs!)
        // followed by single-branch L2-pinned BM64 HC-Down reading only L2-hot `moe_comb`!
        if (use_precombine && do_moe && !do_wb && shc != nullptr && ((H & 7) == 0)) {
            hc_precombine_moe_shared_kernel<<<(tc + 3) / 4, 128, 0, st>>>(
                moec, shc, mxc, w_sh_gate, moe_comb_buf, tc, H);
            if (do_inj) {
                if (m3_mode == 2) {
                    hc_wb_down_inj_fp8_bm64_prefill_m3_kernel<true, false, true, true, 2><<<grid, 256, 0, st>>>(
                        Xc, moe_comb_buf, mbc, nullptr, nullptr, nullptr, nullptr, nullptr,
                        gamma, W_down_fp8, W_down_sc, W_inj,
                        part_bf16, inj_part, irc, mfc, msc, ioc, sk_done, tc, H, eps, nullptr);
                } else if (m3_mode == 1) {
                    hc_wb_down_inj_fp8_bm64_prefill_m3_kernel<true, false, true, true, 1><<<grid, 256, 0, st>>>(
                        Xc, moe_comb_buf, mbc, nullptr, nullptr, nullptr, nullptr, nullptr,
                        gamma, W_down_fp8, W_down_sc, W_inj,
                        part_bf16, inj_part, irc, mfc, msc, ioc, sk_done, tc, H, eps, nullptr);
                } else {
                    hc_wb_down_inj_fp8_bm64_prefill_kernel<true, false, true, true><<<grid, 256, 0, st>>>(
                        Xc, moe_comb_buf, mbc, nullptr, nullptr, nullptr, nullptr, nullptr,
                        gamma, W_down_fp8, W_down_sc, W_inj,
                        part_bf16, inj_part, irc, mfc, msc, ioc, sk_done, tc, H, eps, nullptr);
                }
            } else {
                if (m3_mode == 2) {
                    hc_wb_down_inj_fp8_bm64_prefill_m3_kernel<true, false, false, true, 2><<<grid, 256, 0, st>>>(
                        Xc, moe_comb_buf, mbc, nullptr, nullptr, nullptr, nullptr, nullptr,
                        gamma, W_down_fp8, W_down_sc, nullptr,
                        part_bf16, nullptr, irc, mfc, msc, ioc, sk_done, tc, H, eps, nullptr);
                } else if (m3_mode == 1) {
                    hc_wb_down_inj_fp8_bm64_prefill_m3_kernel<true, false, false, true, 1><<<grid, 256, 0, st>>>(
                        Xc, moe_comb_buf, mbc, nullptr, nullptr, nullptr, nullptr, nullptr,
                        gamma, W_down_fp8, W_down_sc, nullptr,
                        part_bf16, nullptr, irc, mfc, msc, ioc, sk_done, tc, H, eps, nullptr);
                } else {
                    hc_wb_down_inj_fp8_bm64_prefill_kernel<true, false, false, true><<<grid, 256, 0, st>>>(
                        Xc, moe_comb_buf, mbc, nullptr, nullptr, nullptr, nullptr, nullptr,
                        gamma, W_down_fp8, W_down_sc, nullptr,
                        part_bf16, nullptr, irc, mfc, msc, ioc, sk_done, tc, H, eps, nullptr);
                }
            }
        } else {
            // Wave H3A Mode 1 (default): 1-pass precomputed shared_expert_gate (skipped when A4 router already fused g_sh!)
            const float* pre_gsh = nullptr;
            if (use_l2pin && do_moe && shc != nullptr && precomputed_gsh_in != nullptr) {
                pre_gsh = precomputed_gsh_in + off;
            } else if (use_l2pin && do_moe && shc != nullptr && w_sh_gate != nullptr && mxc != nullptr && ((H & 7) == 0)) {
                hc_precompute_shared_gate_kernel<<<(tc + 3) / 4, 128, 0, st>>>(
                    mxc, w_sh_gate, gsh_buf, tc, H);
                pre_gsh = gsh_buf;
            }

            auto launch_k = [&]<bool WB_T, bool MOE_T, bool INJ_T>() {
                // Wave S3: Pre-MMA L1 prefetch BM=32 STREAM_MAJOR strictly beats baseline on Cold-L2
                // across T in {2048..16384} for non-MoE WB+Down+Inj (0B spills, X_diff=0, cos=1.0).
                const bool use_s3_wb = (!MOE_T) && use_r3_pre && use_bm64 && (m3_mode == 0)
                                    && (optc_hc_down_s3_mode() != 0) && (tc <= 4096);
                if (use_s3_wb) {
                    const dim3 grid_s3(4, (tc + 31) / 32);
                    if (tc <= 2048) {
                        if (use_l2pin) {
                            hc_wb_down_inj_fp8_s3_bm32_pf_kernel<WB_T, false, INJ_T, true, 1, 1, true><<<grid_s3, 256, 0, st>>>(
                                Xc, brc, betc, nullptr, nullptr, nullptr, nullptr, nullptr,
                                gamma, W_down_fp8, W_down_sc, INJ_T ? W_inj : nullptr,
                                part_bf16, INJ_T ? inj_part : nullptr,
                                irc, mfc, msc, ioc, sk_done, tc, H, eps, nullptr);
                        } else {
                            hc_wb_down_inj_fp8_s3_bm32_pf_kernel<WB_T, false, INJ_T, false, 1, 1, true><<<grid_s3, 256, 0, st>>>(
                                Xc, brc, betc, nullptr, nullptr, nullptr, nullptr, nullptr,
                                gamma, W_down_fp8, W_down_sc, INJ_T ? W_inj : nullptr,
                                part_bf16, INJ_T ? inj_part : nullptr,
                                irc, mfc, msc, ioc, sk_done, tc, H, eps, nullptr);
                        }
                    } else {
                        if (use_l2pin) {
                            hc_wb_down_inj_fp8_s3_bm32_pf_kernel<WB_T, false, INJ_T, true, 1, 2, true><<<grid_s3, 256, 0, st>>>(
                                Xc, brc, betc, nullptr, nullptr, nullptr, nullptr, nullptr,
                                gamma, W_down_fp8, W_down_sc, INJ_T ? W_inj : nullptr,
                                part_bf16, INJ_T ? inj_part : nullptr,
                                irc, mfc, msc, ioc, sk_done, tc, H, eps, nullptr);
                        } else {
                            hc_wb_down_inj_fp8_s3_bm32_pf_kernel<WB_T, false, INJ_T, false, 1, 2, true><<<grid_s3, 256, 0, st>>>(
                                Xc, brc, betc, nullptr, nullptr, nullptr, nullptr, nullptr,
                                gamma, W_down_fp8, W_down_sc, INJ_T ? W_inj : nullptr,
                                part_bf16, INJ_T ? inj_part : nullptr,
                                irc, mfc, msc, ioc, sk_done, tc, H, eps, nullptr);
                        }
                    }
                    return;
                }
                // Wave Y3: Blackwell sm_120a LDG.256(L1::no_allocate) + STG.256 k128 STREAM_MAJOR BM32
                //   Default mode=1 gated to tc <= 2048 (verified -5.0% Cold-L2 win @ T=2048 vs bm32_r3,
                //   0.0% neutral @ T=1024, leaving tc=4096 on HBM-saturated bm64_prefill_kernel); mode=2 forces tc <= 4096.
                const int y3_tc_cap = (y3_mode == 2) ? 4096 : 2048;
                const bool use_y3_hc = use_bm64 && (m3_mode == 0) && (y3_mode != 0)
                                    && ((H & 127) == 0) && (tc <= y3_tc_cap);
                if (use_y3_hc) {
                    const dim3 grid_y3_32(4, (tc + 31) / 32);
                    if (use_l2pin) {
                        hc_wb_down_inj_fp8_bm32_y3_kernel<WB_T, MOE_T, INJ_T, true><<<grid_y3_32, 256, 0, st>>>(
                            Xc, brc, betc, moec, shc, mbc, mxc, w_sh_gate,
                            gamma, W_down_fp8, W_down_sc, INJ_T ? W_inj : nullptr,
                            part_bf16, INJ_T ? inj_part : nullptr,
                            irc, mfc, msc, ioc, sk_done, tc, H, eps, pre_gsh);
                    } else {
                        hc_wb_down_inj_fp8_bm32_y3_kernel<WB_T, MOE_T, INJ_T, false><<<grid_y3_32, 256, 0, st>>>(
                            Xc, brc, betc, moec, shc, mbc, mxc, w_sh_gate,
                            gamma, W_down_fp8, W_down_sc, INJ_T ? W_inj : nullptr,
                            part_bf16, INJ_T ? inj_part : nullptr,
                            irc, mfc, msc, ioc, sk_done, tc, H, eps, nullptr);
                    }
                    return;
                }
                // Wave R3: 170-SM balanced BM=32 STREAM_MAJOR strictly wins -30.4% (WB) / -22.5% (MOE)
                // at tc<=2048 (256 CTAs vs BM64's 128 CTAs leaving 42 SMs idle, 0B spills).
                // For tc > 2048, BM64 is HBM-saturated and avoids BM32's 2.26-wave tail at T=3072.
                const bool use_bm32_r3 = use_r3_pre && use_bm64 && (m3_mode == 0) && (tc <= 2048);
                if (use_bm32_r3) {
                    const dim3 grid_r3(4, (tc + 31) / 32);
                    if (use_l2pin) {
                        hc_wb_down_inj_fp8_bm32_r3_kernel<WB_T, MOE_T, INJ_T, true, true><<<grid_r3, 256, 0, st>>>(
                            Xc, brc, betc, moec, shc, mbc, mxc, w_sh_gate,
                            gamma, W_down_fp8, W_down_sc, INJ_T ? W_inj : nullptr,
                            part_bf16, INJ_T ? inj_part : nullptr,
                            irc, mfc, msc, ioc, sk_done, tc, H, eps, pre_gsh);
                    } else {
                        hc_wb_down_inj_fp8_bm32_r3_kernel<WB_T, MOE_T, INJ_T, false, true><<<grid_r3, 256, 0, st>>>(
                            Xc, brc, betc, moec, shc, mbc, mxc, w_sh_gate,
                            gamma, W_down_fp8, W_down_sc, INJ_T ? W_inj : nullptr,
                            part_bf16, INJ_T ? inj_part : nullptr,
                            irc, mfc, msc, ioc, sk_done, tc, H, eps, nullptr);
                    }
                } else if (use_bm64 && use_l2pin) {
                    if (m3_mode == 2) {
                        hc_wb_down_inj_fp8_bm64_prefill_m3_kernel<WB_T, MOE_T, INJ_T, true, 2><<<grid, 256, 0, st>>>(
                            Xc, brc, betc, moec, shc, mbc, mxc, w_sh_gate,
                            gamma, W_down_fp8, W_down_sc, INJ_T ? W_inj : nullptr,
                            part_bf16, INJ_T ? inj_part : nullptr,
                            irc, mfc, msc, ioc, sk_done, tc, H, eps, pre_gsh);
                    } else if (m3_mode == 1) {
                        hc_wb_down_inj_fp8_bm64_prefill_m3_kernel<WB_T, MOE_T, INJ_T, true, 1><<<grid, 256, 0, st>>>(
                            Xc, brc, betc, moec, shc, mbc, mxc, w_sh_gate,
                            gamma, W_down_fp8, W_down_sc, INJ_T ? W_inj : nullptr,
                            part_bf16, INJ_T ? inj_part : nullptr,
                            irc, mfc, msc, ioc, sk_done, tc, H, eps, pre_gsh);
                    } else {
                        hc_wb_down_inj_fp8_bm64_prefill_kernel<WB_T, MOE_T, INJ_T, true><<<grid, 256, 0, st>>>(
                            Xc, brc, betc, moec, shc, mbc, mxc, w_sh_gate,
                            gamma, W_down_fp8, W_down_sc, INJ_T ? W_inj : nullptr,
                            part_bf16, INJ_T ? inj_part : nullptr,
                            irc, mfc, msc, ioc, sk_done, tc, H, eps, pre_gsh);
                    }
                } else if (use_bm64) {
                    if (m3_mode == 2) {
                        hc_wb_down_inj_fp8_bm64_prefill_m3_kernel<WB_T, MOE_T, INJ_T, false, 2><<<grid, 256, 0, st>>>(
                            Xc, brc, betc, moec, shc, mbc, mxc, w_sh_gate,
                            gamma, W_down_fp8, W_down_sc, INJ_T ? W_inj : nullptr,
                            part_bf16, INJ_T ? inj_part : nullptr,
                            irc, mfc, msc, ioc, sk_done, tc, H, eps, nullptr);
                    } else if (m3_mode == 1) {
                        hc_wb_down_inj_fp8_bm64_prefill_m3_kernel<WB_T, MOE_T, INJ_T, false, 1><<<grid, 256, 0, st>>>(
                            Xc, brc, betc, moec, shc, mbc, mxc, w_sh_gate,
                            gamma, W_down_fp8, W_down_sc, INJ_T ? W_inj : nullptr,
                            part_bf16, INJ_T ? inj_part : nullptr,
                            irc, mfc, msc, ioc, sk_done, tc, H, eps, nullptr);
                    } else {
                        hc_wb_down_inj_fp8_bm64_prefill_kernel<WB_T, MOE_T, INJ_T, false><<<grid, 256, 0, st>>>(
                            Xc, brc, betc, moec, shc, mbc, mxc, w_sh_gate,
                            gamma, W_down_fp8, W_down_sc, INJ_T ? W_inj : nullptr,
                            part_bf16, INJ_T ? inj_part : nullptr,
                            irc, mfc, msc, ioc, sk_done, tc, H, eps, nullptr);
                    }
                } else {
                    hc_wb_down_inj_fp8_prefill_kernel<WB_T, MOE_T, INJ_T><<<grid, 256, 0, st>>>(
                        Xc, brc, betc, moec, shc, mbc, mxc, w_sh_gate,
                        gamma, W_down_fp8, W_down_sc, INJ_T ? W_inj : nullptr,
                        part_bf16, INJ_T ? inj_part : nullptr,
                        irc, mfc, msc, ioc, sk_done, tc, H, eps);
                }
            };

            if (do_wb && !do_moe) {
                if (do_inj) launch_k.template operator()<true, false, true>();
                else        launch_k.template operator()<true, false, false>();
            } else if (!do_wb && do_moe) {
                if (do_inj) launch_k.template operator()<false, true, true>();
                else        launch_k.template operator()<false, true, false>();
            } else if (!do_wb && !do_moe) {
                if (do_inj) launch_k.template operator()<false, false, true>();
                else        launch_k.template operator()<false, false, false>();
            } else {
                if (do_inj) launch_k.template operator()<true, true, true>();
                else        launch_k.template operator()<true, true, false>();
            }
        }

        if (sk_done == nullptr) {
            hc_down_sk_reduce_fp8_only_kernel<<<(tc + 7) / 8, 256, 0, st>>>(
                part_bf16, mfc, msc, tc, 256, 4, 1.0f / 3.5f);
            if (do_inj) {
                hc_inj_sk4_reduce_kernel<<<(tc * 4 + 255) / 256, 256, 0, st>>>(inj_part, ioc, tc);
            }
        }
    }
}

// Wave K2: Exact Blackwell hardware FP4 (E2M1x2) quantizer (bit-exact match to `quant_e2m1x2_hw_nodeq` in `moe_nvfp4_tc_prefill.cuh`)
__device__ __forceinline__ uint32_t fp8_quant_e2m1_nib_sw(float v) {
    const uint32_t sign = signbit(v) ? 8u : 0u;
    const float av = fabsf(v);
    uint32_t mag;
    if (av <= 0.25f)      mag = 0u;
    else if (av < 0.75f)  mag = 1u;
    else if (av <= 1.25f) mag = 2u;
    else if (av < 1.75f)  mag = 3u;
    else if (av <= 2.50f) mag = 4u;
    else if (av < 3.50f)  mag = 5u;
    else if (av <= 5.00f) mag = 6u;
    else                  mag = 7u;
    return sign | mag;
}

__device__ __forceinline__ uint32_t fp8_quant_e2m1x2_hw_nodeq(float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    unsigned short packed_u16;
    asm("{ .reg .b8 __e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __e2m1_b, %2, %1;\n"
        "  mov.b16 %0, {__e2m1_b, 0};                  }\n"
        : "=h"(packed_u16)
        : "f"(v0), "f"(v1));
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    return fp8_quant_e2m1_nib_sw(v0) | (fp8_quant_e2m1_nib_sw(v1) << 4);
#endif
}

template <bool FAST_PREFILL = true, bool FP16_ACCUM = false, bool EMIT_FP8 = false, bool L2_PIN = false, bool EMIT_MXF4 = false>
__global__ __launch_bounds__(256, 2)
void hc_up_mix_fp8_2stage_znorm_kernel(
    const uint8_t*       __restrict__ M_fp8,       // [T_cur, R] E4M3FN
    const float*         __restrict__ M_sc,        // [T_cur] FP32
    const uint8_t*       __restrict__ W_up_fp8,    // [4H, R] E4M3FN
    const float*         __restrict__ W_up_sc,     // [4H] FP32
    const __nv_bfloat16* __restrict__ X,           // [T_cur, 4H] BF16 (L2-hot!)
    const float*         __restrict__ inv_rms,     // [T_cur, 4] FP32
    const float*         __restrict__ gamma,       // [4H] FP32
    __nv_bfloat16*       __restrict__ Y_out,       // [T_cur, H] BF16 (NO WHT-64!)
    int T_cur, int H, int R,
    uint8_t*             __restrict__ fp8_out     = nullptr, // [T_cur, H] E4M3FN (optional direct FP8 emit!)
    float*               __restrict__ fp8_sc_out  = nullptr, // [T_cur] FP32 (optional direct FP8 scale!)
    float                             fp8_act_max = 3.5f,    // max FP8 magnitude (e.g. 3.5f or 7.0f)
    uint32_t*            __restrict__ up_done     = nullptr, // [(T_cur+63)/64] zero-init self-resetting turnstile
    uint32_t*            __restrict__ mxf4_q4_out = nullptr, // [T_cur, H/8] packed E2M1 nibbles (optional inline MXF4!)
    uint8_t*             __restrict__ mxf4_s1_out = nullptr  // [T_cur, H/16] UE4M3 g16 scales (optional inline MXF4!)
) {
    const int i_base   = blockIdx.x * 64;
    const int tok_base = blockIdx.y * 64;
    if (i_base >= H || tok_base >= T_cur) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (2 T-halves x 4 streams)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wt   = warp >> 2;   // 0..1 -> 32 tokens
    const int s    = warp & 3;    // 0..3 -> stream
    const int g    = lane >> 2;
    const int t    = lane & 3;

    // 42.25 KB static SMEM -> 2 CTAs/SM on sm_120a!
    union alignas(16) ShMem {
        struct {
            uint8_t m[2][64][64];    //  8,192 B
            uint8_t w[2][4][64][64]; // 32,768 B
            float   msc[64];         //    256 B
        } k;
        __half        g_h[4][64][64];  // 32,768 B (sigmoid gates post-K-loop)
        __nv_bfloat16 y_q[8][2048];    // 32,768 B (post-Y_out direct FP8 emit staging, 0 extra SMEM!)
    };
    __shared__ alignas(16) ShMem sh;
    __shared__ alignas(16) float sh_ir[64][4]; // 1,024 B
    __shared__ int               sh_up_last;

    if (tid < 64) {
        const int tg = tok_base + tid;
        sh.k.msc[tid] = (tg < T_cur) ? __ldg(M_sc + tg) : 0.0f;
        if (tg < T_cur) {
            *reinterpret_cast<float4*>(&sh_ir[tid][0]) =
                *reinterpret_cast<const float4*>(inv_rms + static_cast<size_t>(tg) * 4);
        } else {
            *reinterpret_cast<float4*>(&sh_ir[tid][0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    float    d[FP16_ACCUM ? 1 : 4][FP16_ACCUM ? 1 : 4][4];
    uint32_t dh[FP16_ACCUM ? 4 : 1][FP16_ACCUM ? 4 : 1][2];
    if constexpr (FP16_ACCUM) {
        #pragma unroll
        for (int cn = 0; cn < 4; ++cn) {
            #pragma unroll
            for (int qt = 0; qt < 4; ++qt) {
                dh[cn][qt][0] = dh[cn][qt][1] = 0u;
            }
        }
    } else {
        #pragma unroll
        for (int cn = 0; cn < 4; ++cn) {
            #pragma unroll
            for (int qt = 0; qt < 4; ++qt) {
                d[cn][qt][0] = d[cn][qt][1] = d[cn][qt][2] = d[cn][qt][3] = 0.0f;
            }
        }
    }

    const int w_r       = tid >> 2;
    const int w_c16     = tid & 3;
    const int sc16_w    = w_c16 ^ ((w_r >> 1) & 3);
    const int tg_m      = tok_base + w_r;
    const int tg_m_safe = (tg_m < T_cur) ? tg_m : (T_cur - 1);
    const int sb_m      = (tg_m < T_cur) ? 16 : 0;

    auto issue_stage = [&](int stage, int k0) {
        fp8_cp_async_cg_16_pred(
            &sh.k.m[stage][w_r][sc16_w << 4],
            M_fp8 + static_cast<size_t>(tg_m_safe) * R + k0 + (w_c16 << 4),
            sb_m);
        #pragma unroll
        for (int st_i = 0; st_i < 4; ++st_i) {
            if constexpr (FAST_PREFILL && !L2_PIN) {
                fp8_cp_async_cg_16(
                    &sh.k.w[stage][st_i][w_r][sc16_w << 4],
                    W_up_fp8 + static_cast<size_t>(st_i * H + i_base + w_r) * R + k0 + (w_c16 << 4));
            } else {
                fp8_cp_async_cg_16_l2_256b(
                    &sh.k.w[stage][st_i][w_r][sc16_w << 4],
                    W_up_fp8 + static_cast<size_t>(st_i * H + i_base + w_r) * R + k0 + (w_c16 << 4));
            }
        }
        fp8_cp_async_commit();
    };

    const int n_steps = R >> 6;
    issue_stage(0, 0);
    fp8_cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            issue_stage(nxt, (step + 1) << 6);
        }

        #pragma unroll
        for (int k32 = 0; k32 < 2; ++k32) {
            const int c16_a = (k32 << 1) + (lane >> 4);
            const int c16_b = (k32 << 1) + ((lane >> 3) & 1);
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (int qt = 0; qt < 4; ++qt) {
                const int mr = wt * 32 + qt * 8 + (lane & 7);
                const uint32_t am = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.m[cur][mr][(c16_b ^ ((mr >> 1) & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0[qt]), "=r"(b1[qt]) : "r"(am));
            }
            #pragma unroll
            for (int cn = 0; cn < 4; ++cn) {
                const int wr = cn * 16 + (lane & 15);
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.w[cur][s][wr][(c16_a ^ ((wr >> 1) & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                #pragma unroll
                for (int qt = 0; qt < 4; ++qt) {
                    if constexpr (FP16_ACCUM) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                            "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                            : "+r"(dh[cn][qt][0]), "+r"(dh[cn][qt][1])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[qt]), "r"(b1[qt]));
                    } else {
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(d[cn][qt][0]), "+f"(d[cn][qt][1]), "+f"(d[cn][qt][2]), "+f"(d[cn][qt][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[qt]), "r"(b1[qt]));
                    }
                }
            }
        }

        if (step + 1 < n_steps) {
            fp8_cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Load M_sc into registers BEFORE __syncthreads() overwrites union sh.k with sh.g_h!
    float msc0[4], msc1[4];
    #pragma unroll
    for (int qt = 0; qt < 4; ++qt) {
        const int lt = wt * 32 + qt * 8 + t * 2;
        if constexpr (FAST_PREFILL) {
            msc0[qt] = sh.k.msc[lt + 0] * 0.5f;
            msc1[qt] = sh.k.msc[lt + 1] * 0.5f;
        } else {
            msc0[qt] = sh.k.msc[lt + 0];
            msc1[qt] = sh.k.msc[lt + 1];
        }
    }
    __syncthreads();

    #pragma unroll
    for (int cn = 0; cn < 4; ++cn) {
        const int c0    = cn * 16 + g;
        const int c1    = c0 + 8;
        const float ws0 = __ldg(W_up_sc + s * H + i_base + c0);
        const float ws1 = __ldg(W_up_sc + s * H + i_base + c1);
        #pragma unroll
        for (int qt = 0; qt < 4; ++qt) {
            const int lt = wt * 32 + qt * 8 + t * 2;
            float v0, v1, v2, v3;
            if constexpr (FP16_ACCUM) {
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dh[cn][qt][0]));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dh[cn][qt][1]));
                v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
            } else {
                v0 = d[cn][qt][0]; v1 = d[cn][qt][1]; v2 = d[cn][qt][2]; v3 = d[cn][qt][3];
            }
            if constexpr (FAST_PREFILL) {
                // Blackwell fast hardware tanh.approx.f16x2 sigmoid (4x fewer SFU ops!)
                const __half2 s01 = fp8_fast_sigmoid_f16x2_from_halfx(
                    v0 * ws0 * msc0[qt], v1 * ws0 * msc1[qt]);
                const __half2 s23 = fp8_fast_sigmoid_f16x2_from_halfx(
                    v2 * ws1 * msc0[qt], v3 * ws1 * msc1[qt]);
                sh.g_h[s][lt + 0][c0] = __low2half(s01);
                sh.g_h[s][lt + 1][c0] = __high2half(s01);
                sh.g_h[s][lt + 0][c1] = __low2half(s23);
                sh.g_h[s][lt + 1][c1] = __high2half(s23);
            } else {
                sh.g_h[s][lt + 0][c0] = __float2half(1.0f / (1.0f + __expf(-(v0 * ws0 * msc0[qt]))));
                sh.g_h[s][lt + 1][c0] = __float2half(1.0f / (1.0f + __expf(-(v1 * ws0 * msc1[qt]))));
                sh.g_h[s][lt + 0][c1] = __float2half(1.0f / (1.0f + __expf(-(v2 * ws1 * msc0[qt]))));
                sh.g_h[s][lt + 1][c1] = __float2half(1.0f / (1.0f + __expf(-(v3 * ws1 * msc1[qt]))));
            }
        }
    }
    __syncthreads();

    const int H4 = 4 * H;
    if constexpr (FAST_PREFILL) {
        // 0-bank-conflict 1-token-per-warp coalesced zero-X_norm stream mix -> Y_out[T_cur, H] BF16
        // Cuts gamma regs from 32 -> 8, folds exact 0.25f (2^-2) scale into gm[], and eliminates 4-way SMEM bank conflicts!
        const int ch_l = lane * 2;
        float2 gm[4];
        #pragma unroll
        for (int st_i = 0; st_i < 4; ++st_i) {
            const float2 g_raw = __ldg(reinterpret_cast<const float2*>(
                gamma + static_cast<size_t>(st_i) * H + i_base + ch_l));
            gm[st_i].x = g_raw.x * 0.25f;
            gm[st_i].y = g_raw.y * 0.25f;
        }

        const uint64_t l2_keep = L2_PIN ? fp8_l2_evict_last_policy() : 0ULL;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int tk_loc = warp * 8 + j;
            const int tg     = tok_base + tk_loc;
            if (tg < T_cur) {
                float a = 0.0f, b = 0.0f;
                const size_t xrow = static_cast<size_t>(tg) * H4 + i_base + ch_l;
                if constexpr (L2_PIN) {
                    // Wave H3A: Issue all 4 stream loads upfront (4x MLP hiding L2 latency) with `L2::evict_last`
                    // so `Y_out` writes never evict unread slices of `X_hc4` from L2!
                    const uint32_t xr0 = fp8_ldg_l2_hint_u32(X + xrow + static_cast<size_t>(0) * H, l2_keep);
                    const uint32_t xr1 = fp8_ldg_l2_hint_u32(X + xrow + static_cast<size_t>(1) * H, l2_keep);
                    const uint32_t xr2 = fp8_ldg_l2_hint_u32(X + xrow + static_cast<size_t>(2) * H, l2_keep);
                    const uint32_t xr3 = fp8_ldg_l2_hint_u32(X + xrow + static_cast<size_t>(3) * H, l2_keep);
                    const uint32_t xarr[4] = {xr0, xr1, xr2, xr3};
                    #pragma unroll
                    for (int st_i = 0; st_i < 4; ++st_i) {
                        const __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(&xarr[st_i]);
                        const __half2 gv = *reinterpret_cast<const __half2*>(&sh.g_h[st_i][tk_loc][ch_l]);
                        const float2 xf  = __bfloat1622float2(xv);
                        const float2 gf  = __half22float2(gv);
                        const float  ir  = sh_ir[tk_loc][st_i];
                        a = fmaf(xf.x * ir * gm[st_i].x, gf.x, a);
                        b = fmaf(xf.y * ir * gm[st_i].y, gf.y, b);
                    }
                } else {
                    #pragma unroll
                    for (int st_i = 0; st_i < 4; ++st_i) {
                        const __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(
                            X + xrow + static_cast<size_t>(st_i) * H);
                        const __half2 gv = *reinterpret_cast<const __half2*>(&sh.g_h[st_i][tk_loc][ch_l]);
                        const float2 xf  = __bfloat1622float2(xv);
                        const float2 gf  = __half22float2(gv);
                        const float  ir  = sh_ir[tk_loc][st_i];
                        a = fmaf(xf.x * ir * gm[st_i].x, gf.x, a);
                        b = fmaf(xf.y * ir * gm[st_i].y, gf.y, b);
                    }
                }
                const __nv_bfloat162 y_bf16 = __floats2bfloat162_rn(a, b);
                *reinterpret_cast<__nv_bfloat162*>(Y_out + static_cast<size_t>(tg) * H + i_base + ch_l) = y_bf16;
                if constexpr (EMIT_MXF4) {
                    if (mxf4_q4_out != nullptr && mxf4_s1_out != nullptr) {
                        // Wave K2: Exact 0-byte-diff inline 1-Term MXF4 (E2M1 + UE4M3 g16) emission!
                        // All 32 lanes in this warp share token `tg` (warp-uniform): 8 lanes = 16 consecutive cols = 1 g16 group!
                        const float2 yf = __bfloat1622float2(y_bf16);
                        float ax = fmaxf(fabsf(yf.x), fabsf(yf.y));
                        ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 4, 8));
                        ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 8));
                        ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 8));

                        const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
                        const __nv_fp8_e4m3 fp8(sc_raw);
                        const float inv_sc = (ax > 0.0f) ? (1.0f / static_cast<float>(fp8)) : 0.0f;

                        const uint32_t byte0 = fp8_quant_e2m1x2_hw_nodeq(yf.x * inv_sc, yf.y * inv_sc);
                        uint32_t pack32 = byte0 << ((lane & 3) * 8);
                        pack32 |= __shfl_xor_sync(0xffffffffu, pack32, 1, 4);
                        pack32 |= __shfl_xor_sync(0xffffffffu, pack32, 2, 4);

                        if ((lane & 3) == 0) {
                            mxf4_q4_out[static_cast<size_t>(tg) * (H >> 3) + (i_base >> 3) + (lane >> 2)] = pack32;
                        }
                        const uint32_t s_byte = (ax > 0.0f) ? static_cast<uint32_t>(fp8.__x) : 0u;
                        const uint32_t s_g1   = __shfl_sync(0xffffffffu, s_byte, 8);
                        const uint32_t s_g2   = __shfl_sync(0xffffffffu, s_byte, 16);
                        const uint32_t s_g3   = __shfl_sync(0xffffffffu, s_byte, 24);
                        if (lane == 0) {
                            *reinterpret_cast<uint32_t*>(
                                mxf4_s1_out + static_cast<size_t>(tg) * (H >> 4) + (i_base >> 4)) =
                                s_byte | (s_g1 << 8) | (s_g2 << 16) | (s_g3 << 24);
                        }
                    }
                }
            }
        }
    } else {
        // Original 4-tokens-per-warp epilogue preserved for OPTC_FP8_HC_PREFILL_FAST=0 A/B
        const int lr0 = tid >> 3;        // 0..31
        const int ec  = (tid & 7) * 8;   // 0, 8, ..., 56

        float4 gam_lo[4], gam_hi[4];
        #pragma unroll
        for (int st_i = 0; st_i < 4; ++st_i) {
            const float* gp = gamma + static_cast<size_t>(st_i) * H + i_base + ec;
            gam_lo[st_i] = __ldg(reinterpret_cast<const float4*>(gp));
            gam_hi[st_i] = __ldg(reinterpret_cast<const float4*>(gp + 4));
        }

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int lr = lr0 + p * 32;
            const int tg = tok_base + lr;
            if (tg >= T_cur) continue;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int st_i = 0; st_i < 4; ++st_i) {
                const float ir = sh_ir[lr][st_i];
                const uint4 xraw = *reinterpret_cast<const uint4*>(
                    X + static_cast<size_t>(tg) * H4 + static_cast<size_t>(st_i) * H + i_base + ec);
                const uint4 graw = *reinterpret_cast<const uint4*>(&sh.g_h[st_i][lr][ec]);
                const __nv_bfloat162* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                const __half2*        gv = reinterpret_cast<const __half2*>(&graw);

                const float2 xf0 = __bfloat1622float2(xv[0]), xf1 = __bfloat1622float2(xv[1]);
                const float2 xf2 = __bfloat1622float2(xv[2]), xf3 = __bfloat1622float2(xv[3]);
                const float2 gf0 = __half22float2(gv[0]),     gf1 = __half22float2(gv[1]);
                const float2 gf2 = __half22float2(gv[2]),     gf3 = __half22float2(gv[3]);

                acc[0] = fmaf(xf0.x * ir * gam_lo[st_i].x, gf0.x, acc[0]);
                acc[1] = fmaf(xf0.y * ir * gam_lo[st_i].y, gf0.y, acc[1]);
                acc[2] = fmaf(xf1.x * ir * gam_lo[st_i].z, gf1.x, acc[2]);
                acc[3] = fmaf(xf1.y * ir * gam_lo[st_i].w, gf1.y, acc[3]);
                acc[4] = fmaf(xf2.x * ir * gam_hi[st_i].x, gf2.x, acc[4]);
                acc[5] = fmaf(xf2.y * ir * gam_hi[st_i].y, gf2.y, acc[5]);
                acc[6] = fmaf(xf3.x * ir * gam_hi[st_i].z, gf3.x, acc[6]);
                acc[7] = fmaf(xf3.y * ir * gam_hi[st_i].w, gf3.y, acc[7]);
            }
            uint4 out;
            __nv_bfloat162* ov = reinterpret_cast<__nv_bfloat162*>(&out);
            ov[0] = __floats2bfloat162_rn(acc[0] * 0.25f, acc[1] * 0.25f);
            ov[1] = __floats2bfloat162_rn(acc[2] * 0.25f, acc[3] * 0.25f);
            ov[2] = __floats2bfloat162_rn(acc[4] * 0.25f, acc[5] * 0.25f);
            ov[3] = __floats2bfloat162_rn(acc[6] * 0.25f, acc[7] * 0.25f);
            *reinterpret_cast<uint4*>(Y_out + static_cast<size_t>(tg) * H + i_base + ec) = out;
            if constexpr (EMIT_MXF4) {
                if (mxf4_q4_out != nullptr && mxf4_s1_out != nullptr) {
                    const unsigned act = __activemask();
                    const float2 f0 = __bfloat1622float2(ov[0]);
                    const float2 f1 = __bfloat1622float2(ov[1]);
                    const float2 f2 = __bfloat1622float2(ov[2]);
                    const float2 f3 = __bfloat1622float2(ov[3]);
                    float ax = fmaxf(
                        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                    ax = fmaxf(ax, __shfl_xor_sync(act, ax, 1, 2));

                    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
                    const __nv_fp8_e4m3 fp8(sc_raw);
                    const float inv_sc = (ax > 0.0f) ? (1.0f / static_cast<float>(fp8)) : 0.0f;

                    const uint32_t b0 = fp8_quant_e2m1x2_hw_nodeq(f0.x * inv_sc, f0.y * inv_sc);
                    const uint32_t b1 = fp8_quant_e2m1x2_hw_nodeq(f1.x * inv_sc, f1.y * inv_sc);
                    const uint32_t b2 = fp8_quant_e2m1x2_hw_nodeq(f2.x * inv_sc, f2.y * inv_sc);
                    const uint32_t b3 = fp8_quant_e2m1x2_hw_nodeq(f3.x * inv_sc, f3.y * inv_sc);
                    mxf4_q4_out[static_cast<size_t>(tg) * (H >> 3) + ((i_base + ec) >> 3)] =
                        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                    if ((tid & 1) == 0) {
                        mxf4_s1_out[static_cast<size_t>(tg) * (H >> 4) + ((i_base + ec) >> 4)] =
                            (ax > 0.0f) ? fp8.__x : static_cast<uint8_t>(0);
                    }
                }
            }
        }
    }

    // Wave H1 Item #5d: Optional direct per-token FP8 emit via self-resetting turnstile across blockIdx.x!
    // 0-ULP bit-exact with `hc_up` + `fp8_quantize_bf16_pertok_kernel`, 0 extra SMEM, 0 extra kernel launch!
    if constexpr (EMIT_FP8) {
        if (fp8_out != nullptr && fp8_sc_out != nullptr && up_done != nullptr) {
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const uint32_t prev = atomicAdd(&up_done[blockIdx.y], 1u);
                sh_up_last = (prev + 1u == gridDim.x) ? 1 : 0;
                if (sh_up_last) up_done[blockIdx.y] = 0u;
            }
            __syncthreads();
            if (!sh_up_last) return;

            const float inv_act_max = (fp8_act_max > 0.0f) ? (1.0f / fp8_act_max) : (1.0f / 3.5f);
            if (H <= 2048) {
                #pragma unroll 1
                for (int j = 0; j < 8; ++j) {
                    const int tg = tok_base + warp * 8 + j;
                    if (tg >= T_cur) continue;
                    const __nv_bfloat16* y_row = Y_out   + static_cast<size_t>(tg) * H;
                    uint8_t*             q_row = fp8_out + static_cast<size_t>(tg) * H;
                    float amax = 0.0f;
                    for (int c = lane * 8; c < H; c += 256) {
                        const uint4 raw = __ldcg(reinterpret_cast<const uint4*>(y_row + c));
                        *reinterpret_cast<uint4*>(&sh.y_q[warp][c]) = raw;
                        const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float2 f = __bfloat1622float2(bv[q]);
                            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                        }
                    }
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    const float sc     = fmaxf(amax * inv_act_max, 1e-12f);
                    const float inv_sc = 1.0f / sc;
                    if (lane == 0) fp8_sc_out[tg] = sc;
                    for (int c = lane * 8; c < H; c += 256) {
                        const uint4 raw = *reinterpret_cast<const uint4*>(&sh.y_q[warp][c]);
                        const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
                        const float2 f0 = __bfloat1622float2(bv[0]);
                        const float2 f1 = __bfloat1622float2(bv[1]);
                        const float2 f2 = __bfloat1622float2(bv[2]);
                        const float2 f3 = __bfloat1622float2(bv[3]);
                        uint2 out;
                        out.x = fp8_f32x4_to_e4m3x4_u32(f0.x * inv_sc, f0.y * inv_sc, f1.x * inv_sc, f1.y * inv_sc);
                        out.y = fp8_f32x4_to_e4m3x4_u32(f2.x * inv_sc, f2.y * inv_sc, f3.x * inv_sc, f3.y * inv_sc);
                        *reinterpret_cast<uint2*>(q_row + c) = out;
                    }
                }
            } else {
                #pragma unroll 1
                for (int j = 0; j < 8; ++j) {
                    const int tg = tok_base + warp * 8 + j;
                    if (tg >= T_cur) continue;
                    const __nv_bfloat16* y_row = Y_out   + static_cast<size_t>(tg) * H;
                    uint8_t*             q_row = fp8_out + static_cast<size_t>(tg) * H;
                    float amax = 0.0f;
                    for (int c = lane * 8; c < H; c += 256) {
                        const uint4 raw = __ldcg(reinterpret_cast<const uint4*>(y_row + c));
                        const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float2 f = __bfloat1622float2(bv[q]);
                            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                        }
                    }
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    const float sc     = fmaxf(amax * inv_act_max, 1e-12f);
                    const float inv_sc = 1.0f / sc;
                    if (lane == 0) fp8_sc_out[tg] = sc;
                    for (int c = lane * 8; c < H; c += 256) {
                        const uint4 raw = __ldcg(reinterpret_cast<const uint4*>(y_row + c));
                        const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
                        const float2 f0 = __bfloat1622float2(bv[0]);
                        const float2 f1 = __bfloat1622float2(bv[1]);
                        const float2 f2 = __bfloat1622float2(bv[2]);
                        const float2 f3 = __bfloat1622float2(bv[3]);
                        uint2 out;
                        out.x = fp8_f32x4_to_e4m3x4_u32(f0.x * inv_sc, f0.y * inv_sc, f1.x * inv_sc, f1.y * inv_sc);
                        out.y = fp8_f32x4_to_e4m3x4_u32(f2.x * inv_sc, f2.y * inv_sc, f3.x * inv_sc, f3.y * inv_sc);
                        *reinterpret_cast<uint2*>(q_row + c) = out;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3C-4r3) Wave R3: High-Bandwidth FP8 HC-Up Prefill Kernel (`OPTC_HC_PREFILL_R3`)
//   - `hc_up_mix_fp8_r3_bm64_kernel<L2_PIN, EMIT_MXF4>`:
//       * XOR-swizzled `sh.g_h[4][64][64]` (`c ^ ((lt & 7) << 3)` -> cuts STS.16 bank conflicts 8-way -> 2-way
//         and gives 0-conflict `uint4` LDS.128 reads!)
//       * Upfront 4-stream `uint4` (128-bit) loads of `X` + `uint4` store of `Y_out` (4x fewer load/store insts!)
//       * 1-shuffle inline `EMIT_MXF4` (8x fewer warp shuffles vs baseline 1-tok/warp!)
// ============================================================================
template <bool L2_PIN = true, bool EMIT_MXF4 = false>
__global__ __launch_bounds__(256, 2)
void hc_up_mix_fp8_r3_bm64_kernel(
    const uint8_t*       __restrict__ M_fp8,
    const float*         __restrict__ M_sc,
    const uint8_t*       __restrict__ W_up_fp8,
    const float*         __restrict__ W_up_sc,
    const __nv_bfloat16* __restrict__ X,
    const float*         __restrict__ inv_rms,
    const float*         __restrict__ gamma,
    __nv_bfloat16*       __restrict__ Y_out,
    int T_cur, int H, int R,
    uint32_t*            __restrict__ mxf4_q4_out = nullptr,
    uint8_t*             __restrict__ mxf4_s1_out = nullptr
) {
    const int i_base   = blockIdx.x * 64;
    const int tok_base = blockIdx.y * 64;
    if (i_base >= H || tok_base >= T_cur) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wt   = warp >> 2; // 0..1 -> 32 tokens
    const int s    = warp & 3;  // 0..3 -> stream
    const int g    = lane >> 2;
    const int t    = lane & 3;

    union alignas(16) ShMem {
        struct {
            uint8_t m[2][64][64];    //  8,192 B
            uint8_t w[2][4][64][64]; // 32,768 B
            float   msc[64];         //    256 B
        } k;
        __half g_h[4][64][64];       // 32,768 B (XOR-swizzled!)
    };
    __shared__ alignas(16) ShMem sh;
    __shared__ alignas(16) float sh_ir[64][4]; // 1,024 B

    if (tid < 64) {
        const int tg = tok_base + tid;
        sh.k.msc[tid] = (tg < T_cur) ? (__ldg(M_sc + tg) * 0.5f) : 0.0f;
        *reinterpret_cast<float4*>(&sh_ir[tid][0]) = (tg < T_cur)
            ? *reinterpret_cast<const float4*>(inv_rms + static_cast<size_t>(tg) * 4)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    uint32_t dh[4][4][2];
    #pragma unroll
    for (int cn = 0; cn < 4; ++cn) {
        #pragma unroll
        for (int qt = 0; qt < 4; ++qt) dh[cn][qt][0] = dh[cn][qt][1] = 0u;
    }

    const int w_r       = tid >> 2;
    const int w_c16     = tid & 3;
    const int sc16_w    = w_c16 ^ ((w_r >> 1) & 3);
    const int tg_m      = tok_base + w_r;
    const int tg_m_safe = (tg_m < T_cur) ? tg_m : (T_cur - 1);
    const int sb_m      = (tg_m < T_cur) ? 16 : 0;

    auto issue_stage = [&](int stage, int k0) {
        fp8_cp_async_cg_16_l2_256b_pred(
            &sh.k.m[stage][w_r][sc16_w << 4],
            M_fp8 + static_cast<size_t>(tg_m_safe) * R + k0 + (w_c16 << 4),
            sb_m);
        #pragma unroll
        for (int st_i = 0; st_i < 4; ++st_i) {
            fp8_cp_async_cg_16_l2_256b(
                &sh.k.w[stage][st_i][w_r][sc16_w << 4],
                W_up_fp8 + static_cast<size_t>(st_i * H + i_base + w_r) * R + k0 + (w_c16 << 4));
        }
        fp8_cp_async_commit();
    };

    const int n_steps = R >> 6;
    issue_stage(0, 0);
    fp8_cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) issue_stage(nxt, (step + 1) << 6);

        #pragma unroll
        for (int k32 = 0; k32 < 2; ++k32) {
            const int c16_a = (k32 << 1) + (lane >> 4);
            const int c16_b = (k32 << 1) + ((lane >> 3) & 1);
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (int qt = 0; qt < 4; ++qt) {
                const int mr = wt * 32 + qt * 8 + (lane & 7);
                const uint32_t am = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.m[cur][mr][(c16_b ^ ((mr >> 1) & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0[qt]), "=r"(b1[qt]) : "r"(am));
            }
            #pragma unroll
            for (int cn = 0; cn < 4; ++cn) {
                const int wr = cn * 16 + (lane & 15);
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.w[cur][s][wr][(c16_a ^ ((wr >> 1) & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                #pragma unroll
                for (int qt = 0; qt < 4; ++qt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                        : "+r"(dh[cn][qt][0]), "+r"(dh[cn][qt][1])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[qt]), "r"(b1[qt]));
                }
            }
        }
        if (step + 1 < n_steps) {
            fp8_cp_async_wait<0>();
            __syncthreads();
        }
    }

    float msc0[4], msc1[4];
    #pragma unroll
    for (int qt = 0; qt < 4; ++qt) {
        const int lt = wt * 32 + qt * 8 + t * 2;
        msc0[qt] = sh.k.msc[lt + 0];
        msc1[qt] = sh.k.msc[lt + 1];
    }
    __syncthreads();

    // XOR-swizzled sh.g_h store: col_swz = col ^ ((lt & 7) << 3)
    #pragma unroll
    for (int cn = 0; cn < 4; ++cn) {
        const int c0    = cn * 16 + g;
        const int c1    = c0 + 8;
        const float ws0 = __ldg(W_up_sc + s * H + i_base + c0);
        const float ws1 = __ldg(W_up_sc + s * H + i_base + c1);
        #pragma unroll
        for (int qt = 0; qt < 4; ++qt) {
            const int lt0 = wt * 32 + qt * 8 + t * 2;
            const int lt1 = lt0 + 1;
            const int sw0 = (lt0 & 7) << 3;
            const int sw1 = (lt1 & 7) << 3;
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dh[cn][qt][0]));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dh[cn][qt][1]));
            const __half2 s01 = fp8_fast_sigmoid_f16x2_from_halfx(f01.x * ws0 * msc0[qt], f01.y * ws0 * msc1[qt]);
            const __half2 s23 = fp8_fast_sigmoid_f16x2_from_halfx(f23.x * ws1 * msc0[qt], f23.y * ws1 * msc1[qt]);
            sh.g_h[s][lt0][c0 ^ sw0] = __low2half(s01);
            sh.g_h[s][lt1][c0 ^ sw1] = __high2half(s01);
            sh.g_h[s][lt0][c1 ^ sw0] = __low2half(s23);
            sh.g_h[s][lt1][c1 ^ sw1] = __high2half(s23);
        }
    }
    __syncthreads();

    // Vectorized uint4 (128-bit) 4-stream upfront X load + uint4 Y_out store + 1-shuffle MXF4 emit!
    const int H4  = 4 * H;
    const int lr0 = tid >> 3;        // 0..31 (2 passes -> 64 tokens)
    const int ec  = (tid & 7) * 8;   // 0, 8, ..., 56 (8 threads = 64 cols = 128B coalesced!)

    float4 gam_lo[4], gam_hi[4];
    #pragma unroll
    for (int st_i = 0; st_i < 4; ++st_i) {
        const float* gp = gamma + static_cast<size_t>(st_i) * H + i_base + ec;
        const float4 gl = __ldg(reinterpret_cast<const float4*>(gp));
        const float4 gh = __ldg(reinterpret_cast<const float4*>(gp + 4));
        gam_lo[st_i] = make_float4(gl.x * 0.25f, gl.y * 0.25f, gl.z * 0.25f, gl.w * 0.25f);
        gam_hi[st_i] = make_float4(gh.x * 0.25f, gh.y * 0.25f, gh.z * 0.25f, gh.w * 0.25f);
    }

    const uint64_t l2_keep = L2_PIN ? fp8_l2_evict_last_policy() : 0ULL;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = lr0 + p * 32;
        const int tg = tok_base + lr;
        if (tg >= T_cur) continue;

        const size_t xrow = static_cast<size_t>(tg) * H4 + i_base + ec;
        // Issue ALL 4 streams' 128-bit X loads upfront (4x MLP, 4x fewer insts than uint32_t!)
        uint4 xarr[4];
        if constexpr (L2_PIN) {
            xarr[0] = fp8_ld_global_l2_hint_u4(X + xrow + static_cast<size_t>(0) * H, l2_keep);
            xarr[1] = fp8_ld_global_l2_hint_u4(X + xrow + static_cast<size_t>(1) * H, l2_keep);
            xarr[2] = fp8_ld_global_l2_hint_u4(X + xrow + static_cast<size_t>(2) * H, l2_keep);
            xarr[3] = fp8_ld_global_l2_hint_u4(X + xrow + static_cast<size_t>(3) * H, l2_keep);
        } else {
            xarr[0] = fp8_ldg_l2_256b_u4(X + xrow + static_cast<size_t>(0) * H);
            xarr[1] = fp8_ldg_l2_256b_u4(X + xrow + static_cast<size_t>(1) * H);
            xarr[2] = fp8_ldg_l2_256b_u4(X + xrow + static_cast<size_t>(2) * H);
            xarr[3] = fp8_ldg_l2_256b_u4(X + xrow + static_cast<size_t>(3) * H);
        }

        const int ec_swz = ec ^ ((lr & 7) << 3);
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int st_i = 0; st_i < 4; ++st_i) {
            const float ir = sh_ir[lr][st_i];
            const uint4 graw = *reinterpret_cast<const uint4*>(&sh.g_h[st_i][lr][ec_swz]);
            const __nv_bfloat162* xv = reinterpret_cast<const __nv_bfloat162*>(&xarr[st_i]);
            const __half2*        gv = reinterpret_cast<const __half2*>(&graw);

            const float2 xf0 = __bfloat1622float2(xv[0]), xf1 = __bfloat1622float2(xv[1]);
            const float2 xf2 = __bfloat1622float2(xv[2]), xf3 = __bfloat1622float2(xv[3]);
            const float2 gf0 = __half22float2(gv[0]),     gf1 = __half22float2(gv[1]);
            const float2 gf2 = __half22float2(gv[2]),     gf3 = __half22float2(gv[3]);

            acc[0] = fmaf(xf0.x * ir * gam_lo[st_i].x, gf0.x, acc[0]);
            acc[1] = fmaf(xf0.y * ir * gam_lo[st_i].y, gf0.y, acc[1]);
            acc[2] = fmaf(xf1.x * ir * gam_lo[st_i].z, gf1.x, acc[2]);
            acc[3] = fmaf(xf1.y * ir * gam_lo[st_i].w, gf1.y, acc[3]);
            acc[4] = fmaf(xf2.x * ir * gam_hi[st_i].x, gf2.x, acc[4]);
            acc[5] = fmaf(xf2.y * ir * gam_hi[st_i].y, gf2.y, acc[5]);
            acc[6] = fmaf(xf3.x * ir * gam_hi[st_i].z, gf3.x, acc[6]);
            acc[7] = fmaf(xf3.y * ir * gam_hi[st_i].w, gf3.y, acc[7]);
        }

        uint4 out;
        __nv_bfloat162* ov = reinterpret_cast<__nv_bfloat162*>(&out);
        ov[0] = __floats2bfloat162_rn(acc[0], acc[1]);
        ov[1] = __floats2bfloat162_rn(acc[2], acc[3]);
        ov[2] = __floats2bfloat162_rn(acc[4], acc[5]);
        ov[3] = __floats2bfloat162_rn(acc[6], acc[7]);
        *reinterpret_cast<uint4*>(Y_out + static_cast<size_t>(tg) * H + i_base + ec) = out;

        if constexpr (EMIT_MXF4) {
            if (mxf4_q4_out != nullptr && mxf4_s1_out != nullptr) {
                const unsigned act = __activemask();
                const float2 f0 = __bfloat1622float2(ov[0]);
                const float2 f1 = __bfloat1622float2(ov[1]);
                const float2 f2 = __bfloat1622float2(ov[2]);
                const float2 f3 = __bfloat1622float2(ov[3]);
                float ax = fmaxf(
                    fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                    fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                ax = fmaxf(ax, __shfl_xor_sync(act, ax, 1, 2));

                const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
                const __nv_fp8_e4m3 fp8(sc_raw);
                const float inv_sc = (ax > 0.0f) ? (1.0f / static_cast<float>(fp8)) : 0.0f;

                const uint32_t b0 = fp8_quant_e2m1x2_hw_nodeq(f0.x * inv_sc, f0.y * inv_sc);
                const uint32_t b1 = fp8_quant_e2m1x2_hw_nodeq(f1.x * inv_sc, f1.y * inv_sc);
                const uint32_t b2 = fp8_quant_e2m1x2_hw_nodeq(f2.x * inv_sc, f2.y * inv_sc);
                const uint32_t b3 = fp8_quant_e2m1x2_hw_nodeq(f3.x * inv_sc, f3.y * inv_sc);
                mxf4_q4_out[static_cast<size_t>(tg) * (H >> 3) + ((i_base + ec) >> 3)] =
                    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                const uint32_t sb = (ax > 0.0f) ? static_cast<uint32_t>(fp8.__x) : 0u;
                // Coalesce 4 g16 scale bytes (threads 0,2,4,6 of each 8-thread token group) into 1 uint32_t store!
                const uint32_t sb1 = __shfl_xor_sync(act, sb, 2, 8);
                const uint32_t sb2 = __shfl_xor_sync(act, sb, 4, 8);
                const uint32_t sb3 = __shfl_xor_sync(act, sb, 6, 8);
                if ((tid & 7) == 0) {
                    *reinterpret_cast<uint32_t*>(
                        mxf4_s1_out + static_cast<size_t>(tg) * (H >> 4) + (i_base >> 4)) =
                        sb | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
                }
            }
        }
    }
}


inline void launch_hc_up_mix_fp8_prefill(
    const uint8_t*       M_fp8,       // [T, R] E4M3FN
    const float*         M_sc,        // [T] FP32
    const uint8_t*       W_up_fp8,    // [4*H, R] E4M3FN
    const float*         W_up_sc,     // [4*H] FP32
    const __nv_bfloat16* X_hc4,       // [T, 4*H] BF16 (L2-hot!)
    const float*         inv_rms,     // [T, 4] FP32
    const float*         gamma,       // [4*H] FP32
    __nv_bfloat16*       Y_out,       // [T, H] BF16
    int T, int H, int R = 256,
    cudaStream_t st = nullptr,
    bool fast_prefill = true,
    bool fp16_accum   = true,
    uint8_t*  fp8_out    = nullptr,   // [T, H] E4M3FN (optional FP8 output!)
    float*    fp8_sc_out = nullptr,   // [T] FP32 (optional FP8 scale!)
    float     act_max    = 0.0f,      // <= 0 -> optc_fp8_prefill_act_max()
    uint32_t* up_done    = nullptr,   // [(T_sub+63)/64] zero-init self-resetting turnstile (used only if fuse_fp8)
    int       t_sub_override = 0,     // <= 0 -> optc_fp8_hc_prefill_tsub() (default 4096)
    int       force_fuse_fp8 = -1,    // -1: env default (`OPTC_FP8_HC_UP_FUSED_EMIT`=false), 0: separate quant, 1: turnstile
    int       force_l2pin    = -1,    // -1: env default (`OPTC_FP8_HC_H3_L2PIN`=true), 0: off, 1: L2Pin
    uint32_t* mxf4_q4_out    = nullptr, // [T, H/8] packed E2M1 nibbles (optional inline MXF4!)
    uint8_t*  mxf4_s1_out    = nullptr, // [T, H/16] UE4M3 g16 scales (optional inline MXF4!)
    int       force_r3       = -1       // -1: env (`OPTC_HC_PREFILL_R3`), 0: off, 1: R3 uint4 swizzled BM64
) {
    if (T <= 0 || H <= 0 || R <= 0) return;
    const bool want_fp8   = (fp8_out != nullptr) && (fp8_sc_out != nullptr);
    const bool want_mxf4  = !want_fp8 && (mxf4_q4_out != nullptr) && (mxf4_s1_out != nullptr);
    const bool allow_fuse = (force_fuse_fp8 < 0) ? optc_fp8_hc_up_fused_emit() : (force_fuse_fp8 != 0);
    const bool fuse_fp8   = want_fp8 && (up_done != nullptr) && allow_fuse;
    const bool use_l2pin  = (force_l2pin < 0) ? optc_fp8_hc_h3_l2pin() : (force_l2pin != 0);
    const bool use_r3_up  = (force_r3 < 0) ? optc_hc_prefill_r3() : (force_r3 != 0);
    int t_sub = (t_sub_override > 0) ? ((t_sub_override + 63) & ~63) : optc_fp8_hc_prefill_tsub();
    if (t_sub < 64) t_sub = 64;
    if (fuse_fp8 && t_sub > 4096) t_sub = 4096; // Guarantees blockIdx.y < 64 for up_done[>=64]!
    const float max_v    = (act_max > 0.0f) ? act_max : optc_fp8_prefill_act_max();
    const int H4 = 4 * H;

    for (int off = 0; off < T; off += t_sub) {
        const int tc    = ((T - off) > t_sub) ? t_sub : (T - off);
        const int n_t64 = (tc + 63) / 64;
        const uint8_t*       mf  = M_fp8   + static_cast<size_t>(off) * R;
        const float*         ms  = M_sc    + static_cast<size_t>(off);
        const __nv_bfloat16* xc  = X_hc4   + static_cast<size_t>(off) * H4;
        const float*         ir  = inv_rms + static_cast<size_t>(off) * 4;
        __nv_bfloat16*       yo  = Y_out   + static_cast<size_t>(off) * H;
        uint8_t*             fo  = want_fp8  ? (fp8_out     + static_cast<size_t>(off) * H)        : nullptr;
        float*               fs  = want_fp8  ? (fp8_sc_out  + static_cast<size_t>(off))            : nullptr;
        uint32_t*            mq  = want_mxf4 ? (mxf4_q4_out + static_cast<size_t>(off) * (H >> 3)) : nullptr;
        uint8_t*             ms1 = want_mxf4 ? (mxf4_s1_out + static_cast<size_t>(off) * (H >> 4)) : nullptr;

        const dim3 grid(H / 64, n_t64);
        if (fast_prefill && fp16_accum) {
            if (use_r3_up && !fuse_fp8) {
                // Wave R3: XOR-swizzled sh.g_h + upfront 4-stream uint4 X loads + uint4 Y_out + 1-shuffle MXF4 (-16..18.5%, 0-bit diff!)
                if (use_l2pin) {
                    if (want_mxf4) {
                        hc_up_mix_fp8_r3_bm64_kernel<true, true><<<grid, 256, 0, st>>>(
                            mf, ms, W_up_fp8, W_up_sc, xc, ir, gamma, yo, tc, H, R, mq, ms1);
                    } else {
                        hc_up_mix_fp8_r3_bm64_kernel<true, false><<<grid, 256, 0, st>>>(
                            mf, ms, W_up_fp8, W_up_sc, xc, ir, gamma, yo, tc, H, R);
                    }
                } else {
                    if (want_mxf4) {
                        hc_up_mix_fp8_r3_bm64_kernel<false, true><<<grid, 256, 0, st>>>(
                            mf, ms, W_up_fp8, W_up_sc, xc, ir, gamma, yo, tc, H, R, mq, ms1);
                    } else {
                        hc_up_mix_fp8_r3_bm64_kernel<false, false><<<grid, 256, 0, st>>>(
                            mf, ms, W_up_fp8, W_up_sc, xc, ir, gamma, yo, tc, H, R);
                    }
                }
            } else if (use_l2pin) {
                if (want_mxf4) {
                    hc_up_mix_fp8_2stage_znorm_kernel<true, true, false, true, true><<<grid, 256, 0, st>>>(
                        mf, ms, W_up_fp8, W_up_sc, xc, ir, gamma, yo, tc, H, R,
                        nullptr, nullptr, 3.5f, nullptr, mq, ms1);
                } else if (fuse_fp8) {
                    hc_up_mix_fp8_2stage_znorm_kernel<true, true, true, true, false><<<grid, 256, 0, st>>>(
                        mf, ms, W_up_fp8, W_up_sc, xc, ir, gamma, yo, tc, H, R, fo, fs, max_v, up_done);
                } else {
                    hc_up_mix_fp8_2stage_znorm_kernel<true, true, false, true, false><<<grid, 256, 0, st>>>(
                        mf, ms, W_up_fp8, W_up_sc, xc, ir, gamma, yo, tc, H, R);
                }
            } else {
                if (want_mxf4) {
                    hc_up_mix_fp8_2stage_znorm_kernel<true, true, false, false, true><<<grid, 256, 0, st>>>(
                        mf, ms, W_up_fp8, W_up_sc, xc, ir, gamma, yo, tc, H, R,
                        nullptr, nullptr, 3.5f, nullptr, mq, ms1);
                } else if (fuse_fp8) {
                    hc_up_mix_fp8_2stage_znorm_kernel<true, true, true, false, false><<<grid, 256, 0, st>>>(
                        mf, ms, W_up_fp8, W_up_sc, xc, ir, gamma, yo, tc, H, R, fo, fs, max_v, up_done);
                } else {
                    hc_up_mix_fp8_2stage_znorm_kernel<true, true, false, false, false><<<grid, 256, 0, st>>>(
                        mf, ms, W_up_fp8, W_up_sc, xc, ir, gamma, yo, tc, H, R);
                }
            }
        } else if (fast_prefill) {
            if (want_mxf4) {
                hc_up_mix_fp8_2stage_znorm_kernel<true, false, false, false, true><<<grid, 256, 0, st>>>(
                    mf, ms, W_up_fp8, W_up_sc, xc, ir, gamma, yo, tc, H, R,
                    nullptr, nullptr, 3.5f, nullptr, mq, ms1);
            } else if (fuse_fp8) {
                hc_up_mix_fp8_2stage_znorm_kernel<true, false, true, false, false><<<grid, 256, 0, st>>>(
                    mf, ms, W_up_fp8, W_up_sc, xc, ir, gamma, yo, tc, H, R, fo, fs, max_v, up_done);
            } else {
                hc_up_mix_fp8_2stage_znorm_kernel<true, false, false, false, false><<<grid, 256, 0, st>>>(
                    mf, ms, W_up_fp8, W_up_sc, xc, ir, gamma, yo, tc, H, R);
            }
        } else {
            if (want_mxf4) {
                hc_up_mix_fp8_2stage_znorm_kernel<false, false, false, false, true><<<grid, 256, 0, st>>>(
                    mf, ms, W_up_fp8, W_up_sc, xc, ir, gamma, yo, tc, H, R,
                    nullptr, nullptr, 3.5f, nullptr, mq, ms1);
            } else if (fuse_fp8) {
                hc_up_mix_fp8_2stage_znorm_kernel<false, false, true, false, false><<<grid, 256, 0, st>>>(
                    mf, ms, W_up_fp8, W_up_sc, xc, ir, gamma, yo, tc, H, R, fo, fs, max_v, up_done);
            } else {
                hc_up_mix_fp8_2stage_znorm_kernel<false, false, false, false, false><<<grid, 256, 0, st>>>(
                    mf, ms, W_up_fp8, W_up_sc, xc, ir, gamma, yo, tc, H, R);
            }
        }
        if (want_fp8 && !fuse_fp8) {
            launch_fp8_quantize_bf16_pertok(yo, fo, fs, tc, H, 1.0f / max_v, st);
        }
    }
}

// ============================================================================
// Wave Y1c: Blackwell sm_120a Hardware PDL T=1 FP8 Dynamic HC Kernels (`H=2048, R=256`)
//   - Stage 0: 4-CTA x 256T WB+RMSNorm with cycle-0 `LDG.256` gamma + late PDL trigger (38 regs, 0B spills)
//   - Stage 1: 128/132-CTA x 256T 2-row `LDG.256` Down+Inj issuing cold W before `cudaGridDependencySynchronize()` (60 regs, 0B spills)
//   - Stage 2: 512-CTA x 128T 0-SMEM 0-barrier `LDG.256` Up-Mix issuing cold W_up before `cudaGridDependencySynchronize()` (39 regs, 0B spills)
// ============================================================================
inline bool hc_t1_y1_pdl_supported() noexcept {
    static const bool ok = []() -> bool {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return major >= 9;
#else
        return false;
#endif
    }();
    return ok;
}

// Wave Z4a-Salvage: 128B-cache-line-padded per-chunk arrival counters for 170-CTA
// 1-wave fused W_down+W_up (8 chunks x 32 uint32s = 1 KB, zero false sharing; reset by
// CTA 0 of `hc_wb_rms_t1_y1_pdl_kernel<DO_WRITEBACK, true>` after PDL sync -> 0 exit
// atomics and 100% CUDA-Graph replay safe on single-stream T=1 decode).
static __device__ alignas(128) uint32_t g_hc_z4s_chunk_done[256];

// Power-of-2 headroom scale for FP16 M_down (exact 2^-3 exponent shift: zero mantissa
// rounding loss, keeps 8-pair F16x2 accumulation strictly below 65504 even under outliers).
static constexpr float kHcZ4sMdownFp16Scale    = 0.125f;
static constexpr float kHcZ4sMdownFp16InvScale = 8.0f;

template <bool DO_WRITEBACK, bool RESET_FUSED_DONE = false>
__global__ __launch_bounds__(256, 4)
void hc_wb_rms_t1_y1_pdl_kernel(
    __nv_bfloat16*       __restrict__ X,         // [1, 4, 2048] BF16
    const __nv_bfloat16* __restrict__ block_out, // [1, 2048]    BF16
    const float*         __restrict__ inj,       // [1, 4]       FP32
    const float*         __restrict__ gamma,     // [4, 2048]    FP32
    __nv_bfloat16*       __restrict__ X_norm,    // [1, 4, 2048] BF16
    float eps = 1e-6f
) {
    constexpr int H = 2048;
    const int s    = static_cast<int>(blockIdx.x); // 0..3
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __nv_bfloat16* xr = X      + static_cast<size_t>(s) * H + tid * 8;
    const float*   gr = gamma  + static_cast<size_t>(s) * H + tid * 8;
    __nv_bfloat16* yr = X_norm + static_cast<size_t>(s) * H + tid * 8;

    // Issue cold read-only gamma LDG.256 at cycle 0 BEFORE PDL wait!
    const fp8_u32x8 g_a = fp8_r3_ldg256_evict(gr);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    if constexpr (RESET_FUSED_DONE) {
        if (s == 0 && tid == 0) {
            g_hc_z4s_chunk_done[0] = 0u;
        }
    }
    uint4 xraw = fp8_ld_global_l2_256b_u4(xr);
    float ss = 0.0f;
    if constexpr (DO_WRITEBACK) {
        const float ws = 2.0f / (1.0f + __expf(-__ldg(inj + s)));
        const uint4 braw = fp8_ldg_l2_256b_u4(block_out + tid * 8);
        auto*       xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
        const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&braw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(xv[j]);
            const float2 bf = __bfloat1622float2(bv[j]);
            const __nv_bfloat162 xn = __floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y));
            const float2 nf = __bfloat1622float2(xn);
            xv[j] = xn;
            ss = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, ss));
        }
        *reinterpret_cast<uint4*>(xr) = xraw;
    } else {
        const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(xv[j]);
            ss = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, ss));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float sh_w[8];
    if (lane == 0) sh_w[warp] = ss;
    __syncthreads();
    ss = ((sh_w[0] + sh_w[1]) + (sh_w[2] + sh_w[3])) + ((sh_w[4] + sh_w[5]) + (sh_w[6] + sh_w[7]));
    const float inv = rsqrtf(ss * (1.0f / static_cast<float>(H)) + eps);

    const float* ga = reinterpret_cast<const float*>(&g_a);
    const auto*  xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
    uint4 yraw;
    auto* yv = reinterpret_cast<__nv_bfloat162*>(&yraw);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(xv[j]);
        yv[j] = __floats2bfloat162_rn(f.x * inv * ga[j * 2 + 0], f.y * inv * ga[j * 2 + 1]);
    }
    *reinterpret_cast<uint4*>(yr) = yraw;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ __launch_bounds__(256, 4)
void hc_down_inj_fp8_t1_y1_pdl_kernel(
    const __nv_bfloat16* __restrict__ X_norm,     // [1, 8192]
    const uint8_t*       __restrict__ W_down_fp8, // [256, 8192]
    const float*         __restrict__ W_down_sc,  // [256]
    const __nv_bfloat16* __restrict__ W_inj,      // [4, 8192] or nullptr
    __nv_bfloat16*       __restrict__ M_down,     // [1, 256]
    float*               __restrict__ Inj_out     // [1, 4] or nullptr
) {
    constexpr int H4 = 8192;
    const int bx   = static_cast<int>(blockIdx.x);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col  = tid * 32;
    const bool is_down = (bx < 128);
    const bool is_inj  = (!is_down && W_inj != nullptr && Inj_out != nullptr && bx < 132);
    if (!is_down && !is_inj) return;

    // Issue cold W_down / W_inj LDG.256 BEFORE waiting on Stage-0 X_norm via hardware PDL!
    fp8_u32x8 w0, w1;
    if (is_down) {
        const int r0 = bx * 2;
        w0 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0)     * H4 + col);
        w1 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0 + 1) * H4 + col);
    } else {
        const int ir = bx - 128;
        w0 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col);
        w1 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col + 16);
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    const fp8_u32x8 x0 = fp8_r3_ld256_256b(X_norm + col);
    const fp8_u32x8 x1 = fp8_r3_ld256_256b(X_norm + col + 16);
    const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

    if (is_down) {
        const uint32_t wu0[8] = {w0.x0, w0.x1, w0.x2, w0.x3, w0.x4, w0.x5, w0.x6, w0.x7};
        const uint32_t wu1[8] = {w1.x0, w1.x1, w1.x2, w1.x3, w1.x4, w1.x5, w1.x6, w1.x7};
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 xf0 = __bfloat1622float2(xv0[p * 2 + 0]), xf1 = __bfloat1622float2(xv0[p * 2 + 1]);
            const float2 w0a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[p] & 0xFFFFu));
            const float2 w0b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[p] >> 16));
            const float2 w1a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu1[p] & 0xFFFFu));
            const float2 w1b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu1[p] >> 16));
            acc0 = fmaf(w0a.x, xf0.x, fmaf(w0a.y, xf0.y, fmaf(w0b.x, xf1.x, fmaf(w0b.y, xf1.y, acc0))));
            acc1 = fmaf(w1a.x, xf0.x, fmaf(w1a.y, xf0.y, fmaf(w1b.x, xf1.x, fmaf(w1b.y, xf1.y, acc1))));
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 xf0 = __bfloat1622float2(xv1[p * 2 + 0]), xf1 = __bfloat1622float2(xv1[p * 2 + 1]);
            const float2 w0a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[4 + p] & 0xFFFFu));
            const float2 w0b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[4 + p] >> 16));
            const float2 w1a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu1[4 + p] & 0xFFFFu));
            const float2 w1b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu1[4 + p] >> 16));
            acc0 = fmaf(w0a.x, xf0.x, fmaf(w0a.y, xf0.y, fmaf(w0b.x, xf1.x, fmaf(w0b.y, xf1.y, acc0))));
            acc1 = fmaf(w1a.x, xf0.x, fmaf(w1a.y, xf0.y, fmaf(w1b.x, xf1.x, fmaf(w1b.y, xf1.y, acc1))));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
        }
        __shared__ float sh_red[2][8];
        if (lane == 0) { sh_red[0][warp] = acc0; sh_red[1][warp] = acc1; }
        __syncthreads();
        if (warp == 0) {
            float v0 = (lane < 8) ? sh_red[0][lane] : 0.0f;
            float v1 = (lane < 8) ? sh_red[1][lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                v0 += __shfl_down_sync(0xffffffffu, v0, o);
                v1 += __shfl_down_sync(0xffffffffu, v1, o);
            }
            if (lane == 0) {
                const int r0 = bx * 2;
                const float s0 = v0 * __ldg(W_down_sc + r0)     * 0.25f;
                const float s1 = v1 * __ldg(W_down_sc + r0 + 1) * 0.25f;
                M_down[r0]     = __float2bfloat16(s0 / (1.0f + __expf(-s0)));
                M_down[r0 + 1] = __float2bfloat16(s1 / (1.0f + __expf(-s1)));
            }
        }
    } else {
        const __nv_bfloat162* wv0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* wv1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 xf = __bfloat1622float2(xv0[j]), wf = __bfloat1622float2(wv0[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 xf = __bfloat1622float2(xv1[j]), wf = __bfloat1622float2(wv1[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        __shared__ float sh_ri[8];
        if (lane == 0) sh_ri[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? sh_ri[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) Inj_out[bx - 128] = v * 0.25f;
        }
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <bool OUTGOING_PDL>
__device__ __forceinline__ void hc_up_mix_fp8_t1_y1_pdl_impl(
    const __nv_bfloat16* __restrict__ M_down,   // [1, 256]
    const uint8_t*       __restrict__ W_up_fp8, // [4*H, 256]
    const float*         __restrict__ W_up_sc,  // [4*H]
    const __nv_bfloat16* __restrict__ X_norm,   // [1, 4*H]
    __nv_bfloat16*       __restrict__ Y_out,    // [1, H]
    int H
) {
    constexpr int R = 256;
    const int ch_base = static_cast<int>(blockIdx.x) * 4;
    if (ch_base >= H) return;
    const int tid  = threadIdx.x;
    const int ch_l = tid >> 5;
    const int lane = tid & 31;
    const int s    = lane >> 3;
    const int k8   = lane & 7;
    const int row  = s * H + ch_base + ch_l;

    // Issue cold W_up LDG.256 + W_up_sc BEFORE waiting on Stage-1 M_down!
    const fp8_u32x8 w256 = fp8_r3_ldg256_evict(W_up_fp8 + static_cast<size_t>(row) * R + k8 * 32);
    const float w_sc     = (k8 == 0) ? __ldg(W_up_sc + row) : 0.0f;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    // Coherent L1/L2 LDG.256 directly on 512B M_down (0B SMEM, 0 CTA barriers!)
    const fp8_u32x8 m0 = fp8_r3_ld256_256b(M_down + k8 * 32);
    const fp8_u32x8 m1 = fp8_r3_ld256_256b(M_down + k8 * 32 + 16);
    const __nv_bfloat162* mv0 = reinterpret_cast<const __nv_bfloat162*>(&m0);
    const __nv_bfloat162* mv1 = reinterpret_cast<const __nv_bfloat162*>(&m1);
    const uint32_t wu[8] = {w256.x0, w256.x1, w256.x2, w256.x3, w256.x4, w256.x5, w256.x6, w256.x7};

    float acc = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] & 0xFFFFu));
        const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] >> 16));
        const float2 mf0 = __bfloat1622float2(mv0[p * 2 + 0]);
        const float2 mf1 = __bfloat1622float2(mv0[p * 2 + 1]);
        acc = fmaf(wf0.x, mf0.x, fmaf(wf0.y, mf0.y, fmaf(wf1.x, mf1.x, fmaf(wf1.y, mf1.y, acc))));
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[4 + p] & 0xFFFFu));
        const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[4 + p] >> 16));
        const float2 mf0 = __bfloat1622float2(mv1[p * 2 + 0]);
        const float2 mf1 = __bfloat1622float2(mv1[p * 2 + 1]);
        acc = fmaf(wf0.x, mf0.x, fmaf(wf0.y, mf0.y, fmaf(wf1.x, mf1.x, fmaf(wf1.y, mf1.y, acc))));
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4, 8);
    float contrib = 0.0f;
    if (k8 == 0) {
        const float gate = 1.0f / (1.0f + __expf(-(acc * w_sc)));
        contrib = __bfloat162float(X_norm[row]) * gate;
    }
    contrib += __shfl_xor_sync(0xffffffffu, contrib, 8);
    contrib += __shfl_xor_sync(0xffffffffu, contrib, 16);
    if (lane == 0) Y_out[ch_base + ch_l] = __float2bfloat16(contrib * 0.25f);
    if constexpr (OUTGOING_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
    }
}

__global__ __launch_bounds__(128, 8)
void hc_up_mix_fp8_t1_y1_pdl_kernel(
    const __nv_bfloat16* __restrict__ M_down,   // [1, 256]
    const uint8_t*       __restrict__ W_up_fp8, // [4*H, 256]
    const float*         __restrict__ W_up_sc,  // [4*H]
    const __nv_bfloat16* __restrict__ X_norm,   // [1, 4*H]
    __nv_bfloat16*       __restrict__ Y_out,    // [1, H]
    int H
) {
    hc_up_mix_fp8_t1_y1_pdl_impl<false>(M_down, W_up_fp8, W_up_sc, X_norm, Y_out, H);
}

// HC-4 outgoing-PDL variant of 512-CTA ST2_UP (triggers next kernel launch after Y_out)
__global__ __launch_bounds__(128, 8)
void hc_up_mix_fp8_t1_z4s_out_pdl_kernel(
    const __nv_bfloat16* __restrict__ M_down,   // [1, 256]
    const uint8_t*       __restrict__ W_up_fp8, // [4*H, 256]
    const float*         __restrict__ W_up_sc,  // [4*H]
    const __nv_bfloat16* __restrict__ X_norm,   // [1, 4*H]
    __nv_bfloat16*       __restrict__ Y_out,    // [1, H]
    int H
) {
    hc_up_mix_fp8_t1_y1_pdl_impl<true>(M_down, W_up_fp8, W_up_sc, X_norm, Y_out, H);
}

inline bool optc_hc_t1_z4a_260() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_Z4A_HC_T1_260", true);
    return enabled;
}

// Wave Z4a-Salvage HC T=1 env kill-switches:
//   - OPTC_Z4S_HC_MID_PDL   (HC-4, default ON): Mid-PDL trigger right after W_down FMA + outgoing ST2_UP PDL
//   - OPTC_Z4S_HC_FP16_340  (HC-3, 0=off, 1=260x256T FP16 + 340-CTA F16x2, 2=260x256T BF16 + 340-CTA BF16,
//                           3=170x256T 1-wave FP16 + 340-CTA F16x2, 4=170x256T 1-wave BF16 + 340-CTA BF16)
//   - OPTC_Z4S_HC_FUSED_170 (HC-2v2, default ON = 1 [UNI_BF16, 0-bit exact, 397.1 us / -77.8 us vs Z4a];
//                           0=off, 1=12/13 uniform BF16 exact, 2=12/13 uniform FP16 F16x2,
//                           3=16/9/8 balanced BF16 exact, 4=16/9/8 balanced FP16 F16x2):
//                           170-CTA 1-wave coalesced k8=lane&7 fused W_down+W_up + prefetched W_up_sc +
//                           single 128B-padded PTX-MCM ld.relaxed/ld.acquire counter + CTA-0 ST0 reset
inline bool optc_z4s_hc_mid_pdl() noexcept {
    static const bool enabled = optc_fp8_env_flag("OPTC_Z4S_HC_MID_PDL", true);
    return enabled;
}

inline int optc_z4s_hc_fp16_340_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_Z4S_HC_FP16_340");
        if (!v || !*v) return 0;
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
        const int parsed = std::atoi(v);
        return (parsed >= 1 && parsed <= 4) ? parsed : 1;
    }();
    return mode;
}

inline int optc_z4s_hc_fused_170_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_Z4S_HC_FUSED_170");
        if (!v || !*v) return 1;
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
        const int parsed = std::atoi(v);
        return (parsed >= 1 && parsed <= 4) ? parsed : 1;
    }();
    return mode;
}

// Wave Z4a / Z4a-Salvage HC-4: 1-row/CTA (`256`/`260` CTAs x `256T`, 1 LDG.256/T, 0B spills)
//   MID_PDL=false: exact Wave Z4a baseline (late PDL trigger after M_down store)
//   MID_PDL=true : HC-4 Mid-PDL trigger immediately after acc0/acc FMA loop (W_down HBM read
//                  already consumed -> zero HBM clash, overlaps ST2_UP launch with reduction/SiLU!)
//   OUT_FP16=true: stores scaled FP16 M_down (for HC-3 ablation with 260x256T ST1_DOWN)
template <bool MID_PDL, bool OUT_FP16 = false>
__device__ __forceinline__ void hc_down_inj_fp8_t1_z4a_260_impl(
    const __nv_bfloat16* __restrict__ X_norm,     // [1, 8192]
    const uint8_t*       __restrict__ W_down_fp8, // [256, 8192]
    const float*         __restrict__ W_down_sc,  // [256]
    const __nv_bfloat16* __restrict__ W_inj,      // [4, 8192] or nullptr
    void*                __restrict__ M_down_raw, // [1, 256] BF16 or FP16
    float*               __restrict__ Inj_out     // [1, 4] or nullptr
) {
    constexpr int H4 = 8192;
    const int bx   = static_cast<int>(blockIdx.x);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col  = tid * 32;
    const bool is_down = (bx < 256);
    const bool is_inj  = (!is_down && W_inj != nullptr && Inj_out != nullptr && bx < 260);
    if (!is_down && !is_inj) return;

    fp8_u32x8 w0{}, w1{};
    if (is_down) {
        w0 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(bx) * H4 + col);
    } else {
        const int ir = bx - 256;
        w0 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col);
        w1 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col + 16);
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    const fp8_u32x8 x0 = fp8_r3_ld256_256b(X_norm + col);
    const fp8_u32x8 x1 = fp8_r3_ld256_256b(X_norm + col + 16);
    const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

    if (is_down) {
        const uint32_t wu0[8] = {w0.x0, w0.x1, w0.x2, w0.x3, w0.x4, w0.x5, w0.x6, w0.x7};
        float acc0 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 xf0 = __bfloat1622float2(xv0[p * 2 + 0]), xf1 = __bfloat1622float2(xv0[p * 2 + 1]);
            const float2 w0a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[p] & 0xFFFFu));
            const float2 w0b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[p] >> 16));
            acc0 = fmaf(w0a.x, xf0.x, fmaf(w0a.y, xf0.y, fmaf(w0b.x, xf1.x, fmaf(w0b.y, xf1.y, acc0))));
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 xf0 = __bfloat1622float2(xv1[p * 2 + 0]), xf1 = __bfloat1622float2(xv1[p * 2 + 1]);
            const float2 w0a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[4 + p] & 0xFFFFu));
            const float2 w0b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[4 + p] >> 16));
            acc0 = fmaf(w0a.x, xf0.x, fmaf(w0a.y, xf0.y, fmaf(w0b.x, xf1.x, fmaf(w0b.y, xf1.y, acc0))));
        }
        if constexpr (MID_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            cudaTriggerProgrammaticLaunchCompletion();
#endif
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        __shared__ float sh_red[8];
        if (lane == 0) sh_red[warp] = acc0;
        __syncthreads();
        if (warp == 0) {
            float v0 = (lane < 8) ? sh_red[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v0 += __shfl_down_sync(0xffffffffu, v0, o);
            if (lane == 0) {
                const float s0   = v0 * __ldg(W_down_sc + bx) * 0.25f;
                const float silu = s0 / (1.0f + __expf(-s0));
                if constexpr (OUT_FP16) {
                    const float sc = fmaxf(-65504.0f, fminf(65504.0f, silu * kHcZ4sMdownFp16Scale));
                    reinterpret_cast<__half*>(M_down_raw)[bx] = __float2half_rn(sc);
                } else {
                    reinterpret_cast<__nv_bfloat16*>(M_down_raw)[bx] = __float2bfloat16(silu);
                }
            }
        }
    } else {
        const __nv_bfloat162* wv0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* wv1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 xf = __bfloat1622float2(xv0[j]), wf = __bfloat1622float2(wv0[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 xf = __bfloat1622float2(xv1[j]), wf = __bfloat1622float2(wv1[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
        if constexpr (MID_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            cudaTriggerProgrammaticLaunchCompletion();
#endif
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        __shared__ float sh_ri[8];
        if (lane == 0) sh_ri[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? sh_ri[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) Inj_out[bx - 256] = v * 0.25f;
        }
    }
    if constexpr (!MID_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
    }
}

// Wave Z4a baseline (kept non-template for ABI compatibility with existing unit tests)
__global__ __launch_bounds__(256, 4)
void hc_down_inj_fp8_t1_z4a_260_pdl_kernel(
    const __nv_bfloat16* __restrict__ X_norm,     // [1, 8192]
    const uint8_t*       __restrict__ W_down_fp8, // [256, 8192]
    const float*         __restrict__ W_down_sc,  // [256]
    const __nv_bfloat16* __restrict__ W_inj,      // [4, 8192] or nullptr
    __nv_bfloat16*       __restrict__ M_down,     // [1, 256]
    float*               __restrict__ Inj_out     // [1, 4] or nullptr
) {
    hc_down_inj_fp8_t1_z4a_260_impl<false, false>(X_norm, W_down_fp8, W_down_sc, W_inj, M_down, Inj_out);
}

// Wave Z4a-Salvage HC-4: Mid-PDL trigger immediately after acc0/acc FMA loop (0-bit exact vs Z4a!)
__global__ __launch_bounds__(256, 4)
void hc_down_inj_fp8_t1_z4s_260_mid_pdl_kernel(
    const __nv_bfloat16* __restrict__ X_norm,     // [1, 8192]
    const uint8_t*       __restrict__ W_down_fp8, // [256, 8192]
    const float*         __restrict__ W_down_sc,  // [256]
    const __nv_bfloat16* __restrict__ W_inj,      // [4, 8192] or nullptr
    __nv_bfloat16*       __restrict__ M_down,     // [1, 256]
    float*               __restrict__ Inj_out     // [1, 4] or nullptr
) {
    hc_down_inj_fp8_t1_z4a_260_impl<true, false>(X_norm, W_down_fp8, W_down_sc, W_inj, M_down, Inj_out);
}

// Wave Z4a-Salvage HC-3 ablation: 260x256T Mid-PDL ST1_DOWN emitting scaled FP16 M_down
__global__ __launch_bounds__(256, 4)
void hc_down_inj_fp8_t1_z4s_260x256_fp16_pdl_kernel(
    const __nv_bfloat16* __restrict__ X_norm,      // [1, 8192]
    const uint8_t*       __restrict__ W_down_fp8,  // [256, 8192]
    const float*         __restrict__ W_down_sc,   // [256]
    const __nv_bfloat16* __restrict__ W_inj,       // [4, 8192] or nullptr
    __half*              __restrict__ M_down_fp16, // [1, 256] FP16 (scaled by 1/8)
    float*               __restrict__ Inj_out      // [1, 4] or nullptr
) {
    hc_down_inj_fp8_t1_z4a_260_impl<true, true>(X_norm, W_down_fp8, W_down_sc, W_inj, M_down_fp16, Inj_out);
}

// ============================================================================
// Wave Z4a-Salvage HC-3 (`OPTC_Z4S_HC_FP16_340`):
//   - ST1_DOWN (`260x256T` OR `170x256T` 1-wave): Mid-PDL right after W_down FMA,
//     pre-PDL W_down_sc prefetch, emitting BF16 (0-bit exact) or 2^-3 scaled FP16 M_down!
//   - ST2_UP (`340` CTAs x `224T`, `2.00` CTAs/SM, `6/7` ch/CTA, killing 512's +33%
//     4th-wave tail, 0B SMEM, 0 barriers, outgoing PDL):
//     * `USE_FP16_MDOWN=true` : unclamped `F16x2` (`cvt.rn.f16x2.e4m3x2` + dual-accum `__hfma2`)
//     * `USE_FP16_MDOWN=false`: exact BF16 + FP32 FMA (0-bit exact vs Z4A_260CTA!)
// ============================================================================
template <bool OUT_FP16>
__global__ __launch_bounds__(256, 4)
void hc_down_inj_fp8_t1_z4s_170x256_pdl_kernel(
    const __nv_bfloat16* __restrict__ X_norm,     // [1, 8192]
    const uint8_t*       __restrict__ W_down_fp8, // [256, 8192]
    const float*         __restrict__ W_down_sc,  // [256]
    const __nv_bfloat16* __restrict__ W_inj,      // [4, 8192] or nullptr
    void*                __restrict__ M_down_raw, // [1, 256] BF16 or FP16
    float*               __restrict__ Inj_out     // [1, 4] or nullptr
) {
    constexpr int H4 = 8192;
    const int bx   = static_cast<int>(blockIdx.x); // 0..169 (or 0..165 when !has_inj)
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col  = tid * 32;

    const bool is_1row = (bx < 76);
    const bool is_2row = (bx >= 76 && bx < 166);
    const bool is_inj  = (bx >= 166 && bx < 170 && W_inj != nullptr && Inj_out != nullptr);
    if (!is_1row && !is_2row && !is_inj) return;

    const int r0 = is_1row ? bx : (76 + (bx - 76) * 2);

    // Pre-PDL: issue cold W_down / W_inj LDG.256 + W_down_sc BEFORE Stage-0 sync!
    fp8_u32x8 w0{}, w1{};
    float dsc0 = 0.0f, dsc1 = 0.0f;
    if (is_1row) {
        w0 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0) * H4 + col);
        if (tid == 0) dsc0 = __ldg(W_down_sc + r0);
    } else if (is_2row) {
        w0 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0)     * H4 + col);
        w1 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0 + 1) * H4 + col);
        if (tid == 0) {
            dsc0 = __ldg(W_down_sc + r0);
            dsc1 = __ldg(W_down_sc + r0 + 1);
        }
    } else {
        const int ir = bx - 166;
        w0 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col);
        w1 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col + 16);
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    const fp8_u32x8 x0 = fp8_r3_ld256_256b(X_norm + col);
    const fp8_u32x8 x1 = fp8_r3_ld256_256b(X_norm + col + 16);
    const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

    __shared__ float sh_red[2][8];

    if (is_1row) {
        const uint32_t wu0[8] = {w0.x0, w0.x1, w0.x2, w0.x3, w0.x4, w0.x5, w0.x6, w0.x7};
        float acc0 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 xf0 = __bfloat1622float2(xv0[p * 2 + 0]), xf1 = __bfloat1622float2(xv0[p * 2 + 1]);
            const float2 w0a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[p] & 0xFFFFu));
            const float2 w0b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[p] >> 16));
            acc0 = fmaf(w0a.x, xf0.x, fmaf(w0a.y, xf0.y, fmaf(w0b.x, xf1.x, fmaf(w0b.y, xf1.y, acc0))));
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 xf0 = __bfloat1622float2(xv1[p * 2 + 0]), xf1 = __bfloat1622float2(xv1[p * 2 + 1]);
            const float2 w0a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[4 + p] & 0xFFFFu));
            const float2 w0b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[4 + p] >> 16));
            acc0 = fmaf(w0a.x, xf0.x, fmaf(w0a.y, xf0.y, fmaf(w0b.x, xf1.x, fmaf(w0b.y, xf1.y, acc0))));
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        if (lane == 0) sh_red[0][warp] = acc0;
        __syncthreads();
        if (warp == 0) {
            float v0 = (lane < 8) ? sh_red[0][lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v0 += __shfl_down_sync(0xffffffffu, v0, o);
            if (lane == 0) {
                const float s0   = v0 * dsc0 * 0.25f;
                const float silu = s0 / (1.0f + __expf(-s0));
                if constexpr (OUT_FP16) {
                    const float sc = fmaxf(-65504.0f, fminf(65504.0f, silu * kHcZ4sMdownFp16Scale));
                    reinterpret_cast<__half*>(M_down_raw)[r0] = __float2half_rn(sc);
                } else {
                    reinterpret_cast<__nv_bfloat16*>(M_down_raw)[r0] = __float2bfloat16(silu);
                }
            }
        }
    } else if (is_2row) {
        const uint32_t wu0[8] = {w0.x0, w0.x1, w0.x2, w0.x3, w0.x4, w0.x5, w0.x6, w0.x7};
        const uint32_t wu1[8] = {w1.x0, w1.x1, w1.x2, w1.x3, w1.x4, w1.x5, w1.x6, w1.x7};
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 xf0 = __bfloat1622float2(xv0[p * 2 + 0]), xf1 = __bfloat1622float2(xv0[p * 2 + 1]);
            const float2 w0a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[p] & 0xFFFFu));
            const float2 w0b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[p] >> 16));
            const float2 w1a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu1[p] & 0xFFFFu));
            const float2 w1b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu1[p] >> 16));
            acc0 = fmaf(w0a.x, xf0.x, fmaf(w0a.y, xf0.y, fmaf(w0b.x, xf1.x, fmaf(w0b.y, xf1.y, acc0))));
            acc1 = fmaf(w1a.x, xf0.x, fmaf(w1a.y, xf0.y, fmaf(w1b.x, xf1.x, fmaf(w1b.y, xf1.y, acc1))));
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 xf0 = __bfloat1622float2(xv1[p * 2 + 0]), xf1 = __bfloat1622float2(xv1[p * 2 + 1]);
            const float2 w0a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[4 + p] & 0xFFFFu));
            const float2 w0b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[4 + p] >> 16));
            const float2 w1a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu1[4 + p] & 0xFFFFu));
            const float2 w1b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu1[4 + p] >> 16));
            acc0 = fmaf(w0a.x, xf0.x, fmaf(w0a.y, xf0.y, fmaf(w0b.x, xf1.x, fmaf(w0b.y, xf1.y, acc0))));
            acc1 = fmaf(w1a.x, xf0.x, fmaf(w1a.y, xf0.y, fmaf(w1b.x, xf1.x, fmaf(w1b.y, xf1.y, acc1))));
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
        }
        if (lane == 0) { sh_red[0][warp] = acc0; sh_red[1][warp] = acc1; }
        __syncthreads();
        if (warp == 0) {
            float v0 = (lane < 8) ? sh_red[0][lane] : 0.0f;
            float v1 = (lane < 8) ? sh_red[1][lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                v0 += __shfl_down_sync(0xffffffffu, v0, o);
                v1 += __shfl_down_sync(0xffffffffu, v1, o);
            }
            if (lane == 0) {
                const float s0    = v0 * dsc0 * 0.25f;
                const float s1    = v1 * dsc1 * 0.25f;
                const float silu0 = s0 / (1.0f + __expf(-s0));
                const float silu1 = s1 / (1.0f + __expf(-s1));
                if constexpr (OUT_FP16) {
                    const float sc0 = fmaxf(-65504.0f, fminf(65504.0f, silu0 * kHcZ4sMdownFp16Scale));
                    const float sc1 = fmaxf(-65504.0f, fminf(65504.0f, silu1 * kHcZ4sMdownFp16Scale));
                    reinterpret_cast<__half*>(M_down_raw)[r0]     = __float2half_rn(sc0);
                    reinterpret_cast<__half*>(M_down_raw)[r0 + 1] = __float2half_rn(sc1);
                } else {
                    reinterpret_cast<__nv_bfloat16*>(M_down_raw)[r0]     = __float2bfloat16(silu0);
                    reinterpret_cast<__nv_bfloat16*>(M_down_raw)[r0 + 1] = __float2bfloat16(silu1);
                }
            }
        }
    } else {
        const __nv_bfloat162* wv0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* wv1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 xf = __bfloat1622float2(xv0[j]), wf = __bfloat1622float2(wv0[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 xf = __bfloat1622float2(xv1[j]), wf = __bfloat1622float2(wv1[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) sh_red[0][warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? sh_red[0][lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) Inj_out[bx - 166] = v * 0.25f;
        }
    }
}

template <bool USE_FP16_MDOWN>
__global__ __launch_bounds__(224, 4)
void hc_up_mix_fp8_t1_z4s_340_pdl_kernel(
    const void*          __restrict__ M_down_raw, // [1, 256] FP16 (scaled 1/8) or BF16
    const uint8_t*       __restrict__ W_up_fp8,   // [4*H, 256]
    const float*         __restrict__ W_up_sc,    // [4*H]
    const __nv_bfloat16* __restrict__ X_norm,     // [1, 4*H]
    __nv_bfloat16*       __restrict__ Y_out,      // [1, H]
    int H
) {
    constexpr int R = 256;
    const int bx   = static_cast<int>(blockIdx.x);
    const int q    = H / 340;          // 6 for H=2048
    const int rem  = H - q * 340;      // 8 for H=2048 (bx=0..7 get 7 ch on distinct SMs 0..7)
    const int n_ch = q + (bx < rem ? 1 : 0);
    const int tid  = threadIdx.x;
    const int ch_l = tid >> 5;
    if (ch_l >= n_ch) return;

    const int ch_base = (bx < rem) ? (bx * (q + 1)) : (rem * (q + 1) + (bx - rem) * q);
    const int ch      = ch_base + ch_l;
    const int lane    = tid & 31;
    const int s       = lane >> 3;
    const int k8      = lane & 7;
    const int row     = s * H + ch;

    // Issue cold W_up LDG.256 + W_up_sc BEFORE waiting on Stage-1 M_down!
    const fp8_u32x8 w256 = fp8_r3_ldg256_evict(W_up_fp8 + static_cast<size_t>(row) * R + k8 * 32);
    const float w_sc     = (k8 == 0) ? (__ldg(W_up_sc + row) * (USE_FP16_MDOWN ? kHcZ4sMdownFp16InvScale : 1.0f)) : 0.0f;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    const fp8_u32x8 m0 = fp8_r3_ld256_256b(reinterpret_cast<const uint16_t*>(M_down_raw) + k8 * 32);
    const fp8_u32x8 m1 = fp8_r3_ld256_256b(reinterpret_cast<const uint16_t*>(M_down_raw) + k8 * 32 + 16);
    const uint32_t wu[8] = {w256.x0, w256.x1, w256.x2, w256.x3, w256.x4, w256.x5, w256.x6, w256.x7};

    float acc = 0.0f;
    if constexpr (USE_FP16_MDOWN) {
        const __half2* mv0 = reinterpret_cast<const __half2*>(&m0);
        const __half2* mv1 = reinterpret_cast<const __half2*>(&m1);
        __half2 ha0 = __float2half2_rn(0.0f);
        __half2 ha1 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t h0_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[p] & 0xFFFFu));
            const uint32_t h1_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[p] >> 16));
            const uint32_t h2_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[4 + p] & 0xFFFFu));
            const uint32_t h3_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[4 + p] >> 16));
            ha0 = __hfma2(*reinterpret_cast<const __half2*>(&h0_u), mv0[p * 2 + 0], ha0);
            ha1 = __hfma2(*reinterpret_cast<const __half2*>(&h2_u), mv1[p * 2 + 0], ha1);
            ha0 = __hfma2(*reinterpret_cast<const __half2*>(&h1_u), mv0[p * 2 + 1], ha0);
            ha1 = __hfma2(*reinterpret_cast<const __half2*>(&h3_u), mv1[p * 2 + 1], ha1);
        }
        const float2 f0 = __half22float2(ha0);
        const float2 f1 = __half22float2(ha1);
        acc = (f0.x + f0.y) + (f1.x + f1.y);
    } else {
        const __nv_bfloat162* mv0 = reinterpret_cast<const __nv_bfloat162*>(&m0);
        const __nv_bfloat162* mv1 = reinterpret_cast<const __nv_bfloat162*>(&m1);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] & 0xFFFFu));
            const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] >> 16));
            const float2 mf0 = __bfloat1622float2(mv0[p * 2 + 0]);
            const float2 mf1 = __bfloat1622float2(mv0[p * 2 + 1]);
            acc = fmaf(wf0.x, mf0.x, fmaf(wf0.y, mf0.y, fmaf(wf1.x, mf1.x, fmaf(wf1.y, mf1.y, acc))));
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[4 + p] & 0xFFFFu));
            const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[4 + p] >> 16));
            const float2 mf0 = __bfloat1622float2(mv1[p * 2 + 0]);
            const float2 mf1 = __bfloat1622float2(mv1[p * 2 + 1]);
            acc = fmaf(wf0.x, mf0.x, fmaf(wf0.y, mf0.y, fmaf(wf1.x, mf1.x, fmaf(wf1.y, mf1.y, acc))));
        }
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4, 8);
    float contrib = 0.0f;
    if (k8 == 0) {
        const float gate = 1.0f / (1.0f + __expf(-(acc * w_sc)));
        contrib = __bfloat162float(X_norm[row]) * gate;
    }
    contrib += __shfl_xor_sync(0xffffffffu, contrib, 8);
    contrib += __shfl_xor_sync(0xffffffffu, contrib, 16);
    if (lane == 0) Y_out[ch] = __float2bfloat16(contrib * 0.25f);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// ============================================================================
// Wave Z4a-Salvage HC-2v2 (`OPTC_Z4S_HC_FUSED_170`):
//   Exact `170`-CTA 1-wave coalesced fused `W_down + W_up` (`1.00` CTA/SM on RTX 5090):
//     - Phase 1 (`W_down` + `W_inj`): `76` 1-row `W_down` (`bx=0..75`) + `90` 2-row
//       `W_down` (`bx=76..165`) + `4` `W_inj` (`bx=166..169`) = exact `170` CTAs, `256` rows.
//       Pre-PDL cold `W_down` + `W_down_sc` loads; `red.release.gpu` on single 128B-padded
//       `g_hc_z4s_chunk_done[0]` (reset by CTA 0 of `ST0` after PDL sync -> 0 exit atomics!).
//     - Phase 2 (`W_up`): **100% coalesced `k8 = lane & 7, s = lane >> 3`** (each warp `w`
//       owns channels `ch_base + w` and `ch_base + 8 + w` if `< n_ch` -> ZERO `sh_up`,
//       ZERO Phase-2 epilogue, 576B total SMEM!).
//       * Warps `1..7` prefetch BOTH `W_up` (`wp0, wp1`) AND `W_up_sc` (`w_sc0, w_sc1`)
//         immediately after Phase-1 `__syncthreads()`; warp 0 prefetches its own right after
//         `red.release.gpu`, then ONLY `lane == 0` of warp 0 spins `ld.relaxed.gpu.global.u32`
//         (0 `nanosleep`!), `__syncwarp()`, 1 warp-coalesced `ld.acquire.gpu.global.u32`
//         (formal PTX-MCM happens-before!), and 1 coalesced 512B load into `uint4 sh_m[32]`!
//     - `BALANCED_UP=true`: byte-balanced `16/9/8` ch/CTA (24..25 KB/SM, 4% max skew)
//     - `BALANCED_UP=false`: uniform `12/13` ch/CTA
//     - `USE_FP16_MDOWN=false`: 0-bit exact BF16 + FP32 FMA; `true`: scaled FP16 + unclamped `F16x2`
//     - Outgoing `cudaTriggerProgrammaticLaunchCompletion()` at end!
//     - Per-instantiation host co-residency guard (`bps * sm_count >= 170`).
// ============================================================================
template <bool USE_FP16_MDOWN, bool BALANCED_UP>
__global__ __launch_bounds__(256, 1)
void hc_fused_down_up_fp8_t1_z4s_170_pdl_kernel(
    const __nv_bfloat16* __restrict__ X_norm,     // [1, 8192]
    const uint8_t*       __restrict__ W_down_fp8, // [256, 8192]
    const float*         __restrict__ W_down_sc,  // [256]
    const __nv_bfloat16* __restrict__ W_inj,      // [4, 8192] or nullptr
    const uint8_t*       __restrict__ W_up_fp8,   // [4*2048, 256]
    const float*         __restrict__ W_up_sc,    // [4*2048]
    void*                __restrict__ M_down_raw, // [1, 256] BF16 or FP16 scratch
    float*               __restrict__ Inj_out,    // [1, 4] or nullptr
    __nv_bfloat16*       __restrict__ Y_out       // [1, 2048]
) {
    constexpr int H  = 2048;
    constexpr int H4 = 8192;
    constexpr int R  = 256;

    const int bx   = static_cast<int>(blockIdx.x); // 0..169
    const int tid  = threadIdx.x;                  // 0..255
    const int warp = tid >> 5;                     // 0..7
    const int lane = tid & 31;                     // 0..31
    const int col  = tid * 32;

    const bool is_1row = (bx < 76);
    const bool is_2row = (bx >= 76 && bx < 166);
    const bool is_inj  = (bx >= 166 && W_inj != nullptr && Inj_out != nullptr);
    const int r0 = is_1row ? bx : (76 + (bx - 76) * 2);

    // Pre-PDL: issue cold W_down / W_inj LDG.256 + W_down_sc BEFORE Stage-0 sync!
    fp8_u32x8 w0{}, w1{};
    float dsc0 = 0.0f, dsc1 = 0.0f;
    if (is_1row) {
        w0 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0) * H4 + col);
        if (tid == 0) dsc0 = __ldg(W_down_sc + r0);
    } else if (is_2row) {
        w0 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0)     * H4 + col);
        w1 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0 + 1) * H4 + col);
        if (tid == 0) {
            dsc0 = __ldg(W_down_sc + r0);
            dsc1 = __ldg(W_down_sc + r0 + 1);
        }
    } else if (is_inj) {
        const int ir = bx - 166;
        w0 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col);
        w1 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col + 16);
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    // Total SMEM = 64B + 512B = 576 bytes (0B sh_up!)
    __shared__ float sh_red[2][8];
    __shared__ uint4 sh_m[32];

    // Phase 1: W_down / W_inj compute & release arrival on g_hc_z4s_chunk_done[0]
    if (is_1row || is_2row || is_inj) {
        const fp8_u32x8 x0 = fp8_r3_ld256_256b(X_norm + col);
        const fp8_u32x8 x1 = fp8_r3_ld256_256b(X_norm + col + 16);
        const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

        if (is_1row) {
            const uint32_t wu0[8] = {w0.x0, w0.x1, w0.x2, w0.x3, w0.x4, w0.x5, w0.x6, w0.x7};
            float acc0 = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 xf0 = __bfloat1622float2(xv0[p * 2 + 0]), xf1 = __bfloat1622float2(xv0[p * 2 + 1]);
                const float2 w0a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[p] & 0xFFFFu));
                const float2 w0b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[p] >> 16));
                acc0 = fmaf(w0a.x, xf0.x, fmaf(w0a.y, xf0.y, fmaf(w0b.x, xf1.x, fmaf(w0b.y, xf1.y, acc0))));
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 xf0 = __bfloat1622float2(xv1[p * 2 + 0]), xf1 = __bfloat1622float2(xv1[p * 2 + 1]);
                const float2 w0a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[4 + p] & 0xFFFFu));
                const float2 w0b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[4 + p] >> 16));
                acc0 = fmaf(w0a.x, xf0.x, fmaf(w0a.y, xf0.y, fmaf(w0b.x, xf1.x, fmaf(w0b.y, xf1.y, acc0))));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
            if (lane == 0) sh_red[0][warp] = acc0;
            __syncthreads();
            if (warp == 0) {
                float v0 = (lane < 8) ? sh_red[0][lane] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) v0 += __shfl_down_sync(0xffffffffu, v0, o);
                if (lane == 0) {
                    const float s0   = v0 * dsc0 * 0.25f;
                    const float silu = s0 / (1.0f + __expf(-s0));
                    if constexpr (USE_FP16_MDOWN) {
                        const float sc = fmaxf(-65504.0f, fminf(65504.0f, silu * kHcZ4sMdownFp16Scale));
                        reinterpret_cast<__half*>(M_down_raw)[r0] = __float2half_rn(sc);
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(M_down_raw)[r0] = __float2bfloat16(silu);
                    }
                    uint32_t* done_ptr = &g_hc_z4s_chunk_done[0];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(done_ptr) : "memory");
#else
                    __threadfence();
                    atomicAdd(done_ptr, 1u);
#endif
                }
            }
        } else if (is_2row) {
            const uint32_t wu0[8] = {w0.x0, w0.x1, w0.x2, w0.x3, w0.x4, w0.x5, w0.x6, w0.x7};
            const uint32_t wu1[8] = {w1.x0, w1.x1, w1.x2, w1.x3, w1.x4, w1.x5, w1.x6, w1.x7};
            float acc0 = 0.0f, acc1 = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 xf0 = __bfloat1622float2(xv0[p * 2 + 0]), xf1 = __bfloat1622float2(xv0[p * 2 + 1]);
                const float2 w0a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[p] & 0xFFFFu));
                const float2 w0b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[p] >> 16));
                const float2 w1a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu1[p] & 0xFFFFu));
                const float2 w1b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu1[p] >> 16));
                acc0 = fmaf(w0a.x, xf0.x, fmaf(w0a.y, xf0.y, fmaf(w0b.x, xf1.x, fmaf(w0b.y, xf1.y, acc0))));
                acc1 = fmaf(w1a.x, xf0.x, fmaf(w1a.y, xf0.y, fmaf(w1b.x, xf1.x, fmaf(w1b.y, xf1.y, acc1))));
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 xf0 = __bfloat1622float2(xv1[p * 2 + 0]), xf1 = __bfloat1622float2(xv1[p * 2 + 1]);
                const float2 w0a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[4 + p] & 0xFFFFu));
                const float2 w0b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[4 + p] >> 16));
                const float2 w1a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu1[4 + p] & 0xFFFFu));
                const float2 w1b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu1[4 + p] >> 16));
                acc0 = fmaf(w0a.x, xf0.x, fmaf(w0a.y, xf0.y, fmaf(w0b.x, xf1.x, fmaf(w0b.y, xf1.y, acc0))));
                acc1 = fmaf(w1a.x, xf0.x, fmaf(w1a.y, xf0.y, fmaf(w1b.x, xf1.x, fmaf(w1b.y, xf1.y, acc1))));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
                acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
            }
            if (lane == 0) { sh_red[0][warp] = acc0; sh_red[1][warp] = acc1; }
            __syncthreads();
            if (warp == 0) {
                float v0 = (lane < 8) ? sh_red[0][lane] : 0.0f;
                float v1 = (lane < 8) ? sh_red[1][lane] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    v0 += __shfl_down_sync(0xffffffffu, v0, o);
                    v1 += __shfl_down_sync(0xffffffffu, v1, o);
                }
                if (lane == 0) {
                    const float s0    = v0 * dsc0 * 0.25f;
                    const float s1    = v1 * dsc1 * 0.25f;
                    const float silu0 = s0 / (1.0f + __expf(-s0));
                    const float silu1 = s1 / (1.0f + __expf(-s1));
                    if constexpr (USE_FP16_MDOWN) {
                        const float sc0 = fmaxf(-65504.0f, fminf(65504.0f, silu0 * kHcZ4sMdownFp16Scale));
                        const float sc1 = fmaxf(-65504.0f, fminf(65504.0f, silu1 * kHcZ4sMdownFp16Scale));
                        reinterpret_cast<__half*>(M_down_raw)[r0]     = __float2half_rn(sc0);
                        reinterpret_cast<__half*>(M_down_raw)[r0 + 1] = __float2half_rn(sc1);
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(M_down_raw)[r0]     = __float2bfloat16(silu0);
                        reinterpret_cast<__nv_bfloat16*>(M_down_raw)[r0 + 1] = __float2bfloat16(silu1);
                    }
                    uint32_t* done_ptr = &g_hc_z4s_chunk_done[0];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(done_ptr) : "memory");
#else
                    __threadfence();
                    atomicAdd(done_ptr, 1u);
#endif
                }
            }
        } else {
            const __nv_bfloat162* wv0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
            const __nv_bfloat162* wv1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 xf = __bfloat1622float2(xv0[j]), wf = __bfloat1622float2(wv0[j]);
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 xf = __bfloat1622float2(xv1[j]), wf = __bfloat1622float2(wv1[j]);
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
            if (lane == 0) sh_red[0][warp] = acc;
            __syncthreads();
            if (warp == 0) {
                float v = (lane < 8) ? sh_red[0][lane] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (lane == 0) Inj_out[bx - 166] = v * 0.25f;
            }
        }
    }

    // Phase 2: Per-CTA W_up channel partition (sum across 170 CTAs == 2048)
    int ch_base = 0, n_ch = 0;
    if constexpr (BALANCED_UP) {
        if (bx < 76) {
            n_ch = 16;
            ch_base = bx * 16;
        } else if (bx < 156) {
            n_ch = 9;
            ch_base = 1216 + (bx - 76) * 9;
        } else {
            n_ch = 8;
            ch_base = 1936 + (bx - 156) * 8;
        }
    } else {
        if (bx < 8) {
            n_ch = 13;
            ch_base = bx * 13;
        } else {
            n_ch = 12;
            ch_base = 104 + (bx - 8) * 12;
        }
    }

    // PREFETCH_UP: 100% coalesced k8=lane&7 W_up LDG.256 + cold W_up_sc BEFORE polling!
    // Warps 1..7 issue these immediately while warp 0 finishes Phase-1 SiLU + red.release!
    const int s    = lane >> 3; // 0..3
    const int k8   = lane & 7;  // 0..7
    const float sc_mul = USE_FP16_MDOWN ? kHcZ4sMdownFp16InvScale : 1.0f;
    const int ch0  = ch_base + warp;
    const int row0 = s * H + ch0;
    const fp8_u32x8 wp0 = fp8_r3_ldg256_evict(W_up_fp8 + static_cast<size_t>(row0) * R + k8 * 32);
    const float w_sc0   = (k8 == 0) ? (__ldg(W_up_sc + row0) * sc_mul) : 0.0f;

    const bool has_p1 = (warp + 8 < n_ch);
    const int ch1  = ch_base + 8 + warp;
    const int row1 = s * H + ch1;
    fp8_u32x8 wp1{};
    float w_sc1 = 0.0f;
    if (has_p1) {
        wp1   = fp8_r3_ldg256_evict(W_up_fp8 + static_cast<size_t>(row1) * R + k8 * 32);
        w_sc1 = (k8 == 0) ? (__ldg(W_up_sc + row1) * sc_mul) : 0.0f;
    }

    // Formal PTX-MCM sync: ONLY lane 0 of warp 0 spins ld.relaxed.gpu (0 nanosleep, 0 L1 flush!),
    // then 1 warp-coalesced ld.acquire.gpu + 1 coalesced 512B L2 load of M_down into sh_m[32]!
    if (warp == 0) {
        const uint32_t* done_ptr = &g_hc_z4s_chunk_done[0];
        if (lane == 0) {
            while (true) {
                uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(done_ptr));
#else
                v = __ldcg(done_ptr);
#endif
                if (v >= 166u) break;
            }
        }
        __syncwarp();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        uint32_t acq_val;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(acq_val) : "l"(done_ptr) : "memory");
        const uint4* mp = reinterpret_cast<const uint4*>(M_down_raw);
        uint4 mv;
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(mv.x), "=r"(mv.y), "=r"(mv.z), "=r"(mv.w) : "l"(mp + lane));
        sh_m[lane] = mv;
#else
        __threadfence();
        sh_m[lane] = __ldcg(reinterpret_cast<const uint4*>(M_down_raw) + lane);
#endif
    }
    __syncthreads();

    // Load 64B M_down[k8*32 .. +31] once from 1-cycle SMEM and reuse across Pass 0 & Pass 1!
    const uint4 mq[4] = {
        sh_m[k8 * 4 + 0], sh_m[k8 * 4 + 1], sh_m[k8 * 4 + 2], sh_m[k8 * 4 + 3]
    };

    auto eval_wup_channel = [&](const fp8_u32x8& wv, float w_sc, int row, int ch) {
        const uint32_t wu[8] = {wv.x0, wv.x1, wv.x2, wv.x3, wv.x4, wv.x5, wv.x6, wv.x7};
        float acc = 0.0f;
        if constexpr (USE_FP16_MDOWN) {
            const __half2* mv = reinterpret_cast<const __half2*>(mq);
            __half2 ha0 = __float2half2_rn(0.0f);
            __half2 ha1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t h0_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[p] & 0xFFFFu));
                const uint32_t h1_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[p] >> 16));
                const uint32_t h2_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[4 + p] & 0xFFFFu));
                const uint32_t h3_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[4 + p] >> 16));
                ha0 = __hfma2(*reinterpret_cast<const __half2*>(&h0_u), mv[p * 2 + 0], ha0);
                ha1 = __hfma2(*reinterpret_cast<const __half2*>(&h2_u), mv[8 + p * 2 + 0], ha1);
                ha0 = __hfma2(*reinterpret_cast<const __half2*>(&h1_u), mv[p * 2 + 1], ha0);
                ha1 = __hfma2(*reinterpret_cast<const __half2*>(&h3_u), mv[8 + p * 2 + 1], ha1);
            }
            const float2 f0 = __half22float2(ha0);
            const float2 f1 = __half22float2(ha1);
            acc = (f0.x + f0.y) + (f1.x + f1.y);
        } else {
            const __nv_bfloat162* mv = reinterpret_cast<const __nv_bfloat162*>(mq);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] & 0xFFFFu));
                const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] >> 16));
                const float2 mf0 = __bfloat1622float2(mv[p * 2 + 0]);
                const float2 mf1 = __bfloat1622float2(mv[p * 2 + 1]);
                acc = fmaf(wf0.x, mf0.x, fmaf(wf0.y, mf0.y, fmaf(wf1.x, mf1.x, fmaf(wf1.y, mf1.y, acc))));
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[4 + p] & 0xFFFFu));
                const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[4 + p] >> 16));
                const float2 mf0 = __bfloat1622float2(mv[8 + p * 2 + 0]);
                const float2 mf1 = __bfloat1622float2(mv[8 + p * 2 + 1]);
                acc = fmaf(wf0.x, mf0.x, fmaf(wf0.y, mf0.y, fmaf(wf1.x, mf1.x, fmaf(wf1.y, mf1.y, acc))));
            }
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1, 8);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2, 8);
        acc += __shfl_xor_sync(0xffffffffu, acc, 4, 8);
        float contrib = 0.0f;
        if (k8 == 0) {
            const float gate = 1.0f / (1.0f + __expf(-(acc * w_sc)));
            contrib = __bfloat162float(X_norm[row]) * gate;
        }
        contrib += __shfl_xor_sync(0xffffffffu, contrib, 8);
        contrib += __shfl_xor_sync(0xffffffffu, contrib, 16);
        if (lane == 0) Y_out[ch] = __float2bfloat16(contrib * 0.25f);
    };

    eval_wup_channel(wp0, w_sc0, row0, ch0);
    if (has_p1) {
        eval_wup_channel(wp1, w_sc1, row1, ch1);
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <bool USE_FP16_MDOWN, bool BALANCED_UP>
inline bool hc_z4s_fused_170_coresident() noexcept {
    static const bool ok = []() -> bool {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int sm_cnt = 0;
        if (cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm_cnt <= 0) {
            return false;
        }
        int bps = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &bps, hc_fused_down_up_fp8_t1_z4s_170_pdl_kernel<USE_FP16_MDOWN, BALANCED_UP>, 256, 0) != cudaSuccess || bps <= 0) {
            return false;
        }
        return (bps * sm_cnt) >= 170;
    }();
    return ok;
}

template <bool DO_WRITEBACK>
inline void launch_hc_dynamic_fp8_t1_y1_pdl(
    __nv_bfloat16*        X,
    const __nv_bfloat16*  block_out,
    const float*          prev_inj,
    const float*          gamma,
    const optc::HcMatrixView& W_down,
    const optc::HcMatrixView& W_up,
    const __nv_bfloat16*  W_inj,
    __nv_bfloat16*        X_norm_tmp,
    __nv_bfloat16*        M_down_tmp,
    float*                Inj_out,
    __nv_bfloat16*        Y_out,
    int H, cudaStream_t st
) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    const bool has_inj = (W_inj != nullptr && Inj_out != nullptr);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.stream   = st;
    cfg.attrs    = attr;
    cfg.numAttrs = 1;

    // HC-2v2 (`OPTC_Z4S_HC_FUSED_170`, default ON = 1 [UNI_BF16]): 170-CTA 1-wave coalesced fused W_down+W_up
    //   1 = 12/13 uniform BF16 exact,  2 = 12/13 uniform FP16 F16x2,
    //   3 = 16/9/8 balanced BF16 exact, 4 = 16/9/8 balanced FP16 F16x2
    const int fused_mode = (H == 2048) ? optc_z4s_hc_fused_170_mode() : 0;
    if (fused_mode > 0) {
        auto try_fused = [&](auto fp16_tag, auto bal_tag) -> bool {
            constexpr bool USE_FP16 = decltype(fp16_tag)::value;
            constexpr bool BAL_UP   = decltype(bal_tag)::value;
            if (!hc_z4s_fused_170_coresident<USE_FP16, BAL_UP>()) return false;
            cfg.gridDim  = dim3(4, 1, 1);
            cfg.blockDim = dim3(256, 1, 1);
            (void)cudaLaunchKernelEx(&cfg, hc_wb_rms_t1_y1_pdl_kernel<DO_WRITEBACK, true>,
                X, block_out, prev_inj, gamma, X_norm_tmp, 1e-6f);
            cfg.gridDim  = dim3(170, 1, 1);
            cfg.blockDim = dim3(256, 1, 1);
            (void)cudaLaunchKernelEx(&cfg, hc_fused_down_up_fp8_t1_z4s_170_pdl_kernel<USE_FP16, BAL_UP>,
                X_norm_tmp, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                W_up.fp8, W_up.fp8_sc, static_cast<void*>(M_down_tmp),
                has_inj ? Inj_out : nullptr, Y_out);
            return true;
        };
        bool launched = false;
        if      (fused_mode == 1) launched = try_fused(std::false_type{}, std::false_type{});
        else if (fused_mode == 2) launched = try_fused(std::true_type{},  std::false_type{});
        else if (fused_mode == 3) launched = try_fused(std::false_type{}, std::true_type{});
        else                      launched = try_fused(std::true_type{},  std::true_type{});
        if (launched) return;
    }

    cfg.gridDim  = dim3(4, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    (void)cudaLaunchKernelEx(&cfg, hc_wb_rms_t1_y1_pdl_kernel<DO_WRITEBACK, false>,
        X, block_out, prev_inj, gamma, X_norm_tmp, 1e-6f);

    // HC-3 (`OPTC_Z4S_HC_FP16_340`): 340-CTA balanced ST2_UP (FP16 F16x2 or BF16 exact) + 260/170 ST1_DOWN
    //   1 = 260x256T FP16 + 340-CTA F16x2, 2 = 260x256T BF16 + 340-CTA BF16 exact,
    //   3 = 170x256T 1-wave FP16 + 340-CTA F16x2, 4 = 170x256T 1-wave BF16 + 340-CTA BF16 exact
    const int fp16_340_mode = (H == 2048) ? optc_z4s_hc_fp16_340_mode() : 0;
    if (fp16_340_mode > 0) {
        if (fp16_340_mode == 1) {
            __half* m_fp16 = reinterpret_cast<__half*>(M_down_tmp);
            cfg.gridDim  = dim3(has_inj ? 260u : 256u, 1, 1);
            cfg.blockDim = dim3(256, 1, 1);
            (void)cudaLaunchKernelEx(&cfg, hc_down_inj_fp8_t1_z4s_260x256_fp16_pdl_kernel,
                X_norm_tmp, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr, m_fp16, has_inj ? Inj_out : nullptr);
            cfg.gridDim  = dim3(340, 1, 1);
            cfg.blockDim = dim3(224, 1, 1);
            (void)cudaLaunchKernelEx(&cfg, hc_up_mix_fp8_t1_z4s_340_pdl_kernel<true>,
                static_cast<const void*>(m_fp16), W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, H);
        } else if (fp16_340_mode == 2) {
            cfg.gridDim  = dim3(has_inj ? 260u : 256u, 1, 1);
            cfg.blockDim = dim3(256, 1, 1);
            (void)cudaLaunchKernelEx(&cfg, hc_down_inj_fp8_t1_z4s_260_mid_pdl_kernel,
                X_norm_tmp, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr, M_down_tmp, has_inj ? Inj_out : nullptr);
            cfg.gridDim  = dim3(340, 1, 1);
            cfg.blockDim = dim3(224, 1, 1);
            (void)cudaLaunchKernelEx(&cfg, hc_up_mix_fp8_t1_z4s_340_pdl_kernel<false>,
                static_cast<const void*>(M_down_tmp), W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, H);
        } else if (fp16_340_mode == 3) {
            cfg.gridDim  = dim3(has_inj ? 170u : 166u, 1, 1);
            cfg.blockDim = dim3(256, 1, 1);
            (void)cudaLaunchKernelEx(&cfg, hc_down_inj_fp8_t1_z4s_170x256_pdl_kernel<true>,
                X_norm_tmp, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr, static_cast<void*>(M_down_tmp), has_inj ? Inj_out : nullptr);
            cfg.gridDim  = dim3(340, 1, 1);
            cfg.blockDim = dim3(224, 1, 1);
            (void)cudaLaunchKernelEx(&cfg, hc_up_mix_fp8_t1_z4s_340_pdl_kernel<true>,
                static_cast<const void*>(M_down_tmp), W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, H);
        } else {
            cfg.gridDim  = dim3(has_inj ? 170u : 166u, 1, 1);
            cfg.blockDim = dim3(256, 1, 1);
            (void)cudaLaunchKernelEx(&cfg, hc_down_inj_fp8_t1_z4s_170x256_pdl_kernel<false>,
                X_norm_tmp, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr, static_cast<void*>(M_down_tmp), has_inj ? Inj_out : nullptr);
            cfg.gridDim  = dim3(340, 1, 1);
            cfg.blockDim = dim3(224, 1, 1);
            (void)cudaLaunchKernelEx(&cfg, hc_up_mix_fp8_t1_z4s_340_pdl_kernel<false>,
                static_cast<const void*>(M_down_tmp), W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, H);
        }
        return;
    }

    // HC-4 (`OPTC_Z4S_HC_MID_PDL`) vs exact Wave Z4a (`OPTC_Z4A_HC_T1_260`) vs Y1c 132-CTA fallback
    const bool use_mid_pdl = optc_z4s_hc_mid_pdl();
    if (optc_hc_t1_z4a_260()) {
        cfg.gridDim  = dim3(has_inj ? 260u : 256u, 1, 1);
        cfg.blockDim = dim3(256, 1, 1);
        if (use_mid_pdl) {
            (void)cudaLaunchKernelEx(&cfg, hc_down_inj_fp8_t1_z4s_260_mid_pdl_kernel,
                X_norm_tmp, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr, M_down_tmp, has_inj ? Inj_out : nullptr);
        } else {
            (void)cudaLaunchKernelEx(&cfg, hc_down_inj_fp8_t1_z4a_260_pdl_kernel,
                X_norm_tmp, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr, M_down_tmp, has_inj ? Inj_out : nullptr);
        }
    } else {
        cfg.gridDim  = dim3(has_inj ? 132u : 128u, 1, 1);
        cfg.blockDim = dim3(256, 1, 1);
        (void)cudaLaunchKernelEx(&cfg, hc_down_inj_fp8_t1_y1_pdl_kernel,
            X_norm_tmp, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr, M_down_tmp, has_inj ? Inj_out : nullptr);
    }

    cfg.gridDim  = dim3(static_cast<unsigned int>(H / 4), 1, 1);
    cfg.blockDim = dim3(128, 1, 1);
    if (use_mid_pdl) {
        (void)cudaLaunchKernelEx(&cfg, hc_up_mix_fp8_t1_z4s_out_pdl_kernel,
            M_down_tmp, W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, H);
    } else {
        (void)cudaLaunchKernelEx(&cfg, hc_up_mix_fp8_t1_y1_pdl_kernel,
            M_down_tmp, W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, H);
    }
#else
    (void)X; (void)block_out; (void)prev_inj; (void)gamma; (void)W_down; (void)W_up;
    (void)W_inj; (void)X_norm_tmp; (void)M_down_tmp; (void)Inj_out; (void)Y_out; (void)H; (void)st;
#endif
}

inline bool optc_d1c_hc_batch64() noexcept {
    static const bool v = optc_d1c_parse_env_bool("OPTC_QWEN4_D1C_HC_BATCH64", true);
    return v;
}

// Phase 2 D1c Iter-2: Fused WB + InvRMS + W_inj + Inline 1x X*gamma->FP8 Pre-Quantizer (H==2048, T<=64)
//   - Eliminates 8x redundant X BF16 loads, gamma loads, and FP8 quantization across r_blk=0..7 in hc_down!
//   - Writes L2-hot `X_fp8[T, 8192]` (512 KiB) + `X_sc[T, 128]` (32 KiB) into existing `dHcNorm` (0 B extra VRAM!).
template <bool DO_WRITEBACK, bool HAS_INJ>
__global__ __launch_bounds__(256, 2)
void hc_wb_invrms_inj_quant_fp8_b64_kernel(
    __nv_bfloat16*       __restrict__ X,           // [T_cur, 8192]
    const __nv_bfloat16* __restrict__ block_out,   // [T_cur, 2048]
    const float*         __restrict__ prev_inj,    // [T_cur, 4]
    const float*         __restrict__ gamma,       // [8192]
    const __nv_bfloat16* __restrict__ W_inj,       // [4, 8192]
    float*               __restrict__ inv_rms_out, // [T_cur, 4]
    float*               __restrict__ Inj_out,     // [T_cur, 4]
    uint8_t*             __restrict__ X_fp8_out,   // [T_cur, 8192]
    float*               __restrict__ X_sc_out,    // [T_cur, 128]
    int T_cur, float eps = 1e-6f
) {
    constexpr int H  = 2048;
    constexpr int H4 = 8192;
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T_cur) return;

    const int tid  = threadIdx.x; // 0..255 -> i = tid * 8 (8 threads per 64-col block!)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int i    = tid * 8;
    __shared__ float sm[4][8];

    float ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 braw_reg = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (DO_WRITEBACK) {
        const float4 p4 = *reinterpret_cast<const float4*>(prev_inj + static_cast<size_t>(t) * 4);
        ws[0] = 2.0f / (1.0f + __expf(-p4.x));
        ws[1] = 2.0f / (1.0f + __expf(-p4.y));
        ws[2] = 2.0f / (1.0f + __expf(-p4.z));
        ws[3] = 2.0f / (1.0f + __expf(-p4.w));
        braw_reg = *reinterpret_cast<const uint4*>(block_out + static_cast<size_t>(t) * H + i);
    }

    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&braw_reg);

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        __nv_bfloat16* xr = X + (static_cast<size_t>(t) * 4 + s) * H;
        uint4 xraw = *reinterpret_cast<const uint4*>(xr + i);
        auto* xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
        float ss = 0.0f;
        float x0, x1, x2, x3, x4, x5, x6, x7;
        if constexpr (DO_WRITEBACK) {
            const float w_s = ws[s];
            const float2 xf0 = __bfloat1622float2(xv[0]), bf0 = __bfloat1622float2(bv[0]);
            const float2 xf1 = __bfloat1622float2(xv[1]), bf1 = __bfloat1622float2(bv[1]);
            const float2 xf2 = __bfloat1622float2(xv[2]), bf2 = __bfloat1622float2(bv[2]);
            const float2 xf3 = __bfloat1622float2(xv[3]), bf3 = __bfloat1622float2(bv[3]);
            x0 = __bfloat162float(__float2bfloat16(xf0.x + bf0.x * w_s));
            x1 = __bfloat162float(__float2bfloat16(xf0.y + bf0.y * w_s));
            x2 = __bfloat162float(__float2bfloat16(xf1.x + bf1.x * w_s));
            x3 = __bfloat162float(__float2bfloat16(xf1.y + bf1.y * w_s));
            x4 = __bfloat162float(__float2bfloat16(xf2.x + bf2.x * w_s));
            x5 = __bfloat162float(__float2bfloat16(xf2.y + bf2.y * w_s));
            x6 = __bfloat162float(__float2bfloat16(xf3.x + bf3.x * w_s));
            x7 = __bfloat162float(__float2bfloat16(xf3.y + bf3.y * w_s));
            xv[0] = __floats2bfloat162_rn(x0, x1);
            xv[1] = __floats2bfloat162_rn(x2, x3);
            xv[2] = __floats2bfloat162_rn(x4, x5);
            xv[3] = __floats2bfloat162_rn(x6, x7);
            *reinterpret_cast<uint4*>(xr + i) = xraw;
        } else {
            const float2 xf0 = __bfloat1622float2(xv[0]);
            const float2 xf1 = __bfloat1622float2(xv[1]);
            const float2 xf2 = __bfloat1622float2(xv[2]);
            const float2 xf3 = __bfloat1622float2(xv[3]);
            x0 = xf0.x; x1 = xf0.y; x2 = xf1.x; x3 = xf1.y;
            x4 = xf2.x; x5 = xf2.y; x6 = xf3.x; x7 = xf3.y;
        }
        ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3,
             fmaf(x4, x4, fmaf(x5, x5, fmaf(x6, x6, x7 * x7)))))));

        // Load gamma once and quantize X * gamma -> FP8 (exact 1/1.75 HOIST_FP16 scaling!) while reducing inv_rms!
        const float* gr = gamma + static_cast<size_t>(s) * H + i;
        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gr));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gr + 4));
        const float v0 = x0 * g0.x, v1 = x1 * g0.y, v2 = x2 * g0.z, v3 = x3 * g0.w;
        const float v4 = x4 * g1.x, v5 = x5 * g1.y, v6 = x6 * g1.z, v7 = x7 * g1.w;
        float amax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                           fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
        const float sc     = fmaxf(amax * (1.0f / 1.75f), 1e-12f);
        const float inv_sc = 1.0f / sc;
        uint2 q2;
        q2.x = fp8_f32x4_to_e4m3x4_u32(v0 * inv_sc, v1 * inv_sc, v2 * inv_sc, v3 * inv_sc);
        q2.y = fp8_f32x4_to_e4m3x4_u32(v4 * inv_sc, v5 * inv_sc, v6 * inv_sc, v7 * inv_sc);
        const int k_off = s * H + i;
        *reinterpret_cast<uint2*>(X_fp8_out + static_cast<size_t>(t) * H4 + k_off) = q2;
        if ((tid & 7) == 0) {
            X_sc_out[static_cast<size_t>(t) * 128 + (k_off >> 6)] = sc;
        }

        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) sm[s][warp] = ss;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sm[s][tid] : 0.0f;
            v += __shfl_down_sync(0xffffffffu, v, 4);
            v += __shfl_down_sync(0xffffffffu, v, 2);
            v += __shfl_down_sync(0xffffffffu, v, 1);
            if (tid == 0) {
                const float ir = rsqrtf(v * (1.0f / 2048.0f) + eps);
                sm[s][0] = ir;
                inv_rms_out[static_cast<size_t>(t) * 4 + s] = ir;
            }
        }
        __syncthreads();

        if constexpr (HAS_INJ) {
            const float inv = sm[s][0];
            const float2 f0 = __bfloat1622float2(__floats2bfloat162_rn(v0 * inv, v1 * inv));
            const float2 f1 = __bfloat1622float2(__floats2bfloat162_rn(v2 * inv, v3 * inv));
            const float2 f2 = __bfloat1622float2(__floats2bfloat162_rn(v4 * inv, v5 * inv));
            const float2 f3 = __bfloat1622float2(__floats2bfloat162_rn(v6 * inv, v7 * inv));
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(r) * H4 + k_off));
                const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                const float2 w0 = __bfloat1622float2(wv[0]);
                const float2 w1 = __bfloat1622float2(wv[1]);
                const float2 w2 = __bfloat1622float2(wv[2]);
                const float2 w3 = __bfloat1622float2(wv[3]);
                inj_acc[r] = fmaf(f0.x, w0.x, fmaf(f0.y, w0.y, fmaf(f1.x, w1.x, fmaf(f1.y, w1.y,
                             fmaf(f2.x, w2.x, fmaf(f2.y, w2.y, fmaf(f3.x, w3.x, fmaf(f3.y, w3.y, inj_acc[r]))))))));
            }
        }
    }

    if constexpr (HAS_INJ) {
        __shared__ float sm_inj[4][8];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float v = inj_acc[r];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) sm_inj[r][warp] = v;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += sm_inj[tid][w];
            Inj_out[static_cast<size_t>(t) * 4 + tid] = sum * 0.25f;
        }
    }
}

// Phase 2 D1c Iter-2: Pure Pre-Quantized 128-CTA FP8 HC Down (grid = (8 R-tiles x 16 SK) = 128 CTAs!)
//   - ZERO X BF16 loads, ZERO gamma loads, ZERO FP8 quantization -> pure cp.async W + cp.async X_fp8 + m16n8k32.f16!
__global__ __launch_bounds__(128, 4)
void hc_down_r32_sk16_preq_fp8_b64_kernel(
    const uint8_t*       __restrict__ X_fp8,        // [T_cur, 8192] E4M3FN (L2-hot!)
    const float*         __restrict__ X_sc,         // [T_cur, 128] FP32
    const float*         __restrict__ inv_rms,      // [T_cur, 4] FP32
    const uint8_t*       __restrict__ W_down_fp8,   // [256, 8192] E4M3FN
    const float*         __restrict__ W_down_sc,    // [256] FP32
    __nv_bfloat16*       __restrict__ partial_bf16, // [16, T_cur, 256] BF16
    __nv_bfloat16*       __restrict__ M_down_bf16,  // [T_cur, 256] BF16
    uint32_t*            __restrict__ sk_done,      // [8] zero-init self-resetting
    int T_cur
) {
    constexpr int H4 = 8192;
    constexpr int R  = 256;
    constexpr int SK = 16;

    const int r_blk  = static_cast<int>(blockIdx.x);
    const int sk     = static_cast<int>(blockIdx.y);
    const int r_base = r_blk * 32;
    const int k_beg  = sk * 512;
    const int k_end  = k_beg + 512;
    const int ep_st  = sk >> 2;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wn   = warp >> 1;
    const int wt   = warp & 1;
    const int lane = tid & 31;

    union alignas(16) ShMem {
        uint8_t       w[2][32][64];
        __nv_bfloat16 out[64][32];
    };
    __shared__ alignas(16) ShMem   sh;
    __shared__ alignas(16) uint8_t sh_xq[2][64][64];
    __shared__ alignas(16) float   sh_xsc[2][64];
    __shared__ alignas(16) float   sh_ir[64];
    __shared__ int                 sh_is_last;

    if (tid < 64) {
        sh_ir[tid] = (tid < T_cur) ? inv_rms[static_cast<size_t>(tid) * 4 + ep_st] : 0.0f;
    }

    float tot[4][4];
    #pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
        tot[tm][0] = tot[tm][1] = tot[tm][2] = tot[tm][3] = 0.0f;
    }

    const int w_r   = tid >> 2; // 0..31
    const int w_c16 = tid & 3;  // 0..3
    const int w_sc  = w_c16 ^ ((w_r >> 1) & 3);
    const int xr0   = w_r;
    const int xr1   = w_r + 32;
    const int x_sc0 = w_c16 ^ ((xr0 >> 1) & 3);
    const int x_sc1 = w_c16 ^ ((xr1 >> 1) & 3);
    const int sb0   = (xr0 < T_cur) ? 16 : 0;
    const int sb1   = (xr1 < T_cur) ? 16 : 0;
    const int xr0_s = (xr0 < T_cur) ? xr0 : 0;
    const int xr1_s = (xr1 < T_cur) ? xr1 : 0;

    auto issue_stage = [&](int stage, int k0) {
        fp8_cp_async_cg_16(
            &sh.w[stage][w_r][w_sc << 4],
            W_down_fp8 + static_cast<size_t>(r_base + w_r) * H4 + k0 + (w_c16 << 4));
        fp8_cp_async_cg_16_l2_256b_pred(
            &sh_xq[stage][xr0][x_sc0 << 4],
            X_fp8 + static_cast<size_t>(xr0_s) * H4 + k0 + (w_c16 << 4), sb0);
        fp8_cp_async_cg_16_l2_256b_pred(
            &sh_xq[stage][xr1][x_sc1 << 4],
            X_fp8 + static_cast<size_t>(xr1_s) * H4 + k0 + (w_c16 << 4), sb1);
        fp8_cp_async_commit();
        if (tid < 64) {
            sh_xsc[stage][tid] = (tid < T_cur) ? __ldg(X_sc + static_cast<size_t>(tid) * 128 + (k0 >> 6)) : 0.0f;
        }
    };

    issue_stage(0, k_beg);
    fp8_cp_async_wait<0>();
    __syncthreads();

    const int wr_loc = wn * 16 + (lane & 15);
    const int c16_a0 = (lane >> 4);
    const int c16_a1 = 2 + c16_a0;
    const int c16_b0 = (lane >> 3) & 1;
    const int c16_b1 = 2 + c16_b0;

    int cur = 0;
    #pragma unroll 1
    for (int k0 = k_beg; k0 < k_end; k0 += 64) {
        const int nxt = cur ^ 1;
        const int kn  = k0 + 64;
        if (kn < k_end) issue_stage(nxt, kn);

        float xs0[4], xs1[4];
        uint32_t b0_0[4], b1_0[4], b0_1[4], b1_1[4];
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int lt = wt * 32 + tm * 8 + (lane & 3) * 2;
            xs0[tm] = sh_xsc[cur][lt + 0];
            xs1[tm] = sh_xsc[cur][lt + 1];
            const int xr = wt * 32 + tm * 8 + (lane & 7);
            const uint32_t ax0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr][(c16_b0 ^ ((xr >> 1) & 3)) << 4]));
            const uint32_t ax1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr][(c16_b1 ^ ((xr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_0[tm]), "=r"(b1_0[tm]) : "r"(ax0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_1[tm]), "=r"(b1_1[tm]) : "r"(ax1));
        }

        uint32_t dh0[4] = {0u, 0u, 0u, 0u};
        uint32_t dh1[4] = {0u, 0u, 0u, 0u};
        uint32_t a0, a1, a2, a3;
        const uint32_t aw0 = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sh.w[cur][wr_loc][(c16_a0 ^ ((wr_loc >> 1) & 3)) << 4]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw0));
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                : "+r"(dh0[tm]), "+r"(dh1[tm])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0[tm]), "r"(b1_0[tm]));
        }
        const uint32_t aw1 = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sh.w[cur][wr_loc][(c16_a1 ^ ((wr_loc >> 1) & 3)) << 4]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw1));
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                : "+r"(dh0[tm]), "+r"(dh1[tm])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1[tm]), "r"(b1_1[tm]));
        }
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dh0[tm]));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dh1[tm]));
            tot[tm][0] = fmaf(f01.x, xs0[tm], tot[tm][0]);
            tot[tm][1] = fmaf(f01.y, xs1[tm], tot[tm][1]);
            tot[tm][2] = fmaf(f23.x, xs0[tm], tot[tm][2]);
            tot[tm][3] = fmaf(f23.y, xs1[tm], tot[tm][3]);
        }

        if (kn < k_end) {
            fp8_cp_async_wait<0>();
            __syncthreads();
            cur = nxt;
        }
    }

    __syncthreads();
    const int g  = lane >> 2;
    const int t  = lane & 3;
    const int r0 = wn * 16 + g;
    const int r1 = r0 + 8;
    const float wsc0 = __ldg(W_down_sc + r_base + r0) * 0.25f;
    const float wsc1 = __ldg(W_down_sc + r_base + r1) * 0.25f;
    #pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
        const int lt = wt * 32 + tm * 8 + t * 2;
        const float ir0 = sh_ir[lt + 0];
        const float ir1 = sh_ir[lt + 1];
        sh.out[lt + 0][r0] = __float2bfloat16(tot[tm][0] * ir0 * wsc0);
        sh.out[lt + 1][r0] = __float2bfloat16(tot[tm][1] * ir1 * wsc0);
        sh.out[lt + 0][r1] = __float2bfloat16(tot[tm][2] * ir0 * wsc1);
        sh.out[lt + 1][r1] = __float2bfloat16(tot[tm][3] * ir1 * wsc1);
    }
    __syncthreads();

    __nv_bfloat16* p_dst = partial_bf16 + static_cast<size_t>(sk) * T_cur * R + r_base;
    const int sr0 = tid >> 2;
    const int sc0 = (tid & 3) * 8;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = sr0 + p * 32;
        if (lr < T_cur) {
            *reinterpret_cast<uint4*>(p_dst + static_cast<size_t>(lr) * R + sc0) =
                *reinterpret_cast<const uint4*>(&sh.out[lr][sc0]);
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done[r_blk], 1u);
        sh_is_last = (prev + 1u == static_cast<uint32_t>(SK)) ? 1 : 0;
        if (sh_is_last) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&sk_done[r_blk]), "r"(0u) : "memory");
#else
            sk_done[r_blk] = 0u;
#endif
        }
    }
    __syncthreads();
    if (!sh_is_last) return;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = sr0 + p * 32;
        if (lr >= T_cur) continue;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int s = 0; s < SK; ++s) {
            uint4 raw;
            if (s == sk) {
                raw = *reinterpret_cast<const uint4*>(&sh.out[lr][sc0]);
            } else {
                const uint4* ptr = reinterpret_cast<const uint4*>(
                    partial_bf16 + (static_cast<size_t>(s) * T_cur + lr) * R + r_base + sc0);
                raw = __ldcg(ptr);
            }
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(bv[q]);
                acc[q * 2 + 0] += f.x;
                acc[q * 2 + 1] += f.y;
            }
        }
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            acc[q] = acc[q] / (1.0f + __expf(-acc[q]));
        }
        uint4 out_u4;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
        ob[0] = __floats2bfloat162_rn(acc[0], acc[1]);
        ob[1] = __floats2bfloat162_rn(acc[2], acc[3]);
        ob[2] = __floats2bfloat162_rn(acc[4], acc[5]);
        ob[3] = __floats2bfloat162_rn(acc[6], acc[7]);
        *reinterpret_cast<uint4*>(M_down_bf16 + static_cast<size_t>(lr) * R + r_base + sc0) = out_u4;
    }
}

// Phase 2 D1c: High-Occupancy 128-CTA FP8 HC Up+Mix (grid = (128, 1) = 128 CTAs!)
//   - Replaces `grid=(32, 1)` (32 CTAs on 170 SMs!) with 128 CTAs (16 H-cols/CTA, 4x parallelism!).
//   - Quantizes L2-hot `M_down_bf16[T, 256]` (32 KiB) inline to SMEM `m[4][64][64]` (16 KiB) with
//     exact `1.0f / 3.5f` per-token scale -> 0 extra kernel launches, 25.3 KiB SMEM, 0 B spills!
__global__ __launch_bounds__(256, 3)
void hc_up_mix_fp8_b64_128cta_kernel(
    const __nv_bfloat16* __restrict__ M_down_bf16, // [T_cur, 256] BF16 (L2-hot!)
    const uint8_t*       __restrict__ W_up_fp8,    // [4*2048, 256] E4M3FN
    const float*         __restrict__ W_up_sc,     // [4*2048] FP32
    const __nv_bfloat16* __restrict__ X,           // [T_cur, 8192] BF16
    const float*         __restrict__ inv_rms,     // [T_cur, 4] FP32
    const float*         __restrict__ gamma,       // [8192] FP32
    __nv_bfloat16*       __restrict__ Y_out,       // [T_cur, 2048] BF16
    int T_cur
) {
    constexpr int H  = 2048;
    constexpr int H4 = 8192;
    constexpr int R  = 256;

    const int i_base = static_cast<int>(blockIdx.x) * 16; // 0..127 -> 16 cols each
    const int tid    = threadIdx.x; // 0..255 (8 warps: 2 T-warps x 4 streams)
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wt     = warp >> 2;   // 0..1 -> 32 tokens each
    const int s      = warp & 3;    // 0..3 -> stream
    const int g      = lane >> 2;
    const int t      = lane & 3;

    union alignas(16) ShMem {
        struct {
            uint8_t m[4][64][64];    // 16,384 B (all 4 k64 steps of M_fp8!)
            uint8_t w[2][4][16][64]; //  8,192 B (2-stage double-buffered W_up!)
            float   msc[64];         //    256 B
        } k;
        __half g_h[4][64][16];       //  8,192 B
    };
    __shared__ alignas(16) ShMem sh;
    __shared__ alignas(16) float sh_ir[64][4]; // 1,024 B

    // Load inv_rms + quantize all T_cur rows of L2-hot M_down_bf16[T, 256] -> sh.k.m[4][64][64] (exact 1/3.5 scale!)
    if (tid < 64) {
        *reinterpret_cast<float4*>(&sh_ir[tid][0]) = (tid < T_cur)
            ? *reinterpret_cast<const float4*>(inv_rms + static_cast<size_t>(tid) * 4)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int m_step  = lane >> 3;       // 0..3
    const int m_c16   = (lane >> 1) & 3; // 0..3
    const int m_h8    = (lane & 1) << 3; // 0 or 8
    const int r_col   = lane * 8;        // 0, 8, ..., 248
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int lr = warp + p * 8;
        float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float amax = 0.0f;
        if (lr < T_cur) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                M_down_bf16 + static_cast<size_t>(lr) * R + r_col));
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(bv[q]);
                v[q * 2 + 0] = f.x;
                v[q * 2 + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc     = fmaxf(amax * (1.0f / 3.5f), 1e-12f);
        const float inv_sc = (lr < T_cur) ? (1.0f / sc) : 0.0f;
        if (lane == 0) sh.k.msc[lr] = (lr < T_cur) ? (sc * 0.5f) : 0.0f;
        uint2 q2;
        q2.x = fp8_f32x4_to_e4m3x4_u32(v[0] * inv_sc, v[1] * inv_sc, v[2] * inv_sc, v[3] * inv_sc);
        q2.y = fp8_f32x4_to_e4m3x4_u32(v[4] * inv_sc, v[5] * inv_sc, v[6] * inv_sc, v[7] * inv_sc);
        const int sc16 = m_c16 ^ ((lr >> 1) & 3);
        *reinterpret_cast<uint2*>(&sh.k.m[m_step][lr][(sc16 << 4) + m_h8]) = q2;
    }

    // 256 threads = 4 streams x 16 rows x 4 chunks of 16B -> 1 cp.async per thread per stage!
    const int w_st  = tid >> 6;         // 0..3
    const int w_r   = (tid >> 2) & 15;  // 0..15
    const int w_c16 = tid & 3;          // 0..3
    const int w_sc  = w_c16 ^ ((w_r >> 1) & 3);

    auto issue_w = [&](int stage, int k0) {
        fp8_cp_async_cg_16_l2_256b(
            &sh.k.w[stage][w_st][w_r][w_sc << 4],
            W_up_fp8 + static_cast<size_t>(w_st * H + i_base + w_r) * R + k0 + (w_c16 << 4));
        fp8_cp_async_commit();
    };

    uint32_t dh[4][2];
    #pragma unroll
    for (int qt = 0; qt < 4; ++qt) dh[qt][0] = dh[qt][1] = 0u;

    issue_w(0, 0);
    fp8_cp_async_wait<0>();
    __syncthreads();

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < 4) issue_w(nxt, (step + 1) << 6);

        #pragma unroll
        for (int k32 = 0; k32 < 2; ++k32) {
            const int c16_a = (k32 << 1) + (lane >> 4);
            const int c16_b = (k32 << 1) + ((lane >> 3) & 1);
            const int wr = lane & 15;
            uint32_t a0, a1, a2, a3;
            const uint32_t aw = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.k.w[cur][s][wr][(c16_a ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
            #pragma unroll
            for (int qt = 0; qt < 4; ++qt) {
                const int mr = wt * 32 + qt * 8 + (lane & 7);
                uint32_t b0, b1;
                const uint32_t am = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.m[step][mr][(c16_b ^ ((mr >> 1) & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(am));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh[qt][0]), "+r"(dh[qt][1])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        if (step + 1 < 4) {
            fp8_cp_async_wait<0>();
            __syncthreads();
        }
    }

    float msc0[4], msc1[4];
    #pragma unroll
    for (int qt = 0; qt < 4; ++qt) {
        const int lt = wt * 32 + qt * 8 + t * 2;
        msc0[qt] = sh.k.msc[lt + 0];
        msc1[qt] = sh.k.msc[lt + 1];
    }
    __syncthreads();

    const int c0    = g;
    const int c1    = g + 8;
    const float ws0 = __ldg(W_up_sc + s * H + i_base + c0);
    const float ws1 = __ldg(W_up_sc + s * H + i_base + c1);
    #pragma unroll
    for (int qt = 0; qt < 4; ++qt) {
        const int lt0 = wt * 32 + qt * 8 + t * 2;
        const int lt1 = lt0 + 1;
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dh[qt][0]));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dh[qt][1]));
        const __half2 s01 = fp8_fast_sigmoid_f16x2_from_halfx(f01.x * ws0 * msc0[qt], f01.y * ws0 * msc1[qt]);
        const __half2 s23 = fp8_fast_sigmoid_f16x2_from_halfx(f23.x * ws1 * msc0[qt], f23.y * ws1 * msc1[qt]);
        sh.g_h[s][lt0][c0] = __low2half(s01);
        sh.g_h[s][lt1][c0] = __high2half(s01);
        sh.g_h[s][lt0][c1] = __low2half(s23);
        sh.g_h[s][lt1][c1] = __high2half(s23);
    }
    __syncthreads();

    // Full-256T 1-pass epilogue: 64 tokens x 4 threads/token x 4 BF16 cols = all 16 cols (100% thread utilization!)
    const int tg = tid >> 2;       // 0..63
    const int ec = (tid & 3) * 4;  // 0, 4, 8, 12
    if (tg < T_cur) {
        const size_t xrow = static_cast<size_t>(tg) * H4 + i_base + ec;
        uint2 xarr[4];
        xarr[0] = *reinterpret_cast<const uint2*>(X + xrow + static_cast<size_t>(0) * H);
        xarr[1] = *reinterpret_cast<const uint2*>(X + xrow + static_cast<size_t>(1) * H);
        xarr[2] = *reinterpret_cast<const uint2*>(X + xrow + static_cast<size_t>(2) * H);
        xarr[3] = *reinterpret_cast<const uint2*>(X + xrow + static_cast<size_t>(3) * H);

        float yv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int st_i = 0; st_i < 4; ++st_i) {
            const float ir = sh_ir[tg][st_i] * 0.25f;
            const float4 gl = __ldg(reinterpret_cast<const float4*>(gamma + static_cast<size_t>(st_i) * H + i_base + ec));
            const uint2 gu2 = *reinterpret_cast<const uint2*>(&sh.g_h[st_i][tg][ec]);
            const __half2* gh2 = reinterpret_cast<const __half2*>(&gu2);
            const __nv_bfloat162* xv = reinterpret_cast<const __nv_bfloat162*>(&xarr[st_i]);

            const float2 g01 = __half22float2(gh2[0]);
            const float2 g23 = __half22float2(gh2[1]);
            const float2 x01 = __bfloat1622float2(xv[0]);
            const float2 x23 = __bfloat1622float2(xv[1]);

            yv[0] = fmaf(x01.x * (gl.x * ir), g01.x, yv[0]);
            yv[1] = fmaf(x01.y * (gl.y * ir), g01.y, yv[1]);
            yv[2] = fmaf(x23.x * (gl.z * ir), g23.x, yv[2]);
            yv[3] = fmaf(x23.y * (gl.w * ir), g23.y, yv[3]);
        }

        uint2 out_u2;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u2);
        ob[0] = __floats2bfloat162_rn(yv[0], yv[1]);
        ob[1] = __floats2bfloat162_rn(yv[2], yv[3]);
        *reinterpret_cast<uint2*>(Y_out + static_cast<size_t>(tg) * H + i_base + ec) = out_u2;
    }
}

// ============================================================================
// Public Fused Dynamic HC FP8-E4M3 Dispatcher (`launch_hc_dynamic_fp8_fused`)
//   Signature matches `launch_hc_dynamic_readout_fused` (zero WHT-64 when
//   `Y_rot_fp16_as_bf16 == nullptr`; optional fallback WHT-64 if non-null!).
//   Wave H1: supports fused 1-pass WB+RMS+Down+Inj, cross-layer deferred MoE WB,
//   T_sub=2048 L2-pinned interleaved Down+Up, and optional direct FP8 output emit!
// ============================================================================
template <bool DO_WRITEBACK>
inline void launch_hc_dynamic_fp8_fused(
    __nv_bfloat16* X, const __nv_bfloat16* block_out, const float* prev_inj,
    const float* gamma, const optc::HcMatrixView& W_down, const optc::HcMatrixView& W_up,
    const __nv_bfloat16* W_inj,
    __nv_bfloat16* X_norm_tmp, __nv_bfloat16* M_down_tmp,
    float* Inj_out, __nv_bfloat16* Y_out, __nv_bfloat16* Y_rot_fp16_as_bf16,
    int T, int H, int R, cudaStream_t st = nullptr, float* tc_partial_buf = nullptr,
    bool force_tc_t1 = false, uint32_t* sk_done_buf = nullptr,
    uint32_t* sk_done_prefill = nullptr,
    uint8_t*             Y_fp8_out           = nullptr,
    float*               Y_fp8_sc_out        = nullptr,
    float                Y_fp8_act_max       = 0.0f,
    const __nv_bfloat16* deferred_moe_out    = nullptr,
    const __nv_bfloat16* deferred_shared_out = nullptr,
    const float*         deferred_moe_beta   = nullptr,
    const __nv_bfloat16* deferred_mlp_x_in   = nullptr,
    const __nv_bfloat16* deferred_w_sh_gate  = nullptr,
    int                  force_dec_i1        = -1,
    uint32_t*            Y_mxf4_q4_out       = nullptr,
    uint8_t*             Y_mxf4_s1_out       = nullptr,
    int                  force_dec_l2_up     = -1,
    int                  force_dec_l2_rms    = -1,
    int                  force_hc_down_p3    = -1,
    int                  force_dec_r3        = -1,
    const float*         deferred_pre_gsh    = nullptr,
    bool                 allow_d1c_hc_b64    = false
) {
    if (T <= 0 || H <= 0 || R <= 0) return;
    const int H4 = 4 * H;
    const bool has_inj = (W_inj != nullptr && Inj_out != nullptr);
    const bool has_deferred_moe = (deferred_moe_out != nullptr && deferred_moe_beta != nullptr);
    const bool want_fp8_out  = (Y_fp8_out != nullptr && Y_fp8_sc_out != nullptr);
    const bool want_mxf4_out = !want_fp8_out && (Y_mxf4_q4_out != nullptr && Y_mxf4_s1_out != nullptr);

    // Phase 2 D1c Iter-2: Pre-Quantized 128-CTA FP8 HC Path for batched decode `17 <= T <= 64` (H == 2048, R == 256)
    //   - `hc_wb_invrms_inj_quant_fp8_b64_kernel` writes L2-hot X_fp8 + X_sc ONCE in existing `dHcNorm`!
    //   - `hc_down_r32_sk16_preq_fp8_b64_kernel` runs pure cp.async FP8 GEMM (zero redundant quant!).
    //   - `hc_up_mix_fp8_b64_128cta_kernel` runs 128-CTA Up+Mix with full-256T epilogue!
    if (allow_d1c_hc_b64 && optc_d1c_hc_batch64() && !force_tc_t1 && T >= 17 && T <= 64 && H == 2048 && R == 256
        && tc_partial_buf != nullptr && M_down_tmp != nullptr && X_norm_tmp != nullptr
        && sk_done_prefill != nullptr && !has_deferred_moe && !want_mxf4_out) {
        float*         inv_rms_buf = reinterpret_cast<float*>(X_norm_tmp);
        uint8_t*       x_fp8_buf   = reinterpret_cast<uint8_t*>(X_norm_tmp) + 4096ULL;
        float*         x_sc_buf    = reinterpret_cast<float*>(x_fp8_buf + static_cast<size_t>(T) * 8192ULL);
        __nv_bfloat16* part_bf16   = reinterpret_cast<__nv_bfloat16*>(tc_partial_buf);
        if (has_inj) {
            hc_wb_invrms_inj_quant_fp8_b64_kernel<DO_WRITEBACK, true><<<T, 256, 0, st>>>(
                X, block_out, prev_inj, gamma, W_inj, inv_rms_buf, Inj_out, x_fp8_buf, x_sc_buf, T);
        } else {
            hc_wb_invrms_inj_quant_fp8_b64_kernel<DO_WRITEBACK, false><<<T, 256, 0, st>>>(
                X, block_out, prev_inj, gamma, nullptr, inv_rms_buf, nullptr, x_fp8_buf, x_sc_buf, T);
        }
        hc_down_r32_sk16_preq_fp8_b64_kernel<<<dim3(8, 16), 128, 0, st>>>(
            x_fp8_buf, x_sc_buf, inv_rms_buf, W_down.fp8, W_down.fp8_sc,
            part_bf16, M_down_tmp, sk_done_prefill, T);
        hc_up_mix_fp8_b64_128cta_kernel<<<dim3(128, 1), 256, 0, st>>>(
            M_down_tmp, W_up.fp8, W_up.fp8_sc, X, inv_rms_buf, gamma, Y_out, T);
        if (Y_rot_fp16_as_bf16 != nullptr) {
            const int total_warps = T * (H >> 6);
            h64_rotate_to_fp16_kernel<<<(total_warps + 7) / 8, 256, 0, st>>>(
                Y_out, reinterpret_cast<__half*>(Y_rot_fp16_as_bf16), T, H);
        }
        if (want_fp8_out) {
            const float fp8_max = (Y_fp8_act_max > 0.0f) ? Y_fp8_act_max : optc_fp8_prefill_act_max();
            fp8_quantize_bf16_pertok_kernel<<<T, 256, 0, st>>>(Y_out, Y_fp8_out, Y_fp8_sc_out, T, H, 1.0f / fp8_max);
        }
        return;
    }

    // Fast Prefill Path (T >= 32, R == 256, zero X_norm bloat, native FP8 m16n8k32!)
    if (!force_tc_t1 && T >= 32 && tc_partial_buf != nullptr && (H % 64) == 0 && (R == 256)) {
        const bool fast_pre = optc_fp8_hc_prefill_fast() && ((H % 256) == 0);
        const bool hoist_hc = fast_pre && optc_fp8_hc_prefill_hoist();

        // Wave H1/H2A: Fused 1-pass WB (+ Deferred MoE) + RMS + Down + Inj interleaved with L2-pinned Up!
        // Gate to T >= 512 (unless caller explicitly passes deferred_moe): at T=32..256 (SAM verify),
        // BM=64 SK=4 launches only 4-16 CTAs across 170 SMs (~2.1x-5x slower than SK=16 turnstile!).
        if ((optc_fp8_hc_fused_wb_down() && hoist_hc && T >= 512) || has_deferred_moe) {
            const bool use_bm64 = optc_fp8_hc_fused_bm64();
            int t_sub = optc_fp8_hc_prefill_tsub(); // default 2048 -> 32 MiB X_hc4 << 96 MiB L2 (up to 4096 w/ BM64!)
            if (!use_bm64 && t_sub > 2048) t_sub = 2048; // BM32 requires n_t32 <= 64 for sk_done[>=64]!
            auto align256 = [](uintptr_t p) -> uintptr_t { return (p + 255ULL) & ~255ULL; };
            const float fp8_max = (Y_fp8_act_max > 0.0f) ? Y_fp8_act_max : optc_fp8_prefill_act_max();

            for (int off = 0; off < T; off += t_sub) {
                const int tc = ((T - off) > t_sub) ? t_sub : (T - off);
                float* inv_rms_buf = reinterpret_cast<float*>(X_norm_tmp);
                uintptr_t cur = align256(reinterpret_cast<uintptr_t>(tc_partial_buf));
                void* part_scratch = reinterpret_cast<void*>(cur);
                // Reserve partial_bf16 [4, tc, 256] + inj_part [4, tc, 4] + gsh_buf [tc] (+ moe_comb [tc, H] if precombine),
                // then place m_fp8 + m_sc (strictly non-aliasing, << 16,384 B/tok dHcGate!)
                cur = align256(cur + static_cast<size_t>(4) * static_cast<size_t>(tc) * 256ULL * sizeof(__nv_bfloat16));
                cur = align256(cur + static_cast<size_t>(4) * static_cast<size_t>(tc) * 4ULL * sizeof(float));
                cur = align256(cur + static_cast<size_t>(tc) * sizeof(float));
                if (has_deferred_moe && use_bm64 && optc_fp8_hc_h3_l2pin() && optc_fp8_hc_h3_precombine()) {
                    cur = align256(cur + static_cast<size_t>(tc) * static_cast<size_t>(H) * sizeof(__nv_bfloat16));
                }
                uint8_t* m_fp8 = reinterpret_cast<uint8_t*>(cur);
                cur = align256(cur + static_cast<size_t>(tc) * 256ULL);
                float*   m_sc  = reinterpret_cast<float*>(cur);

                __nv_bfloat16*       Xc   = X + static_cast<size_t>(off) * H4;
                const __nv_bfloat16* brc  = (DO_WRITEBACK && block_out != nullptr) ? (block_out + static_cast<size_t>(off) * H) : nullptr;
                const float*         pic  = (DO_WRITEBACK && prev_inj  != nullptr) ? (prev_inj  + static_cast<size_t>(off) * 4) : nullptr;
                const __nv_bfloat16* moec = has_deferred_moe ? (deferred_moe_out + static_cast<size_t>(off) * H) : nullptr;
                const __nv_bfloat16* shc  = (has_deferred_moe && deferred_shared_out != nullptr) ? (deferred_shared_out + static_cast<size_t>(off) * H) : nullptr;
                const float*         mbc  = has_deferred_moe ? (deferred_moe_beta + static_cast<size_t>(off) * 4) : nullptr;
                const __nv_bfloat16* mxc  = (has_deferred_moe && deferred_mlp_x_in != nullptr) ? (deferred_mlp_x_in + static_cast<size_t>(off) * H) : nullptr;
                float*               ioc  = has_inj ? (Inj_out + static_cast<size_t>(off) * 4) : nullptr;
                __nv_bfloat16*       yo   = Y_out + static_cast<size_t>(off) * H;
                uint8_t*             fo   = want_fp8_out  ? (Y_fp8_out     + static_cast<size_t>(off) * H)        : nullptr;
                float*               fs   = want_fp8_out  ? (Y_fp8_sc_out  + static_cast<size_t>(off))            : nullptr;
                uint32_t*            mq   = want_mxf4_out ? (Y_mxf4_q4_out + static_cast<size_t>(off) * (H >> 3)) : nullptr;
                uint8_t*             ms1  = want_mxf4_out ? (Y_mxf4_s1_out + static_cast<size_t>(off) * (H >> 4)) : nullptr;

                launch_hc_dyn_fused_wb_rms_down_inj_fp8_prefill(
                    Xc, brc, pic, DO_WRITEBACK, has_deferred_moe, moec, shc, mbc,
                    gamma, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                    inv_rms_buf, m_fp8, m_sc, ioc, part_scratch, sk_done_prefill,
                    tc, H, R, st, 1e-6f, mxc, deferred_w_sh_gate, use_bm64 ? 1 : 0, tc,
                    -1, -1, -1, -1,
                    (has_deferred_moe && deferred_pre_gsh != nullptr) ? (deferred_pre_gsh + off) : nullptr);

                launch_hc_up_mix_fp8_prefill(
                    m_fp8, m_sc, W_up.fp8, W_up.fp8_sc, Xc, inv_rms_buf, gamma, yo,
                    tc, H, R, st, true, true, fo, fs, fp8_max, sk_done_prefill, tc, -1, -1, mq, ms1);
            }

            if (Y_rot_fp16_as_bf16 != nullptr) {
                const int total_warps = T * (H >> 6);
                h64_rotate_to_fp16_kernel<<<(total_warps + 7) / 8, 256, 0, st>>>(
                    Y_out, reinterpret_cast<__half*>(Y_rot_fp16_as_bf16), T, H);
            }
            return;
        }

        const int n_t64 = (T + 63) / 64;
        // Measured at T=4096 Cold-L2: SK=4 (5.23 ms) beats SK=8 (5.75 ms) due to 2x lower partial_bf16 HBM traffic!
        const bool sk8_fits = optc_fp8_hc_prefill_sk8_large() && (H4 * 2 >= (16 + 1) * R + 4) && ((H4 % 512) == 0);
        const int sk    = (fast_pre && n_t64 <= 12 && (H4 % 1024) == 0 && (H4 / R) >= 20)
                          ? 16
                          : ((n_t64 <= 32 || (hoist_hc && sk8_fits)) ? 8 : 4);
        float*         inv_rms_buf = reinterpret_cast<float*>(X_norm_tmp);
        __nv_bfloat16* part_bf16   = reinterpret_cast<__nv_bfloat16*>(tc_partial_buf);
        uint8_t*       m_fp8       = reinterpret_cast<uint8_t*>(part_bf16 + static_cast<size_t>(sk) * T * R);
        float*         m_sc        = reinterpret_cast<float*>(m_fp8 + static_cast<size_t>(T) * R);

        if (has_inj) {
            hc_wb_invrms_inj_prefill_kernel<DO_WRITEBACK, true><<<T, 256, 0, st>>>(
                X, block_out, prev_inj, gamma, W_inj, inv_rms_buf, Inj_out, T, H);
        } else if constexpr (DO_WRITEBACK) {
            hc_wb_invrms_inj_prefill_kernel<true, false><<<T, 256, 0, st>>>(
                X, block_out, prev_inj, nullptr, nullptr, inv_rms_buf, nullptr, T, H);
        } else {
            hc_wb_invrms_inj_prefill_kernel<false, false><<<dim3(T, 4), 256, 0, st>>>(
                X, nullptr, nullptr, nullptr, nullptr, inv_rms_buf, nullptr, T, H);
        }

        const float fp8_max = (Y_fp8_act_max > 0.0f) ? Y_fp8_act_max : optc_fp8_prefill_act_max();
        if (hoist_hc) {
            if (sk_done_prefill != nullptr) {
                hc_down_1pass_sk_fp8_turnstile_kernel<true, true><<<dim3(n_t64, sk), 256, 0, st>>>(
                    X, inv_rms_buf, gamma, W_down.fp8, W_down.fp8_sc,
                    part_bf16, m_fp8, m_sc, sk_done_prefill, T, H, R, sk);
            } else {
                hc_down_1pass_sk_fp8_turnstile_kernel<true, true><<<dim3(n_t64, sk), 256, 0, st>>>(
                    X, inv_rms_buf, gamma, W_down.fp8, W_down.fp8_sc,
                    part_bf16, m_fp8, m_sc, nullptr, T, H, R, sk);
                hc_down_sk_reduce_fp8_only_kernel<<<(T + 7) / 8, 256, 0, st>>>(
                    part_bf16, m_fp8, m_sc, T, R, sk, 1.0f / 3.5f);
            }
            launch_hc_up_mix_fp8_prefill(
                m_fp8, m_sc, W_up.fp8, W_up.fp8_sc, X, inv_rms_buf, gamma, Y_out,
                T, H, R, st, true, true, Y_fp8_out, Y_fp8_sc_out, fp8_max, sk_done_prefill,
                0, -1, -1, want_mxf4_out ? Y_mxf4_q4_out : nullptr, want_mxf4_out ? Y_mxf4_s1_out : nullptr);
        } else if (fast_pre) {
            if (sk_done_prefill != nullptr) {
                hc_down_1pass_sk_fp8_turnstile_kernel<true, false><<<dim3(n_t64, sk), 256, 0, st>>>(
                    X, inv_rms_buf, gamma, W_down.fp8, W_down.fp8_sc,
                    part_bf16, m_fp8, m_sc, sk_done_prefill, T, H, R, sk);
            } else {
                hc_down_1pass_sk_fp8_turnstile_kernel<true, false><<<dim3(n_t64, sk), 256, 0, st>>>(
                    X, inv_rms_buf, gamma, W_down.fp8, W_down.fp8_sc,
                    part_bf16, m_fp8, m_sc, nullptr, T, H, R, sk);
                hc_down_sk_reduce_fp8_only_kernel<<<(T + 7) / 8, 256, 0, st>>>(
                    part_bf16, m_fp8, m_sc, T, R, sk);
            }
            launch_hc_up_mix_fp8_prefill(
                m_fp8, m_sc, W_up.fp8, W_up.fp8_sc, X, inv_rms_buf, gamma, Y_out,
                T, H, R, st, true, false, Y_fp8_out, Y_fp8_sc_out, fp8_max, sk_done_prefill,
                0, -1, -1, want_mxf4_out ? Y_mxf4_q4_out : nullptr, want_mxf4_out ? Y_mxf4_s1_out : nullptr);
        } else {
            if (sk_done_prefill != nullptr) {
                hc_down_1pass_sk_fp8_turnstile_kernel<false, false><<<dim3(n_t64, sk), 256, 0, st>>>(
                    X, inv_rms_buf, gamma, W_down.fp8, W_down.fp8_sc,
                    part_bf16, m_fp8, m_sc, sk_done_prefill, T, H, R, sk);
            } else {
                hc_down_1pass_sk_fp8_turnstile_kernel<false, false><<<dim3(n_t64, sk), 256, 0, st>>>(
                    X, inv_rms_buf, gamma, W_down.fp8, W_down.fp8_sc,
                    part_bf16, m_fp8, m_sc, nullptr, T, H, R, sk);
                hc_down_sk_reduce_fp8_only_kernel<<<(T + 7) / 8, 256, 0, st>>>(
                    part_bf16, m_fp8, m_sc, T, R, sk);
            }
            launch_hc_up_mix_fp8_prefill(
                m_fp8, m_sc, W_up.fp8, W_up.fp8_sc, X, inv_rms_buf, gamma, Y_out,
                T, H, R, st, false, false, Y_fp8_out, Y_fp8_sc_out, fp8_max, sk_done_prefill,
                0, -1, -1, want_mxf4_out ? Y_mxf4_q4_out : nullptr, want_mxf4_out ? Y_mxf4_s1_out : nullptr);
        }

        if (Y_rot_fp16_as_bf16 != nullptr) {
            const int total_warps = T * (H >> 6);
            h64_rotate_to_fp16_kernel<<<(total_warps + 7) / 8, 256, 0, st>>>(
                Y_out, reinterpret_cast<__half*>(Y_rot_fp16_as_bf16), T, H);
        }
        return;
    }

    // Wave I1: Fused 2-Kernel Zero-X_norm FP8 Dynamic HC Decode (T = 1..16 / chunked <=31, H = 2048, R = 256)
    const bool enable_dec_i1 = (force_dec_i1 < 0) ? optc_fp8_hc_dec_i1() : (force_dec_i1 != 0);
    const bool can_use_dec_i1 = enable_dec_i1
                             && (H == 2048) && (R == 256)
                             && (tc_partial_buf != nullptr)
                             && (sk_done_buf != nullptr)
                             && (X_norm_tmp != nullptr)
                             && (!DO_WRITEBACK || (block_out != nullptr && prev_inj != nullptr))
                             && !(DO_WRITEBACK && has_inj && prev_inj == Inj_out);
    if (can_use_dec_i1) {
        for (int off = 0; off < T; off += 16) {
            const int cnt = (T - off > 16) ? 16 : (T - off);
            __nv_bfloat16*       Xc   = X + static_cast<size_t>(off) * H4;
            const __nv_bfloat16* blkc = (DO_WRITEBACK && block_out != nullptr) ? (block_out + static_cast<size_t>(off) * H) : nullptr;
            const float*         pic  = (DO_WRITEBACK && prev_inj  != nullptr) ? (prev_inj  + static_cast<size_t>(off) * 4) : nullptr;
            __nv_bfloat16*       mdc  = M_down_tmp + static_cast<size_t>(off) * R;
            float*               injc = has_inj ? (Inj_out + static_cast<size_t>(off) * 4) : nullptr;
            __nv_bfloat16*       yoc  = Y_out + static_cast<size_t>(off) * H;
            launch_hc_dynamic_fp8_dec_i1_chunk<DO_WRITEBACK>(
                Xc, blkc, pic, gamma, W_down, W_up, has_inj ? W_inj : nullptr,
                X_norm_tmp, mdc, injc, yoc, tc_partial_buf, sk_done_buf, cnt, st);
        }
        if (Y_rot_fp16_as_bf16 != nullptr) {
            const int total_warps = T * (H >> 6);
            h64_rotate_to_fp16_kernel<<<(total_warps + 7) / 8, 256, 0, st>>>(
                Y_out, reinterpret_cast<__half*>(Y_rot_fp16_as_bf16), T, H);
        }
        if (want_fp8_out) {
            const float fp8_max = (Y_fp8_act_max > 0.0f) ? Y_fp8_act_max : optc_fp8_prefill_act_max();
            fp8_quantize_bf16_pertok_kernel<<<T, 256, 0, st>>>(Y_out, Y_fp8_out, Y_fp8_sc_out, T, H, 1.0f / fp8_max);
        }
        return;
    }

    // Wave Y1c: Blackwell sm_120a Hardware PDL T=1 FP8 Dynamic HC (`OPTC_HC_T1_Y1`, default ON, H=2048, R=256)
    if (T == 1 && !force_tc_t1 && H == 2048 && R == 256 && optc_hc_t1_y1() && hc_t1_y1_pdl_supported()) {
        launch_hc_dynamic_fp8_t1_y1_pdl<DO_WRITEBACK>(
            X, block_out, prev_inj, gamma, W_down, W_up, has_inj ? W_inj : nullptr,
            X_norm_tmp, M_down_tmp, has_inj ? Inj_out : nullptr, Y_out, H, st);
        if (Y_rot_fp16_as_bf16 != nullptr) {
            const int total_warps = H >> 6;
            h64_rotate_to_fp16_kernel<<<(total_warps + 7) / 8, 256, 0, st>>>(
                Y_out, reinterpret_cast<__half*>(Y_rot_fp16_as_bf16), 1, H);
        }
        if (want_fp8_out) {
            const float fp8_max = (Y_fp8_act_max > 0.0f) ? Y_fp8_act_max : optc_fp8_prefill_act_max();
            fp8_quantize_bf16_pertok_kernel<<<1, 256, 0, st>>>(Y_out, Y_fp8_out, Y_fp8_sc_out, 1, H, 1.0f / fp8_max);
        }
        return;
    }

    // Decode & Small-T Path: Fused Writeback + Per-Stream RMSNorm -> X_norm_tmp[T, 4H]
    // Wave R3 (`OPTC_HC_DEC_R3`, default ON): 8-warp LDG.256 evict_first gamma (-33..40 us/r L1, 0B spills)
    const bool enable_dec_r3     = (force_dec_r3 < 0) ? optc_hc_dec_r3() : (force_dec_r3 != 0);
    const bool enable_dec_l2_rms = (force_dec_l2_rms < 0) ? optc_fp8_hc_rms_dec_l2() : (force_dec_l2_rms != 0);
    const bool enable_dec_l2_up  = (force_dec_l2_up  < 0) ? optc_fp8_hc_up_dec_l2()  : (force_dec_l2_up  != 0);
    if (enable_dec_r3 && enable_dec_l2_rms && H == 2048) {
        hc_wb_per_stream_rmsnorm_dec_r3_kernel<DO_WRITEBACK, 8><<<dim3(T, 4), 256, 0, st>>>(
            X, block_out, prev_inj, gamma, X_norm_tmp, T);
    } else if (enable_dec_l2_rms && H == 2048) {
        hc_wb_per_stream_rmsnorm_dec_l2_kernel<DO_WRITEBACK><<<dim3(T, 4), 32, 0, st>>>(
            X, block_out, prev_inj, gamma, X_norm_tmp, T);
    } else {
        hc_wb_per_stream_rmsnorm_kernel<DO_WRITEBACK><<<dim3(T, 4), 256, 0, st>>>(
            X, block_out, prev_inj, gamma, X_norm_tmp, T, H);
    }

    // T = 1 Streaming Decode (zero TC overhead, 100% HBM bandwidth!)
    if (T == 1 && !force_tc_t1 && (H4 % 16) == 0 && (R % 16) == 0 && (H % 4) == 0) {
        const int n_down = has_inj ? (R + 4) : R;
        hc_down_inj_fp8_t1_kernel<<<n_down, 256, 0, st>>>(
            X_norm_tmp, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr, M_down_tmp, Inj_out, H4, R);
        if (enable_dec_r3 && R == 256) {
            hc_up_mix_fp8_t1_r3_kernel<<<H / 4, 128, 0, st>>>(
                M_down_tmp, W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, H);
        } else {
            hc_up_mix_fp8_t1_kernel<<<H / 4, 256, 0, st>>>(
                M_down_tmp, W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, H, R);
        }
        if (Y_rot_fp16_as_bf16 != nullptr) {
            const int total_warps = H >> 6;
            h64_rotate_to_fp16_kernel<<<(total_warps + 7) / 8, 256, 0, st>>>(
                Y_out, reinterpret_cast<__half*>(Y_rot_fp16_as_bf16), 1, H);
        }
        if (want_fp8_out) {
            const float fp8_max = (Y_fp8_act_max > 0.0f) ? Y_fp8_act_max : optc_fp8_prefill_act_max();
            fp8_quantize_bf16_pertok_kernel<<<1, 256, 0, st>>>(Y_out, Y_fp8_out, Y_fp8_sc_out, 1, H, 1.0f / fp8_max);
        }
        return;
    }

    // Batched Decode T = 1..16 (or chunked by 16 for T > 16 fallback):
    // Turnstile Split-K FP16/BF16-act x FP8 `m16n8k16` TC (NO epilogue launch, NO WHT-64!)
    // Wave L2A (`OPTC_FP8_HC_UP_DEC_L2`, default ON): 512-CTA 4-K-warp Up-Mix (R==256, H%4==0)
    // Wave P3C (`OPTC_HC_DOWN_P3`, default ON): 264-CTA zero-K-barrier RegDir BN=8 Down + TC BF16 W_inj
    const bool use_fp16_mma = optc_fp8_dec_fp16_mma();
    const bool use_up_l2    = enable_dec_l2_up && (R == 256) && ((H % 4) == 0);
    const int sk    = ((H4 % 2048) == 0) ? 8 : (((H4 % 1024) == 0) ? 4 : 1);
    const int r_tot = has_inj ? (R + 4) : R;
    const int n_bx  = (R / 16) + (has_inj ? 1 : 0);

    const bool enable_hc_down_p3 = (force_hc_down_p3 < 0) ? optc_fp8_hc_down_p3() : (force_hc_down_p3 != 0);
    const bool use_down_p3 = enable_hc_down_p3 && !force_tc_t1 && use_fp16_mma
                          && (sk == 8) && (sk_done_buf != nullptr) && (tc_partial_buf != nullptr)
                          && ((H4 % 512) == 0) && ((R % 8) == 0)
                          && (((R / 8) + (has_inj ? 1 : 0)) <= 64)
                          && ((sk * r_tot) <= (H4 / 2));
    const int n_bx_p3 = (R / 8) + (has_inj ? 1 : 0);

    auto launch_hc_dec_chunk = [&](auto fp16_tag, const __nv_bfloat16* xn, __nv_bfloat16* md,
                                   float* inj_o, __nv_bfloat16* yo, int cnt) {
        constexpr bool FP16 = decltype(fp16_tag)::value;
        if (cnt <= 8) {
            if (use_down_p3) {
                hc_down_inj_fp8_tc_regdir_p3_kernel<8, 8><<<dim3(n_bx_p3, sk), 256, 0, st>>>(
                    xn, W_down.fp8, has_inj ? W_inj : nullptr, tc_partial_buf, H4, R, sk, cnt,
                    W_down.fp8_sc, md, inj_o, sk_done_buf);
            } else if (cnt == 8) {
                hc_down_inj_fp8_tc_splitk_kernel<true, 8, FP16><<<dim3(n_bx, sk), 256, 0, st>>>(
                    xn, W_down.fp8, has_inj ? W_inj : nullptr, tc_partial_buf, H4, R, r_tot, sk, 8,
                    W_down.fp8_sc, md, inj_o, sk_done_buf);
                if (sk_done_buf == nullptr) {
                    hc_down_inj_fp8_tc_epilogue_kernel<<<(r_tot * 8 + 255) / 256, 256, 0, st>>>(
                        tc_partial_buf, W_down.fp8_sc, md, inj_o, R, r_tot, sk, 8);
                }
            } else {
                hc_down_inj_fp8_tc_splitk_kernel<false, 8, FP16><<<dim3(n_bx, sk), 256, 0, st>>>(
                    xn, W_down.fp8, has_inj ? W_inj : nullptr, tc_partial_buf, H4, R, r_tot, sk, cnt,
                    W_down.fp8_sc, md, inj_o, sk_done_buf);
                if (sk_done_buf == nullptr) {
                    hc_down_inj_fp8_tc_epilogue_kernel<<<(r_tot * cnt + 255) / 256, 256, 0, st>>>(
                        tc_partial_buf, W_down.fp8_sc, md, inj_o, R, r_tot, sk, cnt);
                }
            }
            if (cnt == 8) {
                if (use_up_l2) {
                    if constexpr (FP16) {
                        if (enable_dec_r3) {
                            hc_up_mix_fp8_dec_r3_4kw_kernel<true, 8><<<H / 4, 128, 0, st>>>(
                                md, W_up.fp8, W_up.fp8_sc, xn, yo, H, 8);
                        } else {
                            hc_up_mix_fp8_dec_l2_kernel<true, 8, true><<<H / 4, 128, 0, st>>>(
                                md, W_up.fp8, W_up.fp8_sc, xn, yo, H, 8);
                        }
                    } else {
                        hc_up_mix_fp8_dec_l2_kernel<true, 8, false><<<H / 4, 128, 0, st>>>(
                            md, W_up.fp8, W_up.fp8_sc, xn, yo, H, 8);
                    }
                } else {
                    hc_up_mix_fp8_tc_kernel<true, 8, FP16><<<H / 16, 128, 0, st>>>(
                        md, W_up.fp8, W_up.fp8_sc, xn, yo, H, R, 8);
                }
            } else {
                if (use_up_l2) {
                    if constexpr (FP16) {
                        if (enable_dec_r3) {
                            hc_up_mix_fp8_dec_r3_4kw_kernel<false, 8><<<H / 4, 128, 0, st>>>(
                                md, W_up.fp8, W_up.fp8_sc, xn, yo, H, cnt);
                        } else {
                            hc_up_mix_fp8_dec_l2_kernel<false, 8, true><<<H / 4, 128, 0, st>>>(
                                md, W_up.fp8, W_up.fp8_sc, xn, yo, H, cnt);
                        }
                    } else {
                        hc_up_mix_fp8_dec_l2_kernel<false, 8, false><<<H / 4, 128, 0, st>>>(
                            md, W_up.fp8, W_up.fp8_sc, xn, yo, H, cnt);
                    }
                } else {
                    hc_up_mix_fp8_tc_kernel<false, 8, FP16><<<H / 16, 128, 0, st>>>(
                        md, W_up.fp8, W_up.fp8_sc, xn, yo, H, R, cnt);
                }
            }
        } else {
            if (use_down_p3) {
                hc_down_inj_fp8_tc_regdir_p3_kernel<8, 16><<<dim3(n_bx_p3, sk), 256, 0, st>>>(
                    xn, W_down.fp8, has_inj ? W_inj : nullptr, tc_partial_buf, H4, R, sk, cnt,
                    W_down.fp8_sc, md, inj_o, sk_done_buf);
            } else if (cnt == 16) {
                hc_down_inj_fp8_tc_splitk_kernel<true, 16, FP16><<<dim3(n_bx, sk), 256, 0, st>>>(
                    xn, W_down.fp8, has_inj ? W_inj : nullptr, tc_partial_buf, H4, R, r_tot, sk, 16,
                    W_down.fp8_sc, md, inj_o, sk_done_buf);
                if (sk_done_buf == nullptr) {
                    hc_down_inj_fp8_tc_epilogue_kernel<<<(r_tot * 16 + 255) / 256, 256, 0, st>>>(
                        tc_partial_buf, W_down.fp8_sc, md, inj_o, R, r_tot, sk, 16);
                }
            } else {
                hc_down_inj_fp8_tc_splitk_kernel<false, 16, FP16><<<dim3(n_bx, sk), 256, 0, st>>>(
                    xn, W_down.fp8, has_inj ? W_inj : nullptr, tc_partial_buf, H4, R, r_tot, sk, cnt,
                    W_down.fp8_sc, md, inj_o, sk_done_buf);
                if (sk_done_buf == nullptr) {
                    hc_down_inj_fp8_tc_epilogue_kernel<<<(r_tot * cnt + 255) / 256, 256, 0, st>>>(
                        tc_partial_buf, W_down.fp8_sc, md, inj_o, R, r_tot, sk, cnt);
                }
            }
            if (cnt == 16) {
                if (use_up_l2) {
                    if constexpr (FP16) {
                        if (enable_dec_r3) {
                            hc_up_mix_fp8_dec_r3_4kw_kernel<true, 16><<<H / 4, 128, 0, st>>>(
                                md, W_up.fp8, W_up.fp8_sc, xn, yo, H, 16);
                        } else {
                            hc_up_mix_fp8_dec_l2_kernel<true, 16, true><<<H / 4, 128, 0, st>>>(
                                md, W_up.fp8, W_up.fp8_sc, xn, yo, H, 16);
                        }
                    } else {
                        hc_up_mix_fp8_dec_l2_kernel<true, 16, false><<<H / 4, 128, 0, st>>>(
                            md, W_up.fp8, W_up.fp8_sc, xn, yo, H, 16);
                    }
                } else {
                    hc_up_mix_fp8_tc_kernel<true, 16, FP16><<<H / 16, 128, 0, st>>>(
                        md, W_up.fp8, W_up.fp8_sc, xn, yo, H, R, 16);
                }
            } else {
                if (use_up_l2) {
                    if constexpr (FP16) {
                        if (enable_dec_r3) {
                            hc_up_mix_fp8_dec_r3_4kw_kernel<false, 16><<<H / 4, 128, 0, st>>>(
                                md, W_up.fp8, W_up.fp8_sc, xn, yo, H, cnt);
                        } else {
                            hc_up_mix_fp8_dec_l2_kernel<false, 16, true><<<H / 4, 128, 0, st>>>(
                                md, W_up.fp8, W_up.fp8_sc, xn, yo, H, cnt);
                        }
                    } else {
                        hc_up_mix_fp8_dec_l2_kernel<false, 16, false><<<H / 4, 128, 0, st>>>(
                            md, W_up.fp8, W_up.fp8_sc, xn, yo, H, cnt);
                    }
                } else {
                    hc_up_mix_fp8_tc_kernel<false, 16, FP16><<<H / 16, 128, 0, st>>>(
                        md, W_up.fp8, W_up.fp8_sc, xn, yo, H, R, cnt);
                }
            }
        }
    };

    for (int off = 0; off < T; off += 16) {
        const int cnt = (T - off > 16) ? 16 : (T - off);
        const __nv_bfloat16* xn = X_norm_tmp + static_cast<size_t>(off) * H4;
        __nv_bfloat16*       md = M_down_tmp + static_cast<size_t>(off) * R;
        float*            inj_o = Inj_out ? (Inj_out + static_cast<size_t>(off) * 4) : nullptr;
        __nv_bfloat16*       yo = Y_out + static_cast<size_t>(off) * H;
        if (use_fp16_mma) {
            launch_hc_dec_chunk(std::true_type{}, xn, md, inj_o, yo, cnt);
        } else {
            launch_hc_dec_chunk(std::false_type{}, xn, md, inj_o, yo, cnt);
        }
    }

    if (Y_rot_fp16_as_bf16 != nullptr) {
        const int total_warps = T * (H >> 6);
        h64_rotate_to_fp16_kernel<<<(total_warps + 7) / 8, 256, 0, st>>>(
            Y_out, reinterpret_cast<__half*>(Y_rot_fp16_as_bf16), T, H);
    }
    if (want_fp8_out) {
        const float fp8_max = (Y_fp8_act_max > 0.0f) ? Y_fp8_act_max : optc_fp8_prefill_act_max();
        fp8_quantize_bf16_pertok_kernel<<<T, 256, 0, st>>>(Y_out, Y_fp8_out, Y_fp8_sc_out, T, H, 1.0f / fp8_max);
    }
}

// ============================================================================
// Wave S1 (Target 3): Fused Single-Launch FP8 `shared_mlp` Gate + Up + SiLU*Up
//   Decode Kernels (`T = 1..16`, `W_fp8[2 * Is, K]` where `[0..Is-1] = gate`, `[Is..2*Is-1] = up`)
//   - Eliminates `dTmp_s[T, 2*Is]` global write/read AND `swiglu_bf16_kernel` (-40 launches/r!)
//   - Loads `X[T, K]` ONCE per output pair (0.5x X reads & conversions!)
//   - T == 1: 256-CTA (Is/2) x 64T LDG.256 streaming GEMV (1.5 waves on 170 SMs, 0 SMEM, 0B spills)
//   - T == 2..16: `B[8, K]` packs 4 gate rows (`g=0..3`) + 4 up rows (`g=4..7`) into ONE
//     `m16n8k16` FP16-MMA -> `Is/4` = 128 CTAs (exact same SM saturation as regdir_bn8_p3,
//     ZERO Split-K, ZERO turnstile, ZERO extra acc regs, 0B spills, fused BF16x2 SwiGLU store!)
// ============================================================================
inline int& optc_fp8_shared_gu_swiglu_s1_state() noexcept {
    static int mode = []() noexcept -> int {
        const char* v = std::getenv("OPTC_FP8_SHARED_GU_SWIGLU_S1");
        if (!v || !*v) return 1;
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            return 0;
        }
        if (v[0] == '2' && v[1] == '\0') return 2;
        return 1;
    }();
    return mode;
}

inline int optc_fp8_shared_gu_swiglu_s1_mode() noexcept {
    return optc_fp8_shared_gu_swiglu_s1_state();
}

inline void optc_set_fp8_shared_gu_swiglu_s1_mode(int mode) noexcept {
    optc_fp8_shared_gu_swiglu_s1_state() = mode;
}

inline bool optc_fp8_shared_gu_swiglu_s1() noexcept {
    return optc_fp8_shared_gu_swiglu_s1_state() != 0;
}

// T == 1: 1 warp per (gate[row], up[row]) channel, 2 warps/CTA -> Is/2 CTAs (256 CTAs for Is=512!)
__global__ __launch_bounds__(64, 8)
void fp8_e4m3_shared_gu_swiglu_t1_s1_kernel(
    const __nv_bfloat16* __restrict__ X,      // [1, K] BF16
    const uint8_t*       __restrict__ W_fp8,  // [2 * Is, K] E4M3FN
    const float*         __restrict__ W_sc,   // [2 * Is] FP32
    __nv_bfloat16*       __restrict__ Y_out,  // [1, Is] BF16
    int Is, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = static_cast<int>(blockIdx.x) * 2 + warp;
    if (row >= Is) return;

    const uint8_t* wg_row = W_fp8 + static_cast<size_t>(row) * K;
    const uint8_t* wu_row = W_fp8 + static_cast<size_t>(Is + row) * K;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if ((K & 31) == 0) {
        for (int k = lane * 32; k < K; k += 1024) {
            const fp8_u32x8 wg = fp8_r3_ldg256_evict(wg_row + k);
            const fp8_u32x8 wu = fp8_r3_ldg256_evict(wu_row + k);
            const uint32_t wga[8] = {wg.x0, wg.x1, wg.x2, wg.x3, wg.x4, wg.x5, wg.x6, wg.x7};
            const uint32_t wua[8] = {wu.x0, wu.x1, wu.x2, wu.x3, wu.x4, wu.x5, wu.x6, wu.x7};
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const uint4 x4 = __ldg(reinterpret_cast<const uint4*>(X + k + blk * 8));
                const __nv_bfloat162* xv = reinterpret_cast<const __nv_bfloat162*>(&x4);
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t gword = wga[blk * 2 + p];
                    const uint32_t uword = wua[blk * 2 + p];
                    const float2 xf0 = __bfloat1622float2(xv[p * 2 + 0]);
                    const float2 xf1 = __bfloat1622float2(xv[p * 2 + 1]);
                    const float2 gf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(gword & 0xFFFFu));
                    const float2 gf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(gword >> 16));
                    const float2 uf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(uword & 0xFFFFu));
                    const float2 uf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(uword >> 16));
                    acc_g = fmaf(gf0.x, xf0.x, acc_g);
                    acc_g = fmaf(gf0.y, xf0.y, acc_g);
                    acc_g = fmaf(gf1.x, xf1.x, acc_g);
                    acc_g = fmaf(gf1.y, xf1.y, acc_g);
                    acc_u = fmaf(uf0.x, xf0.x, acc_u);
                    acc_u = fmaf(uf0.y, xf0.y, acc_u);
                    acc_u = fmaf(uf1.x, xf1.x, acc_u);
                    acc_u = fmaf(uf1.y, xf1.y, acc_u);
                }
            }
        }
    } else {
        const uint64_t l2_pol = optc_l2_evict_first_policy();
        for (int k = lane * 16; k < K; k += 512) {
            const uint4 wg4 = ldg_stream_u4(reinterpret_cast<const uint4*>(wg_row + k), l2_pol);
            const uint4 wu4 = ldg_stream_u4(reinterpret_cast<const uint4*>(wu_row + k), l2_pol);
            const uint4 x4a = __ldg(reinterpret_cast<const uint4*>(X + k));
            const uint4 x4b = __ldg(reinterpret_cast<const uint4*>(X + k + 8));
            const __nv_bfloat162* xa = reinterpret_cast<const __nv_bfloat162*>(&x4a);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x4b);
            const uint32_t wga[4] = {wg4.x, wg4.y, wg4.z, wg4.w};
            const uint32_t wua[4] = {wu4.x, wu4.y, wu4.z, wu4.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const __nv_bfloat162* xv = (p < 2) ? &xa[p * 2] : &xb[(p - 2) * 2];
                const float2 xf0 = __bfloat1622float2(xv[0]);
                const float2 xf1 = __bfloat1622float2(xv[1]);
                const float2 gf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wga[p] & 0xFFFFu));
                const float2 gf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wga[p] >> 16));
                const float2 uf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wua[p] & 0xFFFFu));
                const float2 uf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wua[p] >> 16));
                acc_g = fmaf(gf0.x, xf0.x, acc_g);
                acc_g = fmaf(gf0.y, xf0.y, acc_g);
                acc_g = fmaf(gf1.x, xf1.x, acc_g);
                acc_g = fmaf(gf1.y, xf1.y, acc_g);
                acc_u = fmaf(uf0.x, xf0.x, acc_u);
                acc_u = fmaf(uf0.y, xf0.y, acc_u);
                acc_u = fmaf(uf1.x, xf1.x, acc_u);
                acc_u = fmaf(uf1.y, xf1.y, acc_u);
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc_g += __shfl_down_sync(0xffffffffu, acc_g, o);
        acc_u += __shfl_down_sync(0xffffffffu, acc_u, o);
    }
    if (lane == 0) {
        const float g = acc_g * __ldg(W_sc + row);
        const float u = acc_u * __ldg(W_sc + Is + row);
        const float out = (g / (1.0f + __expf(-g))) * u;
        Y_out[row] = __float2bfloat16_rn(out);
    }
}

// T == 2..16: Single-Launch Fused Gate + Up + SiLU*Up Register-Direct FP16-MMA Decode Kernel
//   - Grid: Is / 4 CTAs (128 CTAs for Is=512, 160 CTAs for Is=640)
//   - B[8, K]: rows 0..3 = W_gate[row_base..row_base+3], rows 4..7 = W_up[row_base..row_base+3]
//   - 1 single `m16n8k16` computes BOTH gate[0..3] and up[0..3] across all T<=16 tokens!
template <int N_WARPS, int T_MAX>
__global__ __launch_bounds__(
    N_WARPS * 32,
    (N_WARPS == 8) ? 3 : ((T_MAX <= 8) ? 2 : 1)
)
void fp8_e4m3_shared_gu_swiglu_decode_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [T, K] BF16
    const uint8_t*       __restrict__ W_fp8,  // [2 * Is, K] E4M3FN
    const float*         __restrict__ W_sc,   // [2 * Is] FP32
    __nv_bfloat16*       __restrict__ Y_bf16, // [T, Is] BF16
    int T, int Is, int K
) {
    const int row_base = static_cast<int>(blockIdx.x) * 4;
    if (row_base >= Is) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7 (0..3 = gate, 4..7 = up!)
    const int t    = lane & 3;  // 0..3
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int w_row_idx = (g < 4) ? (row_base + g) : (Is + row_base + (g - 4));
    const uint8_t* W_row = W_fp8 + static_cast<size_t>(w_row_idx) * K + t * 16;

    const bool valid_x0 = (g < T);
    const bool valid_x1 = (T_MAX > 8) && ((g + 8) < T);
    const __nv_bfloat16* X_row0 = X_bf16 + static_cast<size_t>(valid_x0 ? g : 0) * K + t * 16;
    const __nv_bfloat16* X_row1 = X_bf16 + static_cast<size_t>(valid_x1 ? (g + 8) : 0) * K + t * 16;

    const int k_beg = warp * 64;
    constexpr int K_STEP = N_WARPS * 64;

    if (k_beg < K) {
        if constexpr (T_MAX <= 8) {
            uint4 w_cur = fp8_p3_ldg_evict_256b_u4(W_row + k_beg, l2_pol);
            uint4 x0l_c = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + k_beg))     : make_uint4(0u, 0u, 0u, 0u);
            uint4 x0h_c = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + k_beg + 8)) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (int k = k_beg; k < K; k += K_STEP) {
                const int kn = k + K_STEP;
                uint4 w_nxt, x0l_n, x0h_n;
                if (kn < K) {
                    w_nxt = fp8_p3_ldg_evict_256b_u4(W_row + kn, l2_pol);
                    x0l_n = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + kn))     : z4;
                    x0h_n = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + kn + 8)) : z4;
                }
                uint32_t ax0[4], ax1[4], ax2[4], ax3[4];
                fp8_p3_cvt_x_pair<8>(valid_x0, false, x0l_c, x0h_c, z4, z4, ax0, ax1, ax2, ax3);
                fp8_p3_mma_k64_f16(acc, w_cur, ax0, ax1, ax2, ax3);
                if (kn < K) {
                    w_cur = w_nxt; x0l_c = x0l_n; x0h_c = x0h_n;
                }
            }
        } else {
            uint4 w_cur = fp8_p3_ldg_evict_256b_u4(W_row + k_beg, l2_pol);
            uint4 x0l_c = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + k_beg))     : make_uint4(0u, 0u, 0u, 0u);
            uint4 x0h_c = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + k_beg + 8)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 x1l_c = valid_x1 ? __ldg(reinterpret_cast<const uint4*>(X_row1 + k_beg))     : make_uint4(0u, 0u, 0u, 0u);
            uint4 x1h_c = valid_x1 ? __ldg(reinterpret_cast<const uint4*>(X_row1 + k_beg + 8)) : make_uint4(0u, 0u, 0u, 0u);
            for (int k = k_beg; k < K; k += K_STEP) {
                const int kn = k + K_STEP;
                uint4 w_nxt, x0l_n, x0h_n, x1l_n, x1h_n;
                if (kn < K) {
                    w_nxt = fp8_p3_ldg_evict_256b_u4(W_row + kn, l2_pol);
                    x0l_n = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + kn))     : make_uint4(0u, 0u, 0u, 0u);
                    x0h_n = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + kn + 8)) : make_uint4(0u, 0u, 0u, 0u);
                    x1l_n = valid_x1 ? __ldg(reinterpret_cast<const uint4*>(X_row1 + kn))     : make_uint4(0u, 0u, 0u, 0u);
                    x1h_n = valid_x1 ? __ldg(reinterpret_cast<const uint4*>(X_row1 + kn + 8)) : make_uint4(0u, 0u, 0u, 0u);
                }
                uint32_t ax0[4], ax1[4], ax2[4], ax3[4];
                fp8_p3_cvt_x_pair<16>(valid_x0, valid_x1, x0l_c, x0h_c, x1l_c, x1h_c, ax0, ax1, ax2, ax3);
                fp8_p3_mma_k64_f16(acc, w_cur, ax0, ax1, ax2, ax3);
                if (kn < K) {
                    w_cur = w_nxt; x0l_c = x0l_n; x0h_c = x0h_n; x1l_c = x1l_n; x1h_c = x1h_n;
                }
            }
        }
    }

    __shared__ alignas(16) float sm[N_WARPS][T_MAX][8];
    sm[warp][g][t * 2 + 0] = acc[0];
    sm[warp][g][t * 2 + 1] = acc[1];
    if constexpr (T_MAX > 8) {
        sm[warp][g + 8][t * 2 + 0] = acc[2];
        sm[warp][g + 8][t * 2 + 1] = acc[3];
    }
    __syncthreads();

    // Fused SwiGLU epilogue: cols 0..3 = gate, cols 4..7 = up -> vectorized bf16x2 store!
    constexpr int EP_PAIRS = T_MAX * 2;
    if (tid < EP_PAIRS) {
        const int tk = tid >> 1;
        const int c2 = (tid & 1) * 2; // 0 or 2
        if (tk < T) {
            float g0 = sm[0][tk][c2 + 0], g1 = sm[0][tk][c2 + 1];
            float u0 = sm[0][tk][c2 + 4], u1 = sm[0][tk][c2 + 5];
            #pragma unroll
            for (int w = 1; w < N_WARPS; ++w) {
                g0 += sm[w][tk][c2 + 0];
                g1 += sm[w][tk][c2 + 1];
                u0 += sm[w][tk][c2 + 4];
                u1 += sm[w][tk][c2 + 5];
            }
            const float2 sc_g = __ldg(reinterpret_cast<const float2*>(W_sc + row_base + c2));
            const float2 sc_u = __ldg(reinterpret_cast<const float2*>(W_sc + Is + row_base + c2));
            const float gv0 = g0 * sc_g.x, gv1 = g1 * sc_g.y;
            const float uv0 = u0 * sc_u.x, uv1 = u1 * sc_u.y;
            const float o0  = (gv0 / (1.0f + __expf(-gv0))) * uv0;
            const float o1  = (gv1 / (1.0f + __expf(-gv1))) * uv1;
            *reinterpret_cast<__nv_bfloat162*>(Y_bf16 + static_cast<size_t>(tk) * Is + row_base + c2) =
                __floats2bfloat162_rn(o0, o1);
        }
    }
}

inline void launch_fp8_e4m3_shared_gu_swiglu_decode(
    const __nv_bfloat16* X_bf16, // [T, K] BF16
    const uint8_t*       W_fp8,  // [2 * Is, K] E4M3FN
    const float*         W_sc,   // [2 * Is] FP32
    __nv_bfloat16*       Y_bf16, // [T, Is] BF16
    int T, int Is, int K,
    cudaStream_t stream = nullptr,
    int mode_override = -1
) {
    if (T <= 0 || Is <= 0 || K <= 0) return;
    if (T == 1) {
        fp8_e4m3_shared_gu_swiglu_t1_s1_kernel<<<(Is + 1) / 2, 64, 0, stream>>>(
            X_bf16, W_fp8, W_sc, Y_bf16, Is, K);
        return;
    }
    const int mode = (mode_override >= 0) ? mode_override : optc_fp8_shared_gu_swiglu_s1_mode();
    for (int off = 0; off < T; off += 16) {
        const int tc = (T - off > 16) ? 16 : (T - off);
        const __nv_bfloat16* xr = X_bf16 + static_cast<size_t>(off) * K;
        __nv_bfloat16*       yr = Y_bf16 + static_cast<size_t>(off) * Is;
        if (mode == 2) {
            if (tc <= 8) {
                fp8_e4m3_shared_gu_swiglu_decode_kernel<8, 8><<<Is / 4, 256, 0, stream>>>(
                    xr, W_fp8, W_sc, yr, tc, Is, K);
            } else {
                fp8_e4m3_shared_gu_swiglu_decode_kernel<8, 16><<<Is / 4, 256, 0, stream>>>(
                    xr, W_fp8, W_sc, yr, tc, Is, K);
            }
        } else {
            if (tc <= 8) {
                fp8_e4m3_shared_gu_swiglu_decode_kernel<16, 8><<<Is / 4, 512, 0, stream>>>(
                    xr, W_fp8, W_sc, yr, tc, Is, K);
            } else {
                fp8_e4m3_shared_gu_swiglu_decode_kernel<16, 16><<<Is / 4, 512, 0, stream>>>(
                    xr, W_fp8, W_sc, yr, tc, Is, K);
            }
        }
    }
}

} // namespace optc::kernels
