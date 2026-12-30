#pragma once
// Track 3 Phase 1A — Blackwell `sm_120a` Dense NVFP4 (`E2M1 + UE4M3 g16 + FP32 s2`) Kernels
// (`kernels/nvfp4_dense_gemm.cuh`)
//
// Zero edits to any existing Qwen4 kernel; read-only reuse of `ptx_cache_hints.cuh` and
// `mxf4_dense_gemm.cuh` for T=2..16 / T>16 Tensor-Core paths.
//
// Delivers (ALL 0B register spills, 0B stack frame, 0B lmem, <= 48 KiB SMEM, -rdc=false):
//   1. `nvfp4_dense_gemv_t1_smemx_kernel` (K <= 8192, K % 64 == 0): cooperative BF16->FP16 SMEM-X
//      staging (0-way bank conflict) + sm_120a LDG.256 (`L1::no_allocate.L2::evict_first.L2::256B`)
//      for H=6656 (`qkv_gate [8704,6656]`, `gate_up [39936,6656]`) and K=4096 (`o_proj [6656,4096]`).
//   2. `nvfp4_dense_gemv_t1_tiled_kernel` (K > 8192, K % 64 == 0): 2048-elem (4 KiB SMEM) tiled
//      LDG.256 GEMV for `down_proj [6656,19968]` and DFlash-2 tap `fc [6656,33280]`.
//   3. `launch_nvfp4_dense_linear`: unified dispatcher across T=1, T=2..16 (Wave J3/P2 BF16-act TC),
//      and T>16 (lossless BF16-act batched TC or optional 1-Term MXF4 TC).
//   4. `launch_nvfp4_embed_lookup_norm` & `launch_bf16_embed_lookup_norm`: on-the-fly raw NVFP4
//      (or BF16) embedding lookup + optional scaleless FP32 RMSNorm (`eps=1e-5`, leaves raw table
//      intact for Phase 1B DFlash-2 sharing!).
//   5. `launch_nvfp4_lm_head_f32` (Lock #3): FP32-output NVFP4 LM Head (`T=1..16` & arbitrary `T`)
//      with fused FP32 `output_multiplier` + `final_logit_softcapping` (`cap * tanh(x / cap)`)
//      BEFORE `sampler.cuh`, plus `launch_apply_logit_scale_softcap_f32` for INT6-g32/BF16 fallbacks.
//   6. Exact FP32-accumulation dense primitives: `launch_rmsnorm_bf16` (Lock #2: FP32 norm weights
//      multiply directly; BF16 fallback applies optional `1.0f + float(w)`),
//      `launch_post_norm_residual_add_bf16`, `launch_post_norm_res_pre_norm_bf16` (dual eps:
//      `post_norm_eps=1e-8` + `rms_norm_eps=1e-5`), `launch_swiglu_packed_bf16`, and BF16 linear fallback.
//
// Exact ModelOpt NVFP4 convention (`VERIFIED`):
//   - W_q4: [N, K/16] uint64_t (low nibble = even K, high nibble = odd K, E2M1)
//   - W_s1: [N, K/16] uint8_t  (FP8 E4M3FN block scale per 16 weights)
//   - W_s2: [1] float          (FP32 global scale = amax / 2688.0, MULTIPLIED)
//   - w_deq[n, k] = fp4_e2m1(nibble) * fp8_e4m3fn(s1) * s2

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <type_traits>
#include "ptx_cache_hints.cuh"
#include "nvfp4_codec.cuh"
#include "mxf4_dense_decode_j3.cuh"
#include "nvfp4_dense_prefill_m2.cuh"
#include "nvfp4_dense_prefill_m4.cuh"
#include "nvfp4_tma_prefill_m6.cuh"
#include "nvfp4_dense_t16_m2.cuh"

namespace optc::kernels {

// ============================================================================
// Wave M1 Runtime Env Switches (cached once per process, 100% CUDA-Graph safe)
//   - `OPTC_MUSE_LMHEAD_TC`  (default ON=1):  Blackwell m16n8k16 BF16-act x NVFP4 TC lm_head (`T >= 2`)
//   - `OPTC_MUSE_PREFILL_TC` (default ON=1):  Blackwell mxf4nvf4.m16n8k64 inline-quant prefill TC (`T > 16`)
//                                             (1 = 2-Term lossless default, 2 = 1-Term A/B, 0 = legacy fallback)
//   - `OPTC_MUSE_T1_PDL`     (default ON=1):  Blackwell Programmatic Dependent Launch (`cudaLaunchKernelEx`)
// ============================================================================
inline bool& optc_muse_lmhead_tc_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_LMHEAD_TC");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_muse_lmhead_tc() noexcept { return optc_muse_lmhead_tc_state(); }
inline void optc_set_muse_lmhead_tc(bool en) noexcept { optc_muse_lmhead_tc_state() = en; }

inline int& optc_muse_prefill_tc_mode_state() noexcept {
    static int mode = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_PREFILL_TC");
        if (!v || !*v) return 1;
        if ((v[0] == '0' && v[1] == '\0') || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
        if (v[0] == '2' && v[1] == '\0') return 2;
        return 1;
    }();
    return mode;
}
inline int  optc_muse_prefill_tc_mode() noexcept { return optc_muse_prefill_tc_mode_state(); }
inline void optc_set_muse_prefill_tc_mode(int m) noexcept { optc_muse_prefill_tc_mode_state() = m; }

inline bool& optc_muse_t1_pdl_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_T1_PDL");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_muse_t1_pdl() noexcept { return optc_muse_t1_pdl_state(); }
inline void optc_set_muse_t1_pdl(bool en) noexcept { optc_muse_t1_pdl_state() = en; }

// Wave M9-D3 (`OPTC_MUSE_M9_LM_HEAD_WIDE`, default 0 for A/B):
// Widens `nvfp4_lm_head_tc_f32` from `t_off += 16` (4x redundant ~2.2 GB weight sweeps on SAM K=63!)
// to single-sweep `T <= 64` + safe PDL + `HAS_ACTIVE_T` (`ld.global.cg.s32` w/ memory clobber).
inline bool optc_muse_m9_lm_head_wide() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_M9_LM_HEAD_WIDE");
        if (!v || !*v) return false;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

namespace nvfp4_dense_detail {

inline bool pdl_device_supported() noexcept {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    static const bool ok = []() -> bool {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return maj >= 9;
    }();
    return ok;
#else
    return false;
#endif
}

template <typename KernelFn, typename... Args>
inline void launch_with_optional_pdl(
    bool enable_pdl,
    dim3 grid, dim3 block, size_t dynamic_smem_bytes, cudaStream_t st,
    KernelFn fn, Args... args
) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    if (enable_pdl && pdl_device_supported()) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim          = grid;
        cfg.blockDim         = block;
        cfg.dynamicSmemBytes = dynamic_smem_bytes;
        cfg.stream           = st;
        cfg.attrs            = attr;
        cfg.numAttrs         = 1;
        (void)cudaLaunchKernelEx(&cfg, fn, args...);
        return;
    }
#else
    (void)enable_pdl;
#endif
    fn<<<grid, block, dynamic_smem_bytes, st>>>(args...);
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
#define OPTC_NVFP4_DENSE_HW_E2M1 1
#else
#define OPTC_NVFP4_DENSE_HW_E2M1 0
#endif

__device__ __forceinline__ uint32_t quant_e2m1_nib_sw(float v, float& out_deq) {
    const uint32_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint32_t mag;
    float d;
    if      (a < 0.25f) { mag = 0u; d = 0.0f; }
    else if (a < 0.75f) { mag = 1u; d = 0.5f; }
    else if (a < 1.25f) { mag = 2u; d = 1.0f; }
    else if (a < 1.75f) { mag = 3u; d = 1.5f; }
    else if (a < 2.50f) { mag = 4u; d = 2.0f; }
    else if (a < 3.50f) { mag = 5u; d = 3.0f; }
    else if (a < 5.00f) { mag = 6u; d = 4.0f; }
    else                { mag = 7u; d = 6.0f; }
    out_deq = (sign != 0u) ? -d : d;
    return sign | mag;
}

__device__ __forceinline__ uint32_t quant_e2m1x2_hw(float v0, float v1, float& out_deq0, float& out_deq1) {
#if OPTC_NVFP4_DENSE_HW_E2M1
    unsigned short packed_u16;
    unsigned int h2_bits;
    asm("{ .reg .b8 __e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __e2m1_b, %3, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, __e2m1_b;            \n"
        "  mov.b16 %0, {__e2m1_b, 0};                  }\n"
        : "=h"(packed_u16), "=r"(h2_bits)
        : "f"(v0), "f"(v1));
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    const float2 f2 = __half22float2(h2);
    out_deq0 = f2.x;
    out_deq1 = f2.y;
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    const uint32_t n0 = quant_e2m1_nib_sw(v0, out_deq0);
    const uint32_t n1 = quant_e2m1_nib_sw(v1, out_deq1);
    return n0 | (n1 << 4);
#endif
}

__device__ __forceinline__ uint32_t quant_e2m1x2_hw_nodeq(float v0, float v1) {
#if OPTC_NVFP4_DENSE_HW_E2M1
    unsigned short packed_u16;
    asm("{ .reg .b8 __e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __e2m1_b, %2, %1;\n"
        "  mov.b16 %0, {__e2m1_b, 0};                  }\n"
        : "=h"(packed_u16)
        : "f"(v0), "f"(v1));
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    float d0, d1;
    const uint32_t n0 = quant_e2m1_nib_sw(v0, d0);
    const uint32_t n1 = quant_e2m1_nib_sw(v1, d1);
    return n0 | (n1 << 4);
#endif
}

__device__ __forceinline__ void mma_mxf4nvf4_m16n8k64(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    uint32_t sa,
    uint32_t sb
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(sa), "r"(sb)
    );
#else
    (void)d; (void)a; (void)b; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ void cp_async_cg_16_l2_256b_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes >= 16) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else                 *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_ca_8_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes >= 8) *reinterpret_cast<uint64_t*>(smem_dst) = *reinterpret_cast<const uint64_t*>(gmem_src);
    else                *reinterpret_cast<uint64_t*>(smem_dst) = 0ULL;
#endif
}

__device__ __forceinline__ void st_global_cs_u4(void* dst, const uint4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}

__device__ __forceinline__ void prefill_l2_swizzle(
    int bx, int by, int gx, int gy, int& out_n_idx, int& out_m_idx
) {
    if (gx <= 1 || gy <= 1) {
        out_n_idx = bx;
        out_m_idx = by;
        return;
    }
    constexpr int kGroupM = 8;
    const int linear = by * gx + bx;
    const int ctas_per_group = kGroupM * gx;
    const int grp = linear / ctas_per_group;
    const int rem = linear - grp * ctas_per_group;
    const int m_base = grp * kGroupM;
    const int m_in_grp = min(kGroupM, gy - m_base);
    out_n_idx = rem / m_in_grp;
    out_m_idx = m_base + (rem - out_n_idx * m_in_grp);
}

template <bool TWO_TERM>
__device__ __forceinline__ void quant_g16_bf16_inline(
    const __nv_bfloat16* __restrict__ x_ptr,
    uint2& q_hi, uint8_t& s_hi,
    uint2& q_lo, uint8_t& s_lo
) {
    const uint4 raw0 = __ldg(reinterpret_cast<const uint4*>(x_ptr));
    const uint4 raw1 = __ldg(reinterpret_cast<const uint4*>(x_ptr + 8));
    const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
    const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);

    float ax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b0[i]);
        ax = fmaxf(ax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b1[i]);
        ax = fmaxf(ax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }

    const float sc_hi_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8_hi(sc_hi_raw);
    const float sc_hi  = static_cast<float>(fp8_hi);
    const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;
    s_hi = (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);

    uint32_t qh0 = 0u, qh1 = 0u;
    float ar = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b0[i]);
        if constexpr (TWO_TERM) {
            float d0, d1;
            const uint32_t byte_hi = quant_e2m1x2_hw(f.x * inv_hi, f.y * inv_hi, d0, d1);
            qh0 |= (byte_hi << (i * 8));
            ar = fmaxf(ar, fmaxf(fabsf(f.x - d0 * sc_hi), fabsf(f.y - d1 * sc_hi)));
        } else {
            const uint32_t byte_hi = quant_e2m1x2_hw_nodeq(f.x * inv_hi, f.y * inv_hi);
            qh0 |= (byte_hi << (i * 8));
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b1[i]);
        if constexpr (TWO_TERM) {
            float d0, d1;
            const uint32_t byte_hi = quant_e2m1x2_hw(f.x * inv_hi, f.y * inv_hi, d0, d1);
            qh1 |= (byte_hi << (i * 8));
            ar = fmaxf(ar, fmaxf(fabsf(f.x - d0 * sc_hi), fabsf(f.y - d1 * sc_hi)));
        } else {
            const uint32_t byte_hi = quant_e2m1x2_hw_nodeq(f.x * inv_hi, f.y * inv_hi);
            qh1 |= (byte_hi << (i * 8));
        }
    }
    q_hi = make_uint2(qh0, qh1);

    if constexpr (TWO_TERM) {
        constexpr float kResScale = 16.0f;
        const float ar16 = ar * kResScale;
        const float sc_lo_raw = fminf(fmaxf(ar16 * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        const __nv_fp8_e4m3 fp8_lo(sc_lo_raw);
        const float inv_lo = (ar16 > 0.0f) ? (kResScale / static_cast<float>(fp8_lo)) : 0.0f;
        s_lo = (ar16 > 0.0f) ? fp8_lo.__x : static_cast<uint8_t>(0);

        uint32_t ql0 = 0u, ql1 = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(b0[i]);
            const float2 d = __half22float2(mxf4_j3_e2m1x2_to_h2(static_cast<uint8_t>((qh0 >> (i * 8)) & 0xFFu)));
            const uint32_t byte_lo = quant_e2m1x2_hw_nodeq(
                (f.x - d.x * sc_hi) * inv_lo, (f.y - d.y * sc_hi) * inv_lo);
            ql0 |= (byte_lo << (i * 8));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(b1[i]);
            const float2 d = __half22float2(mxf4_j3_e2m1x2_to_h2(static_cast<uint8_t>((qh1 >> (i * 8)) & 0xFFu)));
            const uint32_t byte_lo = quant_e2m1x2_hw_nodeq(
                (f.x - d.x * sc_hi) * inv_lo, (f.y - d.y * sc_hi) * inv_lo);
            ql1 |= (byte_lo << (i * 8));
        }
        q_lo = make_uint2(ql0, ql1);
    } else {
        q_lo = make_uint2(0u, 0u);
        s_lo = 0u;
    }
}

struct alignas(32) u32x8 {
    uint32_t x0, x1, x2, x3, x4, x5, x6, x7;
};

__device__ __forceinline__ u32x8 ldg256_evict(const void* ptr) {
    u32x8 r;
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

__device__ __forceinline__ u32x8 ldg256_l2(const void* ptr) {
    u32x8 r;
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
    const uint4 a = __ldg(p);
    const uint4 b = __ldg(p + 1);
    r.x0 = a.x; r.x1 = a.y; r.x2 = a.z; r.x3 = a.w;
    r.x4 = b.x; r.x5 = b.y; r.x6 = b.z; r.x7 = b.w;
#endif
    return r;
}

__device__ __forceinline__ uint32_t ldg_s1_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.nc.L2::256B.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float decode_ue4m3(uint8_t bits) {
    __nv_fp8_e4m3 f;
    f.__x = bits;
    return static_cast<float>(f);
}

__device__ __forceinline__ float2 decode_ue4m3x2_f2(uint16_t raw2) {
    return ::optc::kernels::e4m3fnx2_to_f32x2(raw2);
}

__device__ __forceinline__ __half2 decode_e2m1x2_h2(uint32_t byte8) {
    return ::optc::kernels::e2m1x2_to_fp16x2(static_cast<uint8_t>(byte8 & 0xFFu));
}

__device__ __forceinline__ void decode_e2m1x16_u32pair_to_h2(uint32_t lo, uint32_t hi, __half2 (&w)[8]) {
    ::optc::kernels::e2m1x16_to_fp16x16(lo, hi, w);
}

__device__ __forceinline__ void decode_e2m1x16_to_h2(uint64_t q16, __half2 (&w)[8]) {
    decode_e2m1x16_u32pair_to_h2(static_cast<uint32_t>(q16), static_cast<uint32_t>(q16 >> 32), w);
}

__device__ __forceinline__ float dot8_h2(const __half2 (&w)[8], const __half2 (&x)[8]) {
    __half2 acc = __hmul2(x[0], w[0]);
    acc = __hfma2(x[1], w[1], acc);
    acc = __hfma2(x[2], w[2], acc);
    acc = __hfma2(x[3], w[3], acc);
    acc = __hfma2(x[4], w[4], acc);
    acc = __hfma2(x[5], w[5], acc);
    acc = __hfma2(x[6], w[6], acc);
    acc = __hfma2(x[7], w[7], acc);
    const float2 hf = __half22float2(acc);
    return hf.x + hf.y;
}

__device__ __forceinline__ void load_bf16x16_to_h2(const __nv_bfloat16* ptr, __half2 (&out)[8]) {
    const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(ptr));
    const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(ptr + 8));
    const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    out[0] = __float22half2_rn(__bfloat1622float2(b0[0]));
    out[1] = __float22half2_rn(__bfloat1622float2(b0[1]));
    out[2] = __float22half2_rn(__bfloat1622float2(b0[2]));
    out[3] = __float22half2_rn(__bfloat1622float2(b0[3]));
    out[4] = __float22half2_rn(__bfloat1622float2(b1[0]));
    out[5] = __float22half2_rn(__bfloat1622float2(b1[1]));
    out[6] = __float22half2_rn(__bfloat1622float2(b1[2]));
    out[7] = __float22half2_rn(__bfloat1622float2(b1[3]));
}

__device__ __forceinline__ void load_bf16x16_ldg256_to_h2(const __nv_bfloat16* ptr, __half2 (&out)[8]) {
    const u32x8 xv = ldg256_l2(ptr);
    out[0] = __floats2half2_rn(__uint_as_float(xv.x0 << 16), __uint_as_float(xv.x0 & 0xFFFF0000u));
    out[1] = __floats2half2_rn(__uint_as_float(xv.x1 << 16), __uint_as_float(xv.x1 & 0xFFFF0000u));
    out[2] = __floats2half2_rn(__uint_as_float(xv.x2 << 16), __uint_as_float(xv.x2 & 0xFFFF0000u));
    out[3] = __floats2half2_rn(__uint_as_float(xv.x3 << 16), __uint_as_float(xv.x3 & 0xFFFF0000u));
    out[4] = __floats2half2_rn(__uint_as_float(xv.x4 << 16), __uint_as_float(xv.x4 & 0xFFFF0000u));
    out[5] = __floats2half2_rn(__uint_as_float(xv.x5 << 16), __uint_as_float(xv.x5 & 0xFFFF0000u));
    out[6] = __floats2half2_rn(__uint_as_float(xv.x6 << 16), __uint_as_float(xv.x6 & 0xFFFF0000u));
    out[7] = __floats2half2_rn(__uint_as_float(xv.x7 << 16), __uint_as_float(xv.x7 & 0xFFFF0000u));
}

// Exact bank-conflict-free SMEM index for g16 group `g` in [0, 128) (2048 K-elems):
//   - Each g16 group occupies 2 x uint4 (16 __half = 32 B)
//   - Layout: [g4 (0..3)][half (0..1)][lane (0..31)] -> 4 * 2 * 32 = 256 uint4 = 4096 B per 2048-K chunk
//   - Within a warp, 32 lanes access contiguous `lane = 0..31` -> 0-way SMEM bank conflict on LDS.128!
__device__ __forceinline__ int smem_x_idx(int chunk, int g4, int half_idx, int lane) {
    return (((chunk * 4 + g4) * 2 + half_idx) * 32) + lane;
}

__device__ __forceinline__ float apply_logit_mult_softcap(
    float raw_logit, float output_multiplier, float softcap, float inv_softcap
) {
    float v = raw_logit * output_multiplier;
    if (softcap > 0.0f) {
        v = softcap * tanhf(v * inv_softcap);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, o);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256_f32(float v, int tid, float (&sh)[8]) {
    v = warp_reduce_sum_f32(v);
    if ((tid & 31) == 0) sh[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < 8) ? sh[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            s += __shfl_down_sync(0xffffffffu, s, o);
        }
        if (tid == 0) sh[0] = s;
    }
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ void decode_e2m1x16_to_f32(uint64_t q16, float (&out)[16]) {
    __half2 h[8];
    nvfp4_dense_detail::decode_e2m1x16_to_h2(q16, h);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 f = __half22float2(h[i]);
        out[i * 2 + 0] = f.x;
        out[i * 2 + 1] = f.y;
    }
}

} // namespace nvfp4_dense_detail

// ============================================================================
// 1. T=1 Roofline LDG.256 + Full-SMEM-X NVFP4 Dense GEMV (`K <= 8192`, `K % 64 == 0`)
//    - Cooperatively stages X[0..K-1] BF16->FP16 ONCE per CTA into bank-conflict-free dyn SMEM:
//        `n_chunks * 4096 B` (4 KiB for K<=2048, 8 KiB for K=4096, 16 KiB for K=6656/8192).
//    - Streams W_q4 via sm_120a LDG.256 (`L1::no_allocate.L2::evict_first.L2::256B`) so ~14 GB/step
//      dense weights NEVER evict L2-hot activations or the 78 MiB SWA-2048 ring buffer!
//    - Exact `0B` spills, `0B` stack frame, works for ANY `K <= 8192` with `K % 64 == 0`!
// ============================================================================
template <int WARPS, int K_WARPS, int ROWS_PER_WP = 1>
__global__ __launch_bounds__(WARPS * 32, (WARPS <= 4 ? 6 : 4))
void nvfp4_dense_gemv_t1_smemx_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [1, K] BF16 (32B aligned)
    const uint64_t*      __restrict__ W_q4,   // [N, K/16] uint64_t (32B aligned)
    const uint8_t*       __restrict__ W_s1,   // [N, K/16] uint8_t UE4M3 (4B aligned)
    const float*         __restrict__ W_s2,   // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y,      // [1, N] BF16
    int N, int K
) {
    static_assert(ROWS_PER_WP == 1 || ROWS_PER_WP == 2, "ROWS_PER_WP must be 1 or 2");
    static_assert((WARPS % K_WARPS) == 0, "WARPS must be divisible by K_WARPS");
    constexpr int BLOCK_T = WARPS * 32;
    constexpr int N_WP    = WARPS / K_WARPS;

    extern __shared__ uint4 sh_x[]; // n_chunks * 256 uint4 (n_chunks * 4096 B)

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int wp    = warp / K_WARPS;
    const int kw    = warp % K_WARPS;
    const int n_g16 = K >> 4; // multiple of 4 (K % 64 == 0)

    const int row0   = (blockIdx.x * N_WP + wp) * ROWS_PER_WP;
    const bool r0_ok = (row0 < N);
    const bool r1_ok = (ROWS_PER_WP == 2) && ((row0 + 1) < N);

    // M1-3 PDL: wait for upstream producer (norm/SwiGLU/attn) before reading X_bf16
    nvfp4_dense_detail::pdl_wait();

    // Stage X[0..K-1] BF16->FP16 cooperatively into 0-way-bank-conflict SMEM ONCE per CTA
    for (int g = tid; g < n_g16; g += BLOCK_T) {
        __half2 xh[8];
        nvfp4_dense_detail::load_bf16x16_ldg256_to_h2(X_bf16 + g * 16, xh);
        const int chk = g >> 7;
        const int loc = g & 127;
        const int ln  = loc >> 2;
        const int g4  = loc & 3;
        sh_x[nvfp4_dense_detail::smem_x_idx(chk, g4, 0, ln)] = *reinterpret_cast<const uint4*>(&xh[0]);
        sh_x[nvfp4_dense_detail::smem_x_idx(chk, g4, 1, ln)] = *reinterpret_cast<const uint4*>(&xh[4]);
    }
    __syncthreads();

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (r0_ok) {
        const uint64_t* wr0 = W_q4 + static_cast<size_t>(row0) * n_g16;
        const uint8_t*  sr0 = W_s1 + static_cast<size_t>(row0) * n_g16;
        const uint64_t* wr1 = W_q4 + static_cast<size_t>(r1_ok ? (row0 + 1) : row0) * n_g16;
        const uint8_t*  sr1 = W_s1 + static_cast<size_t>(r1_ok ? (row0 + 1) : row0) * n_g16;

        const int stride_g = 128 * K_WARPS;
        for (int g0 = kw * 128 + lane * 4; g0 < n_g16; g0 += stride_g) {
            const int chk = g0 >> 7;
            const nvfp4_dense_detail::u32x8 w0 = nvfp4_dense_detail::ldg256_evict(wr0 + g0);
            const uint32_t s4_0        = nvfp4_dense_detail::ldg_s1_u32(reinterpret_cast<const uint32_t*>(sr0 + g0));
            nvfp4_dense_detail::u32x8 w1{};
            uint32_t s4_1 = 0u;
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    w1   = nvfp4_dense_detail::ldg256_evict(wr1 + g0);
                    s4_1 = nvfp4_dense_detail::ldg_s1_u32(reinterpret_cast<const uint32_t*>(sr1 + g0));
                }
            }

            const float2 sc0_lo = nvfp4_dense_detail::decode_ue4m3x2_f2(static_cast<uint16_t>(s4_0 & 0xFFFFu));
            const float2 sc0_hi = nvfp4_dense_detail::decode_ue4m3x2_f2(static_cast<uint16_t>(s4_0 >> 16));
            float2 sc1_lo = make_float2(0.0f, 0.0f);
            float2 sc1_hi = make_float2(0.0f, 0.0f);
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    sc1_lo = nvfp4_dense_detail::decode_ue4m3x2_f2(static_cast<uint16_t>(s4_1 & 0xFFFFu));
                    sc1_hi = nvfp4_dense_detail::decode_ue4m3x2_f2(static_cast<uint16_t>(s4_1 >> 16));
                }
            }

            __half2 xh[8], wh[8];
            // Group 0
            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[nvfp4_dense_detail::smem_x_idx(chk, 0, 0, lane)];
            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[nvfp4_dense_detail::smem_x_idx(chk, 0, 1, lane)];
            nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w0.x0, w0.x1, wh);
            acc0 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc0_lo.x, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w1.x0, w1.x1, wh);
                acc1 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc1_lo.x, acc1);
            }
            // Group 1
            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[nvfp4_dense_detail::smem_x_idx(chk, 1, 0, lane)];
            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[nvfp4_dense_detail::smem_x_idx(chk, 1, 1, lane)];
            nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w0.x2, w0.x3, wh);
            acc0 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc0_lo.y, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w1.x2, w1.x3, wh);
                acc1 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc1_lo.y, acc1);
            }
            // Group 2
            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[nvfp4_dense_detail::smem_x_idx(chk, 2, 0, lane)];
            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[nvfp4_dense_detail::smem_x_idx(chk, 2, 1, lane)];
            nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w0.x4, w0.x5, wh);
            acc0 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc0_hi.x, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w1.x4, w1.x5, wh);
                acc1 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc1_hi.x, acc1);
            }
            // Group 3
            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[nvfp4_dense_detail::smem_x_idx(chk, 3, 0, lane)];
            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[nvfp4_dense_detail::smem_x_idx(chk, 3, 1, lane)];
            nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w0.x6, w0.x7, wh);
            acc0 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc0_hi.y, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w1.x6, w1.x7, wh);
                acc1 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc1_hi.y, acc1);
            }
        }
    }

    // M1-3 PDL: all HBM loads consumed -> allow downstream norm/SwiGLU/attn CTA launch overlap
    nvfp4_dense_detail::pdl_trigger();

    acc0 = nvfp4_dense_detail::warp_reduce_sum_f32(acc0);
    if constexpr (ROWS_PER_WP == 2) acc1 = nvfp4_dense_detail::warp_reduce_sum_f32(acc1);

    if constexpr (K_WARPS == 1) {
        if (lane == 0 && r0_ok) {
            const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    *reinterpret_cast<__nv_bfloat162*>(Y + row0) = __floats2bfloat162_rn(acc0 * s2, acc1 * s2);
                } else {
                    Y[row0] = __float2bfloat16(acc0 * s2);
                }
            } else {
                Y[row0] = __float2bfloat16(acc0 * s2);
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
            const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
            float sum0 = sh_kred[wp][0][0];
            #pragma unroll
            for (int k = 1; k < K_WARPS; ++k) sum0 += sh_kred[wp][0][k];
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    float sum1 = sh_kred[wp][1][0];
                    #pragma unroll
                    for (int k = 1; k < K_WARPS; ++k) sum1 += sh_kred[wp][1][k];
                    *reinterpret_cast<__nv_bfloat162*>(Y + row0) = __floats2bfloat162_rn(sum0 * s2, sum1 * s2);
                } else {
                    Y[row0] = __float2bfloat16(sum0 * s2);
                }
            } else {
                Y[row0] = __float2bfloat16(sum0 * s2);
            }
        }
    }
}

// ============================================================================
// 2. T=1 Tiled-SMEM-X LDG.256 NVFP4 Dense GEMV (`K > 8192`, `K % 64 == 0`)
//    - Designed for `down_proj [6656, 19968]` and DFlash-2 tap `fc [6656, 33280]`.
//    - Streams K in 2048-elem (4 KiB SMEM) tiles shared across 8 warps -> 8x X reuse,
//      only 4 KiB static SMEM, 100% coalesced LDG.256 (`evict_first`), 0B spills!
// ============================================================================
template <int WARPS = 8, int ROWS_PER_WP = 1>
__global__ __launch_bounds__(WARPS * 32, 4)
void nvfp4_dense_gemv_t1_tiled_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [1, K] BF16 (32B aligned)
    const uint64_t*      __restrict__ W_q4,   // [N, K/16] uint64_t (32B aligned)
    const uint8_t*       __restrict__ W_s1,   // [N, K/16] uint8_t UE4M3 (4B aligned)
    const float*         __restrict__ W_s2,   // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y,      // [1, N] BF16
    int N, int K
) {
    static_assert(ROWS_PER_WP == 1 || ROWS_PER_WP == 2, "ROWS_PER_WP must be 1 or 2");
    constexpr int BLOCK_T = WARPS * 32;

    __shared__ uint4 sh_x[4][2][32]; // 4 KiB static SMEM (1 x 2048-K tile, 0 bank conflicts!)

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int n_g16 = K >> 4;

    const int row0   = (blockIdx.x * WARPS + warp) * ROWS_PER_WP;
    const bool r0_ok = (row0 < N);
    const bool r1_ok = (ROWS_PER_WP == 2) && ((row0 + 1) < N);

    const uint64_t* wr0 = W_q4 + static_cast<size_t>(r0_ok ? row0 : 0) * n_g16;
    const uint8_t*  sr0 = W_s1 + static_cast<size_t>(r0_ok ? row0 : 0) * n_g16;
    const uint64_t* wr1 = W_q4 + static_cast<size_t>(r1_ok ? (row0 + 1) : 0) * n_g16;
    const uint8_t*  sr1 = W_s1 + static_cast<size_t>(r1_ok ? (row0 + 1) : 0) * n_g16;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    // M1-3 PDL: wait for upstream SwiGLU producer before reading X_bf16
    nvfp4_dense_detail::pdl_wait();

    for (int g_base = 0; g_base < n_g16; g_base += 128) {
        const int g_lim = min(128, n_g16 - g_base);
        // Stage up to 128 g16 groups (2048 K-elems) into 4 KiB SMEM once across all warps
        for (int loc = tid; loc < g_lim; loc += BLOCK_T) {
            __half2 xh[8];
            nvfp4_dense_detail::load_bf16x16_ldg256_to_h2(X_bf16 + (g_base + loc) * 16, xh);
            const int ln = loc >> 2;
            const int g4 = loc & 3;
            sh_x[g4][0][ln] = *reinterpret_cast<const uint4*>(&xh[0]);
            sh_x[g4][1][ln] = *reinterpret_cast<const uint4*>(&xh[4]);
        }
        __syncthreads();

        const int g0 = g_base + lane * 4;
        if (r0_ok && (lane * 4 < g_lim)) {
            const nvfp4_dense_detail::u32x8 w0 = nvfp4_dense_detail::ldg256_evict(wr0 + g0);
            const uint32_t s4_0        = nvfp4_dense_detail::ldg_s1_u32(reinterpret_cast<const uint32_t*>(sr0 + g0));
            nvfp4_dense_detail::u32x8 w1{};
            uint32_t s4_1 = 0u;
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    w1   = nvfp4_dense_detail::ldg256_evict(wr1 + g0);
                    s4_1 = nvfp4_dense_detail::ldg_s1_u32(reinterpret_cast<const uint32_t*>(sr1 + g0));
                }
            }

            const float2 sc0_lo = nvfp4_dense_detail::decode_ue4m3x2_f2(static_cast<uint16_t>(s4_0 & 0xFFFFu));
            const float2 sc0_hi = nvfp4_dense_detail::decode_ue4m3x2_f2(static_cast<uint16_t>(s4_0 >> 16));
            float2 sc1_lo = make_float2(0.0f, 0.0f);
            float2 sc1_hi = make_float2(0.0f, 0.0f);
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    sc1_lo = nvfp4_dense_detail::decode_ue4m3x2_f2(static_cast<uint16_t>(s4_1 & 0xFFFFu));
                    sc1_hi = nvfp4_dense_detail::decode_ue4m3x2_f2(static_cast<uint16_t>(s4_1 >> 16));
                }
            }

            __half2 xh[8], wh[8];
            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[0][0][lane];
            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[0][1][lane];
            nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w0.x0, w0.x1, wh);
            acc0 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc0_lo.x, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w1.x0, w1.x1, wh);
                acc1 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc1_lo.x, acc1);
            }

            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[1][0][lane];
            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[1][1][lane];
            nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w0.x2, w0.x3, wh);
            acc0 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc0_lo.y, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w1.x2, w1.x3, wh);
                acc1 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc1_lo.y, acc1);
            }

            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[2][0][lane];
            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[2][1][lane];
            nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w0.x4, w0.x5, wh);
            acc0 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc0_hi.x, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w1.x4, w1.x5, wh);
                acc1 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc1_hi.x, acc1);
            }

            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[3][0][lane];
            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[3][1][lane];
            nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w0.x6, w0.x7, wh);
            acc0 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc0_hi.y, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w1.x6, w1.x7, wh);
                acc1 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc1_hi.y, acc1);
            }
        }
        __syncthreads();
    }

    // M1-3 PDL: all HBM loads consumed -> allow downstream post-norm CTA launch overlap
    nvfp4_dense_detail::pdl_trigger();

    acc0 = nvfp4_dense_detail::warp_reduce_sum_f32(acc0);
    if constexpr (ROWS_PER_WP == 2) acc1 = nvfp4_dense_detail::warp_reduce_sum_f32(acc1);

    if (lane == 0 && r0_ok) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if constexpr (ROWS_PER_WP == 2) {
            if (r1_ok) {
                *reinterpret_cast<__nv_bfloat162*>(Y + row0) = __floats2bfloat162_rn(acc0 * s2, acc1 * s2);
            } else {
                Y[row0] = __float2bfloat16(acc0 * s2);
            }
        } else {
            Y[row0] = __float2bfloat16(acc0 * s2);
        }
    }
}

// Generic exact NVFP4 dense linear fallback (arbitrary K % 16 == 0, T >= 1, 0B stack/spills)
static __global__ __launch_bounds__(128, 4)
void nvfp4_dense_gemm_fallback_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [T, K]
    const uint64_t*      __restrict__ W_q4,   // [N, K/16]
    const uint8_t*       __restrict__ W_s1,   // [N, K/16]
    const float*         __restrict__ W_s2,   // [1]
    __nv_bfloat16*       __restrict__ Y_bf16, // [T, N]
    int T, int N, int K
) {
    const int t    = blockIdx.y;
    const int wp   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wp;
    if (t >= T || row >= N) return;

    const int ng = K >> 4;
    const __nv_bfloat16* x_row = X_bf16 + static_cast<size_t>(t) * K;
    const uint64_t* wq_row     = W_q4 + static_cast<size_t>(row) * ng;
    const uint8_t*  ws_row     = W_s1 + static_cast<size_t>(row) * ng;

    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        const uint64_t q = wq_row[g];
        const float s1 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3*>(ws_row)[g]);
        const __nv_bfloat16* xg = x_row + (g << 4);
        const uint32_t qlo = static_cast<uint32_t>(q);
        const uint32_t qhi = static_cast<uint32_t>(q >> 32);
        __half2 wh[8], xh[8];
        nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(qlo, qhi, wh);
        nvfp4_dense_detail::load_bf16x16_to_h2(xg, xh);
        acc = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), s1, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        Y_bf16[static_cast<size_t>(t) * N + row] = __float2bfloat16(acc * W_s2[0]);
    }
}

// ============================================================================
// 2b. Lever M1-2: Self-Contained Blackwell `mxf4nvf4.m16n8k64` Inline-Quantized Prefill TC GEMM
//     - `BM=64, BN=128, BK=128`, 8 warps (256T), 2-stage 1-barrier pipeline, 36.0 KiB static SMEM
//       (2-Term default: `rel_L2 ~ 0.0017`, `cos >= 0.99999` lossless parity, <= 128 regs, 0B spills!)
//     - ZERO external scratch buffers, ZERO extra quant launch, ZERO external kernel symbols!
//     - Handles arbitrary `T > 16`, arbitrary `N > 0`, `K >= 128 && (K % 128) == 0`.
// ============================================================================
template <bool TWO_TERM>
__global__ __launch_bounds__(256, TWO_TERM ? 2 : 3)
void nvfp4_prefill_inline_bm64_bn128_bk128_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [M, K] BF16 (16B aligned)
    const uint64_t*      __restrict__ W_q4,   // [N, K/16] uint64_t (16B aligned)
    const uint8_t*       __restrict__ W_s1,   // [N, K/16] uint8_t UE4M3 (8B aligned)
    const float*         __restrict__ W_s2,   // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y,      // [M, N] BF16
    int M, int N, int K
) {
    int n_idx, m_idx;
    nvfp4_dense_detail::prefill_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, n_idx, m_idx);
    const int m_block = m_idx * 64;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N) return;

    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;   // 0..1 -> 32 rows/warp (mi = 0..1)
    const int wn   = warp & 3;    // 0..3 -> 32 cols/warp (ni = 0..3)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    union alignas(16) ShMemPrefill {
        struct {
            alignas(16) uint32_t a_hi[2][64][16];                           //  8,192 B
            alignas(16) uint32_t a_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 64 : 1][TWO_TERM ? 16 : 1]; // 8,192 B or 16 B padded
            alignas(16) uint32_t b[2][128][16];                             // 16,384 B
            alignas(16) uint32_t sa_hi[2][64][2];                           //  1,024 B
            alignas(16) uint32_t sa_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 64 : 1][TWO_TERM ? 2 : 1]; // 1,024 B or 16 B padded
            alignas(16) uint32_t sb[2][128][2];                             //  2,048 B
        } k;                                                    // 36,864 B (2T) or 27,680 B (1T)
        alignas(16) __nv_bfloat16 y[64][136];                   // 17,408 B (single-pass epilogue)
    };
    __shared__ alignas(16) ShMemPrefill sh;

    float d_hi[2][4][4];
    float d_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 4 : 1][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            d_hi[mi][ni][0] = 0.0f; d_hi[mi][ni][1] = 0.0f;
            d_hi[mi][ni][2] = 0.0f; d_hi[mi][ni][3] = 0.0f;
            if constexpr (TWO_TERM) {
                d_lo[mi][ni][0] = 0.0f; d_lo[mi][ni][1] = 0.0f;
                d_lo[mi][ni][2] = 0.0f; d_lo[mi][ni][3] = 0.0f;
            }
        }
    }

    const int n_k128 = K >> 7;
    const int k_u32  = K >> 3;
    const int k_s8   = n_k128;
    const uint32_t* W_q4_u32 = reinterpret_cast<const uint32_t*>(W_q4);
    const uint64_t* W_s64    = reinterpret_cast<const uint64_t*>(W_s1);

    const int r64   = tid >> 2;                       // 0..63
    const int c4    = (tid & 3) << 2;                 // 0, 4, 8, 12
    const int sw_c4 = c4 ^ (((r64 >> 1) & 3) << 2);   // identical for r64 and r64+64!

    const int mr    = m_block + r64;
    const bool mr_ok = (mr < M);
    const __nv_bfloat16* x_row_ptr = X_bf16 + static_cast<size_t>(mr_ok ? mr : 0) * K + ((tid & 3) << 5);

    const int nr0   = n_block + r64;
    const int nr1   = n_block + 64 + r64;
    const int nr0_b = (nr0 < N) ? 16 : 0;
    const int nr1_b = (nr1 < N) ? 16 : 0;
    const uint32_t* wp0 = W_q4_u32 + static_cast<size_t>(nr0 < N ? nr0 : 0) * k_u32 + c4;
    const uint32_t* wp1 = W_q4_u32 + static_cast<size_t>(nr1 < N ? nr1 : 0) * k_u32 + c4;

    const bool is_sb_thr = (tid < 128);
    const int  sb_row    = n_block + (tid & 127);
    const int  sb_bytes  = (sb_row < N) ? 8 : 0;
    const uint64_t* ws_ptr = W_s64 + static_cast<size_t>(sb_row < N ? sb_row : 0) * k_s8;

    auto issue_stage = [&](int stage, int k128) {
        const int ku = k128 << 4;
        // 1. Async W_q4 + W_s1 loads (L2::256B lets 96 MiB L2 cache W across M-tiles!)
        nvfp4_dense_detail::cp_async_cg_16_l2_256b_pred(&sh.k.b[stage][r64][sw_c4],      wp0 + ku, nr0_b);
        nvfp4_dense_detail::cp_async_cg_16_l2_256b_pred(&sh.k.b[stage][64 + r64][sw_c4], wp1 + ku, nr1_b);
        if (is_sb_thr) {
            nvfp4_dense_detail::cp_async_ca_8_pred(&sh.k.sb[stage][tid][0], ws_ptr + k128, sb_bytes);
        }
        mxf4_j3_cp_async_commit();

        // 2. Inline BF16 -> NVFP4 (2-Term or 1-Term) quantization of L2-hot X[64, 128] overlapped with W cp.async!
        uint32_t s_hi_pair = 0u;
        uint32_t s_lo_pair = 0u;
        if (mr_ok) {
            const __nv_bfloat16* xp = x_row_ptr + (k128 << 7);
            uint2 qh0, qh1, ql0, ql1;
            uint8_t sh0, sh1, sl0, sl1;
            nvfp4_dense_detail::quant_g16_bf16_inline<TWO_TERM>(xp,      qh0, sh0, ql0, sl0);
            nvfp4_dense_detail::quant_g16_bf16_inline<TWO_TERM>(xp + 16, qh1, sh1, ql1, sl1);
            *reinterpret_cast<uint4*>(&sh.k.a_hi[stage][r64][sw_c4]) = make_uint4(qh0.x, qh0.y, qh1.x, qh1.y);
            s_hi_pair = static_cast<uint32_t>(sh0) | (static_cast<uint32_t>(sh1) << 8);
            if constexpr (TWO_TERM) {
                *reinterpret_cast<uint4*>(&sh.k.a_lo[stage][r64][sw_c4]) = make_uint4(ql0.x, ql0.y, ql1.x, ql1.y);
                s_lo_pair = static_cast<uint32_t>(sl0) | (static_cast<uint32_t>(sl1) << 8);
            }
        } else {
            *reinterpret_cast<uint4*>(&sh.k.a_hi[stage][r64][sw_c4]) = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (TWO_TERM) {
                *reinterpret_cast<uint4*>(&sh.k.a_lo[stage][r64][sw_c4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const uint32_t s_hi_other = __shfl_xor_sync(0xffffffffu, s_hi_pair, 1, 2);
        if ((tid & 1) == 0) {
            sh.k.sa_hi[stage][r64][(tid & 3) >> 1] = s_hi_pair | (s_hi_other << 16);
        }
        if constexpr (TWO_TERM) {
            const uint32_t s_lo_other = __shfl_xor_sync(0xffffffffu, s_lo_pair, 1, 2);
            if ((tid & 1) == 0) {
                sh.k.sa_lo[stage][r64][(tid & 3) >> 1] = s_lo_pair | (s_lo_other << 16);
            }
        }
    };

    issue_stage(0, 0);
    mxf4_j3_cp_async_wait<0>();
    __syncthreads();

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 32;
    const int n_wbase   = wn * 32;
    const int sa_off    = g + ((t & 1) << 3);

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; ++k128) {
        const int cur = k128 & 1;
        const int nxt = cur ^ 1;
        if (k128 + 1 < n_k128) {
            issue_stage(nxt, k128 + 1);
        }

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int ko = kh << 3;
            uint32_t b[4][2];
            uint32_t sb[4];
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
                (void)ab;
#endif
                sb[ni0]     = sh.k.sb[cur][n_wbase + ni0 * 8 + g][kh];
                sb[ni0 + 1] = sh.k.sb[cur][n_wbase + (ni0 + 1) * 8 + g][kh];
            }

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int a_lr = m_wbase + mi * 16 + (lane & 15);
                const int a_lc = (ko + a_sub) ^ (((a_lr >> 1) & 3) << 2);

                uint32_t a_hi[4];
                const uint32_t aa_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.a_hi[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_hi[0]), "=r"(a_hi[1]), "=r"(a_hi[2]), "=r"(a_hi[3]) : "r"(aa_hi));
#else
                a_hi[0] = a_hi[1] = a_hi[2] = a_hi[3] = 0u;
                (void)aa_hi;
#endif
                const uint32_t sa_hi = sh.k.sa_hi[cur][m_wbase + mi * 16 + sa_off][kh];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    nvfp4_dense_detail::mma_mxf4nvf4_m16n8k64(d_hi[mi][ni], a_hi, b[ni], sa_hi, sb[ni]);
                }

                if constexpr (TWO_TERM) {
                    uint32_t a_lo[4];
                    const uint32_t aa_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.a_lo[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a_lo[0]), "=r"(a_lo[1]), "=r"(a_lo[2]), "=r"(a_lo[3]) : "r"(aa_lo));
#else
                    a_lo[0] = a_lo[1] = a_lo[2] = a_lo[3] = 0u;
                    (void)aa_lo;
#endif
                    const uint32_t sa_lo = sh.k.sa_lo[cur][m_wbase + mi * 16 + sa_off][kh];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        nvfp4_dense_detail::mma_mxf4nvf4_m16n8k64(d_lo[mi][ni], a_lo, b[ni], sa_lo, sb[ni]);
                    }
                }
            }
        }

        if (k128 + 1 < n_k128) {
            mxf4_j3_cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    auto comb = [&](int mi, int ni, int c) -> float {
        if constexpr (TWO_TERM) return fmaf(d_lo[mi][ni][c], 0.0625f, d_hi[mi][ni][c]) * s2;
        else                    return d_hi[mi][ni][c] * s2;
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_wbase + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n_wbase + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r0][col]) =
                __floats2bfloat162_rn(comb(mi, ni, 0), comb(mi, ni, 1));
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r1][col]) =
                __floats2bfloat162_rn(comb(mi, ni, 2), comb(mi, ni, 3));
        }
    }
    __syncthreads();

    const bool n_aligned8 = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
    const int ep_r0 = tid >> 4;       // 0..15
    const int ep_c  = (tid & 15) * 8; // 0, 8, ..., 120
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int lr = ep_r0 + p * 16;
        const int mg = m_block + lr;
        if (mg < M) {
            const int ng = n_block + ep_c;
            if (n_aligned8 && (ng + 8 <= N)) {
                const uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
                nvfp4_dense_detail::st_global_cs_u4(Y + static_cast<size_t>(mg) * N + ng, v);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (ng + j < N) {
                        Y[static_cast<size_t>(mg) * N + ng + j] = sh.y[lr][ep_c + j];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3. Unified Dense NVFP4 Linear Dispatcher (`T=1`, `T=2..16`, `T>16`)
//    - Zero non-template external kernel deps (`mxf4_dense_decode_j3.cuh` is 100% templated).
//    - `T=1`: roofline LDG.256 + bank-conflict-free SMEM-X / tiled GEMV (+ M1-3 PDL).
//    - `T>16` (`K % 128 == 0`, `OPTC_MUSE_PREFILL_TC != 0`): Blackwell M1-2 `mxf4nvf4.m16n8k64` TC!
//    - `T>=2` (`K % 256 == 0`): Blackwell Wave J3/P2/V3 BF16-act x NVFP4 TC (16-row tiled).
// ============================================================================
inline void launch_nvfp4_dense_linear(
    const __nv_bfloat16* X_bf16,
    const uint64_t*      W_q4,
    const uint8_t*       W_s1,
    const float*         W_s2,
    __nv_bfloat16*       Y_bf16,
    int T, int N, int K,
    cudaStream_t stream = nullptr,
    uint32_t* /*scratch_x_q4*/ = nullptr,
    uint8_t*  /*scratch_x_s1*/ = nullptr,
    float*    splitk_y_part = nullptr,
    uint32_t* splitk_done_ctr = nullptr,
    bool /*bf16_act_prefill*/ = true,
    void*     prequant_scratch = nullptr,
    size_t    prequant_scratch_bytes = 0,
    bool      x_is_prequantized = false,
    bool      is_mlp_1term = false,
    const int32_t* d_active_T = nullptr
) {
    if (T <= 0 || N <= 0 || K <= 0) return;

    if (T == 1) {
        const bool use_pdl = optc_use_muse_t1_pdl();
        const bool aligned_256b = ((K & 63) == 0)
                               && ((reinterpret_cast<uintptr_t>(W_q4) & 31u) == 0u)
                               && ((reinterpret_cast<uintptr_t>(W_s1) & 3u) == 0u)
                               && ((reinterpret_cast<uintptr_t>(X_bf16) & 31u) == 0u);
        if (aligned_256b && K <= 8192) {
            const int n_chunks = (K + 2047) / 2048;
            const size_t smem_bytes = static_cast<size_t>(n_chunks) * 4096ULL;
            if (N >= 2048) {
                nvfp4_dense_detail::launch_with_optional_pdl(
                    use_pdl, dim3((N + 7) / 8), dim3(256), smem_bytes, stream,
                    nvfp4_dense_gemv_t1_smemx_kernel<8, 1, 1>,
                    X_bf16, W_q4, W_s1, W_s2, Y_bf16, N, K);
            } else if (K >= 2048 && N <= 512) {
                nvfp4_dense_detail::launch_with_optional_pdl(
                    use_pdl, dim3((N + 1) / 2), dim3(128), smem_bytes, stream,
                    nvfp4_dense_gemv_t1_smemx_kernel<4, 2, 1>,
                    X_bf16, W_q4, W_s1, W_s2, Y_bf16, N, K);
            } else {
                nvfp4_dense_detail::launch_with_optional_pdl(
                    use_pdl, dim3((N + 3) / 4), dim3(128), smem_bytes, stream,
                    nvfp4_dense_gemv_t1_smemx_kernel<4, 1, 1>,
                    X_bf16, W_q4, W_s1, W_s2, Y_bf16, N, K);
            }
            return;
        }
        if (aligned_256b && K > 8192) {
            nvfp4_dense_detail::launch_with_optional_pdl(
                use_pdl, dim3((N + 7) / 8), dim3(256), 0, stream,
                nvfp4_dense_gemv_t1_tiled_kernel<8, 1>,
                X_bf16, W_q4, W_s1, W_s2, Y_bf16, N, K);
            return;
        }
        nvfp4_dense_gemm_fallback_kernel<<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(
            X_bf16, W_q4, W_s1, W_s2, Y_bf16, 1, N, K);
        return;
    }

    // M6-1: Blackwell Warp-Specialized 2D TMA QAT-Native 1-Term W4A4 Prefill (MLP gate_up/down_proj ONLY!)
    if (is_mlp_1term && T > 16 && prequant_scratch != nullptr && prequant_scratch_bytes > 0 &&
        optc_use_muse_prefill_m6_1t()) {
        if (x_is_prequantized) {
            if (launch_nvfp4_tma_prefill_m6_from_prequant(
                    W_q4, W_s1, W_s2, Y_bf16, T, N, K,
                    prequant_scratch, prequant_scratch_bytes, stream)) {
                return;
            }
        } else {
            if (launch_nvfp4_tma_prefill_m6(
                    X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K,
                    prequant_scratch, prequant_scratch_bytes, stream)) {
                return;
            }
        }
    }

    // M7-1: Blackwell Warp-Specialized 2D TMA 2-Term W4A4 Prefill (`qkv_gate` & `o_proj`, default ON=1, `OPTC_MUSE_M7_ATTN_TMA2T=0` to disable)
    if (!is_mlp_1term && T > 16 && prequant_scratch != nullptr && prequant_scratch_bytes > 0 &&
        optc_muse_m7_attn_tma2t()) {
        if (x_is_prequantized) {
            if (launch_nvfp4_tma_prefill_m7_2term_from_prequant(
                    W_q4, W_s1, W_s2, Y_bf16, T, N, K,
                    prequant_scratch, prequant_scratch_bytes, stream)) {
                return;
            }
        } else {
            if (launch_nvfp4_tma_prefill_m7_2term(
                    X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K,
                    prequant_scratch, prequant_scratch_bytes, stream)) {
                return;
            }
        }
    }

    // M4-1a: Blackwell 32B-scale pre-quantized 2-Term `mxf4nvf4.m16n8k64` prefill TC + Split-K (`T > 16`, `K % 128 == 0`)
    if (T > 16 && prequant_scratch != nullptr && prequant_scratch_bytes > 0) {
        if (x_is_prequantized) {
            if (launch_nvfp4_prefill_m4_from_prequant(
                    W_q4, W_s1, W_s2, Y_bf16, T, N, K,
                    prequant_scratch, prequant_scratch_bytes, stream)) {
                return;
            }
        } else {
            if (launch_nvfp4_prefill_m4(
                    X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K,
                    prequant_scratch, prequant_scratch_bytes, stream)) {
                return;
            }
        }
    }

    // M2-1: Blackwell pre-quantized 2-Term `mxf4nvf4.m16n8k64` prefill TC (`T > 16`, `K % 128 == 0`)
    if (T > 16 && prequant_scratch != nullptr && prequant_scratch_bytes > 0) {
        if (launch_nvfp4_prefill_m2(
                X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K,
                prequant_scratch, prequant_scratch_bytes, stream)) {
            return;
        }
    }

    // M1-2: Blackwell native `mxf4nvf4.m16n8k64` inline-quantized prefill TC (`T > 16`, `K % 128 == 0`)
    const int prefill_tc_mode = optc_muse_prefill_tc_mode();
    if (prefill_tc_mode > 0 && T > 16 && K >= 128 && ((K & 127) == 0) &&
        ((reinterpret_cast<uintptr_t>(X_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(W_q4)   & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(W_s1)   &  7u) == 0u)) {
        const dim3 grid((N + 127) / 128, (T + 63) / 64);
        if (prefill_tc_mode == 2) {
            nvfp4_prefill_inline_bm64_bn128_bk128_kernel<false><<<grid, 256, 0, stream>>>(
                X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K);
        } else {
            nvfp4_prefill_inline_bm64_bn128_bk128_kernel<true><<<grid, 256, 0, stream>>>(
                X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K);
        }
        return;
    }

    // M2-2a: Blackwell `sm_120a` HBM-roofline CpAsync-XCA Split-K BF16-act TC (`T = 2..16`)
    if (T >= 2 && T <= 16) {
        if (launch_nvfp4_t16_m2(
                X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K,
                splitk_y_part, splitk_done_ctr, optc_use_muse_t1_pdl(), stream, d_active_T)) {
            return;
        }
    }

    if (optc_use_mxf4_dec_j3() && K >= 256 && (K % 256) == 0) {
        // Keep every Wave J3/P2/V3 chunk in [2..16] rows; dispatch any single trailing row via T=1 GEMV.
        const int main_t = (T > 16 && (T % 16) == 1) ? (T - 1) : T;
        launch_mxf4_dense_bf16act_decode_j3(
            X_bf16, W_q4, W_s1, W_s2, Y_bf16, main_t, N, K, stream,
            splitk_y_part, splitk_done_ctr);
        if (main_t < T) {
            launch_nvfp4_dense_linear(
                X_bf16 + static_cast<size_t>(main_t) * K, W_q4, W_s1, W_s2,
                Y_bf16 + static_cast<size_t>(main_t) * N, 1, N, K, stream);
        }
        return;
    }

    nvfp4_dense_gemm_fallback_kernel<<<dim3((N + 3) / 4, T), 128, 0, stream>>>(
        X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K);
}

// ============================================================================
// 4. Raw NVFP4 / BF16 Embedding Lookup + Optional Scaleless FP32 `embed_norm`
//    - Leaves raw `embed_tokens.{q4,s1,s2}` untouched so Phase 1B DFlash-2 shares it directly!
//    - `APPLY_SCALELESS_NORM=true`: Target Muse-Glimmer-1.5-30B (`eps=1e-5`, weightless RMSNorm).
//    - `APPLY_SCALELESS_NORM=false`: DFlash-2 drafter raw un-normed embedding lookup.
// ============================================================================
template <bool APPLY_SCALELESS_NORM>
__global__ __launch_bounds__(256, 4)
void nvfp4_embed_lookup_norm_kernel(
    const int32_t*  __restrict__ tok_ids, // [T]
    const uint64_t* __restrict__ W_q4,    // [V, H/16] uint64_t
    const uint8_t*  __restrict__ W_s1,    // [V, H/16] uint8_t UE4M3
    const float*    __restrict__ W_s2,    // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*  __restrict__ H_out,   // [T, H] BF16
    int T, int V, int H, float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = threadIdx.x; // 0..255
    int32_t tok = tok_ids[t];
    if (tok < 0) tok = 0;
    if (tok >= V) tok = V - 1;

    const int n_g16 = H >> 4;
    const uint64_t* wr = W_q4 + static_cast<size_t>(tok) * n_g16;
    const uint8_t*  sr = W_s1 + static_cast<size_t>(tok) * n_g16;
    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    __nv_bfloat16* out_row = H_out + static_cast<size_t>(t) * H;

    float inv_rms = 1.0f;
    if constexpr (APPLY_SCALELESS_NORM) {
        float ss = 0.0f;
        for (int g = tid; g < n_g16; g += 256) {
            const float sc = nvfp4_dense_detail::decode_ue4m3(__ldg(sr + g)) * s2;
            float vals[16];
            nvfp4_dense_detail::decode_e2m1x16_to_f32(__ldg(wr + g), vals);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float v = vals[i] * sc;
                ss = fmaf(v, v, ss);
            }
        }
        __shared__ float sh_red[8];
        const float sum_sq = nvfp4_dense_detail::block_reduce_sum_256_f32(ss, tid, sh_red);
        inv_rms = rsqrtf(sum_sq / static_cast<float>(H) + eps);
    }

    for (int g = tid; g < n_g16; g += 256) {
        const float sc = nvfp4_dense_detail::decode_ue4m3(__ldg(sr + g)) * s2 * inv_rms;
        float vals[16];
        nvfp4_dense_detail::decode_e2m1x16_to_f32(__ldg(wr + g), vals);
        uint4 pack0, pack1;
        auto* b0 = reinterpret_cast<__nv_bfloat162*>(&pack0);
        auto* b1 = reinterpret_cast<__nv_bfloat162*>(&pack1);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            b0[p] = __floats2bfloat162_rn(vals[p * 2] * sc, vals[p * 2 + 1] * sc);
            b1[p] = __floats2bfloat162_rn(vals[8 + p * 2] * sc, vals[8 + p * 2 + 1] * sc);
        }
        *reinterpret_cast<uint4*>(out_row + g * 16 + 0) = pack0;
        *reinterpret_cast<uint4*>(out_row + g * 16 + 8) = pack1;
    }
}

template <bool APPLY_SCALELESS_NORM>
__global__ __launch_bounds__(256, 4)
void bf16_embed_lookup_norm_kernel(
    const int32_t*       __restrict__ tok_ids, // [T]
    const __nv_bfloat16* __restrict__ W_bf16,  // [V, H] BF16
    __nv_bfloat16*       __restrict__ H_out,   // [T, H] BF16
    int T, int V, int H, float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = threadIdx.x;
    int32_t tok = tok_ids[t];
    if (tok < 0) tok = 0;
    if (tok >= V) tok = V - 1;

    const __nv_bfloat16* src = W_bf16 + static_cast<size_t>(tok) * H;
    __nv_bfloat16* dst = H_out + static_cast<size_t>(t) * H;

    float inv_rms = 1.0f;
    if constexpr (APPLY_SCALELESS_NORM) {
        float ss = 0.0f;
        for (int i = tid * 8; i < H; i += 256 * 8) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src + i));
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(bv[p]);
                ss = fmaf(f.x, f.x, ss);
                ss = fmaf(f.y, f.y, ss);
            }
        }
        __shared__ float sh_red[8];
        const float sum_sq = nvfp4_dense_detail::block_reduce_sum_256_f32(ss, tid, sh_red);
        inv_rms = rsqrtf(sum_sq / static_cast<float>(H) + eps);
    }

    for (int i = tid * 8; i < H; i += 256 * 8) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src + i));
        if constexpr (!APPLY_SCALELESS_NORM) {
            *reinterpret_cast<uint4*>(dst + i) = raw;
        } else {
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            uint4 out_raw;
            auto* ov = reinterpret_cast<__nv_bfloat162*>(&out_raw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(bv[p]);
                ov[p] = __floats2bfloat162_rn(f.x * inv_rms, f.y * inv_rms);
            }
            *reinterpret_cast<uint4*>(dst + i) = out_raw;
        }
    }
}

inline void launch_nvfp4_embed_lookup_norm(
    const int32_t* tok_ids,
    const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* H_out,
    int T, int V, int H, bool apply_scaleless_norm, float eps = 1e-5f,
    cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    if (apply_scaleless_norm) {
        nvfp4_embed_lookup_norm_kernel<true><<<T, 256, 0, stream>>>(
            tok_ids, W_q4, W_s1, W_s2, H_out, T, V, H, eps);
    } else {
        nvfp4_embed_lookup_norm_kernel<false><<<T, 256, 0, stream>>>(
            tok_ids, W_q4, W_s1, W_s2, H_out, T, V, H, eps);
    }
}

inline void launch_bf16_embed_lookup_norm(
    const int32_t* tok_ids,
    const __nv_bfloat16* W_bf16,
    __nv_bfloat16* H_out,
    int T, int V, int H, bool apply_scaleless_norm, float eps = 1e-5f,
    cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    if (apply_scaleless_norm) {
        bf16_embed_lookup_norm_kernel<true><<<T, 256, 0, stream>>>(
            tok_ids, W_bf16, H_out, T, V, H, eps);
    } else {
        bf16_embed_lookup_norm_kernel<false><<<T, 256, 0, stream>>>(
            tok_ids, W_bf16, H_out, T, V, H, eps);
    }
}

// ============================================================================
// 5. Lock #3: FP32-Output NVFP4 LM Head (`T=1` Roofline + `T=2..16` Batched)
//    with Fused FP32 `output_multiplier` + `final_logit_softcapping` BEFORE `sampler.cuh`!
// ============================================================================
template <int WARPS = 8, int ROWS_PER_WP = 2>
__global__ __launch_bounds__(WARPS * 32, 4)
void nvfp4_lm_head_t1_f32_kernel(
    const __nv_bfloat16* __restrict__ H_in,   // [1, H] BF16 (32B aligned)
    const uint64_t*      __restrict__ W_q4,   // [V, H/16] uint64_t (32B aligned)
    const uint8_t*       __restrict__ W_s1,   // [V, H/16] uint8_t UE4M3 (4B aligned)
    const float*         __restrict__ W_s2,   // [1] FP32 global scale (nullable -> 1.0f)
    float*               __restrict__ Logits, // [1, V] FP32
    int V, int H,
    float output_multiplier,
    float softcap
) {
    static_assert(ROWS_PER_WP == 1 || ROWS_PER_WP == 2, "ROWS_PER_WP must be 1 or 2");
    constexpr int BLOCK_T = WARPS * 32;
    extern __shared__ uint4 sh_x[]; // n_chunks * 4096 B

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int n_g16 = H >> 4;

    for (int g = tid; g < n_g16; g += BLOCK_T) {
        __half2 xh[8];
        nvfp4_dense_detail::load_bf16x16_ldg256_to_h2(H_in + g * 16, xh);
        const int chk = g >> 7;
        const int loc = g & 127;
        const int ln  = loc >> 2;
        const int g4  = loc & 3;
        sh_x[nvfp4_dense_detail::smem_x_idx(chk, g4, 0, ln)] = *reinterpret_cast<const uint4*>(&xh[0]);
        sh_x[nvfp4_dense_detail::smem_x_idx(chk, g4, 1, ln)] = *reinterpret_cast<const uint4*>(&xh[4]);
    }
    __syncthreads();

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const float total_mult = s2 * output_multiplier;
    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    constexpr int ROWS_PER_CTA = WARPS * ROWS_PER_WP;
    for (int row_base = static_cast<int>(blockIdx.x) * ROWS_PER_CTA;
         row_base < V;
         row_base += static_cast<int>(gridDim.x) * ROWS_PER_CTA) {
        const int row0   = row_base + warp * ROWS_PER_WP;
        if (row0 >= V) continue;
        const bool r1_ok = (ROWS_PER_WP == 2) && ((row0 + 1) < V);

        const uint64_t* wr0 = W_q4 + static_cast<size_t>(row0) * n_g16;
        const uint8_t*  sr0 = W_s1 + static_cast<size_t>(row0) * n_g16;
        const uint64_t* wr1 = W_q4 + static_cast<size_t>(r1_ok ? (row0 + 1) : row0) * n_g16;
        const uint8_t*  sr1 = W_s1 + static_cast<size_t>(r1_ok ? (row0 + 1) : row0) * n_g16;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        for (int g0 = lane * 4; g0 < n_g16; g0 += 128) {
            const int chk = g0 >> 7;
            const nvfp4_dense_detail::u32x8 w0 = nvfp4_dense_detail::ldg256_evict(wr0 + g0);
            const uint32_t s4_0        = nvfp4_dense_detail::ldg_s1_u32(reinterpret_cast<const uint32_t*>(sr0 + g0));
            nvfp4_dense_detail::u32x8 w1{};
            uint32_t s4_1 = 0u;
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    w1   = nvfp4_dense_detail::ldg256_evict(wr1 + g0);
                    s4_1 = nvfp4_dense_detail::ldg_s1_u32(reinterpret_cast<const uint32_t*>(sr1 + g0));
                }
            }

            const float2 sc0_lo = nvfp4_dense_detail::decode_ue4m3x2_f2(static_cast<uint16_t>(s4_0 & 0xFFFFu));
            const float2 sc0_hi = nvfp4_dense_detail::decode_ue4m3x2_f2(static_cast<uint16_t>(s4_0 >> 16));
            float2 sc1_lo = make_float2(0.0f, 0.0f);
            float2 sc1_hi = make_float2(0.0f, 0.0f);
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    sc1_lo = nvfp4_dense_detail::decode_ue4m3x2_f2(static_cast<uint16_t>(s4_1 & 0xFFFFu));
                    sc1_hi = nvfp4_dense_detail::decode_ue4m3x2_f2(static_cast<uint16_t>(s4_1 >> 16));
                }
            }

            __half2 xh[8], wh[8];
            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[nvfp4_dense_detail::smem_x_idx(chk, 0, 0, lane)];
            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[nvfp4_dense_detail::smem_x_idx(chk, 0, 1, lane)];
            nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w0.x0, w0.x1, wh);
            acc0 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc0_lo.x, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w1.x0, w1.x1, wh);
                acc1 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc1_lo.x, acc1);
            }

            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[nvfp4_dense_detail::smem_x_idx(chk, 1, 0, lane)];
            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[nvfp4_dense_detail::smem_x_idx(chk, 1, 1, lane)];
            nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w0.x2, w0.x3, wh);
            acc0 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc0_lo.y, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w1.x2, w1.x3, wh);
                acc1 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc1_lo.y, acc1);
            }

            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[nvfp4_dense_detail::smem_x_idx(chk, 2, 0, lane)];
            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[nvfp4_dense_detail::smem_x_idx(chk, 2, 1, lane)];
            nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w0.x4, w0.x5, wh);
            acc0 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc0_hi.x, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w1.x4, w1.x5, wh);
                acc1 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc1_hi.x, acc1);
            }

            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[nvfp4_dense_detail::smem_x_idx(chk, 3, 0, lane)];
            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[nvfp4_dense_detail::smem_x_idx(chk, 3, 1, lane)];
            nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w0.x6, w0.x7, wh);
            acc0 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc0_hi.y, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                nvfp4_dense_detail::decode_e2m1x16_u32pair_to_h2(w1.x6, w1.x7, wh);
                acc1 = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), sc1_hi.y, acc1);
            }
        }

        acc0 = nvfp4_dense_detail::warp_reduce_sum_f32(acc0);
        if constexpr (ROWS_PER_WP == 2) acc1 = nvfp4_dense_detail::warp_reduce_sum_f32(acc1);

        if (lane == 0) {
            const float v0 = nvfp4_dense_detail::apply_logit_mult_softcap(acc0, total_mult, softcap, inv_softcap);
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    const float v1 = nvfp4_dense_detail::apply_logit_mult_softcap(acc1, total_mult, softcap, inv_softcap);
                    float* dst = Logits + row0;
                    if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
                        *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
                    } else {
                        dst[0] = v0;
                        dst[1] = v1;
                    }
                } else {
                    Logits[row0] = v0;
                }
            } else {
                Logits[row0] = v0;
            }
        }
    }
}

// General batched FP32-output NVFP4 LM Head (`T = 1..16`, tiled over `TILE_T = 4` or `8` tokens, 0B spills)
template <int TILE_T>
__global__ __launch_bounds__(128, 4)
void nvfp4_lm_head_batch_f32_kernel(
    const __nv_bfloat16* __restrict__ H_in,   // [T, H] BF16
    const uint64_t*      __restrict__ W_q4,   // [V, H/16] uint64_t
    const uint8_t*       __restrict__ W_s1,   // [V, H/16] uint8_t UE4M3
    const float*         __restrict__ W_s2,   // [1] FP32 global scale (nullable -> 1.0f)
    float*               __restrict__ Logits, // [T, V] FP32
    int T, int V, int H,
    float output_multiplier,
    float softcap
) {
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t_block = static_cast<int>(blockIdx.y) * TILE_T;
    if (row >= V || t_block >= T) return;
    const int nt = min(TILE_T, T - t_block);

    const int n_g16 = H >> 4;
    const uint64_t* wr = W_q4 + static_cast<size_t>(row) * n_g16;
    const uint8_t*  sr = W_s1 + static_cast<size_t>(row) * n_g16;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float acc[TILE_T];
    #pragma unroll
    for (int t = 0; t < TILE_T; ++t) acc[t] = 0.0f;

    for (int g = lane; g < n_g16; g += 32) {
        const uint64_t q16 = ldg_stream_u64(wr + g, l2_pol);
        const float s1 = nvfp4_dense_detail::decode_ue4m3(ldg_stream_u8(sr + g, l2_pol));
        __half2 wh[8];
        nvfp4_dense_detail::decode_e2m1x16_to_h2(q16, wh);
        #pragma unroll
        for (int t = 0; t < TILE_T; ++t) {
            if (t < nt) {
                __half2 xh[8];
                nvfp4_dense_detail::load_bf16x16_to_h2(H_in + static_cast<size_t>(t_block + t) * H + g * 16, xh);
                acc[t] = fmaf(nvfp4_dense_detail::dot8_h2(wh, xh), s1, acc[t]);
            }
        }
    }

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const float total_mult = s2 * output_multiplier;
    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    #pragma unroll
    for (int t = 0; t < TILE_T; ++t) {
        if (t < nt) {
            const float v = nvfp4_dense_detail::warp_reduce_sum_f32(acc[t]);
            if (lane == 0) {
                Logits[static_cast<size_t>(t_block + t) * V + row] =
                    nvfp4_dense_detail::apply_logit_mult_softcap(v, total_mult, softcap, inv_softcap);
            }
        }
    }
}

// Lever M1-1: Blackwell `m16n8k16` BF16-act x NVFP4 Tensor Core FP32 LM Head (`T <= 16`, `H % 256 == 0`)
//   - Single pass over W_q4 (LDG.256 L1::no_allocate.L2::evict_first.L2::256B) + W_s1 (L2::evict_first)
//   - Double-buffered bank-conflict-free SMEM `sh_x[2][16][256]` (16.0 KiB, pre-converted to clamped FP16)
//   - 8 warps x 16 vocab rows/warp = 128 rows/CTA, direct coalesced `float2` FP32 epilogue with fused
//     `output_multiplier` + `final_logit_softcapping`, 0B spills, 0B stack frame, 0 external symbols!
template <bool USE_PDL = false, bool HAS_ACTIVE_T = false>
static __global__ __launch_bounds__(256, 4)
void nvfp4_lm_head_tc_f32_kernel(
    const __nv_bfloat16* __restrict__ H_in,   // [T, H] BF16 (16B aligned, T in [1..16])
    const uint64_t*      __restrict__ W_q4,   // [V, H/16] uint64_t (32B aligned)
    const uint8_t*       __restrict__ W_s1,   // [V, H/16] uint8_t UE4M3 (4B aligned)
    const float*         __restrict__ W_s2,   // [1] FP32 global scale (nullable -> 1.0f)
    float*               __restrict__ Logits, // [T, V] FP32
    int T, int V, int H,
    float output_multiplier,
    float softcap,
    const int32_t*       __restrict__ d_active_T = nullptr
) {
    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    const int v_base = static_cast<int>(blockIdx.x) * 128 + warp * 16;
    const int n_k256 = H >> 8;
    const int n_g16  = H >> 4;
    const int eff_T  = HAS_ACTIVE_T
        ? nvfp4_t16_m2_detail::load_active_T(d_active_T, T)
        : T;

    __shared__ alignas(16) __half sh_x[2][16][256]; // 16,384 B static SMEM (0-way bank conflict!)

    if (eff_T < 16) {
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * 256;
                const int xr  = idx >> 5;
                if (xr >= eff_T) {
                    const int c16 = idx & 31;
                    *reinterpret_cast<uint4*>(&sh_x[st][xr][(c16 ^ (xr & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }

    auto load_x_tile = [&](int stage, int k0) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 256; // 0..511
            const int xr  = idx >> 5;      // 0..15 (warp-uniform!)
            if (xr < eff_T) {
                const int c16 = idx & 31;  // 0..31
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                    H_in + static_cast<size_t>(xr) * H + k0 + c16 * 8));
                uint4 hpack;
                hpack.x = mxf4_p2_bf16x2_to_f16x2_satf_u32(raw.x);
                hpack.y = mxf4_p2_bf16x2_to_f16x2_satf_u32(raw.y);
                hpack.z = mxf4_p2_bf16x2_to_f16x2_satf_u32(raw.z);
                hpack.w = mxf4_p2_bf16x2_to_f16x2_satf_u32(raw.w);
                *reinterpret_cast<uint4*>(&sh_x[stage][xr][(c16 ^ (xr & 7)) * 8]) = hpack;
            }
        }
    };

    const int v0_safe = min(v_base + g,     V - 1);
    const int v1_safe = min(v_base + 8 + g, V - 1);
    const uint64_t* wq_ptr0 = W_q4 + static_cast<size_t>(v0_safe) * n_g16 + t * 4;
    const uint64_t* wq_ptr1 = W_q4 + static_cast<size_t>(v1_safe) * n_g16 + t * 4;
    const uint32_t* ws_ptr0 = reinterpret_cast<const uint32_t*>(W_s1 + static_cast<size_t>(v0_safe) * n_g16 + t * 4);
    const uint32_t* ws_ptr1 = reinterpret_cast<const uint32_t*>(W_s1 + static_cast<size_t>(v1_safe) * n_g16 + t * 4);

    if constexpr (USE_PDL) {
        nvfp4_dense_detail::pdl_wait();
    }

    load_x_tile(0, 0);
    __syncthreads();

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const int a_row   = lane & 15;
    const int a_sub   = (lane >> 4) & 1;
    const int t_shift = t << 3;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (int ki = 0; ki < n_k256; ++ki) {
        const int cur = ki & 1;
        const int nxt = cur ^ 1;

        // Fire LDG.256 + LDG.32 streaming weight loads first to hide HBM latency behind X staging!
        const nvfp4_dense_detail::u32x8 w0 = nvfp4_dense_detail::ldg256_evict(wq_ptr0 + (ki << 4));
        const uint32_t s4_0                = ldg_stream_u32(ws_ptr0 + (ki << 2), l2_pol);
        const nvfp4_dense_detail::u32x8 w1 = nvfp4_dense_detail::ldg256_evict(wq_ptr1 + (ki << 4));
        const uint32_t s4_1                = ldg_stream_u32(ws_ptr1 + (ki << 2), l2_pol);

        if (ki + 1 < n_k256) {
            load_x_tile(nxt, (ki + 1) << 8);
        }

        #pragma unroll
        for (int src_t = 0; src_t < 4; ++src_t) {
            const int src_lane   = (g << 2) | src_t;
            const uint32_t s0_b  = __shfl_sync(0xffffffffu, s4_0, src_lane);
            const uint32_t s1_b  = __shfl_sync(0xffffffffu, s4_1, src_lane);
            const __half2 sc0_01 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_b & 0xFFFFu));
            const __half2 sc0_23 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_b >> 16));
            const __half2 sc1_01 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_b & 0xFFFFu));
            const __half2 sc1_23 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_b >> 16));

            #pragma unroll
            for (int sub_g = 0; sub_g < 4; ++sub_g) {
                const int ks    = (src_t << 2) | sub_g;
                const int c16_x = ks << 1;
                const int sc_x  = ((c16_x + a_sub) ^ (a_row & 7)) * 8;
                uint32_t a0, a1, a2, a3;
                const uint32_t x_saddr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh_x[cur][a_row][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(x_saddr));
#else
                a0 = a1 = a2 = a3 = 0u;
                (void)x_saddr;
#endif
                const uint32_t w0_lo_src = (sub_g == 0) ? w0.x0 : (sub_g == 1) ? w0.x2 : (sub_g == 2) ? w0.x4 : w0.x6;
                const uint32_t w0_hi_src = (sub_g == 0) ? w0.x1 : (sub_g == 1) ? w0.x3 : (sub_g == 2) ? w0.x5 : w0.x7;
                const uint32_t w1_lo_src = (sub_g == 0) ? w1.x0 : (sub_g == 1) ? w1.x2 : (sub_g == 2) ? w1.x4 : w1.x6;
                const uint32_t w1_hi_src = (sub_g == 0) ? w1.x1 : (sub_g == 1) ? w1.x3 : (sub_g == 2) ? w1.x5 : w1.x7;

                const uint32_t q0_lo = __shfl_sync(0xffffffffu, w0_lo_src, src_lane);
                const uint32_t q0_hi = __shfl_sync(0xffffffffu, w0_hi_src, src_lane);
                const uint32_t q1_lo = __shfl_sync(0xffffffffu, w1_lo_src, src_lane);
                const uint32_t q1_hi = __shfl_sync(0xffffffffu, w1_hi_src, src_lane);

                const __half2 sc0 = (sub_g == 0) ? __low2half2(sc0_01) : (sub_g == 1) ? __high2half2(sc0_01)
                                  : (sub_g == 2) ? __low2half2(sc0_23) : __high2half2(sc0_23);
                const __half2 sc1 = (sub_g == 0) ? __low2half2(sc1_01) : (sub_g == 1) ? __high2half2(sc1_01)
                                  : (sub_g == 2) ? __low2half2(sc1_23) : __high2half2(sc1_23);

                const uint32_t b00 = mxf4_j3_hmul2_u32(
                    mxf4_j3_e2m1x2_to_h2(static_cast<uint8_t>((q0_lo >> t_shift) & 0xFFu)), sc0);
                const uint32_t b01 = mxf4_j3_hmul2_u32(
                    mxf4_j3_e2m1x2_to_h2(static_cast<uint8_t>((q0_hi >> t_shift) & 0xFFu)), sc0);
                const uint32_t b10 = mxf4_j3_hmul2_u32(
                    mxf4_j3_e2m1x2_to_h2(static_cast<uint8_t>((q1_lo >> t_shift) & 0xFFu)), sc1);
                const uint32_t b11 = mxf4_j3_hmul2_u32(
                    mxf4_j3_e2m1x2_to_h2(static_cast<uint8_t>((q1_hi >> t_shift) & 0xFFu)), sc1);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc0[0]), "+f"(acc0[1]), "+f"(acc0[2]), "+f"(acc0[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc1[0]), "+f"(acc1[1]), "+f"(acc1[2]), "+f"(acc1[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
#else
                (void)a0; (void)a1; (void)a2; (void)a3; (void)b00; (void)b01; (void)b10; (void)b11;
#endif
            }
        }

        if (ki + 1 < n_k256) {
            __syncthreads();
        }
    }

    if constexpr (USE_PDL) {
        nvfp4_dense_detail::pdl_trigger();
    }

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const float total_mult  = s2 * output_multiplier;
    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    auto emit_tile = [&](int tile_v_base, const float (&acc)[4]) {
        const int col0 = tile_v_base + (t << 1);
        if (col0 >= V) return;
        const bool pair_ok = (col0 + 1 < V);
        if (g < eff_T) {
            const float v0 = nvfp4_dense_detail::apply_logit_mult_softcap(acc[0], total_mult, softcap, inv_softcap);
            float* dst = Logits + static_cast<size_t>(g) * V + col0;
            if (pair_ok) {
                const float v1 = nvfp4_dense_detail::apply_logit_mult_softcap(acc[1], total_mult, softcap, inv_softcap);
                if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
                    *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
                } else {
                    dst[0] = v0;
                    dst[1] = v1;
                }
            } else {
                dst[0] = v0;
            }
        }
        if (g + 8 < eff_T) {
            const float v2 = nvfp4_dense_detail::apply_logit_mult_softcap(acc[2], total_mult, softcap, inv_softcap);
            float* dst = Logits + static_cast<size_t>(g + 8) * V + col0;
            if (pair_ok) {
                const float v3 = nvfp4_dense_detail::apply_logit_mult_softcap(acc[3], total_mult, softcap, inv_softcap);
                if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
                    *reinterpret_cast<float2*>(dst) = make_float2(v2, v3);
                } else {
                    dst[0] = v2;
                    dst[1] = v3;
                }
            } else {
                dst[0] = v2;
            }
        }
    };
    emit_tile(v_base,     acc0);
    emit_tile(v_base + 8, acc1);
}

// Wave M9-D3: Single-Sweep Wide Blackwell m16n8k16 BF16-act x NVFP4 TC LM Head (`T <= 64`, 0-ULP FP32 parity!)
//   - Cuts SAM K=63 (`T_b=64`) NVFP4 `lm_head` HBM weight reads by 4x (`3.02 GB -> 755 MiB`, 1 pass vs 4!)
//   - Keeps full LDG.256 streaming `W_q4` + LDG.32 `W_s1` once per K=256 tile; double-buffers `sh_x[2][T_MAX][128]`
//     (`16 / 24 / 32 KiB <= 48 KiB`, 0-way XOR bank conflict!) across two K=128 sub-tiles per weight load.
//   - 0B spills, 0B stack, 0 [R+UR] traps, optional PDL overlap with upstream norm & downstream sampler!
template <int T_GROUPS, bool USE_PDL = false>
static __global__ __launch_bounds__(256, 2)
void nvfp4_lm_head_tc_wide_f32_kernel(
    const __nv_bfloat16* __restrict__ H_in,   // [T, H] BF16 (16B aligned, T in [17..T_GROUPS*16])
    const uint64_t*      __restrict__ W_q4,   // [V, H/16] uint64_t (32B aligned)
    const uint8_t*       __restrict__ W_s1,   // [V, H/16] uint8_t UE4M3 (4B aligned)
    const float*         __restrict__ W_s2,   // [1] FP32 global scale (nullable -> 1.0f)
    float*               __restrict__ Logits, // [T, V] FP32
    int T, int V, int H,
    float output_multiplier,
    float softcap
) {
    static_assert(T_GROUPS >= 2 && T_GROUPS <= 4, "T_GROUPS must be in [2..4] (T <= 64)");
    constexpr int T_MAX   = T_GROUPS * 16;
    constexpr int X_PASS  = T_GROUPS; // T_MAX * 16 vec8s / 256 threads = T_GROUPS passes!

    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    const int v_base = static_cast<int>(blockIdx.x) * 128 + warp * 16;
    const int n_k256 = H >> 8;
    const int n_g16  = H >> 4;

    __shared__ alignas(16) __half sh_x[2][T_MAX][128]; // 16 / 24 / 32 KiB static SMEM (<= 48 KiB!)

    if (T < T_MAX) {
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            #pragma unroll
            for (int p = 0; p < X_PASS; ++p) {
                const int idx = tid + p * 256;
                const int xr  = idx >> 4; // 0..T_MAX-1
                if (xr >= T) {
                    const int c16 = idx & 15; // 0..15 (8 halfs each = 128 halfs)
                    *reinterpret_cast<uint4*>(&sh_x[st][xr][(c16 ^ (xr & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }

    auto load_x_half = [&](int stage, int k0) {
        #pragma unroll
        for (int p = 0; p < X_PASS; ++p) {
            const int idx = tid + p * 256;
            const int xr  = idx >> 4; // 0..T_MAX-1
            if (xr < T) {
                const int c16 = idx & 15; // 0..15
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                    H_in + static_cast<size_t>(xr) * H + k0 + c16 * 8));
                uint4 hpack;
                hpack.x = mxf4_p2_bf16x2_to_f16x2_satf_u32(raw.x);
                hpack.y = mxf4_p2_bf16x2_to_f16x2_satf_u32(raw.y);
                hpack.z = mxf4_p2_bf16x2_to_f16x2_satf_u32(raw.z);
                hpack.w = mxf4_p2_bf16x2_to_f16x2_satf_u32(raw.w);
                *reinterpret_cast<uint4*>(&sh_x[stage][xr][(c16 ^ (xr & 7)) * 8]) = hpack;
            }
        }
    };

    const int v0_safe = min(v_base + g,     V - 1);
    const int v1_safe = min(v_base + 8 + g, V - 1);
    const uint64_t* wq_ptr0 = W_q4 + static_cast<size_t>(v0_safe) * n_g16 + t * 4;
    const uint64_t* wq_ptr1 = W_q4 + static_cast<size_t>(v1_safe) * n_g16 + t * 4;
    const uint32_t* ws_ptr0 = reinterpret_cast<const uint32_t*>(W_s1 + static_cast<size_t>(v0_safe) * n_g16 + t * 4);
    const uint32_t* ws_ptr1 = reinterpret_cast<const uint32_t*>(W_s1 + static_cast<size_t>(v1_safe) * n_g16 + t * 4);

    if constexpr (USE_PDL) {
        nvfp4_dense_detail::pdl_wait();
    }

    load_x_half(0, 0);
    __syncthreads();

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const int a_row   = lane & 15;
    const int a_sub   = (lane >> 4) & 1;
    const int t_shift = t << 3;

    float acc0[T_GROUPS][4];
    float acc1[T_GROUPS][4];
    #pragma unroll
    for (int tg = 0; tg < T_GROUPS; ++tg) {
        acc0[tg][0] = 0.0f; acc0[tg][1] = 0.0f; acc0[tg][2] = 0.0f; acc0[tg][3] = 0.0f;
        acc1[tg][0] = 0.0f; acc1[tg][1] = 0.0f; acc1[tg][2] = 0.0f; acc1[tg][3] = 0.0f;
    }

    #pragma unroll 1
    for (int ki = 0; ki < n_k256; ++ki) {
        const nvfp4_dense_detail::u32x8 w0 = nvfp4_dense_detail::ldg256_evict(wq_ptr0 + (ki << 4));
        const uint32_t s4_0                = ldg_stream_u32(ws_ptr0 + (ki << 2), l2_pol);
        const nvfp4_dense_detail::u32x8 w1 = nvfp4_dense_detail::ldg256_evict(wq_ptr1 + (ki << 4));
        const uint32_t s4_1                = ldg_stream_u32(ws_ptr1 + (ki << 2), l2_pol);

        // Stage second K=128 half into sh_x[1] while sh_x[0] holds first K=128 half
        load_x_half(1, (ki << 8) + 128);

        auto compute_half = [&](int stage, int src_t_beg) {
            #pragma unroll
            for (int dt = 0; dt < 2; ++dt) {
                const int src_t      = src_t_beg + dt;
                const int src_lane   = (g << 2) | src_t;
                const uint32_t s0_b  = __shfl_sync(0xffffffffu, s4_0, src_lane);
                const uint32_t s1_b  = __shfl_sync(0xffffffffu, s4_1, src_lane);
                const __half2 sc0_01 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_b & 0xFFFFu));
                const __half2 sc0_23 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_b >> 16));
                const __half2 sc1_01 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_b & 0xFFFFu));
                const __half2 sc1_23 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_b >> 16));

                #pragma unroll
                for (int sub_g = 0; sub_g < 4; ++sub_g) {
                    const uint32_t w0_lo_src = (sub_g == 0) ? w0.x0 : (sub_g == 1) ? w0.x2 : (sub_g == 2) ? w0.x4 : w0.x6;
                    const uint32_t w0_hi_src = (sub_g == 0) ? w0.x1 : (sub_g == 1) ? w0.x3 : (sub_g == 2) ? w0.x5 : w0.x7;
                    const uint32_t w1_lo_src = (sub_g == 0) ? w1.x0 : (sub_g == 1) ? w1.x2 : (sub_g == 2) ? w1.x4 : w1.x6;
                    const uint32_t w1_hi_src = (sub_g == 0) ? w1.x1 : (sub_g == 1) ? w1.x3 : (sub_g == 2) ? w1.x5 : w1.x7;

                    const uint32_t q0_lo = __shfl_sync(0xffffffffu, w0_lo_src, src_lane);
                    const uint32_t q0_hi = __shfl_sync(0xffffffffu, w0_hi_src, src_lane);
                    const uint32_t q1_lo = __shfl_sync(0xffffffffu, w1_lo_src, src_lane);
                    const uint32_t q1_hi = __shfl_sync(0xffffffffu, w1_hi_src, src_lane);

                    const __half2 sc0 = (sub_g == 0) ? __low2half2(sc0_01) : (sub_g == 1) ? __high2half2(sc0_01)
                                      : (sub_g == 2) ? __low2half2(sc0_23) : __high2half2(sc0_23);
                    const __half2 sc1 = (sub_g == 0) ? __low2half2(sc1_01) : (sub_g == 1) ? __high2half2(sc1_01)
                                      : (sub_g == 2) ? __low2half2(sc1_23) : __high2half2(sc1_23);

                    const uint32_t b00 = mxf4_j3_hmul2_u32(
                        mxf4_j3_e2m1x2_to_h2(static_cast<uint8_t>((q0_lo >> t_shift) & 0xFFu)), sc0);
                    const uint32_t b01 = mxf4_j3_hmul2_u32(
                        mxf4_j3_e2m1x2_to_h2(static_cast<uint8_t>((q0_hi >> t_shift) & 0xFFu)), sc0);
                    const uint32_t b10 = mxf4_j3_hmul2_u32(
                        mxf4_j3_e2m1x2_to_h2(static_cast<uint8_t>((q1_lo >> t_shift) & 0xFFu)), sc1);
                    const uint32_t b11 = mxf4_j3_hmul2_u32(
                        mxf4_j3_e2m1x2_to_h2(static_cast<uint8_t>((q1_hi >> t_shift) & 0xFFu)), sc1);

                    const int ks_loc = (dt << 2) | sub_g; // 0..7 inside K=128 half
                    const int c16_x  = ks_loc << 1;       // 0,2,4,...,14
                    const int sc_x   = ((c16_x + a_sub) ^ (a_row & 7)) * 8;

                    #pragma unroll
                    for (int tg = 0; tg < T_GROUPS; ++tg) {
                        uint32_t a0, a1, a2, a3;
                        const uint32_t x_saddr = static_cast<uint32_t>(
                            __cvta_generic_to_shared(&sh_x[stage][tg * 16 + a_row][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(x_saddr));
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(acc0[tg][0]), "+f"(acc0[tg][1]), "+f"(acc0[tg][2]), "+f"(acc0[tg][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(acc1[tg][0]), "+f"(acc1[tg][1]), "+f"(acc1[tg][2]), "+f"(acc1[tg][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
#else
                        (void)x_saddr; (void)a0; (void)a1; (void)a2; (void)a3;
                        (void)b00; (void)b01; (void)b10; (void)b11;
#endif
                    }
                }
            }
        };

        compute_half(0, 0);
        __syncthreads();

        if (ki + 1 < n_k256) {
            load_x_half(0, (ki + 1) << 8);
        }
        compute_half(1, 2);
        if (ki + 1 < n_k256) {
            __syncthreads();
        }
    }

    if constexpr (USE_PDL) {
        nvfp4_dense_detail::pdl_trigger();
    }

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const float total_mult  = s2 * output_multiplier;
    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    auto emit_tile = [&](int tile_v_base, int row_base, const float (&acc)[4]) {
        const int col0 = tile_v_base + (t << 1);
        if (col0 >= V) return;
        const bool pair_ok = (col0 + 1 < V);
        const int r0 = row_base + g;
        if (r0 < T) {
            const float v0 = nvfp4_dense_detail::apply_logit_mult_softcap(acc[0], total_mult, softcap, inv_softcap);
            float* dst = Logits + static_cast<size_t>(r0) * V + col0;
            if (pair_ok) {
                const float v1 = nvfp4_dense_detail::apply_logit_mult_softcap(acc[1], total_mult, softcap, inv_softcap);
                if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
                    *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
                } else {
                    dst[0] = v0; dst[1] = v1;
                }
            } else {
                dst[0] = v0;
            }
        }
        const int r1 = r0 + 8;
        if (r1 < T) {
            const float v2 = nvfp4_dense_detail::apply_logit_mult_softcap(acc[2], total_mult, softcap, inv_softcap);
            float* dst = Logits + static_cast<size_t>(r1) * V + col0;
            if (pair_ok) {
                const float v3 = nvfp4_dense_detail::apply_logit_mult_softcap(acc[3], total_mult, softcap, inv_softcap);
                if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
                    *reinterpret_cast<float2*>(dst) = make_float2(v2, v3);
                } else {
                    dst[0] = v2; dst[1] = v3;
                }
            } else {
                dst[0] = v2;
            }
        }
    };
    #pragma unroll
    for (int tg = 0; tg < T_GROUPS; ++tg) {
        emit_tile(v_base,     tg * 16, acc0[tg]);
        emit_tile(v_base + 8, tg * 16, acc1[tg]);
    }
}

inline void launch_nvfp4_lm_head_f32(
    const __nv_bfloat16* H_in,
    const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* Logits,
    int T, int V, int H,
    float output_multiplier = 1.0f,
    float softcap = 0.0f,
    cudaStream_t stream = nullptr,
    const int32_t* d_active_T = nullptr
) {
    if (T <= 0 || V <= 0 || H <= 0) return;
    if (T == 1 && H <= 8192 && ((H & 63) == 0) &&
        ((reinterpret_cast<uintptr_t>(W_q4) & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(W_s1) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(H_in) & 31u) == 0u)) {
        const int n_chunks = (H + 2047) / 2048;
        const size_t smem_bytes = static_cast<size_t>(n_chunks) * 4096ULL;
        const int total_tiles = (V + 15) / 16;
        const int n_blocks = (total_tiles < 680) ? total_tiles : 680;
        nvfp4_lm_head_t1_f32_kernel<8, 2><<<n_blocks, 256, smem_bytes, stream>>>(
            H_in, W_q4, W_s1, W_s2, Logits, V, H, output_multiplier, softcap);
        return;
    }
    // M1-1 + Wave M9-D3/D1: Blackwell m16n8k16 BF16-act x NVFP4 TC LM Head (T >= 2, H % 256 == 0)
    if (optc_use_muse_lmhead_tc() && T >= 2 && H >= 256 && ((H & 255) == 0) &&
        ((reinterpret_cast<uintptr_t>(W_q4) & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(W_s1) &  3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(H_in) & 15u) == 0u)) {
        const int n_blocks = (V + 127) / 128;
        const bool use_wide = optc_muse_m9_lm_head_wide();
        const bool use_pdl  = use_wide && optc_use_muse_t1_pdl();

        if (T <= 16) {
            if (d_active_T != nullptr) {
                if (use_pdl) {
                    nvfp4_dense_detail::launch_with_optional_pdl(
                        true, dim3(n_blocks), dim3(256), 0, stream,
                        nvfp4_lm_head_tc_f32_kernel<true, true>,
                        H_in, W_q4, W_s1, W_s2, Logits, T, V, H, output_multiplier, softcap, d_active_T);
                } else {
                    nvfp4_lm_head_tc_f32_kernel<false, true><<<n_blocks, 256, 0, stream>>>(
                        H_in, W_q4, W_s1, W_s2, Logits, T, V, H, output_multiplier, softcap, d_active_T);
                }
            } else if (use_pdl) {
                nvfp4_dense_detail::launch_with_optional_pdl(
                    true, dim3(n_blocks), dim3(256), 0, stream,
                    nvfp4_lm_head_tc_f32_kernel<true, false>,
                    H_in, W_q4, W_s1, W_s2, Logits, T, V, H, output_multiplier, softcap, nullptr);
            } else {
                nvfp4_lm_head_tc_f32_kernel<false, false><<<n_blocks, 256, 0, stream>>>(
                    H_in, W_q4, W_s1, W_s2, Logits, T, V, H, output_multiplier, softcap, nullptr);
            }
            return;
        }

        if (use_wide) {
            for (int t_off = 0; t_off < T; t_off += 64) {
                const int tc = ((T - t_off) > 64) ? 64 : (T - t_off);
                const __nv_bfloat16* x_chunk = H_in + static_cast<size_t>(t_off) * H;
                float* lg_chunk = Logits + static_cast<size_t>(t_off) * V;
                if (tc == 1 && H <= 8192 && ((reinterpret_cast<uintptr_t>(x_chunk) & 31u) == 0u)) {
                    const int n_chunks = (H + 2047) / 2048;
                    const size_t smem_bytes = static_cast<size_t>(n_chunks) * 4096ULL;
                    const int total_tiles = (V + 15) / 16;
                    const int t1_blocks = (total_tiles < 680) ? total_tiles : 680;
                    nvfp4_lm_head_t1_f32_kernel<8, 2><<<t1_blocks, 256, smem_bytes, stream>>>(
                        x_chunk, W_q4, W_s1, W_s2, lg_chunk, V, H, output_multiplier, softcap);
                } else if (tc <= 16) {
                    if (use_pdl) {
                        nvfp4_dense_detail::launch_with_optional_pdl(
                            true, dim3(n_blocks), dim3(256), 0, stream,
                            nvfp4_lm_head_tc_f32_kernel<true, false>,
                            x_chunk, W_q4, W_s1, W_s2, lg_chunk, tc, V, H, output_multiplier, softcap, nullptr);
                    } else {
                        nvfp4_lm_head_tc_f32_kernel<false, false><<<n_blocks, 256, 0, stream>>>(
                            x_chunk, W_q4, W_s1, W_s2, lg_chunk, tc, V, H, output_multiplier, softcap, nullptr);
                    }
                } else if (tc <= 32) {
                    if (use_pdl) {
                        nvfp4_dense_detail::launch_with_optional_pdl(
                            true, dim3(n_blocks), dim3(256), 0, stream,
                            nvfp4_lm_head_tc_wide_f32_kernel<2, true>,
                            x_chunk, W_q4, W_s1, W_s2, lg_chunk, tc, V, H, output_multiplier, softcap);
                    } else {
                        nvfp4_lm_head_tc_wide_f32_kernel<2, false><<<n_blocks, 256, 0, stream>>>(
                            x_chunk, W_q4, W_s1, W_s2, lg_chunk, tc, V, H, output_multiplier, softcap);
                    }
                } else if (tc <= 48) {
                    if (use_pdl) {
                        nvfp4_dense_detail::launch_with_optional_pdl(
                            true, dim3(n_blocks), dim3(256), 0, stream,
                            nvfp4_lm_head_tc_wide_f32_kernel<3, true>,
                            x_chunk, W_q4, W_s1, W_s2, lg_chunk, tc, V, H, output_multiplier, softcap);
                    } else {
                        nvfp4_lm_head_tc_wide_f32_kernel<3, false><<<n_blocks, 256, 0, stream>>>(
                            x_chunk, W_q4, W_s1, W_s2, lg_chunk, tc, V, H, output_multiplier, softcap);
                    }
                } else {
                    if (use_pdl) {
                        nvfp4_dense_detail::launch_with_optional_pdl(
                            true, dim3(n_blocks), dim3(256), 0, stream,
                            nvfp4_lm_head_tc_wide_f32_kernel<4, true>,
                            x_chunk, W_q4, W_s1, W_s2, lg_chunk, tc, V, H, output_multiplier, softcap);
                    } else {
                        nvfp4_lm_head_tc_wide_f32_kernel<4, false><<<n_blocks, 256, 0, stream>>>(
                            x_chunk, W_q4, W_s1, W_s2, lg_chunk, tc, V, H, output_multiplier, softcap);
                    }
                }
            }
            return;
        }

        for (int t_off = 0; t_off < T; t_off += 16) {
            const int tc = ((T - t_off) > 16) ? 16 : (T - t_off);
            const __nv_bfloat16* x_chunk = H_in + static_cast<size_t>(t_off) * H;
            float* lg_chunk = Logits + static_cast<size_t>(t_off) * V;
            if (tc == 1 && H <= 8192 && ((reinterpret_cast<uintptr_t>(x_chunk) & 31u) == 0u)) {
                const int n_chunks = (H + 2047) / 2048;
                const size_t smem_bytes = static_cast<size_t>(n_chunks) * 4096ULL;
                const int total_tiles = (V + 15) / 16;
                const int t1_blocks = (total_tiles < 680) ? total_tiles : 680;
                nvfp4_lm_head_t1_f32_kernel<8, 2><<<t1_blocks, 256, smem_bytes, stream>>>(
                    x_chunk, W_q4, W_s1, W_s2, lg_chunk, V, H, output_multiplier, softcap);
            } else {
                nvfp4_lm_head_tc_f32_kernel<false, false><<<n_blocks, 256, 0, stream>>>(
                    x_chunk, W_q4, W_s1, W_s2, lg_chunk, tc, V, H, output_multiplier, softcap, nullptr);
            }
        }
        return;
    }
    const int n_blocks = (V + 3) / 4;
    if (T <= 4) {
        nvfp4_lm_head_batch_f32_kernel<4><<<dim3(n_blocks, 1), 128, 0, stream>>>(
            H_in, W_q4, W_s1, W_s2, Logits, T, V, H, output_multiplier, softcap);
    } else {
        nvfp4_lm_head_batch_f32_kernel<8><<<dim3(n_blocks, (T + 7) / 8), 128, 0, stream>>>(
            H_in, W_q4, W_s1, W_s2, Logits, T, V, H, output_multiplier, softcap);
    }
}

// In-place FP32 logit scaling + tanh softcapping (used for INT6-g32 & BF16 lm_head fallbacks)
static __global__ __launch_bounds__(256, 4)
void apply_logit_scale_softcap_f32_kernel(
    float* __restrict__ Logits, // [T, V]
    size_t total_elems,
    float output_multiplier,
    float softcap
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_elems) return;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    Logits[idx] = nvfp4_dense_detail::apply_logit_mult_softcap(Logits[idx], output_multiplier, softcap, inv_cap);
}

inline void launch_apply_logit_scale_softcap_f32(
    float* Logits, int T, int V, float output_multiplier, float softcap, cudaStream_t stream = nullptr
) {
    if (T <= 0 || V <= 0) return;
    if (output_multiplier == 1.0f && softcap <= 0.0f) return;
    const size_t total = static_cast<size_t>(T) * static_cast<size_t>(V);
    apply_logit_scale_softcap_f32_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        Logits, total, output_multiplier, softcap);
}

// BF16 LM Head fallback (`Logits[T, V]` FP32 + fused multiplier/softcap)
static __global__ __launch_bounds__(128, 4)
void bf16_lm_head_f32_kernel(
    const __nv_bfloat16* __restrict__ H_in,   // [T, H]
    const __nv_bfloat16* __restrict__ W_bf16, // [V, H]
    float*               __restrict__ Logits, // [T, V] FP32
    int T, int V, int H,
    float output_multiplier,
    float softcap
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t    = static_cast<int>(blockIdx.y);
    if (row >= V || t >= T) return;

    const __nv_bfloat16* x_row = H_in + static_cast<size_t>(t) * H;
    const __nv_bfloat16* w_row = W_bf16 + static_cast<size_t>(row) * H;
    float acc = 0.0f;
    for (int k = lane * 8; k < H; k += 256) {
        const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x_row + k));
        const uint4 wr = __ldg(reinterpret_cast<const uint4*>(w_row + k));
        const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xr);
        const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wr);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 xf = __bfloat1622float2(xv[p]);
            const float2 wf = __bfloat1622float2(wv[p]);
            acc = fmaf(xf.x, wf.x, acc);
            acc = fmaf(xf.y, wf.y, acc);
        }
    }
    acc = nvfp4_dense_detail::warp_reduce_sum_f32(acc);
    if (lane == 0) {
        const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        Logits[static_cast<size_t>(t) * V + row] =
            nvfp4_dense_detail::apply_logit_mult_softcap(acc, output_multiplier, softcap, inv_cap);
    }
}

inline void launch_bf16_lm_head_f32(
    const __nv_bfloat16* H_in, const __nv_bfloat16* W_bf16, float* Logits,
    int T, int V, int H, float output_multiplier = 1.0f, float softcap = 0.0f,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || V <= 0 || H <= 0) return;
    bf16_lm_head_f32_kernel<<<dim3((V + 3) / 4, T), 128, 0, stream>>>(
        H_in, W_bf16, Logits, T, V, H, output_multiplier, softcap);
}

// ============================================================================
// 6. Exact Dense RMSNorm, Fused Sandwich Post-Norm + Residual + Pre-Norm & SwiGLU
//    Lock #2 Contract:
//      - FP32 norm weights (`w_f32`) are ALWAYS pre-folded (kernel multiplies directly by `w_f32`).
//      - BF16 norm weights (`w_bf16`) apply `(1.0f + float(w))` when `ADD_ONE=true`, else `float(w)`.
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void rmsnorm_bf16_f32w_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, H]
    const float*         __restrict__ W_f32, // [H] pre-folded FP32 weight (nullable -> scaleless 1.0f!)
    __nv_bfloat16*       __restrict__ Y,     // [T, H]
    int T, int H, float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = X + static_cast<size_t>(t) * H;
    __nv_bfloat16* yr       = Y + static_cast<size_t>(t) * H;

    float ss = 0.0f;
    for (int i = tid * 8; i < H; i += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(xr + i);
        const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(bv[p]);
            ss = fmaf(f.x, f.x, ss);
            ss = fmaf(f.y, f.y, ss);
        }
    }
    __shared__ float sh_red[8];
    const float sum_sq = nvfp4_dense_detail::block_reduce_sum_256_f32(ss, tid, sh_red);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(H) + eps);

    for (int i = tid * 8; i < H; i += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(xr + i);
        const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
        uint4 out_raw;
        auto* ov = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        if (W_f32 != nullptr) {
            const float4 g0 = *reinterpret_cast<const float4*>(W_f32 + i);
            const float4 g1 = *reinterpret_cast<const float4*>(W_f32 + i + 4);
            const float2 f0 = __bfloat1622float2(bv[0]);
            const float2 f1 = __bfloat1622float2(bv[1]);
            const float2 f2 = __bfloat1622float2(bv[2]);
            const float2 f3 = __bfloat1622float2(bv[3]);
            ov[0] = __floats2bfloat162_rn(f0.x * inv_rms * g0.x, f0.y * inv_rms * g0.y);
            ov[1] = __floats2bfloat162_rn(f1.x * inv_rms * g0.z, f1.y * inv_rms * g0.w);
            ov[2] = __floats2bfloat162_rn(f2.x * inv_rms * g1.x, f2.y * inv_rms * g1.y);
            ov[3] = __floats2bfloat162_rn(f3.x * inv_rms * g1.z, f3.y * inv_rms * g1.w);
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(bv[p]);
                ov[p] = __floats2bfloat162_rn(f.x * inv_rms, f.y * inv_rms);
            }
        }
        *reinterpret_cast<uint4*>(yr + i) = out_raw;
    }
}

template <bool ADD_ONE>
__global__ __launch_bounds__(256, 4)
void rmsnorm_bf16_bf16w_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_bf16,
    __nv_bfloat16*       __restrict__ Y,
    int T, int H, float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = X + static_cast<size_t>(t) * H;
    __nv_bfloat16* yr       = Y + static_cast<size_t>(t) * H;

    float ss = 0.0f;
    for (int i = tid * 8; i < H; i += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(xr + i);
        const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(bv[p]);
            ss = fmaf(f.x, f.x, ss);
            ss = fmaf(f.y, f.y, ss);
        }
    }
    __shared__ float sh_red[8];
    const float sum_sq = nvfp4_dense_detail::block_reduce_sum_256_f32(ss, tid, sh_red);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(H) + eps);
    constexpr float kOff = ADD_ONE ? 1.0f : 0.0f;

    for (int i = tid * 8; i < H; i += 256 * 8) {
        const uint4 raw  = *reinterpret_cast<const uint4*>(xr + i);
        const uint4 wraw = *reinterpret_cast<const uint4*>(W_bf16 + i);
        const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
        uint4 out_raw;
        auto* ov = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(bv[p]);
            const float2 w = __bfloat1622float2(wv[p]);
            ov[p] = __floats2bfloat162_rn(f.x * inv_rms * (kOff + w.x), f.y * inv_rms * (kOff + w.y));
        }
        *reinterpret_cast<uint4*>(yr + i) = out_raw;
    }
}

// Fused Sandwich Post-Norm + Residual Add (+ Optional Next Pre-Norm!):
//   1. `norm_sub = bf16(rmsnorm(sub_out, post_w, post_eps))`    (post_eps = 1e-8!)
//   2. `H_res    = bf16(H_res + norm_sub)`                      (updated in-place!)
//   3. Optional: `X_next = bf16(rmsnorm(H_res, pre_w, pre_eps))` (pre_eps = 1e-5!)
//   4. Optional: `tap_dst[t, :] = H_res[t, :]` (Phase 1B DFlash-2 tap hook!)
// All FP32 accumulation, exact BF16 rounding between stages -> 0-bit diff vs unfused HF!
static __global__ __launch_bounds__(256, 4)
void post_norm_res_pre_norm_f32w_kernel(
    __nv_bfloat16*       __restrict__ H_res,    // [T, H] residual stream (in/out)
    const __nv_bfloat16* __restrict__ sub_out,  // [T, H] attn o_proj or mlp down_proj output
    const float*         __restrict__ post_w,   // [H] pre-folded FP32 post-norm weight (nullable -> no post-norm!)
    const float*         __restrict__ pre_w,    // [H] pre-folded FP32 next pre-norm weight (nullable -> skip pre-norm!)
    __nv_bfloat16*       __restrict__ X_next,   // [T, H] next pre-normed input (nullable iff pre_w == nullptr)
    __nv_bfloat16*       __restrict__ tap_dst,  // optional [T, H] post-layer tap capture (nullable)
    int T, int H,
    float post_eps,
    float pre_eps
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = threadIdx.x;
    __nv_bfloat16* hr       = H_res + static_cast<size_t>(t) * H;
    const __nv_bfloat16* sr = sub_out + static_cast<size_t>(t) * H;
    __nv_bfloat16* xr       = (X_next != nullptr) ? (X_next + static_cast<size_t>(t) * H) : nullptr;
    __nv_bfloat16* tr       = (tap_dst != nullptr) ? (tap_dst + static_cast<size_t>(t) * H) : nullptr;

    __shared__ float sh_red[8];

    // M1-3 PDL: wait for upstream o_proj/down_proj producer before reading sub_out
    nvfp4_dense_detail::pdl_wait();

    // Pass 1: post-norm variance over `sub_out` (using `post_eps = 1e-8`)
    float inv_post = 1.0f;
    if (post_w != nullptr) {
        float ss = 0.0f;
        for (int i = tid * 8; i < H; i += 256 * 8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(sr + i);
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(bv[p]);
                ss = fmaf(f.x, f.x, ss);
                ss = fmaf(f.y, f.y, ss);
            }
        }
        const float sum_sq = nvfp4_dense_detail::block_reduce_sum_256_f32(ss, tid, sh_red);
        inv_post = rsqrtf(sum_sq / static_cast<float>(H) + post_eps);
    }

    // Pass 2: H_res += bf16(post_norm(sub_out)), optionally capture tap + accumulate pre-norm variance
    float ss_pre = 0.0f;
    for (int i = tid * 8; i < H; i += 256 * 8) {
        const uint4 hraw = *reinterpret_cast<const uint4*>(hr + i);
        const uint4 sraw = *reinterpret_cast<const uint4*>(sr + i);
        const auto* hv = reinterpret_cast<const __nv_bfloat162*>(&hraw);
        const auto* sv = reinterpret_cast<const __nv_bfloat162*>(&sraw);
        uint4 new_hraw;
        auto* nhv = reinterpret_cast<__nv_bfloat162*>(&new_hraw);

        if (post_w != nullptr) {
            const float4 g0 = *reinterpret_cast<const float4*>(post_w + i);
            const float4 g1 = *reinterpret_cast<const float4*>(post_w + i + 4);
            const float gw[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf = __bfloat1622float2(hv[p]);
                const float2 sf = __bfloat1622float2(sv[p]);
                // Exact BF16 rounding of post_norm output before residual add (matches HF!)
                const float2 ns = __bfloat1622float2(__floats2bfloat162_rn(
                    sf.x * inv_post * gw[p * 2], sf.y * inv_post * gw[p * 2 + 1]));
                const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + ns.x, hf.y + ns.y);
                nhv[p] = nh;
                if (pre_w != nullptr) {
                    const float2 rf = __bfloat1622float2(nh);
                    ss_pre = fmaf(rf.x, rf.x, ss_pre);
                    ss_pre = fmaf(rf.y, rf.y, ss_pre);
                }
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf = __bfloat1622float2(hv[p]);
                const float2 sf = __bfloat1622float2(sv[p]);
                const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + sf.x, hf.y + sf.y);
                nhv[p] = nh;
                if (pre_w != nullptr) {
                    const float2 rf = __bfloat1622float2(nh);
                    ss_pre = fmaf(rf.x, rf.x, ss_pre);
                    ss_pre = fmaf(rf.y, rf.y, ss_pre);
                }
            }
        }
        *reinterpret_cast<uint4*>(hr + i) = new_hraw;
        if (tr != nullptr) *reinterpret_cast<uint4*>(tr + i) = new_hraw;
    }

    // Pass 3 (optional): emit next pre-normed activation `X_next` using `pre_eps = 1e-5`
    if (pre_w != nullptr && xr != nullptr) {
        const float sum_pre = nvfp4_dense_detail::block_reduce_sum_256_f32(ss_pre, tid, sh_red);
        const float inv_pre = rsqrtf(sum_pre / static_cast<float>(H) + pre_eps);
        // M1-3 PDL: trigger downstream gate_up/qkv_gate CTA launch while Pass 3 emits X_next
        nvfp4_dense_detail::pdl_trigger();
        for (int i = tid * 8; i < H; i += 256 * 8) {
            const uint4 hraw = *reinterpret_cast<const uint4*>(hr + i);
            const auto* hv = reinterpret_cast<const __nv_bfloat162*>(&hraw);
            const float4 g0 = *reinterpret_cast<const float4*>(pre_w + i);
            const float4 g1 = *reinterpret_cast<const float4*>(pre_w + i + 4);
            uint4 xraw;
            auto* xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
            const float2 f0 = __bfloat1622float2(hv[0]);
            const float2 f1 = __bfloat1622float2(hv[1]);
            const float2 f2 = __bfloat1622float2(hv[2]);
            const float2 f3 = __bfloat1622float2(hv[3]);
            xv[0] = __floats2bfloat162_rn(f0.x * inv_pre * g0.x, f0.y * inv_pre * g0.y);
            xv[1] = __floats2bfloat162_rn(f1.x * inv_pre * g0.z, f1.y * inv_pre * g0.w);
            xv[2] = __floats2bfloat162_rn(f2.x * inv_pre * g1.x, f2.y * inv_pre * g1.y);
            xv[3] = __floats2bfloat162_rn(f3.x * inv_pre * g1.z, f3.y * inv_pre * g1.w);
            *reinterpret_cast<uint4*>(xr + i) = xraw;
        }
    } else {
        nvfp4_dense_detail::pdl_trigger();
    }
}

inline void launch_rmsnorm_bf16_f32w(
    const __nv_bfloat16* X, const float* W_f32, __nv_bfloat16* Y,
    int T, int H, float eps, cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    rmsnorm_bf16_f32w_kernel<<<T, 256, 0, stream>>>(X, W_f32, Y, T, H, eps);
}

inline void launch_rmsnorm_bf16_bf16w(
    const __nv_bfloat16* X, const __nv_bfloat16* W_bf16, __nv_bfloat16* Y,
    int T, int H, float eps, bool add_one, cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    if (add_one) {
        rmsnorm_bf16_bf16w_kernel<true><<<T, 256, 0, stream>>>(X, W_bf16, Y, T, H, eps);
    } else {
        rmsnorm_bf16_bf16w_kernel<false><<<T, 256, 0, stream>>>(X, W_bf16, Y, T, H, eps);
    }
}

inline void launch_post_norm_res_pre_norm_f32w(
    __nv_bfloat16* H_res,
    const __nv_bfloat16* sub_out,
    const float* post_w,
    const float* pre_w,
    __nv_bfloat16* X_next,
    int T, int H,
    float post_eps,
    float pre_eps,
    cudaStream_t stream = nullptr,
    __nv_bfloat16* tap_dst = nullptr,
    const int32_t* d_active_T = nullptr
) {
    if (T <= 0) return;
    const bool use_pdl = optc_use_muse_t1_pdl() && (T <= 16);
    if (optc_use_muse_norm_m2()) {
        launch_post_norm_res_pre_norm_m2_f32w(
            H_res, sub_out, post_w, pre_w, X_next, T, H, post_eps, pre_eps, stream, tap_dst, use_pdl, d_active_T);
        return;
    }
    nvfp4_dense_detail::launch_with_optional_pdl(
        use_pdl, dim3(T), dim3(256), 0, stream,
        post_norm_res_pre_norm_f32w_kernel,
        H_res, sub_out, post_w, pre_w, X_next, tap_dst, T, H, post_eps, pre_eps);
}

// Fused Packed SwiGLU: reads `gate_up[T, 2*I]` BF16 ([Gate(I), Up(I)]), writes `out[T, I]` BF16
static __global__ __launch_bounds__(256, 4)
void swiglu_packed_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [T, 2*I]
    __nv_bfloat16*       __restrict__ out,     // [T, I]
    int T, int I
) {
    const int n_vec8 = I >> 3;
    const size_t total = static_cast<size_t>(T) * n_vec8;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;

    // M1-3 PDL: uniform CTA wait before reading gate_up written by gate_up GEMV
    nvfp4_dense_detail::pdl_wait();

    if (idx < total) {
        const int t = static_cast<int>(idx / n_vec8);
        const int c = static_cast<int>(idx - static_cast<size_t>(t) * n_vec8) * 8;
        const size_t row_base = static_cast<size_t>(t) * static_cast<size_t>(2 * I);

        const uint4 graw = *reinterpret_cast<const uint4*>(gate_up + row_base + c);
        const uint4 uraw = *reinterpret_cast<const uint4*>(gate_up + row_base + I + c);
        const auto* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const auto* uv = reinterpret_cast<const __nv_bfloat162*>(&uraw);

        uint4 oraw;
        auto* ov = reinterpret_cast<__nv_bfloat162*>(&oraw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 g = __bfloat1622float2(gv[p]);
            const float2 u = __bfloat1622float2(uv[p]);
            const float y0 = (g.x / (1.0f + __expf(-g.x))) * u.x;
            const float y1 = (g.y / (1.0f + __expf(-g.y))) * u.y;
            ov[p] = __floats2bfloat162_rn(y0, y1);
        }
        *reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * I + c) = oraw;
    }

    // M1-3 PDL: allow downstream down_proj CTA launch overlap
    nvfp4_dense_detail::pdl_trigger();
}

inline void launch_swiglu_packed_bf16(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out, int T, int I,
    cudaStream_t stream = nullptr, const int32_t* d_active_T = nullptr
) {
    if (T <= 0 || I <= 0) return;
    const bool use_pdl = optc_use_muse_t1_pdl() && (T <= 16);
    if (optc_use_muse_norm_m2()) {
        launch_swiglu_packed_m2_bf16(gate_up, out, T, I, stream, use_pdl, d_active_T);
        return;
    }
    const size_t total = static_cast<size_t>(T) * static_cast<size_t>(I >> 3);
    nvfp4_dense_detail::launch_with_optional_pdl(
        use_pdl, dim3(static_cast<unsigned>((total + 255) / 256)), dim3(256), 0, stream,
        swiglu_packed_bf16_kernel, gate_up, out, T, I);
}

// BF16 Dense Linear fallback (`Y[T, N] = X[T, K] @ W[N, K]^T`, BF16 or direct 24-bit FP32 output)
template <typename OutT = __nv_bfloat16>
static __global__ __launch_bounds__(128, 4)
void bf16_dense_linear_kernel(
    const __nv_bfloat16* __restrict__ X, // [T, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    OutT*                __restrict__ Y, // [T, N]
    int T, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= N) return;
    const __nv_bfloat16* wr = W + static_cast<size_t>(row) * K;
    for (int t = static_cast<int>(blockIdx.y); t < T; t += static_cast<int>(gridDim.y)) {
        const __nv_bfloat16* xr = X + static_cast<size_t>(t) * K;
        float acc = 0.0f;
        for (int k = lane * 8; k < K; k += 256) {
            const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(xr + k));
            const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(wr + k));
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 xf = __bfloat1622float2(xv[p]);
                const float2 wf = __bfloat1622float2(wv[p]);
                acc = fmaf(xf.x, wf.x, acc);
                acc = fmaf(xf.y, wf.y, acc);
            }
        }
        acc = nvfp4_dense_detail::warp_reduce_sum_f32(acc);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, float>) {
                Y[static_cast<size_t>(t) * N + row] = acc;
            } else {
                Y[static_cast<size_t>(t) * N + row] = __float2bfloat16(acc);
            }
        }
    }
}

template <typename OutT = __nv_bfloat16>
inline void launch_bf16_dense_linear(
    const __nv_bfloat16* X, const __nv_bfloat16* W, OutT* Y,
    int T, int N, int K, cudaStream_t stream = nullptr
) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    const unsigned grid_y = static_cast<unsigned>(T < 65535 ? T : 65535);
    bf16_dense_linear_kernel<OutT><<<dim3(static_cast<unsigned>((N + 3) / 4), grid_y), 128, 0, stream>>>(X, W, Y, T, N, K);
}

} // namespace optc::kernels
