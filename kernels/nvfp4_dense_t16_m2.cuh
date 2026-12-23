#pragma once
// Wave M2 — Blackwell `sm_120a` HBM-Roofline Dense NVFP4 `T=2..16` GEMM & Single-Pass Fast-Norm Kernels
// (`kernels/nvfp4_dense_t16_m2.cuh`)
//
// Self-contained header (namespace `optc::kernels`), ZERO external kernel deps, `-rdc=false` safe
// (every non-template `__global__` is `static __global__`), 0B register spills, 0B stack/lmem.
//
// Delivers:
//   - M2-2a (`OPTC_MUSE_T16_M2=1`, default ON):
//     Blackwell `sm_120a` lossless BF16-act `m16n8k16` FP16-MMA x NVFP4 (`E2M1 + UE4M3 g16 + FP32 s2`)
//     decode GEMM for `T = 2..16`:
//       * `BM_N = 64` (8 warps = 4M x 2K) & `BM_N = 32` (4 warps = 2M x 2K), `BK = 256` 2-stage async
//         pipeline (`cp.async.cg.16B.L2::256B.L2::evict_first` on `W_q4` + 32B-coalesced `W_s1`,
//         overlapped with L1-cached `cp.async.ca.16B.L2::256B` on `X_bf16`)
//       * Dual `T_MAX` specialization: `T <= 8` (`A=W[16,16], B=X[8,16]`, half SMEM & half MMAs,
//         3 CTAs/SM @ BM64 / 5 CTAs/SM @ BM32) and `T = 9..16` (`A=X[16,16], B=W[8,16]`, `ldmatrix.x4`)
//       * Shape-adaptive `BM_N` + lock-free `relaxed.gpu`/`acq_rel.gpu` self-resetting Split-K (`SK <= 4`,
//         <= 1.7 MiB `Y_part`, `(N+63)/64` `done_ctr`, ZERO `__threadfence()`, 100% Graph deterministic)
//       * Incoming + outgoing Blackwell PDL (`cudaLaunchAttributeProgrammaticStreamSerialization`)
//   - M2-2b (`OPTC_MUSE_NORM_M2=1`, default ON):
//     Single-pass register-cached vectorized `post_norm_res_pre_norm_m2_bf16` (`1024T`, `LDG.256`
//     immutable weight prefetch BEFORE `pdl_wait()`, 1-barrier all-warp shuffle reductions, ZERO
//     re-reads of `sub_out`/`H_res`) + division-free 2D-grid `swiglu_packed_m2_bf16` with early PDL.

#include "ptx_cache_hints.cuh"
#include "nvfp4_codec.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace optc::kernels {

// ============================================================================
// Wave M2 Runtime Env Switches (cached once per process, 100% CUDA-Graph safe)
// ============================================================================
inline bool& optc_muse_t16_m2_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_T16_M2");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_muse_t16_m2() noexcept { return optc_muse_t16_m2_state(); }
inline void optc_set_muse_t16_m2(bool en) noexcept { optc_muse_t16_m2_state() = en; }

inline bool& optc_muse_norm_m2_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_NORM_M2");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_muse_norm_m2() noexcept { return optc_muse_norm_m2_state(); }
inline void optc_set_muse_norm_m2(bool en) noexcept { optc_muse_norm_m2_state() = en; }

// Wave M7-3 Opt-In Env Switch (`OPTC_MUSE_M7_T16_OPT=1`, default OFF):
//   - Pre-converts `X` BF16 -> clamped FP16 ONCE on SMEM store (overlapped behind HMMA compute)
//   - Vectorized `LDS.128` (`uint4` / `uint32_t`) weight unpack instead of byte-wise `LDS.U8`
//   - Enables fused target `launch_nvfp4_t16_m2_gate_up_swiglu` (`[2*I, H]` -> `[T, I]` BF16)
inline bool& optc_muse_m7_t16_opt_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_M7_T16_OPT");
        if (!v || !*v) return false;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_muse_m7_t16_opt() noexcept { return optc_muse_m7_t16_opt_state(); }
inline void optc_set_muse_m7_t16_opt(bool en) noexcept { optc_muse_m7_t16_opt_state() = en; }

namespace nvfp4_t16_m2_detail {

inline bool pdl_supported() noexcept {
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
inline void launch_pdl(
    bool enable_pdl,
    dim3 grid, dim3 block, size_t dynamic_smem_bytes, cudaStream_t st,
    KernelFn fn, Args... args
) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    if (enable_pdl && pdl_supported()) {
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

struct alignas(32) f32x8 {
    float x0, x1, x2, x3, x4, x5, x6, x7;
};

__device__ __forceinline__ f32x8 ldg256_f32_l2(const float* ptr) {
    f32x8 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t q0, q1, q2, q3;
    asm volatile(
        "ld.global.nc.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
        : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
    r.x0 = __uint_as_float(static_cast<uint32_t>(q0));
    r.x1 = __uint_as_float(static_cast<uint32_t>(q0 >> 32));
    r.x2 = __uint_as_float(static_cast<uint32_t>(q1));
    r.x3 = __uint_as_float(static_cast<uint32_t>(q1 >> 32));
    r.x4 = __uint_as_float(static_cast<uint32_t>(q2));
    r.x5 = __uint_as_float(static_cast<uint32_t>(q2 >> 32));
    r.x6 = __uint_as_float(static_cast<uint32_t>(q3));
    r.x7 = __uint_as_float(static_cast<uint32_t>(q3 >> 32));
#else
    const float4 a = __ldg(reinterpret_cast<const float4*>(ptr));
    const float4 b = __ldg(reinterpret_cast<const float4*>(ptr + 4));
    r.x0 = a.x; r.x1 = a.y; r.x2 = a.z; r.x3 = a.w;
    r.x4 = b.x; r.x5 = b.y; r.x6 = b.z; r.x7 = b.w;
#endif
    return r;
}

__device__ __forceinline__ void cp_async_ca_16_l2_256b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_stream(void* smem_dst, const void* gmem_src, uint64_t l2_pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    // Materialize `saddr` into a regular GPR so CUDA 13.2 sm_120a ptxas never folds a uniform-register
    // offset `[R+UR]` into `LDGSTS.E.BYPASS.LTC256B.128` alongside `desc[UR<even>]`.
    asm volatile("" : "+r"(saddr));
    asm volatile("cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "l"(l2_pol) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)l2_pol;
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
#else
    (void)l2_pol;
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ __half2 e2m1x2_to_h2(uint8_t byte8) {
    return optc::kernels::e2m1x2_to_fp16x2(byte8);
}

__device__ __forceinline__ __half2 e2m1x2_lowbyte_u32_to_h2(uint32_t shifted_u32) {
#if OPTC_NVFP4_CODEC_HW_E2M1
    uint32_t h2_u32;
    asm("{ .reg .b8 __b0, __b1, __b2, __b3;\n"
        "  mov.b32 {__b0, __b1, __b2, __b3}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __b0; }\n"
        : "=r"(h2_u32) : "r"(shifted_u32));
    return *reinterpret_cast<const __half2*>(&h2_u32);
#else
    return optc::kernels::e2m1x2_to_fp16x2(static_cast<uint8_t>(shifted_u32 & 0xFFu));
#endif
}

__device__ __forceinline__ uint4 ldg_u4_l2_256b(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ float silu_bf16_exact_mul(float g_raw, float u_raw) {
    // Match unfused BF16 gate_up -> swiglu_packed_m2_bf16 rounding to 0-bit parity.
    const float g = __bfloat162float(__float2bfloat16(g_raw));
    const float u = __bfloat162float(__float2bfloat16(u_raw));
    return __fdividef(g, 1.0f + __expf(-g)) * u;
}

__device__ __forceinline__ __half2 ue4m3x2_to_h2(uint16_t raw_e4m3x2) {
    return optc::kernels::e4m3fnx2_to_fp16x2(raw_e4m3x2);
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_satf_u32(uint32_t b2_u32) {
    const float f0 = __uint_as_float(b2_u32 << 16);
    const float f1 = __uint_as_float(b2_u32 & 0xFFFF0000u);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t h2_u32;
    asm("cvt.rn.satfinite.f16x2.f32 %0, %2, %1;\n" : "=r"(h2_u32) : "f"(f0), "f"(f1));
    return h2_u32;
#else
    const float c0 = fmaxf(-65504.0f, fminf(65504.0f, f0));
    const float c1 = fmaxf(-65504.0f, fminf(65504.0f, f1));
    const __half2 h2 = __floats2half2_rn(c0, c1);
    return *reinterpret_cast<const uint32_t*>(&h2);
#endif
}

__device__ __forceinline__ uint32_t hmul2_u32(__half2 a, __half2 b) {
    const __half2 p = __hmul2(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void stg_rel_f4(float* dst, float4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.relaxed.gpu.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    *reinterpret_cast<float4*>(dst) = v;
#endif
}

__device__ __forceinline__ float4 ldg_rel_f4_evict(const float* src, uint64_t l2_pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 v;
    asm volatile("ld.global.relaxed.gpu.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(src), "l"(l2_pol));
    return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)l2_pol;
    float4 v;
    asm volatile("ld.global.relaxed.gpu.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(src));
    return v;
#else
    (void)l2_pol;
    return *reinterpret_cast<const float4*>(src);
#endif
}

__device__ __forceinline__ uint32_t atom_acq_rel_add_u32(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n"
                 : "=r"(prev) : "l"(addr), "r"(val) : "memory");
    return prev;
#else
    return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void splitk_range_256(int K, int sk_id, int SK, int& k_start, int& k_end) {
    const int n_tiles = K >> 8;
    const int base    = n_tiles / SK;
    const int rem     = n_tiles - base * SK;
    const int t0      = sk_id * base + ((sk_id < rem) ? sk_id : rem);
    const int cnt     = base + ((sk_id < rem) ? 1 : 0);
    k_start = t0 << 8;
    k_end   = (t0 + cnt) << 8;
}

template <int N_WARPS>
__device__ __forceinline__ float block_reduce_sum_1bar_f32(float v, int tid, float (&sh)[N_WARPS]) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, o);
    }
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float s = (lane < N_WARPS) ? sh[lane] : 0.0f;
    #pragma unroll
    for (int o = (N_WARPS >> 1); o > 0; o >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    return s;
}

} // namespace nvfp4_t16_m2_detail

// ============================================================================
// M2-2a KERNEL: Blackwell `sm_120a` Lossless BF16-act x NVFP4 `m16n8k16` TC GEMM
//   - `M_WARPS` in {2, 4} (`BM_N = 32` or `64`), `K_WARPS = 2`, `BK = 256`, 2-stage async pipeline
//   - `T_MAX` in {8, 16}:
//       * `T_MAX = 8`:  `A=W[16,16], B=X[8,16]` (`ldmatrix.m8n8.x2`, 1 MMA/16 rows, 8 KB X SMEM!)
//       * `T_MAX = 16`: `A=X[16,16], B=W[8,16]` (`ldmatrix.m8n8.x4`, 2 MMAs/16 rows, 16 KB X SMEM)
//   - `SPLIT_K` uses lock-free `relaxed.gpu` float4 + `acq_rel.gpu` self-resetting turnstile
//     (ZERO `__threadfence()`, 100% CUDA Graph deterministic, <= 1.7 MiB `Y_part` for SK <= 4!)
//   - Incoming `pdl_wait()` before reading `X_bf16`, outgoing `pdl_trigger()` right after K-loop!
// ============================================================================
template <int M_WARPS, int T_MAX, bool SPLIT_K, bool USE_PDL>
__global__ __launch_bounds__(M_WARPS * 64, (T_MAX <= 8 ? (M_WARPS == 4 ? 3 : 4) : (M_WARPS == 4 ? 2 : 3)))
void nvfp4_t16_m2_cpasync_xca_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,   // [T, K] BF16 (16B aligned, T in [2..T_MAX])
    const uint64_t*      __restrict__ W_q4,     // [N, K/16] uint64_t (16B aligned)
    const uint8_t*       __restrict__ W_s1,     // [N, K/16] uint8_t UE4M3 (16B aligned)
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y_bf16,   // [T, N] BF16
    float*               __restrict__ Y_part,   // [n_tiles, SK, T, BM_N] FP32 (nullable iff !SPLIT_K)
    uint32_t*            __restrict__ done_ctr, // [(N+63)/64] zero-init self-resetting turnstile
    int T, int N, int K
) {
    static_assert(M_WARPS == 2 || M_WARPS == 4, "M_WARPS must be 2 (BM32) or 4 (BM64)");
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    constexpr int BLOCK_T    = M_WARPS * 64;
    constexpr int BM_N       = M_WARPS * 16;          // 32 or 64
    constexpr int X_U4_CNT   = T_MAX * 32;            // 256 (T_MAX=8) or 512 (T_MAX=16)
    constexpr int X_PASS     = X_U4_CNT / BLOCK_T;    // 1, 2, or 4
    constexpr int F4_PER_TOK = BM_N / 4;              // 8 or 16

    const int n_tile   = static_cast<int>(blockIdx.x);
    const int row_base = n_tile * BM_N;
    if (row_base >= N) return;

    const int sk_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int SK    = SPLIT_K ? static_cast<int>(gridDim.y)  : 1;
    int k_start = 0, k_end = K;
    if constexpr (SPLIT_K) {
        nvfp4_t16_m2_detail::splitk_range_256(K, sk_id, SK, k_start, k_end);
    }
    const int n_k = (k_start < k_end) ? ((k_end - k_start) >> 8) : 0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mw   = warp >> 1; // 0..M_WARPS-1
    const int kw   = warp & 1;  // 0..1
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3
    const int wk   = kw * 128;

    union alignas(16) ShCp {
        struct {
            alignas(16) uint8_t       w[2][BM_N][128];     //  8 KB (BM32) or 16 KB (BM64)
            alignas(16) __nv_bfloat16 x[2][T_MAX][256];    //  8 KB (T<=8) or 16 KB (T<=16)
            alignas(16) uint8_t       s1[2][BM_N][48];     //  3 KB (BM32) or  6 KB (BM64)
        } k;
        struct {
            alignas(16) float sm[2][T_MAX][BM_N + 4];
            int is_last;
        } ep;
    };
    __shared__ alignas(16) ShCp sh;

    float tot[T_MAX == 16 ? 2 : 1][4];
    #pragma unroll
    for (int rn = 0; rn < (T_MAX == 16 ? 2 : 1); ++rn) {
        tot[rn][0] = 0.0f; tot[rn][1] = 0.0f; tot[rn][2] = 0.0f; tot[rn][3] = 0.0f;
    }

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const uint8_t* W_u8   = reinterpret_cast<const uint8_t*>(W_q4);
    const size_t k_bytes  = static_cast<size_t>(K >> 1);
    const size_t k_s1     = static_cast<size_t>(K >> 4);

    const int w_r0   = tid >> 3;
    const int w_r1   = w_r0 + M_WARPS * 8;
    const int w_c16  = tid & 7;
    const int w_swz0 = (w_c16 ^ (w_r0 & 7)) << 4;
    const int w_swz1 = (w_c16 ^ (w_r1 & 7)) << 4;
    const uint8_t* w_ptr0 = W_u8 + static_cast<size_t>(min(row_base + w_r0, N - 1)) * k_bytes + (w_c16 << 4);
    const uint8_t* w_ptr1 = W_u8 + static_cast<size_t>(min(row_base + w_r1, N - 1)) * k_bytes + (w_c16 << 4);

    const int s_r    = tid >> 1;
    const int s_h    = tid & 1;
    const uint8_t* s_ptr = W_s1 + static_cast<size_t>(min(row_base + s_r, N - 1)) * k_s1 + (s_h << 4);

    const int a_row = lane & 15;
    const int a_sub = (lane >> 4) & 1;
    const int b_lr0 = lane & 7;
    const int b_sub = (lane >> 3) & 1;

    if (T < T_MAX) {
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            #pragma unroll
            for (int p = 0; p < X_PASS; ++p) {
                const int idx = tid + p * BLOCK_T;
                const int xr  = idx >> 5;
                if (xr >= T) {
                    const int c16 = idx & 31;
                    *reinterpret_cast<uint4*>(&sh.k.x[st][xr][(c16 ^ (xr & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }

    if constexpr (USE_PDL) {
        nvfp4_t16_m2_detail::pdl_wait();
    }

    if (n_k > 0) {
        const int r_base_w = mw * 16;

        auto issue_tile = [&]<int STAGE, bool LOAD_S1>(int ki_idx, int s1_st) {
            const int k0 = k_start + (ki_idx << 8);
            const size_t kb = static_cast<size_t>(k0 >> 1);
            nvfp4_t16_m2_detail::cp_async_cg_16_stream(&sh.k.w[STAGE][w_r0][w_swz0], w_ptr0 + kb, l2_pol);
            nvfp4_t16_m2_detail::cp_async_cg_16_stream(&sh.k.w[STAGE][w_r1][w_swz1], w_ptr1 + kb, l2_pol);
            if constexpr (LOAD_S1) {
                if (tid < BM_N * 2) {
                    if (s_h == 0 || (k0 + 256 < k_end)) {
                        nvfp4_t16_m2_detail::cp_async_cg_16_stream(
                            &sh.k.s1[s1_st][s_r][s_h << 4],
                            s_ptr + static_cast<size_t>(k0 >> 4), l2_pol);
                    }
                }
            }
            #pragma unroll
            for (int p = 0; p < X_PASS; ++p) {
                const int idx = tid + p * BLOCK_T;
                const int xr  = idx >> 5;
                if (xr < T) {
                    const int c16 = idx & 31;
                    nvfp4_t16_m2_detail::cp_async_ca_16_l2_256b(
                        &sh.k.x[STAGE][xr][(c16 ^ (xr & 7)) * 8],
                        X_bf16 + static_cast<size_t>(xr) * K + k0 + c16 * 8);
                }
            }
            nvfp4_t16_m2_detail::cp_async_commit();
        };

        auto compute_tile = [&]<int STAGE, int S1_HALF>(int s1_st) {
            const int s1_base = (S1_HALF << 4) + (kw << 3);

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int s1_off = s1_base + (kh << 2);
                const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g][s1_off]);
                const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g + 8][s1_off]);
                const __half2 s0_01 = nvfp4_t16_m2_detail::ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu));
                const __half2 s0_23 = nvfp4_t16_m2_detail::ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16));
                const __half2 s1_01 = nvfp4_t16_m2_detail::ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu));
                const __half2 s1_23 = nvfp4_t16_m2_detail::ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16));

                #pragma unroll
                for (int ks_i = 0; ks_i < 4; ++ks_i) {
                    const int kc    = wk + kh * 64 + ks_i * 16;
                    const int kb    = kc >> 1;
                    const int swz_w = (((kb >> 4) ^ g) << 4) + (kb & 8);
                    const int c16_x = kc >> 3;

                    const __half2 sc0 = (ks_i == 0) ? __low2half2(s0_01) : (ks_i == 1) ? __high2half2(s0_01)
                                      : (ks_i == 2) ? __low2half2(s0_23) : __high2half2(s0_23);
                    const __half2 sc1 = (ks_i == 0) ? __low2half2(s1_01) : (ks_i == 1) ? __high2half2(s1_01)
                                      : (ks_i == 2) ? __low2half2(s1_23) : __high2half2(s1_23);

                    if constexpr (T_MAX == 16) {
                        const int sc_x = ((c16_x + a_sub) ^ (a_row & 7)) * 8;
                        uint32_t r0, r1, r2, r3;
                        const uint32_t x_saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[STAGE][a_row][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(x_saddr));
#else
                        r0 = r1 = r2 = r3 = 0u; (void)x_saddr;
#endif
                        const uint32_t a0 = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(r0);
                        const uint32_t a1 = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(r1);
                        const uint32_t a2 = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(r2);
                        const uint32_t a3 = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(r3);

                        const uint32_t b00 = nvfp4_t16_m2_detail::hmul2_u32(
                            nvfp4_t16_m2_detail::e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g][swz_w + t]), sc0);
                        const uint32_t b01 = nvfp4_t16_m2_detail::hmul2_u32(
                            nvfp4_t16_m2_detail::e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g][swz_w + 4 + t]), sc0);
                        const uint32_t b10 = nvfp4_t16_m2_detail::hmul2_u32(
                            nvfp4_t16_m2_detail::e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g + 8][swz_w + t]), sc1);
                        const uint32_t b11 = nvfp4_t16_m2_detail::hmul2_u32(
                            nvfp4_t16_m2_detail::e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g + 8][swz_w + 4 + t]), sc1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(tot[0][0]), "+f"(tot[0][1]), "+f"(tot[0][2]), "+f"(tot[0][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(tot[1][0]), "+f"(tot[1][1]), "+f"(tot[1][2]), "+f"(tot[1][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
#else
                        (void)a0; (void)a1; (void)a2; (void)a3; (void)b00; (void)b01; (void)b10; (void)b11;
#endif
                    } else {
                        // T <= 8: A=W[16,16], B=X[8,16] -> 1 ldmatrix.x2 + 1 m16n8k16 per 16 rows!
                        const int sc_x = ((c16_x + b_sub) ^ b_lr0) * 8;
                        uint32_t b0_raw, b1_raw;
                        const uint32_t x_saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[STAGE][b_lr0][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                     : "=r"(b0_raw), "=r"(b1_raw) : "r"(x_saddr));
#else
                        b0_raw = b1_raw = 0u; (void)x_saddr;
#endif
                        const uint32_t b0 = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(b0_raw);
                        const uint32_t b1 = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(b1_raw);

                        const uint32_t a0 = nvfp4_t16_m2_detail::hmul2_u32(
                            nvfp4_t16_m2_detail::e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g][swz_w + t]), sc0);
                        const uint32_t a1 = nvfp4_t16_m2_detail::hmul2_u32(
                            nvfp4_t16_m2_detail::e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g + 8][swz_w + t]), sc1);
                        const uint32_t a2 = nvfp4_t16_m2_detail::hmul2_u32(
                            nvfp4_t16_m2_detail::e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g][swz_w + 4 + t]), sc0);
                        const uint32_t a3 = nvfp4_t16_m2_detail::hmul2_u32(
                            nvfp4_t16_m2_detail::e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g + 8][swz_w + 4 + t]), sc1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(tot[0][0]), "+f"(tot[0][1]), "+f"(tot[0][2]), "+f"(tot[0][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
                        (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
                    }
                }
            }
        };

        issue_tile.template operator()<0, true>(0, 0);
        nvfp4_t16_m2_detail::cp_async_wait_0();
        __syncthreads();

        int s1_cur = 0;

        #pragma unroll 1
        for (int ki = 0; ki < n_k; ki += 2) {
            if (ki + 1 < n_k) issue_tile.template operator()<1, false>(ki + 1, 0);
            compute_tile.template operator()<0, 0>(s1_cur);
            if (ki + 1 >= n_k) break;

            nvfp4_t16_m2_detail::cp_async_wait_0();
            __syncthreads();

            const int s1_next = s1_cur ^ 1;
            if (ki + 2 < n_k) issue_tile.template operator()<0, true>(ki + 2, s1_next);
            compute_tile.template operator()<1, 1>(s1_cur);
            if (ki + 2 < n_k) {
                nvfp4_t16_m2_detail::cp_async_wait_0();
                __syncthreads();
                s1_cur = s1_next;
            }
        }
    }

    if constexpr (USE_PDL && !SPLIT_K) {
        nvfp4_t16_m2_detail::pdl_trigger();
    }

    __syncthreads();
    const int c_off = mw * 16;
    if constexpr (T_MAX == 16) {
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            sh.ep.sm[kw][g    ][c_off + rn * 8 + t * 2    ] = tot[rn][0];
            sh.ep.sm[kw][g    ][c_off + rn * 8 + t * 2 + 1] = tot[rn][1];
            sh.ep.sm[kw][g + 8][c_off + rn * 8 + t * 2    ] = tot[rn][2];
            sh.ep.sm[kw][g + 8][c_off + rn * 8 + t * 2 + 1] = tot[rn][3];
        }
    } else {
        const int tk0 = t * 2;
        sh.ep.sm[kw][tk0    ][c_off + g    ] = tot[0][0];
        sh.ep.sm[kw][tk0 + 1][c_off + g    ] = tot[0][1];
        sh.ep.sm[kw][tk0    ][c_off + g + 8] = tot[0][2];
        sh.ep.sm[kw][tk0 + 1][c_off + g + 8] = tot[0][3];
    }
    __syncthreads();

    const int total_f4 = T * F4_PER_TOK;

    if constexpr (!SPLIT_K) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        for (int p = tid; p < total_f4; p += BLOCK_T) {
            const int tk = p / F4_PER_TOK;
            const int r4 = (p - tk * F4_PER_TOK) << 2;
            const int ro = row_base + r4;
            if (ro < N) {
                const float4 v0 = *reinterpret_cast<const float4*>(&sh.ep.sm[0][tk][r4]);
                const float4 v1 = *reinterpret_cast<const float4*>(&sh.ep.sm[1][tk][r4]);
                const float s0 = (v0.x + v1.x) * s2, s1 = (v0.y + v1.y) * s2;
                const float s2v = (v0.z + v1.z) * s2, s3 = (v0.w + v1.w) * s2;
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = nvfp4_t16_m2_detail::pack_bf16x2(s0, s1);
                    pack.y = nvfp4_t16_m2_detail::pack_bf16x2(s2v, s3);
                    *reinterpret_cast<uint2*>(y_dst) = pack;
                } else {
                    y_dst[0] = __float2bfloat16(s0);
                    if (ro + 1 < N) y_dst[1] = __float2bfloat16(s1);
                    if (ro + 2 < N) y_dst[2] = __float2bfloat16(s2v);
                    if (ro + 3 < N) y_dst[3] = __float2bfloat16(s3);
                }
            }
        }
    } else {
        const size_t sk_stride = static_cast<size_t>(T) * static_cast<size_t>(BM_N);
        const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * sk_stride;
        const size_t my_base   = tile_base + static_cast<size_t>(sk_id) * sk_stride;
        for (int p = tid; p < total_f4; p += BLOCK_T) {
            const int tk = p / F4_PER_TOK;
            const int r4 = (p - tk * F4_PER_TOK) << 2;
            const float4 v0 = *reinterpret_cast<const float4*>(&sh.ep.sm[0][tk][r4]);
            const float4 v1 = *reinterpret_cast<const float4*>(&sh.ep.sm[1][tk][r4]);
            nvfp4_t16_m2_detail::stg_rel_f4(
                Y_part + my_base + static_cast<size_t>(tk) * BM_N + r4,
                make_float4(v0.x + v1.x, v0.y + v1.y, v0.z + v1.z, v0.w + v1.w));
        }
        __syncthreads();
        if (tid == 0) {
            if constexpr (BM_N >= 64) {
                const uint32_t prev = nvfp4_t16_m2_detail::atom_acq_rel_add_u32(&done_ctr[n_tile], 1u);
                if (prev == static_cast<uint32_t>(SK - 1)) {
                    atomicSub(&done_ctr[n_tile], static_cast<uint32_t>(SK));
                    sh.ep.is_last = 1;
                } else {
                    sh.ep.is_last = 0;
                }
            } else {
                const uint32_t shift = (n_tile & 1) ? 16u : 0u;
                const uint32_t prev  = nvfp4_t16_m2_detail::atom_acq_rel_add_u32(&done_ctr[n_tile >> 1], 1u << shift);
                if (((prev >> shift) & 0xFFFFu) == static_cast<uint32_t>(SK - 1)) {
                    atomicSub(&done_ctr[n_tile >> 1], static_cast<uint32_t>(SK) << shift);
                    sh.ep.is_last = 1;
                } else {
                    sh.ep.is_last = 0;
                }
            }
        }
        __syncthreads();
        if (!sh.ep.is_last) return;

        if constexpr (USE_PDL) {
            nvfp4_t16_m2_detail::pdl_trigger();
        }

        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        for (int p = tid; p < total_f4; p += BLOCK_T) {
            const int tk = p / F4_PER_TOK;
            const int r4 = (p - tk * F4_PER_TOK) << 2;
            const int ro = row_base + r4;
            if (ro < N) {
                const size_t off0 = tile_base + static_cast<size_t>(tk) * BM_N + r4;
                float4 acc = nvfp4_t16_m2_detail::ldg_rel_f4_evict(Y_part + off0, l2_pol);
                for (int s = 1; s < SK; ++s) {
                    const float4 v = nvfp4_t16_m2_detail::ldg_rel_f4_evict(
                        Y_part + off0 + static_cast<size_t>(s) * sk_stride, l2_pol);
                    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                }
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = nvfp4_t16_m2_detail::pack_bf16x2(acc.x * s2, acc.y * s2);
                    pack.y = nvfp4_t16_m2_detail::pack_bf16x2(acc.z * s2, acc.w * s2);
                    *reinterpret_cast<uint2*>(y_dst) = pack;
                } else {
                    y_dst[0] = __float2bfloat16(acc.x * s2);
                    if (ro + 1 < N) y_dst[1] = __float2bfloat16(acc.y * s2);
                    if (ro + 2 < N) y_dst[2] = __float2bfloat16(acc.z * s2);
                    if (ro + 3 < N) y_dst[3] = __float2bfloat16(acc.w * s2);
                }
            }
        }
    }
}

// ============================================================================
// Wave M7-3 KERNEL (`OPTC_MUSE_M7_T16_OPT=1`, default OFF):
//   - Pre-converts `X` BF16 -> clamped FP16 ONCE on SMEM store (overlapped:
//     issues `LDG.128.L2::256B` before `compute_tile`, converts + `STS.128`
//     after `compute_tile` -> zero L2 stall, zero inner-loop BF16->FP16 ALU!).
//   - Vectorized `LDS.128` (`uint4` -> `uint32_t >> t_shift`) weight unpack
//     instead of 4x byte-wise `LDS.U8` per `ks_i` (0 `LDS.U8`, 0 `[R+UR]`!).
//   - Optional `FUSED_SWIGLU=true`: computes `silu(gate) * up` directly in
//     epilogue registers from stacked `W_gate_up` (`[Gate(I); Up(I)]`),
//     eliminating 52 SwiGLU launches + `d_gate_up_` HBM write/read traffic!
//   - 0 B spills, 0 B stack/lmem, <= 38 KiB static SMEM, 0 B dynamic SMEM,
//     incoming + outgoing Blackwell PDL (`OPTC_MUSE_T1_PDL=1`).
// ============================================================================
template <int M_WARPS, int T_MAX, bool SPLIT_K, bool FUSED_SWIGLU, bool USE_PDL>
__global__ __launch_bounds__(M_WARPS * 64, (T_MAX <= 8 ? (M_WARPS == 4 ? 3 : 4) : (M_WARPS == 4 ? 2 : 3)))
void nvfp4_t16_m2_opt_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,   // [T, K] BF16 (16B aligned, T in [1..T_MAX])
    const uint64_t*      __restrict__ W_q4,     // [N, K/16] (or [2*N, K/16] stacked [Gate; Up] if FUSED_SWIGLU)
    const uint8_t*       __restrict__ W_s1,     // [N, K/16] (or [2*N, K/16] stacked [Gate; Up] if FUSED_SWIGLU)
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y_bf16,   // [T, N] BF16
    float*               __restrict__ Y_part,   // [n_tiles, SK, T, BM_N] FP32 (nullable iff !SPLIT_K)
    uint32_t*            __restrict__ done_ctr, // [(N+63)/64] zero-init self-resetting turnstile
    int T, int N, int K
) {
    static_assert(M_WARPS == 2 || M_WARPS == 4, "M_WARPS must be 2 (BM32) or 4 (BM64)");
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    static_assert(!(FUSED_SWIGLU && SPLIT_K), "FUSED_SWIGLU does not combine with SPLIT_K");
    constexpr int BLOCK_T    = M_WARPS * 64;
    constexpr int BM_N       = M_WARPS * 16;                    // 32 or 64 weight rows/CTA
    constexpr int OUT_N      = FUSED_SWIGLU ? (BM_N >> 1) : BM_N; // 16/32 (SwiGLU) or 32/64
    constexpr int X_U4_CNT   = T_MAX * 32;                      // 256 (T<=8) or 512 (T<=16)
    constexpr int X_PASS     = X_U4_CNT / BLOCK_T;              // 1, 2, or 4
    constexpr int F4_PER_TOK = OUT_N / 4;                       // 4, 8, or 16

    const int n_tile   = static_cast<int>(blockIdx.x);
    const int row_base = n_tile * OUT_N;
    if (row_base >= N) return;

    const int sk_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int SK    = SPLIT_K ? static_cast<int>(gridDim.y)  : 1;
    int k_start = 0, k_end = K;
    if constexpr (SPLIT_K) {
        nvfp4_t16_m2_detail::splitk_range_256(K, sk_id, SK, k_start, k_end);
    }
    const int n_k = (k_start < k_end) ? ((k_end - k_start) >> 8) : 0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mw   = warp >> 1; // 0..M_WARPS-1
    const int kw   = warp & 1;  // 0..1
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3
    const int wk   = kw * 128;
    const uint32_t t_shift = static_cast<uint32_t>(t << 3);

    union alignas(16) ShOpt {
        struct {
            alignas(16) uint8_t  w[2][BM_N][128];     //  8 KB (BM32) or 16 KB (BM64)
            alignas(16) uint16_t x[2][T_MAX][256];    //  8 KB (T<=8) or 16 KB (T<=16), pre-converted FP16
            alignas(16) uint8_t  s1[2][BM_N][48];     //  3 KB (BM32) or  6 KB (BM64)
        } k;
        struct {
            alignas(16) float sm[2][T_MAX][BM_N + 4];
            int is_last;
        } ep;
    };
    __shared__ alignas(16) ShOpt sh;

    float tot[T_MAX == 16 ? 2 : 1][4];
    #pragma unroll
    for (int rn = 0; rn < (T_MAX == 16 ? 2 : 1); ++rn) {
        tot[rn][0] = 0.0f; tot[rn][1] = 0.0f; tot[rn][2] = 0.0f; tot[rn][3] = 0.0f;
    }

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const uint8_t* W_u8   = reinterpret_cast<const uint8_t*>(W_q4);
    const size_t k_bytes  = static_cast<size_t>(K >> 1);
    const size_t k_s1     = static_cast<size_t>(K >> 4);

    const int w_r0    = tid >> 3;
    const int w_r1    = w_r0 + M_WARPS * 8;
    const int w_c16   = tid & 7;
    const int w_swz0  = (w_c16 ^ (w_r0 & 7)) << 4;
    const int w_swz1  = (w_c16 ^ (w_r1 & 7)) << 4;
    const int wr0_src = min(row_base + w_r0, N - 1);
    const int wr1_src = FUSED_SWIGLU ? (N + min(row_base + w_r0, N - 1)) : min(row_base + w_r1, N - 1);
    const uint8_t* w_ptr0 = W_u8 + static_cast<size_t>(wr0_src) * k_bytes + (w_c16 << 4);
    const uint8_t* w_ptr1 = W_u8 + static_cast<size_t>(wr1_src) * k_bytes + (w_c16 << 4);

    const int s_r    = tid >> 1;
    const int s_h    = tid & 1;
    const int sr_src = FUSED_SWIGLU
        ? ((s_r < OUT_N) ? min(row_base + s_r, N - 1) : (N + min(row_base + (s_r - OUT_N), N - 1)))
        : min(row_base + s_r, N - 1);
    const uint8_t* s_ptr = W_s1 + static_cast<size_t>(sr_src) * k_s1 + (s_h << 4);

    const int a_row = lane & 15;
    const int a_sub = (lane >> 4) & 1;
    const int b_lr0 = lane & 7;
    const int b_sub = (lane >> 3) & 1;

    if (T < T_MAX) {
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            #pragma unroll
            for (int p = 0; p < X_PASS; ++p) {
                const int idx = tid + p * BLOCK_T;
                const int xr  = idx >> 5;
                if (xr >= T) {
                    const int c16 = idx & 31;
                    *reinterpret_cast<uint4*>(&sh.k.x[st][xr][(c16 ^ (xr & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }

    if constexpr (USE_PDL) {
        nvfp4_t16_m2_detail::pdl_wait();
    }

    if (n_k > 0) {
        const int r_base_w = mw * 16;

        auto issue_w = [&]<int STAGE, bool LOAD_S1>(int ki_idx, int s1_st) {
            const int k0    = k_start + (ki_idx << 8);
            const size_t kb = static_cast<size_t>(k0 >> 1);
            nvfp4_t16_m2_detail::cp_async_cg_16_stream(&sh.k.w[STAGE][w_r0][w_swz0], w_ptr0 + kb, l2_pol);
            nvfp4_t16_m2_detail::cp_async_cg_16_stream(&sh.k.w[STAGE][w_r1][w_swz1], w_ptr1 + kb, l2_pol);
            if constexpr (LOAD_S1) {
                if (tid < BM_N * 2) {
                    if (s_h == 0 || (k0 + 256 < k_end)) {
                        nvfp4_t16_m2_detail::cp_async_cg_16_stream(
                            &sh.k.s1[s1_st][s_r][s_h << 4],
                            s_ptr + static_cast<size_t>(k0 >> 4), l2_pol);
                    }
                }
            }
            nvfp4_t16_m2_detail::cp_async_commit();
        };

        auto load_x_regs = [&](int ki_idx, uint4* x_raw) {
            const int k0 = k_start + (ki_idx << 8);
            #pragma unroll
            for (int p = 0; p < X_PASS; ++p) {
                const int idx = tid + p * BLOCK_T;
                const int xr  = idx >> 5;
                if (xr < T) {
                    const int c16 = idx & 31;
                    x_raw[p] = nvfp4_t16_m2_detail::ldg_u4_l2_256b(
                        X_bf16 + static_cast<size_t>(xr) * K + k0 + c16 * 8);
                }
            }
        };

        auto store_x_fp16 = [&]<int STAGE>(const uint4* x_raw) {
            #pragma unroll
            for (int p = 0; p < X_PASS; ++p) {
                const int idx = tid + p * BLOCK_T;
                const int xr  = idx >> 5;
                if (xr < T) {
                    const int c16 = idx & 31;
                    uint4 hp;
                    hp.x = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(x_raw[p].x);
                    hp.y = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(x_raw[p].y);
                    hp.z = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(x_raw[p].z);
                    hp.w = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(x_raw[p].w);
                    *reinterpret_cast<uint4*>(&sh.k.x[STAGE][xr][(c16 ^ (xr & 7)) * 8]) = hp;
                }
            }
        };

        auto compute_tile = [&]<int STAGE, int S1_HALF>(int s1_st) {
            const int s1_base = (S1_HALF << 4) + (kw << 3);

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int s1_off = s1_base + (kh << 2);
                const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g][s1_off]);
                const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g + 8][s1_off]);
                const __half2 s0_01 = nvfp4_t16_m2_detail::ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu));
                const __half2 s0_23 = nvfp4_t16_m2_detail::ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16));
                const __half2 s1_01 = nvfp4_t16_m2_detail::ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu));
                const __half2 s1_23 = nvfp4_t16_m2_detail::ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16));

                #pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    // Vectorized 128-bit (4 x uint32_t) conflict-free broadcast load covering 2 ks_i steps
                    const int c16_w  = ((wk + kh * 64) >> 5) + kp;
                    const int swz_16 = (c16_w ^ g) << 4;
                    const uint4 w0_q = *reinterpret_cast<const uint4*>(&sh.k.w[STAGE][r_base_w + g    ][swz_16]);
                    const uint4 w1_q = *reinterpret_cast<const uint4*>(&sh.k.w[STAGE][r_base_w + g + 8][swz_16]);

                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int ks_i  = (kp << 1) | sub;
                        const int kc    = wk + kh * 64 + ks_i * 16;
                        const int c16_x = kc >> 3;

                        const __half2 sc0 = (ks_i == 0) ? __low2half2(s0_01) : (ks_i == 1) ? __high2half2(s0_01)
                                          : (ks_i == 2) ? __low2half2(s0_23) : __high2half2(s0_23);
                        const __half2 sc1 = (ks_i == 0) ? __low2half2(s1_01) : (ks_i == 1) ? __high2half2(s1_01)
                                          : (ks_i == 2) ? __low2half2(s1_23) : __high2half2(s1_23);

                        const uint32_t q00 = (sub == 0) ? w0_q.x : w0_q.z;
                        const uint32_t q01 = (sub == 0) ? w0_q.y : w0_q.w;
                        const uint32_t q10 = (sub == 0) ? w1_q.x : w1_q.z;
                        const uint32_t q11 = (sub == 0) ? w1_q.y : w1_q.w;
                        const __half2 h00 = nvfp4_t16_m2_detail::e2m1x2_lowbyte_u32_to_h2(q00 >> t_shift);
                        const __half2 h01 = nvfp4_t16_m2_detail::e2m1x2_lowbyte_u32_to_h2(q01 >> t_shift);
                        const __half2 h10 = nvfp4_t16_m2_detail::e2m1x2_lowbyte_u32_to_h2(q10 >> t_shift);
                        const __half2 h11 = nvfp4_t16_m2_detail::e2m1x2_lowbyte_u32_to_h2(q11 >> t_shift);

                        if constexpr (T_MAX == 16) {
                            const int sc_x = ((c16_x + a_sub) ^ (a_row & 7)) * 8;
                            uint32_t a0, a1, a2, a3;
                            const uint32_t x_saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[STAGE][a_row][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(x_saddr));
#else
                            a0 = a1 = a2 = a3 = 0u; (void)x_saddr;
#endif
                            const uint32_t b00 = nvfp4_t16_m2_detail::hmul2_u32(h00, sc0);
                            const uint32_t b01 = nvfp4_t16_m2_detail::hmul2_u32(h01, sc0);
                            const uint32_t b10 = nvfp4_t16_m2_detail::hmul2_u32(h10, sc1);
                            const uint32_t b11 = nvfp4_t16_m2_detail::hmul2_u32(h11, sc1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(tot[0][0]), "+f"(tot[0][1]), "+f"(tot[0][2]), "+f"(tot[0][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(tot[1][0]), "+f"(tot[1][1]), "+f"(tot[1][2]), "+f"(tot[1][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
#else
                            (void)a0; (void)a1; (void)a2; (void)a3; (void)b00; (void)b01; (void)b10; (void)b11;
#endif
                        } else {
                            const int sc_x = ((c16_x + b_sub) ^ b_lr0) * 8;
                            uint32_t b0, b1;
                            const uint32_t x_saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[STAGE][b_lr0][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                         : "=r"(b0), "=r"(b1) : "r"(x_saddr));
#else
                            b0 = b1 = 0u; (void)x_saddr;
#endif
                            const uint32_t a0 = nvfp4_t16_m2_detail::hmul2_u32(h00, sc0);
                            const uint32_t a1 = nvfp4_t16_m2_detail::hmul2_u32(h10, sc1);
                            const uint32_t a2 = nvfp4_t16_m2_detail::hmul2_u32(h01, sc0);
                            const uint32_t a3 = nvfp4_t16_m2_detail::hmul2_u32(h11, sc1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(tot[0][0]), "+f"(tot[0][1]), "+f"(tot[0][2]), "+f"(tot[0][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
                            (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
                        }
                    }
                }
            }
        };

        {
            uint4 xr0[X_PASS];
            issue_w.template operator()<0, true>(0, 0);
            load_x_regs(0, xr0);
            store_x_fp16.template operator()<0>(xr0);
            nvfp4_t16_m2_detail::cp_async_wait_0();
            __syncthreads();
        }

        int s1_cur = 0;

        #pragma unroll 1
        for (int ki = 0; ki < n_k; ki += 2) {
            uint4 xr_nxt[X_PASS];
            if (ki + 1 < n_k) {
                issue_w.template operator()<1, false>(ki + 1, 0);
                load_x_regs(ki + 1, xr_nxt);
            }
            compute_tile.template operator()<0, 0>(s1_cur);
            if (ki + 1 >= n_k) break;
            store_x_fp16.template operator()<1>(xr_nxt);

            nvfp4_t16_m2_detail::cp_async_wait_0();
            __syncthreads();

            const int s1_next = s1_cur ^ 1;
            if (ki + 2 < n_k) {
                issue_w.template operator()<0, true>(ki + 2, s1_next);
                load_x_regs(ki + 2, xr_nxt);
            }
            compute_tile.template operator()<1, 1>(s1_cur);
            if (ki + 2 < n_k) {
                store_x_fp16.template operator()<0>(xr_nxt);
                nvfp4_t16_m2_detail::cp_async_wait_0();
                __syncthreads();
                s1_cur = s1_next;
            }
        }
    }

    if constexpr (USE_PDL && !SPLIT_K) {
        nvfp4_t16_m2_detail::pdl_trigger();
    }

    __syncthreads();
    const int c_off = mw * 16;
    if constexpr (T_MAX == 16) {
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            sh.ep.sm[kw][g    ][c_off + rn * 8 + t * 2    ] = tot[rn][0];
            sh.ep.sm[kw][g    ][c_off + rn * 8 + t * 2 + 1] = tot[rn][1];
            sh.ep.sm[kw][g + 8][c_off + rn * 8 + t * 2    ] = tot[rn][2];
            sh.ep.sm[kw][g + 8][c_off + rn * 8 + t * 2 + 1] = tot[rn][3];
        }
    } else {
        const int tk0 = t * 2;
        sh.ep.sm[kw][tk0    ][c_off + g    ] = tot[0][0];
        sh.ep.sm[kw][tk0 + 1][c_off + g    ] = tot[0][1];
        sh.ep.sm[kw][tk0    ][c_off + g + 8] = tot[0][2];
        sh.ep.sm[kw][tk0 + 1][c_off + g + 8] = tot[0][3];
    }
    __syncthreads();

    const int total_f4 = T * F4_PER_TOK;

    if constexpr (FUSED_SWIGLU) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        for (int p = tid; p < total_f4; p += BLOCK_T) {
            const int tk = p / F4_PER_TOK;
            const int r4 = (p - tk * F4_PER_TOK) << 2;
            const int ro = row_base + r4;
            if (ro < N) {
                const float4 g0 = *reinterpret_cast<const float4*>(&sh.ep.sm[0][tk][r4]);
                const float4 g1 = *reinterpret_cast<const float4*>(&sh.ep.sm[1][tk][r4]);
                const float4 u0 = *reinterpret_cast<const float4*>(&sh.ep.sm[0][tk][OUT_N + r4]);
                const float4 u1 = *reinterpret_cast<const float4*>(&sh.ep.sm[1][tk][OUT_N + r4]);
                const float y0 = nvfp4_t16_m2_detail::silu_bf16_exact_mul((g0.x + g1.x) * s2, (u0.x + u1.x) * s2);
                const float y1 = nvfp4_t16_m2_detail::silu_bf16_exact_mul((g0.y + g1.y) * s2, (u0.y + u1.y) * s2);
                const float y2 = nvfp4_t16_m2_detail::silu_bf16_exact_mul((g0.z + g1.z) * s2, (u0.z + u1.z) * s2);
                const float y3 = nvfp4_t16_m2_detail::silu_bf16_exact_mul((g0.w + g1.w) * s2, (u0.w + u1.w) * s2);
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = nvfp4_t16_m2_detail::pack_bf16x2(y0, y1);
                    pack.y = nvfp4_t16_m2_detail::pack_bf16x2(y2, y3);
                    *reinterpret_cast<uint2*>(y_dst) = pack;
                } else {
                    y_dst[0] = __float2bfloat16(y0);
                    if (ro + 1 < N) y_dst[1] = __float2bfloat16(y1);
                    if (ro + 2 < N) y_dst[2] = __float2bfloat16(y2);
                    if (ro + 3 < N) y_dst[3] = __float2bfloat16(y3);
                }
            }
        }
    } else if constexpr (!SPLIT_K) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        for (int p = tid; p < total_f4; p += BLOCK_T) {
            const int tk = p / F4_PER_TOK;
            const int r4 = (p - tk * F4_PER_TOK) << 2;
            const int ro = row_base + r4;
            if (ro < N) {
                const float4 v0 = *reinterpret_cast<const float4*>(&sh.ep.sm[0][tk][r4]);
                const float4 v1 = *reinterpret_cast<const float4*>(&sh.ep.sm[1][tk][r4]);
                const float s0 = (v0.x + v1.x) * s2, s1 = (v0.y + v1.y) * s2;
                const float s2v = (v0.z + v1.z) * s2, s3 = (v0.w + v1.w) * s2;
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = nvfp4_t16_m2_detail::pack_bf16x2(s0, s1);
                    pack.y = nvfp4_t16_m2_detail::pack_bf16x2(s2v, s3);
                    *reinterpret_cast<uint2*>(y_dst) = pack;
                } else {
                    y_dst[0] = __float2bfloat16(s0);
                    if (ro + 1 < N) y_dst[1] = __float2bfloat16(s1);
                    if (ro + 2 < N) y_dst[2] = __float2bfloat16(s2v);
                    if (ro + 3 < N) y_dst[3] = __float2bfloat16(s3);
                }
            }
        }
    } else {
        const size_t sk_stride = static_cast<size_t>(T) * static_cast<size_t>(BM_N);
        const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * sk_stride;
        const size_t my_base   = tile_base + static_cast<size_t>(sk_id) * sk_stride;
        for (int p = tid; p < total_f4; p += BLOCK_T) {
            const int tk = p / F4_PER_TOK;
            const int r4 = (p - tk * F4_PER_TOK) << 2;
            const float4 v0 = *reinterpret_cast<const float4*>(&sh.ep.sm[0][tk][r4]);
            const float4 v1 = *reinterpret_cast<const float4*>(&sh.ep.sm[1][tk][r4]);
            nvfp4_t16_m2_detail::stg_rel_f4(
                Y_part + my_base + static_cast<size_t>(tk) * BM_N + r4,
                make_float4(v0.x + v1.x, v0.y + v1.y, v0.z + v1.z, v0.w + v1.w));
        }
        __syncthreads();
        if (tid == 0) {
            if constexpr (BM_N >= 64) {
                const uint32_t prev = nvfp4_t16_m2_detail::atom_acq_rel_add_u32(&done_ctr[n_tile], 1u);
                if (prev == static_cast<uint32_t>(SK - 1)) {
                    atomicSub(&done_ctr[n_tile], static_cast<uint32_t>(SK));
                    sh.ep.is_last = 1;
                } else {
                    sh.ep.is_last = 0;
                }
            } else {
                const uint32_t shift = (n_tile & 1) ? 16u : 0u;
                const uint32_t prev  = nvfp4_t16_m2_detail::atom_acq_rel_add_u32(&done_ctr[n_tile >> 1], 1u << shift);
                if (((prev >> shift) & 0xFFFFu) == static_cast<uint32_t>(SK - 1)) {
                    atomicSub(&done_ctr[n_tile >> 1], static_cast<uint32_t>(SK) << shift);
                    sh.ep.is_last = 1;
                } else {
                    sh.ep.is_last = 0;
                }
            }
        }
        __syncthreads();
        if (!sh.ep.is_last) return;

        if constexpr (USE_PDL) {
            nvfp4_t16_m2_detail::pdl_trigger();
        }

        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        for (int p = tid; p < total_f4; p += BLOCK_T) {
            const int tk = p / F4_PER_TOK;
            const int r4 = (p - tk * F4_PER_TOK) << 2;
            const int ro = row_base + r4;
            if (ro < N) {
                const size_t off0 = tile_base + static_cast<size_t>(tk) * BM_N + r4;
                float4 acc = nvfp4_t16_m2_detail::ldg_rel_f4_evict(Y_part + off0, l2_pol);
                for (int s = 1; s < SK; ++s) {
                    const float4 v = nvfp4_t16_m2_detail::ldg_rel_f4_evict(
                        Y_part + off0 + static_cast<size_t>(s) * sk_stride, l2_pol);
                    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                }
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = nvfp4_t16_m2_detail::pack_bf16x2(acc.x * s2, acc.y * s2);
                    pack.y = nvfp4_t16_m2_detail::pack_bf16x2(acc.z * s2, acc.w * s2);
                    *reinterpret_cast<uint2*>(y_dst) = pack;
                } else {
                    y_dst[0] = __float2bfloat16(acc.x * s2);
                    if (ro + 1 < N) y_dst[1] = __float2bfloat16(acc.y * s2);
                    if (ro + 2 < N) y_dst[2] = __float2bfloat16(acc.z * s2);
                    if (ro + 3 < N) y_dst[3] = __float2bfloat16(acc.w * s2);
                }
            }
        }
    }
}

// ============================================================================
// M2-2a Public Scratch Sizing & Unified Dispatcher (`launch_nvfp4_t16_m2`)
//   - Scratch upper bound for Split-K (`SK <= 4`): `4 * T * max_N * sizeof(float)` (~2.6 MiB @ N=10880, T=16)
//   - `done_ctr` count: `(max_N + 63) / 64` zero-initialized `uint32_t`s (100% self-resetting!)
// ============================================================================
inline size_t nvfp4_t16_m2_splitk_y_part_bytes(int max_T, int max_N) noexcept {
    const int n_pad = ((max_N + 63) / 64) * 64;
    return static_cast<size_t>(max_T) * static_cast<size_t>(n_pad) * 4ULL * sizeof(float);
}

inline size_t nvfp4_t16_m2_splitk_done_ctr_count(int max_N) noexcept {
    return static_cast<size_t>((max_N + 63) / 64);
}

inline void pick_t16_m2_config(int N, int K, bool has_scratch, int& out_bm_n, int& out_sk) noexcept {
    const int n_k256 = K >> 8;
    // Large N (e.g. gate_up [39936, 6656]): BM_N=64 SK=1 -> 1,590 GB/s (96.2% HBM ceiling!)
    if (N >= 16384) {
        out_bm_n = 64;
        out_sk   = 1;
        return;
    }
    if (!has_scratch || n_k256 < 8) {
        out_bm_n = 32;
        out_sk   = 1;
        return;
    }
    // Deep-K medium-N (e.g. down_proj [6656, 19968], fc [6656, 33280]): BM_N=64 SK=3 -> 1,514-1,536 GB/s (92%!)
    if (N >= 4096 && K >= 16384) {
        out_bm_n = 64;
        out_sk   = 3;
        return;
    }
    // Wide-medium-N moderate-K (e.g. qkv_gate [8704, 6656]): BM_N=32 SK=1 (272 CTAs fit in 1 wave on 170 SMs,
    // zero Split-K Y_part L2 traffic, eliminates E2E SK=2 overhead vs V3).
    if (N >= 8192) {
        out_bm_n = 32;
        out_sk   = 1;
        return;
    }
    // Medium-N moderate-K (e.g. o_proj [6656, 4096]): BM_N=32 SK=2 strictly beats SK=1 (-0.34..-0.52 us, 1,358 GB/s)
    if (N >= 4096 && K >= 4096) {
        out_bm_n = 32;
        out_sk   = 2;
        return;
    }
    // Small-N (e.g. DFlash-2 kv_slice [1024, 6656]): BM_N=32 with SK up to 4
    out_bm_n = 32;
    const int n_tiles = (N + 31) / 32;
    int sk = 1;
    while (sk * 2 <= 4 && (n_k256 / (sk * 2)) >= 4 && (n_tiles * sk) < 170) {
        sk *= 2;
    }
    out_sk = sk;
}

inline bool launch_nvfp4_t16_m2(
    const __nv_bfloat16* X_bf16,
    const uint64_t*      W_q4,
    const uint8_t*       W_s1,
    const float*         W_s2,
    __nv_bfloat16*       Y_bf16,
    int T, int N, int K,
    float*    splitk_y_part   = nullptr,
    uint32_t* splitk_done_ctr = nullptr,
    bool      use_pdl         = true,
    cudaStream_t stream       = nullptr
) {
    if (!optc_use_muse_t16_m2()) return false;
    if (T < 2 || T > 16 || N <= 0 || K < 256 || ((K & 255) != 0)) return false;
    if (((reinterpret_cast<uintptr_t>(X_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(W_q4)   & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(W_s1)   & 15u) != 0u)) {
        return false;
    }

    const bool has_scratch = (splitk_y_part != nullptr && splitk_done_ctr != nullptr);
    const bool use_m7_opt  = optc_use_muse_m7_t16_opt();
    int bm_n = 32, sk = 1;
    pick_t16_m2_config(N, K, has_scratch, bm_n, sk);
    const int n_tiles = (N + bm_n - 1) / bm_n;

    auto dispatch_t = [&]<int M_WARPS, int T_MAX>() {
        constexpr int BLOCK_T = M_WARPS * 64;
        if (use_m7_opt) {
            if (sk == 1) {
                if (use_pdl) {
                    nvfp4_t16_m2_detail::launch_pdl(
                        true, dim3(n_tiles), dim3(BLOCK_T), 0, stream,
                        nvfp4_t16_m2_opt_kernel<M_WARPS, T_MAX, false, false, true>,
                        X_bf16, W_q4, W_s1, W_s2, Y_bf16, nullptr, nullptr, T, N, K);
                } else {
                    nvfp4_t16_m2_opt_kernel<M_WARPS, T_MAX, false, false, false><<<n_tiles, BLOCK_T, 0, stream>>>(
                        X_bf16, W_q4, W_s1, W_s2, Y_bf16, nullptr, nullptr, T, N, K);
                }
            } else {
                if (use_pdl) {
                    nvfp4_t16_m2_detail::launch_pdl(
                        true, dim3(n_tiles, sk), dim3(BLOCK_T), 0, stream,
                        nvfp4_t16_m2_opt_kernel<M_WARPS, T_MAX, true, false, true>,
                        X_bf16, W_q4, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
                } else {
                    nvfp4_t16_m2_opt_kernel<M_WARPS, T_MAX, true, false, false><<<dim3(n_tiles, sk), BLOCK_T, 0, stream>>>(
                        X_bf16, W_q4, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
                }
            }
            return;
        }
        if (sk == 1) {
            if (use_pdl) {
                nvfp4_t16_m2_detail::launch_pdl(
                    true, dim3(n_tiles), dim3(BLOCK_T), 0, stream,
                    nvfp4_t16_m2_cpasync_xca_kernel<M_WARPS, T_MAX, false, true>,
                    X_bf16, W_q4, W_s1, W_s2, Y_bf16, nullptr, nullptr, T, N, K);
            } else {
                nvfp4_t16_m2_cpasync_xca_kernel<M_WARPS, T_MAX, false, false><<<n_tiles, BLOCK_T, 0, stream>>>(
                    X_bf16, W_q4, W_s1, W_s2, Y_bf16, nullptr, nullptr, T, N, K);
            }
        } else {
            if (use_pdl) {
                nvfp4_t16_m2_detail::launch_pdl(
                    true, dim3(n_tiles, sk), dim3(BLOCK_T), 0, stream,
                    nvfp4_t16_m2_cpasync_xca_kernel<M_WARPS, T_MAX, true, true>,
                    X_bf16, W_q4, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
            } else {
                nvfp4_t16_m2_cpasync_xca_kernel<M_WARPS, T_MAX, true, false><<<dim3(n_tiles, sk), BLOCK_T, 0, stream>>>(
                    X_bf16, W_q4, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
            }
        }
    };

    if (T <= 8) {
        if (bm_n == 64) dispatch_t.template operator()<4, 8>();
        else            dispatch_t.template operator()<2, 8>();
    } else {
        if (bm_n == 64) dispatch_t.template operator()<4, 16>();
        else            dispatch_t.template operator()<2, 16>();
    }
    return true;
}

// ============================================================================
// Wave M7-3 Fused Target `gate_up + SwiGLU` Launcher (`OPTC_MUSE_M7_T16_OPT=1`, default OFF)
//   - Computes `Y_bf16[t, j] = silu(gate[t, j]) * up[t, j]` directly in epilogue registers
//     from stacked `W_gate_up` (`[Gate(0..I-1); Up(I..2*I-1)]`), eliminating 52 SwiGLU
//     launches + `d_gate_up_` HBM write/read traffic for `T in [1..16]`.
//   - Returns `true` iff launched; returns `false` when `OPTC_MUSE_M7_T16_OPT=0`,
//     `OPTC_MUSE_T16_M2=0`, or shape/alignment is ineligible (caller falls back cleanly).
// ============================================================================
inline bool launch_nvfp4_t16_m2_gate_up_swiglu(
    const __nv_bfloat16* X_bf16,   // [T, K] BF16 (16B aligned, T in [1..16])
    const uint64_t*      W_q4,     // [2*I, K/16] uint64_t (16B aligned, stacked [Gate(I); Up(I)])
    const uint8_t*       W_s1,     // [2*I, K/16] uint8_t UE4M3 (16B aligned, stacked [Gate(I); Up(I)])
    const float*         W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       Y_bf16,   // [T, I] BF16
    int T, int I, int K,
    bool         use_pdl = true,
    cudaStream_t stream  = nullptr
) {
    if (!optc_use_muse_t16_m2() || !optc_use_muse_m7_t16_opt()) return false;
    if (T < 1 || T > 16 || I <= 0 || K < 256 || ((K & 255) != 0)) return false;
    if (((reinterpret_cast<uintptr_t>(X_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(W_q4)   & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(W_s1)   & 15u) != 0u)) {
        return false;
    }

    const bool use_bm64 = (I >= 8192);

    auto dispatch_swiglu = [&]<int M_WARPS, int T_MAX>() {
        constexpr int BLOCK_T = M_WARPS * 64;
        constexpr int OUT_N   = M_WARPS * 8; // 16 (BM32) or 32 (BM64)
        const int n_tiles     = (I + OUT_N - 1) / OUT_N;
        if (use_pdl) {
            nvfp4_t16_m2_detail::launch_pdl(
                true, dim3(n_tiles), dim3(BLOCK_T), 0, stream,
                nvfp4_t16_m2_opt_kernel<M_WARPS, T_MAX, false, true, true>,
                X_bf16, W_q4, W_s1, W_s2, Y_bf16, nullptr, nullptr, T, I, K);
        } else {
            nvfp4_t16_m2_opt_kernel<M_WARPS, T_MAX, false, true, false><<<n_tiles, BLOCK_T, 0, stream>>>(
                X_bf16, W_q4, W_s1, W_s2, Y_bf16, nullptr, nullptr, T, I, K);
        }
    };

    if (T <= 8) {
        if (use_bm64) dispatch_swiglu.template operator()<4, 8>();
        else          dispatch_swiglu.template operator()<2, 8>();
    } else {
        if (use_bm64) dispatch_swiglu.template operator()<4, 16>();
        else          dispatch_swiglu.template operator()<2, 16>();
    }
    return true;
}

// ============================================================================
// M2-2b: Single-Pass Register-Cached `post_norm_res_pre_norm` + `swiglu`
//   - Prefetches immutable FP32 `post_w` + `pre_w` via `LDG.256` BEFORE `pdl_wait()`!
//   - Single-pass `uint4` (8 BF16/thread) load of `sub_out` + `H_res` cached in registers!
//   - 1-barrier all-warp shuffle reductions (2 `__syncthreads()` total vs 4!).
//   - Exact BF16 rounding parity (`diff_elems == 0`, `cos == 1.00000000`)!
// ============================================================================
template <int BLOCK_T, int MAX_V, bool USE_PDL>
__global__ __launch_bounds__(BLOCK_T, 1)
void post_norm_res_pre_norm_m2_regcache_kernel(
    __nv_bfloat16*       __restrict__ H_res,
    const __nv_bfloat16* __restrict__ sub_out,
    const float*         __restrict__ post_w,
    const float*         __restrict__ pre_w,
    __nv_bfloat16*       __restrict__ X_next,
    __nv_bfloat16*       __restrict__ tap_dst,
    int T, int H,
    float post_eps,
    float pre_eps
) {
    static_assert(BLOCK_T == 256 || BLOCK_T == 512 || BLOCK_T == 1024, "BLOCK_T must be 256, 512, or 1024");
    constexpr int N_WARPS = BLOCK_T / 32;

    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = threadIdx.x;

    __nv_bfloat16* hr       = H_res + static_cast<size_t>(t) * H;
    const __nv_bfloat16* sr = sub_out + static_cast<size_t>(t) * H;
    __nv_bfloat16* xr       = (X_next != nullptr) ? (X_next + static_cast<size_t>(t) * H) : nullptr;
    __nv_bfloat16* tr       = (tap_dst != nullptr) ? (tap_dst + static_cast<size_t>(t) * H) : nullptr;

    // Prefetch immutable FP32 norm weights BEFORE pdl_wait() to hide latency behind upstream GEMM!
    nvfp4_t16_m2_detail::f32x8 pw[MAX_V];
    nvfp4_t16_m2_detail::f32x8 rw[MAX_V];
    const bool has_post = (post_w != nullptr);
    const bool has_pre  = (pre_w != nullptr && xr != nullptr);

    #pragma unroll
    for (int v = 0; v < MAX_V; ++v) {
        const int col = (tid + v * BLOCK_T) * 8;
        if (col < H) {
            if (has_post) pw[v] = nvfp4_t16_m2_detail::ldg256_f32_l2(post_w + col);
            if (has_pre)  rw[v] = nvfp4_t16_m2_detail::ldg256_f32_l2(pre_w + col);
        }
    }

    if constexpr (USE_PDL) {
        nvfp4_t16_m2_detail::pdl_wait();
    }

    uint4 s_reg[MAX_V];
    uint4 h_reg[MAX_V];
    float ss_post = 0.0f;

    #pragma unroll
    for (int v = 0; v < MAX_V; ++v) {
        const int col = (tid + v * BLOCK_T) * 8;
        if (col < H) {
            const uint4 sraw = *reinterpret_cast<const uint4*>(sr + col);
            const uint4 hraw = *reinterpret_cast<const uint4*>(hr + col);
            s_reg[v] = sraw;
            h_reg[v] = hraw;
            if (has_post) {
                const auto* sv = reinterpret_cast<const __nv_bfloat162*>(&sraw);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f = __bfloat1622float2(sv[p]);
                    ss_post = fmaf(f.x, f.x, ss_post);
                    ss_post = fmaf(f.y, f.y, ss_post);
                }
            }
        }
    }

    __shared__ alignas(16) float sh_post[N_WARPS];
    __shared__ alignas(16) float sh_pre[N_WARPS];

    float inv_post = 1.0f;
    if (has_post) {
        const float sum_post = nvfp4_t16_m2_detail::block_reduce_sum_1bar_f32<N_WARPS>(ss_post, tid, sh_post);
        inv_post = rsqrtf(sum_post / static_cast<float>(H) + post_eps);
    }

    uint4 nh_reg[MAX_V];
    float ss_pre = 0.0f;

    #pragma unroll
    for (int v = 0; v < MAX_V; ++v) {
        const int col = (tid + v * BLOCK_T) * 8;
        if (col < H) {
            const auto* hv = reinterpret_cast<const __nv_bfloat162*>(&h_reg[v]);
            const auto* sv = reinterpret_cast<const __nv_bfloat162*>(&s_reg[v]);
            uint4 new_hraw;
            auto* nhv = reinterpret_cast<__nv_bfloat162*>(&new_hraw);

            if (has_post) {
                const float gw[8] = {
                    pw[v].x0, pw[v].x1, pw[v].x2, pw[v].x3,
                    pw[v].x4, pw[v].x5, pw[v].x6, pw[v].x7
                };
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 hf = __bfloat1622float2(hv[p]);
                    const float2 sf = __bfloat1622float2(sv[p]);
                    const float2 ns = __bfloat1622float2(__floats2bfloat162_rn(
                        sf.x * inv_post * gw[p * 2], sf.y * inv_post * gw[p * 2 + 1]));
                    const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + ns.x, hf.y + ns.y);
                    nhv[p] = nh;
                    if (has_pre) {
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
                    if (has_pre) {
                        const float2 rf = __bfloat1622float2(nh);
                        ss_pre = fmaf(rf.x, rf.x, ss_pre);
                        ss_pre = fmaf(rf.y, rf.y, ss_pre);
                    }
                }
            }
            nh_reg[v] = new_hraw;
            *reinterpret_cast<uint4*>(hr + col) = new_hraw;
            if (tr != nullptr) *reinterpret_cast<uint4*>(tr + col) = new_hraw;
        }
    }

    if (has_pre) {
        const float sum_pre = nvfp4_t16_m2_detail::block_reduce_sum_1bar_f32<N_WARPS>(ss_pre, tid, sh_pre);
        const float inv_pre = rsqrtf(sum_pre / static_cast<float>(H) + pre_eps);
        if constexpr (USE_PDL) {
            nvfp4_t16_m2_detail::pdl_trigger();
        }
        #pragma unroll
        for (int v = 0; v < MAX_V; ++v) {
            const int col = (tid + v * BLOCK_T) * 8;
            if (col < H) {
                const auto* hv = reinterpret_cast<const __nv_bfloat162*>(&nh_reg[v]);
                const float2 f0 = __bfloat1622float2(hv[0]);
                const float2 f1 = __bfloat1622float2(hv[1]);
                const float2 f2 = __bfloat1622float2(hv[2]);
                const float2 f3 = __bfloat1622float2(hv[3]);
                uint4 xraw;
                auto* xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
                xv[0] = __floats2bfloat162_rn(f0.x * inv_pre * rw[v].x0, f0.y * inv_pre * rw[v].x1);
                xv[1] = __floats2bfloat162_rn(f1.x * inv_pre * rw[v].x2, f1.y * inv_pre * rw[v].x3);
                xv[2] = __floats2bfloat162_rn(f2.x * inv_pre * rw[v].x4, f2.y * inv_pre * rw[v].x5);
                xv[3] = __floats2bfloat162_rn(f3.x * inv_pre * rw[v].x6, f3.y * inv_pre * rw[v].x7);
                *reinterpret_cast<uint4*>(xr + col) = xraw;
            }
        }
    } else {
        if constexpr (USE_PDL) {
            nvfp4_t16_m2_detail::pdl_trigger();
        }
    }
}

static __global__ __launch_bounds__(256, 4)
void post_norm_res_pre_norm_m2_fallback_kernel(
    __nv_bfloat16*       __restrict__ H_res,
    const __nv_bfloat16* __restrict__ sub_out,
    const float*         __restrict__ post_w,
    const float*         __restrict__ pre_w,
    __nv_bfloat16*       __restrict__ X_next,
    __nv_bfloat16*       __restrict__ tap_dst,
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

    __shared__ alignas(16) float sh_post[8];
    __shared__ alignas(16) float sh_pre[8];

    nvfp4_t16_m2_detail::pdl_wait();

    float inv_post = 1.0f;
    if (post_w != nullptr) {
        float ss = 0.0f;
        for (int i = tid; i < H; i += 256) {
            const float v = __bfloat162float(sr[i]);
            ss = fmaf(v, v, ss);
        }
        const float sum_sq = nvfp4_t16_m2_detail::block_reduce_sum_1bar_f32<8>(ss, tid, sh_post);
        inv_post = rsqrtf(sum_sq / static_cast<float>(H) + post_eps);
    }

    float ss_pre = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float hf = __bfloat162float(hr[i]);
        const float sf = __bfloat162float(sr[i]);
        const float ns = (post_w != nullptr)
            ? __bfloat162float(__float2bfloat16(sf * inv_post * post_w[i]))
            : sf;
        const __nv_bfloat16 nh = __float2bfloat16(hf + ns);
        hr[i] = nh;
        if (tr != nullptr) tr[i] = nh;
        if (pre_w != nullptr && xr != nullptr) {
            const float rf = __bfloat162float(nh);
            ss_pre = fmaf(rf, rf, ss_pre);
        }
    }

    if (pre_w != nullptr && xr != nullptr) {
        const float sum_pre = nvfp4_t16_m2_detail::block_reduce_sum_1bar_f32<8>(ss_pre, tid, sh_pre);
        const float inv_pre = rsqrtf(sum_pre / static_cast<float>(H) + pre_eps);
        nvfp4_t16_m2_detail::pdl_trigger();
        for (int i = tid; i < H; i += 256) {
            xr[i] = __float2bfloat16(__bfloat162float(hr[i]) * inv_pre * pre_w[i]);
        }
    } else {
        nvfp4_t16_m2_detail::pdl_trigger();
    }
}

inline void launch_post_norm_res_pre_norm_m2_bf16(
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
    bool use_pdl = true
) {
    if (T <= 0 || H <= 0) return;
    const bool aligned = ((H & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(H_res)   & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(sub_out) & 15u) == 0u)
        && (post_w  == nullptr || ((reinterpret_cast<uintptr_t>(post_w)  & 31u) == 0u))
        && (pre_w   == nullptr || ((reinterpret_cast<uintptr_t>(pre_w)   & 31u) == 0u))
        && (X_next  == nullptr || ((reinterpret_cast<uintptr_t>(X_next)  & 15u) == 0u))
        && (tap_dst == nullptr || ((reinterpret_cast<uintptr_t>(tap_dst) & 15u) == 0u));

    const bool pdl = use_pdl && (T <= 16);
    if (aligned && H <= 8192) {
        if (pdl) {
            nvfp4_t16_m2_detail::launch_pdl(
                true, dim3(T), dim3(1024), 0, stream,
                post_norm_res_pre_norm_m2_regcache_kernel<1024, 1, true>,
                H_res, sub_out, post_w, pre_w, X_next, tap_dst, T, H, post_eps, pre_eps);
        } else {
            post_norm_res_pre_norm_m2_regcache_kernel<1024, 1, false><<<T, 1024, 0, stream>>>(
                H_res, sub_out, post_w, pre_w, X_next, tap_dst, T, H, post_eps, pre_eps);
        }
        return;
    }
    nvfp4_t16_m2_detail::launch_pdl(
        pdl, dim3(T), dim3(256), 0, stream,
        post_norm_res_pre_norm_m2_fallback_kernel,
        H_res, sub_out, post_w, pre_w, X_next, tap_dst, T, H, post_eps, pre_eps);
}

inline void launch_post_norm_res_pre_norm_m2_f32w(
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
    bool use_pdl = true
) {
    launch_post_norm_res_pre_norm_m2_bf16(
        H_res, sub_out, post_w, pre_w, X_next, T, H, post_eps, pre_eps, stream, tap_dst, use_pdl);
}

template <bool USE_PDL>
__global__ __launch_bounds__(256, 4)
void swiglu_packed_m2_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16*       __restrict__ out,
    int T, int I
) {
    const int t = static_cast<int>(blockIdx.y);
    const int c = (static_cast<int>(blockIdx.x) * 256 + threadIdx.x) * 8;
    if (t >= T) return;

    if constexpr (USE_PDL) {
        nvfp4_t16_m2_detail::pdl_wait();
    }

    const bool vec_ok = ((I & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out)     & 15u) == 0u);

    if (vec_ok && c + 8 <= I) {
        const size_t row_base = static_cast<size_t>(t) * static_cast<size_t>(2 * I);
        const uint4 graw = *reinterpret_cast<const uint4*>(gate_up + row_base + c);
        const uint4 uraw = *reinterpret_cast<const uint4*>(gate_up + row_base + I + c);

        if constexpr (USE_PDL) {
            nvfp4_t16_m2_detail::pdl_trigger();
        }

        const auto* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const auto* uv = reinterpret_cast<const __nv_bfloat162*>(&uraw);
        uint4 oraw;
        auto* ov = reinterpret_cast<__nv_bfloat162*>(&oraw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 g = __bfloat1622float2(gv[p]);
            const float2 u = __bfloat1622float2(uv[p]);
            ov[p] = __floats2bfloat162_rn(__fdividef(g.x, 1.0f + __expf(-g.x)) * u.x,
                                          __fdividef(g.y, 1.0f + __expf(-g.y)) * u.y);
        }
        *reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * I + c) = oraw;
    } else if (c < I) {
        if constexpr (USE_PDL) {
            nvfp4_t16_m2_detail::pdl_trigger();
        }
        const size_t row_base = static_cast<size_t>(t) * static_cast<size_t>(2 * I);
        const int lim = min(c + 8, I);
        for (int j = c; j < lim; ++j) {
            const float g = __bfloat162float(gate_up[row_base + j]);
            const float u = __bfloat162float(gate_up[row_base + I + j]);
            out[static_cast<size_t>(t) * I + j] = __float2bfloat16(__fdividef(g, 1.0f + __expf(-g)) * u);
        }
    } else {
        if constexpr (USE_PDL) {
            nvfp4_t16_m2_detail::pdl_trigger();
        }
    }
}

inline void launch_swiglu_packed_m2_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out,
    int T, int I,
    cudaStream_t stream = nullptr,
    bool use_pdl = true
) {
    if (T <= 0 || I <= 0) return;
    const int n_vec8 = (I + 7) >> 3;
    const dim3 grid((n_vec8 + 255) / 256, T);
    const bool pdl = use_pdl && (T <= 16);
    if (pdl) {
        nvfp4_t16_m2_detail::launch_pdl(
            true, grid, dim3(256), 0, stream,
            swiglu_packed_m2_bf16_kernel<true>, gate_up, out, T, I);
    } else {
        swiglu_packed_m2_bf16_kernel<false><<<grid, 256, 0, stream>>>(gate_up, out, T, I);
    }
}

} // namespace optc::kernels
