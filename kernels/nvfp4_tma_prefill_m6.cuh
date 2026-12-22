#pragma once
// Wave M6-1: Blackwell `sm_120a` Warp-Specialized 2D TMA + QAT-Native 1-Term NVFP4 W4A4 MLP Prefill
// (`kernels/nvfp4_tma_prefill_m6.cuh`)
//
// Clean-room C++20/CUDA implementation targeting Muse-Glimmer-1.5-30B-NVFP4 QAT MLP layers
// (`gate_up` [39936, 6656] & `down_proj` [6656, 19968]; attention & lm_head remain 2-term BF16-act!):
//   - QAT-exact 1-term dynamic per-token NVFP4 activation quantizer:
//       * `fp4_e2m1` block-16, `fp8_e4m3fn` block scale clamped `[2^-9, 448.0]`
//       * dynamic per-token `global_scale = 2688.0 / max(row_amax, 1e-12)`, RTNE
//       * per-token decode scale `X_s2[t] = (row_amax > 0) ? max(row_amax, 1e-12) / 2688.0 : 0.0`
//   - Fused single-pass prequant helpers:
//       * `launch_post_norm_res_pre_norm_prequant_1t_m6` (post_norm + residual + pre_norm -> 1-term NVFP4)
//       * `launch_swiglu_packed_prequant_1t_m6` (single-HBM-read SMEM-cached SwiGLU -> 1-term NVFP4)
//   - Dynamic CUDA Driver API resolver via `cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", ...)`
//     (ZERO static `nvcuda.dll` import — Windows `/MT` binary stays strictly `WS2_32.dll + KERNEL32.dll` ONLY!)
//   - Warp-Specialized 2D TMA 1-term W4A4 GEMM (`BM=256 x BN=128 x BK=128`, 3 data stages + 2 32B-scale
//     stages = `98,560 B <= 101,376 B` dyn SMEM):
//       * `384` threads: `128` producer (`setmaxnreg.dec.sync.aligned.u32 40`) + `256` consumer
//         (`setmaxnreg.inc.sync.aligned.u32 232`)
//       * `cp.async.bulk.tensor.2d` (`CU_TENSOR_MAP_SWIZZLE_64B` data, 32B L2-sector scales) + `mbarrier`
//       * Blackwell `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`
//       * Token-fast L2 CTA swizzle, zero weight repack, graceful `cp.async` 1-term fallback when
//         shape/alignment/driver doesn't fit 2D TMA.
//   - Guarded by `OPTC_MUSE_PREFILL_M6_1T` (default ON=1, `=0` reverts cleanly to 2-term M4).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace optc::kernels {

// ============================================================================
// Runtime Feature Switch (`OPTC_MUSE_PREFILL_M6_1T`, default ON=1, CUDA-Graph safe)
// ============================================================================
namespace nvfp4_tma_m6_detail {

inline std::atomic<int>& prefill_m6_1t_override() {
    static std::atomic<int> v{-1}; // -1 = unset (read env once), 0 = off, 1 = on
    return v;
}

inline bool parse_env_default_on_m6(const char* name) {
    const char* s = std::getenv(name);
    if (!s || !*s) return true;
    return !(s[0] == '0' || s[0] == 'f' || s[0] == 'F' || s[0] == 'n' || s[0] == 'N');
}

} // namespace nvfp4_tma_m6_detail

inline bool optc_use_muse_prefill_m6_1t() {
    const int ov = nvfp4_tma_m6_detail::prefill_m6_1t_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_val = nvfp4_tma_m6_detail::parse_env_default_on_m6("OPTC_MUSE_PREFILL_M6_1T");
    return env_val;
}

inline void optc_set_muse_prefill_m6_1t(bool enabled) {
    nvfp4_tma_m6_detail::prefill_m6_1t_override().store(enabled ? 1 : 0, std::memory_order_relaxed);
}

// ============================================================================
// Implementation Details
// ============================================================================
namespace nvfp4_tma_m6_detail {

constexpr size_t kAlign256 = 256ULL;

__host__ __device__ __forceinline__ size_t align_up_256(size_t n) {
    return (n + kAlign256 - 1ULL) & ~(kAlign256 - 1ULL);
}

// 1-Term QAT NVFP4 Scratch Slices (`X_q4`, `X_s1`, per-token `X_s2`)
struct M6ScratchSlices {
    uint32_t* x_q4 = nullptr; // [T, K/8] uint32_t (256B aligned -> TMA 16B aligned!)
    uint8_t*  x_s1 = nullptr; // [T, K/16] uint8_t UE4M3 (256B aligned)
    float*    x_s2 = nullptr; // [T] float per-token decode scale (max(amax,1e-12)/2688.0, or 0)
};

inline size_t scratch_bytes_1t(int max_T, int max_K) {
    if (max_T <= 0 || max_K <= 0) return 0ULL;
    const size_t q4_bytes = align_up_256(static_cast<size_t>(max_T) * (static_cast<size_t>(max_K) / 2ULL));
    const size_t s1_bytes = align_up_256(static_cast<size_t>(max_T) * (static_cast<size_t>(max_K) / 16ULL));
    const size_t s2_bytes = align_up_256(static_cast<size_t>(max_T) * sizeof(float));
    return q4_bytes + s1_bytes + s2_bytes + kAlign256;
}

inline bool partition_scratch_1t(void* scratch, size_t scratch_bytes, int T, int K, M6ScratchSlices& out) {
    if (scratch == nullptr || T <= 0 || K <= 0 || (K & 15) != 0) return false;
    const uintptr_t raw     = reinterpret_cast<uintptr_t>(scratch);
    const uintptr_t aligned = (raw + kAlign256 - 1ULL) & ~(kAlign256 - 1ULL);
    const size_t    pad     = static_cast<size_t>(aligned - raw);
    if (pad >= scratch_bytes) return false;

    const size_t q4_bytes = align_up_256(static_cast<size_t>(T) * (static_cast<size_t>(K) / 2ULL));
    const size_t s1_bytes = align_up_256(static_cast<size_t>(T) * (static_cast<size_t>(K) / 16ULL));
    const size_t s2_bytes = align_up_256(static_cast<size_t>(T) * sizeof(float));
    if (pad + q4_bytes + s1_bytes + s2_bytes > scratch_bytes) return false;

    uint8_t* p = reinterpret_cast<uint8_t*>(aligned);
    out.x_q4 = reinterpret_cast<uint32_t*>(p); p += q4_bytes;
    out.x_s1 = p;                              p += s1_bytes;
    out.x_s2 = reinterpret_cast<float*>(p);
    return true;
}

// ============================================================================
// Dynamic CUDA Driver API Resolver (ZERO static nvcuda.dll import!)
// ============================================================================
using PfnCuTensorMapEncodeTiled = CUresult (CUDAAPI *)(
    CUtensorMap* tensorMap,
    CUtensorMapDataType tensorDataType,
    cuuint32_t tensorRank,
    void* globalAddress,
    const cuuint64_t* globalDim,
    const cuuint64_t* globalStrides,
    const cuuint32_t* boxDim,
    const cuuint32_t* elementStrides,
    CUtensorMapInterleave interleave,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion,
    CUtensorMapFloatOOBfill oobFill);

inline PfnCuTensorMapEncodeTiled resolve_tma_encode_tiled() noexcept {
    static const PfnCuTensorMapEncodeTiled fn = []() -> PfnCuTensorMapEncodeTiled {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12050)
        void* raw_ptr = nullptr;
        cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
        const cudaError_t err = cudaGetDriverEntryPointByVersion(
            "cuTensorMapEncodeTiled", &raw_ptr, 12000u, cudaEnableDefault, &status);
        if (err == cudaSuccess && status == cudaDriverEntryPointSuccess && raw_ptr != nullptr) {
            return reinterpret_cast<PfnCuTensorMapEncodeTiled>(raw_ptr);
        }
#endif
        return nullptr;
    }();
    return fn;
}

inline bool device_supports_tma_sm120() noexcept {
    static const bool ok = []() -> bool {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return maj >= 10;
    }();
    return ok;
}

inline bool encode_tma_2d_u8(
    CUtensorMap& out_map,
    const void* global_ptr,
    uint64_t cols_bytes,
    uint64_t rows,
    uint32_t box_cols_bytes,
    uint32_t box_rows,
    CUtensorMapSwizzle swizzle
) noexcept {
    const auto encode_fn = resolve_tma_encode_tiled();
    if (encode_fn == nullptr || global_ptr == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(global_ptr) & 15u) != 0u) return false;
    if (cols_bytes == 0ULL || rows == 0ULL || (cols_bytes & 15ULL) != 0ULL) return false;

    const cuuint64_t global_dim[2]     = {static_cast<cuuint64_t>(cols_bytes), static_cast<cuuint64_t>(rows)};
    const cuuint64_t global_strides[1] = {static_cast<cuuint64_t>(cols_bytes)};
    const cuuint32_t box_dim[2]        = {static_cast<cuuint32_t>(box_cols_bytes), static_cast<cuuint32_t>(box_rows)};
    const cuuint32_t elem_strides[2]   = {1u, 1u};

    const CUresult rc = encode_fn(
        &out_map,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2u,
        const_cast<void*>(global_ptr),
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return rc == CUDA_SUCCESS;
}

// ============================================================================
// Low-Level PTX Helpers (Blackwell sm_120a, 0 [R+UR] SASS, 0 L2::cache_hint)
// ============================================================================
__device__ __forceinline__ uint32_t elect_one_sync_m6() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t pred = 0u;
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  elect.sync _|p, 0xffffffff;\n"
        "  selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(pred)
    );
    return pred;
#else
    return ((threadIdx.x & 31) == 0) ? 1u : 0u;
#endif
}

template <int NREGS>
__device__ __forceinline__ void setmaxnreg_dec_m6() {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(NREGS) : "memory");
#endif
}

template <int NREGS>
__device__ __forceinline__ void setmaxnreg_inc_m6() {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(NREGS) : "memory");
#endif
}

__device__ __forceinline__ void mbarrier_init_m6(uint32_t mbar_saddr, uint32_t arrive_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mbar_saddr), "r"(arrive_count) : "memory");
#else
    (void)mbar_saddr; (void)arrive_count;
#endif
}

__device__ __forceinline__ void fence_mbarrier_init_m6() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx_m6(uint32_t mbar_saddr, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
        :: "r"(mbar_saddr), "r"(tx_bytes) : "memory"
    );
#else
    (void)mbar_saddr; (void)tx_bytes;
#endif
}

__device__ __forceinline__ void mbarrier_arrive_m6(uint32_t mbar_saddr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(mbar_saddr) : "memory");
#else
    (void)mbar_saddr;
#endif
}

__device__ __forceinline__ void mbarrier_wait_parity_m6(uint32_t mbar_saddr, uint32_t phase) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "{\n"
        "  .reg .pred P1;\n"
        "  M6_WAIT_%=:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "  @P1 bra.uni M6_DONE_%=;\n"
        "  bra.uni M6_WAIT_%=;\n"
        "  M6_DONE_%=:\n"
        "}\n"
        :: "r"(mbar_saddr), "r"(phase) : "memory"
    );
#else
    (void)mbar_saddr; (void)phase;
#endif
}

__device__ __forceinline__ void tma_load_2d_m6(
    uint32_t smem_saddr,
    const CUtensorMap* tmap_ptr,
    int32_t crd0,
    int32_t crd1,
    uint32_t mbar_saddr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint64_t tmap_u64 = reinterpret_cast<uint64_t>(tmap_ptr);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(smem_saddr), "l"(tmap_u64), "r"(crd0), "r"(crd1), "r"(mbar_saddr)
        : "memory"
    );
#else
    (void)smem_saddr; (void)tmap_ptr; (void)crd0; (void)crd1; (void)mbar_saddr;
#endif
}

__device__ __forceinline__ void consumer_bar_sync_256_m6() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
#else
    __syncthreads();
#endif
}

template <uint32_t BYTE_OFF>
__device__ __forceinline__ uint32_t lds_u32_imm_m6(uint32_t base_saddr) {
    uint32_t val;
    asm volatile("ld.shared.u32 %0, [%1+%2];\n" : "=r"(val) : "r"(base_saddr), "n"(BYTE_OFF));
    return val;
}

template <uint32_t BYTE_OFF>
__device__ __forceinline__ void ldmatrix_x4_imm_m6(
    uint32_t (&dst)[4], uint32_t base_saddr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4+%5];\n"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
        : "r"(base_saddr), "n"(BYTE_OFF)
    );
#else
    dst[0] = dst[1] = dst[2] = dst[3] = 0u;
    (void)base_saddr;
#endif
}

template <uint32_t BYTE_OFF>
__device__ __forceinline__ void ldmatrix_x4_pair_imm_m6(
    uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t base_saddr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4+%5];\n"
        : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1])
        : "r"(base_saddr), "n"(BYTE_OFF)
    );
#else
    b0[0] = b0[1] = b1[0] = b1[1] = 0u;
    (void)base_saddr;
#endif
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64_m6(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sa, uint32_t sb
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb)
    );
#else
    (void)d; (void)a; (void)b; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ float ld_global_nc_f32_m6(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float v;
    asm volatile("ld.global.nc.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 ld_global_nc_u4_m6(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ void st_global_cs_u4_m6(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
#else
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

__device__ __forceinline__ void cp_async_cg_16_l2_256b_pred_m6(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory"
    );
#else
    if (src_bytes >= 16) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else                 *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_ca_8_pred_m6(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory"
    );
#else
    if (src_bytes >= 8) *reinterpret_cast<uint64_t*>(smem_ptr) = *reinterpret_cast<const uint64_t*>(gmem_ptr);
    else                *reinterpret_cast<uint64_t*>(smem_ptr) = 0ULL;
#endif
}

__device__ __forceinline__ void cp_async_commit_m6() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_PENDING>
__device__ __forceinline__ void cp_async_wait_m6() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_PENDING) : "memory");
#endif
}

// Token-fast L2 CTA swizzle (grouped along M so W tiles stay L2-resident across GROUP_M M-tiles)
template <int GROUP_M>
__device__ __forceinline__ void l2_swizzle_m6(
    int bx, int by, int gx, int gy, int& n_idx, int& m_idx
) {
    const int linear   = by * gx + bx;
    const int group_id = linear / (GROUP_M * gx);
    const int first_m  = group_id * GROUP_M;
    const int group_m  = min(gy - first_m, GROUP_M);
    const int in_group = linear - group_id * (GROUP_M * gx);
    m_idx = first_m + (in_group % group_m);
    n_idx = in_group / group_m;
}

// ============================================================================
// Block Reductions (Sum & Max, 1-barrier, 0B spills)
// ============================================================================
template <int N_WARPS>
__device__ __forceinline__ float block_reduce_sum_m6(float v, int tid, float (&sh)[N_WARPS]) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((tid & 31) == 0) sh[tid >> 5] = v;
    __syncthreads();
    float s = 0.0f;
    #pragma unroll
    for (int w = 0; w < N_WARPS; ++w) s += sh[w];
    return s;
}

template <int N_WARPS>
__device__ __forceinline__ float block_reduce_max_m6(float v, int tid, float (&sh)[N_WARPS]) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    if ((tid & 31) == 0) sh[tid >> 5] = v;
    __syncthreads();
    float m = 0.0f;
    #pragma unroll
    for (int w = 0; w < N_WARPS; ++w) m = fmaxf(m, sh[w]);
    return m;
}

// ============================================================================
// QAT-Exact 1-Term NVFP4 Block-16 Quantizer (RTNE)
//   Spec: fp4_e2m1 block-16, fp8_e4m3fn scale clamped [2^-9, 448.0],
//         dynamic per-token global_scale = 2688.0 / max(row_amax, 1e-12)
// ============================================================================
__device__ __forceinline__ uint32_t quant_e2m1_nib_sw_m6(float v) {
    const uint32_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    // RTNE ties-to-even boundaries for {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
    //   0.25 -> 0 (even), 0.75 -> 1.0 (even), 1.25 -> 1.0 (even),
    //   1.75 -> 2.0 (even), 2.5 -> 2.0 (even), 3.5 -> 4.0 (even), 5.0 -> 4.0 (even)
    uint32_t mag;
    if      (a <= 0.25f) mag = 0u;
    else if (a <  0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a <  1.75f) mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a <  3.50f) mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return sign | mag;
}

__device__ __forceinline__ uint32_t quant_e2m1x2_hw_m6(float v0, float v1) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    unsigned short packed_u16;
    asm("{ .reg .b8 __e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __e2m1_b, %2, %1;\n"
        "  mov.b16 %0, {__e2m1_b, 0};                  }\n"
        : "=h"(packed_u16)
        : "f"(v0), "f"(v1));
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    return quant_e2m1_nib_sw_m6(v0) | (quant_e2m1_nib_sw_m6(v1) << 4);
#endif
}

__device__ __forceinline__ void quantize_g16_1term_m6(
    const float (&v)[16],
    float g_amax,
    float gs,
    uint2& out_q,
    uint8_t& out_s
) {
    if (g_amax == 0.0f) {
        out_q = make_uint2(0u, 0u);
        out_s = 0u;
        return;
    }
    const float sc_raw = fminf(fmaxf(__fdiv_rn(g_amax * gs, 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8_sc(sc_raw);
    const float sc_deq = static_cast<float>(fp8_sc);
    const float mult   = __fdiv_rn(gs, sc_deq);
    out_s = fp8_sc.__x;

    uint32_t ql = 0u, qh = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b0 = quant_e2m1x2_hw_m6(v[i * 2] * mult, v[i * 2 + 1] * mult);
        const uint32_t b1 = quant_e2m1x2_hw_m6(v[8 + i * 2] * mult, v[8 + i * 2 + 1] * mult);
        ql |= (b0 << (i * 8));
        qh |= (b1 << (i * 8));
    }
    out_q = make_uint2(ql, qh);
}

// ============================================================================
// Stage 0 Standalone 1-Term QAT Pre-Quantization Kernels
// ============================================================================
template <int BLOCK_T>
static __global__ __launch_bounds__(BLOCK_T, 2)
void nvfp4_prequant_1term_x_m6_regcache_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [T, K]
    uint32_t*            __restrict__ X_q4,   // [T, K/8]
    uint8_t*             __restrict__ X_s1,   // [T, K/16]
    float*               __restrict__ X_s2,   // [T]
    int T, int K
) {
    constexpr int N_WARPS = BLOCK_T / 32;
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid   = threadIdx.x;
    const int n_g16 = K >> 4;
    const bool active = (tid < n_g16);

    float vf[16];
    float g_amax = 0.0f;
    if (active) {
        const size_t col = static_cast<size_t>(t) * K + static_cast<size_t>(tid) * 16ULL;
        const uint4 r0 = ld_global_nc_u4_m6(X_bf16 + col);
        const uint4 r1 = ld_global_nc_u4_m6(X_bf16 + col + 8);
        const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f0 = __bfloat1622float2(b0[p]);
            const float2 f1 = __bfloat1622float2(b1[p]);
            vf[p * 2 + 0]     = f0.x;
            vf[p * 2 + 1]     = f0.y;
            vf[8 + p * 2 + 0] = f1.x;
            vf[8 + p * 2 + 1] = f1.y;
            g_amax = fmaxf(g_amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
    }

    __shared__ alignas(16) float sh_max[N_WARPS];
    const float row_amax = block_reduce_max_m6<N_WARPS>(g_amax, tid, sh_max);
    const float clamped  = fmaxf(row_amax, 1e-12f);
    const float gs       = __fdiv_rn(2688.0f, clamped);
    if (tid == 0) {
        X_s2[t] = (row_amax > 0.0f) ? __fdiv_rn(clamped, 2688.0f) : 0.0f;
    }

    if (active) {
        uint2 q;
        uint8_t s;
        quantize_g16_1term_m6(vf, g_amax, gs, q, s);
        const size_t g_idx = static_cast<size_t>(t) * static_cast<size_t>(n_g16) + static_cast<size_t>(tid);
        reinterpret_cast<uint2*>(X_q4)[g_idx] = q;
        X_s1[g_idx]                           = s;
    }
}

static __global__ __launch_bounds__(256, 4)
void nvfp4_prequant_1term_x_m6_loop_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [T, K]
    uint32_t*            __restrict__ X_q4,   // [T, K/8]
    uint8_t*             __restrict__ X_s1,   // [T, K/16]
    float*               __restrict__ X_s2,   // [T]
    int T, int K
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid   = threadIdx.x;
    const int n_g16 = K >> 4;
    const __nv_bfloat16* xr = X_bf16 + static_cast<size_t>(t) * K;

    float local_max = 0.0f;
    for (int g = tid; g < n_g16; g += 256) {
        const uint4 r0 = ld_global_nc_u4_m6(xr + static_cast<size_t>(g) * 16ULL);
        const uint4 r1 = ld_global_nc_u4_m6(xr + static_cast<size_t>(g) * 16ULL + 8ULL);
        const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f0 = __bfloat1622float2(b0[p]);
            const float2 f1 = __bfloat1622float2(b1[p]);
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
    }

    __shared__ alignas(16) float sh_max[8];
    const float row_amax = block_reduce_max_m6<8>(local_max, tid, sh_max);
    const float clamped  = fmaxf(row_amax, 1e-12f);
    const float gs       = __fdiv_rn(2688.0f, clamped);
    if (tid == 0) {
        X_s2[t] = (row_amax > 0.0f) ? __fdiv_rn(clamped, 2688.0f) : 0.0f;
    }

    for (int g = tid; g < n_g16; g += 256) {
        const uint4 r0 = ld_global_nc_u4_m6(xr + static_cast<size_t>(g) * 16ULL);
        const uint4 r1 = ld_global_nc_u4_m6(xr + static_cast<size_t>(g) * 16ULL + 8ULL);
        const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        float vf[16];
        float g_amax = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f0 = __bfloat1622float2(b0[p]);
            const float2 f1 = __bfloat1622float2(b1[p]);
            vf[p * 2 + 0]     = f0.x;
            vf[p * 2 + 1]     = f0.y;
            vf[8 + p * 2 + 0] = f1.x;
            vf[8 + p * 2 + 1] = f1.y;
            g_amax = fmaxf(g_amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
        uint2 q;
        uint8_t s;
        quantize_g16_1term_m6(vf, g_amax, gs, q, s);
        const size_t g_idx = static_cast<size_t>(t) * static_cast<size_t>(n_g16) + static_cast<size_t>(g);
        reinterpret_cast<uint2*>(X_q4)[g_idx] = q;
        X_s1[g_idx]                           = s;
    }
}

// ============================================================================
// Fused Post-Norm + Residual + Pre-Norm + QAT 1-Term NVFP4 Prequant
//   - Single-pass regcache for H <= 8192 (Muse H=6656 uses BLOCK_T=512 -> 0 HBM re-reads!)
//   - Exact BF16 rounding before 1-term quantization (bit-exact vs unfused!)
// ============================================================================
template <int BLOCK_T>
static __global__ __launch_bounds__(BLOCK_T, 2)
void post_norm_res_pre_norm_prequant_1t_m6_regcache_kernel(
    __nv_bfloat16*       __restrict__ H_res,
    const __nv_bfloat16* __restrict__ sub_out,
    const float*         __restrict__ post_w,
    const float*         __restrict__ pre_w,
    __nv_bfloat16*       __restrict__ X_next,
    uint32_t*            __restrict__ X_q4,
    uint8_t*             __restrict__ X_s1,
    float*               __restrict__ X_s2,
    __nv_bfloat16*       __restrict__ tap_dst,
    int T, int H, int tap_slot, int n_taps,
    float post_eps, float pre_eps
) {
    constexpr int N_WARPS = BLOCK_T / 32;
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid    = threadIdx.x;
    const int col    = tid * 16;
    const bool active = (col < H);

    __nv_bfloat16*       hr = H_res   + static_cast<size_t>(t) * H;
    const __nv_bfloat16* sr = sub_out + static_cast<size_t>(t) * H;
    __nv_bfloat16*       xr = (X_next != nullptr) ? (X_next + static_cast<size_t>(t) * H) : nullptr;
    __nv_bfloat16*       tr = nullptr;
    if (tap_dst != nullptr) {
        tr = (tap_slot >= 0 && n_taps > 0)
                 ? (tap_dst + (static_cast<size_t>(t) * n_taps + tap_slot) * H)
                 : (tap_dst + static_cast<size_t>(t) * H);
    }

    const bool has_post = (post_w != nullptr);
    const bool has_pq   = (X_q4 != nullptr);
    const bool has_pre  = (pre_w != nullptr) && (xr != nullptr || has_pq);

    uint4 h0 = make_uint4(0, 0, 0, 0), h1 = make_uint4(0, 0, 0, 0);
    uint4 s0 = make_uint4(0, 0, 0, 0), s1 = make_uint4(0, 0, 0, 0);
    float ss_post = 0.0f;

    if (active) {
        h0 = *reinterpret_cast<const uint4*>(hr + col);
        h1 = *reinterpret_cast<const uint4*>(hr + col + 8);
        s0 = ld_global_nc_u4_m6(sr + col);
        s1 = ld_global_nc_u4_m6(sr + col + 8);
        if (has_post) {
            const auto* sv0 = reinterpret_cast<const __nv_bfloat162*>(&s0);
            const auto* sv1 = reinterpret_cast<const __nv_bfloat162*>(&s1);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f0 = __bfloat1622float2(sv0[p]);
                const float2 f1 = __bfloat1622float2(sv1[p]);
                ss_post = fmaf(f0.x, f0.x, ss_post);
                ss_post = fmaf(f0.y, f0.y, ss_post);
                ss_post = fmaf(f1.x, f1.x, ss_post);
                ss_post = fmaf(f1.y, f1.y, ss_post);
            }
        }
    }

    __shared__ alignas(16) float sh_red[N_WARPS];

    float inv_post = 1.0f;
    if (has_post) {
        const float sum_post = block_reduce_sum_m6<N_WARPS>(ss_post, tid, sh_red);
        inv_post = rsqrtf(sum_post / static_cast<float>(H) + post_eps);
    }

    uint4 nh0 = make_uint4(0, 0, 0, 0), nh1 = make_uint4(0, 0, 0, 0);
    float ss_pre = 0.0f;

    if (active) {
        const auto* hv0 = reinterpret_cast<const __nv_bfloat162*>(&h0);
        const auto* hv1 = reinterpret_cast<const __nv_bfloat162*>(&h1);
        const auto* sv0 = reinterpret_cast<const __nv_bfloat162*>(&s0);
        const auto* sv1 = reinterpret_cast<const __nv_bfloat162*>(&s1);
        auto* nv0 = reinterpret_cast<__nv_bfloat162*>(&nh0);
        auto* nv1 = reinterpret_cast<__nv_bfloat162*>(&nh1);

        if (has_post) {
            const float4 pw0 = __ldg(reinterpret_cast<const float4*>(post_w + col));
            const float4 pw1 = __ldg(reinterpret_cast<const float4*>(post_w + col + 4));
            const float4 pw2 = __ldg(reinterpret_cast<const float4*>(post_w + col + 8));
            const float4 pw3 = __ldg(reinterpret_cast<const float4*>(post_w + col + 12));
            const float gw[16] = {
                pw0.x, pw0.y, pw0.z, pw0.w, pw1.x, pw1.y, pw1.z, pw1.w,
                pw2.x, pw2.y, pw2.z, pw2.w, pw3.x, pw3.y, pw3.z, pw3.w
            };
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf = __bfloat1622float2(hv0[p]);
                const float2 sf = __bfloat1622float2(sv0[p]);
                const float2 ns = __bfloat1622float2(__floats2bfloat162_rn(
                    sf.x * inv_post * gw[p * 2], sf.y * inv_post * gw[p * 2 + 1]));
                const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + ns.x, hf.y + ns.y);
                nv0[p] = nh;
                if (has_pre) {
                    const float2 rf = __bfloat1622float2(nh);
                    ss_pre = fmaf(rf.x, rf.x, ss_pre);
                    ss_pre = fmaf(rf.y, rf.y, ss_pre);
                }
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf = __bfloat1622float2(hv1[p]);
                const float2 sf = __bfloat1622float2(sv1[p]);
                const float2 ns = __bfloat1622float2(__floats2bfloat162_rn(
                    sf.x * inv_post * gw[8 + p * 2], sf.y * inv_post * gw[8 + p * 2 + 1]));
                const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + ns.x, hf.y + ns.y);
                nv1[p] = nh;
                if (has_pre) {
                    const float2 rf = __bfloat1622float2(nh);
                    ss_pre = fmaf(rf.x, rf.x, ss_pre);
                    ss_pre = fmaf(rf.y, rf.y, ss_pre);
                }
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf0 = __bfloat1622float2(hv0[p]);
                const float2 sf0 = __bfloat1622float2(sv0[p]);
                const __nv_bfloat162 n0 = __floats2bfloat162_rn(hf0.x + sf0.x, hf0.y + sf0.y);
                nv0[p] = n0;
                const float2 hf1 = __bfloat1622float2(hv1[p]);
                const float2 sf1 = __bfloat1622float2(sv1[p]);
                const __nv_bfloat162 n1 = __floats2bfloat162_rn(hf1.x + sf1.x, hf1.y + sf1.y);
                nv1[p] = n1;
                if (has_pre) {
                    const float2 r0 = __bfloat1622float2(n0);
                    const float2 r1 = __bfloat1622float2(n1);
                    ss_pre = fmaf(r0.x, r0.x, ss_pre);
                    ss_pre = fmaf(r0.y, r0.y, ss_pre);
                    ss_pre = fmaf(r1.x, r1.x, ss_pre);
                    ss_pre = fmaf(r1.y, r1.y, ss_pre);
                }
            }
        }

        *reinterpret_cast<uint4*>(hr + col)     = nh0;
        *reinterpret_cast<uint4*>(hr + col + 8) = nh1;
        if (tr != nullptr) {
            *reinterpret_cast<uint4*>(tr + col)     = nh0;
            *reinterpret_cast<uint4*>(tr + col + 8) = nh1;
        }
    }

    if (!has_pre) return;

    __syncthreads(); // ensure previous sh_red reads completed before reuse
    const float sum_pre = block_reduce_sum_m6<N_WARPS>(ss_pre, tid, sh_red);
    const float inv_pre = rsqrtf(sum_pre / static_cast<float>(H) + pre_eps);

    float vf[16];
    float g_amax = 0.0f;

    if (active) {
        const auto* nv0 = reinterpret_cast<const __nv_bfloat162*>(&nh0);
        const auto* nv1 = reinterpret_cast<const __nv_bfloat162*>(&nh1);
        const float4 rw0 = __ldg(reinterpret_cast<const float4*>(pre_w + col));
        const float4 rw1 = __ldg(reinterpret_cast<const float4*>(pre_w + col + 4));
        const float4 rw2 = __ldg(reinterpret_cast<const float4*>(pre_w + col + 8));
        const float4 rw3 = __ldg(reinterpret_cast<const float4*>(pre_w + col + 12));
        const float gw[16] = {
            rw0.x, rw0.y, rw0.z, rw0.w, rw1.x, rw1.y, rw1.z, rw1.w,
            rw2.x, rw2.y, rw2.z, rw2.w, rw3.x, rw3.y, rw3.z, rw3.w
        };

        uint4 x0, x1;
        auto* xv0 = reinterpret_cast<__nv_bfloat162*>(&x0);
        auto* xv1 = reinterpret_cast<__nv_bfloat162*>(&x1);

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f0 = __bfloat1622float2(nv0[p]);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(
                f0.x * inv_pre * gw[p * 2], f0.y * inv_pre * gw[p * 2 + 1]);
            xv0[p] = b0;
            const float2 qf0 = __bfloat1622float2(b0);
            vf[p * 2 + 0] = qf0.x;
            vf[p * 2 + 1] = qf0.y;
            g_amax = fmaxf(g_amax, fmaxf(fabsf(qf0.x), fabsf(qf0.y)));
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f1 = __bfloat1622float2(nv1[p]);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(
                f1.x * inv_pre * gw[8 + p * 2], f1.y * inv_pre * gw[8 + p * 2 + 1]);
            xv1[p] = b1;
            const float2 qf1 = __bfloat1622float2(b1);
            vf[8 + p * 2 + 0] = qf1.x;
            vf[8 + p * 2 + 1] = qf1.y;
            g_amax = fmaxf(g_amax, fmaxf(fabsf(qf1.x), fabsf(qf1.y)));
        }

        if (xr != nullptr) {
            *reinterpret_cast<uint4*>(xr + col)     = x0;
            *reinterpret_cast<uint4*>(xr + col + 8) = x1;
        }
    }

    if (has_pq) {
        __syncthreads();
        const float row_amax = block_reduce_max_m6<N_WARPS>(g_amax, tid, sh_red);
        const float clamped  = fmaxf(row_amax, 1e-12f);
        const float gs       = __fdiv_rn(2688.0f, clamped);
        if (tid == 0) {
            X_s2[t] = (row_amax > 0.0f) ? __fdiv_rn(clamped, 2688.0f) : 0.0f;
        }
        if (active) {
            uint2 q;
            uint8_t s;
            quantize_g16_1term_m6(vf, g_amax, gs, q, s);
            const size_t g_idx = static_cast<size_t>(t) * static_cast<size_t>(H >> 4) + static_cast<size_t>(tid);
            reinterpret_cast<uint2*>(X_q4)[g_idx] = q;
            X_s1[g_idx]                           = s;
        }
    }
}

// Loop fallback for arbitrary H > 8192 (H % 16 == 0)
static __global__ __launch_bounds__(256, 2)
void post_norm_res_pre_norm_prequant_1t_m6_loop_kernel(
    __nv_bfloat16*       __restrict__ H_res,
    const __nv_bfloat16* __restrict__ sub_out,
    const float*         __restrict__ post_w,
    const float*         __restrict__ pre_w,
    __nv_bfloat16*       __restrict__ X_next,
    uint32_t*            __restrict__ X_q4,
    uint8_t*             __restrict__ X_s1,
    float*               __restrict__ X_s2,
    __nv_bfloat16*       __restrict__ tap_dst,
    int T, int H, int tap_slot, int n_taps,
    float post_eps, float pre_eps
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid   = threadIdx.x;
    const int n_g16 = H >> 4;

    __nv_bfloat16*       hr = H_res   + static_cast<size_t>(t) * H;
    const __nv_bfloat16* sr = sub_out + static_cast<size_t>(t) * H;
    __nv_bfloat16*       xr = (X_next != nullptr) ? (X_next + static_cast<size_t>(t) * H) : nullptr;
    __nv_bfloat16*       tr = nullptr;
    if (tap_dst != nullptr) {
        tr = (tap_slot >= 0 && n_taps > 0)
                 ? (tap_dst + (static_cast<size_t>(t) * n_taps + tap_slot) * H)
                 : (tap_dst + static_cast<size_t>(t) * H);
    }

    const bool has_post = (post_w != nullptr);
    const bool has_pq   = (X_q4 != nullptr);
    const bool has_pre  = (pre_w != nullptr) && (xr != nullptr || has_pq);

    __shared__ alignas(16) float sh_red[8];

    float inv_post = 1.0f;
    if (has_post) {
        float ss_post = 0.0f;
        for (int g = tid; g < n_g16; g += 256) {
            const int col = g * 16;
            const uint4 s0 = ld_global_nc_u4_m6(sr + col);
            const uint4 s1 = ld_global_nc_u4_m6(sr + col + 8);
            const auto* sv0 = reinterpret_cast<const __nv_bfloat162*>(&s0);
            const auto* sv1 = reinterpret_cast<const __nv_bfloat162*>(&s1);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f0 = __bfloat1622float2(sv0[p]);
                const float2 f1 = __bfloat1622float2(sv1[p]);
                ss_post = fmaf(f0.x, f0.x, ss_post); ss_post = fmaf(f0.y, f0.y, ss_post);
                ss_post = fmaf(f1.x, f1.x, ss_post); ss_post = fmaf(f1.y, f1.y, ss_post);
            }
        }
        const float sum_post = block_reduce_sum_m6<8>(ss_post, tid, sh_red);
        inv_post = rsqrtf(sum_post / static_cast<float>(H) + post_eps);
    }

    float ss_pre = 0.0f;
    for (int g = tid; g < n_g16; g += 256) {
        const int col = g * 16;
        const uint4 s0 = ld_global_nc_u4_m6(sr + col);
        const uint4 s1 = ld_global_nc_u4_m6(sr + col + 8);
        const uint4 h0 = *reinterpret_cast<const uint4*>(hr + col);
        const uint4 h1 = *reinterpret_cast<const uint4*>(hr + col + 8);
        const auto* sv0 = reinterpret_cast<const __nv_bfloat162*>(&s0);
        const auto* sv1 = reinterpret_cast<const __nv_bfloat162*>(&s1);
        const auto* hv0 = reinterpret_cast<const __nv_bfloat162*>(&h0);
        const auto* hv1 = reinterpret_cast<const __nv_bfloat162*>(&h1);
        uint4 nh0, nh1;
        auto* nv0 = reinterpret_cast<__nv_bfloat162*>(&nh0);
        auto* nv1 = reinterpret_cast<__nv_bfloat162*>(&nh1);
        if (has_post) {
            const float4 pw0 = __ldg(reinterpret_cast<const float4*>(post_w + col));
            const float4 pw1 = __ldg(reinterpret_cast<const float4*>(post_w + col + 4));
            const float4 pw2 = __ldg(reinterpret_cast<const float4*>(post_w + col + 8));
            const float4 pw3 = __ldg(reinterpret_cast<const float4*>(post_w + col + 12));
            const float gw[16] = {
                pw0.x, pw0.y, pw0.z, pw0.w, pw1.x, pw1.y, pw1.z, pw1.w,
                pw2.x, pw2.y, pw2.z, pw2.w, pw3.x, pw3.y, pw3.z, pw3.w
            };
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf = __bfloat1622float2(hv0[p]);
                const float2 sf = __bfloat1622float2(sv0[p]);
                const float2 ns = __bfloat1622float2(__floats2bfloat162_rn(
                    sf.x * inv_post * gw[p * 2], sf.y * inv_post * gw[p * 2 + 1]));
                const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + ns.x, hf.y + ns.y);
                nv0[p] = nh;
                if (has_pre) { const float2 rf = __bfloat1622float2(nh); ss_pre = fmaf(rf.x, rf.x, ss_pre); ss_pre = fmaf(rf.y, rf.y, ss_pre); }
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf = __bfloat1622float2(hv1[p]);
                const float2 sf = __bfloat1622float2(sv1[p]);
                const float2 ns = __bfloat1622float2(__floats2bfloat162_rn(
                    sf.x * inv_post * gw[8 + p * 2], sf.y * inv_post * gw[8 + p * 2 + 1]));
                const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + ns.x, hf.y + ns.y);
                nv1[p] = nh;
                if (has_pre) { const float2 rf = __bfloat1622float2(nh); ss_pre = fmaf(rf.x, rf.x, ss_pre); ss_pre = fmaf(rf.y, rf.y, ss_pre); }
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf0 = __bfloat1622float2(hv0[p]);
                const float2 sf0 = __bfloat1622float2(sv0[p]);
                const __nv_bfloat162 n0 = __floats2bfloat162_rn(hf0.x + sf0.x, hf0.y + sf0.y);
                nv0[p] = n0;
                const float2 hf1 = __bfloat1622float2(hv1[p]);
                const float2 sf1 = __bfloat1622float2(sv1[p]);
                const __nv_bfloat162 n1 = __floats2bfloat162_rn(hf1.x + sf1.x, hf1.y + sf1.y);
                nv1[p] = n1;
                if (has_pre) {
                    const float2 r0 = __bfloat1622float2(n0);
                    const float2 r1 = __bfloat1622float2(n1);
                    ss_pre = fmaf(r0.x, r0.x, ss_pre); ss_pre = fmaf(r0.y, r0.y, ss_pre);
                    ss_pre = fmaf(r1.x, r1.x, ss_pre); ss_pre = fmaf(r1.y, r1.y, ss_pre);
                }
            }
        }
        *reinterpret_cast<uint4*>(hr + col)     = nh0;
        *reinterpret_cast<uint4*>(hr + col + 8) = nh1;
        if (tr != nullptr) {
            *reinterpret_cast<uint4*>(tr + col)     = nh0;
            *reinterpret_cast<uint4*>(tr + col + 8) = nh1;
        }
    }

    if (!has_pre) return;

    __syncthreads();
    const float sum_pre = block_reduce_sum_m6<8>(ss_pre, tid, sh_red);
    const float inv_pre = rsqrtf(sum_pre / static_cast<float>(H) + pre_eps);

    float local_max = 0.0f;
    for (int g = tid; g < n_g16; g += 256) {
        const int col = g * 16;
        const uint4 nh0 = *reinterpret_cast<const uint4*>(hr + col);
        const uint4 nh1 = *reinterpret_cast<const uint4*>(hr + col + 8);
        const auto* nv0 = reinterpret_cast<const __nv_bfloat162*>(&nh0);
        const auto* nv1 = reinterpret_cast<const __nv_bfloat162*>(&nh1);
        const float4 rw0 = __ldg(reinterpret_cast<const float4*>(pre_w + col));
        const float4 rw1 = __ldg(reinterpret_cast<const float4*>(pre_w + col + 4));
        const float4 rw2 = __ldg(reinterpret_cast<const float4*>(pre_w + col + 8));
        const float4 rw3 = __ldg(reinterpret_cast<const float4*>(pre_w + col + 12));
        const float gw[16] = {
            rw0.x, rw0.y, rw0.z, rw0.w, rw1.x, rw1.y, rw1.z, rw1.w,
            rw2.x, rw2.y, rw2.z, rw2.w, rw3.x, rw3.y, rw3.z, rw3.w
        };
        uint4 x0, x1;
        auto* xv0 = reinterpret_cast<__nv_bfloat162*>(&x0);
        auto* xv1 = reinterpret_cast<__nv_bfloat162*>(&x1);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f0 = __bfloat1622float2(nv0[p]);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(
                f0.x * inv_pre * gw[p * 2], f0.y * inv_pre * gw[p * 2 + 1]);
            xv0[p] = b0;
            const float2 qf0 = __bfloat1622float2(b0);
            local_max = fmaxf(local_max, fmaxf(fabsf(qf0.x), fabsf(qf0.y)));
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f1 = __bfloat1622float2(nv1[p]);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(
                f1.x * inv_pre * gw[8 + p * 2], f1.y * inv_pre * gw[8 + p * 2 + 1]);
            xv1[p] = b1;
            const float2 qf1 = __bfloat1622float2(b1);
            local_max = fmaxf(local_max, fmaxf(fabsf(qf1.x), fabsf(qf1.y)));
        }
        if (xr != nullptr) {
            *reinterpret_cast<uint4*>(xr + col)     = x0;
            *reinterpret_cast<uint4*>(xr + col + 8) = x1;
        }
    }

    if (!has_pq) return;

    __syncthreads();
    const float row_amax = block_reduce_max_m6<8>(local_max, tid, sh_red);
    const float clamped  = fmaxf(row_amax, 1e-12f);
    const float gs       = __fdiv_rn(2688.0f, clamped);
    if (tid == 0) {
        X_s2[t] = (row_amax > 0.0f) ? __fdiv_rn(clamped, 2688.0f) : 0.0f;
    }

    for (int g = tid; g < n_g16; g += 256) {
        const int col = g * 16;
        const uint4 nh0 = *reinterpret_cast<const uint4*>(hr + col);
        const uint4 nh1 = *reinterpret_cast<const uint4*>(hr + col + 8);
        const auto* nv0 = reinterpret_cast<const __nv_bfloat162*>(&nh0);
        const auto* nv1 = reinterpret_cast<const __nv_bfloat162*>(&nh1);
        const float4 rw0 = __ldg(reinterpret_cast<const float4*>(pre_w + col));
        const float4 rw1 = __ldg(reinterpret_cast<const float4*>(pre_w + col + 4));
        const float4 rw2 = __ldg(reinterpret_cast<const float4*>(pre_w + col + 8));
        const float4 rw3 = __ldg(reinterpret_cast<const float4*>(pre_w + col + 12));
        const float gw[16] = {
            rw0.x, rw0.y, rw0.z, rw0.w, rw1.x, rw1.y, rw1.z, rw1.w,
            rw2.x, rw2.y, rw2.z, rw2.w, rw3.x, rw3.y, rw3.z, rw3.w
        };
        float vf[16];
        float g_amax = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f0 = __bfloat1622float2(nv0[p]);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(
                f0.x * inv_pre * gw[p * 2], f0.y * inv_pre * gw[p * 2 + 1]);
            const float2 qf0 = __bfloat1622float2(b0);
            vf[p * 2 + 0] = qf0.x; vf[p * 2 + 1] = qf0.y;
            g_amax = fmaxf(g_amax, fmaxf(fabsf(qf0.x), fabsf(qf0.y)));
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f1 = __bfloat1622float2(nv1[p]);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(
                f1.x * inv_pre * gw[8 + p * 2], f1.y * inv_pre * gw[8 + p * 2 + 1]);
            const float2 qf1 = __bfloat1622float2(b1);
            vf[8 + p * 2 + 0] = qf1.x; vf[8 + p * 2 + 1] = qf1.y;
            g_amax = fmaxf(g_amax, fmaxf(fabsf(qf1.x), fabsf(qf1.y)));
        }
        uint2 q;
        uint8_t s;
        quantize_g16_1term_m6(vf, g_amax, gs, q, s);
        const size_t g_idx = static_cast<size_t>(t) * static_cast<size_t>(n_g16) + static_cast<size_t>(g);
        reinterpret_cast<uint2*>(X_q4)[g_idx] = q;
        X_s1[g_idx]                           = s;
    }
}

// ============================================================================
// Fused Packed SwiGLU (`silu(gate) * up`) + QAT 1-Term NVFP4 Prequant
//   - Single HBM read of `gate_up[T, 2*I]` via <= 48 KiB dynamic SMEM cache (`I <= 24576`,
//     Muse `I=19968` -> `39,936 B`, 2 CTAs/SM, 0 `cudaFuncSetAttribute` needed!)
//   - 2-pass fallback for `I > 24576`.
// ============================================================================
static __global__ __launch_bounds__(512, 2)
void swiglu_packed_prequant_1t_m6_smem_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [T, 2*I]
    __nv_bfloat16*       __restrict__ out,     // [T, I], optional (nullptr skips BF16 write!)
    uint32_t*            __restrict__ X_q4,    // [T, I/8], optional
    uint8_t*             __restrict__ X_s1,    // [T, I/16]
    float*               __restrict__ X_s2,    // [T]
    int T, int I
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid   = threadIdx.x;
    const int n_g16 = I >> 4;
    const bool has_pq = (X_q4 != nullptr);

    extern __shared__ __align__(16) uint4 sh_mid[]; // [2 * n_g16] uint4 = I * 2 B (<= 48 KiB!)
    __shared__ alignas(16) float sh_max[16];

    const size_t row_base = static_cast<size_t>(t) * static_cast<size_t>(2 * I);
    float local_max = 0.0f;

    for (int g = tid; g < n_g16; g += 512) {
        const int col = g * 16;
        const uint4 g0 = ld_global_nc_u4_m6(gate_up + row_base + col);
        const uint4 g1 = ld_global_nc_u4_m6(gate_up + row_base + col + 8);
        const uint4 u0 = ld_global_nc_u4_m6(gate_up + row_base + I + col);
        const uint4 u1 = ld_global_nc_u4_m6(gate_up + row_base + I + col + 8);

        const auto* gv0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
        const auto* gv1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
        const auto* uv0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const auto* uv1 = reinterpret_cast<const __nv_bfloat162*>(&u1);

        uint4 o0, o1;
        auto* ov0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        auto* ov1 = reinterpret_cast<__nv_bfloat162*>(&o1);

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 gf = __bfloat1622float2(gv0[p]);
            const float2 uf = __bfloat1622float2(uv0[p]);
            const __nv_bfloat162 ob = __floats2bfloat162_rn(
                (gf.x / (1.0f + __expf(-gf.x))) * uf.x,
                (gf.y / (1.0f + __expf(-gf.y))) * uf.y);
            ov0[p] = ob;
            const float2 qf = __bfloat1622float2(ob);
            local_max = fmaxf(local_max, fmaxf(fabsf(qf.x), fabsf(qf.y)));
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 gf = __bfloat1622float2(gv1[p]);
            const float2 uf = __bfloat1622float2(uv1[p]);
            const __nv_bfloat162 ob = __floats2bfloat162_rn(
                (gf.x / (1.0f + __expf(-gf.x))) * uf.x,
                (gf.y / (1.0f + __expf(-gf.y))) * uf.y);
            ov1[p] = ob;
            const float2 qf = __bfloat1622float2(ob);
            local_max = fmaxf(local_max, fmaxf(fabsf(qf.x), fabsf(qf.y)));
        }

        if (out != nullptr) {
            const size_t obase = static_cast<size_t>(t) * I + col;
            *reinterpret_cast<uint4*>(out + obase)     = o0;
            *reinterpret_cast<uint4*>(out + obase + 8) = o1;
        }
        if (has_pq) {
            sh_mid[g * 2 + 0] = o0;
            sh_mid[g * 2 + 1] = o1;
        }
    }

    if (!has_pq) return;

    const float row_amax = block_reduce_max_m6<16>(local_max, tid, sh_max);
    const float clamped  = fmaxf(row_amax, 1e-12f);
    const float gs       = __fdiv_rn(2688.0f, clamped);
    if (tid == 0) {
        X_s2[t] = (row_amax > 0.0f) ? __fdiv_rn(clamped, 2688.0f) : 0.0f;
    }

    for (int g = tid; g < n_g16; g += 512) {
        const uint4 o0 = sh_mid[g * 2 + 0];
        const uint4 o1 = sh_mid[g * 2 + 1];
        const auto* ov0 = reinterpret_cast<const __nv_bfloat162*>(&o0);
        const auto* ov1 = reinterpret_cast<const __nv_bfloat162*>(&o1);
        float vf[16];
        float g_amax = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f0 = __bfloat1622float2(ov0[p]);
            const float2 f1 = __bfloat1622float2(ov1[p]);
            vf[p * 2 + 0]     = f0.x;
            vf[p * 2 + 1]     = f0.y;
            vf[8 + p * 2 + 0] = f1.x;
            vf[8 + p * 2 + 1] = f1.y;
            g_amax = fmaxf(g_amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
        uint2 q;
        uint8_t s;
        quantize_g16_1term_m6(vf, g_amax, gs, q, s);
        const size_t g_idx = static_cast<size_t>(t) * static_cast<size_t>(n_g16) + static_cast<size_t>(g);
        reinterpret_cast<uint2*>(X_q4)[g_idx] = q;
        X_s1[g_idx]                           = s;
    }
}

static __global__ __launch_bounds__(256, 4)
void swiglu_packed_prequant_1t_m6_loop_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16*       __restrict__ out,
    uint32_t*            __restrict__ X_q4,
    uint8_t*             __restrict__ X_s1,
    float*               __restrict__ X_s2,
    int T, int I
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid   = threadIdx.x;
    const int n_g16 = I >> 4;
    const bool has_pq = (X_q4 != nullptr);
    const size_t row_base = static_cast<size_t>(t) * static_cast<size_t>(2 * I);

    float local_max = 0.0f;
    for (int g = tid; g < n_g16; g += 256) {
        const int col = g * 16;
        const uint4 g0 = ld_global_nc_u4_m6(gate_up + row_base + col);
        const uint4 g1 = ld_global_nc_u4_m6(gate_up + row_base + col + 8);
        const uint4 u0 = ld_global_nc_u4_m6(gate_up + row_base + I + col);
        const uint4 u1 = ld_global_nc_u4_m6(gate_up + row_base + I + col + 8);
        const auto* gv0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
        const auto* gv1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
        const auto* uv0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const auto* uv1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        uint4 o0, o1;
        auto* ov0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        auto* ov1 = reinterpret_cast<__nv_bfloat162*>(&o1);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 gf = __bfloat1622float2(gv0[p]);
            const float2 uf = __bfloat1622float2(uv0[p]);
            const __nv_bfloat162 ob = __floats2bfloat162_rn(
                (gf.x / (1.0f + __expf(-gf.x))) * uf.x, (gf.y / (1.0f + __expf(-gf.y))) * uf.y);
            ov0[p] = ob;
            const float2 qf = __bfloat1622float2(ob);
            local_max = fmaxf(local_max, fmaxf(fabsf(qf.x), fabsf(qf.y)));
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 gf = __bfloat1622float2(gv1[p]);
            const float2 uf = __bfloat1622float2(uv1[p]);
            const __nv_bfloat162 ob = __floats2bfloat162_rn(
                (gf.x / (1.0f + __expf(-gf.x))) * uf.x, (gf.y / (1.0f + __expf(-gf.y))) * uf.y);
            ov1[p] = ob;
            const float2 qf = __bfloat1622float2(ob);
            local_max = fmaxf(local_max, fmaxf(fabsf(qf.x), fabsf(qf.y)));
        }
        if (out != nullptr) {
            const size_t obase = static_cast<size_t>(t) * I + col;
            *reinterpret_cast<uint4*>(out + obase)     = o0;
            *reinterpret_cast<uint4*>(out + obase + 8) = o1;
        }
    }

    if (!has_pq) return;

    __shared__ alignas(16) float sh_max[8];
    const float row_amax = block_reduce_max_m6<8>(local_max, tid, sh_max);
    const float clamped  = fmaxf(row_amax, 1e-12f);
    const float gs       = __fdiv_rn(2688.0f, clamped);
    if (tid == 0) {
        X_s2[t] = (row_amax > 0.0f) ? __fdiv_rn(clamped, 2688.0f) : 0.0f;
    }

    for (int g = tid; g < n_g16; g += 256) {
        const int col = g * 16;
        const uint4 g0 = ld_global_nc_u4_m6(gate_up + row_base + col);
        const uint4 g1 = ld_global_nc_u4_m6(gate_up + row_base + col + 8);
        const uint4 u0 = ld_global_nc_u4_m6(gate_up + row_base + I + col);
        const uint4 u1 = ld_global_nc_u4_m6(gate_up + row_base + I + col + 8);
        const auto* gv0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
        const auto* gv1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
        const auto* uv0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const auto* uv1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        float vf[16];
        float g_amax = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 gf = __bfloat1622float2(gv0[p]);
            const float2 uf = __bfloat1622float2(uv0[p]);
            const __nv_bfloat162 ob = __floats2bfloat162_rn(
                (gf.x / (1.0f + __expf(-gf.x))) * uf.x, (gf.y / (1.0f + __expf(-gf.y))) * uf.y);
            const float2 qf = __bfloat1622float2(ob);
            vf[p * 2 + 0] = qf.x; vf[p * 2 + 1] = qf.y;
            g_amax = fmaxf(g_amax, fmaxf(fabsf(qf.x), fabsf(qf.y)));
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 gf = __bfloat1622float2(gv1[p]);
            const float2 uf = __bfloat1622float2(uv1[p]);
            const __nv_bfloat162 ob = __floats2bfloat162_rn(
                (gf.x / (1.0f + __expf(-gf.x))) * uf.x, (gf.y / (1.0f + __expf(-gf.y))) * uf.y);
            const float2 qf = __bfloat1622float2(ob);
            vf[8 + p * 2 + 0] = qf.x; vf[8 + p * 2 + 1] = qf.y;
            g_amax = fmaxf(g_amax, fmaxf(fabsf(qf.x), fabsf(qf.y)));
        }
        uint2 q;
        uint8_t s;
        quantize_g16_1term_m6(vf, g_amax, gs, q, s);
        const size_t g_idx = static_cast<size_t>(t) * static_cast<size_t>(n_g16) + static_cast<size_t>(g);
        reinterpret_cast<uint2*>(X_q4)[g_idx] = q;
        X_s1[g_idx]                           = s;
    }
}

// ============================================================================
// M6 Primary Kernel: Warp-Specialized 2D TMA 1-Term W4A4 GEMM
//   - Tile: BM=256 x BN=128 x BK=128, 3 Data Stages + 2 Scale Stages (32B/row = K512)
//   - Dynamic SMEM: 98,560 B (96.25 KiB <= 101,376 B sm_120a limit!)
//   - 384 Threads: 128 Producer (`setmaxnreg.dec 40`) + 256 Consumer (`setmaxnreg.inc 232`)
//   - Zero global loads in consumer K-loop -> 0B spills, 0 [R+UR] SASS!
// ============================================================================
static __global__ __launch_bounds__(384, 1)
void nvfp4_tma_prefill_m6_bm256_bn128_bk128_3s_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const __grid_constant__ CUtensorMap tmap_sa,
    const __grid_constant__ CUtensorMap tmap_sb,
    const float*   __restrict__ X_s2, // [M] per-token decode scale (max(row_amax,1e-12)/2688.0)
    const float*   __restrict__ W_s2, // [1] per-tensor weight global scale (nullable -> 1.0f)
    __nv_bfloat16* __restrict__ Y,    // [M, N] BF16
    int M, int N, int K
) {
    struct alignas(128) ShMemM6 {
        union alignas(128) {
            struct {
                alignas(128) uint32_t a[3][256][16];  // 49,152 B (16,384 B / stage, SWIZZLE_64B)
                alignas(128) uint32_t b[3][128][16];  // 24,576 B ( 8,192 B / stage, SWIZZLE_64B)
                alignas(128) uint32_t sa[2][256][8];  // 16,384 B ( 8,192 B / stage, 32B/row = K512)
                alignas(128) uint32_t sb[2][128][8];  //  8,192 B ( 4,096 B / stage, 32B/row = K512)
            } k;                                      // 98,304 B
            alignas(128) __nv_bfloat16 y[128][136];   // 34,816 B (2-pass consumer epilogue)
        } u;
        alignas(128) uint64_t mbar_data_full[3];      // 24 B
        uint64_t              mbar_data_empty[3];     // 24 B
        uint64_t              mbar_scale_full[2];     // 16 B
        uint64_t              mbar_scale_empty[2];    // 16 B
        uint64_t              mbar_pad[6];            // pad to 128 B
    };
    static_assert(sizeof(ShMemM6) == 98432ULL, "ShMemM6 exact size check");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    ShMemM6& sh = *reinterpret_cast<ShMemM6*>(smem_raw);

    int n_idx, m_idx;
    l2_swizzle_m6<16>(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                      static_cast<int>(gridDim.x), static_cast<int>(gridDim.y),
                      n_idx, m_idx);
    const int m_block = m_idx * 256;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int n_k128 = K >> 7;

    // 1) Initialize all 10 mbarriers on thread 0 + async proxy fence + CTA-wide barrier
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            mbarrier_init_m6(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_data_full[s])), 1u);
            mbarrier_init_m6(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_data_empty[s])), 8u);
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            mbarrier_init_m6(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_scale_full[s])), 1u);
            mbarrier_init_m6(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_scale_empty[s])), 8u);
        }
        fence_mbarrier_init_m6();
    }
    __syncthreads();

    // 2) Warp-Specialized Split: Warpgroup 0 (128T) = TMA Producer | Warpgroups 1+2 (256T) = MMA Consumers
    if (warp < 4) {
        setmaxnreg_dec_m6<40>();

        if (warp == 0 && elect_one_sync_m6()) {
            const uint32_t a_s0     = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.a[0][0][0]));
            const uint32_t b_s0     = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.b[0][0][0]));
            const uint32_t sa_s0    = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sa[0][0][0]));
            const uint32_t sb_s0    = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sb[0][0][0]));
            const uint32_t df_base  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_data_full[0]));
            const uint32_t de_base  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_data_empty[0]));
            const uint32_t sf_base  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_scale_full[0]));
            const uint32_t se_base  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_scale_empty[0]));

            constexpr uint32_t kDataTxBytes  = 16384u + 8192u; // 24,576 B
            constexpr uint32_t kScaleTxBytes = 8192u + 4096u;  // 12,288 B

            int ds = 0;
            uint32_t d_empty_phase = 1u;
            int ss = 0;
            uint32_t s_empty_phase = 1u;

            #pragma unroll 1
            for (int k128 = 0; k128 < n_k128; ++k128) {
                if ((k128 & 3) == 0) {
                    const uint32_t se_addr = se_base + static_cast<uint32_t>(ss << 3);
                    const uint32_t sf_addr = sf_base + static_cast<uint32_t>(ss << 3);
                    mbarrier_wait_parity_m6(se_addr, s_empty_phase);
                    mbarrier_arrive_expect_tx_m6(sf_addr, kScaleTxBytes);
                    const int32_t k_s_byte = (k128 >> 2) << 5; // k512 * 32 bytes
                    tma_load_2d_m6(sa_s0 + static_cast<uint32_t>(ss << 13), &tmap_sa, k_s_byte, m_block, sf_addr);
                    tma_load_2d_m6(sb_s0 + static_cast<uint32_t>(ss << 12), &tmap_sb, k_s_byte, n_block, sf_addr);
                    ss ^= 1;
                    if (ss == 0) s_empty_phase ^= 1u;
                }

                const uint32_t de_addr = de_base + static_cast<uint32_t>(ds << 3);
                const uint32_t df_addr = df_base + static_cast<uint32_t>(ds << 3);
                mbarrier_wait_parity_m6(de_addr, d_empty_phase);
                mbarrier_arrive_expect_tx_m6(df_addr, kDataTxBytes);
                const int32_t k_d_byte = k128 << 6; // k128 * 64 bytes
                tma_load_2d_m6(a_s0 + static_cast<uint32_t>(ds * 16384), &tmap_a, k_d_byte, m_block, df_addr);
                tma_load_2d_m6(b_s0 + static_cast<uint32_t>(ds * 8192),  &tmap_b, k_d_byte, n_block, df_addr);

                ++ds;
                if (ds == 3) {
                    ds = 0;
                    d_empty_phase ^= 1u;
                }
            }
        }
        return;
    }

    // 3) MMA Consumer Warpgroups (Warps 4..11 = 8 warps = 256 threads)
    setmaxnreg_inc_m6<232>();

    const int c_tid  = tid - 128;      // 0..255
    const int c_warp = c_tid >> 5;     // 0..7
    const int lane   = c_tid & 31;     // 0..31
    const int wm     = c_warp >> 1;    // 0..3 -> 64 rows/warp (mi = 0..3)
    const int wn     = c_warp & 1;     // 0..1 -> 64 cols/warp (ni = 0..7)
    const int g      = lane >> 2;      // 0..7
    const int t      = lane & 3;       // 0..3

    float dd[4][8][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            dd[mi][ni][0] = 0.0f;
            dd[mi][ni][1] = 0.0f;
            dd[mi][ni][2] = 0.0f;
            dd[mi][ni][3] = 0.0f;
        }
    }

    const int m_wbase   = wm * 64;
    const int n_wbase   = wn * 64;
    const int a_row0    = m_wbase + (lane & 15);
    const int a_sub     = (lane >> 4) << 2;
    const int a_sw      = ((a_row0 >> 1) & 3) << 2;
    const int b_row0    = n_wbase + ((lane >> 4) << 3) + (lane & 7);
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_sw      = ((b_row0 >> 1) & 3) << 2;
    const int sa_row0   = m_wbase + g + ((t & 1) << 3);
    const int sb_row0   = n_wbase + g;

    // Only 6 base SMEM addresses cover ALL (ds, ss, sub_k, kh, mi, ni2) via constant immediates!
    const uint32_t a_s0_k0  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.a[0][a_row0][a_sub ^ a_sw]));
    const uint32_t a_s0_k1  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.a[0][a_row0][(8 + a_sub) ^ a_sw]));
    const uint32_t b_s0_k0  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.b[0][b_row0][b_sub ^ b_sw]));
    const uint32_t b_s0_k1  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.b[0][b_row0][(8 + b_sub) ^ b_sw]));
    const uint32_t sa_s0    = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sa[0][sa_row0][0]));
    const uint32_t sb_s0    = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sb[0][sb_row0][0]));

    const uint32_t df_base  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_data_full[0]));
    const uint32_t de_base  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_data_empty[0]));
    const uint32_t sf_base  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_scale_full[0]));
    const uint32_t se_base  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_scale_empty[0]));

    int ds = 0;
    uint32_t d_full_phase = 0u;
    int ss = 0;
    uint32_t s_full_phase = 0u;

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; ++k128) {
        const int sub_k = k128 & 3;
        if (sub_k == 0) {
            mbarrier_wait_parity_m6(sf_base + static_cast<uint32_t>(ss << 3), s_full_phase);
        }
        mbarrier_wait_parity_m6(df_base + static_cast<uint32_t>(ds << 3), d_full_phase);

        const uint32_t a_k0_cur = a_s0_k0 + static_cast<uint32_t>(ds * 16384);
        const uint32_t a_k1_cur = a_s0_k1 + static_cast<uint32_t>(ds * 16384);
        const uint32_t b_k0_cur = b_s0_k0 + static_cast<uint32_t>(ds * 8192);
        const uint32_t b_k1_cur = b_s0_k1 + static_cast<uint32_t>(ds * 8192);
        const uint32_t sa_cur   = sa_s0   + static_cast<uint32_t>(ss << 13) + static_cast<uint32_t>(sub_k << 3);
        const uint32_t sb_cur   = sb_s0   + static_cast<uint32_t>(ss << 12) + static_cast<uint32_t>(sub_k << 3);

        uint32_t a[4][4];
        uint32_t sa[4];
        uint32_t b_buf[2][2][2];
        uint32_t sb_buf[2][2];

        // kh = 0: load all 4 A-tiles + first B-pair
        ldmatrix_x4_imm_m6<0u>(a[0], a_k0_cur);    sa[0] = lds_u32_imm_m6<0u>(sa_cur);
        ldmatrix_x4_imm_m6<1024u>(a[1], a_k0_cur); sa[1] = lds_u32_imm_m6<512u>(sa_cur);
        ldmatrix_x4_imm_m6<2048u>(a[2], a_k0_cur); sa[2] = lds_u32_imm_m6<1024u>(sa_cur);
        ldmatrix_x4_imm_m6<3072u>(a[3], a_k0_cur); sa[3] = lds_u32_imm_m6<1536u>(sa_cur);

        ldmatrix_x4_pair_imm_m6<0u>(b_buf[0][0], b_buf[0][1], b_k0_cur);
        sb_buf[0][0] = lds_u32_imm_m6<0u>(sb_cur);
        sb_buf[0][1] = lds_u32_imm_m6<256u>(sb_cur);

        // ni2 = 0 (prefetch ni2 = 1)
        ldmatrix_x4_pair_imm_m6<1024u>(b_buf[1][0], b_buf[1][1], b_k0_cur);
        sb_buf[1][0] = lds_u32_imm_m6<512u>(sb_cur);
        sb_buf[1][1] = lds_u32_imm_m6<768u>(sb_cur);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64_m6(dd[mi][0], a[mi], b_buf[0][0], sa[mi], sb_buf[0][0]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64_m6(dd[mi][1], a[mi], b_buf[0][1], sa[mi], sb_buf[0][1]);

        // ni2 = 1 (prefetch ni2 = 2)
        ldmatrix_x4_pair_imm_m6<2048u>(b_buf[0][0], b_buf[0][1], b_k0_cur);
        sb_buf[0][0] = lds_u32_imm_m6<1024u>(sb_cur);
        sb_buf[0][1] = lds_u32_imm_m6<1280u>(sb_cur);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64_m6(dd[mi][2], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64_m6(dd[mi][3], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);

        // ni2 = 2 (prefetch ni2 = 3)
        ldmatrix_x4_pair_imm_m6<3072u>(b_buf[1][0], b_buf[1][1], b_k0_cur);
        sb_buf[1][0] = lds_u32_imm_m6<1536u>(sb_cur);
        sb_buf[1][1] = lds_u32_imm_m6<1792u>(sb_cur);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64_m6(dd[mi][4], a[mi], b_buf[0][0], sa[mi], sb_buf[0][0]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64_m6(dd[mi][5], a[mi], b_buf[0][1], sa[mi], sb_buf[0][1]);

        // ni2 = 3 (overlap kh=1 B-pair 0 + A-tiles!)
        ldmatrix_x4_pair_imm_m6<0u>(b_buf[0][0], b_buf[0][1], b_k1_cur);
        sb_buf[0][0] = lds_u32_imm_m6<4u>(sb_cur);
        sb_buf[0][1] = lds_u32_imm_m6<260u>(sb_cur);

        mma_nvfp4_m16n8k64_m6(dd[0][6], a[0], b_buf[1][0], sa[0], sb_buf[1][0]);
        mma_nvfp4_m16n8k64_m6(dd[0][7], a[0], b_buf[1][1], sa[0], sb_buf[1][1]);
        ldmatrix_x4_imm_m6<0u>(a[0], a_k1_cur);    sa[0] = lds_u32_imm_m6<4u>(sa_cur);

        mma_nvfp4_m16n8k64_m6(dd[1][6], a[1], b_buf[1][0], sa[1], sb_buf[1][0]);
        mma_nvfp4_m16n8k64_m6(dd[1][7], a[1], b_buf[1][1], sa[1], sb_buf[1][1]);
        ldmatrix_x4_imm_m6<1024u>(a[1], a_k1_cur); sa[1] = lds_u32_imm_m6<516u>(sa_cur);

        mma_nvfp4_m16n8k64_m6(dd[2][6], a[2], b_buf[1][0], sa[2], sb_buf[1][0]);
        mma_nvfp4_m16n8k64_m6(dd[2][7], a[2], b_buf[1][1], sa[2], sb_buf[1][1]);
        ldmatrix_x4_imm_m6<2048u>(a[2], a_k1_cur); sa[2] = lds_u32_imm_m6<1028u>(sa_cur);

        mma_nvfp4_m16n8k64_m6(dd[3][6], a[3], b_buf[1][0], sa[3], sb_buf[1][0]);
        mma_nvfp4_m16n8k64_m6(dd[3][7], a[3], b_buf[1][1], sa[3], sb_buf[1][1]);
        ldmatrix_x4_imm_m6<3072u>(a[3], a_k1_cur); sa[3] = lds_u32_imm_m6<1540u>(sa_cur);

        // kh = 1: ni2 = 0 (prefetch ni2 = 1)
        ldmatrix_x4_pair_imm_m6<1024u>(b_buf[1][0], b_buf[1][1], b_k1_cur);
        sb_buf[1][0] = lds_u32_imm_m6<516u>(sb_cur);
        sb_buf[1][1] = lds_u32_imm_m6<772u>(sb_cur);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64_m6(dd[mi][0], a[mi], b_buf[0][0], sa[mi], sb_buf[0][0]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64_m6(dd[mi][1], a[mi], b_buf[0][1], sa[mi], sb_buf[0][1]);

        // kh = 1: ni2 = 1 (prefetch ni2 = 2)
        ldmatrix_x4_pair_imm_m6<2048u>(b_buf[0][0], b_buf[0][1], b_k1_cur);
        sb_buf[0][0] = lds_u32_imm_m6<1028u>(sb_cur);
        sb_buf[0][1] = lds_u32_imm_m6<1284u>(sb_cur);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64_m6(dd[mi][2], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64_m6(dd[mi][3], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);

        // kh = 1: ni2 = 2 (prefetch ni2 = 3)
        ldmatrix_x4_pair_imm_m6<3072u>(b_buf[1][0], b_buf[1][1], b_k1_cur);
        sb_buf[1][0] = lds_u32_imm_m6<1540u>(sb_cur);
        sb_buf[1][1] = lds_u32_imm_m6<1796u>(sb_cur);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64_m6(dd[mi][4], a[mi], b_buf[0][0], sa[mi], sb_buf[0][0]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64_m6(dd[mi][5], a[mi], b_buf[0][1], sa[mi], sb_buf[0][1]);

        // Release SMEM data stage IMMEDIATELY after final ldmatrix completes!
        __syncwarp();
        if (lane == 0) {
            mbarrier_arrive_m6(de_base + static_cast<uint32_t>(ds << 3));
            if (sub_k == 3 || (k128 + 1 == n_k128)) {
                mbarrier_arrive_m6(se_base + static_cast<uint32_t>(ss << 3));
            }
        }

        // kh = 1: ni2 = 3 (overlapped with producer TMA refill!)
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64_m6(dd[mi][6], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64_m6(dd[mi][7], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);

        ++ds;
        if (ds == 3) {
            ds = 0;
            d_full_phase ^= 1u;
        }
        if (sub_k == 3) {
            ss ^= 1;
            if (ss == 0) s_full_phase ^= 1u;
        }
    }

    // 4) Consumer-only 2-Pass Coalesced SMEM Epilogue (uses `bar.sync 1, 256`!)
    const float w_s2 = (W_s2 != nullptr) ? ld_global_nc_f32_m6(W_s2) : 1.0f;
    float row_sc0[4], row_sc1[4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int mg0 = m_block + m_wbase + mi * 16 + g;
        const int mg1 = mg0 + 8;
        row_sc0[mi] = ((mg0 < M) ? ld_global_nc_f32_m6(X_s2 + mg0) : 0.0f) * w_s2;
        row_sc1[mi] = ((mg1 < M) ? ld_global_nc_f32_m6(X_s2 + mg1) : 0.0f) * w_s2;
    }

    const bool n_aligned8 = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
    const int ep_r0 = c_tid >> 4;       // 0..15
    const int ep_c  = (c_tid & 15) * 8; // 0, 8, ..., 120

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        consumer_bar_sync_256_m6();
        if ((wm >> 1) == half) {
            const int local_wm = wm & 1;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0 = local_wm * 64 + mi * 16 + g;
                const int r1 = r0 + 8;
                const float sc0 = row_sc0[mi];
                const float sc1 = row_sc1[mi];
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int col = n_wbase + ni * 8 + t * 2;
                    *reinterpret_cast<__nv_bfloat162*>(&sh.u.y[r0][col]) =
                        __floats2bfloat162_rn(dd[mi][ni][0] * sc0, dd[mi][ni][1] * sc0);
                    *reinterpret_cast<__nv_bfloat162*>(&sh.u.y[r1][col]) =
                        __floats2bfloat162_rn(dd[mi][ni][2] * sc1, dd[mi][ni][3] * sc1);
                }
            }
        }
        consumer_bar_sync_256_m6();

        const int m_half = m_block + half * 128;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int lr = ep_r0 + p * 16;
            const int mg = m_half + lr;
            if (mg < M) {
                const int ng = n_block + ep_c;
                if (n_aligned8 && (ng + 8 <= N)) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&sh.u.y[lr][ep_c]);
                    st_global_cs_u4_m6(Y + static_cast<size_t>(mg) * N + ng, v);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (ng + j < N) Y[static_cast<size_t>(mg) * N + ng + j] = sh.u.y[lr][ep_c + j];
                    }
                }
            }
        }
    }
}

// ============================================================================
// M6 Graceful Fallback Kernel: Non-TMA 1-Term W4A4 `cp.async` GEMM
//   - Used when K % 256 != 0 (TMA scale stride not 16B aligned), W_s1 only 8B aligned,
//     or driver lacks cuTensorMapEncodeTiled.
//   - BM=64 x BN=128 x BK=128, 2-stage, 27.0 KiB static SMEM (<= 48 KiB, 0B spills!)
// ============================================================================
static __global__ __launch_bounds__(256, 2)
void nvfp4_prefill_m6_1t_fallback_bm64_bn128_bk128_kernel(
    const uint32_t* __restrict__ X_q4,
    const uint8_t*  __restrict__ X_s1,
    const float*    __restrict__ X_s2,
    const uint32_t* __restrict__ W_q4,
    const uint8_t*  __restrict__ W_s1,
    const float*    __restrict__ W_s2,
    __nv_bfloat16*  __restrict__ Y,
    int M, int N, int K
) {
    int n_idx, m_idx;
    l2_swizzle_m6<8>(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                     static_cast<int>(gridDim.x), static_cast<int>(gridDim.y),
                     n_idx, m_idx);
    const int m_block = m_idx * 64;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2; // 0..1 (32 rows/warp)
    const int wn   = warp & 3;  // 0..3 (32 cols/warp)
    const int g    = lane >> 2;
    const int t    = lane & 3;

    union alignas(16) ShMemFb {
        struct {
            alignas(16) uint32_t a[2][64][16];   //  8,192 B
            alignas(16) uint32_t b[2][128][16];  // 16,384 B
            alignas(16) uint32_t sa[2][64][2];   //  1,024 B
            alignas(16) uint32_t sb[2][128][2];  //  2,048 B
        } k;                                     // 27,648 B (27.0 KiB!)
        alignas(16) __nv_bfloat16 y[64][136];    // 17,408 B
    };
    __shared__ ShMemFb sh;

    float dd[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            dd[mi][ni][0] = dd[mi][ni][1] = dd[mi][ni][2] = dd[mi][ni][3] = 0.0f;

    const int k_u32    = K >> 3;
    const int k_s8     = K >> 7;
    const int n_k128   = k_s8;
    const int r64      = tid >> 2;
    const int c4       = (tid & 3) << 2;
    const int sw_c4    = c4 ^ (((r64 >> 1) & 3) << 2);
    const int mr0      = m_block + r64;
    const int nr0      = n_block + r64;
    const int nr1      = nr0 + 64;

    const uint64_t* X_s64 = reinterpret_cast<const uint64_t*>(X_s1);
    const uint64_t* W_s64 = reinterpret_cast<const uint64_t*>(W_s1);

    auto issue_stage = [&](int s, int k128) {
        const size_t ku = static_cast<size_t>(k128) << 4;
        cp_async_cg_16_l2_256b_pred_m6(
            &sh.k.a[s][r64][sw_c4],
            X_q4 + static_cast<size_t>(mr0 < M ? mr0 : 0) * k_u32 + c4 + ku,
            (mr0 < M) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred_m6(
            &sh.k.b[s][r64][sw_c4],
            W_q4 + static_cast<size_t>(nr0 < N ? nr0 : 0) * k_u32 + c4 + ku,
            (nr0 < N) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred_m6(
            &sh.k.b[s][64 + r64][sw_c4],
            W_q4 + static_cast<size_t>(nr1 < N ? nr1 : 0) * k_u32 + c4 + ku,
            (nr1 < N) ? 16 : 0);
        if (tid < 64) {
            const int am = m_block + tid;
            cp_async_ca_8_pred_m6(&sh.k.sa[s][tid][0], X_s64 + static_cast<size_t>(am < M ? am : 0) * k_s8 + k128, (am < M) ? 8 : 0);
        }
        if (tid < 128) {
            const int bn = n_block + tid;
            cp_async_ca_8_pred_m6(&sh.k.sb[s][tid][0], W_s64 + static_cast<size_t>(bn < N ? bn : 0) * k_s8 + k128, (bn < N) ? 8 : 0);
        }
        cp_async_commit_m6();
    };

    issue_stage(0, 0);
    cp_async_wait_m6<0>();
    __syncthreads();

    const int m_wbase   = wm * 32;
    const int n_wbase   = wn * 32;
    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int sa_off    = g + ((t & 1) << 3);

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; ++k128) {
        const int cur = k128 & 1;
        const int nxt = cur ^ 1;
        if (k128 + 1 < n_k128) issue_stage(nxt, k128 + 1);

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
                ldmatrix_x4_pair_imm_m6<0u>(b[ni0], b[ni0 + 1], ab);
                sb[ni0]     = sh.k.sb[cur][n_wbase + ni0 * 8 + g][kh];
                sb[ni0 + 1] = sh.k.sb[cur][n_wbase + (ni0 + 1) * 8 + g][kh];
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int a_lr = m_wbase + mi * 16 + (lane & 15);
                const int a_lc = (ko + a_sub) ^ (((a_lr >> 1) & 3) << 2);
                uint32_t a[4];
                const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.a[cur][a_lr][a_lc]));
                ldmatrix_x4_imm_m6<0u>(a, aa);
                const uint32_t sa = sh.k.sa[cur][m_wbase + mi * 16 + sa_off][kh];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_nvfp4_m16n8k64_m6(dd[mi][ni], a, b[ni], sa, sb[ni]);
                }
            }
        }

        if (k128 + 1 < n_k128) {
            cp_async_wait_m6<0>();
            __syncthreads();
        }
    }

    __syncthreads();
    const float w_s2 = (W_s2 != nullptr) ? ld_global_nc_f32_m6(W_s2) : 1.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_wbase + mi * 16 + g;
        const int r1 = r0 + 8;
        const int mg0 = m_block + r0;
        const int mg1 = m_block + r1;
        const float sc0 = ((mg0 < M) ? ld_global_nc_f32_m6(X_s2 + mg0) : 0.0f) * w_s2;
        const float sc1 = ((mg1 < M) ? ld_global_nc_f32_m6(X_s2 + mg1) : 0.0f) * w_s2;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n_wbase + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r0][col]) =
                __floats2bfloat162_rn(dd[mi][ni][0] * sc0, dd[mi][ni][1] * sc0);
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r1][col]) =
                __floats2bfloat162_rn(dd[mi][ni][2] * sc1, dd[mi][ni][3] * sc1);
        }
    }
    __syncthreads();

    const bool n_aligned8 = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
    const int ep_r0 = tid >> 4;
    const int ep_c  = (tid & 15) * 8;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int lr = ep_r0 + p * 16;
        const int mg = m_block + lr;
        if (mg < M) {
            const int ng = n_block + ep_c;
            if (n_aligned8 && (ng + 8 <= N)) {
                st_global_cs_u4_m6(Y + static_cast<size_t>(mg) * N + ng,
                                   *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]));
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (ng + j < N) Y[static_cast<size_t>(mg) * N + ng + j] = sh.y[lr][ep_c + j];
                }
            }
        }
    }
}

// ============================================================================
// Dynamic SMEM Configuration Helper (constexpr literal for dynamic SMEM audit!)
// ============================================================================
inline bool ensure_m6_smem_configured() {
    static std::atomic<int> state{-1}; // -1 = uninit, 0 = fail, 1 = ok
    const int cur = state.load(std::memory_order_acquire);
    if (cur >= 0) return cur != 0;

    constexpr size_t kSmemBytesM6TmaBm256 = 98432ULL; // 96.125 KiB <= 101,376 B sm_120a limit
    const cudaError_t err = cudaFuncSetAttribute(
        nvfp4_tma_prefill_m6_bm256_bn128_bk128_3s_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytesM6TmaBm256));
    const bool ok = (err == cudaSuccess);
    state.store(ok ? 1 : 0, std::memory_order_release);
    return ok;
}

} // namespace nvfp4_tma_m6_detail

// ============================================================================
// Public Host APIs (namespace optc::kernels)
// ============================================================================
inline size_t nvfp4_tma_m6_scratch_bytes(int max_T, int max_K) {
    return nvfp4_tma_m6_detail::scratch_bytes_1t(max_T, max_K);
}

inline void ensure_m6_smem_configured() {
    (void)nvfp4_tma_m6_detail::ensure_m6_smem_configured();
}

// Standalone QAT 1-term prequant (writes X_q4, X_s1, X_s2 into scratch_prequant)
inline bool launch_nvfp4_prequant_1term_m6(
    const __nv_bfloat16* X_bf16,
    int T, int K,
    void* scratch_prequant,
    size_t scratch_bytes,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || K <= 0 || (K & 15) != 0 || X_bf16 == nullptr || scratch_prequant == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(X_bf16) & 15u) != 0u) return false;
    nvfp4_tma_m6_detail::M6ScratchSlices sl{};
    if (!nvfp4_tma_m6_detail::partition_scratch_1t(scratch_prequant, scratch_bytes, T, K, sl)) return false;

    if (K <= 4096) {
        nvfp4_tma_m6_detail::nvfp4_prequant_1term_x_m6_regcache_kernel<256><<<T, 256, 0, stream>>>(
            X_bf16, sl.x_q4, sl.x_s1, sl.x_s2, T, K);
    } else if (K <= 8192) {
        nvfp4_tma_m6_detail::nvfp4_prequant_1term_x_m6_regcache_kernel<512><<<T, 512, 0, stream>>>(
            X_bf16, sl.x_q4, sl.x_s1, sl.x_s2, T, K);
    } else {
        nvfp4_tma_m6_detail::nvfp4_prequant_1term_x_m6_loop_kernel<<<T, 256, 0, stream>>>(
            X_bf16, sl.x_q4, sl.x_s1, sl.x_s2, T, K);
    }
    return true;
}

// M6 GEMM from already-populated QAT 1-Term NVFP4 `scratch_prequant`
inline bool launch_nvfp4_tma_prefill_m6_from_prequant(
    const uint64_t* W_q4,
    const uint8_t*  W_s1,
    const float*    W_s2,
    __nv_bfloat16*  Y_bf16,
    int T, int N, int K,
    void* scratch_prequant,
    size_t scratch_bytes,
    cudaStream_t stream = nullptr
) {
    if (!optc_use_muse_prefill_m6_1t()) return false;
    if (T <= 16 || N <= 0 || K < 128 || (K & 127) != 0) return false;
    if (W_q4 == nullptr || W_s1 == nullptr || Y_bf16 == nullptr || scratch_prequant == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(W_q4) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(W_s1) &  7u) != 0u) return false;

    nvfp4_tma_m6_detail::M6ScratchSlices sl{};
    if (!nvfp4_tma_m6_detail::partition_scratch_1t(scratch_prequant, scratch_bytes, T, K, sl)) {
        return false;
    }

    // Attempt Blackwell 2D TMA Warp-Specialized BM=256xBN=128xBK=128 3-stage path
    const bool tma_align_ok =
        nvfp4_tma_m6_detail::device_supports_tma_sm120() &&
        ((K & 255) == 0) &&
        ((reinterpret_cast<uintptr_t>(W_s1) & 15u) == 0u) &&
        nvfp4_tma_m6_detail::ensure_m6_smem_configured();

    if (tma_align_ok) {
        alignas(64) CUtensorMap tmap_a{}, tmap_b{}, tmap_sa{}, tmap_sb{};
        const uint64_t data_cols  = static_cast<uint64_t>(K) >> 1; // K / 2 bytes (multiple of 128 B)
        const uint64_t scale_cols = static_cast<uint64_t>(K) >> 4; // K / 16 bytes (multiple of 16 B)

        const bool ok =
            nvfp4_tma_m6_detail::encode_tma_2d_u8(
                tmap_a, sl.x_q4, data_cols, static_cast<uint64_t>(T), 64u, 256u, CU_TENSOR_MAP_SWIZZLE_64B) &&
            nvfp4_tma_m6_detail::encode_tma_2d_u8(
                tmap_b, W_q4, data_cols, static_cast<uint64_t>(N), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B) &&
            nvfp4_tma_m6_detail::encode_tma_2d_u8(
                tmap_sa, sl.x_s1, scale_cols, static_cast<uint64_t>(T), 32u, 256u, CU_TENSOR_MAP_SWIZZLE_NONE) &&
            nvfp4_tma_m6_detail::encode_tma_2d_u8(
                tmap_sb, W_s1, scale_cols, static_cast<uint64_t>(N), 32u, 128u, CU_TENSOR_MAP_SWIZZLE_NONE);

        if (ok) {
            constexpr size_t kSmemM6 = 98432ULL;
            const dim3 grid(static_cast<unsigned>((N + 127) / 128),
                            static_cast<unsigned>((T + 255) / 256));
            nvfp4_tma_m6_detail::nvfp4_tma_prefill_m6_bm256_bn128_bk128_3s_kernel<<<grid, 384, kSmemM6, stream>>>(
                tmap_a, tmap_b, tmap_sa, tmap_sb, sl.x_s2, W_s2, Y_bf16, T, N, K);
            return true;
        }
    }

    // Graceful non-TMA 1-term fallback (handles K%256!=0, 8B-aligned W_s1, or non-TMA driver)
    const dim3 grid_fb(static_cast<unsigned>((N + 127) / 128),
                       static_cast<unsigned>((T + 63) / 64));
    nvfp4_tma_m6_detail::nvfp4_prefill_m6_1t_fallback_bm64_bn128_bk128_kernel<<<grid_fb, 256, 0, stream>>>(
        sl.x_q4, sl.x_s1, sl.x_s2,
        reinterpret_cast<const uint32_t*>(W_q4), W_s1, W_s2, Y_bf16, T, N, K);
    return true;
}

// Standard M6 GEMM: runs Stage 0 QAT 1-Term prequant + 2D TMA GEMM
inline bool launch_nvfp4_tma_prefill_m6(
    const __nv_bfloat16* X_bf16,
    const uint64_t*      W_q4,
    const uint8_t*       W_s1,
    const float*         W_s2,
    __nv_bfloat16*       Y_bf16,
    int T, int N, int K,
    void* scratch_prequant,
    size_t scratch_bytes,
    cudaStream_t stream = nullptr
) {
    if (!optc_use_muse_prefill_m6_1t()) return false;
    if (T <= 16 || N <= 0 || K < 128 || (K & 127) != 0) return false;
    if (X_bf16 == nullptr || W_q4 == nullptr || W_s1 == nullptr || Y_bf16 == nullptr || scratch_prequant == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(X_bf16) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(W_q4)   & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(W_s1)   &  7u) != 0u) return false;

    if (!launch_nvfp4_prequant_1term_m6(X_bf16, T, K, scratch_prequant, scratch_bytes, stream)) {
        return false;
    }
    return launch_nvfp4_tma_prefill_m6_from_prequant(
        W_q4, W_s1, W_s2, Y_bf16, T, N, K, scratch_prequant, scratch_bytes, stream);
}

// Fused post_norm + residual + pre_norm + QAT 1-Term NVFP4 prequant (for MLP gate_up)
inline bool launch_post_norm_res_pre_norm_prequant_1t_m6(
    __nv_bfloat16*       H_res,
    const __nv_bfloat16* sub_out,
    const float*         post_w,
    const float*         pre_w,
    __nv_bfloat16*       X_next,           // may be nullptr when emit_prequant==true
    int T, int H,
    float post_eps,
    float pre_eps,
    void*  prequant_scratch,
    size_t prequant_bytes,
    bool   emit_prequant = true,
    cudaStream_t stream  = nullptr,
    __nv_bfloat16* tap_dst = nullptr,
    int tap_slot = -1,
    int n_taps   = 0
) {
    if (T <= 0 || H <= 0 || (H & 15) != 0 || H_res == nullptr || sub_out == nullptr) return false;

    nvfp4_tma_m6_detail::M6ScratchSlices sl{};
    const bool can_pq = emit_prequant && optc_use_muse_prefill_m6_1t() &&
                        (pre_w != nullptr) && (T > 16) && (H >= 128) && ((H & 127) == 0) &&
                        nvfp4_tma_m6_detail::partition_scratch_1t(prequant_scratch, prequant_bytes, T, H, sl);

    uint32_t* q  = can_pq ? sl.x_q4 : nullptr;
    uint8_t*  s1 = can_pq ? sl.x_s1 : nullptr;
    float*    s2 = can_pq ? sl.x_s2 : nullptr;

    if (H <= 4096) {
        nvfp4_tma_m6_detail::post_norm_res_pre_norm_prequant_1t_m6_regcache_kernel<256><<<T, 256, 0, stream>>>(
            H_res, sub_out, post_w, pre_w, X_next, q, s1, s2, tap_dst,
            T, H, tap_slot, n_taps, post_eps, pre_eps);
    } else if (H <= 8192) {
        nvfp4_tma_m6_detail::post_norm_res_pre_norm_prequant_1t_m6_regcache_kernel<512><<<T, 512, 0, stream>>>(
            H_res, sub_out, post_w, pre_w, X_next, q, s1, s2, tap_dst,
            T, H, tap_slot, n_taps, post_eps, pre_eps);
    } else {
        nvfp4_tma_m6_detail::post_norm_res_pre_norm_prequant_1t_m6_loop_kernel<<<T, 256, 0, stream>>>(
            H_res, sub_out, post_w, pre_w, X_next, q, s1, s2, tap_dst,
            T, H, tap_slot, n_taps, post_eps, pre_eps);
    }
    return can_pq;
}

// Fused packed SwiGLU + QAT 1-Term NVFP4 prequant (for MLP down_proj)
inline bool launch_swiglu_packed_prequant_1t_m6(
    const __nv_bfloat16* gate_up,          // [T, 2*I]
    __nv_bfloat16*       out,              // [T, I], may be nullptr when emit_prequant==true
    int T, int I,
    void*  prequant_scratch,
    size_t prequant_bytes,
    bool   emit_prequant = true,
    cudaStream_t stream  = nullptr
) {
    if (T <= 0 || I <= 0 || (I & 15) != 0 || gate_up == nullptr) return false;

    nvfp4_tma_m6_detail::M6ScratchSlices sl{};
    const bool can_pq = emit_prequant && optc_use_muse_prefill_m6_1t() &&
                        (T > 16) && (I >= 128) && ((I & 127) == 0) &&
                        nvfp4_tma_m6_detail::partition_scratch_1t(prequant_scratch, prequant_bytes, T, I, sl);

    if (!can_pq && out == nullptr) return false;

    uint32_t* q  = can_pq ? sl.x_q4 : nullptr;
    uint8_t*  s1 = can_pq ? sl.x_s1 : nullptr;
    float*    s2 = can_pq ? sl.x_s2 : nullptr;

    const size_t smem_need = static_cast<size_t>(I) * sizeof(__nv_bfloat16);
    if (smem_need <= 49152ULL) {
        nvfp4_tma_m6_detail::swiglu_packed_prequant_1t_m6_smem_kernel<<<T, 512, can_pq ? smem_need : 0ULL, stream>>>(
            gate_up, out, q, s1, s2, T, I);
    } else {
        nvfp4_tma_m6_detail::swiglu_packed_prequant_1t_m6_loop_kernel<<<T, 256, 0, stream>>>(
            gate_up, out, q, s1, s2, T, I);
    }
    return can_pq;
}

} // namespace optc::kernels
