#pragma once
// Phylotic Blackwell (`sm_120a`) EXL3 `mul1` Unified Kernel Library (`kernels/exl3_mul1_gemm.cuh`)
//
// Zero-copy passthrough for ExLlamaV3 `mul1` (`0x83DCD12D`, `had_k=128`, `had_n=128`) checkpoints,
// serving Mistral 5 Nano (`2.12 bpw`, `H=3072, latent=768, inter=4096, E=512, top-10`) and
// Qwen 3.8 Flash-Next (`1.66 bpw`, `H=2560, inter=640, E=512, top-10`).
//
// Shared Weight Contract (exact zero-copy from ExLlamaV3 safetensors & `.jane` v2 `FMT_EXL3_MUL1=10`):
//   - `trellis`: `uint16_t[K/16, N/16, 8 * bits_x2]` (each 16x16 tile is `4 * bits_x2` uint32s, 16B aligned)
//   - `suh`:     `half[K]` (unpacked input Hadamard sign/scale vector)
//   - `svh`:     `half[N]` (unpacked output Hadamard sign/scale vector)
//   - Supported `bits_x2`: `{2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}` (`1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0` bpw)
//
// Blackwell `sm_120a` Invariants:
//   - `0B` register spills / stack / lmem across every kernel (`ptxas -v`)
//   - `<= 48 KB` SMEM (`<= 55 KB` cap) across every kernel
//   - Optional `L2::evict_first` streaming hints on `routed_moe_bank` trellis loads (`OPTC_EXL3_MOE_L2_EVICT_FIRST`)
//   - 100% deterministic (`diff_bits == 0`), 100% CUDA-Graph capturable.

#include "ptx_cache_hints.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__CUDACC__)
#if defined(_MSC_VER) && !defined(CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#endif
#include <cooperative_groups.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#ifdef OPTC_EXL3_CODEBOOK_MCG
namespace optc::kernels::exl3_mcg {
#else
namespace optc::kernels::exl3 {
#endif

// ============================================================================
// Constants & Format Helpers
// ============================================================================

static constexpr uint32_t kMul1Mult      = 0x83DCD12Du;
static constexpr uint32_t kMcgMult       = 0xCBAC1FEDu;
static constexpr float    kHad128Scale   = 0.08838834764831845f;          // 1 / sqrt(128)
static constexpr float    kMul1Int8Scale = 4.0f * (1774.0f / 262144.0f);  // mul1 -> int8 global scale

enum class PrefillMode : int {
    AUTO    = 0,  // INT8-TC for bits_x2 <= 10 (<= 5.0 bpw), FP16-TC for bits_x2 > 10
    INT8_TC = 1,  // had_128_quant_int8 -> reconstruct_int8 -> mma.m16n8k32 + fused had_128 + svh
    FP16_TC = 2   // had_128 -> reconstruct_fp16 -> mma.m16n8k16 + fused had_128 + svh (exact <1e-3)
};

// Optional fused post-Hadamard epilogue (opt-in; NONE preserves 100% legacy behavior).
enum class Exl3Epilogue : int {
    NONE          = 0,
    CLAMPED_RELU2 = 1  // relu(c * tanh(x / c))^2 via Blackwell PTX tanh.approx.f32 (default c = 16.0)
};

// Runtime dispatch toggles for controlled benchmarking / ablation (defaults = AUTO).
struct Exl3DispatchControl {
    int enable_cluster_sk   = 1;  // 1 = Wave N5 default (T<=8 SK<=8 cluster + dense cluster), 0 = force HBM Split-K, 2 = legacy T=1-only SK=8
    int enable_pdl          = 1;  // 1 = enabled on sm_90+, 0 = plain <<<>>> launch
    int moe_prerot_mode     = -1; // -1 = auto, 0 = force cooperative CTA had_128, 1 = force pre-rotated
    int moe_prefill_tc_mode = -1; // -1 = auto, 0 = legacy prerot, 1 = BM64 block-64 INT8-TC, 2 = BM64 exact FP16-TC
    int moe_w2_verify_sk    = -1; // -1 = auto (Cluster-2 for narrow-N MoE W2 at B=8/16), >0 = force Cluster SK, <=-2 = force HBM SK
    int decode_t1_coop      = -1; // -1 = auto, 0 = force fused T=1, 1 = force cooperative CTA had_128 T=1
    int dense_prefill_mode  = -1; // -1 = auto (in-SMEM BM64/BM128 INT8-TC), 0 = legacy recon+igemm, 1 = in-SMEM BM64, 2 = in-SMEM BM128
    int moe_w2_prefill_mode = -1; // -1 = auto, 0 = PREQUANT_A=false, 1 = unwindowed PREQUANT_A=true, 2 = L2-hot tile-windowed PREQUANT_A=true
    int decode_t64_max_t    = -1; // -1 = auto (T<=64 via decode_t32/t64 under PrefillMode::AUTO), 16 = legacy T>16 prefill
    int moe_gu_sk_mode      = -1; // -1 = auto, 0 = force gu_coop, 1 = force gu_prerot SK=1, 2 = force gu_prerot Cluster-2, -2 = force gu_prerot HBM-2
    int gdn_out_sk_mode     = -1; // -1 = auto (Wave F2: Fused Last-CTA SK=16 single-launch!), 0 = legacy 2-launch SK=16 HBM, 1 = SK=8 Cl, 2 = SK=4 Cl
    int moe_gu_pf_dual_mode = -1; // -1 = auto (Wave F2: 2-window compact dual input_had_i8), 0 = legacy 2x input_had_i8
    int moe_reduce_4warp    = -1; // -1 = env OPTC_EXL3_MOE_REDUCE_4WARP (Wave N6 default 1), 0 = legacy 1-warp (32 thr), 1 = 4-warp (128 thr)
    int decode_fsk_t8       = -1; // -1 = env OPTC_EXL3_DECODE_FSK_T8 (Wave N6 default 1), 0 = 2-launch reduce_had, 1 = fused last-CTA ROWS=8 SK
    int moe_i8reg_mode      = -1; // -1 = env OPTC_EXL3_I8REG (default 1), 0 = disabled, 1 = enabled
    int moe_i8reg_min_slots = -1; // -1 = env OPTC_EXL3_I8REG_MIN_SLOTS (default 240), >= 16 = override
};

inline Exl3DispatchControl& dispatch_control() noexcept {
    static Exl3DispatchControl ctrl{};
    return ctrl;
}

// CSR descriptor for batched routed MoE decode (CUDA-Graph safe, zero CPU-GPU sync).
struct Exl3MoeCsrDesc {
    const int32_t* d_u_active  = nullptr; // [1] device scalar: active expert count U <= max_active
    const int32_t* active_exp  = nullptr; // [max_active] unique active expert ids in [0..E-1]
    const int32_t* tok_offsets = nullptr; // [max_active + 1] CSR offsets into tok_ids / out_row_ids
    const int32_t* tok_ids     = nullptr; // [total_slots] input row index in X
    const int32_t* out_row_ids = nullptr; // [total_slots] output row index in Y (nullptr => identity slot index)
    int            max_active  = 0;       // static upper bound on U (e.g. min(E, T * top_k))
};

// Expert weight descriptor supporting BOTH contiguous expert banks (.jane v2) AND pointer tables.
struct Exl3ExpertWeights {
    // Contiguous bank mode (when trellis_ptrs == nullptr):
    const uint16_t* trellis_base              = nullptr; // [E, K/16, N/16, 8 * bits_x2]
    size_t          trellis_expert_stride_u16 = 0;       // 0 => auto (K/16)*(N/16)*(8*bits_x2)
    const half*     suh_base                  = nullptr; // [E, K] (may be nullptr)
    const half*     svh_base                  = nullptr; // [E, N] (may be nullptr)
    // Pointer table mode (when trellis_ptrs != nullptr):
    const uint16_t* const* trellis_ptrs       = nullptr; // [E]
    const half* const*     suh_ptrs           = nullptr; // [E] (may be nullptr)
    const half* const*     svh_ptrs           = nullptr; // [E] (may be nullptr)
};

__host__ __device__ __forceinline__ bool is_supported_bits_x2(int bits_x2) {
    switch (bits_x2) {
        case 2: case 3: case 4: case 5: case 6: case 7: case 8:
        case 10: case 12: case 14: case 16:
            return true;
        default:
            return false;
    }
}

__host__ __device__ __forceinline__ size_t align_up_256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}

__host__ __device__ __forceinline__ size_t trellis_u16_count(int K, int N, int bits_x2) {
    return static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) * static_cast<size_t>(8 * bits_x2);
}

__host__ __device__ __forceinline__ size_t trellis_bytes(int K, int N, int bits_x2) {
    return trellis_u16_count(K, N, bits_x2) * sizeof(uint16_t);
}

inline size_t decode_workspace_bytes(int max_T, int max_K, int max_N, int max_sk = 16) {
    if (max_T <= 0 || max_K <= 0 || max_N <= 0) return 0ULL;
    const size_t x_had_bytes   = align_up_256(static_cast<size_t>(max_T) * static_cast<size_t>(max_K) * sizeof(half));
    const size_t partial_bytes = align_up_256(static_cast<size_t>(max_sk) * static_cast<size_t>(max_T) *
                                              static_cast<size_t>(max_N) * sizeof(float));
    return x_had_bytes + partial_bytes + 256ULL;
}

inline size_t moe_workspace_bytes(int max_slots, int max_K, int max_N, int max_sk = 8) {
    if (max_slots <= 0 || max_K <= 0 || max_N <= 0) return 0ULL;
    const size_t x_had_bytes   = align_up_256(static_cast<size_t>(max_slots) * static_cast<size_t>(max_K) * sizeof(half));
    const size_t partial_bytes = align_up_256(static_cast<size_t>(max_sk) * static_cast<size_t>(max_slots) *
                                              static_cast<size_t>(max_N) * sizeof(float));
    return x_had_bytes + partial_bytes + 256ULL;
}

inline size_t prefill_workspace_bytes(int max_T, int max_K, int max_N_slice = 8192) {
    if (max_T <= 0 || max_K <= 0 || max_N_slice <= 0) return 0ULL;
    const size_t x_buf_bytes  = align_up_256(static_cast<size_t>(max_T) * static_cast<size_t>(max_K) * sizeof(half));
    const size_t rscale_bytes = align_up_256(static_cast<size_t>(max_T) * sizeof(float));
    const size_t w_buf_bytes  = align_up_256(static_cast<size_t>(max_N_slice) * static_cast<size_t>(max_K) * sizeof(half));
    return x_buf_bytes + rscale_bytes + w_buf_bytes + 256ULL;
}

// ============================================================================
// Internal Device Primitives (PTX, mul1 Codebook, Trellis Extract, Hadamard)
// ============================================================================
namespace detail {

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

inline bool sm90_features_supported() noexcept {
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

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <typename KernelFn, typename... Args>
inline cudaError_t launch_exl3_kernel(
    bool enable_pdl,
    dim3 grid, dim3 block, size_t dynamic_smem_bytes, cudaStream_t stream,
    KernelFn fn, Args... args
) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    if (enable_pdl && sm90_features_supported()) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim          = grid;
        cfg.blockDim         = block;
        cfg.dynamicSmemBytes = dynamic_smem_bytes;
        cfg.stream           = stream;
        cfg.attrs            = attr;
        cfg.numAttrs         = 1;
        return cudaLaunchKernelEx(&cfg, fn, args...);
    }
#else
    (void)enable_pdl;
#endif
    fn<<<grid, block, dynamic_smem_bytes, stream>>>(args...);
    return cudaPeekAtLastError();
}

template <typename KernelFn, typename... Args>
inline cudaError_t launch_exl3_cluster_kernel(
    bool enable_pdl,
    int cluster_x,
    dim3 grid, dim3 block, size_t dynamic_smem_bytes, cudaStream_t stream,
    KernelFn fn, Args... args
) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    cudaLaunchAttribute attr[2];
    int n_attr = 0;
    attr[n_attr].id = cudaLaunchAttributeClusterDimension;
    attr[n_attr].val.clusterDim.x = static_cast<unsigned int>(cluster_x);
    attr[n_attr].val.clusterDim.y = 1u;
    attr[n_attr].val.clusterDim.z = 1u;
    ++n_attr;
    if (enable_pdl && sm90_features_supported()) {
        attr[n_attr].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[n_attr].val.programmaticStreamSerializationAllowed = 1;
        ++n_attr;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = grid;
    cfg.blockDim         = block;
    cfg.dynamicSmemBytes = dynamic_smem_bytes;
    cfg.stream           = stream;
    cfg.attrs            = attr;
    cfg.numAttrs         = n_attr;
    return cudaLaunchKernelEx(&cfg, fn, args...);
#else
    (void)enable_pdl; (void)cluster_x; (void)grid; (void)block; (void)dynamic_smem_bytes; (void)stream;
    (void)fn;
    return cudaErrorNotSupported;
#endif
}

__device__ __forceinline__ float tanh_approx_f32(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

__device__ __forceinline__ float clamped_relu2_f32(float x, float clamp_c, float inv_clamp_c) {
    if (x > 0.0f) {
        const float t = clamp_c * tanh_approx_f32(x * inv_clamp_c);
        return t * t;
    }
    return 0.0f;
}

__device__ __forceinline__ void apply_epilogue4_f32(
    float& v0, float& v1, float& v2, float& v3,
    Exl3Epilogue ep, float clamp_c, float inv_clamp_c
) {
    if (ep == Exl3Epilogue::CLAMPED_RELU2) {
        v0 = clamped_relu2_f32(v0, clamp_c, inv_clamp_c);
        v1 = clamped_relu2_f32(v1, clamp_c, inv_clamp_c);
        v2 = clamped_relu2_f32(v2, clamp_c, inv_clamp_c);
        v3 = clamped_relu2_f32(v3, clamp_c, inv_clamp_c);
    }
}

__device__ __forceinline__ void cp_async_cg_16_l2_256b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t s = smem_u32(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

// Streaming `routed_moe_bank` trellis copy: uses `L2::evict_first` cache policy when `evict_first` is true
// so 23.8 GB of one-shot MoE weights never evict L2-pinned `X_had`, `X_q`, or dense `latent_dn/up` weights.
// Computing `optc_l2_evict_first_policy()` locally avoids holding a 64-bit live register across inner K-loops (0 B spills!).
__device__ __forceinline__ void cp_async_cg_16_trellis_moe(
    void* smem_ptr, const void* gmem_ptr, bool evict_first, uint64_t l2_pol
) {
    if (evict_first) {
        optc::kernels::cp_async_cg_16_stream(smem_ptr, gmem_ptr, l2_pol);
    } else {
        cp_async_cg_16_l2_256b(smem_ptr, gmem_ptr);
    }
}

__device__ __forceinline__ void cp_async_cg_16_u32(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    if (pred) *reinterpret_cast<uint4*>(static_cast<uintptr_t>(smem_addr)) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_u32_unpred(uint32_t smem_addr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(static_cast<uintptr_t>(smem_addr)) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x4_u32(uint32_t (&r)[4], uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr));
#else
    (void)r; (void)smem_addr;
#endif
}

__device__ __forceinline__ void mma_f16_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_f16_m16n8k16_r8_f32(
    float& d0, float& d1,
    uint32_t a0, uint32_t a2,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float d2, d3;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %0, %1};\n"
        : "+f"(d0), "+f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(b0), "r"(b1)
    );
    asm volatile("" :: "f"(d2), "f"(d3));
#else
    (void)d0; (void)d1; (void)a0; (void)a2; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_s8_m16n8k32_s32(int32_t (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])
    );
#else
    (void)c; (void)a; (void)b;
#endif
}

// Type-generic 4-element vector load/store helpers for FP16 / BF16 / FP32
template <typename T>
__device__ __forceinline__ void load4_f32(const T* ptr, int idx4, float& v0, float& v1, float& v2, float& v3) {
    if constexpr (std::is_same_v<T, half>) {
        const uint2 raw = reinterpret_cast<const uint2*>(ptr)[idx4];
        const half2 a = *reinterpret_cast<const half2*>(&raw.x);
        const half2 b = *reinterpret_cast<const half2*>(&raw.y);
        v0 = __low2float(a);
        v1 = __high2float(a);
        v2 = __low2float(b);
        v3 = __high2float(b);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const uint2 raw = reinterpret_cast<const uint2*>(ptr)[idx4];
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        v0 = __low2float(a);
        v1 = __high2float(a);
        v2 = __low2float(b);
        v3 = __high2float(b);
    } else {
        const float4 raw = reinterpret_cast<const float4*>(ptr)[idx4];
        v0 = raw.x; v1 = raw.y; v2 = raw.z; v3 = raw.w;
    }
}

template <typename T>
__device__ __forceinline__ void store4_from_f32(T* ptr, int idx4, float v0, float v1, float v2, float v3) {
    if constexpr (std::is_same_v<T, half>) {
        const half2 a = __floats2half2_rn(v0, v1);
        const half2 b = __floats2half2_rn(v2, v3);
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&a);
        raw.y = *reinterpret_cast<const uint32_t*>(&b);
        reinterpret_cast<uint2*>(ptr)[idx4] = raw;
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const __nv_bfloat162 a = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 b = __floats2bfloat162_rn(v2, v3);
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&a);
        raw.y = *reinterpret_cast<const uint32_t*>(&b);
        reinterpret_cast<uint2*>(ptr)[idx4] = raw;
    } else {
        reinterpret_cast<float4*>(ptr)[idx4] = make_float4(v0, v1, v2, v3);
    }
}

// Bit-exact `mcg` (`cb=1`, 0xCBAC1FED) codebook decode: pair of 16-bit states -> packed half2 (uint32_t).
// Matches ExLlamaV3 `codebook.cuh:58-67` bit-for-bit (5 instructions on sm_80+/sm_120a).
__device__ __forceinline__ uint32_t decode_mcg_pair_u32(uint32_t w0, uint32_t w1) {
    uint32_t x0 = w0 * kMcgMult;
    uint32_t x1 = w1 * kMcgMult;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
#else
    x0 = (x0 & 0x8fff8fffu) ^ 0x3b603b60u;
    x1 = (x1 & 0x8fff8fffu) ^ 0x3b603b60u;
#endif
    const half2 h0 = *reinterpret_cast<const half2*>(&x0);
    const half2 h1 = *reinterpret_cast<const half2*>(&x1);
    const half2 out = __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
    return *reinterpret_cast<const uint32_t*>(&out);
}

// Bit-exact `mul1` codebook decode: pair of 16-bit states -> packed half2 (uint32_t)
__device__ __forceinline__ uint32_t decode_mul1_pair_u32(uint32_t w0, uint32_t w1) {
    const uint32_t p0 = w0 * kMul1Mult;
    const uint32_t p1 = w1 * kMul1Mult;
    const uint32_t s0 = __dp4a(p0, 0x01010101u, 0x6400u);
    const uint32_t s1 = __dp4a(p1, 0x01010101u, 0x6400u);
    const uint32_t packed = __byte_perm(s0, s1, 0x5410u);
    const uint32_t k_inv_u  = 0x1eee1eeeu;
    const uint32_t k_bias_u = 0xc931c931u;
    const half2 h01 = *reinterpret_cast<const half2*>(&packed);
    const half2 out = __hfma2(h01,
                              *reinterpret_cast<const half2*>(&k_inv_u),
                              *reinterpret_cast<const half2*>(&k_bias_u));
    return *reinterpret_cast<const uint32_t*>(&out);
}

// Direct `mul1` -> signed int8 pair in low 16 bits (`q = (byte_sum - 509) >> 2` in [-128, 127], 100% bit-exact!).
// Scales dp4a by 64 (`0x40404040`, bias `-32576`) so `q` lands directly in byte 1 -> eliminates 8x SHF.R.S32 per tile!
__device__ __forceinline__ uint32_t decode_mul1_i8_pair_u16(uint32_t w0, uint32_t w1) {
    const uint32_t prod0 = w0 * kMul1Mult;
    const uint32_t prod1 = w1 * kMul1Mult;
    int s0, s1;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(s0) : "r"(prod0), "r"(0x40404040u), "r"(-32576));
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(s1) : "r"(prod1), "r"(0x40404040u), "r"(-32576));
    return __byte_perm(static_cast<uint32_t>(s0), static_cast<uint32_t>(s1), 0x0051u);
}

template <int POS>
__device__ __forceinline__ uint32_t bfe16_const(uint32_t src) {
    if constexpr (POS == 0) {
        return src & 0xffffu;
    } else if constexpr (POS == 16) {
        return src >> 16;
    } else if constexpr (POS == 8) {
        return __byte_perm(src, 0u, 0x7721u);
    } else {
        // Wave F2: offload upper-bit clear to IMAD.SHL (FMA/IMAD pipe) + SHF.R.U32 (16), replacing 2-op SHF+SGXT on INT pipe!
        uint32_t u;
        asm("mul.lo.u32 %0, %1, %2;" : "=r"(u) : "r"(src), "n"(1u << (16 - POS)));
        return u >> 16;
    }
}

template <int SHIFT>
__device__ __forceinline__ uint32_t fshf_r_const(uint32_t lo, uint32_t hi) {
    uint32_t dst;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(dst) : "r"(lo), "r"(hi), "n"(SHIFT));
    return dst;
}

__device__ __forceinline__ uint32_t fshift64(uint32_t lo, uint32_t hi, int shift) {
    const uint64_t merged = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    return static_cast<uint32_t>(merged >> shift);
}

template <int WORDS>
__device__ __forceinline__ int wrap_word_idx(int i) {
    return (i >= WORDS) ? (i - WORDS) : i;
}

// Single-register lane-constant trellis extraction metadata (invariant across K and N tiles).
template <int BITS_X2>
struct DqLaneMeta {
    static constexpr bool kIsHalf = (BITS_X2 & 1) != 0;
    static constexpr int  kBits   = BITS_X2 >> 1;
    static constexpr int  kWords  = 4 * BITS_X2;

    uint32_t p0;

    __device__ __forceinline__ explicit DqLaneMeta(int lane) {
        p0 = static_cast<uint32_t>(lane);
        if constexpr (BITS_X2 == 3) {
            // Wave F1-B2: all 8 states of 1.5 bpw span 27 <= 32 bits -> single 2-word funnelshift (matches 2.0 bpw!)
            const int e7 = (lane * 4 + 4) * 3 + 384;
            const uint32_t lo = static_cast<uint32_t>(wrap_word_idx<12>((e7 - 27) >> 5));
            const uint32_t hi = static_cast<uint32_t>(wrap_word_idx<12>((e7 - 1) >> 5));
            const uint32_t s  = static_cast<uint32_t>((-e7) & 31);
            p0 = lo | (hi << 4) | (s << 8);
        } else if constexpr (kIsHalf) {
            constexpr int gspan = 18 + 3 * kBits;
            const int t_off = lane << 3;
            const int e7 = ((t_off >> 1) + 4) * BITS_X2 + 128 * BITS_X2;
            const int e3 = e7 - 2 * BITS_X2;
            const uint32_t lo7 = static_cast<uint32_t>(wrap_word_idx<kWords>((e7 - gspan) >> 5));
            const uint32_t hi7 = static_cast<uint32_t>(wrap_word_idx<kWords>((e7 - 1) >> 5));
            const uint32_t s7  = static_cast<uint32_t>((-e7) & 31);
            const uint32_t lo3 = static_cast<uint32_t>(wrap_word_idx<kWords>((e3 - gspan) >> 5));
            const uint32_t hi3 = static_cast<uint32_t>(wrap_word_idx<kWords>((e3 - 1) >> 5));
            const uint32_t s3  = static_cast<uint32_t>((-e3) & 31);
            p0 = lo7 | (hi7 << 5) | (s7 << 10) | (lo3 << 15) | (hi3 << 20) | (s3 << 25);
        } else if constexpr (kBits == 3) {
            const int b1 = ((lane << 3) + 257) * 3;
            const int b0 = b1 - 16;
            const int b2 = b1 + 21;
            const uint32_t i0 = static_cast<uint32_t>(wrap_word_idx<24>(b0 >> 5));
            const uint32_t i1 = static_cast<uint32_t>(wrap_word_idx<24>((b2 - 1) >> 5));
            const uint32_t s0 = static_cast<uint32_t>((-b2) & 31);
            p0 = i0 | (i1 << 5) | (s0 << 10);
        } else if constexpr (kBits == 5) {
            const uint32_t idx2 = static_cast<uint32_t>(((40 * lane + 1319) >> 5) - 40);
            const uint32_t idx1 = idx2 - 1u;
            const uint32_t idx0 = idx1 ? (idx1 - 1u) : 39u;
            const uint32_t sh   = static_cast<uint32_t>((24 - (lane << 3)) & 31);
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        } else if constexpr (kBits == 6) {
            const uint32_t idx2 = static_cast<uint32_t>(((48 * lane + 1583) >> 5) - 48);
            const uint32_t idx1 = idx2 - 1u;
            const uint32_t idx0 = idx1 ? (idx1 - 1u) : 47u;
            const uint32_t sh   = (lane & 1) ? 0u : 16u;
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        } else if constexpr (kBits == 7) {
            const int i0 = (56 * lane + 1783) >> 5;
            const uint32_t idx0 = static_cast<uint32_t>(i0 >= 56 ? (i0 - 56) : i0);
            const uint32_t idx1 = (idx0 == 55u) ? 0u : (idx0 + 1u);
            const uint32_t idx2 = (idx1 == 55u) ? 0u : (idx1 + 1u);
            const uint32_t sh   = static_cast<uint32_t>(((lane + 1) & 3) << 3);
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        }
    }
};

// Extract 8 raw 16-bit trellis states (w0..w7) for this lane from a 16x16 tile (`4 * BITS_X2` uint32s).
template <int BITS_X2>
__device__ __forceinline__ void dq_extract_w8(
    const uint32_t* ptr,
    const DqLaneMeta<BITS_X2>& m,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7
) {
    constexpr bool kIsHalf = (BITS_X2 & 1) != 0;
    constexpr int  kBits   = BITS_X2 >> 1;

    if constexpr (BITS_X2 == 3) {
        // Wave F1-B2: 2 LDS + 1 funnelshift (vs 4 LDS + 2 funnelshifts), bit-exact across all 32 lanes!
        const uint32_t lo = m.p0 & 15u;
        const uint32_t hi = (m.p0 >> 4) & 15u;
        const uint32_t s  = (m.p0 >> 8) & 31u;
        const uint32_t t  = __funnelshift_r(ptr[hi], ptr[lo], s);
        w7 = t & 0xffffu;
        w6 = bfe16_const<2>(t);
        w5 = bfe16_const<3>(t);
        w4 = bfe16_const<5>(t);
        w3 = bfe16_const<6>(t);
        w2 = bfe16_const<8>(t);
        w1 = bfe16_const<9>(t);
        w0 = bfe16_const<11>(t);
    } else if constexpr (kIsHalf) {
        const uint32_t lo7 = m.p0 & 31u;
        const uint32_t hi7 = (m.p0 >> 5) & 31u;
        const uint32_t s7  = (m.p0 >> 10) & 31u;
        const uint32_t lo3 = (m.p0 >> 15) & 31u;
        const uint32_t hi3 = (m.p0 >> 20) & 31u;
        const uint32_t s3  = (m.p0 >> 25) & 31u;
        const uint32_t t7 = __funnelshift_r(ptr[hi7], ptr[lo7], s7);
        w7 = t7 & 0xffffu;
        w6 = bfe16_const<kBits + 1>(t7);
        w5 = bfe16_const<2 * kBits + 1>(t7);
        w4 = bfe16_const<3 * kBits + 2>(t7);
        const uint32_t t3 = __funnelshift_r(ptr[hi3], ptr[lo3], s3);
        w3 = t3 & 0xffffu;
        w2 = bfe16_const<kBits + 1>(t3);
        w1 = bfe16_const<2 * kBits + 1>(t3);
        w0 = bfe16_const<3 * kBits + 2>(t3);
    } else if constexpr (kBits == 1) {
        const int t_off = static_cast<int>(m.p0) << 3;
        const uint32_t i1 = static_cast<uint32_t>(t_off >> 5);
        const uint32_t i0 = (i1 + 7u) & 7u;
        const uint32_t b  = __funnelshift_r(ptr[i1], ptr[i0], (~t_off) & 24);
        w7 = b & 0xffffu;
        w6 = bfe16_const<1>(b); w5 = bfe16_const<2>(b); w4 = bfe16_const<3>(b);
        w3 = bfe16_const<4>(b); w2 = bfe16_const<5>(b); w1 = bfe16_const<6>(b); w0 = bfe16_const<7>(b);
    } else if constexpr (kBits == 2) {
        const int t_off = static_cast<int>(m.p0) << 3;
        const uint32_t i1 = static_cast<uint32_t>(t_off >> 4);
        const uint32_t i0 = (i1 + 15u) & 15u;
        const uint32_t b  = __funnelshift_r(ptr[i1], ptr[i0], ((~t_off) & 8) << 1);
        w7 = b & 0xffffu;
        w6 = bfe16_const<2>(b);  w5 = bfe16_const<4>(b);  w4 = bfe16_const<6>(b);
        w3 = bfe16_const<8>(b);  w2 = bfe16_const<10>(b); w1 = bfe16_const<12>(b); w0 = bfe16_const<14>(b);
    } else if constexpr (kBits == 3) {
        const uint32_t a = ptr[m.p0 & 31u];
        const uint32_t b = ptr[(m.p0 >> 5) & 31u];
        const int s0 = static_cast<int>((m.p0 >> 10) & 31u);
        const uint32_t t7 = __funnelshift_r(b, a, s0);
        w7 = t7 & 0xffffu;
        w6 = bfe16_const<3>(t7);
        w5 = bfe16_const<6>(t7);
        w4 = bfe16_const<9>(t7);
        const uint32_t t3 = fshift64(b, a, s0 + 12);
        w3 = t3 & 0xffffu;
        w2 = bfe16_const<3>(t3);
        w1 = bfe16_const<6>(t3);
        w0 = bfe16_const<9>(t3);
    } else if constexpr (kBits == 4) {
        const uint32_t i1 = m.p0;
        const uint32_t i0 = (i1 + 31u) & 31u;
        const uint32_t a  = ptr[i0];
        const uint32_t b  = ptr[i1];
        const uint32_t s  = fshf_r_const<20>(b, a);
        w7 = b & 0xffffu;
        w6 = bfe16_const<4>(b); w5 = bfe16_const<8>(b); w4 = bfe16_const<12>(b); w3 = bfe16_const<16>(b);
        w2 = s & 0xffffu;
        w1 = bfe16_const<4>(s); w0 = bfe16_const<8>(s);
    } else if constexpr (kBits == 5) {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = static_cast<int>((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        const uint32_t m0  = fshf_r_const<20>(lo, mid);
        w7 = lo & 0xffffu;
        w6 = bfe16_const<5>(lo); w5 = bfe16_const<10>(lo); w4 = bfe16_const<15>(lo);
        w3 = m0 & 0xffffu;
        w2 = bfe16_const<5>(m0); w1 = bfe16_const<10>(m0); w0 = bfe16_const<15>(m0);
    } else if constexpr (kBits == 6) {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = static_cast<int>((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        const uint32_t m0  = fshf_r_const<18>(lo, mid);
        w7 = lo & 0xffffu;
        w6 = bfe16_const<6>(lo); w5 = bfe16_const<12>(lo);
        w4 = m0 & 0xffffu;
        w3 = bfe16_const<6>(m0); w2 = bfe16_const<12>(m0);
        w1 = bfe16_const<4>(mid); w0 = bfe16_const<10>(mid);
    } else if constexpr (kBits == 7) {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = static_cast<int>((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        const uint32_t hi  = u0 >> sh;
        const uint32_t m0  = fshf_r_const<21>(lo, mid);
        w7 = lo & 0xffffu;
        w6 = bfe16_const<7>(lo); w5 = bfe16_const<14>(lo);
        w4 = m0 & 0xffffu;
        w3 = bfe16_const<7>(m0); w2 = bfe16_const<14>(m0);
        w1 = bfe16_const<10>(mid);
        w0 = fshf_r_const<17>(mid, hi) & 0xffffu;
    } else { // kBits == 8 (BITS_X2 == 16)
        const uint32_t lane = m.p0;
        const uint32_t u0 = ptr[(2u * lane + 63u) & 63u];
        const uint32_t u1 = ptr[(2u * lane) & 63u];
        const uint32_t u2 = ptr[(2u * lane + 1u) & 63u];
        w7 = u2 & 0xffffu;
        w6 = bfe16_const<8>(u2);
        w5 = bfe16_const<16>(u2);
        w4 = fshf_r_const<24>(u2, u1) & 0xffffu;
        w3 = u1 & 0xffffu;
        w2 = bfe16_const<8>(u1);
        w1 = bfe16_const<16>(u1);
        w0 = fshf_r_const<24>(u1, u0) & 0xffffu;
    }
}

// Decode 8 weights of a 16x16 tile directly into two m16n8k16 B-fragments (b00,b01) and (b10,b11).
template <int BITS_X2>
__device__ __forceinline__ void dq8_mul1(
    const uint32_t* ptr,
    const DqLaneMeta<BITS_X2>& m,
    uint32_t& b00, uint32_t& b01, uint32_t& b10, uint32_t& b11
) {
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    dq_extract_w8<BITS_X2>(ptr, m, w0, w1, w2, w3, w4, w5, w6, w7);
#ifdef OPTC_EXL3_CODEBOOK_MCG
    b00 = decode_mcg_pair_u32(w0, w1);
    b01 = decode_mcg_pair_u32(w2, w3);
    b10 = decode_mcg_pair_u32(w4, w5);
    b11 = decode_mcg_pair_u32(w6, w7);
#else
    b00 = decode_mul1_pair_u32(w0, w1);
    b01 = decode_mul1_pair_u32(w2, w3);
    b10 = decode_mul1_pair_u32(w4, w5);
    b11 = decode_mul1_pair_u32(w6, w7);
#endif
}

// Compile-time dispatcher over all supported BITS_X2 values.
template <typename Fn>
inline cudaError_t dispatch_bits_x2(int bits_x2, Fn&& fn) {
    switch (bits_x2) {
        case 2:  return fn(std::integral_constant<int, 2>{});
        case 3:  return fn(std::integral_constant<int, 3>{});
        case 4:  return fn(std::integral_constant<int, 4>{});
        case 5:  return fn(std::integral_constant<int, 5>{});
        case 6:  return fn(std::integral_constant<int, 6>{});
        case 7:  return fn(std::integral_constant<int, 7>{});
        case 8:  return fn(std::integral_constant<int, 8>{});
        case 10: return fn(std::integral_constant<int, 10>{});
        case 12: return fn(std::integral_constant<int, 12>{});
        case 14: return fn(std::integral_constant<int, 14>{});
        case 16: return fn(std::integral_constant<int, 16>{});
        default: return cudaErrorInvalidValue;
    }
}

} // namespace detail

// ============================================================================
// 1. Exact `had_128` Walsh-Hadamard Transform (FP16 / BF16 / FP32, FP32 internal)
// ============================================================================

__device__ __forceinline__ void had_128_warp_f32(
    float& v0, float& v1, float& v2, float& v3,
    const int lane,
    const float scale = kHad128Scale
) {
    // 4-point in-register Sylvester butterfly
    const float s0 = v0 + v1;
    const float d0 = v0 - v1;
    const float s1 = v2 + v3;
    const float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    // 32-point warp-shuffle Sylvester butterfly
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const float sign = (lane & d) ? -1.0f : 1.0f;
        h0 = fmaf(h0, sign, __shfl_xor_sync(0xffffffffu, h0, d));
        h1 = fmaf(h1, sign, __shfl_xor_sync(0xffffffffu, h1, d));
        h2 = fmaf(h2, sign, __shfl_xor_sync(0xffffffffu, h2, d));
        h3 = fmaf(h3, sign, __shfl_xor_sync(0xffffffffu, h3, d));
    }

    v0 = h0 * scale;
    v1 = h1 * scale;
    v2 = h2 * scale;
    v3 = h3 * scale;
}

namespace detail {

// Coherent L2-cached device active_T clamp `[0, T_max]` for DEDC (`OPTC_NANO_N8_EXL3_ACTIVE_T`).
__device__ __forceinline__ int exl3_load_eff_T(int T_max, const int32_t* d_active_T) {
    if (d_active_T == nullptr) return T_max;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    int raw = 0;
    asm volatile("ld.global.cg.s32 %0, [%1];\n" : "=r"(raw) : "l"(d_active_T) : "memory");
#else
    int raw = *d_active_T;
#endif
    if (raw < 0) return 0;
    return (raw < T_max) ? raw : T_max;
}

template <typename InT, typename OutT, bool PRE_SCALE, bool POST_SCALE, int WARPS, bool HAS_ACTIVE_T = false>
__global__ __launch_bounds__(WARPS * 32)
void had_128_kernel(
    const InT*  __restrict__ in_ptr,
    OutT*       __restrict__ out_ptr,
    const half* __restrict__ pre_scale,
    const half* __restrict__ post_scale,
    const int64_t num_vecs,
    const int     blocks_per_row,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    pdl_wait();
    const int warp = (WARPS == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t vec = static_cast<int64_t>(blockIdx.x) * WARPS + warp;
    int64_t eff_vecs = num_vecs;
    if constexpr (HAS_ACTIVE_T) {
        const int eff_rows = exl3_load_eff_T(0x3fffffff, d_active_T);
        const int64_t cand = static_cast<int64_t>(eff_rows) * static_cast<int64_t>(blocks_per_row);
        if (cand < eff_vecs) eff_vecs = cand;
    }
    if (vec >= eff_vecs) {
        pdl_trigger();
        return;
    }

    const size_t off = static_cast<size_t>(vec) * 128ULL;
    const int col_blk = static_cast<int>(vec % blocks_per_row);

    float v0, v1, v2, v3;
    load4_f32(in_ptr + off, lane, v0, v1, v2, v3);

    if constexpr (PRE_SCALE) {
        float s0, s1, s2, s3;
        load4_f32(pre_scale + static_cast<size_t>(col_blk) * 128ULL, lane, s0, s1, s2, s3);
        v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
    }

    had_128_warp_f32(v0, v1, v2, v3, lane, kHad128Scale);

    if constexpr (POST_SCALE) {
        float s0, s1, s2, s3;
        load4_f32(post_scale + static_cast<size_t>(col_blk) * 128ULL, lane, s0, s1, s2, s3);
        v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
    }

    pdl_trigger();
    store4_from_f32(out_ptr + off, lane, v0, v1, v2, v3);
}

// Single-pass fused (in * suh) @ H_128 / sqrt(128) -> row-wise symmetric INT8 [-127, 127].
// Dynamic SMEM = cols * 2 bytes (<= 48 KB for cols <= 24576).
template <typename InT, bool PRE_SCALE>
__global__ __launch_bounds__(256)
void had_128_quant_int8_smem_kernel(
    const InT*  __restrict__ in_ptr,
    int8_t*     __restrict__ out_i8,
    float*      __restrict__ row_scales,
    const half* __restrict__ suh,
    const int cols
) {
    extern __shared__ half s_row[];
    __shared__ float s_amax[8];
    __shared__ float s_inv_scale;

    pdl_wait();
    const int row    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int blocks = cols >> 7;

    const InT* x_row = in_ptr + static_cast<size_t>(row) * cols;
    int8_t*    q_row = out_i8 + static_cast<size_t>(row) * cols;

    float local_amax = 0.0f;
    for (int ch = warp; ch < blocks; ch += 8) {
        float v0, v1, v2, v3;
        load4_f32(x_row + ch * 128, lane, v0, v1, v2, v3);
        if constexpr (PRE_SCALE) {
            float s0, s1, s2, s3;
            load4_f32(suh + ch * 128, lane, s0, s1, s2, s3);
            v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
        }
        had_128_warp_f32(v0, v1, v2, v3, lane, kHad128Scale);
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        store4_from_f32(s_row + ch * 128, lane, v0, v1, v2, v3);
    }

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, d));
    }
    if (lane == 0) s_amax[warp] = local_amax;
    __syncthreads();

    if (tid == 0) {
        float am = s_amax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) am = fmaxf(am, s_amax[w]);
        row_scales[row] = am * (1.0f / 127.0f);
        s_inv_scale = (am > 0.0f) ? (127.0f / am) : 0.0f;
    }
    __syncthreads();

    const float inv_scale = s_inv_scale;
    const int vecs = cols >> 2;
    for (int i = tid; i < vecs; i += 256) {
        float v0, v1, v2, v3;
        load4_f32(s_row, i, v0, v1, v2, v3);
        int q0 = __float2int_rn(v0 * inv_scale);
        int q1 = __float2int_rn(v1 * inv_scale);
        int q2 = __float2int_rn(v2 * inv_scale);
        int q3 = __float2int_rn(v3 * inv_scale);
        q0 = max(-127, min(127, q0));
        q1 = max(-127, min(127, q1));
        q2 = max(-127, min(127, q2));
        q3 = max(-127, min(127, q3));
        const uint32_t p01 = __byte_perm(static_cast<uint32_t>(q0), static_cast<uint32_t>(q1), 0x0040u);
        const uint32_t p23 = __byte_perm(static_cast<uint32_t>(q2), static_cast<uint32_t>(q3), 0x0040u);
        reinterpret_cast<uint32_t*>(q_row)[i] = __byte_perm(p01, p23, 0x5410u);
    }
    pdl_trigger();
}

} // namespace detail

template <typename InT, typename OutT, bool ALLOW_ACTIVE_T = false>
inline cudaError_t had_128_transform(
    const InT*     in,
    OutT*          out,
    const half*    pre_scale,
    const half*    post_scale,
    int            rows,
    int            cols,
    cudaStream_t   stream = nullptr,
    const int32_t* d_active_T = nullptr
) {
    if (rows <= 0 || cols <= 0) return cudaSuccess;
    if ((cols & 127) != 0) return cudaErrorInvalidValue;
    const int blocks = cols >> 7;
    const int64_t num_vecs = static_cast<int64_t>(rows) * blocks;
    const bool has_pre  = (pre_scale != nullptr);
    const bool has_post = (post_scale != nullptr);

    const bool enable_pdl = (dispatch_control().enable_pdl != 0);
    auto launch = [&](auto pre_tag, auto post_tag) -> cudaError_t {
        constexpr bool P = decltype(pre_tag)::value;
        constexpr bool Q = decltype(post_tag)::value;
        if (num_vecs >= 64) {
            const int grid = static_cast<int>((num_vecs + 7) >> 3);
            if constexpr (ALLOW_ACTIVE_T) {
                if (d_active_T != nullptr) {
                    return detail::launch_exl3_kernel(
                        enable_pdl, dim3(grid), dim3(256), 0, stream,
                        detail::had_128_kernel<InT, OutT, P, Q, 8, true>,
                        in, out, pre_scale, post_scale, num_vecs, blocks, d_active_T);
                }
            }
            return detail::launch_exl3_kernel(
                enable_pdl, dim3(grid), dim3(256), 0, stream,
                detail::had_128_kernel<InT, OutT, P, Q, 8>,
                in, out, pre_scale, post_scale, num_vecs, blocks, static_cast<const int32_t*>(nullptr));
        } else {
            return detail::launch_exl3_kernel(
                enable_pdl, dim3(static_cast<int>(num_vecs)), dim3(32), 0, stream,
                detail::had_128_kernel<InT, OutT, P, Q, 1>,
                in, out, pre_scale, post_scale, num_vecs, blocks, static_cast<const int32_t*>(nullptr));
        }
    };

    if (has_pre && has_post) return launch(std::true_type{},  std::true_type{});
    if (has_pre)             return launch(std::true_type{},  std::false_type{});
    if (has_post)            return launch(std::false_type{}, std::true_type{});
    return launch(std::false_type{}, std::false_type{});
}

template <typename InT>
inline cudaError_t had_128_quant_int8(
    const InT*   in,
    int8_t*      out_i8,
    float*       row_scales,
    const half*  suh,
    int          rows,
    int          cols,
    cudaStream_t stream = nullptr
) {
    if (rows <= 0 || cols <= 0) return cudaSuccess;
    if ((cols & 127) != 0 || cols > 24576) return cudaErrorInvalidValue;
    const size_t smem = static_cast<size_t>(cols) * sizeof(half);
    const bool enable_pdl = (dispatch_control().enable_pdl != 0);
    if (suh != nullptr) {
        return detail::launch_exl3_kernel(
            enable_pdl, dim3(rows), dim3(256), smem, stream,
            detail::had_128_quant_int8_smem_kernel<InT, true>,
            in, out_i8, row_scales, suh, cols);
    } else {
        return detail::launch_exl3_kernel(
            enable_pdl, dim3(rows), dim3(256), smem, stream,
            detail::had_128_quant_int8_smem_kernel<InT, false>,
            in, out_i8, row_scales, nullptr, cols);
    }
}

// ============================================================================
// 2. Exact `mul1` Trellis Reconstruction (FP16 [K, N], FP16 [N_slice, K], INT8 [N_slice, K])
// ============================================================================
namespace detail {

// Reconstruct rotated-basis W_hat[K, N] in FP16 (row-major [K, N]).
// Grid: (N / 128, K / 16), Block: 256 threads (8 warps = 8 adjacent n-tiles = 128 cols).
template <int BITS_X2>
__global__ __launch_bounds__(256)
void reconstruct_fp16_kn_kernel(
    const uint16_t* __restrict__ trellis,
    half*           __restrict__ out_kn,
    const int n_tiles_full
) {
    constexpr int kTileU16 = 8 * BITS_X2;
    constexpr int kTileU32 = 4 * BITS_X2;
    constexpr int kRowInt4 = 8 * (kTileU16 / 8); // 8 * BITS_X2 int4s

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kt   = blockIdx.y;
    const int nb   = blockIdx.x;

    __shared__ uint32_t s_packed[8][kTileU32];
    __shared__ half2    s_tile[16][8][8]; // 16 rows x 8 warps x 16 cols (half2)

    const uint16_t* gp = trellis + (static_cast<size_t>(kt) * n_tiles_full + nb * 8) * kTileU16;
    for (int i = tid; i < kRowInt4; i += 256) {
        reinterpret_cast<int4*>(s_packed)[i] = reinterpret_cast<const int4*>(gp)[i];
    }
    __syncthreads();

    const DqLaneMeta<BITS_X2> meta(lane);
    uint32_t b00, b01, b10, b11;
    dq8_mul1<BITS_X2>(s_packed[warp], meta, b00, b01, b10, b11);

    const half2 f00 = *reinterpret_cast<const half2*>(&b00);
    const half2 f01 = *reinterpret_cast<const half2*>(&b01);
    const half2 f10 = *reinterpret_cast<const half2*>(&b10);
    const half2 f11 = *reinterpret_cast<const half2*>(&b11);

    const half2 n0 = __shfl_down_sync(0xffffffffu, f00, 4, 32);
    const half2 n1 = __shfl_down_sync(0xffffffffu, f01, 4, 32);
    const half2 n2 = __shfl_down_sync(0xffffffffu, f10, 4, 32);
    const half2 n3 = __shfl_down_sync(0xffffffffu, f11, 4, 32);

    if (!(lane & 4)) {
        const int r0 = (lane & 3) << 1;
        const int c0 = lane >> 3;
        s_tile[r0 + 0][warp][c0]     = __halves2half2(__low2half(f00),  __low2half(n0));
        s_tile[r0 + 1][warp][c0]     = __halves2half2(__high2half(f00), __high2half(n0));
        s_tile[r0 + 8][warp][c0]     = __halves2half2(__low2half(f01),  __low2half(n1));
        s_tile[r0 + 9][warp][c0]     = __halves2half2(__high2half(f01), __high2half(n1));
        s_tile[r0 + 0][warp][c0 + 4] = __halves2half2(__low2half(f10),  __low2half(n2));
        s_tile[r0 + 1][warp][c0 + 4] = __halves2half2(__high2half(f10), __high2half(n2));
        s_tile[r0 + 8][warp][c0 + 4] = __halves2half2(__low2half(f11),  __low2half(n3));
        s_tile[r0 + 9][warp][c0 + 4] = __halves2half2(__high2half(f11), __high2half(n3));
    }
    __syncthreads();

    const int r = tid >> 4;
    const int c = tid & 15;
    const int4 val = reinterpret_cast<const int4*>(s_tile)[tid];
    reinterpret_cast<int4*>(out_kn)[(static_cast<size_t>(kt) * 16 + r) * (static_cast<size_t>(n_tiles_full) * 2) + nb * 16 + c] = val;
}

// Reconstruct rotated-basis transposed slice W_hat^T [N_slice, K] in FP16 (row-major).
// Grid: (N_slice / 32, K / 128), Block: 256 threads (8 warps = 8 k-tiles x 2 n-tiles).
template <int BITS_X2>
__global__ __launch_bounds__(256)
void reconstruct_fp16_nk_slice_kernel(
    const uint16_t* __restrict__ trellis,
    half*           __restrict__ out_nk,
    const int n_tiles_full,
    const int n_tile_offset,
    const int K
) {
    constexpr int kTileU16 = 8 * BITS_X2;
    constexpr int kTileU32 = 4 * BITS_X2;
    constexpr int kWarpInt4 = 2 * BITS_X2; // 2 n-tiles * BITS_X2 int4s

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kb   = blockIdx.y;
    const int nb   = blockIdx.x;

    __shared__ uint32_t s_packed[8][2][kTileU32];
    __shared__ uint32_t s_out[32][68]; // 32 rows x 128 halves (64 uint32 + 4 pad = 272 B -> 8.7 KB, zero bank conflicts)

    const uint16_t* gp = trellis +
        (static_cast<size_t>(kb * 8 + warp) * n_tiles_full + n_tile_offset + nb * 2) * kTileU16;
    if (lane < kWarpInt4) {
        reinterpret_cast<int4*>(s_packed[warp])[lane] = reinterpret_cast<const int4*>(gp)[lane];
    }
    __syncwarp();

    const DqLaneMeta<BITS_X2> meta(lane);
    const int col0   = lane >> 2;             // 0..7
    const int k_h2_0 = warp * 8 + (lane & 3); // k-pair index in [0..63]
    const int k_h2_1 = k_h2_0 + 4;

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        uint32_t b00, b01, b10, b11;
        dq8_mul1<BITS_X2>(s_packed[warp][ni], meta, b00, b01, b10, b11);
        const int row_n0 = ni * 16 + col0;
        const int row_n1 = row_n0 + 8;
        s_out[row_n0][k_h2_0] = b00;
        s_out[row_n0][k_h2_1] = b01;
        s_out[row_n1][k_h2_0] = b10;
        s_out[row_n1][k_h2_1] = b11;
    }
    __syncthreads();

    // 256 threads write 32 rows x 16 int4 (512 int4s total -> 2 passes of 256)
    const int k_int4 = K >> 3;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = tid + p * 256;
        const int row_n = idx >> 4;  // 0..31
        const int vec_k = idx & 15;  // 0..15 (16 int4 = 128 halves)
        const int4 val = reinterpret_cast<const int4*>(s_out[row_n])[vec_k];
        reinterpret_cast<int4*>(out_nk)[static_cast<size_t>(nb * 32 + row_n) * k_int4 + kb * 16 + vec_k] = val;
    }
}

// Reconstruct mul1 directly into transposed [N_slice, K] INT8 (row-major, zero FP16 intermediate).
// Grid: (N_slice / 32, K / 128), Block: 256 threads.
template <int BITS_X2>
__global__ __launch_bounds__(256)
void reconstruct_int8_nk_slice_kernel(
    const uint16_t* __restrict__ trellis,
    int8_t*         __restrict__ out_nk,
    const int n_tiles_full,
    const int n_tile_offset,
    const int K
) {
    constexpr int kTileU16  = 8 * BITS_X2;
    constexpr int kTileU32  = 4 * BITS_X2;
    constexpr int kWarpInt4 = 2 * BITS_X2;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kb   = blockIdx.y;
    const int nb   = blockIdx.x;

    __shared__ uint32_t s_packed[8][2][kTileU32];
    __shared__ uint32_t s_out[32][36]; // 32 rows x 128 bytes (padded to 144 B -> 4.6 KB)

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

    const int row_n = tid >> 3;
    const int vec_k = tid & 7;
    const int4 val = reinterpret_cast<const int4*>(s_out[row_n])[vec_k];
    pdl_wait();
    reinterpret_cast<int4*>(out_nk)[static_cast<size_t>(nb * 32 + row_n) * (K >> 4) + kb * 8 + vec_k] = val;
    pdl_trigger();
}

} // namespace detail

inline cudaError_t reconstruct_fp16(
    const uint16_t* trellis,
    half*           out_kn,
    int             K,
    int             N,
    int             bits_x2,
    cudaStream_t    stream = nullptr
) {
    if (K <= 0 || N <= 0) return cudaSuccess;
    if ((K & 15) != 0 || (N & 127) != 0 || !is_supported_bits_x2(bits_x2)) return cudaErrorInvalidValue;
    return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
        constexpr int BX2 = decltype(tag)::value;
        const dim3 grid(N / 128, K / 16);
        detail::reconstruct_fp16_kn_kernel<BX2><<<grid, 256, 0, stream>>>(trellis, out_kn, N / 16);
        return cudaPeekAtLastError();
    });
}

inline cudaError_t reconstruct_fp16_nk_slice(
    const uint16_t* trellis,
    half*           out_nk,
    int             K,
    int             N_full,
    int             n_offset,
    int             N_slice,
    int             bits_x2,
    cudaStream_t    stream = nullptr
) {
    if (K <= 0 || N_slice <= 0) return cudaSuccess;
    if ((K & 127) != 0 || (N_full & 31) != 0 || (n_offset & 31) != 0 || (N_slice & 31) != 0 ||
        n_offset < 0 || n_offset + N_slice > N_full || !is_supported_bits_x2(bits_x2)) {
        return cudaErrorInvalidValue;
    }
    return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
        constexpr int BX2 = decltype(tag)::value;
        const dim3 grid(N_slice / 32, K / 128);
        detail::reconstruct_fp16_nk_slice_kernel<BX2><<<grid, 256, 0, stream>>>(
            trellis, out_nk, N_full / 16, n_offset / 16, K);
        return cudaPeekAtLastError();
    });
}

inline cudaError_t reconstruct_int8_nk_slice(
    const uint16_t* trellis,
    int8_t*         out_nk,
    int             K,
    int             N_full,
    int             n_offset,
    int             N_slice,
    int             bits_x2,
    cudaStream_t    stream = nullptr
) {
    if (K <= 0 || N_slice <= 0) return cudaSuccess;
    if ((K & 127) != 0 || (N_full & 31) != 0 || (n_offset & 31) != 0 || (N_slice & 31) != 0 ||
        n_offset < 0 || n_offset + N_slice > N_full || !is_supported_bits_x2(bits_x2)) {
        return cudaErrorInvalidValue;
    }
    const bool enable_pdl = (dispatch_control().enable_pdl != 0);
    return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
        constexpr int BX2 = decltype(tag)::value;
        const dim3 grid(N_slice / 32, K / 128);
        return detail::launch_exl3_kernel(
            enable_pdl, grid, dim3(256), 0, stream,
            detail::reconstruct_int8_nk_slice_kernel<BX2>,
            trellis, out_nk, N_full / 16, n_offset / 16, K);
    });
}

// ============================================================================
// 3. High-Throughput Decode/Verify T=1..64 Dense GEMV/GEMM (`exl3_mul1_gemm_decode`)
// ============================================================================
// Architecture:
//   - T=1..32: 256 threads/CTA (8 warps: WN=2 along N x WK=4 along K, 128 output cols/CTA).
//     ROWS in {1, 8, 16, 32} (MT=1/2 full m16n8k16), amortizing each 16x16 trellis decode across up to 32 rows.
//   - T=33..64: 512 threads/CTA (16 warps: WN=4 along N x WK=4 along K, WNT=2 tiles/warp, 128 cols/CTA).
//     ROWS=64 (MT=4 full m16n8k16), amortizing each 16x16 trellis decode across 64 rows with identical WK=4
//     K-reduction order (0-bit row invariance vs M=1!).
//   - Blackwell PDL: prologue `cp.async` trellis prefetch executes BEFORE `griddepcontrol.wait` to overlap
//     upstream norm/epilogue with cold HBM trellis loads; `griddepcontrol.launch_dependents` fires pre-epilogue.
//   - Blackwell DSMEM Thread-Block-Cluster Split-K (`CLUSTER_SK in {2, 4}`): folds partials across ranks in
//     DSMEM (`cluster.map_shared_rank`) + rank-0 `had_128 + svh + bias + epilogue` with ZERO HBM partial traffic
//     and ZERO second reduce kernel launch.
//   - Optional fused `Exl3Epilogue::CLAMPED_RELU2` (PTX `tanh.approx.f32`) directly after `had_128 + svh + bias`.
namespace detail {

// Fused input-had_128 + trellis decode body for T = 1 (or fallback T <= 8 when no x_had workspace).
// Supports both single-projection (`nb = local_nb, global_nb = local_nb`) and horizontally batched projections.
template <int BITS_X2, int ROWS, bool IS_CLUSTER, bool SPLIT_K, typename InT, typename OutT>
__device__ __forceinline__ void exl3_mul1_decode_fused_body(
    const InT*      __restrict__ X,        // [T, K] FP16 or BF16
    const uint16_t* __restrict__ trellis,  // [K/16, N/16, 8 * BITS_X2]
    const half*     __restrict__ suh,      // [K] FP16 (optional)
    const half*     __restrict__ svh,      // [N] FP16 (only used when !SPLIT_K)
    const half*     __restrict__ bias,     // [N] FP16 (optional, only used when !SPLIT_K)
    OutT*           __restrict__ Y,        // [T, N] (used when !SPLIT_K)
    float*          __restrict__ partials, // [total_n_chunks, T, SK, 128] FP32 (used when SPLIT_K)
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
    const int          nb,
    const int          global_nb,
    const int          sk,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param
) {
    static_assert(ROWS == 1 || ROWS == 8, "fused decode supports ROWS in {1, 8}");
    static_assert(!(IS_CLUSTER && SPLIT_K), "IS_CLUSTER cannot combine with HBM SPLIT_K");
    constexpr int WK       = 4;
    constexpr int WNT      = 4;
    constexpr int kTileU32 = 4 * BITS_X2;
    constexpr int kTileU16 = 8 * BITS_X2;
    constexpr int kWarpU4  = WNT * BITS_X2;
    constexpr int STAGES   = (BITS_X2 <= 8) ? 4 : 3;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wn   = warp & 1;
    const int wk   = warp >> 1;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int sk_eff = (IS_CLUSTER || SPLIT_K) ? SK : 1;

    const int n_tiles  = N >> 4;
    const int k_slices = K >> 4;

    const int sk_beg = (k_slices * sk) / sk_eff;
    const int sk_end = (k_slices * (sk + 1)) / sk_eff;
    const int sk_len = sk_end - sk_beg;

    const int chunk = (sk_len + WK - 1) / WK;
    const int ks0   = sk_beg + wk * chunk;
    const int myn   = max(0, min(chunk, sk_end - ks0));

    union alignas(16) ShMem {
        struct {
            uint4 stage[8][STAGES][kWarpU4];
            half  x_had[8][ROWS][128];
        } k;
        float red[WK][ROWS][132];
    };
    __shared__ ShMem sh;

    const DqLaneMeta<BITS_X2> dq_meta(lane);

    float acc_lo[WNT * 2][2];
    #pragma unroll
    for (int f = 0; f < WNT * 2; ++f) {
        acc_lo[f][0] = 0.0f;
        acc_lo[f][1] = 0.0f;
    }

    const size_t slice_stride_u4 = static_cast<size_t>(n_tiles) * BITS_X2;
    const uint4* g_base_u4 = reinterpret_cast<const uint4*>(
        trellis + (static_cast<size_t>(ks0) * n_tiles + nb * 8 + wn * WNT) * kTileU16
    );
    const bool r0_ok = (ROWS == 1) ? (g == 0) : (g < T);
    const int  n_rows_eff = (ROWS == 1) ? 1 : T;

    // Issue prologue static trellis loads BEFORE pdl_wait() to overlap with upstream kernel epilogue!
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < myn) {
            const uint4* src = g_base_u4 + static_cast<size_t>(s) * slice_stride_u4;
            uint4* dst = sh.k.stage[warp][s];
            #pragma unroll
            for (int idx = lane; idx < kWarpU4; idx += 32) {
                cp_async_cg_16_l2_256b(dst + idx, src + idx);
            }
        }
        cp_async_commit();
    }

    pdl_wait();

    int rd_stage = 0;
    int wr_stage = STAGES - 1;
    int cur_had_ch = -1;

    for (int i = 0; i < myn; ++i) {
        const int ks_cur = ks0 + i;
        const int ch = ks_cur >> 3;
        if (ch != cur_had_ch) {
            cur_had_ch = ch;
            float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
            if (suh != nullptr) {
                load4_f32(suh + ch * 128, lane, s0, s1, s2, s3);
            }
            for (int r = 0; r < n_rows_eff; ++r) {
                float v0, v1, v2, v3;
                load4_f32(X + static_cast<size_t>(r) * K + ch * 128, lane, v0, v1, v2, v3);
                if (suh != nullptr) {
                    v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
                }
                had_128_warp_f32(v0, v1, v2, v3, lane, kHad128Scale);
                store4_from_f32(sh.k.x_had[warp][r], lane, v0, v1, v2, v3);
            }
            __syncwarp();
        }

        cp_async_wait<STAGES - 2>();
        __syncwarp();

        const int pf_i = i + (STAGES - 1);
        if (pf_i < myn) {
            const uint4* src = g_base_u4 + static_cast<size_t>(pf_i) * slice_stride_u4;
            uint4* dst = sh.k.stage[warp][wr_stage];
            #pragma unroll
            for (int idx = lane; idx < kWarpU4; idx += 32) {
                cp_async_cg_16_l2_256b(dst + idx, src + idx);
            }
        }
        cp_async_commit();

        const int sub_k = ks_cur & 7;
        const uint32_t* xh_r0 = r0_ok
            ? reinterpret_cast<const uint32_t*>(sh.k.x_had[warp][(ROWS == 1) ? 0 : g])
            : nullptr;
        const uint32_t a0 = r0_ok ? xh_r0[sub_k * 8 + t4]     : 0u;
        const uint32_t a2 = r0_ok ? xh_r0[sub_k * 8 + t4 + 4] : 0u;

        const uint32_t* tile_base = reinterpret_cast<const uint32_t*>(sh.k.stage[warp][rd_stage]);
        #pragma unroll
        for (int ni = 0; ni < WNT; ++ni) {
            uint32_t b00, b01, b10, b11;
            dq8_mul1<BITS_X2>(tile_base + ni * kTileU32, dq_meta, b00, b01, b10, b11);
            mma_f16_m16n8k16_r8_f32(acc_lo[ni * 2 + 0][0], acc_lo[ni * 2 + 0][1], a0, a2, b00, b01);
            mma_f16_m16n8k16_r8_f32(acc_lo[ni * 2 + 1][0], acc_lo[ni * 2 + 1][1], a0, a2, b10, b11);
        }

        rd_stage = (rd_stage + 1 == STAGES) ? 0 : (rd_stage + 1);
        wr_stage = (wr_stage + 1 == STAGES) ? 0 : (wr_stage + 1);
    }

    cp_async_wait<0>();
    pdl_trigger();
    __syncthreads();

    if (r0_ok) {
        const int gr = (ROWS == 1) ? 0 : g;
        #pragma unroll
        for (int f = 0; f < WNT * 2; ++f) {
            const int col = wn * 64 + f * 8 + t4 * 2;
            *reinterpret_cast<float2*>(&sh.red[wk][gr][col]) = make_float2(acc_lo[f][0], acc_lo[f][1]);
        }
    }
    __syncthreads();

    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (warp < n_rows_eff) {
        #pragma unroll
        for (int k = 0; k < WK; ++k) {
            const float4 v = reinterpret_cast<const float4*>(sh.red[k][warp])[lane];
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
    }

    if constexpr (IS_CLUSTER) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if (warp < n_rows_eff) {
            reinterpret_cast<float4*>(sh.red[0][warp])[lane] = sum;
        }
        cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
        cluster.sync();
        if (sk == 0 && warp < n_rows_eff) {
            for (int r = 1; r < SK; ++r) {
                const float* peer_row = cluster.map_shared_rank(sh.red[0][warp], r);
                const float4 pv = reinterpret_cast<const float4*>(peer_row)[lane];
                sum.x += pv.x;
                sum.y += pv.y;
                sum.z += pv.z;
                sum.w += pv.w;
            }
        }
        cluster.sync();
        if (sk == 0 && warp < n_rows_eff) {
            had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
            if (svh != nullptr) {
                float s0, s1, s2, s3;
                load4_f32(svh + nb * 128, lane, s0, s1, s2, s3);
                sum.x *= s0; sum.y *= s1; sum.z *= s2; sum.w *= s3;
            }
            if (bias != nullptr) {
                float b0, b1, b2, b3;
                load4_f32(bias + nb * 128, lane, b0, b1, b2, b3);
                sum.x += b0; sum.y += b1; sum.z += b2; sum.w += b3;
            }
            apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
            store4_from_f32(Y + static_cast<size_t>(warp) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
        }
#endif
    } else if (warp < n_rows_eff) {
        if constexpr (SPLIT_K) {
            float* dst = partials + ((static_cast<size_t>(global_nb) * T + warp) * SK + sk) * 128ULL;
            reinterpret_cast<float4*>(dst)[lane] = sum;
        } else {
            had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
            if (svh != nullptr) {
                float s0, s1, s2, s3;
                load4_f32(svh + nb * 128, lane, s0, s1, s2, s3);
                sum.x *= s0; sum.y *= s1; sum.z *= s2; sum.w *= s3;
            }
            if (bias != nullptr) {
                float b0, b1, b2, b3;
                load4_f32(bias + nb * 128, lane, b0, b1, b2, b3);
                sum.x += b0; sum.y += b1; sum.z += b2; sum.w += b3;
            }
            apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
            store4_from_f32(Y + static_cast<size_t>(warp) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
        }
    }
}

template <int BITS_X2, int ROWS, bool SPLIT_K, typename InT, typename OutT>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_decode_fused_kernel(
    const InT*      __restrict__ X,
    const uint16_t* __restrict__ trellis,
    const half*     __restrict__ suh,
    const half*     __restrict__ svh,
    const half*     __restrict__ bias,
    OutT*           __restrict__ Y,
    float*          __restrict__ partials,
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param
) {
    const int nb = blockIdx.x;
    const int sk = SPLIT_K ? blockIdx.y : 0;
    exl3_mul1_decode_fused_body<BITS_X2, ROWS, false, SPLIT_K, InT, OutT>(
        X, trellis, suh, svh, bias, Y, partials, T, K, N, SK, nb, nb, sk, epilogue, epilogue_param, inv_epilogue_param);
}

template <int BITS_X2, int ROWS, typename InT, typename OutT>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_decode_fused_cluster_kernel(
    const InT*      __restrict__ X,
    const uint16_t* __restrict__ trellis,
    const half*     __restrict__ suh,
    const half*     __restrict__ svh,
    const half*     __restrict__ bias,
    OutT*           __restrict__ Y,
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param
) {
    const int nb = blockIdx.x / SK;
    const int sk = blockIdx.x % SK;
    exl3_mul1_decode_fused_body<BITS_X2, ROWS, true, false, InT, OutT>(
        X, trellis, suh, svh, bias, Y, nullptr, T, K, N, SK, nb, nb, sk, epilogue, epilogue_param, inv_epilogue_param);
}

// Pre-rotated dense decode/verify body for ROWS in {8, 16, 32} (MT=1/2 full m16n8k16).
// Supports both single-projection (`nb = local_nb, global_nb = local_nb`) and horizontally batched projections.
// Wave F2-A2 / Wave N6-4 / PR #64: Zero-initialized 128B-padded atomic completion counters for deterministic
// single-launch Fused Last-CTA HBM Split-K (`atom.acq_rel.gpu` + `cg` L2 partials + `st.release.gpu` reset).
// Callers running concurrent streams pass dedicated 128B-padded per-stream `fsk_done` buffers (`256 * 32` u32 = 32 KiB)
// for 0% collision probability; callers passing `fsk_done == nullptr` use 128B-padded SplitMix-keyed BSS tables.
static constexpr int kExl3MoeFskMaxCounters = 4096;
static __device__ alignas(128) uint32_t g_exl3_decode_sk_done[32][256][32];
static __device__ alignas(128) uint32_t g_exl3_moe_sk_done[4][kExl3MoeFskMaxCounters][32];

__device__ __forceinline__ uint32_t exl3_fsk_slot(const void* partials) {
    uint64_t x = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(partials)) >> 8;
    x ^= x >> 17;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 31;
    return static_cast<uint32_t>(x & 31ULL);
}

__device__ __forceinline__ uint32_t* exl3_fsk_counter_ptr(
    uint32_t* fsk_done, const void* partials, int global_nb
) {
    if (fsk_done != nullptr) {
        return fsk_done + (static_cast<size_t>(global_nb) << 5); // 128B-padded per global_nb
    }
    return &g_exl3_decode_sk_done[exl3_fsk_slot(partials)][global_nb][0];
}

__device__ __forceinline__ uint32_t* exl3_moe_fsk_counter_ptr(
    const void* partials, int ctr_idx
) {
    return &g_exl3_moe_sk_done[exl3_fsk_slot(partials) & 3u][ctr_idx][0];
}

__device__ __forceinline__ void exl3_st_release_gpu_u32(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(addr), "r"(val) : "memory");
#else
    atomicExch(addr, val);
#endif
}

__device__ __forceinline__ uint32_t exl3_atomic_add_acq_rel_gpu(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n"
                 : "=r"(prev) : "l"(addr), "r"(val) : "memory");
    return prev;
#else
    __threadfence();
    return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void exl3_st_global_cg_f4(float* ptr, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ float4 exl3_ld_global_cg_f4(const float* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}

template <int BITS_X2, int ROWS, bool IS_CLUSTER, bool SPLIT_K, typename OutT, bool FUSED_SK = false, bool HAS_ACTIVE_T = false>
__device__ __forceinline__ void exl3_mul1_decode_body(
    const half*     __restrict__ X_had,    // [T, K] FP16
    const uint16_t* __restrict__ trellis,  // [K/16, N/16, 8 * BITS_X2]
    const half*     __restrict__ svh,      // [N] FP16 (only used when !SPLIT_K)
    const half*     __restrict__ bias,     // [N] FP16 (optional, only used when !SPLIT_K)
    OutT*           __restrict__ Y,        // [T, N] (used when !SPLIT_K)
    float*          __restrict__ partials, // [total_n_chunks, T, SK, 128] FP32 (used when SPLIT_K)
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
    const int          nb,
    const int          global_nb,
    const int          sk,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    uint32_t*      __restrict__ fsk_done = nullptr,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    static_assert(ROWS == 8 || ROWS == 16 || ROWS == 32, "ROWS must be 8, 16, or 32");
    static_assert(!(IS_CLUSTER && SPLIT_K), "IS_CLUSTER cannot combine with HBM SPLIT_K");
    constexpr int WK       = 4;
    constexpr int WNT      = 4;                 // 4 n-tiles (64 cols) per warp -> 128 cols/CTA
    constexpr int MT       = (ROWS == 32) ? 2 : 1;
    constexpr int kTileU32 = 4 * BITS_X2;       // uint32 per 16x16 tile
    constexpr int kTileU16 = 8 * BITS_X2;
    constexpr int kWarpU4  = WNT * BITS_X2;     // uint4 (16B) per warp per k-tile
    constexpr int STAGES   = (BITS_X2 <= 8) ? 4 : 3;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wn   = warp & 1;   // 0..1
    const int wk   = warp >> 1;  // 0..3
    const int g    = lane >> 2;  // 0..7 (MMA row group)
    const int t4   = lane & 3;   // 0..3 (MMA pair index)

    const int sk_eff = (IS_CLUSTER || SPLIT_K) ? SK : 1;

    const int n_tiles  = N >> 4;
    const int k_slices = K >> 4;

    // Partition k_slices across sk_eff blocks, then across WK warps
    const int sk_beg = (k_slices * sk) / sk_eff;
    const int sk_end = (k_slices * (sk + 1)) / sk_eff;
    const int sk_len = sk_end - sk_beg;

    const int chunk = (sk_len + WK - 1) / WK;
    const int ks0   = sk_beg + wk * chunk;
    const int myn   = max(0, min(chunk, sk_end - ks0));

    // Disjoint-lifetime shared memory union (<= 24 KB for all bitrates)
    union alignas(16) ShMem {
        uint4 stage[8][STAGES][kWarpU4]; // warp-private async trellis ring
        float red[WK][8][132];           // 4 x 8 x 132 x 4B = 16,896 B (16B aligned, bank-conflict-free)
    };
    __shared__ ShMem sh;

    const DqLaneMeta<BITS_X2> dq_meta(lane);

    // Accumulators: MT row-tiles x 8 MMA n-frags
    float acc_lo[MT][WNT * 2][2];
    float acc_hi[MT][WNT * 2][2];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int f = 0; f < WNT * 2; ++f) {
            acc_lo[mt][f][0] = 0.0f; acc_lo[mt][f][1] = 0.0f;
            if constexpr (ROWS >= 16) {
                acc_hi[mt][f][0] = 0.0f; acc_hi[mt][f][1] = 0.0f;
            }
        }
    }

    const size_t slice_stride_u4 = static_cast<size_t>(n_tiles) * BITS_X2;
    const uint4* g_base_u4 = reinterpret_cast<const uint4*>(
        trellis + (static_cast<size_t>(ks0) * n_tiles + nb * 8 + wn * WNT) * kTileU16
    );
    const uint32_t* A_h2 = reinterpret_cast<const uint32_t*>(X_had);
    const size_t a_row_stride_h2 = static_cast<size_t>(K >> 1);

    // Prologue: issue STAGES - 1 static trellis prefetch stages BEFORE pdl_wait()!
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < myn) {
            const uint4* src = g_base_u4 + static_cast<size_t>(s) * slice_stride_u4;
            uint4* dst = sh.stage[warp][s];
            #pragma unroll
            for (int idx = lane; idx < kWarpU4; idx += 32) {
                cp_async_cg_16_l2_256b(dst + idx, src + idx);
            }
        }
        cp_async_commit();
    }

    pdl_wait();

    const int eff_T = HAS_ACTIVE_T ? exl3_load_eff_T(T, d_active_T) : T;
    const bool r0_ok = (g < eff_T);
    const bool r1_ok = (ROWS >= 16) && ((g + 8) < eff_T);
    const bool r2_ok = (ROWS == 32) && ((g + 16) < eff_T);
    const bool r3_ok = (ROWS == 32) && ((g + 24) < eff_T);
    const uint32_t* A_r0 = r0_ok ? (A_h2 + static_cast<size_t>(g) * a_row_stride_h2)      : nullptr;
    const uint32_t* A_r1 = r1_ok ? (A_h2 + static_cast<size_t>(g + 8) * a_row_stride_h2)  : nullptr;
    const uint32_t* A_r2 = r2_ok ? (A_h2 + static_cast<size_t>(g + 16) * a_row_stride_h2) : nullptr;
    const uint32_t* A_r3 = r3_ok ? (A_h2 + static_cast<size_t>(g + 24) * a_row_stride_h2) : nullptr;

    int rd_stage = 0;
    int wr_stage = STAGES - 1;

    // Main K-loop (ZERO __syncthreads() — 100% independent warp streaming!)
    for (int i = 0; i < myn; ++i) {
        cp_async_wait<STAGES - 2>();
        __syncwarp();

        // Issue prefetch for (i + STAGES - 1) before compute to overlap with MMA/dequant
        const int pf_i = i + (STAGES - 1);
        if (pf_i < myn) {
            const uint4* src = g_base_u4 + static_cast<size_t>(pf_i) * slice_stride_u4;
            uint4* dst = sh.stage[warp][wr_stage];
            #pragma unroll
            for (int idx = lane; idx < kWarpU4; idx += 32) {
                cp_async_cg_16_l2_256b(dst + idx, src + idx);
            }
        }
        cp_async_commit();

        // Load A fragments for k-slice (ks0 + i)
        const size_t a_col = static_cast<size_t>(ks0 + i) * 8ULL + t4;
        const uint32_t a0 = r0_ok ? A_r0[a_col]     : 0u;
        const uint32_t a2 = r0_ok ? A_r0[a_col + 4] : 0u;
        const uint32_t a1 = r1_ok ? A_r1[a_col]     : 0u;
        const uint32_t a3 = r1_ok ? A_r1[a_col + 4] : 0u;

        uint32_t b_a0 = 0u, b_a1 = 0u, b_a2 = 0u, b_a3 = 0u;
        if constexpr (ROWS == 32) {
            b_a0 = r2_ok ? A_r2[a_col]     : 0u;
            b_a2 = r2_ok ? A_r2[a_col + 4] : 0u;
            b_a1 = r3_ok ? A_r3[a_col]     : 0u;
            b_a3 = r3_ok ? A_r3[a_col + 4] : 0u;
        }

        const uint32_t* tile_base = reinterpret_cast<const uint32_t*>(sh.stage[warp][rd_stage]);

        #pragma unroll
        for (int ni = 0; ni < WNT; ++ni) {
            uint32_t b00, b01, b10, b11;
            dq8_mul1<BITS_X2>(tile_base + ni * kTileU32, dq_meta, b00, b01, b10, b11);
            if constexpr (ROWS == 8) {
                mma_f16_m16n8k16_r8_f32(acc_lo[0][ni * 2 + 0][0], acc_lo[0][ni * 2 + 0][1], a0, a2, b00, b01);
                mma_f16_m16n8k16_r8_f32(acc_lo[0][ni * 2 + 1][0], acc_lo[0][ni * 2 + 1][1], a0, a2, b10, b11);
            } else {
                mma_f16_m16n8k16_f32(acc_lo[0][ni * 2 + 0][0], acc_lo[0][ni * 2 + 0][1],
                                     acc_hi[0][ni * 2 + 0][0], acc_hi[0][ni * 2 + 0][1],
                                     a0, a1, a2, a3, b00, b01);
                mma_f16_m16n8k16_f32(acc_lo[0][ni * 2 + 1][0], acc_lo[0][ni * 2 + 1][1],
                                     acc_hi[0][ni * 2 + 1][0], acc_hi[0][ni * 2 + 1][1],
                                     a0, a1, a2, a3, b10, b11);
                if constexpr (ROWS == 32) {
                    mma_f16_m16n8k16_f32(acc_lo[1][ni * 2 + 0][0], acc_lo[1][ni * 2 + 0][1],
                                         acc_hi[1][ni * 2 + 0][0], acc_hi[1][ni * 2 + 0][1],
                                         b_a0, b_a1, b_a2, b_a3, b00, b01);
                    mma_f16_m16n8k16_f32(acc_lo[1][ni * 2 + 1][0], acc_lo[1][ni * 2 + 1][1],
                                         acc_hi[1][ni * 2 + 1][0], acc_hi[1][ni * 2 + 1][1],
                                         b_a0, b_a1, b_a2, b_a3, b10, b11);
                }
            }
        }

        rd_stage = (rd_stage + 1 == STAGES) ? 0 : (rd_stage + 1);
        wr_stage = (wr_stage + 1 == STAGES) ? 0 : (wr_stage + 1);
    }

    // Drain any outstanding async copies before repurposing SMEM for reduction
    cp_async_wait<0>();
    if constexpr (!(SPLIT_K && FUSED_SK)) pdl_trigger();
    __syncthreads();

    constexpr int PASSES = ROWS / 8;
    #pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if constexpr (!IS_CLUSTER) {
            if (pass > 0) __syncthreads();
        }
        const int row_base = pass * 8;
        if (row_base >= eff_T) break;

        const int mt = pass >> 1;
        const int hi = pass & 1;

        // Store this warp's partial sums into sh.red[wk][g][col]
        if (row_base + g < eff_T) {
            #pragma unroll
            for (int f = 0; f < WNT * 2; ++f) {
                const int col = wn * 64 + f * 8 + t4 * 2;
                const float v0 = (hi == 0) ? acc_lo[mt][f][0] : acc_hi[mt][f][0];
                const float v1 = (hi == 0) ? acc_lo[mt][f][1] : acc_hi[mt][f][1];
                *reinterpret_cast<float2*>(&sh.red[wk][g][col]) = make_float2(v0, v1);
            }
        }
        __syncthreads();

        const int tok = row_base + warp;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tok < eff_T) {
            #pragma unroll
            for (int k = 0; k < WK; ++k) {
                const float4 v = reinterpret_cast<const float4*>(sh.red[k][warp])[lane];
                sum.x += v.x;
                sum.y += v.y;
                sum.z += v.z;
                sum.w += v.w;
            }
        }

        if constexpr (IS_CLUSTER) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            if (tok < eff_T) {
                reinterpret_cast<float4*>(sh.red[0][warp])[lane] = sum;
            }
            cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
            cluster.sync();
            if (sk == 0 && tok < eff_T) {
                for (int r = 1; r < SK; ++r) {
                    const float* peer_row = cluster.map_shared_rank(sh.red[0][warp], r);
                    const float4 pv = reinterpret_cast<const float4*>(peer_row)[lane];
                    sum.x += pv.x;
                    sum.y += pv.y;
                    sum.z += pv.z;
                    sum.w += pv.w;
                }
            }
            cluster.sync();
            if (sk == 0 && tok < eff_T) {
                had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                if (svh != nullptr) {
                    float s0, s1, s2, s3;
                    load4_f32(svh + nb * 128, lane, s0, s1, s2, s3);
                    sum.x *= s0; sum.y *= s1; sum.z *= s2; sum.w *= s3;
                }
                if (bias != nullptr) {
                    float b0, b1, b2, b3;
                    load4_f32(bias + nb * 128, lane, b0, b1, b2, b3);
                    sum.x += b0; sum.y += b1; sum.z += b2; sum.w += b3;
                }
                apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
                store4_from_f32(Y + static_cast<size_t>(tok) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
            }
#endif
        } else if (tok < eff_T) {
            if constexpr (SPLIT_K) {
                float* dst = partials + ((static_cast<size_t>(global_nb) * T + tok) * SK + sk) * 128ULL;
                if constexpr (FUSED_SK) {
                    exl3_st_global_cg_f4(dst + lane * 4, sum);
                } else {
                    reinterpret_cast<float4*>(dst)[lane] = sum;
                }
            } else {
                had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                if (svh != nullptr) {
                    float s0, s1, s2, s3;
                    load4_f32(svh + nb * 128, lane, s0, s1, s2, s3);
                    sum.x *= s0; sum.y *= s1; sum.z *= s2; sum.w *= s3;
                }
                if (bias != nullptr) {
                    float b0, b1, b2, b3;
                    load4_f32(bias + nb * 128, lane, b0, b1, b2, b3);
                    sum.x += b0; sum.y += b1; sum.z += b2; sum.w += b3;
                }
                apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
                store4_from_f32(Y + static_cast<size_t>(tok) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
            }
        }
    }

    if constexpr (SPLIT_K && FUSED_SK) {
        __syncthreads();
        __shared__ int s_is_last;
        if (tid == 0) {
            uint32_t* done_ptr = exl3_fsk_counter_ptr(fsk_done, partials, global_nb);
            const uint32_t done = exl3_atomic_add_acq_rel_gpu(done_ptr, 1u) + 1u;
            const int last = (done == static_cast<uint32_t>(SK)) ? 1 : 0;
            if (last) exl3_st_release_gpu_u32(done_ptr, 0u);
            s_is_last = last;
        }
        __syncthreads();
        if (s_is_last) {
            float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
            if (svh != nullptr) load4_f32(svh + nb * 128, lane, sv0, sv1, sv2, sv3);
            float bi0 = 0.0f, bi1 = 0.0f, bi2 = 0.0f, bi3 = 0.0f;
            if (bias != nullptr) load4_f32(bias + nb * 128, lane, bi0, bi1, bi2, bi3);
            for (int tok = warp; tok < eff_T; tok += 8) {
                const float* src = partials + ((static_cast<size_t>(global_nb) * T + tok) * SK) * 128ULL;
                float4 rsum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int s = 0; s < SK; ++s) {
                    const float4 v = exl3_ld_global_cg_f4(src + (s * 32 + lane) * 4);
                    rsum.x += v.x; rsum.y += v.y; rsum.z += v.z; rsum.w += v.w;
                }
                had_128_warp_f32(rsum.x, rsum.y, rsum.z, rsum.w, lane, kHad128Scale);
                if (svh != nullptr) { rsum.x *= sv0; rsum.y *= sv1; rsum.z *= sv2; rsum.w *= sv3; }
                if (bias != nullptr) { rsum.x += bi0; rsum.y += bi1; rsum.z += bi2; rsum.w += bi3; }
                apply_epilogue4_f32(rsum.x, rsum.y, rsum.z, rsum.w, epilogue, epilogue_param, inv_epilogue_param);
                store4_from_f32(Y + static_cast<size_t>(tok) * N + nb * 128, lane, rsum.x, rsum.y, rsum.z, rsum.w);
            }
        }
        pdl_trigger();
    }
}

template <int BITS_X2, int ROWS, typename OutT, bool HAS_ACTIVE_T = false>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_decode_fsk_kernel(
    const half*     __restrict__ X_had,
    const uint16_t* __restrict__ trellis,
    const half*     __restrict__ svh,
    const half*     __restrict__ bias,
    OutT*           __restrict__ Y,
    float*          __restrict__ partials,
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    uint32_t*      __restrict__ fsk_done = nullptr,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    const int nb = blockIdx.x;
    const int sk = blockIdx.y;
    exl3_mul1_decode_body<BITS_X2, ROWS, false, true, OutT, true, HAS_ACTIVE_T>(
        X_had, trellis, svh, bias, Y, partials, T, K, N, SK, nb, nb, sk, epilogue, epilogue_param, inv_epilogue_param, fsk_done, d_active_T);
}

template <int BITS_X2, int ROWS, bool SPLIT_K, typename OutT, bool HAS_ACTIVE_T = false>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_decode_kernel(
    const half*     __restrict__ X_had,
    const uint16_t* __restrict__ trellis,
    const half*     __restrict__ svh,
    const half*     __restrict__ bias,
    OutT*           __restrict__ Y,
    float*          __restrict__ partials,
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    const int nb = blockIdx.x;
    const int sk = SPLIT_K ? blockIdx.y : 0;
    exl3_mul1_decode_body<BITS_X2, ROWS, false, SPLIT_K, OutT, false, HAS_ACTIVE_T>(
        X_had, trellis, svh, bias, Y, partials, T, K, N, SK, nb, nb, sk, epilogue, epilogue_param, inv_epilogue_param, nullptr, d_active_T);
}

template <int BITS_X2, int ROWS, typename OutT, bool HAS_ACTIVE_T = false>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_decode_cluster_kernel(
    const half*     __restrict__ X_had,
    const uint16_t* __restrict__ trellis,
    const half*     __restrict__ svh,
    const half*     __restrict__ bias,
    OutT*           __restrict__ Y,
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    const int nb = blockIdx.x / SK;
    const int sk = blockIdx.x % SK;
    exl3_mul1_decode_body<BITS_X2, ROWS, true, false, OutT, false, HAS_ACTIVE_T>(
        X_had, trellis, svh, bias, Y, nullptr, T, K, N, SK, nb, nb, sk, epilogue, epilogue_param, inv_epilogue_param, nullptr, d_active_T);
}

// Cooperative CTA-shared input-had_128 + trellis decode/verify body for T = 2..16 (single-launch!).
// Cooperatively rotates X[0..T-1, ch_beg..ch_end) * suh ONCE per CTA into dynamic SMEM while
// prologue trellis cp.async loads are in flight -> 64 regs (ROWS=8, 4 CTAs/SM) / 80 regs (ROWS=16, 3 CTAs/SM)
// and ZERO had_128 / barriers inside the hot K-loop!
template <int BITS_X2, int ROWS, bool IS_CLUSTER, bool SPLIT_K, typename InT, typename OutT, bool FUSED_SK = false, bool HAS_ACTIVE_T = false>
__device__ __forceinline__ void exl3_mul1_decode_coop_body(
    const InT*      __restrict__ X,
    const uint16_t* __restrict__ trellis,
    const half*     __restrict__ suh,
    const half*     __restrict__ svh,
    const half*     __restrict__ bias,
    OutT*           __restrict__ Y,
    float*          __restrict__ partials,
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
    const int          nb,
    const int          global_nb,
    const int          sk,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    uint32_t*      __restrict__ fsk_done = nullptr,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    static_assert(ROWS == 1 || ROWS == 8 || ROWS == 16, "coop decode supports ROWS in {1, 8, 16}");
    static_assert(!(IS_CLUSTER && SPLIT_K), "IS_CLUSTER cannot combine with HBM SPLIT_K");
    constexpr int WK       = 4;
    constexpr int WNT      = 4;
    constexpr int RED_ROWS = (ROWS == 1) ? 1 : 8;
    constexpr int kTileU32 = 4 * BITS_X2;
    constexpr int kTileU16 = 8 * BITS_X2;
    constexpr int kWarpU4  = WNT * BITS_X2;
    constexpr int STAGES   = (ROWS == 16 && BITS_X2 >= 6) ? 3 : ((BITS_X2 <= 8) ? 4 : 3);
    constexpr size_t kStageBytes = 8ULL * STAGES * kWarpU4 * sizeof(uint4);

    extern __shared__ uint4 s_dyn[];
    uint4* sh_stage = s_dyn;
    half*  sh_xh    = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(s_dyn) + kStageBytes);
    float* sh_red   = reinterpret_cast<float*>(s_dyn);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wn   = warp & 1;
    const int wk   = warp >> 1;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int sk_eff = (IS_CLUSTER || SPLIT_K) ? SK : 1;

    const int n_tiles  = N >> 4;
    const int k_slices = K >> 4;

    const int sk_beg = (k_slices * sk) / sk_eff;
    const int sk_end = (k_slices * (sk + 1)) / sk_eff;
    const int sk_len = sk_end - sk_beg;

    const int chunk = (sk_len + WK - 1) / WK;
    const int ks0   = sk_beg + wk * chunk;
    const int myn   = max(0, min(chunk, sk_end - ks0));

    const int ch_beg = sk_beg >> 3;
    const int ch_end = (sk_end + 7) >> 3;
    const int n_ch   = ch_end - ch_beg;

    const size_t slice_stride_u4 = static_cast<size_t>(n_tiles) * BITS_X2;
    const uint4* g_base_u4 = reinterpret_cast<const uint4*>(
        trellis + (static_cast<size_t>(ks0) * n_tiles + nb * 8 + wn * WNT) * kTileU16
    );

    // 1. Issue prologue static trellis loads BEFORE pdl_wait()!
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < myn) {
            const uint4* src = g_base_u4 + static_cast<size_t>(s) * slice_stride_u4;
            uint4* dst = sh_stage + (warp * STAGES + s) * kWarpU4;
            #pragma unroll
            for (int idx = lane; idx < kWarpU4; idx += 32) {
                cp_async_cg_16_l2_256b(dst + idx, src + idx);
            }
        }
        cp_async_commit();
    }

    pdl_wait();

    // 2. Cooperatively rotate X[0..eff_T-1, ch_beg..ch_end) * suh ONCE across all 8 warps into sh_xh!
    const int eff_T = HAS_ACTIVE_T ? exl3_load_eff_T(T, d_active_T) : T;
    const int n_rows_coop = (ROWS == 1) ? 1 : eff_T;
    const int total_jobs = n_rows_coop * n_ch;
    for (int job = warp; job < total_jobs; job += 8) {
        const int r    = (ROWS == 1) ? 0 : (job / n_ch);
        const int ch_i = (ROWS == 1) ? job : (job - r * n_ch);
        const int ch   = ch_beg + ch_i;
        float v0, v1, v2, v3;
        load4_f32(X + static_cast<size_t>(r) * K + ch * 128, lane, v0, v1, v2, v3);
        if (suh != nullptr) {
            float s0, s1, s2, s3;
            load4_f32(suh + ch * 128, lane, s0, s1, s2, s3);
            v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
        }
        had_128_warp_f32(v0, v1, v2, v3, lane, kHad128Scale);
        store4_from_f32(sh_xh + (r * n_ch + ch_i) * 128, lane, v0, v1, v2, v3);
    }
    __syncthreads();

    const DqLaneMeta<BITS_X2> dq_meta(lane);

    float acc_lo[WNT * 2][2];
    float acc_hi[(ROWS == 16) ? (WNT * 2) : 1][2];
    #pragma unroll
    for (int f = 0; f < WNT * 2; ++f) {
        acc_lo[f][0] = 0.0f; acc_lo[f][1] = 0.0f;
        if constexpr (ROWS == 16) {
            acc_hi[f][0] = 0.0f; acc_hi[f][1] = 0.0f;
        }
    }

    const bool r0_ok = (ROWS == 1) ? (g == 0) : (g < eff_T);
    const uint32_t* xh_r0 = r0_ok
        ? reinterpret_cast<const uint32_t*>(sh_xh + ((ROWS == 1) ? 0 : g) * n_ch * 128)
        : nullptr;
    const bool r1_ok = (ROWS == 16) && ((g + 8) < eff_T);
    const uint32_t* xh_r1 = (ROWS == 16 && r1_ok)
        ? reinterpret_cast<const uint32_t*>(sh_xh + (g + 8) * n_ch * 128)
        : nullptr;

    int rd_stage = 0;
    int wr_stage = STAGES - 1;

    for (int i = 0; i < myn; ++i) {
        cp_async_wait<STAGES - 2>();
        __syncwarp();

        const int pf_i = i + (STAGES - 1);
        if (pf_i < myn) {
            const uint4* src = g_base_u4 + static_cast<size_t>(pf_i) * slice_stride_u4;
            uint4* dst = sh_stage + (warp * STAGES + wr_stage) * kWarpU4;
            #pragma unroll
            for (int idx = lane; idx < kWarpU4; idx += 32) {
                cp_async_cg_16_l2_256b(dst + idx, src + idx);
            }
        }
        cp_async_commit();

        const int local_ks = (ks0 + i) - (ch_beg << 3);
        const int a_off = local_ks * 8 + t4;
        const uint32_t a0 = r0_ok ? xh_r0[a_off]     : 0u;
        const uint32_t a2 = r0_ok ? xh_r0[a_off + 4] : 0u;
        uint32_t a1 = 0u, a3 = 0u;
        if constexpr (ROWS == 16) {
            a1 = r1_ok ? xh_r1[a_off]     : 0u;
            a3 = r1_ok ? xh_r1[a_off + 4] : 0u;
        }

        const uint32_t* tile_base = reinterpret_cast<const uint32_t*>(
            sh_stage + (warp * STAGES + rd_stage) * kWarpU4);
        #pragma unroll
        for (int ni = 0; ni < WNT; ++ni) {
            uint32_t b00, b01, b10, b11;
            dq8_mul1<BITS_X2>(tile_base + ni * kTileU32, dq_meta, b00, b01, b10, b11);
            if constexpr (ROWS == 1 || ROWS == 8) {
                mma_f16_m16n8k16_r8_f32(acc_lo[ni * 2 + 0][0], acc_lo[ni * 2 + 0][1], a0, a2, b00, b01);
                mma_f16_m16n8k16_r8_f32(acc_lo[ni * 2 + 1][0], acc_lo[ni * 2 + 1][1], a0, a2, b10, b11);
            } else {
                mma_f16_m16n8k16_f32(acc_lo[ni * 2 + 0][0], acc_lo[ni * 2 + 0][1],
                                     acc_hi[ni * 2 + 0][0], acc_hi[ni * 2 + 0][1],
                                     a0, a1, a2, a3, b00, b01);
                mma_f16_m16n8k16_f32(acc_lo[ni * 2 + 1][0], acc_lo[ni * 2 + 1][1],
                                     acc_hi[ni * 2 + 1][0], acc_hi[ni * 2 + 1][1],
                                     a0, a1, a2, a3, b10, b11);
            }
        }

        rd_stage = (rd_stage + 1 == STAGES) ? 0 : (rd_stage + 1);
        wr_stage = (wr_stage + 1 == STAGES) ? 0 : (wr_stage + 1);
    }

    cp_async_wait<0>();
    if constexpr (!(SPLIT_K && FUSED_SK)) pdl_trigger();
    __syncthreads();

    constexpr int PASSES = (ROWS == 16) ? 2 : 1;
    #pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if constexpr (!IS_CLUSTER) {
            if (pass > 0) __syncthreads();
        }
        const int row_base = pass * 8;
        if (row_base >= eff_T) break;

        if ((ROWS == 1) ? (g == 0) : (row_base + g < eff_T)) {
            const int gr = (ROWS == 1) ? 0 : g;
            #pragma unroll
            for (int f = 0; f < WNT * 2; ++f) {
                const int col = wn * 64 + f * 8 + t4 * 2;
                float v0, v1;
                if constexpr (ROWS == 16) {
                    v0 = (pass == 0) ? acc_lo[f][0] : acc_hi[f][0];
                    v1 = (pass == 0) ? acc_lo[f][1] : acc_hi[f][1];
                } else {
                    v0 = acc_lo[f][0];
                    v1 = acc_lo[f][1];
                }
                *reinterpret_cast<float2*>(sh_red + (wk * RED_ROWS + gr) * 132 + col) = make_float2(v0, v1);
            }
        }
        __syncthreads();

        const int tok = row_base + warp;
        const bool tok_ok = (ROWS == 1) ? (warp == 0) : (tok < eff_T);
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tok_ok) {
            #pragma unroll
            for (int k = 0; k < WK; ++k) {
                const float4 v = reinterpret_cast<const float4*>(sh_red + (k * RED_ROWS + warp) * 132)[lane];
                sum.x += v.x;
                sum.y += v.y;
                sum.z += v.z;
                sum.w += v.w;
            }
        }

        if constexpr (IS_CLUSTER) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            if (tok_ok) {
                reinterpret_cast<float4*>(sh_red + warp * 132)[lane] = sum;
            }
            cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
            cluster.sync();
            if (sk == 0 && tok_ok) {
                for (int r = 1; r < SK; ++r) {
                    const float* peer_row = cluster.map_shared_rank(sh_red + warp * 132, r);
                    const float4 pv = reinterpret_cast<const float4*>(peer_row)[lane];
                    sum.x += pv.x;
                    sum.y += pv.y;
                    sum.z += pv.z;
                    sum.w += pv.w;
                }
            }
            cluster.sync();
            if (sk == 0 && tok_ok) {
                had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                if (svh != nullptr) {
                    float s0, s1, s2, s3;
                    load4_f32(svh + nb * 128, lane, s0, s1, s2, s3);
                    sum.x *= s0; sum.y *= s1; sum.z *= s2; sum.w *= s3;
                }
                if (bias != nullptr) {
                    float b0, b1, b2, b3;
                    load4_f32(bias + nb * 128, lane, b0, b1, b2, b3);
                    sum.x += b0; sum.y += b1; sum.z += b2; sum.w += b3;
                }
                apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
                store4_from_f32(Y + static_cast<size_t>(tok) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
            }
#endif
        } else if (tok_ok) {
            if constexpr (SPLIT_K) {
                float* dst = partials + ((static_cast<size_t>(global_nb) * T + tok) * SK + sk) * 128ULL;
                if constexpr (FUSED_SK) {
                    exl3_st_global_cg_f4(dst + lane * 4, sum);
                } else {
                    reinterpret_cast<float4*>(dst)[lane] = sum;
                }
            } else {
                had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                if (svh != nullptr) {
                    float s0, s1, s2, s3;
                    load4_f32(svh + nb * 128, lane, s0, s1, s2, s3);
                    sum.x *= s0; sum.y *= s1; sum.z *= s2; sum.w *= s3;
                }
                if (bias != nullptr) {
                    float b0, b1, b2, b3;
                    load4_f32(bias + nb * 128, lane, b0, b1, b2, b3);
                    sum.x += b0; sum.y += b1; sum.z += b2; sum.w += b3;
                }
                apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
                store4_from_f32(Y + static_cast<size_t>(tok) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
            }
        }
    }

    if constexpr (SPLIT_K && FUSED_SK) {
        __syncthreads();
        __shared__ int s_is_last;
        if (tid == 0) {
            uint32_t* done_ptr = exl3_fsk_counter_ptr(fsk_done, partials, global_nb);
            const uint32_t done = exl3_atomic_add_acq_rel_gpu(done_ptr, 1u) + 1u;
            const int last = (done == static_cast<uint32_t>(SK)) ? 1 : 0;
            if (last) exl3_st_release_gpu_u32(done_ptr, 0u);
            s_is_last = last;
        }
        __syncthreads();
        if (s_is_last) {
            float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
            if (svh != nullptr) load4_f32(svh + nb * 128, lane, sv0, sv1, sv2, sv3);
            float bi0 = 0.0f, bi1 = 0.0f, bi2 = 0.0f, bi3 = 0.0f;
            if (bias != nullptr) load4_f32(bias + nb * 128, lane, bi0, bi1, bi2, bi3);
            for (int tok = warp; tok < eff_T; tok += 8) {
                const float* src = partials + ((static_cast<size_t>(global_nb) * T + tok) * SK) * 128ULL;
                float4 rsum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int s = 0; s < SK; ++s) {
                    const float4 v = exl3_ld_global_cg_f4(src + (s * 32 + lane) * 4);
                    rsum.x += v.x; rsum.y += v.y; rsum.z += v.z; rsum.w += v.w;
                }
                had_128_warp_f32(rsum.x, rsum.y, rsum.z, rsum.w, lane, kHad128Scale);
                if (svh != nullptr) { rsum.x *= sv0; rsum.y *= sv1; rsum.z *= sv2; rsum.w *= sv3; }
                if (bias != nullptr) { rsum.x += bi0; rsum.y += bi1; rsum.z += bi2; rsum.w += bi3; }
                apply_epilogue4_f32(rsum.x, rsum.y, rsum.z, rsum.w, epilogue, epilogue_param, inv_epilogue_param);
                store4_from_f32(Y + static_cast<size_t>(tok) * N + nb * 128, lane, rsum.x, rsum.y, rsum.z, rsum.w);
            }
        }
        pdl_trigger();
    }
}

template <int BITS_X2, int ROWS, typename InT, typename OutT, bool HAS_ACTIVE_T = false>
__global__ __launch_bounds__(256, (ROWS == 1 && (BITS_X2 == 4 || BITS_X2 == 5 || BITS_X2 == 6 || BITS_X2 == 8 || BITS_X2 == 10)) ? 3 : 2)
void exl3_mul1_decode_coop_fsk_kernel(
    const InT*      __restrict__ X,
    const uint16_t* __restrict__ trellis,
    const half*     __restrict__ suh,
    const half*     __restrict__ svh,
    const half*     __restrict__ bias,
    OutT*           __restrict__ Y,
    float*          __restrict__ partials,
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    uint32_t*      __restrict__ fsk_done = nullptr,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    const int nb = blockIdx.x;
    const int sk = blockIdx.y;
    exl3_mul1_decode_coop_body<BITS_X2, ROWS, false, true, InT, OutT, true, HAS_ACTIVE_T>(
        X, trellis, suh, svh, bias, Y, partials, T, K, N, SK, nb, nb, sk, epilogue, epilogue_param, inv_epilogue_param, fsk_done, d_active_T);
}

template <int BITS_X2, int ROWS, bool SPLIT_K, typename InT, typename OutT, bool HAS_ACTIVE_T = false>
__global__ __launch_bounds__(256, (ROWS == 1 && (BITS_X2 == 4 || BITS_X2 == 5 || BITS_X2 == 6 || BITS_X2 == 8 || BITS_X2 == 10)) ? 4 : 2)
void exl3_mul1_decode_coop_kernel(
    const InT*      __restrict__ X,
    const uint16_t* __restrict__ trellis,
    const half*     __restrict__ suh,
    const half*     __restrict__ svh,
    const half*     __restrict__ bias,
    OutT*           __restrict__ Y,
    float*          __restrict__ partials,
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    const int nb = blockIdx.x;
    const int sk = SPLIT_K ? blockIdx.y : 0;
    exl3_mul1_decode_coop_body<BITS_X2, ROWS, false, SPLIT_K, InT, OutT, false, HAS_ACTIVE_T>(
        X, trellis, suh, svh, bias, Y, partials, T, K, N, SK, nb, nb, sk, epilogue, epilogue_param, inv_epilogue_param, nullptr, d_active_T);
}

template <int BITS_X2, int ROWS, typename InT, typename OutT, bool HAS_ACTIVE_T = false>
__global__ __launch_bounds__(256, (ROWS == 1 && (BITS_X2 == 4 || BITS_X2 == 5 || BITS_X2 == 6 || BITS_X2 == 8 || BITS_X2 == 10)) ? 4 : 2)
void exl3_mul1_decode_coop_cluster_kernel(
    const InT*      __restrict__ X,
    const uint16_t* __restrict__ trellis,
    const half*     __restrict__ suh,
    const half*     __restrict__ svh,
    const half*     __restrict__ bias,
    OutT*           __restrict__ Y,
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    const int nb = blockIdx.x / SK;
    const int sk = blockIdx.x % SK;
    exl3_mul1_decode_coop_body<BITS_X2, ROWS, true, false, InT, OutT, false, HAS_ACTIVE_T>(
        X, trellis, suh, svh, bias, Y, nullptr, T, K, N, SK, nb, nb, sk, epilogue, epilogue_param, inv_epilogue_param, nullptr, d_active_T);
}

// Tall-tile T=33..64 (ROWS=64, MT=4) dense decode/verify body:
// 512 threads/CTA (16 warps: WN=4 along N x WK=4 along K, WNT=2 tiles/warp = 32 cols/warp -> 128 cols/CTA).
// Preserves exact M=1 WK=4 K-reduction order (0-bit row invariance) with <= 64 accumulator regs & <= 24 KB SMEM.
template <int BITS_X2, bool IS_CLUSTER, bool SPLIT_K, typename OutT, bool FUSED_SK = false>
__device__ __forceinline__ void exl3_mul1_decode_t64_body(
    const half*     __restrict__ X_had,
    const uint16_t* __restrict__ trellis,
    const half*     __restrict__ svh,
    const half*     __restrict__ bias,
    OutT*           __restrict__ Y,
    float*          __restrict__ partials,
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
    const int          nb,
    const int          global_nb,
    const int          sk,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    uint32_t* __restrict__ fsk_done = nullptr
) {
    static_assert(!(IS_CLUSTER && SPLIT_K), "IS_CLUSTER cannot combine with HBM SPLIT_K");
    constexpr int WK       = 4;
    constexpr int WNT      = 2;                 // 2 n-tiles (32 cols) per warp x 4 WN warps = 128 cols/CTA
    constexpr int MT       = 4;                 // 4 x 16 = 64 rows per single trellis decode pass
    constexpr int kTileU32 = 4 * BITS_X2;
    constexpr int kTileU16 = 8 * BITS_X2;
    constexpr int kWarpU4  = WNT * BITS_X2;
    constexpr int STAGES   = (BITS_X2 <= 8) ? 4 : 3;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..15
    const int lane = tid & 31;
    const int wn   = warp & 3;   // 0..3
    const int wk   = warp >> 2;  // 0..3
    const int g    = lane >> 2;  // 0..7
    const int t4   = lane & 3;   // 0..3

    const int sk_eff = (IS_CLUSTER || SPLIT_K) ? SK : 1;

    const int n_tiles  = N >> 4;
    const int k_slices = K >> 4;

    const int sk_beg = (k_slices * sk) / sk_eff;
    const int sk_end = (k_slices * (sk + 1)) / sk_eff;
    const int sk_len = sk_end - sk_beg;

    const int chunk = (sk_len + WK - 1) / WK;
    const int ks0   = sk_beg + wk * chunk;
    const int myn   = max(0, min(chunk, sk_end - ks0));

    union alignas(16) ShMem {
        uint4 stage[16][STAGES][kWarpU4];
        float red[WK][8][132];
    };
    __shared__ ShMem sh;

    const DqLaneMeta<BITS_X2> dq_meta(lane);

    float acc[MT][WNT * 2][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int f = 0; f < WNT * 2; ++f) {
            acc[mt][f][0] = 0.0f;
            acc[mt][f][1] = 0.0f;
            acc[mt][f][2] = 0.0f;
            acc[mt][f][3] = 0.0f;
        }
    }

    const size_t slice_stride_u4 = static_cast<size_t>(n_tiles) * BITS_X2;
    const uint4* g_base_u4 = reinterpret_cast<const uint4*>(
        trellis + (static_cast<size_t>(ks0) * n_tiles + nb * 8 + wn * WNT) * kTileU16
    );
    const uint32_t* A_h2 = reinterpret_cast<const uint32_t*>(X_had);
    const size_t a_row_stride_h2 = static_cast<size_t>(K >> 1);

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < myn) {
            const uint4* src = g_base_u4 + static_cast<size_t>(s) * slice_stride_u4;
            uint4* dst = sh.stage[warp][s];
            #pragma unroll
            for (int idx = lane; idx < kWarpU4; idx += 32) {
                cp_async_cg_16_l2_256b(dst + idx, src + idx);
            }
        }
        cp_async_commit();
    }

    pdl_wait();

    int rd_stage = 0;
    int wr_stage = STAGES - 1;

    for (int i = 0; i < myn; ++i) {
        cp_async_wait<STAGES - 2>();
        __syncwarp();

        const int pf_i = i + (STAGES - 1);
        if (pf_i < myn) {
            const uint4* src = g_base_u4 + static_cast<size_t>(pf_i) * slice_stride_u4;
            uint4* dst = sh.stage[warp][wr_stage];
            #pragma unroll
            for (int idx = lane; idx < kWarpU4; idx += 32) {
                cp_async_cg_16_l2_256b(dst + idx, src + idx);
            }
        }
        cp_async_commit();

        const uint32_t* tile_base = reinterpret_cast<const uint32_t*>(sh.stage[warp][rd_stage]);
        uint32_t b00_0, b01_0, b10_0, b11_0;
        uint32_t b00_1, b01_1, b10_1, b11_1;
        dq8_mul1<BITS_X2>(tile_base,            dq_meta, b00_0, b01_0, b10_0, b11_0);
        dq8_mul1<BITS_X2>(tile_base + kTileU32, dq_meta, b00_1, b01_1, b10_1, b11_1);

        const size_t a_col = static_cast<size_t>(ks0 + i) * 8ULL + t4;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int r_lo = mt * 16 + g;
            const int r_hi = r_lo + 8;
            const uint32_t a0 = (r_lo < T) ? A_h2[static_cast<size_t>(r_lo) * a_row_stride_h2 + a_col]     : 0u;
            const uint32_t a2 = (r_lo < T) ? A_h2[static_cast<size_t>(r_lo) * a_row_stride_h2 + a_col + 4] : 0u;
            const uint32_t a1 = (r_hi < T) ? A_h2[static_cast<size_t>(r_hi) * a_row_stride_h2 + a_col]     : 0u;
            const uint32_t a3 = (r_hi < T) ? A_h2[static_cast<size_t>(r_hi) * a_row_stride_h2 + a_col + 4] : 0u;
            mma_f16_m16n8k16_f32(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b00_0, b01_0);
            mma_f16_m16n8k16_f32(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b10_0, b11_0);
            mma_f16_m16n8k16_f32(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3], a0, a1, a2, a3, b00_1, b01_1);
            mma_f16_m16n8k16_f32(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3], a0, a1, a2, a3, b10_1, b11_1);
        }

        rd_stage = (rd_stage + 1 == STAGES) ? 0 : (rd_stage + 1);
        wr_stage = (wr_stage + 1 == STAGES) ? 0 : (wr_stage + 1);
    }

    cp_async_wait<0>();
    if constexpr (!(SPLIT_K && FUSED_SK)) pdl_trigger();
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        if constexpr (!IS_CLUSTER) {
            if (pass > 0) __syncthreads();
        }
        const int row_base = pass * 8;
        if (row_base >= T) break;

        const int mt = pass >> 1;
        const int hi = pass & 1;

        if (row_base + g < T) {
            #pragma unroll
            for (int f = 0; f < WNT * 2; ++f) {
                const int col = wn * 32 + f * 8 + t4 * 2;
                const float v0 = (hi == 0) ? acc[mt][f][0] : acc[mt][f][2];
                const float v1 = (hi == 0) ? acc[mt][f][1] : acc[mt][f][3];
                *reinterpret_cast<float2*>(&sh.red[wk][g][col]) = make_float2(v0, v1);
            }
        }
        __syncthreads();

        const int tok = row_base + warp;
        const bool active_row = (warp < 8) && (tok < T);
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active_row) {
            #pragma unroll
            for (int k = 0; k < WK; ++k) {
                const float4 v = reinterpret_cast<const float4*>(sh.red[k][warp])[lane];
                sum.x += v.x;
                sum.y += v.y;
                sum.z += v.z;
                sum.w += v.w;
            }
        }

        if constexpr (IS_CLUSTER) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            if (active_row) {
                reinterpret_cast<float4*>(sh.red[0][warp])[lane] = sum;
            }
            cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
            cluster.sync();
            if (sk == 0 && active_row) {
                for (int r = 1; r < SK; ++r) {
                    const float* peer_row = cluster.map_shared_rank(sh.red[0][warp], r);
                    const float4 pv = reinterpret_cast<const float4*>(peer_row)[lane];
                    sum.x += pv.x;
                    sum.y += pv.y;
                    sum.z += pv.z;
                    sum.w += pv.w;
                }
            }
            cluster.sync();
            if (sk == 0 && active_row) {
                had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                if (svh != nullptr) {
                    float s0, s1, s2, s3;
                    load4_f32(svh + nb * 128, lane, s0, s1, s2, s3);
                    sum.x *= s0; sum.y *= s1; sum.z *= s2; sum.w *= s3;
                }
                if (bias != nullptr) {
                    float b0, b1, b2, b3;
                    load4_f32(bias + nb * 128, lane, b0, b1, b2, b3);
                    sum.x += b0; sum.y += b1; sum.z += b2; sum.w += b3;
                }
                apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
                store4_from_f32(Y + static_cast<size_t>(tok) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
            }
#endif
        } else if (active_row) {
            if constexpr (SPLIT_K) {
                float* dst = partials + ((static_cast<size_t>(global_nb) * T + tok) * SK + sk) * 128ULL;
                if constexpr (FUSED_SK) {
                    exl3_st_global_cg_f4(dst + lane * 4, sum);
                } else {
                    reinterpret_cast<float4*>(dst)[lane] = sum;
                }
            } else {
                had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                if (svh != nullptr) {
                    float s0, s1, s2, s3;
                    load4_f32(svh + nb * 128, lane, s0, s1, s2, s3);
                    sum.x *= s0; sum.y *= s1; sum.z *= s2; sum.w *= s3;
                }
                if (bias != nullptr) {
                    float b0, b1, b2, b3;
                    load4_f32(bias + nb * 128, lane, b0, b1, b2, b3);
                    sum.x += b0; sum.y += b1; sum.z += b2; sum.w += b3;
                }
                apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
                store4_from_f32(Y + static_cast<size_t>(tok) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
            }
        }
    }

    if constexpr (SPLIT_K && FUSED_SK) {
        __syncthreads();
        __shared__ int s_is_last;
        if (tid == 0) {
            uint32_t* done_ptr = exl3_fsk_counter_ptr(fsk_done, partials, global_nb);
            const uint32_t done = exl3_atomic_add_acq_rel_gpu(done_ptr, 1u) + 1u;
            const int last = (done == static_cast<uint32_t>(SK)) ? 1 : 0;
            if (last) exl3_st_release_gpu_u32(done_ptr, 0u);
            s_is_last = last;
        }
        __syncthreads();
        if (s_is_last) {
            float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
            if (svh != nullptr) load4_f32(svh + nb * 128, lane, sv0, sv1, sv2, sv3);
            float bi0 = 0.0f, bi1 = 0.0f, bi2 = 0.0f, bi3 = 0.0f;
            if (bias != nullptr) load4_f32(bias + nb * 128, lane, bi0, bi1, bi2, bi3);
            for (int tok = warp; tok < T; tok += 16) {
                const float* src = partials + ((static_cast<size_t>(global_nb) * T + tok) * SK) * 128ULL;
                float4 rsum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int s = 0; s < SK; ++s) {
                    const float4 v = exl3_ld_global_cg_f4(src + (s * 32 + lane) * 4);
                    rsum.x += v.x; rsum.y += v.y; rsum.z += v.z; rsum.w += v.w;
                }
                had_128_warp_f32(rsum.x, rsum.y, rsum.z, rsum.w, lane, kHad128Scale);
                if (svh != nullptr) { rsum.x *= sv0; rsum.y *= sv1; rsum.z *= sv2; rsum.w *= sv3; }
                if (bias != nullptr) { rsum.x += bi0; rsum.y += bi1; rsum.z += bi2; rsum.w += bi3; }
                apply_epilogue4_f32(rsum.x, rsum.y, rsum.z, rsum.w, epilogue, epilogue_param, inv_epilogue_param);
                store4_from_f32(Y + static_cast<size_t>(tok) * N + nb * 128, lane, rsum.x, rsum.y, rsum.z, rsum.w);
            }
        }
        pdl_trigger();
    }
}

template <int BITS_X2, typename OutT>
__global__ __launch_bounds__(512, 1)
void exl3_mul1_decode_t64_fsk_kernel(
    const half*     __restrict__ X_had,
    const uint16_t* __restrict__ trellis,
    const half*     __restrict__ svh,
    const half*     __restrict__ bias,
    OutT*           __restrict__ Y,
    float*          __restrict__ partials,
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    uint32_t* __restrict__ fsk_done = nullptr
) {
    const int nb = blockIdx.x;
    const int sk = blockIdx.y;
    exl3_mul1_decode_t64_body<BITS_X2, false, true, OutT, true>(
        X_had, trellis, svh, bias, Y, partials, T, K, N, SK, nb, nb, sk, epilogue, epilogue_param, inv_epilogue_param, fsk_done);
}

template <int BITS_X2, bool SPLIT_K, typename OutT>
__global__ __launch_bounds__(512, 1)
void exl3_mul1_decode_t64_kernel(
    const half*     __restrict__ X_had,
    const uint16_t* __restrict__ trellis,
    const half*     __restrict__ svh,
    const half*     __restrict__ bias,
    OutT*           __restrict__ Y,
    float*          __restrict__ partials,
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param
) {
    const int nb = blockIdx.x;
    const int sk = SPLIT_K ? blockIdx.y : 0;
    exl3_mul1_decode_t64_body<BITS_X2, false, SPLIT_K, OutT>(
        X_had, trellis, svh, bias, Y, partials, T, K, N, SK, nb, nb, sk, epilogue, epilogue_param, inv_epilogue_param);
}

template <int BITS_X2, typename OutT>
__global__ __launch_bounds__(512, 1)
void exl3_mul1_decode_t64_cluster_kernel(
    const half*     __restrict__ X_had,
    const uint16_t* __restrict__ trellis,
    const half*     __restrict__ svh,
    const half*     __restrict__ bias,
    OutT*           __restrict__ Y,
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param
) {
    const int nb = blockIdx.x / SK;
    const int sk = blockIdx.x % SK;
    exl3_mul1_decode_t64_body<BITS_X2, true, false, OutT>(
        X_had, trellis, svh, bias, Y, nullptr, T, K, N, SK, nb, nb, sk, epilogue, epilogue_param, inv_epilogue_param);
}

// Deterministic Split-K reduce + fused `had_128` + `svh` + optional `bias` + optional `epilogue` -> Y[T, N].
// Grid: ceil(N/128 * T / 8), Block: 256 (8 warps; 1 warp per (nb, tok) 128-col vector). PDL-safe!
template <typename OutT>
__global__ __launch_bounds__(256)
void exl3_mul1_decode_reduce_had_kernel(
    const float* __restrict__ partials, // [N/128, T, SK, 128]
    const half*  __restrict__ svh,      // [N] (optional)
    const half*  __restrict__ bias,     // [N] (optional)
    OutT*        __restrict__ Y,        // [T, N]
    const int          T,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param
) {
    pdl_wait();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_chunks = N >> 7;
    const int vec = blockIdx.x * 8 + warp;
    if (vec >= n_chunks * T) {
        pdl_trigger();
        return;
    }

    const int nb  = vec / T;
    const int tok = vec - nb * T;

    const float4* src = reinterpret_cast<const float4*>(
        partials + (static_cast<size_t>(vec) * SK) * 128ULL
    );
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int sk = 0; sk < SK; ++sk) {
        const float4 v = src[sk * 32 + lane];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }

    had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
    if (svh != nullptr) {
        float s0, s1, s2, s3;
        load4_f32(svh + nb * 128, lane, s0, s1, s2, s3);
        sum.x *= s0; sum.y *= s1; sum.z *= s2; sum.w *= s3;
    }
    if (bias != nullptr) {
        float b0, b1, b2, b3;
        load4_f32(bias + nb * 128, lane, b0, b1, b2, b3);
        sum.x += b0; sum.y += b1; sum.z += b2; sum.w += b3;
    }
    apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
    pdl_trigger();
    store4_from_f32(Y + static_cast<size_t>(tok) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
}

// ============================================================================
// Multi-Projection Horizontal Batching Helpers (`P in {1..4}` projections, 1 launch!)
// ============================================================================
static constexpr int kMaxBatchedProjsInternal = 4;

template <typename OutT>
struct BatchedProjParams {
    const uint16_t* trellis[kMaxBatchedProjsInternal];
    const half*     suh[kMaxBatchedProjsInternal];
    const half*     svh[kMaxBatchedProjsInternal];
    const half*     bias[kMaxBatchedProjsInternal];
    OutT*           Y[kMaxBatchedProjsInternal];
    int             N[kMaxBatchedProjsInternal];
    int             chunk_off[kMaxBatchedProjsInternal + 1];
    Exl3Epilogue    epilogue[kMaxBatchedProjsInternal];
    float           epilogue_param[kMaxBatchedProjsInternal];
    float           inv_epilogue_param[kMaxBatchedProjsInternal];
    int             num_projs;
};

template <typename OutT>
__device__ __forceinline__ int select_batched_proj(
    const BatchedProjParams<OutT>& pr,
    int global_nb,
    const uint16_t*& trellis,
    const half*& suh,
    const half*& svh,
    const half*& bias,
    OutT*& Y,
    int& N,
    int& local_nb,
    Exl3Epilogue& ep,
    float& ep_p,
    float& inv_ep_p
) {
    int p = 0;
    if (pr.num_projs > 1 && global_nb >= pr.chunk_off[1]) p = 1;
    if (pr.num_projs > 2 && global_nb >= pr.chunk_off[2]) p = 2;
    if (pr.num_projs > 3 && global_nb >= pr.chunk_off[3]) p = 3;

    // Explicit branch select guarantees zero local-memory indexing (`0 B lmem`)!
    if (p == 0) {
        trellis = pr.trellis[0]; suh = pr.suh[0]; svh = pr.svh[0]; bias = pr.bias[0];
        Y = pr.Y[0]; N = pr.N[0]; local_nb = global_nb - pr.chunk_off[0];
        ep = pr.epilogue[0]; ep_p = pr.epilogue_param[0]; inv_ep_p = pr.inv_epilogue_param[0];
    } else if (p == 1) {
        trellis = pr.trellis[1]; suh = pr.suh[1]; svh = pr.svh[1]; bias = pr.bias[1];
        Y = pr.Y[1]; N = pr.N[1]; local_nb = global_nb - pr.chunk_off[1];
        ep = pr.epilogue[1]; ep_p = pr.epilogue_param[1]; inv_ep_p = pr.inv_epilogue_param[1];
    } else if (p == 2) {
        trellis = pr.trellis[2]; suh = pr.suh[2]; svh = pr.svh[2]; bias = pr.bias[2];
        Y = pr.Y[2]; N = pr.N[2]; local_nb = global_nb - pr.chunk_off[2];
        ep = pr.epilogue[2]; ep_p = pr.epilogue_param[2]; inv_ep_p = pr.inv_epilogue_param[2];
    } else {
        trellis = pr.trellis[3]; suh = pr.suh[3]; svh = pr.svh[3]; bias = pr.bias[3];
        Y = pr.Y[3]; N = pr.N[3]; local_nb = global_nb - pr.chunk_off[3];
        ep = pr.epilogue[3]; ep_p = pr.epilogue_param[3]; inv_ep_p = pr.inv_epilogue_param[3];
    }
    return p;
}

template <int BITS_X2, int ROWS, bool SPLIT_K, typename InT, typename OutT>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_batched_decode_fused_kernel(
    const InT* __restrict__ X,
    BatchedProjParams<OutT> pr,
    float*     __restrict__ partials,
    const int T,
    const int K,
    const int SK
) {
    const int global_nb = blockIdx.x;
    const int sk = SPLIT_K ? blockIdx.y : 0;
    const uint16_t* trellis; const half *suh, *svh, *bias; OutT* Y;
    int N, local_nb; Exl3Epilogue ep; float ep_p, inv_ep_p;
    select_batched_proj(pr, global_nb, trellis, suh, svh, bias, Y, N, local_nb, ep, ep_p, inv_ep_p);
    exl3_mul1_decode_fused_body<BITS_X2, ROWS, false, SPLIT_K, InT, OutT>(
        X, trellis, suh, svh, bias, Y, partials, T, K, N, SK, local_nb, global_nb, sk, ep, ep_p, inv_ep_p);
}

template <int BITS_X2, int ROWS, typename InT, typename OutT>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_batched_decode_fused_cluster_kernel(
    const InT* __restrict__ X,
    BatchedProjParams<OutT> pr,
    const int T,
    const int K,
    const int SK
) {
    const int global_nb = blockIdx.x / SK;
    const int sk = blockIdx.x % SK;
    const uint16_t* trellis; const half *suh, *svh, *bias; OutT* Y;
    int N, local_nb; Exl3Epilogue ep; float ep_p, inv_ep_p;
    select_batched_proj(pr, global_nb, trellis, suh, svh, bias, Y, N, local_nb, ep, ep_p, inv_ep_p);
    exl3_mul1_decode_fused_body<BITS_X2, ROWS, true, false, InT, OutT>(
        X, trellis, suh, svh, bias, Y, nullptr, T, K, N, SK, local_nb, global_nb, sk, ep, ep_p, inv_ep_p);
}

template <int BITS_X2, int ROWS, bool SPLIT_K, typename InT, typename OutT, bool HAS_ACTIVE_T = false>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_batched_decode_coop_kernel(
    const InT* __restrict__ X,
    BatchedProjParams<OutT> pr,
    float*     __restrict__ partials,
    const int T,
    const int K,
    const int SK,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    const int global_nb = blockIdx.x;
    const int sk = SPLIT_K ? blockIdx.y : 0;
    const uint16_t* trellis; const half *suh, *svh, *bias; OutT* Y;
    int N, local_nb; Exl3Epilogue ep; float ep_p, inv_ep_p;
    select_batched_proj(pr, global_nb, trellis, suh, svh, bias, Y, N, local_nb, ep, ep_p, inv_ep_p);
    exl3_mul1_decode_coop_body<BITS_X2, ROWS, false, SPLIT_K, InT, OutT, false, HAS_ACTIVE_T>(
        X, trellis, suh, svh, bias, Y, partials, T, K, N, SK, local_nb, global_nb, sk, ep, ep_p, inv_ep_p, nullptr, d_active_T);
}

// PR #64 Lever 1c (`FN-3` / `N-1`): Single-launch last-CTA FSK for horizontally batched cooperative decode.
// Replaces 2-launch `batched_decode_coop` + `batched_decode_reduce_had` with 128B-padded self-resetting turnstile
// and exact deterministic `sk=0..SK-1` FP32 sum + `had_128 + svh + bias + epilogue` (`TVD=0`, `-48` launches/r!).
template <int BITS_X2, int ROWS, typename InT, typename OutT, bool HAS_ACTIVE_T = false>
__global__ __launch_bounds__(256, (ROWS == 1 && (BITS_X2 == 4 || BITS_X2 == 5 || BITS_X2 == 6 || BITS_X2 == 8 || BITS_X2 == 10)) ? 3 : 2)
void exl3_mul1_batched_decode_coop_fsk_kernel(
    const InT* __restrict__ X,
    BatchedProjParams<OutT> pr,
    float*     __restrict__ partials,
    const int T,
    const int K,
    const int SK,
    uint32_t*      __restrict__ fsk_done = nullptr,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    const int global_nb = blockIdx.x;
    const int sk = blockIdx.y;
    const uint16_t* trellis; const half *suh, *svh, *bias; OutT* Y;
    int N, local_nb; Exl3Epilogue ep; float ep_p, inv_ep_p;
    select_batched_proj(pr, global_nb, trellis, suh, svh, bias, Y, N, local_nb, ep, ep_p, inv_ep_p);
    exl3_mul1_decode_coop_body<BITS_X2, ROWS, false, true, InT, OutT, true, HAS_ACTIVE_T>(
        X, trellis, suh, svh, bias, Y, partials, T, K, N, SK, local_nb, global_nb, sk, ep, ep_p, inv_ep_p, fsk_done, d_active_T);
}

template <int BITS_X2, int ROWS, typename InT, typename OutT, bool HAS_ACTIVE_T = false>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_batched_decode_coop_cluster_kernel(
    const InT* __restrict__ X,
    BatchedProjParams<OutT> pr,
    const int T,
    const int K,
    const int SK,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    const int global_nb = blockIdx.x / SK;
    const int sk = blockIdx.x % SK;
    const uint16_t* trellis; const half *suh, *svh, *bias; OutT* Y;
    int N, local_nb; Exl3Epilogue ep; float ep_p, inv_ep_p;
    select_batched_proj(pr, global_nb, trellis, suh, svh, bias, Y, N, local_nb, ep, ep_p, inv_ep_p);
    exl3_mul1_decode_coop_body<BITS_X2, ROWS, true, false, InT, OutT, false, HAS_ACTIVE_T>(
        X, trellis, suh, svh, bias, Y, nullptr, T, K, N, SK, local_nb, global_nb, sk, ep, ep_p, inv_ep_p, nullptr, d_active_T);
}

// Single-launch batched input-had_128 for P in {1..4} projections sharing X[T, K] with independent suh[p].
// Writes X_had_all[p, T, K] FP16 in workspace. Grid: (ceil(T * (K/128) / 8), P), Block: 256. PDL-safe!
template <typename InT, typename OutT, bool HAS_ACTIVE_T = false>
__global__ __launch_bounds__(256)
void exl3_mul1_batched_had_128_kernel(
    const InT* __restrict__ X,
    BatchedProjParams<OutT> pr,
    half*      __restrict__ X_had_all, // [P, T, K] FP16
    const int T,
    const int K,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    pdl_wait();
    const int p = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blocks = K >> 7;
    const int eff_T = HAS_ACTIVE_T ? exl3_load_eff_T(T, d_active_T) : T;
    const int num_vecs = eff_T * blocks;
    const int vec = blockIdx.x * 8 + warp;
    if (vec >= num_vecs) {
        pdl_trigger();
        return;
    }

    const half* suh = (p == 0) ? pr.suh[0] : (p == 1) ? pr.suh[1] : (p == 2) ? pr.suh[2] : pr.suh[3];
    const int r = vec / blocks;
    const int ch = vec - r * blocks;

    float v0, v1, v2, v3;
    load4_f32(X + static_cast<size_t>(r) * K + ch * 128, lane, v0, v1, v2, v3);
    if (suh != nullptr) {
        float s0, s1, s2, s3;
        load4_f32(suh + ch * 128, lane, s0, s1, s2, s3);
        v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
    }
    had_128_warp_f32(v0, v1, v2, v3, lane, kHad128Scale);
    pdl_trigger();
    store4_from_f32(X_had_all + (static_cast<size_t>(p) * T + r) * K + ch * 128, lane, v0, v1, v2, v3);
}

template <int BITS_X2, int ROWS, bool SPLIT_K, typename OutT, bool HAS_ACTIVE_T = false>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_batched_decode_prerot_kernel(
    const half* __restrict__ X_had_all, // [P, T, K] FP16
    BatchedProjParams<OutT>  pr,
    float*      __restrict__ partials,
    const int T,
    const int K,
    const int SK,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    const int global_nb = blockIdx.x;
    const int sk = SPLIT_K ? blockIdx.y : 0;
    const uint16_t* trellis; const half *suh, *svh, *bias; OutT* Y;
    int N, local_nb; Exl3Epilogue ep; float ep_p, inv_ep_p;
    const int p = select_batched_proj(pr, global_nb, trellis, suh, svh, bias, Y, N, local_nb, ep, ep_p, inv_ep_p);
    const half* X_had_p = X_had_all + static_cast<size_t>(p) * static_cast<size_t>(T) * K;
    exl3_mul1_decode_body<BITS_X2, ROWS, false, SPLIT_K, OutT, false, HAS_ACTIVE_T>(
        X_had_p, trellis, svh, bias, Y, partials, T, K, N, SK, local_nb, global_nb, sk, ep, ep_p, inv_ep_p, nullptr, d_active_T);
}

// PR #64 Lever 1c: Single-launch last-CTA FSK for pre-rotated batched decode (`ROWS in {8, 16, 32}`).
template <int BITS_X2, int ROWS, typename OutT, bool HAS_ACTIVE_T = false>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_batched_decode_prerot_fsk_kernel(
    const half* __restrict__ X_had_all, // [P, T, K] FP16
    BatchedProjParams<OutT>  pr,
    float*      __restrict__ partials,
    const int T,
    const int K,
    const int SK,
    uint32_t*      __restrict__ fsk_done = nullptr,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    const int global_nb = blockIdx.x;
    const int sk = blockIdx.y;
    const uint16_t* trellis; const half *suh, *svh, *bias; OutT* Y;
    int N, local_nb; Exl3Epilogue ep; float ep_p, inv_ep_p;
    const int p = select_batched_proj(pr, global_nb, trellis, suh, svh, bias, Y, N, local_nb, ep, ep_p, inv_ep_p);
    const half* X_had_p = X_had_all + static_cast<size_t>(p) * static_cast<size_t>(T) * K;
    exl3_mul1_decode_body<BITS_X2, ROWS, false, true, OutT, true, HAS_ACTIVE_T>(
        X_had_p, trellis, svh, bias, Y, partials, T, K, N, SK, local_nb, global_nb, sk, ep, ep_p, inv_ep_p, fsk_done, d_active_T);
}

template <int BITS_X2, int ROWS, typename OutT, bool HAS_ACTIVE_T = false>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_batched_decode_prerot_cluster_kernel(
    const half* __restrict__ X_had_all, // [P, T, K] FP16
    BatchedProjParams<OutT>  pr,
    const int T,
    const int K,
    const int SK,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    const int global_nb = blockIdx.x / SK;
    const int sk = blockIdx.x % SK;
    const uint16_t* trellis; const half *suh, *svh, *bias; OutT* Y;
    int N, local_nb; Exl3Epilogue ep; float ep_p, inv_ep_p;
    const int p = select_batched_proj(pr, global_nb, trellis, suh, svh, bias, Y, N, local_nb, ep, ep_p, inv_ep_p);
    const half* X_had_p = X_had_all + static_cast<size_t>(p) * static_cast<size_t>(T) * K;
    exl3_mul1_decode_body<BITS_X2, ROWS, true, false, OutT, false, HAS_ACTIVE_T>(
        X_had_p, trellis, svh, bias, Y, nullptr, T, K, N, SK, local_nb, global_nb, sk, ep, ep_p, inv_ep_p, nullptr, d_active_T);
}

// Wave F1-C: Batched Tall-Tile T=33..64 (MT=4, 512 threads) sharing `X_had_all[P, T, K]` across P projections!
template <int BITS_X2, bool SPLIT_K, typename OutT>
__global__ __launch_bounds__(512, 1)
void exl3_mul1_batched_decode_t64_kernel(
    const half* __restrict__ X_had_all, // [P, T, K] FP16
    BatchedProjParams<OutT>  pr,
    float*      __restrict__ partials,
    const int T,
    const int K,
    const int SK
) {
    const int global_nb = blockIdx.x;
    const int sk = SPLIT_K ? blockIdx.y : 0;
    const uint16_t* trellis; const half *suh, *svh, *bias; OutT* Y;
    int N, local_nb; Exl3Epilogue ep; float ep_p, inv_ep_p;
    const int p = select_batched_proj(pr, global_nb, trellis, suh, svh, bias, Y, N, local_nb, ep, ep_p, inv_ep_p);
    const half* X_had_p = X_had_all + static_cast<size_t>(p) * static_cast<size_t>(T) * K;
    exl3_mul1_decode_t64_body<BITS_X2, false, SPLIT_K, OutT>(
        X_had_p, trellis, svh, bias, Y, partials, T, K, N, SK, local_nb, global_nb, sk, ep, ep_p, inv_ep_p);
}

// Wave F2-A4: Batched Tall-Tile T=33..64 Cluster-SK (eliminates HBM partials & reduce_had on SAM K=63!)
template <int BITS_X2, typename OutT>
__global__ __launch_bounds__(512, 1)
void exl3_mul1_batched_decode_t64_cluster_kernel(
    const half* __restrict__ X_had_all, // [P, T, K] FP16
    BatchedProjParams<OutT>  pr,
    const int T,
    const int K,
    const int SK
) {
    const int global_nb = blockIdx.x / SK;
    const int sk = blockIdx.x % SK;
    const uint16_t* trellis; const half *suh, *svh, *bias; OutT* Y;
    int N, local_nb; Exl3Epilogue ep; float ep_p, inv_ep_p;
    const int p = select_batched_proj(pr, global_nb, trellis, suh, svh, bias, Y, N, local_nb, ep, ep_p, inv_ep_p);
    const half* X_had_p = X_had_all + static_cast<size_t>(p) * static_cast<size_t>(T) * K;
    exl3_mul1_decode_t64_body<BITS_X2, true, false, OutT>(
        X_had_p, trellis, svh, bias, Y, nullptr, T, K, N, SK, local_nb, global_nb, sk, ep, ep_p, inv_ep_p);
}

template <typename OutT>
__global__ __launch_bounds__(256)
void exl3_mul1_batched_decode_reduce_had_kernel(
    const float* __restrict__ partials, // [total_n_chunks, T, SK, 128]
    BatchedProjParams<OutT>   pr,
    const int T,
    const int total_n_chunks,
    const int SK
) {
    pdl_wait();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int vec = blockIdx.x * 8 + warp;
    if (vec >= total_n_chunks * T) {
        pdl_trigger();
        return;
    }

    const int global_nb = vec / T;
    const int tok = vec - global_nb * T;

    const uint16_t* trellis; const half *suh, *svh, *bias; OutT* Y;
    int N, local_nb; Exl3Epilogue ep; float ep_p, inv_ep_p;
    select_batched_proj(pr, global_nb, trellis, suh, svh, bias, Y, N, local_nb, ep, ep_p, inv_ep_p);

    const float4* src = reinterpret_cast<const float4*>(
        partials + (static_cast<size_t>(vec) * SK) * 128ULL
    );
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int sk = 0; sk < SK; ++sk) {
        const float4 v = src[sk * 32 + lane];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }

    had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
    if (svh != nullptr) {
        float s0, s1, s2, s3;
        load4_f32(svh + local_nb * 128, lane, s0, s1, s2, s3);
        sum.x *= s0; sum.y *= s1; sum.z *= s2; sum.w *= s3;
    }
    if (bias != nullptr) {
        float b0, b1, b2, b3;
        load4_f32(bias + local_nb * 128, lane, b0, b1, b2, b3);
        sum.x += b0; sum.y += b1; sum.z += b2; sum.w += b3;
    }
    apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, ep, ep_p, inv_ep_p);
    pdl_trigger();
    store4_from_f32(Y + static_cast<size_t>(tok) * N + local_nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
}

struct DecodeSkPlan {
    int  sk          = 1;
    bool use_cluster = false;
};

inline int max_sk_had_chunks(int k_slices, int sk) {
    int m = 0;
    for (int s = 0; s < sk; ++s) {
        const int sb = (k_slices * s) / sk;
        const int se = (k_slices * (s + 1)) / sk;
        const int c = ((se + 7) >> 3) - (sb >> 3);
        if (c > m) m = c;
    }
    return m;
}

inline bool optc_exl3_env_bool(const char* name, bool default_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

// PR #64 Shared EXL3 TVD=0 Levers (all default to 1 for paired A/B ablation):
//   - OPTC_EXL3_DENSE_WAVE_FIX      (default 1; 0=off, 1=SK=1 wave-balance [121..169] + narrow-N 160/168 wave fill, 2=SK=2 FSK [121..169])
//   - OPTC_EXL3_BATCHED_FSK         (default 1): last-CTA FSK replacing 2-launch batched_decode_coop + batched_decode_reduce_had
//   - OPTC_EXL3_MOE_GU_FSK          (default 1): last-CTA FSK on MoE gu_prerot/gu_coop eliminating 48 gu_reduce_had launches/r
//   - OPTC_EXL3_MOE_CSR_FSK         (default 1): last-CTA FSK on MoE csr_prerot/coop eliminating 28 moe_csr_reduce_had_4warp launches/r
//   - OPTC_EXL3_MOE_L2_EVICT_FIRST  (default 1): L2::evict_first PTX cache policy on routed_moe_bank trellis cp.async loads
//   - OPTC_EXL3_DECODE_INPUT_HAD_WIDE (default 1): decode-only (max_slots <= 160) 1-wave flat-slot input_had_dual / input_had
inline int optc_exl3_dense_wave_fix_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_EXL3_DENSE_WAVE_FIX");
        if (!v || !*v) return 1;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
        const int parsed = std::atoi(v);
        return (parsed >= 0 && parsed <= 2) ? parsed : 1;
    }();
    return mode;
}

inline bool optc_exl3_batched_fsk_enabled() noexcept {
    static const bool env_val = optc_exl3_env_bool("OPTC_EXL3_BATCHED_FSK", false); // Opt-in (-3.95% FN DFlash-2)
    return env_val;
}

inline bool optc_exl3_moe_gu_fsk_enabled() noexcept {
    static const bool env_val = optc_exl3_env_bool("OPTC_EXL3_MOE_GU_FSK", false); // Opt-in (-3.88% FN DFlash-2)
    return env_val;
}

inline bool optc_exl3_moe_csr_fsk_enabled() noexcept {
    static const bool env_val = optc_exl3_env_bool("OPTC_EXL3_MOE_CSR_FSK", true);
    return env_val;
}

inline bool optc_exl3_moe_l2_evict_first_enabled() noexcept {
    static const bool env_val = optc_exl3_env_bool("OPTC_EXL3_MOE_L2_EVICT_FIRST", true);
    return env_val;
}

inline bool optc_exl3_decode_input_had_wide_enabled() noexcept {
    static const bool env_val = optc_exl3_env_bool("OPTC_EXL3_DECODE_INPUT_HAD_WIDE", false); // Opt-in (-0.49..-4.8% spec)
    return env_val;
}

inline bool optc_exl3_decode_fsk_t8_enabled(int ctrl_override) noexcept {
    if (ctrl_override >= 0) return ctrl_override != 0;
    static const bool env_val = optc_exl3_env_bool("OPTC_EXL3_DECODE_FSK_T8", true);
    return env_val;
}

inline bool optc_exl3_moe_reduce_4warp_enabled(int ctrl_override) noexcept {
    if (ctrl_override >= 0) return ctrl_override != 0;
    static const bool env_val = optc_exl3_env_bool("OPTC_EXL3_MOE_REDUCE_4WARP", true);
    return env_val;
}

inline DecodeSkPlan choose_decode_sk_plan(int K, int N, int T, size_t avail_partial_bytes, int cluster_mode) {
    const int n_chunks = N >> 7;
    const int k_slices = K >> 4;
    if (n_chunks >= 170) return {1, false};

    // Scoped strictly to T <= 2 per paired RTX 5090 A/B: +12.0% FN Plain / +2.28% Nano Plain,
    // while keeping T=8 DFlash-2 at 4/4 bit-exact TVD=0 and zero regression!
    const int wave_fix = (T <= 2) ? optc_exl3_dense_wave_fix_mode() : 0;
    const int max_k_sk = max(1, k_slices / 6); // >= 1..2 k-tiles per warp across WK=4 warps
    // Shape-keyed ONLY on (K, N, cluster_mode, wave_fix) so T=1..64 share IDENTICAL SK & K-reduction order (0-bit row invariance!).
    // DSMEM Cluster SK in {2, 4} runs across ALL T in [1..16] (`can_cluster_t16`), Cluster SK=3 runs across T in [1..8]
    // (`can_cluster_t8`, zero reduce_had on dense.w1), while SK=8 Cluster runs ONLY at T==1 (`can_cluster_t1`) because
    // RTX 5090 silicon microbench proved PDL-overlapped HBM SK=8 beats Cluster-8 by -3.7..-4.1 us/call at T=8!
    const bool can_cluster_t16 = (T >= 1 && T <= 16) && (cluster_mode > 0) && sm90_features_supported();
    const bool can_cluster_t8  = (T >= 1 && T <= ((cluster_mode == 2) ? 1 : 8)) && (cluster_mode > 0) && sm90_features_supported();
    const bool can_cluster_t1  = (T == 1) && (cluster_mode > 0) && sm90_features_supported();
    const size_t bytes_per_sk  = static_cast<size_t>(T) * static_cast<size_t>(N) * sizeof(float);
    const int max_mem_sk_probe = (bytes_per_sk > 0) ? static_cast<int>(avail_partial_bytes / bytes_per_sk) : 0;

    int want_sk = 1;
    bool use_cluster = false;

    if (n_chunks >= 121) {
        // N in [15488..21632] (Nano GDP QKVZ batched N=18432 -> n_chunks=144, Flash GDN QKVZ N=16384 -> n_chunks=128):
        // PR #64 (`OPTC_EXL3_DENSE_WAVE_FIX=1`): SK=1 (128 / 144 CTAs <= 170 SMs = 1 single wave, ZERO 49% empty wave-2
        // cliff, ZERO cluster.sync() / GPC placement stalls, 0-bit row invariant across T=1..64!).
        // Mode 2 tests non-cluster SK=2 FSK (no cluster sync) for silicon A/B against SK=1.
        if (cluster_mode == 3 || wave_fix == 1) {
            want_sk = 1;
            use_cluster = false;
        } else if (wave_fix == 2) {
            want_sk = min(2, max_k_sk);
            use_cluster = false;
        } else {
            want_sk = min(2, max_k_sk);
            use_cluster = can_cluster_t16 && (want_sk == 2);
        }
    } else if (n_chunks >= 86) {
        // N in [11008..15360] (e.g. Nano Dense ffn.w1 N=12288 -> n_chunks=96, Flash QSA qkv+idx N=13952 -> n_chunks=109):
        // SK=3 Cluster-3 across T=1..8 (288..327 CTAs <= 340 = 0.67K/SM), SK=3 HBM + PDL at T>=9 (0-bit row invariant!).
        want_sk = min(340 / n_chunks, min(16, max_k_sk));
        if (cluster_mode != 2 && can_cluster_t8 && want_sk >= 2 && want_sk <= 4) {
            use_cluster = true;
        }
    } else if (n_chunks >= 33) {
        // N in [4224..10880] (Nano QSA QKV n_chunks=36, k_proj n_chunks=72, Flash in_proj_qkv n_chunks=80):
        // Cluster SK=4 (144..320 CTAs, 3-4 clusters/GPC) wins across ALL T=1..16!
        want_sk = min(4, max_k_sk);
        use_cluster = can_cluster_t16 && (want_sk == 2 || want_sk == 4);
    } else if (K <= 4096) {
        // Narrow-N trunk projections (N <= 4096, K <= 4096):
        // PR #64 (`OPTC_EXL3_DENSE_WAVE_FIX > 0`, strictly honoring Dead-End #3 & #38):
        //   - K >= 2560 & n_chunks <= 20 (FN shared_gate+up n_chunks=10 -> SK=16 = 160 CTAs vs 80;
        //     Nano latent_down n_chunks=6 -> SK=16 = 96 CTAs vs 48; FN N=2560 n_chunks=20 -> SK=8 = 160 CTAs):
        //     Fill 1 full wave of 170 SMs via single-launch non-cluster FSK!
        //   - K < 2560 (FN shared_down K=640 n_chunks=20 -> SK=8 = 160 CTAs vs 80;
        //     Nano gdp.o_proj K=1536 & latent_up K=768 n_chunks=24 -> SK=7 = 168 CTAs vs 96):
        //     Fill 1 full RTX 5090 wave (160..168 / 170 SMs = 94-99% SM fill!) via non-cluster FSK!
        if (cluster_mode == 5 && K >= 1536 && n_chunks >= 24) {
            want_sk = (n_chunks >= 32) ? min(5, max_k_sk) : min(6, max_k_sk);
            use_cluster = can_cluster_t1;
        } else if (wave_fix > 0 && K >= 2560 && n_chunks <= 20 && max_k_sk >= 8 && max_mem_sk_probe >= 8) {
            want_sk = min(170 / n_chunks, min(16, max_k_sk));
            if (want_sk < 8) want_sk = 8;
            use_cluster = (want_sk == 8) && can_cluster_t1;
        } else if (wave_fix > 0 && K < 2560 && max_mem_sk_probe >= 4) {
            const int max_k_sk_wide = max(1, k_slices / 5);
            want_sk = min(170 / n_chunks, min(16, max_k_sk_wide));
            if (want_sk < 1) want_sk = 1;
            use_cluster = can_cluster_t16 && (want_sk == 2 || want_sk == 4);
        } else if (K >= 2560 && max_k_sk >= 8 && cluster_mode > 0 && cluster_mode != 4) {
            want_sk = 8;
            use_cluster = can_cluster_t1;
        } else if (cluster_mode > 0 && max_k_sk >= 4) {
            want_sk = 4;
            use_cluster = can_cluster_t16;
        } else if (cluster_mode > 0 && max_k_sk >= 2) {
            want_sk = 2;
            use_cluster = can_cluster_t16;
        } else {
            want_sk = min(340 / n_chunks, min(16, max_k_sk));
            if (can_cluster_t16 && (want_sk == 2 || want_sk == 4)) use_cluster = true;
        }
    } else {
        // Large-K narrow-N (Flash gdn_out/qsa_o 6144x2560, Nano Dense ffn.w2 12288x3072):
        // Strictly honors Dead-End #38: default uses SK=16 (FN 320 CTAs) / SK=14 (Nano 336 CTAs) across T=1..64!
        const int gdn_mode = dispatch_control().gdn_out_sk_mode;
        if (gdn_mode == 1 && K <= 8192 && n_chunks >= 16 && n_chunks <= 32 && max_k_sk >= 8 && cluster_mode > 0) {
            want_sk = 8;
            use_cluster = can_cluster_t1;
        } else {
            want_sk = min(340 / n_chunks, min(16, max_k_sk));
        }
    }

    if (want_sk < 1) want_sk = 1;
    if (use_cluster) {
        return {want_sk, true};
    }

    const int max_mem_sk = (bytes_per_sk > 0) ? max_mem_sk_probe : 1;
    if (want_sk > max_mem_sk) want_sk = max_mem_sk;
    if (want_sk < 1) want_sk = 1;
    return {want_sk, false};
}

} // namespace detail

template <typename InT, typename OutT, bool ALLOW_ACTIVE_T = false>
inline cudaError_t exl3_mul1_gemm_decode(
    const InT*      X,
    const uint16_t* trellis,
    const half*     suh,
    const half*     svh,
    OutT*           Y,
    int             T,
    int             K,
    int             N,
    int             bits_x2,
    void*           workspace,
    size_t          workspace_bytes,
    cudaStream_t    stream            = nullptr,
    const half*     bias              = nullptr,
    bool            input_already_had = false,
    Exl3Epilogue    epilogue          = Exl3Epilogue::NONE,
    float           epilogue_param    = 16.0f,
    uint32_t*       fsk_done          = nullptr,
    const int32_t*  d_active_T        = nullptr
) {
    if (T <= 0 || K <= 0 || N <= 0) return cudaSuccess;
    if (T > 64 || (K & 127) != 0 || (N & 127) != 0 || !is_supported_bits_x2(bits_x2)) {
        return cudaErrorInvalidValue;
    }

    const float inv_ep_param = (epilogue_param > 0.0f) ? (1.0f / epilogue_param) : 0.0f;
    const auto& ctrl = dispatch_control();
    const bool enable_pdl   = (ctrl.enable_pdl != 0);
    const int  cluster_mode = ctrl.enable_cluster_sk;

    const size_t x_had_bytes = align_up_256(static_cast<size_t>(T) * static_cast<size_t>(K) * sizeof(half));
    half*  x_had_ptr   = nullptr;
    float* partial_ptr = nullptr;
    size_t partial_cap = 0ULL;

    if (workspace != nullptr && workspace_bytes > 0) {
        const uintptr_t raw = reinterpret_cast<uintptr_t>(workspace);
        const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
        const size_t pad = static_cast<size_t>(aligned - raw);
        if (pad < workspace_bytes) {
            uint8_t* p = reinterpret_cast<uint8_t*>(aligned);
            size_t rem = workspace_bytes - pad;
            if (!input_already_had) {
                if (rem >= x_had_bytes) {
                    x_had_ptr = reinterpret_cast<half*>(p);
                    p   += x_had_bytes;
                    rem -= x_had_bytes;
                }
            }
            if (rem >= 256ULL) {
                partial_ptr = reinterpret_cast<float*>(p);
                partial_cap = rem;
            }
        }
    }

    const int n_chunks = N >> 7;
    const int cluster_mode_here = (partial_cap > 0 || workspace == nullptr) ? cluster_mode : 0;
    const detail::DecodeSkPlan plan = detail::choose_decode_sk_plan(K, N, T, partial_cap, cluster_mode_here);
    const int SK = plan.sk;
    const int wave_fix = detail::optc_exl3_dense_wave_fix_mode();
    const bool fsk_t8_en = detail::optc_exl3_decode_fsk_t8_enabled(ctrl.decode_fsk_t8);
    const bool use_fsk_t1 = (T == 1) && (SK > 1) && !plan.use_cluster && (n_chunks <= 256) &&
                            (partial_ptr != nullptr) &&
                            ((wave_fix > 0 && fsk_t8_en) ||
                             (ctrl.gdn_out_sk_mode == 2 && K >= 4096 && K <= 8192 && n_chunks <= 24 && SK >= 8));

    // Path 1: T=1 single-launch fused or cooperative CTA-shared input-had_128 + trellis GEMM (+ Cluster/FSK Split-K).
    if (!input_already_had && T == 1) {
        const int k_slices = K >> 4;
        const int stages = (bits_x2 <= 8) ? 4 : 3;
        const size_t stage_bytes = 8ULL * static_cast<size_t>(stages) * static_cast<size_t>(4 * bits_x2) * 16ULL;
        const int max_n_ch = detail::max_sk_had_chunks(k_slices, SK);
        const size_t xh_smem = static_cast<size_t>(max_n_ch) * 256ULL;
        const size_t red_smem = 4ULL * 1ULL * 132ULL * sizeof(float); // 2,112 B
        const size_t dyn_smem = (stage_bytes + xh_smem > red_smem) ? (stage_bytes + xh_smem) : red_smem;
        const int t1_coop_min_k = (wave_fix > 0) ? 512 : 2048;
        const bool use_t1_coop =
            (ctrl.decode_t1_coop == 1 && dyn_smem <= 32768ULL) ||
            (ctrl.decode_t1_coop < 0 && K >= t1_coop_min_k && n_chunks <= 96 && dyn_smem <= 24576ULL);

        return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
            constexpr int BX2 = decltype(tag)::value;
            if (use_t1_coop) {
                if (plan.use_cluster && SK > 1) {
                    return detail::launch_exl3_cluster_kernel(
                        enable_pdl, SK, dim3(n_chunks * SK), dim3(256), dyn_smem, stream,
                        detail::exl3_mul1_decode_coop_cluster_kernel<BX2, 1, InT, OutT>,
                        X, trellis, suh, svh, bias, Y, T, K, N, SK, epilogue, epilogue_param, inv_ep_param, static_cast<const int32_t*>(nullptr));
                } else if (SK == 1) {
                    return detail::launch_exl3_kernel(
                        enable_pdl, dim3(n_chunks), dim3(256), dyn_smem, stream,
                        detail::exl3_mul1_decode_coop_kernel<BX2, 1, false, InT, OutT>,
                        X, trellis, suh, svh, bias, Y, nullptr, T, K, N, 1, epilogue, epilogue_param, inv_ep_param, static_cast<const int32_t*>(nullptr));
                } else if (use_fsk_t1) {
                    return detail::launch_exl3_kernel(
                        enable_pdl, dim3(n_chunks, SK), dim3(256), dyn_smem, stream,
                        detail::exl3_mul1_decode_coop_fsk_kernel<BX2, 1, InT, OutT>,
                        X, trellis, suh, svh, bias, Y, partial_ptr, T, K, N, SK, epilogue, epilogue_param, inv_ep_param, fsk_done, static_cast<const int32_t*>(nullptr));
                } else {
                    cudaError_t err = detail::launch_exl3_kernel(
                        enable_pdl, dim3(n_chunks, SK), dim3(256), dyn_smem, stream,
                        detail::exl3_mul1_decode_coop_kernel<BX2, 1, true, InT, OutT>,
                        X, trellis, suh, nullptr, nullptr, nullptr, partial_ptr, T, K, N, SK,
                        Exl3Epilogue::NONE, epilogue_param, inv_ep_param, static_cast<const int32_t*>(nullptr));
                    if (err != cudaSuccess) return err;
                    const int red_grid = (n_chunks * T + 7) >> 3;
                    return detail::launch_exl3_kernel(
                        enable_pdl, dim3(red_grid), dim3(256), 0, stream,
                        detail::exl3_mul1_decode_reduce_had_kernel<OutT>,
                        partial_ptr, svh, bias, Y, T, N, SK, epilogue, epilogue_param, inv_ep_param);
                }
            }
            if (plan.use_cluster && SK > 1) {
                return detail::launch_exl3_cluster_kernel(
                    enable_pdl, SK, dim3(n_chunks * SK), dim3(256), 0, stream,
                    detail::exl3_mul1_decode_fused_cluster_kernel<BX2, 1, InT, OutT>,
                    X, trellis, suh, svh, bias, Y, T, K, N, SK, epilogue, epilogue_param, inv_ep_param);
            } else if (SK == 1) {
                return detail::launch_exl3_kernel(
                    enable_pdl, dim3(n_chunks), dim3(256), 0, stream,
                    detail::exl3_mul1_decode_fused_kernel<BX2, 1, false, InT, OutT>,
                    X, trellis, suh, svh, bias, Y, nullptr, T, K, N, 1, epilogue, epilogue_param, inv_ep_param);
            } else {
                cudaError_t err = detail::launch_exl3_kernel(
                    enable_pdl, dim3(n_chunks, SK), dim3(256), 0, stream,
                    detail::exl3_mul1_decode_fused_kernel<BX2, 1, true, InT, OutT>,
                    X, trellis, suh, nullptr, nullptr, nullptr, partial_ptr, T, K, N, SK,
                    Exl3Epilogue::NONE, epilogue_param, inv_ep_param);
                if (err != cudaSuccess) return err;
                const int red_grid = (n_chunks * T + 7) >> 3;
                return detail::launch_exl3_kernel(
                    enable_pdl, dim3(red_grid), dim3(256), 0, stream,
                    detail::exl3_mul1_decode_reduce_had_kernel<OutT>,
                    partial_ptr, svh, bias, Y, T, N, SK, epilogue, epilogue_param, inv_ep_param);
            }
        });
    }

    const bool use_fsk_t8  = (T >= 2 && T <= 8) && fsk_t8_en &&
                             (n_chunks <= 256) && (SK > 1) && (partial_ptr != nullptr);
    const bool use_fsk_t16 = (T >= 9 && T <= 16) && (wave_fix > 0) && fsk_t8_en &&
                             (n_chunks <= 256) && (SK > 1) && (partial_ptr != nullptr);
    // Path 2: T=2..16 single-launch cooperative CTA-shared input-had_128 (+ Cluster / FSK Split-K!).
    // Rotates X once per CTA before K-loop -> 64-72 regs (ROWS=8) / 80-90 regs (ROWS=16) with ZERO had_128 in K-loop!
    // Wave N5: include `n_chunks <= 96` at T<=8 (Dense ffn.w1 N=12288, SK=3 -> 24.5 KB SMEM, 1-launch Cluster-3!).
    if (!input_already_had && T >= 2 && T <= 16 && (n_chunks <= 85 || (T <= 8 && n_chunks <= 96))) {
        const int k_slices = K >> 4;
        const int stages = (T > 8 && bits_x2 >= 6) ? 3 : ((bits_x2 <= 8) ? 4 : 3);
        const size_t stage_bytes = 8ULL * static_cast<size_t>(stages) * static_cast<size_t>(4 * bits_x2) * 16ULL;
        const int max_n_ch = detail::max_sk_had_chunks(k_slices, SK);
        const size_t xh_smem = static_cast<size_t>(T) * static_cast<size_t>(max_n_ch) * 256ULL;
        const size_t red_smem = 4ULL * 8ULL * 132ULL * sizeof(float); // 16,896 B
        const size_t dyn_smem = (stage_bytes + xh_smem > red_smem) ? (stage_bytes + xh_smem) : red_smem;
        if (dyn_smem <= 32768ULL) {
            return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
                constexpr int BX2 = decltype(tag)::value;
                auto launch_coop = [&](auto rows_tag) -> cudaError_t {
                    constexpr int R = decltype(rows_tag)::value;
                    if constexpr (ALLOW_ACTIVE_T) {
                        if (d_active_T != nullptr) {
                            if (plan.use_cluster && SK > 1) {
                                return detail::launch_exl3_cluster_kernel(
                                    enable_pdl, SK, dim3(n_chunks * SK), dim3(256), dyn_smem, stream,
                                    detail::exl3_mul1_decode_coop_cluster_kernel<BX2, R, InT, OutT, true>,
                                    X, trellis, suh, svh, bias, Y, T, K, N, SK, epilogue, epilogue_param, inv_ep_param, d_active_T);
                            } else if (SK == 1) {
                                return detail::launch_exl3_kernel(
                                    enable_pdl, dim3(n_chunks), dim3(256), dyn_smem, stream,
                                    detail::exl3_mul1_decode_coop_kernel<BX2, R, false, InT, OutT, true>,
                                    X, trellis, suh, svh, bias, Y, nullptr, T, K, N, 1, epilogue, epilogue_param, inv_ep_param, d_active_T);
                            } else if ((R == 8 && use_fsk_t8) || (R == 16 && use_fsk_t16)) {
                                return detail::launch_exl3_kernel(
                                    enable_pdl, dim3(n_chunks, SK), dim3(256), dyn_smem, stream,
                                    detail::exl3_mul1_decode_coop_fsk_kernel<BX2, R, InT, OutT, true>,
                                    X, trellis, suh, svh, bias, Y, partial_ptr, T, K, N, SK, epilogue, epilogue_param, inv_ep_param, fsk_done, d_active_T);
                            }
                        }
                    }
                    if (plan.use_cluster && SK > 1) {
                        return detail::launch_exl3_cluster_kernel(
                            enable_pdl, SK, dim3(n_chunks * SK), dim3(256), dyn_smem, stream,
                            detail::exl3_mul1_decode_coop_cluster_kernel<BX2, R, InT, OutT>,
                            X, trellis, suh, svh, bias, Y, T, K, N, SK, epilogue, epilogue_param, inv_ep_param, static_cast<const int32_t*>(nullptr));
                    } else if (SK == 1) {
                        return detail::launch_exl3_kernel(
                            enable_pdl, dim3(n_chunks), dim3(256), dyn_smem, stream,
                            detail::exl3_mul1_decode_coop_kernel<BX2, R, false, InT, OutT>,
                            X, trellis, suh, svh, bias, Y, nullptr, T, K, N, 1, epilogue, epilogue_param, inv_ep_param, static_cast<const int32_t*>(nullptr));
                    } else if constexpr (R == 8) {
                        if (use_fsk_t8) {
                            return detail::launch_exl3_kernel(
                                enable_pdl, dim3(n_chunks, SK), dim3(256), dyn_smem, stream,
                                detail::exl3_mul1_decode_coop_fsk_kernel<BX2, 8, InT, OutT>,
                                X, trellis, suh, svh, bias, Y, partial_ptr, T, K, N, SK, epilogue, epilogue_param, inv_ep_param, fsk_done, static_cast<const int32_t*>(nullptr));
                        }
                        cudaError_t err = detail::launch_exl3_kernel(
                            enable_pdl, dim3(n_chunks, SK), dim3(256), dyn_smem, stream,
                            detail::exl3_mul1_decode_coop_kernel<BX2, 8, true, InT, OutT>,
                            X, trellis, suh, nullptr, nullptr, nullptr, partial_ptr, T, K, N, SK,
                            Exl3Epilogue::NONE, epilogue_param, inv_ep_param, static_cast<const int32_t*>(nullptr));
                        if (err != cudaSuccess) return err;
                        const int red_grid = (n_chunks * T + 7) >> 3;
                        return detail::launch_exl3_kernel(
                            enable_pdl, dim3(red_grid), dim3(256), 0, stream,
                            detail::exl3_mul1_decode_reduce_had_kernel<OutT>,
                            partial_ptr, svh, bias, Y, T, N, SK, epilogue, epilogue_param, inv_ep_param);
                    } else {
                        if (use_fsk_t16) {
                            return detail::launch_exl3_kernel(
                                enable_pdl, dim3(n_chunks, SK), dim3(256), dyn_smem, stream,
                                detail::exl3_mul1_decode_coop_fsk_kernel<BX2, R, InT, OutT>,
                                X, trellis, suh, svh, bias, Y, partial_ptr, T, K, N, SK, epilogue, epilogue_param, inv_ep_param, fsk_done, static_cast<const int32_t*>(nullptr));
                        }
                        cudaError_t err = detail::launch_exl3_kernel(
                            enable_pdl, dim3(n_chunks, SK), dim3(256), dyn_smem, stream,
                            detail::exl3_mul1_decode_coop_kernel<BX2, R, true, InT, OutT>,
                            X, trellis, suh, nullptr, nullptr, nullptr, partial_ptr, T, K, N, SK,
                            Exl3Epilogue::NONE, epilogue_param, inv_ep_param, static_cast<const int32_t*>(nullptr));
                        if (err != cudaSuccess) return err;
                        const int red_grid = (n_chunks * T + 7) >> 3;
                        return detail::launch_exl3_kernel(
                            enable_pdl, dim3(red_grid), dim3(256), 0, stream,
                            detail::exl3_mul1_decode_reduce_had_kernel<OutT>,
                            partial_ptr, svh, bias, Y, T, N, SK, epilogue, epilogue_param, inv_ep_param);
                    }
                };
                if (T <= 8) return launch_coop(std::integral_constant<int, 8>{});
                return launch_coop(std::integral_constant<int, 16>{});
            });
        }
    }

    // Fallback for T=2..8 when caller supplied zero workspace (e.g., wide N >= 170 chunks & no x_had workspace)
    if (!input_already_had && x_had_ptr == nullptr && T <= 8) {
        return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
            constexpr int BX2 = decltype(tag)::value;
            return detail::launch_exl3_kernel(
                enable_pdl, dim3(n_chunks), dim3(256), 0, stream,
                detail::exl3_mul1_decode_fused_kernel<BX2, 8, false, InT, OutT>,
                X, trellis, suh, svh, bias, Y, nullptr, T, K, N, 1, epilogue, epilogue_param, inv_ep_param);
        });
    }

    // Path 3: Pre-rotated X_had (lm_head, T=17..64 tall-tile, or input_already_had).
    const bool use_fsk_prerot = (wave_fix > 0) && fsk_t8_en && (SK > 1) && !plan.use_cluster &&
                                (n_chunks <= 256) && (partial_ptr != nullptr);
    const bool prerot_can_use_active_T =
        ALLOW_ACTIVE_T && (d_active_T != nullptr) && (T <= 16) &&
        ((plan.use_cluster && SK > 1 && SK <= 8) || (SK == 1) || use_fsk_prerot);
    const half* X_had_use = nullptr;
    if (input_already_had) {
        if constexpr (std::is_same_v<InT, half>) {
            X_had_use = X;
        } else {
            return cudaErrorInvalidValue;
        }
    } else {
        if (x_had_ptr == nullptr) return cudaErrorInvalidValue;
        const int32_t* const had_active_T = prerot_can_use_active_T ? d_active_T : nullptr;
        cudaError_t err = had_128_transform<InT, half, ALLOW_ACTIVE_T>(X, x_had_ptr, suh, nullptr, T, K, stream, had_active_T);
        if (err != cudaSuccess) return err;
        X_had_use = x_had_ptr;
    }

    return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
        constexpr int BX2 = decltype(tag)::value;
        auto launch_rows = [&](auto rows_tag) -> cudaError_t {
            constexpr int R = decltype(rows_tag)::value;
            if constexpr (ALLOW_ACTIVE_T && (R == 8 || R == 16)) {
                if (prerot_can_use_active_T) {
                    if (plan.use_cluster && SK > 1 && SK <= 8) {
                        return detail::launch_exl3_cluster_kernel(
                            enable_pdl, SK, dim3(n_chunks * SK), dim3(256), 0, stream,
                            detail::exl3_mul1_decode_cluster_kernel<BX2, R, OutT, true>,
                            X_had_use, trellis, svh, bias, Y, T, K, N, SK, epilogue, epilogue_param, inv_ep_param, d_active_T);
                    }
                    if (SK == 1) {
                        return detail::launch_exl3_kernel(
                            enable_pdl, dim3(n_chunks), dim3(256), 0, stream,
                            detail::exl3_mul1_decode_kernel<BX2, R, false, OutT, true>,
                            X_had_use, trellis, svh, bias, Y, nullptr, T, K, N, 1, epilogue, epilogue_param, inv_ep_param, d_active_T);
                    } else if (use_fsk_prerot) {
                        return detail::launch_exl3_kernel(
                            enable_pdl, dim3(n_chunks, SK), dim3(256), 0, stream,
                            detail::exl3_mul1_decode_fsk_kernel<BX2, R, OutT, true>,
                            X_had_use, trellis, svh, bias, Y, partial_ptr, T, K, N, SK, epilogue, epilogue_param, inv_ep_param, fsk_done, d_active_T);
                    }
                }
            }
            if (plan.use_cluster && SK > 1 && SK <= 8) {
                return detail::launch_exl3_cluster_kernel(
                    enable_pdl, SK, dim3(n_chunks * SK), dim3(256), 0, stream,
                    detail::exl3_mul1_decode_cluster_kernel<BX2, R, OutT>,
                    X_had_use, trellis, svh, bias, Y, T, K, N, SK, epilogue, epilogue_param, inv_ep_param, static_cast<const int32_t*>(nullptr));
            }
            if (SK == 1) {
                return detail::launch_exl3_kernel(
                    enable_pdl, dim3(n_chunks), dim3(256), 0, stream,
                    detail::exl3_mul1_decode_kernel<BX2, R, false, OutT>,
                    X_had_use, trellis, svh, bias, Y, nullptr, T, K, N, 1, epilogue, epilogue_param, inv_ep_param, static_cast<const int32_t*>(nullptr));
            } else if (use_fsk_prerot) {
                return detail::launch_exl3_kernel(
                    enable_pdl, dim3(n_chunks, SK), dim3(256), 0, stream,
                    detail::exl3_mul1_decode_fsk_kernel<BX2, R, OutT>,
                    X_had_use, trellis, svh, bias, Y, partial_ptr, T, K, N, SK, epilogue, epilogue_param, inv_ep_param, fsk_done, static_cast<const int32_t*>(nullptr));
            } else {
                cudaError_t err = detail::launch_exl3_kernel(
                    enable_pdl, dim3(n_chunks, SK), dim3(256), 0, stream,
                    detail::exl3_mul1_decode_kernel<BX2, R, true, OutT>,
                    X_had_use, trellis, nullptr, nullptr, nullptr, partial_ptr, T, K, N, SK,
                    Exl3Epilogue::NONE, epilogue_param, inv_ep_param, static_cast<const int32_t*>(nullptr));
                if (err != cudaSuccess) return err;
                const int red_grid = (n_chunks * T + 7) >> 3;
                return detail::launch_exl3_kernel(
                    enable_pdl, dim3(red_grid), dim3(256), 0, stream,
                    detail::exl3_mul1_decode_reduce_had_kernel<OutT>,
                    partial_ptr, svh, bias, Y, T, N, SK, epilogue, epilogue_param, inv_ep_param);
            }
        };

        if (T <= 8)  return launch_rows(std::integral_constant<int, 8>{});
        if (T <= 16) return launch_rows(std::integral_constant<int, 16>{});
        if (T <= 32) return launch_rows(std::integral_constant<int, 32>{});

#ifdef OPTC_EXL3_CODEBOOK_MCG
        // Under MCG codebook, T > 32 routes to zero-spill FP16-TC prefill (avoids decode_t64 reg pressure).
        return cudaErrorNotSupported;
#else
        // T in [33..64]: Tall-Tile MT=4 (512 threads, WN=4 x WK=4 x WNT=2) + Cluster-SK!
        if (plan.use_cluster && SK > 1 && SK <= 8) {
            return detail::launch_exl3_cluster_kernel(
                enable_pdl, SK, dim3(n_chunks * SK), dim3(512), 0, stream,
                detail::exl3_mul1_decode_t64_cluster_kernel<BX2, OutT>,
                X_had_use, trellis, svh, bias, Y, T, K, N, SK, epilogue, epilogue_param, inv_ep_param);
        } else if (SK == 1) {
            return detail::launch_exl3_kernel(
                enable_pdl, dim3(n_chunks), dim3(512), 0, stream,
                detail::exl3_mul1_decode_t64_kernel<BX2, false, OutT>,
                X_had_use, trellis, svh, bias, Y, nullptr, T, K, N, 1, epilogue, epilogue_param, inv_ep_param);
        } else {
            cudaError_t err = detail::launch_exl3_kernel(
                enable_pdl, dim3(n_chunks, SK), dim3(512), 0, stream,
                detail::exl3_mul1_decode_t64_kernel<BX2, true, OutT>,
                X_had_use, trellis, nullptr, nullptr, nullptr, partial_ptr, T, K, N, SK,
                Exl3Epilogue::NONE, epilogue_param, inv_ep_param);
            if (err != cudaSuccess) return err;
            const int red_grid = (n_chunks * T + 7) >> 3;
            return detail::launch_exl3_kernel(
                enable_pdl, dim3(red_grid), dim3(256), 0, stream,
                detail::exl3_mul1_decode_reduce_had_kernel<OutT>,
                partial_ptr, svh, bias, Y, T, N, SK, epilogue, epilogue_param, inv_ep_param);
        }
#endif
    });
}

// ============================================================================
// 3B. Multi-Projection Horizontal Batching (`exl3_mul1_gemm_batched_proj`)
// ============================================================================
// Executes P in {2, 3, 4} independent EXL3 projections sharing input X[T, K] (e.g. GDP Q+K+V+Z,
// Sparse MQA Q+K+V, or Gate+Up) in ONE single kernel launch across SMs!
//   - Independent trellis, suh, svh, bias, Y, N, epilogue per projection (zero .jane repack!)
//   - Shared X reads in L2, cuts 152 trunk launches -> 40 launches, lifts QSA k/v_proj from 2.1% -> ~60%+ HBM!
//   - 0-bit row-invariant across T=1..16; falls back cleanly to per-proj calls for T > 16 or mixed bits_x2.
static constexpr int kMaxBatchedProjs = detail::kMaxBatchedProjsInternal;

template <typename OutT>
struct Exl3BatchedProjItem {
    const uint16_t* trellis        = nullptr;
    const half*     suh            = nullptr;
    const half*     svh            = nullptr;
    const half*     bias           = nullptr;
    OutT*           Y              = nullptr;
    int             N              = 0;
    int             bits_x2        = 0;
    Exl3Epilogue    epilogue       = Exl3Epilogue::NONE;
    float           epilogue_param = 16.0f;
};

// ============================================================================
// 4. High-Throughput Batched Routed MoE (`exl3_mul1_moe_csr_gemm`)
// ============================================================================
// Operates on CSR-compacted active experts (`E <= 512, top-10`, decode `T=1`, verify `T=4..16`, prefill `T=128..1024`).
// Supports BOTH contiguous expert banks (`trellis_base`) and pointer arrays (`trellis_ptrs`).
// Three coordinated Wave N1 upgrades:
//   1. Cooperative CTA-shared input `had_128` (`GR=4` SMEM cap `<= 48 KB`, overlapped with prologue trellis
//      `cp.async`) eliminating 8x per-warp WHT duplication and shrinking SMEM/registers for higher SM occupancy.
//   2. Pre-rotated `X_had` fast path (`exl3_moe_csr_input_had` + `x_is_pre_rotated` or auto for `max_slots >= 20`)
//      eliminating up to 256x redundant WHTs on wide `W1` (`N=4096`) and `48x` on `W2` (`K=4096`), with
//      `ROWS=16` (`MT=1`) and `ROWS=32` (`MT=2`) tall-tile single-pass trellis decode.
//   3. Blackwell DSMEM Thread-Block-Cluster Split-K (`CLUSTER_SK in {2, 4}`) eliminating HBM partials and
//      second reduce-kernel launches on narrow-N MoE (`W2` / Flash `up`), plus fused `CLAMPED_RELU2` epilogue!
// 100% CUDA-Graph capturable (zero host sync; idle clusters exit uniformly when `u >= *d_u_active`).
namespace detail {

__device__ __forceinline__ const uint16_t* get_expert_trellis(
    const Exl3ExpertWeights& w, int e, size_t default_stride_u16
) {
    if (w.trellis_ptrs != nullptr) return w.trellis_ptrs[e];
    const size_t stride = (w.trellis_expert_stride_u16 != 0) ? w.trellis_expert_stride_u16 : default_stride_u16;
    return w.trellis_base + static_cast<size_t>(e) * stride;
}

__device__ __forceinline__ const half* get_expert_suh(const Exl3ExpertWeights& w, int e, int K) {
    if (w.suh_ptrs != nullptr) return w.suh_ptrs[e];
    if (w.suh_base != nullptr) return w.suh_base + static_cast<size_t>(e) * K;
    return nullptr;
}

__device__ __forceinline__ const half* get_expert_svh(const Exl3ExpertWeights& w, int e, int N) {
    if (w.svh_ptrs != nullptr) return w.svh_ptrs[e];
    if (w.svh_base != nullptr) return w.svh_base + static_cast<size_t>(e) * N;
    return nullptr;
}

// Optional fused post-Hadamard epilogue descriptor for MoE W1 -> X_w2_had fusion (0-bit exact!).
struct Exl3PostHadDesc {
    const half*        suh_base = nullptr;
    const half* const* suh_ptrs = nullptr;
    int                enabled  = 0;
};

__device__ __forceinline__ void apply_moe_post_had4_f32(
    float& v0, float& v1, float& v2, float& v3,
    const Exl3PostHadDesc& post_had,
    int e, int N, int nb, int lane
) {
    if (!post_had.enabled) return;
    // Round through FP16 for 0-bit exact parity with standalone W1 -> exl3_moe_csr_input_had(W2)!
    v0 = __half2float(__float2half_rn(v0));
    v1 = __half2float(__float2half_rn(v1));
    v2 = __half2float(__float2half_rn(v2));
    v3 = __half2float(__float2half_rn(v3));
    const half* nsuh = nullptr;
    if (post_had.suh_ptrs != nullptr)      nsuh = post_had.suh_ptrs[e];
    else if (post_had.suh_base != nullptr) nsuh = post_had.suh_base + static_cast<size_t>(e) * N;
    if (nsuh != nullptr) {
        float s0, s1, s2, s3;
        load4_f32(nsuh + nb * 128, lane, s0, s1, s2, s3);
        v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
    }
    had_128_warp_f32(v0, v1, v2, v3, lane, kHad128Scale);
}

// Pass 0: Gather X[tok_ids[p], :] * suh[e] -> had_128 -> X_had[p, :] (FP16) for all active CSR slots.
// Lean 128-thread (4 warps/CTA, 0 B SMEM, zero __syncthreads(), zero div, suh pinned in 4 regs), PDL-safe!
// Grid: (ceil((K / 128) / 4), max_active), Block: 128.
template <typename InT>
__global__ __launch_bounds__(128)
void exl3_moe_csr_input_had_kernel(
    const InT* __restrict__ X,
    Exl3ExpertWeights       weights,
    Exl3MoeCsrDesc          csr,
    half*      __restrict__ X_had, // [total_slots, K] FP16
    const int K
) {
    pdl_wait();
    const int u = blockIdx.y;
    if (u >= *csr.d_u_active) {
        pdl_trigger();
        return;
    }

    const int off0 = csr.tok_offsets[u];
    const int off1 = csr.tok_offsets[u + 1];
    if (off0 >= off1) {
        pdl_trigger();
        return;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ch   = blockIdx.x * 4 + warp;
    if (ch >= (K >> 7)) {
        pdl_trigger();
        return;
    }

    const int e = csr.active_exp[u];
    const half* suh_e = get_expert_suh(weights, e, K);
    float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
    if (suh_e != nullptr) {
        load4_f32(suh_e + ch * 128, lane, s0, s1, s2, s3);
    }

    for (int p = off0; p < off1; ++p) {
        const int in_row = (csr.tok_ids != nullptr) ? csr.tok_ids[p] : p;
        float v0, v1, v2, v3;
        load4_f32(X + static_cast<size_t>(in_row) * K + ch * 128, lane, v0, v1, v2, v3);
        if (suh_e != nullptr) {
            v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
        }
        had_128_warp_f32(v0, v1, v2, v3, lane, kHad128Scale);
        store4_from_f32(X_had + static_cast<size_t>(p) * K + ch * 128, lane, v0, v1, v2, v3);
    }
    pdl_trigger();
}

// PR #64 Lever 4b (`OPTC_EXL3_DECODE_INPUT_HAD_WIDE`): 1-wave decode grid config (`max_slots <= 160` ONLY!).
inline void choose_dec_input_had_cfg(
    int n_ch, int max_slots, int& ch_ctas, int& ch_per_cta, int& block_thr
) noexcept {
    ch_ctas    = max(1, min(n_ch, 170 / max(1, max_slots)));
    ch_per_cta = (n_ch + ch_ctas - 1) / ch_ctas;
    int n_warps = 4;
    if (ch_per_cta <= 8)            n_warps = ch_per_cta;
    else if ((ch_per_cta % 8) == 0) n_warps = 8;
    else if ((ch_per_cta % 5) == 0) n_warps = 5;
    else if ((ch_per_cta % 4) == 0) n_warps = 4;
    else                            n_warps = 4;
    block_thr = n_warps * 32;
}

// PR #64 Lever 4b: Decode-only (`max_slots <= 160`, T <= 16, < 0.5 MB L2-hot) flat-slot 1-wave MoE `input_had`.
// Eliminates idle `u >= U` CTAs and hot-expert serial `p` loops; strictly honors Dead-Ends #26 & #40 (never prefill!).
template <typename InT>
__global__ __launch_bounds__(256)
void exl3_moe_csr_input_had_dec_kernel(
    const InT* __restrict__ X,
    Exl3ExpertWeights       weights,
    Exl3MoeCsrDesc          csr,
    half*      __restrict__ X_had,
    const int K,
    const int ch_per_cta
) {
    pdl_wait();
    const int U = *csr.d_u_active;
    if (U <= 0) {
        pdl_trigger();
        return;
    }
    const int p_start = csr.tok_offsets[0];
    const int p_end   = csr.tok_offsets[U];
    const int p       = p_start + static_cast<int>(blockIdx.y);
    if (p >= p_end) {
        pdl_trigger();
        return;
    }
    const int n_ch   = K >> 7;
    const int ch_beg = static_cast<int>(blockIdx.x) * ch_per_cta;
    const int ch_end = min(n_ch, ch_beg + ch_per_cta);
    if (ch_beg >= ch_end) {
        pdl_trigger();
        return;
    }

    int lo = 0;
    int hi = U;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (csr.tok_offsets[mid + 1] <= p) lo = mid + 1;
        else hi = mid;
    }
    const int e      = csr.active_exp[lo];
    const int in_row = (csr.tok_ids != nullptr) ? csr.tok_ids[p] : p;
    const half* const suh_e = get_expert_suh(weights, e, K);
    const InT*  const x_row = X + static_cast<size_t>(in_row) * K;
    half*       const y_row = X_had + static_cast<size_t>(p) * K;

    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int n_warps = static_cast<int>(blockDim.x) >> 5;

    for (int ch = ch_beg + warp; ch < ch_end; ch += n_warps) {
        float v0, v1, v2, v3;
        load4_f32(x_row + ch * 128, lane, v0, v1, v2, v3);
        if (suh_e != nullptr) {
            float s0, s1, s2, s3;
            load4_f32(suh_e + ch * 128, lane, s0, s1, s2, s3);
            v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
        }
        had_128_warp_f32(v0, v1, v2, v3, lane, kHad128Scale);
        store4_from_f32(y_row + ch * 128, lane, v0, v1, v2, v3);
    }
    pdl_trigger();
}

// Cooperative CTA-shared input-had_128 MoE CSR GEMM body (WN=2 x WK=4 x WNT=4, GR=4, dynamic SMEM <= 48 KB).
// Templated `POST_HAD` guarantees ZERO register/SASS overhead when `next_suh_weights == nullptr`!
template <int BITS_X2, int GR, bool IS_CLUSTER, bool SPLIT_K, bool POST_HAD, typename InT, typename OutT, bool FUSED_SK = false>
__device__ __forceinline__ void exl3_mul1_moe_csr_coop_body(
    const InT* __restrict__ X,
    Exl3ExpertWeights       weights,
    Exl3MoeCsrDesc          csr,
    OutT*      __restrict__ Y,
    float*     __restrict__ partials,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    const Exl3PostHadDesc post_had,
    const bool         l2_evict_first = false
) {
    static_assert(GR == 4, "coop MoE uses GR=4 SMEM cap");
    static_assert(!(IS_CLUSTER && SPLIT_K), "IS_CLUSTER cannot combine with HBM SPLIT_K");

    pdl_wait();

    const int u = blockIdx.y;
    if (u >= *csr.d_u_active) {
        pdl_trigger();
        return;
    }

    const int off0 = csr.tok_offsets[u];
    const int off1 = csr.tok_offsets[u + 1];
    const int m_u  = off1 - off0;
    if (m_u <= 0) {
        pdl_trigger();
        return;
    }

    const int32_t* const tok_ids_ptr     = csr.tok_ids;
    const int32_t* const out_row_ids_ptr = csr.out_row_ids;

    constexpr int WK       = 4;
    constexpr int WNT      = 4;
    constexpr int kTileU32 = 4 * BITS_X2;
    constexpr int kTileU16 = 8 * BITS_X2;
    constexpr int kWarpU4  = WNT * BITS_X2;
    constexpr int STAGES   = (BITS_X2 <= 8) ? 4 : 3;
    constexpr size_t kStageBytes = 8ULL * STAGES * kWarpU4 * sizeof(uint4);

    extern __shared__ uint4 s_dyn[];
    uint4* sh_stage = s_dyn;
    half*  sh_xh    = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(s_dyn) + kStageBytes);
    float* sh_red   = reinterpret_cast<float*>(s_dyn);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wn   = warp & 1;
    const int wk   = warp >> 1;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int nb     = IS_CLUSTER ? (blockIdx.x / SK) : blockIdx.x;
    const int sk     = IS_CLUSTER ? (blockIdx.x % SK) : (SPLIT_K ? blockIdx.z : 0);
    const int sk_eff = (IS_CLUSTER || SPLIT_K) ? SK : 1;
    const int e      = csr.active_exp[u];

    const int n_tiles  = N >> 4;
    const int k_slices = K >> 4;
    const int n_chunks = N >> 7;
    const size_t default_stride_u16 = static_cast<size_t>(k_slices) * n_tiles * kTileU16;
    const uint16_t* const trellis_e = get_expert_trellis(weights, e, default_stride_u16);
    const half*     const svh_e     = SPLIT_K ? nullptr : get_expert_svh(weights, e, N);
    const half*           next_suh_e = nullptr;
    if constexpr (!SPLIT_K && POST_HAD) {
        if (post_had.enabled) {
            if (post_had.suh_ptrs != nullptr)      next_suh_e = post_had.suh_ptrs[e];
            else if (post_had.suh_base != nullptr) next_suh_e = post_had.suh_base + static_cast<size_t>(e) * N;
        }
    }
    const half*     const suh_e     = get_expert_suh(weights, e, K);

    const int sk_beg = (k_slices * sk) / sk_eff;
    const int sk_end = (k_slices * (sk + 1)) / sk_eff;
    const int sk_len = sk_end - sk_beg;

    const int chunk = (sk_len + WK - 1) / WK;
    const int ks0   = sk_beg + wk * chunk;
    const int myn   = max(0, min(chunk, sk_end - ks0));

    const int ch_beg = sk_beg >> 3;
    const int ch_end = (sk_end + 7) >> 3;
    const int n_ch   = ch_end - ch_beg;

    const DqLaneMeta<BITS_X2> dq_meta(lane);
    const size_t slice_stride_u4 = static_cast<size_t>(n_tiles) * BITS_X2;
    const uint4* g_base_u4 = reinterpret_cast<const uint4*>(
        trellis_e + (static_cast<size_t>(ks0) * n_tiles + nb * 8 + wn * WNT) * kTileU16
    );
    const uint64_t trellis_l2_pol = l2_evict_first ? optc::kernels::optc_l2_evict_first_policy() : 0ULL;

    for (int m_off = 0; m_off < m_u; m_off += GR) {
        if constexpr (!IS_CLUSTER) {
            if (m_off > 0) __syncthreads();
        }
        const int cur_m = min(GR, m_u - m_off);

        // 1. Issue prologue trellis loads into sh_stage BEFORE cooperative had_128!
        #pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < myn) {
                const uint4* src = g_base_u4 + static_cast<size_t>(s) * slice_stride_u4;
                uint4* dst = sh_stage + (warp * STAGES + s) * kWarpU4;
                #pragma unroll
                for (int idx = lane; idx < kWarpU4; idx += 32) {
                    cp_async_cg_16_trellis_moe(dst + idx, src + idx, l2_evict_first, trellis_l2_pol);
                }
            }
            cp_async_commit();
        }

        // 2. Cooperatively rotate cur_m * n_ch chunks ONCE per CTA across all 8 warps into sh_xh!
        const int total_jobs = cur_m * n_ch;
        for (int job = warp; job < total_jobs; job += 8) {
            const int r    = job / n_ch;
            const int ch_i = job - r * n_ch;
            const int ch   = ch_beg + ch_i;
            const int p_slot = off0 + m_off + r;
            const int in_row = (tok_ids_ptr != nullptr) ? tok_ids_ptr[p_slot] : p_slot;
            float v0, v1, v2, v3;
            load4_f32(X + static_cast<size_t>(in_row) * K + ch * 128, lane, v0, v1, v2, v3);
            if (suh_e != nullptr) {
                float s0, s1, s2, s3;
                load4_f32(suh_e + ch * 128, lane, s0, s1, s2, s3);
                v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
            }
            had_128_warp_f32(v0, v1, v2, v3, lane, kHad128Scale);
            store4_from_f32(sh_xh + (r * n_ch + ch_i) * 128, lane, v0, v1, v2, v3);
        }
        __syncthreads();

        float acc[WNT * 2][2];
        #pragma unroll
        for (int f = 0; f < WNT * 2; ++f) {
            acc[f][0] = 0.0f;
            acc[f][1] = 0.0f;
        }

        const bool r0_ok = (g < cur_m);
        const uint32_t* xh_r0 = r0_ok ? reinterpret_cast<const uint32_t*>(sh_xh + g * n_ch * 128) : nullptr;

        int rd_stage = 0;
        int wr_stage = STAGES - 1;

        for (int i = 0; i < myn; ++i) {
            cp_async_wait<STAGES - 2>();
            __syncwarp();

            const int pf_i = i + (STAGES - 1);
            if (pf_i < myn) {
                const uint4* src = g_base_u4 + static_cast<size_t>(pf_i) * slice_stride_u4;
                uint4* dst = sh_stage + (warp * STAGES + wr_stage) * kWarpU4;
                #pragma unroll
                for (int idx = lane; idx < kWarpU4; idx += 32) {
                    cp_async_cg_16_l2_256b(dst + idx, src + idx);
                }
            }
            cp_async_commit();

            const int local_ks = (ks0 + i) - (ch_beg << 3);
            const int a_off = local_ks * 8 + t4;
            const uint32_t a0 = r0_ok ? xh_r0[a_off]     : 0u;
            const uint32_t a2 = r0_ok ? xh_r0[a_off + 4] : 0u;

            const uint32_t* tile_base = reinterpret_cast<const uint32_t*>(
                sh_stage + (warp * STAGES + rd_stage) * kWarpU4);

            #pragma unroll
            for (int ni = 0; ni < WNT; ++ni) {
                uint32_t b00, b01, b10, b11;
                dq8_mul1<BITS_X2>(tile_base + ni * kTileU32, dq_meta, b00, b01, b10, b11);
                mma_f16_m16n8k16_r8_f32(acc[ni * 2 + 0][0], acc[ni * 2 + 0][1], a0, a2, b00, b01);
                mma_f16_m16n8k16_r8_f32(acc[ni * 2 + 1][0], acc[ni * 2 + 1][1], a0, a2, b10, b11);
            }

            rd_stage = (rd_stage + 1 == STAGES) ? 0 : (rd_stage + 1);
            wr_stage = (wr_stage + 1 == STAGES) ? 0 : (wr_stage + 1);
        }

        cp_async_wait<0>();
        if constexpr (!(SPLIT_K && FUSED_SK)) {
            if (m_off + GR >= m_u) pdl_trigger();
        }
        __syncthreads();

        if (r0_ok) {
            #pragma unroll
            for (int f = 0; f < WNT * 2; ++f) {
                const int col = wn * 64 + f * 8 + t4 * 2;
                *reinterpret_cast<float2*>(sh_red + (wk * GR + g) * 132 + col) = make_float2(acc[f][0], acc[f][1]);
            }
        }
        __syncthreads();

        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (warp < cur_m) {
            #pragma unroll
            for (int k = 0; k < WK; ++k) {
                const float4 v = reinterpret_cast<const float4*>(sh_red + (k * GR + warp) * 132)[lane];
                sum.x += v.x;
                sum.y += v.y;
                sum.z += v.z;
                sum.w += v.w;
            }
        }

        const int p_slot = off0 + m_off + warp;
        if constexpr (IS_CLUSTER) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            if (warp < cur_m) {
                reinterpret_cast<float4*>(sh_red + warp * 132)[lane] = sum;
            }
            cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
            cluster.sync();
            if (sk == 0 && warp < cur_m) {
                for (int r = 1; r < SK; ++r) {
                    const float* peer_row = cluster.map_shared_rank(sh_red + warp * 132, r);
                    const float4 pv = reinterpret_cast<const float4*>(peer_row)[lane];
                    sum.x += pv.x;
                    sum.y += pv.y;
                    sum.z += pv.z;
                    sum.w += pv.w;
                }
            }
            cluster.sync();
            if (sk == 0 && warp < cur_m) {
                const half* const svh_e = get_expert_svh(weights, e, N);
                float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
                if (svh_e != nullptr) load4_f32(svh_e + nb * 128, lane, sv0, sv1, sv2, sv3);
                had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                if (svh_e != nullptr) {
                    sum.x *= sv0; sum.y *= sv1; sum.z *= sv2; sum.w *= sv3;
                }
                const half* next_suh_e = nullptr;
                float ns0 = 1.0f, ns1 = 1.0f, ns2 = 1.0f, ns3 = 1.0f;
                if constexpr (POST_HAD) {
                    if (post_had.enabled) {
                        if (post_had.suh_ptrs != nullptr)      next_suh_e = post_had.suh_ptrs[e];
                        else if (post_had.suh_base != nullptr) next_suh_e = post_had.suh_base + static_cast<size_t>(e) * N;
                        if (next_suh_e != nullptr) load4_f32(next_suh_e + nb * 128, lane, ns0, ns1, ns2, ns3);
                    }
                }
                apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
                if constexpr (POST_HAD) {
                    if (post_had.enabled) {
                        sum.x = __half2float(__float2half_rn(sum.x));
                        sum.y = __half2float(__float2half_rn(sum.y));
                        sum.z = __half2float(__float2half_rn(sum.z));
                        sum.w = __half2float(__float2half_rn(sum.w));
                        if (next_suh_e != nullptr) {
                            sum.x *= ns0; sum.y *= ns1; sum.z *= ns2; sum.w *= ns3;
                        }
                        had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                    }
                }
                const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
                store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
            }
#endif
        } else if (warp < cur_m) {
            if constexpr (SPLIT_K) {
                float* dst = partials + ((static_cast<size_t>(p_slot) * n_chunks + nb) * SK + sk) * 128ULL;
                if constexpr (FUSED_SK) {
                    exl3_st_global_cg_f4(dst + lane * 4, sum);
                } else {
                    reinterpret_cast<float4*>(dst)[lane] = sum;
                }
            } else {
                const half* const svh_e = get_expert_svh(weights, e, N);
                float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
                if (svh_e != nullptr) load4_f32(svh_e + nb * 128, lane, sv0, sv1, sv2, sv3);
                had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                if (svh_e != nullptr) {
                    sum.x *= sv0; sum.y *= sv1; sum.z *= sv2; sum.w *= sv3;
                }
                const half* next_suh_e = nullptr;
                float ns0 = 1.0f, ns1 = 1.0f, ns2 = 1.0f, ns3 = 1.0f;
                if constexpr (POST_HAD) {
                    if (post_had.enabled) {
                        if (post_had.suh_ptrs != nullptr)      next_suh_e = post_had.suh_ptrs[e];
                        else if (post_had.suh_base != nullptr) next_suh_e = post_had.suh_base + static_cast<size_t>(e) * N;
                        if (next_suh_e != nullptr) load4_f32(next_suh_e + nb * 128, lane, ns0, ns1, ns2, ns3);
                    }
                }
                apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
                if constexpr (POST_HAD) {
                    if (post_had.enabled) {
                        sum.x = __half2float(__float2half_rn(sum.x));
                        sum.y = __half2float(__float2half_rn(sum.y));
                        sum.z = __half2float(__float2half_rn(sum.z));
                        sum.w = __half2float(__float2half_rn(sum.w));
                        if (next_suh_e != nullptr) {
                            sum.x *= ns0; sum.y *= ns1; sum.z *= ns2; sum.w *= ns3;
                        }
                        had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                    }
                }
                const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
                store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
            }
        }
    }

    if constexpr (SPLIT_K && FUSED_SK) {
        __syncthreads();
        __shared__ int s_is_last;
        if (tid == 0) {
            const int ctr_idx = u * n_chunks + nb;
            uint32_t* done_ptr = exl3_moe_fsk_counter_ptr(partials, ctr_idx);
            const uint32_t done = exl3_atomic_add_acq_rel_gpu(done_ptr, 1u) + 1u;
            const int last = (done == static_cast<uint32_t>(SK)) ? 1 : 0;
            if (last) exl3_st_release_gpu_u32(done_ptr, 0u);
            s_is_last = last;
        }
        __syncthreads();
        if (s_is_last) {
            const half* const svh_e_last = get_expert_svh(weights, e, N);
            float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
            if (svh_e_last != nullptr) load4_f32(svh_e_last + nb * 128, lane, sv0, sv1, sv2, sv3);
            for (int p = off0 + warp; p < off1; p += 8) {
                const float* src = partials + ((static_cast<size_t>(p) * n_chunks + nb) * SK) * 128ULL;
                float4 rsum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int s = 0; s < SK; ++s) {
                    const float4 v = exl3_ld_global_cg_f4(src + (s * 32 + lane) * 4);
                    rsum.x += v.x; rsum.y += v.y; rsum.z += v.z; rsum.w += v.w;
                }
                had_128_warp_f32(rsum.x, rsum.y, rsum.z, rsum.w, lane, kHad128Scale);
                if (svh_e_last != nullptr) {
                    rsum.x *= sv0; rsum.y *= sv1; rsum.z *= sv2; rsum.w *= sv3;
                }
                apply_epilogue4_f32(rsum.x, rsum.y, rsum.z, rsum.w, epilogue, epilogue_param, inv_epilogue_param);
                if constexpr (POST_HAD) {
                    apply_moe_post_had4_f32(rsum.x, rsum.y, rsum.z, rsum.w, post_had, e, N, nb, lane);
                }
                const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p] : p;
                store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, rsum.x, rsum.y, rsum.z, rsum.w);
            }
        }
        pdl_trigger();
    }
}

template <int BITS_X2, int GR, bool SPLIT_K, bool POST_HAD, typename InT, typename OutT>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_moe_csr_coop_kernel(
    const InT* __restrict__ X,
    Exl3ExpertWeights       weights,
    Exl3MoeCsrDesc          csr,
    OutT*      __restrict__ Y,
    float*     __restrict__ partials,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    const Exl3PostHadDesc post_had,
    const bool         l2_evict_first = false
) {
    exl3_mul1_moe_csr_coop_body<BITS_X2, GR, false, SPLIT_K, POST_HAD, InT, OutT, false>(
        X, weights, csr, Y, partials, K, N, SK, epilogue, epilogue_param, inv_epilogue_param, post_had, l2_evict_first);
}

template <int BITS_X2, int GR, bool POST_HAD, typename InT, typename OutT>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_moe_csr_coop_fsk_kernel(
    const InT* __restrict__ X,
    Exl3ExpertWeights       weights,
    Exl3MoeCsrDesc          csr,
    OutT*      __restrict__ Y,
    float*     __restrict__ partials,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    const Exl3PostHadDesc post_had,
    const bool         l2_evict_first = false
) {
    exl3_mul1_moe_csr_coop_body<BITS_X2, GR, false, true, POST_HAD, InT, OutT, true>(
        X, weights, csr, Y, partials, K, N, SK, epilogue, epilogue_param, inv_epilogue_param, post_had, l2_evict_first);
}

template <int BITS_X2, int GR, bool POST_HAD, typename InT, typename OutT>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_moe_csr_coop_cluster_kernel(
    const InT* __restrict__ X,
    Exl3ExpertWeights       weights,
    Exl3MoeCsrDesc          csr,
    OutT*      __restrict__ Y,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    const Exl3PostHadDesc post_had,
    const bool         l2_evict_first = false
) {
    exl3_mul1_moe_csr_coop_body<BITS_X2, GR, true, false, POST_HAD, InT, OutT, false>(
        X, weights, csr, Y, nullptr, K, N, SK, epilogue, epilogue_param, inv_epilogue_param, post_had, l2_evict_first);
}

// Wave N2 Pre-rotated Tall-Tile MoE CSR GEMM body (`X_had[total_slots, K]` already rotated in CSR slot order).
// Barrier-free WN=2 x WK=4 x WNT=4 streaming trellis core (ZERO cross-warp barriers in K-loop!):
//   - ROWS=8 (`mma_r8`, ~76 regs -> 3 CTAs/SM) for B=16 verify (eliminates redundant WHTs + cuts MMA ops 2x!)
//   - ROWS=16 (`MT=1`) for T=256..512 prefill; ROWS=32 (`MT=2`) for T=1024+ prefill (halves trellis reads!)
//   - Horizontal `m_splits` parallelism (`grid.x = n_chunks * m_splits`) splits hot-expert stragglers on narrow-N W2
//   - Templated `POST_HAD` guarantees ZERO register/SASS overhead when `next_suh_weights == nullptr`!
template <int BITS_X2, int ROWS, bool IS_CLUSTER, bool SPLIT_K, bool POST_HAD, typename OutT, bool FUSED_SK = false>
__device__ __forceinline__ void exl3_mul1_moe_csr_prerot_body(
    const half* __restrict__ X_had, // [total_slots, K] FP16 in CSR slot order
    Exl3ExpertWeights        weights,
    Exl3MoeCsrDesc           csr,
    OutT*       __restrict__ Y,
    float*      __restrict__ partials,
    const int          K,
    const int          N,
    const int          SK,
    const int          m_splits,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    const Exl3PostHadDesc post_had,
    const bool         l2_evict_first = false
) {
    static_assert(ROWS == 8 || ROWS == 16 || ROWS == 32, "prerot MoE supports ROWS in {8, 16, 32}");
    static_assert(!(IS_CLUSTER && SPLIT_K), "IS_CLUSTER cannot combine with HBM SPLIT_K");

    pdl_wait();

    const int u = blockIdx.y;
    if (u >= *csr.d_u_active) {
        pdl_trigger();
        return;
    }

    const int off0 = csr.tok_offsets[u];
    const int off1 = csr.tok_offsets[u + 1];
    const int m_u  = off1 - off0;
    if (m_u <= 0) {
        pdl_trigger();
        return;
    }

    const int ms_eff = (IS_CLUSTER || SPLIT_K) ? 1 : m_splits;
    const int nb     = IS_CLUSTER ? (blockIdx.x / SK)
                                  : (SPLIT_K ? blockIdx.x : ((ms_eff == 1) ? blockIdx.x : (blockIdx.x / ms_eff)));
    const int mz     = (IS_CLUSTER || SPLIT_K || ms_eff == 1) ? 0 : (blockIdx.x - nb * ms_eff);
    const int sk     = IS_CLUSTER ? (blockIdx.x % SK) : (SPLIT_K ? blockIdx.z : 0);
    const int sk_eff = (IS_CLUSTER || SPLIT_K) ? SK : 1;

    const int m_off0 = mz * ROWS;
    if (m_off0 >= m_u) {
        pdl_trigger();
        return;
    }
    const int m_step = ms_eff * ROWS;
    const int32_t* const out_row_ids_ptr = csr.out_row_ids;

    constexpr int WK       = 4;
    constexpr int WNT      = 4;
    constexpr int MT       = (ROWS == 32) ? 2 : 1;
    constexpr int kTileU32 = 4 * BITS_X2;
    constexpr int kTileU16 = 8 * BITS_X2;
    constexpr int kWarpU4  = WNT * BITS_X2;
    constexpr int STAGES   = (BITS_X2 <= 8) ? 4 : 3;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wn   = warp & 1;
    const int wk   = warp >> 1;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int e        = csr.active_exp[u];
    const int n_tiles  = N >> 4;
    const int k_slices = K >> 4;
    const int n_chunks = N >> 7;
    const size_t default_stride_u16 = static_cast<size_t>(k_slices) * n_tiles * kTileU16;
    const uint16_t* const trellis_e = get_expert_trellis(weights, e, default_stride_u16);
    const half*     const svh_e     = SPLIT_K ? nullptr : get_expert_svh(weights, e, N);
    const half*           next_suh_e = nullptr;
    if constexpr (!SPLIT_K && POST_HAD) {
        if (post_had.enabled) {
            if (post_had.suh_ptrs != nullptr)      next_suh_e = post_had.suh_ptrs[e];
            else if (post_had.suh_base != nullptr) next_suh_e = post_had.suh_base + static_cast<size_t>(e) * N;
        }
    }

    const int sk_beg = (k_slices * sk) / sk_eff;
    const int sk_end = (k_slices * (sk + 1)) / sk_eff;
    const int sk_len = sk_end - sk_beg;

    const int chunk = (sk_len + WK - 1) / WK;
    const int ks0   = sk_beg + wk * chunk;
    const int myn   = max(0, min(chunk, sk_end - ks0));

    union alignas(16) ShMem {
        uint4 stage[8][STAGES][kWarpU4];
        float red[WK][8][132];
    };
    __shared__ ShMem sh;

    const DqLaneMeta<BITS_X2> dq_meta(lane);
    const int slice_stride_u4 = n_tiles * BITS_X2;
    const uint4* g_base_u4 = reinterpret_cast<const uint4*>(
        trellis_e + (static_cast<size_t>(ks0) * n_tiles + nb * 8 + wn * WNT) * kTileU16
    );
    const uint64_t trellis_l2_pol = l2_evict_first ? optc::kernels::optc_l2_evict_first_policy() : 0ULL;
    const uint32_t* A_h2 = reinterpret_cast<const uint32_t*>(X_had);
    const int a_row_stride_h2 = K >> 1;

    for (int m_off = m_off0; m_off < m_u; m_off += m_step) {
        if constexpr (!IS_CLUSTER) {
            if (m_off > m_off0) __syncthreads();
        }
        const int cur_m = min(ROWS, m_u - m_off);
        const bool do_mt1 = (ROWS == 32) && (cur_m > 16);

        float acc_lo[MT][WNT * 2][2];
        float acc_hi[(ROWS == 8) ? 1 : MT][(ROWS == 8) ? 1 : (WNT * 2)][2];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            #pragma unroll
            for (int f = 0; f < WNT * 2; ++f) {
                acc_lo[mt][f][0] = 0.0f; acc_lo[mt][f][1] = 0.0f;
                if constexpr (ROWS > 8) {
                    acc_hi[mt][f][0] = 0.0f; acc_hi[mt][f][1] = 0.0f;
                }
            }
        }

        const int p_base = off0 + m_off;
        const bool r0_ok = (g < cur_m);
        const uint32_t* A_r0 = r0_ok ? (A_h2 + static_cast<size_t>(p_base + g) * a_row_stride_h2) : nullptr;
        const bool r1_ok = (ROWS > 8) && ((g + 8) < cur_m);
        const uint32_t* A_r1 = (ROWS > 8 && r1_ok) ? (A_h2 + static_cast<size_t>(p_base + g + 8) * a_row_stride_h2) : nullptr;
        const bool r2_ok = (ROWS == 32) && ((g + 16) < cur_m);
        const bool r3_ok = (ROWS == 32) && ((g + 24) < cur_m);
        const uint32_t* A_r2 = (ROWS == 32 && r2_ok) ? (A_h2 + static_cast<size_t>(p_base + g + 16) * a_row_stride_h2) : nullptr;
        const uint32_t* A_r3 = (ROWS == 32 && r3_ok) ? (A_h2 + static_cast<size_t>(p_base + g + 24) * a_row_stride_h2) : nullptr;

        #pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < myn) {
                const uint4* src = g_base_u4 + s * slice_stride_u4;
                uint4* dst = sh.stage[warp][s];
                #pragma unroll
                for (int idx = lane; idx < kWarpU4; idx += 32) {
                    cp_async_cg_16_l2_256b(dst + idx, src + idx);
                }
            }
            cp_async_commit();
        }

        int rd_stage = 0;
        int wr_stage = STAGES - 1;

        for (int i = 0; i < myn; ++i) {
            cp_async_wait<STAGES - 2>();
            __syncwarp();

            const int pf_i = i + (STAGES - 1);
            if (pf_i < myn) {
                const uint4* src = g_base_u4 + pf_i * slice_stride_u4;
                uint4* dst = sh.stage[warp][wr_stage];
                #pragma unroll
                for (int idx = lane; idx < kWarpU4; idx += 32) {
                    cp_async_cg_16_l2_256b(dst + idx, src + idx);
                }
            }
            cp_async_commit();

            const int a_col = (ks0 + i) * 8 + t4;
            const uint32_t a0 = r0_ok ? A_r0[a_col]     : 0u;
            const uint32_t a2 = r0_ok ? A_r0[a_col + 4] : 0u;
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (ROWS > 8) {
                a1 = r1_ok ? A_r1[a_col]     : 0u;
                a3 = r1_ok ? A_r1[a_col + 4] : 0u;
            }

            uint32_t b_a0 = 0u, b_a1 = 0u, b_a2 = 0u, b_a3 = 0u;
            if constexpr (ROWS == 32) {
                if (do_mt1) {
                    b_a0 = r2_ok ? A_r2[a_col]     : 0u;
                    b_a2 = r2_ok ? A_r2[a_col + 4] : 0u;
                    b_a1 = r3_ok ? A_r3[a_col]     : 0u;
                    b_a3 = r3_ok ? A_r3[a_col + 4] : 0u;
                }
            }

            const uint32_t* tile_base = reinterpret_cast<const uint32_t*>(sh.stage[warp][rd_stage]);

            #pragma unroll
            for (int ni = 0; ni < WNT; ++ni) {
                uint32_t b00, b01, b10, b11;
                dq8_mul1<BITS_X2>(tile_base + ni * kTileU32, dq_meta, b00, b01, b10, b11);
                if constexpr (ROWS == 8) {
                    mma_f16_m16n8k16_r8_f32(acc_lo[0][ni * 2 + 0][0], acc_lo[0][ni * 2 + 0][1], a0, a2, b00, b01);
                    mma_f16_m16n8k16_r8_f32(acc_lo[0][ni * 2 + 1][0], acc_lo[0][ni * 2 + 1][1], a0, a2, b10, b11);
                } else {
                    mma_f16_m16n8k16_f32(acc_lo[0][ni * 2 + 0][0], acc_lo[0][ni * 2 + 0][1],
                                         acc_hi[0][ni * 2 + 0][0], acc_hi[0][ni * 2 + 0][1],
                                         a0, a1, a2, a3, b00, b01);
                    mma_f16_m16n8k16_f32(acc_lo[0][ni * 2 + 1][0], acc_lo[0][ni * 2 + 1][1],
                                         acc_hi[0][ni * 2 + 1][0], acc_hi[0][ni * 2 + 1][1],
                                         a0, a1, a2, a3, b10, b11);
                    if constexpr (ROWS == 32) {
                        if (do_mt1) {
                            mma_f16_m16n8k16_f32(acc_lo[1][ni * 2 + 0][0], acc_lo[1][ni * 2 + 0][1],
                                                 acc_hi[1][ni * 2 + 0][0], acc_hi[1][ni * 2 + 0][1],
                                                 b_a0, b_a1, b_a2, b_a3, b00, b01);
                            mma_f16_m16n8k16_f32(acc_lo[1][ni * 2 + 1][0], acc_lo[1][ni * 2 + 1][1],
                                                 acc_hi[1][ni * 2 + 1][0], acc_hi[1][ni * 2 + 1][1],
                                                 b_a0, b_a1, b_a2, b_a3, b10, b11);
                        }
                    }
                }
            }

            rd_stage = (rd_stage + 1 == STAGES) ? 0 : (rd_stage + 1);
            wr_stage = (wr_stage + 1 == STAGES) ? 0 : (wr_stage + 1);
        }

        cp_async_wait<0>();
        if constexpr (!(SPLIT_K && FUSED_SK)) {
            if (m_off + m_step >= m_u) pdl_trigger();
        }
        __syncthreads();

        constexpr int PASSES = ROWS / 8;
        #pragma unroll
        for (int pass = 0; pass < PASSES; ++pass) {
            if constexpr (!IS_CLUSTER) {
                if (pass > 0) __syncthreads();
            }
            const int row_base = pass * 8;
            if (row_base >= cur_m) break;

            const int mt = pass >> 1;
            const int hi = pass & 1;

            if (row_base + g < cur_m) {
                #pragma unroll
                for (int f = 0; f < WNT * 2; ++f) {
                    const int col = wn * 64 + f * 8 + t4 * 2;
                    float v0, v1;
                    if constexpr (ROWS == 8) {
                        v0 = acc_lo[0][f][0];
                        v1 = acc_lo[0][f][1];
                    } else {
                        v0 = (hi == 0) ? acc_lo[mt][f][0] : acc_hi[mt][f][0];
                        v1 = (hi == 0) ? acc_lo[mt][f][1] : acc_hi[mt][f][1];
                    }
                    *reinterpret_cast<float2*>(&sh.red[wk][g][col]) = make_float2(v0, v1);
                }
            }
            __syncthreads();

            const int local_r = row_base + warp;
            float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (local_r < cur_m) {
                #pragma unroll
                for (int k = 0; k < WK; ++k) {
                    const float4 v = reinterpret_cast<const float4*>(sh.red[k][warp])[lane];
                    sum.x += v.x;
                    sum.y += v.y;
                    sum.z += v.z;
                    sum.w += v.w;
                }
            }

            const int p_slot = p_base + local_r;
            if constexpr (IS_CLUSTER) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
                if (local_r < cur_m) {
                    reinterpret_cast<float4*>(sh.red[0][warp])[lane] = sum;
                }
                cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
                cluster.sync();
                if (sk == 0 && local_r < cur_m) {
                    for (int r = 1; r < SK; ++r) {
                        const float* peer_row = cluster.map_shared_rank(sh.red[0][warp], r);
                        const float4 pv = reinterpret_cast<const float4*>(peer_row)[lane];
                        sum.x += pv.x;
                        sum.y += pv.y;
                        sum.z += pv.z;
                        sum.w += pv.w;
                    }
                }
                cluster.sync();
                if (sk == 0 && local_r < cur_m) {
                    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
                    float ns0 = 1.0f, ns1 = 1.0f, ns2 = 1.0f, ns3 = 1.0f;
                    if constexpr (ROWS == 8) {
                        if (svh_e != nullptr) load4_f32(svh_e + nb * 128, lane, sv0, sv1, sv2, sv3);
                        if constexpr (POST_HAD) {
                            if (post_had.enabled && next_suh_e != nullptr) {
                                load4_f32(next_suh_e + nb * 128, lane, ns0, ns1, ns2, ns3);
                            }
                        }
                    }
                    had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                    if (svh_e != nullptr) {
                        if constexpr (ROWS > 8) load4_f32(svh_e + nb * 128, lane, sv0, sv1, sv2, sv3);
                        sum.x *= sv0; sum.y *= sv1; sum.z *= sv2; sum.w *= sv3;
                    }
                    apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
                    if constexpr (POST_HAD) {
                        if (post_had.enabled) {
                            sum.x = __half2float(__float2half_rn(sum.x));
                            sum.y = __half2float(__float2half_rn(sum.y));
                            sum.z = __half2float(__float2half_rn(sum.z));
                            sum.w = __half2float(__float2half_rn(sum.w));
                            if (next_suh_e != nullptr) {
                                if constexpr (ROWS > 8) load4_f32(next_suh_e + nb * 128, lane, ns0, ns1, ns2, ns3);
                                sum.x *= ns0; sum.y *= ns1; sum.z *= ns2; sum.w *= ns3;
                            }
                            had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                        }
                    }
                    const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
                    store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
                }
#endif
            } else if (local_r < cur_m) {
                if constexpr (SPLIT_K) {
                    float* dst = partials + ((static_cast<size_t>(p_slot) * n_chunks + nb) * SK + sk) * 128ULL;
                    if constexpr (FUSED_SK) {
                        exl3_st_global_cg_f4(dst + lane * 4, sum);
                    } else {
                        reinterpret_cast<float4*>(dst)[lane] = sum;
                    }
                } else {
                    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
                    float ns0 = 1.0f, ns1 = 1.0f, ns2 = 1.0f, ns3 = 1.0f;
                    if constexpr (ROWS == 8) {
                        if (svh_e != nullptr) load4_f32(svh_e + nb * 128, lane, sv0, sv1, sv2, sv3);
                        if constexpr (POST_HAD) {
                            if (post_had.enabled && next_suh_e != nullptr) {
                                load4_f32(next_suh_e + nb * 128, lane, ns0, ns1, ns2, ns3);
                            }
                        }
                    }
                    had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                    if (svh_e != nullptr) {
                        if constexpr (ROWS > 8) load4_f32(svh_e + nb * 128, lane, sv0, sv1, sv2, sv3);
                        sum.x *= sv0; sum.y *= sv1; sum.z *= sv2; sum.w *= sv3;
                    }
                    apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
                    if constexpr (POST_HAD) {
                        if (post_had.enabled) {
                            sum.x = __half2float(__float2half_rn(sum.x));
                            sum.y = __half2float(__float2half_rn(sum.y));
                            sum.z = __half2float(__float2half_rn(sum.z));
                            sum.w = __half2float(__float2half_rn(sum.w));
                            if (next_suh_e != nullptr) {
                                if constexpr (ROWS > 8) load4_f32(next_suh_e + nb * 128, lane, ns0, ns1, ns2, ns3);
                                sum.x *= ns0; sum.y *= ns1; sum.z *= ns2; sum.w *= ns3;
                            }
                            had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                        }
                    }
                    const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
                    store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
                }
            }
        }
    }

    if constexpr (SPLIT_K && FUSED_SK) {
        __syncthreads();
        __shared__ int s_is_last;
        if (tid == 0) {
            const int ctr_idx = u * n_chunks + nb;
            uint32_t* done_ptr = exl3_moe_fsk_counter_ptr(partials, ctr_idx);
            const uint32_t done = exl3_atomic_add_acq_rel_gpu(done_ptr, 1u) + 1u;
            const int last = (done == static_cast<uint32_t>(SK)) ? 1 : 0;
            if (last) exl3_st_release_gpu_u32(done_ptr, 0u);
            s_is_last = last;
        }
        __syncthreads();
        if (s_is_last) {
            const half* const svh_e_last = get_expert_svh(weights, e, N);
            float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
            if (svh_e_last != nullptr) load4_f32(svh_e_last + nb * 128, lane, sv0, sv1, sv2, sv3);
            for (int p = off0 + warp; p < off1; p += 8) {
                const float* src = partials + ((static_cast<size_t>(p) * n_chunks + nb) * SK) * 128ULL;
                float4 rsum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int s = 0; s < SK; ++s) {
                    const float4 v = exl3_ld_global_cg_f4(src + (s * 32 + lane) * 4);
                    rsum.x += v.x; rsum.y += v.y; rsum.z += v.z; rsum.w += v.w;
                }
                had_128_warp_f32(rsum.x, rsum.y, rsum.z, rsum.w, lane, kHad128Scale);
                if (svh_e_last != nullptr) {
                    rsum.x *= sv0; rsum.y *= sv1; rsum.z *= sv2; rsum.w *= sv3;
                }
                apply_epilogue4_f32(rsum.x, rsum.y, rsum.z, rsum.w, epilogue, epilogue_param, inv_epilogue_param);
                if constexpr (POST_HAD) {
                    apply_moe_post_had4_f32(rsum.x, rsum.y, rsum.z, rsum.w, post_had, e, N, nb, lane);
                }
                const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p] : p;
                store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, rsum.x, rsum.y, rsum.z, rsum.w);
            }
        }
        pdl_trigger();
    }
}

template <int BITS_X2, int ROWS, bool SPLIT_K, bool POST_HAD, typename OutT>
__global__ __launch_bounds__(256, (ROWS == 8 && BITS_X2 >= 3 && BITS_X2 <= 10) ? 3 : 2)
void exl3_mul1_moe_csr_prerot_kernel(
    const half* __restrict__ X_had,
    Exl3ExpertWeights        weights,
    Exl3MoeCsrDesc           csr,
    OutT*       __restrict__ Y,
    float*      __restrict__ partials,
    const int          K,
    const int          N,
    const int          SK,
    const int          m_splits,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    const Exl3PostHadDesc post_had,
    const bool         l2_evict_first = false
) {
    exl3_mul1_moe_csr_prerot_body<BITS_X2, ROWS, false, SPLIT_K, POST_HAD, OutT, false>(
        X_had, weights, csr, Y, partials, K, N, SK, m_splits, epilogue, epilogue_param, inv_epilogue_param, post_had, l2_evict_first);
}

// PR #64 Lever 3 (`N-4` `OPTC_EXL3_MOE_CSR_FSK`): Single-launch last-CTA FSK on MoE `csr_prerot` (eliminates
// 28 `moe_csr_reduce_had_4warp` launches/r on Nano with exact deterministic `sk=0..SK-1` FP32 sum, `TVD=0`!).
template <int BITS_X2, int ROWS, bool POST_HAD, typename OutT>
__global__ __launch_bounds__(256, (ROWS == 8 && BITS_X2 >= 3 && BITS_X2 <= 10) ? 3 : 2)
void exl3_mul1_moe_csr_prerot_fsk_kernel(
    const half* __restrict__ X_had,
    Exl3ExpertWeights        weights,
    Exl3MoeCsrDesc           csr,
    OutT*       __restrict__ Y,
    float*      __restrict__ partials,
    const int          K,
    const int          N,
    const int          SK,
    const int          m_splits,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    const Exl3PostHadDesc post_had,
    const bool         l2_evict_first = false
) {
    exl3_mul1_moe_csr_prerot_body<BITS_X2, ROWS, false, true, POST_HAD, OutT, true>(
        X_had, weights, csr, Y, partials, K, N, SK, m_splits, epilogue, epilogue_param, inv_epilogue_param, post_had, l2_evict_first);
}

template <int BITS_X2, int ROWS, bool POST_HAD, typename OutT>
__global__ __launch_bounds__(256, (ROWS == 8 && (BITS_X2 == 3 || BITS_X2 == 4 || BITS_X2 == 6 || BITS_X2 == 8 || BITS_X2 == 10)) ? 3 : 2)
void exl3_mul1_moe_csr_prerot_cluster_kernel(
    const half* __restrict__ X_had,
    Exl3ExpertWeights        weights,
    Exl3MoeCsrDesc           csr,
    OutT*       __restrict__ Y,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    const Exl3PostHadDesc post_had,
    const bool         l2_evict_first = false
) {
    exl3_mul1_moe_csr_prerot_body<BITS_X2, ROWS, true, false, POST_HAD, OutT, false>(
        X_had, weights, csr, Y, nullptr, K, N, SK, 1, epilogue, epilogue_param, inv_epilogue_param, post_had, l2_evict_first);
}

// Pass 2 (only when HBM SK > 1): Deterministic Split-K reduce + fused `had_128` + `svh_e` + epilogue + optional post_had.
// Grid: (N / 128, max_active), Block: 32. PDL-safe!
template <typename OutT>
__global__ __launch_bounds__(32)
void exl3_mul1_moe_csr_reduce_had_kernel(
    const float* __restrict__ partials, // [total_slots, N/128, SK, 128]
    Exl3ExpertWeights         weights,
    Exl3MoeCsrDesc            csr,
    OutT*        __restrict__ Y,        // [out_rows, N]
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    const Exl3PostHadDesc post_had
) {
    pdl_wait();
    const int u = blockIdx.y;
    if (u >= *csr.d_u_active) {
        pdl_trigger();
        return;
    }

    const int off0 = csr.tok_offsets[u];
    const int off1 = csr.tok_offsets[u + 1];
    if (off0 >= off1) {
        pdl_trigger();
        return;
    }

    const int nb       = blockIdx.x;
    const int lane     = threadIdx.x & 31;
    const int n_chunks = N >> 7;
    const int e        = csr.active_exp[u];

    const half* svh_e = get_expert_svh(weights, e, N);
    float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
    if (svh_e != nullptr) {
        load4_f32(svh_e + nb * 128, lane, s0, s1, s2, s3);
    }

    for (int p = off0; p < off1; ++p) {
        const float4* src = reinterpret_cast<const float4*>(
            partials + ((static_cast<size_t>(p) * n_chunks + nb) * SK) * 128ULL
        );
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int sk = 0; sk < SK; ++sk) {
            const float4 v = src[sk * 32 + lane];
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
        had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
        if (svh_e != nullptr) {
            sum.x *= s0; sum.y *= s1; sum.z *= s2; sum.w *= s3;
        }
        apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
        apply_moe_post_had4_f32(sum.x, sum.y, sum.z, sum.w, post_had, e, N, nb, lane);
        const int out_row = (csr.out_row_ids != nullptr) ? csr.out_row_ids[p] : p;
        store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
    }
    pdl_trigger();
}

// Wave N6-4: 4-warp (128 thr) MoE Split-K reduce + fused `had_128` + `svh_e` + epilogue + optional post_had.
// Packs 4 `(u, nb)` vectors per CTA (feeds all 4 warp schedulers/SM, 4x fewer CTAs, 0-bit diff vs 1-warp!).
// Grid: ceil((N / 128) * max_active / 4), Block: 128. PDL-safe!
template <typename OutT>
__global__ __launch_bounds__(128)
void exl3_mul1_moe_csr_reduce_had_4warp_kernel(
    const float* __restrict__ partials, // [total_slots, N/128, SK, 128]
    Exl3ExpertWeights         weights,
    Exl3MoeCsrDesc            csr,
    OutT*        __restrict__ Y,        // [out_rows, N]
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    const Exl3PostHadDesc post_had
) {
    pdl_wait();
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int n_chunks = N >> 7;
    const int vec      = blockIdx.x * 4 + warp;
    if (vec >= n_chunks * csr.max_active) {
        pdl_trigger();
        return;
    }

    const int u  = vec / n_chunks;
    const int nb = vec - u * n_chunks;
    if (u >= *csr.d_u_active) {
        pdl_trigger();
        return;
    }

    const int off0 = csr.tok_offsets[u];
    const int off1 = csr.tok_offsets[u + 1];
    if (off0 >= off1) {
        pdl_trigger();
        return;
    }

    const int e = csr.active_exp[u];
    const half* svh_e = get_expert_svh(weights, e, N);
    float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
    if (svh_e != nullptr) {
        load4_f32(svh_e + nb * 128, lane, s0, s1, s2, s3);
    }

    for (int p = off0; p < off1; ++p) {
        const float4* src = reinterpret_cast<const float4*>(
            partials + ((static_cast<size_t>(p) * n_chunks + nb) * SK) * 128ULL
        );
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int sk = 0; sk < SK; ++sk) {
            const float4 v = src[sk * 32 + lane];
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
        had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
        if (svh_e != nullptr) {
            sum.x *= s0; sum.y *= s1; sum.z *= s2; sum.w *= s3;
        }
        apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
        apply_moe_post_had4_f32(sum.x, sum.y, sum.z, sum.w, post_had, e, N, nb, lane);
        const int out_row = (csr.out_row_ids != nullptr) ? csr.out_row_ids[p] : p;
        store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
    }
    pdl_trigger();
}

inline int optc_a6_exl3_hot_rows() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_A6_EXL3_HOT_ROWS");
        if (!v || !*v) return -1; // -1 = A6 auto (ROWS=16 for n_chunks<=24 / narrow-N large-K, ROWS=8 for ultra-wide n_chunks>24)
        const int n = std::atoi(v);
        if (n == 8 || n == 16 || n == 32) return n;
        return -1;
    }();
    return val;
}

inline int optc_a6_exl3_w2_t64_rows() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_A6_EXL3_W2_T64_ROWS");
        if (!v || !*v) return -1;
        const int n = std::atoi(v);
        if (n == 8 || n == 16 || n == 32) return n;
        return -1;
    }();
    return val;
}

inline int optc_a6_exl3_gu_t64_rows() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_A6_EXL3_GU_T64_ROWS");
        if (!v || !*v) return -1;
        const int n = std::atoi(v);
        if (n == 8 || n == 16 || n == 32) return n;
        return -1;
    }();
    return val;
}

inline int optc_a6_exl3_w2_t64_sk() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_A6_EXL3_W2_T64_SK");
        if (!v || !*v) return 2;
        const int n = std::atoi(v);
        if (n >= 1 && n <= 8) return n;
        return 2;
    }();
    return val;
}

inline int optc_a6_exl3_gu_t64_sk() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_A6_EXL3_GU_T64_SK");
        if (!v || !*v) return -1;
        const int n = std::atoi(v);
        if (n >= 1 && n <= 8) return n;
        return -1;
    }();
    return val;
}

inline int optc_a6_exl3_hot_msplits() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_A6_EXL3_HOT_MSPLITS");
        if (!v || !*v) return 1;
        const int n = std::atoi(v);
        if (n == 1 || n == 2 || n == 4) return n;
        return 1;
    }();
    return val;
}

inline DecodeSkPlan choose_moe_sk_plan(
    int K, int N, int max_active, int max_slots, size_t avail_partial_bytes, int cluster_mode
) {
    const int n_chunks  = N >> 7;
    const int k_slices  = K >> 4;
    const int base_ctas = n_chunks * max_active;
    if (k_slices < 32) return {1, false};

    const int max_k_sk = max(1, k_slices / 8);

    // Wave N3 Lever N3-B: Narrow-N, large-K decode/verify Split-K (proven RTX 5090 winner!):
    //   - HBM Split-K SK=2 + PDL (`plan = {2, false}`) beats Cluster SK=2/4 AND SK=1 across ALL B=4 & B=16
    //     cases (exact 1-wave 480-CTA fill at B=4 -> -148..-165 us/28L; zero GPC cluster-sync stalls at B=16
    //     -> -465..-468 us/28L combined with low-reg 3-CTA/SM prerot<8>!).
    //   - Track A A6: extend HBM Split-K to T=32/64 (`max_slots in (256..1024]`) for narrow-N large-K W2
    //     (e.g., Nano W2 K=4096, N=768) so hot Zipfian experts do not stall on 6 serial SK=1 CTAs.
    //   - `moe_w2_verify_sk`: >0 forces Cluster SK (2/4), <=-2 forces HBM SK (-2/-3/-4), 1 forces SK=1.
    if (base_ctas >= 170) {
        if (n_chunks <= 8 && K >= 2048 && max_slots <= 1024) {
            const int req_sk = dispatch_control().moe_w2_verify_sk;
            int want_sk = 1;
            bool allow_cluster = false;
            if (max_slots > 256) {
                if (req_sk > 0) {
                    want_sk = min(req_sk, min(8, max_k_sk));
                    allow_cluster = (cluster_mode > 0 && sm90_features_supported());
                } else if (req_sk <= -2) {
                    want_sk = min(-req_sk, min(8, max_k_sk));
                    allow_cluster = false;
                } else if (K >= 3072 && max_k_sk >= 2) {
                    const int a6_sk = optc_a6_exl3_w2_t64_sk();
                    if (a6_sk >= 2) {
                        want_sk = min(a6_sk, min(8, max_k_sk));
                        allow_cluster = false;
                    }
                }
            } else if (req_sk > 0) {
                want_sk = min(req_sk, min(8, max_k_sk));
                allow_cluster = (cluster_mode > 0 && sm90_features_supported());
            } else if (req_sk <= -2) {
                want_sk = min(-req_sk, min(8, max_k_sk));
                allow_cluster = false;
            } else if (K >= 3072 && max_k_sk >= 2) {
                want_sk = (max_slots <= 64 && max_k_sk >= 4) ? 4 : 2;
                // Verified on RTX 5090 (Wave N5 N5-B): PDL-overlapped HBM Split-K SK=2 beats Cluster-2 by
                // -1.6..-10.5 us/L across ALL B=8 & B=16 (uniform & skewed) high-CTA MoE W2 workloads!
                allow_cluster = false;
            }
            if (want_sk <= 1) return {1, false};
            if (allow_cluster && (want_sk == 2 || want_sk == 4)) {
                return {want_sk, true};
            }
            const size_t bytes_per_sk = static_cast<size_t>(max_slots) * static_cast<size_t>(N) * sizeof(float);
            const int max_mem_sk = (bytes_per_sk > 0) ? static_cast<int>(avail_partial_bytes / bytes_per_sk) : 1;
            if (want_sk > max_mem_sk) want_sk = max_mem_sk;
            if (want_sk < 1) want_sk = 1;
            return {want_sk, false};
        }
        return {1, false};
    }

    int want_sk = 340 / base_ctas;
    if (want_sk < 1) want_sk = 1;
    if (want_sk > 8) want_sk = 8;
    if (want_sk > max_k_sk) want_sk = max_k_sk;

    // Wave F1-A1: Blackwell DSMEM Cluster Split-K (SK in {2, 4}): extended to K >= 2560 (Flash-Next H=2560
    // AND Nano H=3072/W2 K=4096!) eliminating 2-launch HBM partials + moe_csr_reduce_had at T=1!
    if (cluster_mode > 0 && sm90_features_supported() && K >= 2560) {
        if (want_sk >= 3 && max_k_sk >= 4) return {4, true};
        if (want_sk >= 2 && max_k_sk >= 2) return {2, true};
    }

    const size_t bytes_per_sk = static_cast<size_t>(max_slots) * static_cast<size_t>(N) * sizeof(float);
    const int max_mem_sk = (bytes_per_sk > 0) ? static_cast<int>(avail_partial_bytes / bytes_per_sk) : 1;
    if (want_sk > max_mem_sk) want_sk = max_mem_sk;
    if (want_sk < 1) want_sk = 1;
    return {want_sk, false};
}

// ============================================================================
// Wave N3 Lever N3-C: High-Throughput MoE Prefill BM=64 In-SMEM Cooperative Dequant
//   + Block-64 INT8-TC (`838 TOP/s`, 0 B global W scratch) & Exact FP16-TC (`<1e-3`)
//   + LPT GPU Tile Worklist (heavy experts first -> eliminates Zipfian stragglers!)
// ============================================================================

struct MoeTileWork {
    int32_t u;
    int32_t m_off;
    int32_t row_off; // compact row offset inside current dual-window (0..max_win_rows-1)
};

// 1-CTA LPT tile-worklist builder (heavy experts n_tiles >= 2 emitted first, light n_tiles == 1 second).
// 100% deterministic, CUDA-Graph safe, supports arbitrary U (fast single-pass for U <= 512) & 64E windowing!
// Optionally zeroes `out_row_amax[0..total_slots-1]` in parallel (ZERO extra launch!) AND partitions tiles into
// compact-row windows (`d_win_bounds[0..max_wins]`) so 20,480 slots fit in just 2 L2-hot dual windows inside 64 MiB!
template <int BM>
__global__ __launch_bounds__(512)
void build_moe_tile_worklist_kernel(
    Exl3MoeCsrDesc csr,
    int32_t*       __restrict__ d_total_tiles,
    MoeTileWork*   __restrict__ work,
    const int max_tiles,
    float*         __restrict__ out_row_amax   = nullptr,
    int32_t*       __restrict__ d_win_bounds   = nullptr,
    int32_t*       __restrict__ d_win_p_bounds = nullptr,
    const int max_win_rows = 0,
    const int max_wins     = 0
) {
    pdl_wait();
    const int U = *csr.d_u_active;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (U <= 0) {
        if (tid == 0) {
            *d_total_tiles = 0;
            if (d_win_bounds != nullptr) {
                for (int w = 0; w <= max_wins; ++w) {
                    d_win_bounds[w] = 0;
                    if (d_win_p_bounds != nullptr) d_win_p_bounds[w] = 0;
                }
            }
        }
        pdl_trigger();
        return;
    }

    if (out_row_amax != nullptr) {
        const int n_slots = csr.tok_offsets[U] - csr.tok_offsets[0];
        for (int i = tid; i < n_slots; i += 512) {
            out_row_amax[i] = 0.0f;
        }
    }

    __shared__ int s_warp_h[16];
    __shared__ int s_warp_l[16];
    __shared__ int s_tot_h;
    __shared__ MoeTileWork s_tmp[1024];

    if (d_win_bounds != nullptr && d_win_p_bounds != nullptr && max_win_rows > 0 && max_wins > 0) {
        // Wave F2-A3: Contiguous-p tile-boundary window partitioning (1-2 balanced L2-hot windows @ 64 MiB!).
        // Every window w owns a contiguous CSR slot range [p_beg, p_end) -> ZERO wasted CTAs in input_had_i8_dual_win,
        // and LPT-orders (nt>=2 before nt==1) INSIDE each window while preserving exact `row_off = (off0+m_off) - p_beg`!
        if (tid == 0) {
            const int p_start = csr.tok_offsets[0];
            const int p_end   = csr.tok_offsets[U];
            int pos = 0;
            int w = 0;
            int acc_rows = 0;
            int cur_p_beg = p_start;
            d_win_bounds[0]   = 0;
            d_win_p_bounds[0] = p_start;
            for (int u = 0; u < U; ++u) {
                const int off0 = csr.tok_offsets[u];
                const int m_u  = csr.tok_offsets[u + 1] - off0;
                for (int m_off = 0; m_off < m_u && pos < max_tiles; m_off += BM) {
                    const int cm = min(BM, m_u - m_off);
                    if (acc_rows + cm > max_win_rows && w + 1 < max_wins) {
                        ++w;
                        cur_p_beg = off0 + m_off;
                        d_win_bounds[w]   = pos;
                        d_win_p_bounds[w] = cur_p_beg;
                        acc_rows = 0;
                    }
                    work[pos++] = {u, m_off, (off0 + m_off) - cur_p_beg};
                    acc_rows += cm;
                }
            }
            *d_total_tiles = pos;
            for (int k = w + 1; k <= max_wins; ++k) {
                d_win_bounds[k]   = pos;
                d_win_p_bounds[k] = p_end;
            }
            // In-window LPT sort (heavy multi-tile experts first -> cuts wave-tail stalls!)
            for (int k = 0; k <= w; ++k) {
                const int tb = d_win_bounds[k];
                const int te = d_win_bounds[k + 1];
                const int len = te - tb;
                if (len <= 1 || len > 1024) continue;
                int hp = 0;
                for (int t = tb; t < te; ++t) {
                    const int tu = work[t].u;
                    if (csr.tok_offsets[tu + 1] - csr.tok_offsets[tu] > BM) s_tmp[hp++] = work[t];
                }
                int lp = hp;
                for (int t = tb; t < te; ++t) {
                    const int tu = work[t].u;
                    if (csr.tok_offsets[tu + 1] - csr.tok_offsets[tu] <= BM) s_tmp[lp++] = work[t];
                }
                for (int i = 0; i < len; ++i) work[tb + i] = s_tmp[i];
            }
        }
        pdl_trigger();
        return;
    }

    if (U <= 512) {
        int n_tiles = 0;
        if (tid < U) {
            const int m_u = csr.tok_offsets[tid + 1] - csr.tok_offsets[tid];
            if (m_u > 0) n_tiles = (m_u + BM - 1) / BM;
        }
        const int h_val = (n_tiles >= 2) ? n_tiles : 0;
        const int l_val = (n_tiles == 1) ? 1 : 0;

        int h_inc = h_val, l_inc = l_val;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int nh = __shfl_up_sync(0xffffffffu, h_inc, off);
            const int nl = __shfl_up_sync(0xffffffffu, l_inc, off);
            if (lane >= off) { h_inc += nh; l_inc += nl; }
        }
        if (lane == 31) {
            s_warp_h[warp] = h_inc;
            s_warp_l[warp] = l_inc;
        }
        __syncthreads();

        if (warp == 0) {
            int wh = (lane < 16) ? s_warp_h[lane] : 0;
            int wl = (lane < 16) ? s_warp_l[lane] : 0;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const int nwh = __shfl_up_sync(0xffffffffu, wh, off);
                const int nwl = __shfl_up_sync(0xffffffffu, wl, off);
                if (lane >= off) { wh += nwh; wl += nwl; }
            }
            const int wh_up = __shfl_up_sync(0xffffffffu, wh, 1);
            const int wl_up = __shfl_up_sync(0xffffffffu, wl, 1);
            const int wh_exc = (lane == 0) ? 0 : wh_up;
            const int wl_exc = (lane == 0) ? 0 : wl_up;
            if (lane < 16) {
                s_warp_h[lane] = wh_exc;
                s_warp_l[lane] = wl_exc;
            }
            if (lane == 15) {
                s_tot_h = wh;
                const int tot = wh + wl;
                *d_total_tiles = (tot < max_tiles) ? tot : max_tiles;
            }
        }
        __syncthreads();

        const int h_off = s_warp_h[warp] + (h_inc - h_val);
        const int l_off = s_tot_h + s_warp_l[warp] + (l_inc - l_val);
        if (n_tiles >= 2) {
            for (int t = 0; t < n_tiles; ++t) {
                const int idx = h_off + t;
                if (idx < max_tiles) work[idx] = {tid, t * BM, 0};
            }
        } else if (n_tiles == 1) {
            if (l_off < max_tiles) work[l_off] = {tid, 0, 0};
        }
    } else {
        // Generic fallback for U > 512 (arbitrary E)
        if (tid == 0) {
            int pos = 0;
            for (int u = 0; u < U; ++u) {
                const int m_u = csr.tok_offsets[u + 1] - csr.tok_offsets[u];
                const int nt = (m_u > 0) ? ((m_u + BM - 1) / BM) : 0;
                if (nt >= 2) {
                    for (int t = 0; t < nt && pos < max_tiles; ++t) work[pos++] = {u, t * BM, 0};
                }
            }
            for (int u = 0; u < U; ++u) {
                const int m_u = csr.tok_offsets[u + 1] - csr.tok_offsets[u];
                const int nt = (m_u > 0) ? ((m_u + BM - 1) / BM) : 0;
                if (nt == 1 && pos < max_tiles) work[pos++] = {u, 0, 0};
            }
            *d_total_tiles = pos;
        }
    }
    pdl_trigger();
}

// Warp-uniform 16-half -> 16-int8 (packed uint4) block-64 quantizer (4 threads/row, width-4 butterfly).
__device__ __forceinline__ uint32_t quant4_h2_to_i8_u32(uint32_t w0, uint32_t w1, float inv_sc, bool valid_row) {
    const half2 h01 = *reinterpret_cast<const half2*>(&w0);
    const half2 h23 = *reinterpret_cast<const half2*>(&w1);
    const float v0 = valid_row ? __low2float(h01)  : 0.0f;
    const float v1 = valid_row ? __high2float(h01) : 0.0f;
    const float v2 = valid_row ? __low2float(h23)  : 0.0f;
    const float v3 = valid_row ? __high2float(h23) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_sc)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_sc)));
    const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_sc)));
    const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_sc)));
    const uint32_t p01 = __byte_perm(static_cast<uint32_t>(q0), static_cast<uint32_t>(q1), 0x0040u);
    const uint32_t p23 = __byte_perm(static_cast<uint32_t>(q2), static_cast<uint32_t>(q3), 0x0040u);
    return __byte_perm(p01, p23, 0x5410u);
}

// Wave F1-B1: Flat-slot Zipf-balanced MoE CSR input gather + suh[e] + had_128 + per-row INT8 quantization!
// Launches `grid = ceil(max_slots / 4)` (1 warp per CSR slot, 4 warps/CTA = 128 threads, uniform binary search
// over `tok_offsets[0..U]`) -> ZERO hot-expert stragglers regardless of Zipf skew! 0-bit identical to prior path!
template <typename InT>
__global__ __launch_bounds__(128)
void exl3_moe_csr_input_had_i8_kernel(
    const InT*        __restrict__ X,
    Exl3ExpertWeights              weights,
    Exl3MoeCsrDesc                 csr,
    int8_t*           __restrict__ X_q,
    float*            __restrict__ row_scales,
    const int                      K
) {
    pdl_wait();
    const int U = *csr.d_u_active;
    if (U <= 0) {
        pdl_trigger();
        return;
    }

    const int p_start = csr.tok_offsets[0];
    const int p_end   = csr.tok_offsets[U];
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int local_p = blockIdx.x * 4 + warp;
    const int p       = p_start + local_p;
    if (p >= p_end) {
        pdl_trigger();
        return;
    }

    // Uniform 9-step binary search over L1-cached tok_offsets[0..U] (skips empty experts cleanly!)
    int lo = 0;
    int hi = U;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (csr.tok_offsets[mid + 1] <= p) lo = mid + 1;
        else hi = mid;
    }
    const int u = lo;

    extern __shared__ half s_xh_dyn[];
    half* const sh_w = s_xh_dyn + static_cast<size_t>(warp) * K;
    const uint4* const sh_u4 = reinterpret_cast<const uint4*>(sh_w);

    const int e    = csr.active_exp[u];
    const int n_ch = K >> 7;
    const int k_u4 = K >> 3;
    const half* const suh_e = get_expert_suh(weights, e, K);
    const int tok = (csr.tok_ids != nullptr) ? csr.tok_ids[p] : p;
    const InT* const x_row = X + static_cast<size_t>(tok) * K;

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
    uint2* const dst = reinterpret_cast<uint2*>(X_q + static_cast<size_t>(local_p) * K);
    for (int c = lane; c < k_u4; c += 32) {
        const uint4 raw = sh_u4[c];
        uint2 q2;
        q2.x = quant4_h2_to_i8_u32(raw.x, raw.y, inv_sc, true);
        q2.y = quant4_h2_to_i8_u32(raw.z, raw.w, inv_sc, true);
        dst[c] = q2;
    }
    pdl_trigger();
}

// Per-row INT8 quantizer for pre-rotated FP16 X_had[p, K] -> X_q[local_p, K] + row_scales[local_p] (0 B SMEM, PDL-safe).
static __global__ __launch_bounds__(256)
void exl3_moe_csr_quant_xhad_int8_kernel(
    const half*    __restrict__ X_had,
    Exl3MoeCsrDesc              csr,
    int8_t*        __restrict__ X_q,
    float*         __restrict__ row_scales,
    const int                   K
) {
    pdl_wait();
    const int U = *csr.d_u_active;
    if (U <= 0) {
        pdl_trigger();
        return;
    }
    const int p_start = csr.tok_offsets[0];
    const int p_end   = csr.tok_offsets[U];
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int local_p = blockIdx.x * 8 + warp;
    const int p       = p_start + local_p;
    if (p >= p_end) {
        pdl_trigger();
        return;
    }

    const int k_u4 = K >> 3;
    const uint4* const src = reinterpret_cast<const uint4*>(X_had + static_cast<size_t>(p) * K);
    half2 hmax_v = __float2half2_rn(0.0f);
    for (int c = lane; c < k_u4; c += 32) {
        const uint4 raw = src[c];
        hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&raw.x)));
        hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&raw.y)));
        hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&raw.z)));
        hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&raw.w)));
    }
    float am = fmaxf(__low2float(hmax_v), __high2float(hmax_v));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));

    if (lane == 0) row_scales[local_p] = am * (1.0f / 127.0f);
    const float inv_sc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    uint2* const dst = reinterpret_cast<uint2*>(X_q + static_cast<size_t>(local_p) * K);
    for (int c = lane; c < k_u4; c += 32) {
        const uint4 raw = src[c];
        uint2 q2;
        q2.x = quant4_h2_to_i8_u32(raw.x, raw.y, inv_sc, true);
        q2.y = quant4_h2_to_i8_u32(raw.z, raw.w, inv_sc, true);
        dst[c] = q2;
    }
    pdl_trigger();
}

// 1-pass per-row INT8 quantizer for pre-rotated FP16 X_had when W1 emitted exact `in_row_amax` (halves HBM reads!).
static __global__ __launch_bounds__(256)
void exl3_moe_csr_quant_xhad_int8_1pass_kernel(
    const half*    __restrict__ X_had,
    Exl3MoeCsrDesc              csr,
    const float*   __restrict__ in_row_amax,
    int8_t*        __restrict__ X_q,
    float*         __restrict__ row_scales,
    const int                   K
) {
    pdl_wait();
    const int U = *csr.d_u_active;
    if (U <= 0) {
        pdl_trigger();
        return;
    }
    const int p_start = csr.tok_offsets[0];
    const int p_end   = csr.tok_offsets[U];
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int local_p = blockIdx.x * 8 + warp;
    const int p       = p_start + local_p;
    if (p >= p_end) {
        pdl_trigger();
        return;
    }

    const float am = in_row_amax[local_p];
    if (lane == 0) row_scales[local_p] = am * (1.0f / 127.0f);
    const float inv_sc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    const int k_u4 = K >> 3;
    const uint4* const src = reinterpret_cast<const uint4*>(X_had + static_cast<size_t>(p) * K);
    uint2* const dst = reinterpret_cast<uint2*>(X_q + static_cast<size_t>(local_p) * K);
    for (int c = lane; c < k_u4; c += 32) {
        const uint4 raw = src[c];
        uint2 q2;
        q2.x = quant4_h2_to_i8_u32(raw.x, raw.y, inv_sc, true);
        q2.y = quant4_h2_to_i8_u32(raw.z, raw.w, inv_sc, true);
        dst[c] = q2;
    }
    pdl_trigger();
}

// L2-hot tile-windowed quantizer for W2 PREQUANT_A=true inside 24 MiB workspace (0 B extra VRAM!).
// Quantizes tiles [tile_beg .. tile_beg + win_tiles) into compact `X_q_win[win_tiles * 64, K]` (16-20 MiB <= L2!).
// Uses 1-pass streaming when `in_row_amax != nullptr`, or 2-pass amax+quant when `nullptr`.
static __global__ __launch_bounds__(256)
void exl3_moe_csr_quant_tile_win_kernel(
    const half*        __restrict__ X_had,
    Exl3MoeCsrDesc                  csr,
    const int32_t*     __restrict__ d_total_tiles,
    const MoeTileWork* __restrict__ work,
    const float*       __restrict__ in_row_amax,
    int8_t*            __restrict__ X_q_win,
    float*             __restrict__ row_scales,
    const int                       tile_beg,
    const int                       K
) {
    pdl_wait();
    const int local_t = blockIdx.x >> 3; // 8 CTAs per BM=64 tile (8 rows/CTA)
    const int t_idx   = tile_beg + local_t;
    if (t_idx >= *d_total_tiles) {
        pdl_trigger();
        return;
    }
    const MoeTileWork tw = work[t_idx];
    const int p_start = csr.tok_offsets[0];
    const int off0    = csr.tok_offsets[tw.u];
    const int off1    = csr.tok_offsets[tw.u + 1];
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int r       = (blockIdx.x & 7) * 8 + warp;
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
    const int dst_row = local_t * 64 + r;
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

// Per-row scale-only prepass for pre-rotated FP16 X_had when X_q exceeds workspace (only 160 KiB @ T=2048!).
// Unlocks pure int32_t acc (0 I2F/fmaf, 2 CTAs/SM) inside i8tc_bm64<PREQUANT_A=false> in 24 MiB workspace!
static __global__ __launch_bounds__(256)
void exl3_moe_csr_row_scale_kernel(
    const half*    __restrict__ X_had,
    Exl3MoeCsrDesc              csr,
    float*         __restrict__ row_scales,
    float*         __restrict__ inv_scales,
    const int                   K
) {
    pdl_wait();
    const int U = *csr.d_u_active;
    if (U <= 0) {
        pdl_trigger();
        return;
    }
    const int p_start = csr.tok_offsets[0];
    const int p_end   = csr.tok_offsets[U];
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int local_p = blockIdx.x * 8 + warp;
    const int p       = p_start + local_p;
    if (p >= p_end) {
        pdl_trigger();
        return;
    }

    const int k_u4 = K >> 3;
    const uint4* const src = reinterpret_cast<const uint4*>(X_had + static_cast<size_t>(p) * K);
    half2 hmax_v = __float2half2_rn(0.0f);
    for (int c = lane; c < k_u4; c += 32) {
        const uint4 raw = src[c];
        hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&raw.x)));
        hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&raw.y)));
        hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&raw.z)));
        hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&raw.w)));
    }
    float am = fmaxf(__low2float(hmax_v), __high2float(hmax_v));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));

    if (lane == 0) {
        row_scales[local_p] = am * (1.0f / 127.0f);
        inv_scales[local_p] = (am > 0.0f) ? (127.0f / am) : 0.0f;
    }
    pdl_trigger();
}

// Wave N5 Optimized 2-CTA/SM In-SMEM Cooperative EXL3-Dequant -> Pure INT8-TC (`542 TFLOPS`) MoE Prefill!
//   - BM=64, BN=128, BK=64, 256 threads (2x4 warps, MT=2, NT=4), pure int32_t acc[2][4][4] (32 regs ONLY!)
//   - Low-reg K-loop (<=96 regs, 0 B spills, 32-38 KB SMEM): single-buffered af[4], XOR SMEM rd, #pragma unroll 1
//     on dequant_b, single-tile worklist dispatch (zero outer loop live state), relieving Branch-A SM contention!
//   - PREQUANT_A=true: supports both full `X_q` (`tile_beg < 0`) and L2-hot tile-windowed `X_q_win` (`tile_beg >= 0`)!
//   - PREQUANT_A=false: supports both precomputed `row_scales/inv_scales` AND direct `in_row_amax` (skips row_scale!)
//   - Optional deterministic `out_row_amax` emission via non-negative float `atomicMax` (0-bit exact with row_scale!)
template <int BITS_X2, bool PREQUANT_A, bool POST_HAD, typename OutT, bool FUSE_SWIGLU = false>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_moe_csr_i8tc_bm64_kernel(
    const int8_t*      __restrict__ X_q,        // [slots or win_tiles*64, K] int8 (when PREQUANT_A)
    const half*        __restrict__ X_had,      // [slots, K] fp16 (when !PREQUANT_A)
    const float*       __restrict__ row_scales, // [slots] (may be nullptr when !PREQUANT_A && in_row_amax != nullptr)
    const float*       __restrict__ inv_scales, // [slots] (when !PREQUANT_A && in_row_amax == nullptr)
    Exl3ExpertWeights               weights,
    Exl3MoeCsrDesc                  csr,
    const int32_t*     __restrict__ d_total_tiles,
    const MoeTileWork* __restrict__ work,
    OutT*              __restrict__ Y,
    const int          K,
    const int          N,
    const int          tile_beg,                // <0: unwindowed X_q[local_p]; >=0: windowed X_q[(t_idx-tile_beg)*64+r]
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param,
    const Exl3PostHadDesc post_had,
    float*             __restrict__ out_row_amax,
    const float*       __restrict__ in_row_amax,
    const bool                      l2_evict_first = false
) {
    static_assert(BITS_X2 <= 10, "i8tc_bm64 is gated to bits_x2 <= 10 (<= 5.0 bpw)");
    constexpr int BM = 64, BN = 128, BK = 64;
    constexpr int WM = 32, WN = 32;
    constexpr int MT = 2, NT = 4;
    constexpr int EP_STRIDE = 132;
    constexpr int kTileU16  = 8 * BITS_X2;
    constexpr int kTileU32  = 4 * BITS_X2;
    constexpr int kWarpU4   = 4 * BITS_X2; // 4 consecutive n-tiles per warp

    pdl_wait();

    const int local_t = blockIdx.y;
    const int t_beg_eff = (tile_beg == -2) ? d_total_tiles[0] : ((tile_beg >= 0) ? tile_beg : 0);
    const int t_end_eff = (tile_beg == -2) ? d_total_tiles[1] : d_total_tiles[0];
    const int t_idx     = t_beg_eff + local_t;
    if (t_idx >= t_end_eff) {
        pdl_trigger();
        return;
    }
    const MoeTileWork tw = work[t_idx];
    const int nb    = blockIdx.x;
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

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp >> 2; // 0..1
    const int wn     = warp & 3;  // 0..3
    const int k_sl   = warp & 3;  // 0..3 (16-elem k-slice for cooperative B dequant)
    const int n_half = warp >> 2; // 0..1 (4 n-tiles for cooperative B dequant)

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
            uint4  packed[2][8][kWarpU4]; // 4,096..10,240 B (32.0 KB exact @ 2.0bpw -> 2 CTAs/SM!)
        } k;
        int32_t ep[32][EP_STRIDE];        // 16,896 B (2 passes of 32 rows)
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

    const int col0   = lane >> 2;
    const int u16_0  = lane & 3;
    const int u16_1  = u16_0 + 4;
    const int b_sw   = k_sl ^ ((col0 >> 1) & 3);

    const int cur_m        = min(BM, m_u - m_off);
    const int p_base       = off0 + m_off;
    const int local_p_base = p_base - p_start;
    const bool valid_a     = (a_row < cur_m);

    const int aq_row_idx = (tile_beg == -2) ? (tw.row_off + a_row)
                                            : ((tile_beg >= 0) ? (local_t * BM + a_row) : (local_p_base + a_row));
    const int8_t* const gAq_row = (PREQUANT_A && valid_a)
        ? (X_q + static_cast<size_t>(aq_row_idx) * K + a_grp * 16)
        : nullptr;
    const half* const gAh_row = (!PREQUANT_A && valid_a)
        ? (X_had + static_cast<size_t>(p_base + a_row) * K + a_grp * 16)
        : nullptr;
    float my_inv_sc = 0.0f;
    if constexpr (!PREQUANT_A) {
        if (valid_a) {
            if (in_row_amax != nullptr) {
                const float am = in_row_amax[local_p_base + a_row];
                my_inv_sc = (am > 0.0f) ? (127.0f / am) : 0.0f;
            } else {
                my_inv_sc = inv_scales[local_p_base + a_row];
            }
        }
    }

    const uint64_t trellis_l2_pol = l2_evict_first ? optc::kernels::optc_l2_evict_first_policy() : 0ULL;

    auto issue_stage = [&](int st_a, int st_b, int kt_idx) {
        if (kt_idx < KT) {
            if constexpr (PREQUANT_A) {
                cp_async_cg_16_u32(sA_wr0 + static_cast<uint32_t>(st_a * (BM * BK)), gAq_row + kt_idx * BK, valid_a);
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

    auto quant_store_a = [&](int st3, uint4 raw0, uint4 raw1) {
        const uint4 q4 = valid_a
            ? make_uint4(
                quant4_h2_to_i8_u32(raw0.x, raw0.y, my_inv_sc, true),
                quant4_h2_to_i8_u32(raw0.z, raw0.w, my_inv_sc, true),
                quant4_h2_to_i8_u32(raw1.x, raw1.y, my_inv_sc, true),
                quant4_h2_to_i8_u32(raw1.z, raw1.w, my_inv_sc, true))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sh.k.A[st3] + a_row * BK + a_sw * 16) = q4;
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
            // Wave F2-A3: direct STS.16 eliminates 4x SHFL.DOWN + 4x PRMT + BRA.DIV + half-warp predication per tile!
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

    // Prologue: issue stage 0 & 1 async copies, prepare A[0] (if !PREQUANT_A), dequant B[0]
    issue_stage(0, 0, 0);
    issue_stage(1, 1, 1);
    if constexpr (!PREQUANT_A) {
        const uint4 r0 = valid_a ? reinterpret_cast<const uint4*>(gAh_row)[0] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 r1 = valid_a ? reinterpret_cast<const uint4*>(gAh_row)[1] : make_uint4(0u, 0u, 0u, 0u);
        quant_store_a(0, r0, r1);
    }
    cp_async_wait<1>();
    __syncwarp();
    dequant_b(0);
    __syncthreads();

    const bool warp_has_m0 = (wm * WM < cur_m);
    const bool warp_has_m1 = (wm * WM + 16 < cur_m);

    int st3_cur = 0;
    int st3_nxt = 1;
    int st3_wr  = 2;

    for (int kt = 0; kt < KT; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const uint32_t st_a_off = static_cast<uint32_t>(st3_cur * (BM * BK));
        const uint32_t st_b_off = static_cast<uint32_t>(cur * (BN * BK));

        // 1. Issue kt+2 cp.async BEFORE MMA: packed[cur] is ALREADY dead after previous __syncthreads()!
        if (kt + 1 < KT) {
            issue_stage(st3_wr, cur, kt + 2);
        }

        // 2. If !PREQUANT_A, start global X_had loads for kt+1 BEFORE MMA to hide latency!
        uint4 nxt_r0 = make_uint4(0u, 0u, 0u, 0u), nxt_r1 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (!PREQUANT_A) {
            if (kt + 1 < KT && valid_a) {
                const uint4* g_nxt = reinterpret_cast<const uint4*>(gAh_row + (kt + 1) * BK);
                nxt_r0 = g_nxt[0];
                nxt_r1 = g_nxt[1];
            }
        }

        // 3. Pure INT8-TC MMA interleaved with kt+1 B-dequant when PREQUANT_A=true!
        if constexpr (PREQUANT_A) {
            if (kt + 1 < KT) {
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
                for (int j = 0; j < NT; ++j)
                    mma_s8_m16n8k32_s32(acc[0][j], af, bf[j]);
                if (warp_has_m1) {
                    ldmatrix_x4_u32(af, sA_rd0 + 16u * BK + st_a_off);
                    #pragma unroll
                    for (int j = 0; j < NT; ++j)
                        mma_s8_m16n8k32_s32(acc[1][j], af, bf[j]);
                }

                if (kt + 1 < KT) dequant_b_range(nxt, 0, 2);

                load_b(sB_rd0 ^ 32u);
                ldmatrix_x4_u32(af, (sA_rd0 ^ 32u) + st_a_off);
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                    mma_s8_m16n8k32_s32(acc[0][j], af, bf[j]);
                if (warp_has_m1) {
                    ldmatrix_x4_u32(af, (sA_rd0 ^ 32u) + 16u * BK + st_a_off);
                    #pragma unroll
                    for (int j = 0; j < NT; ++j)
                        mma_s8_m16n8k32_s32(acc[1][j], af, bf[j]);
                }

                if (kt + 1 < KT) dequant_b_range(nxt, 2, 4);
            } else if (kt + 1 < KT) {
                dequant_b(nxt);
            }
            if (kt + 1 < KT) {
                __syncthreads();
                const int old_cur = st3_cur;
                st3_cur = st3_nxt;
                st3_nxt = st3_wr;
                st3_wr  = old_cur;
            }
        } else {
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
                for (int j = 0; j < NT; ++j)
                    mma_s8_m16n8k32_s32(acc[0][j], af, bf[j]);
                if (warp_has_m1) {
                    ldmatrix_x4_u32(af, sA_rd0 + 16u * BK + st_a_off);
                    #pragma unroll
                    for (int j = 0; j < NT; ++j)
                        mma_s8_m16n8k32_s32(acc[1][j], af, bf[j]);
                }

                load_b(sB_rd0 ^ 32u);
                ldmatrix_x4_u32(af, (sA_rd0 ^ 32u) + st_a_off);
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                    mma_s8_m16n8k32_s32(acc[0][j], af, bf[j]);
                if (warp_has_m1) {
                    ldmatrix_x4_u32(af, (sA_rd0 ^ 32u) + 16u * BK + st_a_off);
                    #pragma unroll
                    for (int j = 0; j < NT; ++j)
                        mma_s8_m16n8k32_s32(acc[1][j], af, bf[j]);
                }
            }

            if (kt + 1 < KT) {
                quant_store_a(st3_nxt, nxt_r0, nxt_r1);
                cp_async_wait<1>();
                __syncwarp();
                dequant_b(nxt);
                __syncthreads();
                const int old_cur = st3_cur;
                st3_cur = st3_nxt;
                st3_nxt = st3_wr;
                st3_wr  = old_cur;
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

    // 2-pass epilogue (32 rows/pass, 16.5 KB SMEM -> keeps union <= 32.0 KB @ 2.0bpw for 2 CTAs/SM!)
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
        for (int rr_raw = 0; rr_raw < 4; ++rr_raw) {
            // Stagger row-group order across nb to cut 32-way L2 atomicMax contention by 4x (0-bit exact!).
            const int rr   = (out_row_amax != nullptr) ? ((rr_raw + (nb & 3)) & 3) : rr_raw;
            const int r_ep = warp + rr * 8;
            const int r = (r_ep < 16) ? (i * 16 + r_ep) : (32 + i * 16 + (r_ep - 16));
            if (r >= cur_m) continue;
            const int4 vi = reinterpret_cast<const int4*>(sh.ep[r_ep])[lane];
            float4 vf = make_float4(
                static_cast<float>(vi.x), static_cast<float>(vi.y),
                static_cast<float>(vi.z), static_cast<float>(vi.w));
            const float rs_val = (!PREQUANT_A && in_row_amax != nullptr)
                ? (in_row_amax[local_p_base + r] * (1.0f / 127.0f))
                : row_scales[local_p_base + r];
            const float sc = rs_val * kI8HadScale;
            had_128_warp_f32(vf.x, vf.y, vf.z, vf.w, lane, sc);
            if (svh_e != nullptr) {
                vf.x *= sv0; vf.y *= sv1; vf.z *= sv2; vf.w *= sv3;
            }
            const int p_slot  = p_base + r;
            const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
            if constexpr (FUSE_SWIGLU) {
                // Wave F1-A2 in-place SwiGLU fusion: read Pass-1 FP16 gate from Y, compute silu(g)*fp16(u) in regs!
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
            } else {
                apply_epilogue4_f32(vf.x, vf.y, vf.z, vf.w, epilogue, epilogue_param, inv_epilogue_param);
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

// ============================================================================
// Zero-Shuffle Register-Direct INT8-TC Micro-Tile MoE (`IMMA.16832.S8.S8`, 838 TOPS)
//   - Activates for batched decode callers opting in via `allow_i8reg = true`
//     (`max_slots in [min_slots .. 2048]`, `bits_x2 <= 10`), leaving solo decode,
//     speculative verify, and solo prompt prefill on the bit-exact baseline path.
//   - Runtime opt-out switch: `OPTC_EXL3_I8REG=0` falls back bit-identically to baseline `prerot`.
//   - Optional threshold switch: `OPTC_EXL3_I8REG_MIN_SLOTS` (default 240).
// ============================================================================
inline bool optc_exl3_i8reg_enabled(int ctrl_override = -1) noexcept {
    if (ctrl_override >= 0) return ctrl_override != 0;
    static const bool env_val = optc_exl3_env_bool("OPTC_EXL3_I8REG", true);
    return env_val;
}

inline int optc_exl3_i8reg_min_slots(int ctrl_override = -1) noexcept {
    if (ctrl_override >= 16) return ctrl_override;
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_EXL3_I8REG_MIN_SLOTS");
        if (!v || !*v) return 240;
        const int n = std::atoi(v);
        return (n >= 16) ? n : 240;
    }();
    return val;
}

__device__ __forceinline__ void exl3_bar_sync_half_cta(int half_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (half_id == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
    else              asm volatile("bar.sync 2, 128;\n" ::: "memory");
#else
    (void)half_id;
    __syncthreads();
#endif
}

__device__ __forceinline__ void exl3_emit_row_amax_f32(
    float* __restrict__ out_row_amax,
    int                 slot_idx,
    int                 lane,
    float               v0,
    float               v1,
    float               v2,
    float               v3
) {
    if (out_row_amax == nullptr) return;
    const half2 h01 = __floats2half2_rn(v0, v1);
    const half2 h23 = __floats2half2_rn(v2, v3);
    const half2 hm  = __hmax2(__habs2(h01), __habs2(h23));
    float am = fmaxf(__low2float(hm), __high2float(hm));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = (am > 0.0f) ? fminf(am, 65504.0f) : 0.0f;
    if (lane == 0 && am > 0.0f) {
        atomicMax(reinterpret_cast<int*>(&out_row_amax[slot_idx]), __float_as_int(am));
    }
}

// Fused CSR `X[tok_ids[p]] * suh[e] -> had_128 -> permuted INT8 X_q_perm + row_scales` (+ zero `out_row_amax`).
// Stores each 16-elem K-slice in `{0,1,8,9 | 2,3,10,11 | 4,5,12,13 | 6,7,14,15}` order matching `dq_extract_w8`!
template <typename InT>
__global__ __launch_bounds__(128)
void exl3_moe_csr_input_had_i8_perm_kernel(
    const InT*        __restrict__ X,
    Exl3ExpertWeights              weights,
    Exl3MoeCsrDesc                 csr,
    int8_t*           __restrict__ X_q_perm,
    float*            __restrict__ row_scales,
    float*            __restrict__ out_row_amax,
    const int                      K
) {
    pdl_wait();
    const int U = *csr.d_u_active;
    if (U <= 0) {
        pdl_trigger();
        return;
    }
    const int p_start = csr.tok_offsets[0];
    const int p_end   = csr.tok_offsets[U];
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int local_p = blockIdx.x * 4 + warp;
    const int p       = p_start + local_p;
    if (p >= p_end) {
        pdl_trigger();
        return;
    }

    int lo = 0;
    int hi = U;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (csr.tok_offsets[mid + 1] <= p) lo = mid + 1;
        else hi = mid;
    }
    const int u = lo;

    extern __shared__ half s_xh_perm_dyn[];
    half* const sh_w = s_xh_perm_dyn + static_cast<size_t>(warp) * K;
    const uint4* const sh_u4 = reinterpret_cast<const uint4*>(sh_w);

    const int e        = csr.active_exp[u];
    const int n_ch     = K >> 7;
    const int k_slices = K >> 4;
    const half* const suh_e = get_expert_suh(weights, e, K);
    const int tok = (csr.tok_ids != nullptr) ? csr.tok_ids[p] : p;
    const InT* const x_row = X + static_cast<size_t>(tok) * K;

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
        v0 = fminf(fmaxf(v0, -65504.0f), 65504.0f);
        v1 = fminf(fmaxf(v1, -65504.0f), 65504.0f);
        v2 = fminf(fmaxf(v2, -65504.0f), 65504.0f);
        v3 = fminf(fmaxf(v3, -65504.0f), 65504.0f);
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
    am = (am > 0.0f) ? fminf(am, 65504.0f) : 0.0f;
    __syncwarp();

    if (lane == 0) {
        row_scales[local_p] = am * (1.0f / 127.0f);
        if (out_row_amax != nullptr) out_row_amax[local_p] = 0.0f;
    }
    const float inv_sc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    uint4* const dst_u4 = reinterpret_cast<uint4*>(X_q_perm + static_cast<size_t>(local_p) * K);
    for (int s = lane; s < k_slices; s += 32) {
        const uint4 r0 = sh_u4[s * 2 + 0];
        const uint4 r1 = sh_u4[s * 2 + 1];
        dst_u4[s] = make_uint4(
            quant4_h2_to_i8_u32(r0.x, r1.x, inv_sc, true),
            quant4_h2_to_i8_u32(r0.y, r1.y, inv_sc, true),
            quant4_h2_to_i8_u32(r0.z, r1.z, inv_sc, true),
            quant4_h2_to_i8_u32(r0.w, r1.w, inv_sc, true));
    }
    pdl_trigger();
}

// 2-pass per-row permuted INT8 quantizer for pre-rotated FP16 `X_had` (when `in_row_amax == nullptr`).
static __global__ __launch_bounds__(256)
void exl3_moe_csr_quant_xhad_i8_perm_kernel(
    const half*    __restrict__ X_had,
    Exl3MoeCsrDesc              csr,
    int8_t*        __restrict__ X_q_perm,
    float*         __restrict__ row_scales,
    float*         __restrict__ out_row_amax,
    const int                   K
) {
    pdl_wait();
    const int U = *csr.d_u_active;
    if (U <= 0) {
        pdl_trigger();
        return;
    }
    const int p_start = csr.tok_offsets[0];
    const int p_end   = csr.tok_offsets[U];
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int local_p = blockIdx.x * 8 + warp;
    const int p       = p_start + local_p;
    if (p >= p_end) {
        pdl_trigger();
        return;
    }

    const int k_slices = K >> 4;
    const uint4* const src_u4 = reinterpret_cast<const uint4*>(X_had + static_cast<size_t>(p) * K);
    half2 hmax_v = __float2half2_rn(0.0f);
    for (int s = lane; s < k_slices; s += 32) {
        const uint4 r0 = src_u4[s * 2 + 0];
        const uint4 r1 = src_u4[s * 2 + 1];
        hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&r0.x)));
        hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&r0.y)));
        hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&r0.z)));
        hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&r0.w)));
        hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&r1.x)));
        hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&r1.y)));
        hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&r1.z)));
        hmax_v = __hmax2(hmax_v, __habs2(*reinterpret_cast<const half2*>(&r1.w)));
    }
    float am = fmaxf(__low2float(hmax_v), __high2float(hmax_v));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = (am > 0.0f) ? fminf(am, 65504.0f) : 0.0f;

    if (lane == 0) {
        row_scales[local_p] = am * (1.0f / 127.0f);
        if (out_row_amax != nullptr) out_row_amax[local_p] = 0.0f;
    }
    const float inv_sc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    uint4* const dst_u4 = reinterpret_cast<uint4*>(X_q_perm + static_cast<size_t>(local_p) * K);
    for (int s = lane; s < k_slices; s += 32) {
        const uint4 r0 = src_u4[s * 2 + 0];
        const uint4 r1 = src_u4[s * 2 + 1];
        dst_u4[s] = make_uint4(
            quant4_h2_to_i8_u32(r0.x, r1.x, inv_sc, true),
            quant4_h2_to_i8_u32(r0.y, r1.y, inv_sc, true),
            quant4_h2_to_i8_u32(r0.z, r1.z, inv_sc, true),
            quant4_h2_to_i8_u32(r0.w, r1.w, inv_sc, true));
    }
    pdl_trigger();
}

// 1-pass per-row permuted INT8 quantizer for pre-rotated FP16 `X_had` when W1 emitted exact `in_row_amax`!
static __global__ __launch_bounds__(256)
void exl3_moe_csr_quant_xhad_i8_perm_1pass_kernel(
    const half*    __restrict__ X_had,
    Exl3MoeCsrDesc              csr,
    const float*   __restrict__ in_row_amax,
    int8_t*        __restrict__ X_q_perm,
    float*         __restrict__ row_scales,
    float*         __restrict__ out_row_amax,
    const int                   K
) {
    pdl_wait();
    const int U = *csr.d_u_active;
    if (U <= 0) {
        pdl_trigger();
        return;
    }
    const int p_start = csr.tok_offsets[0];
    const int p_end   = csr.tok_offsets[U];
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int local_p = blockIdx.x * 8 + warp;
    const int p       = p_start + local_p;
    if (p >= p_end) {
        pdl_trigger();
        return;
    }

    const float am_raw = in_row_amax[local_p];
    const float am     = (am_raw > 0.0f) ? fminf(am_raw, 65504.0f) : 0.0f;
    if (lane == 0) {
        row_scales[local_p] = am * (1.0f / 127.0f);
        if (out_row_amax != nullptr) out_row_amax[local_p] = 0.0f;
    }
    const float inv_sc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    const int k_slices = K >> 4;
    const uint4* const src_u4 = reinterpret_cast<const uint4*>(X_had + static_cast<size_t>(p) * K);
    uint4* const dst_u4 = reinterpret_cast<uint4*>(X_q_perm + static_cast<size_t>(local_p) * K);
    for (int s = lane; s < k_slices; s += 32) {
        const uint4 r0 = src_u4[s * 2 + 0];
        const uint4 r1 = src_u4[s * 2 + 1];
        dst_u4[s] = make_uint4(
            quant4_h2_to_i8_u32(r0.x, r1.x, inv_sc, true),
            quant4_h2_to_i8_u32(r0.y, r1.y, inv_sc, true),
            quant4_h2_to_i8_u32(r0.z, r1.z, inv_sc, true),
            quant4_h2_to_i8_u32(r0.w, r1.w, inv_sc, true));
    }
    pdl_trigger();
}

// Single-Bank Zero-Shuffle Reg-Direct `IMMA.16832` MoE CSR Micro-Tile Kernel (`WN=4, WK=2, WNT=2, ROWS=32, 3 CTAs/SM` on `<=2.0/4.0 bpw`).
template <int BITS_X2, bool POST_HAD, typename OutT>
__global__ __launch_bounds__(256, (BITS_X2 <= 4 || BITS_X2 == 8) ? 3 : 2)
void exl3_mul1_moe_csr_i8reg_kernel(
    const int8_t*     __restrict__ X_q_perm,
    const float*      __restrict__ row_scales,
    Exl3ExpertWeights              weights,
    Exl3MoeCsrDesc                 csr,
    OutT*             __restrict__ Y,
    const int                      K,
    const int                      N,
    const Exl3Epilogue             epilogue,
    const float                    epilogue_param,
    const float                    inv_epilogue_param,
    const Exl3PostHadDesc          post_had,
    float*            __restrict__ out_row_amax
) {
    static_assert(BITS_X2 <= 10, "i8reg supports bits_x2 <= 10");
    pdl_wait();

    const int u = static_cast<int>(blockIdx.y);
    if (u >= *csr.d_u_active) {
        pdl_trigger();
        return;
    }
    const int p_start = csr.tok_offsets[0];
    const int off0    = csr.tok_offsets[u];
    const int off1    = csr.tok_offsets[u + 1];
    const int m_u     = off1 - off0;
    if (m_u <= 0) {
        pdl_trigger();
        return;
    }

    constexpr int WK       = 2;
    constexpr int WNT      = 2;
    constexpr int ROWS     = 32;
    constexpr int MT       = 2;
    constexpr int STAGES   = 3;
    constexpr int kTileU32 = 4 * BITS_X2;
    constexpr int kTileU16 = 8 * BITS_X2;
    constexpr int kSliceU4 = WNT * BITS_X2;
    constexpr int kWarpU4  = 2 * kSliceU4;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wk   = warp >> 2;
    const int wn   = warp & 3;
    const int ltid = tid & 127;
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    const int nb   = static_cast<int>(blockIdx.x);

    const int e        = csr.active_exp[u];
    const int n_tiles  = N >> 4;
    const int k_slices = K >> 4;
    const size_t default_stride_u16 = static_cast<size_t>(k_slices) * n_tiles * kTileU16;
    const uint16_t* const trellis_e = get_expert_trellis(weights, e, default_stride_u16);
    const half*     const svh_e     = get_expert_svh(weights, e, N);
    const int32_t*  const out_row_ids_ptr = csr.out_row_ids;

    const int my_k32  = K >> 6;
    const int k32_beg = wk * my_k32;
    const int ks0     = k32_beg * 2;

    union alignas(16) ShMem {
        struct {
            uint4    stage[8][STAGES][kWarpU4];
            uint32_t a[WK][STAGES][ROWS][12];
        } k;
        int32_t red[WK][8][136];
    };
    __shared__ ShMem sh;

    const DqLaneMeta<BITS_X2> dq_meta(lane);
    const int slice_stride_u4 = n_tiles * BITS_X2;
    const uint4* const g_base_u4 = reinterpret_cast<const uint4*>(
        trellis_e + (static_cast<size_t>(ks0) * n_tiles + nb * 8 + wn * WNT) * kTileU16
    );
    const uint4* const Xq_u4 = reinterpret_cast<const uint4*>(X_q_perm);
    const int xq_row_u4 = K >> 4;

    const int a_row_ld  = ltid >> 1;
    const int a_col_ld  = ltid & 1;
    const bool a_ld_thr = (ltid < 64);

    const uint32_t sa_base        = smem_u32(&sh.k.a[wk][0][0][0]);
    const uint32_t sa_wr_off      = static_cast<uint32_t>((a_row_ld * 12 + a_col_ld * 4) * 4);
    const uint32_t sa_stage_bytes = static_cast<uint32_t>(ROWS * 12 * 4);

    for (int m_off = 0; m_off < m_u; m_off += ROWS) {
        if (m_off > 0) __syncthreads();
        const int cur_m        = min(ROWS, m_u - m_off);
        const bool do_mt1      = (cur_m > 16);
        const int p_base       = off0 + m_off;
        const int local_p_base = p_base - p_start;
        const bool a_valid     = a_ld_thr && (a_row_ld < cur_m);
        const uint4* const g_a_row = a_valid
            ? (Xq_u4 + static_cast<size_t>(local_p_base + a_row_ld) * xq_row_u4 + ks0 + a_col_ld)
            : Xq_u4;

        auto issue_step = [&](int st_idx, int step) {
            if (step < my_k32) {
                if (a_ld_thr) {
                    const uint32_t dst_a = sa_base + static_cast<uint32_t>(st_idx) * sa_stage_bytes + sa_wr_off;
                    cp_async_cg_16_u32(dst_a, g_a_row + step * 2, a_valid);
                }
                const uint4* src0 = g_base_u4 + static_cast<size_t>(step * 2) * slice_stride_u4;
                const uint4* src1 = src0 + slice_stride_u4;
                uint4* dst = sh.k.stage[warp][st_idx];
                #pragma unroll
                for (int idx = lane; idx < kSliceU4; idx += 32) {
                    cp_async_cg_16_l2_256b(dst + idx, src0 + idx);
                    cp_async_cg_16_l2_256b(dst + kSliceU4 + idx, src1 + idx);
                }
            }
            cp_async_commit();
        };

        int32_t acc[MT][WNT * 2][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int f = 0; f < WNT * 2; ++f)
                acc[mt][f][0] = acc[mt][f][1] = acc[mt][f][2] = acc[mt][f][3] = 0;

        issue_step(0, 0);
        issue_step(1, 1);
        cp_async_wait<1>();
        exl3_bar_sync_half_cta(wk);

        int rd = 0;
        int wr = 2;
        for (int i = 0; i < my_k32; ++i) {
            if (i + 2 < my_k32) {
                issue_step(wr, i + 2);
            } else {
                cp_async_commit();
            }

            uint32_t a_m0[4];
            a_m0[0] = sh.k.a[wk][rd][g][t4];
            a_m0[1] = sh.k.a[wk][rd][g + 8][t4];
            a_m0[2] = sh.k.a[wk][rd][g][t4 + 4];
            a_m0[3] = sh.k.a[wk][rd][g + 8][t4 + 4];

            uint32_t a_m1[4] = {0u, 0u, 0u, 0u};
            if (do_mt1) {
                a_m1[0] = sh.k.a[wk][rd][g + 16][t4];
                a_m1[1] = sh.k.a[wk][rd][g + 24][t4];
                a_m1[2] = sh.k.a[wk][rd][g + 16][t4 + 4];
                a_m1[3] = sh.k.a[wk][rd][g + 24][t4 + 4];
            }

            const uint32_t* t_k0 = reinterpret_cast<const uint32_t*>(sh.k.stage[warp][rd]);
            const uint32_t* t_k1 = reinterpret_cast<const uint32_t*>(sh.k.stage[warp][rd] + kSliceU4);

            #pragma unroll
            for (int ni = 0; ni < WNT; ++ni) {
                uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
                dq_extract_w8<BITS_X2>(t_k0 + ni * kTileU32, dq_meta, w0, w1, w2, w3, w4, w5, w6, w7);
                const uint32_t b0_k0 = __byte_perm(decode_mul1_i8_pair_u16(w0, w1), decode_mul1_i8_pair_u16(w2, w3), 0x5410u);
                const uint32_t b1_k0 = __byte_perm(decode_mul1_i8_pair_u16(w4, w5), decode_mul1_i8_pair_u16(w6, w7), 0x5410u);

                dq_extract_w8<BITS_X2>(t_k1 + ni * kTileU32, dq_meta, w0, w1, w2, w3, w4, w5, w6, w7);
                const uint32_t b0_k1 = __byte_perm(decode_mul1_i8_pair_u16(w0, w1), decode_mul1_i8_pair_u16(w2, w3), 0x5410u);
                const uint32_t b1_k1 = __byte_perm(decode_mul1_i8_pair_u16(w4, w5), decode_mul1_i8_pair_u16(w6, w7), 0x5410u);

                const uint32_t b0[2] = {b0_k0, b0_k1};
                const uint32_t b1[2] = {b1_k0, b1_k1};
                mma_s8_m16n8k32_s32(acc[0][ni * 2 + 0], a_m0, b0);
                mma_s8_m16n8k32_s32(acc[0][ni * 2 + 1], a_m0, b1);
                if (do_mt1) {
                    mma_s8_m16n8k32_s32(acc[1][ni * 2 + 0], a_m1, b0);
                    mma_s8_m16n8k32_s32(acc[1][ni * 2 + 1], a_m1, b1);
                }
            }

            cp_async_wait<1>();
            exl3_bar_sync_half_cta(wk);
            rd = (rd == 2) ? 0 : (rd + 1);
            wr = (wr == 2) ? 0 : (wr + 1);
        }

        cp_async_wait<0>();
        if (m_off + ROWS >= m_u) pdl_trigger();
        __syncthreads();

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
        constexpr float kI8HadScale = kMul1Int8Scale * kHad128Scale;

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int row_base = pass * 8;
            if (row_base >= cur_m) break;
            if (pass > 0) __syncthreads();

            const int mt = pass >> 1;
            const int hi = pass & 1;
            if (row_base + g < cur_m) {
                #pragma unroll
                for (int f = 0; f < WNT * 2; ++f) {
                    const int col = wn * 32 + f * 8 + t4 * 2;
                    *reinterpret_cast<int2*>(&sh.red[wk][g][col]) =
                        make_int2(acc[mt][f][hi * 2 + 0], acc[mt][f][hi * 2 + 1]);
                }
            }
            __syncthreads();

            const int local_r = row_base + warp;
            if (local_r < cur_m) {
                const int4 s0 = reinterpret_cast<const int4*>(sh.red[0][warp])[lane];
                const int4 s1 = reinterpret_cast<const int4*>(sh.red[1][warp])[lane];
                float4 vf = make_float4(
                    static_cast<float>(s0.x + s1.x), static_cast<float>(s0.y + s1.y),
                    static_cast<float>(s0.z + s1.z), static_cast<float>(s0.w + s1.w));
                const float sc = row_scales[local_p_base + local_r] * kI8HadScale;
                had_128_warp_f32(vf.x, vf.y, vf.z, vf.w, lane, sc);
                if (svh_e != nullptr) {
                    vf.x *= sv0; vf.y *= sv1; vf.z *= sv2; vf.w *= sv3;
                }
                apply_epilogue4_f32(vf.x, vf.y, vf.z, vf.w, epilogue, epilogue_param, inv_epilogue_param);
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
                exl3_emit_row_amax_f32(out_row_amax, local_p_base + local_r, lane, vf.x, vf.y, vf.z, vf.w);
                const int p_slot  = p_base + local_r;
                const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
                store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, vf.x, vf.y, vf.z, vf.w);
            }
        }
    }
}

} // namespace detail
// Public pre-rotation helper for MoE CSR: gathers X[tok_ids[p], :] * suh[e] -> had_128 -> X_had[p, :] (FP16).
// Pair with `exl3_mul1_moe_csr_gemm(..., x_is_pre_rotated = true)` to reuse pre-rotated inputs across CTAs.
template <typename InT>
inline cudaError_t exl3_moe_csr_input_had(
    const InT*               X,
    const Exl3ExpertWeights& weights,
    const Exl3MoeCsrDesc&    csr,
    half*                    X_had,
    int                      K,
    cudaStream_t             stream = nullptr
) {
    if (csr.max_active <= 0 || K <= 0) return cudaSuccess;
    if ((K & 127) != 0 || X == nullptr || X_had == nullptr) return cudaErrorInvalidValue;
    const int n_ch = K >> 7;
    const dim3 grid((n_ch + 3) >> 2, csr.max_active);
    const bool enable_pdl = (dispatch_control().enable_pdl != 0);
    return detail::launch_exl3_kernel(
        enable_pdl, grid, dim3(128), 0, stream,
        detail::exl3_moe_csr_input_had_kernel<InT>,
        X, weights, csr, X_had, K);
}

template <typename InT, typename OutT>
inline cudaError_t exl3_mul1_moe_csr_gemm(
    const InT*               X,
    const Exl3ExpertWeights& weights,
    const Exl3MoeCsrDesc&    csr,
    OutT*                    Y,
    int                      max_slots,        // >= total active slots (e.g. T * top_k)
    int                      K,
    int                      N,
    int                      bits_x2,
    void*                    workspace,
    size_t                   workspace_bytes,
    cudaStream_t             stream           = nullptr,
    Exl3Epilogue             epilogue         = Exl3Epilogue::NONE,
    float                    epilogue_param   = 16.0f,
    bool                     x_is_pre_rotated = false,
    const Exl3ExpertWeights* next_suh_weights = nullptr,
    float*                   out_row_amax               = nullptr, // optional [max_slots]: emit deterministic FP16 post-epilogue row amax
    const float*             in_row_amax                = nullptr, // optional [max_slots]: consume precomputed row amax (skip row_scale / 1-pass quant!)
    int                      moe_w2_prefill_mode_ovr    = -1,      // optional per-call override (-1 = use dispatch_control)
    bool*                    out_amax_emitted           = nullptr, // optional: set true iff out_row_amax was actively zeroed and populated
    bool                     allow_i8reg                = false    // explicit caller opt-in for batched-decode register-direct INT8-TC fast path
) {
    if (out_amax_emitted != nullptr) *out_amax_emitted = false;
    if (csr.max_active <= 0 || max_slots <= 0 || K <= 0 || N <= 0) return cudaSuccess;
    if ((K & 127) != 0 || (N & 127) != 0 || !is_supported_bits_x2(bits_x2)) {
        return cudaErrorInvalidValue;
    }

    const float inv_ep_param = (epilogue_param > 0.0f) ? (1.0f / epilogue_param) : 0.0f;
    const auto& ctrl = dispatch_control();
    const bool enable_pdl     = (ctrl.enable_pdl != 0);
    const int  cluster_mode   = ctrl.enable_cluster_sk;
    const bool l2_evict_first = detail::optc_exl3_moe_l2_evict_first_enabled();
    const bool moe_csr_fsk_en = detail::optc_exl3_moe_csr_fsk_enabled();

    detail::Exl3PostHadDesc post_had{};
    if (next_suh_weights != nullptr) {
        post_had.suh_base = next_suh_weights->suh_base;
        post_had.suh_ptrs = next_suh_weights->suh_ptrs;
        post_had.enabled  = 1;
    }

    uint8_t* ws_base = nullptr;
    size_t   ws_rem  = 0ULL;
    if (workspace != nullptr && workspace_bytes > 0) {
        const uintptr_t raw = reinterpret_cast<uintptr_t>(workspace);
        const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
        const size_t pad = static_cast<size_t>(aligned - raw);
        if (pad < workspace_bytes) {
            ws_base = reinterpret_cast<uint8_t*>(aligned);
            ws_rem  = workspace_bytes - pad;
        }
    }

    const int n_chunks = N >> 7;
    const int k_slices = K >> 4;
    const size_t x_had_bytes = align_up_256(static_cast<size_t>(max_slots) * static_cast<size_t>(K) * sizeof(half));

    // Check cooperative CTA SMEM footprint for WN=2 x WK=4 x WNT=4, GR=4:
    const detail::DecodeSkPlan plan_probe = detail::choose_moe_sk_plan(
        K, N, csr.max_active, max_slots, ws_rem, cluster_mode);
    const int stages = (bits_x2 <= 8) ? 4 : 3;
    const size_t stage_bytes = 8ULL * static_cast<size_t>(stages) * static_cast<size_t>(4 * bits_x2) * 16ULL;
    const int max_n_ch = detail::max_sk_had_chunks(k_slices, plan_probe.sk);
    const size_t xh_smem   = 4ULL * static_cast<size_t>(max_n_ch) * 256ULL; // GR=4
    const size_t red_smem  = 4ULL * 4ULL * 132ULL * sizeof(float);          // 8,448 B (WK=4)
    const size_t coop_smem = (stage_bytes + xh_smem > red_smem) ? (stage_bytes + xh_smem) : red_smem;
    const bool coop_fits   = (coop_smem <= 49152ULL);

    // Wave N5 Fast Path: Low-Reg (`<=96` regs, `2-CTA/SM`) In-SMEM Cooperative EXL3-Dequant -> Pure INT8-TC!
    //   - `PREQUANT_A=true` unwindowed: when `X_q + row_scales + worklist` fits in workspace (W1 @ 24 MiB, or W2 @ >= 88 MiB).
    //     Uses 1-pass `quant_xhad_int8_1pass` when `in_row_amax != nullptr` (halves HBM reads!).
    //   - `PREQUANT_A=true` L2-hot tile-windowed (`w2_mode == 2`): splits tiles into 16 MiB L2-resident windows inside 24 MiB ws!
    //   - `PREQUANT_A=false` (`w2_mode == 0` or default fallback): skips `row_scale` completely when `in_row_amax != nullptr`!
    const int  tc_mode_top   = ctrl.moe_prefill_tc_mode;
    const bool use_rows8_top = (max_slots <= csr.max_active * 4);
#ifdef OPTC_EXL3_CODEBOOK_MCG
    (void)use_rows8_top;
    const bool tc_elig_top   = false;
#else
    const bool tc_elig_top   = (plan_probe.sk == 1 && tc_mode_top != 0) &&
                               ((tc_mode_top == 1) || (tc_mode_top < 0 && !use_rows8_top && max_slots >= 2048));
#endif
    if (tc_elig_top && bits_x2 <= 10 && ws_base != nullptr) {
        const int max_tiles   = csr.max_active + (max_slots / 64);
        const size_t wl_bytes = align_up_256(16ULL + static_cast<size_t>(max_tiles) * sizeof(detail::MoeTileWork));
        const size_t xq_bytes = align_up_256(static_cast<size_t>(max_slots) * static_cast<size_t>(K));
        const size_t sc_bytes = align_up_256(static_cast<size_t>(max_slots) * sizeof(float));
        const size_t i8_smem  = 4ULL * static_cast<size_t>(K) * sizeof(half);

        const int w2_mode = (moe_w2_prefill_mode_ovr >= 0) ? moe_w2_prefill_mode_ovr : ctrl.moe_w2_prefill_mode;
        const bool pq_fits = (x_is_pre_rotated ? std::is_same_v<InT, half> : (i8_smem <= 49152ULL))
                             && (ws_rem >= xq_bytes + sc_bytes + wl_bytes);
        const bool want_pq = pq_fits && !(x_is_pre_rotated && (w2_mode == 0 || w2_mode == 2));

        // Tile-windowed PREQUANT_A=true inside <=24 MiB workspace (only when x_is_pre_rotated & half & fits >= 32 tiles)
        const size_t tile_xq_bytes = static_cast<size_t>(64) * static_cast<size_t>(K);
        const size_t win_overhead  = wl_bytes + sc_bytes;
        const int    max_win_tiles = (ws_rem > win_overhead + tile_xq_bytes)
            ? static_cast<int>((ws_rem - win_overhead) / tile_xq_bytes) : 0;
        const int    win_tiles_eff = min(max_tiles, min(64, max_win_tiles)); // <= 16 MiB @ K=4096 (L2-resident!)
        const bool   can_win_pq    = (!want_pq && x_is_pre_rotated && std::is_same_v<InT, half> &&
                                      win_tiles_eff >= 32 && (w2_mode == 2));
        const bool   can_sc        = (!want_pq && !can_win_pq && x_is_pre_rotated && std::is_same_v<InT, half> &&
                                      ws_rem >= wl_bytes + ((in_row_amax != nullptr) ? 0ULL : (2ULL * sc_bytes)));

        if (want_pq || can_win_pq || can_sc) {
            auto launch_i8_impl = [&](auto pq_tag, auto ph_tag,
                                      int8_t* xq_p, const half* xh_p, float* sc_p, float* isc_p,
                                      int32_t* d_tot, detail::MoeTileWork* d_wk, dim3 grid, int tile_beg) -> cudaError_t {
                constexpr bool PQ = decltype(pq_tag)::value;
                constexpr bool PH = decltype(ph_tag)::value;
                return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
                    constexpr int BX2 = decltype(tag)::value;
                    if constexpr (BX2 <= 10) {
                        auto kfn = detail::exl3_mul1_moe_csr_i8tc_bm64_kernel<BX2, PQ, PH, OutT>;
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
                            enable_pdl, grid, dim3(256), 0, stream,
                            kfn,
                            xq_p, xh_p, sc_p, isc_p, weights, csr, d_tot, d_wk, Y,
                            K, N, tile_beg, epilogue, epilogue_param, inv_ep_param, post_had,
                            out_row_amax, in_row_amax, l2_evict_first);
                    }
                    return cudaErrorInvalidValue;
                });
            };

            if (want_pq) {
                int8_t*  x_q_buf   = reinterpret_cast<int8_t*>(ws_base);
                float*   scale_buf = reinterpret_cast<float*>(ws_base + xq_bytes);
                uint8_t* rem_ptr   = ws_base + xq_bytes + sc_bytes;
                int32_t* d_total_tiles = reinterpret_cast<int32_t*>(rem_ptr);
                detail::MoeTileWork* d_work = reinterpret_cast<detail::MoeTileWork*>(rem_ptr + 16ULL);

                if (x_is_pre_rotated) {
                    if constexpr (std::is_same_v<InT, half>) {
                        const dim3 qgrid((max_slots + 7) >> 3);
                        cudaError_t eq = (in_row_amax != nullptr)
                            ? detail::launch_exl3_kernel(
                                enable_pdl, qgrid, dim3(256), 0, stream,
                                detail::exl3_moe_csr_quant_xhad_int8_1pass_kernel,
                                X, csr, in_row_amax, x_q_buf, scale_buf, K)
                            : detail::launch_exl3_kernel(
                                enable_pdl, qgrid, dim3(256), 0, stream,
                                detail::exl3_moe_csr_quant_xhad_int8_kernel,
                                X, csr, x_q_buf, scale_buf, K);
                        if (eq != cudaSuccess) return eq;
                    }
                } else {
                    const dim3 hgrid((max_slots + 3) >> 2);
                    cudaError_t eq = detail::launch_exl3_kernel(
                        enable_pdl, hgrid, dim3(128), i8_smem, stream,
                        detail::exl3_moe_csr_input_had_i8_kernel<InT>,
                        X, weights, csr, x_q_buf, scale_buf, K);
                    if (eq != cudaSuccess) return eq;
                }

                cudaError_t ew = detail::launch_exl3_kernel(
                    enable_pdl, dim3(1), dim3(512), 0, stream,
                    detail::build_moe_tile_worklist_kernel<64>,
                    csr, d_total_tiles, d_work, max_tiles, out_row_amax, static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), 0, 0);
                if (ew != cudaSuccess) return ew;

                const dim3 grid(n_chunks, max_tiles, 1);
                cudaError_t eg = post_had.enabled
                    ? launch_i8_impl(std::true_type{},  std::true_type{},  x_q_buf, nullptr, scale_buf, nullptr, d_total_tiles, d_work, grid, -1)
                    : launch_i8_impl(std::true_type{},  std::false_type{}, x_q_buf, nullptr, scale_buf, nullptr, d_total_tiles, d_work, grid, -1);
                if (eg == cudaSuccess && out_amax_emitted != nullptr) *out_amax_emitted = (out_row_amax != nullptr);
                return eg;
            } else if (can_win_pq) {
                if constexpr (std::is_same_v<InT, half>) {
                    int32_t* d_total_tiles      = reinterpret_cast<int32_t*>(ws_base);
                    detail::MoeTileWork* d_work = reinterpret_cast<detail::MoeTileWork*>(ws_base + 16ULL);
                    float*   scale_buf          = reinterpret_cast<float*>(ws_base + wl_bytes);
                    int8_t*  x_q_win            = reinterpret_cast<int8_t*>(ws_base + wl_bytes + sc_bytes);

                    cudaError_t ew = detail::launch_exl3_kernel(
                        enable_pdl, dim3(1), dim3(512), 0, stream,
                        detail::build_moe_tile_worklist_kernel<64>,
                        csr, d_total_tiles, d_work, max_tiles, out_row_amax, static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), 0, 0);
                    if (ew != cudaSuccess) return ew;

                    for (int tb = 0; tb < max_tiles; tb += win_tiles_eff) {
                        const int cur_wt = min(win_tiles_eff, max_tiles - tb);
                        cudaError_t eq = detail::launch_exl3_kernel(
                            enable_pdl, dim3(cur_wt * 8), dim3(256), 0, stream,
                            detail::exl3_moe_csr_quant_tile_win_kernel,
                            X, csr, d_total_tiles, d_work, in_row_amax, x_q_win, scale_buf, tb, K);
                        if (eq != cudaSuccess) return eq;
                        const dim3 grid(n_chunks, cur_wt, 1);
                        cudaError_t eg = post_had.enabled
                            ? launch_i8_impl(std::true_type{}, std::true_type{},  x_q_win, nullptr, scale_buf, nullptr, d_total_tiles, d_work, grid, tb)
                            : launch_i8_impl(std::true_type{}, std::false_type{}, x_q_win, nullptr, scale_buf, nullptr, d_total_tiles, d_work, grid, tb);
                        if (eg != cudaSuccess) return eg;
                    }
                    if (out_amax_emitted != nullptr) *out_amax_emitted = (out_row_amax != nullptr);
                    return cudaSuccess;
                }
            } else {
                if constexpr (std::is_same_v<InT, half>) {
                    float*   scale_buf  = nullptr;
                    float*   inv_sc_buf = nullptr;
                    uint8_t* rem_ptr    = ws_base;
                    if (in_row_amax == nullptr) {
                        scale_buf  = reinterpret_cast<float*>(ws_base);
                        inv_sc_buf = reinterpret_cast<float*>(ws_base + sc_bytes);
                        rem_ptr    = ws_base + 2ULL * sc_bytes;
                        const dim3 qgrid((max_slots + 7) >> 3);
                        cudaError_t eq = detail::launch_exl3_kernel(
                            enable_pdl, qgrid, dim3(256), 0, stream,
                            detail::exl3_moe_csr_row_scale_kernel,
                            X, csr, scale_buf, inv_sc_buf, K);
                        if (eq != cudaSuccess) return eq;
                    }
                    int32_t* d_total_tiles      = reinterpret_cast<int32_t*>(rem_ptr);
                    detail::MoeTileWork* d_work = reinterpret_cast<detail::MoeTileWork*>(rem_ptr + 16ULL);
                    cudaError_t ew = detail::launch_exl3_kernel(
                        enable_pdl, dim3(1), dim3(512), 0, stream,
                        detail::build_moe_tile_worklist_kernel<64>,
                        csr, d_total_tiles, d_work, max_tiles, out_row_amax, static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), 0, 0);
                    if (ew != cudaSuccess) return ew;

                    const dim3 grid(n_chunks, max_tiles, 1);
                    cudaError_t eg = post_had.enabled
                        ? launch_i8_impl(std::false_type{}, std::true_type{},  nullptr, X, scale_buf, inv_sc_buf, d_total_tiles, d_work, grid, -1)
                        : launch_i8_impl(std::false_type{}, std::false_type{}, nullptr, X, scale_buf, inv_sc_buf, d_total_tiles, d_work, grid, -1);
                    if (eg == cudaSuccess && out_amax_emitted != nullptr) *out_amax_emitted = (out_row_amax != nullptr);
                    return eg;
                }
            }
        }
    }

    // Zero-Shuffle Register-Direct INT8-TC Micro-Tile Fast Path (`max_slots in [min_slots .. 2048]`, `bits_x2 <= 10`).
    // Fires only when caller explicitly opts in (`allow_i8reg = true`, e.g. batched decode `c >= 24`) or
    // `ctrl.moe_i8reg_mode == 1`, keeping solo decode/verify and solo prompt prefill bit-exact on baseline.
    const int w2_mode_eff = (moe_w2_prefill_mode_ovr >= 0) ? moe_w2_prefill_mode_ovr : ctrl.moe_w2_prefill_mode;
#ifdef OPTC_EXL3_CODEBOOK_MCG
    const bool i8reg_on   = false;
#else
    const bool i8reg_on   = (ctrl.moe_i8reg_mode > 0) ||
                            (ctrl.moe_i8reg_mode < 0 && allow_i8reg && detail::optc_exl3_i8reg_enabled());
#endif
    if (i8reg_on &&
        ctrl.moe_prerot_mode < 0 &&
        tc_mode_top != 0 && tc_mode_top != 2 &&
        !(x_is_pre_rotated && w2_mode_eff == 0) &&
        bits_x2 <= 10 &&
        max_slots >= detail::optc_exl3_i8reg_min_slots(ctrl.moe_i8reg_min_slots) &&
        max_slots <= 2048 &&
        ws_base != nullptr) {
        const size_t xq_bytes = align_up_256(static_cast<size_t>(max_slots) * static_cast<size_t>(K));
        const size_t sc_bytes = align_up_256(static_cast<size_t>(max_slots) * sizeof(float));
        const size_t i8_smem  = 4ULL * static_cast<size_t>(K) * sizeof(half);
        const bool   in_ok    = x_is_pre_rotated ? std::is_same_v<InT, half> : (i8_smem <= 49152ULL);
        if (in_ok && ws_rem >= xq_bytes + sc_bytes) {
            int8_t* x_q_buf   = reinterpret_cast<int8_t*>(ws_base);
            float*  scale_buf = reinterpret_cast<float*>(ws_base + xq_bytes);

            if (x_is_pre_rotated) {
                if constexpr (std::is_same_v<InT, half>) {
                    const dim3 qgrid((max_slots + 7) >> 3);
                    cudaError_t eq = (in_row_amax != nullptr)
                        ? detail::launch_exl3_kernel(
                              enable_pdl, qgrid, dim3(256), 0, stream,
                              detail::exl3_moe_csr_quant_xhad_i8_perm_1pass_kernel,
                              X, csr, in_row_amax, x_q_buf, scale_buf, out_row_amax, K)
                        : detail::launch_exl3_kernel(
                              enable_pdl, qgrid, dim3(256), 0, stream,
                              detail::exl3_moe_csr_quant_xhad_i8_perm_kernel,
                              X, csr, x_q_buf, scale_buf, out_row_amax, K);
                    if (eq != cudaSuccess) return eq;
                }
            } else {
                const dim3 hgrid((max_slots + 3) >> 2);
                cudaError_t eq = detail::launch_exl3_kernel(
                    enable_pdl, hgrid, dim3(128), i8_smem, stream,
                    detail::exl3_moe_csr_input_had_i8_perm_kernel<InT>,
                    X, weights, csr, x_q_buf, scale_buf, out_row_amax, K);
                if (eq != cudaSuccess) return eq;
            }

            const dim3 grid(n_chunks, csr.max_active, 1);
            cudaError_t eg = detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
                constexpr int BX2 = decltype(tag)::value;
                if constexpr (BX2 <= 10) {
                    if (post_had.enabled) {
                        return detail::launch_exl3_kernel(
                            enable_pdl, grid, dim3(256), 0, stream,
                            detail::exl3_mul1_moe_csr_i8reg_kernel<BX2, true, OutT>,
                            x_q_buf, scale_buf, weights, csr, Y, K, N,
                            epilogue, epilogue_param, inv_ep_param, post_had, out_row_amax);
                    }
                    return detail::launch_exl3_kernel(
                        enable_pdl, grid, dim3(256), 0, stream,
                        detail::exl3_mul1_moe_csr_i8reg_kernel<BX2, false, OutT>,
                        x_q_buf, scale_buf, weights, csr, Y, K, N,
                        epilogue, epilogue_param, inv_ep_param, post_had, out_row_amax);
                }
                return cudaErrorInvalidValue;
            });
            if (eg == cudaSuccess && out_amax_emitted != nullptr) *out_amax_emitted = (out_row_amax != nullptr);
            return eg;
        }
    }

    // Decide pre-rotated vs cooperative CTA had_128:
    // Auto-enable pre-rotated for prefill (max_slots >= 256) AND wide-N B=16 verify (max_slots >= 128 && n_chunks >= 16)
    // where 1 PDL-overlapped input_had eliminates 32x redundant WHTs + unlocks 3-CTA/SM ROWS=8 prerot!
    bool use_prerot = x_is_pre_rotated;
    if (!use_prerot) {
        const bool can_alloc_xhad = (ws_base != nullptr && ws_rem >= x_had_bytes);
        if (!coop_fits) {
            if (!can_alloc_xhad) return cudaErrorInvalidValue;
            use_prerot = true;
        } else if (ctrl.moe_prerot_mode == 1 && can_alloc_xhad) {
            use_prerot = true;
        } else if (ctrl.moe_prerot_mode == 0) {
            use_prerot = false;
        } else if (can_alloc_xhad && (max_slots >= 256 || (max_slots >= 64 && n_chunks >= 16))) {
            use_prerot = true;
        }
    }

    if (use_prerot) {
        const half* X_had_use = nullptr;
        float* partial_ptr = nullptr;
        size_t partial_cap = 0ULL;

        if (x_is_pre_rotated) {
            if constexpr (std::is_same_v<InT, half>) {
                X_had_use = X;
            } else {
                return cudaErrorInvalidValue;
            }
            if (ws_base != nullptr && ws_rem >= 256ULL) {
                partial_ptr = reinterpret_cast<float*>(ws_base);
                partial_cap = ws_rem;
            }
        } else {
            half* x_had_buf = reinterpret_cast<half*>(ws_base);
            cudaError_t e0 = cudaSuccess;
            if (max_slots <= 160 && detail::optc_exl3_decode_input_had_wide_enabled()) {
                int ch_ctas = 1, ch_per_cta = 1, block_thr = 128;
                detail::choose_dec_input_had_cfg(K >> 7, max_slots, ch_ctas, ch_per_cta, block_thr);
                e0 = detail::launch_exl3_kernel(
                    enable_pdl, dim3(ch_ctas, max_slots), dim3(block_thr), 0, stream,
                    detail::exl3_moe_csr_input_had_dec_kernel<InT>,
                    X, weights, csr, x_had_buf, K, ch_per_cta);
            } else {
                e0 = exl3_moe_csr_input_had<InT>(X, weights, csr, x_had_buf, K, stream);
            }
            if (e0 != cudaSuccess) return e0;
            X_had_use = x_had_buf;
            if (ws_rem > x_had_bytes + 256ULL) {
                partial_ptr = reinterpret_cast<float*>(ws_base + x_had_bytes);
                partial_cap = ws_rem - x_had_bytes;
            }
        }

        const detail::DecodeSkPlan plan = detail::choose_moe_sk_plan(
            K, N, csr.max_active, max_slots, partial_cap, cluster_mode);
        const int SK = plan.sk;
        // Wave N2 + Track A A6 row-tile & horizontal m_splits policy:
        //   - ROWS=8 (`mma_r8`, ~76 regs -> 3 CTAs/SM): B=1..16 verify (`max_slots < 256`, `avg m_u <= 4`)
        //   - Track A A6 (`max_slots in [256..2047]`, T=32/64 SAM & Tree-32): promote to ROWS=16/32 so
        //     Zipfian hot experts (`m_u = 16..64`) finish in 1 weight pass instead of 2-8x serial reloads!
        //   - ROWS=16 (`MT=1`): T=256..512 prefill (`avg m_u in [5..13]`)
        //   - ROWS=32 (`MT=2`): T=1024+ prefill (`avg m_u >= 14`, halves trellis reads!)
        //   - `m_splits=4` on narrow-N W2 prefill (`n_chunks <= 12, max_slots >= 4096`) splits hot Zipfian stragglers!
        const bool a6_hot_window = (max_slots >= 256 && max_slots < 2048);
        const bool a6_narrow_large_k = (n_chunks <= 8 && K >= 2048);
        int a6_rows = 8;
        if (a6_hot_window) {
            const int req_all = detail::optc_a6_exl3_hot_rows();
            const int req_w2  = a6_narrow_large_k ? detail::optc_a6_exl3_w2_t64_rows() : -1;
            if (req_w2 > 0)       a6_rows = req_w2;
            else if (req_all > 0) a6_rows = req_all;
            else                  a6_rows = (n_chunks <= 24) ? 16 : 8;
        }
        bool use_rows8  = a6_hot_window ? (a6_rows == 8) : (max_slots <= csr.max_active * 4);
        bool use_rows32 = a6_hot_window
            ? (a6_rows == 32 && !(plan.use_cluster && SK > 1))
            : (!use_rows8 && SK == 1 && max_slots >= csr.max_active * 14);
        int  m_splits   = (SK == 1 && !use_rows8 && n_chunks <= 12 && max_slots >= 4096) ? 4 : 1;
        if (a6_hot_window && SK == 1 && !use_rows8) {
            m_splits = detail::optc_a6_exl3_hot_msplits();
        }

        // Exact FP16-TC prefill (`bits_x2 > 10`, `tc_mode == 2`, or 0 B workspace) runs `prerot<32>` (2 CTAs/SM).

        const bool use_moe_fsk = moe_csr_fsk_en && (SK > 1) && !plan.use_cluster &&
                                 (partial_ptr != nullptr) &&
                                 (static_cast<int64_t>(n_chunks) * csr.max_active <= detail::kExl3MoeFskMaxCounters);

        return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
            constexpr int BX2 = decltype(tag)::value;
            auto launch_prerot = [&](auto rows_tag, auto ph_tag) -> cudaError_t {
                constexpr int  R  = decltype(rows_tag)::value;
                constexpr bool PH = decltype(ph_tag)::value;
                if constexpr (R == 32) {
                    if (SK == 1) {
                        const dim3 grid(n_chunks * m_splits, csr.max_active, 1);
                        return detail::launch_exl3_kernel(
                            enable_pdl, grid, dim3(256), 0, stream,
                            detail::exl3_mul1_moe_csr_prerot_kernel<BX2, 32, false, PH, OutT>,
                            X_had_use, weights, csr, Y, nullptr, K, N, 1, m_splits,
                            epilogue, epilogue_param, inv_ep_param, post_had, l2_evict_first);
                    } else if (use_moe_fsk) {
                        const dim3 grid(n_chunks, csr.max_active, SK);
                        return detail::launch_exl3_kernel(
                            enable_pdl, grid, dim3(256), 0, stream,
                            detail::exl3_mul1_moe_csr_prerot_fsk_kernel<BX2, 32, PH, OutT>,
                            X_had_use, weights, csr, Y, partial_ptr, K, N, SK, 1,
                            epilogue, epilogue_param, inv_ep_param, post_had, l2_evict_first);
                    } else {
                        const dim3 grid(n_chunks, csr.max_active, SK);
                        cudaError_t e1 = detail::launch_exl3_kernel(
                            enable_pdl, grid, dim3(256), 0, stream,
                            detail::exl3_mul1_moe_csr_prerot_kernel<BX2, 32, true, false, OutT>,
                            X_had_use, weights, csr, nullptr, partial_ptr, K, N, SK, 1,
                            Exl3Epilogue::NONE, epilogue_param, inv_ep_param, detail::Exl3PostHadDesc{}, l2_evict_first);
                        if (e1 != cudaSuccess) return e1;
                        if (detail::optc_exl3_moe_reduce_4warp_enabled(ctrl.moe_reduce_4warp)) {
                            const dim3 rgrid((n_chunks * csr.max_active + 3) >> 2);
                            return detail::launch_exl3_kernel(
                                enable_pdl, rgrid, dim3(128), 0, stream,
                                detail::exl3_mul1_moe_csr_reduce_had_4warp_kernel<OutT>,
                                partial_ptr, weights, csr, Y, N, SK,
                                epilogue, epilogue_param, inv_ep_param, post_had);
                        }
                        const dim3 rgrid(n_chunks, csr.max_active);
                        return detail::launch_exl3_kernel(
                            enable_pdl, rgrid, dim3(32), 0, stream,
                            detail::exl3_mul1_moe_csr_reduce_had_kernel<OutT>,
                            partial_ptr, weights, csr, Y, N, SK,
                            epilogue, epilogue_param, inv_ep_param, post_had);
                    }
                } else {
                    if (plan.use_cluster && SK > 1) {
                        const dim3 grid(n_chunks * SK, csr.max_active, 1);
                        return detail::launch_exl3_cluster_kernel(
                            enable_pdl, SK, grid, dim3(256), 0, stream,
                            detail::exl3_mul1_moe_csr_prerot_cluster_kernel<BX2, R, PH, OutT>,
                            X_had_use, weights, csr, Y, K, N, SK,
                            epilogue, epilogue_param, inv_ep_param, post_had, l2_evict_first);
                    } else if (SK == 1) {
                        const dim3 grid(n_chunks * m_splits, csr.max_active, 1);
                        return detail::launch_exl3_kernel(
                            enable_pdl, grid, dim3(256), 0, stream,
                            detail::exl3_mul1_moe_csr_prerot_kernel<BX2, R, false, PH, OutT>,
                            X_had_use, weights, csr, Y, nullptr, K, N, 1, m_splits,
                            epilogue, epilogue_param, inv_ep_param, post_had, l2_evict_first);
                    } else if (use_moe_fsk) {
                        const dim3 grid(n_chunks, csr.max_active, SK);
                        return detail::launch_exl3_kernel(
                            enable_pdl, grid, dim3(256), 0, stream,
                            detail::exl3_mul1_moe_csr_prerot_fsk_kernel<BX2, R, PH, OutT>,
                            X_had_use, weights, csr, Y, partial_ptr, K, N, SK, 1,
                            epilogue, epilogue_param, inv_ep_param, post_had, l2_evict_first);
                    } else {
                        const dim3 grid(n_chunks, csr.max_active, SK);
                        cudaError_t e1 = detail::launch_exl3_kernel(
                            enable_pdl, grid, dim3(256), 0, stream,
                            detail::exl3_mul1_moe_csr_prerot_kernel<BX2, R, true, false, OutT>,
                            X_had_use, weights, csr, nullptr, partial_ptr, K, N, SK, 1,
                            Exl3Epilogue::NONE, epilogue_param, inv_ep_param, detail::Exl3PostHadDesc{}, l2_evict_first);
                        if (e1 != cudaSuccess) return e1;
                        if (detail::optc_exl3_moe_reduce_4warp_enabled(ctrl.moe_reduce_4warp)) {
                            const dim3 rgrid((n_chunks * csr.max_active + 3) >> 2);
                            return detail::launch_exl3_kernel(
                                enable_pdl, rgrid, dim3(128), 0, stream,
                                detail::exl3_mul1_moe_csr_reduce_had_4warp_kernel<OutT>,
                                partial_ptr, weights, csr, Y, N, SK,
                                epilogue, epilogue_param, inv_ep_param, post_had);
                        }
                        const dim3 rgrid(n_chunks, csr.max_active);
                        return detail::launch_exl3_kernel(
                            enable_pdl, rgrid, dim3(32), 0, stream,
                            detail::exl3_mul1_moe_csr_reduce_had_kernel<OutT>,
                            partial_ptr, weights, csr, Y, N, SK,
                            epilogue, epilogue_param, inv_ep_param, post_had);
                    }
                }
            };

            if (post_had.enabled) {
                if (use_rows8)  return launch_prerot(std::integral_constant<int, 8>{},  std::true_type{});
                if (use_rows32) return launch_prerot(std::integral_constant<int, 32>{}, std::true_type{});
                return launch_prerot(std::integral_constant<int, 16>{}, std::true_type{});
            } else {
                if (use_rows8)  return launch_prerot(std::integral_constant<int, 8>{},  std::false_type{});
                if (use_rows32) return launch_prerot(std::integral_constant<int, 32>{}, std::false_type{});
                return launch_prerot(std::integral_constant<int, 16>{}, std::false_type{});
            }
        });
    }

    // Cooperative CTA-shared input-had_128 path (T=1..4 hot path: 1 launch, WN=2 x WK=4 x WNT=4, DSMEM Cluster/FSK SK).
    float* partial_ptr = (ws_base != nullptr && ws_rem >= 256ULL) ? reinterpret_cast<float*>(ws_base) : nullptr;
    const int SK = plan_probe.sk;
    const bool use_coop_fsk = moe_csr_fsk_en && (SK > 1) && !plan_probe.use_cluster &&
                              (partial_ptr != nullptr) &&
                              (static_cast<int64_t>(n_chunks) * csr.max_active <= detail::kExl3MoeFskMaxCounters);

    return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
        constexpr int BX2 = decltype(tag)::value;
        auto launch_coop = [&](auto ph_tag) -> cudaError_t {
            constexpr bool PH = decltype(ph_tag)::value;
            if (plan_probe.use_cluster && SK > 1) {
                const dim3 grid(n_chunks * SK, csr.max_active, 1);
                return detail::launch_exl3_cluster_kernel(
                    enable_pdl, SK, grid, dim3(256), coop_smem, stream,
                    detail::exl3_mul1_moe_csr_coop_cluster_kernel<BX2, 4, PH, InT, OutT>,
                    X, weights, csr, Y, K, N, SK,
                    epilogue, epilogue_param, inv_ep_param, post_had, l2_evict_first);
            } else if (SK == 1) {
                const dim3 grid(n_chunks, csr.max_active, 1);
                return detail::launch_exl3_kernel(
                    enable_pdl, grid, dim3(256), coop_smem, stream,
                    detail::exl3_mul1_moe_csr_coop_kernel<BX2, 4, false, PH, InT, OutT>,
                    X, weights, csr, Y, nullptr, K, N, 1,
                    epilogue, epilogue_param, inv_ep_param, post_had, l2_evict_first);
            } else if (use_coop_fsk) {
                const dim3 grid(n_chunks, csr.max_active, SK);
                return detail::launch_exl3_kernel(
                    enable_pdl, grid, dim3(256), coop_smem, stream,
                    detail::exl3_mul1_moe_csr_coop_fsk_kernel<BX2, 4, PH, InT, OutT>,
                    X, weights, csr, Y, partial_ptr, K, N, SK,
                    epilogue, epilogue_param, inv_ep_param, post_had, l2_evict_first);
            } else {
                const dim3 grid(n_chunks, csr.max_active, SK);
                cudaError_t e1 = detail::launch_exl3_kernel(
                    enable_pdl, grid, dim3(256), coop_smem, stream,
                    detail::exl3_mul1_moe_csr_coop_kernel<BX2, 4, true, false, InT, OutT>,
                    X, weights, csr, nullptr, partial_ptr, K, N, SK,
                    Exl3Epilogue::NONE, epilogue_param, inv_ep_param, detail::Exl3PostHadDesc{}, l2_evict_first);
                if (e1 != cudaSuccess) return e1;
                if (detail::optc_exl3_moe_reduce_4warp_enabled(ctrl.moe_reduce_4warp)) {
                    const dim3 rgrid((n_chunks * csr.max_active + 3) >> 2);
                    return detail::launch_exl3_kernel(
                        enable_pdl, rgrid, dim3(128), 0, stream,
                        detail::exl3_mul1_moe_csr_reduce_had_4warp_kernel<OutT>,
                        partial_ptr, weights, csr, Y, N, SK,
                        epilogue, epilogue_param, inv_ep_param, post_had);
                }
                const dim3 rgrid(n_chunks, csr.max_active);
                return detail::launch_exl3_kernel(
                    enable_pdl, rgrid, dim3(32), 0, stream,
                    detail::exl3_mul1_moe_csr_reduce_had_kernel<OutT>,
                    partial_ptr, weights, csr, Y, N, SK,
                    epilogue, epilogue_param, inv_ep_param, post_had);
            }
        };
        if (post_had.enabled) return launch_coop(std::true_type{});
        return launch_coop(std::false_type{});
    });
}

// ============================================================================
// 4B. Wave F1-A2: Fused Dual-Bank Routed MoE `gate + up + SwiGLU` (+ Optional POST_HAD / out_row_amax)
// ============================================================================
// Computes `Y = silu(X @ gate_weights) * (X @ up_weights)` (with independent `suh/svh`, identical `bits_x2`),
// optionally fused with `next_suh_weights` (`experts_down.suh`) + `had_128` (`POST_HAD`) and `out_row_amax`:
//   - T=1..4 (`gu_coop` / `gu_coop_cluster`): 1 single launch! Reads X once, 4 warps gate + 4 warps up,
//     Cluster-SK `SK=4` at K>=2560, computes SwiGLU + POST_HAD in registers (eliminates 5 launches/layer!).
//   - B=8/16, SAM T=32/64 (`input_had_dual` + `gu_prerot` / `gu_prerot_cluster`): flat-slot dual WHT (0 Zipf
//     stragglers) + 3-CTA/SM `ROWS=8` dual-bank streaming core (eliminates 2nd GEMM + SwiGLU + down input_had!).
//   - Prefill T=512..2048 (`input_had_i8_dual` [unwindowed or L2-hot tile-windowed] + `gu_i8tc_bm64`):
//     2-CTA/SM `<=48 KB` SMEM pure INT8-TC dual-phase kernel holding FP16 gate in SMEM, zero gate/up HBM traffic!
namespace detail {

__device__ __forceinline__ float silu_mul_f32(float g, float u) {
    return (g / (1.0f + __expf(-g))) * u;
}

// Flat-slot Zipf-balanced dual-bank FP16 pre-rotation: reads X[tok, ch*128] ONCE -> X_had_gate & X_had_up!
// Grid: (K/128, ceil(max_slots / 4)), Block: 128 (4 warps/CTA, 0 B SMEM, PDL-safe).
template <typename InT>
__global__ __launch_bounds__(128)
void exl3_moe_csr_input_had_dual_kernel(
    const InT*        __restrict__ X,
    Exl3ExpertWeights              gate_w,
    Exl3ExpertWeights              up_w,
    Exl3MoeCsrDesc                 csr,
    half*             __restrict__ X_had_g,
    half*             __restrict__ X_had_u,
    const int                      K
) {
    pdl_wait();
    const int U = *csr.d_u_active;
    if (U <= 0) {
        pdl_trigger();
        return;
    }

    const int p_start = csr.tok_offsets[0];
    const int p_end   = csr.tok_offsets[U];
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int local_p = blockIdx.y * 4 + warp;
    const int p       = p_start + local_p;
    if (p >= p_end) {
        pdl_trigger();
        return;
    }

    int lo = 0;
    int hi = U;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (csr.tok_offsets[mid + 1] <= p) lo = mid + 1;
        else hi = mid;
    }
    const int u  = lo;
    const int e  = csr.active_exp[u];
    const int ch = blockIdx.x;
    const int in_row = (csr.tok_ids != nullptr) ? csr.tok_ids[p] : p;

    float x0, x1, x2, x3;
    load4_f32(X + static_cast<size_t>(in_row) * K + ch * 128, lane, x0, x1, x2, x3);

    const half* suh_g = get_expert_suh(gate_w, e, K);
    float g0 = x0, g1 = x1, g2 = x2, g3 = x3;
    if (suh_g != nullptr) {
        float s0, s1, s2, s3;
        load4_f32(suh_g + ch * 128, lane, s0, s1, s2, s3);
        g0 *= s0; g1 *= s1; g2 *= s2; g3 *= s3;
    }
    had_128_warp_f32(g0, g1, g2, g3, lane, kHad128Scale);
    store4_from_f32(X_had_g + static_cast<size_t>(p) * K + ch * 128, lane, g0, g1, g2, g3);

    const half* suh_u = get_expert_suh(up_w, e, K);
    float u0 = x0, u1 = x1, u2 = x2, u3 = x3;
    if (suh_u != nullptr) {
        float s0, s1, s2, s3;
        load4_f32(suh_u + ch * 128, lane, s0, s1, s2, s3);
        u0 *= s0; u1 *= s1; u2 *= s2; u3 *= s3;
    }
    had_128_warp_f32(u0, u1, u2, u3, lane, kHad128Scale);
    store4_from_f32(X_had_u + static_cast<size_t>(p) * K + ch * 128, lane, u0, u1, u2, u3);
    pdl_trigger();
}

// PR #64 Lever 4b (`OPTC_EXL3_DECODE_INPUT_HAD_WIDE`): Decode-only (`max_slots <= 160`, T <= 16, < 0.5 MB L2-hot)
// 1-wave flat-slot dual-bank FP16 pre-rotation (`gate` + `up`). Cuts 400 CTAs -> 160 CTAs (1 full RTX 5090 wave)
// and executes the CSR binary search ONCE per CTA instead of 20x redundantly across `ch` CTAs.
// Strictly honors Dead-Ends #26 & #40 (NEVER used for prefill T > 16!).
template <typename InT>
__global__ __launch_bounds__(256)
void exl3_moe_csr_input_had_dual_dec_kernel(
    const InT*        __restrict__ X,
    Exl3ExpertWeights              gate_w,
    Exl3ExpertWeights              up_w,
    Exl3MoeCsrDesc                 csr,
    half*             __restrict__ X_had_g,
    half*             __restrict__ X_had_u,
    const int                      K,
    const int                      ch_per_cta
) {
    pdl_wait();
    const int U = *csr.d_u_active;
    if (U <= 0) {
        pdl_trigger();
        return;
    }
    const int p_start = csr.tok_offsets[0];
    const int p_end   = csr.tok_offsets[U];
    const int p       = p_start + static_cast<int>(blockIdx.y);
    if (p >= p_end) {
        pdl_trigger();
        return;
    }
    const int n_ch   = K >> 7;
    const int ch_beg = static_cast<int>(blockIdx.x) * ch_per_cta;
    const int ch_end = min(n_ch, ch_beg + ch_per_cta);
    if (ch_beg >= ch_end) {
        pdl_trigger();
        return;
    }

    int lo = 0;
    int hi = U;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (csr.tok_offsets[mid + 1] <= p) lo = mid + 1;
        else hi = mid;
    }
    const int e      = csr.active_exp[lo];
    const int in_row = (csr.tok_ids != nullptr) ? csr.tok_ids[p] : p;
    const half* const suh_g = get_expert_suh(gate_w, e, K);
    const half* const suh_u = get_expert_suh(up_w,   e, K);
    const InT*  const x_row = X + static_cast<size_t>(in_row) * K;
    half*       const yg    = X_had_g + static_cast<size_t>(p) * K;
    half*       const yu    = X_had_u + static_cast<size_t>(p) * K;

    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int n_warps = static_cast<int>(blockDim.x) >> 5;

    for (int ch = ch_beg + warp; ch < ch_end; ch += n_warps) {
        float x0, x1, x2, x3;
        load4_f32(x_row + ch * 128, lane, x0, x1, x2, x3);

        float g0 = x0, g1 = x1, g2 = x2, g3 = x3;
        if (suh_g != nullptr) {
            float s0, s1, s2, s3;
            load4_f32(suh_g + ch * 128, lane, s0, s1, s2, s3);
            g0 *= s0; g1 *= s1; g2 *= s2; g3 *= s3;
        }
        had_128_warp_f32(g0, g1, g2, g3, lane, kHad128Scale);
        store4_from_f32(yg + ch * 128, lane, g0, g1, g2, g3);

        float u0 = x0, u1 = x1, u2 = x2, u3 = x3;
        if (suh_u != nullptr) {
            float s0, s1, s2, s3;
            load4_f32(suh_u + ch * 128, lane, s0, s1, s2, s3);
            u0 *= s0; u1 *= s1; u2 *= s2; u3 *= s3;
        }
        had_128_warp_f32(u0, u1, u2, u3, lane, kHad128Scale);
        store4_from_f32(yu + ch * 128, lane, u0, u1, u2, u3);
    }
    pdl_trigger();
}

// Wave F2-A3: Flat-p Contiguous-Window Single-X-Read Dual-Bank INT8 Pre-Rotation (`gate` + `up`, 1-2 balanced L2-hot windows!).
// Reads X[tok, :] ONCE per slot, writes compact L2-hot `X_q_g_win[p - p_win_beg, K]` & `X_q_u_win[p - p_win_beg, K]`!
// Grid: (ceil(split_rows / 2)), Block: 64 (2 warps/CTA, 4*K*2 B SMEM, ZERO wasted CTAs!).
template <typename InT>
__global__ __launch_bounds__(64)
void exl3_moe_csr_input_had_i8_dual_win_kernel(
    const InT*         __restrict__ X,
    Exl3ExpertWeights               gate_w,
    Exl3ExpertWeights               up_w,
    Exl3MoeCsrDesc                  csr,
    const int32_t*     __restrict__ d_win_p_bounds, // [p_win_beg, p_win_end]
    int8_t*            __restrict__ X_q_g_win,
    float*             __restrict__ scale_g,
    int8_t*            __restrict__ X_q_u_win,
    float*             __restrict__ scale_u,
    const int                       K
) {
    pdl_wait();
    const int U = *csr.d_u_active;
    if (U <= 0) {
        pdl_trigger();
        return;
    }
    const int p_win_beg = d_win_p_bounds[0];
    const int p_win_end = d_win_p_bounds[1];
    const int warp      = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;
    const int local_row = blockIdx.x * 2 + warp;
    const int p         = p_win_beg + local_row;
    if (p >= p_win_end) {
        pdl_trigger();
        return;
    }

    int lo = 0;
    int hi = U;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (csr.tok_offsets[mid + 1] <= p) lo = mid + 1;
        else hi = mid;
    }
    const int u       = lo;
    const int p_start = csr.tok_offsets[0];

    extern __shared__ half s_xh_dual_dyn[];
    half* const sh_g = s_xh_dual_dyn + static_cast<size_t>(warp * 2) * K;
    half* const sh_u = sh_g + K;

    const int e    = csr.active_exp[u];
    const int n_ch = K >> 7;
    const int k_u4 = K >> 3;
    const half* const suh_g = get_expert_suh(gate_w, e, K);
    const half* const suh_u = get_expert_suh(up_w,   e, K);
    const int tok = (csr.tok_ids != nullptr) ? csr.tok_ids[p] : p;
    const InT* const x_row = X + static_cast<size_t>(tok) * K;

    half2 hmax_g = __float2half2_rn(0.0f);
    half2 hmax_u = __float2half2_rn(0.0f);
    for (int ch = 0; ch < n_ch; ++ch) {
        float x0, x1, x2, x3;
        load4_f32(x_row + ch * 128, lane, x0, x1, x2, x3);

        float g0 = x0, g1 = x1, g2 = x2, g3 = x3;
        if (suh_g != nullptr) {
            float s0, s1, s2, s3;
            load4_f32(suh_g + ch * 128, lane, s0, s1, s2, s3);
            g0 *= s0; g1 *= s1; g2 *= s2; g3 *= s3;
        }
        had_128_warp_f32(g0, g1, g2, g3, lane, kHad128Scale);
        const half2 gh01 = __floats2half2_rn(g0, g1);
        const half2 gh23 = __floats2half2_rn(g2, g3);
        hmax_g = __hmax2(hmax_g, __habs2(gh01));
        hmax_g = __hmax2(hmax_g, __habs2(gh23));
        uint2 rawg;
        rawg.x = *reinterpret_cast<const uint32_t*>(&gh01);
        rawg.y = *reinterpret_cast<const uint32_t*>(&gh23);
        reinterpret_cast<uint2*>(sh_g + ch * 128)[lane] = rawg;

        float u0 = x0, u1 = x1, u2 = x2, u3 = x3;
        if (suh_u != nullptr) {
            float s0, s1, s2, s3;
            load4_f32(suh_u + ch * 128, lane, s0, s1, s2, s3);
            u0 *= s0; u1 *= s1; u2 *= s2; u3 *= s3;
        }
        had_128_warp_f32(u0, u1, u2, u3, lane, kHad128Scale);
        const half2 uh01 = __floats2half2_rn(u0, u1);
        const half2 uh23 = __floats2half2_rn(u2, u3);
        hmax_u = __hmax2(hmax_u, __habs2(uh01));
        hmax_u = __hmax2(hmax_u, __habs2(uh23));
        uint2 rawu;
        rawu.x = *reinterpret_cast<const uint32_t*>(&uh01);
        rawu.y = *reinterpret_cast<const uint32_t*>(&uh23);
        reinterpret_cast<uint2*>(sh_u + ch * 128)[lane] = rawu;
    }

    float am_g = fmaxf(__low2float(hmax_g), __high2float(hmax_g));
    float am_u = fmaxf(__low2float(hmax_u), __high2float(hmax_u));
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        am_g = fmaxf(am_g, __shfl_xor_sync(0xffffffffu, am_g, d));
        am_u = fmaxf(am_u, __shfl_xor_sync(0xffffffffu, am_u, d));
    }
    __syncwarp();

    const int local_p = p - p_start;
    if (lane == 0) {
        scale_g[local_p] = am_g * (1.0f / 127.0f);
        scale_u[local_p] = am_u * (1.0f / 127.0f);
    }
    const float inv_g = (am_g > 0.0f) ? (127.0f / am_g) : 0.0f;
    const float inv_u = (am_u > 0.0f) ? (127.0f / am_u) : 0.0f;

    const int dst_row = local_row;
    const uint4* const sh_g_u4 = reinterpret_cast<const uint4*>(sh_g);
    const uint4* const sh_u_u4 = reinterpret_cast<const uint4*>(sh_u);
    uint2* const dst_g = reinterpret_cast<uint2*>(X_q_g_win + static_cast<size_t>(dst_row) * K);
    uint2* const dst_u = reinterpret_cast<uint2*>(X_q_u_win + static_cast<size_t>(dst_row) * K);
    for (int c = lane; c < k_u4; c += 32) {
        const uint4 rg = sh_g_u4[c];
        uint2 qg;
        qg.x = quant4_h2_to_i8_u32(rg.x, rg.y, inv_g, true);
        qg.y = quant4_h2_to_i8_u32(rg.z, rg.w, inv_g, true);
        dst_g[c] = qg;

        const uint4 ru = sh_u_u4[c];
        uint2 qu;
        qu.x = quant4_h2_to_i8_u32(ru.x, ru.y, inv_u, true);
        qu.y = quant4_h2_to_i8_u32(ru.z, ru.w, inv_u, true);
        dst_u[c] = qu;
    }
    pdl_trigger();
}

// HBM Split-K reducer for dual-bank `gate + up + SwiGLU (+ POST_HAD)` (4 warps/CTA -> 4x faster on hot experts!).
template <typename OutT>
__global__ __launch_bounds__(128)
void exl3_mul1_moe_csr_gu_reduce_had_kernel(
    const float*      __restrict__ partials, // [2, total_slots, N/128, SK, 128]
    Exl3ExpertWeights              gate_w,
    Exl3ExpertWeights              up_w,
    Exl3MoeCsrDesc                 csr,
    OutT*             __restrict__ Y,
    const size_t                   bank_stride_f32,
    const int                      N,
    const int                      SK,
    const Exl3PostHadDesc          post_had
) {
    pdl_wait();
    const int u = blockIdx.y;
    if (u >= *csr.d_u_active) {
        pdl_trigger();
        return;
    }
    const int off0 = csr.tok_offsets[u];
    const int off1 = csr.tok_offsets[u + 1];
    if (off0 >= off1) {
        pdl_trigger();
        return;
    }

    const int nb       = blockIdx.x;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int n_chunks = N >> 7;
    const int e        = csr.active_exp[u];

    const half* svh_g = get_expert_svh(gate_w, e, N);
    const half* svh_u = get_expert_svh(up_w,   e, N);
    float sg0 = 1.0f, sg1 = 1.0f, sg2 = 1.0f, sg3 = 1.0f;
    float su0 = 1.0f, su1 = 1.0f, su2 = 1.0f, su3 = 1.0f;
    if (svh_g != nullptr) load4_f32(svh_g + nb * 128, lane, sg0, sg1, sg2, sg3);
    if (svh_u != nullptr) load4_f32(svh_u + nb * 128, lane, su0, su1, su2, su3);

    for (int p = off0 + warp; p < off1; p += 4) {
        const size_t base_off = ((static_cast<size_t>(p) * n_chunks + nb) * SK) * 128ULL;
        const float4* src_g = reinterpret_cast<const float4*>(partials + base_off);
        const float4* src_u = reinterpret_cast<const float4*>(partials + bank_stride_f32 + base_off);
        float4 gs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 us = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int sk = 0; sk < SK; ++sk) {
            const float4 vg = src_g[sk * 32 + lane];
            const float4 vu = src_u[sk * 32 + lane];
            gs.x += vg.x; gs.y += vg.y; gs.z += vg.z; gs.w += vg.w;
            us.x += vu.x; us.y += vu.y; us.z += vu.z; us.w += vu.w;
        }
        had_128_warp_f32(gs.x, gs.y, gs.z, gs.w, lane, kHad128Scale);
        had_128_warp_f32(us.x, us.y, us.z, us.w, lane, kHad128Scale);
        if (svh_g != nullptr) { gs.x *= sg0; gs.y *= sg1; gs.z *= sg2; gs.w *= sg3; }
        if (svh_u != nullptr) { us.x *= su0; us.y *= su1; us.z *= su2; us.w *= su3; }
        float4 out;
        out.x = silu_mul_f32(gs.x, us.x);
        out.y = silu_mul_f32(gs.y, us.y);
        out.z = silu_mul_f32(gs.z, us.z);
        out.w = silu_mul_f32(gs.w, us.w);
        apply_moe_post_had4_f32(out.x, out.y, out.z, out.w, post_had, e, N, nb, lane);
        const int out_row = (csr.out_row_ids != nullptr) ? csr.out_row_ids[p] : p;
        store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, out.x, out.y, out.z, out.w);
    }
    pdl_trigger();
}

// Fused Dual-Bank Cooperative CTA-shared input-had_128 MoE `gate + up + SwiGLU (+ POST_HAD)` body (`T=1..4`).
// 256 threads = 8 warps: `bank = warp >> 2` (0=gate, 1=up), `wk = (warp >> 1) & 1` (WK=2), `wn = warp & 1` (WN=2, WNT=4).
template <int BITS_X2, int GR, bool IS_CLUSTER, bool SPLIT_K, bool POST_HAD, typename InT, typename OutT, bool FUSED_SK = false>
__device__ __forceinline__ void exl3_mul1_moe_csr_gu_coop_body(
    const InT*        __restrict__ X,
    Exl3ExpertWeights              gate_w,
    Exl3ExpertWeights              up_w,
    Exl3MoeCsrDesc                 csr,
    OutT*             __restrict__ Y,
    float*            __restrict__ partials,
    const size_t                   bank_stride_f32,
    const int                      K,
    const int                      N,
    const int                      SK,
    const Exl3PostHadDesc          post_had,
    const bool                     l2_evict_first = false
) {
    static_assert(GR == 4, "gu_coop MoE uses GR=4");
    static_assert(!(IS_CLUSTER && SPLIT_K), "IS_CLUSTER cannot combine with HBM SPLIT_K");

    pdl_wait();

    const int u = blockIdx.y;
    if (u >= *csr.d_u_active) {
        pdl_trigger();
        return;
    }
    const int off0 = csr.tok_offsets[u];
    const int off1 = csr.tok_offsets[u + 1];
    const int m_u  = off1 - off0;
    if (m_u <= 0) {
        pdl_trigger();
        return;
    }

    const int32_t* const tok_ids_ptr     = csr.tok_ids;
    const int32_t* const out_row_ids_ptr = csr.out_row_ids;

    constexpr int WK       = 2;
    constexpr int WNT      = 4;
    constexpr int kTileU32 = 4 * BITS_X2;
    constexpr int kTileU16 = 8 * BITS_X2;
    constexpr int kWarpU4  = WNT * BITS_X2;
    constexpr int STAGES   = (BITS_X2 <= 8) ? 4 : 3;
    constexpr size_t kStageBytes = 8ULL * STAGES * kWarpU4 * sizeof(uint4);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bank = warp >> 2;        // 0 = gate, 1 = up
    const int wk   = (warp >> 1) & 1;  // 0..1
    const int wn   = warp & 1;         // 0..1
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int nb     = IS_CLUSTER ? (blockIdx.x / SK) : blockIdx.x;
    const int sk     = IS_CLUSTER ? (blockIdx.x % SK) : (SPLIT_K ? blockIdx.z : 0);
    const int sk_eff = (IS_CLUSTER || SPLIT_K) ? SK : 1;
    const int e      = csr.active_exp[u];

    const int n_tiles  = N >> 4;
    const int k_slices = K >> 4;
    const int n_chunks = N >> 7;
    const size_t default_stride_u16 = static_cast<size_t>(k_slices) * n_tiles * kTileU16;
    const uint16_t* const trellis_e = (bank == 0)
        ? get_expert_trellis(gate_w, e, default_stride_u16)
        : get_expert_trellis(up_w,   e, default_stride_u16);

    const int sk_beg = (k_slices * sk) / sk_eff;
    const int sk_end = (k_slices * (sk + 1)) / sk_eff;
    const int sk_len = sk_end - sk_beg;

    const int chunk = (sk_len + WK - 1) / WK;
    const int ks0   = sk_beg + wk * chunk;
    const int myn   = max(0, min(chunk, sk_end - ks0));

    const int ch_beg = sk_beg >> 3;
    const int ch_end = (sk_end + 7) >> 3;
    const int n_ch   = ch_end - ch_beg;

    extern __shared__ uint4 s_dyn[];
    uint4* sh_stage = s_dyn;
    half*  sh_xh_g  = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(s_dyn) + kStageBytes);
    half*  sh_xh_u  = sh_xh_g + static_cast<size_t>(GR) * static_cast<size_t>(n_ch) * 128ULL;
    float* sh_red   = reinterpret_cast<float*>(s_dyn); // [4 * GR][132] = 8,448 B

    const DqLaneMeta<BITS_X2> dq_meta(lane);
    const size_t slice_stride_u4 = static_cast<size_t>(n_tiles) * BITS_X2;
    const uint4* g_base_u4 = reinterpret_cast<const uint4*>(
        trellis_e + (static_cast<size_t>(ks0) * n_tiles + nb * 8 + wn * WNT) * kTileU16
    );
    (void)l2_evict_first; // Keep 0 B register spills in 8-warp dual gate+up loop

    for (int m_off = 0; m_off < m_u; m_off += GR) {
        if constexpr (!IS_CLUSTER) {
            if (m_off > 0) __syncthreads();
        }
        const int cur_m = min(GR, m_u - m_off);

        // 1. Issue prologue trellis loads for BOTH gate (warps 0..3) & up (warps 4..7)!
        #pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < myn) {
                const uint4* src = g_base_u4 + static_cast<size_t>(s) * slice_stride_u4;
                uint4* dst = sh_stage + (warp * STAGES + s) * kWarpU4;
                #pragma unroll
                for (int idx = lane; idx < kWarpU4; idx += 32) {
                    cp_async_cg_16_l2_256b(dst + idx, src + idx);
                }
            }
            cp_async_commit();
        }

        // 2. Cooperatively read X ONCE per (r, ch_i) and rotate for BOTH gate & up!
        const half* const suh_g = get_expert_suh(gate_w, e, K);
        const half* const suh_u = get_expert_suh(up_w,   e, K);
        const int total_jobs = cur_m * n_ch;
        for (int job = warp; job < total_jobs; job += 8) {
            const int r    = job / n_ch;
            const int ch_i = job - r * n_ch;
            const int ch   = ch_beg + ch_i;
            const int p_slot = off0 + m_off + r;
            const int in_row = (tok_ids_ptr != nullptr) ? tok_ids_ptr[p_slot] : p_slot;
            float x0, x1, x2, x3;
            load4_f32(X + static_cast<size_t>(in_row) * K + ch * 128, lane, x0, x1, x2, x3);

            float g0 = x0, g1 = x1, g2 = x2, g3 = x3;
            if (suh_g != nullptr) {
                float s0, s1, s2, s3;
                load4_f32(suh_g + ch * 128, lane, s0, s1, s2, s3);
                g0 *= s0; g1 *= s1; g2 *= s2; g3 *= s3;
            }
            had_128_warp_f32(g0, g1, g2, g3, lane, kHad128Scale);
            store4_from_f32(sh_xh_g + (r * n_ch + ch_i) * 128, lane, g0, g1, g2, g3);

            float u0 = x0, u1 = x1, u2 = x2, u3 = x3;
            if (suh_u != nullptr) {
                float s0, s1, s2, s3;
                load4_f32(suh_u + ch * 128, lane, s0, s1, s2, s3);
                u0 *= s0; u1 *= s1; u2 *= s2; u3 *= s3;
            }
            had_128_warp_f32(u0, u1, u2, u3, lane, kHad128Scale);
            store4_from_f32(sh_xh_u + (r * n_ch + ch_i) * 128, lane, u0, u1, u2, u3);
        }
        __syncthreads();

        float acc[WNT * 2][2];
        #pragma unroll
        for (int f = 0; f < WNT * 2; ++f) {
            acc[f][0] = 0.0f;
            acc[f][1] = 0.0f;
        }

        const bool r0_ok = (g < cur_m);
        const half* const my_sh_xh = (bank == 0) ? sh_xh_g : sh_xh_u;
        const uint32_t* xh_r0 = r0_ok ? reinterpret_cast<const uint32_t*>(my_sh_xh + g * n_ch * 128) : nullptr;

        int rd_stage = 0;
        int wr_stage = STAGES - 1;

        for (int i = 0; i < myn; ++i) {
            cp_async_wait<STAGES - 2>();
            __syncwarp();

            const int pf_i = i + (STAGES - 1);
            if (pf_i < myn) {
                const uint4* src = g_base_u4 + static_cast<size_t>(pf_i) * slice_stride_u4;
                uint4* dst = sh_stage + (warp * STAGES + wr_stage) * kWarpU4;
                #pragma unroll
                for (int idx = lane; idx < kWarpU4; idx += 32) {
                    cp_async_cg_16_l2_256b(dst + idx, src + idx);
                }
            }
            cp_async_commit();

            const int local_ks = (ks0 + i) - (ch_beg << 3);
            const int a_off = local_ks * 8 + t4;
            const uint32_t a0 = r0_ok ? xh_r0[a_off]     : 0u;
            const uint32_t a2 = r0_ok ? xh_r0[a_off + 4] : 0u;

            const uint32_t* tile_base = reinterpret_cast<const uint32_t*>(
                sh_stage + (warp * STAGES + rd_stage) * kWarpU4);

            #pragma unroll
            for (int ni = 0; ni < WNT; ++ni) {
                uint32_t b00, b01, b10, b11;
                dq8_mul1<BITS_X2>(tile_base + ni * kTileU32, dq_meta, b00, b01, b10, b11);
                mma_f16_m16n8k16_r8_f32(acc[ni * 2 + 0][0], acc[ni * 2 + 0][1], a0, a2, b00, b01);
                mma_f16_m16n8k16_r8_f32(acc[ni * 2 + 1][0], acc[ni * 2 + 1][1], a0, a2, b10, b11);
            }

            rd_stage = (rd_stage + 1 == STAGES) ? 0 : (rd_stage + 1);
            wr_stage = (wr_stage + 1 == STAGES) ? 0 : (wr_stage + 1);
        }

        cp_async_wait<0>();
        if constexpr (!(SPLIT_K && FUSED_SK)) {
            if (m_off + GR >= m_u) pdl_trigger();
        }
        __syncthreads();

        if (r0_ok) {
            #pragma unroll
            for (int f = 0; f < WNT * 2; ++f) {
                const int col = wn * 64 + f * 8 + t4 * 2;
                *reinterpret_cast<float2*>(sh_red + ((bank * WK + wk) * GR + g) * 132 + col) = make_float2(acc[f][0], acc[f][1]);
            }
        }
        __syncthreads();

        float4 gs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 us = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (warp < cur_m) {
            const float4 g0 = reinterpret_cast<const float4*>(sh_red + (0 * GR + warp) * 132)[lane];
            const float4 g1 = reinterpret_cast<const float4*>(sh_red + (1 * GR + warp) * 132)[lane];
            const float4 u0 = reinterpret_cast<const float4*>(sh_red + (2 * GR + warp) * 132)[lane];
            const float4 u1 = reinterpret_cast<const float4*>(sh_red + (3 * GR + warp) * 132)[lane];
            gs = make_float4(g0.x + g1.x, g0.y + g1.y, g0.z + g1.z, g0.w + g1.w);
            us = make_float4(u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w);
        }

        const int p_slot = off0 + m_off + warp;
        if constexpr (IS_CLUSTER) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            if (warp < cur_m) {
                reinterpret_cast<float4*>(sh_red + warp * 132)[lane]        = gs;
                reinterpret_cast<float4*>(sh_red + (GR + warp) * 132)[lane] = us;
            }
            cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
            cluster.sync();
            if (sk == 0 && warp < cur_m) {
                for (int r = 1; r < SK; ++r) {
                    const float4 pg = reinterpret_cast<const float4*>(cluster.map_shared_rank(sh_red + warp * 132, r))[lane];
                    const float4 pu = reinterpret_cast<const float4*>(cluster.map_shared_rank(sh_red + (GR + warp) * 132, r))[lane];
                    gs.x += pg.x; gs.y += pg.y; gs.z += pg.z; gs.w += pg.w;
                    us.x += pu.x; us.y += pu.y; us.z += pu.z; us.w += pu.w;
                }
            }
            cluster.sync();
            if (sk == 0 && warp < cur_m) {
                const half* const svh_g = get_expert_svh(gate_w, e, N);
                const half* const svh_u = get_expert_svh(up_w,   e, N);
                had_128_warp_f32(gs.x, gs.y, gs.z, gs.w, lane, kHad128Scale);
                had_128_warp_f32(us.x, us.y, us.z, us.w, lane, kHad128Scale);
                if (svh_g != nullptr) {
                    float s0, s1, s2, s3;
                    load4_f32(svh_g + nb * 128, lane, s0, s1, s2, s3);
                    gs.x *= s0; gs.y *= s1; gs.z *= s2; gs.w *= s3;
                }
                if (svh_u != nullptr) {
                    float s0, s1, s2, s3;
                    load4_f32(svh_u + nb * 128, lane, s0, s1, s2, s3);
                    us.x *= s0; us.y *= s1; us.z *= s2; us.w *= s3;
                }
                float4 out = make_float4(
                    silu_mul_f32(gs.x, us.x), silu_mul_f32(gs.y, us.y),
                    silu_mul_f32(gs.z, us.z), silu_mul_f32(gs.w, us.w));
                if constexpr (POST_HAD) {
                    apply_moe_post_had4_f32(out.x, out.y, out.z, out.w, post_had, e, N, nb, lane);
                }
                const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
                store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, out.x, out.y, out.z, out.w);
            }
#endif
        } else if (warp < cur_m) {
            if constexpr (SPLIT_K) {
                const size_t base_off = ((static_cast<size_t>(p_slot) * n_chunks + nb) * SK + sk) * 128ULL;
                if constexpr (FUSED_SK) {
                    exl3_st_global_cg_f4(partials + base_off + lane * 4, gs);
                    exl3_st_global_cg_f4(partials + bank_stride_f32 + base_off + lane * 4, us);
                } else {
                    reinterpret_cast<float4*>(partials + base_off)[lane]                  = gs;
                    reinterpret_cast<float4*>(partials + bank_stride_f32 + base_off)[lane] = us;
                }
            } else {
                const half* const svh_g = get_expert_svh(gate_w, e, N);
                const half* const svh_u = get_expert_svh(up_w,   e, N);
                had_128_warp_f32(gs.x, gs.y, gs.z, gs.w, lane, kHad128Scale);
                had_128_warp_f32(us.x, us.y, us.z, us.w, lane, kHad128Scale);
                if (svh_g != nullptr) {
                    float s0, s1, s2, s3;
                    load4_f32(svh_g + nb * 128, lane, s0, s1, s2, s3);
                    gs.x *= s0; gs.y *= s1; gs.z *= s2; gs.w *= s3;
                }
                if (svh_u != nullptr) {
                    float s0, s1, s2, s3;
                    load4_f32(svh_u + nb * 128, lane, s0, s1, s2, s3);
                    us.x *= s0; us.y *= s1; us.z *= s2; us.w *= s3;
                }
                float4 out = make_float4(
                    silu_mul_f32(gs.x, us.x), silu_mul_f32(gs.y, us.y),
                    silu_mul_f32(gs.z, us.z), silu_mul_f32(gs.w, us.w));
                if constexpr (POST_HAD) {
                    apply_moe_post_had4_f32(out.x, out.y, out.z, out.w, post_had, e, N, nb, lane);
                }
                const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
                store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, out.x, out.y, out.z, out.w);
            }
        }
    }

    if constexpr (SPLIT_K && FUSED_SK) {
        __syncthreads();
        __shared__ int s_is_last;
        if (tid == 0) {
            const int ctr_idx = u * n_chunks + nb;
            uint32_t* done_ptr = exl3_moe_fsk_counter_ptr(partials, ctr_idx);
            const uint32_t done = exl3_atomic_add_acq_rel_gpu(done_ptr, 1u) + 1u;
            const int last = (done == static_cast<uint32_t>(SK)) ? 1 : 0;
            if (last) exl3_st_release_gpu_u32(done_ptr, 0u);
            s_is_last = last;
        }
        __syncthreads();
        if (s_is_last) {
            const half* const svh_g = get_expert_svh(gate_w, e, N);
            const half* const svh_u = get_expert_svh(up_w,   e, N);
            float sg0 = 1.0f, sg1 = 1.0f, sg2 = 1.0f, sg3 = 1.0f;
            float su0 = 1.0f, su1 = 1.0f, su2 = 1.0f, su3 = 1.0f;
            if (svh_g != nullptr) load4_f32(svh_g + nb * 128, lane, sg0, sg1, sg2, sg3);
            if (svh_u != nullptr) load4_f32(svh_u + nb * 128, lane, su0, su1, su2, su3);
            for (int p = off0 + warp; p < off1; p += 8) {
                const size_t base_off = ((static_cast<size_t>(p) * n_chunks + nb) * SK) * 128ULL;
                const float* src_g = partials + base_off;
                const float* src_u = partials + bank_stride_f32 + base_off;
                float4 rgs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 rus = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int s = 0; s < SK; ++s) {
                    const float4 vg = exl3_ld_global_cg_f4(src_g + (s * 32 + lane) * 4);
                    const float4 vu = exl3_ld_global_cg_f4(src_u + (s * 32 + lane) * 4);
                    rgs.x += vg.x; rgs.y += vg.y; rgs.z += vg.z; rgs.w += vg.w;
                    rus.x += vu.x; rus.y += vu.y; rus.z += vu.z; rus.w += vu.w;
                }
                had_128_warp_f32(rgs.x, rgs.y, rgs.z, rgs.w, lane, kHad128Scale);
                had_128_warp_f32(rus.x, rus.y, rus.z, rus.w, lane, kHad128Scale);
                if (svh_g != nullptr) { rgs.x *= sg0; rgs.y *= sg1; rgs.z *= sg2; rgs.w *= sg3; }
                if (svh_u != nullptr) { rus.x *= su0; rus.y *= su1; rus.z *= su2; rus.w *= su3; }
                float4 out = make_float4(
                    silu_mul_f32(rgs.x, rus.x), silu_mul_f32(rgs.y, rus.y),
                    silu_mul_f32(rgs.z, rus.z), silu_mul_f32(rgs.w, rus.w));
                if constexpr (POST_HAD) {
                    apply_moe_post_had4_f32(out.x, out.y, out.z, out.w, post_had, e, N, nb, lane);
                }
                const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p] : p;
                store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, out.x, out.y, out.z, out.w);
            }
        }
        pdl_trigger();
    }
}

template <int BITS_X2, int GR, bool SPLIT_K, bool POST_HAD, typename InT, typename OutT>
__global__ __launch_bounds__(256, (BITS_X2 >= 3 && BITS_X2 <= 8) ? 3 : 2)
void exl3_mul1_moe_csr_gu_coop_kernel(
    const InT*        __restrict__ X,
    Exl3ExpertWeights              gate_w,
    Exl3ExpertWeights              up_w,
    Exl3MoeCsrDesc                 csr,
    OutT*             __restrict__ Y,
    float*            __restrict__ partials,
    const size_t                   bank_stride_f32,
    const int                      K,
    const int                      N,
    const int                      SK,
    const Exl3PostHadDesc          post_had,
    const bool                     l2_evict_first = false
) {
    exl3_mul1_moe_csr_gu_coop_body<BITS_X2, GR, false, SPLIT_K, POST_HAD, InT, OutT, false>(
        X, gate_w, up_w, csr, Y, partials, bank_stride_f32, K, N, SK, post_had, l2_evict_first);
}

template <int BITS_X2, int GR, bool POST_HAD, typename InT, typename OutT>
__global__ __launch_bounds__(256, (BITS_X2 >= 3 && BITS_X2 <= 8) ? 3 : 2)
void exl3_mul1_moe_csr_gu_coop_fsk_kernel(
    const InT*        __restrict__ X,
    Exl3ExpertWeights              gate_w,
    Exl3ExpertWeights              up_w,
    Exl3MoeCsrDesc                 csr,
    OutT*             __restrict__ Y,
    float*            __restrict__ partials,
    const size_t                   bank_stride_f32,
    const int                      K,
    const int                      N,
    const int                      SK,
    const Exl3PostHadDesc          post_had,
    const bool                     l2_evict_first = false
) {
    exl3_mul1_moe_csr_gu_coop_body<BITS_X2, GR, false, true, POST_HAD, InT, OutT, true>(
        X, gate_w, up_w, csr, Y, partials, bank_stride_f32, K, N, SK, post_had, l2_evict_first);
}

template <int BITS_X2, int GR, bool POST_HAD, typename InT, typename OutT>
__global__ __launch_bounds__(256, (BITS_X2 >= 3 && BITS_X2 <= 8) ? 3 : 2)
void exl3_mul1_moe_csr_gu_coop_cluster_kernel(
    const InT*        __restrict__ X,
    Exl3ExpertWeights              gate_w,
    Exl3ExpertWeights              up_w,
    Exl3MoeCsrDesc                 csr,
    OutT*             __restrict__ Y,
    const int                      K,
    const int                      N,
    const int                      SK,
    const Exl3PostHadDesc          post_had,
    const bool                     l2_evict_first = false
) {
    exl3_mul1_moe_csr_gu_coop_body<BITS_X2, GR, true, false, POST_HAD, InT, OutT, false>(
        X, gate_w, up_w, csr, Y, nullptr, 0ULL, K, N, SK, post_had, l2_evict_first);
}

// Fused Dual-Bank Pre-Rotated MoE `gate + up + SwiGLU (+ POST_HAD)` body (`B=8/16`, `SAM T=32/64`).
// 256 threads = 8 warps: `bank = warp >> 2` (0=gate, 1=up), `wk = (warp >> 1) & 1` (WK=2), `wn = warp & 1` (WN=2, WNT=4).
// Identical register/SMEM footprint to single-bank `prerot` -> `<= 80` regs (`3 CTAs/SM` at ROWS=8 for BX2=3..10)!
template <int BITS_X2, int ROWS, bool IS_CLUSTER, bool SPLIT_K, bool POST_HAD, typename OutT, bool FUSED_SK = false>
__device__ __forceinline__ void exl3_mul1_moe_csr_gu_prerot_body(
    const half*       __restrict__ X_had_g,
    const half*       __restrict__ X_had_u,
    Exl3ExpertWeights              gate_w,
    Exl3ExpertWeights              up_w,
    Exl3MoeCsrDesc                 csr,
    OutT*             __restrict__ Y,
    float*            __restrict__ partials,
    const size_t                   bank_stride_f32,
    const int                      K,
    const int                      N,
    const int                      SK,
    const int                      m_splits,
    const Exl3PostHadDesc          post_had,
    const bool                     l2_evict_first = false
) {
    static_assert(ROWS == 8 || ROWS == 16 || ROWS == 32, "gu_prerot MoE supports ROWS in {8, 16, 32}");
    static_assert(!(IS_CLUSTER && SPLIT_K), "IS_CLUSTER cannot combine with HBM SPLIT_K");

    pdl_wait();

    const int u = blockIdx.y;
    if (u >= *csr.d_u_active) {
        pdl_trigger();
        return;
    }
    const int off0 = csr.tok_offsets[u];
    const int off1 = csr.tok_offsets[u + 1];
    const int m_u  = off1 - off0;
    if (m_u <= 0) {
        pdl_trigger();
        return;
    }

    const int ms_eff = (IS_CLUSTER || SPLIT_K) ? 1 : m_splits;
    const int nb     = IS_CLUSTER ? (blockIdx.x / SK)
                                  : (SPLIT_K ? blockIdx.x : ((ms_eff == 1) ? blockIdx.x : (blockIdx.x / ms_eff)));
    const int mz     = (IS_CLUSTER || SPLIT_K || ms_eff == 1) ? 0 : (blockIdx.x - nb * ms_eff);
    const int sk     = IS_CLUSTER ? (blockIdx.x % SK) : (SPLIT_K ? blockIdx.z : 0);
    const int sk_eff = (IS_CLUSTER || SPLIT_K) ? SK : 1;

    const int m_off0 = mz * ROWS;
    if (m_off0 >= m_u) {
        pdl_trigger();
        return;
    }
    const int m_step = ms_eff * ROWS;
    const int32_t* const out_row_ids_ptr = csr.out_row_ids;

    constexpr int WK       = 2;
    constexpr int WNT      = 4;
    constexpr int MT       = (ROWS == 32) ? 2 : 1;
    constexpr int kTileU32 = 4 * BITS_X2;
    constexpr int kTileU16 = 8 * BITS_X2;
    constexpr int kWarpU4  = WNT * BITS_X2;
    constexpr int STAGES   = (BITS_X2 <= 8) ? 4 : 3;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bank = warp >> 2;        // 0 = gate, 1 = up
    const int wk   = (warp >> 1) & 1;  // 0..1
    const int wn   = warp & 1;         // 0..1
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int e        = csr.active_exp[u];
    const int n_tiles  = N >> 4;
    const int k_slices = K >> 4;
    const int n_chunks = N >> 7;
    const size_t default_stride_u16 = static_cast<size_t>(k_slices) * n_tiles * kTileU16;
    const uint16_t* const trellis_e = (bank == 0)
        ? get_expert_trellis(gate_w, e, default_stride_u16)
        : get_expert_trellis(up_w,   e, default_stride_u16);

    const int sk_beg = (k_slices * sk) / sk_eff;
    const int sk_end = (k_slices * (sk + 1)) / sk_eff;
    const int sk_len = sk_end - sk_beg;

    const int chunk = (sk_len + WK - 1) / WK;
    const int ks0   = sk_beg + wk * chunk;
    const int myn   = max(0, min(chunk, sk_end - ks0));

    union alignas(16) ShMem {
        uint4 stage[8][STAGES][kWarpU4];
        float red[2][WK][8][132]; // 16,896 B (exact match to single-bank prerot!)
    };
    __shared__ ShMem sh;

    const DqLaneMeta<BITS_X2> dq_meta(lane);
    const int slice_stride_u4 = n_tiles * BITS_X2;
    const uint4* g_base_u4 = reinterpret_cast<const uint4*>(
        trellis_e + (static_cast<size_t>(ks0) * n_tiles + nb * 8 + wn * WNT) * kTileU16
    );
    (void)l2_evict_first; // Keep 0 B register spills in 8-warp dual gate+up loop
    const uint32_t* A_h2 = reinterpret_cast<const uint32_t*>((bank == 0) ? X_had_g : X_had_u);
    const int a_row_stride_h2 = K >> 1;

    for (int m_off = m_off0; m_off < m_u; m_off += m_step) {
        if constexpr (!IS_CLUSTER) {
            if (m_off > m_off0) __syncthreads();
        }
        const int cur_m = min(ROWS, m_u - m_off);
        const bool do_mt1 = (ROWS == 32) && (cur_m > 16);

        float acc_lo[MT][WNT * 2][2];
        float acc_hi[(ROWS == 8) ? 1 : MT][(ROWS == 8) ? 1 : (WNT * 2)][2];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            #pragma unroll
            for (int f = 0; f < WNT * 2; ++f) {
                acc_lo[mt][f][0] = 0.0f; acc_lo[mt][f][1] = 0.0f;
                if constexpr (ROWS > 8) {
                    acc_hi[mt][f][0] = 0.0f; acc_hi[mt][f][1] = 0.0f;
                }
            }
        }

        const int p_base = off0 + m_off;
        const bool r0_ok = (g < cur_m);
        const uint32_t* A_r0 = r0_ok ? (A_h2 + static_cast<size_t>(p_base + g) * a_row_stride_h2) : nullptr;
        const bool r1_ok = (ROWS > 8) && ((g + 8) < cur_m);
        const uint32_t* A_r1 = (ROWS > 8 && r1_ok) ? (A_h2 + static_cast<size_t>(p_base + g + 8) * a_row_stride_h2) : nullptr;
        const bool r2_ok = (ROWS == 32) && ((g + 16) < cur_m);
        const bool r3_ok = (ROWS == 32) && ((g + 24) < cur_m);
        const uint32_t* A_r2 = (ROWS == 32 && r2_ok) ? (A_h2 + static_cast<size_t>(p_base + g + 16) * a_row_stride_h2) : nullptr;
        const uint32_t* A_r3 = (ROWS == 32 && r3_ok) ? (A_h2 + static_cast<size_t>(p_base + g + 24) * a_row_stride_h2) : nullptr;

        #pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < myn) {
                const uint4* src = g_base_u4 + s * slice_stride_u4;
                uint4* dst = sh.stage[warp][s];
                #pragma unroll
                for (int idx = lane; idx < kWarpU4; idx += 32) {
                    cp_async_cg_16_l2_256b(dst + idx, src + idx);
                }
            }
            cp_async_commit();
        }

        int rd_stage = 0;
        int wr_stage = STAGES - 1;

        for (int i = 0; i < myn; ++i) {
            cp_async_wait<STAGES - 2>();
            __syncwarp();

            const int pf_i = i + (STAGES - 1);
            if (pf_i < myn) {
                const uint4* src = g_base_u4 + pf_i * slice_stride_u4;
                uint4* dst = sh.stage[warp][wr_stage];
                #pragma unroll
                for (int idx = lane; idx < kWarpU4; idx += 32) {
                    cp_async_cg_16_l2_256b(dst + idx, src + idx);
                }
            }
            cp_async_commit();

            const int a_col = (ks0 + i) * 8 + t4;
            const uint32_t a0 = r0_ok ? A_r0[a_col]     : 0u;
            const uint32_t a2 = r0_ok ? A_r0[a_col + 4] : 0u;
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (ROWS > 8) {
                a1 = r1_ok ? A_r1[a_col]     : 0u;
                a3 = r1_ok ? A_r1[a_col + 4] : 0u;
            }
            uint32_t b_a0 = 0u, b_a1 = 0u, b_a2 = 0u, b_a3 = 0u;
            if constexpr (ROWS == 32) {
                if (do_mt1) {
                    b_a0 = r2_ok ? A_r2[a_col]     : 0u;
                    b_a2 = r2_ok ? A_r2[a_col + 4] : 0u;
                    b_a1 = r3_ok ? A_r3[a_col]     : 0u;
                    b_a3 = r3_ok ? A_r3[a_col + 4] : 0u;
                }
            }

            const uint32_t* tile_base = reinterpret_cast<const uint32_t*>(sh.stage[warp][rd_stage]);

            #pragma unroll
            for (int ni = 0; ni < WNT; ++ni) {
                uint32_t b00, b01, b10, b11;
                dq8_mul1<BITS_X2>(tile_base + ni * kTileU32, dq_meta, b00, b01, b10, b11);
                if constexpr (ROWS == 8) {
                    mma_f16_m16n8k16_r8_f32(acc_lo[0][ni * 2 + 0][0], acc_lo[0][ni * 2 + 0][1], a0, a2, b00, b01);
                    mma_f16_m16n8k16_r8_f32(acc_lo[0][ni * 2 + 1][0], acc_lo[0][ni * 2 + 1][1], a0, a2, b10, b11);
                } else {
                    mma_f16_m16n8k16_f32(acc_lo[0][ni * 2 + 0][0], acc_lo[0][ni * 2 + 0][1],
                                         acc_hi[0][ni * 2 + 0][0], acc_hi[0][ni * 2 + 0][1],
                                         a0, a1, a2, a3, b00, b01);
                    mma_f16_m16n8k16_f32(acc_lo[0][ni * 2 + 1][0], acc_lo[0][ni * 2 + 1][1],
                                         acc_hi[0][ni * 2 + 1][0], acc_hi[0][ni * 2 + 1][1],
                                         a0, a1, a2, a3, b10, b11);
                    if constexpr (ROWS == 32) {
                        if (do_mt1) {
                            mma_f16_m16n8k16_f32(acc_lo[1][ni * 2 + 0][0], acc_lo[1][ni * 2 + 0][1],
                                                 acc_hi[1][ni * 2 + 0][0], acc_hi[1][ni * 2 + 0][1],
                                                 b_a0, b_a1, b_a2, b_a3, b00, b01);
                            mma_f16_m16n8k16_f32(acc_lo[1][ni * 2 + 1][0], acc_lo[1][ni * 2 + 1][1],
                                                 acc_hi[1][ni * 2 + 1][0], acc_hi[1][ni * 2 + 1][1],
                                                 b_a0, b_a1, b_a2, b_a3, b10, b11);
                        }
                    }
                }
            }

            rd_stage = (rd_stage + 1 == STAGES) ? 0 : (rd_stage + 1);
            wr_stage = (wr_stage + 1 == STAGES) ? 0 : (wr_stage + 1);
        }

        cp_async_wait<0>();
        if constexpr (!(SPLIT_K && FUSED_SK)) {
            if (m_off + m_step >= m_u) pdl_trigger();
        }
        __syncthreads();

        constexpr int PASSES = ROWS / 8;
        #pragma unroll
        for (int pass = 0; pass < PASSES; ++pass) {
            if constexpr (!IS_CLUSTER) {
                if (pass > 0) __syncthreads();
            }
            const int row_base = pass * 8;
            if (row_base >= cur_m) break;

            const int mt = pass >> 1;
            const int hi = pass & 1;

            if (row_base + g < cur_m) {
                #pragma unroll
                for (int f = 0; f < WNT * 2; ++f) {
                    const int col = wn * 64 + f * 8 + t4 * 2;
                    float v0, v1;
                    if constexpr (ROWS == 8) {
                        v0 = acc_lo[0][f][0];
                        v1 = acc_lo[0][f][1];
                    } else {
                        v0 = (hi == 0) ? acc_lo[mt][f][0] : acc_hi[mt][f][0];
                        v1 = (hi == 0) ? acc_lo[mt][f][1] : acc_hi[mt][f][1];
                    }
                    *reinterpret_cast<float2*>(&sh.red[bank][wk][g][col]) = make_float2(v0, v1);
                }
            }
            __syncthreads();

            const int local_r = row_base + warp;
            float4 gs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 us = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (local_r < cur_m) {
                const float4 g0 = reinterpret_cast<const float4*>(sh.red[0][0][warp])[lane];
                const float4 g1 = reinterpret_cast<const float4*>(sh.red[0][1][warp])[lane];
                const float4 u0 = reinterpret_cast<const float4*>(sh.red[1][0][warp])[lane];
                const float4 u1 = reinterpret_cast<const float4*>(sh.red[1][1][warp])[lane];
                gs = make_float4(g0.x + g1.x, g0.y + g1.y, g0.z + g1.z, g0.w + g1.w);
                us = make_float4(u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w);
            }

            const int p_slot = p_base + local_r;
            if constexpr (IS_CLUSTER) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
                if (local_r < cur_m) {
                    reinterpret_cast<float4*>(sh.red[0][0][warp])[lane] = gs;
                    reinterpret_cast<float4*>(sh.red[1][0][warp])[lane] = us;
                }
                cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
                cluster.sync();
                if (sk == 0 && local_r < cur_m) {
                    for (int r = 1; r < SK; ++r) {
                        const float4 pg = reinterpret_cast<const float4*>(cluster.map_shared_rank(sh.red[0][0][warp], r))[lane];
                        const float4 pu = reinterpret_cast<const float4*>(cluster.map_shared_rank(sh.red[1][0][warp], r))[lane];
                        gs.x += pg.x; gs.y += pg.y; gs.z += pg.z; gs.w += pg.w;
                        us.x += pu.x; us.y += pu.y; us.z += pu.z; us.w += pu.w;
                    }
                }
                cluster.sync();
                if (sk == 0 && local_r < cur_m) {
                    const half* const svh_g = get_expert_svh(gate_w, e, N);
                    const half* const svh_u = get_expert_svh(up_w,   e, N);
                    had_128_warp_f32(gs.x, gs.y, gs.z, gs.w, lane, kHad128Scale);
                    had_128_warp_f32(us.x, us.y, us.z, us.w, lane, kHad128Scale);
                    if (svh_g != nullptr) {
                        float s0, s1, s2, s3;
                        load4_f32(svh_g + nb * 128, lane, s0, s1, s2, s3);
                        gs.x *= s0; gs.y *= s1; gs.z *= s2; gs.w *= s3;
                    }
                    if (svh_u != nullptr) {
                        float s0, s1, s2, s3;
                        load4_f32(svh_u + nb * 128, lane, s0, s1, s2, s3);
                        us.x *= s0; us.y *= s1; us.z *= s2; us.w *= s3;
                    }
                    float4 out = make_float4(
                        silu_mul_f32(gs.x, us.x), silu_mul_f32(gs.y, us.y),
                        silu_mul_f32(gs.z, us.z), silu_mul_f32(gs.w, us.w));
                    if constexpr (POST_HAD) {
                        apply_moe_post_had4_f32(out.x, out.y, out.z, out.w, post_had, e, N, nb, lane);
                    }
                    const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
                    store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, out.x, out.y, out.z, out.w);
                }
#endif
            } else if (local_r < cur_m) {
                if constexpr (SPLIT_K) {
                    const size_t base_off = ((static_cast<size_t>(p_slot) * n_chunks + nb) * SK + sk) * 128ULL;
                    if constexpr (FUSED_SK) {
                        exl3_st_global_cg_f4(partials + base_off + lane * 4, gs);
                        exl3_st_global_cg_f4(partials + bank_stride_f32 + base_off + lane * 4, us);
                    } else {
                        reinterpret_cast<float4*>(partials + base_off)[lane]                  = gs;
                        reinterpret_cast<float4*>(partials + bank_stride_f32 + base_off)[lane] = us;
                    }
                } else {
                    const half* const svh_g = get_expert_svh(gate_w, e, N);
                    const half* const svh_u = get_expert_svh(up_w,   e, N);
                    had_128_warp_f32(gs.x, gs.y, gs.z, gs.w, lane, kHad128Scale);
                    had_128_warp_f32(us.x, us.y, us.z, us.w, lane, kHad128Scale);
                    if (svh_g != nullptr) {
                        float s0, s1, s2, s3;
                        load4_f32(svh_g + nb * 128, lane, s0, s1, s2, s3);
                        gs.x *= s0; gs.y *= s1; gs.z *= s2; gs.w *= s3;
                    }
                    if (svh_u != nullptr) {
                        float s0, s1, s2, s3;
                        load4_f32(svh_u + nb * 128, lane, s0, s1, s2, s3);
                        us.x *= s0; us.y *= s1; us.z *= s2; us.w *= s3;
                    }
                    float4 out = make_float4(
                        silu_mul_f32(gs.x, us.x), silu_mul_f32(gs.y, us.y),
                        silu_mul_f32(gs.z, us.z), silu_mul_f32(gs.w, us.w));
                    if constexpr (POST_HAD) {
                        apply_moe_post_had4_f32(out.x, out.y, out.z, out.w, post_had, e, N, nb, lane);
                    }
                    const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
                    store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, out.x, out.y, out.z, out.w);
                }
            }
        }
    }

    if constexpr (SPLIT_K && FUSED_SK) {
        __syncthreads();
        __shared__ int s_is_last;
        if (tid == 0) {
            const int ctr_idx = u * n_chunks + nb;
            uint32_t* done_ptr = exl3_moe_fsk_counter_ptr(partials, ctr_idx);
            const uint32_t done = exl3_atomic_add_acq_rel_gpu(done_ptr, 1u) + 1u;
            const int last = (done == static_cast<uint32_t>(SK)) ? 1 : 0;
            if (last) exl3_st_release_gpu_u32(done_ptr, 0u);
            s_is_last = last;
        }
        __syncthreads();
        if (s_is_last) {
            const half* const svh_g = get_expert_svh(gate_w, e, N);
            const half* const svh_u = get_expert_svh(up_w,   e, N);
            float sg0 = 1.0f, sg1 = 1.0f, sg2 = 1.0f, sg3 = 1.0f;
            float su0 = 1.0f, su1 = 1.0f, su2 = 1.0f, su3 = 1.0f;
            if (svh_g != nullptr) load4_f32(svh_g + nb * 128, lane, sg0, sg1, sg2, sg3);
            if (svh_u != nullptr) load4_f32(svh_u + nb * 128, lane, su0, su1, su2, su3);
            for (int p = off0 + warp; p < off1; p += 8) {
                const size_t base_off = ((static_cast<size_t>(p) * n_chunks + nb) * SK) * 128ULL;
                const float* src_g = partials + base_off;
                const float* src_u = partials + bank_stride_f32 + base_off;
                float4 rgs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 rus = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int s = 0; s < SK; ++s) {
                    const float4 vg = exl3_ld_global_cg_f4(src_g + (s * 32 + lane) * 4);
                    const float4 vu = exl3_ld_global_cg_f4(src_u + (s * 32 + lane) * 4);
                    rgs.x += vg.x; rgs.y += vg.y; rgs.z += vg.z; rgs.w += vg.w;
                    rus.x += vu.x; rus.y += vu.y; rus.z += vu.z; rus.w += vu.w;
                }
                had_128_warp_f32(rgs.x, rgs.y, rgs.z, rgs.w, lane, kHad128Scale);
                had_128_warp_f32(rus.x, rus.y, rus.z, rus.w, lane, kHad128Scale);
                if (svh_g != nullptr) { rgs.x *= sg0; rgs.y *= sg1; rgs.z *= sg2; rgs.w *= sg3; }
                if (svh_u != nullptr) { rus.x *= su0; rus.y *= su1; rus.z *= su2; rus.w *= su3; }
                float4 out = make_float4(
                    silu_mul_f32(rgs.x, rus.x), silu_mul_f32(rgs.y, rus.y),
                    silu_mul_f32(rgs.z, rus.z), silu_mul_f32(rgs.w, rus.w));
                if constexpr (POST_HAD) {
                    apply_moe_post_had4_f32(out.x, out.y, out.z, out.w, post_had, e, N, nb, lane);
                }
                const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p] : p;
                store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, out.x, out.y, out.z, out.w);
            }
        }
        pdl_trigger();
    }
}

template <int BITS_X2, int ROWS, bool SPLIT_K, bool POST_HAD, typename OutT>
__global__ __launch_bounds__(256, (ROWS == 8 && BITS_X2 >= 3 && BITS_X2 <= 10 && !(SPLIT_K && BITS_X2 == 6)) ? 3 : 2)
void exl3_mul1_moe_csr_gu_prerot_kernel(
    const half*       __restrict__ X_had_g,
    const half*       __restrict__ X_had_u,
    Exl3ExpertWeights              gate_w,
    Exl3ExpertWeights              up_w,
    Exl3MoeCsrDesc                 csr,
    OutT*             __restrict__ Y,
    float*            __restrict__ partials,
    const size_t                   bank_stride_f32,
    const int                      K,
    const int                      N,
    const int                      SK,
    const int                      m_splits,
    const Exl3PostHadDesc          post_had,
    const bool                     l2_evict_first = false
) {
    exl3_mul1_moe_csr_gu_prerot_body<BITS_X2, ROWS, false, SPLIT_K, POST_HAD, OutT, false>(
        X_had_g, X_had_u, gate_w, up_w, csr, Y, partials, bank_stride_f32, K, N, SK, m_splits, post_had, l2_evict_first);
}

// PR #64 Lever 2 (`FN-4` `OPTC_EXL3_MOE_GU_FSK`): Single-launch last-CTA FSK on MoE `gu_prerot` (eliminates
// 48 `gu_reduce_had` launches/r = 193 us/r on Flash-Next with exact deterministic `sk=0..SK-1` FP32 sum, `TVD=0`!).
template <int BITS_X2, int ROWS, bool POST_HAD, typename OutT>
__global__ __launch_bounds__(256, (ROWS == 8 && BITS_X2 >= 3 && BITS_X2 <= 10 && BITS_X2 != 6) ? 3 : 2)
void exl3_mul1_moe_csr_gu_prerot_fsk_kernel(
    const half*       __restrict__ X_had_g,
    const half*       __restrict__ X_had_u,
    Exl3ExpertWeights              gate_w,
    Exl3ExpertWeights              up_w,
    Exl3MoeCsrDesc                 csr,
    OutT*             __restrict__ Y,
    float*            __restrict__ partials,
    const size_t                   bank_stride_f32,
    const int                      K,
    const int                      N,
    const int                      SK,
    const int                      m_splits,
    const Exl3PostHadDesc          post_had,
    const bool                     l2_evict_first = false
) {
    exl3_mul1_moe_csr_gu_prerot_body<BITS_X2, ROWS, false, true, POST_HAD, OutT, true>(
        X_had_g, X_had_u, gate_w, up_w, csr, Y, partials, bank_stride_f32, K, N, SK, m_splits, post_had, l2_evict_first);
}

template <int BITS_X2, int ROWS, bool POST_HAD, typename OutT>
__global__ __launch_bounds__(256, (ROWS == 8 && (BITS_X2 == 3 || BITS_X2 == 4 || BITS_X2 == 6 || BITS_X2 == 8 || BITS_X2 == 10)) ? 3 : 2)
void exl3_mul1_moe_csr_gu_prerot_cluster_kernel(
    const half*       __restrict__ X_had_g,
    const half*       __restrict__ X_had_u,
    Exl3ExpertWeights              gate_w,
    Exl3ExpertWeights              up_w,
    Exl3MoeCsrDesc                 csr,
    OutT*             __restrict__ Y,
    const int                      K,
    const int                      N,
    const int                      SK,
    const Exl3PostHadDesc          post_had,
    const bool                     l2_evict_first = false
) {
    exl3_mul1_moe_csr_gu_prerot_body<BITS_X2, ROWS, true, false, POST_HAD, OutT, false>(
        X_had_g, X_had_u, gate_w, up_w, csr, Y, nullptr, 0ULL, K, N, SK, 1, post_had, l2_evict_first);
}

} // namespace detail

// Public API: Fused Dual-Bank MoE `gate + up + SwiGLU` (+ optional `next_suh_weights` POST_HAD & `out_row_amax`).
// Replaces `gate` + `up` + `swiglu` + (`down` `input_had`) across T=1, B=8/16, SAM T=32/64, and Prefill T=512..2048!
template <typename InT, typename OutT>
inline cudaError_t exl3_mul1_moe_csr_gate_up_swiglu(
    const InT*               X,
    const Exl3ExpertWeights& gate_weights,
    const Exl3ExpertWeights& up_weights,
    const Exl3MoeCsrDesc&    csr,
    OutT*                    Y,
    int                      max_slots,
    int                      K,
    int                      N,
    int                      bits_x2,
    void*                    workspace,
    size_t                   workspace_bytes,
    cudaStream_t             stream           = nullptr,
    const Exl3ExpertWeights* next_suh_weights = nullptr,
    float*                   out_row_amax     = nullptr
) {
    if (csr.max_active <= 0 || max_slots <= 0 || K <= 0 || N <= 0) return cudaSuccess;
    if ((K & 127) != 0 || (N & 127) != 0 || !is_supported_bits_x2(bits_x2)) {
        return cudaErrorInvalidValue;
    }

    const auto& ctrl = dispatch_control();
    const bool enable_pdl     = (ctrl.enable_pdl != 0);
    const int  cluster_mode   = ctrl.enable_cluster_sk;
    const bool l2_evict_first = detail::optc_exl3_moe_l2_evict_first_enabled();
    const bool moe_gu_fsk_en  = detail::optc_exl3_moe_gu_fsk_enabled();

    detail::Exl3PostHadDesc post_had{};
    if (next_suh_weights != nullptr) {
        post_had.suh_base = next_suh_weights->suh_base;
        post_had.suh_ptrs = next_suh_weights->suh_ptrs;
        post_had.enabled  = 1;
    }

    uint8_t* ws_base = nullptr;
    size_t   ws_rem  = 0ULL;
    if (workspace != nullptr && workspace_bytes > 0) {
        const uintptr_t raw = reinterpret_cast<uintptr_t>(workspace);
        const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
        const size_t pad = static_cast<size_t>(aligned - raw);
        if (pad < workspace_bytes) {
            ws_base = reinterpret_cast<uint8_t*>(aligned);
            ws_rem  = workspace_bytes - pad;
        }
    }

    const int n_chunks = N >> 7;
    const int k_slices = K >> 4;
    const size_t x_had_bytes = align_up_256(static_cast<size_t>(max_slots) * static_cast<size_t>(K) * sizeof(half));

    // Path A: Prefill Pure INT8-TC BM=64 (`max_slots >= 2048`, `bits_x2 <= 10`) — 2-Pass In-Place Fused!
    // Keeps full 96-reg / 31 KB SMEM / 2-CTA/SM / 37 KB L1 throughput & ZERO windowing in 64 MiB workspace:
    //   Pass 1 (`gate` -> `Y`): flat-slot input_had_i8 + build_worklist (once!) + i8tc_bm64 -> Y
    //   Pass 2 (`up` + in-place SwiGLU + optional POST_HAD + out_row_amax -> `Y`): reuses X_q + worklist!
    const int  tc_mode_top   = ctrl.moe_prefill_tc_mode;
    const bool use_rows8_top = (max_slots <= csr.max_active * 4);
#ifdef OPTC_EXL3_CODEBOOK_MCG
    (void)tc_mode_top;
    (void)use_rows8_top;
    const bool tc_elig_top   = false;
#else
    const bool tc_elig_top   = (tc_mode_top != 0) &&
                               ((tc_mode_top == 1) || (tc_mode_top < 0 && !use_rows8_top && max_slots >= 2048));
#endif
    if (tc_elig_top && bits_x2 <= 10 && ws_base != nullptr) {
        const int max_tiles   = csr.max_active + (max_slots / 64);
        const size_t wl_bytes = align_up_256(16ULL + static_cast<size_t>(max_tiles) * sizeof(detail::MoeTileWork));
        const size_t xq_bytes = align_up_256(static_cast<size_t>(max_slots) * static_cast<size_t>(K));
        const size_t sc_bytes = align_up_256(static_cast<size_t>(max_slots) * sizeof(float));
        const size_t i8_smem  = 4ULL * static_cast<size_t>(K) * sizeof(half);
        const int dual_mode   = ctrl.moe_gu_pf_dual_mode;

        auto launch_i8_win = [&](auto ph_tag, auto swiglu_tag, int8_t* xq_use, float* sc_use,
                                 int32_t* d_tot, detail::MoeTileWork* d_wk,
                                 const Exl3ExpertWeights& w_use, const detail::Exl3PostHadDesc& ph_use,
                                 float* amax_use, int grid_tiles, int tile_beg) -> cudaError_t {
            constexpr bool PH = decltype(ph_tag)::value;
            constexpr bool SW = decltype(swiglu_tag)::value;
            return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
                constexpr int BX2 = decltype(tag)::value;
                if constexpr (BX2 <= 10) {
                    auto kfn = detail::exl3_mul1_moe_csr_i8tc_bm64_kernel<BX2, true, PH, OutT, SW>;
                    static bool carveout_done = false;
                    if (!carveout_done) {
                        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
                            cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                 cudaSharedmemCarveoutMaxShared);
                            carveout_done = true;
                        }
                    }
                    const dim3 grid(n_chunks, grid_tiles, 1);
                    return detail::launch_exl3_kernel(
                        enable_pdl, grid, dim3(256), 0, stream,
                        kfn,
                        xq_use, nullptr, sc_use, nullptr, w_use, csr, d_tot, d_wk, Y,
                        K, N, tile_beg, Exl3Epilogue::NONE, 16.0f, 1.0f / 16.0f, ph_use,
                        amax_use, nullptr, l2_evict_first);
                }
                return cudaErrorInvalidValue;
            });
        };

        // Wave F2-A3: Optional Single-X-Read Dual-Bank `input_had_i8_dual_win` (`dual_mode > 0` explicit opt-in).
        // RTX 5090 silicon scorecard proved the unwindowed 1-pass `X_q` path (`4` warps/CTA, 16 warps/SM, `0-SHF dp4a*64 +
        // STS.16 + IMAD.SHL bfe16`) hits `832.5 us` gu / `1,234.8 us` gu+dn (`-350 ms @ 64K` vs Wave F1 `1,457 us`),
        // beating 2-warp `dual_win` (`1,093.6 us`) even at 1 window; auto (`dual_mode <= 0`) uses unwindowed `X_q`!
        const size_t win_bounds_bytes = 512ULL; // [0..255]: tile bounds, [256..511]: p bounds
        const size_t dual_overhead    = wl_bytes + win_bounds_bytes + 2ULL * sc_bytes;
        const size_t xq_budget        = (ws_rem > dual_overhead + 512ULL) ? ((ws_rem - dual_overhead - 512ULL) >> 1) : 0ULL;
        const int    max_win_rows_cap = static_cast<int>(xq_budget / static_cast<size_t>(K));
        const int    max_win_rows     = (dual_mode > 0) ? min(max_win_rows_cap, max(128, dual_mode * 64)) : max_win_rows_cap;
        if (dual_mode > 0 && i8_smem <= 49152ULL && max_win_rows >= 128) {
            const int stride_rows = max_win_rows - 63;
            const int num_wins    = (max_slots <= max_win_rows)
                ? 1
                : (1 + (max_slots - max_win_rows + stride_rows - 1) / stride_rows);
            if (num_wins <= 60) {
                const int split_rows = (num_wins == 1)
                    ? max_slots
                    : min(max_win_rows, (max_slots + num_wins - 1) / num_wins + 64);
                const size_t xq_win_bytes = align_up_256(static_cast<size_t>(min(max_slots, max_win_rows)) * static_cast<size_t>(K));
                if (ws_rem >= dual_overhead + 2ULL * xq_win_bytes) {
                    int32_t*             d_total_tiles  = reinterpret_cast<int32_t*>(ws_base);
                    detail::MoeTileWork* d_work         = reinterpret_cast<detail::MoeTileWork*>(ws_base + 16ULL);
                    int32_t*             d_win_bounds   = reinterpret_cast<int32_t*>(ws_base + wl_bytes);
                    int32_t*             d_win_p_bounds = reinterpret_cast<int32_t*>(ws_base + wl_bytes + 256ULL);
                    float*               scale_g        = reinterpret_cast<float*>(ws_base + wl_bytes + win_bounds_bytes);
                    float*               scale_u        = reinterpret_cast<float*>(ws_base + wl_bytes + win_bounds_bytes + sc_bytes);
                    int8_t*              x_q_g_win      = reinterpret_cast<int8_t*>(ws_base + dual_overhead);
                    int8_t*              x_q_u_win      = reinterpret_cast<int8_t*>(ws_base + dual_overhead + xq_win_bytes);

                    cudaError_t ew = detail::launch_exl3_kernel(
                        enable_pdl, dim3(1), dim3(512), 0, stream,
                        detail::build_moe_tile_worklist_kernel<64>,
                        csr, d_total_tiles, d_work, max_tiles, out_row_amax,
                        d_win_bounds, d_win_p_bounds, split_rows, num_wins);
                    if (ew != cudaSuccess) return ew;

                    const int had_grid_ctas = (split_rows + 1) >> 1;
                    const int grid_tiles    = min(max_tiles, csr.max_active + (split_rows / 64) + 1);
                    for (int w = 0; w < num_wins; ++w) {
                        cudaError_t eq = detail::launch_exl3_kernel(
                            enable_pdl, dim3(had_grid_ctas), dim3(64), i8_smem, stream,
                            detail::exl3_moe_csr_input_had_i8_dual_win_kernel<InT>,
                            X, gate_weights, up_weights, csr, d_win_p_bounds + w,
                            x_q_g_win, scale_g, x_q_u_win, scale_u, K);
                        if (eq != cudaSuccess) return eq;

                        cudaError_t eg1 = launch_i8_win(
                            std::false_type{}, std::false_type{}, x_q_g_win, scale_g, d_win_bounds + w, d_work,
                            gate_weights, detail::Exl3PostHadDesc{}, nullptr, grid_tiles, -2);
                        if (eg1 != cudaSuccess) return eg1;

                        cudaError_t eg2 = post_had.enabled
                            ? launch_i8_win(std::true_type{},  std::true_type{}, x_q_u_win, scale_u, d_win_bounds + w, d_work,
                                            up_weights, post_had, out_row_amax, grid_tiles, -2)
                            : launch_i8_win(std::false_type{}, std::true_type{}, x_q_u_win, scale_u, d_win_bounds + w, d_work,
                                            up_weights, detail::Exl3PostHadDesc{}, out_row_amax, grid_tiles, -2);
                        if (eg2 != cudaSuccess) return eg2;
                    }
                    return cudaSuccess;
                }
            }
        }

        if (i8_smem <= 49152ULL && ws_rem >= xq_bytes + sc_bytes + wl_bytes) {
            int8_t*  x_q_buf   = reinterpret_cast<int8_t*>(ws_base);
            float*   scale_buf = reinterpret_cast<float*>(ws_base + xq_bytes);
            uint8_t* rem_ptr   = ws_base + xq_bytes + sc_bytes;
            int32_t* d_total_tiles = reinterpret_cast<int32_t*>(rem_ptr);
            detail::MoeTileWork* d_work = reinterpret_cast<detail::MoeTileWork*>(rem_ptr + 16ULL);
            const dim3 hgrid((max_slots + 3) >> 2);

            // Legacy 2-Pass Fallback (`moe_gu_pf_dual_mode == 0` or tiny workspace)
            cudaError_t eq1 = detail::launch_exl3_kernel(
                enable_pdl, hgrid, dim3(128), i8_smem, stream,
                detail::exl3_moe_csr_input_had_i8_kernel<InT>,
                X, gate_weights, csr, x_q_buf, scale_buf, K);
            if (eq1 != cudaSuccess) return eq1;

            cudaError_t ew = detail::launch_exl3_kernel(
                enable_pdl, dim3(1), dim3(512), 0, stream,
                detail::build_moe_tile_worklist_kernel<64>,
                csr, d_total_tiles, d_work, max_tiles, out_row_amax, static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), 0, 0);
            if (ew != cudaSuccess) return ew;

            cudaError_t eg1 = launch_i8_win(
                std::false_type{}, std::false_type{}, x_q_buf, scale_buf, d_total_tiles, d_work,
                gate_weights, detail::Exl3PostHadDesc{}, nullptr, max_tiles, -1);
            if (eg1 != cudaSuccess) return eg1;

            cudaError_t eq2 = detail::launch_exl3_kernel(
                enable_pdl, hgrid, dim3(128), i8_smem, stream,
                detail::exl3_moe_csr_input_had_i8_kernel<InT>,
                X, up_weights, csr, x_q_buf, scale_buf, K);
            if (eq2 != cudaSuccess) return eq2;

            if (post_had.enabled) return launch_i8_win(std::true_type{},  std::true_type{}, x_q_buf, scale_buf, d_total_tiles, d_work, up_weights, post_had, out_row_amax, max_tiles, -1);
            return                       launch_i8_win(std::false_type{}, std::true_type{}, x_q_buf, scale_buf, d_total_tiles, d_work, up_weights, detail::Exl3PostHadDesc{}, out_row_amax, max_tiles, -1);
        }
    }

    // Path B vs Path C: Decode `T=1..4` (`gu_coop` 1-launch!) vs `B=8/16, SAM T=32/64` (`input_had_dual` + `gu_prerot`!).
    const int gu_mode = ctrl.moe_gu_sk_mode;
    const size_t dual_xh_bytes = 2ULL * x_had_bytes;
    const bool can_alloc_dual_xh = (ws_base != nullptr && ws_rem >= dual_xh_bytes);

    // Probe Cluster-SK plan for gu_coop / gu_prerot (note: each CTA runs BOTH banks with 2x weight work!)
    const size_t half_ws = (ws_rem >> 1);
    detail::DecodeSkPlan plan_probe = detail::choose_moe_sk_plan(
        K, N, csr.max_active, max_slots, half_ws, cluster_mode);
    if (gu_mode == -8 && cluster_mode > 0 && detail::sm90_features_supported() && (k_slices / 8) >= 8) {
        plan_probe = {8, true};
    }

    const int stages = (bits_x2 <= 8) ? 4 : 3;
    const size_t stage_bytes = 8ULL * static_cast<size_t>(stages) * static_cast<size_t>(4 * bits_x2) * 16ULL;
    const int max_n_ch = detail::max_sk_had_chunks(k_slices, plan_probe.sk);
    const size_t xh_dual_smem = 2ULL * 4ULL * static_cast<size_t>(max_n_ch) * 256ULL; // 2 banks * GR=4
    const size_t red_smem     = 4ULL * 4ULL * 132ULL * sizeof(float);                 // 8,448 B
    const size_t coop_smem    = (stage_bytes + xh_dual_smem > red_smem) ? (stage_bytes + xh_dual_smem) : red_smem;
    const bool   coop_fits    = (coop_smem <= 49152ULL);

    // Auto policy: `gu_prerot` (3 CTAs/SM ROWS=8!) for `max_slots >= 32` (B=8, B=16, SAM T=32/64),
    // `gu_coop` (1 single launch!) for `T=1..4` (`max_slots < 32`)!
    bool use_prerot = false;
    // Path C / Path B selection
#ifdef OPTC_EXL3_CODEBOOK_MCG
    if (post_had.enabled) return cudaErrorNotSupported;
    if (!can_alloc_dual_xh) return cudaErrorInvalidValue;
    use_prerot = true;
    (void)coop_fits;
#else
    if ((gu_mode == 0 || gu_mode == -8) && coop_fits) {
        use_prerot = false;
    } else if (gu_mode != 0 && gu_mode != -8 && can_alloc_dual_xh && (!coop_fits || gu_mode > 0 || gu_mode <= -2 || max_slots >= 32)) {
        use_prerot = true;
    } else if (!coop_fits) {
        if (!can_alloc_dual_xh) return cudaErrorInvalidValue;
        use_prerot = true;
    }
#endif

    if (use_prerot) {
        half* x_had_g = reinterpret_cast<half*>(ws_base);
        half* x_had_u = reinterpret_cast<half*>(ws_base + x_had_bytes);
        float* partial_ptr = nullptr;
        size_t partial_cap = 0ULL;
        if (ws_rem > dual_xh_bytes + 256ULL) {
            partial_ptr = reinterpret_cast<float*>(ws_base + dual_xh_bytes);
            partial_cap = ws_rem - dual_xh_bytes;
        }

        cudaError_t e0 = cudaSuccess;
        if (max_slots <= 160 && detail::optc_exl3_decode_input_had_wide_enabled()) {
            // PR #64 Lever 4b: Decode-only (`T <= 16`, `< 0.5 MB` L2-hot) 1-wave flat-slot `input_had_dual`!
            // Strictly honors Dead-Ends #26 & #40 (NEVER used for prefill `T > 16`!).
            int ch_ctas = 1, ch_per_cta = 1, block_thr = 128;
            detail::choose_dec_input_had_cfg(K >> 7, max_slots, ch_ctas, ch_per_cta, block_thr);
            e0 = detail::launch_exl3_kernel(
                enable_pdl, dim3(ch_ctas, max_slots), dim3(block_thr), 0, stream,
                detail::exl3_moe_csr_input_had_dual_dec_kernel<InT>,
                X, gate_weights, up_weights, csr, x_had_g, x_had_u, K, ch_per_cta);
        } else {
            const dim3 hgrid(K >> 7, (max_slots + 3) >> 2);
            e0 = detail::launch_exl3_kernel(
                enable_pdl, hgrid, dim3(128), 0, stream,
                detail::exl3_moe_csr_input_had_dual_kernel<InT>,
                X, gate_weights, up_weights, csr, x_had_g, x_had_u, K);
        }
        if (e0 != cudaSuccess) return e0;

        detail::DecodeSkPlan plan = detail::choose_moe_sk_plan(
            K, N, csr.max_active, max_slots, partial_cap >> 1, cluster_mode);
        const int base_ctas_gu = n_chunks * csr.max_active;
        const int max_k_sk_gu  = max(1, k_slices / 8);
        const size_t bps_gu    = 2ULL * static_cast<size_t>(max_slots) * static_cast<size_t>(N) * sizeof(float);
        const int max_mem_sk   = (bps_gu > 0) ? static_cast<int>(partial_cap / bps_gu) : 1;
        if (gu_mode == 1 || gu_mode == 16 || gu_mode == 17 || gu_mode == 18 || gu_mode == 32 || gu_mode == 33) {
            plan = {1, false};
        } else if (gu_mode == 19) {
            plan = {max(1, min(2, min(max_k_sk_gu, max_mem_sk))), false};
        } else if (gu_mode == 20) {
            plan = {max(1, min(4, min(max_k_sk_gu, max_mem_sk))), false};
        } else if (gu_mode >= 2 && gu_mode <= 8) {
            const int req = min(gu_mode, max_k_sk_gu);
            plan = {req, (cluster_mode > 0 && detail::sm90_features_supported() && (req == 2 || req == 4 || req == 8))};
        } else if (gu_mode <= -2) {
            const int req = min(-gu_mode, max_k_sk_gu);
            plan = {max(1, min(req, max_mem_sk)), false};
        } else if (base_ctas_gu >= 170 && n_chunks <= 8 && K >= 2048 && max_slots <= 1024 && max_k_sk_gu >= 2) {
            // Wave F2-A1/A2 + Track A A6: HBM SK=4 across B=8/16 AND T=32/64 SAM K=63 (with ROWS=16!)
            // eliminates hot-expert straggler tail on narrow-N large-K GU (+8.97% / -1.64 ms/r on Flash-Next!).
            const int a6_gu_sk  = (max_slots >= 256) ? detail::optc_a6_exl3_gu_t64_sk() : -1;
            const int target_sk = (a6_gu_sk > 0) ? a6_gu_sk : 4;
            const int eff_sk    = min(target_sk, min(max_k_sk_gu, max_mem_sk));
            if (target_sk <= 1) {
                plan = {1, false};
            } else if (eff_sk >= 2 && partial_ptr != nullptr) {
                plan = {eff_sk, false};
            } else if (cluster_mode > 0 && detail::sm90_features_supported()) {
                plan = {2, true};
            } else {
                plan = {1, false};
            }
        }
        const int SK = plan.sk;
        const size_t bank_stride_f32 = static_cast<size_t>(max_slots) * static_cast<size_t>(n_chunks) * static_cast<size_t>(SK) * 128ULL;

        const bool a6_gu_hot = (gu_mode == -1 && max_slots >= 256 && max_slots < 2048);
        int a6_gu_r = 8;
        if (a6_gu_hot) {
            if (detail::optc_a6_exl3_gu_t64_rows() > 0)   a6_gu_r = detail::optc_a6_exl3_gu_t64_rows();
            else if (detail::optc_a6_exl3_hot_rows() > 0) a6_gu_r = detail::optc_a6_exl3_hot_rows();
            else                                          a6_gu_r = 16;
        }
        bool use_rows8  = a6_gu_hot ? (a6_gu_r == 8) : (max_slots <= csr.max_active * 4);
        bool use_rows32 = a6_gu_hot
            ? (a6_gu_r == 32 && !(plan.use_cluster && SK > 1))
            : (!use_rows8 && SK == 1 && max_slots >= csr.max_active * 14);
        int  m_splits   = (SK == 1 && !use_rows8 && n_chunks <= 12 && max_slots >= 4096) ? 4 : 1;
        if (a6_gu_hot && SK == 1 && !use_rows8) {
            m_splits = detail::optc_a6_exl3_hot_msplits();
        }
        if (gu_mode == 16) { use_rows8 = false; use_rows32 = false; m_splits = 1; }
        else if (gu_mode == 17) { use_rows8 = false; use_rows32 = false; m_splits = 2; }
        else if (gu_mode == 18) { use_rows8 = false; use_rows32 = false; m_splits = 4; }
        else if (gu_mode == 19 || gu_mode == 20) { use_rows8 = false; use_rows32 = false; m_splits = 1; }
        else if (gu_mode == 32) { use_rows8 = false; use_rows32 = true;  m_splits = 1; }
        else if (gu_mode == 33) { use_rows8 = false; use_rows32 = true;  m_splits = 2; }
        // Cluster-SK dispatch in launch_gu_pr only supports R == 8; never fall through to HBM SPLIT_K with undersized partial_ptr.
        if (plan.use_cluster && SK > 1) {
            use_rows8  = true;
            use_rows32 = false;
        }

        const bool use_gu_fsk = moe_gu_fsk_en && (SK > 1) && !plan.use_cluster &&
                                (partial_ptr != nullptr) &&
                                (static_cast<int64_t>(n_chunks) * csr.max_active <= detail::kExl3MoeFskMaxCounters);

        return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
            constexpr int BX2 = decltype(tag)::value;
            auto launch_gu_pr = [&](auto rows_tag, auto ph_tag) -> cudaError_t {
                constexpr int  R  = decltype(rows_tag)::value;
                constexpr bool PH = decltype(ph_tag)::value;
                if constexpr (R == 32) {
                    if (SK == 1) {
                        const dim3 grid(n_chunks * m_splits, csr.max_active, 1);
                        return detail::launch_exl3_kernel(
                            enable_pdl, grid, dim3(256), 0, stream,
                            detail::exl3_mul1_moe_csr_gu_prerot_kernel<BX2, 32, false, PH, OutT>,
                            x_had_g, x_had_u, gate_weights, up_weights, csr, Y, nullptr, 0ULL, K, N, 1, m_splits, post_had, l2_evict_first);
                    } else if (use_gu_fsk) {
                        const dim3 grid(n_chunks, csr.max_active, SK);
                        return detail::launch_exl3_kernel(
                            enable_pdl, grid, dim3(256), 0, stream,
                            detail::exl3_mul1_moe_csr_gu_prerot_fsk_kernel<BX2, 32, PH, OutT>,
                            x_had_g, x_had_u, gate_weights, up_weights, csr, Y, partial_ptr, bank_stride_f32,
                            K, N, SK, 1, post_had, l2_evict_first);
                    } else {
                        const dim3 grid(n_chunks, csr.max_active, SK);
                        cudaError_t e1 = detail::launch_exl3_kernel(
                            enable_pdl, grid, dim3(256), 0, stream,
                            detail::exl3_mul1_moe_csr_gu_prerot_kernel<BX2, 32, true, false, OutT>,
                            x_had_g, x_had_u, gate_weights, up_weights, csr, nullptr, partial_ptr, bank_stride_f32,
                            K, N, SK, 1, detail::Exl3PostHadDesc{}, l2_evict_first);
                        if (e1 != cudaSuccess) return e1;
                        const dim3 rgrid(n_chunks, csr.max_active);
                        return detail::launch_exl3_kernel(
                            enable_pdl, rgrid, dim3(128), 0, stream,
                            detail::exl3_mul1_moe_csr_gu_reduce_had_kernel<OutT>,
                            partial_ptr, gate_weights, up_weights, csr, Y, bank_stride_f32, N, SK, post_had);
                    }
                } else {
                    if constexpr (R == 8) {
                        if (plan.use_cluster && SK > 1) {
                            const dim3 grid(n_chunks * SK, csr.max_active, 1);
                            return detail::launch_exl3_cluster_kernel(
                                enable_pdl, SK, grid, dim3(256), 0, stream,
                                detail::exl3_mul1_moe_csr_gu_prerot_cluster_kernel<BX2, R, PH, OutT>,
                                x_had_g, x_had_u, gate_weights, up_weights, csr, Y, K, N, SK, post_had, l2_evict_first);
                        }
                    }
                    if (SK == 1) {
                        const dim3 grid(n_chunks * m_splits, csr.max_active, 1);
                        return detail::launch_exl3_kernel(
                            enable_pdl, grid, dim3(256), 0, stream,
                            detail::exl3_mul1_moe_csr_gu_prerot_kernel<BX2, R, false, PH, OutT>,
                            x_had_g, x_had_u, gate_weights, up_weights, csr, Y, nullptr, 0ULL, K, N, 1, m_splits, post_had, l2_evict_first);
                    } else if (use_gu_fsk) {
                        const dim3 grid(n_chunks, csr.max_active, SK);
                        return detail::launch_exl3_kernel(
                            enable_pdl, grid, dim3(256), 0, stream,
                            detail::exl3_mul1_moe_csr_gu_prerot_fsk_kernel<BX2, R, PH, OutT>,
                            x_had_g, x_had_u, gate_weights, up_weights, csr, Y, partial_ptr, bank_stride_f32,
                            K, N, SK, 1, post_had, l2_evict_first);
                    } else {
                        const dim3 grid(n_chunks, csr.max_active, SK);
                        cudaError_t e1 = detail::launch_exl3_kernel(
                            enable_pdl, grid, dim3(256), 0, stream,
                            detail::exl3_mul1_moe_csr_gu_prerot_kernel<BX2, R, true, false, OutT>,
                            x_had_g, x_had_u, gate_weights, up_weights, csr, nullptr, partial_ptr, bank_stride_f32,
                            K, N, SK, 1, detail::Exl3PostHadDesc{}, l2_evict_first);
                        if (e1 != cudaSuccess) return e1;
                        const dim3 rgrid(n_chunks, csr.max_active);
                        return detail::launch_exl3_kernel(
                            enable_pdl, rgrid, dim3(128), 0, stream,
                            detail::exl3_mul1_moe_csr_gu_reduce_had_kernel<OutT>,
                            partial_ptr, gate_weights, up_weights, csr, Y, bank_stride_f32, N, SK, post_had);
                    }
                }
            };
#ifdef OPTC_EXL3_CODEBOOK_MCG
            if (use_rows8)  return launch_gu_pr(std::integral_constant<int, 8>{},  std::false_type{});
            if (use_rows32) return launch_gu_pr(std::integral_constant<int, 32>{}, std::false_type{});
            return                 launch_gu_pr(std::integral_constant<int, 16>{}, std::false_type{});
#else
            if (post_had.enabled) {
                if (use_rows8)  return launch_gu_pr(std::integral_constant<int, 8>{},  std::true_type{});
                if (use_rows32) return launch_gu_pr(std::integral_constant<int, 32>{}, std::true_type{});
                return                 launch_gu_pr(std::integral_constant<int, 16>{}, std::true_type{});
            } else {
                if (use_rows8)  return launch_gu_pr(std::integral_constant<int, 8>{},  std::false_type{});
                if (use_rows32) return launch_gu_pr(std::integral_constant<int, 32>{}, std::false_type{});
                return                 launch_gu_pr(std::integral_constant<int, 16>{}, std::false_type{});
            }
#endif
        });
    }

#ifdef OPTC_EXL3_CODEBOOK_MCG
    (void)coop_smem;
    return cudaErrorInvalidValue;
#else
    // Path C: Single-launch cooperative CTA-shared dual-bank `gu_coop` (`T=1..4`, Cluster/FSK Split-K!).
    float* partial_ptr = (ws_base != nullptr && ws_rem >= 256ULL) ? reinterpret_cast<float*>(ws_base) : nullptr;
    const int SK = plan_probe.sk;
    const size_t bank_stride_f32 = static_cast<size_t>(max_slots) * static_cast<size_t>(n_chunks) * static_cast<size_t>(SK) * 128ULL;
    const bool use_gu_coop_fsk = moe_gu_fsk_en && (SK > 1) && !plan_probe.use_cluster &&
                                 (partial_ptr != nullptr) &&
                                 (static_cast<int64_t>(n_chunks) * csr.max_active <= detail::kExl3MoeFskMaxCounters);

    return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
        constexpr int BX2 = decltype(tag)::value;
        auto launch_gu_coop = [&](auto ph_tag) -> cudaError_t {
            constexpr bool PH = decltype(ph_tag)::value;
            if (plan_probe.use_cluster && SK > 1) {
                const dim3 grid(n_chunks * SK, csr.max_active, 1);
                return detail::launch_exl3_cluster_kernel(
                    enable_pdl, SK, grid, dim3(256), coop_smem, stream,
                    detail::exl3_mul1_moe_csr_gu_coop_cluster_kernel<BX2, 4, PH, InT, OutT>,
                    X, gate_weights, up_weights, csr, Y, K, N, SK, post_had, l2_evict_first);
            } else if (SK == 1) {
                const dim3 grid(n_chunks, csr.max_active, 1);
                return detail::launch_exl3_kernel(
                    enable_pdl, grid, dim3(256), coop_smem, stream,
                    detail::exl3_mul1_moe_csr_gu_coop_kernel<BX2, 4, false, PH, InT, OutT>,
                    X, gate_weights, up_weights, csr, Y, nullptr, 0ULL, K, N, 1, post_had, l2_evict_first);
            } else if (use_gu_coop_fsk) {
                const dim3 grid(n_chunks, csr.max_active, SK);
                return detail::launch_exl3_kernel(
                    enable_pdl, grid, dim3(256), coop_smem, stream,
                    detail::exl3_mul1_moe_csr_gu_coop_fsk_kernel<BX2, 4, PH, InT, OutT>,
                    X, gate_weights, up_weights, csr, Y, partial_ptr, bank_stride_f32,
                    K, N, SK, post_had, l2_evict_first);
            } else {
                const dim3 grid(n_chunks, csr.max_active, SK);
                cudaError_t e1 = detail::launch_exl3_kernel(
                    enable_pdl, grid, dim3(256), coop_smem, stream,
                    detail::exl3_mul1_moe_csr_gu_coop_kernel<BX2, 4, true, false, InT, OutT>,
                    X, gate_weights, up_weights, csr, nullptr, partial_ptr, bank_stride_f32,
                    K, N, SK, detail::Exl3PostHadDesc{}, l2_evict_first);
                if (e1 != cudaSuccess) return e1;
                const dim3 rgrid(n_chunks, csr.max_active);
                return detail::launch_exl3_kernel(
                    enable_pdl, rgrid, dim3(128), 0, stream,
                    detail::exl3_mul1_moe_csr_gu_reduce_had_kernel<OutT>,
                    partial_ptr, gate_weights, up_weights, csr, Y, bank_stride_f32, N, SK, post_had);
            }
        };
        if (post_had.enabled) return launch_gu_coop(std::true_type{});
        return launch_gu_coop(std::false_type{});
    });
#endif
}

// ============================================================================
// 5. High-Throughput Prefill T>16 GEMM (`exl3_mul1_gemm_prefill`)
// ============================================================================
// Two Blackwell Tensor-Core paths, both with fused output `had_128 + svh + bias` epilogue:
//   - INT8_TC (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, 48 KB SMEM, zero INT32 global scratch)
//   - FP16_TC (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, 36 KB SMEM, exact <1e-3 for ALL bitrates)
namespace detail {

// INT8-TC GEMM + fused 128-point Hadamard + row_scales * w_scale_r + svh + bias epilogue.
// A: [M, K] int8 row-major, B: [N_slice, K] int8 row-major, Y: [M, N_slice] (stride ldy).
// SMEM = 3 * (128*64 + 128*64) = 49,152 B (48 KB <= 55 KB).
template <typename OutT, bool HAS_SVH, bool HAS_BIAS>
__global__ __launch_bounds__(256, 2)
void igemm_had_dequant_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    OutT*         __restrict__ Y,
    const float*  __restrict__ row_scales,
    const half*   __restrict__ svh,
    const half*   __restrict__ bias,
    const float        w_scale_r,
    const int          M,
    const int          N_slice,
    const int          K,
    const int64_t      ldy,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param
) {
    constexpr int BM = 128, BN = 128, BK = 64;
    constexpr int WM = 64, WN = 32;
    constexpr int MT = WM / 16; // 4
    constexpr int NT = WN / 8;  // 4
    constexpr int STAGES = 3;
    constexpr int GROUP_M = 8;
    constexpr int A_STAGE = BM * BK;
    constexpr int B_STAGE = BN * BK;
    constexpr int STAGE_STRIDE = A_STAGE + B_STAGE; // 16384 B
    constexpr int SMEM_BYTES = STAGES * STAGE_STRIDE; // 49152 B = 48 KB
    constexpr int EP_STRIDE = 132; // 64 x 132 x 4B = 33,792 B <= 48 KB

    __shared__ __align__(16) int8_t smem[SMEM_BYTES];
    const uint32_t smem_base = smem_u32(smem);

    // L2-friendly grouped CTA rasterization
    const int grid_n = gridDim.x;
    const int grid_m = gridDim.y;
    const int bid = blockIdx.y * grid_n + blockIdx.x;
    const int group_size = GROUP_M * grid_n;
    const int group = bid / group_size;
    const int first_m = group * GROUP_M;
    const int gm_eff = min(GROUP_M, grid_m - first_m);
    const int in_group = bid - group * group_size;
    const int bm = (first_m + in_group % gm_eff) * BM;
    const int bn = (in_group / gm_eff) * BN;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;

    const int r0 = tid >> 2;
    const int ch0 = tid & 3;
    const int r1 = r0 + 64;
    const int sw0 = ch0 ^ ((r0 >> 1) & 3);
    const int sw1 = ch0 ^ ((r1 >> 1) & 3);
    const bool pred0 = (bm + r0) < M;
    const bool pred1 = (bm + r1) < M;

    const int8_t* gA0 = A + static_cast<size_t>(pred0 ? (bm + r0) : 0) * K + ch0 * 16;
    const int8_t* gA1 = A + static_cast<size_t>(pred1 ? (bm + r1) : 0) * K + ch0 * 16;
    const int8_t* gB0 = B + static_cast<size_t>(bn + r0) * K + ch0 * 16;
    const int8_t* gB1 = B + static_cast<size_t>(bn + r1) * K + ch0 * 16;

    const uint32_t sA_wr0 = smem_base + r0 * BK + sw0 * 16;
    const uint32_t sA_wr1 = smem_base + r1 * BK + sw1 * 16;
    const uint32_t sB_wr0 = smem_base + A_STAGE + r0 * BK + sw0 * 16;
    const uint32_t sB_wr1 = smem_base + A_STAGE + r1 * BK + sw1 * 16;

    const int lrow = lane & 15;
    const int lchunk = lane >> 4;
    uint32_t sA_rd[MT][2];
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int ra = wm * WM + i * 16 + lrow;
        const int sw = (ra >> 1) & 3;
        sA_rd[i][0] = smem_base + ra * BK + (lchunk ^ sw) * 16;
        sA_rd[i][1] = smem_base + ra * BK + ((2 + lchunk) ^ sw) * 16;
    }
    uint32_t sB_rd[2][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int rb = wn * WN + j * 16 + lrow;
        const int sw = (rb >> 1) & 3;
        sB_rd[j][0] = smem_base + A_STAGE + rb * BK + (lchunk ^ sw) * 16;
        sB_rd[j][1] = smem_base + A_STAGE + rb * BK + ((2 + lchunk) ^ sw) * 16;
    }

    int32_t acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    const int KT = K / BK;
    auto issue_stage = [&](uint32_t st_off) {
        cp_async_cg_16_u32(sA_wr0 + st_off, gA0, pred0);
        cp_async_cg_16_u32(sA_wr1 + st_off, gA1, pred1);
        cp_async_cg_16_u32_unpred(sB_wr0 + st_off, gB0);
        cp_async_cg_16_u32_unpred(sB_wr1 + st_off, gB1);
        gA0 += BK; gA1 += BK; gB0 += BK; gB1 += BK;
    };

    if (0 < KT) issue_stage(0);
    cp_async_commit();
    if (1 < KT) issue_stage(STAGE_STRIDE);
    cp_async_commit();

    uint32_t af[2][4];
    uint32_t bf[2][NT][2];
    auto load_b = [&](int buf, uint32_t st_off, int kk) {
        uint32_t ra[4], rb[4];
        ldmatrix_x4_u32(ra, sB_rd[0][kk] + st_off);
        ldmatrix_x4_u32(rb, sB_rd[1][kk] + st_off);
        bf[buf][0][0] = ra[0]; bf[buf][0][1] = ra[2];
        bf[buf][1][0] = ra[1]; bf[buf][1][1] = ra[3];
        bf[buf][2][0] = rb[0]; bf[buf][2][1] = rb[2];
        bf[buf][3][0] = rb[1]; bf[buf][3][1] = rb[3];
    };

    uint32_t rd_off = 0;
    uint32_t wr_off = 2 * STAGE_STRIDE;

    cp_async_wait<1>();
    __syncthreads();

    for (int kt = 0; kt < KT; ++kt) {
        load_b(0, rd_off, 0);
        ldmatrix_x4_u32(af[0], sA_rd[0][0] + rd_off);
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (i + 1 < MT) ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd[i + 1][0] + rd_off);
            else            load_b(1, rd_off, 1);
            const int cur = i & 1;
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                mma_s8_m16n8k32_s32(acc[i][j], af[cur], bf[0][j]);
        }

        if (kt + 2 < KT) issue_stage(wr_off);
        cp_async_commit();

        ldmatrix_x4_u32(af[0], sA_rd[0][1] + rd_off);
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (i + 1 < MT) ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd[i + 1][1] + rd_off);
            const int cur = i & 1;
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                mma_s8_m16n8k32_s32(acc[i][j], af[cur], bf[1][j]);
        }

        rd_off = (rd_off == 2 * STAGE_STRIDE) ? 0 : (rd_off + STAGE_STRIDE);
        wr_off = (wr_off == 2 * STAGE_STRIDE) ? 0 : (wr_off + STAGE_STRIDE);

        if (kt + 1 < KT) {
            cp_async_wait<1>();
            __syncthreads();
        }
    }

    cp_async_wait<0>();
    __syncthreads();

    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if constexpr (HAS_SVH) {
        load4_f32(svh + bn, lane, sv0, sv1, sv2, sv3);
    }
    float bi0 = 0.0f, bi1 = 0.0f, bi2 = 0.0f, bi3 = 0.0f;
    if constexpr (HAS_BIAS) {
        load4_f32(bias + bn, lane, bi0, bi1, bi2, bi3);
    }

    int32_t* s_ep = reinterpret_cast<int32_t*>(smem);
    const int g = lane >> 2;
    const int t = lane & 3;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (p > 0) __syncthreads();
        const int i_base = p * 2;
        #pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
            const int i = i_base + ii;
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int col = wn * WN + j * 8 + t * 2;
                const int ep_r0 = wm * 32 + ii * 16 + g;
                const int ep_r1 = ep_r0 + 8;
                *reinterpret_cast<int2*>(s_ep + ep_r0 * EP_STRIDE + col) = make_int2(acc[i][j][0], acc[i][j][1]);
                *reinterpret_cast<int2*>(s_ep + ep_r1 * EP_STRIDE + col) = make_int2(acc[i][j][2], acc[i][j][3]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int r = warp + rr * 8;
            const int local_m = (r < 32) ? (i_base * 16 + r) : (64 + i_base * 16 + (r - 32));
            const int grow = bm + local_m;
            if (grow >= M) continue;

            const int4 vi = reinterpret_cast<const int4*>(s_ep + r * EP_STRIDE)[lane];
            float h0 = static_cast<float>(vi.x);
            float h1 = static_cast<float>(vi.y);
            float h2 = static_cast<float>(vi.z);
            float h3 = static_cast<float>(vi.w);
            const float sc = row_scales[grow] * w_scale_r;
            had_128_warp_f32(h0, h1, h2, h3, lane, sc);

            if constexpr (HAS_SVH) {
                h0 *= sv0; h1 *= sv1; h2 *= sv2; h3 *= sv3;
            }
            if constexpr (HAS_BIAS) {
                h0 += bi0; h1 += bi1; h2 += bi2; h3 += bi3;
            }
            apply_epilogue4_f32(h0, h1, h2, h3, epilogue, epilogue_param, inv_epilogue_param);
            store4_from_f32(Y + static_cast<size_t>(grow) * ldy + bn, lane, h0, h1, h2, h3);
        }
    }
}

// Exact FP16-TC GEMM + fused 128-point Hadamard + svh + bias epilogue.
// A: [M, K] FP16 row-major, B: [N_slice, K] FP16 row-major (transposed W_hat), Y: [M, N_slice] (stride ldy).
// SMEM = 3 * (64*32 + 128*32) * 2B = 36,864 B (36 KB <= 55 KB).
template <typename OutT, bool HAS_SVH, bool HAS_BIAS>
__global__ __launch_bounds__(256, 2)
void hgemm_had_dequant_kernel(
    const half*   __restrict__ A,
    const half*   __restrict__ B,
    OutT*         __restrict__ Y,
    const half*   __restrict__ svh,
    const half*   __restrict__ bias,
    const int          M,
    const int          N_slice,
    const int          K,
    const int64_t      ldy,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param
) {
    constexpr int BM = 64, BN = 128, BK = 32;
    constexpr int WM = 32, WN = 32; // 2x4 warps = 8 warps = 256 threads
    constexpr int MT = WM / 16;     // 2
    constexpr int NT = WN / 8;      // 4
    constexpr int STAGES = 3;
    constexpr int GROUP_M = 8;
    constexpr int A_STAGE_BYTES = BM * BK * 2; // 4096 B
    constexpr int B_STAGE_BYTES = BN * BK * 2; // 8192 B
    constexpr int STAGE_STRIDE  = A_STAGE_BYTES + B_STAGE_BYTES; // 12288 B
    constexpr int SMEM_BYTES    = STAGES * STAGE_STRIDE;         // 36864 B (36 KB)
    constexpr int EP_STRIDE     = 132; // 64 x 132 x 4B = 33,792 B <= 36,864 B!

    __shared__ __align__(16) uint8_t smem[SMEM_BYTES];
    const uint32_t smem_base = smem_u32(smem);

    const int grid_n = gridDim.x;
    const int grid_m = gridDim.y;
    const int bid = blockIdx.y * grid_n + blockIdx.x;
    const int group_size = GROUP_M * grid_n;
    const int group = bid / group_size;
    const int first_m = group * GROUP_M;
    const int gm_eff = min(GROUP_M, grid_m - first_m);
    const int in_group = bid - group * group_size;
    const int bm = (first_m + in_group % gm_eff) * BM;
    const int bn = (in_group / gm_eff) * BN;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;

    // Load A: 64 rows x 32 halves = 256 int4s -> 1 int4/thread
    const int ra0 = tid >> 2;
    const int ca0 = tid & 3;
    const int sw_a0 = ca0 ^ ((ra0 >> 1) & 3);
    const bool pred_a0 = (bm + ra0) < M;
    const half* gA0 = A + static_cast<size_t>(pred_a0 ? (bm + ra0) : 0) * K + ca0 * 8;
    const uint32_t sA_wr0 = smem_base + ra0 * (BK * 2) + sw_a0 * 16;

    // Load B: 128 rows x 32 halves = 512 int4s -> 2 int4/thread
    const int rb0 = tid >> 2;
    const int cb0 = tid & 3;
    const int rb1 = rb0 + 64;
    const int sw_b0 = cb0 ^ ((rb0 >> 1) & 3);
    const int sw_b1 = cb0 ^ ((rb1 >> 1) & 3);
    const half* gB0 = B + static_cast<size_t>(bn + rb0) * K + cb0 * 8;
    const half* gB1 = B + static_cast<size_t>(bn + rb1) * K + cb0 * 8;
    const uint32_t sB_wr0 = smem_base + A_STAGE_BYTES + rb0 * (BK * 2) + sw_b0 * 16;
    const uint32_t sB_wr1 = smem_base + A_STAGE_BYTES + rb1 * (BK * 2) + sw_b1 * 16;

    // ldmatrix.x4 read addresses (2 k-steps of 16 halves inside BK=32)
    const int lrow = lane & 15;
    const int lchunk = lane >> 4;
    uint32_t sA_rd[MT][2];
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int ra = wm * WM + i * 16 + lrow;
        const int sw = (ra >> 1) & 3;
        sA_rd[i][0] = smem_base + ra * (BK * 2) + (lchunk ^ sw) * 16;
        sA_rd[i][1] = smem_base + ra * (BK * 2) + ((2 + lchunk) ^ sw) * 16;
    }
    uint32_t sB_rd[2][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int rb = wn * WN + j * 16 + lrow;
        const int sw = (rb >> 1) & 3;
        sB_rd[j][0] = smem_base + A_STAGE_BYTES + rb * (BK * 2) + (lchunk ^ sw) * 16;
        sB_rd[j][1] = smem_base + A_STAGE_BYTES + rb * (BK * 2) + ((2 + lchunk) ^ sw) * 16;
    }

    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    const int KT = K / BK;
    auto issue_stage = [&](uint32_t st_off) {
        cp_async_cg_16_u32(sA_wr0 + st_off, gA0, pred_a0);
        cp_async_cg_16_u32_unpred(sB_wr0 + st_off, gB0);
        cp_async_cg_16_u32_unpred(sB_wr1 + st_off, gB1);
        gA0 += BK; gB0 += BK; gB1 += BK;
    };

    if (0 < KT) issue_stage(0);
    cp_async_commit();
    if (1 < KT) issue_stage(STAGE_STRIDE);
    cp_async_commit();

    uint32_t af[2][4];
    uint32_t bf[2][NT][2];
    auto load_b = [&](int buf, uint32_t st_off, int kk) {
        uint32_t ra[4], rb[4];
        ldmatrix_x4_u32(ra, sB_rd[0][kk] + st_off);
        ldmatrix_x4_u32(rb, sB_rd[1][kk] + st_off);
        bf[buf][0][0] = ra[0]; bf[buf][0][1] = ra[2];
        bf[buf][1][0] = ra[1]; bf[buf][1][1] = ra[3];
        bf[buf][2][0] = rb[0]; bf[buf][2][1] = rb[2];
        bf[buf][3][0] = rb[1]; bf[buf][3][1] = rb[3];
    };

    uint32_t rd_off = 0;
    uint32_t wr_off = 2 * STAGE_STRIDE;

    cp_async_wait<1>();
    __syncthreads();

    for (int kt = 0; kt < KT; ++kt) {
        load_b(0, rd_off, 0);
        ldmatrix_x4_u32(af[0], sA_rd[0][0] + rd_off);
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (i + 1 < MT) ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd[i + 1][0] + rd_off);
            else            load_b(1, rd_off, 1);
            const int cur = i & 1;
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                mma_f16_m16n8k16_f32(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                                     af[cur][0], af[cur][1], af[cur][2], af[cur][3],
                                     bf[0][j][0], bf[0][j][1]);
        }

        if (kt + 2 < KT) issue_stage(wr_off);
        cp_async_commit();

        ldmatrix_x4_u32(af[0], sA_rd[0][1] + rd_off);
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (i + 1 < MT) ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd[i + 1][1] + rd_off);
            const int cur = i & 1;
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                mma_f16_m16n8k16_f32(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                                     af[cur][0], af[cur][1], af[cur][2], af[cur][3],
                                     bf[1][j][0], bf[1][j][1]);
        }

        rd_off = (rd_off == 2 * STAGE_STRIDE) ? 0 : (rd_off + STAGE_STRIDE);
        wr_off = (wr_off == 2 * STAGE_STRIDE) ? 0 : (wr_off + STAGE_STRIDE);

        if (kt + 1 < KT) {
            cp_async_wait<1>();
            __syncthreads();
        }
    }

    cp_async_wait<0>();
    __syncthreads();

    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if constexpr (HAS_SVH) {
        load4_f32(svh + bn, lane, sv0, sv1, sv2, sv3);
    }
    float bi0 = 0.0f, bi1 = 0.0f, bi2 = 0.0f, bi3 = 0.0f;
    if constexpr (HAS_BIAS) {
        load4_f32(bias + bn, lane, bi0, bi1, bi2, bi3);
    }

    // All 64 rows fit in a single epilogue pass (64 * 132 * 4B = 33,792 B <= 36,864 B)
    float* s_ep = reinterpret_cast<float*>(smem);
    const int g = lane >> 2;
    const int t = lane & 3;
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int col = wn * WN + j * 8 + t * 2;
            const int ep_r0 = wm * WM + i * 16 + g;
            const int ep_r1 = ep_r0 + 8;
            *reinterpret_cast<float2*>(s_ep + ep_r0 * EP_STRIDE + col) = make_float2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<float2*>(s_ep + ep_r1 * EP_STRIDE + col) = make_float2(acc[i][j][2], acc[i][j][3]);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        const int r = warp + rr * 8;
        const int grow = bm + r;
        if (grow >= M) continue;

        float4 vf = reinterpret_cast<const float4*>(s_ep + r * EP_STRIDE)[lane];
        had_128_warp_f32(vf.x, vf.y, vf.z, vf.w, lane, kHad128Scale);
        if constexpr (HAS_SVH) {
            vf.x *= sv0; vf.y *= sv1; vf.z *= sv2; vf.w *= sv3;
        }
        if constexpr (HAS_BIAS) {
            vf.x += bi0; vf.y += bi1; vf.z += bi2; vf.w += bi3;
        }
        apply_epilogue4_f32(vf.x, vf.y, vf.z, vf.w, epilogue, epilogue_param, inv_epilogue_param);
        store4_from_f32(Y + static_cast<size_t>(grow) * ldy + bn, lane, vf.x, vf.y, vf.z, vf.w);
    }
}

// ============================================================================
// Wave N5: Upgraded Pure-MMA Dense INT8-TC (`BM=64` & `BM=128`, PDL + MaxShared)
//   + Single-Read Batched `had_128_quant_int8` + Batched `recon_int8` + Batched `igemm`!
// ============================================================================
// Keeps pure-MMA `igemm` at full RTX 5090 INT8 Tensor Core throughput (zero per-M-tile dequant!),
// eliminates duplicate `X[T, K]` reads across `QKVZ` (P=4) & `QSA QKV` (P=3), fuses tiny-N `QSA K/V`
// into full-GPU batched waves, adds low-reg `BM=64` (`36 KB`, `r<=80`, `2 CTAs/SM`) for narrow-N
// (`N<=3072`) & 2-stream co-residency, and overlaps `had_q8 -> recon -> igemm` via Blackwell PDL!
// 100% 0-bit exact parity (`diff_bits == 0`) with legacy `igemm_had_dequant_kernel` (`cos >= 0.99995`)!

struct BatchedPrefillSuhParams {
    const half* suh[kMaxBatchedProjsInternal];
    int         proj_a_idx[kMaxBatchedProjsInternal];
    int         num_unique;
};

// Single-read batched (X * suh[u]) @ H_128 -> symmetric INT8 for U in [1..4] unique suh vectors.
// Reads X[row, K] ONCE into SMEM (s_x), then emits U rotated INT8 rows without re-reading X from HBM!
// Dynamic SMEM = K * (sizeof(InT) + sizeof(half)) bytes (12 KB @ K=3072 FP16 <= 48 KB).
template <typename InT>
__global__ __launch_bounds__(256)
void had_128_quant_int8_batched_smem_kernel(
    const InT*              __restrict__ in_ptr,
    BatchedPrefillSuhParams              sp,
    int8_t*                 __restrict__ out_i8_all, // [U, rows, cols]
    float*                  __restrict__ rs_all,     // [U, rows]
    const int rows,
    const int cols
) {
    pdl_wait();
    extern __shared__ uint8_t s_dyn_b[];
    InT*  s_x = reinterpret_cast<InT*>(s_dyn_b);
    half* s_h = reinterpret_cast<half*>(s_dyn_b + static_cast<size_t>(cols) * sizeof(InT));
    __shared__ float s_amax[8];
    __shared__ float s_inv_scale;

    const int row    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int blocks = cols >> 7;

    // 1. Cooperative coalesced single read of X[row, :] into SMEM
    const InT* x_row = in_ptr + static_cast<size_t>(row) * cols;
    if constexpr (sizeof(InT) == 2) {
        const int u4_cnt = cols >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(x_row);
        uint4*       dst4 = reinterpret_cast<uint4*>(s_x);
        for (int i = tid; i < u4_cnt; i += 256) dst4[i] = src4[i];
    } else {
        const int u4_cnt = cols >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(x_row);
        uint4*       dst4 = reinterpret_cast<uint4*>(s_x);
        for (int i = tid; i < u4_cnt; i += 256) dst4[i] = src4[i];
    }
    __syncthreads();

    const int vecs = cols >> 2;
    for (int u = 0; u < sp.num_unique; ++u) {
        if (u > 0) __syncthreads();
        const half* suh_u = (u == 0) ? sp.suh[0] : (u == 1) ? sp.suh[1] : (u == 2) ? sp.suh[2] : sp.suh[3];

        float local_amax = 0.0f;
        for (int ch = warp; ch < blocks; ch += 8) {
            float v0, v1, v2, v3;
            load4_f32(s_x + ch * 128, lane, v0, v1, v2, v3);
            if (suh_u != nullptr) {
                float s0, s1, s2, s3;
                load4_f32(suh_u + ch * 128, lane, s0, s1, s2, s3);
                v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
            }
            had_128_warp_f32(v0, v1, v2, v3, lane, kHad128Scale);
            local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            store4_from_f32(s_h + ch * 128, lane, v0, v1, v2, v3);
        }

        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, d));
        }
        if (lane == 0) s_amax[warp] = local_amax;
        __syncthreads();

        if (tid == 0) {
            float am = s_amax[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) am = fmaxf(am, s_amax[w]);
            rs_all[static_cast<size_t>(u) * rows + row] = am * (1.0f / 127.0f);
            s_inv_scale = (am > 0.0f) ? (127.0f / am) : 0.0f;
        }
        __syncthreads();

        const float inv_scale = s_inv_scale;
        int8_t* q_row = out_i8_all + (static_cast<size_t>(u) * rows + row) * cols;
        for (int i = tid; i < vecs; i += 256) {
            float v0, v1, v2, v3;
            load4_f32(s_h, i, v0, v1, v2, v3);
            int q0 = max(-127, min(127, __float2int_rn(v0 * inv_scale)));
            int q1 = max(-127, min(127, __float2int_rn(v1 * inv_scale)));
            int q2 = max(-127, min(127, __float2int_rn(v2 * inv_scale)));
            int q3 = max(-127, min(127, __float2int_rn(v3 * inv_scale)));
            const uint32_t p01 = __byte_perm(static_cast<uint32_t>(q0), static_cast<uint32_t>(q1), 0x0040u);
            const uint32_t p23 = __byte_perm(static_cast<uint32_t>(q2), static_cast<uint32_t>(q3), 0x0040u);
            reinterpret_cast<uint32_t*>(q_row)[i] = __byte_perm(p01, p23, 0x5410u);
        }
    }
    pdl_trigger();
}

// Single-launch batched INT8 weight reconstruction across P in {2..4} projections for a contiguous N-slice!
// Grid: (slice_chunks * 4, K / 128), Block: 256. PDL-safe (loads & decodes static trellis before pdl_wait!).
template <int BITS_X2, typename OutT>
__global__ __launch_bounds__(256)
void reconstruct_int8_nk_batched_kernel(
    BatchedProjParams<OutT> pr,
    int8_t* __restrict__    out_nk,       // [slice_chunks * 128, K]
    const int               chunk_start,  // starting global 128-col chunk index
    const int               K
) {
    constexpr int kTileU16  = 8 * BITS_X2;
    constexpr int kTileU32  = 4 * BITS_X2;
    constexpr int kWarpInt4 = 2 * BITS_X2;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kb   = blockIdx.y;
    const int nb32 = blockIdx.x;

    const int global_nb32  = chunk_start * 4 + nb32;
    const int global_nb128 = global_nb32 >> 2;
    const int sub32        = global_nb32 & 3;

    const uint16_t* trellis; const half *suh, *svh, *bias; OutT* Y;
    int N_p, local_nb128; Exl3Epilogue ep; float ep_p, inv_ep_p;
    select_batched_proj(pr, global_nb128, trellis, suh, svh, bias, Y, N_p, local_nb128, ep, ep_p, inv_ep_p);
    const int n_tiles_full  = N_p >> 4;
    const int n_tile_offset = local_nb128 * 8 + sub32 * 2;

    __shared__ uint32_t s_packed[8][2][kTileU32];
    __shared__ uint32_t s_out[32][36];

    const uint16_t* gp = trellis +
        (static_cast<size_t>(kb * 8 + warp) * n_tiles_full + n_tile_offset) * kTileU16;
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

    const int row_n = tid >> 3;
    const int vec_k = tid & 7;
    const int4 val = reinterpret_cast<const int4*>(s_out[row_n])[vec_k];
    pdl_wait();
    reinterpret_cast<int4*>(out_nk)[static_cast<size_t>(nb32 * 32 + row_n) * (K >> 4) + kb * 8 + vec_k] = val;
    pdl_trigger();
}

// Shared Pure-MMA INT8-TC GEMM body (`BM in {64, 128}`, `BN=128`, `BK=64`, PDL-enabled, 0-bit exact!).
// BM=64: 36 KB SMEM, <=80 regs (2 CTAs/SM, full GPU on N<=3072 + 2-stream co-residency with MoE!).
// BM=128: 48 KB SMEM, ~120 regs (peak Tensor Core throughput on N>=4096 & QKVZ!).
template <int BM, typename OutT>
__device__ __forceinline__ void igemm_had_dequant_body(
    const int8_t* __restrict__ A,          // [M, K] int8
    const int8_t* __restrict__ B,          // [N_slice, K] int8
    OutT*         __restrict__ Y,          // [M, ldy]
    const float*  __restrict__ row_scales, // [M]
    const half*   __restrict__ svh,        // [N_full] or nullptr
    const half*   __restrict__ bias,       // [N_full] or nullptr
    const float        w_scale_r,
    const int          M,
    const int          K,
    const int64_t      ldy,
    const int          bm,
    const int          bn_b,               // col offset inside B slice (multiple of 128)
    const int          bn_y,               // col offset inside Y / svh / bias (multiple of 128)
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param
) {
    static_assert(BM == 64 || BM == 128, "igemm_had_dequant_body supports BM in {64, 128}");
    constexpr int BN = 128, BK = 64;
    constexpr int WM = BM / 2;   // 32 (BM=64) or 64 (BM=128)
    constexpr int WN = 32;
    constexpr int MT = WM / 16;  // 2 or 4
    constexpr int NT = WN / 8;   // 4
    constexpr int STAGES = 3;
    constexpr int A_STAGE = BM * BK;
    constexpr int B_STAGE = BN * BK;
    constexpr int STAGE_STRIDE = A_STAGE + B_STAGE; // 12288 B (BM=64) or 16384 B (BM=128)
    constexpr int SMEM_BYTES   = STAGES * STAGE_STRIDE; // 36864 B (BM=64) or 49152 B (BM=128)
    constexpr int EP_STRIDE    = 132;

    __shared__ __align__(64) int8_t smem[SMEM_BYTES];
    const uint32_t smem_base = smem_u32(smem);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;

    const int r0  = tid >> 2;
    const int ch0 = tid & 3;
    const int r1  = r0 + 64;
    const int sw0 = ch0 ^ ((r0 >> 1) & 3);
    const int sw1 = ch0 ^ ((r1 >> 1) & 3);
    const bool pred0 = (bm + r0) < M;
    const bool pred1 = (BM == 128) && ((bm + r1) < M);

    const int8_t* gA0 = A + static_cast<size_t>(pred0 ? (bm + r0) : 0) * K + ch0 * 16;
    const int8_t* gA1 = (BM == 128) ? (A + static_cast<size_t>(pred1 ? (bm + r1) : 0) * K + ch0 * 16) : nullptr;
    const int8_t* gB0 = B + static_cast<size_t>(bn_b + r0) * K + ch0 * 16;
    const int8_t* gB1 = B + static_cast<size_t>(bn_b + r1) * K + ch0 * 16;

    const uint32_t sA_wr0 = smem_base + r0 * BK + sw0 * 16;
    const uint32_t sA_wr1 = (BM == 128) ? (smem_base + r1 * BK + sw1 * 16) : 0u;
    const uint32_t sB_wr0 = smem_base + A_STAGE + r0 * BK + sw0 * 16;
    const uint32_t sB_wr1 = smem_base + A_STAGE + r1 * BK + sw1 * 16;

    const int lrow = lane & 15;
    const int lchunk = lane >> 4;
    const int sw_lrow = (lrow >> 1) & 3;
    const uint32_t sA_rd0 = smem_base + static_cast<uint32_t>((wm * WM + lrow) * BK + (lchunk ^ sw_lrow) * 16);
    const uint32_t sB_rd0 = smem_base + static_cast<uint32_t>(A_STAGE + (wn * WN + lrow) * BK + (lchunk ^ sw_lrow) * 16);

    int32_t acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    const int KT = K / BK;
    auto issue_stage = [&](uint32_t st_off) {
        cp_async_cg_16_u32(sA_wr0 + st_off, gA0, pred0);
        if constexpr (BM == 128) {
            cp_async_cg_16_u32(sA_wr1 + st_off, gA1, pred1);
            gA1 += BK;
        }
        cp_async_cg_16_u32_unpred(sB_wr0 + st_off, gB0);
        cp_async_cg_16_u32_unpred(sB_wr1 + st_off, gB1);
        gA0 += BK; gB0 += BK; gB1 += BK;
    };

    pdl_wait();

    if (0 < KT) issue_stage(0);
    cp_async_commit();
    if (1 < KT) issue_stage(STAGE_STRIDE);
    cp_async_commit();

    uint32_t af[2][4];
    uint32_t bf[NT][2];
    auto load_b = [&](uint32_t b_base, uint32_t st_off) {
        uint32_t ra[4], rb[4];
        ldmatrix_x4_u32(ra, b_base + st_off);
        ldmatrix_x4_u32(rb, b_base + 16u * BK + st_off);
        bf[0][0] = ra[0]; bf[0][1] = ra[2];
        bf[1][0] = ra[1]; bf[1][1] = ra[3];
        bf[2][0] = rb[0]; bf[2][1] = rb[2];
        bf[3][0] = rb[1]; bf[3][1] = rb[3];
    };

    uint32_t rd_off = 0;
    uint32_t wr_off = 2 * STAGE_STRIDE;

    cp_async_wait<1>();
    __syncthreads();

    for (int kt = 0; kt < KT; ++kt) {
        load_b(sB_rd0, rd_off);
        ldmatrix_x4_u32(af[0], sA_rd0 + rd_off);
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (i + 1 < MT) ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd0 + static_cast<uint32_t>((i + 1) * 16 * BK) + rd_off);
            const int cur = i & 1;
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                mma_s8_m16n8k32_s32(acc[i][j], af[cur], bf[j]);
        }

        if (kt + 2 < KT) issue_stage(wr_off);
        cp_async_commit();

        load_b(sB_rd0 ^ 32u, rd_off);
        ldmatrix_x4_u32(af[0], (sA_rd0 ^ 32u) + rd_off);
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (i + 1 < MT) ldmatrix_x4_u32(af[(i + 1) & 1], (sA_rd0 ^ 32u) + static_cast<uint32_t>((i + 1) * 16 * BK) + rd_off);
            const int cur = i & 1;
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                mma_s8_m16n8k32_s32(acc[i][j], af[cur], bf[j]);
        }

        rd_off = (rd_off == 2 * STAGE_STRIDE) ? 0 : (rd_off + STAGE_STRIDE);
        wr_off = (wr_off == 2 * STAGE_STRIDE) ? 0 : (wr_off + STAGE_STRIDE);

        if (kt + 1 < KT) {
            cp_async_wait<1>();
            __syncthreads();
        }
    }

    cp_async_wait<0>();
    pdl_trigger();
    __syncthreads();

    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh != nullptr) load4_f32(svh + bn_y, lane, sv0, sv1, sv2, sv3);
    float bi0 = 0.0f, bi1 = 0.0f, bi2 = 0.0f, bi3 = 0.0f;
    if (bias != nullptr) load4_f32(bias + bn_y, lane, bi0, bi1, bi2, bi3);

    int32_t* s_ep = reinterpret_cast<int32_t*>(smem);
    const int g = lane >> 2;
    const int t = lane & 3;

    auto finish_row4 = [&](float& h0, float& h1, float& h2, float& h3, int grow) {
        const float sc = row_scales[grow] * w_scale_r;
        had_128_warp_f32(h0, h1, h2, h3, lane, sc);
        if (svh != nullptr && bias != nullptr) {
            h0 = fmaf(h0, sv0, bi0); h1 = fmaf(h1, sv1, bi1);
            h2 = fmaf(h2, sv2, bi2); h3 = fmaf(h3, sv3, bi3);
        } else if (svh != nullptr) {
            h0 *= sv0; h1 *= sv1; h2 *= sv2; h3 *= sv3;
        } else if (bias != nullptr) {
            h0 += bi0; h1 += bi1; h2 += bi2; h3 += bi3;
        }
        apply_epilogue4_f32(h0, h1, h2, h3, epilogue, epilogue_param, inv_epilogue_param);
        store4_from_f32(Y + static_cast<size_t>(grow) * ldy + bn_y, lane, h0, h1, h2, h3);
    };

    if constexpr (BM == 128) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            if (p > 0) __syncthreads();
            const int i_base = p * 2;
            #pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
                const int i = i_base + ii;
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int col   = wn * WN + j * 8 + t * 2;
                    const int ep_r0 = wm * 32 + ii * 16 + g;
                    const int ep_r1 = ep_r0 + 8;
                    *reinterpret_cast<int2*>(s_ep + ep_r0 * EP_STRIDE + col) = make_int2(acc[i][j][0], acc[i][j][1]);
                    *reinterpret_cast<int2*>(s_ep + ep_r1 * EP_STRIDE + col) = make_int2(acc[i][j][2], acc[i][j][3]);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int r = warp + rr * 8;
                const int local_m = (r < 32) ? (i_base * 16 + r) : (64 + i_base * 16 + (r - 32));
                const int grow = bm + local_m;
                if (grow >= M) continue;
                const int4 vi = reinterpret_cast<const int4*>(s_ep + r * EP_STRIDE)[lane];
                float h0 = static_cast<float>(vi.x), h1 = static_cast<float>(vi.y);
                float h2 = static_cast<float>(vi.z), h3 = static_cast<float>(vi.w);
                finish_row4(h0, h1, h2, h3, grow);
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (i > 0) __syncthreads();
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int col = wn * WN + j * 8 + t * 2;
                const int r0  = wm * 16 + g;
                const int r1  = r0 + 8;
                *reinterpret_cast<int2*>(s_ep + r0 * EP_STRIDE + col) = make_int2(acc[i][j][0], acc[i][j][1]);
                *reinterpret_cast<int2*>(s_ep + r1 * EP_STRIDE + col) = make_int2(acc[i][j][2], acc[i][j][3]);
            }
            __syncthreads();

            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int r_ep = warp + rr * 8;
                const int local_m = (r_ep < 16) ? (i * 16 + r_ep) : (32 + i * 16 + (r_ep - 16));
                const int grow = bm + local_m;
                if (grow >= M) continue;
                const int4 vi = reinterpret_cast<const int4*>(s_ep + r_ep * EP_STRIDE)[lane];
                float h0 = static_cast<float>(vi.x), h1 = static_cast<float>(vi.y);
                float h2 = static_cast<float>(vi.z), h3 = static_cast<float>(vi.w);
                finish_row4(h0, h1, h2, h3, grow);
            }
        }
    }
}

template <int BM, typename OutT>
__global__ __launch_bounds__(256, 2)
void igemm_had_dequant_pdl_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    OutT*         __restrict__ Y,
    const float*  __restrict__ row_scales,
    const half*   __restrict__ svh,
    const half*   __restrict__ bias,
    const float        w_scale_r,
    const int          M,
    const int          N_slice,
    const int          K,
    const int64_t      ldy,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param
) {
    (void)N_slice;
    constexpr int GROUP_M = 8;
    const int grid_n     = gridDim.x;
    const int grid_m     = gridDim.y;
    const int bid        = blockIdx.y * grid_n + blockIdx.x;
    const int group_size = GROUP_M * grid_n;
    const int group      = bid / group_size;
    const int first_m    = group * GROUP_M;
    const int gm_eff     = min(GROUP_M, grid_m - first_m);
    const int in_group   = bid - group * group_size;
    const int bm         = (first_m + in_group % gm_eff) * BM;
    const int bn         = (in_group / gm_eff) * 128;

    igemm_had_dequant_body<BM, OutT>(
        A, B, Y, row_scales, svh, bias, w_scale_r, M, K, ldy, bm, bn, bn,
        epilogue, epilogue_param, inv_epilogue_param);
}

template <int BM, typename OutT>
__global__ __launch_bounds__(256, 2)
void batched_igemm_had_dequant_kernel(
    const int8_t*           __restrict__ A_all,   // [U, M, K]
    const int8_t*           __restrict__ B_slice, // [slice_chunks * 128, K]
    const float*            __restrict__ rs_all,  // [U, M]
    BatchedProjParams<OutT>              pr,
    BatchedPrefillSuhParams              sp,
    const float                          w_scale_r,
    const int                            M,
    const int                            K,
    const int                            chunk_start
) {
    constexpr int GROUP_M = 8;
    const int grid_n     = gridDim.x;
    const int grid_m     = gridDim.y;
    const int bid        = blockIdx.y * grid_n + blockIdx.x;
    const int group_size = GROUP_M * grid_n;
    const int group      = bid / group_size;
    const int first_m    = group * GROUP_M;
    const int gm_eff     = min(GROUP_M, grid_m - first_m);
    const int in_group   = bid - group * group_size;
    const int bm         = (first_m + in_group % gm_eff) * BM;
    const int slice_nb   = in_group / gm_eff;
    const int global_nb  = chunk_start + slice_nb;

    const uint16_t* trellis; const half *suh, *svh, *bias; OutT* Y;
    int N_p, local_nb; Exl3Epilogue ep; float ep_p, inv_ep_p;
    const int p = select_batched_proj(pr, global_nb, trellis, suh, svh, bias, Y, N_p, local_nb, ep, ep_p, inv_ep_p);
    const int a_idx = (p == 0) ? sp.proj_a_idx[0] : (p == 1) ? sp.proj_a_idx[1] : (p == 2) ? sp.proj_a_idx[2] : sp.proj_a_idx[3];

    const int8_t* A_p  = A_all  + static_cast<size_t>(a_idx) * static_cast<size_t>(M) * K;
    const float*  rs_p = rs_all + static_cast<size_t>(a_idx) * static_cast<size_t>(M);
    igemm_had_dequant_body<BM, OutT>(
        A_p, B_slice, Y, rs_p, svh, bias, w_scale_r, M, K, static_cast<int64_t>(N_p),
        bm, slice_nb * 128, local_nb * 128, ep, ep_p, inv_ep_p);
}

} // namespace detail

template <typename InT, typename OutT>
inline cudaError_t exl3_mul1_gemm_prefill(
    const InT*      X,
    const uint16_t* trellis,
    const half*     suh,
    const half*     svh,
    OutT*           Y,
    int             T,
    int             K,
    int             N,
    int             bits_x2,
    void*           workspace,
    size_t          workspace_bytes,
    cudaStream_t    stream         = nullptr,
    const half*     bias           = nullptr,
    PrefillMode     mode           = PrefillMode::AUTO,
    Exl3Epilogue    epilogue       = Exl3Epilogue::NONE,
    float           epilogue_param = 16.0f
) {
    if (T <= 0 || K <= 0 || N <= 0) return cudaSuccess;
    if ((K & 127) != 0 || (N & 127) != 0 || !is_supported_bits_x2(bits_x2) || workspace == nullptr) {
        return cudaErrorInvalidValue;
    }

    const float inv_ep_param = (epilogue_param > 0.0f) ? (1.0f / epilogue_param) : 0.0f;

#ifdef OPTC_EXL3_CODEBOOK_MCG
    if (mode == PrefillMode::INT8_TC) return cudaErrorNotSupported;
    const bool use_int8 = false;
#else
    const bool use_int8 = (mode == PrefillMode::INT8_TC) ||
                          (mode == PrefillMode::AUTO && bits_x2 <= 10 && K <= 24576);
#endif

    const uintptr_t raw = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
    const size_t pad = static_cast<size_t>(aligned - raw);
    if (pad >= workspace_bytes) return cudaErrorInvalidValue;

    uint8_t* p = reinterpret_cast<uint8_t*>(aligned);
    size_t rem = workspace_bytes - pad;

    const bool has_svh  = (svh != nullptr);
    const bool has_bias = (bias != nullptr);

    if (use_int8) {
        const auto& ctrl = dispatch_control();
        const bool enable_pdl = (ctrl.enable_pdl != 0);
        const int  dp_mode    = ctrl.dense_prefill_mode;
        const size_t xq_bytes = align_up_256(static_cast<size_t>(T) * static_cast<size_t>(K) * sizeof(int8_t));
        const size_t rs_bytes = align_up_256(static_cast<size_t>(T) * sizeof(float));
        if (rem < xq_bytes + rs_bytes + static_cast<size_t>(128) * K) return cudaErrorInvalidValue;

        int8_t* xq = reinterpret_cast<int8_t*>(p); p += xq_bytes; rem -= xq_bytes;
        float*  rs = reinterpret_cast<float*>(p);  p += rs_bytes; rem -= rs_bytes;
        int8_t* wq = reinterpret_cast<int8_t*>(p);

        cudaError_t err = had_128_quant_int8<InT>(X, xq, rs, suh, T, K, stream);
        if (err != cudaSuccess) return err;

        int max_slice_n = static_cast<int>((rem / static_cast<size_t>(K)) & ~127ULL);
        if (max_slice_n < 128) return cudaErrorInvalidValue;
        if (max_slice_n > 32768) max_slice_n = 32768;

        int slice_n = N;
        if (N > max_slice_n) {
            const int n_slices = (N + max_slice_n - 1) / max_slice_n;
            slice_n = (((N + n_slices - 1) / n_slices + 127) / 128) * 128;
            if (slice_n > max_slice_n) slice_n = max_slice_n;
        }

        const float w_scale_r = kMul1Int8Scale * kHad128Scale;
        const bool use_bm64 = (dp_mode == 1) || (dp_mode < 0 && T < 128);

        for (int n_start = 0; n_start < N; n_start += slice_n) {
            const int n_cur = (n_start + slice_n <= N) ? slice_n : (N - n_start);
            err = reconstruct_int8_nk_slice(trellis, wq, K, N, n_start, n_cur, bits_x2, stream);
            if (err != cudaSuccess) return err;

            const half* svh_s  = has_svh  ? (svh + n_start)  : nullptr;
            const half* bias_s = has_bias ? (bias + n_start) : nullptr;
            OutT*       Y_s    = Y + n_start;

            if (dp_mode == 0) {
                // Legacy non-PDL BM=128 control path for paired CTL benchmarking
                const dim3 grid(n_cur / 128, (T + 127) / 128);
                auto launch_igemm = [&](auto sv_tag, auto bi_tag) {
                    constexpr bool S = decltype(sv_tag)::value;
                    constexpr bool B = decltype(bi_tag)::value;
                    detail::igemm_had_dequant_kernel<OutT, S, B><<<grid, 256, 0, stream>>>(
                        xq, wq, Y_s, rs, svh_s, bias_s, w_scale_r, T, n_cur, K, static_cast<int64_t>(N),
                        epilogue, epilogue_param, inv_ep_param);
                };
                if (has_svh && has_bias)      launch_igemm(std::true_type{},  std::true_type{});
                else if (has_svh)             launch_igemm(std::true_type{},  std::false_type{});
                else if (has_bias)            launch_igemm(std::false_type{}, std::true_type{});
                else                          launch_igemm(std::false_type{}, std::false_type{});
                err = cudaPeekAtLastError();
                if (err != cudaSuccess) return err;
            } else {
                auto launch_pdl = [&](auto bm_tag) -> cudaError_t {
                    constexpr int BM_V = decltype(bm_tag)::value;
                    auto kfn = detail::igemm_had_dequant_pdl_kernel<BM_V, OutT>;
                    if constexpr (BM_V == 128) {
                        static bool carveout_done = false;
                        if (!carveout_done) {
                            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                            if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
                                cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                     cudaSharedmemCarveoutMaxShared);
                                carveout_done = true;
                            }
                        }
                    }
                    const dim3 grid(n_cur / 128, (T + BM_V - 1) / BM_V);
                    return detail::launch_exl3_kernel(
                        enable_pdl, grid, dim3(256), 0, stream,
                        kfn, xq, wq, Y_s, rs, svh_s, bias_s, w_scale_r, T, n_cur, K, static_cast<int64_t>(N),
                        epilogue, epilogue_param, inv_ep_param);
                };
                err = use_bm64 ? launch_pdl(std::integral_constant<int, 64>{})
                               : launch_pdl(std::integral_constant<int, 128>{});
                if (err != cudaSuccess) return err;
            }
        }
        return cudaSuccess;
    } else {
        const size_t xh_bytes = align_up_256(static_cast<size_t>(T) * static_cast<size_t>(K) * sizeof(half));
        if (rem < xh_bytes + static_cast<size_t>(128) * K * sizeof(half)) return cudaErrorInvalidValue;

        half* xh = reinterpret_cast<half*>(p); p += xh_bytes; rem -= xh_bytes;
        half* wh = reinterpret_cast<half*>(p);

        cudaError_t err = had_128_transform<InT, half>(X, xh, suh, nullptr, T, K, stream);
        if (err != cudaSuccess) return err;

        int max_slice_n = static_cast<int>((rem / (static_cast<size_t>(K) * sizeof(half))) & ~127ULL);
        if (max_slice_n < 128) return cudaErrorInvalidValue;
        if (max_slice_n > 32768) max_slice_n = 32768;

        int slice_n = N;
        if (N > max_slice_n) {
            const int n_slices = (N + max_slice_n - 1) / max_slice_n;
            slice_n = (((N + n_slices - 1) / n_slices + 127) / 128) * 128;
            if (slice_n > max_slice_n) slice_n = max_slice_n;
        }

        for (int n_start = 0; n_start < N; n_start += slice_n) {
            const int n_cur = (n_start + slice_n <= N) ? slice_n : (N - n_start);
            err = reconstruct_fp16_nk_slice(trellis, wh, K, N, n_start, n_cur, bits_x2, stream);
            if (err != cudaSuccess) return err;

            const half* svh_s  = has_svh  ? (svh + n_start)  : nullptr;
            const half* bias_s = has_bias ? (bias + n_start) : nullptr;
            OutT*       Y_s    = Y + n_start;
            const dim3  grid(n_cur / 128, (T + 63) / 64);

            auto launch_hgemm = [&](auto sv_tag, auto bi_tag) {
                constexpr bool S = decltype(sv_tag)::value;
                constexpr bool B = decltype(bi_tag)::value;
                detail::hgemm_had_dequant_kernel<OutT, S, B><<<grid, 256, 0, stream>>>(
                    xh, wh, Y_s, svh_s, bias_s, T, n_cur, K, static_cast<int64_t>(N),
                    epilogue, epilogue_param, inv_ep_param);
            };
            if (has_svh && has_bias)      launch_hgemm(std::true_type{},  std::true_type{});
            else if (has_svh)             launch_hgemm(std::true_type{},  std::false_type{});
            else if (has_bias)            launch_hgemm(std::false_type{}, std::true_type{});
            else                          launch_hgemm(std::false_type{}, std::false_type{});

            err = cudaPeekAtLastError();
            if (err != cudaSuccess) return err;
        }
        return cudaSuccess;
    }
}

// ============================================================================
// Unified Auto-Dispatch Entry Point (T=1..64 -> Decode/Verify, T>64 -> Prefill)
// ============================================================================

template <typename InT, typename OutT>
inline cudaError_t exl3_mul1_gemm(
    const InT*      X,
    const uint16_t* trellis,
    const half*     suh,
    const half*     svh,
    OutT*           Y,
    int             T,
    int             K,
    int             N,
    int             bits_x2,
    void*           workspace,
    size_t          workspace_bytes,
    cudaStream_t    stream         = nullptr,
    const half*     bias           = nullptr,
    PrefillMode     prefill_mode   = PrefillMode::AUTO,
    Exl3Epilogue    epilogue       = Exl3Epilogue::NONE,
    float           epilogue_param = 16.0f,
    uint32_t*       fsk_done       = nullptr
) {
    // Wave F1-C / F2-A4: RTX 5090 silicon-proven SAM T=17..64 decode_t32/t64 crossover under PrefillMode::AUTO:
    //   - T <= 32: decode<32> beats recon_int8+igemm across 100% of shapes (`1.23x-2.59x`, `-2.08 ms` on Flash-Next!).
    //   - T in [33..64]: decode_t64 wins when `(N <= 4096 && K >= 512) || N >= 65536 || bits_x2 > 10` (adds shared_down `-0.16 ms/48L`!).
#ifdef OPTC_EXL3_CODEBOOK_MCG
    const bool use_dec = (T <= 32);
#else
    const int req_max_t = dispatch_control().decode_t64_max_t;
    const bool t64_wins = (T <= 32) || (N <= 4096 && K >= 512) || (N >= 65536) || (bits_x2 > 10);
    const bool use_dec  = (T <= 16) ||
        (prefill_mode == PrefillMode::AUTO && workspace != nullptr && T <= 64 &&
         ((req_max_t > 0) ? (T <= req_max_t) : t64_wins));
#endif
    if (use_dec) {
        return exl3_mul1_gemm_decode<InT, OutT>(
            X, trellis, suh, svh, Y, T, K, N, bits_x2, workspace, workspace_bytes,
            stream, bias, false, epilogue, epilogue_param, fsk_done);
    }
    return exl3_mul1_gemm_prefill<InT, OutT>(
        X, trellis, suh, svh, Y, T, K, N, bits_x2, workspace, workspace_bytes,
        stream, bias, prefill_mode, epilogue, epilogue_param);
}

template <typename InT, typename OutT, bool ALLOW_ACTIVE_T = false>
inline cudaError_t exl3_mul1_gemm_batched_proj(
    const InT*                       X,
    const Exl3BatchedProjItem<OutT>* projs,
    int                              num_projs,
    int                              T,
    int                              K,
    void*                            workspace,
    size_t                           workspace_bytes,
    cudaStream_t                     stream       = nullptr,
    PrefillMode                      prefill_mode = PrefillMode::AUTO,
    const int32_t*                   d_active_T   = nullptr
) {
    if (num_projs <= 0 || T <= 0 || K <= 0) return cudaSuccess;
    if (projs == nullptr || (K & 127) != 0) return cudaErrorInvalidValue;

    int total_N_probe = 0;
    bool all_i8_probe = true;
    for (int p = 0; p < num_projs; ++p) {
        total_N_probe += projs[p].N;
        if (projs[p].bits_x2 > 10) all_i8_probe = false;
    }
    const int req_max_t = dispatch_control().decode_t64_max_t;
    const bool t64_wins = (T <= 32) || (total_N_probe <= 4096 && K >= 512) || (total_N_probe >= 65536) || !all_i8_probe;
    const bool use_dec_t64 = (T <= 16) ||
        (prefill_mode == PrefillMode::AUTO && workspace != nullptr && T <= 64 &&
         ((req_max_t > 0) ? (T <= req_max_t) : t64_wins));

    if (num_projs == 1) {
        const auto& q = projs[0];
        if (use_dec_t64) {
            return exl3_mul1_gemm_decode<InT, OutT, ALLOW_ACTIVE_T>(
                X, q.trellis, q.suh, q.svh, q.Y, T, K, q.N, q.bits_x2,
                workspace, workspace_bytes, stream, q.bias, false, q.epilogue, q.epilogue_param, nullptr, d_active_T);
        }
        return exl3_mul1_gemm_prefill<InT, OutT>(
            X, q.trellis, q.suh, q.svh, q.Y, T, K, q.N, q.bits_x2,
            workspace, workspace_bytes, stream, q.bias, prefill_mode, q.epilogue, q.epilogue_param);
    }

    // Wave N5: Batched Prefill Pure-MMA INT8-TC (`T > max_dec_t` or explicit `PrefillMode`, `QKVZ P=4` & `QSA QKV P=3`)!
    // Reads `X[T, K]` ONCE across all unique `suh` vectors, runs batched `recon_int8` + batched pure-MMA `igemm`
    // (kills tiny-N `QSA K/V` 19%-GPU stalls, cuts 36% duplicate `had_q8` X reads, and overlaps via PDL!).
    if (!use_dec_t64 && T > 16 && num_projs >= 2 && num_projs <= kMaxBatchedProjs && workspace != nullptr) {
        const auto& ctrl = dispatch_control();
        const int dp_mode = ctrl.dense_prefill_mode;
        bool all_valid_i8 = true;
        bool uniform_bx2  = true;
        const int bx2_0   = projs[0].bits_x2;
        int total_N = 0;
        detail::BatchedProjParams<OutT> pr{};
        detail::BatchedPrefillSuhParams sp{};
        pr.num_projs = num_projs;
        pr.chunk_off[0] = 0;
        sp.num_unique = 0;
        for (int p = 0; p < num_projs; ++p) {
            const auto& q = projs[p];
            if (q.N <= 0 || (q.N & 127) != 0 || !is_supported_bits_x2(q.bits_x2)) return cudaErrorInvalidValue;
            if (q.bits_x2 > 10) all_valid_i8 = false;
            if (q.bits_x2 != bx2_0) uniform_bx2 = false;
            pr.trellis[p]            = q.trellis;
            pr.suh[p]                = q.suh;
            pr.svh[p]                = q.svh;
            pr.bias[p]               = q.bias;
            pr.Y[p]                  = q.Y;
            pr.N[p]                  = q.N;
            pr.epilogue[p]           = q.epilogue;
            pr.epilogue_param[p]     = q.epilogue_param;
            pr.inv_epilogue_param[p] = (q.epilogue_param > 0.0f) ? (1.0f / q.epilogue_param) : 0.0f;
            total_N                 += q.N;
            pr.chunk_off[p + 1]      = total_N >> 7;
            int found = -1;
            for (int u = 0; u < sp.num_unique; ++u) {
                if (sp.suh[u] == q.suh) { found = u; break; }
            }
            if (found < 0) {
                found = sp.num_unique++;
                sp.suh[found] = q.suh;
            }
            sp.proj_a_idx[p] = found;
        }

#ifdef OPTC_EXL3_CODEBOOK_MCG
        const bool want_i8 = false;
#else
        const bool want_i8 = (prefill_mode == PrefillMode::INT8_TC) ||
                             (prefill_mode == PrefillMode::AUTO && all_valid_i8 && K <= 24576);
#endif
        if (want_i8 && all_valid_i8 && dp_mode != 0 && K <= 24576) {
            const uintptr_t raw = reinterpret_cast<uintptr_t>(workspace);
            const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
            const size_t pad = static_cast<size_t>(aligned - raw);
            const size_t xq_all_bytes = align_up_256(static_cast<size_t>(sp.num_unique) * static_cast<size_t>(T) * static_cast<size_t>(K));
            const size_t rs_all_bytes = align_up_256(static_cast<size_t>(sp.num_unique) * static_cast<size_t>(T) * sizeof(float));
            const size_t min_wq_bytes = static_cast<size_t>(128) * static_cast<size_t>(K);
            if (pad < workspace_bytes && (workspace_bytes - pad) >= xq_all_bytes + rs_all_bytes + min_wq_bytes) {
                uint8_t* base = reinterpret_cast<uint8_t*>(aligned);
                int8_t* xq_all = reinterpret_cast<int8_t*>(base);
                float*  rs_all = reinterpret_cast<float*>(base + xq_all_bytes);
                int8_t* wq_buf = reinterpret_cast<int8_t*>(base + xq_all_bytes + rs_all_bytes);
                const size_t wq_rem = (workspace_bytes - pad) - (xq_all_bytes + rs_all_bytes);
                const bool enable_pdl = (ctrl.enable_pdl != 0);
                const float w_scale_r = kMul1Int8Scale * kHad128Scale;

                const size_t bq_smem = static_cast<size_t>(K) * (sizeof(InT) + sizeof(half));
                if (sp.num_unique > 1 && bq_smem <= 49152ULL) {
                    cudaError_t eq = detail::launch_exl3_kernel(
                        enable_pdl, dim3(T), dim3(256), bq_smem, stream,
                        detail::had_128_quant_int8_batched_smem_kernel<InT>,
                        X, sp, xq_all, rs_all, T, K);
                    if (eq != cudaSuccess) return eq;
                } else {
                    for (int u = 0; u < sp.num_unique; ++u) {
                        cudaError_t eq = had_128_quant_int8<InT>(
                            X,
                            xq_all + static_cast<size_t>(u) * static_cast<size_t>(T) * K,
                            rs_all + static_cast<size_t>(u) * static_cast<size_t>(T),
                            sp.suh[u], T, K, stream);
                        if (eq != cudaSuccess) return eq;
                    }
                }

                int max_slice_n = static_cast<int>((wq_rem / static_cast<size_t>(K)) & ~127ULL);
                if (max_slice_n > 32768) max_slice_n = 32768;

                if (uniform_bx2 && max_slice_n >= 128) {
                    const int total_n_chunks = total_N >> 7;
                    const int max_slice_ch   = max_slice_n >> 7;
                    int slice_ch = total_n_chunks;
                    if (total_n_chunks > max_slice_ch) {
                        const int n_slices = (total_n_chunks + max_slice_ch - 1) / max_slice_ch;
                        slice_ch = (total_n_chunks + n_slices - 1) / n_slices;
                        if (slice_ch > max_slice_ch) slice_ch = max_slice_ch;
                    }
                    const bool use_bm64 = (dp_mode == 1) || (dp_mode < 0 && T < 128);

                    for (int ch_start = 0; ch_start < total_n_chunks; ch_start += slice_ch) {
                        const int ch_cur = (ch_start + slice_ch <= total_n_chunks) ? slice_ch : (total_n_chunks - ch_start);
                        cudaError_t er = detail::dispatch_bits_x2(bx2_0, [&](auto tag) -> cudaError_t {
                            constexpr int BX2 = decltype(tag)::value;
                            const dim3 rgrid(ch_cur * 4, K / 128);
                            return detail::launch_exl3_kernel(
                                enable_pdl, rgrid, dim3(256), 0, stream,
                                detail::reconstruct_int8_nk_batched_kernel<BX2, OutT>,
                                pr, wq_buf, ch_start, K);
                        });
                        if (er != cudaSuccess) return er;

                        auto launch_b = [&](auto bm_tag) -> cudaError_t {
                            constexpr int BM_V = decltype(bm_tag)::value;
                            auto kfn = detail::batched_igemm_had_dequant_kernel<BM_V, OutT>;
                            if constexpr (BM_V == 128) {
                                static bool carveout_done = false;
                                if (!carveout_done) {
                                    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                                    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
                                        cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                             cudaSharedmemCarveoutMaxShared);
                                        carveout_done = true;
                                    }
                                }
                            }
                            const dim3 ggrid(ch_cur, (T + BM_V - 1) / BM_V);
                            return detail::launch_exl3_kernel(
                                enable_pdl, ggrid, dim3(256), 0, stream,
                                kfn, xq_all, wq_buf, rs_all, pr, sp, w_scale_r, T, K, ch_start);
                        };
                        cudaError_t eg = use_bm64 ? launch_b(std::integral_constant<int, 64>{})
                                                  : launch_b(std::integral_constant<int, 128>{});
                        if (eg != cudaSuccess) return eg;
                    }
                    return cudaSuccess;
                } else if (max_slice_n >= 128) {
                    // Mixed bits_x2: reuse already-quantized xq_all[u] without re-reading X!
                    for (int p = 0; p < num_projs; ++p) {
                        const auto& q = projs[p];
                        const int a_idx = sp.proj_a_idx[p];
                        const int8_t* xq_p = xq_all + static_cast<size_t>(a_idx) * static_cast<size_t>(T) * K;
                        const float*  rs_p = rs_all + static_cast<size_t>(a_idx) * static_cast<size_t>(T);
                        const float inv_ep = (q.epilogue_param > 0.0f) ? (1.0f / q.epilogue_param) : 0.0f;
                        const bool use_bm64 = (dp_mode == 1) || (dp_mode < 0 && T < 128);
                        int slice_n = q.N;
                        if (q.N > max_slice_n) {
                            const int n_slices = (q.N + max_slice_n - 1) / max_slice_n;
                            slice_n = (((q.N + n_slices - 1) / n_slices + 127) / 128) * 128;
                            if (slice_n > max_slice_n) slice_n = max_slice_n;
                        }
                        for (int n_start = 0; n_start < q.N; n_start += slice_n) {
                            const int n_cur = (n_start + slice_n <= q.N) ? slice_n : (q.N - n_start);
                            cudaError_t er = reconstruct_int8_nk_slice(q.trellis, wq_buf, K, q.N, n_start, n_cur, q.bits_x2, stream);
                            if (er != cudaSuccess) return er;
                            const half* svh_s  = (q.svh  != nullptr) ? (q.svh  + n_start) : nullptr;
                            const half* bias_s = (q.bias != nullptr) ? (q.bias + n_start) : nullptr;
                            OutT*       Y_s    = q.Y + n_start;
                            auto launch_m = [&](auto bm_tag) -> cudaError_t {
                                constexpr int BM_V = decltype(bm_tag)::value;
                                const dim3 grid(n_cur / 128, (T + BM_V - 1) / BM_V);
                                return detail::launch_exl3_kernel(
                                    enable_pdl, grid, dim3(256), 0, stream,
                                    detail::igemm_had_dequant_pdl_kernel<BM_V, OutT>,
                                    xq_p, wq_buf, Y_s, rs_p, svh_s, bias_s, w_scale_r, T, n_cur, K, static_cast<int64_t>(q.N),
                                    q.epilogue, q.epilogue_param, inv_ep);
                            };
                            cudaError_t eg = use_bm64 ? launch_m(std::integral_constant<int, 64>{})
                                                      : launch_m(std::integral_constant<int, 128>{});
                            if (eg != cudaSuccess) return eg;
                        }
                    }
                    return cudaSuccess;
                }
            }
        }
    }

    if (!use_dec_t64 || num_projs > kMaxBatchedProjs) {
        for (int p = 0; p < num_projs; ++p) {
            const auto& q = projs[p];
            cudaError_t err = use_dec_t64
                ? exl3_mul1_gemm_decode<InT, OutT>(
                    X, q.trellis, q.suh, q.svh, q.Y, T, K, q.N, q.bits_x2,
                    workspace, workspace_bytes, stream, q.bias, false, q.epilogue, q.epilogue_param)
                : exl3_mul1_gemm_prefill<InT, OutT>(
                    X, q.trellis, q.suh, q.svh, q.Y, T, K, q.N, q.bits_x2,
                    workspace, workspace_bytes, stream, q.bias, prefill_mode, q.epilogue, q.epilogue_param);
            if (err != cudaSuccess) return err;
        }
        return cudaSuccess;
    }

    const int bx2 = projs[0].bits_x2;
    bool uniform_bx2 = true;
    int total_N = 0;
    detail::BatchedProjParams<OutT> pr{};
    pr.num_projs = num_projs;
    pr.chunk_off[0] = 0;
    for (int p = 0; p < num_projs; ++p) {
        const auto& q = projs[p];
        if (q.N <= 0 || (q.N & 127) != 0 || !is_supported_bits_x2(q.bits_x2)) return cudaErrorInvalidValue;
        if (q.bits_x2 != bx2) uniform_bx2 = false;
        pr.trellis[p]            = q.trellis;
        pr.suh[p]                = q.suh;
        pr.svh[p]                = q.svh;
        pr.bias[p]               = q.bias;
        pr.Y[p]                  = q.Y;
        pr.N[p]                  = q.N;
        pr.epilogue[p]           = q.epilogue;
        pr.epilogue_param[p]     = q.epilogue_param;
        pr.inv_epilogue_param[p] = (q.epilogue_param > 0.0f) ? (1.0f / q.epilogue_param) : 0.0f;
        total_N                 += q.N;
        pr.chunk_off[p + 1]      = total_N >> 7;
    }

    if (!uniform_bx2) {
        for (int p = 0; p < num_projs; ++p) {
            const auto& q = projs[p];
            cudaError_t err = exl3_mul1_gemm_decode<InT, OutT, ALLOW_ACTIVE_T>(
                X, q.trellis, q.suh, q.svh, q.Y, T, K, q.N, q.bits_x2,
                workspace, workspace_bytes, stream, q.bias, false, q.epilogue, q.epilogue_param, nullptr, d_active_T);
            if (err != cudaSuccess) return err;
        }
        return cudaSuccess;
    }

    const auto& ctrl = dispatch_control();
    const bool enable_pdl   = (ctrl.enable_pdl != 0);
    const int  cluster_mode = ctrl.enable_cluster_sk;

    const size_t x_had_all_bytes = align_up_256(
        static_cast<size_t>(num_projs) * static_cast<size_t>(T) * static_cast<size_t>(K) * sizeof(half));
    half*  x_had_all_ptr = nullptr;
    float* partial_ptr   = nullptr;
    size_t partial_cap   = 0ULL;
    if (workspace != nullptr && workspace_bytes > 0) {
        const uintptr_t raw = reinterpret_cast<uintptr_t>(workspace);
        const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
        const size_t pad = static_cast<size_t>(aligned - raw);
        if (pad < workspace_bytes) {
            uint8_t* p = reinterpret_cast<uint8_t*>(aligned);
            size_t rem = workspace_bytes - pad;
            if (T > 1 && rem >= x_had_all_bytes) {
                x_had_all_ptr = reinterpret_cast<half*>(p);
                p   += x_had_all_bytes;
                rem -= x_had_all_bytes;
            }
            if (rem >= 256ULL) {
                partial_ptr = reinterpret_cast<float*>(p);
                partial_cap = rem;
            }
        }
    }

    const int total_n_chunks = total_N >> 7;
    const int k_slices = K >> 4;
    const int cluster_mode_here = (partial_cap > 0 || workspace == nullptr) ? cluster_mode : 0;
    const detail::DecodeSkPlan plan = detail::choose_decode_sk_plan(K, total_N, T, partial_cap, cluster_mode_here);
    const int SK = plan.sk;

    // For T=2..16: use single-launch cooperative CTA-shared had_128 when dynamic SMEM <= 32 KB (3-4 CTAs/SM),
    // otherwise use 1-launch batched_had_128 + high-occupancy prerot / prerot_cluster / prerot_fsk!
    const int stages = (T > 8 && bx2 >= 6) ? 3 : ((bx2 <= 8) ? 4 : 3);
    const size_t stage_bytes = 8ULL * static_cast<size_t>(stages) * static_cast<size_t>(4 * bx2) * 16ULL;
    const int max_n_ch = detail::max_sk_had_chunks(k_slices, SK);
    const size_t xh_smem = static_cast<size_t>(T) * static_cast<size_t>(max_n_ch) * 256ULL;
    const size_t red_smem = (T == 1) ? (4ULL * 1ULL * 132ULL * sizeof(float)) : (4ULL * 8ULL * 132ULL * sizeof(float));
    const size_t coop_dyn_smem = (stage_bytes + xh_smem > red_smem) ? (stage_bytes + xh_smem) : red_smem;
    const bool use_coop = (T >= 2 && T <= 16 && coop_dyn_smem <= 32768ULL);
    const bool use_batched_fsk = detail::optc_exl3_batched_fsk_enabled() &&
                                 (SK > 1) && !plan.use_cluster &&
                                 (total_n_chunks <= 256) && (partial_ptr != nullptr);
    const bool use_t1_batched_coop = (T == 1) && (coop_dyn_smem <= 32768ULL) &&
                                     (use_batched_fsk || (detail::optc_exl3_dense_wave_fix_mode() > 0 && SK == 1 && total_n_chunks <= 160));

    return detail::dispatch_bits_x2(bx2, [&](auto tag) -> cudaError_t {
        constexpr int BX2 = decltype(tag)::value;
        if (T == 1) {
            if (use_t1_batched_coop) {
                if (SK == 1) {
                    return detail::launch_exl3_kernel(
                        enable_pdl, dim3(total_n_chunks), dim3(256), coop_dyn_smem, stream,
                        detail::exl3_mul1_batched_decode_coop_kernel<BX2, 1, false, InT, OutT>,
                        X, pr, nullptr, T, K, 1, static_cast<const int32_t*>(nullptr));
                } else {
                    return detail::launch_exl3_kernel(
                        enable_pdl, dim3(total_n_chunks, SK), dim3(256), coop_dyn_smem, stream,
                        detail::exl3_mul1_batched_decode_coop_fsk_kernel<BX2, 1, InT, OutT>,
                        X, pr, partial_ptr, T, K, SK, static_cast<uint32_t*>(nullptr), static_cast<const int32_t*>(nullptr));
                }
            }
            if (plan.use_cluster && SK > 1) {
                return detail::launch_exl3_cluster_kernel(
                    enable_pdl, SK, dim3(total_n_chunks * SK), dim3(256), 0, stream,
                    detail::exl3_mul1_batched_decode_fused_cluster_kernel<BX2, 1, InT, OutT>,
                    X, pr, T, K, SK);
            } else if (SK == 1) {
                return detail::launch_exl3_kernel(
                    enable_pdl, dim3(total_n_chunks), dim3(256), 0, stream,
                    detail::exl3_mul1_batched_decode_fused_kernel<BX2, 1, false, InT, OutT>,
                    X, pr, nullptr, T, K, 1);
            } else {
                cudaError_t err = detail::launch_exl3_kernel(
                    enable_pdl, dim3(total_n_chunks, SK), dim3(256), 0, stream,
                    detail::exl3_mul1_batched_decode_fused_kernel<BX2, 1, true, InT, OutT>,
                    X, pr, partial_ptr, T, K, SK);
                if (err != cudaSuccess) return err;
                const int red_grid = (total_n_chunks * T + 7) >> 3;
                return detail::launch_exl3_kernel(
                    enable_pdl, dim3(red_grid), dim3(256), 0, stream,
                    detail::exl3_mul1_batched_decode_reduce_had_kernel<OutT>,
                    partial_ptr, pr, T, total_n_chunks, SK);
            }
        }
        if (use_coop) {
            auto launch_coop = [&](auto rows_tag) -> cudaError_t {
                constexpr int R = decltype(rows_tag)::value;
                if constexpr (ALLOW_ACTIVE_T) {
                    if (d_active_T != nullptr) {
                        if (plan.use_cluster && SK > 1) {
                            return detail::launch_exl3_cluster_kernel(
                                enable_pdl, SK, dim3(total_n_chunks * SK), dim3(256), coop_dyn_smem, stream,
                                detail::exl3_mul1_batched_decode_coop_cluster_kernel<BX2, R, InT, OutT, true>,
                                X, pr, T, K, SK, d_active_T);
                        } else if (SK == 1) {
                            return detail::launch_exl3_kernel(
                                enable_pdl, dim3(total_n_chunks), dim3(256), coop_dyn_smem, stream,
                                detail::exl3_mul1_batched_decode_coop_kernel<BX2, R, false, InT, OutT, true>,
                                X, pr, nullptr, T, K, 1, d_active_T);
                        } else if (use_batched_fsk) {
                            return detail::launch_exl3_kernel(
                                enable_pdl, dim3(total_n_chunks, SK), dim3(256), coop_dyn_smem, stream,
                                detail::exl3_mul1_batched_decode_coop_fsk_kernel<BX2, R, InT, OutT, true>,
                                X, pr, partial_ptr, T, K, SK, static_cast<uint32_t*>(nullptr), d_active_T);
                        }
                    }
                }
                if (plan.use_cluster && SK > 1) {
                    return detail::launch_exl3_cluster_kernel(
                        enable_pdl, SK, dim3(total_n_chunks * SK), dim3(256), coop_dyn_smem, stream,
                        detail::exl3_mul1_batched_decode_coop_cluster_kernel<BX2, R, InT, OutT>,
                        X, pr, T, K, SK, static_cast<const int32_t*>(nullptr));
                } else if (SK == 1) {
                    return detail::launch_exl3_kernel(
                        enable_pdl, dim3(total_n_chunks), dim3(256), coop_dyn_smem, stream,
                        detail::exl3_mul1_batched_decode_coop_kernel<BX2, R, false, InT, OutT>,
                        X, pr, nullptr, T, K, 1, static_cast<const int32_t*>(nullptr));
                } else if (use_batched_fsk) {
                    return detail::launch_exl3_kernel(
                        enable_pdl, dim3(total_n_chunks, SK), dim3(256), coop_dyn_smem, stream,
                        detail::exl3_mul1_batched_decode_coop_fsk_kernel<BX2, R, InT, OutT>,
                        X, pr, partial_ptr, T, K, SK, static_cast<uint32_t*>(nullptr), static_cast<const int32_t*>(nullptr));
                } else {
                    cudaError_t err = detail::launch_exl3_kernel(
                        enable_pdl, dim3(total_n_chunks, SK), dim3(256), coop_dyn_smem, stream,
                        detail::exl3_mul1_batched_decode_coop_kernel<BX2, R, true, InT, OutT>,
                        X, pr, partial_ptr, T, K, SK, static_cast<const int32_t*>(nullptr));
                    if (err != cudaSuccess) return err;
                    const int red_grid = (total_n_chunks * T + 7) >> 3;
                    return detail::launch_exl3_kernel(
                        enable_pdl, dim3(red_grid), dim3(256), 0, stream,
                        detail::exl3_mul1_batched_decode_reduce_had_kernel<OutT>,
                        partial_ptr, pr, T, total_n_chunks, SK);
                }
            };
            if (T <= 8) return launch_coop(std::integral_constant<int, 8>{});
            return launch_coop(std::integral_constant<int, 16>{});
        }

        // High-occupancy pre-rotated batched path (e.g. QKVZ): 1 batched_had_128 + 1 prerot / prerot_cluster / prerot_fsk!
        if (x_had_all_ptr == nullptr) return cudaErrorInvalidValue;
        const bool batched_prerot_can_use_active_T =
            ALLOW_ACTIVE_T && (d_active_T != nullptr) && (T <= 16) &&
            ((plan.use_cluster && SK > 1 && SK <= 8) || (SK == 1) || use_batched_fsk);
        {
            const int num_vecs = T * (K >> 7);
            const dim3 hgrid((num_vecs + 7) >> 3, num_projs);
            cudaError_t e0 = cudaSuccess;
            if constexpr (ALLOW_ACTIVE_T) {
                if (batched_prerot_can_use_active_T) {
                    e0 = detail::launch_exl3_kernel(
                        enable_pdl, hgrid, dim3(256), 0, stream,
                        detail::exl3_mul1_batched_had_128_kernel<InT, OutT, true>,
                        X, pr, x_had_all_ptr, T, K, d_active_T);
                } else {
                    e0 = detail::launch_exl3_kernel(
                        enable_pdl, hgrid, dim3(256), 0, stream,
                        detail::exl3_mul1_batched_had_128_kernel<InT, OutT>,
                        X, pr, x_had_all_ptr, T, K, static_cast<const int32_t*>(nullptr));
                }
            } else {
                e0 = detail::launch_exl3_kernel(
                    enable_pdl, hgrid, dim3(256), 0, stream,
                    detail::exl3_mul1_batched_had_128_kernel<InT, OutT>,
                    X, pr, x_had_all_ptr, T, K, static_cast<const int32_t*>(nullptr));
            }
            if (e0 != cudaSuccess) return e0;
        }
        auto launch_prerot = [&](auto rows_tag) -> cudaError_t {
            constexpr int R = decltype(rows_tag)::value;
            if constexpr (ALLOW_ACTIVE_T && (R == 8 || R == 16)) {
                if (batched_prerot_can_use_active_T) {
                    if (plan.use_cluster && SK > 1 && SK <= 8) {
                        return detail::launch_exl3_cluster_kernel(
                            enable_pdl, SK, dim3(total_n_chunks * SK), dim3(256), 0, stream,
                            detail::exl3_mul1_batched_decode_prerot_cluster_kernel<BX2, R, OutT, true>,
                            x_had_all_ptr, pr, T, K, SK, d_active_T);
                    }
                    if (SK == 1) {
                        return detail::launch_exl3_kernel(
                            enable_pdl, dim3(total_n_chunks), dim3(256), 0, stream,
                            detail::exl3_mul1_batched_decode_prerot_kernel<BX2, R, false, OutT, true>,
                            x_had_all_ptr, pr, nullptr, T, K, 1, d_active_T);
                    } else if (use_batched_fsk) {
                        return detail::launch_exl3_kernel(
                            enable_pdl, dim3(total_n_chunks, SK), dim3(256), 0, stream,
                            detail::exl3_mul1_batched_decode_prerot_fsk_kernel<BX2, R, OutT, true>,
                            x_had_all_ptr, pr, partial_ptr, T, K, SK, static_cast<uint32_t*>(nullptr), d_active_T);
                    }
                }
            }
            if (plan.use_cluster && SK > 1 && SK <= 8) {
                return detail::launch_exl3_cluster_kernel(
                    enable_pdl, SK, dim3(total_n_chunks * SK), dim3(256), 0, stream,
                    detail::exl3_mul1_batched_decode_prerot_cluster_kernel<BX2, R, OutT>,
                    x_had_all_ptr, pr, T, K, SK, static_cast<const int32_t*>(nullptr));
            }
            if (SK == 1) {
                return detail::launch_exl3_kernel(
                    enable_pdl, dim3(total_n_chunks), dim3(256), 0, stream,
                    detail::exl3_mul1_batched_decode_prerot_kernel<BX2, R, false, OutT>,
                    x_had_all_ptr, pr, nullptr, T, K, 1, static_cast<const int32_t*>(nullptr));
            } else if (use_batched_fsk) {
                return detail::launch_exl3_kernel(
                    enable_pdl, dim3(total_n_chunks, SK), dim3(256), 0, stream,
                    detail::exl3_mul1_batched_decode_prerot_fsk_kernel<BX2, R, OutT>,
                    x_had_all_ptr, pr, partial_ptr, T, K, SK, static_cast<uint32_t*>(nullptr), static_cast<const int32_t*>(nullptr));
            } else {
                cudaError_t err = detail::launch_exl3_kernel(
                    enable_pdl, dim3(total_n_chunks, SK), dim3(256), 0, stream,
                    detail::exl3_mul1_batched_decode_prerot_kernel<BX2, R, true, OutT>,
                    x_had_all_ptr, pr, partial_ptr, T, K, SK, static_cast<const int32_t*>(nullptr));
                if (err != cudaSuccess) return err;
                const int red_grid = (total_n_chunks * T + 7) >> 3;
                return detail::launch_exl3_kernel(
                    enable_pdl, dim3(red_grid), dim3(256), 0, stream,
                    detail::exl3_mul1_batched_decode_reduce_had_kernel<OutT>,
                    partial_ptr, pr, T, total_n_chunks, SK);
            }
        };
        if (T <= 8)  return launch_prerot(std::integral_constant<int, 8>{});
        if (T <= 16) return launch_prerot(std::integral_constant<int, 16>{});
        if (T <= 32) return launch_prerot(std::integral_constant<int, 32>{});

        // Wave F1-C / F2-A4: T in [33..64] Batched Tall-Tile MT=4 (512 threads) + Cluster-SK!
        if (plan.use_cluster && SK > 1 && SK <= 8) {
            return detail::launch_exl3_cluster_kernel(
                enable_pdl, SK, dim3(total_n_chunks * SK), dim3(512), 0, stream,
                detail::exl3_mul1_batched_decode_t64_cluster_kernel<BX2, OutT>,
                x_had_all_ptr, pr, T, K, SK);
        } else if (SK == 1) {
            return detail::launch_exl3_kernel(
                enable_pdl, dim3(total_n_chunks), dim3(512), 0, stream,
                detail::exl3_mul1_batched_decode_t64_kernel<BX2, false, OutT>,
                x_had_all_ptr, pr, nullptr, T, K, 1);
        } else {
            cudaError_t err = detail::launch_exl3_kernel(
                enable_pdl, dim3(total_n_chunks, SK), dim3(512), 0, stream,
                detail::exl3_mul1_batched_decode_t64_kernel<BX2, true, OutT>,
                x_had_all_ptr, pr, partial_ptr, T, K, SK);
            if (err != cudaSuccess) return err;
            const int red_grid = (total_n_chunks * T + 7) >> 3;
            return detail::launch_exl3_kernel(
                enable_pdl, dim3(red_grid), dim3(256), 0, stream,
                detail::exl3_mul1_batched_decode_reduce_had_kernel<OutT>,
                partial_ptr, pr, T, total_n_chunks, SK);
        }
    });
}

#ifdef OPTC_EXL3_CODEBOOK_MCG
} // namespace optc::kernels::exl3_mcg
#else
} // namespace optc::kernels::exl3
#endif
