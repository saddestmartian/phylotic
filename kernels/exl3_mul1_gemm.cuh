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
//   - Zero `L2::cache_hint` PTX (hazard-free SASS on CUDA 13.2)
//   - 100% deterministic (`diff_bits == 0`), zero atomics, 100% CUDA-Graph capturable.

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
#include <type_traits>

namespace optc::kernels::exl3 {

// ============================================================================
// Constants & Format Helpers
// ============================================================================

static constexpr uint32_t kMul1Mult      = 0x83DCD12Du;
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
    int enable_cluster_sk = 1;  // 1 = enabled on sm_90+ for gated shapes, 0 = force HBM Split-K
    int enable_pdl        = 1;  // 1 = enabled on sm_90+, 0 = plain <<<>>> launch
    int moe_prerot_mode   = -1; // -1 = auto, 0 = force cooperative CTA had_128, 1 = force pre-rotated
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
    float d2 = 0.0f, d3 = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1)
    );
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

// Direct `mul1` -> signed int8 byte for INT8-TC prefill: q = (byte_sum - 509) >> 2 in [-128, 127]
__device__ __forceinline__ uint32_t decode_mul1_i8_byte(uint32_t w) {
    const uint32_t prod = w * kMul1Mult;
    int s;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(s) : "r"(prod), "r"(0x01010101u), "r"(-509));
    return static_cast<uint32_t>(s >> 2);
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
        uint32_t dst;
        asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(POS));
        return dst;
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
        if constexpr (kIsHalf) {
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

    if constexpr (kIsHalf) {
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
    b00 = decode_mul1_pair_u32(w0, w1);
    b01 = decode_mul1_pair_u32(w2, w3);
    b10 = decode_mul1_pair_u32(w4, w5);
    b11 = decode_mul1_pair_u32(w6, w7);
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

template <typename InT, typename OutT, bool PRE_SCALE, bool POST_SCALE, int WARPS>
__global__ __launch_bounds__(WARPS * 32)
void had_128_kernel(
    const InT*  __restrict__ in_ptr,
    OutT*       __restrict__ out_ptr,
    const half* __restrict__ pre_scale,
    const half* __restrict__ post_scale,
    const int64_t num_vecs,
    const int     blocks_per_row
) {
    const int warp = (WARPS == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t vec = static_cast<int64_t>(blockIdx.x) * WARPS + warp;
    if (vec >= num_vecs) return;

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
}

} // namespace detail

template <typename InT, typename OutT>
inline cudaError_t had_128_transform(
    const InT*   in,
    OutT*        out,
    const half*  pre_scale,
    const half*  post_scale,
    int          rows,
    int          cols,
    cudaStream_t stream = nullptr
) {
    if (rows <= 0 || cols <= 0) return cudaSuccess;
    if ((cols & 127) != 0) return cudaErrorInvalidValue;
    const int blocks = cols >> 7;
    const int64_t num_vecs = static_cast<int64_t>(rows) * blocks;
    const bool has_pre  = (pre_scale != nullptr);
    const bool has_post = (post_scale != nullptr);

    auto launch = [&](auto pre_tag, auto post_tag) -> cudaError_t {
        constexpr bool P = decltype(pre_tag)::value;
        constexpr bool Q = decltype(post_tag)::value;
        if (num_vecs >= 64) {
            const int grid = static_cast<int>((num_vecs + 7) >> 3);
            detail::had_128_kernel<InT, OutT, P, Q, 8><<<grid, 256, 0, stream>>>(
                in, out, pre_scale, post_scale, num_vecs, blocks);
        } else {
            detail::had_128_kernel<InT, OutT, P, Q, 1><<<static_cast<int>(num_vecs), 32, 0, stream>>>(
                in, out, pre_scale, post_scale, num_vecs, blocks);
        }
        return cudaPeekAtLastError();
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
    if (suh != nullptr) {
        detail::had_128_quant_int8_smem_kernel<InT, true><<<rows, 256, smem, stream>>>(
            in, out_i8, row_scales, suh, cols);
    } else {
        detail::had_128_quant_int8_smem_kernel<InT, false><<<rows, 256, smem, stream>>>(
            in, out_i8, row_scales, nullptr, cols);
    }
    return cudaPeekAtLastError();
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
    const int k_u32_0 = warp * 4 + ((lane & 2) >> 1);
    const int k_u32_1 = k_u32_0 + 2;

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        dq_extract_w8<BITS_X2>(s_packed[warp][ni], meta, w0, w1, w2, w3, w4, w5, w6, w7);
        const uint32_t p01 = __byte_perm(decode_mul1_i8_byte(w0), decode_mul1_i8_byte(w1), 0x0040u);
        const uint32_t p23 = __byte_perm(decode_mul1_i8_byte(w2), decode_mul1_i8_byte(w3), 0x0040u);
        const uint32_t p45 = __byte_perm(decode_mul1_i8_byte(w4), decode_mul1_i8_byte(w5), 0x0040u);
        const uint32_t p67 = __byte_perm(decode_mul1_i8_byte(w6), decode_mul1_i8_byte(w7), 0x0040u);

        const uint32_t q01 = __shfl_down_sync(0xffffffffu, p01, 1, 32);
        const uint32_t q23 = __shfl_down_sync(0xffffffffu, p23, 1, 32);
        const uint32_t q45 = __shfl_down_sync(0xffffffffu, p45, 1, 32);
        const uint32_t q67 = __shfl_down_sync(0xffffffffu, p67, 1, 32);

        if (!(lane & 1)) {
            const int row_n0 = ni * 16 + col0;
            const int row_n1 = row_n0 + 8;
            s_out[row_n0][k_u32_0] = __byte_perm(p01, q01, 0x5410u);
            s_out[row_n0][k_u32_1] = __byte_perm(p23, q23, 0x5410u);
            s_out[row_n1][k_u32_0] = __byte_perm(p45, q45, 0x5410u);
            s_out[row_n1][k_u32_1] = __byte_perm(p67, q67, 0x5410u);
        }
    }
    __syncthreads();

    const int row_n = tid >> 3;
    const int vec_k = tid & 7;
    const int4 val = reinterpret_cast<const int4*>(s_out[row_n])[vec_k];
    reinterpret_cast<int4*>(out_nk)[static_cast<size_t>(nb * 32 + row_n) * (K >> 4) + kb * 8 + vec_k] = val;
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
    return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
        constexpr int BX2 = decltype(tag)::value;
        const dim3 grid(N_slice / 32, K / 128);
        detail::reconstruct_int8_nk_slice_kernel<BX2><<<grid, 256, 0, stream>>>(
            trellis, out_nk, N_full / 16, n_offset / 16, K);
        return cudaPeekAtLastError();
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
template <int BITS_X2, int ROWS, bool IS_CLUSTER, bool SPLIT_K, typename InT, typename OutT>
__device__ __forceinline__ void exl3_mul1_decode_fused_body(
    const InT*      __restrict__ X,        // [T, K] FP16 or BF16
    const uint16_t* __restrict__ trellis,  // [K/16, N/16, 8 * BITS_X2]
    const half*     __restrict__ suh,      // [K] FP16 (optional)
    const half*     __restrict__ svh,      // [N] FP16 (only used when !SPLIT_K)
    const half*     __restrict__ bias,     // [N] FP16 (optional, only used when !SPLIT_K)
    OutT*           __restrict__ Y,        // [T, N] (used when !SPLIT_K)
    float*          __restrict__ partials, // [N/128, T, SK, 128] FP32 (used when SPLIT_K)
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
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

    const int nb     = IS_CLUSTER ? (blockIdx.x / SK) : blockIdx.x;
    const int sk     = IS_CLUSTER ? (blockIdx.x % SK) : (SPLIT_K ? blockIdx.y : 0);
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
            float* dst = partials + ((static_cast<size_t>(nb) * T + warp) * SK + sk) * 128ULL;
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
    exl3_mul1_decode_fused_body<BITS_X2, ROWS, false, SPLIT_K, InT, OutT>(
        X, trellis, suh, svh, bias, Y, partials, T, K, N, SK, epilogue, epilogue_param, inv_epilogue_param);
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
    exl3_mul1_decode_fused_body<BITS_X2, ROWS, true, false, InT, OutT>(
        X, trellis, suh, svh, bias, Y, nullptr, T, K, N, SK, epilogue, epilogue_param, inv_epilogue_param);
}

// Pre-rotated dense decode/verify body for ROWS in {8, 16, 32} (MT=1/2 full m16n8k16).
template <int BITS_X2, int ROWS, bool IS_CLUSTER, bool SPLIT_K, typename OutT>
__device__ __forceinline__ void exl3_mul1_decode_body(
    const half*     __restrict__ X_had,    // [T, K] FP16
    const uint16_t* __restrict__ trellis,  // [K/16, N/16, 8 * BITS_X2]
    const half*     __restrict__ svh,      // [N] FP16 (only used when !SPLIT_K)
    const half*     __restrict__ bias,     // [N] FP16 (optional, only used when !SPLIT_K)
    OutT*           __restrict__ Y,        // [T, N] (used when !SPLIT_K)
    float*          __restrict__ partials, // [N/128, T, SK, 128] FP32 (used when SPLIT_K)
    const int          T,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param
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

    const int nb     = IS_CLUSTER ? (blockIdx.x / SK) : blockIdx.x;
    const int sk     = IS_CLUSTER ? (blockIdx.x % SK) : (SPLIT_K ? blockIdx.y : 0);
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

    const bool r0_ok = (g < T);
    const bool r1_ok = (ROWS >= 16) && ((g + 8) < T);
    const bool r2_ok = (ROWS == 32) && ((g + 16) < T);
    const bool r3_ok = (ROWS == 32) && ((g + 24) < T);
    const uint32_t* A_r0 = r0_ok ? (A_h2 + static_cast<size_t>(g) * a_row_stride_h2)      : nullptr;
    const uint32_t* A_r1 = r1_ok ? (A_h2 + static_cast<size_t>(g + 8) * a_row_stride_h2)  : nullptr;
    const uint32_t* A_r2 = r2_ok ? (A_h2 + static_cast<size_t>(g + 16) * a_row_stride_h2) : nullptr;
    const uint32_t* A_r3 = r3_ok ? (A_h2 + static_cast<size_t>(g + 24) * a_row_stride_h2) : nullptr;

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
    pdl_trigger();
    __syncthreads();

    constexpr int PASSES = ROWS / 8;
    #pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if constexpr (!IS_CLUSTER) {
            if (pass > 0) __syncthreads();
        }
        const int row_base = pass * 8;
        if (row_base >= T) break;

        const int mt = pass >> 1;
        const int hi = pass & 1;

        // Store this warp's partial sums into sh.red[wk][g][col]
        if (row_base + g < T) {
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
        if (tok < T) {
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
            if (tok < T) {
                reinterpret_cast<float4*>(sh.red[0][warp])[lane] = sum;
            }
            cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
            cluster.sync();
            if (sk == 0 && tok < T) {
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
            if (sk == 0 && tok < T) {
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
        } else if (tok < T) {
            if constexpr (SPLIT_K) {
                float* dst = partials + ((static_cast<size_t>(nb) * T + tok) * SK + sk) * 128ULL;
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
                store4_from_f32(Y + static_cast<size_t>(tok) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
            }
        }
    }
}

template <int BITS_X2, int ROWS, bool SPLIT_K, typename OutT>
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
    const float        inv_epilogue_param
) {
    exl3_mul1_decode_body<BITS_X2, ROWS, false, SPLIT_K, OutT>(
        X_had, trellis, svh, bias, Y, partials, T, K, N, SK, epilogue, epilogue_param, inv_epilogue_param);
}

template <int BITS_X2, int ROWS, typename OutT>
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
    const float        inv_epilogue_param
) {
    exl3_mul1_decode_body<BITS_X2, ROWS, true, false, OutT>(
        X_had, trellis, svh, bias, Y, nullptr, T, K, N, SK, epilogue, epilogue_param, inv_epilogue_param);
}

// Cooperative CTA-shared input-had_128 + trellis decode/verify body for T = 2..16 (single-launch!).
// Cooperatively rotates X[0..T-1, ch_beg..ch_end) * suh ONCE per CTA into dynamic SMEM while
// prologue trellis cp.async loads are in flight, eliminating standalone had_128_transform launches.
template <int BITS_X2, int ROWS, bool IS_CLUSTER, bool SPLIT_K, typename InT, typename OutT>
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
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param
) {
    static_assert(ROWS == 8 || ROWS == 16, "coop decode supports ROWS in {8, 16}");
    static_assert(!(IS_CLUSTER && SPLIT_K), "IS_CLUSTER cannot combine with HBM SPLIT_K");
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
    const int sk     = IS_CLUSTER ? (blockIdx.x % SK) : (SPLIT_K ? blockIdx.y : 0);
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

    // 2. Cooperatively rotate X[0..T-1, ch_beg..ch_end) * suh ONCE across all 8 warps into sh_xh!
    const int total_jobs = T * n_ch;
    for (int job = warp; job < total_jobs; job += 8) {
        const int r    = job / n_ch;
        const int ch_i = job - r * n_ch;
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
    float acc_hi[WNT * 2][2];
    #pragma unroll
    for (int f = 0; f < WNT * 2; ++f) {
        acc_lo[f][0] = 0.0f; acc_lo[f][1] = 0.0f;
        if constexpr (ROWS == 16) {
            acc_hi[f][0] = 0.0f; acc_hi[f][1] = 0.0f;
        }
    }

    const bool r0_ok = (g < T);
    const bool r1_ok = (ROWS == 16) && ((g + 8) < T);
    const uint32_t* xh_r0 = r0_ok ? reinterpret_cast<const uint32_t*>(sh_xh + g * n_ch * 128)       : nullptr;
    const uint32_t* xh_r1 = r1_ok ? reinterpret_cast<const uint32_t*>(sh_xh + (g + 8) * n_ch * 128) : nullptr;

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
        const uint32_t a1 = r1_ok ? xh_r1[a_off]     : 0u;
        const uint32_t a3 = r1_ok ? xh_r1[a_off + 4] : 0u;

        const uint32_t* tile_base = reinterpret_cast<const uint32_t*>(
            sh_stage + (warp * STAGES + rd_stage) * kWarpU4);
        #pragma unroll
        for (int ni = 0; ni < WNT; ++ni) {
            uint32_t b00, b01, b10, b11;
            dq8_mul1<BITS_X2>(tile_base + ni * kTileU32, dq_meta, b00, b01, b10, b11);
            if constexpr (ROWS == 8) {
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
    pdl_trigger();
    __syncthreads();

    constexpr int PASSES = (ROWS == 16) ? 2 : 1;
    #pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if constexpr (!IS_CLUSTER) {
            if (pass > 0) __syncthreads();
        }
        const int row_base = pass * 8;
        if (row_base >= T) break;

        if (row_base + g < T) {
            #pragma unroll
            for (int f = 0; f < WNT * 2; ++f) {
                const int col = wn * 64 + f * 8 + t4 * 2;
                const float v0 = (pass == 0) ? acc_lo[f][0] : acc_hi[f][0];
                const float v1 = (pass == 0) ? acc_lo[f][1] : acc_hi[f][1];
                *reinterpret_cast<float2*>(sh_red + (wk * 8 + g) * 132 + col) = make_float2(v0, v1);
            }
        }
        __syncthreads();

        const int tok = row_base + warp;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tok < T) {
            #pragma unroll
            for (int k = 0; k < WK; ++k) {
                const float4 v = reinterpret_cast<const float4*>(sh_red + (k * 8 + warp) * 132)[lane];
                sum.x += v.x;
                sum.y += v.y;
                sum.z += v.z;
                sum.w += v.w;
            }
        }

        if constexpr (IS_CLUSTER) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            if (tok < T) {
                reinterpret_cast<float4*>(sh_red + warp * 132)[lane] = sum;
            }
            cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
            cluster.sync();
            if (sk == 0 && tok < T) {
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
            if (sk == 0 && tok < T) {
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
        } else if (tok < T) {
            if constexpr (SPLIT_K) {
                float* dst = partials + ((static_cast<size_t>(nb) * T + tok) * SK + sk) * 128ULL;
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
                store4_from_f32(Y + static_cast<size_t>(tok) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
            }
        }
    }
}

template <int BITS_X2, int ROWS, bool SPLIT_K, typename InT, typename OutT>
__global__ __launch_bounds__(256, 2)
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
    const float        inv_epilogue_param
) {
    exl3_mul1_decode_coop_body<BITS_X2, ROWS, false, SPLIT_K, InT, OutT>(
        X, trellis, suh, svh, bias, Y, partials, T, K, N, SK, epilogue, epilogue_param, inv_epilogue_param);
}

template <int BITS_X2, int ROWS, typename InT, typename OutT>
__global__ __launch_bounds__(256, 2)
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
    const float        inv_epilogue_param
) {
    exl3_mul1_decode_coop_body<BITS_X2, ROWS, true, false, InT, OutT>(
        X, trellis, suh, svh, bias, Y, nullptr, T, K, N, SK, epilogue, epilogue_param, inv_epilogue_param);
}

// Tall-tile T=33..64 (ROWS=64, MT=4) dense decode/verify body:
// 512 threads/CTA (16 warps: WN=4 along N x WK=4 along K, WNT=2 tiles/warp = 32 cols/warp -> 128 cols/CTA).
// Preserves exact M=1 WK=4 K-reduction order (0-bit row invariance) with <= 64 accumulator regs & <= 24 KB SMEM.
template <int BITS_X2, bool IS_CLUSTER, bool SPLIT_K, typename OutT>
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
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param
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

    const int nb     = IS_CLUSTER ? (blockIdx.x / SK) : blockIdx.x;
    const int sk     = IS_CLUSTER ? (blockIdx.x % SK) : (SPLIT_K ? blockIdx.y : 0);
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
    pdl_trigger();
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
                float* dst = partials + ((static_cast<size_t>(nb) * T + tok) * SK + sk) * 128ULL;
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
                store4_from_f32(Y + static_cast<size_t>(tok) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
            }
        }
    }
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
    exl3_mul1_decode_t64_body<BITS_X2, false, SPLIT_K, OutT>(
        X_had, trellis, svh, bias, Y, partials, T, K, N, SK, epilogue, epilogue_param, inv_epilogue_param);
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
    exl3_mul1_decode_t64_body<BITS_X2, true, false, OutT>(
        X_had, trellis, svh, bias, Y, nullptr, T, K, N, SK, epilogue, epilogue_param, inv_epilogue_param);
}

// Deterministic Split-K reduce + fused `had_128` + `svh` + optional `bias` + optional `epilogue` -> Y[T, N].
// Grid: ceil(N/128 * T / 8), Block: 256 (8 warps; 1 warp per (nb, tok) 128-col vector).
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
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_chunks = N >> 7;
    const int vec = blockIdx.x * 8 + warp;
    if (vec >= n_chunks * T) return;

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
    store4_from_f32(Y + static_cast<size_t>(tok) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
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

inline DecodeSkPlan choose_decode_sk_plan(int K, int N, int T, size_t avail_partial_bytes, int cluster_mode) {
    const int n_chunks = N >> 7;
    const int k_slices = K >> 4;
    if (n_chunks >= 170) return {1, false};

    const int max_k_sk = max(1, k_slices / 6); // >= 1..2 k-tiles per warp across WK=4 warps
    // Shape-keyed ONLY on (K, N) so T=1..64 share IDENTICAL SK & K-reduction order (0-bit row invariance!).
    // Note: DSMEM Cluster SK=S and HBM Split-K SK=S compute bit-for-bit identical reductions, so T==1 uses
    // zero-reduce DSMEM Cluster while T>1 uses HBM Split-K at the exact same SK (zero GPC occupancy loss!).
    const bool can_cluster_t = (T == 1) && (cluster_mode > 0) && sm90_features_supported();

    int want_sk = 1;
    bool use_cluster = false;

    if (n_chunks >= 86 && n_chunks <= 120) {
        // Wave-aligned 2-CTA/SM (340 CTAs/wave) for N in [11008..15360] (e.g. Nano ffn.w1 N=12288 -> SK=3 -> 288 CTAs)
        // Keeps 0-bit T=1..64 row invariance with zero wave-spill on ROWS=16 (15.0 us @ T=16!).
        want_sk = min(340 / n_chunks, min(16, max_k_sk));
    } else if (n_chunks > 120) {
        // N in [15488..21632] (e.g. N=16384 -> SK=2 -> 256 CTAs): Cluster SK=2 wins on T=1!
        want_sk = min(2, max_k_sk);
        use_cluster = can_cluster_t && (want_sk == 2);
    } else if (n_chunks >= 69) {
        // N in [8832..10880] (e.g. Nano mixer.k_proj N=9216, Flash in_proj_qkv N=10240 -> SK=4): Cluster SK=4 wins!
        want_sk = min(4, max_k_sk);
        use_cluster = can_cluster_t && (want_sk == 2 || want_sk == 4);
    } else if (K <= 4096) {
        // Narrow-N trunk projections (N <= 8704, K <= 4096: gdp.wq/wv/wo, shared.w1/w2, moe.down/up):
        // SK=8 (or 4/2 if K limits) eliminates decode_reduce_had completely on T=1 (-15% to -21%!)
        if (cluster_mode == 1 && max_k_sk >= 8) {
            want_sk = 8;
            use_cluster = can_cluster_t;
        } else if (cluster_mode > 0 && max_k_sk >= 4 && (cluster_mode == 1 || n_chunks >= 32)) {
            want_sk = 4;
            use_cluster = can_cluster_t;
        } else {
            want_sk = min(340 / n_chunks, min(16, max_k_sk));
            if (can_cluster_t && (want_sk == 2 || want_sk == 4)) use_cluster = true;
        }
    } else {
        // Large-K narrow-N (K > 4096, N <= 8704: Nano ffn.w2 12288x3072, Flash out_proj 6144x2560):
        // Needs high SK (14..16) to saturate 170 SMs; HBM Split-K + PDL beats SK=8 cluster cleanly!
        want_sk = min(340 / n_chunks, min(16, max_k_sk));
    }

    if (want_sk < 1) want_sk = 1;
    if (use_cluster) {
        return {want_sk, true};
    }

    const size_t bytes_per_sk = static_cast<size_t>(T) * static_cast<size_t>(N) * sizeof(float);
    const int max_mem_sk = (bytes_per_sk > 0) ? static_cast<int>(avail_partial_bytes / bytes_per_sk) : 1;
    if (want_sk > max_mem_sk) want_sk = max_mem_sk;
    if (want_sk < 1) want_sk = 1;
    return {want_sk, false};
}

} // namespace detail

template <typename InT, typename OutT>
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
    float           epilogue_param    = 16.0f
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
    const int k_slices = K >> 4;
    const int cluster_mode_here = (partial_cap > 0 || workspace == nullptr) ? cluster_mode : 0;
    const detail::DecodeSkPlan plan = detail::choose_decode_sk_plan(K, N, T, partial_cap, cluster_mode_here);
    const int SK = plan.sk;

    // Path 1: T=1 single-launch fused input-had_128 + trellis GEMM (+ optional Cluster DSMEM Split-K).
    if (!input_already_had && T == 1) {
        return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
            constexpr int BX2 = decltype(tag)::value;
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
                detail::exl3_mul1_decode_reduce_had_kernel<OutT><<<red_grid, 256, 0, stream>>>(
                    partial_ptr, svh, bias, Y, T, N, SK, epilogue, epilogue_param, inv_ep_param);
                return cudaPeekAtLastError();
            }
        });
    }

    // Path 2: T=2..16 single-launch cooperative CTA-shared input-had_128 for narrow-N (n_chunks <= 32)
    // and high-occupancy SMEM (<= 32 KiB -> 3 CTAs/SM), eliminating standalone had_128 launches on trunk projections!
    if (!input_already_had && T >= 2 && T <= 16 && n_chunks <= 32) {
        const int stages = (bits_x2 <= 8) ? 4 : 3;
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
                    if (SK == 1) {
                        return detail::launch_exl3_kernel(
                            enable_pdl, dim3(n_chunks), dim3(256), dyn_smem, stream,
                            detail::exl3_mul1_decode_coop_kernel<BX2, R, false, InT, OutT>,
                            X, trellis, suh, svh, bias, Y, nullptr, T, K, N, 1, epilogue, epilogue_param, inv_ep_param);
                    } else {
                        cudaError_t err = detail::launch_exl3_kernel(
                            enable_pdl, dim3(n_chunks, SK), dim3(256), dyn_smem, stream,
                            detail::exl3_mul1_decode_coop_kernel<BX2, R, true, InT, OutT>,
                            X, trellis, suh, nullptr, nullptr, nullptr, partial_ptr, T, K, N, SK,
                            Exl3Epilogue::NONE, epilogue_param, inv_ep_param);
                        if (err != cudaSuccess) return err;
                        const int red_grid = (n_chunks * T + 7) >> 3;
                        detail::exl3_mul1_decode_reduce_had_kernel<OutT><<<red_grid, 256, 0, stream>>>(
                            partial_ptr, svh, bias, Y, T, N, SK, epilogue, epilogue_param, inv_ep_param);
                        return cudaPeekAtLastError();
                    }
                };
                if (T <= 8) return launch_coop(std::integral_constant<int, 8>{});
                return launch_coop(std::integral_constant<int, 16>{});
            });
        }
    }

    // Fallback for T=2..8 when caller supplied zero workspace (e.g., SMEM > 48 KB & no x_had workspace)
    if (!input_already_had && x_had_ptr == nullptr && T <= 8) {
        return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
            constexpr int BX2 = decltype(tag)::value;
            return detail::launch_exl3_kernel(
                enable_pdl, dim3(n_chunks), dim3(256), 0, stream,
                detail::exl3_mul1_decode_fused_kernel<BX2, 8, false, InT, OutT>,
                X, trellis, suh, svh, bias, Y, nullptr, T, K, N, 1, epilogue, epilogue_param, inv_ep_param);
        });
    }

    // Path 3: Pre-rotated X_had (lm_head, T=17..64 tall-tile, input_already_had, or large-K SMEM fallback).
    const half* X_had_use = nullptr;
    if (input_already_had) {
        if constexpr (std::is_same_v<InT, half>) {
            X_had_use = X;
        } else {
            return cudaErrorInvalidValue;
        }
    } else {
        if (x_had_ptr == nullptr) return cudaErrorInvalidValue;
        cudaError_t err = had_128_transform<InT, half>(X, x_had_ptr, suh, nullptr, T, K, stream);
        if (err != cudaSuccess) return err;
        X_had_use = x_had_ptr;
    }

    return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
        constexpr int BX2 = decltype(tag)::value;
        auto launch_rows = [&](auto rows_tag) -> cudaError_t {
            constexpr int R = decltype(rows_tag)::value;
            if constexpr (R == 8) {
                if (plan.use_cluster && SK > 1) {
                    return detail::launch_exl3_cluster_kernel(
                        enable_pdl, SK, dim3(n_chunks * SK), dim3(256), 0, stream,
                        detail::exl3_mul1_decode_cluster_kernel<BX2, 8, OutT>,
                        X_had_use, trellis, svh, bias, Y, T, K, N, SK, epilogue, epilogue_param, inv_ep_param);
                }
            }
            if (SK == 1) {
                return detail::launch_exl3_kernel(
                    enable_pdl, dim3(n_chunks), dim3(256), 0, stream,
                    detail::exl3_mul1_decode_kernel<BX2, R, false, OutT>,
                    X_had_use, trellis, svh, bias, Y, nullptr, T, K, N, 1, epilogue, epilogue_param, inv_ep_param);
            } else {
                cudaError_t err = detail::launch_exl3_kernel(
                    enable_pdl, dim3(n_chunks, SK), dim3(256), 0, stream,
                    detail::exl3_mul1_decode_kernel<BX2, R, true, OutT>,
                    X_had_use, trellis, nullptr, nullptr, nullptr, partial_ptr, T, K, N, SK,
                    Exl3Epilogue::NONE, epilogue_param, inv_ep_param);
                if (err != cudaSuccess) return err;
                const int red_grid = (n_chunks * T + 7) >> 3;
                detail::exl3_mul1_decode_reduce_had_kernel<OutT><<<red_grid, 256, 0, stream>>>(
                    partial_ptr, svh, bias, Y, T, N, SK, epilogue, epilogue_param, inv_ep_param);
                return cudaPeekAtLastError();
            }
        };

        if (T <= 8)  return launch_rows(std::integral_constant<int, 8>{});
        if (T <= 16) return launch_rows(std::integral_constant<int, 16>{});
        if (T <= 32) return launch_rows(std::integral_constant<int, 32>{});

        // T in [33..64]: Tall-Tile MT=4 (512 threads, WN=4 x WK=4 x WNT=2)
        if (SK == 1) {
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
            detail::exl3_mul1_decode_reduce_had_kernel<OutT><<<red_grid, 256, 0, stream>>>(
                partial_ptr, svh, bias, Y, T, N, SK, epilogue, epilogue_param, inv_ep_param);
            return cudaPeekAtLastError();
        }
    });
}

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

// Pass 0: Gather X[tok_ids[p], :] * suh[e] -> had_128 -> X_had[p, :] (FP16) for all active CSR slots.
// Grid: (ceil((K / 128) / 4), max_active), Block: 128 (4 warps/CTA = 4 x 128-col chunks).
template <typename InT>
__global__ __launch_bounds__(128)
void exl3_moe_csr_input_had_kernel(
    const InT* __restrict__ X,
    Exl3ExpertWeights       weights,
    Exl3MoeCsrDesc          csr,
    half*      __restrict__ X_had, // [total_slots, K] FP16
    const int K
) {
    const int u = blockIdx.y;
    if (u >= *csr.d_u_active) return;

    const int off0 = csr.tok_offsets[u];
    const int off1 = csr.tok_offsets[u + 1];
    if (off0 >= off1) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ch   = blockIdx.x * 4 + warp;
    if (ch >= (K >> 7)) return;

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
}

// Cooperative CTA-shared input-had_128 MoE CSR GEMM body (GR=4 group cap, dynamic SMEM <= 48 KB).
// Rotates X[off0 + m_off .. cur_m, ch_beg..ch_end) * suh[e] ONCE per CTA across all 8 warps while
// prologue trellis cp.async loads are in flight. Zero had_128 inside the hot K-loop!
template <int BITS_X2, int GR, bool IS_CLUSTER, bool SPLIT_K, typename InT, typename OutT>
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
    const float        inv_epilogue_param
) {
    static_assert(GR == 4, "coop MoE uses GR=4 SMEM cap");
    static_assert(!(IS_CLUSTER && SPLIT_K), "IS_CLUSTER cannot combine with HBM SPLIT_K");

    pdl_wait();

    const int u = blockIdx.y;
    if (u >= *csr.d_u_active) return;

    const int off0 = csr.tok_offsets[u];
    const int off1 = csr.tok_offsets[u + 1];
    const int m_u  = off1 - off0;
    if (m_u <= 0) return;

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
    const half*     const suh_e     = get_expert_suh(weights, e, K);
    const half*     const svh_e     = SPLIT_K ? nullptr : get_expert_svh(weights, e, N);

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
                    cp_async_cg_16_l2_256b(dst + idx, src + idx);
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
        if (m_off + GR >= m_u) pdl_trigger();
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
                had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                if (svh_e != nullptr) {
                    float s0, s1, s2, s3;
                    load4_f32(svh_e + nb * 128, lane, s0, s1, s2, s3);
                    sum.x *= s0; sum.y *= s1; sum.z *= s2; sum.w *= s3;
                }
                apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
                const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
                store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
            }
#endif
        } else if (warp < cur_m) {
            if constexpr (SPLIT_K) {
                float* dst = partials + ((static_cast<size_t>(p_slot) * n_chunks + nb) * SK + sk) * 128ULL;
                reinterpret_cast<float4*>(dst)[lane] = sum;
            } else {
                had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                if (svh_e != nullptr) {
                    float s0, s1, s2, s3;
                    load4_f32(svh_e + nb * 128, lane, s0, s1, s2, s3);
                    sum.x *= s0; sum.y *= s1; sum.z *= s2; sum.w *= s3;
                }
                apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
                const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
                store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
            }
        }
    }
}

template <int BITS_X2, int GR, bool SPLIT_K, typename InT, typename OutT>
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
    const float        inv_epilogue_param
) {
    exl3_mul1_moe_csr_coop_body<BITS_X2, GR, false, SPLIT_K, InT, OutT>(
        X, weights, csr, Y, partials, K, N, SK, epilogue, epilogue_param, inv_epilogue_param);
}

template <int BITS_X2, int GR, typename InT, typename OutT>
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
    const float        inv_epilogue_param
) {
    exl3_mul1_moe_csr_coop_body<BITS_X2, GR, true, false, InT, OutT>(
        X, weights, csr, Y, nullptr, K, N, SK, epilogue, epilogue_param, inv_epilogue_param);
}

// Pre-rotated Tall-Tile MoE CSR GEMM body (`X_had[total_slots, K]` already rotated in CSR slot order).
// ROWS=16 (MT=1 full m16n8k16, <=16.9 KB SMEM -> 3 CTAs/SM) for decode/verify;
// ROWS=32 (MT=2 x m16n8k16, uniform `cur_m > 16` skip) for prefill (4x fewer trellis reads vs ROWS=8!).
template <int BITS_X2, int ROWS, bool IS_CLUSTER, bool SPLIT_K, typename OutT>
__device__ __forceinline__ void exl3_mul1_moe_csr_prerot_body(
    const half* __restrict__ X_had, // [total_slots, K] FP16 in CSR slot order
    Exl3ExpertWeights        weights,
    Exl3MoeCsrDesc           csr,
    OutT*       __restrict__ Y,
    float*      __restrict__ partials,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param
) {
    static_assert(ROWS == 16 || ROWS == 32, "prerot MoE supports ROWS in {16, 32}");
    static_assert(!(IS_CLUSTER && SPLIT_K), "IS_CLUSTER cannot combine with HBM SPLIT_K");

    pdl_wait();

    const int u = blockIdx.y;
    if (u >= *csr.d_u_active) return;

    const int off0 = csr.tok_offsets[u];
    const int off1 = csr.tok_offsets[u + 1];
    const int m_u  = off1 - off0;
    if (m_u <= 0) return;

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
    const size_t slice_stride_u4 = static_cast<size_t>(n_tiles) * BITS_X2;
    const uint4* g_base_u4 = reinterpret_cast<const uint4*>(
        trellis_e + (static_cast<size_t>(ks0) * n_tiles + nb * 8 + wn * WNT) * kTileU16
    );
    const uint32_t* A_h2 = reinterpret_cast<const uint32_t*>(X_had);
    const size_t a_row_stride_h2 = static_cast<size_t>(K >> 1);

    for (int m_off = 0; m_off < m_u; m_off += ROWS) {
        if constexpr (!IS_CLUSTER) {
            if (m_off > 0) __syncthreads();
        }
        const int cur_m = min(ROWS, m_u - m_off);
        const bool do_mt1 = (ROWS == 32) && (cur_m > 16);

        float acc_lo[MT][WNT * 2][2];
        float acc_hi[MT][WNT * 2][2];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            #pragma unroll
            for (int f = 0; f < WNT * 2; ++f) {
                acc_lo[mt][f][0] = 0.0f; acc_lo[mt][f][1] = 0.0f;
                acc_hi[mt][f][0] = 0.0f; acc_hi[mt][f][1] = 0.0f;
            }
        }

        const int p_base = off0 + m_off;
        const bool r0_ok = (g < cur_m);
        const bool r1_ok = ((g + 8) < cur_m);
        const uint32_t* A_r0 = r0_ok ? (A_h2 + static_cast<size_t>(p_base + g) * a_row_stride_h2)      : nullptr;
        const uint32_t* A_r1 = r1_ok ? (A_h2 + static_cast<size_t>(p_base + g + 8) * a_row_stride_h2)  : nullptr;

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

            const size_t a_col = static_cast<size_t>(ks0 + i) * 8ULL + t4;
            const uint32_t a0 = r0_ok ? A_r0[a_col]     : 0u;
            const uint32_t a2 = r0_ok ? A_r0[a_col + 4] : 0u;
            const uint32_t a1 = r1_ok ? A_r1[a_col]     : 0u;
            const uint32_t a3 = r1_ok ? A_r1[a_col + 4] : 0u;

            uint32_t b_a0 = 0u, b_a1 = 0u, b_a2 = 0u, b_a3 = 0u;
            if constexpr (ROWS == 32) {
                if (do_mt1) {
                    const bool r2_ok = ((g + 16) < cur_m);
                    const bool r3_ok = ((g + 24) < cur_m);
                    b_a0 = r2_ok ? A_h2[static_cast<size_t>(p_base + g + 16) * a_row_stride_h2 + a_col]     : 0u;
                    b_a2 = r2_ok ? A_h2[static_cast<size_t>(p_base + g + 16) * a_row_stride_h2 + a_col + 4] : 0u;
                    b_a1 = r3_ok ? A_h2[static_cast<size_t>(p_base + g + 24) * a_row_stride_h2 + a_col]     : 0u;
                    b_a3 = r3_ok ? A_h2[static_cast<size_t>(p_base + g + 24) * a_row_stride_h2 + a_col + 4] : 0u;
                }
            }

            const uint32_t* tile_base = reinterpret_cast<const uint32_t*>(sh.stage[warp][rd_stage]);

            #pragma unroll
            for (int ni = 0; ni < WNT; ++ni) {
                uint32_t b00, b01, b10, b11;
                dq8_mul1<BITS_X2>(tile_base + ni * kTileU32, dq_meta, b00, b01, b10, b11);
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

            rd_stage = (rd_stage + 1 == STAGES) ? 0 : (rd_stage + 1);
            wr_stage = (wr_stage + 1 == STAGES) ? 0 : (wr_stage + 1);
        }

        cp_async_wait<0>();
        if (m_off + ROWS >= m_u) pdl_trigger();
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
                    const float v0 = (hi == 0) ? acc_lo[mt][f][0] : acc_hi[mt][f][0];
                    const float v1 = (hi == 0) ? acc_lo[mt][f][1] : acc_hi[mt][f][1];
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
                    had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                    if (svh_e != nullptr) {
                        float s0, s1, s2, s3;
                        load4_f32(svh_e + nb * 128, lane, s0, s1, s2, s3);
                        sum.x *= s0; sum.y *= s1; sum.z *= s2; sum.w *= s3;
                    }
                    apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
                    const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
                    store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
                }
#endif
            } else if (local_r < cur_m) {
                if constexpr (SPLIT_K) {
                    float* dst = partials + ((static_cast<size_t>(p_slot) * n_chunks + nb) * SK + sk) * 128ULL;
                    reinterpret_cast<float4*>(dst)[lane] = sum;
                } else {
                    had_128_warp_f32(sum.x, sum.y, sum.z, sum.w, lane, kHad128Scale);
                    if (svh_e != nullptr) {
                        float s0, s1, s2, s3;
                        load4_f32(svh_e + nb * 128, lane, s0, s1, s2, s3);
                        sum.x *= s0; sum.y *= s1; sum.z *= s2; sum.w *= s3;
                    }
                    apply_epilogue4_f32(sum.x, sum.y, sum.z, sum.w, epilogue, epilogue_param, inv_epilogue_param);
                    const int out_row = (out_row_ids_ptr != nullptr) ? out_row_ids_ptr[p_slot] : p_slot;
                    store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
                }
            }
        }
    }
}

template <int BITS_X2, int ROWS, bool SPLIT_K, typename OutT>
__global__ __launch_bounds__(256, 2)
void exl3_mul1_moe_csr_prerot_kernel(
    const half* __restrict__ X_had,
    Exl3ExpertWeights        weights,
    Exl3MoeCsrDesc           csr,
    OutT*       __restrict__ Y,
    float*      __restrict__ partials,
    const int          K,
    const int          N,
    const int          SK,
    const Exl3Epilogue epilogue,
    const float        epilogue_param,
    const float        inv_epilogue_param
) {
    exl3_mul1_moe_csr_prerot_body<BITS_X2, ROWS, false, SPLIT_K, OutT>(
        X_had, weights, csr, Y, partials, K, N, SK, epilogue, epilogue_param, inv_epilogue_param);
}

template <int BITS_X2, int ROWS, typename OutT>
__global__ __launch_bounds__(256, 2)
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
    const float        inv_epilogue_param
) {
    exl3_mul1_moe_csr_prerot_body<BITS_X2, ROWS, true, false, OutT>(
        X_had, weights, csr, Y, nullptr, K, N, SK, epilogue, epilogue_param, inv_epilogue_param);
}

// Pass 2 (only when HBM SK > 1): Deterministic Split-K reduce + fused `had_128` + `svh_e` + epilogue scatter to Y.
// Grid: (N / 128, max_active), Block: 32.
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
    const float        inv_epilogue_param
) {
    const int u = blockIdx.y;
    if (u >= *csr.d_u_active) return;

    const int off0 = csr.tok_offsets[u];
    const int off1 = csr.tok_offsets[u + 1];
    if (off0 >= off1) return;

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
        const int out_row = (csr.out_row_ids != nullptr) ? csr.out_row_ids[p] : p;
        store4_from_f32(Y + static_cast<size_t>(out_row) * N + nb * 128, lane, sum.x, sum.y, sum.z, sum.w);
    }
}

inline DecodeSkPlan choose_moe_sk_plan(
    int K, int N, int max_active, int max_slots, size_t avail_partial_bytes, int cluster_mode
) {
    const int n_chunks  = N >> 7;
    const int k_slices  = K >> 4;
    const int base_ctas = n_chunks * max_active;
    if (base_ctas >= 170 || k_slices < 32) return {1, false};

    int want_sk = 340 / base_ctas;
    if (want_sk < 1) want_sk = 1;
    if (want_sk > 8) want_sk = 8;
    const int max_k_sk = max(1, k_slices / 8);
    if (want_sk > max_k_sk) want_sk = max_k_sk;

    // Blackwell DSMEM Cluster Split-K (SK in {2, 4}): gated strictly to K >= 3072 (e.g. Nano MoE W2 K=4096)
    // where eliminating HBM partials + moe_csr_reduce_had wins cleanly; smaller K (e.g. Flash up K=2560)
    // achieves higher wave fill with HBM Split-K + PDL!
    if (cluster_mode > 0 && sm90_features_supported() && K >= 3072) {
        if (want_sk >= 3 && max_k_sk >= 4) return {4, true};
        if (want_sk >= 2 && max_k_sk >= 2) return {2, true};
    }

    const size_t bytes_per_sk = static_cast<size_t>(max_slots) * static_cast<size_t>(N) * sizeof(float);
    const int max_mem_sk = (bytes_per_sk > 0) ? static_cast<int>(avail_partial_bytes / bytes_per_sk) : 1;
    if (want_sk > max_mem_sk) want_sk = max_mem_sk;
    if (want_sk < 1) want_sk = 1;
    return {want_sk, false};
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
    detail::exl3_moe_csr_input_had_kernel<InT><<<grid, 128, 0, stream>>>(X, weights, csr, X_had, K);
    return cudaPeekAtLastError();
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
    bool                     x_is_pre_rotated = false
) {
    if (csr.max_active <= 0 || max_slots <= 0 || K <= 0 || N <= 0) return cudaSuccess;
    if ((K & 127) != 0 || (N & 127) != 0 || !is_supported_bits_x2(bits_x2)) {
        return cudaErrorInvalidValue;
    }

    const float inv_ep_param = (epilogue_param > 0.0f) ? (1.0f / epilogue_param) : 0.0f;
    const auto& ctrl = dispatch_control();
    const bool enable_pdl   = (ctrl.enable_pdl != 0);
    const int  cluster_mode = ctrl.enable_cluster_sk;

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

    // Check cooperative CTA SMEM footprint for GR=4:
    const detail::DecodeSkPlan plan_probe = detail::choose_moe_sk_plan(
        K, N, csr.max_active, max_slots, ws_rem, cluster_mode);
    const int stages = (bits_x2 <= 8) ? 4 : 3;
    const size_t stage_bytes = 8ULL * static_cast<size_t>(stages) * static_cast<size_t>(4 * bits_x2) * 16ULL;
    const int max_n_ch = detail::max_sk_had_chunks(k_slices, plan_probe.sk);
    const size_t xh_smem   = 4ULL * static_cast<size_t>(max_n_ch) * 256ULL; // GR=4
    const size_t red_smem  = 4ULL * 4ULL * 132ULL * sizeof(float);          // 8,448 B
    const size_t coop_smem = (stage_bytes + xh_smem > red_smem) ? (stage_bytes + xh_smem) : red_smem;
    const bool coop_fits   = (coop_smem <= 49152ULL);

    // Decide pre-rotated vs cooperative CTA had_128:
    //   - Caller explicitly passed pre-rotated X_had (`x_is_pre_rotated == true`): MUST use prerot path.
    //   - Cooperative SMEM > 48 KB: fall back to pre-rotated path (requires x_had workspace).
    //   - Otherwise auto: use cooperative GR=4 for decode/verify (`max_slots < 256`, saving input_had launch
    //     + X_had HBM traffic), and pre-rotated ROWS=16/32 for prefill (`max_slots >= 256`, where m_u > 4!).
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
        } else if (can_alloc_xhad && max_slots >= 256) {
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
            cudaError_t e0 = exl3_moe_csr_input_had<InT>(X, weights, csr, x_had_buf, K, stream);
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
        // Use ROWS=16 (lower reg pressure, 65% HBM at T=256..512) when avg bucket size < 16,
        // and ROWS=32 (MT=2 tall-tile) when avg bucket size >= 16 (e.g. T >= 1024, avg m_u >= 20)!
        const bool use_rows32 = (SK == 1 && max_slots >= csr.max_active * 16);

        return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
            constexpr int BX2 = decltype(tag)::value;
            if (use_rows32) {
                const dim3 grid(n_chunks, csr.max_active, 1);
                return detail::launch_exl3_kernel(
                    enable_pdl, grid, dim3(256), 0, stream,
                    detail::exl3_mul1_moe_csr_prerot_kernel<BX2, 32, false, OutT>,
                    X_had_use, weights, csr, Y, nullptr, K, N, 1, epilogue, epilogue_param, inv_ep_param);
            }
            if (plan.use_cluster && SK > 1) {
                const dim3 grid(n_chunks * SK, csr.max_active, 1);
                return detail::launch_exl3_cluster_kernel(
                    enable_pdl, SK, grid, dim3(256), 0, stream,
                    detail::exl3_mul1_moe_csr_prerot_cluster_kernel<BX2, 16, OutT>,
                    X_had_use, weights, csr, Y, K, N, SK, epilogue, epilogue_param, inv_ep_param);
            } else if (SK == 1) {
                const dim3 grid(n_chunks, csr.max_active, 1);
                return detail::launch_exl3_kernel(
                    enable_pdl, grid, dim3(256), 0, stream,
                    detail::exl3_mul1_moe_csr_prerot_kernel<BX2, 16, false, OutT>,
                    X_had_use, weights, csr, Y, nullptr, K, N, 1, epilogue, epilogue_param, inv_ep_param);
            } else {
                const dim3 grid(n_chunks, csr.max_active, SK);
                cudaError_t e1 = detail::launch_exl3_kernel(
                    enable_pdl, grid, dim3(256), 0, stream,
                    detail::exl3_mul1_moe_csr_prerot_kernel<BX2, 16, true, OutT>,
                    X_had_use, weights, csr, nullptr, partial_ptr, K, N, SK,
                    Exl3Epilogue::NONE, epilogue_param, inv_ep_param);
                if (e1 != cudaSuccess) return e1;
                const dim3 rgrid(n_chunks, csr.max_active);
                detail::exl3_mul1_moe_csr_reduce_had_kernel<OutT><<<rgrid, 32, 0, stream>>>(
                    partial_ptr, weights, csr, Y, N, SK, epilogue, epilogue_param, inv_ep_param);
                return cudaPeekAtLastError();
            }
        });
    }

    // Cooperative CTA-shared input-had_128 path (T=1 hot path: 1 launch, GR=4 SMEM <= 48 KB, DSMEM Cluster SK).
    float* partial_ptr = (ws_base != nullptr && ws_rem >= 256ULL) ? reinterpret_cast<float*>(ws_base) : nullptr;
    const int SK = plan_probe.sk;

    return detail::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
        constexpr int BX2 = decltype(tag)::value;
        if (plan_probe.use_cluster && SK > 1) {
            const dim3 grid(n_chunks * SK, csr.max_active, 1);
            return detail::launch_exl3_cluster_kernel(
                enable_pdl, SK, grid, dim3(256), coop_smem, stream,
                detail::exl3_mul1_moe_csr_coop_cluster_kernel<BX2, 4, InT, OutT>,
                X, weights, csr, Y, K, N, SK, epilogue, epilogue_param, inv_ep_param);
        } else if (SK == 1) {
            const dim3 grid(n_chunks, csr.max_active, 1);
            return detail::launch_exl3_kernel(
                enable_pdl, grid, dim3(256), coop_smem, stream,
                detail::exl3_mul1_moe_csr_coop_kernel<BX2, 4, false, InT, OutT>,
                X, weights, csr, Y, nullptr, K, N, 1, epilogue, epilogue_param, inv_ep_param);
        } else {
            const dim3 grid(n_chunks, csr.max_active, SK);
            cudaError_t e1 = detail::launch_exl3_kernel(
                enable_pdl, grid, dim3(256), coop_smem, stream,
                detail::exl3_mul1_moe_csr_coop_kernel<BX2, 4, true, InT, OutT>,
                X, weights, csr, nullptr, partial_ptr, K, N, SK,
                Exl3Epilogue::NONE, epilogue_param, inv_ep_param);
            if (e1 != cudaSuccess) return e1;
            const dim3 rgrid(n_chunks, csr.max_active);
            detail::exl3_mul1_moe_csr_reduce_had_kernel<OutT><<<rgrid, 32, 0, stream>>>(
                partial_ptr, weights, csr, Y, N, SK, epilogue, epilogue_param, inv_ep_param);
            return cudaPeekAtLastError();
        }
    });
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

    const bool use_int8 = (mode == PrefillMode::INT8_TC) ||
                          (mode == PrefillMode::AUTO && bits_x2 <= 10 && K <= 24576);

    const uintptr_t raw = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned = (raw + 255ULL) & ~255ULL;
    const size_t pad = static_cast<size_t>(aligned - raw);
    if (pad >= workspace_bytes) return cudaErrorInvalidValue;

    uint8_t* p = reinterpret_cast<uint8_t*>(aligned);
    size_t rem = workspace_bytes - pad;

    const bool has_svh  = (svh != nullptr);
    const bool has_bias = (bias != nullptr);

    if (use_int8) {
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

        for (int n_start = 0; n_start < N; n_start += slice_n) {
            const int n_cur = (n_start + slice_n <= N) ? slice_n : (N - n_start);
            err = reconstruct_int8_nk_slice(trellis, wq, K, N, n_start, n_cur, bits_x2, stream);
            if (err != cudaSuccess) return err;

            const half* svh_s  = has_svh  ? (svh + n_start)  : nullptr;
            const half* bias_s = has_bias ? (bias + n_start) : nullptr;
            OutT*       Y_s    = Y + n_start;
            const dim3  grid(n_cur / 128, (T + 127) / 128);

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
    float           epilogue_param = 16.0f
) {
    if (T <= 16) {
        return exl3_mul1_gemm_decode<InT, OutT>(
            X, trellis, suh, svh, Y, T, K, N, bits_x2, workspace, workspace_bytes,
            stream, bias, false, epilogue, epilogue_param);
    }
    return exl3_mul1_gemm_prefill<InT, OutT>(
        X, trellis, suh, svh, Y, T, K, N, bits_x2, workspace, workspace_bytes,
        stream, bias, prefill_mode, epilogue, epilogue_param);
}

} // namespace optc::kernels::exl3
