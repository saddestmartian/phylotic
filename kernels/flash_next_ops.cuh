#pragma once
// Phase 3 — Qwen 3.8 Flash-Next (125B, 48L, H=2560, 4-Stream GatedResidual R=320, ng3 PLE, QSA 24Q/2KV)
// Blackwell `sm_120a` Architectural Kernels (`kernels/flash_next_ops.cuh`, namespace `optc::kernels::flash_next`)
//
// 4 Kernel Families:
//   1. EXL3 K=4 Trellis `embed_tokens` Lookup + 256-pt WHT (`flash_next_embed_exl3_k4`):
//        - Decodes packed `int16_t [V, 650]` (10 rings x 65 u16) + `signs F16 [10, 256]` via `mul1=0x83DCD12D`
//          and 256-pt orthonormal Walsh-Hadamard transform directly into 4-stream HC residual `X[T, 4, 2560]`
//          (or single-stream `[T, 2560]` for DFlash-2 draft embeddings) in 1 PDL kernel (`T=1..2048`).
//   2. `ng3` PLE K=3 Tail-Biting `mul1` Trellis Decode + Layer-1 Injection + `dilation=3, k=4` Causal Conv1d
//      (`flash_next_ple_ng3_dequant`, `flash_next_ple_ng3_decode_conv`):
//        - Decodes fetched `62 B/row` (31 u16/row x 16 heads = 992 B/tok) `K=3` tail-biting rings (`head_dim=160`)
//          + `head_bias F16 [16, 160]` -> `[T, 2560]`.
//        - Runs Layer-1 (`ple_layer_idx=1`) `key_proj [10240, 2560]` + `value_proj [2560, 2560]` (high-BW FP16
//          GEMV/tiled decode for T<=16, Blackwell `mma.m16n8k16` FP16-TC prefill for T>16), fused grouped
//          `ONE_PLUS_W` RMSNorm (`eps=1e-6`), signed-sqrt dot gate, `dilation=3, k=4` causal depthwise conv1d
//          (supporting linear decode, Tree-DFlash2 `parent_idx`, O(1) rollback snapshot, and tiled prefill),
//          SiLU, and in-place `X_hc4` addition.
//   3. `GatedResidual` HC Mixer Suite (4 streams, H=2560, R=320, `INT8_ROW` & FP16/BF16 weights):
//        - `flash_next_hc_read`: per-stream `ONE_PLUS_W` RMSNorm (`eps=1e-6`) -> Group-128 INT8 activation quant
//          -> `silu(flat @ W_down / 4)` (`10240 -> 320`) + `2 * sigmoid(flat @ W_inj / 4)` (`10240 -> 4`)
//          -> fused `sigmoid(z @ W_up)` (`320 -> 4*2560`, zero HBM materialization of `[T, 10240]`) elementwise
//          weighted mean `h_in [T, 2560]`. Uses `LDG.256 + __dp4a` for `T=1..16` and Blackwell
//          `mma.s8.m16n8k32` Group-128 INT8-TC for `T>16` (`T=512..2048`).
//        - `flash_next_hc_write`: `X[t, s, d] += post[t, s] * (y[t, d] + y_add[t, d])` with optional fused
//          DFlash-2 4-stream arithmetic mean tap (`tap_layers = {5, 15, 25, 35, 45}`) and optional fused
//          next-sublayer `ONE_PLUS_W` RMSNorm (`flash_next_hc_write_and_read`).
//        - `flash_next_hc_final_collapse`: combine-less 4-stream collapse straight into `lm_head` (no final norm).
//   4. Flash-Next QSA (`24Q/2KV HD=256`, interleaved gate `q_proj=12288`, partial IMRoPE `n_rot=64 theta=1e7`)
//      + Indexer (`4Q/1KV HD=128 cr=4 budget=2048`) Helpers:
//        - `flash_next_qsa_qk_norm_rope`: exact per-head interleaved `[Q_h, Gate_h]` split + QK `ONE_PLUS_W`
//          RMSNorm + partial IMRoPE (`n_rot=64, theta=1e7`).
//        - `flash_next_qsa_apply_gate`: `out = attn_out * sigmoid(gate)` (contiguous or interleaved gate).
//        - `flash_next_indexer_q_norm_rope_quant`, `flash_next_indexer_pool_k_blocks`,
//          `flash_next_indexer_score_blocks` (linear causal & Tree-DFlash2 `ancestor_mask`, `__dp4a` + INT8-TC),
//          and `flash_next_indexer_topk_select` (deterministic 4-pass radix top-512 block selector).
//
// Blackwell `sm_120a` Invariants:
//   - `0 B` register spills / stack / lmem across every kernel (`nvcc -Xptxas=-v`)
//   - `<= 48 KB` static SMEM (`0 B` dynamic SMEM) across every kernel
//   - Zero `L2::cache_hint` PTX -> zero `(LDG|STG|LDGSTS) [R+UR]` SASS traps on CUDA 13.2
//   - 100% deterministic (`diff_bits == 0`), zero atomics, 100% CUDA-Graph capturable.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace optc::kernels::flash_next {

// ============================================================================
// Architecture Constants & Public Descriptors
// ============================================================================

static constexpr uint32_t kMul1Mult          = 0x83DCD12Du;
static constexpr int      kHiddenSize        = 2560;
static constexpr int      kHcStreams         = 4;
static constexpr int      kHcFlatDim         = kHcStreams * kHiddenSize; // 10240
static constexpr int      kHcRank            = 320;
static constexpr int      kEmbedGroupDim     = 256;
static constexpr int      kEmbedGroups       = kHiddenSize / kEmbedGroupDim; // 10
static constexpr int      kEmbedK            = 4;
static constexpr int      kEmbedWordsPerGrp  = 1 + (kEmbedGroupDim * kEmbedK) / 16; // 65
static constexpr int      kEmbedRowWords     = kEmbedGroups * kEmbedWordsPerGrp;    // 650
static constexpr int      kPleHeads          = 16;
static constexpr int      kPleHeadDim        = 160;
static constexpr int      kPleK              = 3;
static constexpr int      kPleRowWords       = 1 + (kPleHeadDim * kPleK) / 16; // 31 (62 B)
static constexpr int      kPleConvK          = 4;
static constexpr int      kPleConvDilation   = 3;
static constexpr int      kPleConvStateLen   = (kPleConvK - 1) * kPleConvDilation; // 9
static constexpr int      kQsaQHeads         = 24;
static constexpr int      kQsaKvHeads        = 2;
static constexpr int      kQsaHeadDim        = 256;
static constexpr int      kQsaNRot           = 64;
static constexpr float    kQsaRopeTheta      = 10000000.0f; // 1e7
static constexpr int      kIdxQHeads         = 4;
static constexpr int      kIdxHeadDim        = 128;
static constexpr int      kIdxCompressRatio  = 4;
static constexpr int      kIdxTokenBudget    = 2048;
static constexpr int      kIdxBlockTopK      = kIdxTokenBudget / kIdxCompressRatio; // 512

// Weight view for GatedResidual HC projections (supports INT8_ROW fast path AND exact FP16/BF16).
struct HcWeightView {
    const int8_t*        q8   = nullptr; // [rows, cols] row-major INT8
    const float*         sc   = nullptr; // [rows] per-row FP32 dequant scale
    const __half*        f16  = nullptr; // [rows, cols] optional FP16 exact weights
    const __nv_bfloat16* bf16 = nullptr; // [rows, cols] optional BF16 exact weights

    __host__ __device__ __forceinline__ bool is_int8() const { return q8 != nullptr && sc != nullptr; }
    __host__ __device__ __forceinline__ bool is_f16()  const { return f16 != nullptr; }
    __host__ __device__ __forceinline__ bool is_bf16() const { return bf16 != nullptr; }
    __host__ __device__ __forceinline__ bool valid()   const { return is_int8() || is_f16() || is_bf16(); }
};

// Scratch workspace helper sizes (all 256-byte aligned).
inline size_t align_up_256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

inline size_t hc_workspace_bytes(int max_T, int H = kHiddenSize, int R = kHcRank) noexcept {
    if (max_T <= 0 || H <= 0 || R <= 0) return 0ULL;
    const size_t H4       = static_cast<size_t>(kHcStreams) * static_cast<size_t>(H);
    const size_t n_g128   = (H4 + 127ULL) / 128ULL;
    const size_t n_g64_r  = (static_cast<size_t>(R) + 63ULL) / 64ULL;
    const size_t norm_b   = align_up_256(static_cast<size_t>(max_T) * H4 * sizeof(__nv_bfloat16));
    const size_t fq8_b    = align_up_256(static_cast<size_t>(max_T) * H4 * sizeof(int8_t));
    const size_t fsc_b    = align_up_256(static_cast<size_t>(max_T) * n_g128 * sizeof(float));
    const size_t z_b      = align_up_256(static_cast<size_t>(max_T) * static_cast<size_t>(R) * sizeof(float));
    const size_t zq8_b    = align_up_256(static_cast<size_t>(max_T) * static_cast<size_t>(R) * sizeof(int8_t));
    const size_t zsc_b    = align_up_256(static_cast<size_t>(max_T) * n_g64_r * sizeof(float));
    return norm_b + fq8_b + fsc_b + z_b + zq8_b + zsc_b + 256ULL;
}

inline size_t ple_workspace_bytes(int max_T, int H = kHiddenSize) noexcept {
    if (max_T <= 0 || H <= 0) return 0ULL;
    const size_t H4     = static_cast<size_t>(kHcStreams) * static_cast<size_t>(H);
    const size_t emb_b  = align_up_256(static_cast<size_t>(max_T) * static_cast<size_t>(H) * sizeof(__half));
    const size_t key_b  = align_up_256(static_cast<size_t>(max_T) * H4 * sizeof(__half));
    const size_t val_b  = align_up_256(static_cast<size_t>(max_T) * static_cast<size_t>(H) * sizeof(__half));
    const size_t gate_b = align_up_256(static_cast<size_t>(max_T) * H4 * sizeof(float));
    const size_t norm_b = align_up_256(static_cast<size_t>(max_T) * H4 * sizeof(__half));
    return emb_b + key_b + val_b + gate_b + norm_b + 256ULL;
}

// ============================================================================
// Internal Device Primitives (PDL, LDG.256, Conversions, mul1, MMA)
// ============================================================================
namespace detail {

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
inline cudaError_t launch_pdl(
    dim3 grid, dim3 block, size_t dynamic_smem_bytes, cudaStream_t stream,
    KernelFn fn, Args... args
) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    if (pdl_supported()) {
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
#endif
    fn<<<grid, block, dynamic_smem_bytes, stream>>>(args...);
    return cudaPeekAtLastError();
}

template <typename T>
__device__ __forceinline__ float to_f32(T v) {
    if constexpr (std::is_same_v<T, float>) {
        return v;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __half2float(v);
    } else {
        return __bfloat162float(v);
    }
}

template <typename T>
__device__ __forceinline__ T from_f32(float v) {
    if constexpr (std::is_same_v<T, float>) {
        return v;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __float2half_rn(v);
    } else {
        return __float2bfloat16_rn(v);
    }
}

__device__ __forceinline__ float neg_inf_f32() {
    return __uint_as_float(0xFF800000u);
}

// Precomputed exact FP64 `1e7^(-2*p/64)` table (`p = 0..31`) for Flash-Next partial IMRoPE (`n_rot=64, theta=1e7`).
// Eliminates expensive per-element FP64 `exp()` on GeForce Blackwell while preserving <1e-6 phase accuracy up to 1M ctx!
__device__ __forceinline__ double inv_freq_nrot64_f64(int p, float rope_theta) {
    if (rope_theta == 10000000.0f) {
        static constexpr double kInvFreq1e7[32] = {
            1.00000000000000000e+00, 6.04296390238132830e-01, 3.65174127254837705e-01, 2.20673406908458980e-01,
            1.33352143216332402e-01, 8.05842187761481924e-02, 4.86967525165863078e-02, 2.94272717620928179e-02,
            1.77827941003892282e-02, 1.07460782832131747e-02, 6.49381631576211270e-03, 3.92418975848453602e-03,
            2.37137370566165519e-03, 1.43301257023696269e-03, 8.65964323360065341e-04, 5.23299114681494649e-04,
            3.16227766016837933e-04, 1.91095297497044075e-04, 1.15478198468945826e-04, 6.97830584859866468e-05,
            4.21696503428582242e-05, 2.54829674797934643e-05, 1.53992652605949202e-05, 9.30572040929699015e-06,
            5.62341325190349080e-06, 3.39820832894255926e-06, 2.05352502645714611e-06, 1.24093776075171950e-06,
            7.49894209332455827e-07, 4.53158363760081741e-07, 2.73841963426436120e-07, 1.65481709994318144e-07
        };
        return kInvFreq1e7[p];
    }
    return exp(-log(static_cast<double>(rope_theta)) * (static_cast<double>(2 * p) / static_cast<double>(kQsaNRot)));
}

// Exact 256K–1M long-context RoPE angle range reduction into [-pi, +pi] before `__sincosf`
// (eliminates `--use_fast_math` `sin.approx.f32` phase drift at high positions `pos >= 100K`!).
__device__ __forceinline__ void rope_sincos_f32(double pos_d, double inv_freq, float& sv, float& cv) {
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi    = 6.28318530717958647692;
    const double turns = pos_d * inv_freq * kInvTwoPi;
    const float ang    = static_cast<float>((turns - rint(turns)) * kTwoPi);
    __sincosf(ang, &sv, &cv);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// Load 8 contiguous elements (BF16/FP16/FP32) as 8 floats.
template <typename T>
__device__ __forceinline__ void load8_f32(const T* ptr, float (&v)[8]) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
        const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(b2[i]);
            v[i * 2 + 0] = f.x;
            v[i * 2 + 1] = f.y;
        }
    } else if constexpr (std::is_same_v<T, __half>) {
        const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
        const auto* h2 = reinterpret_cast<const __half2*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h2[i]);
            v[i * 2 + 0] = f.x;
            v[i * 2 + 1] = f.y;
        }
    } else {
        const float4 a = *reinterpret_cast<const float4*>(ptr);
        const float4 b = *reinterpret_cast<const float4*>(ptr + 4);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    }
}

template <typename T>
__device__ __forceinline__ void store8_from_f32(T* ptr, const float (&v)[8]) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        uint4 raw;
        auto* b2 = reinterpret_cast<__nv_bfloat162*>(&raw);
        b2[0] = __floats2bfloat162_rn(v[0], v[1]);
        b2[1] = __floats2bfloat162_rn(v[2], v[3]);
        b2[2] = __floats2bfloat162_rn(v[4], v[5]);
        b2[3] = __floats2bfloat162_rn(v[6], v[7]);
        *reinterpret_cast<uint4*>(ptr) = raw;
    } else if constexpr (std::is_same_v<T, __half>) {
        uint4 raw;
        auto* h2 = reinterpret_cast<__half2*>(&raw);
        h2[0] = __floats2half2_rn(v[0], v[1]);
        h2[1] = __floats2half2_rn(v[2], v[3]);
        h2[2] = __floats2half2_rn(v[4], v[5]);
        h2[3] = __floats2half2_rn(v[6], v[7]);
        *reinterpret_cast<uint4*>(ptr) = raw;
    } else {
        *reinterpret_cast<float4*>(ptr)     = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(ptr + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
}

// Blackwell 256-bit streaming weight load (inline L2::evict_first, ZERO L2::cache_hint -> 0 [R+UR] traps!).
__device__ __forceinline__ void ldg256_evict_i32x8(const void* ptr, int32_t (&out)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.nc.L2::evict_first.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
    out[0] = static_cast<int32_t>(static_cast<uint32_t>(r0));
    out[1] = static_cast<int32_t>(static_cast<uint32_t>(r0 >> 32));
    out[2] = static_cast<int32_t>(static_cast<uint32_t>(r1));
    out[3] = static_cast<int32_t>(static_cast<uint32_t>(r1 >> 32));
    out[4] = static_cast<int32_t>(static_cast<uint32_t>(r2));
    out[5] = static_cast<int32_t>(static_cast<uint32_t>(r2 >> 32));
    out[6] = static_cast<int32_t>(static_cast<uint32_t>(r3));
    out[7] = static_cast<int32_t>(static_cast<uint32_t>(r3 >> 32));
#else
    const int4 v0 = __ldg(reinterpret_cast<const int4*>(ptr));
    const int4 v1 = __ldg(reinterpret_cast<const int4*>(ptr) + 1);
    out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
    out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
#endif
}

__device__ __forceinline__ void ldg256_i32x8(const void* ptr, int32_t (&out)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.nc.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
    out[0] = static_cast<int32_t>(static_cast<uint32_t>(r0));
    out[1] = static_cast<int32_t>(static_cast<uint32_t>(r0 >> 32));
    out[2] = static_cast<int32_t>(static_cast<uint32_t>(r1));
    out[3] = static_cast<int32_t>(static_cast<uint32_t>(r1 >> 32));
    out[4] = static_cast<int32_t>(static_cast<uint32_t>(r2));
    out[5] = static_cast<int32_t>(static_cast<uint32_t>(r2 >> 32));
    out[6] = static_cast<int32_t>(static_cast<uint32_t>(r3));
    out[7] = static_cast<int32_t>(static_cast<uint32_t>(r3 >> 32));
#else
    const int4 v0 = __ldg(reinterpret_cast<const int4*>(ptr));
    const int4 v1 = __ldg(reinterpret_cast<const int4*>(ptr) + 1);
    out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
    out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
#endif
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    if (src_bytes == 16) {
        *reinterpret_cast<uint4*>(static_cast<uintptr_t>(smem_addr)) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(static_cast<uintptr_t>(smem_addr)) = make_uint4(0u, 0u, 0u, 0u);
    }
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

__device__ __forceinline__ void mma_f16_m16n8k16_f32(
    float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])
    );
#else
    (void)c; (void)a; (void)b;
#endif
}

// Bit-exact `mul1` (`0x83DCD12D`) FP16 codebook decode matching ExLlamaV3 `ngram_codec.py` / `ngram.cu`.
__device__ __forceinline__ float decode_mul1_fp16_f32(uint32_t state) {
    const uint32_t prod = state * kMul1Mult;
    const uint32_t bsum = __dp4a(prod, 0x01010101u, 0u);
    const float h       = 1024.0f + static_cast<float>(bsum);
    const float k_inv   = __half2float(__ushort_as_half(0x1eeeu));
    const float k_bias  = __half2float(__ushort_as_half(0xc931u));
    return __half2float(__float2half_rn(fmaf(h, k_inv, k_bias)));
}

// Exact 256-point orthonormal Walsh-Hadamard transform inside 1 warp (32 lanes x 8 contiguous elems/lane).
// Lane `l` holds elements `i = 8*l + 0..7`. Scale = 1/sqrt(256) = 0.0625f.
__device__ __forceinline__ void had_256_warp_f32(float (&v)[8], int lane) {
    // Stage 1 (stride 1): (0,1), (2,3), (4,5), (6,7)
    float t0 = v[0] + v[1], t1 = v[0] - v[1];
    float t2 = v[2] + v[3], t3 = v[2] - v[3];
    float t4 = v[4] + v[5], t5 = v[4] - v[5];
    float t6 = v[6] + v[7], t7 = v[6] - v[7];

    // Stage 2 (stride 2): (0,2), (1,3), (4,6), (5,7)
    float u0 = t0 + t2, u2 = t0 - t2;
    float u1 = t1 + t3, u3 = t1 - t3;
    float u4 = t4 + t6, u6 = t4 - t6;
    float u5 = t5 + t7, u7 = t5 - t7;

    // Stage 3 (stride 4): (0,4), (1,5), (2,6), (3,7)
    v[0] = u0 + u4; v[4] = u0 - u4;
    v[1] = u1 + u5; v[5] = u1 - u5;
    v[2] = u2 + u6; v[6] = u2 - u6;
    v[3] = u3 + u7; v[7] = u3 - u7;

    // Stages 4..8 (strides 8, 16, 32, 64, 128 via warp shuffle XOR)
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const float sign = (lane & d) ? -1.0f : 1.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float other = __shfl_xor_sync(0xffffffffu, v[k], d);
            v[k] = fmaf(v[k], sign, other);
        }
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] *= 0.0625f;
    }
}

__device__ __forceinline__ int8_t f32_to_i8_sat(float x) {
    const float c = fminf(fmaxf(x, -127.0f), 127.0f);
    return static_cast<int8_t>(__float2int_rn(c));
}

__device__ __forceinline__ int32_t pack_i8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return static_cast<int32_t>(static_cast<uint8_t>(a)) |
           (static_cast<int32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<int32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<int32_t>(static_cast<uint8_t>(d)) << 24);
}

// ============================================================================
// FAMILY 1: EXL3 K=4 Trellis `embed_tokens` Lookup + 256-pt WHT -> HC4 / Single
// ============================================================================
// 1 warp (32 lanes) per (token t, group g in 0..G-1).
// Each group is 65 uint16_t words: word 0 = fp16 scale, words 1..64 = 256 x 4-bit ring stream.
// Lane `l` decodes 8 contiguous elements `i = 8*l .. 8*l+7`, runs in-warp 256-pt WHT, multiplies
// by `signs[g, i]`, and writes all 4 HC streams (EXPAND_HC4=true) or 1 flat row (EXPAND_HC4=false).

template <typename OutT, bool EXPAND_HC4, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void embed_exl3_k4_kernel(
    const int32_t*  __restrict__ token_ids, // [T]
    const uint16_t* __restrict__ trellis,   // [V, G * 65]
    const __half*   __restrict__ signs,     // [G, 256] (optional nullptr)
    OutT*           __restrict__ out,       // [T, 4, H] if EXPAND_HC4 else [T, H]
    int T,
    int H,
    int vocab_size
) {
    __shared__ uint16_t sh_ring[WARPS_PER_CTA][66];

    pdl_wait();
    const int warp = (WARPS_PER_CTA == 1) ? 0 : (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int G    = H >> 8; // H / 256 (10 for H=2560)
    const int total_rings = T * G;
    const int ring_id = static_cast<int>(blockIdx.x) * WARPS_PER_CTA + warp;
    if (ring_id >= total_rings) {
        pdl_trigger();
        return;
    }

    const int t = ring_id / G;
    const int g = ring_id - t * G;
    int tok = __ldg(token_ids + t);
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;

    const size_t row_words = static_cast<size_t>(G) * 65ULL;
    const uint16_t* src = trellis + static_cast<size_t>(tok) * row_words + static_cast<size_t>(g) * 65ULL;

    // Cooperative warp load of 65 uint16_t words into per-warp SMEM (zero __syncthreads needed!)
    uint16_t* sw = sh_ring[warp];
    sw[lane]      = __ldg(src + lane);
    sw[lane + 32] = __ldg(src + lane + 32);
    if (lane == 0) sw[64] = __ldg(src + 64);
    __syncwarp();

    const float scale = __half2float(__ushort_as_half(sw[0]));

    // Lane `l` owns positions `i_base .. i_base + 7` (`i_base = 8 * lane`).
    // Words in stream (1-based in sw):
    //   pos i_base..i_base+3 live in word `w0 = 2*lane`,
    //   pos i_base+4..i_base+7 live in word `w1 = 2*lane + 1`,
    //   preceding 3 symbols `i_base-3..i_base-1` live in top 12 bits of word `wm = (2*lane - 1) & 63`!
    const uint32_t wm = static_cast<uint32_t>(sw[1 + ((2 * lane + 63) & 63)]);
    const uint32_t w0 = static_cast<uint32_t>(sw[1 + (2 * lane)]);
    const uint32_t w1 = static_cast<uint32_t>(sw[1 + (2 * lane + 1)]);

    // Build 11 consecutive 4-bit symbols `s[-3 .. +7]` in a 44-bit shift register:
    //   sym[k] for k in -3..7 lives at nibble `k + 3`.
    // Wait: state[i] = sym[i] | (sym[i-1] << 4) | (sym[i-2] << 8) | (sym[i-3] << 12).
    const uint32_t s_m3 = (wm >> 4)  & 0xFu;
    const uint32_t s_m2 = (wm >> 8)  & 0xFu;
    const uint32_t s_m1 = (wm >> 12) & 0xFu;
    const uint32_t s_0  = (w0 >> 0)  & 0xFu;
    const uint32_t s_1  = (w0 >> 4)  & 0xFu;
    const uint32_t s_2  = (w0 >> 8)  & 0xFu;
    const uint32_t s_3  = (w0 >> 12) & 0xFu;
    const uint32_t s_4  = (w1 >> 0)  & 0xFu;
    const uint32_t s_5  = (w1 >> 4)  & 0xFu;
    const uint32_t s_6  = (w1 >> 8)  & 0xFu;
    const uint32_t s_7  = (w1 >> 12) & 0xFu;

    float v[8];
    v[0] = decode_mul1_fp16_f32(s_0 | (s_m1 << 4) | (s_m2 << 8) | (s_m3 << 12)) * scale;
    v[1] = decode_mul1_fp16_f32(s_1 | (s_0  << 4) | (s_m1 << 8) | (s_m2 << 12)) * scale;
    v[2] = decode_mul1_fp16_f32(s_2 | (s_1  << 4) | (s_0  << 8) | (s_m1 << 12)) * scale;
    v[3] = decode_mul1_fp16_f32(s_3 | (s_2  << 4) | (s_1  << 8) | (s_0  << 12)) * scale;
    v[4] = decode_mul1_fp16_f32(s_4 | (s_3  << 4) | (s_2  << 8) | (s_1  << 12)) * scale;
    v[5] = decode_mul1_fp16_f32(s_5 | (s_4  << 4) | (s_3  << 8) | (s_2  << 12)) * scale;
    v[6] = decode_mul1_fp16_f32(s_6 | (s_5  << 4) | (s_4  << 8) | (s_3  << 12)) * scale;
    v[7] = decode_mul1_fp16_f32(s_7 | (s_6  << 4) | (s_5  << 8) | (s_4  << 12)) * scale;

    had_256_warp_f32(v, lane);

    const int col_base = g * 256 + lane * 8;
    if (signs != nullptr) {
        float sg[8];
        load8_f32(signs + col_base, sg);
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] *= sg[k];
    }

    pdl_trigger();
    if constexpr (EXPAND_HC4) {
        #pragma unroll
        for (int s = 0; s < kHcStreams; ++s) {
            store8_from_f32(out + (static_cast<size_t>(t) * kHcStreams + s) * H + col_base, v);
        }
    } else {
        store8_from_f32(out + static_cast<size_t>(t) * H + col_base, v);
    }
}

// ============================================================================
// FAMILY 2: `ng3` PLE K=3 Tail-Biting Trellis Decode + Layer-1 PLE Injection
// ============================================================================

// 2A) `ng3` K=3 tail-biting ring decode (`dim=160`, `31` u16 words/row = `62 B/row`) + `head_bias F16 [16, 160]`.
// 1 warp (32 lanes) per (token t, head h in 0..15); each lane decodes 5 coalesced elements `i = lane + k*32`.
template <typename OutT, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void ple_ng3_dequant_kernel(
    const uint16_t* __restrict__ packed_rows, // [T, 16, 31] (or [U, 31] if inverse_idx != nullptr)
    const int32_t*  __restrict__ inverse_idx, // optional [T * 16] indirection into packed_rows
    const __half*   __restrict__ head_bias,   // [16, 160] (optional nullptr)
    OutT*           __restrict__ emb_out,     // [T, 2560]
    int T
) {
    __shared__ uint16_t sh_ring[WARPS_PER_CTA][32];

    pdl_wait();
    const int warp = (WARPS_PER_CTA == 1) ? 0 : (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int ring_id = static_cast<int>(blockIdx.x) * WARPS_PER_CTA + warp;
    const int total_rings = T * kPleHeads;
    if (ring_id >= total_rings) {
        pdl_trigger();
        return;
    }

    const int t = ring_id >> 4;
    const int h = ring_id & 15;
    const int src_row = (inverse_idx != nullptr) ? __ldg(inverse_idx + ring_id) : ring_id;
    const uint16_t* src = packed_rows + static_cast<size_t>(src_row) * kPleRowWords;

    uint16_t* sw = sh_ring[warp];
    if (lane < kPleRowWords) sw[lane] = __ldg(src + lane);
    __syncwarp();

    const float scale = __half2float(__ushort_as_half(sw[0]));
    OutT* dst = emb_out + static_cast<size_t>(t) * kHiddenSize + h * kPleHeadDim;

    auto extract_sym = [&](int p) -> uint32_t {
        if (p < 0) p += kPleHeadDim;
        const int bit = p * 3;
        const int w0_idx = bit >> 4;
        const int w1_idx = (w0_idx == 29) ? 0 : (w0_idx + 1);
        const uint32_t win = static_cast<uint32_t>(sw[1 + w0_idx]) |
                             (static_cast<uint32_t>(sw[1 + w1_idx]) << 16);
        return (win >> (bit & 15)) & 7u;
    };

    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int i = lane + k * 32; // 0..159 (coalesced across 32 lanes!)
        const uint32_t s0 = extract_sym(i);
        const uint32_t s1 = extract_sym(i - 1);
        const uint32_t s2 = extract_sym(i - 2);
        const uint32_t s3 = extract_sym(i - 3);
        const uint32_t s4 = extract_sym(i - 4);
        const uint32_t s5 = extract_sym(i - 5);
        const uint32_t state = (s0 | (s1 << 3) | (s2 << 6) | (s3 << 9) | (s4 << 12) | ((s5 & 1u) << 15)) & 0xFFFFu;
        float v = decode_mul1_fp16_f32(state) * scale;
        if (head_bias != nullptr) {
            v += __half2float(__ldg(head_bias + h * kPleHeadDim + i));
        }
        dst[i] = from_f32<OutT>(v);
    }
    pdl_trigger();
}

// 2B) High-BW FP16 Linear Projection `Y[T, N] = X[T, K] @ W[N, K]^T` for Layer-1 PLE (`key_proj` & `value_proj`).
//     - Decode (`T <= 16`): 2 rows/CTA, 320 threads (for K=2560: 8 FP16 = 16 B/thread -> 100% coalesced, 0 spills!).
//     - Prefill (`T > 16`): Blackwell `mma.sync.aligned.m16n8k16` FP16-TC (`BM=64, BN=64, BK=32`, 16 KB SMEM, 0 spills!).

template <int NT>
__global__ __launch_bounds__(320)
void ple_fp16_proj_dec_kernel(
    const __half* __restrict__ X, // [T, 2560]
    const __half* __restrict__ W, // [N, 2560]
    __half*       __restrict__ Y, // [T, N]
    int T, int N
) {
    __shared__ float sh_red[2][NT][10]; // 2 rows x NT x 10 warps (<= 1280 B at NT=16)

    pdl_wait();
    const int r0   = static_cast<int>(blockIdx.x) * 2;
    const int tid  = static_cast<int>(threadIdx.x); // 0..319 (10 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col  = tid * 8; // 0..2552 (exact 2560 coverage in 1 single load!)

    if (r0 >= N) {
        pdl_trigger();
        return;
    }
    const bool has_r1 = (r0 + 1 < N);

    // Load 8 FP16 weights per row using 128-bit loads (2 rows = 32 B/thread)
    float w0[8], w1[8];
    load8_f32(W + static_cast<size_t>(r0) * kHiddenSize + col, w0);
    if (has_r1) {
        load8_f32(W + static_cast<size_t>(r0 + 1) * kHiddenSize + col, w1);
    }

    float acc0[NT];
    float acc1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < T) {
            float xv[8];
            load8_f32(X + static_cast<size_t>(t) * kHiddenSize + col, xv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc0[t] = fmaf(xv[i], w0[i], acc0[t]);
                if (has_r1) acc1[t] = fmaf(xv[i], w1[i], acc1[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v0 = acc0[t];
        float v1 = acc1[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, o);
            v1 += __shfl_down_sync(0xffffffffu, v1, o);
        }
        if (lane == 0) {
            sh_red[0][t][warp] = v0;
            sh_red[1][t][warp] = v1;
        }
    }
    __syncthreads();

    if (tid < NT) {
        const int t = tid;
        if (t < T) {
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 10; ++w) {
                s0 += sh_red[0][t][w];
                s1 += sh_red[1][t][w];
            }
            Y[static_cast<size_t>(t) * N + r0] = __float2half_rn(s0);
            if (has_r1) Y[static_cast<size_t>(t) * N + r0 + 1] = __float2half_rn(s1);
        }
    }
    pdl_trigger();
}

// Prefill FP16-TC GEMM: Y[T, N] = X[T, K] @ W[N, K]^T (BM=64, BN=64, BK=32, 2 stages = 16 KB SMEM, 0 spills).
__global__ __launch_bounds__(128, 2)
void ple_fp16_proj_tc_prefill_kernel(
    const __half* __restrict__ X, // [T, K]
    const __half* __restrict__ W, // [N, K]
    __half*       __restrict__ Y, // [T, N]
    int T, int N, int K
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    // Padded stride BK + 8 avoids shared memory bank conflicts on 16-bit loads
    __shared__ alignas(16) __half sh_A[2][BM][BK + 8];
    __shared__ alignas(16) __half sh_B[2][BN][BK + 8];

    pdl_wait();
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    const int tid    = static_cast<int>(threadIdx.x); // 0..127 (4 warps: 2x2)
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp >> 1; // 0..1 (32 rows/warp = 2 x m16)
    const int wn     = warp & 1;  // 0..1 (32 cols/warp = 4 x n8)
    const int g      = lane >> 2; // 0..7
    const int t      = lane & 3;  // 0..3

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0.0f;

    auto issue_tile = [&](int stage, int k0) {
        // 64 rows x 32 halfs = 256 uint4s -> 2 iterations per 128 threads
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 128;
            const int r   = idx >> 2;        // 0..63
            const int c8  = (idx & 3) * 8;   // 0, 8, 16, 24
            const int gm  = m_base + r;
            const int gn  = n_base + r;
            cp_async_cg_16(smem_u32(&sh_A[stage][r][c8]),
                           X + static_cast<size_t>(gm < T ? gm : 0) * K + k0 + c8,
                           (gm < T) ? 16 : 0);
            cp_async_cg_16(smem_u32(&sh_B[stage][r][c8]),
                           W + static_cast<size_t>(gn < N ? gn : 0) * K + k0 + c8,
                           (gn < N) ? 16 : 0);
        }
        cp_async_commit();
    };

    const int n_ktiles = K / BK;
    issue_tile(0, 0);

    for (int kt = 0; kt < n_ktiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < n_ktiles) {
            issue_tile(nxt, (kt + 1) * BK);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wm * 32 + mi * 16 + g;
                const int r8 = r0 + 8;
                a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&sh_A[cur][r0][kk + t * 2]);
                a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&sh_A[cur][r8][kk + t * 2]);
                a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&sh_A[cur][r0][kk + 8 + t * 2]);
                a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&sh_A[cur][r8][kk + 8 + t * 2]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nr = wn * 32 + ni * 8 + g;
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&sh_B[cur][nr][kk + t * 2]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&sh_B[cur][nr][kk + 8 + t * 2]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_f16_m16n8k16_f32(acc[mi][ni], a_frag[mi], b_frag);
                }
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_base + wm * 32 + mi * 16 + g;
        const int r8 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = n_base + wn * 32 + ni * 8 + t * 2;
            if (c0 + 1 < N) {
                if (r0 < T) {
                    *reinterpret_cast<__half2*>(Y + static_cast<size_t>(r0) * N + c0) =
                        __floats2half2_rn(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (r8 < T) {
                    *reinterpret_cast<__half2*>(Y + static_cast<size_t>(r8) * N + c0) =
                        __floats2half2_rn(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    }
    pdl_trigger();
}

// 2C) Fused Layer-1 PLE Gate + Grouped `ONE_PLUS_W` RMSNorm (`norm_key`, `norm_query`, `norm_conv`).
//     - Grid: `(T, 4)`, Block: `320` threads (10 warps x 8 elems/thread = 2560 exact!).
//     - Special `T1_FUSED_CONV = true` mode (for T == 1 linear decode): ALSO runs `dilation=3, k=4`
//       depthwise conv1d + SiLU + rolling `conv_state` update + in-place `X_hc4` addition in ONE launch!
template <typename XType, typename NormT, bool ADD_ONE, bool T1_FUSED_CONV>
__global__ __launch_bounds__(320)
void ple_gate_norm_kernel(
    XType*        __restrict__ X_hc4,           // [T, 4, 2560] (read-only unless T1_FUSED_CONV)
    const __half* __restrict__ K_raw,           // [T, 4, 2560]
    const __half* __restrict__ V_raw,           // [T, 2560]
    const NormT*  __restrict__ norm_key_w,      // [10240]
    const NormT*  __restrict__ norm_query_w,    // [10240]
    const NormT*  __restrict__ norm_conv_w,     // [10240]
    float*        __restrict__ gated_out,       // [T, 4, 2560] FP32 (unused if T1_FUSED_CONV)
    __half*       __restrict__ normed_out,      // [T, 4, 2560] FP16 (unused if T1_FUSED_CONV)
    const __half* __restrict__ conv_w,          // [10240, 4] (only if T1_FUSED_CONV)
    __half*       __restrict__ conv_state,      // [10240, 9] (only if T1_FUSED_CONV)
    __half*       __restrict__ conv_state_snap, // optional [10240, 9] snapshot before update
    bool          write_state,
    int           T,
    float         eps
) {
    __shared__ float sh_red[2][10];
    __shared__ float sh_scalar[3];

    pdl_wait();
    const int t    = static_cast<int>(blockIdx.x);
    const int h    = static_cast<int>(blockIdx.y); // 0..3
    const int tid  = static_cast<int>(threadIdx.x); // 0..319
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = tid * 8;
    const int ch0  = h * kHiddenSize + d0;
    if (t >= T || h >= kHcStreams) {
        pdl_trigger();
        return;
    }

    const size_t x_off = (static_cast<size_t>(t) * kHcStreams + h) * kHiddenSize + d0;
    float kv[8], qv[8];
    load8_f32(K_raw + x_off, kv);
    load8_f32(X_hc4 + x_off, qv);

    float ssk = 0.0f, ssq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ssk = fmaf(kv[i], kv[i], ssk);
        ssq = fmaf(qv[i], qv[i], ssq);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ssk += __shfl_down_sync(0xffffffffu, ssk, o);
        ssq += __shfl_down_sync(0xffffffffu, ssq, o);
    }
    if (lane == 0) {
        sh_red[0][warp] = ssk;
        sh_red[1][warp] = ssq;
    }
    __syncthreads();
    if (warp == 0) {
        float rk = (lane < 10) ? sh_red[0][lane] : 0.0f;
        float rq = (lane < 10) ? sh_red[1][lane] : 0.0f;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            rk += __shfl_down_sync(0xffffffffu, rk, o);
            rq += __shfl_down_sync(0xffffffffu, rq, o);
        }
        if (lane == 0) {
            sh_scalar[0] = rsqrtf(rk * (1.0f / static_cast<float>(kHiddenSize)) + eps);
            sh_scalar[1] = rsqrtf(rq * (1.0f / static_cast<float>(kHiddenSize)) + eps);
        }
    }
    __syncthreads();
    const float inv_k = sh_scalar[0];
    const float inv_q = sh_scalar[1];

    float nk[8], nq[8];
    load8_f32(norm_key_w + ch0, nk);
    load8_f32(norm_query_w + ch0, nq);

    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float gk = ADD_ONE ? (1.0f + nk[i]) : nk[i];
        const float gq = ADD_ONE ? (1.0f + nq[i]) : nq[i];
        dot = fmaf(kv[i] * inv_k * gk, qv[i] * inv_q * gq, dot);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
    if (lane == 0) sh_red[0][warp] = dot;
    __syncthreads();

    float vv[8];
    load8_f32(V_raw + static_cast<size_t>(t) * kHiddenSize + d0, vv);

    if (warp == 0) {
        float rd = (lane < 10) ? sh_red[0][lane] : 0.0f;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) rd += __shfl_down_sync(0xffffffffu, rd, o);
        if (lane == 0) {
            const float g = rd * 0.01976423537605237f; // 1 / sqrt(2560.0)
            const float a = sqrtf(fmaxf(fabsf(g), 1e-6f));
            const float ss = (g > 0.0f) ? a : ((g < 0.0f) ? -a : 0.0f);
            sh_scalar[2] = sigmoid_f32(ss);
        }
    }
    __syncthreads();
    const float g_sig = sh_scalar[2];

    float gv[8];
    float ssg = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        gv[i] = g_sig * vv[i];
        ssg = fmaf(gv[i], gv[i], ssg);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ssg += __shfl_down_sync(0xffffffffu, ssg, o);
    if (lane == 0) sh_red[0][warp] = ssg;
    __syncthreads();
    if (warp == 0) {
        float rg = (lane < 10) ? sh_red[0][lane] : 0.0f;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) rg += __shfl_down_sync(0xffffffffu, rg, o);
        if (lane == 0) sh_scalar[0] = rsqrtf(rg * (1.0f / static_cast<float>(kHiddenSize)) + eps);
    }
    __syncthreads();
    const float inv_g = sh_scalar[0];

    float nc[8];
    load8_f32(norm_conv_w + ch0, nc);
    float nv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float gc = ADD_ONE ? (1.0f + nc[i]) : nc[i];
        nv[i] = __half2float(__float2half_rn(gv[i] * inv_g * gc));
    }

    if constexpr (T1_FUSED_CONV) {
        float x_out[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = ch0 + i;
            const __half* cw = conv_w + static_cast<size_t>(c) * 4ULL;
            __half* st       = conv_state + static_cast<size_t>(c) * kPleConvStateLen;
            float s_arr[kPleConvStateLen];
            #pragma unroll
            for (int k = 0; k < kPleConvStateLen; ++k) s_arr[k] = __half2float(st[k]);
            if (conv_state_snap != nullptr) {
                __half* sn = conv_state_snap + static_cast<size_t>(c) * kPleConvStateLen;
                #pragma unroll
                for (int k = 0; k < kPleConvStateLen; ++k) sn[k] = st[k];
            }
            const float y = __half2float(cw[0]) * s_arr[0] +
                            __half2float(cw[1]) * s_arr[3] +
                            __half2float(cw[2]) * s_arr[6] +
                            __half2float(cw[3]) * nv[i];
            const float conv_y = silu_f32(y);
            x_out[i] = qv[i] + gv[i] + conv_y;
            if (write_state) {
                #pragma unroll
                for (int k = 0; k < kPleConvStateLen - 1; ++k) st[k] = __float2half_rn(s_arr[k + 1]);
                st[kPleConvStateLen - 1] = __float2half_rn(nv[i]);
            }
        }
        pdl_trigger();
        store8_from_f32(X_hc4 + x_off, x_out);
    } else {
        pdl_trigger();
        store8_from_f32(gated_out + x_off, gv);
        store8_from_f32(normed_out + x_off, nv);
    }
}

// 2D) `dilation=3, k=4` Causal Depthwise Conv1d + SiLU + In-Place `X_hc4` Inject:
//     Decode / Tree-Verify (`T <= 16`): 1 thread per channel `c in 0..10239` (40 CTAs x 256 threads).
//     Supports both linear sequences (`parent_idx == nullptr`) and Tree-DFlash2 (`parent_idx != nullptr`),
//     plus optional `conv_state_snap` rollback snapshot and `write_state=false` speculative verify!
template <typename XType>
__global__ __launch_bounds__(256)
void ple_dilated_conv_inject_dec_kernel(
    XType*         __restrict__ X_hc4,           // [T, 10240] (in-place updated)
    const float*   __restrict__ gated,           // [T, 10240]
    const __half*  __restrict__ normed,          // [T, 10240]
    const __half*  __restrict__ conv_w,          // [10240, 4]
    __half*        __restrict__ conv_state,      // [10240, 9]
    __half*        __restrict__ conv_state_snap, // optional [10240, 9]
    const int32_t* __restrict__ parent_idx,      // optional [T] tree parent (<0 => root in conv_state)
    bool           write_state,
    int            T
) {
    pdl_wait();
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= kHcFlatDim) {
        pdl_trigger();
        return;
    }

    const __half* cw = conv_w + static_cast<size_t>(c) * 4ULL;
    const float w0 = __half2float(cw[0]);
    const float w1 = __half2float(cw[1]);
    const float w2 = __half2float(cw[2]);
    const float w3 = __half2float(cw[3]);

    __half* st = conv_state + static_cast<size_t>(c) * kPleConvStateLen;
    float s[kPleConvStateLen];
    #pragma unroll
    for (int k = 0; k < kPleConvStateLen; ++k) {
        const __half sv = st[k];
        s[k] = __half2float(sv);
        if (conv_state_snap != nullptr) {
            conv_state_snap[static_cast<size_t>(c) * kPleConvStateLen + k] = sv;
        }
    }

    if (parent_idx == nullptr) {
        for (int t = 0; t < T; ++t) {
            const size_t idx = static_cast<size_t>(t) * kHcFlatDim + c;
            const float x = __half2float(normed[idx]);
            const float y = fmaf(w0, s[0], fmaf(w1, s[3], fmaf(w2, s[6], w3 * x)));
            const float cy = silu_f32(y);
            X_hc4[idx] = from_f32<XType>(to_f32(X_hc4[idx]) + gated[idx] + cy);
            #pragma unroll
            for (int k = 0; k < kPleConvStateLen - 1; ++k) s[k] = s[k + 1];
            s[kPleConvStateLen - 1] = x;
        }
        if (write_state) {
            #pragma unroll
            for (int k = 0; k < kPleConvStateLen; ++k) st[k] = __float2half_rn(s[k]);
        }
    } else {
        // Tree-DFlash2 mode (`T <= 16`): walk exact tree ancestors 3, 6, 9 steps back!
        // `parent_idx[t] < 0` means the step before `t` is the last committed token (`s[8]`).
        auto fetch_tree_back = [&](int node, int steps) -> float {
            int cur = node;
            int rem = steps;
            while (rem > 0 && cur >= 0) {
                cur = __ldg(parent_idx + cur);
                --rem;
            }
            if (cur >= 0) {
                return __half2float(normed[static_cast<size_t>(cur) * kHcFlatDim + c]);
            }
            // Stepped into history: `rem == 0` -> `s[8]`, `rem == 1` -> `s[7]`, ..., `rem == 8` -> `s[0]`.
            const int hist_idx = (kPleConvStateLen - 1) - rem;
            return (hist_idx >= 0) ? s[hist_idx] : 0.0f;
        };

        for (int t = 0; t < T; ++t) {
            const size_t idx = static_cast<size_t>(t) * kHcFlatDim + c;
            const float x0 = __half2float(normed[idx]);
            const float x3 = fetch_tree_back(t, 3);
            const float x6 = fetch_tree_back(t, 6);
            const float x9 = fetch_tree_back(t, 9);
            const float y  = fmaf(w0, x9, fmaf(w1, x6, fmaf(w2, x3, w3 * x0)));
            const float cy = silu_f32(y);
            X_hc4[idx] = from_f32<XType>(to_f32(X_hc4[idx]) + gated[idx] + cy);
        }
        // Note: in Tree-DFlash2 verify, `write_state` is typically false; if true, caller commits
        // via linear replay or separate commit kernel.
    }
    pdl_trigger();
}

// 2E) Prefill Tiled `dilation=3, k=4` Causal Depthwise Conv1d + SiLU + In-Place `X_hc4` Inject (`T > 16`).
//     Grid: `(C / 256, ceil(T / 64))` = `40 * 32 = 1280` CTAs at `T=2048` -> full SM saturation!
//     Snapshot & final state update handled without race via separate tiny 40-CTA state update or last-tile write.
template <typename XType>
__global__ __launch_bounds__(256)
void ple_dilated_conv_inject_prefill_kernel(
    XType*        __restrict__ X_hc4,      // [T, 10240]
    const float*  __restrict__ gated,      // [T, 10240]
    const __half* __restrict__ normed,     // [T, 10240]
    const __half* __restrict__ conv_w,     // [10240, 4]
    const __half* __restrict__ conv_state, // [10240, 9] (read-only during parallel tiles!)
    int           T
) {
    pdl_wait();
    const int c  = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    if (c >= kHcFlatDim || t0 >= T) {
        pdl_trigger();
        return;
    }

    const __half* cw = conv_w + static_cast<size_t>(c) * 4ULL;
    const float w0 = __half2float(cw[0]);
    const float w1 = __half2float(cw[1]);
    const float w2 = __half2float(cw[2]);
    const float w3 = __half2float(cw[3]);
    const __half* st = conv_state + static_cast<size_t>(c) * kPleConvStateLen;

    auto read_at = [&](int tau) -> float {
        if (tau >= 0) {
            return __half2float(normed[static_cast<size_t>(tau) * kHcFlatDim + c]);
        }
        return __half2float(st[kPleConvStateLen + tau]);
    };

    const int t_end = (t0 + 64 < T) ? (t0 + 64) : T;
    for (int t = t0; t < t_end; ++t) {
        const float x9 = read_at(t - 9);
        const float x6 = read_at(t - 6);
        const float x3 = read_at(t - 3);
        const float x0 = __half2float(normed[static_cast<size_t>(t) * kHcFlatDim + c]);
        const float y  = fmaf(w0, x9, fmaf(w1, x6, fmaf(w2, x3, w3 * x0)));
        const size_t idx = static_cast<size_t>(t) * kHcFlatDim + c;
        X_hc4[idx] = from_f32<XType>(to_f32(X_hc4[idx]) + gated[idx] + silu_f32(y));
    }
    pdl_trigger();
}

__global__ __launch_bounds__(256)
void ple_conv_state_shift_prefill_kernel(
    const __half* __restrict__ normed,          // [T, 10240]
    __half*       __restrict__ conv_state,      // [10240, 9]
    __half*       __restrict__ conv_state_snap, // optional [10240, 9]
    int           T
) {
    pdl_wait();
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= kHcFlatDim) {
        pdl_trigger();
        return;
    }
    __half* st = conv_state + static_cast<size_t>(c) * kPleConvStateLen;
    const __half s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3], s4 = st[4];
    const __half s5 = st[5], s6 = st[6], s7 = st[7], s8 = st[8];
    if (conv_state_snap != nullptr) {
        __half* sn = conv_state_snap + static_cast<size_t>(c) * kPleConvStateLen;
        sn[0] = s0; sn[1] = s1; sn[2] = s2; sn[3] = s3; sn[4] = s4;
        sn[5] = s5; sn[6] = s6; sn[7] = s7; sn[8] = s8;
    }
    auto pick_old = [&](int idx) -> __half {
        switch (idx) {
            case 0: return s0; case 1: return s1; case 2: return s2;
            case 3: return s3; case 4: return s4; case 5: return s5;
            case 6: return s6; case 7: return s7; default: return s8;
        }
    };
    #pragma unroll
    for (int k = 0; k < kPleConvStateLen; ++k) {
        const int tau = T - kPleConvStateLen + k;
        st[k] = (tau >= 0) ? normed[static_cast<size_t>(tau) * kHcFlatDim + c]
                           : pick_old(kPleConvStateLen + tau);
    }
    pdl_trigger();
}

// ============================================================================
// FAMILY 3: `GatedResidual` HC Mixer Suite (4 streams, H=2560, R=320, INT8_ROW)
// ============================================================================

// 3A) Fused (optional Writeback + optional DFlash-2 Tap) + Per-Stream `ONE_PLUS_W` RMSNorm
//     + Group-128 Symmetric INT8 Activation Quantization!
//     Grid: `(T, 4)`, Block: `320` threads (10 warps x 8 elems/thread = 2560 exact!).
//     Group-128 quant: every 16 threads (half-warp) = 128 contiguous elements -> 16-lane warp-xor amax
//     with ZERO SMEM and ZERO extra barriers! Produces BOTH `X_norm [T, 4, 2560]` (BF16) AND
//     `X_q8 [T, 10240]` (INT8) + `X_g128_sc [T, 80]` (FP32) in ONE single pass!
template <typename XType, typename NormT, bool ADD_ONE, bool DO_WRITEBACK, bool QUANT_G128>
__global__ __launch_bounds__(320)
void hc_wb_rmsnorm_quant_kernel(
    XType*         __restrict__ X_hc4,      // [T, 4, 2560]
    const XType*   __restrict__ y_out,      // [T, 2560] (if DO_WRITEBACK)
    const XType*   __restrict__ y_add,      // optional [T, 2560] (e.g., shared expert)
    const float*   __restrict__ post_w,     // [T, 4] = 2 * sigmoid(...) (if DO_WRITEBACK)
    const NormT*   __restrict__ hc_norm_w,  // [4, 2560]
    __nv_bfloat16* __restrict__ X_norm,     // [T, 4, 2560] BF16
    int8_t*        __restrict__ X_q8,       // [T, 10240] INT8 (if QUANT_G128)
    float*         __restrict__ X_g128_sc,  // [T, 80] FP32 (if QUANT_G128)
    int            T,
    float          eps
) {
    __shared__ float sh_red[10];
    __shared__ float sh_inv;

    pdl_wait();
    const int t    = static_cast<int>(blockIdx.x);
    const int s    = static_cast<int>(blockIdx.y); // 0..3
    const int tid  = static_cast<int>(threadIdx.x); // 0..319
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = tid * 8;
    if (t >= T || s >= kHcStreams) {
        pdl_trigger();
        return;
    }

    const size_t x_off = (static_cast<size_t>(t) * kHcStreams + s) * kHiddenSize + d0;
    float xv[8];
    load8_f32(X_hc4 + x_off, xv);

    if constexpr (DO_WRITEBACK) {
        const float pw = __ldg(post_w + static_cast<size_t>(t) * kHcStreams + s);
        float yv[8];
        load8_f32(y_out + static_cast<size_t>(t) * kHiddenSize + d0, yv);
        if (y_add != nullptr) {
            float av[8];
            load8_f32(y_add + static_cast<size_t>(t) * kHiddenSize + d0, av);
            #pragma unroll
            for (int i = 0; i < 8; ++i) yv[i] += av[i];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            // Round to XType precision so X_hc4 in HBM and subsequent RMSNorm match bit-identically
            const XType upd = from_f32<XType>(fmaf(pw, yv[i], xv[i]));
            xv[i] = to_f32(upd);
        }
        store8_from_f32(X_hc4 + x_off, xv);
    }

    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(xv[i], xv[i], ss);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) sh_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 10) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) sh_inv = rsqrtf(v * (1.0f / static_cast<float>(kHiddenSize)) + eps);
    }
    __syncthreads();
    const float inv = sh_inv;

    float nw[8];
    load8_f32(hc_norm_w + static_cast<size_t>(s) * kHiddenSize + d0, nw);
    float nv[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g = ADD_ONE ? (1.0f + nw[i]) : nw[i];
        nv[i] = xv[i] * inv * g;
        if constexpr (QUANT_G128) amax = fmaxf(amax, fabsf(nv[i]));
    }

    store8_from_f32(X_norm + x_off, nv);

    if constexpr (QUANT_G128) {
        // Half-warp (16 lanes x 8 elems = 128 elems) amax reduction via 4 warp shuffles!
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        }
        const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
        const float inv_sc = 1.0f / sc;
        const int g_idx = s * 20 + (tid >> 4); // 0..79
        if ((tid & 15) == 0) {
            X_g128_sc[static_cast<size_t>(t) * 80ULL + g_idx] = sc;
        }
        const int32_t q0 = pack_i8x4(
            f32_to_i8_sat(nv[0] * inv_sc), f32_to_i8_sat(nv[1] * inv_sc),
            f32_to_i8_sat(nv[2] * inv_sc), f32_to_i8_sat(nv[3] * inv_sc));
        const int32_t q1 = pack_i8x4(
            f32_to_i8_sat(nv[4] * inv_sc), f32_to_i8_sat(nv[5] * inv_sc),
            f32_to_i8_sat(nv[6] * inv_sc), f32_to_i8_sat(nv[7] * inv_sc));
        *reinterpret_cast<int2*>(X_q8 + x_off) = make_int2(q0, q1);
    }
    pdl_trigger();
}

// 3B) Decode (`T = 1..16`) HC Down (`10240 -> 320`) + Injection (`10240 -> 4`) with `INT8_ROW` Weights!
//     - Grid: `160` CTAs (2 rows/CTA of W_down) + `(has_inj ? 2 : 0)` CTAs (2 rows/CTA of W_inj) = `162` CTAs (~1 wave on RTX 5090!).
//     - Block: `320` threads (10 warps). Each thread owns `32` contiguous elements (`320 * 32 = 10240` EXACT!).
//     - ONE `LDG.256` (`L2::evict_first`) loads an ENTIRE `10,240`-byte INT8 weight row in 1 instruction/thread!
//     - Uses `__dp4a` against Group-128 quantized `X_q8` (`tid >> 2` is the exact Group-128 index `0..79`!).
template <int NT, bool HAS_INJ>
__global__ __launch_bounds__(320)
void hc_down_inj_int8_dec_kernel(
    const int8_t* __restrict__ X_q8,       // [T, 10240]
    const float*  __restrict__ X_g128_sc,  // [T, 80]
    const int8_t* __restrict__ W_down_q8,  // [320, 10240]
    const float*  __restrict__ W_down_sc,  // [320]
    const int8_t* __restrict__ W_inj_q8,   // [4, 10240] (if HAS_INJ && INT8)
    const float*  __restrict__ W_inj_sc,   // [4]
    const __half* __restrict__ W_inj_f16,  // optional [4, 10240] FP16 W_inj
    float*        __restrict__ Z_out,      // [T, 320] FP32 (post-SiLU)
    float*        __restrict__ Post_out,   // [T, 4] FP32 (= 2 * sigmoid(...), if HAS_INJ)
    int           T
) {
    __shared__ float sh_red[2][NT][10];

    pdl_wait();
    const int bx     = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x); // 0..319
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int col    = tid * 32; // 0..10208
    const int g128   = tid >> 2; // 0..79

    const bool is_inj = HAS_INJ && (bx >= 160);
    const int  r0     = is_inj ? ((bx - 160) * 2) : (bx * 2);
    const int  n_rows = is_inj ? kHcStreams : kHcRank;
    if (r0 >= n_rows) {
        pdl_trigger();
        return;
    }
    const bool has_r1 = (r0 + 1 < n_rows);

    float acc0[NT];
    float acc1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    if (is_inj && W_inj_q8 == nullptr && W_inj_f16 != nullptr) {
        // Exact FP16 W_inj fallback against dequantized X_q8
        const __half* wr0 = W_inj_f16 + static_cast<size_t>(r0) * kHcFlatDim + col;
        const __half* wr1 = W_inj_f16 + static_cast<size_t>(r0 + 1) * kHcFlatDim + col;
        float w0[32];
        // Process in 4 chunks of 8 to keep register pressure minimal
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            float wf0[8], wf1[8];
            load8_f32(wr0 + ch * 8, wf0);
            if (has_r1) load8_f32(wr1 + ch * 8, wf1);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < T) {
                    const float xsc = __ldg(X_g128_sc + static_cast<size_t>(t) * 80ULL + g128);
                    const int2 xq = *reinterpret_cast<const int2*>(X_q8 + static_cast<size_t>(t) * kHcFlatDim + col + ch * 8);
                    const int8_t* xb = reinterpret_cast<const int8_t*>(&xq);
                    float d0 = 0.0f, d1 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float xv = static_cast<float>(xb[k]);
                        d0 = fmaf(xv, wf0[k], d0);
                        if (has_r1) d1 = fmaf(xv, wf1[k], d1);
                    }
                    acc0[t] = fmaf(d0, xsc, acc0[t]);
                    if (has_r1) acc1[t] = fmaf(d1, xsc, acc1[t]);
                }
            }
        }
        (void)w0;
    } else {
        const int8_t* W_q8 = is_inj ? W_inj_q8 : W_down_q8;
        int32_t w0[8], w1[8];
        ldg256_evict_i32x8(W_q8 + static_cast<size_t>(r0) * kHcFlatDim + col, w0);
        if (has_r1) {
            ldg256_evict_i32x8(W_q8 + static_cast<size_t>(r0 + 1) * kHcFlatDim + col, w1);
        }

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < T) {
                int32_t xq[8];
                ldg256_i32x8(X_q8 + static_cast<size_t>(t) * kHcFlatDim + col, xq);
                const float xsc = __ldg(X_g128_sc + static_cast<size_t>(t) * 80ULL + g128);
                int32_t d0 = 0, d1 = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    d0 = __dp4a(xq[k], w0[k], d0);
                    if (has_r1) d1 = __dp4a(xq[k], w1[k], d1);
                }
                acc0[t] = static_cast<float>(d0) * xsc;
                if (has_r1) acc1[t] = static_cast<float>(d1) * xsc;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v0 = acc0[t];
        float v1 = acc1[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, o);
            v1 += __shfl_down_sync(0xffffffffu, v1, o);
        }
        if (lane == 0) {
            sh_red[0][t][warp] = v0;
            sh_red[1][t][warp] = v1;
        }
    }
    __syncthreads();

    if (tid < NT) {
        const int t = tid;
        if (t < T) {
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 10; ++w) {
                s0 += sh_red[0][t][w];
                s1 += sh_red[1][t][w];
            }
            if (is_inj) {
                const float sc0 = (W_inj_q8 != nullptr) ? __ldg(W_inj_sc + r0) : 1.0f;
                Post_out[static_cast<size_t>(t) * kHcStreams + r0] = 2.0f * sigmoid_f32(s0 * sc0 * 0.25f);
                if (has_r1) {
                    const float sc1 = (W_inj_q8 != nullptr) ? __ldg(W_inj_sc + r0 + 1) : 1.0f;
                    Post_out[static_cast<size_t>(t) * kHcStreams + r0 + 1] = 2.0f * sigmoid_f32(s1 * sc1 * 0.25f);
                }
            } else {
                const float sc0 = __ldg(W_down_sc + r0);
                Z_out[static_cast<size_t>(t) * kHcRank + r0] = silu_f32(s0 * sc0 * 0.25f);
                if (has_r1) {
                    const float sc1 = __ldg(W_down_sc + r0 + 1);
                    Z_out[static_cast<size_t>(t) * kHcRank + r0 + 1] = silu_f32(s1 * sc1 * 0.25f);
                }
            }
        }
    }
    pdl_trigger();
}

// Quantize `Z_out [T, 320]` FP32 -> Group-64 INT8 `Z_q8 [T, 320]` + `Z_g64_sc [T, 5]` (1 warp per token -> <1 us!).
__global__ __launch_bounds__(128)
void hc_quant_z_g64_kernel(
    const float* __restrict__ Z_in,     // [T, 320]
    int8_t*      __restrict__ Z_q8,     // [T, 320]
    float*       __restrict__ Z_g64_sc, // [T, 5]
    int          T
) {
    pdl_wait();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t    = static_cast<int>(blockIdx.x) * 4 + warp;
    if (t >= T) {
        pdl_trigger();
        return;
    }

    const float* z_row  = Z_in + static_cast<size_t>(t) * kHcRank;
    int8_t*      q_row  = Z_q8 + static_cast<size_t>(t) * kHcRank;
    float*       sc_row = Z_g64_sc + static_cast<size_t>(t) * 5ULL;

    // 5 groups of 64 elements: 32 lanes x 2 elements/lane -> full warp amax!
    #pragma unroll
    for (int g = 0; g < 5; ++g) {
        const int base = g * 64 + lane * 2;
        const float2 fv = *reinterpret_cast<const float2*>(z_row + base);
        float amax = fmaxf(fabsf(fv.x), fabsf(fv.y));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0) sc_row[g] = sc;
        const int8_t q0 = f32_to_i8_sat(fv.x * inv_sc);
        const int8_t q1 = f32_to_i8_sat(fv.y * inv_sc);
        q_row[base + 0] = q0;
        q_row[base + 1] = q1;
    }
    pdl_trigger();
}

// 3C) Decode (`T = 1..16`) Fused Z Group-64 Quant + HC Up (`320 -> 4*2560`) + Sigmoid + 4-Stream Weighted Mean Readout!
//     - Eliminates separate `hc_quant_z_g64_kernel` launch (-97 kernel launches/step!) by quantizing `Z_f32 [T, 320]`
//       into SMEM `sh_Z[NT][80]` + `sh_Zsc[NT][5]` in-flight inside each CTA!
//     - ZERO HBM materialization of `[T, 10240]` gates!
//     - Grid: `160` CTAs (`2560 / 16`), Block: `128` threads (`16` sub-warps of `8` lanes = `16` features `d`!).
//     - Pre-loads all 5 `int2` weight chunks per stream (`40 B`) before `__dp4a` for high memory-level parallelism!
template <typename OutT, int NT>
__global__ __launch_bounds__(128, 4)
void hc_up_mix_int8_dec_kernel(
    const float*         __restrict__ Z_f32,     // [T, 320] FP32
    const int8_t*        __restrict__ W_up_q8,   // [10240, 320]
    const float*         __restrict__ W_up_sc,   // [10240]
    const __nv_bfloat16* __restrict__ X_norm,    // [T, 4, 2560]
    OutT*                __restrict__ h_in_out,  // [T, 2560]
    int                  T
) {
    __shared__ alignas(16) int32_t sh_Z[NT][80]; // 80 int32 = 320 int8 per token (<= 5120 B at NT=16)
    __shared__ alignas(16) float   sh_Zsc[NT][5];

    pdl_wait();
    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sw   = tid >> 3;                      // 0..15 (feature offset within CTA)
    const int sub  = tid & 7;                       // 0..7  (lane within 8-lane sub-warp)
    const int d    = static_cast<int>(blockIdx.x) * 16 + sw;

    // Cooperative in-SMEM Group-64 quantization of Z_f32[0..T-1, 0..319] across the 4 warps!
    // Each warp handles tokens `t = warp, warp+4, ...` (each warp has 32 lanes -> 2 elems/lane = 64 elems/group!).
    for (int t = warp; t < T; t += 4) {
        const float* z_row = Z_f32 + static_cast<size_t>(t) * kHcRank;
        #pragma unroll
        for (int g = 0; g < 5; ++g) {
            const int base = g * 64 + lane * 2;
            const float2 fv = *reinterpret_cast<const float2*>(z_row + base);
            float amax = fmaxf(fabsf(fv.x), fabsf(fv.y));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
            const float inv_sc = 1.0f / sc;
            if (lane == 0) sh_Zsc[t][g] = sc;
            const int8_t q0 = f32_to_i8_sat(fv.x * inv_sc);
            const int8_t q1 = f32_to_i8_sat(fv.y * inv_sc);
            const uint16_t pair_lo = static_cast<uint16_t>(static_cast<uint8_t>(q0)) |
                                     (static_cast<uint16_t>(static_cast<uint8_t>(q1)) << 8);
            const uint32_t pair_hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(pair_lo), 1);
            if ((lane & 1) == 0) {
                sh_Z[t][g * 16 + (lane >> 1)] = static_cast<int32_t>(static_cast<uint32_t>(pair_lo) | (pair_hi << 16));
            }
        }
    }
    __syncthreads();

    if (d >= kHiddenSize) {
        pdl_trigger();
        return;
    }

    // Accumulate weighted sum across all 4 streams for each token `t` in registers!
    float out_sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) out_sum[t] = 0.0f;

    #pragma unroll
    for (int s = 0; s < kHcStreams; ++s) {
        const int row = s * kHiddenSize + d;
        const int32_t* w_row = reinterpret_cast<const int32_t*>(W_up_q8 + static_cast<size_t>(row) * kHcRank);
        const float w_sc = __ldg(W_up_sc + row);

        // Issue all 5 `int2` weight loads up-front to hide HBM latency via MLP!
        const int2 w_c0 = __ldg(reinterpret_cast<const int2*>(w_row + 0  + sub * 2));
        const int2 w_c1 = __ldg(reinterpret_cast<const int2*>(w_row + 16 + sub * 2));
        const int2 w_c2 = __ldg(reinterpret_cast<const int2*>(w_row + 32 + sub * 2));
        const int2 w_c3 = __ldg(reinterpret_cast<const int2*>(w_row + 48 + sub * 2));
        const int2 w_c4 = __ldg(reinterpret_cast<const int2*>(w_row + 64 + sub * 2));
        const int2 w_all[5] = {w_c0, w_c1, w_c2, w_c3, w_c4};

        float dot[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) dot[t] = 0.0f;

        #pragma unroll
        for (int g = 0; g < 5; ++g) {
            const int k0 = g * 16 + sub * 2;
            const int2 w2 = w_all[g];
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < T) {
                    int32_t id = __dp4a(sh_Z[t][k0 + 0], w2.x, 0);
                    id = __dp4a(sh_Z[t][k0 + 1], w2.y, id);
                    dot[t] = fmaf(static_cast<float>(id), sh_Zsc[t][g], dot[t]);
                }
            }
        }

        // 8-lane sub-warp reduction (3 shuffles)
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = dot[t];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (sub == 0 && t < T) {
                const float gate = sigmoid_f32(v * w_sc);
                const float xn   = __bfloat162float(X_norm[(static_cast<size_t>(t) * kHcStreams + s) * kHiddenSize + d]);
                out_sum[t] = fmaf(gate, xn, out_sum[t]);
            }
        }
    }

    pdl_trigger();
    if (sub == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < T) {
                h_in_out[static_cast<size_t>(t) * kHiddenSize + d] = from_f32<OutT>(out_sum[t] * 0.25f);
            }
        }
    }
}

// 3D) Prefill (`T > 16`) Blackwell INT8-TC (`mma.s8.m16n8k32`) HC Down (`10240 -> 320`) + W_inj (`10240 -> 4`)!
//     - Tile: `BM = 32, BN = 32, BK = 128` (`16 KB` SMEM, 4 warps = 128 threads, 0 spills!).
//     - Grid: `(10 + (HAS_INJ ? 1 : 0), ceil(T / 32))`: `160..176` CTAs at `T=512`, `640..704` CTAs at `T=2048`!
//     - Group-128 exact scaling: each `BK=128` tile (4 `mma` k32 steps) multiplies `int32` partial by `X_g128_sc[t, kt]`
//       and accumulates in FP32!
template <bool HAS_INJ>
__global__ __launch_bounds__(128, 3)
void hc_down_inj_int8_tc_prefill_kernel(
    const int8_t* __restrict__ X_q8,      // [T, 10240]
    const float*  __restrict__ X_g128_sc, // [T, 80]
    const int8_t* __restrict__ W_down_q8, // [320, 10240]
    const float*  __restrict__ W_down_sc, // [320]
    const int8_t* __restrict__ W_inj_q8,  // [4, 10240] (if HAS_INJ)
    const float*  __restrict__ W_inj_sc,  // [4]
    float*        __restrict__ Z_out,     // [T, 320]
    float*        __restrict__ Post_out,  // [T, 4] (if HAS_INJ)
    int           T
) {
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 128;
    // Swizzled 16B chunks: 128 B = 8 uint4s -> XOR by (r & 7) eliminates all bank conflicts!
    __shared__ alignas(16) int8_t sh_A[2][BM][BK];
    __shared__ alignas(16) int8_t sh_B[2][BN][BK];
    __shared__ alignas(16) float  sh_Asc[2][BM];

    pdl_wait();
    const int n_blk  = static_cast<int>(blockIdx.x); // 0..9 = W_down, 10 = W_inj
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const bool is_inj = HAS_INJ && (n_blk == 10);
    const int n_base = is_inj ? 0 : (n_blk * BN);
    const int n_lim  = is_inj ? kHcStreams : kHcRank;
    const int8_t* W_q8 = is_inj ? W_inj_q8 : W_down_q8;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (4 warps: 2x2)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1; // 0..1 (16 rows/warp = 1 x m16)
    const int wn   = warp & 1;  // 0..1 (16 cols/warp = 2 x n8)
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    float acc_f[2][4]; // 1 m16 x 2 n8 x 4 elems
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc_f[ni][r] = 0.0f;

    auto issue_tile = [&](int stage, int kt) {
        const int k0 = kt * BK;
        // 32 rows x 8 uint4 = 256 uint4s -> 2 iters/thread for A and 2 for B
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx   = tid + it * 128;
            const int r     = idx >> 3;        // 0..31
            const int c4    = idx & 7;         // 0..7 (16B chunk)
            const int c4_sw = c4 ^ (r & 7);
            const int gm    = m_base + r;
            const int gn    = n_base + r;
            cp_async_cg_16(smem_u32(&sh_A[stage][r][c4_sw * 16]),
                           X_q8 + static_cast<size_t>(gm < T ? gm : 0) * kHcFlatDim + k0 + c4 * 16,
                           (gm < T) ? 16 : 0);
            cp_async_cg_16(smem_u32(&sh_B[stage][r][c4_sw * 16]),
                           W_q8 + static_cast<size_t>(gn < n_lim ? gn : 0) * kHcFlatDim + k0 + c4 * 16,
                           (gn < n_lim) ? 16 : 0);
        }
        cp_async_commit();
        if (tid < BM) {
            const int gm = m_base + tid;
            sh_Asc[stage][tid] = (gm < T) ? __ldg(X_g128_sc + static_cast<size_t>(gm) * 80ULL + kt) : 0.0f;
        }
    };

    constexpr int kNumKTiles = kHcFlatDim / BK; // 80
    issue_tile(0, 0);

    for (int kt = 0; kt < kNumKTiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < kNumKTiles) {
            issue_tile(nxt, kt + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int32_t acc_i[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        const int ar0 = wm * 16 + g;
        const int ar8 = ar0 + 8;

        // 4 k32 steps cover BK=128
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c4_lo = ks * 2;
            const int c4_hi = ks * 2 + 1;
            const int sw_a0_lo = (c4_lo ^ (ar0 & 7)) * 16 + t * 4;
            const int sw_a8_lo = (c4_lo ^ (ar8 & 7)) * 16 + t * 4;
            const int sw_a0_hi = (c4_hi ^ (ar0 & 7)) * 16 + t * 4;
            const int sw_a8_hi = (c4_hi ^ (ar8 & 7)) * 16 + t * 4;
            uint32_t a_frag[4];
            a_frag[0] = *reinterpret_cast<const uint32_t*>(&sh_A[cur][ar0][sw_a0_lo]);
            a_frag[1] = *reinterpret_cast<const uint32_t*>(&sh_A[cur][ar8][sw_a8_lo]);
            a_frag[2] = *reinterpret_cast<const uint32_t*>(&sh_A[cur][ar0][sw_a0_hi]);
            a_frag[3] = *reinterpret_cast<const uint32_t*>(&sh_A[cur][ar8][sw_a8_hi]);

            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int br = wn * 16 + ni * 8 + g;
                const int sw_b_lo = (c4_lo ^ (br & 7)) * 16 + t * 4;
                const int sw_b_hi = (c4_hi ^ (br & 7)) * 16 + t * 4;
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&sh_B[cur][br][sw_b_lo]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&sh_B[cur][br][sw_b_hi]);
                mma_s8_m16n8k32_s32(acc_i[ni], a_frag, b_frag);
            }
        }

        const float sc0 = sh_Asc[cur][ar0];
        const float sc8 = sh_Asc[cur][ar8];
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc_f[ni][0] = fmaf(static_cast<float>(acc_i[ni][0]), sc0, acc_f[ni][0]);
            acc_f[ni][1] = fmaf(static_cast<float>(acc_i[ni][1]), sc0, acc_f[ni][1]);
            acc_f[ni][2] = fmaf(static_cast<float>(acc_i[ni][2]), sc8, acc_f[ni][2]);
            acc_f[ni][3] = fmaf(static_cast<float>(acc_i[ni][3]), sc8, acc_f[ni][3]);
        }
        __syncthreads();
    }
    cp_async_wait<0>();

    const float* W_sc = is_inj ? W_inj_sc : W_down_sc;
    const int gr0 = m_base + wm * 16 + g;
    const int gr8 = gr0 + 8;

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int c0 = n_base + wn * 16 + ni * 8 + t * 2;
        if (c0 < n_lim) {
            const float ws0 = __ldg(W_sc + c0);
            const float ws1 = (c0 + 1 < n_lim) ? __ldg(W_sc + c0 + 1) : 0.0f;
            if (is_inj) {
                if (gr0 < T) {
                    Post_out[static_cast<size_t>(gr0) * kHcStreams + c0] = 2.0f * sigmoid_f32(acc_f[ni][0] * ws0 * 0.25f);
                    if (c0 + 1 < n_lim) Post_out[static_cast<size_t>(gr0) * kHcStreams + c0 + 1] = 2.0f * sigmoid_f32(acc_f[ni][1] * ws1 * 0.25f);
                }
                if (gr8 < T) {
                    Post_out[static_cast<size_t>(gr8) * kHcStreams + c0] = 2.0f * sigmoid_f32(acc_f[ni][2] * ws0 * 0.25f);
                    if (c0 + 1 < n_lim) Post_out[static_cast<size_t>(gr8) * kHcStreams + c0 + 1] = 2.0f * sigmoid_f32(acc_f[ni][3] * ws1 * 0.25f);
                }
            } else {
                if (gr0 < T) {
                    Z_out[static_cast<size_t>(gr0) * kHcRank + c0] = silu_f32(acc_f[ni][0] * ws0 * 0.25f);
                    if (c0 + 1 < n_lim) Z_out[static_cast<size_t>(gr0) * kHcRank + c0 + 1] = silu_f32(acc_f[ni][1] * ws1 * 0.25f);
                }
                if (gr8 < T) {
                    Z_out[static_cast<size_t>(gr8) * kHcRank + c0] = silu_f32(acc_f[ni][2] * ws0 * 0.25f);
                    if (c0 + 1 < n_lim) Z_out[static_cast<size_t>(gr8) * kHcRank + c0 + 1] = silu_f32(acc_f[ni][3] * ws1 * 0.25f);
                }
            }
        }
    }
    pdl_trigger();
}

// 3E) Prefill (`T > 16`) Blackwell INT8-TC Fused HC Up (`320 -> 4*2560`) + Sigmoid + Weighted Mean Readout!
//     - Tile: `BM = 32, BN = 64, BK = 64` (`12.5 KB` SMEM, 4 warps = 128 threads, 0B spills!).
//     - Loops `s = 0..3` internally inside the CTA -> ZERO `[T, 10240]` HBM materialization!
//     - Grid: `(40, ceil(T / 32))`: `640` CTAs at `T=512`, `2560` CTAs at `T=2048`!
template <typename OutT>
__global__ __launch_bounds__(128, 2)
void hc_up_mix_int8_tc_prefill_kernel(
    const int8_t*        __restrict__ Z_q8,      // [T, 320]
    const float*         __restrict__ Z_g64_sc,  // [T, 5]
    const int8_t*        __restrict__ W_up_q8,   // [10240, 320]
    const float*         __restrict__ W_up_sc,   // [10240]
    const __nv_bfloat16* __restrict__ X_norm,    // [T, 4, 2560]
    OutT*                __restrict__ h_in_out,  // [T, 2560]
    int                  T
) {
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 64;
    __shared__ alignas(16) int8_t sh_A[2][BM][BK];
    __shared__ alignas(16) int8_t sh_B[2][BN][BK];
    __shared__ alignas(16) float  sh_Asc[2][BM];

    pdl_wait();
    const int d_base = static_cast<int>(blockIdx.x) * BN; // 0..2496
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int tid    = static_cast<int>(threadIdx.x); // 0..127 (4 warps: 2x2)
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp >> 1; // 0..1 (16 rows/warp = 1 x m16)
    const int wn     = warp & 1;  // 0..1 (32 cols/warp = 4 x n8)
    const int g      = lane >> 2; // 0..7
    const int t      = lane & 3;  // 0..3

    // Final output accumulator across the 4 HC streams in registers (16 floats -> 0B spills!)
    float out_acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        #pragma unroll
        for (int r = 0; r < 4; ++r) out_acc[ni][r] = 0.0f;

    auto issue_ab = [&](int stage, int kt, int s_off) {
        const int k0 = kt * BK;
        // A: 32 rows x 4 uint4 = 128 uint4 -> 1 iter/thread
        {
            const int r     = tid >> 2;
            const int c4    = tid & 3;
            const int c4_sw = c4 ^ (r & 3);
            const int gm    = m_base + r;
            cp_async_cg_16(smem_u32(&sh_A[stage][r][c4_sw * 16]),
                           Z_q8 + static_cast<size_t>(gm < T ? gm : 0) * kHcRank + k0 + c4 * 16,
                           (gm < T) ? 16 : 0);
        }
        // B: 64 rows x 4 uint4 = 256 uint4 -> 2 iters/thread
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx   = tid + it * 128;
            const int r     = idx >> 2;
            const int c4    = idx & 3;
            const int c4_sw = c4 ^ (r & 3);
            const int gn    = s_off + d_base + r;
            cp_async_cg_16(smem_u32(&sh_B[stage][r][c4_sw * 16]),
                           W_up_q8 + static_cast<size_t>(gn) * kHcRank + k0 + c4 * 16,
                           16);
        }
        cp_async_commit();
        if (tid < BM) {
            const int gm = m_base + tid;
            sh_Asc[stage][tid] = (gm < T) ? __ldg(Z_g64_sc + static_cast<size_t>(gm) * 5ULL + kt) : 0.0f;
        }
    };

    const int ar0 = wm * 16 + g;
    const int ar8 = ar0 + 8;
    const int gr0 = m_base + ar0;
    const int gr8 = m_base + ar8;

    #pragma unroll
    for (int s = 0; s < kHcStreams; ++s) {
        const int s_off = s * kHiddenSize;
        float g_acc[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r) g_acc[ni][r] = 0.0f;

        issue_ab(0, 0, s_off);
        #pragma unroll
        for (int kt = 0; kt < 5; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if (kt + 1 < 5) {
                issue_ab(nxt, kt + 1, s_off);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            int32_t acc_i[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c4_lo = ks * 2;
                const int c4_hi = ks * 2 + 1;
                uint32_t a_frag[4];
                a_frag[0] = *reinterpret_cast<const uint32_t*>(&sh_A[cur][ar0][(c4_lo ^ (ar0 & 3)) * 16 + t * 4]);
                a_frag[1] = *reinterpret_cast<const uint32_t*>(&sh_A[cur][ar8][(c4_lo ^ (ar8 & 3)) * 16 + t * 4]);
                a_frag[2] = *reinterpret_cast<const uint32_t*>(&sh_A[cur][ar0][(c4_hi ^ (ar0 & 3)) * 16 + t * 4]);
                a_frag[3] = *reinterpret_cast<const uint32_t*>(&sh_A[cur][ar8][(c4_hi ^ (ar8 & 3)) * 16 + t * 4]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int br = wn * 32 + ni * 8 + g;
                    uint32_t b_frag[2];
                    b_frag[0] = *reinterpret_cast<const uint32_t*>(&sh_B[cur][br][(c4_lo ^ (br & 3)) * 16 + t * 4]);
                    b_frag[1] = *reinterpret_cast<const uint32_t*>(&sh_B[cur][br][(c4_hi ^ (br & 3)) * 16 + t * 4]);
                    mma_s8_m16n8k32_s32(acc_i[ni], a_frag, b_frag);
                }
            }

            const float sc0 = sh_Asc[cur][ar0];
            const float sc8 = sh_Asc[cur][ar8];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                g_acc[ni][0] = fmaf(static_cast<float>(acc_i[ni][0]), sc0, g_acc[ni][0]);
                g_acc[ni][1] = fmaf(static_cast<float>(acc_i[ni][1]), sc0, g_acc[ni][1]);
                g_acc[ni][2] = fmaf(static_cast<float>(acc_i[ni][2]), sc8, g_acc[ni][2]);
                g_acc[ni][3] = fmaf(static_cast<float>(acc_i[ni][3]), sc8, g_acc[ni][3]);
            }
            __syncthreads();
        }
        cp_async_wait<0>();

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = d_base + wn * 32 + ni * 8 + t * 2;
            const float2 ws = *reinterpret_cast<const float2*>(W_up_sc + s_off + c0);
            if (gr0 < T) {
                const __nv_bfloat162 xn0 = *reinterpret_cast<const __nv_bfloat162*>(
                    X_norm + (static_cast<size_t>(gr0) * kHcStreams + s) * kHiddenSize + c0);
                const float2 xf0 = __bfloat1622float2(xn0);
                out_acc[ni][0] = fmaf(sigmoid_f32(g_acc[ni][0] * ws.x), xf0.x, out_acc[ni][0]);
                out_acc[ni][1] = fmaf(sigmoid_f32(g_acc[ni][1] * ws.y), xf0.y, out_acc[ni][1]);
            }
            if (gr8 < T) {
                const __nv_bfloat162 xn8 = *reinterpret_cast<const __nv_bfloat162*>(
                    X_norm + (static_cast<size_t>(gr8) * kHcStreams + s) * kHiddenSize + c0);
                const float2 xf8 = __bfloat1622float2(xn8);
                out_acc[ni][2] = fmaf(sigmoid_f32(g_acc[ni][2] * ws.x), xf8.x, out_acc[ni][2]);
                out_acc[ni][3] = fmaf(sigmoid_f32(g_acc[ni][3] * ws.y), xf8.y, out_acc[ni][3]);
            }
        }
    }

    pdl_trigger();
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c0 = d_base + wn * 32 + ni * 8 + t * 2;
        if (gr0 < T) {
            const float y0 = out_acc[ni][0] * 0.25f;
            const float y1 = out_acc[ni][1] * 0.25f;
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                *reinterpret_cast<__nv_bfloat162*>(h_in_out + static_cast<size_t>(gr0) * kHiddenSize + c0) =
                    __floats2bfloat162_rn(y0, y1);
            } else if constexpr (std::is_same_v<OutT, __half>) {
                *reinterpret_cast<__half2*>(h_in_out + static_cast<size_t>(gr0) * kHiddenSize + c0) =
                    __floats2half2_rn(y0, y1);
            } else {
                *reinterpret_cast<float2*>(h_in_out + static_cast<size_t>(gr0) * kHiddenSize + c0) =
                    make_float2(y0, y1);
            }
        }
        if (gr8 < T) {
            const float y2 = out_acc[ni][2] * 0.25f;
            const float y3 = out_acc[ni][3] * 0.25f;
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                *reinterpret_cast<__nv_bfloat162*>(h_in_out + static_cast<size_t>(gr8) * kHiddenSize + c0) =
                    __floats2bfloat162_rn(y2, y3);
            } else if constexpr (std::is_same_v<OutT, __half>) {
                *reinterpret_cast<__half2*>(h_in_out + static_cast<size_t>(gr8) * kHiddenSize + c0) =
                    __floats2half2_rn(y2, y3);
            } else {
                *reinterpret_cast<float2*>(h_in_out + static_cast<size_t>(gr8) * kHiddenSize + c0) =
                    make_float2(y2, y3);
            }
        }
    }
}

// 3F) Exact FP16/BF16 fallback kernels for `W_down` + `W_inj` and `W_up` (for exact A/B when `--hc-dtype fp16/bf16`).
template <typename WtT, bool HAS_INJ>
__global__ __launch_bounds__(320)
void hc_down_inj_exact_kernel(
    const __nv_bfloat16* __restrict__ X_norm,  // [T, 10240]
    const WtT*           __restrict__ W_down,  // [320, 10240]
    const WtT*           __restrict__ W_inj,   // [4, 10240]
    float*               __restrict__ Z_out,   // [T, 320]
    float*               __restrict__ Post_out,// [T, 4]
    int                  T
) {
    __shared__ float sh_red[10];
    pdl_wait();
    const int row  = static_cast<int>(blockIdx.x); // 0..319 = down, 320..323 = inj
    const int t    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x); // 0..319
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool is_inj = HAS_INJ && (row >= kHcRank);
    if (t >= T || (is_inj && (row - kHcRank) >= kHcStreams) || (!HAS_INJ && row >= kHcRank)) {
        pdl_trigger();
        return;
    }
    const int r = is_inj ? (row - kHcRank) : row;
    const WtT* wr = (is_inj ? W_inj : W_down) + static_cast<size_t>(r) * kHcFlatDim;
    const __nv_bfloat16* xr = X_norm + static_cast<size_t>(t) * kHcFlatDim;

    float acc = 0.0f;
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        const int col = tid * 32 + ch * 8;
        float xv[8], wv[8];
        load8_f32(xr + col, xv);
        load8_f32(wr + col, wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc = fmaf(xv[k], wv[k], acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) sh_red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 10) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) {
            if (is_inj) {
                Post_out[static_cast<size_t>(t) * kHcStreams + r] = 2.0f * sigmoid_f32(v * 0.25f);
            } else {
                Z_out[static_cast<size_t>(t) * kHcRank + r] = silu_f32(v * 0.25f);
            }
        }
    }
    pdl_trigger();
}

template <typename WtT, typename OutT>
__global__ __launch_bounds__(128)
void hc_up_mix_exact_kernel(
    const float*         __restrict__ Z_in,     // [T, 320]
    const WtT*           __restrict__ W_up,     // [10240, 320]
    const __nv_bfloat16* __restrict__ X_norm,   // [T, 4, 2560]
    OutT*                __restrict__ h_in_out, // [T, 2560]
    int                  T
) {
    __shared__ float sh_Z[kHcRank];
    pdl_wait();
    const int d_base = static_cast<int>(blockIdx.x) * 16;
    const int t      = static_cast<int>(blockIdx.y);
    const int tid    = static_cast<int>(threadIdx.x); // 0..127
    const int sw     = tid >> 3; // 0..15
    const int sub    = tid & 7;  // 0..7
    const int d      = d_base + sw;
    if (t >= T) {
        pdl_trigger();
        return;
    }

    for (int i = tid; i < kHcRank; i += 128) {
        sh_Z[i] = __ldg(Z_in + static_cast<size_t>(t) * kHcRank + i);
    }
    __syncthreads();
    if (d >= kHiddenSize) {
        pdl_trigger();
        return;
    }

    float out_sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < kHcStreams; ++s) {
        const WtT* wr = W_up + static_cast<size_t>(s * kHiddenSize + d) * kHcRank;
        float dot = 0.0f;
        #pragma unroll
        for (int g = 0; g < 5; ++g) {
            const int k0 = g * 64 + sub * 8;
            float wv[8];
            load8_f32(wr + k0, wv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) dot = fmaf(sh_Z[k0 + k], wv[k], dot);
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        if (sub == 0) {
            const float xn = __bfloat162float(X_norm[(static_cast<size_t>(t) * kHcStreams + s) * kHiddenSize + d]);
            out_sum = fmaf(sigmoid_f32(dot), xn, out_sum);
        }
    }
    pdl_trigger();
    if (sub == 0) {
        h_in_out[static_cast<size_t>(t) * kHiddenSize + d] = from_f32<OutT>(out_sum * 0.25f);
    }
}

// 3G) HC Writeback + Optional Fused DFlash-2 4-Stream Arithmetic Mean Tap!
//     `X[t, s, d] += post[t, s] * (y[t, d] + y_add[t, d])`
//     If `FUSE_TAP`: `tap_out[(t * tap_n_taps + tap_slot) * H + d] = bf16(0.25 * sum_{s=0..3} X[t, s, d])`!
//     Grid: `(T, 1)` or `(1, T)`, Block: `320` threads (10 warps x 8 elems/thread = 2560 exact!).
template <typename XType, typename UpdT, typename AddT, bool FUSE_TAP>
__global__ __launch_bounds__(320)
void hc_writeback_tap_kernel(
    XType*         __restrict__ X_hc4,    // [T, 4, 2560]
    const UpdT*    __restrict__ y_out,    // [T, 2560]
    const AddT*    __restrict__ y_add,    // optional [T, 2560]
    const float*   __restrict__ post_w,   // [T, 4] (= 2 * sigmoid(...))
    int            T,
    __nv_bfloat16* __restrict__ tap_out,  // optional [T, tap_n_taps, 2560] BF16
    int            tap_slot,
    int            tap_n_taps
) {
    pdl_wait();
    const int t  = static_cast<int>(blockIdx.x);
    const int d0 = static_cast<int>(threadIdx.x) * 8; // 0..2552
    if (t >= T) {
        pdl_trigger();
        return;
    }

    const float p0 = __ldg(post_w + static_cast<size_t>(t) * kHcStreams + 0);
    const float p1 = __ldg(post_w + static_cast<size_t>(t) * kHcStreams + 1);
    const float p2 = __ldg(post_w + static_cast<size_t>(t) * kHcStreams + 2);
    const float p3 = __ldg(post_w + static_cast<size_t>(t) * kHcStreams + 3);

    float yv[8];
    load8_f32(y_out + static_cast<size_t>(t) * kHiddenSize + d0, yv);
    if (y_add != nullptr) {
        float av[8];
        load8_f32(y_add + static_cast<size_t>(t) * kHiddenSize + d0, av);
        #pragma unroll
        for (int i = 0; i < 8; ++i) yv[i] += av[i];
    }

    float tap_sum[8];
    if constexpr (FUSE_TAP) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) tap_sum[i] = 0.0f;
    }

    const float pw[4] = {p0, p1, p2, p3};
    #pragma unroll
    for (int s = 0; s < kHcStreams; ++s) {
        const size_t x_off = (static_cast<size_t>(t) * kHcStreams + s) * kHiddenSize + d0;
        float xv[8];
        load8_f32(X_hc4 + x_off, xv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const XType nv = from_f32<XType>(fmaf(pw[s], yv[i], xv[i]));
            xv[i] = to_f32(nv);
            if constexpr (FUSE_TAP) tap_sum[i] += xv[i];
        }
        store8_from_f32(X_hc4 + x_off, xv);
    }

    pdl_trigger();
    if constexpr (FUSE_TAP) {
        if (tap_out != nullptr) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) tap_sum[i] *= 0.25f;
            const size_t tap_off = (static_cast<size_t>(t) * tap_n_taps + tap_slot) * kHiddenSize + d0;
            store8_from_f32(tap_out + tap_off, tap_sum);
        }
    }
}

// ============================================================================
// FAMILY 4: Flash-Next QSA (24Q/2KV HD=256, Interleaved Gate, Partial IMRoPE)
//           + Indexer (4Q/1KV HD=128 cr=4 budget=2048, Linear & Tree-DFlash2)
// ============================================================================

// 4A) Exact Per-Head Interleaved Q-Gate Split (`[T, Hq, 2, 256]`) + QK `ONE_PLUS_W` RMSNorm + Partial IMRoPE (`n_rot=64, theta=1e7`).
//     - 4 warps/CTA = 4 consecutive tokens per head `h` (`h in 0..Hq-1` for Q+Gate, `Hq..Hq+Hkv-1` for K).
//     - ZERO SMEM, ZERO `__syncthreads()`, register shuffle `__shfl_xor_sync(..., 4)` for exact half-split RoPE(64)!
template <typename InT, typename OutT, typename NormT, bool ADD_ONE>
__global__ __launch_bounds__(128, 6)
void qsa_qk_norm_rope_interleaved_kernel(
    const InT*     __restrict__ qg_in,      // [T, Hq * 2 * 256] per-head interleaved [Q_h(256), Gate_h(256)]
    const InT*     __restrict__ k_in,       // [T, Hkv * 256] (optional nullptr -> Q-only)
    const NormT*   __restrict__ q_norm_w,   // [256]
    const NormT*   __restrict__ k_norm_w,   // [256]
    const int32_t* __restrict__ pos_ids,    // [T]
    OutT*          __restrict__ q_out,      // [T, Hq, 256]
    OutT*          __restrict__ gate_out,   // optional [T, Hq, 256]
    OutT*          __restrict__ k_out,      // optional [T, Hkv, 256]
    int            T,
    int            Hq,
    int            Hkv,
    float          rope_theta,
    float          eps
) {
    pdl_wait();
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t    = static_cast<int>(blockIdx.x) * 4 + warp;
    const int h    = static_cast<int>(blockIdx.y); // 0..Hq-1 = Q, Hq..Hq+Hkv-1 = K
    if (t >= T) {
        pdl_trigger();
        return;
    }

    const bool is_q  = (h < Hq);
    if (!is_q && (k_in == nullptr || k_out == nullptr)) {
        pdl_trigger();
        return;
    }
    const int h_idx = is_q ? h : (h - Hq);
    const int d0    = lane * 8; // 0..248
    const int pos   = __ldg(pos_ids + t);

    float v[8];
    if (is_q) {
        const size_t q_src_off = (static_cast<size_t>(t) * Hq + h_idx) * (2ULL * kQsaHeadDim) + d0;
        load8_f32(qg_in + q_src_off, v);
        if (gate_out != nullptr) {
            float gv[8];
            load8_f32(qg_in + q_src_off + kQsaHeadDim, gv);
            store8_from_f32(gate_out + (static_cast<size_t>(t) * Hq + h_idx) * kQsaHeadDim + d0, gv);
        }
    } else {
        const size_t k_src_off = (static_cast<size_t>(t) * Hkv + h_idx) * kQsaHeadDim + d0;
        load8_f32(k_in + k_src_off, v);
    }

    // Warp RMSNorm over D=256
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(kQsaHeadDim)) + eps);

    float nw[8];
    load8_f32((is_q ? q_norm_w : k_norm_w) + d0, nw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g = ADD_ONE ? (1.0f + nw[i]) : nw[i];
        v[i] *= inv_rms * g;
    }

    // Partial IMRoPE (`n_rot = 64`): lanes 0..3 hold [0..31], lanes 4..7 hold [32..63].
    // Exchange partners via warp shuffle XOR by 4 (all 32 lanes participate cleanly for mask=0xffffffff).
    const bool is_lo     = (lane < 4);
    const int  pair_base = (lane & 3) * 8;
    const double pos_d   = static_cast<double>(pos);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float partner = __shfl_xor_sync(0xffffffffu, v[i], 4);
        if (lane < 8) {
            const int p = pair_base + i; // 0..31
            const double inv_freq = inv_freq_nrot64_f64(p, rope_theta);
            float sv, cv;
            rope_sincos_f32(pos_d, inv_freq, sv, cv);
            v[i] = is_lo ? fmaf(v[i], cv, -partner * sv) : fmaf(v[i], cv, partner * sv);
        }
    }

    pdl_trigger();
    if (is_q) {
        store8_from_f32(q_out + (static_cast<size_t>(t) * Hq + h_idx) * kQsaHeadDim + d0, v);
    } else {
        store8_from_f32(k_out + (static_cast<size_t>(t) * Hkv + h_idx) * kQsaHeadDim + d0, v);
    }
}

// 4B) QSA Output Sigmoid Gate Apply: `out[t, h, d] = attn_out[t, h, d] * sigmoid(gate[t, h, d])`.
//     Supports both contiguous `gate [T, Hq, 256]` (`GATE_INTERLEAVED=false`) AND direct reading from
//     interleaved `qg_in [T, Hq, 2, 256]` (`GATE_INTERLEAVED=true`, skips extra gate HBM buffer!).
template <typename InT, typename GateT, typename OutT, bool GATE_INTERLEAVED>
__global__ __launch_bounds__(256)
void qsa_apply_gate_kernel(
    const InT*   __restrict__ attn_out, // [T, Hq, 256]
    const GateT* __restrict__ gate,     // [T, Hq, 256] or [T, Hq, 2, 256]
    OutT*        __restrict__ out,      // [T, Hq, 256] (may alias attn_out)
    int          T,
    int          Hq
) {
    pdl_wait();
    const int idx8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total8 = (T * Hq * kQsaHeadDim) >> 3;
    if (idx8 >= total8) {
        pdl_trigger();
        return;
    }

    const size_t flat_off = static_cast<size_t>(idx8) * 8ULL;
    float av[8], gv[8];
    load8_f32(attn_out + flat_off, av);
    if constexpr (GATE_INTERLEAVED) {
        const size_t th = flat_off >> 8; // t * Hq + h
        const size_t d0 = flat_off & 255ULL;
        load8_f32(gate + th * (2ULL * kQsaHeadDim) + kQsaHeadDim + d0, gv);
    } else {
        load8_f32(gate + flat_off, gv);
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        av[i] *= sigmoid_f32(gv[i]);
    }

    pdl_trigger();
    store8_from_f32(out + flat_off, av);
}

// 4C) Indexer Q `ONE_PLUS_W` RMSNorm + Partial IMRoPE (`n_rot=64, theta=1e7`) + Symmetric INT8 Quant
//     + Raw Pre-Norm K Scatter (`k_raw_cache[pos, 128]`).
//     - Grid: `(T, 5)` (`h=0..3` = Q heads, `h=4` = raw K scatter), Block: `32` threads (1 warp x 4 elems/lane = 128!).
//     - ZERO SMEM, ZERO `__syncthreads()`!
template <typename InT, typename NormT, bool ADD_ONE>
__global__ __launch_bounds__(32)
void indexer_q_norm_rope_quant_kernel(
    const InT*     __restrict__ qk_raw,      // [T, 5 * 128] = [Q_0..3(512), K_raw(128)]
    const NormT*   __restrict__ q_norm_w,    // [128]
    const int32_t* __restrict__ pos_ids,     // [T]
    int32_t*       __restrict__ q_i8x4,      // [T, 4, 32] packed int8x4
    float*         __restrict__ q_sc,        // [T, 4] FP32 scale (includes 1/sqrt(128) if fold_scale=true)
    float*         __restrict__ k_raw_cache, // [max_tokens, 128] FP32 raw unnormed/unroped K
    int            T,
    float          rope_theta,
    float          eps,
    int            raw_ring_mask,
    bool           fold_inv_sqrt_d
) {
    pdl_wait();
    const int t    = static_cast<int>(blockIdx.x);
    const int h    = static_cast<int>(blockIdx.y); // 0..3 = Q, 4 = K
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    if (t >= T) {
        pdl_trigger();
        return;
    }

    const int d0  = lane * 4;
    const int pos = __ldg(pos_ids + t);
    const InT* src = qk_raw + static_cast<size_t>(t) * (5ULL * kIdxHeadDim) + h * kIdxHeadDim + d0;

    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = to_f32(src[i]);

    if (h == kIdxQHeads) {
        pdl_trigger();
        *reinterpret_cast<float4*>(k_raw_cache + static_cast<size_t>(pos & raw_ring_mask) * kIdxHeadDim + d0) =
            make_float4(v[0], v[1], v[2], v[3]);
        return;
    }

    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(kIdxHeadDim)) + eps);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float w = to_f32(q_norm_w[d0 + i]);
        const float g = ADD_ONE ? (1.0f + w) : w;
        v[i] *= inv_rms * g;
    }

    // Partial IMRoPE (`n_rot = 64`): lanes 0..7 hold [0..31], lanes 8..15 hold [32..63] -> shuffle XOR 8!
    const bool is_lo     = (lane < 8);
    const int  pair_base = (lane & 7) * 4;
    const double pos_d   = static_cast<double>(pos);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float partner = __shfl_xor_sync(0xffffffffu, v[i], 8);
        if (lane < 16) {
            const int p = pair_base + i;
            const double inv_freq = inv_freq_nrot64_f64(p, rope_theta);
            float sv, cv;
            rope_sincos_f32(pos_d, inv_freq, sv, cv);
            v[i] = is_lo ? fmaf(v[i], cv, -partner * sv) : fmaf(v[i], cv, partner * sv);
        }
    }

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
    const float inv_sc = 1.0f / sc;

    const int32_t packed = pack_i8x4(
        f32_to_i8_sat(v[0] * inv_sc), f32_to_i8_sat(v[1] * inv_sc),
        f32_to_i8_sat(v[2] * inv_sc), f32_to_i8_sat(v[3] * inv_sc));

    pdl_trigger();
    if (lane == 0) {
        constexpr float kInvSqrt128 = 0.08838834764831845f;
        q_sc[static_cast<size_t>(t) * kIdxQHeads + h] = fold_inv_sqrt_d ? (sc * kInvSqrt128) : sc;
    }
    q_i8x4[(static_cast<size_t>(t) * kIdxQHeads + h) * 32ULL + lane] = packed;
}

// 4D) Indexer 4-Token Block Mean-Pool + `k_layernorm` (`ONE_PLUS_W` RMSNorm) + Partial IMRoPE(64) at `4*b`
//     + Symmetric INT8 Pack (`k_blk_i8x4 [nb, 32]` + `k_blk_sc [nb]`).
//     - 4 warps/CTA = 4 blocks/CTA (ZERO SMEM, ZERO `__syncthreads()`, CUDA-Graph safe!).
template <typename NormT, bool ADD_ONE>
__global__ __launch_bounds__(128)
void indexer_pool_k_blocks_kernel(
    const float* __restrict__ k_raw_cache, // [max_tokens, 128]
    const NormT* __restrict__ k_norm_w,    // [128]
    int32_t*     __restrict__ k_blk_i8x4,  // [max_blocks, 32]
    float*       __restrict__ k_blk_sc,    // [max_blocks]
    int          blk_start,
    int          blk_count,
    float        rope_theta,
    float        eps,
    int          raw_ring_mask
) {
    pdl_wait();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int bi   = static_cast<int>(blockIdx.x) * 4 + warp;
    if (bi >= blk_count) {
        pdl_trigger();
        return;
    }

    const int blk = blk_start + bi;
    const int p0  = blk * kIdxCompressRatio;
    const int d0  = lane * 4;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < kIdxCompressRatio; ++i) {
        const float4 r = *reinterpret_cast<const float4*>(
            k_raw_cache + static_cast<size_t>((p0 + i) & raw_ring_mask) * kIdxHeadDim + d0);
        v[0] += r.x; v[1] += r.y; v[2] += r.z; v[3] += r.w;
    }
    v[0] *= 0.25f; v[1] *= 0.25f; v[2] *= 0.25f; v[3] *= 0.25f;

    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(kIdxHeadDim)) + eps);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float w = to_f32(k_norm_w[d0 + i]);
        const float g = ADD_ONE ? (1.0f + w) : w;
        v[i] *= inv_rms * g;
    }

    const bool is_lo     = (lane < 8);
    const int  pair_base = (lane & 7) * 4;
    const double pos_d   = static_cast<double>(p0);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float partner = __shfl_xor_sync(0xffffffffu, v[i], 8);
        if (lane < 16) {
            const int p = pair_base + i;
            const double inv_freq = inv_freq_nrot64_f64(p, rope_theta);
            float sv, cv;
            rope_sincos_f32(pos_d, inv_freq, sv, cv);
            v[i] = is_lo ? fmaf(v[i], cv, -partner * sv) : fmaf(v[i], cv, partner * sv);
        }
    }

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
    const float inv_sc = 1.0f / sc;

    const int32_t packed = pack_i8x4(
        f32_to_i8_sat(v[0] * inv_sc), f32_to_i8_sat(v[1] * inv_sc),
        f32_to_i8_sat(v[2] * inv_sc), f32_to_i8_sat(v[3] * inv_sc));

    pdl_trigger();
    if (lane == 0) k_blk_sc[blk] = sc;
    k_blk_i8x4[static_cast<size_t>(blk) * 32ULL + lane] = packed;
}

// Causal / Tree-DFlash2 block visibility helper:
//   - Linear mode (`ancestor_mask == nullptr`): visible iff `b < ((pos + 1) >> 2)` (complete block <= pos).
//   - Tree-DFlash2 mode (`ancestor_mask != nullptr`):
//     * Prefix blocks (`b < (past_len >> 2)`): always visible to every tree node `t`.
//     * Speculative blocks (`4*b >= past_len`): visible iff every token `p in [4*b..4*b+3]` satisfies
//       `(p < past_len)` OR `(p - past_len < 64 && ((mask >> (p - past_len)) & 1ULL))`.
__device__ __forceinline__ bool indexer_block_visible(
    int b, int pos, int past_len, const uint64_t* ancestor_mask, int t
) {
    if (ancestor_mask == nullptr) {
        return b < ((pos + 1) >> 2);
    }
    const int p0 = b * 4;
    if (p0 + 3 < past_len) return true;
    if (p0 > pos) return false;
    const uint64_t mask = __ldg(ancestor_mask + t);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = p0 + j;
        if (p >= past_len) {
            const int rel = p - past_len;
            if (rel >= 64 || ((mask >> rel) & 1ULL) == 0ULL) return false;
        }
    }
    return true;
}

// 4E) Indexer Block Scorer (`score[t, b] = sum_{h=0..3} relu(q[t, h] . k_blk[b]) * (1/sqrt(128))`):
//     - Decode (`T <= 16`): 4 lanes/K-block (8 K-blocks/warp) with `LDG.256` (`L2::evict_first`) + `__dp4a`!
//       Supports arbitrary `nb` up to `65,536` (256K ctx), linear causality AND Tree-DFlash2 `ancestor_mask`!
//     - Prefill (`T > 16`): Blackwell INT8-TC (`mma.s8.m16n8k32`, `BM=16` tokens = `64` Q-head rows, `BN=64` blocks,
//       `BK=128`, 16 KB SMEM, 0 spills!).
template <int NT>
__global__ __launch_bounds__(256, 4)
void indexer_score_dec_kernel(
    const int32_t*  __restrict__ q_i8x4,        // [T, 4, 32]
    const float*    __restrict__ q_sc,          // [T, 4] (already includes 1/sqrt(128) if folded, else multiply)
    const int32_t*  __restrict__ k_blk_i8x4,    // [nb, 32]
    const float*    __restrict__ k_blk_sc,      // [nb]
    const int32_t*  __restrict__ pos_ids,       // [T] (optional nullptr -> all blocks visible)
    const uint64_t* __restrict__ ancestor_mask, // optional [T] Tree-DFlash2 bitmask
    float*          __restrict__ scores_out,    // [T, nb] FP32
    int             T,
    int             nb,
    int             past_len,
    float           extra_scale                 // 1.0f if 1/sqrt(128) already in q_sc, else 1/sqrt(128)
) {
    // Load Q[0..T-1, 0..3, 0..31] + Q_sc[0..T-1, 0..3] into SMEM ONCE per CTA (<= 8.5 KB at NT=16!).
    __shared__ alignas(16) int32_t sh_Q[NT][kIdxQHeads][32];
    __shared__ alignas(16) float   sh_Qsc[NT][kIdxQHeads];
    __shared__ int32_t             sh_pos[NT];

    pdl_wait();
    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2; // 0..7 (8 K-blocks/warp)
    const int sub  = lane & 3;  // 0..3 (8 int32 = 32 B/lane)

    const int total_q = T * kIdxQHeads * 32;
    for (int i = tid; i < total_q; i += 256) {
        const int th = i >> 5;
        const int k  = i & 31;
        const int t  = th >> 2;
        const int h  = th & 3;
        sh_Q[t][h][k] = __ldg(q_i8x4 + i);
    }
    if (tid < T * kIdxQHeads) {
        sh_Qsc[tid >> 2][tid & 3] = __ldg(q_sc + tid) * extra_scale;
    }
    if (tid < T) {
        sh_pos[tid] = (pos_ids != nullptr) ? __ldg(pos_ids + tid) : (nb * 4);
    }
    __syncthreads();

    const int b0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 8;
    const int b  = b0 + grp;
    if (b0 >= nb) {
        pdl_trigger();
        return;
    }

    int32_t kv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float ks = 0.0f;
    if (b < nb) {
        ldg256_evict_i32x8(k_blk_i8x4 + static_cast<size_t>(b) * 32ULL + sub * 8, kv);
        if (sub == 0) ks = __ldg(k_blk_sc + b);
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < T) {
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            if (b < nb) {
                const int k_off = sub * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    d0 = __dp4a(sh_Q[t][0][k_off + i], kv[i], d0);
                    d1 = __dp4a(sh_Q[t][1][k_off + i], kv[i], d1);
                    d2 = __dp4a(sh_Q[t][2][k_off + i], kv[i], d2);
                    d3 = __dp4a(sh_Q[t][3][k_off + i], kv[i], d3);
                }
            }
            #pragma unroll
            for (int o = 2; o > 0; o >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, o);
                d1 += __shfl_xor_sync(0xffffffffu, d1, o);
                d2 += __shfl_xor_sync(0xffffffffu, d2, o);
                d3 += __shfl_xor_sync(0xffffffffu, d3, o);
            }
            if (sub == 0 && b < nb) {
                float s = neg_inf_f32();
                if (pos_ids == nullptr || indexer_block_visible(b, sh_pos[t], past_len, ancestor_mask, t)) {
                    const float h0 = static_cast<float>(d0 > 0 ? d0 : 0) * sh_Qsc[t][0];
                    const float h1 = static_cast<float>(d1 > 0 ? d1 : 0) * sh_Qsc[t][1];
                    const float h2 = static_cast<float>(d2 > 0 ? d2 : 0) * sh_Qsc[t][2];
                    const float h3 = static_cast<float>(d3 > 0 ? d3 : 0) * sh_Qsc[t][3];
                    s = ((h0 + h1) + (h2 + h3)) * ks;
                }
                scores_out[static_cast<size_t>(t) * nb + b] = s;
            }
        }
    }
    pdl_trigger();
}

// Prefill Blackwell INT8-TC (`mma.s8.m16n8k32`) Indexer Block Scorer (`T > 16`, linear causal).
//   - Tile: `BM_TOK = 16` tokens (= `64` Q-head rows = `4` m16 tiles!), `BN = 64` blocks (`8` n8 tiles), `BK = 128` (`4` k32 steps).
//   - SMEM: `sh_Q[64][128]` (8 KB) + `sh_K[64][128]` (8 KB) + scales (~1 KB) = **`17 KB`** (`<< 48 KB` cap, 0 spills!).
//   - Notice the clever head grouping: 16 rows in `m16n8k32` hold `4` tokens x `4` heads!
//     In `m16n8k32`, lane `g = lane >> 2` (`0..7`):
//       - `r0 = g` covers tokens `0..1` (`g/4` = token, `g%4` = head)!
//       - `r8 = g + 8` covers tokens `2..3` (`(g+8)/4` = token, `g%4` = head)!
//     So `shfl_xor_sync(..., 4)` and `shfl_xor_sync(..., 8)` reduce the 4 heads of the same token in 2 register shuffles!!
__global__ __launch_bounds__(128, 3)
void indexer_score_tc_prefill_kernel(
    const int32_t* __restrict__ q_i8x4,     // [T, 4, 32]
    const float*   __restrict__ q_sc,       // [T, 4]
    const int32_t* __restrict__ k_blk_i8x4, // [nb, 32]
    const float*   __restrict__ k_blk_sc,   // [nb]
    const int32_t* __restrict__ pos_ids,    // [T] (optional nullptr -> all visible)
    float*         __restrict__ scores_out, // [T, nb]
    int            T,
    int            nb,
    float          extra_scale
) {
    constexpr int BM_TOK = 16;
    constexpr int Q_ROWS = BM_TOK * 4; // 64
    constexpr int BN     = 64;
    __shared__ alignas(16) int8_t  sh_Q[Q_ROWS][128];
    __shared__ alignas(16) int8_t  sh_K[BN][128];
    __shared__ alignas(16) float   sh_Qsc[Q_ROWS];
    __shared__ alignas(16) float   sh_Ksc[BN];
    __shared__ int32_t             sh_pos[BM_TOK];

    pdl_wait();
    const int b_base = static_cast<int>(blockIdx.x) * BN;
    const int t_base = static_cast<int>(blockIdx.y) * BM_TOK;
    const int tid    = static_cast<int>(threadIdx.x); // 0..127 (4 warps: 2x2 -> 2 M-warps x 2 N-warps)
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp >> 1; // 0..1 (32 Q-rows = 8 tokens = 2 x m16)
    const int wn     = warp & 1;  // 0..1 (32 K-blocks = 4 x n8)
    const int g      = lane >> 2; // 0..7
    const int tt     = lane & 3;  // 0..3

    // Load Q[64][128] and K[64][128] with 16B swizzle (`c4 ^ (r & 7)`). 64*8 = 512 uint4 -> 4 iters/thread.
    const int q_valid = (T - t_base) * 4;
    const int k_valid = nb - b_base;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx   = tid + it * 128;
        const int r     = idx >> 3; // 0..63
        const int c4    = idx & 7;  // 0..7
        const int c4_sw = c4 ^ (r & 7);
        const int qr    = t_base * 4 + r;
        const int kr    = b_base + r;
        cp_async_cg_16(smem_u32(&sh_Q[r][c4_sw * 16]),
                       reinterpret_cast<const int8_t*>(q_i8x4) + static_cast<size_t>(r < q_valid ? qr : 0) * 128ULL + c4 * 16,
                       (r < q_valid) ? 16 : 0);
        cp_async_cg_16(smem_u32(&sh_K[r][c4_sw * 16]),
                       reinterpret_cast<const int8_t*>(k_blk_i8x4) + static_cast<size_t>(r < k_valid ? kr : 0) * 128ULL + c4 * 16,
                       (r < k_valid) ? 16 : 0);
    }
    cp_async_commit();

    if (tid < Q_ROWS) {
        sh_Qsc[tid] = (tid < q_valid) ? (__ldg(q_sc + t_base * 4 + tid) * extra_scale) : 0.0f;
    }
    if (tid < BN) {
        sh_Ksc[tid] = (tid < k_valid) ? __ldg(k_blk_sc + b_base + tid) : 0.0f;
    }
    if (tid < BM_TOK) {
        sh_pos[tid] = (t_base + tid < T && pos_ids != nullptr) ? __ldg(pos_ids + t_base + tid) : (nb * 4);
    }
    cp_async_wait<0>();
    __syncthreads();

    int32_t acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0;

    // 4 k32 steps cover full D=128!
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int c4_lo = ks * 2;
        const int c4_hi = ks * 2 + 1;
        uint32_t a_frag[2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int ar0 = wm * 32 + mi * 16 + g;
            const int ar8 = ar0 + 8;
            a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&sh_Q[ar0][(c4_lo ^ (ar0 & 7)) * 16 + tt * 4]);
            a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&sh_Q[ar8][(c4_lo ^ (ar8 & 7)) * 16 + tt * 4]);
            a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&sh_Q[ar0][(c4_hi ^ (ar0 & 7)) * 16 + tt * 4]);
            a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&sh_Q[ar8][(c4_hi ^ (ar8 & 7)) * 16 + tt * 4]);
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int br = wn * 32 + ni * 8 + g;
            uint32_t b_frag[2];
            b_frag[0] = *reinterpret_cast<const uint32_t*>(&sh_K[br][(c4_lo ^ (br & 7)) * 16 + tt * 4]);
            b_frag[1] = *reinterpret_cast<const uint32_t*>(&sh_K[br][(c4_hi ^ (br & 7)) * 16 + tt * 4]);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                mma_s8_m16n8k32_s32(acc[mi][ni], a_frag[mi], b_frag);
            }
        }
    }

    // Reduce ReLU(dot) * Q_sc across the 4 heads of each token via warp shuffles!
    // In each m16 tile:
    //   `g in 0..3` -> token `tok0` heads `0..3` (lanes `g*4 + tt`, i.e., `lane = 0..15`!)
    //   `g in 4..7` -> token `tok1` heads `0..3` (lanes `g*4 + tt`, i.e., `lane = 16..31`!)
    //   And `r8 = g + 8`: `g in 0..3` -> `tok2` heads `0..3`, `g in 4..7` -> `tok3` heads `0..3`!
    // So XOR by 4 and XOR by 8 sum the exact 4 heads for every `(tok, col)` pair!
    pdl_trigger();
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int qr0 = wm * 32 + mi * 16 + g;
        const int qr8 = qr0 + 8;
        const float qsc0 = sh_Qsc[qr0];
        const float qsc8 = sh_Qsc[qr8];
        const int tok0_local = qr0 >> 2;
        const int tok8_local = qr8 >> 2;
        const int gtok0 = t_base + tok0_local;
        const int gtok8 = t_base + tok8_local;
        const int vis0  = (pos_ids != nullptr) ? ((sh_pos[tok0_local] + 1) >> 2) : nb;
        const int vis8  = (pos_ids != nullptr) ? ((sh_pos[tok8_local] + 1) >> 2) : nb;
        const bool is_head0 = ((g & 3) == 0);

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int b0 = b_base + wn * 32 + ni * 8 + tt * 2;
            const int b1 = b0 + 1;
            const float ks0 = sh_Ksc[wn * 32 + ni * 8 + tt * 2];
            const float ks1 = sh_Ksc[wn * 32 + ni * 8 + tt * 2 + 1];

            float v00 = static_cast<float>(acc[mi][ni][0] > 0 ? acc[mi][ni][0] : 0) * qsc0;
            float v01 = static_cast<float>(acc[mi][ni][1] > 0 ? acc[mi][ni][1] : 0) * qsc0;
            float v80 = static_cast<float>(acc[mi][ni][2] > 0 ? acc[mi][ni][2] : 0) * qsc8;
            float v81 = static_cast<float>(acc[mi][ni][3] > 0 ? acc[mi][ni][3] : 0) * qsc8;

            v00 += __shfl_xor_sync(0xffffffffu, v00, 4);
            v00 += __shfl_xor_sync(0xffffffffu, v00, 8);
            v01 += __shfl_xor_sync(0xffffffffu, v01, 4);
            v01 += __shfl_xor_sync(0xffffffffu, v01, 8);
            v80 += __shfl_xor_sync(0xffffffffu, v80, 4);
            v80 += __shfl_xor_sync(0xffffffffu, v80, 8);
            v81 += __shfl_xor_sync(0xffffffffu, v81, 4);
            v81 += __shfl_xor_sync(0xffffffffu, v81, 8);

            if (is_head0) {
                const float ninf = neg_inf_f32();
                if (gtok0 < T) {
                    if (b0 < nb) scores_out[static_cast<size_t>(gtok0) * nb + b0] = (b0 < vis0) ? (v00 * ks0) : ninf;
                    if (b1 < nb) scores_out[static_cast<size_t>(gtok0) * nb + b1] = (b1 < vis0) ? (v01 * ks1) : ninf;
                }
                if (gtok8 < T) {
                    if (b0 < nb) scores_out[static_cast<size_t>(gtok8) * nb + b0] = (b0 < vis8) ? (v80 * ks0) : ninf;
                    if (b1 < nb) scores_out[static_cast<size_t>(gtok8) * nb + b1] = (b1 < vis8) ? (v81 * ks1) : ninf;
                }
            }
        }
    }
}

// 4F) Deterministic 4-Pass Radix Top-K Block Selector (`K_blk = 512` for `budget = 2048`, `cr = 4`).
//     - 1 CTA (256 threads) per token `t`, `<= 4 KB` SMEM, ZERO atomics across CTAs, 100% deterministic
//       lowest-index tie-breaking (`diff_bits == 0` across CUDA Graph replays!).
//     - Fast dense bypass when `nb_vis <= topk_blocks` (emits `[0, 1, ..., nb_vis-1]` + `-1` padding).
__device__ __forceinline__ uint32_t float_to_order_u32(float x) {
    if (isnan(x)) return 0u;
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

__global__ __launch_bounds__(256)
void indexer_topk_select_kernel(
    const float*   __restrict__ scores,      // [T, nb] FP32 (-inf for masked blocks)
    int32_t*       __restrict__ topk_idx,    // [T, topk_blocks] selected block ids (-1 if fewer visible)
    int32_t*       __restrict__ topk_count,  // optional [T] actual valid selected count <= topk_blocks
    int            T,
    int            nb,
    int            topk_blocks
) {
    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_k_rem;
    __shared__ uint32_t sh_write_pos;
    __shared__ uint32_t sh_valid_cnt;

    pdl_wait();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T) {
        pdl_trigger();
        return;
    }

    const float*   s_row = scores + static_cast<size_t>(t) * nb;
    int32_t*       o_row = topk_idx + static_cast<size_t>(t) * topk_blocks;

    // Count finite visible blocks
    uint32_t my_valid = 0u;
    for (int b = tid; b < nb; b += 256) {
        const float sv = s_row[b];
        if (!isinf(sv) && !isnan(sv)) ++my_valid;
    }
    sh_hist[tid] = my_valid;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sh_hist[tid] += sh_hist[tid + off];
        __syncthreads();
    }
    if (tid == 0) {
        sh_valid_cnt = sh_hist[0];
        if (topk_count != nullptr) {
            const uint32_t out_c = (sh_valid_cnt < static_cast<uint32_t>(topk_blocks))
                                       ? sh_valid_cnt
                                       : static_cast<uint32_t>(topk_blocks);
            topk_count[t] = static_cast<int32_t>(out_c);
        }
        sh_write_pos = 0u;
    }
    __syncthreads();

    const uint32_t valid_cnt = sh_valid_cnt;
    // Fast dense bypass: all valid blocks fit inside budget!
    if (valid_cnt <= static_cast<uint32_t>(topk_blocks)) {
        // Deterministic scan in ascending block order via 256-thread chunk prefix sums
        for (int base = 0; base < nb; base += 256) {
            const int b = base + tid;
            uint32_t flag = 0u;
            if (b < nb) {
                const float sv = s_row[b];
                flag = (!isinf(sv) && !isnan(sv)) ? 1u : 0u;
            }
            sh_hist[tid] = flag;
            __syncthreads();
            // Inclusive scan in SMEM
            for (int off = 1; off < 256; off <<= 1) {
                const uint32_t add_v = (tid >= off) ? sh_hist[tid - off] : 0u;
                __syncthreads();
                sh_hist[tid] += add_v;
                __syncthreads();
            }
            const uint32_t base_pos = sh_write_pos;
            if (flag) {
                o_row[base_pos + sh_hist[tid] - 1u] = b;
            }
            __syncthreads();
            if (tid == 0) sh_write_pos = base_pos + sh_hist[255];
            __syncthreads();
        }
        for (int i = static_cast<int>(valid_cnt) + tid; i < topk_blocks; i += 256) {
            o_row[i] = -1;
        }
        pdl_trigger();
        return;
    }

    // 4-pass MSB-first 8-bit radix histogram to find exact K-th largest ordered uint32 key
    if (tid == 0) {
        sh_prefix = 0u;
        sh_k_rem  = static_cast<uint32_t>(topk_blocks);
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
        const uint32_t pref = sh_prefix;

        sh_hist[tid] = 0u;
        __syncthreads();

        for (int b = tid; b < nb; b += 256) {
            const float sv = s_row[b];
            if (!isinf(sv) && !isnan(sv)) {
                const uint32_t key = float_to_order_u32(sv);
                if ((key & mask) == pref) {
                    const uint32_t bucket = (key >> shift) & 0xFFu;
                    atomicAdd(&sh_hist[bucket], 1u);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            uint32_t target_b = 0u;
            for (int bk = 255; bk >= 0; --bk) {
                const uint32_t c = sh_hist[bk];
                if (acc + c >= sh_k_rem) {
                    target_b = static_cast<uint32_t>(bk);
                    break;
                }
                acc += c;
            }
            sh_prefix = pref | (target_b << shift);
            sh_k_rem -= acc;
        }
        __syncthreads();
    }

    const uint32_t thresh = sh_prefix;

    // Pass 1: emit strictly greater (`key > thresh`) in ascending block order
    if (tid == 0) {
        sh_write_pos = 0u;
    }
    __syncthreads();

    for (int base = 0; base < nb; base += 256) {
        const int b = base + tid;
        uint32_t flag = 0u;
        if (b < nb) {
            const float sv = s_row[b];
            if (!isinf(sv) && !isnan(sv) && float_to_order_u32(sv) > thresh) flag = 1u;
        }
        sh_hist[tid] = flag;
        __syncthreads();
        for (int off = 1; off < 256; off <<= 1) {
            const uint32_t add_v = (tid >= off) ? sh_hist[tid - off] : 0u;
            __syncthreads();
            sh_hist[tid] += add_v;
            __syncthreads();
        }
        const uint32_t base_pos = sh_write_pos;
        if (flag) {
            const uint32_t wp = base_pos + sh_hist[tid] - 1u;
            if (wp < static_cast<uint32_t>(topk_blocks)) o_row[wp] = b;
        }
        __syncthreads();
        if (tid == 0) sh_write_pos = base_pos + sh_hist[255];
        __syncthreads();
    }

    // Pass 2: fill remaining slots with ties (`key == thresh`) in deterministic lowest-block-index order!
    if (sh_write_pos < static_cast<uint32_t>(topk_blocks)) {
        for (int base = 0; base < nb; base += 256) {
            if (sh_write_pos >= static_cast<uint32_t>(topk_blocks)) break;
            const int b = base + tid;
            uint32_t flag = 0u;
            if (b < nb) {
                const float sv = s_row[b];
                if (!isinf(sv) && !isnan(sv) && float_to_order_u32(sv) == thresh) flag = 1u;
            }
            sh_hist[tid] = flag;
            __syncthreads();
            for (int off = 1; off < 256; off <<= 1) {
                const uint32_t add_v = (tid >= off) ? sh_hist[tid - off] : 0u;
                __syncthreads();
                sh_hist[tid] += add_v;
                __syncthreads();
            }
            const uint32_t base_pos = sh_write_pos;
            if (flag) {
                const uint32_t wp = base_pos + sh_hist[tid] - 1u;
                if (wp < static_cast<uint32_t>(topk_blocks)) o_row[wp] = b;
            }
            __syncthreads();
            if (tid == 0) sh_write_pos = base_pos + sh_hist[255];
            __syncthreads();
        }
    }
    pdl_trigger();
}

} // namespace detail

// ============================================================================
// PUBLIC API — Family 1: EXL3 K=4 Trellis `embed_tokens` + 256-pt WHT
// ============================================================================

template <typename OutT = __nv_bfloat16>
inline cudaError_t flash_next_embed_exl3_k4(
    const int32_t*  token_ids,   // [T]
    const uint16_t* trellis,     // [vocab_size, (H/256)*65] packed K=4 rings (I16/U16)
    const __half*   signs,       // [H/256, 256] FP16 post-WHT sign vector (may be nullptr)
    OutT*           out,         // [T, 4, H] if expand_hc4 else [T, H]
    int             T,
    int             vocab_size,
    int             H            = kHiddenSize,
    bool            expand_hc4   = true,
    cudaStream_t    stream       = nullptr
) {
    if (T <= 0) return cudaSuccess;
    if (H <= 0 || (H & 255) != 0 || vocab_size <= 0) return cudaErrorInvalidValue;
    const int total_rings = T * (H >> 8);
    if (T <= 16) {
        constexpr int W = 1;
        const dim3 grid(static_cast<unsigned int>(total_rings));
        const dim3 block(W * 32);
        return expand_hc4
            ? detail::launch_pdl(grid, block, 0, stream, detail::embed_exl3_k4_kernel<OutT, true, W>,
                                 token_ids, trellis, signs, out, T, H, vocab_size)
            : detail::launch_pdl(grid, block, 0, stream, detail::embed_exl3_k4_kernel<OutT, false, W>,
                                 token_ids, trellis, signs, out, T, H, vocab_size);
    }
    constexpr int W = 4;
    const dim3 grid(static_cast<unsigned int>((total_rings + W - 1) / W));
    const dim3 block(W * 32);
    return expand_hc4
        ? detail::launch_pdl(grid, block, 0, stream, detail::embed_exl3_k4_kernel<OutT, true, W>,
                             token_ids, trellis, signs, out, T, H, vocab_size)
        : detail::launch_pdl(grid, block, 0, stream, detail::embed_exl3_k4_kernel<OutT, false, W>,
                             token_ids, trellis, signs, out, T, H, vocab_size);
}

template <typename OutT = __nv_bfloat16>
inline cudaError_t flash_next_embed_exl3_k4(
    const int32_t* token_ids,
    const int16_t* trellis,
    const __half*  signs,
    OutT*          out,
    int            T,
    int            vocab_size,
    int            H          = kHiddenSize,
    bool           expand_hc4 = true,
    cudaStream_t   stream     = nullptr
) {
    return flash_next_embed_exl3_k4<OutT>(
        token_ids, reinterpret_cast<const uint16_t*>(trellis), signs, out, T, vocab_size, H, expand_hc4, stream);
}

// ============================================================================
// PUBLIC API — Family 2: `ng3` PLE K=3 Trellis Decode + Layer-1 PLE Injection
// ============================================================================

template <typename OutT = __half>
inline cudaError_t flash_next_ple_ng3_dequant(
    const uint16_t* packed_rows, // [T, 16, 31] (or [U, 31] when inverse_idx != nullptr)
    const __half*   head_bias,   // [16, 160] FP16 (may be nullptr)
    OutT*           emb_out,     // [T, 2560]
    int             T,
    const int32_t*  inverse_idx  = nullptr,
    cudaStream_t    stream       = nullptr
) {
    if (T <= 0) return cudaSuccess;
    const int total_rings = T * kPleHeads;
    if (T <= 16) {
        constexpr int W = 1;
        return detail::launch_pdl(dim3(static_cast<unsigned int>(total_rings)), dim3(W * 32), 0, stream,
                                  detail::ple_ng3_dequant_kernel<OutT, W>,
                                  packed_rows, inverse_idx, head_bias, emb_out, T);
    }
    constexpr int W = 4;
    return detail::launch_pdl(dim3(static_cast<unsigned int>((total_rings + W - 1) / W)), dim3(W * 32), 0, stream,
                              detail::ple_ng3_dequant_kernel<OutT, W>,
                              packed_rows, inverse_idx, head_bias, emb_out, T);
}

template <typename OutT = __half>
inline cudaError_t flash_next_ple_ng3_dequant(
    const int16_t* packed_rows,
    const __half*  head_bias,
    OutT*          emb_out,
    int            T,
    const int32_t* inverse_idx = nullptr,
    cudaStream_t   stream      = nullptr
) {
    return flash_next_ple_ng3_dequant<OutT>(
        reinterpret_cast<const uint16_t*>(packed_rows), head_bias, emb_out, T, inverse_idx, stream);
}

inline cudaError_t flash_next_ple_fp16_proj(
    const __half* X, // [T, 2560]
    const __half* W, // [N, 2560]
    __half*       Y, // [T, N]
    int           T,
    int           N,
    cudaStream_t  stream = nullptr
) {
    if (T <= 0 || N <= 0) return cudaSuccess;
    if (T == 1) {
        return detail::launch_pdl(dim3(static_cast<unsigned int>((N + 1) / 2)), dim3(320), 0, stream,
                                  detail::ple_fp16_proj_dec_kernel<1>, X, W, Y, T, N);
    }
    if (T <= 4) {
        return detail::launch_pdl(dim3(static_cast<unsigned int>((N + 1) / 2)), dim3(320), 0, stream,
                                  detail::ple_fp16_proj_dec_kernel<4>, X, W, Y, T, N);
    }
    if (T <= 8) {
        return detail::launch_pdl(dim3(static_cast<unsigned int>((N + 1) / 2)), dim3(320), 0, stream,
                                  detail::ple_fp16_proj_dec_kernel<8>, X, W, Y, T, N);
    }
    if (T <= 16) {
        return detail::launch_pdl(dim3(static_cast<unsigned int>((N + 1) / 2)), dim3(320), 0, stream,
                                  detail::ple_fp16_proj_dec_kernel<16>, X, W, Y, T, N);
    }
    const dim3 grid(static_cast<unsigned int>((N + 63) / 64), static_cast<unsigned int>((T + 63) / 64));
    return detail::launch_pdl(grid, dim3(128), 0, stream,
                              detail::ple_fp16_proj_tc_prefill_kernel, X, W, Y, T, N, kHiddenSize);
}

// Complete Layer-1 (`ple_layer_idx = 1`) `ng3` PLE Decode + Projections + Gated Signed-Sqrt
// + `dilation=3, k=4` Causal Depthwise Conv1d + SiLU + In-Place `X_hc4` Injection!
template <typename XType = __nv_bfloat16, typename NormT = __nv_bfloat16, bool ADD_ONE = true>
inline cudaError_t flash_next_ple_ng3_decode_conv(
    const uint16_t* packed_rows,     // [T, 16, 31] fetched `62 B/row` K=3 trellis rows
    const __half*   head_bias,       // [16, 160] FP16
    const __half*   W_key,           // [10240, 2560] FP16
    const __half*   W_val,           // [2560, 2560] FP16
    const NormT*    norm_key_w,      // [10240] (1+w if ADD_ONE)
    const NormT*    norm_query_w,    // [10240] (1+w if ADD_ONE)
    const NormT*    norm_conv_w,     // [10240] (1+w if ADD_ONE)
    const __half*   conv_w,          // [10240, 4] FP16
    __half*         conv_state,      // [10240, 9] FP16 rolling state
    XType*          X_hc4,           // [T, 4, 2560] updated in-place
    void*           workspace,       // >= ple_workspace_bytes(T)
    int             T,
    float           eps              = 1e-6f,
    bool            write_state      = true,
    __half*         conv_state_snap  = nullptr, // optional [10240, 9] O(1) rollback snapshot
    const int32_t*  parent_idx       = nullptr, // optional [T] Tree-DFlash2 parent indices (<0 => root)
    const int32_t*  inverse_idx      = nullptr, // optional [T * 16] dedup indirection
    cudaStream_t    stream           = nullptr
) {
    if (T <= 0) return cudaSuccess;
    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    const size_t emb_b  = align_up_256(static_cast<size_t>(T) * kHiddenSize * sizeof(__half));
    const size_t key_b  = align_up_256(static_cast<size_t>(T) * kHcFlatDim  * sizeof(__half));
    const size_t val_b  = align_up_256(static_cast<size_t>(T) * kHiddenSize * sizeof(__half));
    const size_t gate_b = align_up_256(static_cast<size_t>(T) * kHcFlatDim  * sizeof(float));

    __half* emb_buf    = reinterpret_cast<__half*>(ws);
    __half* key_buf    = reinterpret_cast<__half*>(ws + emb_b);
    __half* val_buf    = reinterpret_cast<__half*>(ws + emb_b + key_b);
    float*  gated_buf  = reinterpret_cast<float*>(ws + emb_b + key_b + val_b);
    __half* normed_buf = reinterpret_cast<__half*>(ws + emb_b + key_b + val_b + gate_b);

    cudaError_t err = flash_next_ple_ng3_dequant<__half>(packed_rows, head_bias, emb_buf, T, inverse_idx, stream);
    if (err != cudaSuccess) return err;

    err = flash_next_ple_fp16_proj(emb_buf, W_key, key_buf, T, kHcFlatDim, stream);
    if (err != cudaSuccess) return err;

    err = flash_next_ple_fp16_proj(emb_buf, W_val, val_buf, T, kHiddenSize, stream);
    if (err != cudaSuccess) return err;

    // T == 1 single-launch ultra-fused gate + norm + dilated conv + state shift + X_hc4 add!
    if (T == 1 && parent_idx == nullptr) {
        return detail::launch_pdl(
            dim3(1, kHcStreams), dim3(320), 0, stream,
            detail::ple_gate_norm_kernel<XType, NormT, ADD_ONE, true>,
            X_hc4, key_buf, val_buf, norm_key_w, norm_query_w, norm_conv_w,
            nullptr, nullptr, conv_w, conv_state, conv_state_snap, write_state, T, eps);
    }

    err = detail::launch_pdl(
        dim3(static_cast<unsigned int>(T), kHcStreams), dim3(320), 0, stream,
        detail::ple_gate_norm_kernel<XType, NormT, ADD_ONE, false>,
        X_hc4, key_buf, val_buf, norm_key_w, norm_query_w, norm_conv_w,
        gated_buf, normed_buf, nullptr, nullptr, nullptr, false, T, eps);
    if (err != cudaSuccess) return err;

    if (T <= 16 || parent_idx != nullptr) {
        return detail::launch_pdl(
            dim3(static_cast<unsigned int>((kHcFlatDim + 255) / 256)), dim3(256), 0, stream,
            detail::ple_dilated_conv_inject_dec_kernel<XType>,
            X_hc4, gated_buf, normed_buf, conv_w, conv_state, conv_state_snap, parent_idx, write_state, T);
    }

    // Prefill tiled path (`T > 16`): full SM saturation over (C, T) + race-free state shift!
    const dim3 conv_grid(static_cast<unsigned int>((kHcFlatDim + 255) / 256),
                         static_cast<unsigned int>((T + 63) / 64));
    err = detail::launch_pdl(
        conv_grid, dim3(256), 0, stream,
        detail::ple_dilated_conv_inject_prefill_kernel<XType>,
        X_hc4, gated_buf, normed_buf, conv_w, conv_state, T);
    if (err != cudaSuccess) return err;

    if (write_state || conv_state_snap != nullptr) {
        return detail::launch_pdl(
            dim3(static_cast<unsigned int>((kHcFlatDim + 255) / 256)), dim3(256), 0, stream,
            detail::ple_conv_state_shift_prefill_kernel,
            normed_buf, conv_state, conv_state_snap, T);
    }
    return cudaSuccess;
}

// ============================================================================
// PUBLIC API — Family 3: `GatedResidual` HC Mixer Suite (4 streams, H=2560, R=320)
// ============================================================================

template <typename XType = __nv_bfloat16, typename OutT = __nv_bfloat16, typename NormT = __nv_bfloat16, bool ADD_ONE = true>
inline cudaError_t flash_next_hc_read(
    const XType*        X_hc4,      // [T, 4, 2560]
    const NormT*        hc_norm_w,  // [4, 2560] (`1+w` if ADD_ONE)
    const HcWeightView& W_down,     // [320, 10240] INT8_ROW or FP16/BF16
    const HcWeightView& W_up,       // [10240, 320] INT8_ROW or FP16/BF16
    const HcWeightView& W_inj,      // [4, 10240] (pass empty HcWeightView{} for final collapse!)
    OutT*               h_in_out,   // [T, 2560]
    float*              post_out,   // [T, 4] = 2*sigmoid(...) (nullptr if !W_inj.valid())
    void*               workspace,  // >= hc_workspace_bytes(T)
    int                 T,
    float               eps         = 1e-6f,
    cudaStream_t        stream      = nullptr
) {
    if (T <= 0) return cudaSuccess;
    const bool has_inj  = W_inj.valid() && (post_out != nullptr);
    const bool use_int8 = W_down.is_int8() && W_up.is_int8() && (!has_inj || W_inj.is_int8() || W_inj.is_f16());

    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    const size_t norm_b  = align_up_256(static_cast<size_t>(T) * kHcFlatDim * sizeof(__nv_bfloat16));
    const size_t fq8_b   = align_up_256(static_cast<size_t>(T) * kHcFlatDim * sizeof(int8_t));
    const size_t fsc_b   = align_up_256(static_cast<size_t>(T) * 80ULL      * sizeof(float));
    const size_t z_b     = align_up_256(static_cast<size_t>(T) * kHcRank    * sizeof(float));
    const size_t zq8_b   = align_up_256(static_cast<size_t>(T) * kHcRank    * sizeof(int8_t));

    __nv_bfloat16* x_norm = reinterpret_cast<__nv_bfloat16*>(ws);
    int8_t*        x_q8   = reinterpret_cast<int8_t*>(ws + norm_b);
    float*         x_sc   = reinterpret_cast<float*>(ws + norm_b + fq8_b);
    float*         z_buf  = reinterpret_cast<float*>(ws + norm_b + fq8_b + fsc_b);
    int8_t*        z_q8   = reinterpret_cast<int8_t*>(ws + norm_b + fq8_b + fsc_b + z_b);
    float*         z_sc   = reinterpret_cast<float*>(ws + norm_b + fq8_b + fsc_b + z_b + zq8_b);

    // Step 1: Per-stream `ONE_PLUS_W` RMSNorm (+ Group-128 INT8 quant when INT8 path active)
    cudaError_t err = use_int8
        ? detail::launch_pdl(
              dim3(static_cast<unsigned int>(T), kHcStreams), dim3(320), 0, stream,
              detail::hc_wb_rmsnorm_quant_kernel<XType, NormT, ADD_ONE, false, true>,
              const_cast<XType*>(X_hc4), static_cast<const XType*>(nullptr), static_cast<const XType*>(nullptr),
              static_cast<const float*>(nullptr), hc_norm_w, x_norm, x_q8, x_sc, T, eps)
        : detail::launch_pdl(
              dim3(static_cast<unsigned int>(T), kHcStreams), dim3(320), 0, stream,
              detail::hc_wb_rmsnorm_quant_kernel<XType, NormT, ADD_ONE, false, false>,
              const_cast<XType*>(X_hc4), static_cast<const XType*>(nullptr), static_cast<const XType*>(nullptr),
              static_cast<const float*>(nullptr), hc_norm_w, x_norm, nullptr, nullptr, T, eps);
    if (err != cudaSuccess) return err;

    if (use_int8) {
        // Step 2: W_down (10240 -> 320 + SiLU) + optional W_inj (10240 -> 4 + 2*sigmoid)
        if (T <= 16) {
            const dim3 dgrid(static_cast<unsigned int>(160 + (has_inj ? 2 : 0)));
            auto launch_dec_down = [&](auto tag) -> cudaError_t {
                constexpr int NT = decltype(tag)::value;
                return has_inj
                    ? detail::launch_pdl(dgrid, dim3(320), 0, stream,
                                         detail::hc_down_inj_int8_dec_kernel<NT, true>,
                                         x_q8, x_sc, W_down.q8, W_down.sc, W_inj.q8, W_inj.sc, W_inj.f16, z_buf, post_out, T)
                    : detail::launch_pdl(dgrid, dim3(320), 0, stream,
                                         detail::hc_down_inj_int8_dec_kernel<NT, false>,
                                         x_q8, x_sc, W_down.q8, W_down.sc, nullptr, nullptr, nullptr, z_buf, nullptr, T);
            };
            if (T == 1)       err = launch_dec_down(std::integral_constant<int, 1>{});
            else if (T <= 4)  err = launch_dec_down(std::integral_constant<int, 4>{});
            else if (T <= 8)  err = launch_dec_down(std::integral_constant<int, 8>{});
            else              err = launch_dec_down(std::integral_constant<int, 16>{});
        } else {
            // Prefill Blackwell INT8-TC (`mma.s8.m16n8k32`, Group-128 exact scaling)
            const bool inj_tc = has_inj && W_inj.is_int8();
            const dim3 pgrid(static_cast<unsigned int>(10 + (inj_tc ? 1 : 0)),
                             static_cast<unsigned int>((T + 31) / 32));
            err = inj_tc
                ? detail::launch_pdl(pgrid, dim3(128), 0, stream,
                                     detail::hc_down_inj_int8_tc_prefill_kernel<true>,
                                     x_q8, x_sc, W_down.q8, W_down.sc, W_inj.q8, W_inj.sc, z_buf, post_out, T)
                : detail::launch_pdl(pgrid, dim3(128), 0, stream,
                                     detail::hc_down_inj_int8_tc_prefill_kernel<false>,
                                     x_q8, x_sc, W_down.q8, W_down.sc, nullptr, nullptr, z_buf, nullptr, T);
            if (err == cudaSuccess && has_inj && !inj_tc && W_inj.is_f16()) {
                err = detail::launch_pdl(dim3(kHcStreams, static_cast<unsigned int>(T)), dim3(320), 0, stream,
                                         detail::hc_down_inj_exact_kernel<__half, true>,
                                         x_norm, static_cast<const __half*>(nullptr), W_inj.f16, nullptr, post_out, T);
            }
        }
        if (err != cudaSuccess) return err;

        // Step 3+4: Fused W_up (320 -> 4*2560) + sigmoid + weighted mean -> h_in [T, 2560]
        // (For T<=16, Z Group-64 quant is fused into SMEM inside `hc_up_mix_int8_dec_kernel` -> 1 fewer launch!)
        if (T <= 16) {
            const dim3 ugrid(static_cast<unsigned int>(kHiddenSize / 16)); // 160 CTAs
            if (T == 1) {
                return detail::launch_pdl(ugrid, dim3(128), 0, stream,
                                          detail::hc_up_mix_int8_dec_kernel<OutT, 1>,
                                          z_buf, W_up.q8, W_up.sc, x_norm, h_in_out, T);
            }
            if (T <= 4) {
                return detail::launch_pdl(ugrid, dim3(128), 0, stream,
                                          detail::hc_up_mix_int8_dec_kernel<OutT, 4>,
                                          z_buf, W_up.q8, W_up.sc, x_norm, h_in_out, T);
            }
            if (T <= 8) {
                return detail::launch_pdl(ugrid, dim3(128), 0, stream,
                                          detail::hc_up_mix_int8_dec_kernel<OutT, 8>,
                                          z_buf, W_up.q8, W_up.sc, x_norm, h_in_out, T);
            }
            return detail::launch_pdl(ugrid, dim3(128), 0, stream,
                                      detail::hc_up_mix_int8_dec_kernel<OutT, 16>,
                                      z_buf, W_up.q8, W_up.sc, x_norm, h_in_out, T);
        }
        err = detail::launch_pdl(dim3(static_cast<unsigned int>((T + 3) / 4)), dim3(128), 0, stream,
                                 detail::hc_quant_z_g64_kernel, z_buf, z_q8, z_sc, T);
        if (err != cudaSuccess) return err;
        const dim3 ugrid(static_cast<unsigned int>(kHiddenSize / 64), static_cast<unsigned int>((T + 31) / 32));
        return detail::launch_pdl(ugrid, dim3(128), 0, stream,
                                  detail::hc_up_mix_int8_tc_prefill_kernel<OutT>,
                                  z_q8, z_sc, W_up.q8, W_up.sc, x_norm, h_in_out, T);
    }

    // Exact FP16 / BF16 fallback path
    const dim3 dgrid(static_cast<unsigned int>(kHcRank + (has_inj ? kHcStreams : 0)), static_cast<unsigned int>(T));
    const dim3 ugrid(static_cast<unsigned int>(kHiddenSize / 16), static_cast<unsigned int>(T));
    if (W_down.is_f16() && W_up.is_f16()) {
        err = has_inj
            ? detail::launch_pdl(dgrid, dim3(320), 0, stream, detail::hc_down_inj_exact_kernel<__half, true>,
                                 x_norm, W_down.f16, W_inj.f16, z_buf, post_out, T)
            : detail::launch_pdl(dgrid, dim3(320), 0, stream, detail::hc_down_inj_exact_kernel<__half, false>,
                                 x_norm, W_down.f16, nullptr, z_buf, nullptr, T);
        if (err != cudaSuccess) return err;
        return detail::launch_pdl(ugrid, dim3(128), 0, stream, detail::hc_up_mix_exact_kernel<__half, OutT>,
                                  z_buf, W_up.f16, x_norm, h_in_out, T);
    }
    if (W_down.is_bf16() && W_up.is_bf16()) {
        err = has_inj
            ? detail::launch_pdl(dgrid, dim3(320), 0, stream, detail::hc_down_inj_exact_kernel<__nv_bfloat16, true>,
                                 x_norm, W_down.bf16, W_inj.bf16, z_buf, post_out, T)
            : detail::launch_pdl(dgrid, dim3(320), 0, stream, detail::hc_down_inj_exact_kernel<__nv_bfloat16, false>,
                                 x_norm, W_down.bf16, nullptr, z_buf, nullptr, T);
        if (err != cudaSuccess) return err;
        return detail::launch_pdl(ugrid, dim3(128), 0, stream, detail::hc_up_mix_exact_kernel<__nv_bfloat16, OutT>,
                                  z_buf, W_up.bf16, x_norm, h_in_out, T);
    }
    return cudaErrorInvalidValue;
}

// HC Writeback (`X[t, s, d] += post[t, s] * (y_out[t, d] + y_add[t, d])`) + Optional Fused DFlash-2 4-Stream Mean Tap!
template <typename XType = __nv_bfloat16, typename UpdT = __nv_bfloat16, typename AddT = UpdT>
inline cudaError_t flash_next_hc_write(
    XType*         X_hc4,           // [T, 4, 2560] in-place updated
    const UpdT*    y_out,           // [T, 2560]
    const float*   post_w,          // [T, 4] = 2*sigmoid(...) from `flash_next_hc_read`
    int            T,
    std::type_identity_t<const AddT*> y_add = nullptr, // optional [T, 2560] (e.g., shared expert output)
    __nv_bfloat16* tap_out          = nullptr, // optional [T, tap_n_taps, 2560] DFlash-2 tap output
    int            tap_slot         = 0,
    int            tap_n_taps       = 5,
    cudaStream_t   stream           = nullptr
) {
    if (T <= 0) return cudaSuccess;
    if (tap_out != nullptr) {
        return detail::launch_pdl(dim3(static_cast<unsigned int>(T)), dim3(320), 0, stream,
                                  detail::hc_writeback_tap_kernel<XType, UpdT, AddT, true>,
                                  X_hc4, y_out, y_add, post_w, T, tap_out, tap_slot, tap_n_taps);
    }
    return detail::launch_pdl(dim3(static_cast<unsigned int>(T)), dim3(320), 0, stream,
                              detail::hc_writeback_tap_kernel<XType, UpdT, AddT, false>,
                              X_hc4, y_out, y_add, post_w, T, nullptr, 0, 0);
}

// Fused HC Writeback (+ optional next-sublayer HC Read in one pass over X_hc4!).
// Eliminates redundant HBM round-trip of `X_hc4` between sublayers (and optionally emits DFlash-2 tap).
template <typename XType = __nv_bfloat16, typename OutT = __nv_bfloat16, typename NormT = __nv_bfloat16, bool ADD_ONE = true>
inline cudaError_t flash_next_hc_write_and_read(
    XType*              X_hc4,          // [T, 4, 2560] updated in-place
    const XType*        y_out,          // [T, 2560] previous sublayer output
    const float*        prev_post_w,    // [T, 4] previous sublayer post weights
    const NormT*        next_hc_norm_w, // [4, 2560] next sublayer RMSNorm weights
    const HcWeightView& next_W_down,    // [320, 10240]
    const HcWeightView& next_W_up,      // [10240, 320]
    const HcWeightView& next_W_inj,     // [4, 10240] (or empty for final collapse)
    OutT*               next_h_in_out,  // [T, 2560]
    float*              next_post_out,  // [T, 4] (or nullptr)
    void*               workspace,      // >= hc_workspace_bytes(T)
    int                 T,
    const XType*        y_add           = nullptr,
    __nv_bfloat16*      tap_out         = nullptr,
    int                 tap_slot        = 0,
    int                 tap_n_taps      = 5,
    float               eps             = 1e-6f,
    cudaStream_t        stream          = nullptr
) {
    if (T <= 0) return cudaSuccess;
    // If DFlash-2 tap is requested on this layer boundary, run fused write+tap then read.
    if (tap_out != nullptr) {
        cudaError_t err = flash_next_hc_write<XType, XType, XType>(
            X_hc4, y_out, prev_post_w, T, y_add, tap_out, tap_slot, tap_n_taps, stream);
        if (err != cudaSuccess) return err;
        return flash_next_hc_read<XType, OutT, NormT, ADD_ONE>(
            X_hc4, next_hc_norm_w, next_W_down, next_W_up, next_W_inj,
            next_h_in_out, next_post_out, workspace, T, eps, stream);
    }

    const bool has_inj  = next_W_inj.valid() && (next_post_out != nullptr);
    const bool use_int8 = next_W_down.is_int8() && next_W_up.is_int8() && (!has_inj || next_W_inj.is_int8() || next_W_inj.is_f16());

    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    const size_t norm_b  = align_up_256(static_cast<size_t>(T) * kHcFlatDim * sizeof(__nv_bfloat16));
    const size_t fq8_b   = align_up_256(static_cast<size_t>(T) * kHcFlatDim * sizeof(int8_t));
    const size_t fsc_b   = align_up_256(static_cast<size_t>(T) * 80ULL      * sizeof(float));
    const size_t z_b     = align_up_256(static_cast<size_t>(T) * kHcRank    * sizeof(float));
    const size_t zq8_b   = align_up_256(static_cast<size_t>(T) * kHcRank    * sizeof(int8_t));

    __nv_bfloat16* x_norm = reinterpret_cast<__nv_bfloat16*>(ws);
    int8_t*        x_q8   = reinterpret_cast<int8_t*>(ws + norm_b);
    float*         x_sc   = reinterpret_cast<float*>(ws + norm_b + fq8_b);
    float*         z_buf  = reinterpret_cast<float*>(ws + norm_b + fq8_b + fsc_b);
    int8_t*        z_q8   = reinterpret_cast<int8_t*>(ws + norm_b + fq8_b + fsc_b + z_b);
    float*         z_sc   = reinterpret_cast<float*>(ws + norm_b + fq8_b + fsc_b + z_b + zq8_b);

    // Single-pass fused Writeback + Next Per-Stream RMSNorm (+ Group-128 INT8 quant)!
    cudaError_t err = use_int8
        ? detail::launch_pdl(
              dim3(static_cast<unsigned int>(T), kHcStreams), dim3(320), 0, stream,
              detail::hc_wb_rmsnorm_quant_kernel<XType, NormT, ADD_ONE, true, true>,
              X_hc4, y_out, y_add, prev_post_w, next_hc_norm_w, x_norm, x_q8, x_sc, T, eps)
        : detail::launch_pdl(
              dim3(static_cast<unsigned int>(T), kHcStreams), dim3(320), 0, stream,
              detail::hc_wb_rmsnorm_quant_kernel<XType, NormT, ADD_ONE, true, false>,
              X_hc4, y_out, y_add, prev_post_w, next_hc_norm_w, x_norm, nullptr, nullptr, T, eps);
    if (err != cudaSuccess) return err;

    if (use_int8) {
        if (T <= 16) {
            const dim3 dgrid(static_cast<unsigned int>(160 + (has_inj ? 2 : 0)));
            auto launch_dec_down = [&](auto tag) -> cudaError_t {
                constexpr int NT = decltype(tag)::value;
                return has_inj
                    ? detail::launch_pdl(dgrid, dim3(320), 0, stream,
                                         detail::hc_down_inj_int8_dec_kernel<NT, true>,
                                         x_q8, x_sc, next_W_down.q8, next_W_down.sc, next_W_inj.q8, next_W_inj.sc,
                                         next_W_inj.f16, z_buf, next_post_out, T)
                    : detail::launch_pdl(dgrid, dim3(320), 0, stream,
                                         detail::hc_down_inj_int8_dec_kernel<NT, false>,
                                         x_q8, x_sc, next_W_down.q8, next_W_down.sc, nullptr, nullptr, nullptr, z_buf, nullptr, T);
            };
            if (T == 1)       err = launch_dec_down(std::integral_constant<int, 1>{});
            else if (T <= 4)  err = launch_dec_down(std::integral_constant<int, 4>{});
            else if (T <= 8)  err = launch_dec_down(std::integral_constant<int, 8>{});
            else              err = launch_dec_down(std::integral_constant<int, 16>{});
        } else {
            const bool inj_tc = has_inj && next_W_inj.is_int8();
            const dim3 pgrid(static_cast<unsigned int>(10 + (inj_tc ? 1 : 0)),
                             static_cast<unsigned int>((T + 31) / 32));
            err = inj_tc
                ? detail::launch_pdl(pgrid, dim3(128), 0, stream,
                                     detail::hc_down_inj_int8_tc_prefill_kernel<true>,
                                     x_q8, x_sc, next_W_down.q8, next_W_down.sc, next_W_inj.q8, next_W_inj.sc, z_buf, next_post_out, T)
                : detail::launch_pdl(pgrid, dim3(128), 0, stream,
                                     detail::hc_down_inj_int8_tc_prefill_kernel<false>,
                                     x_q8, x_sc, next_W_down.q8, next_W_down.sc, nullptr, nullptr, z_buf, nullptr, T);
            if (err == cudaSuccess && has_inj && !inj_tc && next_W_inj.is_f16()) {
                err = detail::launch_pdl(dim3(kHcStreams, static_cast<unsigned int>(T)), dim3(320), 0, stream,
                                         detail::hc_down_inj_exact_kernel<__half, true>,
                                         x_norm, static_cast<const __half*>(nullptr), next_W_inj.f16, nullptr, next_post_out, T);
            }
        }
        if (err != cudaSuccess) return err;

        if (T <= 16) {
            const dim3 ugrid(static_cast<unsigned int>(kHiddenSize / 16));
            if (T == 1)  return detail::launch_pdl(ugrid, dim3(128), 0, stream, detail::hc_up_mix_int8_dec_kernel<OutT, 1>,  z_buf, next_W_up.q8, next_W_up.sc, x_norm, next_h_in_out, T);
            if (T <= 4)  return detail::launch_pdl(ugrid, dim3(128), 0, stream, detail::hc_up_mix_int8_dec_kernel<OutT, 4>,  z_buf, next_W_up.q8, next_W_up.sc, x_norm, next_h_in_out, T);
            if (T <= 8)  return detail::launch_pdl(ugrid, dim3(128), 0, stream, detail::hc_up_mix_int8_dec_kernel<OutT, 8>,  z_buf, next_W_up.q8, next_W_up.sc, x_norm, next_h_in_out, T);
            return detail::launch_pdl(ugrid, dim3(128), 0, stream, detail::hc_up_mix_int8_dec_kernel<OutT, 16>, z_buf, next_W_up.q8, next_W_up.sc, x_norm, next_h_in_out, T);
        }
        err = detail::launch_pdl(dim3(static_cast<unsigned int>((T + 3) / 4)), dim3(128), 0, stream,
                                 detail::hc_quant_z_g64_kernel, z_buf, z_q8, z_sc, T);
        if (err != cudaSuccess) return err;
        const dim3 ugrid(static_cast<unsigned int>(kHiddenSize / 64), static_cast<unsigned int>((T + 31) / 32));
        return detail::launch_pdl(ugrid, dim3(128), 0, stream,
                                  detail::hc_up_mix_int8_tc_prefill_kernel<OutT>,
                                  z_q8, z_sc, next_W_up.q8, next_W_up.sc, x_norm, next_h_in_out, T);
    }

    const dim3 dgrid(static_cast<unsigned int>(kHcRank + (has_inj ? kHcStreams : 0)), static_cast<unsigned int>(T));
    const dim3 ugrid(static_cast<unsigned int>(kHiddenSize / 16), static_cast<unsigned int>(T));
    if (next_W_down.is_f16() && next_W_up.is_f16()) {
        err = has_inj
            ? detail::launch_pdl(dgrid, dim3(320), 0, stream, detail::hc_down_inj_exact_kernel<__half, true>,
                                 x_norm, next_W_down.f16, next_W_inj.f16, z_buf, next_post_out, T)
            : detail::launch_pdl(dgrid, dim3(320), 0, stream, detail::hc_down_inj_exact_kernel<__half, false>,
                                 x_norm, next_W_down.f16, nullptr, z_buf, nullptr, T);
        if (err != cudaSuccess) return err;
        return detail::launch_pdl(ugrid, dim3(128), 0, stream, detail::hc_up_mix_exact_kernel<__half, OutT>,
                                  z_buf, next_W_up.f16, x_norm, next_h_in_out, T);
    }
    if (next_W_down.is_bf16() && next_W_up.is_bf16()) {
        err = has_inj
            ? detail::launch_pdl(dgrid, dim3(320), 0, stream, detail::hc_down_inj_exact_kernel<__nv_bfloat16, true>,
                                 x_norm, next_W_down.bf16, next_W_inj.bf16, z_buf, next_post_out, T)
            : detail::launch_pdl(dgrid, dim3(320), 0, stream, detail::hc_down_inj_exact_kernel<__nv_bfloat16, false>,
                                 x_norm, next_W_down.bf16, nullptr, z_buf, nullptr, T);
        if (err != cudaSuccess) return err;
        return detail::launch_pdl(ugrid, dim3(128), 0, stream, detail::hc_up_mix_exact_kernel<__nv_bfloat16, OutT>,
                                  z_buf, next_W_up.bf16, x_norm, next_h_in_out, T);
    }
    return cudaErrorInvalidValue;
}

// Combine-less final 4-stream collapse straight into `lm_head` input (NO final RMSNorm!).
template <typename XType = __nv_bfloat16, typename OutT = __half, typename NormT = __nv_bfloat16, bool ADD_ONE = true>
inline cudaError_t flash_next_hc_final_collapse(
    const XType*        X_hc4,      // [T, 4, 2560]
    const NormT*        hc_norm_w,  // [4, 2560]
    const HcWeightView& W_down,     // [320, 10240]
    const HcWeightView& W_up,       // [10240, 320]
    OutT*               lm_in_out,  // [T, 2560] straight into `lm_head`
    void*               workspace,  // >= hc_workspace_bytes(T)
    int                 T,
    float               eps         = 1e-6f,
    cudaStream_t        stream      = nullptr
) {
    return flash_next_hc_read<XType, OutT, NormT, ADD_ONE>(
        X_hc4, hc_norm_w, W_down, W_up, HcWeightView{}, lm_in_out, nullptr, workspace, T, eps, stream);
}

// ============================================================================
// PUBLIC API — Family 4: Flash-Next QSA (24Q/2KV HD=256) + Indexer (4Q/1KV HD=128)
// ============================================================================

template <typename InT = __half, typename OutT = __half, typename NormT = __nv_bfloat16, bool ADD_ONE = true>
inline cudaError_t flash_next_qsa_qk_norm_rope(
    const InT*     qg_in,      // [T, Hq * 2 * 256] per-head interleaved [Q_h(256), Gate_h(256)]
    const InT*     k_in,       // [T, Hkv * 256] (may be nullptr for Q-only)
    const NormT*   q_norm_w,   // [256] (`1+w` if ADD_ONE)
    const NormT*   k_norm_w,   // [256] (`1+w` if ADD_ONE)
    const int32_t* pos_ids,    // [T]
    OutT*          q_out,      // [T, Hq, 256]
    OutT*          gate_out,   // [T, Hq, 256] (may be nullptr if using interleaved gate apply)
    OutT*          k_out,      // [T, Hkv, 256] (may be nullptr if k_in == nullptr)
    int            T,
    int            Hq          = kQsaQHeads,
    int            Hkv         = kQsaKvHeads,
    float          rope_theta  = kQsaRopeTheta,
    float          eps         = 1e-6f,
    cudaStream_t   stream      = nullptr
) {
    if (T <= 0) return cudaSuccess;
    const int n_heads = Hq + ((k_in != nullptr && k_out != nullptr) ? Hkv : 0);
    const dim3 grid(static_cast<unsigned int>((T + 3) / 4), static_cast<unsigned int>(n_heads));
    return detail::launch_pdl(
        grid, dim3(128), 0, stream,
        detail::qsa_qk_norm_rope_interleaved_kernel<InT, OutT, NormT, ADD_ONE>,
        qg_in, k_in, q_norm_w, k_norm_w, pos_ids, q_out, gate_out, k_out, T, Hq, Hkv, rope_theta, eps);
}

template <typename InT = __half, typename GateT = __half, typename OutT = __half>
inline cudaError_t flash_next_qsa_apply_gate(
    const InT*   attn_out,          // [T, Hq, 256]
    const GateT* gate,              // [T, Hq, 256] (or [T, Hq, 2, 256] if gate_interleaved)
    OutT*        out,               // [T, Hq, 256] (may alias attn_out)
    int          T,
    int          Hq                 = kQsaQHeads,
    bool         gate_interleaved   = false,
    cudaStream_t stream             = nullptr
) {
    if (T <= 0) return cudaSuccess;
    const int total8 = (T * Hq * kQsaHeadDim) >> 3;
    const dim3 grid(static_cast<unsigned int>((total8 + 255) / 256));
    return gate_interleaved
        ? detail::launch_pdl(grid, dim3(256), 0, stream,
                             detail::qsa_apply_gate_kernel<InT, GateT, OutT, true>, attn_out, gate, out, T, Hq)
        : detail::launch_pdl(grid, dim3(256), 0, stream,
                             detail::qsa_apply_gate_kernel<InT, GateT, OutT, false>, attn_out, gate, out, T, Hq);
}

template <typename InT = __half, typename NormT = __nv_bfloat16, bool ADD_ONE = true>
inline cudaError_t flash_next_indexer_q_norm_rope_quant(
    const InT*     qk_raw,          // [T, 640] = [Q(4*128), K_raw(128)]
    const NormT*   q_norm_w,        // [128]
    const int32_t* pos_ids,         // [T]
    int32_t*       q_i8x4,          // [T, 4, 32] packed int8x4
    float*         q_sc,            // [T, 4] FP32
    float*         k_raw_cache,     // [max_tokens, 128] FP32 raw K ring
    int            T,
    float          rope_theta       = kQsaRopeTheta,
    float          eps              = 1e-6f,
    int            raw_ring_mask    = 0x7fffffff,
    bool           fold_inv_sqrt_d  = true,
    cudaStream_t   stream           = nullptr
) {
    if (T <= 0) return cudaSuccess;
    return detail::launch_pdl(
        dim3(static_cast<unsigned int>(T), kIdxQHeads + 1), dim3(32), 0, stream,
        detail::indexer_q_norm_rope_quant_kernel<InT, NormT, ADD_ONE>,
        qk_raw, q_norm_w, pos_ids, q_i8x4, q_sc, k_raw_cache, T, rope_theta, eps, raw_ring_mask, fold_inv_sqrt_d);
}

template <typename NormT = __nv_bfloat16, bool ADD_ONE = true>
inline cudaError_t flash_next_indexer_pool_k_blocks(
    const float* k_raw_cache,   // [max_tokens, 128]
    const NormT* k_norm_w,      // [128]
    int32_t*     k_blk_i8x4,    // [max_blocks, 32]
    float*       k_blk_sc,      // [max_blocks]
    int          blk_start,     // first complete block index
    int          blk_count,     // number of complete 4-token blocks to pool
    float        rope_theta     = kQsaRopeTheta,
    float        eps            = 1e-6f,
    int          raw_ring_mask  = 0x7fffffff,
    cudaStream_t stream         = nullptr
) {
    if (blk_count <= 0) return cudaSuccess;
    return detail::launch_pdl(
        dim3(static_cast<unsigned int>((blk_count + 3) / 4)), dim3(128), 0, stream,
        detail::indexer_pool_k_blocks_kernel<NormT, ADD_ONE>,
        k_raw_cache, k_norm_w, k_blk_i8x4, k_blk_sc, blk_start, blk_count, rope_theta, eps, raw_ring_mask);
}

inline cudaError_t flash_next_indexer_score_blocks(
    const int32_t*  q_i8x4,          // [T, 4, 32]
    const float*    q_sc,            // [T, 4]
    const int32_t*  k_blk_i8x4,      // [nb, 32]
    const float*    k_blk_sc,        // [nb]
    const int32_t*  pos_ids,         // [T] (nullptr => all blocks visible)
    float*          scores_out,      // [T, nb] FP32
    int             T,
    int             nb,
    const uint64_t* ancestor_mask    = nullptr, // optional [T] Tree-DFlash2 ancestor bitmask
    int             past_len         = 0,       // prefix length for Tree-DFlash2
    bool            scale_already_folded = true,
    cudaStream_t    stream           = nullptr
) {
    if (T <= 0 || nb <= 0) return cudaSuccess;
    const float extra_scale = scale_already_folded ? 1.0f : 0.08838834764831845f;
    if (T <= 16 || ancestor_mask != nullptr) {
        const dim3 grid(static_cast<unsigned int>((nb + 63) / 64));
        if (T == 1) {
            return detail::launch_pdl(grid, dim3(256), 0, stream, detail::indexer_score_dec_kernel<1>,
                                      q_i8x4, q_sc, k_blk_i8x4, k_blk_sc, pos_ids, ancestor_mask, scores_out, T, nb, past_len, extra_scale);
        }
        if (T <= 4) {
            return detail::launch_pdl(grid, dim3(256), 0, stream, detail::indexer_score_dec_kernel<4>,
                                      q_i8x4, q_sc, k_blk_i8x4, k_blk_sc, pos_ids, ancestor_mask, scores_out, T, nb, past_len, extra_scale);
        }
        if (T <= 8) {
            return detail::launch_pdl(grid, dim3(256), 0, stream, detail::indexer_score_dec_kernel<8>,
                                      q_i8x4, q_sc, k_blk_i8x4, k_blk_sc, pos_ids, ancestor_mask, scores_out, T, nb, past_len, extra_scale);
        }
        return detail::launch_pdl(grid, dim3(256), 0, stream, detail::indexer_score_dec_kernel<16>,
                                  q_i8x4, q_sc, k_blk_i8x4, k_blk_sc, pos_ids, ancestor_mask, scores_out, T, nb, past_len, extra_scale);
    }
    const dim3 grid(static_cast<unsigned int>((nb + 63) / 64), static_cast<unsigned int>((T + 15) / 16));
    return detail::launch_pdl(grid, dim3(128), 0, stream, detail::indexer_score_tc_prefill_kernel,
                              q_i8x4, q_sc, k_blk_i8x4, k_blk_sc, pos_ids, scores_out, T, nb, extra_scale);
}

inline cudaError_t flash_next_indexer_topk_select(
    const float* scores,       // [T, nb] FP32
    int32_t*     topk_idx,     // [T, topk_blocks]
    int          T,
    int          nb,
    int          topk_blocks   = kIdxBlockTopK, // 512 (= 2048 / 4)
    int32_t*     topk_count    = nullptr,       // optional [T] valid selected count
    cudaStream_t stream        = nullptr
) {
    if (T <= 0 || nb <= 0 || topk_blocks <= 0) return cudaSuccess;
    return detail::launch_pdl(dim3(static_cast<unsigned int>(T)), dim3(256), 0, stream,
                              detail::indexer_topk_select_kernel, scores, topk_idx, topk_count, T, nb, topk_blocks);
}

} // namespace optc::kernels::flash_next
