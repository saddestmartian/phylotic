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

#if defined(_MSC_VER) && !defined(CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#endif
#include <cooperative_groups.h>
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
static constexpr int      kIdxSlotCap        = kIdxBlockTopK + 1;                   // 513 (512 + trailing incomplete)
static constexpr int      kQsaPageTokens     = 512;
static constexpr int      kQsaBlocksPerPage  = kQsaPageTokens / 4;                  // 128
static constexpr int      kQsaMaxTailPages   = 4;
static constexpr int      kQsaTreeMaxSplits  = 128;
static constexpr int      kTreeMaxNodes      = 32;

// Flash-Next GDN geometry (`36` GDN layers: `Hk=16, Hv=48, D=128, k=4, C=10240`, sigmoid gate, standard `norm_w`).
static constexpr int      kGdnHk             = 16;
static constexpr int      kGdnHv             = 48;
static constexpr int      kGdnD              = 128;
static constexpr int      kGdnConvK          = 4;
static constexpr int      kGdnCQkv           = (2 * kGdnHk + kGdnHv) * kGdnD;       // 10240
static constexpr float    kGdnQScale         = 0.08838834764831845f;                // 1 / sqrt(128)

// POD per-layer descriptor for 1-launch batched 12L QSA Tree commit (`flash_next_qsa_compact_tree_all_layers`).
struct QsaTreeLayerDesc {
    uint8_t*             KV_pages_k4v4 = nullptr; // [num_pages, Hkv, 128, 256*4]
    float*               KV_pages_sc   = nullptr; // [num_pages, Hkv, 128, 8]
    __half*              K_tail        = nullptr; // [tail_pages, Hkv, 512, 256]
    __half*              V_tail        = nullptr; // [tail_pages, Hkv, 512, 256]
    int32_t*             tail_page_ids = nullptr; // [tail_pages]
    float*               k_raw_cache   = nullptr; // [raw_ring_mask + 1, 128]
    int32_t*             k_blk_i8x4    = nullptr; // [max_blocks, 32]
    float*               k_blk_sc      = nullptr; // [max_blocks]
    const float*         idx_k_norm_w  = nullptr; // [128] FP32 (pre-folded 1+w when ADD_ONE=false)
    const __nv_bfloat16* K_tree_spec   = nullptr; // [B_max, Hkv, 256]
    const __nv_bfloat16* V_tree_spec   = nullptr; // [B_max, Hkv, 256]
    const float*         idx_raw_tree  = nullptr; // [B_max, 128]
};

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

inline int gdn_tree_max_forks(int B_max) noexcept {
    return (B_max > 1) ? ((B_max - 1) / 2) : 0;
}

inline size_t gdn_tree_fork_stack_bytes(int B_max, int Hv = kGdnHv, int D = kGdnD) noexcept {
    const int f_max = gdn_tree_max_forks(B_max);
    if (f_max <= 0 || Hv <= 0 || D <= 0) return 256ULL;
    return align_up_256(static_cast<size_t>(f_max) * static_cast<size_t>(Hv) *
                        static_cast<size_t>(D) * static_cast<size_t>(D) * sizeof(float));
}

inline size_t gdn_t1_workspace_bytes(int Hk = kGdnHk, int Hv = kGdnHv, int D = kGdnD) noexcept {
    const size_t q_b  = align_up_256(static_cast<size_t>(Hk) * D * sizeof(__nv_bfloat16));
    const size_t k_b  = align_up_256(static_cast<size_t>(Hk) * D * sizeof(__nv_bfloat16));
    const size_t v_b  = align_up_256(static_cast<size_t>(Hv) * D * sizeof(__nv_bfloat16));
    const size_t d_b  = align_up_256(static_cast<size_t>(Hv) * sizeof(float));
    const size_t b_b  = align_up_256(static_cast<size_t>(Hv) * sizeof(float));
    return q_b + k_b + v_b + d_b + b_b + 256ULL;
}

inline size_t qsa_tree_decode_workspace_bytes(
    int max_T, int Hq = kQsaQHeads, int S_splits = 32, int D = kQsaHeadDim
) noexcept {
    if (max_T <= 0 || Hq <= 0 || S_splits <= 0) return 256ULL;
    if (S_splits > kQsaTreeMaxSplits) S_splits = kQsaTreeMaxSplits;
    const size_t ml_b = align_up_256(static_cast<size_t>(max_T) * Hq * S_splits * sizeof(float));
    const size_t o_b  = align_up_256(static_cast<size_t>(max_T) * Hq * S_splits * D * sizeof(float));
    return ml_b + ml_b + o_b + 256ULL;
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

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float ex2_approx_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

template <typename FieldT, typename PlanT>
inline const FieldT* tree_plan_field_ptr(const PlanT* d_plan, size_t byte_off) noexcept {
    return (d_plan != nullptr)
        ? reinterpret_cast<const FieldT*>(reinterpret_cast<const uint8_t*>(d_plan) + byte_off)
        : nullptr;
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

// Blackwell 256-bit FP32 streaming loads/stores (ZERO L2::cache_hint -> 0 [R+UR] SASS traps!).
__device__ __forceinline__ void ldg256_f32x8(const float* ptr, float4& a, float4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.nc.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
    a.x = __uint_as_float(static_cast<uint32_t>(r0));
    a.y = __uint_as_float(static_cast<uint32_t>(r0 >> 32));
    a.z = __uint_as_float(static_cast<uint32_t>(r1));
    a.w = __uint_as_float(static_cast<uint32_t>(r1 >> 32));
    b.x = __uint_as_float(static_cast<uint32_t>(r2));
    b.y = __uint_as_float(static_cast<uint32_t>(r2 >> 32));
    b.z = __uint_as_float(static_cast<uint32_t>(r3));
    b.w = __uint_as_float(static_cast<uint32_t>(r3 >> 32));
#else
    a = __ldg(reinterpret_cast<const float4*>(ptr));
    b = __ldg(reinterpret_cast<const float4*>(ptr + 4));
#endif
}

__device__ __forceinline__ void ldg256_evict_f32x8(const float* ptr, float4& a, float4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.nc.L2::evict_first.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
    a.x = __uint_as_float(static_cast<uint32_t>(r0));
    a.y = __uint_as_float(static_cast<uint32_t>(r0 >> 32));
    a.z = __uint_as_float(static_cast<uint32_t>(r1));
    a.w = __uint_as_float(static_cast<uint32_t>(r1 >> 32));
    b.x = __uint_as_float(static_cast<uint32_t>(r2));
    b.y = __uint_as_float(static_cast<uint32_t>(r2 >> 32));
    b.z = __uint_as_float(static_cast<uint32_t>(r3));
    b.w = __uint_as_float(static_cast<uint32_t>(r3 >> 32));
#else
    a = __ldg(reinterpret_cast<const float4*>(ptr));
    b = __ldg(reinterpret_cast<const float4*>(ptr + 4));
#endif
}

__device__ __forceinline__ void ld256_l2_f32x8(const float* ptr, float4& a, float4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
    a.x = __uint_as_float(static_cast<uint32_t>(r0));
    a.y = __uint_as_float(static_cast<uint32_t>(r0 >> 32));
    a.z = __uint_as_float(static_cast<uint32_t>(r1));
    a.w = __uint_as_float(static_cast<uint32_t>(r1 >> 32));
    b.x = __uint_as_float(static_cast<uint32_t>(r2));
    b.y = __uint_as_float(static_cast<uint32_t>(r2 >> 32));
    b.z = __uint_as_float(static_cast<uint32_t>(r3));
    b.w = __uint_as_float(static_cast<uint32_t>(r3 >> 32));
#else
    a = *reinterpret_cast<const float4*>(ptr);
    b = *reinterpret_cast<const float4*>(ptr + 4);
#endif
}

__device__ __forceinline__ void stg256_f32x8(float* ptr, const float4& a, const float4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    const uint64_t r0 = static_cast<uint64_t>(__float_as_uint(a.x)) | (static_cast<uint64_t>(__float_as_uint(a.y)) << 32);
    const uint64_t r1 = static_cast<uint64_t>(__float_as_uint(a.z)) | (static_cast<uint64_t>(__float_as_uint(a.w)) << 32);
    const uint64_t r2 = static_cast<uint64_t>(__float_as_uint(b.x)) | (static_cast<uint64_t>(__float_as_uint(b.y)) << 32);
    const uint64_t r3 = static_cast<uint64_t>(__float_as_uint(b.z)) | (static_cast<uint64_t>(__float_as_uint(b.w)) << 32);
    asm volatile("st.global.v4.b64 [%4], {%0,%1,%2,%3};\n"
                 :: "l"(r0), "l"(r1), "l"(r2), "l"(r3), "l"(ptr) : "memory");
#else
    *reinterpret_cast<float4*>(ptr)     = a;
    *reinterpret_cast<float4*>(ptr + 4) = b;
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

// 3A) Fused (optional Writeback) + Per-Stream `ONE_PLUS_W` RMSNorm + Group-128 Symmetric INT8 Quantization!
//     Grid: `(T, 4)`, Block: `320` threads (10 warps x 8 elems/thread = 2560 exact!).
//     Supports distinct `UpdT` (e.g. `__half`) & `AddT` (e.g. `__half` shared expert) against `XType` (`__nv_bfloat16`)!
template <typename XType, typename NormT, bool ADD_ONE, bool DO_WRITEBACK, bool QUANT_G128,
          typename UpdT = XType, typename AddT = UpdT>
__global__ __launch_bounds__(320)
void hc_wb_rmsnorm_quant_kernel(
    XType*         __restrict__ X_hc4,      // [T, 4, 2560]
    const UpdT*    __restrict__ y_out,      // [T, 2560] (if DO_WRITEBACK)
    const AddT*    __restrict__ y_add,      // optional [T, 2560] (e.g., shared expert)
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

// 3A-tap) Single-launch fused Writeback + DFlash-2 4-Stream Arithmetic Mean Tap + Per-Stream RMSNorm + G128 Quant!
//         Eliminates the separate `hc_writeback_tap_kernel` launch on all 5 tap layers `{5, 15, 25, 35, 45}`!
//         Grid: `(T)`, Block: `320` threads (reads `y_out` + `y_add` ONCE for all 4 streams!).
template <typename XType, typename NormT, bool ADD_ONE, bool QUANT_G128, typename UpdT, typename AddT>
__global__ __launch_bounds__(320)
void hc_wb_tap_rmsnorm_quant_kernel(
    XType*         __restrict__ X_hc4,      // [T, 4, 2560]
    const UpdT*    __restrict__ y_out,      // [T, 2560]
    const AddT*    __restrict__ y_add,      // optional [T, 2560]
    const float*   __restrict__ post_w,     // [T, 4]
    const NormT*   __restrict__ hc_norm_w,  // [4, 2560]
    __nv_bfloat16* __restrict__ X_norm,     // [T, 4, 2560]
    int8_t*        __restrict__ X_q8,       // [T, 10240] (if QUANT_G128)
    float*         __restrict__ X_g128_sc,  // [T, 80] (if QUANT_G128)
    __nv_bfloat16* __restrict__ tap_out,    // [T, tap_n_taps, 2560]
    int            tap_slot,
    int            tap_n_taps,
    int            T,
    float          eps
) {
    __shared__ float sh_red[10];
    __shared__ float sh_inv;

    pdl_wait();
    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x); // 0..319
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = tid * 8;
    if (t >= T) {
        pdl_trigger();
        return;
    }

    float yv[8];
    load8_f32(y_out + static_cast<size_t>(t) * kHiddenSize + d0, yv);
    if (y_add != nullptr) {
        float av[8];
        load8_f32(y_add + static_cast<size_t>(t) * kHiddenSize + d0, av);
        #pragma unroll
        for (int i = 0; i < 8; ++i) yv[i] += av[i];
    }

    float tap_sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll
    for (int s = 0; s < kHcStreams; ++s) {
        const size_t x_off = (static_cast<size_t>(t) * kHcStreams + s) * kHiddenSize + d0;
        const float pw = __ldg(post_w + static_cast<size_t>(t) * kHcStreams + s);
        float xv[8];
        load8_f32(X_hc4 + x_off, xv);
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const XType upd = from_f32<XType>(fmaf(pw, yv[i], xv[i]));
            xv[i] = to_f32(upd);
            tap_sum[i] += xv[i];
            ss = fmaf(xv[i], xv[i], ss);
        }
        store8_from_f32(X_hc4 + x_off, xv);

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
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            }
            const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
            const float inv_sc = 1.0f / sc;
            const int g_idx = s * 20 + (tid >> 4);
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
    }

    if (tap_out != nullptr) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) tap_sum[i] *= 0.25f;
        const size_t tap_off = (static_cast<size_t>(t) * tap_n_taps + tap_slot) * kHiddenSize + d0;
        store8_from_f32(tap_out + tap_off, tap_sum);
    }
    pdl_trigger();
}

// 3B-t1) High-BW `T = 1..3` HC Down (`10240 -> 320`) + Injection (`10240 -> 4`) with `INT8_ROW` Weights!
//        - Grid: `320 + (HAS_INJ ? 4 : 0) = 324` CTAs (~1.91 CTAs/SM -> 100% SM saturation on RTX 5090!).
//        - Block: `160` threads (5 warps). Each thread owns `64` contiguous bytes = TWO `LDG.256` (`L2::evict_first`)
//          all inside ONE Group-128 (`g128 = tid >> 1` in `0..79` EXACT!).
template <int NT, bool HAS_INJ>
__global__ __launch_bounds__(160, 4)
void hc_down_inj_int8_t1_kernel(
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
    __shared__ float sh_red[NT][5];

    const int bx     = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x); // 0..159 (5 warps)
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int col    = tid * 64; // 0..10176
    const int g128   = tid >> 1; // 0..79 (exact!)

    const bool is_inj = HAS_INJ && (bx >= kHcRank);
    const int  r0     = is_inj ? (bx - kHcRank) : bx;
    const int  n_rows = is_inj ? kHcStreams : kHcRank;
    if (r0 >= n_rows) {
        pdl_wait();
        pdl_trigger();
        return;
    }

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    if (is_inj && W_inj_q8 == nullptr && W_inj_f16 != nullptr) {
        pdl_wait();
        const __half* wr = W_inj_f16 + static_cast<size_t>(r0) * kHcFlatDim + col;
        #pragma unroll
        for (int ch = 0; ch < 8; ++ch) {
            float wf[8];
            load8_f32(wr + ch * 8, wf);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < T) {
                    const float xsc = __ldg(X_g128_sc + static_cast<size_t>(t) * 80ULL + g128);
                    const int2 xq = *reinterpret_cast<const int2*>(X_q8 + static_cast<size_t>(t) * kHcFlatDim + col + ch * 8);
                    const int8_t* xb = reinterpret_cast<const int8_t*>(&xq);
                    float d0 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) d0 = fmaf(static_cast<float>(xb[k]), wf[k], d0);
                    acc[t] = fmaf(d0, xsc, acc[t]);
                }
            }
        }
    } else {
        // Issue W_down / W_inj `2x LDG.256` BEFORE `pdl_wait()` so `hc_wb_rmsnorm_quant` hides 100% behind HBM!
        const int8_t* W_q8 = is_inj ? W_inj_q8 : W_down_q8;
        int32_t w_lo[8], w_hi[8];
        ldg256_evict_i32x8(W_q8 + static_cast<size_t>(r0) * kHcFlatDim + col,      w_lo);
        ldg256_evict_i32x8(W_q8 + static_cast<size_t>(r0) * kHcFlatDim + col + 32, w_hi);

        pdl_wait();

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < T) {
                int32_t x_lo[8], x_hi[8];
                ldg256_i32x8(X_q8 + static_cast<size_t>(t) * kHcFlatDim + col,      x_lo);
                ldg256_i32x8(X_q8 + static_cast<size_t>(t) * kHcFlatDim + col + 32, x_hi);
                const float xsc = __ldg(X_g128_sc + static_cast<size_t>(t) * 80ULL + g128);
                int32_t id = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    id = __dp4a(x_lo[k], w_lo[k], id);
                    id = __dp4a(x_hi[k], w_hi[k], id);
                }
                acc[t] = static_cast<float>(id) * xsc;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) sh_red[t][warp] = v;
    }
    __syncthreads();

    if (tid < NT) {
        const int t = tid;
        if (t < T) {
            float s = (sh_red[t][0] + sh_red[t][1]) + (sh_red[t][2] + sh_red[t][3]) + sh_red[t][4];
            if (is_inj) {
                const float sc0 = (W_inj_q8 != nullptr) ? __ldg(W_inj_sc + r0) : 1.0f;
                Post_out[static_cast<size_t>(t) * kHcStreams + r0] = 2.0f * sigmoid_f32(s * sc0 * 0.25f);
            } else {
                const float sc0 = __ldg(W_down_sc + r0);
                Z_out[static_cast<size_t>(t) * kHcRank + r0] = silu_f32(s * sc0 * 0.25f);
            }
        }
    }
    pdl_trigger();
}

// 3C-t1) High-BW `T = 1..3` Fused Z Quant + HC Up (`320 -> 4*2560`) + Sigmoid + 4-Stream Weighted Mean!
//        - Grid: `320` CTAs (`2560 / 8`), Block: `256` threads (`8` warps = `8` features/CTA!).
//        - 1 warp (32 lanes) processes ALL 4 HC streams (`s = lane >> 3`, `sub = lane & 7`) of 1 feature `d` in parallel!
//        - Each lane issues ONLY 2 contiguous burst loads (`1 x LDG.256` covering groups 0..3 + `1 x LDG.64` covering group 4)
//          OVERLAPPED with in-SMEM Group-64 `Z_f32` quantization! Pushes `T=1` HC Up from 32% -> 70%+ HBM!
template <typename OutT, int NT>
__global__ __launch_bounds__(256, 3)
void hc_up_mix_int8_t1_kernel(
    const float*         __restrict__ Z_f32,     // [T, 320] FP32
    const int8_t*        __restrict__ W_up_q8,   // [10240, 320]
    const float*         __restrict__ W_up_sc,   // [10240]
    const __nv_bfloat16* __restrict__ X_norm,    // [T, 4, 2560]
    OutT*                __restrict__ h_in_out,  // [T, 2560]
    int                  T
) {
    __shared__ alignas(16) int32_t sh_Z[NT][80];
    __shared__ alignas(16) float   sh_Zsc[NT][5];

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;                      // 0..7 -> feature offset within CTA
    const int lane = tid & 31;
    const int s    = lane >> 3;                     // 0..3 (HC stream!)
    const int sub  = lane & 7;                      // 0..7 (lane within 8-lane stream sub-warp)
    const int d    = static_cast<int>(blockIdx.x) * 8 + warp;

    // Issue W_up_q8 HBM streaming loads IMMEDIATELY (independent of Z_f32, hides GDDR7 latency behind PDL + Z quant!)
    const int row = s * kHiddenSize + d;
    const int8_t* w_base = W_up_q8 + static_cast<size_t>(row) * kHcRank;
    int32_t w_lo[8];
    ldg256_evict_i32x8(w_base + sub * 32, w_lo); // 32 B aligned! Covers bytes [0..255] (groups 0..3, g_lo = sub >> 1)
    const int2 w_hi = __ldg(reinterpret_cast<const int2*>(w_base + 256 + sub * 8)); // 8 B aligned! Covers bytes [256..319] (group 4)
    const float w_sc = __ldg(W_up_sc + row);

    pdl_wait();

    // Warps `0 .. T-1` quantize `Z_f32[t, 0..319]` in parallel into SMEM while W_up loads return from HBM!
    if (warp < T) {
        const int t = warp;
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

    const int g_lo = sub >> 1; // 0..3
    const int k_lo = sub * 8;  // 0, 8, ..., 56 (in int32 words = 0..255 bytes)
    const int k_hi = 64 + sub * 2; // 64, 66, ..., 78 (in int32 words = 256..319 bytes)

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < T) {
            int32_t id_lo = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                id_lo = __dp4a(sh_Z[t][k_lo + k], w_lo[k], id_lo);
            }
            int32_t id_hi = __dp4a(sh_Z[t][k_hi + 0], w_hi.x, 0);
            id_hi         = __dp4a(sh_Z[t][k_hi + 1], w_hi.y, id_hi);

            float dot = fmaf(static_cast<float>(id_lo), sh_Zsc[t][g_lo], static_cast<float>(id_hi) * sh_Zsc[t][4]);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);

            float contrib = 0.0f;
            if (sub == 0) {
                const float gate = sigmoid_f32(dot * w_sc);
                const float xn   = __bfloat162float(__ldg(X_norm + (static_cast<size_t>(t) * kHcStreams + s) * kHiddenSize + d));
                contrib = gate * xn;
            }
            // Sum all 4 streams (`s = 0..3` live at lanes 0, 8, 16, 24!) via 2 warp shuffles!
            contrib += __shfl_xor_sync(0xffffffffu, contrib, 8);
            contrib += __shfl_xor_sync(0xffffffffu, contrib, 16);
            if (lane == 0) {
                h_in_out[static_cast<size_t>(t) * kHiddenSize + d] = from_f32<OutT>(contrib * 0.25f);
            }
        }
    }
    pdl_trigger();
}

// 3D-tc) Blackwell `T = 4..64` INT8-TC (`mma.s8.m16n8k32`) Cluster Split-K HC Down (`10240->320`) + W_inj (`10240->4`)!
//        - `BN = 8` (1 exact `n8` tile), `SK = 4` DSMEM Cluster Split-K (`__cluster_dims__(4, 1, 1)`):
//          Grid = `(40 + (HAS_INJ ? 1 : 0)) * 4` = **`164` CTAs** on 170 SMs (96.5% SM saturation at `B=8` & `T=64`!!).
//        - 1 SINGLE LAUNCH, ZERO extra HBM workspace, ZERO atomics, `diff_bits == 0`, <= 21 KB SMEM, 0 B spills, PDL!
template <int BM, bool HAS_INJ>
__global__ __cluster_dims__(4, 1, 1) __launch_bounds__(128, 3)
void hc_down_inj_int8_tc_cluster_kernel(
    const int8_t* __restrict__ X_q8,      // [T, 10240]
    const float*  __restrict__ X_g128_sc, // [T, 80]
    const int8_t* __restrict__ W_down_q8, // [320, 10240]
    const float*  __restrict__ W_down_sc, // [320]
    const int8_t* __restrict__ W_inj_q8,  // [4, 10240] (if HAS_INJ)
    const float*  __restrict__ W_inj_sc,  // [4]
    float*        __restrict__ Z_out,     // [T, 320]
    float*        __restrict__ Post_out,  // [T, 4]
    int           T
) {
    static_assert(BM == 16 || BM == 32 || BM == 64, "BM must be 16, 32, or 64");
    constexpr int BN = 8;
    constexpr int BK = 128;
    constexpr int SK = 4;
    constexpr int K_TILES_PER_SK = (kHcFlatDim / BK) / SK; // 80 / 4 = 20

    __shared__ alignas(16) int8_t sh_A[2][BM][BK];
    __shared__ alignas(16) int8_t sh_B[2][BN][BK];
    __shared__ alignas(16) float  sh_Asc[2][BM];
    __shared__ alignas(16) float  sh_dsmem[BM][BN];
    // Warp K-reduction scratch (unused for BM=64 since each warp owns a disjoint m16 slice!)
    __shared__ alignas(16) float  sh_warp[(BM == 16) ? 4 : ((BM == 32) ? 2 : 1)][(BM == 64) ? 1 : BM][BN];

    pdl_wait();
    const int sk      = static_cast<int>(blockIdx.x) & (SK - 1);
    const int n_blk   = static_cast<int>(blockIdx.x) >> 2; // 0..39 = W_down, 40 = W_inj
    const bool is_inj = HAS_INJ && (n_blk == 40);
    const int n_base  = is_inj ? 0 : (n_blk * BN);
    const int n_lim   = is_inj ? kHcStreams : kHcRank;
    const int8_t* W_q8 = is_inj ? W_inj_q8 : W_down_q8;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    // Warp layout:
    //   BM=16: 1 M-tile, 4 K-warps (ks = warp)
    //   BM=32: 2 M-tiles (wm = warp >> 1), 2 K-warps (wk = warp & 1, ks = wk*2 + 0..1)
    //   BM=64: 4 M-tiles (wm = warp), 1 K-warp (ks = 0..3)
    const int wm = (BM == 16) ? 0 : ((BM == 32) ? (warp >> 1) : warp);
    const int wk = (BM == 16) ? warp : ((BM == 32) ? (warp & 1) : 0);
    const int ar0 = wm * 16 + g;
    const int ar8 = ar0 + 8;

    float acc_f[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto issue_tile = [&](int stage, int kt) {
        const int k0 = kt * BK;
        constexpr int A_ITERS = (BM * 8) / 128; // 1, 2, or 4
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int idx   = tid + it * 128;
            const int r     = idx >> 3; // 0..BM-1
            const int c4    = idx & 7;  // 0..7
            const int c4_sw = c4 ^ (r & 7);
            cp_async_cg_16(smem_u32(&sh_A[stage][r][c4_sw * 16]),
                           X_q8 + static_cast<size_t>(r < T ? r : 0) * kHcFlatDim + k0 + c4 * 16,
                           (r < T) ? 16 : 0);
        }
        if (tid < 64) {
            const int r     = tid >> 3; // 0..7
            const int c4    = tid & 7;  // 0..7
            const int c4_sw = c4 ^ (r & 7);
            const int gn    = n_base + r;
            cp_async_cg_16(smem_u32(&sh_B[stage][r][c4_sw * 16]),
                           W_q8 + static_cast<size_t>(gn < n_lim ? gn : 0) * kHcFlatDim + k0 + c4 * 16,
                           (gn < n_lim) ? 16 : 0);
        }
        cp_async_commit();
        if (tid < BM) {
            sh_Asc[stage][tid] = (tid < T) ? __ldg(X_g128_sc + static_cast<size_t>(tid) * 80ULL + kt) : 0.0f;
        }
    };

    const int kt_beg = sk * K_TILES_PER_SK;
    issue_tile(0, kt_beg);

    for (int step = 0; step < K_TILES_PER_SK; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < K_TILES_PER_SK) {
            issue_tile(nxt, kt_beg + step + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int32_t acc_i[4] = {0, 0, 0, 0};
        constexpr int KS_STEPS = (BM == 16) ? 1 : ((BM == 32) ? 2 : 4);
        const int ks_base = (BM == 16) ? wk : ((BM == 32) ? (wk * 2) : 0);

        #pragma unroll
        for (int s_i = 0; s_i < KS_STEPS; ++s_i) {
            const int ks    = ks_base + s_i;
            const int c4_lo = ks * 2;
            const int c4_hi = ks * 2 + 1;
            uint32_t a_frag[4];
            a_frag[0] = *reinterpret_cast<const uint32_t*>(&sh_A[cur][ar0][(c4_lo ^ (ar0 & 7)) * 16 + t * 4]);
            a_frag[1] = *reinterpret_cast<const uint32_t*>(&sh_A[cur][ar8][(c4_lo ^ (ar8 & 7)) * 16 + t * 4]);
            a_frag[2] = *reinterpret_cast<const uint32_t*>(&sh_A[cur][ar0][(c4_hi ^ (ar0 & 7)) * 16 + t * 4]);
            a_frag[3] = *reinterpret_cast<const uint32_t*>(&sh_A[cur][ar8][(c4_hi ^ (ar8 & 7)) * 16 + t * 4]);
            uint32_t b_frag[2];
            b_frag[0] = *reinterpret_cast<const uint32_t*>(&sh_B[cur][g][(c4_lo ^ (g & 7)) * 16 + t * 4]);
            b_frag[1] = *reinterpret_cast<const uint32_t*>(&sh_B[cur][g][(c4_hi ^ (g & 7)) * 16 + t * 4]);
            mma_s8_m16n8k32_s32(acc_i, a_frag, b_frag);
        }

        const float sc0 = sh_Asc[cur][ar0];
        const float sc8 = sh_Asc[cur][ar8];
        acc_f[0] = fmaf(static_cast<float>(acc_i[0]), sc0, acc_f[0]);
        acc_f[1] = fmaf(static_cast<float>(acc_i[1]), sc0, acc_f[1]);
        acc_f[2] = fmaf(static_cast<float>(acc_i[2]), sc8, acc_f[2]);
        acc_f[3] = fmaf(static_cast<float>(acc_i[3]), sc8, acc_f[3]);
        __syncthreads();
    }
    cp_async_wait<0>();

    // Stage CTA partial sums into `sh_dsmem[BM][8]`
    if constexpr (BM == 64) {
        sh_dsmem[ar0][t * 2 + 0] = acc_f[0];
        sh_dsmem[ar0][t * 2 + 1] = acc_f[1];
        sh_dsmem[ar8][t * 2 + 0] = acc_f[2];
        sh_dsmem[ar8][t * 2 + 1] = acc_f[3];
    } else {
        sh_warp[wk][ar0][t * 2 + 0] = acc_f[0];
        sh_warp[wk][ar0][t * 2 + 1] = acc_f[1];
        sh_warp[wk][ar8][t * 2 + 0] = acc_f[2];
        sh_warp[wk][ar8][t * 2 + 1] = acc_f[3];
        __syncthreads();
        constexpr int N_ELEM = BM * BN;
        for (int idx = tid; idx < N_ELEM; idx += 128) {
            const int r = idx >> 3;
            const int c = idx & 7;
            if constexpr (BM == 16) {
                sh_dsmem[r][c] = (sh_warp[0][r][c] + sh_warp[1][r][c]) + (sh_warp[2][r][c] + sh_warp[3][r][c]);
            } else {
                sh_dsmem[r][c] = sh_warp[0][r][c] + sh_warp[1][r][c];
            }
        }
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
    cluster.sync();
    if (sk == 0) {
        const float* W_sc = is_inj ? W_inj_sc : W_down_sc;
        constexpr int N_ELEM = BM * BN;
        for (int idx = tid; idx < N_ELEM; idx += 128) {
            const int r = idx >> 3;
            const int c = idx & 7;
            const int gc = n_base + c;
            if (r < T && gc < n_lim) {
                float sum = sh_dsmem[r][c];
                #pragma unroll
                for (int rk = 1; rk < SK; ++rk) {
                    const float* peer = cluster.map_shared_rank(&sh_dsmem[0][0], rk);
                    sum += peer[idx];
                }
                const float ws = __ldg(W_sc + gc);
                if (is_inj) {
                    Post_out[static_cast<size_t>(r) * kHcStreams + gc] = 2.0f * sigmoid_f32(sum * ws * 0.25f);
                } else {
                    Z_out[static_cast<size_t>(r) * kHcRank + gc] = silu_f32(sum * ws * 0.25f);
                }
            }
        }
    }
    cluster.sync();
#endif
    pdl_trigger();
}

// 3E-tc) Blackwell `T = 4..64` INT8-TC (`mma.s8.m16n8k32`) Fused Z Quant + HC Up (`320 -> 4*2560`) + Sigmoid + Mean!
//        - Grid: `(320, 1)` = **`320` CTAs** (`2560 / 8`), Block: `128` threads (`4` warps = 1 warp per HC stream `s = 0..3`!).
//        - Eliminates `hc_quant_z_g64_kernel` launch even at `T=32/64`!
//        - Reads `W_up_q8` (`3.28 MB`) EXACTLY ONCE across all 170 SMs (`union` SMEM: `7.5/12.9/23.6 KB <= 48 KB`, 0 B spills!).
template <typename OutT, int BM>
__global__ __launch_bounds__(128, (BM == 64) ? 2 : 3)
void hc_up_mix_int8_tc_small_t_kernel(
    const float*         __restrict__ Z_f32,     // [T, 320] FP32
    const int8_t*        __restrict__ W_up_q8,   // [10240, 320]
    const float*         __restrict__ W_up_sc,   // [10240]
    const __nv_bfloat16* __restrict__ X_norm,    // [T, 4, 2560]
    OutT*                __restrict__ h_in_out,  // [T, 2560]
    int                  T
) {
    static_assert(BM == 16 || BM == 32 || BM == 64, "BM must be 16, 32, or 64");
    constexpr int M_TILES = BM / 16; // 1, 2, or 4

    // `sh_Z` and `sh_out` have disjoint lifetimes (separated by `__syncthreads()`), cutting BM=64 SMEM to 23.6 KB!
    __shared__ union {
        alignas(16) int32_t z[BM][81];          // stride 81 eliminates 32-bank conflicts!
        alignas(16) float   out[kHcStreams][BM][8];
    } sh_u;
    __shared__ alignas(16) float    sh_Zsc[BM][5];
    __shared__ alignas(16) uint32_t sh_B[kHcStreams][8][17]; // stride 17 eliminates bank conflicts!

    const int d_base = static_cast<int>(blockIdx.x) * 8; // 0..2552
    const int tid    = static_cast<int>(threadIdx.x);    // 0..127 (4 warps)
    const int warp   = tid >> 5;                         // 0..3 = HC stream `s`
    const int lane   = tid & 31;
    const int g      = lane >> 2;                        // 0..7 (feature offset in 0..7)
    const int tt     = lane & 3;                         // 0..3 (4 x 4B chunk in k32)
    const int s      = warp;
    const int s_off  = s * kHiddenSize;
    const int8_t* w_row_ptr = W_up_q8 + static_cast<size_t>(s_off + d_base + g) * kHcRank;

    // Prefetch W_up_q8 BEFORE `pdl_wait()` so `hc_down` tail + `Z_f32` quant hide 100% behind GDDR7 latency!
    uint4 w_all[5];
    if constexpr (BM <= 32) {
        w_all[0] = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + 0   + tt * 16));
        w_all[1] = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + 64  + tt * 16));
        w_all[2] = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + 128 + tt * 16));
        w_all[3] = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + 192 + tt * 16));
        w_all[4] = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + 256 + tt * 16));
    } else {
        w_all[0] = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + tt * 16));
    }

    pdl_wait();

    // Step 1: Cooperative in-SMEM Group-64 quantization of `Z_f32[0..T-1, 0..319]`
    for (int t = warp; t < T; t += 4) {
        const float* z_row = Z_f32 + static_cast<size_t>(t) * kHcRank;
        #pragma unroll
        for (int kg = 0; kg < 5; ++kg) {
            const int base = kg * 64 + lane * 2;
            const float2 fv = *reinterpret_cast<const float2*>(z_row + base);
            float amax = fmaxf(fabsf(fv.x), fabsf(fv.y));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
            const float inv_sc = 1.0f / sc;
            if (lane == 0) sh_Zsc[t][kg] = sc;
            const int8_t q0 = f32_to_i8_sat(fv.x * inv_sc);
            const int8_t q1 = f32_to_i8_sat(fv.y * inv_sc);
            const uint16_t pair_lo = static_cast<uint16_t>(static_cast<uint8_t>(q0)) |
                                     (static_cast<uint16_t>(static_cast<uint8_t>(q1)) << 8);
            const uint32_t pair_hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(pair_lo), 1);
            if ((lane & 1) == 0) {
                sh_u.z[t][kg * 16 + (lane >> 1)] = static_cast<int32_t>(static_cast<uint32_t>(pair_lo) | (pair_hi << 16));
            }
        }
    }
    // Zero-pad inactive rows `T..BM-1` scales so padded MMA rows stay clean
    for (int t = T + warp; t < BM; t += 4) {
        if (lane < 5) sh_Zsc[t][lane] = 0.0f;
        for (int k = lane; k < 80; k += 32) sh_u.z[t][k] = 0;
    }
    __syncthreads();

    // Step 2: Each warp `s = warp` (`0..3`) runs `mma.s8.m16n8k32` on its 8 rows of `W_up_q8[s * 2560 + d_base + 0..7]`
    float g_acc[M_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        g_acc[mi][0] = 0.0f; g_acc[mi][1] = 0.0f; g_acc[mi][2] = 0.0f; g_acc[mi][3] = 0.0f;
    }

    if constexpr (BM <= 32) {
        #pragma unroll
        for (int kg = 0; kg < 5; ++kg) {
            const uint4 wv = w_all[kg];
            sh_B[s][g][tt * 4 + 0] = wv.x;
            sh_B[s][g][tt * 4 + 1] = wv.y;
            sh_B[s][g][tt * 4 + 2] = wv.z;
            sh_B[s][g][tt * 4 + 3] = wv.w;
            __syncwarp();

            const uint32_t b0_0 = sh_B[s][g][tt];
            const uint32_t b0_1 = sh_B[s][g][4 + tt];
            const uint32_t b1_0 = sh_B[s][g][8 + tt];
            const uint32_t b1_1 = sh_B[s][g][12 + tt];
            const uint32_t b_f0[2] = {b0_0, b0_1};
            const uint32_t b_f1[2] = {b1_0, b1_1};

            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int ar0 = mi * 16 + g;
                const int ar8 = ar0 + 8;
                const int k0  = kg * 16;
                int32_t acc_i[4] = {0, 0, 0, 0};

                uint32_t a_f0[4] = {
                    static_cast<uint32_t>(sh_u.z[ar0][k0 + tt]),
                    static_cast<uint32_t>(sh_u.z[ar8][k0 + tt]),
                    static_cast<uint32_t>(sh_u.z[ar0][k0 + 4 + tt]),
                    static_cast<uint32_t>(sh_u.z[ar8][k0 + 4 + tt])
                };
                mma_s8_m16n8k32_s32(acc_i, a_f0, b_f0);

                uint32_t a_f1[4] = {
                    static_cast<uint32_t>(sh_u.z[ar0][k0 + 8 + tt]),
                    static_cast<uint32_t>(sh_u.z[ar8][k0 + 8 + tt]),
                    static_cast<uint32_t>(sh_u.z[ar0][k0 + 12 + tt]),
                    static_cast<uint32_t>(sh_u.z[ar8][k0 + 12 + tt])
                };
                mma_s8_m16n8k32_s32(acc_i, a_f1, b_f1);

                const float sc0 = sh_Zsc[ar0][kg];
                const float sc8 = sh_Zsc[ar8][kg];
                g_acc[mi][0] = fmaf(static_cast<float>(acc_i[0]), sc0, g_acc[mi][0]);
                g_acc[mi][1] = fmaf(static_cast<float>(acc_i[1]), sc0, g_acc[mi][1]);
                g_acc[mi][2] = fmaf(static_cast<float>(acc_i[2]), sc8, g_acc[mi][2]);
                g_acc[mi][3] = fmaf(static_cast<float>(acc_i[3]), sc8, g_acc[mi][3]);
            }
            __syncwarp();
        }
    } else {
        // BM == 64: `#pragma unroll 1` keeps register count <= 88 (2 CTAs/SM -> 1 single wave on 170 SMs!)
        uint4 w_cur = w_all[0];
        #pragma unroll 1
        for (int kg = 0; kg < 5; ++kg) {
            uint4 w_nxt{};
            if (kg + 1 < 5) {
                w_nxt = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + (kg + 1) * 64 + tt * 16));
            }
            sh_B[s][g][tt * 4 + 0] = w_cur.x;
            sh_B[s][g][tt * 4 + 1] = w_cur.y;
            sh_B[s][g][tt * 4 + 2] = w_cur.z;
            sh_B[s][g][tt * 4 + 3] = w_cur.w;
            __syncwarp();

            const uint32_t b_f0[2] = {sh_B[s][g][tt],     sh_B[s][g][4 + tt]};
            const uint32_t b_f1[2] = {sh_B[s][g][8 + tt], sh_B[s][g][12 + tt]};

            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int ar0 = mi * 16 + g;
                const int ar8 = ar0 + 8;
                const int k0  = kg * 16;
                int32_t acc_i[4] = {0, 0, 0, 0};

                uint32_t a_f0[4] = {
                    static_cast<uint32_t>(sh_u.z[ar0][k0 + tt]),
                    static_cast<uint32_t>(sh_u.z[ar8][k0 + tt]),
                    static_cast<uint32_t>(sh_u.z[ar0][k0 + 4 + tt]),
                    static_cast<uint32_t>(sh_u.z[ar8][k0 + 4 + tt])
                };
                mma_s8_m16n8k32_s32(acc_i, a_f0, b_f0);

                uint32_t a_f1[4] = {
                    static_cast<uint32_t>(sh_u.z[ar0][k0 + 8 + tt]),
                    static_cast<uint32_t>(sh_u.z[ar8][k0 + 8 + tt]),
                    static_cast<uint32_t>(sh_u.z[ar0][k0 + 12 + tt]),
                    static_cast<uint32_t>(sh_u.z[ar8][k0 + 12 + tt])
                };
                mma_s8_m16n8k32_s32(acc_i, a_f1, b_f1);

                const float sc0 = sh_Zsc[ar0][kg];
                const float sc8 = sh_Zsc[ar8][kg];
                g_acc[mi][0] = fmaf(static_cast<float>(acc_i[0]), sc0, g_acc[mi][0]);
                g_acc[mi][1] = fmaf(static_cast<float>(acc_i[1]), sc0, g_acc[mi][1]);
                g_acc[mi][2] = fmaf(static_cast<float>(acc_i[2]), sc8, g_acc[mi][2]);
                g_acc[mi][3] = fmaf(static_cast<float>(acc_i[3]), sc8, g_acc[mi][3]);
            }
            __syncwarp();
            w_cur = w_nxt;
        }
    }

    // All 4 warps finish reading `sh_u.z` before repurposing union as `sh_u.out`!
    __syncthreads();

    const int c0 = d_base + tt * 2;
    const float2 ws = *reinterpret_cast<const float2*>(W_up_sc + s_off + c0);
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int r0 = mi * 16 + g;
        const int r8 = r0 + 8;
        if (r0 < T) {
            const __nv_bfloat162 xn0 = *reinterpret_cast<const __nv_bfloat162*>(
                X_norm + (static_cast<size_t>(r0) * kHcStreams + s) * kHiddenSize + c0);
            const float2 xf0 = __bfloat1622float2(xn0);
            sh_u.out[s][r0][tt * 2 + 0] = sigmoid_f32(g_acc[mi][0] * ws.x) * xf0.x;
            sh_u.out[s][r0][tt * 2 + 1] = sigmoid_f32(g_acc[mi][1] * ws.y) * xf0.y;
        }
        if (r8 < T) {
            const __nv_bfloat162 xn8 = *reinterpret_cast<const __nv_bfloat162*>(
                X_norm + (static_cast<size_t>(r8) * kHcStreams + s) * kHiddenSize + c0);
            const float2 xf8 = __bfloat1622float2(xn8);
            sh_u.out[s][r8][tt * 2 + 0] = sigmoid_f32(g_acc[mi][2] * ws.x) * xf8.x;
            sh_u.out[s][r8][tt * 2 + 1] = sigmoid_f32(g_acc[mi][3] * ws.y) * xf8.y;
        }
    }
    __syncthreads();

    // Vectorized 2-element sum across streams `0..3` -> `h_in_out`
    const int n_pairs = T * 4; // 4 pairs (= 8 features) per token
    for (int p = tid; p < n_pairs; p += 128) {
        const int r  = p >> 2;
        const int c2 = (p & 3) * 2;
        const float y0 = ((sh_u.out[0][r][c2 + 0] + sh_u.out[1][r][c2 + 0]) +
                          (sh_u.out[2][r][c2 + 0] + sh_u.out[3][r][c2 + 0])) * 0.25f;
        const float y1 = ((sh_u.out[0][r][c2 + 1] + sh_u.out[1][r][c2 + 1]) +
                          (sh_u.out[2][r][c2 + 1] + sh_u.out[3][r][c2 + 1])) * 0.25f;
        OutT* dst = h_in_out + static_cast<size_t>(r) * kHiddenSize + d_base + c2;
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(y0, y1);
        } else if constexpr (std::is_same_v<OutT, __half>) {
            *reinterpret_cast<__half2*>(dst) = __floats2half2_rn(y0, y1);
        } else {
            *reinterpret_cast<float2*>(dst) = make_float2(y0, y1);
        }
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

// ============================================================================
// FAMILY 5: Flash-Next GDN (`Hk=16, Hv=48, D=128, k=4, C=10240`, Sigmoid Gate)
//   - F1-E1: Read-Only L2-Hot DFS Fork-Stack Tree Forward + One-Shot 36L Commit
//   - F1-E2: 2-Launch PDL-Bridged Fused `T=1` GDN Decode (`LDG.256/STG.256`)
//   - Shared `gdn_step_row_f32` ensures 0-ULP FP32 parity across T=1, Tree DFS, & Commit!
// ============================================================================

// Shared exact FP32 GDN recurrence step for 1 row `r` (`seg in 0..7` holds 16 elements via 2x256B layout:
// `s0, s1` = cols `[seg*8 .. seg*8+7]`, `s2, s3` = cols `[64 + seg*8 .. 64 + seg*8+7]`).
template <bool COMPUTE_Y>
__device__ __forceinline__ float gdn_step_row_f32(
    float4& s0, float4& s1, float4& s2, float4& s3,
    const float* __restrict__ sh_k,
    const float* __restrict__ sh_q,
    float alpha, float bt, float v_r, int seg
) {
    const int c_lo = seg * 8;
    const int c_hi = 64 + seg * 8;
    const float4 k0 = *reinterpret_cast<const float4*>(sh_k + c_lo + 0);
    const float4 k1 = *reinterpret_cast<const float4*>(sh_k + c_lo + 4);
    const float4 k2 = *reinterpret_cast<const float4*>(sh_k + c_hi + 0);
    const float4 k3 = *reinterpret_cast<const float4*>(sh_k + c_hi + 4);

    s0.x *= alpha; s0.y *= alpha; s0.z *= alpha; s0.w *= alpha;
    s1.x *= alpha; s1.y *= alpha; s1.z *= alpha; s1.w *= alpha;
    s2.x *= alpha; s2.y *= alpha; s2.z *= alpha; s2.w *= alpha;
    s3.x *= alpha; s3.y *= alpha; s3.z *= alpha; s3.w *= alpha;

    float pred = 0.0f;
    pred = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, fmaf(s0.w, k0.w, pred))));
    pred = fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, fmaf(s1.w, k1.w, pred))));
    pred = fmaf(s2.x, k2.x, fmaf(s2.y, k2.y, fmaf(s2.z, k2.z, fmaf(s2.w, k2.w, pred))));
    pred = fmaf(s3.x, k3.x, fmaf(s3.y, k3.y, fmaf(s3.z, k3.z, fmaf(s3.w, k3.w, pred))));
    pred += __shfl_xor_sync(0xffffffffu, pred, 4);
    pred += __shfl_xor_sync(0xffffffffu, pred, 2);
    pred += __shfl_xor_sync(0xffffffffu, pred, 1);

    const float delta = bt * (v_r - pred);
    s0.x = fmaf(delta, k0.x, s0.x); s0.y = fmaf(delta, k0.y, s0.y);
    s0.z = fmaf(delta, k0.z, s0.z); s0.w = fmaf(delta, k0.w, s0.w);
    s1.x = fmaf(delta, k1.x, s1.x); s1.y = fmaf(delta, k1.y, s1.y);
    s1.z = fmaf(delta, k1.z, s1.z); s1.w = fmaf(delta, k1.w, s1.w);
    s2.x = fmaf(delta, k2.x, s2.x); s2.y = fmaf(delta, k2.y, s2.y);
    s2.z = fmaf(delta, k2.z, s2.z); s2.w = fmaf(delta, k2.w, s2.w);
    s3.x = fmaf(delta, k3.x, s3.x); s3.y = fmaf(delta, k3.y, s3.y);
    s3.z = fmaf(delta, k3.z, s3.z); s3.w = fmaf(delta, k3.w, s3.w);

    if constexpr (COMPUTE_Y) {
        const float4 q0 = *reinterpret_cast<const float4*>(sh_q + c_lo + 0);
        const float4 q1 = *reinterpret_cast<const float4*>(sh_q + c_lo + 4);
        const float4 q2 = *reinterpret_cast<const float4*>(sh_q + c_hi + 0);
        const float4 q3 = *reinterpret_cast<const float4*>(sh_q + c_hi + 4);
        float yp = 0.0f;
        yp = fmaf(s0.x, q0.x, fmaf(s0.y, q0.y, fmaf(s0.z, q0.z, fmaf(s0.w, q0.w, yp))));
        yp = fmaf(s1.x, q1.x, fmaf(s1.y, q1.y, fmaf(s1.z, q1.z, fmaf(s1.w, q1.w, yp))));
        yp = fmaf(s2.x, q2.x, fmaf(s2.y, q2.y, fmaf(s2.z, q2.z, fmaf(s2.w, q2.w, yp))));
        yp = fmaf(s3.x, q3.x, fmaf(s3.y, q3.y, fmaf(s3.z, q3.z, fmaf(s3.w, q3.w, yp))));
        yp += __shfl_xor_sync(0xffffffffu, yp, 4);
        yp += __shfl_xor_sync(0xffffffffu, yp, 2);
        yp += __shfl_xor_sync(0xffffffffu, yp, 1);
        return yp;
    }
    return 0.0f;
}

// 5A) Read-Only Tree Causal Conv1d (`k=4`, 0-barrier `conv_tap[32][3]`) + SiLU + optional fused Q/K L2-norm + V split!
//     - Grid: `2*Hk + Hv` (`80` CTAs for Flash-Next), Block: `128` threads (`1` CTA = `1` exact `D=128` head!).
//     - 100% READ-ONLY on `conv_state [3, C_qkv]`; saves raw inputs as `StateT` into `raw_cache [T_cap, C_qkv]`.
//     - When `FUSED_SPLIT_L2 == false`: ZERO `__syncthreads()` barriers, 4-way unrolled MLP!
//     - When `FUSED_SPLIT_L2 == true`: fuses `split + Q/K L2-norm` (0 barriers on 48 V-heads, 1 barrier/4 toks on 32 Q/K-heads),
//       eliminating `fn_gdn_split_l2norm_kernel` launch & `[T, 10240]` `qkv_silu` HBM round-trip!
template <typename InT, typename ConvWT, typename StateT, bool FUSED_SPLIT_L2, int MAX_T = 16>
__global__ __launch_bounds__(128, 4)
void gdn_conv1d_silu_tree_k4_kernel(
    const InT*           __restrict__ qkv_raw,     // [T_cap, C_qkv]
    const ConvWT*        __restrict__ conv_w,      // [C_qkv, 4]
    const StateT*        __restrict__ conv_state,  // [3, C_qkv] READ-ONLY
    StateT*              __restrict__ raw_cache,   // optional [T_cap, C_qkv] saved for commit
    __nv_bfloat16*       __restrict__ qkv_silu,    // optional [T_cap, C_qkv] (used if !FUSED_SPLIT_L2)
    __nv_bfloat16*       __restrict__ Q_out,       // [T_cap, Hk, 128] (if FUSED_SPLIT_L2)
    __nv_bfloat16*       __restrict__ K_out,       // [T_cap, Hk, 128] (if FUSED_SPLIT_L2)
    __nv_bfloat16*       __restrict__ V_out,       // [T_cap, Hv, 128] (if FUSED_SPLIT_L2)
    const int32_t*       __restrict__ d_conv_tap,  // [32, 3] flattened (`t*3 + 0/1/2`)
    const int32_t*       __restrict__ d_tree_size, // optional [1] device tree size
    int T_cap, int Hk, int Hv, float q_scale
) {
    static_assert(MAX_T == 16 || MAX_T == 32, "MAX_T must be 16 or 32");
    const int tot_h = 2 * Hk + Hv;
    const int C_qkv = tot_h * kGdnD;
    const int lin_h = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x); // 0..127
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    __shared__ alignas(16) StateT sh_u[MAX_T + 3][kGdnD]; // 4,864 B (16) or 8,960 B (32)
    __shared__ alignas(16) float  sh_ss[4][4];            // 64 B for 4-token batched Q/K L2-norm

    pdl_wait();
    if (lin_h >= tot_h) {
        pdl_trigger();
        return;
    }

    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (T_eff > MAX_T) T_eff = MAX_T;
    if (T_eff <= 0) {
        pdl_trigger();
        return;
    }

    const int c = lin_h * kGdnD + tid;
    const float w0 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 0));
    const float w1 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 1));
    const float w2 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 2));
    const float w3 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 3));

    if (conv_state != nullptr) {
        sh_u[0][tid] = __ldg(conv_state + static_cast<size_t>(0) * C_qkv + c);
        sh_u[1][tid] = __ldg(conv_state + static_cast<size_t>(1) * C_qkv + c);
        sh_u[2][tid] = __ldg(conv_state + static_cast<size_t>(2) * C_qkv + c);
    } else {
        const StateT z = from_f32<StateT>(0.0f);
        sh_u[0][tid] = z; sh_u[1][tid] = z; sh_u[2][tid] = z;
    }

    const bool is_q  = (lin_h < Hk);
    const bool is_qk = (lin_h < 2 * Hk);
    const int  h_sub = is_q ? lin_h : (is_qk ? (lin_h - Hk) : (lin_h - 2 * Hk));
    const float h_sc = is_q ? q_scale : 1.0f;

    auto eval_silu_bf16 = [&](int ti, float uf) -> float {
        const int tp0 = __ldg(d_conv_tap + ti * 3 + 0) + 3; // t-1
        const int tp1 = __ldg(d_conv_tap + ti * 3 + 1) + 3; // t-2
        const int tp2 = __ldg(d_conv_tap + ti * 3 + 2) + 3; // t-3
        const float x1 = to_f32(sh_u[tp0][tid]);
        const float x2 = to_f32(sh_u[tp1][tid]);
        const float x3 = to_f32(sh_u[tp2][tid]);
        const float cv = fmaf(w0, x3, fmaf(w1, x2, fmaf(w2, x1, w3 * uf)));
        const __nv_bfloat16 sv_b = __float2bfloat16_rn(silu_f32(cv));
        if (qkv_silu != nullptr) {
            qkv_silu[static_cast<size_t>(ti) * C_qkv + c] = sv_b;
        }
        return __bfloat162float(sv_b);
    };

    int t = 0;
    for (; t + 4 <= T_eff; t += 4) {
        const float u0 = to_f32(__ldg(qkv_raw + static_cast<size_t>(t + 0) * C_qkv + c));
        const float u1 = to_f32(__ldg(qkv_raw + static_cast<size_t>(t + 1) * C_qkv + c));
        const float u2 = to_f32(__ldg(qkv_raw + static_cast<size_t>(t + 2) * C_qkv + c));
        const float u3 = to_f32(__ldg(qkv_raw + static_cast<size_t>(t + 3) * C_qkv + c));

        const StateT st0 = from_f32<StateT>(u0);
        const StateT st1 = from_f32<StateT>(u1);
        const StateT st2 = from_f32<StateT>(u2);
        const StateT st3 = from_f32<StateT>(u3);
        sh_u[3 + t + 0][tid] = st0;
        sh_u[3 + t + 1][tid] = st1;
        sh_u[3 + t + 2][tid] = st2;
        sh_u[3 + t + 3][tid] = st3;

        if (raw_cache != nullptr) {
            raw_cache[static_cast<size_t>(t + 0) * C_qkv + c] = st0;
            raw_cache[static_cast<size_t>(t + 1) * C_qkv + c] = st1;
            raw_cache[static_cast<size_t>(t + 2) * C_qkv + c] = st2;
            raw_cache[static_cast<size_t>(t + 3) * C_qkv + c] = st3;
        }

        const float y0 = eval_silu_bf16(t + 0, u0);
        const float y1 = eval_silu_bf16(t + 1, u1);
        const float y2 = eval_silu_bf16(t + 2, u2);
        const float y3 = eval_silu_bf16(t + 3, u3);

        if constexpr (FUSED_SPLIT_L2) {
            if (!is_qk) {
                V_out[(static_cast<size_t>(t + 0) * Hv + h_sub) * kGdnD + tid] = __float2bfloat16_rn(y0);
                V_out[(static_cast<size_t>(t + 1) * Hv + h_sub) * kGdnD + tid] = __float2bfloat16_rn(y1);
                V_out[(static_cast<size_t>(t + 2) * Hv + h_sub) * kGdnD + tid] = __float2bfloat16_rn(y2);
                V_out[(static_cast<size_t>(t + 3) * Hv + h_sub) * kGdnD + tid] = __float2bfloat16_rn(y3);
            } else {
                float s0 = y0 * y0, s1 = y1 * y1, s2 = y2 * y2, s3 = y3 * y3;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    s0 += __shfl_xor_sync(0xffffffffu, s0, o);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
                    s2 += __shfl_xor_sync(0xffffffffu, s2, o);
                    s3 += __shfl_xor_sync(0xffffffffu, s3, o);
                }
                if (lane == 0) {
                    sh_ss[0][warp] = s0; sh_ss[1][warp] = s1;
                    sh_ss[2][warp] = s2; sh_ss[3][warp] = s3;
                }
                __syncthreads();
                const float sc0 = rsqrtf((sh_ss[0][0] + sh_ss[0][1]) + (sh_ss[0][2] + sh_ss[0][3]) + 1e-6f) * h_sc;
                const float sc1 = rsqrtf((sh_ss[1][0] + sh_ss[1][1]) + (sh_ss[1][2] + sh_ss[1][3]) + 1e-6f) * h_sc;
                const float sc2 = rsqrtf((sh_ss[2][0] + sh_ss[2][1]) + (sh_ss[2][2] + sh_ss[2][3]) + 1e-6f) * h_sc;
                const float sc3 = rsqrtf((sh_ss[3][0] + sh_ss[3][1]) + (sh_ss[3][2] + sh_ss[3][3]) + 1e-6f) * h_sc;
                __nv_bfloat16* dst_base = is_q ? Q_out : K_out;
                dst_base[(static_cast<size_t>(t + 0) * Hk + h_sub) * kGdnD + tid] = __float2bfloat16_rn(y0 * sc0);
                dst_base[(static_cast<size_t>(t + 1) * Hk + h_sub) * kGdnD + tid] = __float2bfloat16_rn(y1 * sc1);
                dst_base[(static_cast<size_t>(t + 2) * Hk + h_sub) * kGdnD + tid] = __float2bfloat16_rn(y2 * sc2);
                dst_base[(static_cast<size_t>(t + 3) * Hk + h_sub) * kGdnD + tid] = __float2bfloat16_rn(y3 * sc3);
                __syncthreads();
            }
        }
    }
    for (; t < T_eff; ++t) {
        const float u0 = to_f32(__ldg(qkv_raw + static_cast<size_t>(t) * C_qkv + c));
        const StateT st0 = from_f32<StateT>(u0);
        sh_u[3 + t][tid] = st0;
        if (raw_cache != nullptr) raw_cache[static_cast<size_t>(t) * C_qkv + c] = st0;
        const float y0 = eval_silu_bf16(t, u0);
        if constexpr (FUSED_SPLIT_L2) {
            if (!is_qk) {
                V_out[(static_cast<size_t>(t) * Hv + h_sub) * kGdnD + tid] = __float2bfloat16_rn(y0);
            } else {
                float s0 = y0 * y0;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) s0 += __shfl_xor_sync(0xffffffffu, s0, o);
                if (lane == 0) sh_ss[0][warp] = s0;
                __syncthreads();
                const float sc0 = rsqrtf((sh_ss[0][0] + sh_ss[0][1]) + (sh_ss[0][2] + sh_ss[0][3]) + 1e-6f) * h_sc;
                __nv_bfloat16* dst_base = is_q ? Q_out : K_out;
                dst_base[(static_cast<size_t>(t) * Hk + h_sub) * kGdnD + tid] = __float2bfloat16_rn(y0 * sc0);
                __syncthreads();
            }
        }
    }
    pdl_trigger();
}

// 5B) Read-Only L2-Hot DFS Fork-Stack GDN Tree Forward (`__cluster_dims__(1, 2, 1)` -> `96` CTAs = `48` clusters, 1 WAVE!)
//     - Fits 100% in Wave 1 on RTX 5090 (96 <= 170 SMs, ZERO cluster wave tail!).
//     - Reads `S_live [Hv, 128, 128]` ONCE (`LDG.256` with `L2::evict_first` so `S_fork_stack` stays 100% L2-HOT!).
//     - Walks `dfs_order`, reloads/saves ONLY at fork nodes (`F <= 3` @ B=8 = `9 MiB` L2-hot; `F <= 7` @ B=16 = `21 MiB`!).
//     - Optional fused `ab_gate` (computes `decay`/`beta` & writes commit cache when `a_raw != nullptr`)!
//     - Fused 2-CTA DSMEM cluster per-head RMSNorm (standard `w`, NO `+1.0`) + `sigmoid(Z)` -> `Y_out` (ZERO 2nd launch!).
//     - `0-ULP` FP32 bit-exact vs sequential `T=1` `flash_next_gdn_decode_fused_t1`, ~9.6 KB SMEM, 0 B spills, PDL!
template <typename OutT, typename GateT, bool FUSE_AB_GATE, bool FUSE_NORM_GATE>
__global__ __cluster_dims__(1, 2, 1) __launch_bounds__(512, 1)
void gdn_step_tree_dfs_cluster_kernel(
    const float*         __restrict__ S_live,          // [Hv, 128, 128] READ-ONLY
    float*               __restrict__ S_fork_stack,    // [F, Hv, 128, 128] shared L2-hot scratch across 36L
    const __nv_bfloat16* __restrict__ Q,               // [T_cap, Hk, 128]
    const __nv_bfloat16* __restrict__ K,               // [T_cap, Hk, 128]
    const __nv_bfloat16* __restrict__ V,               // [T_cap, Hv, 128]
    const float*         __restrict__ decay_in,        // [T_cap, Hv] (if !FUSE_AB_GATE)
    const float*         __restrict__ beta_in,         // [T_cap, Hv] (if !FUSE_AB_GATE)
    const __half*        __restrict__ a_raw,           // [T_cap, Hv] (if FUSE_AB_GATE)
    const __half*        __restrict__ b_raw,           // [T_cap, Hv] (if FUSE_AB_GATE)
    const float*         __restrict__ A_log,           // [Hv]        (if FUSE_AB_GATE)
    const float*         __restrict__ dt_bias,         // [Hv]        (if FUSE_AB_GATE)
    float*               __restrict__ decay_cache,     // optional [T_cap, Hv] commit cache (if FUSE_AB_GATE)
    float*               __restrict__ beta_cache,      // optional [T_cap, Hv] commit cache (if FUSE_AB_GATE)
    const GateT*         __restrict__ Z_in,            // [T_cap, Hv, 128] (if FUSE_NORM_GATE)
    const float*         __restrict__ norm_w,          // [128] FP32 standard w (if FUSE_NORM_GATE)
    OutT*                __restrict__ Y_out,           // [T_cap, Hv, 128] (if FUSE_NORM_GATE)
    float*               __restrict__ Y_raw_out,       // optional [T_cap, Hv, 128] FP32
    const int32_t*       __restrict__ d_dfs_order,     // [32]
    const int8_t*        __restrict__ d_dfs_load_slot, // [32]
    const int8_t*        __restrict__ d_dfs_save_slot, // [32]
    const int32_t*       __restrict__ d_tree_size,     // optional [1]
    int T_cap, int Hk, int Hv, float eps
) {
    constexpr int DV = 64;
    const int hv    = static_cast<int>(blockIdx.x); // 0..Hv-1
    const int vblk  = static_cast<int>(blockIdx.y); // 0..1 (cluster rank!)
    const int hk    = hv / (Hv / Hk);
    const int v0    = vblk * DV;
    const int tid   = static_cast<int>(threadIdx.x); // 0..511
    const int r_loc = tid >> 3;                      // 0..63
    const int seg   = tid & 7;                       // 0..7
    const int r     = v0 + r_loc;

    __shared__ alignas(16) float   sh_q[kGdnD];                  //   512 B
    __shared__ alignas(16) float   sh_k[kGdnD];                  //   512 B
    __shared__ alignas(16) float   sh_y[kTreeMaxNodes][DV];      // 8,192 B
    __shared__ alignas(16) float   sh_ss[kTreeMaxNodes];         //   128 B (DSMEM-mapped!)
    __shared__ alignas(16) int32_t sh_ord[kTreeMaxNodes];        //   128 B
    __shared__ alignas(16) int8_t  sh_ld[kTreeMaxNodes];         //    32 B
    __shared__ alignas(16) int8_t  sh_sv[kTreeMaxNodes];         //    32 B

    // Issue S_live `LDG.256` with `L2::evict_first` BEFORE `pdl_wait()` so HBM fetch overlaps with conv1d tail!
    const size_t s_layer_stride = static_cast<size_t>(Hv) * kGdnD * kGdnD;
    const size_t s_row_off      = (static_cast<size_t>(hv) * kGdnD + r) * kGdnD;
    float4 s0, s1, s2, s3;
    ldg256_evict_f32x8(S_live + s_row_off + seg * 8,      s0, s1);
    ldg256_evict_f32x8(S_live + s_row_off + 64 + seg * 8, s2, s3);

    pdl_wait();

    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (T_eff > kTreeMaxNodes) T_eff = kTreeMaxNodes;

    if (tid < T_eff) {
        sh_ord[tid] = __ldg(d_dfs_order + tid);
        sh_ld[tid]  = __ldg(d_dfs_load_slot + tid);
        sh_sv[tid]  = __ldg(d_dfs_save_slot + tid);
    }
    const float neg_exp_a = FUSE_AB_GATE ? (-expf(__ldg(A_log + hv))) : 0.0f;
    const float dt_b      = FUSE_AB_GATE ? __ldg(dt_bias + hv)        : 0.0f;
    __syncthreads();

    for (int step = 0; step < T_eff; ++step) {
        const int node      = sh_ord[step];
        const int load_slot = static_cast<int>(sh_ld[step]);
        if (load_slot >= 0) {
            const float* fk_row = S_fork_stack + static_cast<size_t>(load_slot) * s_layer_stride + s_row_off;
            ld256_l2_f32x8(fk_row + seg * 8,      s0, s1);
            ld256_l2_f32x8(fk_row + 64 + seg * 8, s2, s3);
        }

        if (tid < kGdnD) {
            sh_q[tid] = __bfloat162float(__ldg(Q + (static_cast<size_t>(node) * Hk + hk) * kGdnD + tid));
        } else if (tid < 2 * kGdnD) {
            const int c = tid - kGdnD;
            sh_k[c] = __bfloat162float(__ldg(K + (static_cast<size_t>(node) * Hk + hk) * kGdnD + c));
        }

        float dec_val, bt;
        if constexpr (FUSE_AB_GATE) {
            const size_t nh = static_cast<size_t>(node) * Hv + hv;
            const float a = __half2float(__ldg(a_raw + nh)) + dt_b;
            dec_val = neg_exp_a * softplus_f32(a);
            bt      = sigmoid_f32(__half2float(__ldg(b_raw + nh)));
            if (vblk == 0 && tid == 0) {
                if (decay_cache != nullptr) decay_cache[nh] = dec_val;
                if (beta_cache  != nullptr) beta_cache[nh]  = bt;
            }
        } else {
            const size_t nh = static_cast<size_t>(node) * Hv + hv;
            dec_val = __ldg(decay_in + nh);
            bt      = __ldg(beta_in  + nh);
        }
        const float alpha = __expf(dec_val);
        const float v_r   = __bfloat162float(__ldg(V + (static_cast<size_t>(node) * Hv + hv) * kGdnD + r));
        __syncthreads();

        const float yp = gdn_step_row_f32<true>(s0, s1, s2, s3, sh_k, sh_q, alpha, bt, v_r, seg);

        if (seg == 0) sh_y[node][r_loc] = yp;

        const int save_slot = static_cast<int>(sh_sv[step]);
        if (save_slot >= 0) {
            float* fk_row = S_fork_stack + static_cast<size_t>(save_slot) * s_layer_stride + s_row_off;
            stg256_f32x8(fk_row + seg * 8,      s0, s1);
            stg256_f32x8(fk_row + 64 + seg * 8, s2, s3);
        }
        __syncthreads();
    }

    if (Y_raw_out != nullptr) {
        const int tot_y = T_eff * DV;
        for (int idx = tid; idx < tot_y; idx += 512) {
            const int u  = idx >> 6;
            const int vl = idx & 63;
            Y_raw_out[(static_cast<size_t>(u) * Hv + hv) * kGdnD + v0 + vl] = sh_y[u][vl];
        }
    }

    if constexpr (FUSE_NORM_GATE) {
        // 16 warps = 1 warp per node up to T=16! Each lane reduces 2 elements (`lane` & `lane + 32`).
        const int warp = tid >> 5;
        const int lane = tid & 31;
        for (int u = warp; u < T_eff; u += 16) {
            const float y0 = sh_y[u][lane];
            const float y1 = sh_y[u][lane + 32];
            float ss = fmaf(y0, y0, y1 * y1);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if (lane == 0) sh_ss[u] = ss;
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
        cluster.sync();

        const float* peer0 = cluster.map_shared_rank(sh_ss, 0);
        const float* peer1 = cluster.map_shared_rank(sh_ss, 1);

        for (int u = warp; u < T_eff; u += 16) {
            const float tot_ss = peer0[u] + peer1[u];
            const float inv    = rsqrtf(tot_ss * (1.0f / static_cast<float>(kGdnD)) + eps);
            const float gw0    = __ldg(norm_w + v0 + lane);
            const float gw1    = __ldg(norm_w + v0 + lane + 32);
            const size_t y_base = (static_cast<size_t>(u) * Hv + hv) * kGdnD + v0;
            const float zv0    = to_f32(__ldg(Z_in + y_base + lane));
            const float zv1    = to_f32(__ldg(Z_in + y_base + lane + 32));
            Y_out[y_base + lane]      = from_f32<OutT>((sh_y[u][lane]      * inv * gw0) * (1.0f / (1.0f + __expf(-zv0))));
            Y_out[y_base + lane + 32] = from_f32<OutT>((sh_y[u][lane + 32] * inv * gw1) * (1.0f / (1.0f + __expf(-zv1))));
        }
        cluster.sync();
#endif
    }
    pdl_trigger();
}

// 5C) One-Shot All-36-Layers GDN Winning-Path Commit (`S_all` + `conv_all` in ONE single launch!)
//     - Grid: `dim3(Hv * 4, n_gdn_layers)` = `6,912` CTAs for 36L -> 100% GPU occupancy!
//     - Uses `LDG.256 / STG.256` & exact `gdn_step_row_f32<false>` -> `0-ULP` FP32 match with Tree DFS & T=1!
//     - Supports both Tree `win_path` AND Linear (`win_path == nullptr`) commit; `host_n_commit < 0` reads `*d_n_commit`.
template <typename StateT = __nv_bfloat16>
__global__ __launch_bounds__(256, 2)
void gdn_commit_tree_all_layers_kernel(
    float*               __restrict__ S_all,       // [n_gdn, Hv, 128, 128]
    StateT*              __restrict__ conv_all,    // optional [n_gdn, 3, C_qkv]
    const __nv_bfloat16* __restrict__ K_all,       // [n_gdn, spec_cap, Hk, 128]
    const __nv_bfloat16* __restrict__ V_all,       // [n_gdn, spec_cap, Hv, 128]
    const float*         __restrict__ decay_all,   // [n_gdn, spec_cap, Hv]
    const float*         __restrict__ beta_all,    // [n_gdn, spec_cap, Hv]
    const StateT*        __restrict__ raw_all,     // optional [n_gdn, spec_cap, C_qkv]
    const int32_t*       __restrict__ win_path,    // optional [n_commit]; nullptr => [0..n_commit-1]
    const int32_t*       __restrict__ d_n_commit,  // optional [1] device commit count
    int host_n_commit,
    int spec_cap, int Hk, int Hv, int C_qkv, int n_gdn
) {
    constexpr int DV = 32;
    const int hv_vb = static_cast<int>(blockIdx.x);
    const int g     = static_cast<int>(blockIdx.y);
    const int hv    = hv_vb >> 2;
    const int vblk  = hv_vb & 3;
    if (g >= n_gdn || hv >= Hv) return;

    pdl_wait();
    const int n_commit = (host_n_commit >= 0) ? host_n_commit : __ldg(d_n_commit);
    if (n_commit <= 0) {
        pdl_trigger();
        return;
    }

    const int hk    = hv / (Hv / Hk);
    const int v0    = vblk * DV;
    const int tid   = static_cast<int>(threadIdx.x);
    const int r_loc = tid >> 3;
    const int seg   = tid & 7;
    const int r     = v0 + r_loc;

    float* S_g = S_all + static_cast<size_t>(g) * Hv * kGdnD * kGdnD;
    const __nv_bfloat16* K_g = K_all + static_cast<size_t>(g) * spec_cap * Hk * kGdnD;
    const __nv_bfloat16* V_g = V_all + static_cast<size_t>(g) * spec_cap * Hv * kGdnD;
    const float* dec_g       = decay_all + static_cast<size_t>(g) * spec_cap * Hv;
    const float* beta_g      = beta_all  + static_cast<size_t>(g) * spec_cap * Hv;

    __shared__ alignas(16) float   sh_k[kGdnD];
    __shared__ alignas(16) int32_t sh_win[kTreeMaxNodes];
    const int nc_clamped = (n_commit > kTreeMaxNodes) ? kTreeMaxNodes : n_commit;
    if (tid < nc_clamped) {
        sh_win[tid] = (win_path != nullptr) ? __ldg(win_path + tid) : tid;
    }

    float* s_row = S_g + (static_cast<size_t>(hv) * kGdnD + r) * kGdnD;
    float4 s0, s1, s2, s3;
    ldg256_f32x8(s_row + seg * 8,      s0, s1);
    ldg256_f32x8(s_row + 64 + seg * 8, s2, s3);
    __syncthreads();

    for (int step = 0; step < n_commit; ++step) {
        const int tok = (step < kTreeMaxNodes) ? sh_win[step] : ((win_path != nullptr) ? __ldg(win_path + step) : step);
        if (tid < kGdnD) {
            sh_k[tid] = __bfloat162float(__ldg(K_g + (static_cast<size_t>(tok) * Hk + hk) * kGdnD + tid));
        }
        const float alpha = __expf(__ldg(dec_g + static_cast<size_t>(tok) * Hv + hv));
        const float bt    = __ldg(beta_g + static_cast<size_t>(tok) * Hv + hv);
        const float v_r   = __bfloat162float(__ldg(V_g + (static_cast<size_t>(tok) * Hv + hv) * kGdnD + r));
        __syncthreads();

        gdn_step_row_f32<false>(s0, s1, s2, s3, sh_k, nullptr, alpha, bt, v_r, seg);
        if (step + 1 < n_commit) __syncthreads();
    }

    stg256_f32x8(s_row + seg * 8,      s0, s1);
    stg256_f32x8(s_row + 64 + seg * 8, s2, s3);

    // Fused O(1) `conv_state` commit partitioned uniquely across all `Hv * 4 * 256` threads of layer `g`!
    if (conv_all != nullptr && raw_all != nullptr && C_qkv > 0) {
        const int layer_tid = hv_vb * 256 + tid;
        if (layer_tid < C_qkv) {
            StateT* cs = conv_all + static_cast<size_t>(g) * 3 * C_qkv;
            const StateT* rs = raw_all + static_cast<size_t>(g) * spec_cap * C_qkv;
            auto get_win = [&](int step) -> int {
                return (step < kTreeMaxNodes) ? sh_win[step] : ((win_path != nullptr) ? __ldg(win_path + step) : step);
            };
            StateT ns0, ns1, ns2;
            if (n_commit >= 3) {
                ns0 = __ldg(rs + static_cast<size_t>(get_win(n_commit - 3)) * C_qkv + layer_tid);
                ns1 = __ldg(rs + static_cast<size_t>(get_win(n_commit - 2)) * C_qkv + layer_tid);
                ns2 = __ldg(rs + static_cast<size_t>(get_win(n_commit - 1)) * C_qkv + layer_tid);
            } else if (n_commit == 2) {
                ns0 = cs[static_cast<size_t>(2) * C_qkv + layer_tid];
                ns1 = __ldg(rs + static_cast<size_t>(get_win(0)) * C_qkv + layer_tid);
                ns2 = __ldg(rs + static_cast<size_t>(get_win(1)) * C_qkv + layer_tid);
            } else {
                ns0 = cs[static_cast<size_t>(1) * C_qkv + layer_tid];
                ns1 = cs[static_cast<size_t>(2) * C_qkv + layer_tid];
                ns2 = __ldg(rs + static_cast<size_t>(get_win(0)) * C_qkv + layer_tid);
            }
            cs[static_cast<size_t>(0) * C_qkv + layer_tid] = ns0;
            cs[static_cast<size_t>(1) * C_qkv + layer_tid] = ns1;
            cs[static_cast<size_t>(2) * C_qkv + layer_tid] = ns2;
        }
    }
    pdl_trigger();
}

// 5D) F1-E2: 2-Launch PDL-Bridged Fused `T=1` GDN Decode (`conv1d+silu+l2norm+ab_gate` -> `step+norm_gate`!)
//     Launch 1 (`81` CTAs x `128` thr): CTAs 0..79 run `conv1d+silu+state_update+split+Q/K L2-norm`;
//     CTA 80 runs `ab_gate` in parallel on an idle SM! Triggers PDL immediately upon writing L2-hot Q/K/V/dec/beta!
template <typename InT, typename ConvWT, typename StateT>
__global__ __launch_bounds__(128, 4)
void gdn_t1_conv_l2norm_ab_kernel(
    const InT*     __restrict__ qkv_raw,    // [C_qkv]
    const ConvWT*  __restrict__ conv_w,     // [C_qkv, 4]
    StateT*        __restrict__ conv_state, // [3, C_qkv] (updated in-place if write_state)
    const __half*  __restrict__ a_raw,      // [Hv]
    const __half*  __restrict__ b_raw,      // [Hv]
    const float*   __restrict__ A_log,      // [Hv]
    const float*   __restrict__ dt_bias,    // [Hv]
    __nv_bfloat16* __restrict__ Q_out,      // [Hk, 128]
    __nv_bfloat16* __restrict__ K_out,      // [Hk, 128]
    __nv_bfloat16* __restrict__ V_out,      // [Hv, 128]
    float*         __restrict__ decay_out,  // [Hv]
    float*         __restrict__ beta_out,   // [Hv]
    bool write_state, int Hk, int Hv, float q_scale
) {
    __shared__ float sh_ss[4];

    pdl_wait();
    const int tot_h = 2 * Hk + Hv;
    const int bx    = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x); // 0..127

    if (bx == tot_h) {
        // Parallel ab_gate CTA!
        if (tid < Hv) {
            const float a  = __half2float(__ldg(a_raw + tid)) + __ldg(dt_bias + tid);
            decay_out[tid] = -expf(__ldg(A_log + tid)) * softplus_f32(a);
            beta_out[tid]  = sigmoid_f32(__half2float(__ldg(b_raw + tid)));
        }
        pdl_trigger();
        return;
    }
    if (bx > tot_h) {
        pdl_trigger();
        return;
    }

    const int C_qkv = tot_h * kGdnD;
    const int c     = bx * kGdnD + tid;

    const float w0 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 0));
    const float w1 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 1));
    const float w2 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 2));
    const float w3 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 3));

    const StateT s0_raw = __ldg(conv_state + static_cast<size_t>(0) * C_qkv + c);
    const StateT s1_raw = __ldg(conv_state + static_cast<size_t>(1) * C_qkv + c);
    const StateT s2_raw = __ldg(conv_state + static_cast<size_t>(2) * C_qkv + c);
    const float h0 = to_f32(s0_raw);
    const float h1 = to_f32(s1_raw);
    const float h2 = to_f32(s2_raw);
    const float x0 = to_f32(__ldg(qkv_raw + c));

    if (write_state) {
        conv_state[static_cast<size_t>(0) * C_qkv + c] = s1_raw;
        conv_state[static_cast<size_t>(1) * C_qkv + c] = s2_raw;
        conv_state[static_cast<size_t>(2) * C_qkv + c] = from_f32<StateT>(x0);
    }

    const float cv = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x0)));
    const __nv_bfloat16 sv_b = __float2bfloat16_rn(silu_f32(cv));

    if (bx >= 2 * Hk) {
        const int hv = bx - 2 * Hk;
        V_out[static_cast<size_t>(hv) * kGdnD + tid] = sv_b;
        pdl_trigger();
        return;
    }

    const float sv = __bfloat162float(sv_b);
    float ss = sv * sv;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sh_ss[warp] = ss;
    __syncthreads();
    const float tot_ss = (sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3]);
    const bool is_q    = (bx < Hk);
    const float sc     = rsqrtf(tot_ss + 1e-6f) * (is_q ? q_scale : 1.0f);
    __nv_bfloat16* dst = is_q ? (Q_out + static_cast<size_t>(bx) * kGdnD)
                              : (K_out + static_cast<size_t>(bx - Hk) * kGdnD);
    dst[tid] = __float2bfloat16_rn(sv * sc);
    pdl_trigger();
}

// Launch 2 (`dim3(Hv=48, 2) = 96` CTAs, `__cluster_dims__(1, 2, 1)` -> 100% WAVE 1 on 170 SMs, ZERO wave tail!):
// Issues `2x LDG.256` on `S_live` BEFORE `pdl_wait()` (100% overlapping Launch 1 behind `S_live` HBM latency!),
// runs exact `gdn_step_row_f32<true>`, writes `S_live` via `STG.256`, and fuses 2-CTA DSMEM RMSNorm + `sigmoid(Z)`!
template <typename GateT, typename OutT, bool WRITE_STATE>
__global__ __cluster_dims__(1, 2, 1) __launch_bounds__(512, 1)
void gdn_t1_step_norm_gate_cluster_kernel(
    float*               __restrict__ S_live, // [Hv, 128, 128]
    const __nv_bfloat16* __restrict__ Q,      // [Hk, 128]
    const __nv_bfloat16* __restrict__ K,      // [Hk, 128]
    const __nv_bfloat16* __restrict__ V,      // [Hv, 128]
    const float*         __restrict__ decay,  // [Hv]
    const float*         __restrict__ beta,   // [Hv]
    const GateT*         __restrict__ Z_in,   // [Hv, 128]
    const float*         __restrict__ norm_w, // [128] standard w (NO +1.0)
    OutT*                __restrict__ Y_out,  // [Hv, 128]
    int Hk, int Hv, float eps
) {
    constexpr int DV = 64;
    const int hv    = static_cast<int>(blockIdx.x);
    const int vblk  = static_cast<int>(blockIdx.y); // 0..1 (cluster rank!)
    const int hk    = hv / (Hv / Hk);
    const int v0    = vblk * DV;
    const int tid   = static_cast<int>(threadIdx.x); // 0..511
    const int r_loc = tid >> 3;                      // 0..63
    const int seg   = tid & 7;                       // 0..7
    const int r     = v0 + r_loc;

    __shared__ alignas(16) float sh_q[kGdnD];
    __shared__ alignas(16) float sh_k[kGdnD];
    __shared__ alignas(16) float sh_y[DV];
    __shared__ alignas(16) float sh_ss;

    // Prefetch S_live (`3.0 MiB`) BEFORE `pdl_wait()` so Launch 1 (`conv1d+l2norm+ab_gate`) hides 100% behind HBM!
    float* s_row = S_live + (static_cast<size_t>(hv) * kGdnD + r) * kGdnD;
    float4 s0, s1, s2, s3;
    if constexpr (WRITE_STATE) {
        ldg256_f32x8(s_row + seg * 8,      s0, s1);
        ldg256_f32x8(s_row + 64 + seg * 8, s2, s3);
    } else {
        ldg256_evict_f32x8(s_row + seg * 8,      s0, s1);
        ldg256_evict_f32x8(s_row + 64 + seg * 8, s2, s3);
    }

    pdl_wait();

    if (tid < kGdnD) {
        sh_q[tid] = __bfloat162float(__ldg(Q + static_cast<size_t>(hk) * kGdnD + tid));
    } else if (tid < 2 * kGdnD) {
        const int c = tid - kGdnD;
        sh_k[c] = __bfloat162float(__ldg(K + static_cast<size_t>(hk) * kGdnD + c));
    }
    const float alpha = __expf(__ldg(decay + hv));
    const float bt    = __ldg(beta + hv);
    const float v_r   = __bfloat162float(__ldg(V + static_cast<size_t>(hv) * kGdnD + r));
    __syncthreads();

    const float yp = gdn_step_row_f32<true>(s0, s1, s2, s3, sh_k, sh_q, alpha, bt, v_r, seg);

    if constexpr (WRITE_STATE) {
        stg256_f32x8(s_row + seg * 8,      s0, s1);
        stg256_f32x8(s_row + 64 + seg * 8, s2, s3);
    }

    if (seg == 0) sh_y[r_loc] = yp;
    __syncthreads();

    // Identical 1-warp reduction order (`fmaf(y0, y0, y1 * y1)`) as `gdn_step_tree_dfs_cluster_kernel` -> 0-ULP bit-exact!
    if (tid < 32) {
        const float y0 = sh_y[tid];
        const float y1 = sh_y[tid + 32];
        float ss = fmaf(y0, y0, y1 * y1);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (tid == 0) sh_ss = ss;
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
    cluster.sync();

    if (tid < DV) {
        const float ss0 = *cluster.map_shared_rank(&sh_ss, 0);
        const float ss1 = *cluster.map_shared_rank(&sh_ss, 1);
        const float inv = rsqrtf((ss0 + ss1) * (1.0f / static_cast<float>(kGdnD)) + eps);
        const float gw  = __ldg(norm_w + v0 + tid);
        const size_t y_off = static_cast<size_t>(hv) * kGdnD + v0 + tid;
        const float zv  = to_f32(__ldg(Z_in + y_off));
        Y_out[y_off]    = from_f32<OutT>((sh_y[tid] * inv * gw) * (1.0f / (1.0f + __expf(-zv))));
    }
    cluster.sync();
#endif
    pdl_trigger();
}

// ============================================================================
// FAMILY 6: F1-E3 — Batched 1-Launch 12L QSA Tree Commit + 128-Split Adaptive Tree QSA Decode
// ============================================================================

// Standalone exact H256-K4V4 helpers (bit-identical to `kernels/qsa_k4v4.cuh`, zero header coupling!)
__device__ __forceinline__ int qsa_ring_slot(int lp, int tail_pages) {
    return ((tail_pages & (tail_pages - 1)) == 0) ? (lp & (tail_pages - 1)) : (lp % tail_pages);
}

__device__ __forceinline__ int32_t qsa_sel_tail_pid(int slot, int32_t tp0, int32_t tp1, int32_t tp2, int32_t tp3) {
    return (slot == 0) ? tp0 : ((slot == 1) ? tp1 : ((slot == 2) ? tp2 : tp3));
}

__device__ __forceinline__ void qsa_wht256_warp8(float (&v)[8], int lane, float extra_scale = 1.0f) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i],     b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i]     = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
    const float sc = 0.0625f * extra_scale;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc;
}

__device__ __forceinline__ void qsa_wht64_warp2_unscaled(float& o0, float& o1, int lane) {
    float a = o0 + o1;
    float b = o0 - o1;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, a, mask);
        const float ob = __shfl_xor_sync(0xffffffffu, b, mask);
        const bool hi = (lane & mask) != 0;
        a = hi ? (oa - a) : (a + oa);
        b = hi ? (ob - b) : (b + ob);
    }
    o0 = a; o1 = b;
}

__device__ __forceinline__ float qsa_k4v4_scale_warp8(const float (&v)[8]) {
    float amax = 0.0f, sum2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, fabsf(v[i]));
        sum2 = fmaf(v[i], v[i], sum2);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, o);
    }
    const float rms     = sqrtf(sum2 * (1.0f / 256.0f));
    const float eff_max = (amax <= 4.0f * rms) ? fminf(amax, 2.55f * rms) : amax;
    return fmaxf(eff_max * (1.0f / 7.0f), 1e-12f);
}

__device__ __forceinline__ uint32_t qsa_pack8_s4_interleaved(const float (&v)[8], float inv_sc) {
    const uint32_t u0 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[0] * inv_sc))) + 8);
    const uint32_t u1 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[1] * inv_sc))) + 8);
    const uint32_t u2 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[2] * inv_sc))) + 8);
    const uint32_t u3 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[3] * inv_sc))) + 8);
    const uint32_t u4 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[4] * inv_sc))) + 8);
    const uint32_t u5 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[5] * inv_sc))) + 8);
    const uint32_t u6 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[6] * inv_sc))) + 8);
    const uint32_t u7 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[7] * inv_sc))) + 8);
    return (u0) | (u2 << 4) | (u4 << 8) | (u6 << 12) | (u1 << 16) | (u3 << 20) | (u5 << 24) | (u7 << 28);
}

__device__ __forceinline__ void qsa_quantize_store_k4v4_d256(
    float (&kf)[8], float (&vf)[8], int lane,
    uint8_t* __restrict__ KV_pages_k4v4, float* __restrict__ KV_pages_sc,
    int phys_page, int hkv, int Hkv, int blk_in_page, int tok_in_blk
) {
    qsa_wht256_warp8(kf, lane);
    qsa_wht256_warp8(vf, lane);
    const float ksc = qsa_k4v4_scale_warp8(kf);
    const float vsc = qsa_k4v4_scale_warp8(vf);
    const uint32_t k_u4 = qsa_pack8_s4_interleaved(kf, 1.0f / ksc);
    const uint32_t v_u4 = qsa_pack8_s4_interleaved(vf, 1.0f / vsc);
    const size_t blk_idx = (static_cast<size_t>(phys_page) * Hkv + hkv) * kQsaBlocksPerPage + blk_in_page;
    uint32_t* blk_u32 = reinterpret_cast<uint32_t*>(KV_pages_k4v4) + blk_idx * 256ULL;
    blk_u32[tok_in_blk * 32 + lane]       = k_u4;
    blk_u32[128 + tok_in_blk * 32 + lane] = v_u4;
    if (lane == 0) {
        KV_pages_sc[blk_idx * 8 + tok_in_blk]     = ksc;
        KV_pages_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
    }
}

__device__ __forceinline__ void qsa_prepare_q_k4v4_d256(
    const __nv_bfloat16* __restrict__ q_ptr, int lane, float scale_log2e,
    int32_t& q8_a, int32_t& q8_b, int32_t& q_bias, float& q_sc_scaled2
) {
    float qf[8];
    load8_f32(q_ptr, qf);
    qsa_wht256_warp8(qf, lane);
    float qamax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) qamax = fmaxf(qamax, fabsf(qf[i]));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) qamax = fmaxf(qamax, __shfl_xor_sync(0xffffffffu, qamax, o));
    const float q_sc  = fmaxf(qamax * (1.0f / 127.0f), 1e-12f);
    const float q_inv = 1.0f / q_sc;
    q_sc_scaled2 = q_sc * scale_log2e;
    const int i0 = max(-127, min(127, __float2int_rn(qf[0] * q_inv)));
    const int i1 = max(-127, min(127, __float2int_rn(qf[1] * q_inv)));
    const int i2 = max(-127, min(127, __float2int_rn(qf[2] * q_inv)));
    const int i3 = max(-127, min(127, __float2int_rn(qf[3] * q_inv)));
    const int i4 = max(-127, min(127, __float2int_rn(qf[4] * q_inv)));
    const int i5 = max(-127, min(127, __float2int_rn(qf[5] * q_inv)));
    const int i6 = max(-127, min(127, __float2int_rn(qf[6] * q_inv)));
    const int i7 = max(-127, min(127, __float2int_rn(qf[7] * q_inv)));
    q8_a = static_cast<int32_t>((i0 & 0xFF) | ((i4 & 0xFF) << 8) | ((i1 & 0xFF) << 16) | ((i5 & 0xFF) << 24));
    q8_b = static_cast<int32_t>((i2 & 0xFF) | ((i6 & 0xFF) << 8) | ((i3 & 0xFF) << 16) | ((i7 & 0xFF) << 24));
    int32_t q_sum = (i0 + i1 + i2 + i3) + (i4 + i5 + i6 + i7);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) q_sum += __shfl_xor_sync(0xffffffffu, q_sum, o);
    q_bias = q_sum << 3;
}

__device__ __forceinline__ void qsa_k4v4_block_step_d256(
    const uint32_t* __restrict__ KV_pages_k4v4, const float* __restrict__ KV_pages_sc,
    int page_id, int blk_in_page, int hkv, int Hkv, int kv_base_pos, int causal_len, int lane,
    int32_t q8_a, int32_t q8_b, int32_t q_bias, float q_sc_scaled2,
    float (&o8)[8], float& m_i, float& l_i
) {
    const size_t blk_idx    = (static_cast<size_t>(page_id) * Hkv + hkv) * kQsaBlocksPerPage + blk_in_page;
    const uint32_t* blk_u32 = KV_pages_k4v4 + blk_idx * 256ULL;
    const float* sc_ptr     = KV_pages_sc + blk_idx * 8ULL;
    const float4 k_sc4      = __ldg(reinterpret_cast<const float4*>(sc_ptr));
    const float4 v_sc4      = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));

    const uint32_t v0 = __ldg(blk_u32 + 128 + lane);
    const uint32_t v1 = __ldg(blk_u32 + 160 + lane);
    const uint32_t v2 = __ldg(blk_u32 + 192 + lane);
    const uint32_t v3 = __ldg(blk_u32 + 224 + lane);

    float w0, w1, w2, w3, m_new, exp_old;
    if (kv_base_pos + 3 < causal_len) {
        const uint32_t k0 = __ldg(blk_u32 +  0 + lane);
        const uint32_t k1 = __ldg(blk_u32 + 32 + lane);
        const uint32_t k2 = __ldg(blk_u32 + 64 + lane);
        const uint32_t k3 = __ldg(blk_u32 + 96 + lane);
        int32_t id0 = __dp4a(q8_b, static_cast<int32_t>((k0 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k0 & 0x0F0F0F0Fu), 0));
        int32_t id1 = __dp4a(q8_b, static_cast<int32_t>((k1 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k1 & 0x0F0F0F0Fu), 0));
        int32_t id2 = __dp4a(q8_b, static_cast<int32_t>((k2 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k2 & 0x0F0F0F0Fu), 0));
        int32_t id3 = __dp4a(q8_b, static_cast<int32_t>((k3 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k3 & 0x0F0F0F0Fu), 0));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            id0 += __shfl_xor_sync(0xffffffffu, id0, o);
            id1 += __shfl_xor_sync(0xffffffffu, id1, o);
            id2 += __shfl_xor_sync(0xffffffffu, id2, o);
            id3 += __shfl_xor_sync(0xffffffffu, id3, o);
        }
        const float d0 = static_cast<float>(id0 - q_bias) * (q_sc_scaled2 * k_sc4.x);
        const float d1 = static_cast<float>(id1 - q_bias) * (q_sc_scaled2 * k_sc4.y);
        const float d2 = static_cast<float>(id2 - q_bias) * (q_sc_scaled2 * k_sc4.z);
        const float d3 = static_cast<float>(id3 - q_bias) * (q_sc_scaled2 * k_sc4.w);
        const float m_blk = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
        m_new   = fmaxf(m_i, m_blk);
        exp_old = (l_i > 0.0f) ? ex2_approx_f32(m_i - m_new) : 0.0f;
        w0 = ex2_approx_f32(d0 - m_new); w1 = ex2_approx_f32(d1 - m_new);
        w2 = ex2_approx_f32(d2 - m_new); w3 = ex2_approx_f32(d3 - m_new);
    } else {
        float d0 = -1e30f, d1 = -1e30f, d2 = -1e30f, d3 = -1e30f;
        if (kv_base_pos + 0 < causal_len) {
            const uint32_t k0 = __ldg(blk_u32 + 0 + lane);
            int32_t id = __dp4a(q8_b, static_cast<int32_t>((k0 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k0 & 0x0F0F0F0Fu), 0));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) id += __shfl_xor_sync(0xffffffffu, id, o);
            d0 = static_cast<float>(id - q_bias) * (q_sc_scaled2 * k_sc4.x);
        }
        if (kv_base_pos + 1 < causal_len) {
            const uint32_t k1 = __ldg(blk_u32 + 32 + lane);
            int32_t id = __dp4a(q8_b, static_cast<int32_t>((k1 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k1 & 0x0F0F0F0Fu), 0));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) id += __shfl_xor_sync(0xffffffffu, id, o);
            d1 = static_cast<float>(id - q_bias) * (q_sc_scaled2 * k_sc4.y);
        }
        if (kv_base_pos + 2 < causal_len) {
            const uint32_t k2 = __ldg(blk_u32 + 64 + lane);
            int32_t id = __dp4a(q8_b, static_cast<int32_t>((k2 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k2 & 0x0F0F0F0Fu), 0));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) id += __shfl_xor_sync(0xffffffffu, id, o);
            d2 = static_cast<float>(id - q_bias) * (q_sc_scaled2 * k_sc4.z);
        }
        if (kv_base_pos + 3 < causal_len) {
            const uint32_t k3 = __ldg(blk_u32 + 96 + lane);
            int32_t id = __dp4a(q8_b, static_cast<int32_t>((k3 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k3 & 0x0F0F0F0Fu), 0));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) id += __shfl_xor_sync(0xffffffffu, id, o);
            d3 = static_cast<float>(id - q_bias) * (q_sc_scaled2 * k_sc4.w);
        }
        const float m_blk = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
        m_new   = fmaxf(m_i, m_blk);
        exp_old = (l_i > 0.0f) ? ex2_approx_f32(m_i - m_new) : 0.0f;
        w0 = (kv_base_pos + 0 < causal_len) ? ex2_approx_f32(d0 - m_new) : 0.0f;
        w1 = (kv_base_pos + 1 < causal_len) ? ex2_approx_f32(d1 - m_new) : 0.0f;
        w2 = (kv_base_pos + 2 < causal_len) ? ex2_approx_f32(d2 - m_new) : 0.0f;
        w3 = (kv_base_pos + 3 < causal_len) ? ex2_approx_f32(d3 - m_new) : 0.0f;
    }

    const float we0 = w0 * v_sc4.x, we1 = w1 * v_sc4.y, we2 = w2 * v_sc4.z, we3 = w3 * v_sc4.w;
    const float bias_blk = -8.0f * ((we0 + we1) + (we2 + we3));
    #pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] = fmaf(o8[i], exp_old, bias_blk);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        constexpr int sh_tbl[8] = {0, 16, 4, 20, 8, 24, 12, 28};
        const int sh = sh_tbl[p];
        float acc = fmaf(we0, static_cast<float>((v0 >> sh) & 0xFu), o8[p]);
        acc       = fmaf(we1, static_cast<float>((v1 >> sh) & 0xFu), acc);
        acc       = fmaf(we2, static_cast<float>((v2 >> sh) & 0xFu), acc);
        o8[p]     = fmaf(we3, static_cast<float>((v3 >> sh) & 0xFu), acc);
    }
    l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
    m_i = m_new;
}

template <typename TailT>
struct QsaPackedQ4 {
    using Vec2 = typename std::conditional<std::is_same_v<TailT, __half>, __half2, __nv_bfloat162>::type;
    Vec2 v[4];
};

template <typename TailT>
__device__ __forceinline__ QsaPackedQ4<TailT> qsa_load_packed_q4(const __nv_bfloat16* __restrict__ q_ptr, float scale_log2e) {
    float qf[8];
    load8_f32(q_ptr, qf);
    QsaPackedQ4<TailT> out;
    if constexpr (std::is_same_v<TailT, __half>) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) out.v[p] = __floats2half2_rn(qf[p * 2] * scale_log2e, qf[p * 2 + 1] * scale_log2e);
    } else {
        #pragma unroll
        for (int p = 0; p < 4; ++p) out.v[p] = __floats2bfloat162_rn(qf[p * 2] * scale_log2e, qf[p * 2 + 1] * scale_log2e);
    }
    return out;
}

template <typename TailT>
__device__ __forceinline__ float qsa_dot_packed_u4(const QsaPackedQ4<TailT>& pq, uint4 raw) {
    if constexpr (std::is_same_v<TailT, __half>) {
        const auto* kh2 = reinterpret_cast<const __half2*>(&raw);
        __half2 acc = __hmul2(pq.v[0], kh2[0]);
        acc = __hfma2(pq.v[1], kh2[1], acc);
        acc = __hfma2(pq.v[2], kh2[2], acc);
        acc = __hfma2(pq.v[3], kh2[3], acc);
        const float2 f = __half22float2(acc);
        return f.x + f.y;
    } else {
        const auto* kb2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        __nv_bfloat162 acc = __hmul2(pq.v[0], kb2[0]);
        acc = __hfma2(pq.v[1], kb2[1], acc);
        acc = __hfma2(pq.v[2], kb2[2], acc);
        acc = __hfma2(pq.v[3], kb2[3], acc);
        const float2 f = __bfloat1622float2(acc);
        return f.x + f.y;
    }
}

template <typename TailT>
__device__ __forceinline__ void qsa_tail_block_step_d256(
    const TailT* __restrict__ K_tail, const TailT* __restrict__ V_tail,
    int ring_slot, int blk_in_page, int hkv, int Hkv, int kv_base_pos, int causal_len, int lane,
    const QsaPackedQ4<TailT>& pq, float (&o8)[8], float& m_i, float& l_i
) {
    const int slot0 = blk_in_page << 2;
    const size_t base_off = (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kQsaPageTokens) + slot0) * 256ULL + lane * 8;
    auto accum_u4_v = [&](float w, uint4 raw) {
        if constexpr (std::is_same_v<TailT, __half>) {
            const auto* h2 = reinterpret_cast<const __half2*>(&raw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __half22float2(h2[p]);
                o8[p * 2 + 0] = fmaf(w, f.x, o8[p * 2 + 0]);
                o8[p * 2 + 1] = fmaf(w, f.y, o8[p * 2 + 1]);
            }
        } else {
            const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(b2[p]);
                o8[p * 2 + 0] = fmaf(w, f.x, o8[p * 2 + 0]);
                o8[p * 2 + 1] = fmaf(w, f.y, o8[p * 2 + 1]);
            }
        }
    };

    if (kv_base_pos + 3 < causal_len) {
        const uint4 kr0 = __ldg(reinterpret_cast<const uint4*>(K_tail + base_off + 0 * 256));
        const uint4 kr1 = __ldg(reinterpret_cast<const uint4*>(K_tail + base_off + 1 * 256));
        const uint4 kr2 = __ldg(reinterpret_cast<const uint4*>(K_tail + base_off + 2 * 256));
        const uint4 kr3 = __ldg(reinterpret_cast<const uint4*>(K_tail + base_off + 3 * 256));
        float d0 = qsa_dot_packed_u4(pq, kr0), d1 = qsa_dot_packed_u4(pq, kr1);
        float d2 = qsa_dot_packed_u4(pq, kr2), d3 = qsa_dot_packed_u4(pq, kr3);
        const uint4 vr0 = __ldg(reinterpret_cast<const uint4*>(V_tail + base_off + 0 * 256));
        const uint4 vr1 = __ldg(reinterpret_cast<const uint4*>(V_tail + base_off + 1 * 256));
        const uint4 vr2 = __ldg(reinterpret_cast<const uint4*>(V_tail + base_off + 2 * 256));
        const uint4 vr3 = __ldg(reinterpret_cast<const uint4*>(V_tail + base_off + 3 * 256));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o);
            d2 += __shfl_xor_sync(0xffffffffu, d2, o);
            d3 += __shfl_xor_sync(0xffffffffu, d3, o);
        }
        const float m_blk   = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
        const float m_new   = fmaxf(m_i, m_blk);
        const float exp_old = (l_i > 0.0f) ? ex2_approx_f32(m_i - m_new) : 0.0f;
        const float w0 = ex2_approx_f32(d0 - m_new), w1 = ex2_approx_f32(d1 - m_new);
        const float w2 = ex2_approx_f32(d2 - m_new), w3 = ex2_approx_f32(d3 - m_new);
        #pragma unroll
        for (int i = 0; i < 8; ++i) o8[i] *= exp_old;
        accum_u4_v(w0, vr0); accum_u4_v(w1, vr1); accum_u4_v(w2, vr2); accum_u4_v(w3, vr3);
        l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
        m_i = m_new;
    } else {
        const bool ok0 = (kv_base_pos + 0 < causal_len);
        const bool ok1 = (kv_base_pos + 1 < causal_len);
        const bool ok2 = (kv_base_pos + 2 < causal_len);
        const bool ok3 = (kv_base_pos + 3 < causal_len);
        float d0 = -1e30f, d1 = -1e30f, d2 = -1e30f, d3 = -1e30f;
        if (ok0) { d0 = qsa_dot_packed_u4(pq, __ldg(reinterpret_cast<const uint4*>(K_tail + base_off + 0 * 256))); for (int o=16;o>0;o>>=1) d0 += __shfl_xor_sync(0xffffffffu, d0, o); }
        if (ok1) { d1 = qsa_dot_packed_u4(pq, __ldg(reinterpret_cast<const uint4*>(K_tail + base_off + 1 * 256))); for (int o=16;o>0;o>>=1) d1 += __shfl_xor_sync(0xffffffffu, d1, o); }
        if (ok2) { d2 = qsa_dot_packed_u4(pq, __ldg(reinterpret_cast<const uint4*>(K_tail + base_off + 2 * 256))); for (int o=16;o>0;o>>=1) d2 += __shfl_xor_sync(0xffffffffu, d2, o); }
        if (ok3) { d3 = qsa_dot_packed_u4(pq, __ldg(reinterpret_cast<const uint4*>(K_tail + base_off + 3 * 256))); for (int o=16;o>0;o>>=1) d3 += __shfl_xor_sync(0xffffffffu, d3, o); }
        const float m_blk   = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
        const float m_new   = fmaxf(m_i, m_blk);
        const float exp_old = (l_i > 0.0f) ? ex2_approx_f32(m_i - m_new) : 0.0f;
        const float w0 = ok0 ? ex2_approx_f32(d0 - m_new) : 0.0f;
        const float w1 = ok1 ? ex2_approx_f32(d1 - m_new) : 0.0f;
        const float w2 = ok2 ? ex2_approx_f32(d2 - m_new) : 0.0f;
        const float w3 = ok3 ? ex2_approx_f32(d3 - m_new) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) o8[i] *= exp_old;
        if (ok0) accum_u4_v(w0, __ldg(reinterpret_cast<const uint4*>(V_tail + base_off + 0 * 256)));
        if (ok1) accum_u4_v(w1, __ldg(reinterpret_cast<const uint4*>(V_tail + base_off + 1 * 256)));
        if (ok2) accum_u4_v(w2, __ldg(reinterpret_cast<const uint4*>(V_tail + base_off + 2 * 256)));
        if (ok3) accum_u4_v(w3, __ldg(reinterpret_cast<const uint4*>(V_tail + base_off + 3 * 256)));
        l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
        m_i = m_new;
    }
}

// 6A) One-Shot Batched 12L QSA Tree Commit Kernel (`dim3(n_qsa_layers)`, `256` threads = 8 warps/CTA, PDL!):
//     Replaces 36-48 serial per-layer launches (`gather_commit` + `flush` + `tail_scatter` + `idx_pool`) with 1 launch (<5 us!).
template <bool ADD_ONE, bool ROUND_MEAN_F16>
__global__ __launch_bounds__(256, 2)
void qsa_compact_tree_all_layers_kernel(
    const QsaTreeLayerDesc* __restrict__ layers,         // [n_qsa_layers]
    const int32_t*          __restrict__ page_table,     // [max_pages]
    const int32_t*          __restrict__ d_win_path,     // [n_commit]
    const int32_t*          __restrict__ d_n_commit,     // optional [1]
    const int32_t*          __restrict__ d_pre_anchor,   // optional [1] pre-commit anchor pos P
    int n_qsa_layers, int Hkv, int tail_pages, int max_idx_blocks, int raw_ring_mask,
    float rope_theta, float eps, int host_n_commit, int host_pre_anchor
) {
    const int q    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    if (q >= n_qsa_layers) return;

    pdl_wait();
    int nc = (d_n_commit != nullptr) ? __ldg(d_n_commit) : host_n_commit;
    if (nc > kTreeMaxNodes) nc = kTreeMaxNodes;
    if (nc <= 0) {
        pdl_trigger();
        return;
    }
    const int P = (d_pre_anchor != nullptr) ? __ldg(d_pre_anchor) : host_pre_anchor;
    if (P < 0) {
        pdl_trigger();
        return;
    }

    __shared__ int32_t sh_win[kTreeMaxNodes];
    if (tid < nc) sh_win[tid] = __ldg(d_win_path + tid);
    __syncthreads();

    const QsaTreeLayerDesc L = layers[q];

    auto flush_tail_slot = [&](int ring_slot, int old_lp) {
        const int dst_phys = __ldg(page_table + old_lp);
        if (dst_phys < 0 || L.KV_pages_k4v4 == nullptr || L.KV_pages_sc == nullptr) return;
        const int total_tok = kQsaPageTokens * Hkv; // 512 * 2 = 1024
        for (int idx = warp; idx < total_tok; idx += 8) {
            const int hkv        = idx / kQsaPageTokens;
            const int slot_tok   = idx - hkv * kQsaPageTokens;
            const int blk_in_pg  = slot_tok >> 2;
            const int tok_in_blk = slot_tok & 3;
            const size_t t_off = (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kQsaPageTokens) + slot_tok) * 256ULL + lane * 8;
            float kf[8], vf[8];
            load8_f32(L.K_tail + t_off, kf);
            load8_f32(L.V_tail + t_off, vf);
            qsa_quantize_store_k4v4_d256(kf, vf, lane, L.KV_pages_k4v4, L.KV_pages_sc, dst_phys, hkv, Hkv, blk_in_pg, tok_in_blk);
        }
    };

    auto scatter_tail_range = [&](int lp_filter_mode, int max_lp) {
        // lp_filter_mode: 0 = all, 1 = only lp < max_lp, 2 = only lp == max_lp
        const int total_pairs = nc * Hkv;
        for (int idx = warp; idx < total_pairs; idx += 8) {
            const int k   = idx / Hkv;
            const int hkv = idx - k * Hkv;
            const int pos = P + k;
            const int lp  = pos >> 9;
            if (lp_filter_mode == 1 && lp >= max_lp) continue;
            if (lp_filter_mode == 2 && lp <  max_lp) continue;
            const int u    = sh_win[k];
            const int slot = qsa_ring_slot(lp, tail_pages);
            const int stok = pos & 511;
            const size_t src_off = (static_cast<size_t>(u) * Hkv + hkv) * 256ULL + lane * 8;
            const size_t dst_off = (((static_cast<size_t>(slot) * Hkv + hkv) * kQsaPageTokens) + stok) * 256ULL + lane * 8;
            float kf[8], vf[8];
            load8_f32(L.K_tree_spec + src_off, kf);
            load8_f32(L.V_tree_spec + src_off, vf);
            store8_from_f32(L.K_tail + dst_off, kf);
            store8_from_f32(L.V_tail + dst_off, vf);
            if (lp_filter_mode != 1 && hkv == 0 && lane == 0) {
                L.tail_page_ids[slot] = lp;
            }
        }
    };

    // Step 1: K4V4 + Rolling FP16 Tail commit
    if (L.K_tree_spec != nullptr && L.V_tree_spec != nullptr) {
        if (tail_pages > 0 && L.K_tail != nullptr && L.V_tail != nullptr && L.tail_page_ids != nullptr) {
            const int min_lp = P >> 9;
            const int max_lp = (P + nc - 1) >> 9;
            const int rslot  = qsa_ring_slot(max_lp, tail_pages);
            const int old_lp = __ldg(L.tail_page_ids + rslot);
            if (tail_pages == 1 && min_lp < max_lp) {
                scatter_tail_range(1, max_lp);
                __syncthreads();
                if (old_lp >= 0 && old_lp < max_lp) {
                    flush_tail_slot(rslot, old_lp);
                    __syncthreads();
                }
                scatter_tail_range(2, max_lp);
            } else {
                if (old_lp >= 0 && old_lp < max_lp) {
                    flush_tail_slot(rslot, old_lp);
                    __syncthreads();
                }
                scatter_tail_range(0, max_lp);
            }
        } else if (L.KV_pages_k4v4 != nullptr && L.KV_pages_sc != nullptr) {
            const int total_pairs = nc * Hkv;
            for (int idx = warp; idx < total_pairs; idx += 8) {
                const int k    = idx / Hkv;
                const int hkv  = idx - k * Hkv;
                const int pos  = P + k;
                const int u    = sh_win[k];
                const int phys = __ldg(page_table + (pos >> 9));
                if (phys < 0) continue;
                const size_t src_off = (static_cast<size_t>(u) * Hkv + hkv) * 256ULL + lane * 8;
                float kf[8], vf[8];
                load8_f32(L.K_tree_spec + src_off, kf);
                load8_f32(L.V_tree_spec + src_off, vf);
                qsa_quantize_store_k4v4_d256(kf, vf, lane, L.KV_pages_k4v4, L.KV_pages_sc, phys, hkv, Hkv, (pos & 511) >> 2, pos & 3);
            }
        }
    }

    // Step 2: Indexer `k_raw_cache` scatter (128 FP32/tok)
    if (L.idx_raw_tree != nullptr && L.k_raw_cache != nullptr) {
        const int total_f4 = nc * 32; // 32 float4 per token (= 128 FP32)
        for (int idx = tid; idx < total_f4; idx += 256) {
            const int k  = idx >> 5;
            const int d4 = idx & 31;
            const int u  = sh_win[k];
            const int ring_slot = (P + k) & raw_ring_mask;
            reinterpret_cast<float4*>(L.k_raw_cache + static_cast<size_t>(ring_slot) * kIdxHeadDim)[d4] =
                __ldg(reinterpret_cast<const float4*>(L.idx_raw_tree + static_cast<size_t>(u) * kIdxHeadDim) + d4);
        }
        __syncthreads();

        // Step 3: Pool any newly completed 4-token Indexer blocks `[P >> 2 .. (P + nc) >> 2)`!
        if (L.k_blk_i8x4 != nullptr && L.k_blk_sc != nullptr && L.idx_k_norm_w != nullptr) {
            const int blk_beg = P >> 2;
            const int blk_end = (P + nc) >> 2;
            const int n_blks  = blk_end - blk_beg;
            for (int bi = warp; bi < n_blks; bi += 8) {
                const int b = blk_beg + bi;
                if (b < 0 || b >= max_idx_blocks) continue;
                const int p0 = b * 4;
                const int d0 = lane * 4;
                float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int rslot = (p0 + j) & raw_ring_mask;
                    const float4 rv = *reinterpret_cast<const float4*>(L.k_raw_cache + static_cast<size_t>(rslot) * kIdxHeadDim + d0);
                    acc.x += rv.x; acc.y += rv.y; acc.z += rv.z; acc.w += rv.w;
                }
                float v[4] = {acc.x * 0.25f, acc.y * 0.25f, acc.z * 0.25f, acc.w * 0.25f};
                if constexpr (ROUND_MEAN_F16) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) v[i] = __half2float(__float2half_rn(v[i]));
                }
                float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                const float inv = rsqrtf(ss * (1.0f / static_cast<float>(kIdxHeadDim)) + eps);
                const float4 gw = __ldg(reinterpret_cast<const float4*>(L.idx_k_norm_w + d0));
                v[0] *= inv * (ADD_ONE ? (1.0f + gw.x) : gw.x);
                v[1] *= inv * (ADD_ONE ? (1.0f + gw.y) : gw.y);
                v[2] *= inv * (ADD_ONE ? (1.0f + gw.z) : gw.z);
                v[3] *= inv * (ADD_ONE ? (1.0f + gw.w) : gw.w);

                const bool is_lo     = (lane < 8);
                const int  pair_base = (lane & 7) * 4;
                const double pos_d   = static_cast<double>(p0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float partner = __shfl_xor_sync(0xffffffffu, v[i], 8);
                    if (lane < 16) {
                        const double inv_f = inv_freq_nrot64_f64(pair_base + i, rope_theta);
                        float sv, cv;
                        rope_sincos_f32(pos_d, inv_f, sv, cv);
                        v[i] = is_lo ? fmaf(v[i], cv, -partner * sv) : fmaf(v[i], cv, partner * sv);
                    }
                }
                float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float sc     = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
                const float inv_sc = 1.0f / sc;
                L.k_blk_i8x4[static_cast<size_t>(b) * 32ULL + lane] = pack_i8x4(
                    f32_to_i8_sat(v[0] * inv_sc), f32_to_i8_sat(v[1] * inv_sc),
                    f32_to_i8_sat(v[2] * inv_sc), f32_to_i8_sat(v[3] * inv_sc));
                if (lane == 0) L.k_blk_sc[b] = sc;
            }
        }
    }
    pdl_trigger();
}

// 6B) 128-Split Adaptive Tree QSA Decode (`K4V4 History + Rolling FP16/BF16 Tail + ancestor_mask` -> unified H256 space!)
//     - `384` threads (`12` warps = exact `gqa=12`, ZERO wasted warps!), `0` barriers, `0 B` SMEM, `0 B` spills, `2` CTAs/SM!
//     - Hardware L1 broadcast shares 1 K4V4/Tail read across all 12 Q-heads with ZERO `__syncthreads()` stalls!
//     - Up to `128` adaptive splits saturate all 170 SMs (`eff_splits = clamp(S_splits, 1, (n_blks + 1)/2)`).
//     - Split 0 also attends active tree ancestors `v in ancestor_mask[u]` from BF16 `K_tree_cur / V_tree_cur`,
//       rotates into H256 space ONCE, and merges cleanly into `part_m / part_l / part_o`!
template <typename TailT = __half>
__global__ __launch_bounds__(384, 2)
void qsa_tree_decode_split_kernel(
    const __nv_bfloat16* __restrict__ Q,              // [T_cap, Hq, 256]
    const __nv_bfloat16* __restrict__ K_tree_cur,     // [T_cap, Hkv, 256]
    const __nv_bfloat16* __restrict__ V_tree_cur,     // [T_cap, Hkv, 256]
    const uint32_t*      __restrict__ KV_pages_k4v4,  // [P, Hkv, 128, 256] u32
    const float*         __restrict__ KV_pages_sc,    // [P, Hkv, 128, 8]
    const TailT*         __restrict__ K_tail,         // [tail_pages, Hkv, 512, 256]
    const TailT*         __restrict__ V_tail,         // [tail_pages, Hkv, 512, 256]
    const int32_t*       __restrict__ tail_page_ids,  // [tail_pages]
    int tail_pages,
    const int32_t*       __restrict__ page_table,     // [max_pages]
    const int32_t*       __restrict__ d_anchor_pos,   // [1] scalar `past_len`
    const uint32_t*      __restrict__ ancestor_mask,  // [T_cap] bit v set iff v is ancestor of u (incl u)
    const int32_t*       __restrict__ d_tree_size,    // optional [1] device tree size
    const int32_t*       __restrict__ sparse_blocks,  // optional [T_cap, n_sparse_blocks]
    int n_sparse_blocks,
    float*               __restrict__ part_m,         // [T_cap, Hq, S_splits]
    float*               __restrict__ part_l,         // [T_cap, Hq, S_splits]
    float*               __restrict__ part_o,         // [T_cap, Hq, S_splits, 256] (in H256 space)
    int T_cap, int Hq, int Hkv, float scale, int S_splits
) {
    constexpr float kLog2e = 1.44269504088896340736f;
    constexpr float kLn2   = 0.69314718055994530942f;

    pdl_wait();
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa <= 12) ? 1 : ((gqa + 7) >> 3);
    const int lin_x    = static_cast<int>(blockIdx.x);
    const int sp       = (n_hq_grp == 1) ? lin_x : (lin_x / n_hq_grp);
    const int hq_grp   = (n_hq_grp == 1) ? 0     : (lin_x - sp * n_hq_grp);
    const int hkv      = static_cast<int>(blockIdx.y);
    const int u        = static_cast<int>(blockIdx.z);
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int hq_sub0  = (n_hq_grp == 1) ? 0   : (hq_grp * 8);
    const int hq_cnt   = (n_hq_grp == 1) ? gqa : min(8, gqa - hq_sub0);
    if (u >= T_cap || hkv >= Hkv || warp >= hq_cnt || sp >= S_splits) {
        pdl_trigger();
        return;
    }

    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    const int hq        = hkv * gqa + hq_sub0 + warp;
    const size_t sp_idx = (static_cast<size_t>(u) * Hq + hq) * S_splits + sp;

    if (u >= T_eff) {
        if (lane == 0) { part_m[sp_idx] = -1e30f; part_l[sp_idx] = 0.0f; }
        pdl_trigger();
        return;
    }

    const int past_len    = __ldg(d_anchor_pos);
    const bool use_sparse = (past_len > 0) && (sparse_blocks != nullptr) && ((past_len >> 2) > kIdxBlockTopK);
    const int total_blks  = (past_len > 0) ? ((past_len + 3) >> 2) : 0;
    const int n_work_blks = use_sparse ? n_sparse_blocks : total_blks;
    const int eff_splits  = max(1, min(S_splits, (n_work_blks + 1) >> 1));

    if (sp >= eff_splits) {
        if (lane == 0) { part_m[sp_idx] = -1e30f; part_l[sp_idx] = 0.0f; }
        pdl_trigger();
        return;
    }

    const int tp_cnt  = (K_tail != nullptr && V_tail != nullptr && tail_page_ids != nullptr) ? tail_pages : 0;
    const int32_t tp0 = (tp_cnt > 0) ? __ldg(tail_page_ids + 0) : -1;
    const int32_t tp1 = (tp_cnt > 1) ? __ldg(tail_page_ids + 1) : -1;
    const int32_t tp2 = (tp_cnt > 2) ? __ldg(tail_page_ids + 2) : -1;
    const int32_t tp3 = (tp_cnt > 3) ? __ldg(tail_page_ids + 3) : -1;

    const __nv_bfloat16* q_ptr = Q + (static_cast<size_t>(u) * Hq + hq) * 256ULL + lane * 8;
    const float scale_log2e    = scale * kLog2e;

    float o_h256[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_h = -1e30f, l_h = 0.0f;

    // 1) Prefix K4V4 + Rolling Tail slice `[g_beg .. g_end)`
    if (past_len > 0) {
        const int g_beg = (sp * n_work_blks) / eff_splits;
        const int g_end = ((sp + 1) * n_work_blks) / eff_splits;
        if (!use_sparse) {
            const int p_cur = (past_len - 1) >> 9;
            int tail_first_page = p_cur + 1;
            if (tp_cnt > 0) {
                for (int k = 0; k < kQsaMaxTailPages; ++k) {
                    if (k >= tp_cnt) break;
                    const int lp = p_cur - k;
                    if (lp < 0) break;
                    if (qsa_sel_tail_pid(qsa_ring_slot(lp, tp_cnt), tp0, tp1, tp2, tp3) == lp) tail_first_page = lp;
                    else break;
                }
            }
            const int hist_blks = min(total_blks, tail_first_page * kQsaBlocksPerPage);
            const int h_beg = g_beg, h_end = min(g_end, hist_blks);
            const int t_beg = max(g_beg, hist_blks), t_end = g_end;

            if (h_beg < h_end) {
                int32_t q8_a, q8_b, q_bias;
                float q_sc_scaled2;
                qsa_prepare_q_k4v4_d256(q_ptr, lane, scale_log2e, q8_a, q8_b, q_bias, q_sc_scaled2);
                for (int blk_id = h_beg; blk_id < h_end; ++blk_id) {
                    const int page_id = __ldg(page_table + (blk_id >> 7));
                    qsa_k4v4_block_step_d256(
                        KV_pages_k4v4, KV_pages_sc, page_id, blk_id & 127, hkv, Hkv,
                        blk_id << 2, past_len, lane, q8_a, q8_b, q_bias, q_sc_scaled2, o_h256, m_h, l_h);
                }
            }

            if (t_beg < t_end) {
                const float m_prev = m_h, l_prev = l_h;
                if (l_prev > 0.0f) {
                    float* op = part_o + sp_idx * 256ULL + lane * 8;
                    reinterpret_cast<float4*>(op)[0] = make_float4(o_h256[0], o_h256[1], o_h256[2], o_h256[3]);
                    reinterpret_cast<float4*>(op)[1] = make_float4(o_h256[4], o_h256[5], o_h256[6], o_h256[7]);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o_h256[i] = 0.0f;
                    m_h = -1e30f; l_h = 0.0f;
                }
                const QsaPackedQ4<TailT> pq = qsa_load_packed_q4<TailT>(q_ptr, scale_log2e);
                for (int blk_id = t_beg; blk_id < t_end; ++blk_id) {
                    const int lp = blk_id >> 7;
                    qsa_tail_block_step_d256(
                        K_tail, V_tail, qsa_ring_slot(lp, tp_cnt), blk_id & 127, hkv, Hkv,
                        blk_id << 2, past_len, lane, pq, o_h256, m_h, l_h);
                }
                if (l_h > 0.0f) qsa_wht256_warp8(o_h256, lane);
                if (l_prev > 0.0f) {
                    const float* op = part_o + sp_idx * 256ULL + lane * 8;
                    const float4 p0 = reinterpret_cast<const float4*>(op)[0];
                    const float4 p1 = reinterpret_cast<const float4*>(op)[1];
                    const float m_c = fmaxf(m_prev, m_h);
                    const float wp  = ex2_approx_f32(m_prev - m_c);
                    const float wt  = (l_h > 0.0f) ? ex2_approx_f32(m_h - m_c) : 0.0f;
                    o_h256[0] = fmaf(p0.x, wp, o_h256[0] * wt); o_h256[1] = fmaf(p0.y, wp, o_h256[1] * wt);
                    o_h256[2] = fmaf(p0.z, wp, o_h256[2] * wt); o_h256[3] = fmaf(p0.w, wp, o_h256[3] * wt);
                    o_h256[4] = fmaf(p1.x, wp, o_h256[4] * wt); o_h256[5] = fmaf(p1.y, wp, o_h256[5] * wt);
                    o_h256[6] = fmaf(p1.z, wp, o_h256[6] * wt); o_h256[7] = fmaf(p1.w, wp, o_h256[7] * wt);
                    l_h = l_prev * wp + l_h * wt;
                    m_h = m_c;
                }
            }
        } else {
            const int32_t* sblk = sparse_blocks + static_cast<size_t>(u) * n_sparse_blocks;
            bool any_hist = (tp_cnt == 0), any_tail = false;
            if (tp_cnt > 0) {
                for (int bi = g_beg; bi < g_end; ++bi) {
                    const int blk_id = __ldg(sblk + bi);
                    if (blk_id < 0 || (blk_id << 2) >= past_len) continue;
                    const int lp = blk_id >> 7;
                    if (qsa_sel_tail_pid(qsa_ring_slot(lp, tp_cnt), tp0, tp1, tp2, tp3) == lp) any_tail = true;
                    else any_hist = true;
                    if (any_hist && any_tail) break;
                }
            }
            if (any_hist) {
                int32_t q8_a, q8_b, q_bias;
                float q_sc_scaled2;
                qsa_prepare_q_k4v4_d256(q_ptr, lane, scale_log2e, q8_a, q8_b, q_bias, q_sc_scaled2);
                for (int bi = g_beg; bi < g_end; ++bi) {
                    const int blk_id = __ldg(sblk + bi);
                    if (blk_id < 0 || (blk_id << 2) >= past_len) continue;
                    if (any_tail) {
                        const int lp = blk_id >> 7;
                        if (qsa_sel_tail_pid(qsa_ring_slot(lp, tp_cnt), tp0, tp1, tp2, tp3) == lp) continue;
                    }
                    const int page_id = __ldg(page_table + (blk_id >> 7));
                    qsa_k4v4_block_step_d256(
                        KV_pages_k4v4, KV_pages_sc, page_id, blk_id & 127, hkv, Hkv,
                        blk_id << 2, past_len, lane, q8_a, q8_b, q_bias, q_sc_scaled2, o_h256, m_h, l_h);
                }
            }
            if (any_tail) {
                const float m_prev = m_h, l_prev = l_h;
                if (l_prev > 0.0f) {
                    float* op = part_o + sp_idx * 256ULL + lane * 8;
                    reinterpret_cast<float4*>(op)[0] = make_float4(o_h256[0], o_h256[1], o_h256[2], o_h256[3]);
                    reinterpret_cast<float4*>(op)[1] = make_float4(o_h256[4], o_h256[5], o_h256[6], o_h256[7]);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o_h256[i] = 0.0f;
                    m_h = -1e30f; l_h = 0.0f;
                }
                const QsaPackedQ4<TailT> pq = qsa_load_packed_q4<TailT>(q_ptr, scale_log2e);
                for (int bi = g_beg; bi < g_end; ++bi) {
                    const int blk_id = __ldg(sblk + bi);
                    if (blk_id < 0 || (blk_id << 2) >= past_len) continue;
                    const int lp = blk_id >> 7;
                    const int slot = qsa_ring_slot(lp, tp_cnt);
                    if (qsa_sel_tail_pid(slot, tp0, tp1, tp2, tp3) != lp) continue;
                    qsa_tail_block_step_d256(
                        K_tail, V_tail, slot, blk_id & 127, hkv, Hkv,
                        blk_id << 2, past_len, lane, pq, o_h256, m_h, l_h);
                }
                if (l_h > 0.0f) qsa_wht256_warp8(o_h256, lane);
                if (l_prev > 0.0f) {
                    const float* op = part_o + sp_idx * 256ULL + lane * 8;
                    const float4 p0 = reinterpret_cast<const float4*>(op)[0];
                    const float4 p1 = reinterpret_cast<const float4*>(op)[1];
                    const float m_c = fmaxf(m_prev, m_h);
                    const float wp  = ex2_approx_f32(m_prev - m_c);
                    const float wt  = (l_h > 0.0f) ? ex2_approx_f32(m_h - m_c) : 0.0f;
                    o_h256[0] = fmaf(p0.x, wp, o_h256[0] * wt); o_h256[1] = fmaf(p0.y, wp, o_h256[1] * wt);
                    o_h256[2] = fmaf(p0.z, wp, o_h256[2] * wt); o_h256[3] = fmaf(p0.w, wp, o_h256[3] * wt);
                    o_h256[4] = fmaf(p1.x, wp, o_h256[4] * wt); o_h256[5] = fmaf(p1.y, wp, o_h256[5] * wt);
                    o_h256[6] = fmaf(p1.z, wp, o_h256[6] * wt); o_h256[7] = fmaf(p1.w, wp, o_h256[7] * wt);
                    l_h = l_prev * wp + l_h * wt;
                    m_h = m_c;
                }
            }
        }
    }

    // 2) Split 0 appends active tree ancestors `v in ancestor_mask[u]` from BF16 `K_tree_cur / V_tree_cur`!
    if (sp == 0) {
        const uint32_t amask = __ldg(ancestor_mask + u);
        if (amask != 0u) {
            const float m_prev = m_h, l_prev = l_h;
            if (l_prev > 0.0f) {
                float* op = part_o + sp_idx * 256ULL + lane * 8;
                reinterpret_cast<float4*>(op)[0] = make_float4(o_h256[0], o_h256[1], o_h256[2], o_h256[3]);
                reinterpret_cast<float4*>(op)[1] = make_float4(o_h256[4], o_h256[5], o_h256[6], o_h256[7]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_h256[i] = 0.0f;
                m_h = -1e30f; l_h = 0.0f;
            }
            float qf[8];
            load8_f32(q_ptr, qf);
            uint32_t bits = amask;
            while (bits != 0u) {
                const int v = __ffs(bits) - 1;
                bits &= (bits - 1u);
                if (v >= T_eff) break;
                const size_t kv_off = (static_cast<size_t>(v) * Hkv + hkv) * 256ULL + lane * 8;
                float kf[8], vf[8];
                load8_f32(K_tree_cur + kv_off, kf);
                load8_f32(V_tree_cur + kv_off, vf);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dot = fmaf(qf[i], kf[i], dot);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                const float s_log2 = dot * scale_log2e;
                const float m_new  = fmaxf(m_h, s_log2);
                const float alpha  = (l_h > 0.0f) ? ex2_approx_f32(m_h - m_new) : 0.0f;
                const float w      = ex2_approx_f32(s_log2 - m_new);
                l_h = l_h * alpha + w;
                m_h = m_new;
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_h256[i] = fmaf(w, vf[i], o_h256[i] * alpha);
            }
            if (l_h > 0.0f) qsa_wht256_warp8(o_h256, lane);
            if (l_prev > 0.0f) {
                const float* op = part_o + sp_idx * 256ULL + lane * 8;
                const float4 p0 = reinterpret_cast<const float4*>(op)[0];
                const float4 p1 = reinterpret_cast<const float4*>(op)[1];
                const float m_c = fmaxf(m_prev, m_h);
                const float wp  = ex2_approx_f32(m_prev - m_c);
                const float wt  = (l_h > 0.0f) ? ex2_approx_f32(m_h - m_c) : 0.0f;
                o_h256[0] = fmaf(p0.x, wp, o_h256[0] * wt); o_h256[1] = fmaf(p0.y, wp, o_h256[1] * wt);
                o_h256[2] = fmaf(p0.z, wp, o_h256[2] * wt); o_h256[3] = fmaf(p0.w, wp, o_h256[3] * wt);
                o_h256[4] = fmaf(p1.x, wp, o_h256[4] * wt); o_h256[5] = fmaf(p1.y, wp, o_h256[5] * wt);
                o_h256[6] = fmaf(p1.z, wp, o_h256[6] * wt); o_h256[7] = fmaf(p1.w, wp, o_h256[7] * wt);
                l_h = l_prev * wp + l_h * wt;
                m_h = m_c;
            }
        }
    }

    if (lane == 0) {
        part_m[sp_idx] = (l_h > 0.0f) ? (m_h * kLn2) : -1e30f;
        part_l[sp_idx] = l_h;
    }
    if (l_h > 0.0f) {
        float* op = part_o + sp_idx * 256ULL + lane * 8;
        reinterpret_cast<float4*>(op)[0] = make_float4(o_h256[0], o_h256[1], o_h256[2], o_h256[3]);
        reinterpret_cast<float4*>(op)[1] = make_float4(o_h256[4], o_h256[5], o_h256[6], o_h256[7]);
    }
    pdl_trigger();
}

// 6C) Adaptive Split-KV Tree QSA Reduce + Inverse H256 + Sigmoid Gate (`S_splits <= 128`, PDL!)
__global__ __launch_bounds__(128, 6)
void qsa_tree_decode_reduce_gate_kernel(
    const float*         __restrict__ part_m,
    const float*         __restrict__ part_l,
    const float*         __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate,       // optional [T_cap, Hq, 256]
    const int32_t*       __restrict__ d_tree_size,// optional [1]
    __nv_bfloat16*       __restrict__ Y,          // [T_cap, Hq, 256]
    int T_cap, int Hq, int S_splits
) {
    constexpr float kLog2e = 1.44269504088896340736f;
    pdl_wait();
    const int hq   = static_cast<int>(blockIdx.x);
    const int u    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (hq >= Hq || u >= T_eff) {
        pdl_trigger();
        return;
    }

    const size_t base_sp = (static_cast<size_t>(u) * Hq + hq) * S_splits;

    __shared__ float sh_w[kQsaTreeMaxSplits];
    __shared__ int   sh_act[kQsaTreeMaxSplits];
    __shared__ float sh_o[256];
    __shared__ int   sh_n_act;
    __shared__ float sh_inv_l;

    if (warp == 0) {
        float m_max = -1e30f;
        for (int base = 0; base < S_splits; base += 32) {
            const int s    = base + lane;
            const float ls = (s < S_splits) ? __ldg(part_l + base_sp + s) : 0.0f;
            const float ms = (s < S_splits && ls > 0.0f) ? __ldg(part_m + base_sp + s) : -1e30f;
            m_max = fmaxf(m_max, ms);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, o));

        float l_tot = 0.0f;
        int   n_act = 0;
        for (int base = 0; base < S_splits; base += 32) {
            const int s    = base + lane;
            const float ls = (s < S_splits) ? __ldg(part_l + base_sp + s) : 0.0f;
            const float ms = (s < S_splits) ? __ldg(part_m + base_sp + s) : -1e30f;
            const bool act = (s < S_splits) && (ls > 0.0f);
            const float ws = act ? ex2_approx_f32((ms - m_max) * kLog2e) : 0.0f;
            l_tot += ls * ws;

            const uint32_t mask = __ballot_sync(0xffffffffu, act);
            if (act) {
                const int pos = n_act + __popc(mask & ((1u << lane) - 1u));
                sh_act[pos] = s;
                sh_w[pos]   = ws;
            }
            n_act += __popc(mask);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) l_tot += __shfl_xor_sync(0xffffffffu, l_tot, o);
        if (lane == 0) {
            sh_n_act = n_act;
            sh_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        }
    }
    __syncthreads();

    const int   n_act = sh_n_act;
    const float inv_l = sh_inv_l;
    float o0 = 0.0f, o1 = 0.0f;
    for (int k = 0; k < n_act; ++k) {
        const int   s  = sh_act[k];
        const float ws = sh_w[k];
        const float2 po = reinterpret_cast<const float2*>(part_o + (base_sp + s) * 256ULL)[tid];
        o0 = fmaf(po.x, ws, o0);
        o1 = fmaf(po.y, ws, o1);
    }

    qsa_wht64_warp2_unscaled(o0, o1, lane);
    const float sc16 = inv_l * 0.0625f;
    sh_o[tid * 2 + 0] = o0 * sc16;
    sh_o[tid * 2 + 1] = o1 * sc16;
    __syncthreads();

    const int j = lane * 2;
    const float2 q0 = *reinterpret_cast<const float2*>(&sh_o[  0 + j]);
    const float2 q1 = *reinterpret_cast<const float2*>(&sh_o[ 64 + j]);
    const float2 q2 = *reinterpret_cast<const float2*>(&sh_o[128 + j]);
    const float2 q3 = *reinterpret_cast<const float2*>(&sh_o[192 + j]);
    const float s0 = (warp & 1) ? -1.0f : 1.0f;
    const float s1 = (warp & 2) ? -1.0f : 1.0f;
    float y0 = (q0.x + s0 * q1.x) + s1 * (q2.x + s0 * q3.x);
    float y1 = (q0.y + s0 * q1.y) + s1 * (q2.y + s0 * q3.y);

    const size_t y_off = (static_cast<size_t>(u) * Hq + hq) * 256ULL + tid * 2;
    if (gate != nullptr) {
        const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + y_off));
        y0 *= (1.0f / (1.0f + __expf(-gf.x)));
        y1 *= (1.0f / (1.0f + __expf(-gf.y)));
    }
    *reinterpret_cast<__nv_bfloat162*>(Y + y_off) = __floats2bfloat162_rn(y0, y1);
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

namespace detail {

// Shared Wave F1 INT8_ROW dispatch for HC Down+Inj and Fused HC Up+Mix (`T = 1..2048+`):
//   - `T = 1..3`:   324-CTA `2xLDG.256` Down + 320-CTA 4-stream parallel `LDG.256+LDG.64` Up (PDL)
//   - `T = 4..64`:  Blackwell `mma.s8.m16n8k32` INT8-TC: 164-CTA Cluster-SK Down (`BN=8, SK=4`)
//                   + 320-CTA Fused-Quant INT8-TC Up (`BM=16/32/64, BN=8x4`) (ZERO `hc_quant_z_g64` launch!)
//   - `T > 64`:     Prefill INT8-TC (`BM=32, BN=32` Down + `BM=32, BN=64` Up, 176..2560 CTAs)
template <typename OutT>
inline cudaError_t hc_dispatch_int8_down_up(
    const __nv_bfloat16* x_norm,
    const int8_t*        x_q8,
    const float*         x_sc,
    float*               z_buf,
    int8_t*              z_q8,
    float*               z_sc,
    const HcWeightView&  W_down,
    const HcWeightView&  W_up,
    const HcWeightView&  W_inj,
    OutT*                h_in_out,
    float*               post_out,
    int                  T,
    bool                 has_inj,
    cudaStream_t         stream
) {
    cudaError_t err = cudaSuccess;

    // Step 2: W_down (10240 -> 320 + SiLU) + optional W_inj (10240 -> 4 + 2*sigmoid)
    if (T <= 3) {
        const dim3 dgrid(static_cast<unsigned int>(kHcRank + (has_inj ? kHcStreams : 0)));
        if (T == 1) {
            err = has_inj
                ? launch_pdl(dgrid, dim3(160), 0, stream, hc_down_inj_int8_t1_kernel<1, true>,
                             x_q8, x_sc, W_down.q8, W_down.sc, W_inj.q8, W_inj.sc, W_inj.f16, z_buf, post_out, T)
                : launch_pdl(dgrid, dim3(160), 0, stream, hc_down_inj_int8_t1_kernel<1, false>,
                             x_q8, x_sc, W_down.q8, W_down.sc, nullptr, nullptr, nullptr, z_buf, nullptr, T);
        } else {
            err = has_inj
                ? launch_pdl(dgrid, dim3(160), 0, stream, hc_down_inj_int8_t1_kernel<3, true>,
                             x_q8, x_sc, W_down.q8, W_down.sc, W_inj.q8, W_inj.sc, W_inj.f16, z_buf, post_out, T)
                : launch_pdl(dgrid, dim3(160), 0, stream, hc_down_inj_int8_t1_kernel<3, false>,
                             x_q8, x_sc, W_down.q8, W_down.sc, nullptr, nullptr, nullptr, z_buf, nullptr, T);
        }
    } else if (T <= 64 && pdl_supported()) {
        const bool inj_tc = has_inj && W_inj.is_int8();
        const dim3 cgrid(static_cast<unsigned int>((40 + (inj_tc ? 1 : 0)) * 4)); // 160 or 164 CTAs (mult of 4!)
        auto launch_cluster = [&](auto bm_tag) -> cudaError_t {
            constexpr int BM = decltype(bm_tag)::value;
            return inj_tc
                ? launch_pdl(cgrid, dim3(128), 0, stream, hc_down_inj_int8_tc_cluster_kernel<BM, true>,
                             x_q8, x_sc, W_down.q8, W_down.sc, W_inj.q8, W_inj.sc, z_buf, post_out, T)
                : launch_pdl(cgrid, dim3(128), 0, stream, hc_down_inj_int8_tc_cluster_kernel<BM, false>,
                             x_q8, x_sc, W_down.q8, W_down.sc, nullptr, nullptr, z_buf, nullptr, T);
        };
        if (T <= 16)      err = launch_cluster(std::integral_constant<int, 16>{});
        else if (T <= 32) err = launch_cluster(std::integral_constant<int, 32>{});
        else              err = launch_cluster(std::integral_constant<int, 64>{});
        if (err == cudaSuccess && has_inj && !inj_tc && W_inj.is_f16()) {
            err = launch_pdl(dim3(kHcStreams, static_cast<unsigned int>(T)), dim3(320), 0, stream,
                             hc_down_inj_exact_kernel<__half, true>,
                             x_norm, static_cast<const __half*>(nullptr), W_inj.f16, nullptr, post_out, T);
        }
    } else if (T <= 16) {
        const dim3 dgrid(static_cast<unsigned int>(160 + (has_inj ? 2 : 0)));
        err = has_inj
            ? launch_pdl(dgrid, dim3(320), 0, stream, hc_down_inj_int8_dec_kernel<16, true>,
                         x_q8, x_sc, W_down.q8, W_down.sc, W_inj.q8, W_inj.sc, W_inj.f16, z_buf, post_out, T)
            : launch_pdl(dgrid, dim3(320), 0, stream, hc_down_inj_int8_dec_kernel<16, false>,
                         x_q8, x_sc, W_down.q8, W_down.sc, nullptr, nullptr, nullptr, z_buf, nullptr, T);
    } else {
        const bool inj_tc = has_inj && W_inj.is_int8();
        const dim3 pgrid(static_cast<unsigned int>(10 + (inj_tc ? 1 : 0)),
                         static_cast<unsigned int>((T + 31) / 32));
        err = inj_tc
            ? launch_pdl(pgrid, dim3(128), 0, stream, hc_down_inj_int8_tc_prefill_kernel<true>,
                         x_q8, x_sc, W_down.q8, W_down.sc, W_inj.q8, W_inj.sc, z_buf, post_out, T)
            : launch_pdl(pgrid, dim3(128), 0, stream, hc_down_inj_int8_tc_prefill_kernel<false>,
                         x_q8, x_sc, W_down.q8, W_down.sc, nullptr, nullptr, z_buf, nullptr, T);
        if (err == cudaSuccess && has_inj && !inj_tc && W_inj.is_f16()) {
            err = launch_pdl(dim3(kHcStreams, static_cast<unsigned int>(T)), dim3(320), 0, stream,
                             hc_down_inj_exact_kernel<__half, true>,
                             x_norm, static_cast<const __half*>(nullptr), W_inj.f16, nullptr, post_out, T);
        }
    }
    if (err != cudaSuccess) return err;

    // Step 3+4: Fused W_up (320 -> 4*2560) + sigmoid + weighted mean -> h_in [T, 2560]
    if (T <= 3) {
        const dim3 ugrid(static_cast<unsigned int>(kHiddenSize / 8)); // 320 CTAs
        if (T == 1) {
            return launch_pdl(ugrid, dim3(256), 0, stream, hc_up_mix_int8_t1_kernel<OutT, 1>,
                              z_buf, W_up.q8, W_up.sc, x_norm, h_in_out, T);
        }
        return launch_pdl(ugrid, dim3(256), 0, stream, hc_up_mix_int8_t1_kernel<OutT, 3>,
                          z_buf, W_up.q8, W_up.sc, x_norm, h_in_out, T);
    }
    if (T <= 64) {
        const dim3 ugrid(static_cast<unsigned int>(kHiddenSize / 8)); // 320 CTAs
        if (T <= 16) {
            return launch_pdl(ugrid, dim3(128), 0, stream, hc_up_mix_int8_tc_small_t_kernel<OutT, 16>,
                              z_buf, W_up.q8, W_up.sc, x_norm, h_in_out, T);
        }
        if (T <= 32) {
            return launch_pdl(ugrid, dim3(128), 0, stream, hc_up_mix_int8_tc_small_t_kernel<OutT, 32>,
                              z_buf, W_up.q8, W_up.sc, x_norm, h_in_out, T);
        }
        return launch_pdl(ugrid, dim3(128), 0, stream, hc_up_mix_int8_tc_small_t_kernel<OutT, 64>,
                          z_buf, W_up.q8, W_up.sc, x_norm, h_in_out, T);
    }
    err = launch_pdl(dim3(static_cast<unsigned int>((T + 3) / 4)), dim3(128), 0, stream,
                     hc_quant_z_g64_kernel, z_buf, z_q8, z_sc, T);
    if (err != cudaSuccess) return err;
    const dim3 ugrid(static_cast<unsigned int>(kHiddenSize / 64), static_cast<unsigned int>((T + 31) / 32));
    return launch_pdl(ugrid, dim3(128), 0, stream, hc_up_mix_int8_tc_prefill_kernel<OutT>,
                      z_q8, z_sc, W_up.q8, W_up.sc, x_norm, h_in_out, T);
}

} // namespace detail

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
              detail::hc_wb_rmsnorm_quant_kernel<XType, NormT, ADD_ONE, false, true, XType, XType>,
              const_cast<XType*>(X_hc4), static_cast<const XType*>(nullptr), static_cast<const XType*>(nullptr),
              static_cast<const float*>(nullptr), hc_norm_w, x_norm, x_q8, x_sc, T, eps)
        : detail::launch_pdl(
              dim3(static_cast<unsigned int>(T), kHcStreams), dim3(320), 0, stream,
              detail::hc_wb_rmsnorm_quant_kernel<XType, NormT, ADD_ONE, false, false, XType, XType>,
              const_cast<XType*>(X_hc4), static_cast<const XType*>(nullptr), static_cast<const XType*>(nullptr),
              static_cast<const float*>(nullptr), hc_norm_w, x_norm, nullptr, nullptr, T, eps);
    if (err != cudaSuccess) return err;

    if (use_int8) {
        return detail::hc_dispatch_int8_down_up<OutT>(
            x_norm, x_q8, x_sc, z_buf, z_q8, z_sc, W_down, W_up, W_inj, h_in_out, post_out, T, has_inj, stream);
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

// Fused HC Writeback (+ optional `y_add` shared expert + optional DFlash-2 4-stream mean tap) + Next-Sublayer HC Read!
// Supports distinct `UpdT` / `AddT` (e.g. `__half` sublayer & shared expert outputs into BF16 `X_hc4`) AND fuses
// DFlash-2 tap directly into the single writeback+RMSNorm+G128-quant pass (0 extra launches even on tap layers!).
// Race-free when `prev_post_w == next_post_out` (PDL serializes writeback reads before next_post writes).
template <typename XType = __nv_bfloat16, typename OutT = __nv_bfloat16, typename NormT = __nv_bfloat16,
          bool ADD_ONE = true, typename UpdT = XType, typename AddT = UpdT>
inline cudaError_t flash_next_hc_write_and_read(
    XType*              X_hc4,          // [T, 4, 2560] updated in-place
    const UpdT*         y_out,          // [T, 2560] previous sublayer output (deduced: __half or __nv_bfloat16)
    const float*        prev_post_w,    // [T, 4] previous sublayer post weights
    const NormT*        next_hc_norm_w, // [4, 2560] next sublayer RMSNorm weights
    const HcWeightView& next_W_down,    // [320, 10240]
    const HcWeightView& next_W_up,      // [10240, 320]
    const HcWeightView& next_W_inj,     // [4, 10240] (or empty for final collapse)
    OutT*               next_h_in_out,  // [T, 2560]
    float*              next_post_out,  // [T, 4] (or nullptr; may safely alias prev_post_w!)
    void*               workspace,      // >= hc_workspace_bytes(T)
    int                 T,
    std::type_identity_t<const AddT*> y_add = nullptr, // optional [T, 2560] (e.g., shared expert)
    __nv_bfloat16*      tap_out         = nullptr,
    int                 tap_slot        = 0,
    int                 tap_n_taps      = 5,
    float               eps             = 1e-6f,
    cudaStream_t        stream          = nullptr
) {
    if (T <= 0) return cudaSuccess;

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

    // Step 1: Single-pass fused Writeback (+ optional DFlash-2 tap!) + Next Per-Stream RMSNorm (+ G128 quant)!
    cudaError_t err = cudaSuccess;
    if (tap_out != nullptr) {
        err = use_int8
            ? detail::launch_pdl(
                  dim3(static_cast<unsigned int>(T)), dim3(320), 0, stream,
                  detail::hc_wb_tap_rmsnorm_quant_kernel<XType, NormT, ADD_ONE, true, UpdT, AddT>,
                  X_hc4, y_out, y_add, prev_post_w, next_hc_norm_w, x_norm, x_q8, x_sc,
                  tap_out, tap_slot, tap_n_taps, T, eps)
            : detail::launch_pdl(
                  dim3(static_cast<unsigned int>(T)), dim3(320), 0, stream,
                  detail::hc_wb_tap_rmsnorm_quant_kernel<XType, NormT, ADD_ONE, false, UpdT, AddT>,
                  X_hc4, y_out, y_add, prev_post_w, next_hc_norm_w, x_norm, nullptr, nullptr,
                  tap_out, tap_slot, tap_n_taps, T, eps);
    } else {
        err = use_int8
            ? detail::launch_pdl(
                  dim3(static_cast<unsigned int>(T), kHcStreams), dim3(320), 0, stream,
                  detail::hc_wb_rmsnorm_quant_kernel<XType, NormT, ADD_ONE, true, true, UpdT, AddT>,
                  X_hc4, y_out, y_add, prev_post_w, next_hc_norm_w, x_norm, x_q8, x_sc, T, eps)
            : detail::launch_pdl(
                  dim3(static_cast<unsigned int>(T), kHcStreams), dim3(320), 0, stream,
                  detail::hc_wb_rmsnorm_quant_kernel<XType, NormT, ADD_ONE, true, false, UpdT, AddT>,
                  X_hc4, y_out, y_add, prev_post_w, next_hc_norm_w, x_norm, nullptr, nullptr, T, eps);
    }
    if (err != cudaSuccess) return err;

    if (use_int8) {
        return detail::hc_dispatch_int8_down_up<OutT>(
            x_norm, x_q8, x_sc, z_buf, z_q8, z_sc, next_W_down, next_W_up, next_W_inj,
            next_h_in_out, next_post_out, T, has_inj, stream);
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

// ============================================================================
// PUBLIC API — Family 5: Flash-Next GDN (Tree DFS Fork-Stack + 36L Commit + Fused T=1)
// ============================================================================

// F1-E1a) Read-Only Tree Causal Conv1d (`k=4`, 0-barrier `conv_tap[32][3]`) + SiLU + optional fused Q/K L2-norm + V split!
//   - Pass `Q_out, K_out, V_out != nullptr` to fuse `conv1d + silu + split + L2-norm` into 1 launch (eliminating `qkv_silu` HBM!).
//   - Pass `Q_out == nullptr` with `qkv_silu != nullptr` for standalone 0-barrier `conv1d + silu`!
template <typename TreePlanT, typename InT = __half, typename ConvWT = __nv_bfloat16, typename StateT = __nv_bfloat16>
inline cudaError_t flash_next_gdn_conv1d_silu_tree_plan(
    const InT*       qkv_raw,      // [T_cap, (2*Hk + Hv) * 128]
    const ConvWT*    conv_w,       // [(2*Hk + Hv) * 128, 4]
    const StateT*    conv_state,   // [3, (2*Hk + Hv) * 128] READ-ONLY
    StateT*          raw_cache,    // optional [T_cap, C_qkv] raw inputs saved for post-verify commit
    const TreePlanT* d_plan,       // device `DFlash2TreePlanDevice`
    __nv_bfloat16*   Q_out,        // optional [T_cap, Hk, 128] (if non-null -> fused split + L2-norm!)
    __nv_bfloat16*   K_out,        // optional [T_cap, Hk, 128]
    __nv_bfloat16*   V_out,        // optional [T_cap, Hv, 128]
    int              T_cap,
    int              Hk            = kGdnHk,
    int              Hv            = kGdnHv,
    float            q_scale       = kGdnQScale,
    __nv_bfloat16*   qkv_silu      = nullptr, // optional [T_cap, C_qkv]
    cudaStream_t     stream        = nullptr
) {
    if (T_cap <= 0 || Hk <= 0 || Hv <= 0) return cudaSuccess;
    const int32_t* d_conv_tap  = detail::tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, conv_tap));
    const int32_t* d_tree_size = detail::tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, size));
    const dim3 grid(static_cast<unsigned int>(2 * Hk + Hv));
    const bool fused = (Q_out != nullptr && K_out != nullptr && V_out != nullptr);
    if (T_cap <= 16) {
        return fused
            ? detail::launch_pdl(grid, dim3(128), 0, stream,
                                 detail::gdn_conv1d_silu_tree_k4_kernel<InT, ConvWT, StateT, true, 16>,
                                 qkv_raw, conv_w, conv_state, raw_cache, qkv_silu, Q_out, K_out, V_out,
                                 d_conv_tap, d_tree_size, T_cap, Hk, Hv, q_scale)
            : detail::launch_pdl(grid, dim3(128), 0, stream,
                                 detail::gdn_conv1d_silu_tree_k4_kernel<InT, ConvWT, StateT, false, 16>,
                                 qkv_raw, conv_w, conv_state, raw_cache, qkv_silu, nullptr, nullptr, nullptr,
                                 d_conv_tap, d_tree_size, T_cap, Hk, Hv, q_scale);
    }
    return fused
        ? detail::launch_pdl(grid, dim3(128), 0, stream,
                             detail::gdn_conv1d_silu_tree_k4_kernel<InT, ConvWT, StateT, true, 32>,
                             qkv_raw, conv_w, conv_state, raw_cache, qkv_silu, Q_out, K_out, V_out,
                             d_conv_tap, d_tree_size, T_cap, Hk, Hv, q_scale)
        : detail::launch_pdl(grid, dim3(128), 0, stream,
                             detail::gdn_conv1d_silu_tree_k4_kernel<InT, ConvWT, StateT, false, 32>,
                             qkv_raw, conv_w, conv_state, raw_cache, qkv_silu, nullptr, nullptr, nullptr,
                             d_conv_tap, d_tree_size, T_cap, Hk, Hv, q_scale);
}

// F1-E1b) Read-Only L2-Hot DFS Fork-Stack GDN Tree Forward (`__cluster_dims__(1, 4, 1)` -> 192 CTAs, 0-ULP FP32!).
//   - Reads `S_live` ONCE (`LDG.256 + L2::evict_first`), reuses shared `S_fork_stack [F, Hv, 128, 128]` across all 36L!
//   - Fuses `ab_gate` when `a_raw != nullptr` (populating optional `decay_cache`/`beta_cache`), OR consumes precomputed `decay_in`/`beta_in`!
//   - Fuses per-head RMSNorm (standard `w`, NO +1.0) + `sigmoid(Z_in)` -> `Y_out` via 4-CTA DSMEM cluster when `Y_out != nullptr && norm_w != nullptr`!
template <typename TreePlanT, typename OutT = __half, typename GateT = __half>
inline cudaError_t flash_next_gdn_step_tree_dfs_plan(
    const float*         S_live,         // [Hv, 128, 128] READ-ONLY
    float*               S_fork_stack,   // [F, Hv, 128, 128] shared L2-hot scratch (`>= gdn_tree_fork_stack_bytes(T_cap, Hv)`)
    const __nv_bfloat16* Q,              // [T_cap, Hk, 128]
    const __nv_bfloat16* K,              // [T_cap, Hk, 128]
    const __nv_bfloat16* V,              // [T_cap, Hv, 128]
    const float*         decay_in,       // optional [T_cap, Hv] (if a_raw == nullptr)
    const float*         beta_in,        // optional [T_cap, Hv] (if a_raw == nullptr)
    const TreePlanT*     d_plan,         // device `DFlash2TreePlanDevice`
    const GateT*         Z_in,           // optional [T_cap, Hv, 128] (for fused norm + sigmoid gate)
    const float*         norm_w,         // optional [128] FP32 standard w (NO +1.0)
    OutT*                Y_out,          // optional [T_cap, Hv, 128] FP16 gated output
    int                  T_cap,
    int                  Hk              = kGdnHk,
    int                  Hv              = kGdnHv,
    float                eps             = 1e-6f,
    const __half*        a_raw           = nullptr, // optional [T_cap, Hv] for fused ab_gate
    const __half*        b_raw           = nullptr, // optional [T_cap, Hv]
    const float*         A_log           = nullptr, // optional [Hv]
    const float*         dt_bias         = nullptr, // optional [Hv]
    float*               decay_cache     = nullptr, // optional [T_cap, Hv] commit cache
    float*               beta_cache      = nullptr, // optional [T_cap, Hv] commit cache
    float*               Y_raw_out       = nullptr, // optional [T_cap, Hv, 128] raw FP32 output
    cudaStream_t         stream          = nullptr
) {
    if (T_cap <= 0 || Hk <= 0 || Hv <= 0) return cudaSuccess;
    const int32_t* d_dfs_order     = detail::tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, dfs_order));
    const int8_t*  d_dfs_load_slot = detail::tree_plan_field_ptr<int8_t>(d_plan, offsetof(TreePlanT, dfs_load_slot));
    const int8_t*  d_dfs_save_slot = detail::tree_plan_field_ptr<int8_t>(d_plan, offsetof(TreePlanT, dfs_save_slot));
    const int32_t* d_tree_size     = detail::tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, size));

    const dim3 grid(static_cast<unsigned int>(Hv), 2u);
    const bool fuse_ab   = (a_raw != nullptr && b_raw != nullptr && A_log != nullptr && dt_bias != nullptr);
    const bool fuse_norm = (Y_out != nullptr && Z_in != nullptr && norm_w != nullptr);

    if (fuse_ab && fuse_norm) {
        return detail::launch_pdl(grid, dim3(512), 0, stream,
                                  detail::gdn_step_tree_dfs_cluster_kernel<OutT, GateT, true, true>,
                                  S_live, S_fork_stack, Q, K, V, nullptr, nullptr,
                                  a_raw, b_raw, A_log, dt_bias, decay_cache, beta_cache,
                                  Z_in, norm_w, Y_out, Y_raw_out,
                                  d_dfs_order, d_dfs_load_slot, d_dfs_save_slot, d_tree_size, T_cap, Hk, Hv, eps);
    }
    if (fuse_ab && !fuse_norm) {
        return detail::launch_pdl(grid, dim3(512), 0, stream,
                                  detail::gdn_step_tree_dfs_cluster_kernel<OutT, GateT, true, false>,
                                  S_live, S_fork_stack, Q, K, V, nullptr, nullptr,
                                  a_raw, b_raw, A_log, dt_bias, decay_cache, beta_cache,
                                  nullptr, nullptr, nullptr, Y_raw_out,
                                  d_dfs_order, d_dfs_load_slot, d_dfs_save_slot, d_tree_size, T_cap, Hk, Hv, eps);
    }
    if (!fuse_ab && fuse_norm) {
        return detail::launch_pdl(grid, dim3(512), 0, stream,
                                  detail::gdn_step_tree_dfs_cluster_kernel<OutT, GateT, false, true>,
                                  S_live, S_fork_stack, Q, K, V, decay_in, beta_in,
                                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  Z_in, norm_w, Y_out, Y_raw_out,
                                  d_dfs_order, d_dfs_load_slot, d_dfs_save_slot, d_tree_size, T_cap, Hk, Hv, eps);
    }
    return detail::launch_pdl(grid, dim3(512), 0, stream,
                              detail::gdn_step_tree_dfs_cluster_kernel<OutT, GateT, false, false>,
                              S_live, S_fork_stack, Q, K, V, decay_in, beta_in,
                              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, nullptr, nullptr, Y_raw_out,
                              d_dfs_order, d_dfs_load_slot, d_dfs_save_slot, d_tree_size, T_cap, Hk, Hv, eps);
}

// F1-E1c) One-Shot All-36-Layers GDN Winning-Path Commit (`S_all` + `conv_all` in ONE single PDL launch, 0-ULP FP32!).
template <typename StateT = __nv_bfloat16>
inline cudaError_t flash_next_gdn_commit_tree_all_layers(
    float*               S_all,         // [n_gdn, Hv, 128, 128]
    StateT*              conv_all,      // optional [n_gdn, 3, C_qkv]
    const __nv_bfloat16* K_all,         // [n_gdn, spec_cap, Hk, 128]
    const __nv_bfloat16* V_all,         // [n_gdn, spec_cap, Hv, 128]
    const float*         decay_all,     // [n_gdn, spec_cap, Hv]
    const float*         beta_all,      // [n_gdn, spec_cap, Hv]
    const StateT*        raw_all,       // optional [n_gdn, spec_cap, C_qkv]
    const int32_t*       win_path,      // optional [n_commit] (nullptr => linear [0..n_commit-1])
    const int32_t*       d_n_commit,    // device scalar (used when host_n_commit < 0)
    int                  host_n_commit, // >=0 uses host value; <0 reads `*d_n_commit`
    int                  spec_cap,
    int                  n_gdn_layers,
    int                  Hk             = kGdnHk,
    int                  Hv             = kGdnHv,
    cudaStream_t         stream         = nullptr
) {
    if (n_gdn_layers <= 0 || Hk <= 0 || Hv <= 0) return cudaSuccess;
    const int C_qkv = (2 * Hk + Hv) * kGdnD;
    const dim3 grid(static_cast<unsigned int>(Hv * 4), static_cast<unsigned int>(n_gdn_layers));
    return detail::launch_pdl(grid, dim3(256), 0, stream,
                              detail::gdn_commit_tree_all_layers_kernel<StateT>,
                              S_all, conv_all, K_all, V_all, decay_all, beta_all, raw_all,
                              win_path, d_n_commit, host_n_commit, spec_cap, Hk, Hv, C_qkv, n_gdn_layers);
}

// F1-E2) 2-Launch PDL-Bridged Fused `T=1` GDN Decode (`conv1d+silu+l2norm+ab_gate` -> `LDG.256/STG.256 step+norm_gate`!).
//   - Collapses 5 unfused `T=1` GDN launches (180/tok across 36L) into 2 PDL-overlapped launches (72/tok)!
//   - `workspace` requires `>= gdn_t1_workspace_bytes(Hk, Hv)` (`24 KiB` — stays 100% L2-resident!).
//   - `0-ULP` FP32 bit-identical to `flash_next_gdn_step_tree_dfs_plan` & `flash_next_gdn_commit_tree_all_layers`!
template <typename InT = __half, typename ConvWT = __nv_bfloat16, typename StateT = __nv_bfloat16,
          typename GateT = __half, typename OutT = __half>
inline cudaError_t flash_next_gdn_decode_fused_t1(
    const InT*     qkv_raw,     // [C_qkv]
    const ConvWT*  conv_w,      // [C_qkv, 4]
    StateT*        conv_state,  // [3, C_qkv] (updated in-place if write_state)
    const __half*  a_raw,       // [Hv]
    const __half*  b_raw,       // [Hv]
    const float*   A_log,       // [Hv]
    const float*   dt_bias,     // [Hv]
    const GateT*   Z_in,        // [Hv, 128]
    const float*   norm_w,      // [128] FP32 standard w (NO +1.0)
    float*         S_live,      // [Hv, 128, 128] (updated in-place if write_state)
    OutT*          Y_out,       // [Hv, 128]
    void*          workspace,   // >= gdn_t1_workspace_bytes(Hk, Hv) (~24 KiB)
    bool           write_state  = true,
    int            Hk           = kGdnHk,
    int            Hv           = kGdnHv,
    float          q_scale      = kGdnQScale,
    float          eps          = 1e-6f,
    cudaStream_t   stream       = nullptr
) {
    if (Hk <= 0 || Hv <= 0) return cudaSuccess;
    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    const size_t q_b = align_up_256(static_cast<size_t>(Hk) * kGdnD * sizeof(__nv_bfloat16));
    const size_t k_b = align_up_256(static_cast<size_t>(Hk) * kGdnD * sizeof(__nv_bfloat16));
    const size_t v_b = align_up_256(static_cast<size_t>(Hv) * kGdnD * sizeof(__nv_bfloat16));
    const size_t d_b = align_up_256(static_cast<size_t>(Hv) * sizeof(float));

    __nv_bfloat16* q_buf   = reinterpret_cast<__nv_bfloat16*>(ws);
    __nv_bfloat16* k_buf   = reinterpret_cast<__nv_bfloat16*>(ws + q_b);
    __nv_bfloat16* v_buf   = reinterpret_cast<__nv_bfloat16*>(ws + q_b + k_b);
    float*         dec_buf = reinterpret_cast<float*>(ws + q_b + k_b + v_b);
    float*         bt_buf  = reinterpret_cast<float*>(ws + q_b + k_b + v_b + d_b);

    cudaError_t err = detail::launch_pdl(
        dim3(static_cast<unsigned int>(2 * Hk + Hv + 1)), dim3(128), 0, stream,
        detail::gdn_t1_conv_l2norm_ab_kernel<InT, ConvWT, StateT>,
        qkv_raw, conv_w, conv_state, a_raw, b_raw, A_log, dt_bias,
        q_buf, k_buf, v_buf, dec_buf, bt_buf, write_state, Hk, Hv, q_scale);
    if (err != cudaSuccess) return err;

    const dim3 step_grid(static_cast<unsigned int>(Hv), 2u);
    return write_state
        ? detail::launch_pdl(step_grid, dim3(512), 0, stream,
                             detail::gdn_t1_step_norm_gate_cluster_kernel<GateT, OutT, true>,
                             S_live, q_buf, k_buf, v_buf, dec_buf, bt_buf, Z_in, norm_w, Y_out, Hk, Hv, eps)
        : detail::launch_pdl(step_grid, dim3(512), 0, stream,
                             detail::gdn_t1_step_norm_gate_cluster_kernel<GateT, OutT, false>,
                             S_live, q_buf, k_buf, v_buf, dec_buf, bt_buf, Z_in, norm_w, Y_out, Hk, Hv, eps);
}

// ============================================================================
// PUBLIC API — Family 6: F1-E3 Batched 12L QSA Tree Commit + 128-Split Adaptive Tree Decode
// ============================================================================

// F1-E3a) Single-Launch Batched All-12-Layers QSA Tree Commit (<5 us steady-state!).
//   - Commits K4V4 + Rolling FP16 Tail (with automatic 512-tok boundary flush) + Indexer `k_raw_cache` & `k_blk`!
template <bool ADD_ONE = false, bool ROUND_MEAN_F16 = true>
inline cudaError_t flash_next_qsa_compact_tree_all_layers(
    const QsaTreeLayerDesc* d_layers,         // [n_qsa_layers] device descriptors
    const int32_t*          page_table,       // [max_pages]
    const int32_t*          d_win_path,       // [n_commit] winning topological node indices
    const int32_t*          d_n_commit,       // optional [1] device commit count
    const int32_t*          d_pre_anchor_pos, // optional [1] pre-commit anchor pos P
    int                     n_qsa_layers,
    int                     Hkv               = kQsaKvHeads,
    int                     tail_pages        = 2,
    int                     max_idx_blocks    = 65536,
    int                     raw_ring_mask     = 0x7fffffff,
    float                   rope_theta        = kQsaRopeTheta,
    float                   eps               = 1e-6f,
    int                     host_n_commit     = 0,
    int                     host_pre_anchor   = 0,
    cudaStream_t            stream            = nullptr
) {
    if (n_qsa_layers <= 0 || Hkv <= 0) return cudaSuccess;
    return detail::launch_pdl(
        dim3(static_cast<unsigned int>(n_qsa_layers)), dim3(256), 0, stream,
        detail::qsa_compact_tree_all_layers_kernel<ADD_ONE, ROUND_MEAN_F16>,
        d_layers, page_table, d_win_path, d_n_commit, d_pre_anchor_pos,
        n_qsa_layers, Hkv, tail_pages, max_idx_blocks, raw_ring_mask,
        rope_theta, eps, host_n_commit, host_pre_anchor);
}

// F1-E3b) 128-Split Adaptive Tree QSA Decode (`K4V4 + Rolling FP16/BF16 Tail + ancestor_mask + fused sigmoid gate`)!
//   - `S_splits` up to 128 (adaptively clamped on device by `past_len` / `n_sparse_blocks`, 100% CUDA-Graph safe!).
//   - `workspace` requires `>= qsa_tree_decode_workspace_bytes(T_cap, Hq, S_splits)`.
template <typename TailT = __half>
inline cudaError_t flash_next_qsa_tree_decode_adaptive(
    const __nv_bfloat16* Q,               // [T_cap, Hq, 256]
    const __nv_bfloat16* K_tree_cur,      // [T_cap, Hkv, 256]
    const __nv_bfloat16* V_tree_cur,      // [T_cap, Hkv, 256]
    const uint32_t*      KV_pages_k4v4,   // [num_pages, Hkv, 128, 256] u32
    const float*         KV_pages_sc,     // [num_pages, Hkv, 128, 8]
    const TailT*         K_tail,          // [tail_pages, Hkv, 512, 256]
    const TailT*         V_tail,          // [tail_pages, Hkv, 512, 256]
    const int32_t*       tail_page_ids,   // [tail_pages]
    int                  tail_pages,
    const int32_t*       page_table,      // [max_pages]
    const int32_t*       d_anchor_pos,    // [1] device `past_len`
    const uint32_t*      d_ancestor_mask, // [T_cap] bit v set iff v is ancestor of u (incl u)
    const int32_t*       sparse_blocks,   // optional [T_cap, n_sparse_blocks]
    int                  n_sparse_blocks,
    const __nv_bfloat16* gate,            // optional [T_cap, Hq, 256]
    void*                workspace,       // >= qsa_tree_decode_workspace_bytes(T_cap, Hq, S_splits)
    __nv_bfloat16*       Y_out,           // [T_cap, Hq, 256]
    int                  T_cap,
    int                  Hq               = kQsaQHeads,
    int                  Hkv              = kQsaKvHeads,
    int                  S_splits         = 32,
    const int32_t*       d_tree_size      = nullptr,
    cudaStream_t         stream           = nullptr
) {
    if (T_cap <= 0 || Hq <= 0 || Hkv <= 0) return cudaSuccess;
    if (S_splits < 1) S_splits = 1;
    if (S_splits > kQsaTreeMaxSplits) S_splits = kQsaTreeMaxSplits;

    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    const size_t ml_b = align_up_256(static_cast<size_t>(T_cap) * Hq * S_splits * sizeof(float));
    float* part_m = reinterpret_cast<float*>(ws);
    float* part_l = reinterpret_cast<float*>(ws + ml_b);
    float* part_o = reinterpret_cast<float*>(ws + ml_b * 2ULL);

    const float scale   = 1.0f / std::sqrt(static_cast<float>(kQsaHeadDim));
    const int gqa       = Hq / Hkv;
    const int n_hq_grp  = (gqa <= 12) ? 1 : ((gqa + 7) >> 3);
    const int threads   = (n_hq_grp == 1) ? (gqa * 32) : 256;

    cudaError_t err = detail::launch_pdl(
        dim3(static_cast<unsigned int>(S_splits * n_hq_grp), static_cast<unsigned int>(Hkv), static_cast<unsigned int>(T_cap)),
        dim3(static_cast<unsigned int>(threads)), 0, stream,
        detail::qsa_tree_decode_split_kernel<TailT>,
        Q, K_tree_cur, V_tree_cur, KV_pages_k4v4, KV_pages_sc,
        K_tail, V_tail, tail_page_ids, tail_pages, page_table,
        d_anchor_pos, d_ancestor_mask, d_tree_size, sparse_blocks, n_sparse_blocks,
        part_m, part_l, part_o, T_cap, Hq, Hkv, scale, S_splits);
    if (err != cudaSuccess) return err;

    return detail::launch_pdl(
        dim3(static_cast<unsigned int>(Hq), static_cast<unsigned int>(T_cap)), dim3(128), 0, stream,
        detail::qsa_tree_decode_reduce_gate_kernel,
        part_m, part_l, part_o, gate, d_tree_size, Y_out, T_cap, Hq, S_splits);
}

// Convenience `DFlash2TreePlanDevice` wrapper for `flash_next_qsa_tree_decode_adaptive`.
template <typename TreePlanT, typename TailT = __half>
inline cudaError_t flash_next_qsa_tree_decode_plan(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* K_tree_cur,
    const __nv_bfloat16* V_tree_cur,
    const uint32_t*      KV_pages_k4v4,
    const float*         KV_pages_sc,
    const TailT*         K_tail,
    const TailT*         V_tail,
    const int32_t*       tail_page_ids,
    int                  tail_pages,
    const int32_t*       page_table,
    const int32_t*       d_anchor_pos,
    const TreePlanT*     d_plan,
    const int32_t*       sparse_blocks,
    int                  n_sparse_blocks,
    const __nv_bfloat16* gate,
    void*                workspace,
    __nv_bfloat16*       Y_out,
    int                  T_cap,
    int                  Hq               = kQsaQHeads,
    int                  Hkv              = kQsaKvHeads,
    int                  S_splits         = 32,
    cudaStream_t         stream           = nullptr
) {
    return flash_next_qsa_tree_decode_adaptive<TailT>(
        Q, K_tree_cur, V_tree_cur, KV_pages_k4v4, KV_pages_sc,
        K_tail, V_tail, tail_page_ids, tail_pages, page_table,
        d_anchor_pos,
        detail::tree_plan_field_ptr<uint32_t>(d_plan, offsetof(TreePlanT, ancestor_mask)),
        sparse_blocks, n_sparse_blocks, gate, workspace, Y_out,
        T_cap, Hq, Hkv, S_splits,
        detail::tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, size)),
        stream);
}

} // namespace optc::kernels::flash_next
