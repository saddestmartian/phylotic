#pragma once
// Option C Kernel #9 — Fast 248,320-Vocab GPU Argmax + Lossless Leviathan Speculative Verifier (`sampler.cuh`)
// Supports exact greedy argmax (`T=1..12` in < 15 us) AND exact lossless speculative token verification
// (accepts all matching draft tokens + 1 bonus token from target distribution with ZERO quality loss!).

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstdlib>

namespace optc::kernels {

// Wave Z4s (W-4): Formally system-ordered GPU->Host token write for zero-copy mapped output polling.
__device__ __forceinline__ void optc_store_release_sys_s32(int32_t* ptr, int32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile int32_t*>(ptr) = val;
#endif
}

// 2-stage block-reduce Argmax over V=248,320 FP32 logits (stage 1: 256 blocks/token -> stage 2: 1 block/token)
__global__ void argmax_stage1_kernel(
    const float* __restrict__ Logits, // [T, V]
    float*   __restrict__ blk_val,    // [T, 256]
    int32_t* __restrict__ blk_idx,    // [T, 256]
    int V
) {
    const int t = blockIdx.y;
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const float* row = Logits + static_cast<size_t>(t) * V;

    float best_v = -1e30f;
    int32_t best_i = 0;
    const int stride = gridDim.x * blockDim.x;
    for (int i = b * blockDim.x + tid; i < V; i += stride) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, o);
        int32_t oi = __shfl_down_sync(0xffffffffu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if ((tid & 31) == 0) { sh_v[tid >> 5] = best_v; sh_i[tid >> 5] = best_i; }
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sh_v[tid] : -1e30f;
        int32_t idx = (tid < 8) ? sh_i[tid] : 0;
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (tid == 0) {
            blk_val[t * gridDim.x + b] = v;
            blk_idx[t * gridDim.x + b] = idx;
        }
    }
}

__global__ void argmax_stage2_kernel(
    const float*   __restrict__ blk_val, // [T, 256]
    const int32_t* __restrict__ blk_idx, // [T, 256]
    int32_t*       __restrict__ out_tok, // [T]
    int n_blocks
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    float v = (tid < n_blocks) ? blk_val[t * n_blocks + tid] : -1e30f;
    int32_t idx = (tid < n_blocks) ? blk_idx[t * n_blocks + tid] : 0;

    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, v, o);
        int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if ((tid & 31) == 0) { sh_v[tid >> 5] = v; sh_i[tid >> 5] = idx; }
    __syncthreads();
    if (tid < 32) {
        float vv = (tid < 8) ? sh_v[tid] : -1e30f;
        int32_t ii = (tid < 8) ? sh_i[tid] : 0;
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, vv, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
            if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
        }
        if (tid == 0) optc_store_release_sys_s32(&out_tok[t], ii);
    }
}

// Greedy Lossless Speculative Verification: compares target argmax[0..T-1] against draft[1..T-1],
// emits exact accepted token count (1..T) and accepted token sequence (including bonus/corrected token)!
__global__ void verify_greedy_spec_kernel(
    const int32_t* __restrict__ target_argmax, // [T] target greedy predictions at positions 0..T-1
    const int32_t* __restrict__ draft_tokens,  // [T] input sequence [cur_tok, d_1, d_2, ..., d_{T-1}]
    int32_t*       __restrict__ out_tokens,    // [T] accepted tokens (valid up to *out_n_accept)
    int32_t*       __restrict__ out_n_accept,  // [1] count in [1..T]
    int T
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int accepted = 0;
    for (int i = 0; i < T - 1; ++i) {
        int32_t pred = target_argmax[i];
        out_tokens[accepted++] = pred;
        if (pred != draft_tokens[i + 1]) {
            *out_n_accept = accepted;
            return;
        }
    }
    // All T-1 draft tokens accepted -> emit T-th bonus token from position T-1!
    out_tokens[accepted++] = target_argmax[T - 1];
    *out_n_accept = accepted;
}

inline void launch_verify_greedy_spec(
    const int32_t* target_argmax, const int32_t* draft_tokens,
    int32_t* out_tokens, int32_t* out_n_accept, int T, cudaStream_t stream = nullptr
) {
    verify_greedy_spec_kernel<<<1, 1, 0, stream>>>(target_argmax, draft_tokens, out_tokens, out_n_accept, T);
}

// ============================================================================
// Philox4x32-10 Counter-Based Top-20 Gumbel-Coupled Speculative Sampler (#206/#240/#303)
//   - Counter-based RNG keyed by (seed, abs_output_pos, token_id) -> 100% stateless & drafter-invariant!
//   - Strict open-interval U in (2^-25, 1 - 2^-25) -> finite G = -log(-log(U)) ALWAYS.
//   - Exact 2-stage Top-K (K <= 20) over V <= 262,144 -> Temperature + Top-P nucleus + Gumbel argmax.
//   - Reuses exact Zero-Replay equality verifier (`preds[i] == drafts[i]`): ZERO residual (p-q)+ table!
// ============================================================================
// ============================================================================
// Wave Z5 Vectorized `float4 LDG.128` + 11-Bit SMEM Radix-Histogram + 256-Entry
// Warp-Bitonic Top-K (K <= 64) + `min_p` + PDL Sampler Helpers (`sampler_detail`)
// ============================================================================
static constexpr int kMaxGumbelTopK      = 20;
static constexpr int kSamplerMaxTopK     = 64;
static constexpr int kSamplerRadixBlocks = 64;  // 64 * 64 = 4,096 <= 256 * 20 = 5,120 (fits existing scratch!)
static constexpr int kSamplerTop20Blocks = 256; // 256 * 20 = 5,120 (100% layout-compatible with legacy stage2!)

// Device-resident dynamic sampling parameters for 100% CUDA-Graphed greedy/sampled/penalized decode!
// Wave Z5: added `min_p` and `repetition_penalty` (default 0.0f -> 100% backward compat with all existing callers!).
struct SampleParamsDevice {
    int32_t  top_k              = 0;
    float    temperature        = 0.0f;
    float    top_p              = 0.0f;
    uint64_t seed               = 0ULL;
    float    presence_penalty   = 0.0f;
    float    frequency_penalty  = 0.0f;
    int32_t  apply_batch_pen    = 0;    // 1 for T>1 speculative verify (counts d_batch_toks[1..t]), 0 otherwise
    float    min_p              = 0.0f; // min-p threshold in (0, 1); 0.0f disables min_p
    float    repetition_penalty = 0.0f; // multiplicative rep penalty (>0 && !=1); 0.0f or 1.0f disables
};

namespace sampler_detail {

inline bool pdl_enabled() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_SAMPLER_PDL");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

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
    dim3 grid, dim3 block, size_t dynamic_smem_bytes, cudaStream_t st,
    KernelFn fn, Args... args
) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    if (pdl_enabled() && pdl_supported()) {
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

__device__ __forceinline__ uint32_t f32_to_sortable(float v) {
    v += 0.0f; // canonicalize -0.0f -> +0.0f so sortable key matches float == tie-breaking
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ float apply_penalties_dev(
    float v,
    int32_t idx,
    const int32_t* __restrict__ token_counts,
    const int32_t* __restrict__ sh_intra,
    int n_intra,
    bool use_pen,
    float pres_pen,
    float freq_pen,
    float rep_pen
) {
    if (isnan(v)) return -3.402823466e+38f;
    if (use_pen) {
        int cnt = __ldg(token_counts + idx);
        for (int u = 0; u < n_intra; ++u) {
            if (sh_intra[u] == idx) ++cnt;
        }
        if (cnt > 0) {
            if (rep_pen > 0.0f && rep_pen != 1.0f) {
                v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
            }
            v -= (pres_pen + freq_pen * static_cast<float>(cnt));
        }
    }
    return (v < -3.402823466e+38f) ? -3.402823466e+38f : v;
}

// Warp-accelerated 64-element descending bitonic sort on shared arrays (key DESC, idx ASC tie-break).
// Only 3 __syncthreads() across the entire 64-element sort (0B spills, 0B stack)!
__device__ __forceinline__ void bitonic_sort_64_desc(
    uint32_t* sh_k, float* sh_v, int32_t* sh_i, int tid
) {
    if (tid < 64) {
        uint32_t my_k = sh_k[tid];
        float    my_v = sh_v[tid];
        int32_t  my_i = sh_i[tid];

        auto warp_bitonic = [&](int size, int start_step) {
            const bool dir_desc = ((tid & size) == 0);
            #pragma unroll
            for (int step = 16; step >= 1; step >>= 1) {
                if (step <= start_step) {
                    const uint32_t pk = __shfl_xor_sync(0xffffffffu, my_k, step);
                    const float    pv = __shfl_xor_sync(0xffffffffu, my_v, step);
                    const int32_t  pi = __shfl_xor_sync(0xffffffffu, my_i, step);
                    const int partner = tid ^ step;
                    const bool keep_better = (tid < partner) ? dir_desc : !dir_desc;
                    const bool my_better   = (my_k > pk) || (my_k == pk && my_i < pi);
                    if (my_better != keep_better) {
                        my_k = pk;
                        my_v = pv;
                        my_i = pi;
                    }
                }
            }
        };

        warp_bitonic(2,  1);
        warp_bitonic(4,  2);
        warp_bitonic(8,  4);
        warp_bitonic(16, 8);
        warp_bitonic(32, 16);

        sh_k[tid] = my_k;
        sh_v[tid] = my_v;
        sh_i[tid] = my_i;
    }
    __syncthreads();
    if (tid < 32) {
        const int partner = tid + 32;
        const uint32_t ka = sh_k[tid], kb = sh_k[partner];
        const int32_t  ia = sh_i[tid], ib = sh_i[partner];
        const bool a_gt_b = (ka > kb) || (ka == kb && ia < ib);
        if (!a_gt_b) {
            const float va = sh_v[tid], vb = sh_v[partner];
            sh_k[tid] = kb; sh_k[partner] = ka;
            sh_v[tid] = vb; sh_v[partner] = va;
            sh_i[tid] = ib; sh_i[partner] = ia;
        }
    }
    __syncthreads();
    if (tid < 64) {
        uint32_t my_k = sh_k[tid];
        float    my_v = sh_v[tid];
        int32_t  my_i = sh_i[tid];
        #pragma unroll
        for (int step = 16; step >= 1; step >>= 1) {
            const uint32_t pk = __shfl_xor_sync(0xffffffffu, my_k, step);
            const float    pv = __shfl_xor_sync(0xffffffffu, my_v, step);
            const int32_t  pi = __shfl_xor_sync(0xffffffffu, my_i, step);
            const int partner = tid ^ step;
            const bool keep_better = (tid < partner); // dir_desc = true for entire 64-element output
            const bool my_better   = (my_k > pk) || (my_k == pk && my_i < pi);
            if (my_better != keep_better) {
                my_k = pk;
                my_v = pv;
                my_i = pi;
            }
        }
        sh_k[tid] = my_k;
        sh_v[tid] = my_v;
        sh_i[tid] = my_i;
    }
    __syncthreads();
}

// Warp-accelerated 256-element descending bitonic sort on shared arrays (key DESC, idx ASC tie-break).
// Only 9 __syncthreads() across the entire 256-element sort (0B spills, 0B stack)!
__device__ __forceinline__ void bitonic_sort_256_desc(
    uint32_t* sh_k, float* sh_v, int32_t* sh_i, int tid
) {
    uint32_t my_k = sh_k[tid];
    float    my_v = sh_v[tid];
    int32_t  my_i = sh_i[tid];

    auto warp_bitonic = [&](int size, int start_step) {
        const bool dir_desc = ((tid & size) == 0);
        #pragma unroll
        for (int step = 16; step >= 1; step >>= 1) {
            if (step <= start_step) {
                const uint32_t pk = __shfl_xor_sync(0xffffffffu, my_k, step);
                const float    pv = __shfl_xor_sync(0xffffffffu, my_v, step);
                const int32_t  pi = __shfl_xor_sync(0xffffffffu, my_i, step);
                const int partner = tid ^ step;
                const bool keep_better = (tid < partner) ? dir_desc : !dir_desc;
                const bool my_better   = (my_k > pk) || (my_k == pk && my_i < pi);
                if (my_better != keep_better) {
                    my_k = pk;
                    my_v = pv;
                    my_i = pi;
                }
            }
        }
    };

    // Stages size = 2, 4, 8, 16, 32: pure warp shuffle (0 __syncthreads()!)
    warp_bitonic(2,  1);
    warp_bitonic(4,  2);
    warp_bitonic(8,  4);
    warp_bitonic(16, 8);
    warp_bitonic(32, 16);

    // Stages size = 64, 128, 256: SMEM for step >= 32, then warp shuffle for step <= 16
    #pragma unroll
    for (int stage = 0; stage < 3; ++stage) {
        const int size = 64 << stage;
        const bool dir_desc = ((tid & size) == 0);
        sh_k[tid] = my_k;
        sh_v[tid] = my_v;
        sh_i[tid] = my_i;
        __syncthreads();
        for (int step = size >> 1; step >= 32; step >>= 1) {
            const int partner = tid ^ step;
            if (partner > tid) {
                const uint32_t ka = sh_k[tid], kb = sh_k[partner];
                const int32_t  ia = sh_i[tid], ib = sh_i[partner];
                const bool a_gt_b = (ka > kb) || (ka == kb && ia < ib);
                if (dir_desc ? (!a_gt_b) : a_gt_b) {
                    const float va = sh_v[tid], vb = sh_v[partner];
                    sh_k[tid] = kb; sh_k[partner] = ka;
                    sh_v[tid] = vb; sh_v[partner] = va;
                    sh_i[tid] = ib; sh_i[partner] = ia;
                }
            }
            __syncthreads();
        }
        my_k = sh_k[tid];
        my_v = sh_v[tid];
        my_i = sh_i[tid];
        warp_bitonic(size, 16);
    }

    sh_k[tid] = my_k;
    sh_v[tid] = my_v;
    sh_i[tid] = my_i;
    __syncthreads();
}

} // namespace sampler_detail

// Wave Z5 Vectorized `float4 LDG.128` + PDL 2-Stage Argmax (0B spills, 0B stack, bit-exact tie-break!)
static __global__ __launch_bounds__(256, 4)
void argmax_vec4_stage1_kernel(
    const float* __restrict__ Logits, // [T, V]
    float*   __restrict__ blk_val,    // [T, 256]
    int32_t* __restrict__ blk_idx,    // [T, 256]
    int V
) {
    const int t   = static_cast<int>(blockIdx.y);
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    sampler_detail::pdl_wait();

    const float* row = Logits + static_cast<size_t>(t) * static_cast<size_t>(V);
    float   best_v = -3.402823466e+38f;
    int32_t best_i = 0x7fffffff;

    const bool vec4_ok = ((V & 3) == 0) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    if (vec4_ok) {
        const int v4 = V >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        constexpr int stride4 = 256 * 256;
        for (int i4 = b * 256 + tid; i4 < v4; i4 += stride4) {
            const float4 f = __ldg(row4 + i4);
            const int32_t base = i4 << 2;
            const float v0 = isnan(f.x) ? -3.402823466e+38f : f.x;
            const float v1 = isnan(f.y) ? -3.402823466e+38f : f.y;
            const float v2 = isnan(f.z) ? -3.402823466e+38f : f.z;
            const float v3 = isnan(f.w) ? -3.402823466e+38f : f.w;
            if (v0 > best_v || (v0 == best_v && (base + 0) < best_i)) { best_v = v0; best_i = base + 0; }
            if (v1 > best_v || (v1 == best_v && (base + 1) < best_i)) { best_v = v1; best_i = base + 1; }
            if (v2 > best_v || (v2 == best_v && (base + 2) < best_i)) { best_v = v2; best_i = base + 2; }
            if (v3 > best_v || (v3 == best_v && (base + 3) < best_i)) { best_v = v3; best_i = base + 3; }
        }
    } else {
        constexpr int stride = 256 * 256;
        for (int i = b * 256 + tid; i < V; i += stride) {
            const float raw = __ldg(row + i);
            const float v = isnan(raw) ? -3.402823466e+38f : raw;
            if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float   ov = __shfl_down_sync(0xffffffffu, best_v, o);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    if (ln == 0) { sh_v[wp] = best_v; sh_i[wp] = best_i; }
    __syncthreads();
    if (tid < 32) {
        float   v   = (tid < 8) ? sh_v[tid] : -3.402823466e+38f;
        int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, v, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (tid == 0) {
            blk_val[static_cast<size_t>(t) * 256 + b] = v;
            blk_idx[static_cast<size_t>(t) * 256 + b] = idx;
        }
    }
    __syncthreads();
    sampler_detail::pdl_trigger();
}

static __global__ __launch_bounds__(256, 4)
void argmax_vec4_stage2_kernel(
    const float*   __restrict__ blk_val, // [T, 256]
    const int32_t* __restrict__ blk_idx, // [T, 256]
    int32_t*       __restrict__ out_tok, // [T]
    int n_blocks
) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    sampler_detail::pdl_wait();

    float   v   = (tid < n_blocks) ? __ldg(blk_val + static_cast<size_t>(t) * n_blocks + tid) : -3.402823466e+38f;
    int32_t idx = (tid < n_blocks) ? __ldg(blk_idx + static_cast<size_t>(t) * n_blocks + tid) : 0x7fffffff;

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float   ov = __shfl_down_sync(0xffffffffu, v, o);
        const int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    if (ln == 0) { sh_v[wp] = v; sh_i[wp] = idx; }
    __syncthreads();
    if (tid < 32) {
        float   vv = (tid < 8) ? sh_v[tid] : -3.402823466e+38f;
        int32_t ii = (tid < 8) ? sh_i[tid] : 0x7fffffff;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, vv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
            if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
        }
        if (tid == 0) {
            optc_store_release_sys_s32(&out_tok[t], (ii == 0x7fffffff) ? 0 : ii);
        }
    }
    __syncthreads();
    sampler_detail::pdl_trigger();
}

inline void launch_argmax_248k(
    const float* Logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    int32_t* out_tok, int T, int V, cudaStream_t stream = nullptr
) {
    if (T <= 0 || V <= 0) return;
    constexpr int NB = 256;
    sampler_detail::launch_pdl(
        dim3(NB, T), dim3(256), 0, stream,
        argmax_vec4_stage1_kernel, Logits, blk_val_scratch, blk_idx_scratch, V);
    sampler_detail::launch_pdl(
        dim3(T), dim3(256), 0, stream,
        argmax_vec4_stage2_kernel, blk_val_scratch, blk_idx_scratch, out_tok, NB);
}

__global__ void increment_token_counts_kernel(
    int32_t* __restrict__ counts,
    const int32_t* __restrict__ toks,
    int n,
    int V
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int i = 0; i < n; ++i) {
        int32_t id = toks[i];
        if (id >= 0 && id < V) counts[id] += 1;
    }
}

__host__ __device__ __forceinline__ float philox4x32_10_gumbel(
    uint64_t seed, uint32_t abs_pos, uint32_t token_id
) {
    uint32_t c0 = token_id;
    uint32_t c1 = abs_pos;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
        uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    // Map upper 24 bits to strict open interval (0, 1): [0.5/2^24, (2^24 - 0.5)/2^24]
    float u = (static_cast<float>(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}

// Host/CPU helper for drafter & exact verification tests: exact same Top-K (K <= 64) + Min-P + Top-P + Philox Gumbel rule!
inline int32_t sample_topk_gumbel_host(
    const float* top_v, const int32_t* top_i, int K_top,
    float temperature, float top_p, uint64_t seed, uint32_t abs_pos,
    float min_p = 0.0f
) {
    if (K_top <= 0) return 0;
    if (K_top > kSamplerMaxTopK) K_top = kSamplerMaxTopK;
    if (temperature <= 0.0f || K_top == 1) return top_i[0];
    const float inv_t = 1.0f / ((temperature > 1e-5f) ? temperature : 1e-5f);
    const float v0 = top_v[0];
    float probs[kSamplerMaxTopK];
    float sum_p = 0.0f;
    for (int k = 0; k < K_top; ++k) {
        probs[k] = expf((top_v[k] - v0) * inv_t);
        sum_p += probs[k];
    }
    int eff_k = K_top;
    if (min_p > 0.0f) {
        const float min_thresh = min_p * probs[0];
        int mk = 1;
        for (int k = 1; k < eff_k; ++k) {
            if (probs[k] >= min_thresh) mk = k + 1;
            else break;
        }
        eff_k = mk;
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        const float p_thresh = top_p * sum_p;
        float cum = 0.0f;
        int pk = 1;
        for (int k = 0; k < eff_k; ++k) {
            if (k > 0 && cum >= p_thresh) break;
            cum += probs[k];
            pk = k + 1;
        }
        eff_k = pk;
    }
    float best_sc = -3.402823466e+38f;
    int32_t best_tok = top_i[0];
    for (int k = 0; k < eff_k; ++k) {
        float sc = (top_v[k] - v0) * inv_t + philox4x32_10_gumbel(seed, abs_pos, static_cast<uint32_t>(top_i[k]));
        if (sc > best_sc || (sc == best_sc && top_i[k] < best_tok)) {
            best_sc = sc;
            best_tok = top_i[k];
        }
    }
    return best_tok;
}

inline int32_t sample_top20_gumbel_host(
    const float* top_v, const int32_t* top_i, int K_top,
    float temperature, float top_p, uint64_t seed, uint32_t abs_pos,
    float min_p = 0.0f
) {
    if (K_top > kMaxGumbelTopK) K_top = kMaxGumbelTopK;
    return sample_topk_gumbel_host(top_v, top_i, K_top, temperature, top_p, seed, abs_pos, min_p);
}

// Stage 1: 256 blocks/token x 256 threads/block -> exact per-block Top-K (K <= 20, V <= 262,144)!
// Optional fused additive presence_penalty / frequency_penalty (zero overhead when penalties == 0 or temp <= 0!).
__global__ void sample_top20_stage1_kernel(
    const float* __restrict__ Logits, // [T, V]
    float*   __restrict__ blk_val,    // [T, 256, K_top]
    int32_t* __restrict__ blk_idx,    // [T, 256, K_top]
    int V,
    int K_top,
    const int32_t* __restrict__ token_counts = nullptr, // optional [V] generated token counts
    const int32_t* __restrict__ batch_toks   = nullptr, // optional [T] spec batch [anchor, d_1, ..., d_{T-1}]
    float presence_penalty = 0.0f,
    float frequency_penalty = 0.0f,
    int apply_batch_pen = 0
) {
    const int t = blockIdx.y;
    const int b = blockIdx.x; // 0..255
    const int tid = threadIdx.x; // 0..255
    const float* row = Logits + static_cast<size_t>(t) * V;
    const bool use_pen = (token_counts != nullptr) && (presence_penalty != 0.0f || frequency_penalty != 0.0f);

    int32_t intra[16];
    const int n_intra = (use_pen && apply_batch_pen && batch_toks != nullptr && t > 0) ? min(t, 16) : 0;
    for (int u = 0; u < n_intra; ++u) intra[u] = batch_toks[u + 1];

    // 256 * 256 * 4 = 262,144 >= 248,320 -> every vocab element sits in 4 registers!
    float r_v[4];
    int32_t r_i[4];
    const int base = b * 256 + tid;
    constexpr int stride = 256 * 256;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int idx = base + m * stride;
        if (idx < V) {
            float v = row[idx];
            if (use_pen) {
                int cnt = __ldg(token_counts + idx);
                for (int u = 0; u < n_intra; ++u) {
                    if (intra[u] == idx) ++cnt;
                }
                if (cnt > 0) {
                    v -= (presence_penalty + frequency_penalty * static_cast<float>(cnt));
                }
            }
            r_v[m] = v;
            r_i[m] = idx;
        } else {
            r_v[m] = -1e30f;
            r_i[m] = 0x7fffffff;
        }
    }

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_win_i;

    const size_t out_base = (static_cast<size_t>(t) * 256 + b) * K_top;
    for (int k = 0; k < K_top; ++k) {
        float bv = r_v[0];
        int32_t bi = r_i[0];
        #pragma unroll
        for (int m = 1; m < 4; ++m) {
            if (r_v[m] > bv || (r_v[m] == bv && r_i[m] < bi)) { bv = r_v[m]; bi = r_i[m]; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; }
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, o);
                int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (tid == 0) {
                blk_val[out_base + k] = v;
                blk_idx[out_base + k] = idx;
                sh_win_i = idx;
            }
        }
        __syncthreads();
        int32_t win = sh_win_i;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (r_i[m] == win) { r_v[m] = -1e30f; r_i[m] = 0x7fffffff; }
        }
    }
}

// Device-param Stage 1 variant: reads SampleParamsDevice from GPU memory -> 100% CUDA-Graph-capturable across ANY temp/top_k/seed/penalty!
__global__ void sample_top20_stage1_dev_kernel(
    const float* __restrict__ Logits,
    float*   __restrict__ blk_val,
    int32_t* __restrict__ blk_idx,
    int V,
    const SampleParamsDevice* __restrict__ d_params,
    const int32_t* __restrict__ token_counts,
    const int32_t* __restrict__ batch_toks
) {
    const SampleParamsDevice p = *d_params;
    const bool greedy = (p.temperature <= 0.0f || p.top_k <= 1);
    const int K_top = greedy ? 1 : min(max(p.top_k, 1), kMaxGumbelTopK);
    const bool use_pen = (!greedy) && (token_counts != nullptr) && (p.presence_penalty != 0.0f || p.frequency_penalty != 0.0f);

    const int t = blockIdx.y;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = Logits + static_cast<size_t>(t) * V;

    int32_t intra[16];
    const int n_intra = (use_pen && p.apply_batch_pen && batch_toks != nullptr && t > 0) ? min(t, 16) : 0;
    for (int u = 0; u < n_intra; ++u) intra[u] = batch_toks[u + 1];

    float r_v[4];
    int32_t r_i[4];
    const int base = b * 256 + tid;
    constexpr int stride = 256 * 256;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int idx = base + m * stride;
        if (idx < V) {
            float v = row[idx];
            if (use_pen) {
                int cnt = __ldg(token_counts + idx);
                for (int u = 0; u < n_intra; ++u) {
                    if (intra[u] == idx) ++cnt;
                }
                if (cnt > 0) v -= (p.presence_penalty + p.frequency_penalty * static_cast<float>(cnt));
            }
            r_v[m] = v;
            r_i[m] = idx;
        } else {
            r_v[m] = -1e30f;
            r_i[m] = 0x7fffffff;
        }
    }

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_win_i;

    const size_t out_base = (static_cast<size_t>(t) * 256 + b) * K_top;
    for (int k = 0; k < K_top; ++k) {
        float bv = r_v[0];
        int32_t bi = r_i[0];
        #pragma unroll
        for (int m = 1; m < 4; ++m) {
            if (r_v[m] > bv || (r_v[m] == bv && r_i[m] < bi)) { bv = r_v[m]; bi = r_i[m]; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; }
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, o);
                int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (tid == 0) {
                blk_val[out_base + k] = v;
                blk_idx[out_base + k] = idx;
                sh_win_i = idx;
            }
        }
        __syncthreads();
        if (k + 1 < K_top) {
            int32_t win = sh_win_i;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (r_i[m] == win) { r_v[m] = -1e30f; r_i[m] = 0x7fffffff; }
            }
        }
    }
}

// Stage 2: Exact merge of 256 sorted Top-K streams -> exact global Top-K + Top-P + Philox Gumbel selection!
__global__ void sample_top20_gumbel_stage2_kernel(
    const float*   __restrict__ blk_val, // [T, 256, K_top]
    const int32_t* __restrict__ blk_idx, // [T, 256, K_top]
    const int32_t* __restrict__ pos_ids, // [T] absolute output position (keyed into Philox!)
    int32_t*       __restrict__ out_tok, // [T]
    int K_top,
    float temperature,
    float top_p,
    uint64_t seed
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 (1 thread per Stage-1 block!)
    const size_t my_base = (static_cast<size_t>(t) * 256 + tid) * K_top;

    int ptr = 0;
    float cur_v = blk_val[my_base];
    int32_t cur_i = blk_idx[my_base];

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_b[8];
    __shared__ int32_t sh_win_b;
    __shared__ float sh_top_v[kMaxGumbelTopK];
    __shared__ int32_t sh_top_i[kMaxGumbelTopK];

    for (int k = 0; k < K_top; ++k) {
        float bv = cur_v;
        int32_t bi = cur_i;
        int32_t bb = tid;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            int32_t ob = __shfl_down_sync(0xffffffffu, bb, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bb = ob; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; sh_b[tid >> 5] = bb; }
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            int32_t blk = (tid < 8) ? sh_b[tid] : 0;
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, o);
                int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                int32_t ob = __shfl_down_sync(0xffffffffu, blk, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; blk = ob; }
            }
            if (tid == 0) {
                sh_top_v[k] = v;
                sh_top_i[k] = idx;
                sh_win_b = blk;
            }
        }
        __syncthreads();
        if (tid == sh_win_b) {
            ++ptr;
            if (ptr < K_top) {
                cur_v = blk_val[my_base + ptr];
                cur_i = blk_idx[my_base + ptr];
            } else {
                cur_v = -1e30f;
                cur_i = 0x7fffffff;
            }
        }
    }

    if (tid == 0) {
        if (temperature <= 0.0f || K_top <= 1) {
            optc_store_release_sys_s32(&out_tok[t], sh_top_i[0]);
            return;
        }
        const float inv_t = 1.0f / temperature;
        const float v0 = sh_top_v[0];
        float probs[kMaxGumbelTopK];
        float sum_p = 0.0f;
        for (int k = 0; k < K_top; ++k) {
            probs[k] = __expf((sh_top_v[k] - v0) * inv_t);
            sum_p += probs[k];
        }
        const float p_thresh = top_p * sum_p;
        const uint32_t abs_pos = static_cast<uint32_t>(pos_ids[t]);
        float cum = 0.0f;
        float best_sc = -1e30f;
        int32_t best_tok = sh_top_i[0];
        for (int k = 0; k < K_top; ++k) {
            if (k > 0 && top_p < 1.0f && cum >= p_thresh) break;
            cum += probs[k];
            float sc = (sh_top_v[k] - v0) * inv_t + philox4x32_10_gumbel(seed, abs_pos, static_cast<uint32_t>(sh_top_i[k]));
            if (sc > best_sc || (sc == best_sc && sh_top_i[k] < best_tok)) {
                best_sc = sc;
                best_tok = sh_top_i[k];
            }
        }
        optc_store_release_sys_s32(&out_tok[t], best_tok);
    }
}

__global__ void sample_top20_gumbel_stage2_dev_kernel(
    const float*   __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    const int32_t* __restrict__ pos_ids,
    int32_t*       __restrict__ out_tok,
    const SampleParamsDevice* __restrict__ d_params
) {
    const SampleParamsDevice p = *d_params;
    const bool greedy = (p.temperature <= 0.0f || p.top_k <= 1);
    const int K_top = greedy ? 1 : min(max(p.top_k, 1), kMaxGumbelTopK);

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t my_base = (static_cast<size_t>(t) * 256 + tid) * K_top;

    int ptr = 0;
    float cur_v = blk_val[my_base];
    int32_t cur_i = blk_idx[my_base];

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_b[8];
    __shared__ int32_t sh_win_b;
    __shared__ float sh_top_v[kMaxGumbelTopK];
    __shared__ int32_t sh_top_i[kMaxGumbelTopK];

    for (int k = 0; k < K_top; ++k) {
        float bv = cur_v;
        int32_t bi = cur_i;
        int32_t bb = tid;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            int32_t ob = __shfl_down_sync(0xffffffffu, bb, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bb = ob; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; sh_b[tid >> 5] = bb; }
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            int32_t blk = (tid < 8) ? sh_b[tid] : 0;
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, o);
                int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                int32_t ob = __shfl_down_sync(0xffffffffu, blk, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; blk = ob; }
            }
            if (tid == 0) {
                sh_top_v[k] = v;
                sh_top_i[k] = idx;
                sh_win_b = blk;
            }
        }
        __syncthreads();
        if (k + 1 < K_top && tid == sh_win_b) {
            ++ptr;
            if (ptr < K_top) {
                cur_v = blk_val[my_base + ptr];
                cur_i = blk_idx[my_base + ptr];
            } else {
                cur_v = -1e30f;
                cur_i = 0x7fffffff;
            }
        }
    }

    if (tid == 0) {
        if (greedy) {
            optc_store_release_sys_s32(&out_tok[t], sh_top_i[0]);
            return;
        }
        const float inv_t = 1.0f / p.temperature;
        const float v0 = sh_top_v[0];
        float probs[kMaxGumbelTopK];
        float sum_p = 0.0f;
        for (int k = 0; k < K_top; ++k) {
            probs[k] = __expf((sh_top_v[k] - v0) * inv_t);
            sum_p += probs[k];
        }
        const float p_thresh = p.top_p * sum_p;
        const uint32_t abs_pos = (pos_ids != nullptr) ? static_cast<uint32_t>(pos_ids[t]) : static_cast<uint32_t>(t);
        float cum = 0.0f;
        float best_sc = -1e30f;
        int32_t best_tok = sh_top_i[0];
        for (int k = 0; k < K_top; ++k) {
            if (k > 0 && p.top_p < 1.0f && cum >= p_thresh) break;
            cum += probs[k];
            float sc = (sh_top_v[k] - v0) * inv_t + philox4x32_10_gumbel(p.seed, abs_pos, static_cast<uint32_t>(sh_top_i[k]));
            if (sc > best_sc || (sc == best_sc && sh_top_i[k] < best_tok)) {
                best_sc = sc;
                best_tok = sh_top_i[k];
            }
        }
        optc_store_release_sys_s32(&out_tok[t], best_tok);
    }
}

// Stage 2 (General n_blocks <= 1024, e.g. 680 CTAs = 170 SMs x 4): Exact merge of n_blocks sorted Top-K streams!
__global__ void __launch_bounds__(256, 4) sample_top20_gumbel_stage2_nblk_kernel(
    const float*   __restrict__ blk_val, // [T, n_blocks, K_top]
    const int32_t* __restrict__ blk_idx, // [T, n_blocks, K_top]
    const int32_t* __restrict__ pos_ids, // [T]
    int32_t*       __restrict__ out_tok, // [T]
    int n_blocks,
    int K_top,
    float temperature,
    float top_p,
    uint64_t seed
) {
    constexpr int kMaxSlots = 4; // supports up to 256 * 4 = 1024 blocks (680 -> 3 slots)
    const int t   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const size_t tok_base = static_cast<size_t>(t) * static_cast<size_t>(n_blocks) * static_cast<size_t>(K_top);

    int     ptr[kMaxSlots];
    float   cv[kMaxSlots];
    int32_t ci[kMaxSlots];
    #pragma unroll
    for (int s = 0; s < kMaxSlots; ++s) {
        ptr[s] = 0;
        const int b = tid + s * 256;
        if (b < n_blocks) {
            const size_t off = tok_base + static_cast<size_t>(b) * K_top;
            cv[s] = blk_val[off];
            ci[s] = blk_idx[off];
        } else {
            cv[s] = -1e30f;
            ci[s] = 0x7fffffff;
        }
    }

    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_b[8];
    __shared__ int32_t sh_win_b;
    __shared__ float   sh_top_v[kMaxGumbelTopK];
    __shared__ int32_t sh_top_i[kMaxGumbelTopK];

    for (int k = 0; k < K_top; ++k) {
        float   bv = cv[0];
        int32_t bi = ci[0];
        int32_t bb = tid;
        #pragma unroll
        for (int s = 1; s < kMaxSlots; ++s) {
            if (cv[s] > bv || (cv[s] == bv && ci[s] < bi)) {
                bv = cv[s];
                bi = ci[s];
                bb = tid + s * 256;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            const int32_t ob = __shfl_down_sync(0xffffffffu, bb, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bb = ob; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; sh_b[tid >> 5] = bb; }
        __syncthreads();
        if (tid < 32) {
            float   v   = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            int32_t blk = (tid < 8) ? sh_b[tid] : 0;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, v, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                const int32_t ob = __shfl_down_sync(0xffffffffu, blk, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; blk = ob; }
            }
            if (tid == 0) {
                sh_top_v[k] = v;
                sh_top_i[k] = idx;
                sh_win_b    = blk;
            }
        }
        __syncthreads();
        const int wb = sh_win_b;
        if (k + 1 < K_top && (wb & 255) == tid) {
            const int ws = wb >> 8;
            #pragma unroll
            for (int s = 0; s < kMaxSlots; ++s) {
                if (s == ws) {
                    ++ptr[s];
                    if (ptr[s] < K_top) {
                        const size_t off = tok_base + static_cast<size_t>(wb) * K_top + ptr[s];
                        cv[s] = blk_val[off];
                        ci[s] = blk_idx[off];
                    } else {
                        cv[s] = -1e30f;
                        ci[s] = 0x7fffffff;
                    }
                }
            }
        }
    }

    if (tid == 0) {
        if (temperature <= 0.0f || K_top <= 1) {
            optc_store_release_sys_s32(&out_tok[t], sh_top_i[0]);
            return;
        }
        const float inv_t = 1.0f / temperature;
        const float v0 = sh_top_v[0];
        float probs[kMaxGumbelTopK];
        float sum_p = 0.0f;
        for (int k = 0; k < K_top; ++k) {
            probs[k] = __expf((sh_top_v[k] - v0) * inv_t);
            sum_p += probs[k];
        }
        const float p_thresh = top_p * sum_p;
        const uint32_t abs_pos = static_cast<uint32_t>(pos_ids[t]);
        float cum = 0.0f;
        float best_sc = -1e30f;
        int32_t best_tok = sh_top_i[0];
        for (int k = 0; k < K_top; ++k) {
            if (k > 0 && top_p < 1.0f && cum >= p_thresh) break;
            cum += probs[k];
            float sc = (sh_top_v[k] - v0) * inv_t + philox4x32_10_gumbel(seed, abs_pos, static_cast<uint32_t>(sh_top_i[k]));
            if (sc > best_sc || (sc == best_sc && sh_top_i[k] < best_tok)) {
                best_sc = sc;
                best_tok = sh_top_i[k];
            }
        }
        optc_store_release_sys_s32(&out_tok[t], best_tok);
    }
}

__global__ void __launch_bounds__(256, 4) sample_top20_gumbel_stage2_nblk_dev_kernel(
    const float*   __restrict__ blk_val, // [T, n_blocks, K_top]
    const int32_t* __restrict__ blk_idx, // [T, n_blocks, K_top]
    const int32_t* __restrict__ pos_ids, // [T]
    int32_t*       __restrict__ out_tok, // [T]
    int n_blocks,
    const SampleParamsDevice* __restrict__ d_params
) {
    constexpr int kMaxSlots = 4;
    const SampleParamsDevice p = *d_params;
    const bool greedy = (p.temperature <= 0.0f || p.top_k <= 1);
    const int K_top = greedy ? 1 : min(max(p.top_k, 1), kMaxGumbelTopK);

    const int t   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const size_t tok_base = static_cast<size_t>(t) * static_cast<size_t>(n_blocks) * static_cast<size_t>(K_top);

    int     ptr[kMaxSlots];
    float   cv[kMaxSlots];
    int32_t ci[kMaxSlots];
    #pragma unroll
    for (int s = 0; s < kMaxSlots; ++s) {
        ptr[s] = 0;
        const int b = tid + s * 256;
        if (b < n_blocks) {
            const size_t off = tok_base + static_cast<size_t>(b) * K_top;
            cv[s] = blk_val[off];
            ci[s] = blk_idx[off];
        } else {
            cv[s] = -1e30f;
            ci[s] = 0x7fffffff;
        }
    }

    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_b[8];
    __shared__ int32_t sh_win_b;
    __shared__ float   sh_top_v[kMaxGumbelTopK];
    __shared__ int32_t sh_top_i[kMaxGumbelTopK];

    for (int k = 0; k < K_top; ++k) {
        float   bv = cv[0];
        int32_t bi = ci[0];
        int32_t bb = tid;
        #pragma unroll
        for (int s = 1; s < kMaxSlots; ++s) {
            if (cv[s] > bv || (cv[s] == bv && ci[s] < bi)) {
                bv = cv[s];
                bi = ci[s];
                bb = tid + s * 256;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            const int32_t ob = __shfl_down_sync(0xffffffffu, bb, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bb = ob; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; sh_b[tid >> 5] = bb; }
        __syncthreads();
        if (tid < 32) {
            float   v   = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            int32_t blk = (tid < 8) ? sh_b[tid] : 0;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, v, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                const int32_t ob = __shfl_down_sync(0xffffffffu, blk, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; blk = ob; }
            }
            if (tid == 0) {
                sh_top_v[k] = v;
                sh_top_i[k] = idx;
                sh_win_b    = blk;
            }
        }
        __syncthreads();
        const int wb = sh_win_b;
        if (k + 1 < K_top && (wb & 255) == tid) {
            const int ws = wb >> 8;
            #pragma unroll
            for (int s = 0; s < kMaxSlots; ++s) {
                if (s == ws) {
                    ++ptr[s];
                    if (ptr[s] < K_top) {
                        const size_t off = tok_base + static_cast<size_t>(wb) * K_top + ptr[s];
                        cv[s] = blk_val[off];
                        ci[s] = blk_idx[off];
                    } else {
                        cv[s] = -1e30f;
                        ci[s] = 0x7fffffff;
                    }
                }
            }
        }
    }

    if (tid == 0) {
        if (greedy) {
            optc_store_release_sys_s32(&out_tok[t], sh_top_i[0]);
            return;
        }
        const float inv_t = 1.0f / p.temperature;
        const float v0 = sh_top_v[0];
        float probs[kMaxGumbelTopK];
        float sum_p = 0.0f;
        for (int k = 0; k < K_top; ++k) {
            probs[k] = __expf((sh_top_v[k] - v0) * inv_t);
            sum_p += probs[k];
        }
        const float p_thresh = p.top_p * sum_p;
        const uint32_t abs_pos = (pos_ids != nullptr) ? static_cast<uint32_t>(pos_ids[t]) : static_cast<uint32_t>(t);
        float cum = 0.0f;
        float best_sc = -1e30f;
        int32_t best_tok = sh_top_i[0];
        for (int k = 0; k < K_top; ++k) {
            if (k > 0 && p.top_p < 1.0f && cum >= p_thresh) break;
            cum += probs[k];
            float sc = (sh_top_v[k] - v0) * inv_t + philox4x32_10_gumbel(p.seed, abs_pos, static_cast<uint32_t>(sh_top_i[k]));
            if (sc > best_sc || (sc == best_sc && sh_top_i[k] < best_tok)) {
                best_sc = sc;
                best_tok = sh_top_i[k];
            }
        }
        optc_store_release_sys_s32(&out_tok[t], best_tok);
    }
}

// Wave G2b: Single-Sync Sampled Spec-Verify Target Top-K Distribution (100% CUDA-Graphable!)
// Runs Stage-2 Top-K + Temperature + Min-P + Top-P Nucleus directly into mapped pinned `TargetTopKDist[T]`
// inside `spec_verify_sampled_graphs[T]`, eliminating the discarded Gumbel Stage-2 kernel and the
// second `cudaStreamSynchronize` WDDM round-trip!
struct TargetTopKDist {
    int32_t count;
    int32_t tok_ids[kMaxGumbelTopK];
    float   probs[kMaxGumbelTopK];
};

// Wave Z5: Extended Top-64 distribution struct for K <= 64 + min_p sampling/verification!
struct TargetTopK64Dist {
    int32_t count;
    int32_t tok_ids[kSamplerMaxTopK];
    float   probs[kSamplerMaxTopK];
};

// ============================================================================
// Wave Z5 Vectorized `float4 LDG.128` + Register-Presort / Threshold-Filter +
// 64/256-Entry Warp-Bitonic Top-K (K <= 64) + `min_p` + PDL Sampler Kernels
// (`<= 3.6 KB` SMEM, `0` histogram atomics, `0 B` spills/stack/lmem!)
//   - `NB = 256, MAX_K = 20`: 1 `float4`/thread at V <= 262,144, `[T, 256, K]` layout
//     (100% compatible with legacy `extract_target_topk_probs_stage2_kernel`!)
//   - `NB = 64,  MAX_K = 64`: 4 `float4`s/thread at V <= 262,144, `[T, 64, K]` layout
//     (`64 * 64 = 4,096 <= 256 * 20 = 5,120`, fits inside existing `argmax_blk_val/idx`!)
// ============================================================================
template <int NB, int MAX_K>
static __global__ __launch_bounds__(256, (NB == 256) ? 4 : 3)
void sampler_radix_stage1_kernel(
    const float*              __restrict__ Logits,       // [T, V]
    float*                    __restrict__ blk_val,      // [T, NB, K]
    int32_t*                  __restrict__ blk_idx,      // [T, NB, K]
    int                                    V,
    const SampleParamsDevice* __restrict__ d_params,     // optional device params (CUDA Graph!)
    SampleParamsDevice                     h_params,     // fallback host params when d_params == nullptr
    const int32_t*            __restrict__ token_counts, // optional [V]
    const int32_t*            __restrict__ batch_toks    // optional [T]
) {
    const int t   = static_cast<int>(blockIdx.y);
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    __shared__ uint32_t sh_cand_k[256];
    __shared__ float    sh_cand_v[256];
    __shared__ int32_t  sh_cand_i[256];
    __shared__ uint32_t sh_warp_sum[8];
    __shared__ int32_t  sh_intra[64];
    __shared__ int32_t  sh_cand_cnt;

    sampler_detail::pdl_wait();

    const SampleParamsDevice p = (d_params != nullptr) ? *d_params : h_params;
    const bool greedy = (p.temperature <= 0.0f || p.top_k <= 1);
    const int  K      = greedy ? 1 : min(max(p.top_k, 1), MAX_K);
    const bool has_rep_pen = (p.repetition_penalty > 0.0f && p.repetition_penalty != 1.0f);
    const bool use_pen = (!greedy) && (token_counts != nullptr)
                      && (p.presence_penalty != 0.0f || p.frequency_penalty != 0.0f || has_rep_pen);

    const int n_intra = (use_pen && p.apply_batch_pen && batch_toks != nullptr && t > 0) ? min(t, 64) : 0;
    if (n_intra > 0) {
        if (tid < n_intra) sh_intra[tid] = __ldg(batch_toks + tid + 1);
        __syncthreads();
    }

    const float* row = Logits + static_cast<size_t>(t) * static_cast<size_t>(V);
    const size_t out_base = (static_cast<size_t>(t) * static_cast<size_t>(NB) + static_cast<size_t>(b)) * static_cast<size_t>(K);

    // Partition [0, V) into NB contiguous 4-aligned slices
    const int chunk = (((V + NB - 1) / NB) + 3) & ~3;
    const int s_beg = b * chunk;
    const int s_end = min(V, s_beg + chunk);
    const int s_len = max(0, s_end - s_beg);

    if (s_len == 0) {
        if (tid < K) {
            blk_val[out_base + tid] = -3.402823466e+38f;
            blk_idx[out_base + tid] = 0x7fffffff;
        }
        __syncthreads();
        sampler_detail::pdl_trigger();
        return;
    }

    const bool vec4_ok = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int  eff_k   = min(K, s_len);

    auto load4 = [&](int32_t base_i) -> float4 {
        if (base_i >= s_end) return make_float4(-3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f);
        float4 f;
        if (vec4_ok && (base_i + 4 <= s_end)) {
            f = __ldg(reinterpret_cast<const float4*>(row + base_i));
        } else {
            f.x = (base_i + 0 < s_end) ? __ldg(row + base_i + 0) : -3.402823466e+38f;
            f.y = (base_i + 1 < s_end) ? __ldg(row + base_i + 1) : -3.402823466e+38f;
            f.z = (base_i + 2 < s_end) ? __ldg(row + base_i + 2) : -3.402823466e+38f;
            f.w = (base_i + 3 < s_end) ? __ldg(row + base_i + 3) : -3.402823466e+38f;
        }
        if (base_i + 0 < s_end) f.x = sampler_detail::apply_penalties_dev(f.x, base_i + 0, token_counts, sh_intra, n_intra, use_pen, p.presence_penalty, p.frequency_penalty, p.repetition_penalty);
        if (base_i + 1 < s_end) f.y = sampler_detail::apply_penalties_dev(f.y, base_i + 1, token_counts, sh_intra, n_intra, use_pen, p.presence_penalty, p.frequency_penalty, p.repetition_penalty);
        if (base_i + 2 < s_end) f.z = sampler_detail::apply_penalties_dev(f.z, base_i + 2, token_counts, sh_intra, n_intra, use_pen, p.presence_penalty, p.frequency_penalty, p.repetition_penalty);
        if (base_i + 3 < s_end) f.w = sampler_detail::apply_penalties_dev(f.w, base_i + 3, token_counts, sh_intra, n_intra, use_pen, p.presence_penalty, p.frequency_penalty, p.repetition_penalty);
        return f;
    };

    auto cswap = [](uint32_t& ka, float& va, int32_t& ia, uint32_t& kb, float& vb, int32_t& ib) {
        if ((kb > ka) || (kb == ka && ib < ia)) {
            const uint32_t tk = ka; ka = kb; kb = tk;
            const float    tv = va; va = vb; vb = tv;
            const int32_t  ti = ia; ia = ib; ib = ti;
        }
    };

    auto emit_eq_slice = [&](float4 f, int32_t base_i, uint32_t cut_key) {
        if (sh_cand_cnt >= eff_k) return;
        const bool m0 = (base_i + 0 < s_end) && (sampler_detail::f32_to_sortable(f.x) == cut_key);
        const bool m1 = (base_i + 1 < s_end) && (sampler_detail::f32_to_sortable(f.y) == cut_key);
        const bool m2 = (base_i + 2 < s_end) && (sampler_detail::f32_to_sortable(f.z) == cut_key);
        const bool m3 = (base_i + 3 < s_end) && (sampler_detail::f32_to_sortable(f.w) == cut_key);
        const int tc = (m0 ? 1 : 0) + (m1 ? 1 : 0) + (m2 ? 1 : 0) + (m3 ? 1 : 0);
        int wp_exc = tc;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, wp_exc, o);
            if (ln >= o) wp_exc += up;
        }
        if (ln == 31) sh_warp_sum[wp] = static_cast<uint32_t>(wp_exc);
        wp_exc -= tc;
        __syncthreads();
        int blk_off = 0;
        for (int w = 0; w < wp; ++w) blk_off += static_cast<int>(sh_warp_sum[w]);
        const int cur_base = sh_cand_cnt;
        int pos = cur_base + blk_off + wp_exc;
        if (m0 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.x; sh_cand_i[pos] = base_i + 0; ++pos; }
        if (m1 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.y; sh_cand_i[pos] = base_i + 1; ++pos; }
        if (m2 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.z; sh_cand_i[pos] = base_i + 2; ++pos; }
        if (m3 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.w; sh_cand_i[pos] = base_i + 3; ++pos; }
        __syncthreads();
        if (tid == 0) {
            int tot_eq = 0;
            for (int w = 0; w < 8; ++w) tot_eq += static_cast<int>(sh_warp_sum[w]);
            sh_cand_cnt = min(eff_k, cur_base + tot_eq);
        }
        __syncthreads();
    };

    if constexpr (NB == 256) {
        if (chunk <= 1024) {
            // Fast path for V <= 262,144: 1 single `float4 LDG.128` per thread!
            const int32_t base_i = s_beg + (tid << 2);
            const float4 f = load4(base_i);
            float    v0 = (base_i + 0 < s_end) ? f.x : -3.402823466e+38f;
            float    v1 = (base_i + 1 < s_end) ? f.y : -3.402823466e+38f;
            float    v2 = (base_i + 2 < s_end) ? f.z : -3.402823466e+38f;
            float    v3 = (base_i + 3 < s_end) ? f.w : -3.402823466e+38f;
            int32_t  i0 = (base_i + 0 < s_end) ? (base_i + 0) : 0x7fffffff;
            int32_t  i1 = (base_i + 1 < s_end) ? (base_i + 1) : 0x7fffffff;
            int32_t  i2 = (base_i + 2 < s_end) ? (base_i + 2) : 0x7fffffff;
            int32_t  i3 = (base_i + 3 < s_end) ? (base_i + 3) : 0x7fffffff;

            if (K == 1) {
                float   bv = v0; int32_t bi = i0;
                if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
                if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
                if (v3 > bv || (v3 == bv && i3 < bi)) { bv = v3; bi = i3; }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float   ov = __shfl_down_sync(0xffffffffu, bv, o);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
                __syncthreads();
                if (tid < 32) {
                    float   vv = (tid < 8) ? sh_cand_v[tid] : -3.402823466e+38f;
                    int32_t ii = (tid < 8) ? sh_cand_i[tid] : 0x7fffffff;
                    #pragma unroll
                    for (int o = 4; o > 0; o >>= 1) {
                        const float   ov = __shfl_down_sync(0xffffffffu, vv, o);
                        const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
                        if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
                    }
                    if (tid == 0) {
                        blk_val[out_base] = vv;
                        blk_idx[out_base] = ii;
                    }
                }
                __syncthreads();
                sampler_detail::pdl_trigger();
                return;
            }

            uint32_t k0 = (i0 != 0x7fffffff) ? sampler_detail::f32_to_sortable(v0) : 0u;
            uint32_t k1 = (i1 != 0x7fffffff) ? sampler_detail::f32_to_sortable(v1) : 0u;
            uint32_t k2 = (i2 != 0x7fffffff) ? sampler_detail::f32_to_sortable(v2) : 0u;
            uint32_t k3 = (i3 != 0x7fffffff) ? sampler_detail::f32_to_sortable(v3) : 0u;

            if (s_len <= 256) {
                // Direct 1-pass bitonic sort (0 atomics! e.g. DMTP V=32,768 has s_len=128)
                if (tid < 64) {
                    const int d = tid << 2;
                    sh_cand_k[d + 0] = k0; sh_cand_v[d + 0] = v0; sh_cand_i[d + 0] = i0;
                    sh_cand_k[d + 1] = k1; sh_cand_v[d + 1] = v1; sh_cand_i[d + 1] = i1;
                    sh_cand_k[d + 2] = k2; sh_cand_v[d + 2] = v2; sh_cand_i[d + 2] = i2;
                    sh_cand_k[d + 3] = k3; sh_cand_v[d + 3] = v3; sh_cand_i[d + 3] = i3;
                }
                __syncthreads();
                sampler_detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
            } else {
                // 5-op register sorting network: r[0] >= r[1] >= r[2] >= r[3]
                cswap(k0, v0, i0, k1, v1, i1);
                cswap(k2, v2, i2, k3, v3, i3);
                cswap(k0, v0, i0, k2, v2, i2);
                cswap(k1, v1, i1, k3, v3, i3);
                cswap(k1, v1, i1, k2, v2, i2);

                sh_cand_k[tid] = k0;
                sh_cand_v[tid] = v0;
                sh_cand_i[tid] = i0;
                __syncthreads();
                sampler_detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);

                // Exact theorem: s_len > 256 -> >= 65 valid r[0] > K -> sh_cand[K-1] is ALWAYS valid,
                // and at most K threads have r[0] >= thresh -> K + <= 3*K <= 80 <= 256 ALWAYS (0 overflow)!
                const uint32_t tk = sh_cand_k[K - 1];
                const int32_t  ti = sh_cand_i[K - 1];
                if (tid == 0) sh_cand_cnt = K;
                __syncthreads();

                if (i0 != 0x7fffffff && ((k0 > tk) || (k0 == tk && i0 <= ti))) {
                    if (i1 != 0x7fffffff && ((k1 > tk) || (k1 == tk && i1 < ti))) {
                        const int pos = atomicAdd(&sh_cand_cnt, 1);
                        sh_cand_k[pos] = k1; sh_cand_v[pos] = v1; sh_cand_i[pos] = i1;
                        if (i2 != 0x7fffffff && ((k2 > tk) || (k2 == tk && i2 < ti))) {
                            const int pos2 = atomicAdd(&sh_cand_cnt, 1);
                            sh_cand_k[pos2] = k2; sh_cand_v[pos2] = v2; sh_cand_i[pos2] = i2;
                            if (i3 != 0x7fffffff && ((k3 > tk) || (k3 == tk && i3 < ti))) {
                                const int pos3 = atomicAdd(&sh_cand_cnt, 1);
                                sh_cand_k[pos3] = k3; sh_cand_v[pos3] = v3; sh_cand_i[pos3] = i3;
                            }
                        }
                    }
                }
                __syncthreads();

                const int tot = sh_cand_cnt;
                if (tot > K) {
                    if (tot <= 64) {
                        if (tid >= tot && tid < 64) {
                            sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
                        }
                        __syncthreads();
                        sampler_detail::bitonic_sort_64_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                    } else {
                        if (tid >= tot) {
                            sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
                        }
                        __syncthreads();
                        sampler_detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                    }
                }
            }

            if (tid < K) {
                blk_val[out_base + tid] = sh_cand_v[tid];
                blk_idx[out_base + tid] = sh_cand_i[tid];
            }
            __syncthreads();
            sampler_detail::pdl_trigger();
            return;
        }
    } else {
        // NB == 64 (MAX_K = 64): V <= 262,144 -> chunk <= 4,096 -> 4 float4s per thread!
        if (chunk <= 4096) {
            const int32_t bi0 = s_beg + (tid << 2);
            const float4 fv0 = load4(bi0 + 0);
            const float4 fv1 = load4(bi0 + 1024);
            const float4 fv2 = load4(bi0 + 2048);
            const float4 fv3 = load4(bi0 + 3072);

            // Per-thread best0 across all 16 register floats
            float   bv = -3.402823466e+38f;
            int32_t bi = 0x7fffffff;
            auto upd_best4 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end && (f.x > bv || (f.x == bv && base_i + 0 < bi))) { bv = f.x; bi = base_i + 0; }
                if (base_i + 1 < s_end && (f.y > bv || (f.y == bv && base_i + 1 < bi))) { bv = f.y; bi = base_i + 1; }
                if (base_i + 2 < s_end && (f.z > bv || (f.z == bv && base_i + 2 < bi))) { bv = f.z; bi = base_i + 2; }
                if (base_i + 3 < s_end && (f.w > bv || (f.w == bv && base_i + 3 < bi))) { bv = f.w; bi = base_i + 3; }
            };
            upd_best4(fv0, bi0 + 0);
            upd_best4(fv1, bi0 + 1024);
            upd_best4(fv2, bi0 + 2048);
            upd_best4(fv3, bi0 + 3072);

            if (K == 1) {
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float   ov = __shfl_down_sync(0xffffffffu, bv, o);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
                __syncthreads();
                if (tid < 32) {
                    float   vv = (tid < 8) ? sh_cand_v[tid] : -3.402823466e+38f;
                    int32_t ii = (tid < 8) ? sh_cand_i[tid] : 0x7fffffff;
                    #pragma unroll
                    for (int o = 4; o > 0; o >>= 1) {
                        const float   ov = __shfl_down_sync(0xffffffffu, vv, o);
                        const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
                        if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
                    }
                    if (tid == 0) {
                        blk_val[out_base] = vv;
                        blk_idx[out_base] = ii;
                    }
                }
                __syncthreads();
                sampler_detail::pdl_trigger();
                return;
            }

            if (s_len <= 256) {
                if (tid < 64) {
                    const int d = tid << 2;
                    const int32_t id0 = (bi0 + 0 < s_end) ? (bi0 + 0) : 0x7fffffff;
                    const int32_t id1 = (bi0 + 1 < s_end) ? (bi0 + 1) : 0x7fffffff;
                    const int32_t id2 = (bi0 + 2 < s_end) ? (bi0 + 2) : 0x7fffffff;
                    const int32_t id3 = (bi0 + 3 < s_end) ? (bi0 + 3) : 0x7fffffff;
                    sh_cand_k[d + 0] = (id0 != 0x7fffffff) ? sampler_detail::f32_to_sortable(fv0.x) : 0u; sh_cand_v[d + 0] = fv0.x; sh_cand_i[d + 0] = id0;
                    sh_cand_k[d + 1] = (id1 != 0x7fffffff) ? sampler_detail::f32_to_sortable(fv0.y) : 0u; sh_cand_v[d + 1] = fv0.y; sh_cand_i[d + 1] = id1;
                    sh_cand_k[d + 2] = (id2 != 0x7fffffff) ? sampler_detail::f32_to_sortable(fv0.z) : 0u; sh_cand_v[d + 2] = fv0.z; sh_cand_i[d + 2] = id2;
                    sh_cand_k[d + 3] = (id3 != 0x7fffffff) ? sampler_detail::f32_to_sortable(fv0.w) : 0u; sh_cand_v[d + 3] = fv0.w; sh_cand_i[d + 3] = id3;
                }
                __syncthreads();
                sampler_detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
            } else {
                const uint32_t bk = (bi != 0x7fffffff) ? sampler_detail::f32_to_sortable(bv) : 0u;
                sh_cand_k[tid] = bk;
                sh_cand_v[tid] = bv;
                sh_cand_i[tid] = bi;
                __syncthreads();
                sampler_detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);

                uint32_t tk = sh_cand_k[K - 1];
                int32_t  ti = sh_cand_i[K - 1];
                if (tid == 0) sh_cand_cnt = K;
                __syncthreads();

                // ONLY the K threads whose best0 >= thresh can possibly have any element > thresh!
                const bool active_thr = (bi != 0x7fffffff) && ((bk > tk) || (bk == tk && bi <= ti));
                if (active_thr) {
                    auto try_push4 = [&](float4 f, int32_t base_i) {
                        auto tp = [&](float v, int32_t idx) {
                            if (idx < s_end && idx != bi) {
                                const uint32_t k = sampler_detail::f32_to_sortable(v);
                                if ((k > tk) || (k == tk && idx < ti)) {
                                    const int pos = atomicAdd(&sh_cand_cnt, 1);
                                    if (pos < 256) {
                                        sh_cand_k[pos] = k; sh_cand_v[pos] = v; sh_cand_i[pos] = idx;
                                    }
                                }
                            }
                        };
                        tp(f.x, base_i + 0); tp(f.y, base_i + 1); tp(f.z, base_i + 2); tp(f.w, base_i + 3);
                    };
                    try_push4(fv0, bi0 + 0);
                    try_push4(fv1, bi0 + 1024);
                    try_push4(fv2, bi0 + 2048);
                    try_push4(fv3, bi0 + 3072);
                }
                __syncthreads();

                const int tot = sh_cand_cnt;
                if (tot <= 256) {
                    if (tot > K) {
                        if (tot <= 64) {
                            if (tid >= tot && tid < 64) {
                                sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
                            }
                            __syncthreads();
                            sampler_detail::bitonic_sort_64_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                        } else {
                            if (tid >= tot) {
                                sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
                            }
                            __syncthreads();
                            sampler_detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                        }
                    }
                } else if (sh_cand_k[0] == tk) {
                    // Exact 1-pass all-equal tie-break (reload from L1 to keep fast-path regs <= 64 -> 4 CTAs/SM!)
                    if (tid == 0) sh_cand_cnt = 0;
                    __syncthreads();
                    emit_eq_slice(load4(bi0 + 0),    bi0 + 0,    tk);
                    emit_eq_slice(load4(bi0 + 1024), bi0 + 1024, tk);
                    emit_eq_slice(load4(bi0 + 2048), bi0 + 2048, tk);
                    emit_eq_slice(load4(bi0 + 3072), bi0 + 3072, tk);
                } else {
                    // 0.001% adversarial cluster fallback (reload from L1 to keep fast-path regs <= 64!)
                    if (tid == 0) sh_cand_cnt = K;
                    __syncthreads();
                    auto step_one = [&](float v, int32_t idx) {
                        if (active_thr && idx < s_end && idx != bi) {
                            const uint32_t k = sampler_detail::f32_to_sortable(v);
                            if ((k > tk) || (k == tk && idx < ti)) {
                                const int pos = atomicAdd(&sh_cand_cnt, 1);
                                sh_cand_k[pos] = k; sh_cand_v[pos] = v; sh_cand_i[pos] = idx;
                            }
                        }
                        __syncthreads();
                        const int cur = sh_cand_cnt;
                        if (cur > 192) {
                            if (tid >= cur) {
                                sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
                            }
                            __syncthreads();
                            sampler_detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                            tk = sh_cand_k[K - 1];
                            ti = sh_cand_i[K - 1];
                            if (tid == 0) sh_cand_cnt = K;
                            __syncthreads();
                        }
                    };
                    auto step4 = [&](float4 f, int32_t base_i) {
                        step_one(f.x, base_i + 0); step_one(f.y, base_i + 1);
                        step_one(f.z, base_i + 2); step_one(f.w, base_i + 3);
                    };
                    step4(load4(bi0 + 0),    bi0 + 0);
                    step4(load4(bi0 + 1024), bi0 + 1024);
                    step4(load4(bi0 + 2048), bi0 + 2048);
                    step4(load4(bi0 + 3072), bi0 + 3072);
                    const int fin = sh_cand_cnt;
                    if (fin > K) {
                        if (tid >= fin) {
                            sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
                        }
                        __syncthreads();
                        sampler_detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                    }
                }
            }

            if (tid < K) {
                blk_val[out_base + tid] = sh_cand_v[tid];
                blk_idx[out_base + tid] = sh_cand_i[tid];
            }
            __syncthreads();
            sampler_detail::pdl_trigger();
            return;
        }
    }

    // General streaming `float4` fallback for V > 262,144 (0 extra SMEM, 0 spills, exact!)
    float   bv = -3.402823466e+38f;
    int32_t bi = 0x7fffffff;
    for (int b0 = s_beg; b0 < s_end; b0 += 1024) {
        const int32_t base_i = b0 + (tid << 2);
        const float4 f = load4(base_i);
        if (base_i + 0 < s_end && (f.x > bv || (f.x == bv && base_i + 0 < bi))) { bv = f.x; bi = base_i + 0; }
        if (base_i + 1 < s_end && (f.y > bv || (f.y == bv && base_i + 1 < bi))) { bv = f.y; bi = base_i + 1; }
        if (base_i + 2 < s_end && (f.z > bv || (f.z == bv && base_i + 2 < bi))) { bv = f.z; bi = base_i + 2; }
        if (base_i + 3 < s_end && (f.w > bv || (f.w == bv && base_i + 3 < bi))) { bv = f.w; bi = base_i + 3; }
    }
    if (K == 1) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
        __syncthreads();
        if (tid < 32) {
            float   vv = (tid < 8) ? sh_cand_v[tid] : -3.402823466e+38f;
            int32_t ii = (tid < 8) ? sh_cand_i[tid] : 0x7fffffff;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, vv, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
                if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
            }
            if (tid == 0) { blk_val[out_base] = vv; blk_idx[out_base] = ii; }
        }
        __syncthreads();
        sampler_detail::pdl_trigger();
        return;
    }

    const uint32_t bk = (bi != 0x7fffffff) ? sampler_detail::f32_to_sortable(bv) : 0u;
    sh_cand_k[tid] = bk; sh_cand_v[tid] = bv; sh_cand_i[tid] = bi;
    __syncthreads();
    sampler_detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
    uint32_t tk = sh_cand_k[eff_k - 1];
    int32_t  ti = sh_cand_i[eff_k - 1];
    if (tid == 0) sh_cand_cnt = 0;
    __syncthreads();

    for (int b0 = s_beg; b0 < s_end; b0 += 192) {
        if (tid < 192) {
            const int32_t idx = b0 + tid;
            if (idx < s_end) {
                const float v = sampler_detail::apply_penalties_dev(
                    __ldg(row + idx), idx, token_counts, sh_intra, n_intra, use_pen,
                    p.presence_penalty, p.frequency_penalty, p.repetition_penalty);
                const uint32_t k = sampler_detail::f32_to_sortable(v);
                if ((k > tk) || (k == tk && idx <= ti)) {
                    const int pos = atomicAdd(&sh_cand_cnt, 1);
                    sh_cand_k[pos] = k; sh_cand_v[pos] = v; sh_cand_i[pos] = idx;
                }
            }
        }
        __syncthreads();
        const int cur = sh_cand_cnt;
        if (cur > 64 || (b0 + 192 >= s_end && cur > 0)) {
            if (tid >= cur) {
                sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
            }
            __syncthreads();
            sampler_detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
            if (cur >= eff_k) { tk = sh_cand_k[eff_k - 1]; ti = sh_cand_i[eff_k - 1]; }
            if (tid == 0) sh_cand_cnt = min(cur, eff_k);
            __syncthreads();
        }
    }
    if (tid < K) {
        blk_val[out_base + tid] = (tid < sh_cand_cnt) ? sh_cand_v[tid] : -3.402823466e+38f;
        blk_idx[out_base + tid] = (tid < sh_cand_cnt) ? sh_cand_i[tid] : 0x7fffffff;
    }
    __syncthreads();
    sampler_detail::pdl_trigger();
}

// Stage 2: Exact Coalesced Threshold-Filter + 64/256-Entry Warp-Bitonic merge of NB * K streams
//   MODE = 0: Philox4x32-10 Gumbel-Max -> int32_t* out_tok (`st.release.sys`)
//   MODE = 1: Extract TargetTopKDist* (`MAX_K = 20`)
//   MODE = 2: Extract TargetTopK64Dist* (`MAX_K = 64`)
template <int NB, int MAX_K, int MODE>
static __global__ __launch_bounds__(256, 4)
void sampler_radix_stage2_kernel(
    const float*              __restrict__ blk_val,   // [T, NB, K]
    const int32_t*            __restrict__ blk_idx,   // [T, NB, K]
    const int32_t*            __restrict__ pos_ids,   // [T] (used when MODE == 0)
    int32_t*                  __restrict__ out_tok,   // [T] (MODE == 0)
    void*                     __restrict__ out_dist,  // [T] TargetTopKDist* (MODE==1) or TargetTopK64Dist* (MODE==2)
    int                                    V,
    const SampleParamsDevice* __restrict__ d_params,
    SampleParamsDevice                     h_params
) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    __shared__ uint32_t sh_cand_k[256];
    __shared__ float    sh_cand_v[256];
    __shared__ int32_t  sh_cand_i[256];
    __shared__ uint32_t sh_warp_sum[8];
    __shared__ float    sh_probs[MAX_K];
    __shared__ float    sh_gumbel_sc[MAX_K];
    __shared__ int32_t  sh_cand_cnt;

    sampler_detail::pdl_wait();

    const SampleParamsDevice p = (d_params != nullptr) ? *d_params : h_params;
    const bool greedy = (p.temperature <= 0.0f || p.top_k <= 1);
    const int  K      = greedy ? 1 : min(max(p.top_k, 1), MAX_K);

    // Greedy fast-path (K == 1): single warp+block reduction over NB elements!
    if (K == 1) {
        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(NB);
        float   bv = -3.402823466e+38f;
        int32_t bi = 0x7fffffff;
        if (tid < NB) {
            bv = __ldg(blk_val + base + tid);
            bi = __ldg(blk_idx + base + tid);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
        __syncthreads();
        if (tid < 32) {
            constexpr int kActiveWarps = (NB + 31) >> 5;
            float   vv = (tid < kActiveWarps) ? sh_cand_v[tid] : -3.402823466e+38f;
            int32_t ii = (tid < kActiveWarps) ? sh_cand_i[tid] : 0x7fffffff;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, vv, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
                if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
            }
            if (tid == 0) {
                const int32_t chosen = (ii >= 0 && ii < V) ? ii : 0;
                if constexpr (MODE == 0) {
                    optc_store_release_sys_s32(&out_tok[t], chosen);
                } else if constexpr (MODE == 1) {
                    TargetTopKDist* dst = reinterpret_cast<TargetTopKDist*>(out_dist) + t;
                    dst->tok_ids[0] = chosen;
                    dst->probs[0]   = 1.0f;
                    optc_store_release_sys_s32(&dst->count, 1);
                } else {
                    TargetTopK64Dist* dst = reinterpret_cast<TargetTopK64Dist*>(out_dist) + t;
                    dst->tok_ids[0] = chosen;
                    dst->probs[0]   = 1.0f;
                    optc_store_release_sys_s32(&dst->count, 1);
                }
            }
        }
        __syncthreads();
        sampler_detail::pdl_trigger();
        return;
    }

    const int total_n = NB * K;
    const float*   val_row = blk_val + static_cast<size_t>(t) * static_cast<size_t>(total_n);
    const int32_t* idx_row = blk_idx + static_cast<size_t>(t) * static_cast<size_t>(total_n);

    // Step 1: Direct block-aligned initial frontier load (exploits Stage-1 per-block sorted order!)
    //   - NB == 256 (K <= 20): thread `tid` owns block `b = tid`, loads its max (`k = 0`) in 1 LDG!
    //   - NB == 64  (K <= 64): 4 threads/block (`b = tid >> 2, lane4 = tid & 3`) load top-4 of all 64 blocks!
    const int my_blk   = (NB == 256) ? tid : (tid >> 2);
    const int my_lane  = (NB == 256) ? 0   : (tid & 3);
    const size_t my_blk_base = static_cast<size_t>(my_blk) * static_cast<size_t>(K);

    float   v0 = -3.402823466e+38f;
    int32_t i0 = 0x7fffffff;
    if (my_lane < K) {
        i0 = __ldg(idx_row + my_blk_base + my_lane);
        if (i0 != 0x7fffffff) v0 = __ldg(val_row + my_blk_base + my_lane);
    }
    const uint32_t k0 = (i0 != 0x7fffffff) ? sampler_detail::f32_to_sortable(v0) : 0u;
    sh_cand_k[tid] = k0;
    sh_cand_v[tid] = v0;
    sh_cand_i[tid] = i0;
    __syncthreads();
    sampler_detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);

    constexpr int kInitDepth = (NB == 256) ? 1 : 4;
    if (K > kInitDepth) {
        uint32_t tk = sh_cand_k[K - 1];
        int32_t  ti = sh_cand_i[K - 1];
        if (tid == 0) sh_cand_cnt = K;
        __syncthreads();

        // Step 2: ONLY blocks whose frontier entry `kInitDepth - 1` beat `thresh` can have `k >= kInitDepth`
        // survive! Because each block is sorted descending, break on the VERY FIRST `elem < thresh`!
        const bool is_frontier = (NB == 256) ? true : (my_lane == 3);
        const bool active_blk  = is_frontier && (i0 != 0x7fffffff) && ((k0 > tk) || (k0 == tk && i0 <= ti));
        if (active_blk) {
            for (int k = kInitDepth; k < K; ++k) {
                const int32_t idx = __ldg(idx_row + my_blk_base + k);
                if (idx == 0x7fffffff) break;
                const float v = __ldg(val_row + my_blk_base + k);
                const uint32_t key = sampler_detail::f32_to_sortable(v);
                if ((key > tk) || (key == tk && idx < ti)) {
                    const int dst_pos = atomicAdd(&sh_cand_cnt, 1);
                    if (dst_pos < 256) {
                        sh_cand_k[dst_pos] = key; sh_cand_v[dst_pos] = v; sh_cand_i[dst_pos] = idx;
                    }
                } else {
                    break;
                }
            }
        }
        __syncthreads();

        const int tot = sh_cand_cnt;
        if (tot <= 256) {
            if (tot > K) {
                if (tot <= 64) {
                    if (tid >= tot && tid < 64) {
                        sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
                    }
                    __syncthreads();
                    sampler_detail::bitonic_sort_64_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                } else {
                    if (tid >= tot) {
                        sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
                    }
                    __syncthreads();
                    sampler_detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                }
            }
        } else if (sh_cand_k[0] == tk) {
            // Exact 1-pass all-equal tie-break: linear `pos` is strictly ascending in `idx` for equal keys!
            if (tid == 0) sh_cand_cnt = 0;
            __syncthreads();
            for (int b0 = 0; b0 < total_n; b0 += 256) {
                if (sh_cand_cnt >= K) break;
                const int pos = b0 + tid;
                int32_t idx = 0x7fffffff;
                float   v   = -3.402823466e+38f;
                bool    m   = false;
                if (pos < total_n) {
                    idx = __ldg(idx_row + pos);
                    if (idx != 0x7fffffff) {
                        v = __ldg(val_row + pos);
                        m = (sampler_detail::f32_to_sortable(v) == tk);
                    }
                }
                const uint32_t mask = __ballot_sync(0xffffffffu, m);
                const int lc = __popc(mask & ((1u << ln) - 1u));
                if (ln == 0) sh_warp_sum[wp] = static_cast<uint32_t>(__popc(mask));
                __syncthreads();
                int boff = 0;
                for (int w = 0; w < wp; ++w) boff += static_cast<int>(sh_warp_sum[w]);
                const int cur_base = sh_cand_cnt;
                if (m) {
                    const int dst_pos = cur_base + boff + lc;
                    if (dst_pos < K) {
                        sh_cand_k[dst_pos] = tk; sh_cand_v[dst_pos] = v; sh_cand_i[dst_pos] = idx;
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    int tot_eq = 0;
                    for (int w = 0; w < 8; ++w) tot_eq += static_cast<int>(sh_warp_sum[w]);
                    sh_cand_cnt = min(K, cur_base + tot_eq);
                }
                __syncthreads();
            }
        } else {
            // 0.001% adversarial cluster fallback: sh_cand[0..K-1] still holds exact top-K of initial frontier!
            // At most K <= 20 (NB=256) or K/4 <= 16 (NB=64) active blocks push 1 item per k -> 0 overflow!
            if (tid == 0) sh_cand_cnt = K;
            __syncthreads();
            bool alive = active_blk;
            for (int k = kInitDepth; k < K; ++k) {
                if (alive) {
                    const int32_t idx = __ldg(idx_row + my_blk_base + k);
                    if (idx == 0x7fffffff) {
                        alive = false;
                    } else {
                        const float v = __ldg(val_row + my_blk_base + k);
                        const uint32_t key = sampler_detail::f32_to_sortable(v);
                        if ((key > tk) || (key == tk && idx < ti)) {
                            const int dst_pos = atomicAdd(&sh_cand_cnt, 1);
                            sh_cand_k[dst_pos] = key; sh_cand_v[dst_pos] = v; sh_cand_i[dst_pos] = idx;
                        } else {
                            alive = false;
                        }
                    }
                }
                __syncthreads();
                const int cur = sh_cand_cnt;
                if (cur > 232 || (k + 1 == K && cur > K)) {
                    if (tid >= cur) {
                        sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
                    }
                    __syncthreads();
                    sampler_detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                    tk = sh_cand_k[K - 1];
                    ti = sh_cand_i[K - 1];
                    if (tid == 0) sh_cand_cnt = K;
                    __syncthreads();
                }
            }
        }
    }

    // Parallelize expf() and Philox4x32-10 Gumbel (-logf(-logf(u))) across all K threads (64x faster epilogue!)
    if (!greedy && tid < K) {
        const int32_t tok_id = sh_cand_i[tid];
        if (tok_id >= 0 && tok_id < V) {
            const float inv_t = 1.0f / fmaxf(p.temperature, 1e-5f);
            const float scaled = (sh_cand_v[tid] - sh_cand_v[0]) * inv_t;
            sh_probs[tid] = expf(scaled);
            if constexpr (MODE == 0) {
                const uint32_t abs_pos = (pos_ids != nullptr) ? static_cast<uint32_t>(pos_ids[t]) : static_cast<uint32_t>(t);
                sh_gumbel_sc[tid] = scaled + philox4x32_10_gumbel(p.seed, abs_pos, static_cast<uint32_t>(tok_id));
            }
        } else {
            sh_probs[tid] = 0.0f;
            if constexpr (MODE == 0) sh_gumbel_sc[tid] = -3.402823466e+38f;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int n_valid = 0;
        while (n_valid < K && sh_cand_i[n_valid] >= 0 && sh_cand_i[n_valid] < V) {
            ++n_valid;
        }
        if (n_valid <= 0) {
            if constexpr (MODE == 0) {
                optc_store_release_sys_s32(&out_tok[t], 0);
            } else if constexpr (MODE == 1) {
                TargetTopKDist* dst = reinterpret_cast<TargetTopKDist*>(out_dist) + t;
                dst->tok_ids[0] = 0;
                dst->probs[0]   = 1.0f;
                optc_store_release_sys_s32(&dst->count, 1);
            } else {
                TargetTopK64Dist* dst = reinterpret_cast<TargetTopK64Dist*>(out_dist) + t;
                dst->tok_ids[0] = 0;
                dst->probs[0]   = 1.0f;
                optc_store_release_sys_s32(&dst->count, 1);
            }
        } else if (greedy || n_valid == 1) {
            if constexpr (MODE == 0) {
                optc_store_release_sys_s32(&out_tok[t], sh_cand_i[0]);
            } else if constexpr (MODE == 1) {
                TargetTopKDist* dst = reinterpret_cast<TargetTopKDist*>(out_dist) + t;
                dst->tok_ids[0] = sh_cand_i[0];
                dst->probs[0]   = 1.0f;
                optc_store_release_sys_s32(&dst->count, 1);
            } else {
                TargetTopK64Dist* dst = reinterpret_cast<TargetTopK64Dist*>(out_dist) + t;
                dst->tok_ids[0] = sh_cand_i[0];
                dst->probs[0]   = 1.0f;
                optc_store_release_sys_s32(&dst->count, 1);
            }
        } else {
            float sum_p = 0.0f;
            for (int k = 0; k < n_valid; ++k) {
                sum_p += sh_probs[k];
            }
            int eff_k = n_valid;
            if (p.min_p > 0.0f) {
                const float min_thresh = p.min_p * sh_probs[0];
                int mk = 1;
                for (int k = 1; k < eff_k; ++k) {
                    if (sh_probs[k] >= min_thresh) mk = k + 1;
                    else break;
                }
                eff_k = mk;
            }
            if (p.top_p > 0.0f && p.top_p < 1.0f) {
                const float p_thresh = p.top_p * sum_p;
                float cum = 0.0f;
                int pk = 1;
                for (int k = 0; k < eff_k; ++k) {
                    if (k > 0 && cum >= p_thresh) break;
                    cum += sh_probs[k];
                    pk = k + 1;
                }
                eff_k = pk;
            }

            if constexpr (MODE == 0) {
                float best_sc = -3.402823466e+38f;
                int32_t best_tok = sh_cand_i[0];
                for (int k = 0; k < eff_k; ++k) {
                    const float sc = sh_gumbel_sc[k];
                    if (sc > best_sc || (sc == best_sc && sh_cand_i[k] < best_tok)) {
                        best_sc = sc;
                        best_tok = sh_cand_i[k];
                    }
                }
                optc_store_release_sys_s32(&out_tok[t], best_tok);
            } else {
                double norm_sum = 0.0;
                for (int k = 0; k < eff_k; ++k) {
                    norm_sum += static_cast<double>(sh_probs[k]);
                }
                const double inv_norm = (norm_sum > 0.0) ? (1.0 / norm_sum) : 0.0;
                if constexpr (MODE == 1) {
                    TargetTopKDist* dst = reinterpret_cast<TargetTopKDist*>(out_dist) + t;
                    for (int k = 0; k < eff_k; ++k) {
                        dst->tok_ids[k] = sh_cand_i[k];
                        dst->probs[k]   = (norm_sum > 0.0)
                            ? static_cast<float>(static_cast<double>(sh_probs[k]) * inv_norm)
                            : ((k == 0) ? 1.0f : 0.0f);
                    }
                    optc_store_release_sys_s32(&dst->count, eff_k);
                } else {
                    TargetTopK64Dist* dst = reinterpret_cast<TargetTopK64Dist*>(out_dist) + t;
                    for (int k = 0; k < eff_k; ++k) {
                        dst->tok_ids[k] = sh_cand_i[k];
                        dst->probs[k]   = (norm_sum > 0.0)
                            ? static_cast<float>(static_cast<double>(sh_probs[k]) * inv_norm)
                            : ((k == 0) ? 1.0f : 0.0f);
                    }
                    optc_store_release_sys_s32(&dst->count, eff_k);
                }
            }
        }
    }
    __syncthreads();
    sampler_detail::pdl_trigger();
}

inline void launch_sample_top20_gumbel_248k(
    const float* Logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    const int32_t* pos_ids, int32_t* out_tok,
    int T, int V, int top_k, float temperature, float top_p, uint64_t seed,
    cudaStream_t stream = nullptr,
    const int32_t* token_counts = nullptr,
    const int32_t* batch_toks = nullptr,
    float presence_penalty = 0.0f,
    float frequency_penalty = 0.0f,
    int apply_batch_pen = 0,
    float min_p = 0.0f,
    float repetition_penalty = 0.0f
) {
    if (T <= 0 || V <= 0) return;
    const int k_eff = (top_k < 1) ? 1 : (top_k > kMaxGumbelTopK ? kMaxGumbelTopK : top_k);
    if (temperature <= 0.0f || k_eff == 1) {
        launch_argmax_248k(Logits, blk_val_scratch, blk_idx_scratch, out_tok, T, V, stream);
        return;
    }
    SampleParamsDevice h_sp{};
    h_sp.top_k              = k_eff;
    h_sp.temperature        = temperature;
    h_sp.top_p              = top_p;
    h_sp.seed               = seed;
    h_sp.presence_penalty   = presence_penalty;
    h_sp.frequency_penalty  = frequency_penalty;
    h_sp.apply_batch_pen    = apply_batch_pen;
    h_sp.min_p              = min_p;
    h_sp.repetition_penalty = repetition_penalty;
    constexpr int NB = kSamplerTop20Blocks;
    sampler_detail::launch_pdl(
        dim3(NB, T), dim3(256), 0, stream,
        sampler_radix_stage1_kernel<NB, kMaxGumbelTopK>,
        Logits, blk_val_scratch, blk_idx_scratch, V,
        static_cast<const SampleParamsDevice*>(nullptr), h_sp, token_counts, batch_toks);
    sampler_detail::launch_pdl(
        dim3(T), dim3(256), 0, stream,
        sampler_radix_stage2_kernel<NB, kMaxGumbelTopK, 0>,
        blk_val_scratch, blk_idx_scratch, pos_ids, out_tok, static_cast<void*>(nullptr), V,
        static_cast<const SampleParamsDevice*>(nullptr), h_sp);
}

inline void launch_sample_top20_gumbel_248k_dev(
    const float* Logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    const int32_t* pos_ids, int32_t* out_tok,
    int T, int V,
    const SampleParamsDevice* d_params,
    const int32_t* token_counts = nullptr,
    const int32_t* batch_toks = nullptr,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || V <= 0) return;
    SampleParamsDevice h_sp{};
    constexpr int NB = kSamplerTop20Blocks;
    sampler_detail::launch_pdl(
        dim3(NB, T), dim3(256), 0, stream,
        sampler_radix_stage1_kernel<NB, kMaxGumbelTopK>,
        Logits, blk_val_scratch, blk_idx_scratch, V,
        d_params, h_sp, token_counts, batch_toks);
    sampler_detail::launch_pdl(
        dim3(T), dim3(256), 0, stream,
        sampler_radix_stage2_kernel<NB, kMaxGumbelTopK, 0>,
        blk_val_scratch, blk_idx_scratch, pos_ids, out_tok, static_cast<void*>(nullptr), V,
        d_params, h_sp);
}

// Wave Z5: Full Top-64 (`K <= 64`) + `min_p` + `top_p` + Penalties + Philox4x32-10 + PDL Sampler!
// Uses NB = 64 Stage-1 blocks -> `T * 64 * 64 = T * 4,096 <= T * 256 * 20 = T * 5,120` (fits existing scratch!).
inline void launch_sample_radix_topk64(
    const float* Logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    const int32_t* pos_ids, int32_t* out_tok,
    int T, int V, int top_k, float temperature, float top_p, float min_p, uint64_t seed,
    cudaStream_t stream = nullptr,
    const int32_t* token_counts = nullptr,
    const int32_t* batch_toks = nullptr,
    float presence_penalty = 0.0f,
    float frequency_penalty = 0.0f,
    int apply_batch_pen = 0,
    float repetition_penalty = 0.0f
) {
    if (T <= 0 || V <= 0) return;
    const int k_eff = (top_k < 1) ? 1 : (top_k > kSamplerMaxTopK ? kSamplerMaxTopK : top_k);
    if (temperature <= 0.0f || k_eff == 1) {
        launch_argmax_248k(Logits, blk_val_scratch, blk_idx_scratch, out_tok, T, V, stream);
        return;
    }
    SampleParamsDevice h_sp{};
    h_sp.top_k              = k_eff;
    h_sp.temperature        = temperature;
    h_sp.top_p              = top_p;
    h_sp.seed               = seed;
    h_sp.presence_penalty   = presence_penalty;
    h_sp.frequency_penalty  = frequency_penalty;
    h_sp.apply_batch_pen    = apply_batch_pen;
    h_sp.min_p              = min_p;
    h_sp.repetition_penalty = repetition_penalty;
    constexpr int NB = kSamplerRadixBlocks;
    sampler_detail::launch_pdl(
        dim3(NB, T), dim3(256), 0, stream,
        sampler_radix_stage1_kernel<NB, kSamplerMaxTopK>,
        Logits, blk_val_scratch, blk_idx_scratch, V,
        static_cast<const SampleParamsDevice*>(nullptr), h_sp, token_counts, batch_toks);
    sampler_detail::launch_pdl(
        dim3(T), dim3(256), 0, stream,
        sampler_radix_stage2_kernel<NB, kSamplerMaxTopK, 0>,
        blk_val_scratch, blk_idx_scratch, pos_ids, out_tok, static_cast<void*>(nullptr), V,
        static_cast<const SampleParamsDevice*>(nullptr), h_sp);
}

inline void launch_sample_radix_topk64_dev(
    const float* Logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    const int32_t* pos_ids, int32_t* out_tok,
    int T, int V,
    const SampleParamsDevice* d_params,
    const int32_t* token_counts = nullptr,
    const int32_t* batch_toks = nullptr,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || V <= 0) return;
    SampleParamsDevice h_sp{};
    constexpr int NB = kSamplerRadixBlocks;
    sampler_detail::launch_pdl(
        dim3(NB, T), dim3(256), 0, stream,
        sampler_radix_stage1_kernel<NB, kSamplerMaxTopK>,
        Logits, blk_val_scratch, blk_idx_scratch, V,
        d_params, h_sp, token_counts, batch_toks);
    sampler_detail::launch_pdl(
        dim3(T), dim3(256), 0, stream,
        sampler_radix_stage2_kernel<NB, kSamplerMaxTopK, 0>,
        blk_val_scratch, blk_idx_scratch, pos_ids, out_tok, static_cast<void*>(nullptr), V,
        d_params, h_sp);
}

inline void launch_sample_radix_extract_dist64_dev(
    const float* Logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    TargetTopK64Dist* out_dist,
    int T, int V,
    const SampleParamsDevice* d_params,
    const int32_t* token_counts = nullptr,
    const int32_t* batch_toks = nullptr,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || V <= 0) return;
    SampleParamsDevice h_sp{};
    constexpr int NB = kSamplerRadixBlocks;
    sampler_detail::launch_pdl(
        dim3(NB, T), dim3(256), 0, stream,
        sampler_radix_stage1_kernel<NB, kSamplerMaxTopK>,
        Logits, blk_val_scratch, blk_idx_scratch, V,
        d_params, h_sp, token_counts, batch_toks);
    sampler_detail::launch_pdl(
        dim3(T), dim3(256), 0, stream,
        sampler_radix_stage2_kernel<NB, kSamplerMaxTopK, 2>,
        blk_val_scratch, blk_idx_scratch, static_cast<const int32_t*>(nullptr),
        static_cast<int32_t*>(nullptr), static_cast<void*>(out_dist), V,
        d_params, h_sp);
}

__global__ void extract_target_topk_probs_stage2_dev_kernel(
    const float*    __restrict__ blk_val,  // [T, 256, K_top] from sample_top20_stage1_dev_kernel
    const int32_t*  __restrict__ blk_idx,  // [T, 256, K_top]
    TargetTopKDist* __restrict__ out_dist, // [T] mapped pinned host or device buffer
    int V,
    const SampleParamsDevice* __restrict__ d_params
) {
    const SampleParamsDevice p = *d_params;
    const bool greedy = (p.temperature <= 0.0f || p.top_k <= 1);
    const int K_top = greedy ? 1 : min(max(p.top_k, 1), kMaxGumbelTopK);

    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 (1 thread per Stage-1 block)
    const size_t my_base = (static_cast<size_t>(t) * 256 + tid) * K_top;

    int ptr = 0;
    float cur_v = blk_val[my_base];
    int32_t cur_i = blk_idx[my_base];

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_b[8];
    __shared__ int32_t sh_win_b;
    __shared__ float sh_top_v[kMaxGumbelTopK];
    __shared__ int32_t sh_top_i[kMaxGumbelTopK];
    __shared__ float sh_w[kMaxGumbelTopK];

    for (int k = 0; k < K_top; ++k) {
        float bv = cur_v;
        int32_t bi = cur_i;
        int32_t bb = tid;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            int32_t ob = __shfl_down_sync(0xffffffffu, bb, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bb = ob; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; sh_b[tid >> 5] = bb; }
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            int32_t blk = (tid < 8) ? sh_b[tid] : 0;
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, o);
                int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                int32_t ob = __shfl_down_sync(0xffffffffu, blk, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; blk = ob; }
            }
            if (tid == 0) {
                sh_top_v[k] = v;
                sh_top_i[k] = idx;
                sh_win_b = blk;
            }
        }
        __syncthreads();
        if (k + 1 < K_top && tid == sh_win_b) {
            ++ptr;
            if (ptr < K_top) {
                cur_v = blk_val[my_base + ptr];
                cur_i = blk_idx[my_base + ptr];
            } else {
                cur_v = -1e30f;
                cur_i = 0x7fffffff;
            }
        }
    }

    if (tid == 0) {
        TargetTopKDist* dst = out_dist + t;
        int n_valid = 0;
        while (n_valid < K_top && sh_top_i[n_valid] >= 0 && sh_top_i[n_valid] < V) {
            ++n_valid;
        }
        if (n_valid <= 0) {
            dst->count = 1;
            dst->tok_ids[0] = 0;
            dst->probs[0] = 1.0f;
            return;
        }
        if (greedy || n_valid == 1) {
            dst->count = 1;
            dst->tok_ids[0] = sh_top_i[0];
            dst->probs[0] = 1.0f;
            return;
        }
        const float inv_t = 1.0f / p.temperature;
        const float v0 = sh_top_v[0];
        float sum_p = 0.0f;
        for (int k = 0; k < n_valid; ++k) {
            const float wk = expf((sh_top_v[k] - v0) * inv_t);
            sh_w[k] = wk;
            sum_p += wk;
        }
        const float p_thresh = p.top_p * sum_p;
        float cum = 0.0f;
        int M = 0;
        double norm_sum = 0.0;
        for (int k = 0; k < n_valid; ++k) {
            if (k > 0 && p.top_p < 1.0f && cum >= p_thresh) break;
            cum += sh_w[k];
            norm_sum += static_cast<double>(sh_w[k]);
            dst->tok_ids[k] = sh_top_i[k];
            ++M;
        }
        const double inv_norm = (norm_sum > 0.0) ? (1.0 / norm_sum) : 0.0;
        for (int k = 0; k < M; ++k) {
            dst->probs[k] = (norm_sum > 0.0)
                ? static_cast<float>(static_cast<double>(sh_w[k]) * inv_norm)
                : ((k == 0) ? 1.0f : 0.0f);
        }
        dst->count = M;
    }
}

inline void launch_sample_top20_extract_dist_248k_dev(
    const float* Logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    TargetTopKDist* out_dist,
    int T, int V,
    const SampleParamsDevice* d_params,
    const int32_t* token_counts = nullptr,
    const int32_t* batch_toks = nullptr,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || V <= 0) return;
    SampleParamsDevice h_sp{};
    constexpr int NB = kSamplerTop20Blocks;
    sampler_detail::launch_pdl(
        dim3(NB, T), dim3(256), 0, stream,
        sampler_radix_stage1_kernel<NB, kMaxGumbelTopK>,
        Logits, blk_val_scratch, blk_idx_scratch, V,
        d_params, h_sp, token_counts, batch_toks);
    sampler_detail::launch_pdl(
        dim3(T), dim3(256), 0, stream,
        sampler_radix_stage2_kernel<NB, kMaxGumbelTopK, 1>,
        blk_val_scratch, blk_idx_scratch, static_cast<const int32_t*>(nullptr),
        static_cast<int32_t*>(nullptr), static_cast<void*>(out_dist), V,
        d_params, h_sp);
}

// ============================================================================
// Wave Z4b (W-1): Depth-2 Pre-Queued Self-Chained Decode Control Kernels (0B Spills!)
//   - `chain_init_kernel`: pass-by-value single-launch setup (0 H2D DMA!)
//   - `chain_cond_gate_kernel`: reads `d_ctrl->active`, drives CUDA 12.4+ IF conditional node
//   - `chain_epilogue_advance_kernel`: advances `dTokIn`/`dPosIds`/`ple_target_seq` on-device,
//     clears `d_ctrl->active` on EOS so already-queued next graph skips body with 0 state mutation,
//     and publishes output token to mapped host slot LAST via `st.release.sys.global.s32`!
// ============================================================================
struct ChainControlDevice {
    int32_t  active;            // 1 = run conditional body, 0 = EOS reached -> skip body!
    int32_t  eos0;              // primary EOS token ID (-1 if none)
    int32_t  eos1;              // secondary EOS token ID (-1 if none)
    int32_t  vocab_size;        // V
    uint64_t ple_target_seq[2]; // per-slot expected host PLE ready seq (+= 2 in IF epilogue, [0] += 1 in WHILE)
    uint32_t steps_executed;    // exact count of conditional bodies executed in chain
    uint32_t max_steps;         // max iterations for WHILE single-launch chunk (<= 128 for TDR safety!)
};

__device__ __forceinline__ int32_t optc_load_acquire_sys_s32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int32_t v = 0;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    int32_t v = *reinterpret_cast<const volatile int32_t*>(ptr);
    __threadfence_system();
    return v;
#endif
}

__global__ void chain_init_kernel(
    ChainControlDevice* __restrict__ d_ctrl,
    SampleParamsDevice* __restrict__ d_sp,
    int32_t*            __restrict__ d_tok_in,
    int32_t*            __restrict__ d_pos_ids,
    SampleParamsDevice sp_val,
    int32_t first_tok,
    int32_t first_pos,
    int32_t eos0,
    int32_t eos1,
    int32_t vocab_size,
    uint64_t seq0,
    uint64_t seq1,
    uint32_t max_steps = 0u
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        d_ctrl->active            = 1;
        d_ctrl->eos0              = eos0;
        d_ctrl->eos1              = eos1;
        d_ctrl->vocab_size        = vocab_size;
        d_ctrl->ple_target_seq[0] = seq0;
        d_ctrl->ple_target_seq[1] = seq1;
        d_ctrl->steps_executed    = 0u;
        d_ctrl->max_steps         = max_steps;
        if (d_sp != nullptr) {
            d_sp->top_k              = sp_val.top_k;
            d_sp->temperature        = sp_val.temperature;
            d_sp->top_p              = sp_val.top_p;
            d_sp->seed               = sp_val.seed;
            d_sp->presence_penalty   = sp_val.presence_penalty;
            d_sp->frequency_penalty  = sp_val.frequency_penalty;
            d_sp->apply_batch_pen    = sp_val.apply_batch_pen;
            d_sp->min_p              = sp_val.min_p;
            d_sp->repetition_penalty = sp_val.repetition_penalty;
        }
        if (d_tok_in != nullptr)  *d_tok_in = first_tok;
        if (d_pos_ids != nullptr) *d_pos_ids = first_pos;
    }
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
__global__ void chain_cond_gate_kernel(
    const int32_t* __restrict__ d_active,
    cudaGraphConditionalHandle cond_handle
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const unsigned int run = (*d_active != 0) ? 1u : 0u;
        cudaGraphSetConditional(cond_handle, run);
    }
}

// Wave Z4b (W-1v2): Single-Launch `cudaGraphCondTypeWhile` Epilogue Kernel (0B Spills!)
// Advances `dTokIn`/`dPosIds`/`ple_target_seq[0]`, checks EOS / `max_steps` / mapped `d_host_cancel_mapped`,
// calls `cudaGraphSetConditional(while_handle, keep_going)` directly inside the WHILE body (ZERO inter-graph
// WDDM launch boundaries!), and publishes `tok` to `d_out_ring_mapped[step]` LAST via `st.release.sys`!
__global__ void chain_while_epilogue_kernel(
    const int32_t*      __restrict__ d_tok_in_out,         // [1] device sampler output
    int32_t*            __restrict__ d_next_tok_in,        // [1] dTokIn
    int32_t*            __restrict__ d_pos_ids,            // [1] dPosIds
    ChainControlDevice* __restrict__ d_ctrl,               // [1] chain control block
    int32_t*            __restrict__ d_out_ring_mapped,    // [max_chunk_steps] mapped host token ring
    const int32_t*      __restrict__ d_host_cancel_mapped, // [1] mapped host cancel flag (0=run, 1=stop)
    cudaGraphConditionalHandle while_handle
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int32_t  tok   = *d_tok_in_out;
        const uint32_t step  = d_ctrl->steps_executed;
        const uint32_t nexts = step + 1u;
        const int32_t  eos0  = d_ctrl->eos0;
        const int32_t  eos1  = d_ctrl->eos1;
        const int32_t  V     = d_ctrl->vocab_size;
        const bool is_eos    = (tok == eos0) || (tok == eos1) || (tok < 0) || (tok >= V);
        const bool is_last   = (nexts >= d_ctrl->max_steps);
        const bool canceled  = (d_host_cancel_mapped != nullptr) && (optc_load_acquire_sys_s32(d_host_cancel_mapped) != 0);
        const bool keep      = (!is_eos && !is_last && !canceled);
        if (keep) {
            *d_next_tok_in = tok;
            *d_pos_ids     = *d_pos_ids + 1;
            d_ctrl->ple_target_seq[0] += 1ULL;
        } else {
            d_ctrl->active = 0;
        }
        d_ctrl->steps_executed = nexts;
        cudaGraphSetConditional(while_handle, keep ? 1u : 0u);
        optc_store_release_sys_s32(d_out_ring_mapped + step, tok);
    }
}
#endif

__global__ void chain_epilogue_advance_kernel(
    const int32_t*      __restrict__ d_tok_in_out,      // [1] device output token written by sampler
    int32_t*            __restrict__ d_next_tok_in,     // [1] dTokIn (advanced on-device for next step)
    int32_t*            __restrict__ d_pos_ids,         // [1] dPosIds (incremented += 1 on-device)
    ChainControlDevice* __restrict__ d_ctrl,            // [1] chain control block
    int32_t*            __restrict__ d_out_mapped_slot, // [1] mapped host output slot (st.release.sys LAST!)
    int slot
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int32_t tok  = *d_tok_in_out;
        const int32_t eos0 = d_ctrl->eos0;
        const int32_t eos1 = d_ctrl->eos1;
        const int32_t V    = d_ctrl->vocab_size;
        const bool is_eos  = (tok == eos0) || (tok == eos1) || (tok < 0) || (tok >= V);
        if (is_eos) {
            d_ctrl->active = 0;
        } else {
            *d_next_tok_in = tok;
            *d_pos_ids     = *d_pos_ids + 1;
        }
        d_ctrl->ple_target_seq[slot & 1] += 2ULL;
        d_ctrl->steps_executed           += 1u;
        optc_store_release_sys_s32(d_out_mapped_slot, tok);
    }
}

} // namespace optc::kernels
