#pragma once
// Wave M3 — Blackwell `sm_120a` KV-Shared Split-KV Tensor-Core Target SWA (`T=2..16`)
// (`kernels/dense_swa_t16_m3.cuh`)
//
// Self-contained header (namespace `optc::kernels`), ZERO external kernel dependencies,
// `-rdc=false` safe (ALL `__global__` kernels are `static __global__`, 0 external symbols),
// 0B register spills, 0B stack frame, 0B lmem, <= 48.0 KiB static SMEM,
// 100% deterministic ascending-order Split-KV reduction (`10x` CUDA Graph `diff_bits == 0`).
//
// Solves P0-2a (`OPTC_MUSE_SWA_T16_M3=1`, default ON):
//   - Replaces Wave M1/M2 `dense_swa_small_t_tc_kernel` (`grid=(16,2)=32` CTAs, 81% SMs idle,
//     16x redundant 78 MiB SWA-2048 ring reloads -> `81.6 us/L` / `3.18 ms/39L` at `pos >= 2048`).
//   - KV-Shared Split-KV `m16n8k16` BF16 TC Kernel (`BM=64`, `BKV=32`, 2-stage `cp.async.cg.L2::256B`):
//     * 4 warps/CTA (`128` threads) hold `64` Q-rows (`4` tokens x `16` GQA heads at Muse 30B `gqa=16`;
//       also handles `muse_mini` `4Q/2KV gqa=2 W=16` and arbitrary `gqa` cleanly).
//     * `grid = (q_tiles, S_SPLITS, Hkv)` with `blockIdx.x = q_tile` varying fastest so all `4` Q-tiles
//       of the same `(split, hkv)` launch concurrently and share the exact same `64 KiB` KV slice in L2!
//     * `S_SPLITS = 16` for `swa_window > 128` -> `128` CTAs on RTX 5090 (170 SMs), followed by
//       Blackwell PDL `dense_swa_t16_m3_reduce_gate_kernel` (pre-PDL `sigmoid(Gate)` + ascending merge).
//     * `S_SPLITS = 1` single-launch path for `swa_window <= 128` (ZERO scratch, fused `* sigmoid(Gate)`).
//     * Supports both `ring_cap == swa_window` AND zero-rollback `ring_cap == swa_window + B` (`2064`)
//       with division-free incremental ring wraparound in the hot KV loop.
//   - Also provides fast warp-per-head shared-RoPE prep (`launch_dense_swa_t16_prep_m3`) and
//     vectorized `ring_cap`-aware commit (`launch_dense_swa_ring_commit_m3`) with Blackwell PDL.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace optc::kernels {

static constexpr int kSwaT16M3HeadDim    = 128;
static constexpr int kSwaT16M3MaxT       = 16;
static constexpr int kSwaT16M3MaxHq      = 32;
static constexpr int kSwaT16M3MaxSplits  = 16;
static constexpr int kSwaSuffixM4MaxT    = 256;
static constexpr int kSwaSuffixM4MaxTS   = 1024; // supports T<=64 x S=16, T<=128 x S=8, and T<=256 x S=4

// Runtime switch (`OPTC_MUSE_SWA_T16_M3`, default ON; cached once per process, 100% CUDA-Graph safe)
inline bool& optc_muse_swa_t16_m3_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_SWA_T16_M3");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_muse_swa_t16_m3() noexcept { return optc_muse_swa_t16_m3_state(); }
inline void optc_set_muse_swa_t16_m3(bool en) noexcept { optc_muse_swa_t16_m3_state() = en; }

// Wave M4-2a Runtime switch (`OPTC_MUSE_SWA_SUFFIX_M4`, default ON; cached once per process, CUDA-Graph safe)
inline bool& optc_muse_swa_suffix_m4_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_SWA_SUFFIX_M4");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_muse_swa_suffix_m4() noexcept { return optc_muse_swa_suffix_m4_state(); }
inline void optc_set_muse_swa_suffix_m4(bool en) noexcept { optc_muse_swa_suffix_m4_state() = en; }

// Wave M4-2b Runtime switch (`OPTC_MUSE_ROPE_CACHE`, default ON; cached once per process, CUDA-Graph safe)
inline bool& optc_muse_rope_cache_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_ROPE_CACHE");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_muse_rope_cache() noexcept { return optc_muse_rope_cache_state(); }
inline void optc_set_muse_rope_cache(bool en) noexcept { optc_muse_rope_cache_state() = en; }

// Required device buffer size for M4-2b per-chunk cached RoPE table `[max_T, D/2]` float2(cos, sin)
inline size_t dense_rope_cache_bytes(int max_T) noexcept {
    return (max_T > 0) ? (static_cast<size_t>(max_T) * 64ULL * sizeof(float2)) : 0ULL;
}

namespace swa_t16_m3_detail {

inline bool pdl_enabled() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_T1_PDL");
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
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ int swz128_chunk(int row, int chunk) {
    return (chunk ^ (row & 7)) << 3;
}

__device__ __forceinline__ void cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes >= 16) *reinterpret_cast<uint4*>(smem_dst) = __ldg(reinterpret_cast<const uint4*>(gmem_src));
    else                 *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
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

__device__ __forceinline__ void ldmatrix_x4_bf16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2_bf16(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans_bf16(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_f2_bf162_u32(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ int ring_slot_mod(int pos, int rcap) {
    return ((rcap & (rcap - 1)) == 0) ? (pos & (rcap - 1)) : (pos % rcap);
}

__device__ __forceinline__ void rope_neox_pair_fp64(
    int pos, int pair_i, float rope_theta, float& out_c, float& out_s
) {
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    const double neg_log_step = (rope_theta == 500000.0f)
        ? -0.20503692777194263
        : (-log(static_cast<double>(rope_theta)) * (1.0 / 64.0));
    const double freq   = exp(neg_log_step * static_cast<double>(pair_i));
    const double cycles = static_cast<double>(pos) * freq * kInvTwoPi;
    const float  ang    = static_cast<float>((cycles - floor(cycles)) * kTwoPi);
    __sincosf(ang, &out_s, &out_c);
}

__device__ __forceinline__ float ex2_approx_f32(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ int swa_suffix_eff_splits(int max_kv_span, int S_launch) {
    if (S_launch <= 1) return 1;
    const int total_tiles = (max_kv_span + 31) >> 5; // BKV = 32
    // Min 2 tiles (64 tokens) per split: pos<64 -> 1, pos=512 -> 8, pos>=1024 -> S_launch
    return max(1, min(S_launch, total_tiles >> 1));
}

// Self-contained L2-hot static Split-KV scratch (16.25 MiB << 96 MiB L2 on RTX 5090).
// Shared across BOTH Wave M3 (`T=2..16`, `T*S <= 256`) and Wave M4-2a (`T=17..128`, `T*S <= 1024`).
// Used automatically whenever caller passes `part_m == nullptr` or insufficient `part_max_splits`,
// keeping all existing callers 100% overflow-free and 100% CUDA-Graph safe (zero `cudaMalloc`).
static __device__ alignas(16) float g_swa_t16_m3_part_m[kSwaSuffixM4MaxTS * kSwaT16M3MaxHq];
static __device__ alignas(16) float g_swa_t16_m3_part_l[kSwaSuffixM4MaxTS * kSwaT16M3MaxHq];
static __device__ alignas(16) float g_swa_t16_m3_part_o[kSwaSuffixM4MaxTS * kSwaT16M3MaxHq * kSwaT16M3HeadDim];

} // namespace swa_t16_m3_detail

// ============================================================================
// 1. Optional Fast Shared-RoPE Warp-Per-Head SWA QK-Norm + NeoX RoPE Prep (`T <= 16`)
//    Computes `cos/sin[64]` ONCE per CTA (shared across all warps/heads of token `t`),
//    eliminating redundant FP64 trig across `Hq + Hkv` heads, with coalesced 128B loads/stores + PDL!
// ============================================================================
static __global__ __launch_bounds__(128, 6)
void dense_swa_t16_prep_m3_kernel(
    const __nv_bfloat16* __restrict__ QKV_G,       // [T, row_stride] ([Q, K, V, (Gate)])
    __nv_bfloat16*       __restrict__ Q_out,       // [T, Hq, 128]
    __nv_bfloat16*       __restrict__ K_dst,       // [T, Hkv, 128]
    __nv_bfloat16*       __restrict__ V_dst,       // [T, Hkv, 128]
    const int32_t*       __restrict__ pos_ids,     // [T]
    const float*         __restrict__ q_gamma,     // optional [128] FP32
    const float*         __restrict__ k_gamma,     // optional [128] FP32
    int T, int Hq, int Hkv, int row_stride, float rope_theta, float eps
) {
    constexpr int D = kSwaT16M3HeadDim;
    const int t        = static_cast<int>(blockIdx.y);
    const int h_cta    = static_cast<int>(blockIdx.x);
    const int n_h_ctas = static_cast<int>(gridDim.x);
    if (t >= T) return;

    const int tid  = threadIdx.x; // 0..127
    const int wp   = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31

    __shared__ alignas(16) float sh_cos[64];
    __shared__ alignas(16) float sh_sin[64];
    __shared__ alignas(16) float sh_qg[D];
    __shared__ alignas(16) float sh_kg[D];

    // Pre-PDL: stage immutable norm weights (if any) BEFORE waiting on upstream QKV_G GEMM!
    if (q_gamma != nullptr) sh_qg[tid] = __ldg(q_gamma + tid);
    if (k_gamma != nullptr) sh_kg[tid] = __ldg(k_gamma + tid);

    const int pos = __ldg(pos_ids + t);
    if (tid < 64) {
        float c, s;
        swa_t16_m3_detail::rope_neox_pair_fp64(pos, tid, rope_theta, c, s);
        sh_cos[tid] = c;
        sh_sin[tid] = s;
    }

    swa_t16_m3_detail::pdl_wait();
    __syncthreads();

    const int total_h = Hq + Hkv;
    const size_t c_q  = static_cast<size_t>(Hq) * D;
    const size_t c_kv = static_cast<size_t>(Hkv) * D;
    const __nv_bfloat16* row_in = QKV_G + static_cast<size_t>(t) * row_stride;

    const int p0 = lane * 2;
    const int p1 = p0 + 1;
    const float c0 = sh_cos[p0], s0 = sh_sin[p0];
    const float c1 = sh_cos[p1], s1 = sh_sin[p1];

    const int warp_gid = h_cta * 4 + wp;
    const int warp_str = n_h_ctas * 4;
    for (int h = warp_gid; h < total_h; h += warp_str) {
        const bool is_q = (h < Hq);
        const int h_loc = is_q ? h : (h - Hq);
        const __nv_bfloat16* src = is_q
            ? (row_in + static_cast<size_t>(h_loc) * D)
            : (row_in + c_q + static_cast<size_t>(h_loc) * D);

        const __nv_bfloat162 lo_b2 = *reinterpret_cast<const __nv_bfloat162*>(src + p0);
        const __nv_bfloat162 hi_b2 = *reinterpret_cast<const __nv_bfloat162*>(src + 64 + p0);
        const float2 lo_f = __bfloat1622float2(lo_b2);
        const float2 hi_f = __bfloat1622float2(hi_b2);

        float ss = fmaf(lo_f.x, lo_f.x, fmaf(lo_f.y, lo_f.y, fmaf(hi_f.x, hi_f.x, hi_f.y * hi_f.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, off);
        }
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

        float x0 = lo_f.x * inv;
        float x1 = lo_f.y * inv;
        float y0 = hi_f.x * inv;
        float y1 = hi_f.y * inv;
        if (is_q && q_gamma != nullptr) {
            x0 *= sh_qg[p0]; x1 *= sh_qg[p1]; y0 *= sh_qg[64 + p0]; y1 *= sh_qg[64 + p1];
        } else if (!is_q && k_gamma != nullptr) {
            x0 *= sh_kg[p0]; x1 *= sh_kg[p1]; y0 *= sh_kg[64 + p0]; y1 *= sh_kg[64 + p1];
        }

        const __nv_bfloat162 rot_lo = __floats2bfloat162_rn(x0 * c0 - y0 * s0, x1 * c1 - y1 * s1);
        const __nv_bfloat162 rot_hi = __floats2bfloat162_rn(y0 * c0 + x0 * s0, y1 * c1 + x1 * s1);

        if (is_q) {
            __nv_bfloat16* qd = Q_out + (static_cast<size_t>(t) * Hq + h_loc) * D;
            *reinterpret_cast<__nv_bfloat162*>(qd + p0)      = rot_lo;
            *reinterpret_cast<__nv_bfloat162*>(qd + 64 + p0) = rot_hi;
        } else {
            const size_t kv_off = (static_cast<size_t>(t) * Hkv + h_loc) * D;
            *reinterpret_cast<__nv_bfloat162*>(K_dst + kv_off + p0)      = rot_lo;
            *reinterpret_cast<__nv_bfloat162*>(K_dst + kv_off + 64 + p0) = rot_hi;
            const __nv_bfloat16* v_src = row_in + c_q + c_kv + static_cast<size_t>(h_loc) * D;
            *reinterpret_cast<__nv_bfloat162*>(V_dst + kv_off + p0)      = *reinterpret_cast<const __nv_bfloat162*>(v_src + p0);
            *reinterpret_cast<__nv_bfloat162*>(V_dst + kv_off + 64 + p0) = *reinterpret_cast<const __nv_bfloat162*>(v_src + 64 + p0);
        }
    }
    swa_t16_m3_detail::pdl_trigger();
}

inline void launch_dense_swa_t16_prep_m3(
    const __nv_bfloat16* QKV_G,
    __nv_bfloat16*       Q_out,
    __nv_bfloat16*       K_dst,
    __nv_bfloat16*       V_dst,
    const int32_t*       pos_ids,
    const float*         q_gamma,
    const float*         k_gamma,
    int T, int Hq, int Hkv, int row_stride, float rope_theta, float eps,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    const int total_h = Hq + Hkv;
    const int h_ctas  = (total_h >= 16) ? 4 : ((total_h + 3) / 4);
    swa_t16_m3_detail::launch_pdl(
        swa_t16_m3_detail::pdl_enabled(),
        dim3(h_ctas, T), dim3(128), 0, stream,
        dense_swa_t16_prep_m3_kernel,
        QKV_G, Q_out, K_dst, V_dst, pos_ids, q_gamma, k_gamma,
        T, Hq, Hkv, row_stride, rope_theta, eps);
}

// ============================================================================
// 2. Vectorized `ring_cap`-Aware SWA Ring Commit Kernel (`W` or `W + B` zero-rollback!)
// ============================================================================
static __global__ __launch_bounds__(128, 8)
void dense_swa_ring_commit_m3_kernel(
    const __nv_bfloat16* __restrict__ K_chunk, // [T, Hkv, 128]
    const __nv_bfloat16* __restrict__ V_chunk, // [T, Hkv, 128]
    __nv_bfloat16*       __restrict__ K_ring,  // [Hkv, rcap, 128]
    __nv_bfloat16*       __restrict__ V_ring,  // [Hkv, rcap, 128]
    const int32_t*       __restrict__ pos_ids, // [T]
    int t_start, int n_commit, int Hkv, int rcap
) {
    constexpr int D = kSwaT16M3HeadDim;
    const int pair_idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 4);
    const int lane16   = threadIdx.x & 15;
    if (pair_idx >= n_commit * Hkv) return;

    const int k_idx = pair_idx / Hkv;
    const int hkv   = pair_idx - k_idx * Hkv;
    const int t     = t_start + k_idx;
    const int pos   = __ldg(pos_ids + t);
    const int slot  = swa_t16_m3_detail::ring_slot_mod(pos, rcap);

    swa_t16_m3_detail::pdl_wait();
    const size_t src_off = (static_cast<size_t>(t) * Hkv + hkv) * D + lane16 * 8;
    const size_t dst_off = (static_cast<size_t>(hkv) * rcap + slot) * D + lane16 * 8;
    *reinterpret_cast<uint4*>(K_ring + dst_off) = *reinterpret_cast<const uint4*>(K_chunk + src_off);
    *reinterpret_cast<uint4*>(V_ring + dst_off) = *reinterpret_cast<const uint4*>(V_chunk + src_off);
    swa_t16_m3_detail::pdl_trigger();
}

inline void launch_dense_swa_ring_commit_m3(
    const __nv_bfloat16* K_chunk,
    const __nv_bfloat16* V_chunk,
    __nv_bfloat16*       K_ring,
    __nv_bfloat16*       V_ring,
    const int32_t*       pos_ids,
    int T, int Hkv, int swa_window,
    cudaStream_t stream = nullptr,
    int ring_cap = 0
) {
    if (T <= 0 || Hkv <= 0 || swa_window <= 0) return;
    const int rcap     = (ring_cap > 0) ? ring_cap : swa_window;
    const int n_commit = (T < rcap) ? T : rcap;
    const int t_start  = T - n_commit;
    swa_t16_m3_detail::launch_pdl(
        swa_t16_m3_detail::pdl_enabled(),
        dim3((n_commit * Hkv + 7) / 8), dim3(128), 0, stream,
        dense_swa_ring_commit_m3_kernel,
        K_chunk, V_chunk, K_ring, V_ring, pos_ids, t_start, n_commit, Hkv, rcap);
}

// ============================================================================
// 3. P0-2a Core: KV-Shared Split-KV `m16n8k16` BF16 TC Target SWA (`T=2..16`)
//    - `BM = 64` (4 warps x 16 Q-rows), `BKV = 32`, `STAGES = 2` (`cp.async.cg.L2::256B`)
//    - Static SMEM: `sh_q[4][16][128]` (16 KiB) + union(`kv[2][32][128]` x2, `ep[4][16][128]` FP32) (32 KiB)
//      = EXACTLY 49,152 B (`48.0 KiB`) -> 2 CTAs/SM on sm_120a, 0B register spills, 0B stack/lmem!
//    - `grid = dim3(q_tiles, S_SPLITS, Hkv)` -> `q_tile` varies fastest for 100% L2 sharing across Q-tiles!
// ============================================================================
template <int S_SPLITS, bool IS_TREE = false>
static __global__ __launch_bounds__(128, 2)
void dense_swa_t16_m3_split_kernel(
    const __nv_bfloat16* __restrict__ Q,        // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ K_ring,   // [Hkv, rcap, 128]
    const __nv_bfloat16* __restrict__ V_ring,   // [Hkv, rcap, 128]
    const __nv_bfloat16* __restrict__ K_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* __restrict__ V_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* __restrict__ Gate_src, // optional [T, gate_row_stride] (used when S_SPLITS == 1)
    __nv_bfloat16*       __restrict__ Out,      // [T, Hq, 128] (used when S_SPLITS == 1)
    float*               __restrict__ part_m,   // [T, Hq, S_SPLITS] (nullptr -> internal L2 scratch)
    float*               __restrict__ part_l,   // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,   // [T, Hq, S_SPLITS, 128]
    const int32_t*       __restrict__ pos_ids,  // [T] (linear: pos_ids; tree: abs_pos = anchor_pos + depth[i])
    int T, int Hq, int Hkv, int swa_window, int rcap,
    int gate_row_stride, int gate_col_offset, float scale_log2e,
    const int32_t*       __restrict__ d_anchor_pos    = nullptr, // IS_TREE only: [1] (nullptr -> pos_ids[0])
    const uint32_t*      __restrict__ d_ancestor_mask = nullptr  // IS_TREE only: [T] bitmask
) {
    constexpr int D      = kSwaT16M3HeadDim;
    constexpr int kWarps = 4;
    constexpr int BKV    = 32;
    constexpr float kLn2 = 0.69314718055994530942f;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int q_base  = static_cast<int>(blockIdx.x) * 64;
    const int split   = (S_SPLITS > 1) ? static_cast<int>(blockIdx.y) : 0;
    const int hkv     = static_cast<int>(blockIdx.z);
    if (q_base >= total_q || hkv >= Hkv) return;

    const int tid  = threadIdx.x; // 0..127
    const int wp   = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

    __shared__ alignas(16) __nv_bfloat16 sh_q[kWarps][16][D]; // 16,384 B
    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 k[2][BKV][D]; // 16,384 B
            alignas(16) __nv_bfloat16 v[2][BKV][D]; // 16,384 B
        } kv;
        alignas(16) float ep[kWarps][16][D];        // 32,768 B (aliased!)
    } sh;

    float* pm = (part_m != nullptr) ? part_m : swa_t16_m3_detail::g_swa_t16_m3_part_m;
    float* pl = (part_l != nullptr) ? part_l : swa_t16_m3_detail::g_swa_t16_m3_part_l;
    float* po = (part_o != nullptr) ? part_o : swa_t16_m3_detail::g_swa_t16_m3_part_o;

    // Wait for upstream prep kernel (`Q`, `K_chunk`, `V_chunk`) before reading activations
    swa_t16_m3_detail::pdl_wait();

    const int chunk_start_pos = (IS_TREE && d_anchor_pos != nullptr) ? __ldg(d_anchor_pos) : __ldg(pos_ids);
    const int q_last          = min(total_q - 1, q_base + 63);
    int kv_beg_cta;
    int kv_end_cta;
    if constexpr (IS_TREE) {
        kv_beg_cta = max(0, chunk_start_pos - (swa_window - 1));
        kv_end_cta = chunk_start_pos + T;
    } else {
        const int t_first = q_base / gqa;
        const int t_last  = q_last / gqa;
        kv_beg_cta = max(0, __ldg(pos_ids + t_first) - (swa_window - 1));
        kv_end_cta = __ldg(pos_ids + t_last) + 1;
    }
    const int total_kv_cta    = max(0, kv_end_cta - kv_beg_cta);
    const int total_tiles     = (total_kv_cta + BKV - 1) / BKV;

    int tile_beg = 0;
    int tile_cnt = total_tiles;
    if constexpr (S_SPLITS > 1) {
        const int base_t = total_tiles / S_SPLITS;
        const int rem_t  = total_tiles - base_t * S_SPLITS;
        tile_beg = split * base_t + min(split, rem_t);
        tile_cnt = base_t + ((split < rem_t) ? 1 : 0);
    }

    // Fast exit for empty splits (e.g., short context `pos=16` with `S_SPLITS=16`)
    if (tile_cnt <= 0) {
        if constexpr (S_SPLITS > 1) {
            if (lane < 16) {
                const int q_idx = q_base + wp * 16 + lane;
                if (q_idx < total_q) {
                    const int qt = q_idx / gqa;
                    const int lq = q_idx - qt * gqa;
                    const int hq = hkv * gqa + lq;
                    const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + split;
                    pm[sp_idx] = -1e30f;
                    pl[sp_idx] = 0.0f;
                }
            }
            swa_t16_m3_detail::pdl_trigger();
        } else {
            // S_SPLITS == 1 with 0 KV tokens: zero output
            for (int r = 0; r < 16; ++r) {
                const int q_idx = q_base + wp * 16 + r;
                if (q_idx < total_q) {
                    const int qt = q_idx / gqa;
                    const int lq = q_idx - qt * gqa;
                    const int hq = hkv * gqa + lq;
                    *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qt) * Hq + hq) * D + lane * 4) = make_uint2(0u, 0u);
                }
            }
            swa_t16_m3_detail::pdl_trigger();
        }
        return;
    }

    const int ld_c8 = tid & 15; // 0..15 (16B chunk)
    const int ld_r0 = tid >> 4; // 0..7

    auto issue_kv_tile = [&](int stage, int tile_kv0, int slot_base) {
        const int tile_n = min(BKV, kv_end_cta - tile_kv0);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int tk = p * 8 + ld_r0;
            const bool valid = (tk < tile_n);
            const __nv_bfloat16* k_src = K_ring;
            const __nv_bfloat16* v_src = V_ring;
            if (valid) {
                const int kv_pos = tile_kv0 + tk;
                if (kv_pos < chunk_start_pos) {
                    int slot = slot_base + tk;
                    if (rcap >= BKV) {
                        if (slot >= rcap) slot -= rcap;
                    } else {
                        slot %= rcap;
                    }
                    const size_t off = (static_cast<size_t>(hkv) * rcap + slot) * D + ld_c8 * 8;
                    k_src = K_ring + off;
                    v_src = V_ring + off;
                } else {
                    const int c_idx = kv_pos - chunk_start_pos;
                    const size_t off = (static_cast<size_t>(c_idx) * Hkv + hkv) * D + ld_c8 * 8;
                    k_src = K_chunk + off;
                    v_src = V_chunk + off;
                }
            }
            const int swz_c = swa_t16_m3_detail::swz128_chunk(tk, ld_c8);
            swa_t16_m3_detail::cp_async_cg_16_pred(&sh.kv.k[stage][tk][swz_c], k_src, valid ? 16 : 0);
            swa_t16_m3_detail::cp_async_cg_16_pred(&sh.kv.v[stage][tk][swz_c], v_src, valid ? 16 : 0);
        }
        swa_t16_m3_detail::cp_async_commit();
    };

    // 1. Issue tile 0 cp.async FIRST to overlap HBM latency with Q staging!
    int cur_tile_kv0 = kv_beg_cta + tile_beg * BKV;
    int cur_slot     = swa_t16_m3_detail::ring_slot_mod(cur_tile_kv0, rcap);
    issue_kv_tile(0, cur_tile_kv0, cur_slot);

    // 2. Stage each warp's 16 Q-rows into XOR-swizzled `sh_q[wp][16][128]`
    {
        const int c8   = lane & 15;
        const int r_hi = lane >> 4; // 0..1
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r     = p * 2 + r_hi;
            const int q_idx = q_base + wp * 16 + r;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (q_idx < total_q) {
                const int qt = q_idx / gqa;
                const int lq = q_idx - qt * gqa;
                const int hq = hkv * gqa + lq;
                qv = __ldg(reinterpret_cast<const uint4*>(
                    Q + (static_cast<size_t>(qt) * Hq + hq) * D + c8 * 8));
            }
            *reinterpret_cast<uint4*>(&sh_q[wp][r][swa_t16_m3_detail::swz128_chunk(r, c8)]) = qv;
        }
    }

    // Per-lane causal & SWA window bounds for `row_lo = g` and `row_hi = g + 8`
    const int q_idx_lo  = q_base + wp * 16 + g;
    const int q_idx_hi  = q_idx_lo + 8;
    const int qt_lo     = q_idx_lo / gqa;
    const int qt_hi     = q_idx_hi / gqa;
    const int q_pos_lo  = (q_idx_lo < total_q) ? __ldg(pos_ids + qt_lo) : -1;
    const int q_pos_hi  = (q_idx_hi < total_q) ? __ldg(pos_ids + qt_hi) : -1;
    const int kv_beg_lo = (q_pos_lo >= 0) ? max(0, q_pos_lo - (swa_window - 1)) : 0x3fffffff;
    const int kv_beg_hi = (q_pos_hi >= 0) ? max(0, q_pos_hi - (swa_window - 1)) : 0x3fffffff;
    uint32_t anc_mask_lo = 0u;
    uint32_t anc_mask_hi = 0u;
    if constexpr (IS_TREE) {
        anc_mask_lo = (q_idx_lo < total_q)
            ? ((d_ancestor_mask != nullptr) ? __ldg(d_ancestor_mask + qt_lo) : ((2u << qt_lo) - 1u))
            : 0u;
        anc_mask_hi = (q_idx_hi < total_q)
            ? ((d_ancestor_mask != nullptr) ? __ldg(d_ancestor_mask + qt_hi) : ((2u << qt_hi) - 1u))
            : 0u;
    }

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int rq   = lane & 15;
    const int cq_h = lane >> 4;
    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;
    const int rv   = lane & 15;

    // 3. Main 2-stage pipelined BKV=32 KV tile loop
    int cur_stage = 0;
    for (int it = 0; it < tile_cnt; ++it) {
        const int tile_kv0 = cur_tile_kv0;
        const int tile_n   = min(BKV, kv_end_cta - tile_kv0);

        if (it + 1 < tile_cnt) {
            const int nxt_stage = cur_stage ^ 1;
            const int nxt_kv0   = tile_kv0 + BKV;
            int nxt_slot        = cur_slot + BKV;
            if (rcap >= BKV) {
                if (nxt_slot >= rcap) nxt_slot -= rcap;
            } else {
                nxt_slot %= rcap;
            }
            issue_kv_tile(nxt_stage, nxt_kv0, nxt_slot);
            cur_tile_kv0 = nxt_kv0;
            cur_slot     = nxt_slot;
            swa_t16_m3_detail::cp_async_wait<1>();
        } else {
            swa_t16_m3_detail::cp_async_wait<0>();
        }
        __syncthreads();

        // S[16, 32] = Q[16, 128] @ K[32, 128]^T
        float s[4][4] = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh_q[wp][rq][swa_t16_m3_detail::swz128_chunk(rq, kd * 2 + cq_h)]));
            swa_t16_m3_detail::ldmatrix_x4_bf16(a0, a1, a2, a3, aq);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                const int r_k = nt * 8 + rk;
                const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.k[cur_stage][r_k][swa_t16_m3_detail::swz128_chunk(r_k, kd * 2 + ck_h)]));
                swa_t16_m3_detail::ldmatrix_x2_bf16(b0, b1, ak);
                swa_t16_m3_detail::mma_m16n8k16_bf16(
                    s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        // Exact causal/tree + SWA window masking & pre-scaled log2e online softmax
        float mt_lo = -1e30f;
        float mt_hi = -1e30f;
        if constexpr (IS_TREE) {
            if (tile_kv0 + BKV <= chunk_start_pos && tile_n == BKV) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int tk0 = nt * 8 + t4 * 2;
                    const int tk1 = tk0 + 1;
                    const int p0  = tile_kv0 + tk0;
                    const int p1  = tile_kv0 + tk1;
                    const bool v0_lo = (p0 >= kv_beg_lo);
                    const bool v1_lo = (p1 >= kv_beg_lo);
                    const bool v0_hi = (p0 >= kv_beg_hi);
                    const bool v1_hi = (p1 >= kv_beg_hi);
                    s[nt][0] = v0_lo ? (s[nt][0] * scale_log2e) : -1e30f;
                    s[nt][1] = v1_lo ? (s[nt][1] * scale_log2e) : -1e30f;
                    s[nt][2] = v0_hi ? (s[nt][2] * scale_log2e) : -1e30f;
                    s[nt][3] = v1_hi ? (s[nt][3] * scale_log2e) : -1e30f;
                    mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                    mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int tk0 = nt * 8 + t4 * 2;
                    const int tk1 = tk0 + 1;
                    const int p0  = tile_kv0 + tk0;
                    const int p1  = tile_kv0 + tk1;
                    const bool in0 = (tk0 < tile_n);
                    const bool in1 = (tk1 < tile_n);
                    const bool t0  = in0 && (p0 >= chunk_start_pos);
                    const bool t1  = in1 && (p1 >= chunk_start_pos);
                    const uint32_t bit0 = t0 ? (1u << (p0 - chunk_start_pos)) : 0u;
                    const uint32_t bit1 = t1 ? (1u << (p1 - chunk_start_pos)) : 0u;
                    const bool v0_lo = in0 && (t0 ? ((anc_mask_lo & bit0) != 0u) : (p0 >= kv_beg_lo));
                    const bool v1_lo = in1 && (t1 ? ((anc_mask_lo & bit1) != 0u) : (p1 >= kv_beg_lo));
                    const bool v0_hi = in0 && (t0 ? ((anc_mask_hi & bit0) != 0u) : (p0 >= kv_beg_hi));
                    const bool v1_hi = in1 && (t1 ? ((anc_mask_hi & bit1) != 0u) : (p1 >= kv_beg_hi));
                    s[nt][0] = v0_lo ? (s[nt][0] * scale_log2e) : -1e30f;
                    s[nt][1] = v1_lo ? (s[nt][1] * scale_log2e) : -1e30f;
                    s[nt][2] = v0_hi ? (s[nt][2] * scale_log2e) : -1e30f;
                    s[nt][3] = v1_hi ? (s[nt][3] * scale_log2e) : -1e30f;
                    mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                    mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
                }
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tk0 = nt * 8 + t4 * 2;
                const int tk1 = tk0 + 1;
                const int p0  = tile_kv0 + tk0;
                const int p1  = tile_kv0 + tk1;
                const bool v0_lo = (tk0 < tile_n) && (p0 >= kv_beg_lo) && (p0 <= q_pos_lo);
                const bool v1_lo = (tk1 < tile_n) && (p1 >= kv_beg_lo) && (p1 <= q_pos_lo);
                const bool v0_hi = (tk0 < tile_n) && (p0 >= kv_beg_hi) && (p0 <= q_pos_hi);
                const bool v1_hi = (tk1 < tile_n) && (p1 >= kv_beg_hi) && (p1 <= q_pos_hi);
                s[nt][0] = v0_lo ? (s[nt][0] * scale_log2e) : -1e30f;
                s[nt][1] = v1_lo ? (s[nt][1] * scale_log2e) : -1e30f;
                s[nt][2] = v0_hi ? (s[nt][2] * scale_log2e) : -1e30f;
                s[nt][3] = v1_hi ? (s[nt][3] * scale_log2e) : -1e30f;
                mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
            }
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

        const bool any_lo = (mt_lo > -1e29f);
        const bool any_hi = (mt_hi > -1e29f);
        const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
        const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
        const float al_lo = any_lo ? ((l_lo > 0.0f) ? exp2f(m_lo - mn_lo) : 0.0f) : 1.0f;
        const float al_hi = any_hi ? ((l_hi > 0.0f) ? exp2f(m_hi - mn_hi) : 0.0f) : 1.0f;

        if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                o[dt][2] *= al_hi; o[dt][3] *= al_hi;
            }
        }

        float ps_lo = 0.0f, ps_hi = 0.0f;
        uint32_t pa[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int n0 = ks * 2;
            const int n1 = n0 + 1;
            const float p00 = (s[n0][0] > -1e29f) ? exp2f(s[n0][0] - mn_lo) : 0.0f;
            const float p01 = (s[n0][1] > -1e29f) ? exp2f(s[n0][1] - mn_lo) : 0.0f;
            const float p10 = (s[n1][0] > -1e29f) ? exp2f(s[n1][0] - mn_lo) : 0.0f;
            const float p11 = (s[n1][1] > -1e29f) ? exp2f(s[n1][1] - mn_lo) : 0.0f;
            ps_lo += (p00 + p01) + (p10 + p11);

            const float p02 = (s[n0][2] > -1e29f) ? exp2f(s[n0][2] - mn_hi) : 0.0f;
            const float p03 = (s[n0][3] > -1e29f) ? exp2f(s[n0][3] - mn_hi) : 0.0f;
            const float p12 = (s[n1][2] > -1e29f) ? exp2f(s[n1][2] - mn_hi) : 0.0f;
            const float p13 = (s[n1][3] > -1e29f) ? exp2f(s[n1][3] - mn_hi) : 0.0f;
            ps_hi += (p02 + p03) + (p12 + p13);

            pa[ks][0] = swa_t16_m3_detail::pack_f2_bf162_u32(p00, p01);
            pa[ks][1] = swa_t16_m3_detail::pack_f2_bf162_u32(p02, p03);
            pa[ks][2] = swa_t16_m3_detail::pack_f2_bf162_u32(p10, p11);
            pa[ks][3] = swa_t16_m3_detail::pack_f2_bf162_u32(p12, p13);
        }
        // Unconditional warp shuffles (safe when gqa < 16 & rows diverge across g=0..7)
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        if (any_lo) {
            l_lo = l_lo * al_lo + ps_lo;
            m_lo = mn_lo;
        }
        if (any_hi) {
            l_hi = l_hi * al_hi + ps_hi;
            m_hi = mn_hi;
        }

        // O[16, 128] += P[16, 32] @ V[32, 128]
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int r_v = ks * 16 + rv;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb0, vb1;
                const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.v[cur_stage][r_v][swa_t16_m3_detail::swz128_chunk(r_v, dt)]));
                swa_t16_m3_detail::ldmatrix_x2_trans_bf16(vb0, vb1, av);
                swa_t16_m3_detail::mma_m16n8k16_bf16(
                    o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                    pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
            }
        }

        if (it + 1 < tile_cnt) {
            __syncthreads();
        }
        cur_stage ^= 1;
    }

    // 4. Coalesced epilogue via aliased `sh.ep[4][16][128]` (ZERO extra SMEM!)
    __syncthreads();
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        sh.ep[wp][g][dt * 8 + t4 * 2 + 0]     = o[dt][0];
        sh.ep[wp][g][dt * 8 + t4 * 2 + 1]     = o[dt][1];
        sh.ep[wp][g + 8][dt * 8 + t4 * 2 + 0] = o[dt][2];
        sh.ep[wp][g + 8][dt * 8 + t4 * 2 + 1] = o[dt][3];
    }
    __syncwarp();

    for (int r = 0; r < 16; ++r) {
        const int src_lane = (r & 7) * 4;
        const float m_r = __shfl_sync(0xffffffffu, (r < 8) ? m_lo : m_hi, src_lane);
        const float l_r = __shfl_sync(0xffffffffu, (r < 8) ? l_lo : l_hi, src_lane);
        const int q_idx = q_base + wp * 16 + r;
        if (q_idx >= total_q) continue;

        const int qt = q_idx / gqa;
        const int lq = q_idx - qt * gqa;
        const int hq = hkv * gqa + lq;

        if constexpr (S_SPLITS == 1) {
            const float inv_l = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
            float4 ov = *reinterpret_cast<const float4*>(&sh.ep[wp][r][lane * 4]);
            ov.x *= inv_l; ov.y *= inv_l; ov.z *= inv_l; ov.w *= inv_l;
            if (Gate_src != nullptr) {
                const uint2 graw = __ldg(reinterpret_cast<const uint2*>(
                    Gate_src + static_cast<size_t>(qt) * gate_row_stride + gate_col_offset + static_cast<size_t>(hq) * D + lane * 4));
                const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
                const float2 g0 = __bfloat1622float2(gb[0]);
                const float2 g1 = __bfloat1622float2(gb[1]);
                ov.x *= 1.0f / (1.0f + __expf(-g0.x));
                ov.y *= 1.0f / (1.0f + __expf(-g0.y));
                ov.z *= 1.0f / (1.0f + __expf(-g1.x));
                ov.w *= 1.0f / (1.0f + __expf(-g1.y));
            }
            uint2 out_raw;
            auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
            ob[0] = __floats2bfloat162_rn(ov.x, ov.y);
            ob[1] = __floats2bfloat162_rn(ov.z, ov.w);
            *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qt) * Hq + hq) * D + lane * 4) = out_raw;
        } else {
            const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + split;
            if (lane == 0) {
                pm[sp_idx] = (l_r > 0.0f) ? (m_r * kLn2) : -1e30f;
                pl[sp_idx] = l_r;
            }
            if (l_r > 0.0f) {
                *reinterpret_cast<float4*>(po + sp_idx * D + lane * 4) =
                    *reinterpret_cast<const float4*>(&sh.ep[wp][r][lane * 4]);
            }
        }
    }
    swa_t16_m3_detail::pdl_trigger();
}

// ============================================================================
// 4. Deterministic Ascending-Order Split-KV Reduce + Fused `* sigmoid(Gate)` + PDL
//    `grid = dim3((Hq + 3) / 4, T)`, `block = 128` (128 CTAs @ T=16, Hq=32!)
// ============================================================================
template <int S_SPLITS>
static __global__ __launch_bounds__(128, 6)
void dense_swa_t16_m3_reduce_gate_kernel(
    const float*         __restrict__ part_m,   // [T, Hq, S_SPLITS] (nullptr -> internal L2 scratch)
    const float*         __restrict__ part_l,   // [T, Hq, S_SPLITS]
    const float*         __restrict__ part_o,   // [T, Hq, S_SPLITS, 128]
    const __nv_bfloat16* __restrict__ Gate_src, // optional [T, gate_row_stride]
    __nv_bfloat16*       __restrict__ Out,      // [T, Hq, 128]
    int T, int Hq, int gate_row_stride, int gate_col_offset
) {
    constexpr int D = kSwaT16M3HeadDim;
    const int wp   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hq   = static_cast<int>(blockIdx.x) * 4 + wp;
    const int t    = static_cast<int>(blockIdx.y);
    if (hq >= Hq || t >= T) return;

    // Pre-PDL: prefetch & compute sigmoid(Gate) while split kernel finishes epilogue!
    float g0x = 1.0f, g0y = 1.0f, g1x = 1.0f, g1y = 1.0f;
    if (Gate_src != nullptr) {
        const uint2 graw = __ldg(reinterpret_cast<const uint2*>(
            Gate_src + static_cast<size_t>(t) * gate_row_stride + gate_col_offset + static_cast<size_t>(hq) * D + lane * 4));
        const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const float2 g0 = __bfloat1622float2(gb[0]);
        const float2 g1 = __bfloat1622float2(gb[1]);
        g0x = 1.0f / (1.0f + __expf(-g0.x));
        g0y = 1.0f / (1.0f + __expf(-g0.y));
        g1x = 1.0f / (1.0f + __expf(-g1.x));
        g1y = 1.0f / (1.0f + __expf(-g1.y));
    }

    const float* pm = (part_m != nullptr) ? part_m : swa_t16_m3_detail::g_swa_t16_m3_part_m;
    const float* pl = (part_l != nullptr) ? part_l : swa_t16_m3_detail::g_swa_t16_m3_part_l;
    const float* po = (part_o != nullptr) ? part_o : swa_t16_m3_detail::g_swa_t16_m3_part_o;

    swa_t16_m3_detail::pdl_wait();

    const size_t base_ml = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS;
    const size_t base_o  = base_ml * D + lane * 4;

    float m_tot = -1e30f;
    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    #pragma unroll
    for (int s = 0; s < S_SPLITS; ++s) {
        const float ls = pl[base_ml + s];
        if (ls <= 0.0f) continue;
        const float ms = pm[base_ml + s];
        const float4 ov = *reinterpret_cast<const float4*>(po + base_o + static_cast<size_t>(s) * D);
        const float m_new = fmaxf(m_tot, ms);
        const float alpha = (l_tot > 0.0f) ? __expf(m_tot - m_new) : 0.0f;
        const float beta  = __expf(ms - m_new);
        o0 = fmaf(beta, ov.x, o0 * alpha);
        o1 = fmaf(beta, ov.y, o1 * alpha);
        o2 = fmaf(beta, ov.z, o2 * alpha);
        o3 = fmaf(beta, ov.w, o3 * alpha);
        l_tot = l_tot * alpha + ls * beta;
        m_tot = m_new;
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    o0 *= inv_l * g0x;
    o1 *= inv_l * g0y;
    o2 *= inv_l * g1x;
    o3 *= inv_l * g1y;

    uint2 out_raw;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    ob[0] = __floats2bfloat162_rn(o0, o1);
    ob[1] = __floats2bfloat162_rn(o2, o3);
    *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(t) * Hq + hq) * D + lane * 4) = out_raw;
    swa_t16_m3_detail::pdl_trigger();
}

// ============================================================================
// 5. Public Launchers (`launch_dense_swa_t16_m3_attn` & `launch_dense_swa_t16_m3`)
//    - Drop-in replacement for `dense_swa_small_t_tc_kernel` (`T=2..16`)!
//    - Supports BOTH `ring_cap == swa_window` (default `ring_cap = 0`) AND `ring_cap == swa_window + B`.
//    - Safe with `part_m == nullptr` OR `part_max_splits < 16` (auto-routes to internal L2 scratch!).
// ============================================================================
inline bool dense_swa_t16_m3_can_run(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* K_ring,
    const __nv_bfloat16* V_ring,
    const __nv_bfloat16* K_chunk,
    const __nv_bfloat16* V_chunk,
    const __nv_bfloat16* Out,
    int T, int Hq, int Hkv, int swa_window
) noexcept {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || swa_window <= 0) return false;
    if ((Hq % Hkv) != 0) return false;
    return ((reinterpret_cast<uintptr_t>(Q)       & 15u) == 0u) &&
           ((reinterpret_cast<uintptr_t>(K_ring)  & 15u) == 0u) &&
           ((reinterpret_cast<uintptr_t>(V_ring)  & 15u) == 0u) &&
           ((reinterpret_cast<uintptr_t>(K_chunk) & 15u) == 0u) &&
           ((reinterpret_cast<uintptr_t>(V_chunk) & 15u) == 0u) &&
           ((reinterpret_cast<uintptr_t>(Out)     &  7u) == 0u);
}

inline void launch_dense_swa_t16_m3_attn(
    const __nv_bfloat16* Q,        // [T, Hq, 128]
    const __nv_bfloat16* K_ring,   // [Hkv, rcap, 128]
    const __nv_bfloat16* V_ring,   // [Hkv, rcap, 128]
    const __nv_bfloat16* K_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* V_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* Gate_src, // optional [T, gate_row_stride]
    __nv_bfloat16*       Out,      // [T, Hq, 128]
    const int32_t*       pos_ids,  // [T]
    int T, int Hq, int Hkv, int swa_window,
    int gate_row_stride, int gate_col_offset, float scale,
    cudaStream_t stream = nullptr,
    int ring_cap = 0,
    float* part_m = nullptr,
    float* part_l = nullptr,
    float* part_o = nullptr,
    int part_max_splits = 0
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || swa_window <= 0) return;
    constexpr float kLog2E = 1.44269504088896340736f;
    const float scale_log2e = scale * kLog2E;
    const int rcap    = (ring_cap > 0) ? ring_cap : swa_window;
    const int gqa     = Hq / Hkv;
    const int q_tiles = (T * gqa + 63) / 64;
    const bool use_pdl = swa_t16_m3_detail::pdl_enabled();

    const bool has_ext_16 = (part_m != nullptr && part_l != nullptr && part_o != nullptr && part_max_splits >= 16);
    const bool has_int_16 = (T <= kSwaT16M3MaxT && Hq <= kSwaT16M3MaxHq);
    const bool has_ext_8  = (part_m != nullptr && part_l != nullptr && part_o != nullptr && part_max_splits >= 8);

    if (swa_window <= 128) {
        // Short window (`muse_mini` W=16, W=64, W=128): single-launch S=1, ZERO scratch traffic!
        swa_t16_m3_detail::launch_pdl(
            use_pdl, dim3(q_tiles, 1, Hkv), dim3(128), 0, stream,
            dense_swa_t16_m3_split_kernel<1, false>,
            Q, K_ring, V_ring, K_chunk, V_chunk, Gate_src, Out,
            static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr), pos_ids,
            T, Hq, Hkv, swa_window, rcap, gate_row_stride, gate_col_offset, scale_log2e,
            static_cast<const int32_t*>(nullptr), static_cast<const uint32_t*>(nullptr));
        return;
    }

    if (has_ext_16 || has_int_16) {
        float* pm = has_ext_16 ? part_m : nullptr;
        float* pl = has_ext_16 ? part_l : nullptr;
        float* po = has_ext_16 ? part_o : nullptr;
        swa_t16_m3_detail::launch_pdl(
            use_pdl, dim3(q_tiles, 16, Hkv), dim3(128), 0, stream,
            dense_swa_t16_m3_split_kernel<16, false>,
            Q, K_ring, V_ring, K_chunk, V_chunk,
            static_cast<const __nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr),
            pm, pl, po, pos_ids,
            T, Hq, Hkv, swa_window, rcap, gate_row_stride, gate_col_offset, scale_log2e,
            static_cast<const int32_t*>(nullptr), static_cast<const uint32_t*>(nullptr));
        swa_t16_m3_detail::launch_pdl(
            use_pdl, dim3((Hq + 3) / 4, T), dim3(128), 0, stream,
            dense_swa_t16_m3_reduce_gate_kernel<16>,
            pm, pl, po, Gate_src, Out, T, Hq, gate_row_stride, gate_col_offset);
        return;
    }

    if (has_ext_8) {
        swa_t16_m3_detail::launch_pdl(
            use_pdl, dim3(q_tiles, 8, Hkv), dim3(128), 0, stream,
            dense_swa_t16_m3_split_kernel<8, false>,
            Q, K_ring, V_ring, K_chunk, V_chunk,
            static_cast<const __nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr),
            part_m, part_l, part_o, pos_ids,
            T, Hq, Hkv, swa_window, rcap, gate_row_stride, gate_col_offset, scale_log2e,
            static_cast<const int32_t*>(nullptr), static_cast<const uint32_t*>(nullptr));
        swa_t16_m3_detail::launch_pdl(
            use_pdl, dim3((Hq + 3) / 4, T), dim3(128), 0, stream,
            dense_swa_t16_m3_reduce_gate_kernel<8>,
            part_m, part_l, part_o, Gate_src, Out, T, Hq, gate_row_stride, gate_col_offset);
        return;
    }

    // Fallback for arbitrary large T/Hq without external scratch: S=1 single-launch
    swa_t16_m3_detail::launch_pdl(
        use_pdl, dim3(q_tiles, 1, Hkv), dim3(128), 0, stream,
        dense_swa_t16_m3_split_kernel<1, false>,
        Q, K_ring, V_ring, K_chunk, V_chunk, Gate_src, Out,
        static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr), pos_ids,
        T, Hq, Hkv, swa_window, rcap, gate_row_stride, gate_col_offset, scale_log2e,
        static_cast<const int32_t*>(nullptr), static_cast<const uint32_t*>(nullptr));
}

// End-to-end M3 T=2..16 Target SWA launcher (shared-RoPE prep + KV-shared Split-KV TC + ring commit)
inline void launch_dense_swa_t16_m3(
    const __nv_bfloat16* QKV_G,
    __nv_bfloat16*       Q_scratch,
    __nv_bfloat16*       K_chunk_scratch,
    __nv_bfloat16*       V_chunk_scratch,
    __nv_bfloat16*       K_ring,
    __nv_bfloat16*       V_ring,
    __nv_bfloat16*       Attn_out,
    const int32_t*       pos_ids,
    int T, int Hq, int Hkv, int swa_window,
    bool has_gate, float rope_theta, float qk_scale_factor, float eps,
    cudaStream_t stream = nullptr,
    const float* q_gamma = nullptr,
    const float* k_gamma = nullptr,
    int ring_cap = 0,
    float* part_m = nullptr,
    float* part_l = nullptr,
    float* part_o = nullptr,
    int part_max_splits = 0
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || swa_window <= 0) return;
    constexpr int D = kSwaT16M3HeadDim;
    const int C_q        = Hq * D;
    const int C_kv       = Hkv * D;
    const int row_stride = has_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
    const int gate_off   = C_q + 2 * C_kv;
    const __nv_bfloat16* gate_ptr = has_gate ? QKV_G : nullptr;
    const float scale    = qk_scale_factor / sqrtf(static_cast<float>(D));

    launch_dense_swa_t16_prep_m3(
        QKV_G, Q_scratch, K_chunk_scratch, V_chunk_scratch, pos_ids,
        q_gamma, k_gamma, T, Hq, Hkv, row_stride, rope_theta, eps, stream);
    launch_dense_swa_t16_m3_attn(
        Q_scratch, K_ring, V_ring, K_chunk_scratch, V_chunk_scratch,
        gate_ptr, Attn_out, pos_ids, T, Hq, Hkv, swa_window,
        row_stride, gate_off, scale, stream, ring_cap,
        part_m, part_l, part_o, part_max_splits);
    launch_dense_swa_ring_commit_m3(
        K_chunk_scratch, V_chunk_scratch, K_ring, V_ring, pos_ids,
        T, Hkv, swa_window, stream, ring_cap);
}

// ============================================================================
// 6. Wave M4-2b (`OPTC_MUSE_ROPE_CACHE=1`): Per-Chunk Cached NeoX RoPE (`D=128`)
//    - Precomputes `[T, 64]` `float2(cos, sin)` ONCE per chunk in FP64 -> FP32 (< 2 us @ T=1024!).
//    - `dense_attn_prep_swa_vec_cached_kernel` reads cached `float2(cos, sin)` directly via coalesced
//      128-bit `float4` `__ldg` loads across all 39 SWA layers (ZERO `exp/log/sincos` per layer!).
//    - Supports BOTH `direct_ring == 0` (linear chunk) and `direct_ring != 0` with `ring_cap` (`W+B`).
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void dense_precompute_rope_chunk_kernel(
    const int32_t* __restrict__ pos_ids,      // [T]
    float2*        __restrict__ rope_cos_sin, // [T, 64] (x=cos, y=sin)
    int T, float rope_theta
) {
    const int local_t = static_cast<int>(threadIdx.x) >> 6; // 0..3
    const int pair_i  = static_cast<int>(threadIdx.x) & 63; // 0..63
    const int t       = static_cast<int>(blockIdx.x) * 4 + local_t;
    if (t >= T) return;

    const int pos = __ldg(pos_ids + t);
    float c, s;
    swa_t16_m3_detail::rope_neox_pair_fp64(pos, pair_i, rope_theta, c, s);
    rope_cos_sin[static_cast<size_t>(t) * 64 + pair_i] = make_float2(c, s);
}

inline void launch_dense_precompute_rope_chunk(
    const int32_t* pos_ids,
    float2*        rope_cos_sin,
    int T, float rope_theta,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || !pos_ids || !rope_cos_sin) return;
    const int grid_x = (T + 3) / 4;
    dense_precompute_rope_chunk_kernel<<<dim3(grid_x), dim3(256), 0, stream>>>(
        pos_ids, rope_cos_sin, T, rope_theta);
}

template <bool DIRECT_RING>
static __global__ __launch_bounds__(128, 8)
void dense_attn_prep_swa_vec_cached_kernel(
    const __nv_bfloat16* __restrict__ QKV_G,        // [T, row_stride]
    __nv_bfloat16*       __restrict__ Q_out,        // [T, Hq, 128]
    __nv_bfloat16*       __restrict__ K_dst,        // [Hkv, rcap, 128] if DIRECT_RING else [T, Hkv, 128]
    __nv_bfloat16*       __restrict__ V_dst,        // [Hkv, rcap, 128] if DIRECT_RING else [T, Hkv, 128]
    const int32_t*       __restrict__ pos_ids,      // [T] (used only when DIRECT_RING)
    const float2*        __restrict__ rope_cos_sin, // [T, 64] float2(cos, sin)
    const float*         __restrict__ q_gamma,      // optional [128] FP32
    const float*         __restrict__ k_gamma,      // optional [128] FP32
    int T, int Hq, int Hkv, int row_stride, int rcap, float eps
) {
    constexpr int D = kSwaT16M3HeadDim;
    const int warp = static_cast<int>(threadIdx.x) >> 5; // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31; // 0..31 (4 dims/lane)
    const int h    = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t    = static_cast<int>(blockIdx.y);
    if (t >= T || h >= Hq + Hkv) return;

    const bool is_q  = (h < Hq);
    const int  h_idx = is_q ? h : (h - Hq);
    const int  C_q   = Hq * D;
    const int  C_kv  = Hkv * D;
    const int  d0    = lane * 4;
    const size_t row_off = static_cast<size_t>(t) * row_stride;

    const __nv_bfloat16* src = is_q
        ? (QKV_G + row_off + static_cast<size_t>(h_idx) * D + d0)
        : (QKV_G + row_off + C_q + static_cast<size_t>(h_idx) * D + d0);

    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);

    float v[4] = {f0.x, f0.y, f1.x, f1.y};
    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);

    const float* gam = is_q ? q_gamma : k_gamma;
    if (gam != nullptr) {
        const float4 g4 = __ldg(reinterpret_cast<const float4*>(gam + d0));
        v[0] *= inv_rms * g4.x;
        v[1] *= inv_rms * g4.y;
        v[2] *= inv_rms * g4.z;
        v[3] *= inv_rms * g4.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= inv_rms;
    }

    // Read precomputed FP64->FP32 cos/sin[pair_base..pair_base+3] via two 128-bit L1-hot loads!
    const bool is_lo     = (lane < 16);
    const int  pair_base = (lane & 15) * 4;
    const float2* rrow   = rope_cos_sin + static_cast<size_t>(t) * 64 + pair_base;
    const float4 cs01    = __ldg(reinterpret_cast<const float4*>(rrow));
    const float4 cs23    = __ldg(reinterpret_cast<const float4*>(rrow + 2));
    const float rc[4]    = {cs01.x, cs01.z, cs23.x, cs23.z};
    const float rs[4]    = {cs01.y, cs01.w, cs23.y, cs23.w};

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float partner = __shfl_xor_sync(0xffffffffu, v[k], 16);
        const float x0 = is_lo ? v[k]    : partner;
        const float x1 = is_lo ? partner : v[k];
        v[k] = is_lo ? fmaf(x0, rc[k], -x1 * rs[k]) : fmaf(x1, rc[k], x0 * rs[k]);
    }

    uint2 out_raw;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    ob[0] = __floats2bfloat162_rn(v[0], v[1]);
    ob[1] = __floats2bfloat162_rn(v[2], v[3]);

    if (is_q) {
        *reinterpret_cast<uint2*>(Q_out + (static_cast<size_t>(t) * Hq + h_idx) * D + d0) = out_raw;
    } else {
        const uint2 v_raw = *reinterpret_cast<const uint2*>(
            QKV_G + row_off + C_q + C_kv + static_cast<size_t>(h_idx) * D + d0);
        if constexpr (DIRECT_RING) {
            const int pos  = __ldg(pos_ids + t);
            const int slot = swa_t16_m3_detail::ring_slot_mod(pos, rcap);
            const size_t dst_off = (static_cast<size_t>(h_idx) * rcap + slot) * D + d0;
            *reinterpret_cast<uint2*>(K_dst + dst_off) = out_raw;
            *reinterpret_cast<uint2*>(V_dst + dst_off) = v_raw;
        } else {
            const size_t dst_off = (static_cast<size_t>(t) * Hkv + h_idx) * D + d0;
            *reinterpret_cast<uint2*>(K_dst + dst_off) = out_raw;
            *reinterpret_cast<uint2*>(V_dst + dst_off) = v_raw;
        }
    }
}

inline void launch_dense_attn_prep_swa_vec_cached(
    const __nv_bfloat16* QKV_G,
    __nv_bfloat16*       Q_out,
    __nv_bfloat16*       K_dst,
    __nv_bfloat16*       V_dst,
    const int32_t*       pos_ids,
    const float2*        rope_cos_sin,
    const float*         q_gamma,
    const float*         k_gamma,
    int T, int Hq, int Hkv, int row_stride,
    int swa_window, int direct_ring, float eps,
    cudaStream_t stream = nullptr,
    int ring_cap = 0
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || !rope_cos_sin) return;
    const int rcap   = (ring_cap > 0) ? ring_cap : swa_window;
    const int h_blks = (Hq + Hkv + 3) / 4;
    if (direct_ring) {
        dense_attn_prep_swa_vec_cached_kernel<true><<<dim3(h_blks, T), dim3(128), 0, stream>>>(
            QKV_G, Q_out, K_dst, V_dst, pos_ids, rope_cos_sin, q_gamma, k_gamma,
            T, Hq, Hkv, row_stride, rcap, eps);
    } else {
        dense_attn_prep_swa_vec_cached_kernel<false><<<dim3(h_blks, T), dim3(128), 0, stream>>>(
            QKV_G, Q_out, K_dst, V_dst, pos_ids, rope_cos_sin, q_gamma, k_gamma,
            T, Hq, Hkv, row_stride, rcap, eps);
    }
}

// ============================================================================
// 7. Wave M4-2a (`OPTC_MUSE_SWA_SUFFIX_M4=1`): Split-KV SWA Suffix Prefill TC Kernel (`T=17..128`)
//    - Eliminates CTA starvation on warm multi-turn suffix prefills (e.g. `T=46`: 24 -> 288 CTAs!).
//    - `BM = 64` (4 warps x 16 Q-rows), `BKV = 32`, 2-stage `cp.async.cg.L2::256B`, `48.0 KiB` static SMEM
//      (2 CTAs/SM -> 340 CTA slots/wave on RTX 5090, 0B spills/stack/lmem).
//    - Dynamic device-side `eff_sp` (zero host sync, 100% CUDA-Graph safe): shrinks automatically at
//      short `pos < 512`, saturates 170+ SMs at `pos >= 512`, and handles `swa_window <= 128` (`muse_mini`
//      `4Q/2KV W=16`) in 1 single fused-gate launch with ZERO scratch!
//    - Pure-ring fast-path + interior `all_unmasked` fast-path + direct log2 `ex2.approx` softmax +
//      Blackwell PDL ascending-order reduce+gate (`10x` CUDA Graph `diff_bits == 0`).
// ============================================================================
template <int S_SPLITS>
static __global__ __launch_bounds__(128, 2)
void dense_swa_suffix_m4_kernel(
    const __nv_bfloat16* __restrict__ Q,        // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ K_ring,   // [Hkv, rcap, 128]
    const __nv_bfloat16* __restrict__ V_ring,   // [Hkv, rcap, 128]
    const __nv_bfloat16* __restrict__ K_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* __restrict__ V_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* __restrict__ Gate_src, // optional [T, gate_row_stride] (used when S_SPLITS == 1)
    __nv_bfloat16*       __restrict__ Out,      // [T, Hq, 128] (used when S_SPLITS == 1)
    float*               __restrict__ part_m,   // [T, Hq, S_SPLITS] (log2!; nullptr -> internal L2 scratch)
    float*               __restrict__ part_l,   // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,   // [T, Hq, S_SPLITS, 128]
    const int32_t*       __restrict__ pos_ids,  // [T]
    int T, int Hq, int Hkv, int swa_window, int rcap,
    int gate_row_stride, int gate_col_offset, float scale_log2e
) {
    constexpr int D      = kSwaT16M3HeadDim;
    constexpr int kWarps = 4;
    constexpr int BKV    = 32;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int q_base  = static_cast<int>(blockIdx.x) * 64;
    const int split   = (S_SPLITS > 1) ? static_cast<int>(blockIdx.y) : 0;
    const int hkv     = static_cast<int>(blockIdx.z);
    if (q_base >= total_q || hkv >= Hkv) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wp   = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int t4   = lane & 3;                      // 0..3

    __shared__ alignas(16) __nv_bfloat16 sh_q[kWarps][16][D]; // 16,384 B
    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 k[2][BKV][D]; // 16,384 B
            alignas(16) __nv_bfloat16 v[2][BKV][D]; // 16,384 B
        } kv;
        alignas(16) float ep[kWarps][16][D];        // 32,768 B (aliased!)
    } sh;

    float* pm = (part_m != nullptr) ? part_m : swa_t16_m3_detail::g_swa_t16_m3_part_m;
    float* pl = (part_l != nullptr) ? part_l : swa_t16_m3_detail::g_swa_t16_m3_part_l;
    float* po = (part_o != nullptr) ? part_o : swa_t16_m3_detail::g_swa_t16_m3_part_o;

    const int max_kv_span = min(swa_window, __ldg(pos_ids + T - 1) + 1);
    const int eff_sp      = swa_t16_m3_detail::swa_suffix_eff_splits(max_kv_span, S_SPLITS);
    if constexpr (S_SPLITS > 1) {
        if (split >= eff_sp) {
            swa_t16_m3_detail::pdl_trigger();
            return;
        }
    }

    const int chunk_start_pos = __ldg(pos_ids);
    const int q_last          = min(total_q - 1, q_base + 63);
    const int t_first         = q_base / gqa;
    const int t_last          = q_last / gqa;
    const int kv_beg_cta      = max(0, __ldg(pos_ids + t_first) - (swa_window - 1));
    const int kv_end_cta      = __ldg(pos_ids + t_last) + 1;
    const int total_kv_cta    = max(0, kv_end_cta - kv_beg_cta);
    const int total_tiles     = (total_kv_cta + BKV - 1) / BKV;

    int tile_beg = 0;
    int tile_cnt = total_tiles;
    if constexpr (S_SPLITS > 1) {
        const int base_t = total_tiles / eff_sp;
        const int rem_t  = total_tiles - base_t * eff_sp;
        tile_beg = split * base_t + min(split, rem_t);
        tile_cnt = base_t + ((split < rem_t) ? 1 : 0);
    }

    if (tile_cnt <= 0) {
        if constexpr (S_SPLITS > 1) {
            if (lane < 16) {
                const int q_idx = q_base + wp * 16 + lane;
                if (q_idx < total_q) {
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + split;
                    pm[sp_idx] = -1e30f;
                    pl[sp_idx] = 0.0f;
                }
            }
            swa_t16_m3_detail::pdl_trigger();
        } else {
            for (int r = 0; r < 16; ++r) {
                const int q_idx = q_base + wp * 16 + r;
                if (q_idx < total_q) {
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qt) * Hq + hq) * D + lane * 4) = make_uint2(0u, 0u);
                }
            }
            swa_t16_m3_detail::pdl_trigger();
        }
        return;
    }

    const int ld_c8 = tid & 15; // 0..15 (16B chunk)
    const int ld_r0 = tid >> 4; // 0..7
    const __nv_bfloat16* k_ring_head = K_ring + static_cast<size_t>(hkv) * rcap * D + ld_c8 * 8;
    const __nv_bfloat16* v_ring_head = V_ring + static_cast<size_t>(hkv) * rcap * D + ld_c8 * 8;

    auto issue_kv_tile = [&](int stage, int tile_kv0, int slot_base) {
        const int tile_n = min(BKV, kv_end_cta - tile_kv0);
        const bool pure_ring = (tile_n == BKV) && (tile_kv0 + BKV <= chunk_start_pos);
        if (pure_ring && (slot_base + BKV <= rcap)) {
            // Hot path (~92% of W=2048 tiles): pure contiguous ring slice, zero wrap/branch!
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int tk    = p * 8 + ld_r0;
                const size_t off = static_cast<size_t>(slot_base + tk) * D;
                const int swz_c = swa_t16_m3_detail::swz128_chunk(tk, ld_c8);
                swa_t16_m3_detail::cp_async_cg_16_pred(&sh.kv.k[stage][tk][swz_c], k_ring_head + off, 16);
                swa_t16_m3_detail::cp_async_cg_16_pred(&sh.kv.v[stage][tk][swz_c], v_ring_head + off, 16);
            }
        } else if (pure_ring && (rcap >= BKV)) {
            // Pure ring tile crossing ring_cap boundary: single subtraction wrap
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int tk = p * 8 + ld_r0;
                int slot = slot_base + tk;
                if (slot >= rcap) slot -= rcap;
                const size_t off = static_cast<size_t>(slot) * D;
                const int swz_c = swa_t16_m3_detail::swz128_chunk(tk, ld_c8);
                swa_t16_m3_detail::cp_async_cg_16_pred(&sh.kv.k[stage][tk][swz_c], k_ring_head + off, 16);
                swa_t16_m3_detail::cp_async_cg_16_pred(&sh.kv.v[stage][tk][swz_c], v_ring_head + off, 16);
            }
        } else {
            // Boundary tile (ring+chunk mix, tail tile, or small muse_mini rcap < BKV)
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int tk = p * 8 + ld_r0;
                const bool valid = (tk < tile_n);
                const __nv_bfloat16* k_src = K_ring;
                const __nv_bfloat16* v_src = V_ring;
                if (valid) {
                    const int kv_pos = tile_kv0 + tk;
                    if (kv_pos < chunk_start_pos) {
                        int slot = slot_base + tk;
                        if (rcap >= BKV) {
                            if (slot >= rcap) slot -= rcap;
                        } else {
                            slot %= rcap;
                        }
                        const size_t off = static_cast<size_t>(slot) * D;
                        k_src = k_ring_head + off;
                        v_src = v_ring_head + off;
                    } else {
                        const int c_idx = kv_pos - chunk_start_pos;
                        const size_t off = (static_cast<size_t>(c_idx) * Hkv + hkv) * D + ld_c8 * 8;
                        k_src = K_chunk + off;
                        v_src = V_chunk + off;
                    }
                }
                const int swz_c = swa_t16_m3_detail::swz128_chunk(tk, ld_c8);
                swa_t16_m3_detail::cp_async_cg_16_pred(&sh.kv.k[stage][tk][swz_c], k_src, valid ? 16 : 0);
                swa_t16_m3_detail::cp_async_cg_16_pred(&sh.kv.v[stage][tk][swz_c], v_src, valid ? 16 : 0);
            }
        }
        swa_t16_m3_detail::cp_async_commit();
    };

    // 1. Issue tile 0 cp.async FIRST to overlap HBM/L2 latency with Q staging!
    int cur_tile_kv0 = kv_beg_cta + tile_beg * BKV;
    int cur_slot     = swa_t16_m3_detail::ring_slot_mod(cur_tile_kv0, rcap);
    issue_kv_tile(0, cur_tile_kv0, cur_slot);

    // 2. Stage each warp's 16 Q-rows into XOR-swizzled `sh_q[wp][16][128]`
    {
        const int c8   = lane & 15;
        const int r_hi = lane >> 4;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r     = p * 2 + r_hi;
            const int q_idx = q_base + wp * 16 + r;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (q_idx < total_q) {
                const int qt = q_idx / gqa;
                const int hq = hkv * gqa + (q_idx - qt * gqa);
                qv = __ldg(reinterpret_cast<const uint4*>(
                    Q + (static_cast<size_t>(qt) * Hq + hq) * D + c8 * 8));
            }
            *reinterpret_cast<uint4*>(&sh_q[wp][r][swa_t16_m3_detail::swz128_chunk(r, c8)]) = qv;
        }
    }

    // Per-warp unmasked fast-path bounds + per-lane causal & SWA window bounds
    const int q_warp_beg      = q_base + wp * 16;
    const bool warp_full      = (q_warp_beg + 15 < total_q);
    const int q_pos_min_warp  = warp_full ? __ldg(pos_ids + (q_warp_beg / gqa)) : -1;
    const int q_pos_max_warp  = warp_full ? __ldg(pos_ids + ((q_warp_beg + 15) / gqa)) : -1;
    const int kv_beg_max_warp = warp_full ? max(0, q_pos_max_warp - (swa_window - 1)) : 0x3fffffff;

    const int q_idx_lo  = q_warp_beg + g;
    const int q_idx_hi  = q_idx_lo + 8;
    const int q_pos_lo  = (q_idx_lo < total_q) ? __ldg(pos_ids + (q_idx_lo / gqa)) : -1;
    const int q_pos_hi  = (q_idx_hi < total_q) ? __ldg(pos_ids + (q_idx_hi / gqa)) : -1;
    const int kv_beg_lo = (q_pos_lo >= 0) ? max(0, q_pos_lo - (swa_window - 1)) : 0x3fffffff;
    const int kv_beg_hi = (q_pos_hi >= 0) ? max(0, q_pos_hi - (swa_window - 1)) : 0x3fffffff;

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int rq   = lane & 15;
    const int cq_h = lane >> 4;
    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;
    const int rv   = lane & 15;

    // 3. Main 2-stage pipelined BKV=32 KV tile loop
    int cur_stage = 0;
    for (int it = 0; it < tile_cnt; ++it) {
        const int tile_kv0 = cur_tile_kv0;
        const int tile_n   = min(BKV, kv_end_cta - tile_kv0);

        if (it + 1 < tile_cnt) {
            const int nxt_stage = cur_stage ^ 1;
            const int nxt_kv0   = tile_kv0 + BKV;
            int nxt_slot        = cur_slot + BKV;
            if (rcap >= BKV) {
                if (nxt_slot >= rcap) nxt_slot -= rcap;
            } else {
                nxt_slot %= rcap;
            }
            issue_kv_tile(nxt_stage, nxt_kv0, nxt_slot);
            cur_tile_kv0 = nxt_kv0;
            cur_slot     = nxt_slot;
            swa_t16_m3_detail::cp_async_wait<1>();
        } else {
            swa_t16_m3_detail::cp_async_wait<0>();
        }
        __syncthreads();

        // S[16, 32] = Q[16, 128] @ K[32, 128]^T
        float s[4][4] = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh_q[wp][rq][swa_t16_m3_detail::swz128_chunk(rq, kd * 2 + cq_h)]));
            swa_t16_m3_detail::ldmatrix_x4_bf16(a0, a1, a2, a3, aq);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                const int r_k = nt * 8 + rk;
                const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.k[cur_stage][r_k][swa_t16_m3_detail::swz128_chunk(r_k, kd * 2 + ck_h)]));
                swa_t16_m3_detail::ldmatrix_x2_bf16(b0, b1, ak);
                swa_t16_m3_detail::mma_m16n8k16_bf16(
                    s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        // Exact causal + SWA window masking (with unmasked interior fast-path!)
        float mt_lo = -1e30f;
        float mt_hi = -1e30f;
        const bool all_unmasked = (tile_n == BKV) && warp_full &&
                                  (tile_kv0 >= kv_beg_max_warp) &&
                                  (tile_kv0 + BKV - 1 <= q_pos_min_warp);
        if (all_unmasked) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] *= scale_log2e;
                s[nt][1] *= scale_log2e;
                s[nt][2] *= scale_log2e;
                s[nt][3] *= scale_log2e;
                mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tk0 = nt * 8 + t4 * 2;
                const int tk1 = tk0 + 1;
                const int p0  = tile_kv0 + tk0;
                const int p1  = tile_kv0 + tk1;
                const bool v0_lo = (tk0 < tile_n) && (p0 >= kv_beg_lo) && (p0 <= q_pos_lo);
                const bool v1_lo = (tk1 < tile_n) && (p1 >= kv_beg_lo) && (p1 <= q_pos_lo);
                const bool v0_hi = (tk0 < tile_n) && (p0 >= kv_beg_hi) && (p0 <= q_pos_hi);
                const bool v1_hi = (tk1 < tile_n) && (p1 >= kv_beg_hi) && (p1 <= q_pos_hi);
                s[nt][0] = v0_lo ? (s[nt][0] * scale_log2e) : -1e30f;
                s[nt][1] = v1_lo ? (s[nt][1] * scale_log2e) : -1e30f;
                s[nt][2] = v0_hi ? (s[nt][2] * scale_log2e) : -1e30f;
                s[nt][3] = v1_hi ? (s[nt][3] * scale_log2e) : -1e30f;
                mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
            }
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

        const bool any_lo = (mt_lo > -1e29f);
        const bool any_hi = (mt_hi > -1e29f);
        const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
        const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
        const float al_lo = any_lo ? ((l_lo > 0.0f) ? swa_t16_m3_detail::ex2_approx_f32(m_lo - mn_lo) : 0.0f) : 1.0f;
        const float al_hi = any_hi ? ((l_hi > 0.0f) ? swa_t16_m3_detail::ex2_approx_f32(m_hi - mn_hi) : 0.0f) : 1.0f;

        if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                o[dt][2] *= al_hi; o[dt][3] *= al_hi;
            }
        }

        float ps_lo = 0.0f, ps_hi = 0.0f;
        uint32_t pa[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int n0 = ks * 2;
            const int n1 = n0 + 1;
            const float p00 = (s[n0][0] > -1e29f) ? swa_t16_m3_detail::ex2_approx_f32(s[n0][0] - mn_lo) : 0.0f;
            const float p01 = (s[n0][1] > -1e29f) ? swa_t16_m3_detail::ex2_approx_f32(s[n0][1] - mn_lo) : 0.0f;
            const float p10 = (s[n1][0] > -1e29f) ? swa_t16_m3_detail::ex2_approx_f32(s[n1][0] - mn_lo) : 0.0f;
            const float p11 = (s[n1][1] > -1e29f) ? swa_t16_m3_detail::ex2_approx_f32(s[n1][1] - mn_lo) : 0.0f;
            ps_lo += (p00 + p01) + (p10 + p11);

            const float p02 = (s[n0][2] > -1e29f) ? swa_t16_m3_detail::ex2_approx_f32(s[n0][2] - mn_hi) : 0.0f;
            const float p03 = (s[n0][3] > -1e29f) ? swa_t16_m3_detail::ex2_approx_f32(s[n0][3] - mn_hi) : 0.0f;
            const float p12 = (s[n1][2] > -1e29f) ? swa_t16_m3_detail::ex2_approx_f32(s[n1][2] - mn_hi) : 0.0f;
            const float p13 = (s[n1][3] > -1e29f) ? swa_t16_m3_detail::ex2_approx_f32(s[n1][3] - mn_hi) : 0.0f;
            ps_hi += (p02 + p03) + (p12 + p13);

            pa[ks][0] = swa_t16_m3_detail::pack_f2_bf162_u32(p00, p01);
            pa[ks][1] = swa_t16_m3_detail::pack_f2_bf162_u32(p02, p03);
            pa[ks][2] = swa_t16_m3_detail::pack_f2_bf162_u32(p10, p11);
            pa[ks][3] = swa_t16_m3_detail::pack_f2_bf162_u32(p12, p13);
        }
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
        if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }

        // O[16, 128] += P[16, 32] @ V[32, 128]
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int r_v = ks * 16 + rv;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb0, vb1;
                const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.v[cur_stage][r_v][swa_t16_m3_detail::swz128_chunk(r_v, dt)]));
                swa_t16_m3_detail::ldmatrix_x2_trans_bf16(vb0, vb1, av);
                swa_t16_m3_detail::mma_m16n8k16_bf16(
                    o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                    pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
            }
        }

        if (it + 1 < tile_cnt) {
            __syncthreads();
        }
        cur_stage ^= 1;
    }

    // 4. Coalesced epilogue via aliased `sh.ep[4][16][128]`
    __syncthreads();
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        sh.ep[wp][g][dt * 8 + t4 * 2 + 0]     = o[dt][0];
        sh.ep[wp][g][dt * 8 + t4 * 2 + 1]     = o[dt][1];
        sh.ep[wp][g + 8][dt * 8 + t4 * 2 + 0] = o[dt][2];
        sh.ep[wp][g + 8][dt * 8 + t4 * 2 + 1] = o[dt][3];
    }
    __syncwarp();

    for (int r = 0; r < 16; ++r) {
        const int src_lane = (r & 7) * 4;
        const float m_r = __shfl_sync(0xffffffffu, (r < 8) ? m_lo : m_hi, src_lane);
        const float l_r = __shfl_sync(0xffffffffu, (r < 8) ? l_lo : l_hi, src_lane);
        const int q_idx = q_base + wp * 16 + r;
        if (q_idx >= total_q) continue;

        const int qt = q_idx / gqa;
        const int hq = hkv * gqa + (q_idx - qt * gqa);

        if constexpr (S_SPLITS == 1) {
            const float inv_l = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
            float4 ov = *reinterpret_cast<const float4*>(&sh.ep[wp][r][lane * 4]);
            ov.x *= inv_l; ov.y *= inv_l; ov.z *= inv_l; ov.w *= inv_l;
            if (Gate_src != nullptr) {
                const uint2 graw = __ldg(reinterpret_cast<const uint2*>(
                    Gate_src + static_cast<size_t>(qt) * gate_row_stride + gate_col_offset + static_cast<size_t>(hq) * D + lane * 4));
                const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
                const float2 g0 = __bfloat1622float2(gb[0]);
                const float2 g1 = __bfloat1622float2(gb[1]);
                ov.x *= 1.0f / (1.0f + __expf(-g0.x));
                ov.y *= 1.0f / (1.0f + __expf(-g0.y));
                ov.z *= 1.0f / (1.0f + __expf(-g1.x));
                ov.w *= 1.0f / (1.0f + __expf(-g1.y));
            }
            uint2 out_raw;
            auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
            ob[0] = __floats2bfloat162_rn(ov.x, ov.y);
            ob[1] = __floats2bfloat162_rn(ov.z, ov.w);
            *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qt) * Hq + hq) * D + lane * 4) = out_raw;
        } else {
            const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + split;
            if (lane == 0) {
                pm[sp_idx] = (l_r > 0.0f) ? m_r : -1e30f; // Kept in log2!
                pl[sp_idx] = l_r;
            }
            if (l_r > 0.0f) {
                *reinterpret_cast<float4*>(po + sp_idx * D + lane * 4) =
                    *reinterpret_cast<const float4*>(&sh.ep[wp][r][lane * 4]);
            }
        }
    }
    swa_t16_m3_detail::pdl_trigger();
}

template <int S_SPLITS>
static __global__ __launch_bounds__(128, 6)
void dense_swa_suffix_m4_reduce_gate_kernel(
    const float*         __restrict__ part_m,   // [T, Hq, S_SPLITS] (log2!)
    const float*         __restrict__ part_l,   // [T, Hq, S_SPLITS]
    const float*         __restrict__ part_o,   // [T, Hq, S_SPLITS, 128]
    const int32_t*       __restrict__ pos_ids,  // [T]
    const __nv_bfloat16* __restrict__ Gate_src, // optional [T, gate_row_stride]
    __nv_bfloat16*       __restrict__ Out,      // [T, Hq, 128]
    int T, int Hq, int swa_window, int gate_row_stride, int gate_col_offset
) {
    constexpr int D = kSwaT16M3HeadDim;
    const int wp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int hq   = static_cast<int>(blockIdx.x) * 4 + wp;
    const int t    = static_cast<int>(blockIdx.y);
    if (hq >= Hq || t >= T) return;

    // Pre-PDL: prefetch & compute sigmoid(Gate) while split kernel finishes epilogue!
    float g0x = 1.0f, g0y = 1.0f, g1x = 1.0f, g1y = 1.0f;
    if (Gate_src != nullptr) {
        const uint2 graw = __ldg(reinterpret_cast<const uint2*>(
            Gate_src + static_cast<size_t>(t) * gate_row_stride + gate_col_offset + static_cast<size_t>(hq) * D + lane * 4));
        const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const float2 g0 = __bfloat1622float2(gb[0]);
        const float2 g1 = __bfloat1622float2(gb[1]);
        g0x = 1.0f / (1.0f + __expf(-g0.x));
        g0y = 1.0f / (1.0f + __expf(-g0.y));
        g1x = 1.0f / (1.0f + __expf(-g1.x));
        g1y = 1.0f / (1.0f + __expf(-g1.y));
    }

    const float* pm = (part_m != nullptr) ? part_m : swa_t16_m3_detail::g_swa_t16_m3_part_m;
    const float* pl = (part_l != nullptr) ? part_l : swa_t16_m3_detail::g_swa_t16_m3_part_l;
    const float* po = (part_o != nullptr) ? part_o : swa_t16_m3_detail::g_swa_t16_m3_part_o;

    swa_t16_m3_detail::pdl_wait();

    const int max_kv_span = min(swa_window, __ldg(pos_ids + T - 1) + 1);
    const int eff_sp      = swa_t16_m3_detail::swa_suffix_eff_splits(max_kv_span, S_SPLITS);

    const size_t base_ml = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS;
    const size_t base_o  = base_ml * D + lane * 4;

    float m_tot = -1e30f;
    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int s = 0; s < eff_sp; ++s) {
        const float ls = pl[base_ml + s];
        if (ls <= 0.0f) continue;
        const float ms = pm[base_ml + s];
        const float4 ov = *reinterpret_cast<const float4*>(po + base_o + static_cast<size_t>(s) * D);
        const float m_new = fmaxf(m_tot, ms);
        const float alpha = (l_tot > 0.0f) ? swa_t16_m3_detail::ex2_approx_f32(m_tot - m_new) : 0.0f;
        const float beta  = swa_t16_m3_detail::ex2_approx_f32(ms - m_new);
        o0 = fmaf(beta, ov.x, o0 * alpha);
        o1 = fmaf(beta, ov.y, o1 * alpha);
        o2 = fmaf(beta, ov.z, o2 * alpha);
        o3 = fmaf(beta, ov.w, o3 * alpha);
        l_tot = l_tot * alpha + ls * beta;
        m_tot = m_new;
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    o0 *= inv_l * g0x;
    o1 *= inv_l * g0y;
    o2 *= inv_l * g1x;
    o3 *= inv_l * g1y;

    uint2 out_raw;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    ob[0] = __floats2bfloat162_rn(o0, o1);
    ob[1] = __floats2bfloat162_rn(o2, o3);
    *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(t) * Hq + hq) * D + lane * 4) = out_raw;
    swa_t16_m3_detail::pdl_trigger();
}

inline bool dense_swa_suffix_m4_can_run(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* K_ring,
    const __nv_bfloat16* V_ring,
    const __nv_bfloat16* K_chunk,
    const __nv_bfloat16* V_chunk,
    const __nv_bfloat16* Out,
    int T, int Hq, int Hkv, int swa_window
) noexcept {
    if (T <= 0 || T > kSwaSuffixM4MaxT || Hq <= 0 || Hkv <= 0 || swa_window <= 0) return false;
    if ((Hq % Hkv) != 0) return false;
    return ((reinterpret_cast<uintptr_t>(Q)       & 15u) == 0u) &&
           ((reinterpret_cast<uintptr_t>(K_ring)  & 15u) == 0u) &&
           ((reinterpret_cast<uintptr_t>(V_ring)  & 15u) == 0u) &&
           ((reinterpret_cast<uintptr_t>(K_chunk) & 15u) == 0u) &&
           ((reinterpret_cast<uintptr_t>(V_chunk) & 15u) == 0u) &&
           ((reinterpret_cast<uintptr_t>(Out)     &  7u) == 0u);
}

// Drop-in Split-KV SWA Suffix Attention launcher (`T = 17..128`, saturates 170+ SMs on RTX 5090!)
inline void launch_dense_swa_suffix_m4_attn(
    const __nv_bfloat16* Q,        // [T, Hq, 128]
    const __nv_bfloat16* K_ring,   // [Hkv, rcap, 128]
    const __nv_bfloat16* V_ring,   // [Hkv, rcap, 128]
    const __nv_bfloat16* K_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* V_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* Gate_src, // optional [T, gate_row_stride]
    __nv_bfloat16*       Out,      // [T, Hq, 128]
    const int32_t*       pos_ids,  // [T]
    int T, int Hq, int Hkv, int swa_window,
    int gate_row_stride, int gate_col_offset, float scale,
    cudaStream_t stream = nullptr,
    int ring_cap = 0,
    float* part_m = nullptr,
    float* part_l = nullptr,
    float* part_o = nullptr,
    int part_max_splits = 0
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || swa_window <= 0) return;
    constexpr float kLog2E = 1.44269504088896340736f;
    const float scale_log2e = scale * kLog2E;
    const int rcap     = (ring_cap > 0) ? ring_cap : swa_window;
    const int gqa      = Hq / Hkv;
    const int q_tiles  = (T * gqa + 63) / 64;
    const bool use_pdl = swa_t16_m3_detail::pdl_enabled();

    if (swa_window <= 128) {
        // Short window (`muse_mini` W=16..128): single-launch S=1 fused-gate, ZERO scratch!
        dense_swa_suffix_m4_kernel<1><<<dim3(q_tiles, 1, Hkv), dim3(128), 0, stream>>>(
            Q, K_ring, V_ring, K_chunk, V_chunk, Gate_src, Out,
            nullptr, nullptr, nullptr, pos_ids,
            T, Hq, Hkv, swa_window, rcap, gate_row_stride, gate_col_offset, scale_log2e);
        return;
    }

    // Wave-aligned split selector for RTX 5090 (340 CTA slots/wave at 2 CTAs/SM):
    //   T=17..32   -> S=16 (160..256 CTAs in 1 wave, T*S <= 512)
    //   T=33..48   -> S=12 (216..288 CTAs in 1 wave, T*S <= 576; T=46 -> 288 CTAs!)
    //   T=49..128  -> S=8  (208..512 CTAs, T*S <= 1024)
    //   T=129..256 -> S=4  (264..512 CTAs, T*S <= 1024; Step 5b Salvage #1!)
    const int want_s = (T <= 32) ? 16 : ((T <= 48) ? 12 : ((T <= 128) ? 8 : 4));
    const bool has_ext = (part_m != nullptr && part_l != nullptr && part_o != nullptr && part_max_splits >= want_s);
    const bool has_int = (Hq <= kSwaT16M3MaxHq) && (T * want_s <= kSwaSuffixM4MaxTS);

    auto launch_s = [&](auto tag) {
        constexpr int S = decltype(tag)::value;
        float* pm = has_ext ? part_m : nullptr;
        float* pl = has_ext ? part_l : nullptr;
        float* po = has_ext ? part_o : nullptr;
        dense_swa_suffix_m4_kernel<S><<<dim3(q_tiles, S, Hkv), dim3(128), 0, stream>>>(
            Q, K_ring, V_ring, K_chunk, V_chunk, nullptr, nullptr,
            pm, pl, po, pos_ids,
            T, Hq, Hkv, swa_window, rcap, gate_row_stride, gate_col_offset, scale_log2e);
        swa_t16_m3_detail::launch_pdl(
            use_pdl, dim3((Hq + 3) / 4, T), dim3(128), 0, stream,
            dense_swa_suffix_m4_reduce_gate_kernel<S>,
            pm, pl, po, pos_ids, Gate_src, Out, T, Hq, swa_window, gate_row_stride, gate_col_offset);
    };

    if (has_ext || has_int) {
        if (want_s == 16) {
            launch_s(std::integral_constant<int, 16>{});
        } else if (want_s == 12) {
            launch_s(std::integral_constant<int, 12>{});
        } else if (want_s == 8) {
            launch_s(std::integral_constant<int, 8>{});
        } else {
            launch_s(std::integral_constant<int, 4>{});
        }
        return;
    }

    // Fallback for oversized T/Hq without external scratch: single-launch S=1 fused-gate
    dense_swa_suffix_m4_kernel<1><<<dim3(q_tiles, 1, Hkv), dim3(128), 0, stream>>>(
        Q, K_ring, V_ring, K_chunk, V_chunk, Gate_src, Out,
        nullptr, nullptr, nullptr, pos_ids,
        T, Hq, Hkv, swa_window, rcap, gate_row_stride, gate_col_offset, scale_log2e);
}

// End-to-end M4-2a SWA Suffix launcher (cached/shared-RoPE prep + Split-KV TC + ring commit)
inline void launch_dense_swa_suffix_m4(
    const __nv_bfloat16* QKV_G,
    __nv_bfloat16*       Q_scratch,
    __nv_bfloat16*       K_chunk_scratch,
    __nv_bfloat16*       V_chunk_scratch,
    __nv_bfloat16*       K_ring,
    __nv_bfloat16*       V_ring,
    __nv_bfloat16*       Attn_out,
    const int32_t*       pos_ids,
    int T, int Hq, int Hkv, int swa_window,
    bool has_gate, float rope_theta, float qk_scale_factor, float eps,
    cudaStream_t stream = nullptr,
    const float* q_gamma = nullptr,
    const float* k_gamma = nullptr,
    int ring_cap = 0,
    const float2* rope_cos_sin = nullptr,
    float* part_m = nullptr,
    float* part_l = nullptr,
    float* part_o = nullptr,
    int part_max_splits = 0
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || swa_window <= 0) return;
    constexpr int D = kSwaT16M3HeadDim;
    const int C_q        = Hq * D;
    const int C_kv       = Hkv * D;
    const int row_stride = has_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
    const int gate_off   = C_q + 2 * C_kv;
    const __nv_bfloat16* gate_ptr = has_gate ? QKV_G : nullptr;
    const float scale    = qk_scale_factor / sqrtf(static_cast<float>(D));

    if (rope_cos_sin != nullptr && optc_muse_rope_cache()) {
        launch_dense_attn_prep_swa_vec_cached(
            QKV_G, Q_scratch, K_chunk_scratch, V_chunk_scratch, pos_ids, rope_cos_sin,
            q_gamma, k_gamma, T, Hq, Hkv, row_stride, swa_window, /*direct_ring=*/0, eps, stream, ring_cap);
    } else {
        launch_dense_swa_t16_prep_m3(
            QKV_G, Q_scratch, K_chunk_scratch, V_chunk_scratch, pos_ids,
            q_gamma, k_gamma, T, Hq, Hkv, row_stride, rope_theta, eps, stream);
    }
    launch_dense_swa_suffix_m4_attn(
        Q_scratch, K_ring, V_ring, K_chunk_scratch, V_chunk_scratch,
        gate_ptr, Attn_out, pos_ids, T, Hq, Hkv, swa_window,
        row_stride, gate_off, scale, stream, ring_cap,
        part_m, part_l, part_o, part_max_splits);
    launch_dense_swa_ring_commit_m3(
        K_chunk_scratch, V_chunk_scratch, K_ring, V_ring, pos_ids,
        T, Hkv, swa_window, stream, ring_cap);
}

// ============================================================================
// 8. Wave M5 Stream A: Tree-Aware SWA Prep, Tree Split-KV TC Decode (`IS_TREE=true`)
//    & 1-Launch 39-Layer PDL Tree Commit (`ring_cap` SAM-safe `W+64` & `W+16`)
//    - Zero ring pollution during tree verify: K/V written into per-layer `K_tree/V_tree` (`[B, Hkv, 128]`).
//    - `d_abs_pos` (`anchor_pos + depth[i]` from `DFlash2TreePlanDevice`) drives exact per-depth NeoX RoPE
//      and per-node SWA history window `[max(0, abs_pos[qt] - (W - 1)), anchor_pos)`.
//    - `d_ancestor_mask` (`DFlash2TreePlanDevice::ancestor_mask`) gates in-tree keys `j = p - anchor_pos`.
//    - Single-launch 39-layer PDL commit (`grid=(n_swa_layers, Hkv)`, `block=256`, `< 2 us`) copies
//      `win_path[0..n_commit-1]` from `K_tree_ptrs[l]/V_tree_ptrs[l]` into `K_ring_ptrs[l]/V_ring_ptrs[l]`
//      reading `d_anchor_pos`, `d_n_commit`, `d_win_path` on device (100% CUDA Graph `SPEC_WHILE` safe!).
// ============================================================================

inline void launch_dense_swa_t16_prep_tree_m3(
    const __nv_bfloat16* QKV_G,          // [B, row_stride] ([Q, K, V, (Gate)])
    __nv_bfloat16*       Q_out,          // [B, Hq, 128]
    __nv_bfloat16*       K_tree_dst,     // [B, Hkv, 128] (per-layer tree scratch; zero ring pollution)
    __nv_bfloat16*       V_tree_dst,     // [B, Hkv, 128] (per-layer tree scratch; zero ring pollution)
    const int32_t*       d_abs_pos,      // [B] = anchor_pos + depth[i] (DFlash2TreePlanDevice::abs_pos)
    const float*         q_gamma,        // optional [128] FP32
    const float*         k_gamma,        // optional [128] FP32
    int B, int Hq, int Hkv, int row_stride, float rope_theta, float eps,
    cudaStream_t stream = nullptr,
    const float2* rope_cos_sin = nullptr // optional precomputed [B, 64] float2(cos, sin) for d_abs_pos
) {
    if (B <= 0 || Hq <= 0 || Hkv <= 0) return;
    if (rope_cos_sin != nullptr && optc_muse_rope_cache()) {
        launch_dense_attn_prep_swa_vec_cached(
            QKV_G, Q_out, K_tree_dst, V_tree_dst, d_abs_pos, rope_cos_sin,
            q_gamma, k_gamma, B, Hq, Hkv, row_stride, /*swa_window=*/1, /*direct_ring=*/0, eps, stream, 0);
        return;
    }
    launch_dense_swa_t16_prep_m3(
        QKV_G, Q_out, K_tree_dst, V_tree_dst, d_abs_pos,
        q_gamma, k_gamma, B, Hq, Hkv, row_stride, rope_theta, eps, stream);
}

inline void launch_dense_swa_t16_m3_tree_attn(
    const __nv_bfloat16* Q,               // [B, Hq, 128]
    const __nv_bfloat16* K_ring,          // [Hkv, rcap, 128] (read-only during verify)
    const __nv_bfloat16* V_ring,          // [Hkv, rcap, 128] (read-only during verify)
    const __nv_bfloat16* K_tree,          // [B, Hkv, 128]
    const __nv_bfloat16* V_tree,          // [B, Hkv, 128]
    const __nv_bfloat16* Gate_src,        // optional [B, gate_row_stride]
    __nv_bfloat16*       Out,             // [B, Hq, 128]
    const int32_t*       d_abs_pos,       // [B] = anchor_pos + depth[i]
    const int32_t*       d_anchor_pos,    // optional [1] (nullptr -> d_abs_pos[0])
    const uint32_t*      d_ancestor_mask, // [B] bit j set iff j lies on root->i path
    int B, int Hq, int Hkv, int swa_window,
    int gate_row_stride, int gate_col_offset, float scale,
    cudaStream_t stream = nullptr,
    int ring_cap = 0,
    float* part_m = nullptr,
    float* part_l = nullptr,
    float* part_o = nullptr,
    int part_max_splits = 0
) {
    if (B <= 0 || Hq <= 0 || Hkv <= 0 || swa_window <= 0) return;
    constexpr float kLog2E  = 1.44269504088896340736f;
    const float scale_log2e = scale * kLog2E;
    const int rcap     = (ring_cap > 0) ? ring_cap : swa_window;
    const int gqa      = Hq / Hkv;
    const int q_tiles  = (B * gqa + 63) / 64;
    const bool use_pdl = swa_t16_m3_detail::pdl_enabled();

    const bool has_ext_16 = (part_m != nullptr && part_l != nullptr && part_o != nullptr && part_max_splits >= 16);
    const bool has_int_16 = (B <= 32 && Hq <= kSwaT16M3MaxHq);
    const bool has_ext_8  = (part_m != nullptr && part_l != nullptr && part_o != nullptr && part_max_splits >= 8);

    if (swa_window <= 128) {
        swa_t16_m3_detail::launch_pdl(
            use_pdl, dim3(q_tiles, 1, Hkv), dim3(128), 0, stream,
            dense_swa_t16_m3_split_kernel<1, true>,
            Q, K_ring, V_ring, K_tree, V_tree, Gate_src, Out,
            static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr), d_abs_pos,
            B, Hq, Hkv, swa_window, rcap, gate_row_stride, gate_col_offset, scale_log2e,
            d_anchor_pos, d_ancestor_mask);
        return;
    }

    if (has_ext_16 || has_int_16) {
        float* pm = has_ext_16 ? part_m : nullptr;
        float* pl = has_ext_16 ? part_l : nullptr;
        float* po = has_ext_16 ? part_o : nullptr;
        swa_t16_m3_detail::launch_pdl(
            use_pdl, dim3(q_tiles, 16, Hkv), dim3(128), 0, stream,
            dense_swa_t16_m3_split_kernel<16, true>,
            Q, K_ring, V_ring, K_tree, V_tree,
            static_cast<const __nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr),
            pm, pl, po, d_abs_pos,
            B, Hq, Hkv, swa_window, rcap, gate_row_stride, gate_col_offset, scale_log2e,
            d_anchor_pos, d_ancestor_mask);
        swa_t16_m3_detail::launch_pdl(
            use_pdl, dim3((Hq + 3) / 4, B), dim3(128), 0, stream,
            dense_swa_t16_m3_reduce_gate_kernel<16>,
            pm, pl, po, Gate_src, Out, B, Hq, gate_row_stride, gate_col_offset);
        return;
    }

    if (has_ext_8) {
        swa_t16_m3_detail::launch_pdl(
            use_pdl, dim3(q_tiles, 8, Hkv), dim3(128), 0, stream,
            dense_swa_t16_m3_split_kernel<8, true>,
            Q, K_ring, V_ring, K_tree, V_tree,
            static_cast<const __nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr),
            part_m, part_l, part_o, d_abs_pos,
            B, Hq, Hkv, swa_window, rcap, gate_row_stride, gate_col_offset, scale_log2e,
            d_anchor_pos, d_ancestor_mask);
        swa_t16_m3_detail::launch_pdl(
            use_pdl, dim3((Hq + 3) / 4, B), dim3(128), 0, stream,
            dense_swa_t16_m3_reduce_gate_kernel<8>,
            part_m, part_l, part_o, Gate_src, Out, B, Hq, gate_row_stride, gate_col_offset);
        return;
    }

    swa_t16_m3_detail::launch_pdl(
        use_pdl, dim3(q_tiles, 1, Hkv), dim3(128), 0, stream,
        dense_swa_t16_m3_split_kernel<1, true>,
        Q, K_ring, V_ring, K_tree, V_tree, Gate_src, Out,
        static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr), d_abs_pos,
        B, Hq, Hkv, swa_window, rcap, gate_row_stride, gate_col_offset, scale_log2e,
        d_anchor_pos, d_ancestor_mask);
}

// End-to-end Wave M5 Tree SWA verify launcher (prep into K_tree/V_tree + IS_TREE Split-KV TC, ZERO ring commit!)
inline void launch_dense_swa_t16_tree_m3(
    const __nv_bfloat16* QKV_G,          // [B, row_stride]
    __nv_bfloat16*       Q_scratch,      // [B, Hq, 128]
    __nv_bfloat16*       K_tree_scratch, // [B, Hkv, 128] (per-layer tree scratch)
    __nv_bfloat16*       V_tree_scratch, // [B, Hkv, 128] (per-layer tree scratch)
    const __nv_bfloat16* K_ring,         // [Hkv, rcap, 128] (read-only during verify!)
    const __nv_bfloat16* V_ring,         // [Hkv, rcap, 128] (read-only during verify!)
    __nv_bfloat16*       Attn_out,       // [B, Hq, 128]
    const int32_t*       d_abs_pos,      // [B] = anchor_pos + depth[i]
    const int32_t*       d_anchor_pos,   // optional [1] (nullptr -> d_abs_pos[0])
    const uint32_t*      d_ancestor_mask,// [B] bitmask
    int B, int Hq, int Hkv, int swa_window,
    bool has_gate, float rope_theta, float qk_scale_factor, float eps,
    cudaStream_t stream = nullptr,
    const float* q_gamma = nullptr,
    const float* k_gamma = nullptr,
    int ring_cap = 0,
    const float2* rope_cos_sin = nullptr,
    float* part_m = nullptr,
    float* part_l = nullptr,
    float* part_o = nullptr,
    int part_max_splits = 0
) {
    if (B <= 0 || Hq <= 0 || Hkv <= 0 || swa_window <= 0) return;
    constexpr int D      = kSwaT16M3HeadDim;
    const int C_q        = Hq * D;
    const int C_kv       = Hkv * D;
    const int row_stride = has_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
    const int gate_off   = C_q + 2 * C_kv;
    const __nv_bfloat16* gate_ptr = has_gate ? QKV_G : nullptr;
    const float scale    = qk_scale_factor / sqrtf(static_cast<float>(D));

    launch_dense_swa_t16_prep_tree_m3(
        QKV_G, Q_scratch, K_tree_scratch, V_tree_scratch, d_abs_pos,
        q_gamma, k_gamma, B, Hq, Hkv, row_stride, rope_theta, eps, stream, rope_cos_sin);
    launch_dense_swa_t16_m3_tree_attn(
        Q_scratch, K_ring, V_ring, K_tree_scratch, V_tree_scratch,
        gate_ptr, Attn_out, d_abs_pos, d_anchor_pos, d_ancestor_mask,
        B, Hq, Hkv, swa_window, row_stride, gate_off, scale, stream, ring_cap,
        part_m, part_l, part_o, part_max_splits);
}

// 1-Launch 39-Layer PDL Tree Commit (`grid = (n_swa_layers, Hkv)`, `block = 256`)
// Copies `win_path[0..n_commit-1]` from `K_tree_ptrs[layer]/V_tree_ptrs[layer]` (`[B, Hkv, 128]`)
// into `K_ring_ptrs[layer]/V_ring_ptrs[layer]` (`[Hkv, rcap, 128]`) at slot `(anchor_pos + k) % rcap`.
// Reads `d_anchor_pos`, `d_n_commit`, `d_win_path` strictly on device -> 100% CUDA Graph `SPEC_WHILE` safe!
static __global__ __launch_bounds__(256, 4)
void dense_swa_commit_tree_all_layers_kernel(
    const __nv_bfloat16* const* __restrict__ K_tree_ptrs, // [n_swa_layers] each [B, Hkv, 128]
    const __nv_bfloat16* const* __restrict__ V_tree_ptrs, // [n_swa_layers] each [B, Hkv, 128]
    __nv_bfloat16* const*       __restrict__ K_ring_ptrs, // [n_swa_layers] each [Hkv, rcap, 128]
    __nv_bfloat16* const*       __restrict__ V_ring_ptrs, // [n_swa_layers] each [Hkv, rcap, 128]
    const int32_t*              __restrict__ d_anchor_pos,// [1]
    const int32_t*              __restrict__ d_n_commit,  // [1]
    const int32_t*              __restrict__ d_win_path,  // [n_commit] (nullptr -> identity 0..n_commit-1)
    int n_swa_layers, int Hkv, int rcap
) {
    constexpr int D = kSwaT16M3HeadDim;
    const int layer = static_cast<int>(blockIdx.x);
    const int hkv   = static_cast<int>(blockIdx.y);
    if (layer >= n_swa_layers || hkv >= Hkv || rcap <= 0) return;

    // Pre-PDL: stage immutable per-layer pointer table entries while upstream verify kernel finishes!
    const __nv_bfloat16* k_tree = K_tree_ptrs[layer];
    const __nv_bfloat16* v_tree = V_tree_ptrs[layer];
    __nv_bfloat16*       k_ring = K_ring_ptrs[layer];
    __nv_bfloat16*       v_ring = V_ring_ptrs[layer];

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    const int n_commit = __ldg(d_n_commit);
    if (n_commit > 0) {
        const int anchor_pos = __ldg(d_anchor_pos);
        const int k_begin    = (n_commit > rcap) ? (n_commit - rcap) : 0;
        const int eff_n      = n_commit - k_begin; // <= rcap -> zero duplicate-slot race
        const int base_slot  = swa_t16_m3_detail::ring_slot_mod(anchor_pos + k_begin, rcap);
        const int lane16     = static_cast<int>(threadIdx.x) & 15;
        const int k_stride   = static_cast<int>(blockDim.x) >> 4; // 16 tokens in parallel

        for (int j = (static_cast<int>(threadIdx.x) >> 4); j < eff_n; j += k_stride) {
            const int k        = k_begin + j;
            const int src_node = (d_win_path != nullptr) ? __ldg(d_win_path + k) : k;
            int slot           = base_slot + j;
            if (slot >= rcap) slot -= rcap;
            const size_t src_off = (static_cast<size_t>(src_node) * Hkv + hkv) * D + lane16 * 8;
            const size_t dst_off = (static_cast<size_t>(hkv) * rcap + slot) * D + lane16 * 8;
            const uint4 kv = *reinterpret_cast<const uint4*>(k_tree + src_off);
            const uint4 vv = *reinterpret_cast<const uint4*>(v_tree + src_off);
            *reinterpret_cast<uint4*>(k_ring + dst_off) = kv;
            *reinterpret_cast<uint4*>(v_ring + dst_off) = vv;
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

inline void launch_dense_swa_commit_tree_all_layers(
    const __nv_bfloat16* const* K_tree_ptrs,  // device array [n_swa_layers] of [B, Hkv, 128]
    const __nv_bfloat16* const* V_tree_ptrs,  // device array [n_swa_layers] of [B, Hkv, 128]
    __nv_bfloat16* const*       K_ring_ptrs,  // device array [n_swa_layers] of [Hkv, rcap, 128]
    __nv_bfloat16* const*       V_ring_ptrs,  // device array [n_swa_layers] of [Hkv, rcap, 128]
    const int32_t*              d_anchor_pos, // [1] device anchor_pos
    const int32_t*              d_n_commit,   // [1] device n_commit (0..B)
    const int32_t*              d_win_path,   // [n_commit] device winning node indices (nullable -> identity)
    int n_swa_layers, int Hkv, int ring_cap,
    cudaStream_t stream = nullptr
) {
    if (n_swa_layers <= 0 || Hkv <= 0 || ring_cap <= 0) return;
    if (!K_tree_ptrs || !V_tree_ptrs || !K_ring_ptrs || !V_ring_ptrs || !d_anchor_pos || !d_n_commit) return;
    swa_t16_m3_detail::launch_pdl(
        swa_t16_m3_detail::pdl_enabled(),
        dim3(n_swa_layers, Hkv), dim3(256), 0, stream,
        dense_swa_commit_tree_all_layers_kernel,
        K_tree_ptrs, V_tree_ptrs, K_ring_ptrs, V_ring_ptrs,
        d_anchor_pos, d_n_commit, d_win_path,
        n_swa_layers, Hkv, ring_cap);
}

} // namespace optc::kernels
