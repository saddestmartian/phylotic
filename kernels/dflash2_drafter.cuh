#pragma once
// Blackwell sm_120a DFlash-2 Speculative Drafter Kernels (`kernels/dflash2_drafter.cuh`)
// Unified block-diffusion drafter serving Muse-Glimmer (H=6656, 32Q/8KV, K_conv=2, Top-16),
// Mistral 5 Nano (H=3072, 24Q/8KV, K_conv=4, Top-32, V=262144, no_rope_layers), and
// Qwen 3.8 Flash-Next (H=2560):
//   1. `launch_dflash2_copy_tap_slot`: packs target post-layer residuals into contiguous `[T, N_taps * H]`.
//   2. `launch_dflash2_ctx_kv_prep_ring`: vectorized warp-per-head weighted standard-`w` K-Norm
//      + optional CTA-shared NeoX half-split RoPE (`apply_rope=false` for `no_rope_layers`) -> draft SWA ring buffer
//      with backward-compatible `ring_cap = 0` (`W` or `W + B` zero-rollback ring) + Blackwell PDL.
//   3. `launch_dflash2_bf16_linear_b16`: Blackwell `m16n8k16` BF16 TC linear for `B <= 32`
//      (`kernel_projection` & `hidden_projection`), reading W once across the draft block + PDL.
//   4. `launch_dflash2_grouped_conv_apply` & fused `launch_dflash2_conv_res_norm_bf16`:
//      exact K_conv-tap (`conv_kernel_size in {2, 4}` + generic) grouped dynamic causal conv (`prepare` side=0,
//      `finish` side=1) + register-cached single-pass fused `conv(side=1) + residual_add + rmsnorm_bf16_f32w` + PDL.
//   5. `launch_dflash2_qkv_prep_block`: vectorized warp-per-head weighted standard-`w` QK-Norm
//      + optional CTA-shared NeoX half-split RoPE (`apply_rope=false` for `no_rope_layers`) for draft block + PDL.
//   6. `launch_dflash2_noncausal_swa_attn` (P0-2b `OPTC_MUSE_DFLASH_ATTN_M3=1`, default ON):
//      KV-shared Split-KV `m16n8k16` BF16 TC non-causal (`is_causal=false`) SWA-W / full attention over
//      `[cached_ctx_KV (pos < anchor_pos), draft_block_KV (0..B-1)]` with `scale = 1/sqrt(128)` (NO 3.87, NO gate),
//      `BM=64` (up to 64 queries per KV head share ONE `BKV=32` 2-stage `cp.async` KV load),
//      `S_SPLITS=16` (`128` CTAs on RTX 5090) + deterministic ascending PDL reduce + `ring_cap` support.
//   7. `launch_dflash2_add_residual_bf16`: fused `H += X` in BF16 (FP32 accumulation) + PDL.
//   8. `launch_dflash2_candidate_selector` / `_dev`: 0B-stack exact top-K (`K <= 16` or `K <= 32`, `V <= 262144`)
//      unary extraction (with optional `vocab_ids` local->global remap) + vectorized `uint4` & SMEM-cached `pv * zv`
//      single-launch bilinear path walk + PDL.
//   9. `launch_dflash2_swa_ring_backup*` / `_restore_tail*`: `ring_cap`-aware lossless SWA ring save/restore.
//  10. `launch_dflash2_nvfp4_draft_head_logits` & `launch_dflash2_nvfp4_draft_head_argmax`:
//      Blackwell `sm_120a` HBM-roofline NVFP4 (`E2M1 + UE4M3 g16 + FP32 s2`) truncated Top-48K draft head
//      (`T=1` persistent SMEM-X GEMV, `T=2..8` & `T=9..16` `m16n8k16` FP16-TC) + fused argmax & `vocab_ids`
//      global-ID remapping (`0` `L2::cache_hint` / `0` `[R+UR]` SASS traps, `<= 16 KiB` SMEM, PDL, 0B spills).
//
// Invariants:
//   - ZERO edits to Qwen4 kernels or existing headers.
//   - ALL `__global__` kernels are `static __global__` (zero LNK2005 / external symbols in `-rdc=false` builds).
//   - ALL SMEM arrays `alignas(16)`, <= 48.0 KiB static SMEM, 0B register spills, 0B stack/lmem,
//     10x CUDA Graph `diff_bits == 0`.

#include "nvfp4_dense_gemm.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace optc::kernels {

static constexpr int kDFlash2HeadDim         = 128;
static constexpr int kDFlash2DefaultBlockSize = 16;
static constexpr int kDFlash2MaxBlockSize    = 32;
static constexpr int kDFlash2MaxTopK         = 16;
static constexpr int kDFlash2MaxTopK32       = 32; // Nano DFlash-2 (`selector_top_k=32`); callers pass scratch sized for 32
static constexpr int kDFlash2TopKBlocks      = 256;
static constexpr int kDFlash2FastTopKBlocks  = 64;
static constexpr int kDFlash2AttnM3MaxHq       = 32;
static constexpr int kDFlash2AttnM3Splits      = 16;
static constexpr int kDFlash2DraftHeadMaxBlocks = 1024;

// Wave M4-3b (`OPTC_MUSE_DFLASH_BLOCK_SIZE`, default 16): lossless variable block size B in [2..32].
// Keeps B=16 as safe default until paired 30B A/B proves B=20/24/32 lifts tok/s.
inline int optc_muse_dflash_block_size(int cfg_block_size = kDFlash2DefaultBlockSize) noexcept {
    int base = (cfg_block_size >= 2 && cfg_block_size <= kDFlash2MaxBlockSize)
        ? cfg_block_size : kDFlash2DefaultBlockSize;
    const char* v = std::getenv("OPTC_MUSE_DFLASH_BLOCK_SIZE");
    if (!v || !*v) return base;
    const int parsed = std::atoi(v);
    if (parsed < 2 || parsed > kDFlash2MaxBlockSize) return base;
    return parsed;
}

// Lever M1-3 (`OPTC_MUSE_DFLASH_LIN_TC`, default ON): Blackwell m16n8k16 BF16 TC kernel
// for DFlash-2 small-batch (`T <= 32`) BF16 linears (`kernel_projection` & `hidden_projection`).
inline bool optc_muse_dflash_lin_tc() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_DFLASH_LIN_TC");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

// Lever M3 P0-2b (`OPTC_MUSE_DFLASH_ATTN_M3`, default ON): KV-shared Split-KV BF16 TC
// non-causal SWA attention (`64x` lower KV HBM traffic, `128` CTAs on RTX 5090).
inline bool& optc_muse_dflash_attn_m3_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_DFLASH_ATTN_M3");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_muse_dflash_attn_m3() noexcept { return optc_muse_dflash_attn_m3_state(); }
inline void optc_set_muse_dflash_attn_m3(bool en) noexcept { optc_muse_dflash_attn_m3_state() = en; }

// Wave M4-3a (`OPTC_MUSE_DFLASH_FAST_TOPK`, default ON): vectorized float4 + warp-bitonic
// 2-barrier Top-16 unary extraction (replaces 32-barrier serial stage1/stage2).
inline bool& optc_muse_dflash_fast_topk_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_DFLASH_FAST_TOPK");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_muse_dflash_fast_topk() noexcept { return optc_muse_dflash_fast_topk_state(); }
inline void optc_set_muse_dflash_fast_topk(bool en) noexcept { optc_muse_dflash_fast_topk_state() = en; }

inline bool& optc_muse_dflash_pdl_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_T1_PDL");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_muse_dflash_pdl() noexcept { return optc_muse_dflash_pdl_state(); }
inline void optc_set_muse_dflash_pdl(bool en) noexcept { optc_muse_dflash_pdl_state() = en; }

namespace dflash2_detail {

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

struct u32x8_t {
    uint32_t x0, x1, x2, x3, x4, x5, x6, x7;
};

__device__ __forceinline__ u32x8_t ldg256_evict_first(const void* ptr) {
    u32x8_t r;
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

__device__ __forceinline__ float philox4x32_10_gumbel(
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
        const uint64_t p0  = static_cast<uint64_t>(0xD2511F53u) * c0;
        const uint64_t p1  = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const float u = (static_cast<float>(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}

__device__ __forceinline__ bool better_pair(float av, int32_t ai, float bv, int32_t bi) {
    return (av > bv) || (av == bv && ai < bi);
}

// Exact 32-lane bitonic merge (input: lanes 0..15 descending, lanes 16..31 ascending -> output: 0..31 descending).
// Symmetric swap predicate guarantees zero duplication/loss even under ties or NaNs.
__device__ __forceinline__ void warp_bitonic_merge_desc_32(float& v, int32_t& idx, int lane) {
    #pragma unroll
    for (int step = 16; step >= 1; step >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, v, step);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, step);
        const bool take_better = ((lane & step) == 0);
        const bool swap = take_better ? better_pair(ov, oi, v, idx) : better_pair(v, idx, ov, oi);
        if (swap) {
            v = ov;
            idx = oi;
        }
    }
}

// Exact 32-lane full bitonic sort (output: lanes 0..31 descending under `better_pair`).
__device__ __forceinline__ void warp_bitonic_sort_desc_32(float& v, int32_t& idx, int lane) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir_desc = ((lane & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j >= 1; j >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, v, j);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, j);
            const bool want_better = (((lane & j) == 0) == dir_desc);
            const bool swap = want_better ? better_pair(ov, oi, v, idx) : better_pair(v, idx, ov, oi);
            if (swap) {
                v = ov;
                idx = oi;
            }
        }
    }
}

// Exact streaming merge of 32 candidates `(cv, ci)` into warp-distributed sorted Top-16 `(top_v, top_i)`
// (lanes 0..15 ALWAYS maintained sorted descending under `better_pair`).
__device__ __forceinline__ void warp_topk16_update_wave(
    float& top_v, int32_t& top_i, float& thresh_v, int32_t& thresh_i,
    float cv, int32_t ci, int lane, int k_last
) {
    const bool qual = better_pair(cv, ci, thresh_v, thresh_i);
    uint32_t mask = __ballot_sync(0xffffffffu, qual);
    if (mask == 0u) return;

    if (__popc(mask) <= 4) {
        while (mask != 0u) {
            const int src = __ffs(mask) - 1;
            mask &= (mask - 1u);
            const float   sv = __shfl_sync(0xffffffffu, cv, src);
            const int32_t si = __shfl_sync(0xffffffffu, ci, src);
            const bool beat  = (lane < 16) && better_pair(sv, si, top_v, top_i);
            const uint32_t bmask = __ballot_sync(0xffffffffu, beat);
            if (bmask != 0u) {
                const int ins = __ffs(bmask) - 1;
                const float   pv = __shfl_up_sync(0xffffffffu, top_v, 1);
                const int32_t pi = __shfl_up_sync(0xffffffffu, top_i, 1);
                if (lane == ins) {
                    top_v = sv;
                    top_i = si;
                } else if (lane > ins && lane < 16) {
                    top_v = pv;
                    top_i = pi;
                }
            }
        }
    } else {
        float   sv = qual ? cv : -1e30f;
        int32_t si = qual ? ci : 0x7fffffff;
        warp_bitonic_sort_desc_32(sv, si, lane);
        const float   rev_sv = __shfl_sync(0xffffffffu, sv, 31 - lane);
        const int32_t rev_si = __shfl_sync(0xffffffffu, si, 31 - lane);
        float   mv = (lane < 16) ? top_v : rev_sv;
        int32_t mi = (lane < 16) ? top_i : rev_si;
        warp_bitonic_merge_desc_32(mv, mi, lane);
        top_v = mv;
        top_i = mi;
    }
    thresh_v = __shfl_sync(0xffffffffu, top_v, k_last);
    thresh_i = __shfl_sync(0xffffffffu, top_i, k_last);
}

// Exact streaming merge of 32 candidates `(cv, ci)` into warp-distributed sorted Top-32 `(top_v, top_i)`
// (lanes 0..31 ALWAYS maintained sorted descending under `better_pair`).
__device__ __forceinline__ void warp_topk32_update_wave(
    float& top_v, int32_t& top_i, float& thresh_v, int32_t& thresh_i,
    float cv, int32_t ci, int lane, int k_last
) {
    const bool qual = better_pair(cv, ci, thresh_v, thresh_i);
    uint32_t mask = __ballot_sync(0xffffffffu, qual);
    if (mask == 0u) return;

    if (__popc(mask) <= 4) {
        while (mask != 0u) {
            const int src = __ffs(mask) - 1;
            mask &= (mask - 1u);
            const float   sv = __shfl_sync(0xffffffffu, cv, src);
            const int32_t si = __shfl_sync(0xffffffffu, ci, src);
            const bool beat  = better_pair(sv, si, top_v, top_i);
            const uint32_t bmask = __ballot_sync(0xffffffffu, beat);
            if (bmask != 0u) {
                const int ins = __ffs(bmask) - 1;
                const float   pv = __shfl_up_sync(0xffffffffu, top_v, 1);
                const int32_t pi = __shfl_up_sync(0xffffffffu, top_i, 1);
                if (lane == ins) {
                    top_v = sv;
                    top_i = si;
                } else if (lane > ins) {
                    top_v = pv;
                    top_i = pi;
                }
            }
        }
    } else {
        float   sv = qual ? cv : -1e30f;
        int32_t si = qual ? ci : 0x7fffffff;
        warp_bitonic_sort_desc_32(sv, si, lane);
        const float   rev_sv = __shfl_sync(0xffffffffu, sv, 31 - lane);
        const int32_t rev_si = __shfl_sync(0xffffffffu, si, 31 - lane);
        if (better_pair(rev_sv, rev_si, top_v, top_i)) {
            top_v = rev_sv;
            top_i = rev_si;
        }
        warp_bitonic_merge_desc_32(top_v, top_i, lane);
    }
    thresh_v = __shfl_sync(0xffffffffu, top_v, k_last);
    thresh_i = __shfl_sync(0xffffffffu, top_i, k_last);
}

// Merge two 32-element descending sorted lists (A in av/ai, B in bv/bi) -> top-32 descending in av/ai.
__device__ __forceinline__ void warp_merge_top32_desc(
    float& av, int32_t& ai, float bv, int32_t bi, int lane
) {
    const float   rev_bv = __shfl_sync(0xffffffffu, bv, 31 - lane);
    const int32_t rev_bi = __shfl_sync(0xffffffffu, bi, 31 - lane);
    if (better_pair(rev_bv, rev_bi, av, ai)) {
        av = rev_bv;
        ai = rev_bi;
    }
    warp_bitonic_merge_desc_32(av, ai, lane);
}

__device__ __forceinline__ void neox_rope_cos_sin_128(
    int pos, int half_d, float rope_theta, float& out_c, float& out_s
) {
    // Exact FP64 phase reduction via floor() + __sincosf() -> sub-ULP RoPE accuracy out to 1M context,
    // fast-path constants for 500000 (Muse) & 10000 (Nano) avoid per-thread log(), 0B stack frame!
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    const double neg_log_step = (rope_theta == 500000.0f)
        ? -0.20503692777194263
        : ((rope_theta == 10000.0f)
            ? -0.14391156831212787
            : (-log(static_cast<double>(rope_theta)) * (1.0 / 64.0)));
    const double inv_freq = exp(neg_log_step * static_cast<double>(half_d));
    const double cycles   = static_cast<double>(pos) * inv_freq * kInvTwoPi;
    const float  ang      = static_cast<float>((cycles - floor(cycles)) * kTwoPi);
    __sincosf(ang, &out_s, &out_c);
}

// Self-contained L2-hot static Split-KV scratch for P0-2b (4.06 MiB << 96 MiB L2).
// Automatically used when caller passes `part_m == nullptr`, so existing call sites get
// full S=16 Split-KV TC speedup with ZERO caller changes and 100% CUDA Graph compatibility.
static __device__ alignas(16) float g_dflash2_swa_part_m[kDFlash2MaxBlockSize * kDFlash2AttnM3MaxHq * kDFlash2AttnM3Splits];
static __device__ alignas(16) float g_dflash2_swa_part_l[kDFlash2MaxBlockSize * kDFlash2AttnM3MaxHq * kDFlash2AttnM3Splits];
static __device__ alignas(16) float g_dflash2_swa_part_o[kDFlash2MaxBlockSize * kDFlash2AttnM3MaxHq * kDFlash2AttnM3Splits * kDFlash2HeadDim];

// Self-contained L2-hot static scratch for fused Top-48K NVFP4 draft-head argmax (256 KiB << 96 MiB L2).
static __device__ alignas(16) float   g_dflash2_draft_head_part_val[kDFlash2MaxBlockSize * kDFlash2DraftHeadMaxBlocks];
static __device__ alignas(16) int32_t g_dflash2_draft_head_part_idx[kDFlash2MaxBlockSize * kDFlash2DraftHeadMaxBlocks];

__device__ __forceinline__ uint32_t ldg_u32_l2_256b(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t v;
    asm volatile("ld.global.nc.L2::256B.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ __half2 dh_e2m1x2_to_h2(uint8_t byte8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    uint32_t h2_u32;
    const uint16_t b16 = static_cast<uint16_t>(byte8);
    asm("{ .reg .b8 __dh_b0, __dh_b1;\n"
        "  mov.b16 {__dh_b0, __dh_b1}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __dh_b0; }\n"
        : "=r"(h2_u32) : "h"(b16));
    return *reinterpret_cast<const __half2*>(&h2_u32);
#else
    return __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte8), __NV_E2M1));
#endif
}

__device__ __forceinline__ __half2 dh_ue4m3x2_to_h2(uint16_t raw_e4m3x2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_u32) : "h"(raw_e4m3x2));
    return *reinterpret_cast<const __half2*>(&h2_u32);
#else
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(raw_e4m3x2, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);
#endif
}

__device__ __forceinline__ uint32_t dh_bf16x2_to_f16x2_satf_u32(uint32_t b2_u32) {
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

__device__ __forceinline__ uint32_t dh_hmul2_u32(__half2 a, __half2 b) {
    const __half2 p = __hmul2(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ void dh_decode_e2m1x16_u32pair_to_h2(uint32_t lo, uint32_t hi, __half2 (&out)[8]) {
    out[0] = dh_e2m1x2_to_h2(static_cast<uint8_t>(lo & 0xFFu));
    out[1] = dh_e2m1x2_to_h2(static_cast<uint8_t>((lo >> 8) & 0xFFu));
    out[2] = dh_e2m1x2_to_h2(static_cast<uint8_t>((lo >> 16) & 0xFFu));
    out[3] = dh_e2m1x2_to_h2(static_cast<uint8_t>(lo >> 24));
    out[4] = dh_e2m1x2_to_h2(static_cast<uint8_t>(hi & 0xFFu));
    out[5] = dh_e2m1x2_to_h2(static_cast<uint8_t>((hi >> 8) & 0xFFu));
    out[6] = dh_e2m1x2_to_h2(static_cast<uint8_t>((hi >> 16) & 0xFFu));
    out[7] = dh_e2m1x2_to_h2(static_cast<uint8_t>(hi >> 24));
}

__device__ __forceinline__ float dh_dot8_h2(const __half2 (&a)[8], const __half2 (&b)[8]) {
    __half2 s0 = __hmul2(a[0], b[0]);
    __half2 s1 = __hmul2(a[1], b[1]);
    s0 = __hfma2(a[2], b[2], s0);
    s1 = __hfma2(a[3], b[3], s1);
    s0 = __hfma2(a[4], b[4], s0);
    s1 = __hfma2(a[5], b[5], s1);
    s0 = __hfma2(a[6], b[6], s0);
    s1 = __hfma2(a[7], b[7], s1);
    const float2 f0 = __half22float2(s0);
    const float2 f1 = __half22float2(s1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ void cp_async_cg_16_l2_256b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("" : "+r"(saddr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = __ldg(reinterpret_cast<const uint4*>(gmem_src));
#endif
}

__device__ __forceinline__ void cp_async_ca_16_l2_256b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("" : "+r"(saddr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = __ldg(reinterpret_cast<const uint4*>(gmem_src));
#endif
}

__device__ __forceinline__ void dh_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

} // namespace dflash2_detail

// ============================================================================
// 1. Copy target post-layer hidden state `[T, H]` into flat tap buffer `[T, N_taps * H]`
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void dflash2_copy_tap_slot_kernel(
    const __nv_bfloat16* __restrict__ H_src,      // [T, H]
    __nv_bfloat16*       __restrict__ Taps_dst,   // [T, N_taps * H]
    int T, int H, int tap_slot, int n_taps
) {
    const int t = static_cast<int>(blockIdx.y);
    const int idx8 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int h8 = H >> 3;
    if (t >= T || idx8 >= h8) return;

    dflash2_detail::pdl_wait();
    const uint4* src4 = reinterpret_cast<const uint4*>(H_src + static_cast<size_t>(t) * H);
    uint4* dst4 = reinterpret_cast<uint4*>(
        Taps_dst + (static_cast<size_t>(t) * n_taps + tap_slot) * H);
    dst4[idx8] = src4[idx8];
    dflash2_detail::pdl_trigger();
}

inline void launch_dflash2_copy_tap_slot(
    const __nv_bfloat16* H_src,
    __nv_bfloat16*       Taps_dst,
    int T, int H, int tap_slot, int n_taps,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || H <= 0 || tap_slot < 0 || tap_slot >= n_taps) return;
    const int h8 = H >> 3;
    const dim3 grid((h8 + 255) / 256, T);
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), grid, dim3(256), 0, stream,
        dflash2_copy_tap_slot_kernel, H_src, Taps_dst, T, H, tap_slot, n_taps);
}

// ============================================================================
// 2. Context KV Prep -> Vectorized Warp-Per-Head Weighted K-Norm + CTA-Shared NeoX RoPE
//    -> Draft SWA Ring Buffer (`[Hkv, rcap, 128]`, supports `W` or `W + B` zero-rollback ring!)
//    Input `KV_ctx`: [T_ctx, 2 * Hkv * 128] BF16 (contiguous `[K, V]` from `qkv` K/V rows)
// ============================================================================
template <bool APPLY_ROPE = true>
static __global__ __launch_bounds__(128, 6)
void dflash2_ctx_kv_prep_ring_kernel(
    const __nv_bfloat16* __restrict__ KV_ctx,    // [T_ctx, 2 * Hkv * 128]
    const float*         __restrict__ k_norm_w,  // [128] FP32 (standard `w`, NO +1.0!)
    const int32_t*       __restrict__ pos_ids,   // [T_ctx]
    __nv_bfloat16*       __restrict__ K_ring,    // [Hkv, rcap, 128]
    __nv_bfloat16*       __restrict__ V_ring,    // [Hkv, rcap, 128]
    int T_ctx, int Hkv, int rcap, float rope_theta, float eps
) {
    constexpr int D = kDFlash2HeadDim;
    const int h_blk = static_cast<int>(blockIdx.x); // 4 KV heads per CTA
    const int t     = static_cast<int>(blockIdx.y);
    const int tid   = threadIdx.x; // 0..127
    const int wp    = tid >> 5;    // 0..3
    const int lane  = tid & 31;    // 0..31
    if (t >= T_ctx) return;

    __shared__ alignas(16) float sh_cos[64];
    __shared__ alignas(16) float sh_sin[64];
    __shared__ alignas(16) float sh_kn[D];

    // Pre-PDL: stage immutable `k_norm_w` & compute CTA-shared NeoX RoPE cos/sin ONCE for 4 heads!
    sh_kn[tid] = __ldg(k_norm_w + tid);
    const int pos = __ldg(pos_ids + t);
    if constexpr (APPLY_ROPE) {
        if (tid < 64) {
            float c, s;
            dflash2_detail::neox_rope_cos_sin_128(pos, tid, rope_theta, c, s);
            sh_cos[tid] = c;
            sh_sin[tid] = s;
        }
    }

    dflash2_detail::pdl_wait();
    __syncthreads();

    const int hkv = h_blk * 4 + wp;
    if (hkv < Hkv) {
        const int slot = dflash2_detail::ring_slot_mod(pos, rcap);
        const size_t c_kv    = static_cast<size_t>(Hkv) * D;
        const size_t row_off = static_cast<size_t>(t) * (2ULL * c_kv);
        const int p0 = lane * 2;
        const int p1 = p0 + 1;

        const __nv_bfloat16* k_src = KV_ctx + row_off + static_cast<size_t>(hkv) * D;
        const __nv_bfloat162 lo_b2 = *reinterpret_cast<const __nv_bfloat162*>(k_src + p0);
        const __nv_bfloat162 hi_b2 = *reinterpret_cast<const __nv_bfloat162*>(k_src + 64 + p0);
        const float2 lo_f = __bfloat1622float2(lo_b2);
        const float2 hi_f = __bfloat1622float2(hi_b2);

        float ss = fmaf(lo_f.x, lo_f.x, fmaf(lo_f.y, lo_f.y, fmaf(hi_f.x, hi_f.x, hi_f.y * hi_f.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, off);
        }
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        const float x0 = lo_f.x * inv * sh_kn[p0];
        const float x1 = lo_f.y * inv * sh_kn[p1];
        const float y0 = hi_f.x * inv * sh_kn[64 + p0];
        const float y1 = hi_f.y * inv * sh_kn[64 + p1];

        __nv_bfloat162 rot_lo, rot_hi;
        if constexpr (APPLY_ROPE) {
            const float c0 = sh_cos[p0], s0 = sh_sin[p0];
            const float c1 = sh_cos[p1], s1 = sh_sin[p1];
            rot_lo = __floats2bfloat162_rn(x0 * c0 - y0 * s0, x1 * c1 - y1 * s1);
            rot_hi = __floats2bfloat162_rn(y0 * c0 + x0 * s0, y1 * c1 + x1 * s1);
        } else {
            rot_lo = __floats2bfloat162_rn(x0, x1);
            rot_hi = __floats2bfloat162_rn(y0, y1);
        }

        const size_t ring_base = (static_cast<size_t>(hkv) * rcap + slot) * D;
        *reinterpret_cast<__nv_bfloat162*>(K_ring + ring_base + p0)      = rot_lo;
        *reinterpret_cast<__nv_bfloat162*>(K_ring + ring_base + 64 + p0) = rot_hi;

        const __nv_bfloat16* v_src = KV_ctx + row_off + c_kv + static_cast<size_t>(hkv) * D;
        *reinterpret_cast<__nv_bfloat162*>(V_ring + ring_base + p0)      = *reinterpret_cast<const __nv_bfloat162*>(v_src + p0);
        *reinterpret_cast<__nv_bfloat162*>(V_ring + ring_base + 64 + p0) = *reinterpret_cast<const __nv_bfloat162*>(v_src + 64 + p0);
    }
    dflash2_detail::pdl_trigger();
}

inline void launch_dflash2_ctx_kv_prep_ring(
    const __nv_bfloat16* KV_ctx,
    const float*         k_norm_w,
    const int32_t*       pos_ids,
    __nv_bfloat16*       K_ring,
    __nv_bfloat16*       V_ring,
    int T_ctx, int Hkv, int swa_window, float rope_theta, float eps,
    cudaStream_t stream = nullptr,
    int ring_cap = 0,
    bool apply_rope = true
) {
    if (T_ctx <= 0 || Hkv <= 0 || swa_window <= 0) return;
    const int rcap   = (ring_cap > 0) ? ring_cap : swa_window;
    // Clamp to trailing min(T_ctx, swa_window) tokens so distinct CTAs never race on the same ring slot!
    const int n_eff  = (T_ctx > swa_window) ? swa_window : T_ctx;
    const int t_skip = T_ctx - n_eff;
    const size_t kv_row_elems = 2ULL * static_cast<size_t>(Hkv) * kDFlash2HeadDim;
    if (apply_rope) {
        dflash2_detail::launch_pdl(
            optc_muse_dflash_pdl(),
            dim3((Hkv + 3) / 4, n_eff), dim3(128), 0, stream,
            dflash2_ctx_kv_prep_ring_kernel<true>,
            KV_ctx + static_cast<size_t>(t_skip) * kv_row_elems,
            k_norm_w,
            pos_ids + t_skip,
            K_ring, V_ring, n_eff, Hkv, rcap, rope_theta, eps);
    } else {
        dflash2_detail::launch_pdl(
            optc_muse_dflash_pdl(),
            dim3((Hkv + 3) / 4, n_eff), dim3(128), 0, stream,
            dflash2_ctx_kv_prep_ring_kernel<false>,
            KV_ctx + static_cast<size_t>(t_skip) * kv_row_elems,
            k_norm_w,
            pos_ids + t_skip,
            K_ring, V_ring, n_eff, Hkv, rcap, rope_theta, eps);
    }
}

// ============================================================================
// 3. Shared-W BF16 Linear for Small Batches (`T <= 16`): `Y[T, N] = X[T, K] @ W[N, K]^T`
//    Reads `W[n, k]` ONCE per output row across all `T <= 16` tokens (`kernel_projection` &
//    `hidden_projection` -> 16x lower HBM bandwidth, 0B stack frame via compile-time TILE_T!).
// ============================================================================
template <int TILE_T>
static __global__ __launch_bounds__(128, 4)
void dflash2_bf16_linear_small_t_kernel(
    const __nv_bfloat16* __restrict__ X, // [T, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    __nv_bfloat16*       __restrict__ Y, // [T, N]
    int T, int N, int K
) {
    const int wp   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + wp;
    if (row >= N) return;

    dflash2_detail::pdl_wait();
    const __nv_bfloat16* w_row = W + static_cast<size_t>(row) * K;
    float acc[TILE_T];
    #pragma unroll
    for (int t = 0; t < TILE_T; ++t) acc[t] = 0.0f;

    const int k2 = K >> 1;
    for (int idx = lane; idx < k2; idx += 32) {
        const __nv_bfloat162 w2 = __ldg(reinterpret_cast<const __nv_bfloat162*>(w_row) + idx);
        const float2 wf = __bfloat1622float2(w2);
        #pragma unroll
        for (int t = 0; t < TILE_T; ++t) {
            if (t < T) {
                const __nv_bfloat162 x2 = __ldg(
                    reinterpret_cast<const __nv_bfloat162*>(X + static_cast<size_t>(t) * K) + idx);
                const float2 xf = __bfloat1622float2(x2);
                acc[t] = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc[t]));
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < TILE_T; ++t) {
        if (t < T) {
            float v = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                Y[static_cast<size_t>(t) * N + row] = __float2bfloat16(v);
            }
        }
    }
    dflash2_detail::pdl_trigger();
}

// ============================================================================
// 3b. Lever M1-3 + Wave M4-3a/3b (`OPTC_MUSE_DFLASH_LIN_TC`): Blackwell `m16n8k16` BF16 TC
//     Linear for Small Batches (`T <= 32`, `K % 16 == 0`): `Y[T, N] = X[T, K] @ W[N, K]^T`
//     - Templated `TILE_M in {16, 32}`: reads `W` ONCE across all `T <= 32` draft tokens!
//       `TILE_M=16`: 17,408 B SMEM (4 CTAs/SM, zero regression at B=16).
//       `TILE_M=32`: 34,816 B SMEM (<= 48 KiB, 2 CTAs/SM, same HBM weight traffic as B=16!).
//     - Pre-PDL immutable `W` LDG.256 prefetch overlaps HBM fetch with upstream epilogue + early `pdl_trigger()`.
//     - Deterministic ascending-order 8-warp epilogue merge -> 10x CUDA Graph `diff_bits == 0`.
// ============================================================================
template <int TILE_M>
static __global__ __launch_bounds__(256, (TILE_M <= 16) ? 4 : 2)
void dflash2_bf16_linear_tc_kernel(
    const __nv_bfloat16* __restrict__ X, // [T, K] (16B aligned)
    const __nv_bfloat16* __restrict__ W, // [N, K] (32B aligned, K % 16 == 0)
    __nv_bfloat16*       __restrict__ Y, // [T, N]
    int T, int N, int K
) {
    static_assert(TILE_M == 16 || TILE_M == 32, "TILE_M must be 16 or 32");
    constexpr int kNumWarps  = 8;
    constexpr int kRowStride = 68; // 64 + 4 BF16 (136 B) -> 0 bank conflicts for LDS.64!
    constexpr int kPasses    = TILE_M / 4;

    const int tid  = threadIdx.x;
    const int wp   = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int g    = lane >> 2;  // 0..7 (output row offset within BN=8 tile)
    const int t4   = lane & 3;   // 0..3 (16-BF16 chunk within warp's BK=64 slice)
    const int n0   = static_cast<int>(blockIdx.x) * 8;
    if (n0 >= N) return;

    const int row_safe = (n0 + g < N) ? (n0 + g) : (N - 1);
    const __nv_bfloat16* w_row = W + static_cast<size_t>(row_safe) * K;

    __shared__ union {
        alignas(16) __nv_bfloat16 x[kNumWarps][TILE_M][kRowStride]; // 17,408 B (16) / 34,816 B (32)
        alignas(16) float         red[kNumWarps][TILE_M * 8];       // 4,096 B (16) / 8,192 B (32)
    } sh;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

    const int x_col_u4   = lane & 7;  // 0..7 -> cols 0, 8, ..., 56
    const int x_row_base = lane >> 3; // 0..3
    const int k_full_end = K & ~63;
    const int k_first    = wp * 64;

    // Pre-PDL: prefetch first immutable `W` 256-bit chunk while upstream activation producer finishes!
    dflash2_detail::u32x8_t wv_first{};
    if (k_first < k_full_end) {
        wv_first = dflash2_detail::ldg256_evict_first(w_row + k_first + t4 * 16);
    }

    // Wait for upstream activation producer (`X`) before reading `X`
    dflash2_detail::pdl_wait();

    // Main K-loop: 8 decoupled warps, stride = 512 K-elements, ZERO __syncthreads()!
    for (int k_warp = k_first; k_warp < k_full_end; k_warp += kNumWarps * 64) {
        // 1. Reuse pre-PDL W fetch on iter 0; issue LDG.256 FIRST on subsequent iters to overlap X staging!
        const dflash2_detail::u32x8_t wv = (k_warp == k_first)
            ? wv_first
            : dflash2_detail::ldg256_evict_first(w_row + k_warp + t4 * 16);

        // 2. Stage X[0..T-1, k_warp .. k_warp+63] into warp's private sh.x[wp][0..TILE_M-1][0..63]
        #pragma unroll
        for (int p = 0; p < kPasses; ++p) {
            const int r = x_row_base + p * 4;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (r < T) {
                xv = __ldg(reinterpret_cast<const uint4*>(
                    X + static_cast<size_t>(r) * K + k_warp + x_col_u4 * 8));
            }
            uint2* dst2 = reinterpret_cast<uint2*>(&sh.x[wp][r][x_col_u4 * 8]);
            dst2[0] = make_uint2(xv.x, xv.y);
            dst2[1] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();

        // 3. m16n8k16 BF16 MMAs using exact bijective K-order (LDS.64 on sh.x, zero shuffles!)
        const uint32_t wb[8] = {wv.x0, wv.x1, wv.x2, wv.x3, wv.x4, wv.x5, wv.x6, wv.x7};
        const int col_base = t4 * 16;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int col = col_base + ks * 4;
            const uint2 a_lo = *reinterpret_cast<const uint2*>(&sh.x[wp][g][col]);
            const uint2 a_hi = *reinterpret_cast<const uint2*>(&sh.x[wp][g + 8][col]);
            dflash2_detail::mma_m16n8k16_bf16(
                d0, d1, d2, d3,
                a_lo.x, a_hi.x, a_lo.y, a_hi.y,
                wb[ks * 2 + 0], wb[ks * 2 + 1]);
            if constexpr (TILE_M == 32) {
                const uint2 b_lo = *reinterpret_cast<const uint2*>(&sh.x[wp][g + 16][col]);
                const uint2 b_hi = *reinterpret_cast<const uint2*>(&sh.x[wp][g + 24][col]);
                dflash2_detail::mma_m16n8k16_bf16(
                    e0, e1, e2, e3,
                    b_lo.x, b_hi.x, b_lo.y, b_hi.y,
                    wb[ks * 2 + 0], wb[ks * 2 + 1]);
            }
        }
        __syncwarp();
    }

    // Optional tail when (K % 64) != 0 (handles any K multiple of 16 cleanly on warp 0)
    if (wp == 0 && k_full_end < K) {
        for (int k_sub = k_full_end; k_sub < K; k_sub += 16) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(w_row + k_sub + t4 * 2);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(w_row + k_sub + t4 * 2 + 8);
            const int r_lo = g;
            const int r_hi = g + 8;
            const uint32_t a0 = (r_lo < T)
                ? __ldg(reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r_lo) * K + k_sub + t4 * 2))
                : 0u;
            const uint32_t a2 = (r_lo < T)
                ? __ldg(reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r_lo) * K + k_sub + t4 * 2 + 8))
                : 0u;
            const uint32_t a1 = (r_hi < T)
                ? __ldg(reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r_hi) * K + k_sub + t4 * 2))
                : 0u;
            const uint32_t a3 = (r_hi < T)
                ? __ldg(reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r_hi) * K + k_sub + t4 * 2 + 8))
                : 0u;
            dflash2_detail::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            if constexpr (TILE_M == 32) {
                const int r2_lo = g + 16;
                const int r2_hi = g + 24;
                const uint32_t c0 = (r2_lo < T)
                    ? __ldg(reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r2_lo) * K + k_sub + t4 * 2))
                    : 0u;
                const uint32_t c2 = (r2_lo < T)
                    ? __ldg(reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r2_lo) * K + k_sub + t4 * 2 + 8))
                    : 0u;
                const uint32_t c1 = (r2_hi < T)
                    ? __ldg(reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r2_hi) * K + k_sub + t4 * 2))
                    : 0u;
                const uint32_t c3 = (r2_hi < T)
                    ? __ldg(reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r2_hi) * K + k_sub + t4 * 2 + 8))
                    : 0u;
                dflash2_detail::mma_m16n8k16_bf16(e0, e1, e2, e3, c0, c1, c2, c3, b0, b1);
            }
        }
    }

    // Deterministic ascending-order 8-warp reduction in aliased SMEM (`sh.red`)
    __syncthreads();
    sh.red[wp][g * 8 + t4 * 2 + 0]       = d0;
    sh.red[wp][g * 8 + t4 * 2 + 1]       = d1;
    sh.red[wp][(g + 8) * 8 + t4 * 2 + 0] = d2;
    sh.red[wp][(g + 8) * 8 + t4 * 2 + 1] = d3;
    if constexpr (TILE_M == 32) {
        sh.red[wp][(g + 16) * 8 + t4 * 2 + 0] = e0;
        sh.red[wp][(g + 16) * 8 + t4 * 2 + 1] = e1;
        sh.red[wp][(g + 24) * 8 + t4 * 2 + 0] = e2;
        sh.red[wp][(g + 24) * 8 + t4 * 2 + 1] = e3;
    }
    __syncthreads();
    dflash2_detail::pdl_trigger();

    if (tid < TILE_M * 8) {
        const int m     = tid >> 3; // 0..TILE_M-1
        const int n_loc = tid & 7;  // 0..7
        if (m < T && (n0 + n_loc) < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < kNumWarps; ++w) {
                sum += sh.red[w][tid];
            }
            Y[static_cast<size_t>(m) * N + (n0 + n_loc)] = __float2bfloat16(sum);
        }
    }
}

inline void launch_dflash2_bf16_linear_b16(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16*       Y,
    int T, int N, int K,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    const bool use_pdl = optc_muse_dflash_pdl();
    if (optc_muse_dflash_lin_tc() && T <= kDFlash2MaxBlockSize && (K & 15) == 0 &&
        ((reinterpret_cast<uintptr_t>(W) & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u)) {
        const int blocks = (N + 7) / 8;
        if (T <= 16) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(blocks), dim3(256), 0, stream,
                dflash2_bf16_linear_tc_kernel<16>, X, W, Y, T, N, K);
        } else {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(blocks), dim3(256), 0, stream,
                dflash2_bf16_linear_tc_kernel<32>, X, W, Y, T, N, K);
        }
        return;
    }
    if ((K & 1) == 0 && T <= kDFlash2MaxBlockSize) {
        const int blocks = (N + 3) / 4;
        if (T <= 4) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(blocks), dim3(128), 0, stream,
                dflash2_bf16_linear_small_t_kernel<4>, X, W, Y, T, N, K);
        } else if (T <= 8) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(blocks), dim3(128), 0, stream,
                dflash2_bf16_linear_small_t_kernel<8>, X, W, Y, T, N, K);
        } else if (T <= 16) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(blocks), dim3(128), 0, stream,
                dflash2_bf16_linear_small_t_kernel<16>, X, W, Y, T, N, K);
        } else {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(blocks), dim3(128), 0, stream,
                dflash2_bf16_linear_small_t_kernel<32>, X, W, Y, T, N, K);
        }
        return;
    }
    launch_bf16_dense_linear(X, W, Y, T, N, K, stream);
}

// ============================================================================
// 4. Exact K_conv-Tap Grouped Dynamic Causal Convolution (`attention_conv` & `mlp_conv`)
//    - Supports `conv_kernel_size = 2` (Muse, default, 100% bit-identical!) & `4` (Nano) + generic `K_conv >= 1`.
//    - `base_kernel`: [2 (side), K_conv (tap), H] BF16
//    - `delta`:       [B, 2 (side), K_conv (tap), G] BF16 (output of `kernel_projection(x_pre)`)
//    - `side = 0` (`prepare`), `side = 1` (`finish`)
//    - Verified tap order (Muse K=2 & Nano K=4): `tap = t` -> `b - t` (0 when `b < t`):
//      `out[b, c] = sum_{t=0..min(b, K_conv-1)} (base[side,t,c] + delta[b,side,t,c/G_sz]) * x[b-t,c]`
// ============================================================================
template <int CONV_K = 2>
static __global__ __launch_bounds__(128, 6)
void dflash2_grouped_conv_apply_vec_kernel(
    const __nv_bfloat16* __restrict__ X,           // [B, H] (16B aligned)
    const __nv_bfloat16* __restrict__ base_kernel, // [2, CONV_K, H] (16B aligned)
    const __nv_bfloat16* __restrict__ delta,       // [B, 2, CONV_K, G]
    __nv_bfloat16*       __restrict__ Y,           // [B, H] (16B aligned, must NOT alias X!)
    int B, int H, int conv_group_size, int side
) {
    static_assert(CONV_K == 2 || CONV_K == 4, "CONV_K must be 2 or 4");
    const int c_off = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    const int b     = static_cast<int>(blockIdx.y);
    if (b >= B || c_off >= H) return;

    const int G = H / conv_group_size;
    const int g = c_off / conv_group_size; // identical for all 8 channels when (conv_group_size & 7) == 0

    // Pre-PDL: prefetch immutable `base_kernel` tap 0 (and tap 1 for CONV_K==2) before waiting on dynamic `X`/`delta`!
    const uint4 b0_u4 = __ldg(reinterpret_cast<const uint4*>(base_kernel + (side * CONV_K + 0) * H + c_off));
    uint4 b1_u4 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (CONV_K == 2) {
        if (b >= 1) b1_u4 = __ldg(reinterpret_cast<const uint4*>(base_kernel + (side * CONV_K + 1) * H + c_off));
    }

    dflash2_detail::pdl_wait();

    const float d0 = __bfloat162float(__ldg(delta + ((b * 2 + side) * CONV_K + 0) * G + g));
    const uint4 x0_u4 = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(b) * H + c_off));

    float y_acc[8];
    {
        const auto* b0v = reinterpret_cast<const __nv_bfloat162*>(&b0_u4);
        const auto* x0v = reinterpret_cast<const __nv_bfloat162*>(&x0_u4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 b0f = __bfloat1622float2(b0v[p]);
            const float2 x0f = __bfloat1622float2(x0v[p]);
            y_acc[p * 2 + 0] = (b0f.x + d0) * x0f.x;
            y_acc[p * 2 + 1] = (b0f.y + d0) * x0f.y;
        }
    }

    if constexpr (CONV_K == 2) {
        if (b >= 1) {
            const float d1 = __bfloat162float(__ldg(delta + ((b * 2 + side) * 2 + 1) * G + g));
            const uint4 x1_u4 = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(b - 1) * H + c_off));
            const auto* b1v = reinterpret_cast<const __nv_bfloat162*>(&b1_u4);
            const auto* x1v = reinterpret_cast<const __nv_bfloat162*>(&x1_u4);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 b1f = __bfloat1622float2(b1v[p]);
                const float2 x1f = __bfloat1622float2(x1v[p]);
                y_acc[p * 2 + 0] = fmaf(b1f.x + d1, x1f.x, y_acc[p * 2 + 0]);
                y_acc[p * 2 + 1] = fmaf(b1f.y + d1, x1f.y, y_acc[p * 2 + 1]);
            }
        }
    } else {
        #pragma unroll
        for (int tap = 1; tap < CONV_K; ++tap) {
            if (b >= tap) {
                const uint4 bt_u4 = __ldg(reinterpret_cast<const uint4*>(base_kernel + (side * CONV_K + tap) * H + c_off));
                const float dt    = __bfloat162float(__ldg(delta + ((b * 2 + side) * CONV_K + tap) * G + g));
                const uint4 xt_u4 = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(b - tap) * H + c_off));
                const auto* btv = reinterpret_cast<const __nv_bfloat162*>(&bt_u4);
                const auto* xtv = reinterpret_cast<const __nv_bfloat162*>(&xt_u4);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 btf = __bfloat1622float2(btv[p]);
                    const float2 xtf = __bfloat1622float2(xtv[p]);
                    y_acc[p * 2 + 0] = fmaf(btf.x + dt, xtf.x, y_acc[p * 2 + 0]);
                    y_acc[p * 2 + 1] = fmaf(btf.y + dt, xtf.y, y_acc[p * 2 + 1]);
                }
            }
        }
    }

    uint4 out_u4;
    auto* ov = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        ov[p] = __floats2bfloat162_rn(y_acc[p * 2 + 0], y_acc[p * 2 + 1]);
    }

    dflash2_detail::pdl_trigger();
    *reinterpret_cast<uint4*>(Y + static_cast<size_t>(b) * H + c_off) = out_u4;
}

static __global__ __launch_bounds__(256, 4)
void dflash2_grouped_conv_apply_kernel(
    const __nv_bfloat16* __restrict__ X,           // [B, H]
    const __nv_bfloat16* __restrict__ base_kernel, // [2, K_conv, H]
    const __nv_bfloat16* __restrict__ delta,       // [B, 2, K_conv, G]
    __nv_bfloat16*       __restrict__ Y,           // [B, H] (must NOT alias X!)
    int B, int H, int conv_group_size, int side, int conv_kernel_size = 2
) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B || c >= H) return;

    const int G = H / conv_group_size;
    const int g = c / conv_group_size;

    // Pre-PDL: prefetch immutable `base_kernel` tap 0 before waiting on dynamic `X` / `delta`!
    const float base0 = __bfloat162float(__ldg(base_kernel + (side * conv_kernel_size + 0) * H + c));

    dflash2_detail::pdl_wait();

    const float delta0 = __bfloat162float(delta[((b * 2 + side) * conv_kernel_size + 0) * G + g]);
    float acc          = (base0 + delta0) * __bfloat162float(X[static_cast<size_t>(b) * H + c]);

    const int max_tap = (b + 1 < conv_kernel_size) ? (b + 1) : conv_kernel_size;
    for (int tap = 1; tap < max_tap; ++tap) {
        const float bt = __bfloat162float(__ldg(base_kernel + (side * conv_kernel_size + tap) * H + c));
        const float dt = __bfloat162float(delta[((b * 2 + side) * conv_kernel_size + tap) * G + g]);
        acc = fmaf(bt + dt, __bfloat162float(X[static_cast<size_t>(b - tap) * H + c]), acc);
    }
    dflash2_detail::pdl_trigger();
    Y[static_cast<size_t>(b) * H + c] = __float2bfloat16(acc);
}

inline void launch_dflash2_grouped_conv_apply(
    const __nv_bfloat16* X,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta,
    __nv_bfloat16*       Y,
    int B, int H, int conv_group_size, int side,
    cudaStream_t stream = nullptr,
    int conv_kernel_size = 2
) {
    if (B <= 0 || H <= 0 || conv_group_size <= 0 || conv_kernel_size <= 0) return;
    const bool vec_ok = (conv_kernel_size == 2 || conv_kernel_size == 4)
                     && ((H & 7) == 0) && ((conv_group_size & 7) == 0)
                     && ((reinterpret_cast<uintptr_t>(X)           & 15u) == 0u)
                     && ((reinterpret_cast<uintptr_t>(base_kernel) & 15u) == 0u)
                     && ((reinterpret_cast<uintptr_t>(Y)           & 15u) == 0u);
    if (vec_ok) {
        const int h8 = H >> 3;
        if (conv_kernel_size == 2) {
            dflash2_detail::launch_pdl(
                optc_muse_dflash_pdl(),
                dim3((h8 + 127) / 128, B), dim3(128), 0, stream,
                dflash2_grouped_conv_apply_vec_kernel<2>,
                X, base_kernel, delta, Y, B, H, conv_group_size, side);
        } else {
            dflash2_detail::launch_pdl(
                optc_muse_dflash_pdl(),
                dim3((h8 + 127) / 128, B), dim3(128), 0, stream,
                dflash2_grouped_conv_apply_vec_kernel<4>,
                X, base_kernel, delta, Y, B, H, conv_group_size, side);
        }
        return;
    }
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(),
        dim3((H + 255) / 256, B), dim3(256), 0, stream,
        dflash2_grouped_conv_apply_kernel,
        X, base_kernel, delta, Y, B, H, conv_group_size, side, conv_kernel_size);
}

// ============================================================================
// 4b. P1-2 Fused `grouped_conv_apply(side) + residual_add(H_res += conv) + rmsnorm_bf16_f32w`
//     Eliminates 2 kernel launches + intermediate conv_out & H_res HBM/L2 round-trips per sub-layer!
//     - Fast register-cached 1-pass vectorized `uint4` kernel for `H <= 8192, (H&7)==0, (G_sz&7)==0, K_conv in {2,4}`:
//       * `THREADS=256` (`H <= 4096`, e.g. `muse_mini` `H=512`, Flash-Next `H=2560`, Nano `H=3072`)
//       * `THREADS=512` (`4096 < H <= 8192`, e.g. Muse-Glimmer-30B `H=6656`, `G_sz=16`)
//       Each thread holds 2 x `uint4` (16 BF16) in registers -> ZERO re-reads of `X_in`/`H_res`, 0B spills!
//     - General fallback kernel handles arbitrary `H > 8192`, any `conv_kernel_size`, or unaligned pointers.
//     - NOTE: `X_norm_out` must NOT alias `X_in` when `B > 1` (CTA `b` reads `X_in[b-1..b-K+1]`).
//     - `norm_row_offset`: `0` for normal layers; `1` for final layer (`b=1..B-1 -> X_norm_out[0..B-2]`).
// ============================================================================
template <int THREADS, int CONV_K = 2>
static __global__ __launch_bounds__(THREADS, (THREADS <= 256) ? 4 : 2)
void dflash2_conv_res_norm_vec_bf16_kernel(
    const __nv_bfloat16* __restrict__ X_in,        // [B, H] (16B aligned)
    const __nv_bfloat16* __restrict__ base_kernel, // [2, CONV_K, H] (16B aligned)
    const __nv_bfloat16* __restrict__ delta,       // [B, 2, CONV_K, G]
    __nv_bfloat16*       __restrict__ H_res,       // [B, H] in-place residual (16B aligned)
    const float*         __restrict__ norm_w,      // optional [H] FP32 (16B aligned)
    __nv_bfloat16*       __restrict__ X_norm_out,  // optional [B - norm_row_offset, H] (16B aligned, != X_in)
    int B, int H, int conv_group_size, int side, float eps, int norm_row_offset
) {
    static_assert(CONV_K == 2 || CONV_K == 4, "CONV_K must be 2 or 4");
    constexpr int kWarps = THREADS / 32;
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x; // 0..THREADS-1
    const int wp  = tid >> 5;    // 0..kWarps-1
    const int ln  = tid & 31;    // 0..31
    if (b >= B) return;

    const int G = H / conv_group_size;
    const __nv_bfloat16* base0_ptr = base_kernel + static_cast<size_t>(side * CONV_K + 0) * H;
    const __nv_bfloat16* base1_ptr = base_kernel + static_cast<size_t>(side * CONV_K + 1) * H;
    const __nv_bfloat16* del0_ptr  = delta + static_cast<size_t>((b * 2 + side) * CONV_K + 0) * G;
    const __nv_bfloat16* del1_ptr  = delta + static_cast<size_t>((b * 2 + side) * CONV_K + 1) * G;

    // Pre-PDL: prefetch immutable `base_kernel` & `norm_w` chunks (2 x 8 = 16 channels/thread -> H <= THREADS * 16)
    const int c_off0 = tid * 8;
    const int c_off1 = (tid + THREADS) * 8;
    const bool has0  = (c_off0 < H);
    const bool has1  = (c_off1 < H);
    const bool do_norm = (norm_w != nullptr && X_norm_out != nullptr && b >= norm_row_offset);

    uint4 b0_0 = has0 ? __ldg(reinterpret_cast<const uint4*>(base0_ptr + c_off0)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 b0_1 = has1 ? __ldg(reinterpret_cast<const uint4*>(base0_ptr + c_off1)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 b1_0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 b1_1 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (CONV_K == 2) {
        if (has0 && b >= 1) b1_0 = __ldg(reinterpret_cast<const uint4*>(base1_ptr + c_off0));
        if (has1 && b >= 1) b1_1 = __ldg(reinterpret_cast<const uint4*>(base1_ptr + c_off1));
    }

    float4 w0a = make_float4(0.f, 0.f, 0.f, 0.f), w0b = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 w1a = make_float4(0.f, 0.f, 0.f, 0.f), w1b = make_float4(0.f, 0.f, 0.f, 0.f);
    if (do_norm) {
        if (has0) {
            w0a = __ldg(reinterpret_cast<const float4*>(norm_w + c_off0));
            w0b = __ldg(reinterpret_cast<const float4*>(norm_w + c_off0 + 4));
        }
        if (has1) {
            w1a = __ldg(reinterpret_cast<const float4*>(norm_w + c_off1));
            w1b = __ldg(reinterpret_cast<const float4*>(norm_w + c_off1 + 4));
        }
    }

    dflash2_detail::pdl_wait();

    const __nv_bfloat16* x_cur  = X_in  + static_cast<size_t>(b) * H;
    const __nv_bfloat16* x_prev = (b >= 1) ? (X_in + static_cast<size_t>(b - 1) * H) : nullptr;
    __nv_bfloat16*       h_cur  = H_res + static_cast<size_t>(b) * H;

    auto process_chunk8 = [&](int c_off, const uint4& b0_u4, const uint4& b1_u4,
                              uint4& out_h_u4, float& ss_acc) {
        const int g = c_off / conv_group_size; // exact for all 8 lanes when (conv_group_size & 7) == 0!
        const float d0 = __bfloat162float(__ldg(del0_ptr + g));
        const uint4 x0_u4 = __ldg(reinterpret_cast<const uint4*>(x_cur + c_off));

        float y_acc[8];
        {
            const auto* b0v = reinterpret_cast<const __nv_bfloat162*>(&b0_u4);
            const auto* x0v = reinterpret_cast<const __nv_bfloat162*>(&x0_u4);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 b0f = __bfloat1622float2(b0v[p]);
                const float2 x0f = __bfloat1622float2(x0v[p]);
                y_acc[p * 2 + 0] = (b0f.x + d0) * x0f.x;
                y_acc[p * 2 + 1] = (b0f.y + d0) * x0f.y;
            }
        }

        if constexpr (CONV_K == 2) {
            if (b >= 1) {
                const float d1    = __bfloat162float(__ldg(del1_ptr + g));
                const uint4 x1_u4 = __ldg(reinterpret_cast<const uint4*>(x_prev + c_off));
                const auto* b1v = reinterpret_cast<const __nv_bfloat162*>(&b1_u4);
                const auto* x1v = reinterpret_cast<const __nv_bfloat162*>(&x1_u4);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 b1f = __bfloat1622float2(b1v[p]);
                    const float2 x1f = __bfloat1622float2(x1v[p]);
                    y_acc[p * 2 + 0] = fmaf(b1f.x + d1, x1f.x, y_acc[p * 2 + 0]);
                    y_acc[p * 2 + 1] = fmaf(b1f.y + d1, x1f.y, y_acc[p * 2 + 1]);
                }
            }
        } else {
            #pragma unroll
            for (int tap = 1; tap < CONV_K; ++tap) {
                if (b >= tap) {
                    const uint4 bt_u4 = __ldg(reinterpret_cast<const uint4*>(
                        base_kernel + static_cast<size_t>(side * CONV_K + tap) * H + c_off));
                    const float dt = __bfloat162float(__ldg(
                        delta + static_cast<size_t>((b * 2 + side) * CONV_K + tap) * G + g));
                    const uint4 xt_u4 = __ldg(reinterpret_cast<const uint4*>(
                        X_in + static_cast<size_t>(b - tap) * H + c_off));
                    const auto* btv = reinterpret_cast<const __nv_bfloat162*>(&bt_u4);
                    const auto* xtv = reinterpret_cast<const __nv_bfloat162*>(&xt_u4);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 btf = __bfloat1622float2(btv[p]);
                        const float2 xtf = __bfloat1622float2(xtv[p]);
                        y_acc[p * 2 + 0] = fmaf(btf.x + dt, xtf.x, y_acc[p * 2 + 0]);
                        y_acc[p * 2 + 1] = fmaf(btf.y + dt, xtf.y, y_acc[p * 2 + 1]);
                    }
                }
            }
        }

        const uint4 hr_u4 = *reinterpret_cast<const uint4*>(h_cur + c_off);
        const auto* hrv   = reinterpret_cast<const __nv_bfloat162*>(&hr_u4);
        auto*       nhv   = reinterpret_cast<__nv_bfloat162*>(&out_h_u4);

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            // Match unfused BF16 rounding between conv -> residual_add -> rmsnorm
            const __nv_bfloat162 y_b2 = __floats2bfloat162_rn(y_acc[p * 2 + 0], y_acc[p * 2 + 1]);
            const float2 yf = __bfloat1622float2(y_b2);
            const float2 hf = __bfloat1622float2(hrv[p]);
            const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + yf.x, hf.y + yf.y);
            nhv[p] = nh;
            if (do_norm) {
                const float2 nf = __bfloat1622float2(nh);
                ss_acc = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, ss_acc));
            }
        }
        *reinterpret_cast<uint4*>(h_cur + c_off) = out_h_u4;
    };

    uint4 h_reg0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 h_reg1 = make_uint4(0u, 0u, 0u, 0u);
    float ss = 0.0f;
    if (has0) process_chunk8(c_off0, b0_0, b1_0, h_reg0, ss);
    if (has1) process_chunk8(c_off1, b0_1, b1_1, h_reg1, ss);

    if (do_norm) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, off);
        }
        __shared__ alignas(16) float sh_red[kWarps];
        if (ln == 0) sh_red[wp] = ss;
        __syncthreads();
        float tot = (ln < kWarps) ? sh_red[ln] : 0.0f;
        #pragma unroll
        for (int off = kWarps / 2; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, off);
        }
        tot = __shfl_sync(0xffffffffu, tot, 0);
        const float inv = rsqrtf(tot / static_cast<float>(H) + eps);

        dflash2_detail::pdl_trigger();

        __nv_bfloat16* x_out = X_norm_out + static_cast<size_t>(b - norm_row_offset) * H;
        auto emit_norm8 = [&](int c_off, const uint4& hr, const float4& wa, const float4& wb) {
            const auto* hv = reinterpret_cast<const __nv_bfloat162*>(&hr);
            uint4 xr;
            auto* xv = reinterpret_cast<__nv_bfloat162*>(&xr);
            const float2 f0 = __bfloat1622float2(hv[0]);
            const float2 f1 = __bfloat1622float2(hv[1]);
            const float2 f2 = __bfloat1622float2(hv[2]);
            const float2 f3 = __bfloat1622float2(hv[3]);
            xv[0] = __floats2bfloat162_rn(f0.x * inv * wa.x, f0.y * inv * wa.y);
            xv[1] = __floats2bfloat162_rn(f1.x * inv * wa.z, f1.y * inv * wa.w);
            xv[2] = __floats2bfloat162_rn(f2.x * inv * wb.x, f2.y * inv * wb.y);
            xv[3] = __floats2bfloat162_rn(f3.x * inv * wb.z, f3.y * inv * wb.w);
            *reinterpret_cast<uint4*>(x_out + c_off) = xr;
        };
        if (has0) emit_norm8(c_off0, h_reg0, w0a, w0b);
        if (has1) emit_norm8(c_off1, h_reg1, w1a, w1b);
    } else {
        dflash2_detail::pdl_trigger();
    }
}

static __global__ __launch_bounds__(256, 4)
void dflash2_conv_res_norm_generic_bf16_kernel(
    const __nv_bfloat16* __restrict__ X_in,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ delta,
    __nv_bfloat16*       __restrict__ H_res,
    const float*         __restrict__ norm_w,
    __nv_bfloat16*       __restrict__ X_norm_out,
    int B, int H, int conv_group_size, int side, float eps, int norm_row_offset, int conv_kernel_size = 2
) {
    constexpr int kWarps = 8;
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int wp  = tid >> 5;
    const int ln  = tid & 31;
    if (b >= B) return;

    dflash2_detail::pdl_wait();

    const int G = H / conv_group_size;
    const int max_tap = (b + 1 < conv_kernel_size) ? (b + 1) : conv_kernel_size;
    const bool do_norm = (norm_w != nullptr && X_norm_out != nullptr && b >= norm_row_offset);
    __nv_bfloat16* h_cur = H_res + static_cast<size_t>(b) * H;
    float ss = 0.0f;

    for (int c = tid; c < H; c += 256) {
        const int g = c / conv_group_size;
        const float k0 = __bfloat162float(base_kernel[(side * conv_kernel_size + 0) * H + c])
                       + __bfloat162float(delta[((b * 2 + side) * conv_kernel_size + 0) * G + g]);
        float acc = k0 * __bfloat162float(X_in[static_cast<size_t>(b) * H + c]);
        for (int tap = 1; tap < max_tap; ++tap) {
            const float kt = __bfloat162float(base_kernel[(side * conv_kernel_size + tap) * H + c])
                           + __bfloat162float(delta[((b * 2 + side) * conv_kernel_size + tap) * G + g]);
            acc = fmaf(kt, __bfloat162float(X_in[static_cast<size_t>(b - tap) * H + c]), acc);
        }
        const float y_bf16 = __bfloat162float(__float2bfloat16(acc));
        const __nv_bfloat16 nh = __float2bfloat16(__bfloat162float(h_cur[c]) + y_bf16);
        h_cur[c] = nh;
        if (do_norm) {
            const float nf = __bfloat162float(nh);
            ss = fmaf(nf, nf, ss);
        }
    }

    if (do_norm) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, off);
        }
        __shared__ alignas(16) float sh_red[kWarps];
        if (ln == 0) sh_red[wp] = ss;
        __syncthreads();
        float tot = (ln < kWarps) ? sh_red[ln] : 0.0f;
        #pragma unroll
        for (int off = kWarps / 2; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, off);
        }
        tot = __shfl_sync(0xffffffffu, tot, 0);
        const float inv = rsqrtf(tot / static_cast<float>(H) + eps);
        dflash2_detail::pdl_trigger();

        __nv_bfloat16* x_out = X_norm_out + static_cast<size_t>(b - norm_row_offset) * H;
        for (int c = tid; c < H; c += 256) {
            x_out[c] = __float2bfloat16(__bfloat162float(h_cur[c]) * inv * norm_w[c]);
        }
    } else {
        dflash2_detail::pdl_trigger();
    }
}

inline void launch_dflash2_conv_res_norm_bf16(
    const __nv_bfloat16* X_in,        // [B, H] sub-layer output (must NOT alias X_norm_out if B > 1)
    const __nv_bfloat16* base_kernel, // [2, K_conv, H]
    const __nv_bfloat16* delta,       // [B, 2, K_conv, G]
    __nv_bfloat16*       H_res,       // [B, H] in-place residual: H_res += conv(X_in)
    const float*         norm_w,      // optional [H] FP32 (nullptr -> skip RMSNorm)
    __nv_bfloat16*       X_norm_out,  // optional [B - norm_row_offset, H]
    int B, int H, int conv_group_size, int side, float eps,
    cudaStream_t stream = nullptr,
    int norm_row_offset = 0,
    int conv_kernel_size = 2
) {
    if (B <= 0 || H <= 0 || conv_group_size <= 0 || conv_kernel_size <= 0) return;
    const bool vec_ok = (conv_kernel_size == 2 || conv_kernel_size == 4)
                     && (H <= 8192) && ((H & 7) == 0) && ((conv_group_size & 7) == 0)
                     && ((reinterpret_cast<uintptr_t>(X_in)        & 15u) == 0u)
                     && ((reinterpret_cast<uintptr_t>(base_kernel) & 15u) == 0u)
                     && ((reinterpret_cast<uintptr_t>(H_res)       & 15u) == 0u)
                     && ((reinterpret_cast<uintptr_t>(norm_w)      & 15u) == 0u)
                     && ((reinterpret_cast<uintptr_t>(X_norm_out)  & 15u) == 0u);
    if (vec_ok) {
        if (H <= 4096) {
            if (conv_kernel_size == 2) {
                dflash2_detail::launch_pdl(
                    optc_muse_dflash_pdl(), dim3(B), dim3(256), 0, stream,
                    dflash2_conv_res_norm_vec_bf16_kernel<256, 2>,
                    X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
                    B, H, conv_group_size, side, eps, norm_row_offset);
            } else {
                dflash2_detail::launch_pdl(
                    optc_muse_dflash_pdl(), dim3(B), dim3(256), 0, stream,
                    dflash2_conv_res_norm_vec_bf16_kernel<256, 4>,
                    X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
                    B, H, conv_group_size, side, eps, norm_row_offset);
            }
        } else {
            if (conv_kernel_size == 2) {
                dflash2_detail::launch_pdl(
                    optc_muse_dflash_pdl(), dim3(B), dim3(512), 0, stream,
                    dflash2_conv_res_norm_vec_bf16_kernel<512, 2>,
                    X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
                    B, H, conv_group_size, side, eps, norm_row_offset);
            } else {
                dflash2_detail::launch_pdl(
                    optc_muse_dflash_pdl(), dim3(B), dim3(512), 0, stream,
                    dflash2_conv_res_norm_vec_bf16_kernel<512, 4>,
                    X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
                    B, H, conv_group_size, side, eps, norm_row_offset);
            }
        }
    } else {
        dflash2_detail::launch_pdl(
            optc_muse_dflash_pdl(), dim3(B), dim3(256), 0, stream,
            dflash2_conv_res_norm_generic_bf16_kernel,
            X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
            B, H, conv_group_size, side, eps, norm_row_offset, conv_kernel_size);
    }
}

// ============================================================================
// 5. Draft Block QKV Prep -> Vectorized Warp-Per-Head Weighted QK-Norm + Optional CTA-Shared NeoX RoPE
//    Input `QKV_block`: [B, (Hq + 2 * Hkv) * 128] BF16 (contiguous `[Q, K, V]`)
//    Computes `cos/sin[64]` ONCE per CTA (or skips RoPE when `apply_rope=false` for `no_rope_layers`) + PDL!
// ============================================================================
template <bool APPLY_ROPE = true>
static __global__ __launch_bounds__(128, 6)
void dflash2_qkv_prep_block_kernel(
    const __nv_bfloat16* __restrict__ QKV_block,    // [B, (Hq + 2*Hkv) * 128]
    const float*         __restrict__ q_norm_w,     // [128] FP32 (standard `w`)
    const float*         __restrict__ k_norm_w,     // [128] FP32 (standard `w`)
    const int32_t*       __restrict__ d_anchor_pos, // [1] anchor absolute position
    __nv_bfloat16*       __restrict__ Q_out,        // [B, Hq, 128]
    __nv_bfloat16*       __restrict__ K_out,        // [B, Hkv, 128]
    __nv_bfloat16*       __restrict__ V_out,        // [B, Hkv, 128]
    int B, int Hq, int Hkv, float rope_theta, float eps
) {
    constexpr int D = kDFlash2HeadDim;
    const int h_cta    = static_cast<int>(blockIdx.x);
    const int n_h_ctas = static_cast<int>(gridDim.x);
    const int b        = static_cast<int>(blockIdx.y);
    const int tid      = threadIdx.x; // 0..127
    const int wp       = tid >> 5;    // 0..3
    const int lane     = tid & 31;    // 0..31
    if (b >= B) return;

    __shared__ alignas(16) float sh_cos[64];
    __shared__ alignas(16) float sh_sin[64];
    __shared__ alignas(16) float sh_qn[D];
    __shared__ alignas(16) float sh_kn[D];

    // Pre-PDL: stage immutable norm weights & compute CTA-shared NeoX RoPE ONCE per CTA!
    sh_qn[tid] = __ldg(q_norm_w + tid);
    sh_kn[tid] = __ldg(k_norm_w + tid);
    if constexpr (APPLY_ROPE) {
        const int pos = __ldg(d_anchor_pos) + b;
        if (tid < 64) {
            float c, s;
            dflash2_detail::neox_rope_cos_sin_128(pos, tid, rope_theta, c, s);
            sh_cos[tid] = c;
            sh_sin[tid] = s;
        }
    }

    dflash2_detail::pdl_wait();
    __syncthreads();

    const int total_h    = Hq + Hkv;
    const size_t c_q     = static_cast<size_t>(Hq) * D;
    const size_t c_kv    = static_cast<size_t>(Hkv) * D;
    const size_t row_off = static_cast<size_t>(b) * (c_q + 2ULL * c_kv);

    const int p0 = lane * 2;
    const int p1 = p0 + 1;
    const float c0 = APPLY_ROPE ? sh_cos[p0] : 1.0f;
    const float s0 = APPLY_ROPE ? sh_sin[p0] : 0.0f;
    const float c1 = APPLY_ROPE ? sh_cos[p1] : 1.0f;
    const float s1 = APPLY_ROPE ? sh_sin[p1] : 0.0f;

    const int warp_gid = h_cta * 4 + wp;
    const int warp_str = n_h_ctas * 4;
    for (int head_gid = warp_gid; head_gid < total_h; head_gid += warp_str) {
        const bool is_q = (head_gid < Hq);
        const int h_idx = is_q ? head_gid : (head_gid - Hq);
        const __nv_bfloat16* src = is_q
            ? (QKV_block + row_off + static_cast<size_t>(h_idx) * D)
            : (QKV_block + row_off + c_q + static_cast<size_t>(h_idx) * D);
        const float* sw = is_q ? sh_qn : sh_kn;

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
        const float x0 = lo_f.x * inv * sw[p0];
        const float x1 = lo_f.y * inv * sw[p1];
        const float y0 = hi_f.x * inv * sw[64 + p0];
        const float y1 = hi_f.y * inv * sw[64 + p1];

        __nv_bfloat162 rot_lo, rot_hi;
        if constexpr (APPLY_ROPE) {
            rot_lo = __floats2bfloat162_rn(x0 * c0 - y0 * s0, x1 * c1 - y1 * s1);
            rot_hi = __floats2bfloat162_rn(y0 * c0 + x0 * s0, y1 * c1 + x1 * s1);
        } else {
            rot_lo = __floats2bfloat162_rn(x0, x1);
            rot_hi = __floats2bfloat162_rn(y0, y1);
        }

        if (is_q) {
            __nv_bfloat16* qd = Q_out + (static_cast<size_t>(b) * Hq + h_idx) * D;
            *reinterpret_cast<__nv_bfloat162*>(qd + p0)      = rot_lo;
            *reinterpret_cast<__nv_bfloat162*>(qd + 64 + p0) = rot_hi;
        } else {
            const size_t kv_dst = (static_cast<size_t>(b) * Hkv + h_idx) * D;
            *reinterpret_cast<__nv_bfloat162*>(K_out + kv_dst + p0)      = rot_lo;
            *reinterpret_cast<__nv_bfloat162*>(K_out + kv_dst + 64 + p0) = rot_hi;
            const __nv_bfloat16* v_src = QKV_block + row_off + c_q + c_kv + static_cast<size_t>(h_idx) * D;
            *reinterpret_cast<__nv_bfloat162*>(V_out + kv_dst + p0)      = *reinterpret_cast<const __nv_bfloat162*>(v_src + p0);
            *reinterpret_cast<__nv_bfloat162*>(V_out + kv_dst + 64 + p0) = *reinterpret_cast<const __nv_bfloat162*>(v_src + 64 + p0);
        }
    }
    dflash2_detail::pdl_trigger();
}

inline void launch_dflash2_qkv_prep_block(
    const __nv_bfloat16* QKV_block,
    const float*         q_norm_w,
    const float*         k_norm_w,
    const int32_t*       d_anchor_pos,
    __nv_bfloat16*       Q_out,
    __nv_bfloat16*       K_out,
    __nv_bfloat16*       V_out,
    int B, int Hq, int Hkv, float rope_theta, float eps,
    cudaStream_t stream = nullptr,
    bool apply_rope = true
) {
    if (B <= 0 || Hq <= 0 || Hkv <= 0) return;
    const int total_h = Hq + Hkv;
    const int max_h_ctas = (total_h + 3) / 4;
    const int target_h_ctas = (B <= 16) ? max_h_ctas : ((max_h_ctas + 1) / 2);
    const int h_ctas = (target_h_ctas > 0) ? target_h_ctas : 1;
    if (apply_rope) {
        dflash2_detail::launch_pdl(
            optc_muse_dflash_pdl(),
            dim3(h_ctas, B), dim3(128), 0, stream,
            dflash2_qkv_prep_block_kernel<true>,
            QKV_block, q_norm_w, k_norm_w, d_anchor_pos, Q_out, K_out, V_out, B, Hq, Hkv, rope_theta, eps);
    } else {
        dflash2_detail::launch_pdl(
            optc_muse_dflash_pdl(),
            dim3(h_ctas, B), dim3(128), 0, stream,
            dflash2_qkv_prep_block_kernel<false>,
            QKV_block, q_norm_w, k_norm_w, d_anchor_pos, Q_out, K_out, V_out, B, Hq, Hkv, rope_theta, eps);
    }
}

// ============================================================================
// 6a. Wave M2 Reference Scalar Non-Causal SWA-W Attention (Fallback when OPTC_MUSE_DFLASH_ATTN_M3=0)
//     - Scale = `1.0f / sqrtf(128.0f)` (NO 3.87, NO output gate!)
//     - Supports `rcap` (`ring_cap > 0 ? ring_cap : swa_window`), 0B spills/stack!
// ============================================================================
static __global__ __launch_bounds__(128, 6)
void dflash2_noncausal_swa_attn_kernel(
    const __nv_bfloat16* __restrict__ Q_block,     // [B, Hq, 128]
    const __nv_bfloat16* __restrict__ K_ctx_ring,  // [Hkv, rcap, 128]
    const __nv_bfloat16* __restrict__ V_ctx_ring,  // [Hkv, rcap, 128]
    const __nv_bfloat16* __restrict__ K_block,     // [B, Hkv, 128]
    const __nv_bfloat16* __restrict__ V_block,     // [B, Hkv, 128]
    __nv_bfloat16*       __restrict__ Out,         // [B, Hq, 128]
    const int32_t*       __restrict__ d_anchor_pos,// [1] verified context length (= anchor absolute pos)
    int B, int Hq, int Hkv, int swa_window, int rcap
) {
    const int hq   = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    const int tid  = threadIdx.x; // 0..127
    const int wp   = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    if (hq >= Hq || b >= B) return;

    const int gqa = Hq / Hkv;
    const int hkv = hq / gqa;
    const int d0  = lane * 4;
    constexpr float kScale = 0.08838834764831844f; // 1.0 / sqrt(128.0)

    dflash2_detail::pdl_wait();

    const int anchor_pos = *d_anchor_pos;
    const int q_pos      = anchor_pos + b;
    int ctx_beg          = q_pos - (swa_window - 1);
    if (ctx_beg < 0) ctx_beg = 0;
    if (ctx_beg > anchor_pos) ctx_beg = anchor_pos;
    const int ctx_cnt    = anchor_pos - ctx_beg;
    const int total_kv   = ctx_cnt + B; // [0..ctx_cnt-1] from ctx ring; [ctx_cnt..ctx_cnt+B-1] from draft block

    // Load Q[b, hq, d0..d0+3] into 4 registers
    const uint2 q_raw = __ldg(reinterpret_cast<const uint2*>(
        Q_block + (static_cast<size_t>(b) * Hq + hq) * kDFlash2HeadDim + d0));
    const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
    const float2 qf0 = __bfloat1622float2(qb[0]);
    const float2 qf1 = __bfloat1622float2(qb[1]);
    const float q0 = qf0.x, q1 = qf0.y, q2 = qf1.x, q3 = qf1.y;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const size_t ring_h_base = static_cast<size_t>(hkv) * rcap * kDFlash2HeadDim;
    for (int idx = wp; idx < total_kv; idx += 4) {
        const __nv_bfloat16* k_ptr;
        const __nv_bfloat16* v_ptr;
        if (idx < ctx_cnt) {
            const int p = ctx_beg + idx;
            const int slot = dflash2_detail::ring_slot_mod(p, rcap);
            const size_t off = ring_h_base + static_cast<size_t>(slot) * kDFlash2HeadDim + d0;
            k_ptr = K_ctx_ring + off;
            v_ptr = V_ctx_ring + off;
        } else {
            const int kb = idx - ctx_cnt;
            const size_t off = (static_cast<size_t>(kb) * Hkv + hkv) * kDFlash2HeadDim + d0;
            k_ptr = K_block + off;
            v_ptr = V_block + off;
        }

        const uint2 k_raw = __ldg(reinterpret_cast<const uint2*>(k_ptr));
        const uint2 v_raw = __ldg(reinterpret_cast<const uint2*>(v_ptr));
        const auto* kb_v = reinterpret_cast<const __nv_bfloat162*>(&k_raw);
        const auto* vb_v = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
        const float2 kf0 = __bfloat1622float2(kb_v[0]);
        const float2 kf1 = __bfloat1622float2(kb_v[1]);
        const float2 vf0 = __bfloat1622float2(vb_v[0]);
        const float2 vf1 = __bfloat1622float2(vb_v[1]);

        float dot = fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const float sc = dot * kScale;
        const float new_m = fmaxf(m_w, sc);
        const float alpha = (l_w > 0.0f) ? expf(m_w - new_m) : 0.0f;
        const float beta  = expf(sc - new_m);
        o0 = fmaf(o0, alpha, beta * vf0.x);
        o1 = fmaf(o1, alpha, beta * vf0.y);
        o2 = fmaf(o2, alpha, beta * vf1.x);
        o3 = fmaf(o3, alpha, beta * vf1.y);
        l_w = fmaf(l_w, alpha, beta);
        m_w = new_m;
    }

    // Deterministic fixed-order merge across 4 warps in SMEM (2,080 B total)
    __shared__ alignas(16) float sh_m[4];
    __shared__ alignas(16) float sh_l[4];
    __shared__ alignas(16) float sh_o[4][128];
    if (lane == 0) {
        sh_m[wp] = m_w;
        sh_l[wp] = l_w;
    }
    sh_o[wp][d0 + 0] = o0;
    sh_o[wp][d0 + 1] = o1;
    sh_o[wp][d0 + 2] = o2;
    sh_o[wp][d0 + 3] = o3;
    __syncthreads();

    float gm = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sh_l[w] > 0.0f) gm = fmaxf(gm, sh_m[w]);
    }
    float gl = 0.0f;
    float go = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sh_l[w] > 0.0f) {
            const float scale_w = expf(sh_m[w] - gm);
            gl = fmaf(sh_l[w], scale_w, gl);
            go = fmaf(sh_o[w][tid], scale_w, go);
        }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    dflash2_detail::pdl_trigger();
    Out[(static_cast<size_t>(b) * Hq + hq) * kDFlash2HeadDim + tid] = __float2bfloat16(go * inv_l);
}

// ============================================================================
// 6b. P0-2b (`OPTC_MUSE_DFLASH_ATTN_M3=1`): KV-Shared Split-KV `m16n8k16` BF16 TC
//     Non-Causal SWA-W Attention over `[cached_ctx_KV, draft_block_KV]`!
//     - `BM = 64` (4 warps x 16 Q-rows): at Muse Drafter (`32Q/8KV, gqa=4, B=16`),
//       ALL `4 * 16 = 64` queries per KV head fit in ONE CTA -> `64x` KV HBM traffic win!
//     - `BKV = 32`, `STAGES = 2` (`cp.async.cg.L2::256B`), static SMEM = EXACTLY `48.0 KiB` (`49,152 B`).
//     - `S_SPLITS = 16` (`128` CTAs on RTX 5090) for `swa_window > 128`; `S_SPLITS = 1` for `W <= 128`.
//     - Exact per-row non-causal SWA-W mask `idx >= (ctx_beg_row - ctx_beg_cta)` + division-free ring wrap!
//     - Deterministic ascending Split-KV reduce with Blackwell PDL (`10x` Graph `diff_bits == 0`).
// ============================================================================
template <int S_SPLITS>
static __global__ __launch_bounds__(128, 2)
void dflash2_noncausal_swa_attn_m3_split_kernel(
    const __nv_bfloat16* __restrict__ Q_block,     // [B, Hq, 128]
    const __nv_bfloat16* __restrict__ K_ctx_ring,  // [Hkv, rcap, 128]
    const __nv_bfloat16* __restrict__ V_ctx_ring,  // [Hkv, rcap, 128]
    const __nv_bfloat16* __restrict__ K_block,     // [B, Hkv, 128]
    const __nv_bfloat16* __restrict__ V_block,     // [B, Hkv, 128]
    __nv_bfloat16*       __restrict__ Out,         // [B, Hq, 128] (used when S_SPLITS == 1)
    float*               __restrict__ part_m,      // [B, Hq, S_SPLITS] (nullptr -> internal L2 scratch)
    float*               __restrict__ part_l,      // [B, Hq, S_SPLITS]
    float*               __restrict__ part_o,      // [B, Hq, S_SPLITS, 128]
    const int32_t*       __restrict__ d_anchor_pos,// [1]
    int B, int Hq, int Hkv, int swa_window, int rcap
) {
    constexpr int D            = kDFlash2HeadDim;
    constexpr int kWarps       = 4;
    constexpr int BKV          = 32;
    constexpr float kScaleLog2E = 0.08838834764831844f * 1.44269504088896340736f; // (1/sqrt(128)) * log2(e)
    constexpr float kLn2        = 0.69314718055994530942f;

    const int gqa     = Hq / Hkv;
    const int total_q = B * gqa;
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

    float* pm = (part_m != nullptr) ? part_m : dflash2_detail::g_dflash2_swa_part_m;
    float* pl = (part_l != nullptr) ? part_l : dflash2_detail::g_dflash2_swa_part_l;
    float* po = (part_o != nullptr) ? part_o : dflash2_detail::g_dflash2_swa_part_o;

    dflash2_detail::pdl_wait();

    const int anchor_pos   = __ldg(d_anchor_pos);
    const int b_first      = q_base / gqa;
    int ctx_beg_cta        = anchor_pos + b_first - (swa_window - 1);
    if (ctx_beg_cta < 0) ctx_beg_cta = 0;
    if (ctx_beg_cta > anchor_pos) ctx_beg_cta = anchor_pos;
    const int ctx_cnt_cta  = anchor_pos - ctx_beg_cta;
    const int total_kv_cta = ctx_cnt_cta + B;
    const int total_tiles  = (total_kv_cta + BKV - 1) / BKV;

    int tile_beg = 0;
    int tile_cnt = total_tiles;
    if constexpr (S_SPLITS > 1) {
        const int base_t = total_tiles / S_SPLITS;
        const int rem_t  = total_tiles - base_t * S_SPLITS;
        tile_beg = split * base_t + min(split, rem_t);
        tile_cnt = base_t + ((split < rem_t) ? 1 : 0);
    }

    // Fast exit for empty splits (short context with S_SPLITS=16)
    if (tile_cnt <= 0) {
        if constexpr (S_SPLITS > 1) {
            if (lane < 16) {
                const int q_idx = q_base + wp * 16 + lane;
                if (q_idx < total_q) {
                    const int qb = q_idx / gqa;
                    const int lq = q_idx - qb * gqa;
                    const int hq = hkv * gqa + lq;
                    const size_t sp_idx = (static_cast<size_t>(qb) * Hq + hq) * S_SPLITS + split;
                    pm[sp_idx] = -1e30f;
                    pl[sp_idx] = 0.0f;
                }
            }
            dflash2_detail::pdl_trigger();
        } else {
            for (int r = 0; r < 16; ++r) {
                const int q_idx = q_base + wp * 16 + r;
                if (q_idx < total_q) {
                    const int qb = q_idx / gqa;
                    const int lq = q_idx - qb * gqa;
                    const int hq = hkv * gqa + lq;
                    *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qb) * Hq + hq) * D + lane * 4) = make_uint2(0u, 0u);
                }
            }
            dflash2_detail::pdl_trigger();
        }
        return;
    }

    const int ld_c8 = tid & 15; // 0..15 (16B chunk)
    const int ld_r0 = tid >> 4; // 0..7

    auto issue_kv_tile = [&](int stage, int tile_idx0, int slot_base) {
        const int tile_n = min(BKV, total_kv_cta - tile_idx0);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int tk = p * 8 + ld_r0;
            const bool valid = (tk < tile_n);
            const __nv_bfloat16* k_src = K_block;
            const __nv_bfloat16* v_src = V_block;
            if (valid) {
                const int idx = tile_idx0 + tk;
                if (idx < ctx_cnt_cta) {
                    int slot = slot_base + tk;
                    if (rcap >= BKV) {
                        if (slot >= rcap) slot -= rcap;
                    } else {
                        slot %= rcap;
                    }
                    const size_t off = (static_cast<size_t>(hkv) * rcap + slot) * D + ld_c8 * 8;
                    k_src = K_ctx_ring + off;
                    v_src = V_ctx_ring + off;
                } else {
                    const int kb = idx - ctx_cnt_cta;
                    const size_t off = (static_cast<size_t>(kb) * Hkv + hkv) * D + ld_c8 * 8;
                    k_src = K_block + off;
                    v_src = V_block + off;
                }
            }
            const int swz_c = dflash2_detail::swz128_chunk(tk, ld_c8);
            dflash2_detail::cp_async_cg_16_pred(&sh.kv.k[stage][tk][swz_c], k_src, valid ? 16 : 0);
            dflash2_detail::cp_async_cg_16_pred(&sh.kv.v[stage][tk][swz_c], v_src, valid ? 16 : 0);
        }
        dflash2_detail::cp_async_commit();
    };

    // 1. Issue tile 0 cp.async FIRST to overlap HBM latency with Q staging!
    int cur_tile_idx0 = tile_beg * BKV;
    int cur_slot      = dflash2_detail::ring_slot_mod(ctx_beg_cta + cur_tile_idx0, rcap);
    issue_kv_tile(0, cur_tile_idx0, cur_slot);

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
                const int qb = q_idx / gqa;
                const int lq = q_idx - qb * gqa;
                const int hq = hkv * gqa + lq;
                qv = __ldg(reinterpret_cast<const uint4*>(
                    Q_block + (static_cast<size_t>(qb) * Hq + hq) * D + c8 * 8));
            }
            *reinterpret_cast<uint4*>(&sh_q[wp][r][dflash2_detail::swz128_chunk(r, c8)]) = qv;
        }
    }

    // Per-lane exact non-causal SWA-W lower bound `min_valid_idx = ctx_beg(b) - ctx_beg_cta`
    const int q_idx_lo = q_base + wp * 16 + g;
    const int q_idx_hi = q_idx_lo + 8;
    int min_idx_lo = 0x3fffffff;
    int min_idx_hi = 0x3fffffff;
    if (q_idx_lo < total_q) {
        const int b_lo = q_idx_lo / gqa;
        int cb = anchor_pos + b_lo - (swa_window - 1);
        if (cb < 0) cb = 0;
        if (cb > anchor_pos) cb = anchor_pos;
        min_idx_lo = cb - ctx_beg_cta;
    }
    if (q_idx_hi < total_q) {
        const int b_hi = q_idx_hi / gqa;
        int cb = anchor_pos + b_hi - (swa_window - 1);
        if (cb < 0) cb = 0;
        if (cb > anchor_pos) cb = anchor_pos;
        min_idx_hi = cb - ctx_beg_cta;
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
        const int tile_idx0 = cur_tile_idx0;
        const int tile_n    = min(BKV, total_kv_cta - tile_idx0);

        if (it + 1 < tile_cnt) {
            const int nxt_stage = cur_stage ^ 1;
            const int nxt_idx0  = tile_idx0 + BKV;
            int nxt_slot        = cur_slot + BKV;
            if (rcap >= BKV) {
                if (nxt_slot >= rcap) nxt_slot -= rcap;
            } else {
                nxt_slot %= rcap;
            }
            issue_kv_tile(nxt_stage, nxt_idx0, nxt_slot);
            cur_tile_idx0 = nxt_idx0;
            cur_slot      = nxt_slot;
            dflash2_detail::cp_async_wait<1>();
        } else {
            dflash2_detail::cp_async_wait<0>();
        }
        __syncthreads();

        // S[16, 32] = Q[16, 128] @ K[32, 128]^T
        float s[4][4] = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh_q[wp][rq][dflash2_detail::swz128_chunk(rq, kd * 2 + cq_h)]));
            dflash2_detail::ldmatrix_x4_bf16(a0, a1, a2, a3, aq);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                const int r_k = nt * 8 + rk;
                const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.k[cur_stage][r_k][dflash2_detail::swz128_chunk(r_k, kd * 2 + ck_h)]));
                dflash2_detail::ldmatrix_x2_bf16(b0, b1, ak);
                dflash2_detail::mma_m16n8k16_bf16(
                    s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        // Exact non-causal SWA-W mask + fast exp2f online softmax
        // Interior tiles (`tile_n == BKV && tile_idx0 >= min_idx_hi`, ~95% of tiles at pos=2048)
        // skip all 32 per-element mask branches!
        const bool full_valid = (tile_n == BKV) && (tile_idx0 >= min_idx_hi);
        float mt_lo = -1e30f;
        float mt_hi = -1e30f;
        if (full_valid) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] *= kScaleLog2E;
                s[nt][1] *= kScaleLog2E;
                s[nt][2] *= kScaleLog2E;
                s[nt][3] *= kScaleLog2E;
                mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tk0  = nt * 8 + t4 * 2;
                const int tk1  = tk0 + 1;
                const int idx0 = tile_idx0 + tk0;
                const int idx1 = tile_idx0 + tk1;
                const bool v0_lo = (tk0 < tile_n) && (idx0 >= min_idx_lo);
                const bool v1_lo = (tk1 < tile_n) && (idx1 >= min_idx_lo);
                const bool v0_hi = (tk0 < tile_n) && (idx0 >= min_idx_hi);
                const bool v1_hi = (tk1 < tile_n) && (idx1 >= min_idx_hi);
                s[nt][0] = v0_lo ? (s[nt][0] * kScaleLog2E) : -1e30f;
                s[nt][1] = v1_lo ? (s[nt][1] * kScaleLog2E) : -1e30f;
                s[nt][2] = v0_hi ? (s[nt][2] * kScaleLog2E) : -1e30f;
                s[nt][3] = v1_hi ? (s[nt][3] * kScaleLog2E) : -1e30f;
                mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
            }
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

        const bool any_lo = full_valid || (mt_lo > -1e29f);
        const bool any_hi = full_valid || (mt_hi > -1e29f);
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
        if (full_valid) {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int n0 = ks * 2;
                const int n1 = n0 + 1;
                const float p00 = exp2f(s[n0][0] - mn_lo);
                const float p01 = exp2f(s[n0][1] - mn_lo);
                const float p10 = exp2f(s[n1][0] - mn_lo);
                const float p11 = exp2f(s[n1][1] - mn_lo);
                ps_lo += (p00 + p01) + (p10 + p11);

                const float p02 = exp2f(s[n0][2] - mn_hi);
                const float p03 = exp2f(s[n0][3] - mn_hi);
                const float p12 = exp2f(s[n1][2] - mn_hi);
                const float p13 = exp2f(s[n1][3] - mn_hi);
                ps_hi += (p02 + p03) + (p12 + p13);

                pa[ks][0] = dflash2_detail::pack_f2_bf162_u32(p00, p01);
                pa[ks][1] = dflash2_detail::pack_f2_bf162_u32(p02, p03);
                pa[ks][2] = dflash2_detail::pack_f2_bf162_u32(p10, p11);
                pa[ks][3] = dflash2_detail::pack_f2_bf162_u32(p12, p13);
            }
        } else {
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

                pa[ks][0] = dflash2_detail::pack_f2_bf162_u32(p00, p01);
                pa[ks][1] = dflash2_detail::pack_f2_bf162_u32(p02, p03);
                pa[ks][2] = dflash2_detail::pack_f2_bf162_u32(p10, p11);
                pa[ks][3] = dflash2_detail::pack_f2_bf162_u32(p12, p13);
            }
        }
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
                    &sh.kv.v[cur_stage][r_v][dflash2_detail::swz128_chunk(r_v, dt)]));
                dflash2_detail::ldmatrix_x2_trans_bf16(vb0, vb1, av);
                dflash2_detail::mma_m16n8k16_bf16(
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
    dflash2_detail::pdl_trigger();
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

        const int qb = q_idx / gqa;
        const int lq = q_idx - qb * gqa;
        const int hq = hkv * gqa + lq;

        if constexpr (S_SPLITS == 1) {
            const float inv_l = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
            const float4 ov = *reinterpret_cast<const float4*>(&sh.ep[wp][r][lane * 4]);
            uint2 out_raw;
            auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
            ob[0] = __floats2bfloat162_rn(ov.x * inv_l, ov.y * inv_l);
            ob[1] = __floats2bfloat162_rn(ov.z * inv_l, ov.w * inv_l);
            *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qb) * Hq + hq) * D + lane * 4) = out_raw;
        } else {
            const size_t sp_idx = (static_cast<size_t>(qb) * Hq + hq) * S_SPLITS + split;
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
}

template <int S_SPLITS>
static __global__ __launch_bounds__(128, 6)
void dflash2_noncausal_swa_attn_m3_reduce_kernel(
    const float*   __restrict__ part_m, // [B, Hq, S_SPLITS] (nullptr -> internal L2 scratch)
    const float*   __restrict__ part_l, // [B, Hq, S_SPLITS]
    const float*   __restrict__ part_o, // [B, Hq, S_SPLITS, 128]
    __nv_bfloat16* __restrict__ Out,    // [B, Hq, 128]
    int B, int Hq
) {
    constexpr int D = kDFlash2HeadDim;
    const int wp   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hq   = static_cast<int>(blockIdx.x) * 4 + wp;
    const int b    = static_cast<int>(blockIdx.y);
    if (hq >= Hq || b >= B) return;

    const float* pm = (part_m != nullptr) ? part_m : dflash2_detail::g_dflash2_swa_part_m;
    const float* pl = (part_l != nullptr) ? part_l : dflash2_detail::g_dflash2_swa_part_l;
    const float* po = (part_o != nullptr) ? part_o : dflash2_detail::g_dflash2_swa_part_o;

    dflash2_detail::pdl_wait();

    const size_t base_ml = (static_cast<size_t>(b) * Hq + hq) * S_SPLITS;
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
    uint2 out_raw;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    ob[0] = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
    ob[1] = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
    dflash2_detail::pdl_trigger();
    *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(b) * Hq + hq) * D + lane * 4) = out_raw;
}

inline void launch_dflash2_noncausal_swa_attn(
    const __nv_bfloat16* Q_block,
    const __nv_bfloat16* K_ctx_ring,
    const __nv_bfloat16* V_ctx_ring,
    const __nv_bfloat16* K_block,
    const __nv_bfloat16* V_block,
    __nv_bfloat16*       Out,
    const int32_t*       d_anchor_pos,
    int B, int Hq, int Hkv, int swa_window,
    cudaStream_t stream = nullptr,
    int ring_cap = 0,
    float* part_m = nullptr,
    float* part_l = nullptr,
    float* part_o = nullptr,
    int max_splits = 0
) {
    if (B <= 0 || Hq <= 0 || Hkv <= 0 || swa_window <= 0) return;
    const int rcap = (ring_cap > 0) ? ring_cap : swa_window;
    const bool m3_aligned = ((Hq % Hkv) == 0)
                         && ((reinterpret_cast<uintptr_t>(Q_block)    & 15u) == 0u)
                         && ((reinterpret_cast<uintptr_t>(K_ctx_ring) & 15u) == 0u)
                         && ((reinterpret_cast<uintptr_t>(V_ctx_ring) & 15u) == 0u)
                         && ((reinterpret_cast<uintptr_t>(K_block)    & 15u) == 0u)
                         && ((reinterpret_cast<uintptr_t>(V_block)    & 15u) == 0u)
                         && ((reinterpret_cast<uintptr_t>(Out)        &  7u) == 0u);

    if (optc_muse_dflash_attn_m3() && m3_aligned) {
        const int gqa     = Hq / Hkv;
        const int q_tiles = (B * gqa + 63) / 64;
        const bool use_pdl = optc_muse_dflash_pdl();

        if (swa_window <= 128) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(q_tiles, 1, Hkv), dim3(128), 0, stream,
                dflash2_noncausal_swa_attn_m3_split_kernel<1>,
                Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, Out,
                nullptr, nullptr, nullptr, d_anchor_pos, B, Hq, Hkv, swa_window, rcap);
            return;
        }

        const bool has_ext_16 = (part_m != nullptr && part_l != nullptr && part_o != nullptr && max_splits >= 16);
        const bool has_int_16 = (B <= kDFlash2MaxBlockSize && Hq <= kDFlash2AttnM3MaxHq);
        const bool has_ext_8  = (part_m != nullptr && part_l != nullptr && part_o != nullptr && max_splits >= 8);
        const bool prefer_s8  = (q_tiles >= 2) && (has_ext_8 || has_int_16);

        if (prefer_s8) {
            float* pm = has_ext_8 ? part_m : nullptr;
            float* pl = has_ext_8 ? part_l : nullptr;
            float* po = has_ext_8 ? part_o : nullptr;
            dflash2_detail::launch_pdl(
                use_pdl, dim3(q_tiles, 8, Hkv), dim3(128), 0, stream,
                dflash2_noncausal_swa_attn_m3_split_kernel<8>,
                Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, nullptr,
                pm, pl, po, d_anchor_pos, B, Hq, Hkv, swa_window, rcap);
            dflash2_detail::launch_pdl(
                use_pdl, dim3((Hq + 3) / 4, B), dim3(128), 0, stream,
                dflash2_noncausal_swa_attn_m3_reduce_kernel<8>,
                pm, pl, po, Out, B, Hq);
            return;
        }
        if (has_ext_16 || has_int_16) {
            float* pm = has_ext_16 ? part_m : nullptr;
            float* pl = has_ext_16 ? part_l : nullptr;
            float* po = has_ext_16 ? part_o : nullptr;
            dflash2_detail::launch_pdl(
                use_pdl, dim3(q_tiles, 16, Hkv), dim3(128), 0, stream,
                dflash2_noncausal_swa_attn_m3_split_kernel<16>,
                Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, nullptr,
                pm, pl, po, d_anchor_pos, B, Hq, Hkv, swa_window, rcap);
            dflash2_detail::launch_pdl(
                use_pdl, dim3((Hq + 3) / 4, B), dim3(128), 0, stream,
                dflash2_noncausal_swa_attn_m3_reduce_kernel<16>,
                pm, pl, po, Out, B, Hq);
            return;
        }
        if (has_ext_8) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(q_tiles, 8, Hkv), dim3(128), 0, stream,
                dflash2_noncausal_swa_attn_m3_split_kernel<8>,
                Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, nullptr,
                part_m, part_l, part_o, d_anchor_pos, B, Hq, Hkv, swa_window, rcap);
            dflash2_detail::launch_pdl(
                use_pdl, dim3((Hq + 3) / 4, B), dim3(128), 0, stream,
                dflash2_noncausal_swa_attn_m3_reduce_kernel<8>,
                part_m, part_l, part_o, Out, B, Hq);
            return;
        }
        dflash2_detail::launch_pdl(
            use_pdl, dim3(q_tiles, 1, Hkv), dim3(128), 0, stream,
            dflash2_noncausal_swa_attn_m3_split_kernel<1>,
            Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, Out,
            nullptr, nullptr, nullptr, d_anchor_pos, B, Hq, Hkv, swa_window, rcap);
        return;
    }

    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), dim3(Hq, B), dim3(128), 0, stream,
        dflash2_noncausal_swa_attn_kernel,
        Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, Out, d_anchor_pos, B, Hq, Hkv, swa_window, rcap);
}

// ============================================================================
// 7. Residual Add `H += X` in BF16 (FP32 accumulation) + PDL
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void dflash2_add_residual_bf16_kernel(
    __nv_bfloat16*       __restrict__ H,
    const __nv_bfloat16* __restrict__ X,
    int n_elems
) {
    const int idx2 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    dflash2_detail::pdl_wait();
    if (idx2 * 2 + 1 < n_elems) {
        auto* h2 = reinterpret_cast<__nv_bfloat162*>(H);
        const auto* x2 = reinterpret_cast<const __nv_bfloat162*>(X);
        const float2 hf = __bfloat1622float2(h2[idx2]);
        const float2 xf = __bfloat1622float2(x2[idx2]);
        h2[idx2] = __floats2bfloat162_rn(hf.x + xf.x, hf.y + xf.y);
    } else if (idx2 * 2 < n_elems) {
        const int i = idx2 * 2;
        H[i] = __float2bfloat16(__bfloat162float(H[i]) + __bfloat162float(X[i]));
    }
    dflash2_detail::pdl_trigger();
}

inline void launch_dflash2_add_residual_bf16(
    __nv_bfloat16* H, const __nv_bfloat16* X, int n_elems, cudaStream_t stream = nullptr
) {
    if (n_elems <= 0) return;
    const int n2 = (n_elems + 1) / 2;
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), dim3((n2 + 255) / 256), dim3(256), 0, stream,
        dflash2_add_residual_bf16_kernel, H, X, n_elems);
}

// ============================================================================
// 8. Bilinear CandidateSelector (`top-K` Unary Extraction + Vectorized SMEM-Cached Path Walk)
//    - Stage 1 + Stage 2 extract exact global sorted top-K (`K <= 16`, `V <= 262,144`) from
//      raw shared `lm_head` unary logits (`scale = 1.0`, NO softcap!) with 0B stack frame!
//    - Walk computes exact `#170` Lock #2 bilinear edge score (NO 1/sqrt(R) scaling):
//      `edge[s, prev, c] = unary[s, c] + sum_r(pred_cb[prev, r] * z[s, r] * succ_cb[cand[s,c], r])`
//      Caching `pv * zv` ONCE in SMEM (`alignas(16) float sh_pz[1024]`) eliminates 16x redundant
//      reloads of `pred_cb`/`Z_proj`, while vectorized `uint4` loads on `succ_cb` cut walk latency!
// ============================================================================
template <int MAX_K = kDFlash2MaxTopK>
static __global__ __launch_bounds__(256, 4)
void dflash2_topk_unary_stage1_kernel(
    const float* __restrict__ Logits,  // [S, V] raw unary FP32 logits
    float*       __restrict__ blk_val, // [S, 256, MAX_K]
    int32_t*     __restrict__ blk_idx, // [S, 256, MAX_K]
    int V, int K_sel
) {
    const int s   = static_cast<int>(blockIdx.y);
    const int b   = static_cast<int>(blockIdx.x); // 0..255
    const int tid = threadIdx.x; // 0..255
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    dflash2_detail::pdl_wait();

    const float* row = Logits + static_cast<size_t>(s) * V;
    const size_t out_base = (static_cast<size_t>(s) * kDFlash2TopKBlocks + b) * MAX_K;

    int32_t i0 = b * 256 + tid;
    int32_t i1 = i0 + 65536;
    int32_t i2 = i0 + 131072;
    int32_t i3 = i0 + 196608;
    float v0 = (i0 < V) ? row[i0] : -1e30f;
    float v1 = (i1 < V) ? row[i1] : -1e30f;
    float v2 = (i2 < V) ? row[i2] : -1e30f;
    float v3 = (i3 < V) ? row[i3] : -1e30f;
    if (i0 >= V) i0 = 0x7fffffff;
    if (i1 >= V) i1 = 0x7fffffff;
    if (i2 >= V) i2 = 0x7fffffff;
    if (i3 >= V) i3 = 0x7fffffff;

    __shared__ alignas(16) float   sh_v[8];
    __shared__ alignas(16) int32_t sh_i[8];
    __shared__ alignas(16) int32_t sh_win_i;

    for (int k = 0; k < K_sel; ++k) {
        float   bv = v0;
        int32_t bi = i0;
        if (dflash2_detail::better_pair(v1, i1, bv, bi)) { bv = v1; bi = i1; }
        if (dflash2_detail::better_pair(v2, i2, bv, bi)) { bv = v2; bi = i2; }
        if (dflash2_detail::better_pair(v3, i3, bv, bi)) { bv = v3; bi = i3; }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (dflash2_detail::better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (ln == 0) { sh_v[wp] = bv; sh_i[wp] = bi; }
        __syncthreads();
        if (tid < 32) {
            float   vv = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t ii = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, vv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, ii, off);
                if (dflash2_detail::better_pair(ov, oi, vv, ii)) { vv = ov; ii = oi; }
            }
            if (tid == 0) {
                blk_val[out_base + k] = vv;
                blk_idx[out_base + k] = ii;
                sh_win_i = ii;
            }
        }
        __syncthreads();
        const int32_t wi = sh_win_i;
        if (i0 == wi) { v0 = -1e30f; i0 = 0x7fffffff; }
        if (i1 == wi) { v1 = -1e30f; i1 = 0x7fffffff; }
        if (i2 == wi) { v2 = -1e30f; i2 = 0x7fffffff; }
        if (i3 == wi) { v3 = -1e30f; i3 = 0x7fffffff; }
    }
    dflash2_detail::pdl_trigger();
}

template <int MAX_K = kDFlash2MaxTopK>
static __global__ __launch_bounds__(256, 4)
void dflash2_topk_unary_stage2_kernel(
    const float*   __restrict__ blk_val,    // [S, 256, MAX_K]
    const int32_t* __restrict__ blk_idx,    // [S, 256, MAX_K]
    float*         __restrict__ cand_unary, // [S, K_sel]
    int32_t*       __restrict__ cand_ids,   // [S, K_sel]
    int K_sel
) {
    const int s   = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x; // 0..255
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    dflash2_detail::pdl_wait();

    const size_t base = (static_cast<size_t>(s) * kDFlash2TopKBlocks + tid) * MAX_K;
    int     cur_k = 0;
    float   cur_v = blk_val[base];
    int32_t cur_i = blk_idx[base];

    __shared__ alignas(16) float   sh_v[8];
    __shared__ alignas(16) int32_t sh_i[8];
    __shared__ alignas(16) int32_t sh_tid[8];
    __shared__ alignas(16) int32_t sh_win_tid;

    for (int k = 0; k < K_sel; ++k) {
        float   bv = cur_v;
        int32_t bi = cur_i;
        int32_t bt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            const int32_t ot = __shfl_down_sync(0xffffffffu, bt, off);
            if (dflash2_detail::better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bt = ot; }
        }
        if (ln == 0) { sh_v[wp] = bv; sh_i[wp] = bi; sh_tid[wp] = bt; }
        __syncthreads();
        if (tid < 32) {
            float   vv = (tid < 8) ? sh_v[tid]   : -1e30f;
            int32_t ii = (tid < 8) ? sh_i[tid]   : 0x7fffffff;
            int32_t tt = (tid < 8) ? sh_tid[tid] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, vv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, ii, off);
                const int32_t ot = __shfl_down_sync(0xffffffffu, tt, off);
                if (dflash2_detail::better_pair(ov, oi, vv, ii)) { vv = ov; ii = oi; tt = ot; }
            }
            if (tid == 0) {
                cand_unary[static_cast<size_t>(s) * K_sel + k] = vv;
                cand_ids[static_cast<size_t>(s) * K_sel + k]   = (ii == 0x7fffffff) ? 0 : ii;
                sh_win_tid = tt;
            }
        }
        __syncthreads();
        if (tid == sh_win_tid) {
            cur_k += 1;
            if (cur_k < K_sel) {
                cur_v = blk_val[base + cur_k];
                cur_i = blk_idx[base + cur_k];
            } else {
                cur_v = -1e30f;
                cur_i = 0x7fffffff;
            }
        }
    }
    dflash2_detail::pdl_trigger();
}

// ============================================================================
// 8b. Wave M4-3a (`OPTC_MUSE_DFLASH_FAST_TOPK=1`, default ON): Fast Register Top-2 Seed + Warp-Bitonic Top-16
//     - Stage 1 (`N_BLK = 64` CTAs/row -> 960 CTAs for S=15 = 1 full wave on RTX 5090, 256 threads/CTA):
//       Vectorized `float4` (128-bit) coalesced loads into registers (`<= 4` `float4`/thread for V <= 262,144),
//       zero-shuffle register Top-2 scan per thread, ONE warp bitonic sort of 32 thread-maxes + ONE update
//       of 32 thread-2nd-maxes, with exact residual fallback ONLY when a thread's 2nd-max beats warp top[K-1]
//       (<2% of warps on realistic logits, 100% exact even when all Top-16 cluster on 1 thread!).
//       CTA reduction `8 -> 4 -> 1` in ONLY 2 `__syncthreads()` (vs 32 in legacy!). Static SMEM = 1,024 B, 0B spills!
//     - Stage 2 (`S` CTAs, 256 threads/CTA): each of 8 warps merges `N_BLK/8 = 8` sorted-16 lists in registers
//       via `warp_bitonic_merge_desc_32` + 2-barrier CTA merge (`4` total barriers vs `64`!).
//     - 100% bit-exact identical sorted `(val, idx)` output vs legacy Stage 1/2 for ANY `V, S, K_sel <= 16`.
// ============================================================================
template <int N_BLK, bool VEC4>
static __global__ __launch_bounds__(256, 4)
void dflash2_topk_fast_stage1_kernel(
    const float* __restrict__ Logits,  // [S, V] raw unary FP32 logits
    float*       __restrict__ blk_val, // [S, N_BLK, kDFlash2MaxTopK] (fits inside [S, 256, 16])
    int32_t*     __restrict__ blk_idx, // [S, N_BLK, kDFlash2MaxTopK]
    int V, int K_sel
) {
    const int s      = static_cast<int>(blockIdx.y);
    const int b      = static_cast<int>(blockIdx.x); // 0..N_BLK-1
    const int tid    = threadIdx.x; // 0..255
    const int wp     = tid >> 5;    // 0..7
    const int ln     = tid & 31;    // 0..31
    const int k_last = K_sel - 1;

    dflash2_detail::pdl_wait();

    const float* row = Logits + static_cast<size_t>(s) * V;

    float   top_v    = -1e30f;
    int32_t top_i    = 0x7fffffff;
    float   thresh_v = -1e30f;
    int32_t thresh_i = 0x7fffffff;

    if constexpr (VEC4) {
        const int V4     = V >> 2;
        const int v4_beg = static_cast<int>((static_cast<int64_t>(b) * V4) / N_BLK);
        const int v4_end = static_cast<int>((static_cast<int64_t>(b + 1) * V4) / N_BLK);
        const float4* row4 = reinterpret_cast<const float4*>(row);

        for (int chunk_base = v4_beg; chunk_base < v4_end; chunk_base += 4 * 256) {
            float4 fv[4];
            float   m1_v = -1e30f, m2_v = -1e30f, m3_v = -1e30f, m4_max = -1e30f;
            int32_t m1_i = 0x7fffffff, m2_i = 0x7fffffff, m3_i = 0x7fffffff;

            auto push_top3 = [&](float val, int32_t idx) {
                if (dflash2_detail::better_pair(val, idx, m1_v, m1_i)) {
                    m4_max = fmaxf(m4_max, m3_v);
                    m3_v = m2_v; m3_i = m2_i;
                    m2_v = m1_v; m2_i = m1_i;
                    m1_v = val;  m1_i = idx;
                } else if (dflash2_detail::better_pair(val, idx, m2_v, m2_i)) {
                    m4_max = fmaxf(m4_max, m3_v);
                    m3_v = m2_v; m3_i = m2_i;
                    m2_v = val;  m2_i = idx;
                } else if (dflash2_detail::better_pair(val, idx, m3_v, m3_i)) {
                    m4_max = fmaxf(m4_max, m3_v);
                    m3_v = val;  m3_i = idx;
                } else {
                    m4_max = fmaxf(m4_max, val);
                }
            };

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int vec_idx = chunk_base + p * 256 + tid;
                if (vec_idx < v4_end) {
                    const float4 f = __ldg(row4 + vec_idx);
                    fv[p] = f;
                    const int32_t bi = vec_idx << 2;
                    push_top3(f.x, bi);
                    push_top3(f.y, bi + 1);
                    push_top3(f.z, bi + 2);
                    push_top3(f.w, bi + 3);
                } else {
                    fv[p] = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
                }
            }

            if (chunk_base == v4_beg) {
                top_v = m1_v;
                top_i = m1_i;
                dflash2_detail::warp_bitonic_sort_desc_32(top_v, top_i, ln);
                thresh_v = __shfl_sync(0xffffffffu, top_v, k_last);
                thresh_i = __shfl_sync(0xffffffffu, top_i, k_last);
            } else {
                dflash2_detail::warp_topk16_update_wave(top_v, top_i, thresh_v, thresh_i, m1_v, m1_i, ln, k_last);
            }

            dflash2_detail::warp_topk16_update_wave(top_v, top_i, thresh_v, thresh_i, m2_v, m2_i, ln, k_last);
            dflash2_detail::warp_topk16_update_wave(top_v, top_i, thresh_v, thresh_i, m3_v, m3_i, ln, k_last);

            // Exact residual guard: a thread can have a 4th+ element beating warp top[K-1]
            // ONLY if `m4_max` (exact max of all remaining elements != m1,m2,m3) is >= thresh_v!
            // (~96% of warps skip this completely!)
            const bool need_rest = !(m4_max < thresh_v);
            if (__any_sync(0xffffffffu, need_rest)) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int vec_idx = chunk_base + p * 256 + tid;
                    const bool ok = need_rest && (vec_idx < v4_end);
                    const int32_t bi  = ok ? (vec_idx << 2) : 0x7fffffff;
                    const int32_t inc = ok ? 1 : 0;
                    const float4 f = fv[p];
                    auto emit = [&](float v, int32_t idx) {
                        const bool valid = ok && (idx != m1_i) && (idx != m2_i) && (idx != m3_i);
                        dflash2_detail::warp_topk16_update_wave(
                            top_v, top_i, thresh_v, thresh_i,
                            valid ? v : -1e30f, valid ? idx : 0x7fffffff, ln, k_last);
                    };
                    emit(f.x, bi);
                    emit(f.y, bi + inc);
                    emit(f.z, bi + 2 * inc);
                    emit(f.w, bi + 3 * inc);
                }
            }
        }
    } else {
        const int beg = static_cast<int>((static_cast<int64_t>(b) * V) / N_BLK);
        const int end = static_cast<int>((static_cast<int64_t>(b + 1) * V) / N_BLK);
        for (int base = beg + wp * 32; base < end; base += 8 * 32) {
            const int idx = base + ln;
            const float   v = (idx < end) ? __ldg(row + idx) : -1e30f;
            const int32_t i = (idx < end) ? idx : 0x7fffffff;
            if (__any_sync(0xffffffffu, !(v < thresh_v))) {
                dflash2_detail::warp_topk16_update_wave(top_v, top_i, thresh_v, thresh_i, v, i, ln, k_last);
            }
        }
    }

    __shared__ alignas(16) float   sh_v[8 * 16]; // 512 B
    __shared__ alignas(16) int32_t sh_i[8 * 16]; // 512 B

    if (ln < 16) {
        sh_v[wp * 16 + ln] = top_v;
        sh_i[wp * 16 + ln] = top_i;
    }
    __syncthreads(); // Barrier #1

    // Round 1: 4 warps merge 8 sorted-16 lists -> 4 sorted-16 lists
    if (wp < 4) {
        const int la = wp * 2;
        const int lb = la + 1;
        float   mv = (ln < 16) ? sh_v[la * 16 + ln] : sh_v[lb * 16 + (31 - ln)];
        int32_t mi = (ln < 16) ? sh_i[la * 16 + ln] : sh_i[lb * 16 + (31 - ln)];
        dflash2_detail::warp_bitonic_merge_desc_32(mv, mi, ln);
        if (ln < 16) {
            sh_v[wp * 16 + ln] = mv;
            sh_i[wp * 16 + ln] = mi;
        }
    }
    __syncthreads(); // Barrier #2

    // Round 2+3: Warp 0 merges 4 -> 2 -> 1 purely in registers (ZERO additional barriers!)
    if (wp == 0) {
        float   av = (ln < 16) ? sh_v[0 * 16 + ln] : sh_v[1 * 16 + (31 - ln)];
        int32_t ai = (ln < 16) ? sh_i[0 * 16 + ln] : sh_i[1 * 16 + (31 - ln)];
        dflash2_detail::warp_bitonic_merge_desc_32(av, ai, ln);

        float   bv = (ln < 16) ? sh_v[2 * 16 + ln] : sh_v[3 * 16 + (31 - ln)];
        int32_t bi = (ln < 16) ? sh_i[2 * 16 + ln] : sh_i[3 * 16 + (31 - ln)];
        dflash2_detail::warp_bitonic_merge_desc_32(bv, bi, ln);

        const float   rev_bv = __shfl_sync(0xffffffffu, bv, 31 - ln);
        const int32_t rev_bi = __shfl_sync(0xffffffffu, bi, 31 - ln);
        float   fv = (ln < 16) ? av : rev_bv;
        int32_t fi = (ln < 16) ? ai : rev_bi;
        dflash2_detail::warp_bitonic_merge_desc_32(fv, fi, ln);

        dflash2_detail::pdl_trigger();
        if (ln < K_sel) {
            const size_t out_base = (static_cast<size_t>(s) * N_BLK + b) * kDFlash2MaxTopK;
            blk_val[out_base + ln] = fv;
            blk_idx[out_base + ln] = fi;
        }
    } else {
        dflash2_detail::pdl_trigger();
    }
}

template <int N_BLK>
static __global__ __launch_bounds__(256, 4)
void dflash2_topk_fast_stage2_kernel(
    const float*   __restrict__ blk_val,    // [S, N_BLK, kDFlash2MaxTopK]
    const int32_t* __restrict__ blk_idx,    // [S, N_BLK, kDFlash2MaxTopK]
    float*         __restrict__ cand_unary, // [S, K_sel]
    int32_t*       __restrict__ cand_ids,   // [S, K_sel]
    int K_sel
) {
    static_assert((N_BLK % 8) == 0 && N_BLK >= 8, "N_BLK must be a positive multiple of 8");
    constexpr int kPerWarp = N_BLK / 8;

    const int s   = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x; // 0..255
    const int wp  = tid >> 5;    // 0..7
    const int ln  = tid & 31;    // 0..31

    dflash2_detail::pdl_wait();

    const int b0 = wp * kPerWarp;
    const size_t base0 = (static_cast<size_t>(s) * N_BLK + b0) * kDFlash2MaxTopK;
    float   top_v = (ln < K_sel) ? __ldg(blk_val + base0 + ln) : -1e30f;
    int32_t top_i = (ln < K_sel) ? __ldg(blk_idx + base0 + ln) : 0x7fffffff;

    #pragma unroll
    for (int j = 1; j < kPerWarp; ++j) {
        const int src_k = 31 - ln;
        float   mv = top_v;
        int32_t mi = top_i;
        if (ln >= 16) {
            const size_t bj = (static_cast<size_t>(s) * N_BLK + (b0 + j)) * kDFlash2MaxTopK;
            mv = (src_k < K_sel) ? __ldg(blk_val + bj + src_k) : -1e30f;
            mi = (src_k < K_sel) ? __ldg(blk_idx + bj + src_k) : 0x7fffffff;
        }
        dflash2_detail::warp_bitonic_merge_desc_32(mv, mi, ln);
        top_v = mv;
        top_i = mi;
    }

    __shared__ alignas(16) float   sh_v[8 * 16]; // 512 B
    __shared__ alignas(16) int32_t sh_i[8 * 16]; // 512 B

    if (ln < 16) {
        sh_v[wp * 16 + ln] = top_v;
        sh_i[wp * 16 + ln] = top_i;
    }
    __syncthreads(); // Barrier #1

    if (wp < 4) {
        const int la = wp * 2;
        const int lb = la + 1;
        float   mv = (ln < 16) ? sh_v[la * 16 + ln] : sh_v[lb * 16 + (31 - ln)];
        int32_t mi = (ln < 16) ? sh_i[la * 16 + ln] : sh_i[lb * 16 + (31 - ln)];
        dflash2_detail::warp_bitonic_merge_desc_32(mv, mi, ln);
        if (ln < 16) {
            sh_v[wp * 16 + ln] = mv;
            sh_i[wp * 16 + ln] = mi;
        }
    }
    __syncthreads(); // Barrier #2

    if (wp == 0) {
        float   av = (ln < 16) ? sh_v[0 * 16 + ln] : sh_v[1 * 16 + (31 - ln)];
        int32_t ai = (ln < 16) ? sh_i[0 * 16 + ln] : sh_i[1 * 16 + (31 - ln)];
        dflash2_detail::warp_bitonic_merge_desc_32(av, ai, ln);

        float   bv = (ln < 16) ? sh_v[2 * 16 + ln] : sh_v[3 * 16 + (31 - ln)];
        int32_t bi = (ln < 16) ? sh_i[2 * 16 + ln] : sh_i[3 * 16 + (31 - ln)];
        dflash2_detail::warp_bitonic_merge_desc_32(bv, bi, ln);

        const float   rev_bv = __shfl_sync(0xffffffffu, bv, 31 - ln);
        const int32_t rev_bi = __shfl_sync(0xffffffffu, bi, 31 - ln);
        float   fv = (ln < 16) ? av : rev_bv;
        int32_t fi = (ln < 16) ? ai : rev_bi;
        dflash2_detail::warp_bitonic_merge_desc_32(fv, fi, ln);

        dflash2_detail::pdl_trigger();
        if (ln < K_sel) {
            cand_unary[static_cast<size_t>(s) * K_sel + ln] = fv;
            cand_ids[static_cast<size_t>(s) * K_sel + ln]   = (fi == 0x7fffffff) ? 0 : fi;
        }
    } else {
        dflash2_detail::pdl_trigger();
    }
}

// Fast Register Top-3 Seed + Warp-Bitonic Top-32 (`16 < K_sel <= 32`, e.g. Nano `selector_top_k=32`).
// Static SMEM = 2,048 B, 2 barriers per stage, 0B register spills, 100% bit-exact vs legacy Stage 1/2!
template <int N_BLK, bool VEC4>
static __global__ __launch_bounds__(256, 4)
void dflash2_topk_fast_stage1_k32_kernel(
    const float* __restrict__ Logits,  // [S, V] raw unary FP32 logits
    float*       __restrict__ blk_val, // [S, N_BLK, kDFlash2MaxTopK32]
    int32_t*     __restrict__ blk_idx, // [S, N_BLK, kDFlash2MaxTopK32]
    int V, int K_sel
) {
    const int s      = static_cast<int>(blockIdx.y);
    const int b      = static_cast<int>(blockIdx.x); // 0..N_BLK-1
    const int tid    = threadIdx.x; // 0..255
    const int wp     = tid >> 5;    // 0..7
    const int ln     = tid & 31;    // 0..31
    const int k_last = K_sel - 1;

    dflash2_detail::pdl_wait();

    const float* row = Logits + static_cast<size_t>(s) * V;

    float   top_v    = -1e30f;
    int32_t top_i    = 0x7fffffff;
    float   thresh_v = -1e30f;
    int32_t thresh_i = 0x7fffffff;

    if constexpr (VEC4) {
        const int V4     = V >> 2;
        const int v4_beg = static_cast<int>((static_cast<int64_t>(b) * V4) / N_BLK);
        const int v4_end = static_cast<int>((static_cast<int64_t>(b + 1) * V4) / N_BLK);
        const float4* row4 = reinterpret_cast<const float4*>(row);

        for (int chunk_base = v4_beg; chunk_base < v4_end; chunk_base += 4 * 256) {
            float4 fv[4];
            float   m1_v = -1e30f, m2_v = -1e30f, m3_v = -1e30f, m4_max = -1e30f;
            int32_t m1_i = 0x7fffffff, m2_i = 0x7fffffff, m3_i = 0x7fffffff;

            auto push_top3 = [&](float val, int32_t idx) {
                if (dflash2_detail::better_pair(val, idx, m1_v, m1_i)) {
                    m4_max = fmaxf(m4_max, m3_v);
                    m3_v = m2_v; m3_i = m2_i;
                    m2_v = m1_v; m2_i = m1_i;
                    m1_v = val;  m1_i = idx;
                } else if (dflash2_detail::better_pair(val, idx, m2_v, m2_i)) {
                    m4_max = fmaxf(m4_max, m3_v);
                    m3_v = m2_v; m3_i = m2_i;
                    m2_v = val;  m2_i = idx;
                } else if (dflash2_detail::better_pair(val, idx, m3_v, m3_i)) {
                    m4_max = fmaxf(m4_max, m3_v);
                    m3_v = val;  m3_i = idx;
                } else {
                    m4_max = fmaxf(m4_max, val);
                }
            };

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int vec_idx = chunk_base + p * 256 + tid;
                if (vec_idx < v4_end) {
                    const float4 f = __ldg(row4 + vec_idx);
                    fv[p] = f;
                    const int32_t bi = vec_idx << 2;
                    push_top3(f.x, bi);
                    push_top3(f.y, bi + 1);
                    push_top3(f.z, bi + 2);
                    push_top3(f.w, bi + 3);
                } else {
                    fv[p] = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
                }
            }

            if (chunk_base == v4_beg) {
                top_v = m1_v;
                top_i = m1_i;
                dflash2_detail::warp_bitonic_sort_desc_32(top_v, top_i, ln);
                thresh_v = __shfl_sync(0xffffffffu, top_v, k_last);
                thresh_i = __shfl_sync(0xffffffffu, top_i, k_last);
            } else {
                dflash2_detail::warp_topk32_update_wave(top_v, top_i, thresh_v, thresh_i, m1_v, m1_i, ln, k_last);
            }

            dflash2_detail::warp_topk32_update_wave(top_v, top_i, thresh_v, thresh_i, m2_v, m2_i, ln, k_last);
            dflash2_detail::warp_topk32_update_wave(top_v, top_i, thresh_v, thresh_i, m3_v, m3_i, ln, k_last);

            const bool need_rest = !(m4_max < thresh_v);
            if (__any_sync(0xffffffffu, need_rest)) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int vec_idx = chunk_base + p * 256 + tid;
                    const bool ok = need_rest && (vec_idx < v4_end);
                    const int32_t bi  = ok ? (vec_idx << 2) : 0x7fffffff;
                    const int32_t inc = ok ? 1 : 0;
                    const float4 f = fv[p];
                    auto emit = [&](float v, int32_t idx) {
                        const bool valid = ok && (idx != m1_i) && (idx != m2_i) && (idx != m3_i);
                        dflash2_detail::warp_topk32_update_wave(
                            top_v, top_i, thresh_v, thresh_i,
                            valid ? v : -1e30f, valid ? idx : 0x7fffffff, ln, k_last);
                    };
                    emit(f.x, bi);
                    emit(f.y, bi + inc);
                    emit(f.z, bi + 2 * inc);
                    emit(f.w, bi + 3 * inc);
                }
            }
        }
    } else {
        const int beg = static_cast<int>((static_cast<int64_t>(b) * V) / N_BLK);
        const int end = static_cast<int>((static_cast<int64_t>(b + 1) * V) / N_BLK);
        for (int base = beg + wp * 32; base < end; base += 8 * 32) {
            const int idx = base + ln;
            const float   v = (idx < end) ? __ldg(row + idx) : -1e30f;
            const int32_t i = (idx < end) ? idx : 0x7fffffff;
            if (__any_sync(0xffffffffu, !(v < thresh_v))) {
                dflash2_detail::warp_topk32_update_wave(top_v, top_i, thresh_v, thresh_i, v, i, ln, k_last);
            }
        }
    }

    __shared__ alignas(16) float   sh_v[8 * 32]; // 1,024 B
    __shared__ alignas(16) int32_t sh_i[8 * 32]; // 1,024 B

    sh_v[wp * 32 + ln] = top_v;
    sh_i[wp * 32 + ln] = top_i;
    __syncthreads(); // Barrier #1

    if (wp < 4) {
        const int la = wp * 2;
        const int lb = la + 1;
        float   av = sh_v[la * 32 + ln];
        int32_t ai = sh_i[la * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(av, ai, sh_v[lb * 32 + ln], sh_i[lb * 32 + ln], ln);
        sh_v[wp * 32 + ln] = av;
        sh_i[wp * 32 + ln] = ai;
    }
    __syncthreads(); // Barrier #2

    if (wp == 0) {
        float   av = sh_v[0 * 32 + ln];
        int32_t ai = sh_i[0 * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(av, ai, sh_v[1 * 32 + ln], sh_i[1 * 32 + ln], ln);

        float   bv = sh_v[2 * 32 + ln];
        int32_t bi = sh_i[2 * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(bv, bi, sh_v[3 * 32 + ln], sh_i[3 * 32 + ln], ln);

        dflash2_detail::warp_merge_top32_desc(av, ai, bv, bi, ln);

        dflash2_detail::pdl_trigger();
        if (ln < K_sel) {
            const size_t out_base = (static_cast<size_t>(s) * N_BLK + b) * kDFlash2MaxTopK32;
            blk_val[out_base + ln] = av;
            blk_idx[out_base + ln] = ai;
        }
    } else {
        dflash2_detail::pdl_trigger();
    }
}

template <int N_BLK>
static __global__ __launch_bounds__(256, 4)
void dflash2_topk_fast_stage2_k32_kernel(
    const float*   __restrict__ blk_val,    // [S, N_BLK, kDFlash2MaxTopK32]
    const int32_t* __restrict__ blk_idx,    // [S, N_BLK, kDFlash2MaxTopK32]
    float*         __restrict__ cand_unary, // [S, K_sel]
    int32_t*       __restrict__ cand_ids,   // [S, K_sel]
    int K_sel
) {
    static_assert((N_BLK % 8) == 0 && N_BLK >= 8, "N_BLK must be a positive multiple of 8");
    constexpr int kPerWarp = N_BLK / 8;

    const int s   = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x; // 0..255
    const int wp  = tid >> 5;    // 0..7
    const int ln  = tid & 31;    // 0..31

    dflash2_detail::pdl_wait();

    const int b0 = wp * kPerWarp;
    const size_t base0 = (static_cast<size_t>(s) * N_BLK + b0) * kDFlash2MaxTopK32;
    float   top_v = (ln < K_sel) ? __ldg(blk_val + base0 + ln) : -1e30f;
    int32_t top_i = (ln < K_sel) ? __ldg(blk_idx + base0 + ln) : 0x7fffffff;

    #pragma unroll
    for (int j = 1; j < kPerWarp; ++j) {
        const size_t bj = (static_cast<size_t>(s) * N_BLK + (b0 + j)) * kDFlash2MaxTopK32;
        const float   bv = (ln < K_sel) ? __ldg(blk_val + bj + ln) : -1e30f;
        const int32_t bi = (ln < K_sel) ? __ldg(blk_idx + bj + ln) : 0x7fffffff;
        dflash2_detail::warp_merge_top32_desc(top_v, top_i, bv, bi, ln);
    }

    __shared__ alignas(16) float   sh_v[8 * 32]; // 1,024 B
    __shared__ alignas(16) int32_t sh_i[8 * 32]; // 1,024 B

    sh_v[wp * 32 + ln] = top_v;
    sh_i[wp * 32 + ln] = top_i;
    __syncthreads(); // Barrier #1

    if (wp < 4) {
        const int la = wp * 2;
        const int lb = la + 1;
        float   av = sh_v[la * 32 + ln];
        int32_t ai = sh_i[la * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(av, ai, sh_v[lb * 32 + ln], sh_i[lb * 32 + ln], ln);
        sh_v[wp * 32 + ln] = av;
        sh_i[wp * 32 + ln] = ai;
    }
    __syncthreads(); // Barrier #2

    if (wp == 0) {
        float   av = sh_v[0 * 32 + ln];
        int32_t ai = sh_i[0 * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(av, ai, sh_v[1 * 32 + ln], sh_i[1 * 32 + ln], ln);

        float   bv = sh_v[2 * 32 + ln];
        int32_t bi = sh_i[2 * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(bv, bi, sh_v[3 * 32 + ln], sh_i[3 * 32 + ln], ln);

        dflash2_detail::warp_merge_top32_desc(av, ai, bv, bi, ln);

        dflash2_detail::pdl_trigger();
        if (ln < K_sel) {
            cand_unary[static_cast<size_t>(s) * K_sel + ln] = av;
            cand_ids[static_cast<size_t>(s) * K_sel + ln]   = (ai == 0x7fffffff) ? 0 : ai;
        }
    } else {
        dflash2_detail::pdl_trigger();
    }
}

// Tiny PDL helper: maps local draft-head Top-K candidate IDs -> global vocab IDs (`vocab_ids[local_id]`).
// Launched ONLY when `vocab_ids != nullptr`; zero overhead or code-gen impact on existing Muse/Nano callers!
static __global__ __launch_bounds__(256, 4)
void dflash2_remap_cand_ids_kernel(
    int32_t*       __restrict__ cand_ids,  // [N] in-place local -> global IDs
    const int32_t* __restrict__ vocab_ids, // [V_draft]
    int N
) {
    dflash2_detail::pdl_wait();
    const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < N) {
        const int32_t lid = cand_ids[idx];
        cand_ids[idx] = __ldg(vocab_ids + lid);
    }
    dflash2_detail::pdl_trigger();
}

inline void launch_dflash2_topk_unary(
    const float* U_logits,
    float*       blk_val_scratch,
    int32_t*     blk_idx_scratch,
    float*       cand_unary,
    int32_t*     cand_ids,
    int S, int K_sel, int V,
    cudaStream_t stream = nullptr,
    const int32_t* vocab_ids = nullptr
) {
    if (S <= 0 || K_sel <= 0 || V <= 0) return;
    const int k_clamped = (K_sel > kDFlash2MaxTopK32) ? kDFlash2MaxTopK32 : K_sel;
    const bool use_pdl  = optc_muse_dflash_pdl();
    auto maybe_remap = [&]() {
        if (vocab_ids != nullptr) {
            const int tot = S * k_clamped;
            dflash2_detail::launch_pdl(
                use_pdl, dim3((tot + 255) / 256), dim3(256), 0, stream,
                dflash2_remap_cand_ids_kernel, cand_ids, vocab_ids, tot);
        }
    };
    if (k_clamped <= kDFlash2MaxTopK) {
        if (optc_muse_dflash_fast_topk()) {
            const bool vec4_ok = ((V & 3) == 0) && ((reinterpret_cast<uintptr_t>(U_logits) & 15u) == 0u);
            if (vec4_ok) {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(kDFlash2FastTopKBlocks, S), dim3(256), 0, stream,
                    dflash2_topk_fast_stage1_kernel<kDFlash2FastTopKBlocks, true>,
                    U_logits, blk_val_scratch, blk_idx_scratch, V, k_clamped);
            } else {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(kDFlash2FastTopKBlocks, S), dim3(256), 0, stream,
                    dflash2_topk_fast_stage1_kernel<kDFlash2FastTopKBlocks, false>,
                    U_logits, blk_val_scratch, blk_idx_scratch, V, k_clamped);
            }
            dflash2_detail::launch_pdl(
                use_pdl, dim3(S), dim3(256), 0, stream,
                dflash2_topk_fast_stage2_kernel<kDFlash2FastTopKBlocks>,
                blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids, k_clamped);
            maybe_remap();
            return;
        }
        dflash2_detail::launch_pdl(
            use_pdl, dim3(kDFlash2TopKBlocks, S), dim3(256), 0, stream,
            dflash2_topk_unary_stage1_kernel<kDFlash2MaxTopK>,
            U_logits, blk_val_scratch, blk_idx_scratch, V, k_clamped);
        dflash2_detail::launch_pdl(
            use_pdl, dim3(S), dim3(256), 0, stream,
            dflash2_topk_unary_stage2_kernel<kDFlash2MaxTopK>,
            blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids, k_clamped);
        maybe_remap();
        return;
    }

    // K_sel in (16..32]: caller must allocate blk_*_scratch for kDFlash2MaxTopK32 stride!
    if (optc_muse_dflash_fast_topk()) {
        const bool vec4_ok = ((V & 3) == 0) && ((reinterpret_cast<uintptr_t>(U_logits) & 15u) == 0u);
        if (vec4_ok) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(kDFlash2FastTopKBlocks, S), dim3(256), 0, stream,
                dflash2_topk_fast_stage1_k32_kernel<kDFlash2FastTopKBlocks, true>,
                U_logits, blk_val_scratch, blk_idx_scratch, V, k_clamped);
        } else {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(kDFlash2FastTopKBlocks, S), dim3(256), 0, stream,
                dflash2_topk_fast_stage1_k32_kernel<kDFlash2FastTopKBlocks, false>,
                U_logits, blk_val_scratch, blk_idx_scratch, V, k_clamped);
        }
        dflash2_detail::launch_pdl(
            use_pdl, dim3(S), dim3(256), 0, stream,
            dflash2_topk_fast_stage2_k32_kernel<kDFlash2FastTopKBlocks>,
            blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids, k_clamped);
        maybe_remap();
        return;
    }
    dflash2_detail::launch_pdl(
        use_pdl, dim3(kDFlash2TopKBlocks, S), dim3(256), 0, stream,
        dflash2_topk_unary_stage1_kernel<kDFlash2MaxTopK32>,
        U_logits, blk_val_scratch, blk_idx_scratch, V, k_clamped);
    dflash2_detail::launch_pdl(
        use_pdl, dim3(S), dim3(256), 0, stream,
        dflash2_topk_unary_stage2_kernel<kDFlash2MaxTopK32>,
        blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids, k_clamped);
    maybe_remap();
}

template <bool DEV_PARAMS, int MAX_K = kDFlash2MaxTopK>
static __device__ __forceinline__ void dflash2_candidate_selector_walk_body(
    const int32_t*       __restrict__ d_anchor_tok,
    const int32_t*       __restrict__ d_anchor_pos,
    const float*         __restrict__ d_temperature,
    const uint64_t*      __restrict__ d_seed,
    const int32_t*       __restrict__ cand_ids,
    const float*         __restrict__ cand_unary,
    const __nv_bfloat16* __restrict__ Z_proj,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    int32_t*             __restrict__ out_block_toks,
    int S, int K_sel, int R, int V,
    float host_temperature, uint64_t host_seed
) {
    static_assert(MAX_K == 16 || MAX_K == 32, "MAX_K must be 16 or 32");
    constexpr int kMaxCachedR   = 1024;
    constexpr int kLanesPerCand = 256 / MAX_K; // 16 (MAX_K=16) or 8 (MAX_K=32)
    constexpr int kCandShift    = (MAX_K == 16) ? 4 : 3;
    const int tid    = threadIdx.x; // 0..255
    const int c      = tid >> kCandShift;           // 0..MAX_K-1 candidate index
    const int lane_c = tid & (kLanesPerCand - 1);   // 0..kLanesPerCand-1 reduction lane per candidate

    __shared__ alignas(16) float   sh_scores[MAX_K];
    __shared__ alignas(16) int32_t sh_cids[MAX_K];
    __shared__ alignas(16) float   sh_pz[kMaxCachedR]; // 4,096 B: caches `pred_cb[prev] * Z_proj[step]` ONCE!
    __shared__ alignas(16) int32_t sh_prev_tok;

    dflash2_detail::pdl_wait();

    if (tid == 0) {
        const int32_t a = *d_anchor_tok;
        sh_prev_tok = a;
        out_block_toks[0] = a;
    }
    __syncthreads();

    const int32_t  anchor_pos  = (d_anchor_pos != nullptr) ? (*d_anchor_pos) : 0;
    const float    temperature = DEV_PARAMS
        ? ((d_temperature != nullptr) ? (*d_temperature) : 0.0f)
        : host_temperature;
    const uint64_t seed        = DEV_PARAMS
        ? ((d_seed != nullptr) ? (*d_seed) : 0ULL)
        : host_seed;

    const bool use_smem_pz = (R <= kMaxCachedR);
    const bool use_vec8    = use_smem_pz && ((R & 7) == 0)
                          && ((reinterpret_cast<uintptr_t>(pred_cb) & 15u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(Z_proj)  & 15u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(succ_cb) & 15u) == 0u);
    const int r8_cnt = R >> 3;

    for (int step = 0; step < S; ++step) {
        const int32_t prev_tok = sh_prev_tok;
        const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(prev_tok) * R;
        const __nv_bfloat16* z_row = Z_proj  + static_cast<size_t>(step) * R;

        // 1. Cooperatively compute & cache `sh_pz[r] = pred_cb[prev_tok, r] * Z_proj[step, r]` ONCE!
        if (use_vec8) {
            for (int blk = tid; blk < r8_cnt; blk += 256) {
                const uint4 pr = __ldg(reinterpret_cast<const uint4*>(p_row) + blk);
                const uint4 zr = __ldg(reinterpret_cast<const uint4*>(z_row) + blk);
                const auto* pb = reinterpret_cast<const __nv_bfloat162*>(&pr);
                const auto* zb = reinterpret_cast<const __nv_bfloat162*>(&zr);
                const float2 p0 = __bfloat1622float2(pb[0]), z0 = __bfloat1622float2(zb[0]);
                const float2 p1 = __bfloat1622float2(pb[1]), z1 = __bfloat1622float2(zb[1]);
                const float2 p2 = __bfloat1622float2(pb[2]), z2 = __bfloat1622float2(zb[2]);
                const float2 p3 = __bfloat1622float2(pb[3]), z3 = __bfloat1622float2(zb[3]);
                *reinterpret_cast<float4*>(&sh_pz[blk * 8 + 0]) = make_float4(p0.x * z0.x, p0.y * z0.y, p1.x * z1.x, p1.y * z1.y);
                *reinterpret_cast<float4*>(&sh_pz[blk * 8 + 4]) = make_float4(p2.x * z2.x, p2.y * z2.y, p3.x * z3.x, p3.y * z3.y);
            }
            __syncthreads();
        } else if (use_smem_pz) {
            for (int r = tid; r < R; r += 256) {
                sh_pz[r] = __bfloat162float(__ldg(p_row + r)) * __bfloat162float(__ldg(z_row + r));
            }
            __syncthreads();
        }

        // 2. Vectorized dot product against each candidate's `succ_cb[cid]`
        float dot = 0.0f;
        int32_t cid = 0;
        if (c < K_sel) {
            cid = cand_ids[static_cast<size_t>(step) * K_sel + c];
            const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(cid) * R;
            if (use_vec8) {
                const uint4* s4 = reinterpret_cast<const uint4*>(s_row);
                for (int blk = lane_c; blk < r8_cnt; blk += kLanesPerCand) {
                    const uint4 sr  = __ldg(s4 + blk);
                    const auto* sb  = reinterpret_cast<const __nv_bfloat162*>(&sr);
                    const float4 pz0 = *reinterpret_cast<const float4*>(&sh_pz[blk * 8 + 0]);
                    const float4 pz1 = *reinterpret_cast<const float4*>(&sh_pz[blk * 8 + 4]);
                    const float2 s0 = __bfloat1622float2(sb[0]);
                    const float2 s1 = __bfloat1622float2(sb[1]);
                    const float2 s2 = __bfloat1622float2(sb[2]);
                    const float2 s3 = __bfloat1622float2(sb[3]);
                    dot = fmaf(pz0.x, s0.x, fmaf(pz0.y, s0.y, fmaf(pz0.z, s1.x, fmaf(pz0.w, s1.y, dot))));
                    dot = fmaf(pz1.x, s2.x, fmaf(pz1.y, s2.y, fmaf(pz1.z, s3.x, fmaf(pz1.w, s3.y, dot))));
                }
            } else if (use_smem_pz) {
                for (int r = lane_c; r < R; r += kLanesPerCand) {
                    dot = fmaf(sh_pz[r], __bfloat162float(__ldg(s_row + r)), dot);
                }
            } else {
                for (int r = lane_c; r < R; r += kLanesPerCand) {
                    const float pv = __bfloat162float(__ldg(p_row + r));
                    const float zv = __bfloat162float(__ldg(z_row + r));
                    const float sv = __bfloat162float(__ldg(s_row + r));
                    dot = fmaf(pv * zv, sv, dot);
                }
            }
        }
        #pragma unroll
        for (int off = (kLanesPerCand >> 1); off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        }
        if (c < K_sel && lane_c == 0) {
            float sc = cand_unary[static_cast<size_t>(step) * K_sel + c] + dot;
            if (temperature > 0.0f) {
                sc = sc / temperature + dflash2_detail::philox4x32_10_gumbel(
                    seed, static_cast<uint32_t>(anchor_pos + step), static_cast<uint32_t>(cid));
            }
            sh_scores[c] = sc;
            sh_cids[c]   = cid;
        }
        __syncthreads();

        // 3. Fast warp-shuffle argmax on Warp 0 (4 steps for MAX_K=16, 5 steps for MAX_K=32; zero serial global loads!)
        if (tid < 32) {
            float   bv = (tid < K_sel) ? sh_scores[tid] : -1e30f;
            int32_t bi = (tid < K_sel) ? sh_cids[tid]   : 0x7fffffff;
            #pragma unroll
            for (int off = (MAX_K >> 1); off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (dflash2_detail::better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (step + 1 == S) {
                dflash2_detail::pdl_trigger();
            }
            if (tid == 0) {
                int32_t best_id = (bi == 0x7fffffff) ? sh_cids[0] : bi;
                if (best_id < 0 || best_id >= V) best_id = 0;
                sh_prev_tok = best_id;
                out_block_toks[step + 1] = best_id;
            }
        } else if (step + 1 == S) {
            dflash2_detail::pdl_trigger();
        }
        if (step + 1 < S) {
            __syncthreads();
        }
    }
}

template <int MAX_K = kDFlash2MaxTopK>
static __global__ __launch_bounds__(256, 2)
void dflash2_candidate_selector_walk_kernel(
    const int32_t*       __restrict__ d_anchor_tok,
    const int32_t*       __restrict__ d_anchor_pos,
    const int32_t*       __restrict__ cand_ids,
    const float*         __restrict__ cand_unary,
    const __nv_bfloat16* __restrict__ Z_proj,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    int32_t*             __restrict__ out_block_toks,
    int S, int K_sel, int R, int V,
    float temperature, uint64_t seed
) {
    dflash2_candidate_selector_walk_body<false, MAX_K>(
        d_anchor_tok, d_anchor_pos, nullptr, nullptr,
        cand_ids, cand_unary, Z_proj, pred_cb, succ_cb, out_block_toks,
        S, K_sel, R, V, temperature, seed);
}

inline void launch_dflash2_candidate_selector(
    const float*         U_logits,
    float*               blk_val_scratch,
    int32_t*             blk_idx_scratch,
    float*               cand_unary,
    int32_t*             cand_ids,
    const __nv_bfloat16* Z_proj,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    const int32_t*       d_anchor_tok,
    const int32_t*       d_anchor_pos,
    int32_t*             out_block_toks,
    int S, int K_sel, int R, int V,
    float temperature = 0.0f, uint64_t seed = 0,
    cudaStream_t stream = nullptr,
    const int32_t* vocab_ids = nullptr,
    int V_global = 0
) {
    if (S <= 0 || K_sel <= 0 || R <= 0 || V <= 0) return;
    const int k_clamped = (K_sel > kDFlash2MaxTopK32) ? kDFlash2MaxTopK32 : K_sel;
    const int V_walk    = (V_global > 0) ? V_global : V;
    launch_dflash2_topk_unary(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids, S, k_clamped, V, stream, vocab_ids);
    if (k_clamped <= kDFlash2MaxTopK) {
        dflash2_detail::launch_pdl(
            optc_muse_dflash_pdl(), dim3(1), dim3(256), 0, stream,
            dflash2_candidate_selector_walk_kernel<kDFlash2MaxTopK>,
            d_anchor_tok, d_anchor_pos, cand_ids, cand_unary, Z_proj, pred_cb, succ_cb,
            out_block_toks, S, k_clamped, R, V_walk, temperature, seed);
    } else {
        dflash2_detail::launch_pdl(
            optc_muse_dflash_pdl(), dim3(1), dim3(256), 0, stream,
            dflash2_candidate_selector_walk_kernel<kDFlash2MaxTopK32>,
            d_anchor_tok, d_anchor_pos, cand_ids, cand_unary, Z_proj, pred_cb, succ_cb,
            out_block_toks, S, k_clamped, R, V_walk, temperature, seed);
    }
}

// Device-parameterized variant for CUDA-Graph capture (reads temperature/seed from device memory!)
template <int MAX_K = kDFlash2MaxTopK>
static __global__ __launch_bounds__(256, 2)
void dflash2_candidate_selector_walk_dev_kernel(
    const int32_t*       __restrict__ d_anchor_tok,
    const int32_t*       __restrict__ d_anchor_pos,
    const float*         __restrict__ d_temperature,
    const uint64_t*      __restrict__ d_seed,
    const int32_t*       __restrict__ cand_ids,
    const float*         __restrict__ cand_unary,
    const __nv_bfloat16* __restrict__ Z_proj,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    int32_t*             __restrict__ out_block_toks,
    int S, int K_sel, int R, int V
) {
    dflash2_candidate_selector_walk_body<true, MAX_K>(
        d_anchor_tok, d_anchor_pos, d_temperature, d_seed,
        cand_ids, cand_unary, Z_proj, pred_cb, succ_cb, out_block_toks,
        S, K_sel, R, V, 0.0f, 0ULL);
}

inline void launch_dflash2_candidate_selector_dev(
    const float*         U_logits,
    float*               blk_val_scratch,
    int32_t*             blk_idx_scratch,
    float*               cand_unary,
    int32_t*             cand_ids,
    const __nv_bfloat16* Z_proj,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    const int32_t*       d_anchor_tok,
    const int32_t*       d_anchor_pos,
    const float*         d_temperature,
    const uint64_t*      d_seed,
    int32_t*             out_block_toks,
    int S, int K_sel, int R, int V,
    cudaStream_t stream = nullptr,
    const int32_t* vocab_ids = nullptr,
    int V_global = 0
) {
    if (S <= 0 || K_sel <= 0 || R <= 0 || V <= 0) return;
    const int k_clamped = (K_sel > kDFlash2MaxTopK32) ? kDFlash2MaxTopK32 : K_sel;
    const int V_walk    = (V_global > 0) ? V_global : V;
    launch_dflash2_topk_unary(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids, S, k_clamped, V, stream, vocab_ids);
    if (k_clamped <= kDFlash2MaxTopK) {
        dflash2_detail::launch_pdl(
            optc_muse_dflash_pdl(), dim3(1), dim3(256), 0, stream,
            dflash2_candidate_selector_walk_dev_kernel<kDFlash2MaxTopK>,
            d_anchor_tok, d_anchor_pos, d_temperature, d_seed, cand_ids, cand_unary, Z_proj, pred_cb, succ_cb,
            out_block_toks, S, k_clamped, R, V_walk);
    } else {
        dflash2_detail::launch_pdl(
            optc_muse_dflash_pdl(), dim3(1), dim3(256), 0, stream,
            dflash2_candidate_selector_walk_dev_kernel<kDFlash2MaxTopK32>,
            d_anchor_tok, d_anchor_pos, d_temperature, d_seed, cand_ids, cand_unary, Z_proj, pred_cb, succ_cb,
            out_block_toks, S, k_clamped, R, V_walk);
    }
}

// ============================================================================
// 9. Helper: Build Draft Block Token IDs `[anchor_tok, mask_id, ..., mask_id]` on Device
// ============================================================================
static __global__ __launch_bounds__(32, 1)
void dflash2_fill_block_ids_kernel(
    const int32_t* __restrict__ d_anchor_tok,
    int32_t*       __restrict__ out_ids,
    int32_t mask_token_id,
    int B
) {
    dflash2_detail::pdl_wait();
    const int32_t anchor = *d_anchor_tok;
    dflash2_detail::pdl_trigger();
    for (int i = threadIdx.x; i < B; i += blockDim.x) {
        out_ids[i] = (i == 0) ? anchor : mask_token_id;
    }
}

inline void launch_dflash2_fill_block_ids(
    const int32_t* d_anchor_tok, int32_t* out_ids, int32_t mask_token_id, int B,
    cudaStream_t stream = nullptr
) {
    if (B <= 0) return;
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), dim3(1), dim3(32), 0, stream,
        dflash2_fill_block_ids_kernel, d_anchor_tok, out_ids, mask_token_id, B);
}

// ============================================================================
// 10. Exact SWA Ring-Buffer Slot Save / Rejected-Tail Restore for Speculative Verify
//     Supports backward-compatible `int ring_cap = 0` (`rcap = ring_cap > 0 ? ring_cap : swa_window`)!
// ============================================================================
template <bool RESTORE>
static __global__ __launch_bounds__(128, 8)
void dflash2_swa_ring_slot_xfer_kernel(
    __nv_bfloat16* __restrict__ K_ring,    // [Hkv, rcap, 128]
    __nv_bfloat16* __restrict__ V_ring,    // [Hkv, rcap, 128]
    __nv_bfloat16* __restrict__ K_backup,  // [B, Hkv, 128]
    __nv_bfloat16* __restrict__ V_backup,  // [B, Hkv, 128]
    int pos_base, int i_start, int n_slots, int Hkv, int rcap
) {
    const int k_idx = static_cast<int>(blockIdx.x); // 0..n_slots-1
    const int hkv   = static_cast<int>(blockIdx.y); // 0..Hkv-1
    const int d     = threadIdx.x; // 0..127
    if (k_idx >= n_slots || hkv >= Hkv) return;

    dflash2_detail::pdl_wait();
    const int i = i_start + k_idx;
    const int slot = dflash2_detail::ring_slot_mod(pos_base + i, rcap);
    const size_t ring_off = (static_cast<size_t>(hkv) * rcap + slot) * kDFlash2HeadDim + d;
    const size_t bak_off  = (static_cast<size_t>(i) * Hkv + hkv) * kDFlash2HeadDim + d;
    if constexpr (RESTORE) {
        const __nv_bfloat16 kv = K_backup[bak_off];
        const __nv_bfloat16 vv = V_backup[bak_off];
        dflash2_detail::pdl_trigger();
        K_ring[ring_off] = kv;
        V_ring[ring_off] = vv;
    } else {
        const __nv_bfloat16 kv = K_ring[ring_off];
        const __nv_bfloat16 vv = V_ring[ring_off];
        dflash2_detail::pdl_trigger();
        K_backup[bak_off] = kv;
        V_backup[bak_off] = vv;
    }
}

inline void launch_dflash2_swa_ring_backup(
    __nv_bfloat16* K_ring, __nv_bfloat16* V_ring,
    __nv_bfloat16* K_backup, __nv_bfloat16* V_backup,
    int pos_base, int n_slots, int Hkv, int swa_window,
    cudaStream_t stream = nullptr,
    int ring_cap = 0
) {
    if (n_slots <= 0 || Hkv <= 0 || swa_window <= 0) return;
    const int rcap = (ring_cap > 0) ? ring_cap : swa_window;
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), dim3(n_slots, Hkv), dim3(128), 0, stream,
        dflash2_swa_ring_slot_xfer_kernel<false>,
        K_ring, V_ring, K_backup, V_backup, pos_base, 0, n_slots, Hkv, rcap);
}

inline void launch_dflash2_swa_ring_restore_tail(
    __nv_bfloat16* K_ring, __nv_bfloat16* V_ring,
    __nv_bfloat16* K_backup, __nv_bfloat16* V_backup,
    int pos_base, int n_commit, int total_slots, int Hkv, int swa_window,
    cudaStream_t stream = nullptr,
    int ring_cap = 0
) {
    const int n_restore = total_slots - n_commit;
    if (n_restore <= 0 || Hkv <= 0 || swa_window <= 0) return;
    const int rcap = (ring_cap > 0) ? ring_cap : swa_window;
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), dim3(n_restore, Hkv), dim3(128), 0, stream,
        dflash2_swa_ring_slot_xfer_kernel<true>,
        K_ring, V_ring, K_backup, V_backup, pos_base, n_commit, n_restore, Hkv, rcap);
}

// Batched multi-layer vectorized (`uint4`) SWA ring backup (device `d_pos_base` -> 100% CUDA-Graphable!)
// and rejected-tail restore: replaces 39 separate per-layer launches with 1 single launch + PDL!
template <bool RESTORE>
static __global__ __launch_bounds__(128, 8)
void dflash2_swa_ring_slot_xfer_batched_kernel(
    __nv_bfloat16* const* __restrict__ K_rings,   // [n_swa]
    __nv_bfloat16* const* __restrict__ V_rings,   // [n_swa]
    __nv_bfloat16* const* __restrict__ K_backups, // [n_swa]
    __nv_bfloat16* const* __restrict__ V_backups, // [n_swa]
    const int32_t*        __restrict__ d_pos_base,// [1] (used if != nullptr, else host pos_base)
    int host_pos_base, int i_start, int n_slots, int Hkv, int rcap, int n_swa
) {
    const int s_layer  = static_cast<int>(blockIdx.y);
    const int pair_idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 4);
    const int lane16   = threadIdx.x & 15;
    const int total_pairs = n_slots * Hkv;
    if (s_layer >= n_swa || pair_idx >= total_pairs) return;

    dflash2_detail::pdl_wait();

    const int k_idx = pair_idx / Hkv;
    const int hkv   = pair_idx - k_idx * Hkv;
    const int i     = i_start + k_idx;
    const int pos_base = (d_pos_base != nullptr) ? (*d_pos_base) : host_pos_base;
    const int slot  = dflash2_detail::ring_slot_mod(pos_base + i, rcap);

    __nv_bfloat16* kr = K_rings[s_layer];
    __nv_bfloat16* vr = V_rings[s_layer];
    __nv_bfloat16* kb = K_backups[s_layer];
    __nv_bfloat16* vb = V_backups[s_layer];

    const size_t ring_off = (static_cast<size_t>(hkv) * rcap + slot) * kDFlash2HeadDim + lane16 * 8;
    const size_t bak_off  = (static_cast<size_t>(i) * Hkv + hkv) * kDFlash2HeadDim + lane16 * 8;

    if constexpr (RESTORE) {
        *reinterpret_cast<uint4*>(kr + ring_off) = *reinterpret_cast<const uint4*>(kb + bak_off);
        *reinterpret_cast<uint4*>(vr + ring_off) = *reinterpret_cast<const uint4*>(vb + bak_off);
    } else {
        *reinterpret_cast<uint4*>(kb + bak_off)  = *reinterpret_cast<const uint4*>(kr + ring_off);
        *reinterpret_cast<uint4*>(vb + bak_off)  = *reinterpret_cast<const uint4*>(vr + ring_off);
    }
    dflash2_detail::pdl_trigger();
}

inline void launch_dflash2_swa_ring_backup_batched_dev(
    __nv_bfloat16* const* K_rings, __nv_bfloat16* const* V_rings,
    __nv_bfloat16* const* K_backups, __nv_bfloat16* const* V_backups,
    const int32_t* d_pos_base, int n_slots, int Hkv, int swa_window, int n_swa,
    cudaStream_t stream = nullptr,
    int ring_cap = 0
) {
    if (n_slots <= 0 || Hkv <= 0 || swa_window <= 0 || n_swa <= 0) return;
    const int rcap = (ring_cap > 0) ? ring_cap : swa_window;
    const int total_pairs = n_slots * Hkv;
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), dim3((total_pairs + 7) / 8, n_swa), dim3(128), 0, stream,
        dflash2_swa_ring_slot_xfer_batched_kernel<false>,
        K_rings, V_rings, K_backups, V_backups, d_pos_base, 0, 0, n_slots, Hkv, rcap, n_swa);
}

inline void launch_dflash2_swa_ring_restore_tail_batched(
    __nv_bfloat16* const* K_rings, __nv_bfloat16* const* V_rings,
    __nv_bfloat16* const* K_backups, __nv_bfloat16* const* V_backups,
    int pos_base, int n_commit, int total_slots, int Hkv, int swa_window, int n_swa,
    cudaStream_t stream = nullptr,
    int ring_cap = 0
) {
    const int n_restore = total_slots - n_commit;
    if (n_restore <= 0 || Hkv <= 0 || swa_window <= 0 || n_swa <= 0) return;
    const int rcap = (ring_cap > 0) ? ring_cap : swa_window;
    const int total_pairs = n_restore * Hkv;
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), dim3((total_pairs + 7) / 8, n_swa), dim3(128), 0, stream,
        dflash2_swa_ring_slot_xfer_batched_kernel<true>,
        K_rings, V_rings, K_backups, V_backups, nullptr, pos_base, n_commit, n_restore, Hkv, rcap, n_swa);
}

// ============================================================================
// 11. Blackwell `sm_120a` NVFP4 (`E2M1 + UE4M3 g16 + FP32 s2`) Truncated Top-48K
//     Draft Head + Fused Argmax & `vocab_ids` Global-ID Remapping
//     - Zero `L2::cache_hint` PTX -> 0 `[R+UR]` SASS traps on CUDA 13.2 `sm_120a`!
//     - `T=1`: persistent bank-conflict-free SMEM-X GEMV (`LDG.256` evict-first) + optional fused argmax
//     - `T=2..8`:  `m16n8k16` FP16-TC (`A=W[16,16], B=X[8,16]`, 8 KiB SMEM, 1 MMA/16 rows) + optional fused argmax
//     - `T=9..16`: `m16n8k16` FP16-TC (`A=X[16,16], B=W[8,16]`, 16 KiB SMEM, 2 MMAs/16 rows) + optional fused argmax
//     - 100% deterministic (`diff_bits == 0`), 0B spills/stack/lmem, PDL-enabled, CUDA-Graph safe!
// ============================================================================

template <bool FUSED_ARGMAX>
static __global__ __launch_bounds__(256, 4)
void dflash2_nvfp4_draft_head_t1_kernel(
    const __nv_bfloat16* __restrict__ H_in,     // [1, H] BF16 (16B aligned, H % 64 == 0, H <= 8192)
    const uint64_t*      __restrict__ W_q4,     // [V_draft, H/16] uint64_t (32B aligned)
    const uint8_t*       __restrict__ W_s1,     // [V_draft, H/16] uint8_t UE4M3 (4B aligned)
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    float*               __restrict__ Logits,   // [V_draft] FP32 (used iff !FUSED_ARGMAX)
    float*               __restrict__ part_val, // [n_blocks] FP32 (used iff FUSED_ARGMAX)
    int32_t*             __restrict__ part_idx, // [n_blocks] int32 local IDs (used iff FUSED_ARGMAX)
    int V_draft, int H,
    float output_multiplier
) {
    extern __shared__ uint4 sh_x[]; // n_chunks * 256 uint4s (4 KiB per 2048 elems, 0-way bank conflict!)

    const int tid      = threadIdx.x; // 0..255
    const int warp     = tid >> 5;    // 0..7
    const int lane     = tid & 31;    // 0..31
    const int n_chunks = (H + 2047) >> 11;
    const int n_g16    = H >> 4;
    const int total_tiles = (V_draft + 15) >> 4;

    dflash2_detail::pdl_wait();

    // Cooperatively stage H_in[0..H-1] -> clamped FP16 in bank-conflict-free SMEM ONCE!
    for (int chk = 0; chk < n_chunks; ++chk) {
        const int k_off = (chk << 11) + (tid << 3);
        uint4 hpack = make_uint4(0u, 0u, 0u, 0u);
        if (k_off < H) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(H_in + k_off));
            hpack.x = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(raw.x);
            hpack.y = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(raw.y);
            hpack.z = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(raw.z);
            hpack.w = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(raw.w);
        }
        const int dst_swz = tid ^ ((tid >> 3) & 7);
        sh_x[(chk << 8) + dst_swz] = hpack;
    }
    __syncthreads();

    const float s2         = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const float total_mult = s2 * output_multiplier;
    const int lane_swz     = lane & 7;

    float   best_v = -1e30f;
    int32_t best_i = 0x7fffffff;

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int row0 = (tile << 4) + (warp << 1);
        if (row0 >= V_draft) continue;
        const int row1  = row0 + 1;
        const bool r1ok = (row1 < V_draft);

        const uint64_t* wq0 = W_q4 + static_cast<size_t>(row0) * n_g16;
        const uint8_t*  ws0 = W_s1 + static_cast<size_t>(row0) * n_g16;
        const uint64_t* wq1 = W_q4 + static_cast<size_t>(r1ok ? row1 : row0) * n_g16;
        const uint8_t*  ws1 = W_s1 + static_cast<size_t>(r1ok ? row1 : row0) * n_g16;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        for (int chk = 0; chk < n_chunks; ++chk) {
            const int g_base = (chk << 7) + (lane << 2);
            if (g_base < n_g16) {
                const dflash2_detail::u32x8_t w0 = dflash2_detail::ldg256_evict_first(wq0 + g_base);
                const uint32_t s0_raw = dflash2_detail::ldg_u32_l2_256b(
                    reinterpret_cast<const uint32_t*>(ws0 + g_base));
                dflash2_detail::u32x8_t w1{};
                uint32_t s1_raw = 0u;
                if (r1ok) {
                    w1 = dflash2_detail::ldg256_evict_first(wq1 + g_base);
                    s1_raw = dflash2_detail::ldg_u32_l2_256b(
                        reinterpret_cast<const uint32_t*>(ws1 + g_base));
                }

                const float2 sc0_lo = __half22float2(dflash2_detail::dh_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu)));
                const float2 sc0_hi = __half22float2(dflash2_detail::dh_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16)));
                const float2 sc1_lo = __half22float2(dflash2_detail::dh_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu)));
                const float2 sc1_hi = __half22float2(dflash2_detail::dh_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16)));

                const int base_chk = (chk << 8) + (lane << 3);
                __half2 xh[8];
                __half2 wh[8];

                *reinterpret_cast<uint4*>(&xh[0]) = sh_x[base_chk + (0 ^ lane_swz)];
                *reinterpret_cast<uint4*>(&xh[4]) = sh_x[base_chk + (1 ^ lane_swz)];
                dflash2_detail::dh_decode_e2m1x16_u32pair_to_h2(w0.x0, w0.x1, wh);
                acc0 = fmaf(dflash2_detail::dh_dot8_h2(wh, xh), sc0_lo.x, acc0);
                if (r1ok) {
                    dflash2_detail::dh_decode_e2m1x16_u32pair_to_h2(w1.x0, w1.x1, wh);
                    acc1 = fmaf(dflash2_detail::dh_dot8_h2(wh, xh), sc1_lo.x, acc1);
                }

                *reinterpret_cast<uint4*>(&xh[0]) = sh_x[base_chk + (2 ^ lane_swz)];
                *reinterpret_cast<uint4*>(&xh[4]) = sh_x[base_chk + (3 ^ lane_swz)];
                dflash2_detail::dh_decode_e2m1x16_u32pair_to_h2(w0.x2, w0.x3, wh);
                acc0 = fmaf(dflash2_detail::dh_dot8_h2(wh, xh), sc0_lo.y, acc0);
                if (r1ok) {
                    dflash2_detail::dh_decode_e2m1x16_u32pair_to_h2(w1.x2, w1.x3, wh);
                    acc1 = fmaf(dflash2_detail::dh_dot8_h2(wh, xh), sc1_lo.y, acc1);
                }

                *reinterpret_cast<uint4*>(&xh[0]) = sh_x[base_chk + (4 ^ lane_swz)];
                *reinterpret_cast<uint4*>(&xh[4]) = sh_x[base_chk + (5 ^ lane_swz)];
                dflash2_detail::dh_decode_e2m1x16_u32pair_to_h2(w0.x4, w0.x5, wh);
                acc0 = fmaf(dflash2_detail::dh_dot8_h2(wh, xh), sc0_hi.x, acc0);
                if (r1ok) {
                    dflash2_detail::dh_decode_e2m1x16_u32pair_to_h2(w1.x4, w1.x5, wh);
                    acc1 = fmaf(dflash2_detail::dh_dot8_h2(wh, xh), sc1_hi.x, acc1);
                }

                *reinterpret_cast<uint4*>(&xh[0]) = sh_x[base_chk + (6 ^ lane_swz)];
                *reinterpret_cast<uint4*>(&xh[4]) = sh_x[base_chk + (7 ^ lane_swz)];
                dflash2_detail::dh_decode_e2m1x16_u32pair_to_h2(w0.x6, w0.x7, wh);
                acc0 = fmaf(dflash2_detail::dh_dot8_h2(wh, xh), sc0_hi.y, acc0);
                if (r1ok) {
                    dflash2_detail::dh_decode_e2m1x16_u32pair_to_h2(w1.x6, w1.x7, wh);
                    acc1 = fmaf(dflash2_detail::dh_dot8_h2(wh, xh), sc1_hi.y, acc1);
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
        }

        if (lane == 0) {
            const float v0 = acc0 * total_mult;
            if constexpr (FUSED_ARGMAX) {
                if (dflash2_detail::better_pair(v0, row0, best_v, best_i)) { best_v = v0; best_i = row0; }
                if (r1ok) {
                    const float v1 = acc1 * total_mult;
                    if (dflash2_detail::better_pair(v1, row1, best_v, best_i)) { best_v = v1; best_i = row1; }
                }
            } else {
                if (r1ok) {
                    const float v1 = acc1 * total_mult;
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
            }
        }
    }

    if constexpr (FUSED_ARGMAX) {
        __shared__ alignas(16) float   sh_av[8];
        __shared__ alignas(16) int32_t sh_ai[8];
        if (lane == 0) {
            sh_av[warp] = best_v;
            sh_ai[warp] = best_i;
        }
        __syncthreads();
        if (tid < 32) {
            float   bv = (tid < 8) ? sh_av[tid] : -1e30f;
            int32_t bi = (tid < 8) ? sh_ai[tid] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (dflash2_detail::better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            dflash2_detail::pdl_trigger();
            if (tid == 0) {
                part_val[blockIdx.x] = bv;
                part_idx[blockIdx.x] = (bi == 0x7fffffff) ? 0 : bi;
            }
        } else {
            dflash2_detail::pdl_trigger();
        }
    } else {
        dflash2_detail::pdl_trigger();
    }
}

// 11a-fast: 16-lane-per-row T=1 GEMV (`H % 1024 == 0`, `H <= 8192`, e.g. H=3072 -> 3 parallel LDG.256!)
// 16 half-warps x 1 row = 16 rows/tile (3072 tiles for V=49152 -> 1024 CTAs x 3 tiles, <=64 regs, 0 spills!)
template <bool FUSED_ARGMAX>
static __global__ __launch_bounds__(256, 4)
void dflash2_nvfp4_draft_head_t1_hw16_kernel(
    const __nv_bfloat16* __restrict__ H_in,     // [1, H] BF16 (16B aligned, H % 1024 == 0, H <= 8192)
    const uint64_t*      __restrict__ W_q4,     // [V_draft, H/16] uint64_t (32B aligned)
    const uint8_t*       __restrict__ W_s1,     // [V_draft, H/16] uint8_t UE4M3 (4B aligned)
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    float*               __restrict__ Logits,   // [V_draft] FP32 (used iff !FUSED_ARGMAX)
    float*               __restrict__ part_val, // [n_blocks] FP32 (used iff FUSED_ARGMAX)
    int32_t*             __restrict__ part_idx, // [n_blocks] int32 local IDs (used iff FUSED_ARGMAX)
    int V_draft, int H,
    float output_multiplier
) {
    extern __shared__ uint4 sh_x[]; // (H / 8) uint4s (6 KiB for H=3072, 0-way bank conflict!)

    const int tid    = threadIdx.x; // 0..255
    const int hw     = tid >> 4;    // 0..15 half-warp index
    const int hl     = tid & 15;    // 0..15 lane within half-warp
    const int hl_swz = hl & 7;
    const int n_u4   = H >> 3;
    const int n_g16  = H >> 4;
    const int n_steps = H >> 10;    // 3 for H=3072
    const int total_tiles = (V_draft + 15) >> 4;

    dflash2_detail::pdl_wait();

    // Stage H_in[0..H-1] -> clamped FP16 in bank-conflict-free SMEM ONCE!
    for (int u4 = tid; u4 < n_u4; u4 += 256) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(H_in + (u4 << 3)));
        uint4 hpack;
        hpack.x = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(raw.x);
        hpack.y = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(raw.y);
        hpack.z = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(raw.z);
        hpack.w = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(raw.w);
        sh_x[u4 ^ ((u4 >> 3) & 7)] = hpack;
    }
    __syncthreads();

    const float s2         = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const float total_mult = s2 * output_multiplier;

    float   best_v = -1e30f;
    int32_t best_i = 0x7fffffff;

    auto accum_step = [&](int st, const dflash2_detail::u32x8_t& wv, uint32_t sv, float& acc) {
        const float2 sc_lo = __half22float2(dflash2_detail::dh_ue4m3x2_to_h2(static_cast<uint16_t>(sv & 0xFFFFu)));
        const float2 sc_hi = __half22float2(dflash2_detail::dh_ue4m3x2_to_h2(static_cast<uint16_t>(sv >> 16)));
        const int base_u4 = (st << 7) + (hl << 3);
        __half2 xh[8], wh[8];

        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[base_u4 + (0 ^ hl_swz)];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[base_u4 + (1 ^ hl_swz)];
        dflash2_detail::dh_decode_e2m1x16_u32pair_to_h2(wv.x0, wv.x1, wh);
        acc = fmaf(dflash2_detail::dh_dot8_h2(wh, xh), sc_lo.x, acc);

        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[base_u4 + (2 ^ hl_swz)];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[base_u4 + (3 ^ hl_swz)];
        dflash2_detail::dh_decode_e2m1x16_u32pair_to_h2(wv.x2, wv.x3, wh);
        acc = fmaf(dflash2_detail::dh_dot8_h2(wh, xh), sc_lo.y, acc);

        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[base_u4 + (4 ^ hl_swz)];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[base_u4 + (5 ^ hl_swz)];
        dflash2_detail::dh_decode_e2m1x16_u32pair_to_h2(wv.x4, wv.x5, wh);
        acc = fmaf(dflash2_detail::dh_dot8_h2(wh, xh), sc_hi.x, acc);

        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[base_u4 + (6 ^ hl_swz)];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[base_u4 + (7 ^ hl_swz)];
        dflash2_detail::dh_decode_e2m1x16_u32pair_to_h2(wv.x6, wv.x7, wh);
        acc = fmaf(dflash2_detail::dh_dot8_h2(wh, xh), sc_hi.y, acc);
    };

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int row = (tile << 4) + hw;
        const bool rok = (row < V_draft);
        const int r_safe = rok ? row : (V_draft - 1);

        const uint64_t* wq = W_q4 + static_cast<size_t>(r_safe) * n_g16 + (hl << 2);
        const uint8_t*  ws = W_s1 + static_cast<size_t>(r_safe) * n_g16 + (hl << 2);

        float acc = 0.0f;
        if (n_steps == 3) {
            // H == 3072 fast path: issue ALL 3 LDG.256 + 3 LDG.32 (entire 1,536B row!) in flight simultaneously!
            const dflash2_detail::u32x8_t w0 = dflash2_detail::ldg256_evict_first(wq);
            const dflash2_detail::u32x8_t w1 = dflash2_detail::ldg256_evict_first(wq + 64);
            const dflash2_detail::u32x8_t w2 = dflash2_detail::ldg256_evict_first(wq + 128);
            const uint32_t s0 = dflash2_detail::ldg_u32_l2_256b(reinterpret_cast<const uint32_t*>(ws));
            const uint32_t s1 = dflash2_detail::ldg_u32_l2_256b(reinterpret_cast<const uint32_t*>(ws + 64));
            const uint32_t s2_r = dflash2_detail::ldg_u32_l2_256b(reinterpret_cast<const uint32_t*>(ws + 128));
            accum_step(0, w0, s0, acc);
            accum_step(1, w1, s1, acc);
            accum_step(2, w2, s2_r, acc);
        } else {
            dflash2_detail::u32x8_t w_cur = dflash2_detail::ldg256_evict_first(wq);
            uint32_t s_cur = dflash2_detail::ldg_u32_l2_256b(reinterpret_cast<const uint32_t*>(ws));
            #pragma unroll 1
            for (int st = 0; st < n_steps; ++st) {
                dflash2_detail::u32x8_t w_nxt{};
                uint32_t s_nxt = 0u;
                if (st + 1 < n_steps) {
                    const int g_nxt = (st + 1) << 6;
                    w_nxt = dflash2_detail::ldg256_evict_first(wq + g_nxt);
                    s_nxt = dflash2_detail::ldg_u32_l2_256b(reinterpret_cast<const uint32_t*>(ws + g_nxt));
                }
                accum_step(st, w_cur, s_cur, acc);
                w_cur = w_nxt; s_cur = s_nxt;
            }
        }

        // Half-warp reduction (16 lanes -> hl == 0; unconditional across all 32 lanes!)
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }

        if (hl == 0 && rok) {
            const float v0 = acc * total_mult;
            if constexpr (FUSED_ARGMAX) {
                if (dflash2_detail::better_pair(v0, row, best_v, best_i)) { best_v = v0; best_i = row; }
            } else {
                Logits[row] = v0;
            }
        }
    }

    if constexpr (FUSED_ARGMAX) {
        __shared__ alignas(16) float   sh_av[16];
        __shared__ alignas(16) int32_t sh_ai[16];
        if (hl == 0) {
            sh_av[hw] = best_v;
            sh_ai[hw] = best_i;
        }
        __syncthreads();
        if (tid < 32) {
            float   bv = (tid < 16) ? sh_av[tid] : -1e30f;
            int32_t bi = (tid < 16) ? sh_ai[tid] : 0x7fffffff;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (dflash2_detail::better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            dflash2_detail::pdl_trigger();
            if (tid == 0) {
                part_val[blockIdx.x] = bv;
                part_idx[blockIdx.x] = (bi == 0x7fffffff) ? 0 : bi;
            }
        } else {
            dflash2_detail::pdl_trigger();
        }
    } else {
        dflash2_detail::pdl_trigger();
    }
}

// 11b: Blackwell `sm_120a` HBM-Roofline 2-Stage `cp.async` Pipelined `m16n8k16` FP16-TC NVFP4 Draft Head
//      - `tc8_kernel` (`T=2..8`):  `4M x 1K` (128T), `BM_N=64, BK=128`, 16 KiB SMEM (6 CTAs/SM -> 1-WAVE fit!),
//        pre-converted FP16 `sh.k.x` (zero inner-loop BF16->FP16 ALU!), 32B-coalesced W_s1 every 4 K-tiles,
//        ZERO K-warp SMEM reduction!
//      - `tc16_kernel` (`T=9..16`): `4M x 2K` (256T), `BM_N=64, BK=256`, 36 KiB SMEM (2 CTAs/SM = 16 warps/SM,
//        half the barriers!), pre-converted FP16 `sh.k.x`, 32B-coalesced W_s1 every 2 K-tiles (512 K!),
//        bank-conflict-free K-warp merge + coalesced `float4` Logits or 16-lane exact FusedArgmax!
//      - ZERO `L2::cache_hint` PTX -> 0 `[R+UR]` SASS traps on CUDA 13.2 `sm_120a`!
template <bool FUSED_ARGMAX>
static __global__ __launch_bounds__(128, 5)
void dflash2_nvfp4_draft_head_tc8_kernel(
    const __nv_bfloat16* __restrict__ H_in,     // [T, H] BF16 (16B aligned, T in [1..8])
    const uint64_t*      __restrict__ W_q4,     // [V_draft, H/16] uint64_t (16B aligned)
    const uint8_t*       __restrict__ W_s1,     // [V_draft, H/16] uint8_t UE4M3 (16B aligned)
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    float*               __restrict__ Logits,   // [T, V_draft] FP32 (used iff !FUSED_ARGMAX)
    float*               __restrict__ part_val, // [T, n_blocks] FP32 (used iff FUSED_ARGMAX)
    int32_t*             __restrict__ part_idx, // [T, n_blocks] int32 local IDs (used iff FUSED_ARGMAX)
    int T, int V_draft, int H,
    float output_multiplier
) {
    constexpr int T_MAX = 8;
    constexpr int BM_N  = 64;

    const int total_tiles = (V_draft + BM_N - 1) / BM_N;
    if (static_cast<int>(blockIdx.x) >= total_tiles) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3 (16 vocab rows per warp, K_WARPS=1 -> zero K-reduction!)
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    const int n_k128     = H >> 7;
    const size_t k_bytes = static_cast<size_t>(H >> 1);
    const size_t k_s1    = static_cast<size_t>(H >> 4);
    const uint8_t* W_u8  = reinterpret_cast<const uint8_t*>(W_q4);

    union alignas(16) ShDraftHead8 {
        struct {
            alignas(16) uint8_t  w[2][BM_N][64];    // 8 KiB (64 rows x 64 B = 128 weights)
            alignas(16) uint16_t x[2][T_MAX][128];  // 4 KiB (pre-converted clamped FP16!)
            alignas(16) uint8_t  s1[2][BM_N][32];   // 4 KiB (32B coalesced per 4 K-tiles = 512 K)
        } k;
        alignas(16) float ep[4][8][17];             // 2.1 KiB (coalesced epilogue)
        struct {
            alignas(16) float   v[4][T_MAX];
            alignas(16) int32_t i[4][T_MAX];
        } arg;
    };
    __shared__ alignas(16) ShDraftHead8 sh;

    const float s2         = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const float total_mult = s2 * output_multiplier;

    const int w_r0   = tid >> 2;        // 0..31
    const int w_r1   = w_r0 + 32;       // 32..63
    const int w_c16  = tid & 3;         // 0..3
    const int w_swz0 = (w_c16 ^ (w_r0 & 3)) << 4;
    const int w_swz1 = (w_c16 ^ (w_r1 & 3)) << 4;
    const int s_r    = tid >> 1;        // 0..63
    const int s_h    = tid & 1;         // 0..1
    const int xr     = tid >> 4;        // 0..7
    const int xc16   = tid & 15;        // 0..15
    const int x_swz  = (xc16 ^ xr) * 8;

    const int b_lr0    = lane & 7;
    const int b_sub    = (lane >> 3) & 1;
    const int r_base_w = warp << 4;

    dflash2_detail::pdl_wait();

    float   run_v0 = -1e30f, run_v1 = -1e30f;
    int32_t run_i0 = 0x7fffffff, run_i1 = 0x7fffffff;

    const int tile_step = FUSED_ARGMAX ? static_cast<int>(gridDim.x) : total_tiles;
    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += tile_step) {
        const int row_base = tile * BM_N;
        const int v_base   = row_base + r_base_w;

        const uint8_t* w_ptr0 = W_u8 + static_cast<size_t>(min(row_base + w_r0, V_draft - 1)) * k_bytes + (w_c16 << 4);
        const uint8_t* w_ptr1 = W_u8 + static_cast<size_t>(min(row_base + w_r1, V_draft - 1)) * k_bytes + (w_c16 << 4);
        const uint8_t* s_ptr  = W_s1 + static_cast<size_t>(min(row_base + s_r,  V_draft - 1)) * k_s1 + (s_h << 4);

        auto issue_tile = [&]<int STAGE, bool LOAD_S1>(int ki_idx, int s1_st) {
            const int k0    = ki_idx << 7;
            const size_t kb = static_cast<size_t>(k0 >> 1);
            dflash2_detail::cp_async_cg_16_l2_256b(&sh.k.w[STAGE][w_r0][w_swz0], w_ptr0 + kb);
            dflash2_detail::cp_async_cg_16_l2_256b(&sh.k.w[STAGE][w_r1][w_swz1], w_ptr1 + kb);
            if constexpr (LOAD_S1) {
                if (s_h == 0 || (k0 + 256 < H)) {
                    dflash2_detail::cp_async_cg_16_l2_256b(
                        &sh.k.s1[s1_st][s_r][s_h << 4], s_ptr + static_cast<size_t>(k0 >> 4));
                }
            }
            dflash2_detail::cp_async_commit();
            // Convert X (BF16 -> clamped FP16) ONCE per CTA into SMEM while W DMA is in flight!
            uint4 hp = make_uint4(0u, 0u, 0u, 0u);
            if (xr < T) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                    H_in + static_cast<size_t>(xr) * H + k0 + xc16 * 8));
                hp.x = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(raw.x);
                hp.y = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(raw.y);
                hp.z = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(raw.z);
                hp.w = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(raw.w);
            }
            *reinterpret_cast<uint4*>(&sh.k.x[STAGE][xr][x_swz]) = hp;
        };

        float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        auto compute_tile = [&]<int STAGE>(int s1_st, int s1_quad) {
            const int s1_base = s1_quad << 3;
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int s1_off = s1_base + (kh << 2);
                const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g][s1_off]);
                const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g + 8][s1_off]);
                const __half2 s0_01 = dflash2_detail::dh_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu));
                const __half2 s0_23 = dflash2_detail::dh_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16));
                const __half2 s1_01 = dflash2_detail::dh_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu));
                const __half2 s1_23 = dflash2_detail::dh_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16));

                #pragma unroll
                for (int ks_i = 0; ks_i < 4; ++ks_i) {
                    const int kc    = (kh << 6) + (ks_i << 4);
                    const int kb    = kc >> 1;
                    const int swz_w = (((kb >> 4) ^ (g & 3)) << 4) + (kb & 8);
                    const int c16_x = kc >> 3;

                    const __half2 sc0 = (ks_i == 0) ? __low2half2(s0_01) : (ks_i == 1) ? __high2half2(s0_01)
                                      : (ks_i == 2) ? __low2half2(s0_23) : __high2half2(s0_23);
                    const __half2 sc1 = (ks_i == 0) ? __low2half2(s1_01) : (ks_i == 1) ? __high2half2(s1_01)
                                      : (ks_i == 2) ? __low2half2(s1_23) : __high2half2(s1_23);

                    const int sc_x = ((c16_x + b_sub) ^ b_lr0) * 8;
                    uint32_t b0, b1;
                    const uint32_t x_saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[STAGE][b_lr0][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(x_saddr));
#else
                    b0 = b1 = 0u; (void)x_saddr;
#endif
                    const uint32_t a0 = dflash2_detail::dh_hmul2_u32(
                        dflash2_detail::dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g][swz_w + t]), sc0);
                    const uint32_t a1 = dflash2_detail::dh_hmul2_u32(
                        dflash2_detail::dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g + 8][swz_w + t]), sc1);
                    const uint32_t a2 = dflash2_detail::dh_hmul2_u32(
                        dflash2_detail::dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g][swz_w + 4 + t]), sc0);
                    const uint32_t a3 = dflash2_detail::dh_hmul2_u32(
                        dflash2_detail::dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g + 8][swz_w + 4 + t]), sc1);

                    dflash2_detail::dh_mma_m16n8k16_f16(tot[0], tot[1], tot[2], tot[3], a0, a1, a2, a3, b0, b1);
                }
            }
        };

        issue_tile.template operator()<0, true>(0, 0);
        dflash2_detail::cp_async_wait<0>();
        __syncthreads();

        int ki = 0;
        #pragma unroll 1
        for (; ki + 4 < n_k128; ki += 4) {
            const int s1_cur = (ki >> 2) & 1;
            const int s1_nxt = s1_cur ^ 1;

            issue_tile.template operator()<1, false>(ki + 1, s1_cur);
            compute_tile.template operator()<0>(s1_cur, 0);
            dflash2_detail::cp_async_wait<0>();
            __syncthreads();

            issue_tile.template operator()<0, false>(ki + 2, s1_cur);
            compute_tile.template operator()<1>(s1_cur, 1);
            dflash2_detail::cp_async_wait<0>();
            __syncthreads();

            issue_tile.template operator()<1, false>(ki + 3, s1_cur);
            compute_tile.template operator()<0>(s1_cur, 2);
            dflash2_detail::cp_async_wait<0>();
            __syncthreads();

            issue_tile.template operator()<0, true>(ki + 4, s1_nxt);
            compute_tile.template operator()<1>(s1_cur, 3);
            dflash2_detail::cp_async_wait<0>();
            __syncthreads();
        }
        {
            const int s1_cur = (ki >> 2) & 1;
            const int rem    = n_k128 - ki;
            if (rem >= 2) {
                issue_tile.template operator()<1, false>(ki + 1, s1_cur);
                compute_tile.template operator()<0>(s1_cur, 0);
                dflash2_detail::cp_async_wait<0>();
                __syncthreads();
                if (rem >= 3) {
                    issue_tile.template operator()<0, false>(ki + 2, s1_cur);
                    compute_tile.template operator()<1>(s1_cur, 1);
                    dflash2_detail::cp_async_wait<0>();
                    __syncthreads();
                    if (rem == 4) {
                        issue_tile.template operator()<1, false>(ki + 3, s1_cur);
                        compute_tile.template operator()<0>(s1_cur, 2);
                        dflash2_detail::cp_async_wait<0>();
                        __syncthreads();
                        compute_tile.template operator()<1>(s1_cur, 3);
                    } else {
                        compute_tile.template operator()<0>(s1_cur, 2);
                    }
                } else {
                    compute_tile.template operator()<1>(s1_cur, 1);
                }
            } else {
                compute_tile.template operator()<0>(s1_cur, 0);
            }
        }

        if constexpr (FUSED_ARGMAX) {
            const int r0 = v_base + g;
            const int r1 = v_base + 8 + g;
            const int tok0 = t << 1;
            const int tok1 = tok0 + 1;
            {
                float   bv = -1e30f;
                int32_t bi = 0x7fffffff;
                if (tok0 < T) {
                    if (r0 < V_draft) { bv = tot[0] * total_mult; bi = r0; }
                    if (r1 < V_draft) {
                        const float v1 = tot[2] * total_mult;
                        if (dflash2_detail::better_pair(v1, r1, bv, bi)) { bv = v1; bi = r1; }
                    }
                }
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (dflash2_detail::better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
                }
                if (g == 0 && tok0 < T && dflash2_detail::better_pair(bv, bi, run_v0, run_i0)) { run_v0 = bv; run_i0 = bi; }
            }
            {
                float   bv = -1e30f;
                int32_t bi = 0x7fffffff;
                if (tok1 < T) {
                    if (r0 < V_draft) { bv = tot[1] * total_mult; bi = r0; }
                    if (r1 < V_draft) {
                        const float v1 = tot[3] * total_mult;
                        if (dflash2_detail::better_pair(v1, r1, bv, bi)) { bv = v1; bi = r1; }
                    }
                }
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (dflash2_detail::better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
                }
                if (g == 0 && tok1 < T && dflash2_detail::better_pair(bv, bi, run_v1, run_i1)) { run_v1 = bv; run_i1 = bi; }
            }
            if (tile + tile_step < total_tiles) {
                __syncthreads();
            }
        } else {
            __syncthreads();
            sh.ep[warp][t << 1][g]           = tot[0] * total_mult;
            sh.ep[warp][(t << 1) + 1][g]     = tot[1] * total_mult;
            sh.ep[warp][t << 1][g + 8]       = tot[2] * total_mult;
            sh.ep[warp][(t << 1) + 1][g + 8] = tot[3] * total_mult;
            __syncwarp();
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int flat = lane + (p << 5);
                const int tok  = flat >> 3;
                const int c2   = (flat & 7) << 1;
                const int col  = v_base + c2;
                if (tok < T && col < V_draft) {
                    float* dst = Logits + static_cast<size_t>(tok) * V_draft + col;
                    const float v0 = sh.ep[warp][tok][c2];
                    if (col + 1 < V_draft) {
                        const float v1 = sh.ep[warp][tok][c2 + 1];
                        if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
                            *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
                        } else { dst[0] = v0; dst[1] = v1; }
                    } else { dst[0] = v0; }
                }
            }
        }
    }

    if constexpr (FUSED_ARGMAX) {
        __syncthreads();
        if (g == 0) {
            sh.arg.v[warp][t << 1]       = run_v0; sh.arg.i[warp][t << 1]       = run_i0;
            sh.arg.v[warp][(t << 1) + 1] = run_v1; sh.arg.i[warp][(t << 1) + 1] = run_i1;
        }
        __syncthreads();
        dflash2_detail::pdl_trigger();
        if (tid < T) {
            float   bv = sh.arg.v[0][tid];
            int32_t bi = sh.arg.i[0][tid];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                const float   ov = sh.arg.v[w][tid];
                const int32_t oi = sh.arg.i[w][tid];
                if (dflash2_detail::better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            const size_t out_off = static_cast<size_t>(tid) * static_cast<size_t>(gridDim.x) + blockIdx.x;
            part_val[out_off] = bv;
            part_idx[out_off] = (bi == 0x7fffffff) ? 0 : bi;
        }
    } else {
        dflash2_detail::pdl_trigger();
    }
}

template <bool FUSED_ARGMAX>
static __global__ __launch_bounds__(256, 2)
void dflash2_nvfp4_draft_head_tc16_kernel(
    const __nv_bfloat16* __restrict__ H_in,     // [T, H] BF16 (16B aligned, T in [9..16])
    const uint64_t*      __restrict__ W_q4,     // [V_draft, H/16] uint64_t (16B aligned)
    const uint8_t*       __restrict__ W_s1,     // [V_draft, H/16] uint8_t UE4M3 (16B aligned)
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    float*               __restrict__ Logits,   // [T, V_draft] FP32 (used iff !FUSED_ARGMAX)
    float*               __restrict__ part_val, // [T, n_blocks] FP32 (used iff FUSED_ARGMAX)
    int32_t*             __restrict__ part_idx, // [T, n_blocks] int32 local IDs (used iff FUSED_ARGMAX)
    int T, int V_draft, int H,
    float output_multiplier
) {
    constexpr int T_MAX = 16;
    constexpr int BM_N  = 64;

    const int total_tiles = (V_draft + BM_N - 1) / BM_N;
    if (static_cast<int>(blockIdx.x) >= total_tiles) return;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int kw   = warp >> 2;   // 0..1 (K-half warp: 128 K each -> 256 K/tile!)
    const int mw   = warp & 3;    // 0..3 (16 vocab rows per M-warp -> 64 rows/CTA!)
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    const int n_k256     = H >> 8;
    const size_t k_bytes = static_cast<size_t>(H >> 1);
    const size_t k_s1    = static_cast<size_t>(H >> 4);
    const uint8_t* W_u8  = reinterpret_cast<const uint8_t*>(W_q4);

    union alignas(16) ShDraftHead16 {
        struct {
            alignas(16) uint8_t  w[2][BM_N][128];   // 16 KiB (64 rows x 128 B = 256 weights)
            alignas(16) uint16_t x[2][T_MAX][256];  // 16 KiB (pre-converted clamped FP16!)
            alignas(16) uint8_t  s1[2][BM_N][32];   //  4 KiB (32B coalesced per 2 K-tiles = 512 K)
        } k;
        alignas(16) float red[2][T_MAX][BM_N + 4];  //  8.5 KiB (0-way bank-conflict K-warp merge!)
    };
    __shared__ alignas(16) ShDraftHead16 sh;

    const float s2         = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const float total_mult = s2 * output_multiplier;

    const int w_r0   = tid >> 3;        // 0..31
    const int w_r1   = w_r0 + 32;       // 32..63
    const int w_c16  = tid & 7;         // 0..7 (8 x 16B chunks = 128B BK=256 weight row)
    const int w_swz0 = (w_c16 ^ (w_r0 & 7)) << 4;
    const int w_swz1 = (w_c16 ^ (w_r1 & 7)) << 4;
    const int s_r    = tid >> 1;        // 0..63 (active iff tid < 128)
    const int s_h    = tid & 1;         // 0..1 (32B coalesced per row = 512 K!)

    const int a_row    = lane & 15;
    const int a_sub    = (lane >> 4) & 1;
    const int r_base_w = mw << 4;
    const int ep_tok   = tid >> 4;      // 0..15
    const int ep_hl    = tid & 15;      // 0..15

    dflash2_detail::pdl_wait();

    float   run_v = -1e30f;
    int32_t run_i = 0x7fffffff;

    const int tile_step = FUSED_ARGMAX ? static_cast<int>(gridDim.x) : total_tiles;
    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += tile_step) {
        const int row_base = tile * BM_N;

        const uint8_t* w_ptr0 = W_u8 + static_cast<size_t>(min(row_base + w_r0, V_draft - 1)) * k_bytes + (w_c16 << 4);
        const uint8_t* w_ptr1 = W_u8 + static_cast<size_t>(min(row_base + w_r1, V_draft - 1)) * k_bytes + (w_c16 << 4);
        const uint8_t* s_ptr  = W_s1 + static_cast<size_t>(min(row_base + (s_r & 63), V_draft - 1)) * k_s1 + (s_h << 4);

        auto issue_tile = [&]<int STAGE, bool LOAD_S1>(int ki_idx, int s1_st) {
            const int k0    = ki_idx << 8;
            const size_t kb = static_cast<size_t>(k0 >> 1);
            dflash2_detail::cp_async_cg_16_l2_256b(&sh.k.w[STAGE][w_r0][w_swz0], w_ptr0 + kb);
            dflash2_detail::cp_async_cg_16_l2_256b(&sh.k.w[STAGE][w_r1][w_swz1], w_ptr1 + kb);
            if constexpr (LOAD_S1) {
                if (tid < 128 && (s_h == 0 || (k0 + 256 < H))) {
                    dflash2_detail::cp_async_cg_16_l2_256b(
                        &sh.k.s1[s1_st][s_r][s_h << 4], s_ptr + static_cast<size_t>(k0 >> 4));
                }
            }
            dflash2_detail::cp_async_commit();
            // Convert X (BF16 -> clamped FP16) ONCE per CTA into SMEM while W DMA is in flight!
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + (p << 8);
                const int xr  = idx >> 5;   // 0..15
                const int c16 = idx & 31;   // 0..31
                uint4 hp = make_uint4(0u, 0u, 0u, 0u);
                if (xr < T) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                        H_in + static_cast<size_t>(xr) * H + k0 + c16 * 8));
                    hp.x = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(raw.x);
                    hp.y = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(raw.y);
                    hp.z = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(raw.z);
                    hp.w = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(raw.w);
                }
                *reinterpret_cast<uint4*>(&sh.k.x[STAGE][xr][(c16 ^ (xr & 7)) * 8]) = hp;
            }
        };

        float tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        auto compute_tile = [&]<int STAGE>(int s1_st, int s1_half) {
            const int s1_base = (s1_half << 4) + (kw << 3);
            const int k_base  = kw << 7;
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int s1_off = s1_base + (kh << 2);
                const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g][s1_off]);
                const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g + 8][s1_off]);
                const __half2 s0_01 = dflash2_detail::dh_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu));
                const __half2 s0_23 = dflash2_detail::dh_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16));
                const __half2 s1_01 = dflash2_detail::dh_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu));
                const __half2 s1_23 = dflash2_detail::dh_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16));

                #pragma unroll
                for (int ks_i = 0; ks_i < 4; ++ks_i) {
                    const int kc    = k_base + (kh << 6) + (ks_i << 4);
                    const int kb    = kc >> 1;
                    const int swz_w = (((kb >> 4) ^ g) << 4) + (kb & 8);
                    const int c16_x = kc >> 3;

                    const __half2 sc0 = (ks_i == 0) ? __low2half2(s0_01) : (ks_i == 1) ? __high2half2(s0_01)
                                      : (ks_i == 2) ? __low2half2(s0_23) : __high2half2(s0_23);
                    const __half2 sc1 = (ks_i == 0) ? __low2half2(s1_01) : (ks_i == 1) ? __high2half2(s1_01)
                                      : (ks_i == 2) ? __low2half2(s1_23) : __high2half2(s1_23);

                    const int sc_x = ((c16_x + a_sub) ^ (a_row & 7)) * 8;
                    uint32_t a0, a1, a2, a3;
                    const uint32_t x_saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[STAGE][a_row][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(x_saddr));
#else
                    a0 = a1 = a2 = a3 = 0u; (void)x_saddr;
#endif
                    const uint32_t b00 = dflash2_detail::dh_hmul2_u32(
                        dflash2_detail::dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g][swz_w + t]), sc0);
                    const uint32_t b01 = dflash2_detail::dh_hmul2_u32(
                        dflash2_detail::dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g][swz_w + 4 + t]), sc0);
                    const uint32_t b10 = dflash2_detail::dh_hmul2_u32(
                        dflash2_detail::dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g + 8][swz_w + t]), sc1);
                    const uint32_t b11 = dflash2_detail::dh_hmul2_u32(
                        dflash2_detail::dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g + 8][swz_w + 4 + t]), sc1);

                    dflash2_detail::dh_mma_m16n8k16_f16(
                        tot[0][0], tot[0][1], tot[0][2], tot[0][3], a0, a1, a2, a3, b00, b01);
                    dflash2_detail::dh_mma_m16n8k16_f16(
                        tot[1][0], tot[1][1], tot[1][2], tot[1][3], a0, a1, a2, a3, b10, b11);
                }
            }
        };

        issue_tile.template operator()<0, true>(0, 0);
        dflash2_detail::cp_async_wait<0>();
        __syncthreads();

        int ki = 0;
        #pragma unroll 1
        for (; ki + 2 < n_k256; ki += 2) {
            const int s1_cur = (ki >> 1) & 1;
            const int s1_nxt = s1_cur ^ 1;

            issue_tile.template operator()<1, false>(ki + 1, s1_cur);
            compute_tile.template operator()<0>(s1_cur, 0);
            dflash2_detail::cp_async_wait<0>();
            __syncthreads();

            issue_tile.template operator()<0, true>(ki + 2, s1_nxt);
            compute_tile.template operator()<1>(s1_cur, 1);
            dflash2_detail::cp_async_wait<0>();
            __syncthreads();
        }
        {
            const int s1_cur = (ki >> 1) & 1;
            if (ki + 1 < n_k256) {
                issue_tile.template operator()<1, false>(ki + 1, s1_cur);
                compute_tile.template operator()<0>(s1_cur, 0);
                dflash2_detail::cp_async_wait<0>();
                __syncthreads();
                compute_tile.template operator()<1>(s1_cur, 1);
            } else {
                compute_tile.template operator()<0>(s1_cur, 0);
            }
        }

        // Bank-conflict-free K-warp merge via `sh.red[2][16][68]`
        __syncthreads();
        const int col0 = r_base_w + (t << 1);
        const int col1 = col0 + 8;
        sh.red[kw][g][col0]         = tot[0][0]; sh.red[kw][g][col0 + 1]     = tot[0][1];
        sh.red[kw][g + 8][col0]     = tot[0][2]; sh.red[kw][g + 8][col0 + 1] = tot[0][3];
        sh.red[kw][g][col1]         = tot[1][0]; sh.red[kw][g][col1 + 1]     = tot[1][1];
        sh.red[kw][g + 8][col1]     = tot[1][2]; sh.red[kw][g + 8][col1 + 1] = tot[1][3];
        __syncthreads();

        const int ep_c4 = ep_hl << 2;
        const int col   = row_base + ep_c4;
        const float v0  = (sh.red[0][ep_tok][ep_c4 + 0] + sh.red[1][ep_tok][ep_c4 + 0]) * total_mult;
        const float v1  = (sh.red[0][ep_tok][ep_c4 + 1] + sh.red[1][ep_tok][ep_c4 + 1]) * total_mult;
        const float v2  = (sh.red[0][ep_tok][ep_c4 + 2] + sh.red[1][ep_tok][ep_c4 + 2]) * total_mult;
        const float v3  = (sh.red[0][ep_tok][ep_c4 + 3] + sh.red[1][ep_tok][ep_c4 + 3]) * total_mult;

        if constexpr (FUSED_ARGMAX) {
            float   bv = -1e30f;
            int32_t bi = 0x7fffffff;
            if (ep_tok < T) {
                auto chk = [&](float v, int32_t idx) {
                    if (idx < V_draft && dflash2_detail::better_pair(v, idx, bv, bi)) { bv = v; bi = idx; }
                };
                chk(v0, col + 0);
                chk(v1, col + 1);
                chk(v2, col + 2);
                chk(v3, col + 3);
            }
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (dflash2_detail::better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (ep_hl == 0 && ep_tok < T && dflash2_detail::better_pair(bv, bi, run_v, run_i)) {
                run_v = bv; run_i = bi;
            }
            if (tile + tile_step < total_tiles) {
                __syncthreads();
            }
        } else {
            if (ep_tok < T && col < V_draft) {
                float* dst = Logits + static_cast<size_t>(ep_tok) * V_draft + col;
                if (col + 3 < V_draft && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                    *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
                } else {
                    dst[0] = v0;
                    if (col + 1 < V_draft) dst[1] = v1;
                    if (col + 2 < V_draft) dst[2] = v2;
                    if (col + 3 < V_draft) dst[3] = v3;
                }
            }
        }
    }

    dflash2_detail::pdl_trigger();
    if constexpr (FUSED_ARGMAX) {
        if (ep_hl == 0 && ep_tok < T) {
            const size_t out_off = static_cast<size_t>(ep_tok) * static_cast<size_t>(gridDim.x) + blockIdx.x;
            part_val[out_off] = run_v;
            part_idx[out_off] = (run_i == 0x7fffffff) ? 0 : run_i;
        }
    }
}

// Stage 2: Deterministic single-CTA reduction over `n_blocks` partials + `vocab_ids[local_id]` global-ID remap!
static __global__ __launch_bounds__(256, 4)
void dflash2_nvfp4_draft_head_argmax_stage2_kernel(
    const float*   __restrict__ part_val,       // [T, n_blocks]
    const int32_t* __restrict__ part_idx,       // [T, n_blocks] local IDs
    const int32_t* __restrict__ vocab_ids,      // [V_draft] (nullable -> identity)
    int32_t*       __restrict__ out_global_ids, // [T]
    float*         __restrict__ out_max_logits, // [T] (nullable)
    int n_blocks
) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    dflash2_detail::pdl_wait();

    const float*   vr = part_val + static_cast<size_t>(tok) * n_blocks;
    const int32_t* ir = part_idx + static_cast<size_t>(tok) * n_blocks;

    float   bv = -1e30f;
    int32_t bi = 0x7fffffff;
    for (int i = tid; i < n_blocks; i += 256) {
        const float   v = __ldg(vr + i);
        const int32_t id = __ldg(ir + i);
        if (dflash2_detail::better_pair(v, id, bv, bi)) { bv = v; bi = id; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (dflash2_detail::better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }

    __shared__ alignas(16) float   sh_v[8];
    __shared__ alignas(16) int32_t sh_i[8];
    if (lane == 0) { sh_v[warp] = bv; sh_i[warp] = bi; }
    __syncthreads();

    if (tid < 32) {
        float   fv = (tid < 8) ? sh_v[tid] : -1e30f;
        int32_t fi = (tid < 8) ? sh_i[tid] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, fv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, fi, off);
            if (dflash2_detail::better_pair(ov, oi, fv, fi)) { fv = ov; fi = oi; }
        }
        dflash2_detail::pdl_trigger();
        if (tid == 0) {
            const int32_t local_id  = (fi == 0x7fffffff) ? 0 : fi;
            const int32_t global_id = (vocab_ids != nullptr) ? __ldg(vocab_ids + local_id) : local_id;
            out_global_ids[tok] = global_id;
            if (out_max_logits != nullptr) out_max_logits[tok] = fv;
        }
    } else {
        dflash2_detail::pdl_trigger();
    }
}

// Generic fallback NVFP4 draft head for arbitrary H % 16 == 0 / unaligned pointers
static __global__ __launch_bounds__(128, 4)
void dflash2_nvfp4_draft_head_fallback_kernel(
    const __nv_bfloat16* __restrict__ H_in,     // [T, H]
    const uint64_t*      __restrict__ W_q4,     // [V_draft, H/16]
    const uint8_t*       __restrict__ W_s1,     // [V_draft, H/16]
    const float*         __restrict__ W_s2,     // [1]
    float*               __restrict__ Logits,   // [T, V_draft]
    int T, int V_draft, int H,
    float output_multiplier
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int tok  = static_cast<int>(blockIdx.y);
    if (row >= V_draft || tok >= T) return;

    dflash2_detail::pdl_wait();
    const int n_g16 = H >> 4;
    const uint64_t* wq = W_q4 + static_cast<size_t>(row) * n_g16;
    const uint8_t*  ws = W_s1 + static_cast<size_t>(row) * n_g16;
    const __nv_bfloat16* xr = H_in + static_cast<size_t>(tok) * H;

    float acc = 0.0f;
    for (int g = lane; g < n_g16; g += 32) {
        const uint64_t q16 = __ldg(wq + g);
        const uint16_t s_u16 = static_cast<uint16_t>(__ldg(ws + g));
        const float s1 = __low2float(dflash2_detail::dh_ue4m3x2_to_h2(s_u16));
        __half2 wh[8];
        dflash2_detail::dh_decode_e2m1x16_u32pair_to_h2(
            static_cast<uint32_t>(q16), static_cast<uint32_t>(q16 >> 32), wh);
        __half2 xh[8];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(xr + g * 16 + p * 2);
            const float2 f2 = __bfloat1622float2(b2);
            xh[p] = __floats2half2_rn(fmaxf(-65504.0f, fminf(65504.0f, f2.x)),
                                      fmaxf(-65504.0f, fminf(65504.0f, f2.y)));
        }
        acc = fmaf(dflash2_detail::dh_dot8_h2(wh, xh), s1, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        Logits[static_cast<size_t>(tok) * V_draft + row] = acc * (s2 * output_multiplier);
    }
    dflash2_detail::pdl_trigger();
}

static __global__ __launch_bounds__(256, 4)
void dflash2_nvfp4_draft_head_argmax_fallback_kernel(
    const __nv_bfloat16* __restrict__ H_in,     // [T, H]
    const uint64_t*      __restrict__ W_q4,     // [V_draft, H/16]
    const uint8_t*       __restrict__ W_s1,     // [V_draft, H/16]
    const float*         __restrict__ W_s2,     // [1]
    float*               __restrict__ part_val, // [T, n_blocks]
    int32_t*             __restrict__ part_idx, // [T, n_blocks]
    int T, int V_draft, int H,
    float output_multiplier
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok  = static_cast<int>(blockIdx.y);
    if (tok >= T) return;

    dflash2_detail::pdl_wait();
    const int n_g16 = H >> 4;
    const __nv_bfloat16* xr = H_in + static_cast<size_t>(tok) * H;
    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const float total_mult = s2 * output_multiplier;

    float   best_v = -1e30f;
    int32_t best_i = 0x7fffffff;
    for (int row = static_cast<int>(blockIdx.x) * 8 + warp; row < V_draft; row += static_cast<int>(gridDim.x) * 8) {
        const uint64_t* wq = W_q4 + static_cast<size_t>(row) * n_g16;
        const uint8_t*  ws = W_s1 + static_cast<size_t>(row) * n_g16;
        float acc = 0.0f;
        for (int g = lane; g < n_g16; g += 32) {
            const uint64_t q16 = __ldg(wq + g);
            const float s1 = __low2float(dflash2_detail::dh_ue4m3x2_to_h2(static_cast<uint16_t>(__ldg(ws + g))));
            __half2 wh[8];
            dflash2_detail::dh_decode_e2m1x16_u32pair_to_h2(
                static_cast<uint32_t>(q16), static_cast<uint32_t>(q16 >> 32), wh);
            __half2 xh[8];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + g * 16 + p * 2));
                xh[p] = __floats2half2_rn(fmaxf(-65504.0f, fminf(65504.0f, f2.x)),
                                          fmaxf(-65504.0f, fminf(65504.0f, f2.y)));
            }
            acc = fmaf(dflash2_detail::dh_dot8_h2(wh, xh), s1, acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) {
            const float v = acc * total_mult;
            if (dflash2_detail::better_pair(v, row, best_v, best_i)) { best_v = v; best_i = row; }
        }
    }
    __shared__ alignas(16) float   sh_v[8];
    __shared__ alignas(16) int32_t sh_i[8];
    if (lane == 0) { sh_v[warp] = best_v; sh_i[warp] = best_i; }
    __syncthreads();
    if (tid < 32) {
        float   fv = (tid < 8) ? sh_v[tid] : -1e30f;
        int32_t fi = (tid < 8) ? sh_i[tid] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, fv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, fi, off);
            if (dflash2_detail::better_pair(ov, oi, fv, fi)) { fv = ov; fi = oi; }
        }
        dflash2_detail::pdl_trigger();
        if (tid == 0) {
            const size_t out_off = static_cast<size_t>(tok) * static_cast<size_t>(gridDim.x) + blockIdx.x;
            part_val[out_off] = fv;
            part_idx[out_off] = (fi == 0x7fffffff) ? 0 : fi;
        }
    } else {
        dflash2_detail::pdl_trigger();
    }
}

// Public Launcher 1: High-Throughput NVFP4 Top-48K Draft Head -> FP32 Logits[T, V_draft]
// Pairs directly with `launch_dflash2_candidate_selector[_dev](..., vocab_ids, V_global)`!
inline void launch_dflash2_nvfp4_draft_head_logits(
    const __nv_bfloat16* H_in,    // [T, H] BF16
    const uint64_t*      W_q4,    // [V_draft, H/16] uint64_t (= [V_draft, H/2] uint8_t E2M1x2)
    const uint8_t*       W_s1,    // [V_draft, H/16] uint8_t UE4M3
    const float*         W_s2,    // [1] FP32 global scale (nullable -> 1.0f)
    float*               Logits,  // [T, V_draft] FP32
    int T, int V_draft, int H,
    float output_multiplier = 1.0f,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || V_draft <= 0 || H <= 0) return;
    const bool use_pdl   = optc_muse_dflash_pdl();
    const bool w_al_t1   = ((reinterpret_cast<uintptr_t>(W_q4) & 31u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(W_s1) &  3u) == 0u);
    const bool w_al_tc   = ((reinterpret_cast<uintptr_t>(W_q4) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(W_s1) & 15u) == 0u);
    const bool x_aligned = ((reinterpret_cast<uintptr_t>(H_in) & 15u) == 0u);

    auto launch_t1_logits = [&](const __nv_bfloat16* x_ptr, float* lg_ptr) {
        if (((H & 1023) == 0) && H <= 8192) {
            const size_t smem_b   = static_cast<size_t>(H) * 2ULL; // 6 KiB for H=3072
            const int total_tiles = (V_draft + 15) >> 4;
            // 1024 evenly divides 3072 (V=49152) -> 3.000 tiles/CTA, 6 CTAs/SM max occupancy!
            const int n_blocks    = (total_tiles < 1024) ? total_tiles : 1024;
            dflash2_detail::launch_pdl(
                use_pdl, dim3(n_blocks), dim3(256), smem_b, stream,
                dflash2_nvfp4_draft_head_t1_hw16_kernel<false>,
                x_ptr, W_q4, W_s1, W_s2, lg_ptr, nullptr, nullptr, V_draft, H, output_multiplier);
        } else {
            const int n_chunks    = (H + 2047) >> 11;
            const size_t smem_b   = static_cast<size_t>(n_chunks) * 4096ULL;
            const int total_tiles = (V_draft + 15) >> 4;
            const int n_blocks    = (total_tiles < 512) ? total_tiles : 512;
            dflash2_detail::launch_pdl(
                use_pdl, dim3(n_blocks), dim3(256), smem_b, stream,
                dflash2_nvfp4_draft_head_t1_kernel<false>,
                x_ptr, W_q4, W_s1, W_s2, lg_ptr, nullptr, nullptr, V_draft, H, output_multiplier);
        }
    };

    if (T == 1 && H <= 8192 && ((H & 63) == 0) && w_al_t1 && x_aligned) {
        launch_t1_logits(H_in, Logits);
        return;
    }

    if (H >= 256 && ((H & 255) == 0) && w_al_tc && x_aligned) {
        const int n_tiles = (V_draft + 63) >> 6;
        for (int t_off = 0; t_off < T; t_off += 16) {
            const int tc = ((T - t_off) > 16) ? 16 : (T - t_off);
            const __nv_bfloat16* x_chunk = H_in + static_cast<size_t>(t_off) * H;
            float* lg_chunk              = Logits + static_cast<size_t>(t_off) * V_draft;
            if (tc == 1 && H <= 8192 && w_al_t1) {
                launch_t1_logits(x_chunk, lg_chunk);
            } else if (tc <= 8) {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(n_tiles), dim3(128), 0, stream,
                    dflash2_nvfp4_draft_head_tc8_kernel<false>,
                    x_chunk, W_q4, W_s1, W_s2, lg_chunk, nullptr, nullptr, tc, V_draft, H, output_multiplier);
            } else {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(n_tiles), dim3(256), 0, stream,
                    dflash2_nvfp4_draft_head_tc16_kernel<false>,
                    x_chunk, W_q4, W_s1, W_s2, lg_chunk, nullptr, nullptr, tc, V_draft, H, output_multiplier);
            }
        }
        return;
    }

    dflash2_detail::launch_pdl(
        use_pdl, dim3((V_draft + 3) / 4, T), dim3(128), 0, stream,
        dflash2_nvfp4_draft_head_fallback_kernel,
        H_in, W_q4, W_s1, W_s2, Logits, T, V_draft, H, output_multiplier);
}

// Public Launcher 2: Fused NVFP4 Top-48K Draft Head + Argmax + `vocab_ids[local_id]` Global-ID Mapping!
// Zero `[T, V_draft]` FP32 logit HBM traffic! Uses internal L2-hot static scratch when `scratch_* == nullptr`.
inline void launch_dflash2_nvfp4_draft_head_argmax(
    const __nv_bfloat16* H_in,           // [T, H] BF16 (T in [1..32])
    const uint64_t*      W_q4,           // [V_draft, H/16] uint64_t
    const uint8_t*       W_s1,           // [V_draft, H/16] uint8_t UE4M3
    const float*         W_s2,           // [1] FP32 global scale (nullable -> 1.0f)
    const int32_t*       vocab_ids,      // [V_draft] local -> global token IDs (nullable -> identity)
    int32_t*             out_global_ids, // [T] global token IDs
    int T, int V_draft, int H,
    float*               out_max_logits = nullptr, // optional [T] max FP32 logits
    float*               scratch_val    = nullptr, // optional [T, kDFlash2DraftHeadMaxBlocks] FP32
    int32_t*             scratch_idx    = nullptr, // optional [T, kDFlash2DraftHeadMaxBlocks] int32
    float                output_multiplier = 1.0f,
    cudaStream_t         stream         = nullptr
) {
    if (T <= 0 || V_draft <= 0 || H <= 0) return;
    const bool use_pdl = optc_muse_dflash_pdl();

    float*   p_val = scratch_val;
    int32_t* p_idx = scratch_idx;
    if (p_val == nullptr || p_idx == nullptr) {
        (void)cudaGetSymbolAddress(reinterpret_cast<void**>(&p_val), dflash2_detail::g_dflash2_draft_head_part_val);
        (void)cudaGetSymbolAddress(reinterpret_cast<void**>(&p_idx), dflash2_detail::g_dflash2_draft_head_part_idx);
    }

    const bool w_al_t1   = ((reinterpret_cast<uintptr_t>(W_q4) & 31u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(W_s1) &  3u) == 0u);
    const bool w_al_tc   = ((reinterpret_cast<uintptr_t>(W_q4) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(W_s1) & 15u) == 0u);
    const bool x_aligned = ((reinterpret_cast<uintptr_t>(H_in) & 15u) == 0u);

    auto launch_t1_argmax = [&](const __nv_bfloat16* x_ptr, int32_t* gid_ptr, float* max_ptr) {
        if (((H & 1023) == 0) && H <= 8192) {
            const size_t smem_b   = static_cast<size_t>(H) * 2ULL;
            const int total_tiles = (V_draft + 15) >> 4;
            const int n_blocks    = (total_tiles < kDFlash2DraftHeadMaxBlocks) ? total_tiles : kDFlash2DraftHeadMaxBlocks;
            dflash2_detail::launch_pdl(
                use_pdl, dim3(n_blocks), dim3(256), smem_b, stream,
                dflash2_nvfp4_draft_head_t1_hw16_kernel<true>,
                x_ptr, W_q4, W_s1, W_s2, nullptr, p_val, p_idx, V_draft, H, output_multiplier);
            dflash2_detail::launch_pdl(
                use_pdl, dim3(1), dim3(256), 0, stream,
                dflash2_nvfp4_draft_head_argmax_stage2_kernel,
                p_val, p_idx, vocab_ids, gid_ptr, max_ptr, n_blocks);
        } else {
            const int n_chunks    = (H + 2047) >> 11;
            const size_t smem_b   = static_cast<size_t>(n_chunks) * 4096ULL;
            const int total_tiles = (V_draft + 15) >> 4;
            const int n_blocks    = (total_tiles < 512) ? total_tiles : 512;
            dflash2_detail::launch_pdl(
                use_pdl, dim3(n_blocks), dim3(256), smem_b, stream,
                dflash2_nvfp4_draft_head_t1_kernel<true>,
                x_ptr, W_q4, W_s1, W_s2, nullptr, p_val, p_idx, V_draft, H, output_multiplier);
            dflash2_detail::launch_pdl(
                use_pdl, dim3(1), dim3(256), 0, stream,
                dflash2_nvfp4_draft_head_argmax_stage2_kernel,
                p_val, p_idx, vocab_ids, gid_ptr, max_ptr, n_blocks);
        }
    };

    if (T == 1 && H <= 8192 && ((H & 63) == 0) && w_al_t1 && x_aligned) {
        launch_t1_argmax(H_in, out_global_ids, out_max_logits);
        return;
    }

    if (H >= 256 && ((H & 255) == 0) && w_al_tc && x_aligned) {
        const int total_tiles = (V_draft + 63) >> 6;
        const int n_blocks    = (total_tiles < kDFlash2DraftHeadMaxBlocks) ? total_tiles : kDFlash2DraftHeadMaxBlocks;
        for (int t_off = 0; t_off < T; t_off += 16) {
            const int tc = ((T - t_off) > 16) ? 16 : (T - t_off);
            const __nv_bfloat16* x_chunk = H_in + static_cast<size_t>(t_off) * H;
            int32_t* gid_chunk           = out_global_ids + t_off;
            float*   max_chunk           = (out_max_logits != nullptr) ? (out_max_logits + t_off) : nullptr;
            if (tc == 1 && H <= 8192 && w_al_t1) {
                launch_t1_argmax(x_chunk, gid_chunk, max_chunk);
            } else if (tc <= 8) {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(n_blocks), dim3(128), 0, stream,
                    dflash2_nvfp4_draft_head_tc8_kernel<true>,
                    x_chunk, W_q4, W_s1, W_s2, nullptr, p_val, p_idx, tc, V_draft, H, output_multiplier);
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(tc), dim3(256), 0, stream,
                    dflash2_nvfp4_draft_head_argmax_stage2_kernel,
                    p_val, p_idx, vocab_ids, gid_chunk, max_chunk, n_blocks);
            } else {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(n_blocks), dim3(256), 0, stream,
                    dflash2_nvfp4_draft_head_tc16_kernel<true>,
                    x_chunk, W_q4, W_s1, W_s2, nullptr, p_val, p_idx, tc, V_draft, H, output_multiplier);
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(tc), dim3(256), 0, stream,
                    dflash2_nvfp4_draft_head_argmax_stage2_kernel,
                    p_val, p_idx, vocab_ids, gid_chunk, max_chunk, n_blocks);
            }
        }
        return;
    }

    const int n_blocks = ((V_draft + 7) / 8 < 256) ? ((V_draft + 7) / 8) : 256;
    for (int t_off = 0; t_off < T; t_off += kDFlash2MaxBlockSize) {
        const int tc = ((T - t_off) > kDFlash2MaxBlockSize) ? kDFlash2MaxBlockSize : (T - t_off);
        const __nv_bfloat16* x_chunk = H_in + static_cast<size_t>(t_off) * H;
        int32_t* gid_chunk           = out_global_ids + t_off;
        float*   max_chunk           = (out_max_logits != nullptr) ? (out_max_logits + t_off) : nullptr;
        dflash2_detail::launch_pdl(
            use_pdl, dim3(n_blocks, tc), dim3(256), 0, stream,
            dflash2_nvfp4_draft_head_argmax_fallback_kernel,
            x_chunk, W_q4, W_s1, W_s2, p_val, p_idx, tc, V_draft, H, output_multiplier);
        dflash2_detail::launch_pdl(
            use_pdl, dim3(tc), dim3(256), 0, stream,
            dflash2_nvfp4_draft_head_argmax_stage2_kernel,
            p_val, p_idx, vocab_ids, gid_chunk, max_chunk, n_blocks);
    }
}

} // namespace optc::kernels
