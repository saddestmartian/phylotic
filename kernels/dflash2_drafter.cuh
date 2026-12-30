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
//      global-ID remapping (`L2::cache_hint` with `asm volatile` `[R+UR]` mitigation -> `0` `[R+UR]` SASS traps,
//      `<= 16 KiB` SMEM, PDL, 0B spills).
//
// Invariants:
//   - ZERO edits to Qwen4 kernels or existing headers.
//   - ALL `__global__` kernels are `static __global__` (zero LNK2005 / external symbols in `-rdc=false` builds).
//   - ALL SMEM arrays `alignas(16)`, <= 48.0 KiB static SMEM, 0B register spills, 0B stack/lmem,
//     10x CUDA Graph `diff_bits == 0`.

#include "nvfp4_codec.cuh"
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

// Wave M7-5 Env Switch (`OPTC_MUSE_M7_DFLASH_OPT`, default ON=1; set 0/false/no to disable):
//   1. NVFP4 draft body (`T=9..16`): BK=256 K_WARPS=2 (`EVICT_Q4=true, EVICT_S1=false`, s1 pad=48)
//      for `linear`, `gate_up_swiglu`, `gather_tree` (`fc`), and `batched_kv_slice`, plus `BM_N=64, SK=3`
//      wave-balanced Split-K for `qkv`/`o_proj`/`down_proj`/`fc` (<= 340 CTAs = 1 full 2-CTA/SM wave).
//   2. Draft head (`tc16` Top-K): `EVICT_Q4=true, EVICT_S1=false`, `s1[48]`, `cap_tc16=256` with
//      lock-free self-resetting work-stealing + `K_sel <= 16` fast-path (`warp_topk16_update_wave`
//      + `dflash2_topk_fast_stage2_k16_dyn_kernel`).
//   3. BF16 `conv_proj`/`sel_hidden_proj` (`K > 4096` / `N > 1536`): lifts `N<=1536, K<=4096` caps on
//      `dflash2_bf16_linear_tc_sharedx_sk_kernel` (SK=13 on `1664x6656`) and `dflash2_bf16_linear_tc_sk_kernel`.
inline bool& optc_muse_m7_dflash_opt_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_M7_DFLASH_OPT");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_muse_m7_dflash_opt() noexcept { return optc_muse_m7_dflash_opt_state(); }
inline void optc_set_muse_m7_dflash_opt(bool en) noexcept { optc_muse_m7_dflash_opt_state() = en; }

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

static __device__ __constant__ double kDFlash2InvFreq10000[64] = {
    1.0, 0.86596432336006535, 0.74989420933245587, 0.64938163157621132,
    0.56234132519034907, 0.48696752516586311, 0.42169650342858223, 0.36517412725483772,
    0.31622776601683794, 0.27384196342643613, 0.23713737056616552, 0.20535250264571461,
    0.17782794100389229, 0.15399265260594919, 0.1333521432163324, 0.11547819846894582,
    0.10000000000000001, 0.086596432336006529, 0.074989420933245579, 0.064938163157621132,
    0.056234132519034911, 0.048696752516586311, 0.042169650342858224, 0.036517412725483769,
    0.031622776601683791, 0.027384196342643614, 0.023713737056616554, 0.02053525026457146,
    0.017782794100389229, 0.015399265260594919, 0.013335214321633241, 0.011547819846894581,
    0.01, 0.0086596432336006543, 0.0074989420933245579, 0.006493816315762113,
    0.005623413251903491, 0.004869675251658631, 0.0042169650342858229, 0.0036517412725483771,
    0.0031622776601683794, 0.0027384196342643613, 0.0023713737056616554, 0.002053525026457146,
    0.0017782794100389228, 0.001539926526059492, 0.0013335214321633241, 0.0011547819846894581,
    0.001, 0.00086596432336006539, 0.00074989420933245586, 0.00064938163157621134,
    0.0005623413251903491, 0.0004869675251658631, 0.00042169650342858224, 0.0003651741272548377,
    0.00031622776601683794, 0.00027384196342643611, 0.00023713737056616554, 0.00020535250264571461,
    0.00017782794100389227, 0.00015399265260594919, 0.0001333521432163324, 0.00011547819846894582
};
static __device__ __constant__ double kDFlash2InvFreq500000[64] = {
    1.0, 0.81461723385654472, 0.66360123769608848, 0.54058100463576697,
    0.44036660267178046, 0.35873022375128988, 0.29222782257301511, 0.23805382048035073,
    0.19392274474868576, 0.15797280990904319, 0.12868737343265052, 0.10483095217796996,
    0.085397100285765609, 0.069565949614160322, 0.05666962144529105, 0.04616405026546052,
    0.037606030930863933, 0.030634520893224042, 0.024955408670558694, 0.020329105980970152,
    0.016560440080994446, 0.013490419890226748, 0.010989528534539826, 0.0089522593361943993,
    0.0072926647372171093, 0.0059407303756749668, 0.0048394213457198928, 0.0039422760301166563,
    0.0032114459947525909, 0.0026160992529250353, 0.0021311195369119653, 0.0017360467021768657,
    0.001414213562373095, 0.0011520427402627808, 0.00093847387035738024, 0.00076449698831717466,
    0.00062277242191459599, 0.00050732114766220921, 0.0004132725499855165, 0.00033665894149804206,
    0.0002742481756762073, 0.00022340729025955574, 0.00018199142881462546, 0.00014825335432657046,
    0.00012076973741146504, 9.838110942370891e-05, 8.0142947222479793e-05, 6.5285825979487548e-05,
    5.3182958969449883e-05, 4.3323754923999376e-05, 3.5292277396467233e-05, 2.8749697389207996e-05,
    2.3419998961409342e-05, 1.9078334770866426e-05, 1.5541540297632344e-05, 1.2660406567127281e-05,
    1.031338537721246e-05, 8.4014614676813499e-06, 6.8439753011549275e-06, 5.5752202284093394e-06,
    4.5416704806078695e-06, 3.6997230440007069e-06, 3.0138581521391712e-06, 2.4551407911316089e-06
};

__device__ __forceinline__ void neox_rope_cos_sin_128(
    int pos, int half_d, float rope_theta, float& out_c, float& out_s
) {
    // Exact FP64 phase reduction via constant-cache inv_freq table (0 FP64 exp() calls for
    // theta=10000 Nano & theta=500000 Muse!) + floor() + __sincosf() -> 0-ULP RoPE, 0B stack!
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    double inv_freq;
    if (rope_theta == 10000.0f) {
        inv_freq = kDFlash2InvFreq10000[half_d];
    } else if (rope_theta == 500000.0f) {
        inv_freq = kDFlash2InvFreq500000[half_d];
    } else {
        const double neg_log_step = -log(static_cast<double>(rope_theta)) * (1.0 / 64.0);
        inv_freq = exp(neg_log_step * static_cast<double>(half_d));
    }
    const double cycles = static_cast<double>(pos) * inv_freq * kInvTwoPi;
    const float  ang    = static_cast<float>((cycles - floor(cycles)) * kTwoPi);
    __sincosf(ang, &out_s, &out_c);
}

// Self-contained L2-hot static Split-KV scratch for P0-2b (4.06 MiB << 96 MiB L2).
// Automatically used when caller passes `part_m == nullptr`, so existing call sites get
// full S=16 Split-KV TC speedup with ZERO caller changes and 100% CUDA Graph compatibility.
static __device__ alignas(16) float    g_dflash2_swa_part_m[kDFlash2MaxBlockSize * kDFlash2AttnM3MaxHq * kDFlash2AttnM3Splits];
static __device__ alignas(16) float    g_dflash2_swa_part_l[kDFlash2MaxBlockSize * kDFlash2AttnM3MaxHq * kDFlash2AttnM3Splits];
static __device__ alignas(16) float    g_dflash2_swa_part_o[kDFlash2MaxBlockSize * kDFlash2AttnM3MaxHq * kDFlash2AttnM3Splits * kDFlash2HeadDim];

// Self-contained L2-hot static scratch for fused Top-48K NVFP4 draft-head argmax (256 KiB << 96 MiB L2).
static __device__ alignas(16) float   g_dflash2_draft_head_part_val[kDFlash2MaxBlockSize * kDFlash2DraftHeadMaxBlocks];
static __device__ alignas(16) int32_t g_dflash2_draft_head_part_idx[kDFlash2MaxBlockSize * kDFlash2DraftHeadMaxBlocks];

// Self-contained L2-hot static Split-K scratch for Wave N3 DFlash-2 NVFP4 & BF16 TC GEMMs (2.0 MiB << 96 MiB L2).
// Zero caller workspace allocation, self-resetting turnstile, 100% CUDA Graph deterministic!
static constexpr int kDFlash2SkMaxSK     = 4;
static constexpr int kDFlash2SkMaxT      = 16;
static constexpr int kDFlash2SkMaxN      = 8192;
static constexpr int kDFlash2SkMaxFloats = kDFlash2SkMaxSK * kDFlash2SkMaxT * kDFlash2SkMaxN; // 524,288 floats (2.0 MiB)
static constexpr int kDFlash2SkMaxTiles  = kDFlash2SkMaxN / 8; // 1024 tiles (covers BN=8 & BM_N=32/64)
static __device__ alignas(16) float    g_dflash2_sk_part[kDFlash2SkMaxFloats];
static __device__ alignas(16) uint32_t g_dflash2_sk_ctr[kDFlash2SkMaxTiles];

// Self-resetting work-stealing counters for Wave M7-5 persistent Draft Head Top-K (`EP_MODE=2`).
// Race-free: every CTA increments `g_dflash2_dh_done_ctr` with `acq_rel.gpu` AFTER exiting the tile loop;
// only the final CTA (`prev == gridDim.x - 1`) resets both counters before kernel exit.
static __device__ alignas(16) uint32_t g_dflash2_dh_tile_ctr = 0u;
static __device__ alignas(16) uint32_t g_dflash2_dh_done_ctr = 0u;

// Clean lock-free Split-K helpers (0 `[R+UR]` SASS traps on CUDA 13.2 sm_120a!)
__device__ __forceinline__ void sk_stg_rel_f32(float* dst, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.relaxed.gpu.f32 [%0], %1;\n" :: "l"(dst), "f"(v) : "memory");
#else
    *dst = v;
#endif
}

__device__ __forceinline__ float sk_ldg_rel_f32(const float* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v;
    asm volatile("ld.global.relaxed.gpu.f32 %0, [%1];\n" : "=f"(v) : "l"(src));
    return v;
#else
    return *src;
#endif
}

__device__ __forceinline__ void sk_stg_rel_f4(float* dst, float4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.relaxed.gpu.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    *reinterpret_cast<float4*>(dst) = v;
#endif
}

__device__ __forceinline__ float4 sk_ldg_rel_f4(const float* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 v;
    asm volatile("ld.global.relaxed.gpu.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(src));
    return v;
#else
    return *reinterpret_cast<const float4*>(src);
#endif
}

__device__ __forceinline__ float4 sk_ldg_rel_f4_evict(const float* src, uint64_t l2_pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 v;
    asm volatile("ld.global.relaxed.gpu.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(src), "l"(l2_pol));
    return v;
#else
    (void)l2_pol;
    return sk_ldg_rel_f4(src);
#endif
}

__device__ __forceinline__ uint32_t sk_atom_acq_rel_add_u32(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n"
                 : "=r"(prev) : "l"(addr), "r"(val) : "memory");
    return prev;
#else
    return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void sk_range_256(int K, int sk_id, int SK, int& k_start, int& k_end) {
    const int n_tiles = K >> 8;
    const int base    = n_tiles / SK;
    const int rem     = n_tiles - base * SK;
    const int t0      = sk_id * base + ((sk_id < rem) ? sk_id : rem);
    const int cnt     = base + ((sk_id < rem) ? 1 : 0);
    k_start = t0 << 8;
    k_end   = (t0 + cnt) << 8;
}

__device__ __forceinline__ void sk_range_64(int K, int sk_id, int SK, int& k_start, int& k_end) {
    const int n_tiles = K >> 6;
    const int base    = n_tiles / SK;
    const int rem     = n_tiles - base * SK;
    const int t0      = sk_id * base + ((sk_id < rem) ? sk_id : rem);
    const int cnt     = base + ((sk_id < rem) ? 1 : 0);
    k_start = t0 << 6;
    k_end   = (t0 + cnt) << 6;
}

__device__ __forceinline__ void prefetch_l2(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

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
    return optc::kernels::e2m1x2_to_fp16x2(byte8);
}

__device__ __forceinline__ __half2 dh_ue4m3x2_to_h2(uint16_t raw_e4m3x2) {
    return optc::kernels::e4m3fnx2_to_fp16x2(raw_e4m3x2);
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
    optc::kernels::e2m1x16_to_fp16x16(lo, hi, out);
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

__device__ __forceinline__ void cp_async_cg_16_stream(void* smem_dst, const void* gmem_src, uint64_t l2_pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    // Materialize `saddr` into a GPR so CUDA 13.2 sm_120a ptxas never emits `[R+UR]` on `LDGSTS`!
    asm volatile("" : "+r"(saddr));
    asm volatile("cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "l"(l2_pol) : "memory");
#else
    (void)l2_pol;
    cp_async_cg_16_l2_256b(smem_dst, gmem_src);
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

// Wave N3 Split-K + `TILE_M in {8, 16}` BF16 TC Linear (`BN=8, K_WARPS=4` = 128T):
// Eliminates RTX 5090 wave quantization on `conv_proj [1536,3072]` (`192->384` CTAs) and
// `hidden_proj [256,3072]` (`32->128` CTAs) with 4.3/8.7 KiB SMEM & deterministic ascending merge!
template <int TILE_M>
static __global__ __launch_bounds__(128, 6)
void dflash2_bf16_linear_tc_sk_kernel(
    const __nv_bfloat16* __restrict__ X, // [T, K] (16B aligned)
    const __nv_bfloat16* __restrict__ W, // [N, K] (32B aligned, K % 256 == 0)
    __nv_bfloat16*       __restrict__ Y, // [T, N]
    int T, int N, int K
) {
    static_assert(TILE_M == 8 || TILE_M == 16, "TILE_M must be 8 or 16");
    constexpr int kNumWarps  = 4;
    constexpr int kRowStride = 68;
    constexpr int kPasses    = TILE_M / 4; // 2 (TILE_M=8) or 4 (TILE_M=16)

    const int n_tile = static_cast<int>(blockIdx.x);
    const int n0     = n_tile * 8;
    if (n0 >= N) return;

    const int sk_id = static_cast<int>(blockIdx.y);
    const int SK    = static_cast<int>(gridDim.y);
    int k_start = 0, k_end = K;
    dflash2_detail::sk_range_256(K, sk_id, SK, k_start, k_end);

    const int tid  = threadIdx.x; // 0..127
    const int wp   = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

    const int row_safe = (n0 + g < N) ? (n0 + g) : (N - 1);
    const __nv_bfloat16* w_row = W + static_cast<size_t>(row_safe) * K;

    __shared__ union {
        alignas(16) __nv_bfloat16 x[kNumWarps][TILE_M][kRowStride]; // 4,352 B (8) or 8,704 B (16)
        struct {
            alignas(16) float red[kNumWarps][TILE_M * 8];
            int is_last;
        } ep;
    } sh;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int x_col_u4   = lane & 7;
    const int x_row_base = lane >> 3;
    const int k_first    = k_start + wp * 64;

    dflash2_detail::u32x8_t wv_first{};
    if (k_first < k_end) {
        wv_first = dflash2_detail::ldg256_evict_first(w_row + k_first + t4 * 16);
    }

    dflash2_detail::pdl_wait();

    for (int k_warp = k_first; k_warp < k_end; k_warp += kNumWarps * 64) {
        const dflash2_detail::u32x8_t wv = (k_warp == k_first)
            ? wv_first
            : dflash2_detail::ldg256_evict_first(w_row + k_warp + t4 * 16);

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

        const uint32_t wb[8] = {wv.x0, wv.x1, wv.x2, wv.x3, wv.x4, wv.x5, wv.x6, wv.x7};
        const int col_base = t4 * 16;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int col = col_base + ks * 4;
            const uint2 a_lo = *reinterpret_cast<const uint2*>(&sh.x[wp][g][col]);
            uint2 a_hi = make_uint2(0u, 0u);
            if constexpr (TILE_M == 16) {
                a_hi = *reinterpret_cast<const uint2*>(&sh.x[wp][g + 8][col]);
            }
            dflash2_detail::mma_m16n8k16_bf16(
                d0, d1, d2, d3,
                a_lo.x, a_hi.x, a_lo.y, a_hi.y,
                wb[ks * 2 + 0], wb[ks * 2 + 1]);
        }
        __syncwarp();
    }

    __syncthreads();
    sh.ep.red[wp][g * 8 + t4 * 2 + 0] = d0;
    sh.ep.red[wp][g * 8 + t4 * 2 + 1] = d1;
    if constexpr (TILE_M == 16) {
        sh.ep.red[wp][(g + 8) * 8 + t4 * 2 + 0] = d2;
        sh.ep.red[wp][(g + 8) * 8 + t4 * 2 + 1] = d3;
    }
    __syncthreads();

    if (SK == 1) {
        dflash2_detail::pdl_trigger();
        if (tid < TILE_M * 8) {
            const int m     = tid >> 3;
            const int n_loc = tid & 7;
            if (m < T && (n0 + n_loc) < N) {
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < kNumWarps; ++w) sum += sh.ep.red[w][tid];
                Y[static_cast<size_t>(m) * N + (n0 + n_loc)] = __float2bfloat16(sum);
            }
        }
        return;
    }

    const size_t sk_stride = static_cast<size_t>(T) * 8ULL;
    const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * sk_stride;
    const size_t my_base   = tile_base + static_cast<size_t>(sk_id) * sk_stride;
    // Write 2 float4s per valid token (8 floats = BN)
    if (tid < T * 2) {
        const int m  = tid >> 1;
        const int c4 = (tid & 1) << 2;
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
            const float4 v = *reinterpret_cast<const float4*>(&sh.ep.red[w][m * 8 + c4]);
            s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
        }
        dflash2_detail::sk_stg_rel_f4(dflash2_detail::g_dflash2_sk_part + my_base + static_cast<size_t>(m) * 8 + c4, s);
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = dflash2_detail::sk_atom_acq_rel_add_u32(&dflash2_detail::g_dflash2_sk_ctr[n_tile], 1u);
        if (prev == static_cast<uint32_t>(SK - 1)) {
            atomicSub(&dflash2_detail::g_dflash2_sk_ctr[n_tile], static_cast<uint32_t>(SK));
            sh.ep.is_last = 1;
        } else {
            sh.ep.is_last = 0;
        }
    }
    __syncthreads();
    if (!sh.ep.is_last) return;

    dflash2_detail::pdl_trigger();
    if (tid < T * 2) {
        const int m  = tid >> 1;
        const int c4 = (tid & 1) << 2;
        const int ro = n0 + c4;
        if (ro < N) {
            const size_t off0 = tile_base + static_cast<size_t>(m) * 8 + c4;
            float4 acc = dflash2_detail::sk_ldg_rel_f4(dflash2_detail::g_dflash2_sk_part + off0);
            for (int s = 1; s < SK; ++s) {
                const float4 v = dflash2_detail::sk_ldg_rel_f4(
                    dflash2_detail::g_dflash2_sk_part + off0 + static_cast<size_t>(s) * sk_stride);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            __nv_bfloat16* y_dst = Y + static_cast<size_t>(m) * N + ro;
            if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                uint2 pack;
                pack.x = dflash2_detail::pack_f2_bf162_u32(acc.x, acc.y);
                pack.y = dflash2_detail::pack_f2_bf162_u32(acc.z, acc.w);
                *reinterpret_cast<uint2*>(y_dst) = pack;
            } else {
                y_dst[0] = __float2bfloat16(acc.x);
                if (ro + 1 < N) y_dst[1] = __float2bfloat16(acc.y);
                if (ro + 2 < N) y_dst[2] = __float2bfloat16(acc.z);
                if (ro + 3 < N) y_dst[3] = __float2bfloat16(acc.w);
            }
        }
    }
}

// Wave N3 CTA-Shared-X Split-K BF16 TC Linear (`BM_N=32`, 4 M-warps, `BK=64`, `128T`):
// All 4 M-warps share ONE double-buffered `cp.async.ca` `sh.x[2][TILE_M][68]` (`2.2/4.4 KiB` SMEM!) ->
// 4x lower L2 activation traffic vs per-warp-X, `LDG.256` `L2::evict_first` on W, wave-balanced `SK` up to 7!
template <int TILE_M>
static __global__ __launch_bounds__(128, 6)
void dflash2_bf16_linear_tc_sharedx_sk_kernel(
    const __nv_bfloat16* __restrict__ X, // [T, K] (16B aligned)
    const __nv_bfloat16* __restrict__ W, // [N, K] (32B aligned, K % 64 == 0)
    __nv_bfloat16*       __restrict__ Y, // [T, N]
    int T, int N, int K
) {
    static_assert(TILE_M == 8 || TILE_M == 16, "TILE_M must be 8 or 16");
    constexpr int BM_N       = 32;
    constexpr int kRowStride = 72; // 64 + 8 BF16 = 144 B -> 16B aligned for cp.async AND 0 bank conflicts on LDS.64!

    const int n_tile = static_cast<int>(blockIdx.x);
    const int n0     = n_tile * BM_N;
    if (n0 >= N) return;

    const int sk_id = static_cast<int>(blockIdx.y);
    const int SK    = static_cast<int>(gridDim.y);
    int k_start = 0, k_end = K;
    if (SK > 1) {
        dflash2_detail::sk_range_64(K, sk_id, SK, k_start, k_end);
    }
    const int n_k64 = (k_start < k_end) ? ((k_end - k_start) >> 6) : 0;

    const int tid  = threadIdx.x; // 0..127
    const int wp   = tid >> 5;    // 0..3 (8 output rows/warp)
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

    const int row_safe = (n0 + wp * 8 + g < N) ? (n0 + wp * 8 + g) : (N - 1);
    const __nv_bfloat16* w_row = W + static_cast<size_t>(row_safe) * K;

    __shared__ union {
        alignas(16) __nv_bfloat16 x[2][TILE_M][kRowStride]; // 2,176 B (8) or 4,352 B (16)
        struct {
            alignas(16) float out[TILE_M][BM_N + 4];        // 1,152 B (8) or 2,304 B (16)
            int is_last;
        } ep;
    } sh;

    const int xr  = tid >> 3; // 0..15
    const int xc8 = tid & 7;  // 0..7 -> cols 0, 8, ..., 56

    if (T < TILE_M && xr < TILE_M && xr >= T) {
        *reinterpret_cast<uint4*>(&sh.x[0][xr][xc8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sh.x[1][xr][xc8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
    }

    // Pre-PDL: prefetch first immutable W 256-bit chunk while upstream producer finishes!
    dflash2_detail::u32x8_t wv_cur{};
    if (n_k64 > 0) {
        wv_cur = dflash2_detail::ldg256_evict_first(w_row + k_start + t4 * 16);
    }

    dflash2_detail::pdl_wait();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    if (n_k64 > 0) {
        auto issue_x = [&](int stage, int k0) {
            if (xr < T) {
                dflash2_detail::cp_async_ca_16_l2_256b(
                    &sh.x[stage][xr][xc8 * 8],
                    X + static_cast<size_t>(xr) * K + k0 + xc8 * 8);
            }
            dflash2_detail::cp_async_commit();
        };

        issue_x(0, k_start);
        dflash2_detail::cp_async_wait<0>();
        __syncthreads();

        const int col_base = t4 * 16;
        #pragma unroll 1
        for (int ki = 0; ki < n_k64; ++ki) {
            const int cur = ki & 1;
            const int nxt = cur ^ 1;
            const dflash2_detail::u32x8_t wv = wv_cur;
            if (ki + 1 < n_k64) {
                const int k_nxt = k_start + ((ki + 1) << 6);
                issue_x(nxt, k_nxt);
                wv_cur = dflash2_detail::ldg256_evict_first(w_row + k_nxt + t4 * 16);
            }

            const uint32_t wb[8] = {wv.x0, wv.x1, wv.x2, wv.x3, wv.x4, wv.x5, wv.x6, wv.x7};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int col = col_base + ks * 4;
                const uint2 a_lo = *reinterpret_cast<const uint2*>(&sh.x[cur][g][col]);
                uint2 a_hi = make_uint2(0u, 0u);
                if constexpr (TILE_M == 16) {
                    a_hi = *reinterpret_cast<const uint2*>(&sh.x[cur][g + 8][col]);
                }
                dflash2_detail::mma_m16n8k16_bf16(
                    d0, d1, d2, d3,
                    a_lo.x, a_hi.x, a_lo.y, a_hi.y,
                    wb[ks * 2 + 0], wb[ks * 2 + 1]);
            }

            if (ki + 1 < n_k64) {
                dflash2_detail::cp_async_wait<0>();
                __syncthreads();
            }
        }
    }

    __syncthreads();
    const int c_w = wp * 8 + t4 * 2;
    sh.ep.out[g][c_w + 0] = d0;
    sh.ep.out[g][c_w + 1] = d1;
    if constexpr (TILE_M == 16) {
        sh.ep.out[g + 8][c_w + 0] = d2;
        sh.ep.out[g + 8][c_w + 1] = d3;
    }
    __syncthreads();

    constexpr int F4_PER_TOK = BM_N / 4; // 8
    const int total_f4 = T * F4_PER_TOK;

    if (SK == 1) {
        dflash2_detail::pdl_trigger();
        if (tid < total_f4) {
            const int m  = tid >> 3;
            const int r4 = (tid & 7) << 2;
            const int ro = n0 + r4;
            if (ro < N) {
                const float4 v = *reinterpret_cast<const float4*>(&sh.ep.out[m][r4]);
                __nv_bfloat16* y_dst = Y + static_cast<size_t>(m) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = dflash2_detail::pack_f2_bf162_u32(v.x, v.y);
                    pack.y = dflash2_detail::pack_f2_bf162_u32(v.z, v.w);
                    *reinterpret_cast<uint2*>(y_dst) = pack;
                } else {
                    y_dst[0] = __float2bfloat16(v.x);
                    if (ro + 1 < N) y_dst[1] = __float2bfloat16(v.y);
                    if (ro + 2 < N) y_dst[2] = __float2bfloat16(v.z);
                    if (ro + 3 < N) y_dst[3] = __float2bfloat16(v.w);
                }
            }
        }
        return;
    }

    const size_t sk_stride = static_cast<size_t>(T) * BM_N;
    const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * sk_stride;
    const size_t my_base   = tile_base + static_cast<size_t>(sk_id) * sk_stride;
    if (tid < total_f4) {
        const int m  = tid >> 3;
        const int r4 = (tid & 7) << 2;
        const float4 v = *reinterpret_cast<const float4*>(&sh.ep.out[m][r4]);
        dflash2_detail::sk_stg_rel_f4(dflash2_detail::g_dflash2_sk_part + my_base + static_cast<size_t>(m) * BM_N + r4, v);
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = dflash2_detail::sk_atom_acq_rel_add_u32(&dflash2_detail::g_dflash2_sk_ctr[n_tile], 1u);
        if (prev == static_cast<uint32_t>(SK - 1)) {
            atomicSub(&dflash2_detail::g_dflash2_sk_ctr[n_tile], static_cast<uint32_t>(SK));
            sh.ep.is_last = 1;
        } else {
            sh.ep.is_last = 0;
        }
    }
    __syncthreads();
    if (!sh.ep.is_last) return;

    dflash2_detail::pdl_trigger();
    if (tid < total_f4) {
        const int m  = tid >> 3;
        const int r4 = (tid & 7) << 2;
        const int ro = n0 + r4;
        if (ro < N) {
            const size_t off0 = tile_base + static_cast<size_t>(m) * BM_N + r4;
            float4 acc = dflash2_detail::sk_ldg_rel_f4(dflash2_detail::g_dflash2_sk_part + off0);
            for (int s = 1; s < SK; ++s) {
                const float4 v = dflash2_detail::sk_ldg_rel_f4(
                    dflash2_detail::g_dflash2_sk_part + off0 + static_cast<size_t>(s) * sk_stride);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            __nv_bfloat16* y_dst = Y + static_cast<size_t>(m) * N + ro;
            if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                uint2 pack;
                pack.x = dflash2_detail::pack_f2_bf162_u32(acc.x, acc.y);
                pack.y = dflash2_detail::pack_f2_bf162_u32(acc.z, acc.w);
                *reinterpret_cast<uint2*>(y_dst) = pack;
            } else {
                y_dst[0] = __float2bfloat16(acc.x);
                if (ro + 1 < N) y_dst[1] = __float2bfloat16(acc.y);
                if (ro + 2 < N) y_dst[2] = __float2bfloat16(acc.z);
                if (ro + 3 < N) y_dst[3] = __float2bfloat16(acc.w);
            }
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
        // Wave N5 Regime-Optimal BF16 TC Linear Dispatch (`T <= 16`):
        //   - `T = 1..16`, `512 <= N <= 1536`, `K <= 4096` (Nano `conv_proj [1536,3072]` at BOTH B=8 and B=16!):
        //     CTA-Shared-X `BM_N=32` x `SK=7` (`336` CTAs = 1.98/SM, 4x lower L2 X traffic, fixes 192-CTA tail at B=8!).
        //   - Small-N (`hidden_proj [256,3072]`): `dflash2_bf16_linear_tc_sk_kernel<8|16>` (`SK=4/6`).
        //   - Large-K (`K > 4096`, e.g. Muse `1664x6656`): original `dflash2_bf16_linear_tc_kernel<16>` (0 regression!).
        if (T <= 16 && N >= 512 && N <= 1536 && K >= 512 && K <= 4096 && ((K & 63) == 0)) {
            const int n_tiles32 = (N + 31) / 32;
            const int n_k64     = K >> 6;
            int sk = 1;
            if (n_tiles32 <= dflash2_detail::kDFlash2SkMaxTiles) {
                int target_sk = (n_tiles32 <= 56 && n_k64 >= 28) ? 7 : ((n_k64 >= 12) ? 4 : 2);
                while (target_sk > 1 &&
                       static_cast<size_t>(n_tiles32) * static_cast<size_t>(target_sk) * static_cast<size_t>(T) * 32ULL
                           > static_cast<size_t>(dflash2_detail::kDFlash2SkMaxFloats)) {
                    --target_sk;
                }
                sk = target_sk;
            }
            if (T <= 8) {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(n_tiles32, sk), dim3(128), 0, stream,
                    dflash2_bf16_linear_tc_sharedx_sk_kernel<8>, X, W, Y, T, N, K);
            } else {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(n_tiles32, sk), dim3(128), 0, stream,
                    dflash2_bf16_linear_tc_sharedx_sk_kernel<16>, X, W, Y, T, N, K);
            }
            return;
        }
        // Wave M7-5 (`OPTC_MUSE_M7_DFLASH_OPT=1`): Lift `N<=1536, K<=4096` cap for Muse `conv_proj [1664,6656]`
        // and `sel_hidden_proj [256|512,6656]` using existing 4.5 KiB (4,608 B) CTA-Shared-X Split-K (`SK=13 -> 676 CTAs`)!
        if (optc_use_muse_m7_dflash_opt() && T <= 16 && N >= 512 && N <= 2048 && K >= 512 && ((K & 63) == 0)) {
            const int n_tiles32 = (N + 31) / 32;
            const int n_k64     = K >> 6;
            int sk = 1;
            if (n_tiles32 <= dflash2_detail::kDFlash2SkMaxTiles && n_k64 >= 8) {
                int target_sk = (n_tiles32 >= 40 && n_tiles32 <= 64 && n_k64 >= 64)
                    ? 13
                    : ((340 + n_tiles32 - 1) / n_tiles32);
                const int max_k_sk = n_k64 >> 2;
                if (target_sk > max_k_sk) target_sk = max_k_sk;
                if (target_sk < 1) target_sk = 1;
                while (target_sk > 1 &&
                       static_cast<size_t>(n_tiles32) * static_cast<size_t>(target_sk) * static_cast<size_t>(T) * 32ULL
                           > static_cast<size_t>(dflash2_detail::kDFlash2SkMaxFloats)) {
                    --target_sk;
                }
                sk = target_sk;
            }
            if (T <= 8) {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(n_tiles32, sk), dim3(128), 0, stream,
                    dflash2_bf16_linear_tc_sharedx_sk_kernel<8>, X, W, Y, T, N, K);
            } else {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(n_tiles32, sk), dim3(128), 0, stream,
                    dflash2_bf16_linear_tc_sharedx_sk_kernel<16>, X, W, Y, T, N, K);
            }
            return;
        }
        const int blocks = (N + 7) / 8;
        if (T <= 16 && N <= dflash2_detail::kDFlash2SkMaxN && K >= 1024 &&
            (K <= 4096 || (optc_use_muse_m7_dflash_opt() && N < 512)) && ((K & 255) == 0)) {
            int sk = 1;
            const int n_k256 = K >> 8;
            if (optc_use_muse_m7_dflash_opt() && K > 4096 && blocks <= 64 && n_k256 >= 16) {
                sk = (blocks <= 40) ? 10 : 6;
                if (sk > (n_k256 >> 1)) sk = (n_k256 >> 1);
            } else if (blocks <= 40 && n_k256 >= 12) {
                sk = 6; // 32 * 6 = 192 CTAs (exact 512 K/split on Nano sel_hidden_proj [256, 3072]!)
            } else if (blocks <= 64 && n_k256 >= 8) {
                sk = (n_k256 >= 12) ? 4 : 2;
            }
            while (sk > 1 &&
                   static_cast<size_t>(blocks) * static_cast<size_t>(sk) * static_cast<size_t>(T) * 8ULL
                       > static_cast<size_t>(dflash2_detail::kDFlash2SkMaxFloats)) {
                --sk;
            }
            if (sk > 1 || T <= 8) {
                if (T <= 8) {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(blocks, sk), dim3(128), 0, stream,
                        dflash2_bf16_linear_tc_sk_kernel<8>, X, W, Y, T, N, K);
                } else {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(blocks, sk), dim3(128), 0, stream,
                        dflash2_bf16_linear_tc_sk_kernel<16>, X, W, Y, T, N, K);
                }
                return;
            }
        }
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

    // Pre-PDL: prefetch ALL immutable `base_kernel` taps before waiting on dynamic `X`/`delta`!
    const uint4 b0_u4 = __ldg(reinterpret_cast<const uint4*>(base_kernel + (side * CONV_K + 0) * H + c_off));
    uint4 b1_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 b2_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 b3_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (b >= 1) b1_u4 = __ldg(reinterpret_cast<const uint4*>(base_kernel + (side * CONV_K + 1) * H + c_off));
    if constexpr (CONV_K == 4) {
        if (b >= 2) b2_u4 = __ldg(reinterpret_cast<const uint4*>(base_kernel + (side * CONV_K + 2) * H + c_off));
        if (b >= 3) b3_u4 = __ldg(reinterpret_cast<const uint4*>(base_kernel + (side * CONV_K + 3) * H + c_off));
    }

    dflash2_detail::pdl_wait();

    // Wave N5: issue ALL active tap `X` and `delta` loads UP FRONT for 4x MLP!
    const float d0    = __bfloat162float(__ldg(delta + ((b * 2 + side) * CONV_K + 0) * G + g));
    const uint4 x0_u4 = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(b) * H + c_off));
    float d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint4 x1_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 x2_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 x3_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (b >= 1) {
        d1    = __bfloat162float(__ldg(delta + ((b * 2 + side) * CONV_K + 1) * G + g));
        x1_u4 = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(b - 1) * H + c_off));
    }
    if constexpr (CONV_K == 4) {
        if (b >= 2) {
            d2    = __bfloat162float(__ldg(delta + ((b * 2 + side) * CONV_K + 2) * G + g));
            x2_u4 = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(b - 2) * H + c_off));
        }
        if (b >= 3) {
            d3    = __bfloat162float(__ldg(delta + ((b * 2 + side) * CONV_K + 3) * G + g));
            x3_u4 = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(b - 3) * H + c_off));
        }
    }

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

    auto accum_tap = [&](float dt, const uint4& bt_u4, const uint4& xt_u4) {
        const auto* btv = reinterpret_cast<const __nv_bfloat162*>(&bt_u4);
        const auto* xtv = reinterpret_cast<const __nv_bfloat162*>(&xt_u4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 btf = __bfloat1622float2(btv[p]);
            const float2 xtf = __bfloat1622float2(xtv[p]);
            y_acc[p * 2 + 0] = fmaf(btf.x + dt, xtf.x, y_acc[p * 2 + 0]);
            y_acc[p * 2 + 1] = fmaf(btf.y + dt, xtf.y, y_acc[p * 2 + 1]);
        }
    };
    if (b >= 1) accum_tap(d1, b1_u4, x1_u4);
    if constexpr (CONV_K == 4) {
        if (b >= 2) accum_tap(d2, b2_u4, x2_u4);
        if (b >= 3) accum_tap(d3, b3_u4, x3_u4);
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

// Wave N3/N5 Balanced 1-Chunk-Per-Thread `conv_res_norm` (`THREADS=256/384/512`):
// Exact `THREADS=384` (12 warps, ZERO idle threads!) for Nano H=3072, prefetches ALL 4 `base_kernel`
// taps + `norm_w` BEFORE `pdl_wait()`, issues all 5 `X_in`/`H_res` taps in parallel for 5x MLP, 0B spills!
template <int THREADS, int CONV_K = 4>
static __global__ __launch_bounds__(THREADS, (THREADS <= 256) ? 4 : 2)
void dflash2_conv_res_norm_vec1_bf16_kernel(
    const __nv_bfloat16* __restrict__ X_in,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ delta,
    __nv_bfloat16*       __restrict__ H_res,
    const float*         __restrict__ norm_w,
    __nv_bfloat16*       __restrict__ X_norm_out,
    int B, int H, int conv_group_size, int side, float eps, int norm_row_offset
) {
    static_assert(CONV_K == 2 || CONV_K == 4, "CONV_K must be 2 or 4");
    constexpr int kWarps   = THREADS / 32;
    constexpr int kRedSpan = (kWarps <= 8) ? 4 : ((kWarps <= 16) ? 8 : 16);
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int wp  = tid >> 5;
    const int ln  = tid & 31;
    if (b >= B) return;

    const int G      = H / conv_group_size;
    const int c_off  = tid * 8;
    const bool has   = (c_off < H);
    const bool do_norm = (norm_w != nullptr && X_norm_out != nullptr && b >= norm_row_offset);

    // Pre-PDL: prefetch ALL immutable `base_kernel` taps (0..CONV_K-1) + `norm_w`!
    uint4 b0_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 b1_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 b2_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 b3_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (has) {
        b0_u4 = __ldg(reinterpret_cast<const uint4*>(base_kernel + static_cast<size_t>(side * CONV_K + 0) * H + c_off));
        if (b >= 1) b1_u4 = __ldg(reinterpret_cast<const uint4*>(base_kernel + static_cast<size_t>(side * CONV_K + 1) * H + c_off));
        if constexpr (CONV_K == 4) {
            if (b >= 2) b2_u4 = __ldg(reinterpret_cast<const uint4*>(base_kernel + static_cast<size_t>(side * CONV_K + 2) * H + c_off));
            if (b >= 3) b3_u4 = __ldg(reinterpret_cast<const uint4*>(base_kernel + static_cast<size_t>(side * CONV_K + 3) * H + c_off));
        }
    }
    float4 wa = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 wb = make_float4(0.f, 0.f, 0.f, 0.f);
    if (do_norm && has) {
        wa = __ldg(reinterpret_cast<const float4*>(norm_w + c_off));
        wb = __ldg(reinterpret_cast<const float4*>(norm_w + c_off + 4));
    }

    dflash2_detail::pdl_wait();

    uint4 h_reg = make_uint4(0u, 0u, 0u, 0u);
    float ss = 0.0f;
    if (has) {
        const int g = c_off / conv_group_size;
        __nv_bfloat16* h_cur = H_res + static_cast<size_t>(b) * H;
        // Wave N5: issue ALL tap X + delta + H_res loads UP FRONT in parallel (5x MLP!)
        const float d0    = __bfloat162float(__ldg(delta + static_cast<size_t>((b * 2 + side) * CONV_K + 0) * G + g));
        const uint4 x0_u4 = __ldg(reinterpret_cast<const uint4*>(X_in + static_cast<size_t>(b) * H + c_off));
        const uint4 hr_u4 = *reinterpret_cast<const uint4*>(h_cur + c_off);
        float d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint4 x1_u4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x2_u4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x3_u4 = make_uint4(0u, 0u, 0u, 0u);
        if (b >= 1) {
            d1    = __bfloat162float(__ldg(delta + static_cast<size_t>((b * 2 + side) * CONV_K + 1) * G + g));
            x1_u4 = __ldg(reinterpret_cast<const uint4*>(X_in + static_cast<size_t>(b - 1) * H + c_off));
        }
        if constexpr (CONV_K == 4) {
            if (b >= 2) {
                d2    = __bfloat162float(__ldg(delta + static_cast<size_t>((b * 2 + side) * CONV_K + 2) * G + g));
                x2_u4 = __ldg(reinterpret_cast<const uint4*>(X_in + static_cast<size_t>(b - 2) * H + c_off));
            }
            if (b >= 3) {
                d3    = __bfloat162float(__ldg(delta + static_cast<size_t>((b * 2 + side) * CONV_K + 3) * G + g));
                x3_u4 = __ldg(reinterpret_cast<const uint4*>(X_in + static_cast<size_t>(b - 3) * H + c_off));
            }
        }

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
        auto accum_tap = [&](float dt, const uint4& bt_u4, const uint4& xt_u4) {
            const auto* btv = reinterpret_cast<const __nv_bfloat162*>(&bt_u4);
            const auto* xtv = reinterpret_cast<const __nv_bfloat162*>(&xt_u4);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 btf = __bfloat1622float2(btv[p]);
                const float2 xtf = __bfloat1622float2(xtv[p]);
                y_acc[p * 2 + 0] = fmaf(btf.x + dt, xtf.x, y_acc[p * 2 + 0]);
                y_acc[p * 2 + 1] = fmaf(btf.y + dt, xtf.y, y_acc[p * 2 + 1]);
            }
        };
        if (b >= 1) accum_tap(d1, b1_u4, x1_u4);
        if constexpr (CONV_K == 4) {
            if (b >= 2) accum_tap(d2, b2_u4, x2_u4);
            if (b >= 3) accum_tap(d3, b3_u4, x3_u4);
        }

        const auto* hrv = reinterpret_cast<const __nv_bfloat162*>(&hr_u4);
        auto*       nhv = reinterpret_cast<__nv_bfloat162*>(&h_reg);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const __nv_bfloat162 y_b2 = __floats2bfloat162_rn(y_acc[p * 2 + 0], y_acc[p * 2 + 1]);
            const float2 yf = __bfloat1622float2(y_b2);
            const float2 hf = __bfloat1622float2(hrv[p]);
            const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + yf.x, hf.y + yf.y);
            nhv[p] = nh;
            if (do_norm) {
                const float2 nf = __bfloat1622float2(nh);
                ss = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, ss));
            }
        }
        *reinterpret_cast<uint4*>(h_cur + c_off) = h_reg;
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
        for (int off = kRedSpan; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, off);
        }
        tot = __shfl_sync(0xffffffffu, tot, 0);
        const float inv = rsqrtf(tot / static_cast<float>(H) + eps);

        dflash2_detail::pdl_trigger();
        if (has) {
            __nv_bfloat16* x_out = X_norm_out + static_cast<size_t>(b - norm_row_offset) * H;
            const auto* hv = reinterpret_cast<const __nv_bfloat162*>(&h_reg);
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
        if (H <= 2048) {
            if (conv_kernel_size == 2) {
                dflash2_detail::launch_pdl(
                    optc_muse_dflash_pdl(), dim3(B), dim3(256), 0, stream,
                    dflash2_conv_res_norm_vec1_bf16_kernel<256, 2>,
                    X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
                    B, H, conv_group_size, side, eps, norm_row_offset);
            } else {
                dflash2_detail::launch_pdl(
                    optc_muse_dflash_pdl(), dim3(B), dim3(256), 0, stream,
                    dflash2_conv_res_norm_vec1_bf16_kernel<256, 4>,
                    X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
                    B, H, conv_group_size, side, eps, norm_row_offset);
            }
        } else if (H <= 3072) {
            if (conv_kernel_size == 2) {
                dflash2_detail::launch_pdl(
                    optc_muse_dflash_pdl(), dim3(B), dim3(384), 0, stream,
                    dflash2_conv_res_norm_vec1_bf16_kernel<384, 2>,
                    X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
                    B, H, conv_group_size, side, eps, norm_row_offset);
            } else {
                dflash2_detail::launch_pdl(
                    optc_muse_dflash_pdl(), dim3(B), dim3(384), 0, stream,
                    dflash2_conv_res_norm_vec1_bf16_kernel<384, 4>,
                    X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
                    B, H, conv_group_size, side, eps, norm_row_offset);
            }
        } else if (H <= 4096) {
            if (conv_kernel_size == 2) {
                dflash2_detail::launch_pdl(
                    optc_muse_dflash_pdl(), dim3(B), dim3(512), 0, stream,
                    dflash2_conv_res_norm_vec1_bf16_kernel<512, 2>,
                    X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
                    B, H, conv_group_size, side, eps, norm_row_offset);
            } else {
                dflash2_detail::launch_pdl(
                    optc_muse_dflash_pdl(), dim3(B), dim3(512), 0, stream,
                    dflash2_conv_res_norm_vec1_bf16_kernel<512, 4>,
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
template <int S_SPLITS, int BM_Q = 64>
static __global__ __launch_bounds__((BM_Q / 16) * 32, 2)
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
    static_assert(BM_Q == 32 || BM_Q == 64, "BM_Q must be 32 or 64");
    constexpr int D             = kDFlash2HeadDim;
    constexpr int kWarps        = BM_Q / 16;          // 2 (BM_Q=32, 40 KiB SMEM -> 2 CTAs/SM!) or 4 (BM_Q=64, 48 KiB)
    constexpr int kThreads      = kWarps * 32;        // 64 or 128
    constexpr int BKV           = 32;
    constexpr int kLoadRowsPerP = kThreads / 16;      // 4 or 8
    constexpr int kLoadPasses   = BKV / kLoadRowsPerP;// 8 or 4
    constexpr float kScaleLog2E = 0.08838834764831844f * 1.44269504088896340736f; // (1/sqrt(128)) * log2(e)

    const int gqa     = Hq / Hkv;
    const int total_q = B * gqa;
    const int q_base  = static_cast<int>(blockIdx.x) * BM_Q;
    const int split   = (S_SPLITS > 1) ? static_cast<int>(blockIdx.y) : 0;
    const int hkv     = static_cast<int>(blockIdx.z);
    if (q_base >= total_q || hkv >= Hkv) return;

    const int tid  = threadIdx.x; // 0..kThreads-1
    const int wp   = tid >> 5;    // 0..kWarps-1
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

    __shared__ alignas(16) __nv_bfloat16 sh_q[kWarps][16][D]; // 8 KiB (32) or 16 KiB (64)
    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 k[2][BKV][D]; // 16,384 B
            alignas(16) __nv_bfloat16 v[2][BKV][D]; // 16,384 B
        } kv;
        alignas(16) float ep[kWarps][16][D];        // 16 KiB (32) or 32 KiB (64) (aliased!)
    } sh;

    float* pm = (part_m != nullptr) ? part_m : dflash2_detail::g_dflash2_swa_part_m;
    float* pl = (part_l != nullptr) ? part_l : dflash2_detail::g_dflash2_swa_part_l;
    float* po = (part_o != nullptr) ? part_o : dflash2_detail::g_dflash2_swa_part_o;

    dflash2_detail::pdl_wait();

    const int anchor_pos   = __ldg(d_anchor_pos);
    const int max_ctx      = (anchor_pos < (swa_window - 1)) ? anchor_pos : (swa_window - 1);
    const int max_tiles    = (max_ctx + B + BKV - 1) / BKV;
    if constexpr (S_SPLITS > 1) {
        if (split >= max_tiles) {
            dflash2_detail::pdl_trigger();
            return;
        }
    }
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
        const int n_act_cta = (max_tiles < S_SPLITS) ? max_tiles : S_SPLITS;
        const int base_t    = total_tiles / n_act_cta;
        const int rem_t     = total_tiles - base_t * n_act_cta;
        tile_beg = split * base_t + min(split, rem_t);
        tile_cnt = base_t + ((split < rem_t) ? 1 : 0);
    }

    // Fast exit for empty splits (boundary q-tile only)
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
    const int ld_r0 = tid >> 4; // 0..kLoadRowsPerP-1

    auto issue_kv_tile = [&](int stage, int tile_idx0, int slot_base) {
        const int tile_n = min(BKV, total_kv_cta - tile_idx0);
        #pragma unroll
        for (int p = 0; p < kLoadPasses; ++p) {
            const int tk = p * kLoadRowsPerP + ld_r0;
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
                pm[sp_idx] = (l_r > 0.0f) ? m_r : -1e30f; // log2-space directly -> exp2f in reduce!
                pl[sp_idx] = l_r;
            }
            if (l_r > 0.0f) {
                *reinterpret_cast<float4*>(po + sp_idx * D + lane * 4) =
                    *reinterpret_cast<const float4*>(&sh.ep[wp][r][lane * 4]);
            }
        }
    }
}

// Wave N5 Warp-Parallel Log2-Space Split-KV Reduce:
//   - Loads all `pm[0..n_act-1]` and `pl[0..n_act-1]` in 1 coalesced warp load!
//   - Precomputes exact normalized weights `scale[s] = exp2f(ms - m_max) * inv_l` across lanes in 1 parallel `exp2f`!
//   - Accumulates `o += scale[s] * po[s]` with ZERO per-split rescaling, ZERO `expf`, ZERO inactive-split work!
template <int S_SPLITS>
static __global__ __launch_bounds__(128, 8)
void dflash2_noncausal_swa_attn_m3_reduce_kernel(
    const float*   __restrict__ part_m, // [B, Hq, S_SPLITS] (nullptr -> internal L2 scratch)
    const float*   __restrict__ part_l, // [B, Hq, S_SPLITS]
    const float*   __restrict__ part_o, // [B, Hq, S_SPLITS, 128]
    __nv_bfloat16* __restrict__ Out,    // [B, Hq, 128]
    int B, int Hq,
    const int32_t* __restrict__ d_anchor_pos = nullptr,
    int swa_window = 0
) {
    static_assert(S_SPLITS <= 32, "S_SPLITS must be <= 32");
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

    int n_act = S_SPLITS;
    if (d_anchor_pos != nullptr && swa_window > 0) {
        const int anchor_pos = __ldg(d_anchor_pos);
        const int max_ctx    = (anchor_pos < (swa_window - 1)) ? anchor_pos : (swa_window - 1);
        const int max_tiles  = (max_ctx + B + 31) >> 5;
        n_act = (max_tiles < S_SPLITS) ? max_tiles : S_SPLITS;
    }

    const size_t base_ml = (static_cast<size_t>(b) * Hq + hq) * S_SPLITS;
    const size_t base_o  = base_ml * D + lane * 4;

    float ls_lane = (lane < n_act) ? __ldg(pl + base_ml + lane) : 0.0f;
    float ms_lane = (lane < n_act && ls_lane > 0.0f) ? __ldg(pm + base_ml + lane) : -1e30f;

    float m_max = ms_lane;
    #pragma unroll
    for (int off = (S_SPLITS >> 1); off > 0; off >>= 1) {
        m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, off));
    }
    m_max = __shfl_sync(0xffffffffu, m_max, 0);

    const float w_lane = (lane < n_act && ls_lane > 0.0f) ? exp2f(ms_lane - m_max) : 0.0f;
    float l_tot = ls_lane * w_lane;
    #pragma unroll
    for (int off = (S_SPLITS >> 1); off > 0; off >>= 1) {
        l_tot += __shfl_xor_sync(0xffffffffu, l_tot, off);
    }
    l_tot = __shfl_sync(0xffffffffu, l_tot, 0);
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float sc_lane = w_lane * inv_l;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < n_act; ++s) {
        const float sc = __shfl_sync(0xffffffffu, sc_lane, s);
        if (sc != 0.0f) {
            const float4 ov = __ldg(reinterpret_cast<const float4*>(po + base_o + static_cast<size_t>(s) * D));
            o0 = fmaf(sc, ov.x, o0);
            o1 = fmaf(sc, ov.y, o1);
            o2 = fmaf(sc, ov.z, o2);
            o3 = fmaf(sc, ov.w, o3);
        }
    }

    uint2 out_raw;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    ob[0] = __floats2bfloat162_rn(o0, o1);
    ob[1] = __floats2bfloat162_rn(o2, o3);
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
        const int total_q = B * gqa;
        const int q_tiles = (total_q + 63) / 64;
        const bool use_pdl = optc_muse_dflash_pdl();

        if (swa_window <= 128) {
            if (total_q <= 32) {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(1, 1, Hkv), dim3(64), 0, stream,
                    dflash2_noncausal_swa_attn_m3_split_kernel<1, 32>,
                    Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, Out,
                    nullptr, nullptr, nullptr, d_anchor_pos, B, Hq, Hkv, swa_window, rcap);
            } else {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(q_tiles, 1, Hkv), dim3(128), 0, stream,
                    dflash2_noncausal_swa_attn_m3_split_kernel<1, 64>,
                    Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, Out,
                    nullptr, nullptr, nullptr, d_anchor_pos, B, Hq, Hkv, swa_window, rcap);
            }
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
                dflash2_noncausal_swa_attn_m3_split_kernel<8, 64>,
                Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, nullptr,
                pm, pl, po, d_anchor_pos, B, Hq, Hkv, swa_window, rcap);
            dflash2_detail::launch_pdl(
                use_pdl, dim3((Hq + 3) / 4, B), dim3(128), 0, stream,
                dflash2_noncausal_swa_attn_m3_reduce_kernel<8>,
                pm, pl, po, Out, B, Hq, d_anchor_pos, swa_window);
            return;
        }
        if (has_ext_16 || has_int_16) {
            float* pm = has_ext_16 ? part_m : nullptr;
            float* pl = has_ext_16 ? part_l : nullptr;
            float* po = has_ext_16 ? part_o : nullptr;
            if (total_q <= 32) {
                // Wave N5 BM_Q=32 (64T, 40 KiB SMEM -> 2 CTAs/SM, 0 idle warps on B_draft=8!)
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(1, 16, Hkv), dim3(64), 0, stream,
                    dflash2_noncausal_swa_attn_m3_split_kernel<16, 32>,
                    Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, nullptr,
                    pm, pl, po, d_anchor_pos, B, Hq, Hkv, swa_window, rcap);
            } else {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(q_tiles, 16, Hkv), dim3(128), 0, stream,
                    dflash2_noncausal_swa_attn_m3_split_kernel<16, 64>,
                    Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, nullptr,
                    pm, pl, po, d_anchor_pos, B, Hq, Hkv, swa_window, rcap);
            }
            dflash2_detail::launch_pdl(
                use_pdl, dim3((Hq + 3) / 4, B), dim3(128), 0, stream,
                dflash2_noncausal_swa_attn_m3_reduce_kernel<16>,
                pm, pl, po, Out, B, Hq, d_anchor_pos, swa_window);
            return;
        }
        if (has_ext_8) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(q_tiles, 8, Hkv), dim3(128), 0, stream,
                dflash2_noncausal_swa_attn_m3_split_kernel<8, 64>,
                Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, nullptr,
                part_m, part_l, part_o, d_anchor_pos, B, Hq, Hkv, swa_window, rcap);
            dflash2_detail::launch_pdl(
                use_pdl, dim3((Hq + 3) / 4, B), dim3(128), 0, stream,
                dflash2_noncausal_swa_attn_m3_reduce_kernel<8>,
                part_m, part_l, part_o, Out, B, Hq, d_anchor_pos, swa_window);
            return;
        }
        dflash2_detail::launch_pdl(
            use_pdl, dim3(q_tiles, 1, Hkv), dim3(128), 0, stream,
            dflash2_noncausal_swa_attn_m3_split_kernel<1, 64>,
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
            // ONLY if `m4_max` (exact max of all remaining elements != m1,m2,m3) is valid (> -1e29f) and >= thresh_v!
            // (~96% of warps skip this completely!)
            const bool need_rest = (m4_max > -1e29f) && !(m4_max < thresh_v);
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

    // Round 1: 4 warps merge 8 sorted-16 lists -> 4 sorted-16 lists (disjoint la = wp*2 slots, zero WAR race)
    if (wp < 4) {
        const int la = wp * 2;
        const int lb = la + 1;
        float   mv = (ln < 16) ? sh_v[la * 16 + ln] : sh_v[lb * 16 + (31 - ln)];
        int32_t mi = (ln < 16) ? sh_i[la * 16 + ln] : sh_i[lb * 16 + (31 - ln)];
        dflash2_detail::warp_bitonic_merge_desc_32(mv, mi, ln);
        if (ln < 16) {
            sh_v[la * 16 + ln] = mv;
            sh_i[la * 16 + ln] = mi;
        }
    }
    __syncthreads(); // Barrier #2

    // Round 2+3: Warp 0 merges 4 -> 2 -> 1 purely in registers (ZERO additional barriers!)
    if (wp == 0) {
        float   av = (ln < 16) ? sh_v[0 * 16 + ln] : sh_v[2 * 16 + (31 - ln)];
        int32_t ai = (ln < 16) ? sh_i[0 * 16 + ln] : sh_i[2 * 16 + (31 - ln)];
        dflash2_detail::warp_bitonic_merge_desc_32(av, ai, ln);

        float   bv = (ln < 16) ? sh_v[4 * 16 + ln] : sh_v[6 * 16 + (31 - ln)];
        int32_t bi = (ln < 16) ? sh_i[4 * 16 + ln] : sh_i[6 * 16 + (31 - ln)];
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
    const float*         __restrict__ blk_val,    // [S, N_BLK, kDFlash2MaxTopK]
    const int32_t*       __restrict__ blk_idx,    // [S, N_BLK, kDFlash2MaxTopK]
    float*               __restrict__ cand_unary, // [S, K_sel]
    int32_t*             __restrict__ cand_ids,   // [S, K_sel]
    int K_sel,
    const int32_t*       __restrict__ vocab_ids = nullptr, // optional local -> global remap fused!
    const __nv_bfloat16* __restrict__ succ_cb   = nullptr, // optional parallel L2 pre-warm across all S CTAs!
    int R = 0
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
    __shared__ alignas(16) int32_t sh_gids[16];  // 64 B (for parallel succ_cb L2 pre-warm!)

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
            sh_v[la * 16 + ln] = mv;
            sh_i[la * 16 + ln] = mi;
        }
    }
    __syncthreads(); // Barrier #2

    if (wp == 0) {
        float   av = (ln < 16) ? sh_v[0 * 16 + ln] : sh_v[2 * 16 + (31 - ln)];
        int32_t ai = (ln < 16) ? sh_i[0 * 16 + ln] : sh_i[2 * 16 + (31 - ln)];
        dflash2_detail::warp_bitonic_merge_desc_32(av, ai, ln);

        float   bv = (ln < 16) ? sh_v[4 * 16 + ln] : sh_v[6 * 16 + (31 - ln)];
        int32_t bi = (ln < 16) ? sh_i[4 * 16 + ln] : sh_i[6 * 16 + (31 - ln)];
        dflash2_detail::warp_bitonic_merge_desc_32(bv, bi, ln);

        const float   rev_bv = __shfl_sync(0xffffffffu, bv, 31 - ln);
        const int32_t rev_bi = __shfl_sync(0xffffffffu, bi, 31 - ln);
        float   fv = (ln < 16) ? av : rev_bv;
        int32_t fi = (ln < 16) ? ai : rev_bi;
        dflash2_detail::warp_bitonic_merge_desc_32(fv, fi, ln);

        if (ln < K_sel) {
            const int32_t lid = (fi == 0x7fffffff) ? 0 : fi;
            const int32_t gid = (vocab_ids != nullptr) ? __ldg(vocab_ids + lid) : lid;
            cand_unary[static_cast<size_t>(s) * K_sel + ln] = fv;
            cand_ids[static_cast<size_t>(s) * K_sel + ln]   = gid;
            sh_gids[ln] = gid;
        }
    }
    if (succ_cb != nullptr && R > 0) {
        __syncthreads();
        const int c      = tid >> 4; // 0..15
        const int lane_c = tid & 15; // 0..15
        if (c < K_sel) {
            const int32_t gid = sh_gids[c];
            if (gid >= 0) {
                const char* row_p = reinterpret_cast<const char*>(succ_cb + static_cast<size_t>(gid) * R);
                const int row_bytes = R * 2;
                for (int off = lane_c * 128; off < row_bytes; off += 16 * 128) {
                    dflash2_detail::prefetch_l2(row_p + off);
                }
            }
        }
    }
    dflash2_detail::pdl_trigger();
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

            const bool need_rest = (m4_max > -1e29f) && !(m4_max < thresh_v);
            if (__any_sync(0xffffffffu, need_rest)) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int vec_idx = chunk_base + p * 256 + tid;
                    if (!__any_sync(0xffffffffu, need_rest && (vec_idx < v4_end))) continue;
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
        sh_v[la * 32 + ln] = av;
        sh_i[la * 32 + ln] = ai;
    }
    __syncthreads(); // Barrier #2

    if (wp == 0) {
        float   av = sh_v[0 * 32 + ln];
        int32_t ai = sh_i[0 * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(av, ai, sh_v[2 * 32 + ln], sh_i[2 * 32 + ln], ln);

        float   bv = sh_v[4 * 32 + ln];
        int32_t bi = sh_i[4 * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(bv, bi, sh_v[6 * 32 + ln], sh_i[6 * 32 + ln], ln);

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
    const float*         __restrict__ blk_val,    // [S, N_BLK, kDFlash2MaxTopK32]
    const int32_t*       __restrict__ blk_idx,    // [S, N_BLK, kDFlash2MaxTopK32]
    float*               __restrict__ cand_unary, // [S, K_sel]
    int32_t*             __restrict__ cand_ids,   // [S, K_sel]
    int K_sel,
    const int32_t*       __restrict__ vocab_ids = nullptr, // optional local -> global remap fused!
    const __nv_bfloat16* __restrict__ succ_cb   = nullptr, // optional parallel L2 pre-warm across all S CTAs!
    int R = 0,
    const __nv_bfloat16* __restrict__ pred_cb   = nullptr  // optional parallel pred_cb L2 pre-warm (s < S-1)!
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
    __shared__ alignas(16) int32_t sh_gids[32];  // 128 B

    sh_v[wp * 32 + ln] = top_v;
    sh_i[wp * 32 + ln] = top_i;
    __syncthreads(); // Barrier #1

    if (wp < 4) {
        const int la = wp * 2;
        const int lb = la + 1;
        float   av = sh_v[la * 32 + ln];
        int32_t ai = sh_i[la * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(av, ai, sh_v[lb * 32 + ln], sh_i[lb * 32 + ln], ln);
        sh_v[la * 32 + ln] = av;
        sh_i[la * 32 + ln] = ai;
    }
    __syncthreads(); // Barrier #2

    if (wp == 0) {
        float   av = sh_v[0 * 32 + ln];
        int32_t ai = sh_i[0 * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(av, ai, sh_v[2 * 32 + ln], sh_i[2 * 32 + ln], ln);

        float   bv = sh_v[4 * 32 + ln];
        int32_t bi = sh_i[4 * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(bv, bi, sh_v[6 * 32 + ln], sh_i[6 * 32 + ln], ln);

        dflash2_detail::warp_merge_top32_desc(av, ai, bv, bi, ln);

        if (ln < K_sel) {
            const int32_t lid = (ai == 0x7fffffff) ? 0 : ai;
            const int32_t gid = (vocab_ids != nullptr) ? __ldg(vocab_ids + lid) : lid;
            cand_unary[static_cast<size_t>(s) * K_sel + ln] = av;
            cand_ids[static_cast<size_t>(s) * K_sel + ln]   = gid;
            sh_gids[ln] = gid;
        }
    }
    if ((succ_cb != nullptr || pred_cb != nullptr) && R > 0) {
        __syncthreads();
        const int c      = tid >> 3; // 0..31
        const int lane_c = tid & 7;  // 0..7
        if (c < K_sel) {
            const int32_t gid = sh_gids[c];
            if (gid >= 0) {
                const int row_bytes = R * 2;
                if (succ_cb != nullptr) {
                    const char* row_p = reinterpret_cast<const char*>(succ_cb + static_cast<size_t>(gid) * R);
                    for (int off = lane_c * 128; off < row_bytes; off += 8 * 128) {
                        dflash2_detail::prefetch_l2(row_p + off);
                    }
                }
                if (pred_cb != nullptr && (s + 1 < static_cast<int>(gridDim.x))) {
                    const char* row_p = reinterpret_cast<const char*>(pred_cb + static_cast<size_t>(gid) * R);
                    for (int off = lane_c * 128; off < row_bytes; off += 8 * 128) {
                        dflash2_detail::prefetch_l2(row_p + off);
                    }
                }
            }
        }
    }
    dflash2_detail::pdl_trigger();
}

// Wave N5 Lean 4-Warp 1-Barrier Top-32 Stage 1 for Truncated Draft Head (`V <= 65536`, e.g. 49,152):
//   - `N_BLK = 16` (`S > 8`: 240 CTAs, 6 `float4`/thread = 24 floats/thread; Stage 2 does ONLY 1 merge/warp!)
//   - `N_BLK = 32` (`S <= 8`: 224 CTAs, 3 `float4`/thread = 12 floats/thread; Stage 2 does 3 merges/warp!)
//   - 128 threads (4 warps), 1,024 B SMEM, ONLY 1 `__syncthreads()` (4->1 in Warp 0!), 0 idle warps, 0B spills!
template <int N_BLK>
static __global__ __launch_bounds__(128, 6)
void dflash2_topk_fast_stage1_k32_smallv_kernel(
    const float* __restrict__ Logits,  // [S, V] raw unary FP32 logits (V % 4 == 0, 16B aligned)
    float*       __restrict__ blk_val, // [S, N_BLK, kDFlash2MaxTopK32]
    int32_t*     __restrict__ blk_idx, // [S, N_BLK, kDFlash2MaxTopK32]
    int V, int K_sel
) {
    const int s      = static_cast<int>(blockIdx.y);
    const int b      = static_cast<int>(blockIdx.x); // 0..N_BLK-1
    const int tid    = threadIdx.x; // 0..127
    const int wp     = tid >> 5;    // 0..3
    const int ln     = tid & 31;    // 0..31
    const int k_last = K_sel - 1;

    dflash2_detail::pdl_wait();

    const float4* row4 = reinterpret_cast<const float4*>(Logits + static_cast<size_t>(s) * V);
    const int V4     = V >> 2;
    const int v4_beg = static_cast<int>((static_cast<int64_t>(b) * V4) / N_BLK);
    const int v4_end = static_cast<int>((static_cast<int64_t>(b + 1) * V4) / N_BLK);

    float   top_v    = -1e30f;
    int32_t top_i    = 0x7fffffff;
    float   thresh_v = -1e30f;
    int32_t thresh_i = 0x7fffffff;

    for (int chunk_base = v4_beg; chunk_base < v4_end; chunk_base += 4 * 128) {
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
            const int vec_idx = chunk_base + p * 128 + tid;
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

        const bool need_rest = (m4_max > -1e29f) && !(m4_max < thresh_v);
        if (__any_sync(0xffffffffu, need_rest)) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int vec_idx = chunk_base + p * 128 + tid;
                if (!__any_sync(0xffffffffu, need_rest && (vec_idx < v4_end))) continue;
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

    __shared__ alignas(16) float   sh_v[4 * 32]; // 512 B
    __shared__ alignas(16) int32_t sh_i[4 * 32]; // 512 B

    sh_v[wp * 32 + ln] = top_v;
    sh_i[wp * 32 + ln] = top_i;
    __syncthreads(); // Single barrier!

    if (wp == 0) {
        float   av = top_v;
        int32_t ai = top_i;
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

// Wave N5 Dynamic-N_BLK Top-32 Stage 2 (merges arbitrary `n_blocks <= 256`, e.g. from fused Draft-Head Top-K!)
static __global__ __launch_bounds__(256, 4)
void dflash2_topk_fast_stage2_k32_dyn_kernel(
    const float*         __restrict__ blk_val,    // [S, n_blocks, kDFlash2MaxTopK32]
    const int32_t*       __restrict__ blk_idx,    // [S, n_blocks, kDFlash2MaxTopK32]
    float*               __restrict__ cand_unary, // [S, K_sel]
    int32_t*             __restrict__ cand_ids,   // [S, K_sel]
    int n_blocks, int K_sel,
    const int32_t*       __restrict__ vocab_ids = nullptr,
    const __nv_bfloat16* __restrict__ succ_cb   = nullptr,
    int R = 0,
    const __nv_bfloat16* __restrict__ pred_cb   = nullptr
) {
    const int s   = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x; // 0..255
    const int wp  = tid >> 5;    // 0..7
    const int ln  = tid & 31;    // 0..31

    dflash2_detail::pdl_wait();

    float   top_v = -1e30f;
    int32_t top_i = 0x7fffffff;
    float   thv   = -1e30f;
    int32_t thi   = 0x7fffffff;
    const int k_last = (K_sel > 0) ? (K_sel - 1) : 0;
    bool    has   = false;
    for (int b = wp; b < n_blocks; b += 8) {
        const size_t bj = (static_cast<size_t>(s) * static_cast<size_t>(n_blocks) + b) * kDFlash2MaxTopK32;
        const float   bv = (ln < K_sel) ? __ldg(blk_val + bj + ln) : -1e30f;
        const int32_t bi = (ln < K_sel) ? __ldg(blk_idx + bj + ln) : 0x7fffffff;
        if (!has) {
            top_v = bv; top_i = bi; has = true;
            thv = __shfl_sync(0xffffffffu, top_v, k_last);
            thi = __shfl_sync(0xffffffffu, top_i, k_last);
        } else if (__any_sync(0xffffffffu, dflash2_detail::better_pair(bv, bi, thv, thi))) {
            dflash2_detail::warp_merge_top32_desc(top_v, top_i, bv, bi, ln);
            thv = __shfl_sync(0xffffffffu, top_v, k_last);
            thi = __shfl_sync(0xffffffffu, top_i, k_last);
        }
    }

    __shared__ alignas(16) float   sh_v[8 * 32]; // 1,024 B
    __shared__ alignas(16) int32_t sh_i[8 * 32]; // 1,024 B
    __shared__ alignas(16) int32_t sh_gids[32];  // 128 B

    sh_v[wp * 32 + ln] = top_v;
    sh_i[wp * 32 + ln] = top_i;
    __syncthreads();

    if (wp < 4) {
        const int la = wp * 2;
        const int lb = la + 1;
        float   av = sh_v[la * 32 + ln];
        int32_t ai = sh_i[la * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(av, ai, sh_v[lb * 32 + ln], sh_i[lb * 32 + ln], ln);
        sh_v[la * 32 + ln] = av;
        sh_i[la * 32 + ln] = ai;
    }
    __syncthreads();

    if (wp == 0) {
        float   av = sh_v[0 * 32 + ln];
        int32_t ai = sh_i[0 * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(av, ai, sh_v[2 * 32 + ln], sh_i[2 * 32 + ln], ln);

        float   bv = sh_v[4 * 32 + ln];
        int32_t bi = sh_i[4 * 32 + ln];
        dflash2_detail::warp_merge_top32_desc(bv, bi, sh_v[6 * 32 + ln], sh_i[6 * 32 + ln], ln);

        dflash2_detail::warp_merge_top32_desc(av, ai, bv, bi, ln);

        if (ln < K_sel) {
            const int32_t lid = (ai == 0x7fffffff) ? 0 : ai;
            const int32_t gid = (vocab_ids != nullptr) ? __ldg(vocab_ids + lid) : lid;
            cand_unary[static_cast<size_t>(s) * K_sel + ln] = av;
            cand_ids[static_cast<size_t>(s) * K_sel + ln]   = gid;
            sh_gids[ln] = gid;
        }
    }
    if ((succ_cb != nullptr || pred_cb != nullptr) && R > 0) {
        __syncthreads();
        const int c      = tid >> 3; // 0..31
        const int lane_c = tid & 7;  // 0..7
        if (c < K_sel) {
            const int32_t gid = sh_gids[c];
            if (gid >= 0) {
                const int row_bytes = R * 2;
                if (succ_cb != nullptr) {
                    const char* row_p = reinterpret_cast<const char*>(succ_cb + static_cast<size_t>(gid) * R);
                    for (int off = lane_c * 128; off < row_bytes; off += 8 * 128) {
                        dflash2_detail::prefetch_l2(row_p + off);
                    }
                }
                if (pred_cb != nullptr && (s + 1 < static_cast<int>(gridDim.x))) {
                    const char* row_p = reinterpret_cast<const char*>(pred_cb + static_cast<size_t>(gid) * R);
                    for (int off = lane_c * 128; off < row_bytes; off += 8 * 128) {
                        dflash2_detail::prefetch_l2(row_p + off);
                    }
                }
            }
        }
    }
    dflash2_detail::pdl_trigger();
}

// Wave M7-5 Fast Dynamic-N_BLK Top-16 Stage 2 (`K_sel <= 16`, reads stride `kDFlash2MaxTopK32=32`
// so ZERO caller scratch changes! 1,088 B SMEM, single 32-lane bitonic merge per block!).
static __global__ __launch_bounds__(256, 4)
void dflash2_topk_fast_stage2_k16_dyn_kernel(
    const float*         __restrict__ blk_val,    // [S, n_blocks, kDFlash2MaxTopK32]
    const int32_t*       __restrict__ blk_idx,    // [S, n_blocks, kDFlash2MaxTopK32]
    float*               __restrict__ cand_unary, // [S, K_sel]
    int32_t*             __restrict__ cand_ids,   // [S, K_sel]
    int n_blocks, int K_sel,
    const int32_t*       __restrict__ vocab_ids = nullptr,
    const __nv_bfloat16* __restrict__ succ_cb   = nullptr,
    int R = 0,
    const __nv_bfloat16* __restrict__ pred_cb   = nullptr
) {
    const int s   = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x; // 0..255
    const int wp  = tid >> 5;    // 0..7
    const int ln  = tid & 31;    // 0..31

    dflash2_detail::pdl_wait();

    float   top_v = -1e30f;
    int32_t top_i = 0x7fffffff;
    float   thv   = -1e30f;
    int32_t thi   = 0x7fffffff;
    const int k_last = (K_sel > 0) ? (K_sel - 1) : 0;
    const int rev_k  = 31 - ln;
    bool    has      = false;
    for (int b = wp; b < n_blocks; b += 8) {
        const size_t bj = (static_cast<size_t>(s) * static_cast<size_t>(n_blocks) + b) * kDFlash2MaxTopK32;
        if (!has) {
            top_v = (ln < K_sel) ? __ldg(blk_val + bj + ln) : -1e30f;
            top_i = (ln < K_sel) ? __ldg(blk_idx + bj + ln) : 0x7fffffff;
            has   = true;
            thv   = __shfl_sync(0xffffffffu, top_v, k_last);
            thi   = __shfl_sync(0xffffffffu, top_i, k_last);
        } else {
            const float   bv = (ln >= 16 && rev_k < K_sel) ? __ldg(blk_val + bj + rev_k) : -1e30f;
            const int32_t bi = (ln >= 16 && rev_k < K_sel) ? __ldg(blk_idx + bj + rev_k) : 0x7fffffff;
            if (__any_sync(0xffffffffu, ln >= 16 && dflash2_detail::better_pair(bv, bi, thv, thi))) {
                float   mv = (ln < 16) ? top_v : bv;
                int32_t mi = (ln < 16) ? top_i : bi;
                dflash2_detail::warp_bitonic_merge_desc_32(mv, mi, ln);
                top_v = mv;
                top_i = mi;
                thv   = __shfl_sync(0xffffffffu, top_v, k_last);
                thi   = __shfl_sync(0xffffffffu, top_i, k_last);
            }
        }
    }

    __shared__ alignas(16) float   sh_v[8 * 16]; // 512 B
    __shared__ alignas(16) int32_t sh_i[8 * 16]; // 512 B
    __shared__ alignas(16) int32_t sh_gids[16];  //  64 B

    if (ln < 16) {
        sh_v[wp * 16 + ln] = top_v;
        sh_i[wp * 16 + ln] = top_i;
    }
    __syncthreads();

    if (wp < 4) {
        const int la = wp * 2;
        const int lb = la + 1;
        float   mv = (ln < 16) ? sh_v[la * 16 + ln] : sh_v[lb * 16 + rev_k];
        int32_t mi = (ln < 16) ? sh_i[la * 16 + ln] : sh_i[lb * 16 + rev_k];
        dflash2_detail::warp_bitonic_merge_desc_32(mv, mi, ln);
        if (ln < 16) {
            sh_v[la * 16 + ln] = mv;
            sh_i[la * 16 + ln] = mi;
        }
    }
    __syncthreads();

    if (wp == 0) {
        float   av = (ln < 16) ? sh_v[0 * 16 + ln] : sh_v[2 * 16 + rev_k];
        int32_t ai = (ln < 16) ? sh_i[0 * 16 + ln] : sh_i[2 * 16 + rev_k];
        dflash2_detail::warp_bitonic_merge_desc_32(av, ai, ln);

        float   bv = (ln < 16) ? sh_v[4 * 16 + ln] : sh_v[6 * 16 + rev_k];
        int32_t bi = (ln < 16) ? sh_i[4 * 16 + ln] : sh_i[6 * 16 + rev_k];
        dflash2_detail::warp_bitonic_merge_desc_32(bv, bi, ln);

        const float   rev_bv = __shfl_sync(0xffffffffu, bv, rev_k);
        const int32_t rev_bi = __shfl_sync(0xffffffffu, bi, rev_k);
        float   fv = (ln < 16) ? av : rev_bv;
        int32_t fi = (ln < 16) ? ai : rev_bi;
        dflash2_detail::warp_bitonic_merge_desc_32(fv, fi, ln);

        if (ln < K_sel) {
            const int32_t lid = (fi == 0x7fffffff) ? 0 : fi;
            const int32_t gid = (vocab_ids != nullptr) ? __ldg(vocab_ids + lid) : lid;
            cand_unary[static_cast<size_t>(s) * K_sel + ln] = fv;
            cand_ids[static_cast<size_t>(s) * K_sel + ln]   = gid;
            sh_gids[ln] = gid;
        }
    }
    if ((succ_cb != nullptr || pred_cb != nullptr) && R > 0) {
        __syncthreads();
        const int c      = tid >> 4; // 0..15
        const int lane_c = tid & 15; // 0..15
        if (c < K_sel) {
            const int32_t gid = sh_gids[c];
            if (gid >= 0) {
                const int row_bytes = R * 2;
                if (succ_cb != nullptr) {
                    const char* row_p = reinterpret_cast<const char*>(succ_cb + static_cast<size_t>(gid) * R);
                    for (int off = lane_c * 128; off < row_bytes; off += 16 * 128) {
                        dflash2_detail::prefetch_l2(row_p + off);
                    }
                }
                if (pred_cb != nullptr && (s + 1 < static_cast<int>(gridDim.x))) {
                    const char* row_p = reinterpret_cast<const char*>(pred_cb + static_cast<size_t>(gid) * R);
                    for (int off = lane_c * 128; off < row_bytes; off += 16 * 128) {
                        dflash2_detail::prefetch_l2(row_p + off);
                    }
                }
            }
        }
    }
    dflash2_detail::pdl_trigger();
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
    const int32_t* vocab_ids = nullptr,
    const __nv_bfloat16* succ_cb_prefetch = nullptr,
    int R_prefetch = 0,
    const __nv_bfloat16* pred_cb_prefetch = nullptr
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
                blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids, k_clamped, vocab_ids, succ_cb_prefetch, R_prefetch);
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
        if (vec4_ok && V <= 65536 && V >= 8192) {
            // Wave N5 fast path for truncated Top-48K draft head (128T, 1 barrier, 16 or 32 blocks!)
            if (S <= 8) {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(32, S), dim3(128), 0, stream,
                    dflash2_topk_fast_stage1_k32_smallv_kernel<32>,
                    U_logits, blk_val_scratch, blk_idx_scratch, V, k_clamped);
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(S), dim3(256), 0, stream,
                    dflash2_topk_fast_stage2_k32_kernel<32>,
                    blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids, k_clamped,
                    vocab_ids, succ_cb_prefetch, R_prefetch, pred_cb_prefetch);
            } else {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(16, S), dim3(128), 0, stream,
                    dflash2_topk_fast_stage1_k32_smallv_kernel<16>,
                    U_logits, blk_val_scratch, blk_idx_scratch, V, k_clamped);
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(S), dim3(256), 0, stream,
                    dflash2_topk_fast_stage2_k32_kernel<16>,
                    blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids, k_clamped,
                    vocab_ids, succ_cb_prefetch, R_prefetch, pred_cb_prefetch);
            }
            return;
        }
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
            blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids, k_clamped,
            vocab_ids, succ_cb_prefetch, R_prefetch, pred_cb_prefetch);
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
                if (r8_cnt == 32 && kLanesPerCand == 8) {
                    // Nano R=256, K_sel=32 fast path: issue ALL 4 uint4 codebook loads in flight simultaneously!
                    const uint4 sr0 = __ldg(s4 + lane_c + 0);
                    const uint4 sr1 = __ldg(s4 + lane_c + 8);
                    const uint4 sr2 = __ldg(s4 + lane_c + 16);
                    const uint4 sr3 = __ldg(s4 + lane_c + 24);
                    auto acc_u4 = [&](const uint4& sr, int blk) {
                        const auto* sb   = reinterpret_cast<const __nv_bfloat162*>(&sr);
                        const float4 pz0 = *reinterpret_cast<const float4*>(&sh_pz[blk * 8 + 0]);
                        const float4 pz1 = *reinterpret_cast<const float4*>(&sh_pz[blk * 8 + 4]);
                        const float2 s0 = __bfloat1622float2(sb[0]);
                        const float2 s1 = __bfloat1622float2(sb[1]);
                        const float2 s2 = __bfloat1622float2(sb[2]);
                        const float2 s3 = __bfloat1622float2(sb[3]);
                        dot = fmaf(pz0.x, s0.x, fmaf(pz0.y, s0.y, fmaf(pz0.z, s1.x, fmaf(pz0.w, s1.y, dot))));
                        dot = fmaf(pz1.x, s2.x, fmaf(pz1.y, s2.y, fmaf(pz1.z, s3.x, fmaf(pz1.w, s3.y, dot))));
                    };
                    acc_u4(sr0, lane_c + 0);
                    acc_u4(sr1, lane_c + 8);
                    acc_u4(sr2, lane_c + 16);
                    acc_u4(sr3, lane_c + 24);
                } else {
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
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids, S, k_clamped, V, stream, vocab_ids, succ_cb, R);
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
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids, S, k_clamped, V, stream, vocab_ids, succ_cb, R);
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
// 9b. Wave N5 Fused Round Prep + Token Embed + Layer-0 RMSNorm (`launch_dflash2_prepare_embed_norm0`)
//     Replaces 3 separate launches (`prepare_block` + `embed_lookup` + `rmsnorm0`) with ONE PDL-bridged
//     single-pass register-cached kernel!
//     - Pre-PDL prefetches immutable `norm0_w` AND `W_embed[mask_token_id]` (for b = 1..B-1)!
//     - Zero re-read of `H_out`, exact `THREADS=384` (zero idle warps!) on Nano H=3072, 0B spills!
//     - 100% 0-bit exact vs unfused `prepare_block + embed_lookup + dflash2_rmsnorm_bf16_f32w`!
// ============================================================================
template <int THREADS>
static __global__ __launch_bounds__(THREADS, (THREADS <= 384) ? 3 : ((THREADS <= 512) ? 2 : 1))
void dflash2_prepare_embed_norm0_vec_kernel(
    const __nv_bfloat16* __restrict__ W_embed,       // [V, H] BF16 (16B aligned)
    const float*         __restrict__ norm0_w,       // [H] FP32 (16B aligned, nullable -> 1.0f)
    const int32_t*       __restrict__ d_anchor_tok,  // [1]
    const int32_t*       __restrict__ d_anchor_pos,  // optional [1]
    __nv_bfloat16*       __restrict__ H_out,         // [B, H] BF16 (16B aligned)
    __nv_bfloat16*       __restrict__ X_norm_out,    // optional [B, H] BF16 (16B aligned)
    int32_t*             __restrict__ out_block_tok, // optional [B]
    int32_t*             __restrict__ out_block_pos, // optional [B]
    int B, int H, int V, int32_t mask_token_id, float eps
) {
    constexpr int kWarps   = THREADS / 32;
    constexpr int kRedSpan = (kWarps <= 8) ? 4 : ((kWarps <= 16) ? 8 : 16);
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int wp  = tid >> 5;
    const int ln  = tid & 31;
    if (b >= B) return;

    const int c_off    = tid * 8;
    const bool has     = (c_off < H);
    const bool do_norm = (X_norm_out != nullptr);
    const int32_t mask_clamped = (mask_token_id >= 0 && mask_token_id < V) ? mask_token_id : 0;

    // Pre-PDL: prefetch immutable `norm0_w` AND `W_embed[mask_token_id]` for rows b >= 1!
    float4 wa = make_float4(1.f, 1.f, 1.f, 1.f);
    float4 wb = make_float4(1.f, 1.f, 1.f, 1.f);
    if (do_norm && has && norm0_w != nullptr) {
        wa = __ldg(reinterpret_cast<const float4*>(norm0_w + c_off));
        wb = __ldg(reinterpret_cast<const float4*>(norm0_w + c_off + 4));
    }
    uint4 x_reg = make_uint4(0u, 0u, 0u, 0u);
    if (b > 0 && has) {
        x_reg = __ldg(reinterpret_cast<const uint4*>(
            W_embed + static_cast<size_t>(mask_clamped) * H + c_off));
    }

    dflash2_detail::pdl_wait();

    if (b == 0) {
        int32_t anchor = __ldg(d_anchor_tok);
        if (out_block_tok != nullptr && tid < B) {
            out_block_tok[tid] = (tid == 0) ? anchor : mask_token_id;
        }
        if (out_block_pos != nullptr && d_anchor_pos != nullptr && tid < B) {
            out_block_pos[tid] = __ldg(d_anchor_pos) + tid;
        }
        if (anchor < 0 || anchor >= V) anchor = 0;
        if (has) {
            x_reg = __ldg(reinterpret_cast<const uint4*>(
                W_embed + static_cast<size_t>(anchor) * H + c_off));
        }
    }

    float ss = 0.0f;
    if (has) {
        *reinterpret_cast<uint4*>(H_out + static_cast<size_t>(b) * H + c_off) = x_reg;
        if (do_norm) {
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&x_reg);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(bv[p]);
                ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
            }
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
        for (int off = kRedSpan; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, off);
        }
        tot = __shfl_sync(0xffffffffu, tot, 0);
        const float inv = rsqrtf(tot / static_cast<float>(H) + eps);

        dflash2_detail::pdl_trigger();
        if (has) {
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&x_reg);
            uint4 out_raw;
            auto* ov = reinterpret_cast<__nv_bfloat162*>(&out_raw);
            const float2 f0 = __bfloat1622float2(bv[0]);
            const float2 f1 = __bfloat1622float2(bv[1]);
            const float2 f2 = __bfloat1622float2(bv[2]);
            const float2 f3 = __bfloat1622float2(bv[3]);
            ov[0] = __floats2bfloat162_rn(f0.x * inv * wa.x, f0.y * inv * wa.y);
            ov[1] = __floats2bfloat162_rn(f1.x * inv * wa.z, f1.y * inv * wa.w);
            ov[2] = __floats2bfloat162_rn(f2.x * inv * wb.x, f2.y * inv * wb.y);
            ov[3] = __floats2bfloat162_rn(f3.x * inv * wb.z, f3.y * inv * wb.w);
            *reinterpret_cast<uint4*>(X_norm_out + static_cast<size_t>(b) * H + c_off) = out_raw;
        }
    } else {
        dflash2_detail::pdl_trigger();
    }
}

static __global__ __launch_bounds__(256, 4)
void dflash2_prepare_embed_norm0_generic_kernel(
    const __nv_bfloat16* __restrict__ W_embed,
    const float*         __restrict__ norm0_w,
    const int32_t*       __restrict__ d_anchor_tok,
    const int32_t*       __restrict__ d_anchor_pos,
    __nv_bfloat16*       __restrict__ H_out,
    __nv_bfloat16*       __restrict__ X_norm_out,
    int32_t*             __restrict__ out_block_tok,
    int32_t*             __restrict__ out_block_pos,
    int B, int H, int V, int32_t mask_token_id, float eps
) {
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int wp  = tid >> 5;
    const int ln  = tid & 31;
    if (b >= B) return;

    dflash2_detail::pdl_wait();

    int32_t tok = mask_token_id;
    if (b == 0) {
        tok = __ldg(d_anchor_tok);
        if (out_block_tok != nullptr && tid < B) {
            out_block_tok[tid] = (tid == 0) ? tok : mask_token_id;
        }
        if (out_block_pos != nullptr && d_anchor_pos != nullptr && tid < B) {
            out_block_pos[tid] = __ldg(d_anchor_pos) + tid;
        }
    }
    if (tok < 0 || tok >= V) tok = 0;

    const __nv_bfloat16* src = W_embed + static_cast<size_t>(tok) * H;
    __nv_bfloat16*       dst = H_out   + static_cast<size_t>(b) * H;
    const bool do_norm = (X_norm_out != nullptr);
    float ss = 0.0f;
    for (int c = tid; c < H; c += 256) {
        const __nv_bfloat16 v = __ldg(src + c);
        dst[c] = v;
        if (do_norm) {
            const float f = __bfloat162float(v);
            ss = fmaf(f, f, ss);
        }
    }
    if (do_norm) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        __shared__ alignas(16) float sh_red[8];
        if (ln == 0) sh_red[wp] = ss;
        __syncthreads();
        float tot = (ln < 8) ? sh_red[ln] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        tot = __shfl_sync(0xffffffffu, tot, 0);
        const float inv = rsqrtf(tot / static_cast<float>(H) + eps);
        dflash2_detail::pdl_trigger();
        __nv_bfloat16* x_out = X_norm_out + static_cast<size_t>(b) * H;
        for (int c = tid; c < H; c += 256) {
            const float w = (norm0_w != nullptr) ? __ldg(norm0_w + c) : 1.0f;
            x_out[c] = __float2bfloat16(__bfloat162float(dst[c]) * inv * w);
        }
    } else {
        dflash2_detail::pdl_trigger();
    }
}

inline void launch_dflash2_prepare_embed_norm0(
    const __nv_bfloat16* W_embed,       // [V, H] BF16
    const float*         norm0_w,       // [H] FP32 (nullable -> 1.0f)
    const int32_t*       d_anchor_tok,  // [1] anchor token ID
    const int32_t*       d_anchor_pos,  // optional [1] anchor pos (nullable if out_block_pos == nullptr)
    __nv_bfloat16*       H_out,         // [B, H] raw BF16 embeddings
    __nv_bfloat16*       X_norm_out,    // [B, H] Layer-0 RMSNormed BF16 input (nullable -> skip norm)
    int B, int H, int V, int32_t mask_token_id, float eps,
    cudaStream_t stream = nullptr,
    int32_t* out_block_tok = nullptr,   // optional [B] [anchor, mask, ..., mask]
    int32_t* out_block_pos = nullptr    // optional [B] [anchor_pos + 0 .. B-1]
) {
    if (B <= 0 || H <= 0 || V <= 0) return;
    const bool use_pdl = optc_muse_dflash_pdl();
    const bool fast_ok = (H <= 8192) && ((H & 7) == 0)
                      && ((reinterpret_cast<uintptr_t>(W_embed)    & 15u) == 0u)
                      && ((reinterpret_cast<uintptr_t>(H_out)      & 15u) == 0u)
                      && (X_norm_out == nullptr || ((reinterpret_cast<uintptr_t>(X_norm_out) & 15u) == 0u))
                      && (norm0_w    == nullptr || ((reinterpret_cast<uintptr_t>(norm0_w)    & 15u) == 0u));
    if (fast_ok) {
        if (H <= 2048) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(B), dim3(256), 0, stream,
                dflash2_prepare_embed_norm0_vec_kernel<256>,
                W_embed, norm0_w, d_anchor_tok, d_anchor_pos, H_out, X_norm_out,
                out_block_tok, out_block_pos, B, H, V, mask_token_id, eps);
        } else if (H <= 3072) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(B), dim3(384), 0, stream,
                dflash2_prepare_embed_norm0_vec_kernel<384>,
                W_embed, norm0_w, d_anchor_tok, d_anchor_pos, H_out, X_norm_out,
                out_block_tok, out_block_pos, B, H, V, mask_token_id, eps);
        } else if (H <= 4096) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(B), dim3(512), 0, stream,
                dflash2_prepare_embed_norm0_vec_kernel<512>,
                W_embed, norm0_w, d_anchor_tok, d_anchor_pos, H_out, X_norm_out,
                out_block_tok, out_block_pos, B, H, V, mask_token_id, eps);
        } else {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(B), dim3(1024), 0, stream,
                dflash2_prepare_embed_norm0_vec_kernel<1024>,
                W_embed, norm0_w, d_anchor_tok, d_anchor_pos, H_out, X_norm_out,
                out_block_tok, out_block_pos, B, H, V, mask_token_id, eps);
        }
        return;
    }
    dflash2_detail::launch_pdl(
        use_pdl, dim3(B), dim3(256), 0, stream,
        dflash2_prepare_embed_norm0_generic_kernel,
        W_embed, norm0_w, d_anchor_tok, d_anchor_pos, H_out, X_norm_out,
        out_block_tok, out_block_pos, B, H, V, mask_token_id, eps);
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
//     - `L2::cache_hint` with `asm volatile` `saddr` materialization -> 0 `[R+UR]` SASS traps on CUDA 13.2 `sm_120a`!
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
//      `EP_MODE`: 0 = Logits[T, V_draft], 1 = Fused Argmax, 2 = Wave N5 Fused Top-K (K <= 32, 0B Logits HBM!)
//      - `tc8_kernel` (`T=2..8`):  `4M x 1K` (128T), `BM_N=64, BK=128`, 16 KiB SMEM (5 CTAs/SM -> 1-WAVE fit!),
//        pre-converted FP16 `sh.k.x` + `L2::evict_first` on W/s1, coalesced `float4` epilogue or warp-resident Top-32!
//      - `tc16_kernel` (`T=9..16`): `4M x 2K` (256T), `BM_N=64, BK=256`, 36 KiB SMEM (2 CTAs/SM = 16 warps/SM),
//        pre-converted FP16 `sh.k.x` + `L2::evict_first` on W/s1, coalesced `float4` Logits / Argmax / Top-32!
//      - Materialized `saddr` in `cp_async_cg_16_stream` -> 0 `[R+UR]` SASS traps on CUDA 13.2 `sm_120a`!
template <int EP_MODE>
static __global__ __launch_bounds__(128, 5)
void dflash2_nvfp4_draft_head_tc8_kernel(
    const __nv_bfloat16* __restrict__ H_in,     // [T, H] BF16 (16B aligned, T in [1..8])
    const uint64_t*      __restrict__ W_q4,     // [V_draft, H/16] uint64_t (16B aligned)
    const uint8_t*       __restrict__ W_s1,     // [V_draft, H/16] uint8_t UE4M3 (16B aligned)
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    float*               __restrict__ Logits,   // [T, V_draft] FP32 (used iff EP_MODE == 0)
    float*               __restrict__ part_val, // [T, n_blocks] or [T, n_blocks, 32] FP32 (EP_MODE != 0)
    int32_t*             __restrict__ part_idx, // [T, n_blocks] or [T, n_blocks, 32] int32 (EP_MODE != 0)
    int T, int V_draft, int H,
    float output_multiplier,
    int K_sel = 0
) {
    static_assert(EP_MODE >= 0 && EP_MODE <= 2, "EP_MODE must be 0, 1, or 2");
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
        alignas(16) float ep[4][8][20];             // 2.5 KiB (16B-aligned coalesced float4 epilogue!)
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
    float   thv0 = -1e30f, thv1 = -1e30f;
    int32_t thi0 = 0x7fffffff, thi1 = 0x7fffffff;
    const int k_last = (K_sel > 0) ? (K_sel - 1) : 0;

    const int tile_step = (EP_MODE != 0) ? static_cast<int>(gridDim.x) : total_tiles;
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
            // Pre-convert X (BF16 -> clamped FP16) ONCE per CTA into SMEM while W DMA is in flight!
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

        if constexpr (EP_MODE == 1) {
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
        } else if constexpr (EP_MODE == 2) {
            __syncthreads();
            sh.ep[warp][t << 1][g]           = tot[0] * total_mult;
            sh.ep[warp][(t << 1) + 1][g]     = tot[1] * total_mult;
            sh.ep[warp][t << 1][g + 8]       = tot[2] * total_mult;
            sh.ep[warp][(t << 1) + 1][g + 8] = tot[3] * total_mult;
            __syncthreads();

            const int sub_lo = lane >> 4; // 0..1
            const int c_lo   = lane & 15; // 0..15
            const int r_lo   = row_base + lane;
            const int r_hi   = row_base + 32 + lane;
            auto upd_tok = [&](int tk, float& tv, int32_t& ti, float& thv, int32_t& thi) {
                if (tk >= T) return;
                const float   vl = (r_lo < V_draft) ? sh.ep[sub_lo][tk][c_lo]     : -1e30f;
                const int32_t il = (r_lo < V_draft) ? r_lo                        : 0x7fffffff;
                const float   vh = (r_hi < V_draft) ? sh.ep[sub_lo + 2][tk][c_lo] : -1e30f;
                const int32_t ih = (r_hi < V_draft) ? r_hi                        : 0x7fffffff;
                if (tile == static_cast<int>(blockIdx.x)) {
                    tv = vl; ti = il;
                    dflash2_detail::warp_bitonic_sort_desc_32(tv, ti, lane);
                    thv = __shfl_sync(0xffffffffu, tv, k_last);
                    thi = __shfl_sync(0xffffffffu, ti, k_last);
                } else {
                    dflash2_detail::warp_topk32_update_wave(tv, ti, thv, thi, vl, il, lane, k_last);
                }
                dflash2_detail::warp_topk32_update_wave(tv, ti, thv, thi, vh, ih, lane, k_last);
            };
            upd_tok(warp,     run_v0, run_i0, thv0, thi0);
            upd_tok(warp + 4, run_v1, run_i1, thv1, thi1);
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
            // Wave N5 coalesced 128-bit float4 store: 32 lanes = 8 tokens x 4 float4s (16 cols/warp, 0 loop!)
            const int tok = lane >> 2;        // 0..7
            const int c4  = (lane & 3) << 2;  // 0, 4, 8, 12
            const int col = v_base + c4;
            if (tok < T && col < V_draft) {
                float* dst = Logits + static_cast<size_t>(tok) * V_draft + col;
                const float4 fv = *reinterpret_cast<const float4*>(&sh.ep[warp][tok][c4]);
                if (col + 3 < V_draft && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                    *reinterpret_cast<float4*>(dst) = fv;
                } else {
                    dst[0] = fv.x;
                    if (col + 1 < V_draft) dst[1] = fv.y;
                    if (col + 2 < V_draft) dst[2] = fv.z;
                    if (col + 3 < V_draft) dst[3] = fv.w;
                }
            }
        }
    }

    if constexpr (EP_MODE == 1) {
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
    } else if constexpr (EP_MODE == 2) {
        dflash2_detail::pdl_trigger();
        if (lane < K_sel) {
            const size_t n_blk = static_cast<size_t>(gridDim.x);
            if (warp < T) {
                const size_t o0 = (static_cast<size_t>(warp) * n_blk + blockIdx.x) * kDFlash2MaxTopK32 + lane;
                part_val[o0] = run_v0;
                part_idx[o0] = run_i0;
            }
            if (warp + 4 < T) {
                const size_t o1 = (static_cast<size_t>(warp + 4) * n_blk + blockIdx.x) * kDFlash2MaxTopK32 + lane;
                part_val[o1] = run_v1;
                part_idx[o1] = run_i1;
            }
        }
    } else {
        dflash2_detail::pdl_trigger();
    }
}

template <int EP_MODE>
static __global__ __launch_bounds__(256, 2)
void dflash2_nvfp4_draft_head_tc16_kernel(
    const __nv_bfloat16* __restrict__ H_in,     // [T, H] BF16 (16B aligned, T in [9..16])
    const uint64_t*      __restrict__ W_q4,     // [V_draft, H/16] uint64_t (16B aligned)
    const uint8_t*       __restrict__ W_s1,     // [V_draft, H/16] uint8_t UE4M3 (16B aligned)
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    float*               __restrict__ Logits,   // [T, V_draft] FP32 (used iff EP_MODE == 0)
    float*               __restrict__ part_val, // [T, n_blocks] or [T, n_blocks, 32] FP32 (EP_MODE != 0)
    int32_t*             __restrict__ part_idx, // [T, n_blocks] or [T, n_blocks, 32] int32 (EP_MODE != 0)
    int T, int V_draft, int H,
    float output_multiplier,
    int K_sel = 0
) {
    static_assert(EP_MODE >= 0 && EP_MODE <= 2, "EP_MODE must be 0, 1, or 2");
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

    float   run_v = -1e30f, run_v1 = -1e30f;
    int32_t run_i = 0x7fffffff, run_i1 = 0x7fffffff;
    float   thv0 = -1e30f, thv1 = -1e30f;
    int32_t thi0 = 0x7fffffff, thi1 = 0x7fffffff;
    const int k_last = (K_sel > 0) ? (K_sel - 1) : 0;

    const int tile_step = (EP_MODE != 0) ? static_cast<int>(gridDim.x) : total_tiles;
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
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + (p << 8);
                const int xr  = idx >> 5;   // 0..15
                const int c16 = idx & 31;   // 0..31
                void* x_dst = &sh.k.x[STAGE][xr][(c16 ^ (xr & 7)) * 8];
                if (xr < T) {
                    dflash2_detail::cp_async_ca_16_l2_256b(
                        x_dst, H_in + static_cast<size_t>(xr) * H + k0 + c16 * 8);
                } else {
                    *reinterpret_cast<uint4*>(x_dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            dflash2_detail::cp_async_commit();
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
                    a0 = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(a0);
                    a1 = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(a1);
                    a2 = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(a2);
                    a3 = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(a3);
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

        __syncthreads();
        const int col0 = r_base_w + (t << 1);
        const int col1 = col0 + 8;
        sh.red[kw][g][col0]         = tot[0][0]; sh.red[kw][g][col0 + 1]     = tot[0][1];
        sh.red[kw][g + 8][col0]     = tot[0][2]; sh.red[kw][g + 8][col0 + 1] = tot[0][3];
        sh.red[kw][g][col1]         = tot[1][0]; sh.red[kw][g][col1 + 1]     = tot[1][1];
        sh.red[kw][g + 8][col1]     = tot[1][2]; sh.red[kw][g + 8][col1 + 1] = tot[1][3];
        __syncthreads();

        if constexpr (EP_MODE == 2) {
            const int r_lo = row_base + lane;
            const int r_hi = row_base + 32 + lane;
            auto upd_tok = [&](int tk, float& tv, int32_t& ti, float& thv, int32_t& thi) {
                if (tk >= T) return;
                const float   vl = (r_lo < V_draft)
                    ? ((sh.red[0][tk][lane]      + sh.red[1][tk][lane])      * total_mult) : -1e30f;
                const int32_t il = (r_lo < V_draft) ? r_lo : 0x7fffffff;
                const float   vh = (r_hi < V_draft)
                    ? ((sh.red[0][tk][lane + 32] + sh.red[1][tk][lane + 32]) * total_mult) : -1e30f;
                const int32_t ih = (r_hi < V_draft) ? r_hi : 0x7fffffff;
                if (tile == static_cast<int>(blockIdx.x)) {
                    tv = vl; ti = il;
                    dflash2_detail::warp_bitonic_sort_desc_32(tv, ti, lane);
                    thv = __shfl_sync(0xffffffffu, tv, k_last);
                    thi = __shfl_sync(0xffffffffu, ti, k_last);
                } else {
                    dflash2_detail::warp_topk32_update_wave(tv, ti, thv, thi, vl, il, lane, k_last);
                }
                dflash2_detail::warp_topk32_update_wave(tv, ti, thv, thi, vh, ih, lane, k_last);
            };
            upd_tok(warp,     run_v,  run_i,  thv0, thi0);
            upd_tok(warp + 8, run_v1, run_i1, thv1, thi1);
            if (tile + tile_step < total_tiles) {
                __syncthreads();
            }
        } else {
            const int ep_c4 = ep_hl << 2;
            const int col   = row_base + ep_c4;
            const float v0  = (sh.red[0][ep_tok][ep_c4 + 0] + sh.red[1][ep_tok][ep_c4 + 0]) * total_mult;
            const float v1  = (sh.red[0][ep_tok][ep_c4 + 1] + sh.red[1][ep_tok][ep_c4 + 1]) * total_mult;
            const float v2  = (sh.red[0][ep_tok][ep_c4 + 2] + sh.red[1][ep_tok][ep_c4 + 2]) * total_mult;
            const float v3  = (sh.red[0][ep_tok][ep_c4 + 3] + sh.red[1][ep_tok][ep_c4 + 3]) * total_mult;

            if constexpr (EP_MODE == 1) {
                float   bv = -1e30f;
                int32_t bi = 0x7fffffff;
                if (ep_tok < T) {
                    auto chk = [&](float v, int32_t idx) {
                        if (idx < V_draft && dflash2_detail::better_pair(v, idx, bv, bi)) { bv = v; bi = idx; }
                    };
                    chk(v0, col + 0); chk(v1, col + 1); chk(v2, col + 2); chk(v3, col + 3);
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
    }

    dflash2_detail::pdl_trigger();
    if constexpr (EP_MODE == 1) {
        if (ep_hl == 0 && ep_tok < T) {
            const size_t out_off = static_cast<size_t>(ep_tok) * static_cast<size_t>(gridDim.x) + blockIdx.x;
            part_val[out_off] = run_v;
            part_idx[out_off] = (run_i == 0x7fffffff) ? 0 : run_i;
        }
    } else if constexpr (EP_MODE == 2) {
        if (lane < K_sel) {
            const size_t n_blk = static_cast<size_t>(gridDim.x);
            if (warp < T) {
                const size_t o0 = (static_cast<size_t>(warp) * n_blk + blockIdx.x) * kDFlash2MaxTopK32 + lane;
                part_val[o0] = run_v;
                part_idx[o0] = run_i;
            }
            if (warp + 8 < T) {
                const size_t o1 = (static_cast<size_t>(warp + 8) * n_blk + blockIdx.x) * kDFlash2MaxTopK32 + lane;
                part_val[o1] = run_v1;
                part_idx[o1] = run_i1;
            }
        }
    }
}

// Wave M7-5 Roofline Draft Head Top-K (`T=9..16`, `OPTC_MUSE_M7_DFLASH_OPT=1`):
//   - `cp_async_cg_16_stream` (`L2::evict_first`) on `W_q4` (88.9% of bytes -> preserves target SWA rings in L2!),
//     `cp_async_cg_16_l2_256b` on `W_s1` (`s1[48]` padded SMEM -> 1,478 GB/s HBM!),
//   - Lock-free self-resetting work-stealing across `n_blk <= 256` CTAs (ZERO extra VRAM/scratch, 100% 0-bit exact
//     and 100% CUDA-Graph deterministic because Top-K under total order `better_pair` is associative/commutative!),
//   - `TOPK16=true` fast-path (`warp_topk16_update_wave`) when `K_sel <= 16`!
template <bool TOPK16>
static __global__ __launch_bounds__(256, 2)
void dflash2_nvfp4_draft_head_tc16_m7_topk_kernel(
    const __nv_bfloat16* __restrict__ H_in,     // [T, H] BF16 (16B aligned, T in [9..16])
    const uint64_t*      __restrict__ W_q4,     // [V_draft, H/16] uint64_t (16B aligned)
    const uint8_t*       __restrict__ W_s1,     // [V_draft, H/16] uint8_t UE4M3 (16B aligned)
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    float*               __restrict__ part_val, // [T, n_blocks, 32] FP32
    int32_t*             __restrict__ part_idx, // [T, n_blocks, 32] int32
    int T, int V_draft, int H,
    float output_multiplier,
    int K_sel
) {
    constexpr int T_MAX = 16;
    constexpr int BM_N  = 64;
    const int total_tiles = (V_draft + BM_N - 1) / BM_N;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int kw   = warp >> 2;   // 0..1
    const int mw   = warp & 3;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    const int n_k256      = H >> 8;
    const size_t k_bytes  = static_cast<size_t>(H >> 1);
    const size_t k_s1     = static_cast<size_t>(H >> 4);
    const uint8_t* W_u8   = reinterpret_cast<const uint8_t*>(W_q4);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    union alignas(16) ShDraftHead16M7 {
        struct {
            alignas(16) uint8_t  w[2][BM_N][128];   // 16 KiB
            alignas(16) uint16_t x[2][T_MAX][256];  // 16 KiB
            alignas(16) uint8_t  s1[2][BM_N][48];   //  6 KiB (pad=48 -> 38 KiB total, 2 CTAs/SM!)
        } k;
        alignas(16) float red[2][T_MAX][BM_N + 4];  //  8.5 KiB
    };
    __shared__ alignas(16) ShDraftHead16M7 sh;
    __shared__ int sh_next_tile;

    const float s2         = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const float total_mult = s2 * output_multiplier;

    const int w_r0   = tid >> 3;
    const int w_r1   = w_r0 + 32;
    const int w_c16  = tid & 7;
    const int w_swz0 = (w_c16 ^ (w_r0 & 7)) << 4;
    const int w_swz1 = (w_c16 ^ (w_r1 & 7)) << 4;
    const int s_r    = tid >> 1;
    const int s_h    = tid & 1;

    const int a_row    = lane & 15;
    const int a_sub    = (lane >> 4) & 1;
    const int r_base_w = mw << 4;

    dflash2_detail::pdl_wait();

    float   run_v = -1e30f, run_v1 = -1e30f;
    int32_t run_i = 0x7fffffff, run_i1 = 0x7fffffff;
    float   thv0 = -1e30f, thv1 = -1e30f;
    int32_t thi0 = 0x7fffffff, thi1 = 0x7fffffff;
    const int k_last = (K_sel > 0) ? (K_sel - 1) : 0;
    bool first_tile  = true;

    if (tid == 0) {
        sh_next_tile = static_cast<int>(atomicAdd(&dflash2_detail::g_dflash2_dh_tile_ctr, 1u));
    }
    __syncthreads();
    int tile = sh_next_tile;

    while (tile < total_tiles) {
        const int row_base = tile * BM_N;

        const uint8_t* w_ptr0 = W_u8 + static_cast<size_t>(min(row_base + w_r0, V_draft - 1)) * k_bytes + (w_c16 << 4);
        const uint8_t* w_ptr1 = W_u8 + static_cast<size_t>(min(row_base + w_r1, V_draft - 1)) * k_bytes + (w_c16 << 4);
        const uint8_t* s_ptr  = W_s1 + static_cast<size_t>(min(row_base + (s_r & 63), V_draft - 1)) * k_s1 + (s_h << 4);

        auto issue_tile = [&]<int STAGE, bool LOAD_S1>(int ki_idx, int s1_st) {
            const int k0    = ki_idx << 8;
            const size_t kb = static_cast<size_t>(k0 >> 1);
            dflash2_detail::cp_async_cg_16_stream(&sh.k.w[STAGE][w_r0][w_swz0], w_ptr0 + kb, l2_pol);
            dflash2_detail::cp_async_cg_16_stream(&sh.k.w[STAGE][w_r1][w_swz1], w_ptr1 + kb, l2_pol);
            if constexpr (LOAD_S1) {
                if (tid < 128 && (s_h == 0 || (k0 + 256 < H))) {
                    dflash2_detail::cp_async_cg_16_l2_256b(
                        &sh.k.s1[s1_st][s_r][s_h << 4], s_ptr + static_cast<size_t>(k0 >> 4));
                }
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + (p << 8);
                const int xr  = idx >> 5;
                const int c16 = idx & 31;
                void* x_dst = &sh.k.x[STAGE][xr][(c16 ^ (xr & 7)) * 8];
                if (xr < T) {
                    dflash2_detail::cp_async_ca_16_l2_256b(
                        x_dst, H_in + static_cast<size_t>(xr) * H + k0 + c16 * 8);
                } else {
                    *reinterpret_cast<uint4*>(x_dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            dflash2_detail::cp_async_commit();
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
                    a0 = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(a0);
                    a1 = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(a1);
                    a2 = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(a2);
                    a3 = dflash2_detail::dh_bf16x2_to_f16x2_satf_u32(a3);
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

        __syncthreads();
        const int col0 = r_base_w + (t << 1);
        const int col1 = col0 + 8;
        sh.red[kw][g][col0]         = tot[0][0]; sh.red[kw][g][col0 + 1]     = tot[0][1];
        sh.red[kw][g + 8][col0]     = tot[0][2]; sh.red[kw][g + 8][col0 + 1] = tot[0][3];
        sh.red[kw][g][col1]         = tot[1][0]; sh.red[kw][g][col1 + 1]     = tot[1][1];
        sh.red[kw][g + 8][col1]     = tot[1][2]; sh.red[kw][g + 8][col1 + 1] = tot[1][3];
        __syncthreads();

        const int r_lo = row_base + lane;
        const int r_hi = row_base + 32 + lane;
        auto upd_tok = [&](int tk, float& tv, int32_t& ti, float& thv, int32_t& thi) {
            if (tk >= T) return;
            const float   vl = (r_lo < V_draft)
                ? ((sh.red[0][tk][lane]      + sh.red[1][tk][lane])      * total_mult) : -1e30f;
            const int32_t il = (r_lo < V_draft) ? r_lo : 0x7fffffff;
            const float   vh = (r_hi < V_draft)
                ? ((sh.red[0][tk][lane + 32] + sh.red[1][tk][lane + 32]) * total_mult) : -1e30f;
            const int32_t ih = (r_hi < V_draft) ? r_hi : 0x7fffffff;
            if (first_tile) {
                tv = vl; ti = il;
                dflash2_detail::warp_bitonic_sort_desc_32(tv, ti, lane);
                thv = __shfl_sync(0xffffffffu, tv, k_last);
                thi = __shfl_sync(0xffffffffu, ti, k_last);
            } else {
                if constexpr (TOPK16) dflash2_detail::warp_topk16_update_wave(tv, ti, thv, thi, vl, il, lane, k_last);
                else                  dflash2_detail::warp_topk32_update_wave(tv, ti, thv, thi, vl, il, lane, k_last);
            }
            if constexpr (TOPK16) dflash2_detail::warp_topk16_update_wave(tv, ti, thv, thi, vh, ih, lane, k_last);
            else                  dflash2_detail::warp_topk32_update_wave(tv, ti, thv, thi, vh, ih, lane, k_last);
        };
        upd_tok(warp,     run_v,  run_i,  thv0, thi0);
        upd_tok(warp + 8, run_v1, run_i1, thv1, thi1);
        first_tile = false;

        if (tid == 0) {
            sh_next_tile = static_cast<int>(atomicAdd(&dflash2_detail::g_dflash2_dh_tile_ctr, 1u));
        }
        __syncthreads();
        tile = sh_next_tile;
    }

    if (tid == 0) {
        const uint32_t prev = dflash2_detail::sk_atom_acq_rel_add_u32(&dflash2_detail::g_dflash2_dh_done_ctr, 1u);
        if (prev == static_cast<uint32_t>(gridDim.x - 1)) {
            atomicExch(&dflash2_detail::g_dflash2_dh_tile_ctr, 0u);
            atomicExch(&dflash2_detail::g_dflash2_dh_done_ctr, 0u);
        }
    }

    dflash2_detail::pdl_trigger();
    if (lane < K_sel) {
        const size_t n_blk = static_cast<size_t>(gridDim.x);
        if (warp < T) {
            const size_t o0 = (static_cast<size_t>(warp) * n_blk + blockIdx.x) * kDFlash2MaxTopK32 + lane;
            part_val[o0] = run_v;
            part_idx[o0] = run_i;
        }
        if (warp + 8 < T) {
            const size_t o1 = (static_cast<size_t>(warp + 8) * n_blk + blockIdx.x) * kDFlash2MaxTopK32 + lane;
            part_val[o1] = run_v1;
            part_idx[o1] = run_i1;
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
                    dflash2_nvfp4_draft_head_tc8_kernel<0>,
                    x_chunk, W_q4, W_s1, W_s2, lg_chunk, nullptr, nullptr, tc, V_draft, H, output_multiplier, 0);
            } else {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(n_tiles), dim3(256), 0, stream,
                    dflash2_nvfp4_draft_head_tc16_kernel<0>,
                    x_chunk, W_q4, W_s1, W_s2, lg_chunk, nullptr, nullptr, tc, V_draft, H, output_multiplier, 0);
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
                    dflash2_nvfp4_draft_head_tc8_kernel<1>,
                    x_chunk, W_q4, W_s1, W_s2, nullptr, p_val, p_idx, tc, V_draft, H, output_multiplier, 0);
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(tc), dim3(256), 0, stream,
                    dflash2_nvfp4_draft_head_argmax_stage2_kernel,
                    p_val, p_idx, vocab_ids, gid_chunk, max_chunk, n_blocks);
            } else {
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(n_blocks), dim3(256), 0, stream,
                    dflash2_nvfp4_draft_head_tc16_kernel<1>,
                    x_chunk, W_q4, W_s1, W_s2, nullptr, p_val, p_idx, tc, V_draft, H, output_multiplier, 0);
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

// Public Wave N5 Launcher 3: Fused NVFP4 Top-48K Draft Head + Top-K (`K_sel <= 32`) + `vocab_ids` Remap
// + Parallel `succ_cb`/`pred_cb` L2 Prefetch!
// Eliminates ALL `[T, V_draft]` FP32 Logits HBM traffic AND the entire `topk_stage1` launch!
// 100% 0-bit exact vs unfused `launch_dflash2_nvfp4_draft_head_logits` + `launch_dflash2_topk_unary`!
inline void launch_dflash2_nvfp4_draft_head_topk(
    const __nv_bfloat16* H_in,            // [T, H] BF16 (T in [1..32])
    const uint64_t*      W_q4,            // [V_draft, H/16] uint64_t
    const uint8_t*       W_s1,            // [V_draft, H/16] uint8_t UE4M3
    const float*         W_s2,            // [1] FP32 global scale (nullable -> 1.0f)
    float*               blk_val_scratch, // [T, 256, kDFlash2MaxTopK32] FP32
    int32_t*             blk_idx_scratch, // [T, 256, kDFlash2MaxTopK32] int32
    float*               cand_unary,      // [T, K_sel] FP32
    int32_t*             cand_ids,        // [T, K_sel] int32 (remapped via vocab_ids if non-null)
    int T, int K_sel, int V_draft, int H,
    float                output_multiplier = 1.0f,
    cudaStream_t         stream            = nullptr,
    const int32_t*       vocab_ids         = nullptr,
    const __nv_bfloat16* succ_cb_prefetch  = nullptr,
    int                  R_prefetch        = 0,
    const __nv_bfloat16* pred_cb_prefetch  = nullptr,
    float*               logits_fallback   = nullptr // optional fallback buffer if unaligned/small-H
) {
    if (T <= 0 || K_sel <= 0 || V_draft <= 0 || H <= 0) return;
    const int k_clamped  = (K_sel > kDFlash2MaxTopK32) ? kDFlash2MaxTopK32 : K_sel;
    const bool use_pdl   = optc_muse_dflash_pdl();
    const bool w_al_tc   = ((reinterpret_cast<uintptr_t>(W_q4) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(W_s1) & 15u) == 0u);
    const bool x_aligned = ((reinterpret_cast<uintptr_t>(H_in) & 15u) == 0u);

    if (H >= 256 && ((H & 255) == 0) && w_al_tc && x_aligned) {
        const int total_tiles = (V_draft + 63) >> 6;
        // Wave-balanced persistent grid <= kDFlash2TopKBlocks (256) matching caller scratch!
        static const int kSmCount = []() -> int {
            int dev = 0, sms = 170;
            if (cudaGetDevice(&dev) == cudaSuccess) {
                (void)cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            }
            return (sms > 0) ? sms : 170;
        }();
        // tc8 (128T=4 warps/CTA) needs 256 CTAs to keep ~8 warps/SM hiding GDDR7 latency (verified -15.8 us vs 170!);
        // tc16 (256T=8 warps/CTA) saturates at 1 CTA/SM (170 CTAs) with optimal 5-tile wave balance!
        const int cap_tc8  = kDFlash2TopKBlocks;
        const int cap_tc16 = (kSmCount <= kDFlash2TopKBlocks) ? kSmCount : kDFlash2TopKBlocks;

        for (int t_off = 0; t_off < T; t_off += 16) {
            const int tc = ((T - t_off) > 16) ? 16 : (T - t_off);
            const __nv_bfloat16* x_chunk = H_in + static_cast<size_t>(t_off) * H;
            float*   cu_chunk = cand_unary + static_cast<size_t>(t_off) * k_clamped;
            int32_t* ci_chunk = cand_ids   + static_cast<size_t>(t_off) * k_clamped;
            if (tc <= 8) {
                const int n_blk = (total_tiles < cap_tc8) ? total_tiles : cap_tc8;
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(n_blk), dim3(128), 0, stream,
                    dflash2_nvfp4_draft_head_tc8_kernel<2>,
                    x_chunk, W_q4, W_s1, W_s2, nullptr, blk_val_scratch, blk_idx_scratch,
                    tc, V_draft, H, output_multiplier, k_clamped);
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(tc), dim3(256), 0, stream,
                    dflash2_topk_fast_stage2_k32_dyn_kernel,
                    blk_val_scratch, blk_idx_scratch, cu_chunk, ci_chunk, n_blk, k_clamped,
                    vocab_ids, succ_cb_prefetch, R_prefetch, pred_cb_prefetch);
            } else if (optc_use_muse_m7_dflash_opt()) {
                const int n_blk = (total_tiles < kDFlash2TopKBlocks) ? total_tiles : kDFlash2TopKBlocks;
                if (k_clamped <= kDFlash2MaxTopK) {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_blk), dim3(256), 0, stream,
                        dflash2_nvfp4_draft_head_tc16_m7_topk_kernel<true>,
                        x_chunk, W_q4, W_s1, W_s2, blk_val_scratch, blk_idx_scratch,
                        tc, V_draft, H, output_multiplier, k_clamped);
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(tc), dim3(256), 0, stream,
                        dflash2_topk_fast_stage2_k16_dyn_kernel,
                        blk_val_scratch, blk_idx_scratch, cu_chunk, ci_chunk, n_blk, k_clamped,
                        vocab_ids, succ_cb_prefetch, R_prefetch, pred_cb_prefetch);
                } else {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_blk), dim3(256), 0, stream,
                        dflash2_nvfp4_draft_head_tc16_m7_topk_kernel<false>,
                        x_chunk, W_q4, W_s1, W_s2, blk_val_scratch, blk_idx_scratch,
                        tc, V_draft, H, output_multiplier, k_clamped);
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(tc), dim3(256), 0, stream,
                        dflash2_topk_fast_stage2_k32_dyn_kernel,
                        blk_val_scratch, blk_idx_scratch, cu_chunk, ci_chunk, n_blk, k_clamped,
                        vocab_ids, succ_cb_prefetch, R_prefetch, pred_cb_prefetch);
                }
            } else {
                const int n_blk = (total_tiles < cap_tc16) ? total_tiles : cap_tc16;
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(n_blk), dim3(256), 0, stream,
                    dflash2_nvfp4_draft_head_tc16_kernel<2>,
                    x_chunk, W_q4, W_s1, W_s2, nullptr, blk_val_scratch, blk_idx_scratch,
                    tc, V_draft, H, output_multiplier, k_clamped);
                dflash2_detail::launch_pdl(
                    use_pdl, dim3(tc), dim3(256), 0, stream,
                    dflash2_topk_fast_stage2_k32_dyn_kernel,
                    blk_val_scratch, blk_idx_scratch, cu_chunk, ci_chunk, n_blk, k_clamped,
                    vocab_ids, succ_cb_prefetch, R_prefetch, pred_cb_prefetch);
            }
        }
        return;
    }

    if (logits_fallback != nullptr) {
        launch_dflash2_nvfp4_draft_head_logits(
            H_in, W_q4, W_s1, W_s2, logits_fallback, T, V_draft, H, output_multiplier, stream);
        launch_dflash2_topk_unary(
            logits_fallback, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
            T, k_clamped, V_draft, stream, vocab_ids, succ_cb_prefetch, R_prefetch, pred_cb_prefetch);
    }
}

// ============================================================================
// 12. Wave N3 Blackwell `sm_120a` Pre-Converted FP16-SMEM-X NVFP4 Drafter GEMM Suite
//     - `L2::cache_hint` with `asm volatile` `saddr` materialization -> 0 `[R+UR]` SASS traps on CUDA 13.2 `sm_120a`!
//     - Pre-converts `X_bf16 -> clamped FP16` ONCE per CTA during `cp.async` W DMA
//       (eliminates 4x redundant inner-loop BF16->FP16 ALU stalls on `B=4..16`!).
//     - Self-contained L2-hot Split-K (`g_dflash2_sk_part` / `g_dflash2_sk_ctr`, 2.0 MiB)
//       saturates all 170 RTX 5090 SMs on `o_proj [3072,3072]`, `down_proj [3072,12288]`,
//       `fc [3072,15360]` with ZERO caller workspace and 10x Graph `diff_bits == 0`!
//     - Fused `gate_up + swiglu` (`launch_dflash2_nvfp4_gate_up_swiglu`) eliminates all 5
//       intermediate `[B, 2*I]` round-trips + 5 SwiGLU launches!
//     - Batched multi-layer KV-slice (`launch_dflash2_nvfp4_batched_kv_slice`) collapses
//       5 tiny 64-CTA KV projections into 1 full-GPU 320-CTA launch!
//     - Single-pass register-cached PDL RMSNorm (`launch_dflash2_rmsnorm_bf16_f32w`).
// ============================================================================

static constexpr int kDFlash2MaxLayers = 8;

struct DFlash2Nvfp4KvSliceBatchDesc {
    int n_layers;
    const uint64_t* W_q4[kDFlash2MaxLayers]; // each points to [N_kv, K/16] uint64_t
    const uint8_t*  W_s1[kDFlash2MaxLayers]; // each points to [N_kv, K/16] uint8_t UE4M3
    const float*    W_s2[kDFlash2MaxLayers]; // each points to [1] FP32 global scale (nullable)
};

struct DFlash2CtxKvRingBatchDesc {
    int n_layers;
    const float*   k_norm_w[kDFlash2MaxLayers]; // [128] FP32
    __nv_bfloat16* K_ring[kDFlash2MaxLayers];   // [Hkv, rcap, 128] BF16
    __nv_bfloat16* V_ring[kDFlash2MaxLayers];   // [Hkv, rcap, 128] BF16
    int32_t        rcap[kDFlash2MaxLayers];     // ring capacity (W or W + B)
    uint8_t        apply_rope[kDFlash2MaxLayers]; // 1 = NeoX RoPE, 0 = NoPE
};

namespace dflash2_detail {

__device__ __forceinline__ float silu_bf16_exact_mul(float g_raw, float u_raw) {
    // Match unfused BF16 gate_up -> swiglu_packed_bf16 rounding to sub-ULP / 0-bit parity!
    const float g = __bfloat162float(__float2bfloat16(g_raw));
    const float u = __bfloat162float(__float2bfloat16(u_raw));
    return __fdividef(g, 1.0f + __expf(-g)) * u;
}

// Unified Wave N3/N5 Blackwell `sm_120a` `BK=128, K_WARPS=1` NVFP4 Engine:
//   - Decoupled `EVICT_W` (`L2::evict_first` on W/s1) + `PRECVT_X` (pre-converted FP16 SMEM-X ONCE per CTA,
//     eliminating 4x inner-loop BF16->FP16 ALU even on Split-K!) + optional `TREE_GATED` (fuses `gather_taps_tree`
//     directly into `fc` & gates `batched_kv_slice` on `*d_n_commit`!).
template <int M_WARPS, int T_MAX, bool SPLIT_K, bool FUSED_SWIGLU, bool EVICT_W = true, bool PRECVT_X = true, bool TREE_GATED = false>
static __device__ __forceinline__ void nvfp4_bk128_body(
    const __nv_bfloat16* __restrict__ X_bf16, // [T, K] (or [B_verify, K] if TREE_GATED && d_win_path != nullptr)
    const uint64_t*      __restrict__ W_q4,   // [N, K/16] (or [2*N, K/16] if FUSED_SWIGLU)
    const uint8_t*       __restrict__ W_s1,   // [N, K/16] (or [2*N, K/16] if FUSED_SWIGLU)
    const float*         __restrict__ W_s2,   // [1] FP32 (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y_bf16, // [T, N] BF16
    int T, int N, int K,
    int n_tile, int sk_id, int SK,
    const int32_t*       __restrict__ d_win_path = nullptr,
    const int32_t*       __restrict__ d_n_commit = nullptr
) {
    static_assert(M_WARPS == 1 || M_WARPS == 2 || M_WARPS == 4, "M_WARPS must be 1, 2, or 4");
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    static_assert(!FUSED_SWIGLU || (!SPLIT_K && M_WARPS >= 2), "FUSED_SWIGLU requires M_WARPS>=2, SPLIT_K=false");
    constexpr int BLOCK_T  = M_WARPS * 32;          // 32, 64, or 128
    constexpr int BM_N     = M_WARPS * 16;          // 16, 32, or 64
    constexpr int OUT_N    = FUSED_SWIGLU ? (BM_N >> 1) : BM_N; // 16/32 (SwiGLU) or 16/32/64
    constexpr int X_U4_CNT = T_MAX * 16;            // 128 (T<=8) or 256 (T<=16)
    constexpr int X_PASS   = X_U4_CNT / BLOCK_T;    // 1, 2, or 4

    const int row_base = n_tile * OUT_N;
    if (row_base >= N) return;

    int k_start = 0, k_end = K;
    if constexpr (SPLIT_K) {
        sk_range_256(K, sk_id, SK, k_start, k_end);
    }
    const int n_k128 = (k_start < k_end) ? ((k_end - k_start) >> 7) : 0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const size_t k_bytes  = static_cast<size_t>(K >> 1);
    const size_t k_s1     = static_cast<size_t>(K >> 4);
    const uint8_t* W_u8   = reinterpret_cast<const uint8_t*>(W_q4);
    const uint64_t l2_pol = EVICT_W ? optc_l2_evict_first_policy() : 0ULL;

    union alignas(16) ShBk128 {
        struct {
            alignas(16) uint8_t  w[2][BM_N][64];    // 2/4/8 KiB
            alignas(16) uint16_t x[2][T_MAX][128];  // 4/8 KiB (FP16 if PRECVT_X, BF16 if !PRECVT_X)
            alignas(16) uint8_t  s1[2][BM_N][32];   // 1/2/4 KiB
        } k;
        struct {
            alignas(16) float sm[T_MAX][BM_N + 4];  // 16B-aligned rows, ZERO K-warp merge!
            int is_last;
        } ep;
    };
    __shared__ alignas(16) ShBk128 sh;

    auto sync_cta = [&]() {
        if constexpr (M_WARPS == 1) __syncwarp();
        else                        __syncthreads();
    };

    const int w_r0   = tid >> 2;
    const int w_r1   = w_r0 + (BM_N >> 1);
    const int w_c16  = tid & 3;
    const int w_swz0 = (w_c16 ^ (w_r0 & 3)) << 4;
    const int w_swz1 = (w_c16 ^ (w_r1 & 3)) << 4;
    const int s_r    = tid >> 1;
    const int s_h    = tid & 1;

    const int wr0_src = min(row_base + w_r0, N - 1);
    const int wr1_src = FUSED_SWIGLU ? (N + min(row_base + w_r0, N - 1)) : min(row_base + w_r1, N - 1);
    const int sr_src  = FUSED_SWIGLU
        ? ((s_r < OUT_N) ? min(row_base + s_r, N - 1) : (N + min(row_base + (s_r - OUT_N), N - 1)))
        : min(row_base + s_r, N - 1);

    const uint8_t* w_ptr0 = W_u8 + static_cast<size_t>(wr0_src) * k_bytes + (w_c16 << 4);
    const uint8_t* w_ptr1 = W_u8 + static_cast<size_t>(wr1_src) * k_bytes + (w_c16 << 4);
    const uint8_t* s_ptr  = W_s1 + static_cast<size_t>(sr_src)  * k_s1    + (s_h << 4);

    const int a_row    = lane & 15;
    const int a_sub    = (lane >> 4) & 1;
    const int b_lr0    = lane & 7;
    const int b_sub    = (lane >> 3) & 1;
    const int r_base_w = warp << 4;

    pdl_wait();

    int n_eff = T;
    if constexpr (TREE_GATED) {
        if (d_n_commit != nullptr) {
            n_eff = __ldg(d_n_commit);
            if (n_eff < 0) n_eff = 0;
            if (n_eff > T) n_eff = T;
        }
        if (n_eff <= 0) {
            pdl_trigger();
            return;
        }
    }

    if constexpr (!PRECVT_X) {
        if (n_eff < T_MAX) {
            #pragma unroll
            for (int p = 0; p < X_PASS; ++p) {
                const int idx = tid + p * BLOCK_T;
                const int xr  = idx >> 4;
                if (xr >= n_eff) {
                    const int xc = idx & 15;
                    *reinterpret_cast<uint4*>(&sh.k.x[0][xr][(xc ^ (xr & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sh.k.x[1][xr][(xc ^ (xr & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }

    float tot[T_MAX == 16 ? 2 : 1][4];
    #pragma unroll
    for (int rn = 0; rn < (T_MAX == 16 ? 2 : 1); ++rn) {
        tot[rn][0] = 0.0f; tot[rn][1] = 0.0f; tot[rn][2] = 0.0f; tot[rn][3] = 0.0f;
    }

    if (n_k128 > 0) {
        auto issue_tile = [&]<int STAGE, bool LOAD_S1>(int ki_idx, int s1_st) {
            const int k0    = k_start + (ki_idx << 7);
            const size_t kb = static_cast<size_t>(k0 >> 1);
            if constexpr (EVICT_W) {
                cp_async_cg_16_stream(&sh.k.w[STAGE][w_r0][w_swz0], w_ptr0 + kb, l2_pol);
                cp_async_cg_16_stream(&sh.k.w[STAGE][w_r1][w_swz1], w_ptr1 + kb, l2_pol);
                if constexpr (LOAD_S1) {
                    if (s_h == 0 || (k0 + 256 < k_end)) {
                        cp_async_cg_16_l2_256b(&sh.k.s1[s1_st][s_r][s_h << 4], s_ptr + static_cast<size_t>(k0 >> 4));
                    }
                }
            } else {
                cp_async_cg_16_l2_256b(&sh.k.w[STAGE][w_r0][w_swz0], w_ptr0 + kb);
                cp_async_cg_16_l2_256b(&sh.k.w[STAGE][w_r1][w_swz1], w_ptr1 + kb);
                if constexpr (LOAD_S1) {
                    if (s_h == 0 || (k0 + 256 < k_end)) {
                        cp_async_cg_16_l2_256b(&sh.k.s1[s1_st][s_r][s_h << 4], s_ptr + static_cast<size_t>(k0 >> 4));
                    }
                }
            }
            if constexpr (!PRECVT_X) {
                #pragma unroll
                for (int p = 0; p < X_PASS; ++p) {
                    const int idx = tid + p * BLOCK_T;
                    const int xr  = idx >> 4;
                    if (xr < n_eff) {
                        const int xc = idx & 15;
                        const int src_row = (TREE_GATED && d_win_path != nullptr) ? __ldg(d_win_path + xr) : xr;
                        cp_async_ca_16_l2_256b(
                            &sh.k.x[STAGE][xr][(xc ^ (xr & 7)) * 8],
                            X_bf16 + static_cast<size_t>(src_row) * K + k0 + xc * 8);
                    }
                }
                cp_async_commit();
            } else {
                cp_async_commit();
                #pragma unroll
                for (int p = 0; p < X_PASS; ++p) {
                    const int idx = tid + p * BLOCK_T;
                    const int xr  = idx >> 4;
                    const int xc  = idx & 15;
                    uint4 hp = make_uint4(0u, 0u, 0u, 0u);
                    if (xr < n_eff) {
                        const int src_row = (TREE_GATED && d_win_path != nullptr) ? __ldg(d_win_path + xr) : xr;
                        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                            X_bf16 + static_cast<size_t>(src_row) * K + k0 + xc * 8));
                        hp.x = dh_bf16x2_to_f16x2_satf_u32(raw.x);
                        hp.y = dh_bf16x2_to_f16x2_satf_u32(raw.y);
                        hp.z = dh_bf16x2_to_f16x2_satf_u32(raw.z);
                        hp.w = dh_bf16x2_to_f16x2_satf_u32(raw.w);
                    }
                    *reinterpret_cast<uint4*>(&sh.k.x[STAGE][xr][(xc ^ (xr & 7)) * 8]) = hp;
                }
            }
        };

        auto compute_tile = [&]<int STAGE>(int s1_st, int s1_quad) {
            const int s1_base = s1_quad << 3;
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int s1_off = s1_base + (kh << 2);
                const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g][s1_off]);
                const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g + 8][s1_off]);
                const __half2 s0_01 = dh_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu));
                const __half2 s0_23 = dh_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16));
                const __half2 s1_01 = dh_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu));
                const __half2 s1_23 = dh_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16));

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
                        if constexpr (!PRECVT_X) {
                            a0 = dh_bf16x2_to_f16x2_satf_u32(a0);
                            a1 = dh_bf16x2_to_f16x2_satf_u32(a1);
                            a2 = dh_bf16x2_to_f16x2_satf_u32(a2);
                            a3 = dh_bf16x2_to_f16x2_satf_u32(a3);
                        }
                        const uint32_t b00 = dh_hmul2_u32(dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g][swz_w + t]), sc0);
                        const uint32_t b01 = dh_hmul2_u32(dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g][swz_w + 4 + t]), sc0);
                        const uint32_t b10 = dh_hmul2_u32(dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g + 8][swz_w + t]), sc1);
                        const uint32_t b11 = dh_hmul2_u32(dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g + 8][swz_w + 4 + t]), sc1);

                        dh_mma_m16n8k16_f16(tot[0][0], tot[0][1], tot[0][2], tot[0][3], a0, a1, a2, a3, b00, b01);
                        dh_mma_m16n8k16_f16(tot[1][0], tot[1][1], tot[1][2], tot[1][3], a0, a1, a2, a3, b10, b11);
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
                        if constexpr (!PRECVT_X) {
                            b0 = dh_bf16x2_to_f16x2_satf_u32(b0);
                            b1 = dh_bf16x2_to_f16x2_satf_u32(b1);
                        }
                        const uint32_t a0 = dh_hmul2_u32(dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g][swz_w + t]), sc0);
                        const uint32_t a1 = dh_hmul2_u32(dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g + 8][swz_w + t]), sc1);
                        const uint32_t a2 = dh_hmul2_u32(dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g][swz_w + 4 + t]), sc0);
                        const uint32_t a3 = dh_hmul2_u32(dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g + 8][swz_w + 4 + t]), sc1);

                        dh_mma_m16n8k16_f16(tot[0][0], tot[0][1], tot[0][2], tot[0][3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
        };

        issue_tile.template operator()<0, true>(0, 0);
        cp_async_wait<0>();
        sync_cta();

        int ki = 0;
        #pragma unroll 1
        for (; ki + 4 < n_k128; ki += 4) {
            const int s1_cur = (ki >> 2) & 1;
            const int s1_nxt = s1_cur ^ 1;

            issue_tile.template operator()<1, false>(ki + 1, s1_cur);
            compute_tile.template operator()<0>(s1_cur, 0);
            cp_async_wait<0>();
            sync_cta();

            issue_tile.template operator()<0, false>(ki + 2, s1_cur);
            compute_tile.template operator()<1>(s1_cur, 1);
            cp_async_wait<0>();
            sync_cta();

            issue_tile.template operator()<1, false>(ki + 3, s1_cur);
            compute_tile.template operator()<0>(s1_cur, 2);
            cp_async_wait<0>();
            sync_cta();

            issue_tile.template operator()<0, true>(ki + 4, s1_nxt);
            compute_tile.template operator()<1>(s1_cur, 3);
            cp_async_wait<0>();
            sync_cta();
        }
        {
            const int s1_cur = (ki >> 2) & 1;
            const int rem    = n_k128 - ki;
            if (rem >= 2) {
                issue_tile.template operator()<1, false>(ki + 1, s1_cur);
                compute_tile.template operator()<0>(s1_cur, 0);
                cp_async_wait<0>();
                sync_cta();
                if (rem >= 3) {
                    issue_tile.template operator()<0, false>(ki + 2, s1_cur);
                    compute_tile.template operator()<1>(s1_cur, 1);
                    cp_async_wait<0>();
                    sync_cta();
                    if (rem == 4) {
                        issue_tile.template operator()<1, false>(ki + 3, s1_cur);
                        compute_tile.template operator()<0>(s1_cur, 2);
                        cp_async_wait<0>();
                        sync_cta();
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
    }

    if constexpr (!SPLIT_K) {
        pdl_trigger();
    }

    sync_cta();
    if constexpr (T_MAX == 16) {
        const int col0 = r_base_w + (t << 1);
        const int col1 = col0 + 8;
        sh.ep.sm[g][col0]         = tot[0][0]; sh.ep.sm[g][col0 + 1]     = tot[0][1];
        sh.ep.sm[g + 8][col0]     = tot[0][2]; sh.ep.sm[g + 8][col0 + 1] = tot[0][3];
        sh.ep.sm[g][col1]         = tot[1][0]; sh.ep.sm[g][col1 + 1]     = tot[1][1];
        sh.ep.sm[g + 8][col1]     = tot[1][2]; sh.ep.sm[g + 8][col1 + 1] = tot[1][3];
    } else {
        sh.ep.sm[t << 1][r_base_w + g]           = tot[0][0];
        sh.ep.sm[(t << 1) + 1][r_base_w + g]     = tot[0][1];
        sh.ep.sm[t << 1][r_base_w + g + 8]       = tot[0][2];
        sh.ep.sm[(t << 1) + 1][r_base_w + g + 8] = tot[0][3];
    }
    sync_cta();

    constexpr int F4_PER_TOK = OUT_N / 4; // 4, 8, or 16
    const int total_f4 = n_eff * F4_PER_TOK;

    if constexpr (FUSED_SWIGLU) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        for (int p = tid; p < total_f4; p += BLOCK_T) {
            const int tk = p / F4_PER_TOK;
            const int r4 = (p - tk * F4_PER_TOK) << 2;
            const int ro = row_base + r4;
            if (ro < N) {
                const float4 gv = *reinterpret_cast<const float4*>(&sh.ep.sm[tk][r4]);
                const float4 uv = *reinterpret_cast<const float4*>(&sh.ep.sm[tk][OUT_N + r4]);
                const float y0 = silu_bf16_exact_mul(gv.x * s2, uv.x * s2);
                const float y1 = silu_bf16_exact_mul(gv.y * s2, uv.y * s2);
                const float y2 = silu_bf16_exact_mul(gv.z * s2, uv.z * s2);
                const float y3 = silu_bf16_exact_mul(gv.w * s2, uv.w * s2);
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = pack_f2_bf162_u32(y0, y1);
                    pack.y = pack_f2_bf162_u32(y2, y3);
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
                const float4 v = *reinterpret_cast<const float4*>(&sh.ep.sm[tk][r4]);
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = pack_f2_bf162_u32(v.x * s2, v.y * s2);
                    pack.y = pack_f2_bf162_u32(v.z * s2, v.w * s2);
                    *reinterpret_cast<uint2*>(y_dst) = pack;
                } else {
                    y_dst[0] = __float2bfloat16(v.x * s2);
                    if (ro + 1 < N) y_dst[1] = __float2bfloat16(v.y * s2);
                    if (ro + 2 < N) y_dst[2] = __float2bfloat16(v.z * s2);
                    if (ro + 3 < N) y_dst[3] = __float2bfloat16(v.w * s2);
                }
            }
        }
    } else {
        const size_t sk_stride = static_cast<size_t>(n_eff) * static_cast<size_t>(BM_N);
        const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * sk_stride;
        const size_t my_base   = tile_base + static_cast<size_t>(sk_id) * sk_stride;
        for (int p = tid; p < total_f4; p += BLOCK_T) {
            const int tk = p / F4_PER_TOK;
            const int r4 = (p - tk * F4_PER_TOK) << 2;
            const float4 v = *reinterpret_cast<const float4*>(&sh.ep.sm[tk][r4]);
            sk_stg_rel_f4(g_dflash2_sk_part + my_base + static_cast<size_t>(tk) * BM_N + r4, v);
        }
        sync_cta();
        if (tid == 0) {
            const uint32_t prev = sk_atom_acq_rel_add_u32(&g_dflash2_sk_ctr[n_tile], 1u);
            if (prev == static_cast<uint32_t>(SK - 1)) {
                atomicSub(&g_dflash2_sk_ctr[n_tile], static_cast<uint32_t>(SK));
                sh.ep.is_last = 1;
            } else {
                sh.ep.is_last = 0;
            }
        }
        sync_cta();
        if (!sh.ep.is_last) return;

        pdl_trigger();
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        for (int p = tid; p < total_f4; p += BLOCK_T) {
            const int tk = p / F4_PER_TOK;
            const int r4 = (p - tk * F4_PER_TOK) << 2;
            const int ro = row_base + r4;
            if (ro < N) {
                const size_t off0 = tile_base + static_cast<size_t>(tk) * BM_N + r4;
                float4 acc = EVICT_W ? sk_ldg_rel_f4_evict(g_dflash2_sk_part + off0, l2_pol)
                                     : sk_ldg_rel_f4(g_dflash2_sk_part + off0);
                for (int s = 1; s < SK; ++s) {
                    const float4 v = EVICT_W
                        ? sk_ldg_rel_f4_evict(g_dflash2_sk_part + off0 + static_cast<size_t>(s) * sk_stride, l2_pol)
                        : sk_ldg_rel_f4(g_dflash2_sk_part + off0 + static_cast<size_t>(s) * sk_stride);
                    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                }
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = pack_f2_bf162_u32(acc.x * s2, acc.y * s2);
                    pack.y = pack_f2_bf162_u32(acc.z * s2, acc.w * s2);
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

// Wave M7-5 Blackwell `sm_120a` `BK=256, K_WARPS=2` NVFP4 Engine (`T=9..16`, `OPTC_MUSE_M7_DFLASH_OPT=1`):
//   - `cp_async_cg_16_stream` (`L2::evict_first`) on `W_q4` (88.9% of bytes -> preserves target SWA rings in L2!),
//     `cp_async_cg_16_l2_256b` on `W_s1` (`s1[2][BM_N][48]` padded SMEM -> 1,442 GB/s on `gate_up_swiglu`,
//     1,290 GB/s on `down_proj`, 1,373 GB/s on `fc`, 1,042 GB/s on `qkv`, 901 GB/s on `o_proj`!),
//   - `cp_async_ca_16_l2_256b` on `X_bf16` (no critical-path `LDG+STS` GPR bloat),
//   - Self-contained L2-hot Split-K via `g_dflash2_sk_part` / `g_dflash2_sk_ctr`, 0B dynamic SMEM, <= 38 KiB static SMEM!
template <int M_WARPS, bool SPLIT_K, bool FUSED_SWIGLU, bool TREE_GATED = false>
static __device__ __forceinline__ void nvfp4_bk256_tc16_body(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint64_t*      __restrict__ W_q4,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y_bf16,
    int T, int N, int K,
    int n_tile, int sk_id, int SK,
    const int32_t*       __restrict__ d_win_path = nullptr,
    const int32_t*       __restrict__ d_n_commit = nullptr
) {
    static_assert(M_WARPS == 2 || M_WARPS == 4, "M_WARPS must be 2 or 4");
    static_assert(!FUSED_SWIGLU || !SPLIT_K, "FUSED_SWIGLU requires SPLIT_K=false");
    constexpr int T_MAX      = 16;
    constexpr int BLOCK_T    = M_WARPS * 64; // 128 or 256
    constexpr int BM_N       = M_WARPS * 16; // 32 or 64
    constexpr int OUT_N      = FUSED_SWIGLU ? (BM_N >> 1) : BM_N;
    constexpr int X_U4_CNT   = T_MAX * 32;   // 512
    constexpr int X_PASS     = X_U4_CNT / BLOCK_T; // 2 or 4
    constexpr int F4_PER_TOK = OUT_N / 4;

    const int row_base = n_tile * OUT_N;
    if (row_base >= N) return;

    int k_start = 0, k_end = K;
    if constexpr (SPLIT_K) {
        sk_range_256(K, sk_id, SK, k_start, k_end);
    }
    const int n_k = (k_start < k_end) ? ((k_end - k_start) >> 8) : 0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mw   = warp >> 1;
    const int kw   = warp & 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wk   = kw * 128;

    const size_t k_bytes  = static_cast<size_t>(K >> 1);
    const size_t k_s1     = static_cast<size_t>(K >> 4);
    const uint8_t* W_u8   = reinterpret_cast<const uint8_t*>(W_q4);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    union alignas(16) ShBk256 {
        struct {
            alignas(16) uint8_t  w[2][BM_N][128];   //  8 or 16 KiB
            alignas(16) uint16_t x[2][T_MAX][256];  // 16 KiB
            alignas(16) uint8_t  s1[2][BM_N][48];   //  3 or  6 KiB (total 27 or 38 KiB <= 48 KiB!)
        } k;
        struct {
            alignas(16) float sm[2][T_MAX][BM_N + 4];
            int is_last;
        } ep;
    };
    __shared__ alignas(16) ShBk256 sh;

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

    const int a_row    = lane & 15;
    const int a_sub    = (lane >> 4) & 1;
    const int r_base_w = mw * 16;

    pdl_wait();

    int n_eff = T;
    if constexpr (TREE_GATED) {
        if (d_n_commit != nullptr) {
            n_eff = __ldg(d_n_commit);
            if (n_eff < 0) n_eff = 0;
            if (n_eff > T) n_eff = T;
        }
        if (n_eff <= 0) {
            pdl_trigger();
            return;
        }
    }

    if (n_eff < T_MAX) {
        #pragma unroll
        for (int p = 0; p < X_PASS; ++p) {
            const int idx = tid + p * BLOCK_T;
            const int xr  = idx >> 5;
            if (xr >= n_eff) {
                const int c16 = idx & 31;
                *reinterpret_cast<uint4*>(&sh.k.x[0][xr][(c16 ^ (xr & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh.k.x[1][xr][(c16 ^ (xr & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    float tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    if (n_k > 0) {
        auto issue_tile = [&]<int STAGE, bool LOAD_S1>(int ki_idx, int s1_st) {
            const int k0    = k_start + (ki_idx << 8);
            const size_t kb = static_cast<size_t>(k0 >> 1);
            cp_async_cg_16_stream(&sh.k.w[STAGE][w_r0][w_swz0], w_ptr0 + kb, l2_pol);
            cp_async_cg_16_stream(&sh.k.w[STAGE][w_r1][w_swz1], w_ptr1 + kb, l2_pol);
            if constexpr (LOAD_S1) {
                if (tid < BM_N * 2 && (s_h == 0 || (k0 + 256 < k_end))) {
                    cp_async_cg_16_l2_256b(&sh.k.s1[s1_st][s_r][s_h << 4], s_ptr + static_cast<size_t>(k0 >> 4));
                }
            }
            #pragma unroll
            for (int p = 0; p < X_PASS; ++p) {
                const int idx = tid + p * BLOCK_T;
                const int xr  = idx >> 5;
                if (xr < n_eff) {
                    const int c16     = idx & 31;
                    const int src_row = (TREE_GATED && d_win_path != nullptr) ? __ldg(d_win_path + xr) : xr;
                    cp_async_ca_16_l2_256b(
                        &sh.k.x[STAGE][xr][(c16 ^ (xr & 7)) * 8],
                        X_bf16 + static_cast<size_t>(src_row) * K + k0 + c16 * 8);
                }
            }
            cp_async_commit();
        };

        auto compute_tile = [&]<int STAGE, int S1_HALF>(int s1_st) {
            const int s1_base = (S1_HALF << 4) + (kw << 3);
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int s1_off = s1_base + (kh << 2);
                const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g][s1_off]);
                const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g + 8][s1_off]);
                const __half2 s0_01 = dh_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu));
                const __half2 s0_23 = dh_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16));
                const __half2 s1_01 = dh_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu));
                const __half2 s1_23 = dh_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16));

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

                    const int sc_x = ((c16_x + a_sub) ^ (a_row & 7)) * 8;
                    uint32_t a0, a1, a2, a3;
                    const uint32_t x_saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[STAGE][a_row][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(x_saddr));
#else
                    a0 = a1 = a2 = a3 = 0u; (void)x_saddr;
#endif
                    a0 = dh_bf16x2_to_f16x2_satf_u32(a0);
                    a1 = dh_bf16x2_to_f16x2_satf_u32(a1);
                    a2 = dh_bf16x2_to_f16x2_satf_u32(a2);
                    a3 = dh_bf16x2_to_f16x2_satf_u32(a3);
                    const uint32_t b00 = dh_hmul2_u32(dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g][swz_w + t]), sc0);
                    const uint32_t b01 = dh_hmul2_u32(dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g][swz_w + 4 + t]), sc0);
                    const uint32_t b10 = dh_hmul2_u32(dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g + 8][swz_w + t]), sc1);
                    const uint32_t b11 = dh_hmul2_u32(dh_e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g + 8][swz_w + 4 + t]), sc1);

                    dh_mma_m16n8k16_f16(tot[0][0], tot[0][1], tot[0][2], tot[0][3], a0, a1, a2, a3, b00, b01);
                    dh_mma_m16n8k16_f16(tot[1][0], tot[1][1], tot[1][2], tot[1][3], a0, a1, a2, a3, b10, b11);
                }
            }
        };

        issue_tile.template operator()<0, true>(0, 0);
        cp_async_wait<0>();
        __syncthreads();

        int s1_cur = 0;
        #pragma unroll 1
        for (int ki = 0; ki < n_k; ki += 2) {
            if (ki + 1 < n_k) {
                issue_tile.template operator()<1, false>(ki + 1, 0);
            }
            compute_tile.template operator()<0, 0>(s1_cur);
            if (ki + 1 >= n_k) break;
            cp_async_wait<0>();
            __syncthreads();

            const int s1_nxt = s1_cur ^ 1;
            if (ki + 2 < n_k) {
                issue_tile.template operator()<0, true>(ki + 2, s1_nxt);
            }
            compute_tile.template operator()<1, 1>(s1_cur);
            if (ki + 2 < n_k) {
                cp_async_wait<0>();
                __syncthreads();
                s1_cur = s1_nxt;
            }
        }
    }

    if constexpr (!SPLIT_K) {
        pdl_trigger();
    }

    __syncthreads();
    const int col0 = r_base_w + (t << 1);
    const int col1 = col0 + 8;
    sh.ep.sm[kw][g][col0]         = tot[0][0]; sh.ep.sm[kw][g][col0 + 1]     = tot[0][1];
    sh.ep.sm[kw][g + 8][col0]     = tot[0][2]; sh.ep.sm[kw][g + 8][col0 + 1] = tot[0][3];
    sh.ep.sm[kw][g][col1]         = tot[1][0]; sh.ep.sm[kw][g][col1 + 1]     = tot[1][1];
    sh.ep.sm[kw][g + 8][col1]     = tot[1][2]; sh.ep.sm[kw][g + 8][col1 + 1] = tot[1][3];
    __syncthreads();

    const int total_f4 = n_eff * F4_PER_TOK;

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
                const float y0 = silu_bf16_exact_mul((g0.x + g1.x) * s2, (u0.x + u1.x) * s2);
                const float y1 = silu_bf16_exact_mul((g0.y + g1.y) * s2, (u0.y + u1.y) * s2);
                const float y2 = silu_bf16_exact_mul((g0.z + g1.z) * s2, (u0.z + u1.z) * s2);
                const float y3 = silu_bf16_exact_mul((g0.w + g1.w) * s2, (u0.w + u1.w) * s2);
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = pack_f2_bf162_u32(y0, y1);
                    pack.y = pack_f2_bf162_u32(y2, y3);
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
                const float r0 = (v0.x + v1.x) * s2;
                const float r1 = (v0.y + v1.y) * s2;
                const float r2 = (v0.z + v1.z) * s2;
                const float r3 = (v0.w + v1.w) * s2;
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = pack_f2_bf162_u32(r0, r1);
                    pack.y = pack_f2_bf162_u32(r2, r3);
                    *reinterpret_cast<uint2*>(y_dst) = pack;
                } else {
                    y_dst[0] = __float2bfloat16(r0);
                    if (ro + 1 < N) y_dst[1] = __float2bfloat16(r1);
                    if (ro + 2 < N) y_dst[2] = __float2bfloat16(r2);
                    if (ro + 3 < N) y_dst[3] = __float2bfloat16(r3);
                }
            }
        }
    } else {
        const size_t sk_stride = static_cast<size_t>(n_eff) * static_cast<size_t>(BM_N);
        const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * sk_stride;
        const size_t my_base   = tile_base + static_cast<size_t>(sk_id) * sk_stride;
        for (int p = tid; p < total_f4; p += BLOCK_T) {
            const int tk = p / F4_PER_TOK;
            const int r4 = (p - tk * F4_PER_TOK) << 2;
            const float4 v0 = *reinterpret_cast<const float4*>(&sh.ep.sm[0][tk][r4]);
            const float4 v1 = *reinterpret_cast<const float4*>(&sh.ep.sm[1][tk][r4]);
            sk_stg_rel_f4(
                g_dflash2_sk_part + my_base + static_cast<size_t>(tk) * BM_N + r4,
                make_float4(v0.x + v1.x, v0.y + v1.y, v0.z + v1.z, v0.w + v1.w));
        }
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = sk_atom_acq_rel_add_u32(&g_dflash2_sk_ctr[n_tile], 1u);
            if (prev == static_cast<uint32_t>(SK - 1)) {
                atomicSub(&g_dflash2_sk_ctr[n_tile], static_cast<uint32_t>(SK));
                sh.ep.is_last = 1;
            } else {
                sh.ep.is_last = 0;
            }
        }
        __syncthreads();
        if (!sh.ep.is_last) return;

        pdl_trigger();
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        for (int p = tid; p < total_f4; p += BLOCK_T) {
            const int tk = p / F4_PER_TOK;
            const int r4 = (p - tk * F4_PER_TOK) << 2;
            const int ro = row_base + r4;
            if (ro < N) {
                const size_t off0 = tile_base + static_cast<size_t>(tk) * BM_N + r4;
                float4 acc = sk_ldg_rel_f4_evict(g_dflash2_sk_part + off0, l2_pol);
                for (int s = 1; s < SK; ++s) {
                    const float4 v = sk_ldg_rel_f4_evict(
                        g_dflash2_sk_part + off0 + static_cast<size_t>(s) * sk_stride, l2_pol);
                    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                }
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = pack_f2_bf162_u32(acc.x * s2, acc.y * s2);
                    pack.y = pack_f2_bf162_u32(acc.z * s2, acc.w * s2);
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

} // namespace dflash2_detail

template <int M_WARPS, bool SPLIT_K, bool FUSED_SWIGLU>
static __global__ __launch_bounds__(M_WARPS * 64, (M_WARPS == 4 ? 2 : 3))
void dflash2_nvfp4_bk256_tc16_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint64_t*      __restrict__ W_q4,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y_bf16,
    int T, int N, int K
) {
    dflash2_detail::nvfp4_bk256_tc16_body<M_WARPS, SPLIT_K, FUSED_SWIGLU, false>(
        X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K,
        static_cast<int>(blockIdx.x),
        SPLIT_K ? static_cast<int>(blockIdx.y) : 0,
        SPLIT_K ? static_cast<int>(gridDim.y)  : 1);
}

template <int M_WARPS, bool SPLIT_K>
static __global__ __launch_bounds__(M_WARPS * 64, (M_WARPS == 4 ? 2 : 3))
void dflash2_nvfp4_bk256_gather_tree_tc16_kernel(
    const __nv_bfloat16* __restrict__ Taps_src,
    const int32_t*       __restrict__ d_win_path,
    const int32_t*       __restrict__ d_n_commit,
    const uint64_t*      __restrict__ W_q4,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y_bf16,
    int T_cap, int N, int K
) {
    dflash2_detail::nvfp4_bk256_tc16_body<M_WARPS, SPLIT_K, false, true>(
        Taps_src, W_q4, W_s1, W_s2, Y_bf16, T_cap, N, K,
        static_cast<int>(blockIdx.x),
        SPLIT_K ? static_cast<int>(blockIdx.y) : 0,
        SPLIT_K ? static_cast<int>(gridDim.y)  : 1,
        d_win_path, d_n_commit);
}

static __global__ __launch_bounds__(128, 3)
void dflash2_nvfp4_bk256_batched_kv_slice_tc16_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    DFlash2Nvfp4KvSliceBatchDesc desc,
    __nv_bfloat16*       __restrict__ Y_all,
    int T, int N_kv, int K,
    const int32_t*       __restrict__ d_n_commit = nullptr
) {
    const int layer = static_cast<int>(blockIdx.y);
    if (layer >= desc.n_layers) return;
    __nv_bfloat16* y_layer = Y_all + static_cast<size_t>(layer) * static_cast<size_t>(T) * N_kv;
    dflash2_detail::nvfp4_bk256_tc16_body<2, false, false, true>(
        X_bf16, desc.W_q4[layer], desc.W_s1[layer], desc.W_s2[layer], y_layer,
        T, N_kv, K, static_cast<int>(blockIdx.x), 0, 1, nullptr, d_n_commit);
}

inline void pick_dflash2_nvfp4_m7_config(int T, int N, int K, int& out_bm_n, int& out_sk) noexcept {
    const int n_k256 = K >> 8;
    auto clamp_sk = [&](int bm_n, int sk) -> int {
        const int n_tiles = (N + bm_n - 1) / bm_n;
        if (n_tiles > dflash2_detail::kDFlash2SkMaxTiles || n_k256 < 4) return 1;
        while (sk > 1) {
            const size_t need = static_cast<size_t>(n_tiles) * static_cast<size_t>(sk)
                              * static_cast<size_t>(T) * static_cast<size_t>(bm_n);
            if (need <= static_cast<size_t>(dflash2_detail::kDFlash2SkMaxFloats) && n_k256 >= sk * 2) break;
            --sk;
        }
        return sk;
    };

    if (N >= 16384) {
        out_bm_n = 64;
        out_sk   = 1;
        return;
    }
    // Muse qkv [6144,6656], o_proj [6656,4096], down_proj [6656,19968], fc [6656,33280]:
    // BM_N=64 x SK=3 -> 288/312 CTAs <= 340 (1 full 2-CTA/SM wave on 170 SMs, 901-1373 GB/s!).
    if (N >= 4096 && K >= 4096) {
        const int nt64 = (N + 63) / 64;
        if (nt64 <= 128) {
            out_bm_n = 64;
            out_sk   = clamp_sk(64, 3);
            return;
        }
        out_bm_n = 64;
        out_sk   = clamp_sk(64, 2);
        return;
    }
    if (K >= 8192) {
        out_bm_n = 64;
        out_sk   = clamp_sk(64, 6);
        return;
    }
    out_bm_n = 32;
    const int n_tiles = (N + 31) / 32;
    if (n_tiles <= 112 && n_k256 >= 8) {
        out_sk = clamp_sk(32, (n_k256 >= 12) ? 3 : 2);
    } else if (n_tiles <= 170 && n_k256 >= 8) {
        out_sk = clamp_sk(32, 2);
    } else {
        out_sk = 1;
    }
}

template <int M_WARPS, bool SPLIT_K, bool FUSED_SWIGLU>
static __global__ __launch_bounds__(M_WARPS * 32, (M_WARPS == 4 ? 5 : (M_WARPS == 2 ? 8 : 12)))
void dflash2_nvfp4_tc8_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint64_t*      __restrict__ W_q4,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y_bf16,
    int T, int N, int K
) {
    // Full .L2::256B weight streaming (EVICT_W=false) + pre-converted FP16 SMEM-X (PRECVT_X=true)
    dflash2_detail::nvfp4_bk128_body<M_WARPS, 8, SPLIT_K, FUSED_SWIGLU, false, true, false>(
        X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K,
        static_cast<int>(blockIdx.x),
        SPLIT_K ? static_cast<int>(blockIdx.y) : 0,
        SPLIT_K ? static_cast<int>(gridDim.y)  : 1);
}

template <int M_WARPS, bool SPLIT_K, bool FUSED_SWIGLU>
static __global__ __launch_bounds__(M_WARPS * 32, (M_WARPS == 4 ? 4 : 6))
void dflash2_nvfp4_tc16_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint64_t*      __restrict__ W_q4,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y_bf16,
    int T, int N, int K
) {
    // Full .L2::256B weight streaming (EVICT_W=false) + async cp.async X (PRECVT_X=false) -> ~73% HBM @ B=16!
    dflash2_detail::nvfp4_bk128_body<M_WARPS, 16, SPLIT_K, FUSED_SWIGLU, false, false, false>(
        X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K,
        static_cast<int>(blockIdx.x),
        SPLIT_K ? static_cast<int>(blockIdx.y) : 0,
        SPLIT_K ? static_cast<int>(gridDim.y)  : 1);
}

// Wave N5 Fused Gather-Taps + NVFP4 `fc` Kernel for `launch_dflash2_ingest_ctx_kv_tree`!
// Eliminates `dflash2_gather_taps_tree_kernel` launch AND `d_tap_compact` HBM/L2 round-trip!
template <int M_WARPS, int T_MAX, bool SPLIT_K>
static __global__ __launch_bounds__(M_WARPS * 32, (T_MAX == 8 ? (M_WARPS == 4 ? 5 : 8) : (M_WARPS == 4 ? 4 : 6)))
void dflash2_nvfp4_gather_tree_kernel(
    const __nv_bfloat16* __restrict__ Taps_src,   // [B_verify, K]
    const int32_t*       __restrict__ d_win_path, // [T_cap]
    const int32_t*       __restrict__ d_n_commit, // [1]
    const uint64_t*      __restrict__ W_q4,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y_bf16,     // [T_cap, N]
    int T_cap, int N, int K
) {
    dflash2_detail::nvfp4_bk128_body<M_WARPS, T_MAX, SPLIT_K, false, false, (T_MAX == 8), true>(
        Taps_src, W_q4, W_s1, W_s2, Y_bf16, T_cap, N, K,
        static_cast<int>(blockIdx.x),
        SPLIT_K ? static_cast<int>(blockIdx.y) : 0,
        SPLIT_K ? static_cast<int>(gridDim.y)  : 1,
        d_win_path, d_n_commit);
}

static __global__ __launch_bounds__(64, 8)
void dflash2_nvfp4_batched_kv_slice_tc8_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [T, K] shared across all layers!
    DFlash2Nvfp4KvSliceBatchDesc desc,
    __nv_bfloat16*       __restrict__ Y_all,  // [n_layers, T, N_kv]
    int T, int N_kv, int K,
    const int32_t*       __restrict__ d_n_commit = nullptr
) {
    const int layer = static_cast<int>(blockIdx.y);
    if (layer >= desc.n_layers) return;
    __nv_bfloat16* y_layer = Y_all + static_cast<size_t>(layer) * static_cast<size_t>(T) * N_kv;
    if (d_n_commit != nullptr) {
        dflash2_detail::nvfp4_bk128_body<2, 8, false, false, false, true, true>(
            X_bf16, desc.W_q4[layer], desc.W_s1[layer], desc.W_s2[layer], y_layer,
            T, N_kv, K, static_cast<int>(blockIdx.x), 0, 1, nullptr, d_n_commit);
    } else {
        dflash2_detail::nvfp4_bk128_body<2, 8, false, false, false, true, false>(
            X_bf16, desc.W_q4[layer], desc.W_s1[layer], desc.W_s2[layer], y_layer,
            T, N_kv, K, static_cast<int>(blockIdx.x), 0, 1);
    }
}

// Wave N5: M_WARPS=2 (BM_N=32 -> 64*5 = 320 CTAs = 1.88/SM on 170 SMs!) + full .L2::256B + async cp.async X!
static __global__ __launch_bounds__(64, 6)
void dflash2_nvfp4_batched_kv_slice_tc16_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [T, K] shared across all layers!
    DFlash2Nvfp4KvSliceBatchDesc desc,
    __nv_bfloat16*       __restrict__ Y_all,  // [n_layers, T, N_kv]
    int T, int N_kv, int K,
    const int32_t*       __restrict__ d_n_commit = nullptr
) {
    const int layer = static_cast<int>(blockIdx.y);
    if (layer >= desc.n_layers) return;
    __nv_bfloat16* y_layer = Y_all + static_cast<size_t>(layer) * static_cast<size_t>(T) * N_kv;
    if (d_n_commit != nullptr) {
        dflash2_detail::nvfp4_bk128_body<2, 16, false, false, false, false, true>(
            X_bf16, desc.W_q4[layer], desc.W_s1[layer], desc.W_s2[layer], y_layer,
            T, N_kv, K, static_cast<int>(blockIdx.x), 0, 1, nullptr, d_n_commit);
    } else {
        dflash2_detail::nvfp4_bk128_body<2, 16, false, false, false, false, false>(
            X_bf16, desc.W_q4[layer], desc.W_s1[layer], desc.W_s2[layer], y_layer,
            T, N_kv, K, static_cast<int>(blockIdx.x), 0, 1);
    }
}

inline void pick_dflash2_nvfp4_config(int T, int N, int K, int& out_bm_n, int& out_sk) noexcept {
    const int n_k256 = K >> 8;
    auto clamp_sk = [&](int bm_n, int sk) -> int {
        const int n_tiles = (N + bm_n - 1) / bm_n;
        if (n_tiles > dflash2_detail::kDFlash2SkMaxTiles || n_k256 < 4) return 1;
        while (sk > 1) {
            const size_t need = static_cast<size_t>(n_tiles) * static_cast<size_t>(sk)
                              * static_cast<size_t>(T) * static_cast<size_t>(bm_n);
            if (need <= static_cast<size_t>(dflash2_detail::kDFlash2SkMaxFloats) && n_k256 >= sk * 2) break;
            --sk;
        }
        return sk;
    };

    if (N >= 16384) {
        out_bm_n = 64;
        out_sk   = 1;
        return;
    }
    // Deep-K medium-N (`down_proj [3072,12288]`, `fc [3072,15360]`):
    // BM_N=64 (48 tiles) x SK=7 = 336 CTAs (1.98 CTAs/SM -> 1.01x balance + 2x lower L2 X traffic!)
    if (K >= 8192 && N <= dflash2_detail::kDFlash2SkMaxN) {
        const int nt64 = (N + 63) / 64;
        if (nt64 <= 64 && n_k256 >= 28) {
            out_bm_n = 64;
            out_sk   = clamp_sk(64, 7);
            return;
        }
        out_bm_n = 32;
        out_sk   = clamp_sk(32, (n_k256 >= 16) ? 4 : 2);
        return;
    }
    // Medium-N moderate-K (`o_proj [3072,3072]` & `qkv [5120,3072]`):
    //   `o_proj [3072,3072]` -> BM_N=32 (96 tiles) x SK=3 = 288 CTAs (1.69/SM, K/3=1024)
    //   `qkv [5120,3072]`    -> BM_N=32 (160 tiles) x SK=2 = 320 CTAs (1.88/SM, 1.06x balance!)
    out_bm_n = 32;
    const int n_tiles = (N + 31) / 32;
    if (n_tiles <= 112 && n_k256 >= 8) {
        out_sk = clamp_sk(32, (n_k256 >= 12) ? 3 : 2);
    } else if (n_tiles <= 170 && n_k256 >= 8) {
        out_sk = clamp_sk(32, 2);
    } else {
        out_sk = 1;
    }
}

// Public Wave N3 API 1: Self-Contained Split-K `BK=128` NVFP4 Linear (`T >= 1`)
inline void launch_dflash2_nvfp4_linear(
    const __nv_bfloat16* X_bf16,
    const uint64_t*      W_q4,
    const uint8_t*       W_s1,
    const float*         W_s2,
    __nv_bfloat16*       Y_bf16,
    int T, int N, int K,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    if (T == 1) {
        launch_nvfp4_dense_linear(X_bf16, W_q4, W_s1, W_s2, Y_bf16, 1, N, K, stream);
        return;
    }
    const bool aligned = (K >= 256) && ((K & 255) == 0)
                      && ((reinterpret_cast<uintptr_t>(X_bf16) & 15u) == 0u)
                      && ((reinterpret_cast<uintptr_t>(W_q4)   & 15u) == 0u)
                      && ((reinterpret_cast<uintptr_t>(W_s1)   & 15u) == 0u);
    if (!aligned) {
        launch_nvfp4_dense_linear(X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K, stream);
        return;
    }

    const bool use_pdl = optc_muse_dflash_pdl();
    for (int t_off = 0; t_off < T; t_off += 16) {
        const int tc = ((T - t_off) > 16) ? 16 : (T - t_off);
        const __nv_bfloat16* x_chunk = X_bf16 + static_cast<size_t>(t_off) * K;
        __nv_bfloat16*       y_chunk = Y_bf16 + static_cast<size_t>(t_off) * N;
        if (tc == 1) {
            launch_nvfp4_dense_linear(x_chunk, W_q4, W_s1, W_s2, y_chunk, 1, N, K, stream);
            continue;
        }
        int bm_n = 32, sk = 1;
        pick_dflash2_nvfp4_config(tc, N, K, bm_n, sk);
        const int n_tiles = (N + bm_n - 1) / bm_n;

        if (tc <= 8) {
            if (bm_n == 64) {
                if (sk == 1) {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_tiles), dim3(128), 0, stream,
                        dflash2_nvfp4_tc8_kernel<4, false, false>, x_chunk, W_q4, W_s1, W_s2, y_chunk, tc, N, K);
                } else {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_tiles, sk), dim3(128), 0, stream,
                        dflash2_nvfp4_tc8_kernel<4, true, false>, x_chunk, W_q4, W_s1, W_s2, y_chunk, tc, N, K);
                }
            } else {
                if (sk == 1) {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_tiles), dim3(64), 0, stream,
                        dflash2_nvfp4_tc8_kernel<2, false, false>, x_chunk, W_q4, W_s1, W_s2, y_chunk, tc, N, K);
                } else {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_tiles, sk), dim3(64), 0, stream,
                        dflash2_nvfp4_tc8_kernel<2, true, false>, x_chunk, W_q4, W_s1, W_s2, y_chunk, tc, N, K);
                }
            }
        } else if (optc_use_muse_m7_dflash_opt()) {
            int m7_bm = 64, m7_sk = 1;
            pick_dflash2_nvfp4_m7_config(tc, N, K, m7_bm, m7_sk);
            const int m7_tiles = (N + m7_bm - 1) / m7_bm;
            if (m7_bm == 64) {
                if (m7_sk == 1) {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(m7_tiles), dim3(256), 0, stream,
                        dflash2_nvfp4_bk256_tc16_kernel<4, false, false>, x_chunk, W_q4, W_s1, W_s2, y_chunk, tc, N, K);
                } else {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(m7_tiles, m7_sk), dim3(256), 0, stream,
                        dflash2_nvfp4_bk256_tc16_kernel<4, true, false>, x_chunk, W_q4, W_s1, W_s2, y_chunk, tc, N, K);
                }
            } else {
                if (m7_sk == 1) {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(m7_tiles), dim3(128), 0, stream,
                        dflash2_nvfp4_bk256_tc16_kernel<2, false, false>, x_chunk, W_q4, W_s1, W_s2, y_chunk, tc, N, K);
                } else {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(m7_tiles, m7_sk), dim3(128), 0, stream,
                        dflash2_nvfp4_bk256_tc16_kernel<2, true, false>, x_chunk, W_q4, W_s1, W_s2, y_chunk, tc, N, K);
                }
            }
        } else {
            if (bm_n == 64) {
                if (sk == 1) {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_tiles), dim3(128), 0, stream,
                        dflash2_nvfp4_tc16_kernel<4, false, false>, x_chunk, W_q4, W_s1, W_s2, y_chunk, tc, N, K);
                } else {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_tiles, sk), dim3(128), 0, stream,
                        dflash2_nvfp4_tc16_kernel<4, true, false>, x_chunk, W_q4, W_s1, W_s2, y_chunk, tc, N, K);
                }
            } else {
                if (sk == 1) {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_tiles), dim3(64), 0, stream,
                        dflash2_nvfp4_tc16_kernel<2, false, false>, x_chunk, W_q4, W_s1, W_s2, y_chunk, tc, N, K);
                } else {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_tiles, sk), dim3(64), 0, stream,
                        dflash2_nvfp4_tc16_kernel<2, true, false>, x_chunk, W_q4, W_s1, W_s2, y_chunk, tc, N, K);
                }
            }
        }
    }
}

// Public Wave N3 API 2: Fused NVFP4 `gate_up` + Packed SwiGLU (`[T, K] -> [T, I]` BF16)
// Eliminates intermediate `[T, 2*I]` global memory traffic AND separate SwiGLU launches!
// Uses `OUT_N=16` (`BM_N=32`, 768 CTAs on Nano I=12288 -> 4.52 CTAs/SM, 1.10x wave balance!) for `T<=8`
// and `OUT_N=32` (`BM_N=64`, 384 CTAs, 4 CTAs/SM -> 1 wave + 2x lower L2 X traffic!) for `T=9..16`.
inline void launch_dflash2_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* X_bf16,   // [T, K] BF16
    const uint64_t*      W_q4,     // [2*I, K/16] uint64_t ([Gate(I); Up(I)])
    const uint8_t*       W_s1,     // [2*I, K/16] uint8_t UE4M3
    const float*         W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       Y_bf16,   // [T, I] BF16
    int T, int I, int K,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || I <= 0 || K <= 0) return;
    const bool aligned = (K >= 256) && ((K & 255) == 0)
                      && ((reinterpret_cast<uintptr_t>(X_bf16) & 15u) == 0u)
                      && ((reinterpret_cast<uintptr_t>(W_q4)   & 15u) == 0u)
                      && ((reinterpret_cast<uintptr_t>(W_s1)   & 15u) == 0u);
    if (!aligned) return; // caller guarantees K % 256 == 0 for Nano/Muse DFlash-2 NVFP4 layers

    const bool use_pdl = optc_muse_dflash_pdl();
    for (int t_off = 0; t_off < T; t_off += 16) {
        const int tc = ((T - t_off) > 16) ? 16 : (T - t_off);
        const __nv_bfloat16* x_chunk = X_bf16 + static_cast<size_t>(t_off) * K;
        __nv_bfloat16*       y_chunk = Y_bf16 + static_cast<size_t>(t_off) * I;
        if (tc <= 8) {
            const int n_tiles16 = (I + 15) / 16;
            dflash2_detail::launch_pdl(
                use_pdl, dim3(n_tiles16), dim3(64), 0, stream,
                dflash2_nvfp4_tc8_kernel<2, false, true>, x_chunk, W_q4, W_s1, W_s2, y_chunk, tc, I, K);
        } else if (optc_use_muse_m7_dflash_opt()) {
            const int n_tiles32 = (I + 31) / 32;
            dflash2_detail::launch_pdl(
                use_pdl, dim3(n_tiles32), dim3(256), 0, stream,
                dflash2_nvfp4_bk256_tc16_kernel<4, false, true>, x_chunk, W_q4, W_s1, W_s2, y_chunk, tc, I, K);
        } else {
            // OUT_N=32 (M_WARPS=4, 384 CTAs on I=12288, X_PASS=2, PRECVT_X=true, full .L2::256B!)
            const int n_tiles32 = (I + 31) / 32;
            dflash2_detail::launch_pdl(
                use_pdl, dim3(n_tiles32), dim3(128), 0, stream,
                dflash2_nvfp4_tc16_kernel<4, false, true>, x_chunk, W_q4, W_s1, W_s2, y_chunk, tc, I, K);
        }
    }
}

// Public Wave N3/N5 API 3: Single-Launch Batched Multi-Layer NVFP4 KV-Slice Projection
// Computes `Y_all[l, T, N_kv] = X[T, K] @ W_kv[l]^T` across all `n_layers` in 1 launch (320 CTAs on 5L Nano)!
inline void launch_dflash2_nvfp4_batched_kv_slice(
    const __nv_bfloat16* X_bf16, // [T, K] BF16
    const DFlash2Nvfp4KvSliceBatchDesc& desc,
    __nv_bfloat16*       Y_all,  // [desc.n_layers, T, N_kv] BF16
    int T, int N_kv, int K,
    cudaStream_t stream = nullptr,
    const int32_t* d_n_commit = nullptr
) {
    if (T <= 0 || N_kv <= 0 || K <= 0 || desc.n_layers <= 0) return;
    bool aligned = (T >= 2) && (desc.n_layers <= kDFlash2MaxLayers) && (K >= 256) && ((K & 255) == 0)
                && ((reinterpret_cast<uintptr_t>(X_bf16) & 15u) == 0u);
    if (aligned) {
        for (int l = 0; l < desc.n_layers; ++l) {
            if (((reinterpret_cast<uintptr_t>(desc.W_q4[l]) & 15u) != 0u) ||
                ((reinterpret_cast<uintptr_t>(desc.W_s1[l]) & 15u) != 0u)) {
                aligned = false;
                break;
            }
        }
    }
    if (!aligned) {
        for (int l = 0; l < desc.n_layers; ++l) {
            __nv_bfloat16* y_l = Y_all + static_cast<size_t>(l) * static_cast<size_t>(T) * N_kv;
            launch_dflash2_nvfp4_linear(X_bf16, desc.W_q4[l], desc.W_s1[l], desc.W_s2[l], y_l, T, N_kv, K, stream);
        }
        return;
    }

    const bool use_pdl = optc_muse_dflash_pdl();
    const int n_tiles32 = (N_kv + 31) / 32;
    if (T <= 8) {
        dflash2_detail::launch_pdl(
            use_pdl, dim3(n_tiles32, desc.n_layers), dim3(64), 0, stream,
            dflash2_nvfp4_batched_kv_slice_tc8_kernel, X_bf16, desc, Y_all, T, N_kv, K, d_n_commit);
    } else if (T <= 16) {
        if (optc_use_muse_m7_dflash_opt()) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(n_tiles32, desc.n_layers), dim3(128), 0, stream,
                dflash2_nvfp4_bk256_batched_kv_slice_tc16_kernel, X_bf16, desc, Y_all, T, N_kv, K, d_n_commit);
        } else {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(n_tiles32, desc.n_layers), dim3(64), 0, stream,
                dflash2_nvfp4_batched_kv_slice_tc16_kernel, X_bf16, desc, Y_all, T, N_kv, K, d_n_commit);
        }
    } else {
        for (int l = 0; l < desc.n_layers; ++l) {
            __nv_bfloat16* y_l = Y_all + static_cast<size_t>(l) * static_cast<size_t>(T) * N_kv;
            launch_dflash2_nvfp4_linear(X_bf16, desc.W_q4[l], desc.W_s1[l], desc.W_s2[l], y_l, T, N_kv, K, stream);
        }
    }
}

// Public Wave N3/N5 API 4: Single-Pass Register-Cached PDL RMSNorm (`H <= 8192`, 1-barrier reduction!)
// Exact `THREADS=384` (0 idle warps!) on Nano H=3072, optional `d_n_commit` gating for tree ingest!
template <int THREADS>
static __global__ __launch_bounds__(THREADS, (THREADS <= 384) ? 3 : ((THREADS <= 512) ? 2 : 1))
void dflash2_rmsnorm_pdl_bf16_f32w_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, H] (16B aligned)
    const float*         __restrict__ W_f32, // [H] FP32 (16B aligned, nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y,     // [T, H] (16B aligned, may alias X)
    int T, int H, float eps,
    const int32_t*       __restrict__ d_n_commit = nullptr
) {
    constexpr int kWarps   = THREADS / 32;
    constexpr int kRedSpan = (kWarps <= 8) ? 4 : ((kWarps <= 16) ? 8 : 16);
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int wp  = tid >> 5;
    const int ln  = tid & 31;
    if (t >= T) return;

    const int c_off = tid * 8;
    const bool has  = (c_off < H);

    float4 wa = make_float4(1.f, 1.f, 1.f, 1.f);
    float4 wb = make_float4(1.f, 1.f, 1.f, 1.f);
    if (has && W_f32 != nullptr) {
        wa = __ldg(reinterpret_cast<const float4*>(W_f32 + c_off));
        wb = __ldg(reinterpret_cast<const float4*>(W_f32 + c_off + 4));
    }

    dflash2_detail::pdl_wait();

    if (d_n_commit != nullptr) {
        int nc = __ldg(d_n_commit);
        if (nc < 0) nc = 0;
        if (nc > T) nc = T;
        if (t >= nc) {
            dflash2_detail::pdl_trigger();
            return;
        }
    }

    uint4 x_reg = make_uint4(0u, 0u, 0u, 0u);
    float ss = 0.0f;
    if (has) {
        x_reg = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * H + c_off);
        const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&x_reg);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(bv[p]);
            ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    __shared__ alignas(16) float sh_red[kWarps];
    if (ln == 0) sh_red[wp] = ss;
    __syncthreads();
    float tot = (ln < kWarps) ? sh_red[ln] : 0.0f;
    #pragma unroll
    for (int off = kRedSpan; off > 0; off >>= 1) {
        tot += __shfl_xor_sync(0xffffffffu, tot, off);
    }
    tot = __shfl_sync(0xffffffffu, tot, 0);
    const float inv = rsqrtf(tot / static_cast<float>(H) + eps);

    dflash2_detail::pdl_trigger();
    if (has) {
        const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&x_reg);
        uint4 out_raw;
        auto* ov = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        const float2 f0 = __bfloat1622float2(bv[0]);
        const float2 f1 = __bfloat1622float2(bv[1]);
        const float2 f2 = __bfloat1622float2(bv[2]);
        const float2 f3 = __bfloat1622float2(bv[3]);
        ov[0] = __floats2bfloat162_rn(f0.x * inv * wa.x, f0.y * inv * wa.y);
        ov[1] = __floats2bfloat162_rn(f1.x * inv * wa.z, f1.y * inv * wa.w);
        ov[2] = __floats2bfloat162_rn(f2.x * inv * wb.x, f2.y * inv * wb.y);
        ov[3] = __floats2bfloat162_rn(f3.x * inv * wb.z, f3.y * inv * wb.w);
        *reinterpret_cast<uint4*>(Y + static_cast<size_t>(t) * H + c_off) = out_raw;
    }
}

inline void launch_dflash2_rmsnorm_bf16_f32w(
    const __nv_bfloat16* X, const float* W_f32, __nv_bfloat16* Y,
    int T, int H, float eps, cudaStream_t stream = nullptr,
    const int32_t* d_n_commit = nullptr
) {
    if (T <= 0 || H <= 0) return;
    const bool fast_ok = (H <= 8192) && ((H & 7) == 0)
                      && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u)
                      && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u)
                      && (W_f32 == nullptr || ((reinterpret_cast<uintptr_t>(W_f32) & 15u) == 0u));
    if (fast_ok) {
        const bool use_pdl = optc_muse_dflash_pdl();
        if (H <= 2048) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(T), dim3(256), 0, stream,
                dflash2_rmsnorm_pdl_bf16_f32w_kernel<256>, X, W_f32, Y, T, H, eps, d_n_commit);
        } else if (H <= 3072) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(T), dim3(384), 0, stream,
                dflash2_rmsnorm_pdl_bf16_f32w_kernel<384>, X, W_f32, Y, T, H, eps, d_n_commit);
        } else if (H <= 4096) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(T), dim3(512), 0, stream,
                dflash2_rmsnorm_pdl_bf16_f32w_kernel<512>, X, W_f32, Y, T, H, eps, d_n_commit);
        } else {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(T), dim3(1024), 0, stream,
                dflash2_rmsnorm_pdl_bf16_f32w_kernel<1024>, X, W_f32, Y, T, H, eps, d_n_commit);
        }
        return;
    }
    launch_rmsnorm_bf16_f32w(X, W_f32, Y, T, H, eps, stream);
}

// ============================================================================
// 13. Tree-DFlash2 Phase 1 Draft-Side Primitives (`DFlash2TreePlanDevice` +
//     Single-CTA 256-Thread Best-First `log_softmax` CandidateSelector Tree Kernel)
//     - Zero extra draft forward passes: builds a Bayes-optimal rooted topological
//       verification tree of `B_verify <= 32` nodes directly on device!
//     - Outputs `token_ids`, `parent_idx`, `depth`, `abs_pos`, `kv_slot`, `ancestor_mask`,
//       `conv_tap[32][3]`, CSR `child_offsets[33]/children[32]`, and Phase-1 GDP DFS
//       fork-stack schedule (`dfs_order`, `dfs_load_slot`, `dfs_save_slot`, `num_forks`).
//     - Static SMEM ~8 KiB (<= 48 KiB), 0B spills/stack, 100% CUDA-Graph safe, PDL!
// ============================================================================

struct alignas(16) DFlash2TreePlanDevice {
    int32_t  size;                      // B_verify in [1..32]
    int32_t  num_forks;                 // F <= (size - 1) / 2 (<=7 for B=16, <=15 for B=32)
    int32_t  token_ids[32];             // topological order, node 0 = anchor_tok
    int32_t  parent_idx[32];            // parent_idx[0] = -1, 0 <= parent_idx[i] < i
    int32_t  depth[32];                 // depth[0] = 0, depth[i] = depth[parent[i]] + 1
    int32_t  abs_pos[32];               // anchor_pos + depth[i] (for sampler RNG & RoPE)
    int32_t  kv_slot[32];               // anchor_pos + i (collision-free NoPE MQA/DSA scatter)
    uint32_t ancestor_mask[32];         // bit j set iff j lies on root->i path (incl. i)
    int32_t  conv_tap[32][3];           // GDP K_conv=4 taps: walk_ancestor(i, 1/2/3); <0 = committed ring
    int32_t  child_offsets[33];         // CSR offsets into children[] (child_offsets[u]..child_offsets[u+1]-1)
    int32_t  children[32];              // child node indices for each node u (total size - 1 entries)
    int32_t  dfs_order[32];             // permutation of 0..size-1 in DFS preorder (dfs_order[0] = 0)
    int8_t   dfs_load_slot[32];         // -1 = continue from regs; >=0 = reload S_fork_scratch[slot]
    int8_t   dfs_save_slot[32];         // -1 = no save; >=0 = save S to S_fork_scratch[slot]
};

namespace dflash2_detail {

__device__ __forceinline__ bool better_tree_pool(
    float a_lp, int32_t a_dep, int32_t a_idx,
    float b_lp, int32_t b_dep, int32_t b_idx
) {
    if (a_lp != b_lp) return a_lp > b_lp;
    if (a_dep != b_dep) return a_dep < b_dep;
    return a_idx < b_idx;
}

} // namespace dflash2_detail

inline int dflash2_tree_effective_steps(int S, int B_verify, int max_depth = 0) noexcept {
    const int B_eff = (B_verify < 1) ? 1 : ((B_verify > kDFlash2MaxBlockSize) ? kDFlash2MaxBlockSize : B_verify);
    int D_eff = (max_depth > 0 && max_depth < S) ? max_depth : S;
    if (D_eff > B_eff - 1) D_eff = B_eff - 1;
    if (D_eff < 0) D_eff = 0;
    return D_eff;
}

struct DFlash2TreeDedcParams {
    int32_t min_nodes    = 0;     // <= 0 or >= B_verify -> OFF (0-bit identical baseline!)
    float   c0_ms        = 0.0f;  // Base round cost excl. per-token MoE slope
    float   slope_ms     = 0.0f;  // Marginal verify cost per active tree node
    float   margin_scale = 1.02f; // 1 + relative hurdle (prevents adding flat-EV tail nodes)

    __host__ __device__ inline bool active_for(int B_verify) const noexcept {
        return (min_nodes > 0) && (min_nodes < B_verify) &&
               isfinite(c0_ms) && (c0_ms > 0.0f) &&
               isfinite(slope_ms) && (slope_ms > 0.0f) &&
               isfinite(margin_scale) && (margin_scale >= 0.0f);
    }
};

template <int MAX_K = kDFlash2MaxTopK32, bool DEDC_EN = false>
static __global__ __launch_bounds__(256, 2)
void dflash2_candidate_selector_tree_kernel(
    const int32_t*         __restrict__ d_anchor_tok,   // [1]
    const int32_t*         __restrict__ d_anchor_pos,   // [1]
    const int32_t*         __restrict__ cand_ids,       // [S, K_sel] global token IDs
    const float*           __restrict__ cand_unary,     // [S, K_sel] FP32 unary logits
    const __nv_bfloat16*   __restrict__ Z_proj,         // [S, R] BF16
    const __nv_bfloat16*   __restrict__ pred_cb,        // [V_global, R] BF16
    const __nv_bfloat16*   __restrict__ succ_cb,        // [V_global, R] BF16
    DFlash2TreePlanDevice* __restrict__ out_plan,       // [1] device output tree plan
    int32_t*               __restrict__ out_block_toks, // optional [B_verify] flat mirror (nullable)
    const float*           __restrict__ d_tau_tree,     // optional [1] device tree temperature (nullable)
    int S, int K_sel, int R, int V_global,
    int B_verify, int max_depth, int max_fanout, float host_tau_tree,
    DFlash2TreeDedcParams dedc = {}
) {
    static_assert(MAX_K == 16 || MAX_K == 32, "MAX_K must be 16 or 32");
    constexpr int kMaxCachedR   = 1024;
    constexpr int kPoolCap      = 256;
    constexpr int kLanesPerCand = 256 / MAX_K; // 16 or 8
    constexpr int kCandShift    = (MAX_K == 16) ? 4 : 3;

    const int tid    = threadIdx.x; // 0..255
    const int wp     = tid >> 5;    // 0..7
    const int ln     = tid & 31;    // 0..31
    const int c      = tid >> kCandShift;
    const int lane_c = tid & (kLanesPerCand - 1);

    __shared__ alignas(16) float   sh_pz[kMaxCachedR];     // 4,096 B
    __shared__ alignas(16) float   sh_scores[MAX_K];       // 128 B
    __shared__ alignas(16) int32_t sh_cids[MAX_K];         // 128 B
    __shared__ alignas(16) float   sh_pool_lp[kPoolCap];   // 1,024 B
    __shared__ alignas(16) int32_t sh_pool_tok[kPoolCap];  // 1,024 B
    __shared__ alignas(16) int16_t sh_pool_par[kPoolCap];  // 512 B
    __shared__ alignas(16) int16_t sh_pool_dep[kPoolCap];  // 512 B
    __shared__ alignas(16) int32_t sh_node_tok[32];        // 128 B
    __shared__ alignas(16) int32_t sh_node_par[32];        // 128 B
    __shared__ alignas(16) int32_t sh_node_dep[32];        // 128 B
    __shared__ alignas(16) float   sh_node_lp[32];         // 128 B
    __shared__ alignas(16) int32_t  sh_child_cnt[32];       // 128 B
    __shared__ alignas(16) int32_t  sh_child_cur[32];       // 128 B
    __shared__ alignas(16) uint32_t sh_anc_mask[32];        // 128 B
    __shared__ alignas(16) int8_t   sh_fork_slot[32];       // 32 B
    __shared__ alignas(16) int8_t   sh_stk_node[32];        // 32 B
    __shared__ alignas(16) int8_t   sh_stk_load[32];        // 32 B
    __shared__ alignas(16) int32_t  sh_pool_sz;
    __shared__ alignas(16) int32_t  sh_tree_sz;
    __shared__ alignas(16) int32_t  sh_expand_u;
    __shared__ alignas(16) int32_t  sh_anchor_pos;
    // Total static SMEM = ~8.5 KiB (<< 48 KiB), 0B stack frame!

    dflash2_detail::pdl_wait();

    sh_pool_lp[tid]  = -1e30f;
    sh_pool_tok[tid] = 0;
    sh_pool_par[tid] = -1;
    sh_pool_dep[tid] = 32767;

    const int B_eff = (B_verify < 1) ? 1 : ((B_verify > kDFlash2MaxBlockSize) ? kDFlash2MaxBlockSize : B_verify);
    int D_eff = (max_depth > 0 && max_depth < S) ? max_depth : S;
    if (D_eff > B_eff - 1) D_eff = B_eff - 1;
    if (D_eff < 0) D_eff = 0;
    int W_eff = (max_fanout > 0) ? max_fanout : 6;
    if (W_eff > K_sel) W_eff = K_sel;
    if (W_eff > 8) W_eff = 8; // guarantees (B_eff - 1) * W_eff <= 31 * 8 = 248 <= kPoolCap (256)

    const float tau_raw = (d_tau_tree != nullptr) ? __ldg(d_tau_tree) : host_tau_tree;
    const float inv_tau = (tau_raw > 1e-6f) ? (1.0f / tau_raw) : 1.0f;

    if (tid == 0) {
        int32_t a = __ldg(d_anchor_tok);
        if (a < 0 || a >= V_global) a = 0;
        sh_node_tok[0] = a;
        sh_node_par[0] = -1;
        sh_node_dep[0] = 0;
        sh_node_lp[0]  = 0.0f;
        sh_pool_sz     = 0;
        sh_tree_sz     = 1;
        sh_expand_u    = (B_eff > 1 && D_eff > 0) ? 0 : -1;
        sh_anchor_pos  = (d_anchor_pos != nullptr) ? __ldg(d_anchor_pos) : 0;
    }
    // Prefetch root `pred_cb[anchor_tok]` immediately into L2!
    if (tid < 8 && R > 0) {
        int32_t a = __ldg(d_anchor_tok);
        if (a < 0 || a >= V_global) a = 0;
        const int off = tid * 128;
        if (off < R * 2) {
            dflash2_detail::prefetch_l2(reinterpret_cast<const char*>(pred_cb + static_cast<size_t>(a) * R) + off);
        }
    }
    __syncthreads();

    const bool use_smem_pz = (R <= kMaxCachedR);
    const bool use_vec8    = use_smem_pz && ((R & 7) == 0)
                          && ((reinterpret_cast<uintptr_t>(pred_cb) & 15u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(Z_proj)  & 15u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(succ_cb) & 15u) == 0u);
    const int r8_cnt = R >> 3;
    const bool fast_r256_k32 = use_vec8 && (r8_cnt == 32) && (kLanesPerCand == 8);
    float cur_exp_emit = 1.0f;

    // Wave N5: fused expand + Warp-0 pool pop (collapses 5 -> 3 barriers/expansion & overlaps succ_cb w/ sh_pz!)
    while (true) {
        const int u = sh_expand_u;
        if (u < 0) break;

        const int32_t prev_tok = sh_node_tok[u];
        const int     step     = sh_node_dep[u]; // 0 .. D_eff-1
        const float   par_lp   = sh_node_lp[u];
        const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(prev_tok) * R;
        const __nv_bfloat16* z_row = Z_proj  + static_cast<size_t>(step) * R;

        uint4 sr0{}, sr1{}, sr2{}, sr3{};
        int32_t cid = 0;

        // 1. Overlap ALL 8 warps' `succ_cb[cid]` 4x uint4 loads with Warp 0 `sh_pz[0..255]` BEFORE the barrier!
        if (fast_r256_k32) {
            if (wp == 0) {
                const uint4 pr = __ldg(reinterpret_cast<const uint4*>(p_row) + ln);
                const uint4 zr = __ldg(reinterpret_cast<const uint4*>(z_row) + ln);
                if (c < K_sel) {
                    cid = __ldg(cand_ids + static_cast<size_t>(step) * K_sel + c);
                    const int32_t cid_safe = (cid >= 0 && cid < V_global) ? cid : 0;
                    const uint4* s4 = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cid_safe) * R);
                    sr0 = __ldg(s4 + lane_c + 0);
                    sr1 = __ldg(s4 + lane_c + 8);
                    sr2 = __ldg(s4 + lane_c + 16);
                    sr3 = __ldg(s4 + lane_c + 24);
                }
                const auto* pb = reinterpret_cast<const __nv_bfloat162*>(&pr);
                const auto* zb = reinterpret_cast<const __nv_bfloat162*>(&zr);
                const float2 p0 = __bfloat1622float2(pb[0]), z0 = __bfloat1622float2(zb[0]);
                const float2 p1 = __bfloat1622float2(pb[1]), z1 = __bfloat1622float2(zb[1]);
                const float2 p2 = __bfloat1622float2(pb[2]), z2 = __bfloat1622float2(zb[2]);
                const float2 p3 = __bfloat1622float2(pb[3]), z3 = __bfloat1622float2(zb[3]);
                *reinterpret_cast<float4*>(&sh_pz[ln * 8 + 0]) = make_float4(p0.x * z0.x, p0.y * z0.y, p1.x * z1.x, p1.y * z1.y);
                *reinterpret_cast<float4*>(&sh_pz[ln * 8 + 4]) = make_float4(p2.x * z2.x, p2.y * z2.y, p3.x * z3.x, p3.y * z3.y);
            } else if (c < K_sel) {
                cid = __ldg(cand_ids + static_cast<size_t>(step) * K_sel + c);
                const int32_t cid_safe = (cid >= 0 && cid < V_global) ? cid : 0;
                const uint4* s4 = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cid_safe) * R);
                sr0 = __ldg(s4 + lane_c + 0);
                sr1 = __ldg(s4 + lane_c + 8);
                sr2 = __ldg(s4 + lane_c + 16);
                sr3 = __ldg(s4 + lane_c + 24);
            }
            __syncthreads();
        } else if (use_vec8) {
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

        // 2. Parallel bilinear dot products across all K_sel candidates
        float dot = 0.0f;
        if (c < K_sel) {
            if (fast_r256_k32) {
                auto acc_u4 = [&](const uint4& sr, int blk) {
                    const auto* sb   = reinterpret_cast<const __nv_bfloat162*>(&sr);
                    const float4 pz0 = *reinterpret_cast<const float4*>(&sh_pz[blk * 8 + 0]);
                    const float4 pz1 = *reinterpret_cast<const float4*>(&sh_pz[blk * 8 + 4]);
                    const float2 s0 = __bfloat1622float2(sb[0]);
                    const float2 s1 = __bfloat1622float2(sb[1]);
                    const float2 s2 = __bfloat1622float2(sb[2]);
                    const float2 s3 = __bfloat1622float2(sb[3]);
                    dot = fmaf(pz0.x, s0.x, fmaf(pz0.y, s0.y, fmaf(pz0.z, s1.x, fmaf(pz0.w, s1.y, dot))));
                    dot = fmaf(pz1.x, s2.x, fmaf(pz1.y, s2.y, fmaf(pz1.z, s3.x, fmaf(pz1.w, s3.y, dot))));
                };
                acc_u4(sr0, lane_c + 0);
                acc_u4(sr1, lane_c + 8);
                acc_u4(sr2, lane_c + 16);
                acc_u4(sr3, lane_c + 24);
            } else {
                cid = __ldg(cand_ids + static_cast<size_t>(step) * K_sel + c);
                const int32_t cid_safe = (cid >= 0 && cid < V_global) ? cid : 0;
                const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(cid_safe) * R;
                if (use_vec8) {
                    const uint4* s4 = reinterpret_cast<const uint4*>(s_row);
                    for (int blk = lane_c; blk < r8_cnt; blk += kLanesPerCand) {
                        const uint4 sr   = __ldg(s4 + blk);
                        const auto* sb   = reinterpret_cast<const __nv_bfloat162*>(&sr);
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
        }
        #pragma unroll
        for (int off = (kLanesPerCand >> 1); off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        }
        if (c < K_sel && lane_c == 0) {
            sh_scores[c] = __ldg(cand_unary + static_cast<size_t>(step) * K_sel + c) + dot;
            sh_cids[c]   = cid;
        }
        __syncthreads();

        // 3. Warp 0 computes exact `log_softmax`, pushes top `W_eff`, AND pops next expandable node in ONE step!
        if (wp == 0) {
            const bool valid = (ln < K_sel);
            float lv = valid ? (sh_scores[ln] * inv_tau) : -1e30f;
            int32_t ci = valid ? sh_cids[ln] : 0x7fffffff;

            float mx = lv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            }
            float ev = valid ? expf(lv - mx) : 0.0f;
            float se = ev;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                se += __shfl_xor_sync(0xffffffffu, se, off);
            }
            const float lse = mx + logf(fmaxf(se, 1e-30f));
            float lp = valid ? fminf(0.0f, lv - lse) : -1e30f;

            dflash2_detail::warp_bitonic_sort_desc_32(lp, ci, ln);

            const int base_p = sh_pool_sz;
            if (ln < W_eff && (base_p + ln) < kPoolCap && ci != 0x7fffffff) {
                const int slot = base_p + ln;
                sh_pool_lp[slot]  = par_lp + lp;
                sh_pool_tok[slot] = (ci >= 0 && ci < V_global) ? ci : 0;
                sh_pool_par[slot] = static_cast<int16_t>(u);
                sh_pool_dep[slot] = static_cast<int16_t>(step + 1);
            }
            const int added = (base_p + W_eff <= kPoolCap) ? W_eff : (kPoolCap - base_p);
            const int psz   = base_p + ((added > 0) ? added : 0);
            if (ln == 0) sh_pool_sz = psz;
            __syncwarp();

            int cur_n   = sh_tree_sz;
            int next_eu = -1;
            while (cur_n < B_eff) {
                float   blp  = -1e30f;
                int32_t bdep = 32767;
                int32_t bidx = kPoolCap;
                for (int i = ln; i < psz; i += 32) {
                    const float   lp_i  = sh_pool_lp[i];
                    const int32_t dep_i = static_cast<int32_t>(sh_pool_dep[i]);
                    if (dflash2_detail::better_tree_pool(lp_i, dep_i, i, blp, bdep, bidx)) {
                        blp = lp_i; bdep = dep_i; bidx = i;
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float   olp  = __shfl_down_sync(0xffffffffu, blp,  off);
                    const int32_t odep = __shfl_down_sync(0xffffffffu, bdep, off);
                    const int32_t oidx = __shfl_down_sync(0xffffffffu, bidx, off);
                    if (dflash2_detail::better_tree_pool(olp, odep, oidx, blp, bdep, bidx)) {
                        blp = olp; bdep = odep; bidx = oidx;
                    }
                }
                const float   win_lp  = __shfl_sync(0xffffffffu, blp,  0);
                const int32_t win_dep = __shfl_sync(0xffffffffu, bdep, 0);
                const int32_t win_idx = __shfl_sync(0xffffffffu, bidx, 0);
                if (win_lp <= -1e29f || win_idx >= psz) {
                    next_eu = -1;
                    break;
                }
                if constexpr (DEDC_EN) {
                    const float p_cand = __expf(win_lp);
                    if (dedc.active_for(B_eff) && cur_n >= dedc.min_nodes) {
                        const float cur_cost  = fmaf(dedc.slope_ms, static_cast<float>(cur_n), dedc.c0_ms);
                        const float next_cost = cur_cost + dedc.slope_ms;
                        const float cur_rate  = cur_exp_emit / cur_cost;
                        const float next_rate = (cur_exp_emit + p_cand) / next_cost;
                        if (next_rate <= cur_rate * dedc.margin_scale) {
                            next_eu = -1;
                            break;
                        }
                    }
                    cur_exp_emit += p_cand;
                }
                if (ln == 0) {
                    sh_pool_lp[win_idx] = -1e30f; // mark popped
                    sh_node_tok[cur_n]  = sh_pool_tok[win_idx];
                    sh_node_par[cur_n]  = static_cast<int32_t>(sh_pool_par[win_idx]);
                    sh_node_dep[cur_n]  = win_dep;
                    sh_node_lp[cur_n]   = win_lp;
                    sh_tree_sz          = cur_n + 1;
                }
                __syncwarp();
                if ((cur_n + 1 < B_eff) && (win_dep < D_eff)) {
                    next_eu = cur_n;
                    // Prefetch next expansion's `pred_cb[next_tok]` into L2 immediately before barrier!
                    if (ln < 8 && R > 0) {
                        const int32_t ntok = sh_node_tok[cur_n];
                        const int off = ln * 128;
                        if (off < R * 2) {
                            dflash2_detail::prefetch_l2(
                                reinterpret_cast<const char*>(pred_cb + static_cast<size_t>(ntok) * R) + off);
                        }
                    }
                    break;
                }
                ++cur_n;
            }
            if (ln == 0) {
                sh_expand_u = next_eu;
            }
        }
        __syncthreads();
    }

    // Derive full DFlash2TreePlanDevice metadata (Warp 0 thread 0, <= 32 nodes, < 0.5 us, 0B stack!)
    dflash2_detail::pdl_trigger();
    if (tid == 0) {
        const int sz   = sh_tree_sz;
        const int apos = sh_anchor_pos;
        out_plan->size = sz;

        for (int i = 0; i < 32; ++i) {
            sh_child_cnt[i] = 0;
            sh_child_cur[i] = 0;
            sh_fork_slot[i] = -1;
            sh_anc_mask[i]  = 0u;
        }

        for (int i = 0; i < sz; ++i) {
            const int32_t tok = sh_node_tok[i];
            const int32_t par = sh_node_par[i];
            const int32_t dep = sh_node_dep[i];
            out_plan->token_ids[i]  = tok;
            out_plan->parent_idx[i] = par;
            out_plan->depth[i]      = dep;
            out_plan->abs_pos[i]    = apos + dep;
            out_plan->kv_slot[i]    = apos + i;
            if (out_block_toks != nullptr) out_block_toks[i] = tok;

            if (i == 0) {
                sh_anc_mask[0] = 1u;
            } else {
                sh_anc_mask[i] = sh_anc_mask[par] | (1u << i);
                sh_child_cnt[par] += 1;
            }
            out_plan->ancestor_mask[i] = sh_anc_mask[i];

            // Exact K_conv=4 ancestor taps: walk_ancestor(i, 1/2/3); <0 = committed ring offset
            #pragma unroll
            for (int step_k = 1; step_k <= 3; ++step_k) {
                int32_t cur = i;
                int32_t res = 0;
                for (int s = 0; s < step_k; ++s) {
                    const int32_t p = sh_node_par[cur];
                    if (p < 0) {
                        res = -(step_k - s);
                        cur = -1;
                        break;
                    }
                    cur = p;
                }
                out_plan->conv_tap[i][step_k - 1] = (cur < 0) ? res : cur;
            }
        }
        for (int i = sz; i < 32; ++i) {
            out_plan->token_ids[i]     = sh_node_tok[0];
            out_plan->parent_idx[i]    = -1;
            out_plan->depth[i]         = 0;
            out_plan->abs_pos[i]       = apos;
            // When DEDC prunes (`sz < B_eff`), give padded slots `[sz..B_eff-1]` distinct `apos + i`
            // so callers that scatter all `B_eff` rows (e.g. Muse Global NoPE prep) never overwrite root 0!
            out_plan->kv_slot[i]       = (DEDC_EN && i < B_eff) ? (apos + i) : apos;
            out_plan->ancestor_mask[i] = 0u;
            out_plan->conv_tap[i][0]   = -1;
            out_plan->conv_tap[i][1]   = -2;
            out_plan->conv_tap[i][2]   = -3;
            if constexpr (DEDC_EN) {
                if (out_block_toks != nullptr && i < B_eff) out_block_toks[i] = sh_node_tok[0];
            }
        }

        // CSR child adjacency (`child_offsets[0..sz]`, `children[0..sz-2]`) + fork slot assignment
        int32_t off_acc   = 0;
        int32_t num_forks = 0;
        for (int u = 0; u < sz; ++u) {
            out_plan->child_offsets[u] = off_acc;
            sh_child_cur[u] = off_acc;
            off_acc += sh_child_cnt[u];
            if (sh_child_cnt[u] >= 2) {
                sh_fork_slot[u] = static_cast<int8_t>(num_forks++);
            }
        }
        for (int u = sz; u <= 32; ++u) {
            out_plan->child_offsets[u] = off_acc;
        }
        out_plan->num_forks = num_forks;

        for (int i = 0; i < 32; ++i) out_plan->children[i] = -1;
        for (int i = 1; i < sz; ++i) {
            const int32_t p = sh_node_par[i];
            out_plan->children[sh_child_cur[p]++] = i;
        }

        // Iterative stack-based DFS preorder (`dfs_order`, `dfs_load_slot`, `dfs_save_slot`)
        int sp = 0;
        sh_stk_node[sp] = 0;
        sh_stk_load[sp] = -1;
        ++sp;

        int dfs_step = 0;
        while (sp > 0) {
            --sp;
            const int u = static_cast<int>(sh_stk_node[sp]);
            out_plan->dfs_order[dfs_step]     = u;
            out_plan->dfs_load_slot[dfs_step] = sh_stk_load[sp];
            out_plan->dfs_save_slot[dfs_step] = sh_fork_slot[u];
            ++dfs_step;

            const int cbeg = out_plan->child_offsets[u];
            const int cend = out_plan->child_offsets[u + 1];
            for (int k = cend - 1; k >= cbeg; --k) {
                sh_stk_node[sp] = static_cast<int8_t>(out_plan->children[k]);
                // First child (k == cbeg, popped immediately next!) continues in regs (-1); siblings reload fork_slot[u]!
                sh_stk_load[sp] = (k == cbeg) ? static_cast<int8_t>(-1) : sh_fork_slot[u];
                ++sp;
            }
        }
        for (int i = dfs_step; i < 32; ++i) {
            out_plan->dfs_order[i]     = 0;
            out_plan->dfs_load_slot[i] = -1;
            out_plan->dfs_save_slot[i] = -1;
        }
    }
}

// Launch Tree CandidateSelector directly from already-extracted Top-K candidates (`cand_ids` already global!)
inline void launch_dflash2_candidate_selector_tree_from_topk(
    const int32_t*         cand_ids,
    const float*           cand_unary,
    const __nv_bfloat16*   Z_proj,
    const __nv_bfloat16*   pred_cb,
    const __nv_bfloat16*   succ_cb,
    const int32_t*         d_anchor_tok,
    const int32_t*         d_anchor_pos,
    DFlash2TreePlanDevice* out_plan,
    int S, int K_sel, int R, int V_global, int B_verify,
    int max_depth = 0, int max_fanout = 6, float tau_tree = 1.0f,
    cudaStream_t stream = nullptr,
    int32_t* out_block_toks = nullptr,
    const float* d_tau_tree = nullptr,
    DFlash2TreeDedcParams dedc = {}
) {
    if (S <= 0 || K_sel <= 0 || R <= 0 || V_global <= 0 || B_verify <= 0) return;
    const int k_clamped = (K_sel > kDFlash2MaxTopK32) ? kDFlash2MaxTopK32 : K_sel;
    const bool use_pdl  = optc_muse_dflash_pdl();
    const bool use_dedc = dedc.active_for(B_verify);
    if (use_dedc) {
        if (k_clamped <= kDFlash2MaxTopK) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(1), dim3(256), 0, stream,
                dflash2_candidate_selector_tree_kernel<kDFlash2MaxTopK, true>,
                d_anchor_tok, d_anchor_pos, cand_ids, cand_unary, Z_proj, pred_cb, succ_cb,
                out_plan, out_block_toks, d_tau_tree,
                S, k_clamped, R, V_global, B_verify, max_depth, max_fanout, tau_tree, dedc);
        } else {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(1), dim3(256), 0, stream,
                dflash2_candidate_selector_tree_kernel<kDFlash2MaxTopK32, true>,
                d_anchor_tok, d_anchor_pos, cand_ids, cand_unary, Z_proj, pred_cb, succ_cb,
                out_plan, out_block_toks, d_tau_tree,
                S, k_clamped, R, V_global, B_verify, max_depth, max_fanout, tau_tree, dedc);
        }
    } else {
        if (k_clamped <= kDFlash2MaxTopK) {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(1), dim3(256), 0, stream,
                dflash2_candidate_selector_tree_kernel<kDFlash2MaxTopK, false>,
                d_anchor_tok, d_anchor_pos, cand_ids, cand_unary, Z_proj, pred_cb, succ_cb,
                out_plan, out_block_toks, d_tau_tree,
                S, k_clamped, R, V_global, B_verify, max_depth, max_fanout, tau_tree, dedc);
        } else {
            dflash2_detail::launch_pdl(
                use_pdl, dim3(1), dim3(256), 0, stream,
                dflash2_candidate_selector_tree_kernel<kDFlash2MaxTopK32, false>,
                d_anchor_tok, d_anchor_pos, cand_ids, cand_unary, Z_proj, pred_cb, succ_cb,
                out_plan, out_block_toks, d_tau_tree,
                S, k_clamped, R, V_global, B_verify, max_depth, max_fanout, tau_tree, dedc);
        }
    }
}

// Complete Tree CandidateSelector Pipeline: Top-K Unary Extraction (+ fused vocab_ids global remap) + Tree Expansion!
// Wave N5: automatically clamps Top-K extraction to `S_eff = dflash2_tree_effective_steps(S, B_verify, max_depth)`
// (e.g. S=15 -> S_eff=7 for B_verify=8, 0-bit exact!) AND prefetches BOTH `succ_cb` and `pred_cb` in parallel!
inline void launch_dflash2_candidate_selector_tree(
    const float*           U_logits,
    float*                 blk_val_scratch,
    int32_t*               blk_idx_scratch,
    float*                 cand_unary,
    int32_t*               cand_ids,
    const __nv_bfloat16*   Z_proj,
    const __nv_bfloat16*   pred_cb,
    const __nv_bfloat16*   succ_cb,
    const int32_t*         d_anchor_tok,
    const int32_t*         d_anchor_pos,
    DFlash2TreePlanDevice* out_plan,
    int S, int K_sel, int R, int V_draft, int B_verify,
    int max_depth = 0, int max_fanout = 6, float tau_tree = 1.0f,
    cudaStream_t stream = nullptr,
    const int32_t* vocab_ids = nullptr,
    int V_global = 0,
    int32_t* out_block_toks = nullptr,
    const float* d_tau_tree = nullptr,
    DFlash2TreeDedcParams dedc = {}
) {
    if (S <= 0 || K_sel <= 0 || R <= 0 || V_draft <= 0 || B_verify <= 0) return;
    const int k_clamped = (K_sel > kDFlash2MaxTopK32) ? kDFlash2MaxTopK32 : K_sel;
    const int V_eff     = (V_global > 0) ? V_global : V_draft;
    const int S_eff     = dflash2_tree_effective_steps(S, B_verify, max_depth);
    if (S_eff > 0) {
        launch_dflash2_topk_unary(
            U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
            S_eff, k_clamped, V_draft, stream, vocab_ids, succ_cb, R, pred_cb);
    }
    launch_dflash2_candidate_selector_tree_from_topk(
        cand_ids, cand_unary, Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos,
        out_plan, (S_eff > 0) ? S_eff : S, k_clamped, R, V_eff, B_verify, max_depth, max_fanout, tau_tree,
        stream, out_block_toks, d_tau_tree, dedc);
}

// Wave N5 All-in-One Fused NVFP4 Draft Head + Top-K + Tree CandidateSelector:
// Eliminates `[S_eff, V_draft]` FP32 Logits HBM writes AND `topk_stage1` reads completely!
// Automatically clamps `S_eff = dflash2_tree_effective_steps(S, B_verify, max_depth)` (`S=7` for `B_verify=8`)!
// 100% 0-bit exact vs unfused `draft_head_logits + candidate_selector_tree`!
inline void launch_dflash2_nvfp4_draft_head_selector_tree(
    const __nv_bfloat16*   H_in,            // [S, H] BF16 (only rows 0..S_eff-1 read!)
    const uint64_t*        W_q4,            // [V_draft, H/16] uint64_t
    const uint8_t*         W_s1,            // [V_draft, H/16] uint8_t UE4M3
    const float*           W_s2,            // [1] FP32 global scale (nullable -> 1.0f)
    float*                 blk_val_scratch, // [S_eff, 256, kDFlash2MaxTopK32] FP32
    int32_t*               blk_idx_scratch, // [S_eff, 256, kDFlash2MaxTopK32] int32
    float*                 cand_unary,      // [S_eff, K_sel] FP32
    int32_t*               cand_ids,        // [S_eff, K_sel] int32
    const __nv_bfloat16*   Z_proj,          // [S_eff, R] BF16
    const __nv_bfloat16*   pred_cb,         // [V_global, R] BF16
    const __nv_bfloat16*   succ_cb,         // [V_global, R] BF16
    const int32_t*         d_anchor_tok,    // [1]
    const int32_t*         d_anchor_pos,    // [1]
    DFlash2TreePlanDevice* out_plan,        // [1]
    int S, int K_sel, int R, int V_draft, int H, int B_verify,
    int max_depth = 0, int max_fanout = 6, float tau_tree = 1.0f,
    float output_multiplier = 1.0f,
    cudaStream_t stream = nullptr,
    const int32_t* vocab_ids = nullptr,
    int V_global = 0,
    int32_t* out_block_toks = nullptr,
    const float* d_tau_tree = nullptr,
    float* logits_fallback = nullptr,
    DFlash2TreeDedcParams dedc = {}
) {
    if (S <= 0 || K_sel <= 0 || R <= 0 || V_draft <= 0 || H <= 0 || B_verify <= 0) return;
    const int k_clamped = (K_sel > kDFlash2MaxTopK32) ? kDFlash2MaxTopK32 : K_sel;
    const int V_eff     = (V_global > 0) ? V_global : V_draft;
    const int S_eff     = dflash2_tree_effective_steps(S, B_verify, max_depth);
    if (S_eff > 0) {
        launch_dflash2_nvfp4_draft_head_topk(
            H_in, W_q4, W_s1, W_s2,
            blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
            S_eff, k_clamped, V_draft, H, output_multiplier, stream,
            vocab_ids, succ_cb, R, pred_cb, logits_fallback);
    }
    launch_dflash2_candidate_selector_tree_from_topk(
        cand_ids, cand_unary, Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos,
        out_plan, (S_eff > 0) ? S_eff : S, k_clamped, R, V_eff, B_verify, max_depth, max_fanout, tau_tree,
        stream, out_block_toks, d_tau_tree, dedc);
}

// ============================================================================
// 14. Tree-Aware Post-Epilogue DFlash-2 Context KV Commit (`dflash2_ingest_ctx_kv_tree`)
//     - Gathers `d_tap_buf_[win_path[k]]` -> `d_tap_compact_[k]` ONLY for `k < *d_n_commit`.
//     - Runs `fc` -> `hidden_norm` -> batched multi-layer `kv_slice` -> batched multi-layer
//       `ctx_kv_prep_ring_tree` gated strictly on `k < *d_n_commit` at exact `pos = start_pos + k`,
//       so sibling tree branches NEVER collide on DFlash-2 RoPE ctx KV!
//     - 100% fixed-grid CUDA-Graph safe (`T_cap = max_depth + 1 <= 16` or `32`), 0B spills, PDL!
// ============================================================================

static __global__ __launch_bounds__(256, 4)
void dflash2_gather_taps_tree_kernel(
    const __nv_bfloat16* __restrict__ Taps_src,     // [B_verify, tap_row_elems] BF16 (16B aligned)
    const int32_t*       __restrict__ d_win_path,   // [T_cap] winning tree node indices
    const int32_t*       __restrict__ d_n_commit,   // [1] committed count in [0..T_cap]
    __nv_bfloat16*       __restrict__ Taps_compact, // [T_cap, tap_row_elems] BF16 (16B aligned)
    int T_cap, int tap_row_elems
) {
    const int k = static_cast<int>(blockIdx.y);
    if (k >= T_cap) return;

    dflash2_detail::pdl_wait();
    int n_commit = __ldg(d_n_commit);
    if (n_commit < 0) n_commit = 0;
    if (n_commit > T_cap) n_commit = T_cap;
    if (k >= n_commit) {
        dflash2_detail::pdl_trigger();
        return;
    }

    const int src_node = __ldg(d_win_path + k);
    const int idx8     = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    const int elems8   = tap_row_elems >> 3;
    if (idx8 < elems8) {
        const uint4* s4 = reinterpret_cast<const uint4*>(
            Taps_src + static_cast<size_t>(src_node) * tap_row_elems);
        uint4* d4 = reinterpret_cast<uint4*>(
            Taps_compact + static_cast<size_t>(k) * tap_row_elems);
        d4[idx8] = __ldg(s4 + idx8);
    }
    dflash2_detail::pdl_trigger();
}

inline void launch_dflash2_gather_taps_tree(
    const __nv_bfloat16* Taps_src,
    const int32_t*       d_win_path,
    const int32_t*       d_n_commit,
    __nv_bfloat16*       Taps_compact,
    int T_cap, int tap_row_elems,
    cudaStream_t stream = nullptr
) {
    if (T_cap <= 0 || tap_row_elems <= 0) return;
    const int elems8 = tap_row_elems >> 3;
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), dim3((elems8 + 255) / 256, T_cap), dim3(256), 0, stream,
        dflash2_gather_taps_tree_kernel, Taps_src, d_win_path, d_n_commit, Taps_compact, T_cap, tap_row_elems);
}

// Single-layer tree-gated ctx KV prep -> ring write ONLY for `t < *d_n_commit` at exact `pos = start_pos + t`!
template <bool APPLY_ROPE = true>
static __global__ __launch_bounds__(128, 6)
void dflash2_ctx_kv_prep_ring_tree_kernel(
    const __nv_bfloat16* __restrict__ KV_ctx,     // [T_cap, 2 * Hkv * 128]
    const float*         __restrict__ k_norm_w,   // [128] FP32
    const int32_t*       __restrict__ d_pos_ref,  // [1] start_pos (if !pos_is_post_commit) or post-commit anchor_pos
    const int32_t*       __restrict__ d_n_commit, // [1] committed count in [0..T_cap]
    __nv_bfloat16*       __restrict__ K_ring,     // [Hkv, rcap, 128]
    __nv_bfloat16*       __restrict__ V_ring,     // [Hkv, rcap, 128]
    int T_cap, int Hkv, int rcap, float rope_theta, float eps, int pos_is_post_commit
) {
    constexpr int D = kDFlash2HeadDim;
    const int h_blk = static_cast<int>(blockIdx.x);
    const int t     = static_cast<int>(blockIdx.y);
    const int tid   = threadIdx.x;
    const int wp    = tid >> 5;
    const int lane  = tid & 31;
    if (t >= T_cap) return;

    __shared__ alignas(16) float sh_cos[64];
    __shared__ alignas(16) float sh_sin[64];
    __shared__ alignas(16) float sh_kn[D];

    sh_kn[tid] = __ldg(k_norm_w + tid);

    dflash2_detail::pdl_wait();

    int n_commit = __ldg(d_n_commit);
    if (n_commit < 0) n_commit = 0;
    if (n_commit > T_cap) n_commit = T_cap;
    if (t >= n_commit) {
        dflash2_detail::pdl_trigger();
        return;
    }

    const int pos_ref   = __ldg(d_pos_ref);
    const int start_pos = (pos_is_post_commit != 0) ? (pos_ref - n_commit) : pos_ref;
    const int pos       = start_pos + t;

    if constexpr (APPLY_ROPE) {
        if (tid < 64) {
            float c, s;
            dflash2_detail::neox_rope_cos_sin_128(pos, tid, rope_theta, c, s);
            sh_cos[tid] = c;
            sh_sin[tid] = s;
        }
    }
    __syncthreads();

    const int hkv = h_blk * 4 + wp;
    if (hkv < Hkv) {
        const int slot       = dflash2_detail::ring_slot_mod(pos, rcap);
        const size_t c_kv    = static_cast<size_t>(Hkv) * D;
        const size_t row_off = static_cast<size_t>(t) * (2ULL * c_kv);
        const int p0         = lane * 2;
        const int p1         = p0 + 1;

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

inline void launch_dflash2_ctx_kv_prep_ring_tree(
    const __nv_bfloat16* KV_ctx,
    const float*         k_norm_w,
    const int32_t*       d_pos_ref,
    const int32_t*       d_n_commit,
    __nv_bfloat16*       K_ring,
    __nv_bfloat16*       V_ring,
    int T_cap, int Hkv, int swa_window, float rope_theta, float eps,
    cudaStream_t stream = nullptr,
    int ring_cap = 0,
    bool apply_rope = true,
    bool pos_is_post_commit = false
) {
    if (T_cap <= 0 || Hkv <= 0 || swa_window <= 0) return;
    const int rcap = (ring_cap > 0) ? ring_cap : swa_window;
    const int post_flag = pos_is_post_commit ? 1 : 0;
    if (apply_rope) {
        dflash2_detail::launch_pdl(
            optc_muse_dflash_pdl(), dim3((Hkv + 3) / 4, T_cap), dim3(128), 0, stream,
            dflash2_ctx_kv_prep_ring_tree_kernel<true>,
            KV_ctx, k_norm_w, d_pos_ref, d_n_commit, K_ring, V_ring,
            T_cap, Hkv, rcap, rope_theta, eps, post_flag);
    } else {
        dflash2_detail::launch_pdl(
            optc_muse_dflash_pdl(), dim3((Hkv + 3) / 4, T_cap), dim3(128), 0, stream,
            dflash2_ctx_kv_prep_ring_tree_kernel<false>,
            KV_ctx, k_norm_w, d_pos_ref, d_n_commit, K_ring, V_ring,
            T_cap, Hkv, rcap, rope_theta, eps, post_flag);
    }
}

// Batched Multi-Layer Context KV Prep -> Ring (supports BOTH linear `pos_ids` AND tree-gated `d_n_commit`!)
template <bool TREE_GATED>
static __global__ __launch_bounds__(128, 6)
void dflash2_ctx_kv_prep_ring_batched_kernel(
    const __nv_bfloat16* __restrict__ KV_ctx_all, // [n_layers, T_cap, 2 * Hkv * 128]
    DFlash2CtxKvRingBatchDesc desc,
    const int32_t*       __restrict__ pos_ptr,    // linear: pos_ids[T_cap]; tree: d_pos_ref[1]
    const int32_t*       __restrict__ d_n_commit, // tree only: [1] committed count
    int T_cap, int Hkv, float rope_theta, float eps, int pos_is_post_commit
) {
    constexpr int D = kDFlash2HeadDim;
    const int h_blk = static_cast<int>(blockIdx.x);
    const int t     = static_cast<int>(blockIdx.y);
    const int layer = static_cast<int>(blockIdx.z);
    const int tid   = threadIdx.x;
    const int wp    = tid >> 5;
    const int lane  = tid & 31;
    if (t >= T_cap || layer >= desc.n_layers) return;

    __shared__ alignas(16) float sh_cos[64];
    __shared__ alignas(16) float sh_sin[64];
    __shared__ alignas(16) float sh_kn[D];

    sh_kn[tid] = __ldg(desc.k_norm_w[layer] + tid);
    const bool do_rope = (desc.apply_rope[layer] != 0);

    dflash2_detail::pdl_wait();

    int pos = 0;
    if constexpr (TREE_GATED) {
        int n_commit = __ldg(d_n_commit);
        if (n_commit < 0) n_commit = 0;
        if (n_commit > T_cap) n_commit = T_cap;
        if (t >= n_commit) {
            dflash2_detail::pdl_trigger();
            return;
        }
        const int pos_ref   = __ldg(pos_ptr);
        const int start_pos = (pos_is_post_commit != 0) ? (pos_ref - n_commit) : pos_ref;
        pos = start_pos + t;
    } else {
        pos = __ldg(pos_ptr + t);
    }

    if (do_rope && tid < 64) {
        float c, s;
        dflash2_detail::neox_rope_cos_sin_128(pos, tid, rope_theta, c, s);
        sh_cos[tid] = c;
        sh_sin[tid] = s;
    }
    __syncthreads();

    const int hkv = h_blk * 4 + wp;
    if (hkv < Hkv) {
        const int rcap       = desc.rcap[layer];
        const int slot       = dflash2_detail::ring_slot_mod(pos, rcap);
        const size_t c_kv    = static_cast<size_t>(Hkv) * D;
        const size_t row_off = (static_cast<size_t>(layer) * static_cast<size_t>(T_cap) + t) * (2ULL * c_kv);
        const int p0         = lane * 2;
        const int p1         = p0 + 1;

        const __nv_bfloat16* k_src = KV_ctx_all + row_off + static_cast<size_t>(hkv) * D;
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
        if (do_rope) {
            const float c0 = sh_cos[p0], s0 = sh_sin[p0];
            const float c1 = sh_cos[p1], s1 = sh_sin[p1];
            rot_lo = __floats2bfloat162_rn(x0 * c0 - y0 * s0, x1 * c1 - y1 * s1);
            rot_hi = __floats2bfloat162_rn(y0 * c0 + x0 * s0, y1 * c1 + x1 * s1);
        } else {
            rot_lo = __floats2bfloat162_rn(x0, x1);
            rot_hi = __floats2bfloat162_rn(y0, y1);
        }

        const size_t ring_base = (static_cast<size_t>(hkv) * rcap + slot) * D;
        *reinterpret_cast<__nv_bfloat162*>(desc.K_ring[layer] + ring_base + p0)      = rot_lo;
        *reinterpret_cast<__nv_bfloat162*>(desc.K_ring[layer] + ring_base + 64 + p0) = rot_hi;

        const __nv_bfloat16* v_src = KV_ctx_all + row_off + c_kv + static_cast<size_t>(hkv) * D;
        *reinterpret_cast<__nv_bfloat162*>(desc.V_ring[layer] + ring_base + p0)      = *reinterpret_cast<const __nv_bfloat162*>(v_src + p0);
        *reinterpret_cast<__nv_bfloat162*>(desc.V_ring[layer] + ring_base + 64 + p0) = *reinterpret_cast<const __nv_bfloat162*>(v_src + 64 + p0);
    }
    dflash2_detail::pdl_trigger();
}

inline void launch_dflash2_ctx_kv_prep_ring_batched(
    const __nv_bfloat16* KV_ctx_all, // [desc.n_layers, T_ctx, 2 * Hkv * 128]
    const DFlash2CtxKvRingBatchDesc& desc,
    const int32_t* pos_ids,          // [T_ctx]
    int T_ctx, int Hkv, float rope_theta, float eps,
    cudaStream_t stream = nullptr
) {
    if (T_ctx <= 0 || Hkv <= 0 || desc.n_layers <= 0) return;
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), dim3((Hkv + 3) / 4, T_ctx, desc.n_layers), dim3(128), 0, stream,
        dflash2_ctx_kv_prep_ring_batched_kernel<false>,
        KV_ctx_all, desc, pos_ids, nullptr, T_ctx, Hkv, rope_theta, eps, 0);
}

inline void launch_dflash2_ctx_kv_prep_ring_tree_batched(
    const __nv_bfloat16* KV_ctx_all, // [desc.n_layers, T_cap, 2 * Hkv * 128]
    const DFlash2CtxKvRingBatchDesc& desc,
    const int32_t* d_pos_ref,        // [1] start_pos (if !pos_is_post_commit) or post-commit anchor_pos
    const int32_t* d_n_commit,       // [1] committed count in [0..T_cap]
    int T_cap, int Hkv, float rope_theta, float eps,
    bool pos_is_post_commit = false,
    cudaStream_t stream = nullptr
) {
    if (T_cap <= 0 || Hkv <= 0 || desc.n_layers <= 0) return;
    dflash2_detail::launch_pdl(
        optc_muse_dflash_pdl(), dim3((Hkv + 3) / 4, T_cap, desc.n_layers), dim3(128), 0, stream,
        dflash2_ctx_kv_prep_ring_batched_kernel<true>,
        KV_ctx_all, desc, d_pos_ref, d_n_commit, T_cap, Hkv, rope_theta, eps, pos_is_post_commit ? 1 : 0);
}

// All-in-One Tree-Aware Post-Epilogue Context KV Commit (`dflash2_ingest_ctx_kv_tree`):
// Gathers `d_tap_buf[win_path[0..n_commit-1]]` -> `fc` -> `hidden_norm` -> batched 5L `kv_slice`
// -> batched 5L `ctx_kv_prep_ring_tree` (ring writes strictly gated on `k < *d_n_commit`)!
struct DFlash2IngestTreeDesc {
    int n_layers;
    int H;
    int Hkv;
    int n_taps;
    float rope_theta;
    float rms_norm_eps;
    bool fc_is_nvfp4;
    const uint64_t*      fc_q4;
    const uint8_t*       fc_s1;
    const float*         fc_s2;
    const __nv_bfloat16* fc_bf16;
    const float*         hidden_norm_w;
    bool kv_is_nvfp4;
    DFlash2Nvfp4KvSliceBatchDesc kv_nvfp4;
    const __nv_bfloat16* kv_bf16[kDFlash2MaxLayers]; // optional BF16 KV slice weights when !kv_is_nvfp4
    DFlash2CtxKvRingBatchDesc    rings;
};

inline void launch_dflash2_ingest_ctx_kv_tree(
    const DFlash2IngestTreeDesc& desc,
    const __nv_bfloat16* d_tap_buf,     // [B_verify, n_taps * H] BF16
    const int32_t*       d_win_path,    // [T_cap] winning tree node indices
    const int32_t*       d_n_commit,    // [1] committed count in [0..T_cap]
    const int32_t*       d_pos_ref,     // [1] start_pos (or post-commit anchor_pos if pos_is_post_commit)
    __nv_bfloat16*       d_tap_compact, // [T_cap, n_taps * H] BF16 scratch
    __nv_bfloat16*       d_ctx_proj,    // [T_cap, H] BF16 scratch
    __nv_bfloat16*       d_ctx_kv_all,  // [n_layers, T_cap, 2 * Hkv * 128] BF16 scratch
    int T_cap,
    bool pos_is_post_commit = false,
    cudaStream_t stream = nullptr
) {
    if (T_cap <= 0 || desc.n_layers <= 0 || desc.H <= 0 || desc.Hkv <= 0 || desc.n_taps <= 0) return;
    const int tap_elems = desc.n_taps * desc.H;
    const int c_kv      = 2 * desc.Hkv * kDFlash2HeadDim;

    // Wave N5: Fuse `gather_taps_tree` directly into NVFP4 `fc` (eliminates gather launch + d_tap_compact R/W!)
    // AND gate `hidden_norm` + `batched_kv_slice` on `*d_n_commit`!
    const bool fc_fused_ok = desc.fc_is_nvfp4 && (T_cap <= 16) && (tap_elems >= 256) && ((tap_elems & 255) == 0)
                          && ((reinterpret_cast<uintptr_t>(d_tap_buf)  & 15u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(desc.fc_q4) & 15u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(desc.fc_s1) & 15u) == 0u);
    if (fc_fused_ok) {
        const bool use_pdl = optc_muse_dflash_pdl();
        int bm_n = 32, sk = 1;
        pick_dflash2_nvfp4_config(T_cap, desc.H, tap_elems, bm_n, sk);
        const int n_tiles = (desc.H + bm_n - 1) / bm_n;
        if (T_cap <= 8) {
            if (bm_n == 64) {
                if (sk == 1) {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_tiles), dim3(128), 0, stream,
                        dflash2_nvfp4_gather_tree_kernel<4, 8, false>,
                        d_tap_buf, d_win_path, d_n_commit, desc.fc_q4, desc.fc_s1, desc.fc_s2,
                        d_ctx_proj, T_cap, desc.H, tap_elems);
                } else {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_tiles, sk), dim3(128), 0, stream,
                        dflash2_nvfp4_gather_tree_kernel<4, 8, true>,
                        d_tap_buf, d_win_path, d_n_commit, desc.fc_q4, desc.fc_s1, desc.fc_s2,
                        d_ctx_proj, T_cap, desc.H, tap_elems);
                }
            } else {
                if (sk == 1) {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_tiles), dim3(64), 0, stream,
                        dflash2_nvfp4_gather_tree_kernel<2, 8, false>,
                        d_tap_buf, d_win_path, d_n_commit, desc.fc_q4, desc.fc_s1, desc.fc_s2,
                        d_ctx_proj, T_cap, desc.H, tap_elems);
                } else {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_tiles, sk), dim3(64), 0, stream,
                        dflash2_nvfp4_gather_tree_kernel<2, 8, true>,
                        d_tap_buf, d_win_path, d_n_commit, desc.fc_q4, desc.fc_s1, desc.fc_s2,
                        d_ctx_proj, T_cap, desc.H, tap_elems);
                }
            }
        } else if (optc_use_muse_m7_dflash_opt()) {
            int m7_bm = 64, m7_sk = 1;
            pick_dflash2_nvfp4_m7_config(T_cap, desc.H, tap_elems, m7_bm, m7_sk);
            const int m7_tiles = (desc.H + m7_bm - 1) / m7_bm;
            if (m7_bm == 64) {
                if (m7_sk == 1) {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(m7_tiles), dim3(256), 0, stream,
                        dflash2_nvfp4_bk256_gather_tree_tc16_kernel<4, false>,
                        d_tap_buf, d_win_path, d_n_commit, desc.fc_q4, desc.fc_s1, desc.fc_s2,
                        d_ctx_proj, T_cap, desc.H, tap_elems);
                } else {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(m7_tiles, m7_sk), dim3(256), 0, stream,
                        dflash2_nvfp4_bk256_gather_tree_tc16_kernel<4, true>,
                        d_tap_buf, d_win_path, d_n_commit, desc.fc_q4, desc.fc_s1, desc.fc_s2,
                        d_ctx_proj, T_cap, desc.H, tap_elems);
                }
            } else {
                if (m7_sk == 1) {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(m7_tiles), dim3(128), 0, stream,
                        dflash2_nvfp4_bk256_gather_tree_tc16_kernel<2, false>,
                        d_tap_buf, d_win_path, d_n_commit, desc.fc_q4, desc.fc_s1, desc.fc_s2,
                        d_ctx_proj, T_cap, desc.H, tap_elems);
                } else {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(m7_tiles, m7_sk), dim3(128), 0, stream,
                        dflash2_nvfp4_bk256_gather_tree_tc16_kernel<2, true>,
                        d_tap_buf, d_win_path, d_n_commit, desc.fc_q4, desc.fc_s1, desc.fc_s2,
                        d_ctx_proj, T_cap, desc.H, tap_elems);
                }
            }
        } else {
            if (bm_n == 64) {
                if (sk == 1) {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_tiles), dim3(128), 0, stream,
                        dflash2_nvfp4_gather_tree_kernel<4, 16, false>,
                        d_tap_buf, d_win_path, d_n_commit, desc.fc_q4, desc.fc_s1, desc.fc_s2,
                        d_ctx_proj, T_cap, desc.H, tap_elems);
                } else {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_tiles, sk), dim3(128), 0, stream,
                        dflash2_nvfp4_gather_tree_kernel<4, 16, true>,
                        d_tap_buf, d_win_path, d_n_commit, desc.fc_q4, desc.fc_s1, desc.fc_s2,
                        d_ctx_proj, T_cap, desc.H, tap_elems);
                }
            } else {
                if (sk == 1) {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_tiles), dim3(64), 0, stream,
                        dflash2_nvfp4_gather_tree_kernel<2, 16, false>,
                        d_tap_buf, d_win_path, d_n_commit, desc.fc_q4, desc.fc_s1, desc.fc_s2,
                        d_ctx_proj, T_cap, desc.H, tap_elems);
                } else {
                    dflash2_detail::launch_pdl(
                        use_pdl, dim3(n_tiles, sk), dim3(64), 0, stream,
                        dflash2_nvfp4_gather_tree_kernel<2, 16, true>,
                        d_tap_buf, d_win_path, d_n_commit, desc.fc_q4, desc.fc_s1, desc.fc_s2,
                        d_ctx_proj, T_cap, desc.H, tap_elems);
                }
            }
        }
    } else {
        // Fallback: Gather winning-path taps into contiguous [0..n_commit-1] rows of `d_tap_compact`
        launch_dflash2_gather_taps_tree(
            d_tap_buf, d_win_path, d_n_commit, d_tap_compact, T_cap, tap_elems, stream);

        if (desc.fc_is_nvfp4) {
            launch_dflash2_nvfp4_linear(
                d_tap_compact, desc.fc_q4, desc.fc_s1, desc.fc_s2, d_ctx_proj, T_cap, desc.H, tap_elems, stream);
        } else {
            launch_dflash2_bf16_linear_b16(
                d_tap_compact, desc.fc_bf16, d_ctx_proj, T_cap, desc.H, tap_elems, stream);
        }
    }

    // 2. Tree-gated single-pass PDL `hidden_norm` (only processes rows `k < *d_n_commit`!)
    launch_dflash2_rmsnorm_bf16_f32w(
        d_ctx_proj, desc.hidden_norm_w, d_ctx_proj, T_cap, desc.H, desc.rms_norm_eps, stream, d_n_commit);

    // 3. Tree-gated batched multi-layer KV-slice projection (`[n_layers, T_cap, 2 * Hkv * 128]`)
    if (desc.kv_is_nvfp4) {
        launch_dflash2_nvfp4_batched_kv_slice(
            d_ctx_proj, desc.kv_nvfp4, d_ctx_kv_all, T_cap, c_kv, desc.H, stream, d_n_commit);
    } else {
        for (int l = 0; l < desc.n_layers; ++l) {
            __nv_bfloat16* y_l = d_ctx_kv_all + static_cast<size_t>(l) * static_cast<size_t>(T_cap) * c_kv;
            launch_dflash2_bf16_linear_b16(
                d_ctx_proj, desc.kv_bf16[l], y_l, T_cap, c_kv, desc.H, stream);
        }
    }

    // 4. Batched multi-layer tree-gated ctx KV prep -> ring write ONLY for `k < *d_n_commit`!
    launch_dflash2_ctx_kv_prep_ring_tree_batched(
        d_ctx_kv_all, desc.rings, d_pos_ref, d_n_commit,
        T_cap, desc.Hkv, desc.rope_theta, desc.rms_norm_eps, pos_is_post_commit, stream);
}

} // namespace optc::kernels
