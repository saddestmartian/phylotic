#pragma once
// Blackwell sm_120a DFlash-2 Speculative Drafter Kernels (`kernels/dflash2_drafter.cuh`)
// Implements the exact Muse-Glimmer-1.5-30B-assistant (DFlash-2, B=16) block-diffusion drafter:
//   1. `launch_dflash2_copy_tap_slot`: packs target post-layer residuals into contiguous `[T, N_taps * H]`.
//   2. `launch_dflash2_ctx_kv_prep_ring`: weighted standard-`w` K-Norm (`eps=1e-5`) + NeoX half-split RoPE
//      (FP64 phase reduction, `theta=500000`) -> draft SWA-W BF16 ring buffer.
//   3. `launch_dflash2_bf16_linear_b16`: shared-W BF16 linear for `B <= 16` (`kernel_projection` &
//      `hidden_projection`), reading W once across the entire draft block (16x lower HBM traffic).
//   4. `launch_dflash2_grouped_conv_apply`: exact 2-tap grouped dynamic causal conv (`prepare` side=0,
//      `finish` side=1): `tap=0` = current `b`, `tap=1` = previous `b-1` (0 at `b == 0`).
//   5. `launch_dflash2_qkv_prep_block`: weighted standard-`w` QK-Norm (`eps=1e-5`) + NeoX half-split RoPE
//      for draft block positions `[anchor_pos .. anchor_pos + B - 1]`.
//   6. `launch_dflash2_noncausal_swa_attn`: exact non-causal (`is_causal=false`) SWA-W attention over
//      `[cached_ctx_KV (pos < anchor_pos), draft_block_KV (0..B-1)]` with `scale = 1/sqrt(128)` (NO 3.87, NO gate).
//   7. `launch_dflash2_add_residual_bf16`: fused `H += X` in BF16 (FP32 accumulation).
//   8. `launch_dflash2_candidate_selector`: 0B-stack exact top-K (`K <= 16`) unary extraction from raw
//      `lm_head` logits (`scale=1.0`, NO softcap) + single-launch bilinear path walk
//      `edge[s, p, c] = unary[s, c] + sum_r(pred_cb[prev, r] * z[s, r] * succ_cb[cand, r])`.
//
// Invariants:
//   - ZERO edits to Qwen4 kernels or existing headers.
//   - ALL non-template `__global__` kernels are `static __global__` (zero LNK2005 in multi-TU `-rdc=false` builds).
//   - ALL kernels: 0B register spills, 0B stack frame, 0B lmem, <= 48 KiB SMEM, 10x CUDA Graph diff_bits == 0.

#include "nvfp4_dense_gemm.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace optc::kernels {

static constexpr int kDFlash2HeadDim       = 128;
static constexpr int kDFlash2MaxBlockSize  = 16;
static constexpr int kDFlash2MaxTopK       = 16;
static constexpr int kDFlash2TopKBlocks    = 256;

// Lever M1-3 (`OPTC_MUSE_DFLASH_LIN_TC`, default ON): Blackwell m16n8k16 BF16 TC kernel
// for DFlash-2 small-batch (`T <= 16`) BF16 linears (`kernel_projection` & `hidden_projection`).
inline bool optc_muse_dflash_lin_tc() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_DFLASH_LIN_TC");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

namespace dflash2_detail {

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

__device__ __forceinline__ void neox_rope_cos_sin_128(
    int pos, int half_d, float rope_theta, float& out_c, float& out_s
) {
    // FP64 phase reduction via floor() + sincosf() -> sub-ULP RoPE accuracy out to 1M context AND 0B stack frame!
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    const double inv_freq = exp(-log(static_cast<double>(rope_theta)) * (static_cast<double>(2 * half_d) * (1.0 / 128.0)));
    const double cycles   = static_cast<double>(pos) * inv_freq * kInvTwoPi;
    const float  ang      = static_cast<float>((cycles - floor(cycles)) * kTwoPi);
    sincosf(ang, &out_s, &out_c);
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
    const int t = blockIdx.y;
    const int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int h8 = H >> 3;
    if (t >= T || idx8 >= h8) return;

    const uint4* src4 = reinterpret_cast<const uint4*>(H_src + static_cast<size_t>(t) * H);
    uint4* dst4 = reinterpret_cast<uint4*>(
        Taps_dst + (static_cast<size_t>(t) * n_taps + tap_slot) * H);
    dst4[idx8] = src4[idx8];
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
    dflash2_copy_tap_slot_kernel<<<grid, 256, 0, stream>>>(H_src, Taps_dst, T, H, tap_slot, n_taps);
}

// ============================================================================
// 2. Context KV Prep -> Weighted Standard-`w` K-Norm + NeoX RoPE -> Draft SWA-W Ring Buffer
//    Input `KV_ctx`: [T_ctx, 2 * Hkv * 128] BF16 (contiguous `[K, V]` from `qkv` K/V rows)
// ============================================================================
static __global__ __launch_bounds__(128, 8)
void dflash2_ctx_kv_prep_ring_kernel(
    const __nv_bfloat16* __restrict__ KV_ctx,    // [T_ctx, 2 * Hkv * 128]
    const float*         __restrict__ k_norm_w,  // [128] FP32 (standard `w`, NO +1.0!)
    const int32_t*       __restrict__ pos_ids,   // [T_ctx]
    __nv_bfloat16*       __restrict__ K_ring,    // [Hkv, swa_window, 128]
    __nv_bfloat16*       __restrict__ V_ring,    // [Hkv, swa_window, 128]
    int T_ctx, int Hkv, int swa_window, float rope_theta, float eps
) {
    const int hkv = blockIdx.x;
    const int t   = blockIdx.y;
    const int d   = threadIdx.x; // 0..127
    if (t >= T_ctx || hkv >= Hkv) return;

    const int pos = pos_ids[t];
    const int slot = pos % swa_window;
    const size_t c_kv = static_cast<size_t>(Hkv) * kDFlash2HeadDim;
    const size_t row_off = static_cast<size_t>(t) * (2ULL * c_kv);

    const float kv_val = __bfloat162float(KV_ctx[row_off + static_cast<size_t>(hkv) * kDFlash2HeadDim + d]);
    float ss = kv_val * kv_val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    __shared__ float sh_warp[4];
    __shared__ float sh_k[128];
    const int wp = d >> 5;
    const int ln = d & 31;
    if (ln == 0) sh_warp[wp] = ss;
    __syncthreads();
    const float tot_ss = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3];
    const float inv_rms = rsqrtf(tot_ss * (1.0f / 128.0f) + eps);
    sh_k[d] = kv_val * inv_rms * k_norm_w[d];
    __syncthreads();

    const int half_d = d & 63;
    float c, s;
    dflash2_detail::neox_rope_cos_sin_128(pos, half_d, rope_theta, c, s);
    const float x0 = sh_k[half_d];
    const float x1 = sh_k[half_d + 64];
    const float k_rot = (d < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);

    const size_t ring_off = (static_cast<size_t>(hkv) * swa_window + slot) * kDFlash2HeadDim + d;
    K_ring[ring_off] = __float2bfloat16(k_rot);
    V_ring[ring_off] = KV_ctx[row_off + c_kv + static_cast<size_t>(hkv) * kDFlash2HeadDim + d];
}

inline void launch_dflash2_ctx_kv_prep_ring(
    const __nv_bfloat16* KV_ctx,
    const float*         k_norm_w,
    const int32_t*       pos_ids,
    __nv_bfloat16*       K_ring,
    __nv_bfloat16*       V_ring,
    int T_ctx, int Hkv, int swa_window, float rope_theta, float eps,
    cudaStream_t stream = nullptr
) {
    if (T_ctx <= 0 || Hkv <= 0 || swa_window <= 0) return;
    // Clamp to trailing min(T_ctx, swa_window) tokens so distinct CTAs never race on the same ring slot!
    const int n_eff  = (T_ctx > swa_window) ? swa_window : T_ctx;
    const int t_skip = T_ctx - n_eff;
    const size_t kv_row_elems = 2ULL * static_cast<size_t>(Hkv) * kDFlash2HeadDim;
    dflash2_ctx_kv_prep_ring_kernel<<<dim3(Hkv, n_eff), 128, 0, stream>>>(
        KV_ctx + static_cast<size_t>(t_skip) * kv_row_elems,
        k_norm_w,
        pos_ids + t_skip,
        K_ring, V_ring, n_eff, Hkv, swa_window, rope_theta, eps);
}

// ============================================================================
// 3. Shared-W BF16 Linear for Small Batches (`T <= 16`): `Y[T, N] = X[T, K] @ W[N, K]^T`
//    Reads `W[n, k]` ONCE per output row across all `T <= 16` tokens (`kernel_projection` &
//    `hidden_projection` -> 16x lower HBM bandwidth, 0B stack frame via compile-time TILE_T!).
// ============================================================================
template <int TILE_T>
__global__ __launch_bounds__(128, 4)
void dflash2_bf16_linear_small_t_kernel(
    const __nv_bfloat16* __restrict__ X, // [T, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    __nv_bfloat16*       __restrict__ Y, // [T, N]
    int T, int N, int K
) {
    const int wp   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wp;
    if (row >= N) return;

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
}

// ============================================================================
// 3b. Lever M1-3 (`OPTC_MUSE_DFLASH_LIN_TC`): Blackwell `m16n8k16` BF16 Tensor Core
//     Linear for Small Batches (`T <= 16`, `K % 16 == 0`): `Y[T, N] = X[T, K] @ W[N, K]^T`
//     - 8 warps/CTA (256 threads), `BN = 8` rows/CTA -> 208 CTAs for `N=1664` on RTX 5090.
//     - Each warp owns its own `BK = 64` K-slice: ONE coalesced 256-bit `LDG.256`
//       (`L1::no_allocate.L2::evict_first.L2::256B`) on `W` (1024 B/warp) overlapped with
//       bank-conflict-free SMEM staging of L2-hot `X[16, 68]` -> ZERO `__syncthreads()` in K-loop!
//     - Exact bijective K-permutation matches `LDG.256` layout directly to `b0..b7` with ZERO shuffles.
//     - Deterministic ascending-order 8-warp epilogue merge -> 10x CUDA Graph `diff_bits == 0`.
//     - Static SMEM: 17,408 B (`<= 48 KiB`), 0B spills, 0B stack frame, 0B lmem.
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void dflash2_bf16_linear_tc_b16_kernel(
    const __nv_bfloat16* __restrict__ X, // [T, K] (16B aligned)
    const __nv_bfloat16* __restrict__ W, // [N, K] (32B aligned, K % 16 == 0)
    __nv_bfloat16*       __restrict__ Y, // [T, N]
    int T, int N, int K
) {
    constexpr int kNumWarps = 8;
    constexpr int kRowStride = 68; // 64 + 4 BF16 (136 B) -> 0 bank conflicts for LDS.64!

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
        alignas(16) __nv_bfloat16 x[kNumWarps][16][kRowStride]; // 17,408 B
        alignas(16) float         red[kNumWarps][128];          // 4,096 B (aliased!)
    } sh;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int x_col_u4   = lane & 7;  // 0..7 -> cols 0, 8, ..., 56
    const int x_row_base = lane >> 3; // 0..3
    const int k_full_end = K & ~63;

    // Main K-loop: 8 decoupled warps, stride = 512 K-elements, ZERO __syncthreads()!
    for (int k_warp = wp * 64; k_warp < k_full_end; k_warp += kNumWarps * 64) {
        // 1. Issue LDG.256 for W FIRST to overlap HBM latency with L2-hot X SMEM staging!
        const dflash2_detail::u32x8_t wv = dflash2_detail::ldg256_evict_first(
            w_row + k_warp + t4 * 16);

        // 2. Stage X[0..T-1, k_warp .. k_warp+63] into warp's private sh.x[wp][0..15][0..63]
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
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

        // 3. 4x m16n8k16 BF16 MMAs using exact bijective K-order (LDS.64 on sh.x, zero shuffles!)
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
        }
    }

    // Deterministic ascending-order 8-warp reduction in aliased SMEM (`sh.red`)
    __syncthreads();
    sh.red[wp][g * 8 + t4 * 2 + 0]       = d0;
    sh.red[wp][g * 8 + t4 * 2 + 1]       = d1;
    sh.red[wp][(g + 8) * 8 + t4 * 2 + 0] = d2;
    sh.red[wp][(g + 8) * 8 + t4 * 2 + 1] = d3;
    __syncthreads();

    if (tid < 128) {
        const int m     = tid >> 3; // 0..15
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
    if (optc_muse_dflash_lin_tc() && T <= 16 && (K & 15) == 0 &&
        ((reinterpret_cast<uintptr_t>(W) & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u)) {
        const int blocks = (N + 7) / 8;
        dflash2_bf16_linear_tc_b16_kernel<<<blocks, 256, 0, stream>>>(X, W, Y, T, N, K);
        return;
    }
    if ((K & 1) == 0 && T <= 16) {
        const int blocks = (N + 3) / 4;
        if (T <= 4) {
            dflash2_bf16_linear_small_t_kernel<4><<<blocks, 128, 0, stream>>>(X, W, Y, T, N, K);
        } else if (T <= 8) {
            dflash2_bf16_linear_small_t_kernel<8><<<blocks, 128, 0, stream>>>(X, W, Y, T, N, K);
        } else {
            dflash2_bf16_linear_small_t_kernel<16><<<blocks, 128, 0, stream>>>(X, W, Y, T, N, K);
        }
        return;
    }
    launch_bf16_dense_linear(X, W, Y, T, N, K, stream);
}

// ============================================================================
// 4. Exact 2-Tap Grouped Dynamic Causal Convolution (`attention_conv` & `mlp_conv`)
//    - `base_kernel`: [2 (side), 2 (tap), H] BF16
//    - `delta`:       [B, 2 (side), 2 (tap), G] BF16 (output of `kernel_projection(x_pre)`)
//    - `side = 0` (`prepare`), `side = 1` (`finish`)
//    - Verified tap order: `tap = 0` -> current `b`, `tap = 1` -> previous `b - 1` (0 at `b == 0`):
//      `out[b, c] = (base[side,0,c] + delta[b,side,0,c/G]) * x[b,c]`
//                 `+ (b >= 1 ? (base[side,1,c] + delta[b,side,1,c/G]) * x[b-1,c] : 0)`
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void dflash2_grouped_conv_apply_kernel(
    const __nv_bfloat16* __restrict__ X,           // [B, H]
    const __nv_bfloat16* __restrict__ base_kernel, // [2, 2, H]
    const __nv_bfloat16* __restrict__ delta,       // [B, 2, 2, G]
    __nv_bfloat16*       __restrict__ Y,           // [B, H] (must NOT alias X!)
    int B, int H, int conv_group_size, int side
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || c >= H) return;

    const int G = H / conv_group_size;
    const int g = c / conv_group_size;

    const float base0  = __bfloat162float(base_kernel[(side * 2 + 0) * H + c]);
    const float delta0 = __bfloat162float(delta[((b * 2 + side) * 2 + 0) * G + g]);
    const float k0     = base0 + delta0;
    float acc          = k0 * __bfloat162float(X[static_cast<size_t>(b) * H + c]);

    if (b >= 1) {
        const float base1  = __bfloat162float(base_kernel[(side * 2 + 1) * H + c]);
        const float delta1 = __bfloat162float(delta[((b * 2 + side) * 2 + 1) * G + g]);
        const float k1     = base1 + delta1;
        acc = fmaf(k1, __bfloat162float(X[static_cast<size_t>(b - 1) * H + c]), acc);
    }
    Y[static_cast<size_t>(b) * H + c] = __float2bfloat16(acc);
}

inline void launch_dflash2_grouped_conv_apply(
    const __nv_bfloat16* X,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta,
    __nv_bfloat16*       Y,
    int B, int H, int conv_group_size, int side,
    cudaStream_t stream = nullptr
) {
    if (B <= 0 || H <= 0 || conv_group_size <= 0) return;
    dflash2_grouped_conv_apply_kernel<<<dim3((H + 255) / 256, B), 256, 0, stream>>>(
        X, base_kernel, delta, Y, B, H, conv_group_size, side);
}

// ============================================================================
// 5. Draft Block QKV Prep -> Weighted Standard-`w` QK-Norm + NeoX RoPE (NO Gate!)
//    Input `QKV_block`: [B, (Hq + 2 * Hkv) * 128] BF16 (contiguous `[Q, K, V]`)
// ============================================================================
static __global__ __launch_bounds__(128, 8)
void dflash2_qkv_prep_block_kernel(
    const __nv_bfloat16* __restrict__ QKV_block, // [B, (Hq + 2*Hkv) * 128]
    const float*         __restrict__ q_norm_w,  // [128] FP32 (standard `w`)
    const float*         __restrict__ k_norm_w,  // [128] FP32 (standard `w`)
    const int32_t*       __restrict__ d_anchor_pos, // [1] anchor absolute position
    __nv_bfloat16*       __restrict__ Q_out,     // [B, Hq, 128]
    __nv_bfloat16*       __restrict__ K_out,     // [B, Hkv, 128]
    __nv_bfloat16*       __restrict__ V_out,     // [B, Hkv, 128]
    int B, int Hq, int Hkv, float rope_theta, float eps
) {
    const int head_gid = blockIdx.x; // 0..Hq-1 -> Q; Hq..Hq+Hkv-1 -> K (+ copy V)
    const int b        = blockIdx.y;
    const int d        = threadIdx.x; // 0..127
    if (b >= B || head_gid >= Hq + Hkv) return;

    const int pos = (*d_anchor_pos) + b;
    const size_t c_q  = static_cast<size_t>(Hq) * kDFlash2HeadDim;
    const size_t c_kv = static_cast<size_t>(Hkv) * kDFlash2HeadDim;
    const size_t row_off = static_cast<size_t>(b) * (c_q + 2ULL * c_kv);

    const bool is_q = (head_gid < Hq);
    const int h_idx = is_q ? head_gid : (head_gid - Hq);
    const size_t src_off = is_q
        ? (row_off + static_cast<size_t>(h_idx) * kDFlash2HeadDim + d)
        : (row_off + c_q + static_cast<size_t>(h_idx) * kDFlash2HeadDim + d);
    const float* norm_w = is_q ? q_norm_w : k_norm_w;

    const float x = __bfloat162float(QKV_block[src_off]);
    float ss = x * x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    __shared__ float sh_warp[4];
    __shared__ float sh_v[128];
    const int wp = d >> 5;
    const int ln = d & 31;
    if (ln == 0) sh_warp[wp] = ss;
    __syncthreads();
    const float tot_ss = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3];
    const float inv_rms = rsqrtf(tot_ss * (1.0f / 128.0f) + eps);
    sh_v[d] = x * inv_rms * norm_w[d];
    __syncthreads();

    const int half_d = d & 63;
    float c, s;
    dflash2_detail::neox_rope_cos_sin_128(pos, half_d, rope_theta, c, s);
    const float x0 = sh_v[half_d];
    const float x1 = sh_v[half_d + 64];
    const float rot = (d < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);

    if (is_q) {
        Q_out[(static_cast<size_t>(b) * Hq + h_idx) * kDFlash2HeadDim + d] = __float2bfloat16(rot);
    } else {
        const size_t kv_dst = (static_cast<size_t>(b) * Hkv + h_idx) * kDFlash2HeadDim + d;
        K_out[kv_dst] = __float2bfloat16(rot);
        V_out[kv_dst] = QKV_block[row_off + c_q + c_kv + static_cast<size_t>(h_idx) * kDFlash2HeadDim + d];
    }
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
    cudaStream_t stream = nullptr
) {
    if (B <= 0 || Hq <= 0 || Hkv <= 0) return;
    dflash2_qkv_prep_block_kernel<<<dim3(Hq + Hkv, B), 128, 0, stream>>>(
        QKV_block, q_norm_w, k_norm_w, d_anchor_pos, Q_out, K_out, V_out, B, Hq, Hkv, rope_theta, eps);
}

// ============================================================================
// 6. Non-Causal (`is_causal: false`) SWA-W Attention over `[cached_ctx_KV, draft_block_KV]`
//    - Scale = `1.0f / sqrtf(128.0f)` (NO 3.87, NO output gate!)
//    - Deterministic 4-warp fixed-order reduction -> 10x CUDA Graph `diff_bits == 0`, 0B spills/stack!
// ============================================================================
static __global__ __launch_bounds__(128, 6)
void dflash2_noncausal_swa_attn_kernel(
    const __nv_bfloat16* __restrict__ Q_block,     // [B, Hq, 128]
    const __nv_bfloat16* __restrict__ K_ctx_ring,  // [Hkv, swa_window, 128]
    const __nv_bfloat16* __restrict__ V_ctx_ring,  // [Hkv, swa_window, 128]
    const __nv_bfloat16* __restrict__ K_block,     // [B, Hkv, 128]
    const __nv_bfloat16* __restrict__ V_block,     // [B, Hkv, 128]
    __nv_bfloat16*       __restrict__ Out,         // [B, Hq, 128]
    const int32_t*       __restrict__ d_anchor_pos,// [1] verified context length (= anchor absolute pos)
    int B, int Hq, int Hkv, int swa_window
) {
    const int hq   = blockIdx.x;
    const int b    = blockIdx.y;
    const int tid  = threadIdx.x; // 0..127
    const int wp   = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    if (hq >= Hq || b >= B) return;

    const int gqa = Hq / Hkv;
    const int hkv = hq / gqa;
    const int d0  = lane * 4;
    constexpr float kScale = 0.08838834764831844f; // 1.0 / sqrt(128.0)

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

    const size_t ring_h_base = static_cast<size_t>(hkv) * swa_window * kDFlash2HeadDim;
    for (int idx = wp; idx < total_kv; idx += 4) {
        const __nv_bfloat16* k_ptr;
        const __nv_bfloat16* v_ptr;
        if (idx < ctx_cnt) {
            const int p = ctx_beg + idx;
            const int slot = p % swa_window;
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
    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_o[4][128];
    if (lane == 0) {
        sh_m[wp] = m_w;
        sh_l[wp] = l_w;
    }
    sh_o[wp][d0 + 0] = o0;
    sh_o[wp][d0 + 1] = o1;
    sh_o[wp][d0 + 2] = o2;
    sh_o[wp][d0 + 3] = o3;
    __syncthreads();

    // Thread `tid` (0..127) reduces dimension `tid` across warps 0..3 in deterministic ascending order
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
    Out[(static_cast<size_t>(b) * Hq + hq) * kDFlash2HeadDim + tid] = __float2bfloat16(go * inv_l);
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
    cudaStream_t stream = nullptr
) {
    if (B <= 0 || Hq <= 0 || Hkv <= 0 || swa_window <= 0) return;
    dflash2_noncausal_swa_attn_kernel<<<dim3(Hq, B), 128, 0, stream>>>(
        Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, Out, d_anchor_pos, B, Hq, Hkv, swa_window);
}

// ============================================================================
// 7. Residual Add `H += X` in BF16 (FP32 accumulation)
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void dflash2_add_residual_bf16_kernel(
    __nv_bfloat16*       __restrict__ H,
    const __nv_bfloat16* __restrict__ X,
    int n_elems
) {
    const int idx2 = blockIdx.x * blockDim.x + threadIdx.x;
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
}

inline void launch_dflash2_add_residual_bf16(
    __nv_bfloat16* H, const __nv_bfloat16* X, int n_elems, cudaStream_t stream = nullptr
) {
    if (n_elems <= 0) return;
    const int n2 = (n_elems + 1) / 2;
    dflash2_add_residual_bf16_kernel<<<(n2 + 255) / 256, 256, 0, stream>>>(H, X, n_elems);
}

// ============================================================================
// 8. Bilinear CandidateSelector (`top-K` Unary Extraction + Single-Launch Path Walk)
//    - Stage 1 + Stage 2 extract exact global sorted top-K (`K <= 16`, `V <= 262,144`) from
//      raw shared `lm_head` unary logits (`scale = 1.0`, NO softcap!) with 0B stack frame!
//    - Walk computes exact `#170` Lock #2 bilinear edge score (NO 1/sqrt(R) scaling):
//      `edge[s, prev, c] = unary[s, c] + sum_r(pred_cb[prev, r] * z[s, r] * succ_cb[cand[s,c], r])`
//      for `s = 0..S-1` sequentially in 1 CTA (`256` threads = `16` candidates x `16` lanes).
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void dflash2_topk_unary_stage1_kernel(
    const float* __restrict__ Logits,  // [S, V] raw unary FP32 logits
    float*       __restrict__ blk_val, // [S, 256, kDFlash2MaxTopK]
    int32_t*     __restrict__ blk_idx, // [S, 256, kDFlash2MaxTopK]
    int V, int K_sel
) {
    const int s   = blockIdx.y;
    const int b   = blockIdx.x; // 0..255
    const int tid = threadIdx.x; // 0..255
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    const float* row = Logits + static_cast<size_t>(s) * V;
    const size_t out_base = (static_cast<size_t>(s) * kDFlash2TopKBlocks + b) * kDFlash2MaxTopK;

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

    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_win_i;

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
}

static __global__ __launch_bounds__(256, 4)
void dflash2_topk_unary_stage2_kernel(
    const float*   __restrict__ blk_val,    // [S, 256, kDFlash2MaxTopK]
    const int32_t* __restrict__ blk_idx,    // [S, 256, kDFlash2MaxTopK]
    float*         __restrict__ cand_unary, // [S, K_sel]
    int32_t*       __restrict__ cand_ids,   // [S, K_sel]
    int K_sel
) {
    const int s   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    const size_t base = (static_cast<size_t>(s) * kDFlash2TopKBlocks + tid) * kDFlash2MaxTopK;
    int     cur_k = 0;
    float   cur_v = blk_val[base];
    int32_t cur_i = blk_idx[base];

    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_tid[8];
    __shared__ int32_t sh_win_tid;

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
}

static __global__ __launch_bounds__(256, 2)
void dflash2_candidate_selector_walk_kernel(
    const int32_t*       __restrict__ d_anchor_tok, // [1] anchor token id
    const int32_t*       __restrict__ d_anchor_pos, // [1] anchor position (for optional Gumbel)
    const int32_t*       __restrict__ cand_ids,     // [S, K_sel]
    const float*         __restrict__ cand_unary,   // [S, K_sel]
    const __nv_bfloat16* __restrict__ Z_proj,       // [S, R]
    const __nv_bfloat16* __restrict__ pred_cb,      // [V, R]
    const __nv_bfloat16* __restrict__ succ_cb,      // [V, R]
    int32_t*             __restrict__ out_block_toks, // [S + 1] ([anchor, d_1, ..., d_S])
    int S, int K_sel, int R, int V,
    float temperature, uint64_t seed
) {
    const int tid    = threadIdx.x; // 0..255
    const int c      = tid >> 4;    // 0..15 candidate index
    const int lane16 = tid & 15;    // 0..15 reduction lane per candidate

    __shared__ float   sh_scores[kDFlash2MaxTopK];
    __shared__ int32_t sh_prev_tok;

    if (tid == 0) {
        const int32_t a = *d_anchor_tok;
        sh_prev_tok = a;
        out_block_toks[0] = a;
    }
    __syncthreads();

    const int32_t anchor_pos = (d_anchor_pos != nullptr) ? (*d_anchor_pos) : 0;

    for (int step = 0; step < S; ++step) {
        const int32_t prev_tok = sh_prev_tok;
        float dot = 0.0f;
        int32_t cid = 0;
        if (c < K_sel) {
            cid = cand_ids[static_cast<size_t>(step) * K_sel + c];
            const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(prev_tok) * R;
            const __nv_bfloat16* z_row = Z_proj  + static_cast<size_t>(step) * R;
            const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(cid) * R;

            for (int r = lane16; r < R; r += 16) {
                const float pv = __bfloat162float(p_row[r]);
                const float zv = __bfloat162float(z_row[r]);
                const float sv = __bfloat162float(s_row[r]);
                dot = fmaf(pv * zv, sv, dot);
            }
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        }
        if (c < K_sel && lane16 == 0) {
            float sc = cand_unary[static_cast<size_t>(step) * K_sel + c] + dot;
            if (temperature > 0.0f) {
                sc = sc / temperature + dflash2_detail::philox4x32_10_gumbel(
                    seed, static_cast<uint32_t>(anchor_pos + step), static_cast<uint32_t>(cid));
            }
            sh_scores[c] = sc;
        }
        __syncthreads();

        if (tid == 0) {
            float   best_sc = -1e30f;
            int32_t best_id = cand_ids[static_cast<size_t>(step) * K_sel + 0];
            for (int j = 0; j < K_sel; ++j) {
                const int32_t cid = cand_ids[static_cast<size_t>(step) * K_sel + j];
                const float   sc  = sh_scores[j];
                if (dflash2_detail::better_pair(sc, cid, best_sc, best_id)) {
                    best_sc = sc;
                    best_id = cid;
                }
            }
            if (best_id < 0 || best_id >= V) best_id = 0;
            sh_prev_tok = best_id;
            out_block_toks[step + 1] = best_id;
        }
        __syncthreads();
    }
}

inline void launch_dflash2_candidate_selector(
    const float*         U_logits,       // [S, V] FP32 raw unary logits (NO output_multiplier / softcap!)
    float*               blk_val_scratch,// [S, 256, kDFlash2MaxTopK]
    int32_t*             blk_idx_scratch,// [S, 256, kDFlash2MaxTopK]
    float*               cand_unary,     // [S, K_sel]
    int32_t*             cand_ids,       // [S, K_sel]
    const __nv_bfloat16* Z_proj,         // [S, R]
    const __nv_bfloat16* pred_cb,        // [V, R]
    const __nv_bfloat16* succ_cb,        // [V, R]
    const int32_t*       d_anchor_tok,   // [1]
    const int32_t*       d_anchor_pos,   // [1]
    int32_t*             out_block_toks, // [S + 1]
    int S, int K_sel, int R, int V,
    float temperature = 0.0f, uint64_t seed = 0,
    cudaStream_t stream = nullptr
) {
    if (S <= 0 || K_sel <= 0 || R <= 0 || V <= 0) return;
    const int k_clamped = (K_sel > kDFlash2MaxTopK) ? kDFlash2MaxTopK : K_sel;
    dflash2_topk_unary_stage1_kernel<<<dim3(kDFlash2TopKBlocks, S), 256, 0, stream>>>(
        U_logits, blk_val_scratch, blk_idx_scratch, V, k_clamped);
    dflash2_topk_unary_stage2_kernel<<<S, 256, 0, stream>>>(
        blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids, k_clamped);
    dflash2_candidate_selector_walk_kernel<<<1, 256, 0, stream>>>(
        d_anchor_tok, d_anchor_pos, cand_ids, cand_unary, Z_proj, pred_cb, succ_cb,
        out_block_toks, S, k_clamped, R, V, temperature, seed);
}

// Device-parameterized variant for CUDA-Graph capture (reads temperature/seed from device memory!)
static __global__ __launch_bounds__(256, 2)
void dflash2_candidate_selector_walk_dev_kernel(
    const int32_t*       __restrict__ d_anchor_tok, // [1]
    const int32_t*       __restrict__ d_anchor_pos, // [1]
    const float*         __restrict__ d_temperature,// [1]
    const uint64_t*      __restrict__ d_seed,       // [1]
    const int32_t*       __restrict__ cand_ids,     // [S, K_sel]
    const float*         __restrict__ cand_unary,   // [S, K_sel]
    const __nv_bfloat16* __restrict__ Z_proj,       // [S, R]
    const __nv_bfloat16* __restrict__ pred_cb,      // [V, R]
    const __nv_bfloat16* __restrict__ succ_cb,      // [V, R]
    int32_t*             __restrict__ out_block_toks, // [S + 1]
    int S, int K_sel, int R, int V
) {
    const int tid    = threadIdx.x;
    const int c      = tid >> 4;
    const int lane16 = tid & 15;

    __shared__ float   sh_scores[kDFlash2MaxTopK];
    __shared__ int32_t sh_prev_tok;

    if (tid == 0) {
        const int32_t a = *d_anchor_tok;
        sh_prev_tok = a;
        out_block_toks[0] = a;
    }
    __syncthreads();

    const int32_t  anchor_pos  = (d_anchor_pos != nullptr) ? (*d_anchor_pos) : 0;
    const float    temperature = (d_temperature != nullptr) ? (*d_temperature) : 0.0f;
    const uint64_t seed        = (d_seed != nullptr) ? (*d_seed) : 0ULL;

    for (int step = 0; step < S; ++step) {
        const int32_t prev_tok = sh_prev_tok;
        float dot = 0.0f;
        int32_t cid = 0;
        if (c < K_sel) {
            cid = cand_ids[static_cast<size_t>(step) * K_sel + c];
            const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(prev_tok) * R;
            const __nv_bfloat16* z_row = Z_proj  + static_cast<size_t>(step) * R;
            const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(cid) * R;

            for (int r = lane16; r < R; r += 16) {
                const float pv = __bfloat162float(p_row[r]);
                const float zv = __bfloat162float(z_row[r]);
                const float sv = __bfloat162float(s_row[r]);
                dot = fmaf(pv * zv, sv, dot);
            }
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        }
        if (c < K_sel && lane16 == 0) {
            float sc = cand_unary[static_cast<size_t>(step) * K_sel + c] + dot;
            if (temperature > 0.0f) {
                sc = sc / temperature + dflash2_detail::philox4x32_10_gumbel(
                    seed, static_cast<uint32_t>(anchor_pos + step), static_cast<uint32_t>(cid));
            }
            sh_scores[c] = sc;
        }
        __syncthreads();

        if (tid == 0) {
            float   best_sc = -1e30f;
            int32_t best_id = cand_ids[static_cast<size_t>(step) * K_sel + 0];
            for (int j = 0; j < K_sel; ++j) {
                const int32_t cid_j = cand_ids[static_cast<size_t>(step) * K_sel + j];
                const float   sc    = sh_scores[j];
                if (dflash2_detail::better_pair(sc, cid_j, best_sc, best_id)) {
                    best_sc = sc;
                    best_id = cid_j;
                }
            }
            if (best_id < 0 || best_id >= V) best_id = 0;
            sh_prev_tok = best_id;
            out_block_toks[step + 1] = best_id;
        }
        __syncthreads();
    }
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
    cudaStream_t stream = nullptr
) {
    if (S <= 0 || K_sel <= 0 || R <= 0 || V <= 0) return;
    const int k_clamped = (K_sel > kDFlash2MaxTopK) ? kDFlash2MaxTopK : K_sel;
    dflash2_topk_unary_stage1_kernel<<<dim3(kDFlash2TopKBlocks, S), 256, 0, stream>>>(
        U_logits, blk_val_scratch, blk_idx_scratch, V, k_clamped);
    dflash2_topk_unary_stage2_kernel<<<S, 256, 0, stream>>>(
        blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids, k_clamped);
    dflash2_candidate_selector_walk_dev_kernel<<<1, 256, 0, stream>>>(
        d_anchor_tok, d_anchor_pos, d_temperature, d_seed, cand_ids, cand_unary, Z_proj, pred_cb, succ_cb,
        out_block_toks, S, k_clamped, R, V);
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
    const int i = threadIdx.x;
    if (i < B) {
        out_ids[i] = (i == 0) ? (*d_anchor_tok) : mask_token_id;
    }
}

inline void launch_dflash2_fill_block_ids(
    const int32_t* d_anchor_tok, int32_t* out_ids, int32_t mask_token_id, int B,
    cudaStream_t stream = nullptr
) {
    if (B <= 0) return;
    dflash2_fill_block_ids_kernel<<<1, 32, 0, stream>>>(d_anchor_tok, out_ids, mask_token_id, B);
}

// ============================================================================
// 10. Exact SWA Ring-Buffer Slot Save / Rejected-Tail Restore for Speculative Verify
//     Guarantees 100% lossless rollback when rejected speculative tokens wrap over valid
//     SWA ring history (e.g., W=16, B=16 on mini or pos>=2048 on 30B)!
//     `backup`: [B, Hkv, 128] BF16 per K/V per SWA layer (624 KiB total across 39L on 30B!).
// ============================================================================
template <bool RESTORE>
__global__ __launch_bounds__(128, 8)
void dflash2_swa_ring_slot_xfer_kernel(
    __nv_bfloat16* __restrict__ K_ring,    // [Hkv, swa_window, 128]
    __nv_bfloat16* __restrict__ V_ring,    // [Hkv, swa_window, 128]
    __nv_bfloat16* __restrict__ K_backup,  // [B, Hkv, 128]
    __nv_bfloat16* __restrict__ V_backup,  // [B, Hkv, 128]
    int pos_base, int i_start, int n_slots, int Hkv, int swa_window
) {
    const int k_idx = blockIdx.x; // 0..n_slots-1
    const int hkv   = blockIdx.y; // 0..Hkv-1
    const int d     = threadIdx.x; // 0..127
    if (k_idx >= n_slots || hkv >= Hkv) return;

    const int i = i_start + k_idx;
    const int slot = (pos_base + i) % swa_window;
    const size_t ring_off = (static_cast<size_t>(hkv) * swa_window + slot) * kDFlash2HeadDim + d;
    const size_t bak_off  = (static_cast<size_t>(i) * Hkv + hkv) * kDFlash2HeadDim + d;
    if constexpr (RESTORE) {
        K_ring[ring_off] = K_backup[bak_off];
        V_ring[ring_off] = V_backup[bak_off];
    } else {
        K_backup[bak_off] = K_ring[ring_off];
        V_backup[bak_off] = V_ring[ring_off];
    }
}

inline void launch_dflash2_swa_ring_backup(
    __nv_bfloat16* K_ring, __nv_bfloat16* V_ring,
    __nv_bfloat16* K_backup, __nv_bfloat16* V_backup,
    int pos_base, int n_slots, int Hkv, int swa_window,
    cudaStream_t stream = nullptr
) {
    if (n_slots <= 0 || Hkv <= 0 || swa_window <= 0) return;
    dflash2_swa_ring_slot_xfer_kernel<false><<<dim3(n_slots, Hkv), 128, 0, stream>>>(
        K_ring, V_ring, K_backup, V_backup, pos_base, 0, n_slots, Hkv, swa_window);
}

inline void launch_dflash2_swa_ring_restore_tail(
    __nv_bfloat16* K_ring, __nv_bfloat16* V_ring,
    __nv_bfloat16* K_backup, __nv_bfloat16* V_backup,
    int pos_base, int n_commit, int total_slots, int Hkv, int swa_window,
    cudaStream_t stream = nullptr
) {
    const int n_restore = total_slots - n_commit;
    if (n_restore <= 0 || Hkv <= 0 || swa_window <= 0) return;
    dflash2_swa_ring_slot_xfer_kernel<true><<<dim3(n_restore, Hkv), 128, 0, stream>>>(
        K_ring, V_ring, K_backup, V_backup, pos_base, n_commit, n_restore, Hkv, swa_window);
}

// Batched multi-layer vectorized (`uint4`) SWA ring backup (device `d_pos_base` -> 100% CUDA-Graphable!)
// and rejected-tail restore: replaces 39 separate per-layer launches with 1 single launch!
template <bool RESTORE>
__global__ __launch_bounds__(128, 8)
void dflash2_swa_ring_slot_xfer_batched_kernel(
    __nv_bfloat16* const* __restrict__ K_rings,   // [n_swa]
    __nv_bfloat16* const* __restrict__ V_rings,   // [n_swa]
    __nv_bfloat16* const* __restrict__ K_backups, // [n_swa]
    __nv_bfloat16* const* __restrict__ V_backups, // [n_swa]
    const int32_t*        __restrict__ d_pos_base,// [1] (used if != nullptr, else host pos_base)
    int host_pos_base, int i_start, int n_slots, int Hkv, int swa_window, int n_swa
) {
    // 16 threads per (slot, hkv) vectorize 128 BF16 as 16 x uint4 (256 B coalesced!);
    // 128 threads/CTA process 8 (slot, hkv) pairs per CTA!
    const int s_layer  = static_cast<int>(blockIdx.y);
    const int pair_idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 4);
    const int lane16   = threadIdx.x & 15;
    const int total_pairs = n_slots * Hkv;
    if (s_layer >= n_swa || pair_idx >= total_pairs) return;

    const int k_idx = pair_idx / Hkv;
    const int hkv   = pair_idx - k_idx * Hkv;
    const int i     = i_start + k_idx;
    const int pos_base = (d_pos_base != nullptr) ? (*d_pos_base) : host_pos_base;
    const int slot  = ((swa_window & (swa_window - 1)) == 0)
        ? ((pos_base + i) & (swa_window - 1))
        : ((pos_base + i) % swa_window);

    __nv_bfloat16* kr = K_rings[s_layer];
    __nv_bfloat16* vr = V_rings[s_layer];
    __nv_bfloat16* kb = K_backups[s_layer];
    __nv_bfloat16* vb = V_backups[s_layer];

    const size_t ring_off = (static_cast<size_t>(hkv) * swa_window + slot) * kDFlash2HeadDim + lane16 * 8;
    const size_t bak_off  = (static_cast<size_t>(i) * Hkv + hkv) * kDFlash2HeadDim + lane16 * 8;

    if constexpr (RESTORE) {
        *reinterpret_cast<uint4*>(kr + ring_off) = *reinterpret_cast<const uint4*>(kb + bak_off);
        *reinterpret_cast<uint4*>(vr + ring_off) = *reinterpret_cast<const uint4*>(vb + bak_off);
    } else {
        *reinterpret_cast<uint4*>(kb + bak_off)  = *reinterpret_cast<const uint4*>(kr + ring_off);
        *reinterpret_cast<uint4*>(vb + bak_off)  = *reinterpret_cast<const uint4*>(vr + ring_off);
    }
}

inline void launch_dflash2_swa_ring_backup_batched_dev(
    __nv_bfloat16* const* K_rings, __nv_bfloat16* const* V_rings,
    __nv_bfloat16* const* K_backups, __nv_bfloat16* const* V_backups,
    const int32_t* d_pos_base, int n_slots, int Hkv, int swa_window, int n_swa,
    cudaStream_t stream = nullptr
) {
    if (n_slots <= 0 || Hkv <= 0 || swa_window <= 0 || n_swa <= 0) return;
    const int total_pairs = n_slots * Hkv;
    dflash2_swa_ring_slot_xfer_batched_kernel<false><<<dim3((total_pairs + 7) / 8, n_swa), 128, 0, stream>>>(
        K_rings, V_rings, K_backups, V_backups, d_pos_base, 0, 0, n_slots, Hkv, swa_window, n_swa);
}

inline void launch_dflash2_swa_ring_restore_tail_batched(
    __nv_bfloat16* const* K_rings, __nv_bfloat16* const* V_rings,
    __nv_bfloat16* const* K_backups, __nv_bfloat16* const* V_backups,
    int pos_base, int n_commit, int total_slots, int Hkv, int swa_window, int n_swa,
    cudaStream_t stream = nullptr
) {
    const int n_restore = total_slots - n_commit;
    if (n_restore <= 0 || Hkv <= 0 || swa_window <= 0 || n_swa <= 0) return;
    const int total_pairs = n_restore * Hkv;
    dflash2_swa_ring_slot_xfer_batched_kernel<true><<<dim3((total_pairs + 7) / 8, n_swa), 128, 0, stream>>>(
        K_rings, V_rings, K_backups, V_backups, nullptr, pos_base, n_commit, n_restore, Hkv, swa_window, n_swa);
}

} // namespace optc::kernels
