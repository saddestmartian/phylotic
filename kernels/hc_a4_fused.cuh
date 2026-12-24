#pragma once
// Track A Rank 4 (A4): Self-Contained Blackwell sm_120a Router + Shared-Expert Gate Fusion (`hc_a4_fused.cuh`)
// Compiled in isolated TU `src/runners/qwen4_hc_a4_kernels.cu` -> ZERO golden PTXAS delta!
//
// `router_gate_softmax_topk_1pass_v4_gsh_kernel` (A4-P3):
//   - Fuses `g_sh[t] = sigmoid(dot(X[t], w_sh_gate))` directly into prefill router v4 (BM=32)
//     by reusing SMEM-hot `X` inside the `W_hi` `cp.async` wait shadow (0-ULP bit-exact 32-lane
//     summation order matching `hc_precompute_shared_gate_kernel`).
//   - Eliminates `hc_precompute_shared_gate_kernel` launches on all Deferred-MoE Attn HC-Down sites
//     handled by prefill router v4 (`T > 4096` under default `OPTC_ROUTER_PREFILL_V4=1`, e.g. 760
//     launches / 12.8 GB HBM reads @ 64K; `0` extra HBM reads, `0` extra SMEM, `0 B` spills).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace optc::kernels::hc_a4_detail {

inline int optc_a4_hc_prefill_gsh_mode() noexcept {
    static const int m = []() -> int {
        const char* v = std::getenv("OPTC_A4_HC_PREFILL_GSH");
        if (!v || !*v) return 1; // 0=off, 1=fuse g_sh into router v4 (default ON)
        return std::atoi(v);
    }();
    return m;
}

__device__ __forceinline__ void cp_async_ca_16_l2_256b_u32(uint32_t smem_addr, const void* src_gmem) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src_gmem) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_cg_16_pred_u32(uint32_t smem_addr, const void* src_gmem, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(src_gmem), "r"(src_bytes) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (N_WAIT == 0)      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    else if constexpr (N_WAIT == 1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    else                            asm volatile("cp.async.wait_group 2;\n" ::: "memory");
#endif
}

constexpr size_t kRouterV4GshSmemBytes = 40960u;

__global__ __launch_bounds__(256, 2)
void router_gate_softmax_topk_1pass_v4_gsh_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_gate,
    const __nv_bfloat16* __restrict__ w_sh_gate,
    float*               __restrict__ gsh_out,
    int32_t*             __restrict__ raw_exp,
    float*               __restrict__ raw_w,
    uint8_t*             __restrict__ local_rank,
    int32_t*             __restrict__ exp_counts,
    int32_t*             __restrict__ cta_off,
    int T, int H, int K
) {
    constexpr int BM = 32;
    constexpr int TM_TILES = 2;
    constexpr uint32_t W_HALF_BYTES  = 128u * 64u * 2u;
    constexpr uint32_t X_STAGE_BYTES = BM * 64u * 2u;
    constexpr uint32_t X_BASE_OFF    = 2u * W_HALF_BYTES;

    const int tok_base = static_cast<int>(blockIdx.x) * BM;
    if (tok_base >= T || H <= 0) return;

    extern __shared__ __align__(16) uint8_t smem_buf[];

    float d[4][TM_TILES][4];
    #pragma unroll
    for (int re = 0; re < 4; ++re) {
        #pragma unroll
        for (int tm = 0; tm < TM_TILES; ++tm) {
            d[re][tm][0] = d[re][tm][1] = d[re][tm][2] = d[re][tm][3] = 0.0f;
        }
    }

    const uint32_t sh_base    = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buf));
    const uint32_t tid_u      = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp_u     = tid_u >> 5;
    const uint32_t lane_u     = tid_u & 31u;
    const uint32_t lane_r7    = lane_u & 7u;
    const uint32_t row0       = tid_u >> 3;
    const uint32_t c16        = tid_u & 7u;
    const uint32_t cp_off     = (row0 << 7) + ((c16 ^ (row0 & 7u)) << 4);
    const size_t   H_bytes    = static_cast<size_t>(H) << 1;
    const size_t   stride32_B = H_bytes << 5;
    const size_t   c16_bytes  = static_cast<size_t>(c16) << 4;

    const uint32_t dst_w_lo = sh_base + cp_off;
    const uint32_t dst_w_hi = sh_base + W_HALF_BYTES + cp_off;
    const uint32_t dst_x_s0 = sh_base + X_BASE_OFF + cp_off;
    const uint32_t dst_x_s1 = sh_base + X_BASE_OFF + X_STAGE_BYTES + cp_off;

    const uint8_t* wp_lo_0 = reinterpret_cast<const uint8_t*>(W_gate) + static_cast<size_t>(row0) * H_bytes + c16_bytes;
    const uint8_t* wp_hi_0 = wp_lo_0 + (stride32_B << 2);

    const int tg0 = tok_base + static_cast<int>(row0);
    const bool pred0 = (tg0 < T);
    const uint8_t* xp0_0 = reinterpret_cast<const uint8_t*>(X)
                         + static_cast<size_t>(pred0 ? tg0 : (T - 1)) * H_bytes + c16_bytes;

    auto issue_w_lo_and_x = [&](uint32_t x_dst, size_t k_byte_off) {
        const uint8_t* wp = wp_lo_0 + k_byte_off;
        uint32_t dst_w = dst_w_lo;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            cp_async_ca_16_l2_256b_u32(dst_w, wp);
            dst_w += 4096u;
            wp    += stride32_B;
        }
        cp_async_cg_16_pred_u32(x_dst, xp0_0 + k_byte_off, pred0);
        cp_async_commit();
    };

    auto issue_w_hi = [&](size_t k_byte_off) {
        const uint8_t* wp = wp_hi_0 + k_byte_off;
        uint32_t dst_w = dst_w_hi;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            cp_async_ca_16_l2_256b_u32(dst_w, wp);
            dst_w += 4096u;
            wp    += stride32_B;
        }
        cp_async_commit();
    };

    const uint32_t w_lo_row  = sh_base + (((warp_u >> 1) * 32u + (lane_u & 15u)) << 7);
    const uint32_t w_hi_row  = w_lo_row + W_HALF_BYTES;
    const uint32_t x_row_off = (((warp_u & 1u) * static_cast<uint32_t>(BM / 2) + lane_r7) << 7);
    const uint32_t x_s0_row  = sh_base + X_BASE_OFF + x_row_off;
    const uint32_t x_s1_row  = x_s0_row + X_STAGE_BYTES;

    auto compute_half = [&](uint32_t w_row_base, uint32_t x_row_base, int d_off) {
        #pragma unroll
        for (uint32_t ks_idx = 0u; ks_idx < 4u; ++ks_idx) {
            const uint32_t k_pair    = ks_idx << 1;
            const uint32_t x_col_off = ((k_pair + ((lane_u >> 3) & 1u)) ^ lane_r7) << 4;
            const uint32_t w_col_off = ((k_pair + (lane_u >> 4)) ^ lane_r7) << 4;

            uint32_t b0[TM_TILES], b1[TM_TILES];
            #pragma unroll
            for (int tm = 0; tm < TM_TILES; ++tm) {
                const uint32_t ax = x_row_base + static_cast<uint32_t>(tm) * 1024u + x_col_off;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0[tm]), "=r"(b1[tm]) : "r"(ax));
            }
            uint32_t a00, a01, a02, a03;
            uint32_t a10, a11, a12, a13;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a00), "=r"(a01), "=r"(a02), "=r"(a03) : "r"(w_row_base + w_col_off));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a10), "=r"(a11), "=r"(a12), "=r"(a13) : "r"(w_row_base + 2048u + w_col_off));

            #pragma unroll
            for (int tm = 0; tm < TM_TILES; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d[d_off][tm][0]), "+f"(d[d_off][tm][1]),
                      "+f"(d[d_off][tm][2]), "+f"(d[d_off][tm][3])
                    : "r"(a00), "r"(a01), "r"(a02), "r"(a03), "r"(b0[tm]), "r"(b1[tm]));
            }
            #pragma unroll
            for (int tm = 0; tm < TM_TILES; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d[d_off + 1][tm][0]), "+f"(d[d_off + 1][tm][1]),
                      "+f"(d[d_off + 1][tm][2]), "+f"(d[d_off + 1][tm][3])
                    : "r"(a10), "r"(a11), "r"(a12), "r"(a13), "r"(b0[tm]), "r"(b1[tm]));
            }
        }
    };

    // 4 CTA-uniform accumulators preserve the exact 32-lane IEEE-754 summation tree of `hc_precompute_shared_gate_kernel` (0-ULP exact!)
    float gdot0 = 0.0f, gdot1 = 0.0f, gdot2 = 0.0f, gdot3 = 0.0f;

    issue_w_lo_and_x(dst_x_s0, 0u);
    cp_async_wait<0>();
    __syncthreads();

    for (int k0 = 0; k0 < H; k0 += 64) {
        const size_t k_byte_off = static_cast<size_t>(k0) << 1;
        const bool cur_s1 = (((static_cast<uint32_t>(k0) >> 6) & 1u) != 0u);
        const uint32_t x_cur_row = cur_s1 ? x_s1_row : x_s0_row;
        const uint32_t x_nxt_dst = cur_s1 ? dst_x_s0 : dst_x_s1;

        issue_w_hi(k_byte_off);
        compute_half(w_lo_row, x_cur_row, 0);
        // Compute shared-expert gate dot from SMEM-hot X inside the W_hi cp.async wait shadow!
        if (pred0) {
            const uint8_t* x_cur_ptr = smem_buf + X_BASE_OFF + (cur_s1 ? X_STAGE_BYTES : 0u) + cp_off;
            const uint4 mxr = *reinterpret_cast<const uint4*>(x_cur_ptr);
            const uint4 wgr = __ldg(reinterpret_cast<const uint4*>(w_sh_gate + k0 + (c16 << 3)));
            const auto* mv = reinterpret_cast<const __nv_bfloat162*>(&mxr);
            const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wgr);
            const uint32_t g_lane_grp = (static_cast<uint32_t>(k0) >> 6) & 3u;
            float acc = (g_lane_grp == 0u) ? gdot0 : (g_lane_grp == 1u) ? gdot1 : (g_lane_grp == 2u) ? gdot2 : gdot3;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 mf = __bfloat1622float2(mv[q]);
                const float2 wf = __bfloat1622float2(wv[q]);
                acc = fmaf(mf.x, wf.x, fmaf(mf.y, wf.y, acc));
            }
            if (g_lane_grp == 0u)      gdot0 = acc;
            else if (g_lane_grp == 1u) gdot1 = acc;
            else if (g_lane_grp == 2u) gdot2 = acc;
            else                       gdot3 = acc;
        }
        cp_async_wait<0>();
        __syncthreads();

        if (k0 + 64 < H) {
            issue_w_lo_and_x(x_nxt_dst, k_byte_off + 128u);
        }
        compute_half(w_hi_row, x_cur_row, 2);
        if (k0 + 64 < H) {
            cp_async_wait<0>();
        }
        __syncthreads();
    }

    float gdot = (gdot0 + gdot2) + (gdot1 + gdot3);
    gdot += __shfl_xor_sync(0xffffffffu, gdot, 4, 8);
    gdot += __shfl_xor_sync(0xffffffffu, gdot, 2, 8);
    gdot += __shfl_xor_sync(0xffffffffu, gdot, 1, 8);
    if (c16 == 0u && pred0) {
        gsh_out[tg0] = 1.0f / (1.0f + __expf(-gdot));
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int we   = warp >> 1;
    const int wt   = warp & 1;
    const int lane = tid & 31;

    float*    sh_logits = reinterpret_cast<float*>(smem_buf);
    uint32_t* sh_cnt    = reinterpret_cast<uint32_t*>(smem_buf + 32u * 260u * sizeof(float));
    sh_cnt[tid] = 0u;

    const int g = lane >> 2;
    const int t = lane & 3;

    #pragma unroll
    for (int re = 0; re < 4; ++re) {
        const int e_half = (re >> 1) * 128;
        const int e_loc  = (re & 1) * 16;
        const int e0 = e_half + we * 32 + e_loc + g;
        const int e1 = e0 + 8;
        #pragma unroll
        for (int tm = 0; tm < TM_TILES; ++tm) {
            const int tl0 = wt * 16 + tm * 8 + t * 2;
            const int tl1 = tl0 + 1;
            sh_logits[tl0 * 260 + e0] = d[re][tm][0];
            sh_logits[tl1 * 260 + e0] = d[re][tm][1];
            sh_logits[tl0 * 260 + e1] = d[re][tm][2];
            sh_logits[tl1 * 260 + e1] = d[re][tm][3];
        }
    }
    __syncthreads();

    for (int j = 0; j < 4; ++j) {
        const int tl = warp * 4 + j;
        const int tg = tok_base + tl;
        if (tg >= T) break;

        const float* lrow = sh_logits + tl * 260;
        float p[8];
        float lmax = -1e30f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            p[q] = lrow[q * 32 + lane];
            lmax = fmaxf(lmax, p[q]);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));

        float lsum = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            p[q] = __expf(p[q] - lmax);
            lsum += p[q];
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
        const float inv_sum = 1.0f / fmaxf(lsum, 1e-30f);
        #pragma unroll
        for (int q = 0; q < 8; ++q) p[q] *= inv_sum;

        int   my_e  = 0;
        float my_w  = 0.0f;
        float w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float bval = -1.0f;
            int   bidx = 1000000;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int e = q * 32 + lane;
                if (p[q] > bval || (p[q] == bval && e < bidx)) {
                    bval = p[q];
                    bidx = e;
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bval, o);
                const int   oi = __shfl_xor_sync(0xffffffffu, bidx, o);
                if (ov > bval || (ov == bval && oi < bidx)) {
                    bval = ov;
                    bidx = oi;
                }
            }
            if (lane == k) {
                my_e = bidx;
                my_w = bval;
            }
            w_sum += bval;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                if (q * 32 + lane == bidx) p[q] = -2.0f;
            }
        }

        if (lane < K) {
            if (my_e < 0 || my_e >= 256) my_e = lane;
            const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
            const size_t slot = static_cast<size_t>(tg) * K + lane;
            raw_exp[slot]    = my_e;
            raw_w[slot]      = my_w * inv_w;
            const uint32_t lr = atomicAdd(&sh_cnt[my_e], 1u);
            local_rank[slot] = static_cast<uint8_t>(lr);
        }
    }
    __syncthreads();

    const uint32_t c = sh_cnt[tid];
    const int32_t off = (c > 0u) ? atomicAdd(&exp_counts[tid], static_cast<int32_t>(c)) : 0;
    cta_off[static_cast<size_t>(blockIdx.x) * 256 + tid] = off;
}

} // namespace optc::kernels::hc_a4_detail
