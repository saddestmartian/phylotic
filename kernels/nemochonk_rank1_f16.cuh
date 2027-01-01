#pragma once
// Coalesced sm_120a Inline FP16 Rank-1 Steering Kernel (`kernels/nemochonk_rank1_f16.cuh`)
// FP16 sibling of `kernels/rank1_steering.cuh` for Mistral 5 Nano FP16 trunk activations.
// Computes in-place:
//   out[row, out_col_offset + n] += scale * dot(x[row, 0..K-1], a_vec[0..K-1]) * b_vec[n]
//
// Properties:
//   - Zero-tax: ~0.0% step-time overhead (L2-resident 1D vectors, 36 B static SMEM, 0 B spills,
//     0 B stack, 0 `[R+UR]` SASS traps).
//   - FP32 accumulation on FP16 activations with exact RN rounding to FP16.
//   - Bit-exact no-op when effective `scale == 0.0f`: exits immediately with zero memory writes
//     to `out_io` (strict `greedy_eq == true`, CUDA-Graph safe without recapture).
//   - Supports BOTH scalar device scale (`d_scalar_scale` for solo / CUDA-graphed paths) AND
//     per-token device scales (`d_row_scales[row]` for mixed-effort continuous batching), plus
//     optional `d_active_T` for pruned DEDC tree rounds.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace optc::kernels::nemochonk {

namespace rank1_f16_detail {

union alignas(16) Halfx8 {
    uint4 raw;
    __half v[8];
};

__device__ __forceinline__ float warp_reduce_sum(float val) noexcept {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ int load_cg_s32(const int32_t* ptr) noexcept {
    int v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
#else
    v = *ptr;
#endif
    return v;
}

} // namespace rank1_f16_detail

// 256-thread (8-warp) coalesced inline Rank-1 FP16 update kernel.
// Requirements:
//   - K > 0, (K % 8) == 0, N > 0, (N % 8) == 0
//   - x_row_stride >= K, (x_row_stride % 8) == 0
//   - out_row_stride >= out_col_offset + N, (out_row_stride % 8) == 0, (out_col_offset % 8) == 0
//   - x_in, out_io, a_vec, b_vec 16-byte aligned (standard arena/cudaMalloc alignment)
static __global__ void __launch_bounds__(256, 4)
nemo_rank1_add_f16_inplace_kernel(
    const __half*  __restrict__ x_in,
    __half*        __restrict__ out_io,
    const float*   __restrict__ a_vec,
    const float*   __restrict__ b_vec,
    const float*   __restrict__ d_row_scales,
    const float*   __restrict__ d_scalar_scale,
    float                       host_scale,
    int                         num_tokens,
    int                         K,
    int                         N,
    int64_t                     x_row_stride,
    int64_t                     out_row_stride,
    int64_t                     out_col_offset,
    const int32_t* __restrict__ d_active_T)
{
    const int row = static_cast<int>(blockIdx.x);
    int eff_tokens = num_tokens;
    if (d_active_T != nullptr) {
        const int dyn_t = rank1_f16_detail::load_cg_s32(d_active_T);
        if (dyn_t < eff_tokens) eff_tokens = (dyn_t > 0) ? dyn_t : 1;
    }
    if (row >= eff_tokens) return;

    const float scale = (d_row_scales != nullptr)
        ? d_row_scales[row]
        : ((d_scalar_scale != nullptr) ? d_scalar_scale[0] : host_scale);
    if (scale == 0.0f) {
        return; // Bit-exact no-op: zero writes to out_io
    }

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    __shared__ float sh_warp[8];
    __shared__ float sh_coeff;

    const __half* x_row = x_in + static_cast<int64_t>(row) * x_row_stride;
    float dot = 0.0f;
    for (int col = tid * 8; col < K; col += 256 * 8) {
        rank1_f16_detail::Halfx8 xv;
        xv.raw = *reinterpret_cast<const uint4*>(x_row + col);
        const float4 a_lo = *reinterpret_cast<const float4*>(a_vec + col);
        const float4 a_hi = *reinterpret_cast<const float4*>(a_vec + col + 4);
        dot = fmaf(__half2float(xv.v[0]), a_lo.x, dot);
        dot = fmaf(__half2float(xv.v[1]), a_lo.y, dot);
        dot = fmaf(__half2float(xv.v[2]), a_lo.z, dot);
        dot = fmaf(__half2float(xv.v[3]), a_lo.w, dot);
        dot = fmaf(__half2float(xv.v[4]), a_hi.x, dot);
        dot = fmaf(__half2float(xv.v[5]), a_hi.y, dot);
        dot = fmaf(__half2float(xv.v[6]), a_hi.z, dot);
        dot = fmaf(__half2float(xv.v[7]), a_hi.w, dot);
    }

    dot = rank1_f16_detail::warp_reduce_sum(dot);
    if (lane_id == 0) {
        sh_warp[warp_id] = dot;
    }
    __syncthreads();

    if (warp_id == 0) {
        const float partial = (lane_id < 8) ? sh_warp[lane_id] : 0.0f;
        const float total   = rank1_f16_detail::warp_reduce_sum(partial);
        if (lane_id == 0) {
            sh_coeff = total * scale;
        }
    }
    __syncthreads();

    const float coeff = sh_coeff;
    if (coeff == 0.0f) {
        return; // Bit-exact when dot == 0
    }

    __half* o_row = out_io + static_cast<int64_t>(row) * out_row_stride + out_col_offset;
    for (int col = tid * 8; col < N; col += 256 * 8) {
        rank1_f16_detail::Halfx8 ov;
        ov.raw = *reinterpret_cast<const uint4*>(o_row + col);
        const float4 b_lo = *reinterpret_cast<const float4*>(b_vec + col);
        const float4 b_hi = *reinterpret_cast<const float4*>(b_vec + col + 4);
        ov.v[0] = __float2half_rn(__fadd_rn(__half2float(ov.v[0]), __fmul_rn(coeff, b_lo.x)));
        ov.v[1] = __float2half_rn(__fadd_rn(__half2float(ov.v[1]), __fmul_rn(coeff, b_lo.y)));
        ov.v[2] = __float2half_rn(__fadd_rn(__half2float(ov.v[2]), __fmul_rn(coeff, b_lo.z)));
        ov.v[3] = __float2half_rn(__fadd_rn(__half2float(ov.v[3]), __fmul_rn(coeff, b_lo.w)));
        ov.v[4] = __float2half_rn(__fadd_rn(__half2float(ov.v[4]), __fmul_rn(coeff, b_hi.x)));
        ov.v[5] = __float2half_rn(__fadd_rn(__half2float(ov.v[5]), __fmul_rn(coeff, b_hi.y)));
        ov.v[6] = __float2half_rn(__fadd_rn(__half2float(ov.v[6]), __fmul_rn(coeff, b_hi.z)));
        ov.v[7] = __float2half_rn(__fadd_rn(__half2float(ov.v[7]), __fmul_rn(coeff, b_hi.w)));
        *reinterpret_cast<uint4*>(o_row + col) = ov.raw;
    }
}

inline void launch_nemo_rank1_add_f16_inplace_inline(
    const __half*  x_in,
    __half*        out_io,
    const float*   a_vec,
    const float*   b_vec,
    const float*   d_row_scales,
    const float*   d_scalar_scale,
    float          host_scale,
    int            num_tokens,
    int            K,
    int            N,
    int64_t        x_row_stride,
    int64_t        out_row_stride,
    int64_t        out_col_offset,
    cudaStream_t   stream = nullptr,
    const int32_t* d_active_T = nullptr)
{
    if (num_tokens <= 0 || K <= 0 || N <= 0 || a_vec == nullptr || b_vec == nullptr) {
        return;
    }
    if (d_row_scales == nullptr && d_scalar_scale == nullptr && host_scale == 0.0f) {
        return;
    }
    nemo_rank1_add_f16_inplace_kernel<<<num_tokens, 256, 0, stream>>>(
        x_in, out_io, a_vec, b_vec,
        d_row_scales, d_scalar_scale, host_scale,
        num_tokens, K, N,
        x_row_stride, out_row_stride, out_col_offset,
        d_active_T);
}

} // namespace optc::kernels::nemochonk
