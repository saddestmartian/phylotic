#pragma once
// Track D5 GPU Token Bitmask Kernel (`kernels/token_mask.cuh`)
// Applies packed 32-bit vocabulary bitmasks directly to FP32 / FP16 logit vectors on GPU
// for TVD=0 constrained decoding (`json_object` / `json_schema` FSM) in both single-row
// decode and batched `[T, V]` speculative verification.
//
// Design invariants:
//   - 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads (`nvcc -Xptxas=-v`)
//   - Exact IEEE-754 `-INFINITY` bit pattern (safe under `--use_fast_math`)
//   - Coalesced 256-thread blocks (`grid = ceil(V / 256)`, `block = 256`) with broadcast `__ldg`

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace optc::kernels {

static __global__ void __launch_bounds__(256, 4)
apply_token_bitmask_kernel(
    float* __restrict__ d_logits,
    const uint32_t* __restrict__ d_mask,
    int vocab_size)
{
    const int id = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (id >= vocab_size) return;
    const uint32_t word = __ldg(d_mask + (id >> 5));
    if (((word >> (id & 31)) & 1u) == 0u) {
        d_logits[id] = __uint_as_float(0xff800000u); // -INFINITY
    }
}

static __global__ void __launch_bounds__(256, 4)
apply_token_bitmask_fp16_kernel(
    __half* __restrict__ d_logits,
    const uint32_t* __restrict__ d_mask,
    int vocab_size)
{
    const int id = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (id >= vocab_size) return;
    const uint32_t word = __ldg(d_mask + (id >> 5));
    if (((word >> (id & 31)) & 1u) == 0u) {
        d_logits[id] = __ushort_as_half(0xfc00u); // FP16 -INFINITY
    }
}

// Batched `[n_rows, vocab_size]` bitmask application for speculative verify rows or batch decode.
// Row `r` masks `d_logits[r * logit_row_stride + id]` using `d_masks[r * mask_row_stride_words + (id >> 5)]`.
// If `d_row_active != nullptr` and `d_row_active[r] == 0`, row `r` is skipped untouched (zero overhead
// for unconstrained slots in a mixed continuous batch!).
static __global__ void __launch_bounds__(256, 4)
apply_token_bitmask_batch_kernel(
    float* __restrict__ d_logits,
    const uint32_t* __restrict__ d_masks,
    int n_rows,
    int vocab_size,
    size_t logit_row_stride,
    size_t mask_row_stride_words,
    const uint8_t* __restrict__ d_row_active)
{
    const int id  = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (row >= n_rows || id >= vocab_size) return;
    if (d_row_active != nullptr && __ldg(d_row_active + row) == 0u) return;
    const uint32_t* __restrict__ row_mask = d_masks + static_cast<size_t>(row) * mask_row_stride_words;
    const uint32_t word = __ldg(row_mask + (id >> 5));
    if (((word >> (id & 31)) & 1u) == 0u) {
        d_logits[static_cast<size_t>(row) * logit_row_stride + static_cast<size_t>(id)] =
            __uint_as_float(0xff800000u); // -INFINITY
    }
}

static __global__ void __launch_bounds__(256, 4)
apply_token_bitmask_batch_fp16_kernel(
    __half* __restrict__ d_logits,
    const uint32_t* __restrict__ d_masks,
    int n_rows,
    int vocab_size,
    size_t logit_row_stride,
    size_t mask_row_stride_words,
    const uint8_t* __restrict__ d_row_active)
{
    const int id  = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (row >= n_rows || id >= vocab_size) return;
    if (d_row_active != nullptr && __ldg(d_row_active + row) == 0u) return;
    const uint32_t* __restrict__ row_mask = d_masks + static_cast<size_t>(row) * mask_row_stride_words;
    const uint32_t word = __ldg(row_mask + (id >> 5));
    if (((word >> (id & 31)) & 1u) == 0u) {
        d_logits[static_cast<size_t>(row) * logit_row_stride + static_cast<size_t>(id)] =
            __ushort_as_half(0xfc00u); // FP16 -INFINITY
    }
}

inline void launch_apply_token_bitmask(
    float* d_logits,
    const uint32_t* d_mask,
    int vocab_size,
    cudaStream_t stream = nullptr)
{
    if (!d_logits || !d_mask || vocab_size <= 0) return;
    const unsigned int grid = static_cast<unsigned int>((vocab_size + 255) / 256);
    apply_token_bitmask_kernel<<<grid, 256u, 0, stream>>>(d_logits, d_mask, vocab_size);
}

inline void launch_apply_token_bitmask(
    __half* d_logits,
    const uint32_t* d_mask,
    int vocab_size,
    cudaStream_t stream = nullptr)
{
    if (!d_logits || !d_mask || vocab_size <= 0) return;
    const unsigned int grid = static_cast<unsigned int>((vocab_size + 255) / 256);
    apply_token_bitmask_fp16_kernel<<<grid, 256u, 0, stream>>>(d_logits, d_mask, vocab_size);
}

inline void launch_apply_token_bitmask_batch(
    float* d_logits,
    const uint32_t* d_masks,
    int n_rows,
    int vocab_size,
    size_t logit_row_stride = 0,
    size_t mask_row_stride_words = 0,
    const uint8_t* d_row_active = nullptr,
    cudaStream_t stream = nullptr)
{
    if (!d_logits || !d_masks || n_rows <= 0 || vocab_size <= 0) return;
    const size_t eff_logit_stride = (logit_row_stride > 0) ? logit_row_stride : static_cast<size_t>(vocab_size);
    const size_t eff_mask_stride  = (mask_row_stride_words > 0)
        ? mask_row_stride_words
        : static_cast<size_t>((vocab_size + 31) / 32);
    const dim3 grid(static_cast<unsigned int>((vocab_size + 255) / 256), static_cast<unsigned int>(n_rows), 1u);
    apply_token_bitmask_batch_kernel<<<grid, 256u, 0, stream>>>(
        d_logits, d_masks, n_rows, vocab_size, eff_logit_stride, eff_mask_stride, d_row_active);
}

inline void launch_apply_token_bitmask_batch(
    __half* d_logits,
    const uint32_t* d_masks,
    int n_rows,
    int vocab_size,
    size_t logit_row_stride = 0,
    size_t mask_row_stride_words = 0,
    const uint8_t* d_row_active = nullptr,
    cudaStream_t stream = nullptr)
{
    if (!d_logits || !d_masks || n_rows <= 0 || vocab_size <= 0) return;
    const size_t eff_logit_stride = (logit_row_stride > 0) ? logit_row_stride : static_cast<size_t>(vocab_size);
    const size_t eff_mask_stride  = (mask_row_stride_words > 0)
        ? mask_row_stride_words
        : static_cast<size_t>((vocab_size + 31) / 32);
    const dim3 grid(static_cast<unsigned int>((vocab_size + 255) / 256), static_cast<unsigned int>(n_rows), 1u);
    apply_token_bitmask_batch_fp16_kernel<<<grid, 256u, 0, stream>>>(
        d_logits, d_masks, n_rows, vocab_size, eff_logit_stride, eff_mask_stride, d_row_active);
}

} // namespace optc::kernels
