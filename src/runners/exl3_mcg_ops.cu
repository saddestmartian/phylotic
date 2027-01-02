// Isolated ExLlamaV3 `mcg` (0xCBAC1FED) Blackwell sm_120a TU (`src/runners/exl3_mcg_ops.cu`)
// Compiled `-rdc=false` with `#define OPTC_EXL3_CODEBOOK_MCG 1` into `optc::kernels::exl3_mcg`
// and `optc::afmoe_mcg`, completely isolated from `mul1` (`0x83DCD12D`) TUs!

#define OPTC_EXL3_CODEBOOK_MCG 1

#include "exl3_mcg_ops.hpp"
#include "exl3_mul1_gemm.cuh"
#include "afmoe_tiered_moe.cuh"

namespace optc::exl3_mcg {
namespace {

__global__ void debug_decode_mcg_states_kernel(
    const uint16_t* __restrict__ states,
    half*           __restrict__ out_f16,
    int N
) {
    const int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int i0 = pair_idx * 2;
    if (i0 >= N) return;
    const uint32_t w0 = states[i0];
    const uint32_t w1 = (i0 + 1 < N) ? states[i0 + 1] : 0u;
    const uint32_t packed = optc::kernels::exl3_mcg::detail::decode_mcg_pair_u32(w0, w1);
    const half2 h2 = *reinterpret_cast<const half2*>(&packed);
    out_f16[i0] = __low2half(h2);
    if (i0 + 1 < N) out_f16[i0 + 1] = __high2half(h2);
}

} // namespace

size_t decode_workspace_bytes(int max_T, int max_K, int max_N, int max_sk) noexcept {
    return optc::kernels::exl3_mcg::decode_workspace_bytes(max_T, max_K, max_N, max_sk);
}

size_t prefill_workspace_bytes(int max_T, int max_K, int max_N_slice) noexcept {
    return optc::kernels::exl3_mcg::prefill_workspace_bytes(max_T, max_K, max_N_slice);
}

size_t tiered_moe_workspace_bytes(const optc::tiered_moe::TieredMoeShape& shape, int max_tokens) noexcept {
    return optc::afmoe_mcg::TieredExl3MoeDispatcherT<__nv_bfloat16>::workspace_bytes(shape, max_tokens);
}

cudaError_t gemm_bf16(
    const __nv_bfloat16* X,
    const uint16_t*      trellis,
    const half*          suh,
    const half*          svh,
    __nv_bfloat16*       Y,
    int                  T,
    int                  K,
    int                  N,
    int                  bits_x2,
    void*                workspace,
    size_t               workspace_bytes,
    cudaStream_t         stream
) {
    return optc::kernels::exl3_mcg::exl3_mul1_gemm<__nv_bfloat16, __nv_bfloat16>(
        X, trellis, suh, svh, Y, T, K, N, bits_x2,
        workspace, workspace_bytes, stream, nullptr,
        optc::kernels::exl3_mcg::PrefillMode::FP16_TC);
}

cudaError_t gemm_bf16_to_f32(
    const __nv_bfloat16* X,
    const uint16_t*      trellis,
    const half*          suh,
    const half*          svh,
    float*               Y,
    int                  T,
    int                  K,
    int                  N,
    int                  bits_x2,
    void*                workspace,
    size_t               workspace_bytes,
    cudaStream_t         stream
) {
    return optc::kernels::exl3_mcg::exl3_mul1_gemm<__nv_bfloat16, float>(
        X, trellis, suh, svh, Y, T, K, N, bits_x2,
        workspace, workspace_bytes, stream, nullptr,
        optc::kernels::exl3_mcg::PrefillMode::FP16_TC);
}

cudaError_t debug_decode_mcg_states(
    const uint16_t* d_states,
    half*           d_out_f16,
    int             N,
    cudaStream_t    stream
) {
    if (N <= 0) return cudaSuccess;
    const int n_pairs = (N + 1) / 2;
    const int blk = 256;
    const int grd = (n_pairs + blk - 1) / blk;
    debug_decode_mcg_states_kernel<<<grd, blk, 0, stream>>>(d_states, d_out_f16, N);
    return cudaPeekAtLastError();
}

struct TieredExl3McgDispatcher::Impl {
    optc::afmoe_mcg::TieredExl3MoeDispatcherT<__nv_bfloat16> disp;
};

TieredExl3McgDispatcher::TieredExl3McgDispatcher() : impl_(std::make_unique<Impl>()) {}
TieredExl3McgDispatcher::~TieredExl3McgDispatcher() { release(); }

void TieredExl3McgDispatcher::init(
    const optc::tiered_moe::TieredMoeShape& shape,
    const optc::tiered_moe::ExpertSlotLayout& layout,
    int max_tokens,
    int cold_scratch_slots
) {
    impl_->disp.init(shape, layout, max_tokens, cold_scratch_slots);
}

void TieredExl3McgDispatcher::release() noexcept {
    if (impl_) impl_->disp.release();
}

void TieredExl3McgDispatcher::run_layer(
    int layer,
    int T,
    const __nv_bfloat16* d_X,
    const int32_t*       d_top_idx,
    const int32_t*       h_top_idx_opt,
    __nv_bfloat16*       d_Y_slots,
    optc::tiered_moe::Tier0VramExpertPool&  pool,
    optc::tiered_moe::Tier1HostExpertStore& tier1,
    optc::tiered_moe::Tier2NvmeExpertStore* tier2_opt,
    cudaStream_t         st_compute,
    bool                 allow_zipf_swaps,
    optc::tiered_moe::TieredMoeStepStats* out_stats
) {
    impl_->disp.run_layer(
        layer, T, d_X, d_top_idx, h_top_idx_opt, d_Y_slots,
        pool, tier1, tier2_opt, st_compute, allow_zipf_swaps, out_stats);
}

uint64_t TieredExl3McgDispatcher::bounce_copies() const noexcept {
    return impl_ ? impl_->disp.bounce_copies() : 0ULL;
}

uint64_t TieredExl3McgDispatcher::mapped_poll_hits() const noexcept {
    return impl_ ? impl_->disp.mapped_poll_hits() : 0ULL;
}

uint64_t TieredExl3McgDispatcher::mapped_poll_fallbacks() const noexcept {
    return impl_ ? impl_->disp.mapped_poll_fallbacks() : 0ULL;
}

uint64_t TieredExl3McgDispatcher::deferred_unpins() const noexcept {
    return impl_ ? impl_->disp.deferred_unpins() : 0ULL;
}

} // namespace optc::exl3_mcg
