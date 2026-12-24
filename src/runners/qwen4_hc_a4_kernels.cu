// Dedicated sm_120a CUDA TU for Track A Rank 4 (A4) Router + Shared-Expert Gate Cross-Kernel Fusion.
// Isolated from `qwen4_backend.cu` for zero golden PTXAS delta and fast incremental rebuilds.

#include "hc_a4_fused.cuh"

namespace optc::kernels {

namespace {

std::atomic<uint64_t>& router_v4_gsh_smem_mask() noexcept {
    static std::atomic<uint64_t> mask{0ULL};
    return mask;
}

bool ensure_router_v4_gsh_smem_configured(cudaStream_t st) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return false;
    }
    const uint64_t bit = 1ULL << dev;
    if ((router_v4_gsh_smem_mask().load(std::memory_order_acquire) & bit) != 0ULL) {
        return true;
    }
    int maj = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj < 8) {
        (void)cudaGetLastError();
        return false;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaFuncSetAttribute(
            hc_a4_detail::router_gate_softmax_topk_1pass_v4_gsh_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(hc_a4_detail::kRouterV4GshSmemBytes)) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    router_v4_gsh_smem_mask().fetch_or(bit, std::memory_order_release);
    return true;
}

} // namespace

bool qwen4_a4_launch_router_v4_gsh(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_gate,
    const __nv_bfloat16* w_sh_gate,
    float*               gsh_out,
    int32_t*             raw_exp,
    float*               raw_w,
    uint8_t*             local_rank,
    int32_t*             exp_counts,
    int32_t*             cta_off,
    int T, int H, int K,
    cudaStream_t         st
) {
    using namespace hc_a4_detail;
    if (optc_a4_hc_prefill_gsh_mode() <= 0) return false;
    if (T <= 0 || H <= 0 || (H & 63) != 0 || K <= 0 || K > 8) return false;
    if (X == nullptr || W_gate == nullptr || w_sh_gate == nullptr || gsh_out == nullptr) return false;
    if (raw_exp == nullptr || raw_w == nullptr || local_rank == nullptr || exp_counts == nullptr || cta_off == nullptr) return false;
    // 16B alignment required for cp.async.cg/ca 16B and uint4 __ldg(w_sh_gate)
    if ((reinterpret_cast<uintptr_t>(X) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(W_gate) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w_sh_gate) & 15u) != 0u) {
        return false;
    }
    if (!ensure_router_v4_gsh_smem_configured(st)) return false;

    const int n_ctas = (T + 31) / 32;
    router_gate_softmax_topk_1pass_v4_gsh_kernel<<<n_ctas, 256, kRouterV4GshSmemBytes, st>>>(
        X, W_gate, w_sh_gate, gsh_out, raw_exp, raw_w, local_rank, exp_counts, cta_off, T, H, K);
    return true;
}

void qwen4_a4_ensure_ready() {
    if (hc_a4_detail::optc_a4_hc_prefill_gsh_mode() > 0) {
        (void)ensure_router_v4_gsh_smem_configured(nullptr);
    }
}

} // namespace optc::kernels
