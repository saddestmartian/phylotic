// Isolated sm_120a CUDA TU for Track A Rank 7 (A5): Flash-Next 125B GDN Prefill Parity Upgrade!
// Self-contained (uses `gdn_stage2_ws_a5.cuh`, zero Qwen4 TU coupling, zero LNK2005!).

#include "gdn_stage2_ws_a5.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace optc::fn_launch {

namespace {

static constexpr int kFnGdnD    = 128;
static constexpr int kFnGdnTsub = 2048;

static __global__ __launch_bounds__(128)
void fn_gdn_norm_sigmoid_gate_bf16_kernel(
    const __nv_bfloat16* __restrict__ Y_raw_bf16,
    const __half*        __restrict__ Z_in,
    const float*         __restrict__ norm_w,
    __half*              __restrict__ Y_out,
    int T, int Hv, float eps
) {
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int idx_th = static_cast<int>(blockIdx.x) * 4 + warp;
    if (idx_th >= T * Hv) return;

    const size_t base = static_cast<size_t>(idx_th) * kFnGdnD + lane * 4;
    const uint2 yraw  = *reinterpret_cast<const uint2*>(Y_raw_bf16 + base);
    const __nv_bfloat162* yb2 = reinterpret_cast<const __nv_bfloat162*>(&yraw);
    const float2 y0   = __bfloat1622float2(yb2[0]);
    const float2 y1   = __bfloat1622float2(yb2[1]);

    float ss = fmaf(y0.x, y0.x, fmaf(y0.y, y0.y, fmaf(y1.x, y1.x, y1.y * y1.y)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const float4 gw    = *reinterpret_cast<const float4*>(norm_w + lane * 4);
    const uint2 zraw   = *reinterpret_cast<const uint2*>(Z_in + base);
    const __half2* zh2 = reinterpret_cast<const __half2*>(&zraw);
    const float2 z0    = __half22float2(zh2[0]);
    const float2 z1    = __half22float2(zh2[1]);

    auto sig = [](float z) -> float { return 1.0f / (1.0f + __expf(-z)); };
    const float r0 = (y0.x * inv * gw.x) * sig(z0.x);
    const float r1 = (y0.y * inv * gw.y) * sig(z0.y);
    const float r2 = (y1.x * inv * gw.z) * sig(z1.x);
    const float r3 = (y1.y * inv * gw.w) * sig(z1.y);

    uint2 oraw;
    __half2* oh2 = reinterpret_cast<__half2*>(&oraw);
    oh2[0] = __floats2half2_rn(r0, r1);
    oh2[1] = __floats2half2_rn(r2, r3);
    *reinterpret_cast<uint2*>(Y_out + base) = oraw;
}

} // namespace

size_t gdn_ck64_v2_workspace_bytes(int max_T, int Hv) noexcept {
    const int eff_T = (std::min)(max_T, kFnGdnTsub);
    return kernels::gdn_a5::workspace_bytes(eff_T > 0 ? eff_T : 64, Hv);
}

void gdn_prefill_ck64_v2_sigmoid(
    float* S, void* ws_raw,
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const float* decay, const float* beta,
    const __half* Z_in, const float* norm_w,
    __nv_bfloat16* Y_raw_bf16, __half* Y_out,
    int T, int Hk, int Hv, float eps, cudaStream_t stream
) {
    if (T <= 0 || Hk <= 0 || Hv <= 0 || (Hv % Hk) != 0) return;
    const int s2_mode = kernels::gdn_a5::s2_mode_env();

    for (int t0 = 0; t0 < T; t0 += kFnGdnTsub) {
        const int tc = (std::min)(kFnGdnTsub, T - t0);
        const int nc = (tc + 63) / 64;
        const kernels::gdn_a5::GdnCk64V2WsPod ws = kernels::gdn_a5::bind_workspace(ws_raw, tc, Hv);

        const __nv_bfloat16* Q_sub = Q + static_cast<size_t>(t0) * Hk * kFnGdnD;
        const __nv_bfloat16* K_sub = K + static_cast<size_t>(t0) * Hk * kFnGdnD;
        const __nv_bfloat16* V_sub = V + static_cast<size_t>(t0) * Hv * kFnGdnD;
        const float* dec_sub       = decay + static_cast<size_t>(t0) * Hv;
        const float* beta_sub      = beta + static_cast<size_t>(t0) * Hv;
        const __half* Z_sub        = Z_in + static_cast<size_t>(t0) * Hv * kFnGdnD;
        __half* Y_out_sub          = Y_out + static_cast<size_t>(t0) * Hv * kFnGdnD;

        kernels::gdn_a5::launch_stage1_r3(Q_sub, K_sub, V_sub, dec_sub, beta_sub, ws, tc, Hk, Hv, nc, stream);
        if (s2_mode == 4) {
            kernels::gdn_a5::launch_stage2_ws_a5(S, Q_sub, K_sub, ws, Y_raw_bf16, tc, Hk, Hv, nc, stream);
        } else {
            kernels::gdn_a5::launch_stage2_y3(S, Q_sub, K_sub, ws, Y_raw_bf16, tc, Hk, Hv, nc, stream);
        }
        fn_gdn_norm_sigmoid_gate_bf16_kernel<<<(tc * Hv + 3) / 4, 128, 0, stream>>>(
            Y_raw_bf16, Z_sub, norm_w, Y_out_sub, tc, Hv, eps);
    }
}

} // namespace optc::fn_launch
