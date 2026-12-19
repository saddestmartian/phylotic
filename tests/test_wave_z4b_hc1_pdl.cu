// Wave Z4b HC-1-PDL (`OPTC_Z4B_PRODUCER_OUT_PDL`) Unit Test & 80-Boundary Cold-L2 Microbenchmark:
//   - Verifies 0-bit exactness (`dy_bits == 0, dx_bits == 0, di_bits == 0`) + 10x CUDA Graph `diff_bits == 0`
//     across all 3 T=1 producer -> ST0_WB_RMS + HC2v2 PDL boundaries:
//       1) `moe_nvfp4_fused_t1_persist170_kernel<..., OUT_PDL=true>` -> Attn/Final HC (40 boundaries)
//       2) `mxf4_dense_gemv_t1_t2_smemx_kernel<4096, 4, 1, OUT_PDL=true>` -> MLP HC (29 boundaries)
//       3) `fp8_e4m3_gemv_t1_t2_smemx_kernel<4096, 2, 1, OUT_PDL=true>` -> MLP HC (11 boundaries)
//   - Paired 80-boundary Cold-L2 CUDA Graph benchmark (`CTL1_NO_PDL -> CAND_HC1_PDL -> CTL2_NO_PDL`)
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <type_traits>

#include "kernels/fp8_e4m3_gemm.cuh"
#include "kernels/mxf4_dense_gemm.cuh"
#include "kernels/moe_nvfp4_grouped.cuh"

using namespace optc::kernels;

#define CK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

static uint32_t lcg(uint32_t& s) { s = s * 1664525u + 1013904223u; return s; }
static float rf(uint32_t& s) { return (static_cast<float>(lcg(s) & 0xFFFFu) / 32768.0f) - 1.0f; }

template <bool DO_WB>
static void run_hc2v2(
    __nv_bfloat16* X, const __nv_bfloat16* bo, const float* pinj, const float* gam,
    const uint8_t* wd, const float* wds, const uint8_t* wu, const float* wus,
    const __nv_bfloat16* wi, __nv_bfloat16* xn, __nv_bfloat16* md, float* inj, __nv_bfloat16* y,
    cudaStream_t st
) {
    const bool has_inj = (wi != nullptr && inj != nullptr);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.stream = st; cfg.attrs = attr; cfg.numAttrs = 1;

    cfg.gridDim = dim3(4, 1, 1); cfg.blockDim = dim3(256, 1, 1);
    CK(cudaLaunchKernelEx(&cfg, hc_wb_rms_t1_y1_pdl_kernel<DO_WB, true>, X, bo, pinj, gam, xn, 1e-6f));
    cfg.gridDim = dim3(170, 1, 1); cfg.blockDim = dim3(256, 1, 1);
    CK(cudaLaunchKernelEx(&cfg, hc_fused_down_up_fp8_t1_z4s_170_pdl_kernel<false, false>,
        xn, wd, wds, has_inj ? wi : nullptr, wu, wus, static_cast<void*>(md), has_inj ? inj : nullptr, y));
}

int main() {
    constexpr int H = 2048, H4 = 8192, R = 256, NL = 80;
    constexpr int K_OPROJ = 4096, I_MOE = 512, E_MOE = 16, TOPK = 8;
    constexpr int N_G16_OP = K_OPROJ / 16, N_G16_H = H / 16, N_G16_I = I_MOE / 16;

    uint32_t rng = 0x5A4B50D1u;
    std::vector<uint8_t> h_wd(size_t(R) * H4), h_wu(size_t(H4) * R);
    std::vector<float> h_wds(R), h_wus(H4), h_gam(H4), h_pinj(4);
    std::vector<__nv_bfloat16> h_wi(4 * H4), h_x(H4), h_bo(H), h_attn_in(K_OPROJ), h_ysh(H), h_wshg(H);
    for (auto& v : h_wd) v = static_cast<uint8_t>((lcg(rng) & 0x3Fu) | ((lcg(rng) & 1u) << 7));
    for (auto& v : h_wu) v = static_cast<uint8_t>((lcg(rng) & 0x3Fu) | ((lcg(rng) & 1u) << 7));
    for (auto& v : h_wds) v = 0.02f + 0.01f * std::fabs(rf(rng));
    for (auto& v : h_wus) v = 0.02f + 0.01f * std::fabs(rf(rng));
    for (auto& v : h_gam) v = 0.8f + 0.4f * std::fabs(rf(rng));
    for (auto& v : h_wi)  v = __float2bfloat16(rf(rng) * 0.05f);
    for (auto& v : h_x)   v = __float2bfloat16(rf(rng) * 1.5f);
    for (auto& v : h_bo)  v = __float2bfloat16(rf(rng) * 0.5f);
    for (auto& v : h_attn_in) v = __float2bfloat16(rf(rng) * 0.8f);
    for (auto& v : h_ysh) v = __float2bfloat16(rf(rng) * 0.4f);
    for (auto& v : h_wshg) v = __float2bfloat16(rf(rng) * 0.05f);
    for (auto& v : h_pinj) v = rf(rng);

    std::vector<uint8_t*> d_wd(NL), d_wu(NL);
    std::vector<float*>   d_wds(NL), d_wus(NL), d_gam(NL);
    std::vector<__nv_bfloat16*> d_wi(NL);
    for (int l = 0; l < NL; ++l) {
        CK(cudaMalloc(&d_wd[l], h_wd.size()));     CK(cudaMemcpy(d_wd[l], h_wd.data(), h_wd.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wu[l], h_wu.size()));     CK(cudaMemcpy(d_wu[l], h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wds[l], h_wds.size()*4)); CK(cudaMemcpy(d_wds[l], h_wds.data(), h_wds.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wus[l], h_wus.size()*4)); CK(cudaMemcpy(d_wus[l], h_wus.data(), h_wus.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_gam[l], h_gam.size()*4)); CK(cudaMemcpy(d_gam[l], h_gam.data(), h_gam.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wi[l], h_wi.size()*2));   CK(cudaMemcpy(d_wi[l], h_wi.data(), h_wi.size()*2, cudaMemcpyHostToDevice));
    }

    __nv_bfloat16 *d_x0, *d_x, *d_bo, *d_xn, *d_md, *d_y_ref, *d_y, *d_attn_in, *d_ysh, *d_wshg, *d_moe_mid;
    float *d_pinj, *d_inj_ref, *d_inj;
    uint32_t *d_moe_sync;
    CK(cudaMalloc(&d_x0, H4*2)); CK(cudaMalloc(&d_x, H4*2)); CK(cudaMalloc(&d_bo, H*2));
    CK(cudaMalloc(&d_xn, H4*2)); CK(cudaMalloc(&d_md, R*2)); CK(cudaMalloc(&d_y_ref, H*2)); CK(cudaMalloc(&d_y, H*2));
    CK(cudaMalloc(&d_attn_in, K_OPROJ*2)); CK(cudaMalloc(&d_ysh, H*2)); CK(cudaMalloc(&d_wshg, H*2));
    CK(cudaMalloc(&d_moe_mid, TOPK * I_MOE * 2));
    CK(cudaMalloc(&d_pinj, 16)); CK(cudaMalloc(&d_inj_ref, 16)); CK(cudaMalloc(&d_inj, 16));
    CK(cudaMalloc(&d_moe_sync, 8)); CK(cudaMemset(d_moe_sync, 0, 8));
    CK(cudaMemcpy(d_x0, h_x.data(), H4*2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bo, h_bo.data(), H*2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_attn_in, h_attn_in.data(), K_OPROJ*2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ysh, h_ysh.data(), H*2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wshg, h_wshg.data(), H*2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pinj, h_pinj.data(), 16, cudaMemcpyHostToDevice));

    // Distinct Cold-L2 producer weight banks (29 MXF4 o_proj, 11 FP8 o_proj, 8 MoE banks cycled across 40 calls)
    std::vector<uint64_t> h_op_q4(size_t(H) * N_G16_OP);
    std::vector<uint8_t>  h_op_s1(size_t(H) * N_G16_OP);
    std::vector<uint8_t>  h_op_fp8(size_t(H) * K_OPROJ);
    std::vector<float>    h_op_fsc(H);
    for (auto& v : h_op_q4)  v = (uint64_t(lcg(rng)) << 32) | uint64_t(lcg(rng));
    for (auto& v : h_op_s1)  v = static_cast<uint8_t>(0x28 + (lcg(rng) & 0x0Fu));
    for (auto& v : h_op_fp8) v = static_cast<uint8_t>((lcg(rng) & 0x3Fu) | ((lcg(rng) & 1u) << 7));
    for (auto& v : h_op_fsc) v = 0.01f + 0.005f * std::fabs(rf(rng));
    float h_op_s2 = 0.004f;

    constexpr int N_MXF4 = 29, N_FP8 = 11, N_MOE_B = 8;
    std::vector<uint64_t*> d_op_q4(N_MXF4);
    std::vector<uint8_t*>  d_op_s1(N_MXF4), d_op_fp8(N_FP8);
    std::vector<float*>    d_op_fsc(N_FP8);
    float* d_op_s2;
    CK(cudaMalloc(&d_op_s2, 4)); CK(cudaMemcpy(d_op_s2, &h_op_s2, 4, cudaMemcpyHostToDevice));
    for (int i = 0; i < N_MXF4; ++i) {
        CK(cudaMalloc(&d_op_q4[i], h_op_q4.size()*8)); CK(cudaMemcpy(d_op_q4[i], h_op_q4.data(), h_op_q4.size()*8, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_op_s1[i], h_op_s1.size()));   CK(cudaMemcpy(d_op_s1[i], h_op_s1.data(), h_op_s1.size(), cudaMemcpyHostToDevice));
    }
    for (int i = 0; i < N_FP8; ++i) {
        CK(cudaMalloc(&d_op_fp8[i], h_op_fp8.size()));   CK(cudaMemcpy(d_op_fp8[i], h_op_fp8.data(), h_op_fp8.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_op_fsc[i], h_op_fsc.size()*4)); CK(cudaMemcpy(d_op_fsc[i], h_op_fsc.data(), h_op_fsc.size()*4, cudaMemcpyHostToDevice));
    }

    std::vector<uint64_t> h_wg_q4(size_t(E_MOE) * I_MOE * N_G16_H), h_wu_q4(size_t(E_MOE) * I_MOE * N_G16_H), h_wd_q4(size_t(E_MOE) * H * N_G16_I);
    std::vector<uint8_t>  h_wg_s1(size_t(E_MOE) * I_MOE * N_G16_H), h_wu_s1(size_t(E_MOE) * I_MOE * N_G16_H), h_wd_s1(size_t(E_MOE) * H * N_G16_I);
    std::vector<float>    h_moe_s2(E_MOE, 0.003f);
    for (auto& v : h_wg_q4) v = (uint64_t(lcg(rng)) << 32) | uint64_t(lcg(rng));
    for (auto& v : h_wg_s1) v = static_cast<uint8_t>(0x28 + (lcg(rng) & 0x0Fu));
    for (auto& v : h_wu_q4) v = (uint64_t(lcg(rng)) << 32) | uint64_t(lcg(rng));
    for (auto& v : h_wu_s1) v = static_cast<uint8_t>(0x28 + (lcg(rng) & 0x0Fu));
    for (auto& v : h_wd_q4) v = (uint64_t(lcg(rng)) << 32) | uint64_t(lcg(rng));
    for (auto& v : h_wd_s1) v = static_cast<uint8_t>(0x28 + (lcg(rng) & 0x0Fu));

    std::vector<uint64_t*> d_wg_q4(N_MOE_B), d_wu_q4(N_MOE_B), d_wd_q4(N_MOE_B);
    std::vector<uint8_t*>  d_wg_s1(N_MOE_B), d_wu_s1(N_MOE_B), d_wd_s1(N_MOE_B);
    float *d_wg_s2, *d_wu_s2, *d_wd_s2;
    CK(cudaMalloc(&d_wg_s2, E_MOE*4)); CK(cudaMemcpy(d_wg_s2, h_moe_s2.data(), E_MOE*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_wu_s2, E_MOE*4)); CK(cudaMemcpy(d_wu_s2, h_moe_s2.data(), E_MOE*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_wd_s2, E_MOE*4)); CK(cudaMemcpy(d_wd_s2, h_moe_s2.data(), E_MOE*4, cudaMemcpyHostToDevice));
    for (int i = 0; i < N_MOE_B; ++i) {
        CK(cudaMalloc(&d_wg_q4[i], h_wg_q4.size()*8)); CK(cudaMemcpy(d_wg_q4[i], h_wg_q4.data(), h_wg_q4.size()*8, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wg_s1[i], h_wg_s1.size()));   CK(cudaMemcpy(d_wg_s1[i], h_wg_s1.data(), h_wg_s1.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wu_q4[i], h_wu_q4.size()*8)); CK(cudaMemcpy(d_wu_q4[i], h_wu_q4.data(), h_wu_q4.size()*8, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wu_s1[i], h_wu_s1.size()));   CK(cudaMemcpy(d_wu_s1[i], h_wu_s1.data(), h_wu_s1.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wd_q4[i], h_wd_q4.size()*8)); CK(cudaMemcpy(d_wd_q4[i], h_wd_q4.data(), h_wd_q4.size()*8, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wd_s1[i], h_wd_s1.size()));   CK(cudaMemcpy(d_wd_s1[i], h_wd_s1.data(), h_wd_s1.size(), cudaMemcpyHostToDevice));
    }

    int32_t h_aexp[TOPK] = {0, 2, 4, 6, 8, 10, 12, 14};
    int32_t h_toff[TOPK + 1] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    int32_t h_tids[TOPK] = {0, 0, 0, 0, 0, 0, 0, 0};
    float   h_tw[TOPK]   = {0.20f, 0.16f, 0.14f, 0.12f, 0.11f, 0.10f, 0.09f, 0.08f};
    int32_t h_U = TOPK;
    int32_t *d_aexp, *d_toff, *d_tids, *d_U; float *d_tw;
    CK(cudaMalloc(&d_aexp, sizeof(h_aexp))); CK(cudaMemcpy(d_aexp, h_aexp, sizeof(h_aexp), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_toff, sizeof(h_toff))); CK(cudaMemcpy(d_toff, h_toff, sizeof(h_toff), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_tids, sizeof(h_tids))); CK(cudaMemcpy(d_tids, h_tids, sizeof(h_tids), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_tw,   sizeof(h_tw)));   CK(cudaMemcpy(d_tw,   h_tw,   sizeof(h_tw),   cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_U, 4));                 CK(cudaMemcpy(d_U,    &h_U,   4,              cudaMemcpyHostToDevice));

    cudaStream_t st; CK(cudaStreamCreate(&st));
    const int moe_grid = moe_dec_detail::pick_resident_grid_ctas<moe_nvfp4_fused_t1_persist170_kernel<true, 2, 1, true, true>>(128, 4, true);

    auto run_moe = [&](auto pdl_tag, int idx, cudaStream_t s) {
        constexpr bool PDL = decltype(pdl_tag)::value;
        moe_nvfp4_fused_t1_persist170_kernel<true, 2, 1, true, PDL><<<moe_grid, 128, 0, s>>>(
            d_bo, d_wg_q4[idx], d_wg_s1[idx], d_wg_s2, d_wu_q4[idx], d_wu_s1[idx], d_wu_s2,
            d_wd_q4[idx], d_wd_s1[idx], d_wd_s2, d_aexp, d_toff, d_tids, d_tw,
            d_moe_mid, d_bo, H, I_MOE, TOPK, d_moe_sync, d_U, d_ysh, d_wshg, d_pinj, d_x, nullptr);
    };
    auto run_mxf4 = [&](auto pdl_tag, int idx, cudaStream_t s) {
        constexpr bool PDL = decltype(pdl_tag)::value;
        mxf4_dense_gemv_t1_t2_smemx_kernel<4096, 4, 1, PDL><<<(H + 3) / 4, 128, 0, s>>>(
            d_attn_in, d_op_q4[idx], d_op_s1[idx], d_op_s2, d_bo, H);
    };
    auto run_fp8 = [&](auto pdl_tag, int idx, cudaStream_t s) {
        constexpr bool PDL = decltype(pdl_tag)::value;
        fp8_e4m3_gemv_t1_t2_smemx_kernel<4096, 2, 1, PDL><<<(H + 1) / 2, 64, 0, s>>>(
            d_attn_in, d_op_fp8[idx], d_op_fsc[idx], d_bo, H, nullptr);
    };

    // 1) 0-bit exactness + 10x CUDA Graph determinism for all 3 producer boundaries
    auto verify_boundary = [&](const char* tag, auto run_ref, auto run_cand) {
        std::vector<uint16_t> ry(H), rx(H4), cy(H), cx(H4);
        std::vector<uint32_t> ri(4), ci(4);

        CK(cudaMemcpy(d_x, d_x0, H4*2, cudaMemcpyDeviceToDevice));
        CK(cudaMemset(d_y_ref, 0, H*2)); CK(cudaMemset(d_inj_ref, 0, 16));
        run_ref(d_y_ref, d_inj_ref, st);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(ry.data(), d_y_ref, H*2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rx.data(), d_x, H4*2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ri.data(), d_inj_ref, 16, cudaMemcpyDeviceToHost));

        CK(cudaMemcpy(d_x, d_x0, H4*2, cudaMemcpyDeviceToDevice));
        CK(cudaMemset(d_y, 0, H*2)); CK(cudaMemset(d_inj, 0, 16));
        run_cand(d_y, d_inj, st);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(cy.data(), d_y, H*2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(cx.data(), d_x, H4*2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ci.data(), d_inj, 16, cudaMemcpyDeviceToHost));

        int dy = 0, dx = 0, di = 0;
        for (int i = 0; i < H; ++i)  if (ry[i] != cy[i]) ++dy;
        for (int i = 0; i < H4; ++i) if (rx[i] != cx[i]) ++dx;
        for (int i = 0; i < 4; ++i)  if (ri[i] != ci[i]) ++di;

        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        run_cand(d_y, d_inj, st);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(g));
        std::vector<uint16_t> gy0(H), gy(H);
        int gdiff = 0;
        for (int r = 0; r < 10; ++r) {
            CK(cudaMemcpyAsync(d_x, d_x0, H4*2, cudaMemcpyDeviceToDevice, st));
            CK(cudaGraphLaunch(ge, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(gy.data(), d_y, H*2, cudaMemcpyDeviceToHost));
            if (r == 0) gy0 = gy;
            else for (int i = 0; i < H; ++i) if (gy[i] != gy0[i]) ++gdiff;
        }
        CK(cudaGraphExecDestroy(ge));

        printf("[CHECK %-20s] dy_bits=%d dx_bits=%d di_bits=%d g10=%d\n", tag, dy, dx, di, gdiff);
        if (dy != 0 || dx != 0 || di != 0 || gdiff != 0) {
            fprintf(stderr, "FAIL: %s non-zero diff!\n", tag);
            std::exit(1);
        }
    };

    verify_boundary("MOE_PDL_TO_ATTN_HC",
        [&](__nv_bfloat16* yo, float* io, cudaStream_t s) {
            run_moe(std::false_type{}, 0, s);
            run_hc2v2<false>(d_x, nullptr, nullptr, d_gam[0], d_wd[0], d_wds[0], d_wu[0], d_wus[0], d_wi[0], d_xn, d_md, io, yo, s);
        },
        [&](__nv_bfloat16* yo, float* io, cudaStream_t s) {
            run_moe(std::true_type{}, 0, s);
            run_hc2v2<false>(d_x, nullptr, nullptr, d_gam[0], d_wd[0], d_wds[0], d_wu[0], d_wus[0], d_wi[0], d_xn, d_md, io, yo, s);
        });
    verify_boundary("MXF4_PDL_TO_MLP_HC",
        [&](__nv_bfloat16* yo, float* io, cudaStream_t s) {
            run_mxf4(std::false_type{}, 0, s);
            run_hc2v2<true>(d_x, d_bo, d_pinj, d_gam[1], d_wd[1], d_wds[1], d_wu[1], d_wus[1], d_wi[1], d_xn, d_md, io, yo, s);
        },
        [&](__nv_bfloat16* yo, float* io, cudaStream_t s) {
            run_mxf4(std::true_type{}, 0, s);
            run_hc2v2<true>(d_x, d_bo, d_pinj, d_gam[1], d_wd[1], d_wds[1], d_wu[1], d_wus[1], d_wi[1], d_xn, d_md, io, yo, s);
        });
    verify_boundary("FP8_PDL_TO_MLP_HC",
        [&](__nv_bfloat16* yo, float* io, cudaStream_t s) {
            run_fp8(std::false_type{}, 0, s);
            run_hc2v2<true>(d_x, d_bo, d_pinj, d_gam[2], d_wd[2], d_wds[2], d_wu[2], d_wus[2], d_wi[2], d_xn, d_md, io, yo, s);
        },
        [&](__nv_bfloat16* yo, float* io, cudaStream_t s) {
            run_fp8(std::true_type{}, 0, s);
            run_hc2v2<true>(d_x, d_bo, d_pinj, d_gam[2], d_wd[2], d_wds[2], d_wu[2], d_wus[2], d_wi[2], d_xn, d_md, io, yo, s);
        });

    // 2) Paired 80-Boundary Cold-L2 Microbenchmark (40 MoE + 29 MXF4 + 11 FP8 -> ST0+HC2v2)
    auto bench_graph = [&](const char* name, auto body_fn, float ref_us) -> float {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        body_fn(st);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(g));
        for (int w = 0; w < 5; ++w) CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        std::vector<float> smp;
        for (int it = 0; it < 20; ++it) {
            CK(cudaEventRecord(e0, st));
            CK(cudaGraphLaunch(ge, st));
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1));
            smp.push_back(ms * 1000.0f);
        }
        std::sort(smp.begin(), smp.end());
        const float med = smp[smp.size() / 2];
        const float mn  = smp.front();
        const float p90 = smp[(smp.size() * 9) / 10];
        if (ref_us > 0.0f) {
            printf("[BENCH %-22s] med=%7.1f us min=%7.1f p90=%7.1f delta=%+6.1f us\n", name, med, mn, p90, med - ref_us);
        } else {
            printf("[BENCH %-22s] med=%7.1f us min=%7.1f p90=%7.1f\n", name, med, mn, p90);
        }
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1)); CK(cudaGraphExecDestroy(ge));
        return med;
    };

    auto run_all_80 = [&](auto pdl_tag, cudaStream_t s) {
        int hc_i = 0;
        for (int i = 0; i < N_MXF4; ++i) {
            run_mxf4(pdl_tag, i, s);
            run_hc2v2<true>(d_x, d_bo, d_pinj, d_gam[hc_i], d_wd[hc_i], d_wds[hc_i], d_wu[hc_i], d_wus[hc_i], d_wi[hc_i], d_xn, d_md, d_inj, d_y, s);
            ++hc_i;
        }
        for (int i = 0; i < N_FP8; ++i) {
            run_fp8(pdl_tag, i, s);
            run_hc2v2<true>(d_x, d_bo, d_pinj, d_gam[hc_i], d_wd[hc_i], d_wds[hc_i], d_wu[hc_i], d_wus[hc_i], d_wi[hc_i], d_xn, d_md, d_inj, d_y, s);
            ++hc_i;
        }
        for (int i = 0; i < 40; ++i) {
            run_moe(pdl_tag, i % N_MOE_B, s);
            run_hc2v2<false>(d_x, nullptr, nullptr, d_gam[hc_i], d_wd[hc_i], d_wds[hc_i], d_wu[hc_i], d_wus[hc_i], (i == 39) ? nullptr : d_wi[hc_i], d_xn, d_md, (i == 39) ? nullptr : d_inj, d_y, s);
            ++hc_i;
        }
    };

    printf("\n--- Paired 80-Boundary Cold-L2 Microbenchmark (29 MXF4 + 11 FP8 + 40 MoE -> ST0+HC2v2) ---\n");
    const float c1 = bench_graph("ALL80_NO_PDL_CTL1", [&](cudaStream_t s) { run_all_80(std::false_type{}, s); }, 0.0f);
    const float cd = bench_graph("ALL80_HC1_PDL",     [&](cudaStream_t s) { run_all_80(std::true_type{},  s); }, c1);
    const float c2 = bench_graph("ALL80_NO_PDL_CTL2", [&](cudaStream_t s) { run_all_80(std::false_type{}, s); }, c1);
    const float ca = 0.5f * (c1 + c2);
    printf("[SUMMARY] ALL80_HC1_PDL = %.1f us vs paired CTL_AVG = %.1f us (drift=%+.1f) => DELTA = %+.1f us\n",
        cd, ca, c2 - c1, cd - ca);

    // Per-producer breakdown
    printf("\n--- Per-Producer PDL Breakdown ---\n");
    const float m0 = bench_graph("MXF4_29x_NO_PDL", [&](cudaStream_t s) {
        for (int i = 0; i < N_MXF4; ++i) {
            run_mxf4(std::false_type{}, i, s);
            run_hc2v2<true>(d_x, d_bo, d_pinj, d_gam[i], d_wd[i], d_wds[i], d_wu[i], d_wus[i], d_wi[i], d_xn, d_md, d_inj, d_y, s);
        }
    }, 0.0f);
    bench_graph("MXF4_29x_HC1_PDL", [&](cudaStream_t s) {
        for (int i = 0; i < N_MXF4; ++i) {
            run_mxf4(std::true_type{}, i, s);
            run_hc2v2<true>(d_x, d_bo, d_pinj, d_gam[i], d_wd[i], d_wds[i], d_wu[i], d_wus[i], d_wi[i], d_xn, d_md, d_inj, d_y, s);
        }
    }, m0);

    const float f0 = bench_graph("FP8_11x_NO_PDL", [&](cudaStream_t s) {
        for (int i = 0; i < N_FP8; ++i) {
            run_fp8(std::false_type{}, i, s);
            run_hc2v2<true>(d_x, d_bo, d_pinj, d_gam[29 + i], d_wd[29 + i], d_wds[29 + i], d_wu[29 + i], d_wus[29 + i], d_wi[29 + i], d_xn, d_md, d_inj, d_y, s);
        }
    }, 0.0f);
    bench_graph("FP8_11x_HC1_PDL", [&](cudaStream_t s) {
        for (int i = 0; i < N_FP8; ++i) {
            run_fp8(std::true_type{}, i, s);
            run_hc2v2<true>(d_x, d_bo, d_pinj, d_gam[29 + i], d_wd[29 + i], d_wds[29 + i], d_wu[29 + i], d_wus[29 + i], d_wi[29 + i], d_xn, d_md, d_inj, d_y, s);
        }
    }, f0);

    const float e0 = bench_graph("MOE_40x_NO_PDL", [&](cudaStream_t s) {
        for (int i = 0; i < 40; ++i) {
            run_moe(std::false_type{}, i % N_MOE_B, s);
            run_hc2v2<false>(d_x, nullptr, nullptr, d_gam[40 + i], d_wd[40 + i], d_wds[40 + i], d_wu[40 + i], d_wus[40 + i], d_wi[40 + i], d_xn, d_md, d_inj, d_y, s);
        }
    }, 0.0f);
    bench_graph("MOE_40x_HC1_PDL", [&](cudaStream_t s) {
        for (int i = 0; i < 40; ++i) {
            run_moe(std::true_type{}, i % N_MOE_B, s);
            run_hc2v2<false>(d_x, nullptr, nullptr, d_gam[40 + i], d_wd[40 + i], d_wds[40 + i], d_wu[40 + i], d_wus[40 + i], d_wi[40 + i], d_xn, d_md, d_inj, d_y, s);
        }
    }, e0);

    printf("\nALL WAVE Z4B HC-1-PDL TESTS PASSED!\n");
    return 0;
}
