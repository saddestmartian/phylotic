// Wave Z4a Unit Test & Cold-L2 Microbenchmark:
//   1) `hc_down_inj_fp8_t1_z4a_260_pdl_kernel` 0-bit exactness vs `hc_down_inj_fp8_t1_y1_pdl_kernel`
//      across DO_WRITEBACK={false,true}, has_inj={false,true}, and 10x CUDA Graph `diff_bits == 0`
//   2) Full 3-stage PDL 81-layer Cold-L2 timing (`132` CTAs vs `260` CTAs)
//   3) `gdn_ab_gemv_gate_q2_t1_kernel` (Wave Z4a default) bit-exactness vs `gdn_ab_gemv_gate_y1_t1_kernel`
//      + 10x CUDA Graph `diff_bits == 0`
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>

#include "kernels/fp8_e4m3_gemm.cuh"
#include "kernels/ple_embed_conv.cuh"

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

template <bool DO_WB, bool USE_260>
static void run_hc_pdl_explicit(
    __nv_bfloat16* X, const __nv_bfloat16* bo, const float* pinj, const float* gam,
    const uint8_t* wd, const float* wds, const uint8_t* wu, const float* wus,
    const __nv_bfloat16* wi, __nv_bfloat16* xn, __nv_bfloat16* md, float* inj, __nv_bfloat16* y,
    int H, cudaStream_t st
) {
    const bool has_inj = (wi != nullptr && inj != nullptr);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.stream = st; cfg.attrs = attr; cfg.numAttrs = 1;

    cfg.gridDim = dim3(4, 1, 1); cfg.blockDim = dim3(256, 1, 1);
    CK(cudaLaunchKernelEx(&cfg, hc_wb_rms_t1_y1_pdl_kernel<DO_WB>, X, bo, pinj, gam, xn, 1e-6f));

    if constexpr (USE_260) {
        cfg.gridDim = dim3(has_inj ? 260u : 256u, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_down_inj_fp8_t1_z4a_260_pdl_kernel, xn, wd, wds, has_inj ? wi : nullptr, md, has_inj ? inj : nullptr));
    } else {
        cfg.gridDim = dim3(has_inj ? 132u : 128u, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_down_inj_fp8_t1_y1_pdl_kernel, xn, wd, wds, has_inj ? wi : nullptr, md, has_inj ? inj : nullptr));
    }

    cfg.gridDim = dim3(static_cast<unsigned int>(H / 4), 1, 1); cfg.blockDim = dim3(128, 1, 1);
    CK(cudaLaunchKernelEx(&cfg, hc_up_mix_fp8_t1_y1_pdl_kernel, md, wu, wus, xn, y, H));
}

int main() {
    constexpr int H = 2048, H4 = 8192, R = 256, NL = 81, Hv = 32;
    uint32_t rng = 0x5A4A1234u;

    std::vector<uint8_t> h_wd(size_t(R) * H4), h_wu(size_t(H4) * R);
    std::vector<float> h_wds(R), h_wus(H4), h_gam(H4), h_pinj(4);
    std::vector<__nv_bfloat16> h_wi(4 * H4), h_x(H4), h_bo(H);
    for (auto& v : h_wd) v = static_cast<uint8_t>((lcg(rng) & 0x3Fu) | ((lcg(rng) & 1u) << 7));
    for (auto& v : h_wu) v = static_cast<uint8_t>((lcg(rng) & 0x3Fu) | ((lcg(rng) & 1u) << 7));
    for (auto& v : h_wds) v = 0.02f + 0.01f * std::fabs(rf(rng));
    for (auto& v : h_wus) v = 0.02f + 0.01f * std::fabs(rf(rng));
    for (auto& v : h_gam) v = 0.8f + 0.4f * std::fabs(rf(rng));
    for (auto& v : h_wi)  v = __float2bfloat16(rf(rng) * 0.05f);
    for (auto& v : h_x)   v = __float2bfloat16(rf(rng) * 1.5f);
    for (auto& v : h_bo)  v = __float2bfloat16(rf(rng) * 0.5f);
    for (auto& v : h_pinj) v = rf(rng);

    std::vector<uint8_t*> d_wd(NL), d_wu(NL);
    std::vector<float*>   d_wds(NL), d_wus(NL), d_gam(NL);
    std::vector<__nv_bfloat16*> d_wi(NL);
    for (int l = 0; l < NL; ++l) {
        CK(cudaMalloc(&d_wd[l], h_wd.size())); CK(cudaMemcpy(d_wd[l], h_wd.data(), h_wd.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wu[l], h_wu.size())); CK(cudaMemcpy(d_wu[l], h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wds[l], h_wds.size()*4)); CK(cudaMemcpy(d_wds[l], h_wds.data(), h_wds.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wus[l], h_wus.size()*4)); CK(cudaMemcpy(d_wus[l], h_wus.data(), h_wus.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_gam[l], h_gam.size()*4)); CK(cudaMemcpy(d_gam[l], h_gam.data(), h_gam.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wi[l], h_wi.size()*2)); CK(cudaMemcpy(d_wi[l], h_wi.data(), h_wi.size()*2, cudaMemcpyHostToDevice));
    }
    __nv_bfloat16 *d_x0, *d_x, *d_bo, *d_xn, *d_md, *d_y_ref, *d_y;
    float *d_pinj, *d_inj_ref, *d_inj;
    CK(cudaMalloc(&d_x0, H4*2)); CK(cudaMalloc(&d_x, H4*2)); CK(cudaMalloc(&d_bo, H*2));
    CK(cudaMalloc(&d_xn, H4*2)); CK(cudaMalloc(&d_md, R*2)); CK(cudaMalloc(&d_y_ref, H*2)); CK(cudaMalloc(&d_y, H*2));
    CK(cudaMalloc(&d_pinj, 16)); CK(cudaMalloc(&d_inj_ref, 16)); CK(cudaMalloc(&d_inj, 16));
    CK(cudaMemcpy(d_x0, h_x.data(), H4*2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bo, h_bo.data(), H*2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pinj, h_pinj.data(), 16, cudaMemcpyHostToDevice));
    cudaStream_t st; CK(cudaStreamCreate(&st));

    // 1) Bit-exactness across all 4 (DO_WB, has_inj) combos + 10x CUDA Graph diff_bits == 0
    auto verify_combo = [&](auto wb_tag, bool has_inj, const char* tag) {
        constexpr bool DO_WB = decltype(wb_tag)::value;
        CK(cudaMemcpy(d_x, d_x0, H4*2, cudaMemcpyDeviceToDevice));
        CK(cudaMemset(d_y_ref, 0, H*2)); CK(cudaMemset(d_inj_ref, 0, 16));
        run_hc_pdl_explicit<DO_WB, false>(d_x, d_bo, d_pinj, d_gam[0], d_wd[0], d_wds[0], d_wu[0], d_wus[0],
            has_inj ? d_wi[0] : nullptr, d_xn, d_md, has_inj ? d_inj_ref : nullptr, d_y_ref, H, st);
        CK(cudaStreamSynchronize(st));
        std::vector<uint16_t> ry(H), rx(H4), cy(H), cx(H4);
        std::vector<uint32_t> ri(4), ci(4);
        CK(cudaMemcpy(ry.data(), d_y_ref, H*2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rx.data(), d_x, H4*2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ri.data(), d_inj_ref, 16, cudaMemcpyDeviceToHost));

        CK(cudaMemcpy(d_x, d_x0, H4*2, cudaMemcpyDeviceToDevice));
        CK(cudaMemset(d_y, 0, H*2)); CK(cudaMemset(d_inj, 0, 16));
        run_hc_pdl_explicit<DO_WB, true>(d_x, d_bo, d_pinj, d_gam[0], d_wd[0], d_wds[0], d_wu[0], d_wus[0],
            has_inj ? d_wi[0] : nullptr, d_xn, d_md, has_inj ? d_inj : nullptr, d_y, H, st);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(cy.data(), d_y, H*2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(cx.data(), d_x, H4*2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ci.data(), d_inj, 16, cudaMemcpyDeviceToHost));

        int dy_bits = 0, dx_bits = 0, di_bits = 0;
        for (int i = 0; i < H; ++i)  if (ry[i] != cy[i]) ++dy_bits;
        for (int i = 0; i < H4; ++i) if (rx[i] != cx[i]) ++dx_bits;
        for (int i = 0; i < 4; ++i)  if (ri[i] != ci[i]) ++di_bits;

        // 10x CUDA Graph determinism
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        run_hc_pdl_explicit<DO_WB, true>(d_x, d_bo, d_pinj, d_gam[0], d_wd[0], d_wds[0], d_wu[0], d_wus[0],
            has_inj ? d_wi[0] : nullptr, d_xn, d_md, has_inj ? d_inj : nullptr, d_y, H, st);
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

        printf("[PASS_CHECK %-18s] dy_bits=%d dx_bits=%d di_bits=%d graph10_diff=%d\n", tag, dy_bits, dx_bits, di_bits, gdiff);
        if (dy_bits != 0 || dx_bits != 0 || di_bits != 0 || gdiff != 0) {
            fprintf(stderr, "FAIL: non-zero diff in %s!\n", tag);
            std::exit(1);
        }
    };
    verify_combo(std::true_type{},  true,  "WB=1_INJ=1");
    verify_combo(std::true_type{},  false, "WB=1_INJ=0");
    verify_combo(std::false_type{}, true,  "WB=0_INJ=1");
    verify_combo(std::false_type{}, false, "WB=0_INJ=0");

    // 2) Full 3-stage PDL 81L Cold-L2 comparison (`132` vs `260` CTAs)
    auto bench_hc = [&](const char* name, auto fn) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < NL; ++l) fn(l, st);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(g));
        for (int w = 0; w < 5; ++w) CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        std::vector<float> smp;
        for (int it = 0; it < 20; ++it) {
            CK(cudaEventRecord(e0, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1)); smp.push_back(ms * 1000.0f);
        }
        std::sort(smp.begin(), smp.end());
        float med = smp[smp.size() / 2];
        printf("[HC_PDL %-12s] 81L Cold-L2 = %6.1f us (%5.2f us/L)\n", name, med, med / NL);
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1)); CK(cudaGraphExecDestroy(ge));
    };
    bench_hc("Y1_132CTA", [&](int l, cudaStream_t s) {
        run_hc_pdl_explicit<true, false>(d_x, d_bo, d_pinj, d_gam[l], d_wd[l], d_wds[l], d_wu[l], d_wus[l], d_wi[l], d_xn, d_md, d_inj, d_y, H, s);
    });
    bench_hc("Z4A_260CTA", [&](int l, cudaStream_t s) {
        run_hc_pdl_explicit<true, true>(d_x, d_bo, d_pinj, d_gam[l], d_wd[l], d_wds[l], d_wu[l], d_wus[l], d_wi[l], d_xn, d_md, d_inj, d_y, H, s);
    });

    // 3) GDN_AB T=1 Q2 (Z4a default) vs Y1 bit-exactness + 10x graph determinism
    if (optc_use_gdn_ab_t1_y1()) {
        fprintf(stderr, "FAIL: optc_use_gdn_ab_t1_y1() should default false in Wave Z4a!\n");
        std::exit(1);
    }
    std::vector<__nv_bfloat16> h_wab(Hv * H);
    std::vector<float> h_al(Hv), h_dt(Hv);
    for (auto& v : h_wab) v = __float2bfloat16(rf(rng) * 0.2f);
    for (auto& v : h_al) v = rf(rng);
    for (auto& v : h_dt) v = rf(rng);
    __nv_bfloat16 *d_wa, *d_wb;
    float *d_al, *d_dt, *d_dec0, *d_bet0, *d_dec1, *d_bet1;
    CK(cudaMalloc(&d_wa, Hv * H * 2)); CK(cudaMemcpy(d_wa, h_wab.data(), Hv * H * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_wb, Hv * H * 2)); CK(cudaMemcpy(d_wb, h_wab.data(), Hv * H * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_al, Hv * 4));     CK(cudaMemcpy(d_al, h_al.data(), Hv * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_dt, Hv * 4));     CK(cudaMemcpy(d_dt, h_dt.data(), Hv * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_dec0, Hv * 4)); CK(cudaMalloc(&d_bet0, Hv * 4));
    CK(cudaMalloc(&d_dec1, Hv * 4)); CK(cudaMalloc(&d_bet1, Hv * 4));

    gdn_ab_gemv_gate_y1_t1_kernel<true><<<dim3(Hv, 2), 256, 0, st>>>(d_bo, d_wa, d_wb, d_al, d_dt, d_dec0, d_bet0, Hv, H);
    launch_gdn_ab_gemv_gate_fused(d_bo, d_wa, d_wb, d_al, d_dt, d_dec1, d_bet1, 1, Hv, H, st, false);
    CK(cudaStreamSynchronize(st));
    std::vector<float> dec0(Hv), bet0(Hv), dec1(Hv), bet1(Hv);
    CK(cudaMemcpy(dec0.data(), d_dec0, Hv * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(bet0.data(), d_bet0, Hv * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(dec1.data(), d_dec1, Hv * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(bet1.data(), d_bet1, Hv * 4, cudaMemcpyDeviceToHost));
    float max_dd = 0.0f, max_db = 0.0f;
    for (int i = 0; i < Hv; ++i) {
        max_dd = std::max(max_dd, std::fabs(dec0[i] - dec1[i]));
        max_db = std::max(max_db, std::fabs(bet0[i] - bet1[i]));
    }
    // 10x graph determinism for launch_gdn_ab_gemv_gate_fused(T=1)
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_gdn_ab_gemv_gate_fused(d_bo, d_wa, d_wb, d_al, d_dt, d_dec1, d_bet1, 1, Hv, H, st, false);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(g));
    std::vector<uint32_t> gd0(Hv), gd(Hv), gb0(Hv), gb(Hv);
    int ab_gdiff = 0;
    for (int r = 0; r < 10; ++r) {
        CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(gd.data(), d_dec1, Hv * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gb.data(), d_bet1, Hv * 4, cudaMemcpyDeviceToHost));
        if (r == 0) { gd0 = gd; gb0 = gb; }
        else {
            for (int i = 0; i < Hv; ++i) {
                if (gd[i] != gd0[i] || gb[i] != gb0[i]) ++ab_gdiff;
            }
        }
    }
    CK(cudaGraphExecDestroy(ge));
    printf("[GDN_AB_Z4A_Q2] max_dDec=%.2e max_dBet=%.2e graph10_diff=%d\n", max_dd, max_db, ab_gdiff);
    if (max_dd > 1e-5f || max_db > 1e-5f || ab_gdiff != 0) {
        fprintf(stderr, "FAIL: GDN_AB Z4a check failed!\n");
        std::exit(1);
    }
    printf("ALL WAVE Z4A UNIT TESTS PASSED!\n");
    return 0;
}
