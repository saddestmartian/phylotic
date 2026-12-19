// Wave Z4a-Salvage (Option A, Round 2) HC T=1 Unit Test & 81L Cold-L2 Microbenchmark:
//   - HC-4 (`OPTC_Z4S_HC_MID_PDL`): Mid-PDL after W_down FMA + outgoing ST2_UP PDL (0-bit exact)
//   - HC-3 (`OPTC_Z4S_HC_FP16_340=1..4`): 340-CTA balanced ST2_UP (`6/7` ch/CTA, 0B SMEM, outgoing PDL)
//     across {BF16 0-bit exact, FP16 F16x2} x {260x256T ST1_DOWN, 170x256T 1-wave ST1_DOWN}
//   - HC-2v2 (`OPTC_Z4S_HC_FUSED_170=1..4`): 170-CTA 1-wave coalesced k8=lane&7 fused W_down+W_up
//     + prefetched W_up_sc + single 128B-padded PTX-MCM ld.relaxed/ld.acquire counter + CTA-0 ST0 reset
//     across {BF16 0-bit exact, FP16 F16x2} x {16/9/8 byte-balanced, 12/13 uniform}
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <type_traits>

#include "kernels/fp8_e4m3_gemm.cuh"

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

enum class HcVariant : int {
    Z4A_260CTA = 0,
    HC4_MID_OUT_PDL,
    HC3_BF16_340_256T,
    HC3_FP16_340_256T,
    HC3_BF16_340_170ST1,
    HC3_FP16_340_170ST1,
    HC2v2_170_BAL_BF16,
    HC2v2_170_BAL_FP16,
    HC2v2_170_UNI_BF16,
    HC2v2_170_UNI_FP16
};

template <bool DO_WB>
static void run_hc_variant(
    HcVariant v,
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
    cfg.stream   = st;
    cfg.attrs    = attr;
    cfg.numAttrs = 1;

    switch (v) {
    case HcVariant::Z4A_260CTA: {
        cfg.gridDim = dim3(4, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_wb_rms_t1_y1_pdl_kernel<DO_WB, false>, X, bo, pinj, gam, xn, 1e-6f));
        cfg.gridDim = dim3(has_inj ? 260u : 256u, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_down_inj_fp8_t1_z4a_260_pdl_kernel, xn, wd, wds, has_inj ? wi : nullptr, md, has_inj ? inj : nullptr));
        cfg.gridDim = dim3(static_cast<unsigned int>(H / 4), 1, 1); cfg.blockDim = dim3(128, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_up_mix_fp8_t1_y1_pdl_kernel, md, wu, wus, xn, y, H));
        break;
    }
    case HcVariant::HC4_MID_OUT_PDL: {
        cfg.gridDim = dim3(4, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_wb_rms_t1_y1_pdl_kernel<DO_WB, false>, X, bo, pinj, gam, xn, 1e-6f));
        cfg.gridDim = dim3(has_inj ? 260u : 256u, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_down_inj_fp8_t1_z4s_260_mid_pdl_kernel, xn, wd, wds, has_inj ? wi : nullptr, md, has_inj ? inj : nullptr));
        cfg.gridDim = dim3(static_cast<unsigned int>(H / 4), 1, 1); cfg.blockDim = dim3(128, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_up_mix_fp8_t1_z4s_out_pdl_kernel, md, wu, wus, xn, y, H));
        break;
    }
    case HcVariant::HC3_BF16_340_256T: {
        cfg.gridDim = dim3(4, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_wb_rms_t1_y1_pdl_kernel<DO_WB, false>, X, bo, pinj, gam, xn, 1e-6f));
        cfg.gridDim = dim3(has_inj ? 260u : 256u, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_down_inj_fp8_t1_z4s_260_mid_pdl_kernel, xn, wd, wds, has_inj ? wi : nullptr, md, has_inj ? inj : nullptr));
        cfg.gridDim = dim3(340, 1, 1); cfg.blockDim = dim3(224, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_up_mix_fp8_t1_z4s_340_pdl_kernel<false>, static_cast<const void*>(md), wu, wus, xn, y, H));
        break;
    }
    case HcVariant::HC3_FP16_340_256T: {
        __half* m_fp16 = reinterpret_cast<__half*>(md);
        cfg.gridDim = dim3(4, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_wb_rms_t1_y1_pdl_kernel<DO_WB, false>, X, bo, pinj, gam, xn, 1e-6f));
        cfg.gridDim = dim3(has_inj ? 260u : 256u, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_down_inj_fp8_t1_z4s_260x256_fp16_pdl_kernel, xn, wd, wds, has_inj ? wi : nullptr, m_fp16, has_inj ? inj : nullptr));
        cfg.gridDim = dim3(340, 1, 1); cfg.blockDim = dim3(224, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_up_mix_fp8_t1_z4s_340_pdl_kernel<true>, static_cast<const void*>(m_fp16), wu, wus, xn, y, H));
        break;
    }
    case HcVariant::HC3_BF16_340_170ST1: {
        cfg.gridDim = dim3(4, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_wb_rms_t1_y1_pdl_kernel<DO_WB, false>, X, bo, pinj, gam, xn, 1e-6f));
        cfg.gridDim = dim3(has_inj ? 170u : 166u, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_down_inj_fp8_t1_z4s_170x256_pdl_kernel<false>, xn, wd, wds, has_inj ? wi : nullptr, static_cast<void*>(md), has_inj ? inj : nullptr));
        cfg.gridDim = dim3(340, 1, 1); cfg.blockDim = dim3(224, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_up_mix_fp8_t1_z4s_340_pdl_kernel<false>, static_cast<const void*>(md), wu, wus, xn, y, H));
        break;
    }
    case HcVariant::HC3_FP16_340_170ST1: {
        cfg.gridDim = dim3(4, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_wb_rms_t1_y1_pdl_kernel<DO_WB, false>, X, bo, pinj, gam, xn, 1e-6f));
        cfg.gridDim = dim3(has_inj ? 170u : 166u, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_down_inj_fp8_t1_z4s_170x256_pdl_kernel<true>, xn, wd, wds, has_inj ? wi : nullptr, static_cast<void*>(md), has_inj ? inj : nullptr));
        cfg.gridDim = dim3(340, 1, 1); cfg.blockDim = dim3(224, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_up_mix_fp8_t1_z4s_340_pdl_kernel<true>, static_cast<const void*>(md), wu, wus, xn, y, H));
        break;
    }
    case HcVariant::HC2v2_170_BAL_BF16: {
        cfg.gridDim = dim3(4, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_wb_rms_t1_y1_pdl_kernel<DO_WB, true>, X, bo, pinj, gam, xn, 1e-6f));
        cfg.gridDim = dim3(170, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_fused_down_up_fp8_t1_z4s_170_pdl_kernel<false, true>,
            xn, wd, wds, has_inj ? wi : nullptr, wu, wus, static_cast<void*>(md), has_inj ? inj : nullptr, y));
        break;
    }
    case HcVariant::HC2v2_170_BAL_FP16: {
        cfg.gridDim = dim3(4, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_wb_rms_t1_y1_pdl_kernel<DO_WB, true>, X, bo, pinj, gam, xn, 1e-6f));
        cfg.gridDim = dim3(170, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_fused_down_up_fp8_t1_z4s_170_pdl_kernel<true, true>,
            xn, wd, wds, has_inj ? wi : nullptr, wu, wus, static_cast<void*>(md), has_inj ? inj : nullptr, y));
        break;
    }
    case HcVariant::HC2v2_170_UNI_BF16: {
        cfg.gridDim = dim3(4, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_wb_rms_t1_y1_pdl_kernel<DO_WB, true>, X, bo, pinj, gam, xn, 1e-6f));
        cfg.gridDim = dim3(170, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_fused_down_up_fp8_t1_z4s_170_pdl_kernel<false, false>,
            xn, wd, wds, has_inj ? wi : nullptr, wu, wus, static_cast<void*>(md), has_inj ? inj : nullptr, y));
        break;
    }
    case HcVariant::HC2v2_170_UNI_FP16: {
        cfg.gridDim = dim3(4, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_wb_rms_t1_y1_pdl_kernel<DO_WB, true>, X, bo, pinj, gam, xn, 1e-6f));
        cfg.gridDim = dim3(170, 1, 1); cfg.blockDim = dim3(256, 1, 1);
        CK(cudaLaunchKernelEx(&cfg, hc_fused_down_up_fp8_t1_z4s_170_pdl_kernel<true, false>,
            xn, wd, wds, has_inj ? wi : nullptr, wu, wus, static_cast<void*>(md), has_inj ? inj : nullptr, y));
        break;
    }
    }
}

static float bf16_bits_to_f32(uint16_t u) {
    uint32_t f = static_cast<uint32_t>(u) << 16;
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

int main() {
    constexpr int H = 2048, H4 = 8192, R = 256, NL = 81;

    int dev = 0, sm_cnt = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev));
    int bps_bal_bf16 = 0, bps_bal_fp16 = 0, bps_uni_bf16 = 0, bps_uni_fp16 = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps_bal_bf16, hc_fused_down_up_fp8_t1_z4s_170_pdl_kernel<false, true>,  256, 0));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps_bal_fp16, hc_fused_down_up_fp8_t1_z4s_170_pdl_kernel<true,  true>,  256, 0));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps_uni_bf16, hc_fused_down_up_fp8_t1_z4s_170_pdl_kernel<false, false>, 256, 0));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps_uni_fp16, hc_fused_down_up_fp8_t1_z4s_170_pdl_kernel<true,  false>, 256, 0));
    printf("[CORESIDENCY] SMs=%d bps={bal_bf16:%d, bal_fp16:%d, uni_bf16:%d, uni_fp16:%d} max_ctas=%d\n",
        sm_cnt, bps_bal_bf16, bps_bal_fp16, bps_uni_bf16, bps_uni_fp16,
        std::min({bps_bal_bf16, bps_bal_fp16, bps_uni_bf16, bps_uni_fp16}) * sm_cnt);
    if (!hc_z4s_fused_170_coresident<false, true>() || !hc_z4s_fused_170_coresident<true, true>() ||
        !hc_z4s_fused_170_coresident<false, false>() || !hc_z4s_fused_170_coresident<true, false>()) {
        fprintf(stderr, "FAIL: HC-2v2 170-CTA co-residency guard failed!\n");
        return 1;
    }

    uint32_t rng = 0x5A451234u;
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
        CK(cudaMalloc(&d_wd[l], h_wd.size()));     CK(cudaMemcpy(d_wd[l], h_wd.data(), h_wd.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wu[l], h_wu.size()));     CK(cudaMemcpy(d_wu[l], h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wds[l], h_wds.size()*4)); CK(cudaMemcpy(d_wds[l], h_wds.data(), h_wds.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wus[l], h_wus.size()*4)); CK(cudaMemcpy(d_wus[l], h_wus.data(), h_wus.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_gam[l], h_gam.size()*4)); CK(cudaMemcpy(d_gam[l], h_gam.data(), h_gam.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wi[l], h_wi.size()*2));   CK(cudaMemcpy(d_wi[l], h_wi.data(), h_wi.size()*2, cudaMemcpyHostToDevice));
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

    struct VarDesc {
        HcVariant v;
        const char* name;
        bool exact_bf16;
    };
    const VarDesc variants[] = {
        {HcVariant::HC4_MID_OUT_PDL,     "HC4_MID_OUT_PDL",     true},
        {HcVariant::HC3_BF16_340_256T,   "HC3_BF16_340_256T",   true},
        {HcVariant::HC3_FP16_340_256T,   "HC3_FP16_340_256T",   false},
        {HcVariant::HC3_BF16_340_170ST1, "HC3_BF16_340_170ST1", true},
        {HcVariant::HC3_FP16_340_170ST1, "HC3_FP16_340_170ST1", false},
        {HcVariant::HC2v2_170_BAL_BF16,  "HC2v2_170_BAL_BF16",  true},
        {HcVariant::HC2v2_170_BAL_FP16,  "HC2v2_170_BAL_FP16",  false},
        {HcVariant::HC2v2_170_UNI_BF16,  "HC2v2_170_UNI_BF16",  true},
        {HcVariant::HC2v2_170_UNI_FP16,  "HC2v2_170_UNI_FP16",  false},
    };

    auto verify_variant = [&](const VarDesc& vd, auto wb_tag, bool has_inj, const char* ctag) {
        constexpr bool DO_WB = decltype(wb_tag)::value;
        CK(cudaMemcpy(d_x, d_x0, H4*2, cudaMemcpyDeviceToDevice));
        CK(cudaMemset(d_y_ref, 0, H*2)); CK(cudaMemset(d_inj_ref, 0, 16));
        run_hc_variant<DO_WB>(HcVariant::Z4A_260CTA, d_x, d_bo, d_pinj, d_gam[0], d_wd[0], d_wds[0], d_wu[0], d_wus[0],
            has_inj ? d_wi[0] : nullptr, d_xn, d_md, has_inj ? d_inj_ref : nullptr, d_y_ref, H, st);
        CK(cudaStreamSynchronize(st));
        std::vector<uint16_t> ry(H), rx(H4), cy(H), cx(H4);
        std::vector<uint32_t> ri(4), ci(4);
        CK(cudaMemcpy(ry.data(), d_y_ref, H*2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rx.data(), d_x, H4*2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ri.data(), d_inj_ref, 16, cudaMemcpyDeviceToHost));

        CK(cudaMemcpy(d_x, d_x0, H4*2, cudaMemcpyDeviceToDevice));
        CK(cudaMemset(d_y, 0, H*2)); CK(cudaMemset(d_inj, 0, 16));
        run_hc_variant<DO_WB>(vd.v, d_x, d_bo, d_pinj, d_gam[0], d_wd[0], d_wds[0], d_wu[0], d_wus[0],
            has_inj ? d_wi[0] : nullptr, d_xn, d_md, has_inj ? d_inj : nullptr, d_y, H, st);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(cy.data(), d_y, H*2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(cx.data(), d_x, H4*2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ci.data(), d_inj, 16, cudaMemcpyDeviceToHost));

        int dy_bits = 0, dx_bits = 0, di_bits = 0, n_nonfinite = 0;
        double max_abs = 0.0, dot = 0.0, nr = 0.0, nc = 0.0;
        for (int i = 0; i < H; ++i) {
            if (ry[i] != cy[i]) ++dy_bits;
            const float fr = bf16_bits_to_f32(ry[i]);
            const float fc = bf16_bits_to_f32(cy[i]);
            if (!std::isfinite(fc)) ++n_nonfinite;
            max_abs = std::max(max_abs, static_cast<double>(std::fabs(fr - fc)));
            dot += double(fr) * double(fc);
            nr  += double(fr) * double(fr);
            nc  += double(fc) * double(fc);
        }
        const double cos_sim = (nr > 0.0 && nc > 0.0) ? (dot / std::sqrt(nr * nc)) : 1.0;
        for (int i = 0; i < H4; ++i) if (rx[i] != cx[i]) ++dx_bits;
        for (int i = 0; i < 4; ++i)  if (ri[i] != ci[i]) ++di_bits;

        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        run_hc_variant<DO_WB>(vd.v, d_x, d_bo, d_pinj, d_gam[0], d_wd[0], d_wds[0], d_wu[0], d_wus[0],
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

        printf("[CHECK %-20s %-10s] dy_bits=%4d max_dY=%.2e cos=%.7f dx=%d di=%d g10=%d\n",
            vd.name, ctag, dy_bits, max_abs, cos_sim, dx_bits, di_bits, gdiff);
        if (n_nonfinite != 0 || dx_bits != 0 || di_bits != 0 || gdiff != 0) {
            fprintf(stderr, "FAIL: nonfinite=%d dx=%d di=%d g10=%d in %s %s\n", n_nonfinite, dx_bits, di_bits, gdiff, vd.name, ctag);
            std::exit(1);
        }
        if (vd.exact_bf16) {
            if (dy_bits != 0) {
                fprintf(stderr, "FAIL: expected 0-bit exact in %s %s (dy=%d)\n", vd.name, ctag, dy_bits);
                std::exit(1);
            }
        } else {
            if (max_abs > 1e-2 || cos_sim < 0.9999) {
                fprintf(stderr, "FAIL: FP16 tolerance exceeded in %s %s (max_dY=%.3e cos=%.7f)\n",
                    vd.name, ctag, max_abs, cos_sim);
                std::exit(1);
            }
        }
    };

    for (const auto& vd : variants) {
        verify_variant(vd, std::true_type{},  true,  "WB=1_INJ=1");
        verify_variant(vd, std::true_type{},  false, "WB=1_INJ=0");
        verify_variant(vd, std::false_type{}, true,  "WB=0_INJ=1");
        verify_variant(vd, std::false_type{}, false, "WB=0_INJ=0");
    }

    auto verify_chain81 = [&](const VarDesc& vd) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < NL; ++l) {
            run_hc_variant<true>(vd.v, d_x, d_bo, d_pinj, d_gam[l], d_wd[l], d_wds[l], d_wu[l], d_wus[l],
                d_wi[l], d_xn, d_md, d_inj, d_y, H, st);
        }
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
        printf("[CHAIN81 %-20s] graph10_diff=%d\n", vd.name, gdiff);
        if (gdiff != 0) {
            fprintf(stderr, "FAIL: 81L chained graph10_diff=%d in %s!\n", gdiff, vd.name);
            std::exit(1);
        }
    };
    for (const auto& vd : variants) verify_chain81(vd);

    float ctl_med = 0.0f;
    auto bench_variant = [&](HcVariant v, const char* name, bool is_ctl) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < NL; ++l) {
            run_hc_variant<true>(v, d_x, d_bo, d_pinj, d_gam[l], d_wd[l], d_wds[l], d_wu[l], d_wus[l],
                d_wi[l], d_xn, d_md, d_inj, d_y, H, st);
        }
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
        if (is_ctl) ctl_med = med;
        const float delta = med - ctl_med;
        printf("[BENCH81 %-20s] med=%6.1f us (%5.2f us/L) min=%6.1f p90=%6.1f delta=%+6.1f us\n",
            name, med, med / NL, mn, p90, delta);
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1)); CK(cudaGraphExecDestroy(ge));
    };

    printf("\n--- 81-Layer Cold-L2 Microbenchmark (Round 2, 20 iters, CUDA Graph) ---\n");
    bench_variant(HcVariant::Z4A_260CTA, "Z4A_260CTA_CTL1", true);
    for (const auto& vd : variants) {
        bench_variant(vd.v, vd.name, false);
    }
    bench_variant(HcVariant::Z4A_260CTA, "Z4A_260CTA_CTL2", false);

    printf("\nALL WAVE Z4A-SALVAGE HC ROUND-2 TESTS PASSED!\n");
    return 0;
}
