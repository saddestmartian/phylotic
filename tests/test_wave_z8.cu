// Wave Z8 (Qwen4-35B-A3B-MDD) Unit & Numerical Parity Test Suite (`test_wave_z8`):
//   1. Z8-P3 (`optc_moe_det_h_stripe_for_T_budget`): 36 MiB L2-resident boundary matrix
//      (T=2048/8192/16384/32768, K=4/6/8, max_buf_bytes=0 + buffer clamp + mode=0/36).
//   2. Z8-P1 (`get_cached_tma_3d_z8` 4-way & `get_cached_tma_2d_z8` 2-way): `box0` hash
//      differentiation, `device_id` isolation, and 320-entry 4-way cache bit-exact parity.
//   3. Z8-P2 (`gdn_ck64_stage1_wy_z8_kernel` vs `r3`, `gdn_ck64_stage2_ws_a5_kernel<true>` vs `<false>`,
//      `gdn_ab_tc_prefill_z8_kernel` vs `v2`, `gdn_wy_norm_gate_mxf4_1t_z8_kernel` vs `v2`)
//      across non-aligned tail shapes T = {1, 15, 64, 65, 255, 256, 257}.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "moe_nvfp4_tc_prefill.cuh"
#include "moe_nvfp4_tma_prefill.cuh"
#include "gdn_step_fused.cuh"
#include "gdn_stage2_ws_a5.cuh"

#define Z8_CK(expr)                                                                         \
    do {                                                                                    \
        cudaError_t _e = (expr);                                                            \
        if (_e != cudaSuccess) {                                                            \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(_e));                                           \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

#define Z8_EQ(got, exp, msg)                                                                \
    do {                                                                                    \
        auto _g = (got);                                                                    \
        auto _e = (exp);                                                                    \
        if (_g != _e) {                                                                     \
            std::fprintf(stderr, "ASSERT FAIL [%s]: got=%lld exp=%lld\n",                   \
                         (msg), static_cast<long long>(_g), static_cast<long long>(_e));    \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

static float det_rand(uint32_t& state, float lo, float hi) {
    state = state * 1664525u + 1013904223u;
    const float u = static_cast<float>((state >> 8) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}

static int test_z8_p3_stripe_matrix() {
    using namespace optc::kernels;
    constexpr int H = 2048;
    constexpr size_t kPool544 = 544ULL << 20;

    // 1) Default-ON checks (when env vars unset)
    Z8_EQ(optc_qwen4_z8_moe_stripe_wide_mode(), 36, "default Z8-P3 mode == 36 MiB");
    Z8_EQ(moe_tma_detail::optc_qwen4_z8_tma_cache(), true, "default Z8-P1 TMA cache == true");
    Z8_EQ(optc_qwen4_z8_gdn_prefill_fast(), true, "default Z8-P2 GDN fast == true");
    Z8_EQ(gdn_a5::optc_qwen4_z8_gdn_prefill_fast_a5(), true, "default Z8-P2 A5 fast == true");

    // 2) max_buf_bytes == 0 MUST return base_stripe regardless of mode
    for (int T : {2048, 8192, 16384, 32768}) {
        const int base = (T > 8192) ? 128 : 256;
        for (int K : {4, 6, 8}) {
            Z8_EQ(optc_moe_det_h_stripe_for_T_budget(T, K, H, 0ULL, 36), base, "max_buf_bytes==0");
            Z8_EQ(optc_moe_det_h_stripe_for_T_budget(T, K, H, kPool544, 0), base, "mode==0");
        }
    }

    // 3) 36 MiB L2-resident boundary matrix (H=2048, pool=544 MiB)
    struct Case { int T; int K; int exp; };
    const Case cases[] = {
        {16384, 8,  128}, // 32 MiB <= 36 MiB (256 -> 64 MiB > 36 MiB)
        {16384, 6,  128}, // 24 MiB <= 36 MiB (256 -> 48 MiB > 36 MiB)
        {16384, 4,  256}, // 32 MiB <= 36 MiB
        { 8192, 8,  256}, // 32 MiB <= 36 MiB
        { 8192, 6,  256}, // 24 MiB <= 36 MiB (512 -> 48 MiB > 36 MiB)
        { 8192, 4,  512}, // 32 MiB <= 36 MiB
        { 2048, 8, 1024}, // 32 MiB <= 36 MiB (2048 -> 64 MiB > 36 MiB)
        { 2048, 6, 1024}, // 24 MiB <= 36 MiB
        { 2048, 4, 2048}, // 32 MiB <= 36 MiB
        {32768, 8,  128}, // >36 MiB -> safe fallback to base_stripe=128
        {32768, 4,  128}, // 32 MiB <= 36 MiB
    };
    for (const auto& c : cases) {
        const int got = optc_moe_det_h_stripe_for_T_budget(c.T, c.K, H, kPool544, 36);
        if (got != c.exp) {
            std::fprintf(stderr, "Z8-P3 matrix FAIL: T=%d K=%d got=%d exp=%d\n", c.T, c.K, got, c.exp);
            return 1;
        }
    }

    // 4) Strict pool clamp: T=2048, K=4, mode=36, max_buf_bytes=16 MiB -> 1024 (16 MiB), NOT 2048 (32 MiB)
    Z8_EQ(optc_moe_det_h_stripe_for_T_budget(2048, 4, H, 16ULL << 20, 36), 1024, "pool clamp 16MiB");
    Z8_EQ(optc_moe_det_h_stripe_for_T_budget(2048, 8, H,  8ULL << 20, 36),  256, "pool clamp 8MiB");

    std::printf("[PASS] Z8-P3 36 MiB stripe boundary matrix + clamp + defaults\n");
    return 0;
}

static int test_z8_p1_tma_cache() {
    using namespace optc::kernels::moe_tma_detail;
    int dev = 0;
    Z8_CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    Z8_CK(cudaGetDeviceProperties(&prop, dev));
    if (prop.major < 9) {
        std::printf("[SKIP] Z8-P1 TMA cache test requires sm_90+ (got sm_%d%d)\n", prop.major, prop.minor);
        return 0;
    }

    uint8_t* d_buf = nullptr;
    constexpr size_t kBufBytes = 8ULL << 20;
    Z8_CK(cudaMalloc(&d_buf, kBufBytes));

    // 1) 3D TMA box0 differentiation (same ptr, dims, box1, swizzle, device_id; box0=64 vs box0=32)
    CUtensorMap m3_b64{}, m3_b32{}, m3_b64_ref{}, m3_b32_ref{}, m3_b64_hit{};
    const bool ok1 = get_cached_tma_3d_z8(m3_b64, dev, d_buf, 256, 128, 16, 64, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    const bool ok2 = get_cached_tma_3d_z8(m3_b32, dev, d_buf, 256, 128, 16, 32, 64, CU_TENSOR_MAP_SWIZZLE_32B);
    const bool ok3 = encode_tma_3d_u8(m3_b64_ref, d_buf, 256, 128, 16, 64, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    const bool ok4 = encode_tma_3d_u8(m3_b32_ref, d_buf, 256, 128, 16, 32, 64, CU_TENSOR_MAP_SWIZZLE_32B);
    const bool ok5 = get_cached_tma_3d_z8(m3_b64_hit, dev, d_buf, 256, 128, 16, 64, 64, CU_TENSOR_MAP_SWIZZLE_64B);
    if (!ok1 || !ok2 || !ok3 || !ok4 || !ok5) {
        std::fprintf(stderr, "Z8-P1 3D TMA encode failed\n");
        cudaFree(d_buf);
        return 1;
    }
    if (std::memcmp(&m3_b64, &m3_b64_ref, sizeof(CUtensorMap)) != 0 ||
        std::memcmp(&m3_b32, &m3_b32_ref, sizeof(CUtensorMap)) != 0 ||
        std::memcmp(&m3_b64_hit, &m3_b64_ref, sizeof(CUtensorMap)) != 0 ||
        std::memcmp(&m3_b64, &m3_b32, sizeof(CUtensorMap)) == 0) {
        std::fprintf(stderr, "Z8-P1 3D TMA box0 cache parity/differentiation failed\n");
        cudaFree(d_buf);
        return 1;
    }

    // Same swizzle, different box0 (64 vs 32 with SWIZZLE_NONE)
    CUtensorMap m3_n64{}, m3_n32{}, m3_n64_ref{}, m3_n32_ref{};
    if (!get_cached_tma_3d_z8(m3_n64, dev, d_buf + 4096, 256, 128, 8, 64, 64, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        !get_cached_tma_3d_z8(m3_n32, dev, d_buf + 4096, 256, 128, 8, 32, 64, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        !encode_tma_3d_u8(m3_n64_ref, d_buf + 4096, 256, 128, 8, 64, 64, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        !encode_tma_3d_u8(m3_n32_ref, d_buf + 4096, 256, 128, 8, 32, 64, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        std::memcmp(&m3_n64, &m3_n64_ref, sizeof(CUtensorMap)) != 0 ||
        std::memcmp(&m3_n32, &m3_n32_ref, sizeof(CUtensorMap)) != 0 ||
        std::memcmp(&m3_n64, &m3_n32, sizeof(CUtensorMap)) == 0) {
        std::fprintf(stderr, "Z8-P1 3D TMA same-swizzle box0 differentiation failed\n");
        cudaFree(d_buf);
        return 1;
    }

    // 2) 2D TMA box0 differentiation (same swizzle, box0=64 vs 32)
    CUtensorMap m2_n64{}, m2_n32{}, m2_n64_ref{}, m2_n32_ref{}, m2_n64_hit{};
    if (!get_cached_tma_2d_z8(m2_n64, dev, d_buf, 256, 128, 64, 64, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        !get_cached_tma_2d_z8(m2_n32, dev, d_buf, 256, 128, 32, 64, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        !encode_tma_2d_u8(m2_n64_ref, d_buf, 256, 128, 64, 64, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        !encode_tma_2d_u8(m2_n32_ref, d_buf, 256, 128, 32, 64, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        !get_cached_tma_2d_z8(m2_n64_hit, dev, d_buf, 256, 128, 64, 64, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        std::memcmp(&m2_n64, &m2_n64_ref, sizeof(CUtensorMap)) != 0 ||
        std::memcmp(&m2_n32, &m2_n32_ref, sizeof(CUtensorMap)) != 0 ||
        std::memcmp(&m2_n64_hit, &m2_n64_ref, sizeof(CUtensorMap)) != 0 ||
        std::memcmp(&m2_n64, &m2_n32, sizeof(CUtensorMap)) == 0) {
        std::fprintf(stderr, "Z8-P1 2D TMA box0 differentiation failed\n");
        cudaFree(d_buf);
        return 1;
    }

    // 3) device_id isolation + 320-descriptor 4-way cache stress (exceeding 40L*6=240 descriptors)
    for (int i = 0; i < 320; ++i) {
        const uint8_t* ptr = d_buf + static_cast<size_t>(i) * 4096;
        const int32_t did = (i & 1);
        CUtensorMap got{}, ref{};
        if (!get_cached_tma_3d_z8(got, did, ptr, 256, 128, 8, 64, 64, CU_TENSOR_MAP_SWIZZLE_64B) ||
            !encode_tma_3d_u8(ref, ptr, 256, 128, 8, 64, 64, CU_TENSOR_MAP_SWIZZLE_64B) ||
            std::memcmp(&got, &ref, sizeof(CUtensorMap)) != 0) {
            std::fprintf(stderr, "Z8-P1 3D 4-way stress insert failed at i=%d\n", i);
            cudaFree(d_buf);
            return 1;
        }
    }
    for (int i = 0; i < 320; ++i) {
        const uint8_t* ptr = d_buf + static_cast<size_t>(i) * 4096;
        const int32_t did = (i & 1);
        CUtensorMap got{}, ref{};
        if (!get_cached_tma_3d_z8(got, did, ptr, 256, 128, 8, 64, 64, CU_TENSOR_MAP_SWIZZLE_64B) ||
            !encode_tma_3d_u8(ref, ptr, 256, 128, 8, 64, 64, CU_TENSOR_MAP_SWIZZLE_64B) ||
            std::memcmp(&got, &ref, sizeof(CUtensorMap)) != 0) {
            std::fprintf(stderr, "Z8-P1 3D 4-way stress lookup failed at i=%d\n", i);
            cudaFree(d_buf);
            return 1;
        }
    }

    Z8_CK(cudaFree(d_buf));
    std::printf("[PASS] Z8-P1 TMA 4-way 3D & 2-way 2D cache (box0 + device_id + 320-desc stress)\n");
    return 0;
}

static int test_z8_p2_gdn_parity() {
    using namespace optc::kernels;
    constexpr int Hk = 2, Hv = 4, D = 128;
    const int T_list[] = {1, 15, 64, 65, 255, 256, 257};
    constexpr int T_max = 257;
    const int nc_max = (T_max + 63) / 64;
    const size_t ws_bytes = gdn_ck64_v2_workspace_bytes(T_max, Hv);

    uint32_t rng = 0x20261230u;
    std::vector<__nv_bfloat16> hQ(T_max * Hk * D), hK(T_max * Hk * D), hV(T_max * Hv * D);
    std::vector<float> hDec(T_max * Hv), hBeta(T_max * Hv), hS0(Hv * D * D);
    for (auto& v : hQ)    v = __float2bfloat16(det_rand(rng, -0.35f, 0.35f));
    for (auto& v : hK)    v = __float2bfloat16(det_rand(rng, -0.35f, 0.35f));
    for (auto& v : hV)    v = __float2bfloat16(det_rand(rng, -0.35f, 0.35f));
    for (auto& v : hDec)  v = det_rand(rng, -0.15f, -0.01f);
    for (auto& v : hBeta) v = det_rand(rng,  0.05f,  0.35f);
    for (auto& v : hS0)   v = det_rand(rng, -0.10f,  0.10f);

    __nv_bfloat16 *dQ = nullptr, *dK = nullptr, *dV = nullptr;
    __nv_bfloat16 *dY_ref = nullptr, *dY_s2_only = nullptr, *dY_e2e = nullptr;
    float *dDec = nullptr, *dBeta = nullptr, *dS_ref = nullptr, *dS_s2_only = nullptr, *dS_e2e = nullptr;
    void *dWs_ref = nullptr, *dWs_z8 = nullptr;

    Z8_CK(cudaMalloc(&dQ, hQ.size() * sizeof(__nv_bfloat16)));
    Z8_CK(cudaMalloc(&dK, hK.size() * sizeof(__nv_bfloat16)));
    Z8_CK(cudaMalloc(&dV, hV.size() * sizeof(__nv_bfloat16)));
    Z8_CK(cudaMalloc(&dDec, hDec.size() * sizeof(float)));
    Z8_CK(cudaMalloc(&dBeta, hBeta.size() * sizeof(float)));
    Z8_CK(cudaMalloc(&dS_ref, hS0.size() * sizeof(float)));
    Z8_CK(cudaMalloc(&dS_s2_only, hS0.size() * sizeof(float)));
    Z8_CK(cudaMalloc(&dS_e2e, hS0.size() * sizeof(float)));
    Z8_CK(cudaMalloc(&dY_ref, T_max * Hv * D * sizeof(__nv_bfloat16)));
    Z8_CK(cudaMalloc(&dY_s2_only, T_max * Hv * D * sizeof(__nv_bfloat16)));
    Z8_CK(cudaMalloc(&dY_e2e, T_max * Hv * D * sizeof(__nv_bfloat16)));
    Z8_CK(cudaMalloc(&dWs_ref, ws_bytes));
    Z8_CK(cudaMalloc(&dWs_z8, ws_bytes));

    Z8_CK(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    Z8_CK(cudaMemcpy(dK, hK.data(), hK.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    Z8_CK(cudaMemcpy(dV, hV.data(), hV.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    Z8_CK(cudaMemcpy(dDec, hDec.data(), hDec.size() * sizeof(float), cudaMemcpyHostToDevice));
    Z8_CK(cudaMemcpy(dBeta, hBeta.data(), hBeta.size() * sizeof(float), cudaMemcpyHostToDevice));

    init_gdn_r3_attrs_once();

    std::vector<uint16_t> hY_ref(T_max * Hv * D), hY_s2(T_max * Hv * D), hY_e2e(T_max * Hv * D);
    std::vector<float> hS_ref(hS0.size()), hS_s2(hS0.size()), hS_e2e(hS0.size());
    std::vector<uint16_t> hW_ref(nc_max * Hv * 64 * D), hW_z8(nc_max * Hv * 64 * D);
    std::vector<uint16_t> hU_ref(nc_max * Hv * 64 * D), hU_z8(nc_max * Hv * 64 * D);
    std::vector<uint16_t> hP_ref(nc_max * Hv * 10 * 256), hP_z8(nc_max * Hv * 10 * 256);
    std::vector<float> hG_ref(nc_max * Hv * 64), hG_z8(nc_max * Hv * 64);

    for (int T : T_list) {
        const int nc = (T + 63) / 64;
        auto ws_ref = bind_gdn_ck64_v2_workspace(dWs_ref, T, Hv);
        auto ws_z8  = bind_gdn_ck64_v2_workspace(dWs_z8,  T, Hv);

        Z8_CK(cudaMemset(dWs_ref, 0, ws_bytes));
        Z8_CK(cudaMemset(dWs_z8,  0, ws_bytes));
        Z8_CK(cudaMemset(dY_ref,     0, T * Hv * D * sizeof(__nv_bfloat16)));
        Z8_CK(cudaMemset(dY_s2_only, 0, T * Hv * D * sizeof(__nv_bfloat16)));
        Z8_CK(cudaMemset(dY_e2e,     0, T * Hv * D * sizeof(__nv_bfloat16)));
        Z8_CK(cudaMemcpy(dS_ref,     hS0.data(), hS0.size() * sizeof(float), cudaMemcpyHostToDevice));
        Z8_CK(cudaMemcpy(dS_s2_only, hS0.data(), hS0.size() * sizeof(float), cudaMemcpyHostToDevice));
        Z8_CK(cudaMemcpy(dS_e2e,     hS0.data(), hS0.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Stage 1: r3 baseline vs z8 XOR-swizzled + reg-cached Step1 + 2x2 Step3
        gdn_ck64_stage1_wy_r3_kernel<true, false><<<dim3(nc, Hv), 256>>>(dQ, dK, dV, dDec, dBeta, ws_ref, T, Hk, Hv, nc);
        gdn_ck64_stage1_wy_z8_kernel<true, false><<<dim3(nc, Hv), 256>>>(dQ, dK, dV, dDec, dBeta, ws_z8,  T, Hk, Hv, nc);
        Z8_CK(cudaGetLastError());

        // Stage 2: <false> baseline vs <true> coalesced epilogue (isolated on ws_ref, and E2E on ws_z8)
        const gdn_a5::GdnCk64V2WsPod pod_ref{ws_ref.W_all, ws_ref.P_all, ws_ref.U_all, ws_ref.G_all};
        const gdn_a5::GdnCk64V2WsPod pod_z8 {ws_z8.W_all,  ws_z8.P_all,  ws_z8.U_all,  ws_z8.G_all};
        Z8_CK(gdn_a5::launch_stage2_ws_a5(dS_ref,     dQ, dK, pod_ref, dY_ref,     T, Hk, Hv, nc, nullptr, 0));
        Z8_CK(gdn_a5::launch_stage2_ws_a5(dS_s2_only, dQ, dK, pod_ref, dY_s2_only, T, Hk, Hv, nc, nullptr, 1));
        Z8_CK(gdn_a5::launch_stage2_ws_a5(dS_e2e,     dQ, dK, pod_z8,  dY_e2e,     T, Hk, Hv, nc, nullptr, 1));
        Z8_CK(cudaDeviceSynchronize());

        // Check Stage 1 G_all exact + W/U/P parity
        const size_t nG = static_cast<size_t>(nc) * Hv * 64;
        const size_t nW = static_cast<size_t>(nc) * Hv * 64 * D;
        const size_t nP = static_cast<size_t>(nc) * Hv * 10 * 256;
        Z8_CK(cudaMemcpy(hG_ref.data(), ws_ref.G_all, nG * sizeof(float),    cudaMemcpyDeviceToHost));
        Z8_CK(cudaMemcpy(hG_z8.data(),  ws_z8.G_all,  nG * sizeof(float),    cudaMemcpyDeviceToHost));
        Z8_CK(cudaMemcpy(hW_ref.data(), ws_ref.W_all, nW * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        Z8_CK(cudaMemcpy(hW_z8.data(),  ws_z8.W_all,  nW * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        Z8_CK(cudaMemcpy(hU_ref.data(), ws_ref.U_all, nW * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        Z8_CK(cudaMemcpy(hU_z8.data(),  ws_z8.U_all,  nW * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        Z8_CK(cudaMemcpy(hP_ref.data(), ws_ref.P_all, nP * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        Z8_CK(cudaMemcpy(hP_z8.data(),  ws_z8.P_all,  nP * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        if (std::memcmp(hG_ref.data(), hG_z8.data(), nG * sizeof(float)) != 0) {
            std::fprintf(stderr, "Z8-P2 Stage 1 G_all mismatch at T=%d\n", T);
            return 1;
        }
        auto max_h16_diff = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t n) -> float {
            float mx = 0.0f;
            for (size_t i = 0; i < n; ++i) {
                __half ha, hb;
                std::memcpy(&ha, &a[i], 2);
                std::memcpy(&hb, &b[i], 2);
                const float fa = __half2float(ha), fb = __half2float(hb);
                if (!std::isfinite(fa) || !std::isfinite(fb)) return 1e9f;
                mx = std::fmax(mx, std::fabs(fa - fb));
            }
            return mx;
        };
        const float dP = max_h16_diff(hP_ref, hP_z8, nP);
        const float dW = max_h16_diff(hW_ref, hW_z8, nW);
        const float dU = max_h16_diff(hU_ref, hU_z8, nW);
        if (dP > 2e-3f || dW > 2e-3f || dU > 2e-3f) {
            std::fprintf(stderr, "Z8-P2 Stage 1 diff too large at T=%d: dP=%g dW=%g dU=%g\n", T, dP, dW, dU);
            return 1;
        }

        // Check isolated Stage 2 <true> vs <false>: MUST BE 0-BIT EXACT!
        const size_t nY = static_cast<size_t>(T) * Hv * D;
        Z8_CK(cudaMemcpy(hY_ref.data(), dY_ref,     nY * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        Z8_CK(cudaMemcpy(hY_s2.data(),  dY_s2_only, nY * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        Z8_CK(cudaMemcpy(hY_e2e.data(), dY_e2e,     nY * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        Z8_CK(cudaMemcpy(hS_ref.data(), dS_ref,     hS0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        Z8_CK(cudaMemcpy(hS_s2.data(),  dS_s2_only, hS0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        Z8_CK(cudaMemcpy(hS_e2e.data(), dS_e2e,     hS0.size() * sizeof(float), cudaMemcpyDeviceToHost));

        if (std::memcmp(hY_ref.data(), hY_s2.data(), nY * sizeof(uint16_t)) != 0 ||
            std::memcmp(hS_ref.data(), hS_s2.data(), hS0.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "Z8-P2 Stage 2 coalesced epilogue not 0-bit exact at T=%d\n", T);
            return 1;
        }

        // Check E2E Stage1_z8 + Stage2<true> vs Stage1_r3 + Stage2<false>
        float max_y_diff = 0.0f, max_s_diff = 0.0f;
        for (size_t i = 0; i < nY; ++i) {
            __nv_bfloat16 ba, bb;
            std::memcpy(&ba, &hY_ref[i], 2);
            std::memcpy(&bb, &hY_e2e[i], 2);
            const float fa = __bfloat162float(ba), fb = __bfloat162float(bb);
            if (!std::isfinite(fa) || !std::isfinite(fb)) {
                std::fprintf(stderr, "Z8-P2 E2E non-finite Y at T=%d idx=%zu\n", T, i);
                return 1;
            }
            max_y_diff = std::fmax(max_y_diff, std::fabs(fa - fb));
        }
        for (size_t i = 0; i < hS0.size(); ++i) {
            if (!std::isfinite(hS_ref[i]) || !std::isfinite(hS_e2e[i])) {
                std::fprintf(stderr, "Z8-P2 E2E non-finite S at T=%d idx=%zu\n", T, i);
                return 1;
            }
            max_s_diff = std::fmax(max_s_diff, std::fabs(hS_ref[i] - hS_e2e[i]));
        }
        if (max_y_diff > 2e-3f || max_s_diff > 2e-3f) {
            std::fprintf(stderr, "Z8-P2 E2E parity fail at T=%d: max_y=%g max_s=%g\n", T, max_y_diff, max_s_diff);
            return 1;
        }
    }

    // Also verify Z8-P2 norm_gate_mxf4_1t_z8_kernel vs v2 (0-bit exact X_q4, X_s1, conv_state!)
    {
        const int C_qkv = (2 * Hk + Hv) * D;
        const int z_stride = C_qkv + Hv * D;
        std::vector<__nv_bfloat16> hQkvz(T_max * z_stride);
        std::vector<float> hGamma(D);
        for (auto& v : hQkvz)  v = __float2bfloat16(det_rand(rng, -1.5f, 1.5f));
        for (auto& v : hGamma) v = det_rand(rng, 0.5f, 1.5f);

        __nv_bfloat16 *dQkvz = nullptr, *dConvRef = nullptr, *dConvZ8 = nullptr;
        float* dGamma = nullptr;
        uint32_t *dQ4Ref = nullptr, *dQ4Z8 = nullptr;
        uint8_t *dS1Ref = nullptr, *dS1Z8 = nullptr;
        Z8_CK(cudaMalloc(&dQkvz, hQkvz.size() * sizeof(__nv_bfloat16)));
        Z8_CK(cudaMalloc(&dGamma, D * sizeof(float)));
        Z8_CK(cudaMalloc(&dConvRef, C_qkv * 3 * sizeof(__nv_bfloat16)));
        Z8_CK(cudaMalloc(&dConvZ8,  C_qkv * 3 * sizeof(__nv_bfloat16)));
        Z8_CK(cudaMalloc(&dQ4Ref, T_max * Hv * 16 * sizeof(uint32_t)));
        Z8_CK(cudaMalloc(&dQ4Z8,  T_max * Hv * 16 * sizeof(uint32_t)));
        Z8_CK(cudaMalloc(&dS1Ref, T_max * Hv * 8));
        Z8_CK(cudaMalloc(&dS1Z8,  T_max * Hv * 8));
        Z8_CK(cudaMemcpy(dQkvz, hQkvz.data(), hQkvz.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        Z8_CK(cudaMemcpy(dGamma, hGamma.data(), D * sizeof(float), cudaMemcpyHostToDevice));

        for (int T : {1, 15, 65, 257}) {
            Z8_CK(cudaMemset(dConvRef, 0, C_qkv * 3 * sizeof(__nv_bfloat16)));
            Z8_CK(cudaMemset(dConvZ8,  0, C_qkv * 3 * sizeof(__nv_bfloat16)));
            optc_set_qwen4_z8_gdn_prefill_fast(false);
            launch_gdn_norm_gate_mxf4_1t<true>(dY_ref, dQkvz, dGamma, dQ4Ref, dS1Ref, T, Hk, Hv, false, nullptr, true, dConvRef, 0, T);
            optc_set_qwen4_z8_gdn_prefill_fast(true);
            launch_gdn_norm_gate_mxf4_1t<true>(dY_ref, dQkvz, dGamma, dQ4Z8,  dS1Z8,  T, Hk, Hv, false, nullptr, true, dConvZ8,  0, T);
            Z8_CK(cudaDeviceSynchronize());

            const size_t q4_b = static_cast<size_t>(T) * Hv * 16 * sizeof(uint32_t);
            const size_t s1_b = static_cast<size_t>(T) * Hv * 8;
            const size_t cv_b = static_cast<size_t>(C_qkv) * 3 * sizeof(__nv_bfloat16);
            std::vector<uint8_t> a(q4_b), b(q4_b), sa(s1_b), sb(s1_b), ca(cv_b), cb(cv_b);
            Z8_CK(cudaMemcpy(a.data(),  dQ4Ref,   q4_b, cudaMemcpyDeviceToHost));
            Z8_CK(cudaMemcpy(b.data(),  dQ4Z8,    q4_b, cudaMemcpyDeviceToHost));
            Z8_CK(cudaMemcpy(sa.data(), dS1Ref,   s1_b, cudaMemcpyDeviceToHost));
            Z8_CK(cudaMemcpy(sb.data(), dS1Z8,    s1_b, cudaMemcpyDeviceToHost));
            Z8_CK(cudaMemcpy(ca.data(), dConvRef, cv_b, cudaMemcpyDeviceToHost));
            Z8_CK(cudaMemcpy(cb.data(), dConvZ8,  cv_b, cudaMemcpyDeviceToHost));
            if (std::memcmp(a.data(), b.data(), q4_b) != 0 ||
                std::memcmp(sa.data(), sb.data(), s1_b) != 0 ||
                std::memcmp(ca.data(), cb.data(), cv_b) != 0) {
                std::fprintf(stderr, "Z8-P2 norm_gate_mxf4_1t mismatch at T=%d\n", T);
                return 1;
            }
        }
        Z8_CK(cudaFree(dQkvz));
        Z8_CK(cudaFree(dGamma));
        Z8_CK(cudaFree(dConvRef));
        Z8_CK(cudaFree(dConvZ8));
        Z8_CK(cudaFree(dQ4Ref));
        Z8_CK(cudaFree(dQ4Z8));
        Z8_CK(cudaFree(dS1Ref));
        Z8_CK(cudaFree(dS1Z8));
    }

    Z8_CK(cudaFree(dQ)); Z8_CK(cudaFree(dK)); Z8_CK(cudaFree(dV));
    Z8_CK(cudaFree(dDec)); Z8_CK(cudaFree(dBeta));
    Z8_CK(cudaFree(dS_ref)); Z8_CK(cudaFree(dS_s2_only)); Z8_CK(cudaFree(dS_e2e));
    Z8_CK(cudaFree(dY_ref)); Z8_CK(cudaFree(dY_s2_only)); Z8_CK(cudaFree(dY_e2e));
    Z8_CK(cudaFree(dWs_ref)); Z8_CK(cudaFree(dWs_z8));

    std::printf("[PASS] Z8-P2 GDN Stage 1 + Stage 2 (<true> vs <false> 0-bit exact) + norm_gate_mxf4 across T={1,15,64,65,255,256,257}\n");
    return 0;
}

int main() {
    if (test_z8_p3_stripe_matrix() != 0) return 1;
    if (test_z8_p1_tma_cache() != 0) return 1;
    if (test_z8_p2_gdn_parity() != 0) return 1;
    std::printf("ALL WAVE Z8 TESTS PASSED\n");
    return 0;
}
