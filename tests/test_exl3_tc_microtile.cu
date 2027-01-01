// EXL3 Register-Direct INT8 Tensor-Core Micro-Tile MoE Parity & Microbenchmark
// (`tests/test_exl3_tc_microtile.cu`)
//
// Verifies the production `exl3_mul1_moe_csr_gemm` zero-shuffle register-direct INT8-TC
// (`IMMA.16832.S8.S8`) fast path across:
//   1. All supported bitrates (`bits_x2 in {2, 3, 4, 5, 6, 7, 8, 10}`, `POST_HAD` off & on)
//   2. Multi-tile CSR geometry (`m_u in {0, 1, 17, 33, 65, 130}`, `p_start > 0`, `out_row_ids != nullptr`,
//      2-pass pre-rotated quant `in_row_amax == nullptr`, and `max_slots == 2048` boundary)
//   3. Numerical robustness (skewed/outlier inputs, all-zero rows, FP16-overflow & +/-Inf clamping -> 0 NaN/Inf)
//   4. Control-plane fallbacks (`allow_i8reg = false` solo/prefill path, `moe_i8reg_mode = 0`,
//      `moe_prerot_mode = 1`, tight workspace) and explicit `out_amax_emitted` poison-buffer regression
//   5. End-to-end wired Nano (`W1 -> W2`, `CLAMPED_RELU2 + POST_HAD + 1-pass amax`) chain + 10x CUDA Graph determinism
//   6. Optional `--bench` microbenchmark comparing `allow_i8reg = true` vs `allow_i8reg = false`

#include "exl3_mul1_gemm.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        std::exit(1); \
    } \
} while (0)

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", \
                     __FILE__, __LINE__, #call, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

namespace {

using namespace optc::kernels::exl3;

inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

inline float rand_sym(uint32_t& s, float scale = 1.0f) {
    const float u = static_cast<float>(xorshift32(s) & 0xFFFFu) / 32768.0f - 1.0f;
    return u * scale;
}

void fill_random_trellis(std::vector<uint16_t>& buf, uint32_t& rng) {
    for (auto& v : buf) {
        v = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
    }
}

void fill_random_signs_and_scale(std::vector<half>& buf, uint32_t& rng, float mag) {
    for (auto& v : buf) {
        const float sgn = (xorshift32(rng) & 1u) ? 1.0f : -1.0f;
        const float jitter = 0.75f + 0.5f * (static_cast<float>(xorshift32(rng) & 0xFFu) / 255.0f);
        v = __float2half_rn(sgn * mag * jitter);
    }
}

void fill_random_half(std::vector<half>& buf, uint32_t& rng, float scale) {
    for (auto& v : buf) {
        v = __float2half_rn(rand_sym(rng, scale));
    }
}

struct ParityStats {
    double max_abs   = 0.0;
    double rel_l2    = 0.0;
    double cos_sim   = 1.0;
    int    nan_cnt   = 0;
    int    inf_cnt   = 0;
    int    diff_bits = 0;
};

ParityStats compute_parity(const std::vector<half>& ref, const std::vector<half>& cand) {
    CHECK(ref.size() == cand.size(), "size mismatch: %zu vs %zu", ref.size(), cand.size());
    ParityStats st{};
    double dot = 0.0, nr = 0.0, nc = 0.0, nd = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const uint16_t rb = *reinterpret_cast<const uint16_t*>(&ref[i]);
        const uint16_t cb = *reinterpret_cast<const uint16_t*>(&cand[i]);
        if (rb != cb) ++st.diff_bits;
        const float rf = __half2float(ref[i]);
        const float cf = __half2float(cand[i]);
        if (std::isnan(cf)) ++st.nan_cnt;
        if (std::isinf(cf)) ++st.inf_cnt;
        const double d = static_cast<double>(cf) - static_cast<double>(rf);
        st.max_abs = std::max(st.max_abs, std::fabs(d));
        dot += static_cast<double>(rf) * static_cast<double>(cf);
        nr  += static_cast<double>(rf) * static_cast<double>(rf);
        nc  += static_cast<double>(cf) * static_cast<double>(cf);
        nd  += d * d;
    }
    st.rel_l2  = (nr > 0.0) ? std::sqrt(nd / nr) : std::sqrt(nd);
    st.cos_sim = (nr > 0.0 && nc > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(nc)))
                                        : ((nr == 0.0 && nc == 0.0) ? 1.0 : 0.0);
    return st;
}

struct ScopedDispatchReset {
    Exl3DispatchControl saved;
    ScopedDispatchReset() : saved(dispatch_control()) {}
    ~ScopedDispatchReset() { dispatch_control() = saved; }
};

struct ParityRecord {
    std::string name;
    int         bits_x2 = 0;
    int         K       = 0;
    int         N       = 0;
    double      cos_sim = 1.0;
    double      rel_l2  = 0.0;
};

struct BenchRecord {
    std::string shape;
    std::string dist;
    int         bits_x2  = 0;
    int         K        = 0;
    int         N        = 0;
    int         slots    = 0;
    double      us_base  = 0.0;
    double      us_i8reg = 0.0;
};

// ============================================================================
// Test 1: All Supported Bitrates (`bits_x2 in {2, 3, 4, 5, 6, 7, 8, 10}`)
//         with `POST_HAD = false` and `POST_HAD = true`
// ============================================================================
void test_all_bitrates(void* d_ws, size_t ws_bytes, std::vector<ParityRecord>& records) {
    std::printf("\n=== Test 1: All Supported Bitrates (bits_x2 in {2, 3, 4, 5, 6, 7, 8, 10}, POST_HAD off/on) ===\n");
    const int bitrates[] = {2, 3, 4, 5, 6, 7, 8, 10};
    uint32_t rng = 0x10203040u;

    const int E = 8, T = 32, top_k = 8, slots = T * top_k; // 256 slots >= 240
    const int K = 512, N = 512;

    std::vector<std::vector<int>> bk(E);
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < top_k; ++r) {
            bk[(t + r) % E].push_back(t);
        }
    }
    std::vector<int32_t> he, ho(1, 0), ht;
    for (int e = 0; e < E; ++e) {
        he.push_back(e);
        for (int t : bk[e]) ht.push_back(t);
        ho.push_back(static_cast<int32_t>(ht.size()));
    }
    const int32_t U = static_cast<int32_t>(he.size());

    std::vector<half> hx(static_cast<size_t>(T) * K), hnext_suh(E * N);
    fill_random_half(hx, rng, 0.5f);
    fill_random_signs_and_scale(hnext_suh, rng, 0.5f);

    half *dx = nullptr, *dnext_suh = nullptr, *dy_ref = nullptr, *dy_cand = nullptr;
    float* damax = nullptr;
    int32_t *du = nullptr, *dexp = nullptr, *doff = nullptr, *dtid = nullptr;
    CUDA_CHECK(cudaMalloc(&dx,        hx.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dnext_suh, hnext_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dy_ref,    static_cast<size_t>(slots) * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dy_cand,   static_cast<size_t>(slots) * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&damax,     static_cast<size_t>(slots) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&du,        sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dexp,      E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&doff,      (E + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dtid,      slots * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(dx,        hx.data(),        hx.size() * sizeof(half),        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dnext_suh, hnext_suh.data(), hnext_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(du,        &U,               sizeof(int32_t),                 cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dexp,      he.data(),        U * sizeof(int32_t),             cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(doff,      ho.data(),        (U + 1) * sizeof(int32_t),       cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dtid,      ht.data(),        slots * sizeof(int32_t),         cudaMemcpyHostToDevice));
    Exl3MoeCsrDesc csr{du, dexp, doff, dtid, nullptr, E};
    Exl3ExpertWeights next_w{nullptr, 0, dnext_suh, nullptr, nullptr, nullptr, nullptr};

    for (int bx2 : bitrates) {
        const size_t t_u16 = trellis_u16_count(K, N, bx2);
        std::vector<uint16_t> htw(E * t_u16);
        std::vector<half> hsu(E * K), hsv(E * N);
        fill_random_trellis(htw, rng);
        fill_random_signs_and_scale(hsu, rng, 0.05f);
        fill_random_signs_and_scale(hsv, rng, 0.05f);

        uint16_t* dt = nullptr;
        half *dsu = nullptr, *dsv = nullptr;
        CUDA_CHECK(cudaMalloc(&dt,  htw.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&dsu, hsu.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dsv, hsv.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(dt,  htw.data(), htw.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dsu, hsu.data(), hsu.size() * sizeof(half),     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dsv, hsv.data(), hsv.size() * sizeof(half),     cudaMemcpyHostToDevice));
        Exl3ExpertWeights w{dt, 0, dsu, dsv, nullptr, nullptr, nullptr};

        std::vector<half> href(static_cast<size_t>(slots) * N), hcand(href.size());

        for (int ph = 0; ph <= 1; ++ph) {
            const Exl3ExpertWeights* next_ptr = (ph != 0) ? &next_w : nullptr;
            const Exl3Epilogue ep = (ph != 0) ? Exl3Epilogue::CLAMPED_RELU2 : Exl3Epilogue::NONE;

            ScopedDispatchReset guard;
            dispatch_control().moe_i8reg_mode = 0;
            bool ref_emitted = true;
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                dx, w, csr, dy_ref, slots, K, N, bx2, d_ws, ws_bytes, nullptr,
                ep, 16.0f, false, next_ptr, damax, nullptr, -1, &ref_emitted, /*allow_i8reg=*/true)));
            CHECK(!ref_emitted, "baseline prerot must report out_amax_emitted == false");

            dispatch_control().moe_i8reg_mode = -1;
            dispatch_control().moe_i8reg_min_slots = 240;
            bool cand_emitted = false;
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                dx, w, csr, dy_cand, slots, K, N, bx2, d_ws, ws_bytes, nullptr,
                ep, 16.0f, false, next_ptr, damax, nullptr, -1, &cand_emitted, /*allow_i8reg=*/true)));
            CHECK(cand_emitted, "i8reg must report out_amax_emitted == true (bx2=%d, ph=%d)", bx2, ph);
            CUDA_CHECK(cudaDeviceSynchronize());

            CUDA_CHECK(cudaMemcpy(href.data(),  dy_ref,  href.size() * sizeof(half),  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hcand.data(), dy_cand, hcand.size() * sizeof(half), cudaMemcpyDeviceToHost));
            const auto st = compute_parity(href, hcand);
            std::printf("  [PASS] bits_x2=%2d (%.1f bpw) post_had=%d: cos=%.6f rel=%.4f nan=%d inf=%d\n",
                        bx2, bx2 * 0.5, ph, st.cos_sim, st.rel_l2, st.nan_cnt, st.inf_cnt);
            CHECK(st.cos_sim > 0.999 && st.rel_l2 < 0.04 && st.nan_cnt == 0 && st.inf_cnt == 0,
                  "Parity failed at bx2=%d post_had=%d", bx2, ph);
            records.push_back({"bx2_" + std::to_string(bx2) + "_ph" + std::to_string(ph), bx2, K, N, st.cos_sim, st.rel_l2});
        }

        cudaFree(dt); cudaFree(dsu); cudaFree(dsv);
    }

    cudaFree(dx); cudaFree(dnext_suh); cudaFree(dy_ref); cudaFree(dy_cand); cudaFree(damax);
    cudaFree(du); cudaFree(dexp); cudaFree(doff); cudaFree(dtid);
}

// ============================================================================
// Test 2: CSR Edge Cases (`m_u in {0, 1, 17, 33, 65, 130}`, `p_start > 0`, `out_row_ids != nullptr`),
//         2-pass pre-rotated quant (`in_row_amax == nullptr`), and `max_slots == 2048` boundary
// ============================================================================
void test_csr_geometry_and_branches(void* d_ws, size_t ws_bytes, std::vector<ParityRecord>& records) {
    std::printf("\n=== Test 2: Multi-Tile CSR Geometry, p_start>0, out_row_ids, 2-Pass Quant, slots=2048 ===\n");
    uint32_t rng = 0x55AA1234u;

    // 2A. Multi-tile m_u in {0, 1, 17, 33, 65, 130} + p_start = 13 + scrambled out_row_ids + 2-pass quant
    {
        const int E = 6, K = 512, N = 512, bx2 = 4;
        const int counts[E] = {0, 1, 17, 33, 65, 130}; // sum = 246 >= 240
        const int p_start = 13;
        const int active_slots = 246;
        const int total_buf_slots = p_start + active_slots + 11;
        const int T = 64;

        std::vector<int32_t> he(E), ho(E + 1);
        std::vector<int32_t> ht(total_buf_slots, 0), hout(total_buf_slots, 0);
        int cur = p_start;
        for (int e = 0; e < E; ++e) {
            he[e] = e;
            ho[e] = cur;
            for (int k = 0; k < counts[e]; ++k) {
                ht[cur] = static_cast<int32_t>(xorshift32(rng) % static_cast<uint32_t>(T));
                ++cur;
            }
        }
        ho[E] = cur;
        CHECK(cur == p_start + active_slots, "offset sum mismatch");

        std::vector<int32_t> perm(total_buf_slots);
        std::iota(perm.begin(), perm.end(), 0);
        for (int i = total_buf_slots - 1; i > 0; --i) {
            const int j = static_cast<int>(xorshift32(rng) % static_cast<uint32_t>(i + 1));
            std::swap(perm[i], perm[j]);
        }
        for (int p = 0; p < total_buf_slots; ++p) hout[p] = perm[p];

        const size_t t_u16 = trellis_u16_count(K, N, bx2);
        std::vector<uint16_t> ht_w(E * t_u16);
        std::vector<half> hsu(E * K), hsv(E * N), hx(static_cast<size_t>(T) * K);
        fill_random_trellis(ht_w, rng);
        fill_random_signs_and_scale(hsu, rng, 0.05f);
        fill_random_signs_and_scale(hsv, rng, 0.05f);
        fill_random_half(hx, rng, 0.5f);

        uint16_t* dt = nullptr;
        half *dsu = nullptr, *dsv = nullptr, *dx = nullptr, *dxhad = nullptr, *dy_ref = nullptr, *dy_cand = nullptr;
        int32_t *du = nullptr, *dexp = nullptr, *doff = nullptr, *dtid = nullptr, *dorow = nullptr;
        CUDA_CHECK(cudaMalloc(&dt,      ht_w.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&dsu,     hsu.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dsv,     hsv.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dx,      hx.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dxhad,   static_cast<size_t>(total_buf_slots) * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dy_ref,  static_cast<size_t>(total_buf_slots) * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dy_cand, static_cast<size_t>(total_buf_slots) * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&du,      sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dexp,    E * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&doff,    (E + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dtid,    total_buf_slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dorow,   total_buf_slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(dt,    ht_w.data(), ht_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dsu,   hsu.data(),  hsu.size() * sizeof(half),      cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dsv,   hsv.data(),  hsv.size() * sizeof(half),      cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx,    hx.data(),   hx.size() * sizeof(half),       cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(du,    &E,          sizeof(int32_t),                cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dexp,  he.data(),   E * sizeof(int32_t),            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(doff,  ho.data(),   (E + 1) * sizeof(int32_t),      cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dtid,  ht.data(),   total_buf_slots * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dorow, hout.data(), total_buf_slots * sizeof(int32_t), cudaMemcpyHostToDevice));

        Exl3ExpertWeights w{dt, 0, dsu, dsv, nullptr, nullptr, nullptr};
        Exl3MoeCsrDesc csr{du, dexp, doff, dtid, dorow, E};

        // Direct fused input_had -> i8reg with p_start > 0, m_u in {0,1,17,33,65,130}, out_row_ids != nullptr
        {
            ScopedDispatchReset guard;
            CUDA_CHECK(cudaMemset(dy_ref,  0, static_cast<size_t>(total_buf_slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMemset(dy_cand, 0, static_cast<size_t>(total_buf_slots) * N * sizeof(half)));
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                dx, w, csr, dy_ref, active_slots, K, N, bx2, d_ws, ws_bytes, nullptr,
                Exl3Epilogue::NONE, 16.0f, false, nullptr, nullptr, nullptr, -1, nullptr, /*allow_i8reg=*/false)));
            dispatch_control().moe_i8reg_min_slots = 240;
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                dx, w, csr, dy_cand, active_slots, K, N, bx2, d_ws, ws_bytes, nullptr,
                Exl3Epilogue::NONE, 16.0f, false, nullptr, nullptr, nullptr, -1, nullptr, /*allow_i8reg=*/true)));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<half> href(static_cast<size_t>(total_buf_slots) * N), hcand(href.size());
            CUDA_CHECK(cudaMemcpy(href.data(),  dy_ref,  href.size() * sizeof(half),  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hcand.data(), dy_cand, hcand.size() * sizeof(half), cudaMemcpyDeviceToHost));
            const auto st = compute_parity(href, hcand);
            std::printf("  [PASS] Multi-tile m_u={0,1,17,33,65,130} + p_start=13 + out_row_ids: cos=%.6f rel=%.4f\n",
                        st.cos_sim, st.rel_l2);
            CHECK(st.cos_sim > 0.999 && st.rel_l2 < 0.03 && st.nan_cnt == 0 && st.inf_cnt == 0,
                  "Multi-tile/p_start/out_row_ids parity failed");
            records.push_back({"multitile_pstart_outrow", bx2, K, N, st.cos_sim, st.rel_l2});
        }

        // 2-pass pre-rotated `quant_xhad_i8_perm_kernel` (`x_is_pre_rotated=true, in_row_amax == nullptr`)
        {
            ScopedDispatchReset guard;
            CUDA_CHECK(cudaMemset(dxhad,   0, static_cast<size_t>(total_buf_slots) * K * sizeof(half)));
            CUDA_CHECK(cudaMemset(dy_ref,  0, static_cast<size_t>(total_buf_slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMemset(dy_cand, 0, static_cast<size_t>(total_buf_slots) * N * sizeof(half)));
            CUDA_CHECK(exl3_moe_csr_input_had<half>(dx, w, csr, dxhad, K, nullptr));

            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                dxhad, w, csr, dy_ref, active_slots, K, N, bx2, d_ws, ws_bytes, nullptr,
                Exl3Epilogue::NONE, 16.0f, /*x_is_pre_rotated=*/true, nullptr, nullptr, nullptr, -1, nullptr, /*allow_i8reg=*/false)));
            dispatch_control().moe_i8reg_min_slots = 240;
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                dxhad, w, csr, dy_cand, active_slots, K, N, bx2, d_ws, ws_bytes, nullptr,
                Exl3Epilogue::NONE, 16.0f, /*x_is_pre_rotated=*/true, nullptr, nullptr, /*in_row_amax=*/nullptr, -1, nullptr, /*allow_i8reg=*/true)));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<half> href(static_cast<size_t>(total_buf_slots) * N), hcand(href.size());
            CUDA_CHECK(cudaMemcpy(href.data(),  dy_ref,  href.size() * sizeof(half),  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hcand.data(), dy_cand, hcand.size() * sizeof(half), cudaMemcpyDeviceToHost));
            const auto st = compute_parity(href, hcand);
            std::printf("  [PASS] 2-Pass Pre-Rotated Quant (in_row_amax=nullptr, p_start=13): cos=%.6f rel=%.4f\n",
                        st.cos_sim, st.rel_l2);
            CHECK(st.cos_sim > 0.999 && st.rel_l2 < 0.03 && st.nan_cnt == 0 && st.inf_cnt == 0,
                  "2-pass pre-rotated quant parity failed");
            records.push_back({"prerot_2pass_quant", bx2, K, N, st.cos_sim, st.rel_l2});
        }

        cudaFree(dt); cudaFree(dsu); cudaFree(dsv); cudaFree(dx); cudaFree(dxhad);
        cudaFree(dy_ref); cudaFree(dy_cand); cudaFree(du); cudaFree(dexp); cudaFree(doff);
        cudaFree(dtid); cudaFree(dorow);
    }

    // 2B. `max_slots == 2048` boundary (`max_active == 512`, `use_rows8_top == true` so `i8reg` catches it!)
    {
        const int E = 512, slots = 2048, T = 256, K = 256, N = 256, bx2 = 4;
        const size_t t_u16 = trellis_u16_count(K, N, bx2);
        std::vector<uint16_t> htw(E * t_u16);
        std::vector<half> hsu(E * K), hsv(E * N), hx(static_cast<size_t>(T) * K);
        fill_random_trellis(htw, rng);
        fill_random_signs_and_scale(hsu, rng, 0.05f);
        fill_random_signs_and_scale(hsv, rng, 0.05f);
        fill_random_half(hx, rng, 0.5f);

        std::vector<int32_t> he(E), ho(E + 1), ht(slots);
        for (int e = 0; e < E; ++e) {
            he[e] = e;
            ho[e] = e * 4;
            for (int k = 0; k < 4; ++k) ht[e * 4 + k] = (e * 4 + k) % T;
        }
        ho[E] = slots;

        uint16_t* dt = nullptr;
        half *dsu = nullptr, *dsv = nullptr, *dx = nullptr, *dy_ref = nullptr, *dy_cand = nullptr;
        float* damax = nullptr;
        int32_t *du = nullptr, *dexp = nullptr, *doff = nullptr, *dtid = nullptr;
        CUDA_CHECK(cudaMalloc(&dt,      htw.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&dsu,     hsu.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dsv,     hsv.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dx,      hx.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dy_ref,  static_cast<size_t>(slots) * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dy_cand, static_cast<size_t>(slots) * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&damax,   static_cast<size_t>(slots) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&du,      sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dexp,    E * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&doff,    (E + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dtid,    slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(dt,   htw.data(), htw.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dsu,  hsu.data(), hsu.size() * sizeof(half),     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dsv,  hsv.data(), hsv.size() * sizeof(half),     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx,   hx.data(),  hx.size() * sizeof(half),      cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(du,   &E,         sizeof(int32_t),               cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dexp, he.data(),  E * sizeof(int32_t),           cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(doff, ho.data(),  (E + 1) * sizeof(int32_t),     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dtid, ht.data(),  slots * sizeof(int32_t),       cudaMemcpyHostToDevice));

        Exl3ExpertWeights w{dt, 0, dsu, dsv, nullptr, nullptr, nullptr};
        Exl3MoeCsrDesc csr{du, dexp, doff, dtid, nullptr, E};

        ScopedDispatchReset guard;
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            dx, w, csr, dy_ref, slots, K, N, bx2, d_ws, ws_bytes, nullptr,
            Exl3Epilogue::NONE, 16.0f, false, nullptr, nullptr, nullptr, -1, nullptr, /*allow_i8reg=*/false)));
        bool emitted = false;
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            dx, w, csr, dy_cand, slots, K, N, bx2, d_ws, ws_bytes, nullptr,
            Exl3Epilogue::NONE, 16.0f, false, nullptr, damax, nullptr, -1, &emitted, /*allow_i8reg=*/true)));
        CHECK(emitted, "max_slots == 2048 boundary must take i8reg and emit out_row_amax");
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> href(static_cast<size_t>(slots) * N), hcand(href.size());
        CUDA_CHECK(cudaMemcpy(href.data(),  dy_ref,  href.size() * sizeof(half),  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hcand.data(), dy_cand, hcand.size() * sizeof(half), cudaMemcpyDeviceToHost));
        const auto st = compute_parity(href, hcand);
        std::printf("  [PASS] max_slots == 2048 Boundary (E=512, m_u=4, emitted=true): cos=%.6f rel=%.4f\n",
                    st.cos_sim, st.rel_l2);
        CHECK(st.cos_sim > 0.999 && st.rel_l2 < 0.03 && st.nan_cnt == 0 && st.inf_cnt == 0,
              "max_slots == 2048 boundary parity failed");
        records.push_back({"boundary_slots_2048", bx2, K, N, st.cos_sim, st.rel_l2});

        cudaFree(dt); cudaFree(dsu); cudaFree(dsv); cudaFree(dx);
        cudaFree(dy_ref); cudaFree(dy_cand); cudaFree(damax);
        cudaFree(du); cudaFree(dexp); cudaFree(doff); cudaFree(dtid);
    }
}

// ============================================================================
// Test 3: Numerical Robustness (Skewed Outliers, All-Zero Row, FP16 Overflow / Inf Clamp)
// ============================================================================
void test_numerical_edge_cases(void* d_ws, size_t ws_bytes) {
    std::printf("\n=== Test 3: Numerical Robustness (Outliers, All-Zero Row, FP16 Overflow/Inf Clamping) ===\n");
    uint32_t rng = 0xDEADBEEFu;
    const int E = 4, T = 64, slots = 256, K = 512, N = 512, bx2 = 4;

    const size_t t_u16 = trellis_u16_count(K, N, bx2);
    std::vector<uint16_t> htw(E * t_u16);
    std::vector<half> hsu(E * K), hsv(E * N);
    fill_random_trellis(htw, rng);
    fill_random_signs_and_scale(hsu, rng, 1.0f);
    fill_random_signs_and_scale(hsv, rng, 0.05f);

    std::vector<half> hx(static_cast<size_t>(T) * K);
    fill_random_half(hx, rng, 0.5f);
    for (int k = 0; k < K; ++k) hx[k] = __float2half_rn(0.0f); // Row 0: all-zero
    for (int k = 0; k < K; ++k) hx[K + k] = __float2half_rn((k % 64 == 0) ? 50.0f : rand_sym(rng, 0.25f)); // Row 1: outlier
    for (int k = 0; k < K; ++k) { // Row 2: coherent FP16-overflow row (had_128 > 65504)
        const float s = (__half2float(hsu[k]) >= 0.0f) ? 1.0f : -1.0f;
        hx[2 * K + k] = __float2half_rn(s * 12000.0f);
    }

    std::vector<int32_t> he(E), ho(E + 1), ht(slots);
    for (int e = 0; e < E; ++e) {
        he[e] = e;
        ho[e] = e * 64;
        for (int k = 0; k < 64; ++k) ht[e * 64 + k] = k;
    }
    ho[E] = slots;

    uint16_t* dt = nullptr;
    half *dsu = nullptr, *dsv = nullptr, *dx = nullptr, *dxhad = nullptr, *dy = nullptr;
    float* damax = nullptr;
    int32_t *du = nullptr, *dexp = nullptr, *doff = nullptr, *dtid = nullptr;
    CUDA_CHECK(cudaMalloc(&dt,    htw.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dsu,   hsu.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dsv,   hsv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dx,    hx.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dxhad, static_cast<size_t>(slots) * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dy,    static_cast<size_t>(slots) * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&damax, static_cast<size_t>(slots) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&du,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dexp,  E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&doff,  (E + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dtid,  slots * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(dt,   htw.data(), htw.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsu,  hsu.data(), hsu.size() * sizeof(half),     cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsv,  hsv.data(), hsv.size() * sizeof(half),     cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx,   hx.data(),  hx.size() * sizeof(half),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(du,   &E,         sizeof(int32_t),               cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dexp, he.data(),  E * sizeof(int32_t),           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(doff, ho.data(),  (E + 1) * sizeof(int32_t),     cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dtid, ht.data(),  slots * sizeof(int32_t),       cudaMemcpyHostToDevice));

    Exl3ExpertWeights w{dt, 0, dsu, dsv, nullptr, nullptr, nullptr};
    Exl3MoeCsrDesc csr{du, dexp, doff, dtid, nullptr, E};

    ScopedDispatchReset guard;
    dispatch_control().moe_i8reg_min_slots = 240;

    // 3A. Direct input_had_i8_perm path
    bool emitted = false;
    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
        dx, w, csr, dy, slots, K, N, bx2, d_ws, ws_bytes, nullptr,
        Exl3Epilogue::NONE, 16.0f, false, nullptr, damax, nullptr, -1, &emitted, /*allow_i8reg=*/true)));
    CHECK(emitted, "numerical edge test expected out_amax_emitted == true");
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> hy(static_cast<size_t>(slots) * N);
    std::vector<float> hamax(slots);
    CUDA_CHECK(cudaMemcpy(hy.data(),    dy,    hy.size() * sizeof(half),     cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hamax.data(), damax, hamax.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int nan_cnt = 0, inf_cnt = 0, zero_row_nz = 0, bad_amax = 0;
    for (int n = 0; n < N; ++n) {
        if (__half2float(hy[n]) != 0.0f) ++zero_row_nz;
    }
    for (half hv : hy) {
        const float v = __half2float(hv);
        if (std::isnan(v)) ++nan_cnt;
        if (std::isinf(v)) ++inf_cnt;
    }
    for (float a : hamax) {
        if (!std::isfinite(a) || a < 0.0f || a > 65504.0f) ++bad_amax;
    }
    std::printf("  [PASS] Direct Overflow/Zero/Outlier: zero_row_nz=%d nan=%d inf=%d bad_amax=%d (overflow_amax=%.1f)\n",
                zero_row_nz, nan_cnt, inf_cnt, bad_amax, hamax[2]);
    CHECK(zero_row_nz == 0 && nan_cnt == 0 && inf_cnt == 0 && bad_amax == 0,
          "Direct numerical edge case failed!");

    // 3B. Pre-rotated `X_had` with raw FP16 +/-Inf (both 2-pass and 1-pass with +Inf in_row_amax)
    std::vector<half> hxhad(static_cast<size_t>(slots) * K);
    fill_random_half(hxhad, rng, 0.5f);
    for (int k = 0; k < K; ++k) hxhad[k] = __float2half_rn(0.0f);
    hxhad[K + 0] = __float2half_rn(std::numeric_limits<float>::infinity());
    hxhad[K + 7] = __float2half_rn(-std::numeric_limits<float>::infinity());
    CUDA_CHECK(cudaMemcpy(dxhad, hxhad.data(), hxhad.size() * sizeof(half), cudaMemcpyHostToDevice));

    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
        dxhad, w, csr, dy, slots, K, N, bx2, d_ws, ws_bytes, nullptr,
        Exl3Epilogue::NONE, 16.0f, /*x_is_pre_rotated=*/true, nullptr, nullptr, nullptr, -1, nullptr, /*allow_i8reg=*/true)));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hy.data(), dy, hy.size() * sizeof(half), cudaMemcpyDeviceToHost));
    nan_cnt = 0; inf_cnt = 0;
    for (half hv : hy) {
        const float v = __half2float(hv);
        if (std::isnan(v)) ++nan_cnt;
        if (std::isinf(v)) ++inf_cnt;
    }
    std::printf("  [PASS] Pre-Rotated 2-Pass Raw +/-Inf Row: nan=%d inf=%d\n", nan_cnt, inf_cnt);
    CHECK(nan_cnt == 0 && inf_cnt == 0, "2-pass raw +/-Inf produced NaN/Inf!");

    std::fill(hamax.begin(), hamax.end(), 1.0f);
    hamax[0] = 0.0f;
    hamax[1] = std::numeric_limits<float>::infinity();
    CUDA_CHECK(cudaMemcpy(damax, hamax.data(), hamax.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
        dxhad, w, csr, dy, slots, K, N, bx2, d_ws, ws_bytes, nullptr,
        Exl3Epilogue::NONE, 16.0f, /*x_is_pre_rotated=*/true, nullptr, nullptr, damax, -1, nullptr, /*allow_i8reg=*/true)));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hy.data(), dy, hy.size() * sizeof(half), cudaMemcpyDeviceToHost));
    nan_cnt = 0; inf_cnt = 0;
    for (half hv : hy) {
        const float v = __half2float(hv);
        if (std::isnan(v)) ++nan_cnt;
        if (std::isinf(v)) ++inf_cnt;
    }
    std::printf("  [PASS] Pre-Rotated 1-Pass +Inf in_row_amax: nan=%d inf=%d\n", nan_cnt, inf_cnt);
    CHECK(nan_cnt == 0 && inf_cnt == 0, "1-pass +Inf in_row_amax produced NaN/Inf!");

    cudaFree(dt); cudaFree(dsu); cudaFree(dsv); cudaFree(dx); cudaFree(dxhad);
    cudaFree(dy); cudaFree(damax); cudaFree(du); cudaFree(dexp); cudaFree(doff); cudaFree(dtid);
}

// ============================================================================
// Test 4: Control-Plane Fallbacks & `out_amax_emitted == false` Poison-Buffer Regression
// ============================================================================
void test_control_fallbacks_and_amax_safety(void* d_ws, size_t ws_bytes) {
    std::printf("\n=== Test 4: Solo Default Isolation, Fallback Equivalence & Poison-Amax Regression ===\n");
    uint32_t rng = 0xCAFEBABEu;
    const int E = 8, T = 32, top_k = 8, slots = T * top_k; // 256
    const int L = 512, I = 512, bx2 = 4;

    const size_t t_u16 = trellis_u16_count(L, I, bx2);
    std::vector<uint16_t> ht1(E * t_u16), ht2(E * t_u16);
    std::vector<half> hsu1(E * L), hsv1(E * I), hsu2(E * I), hsv2(E * L);
    fill_random_trellis(ht1, rng); fill_random_trellis(ht2, rng);
    fill_random_signs_and_scale(hsu1, rng, 0.05f); fill_random_signs_and_scale(hsv1, rng, 0.05f);
    fill_random_signs_and_scale(hsu2, rng, 0.05f); fill_random_signs_and_scale(hsv2, rng, 0.05f);

    std::vector<int32_t> he(E), ho(E + 1), ht(slots), hiota(slots);
    for (int e = 0; e < E; ++e) {
        he[e] = e;
        ho[e] = e * 32;
        for (int k = 0; k < 32; ++k) ht[e * 32 + k] = k;
    }
    ho[E] = slots;
    std::iota(hiota.begin(), hiota.end(), 0);

    std::vector<half> hx(static_cast<size_t>(T) * L);
    fill_random_half(hx, rng, 0.5f);

    uint16_t *dt1 = nullptr, *dt2 = nullptr;
    half *dsu1 = nullptr, *dsv1 = nullptr, *dsu2 = nullptr, *dsv2 = nullptr;
    half *dx = nullptr, *dw1 = nullptr, *dy_a = nullptr, *dy_b = nullptr;
    float* damax = nullptr;
    int32_t *du = nullptr, *dexp = nullptr, *doff = nullptr, *dtid = nullptr, *diota = nullptr;
    CUDA_CHECK(cudaMalloc(&dt1,   ht1.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dt2,   ht2.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dsu1,  hsu1.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dsv1,  hsv1.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dsu2,  hsu2.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dsv2,  hsv2.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dx,    hx.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dw1,   static_cast<size_t>(slots) * I * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dy_a,  static_cast<size_t>(slots) * L * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dy_b,  static_cast<size_t>(slots) * L * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&damax, static_cast<size_t>(slots) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&du,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dexp,  E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&doff,  (E + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dtid,  slots * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&diota, slots * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(dt1,   ht1.data(),   ht1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dt2,   ht2.data(),   ht2.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsu1,  hsu1.data(),  hsu1.size() * sizeof(half),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsv1,  hsv1.data(),  hsv1.size() * sizeof(half),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsu2,  hsu2.data(),  hsu2.size() * sizeof(half),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsv2,  hsv2.data(),  hsv2.size() * sizeof(half),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx,    hx.data(),    hx.size() * sizeof(half),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(du,    &E,           sizeof(int32_t),               cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dexp,  he.data(),    E * sizeof(int32_t),           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(doff,  ho.data(),    (E + 1) * sizeof(int32_t),     cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dtid,  ht.data(),    slots * sizeof(int32_t),       cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(diota, hiota.data(), slots * sizeof(int32_t),       cudaMemcpyHostToDevice));

    Exl3ExpertWeights w1{dt1, 0, dsu1, dsv1, nullptr, nullptr, nullptr};
    Exl3ExpertWeights w2{dt2, 0, dsu2, dsv2, nullptr, nullptr, nullptr};
    Exl3MoeCsrDesc csr1{du, dexp, doff, dtid,  nullptr, E};
    Exl3MoeCsrDesc csr2{du, dexp, doff, diota, nullptr, E};

    std::vector<half> ha(static_cast<size_t>(slots) * L), hb(ha.size());

    // Reference baseline (`moe_prefill_tc_mode = 0`)
    {
        ScopedDispatchReset guard;
        dispatch_control().moe_prefill_tc_mode = 0;
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            dx, w1, csr1, dw1, slots, L, I, bx2, d_ws, ws_bytes, nullptr,
            Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2)));
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            dw1, w2, csr2, dy_a, slots, I, L, bx2, d_ws, ws_bytes, nullptr,
            Exl3Epilogue::NONE, 16.0f, true)));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(ha.data(), dy_a, ha.size() * sizeof(half), cudaMemcpyDeviceToHost));
    }

    // 4A. Default `allow_i8reg = false` (solo prompt prefill / solo decode) must be 0-bit identical to baseline!
    {
        ScopedDispatchReset guard;
        bool emitted = true;
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            dx, w1, csr1, dw1, slots, L, I, bx2, d_ws, ws_bytes, nullptr,
            Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2, damax, nullptr, -1, &emitted, /*allow_i8reg=*/false)));
        CHECK(!emitted, "allow_i8reg=false must report emitted=false");
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            dw1, w2, csr2, dy_b, slots, I, L, bx2, d_ws, ws_bytes, nullptr,
            Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, nullptr, -1, nullptr, /*allow_i8reg=*/false)));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hb.data(), dy_b, hb.size() * sizeof(half), cudaMemcpyDeviceToHost));
        const auto st = compute_parity(ha, hb);
        std::printf("  [PASS] Default allow_i8reg=false (Solo/Prefill Isolation): diff_bits=%d emitted=%d\n",
                    st.diff_bits, (int)emitted);
        CHECK(st.diff_bits == 0, "allow_i8reg=false diverged from baseline by %d bits!", st.diff_bits);
    }

    // 4B. `moe_i8reg_mode = 0` with `allow_i8reg = true` must be 0-bit identical to baseline!
    {
        ScopedDispatchReset guard;
        dispatch_control().moe_i8reg_mode = 0;
        bool emitted = true;
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            dx, w1, csr1, dw1, slots, L, I, bx2, d_ws, ws_bytes, nullptr,
            Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2, damax, nullptr, -1, &emitted, /*allow_i8reg=*/true)));
        CHECK(!emitted, "moe_i8reg_mode=0 must report emitted=false");
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            dw1, w2, csr2, dy_b, slots, I, L, bx2, d_ws, ws_bytes, nullptr,
            Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, nullptr, -1, nullptr, /*allow_i8reg=*/true)));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hb.data(), dy_b, hb.size() * sizeof(half), cudaMemcpyDeviceToHost));
        const auto st = compute_parity(ha, hb);
        std::printf("  [PASS] moe_i8reg_mode=0 Exact Fallback: diff_bits=%d emitted=%d\n", st.diff_bits, (int)emitted);
        CHECK(st.diff_bits == 0, "moe_i8reg_mode=0 diverged from baseline by %d bits!", st.diff_bits);
    }

    // 4C. `moe_prerot_mode = 1` fallback with poisoned NaN `damax` -> `out_amax_emitted == false`, W2 stays clean!
    {
        ScopedDispatchReset guard;
        std::vector<float> poison(slots, std::numeric_limits<float>::quiet_NaN());
        CUDA_CHECK(cudaMemcpy(damax, poison.data(), poison.size() * sizeof(float), cudaMemcpyHostToDevice));

        dispatch_control().moe_prerot_mode = 1;
        bool emitted = true;
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            dx, w1, csr1, dw1, slots, L, I, bx2, d_ws, ws_bytes, nullptr,
            Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2, damax, nullptr, -1, &emitted, /*allow_i8reg=*/true)));
        CHECK(!emitted, "moe_prerot_mode=1 fallback must report out_amax_emitted == false");
        dispatch_control().moe_prerot_mode = -1;
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            dw1, w2, csr2, dy_b, slots, I, L, bx2, d_ws, ws_bytes, nullptr,
            Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, emitted ? damax : nullptr, -1, nullptr, /*allow_i8reg=*/true)));
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(hb.data(), dy_b, hb.size() * sizeof(half), cudaMemcpyDeviceToHost));
        const auto st = compute_parity(ha, hb);
        std::printf("  [PASS] moe_prerot_mode=1 Poison-Amax Regression: emitted=%d cos=%.6f nan=%d\n",
                    (int)emitted, st.cos_sim, st.nan_cnt);
        CHECK(!emitted && st.cos_sim > 0.998 && st.nan_cnt == 0,
              "moe_prerot_mode=1 poison-amax regression failed!");
    }

    // 4D. Tight workspace (< xq_bytes + sc_bytes for W1) with poisoned NaN `damax` -> `emitted == false`!
    {
        ScopedDispatchReset guard;
        std::vector<float> poison(slots, std::numeric_limits<float>::quiet_NaN());
        CUDA_CHECK(cudaMemcpy(damax, poison.data(), poison.size() * sizeof(float), cudaMemcpyHostToDevice));

        const size_t tiny_ws = 4096ULL; // too small for i8reg xq_bytes+sc_bytes -> W1 falls back to coop
        bool emitted = true;
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            dx, w1, csr1, dw1, slots, L, I, bx2, d_ws, tiny_ws, nullptr,
            Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2, damax, nullptr, -1, &emitted, /*allow_i8reg=*/true)));
        CHECK(!emitted, "tight-workspace W1 fallback must report out_amax_emitted == false");
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            dw1, w2, csr2, dy_b, slots, I, L, bx2, d_ws, ws_bytes, nullptr,
            Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, emitted ? damax : nullptr, -1, nullptr, /*allow_i8reg=*/true)));
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(hb.data(), dy_b, hb.size() * sizeof(half), cudaMemcpyDeviceToHost));
        const auto st = compute_parity(ha, hb);
        std::printf("  [PASS] Tight-Workspace Poison-Amax Regression: emitted=%d cos=%.6f nan=%d\n",
                    (int)emitted, st.cos_sim, st.nan_cnt);
        CHECK(!emitted && st.cos_sim > 0.998 && st.nan_cnt == 0,
              "tight-workspace poison-amax regression failed!");
    }

    cudaFree(dt1); cudaFree(dt2); cudaFree(dsu1); cudaFree(dsv1); cudaFree(dsu2); cudaFree(dsv2);
    cudaFree(dx); cudaFree(dw1); cudaFree(dy_a); cudaFree(dy_b); cudaFree(damax);
    cudaFree(du); cudaFree(dexp); cudaFree(doff); cudaFree(dtid); cudaFree(diota);
}

// ============================================================================
// Test 5: End-to-End Wired Nano Production Chain + 10x CUDA Graph Determinism
//   Nano W1 (768->4096, 2.0 bpw, CLAMPED_RELU2+POST_HAD+out_row_amax) -> W2 (4096->768, 1-pass in_row_amax)
// ============================================================================
void test_wired_nano_chain(void* d_ws, size_t ws_bytes, std::vector<ParityRecord>& records) {
    std::printf("\n=== Test 5: Wired Nano W1->W2 Production Chain & 10x CUDA Graph Determinism ===\n");
    uint32_t rng = 0x2026C0DEu;
    cudaStream_t gs = nullptr;
    CUDA_CHECK(cudaStreamCreate(&gs));

    const int E = 32, T = 32, top_k = 10, slots = T * top_k;
    const int L_dim = 768, I_dim = 4096, bx2 = 4;
    const size_t w1_u16 = trellis_u16_count(L_dim, I_dim, bx2);
    const size_t w2_u16 = trellis_u16_count(I_dim, L_dim, bx2);
    std::vector<uint16_t> ht1(E * w1_u16), ht2(E * w2_u16);
    std::vector<half> hsu1(E * L_dim), hsv1(E * I_dim), hsu2(E * I_dim), hsv2(E * L_dim);
    fill_random_trellis(ht1, rng); fill_random_trellis(ht2, rng);
    fill_random_signs_and_scale(hsu1, rng, 0.05f); fill_random_signs_and_scale(hsv1, rng, 0.05f);
    fill_random_signs_and_scale(hsu2, rng, 0.05f); fill_random_signs_and_scale(hsv2, rng, 0.05f);

    uint16_t *dt1 = nullptr, *dt2 = nullptr;
    half *dsu1 = nullptr, *dsv1 = nullptr, *dsu2 = nullptr, *dsv2 = nullptr;
    CUDA_CHECK(cudaMalloc(&dt1,  ht1.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dt2,  ht2.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dsu1, hsu1.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dsv1, hsv1.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dsu2, hsu2.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dsv2, hsv2.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(dt1,  ht1.data(),  ht1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dt2,  ht2.data(),  ht2.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsu1, hsu1.data(), hsu1.size() * sizeof(half),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsv1, hsv1.data(), hsv1.size() * sizeof(half),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsu2, hsu2.data(), hsu2.size() * sizeof(half),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsv2, hsv2.data(), hsv2.size() * sizeof(half),    cudaMemcpyHostToDevice));
    Exl3ExpertWeights w1{dt1, 0, dsu1, dsv1, nullptr, nullptr, nullptr};
    Exl3ExpertWeights w2{dt2, 0, dsu2, dsv2, nullptr, nullptr, nullptr};

    std::vector<std::vector<int>> bk(E);
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < top_k; ++r) {
            int e = (r < 2) ? static_cast<int>(xorshift32(rng) & 3u) : static_cast<int>((t * 7 + r * 3) % E);
            bk[e].push_back(t);
        }
    }
    std::vector<int32_t> he, ho(1, 0), ht, hiota(slots);
    for (int e = 0; e < E; ++e) {
        if (bk[e].empty()) continue;
        he.push_back(e);
        for (int t : bk[e]) ht.push_back(t);
        ho.push_back(static_cast<int32_t>(ht.size()));
    }
    std::iota(hiota.begin(), hiota.end(), 0);
    const int32_t U = static_cast<int32_t>(he.size());

    std::vector<half> hx(static_cast<size_t>(T) * L_dim);
    fill_random_half(hx, rng, 0.5f);
    half *dx = nullptr, *dw1 = nullptr, *dy_ref = nullptr, *dy_cand = nullptr;
    float* damax = nullptr;
    int32_t *du = nullptr, *dexp = nullptr, *doff = nullptr, *dtid = nullptr, *diota = nullptr;
    CUDA_CHECK(cudaMalloc(&dx,      hx.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dw1,     static_cast<size_t>(slots) * I_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dy_ref,  static_cast<size_t>(slots) * L_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dy_cand, static_cast<size_t>(slots) * L_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&damax,   static_cast<size_t>(slots) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&du,      sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dexp,    E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&doff,    (E + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dtid,    slots * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&diota,   slots * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(dx,    hx.data(),    hx.size() * sizeof(half),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(du,    &U,           sizeof(int32_t),           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dexp,  he.data(),    U * sizeof(int32_t),       cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(doff,  ho.data(),    (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dtid,  ht.data(),    slots * sizeof(int32_t),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(diota, hiota.data(), slots * sizeof(int32_t),   cudaMemcpyHostToDevice));

    Exl3MoeCsrDesc csr1{du, dexp, doff, dtid,  nullptr, E};
    Exl3MoeCsrDesc csr2{du, dexp, doff, diota, nullptr, E};

    ScopedDispatchReset guard;
    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
        dx, w1, csr1, dw1, slots, L_dim, I_dim, bx2, d_ws, ws_bytes, nullptr,
        Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2, nullptr, nullptr, -1, nullptr, /*allow_i8reg=*/false)));
    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
        dw1, w2, csr2, dy_ref, slots, I_dim, L_dim, bx2, d_ws, ws_bytes, nullptr,
        Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, nullptr, -1, nullptr, /*allow_i8reg=*/false)));
    CUDA_CHECK(cudaDeviceSynchronize());

    bool w1_emitted = false;
    cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
        dx, w1, csr1, dw1, slots, L_dim, I_dim, bx2, d_ws, ws_bytes, gs,
        Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2, damax, nullptr, -1, &w1_emitted, /*allow_i8reg=*/true)));
    CHECK(w1_emitted, "Nano wired W1 must emit out_row_amax");
    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
        dw1, w2, csr2, dy_cand, slots, I_dim, L_dim, bx2, d_ws, ws_bytes, gs,
        Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, w1_emitted ? damax : nullptr, -1, nullptr, /*allow_i8reg=*/true)));
    CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
    CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));

    std::vector<half> href(static_cast<size_t>(slots) * L_dim), h0(href.size()), hcur(href.size());
    CUDA_CHECK(cudaMemcpy(href.data(), dy_ref, href.size() * sizeof(half), cudaMemcpyDeviceToHost));
    int diff_graph = 0;
    for (int rep = 0; rep < 10; ++rep) {
        CUDA_CHECK(cudaMemsetAsync(dy_cand, 0, hcur.size() * sizeof(half), gs));
        CUDA_CHECK(cudaGraphLaunch(ge, gs));
        CUDA_CHECK(cudaStreamSynchronize(gs));
        CUDA_CHECK(cudaMemcpy(hcur.data(), dy_cand, hcur.size() * sizeof(half), cudaMemcpyDeviceToHost));
        if (rep == 0) h0 = hcur;
        else {
            for (size_t i = 0; i < hcur.size(); ++i) {
                if (*reinterpret_cast<const uint16_t*>(&hcur[i]) != *reinterpret_cast<const uint16_t*>(&h0[i])) ++diff_graph;
            }
        }
    }
    const auto st = compute_parity(href, h0);
    std::printf("  [PASS] Nano Wired W1->W2 (T=32, 2.0bpw, CLAMPED_RELU2+POST_HAD+1pass): cos=%.6f rel=%.4f graph10x_diff=%d\n",
                st.cos_sim, st.rel_l2, diff_graph);
    CHECK(st.cos_sim > 0.998 && st.nan_cnt == 0 && st.inf_cnt == 0 && diff_graph == 0,
          "Nano wired chain failed: cos=%.6f diff_graph=%d", st.cos_sim, diff_graph);
    records.push_back({"wired_nano_w1_w2", bx2, L_dim, I_dim, st.cos_sim, st.rel_l2});

    cudaGraphExecDestroy(ge); cudaGraphDestroy(gr);
    cudaFree(dx); cudaFree(dw1); cudaFree(dy_ref); cudaFree(dy_cand); cudaFree(damax);
    cudaFree(du); cudaFree(dexp); cudaFree(doff); cudaFree(dtid); cudaFree(diota);
    cudaFree(dt1); cudaFree(dt2); cudaFree(dsu1); cudaFree(dsv1); cudaFree(dsu2); cudaFree(dsv2);
    cudaStreamDestroy(gs);
}

// ============================================================================
// Optional `--bench`: Production `allow_i8reg = true` vs `allow_i8reg = false` Microbenchmark
// ============================================================================
std::vector<BenchRecord> run_benchmarks(void* d_ws, size_t ws_bytes) {
    std::printf("\n=== Production Microbenchmark: allow_i8reg=true vs allow_i8reg=false ===\n");
    struct ShapeCfg { const char* name; int K; int N; int bx2; };
    const ShapeCfg shapes[] = {
        {"Nano_W1_768x4096_2b",  768, 4096, 4},
        {"Nano_W2_4096x768_2b", 4096,  768, 4},
    };
    const int zipf_Ts[] = {24, 32, 64};

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    uint32_t rng = 0xBEEF2026u;
    std::vector<BenchRecord> rows;

    for (const auto& s : shapes) {
        const size_t exp_bytes = trellis_bytes(s.K, s.N, s.bx2);
        const int E_pool = std::max(64, std::min(512, static_cast<int>((256ULL << 20) / std::max<size_t>(1ULL, exp_bytes))));
        const size_t t_u16 = trellis_u16_count(s.K, s.N, s.bx2);
        uint16_t* dt = nullptr;
        half *dsu = nullptr, *dsv = nullptr, *dx = nullptr, *dy = nullptr;
        CUDA_CHECK(cudaMalloc(&dt,  static_cast<size_t>(E_pool) * t_u16 * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&dsu, static_cast<size_t>(E_pool) * s.K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dsv, static_cast<size_t>(E_pool) * s.N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dx,  static_cast<size_t>(640) * s.K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dy,  static_cast<size_t>(640) * s.N * sizeof(half)));
        CUDA_CHECK(cudaMemset(dt,  0x5A, static_cast<size_t>(E_pool) * t_u16 * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemset(dsu, 0x3C, static_cast<size_t>(E_pool) * s.K * sizeof(half)));
        CUDA_CHECK(cudaMemset(dsv, 0x3C, static_cast<size_t>(E_pool) * s.N * sizeof(half)));
        CUDA_CHECK(cudaMemset(dx,  0x38, static_cast<size_t>(640) * s.K * sizeof(half)));
        Exl3ExpertWeights w{dt, 0, dsu, dsv, nullptr, nullptr, nullptr};

        std::printf("\n--- %s (K=%d, N=%d, %.1f bpw) ---\n", s.name, s.K, s.N, s.bx2 * 0.5);
        for (int T : zipf_Ts) {
            const int slots = T * 10;
            constexpr int kRot = 8;
            int32_t *du[kRot], *dexp[kRot], *doff[kRot], *dtid[kRot];
            for (int r = 0; r < kRot; ++r) {
                std::vector<std::vector<int>> bk(E_pool);
                const int base_e = (r * 37) % E_pool;
                for (int t = 0; t < T; ++t) {
                    for (int k = 0; k < 10; ++k) {
                        const double u = static_cast<double>(xorshift32(rng) + 1u) / 4294967296.0;
                        int rank = static_cast<int>(std::pow(u, 1.8) * static_cast<double>(E_pool));
                        rank = std::min(E_pool - 1, std::max(0, rank));
                        bk[(base_e + rank) % E_pool].push_back(t);
                    }
                }
                std::vector<int32_t> he, ho(1, 0), ht;
                for (int e = 0; e < E_pool; ++e) {
                    if (bk[e].empty()) continue;
                    he.push_back(e);
                    for (int t : bk[e]) ht.push_back(t);
                    ho.push_back(static_cast<int32_t>(ht.size()));
                }
                const int32_t U = static_cast<int32_t>(he.size());
                CUDA_CHECK(cudaMalloc(&du[r],   sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&dexp[r], E_pool * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&doff[r], (E_pool + 1) * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&dtid[r], slots * sizeof(int32_t)));
                CUDA_CHECK(cudaMemcpy(du[r],   &U,        sizeof(int32_t),           cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dexp[r], he.data(), U * sizeof(int32_t),       cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(doff[r], ho.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dtid[r], ht.data(), slots * sizeof(int32_t),   cudaMemcpyHostToDevice));
            }

            auto time_mode = [&](bool allow) -> double {
                ScopedDispatchReset guard;
                dispatch_control().moe_i8reg_min_slots = 240;
                const int warmup = 8, iters = 40;
                for (int i = 0; i < warmup; ++i) {
                    Exl3MoeCsrDesc csr{du[i % kRot], dexp[i % kRot], doff[i % kRot], dtid[i % kRot], nullptr, E_pool};
                    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                        dx, w, csr, dy, slots, s.K, s.N, s.bx2, d_ws, ws_bytes, stream,
                        Exl3Epilogue::NONE, 16.0f, false, nullptr, nullptr, nullptr, -1, nullptr, allow)));
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                for (int i = 0; i < iters; ++i) {
                    Exl3MoeCsrDesc csr{du[i % kRot], dexp[i % kRot], doff[i % kRot], dtid[i % kRot], nullptr, E_pool};
                    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                        dx, w, csr, dy, slots, s.K, s.N, s.bx2, d_ws, ws_bytes, stream,
                        Exl3Epilogue::NONE, 16.0f, false, nullptr, nullptr, nullptr, -1, nullptr, allow)));
                }
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return static_cast<double>(ms) * 1000.0 / static_cast<double>(iters);
            };

            const double us_base  = time_mode(false);
            const double us_i8reg = time_mode(true);
            std::printf("  Zipf T=%2d (slots=%3d): base=%7.1f us | i8reg=%7.1f us | speedup=%.2fx\n",
                        T, slots, us_base, us_i8reg, us_base / us_i8reg);
            rows.push_back({s.name, "zipf_T" + std::to_string(T), s.bx2, s.K, s.N, slots, us_base, us_i8reg});

            for (int r = 0; r < kRot; ++r) {
                cudaFree(du[r]); cudaFree(dexp[r]); cudaFree(doff[r]); cudaFree(dtid[r]);
            }
        }
        cudaFree(dt); cudaFree(dsu); cudaFree(dsv); cudaFree(dx); cudaFree(dy);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(stream);
    return rows;
}

void write_json_report(const std::string& path, const std::string& gpu_name,
                       const std::vector<ParityRecord>& parity, const std::vector<BenchRecord>& bench) {
    std::ofstream out(path);
    CHECK(out.good(), "failed to open json output path: %s", path.c_str());
    out << "{\n";
    out << "  \"gpu\": \"" << gpu_name << "\",\n";
    out << "  \"parity\": [\n";
    for (size_t i = 0; i < parity.size(); ++i) {
        const auto& p = parity[i];
        out << "    {\"name\": \"" << p.name << "\", \"bits_x2\": " << p.bits_x2
            << ", \"K\": " << p.K << ", \"N\": " << p.N
            << ", \"cos\": " << p.cos_sim << ", \"rel_l2\": " << p.rel_l2 << "}"
            << (i + 1 < parity.size() ? "," : "") << "\n";
    }
    out << "  ],\n";
    out << "  \"benchmarks\": [\n";
    for (size_t i = 0; i < bench.size(); ++i) {
        const auto& b = bench[i];
        out << "    {\"shape\": \"" << b.shape << "\", \"dist\": \"" << b.dist
            << "\", \"bits_x2\": " << b.bits_x2 << ", \"K\": " << b.K << ", \"N\": " << b.N
            << ", \"slots\": " << b.slots << ", \"us_base\": " << b.us_base
            << ", \"us_i8reg\": " << b.us_i8reg
            << ", \"speedup\": " << (b.us_base / b.us_i8reg) << "}"
            << (i + 1 < bench.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
    std::printf("\n[JSON] Wrote report to %s\n", path.c_str());
}

} // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool run_bench = false; // Fast CTest default; pass --bench for microbenchmark sweeps
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            run_bench = true;
        } else if (std::strcmp(argv[i], "--no-bench") == 0) {
            run_bench = false;
        } else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        }
    }

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("EXL3 Register-Direct INT8-TC MoE Unit Suite — GPU: %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    const size_t ws_bytes = 64ULL << 20;
    void* d_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    std::vector<ParityRecord> parity;
    test_all_bitrates(d_ws, ws_bytes, parity);
    test_csr_geometry_and_branches(d_ws, ws_bytes, parity);
    test_numerical_edge_cases(d_ws, ws_bytes);
    test_control_fallbacks_and_amax_safety(d_ws, ws_bytes);
    test_wired_nano_chain(d_ws, ws_bytes, parity);

    std::vector<BenchRecord> bench;
    if (run_bench) {
        bench = run_benchmarks(d_ws, ws_bytes);
    }
    if (!json_path.empty()) {
        write_json_report(json_path, prop.name, parity, bench);
    }

    cudaFree(d_ws);
    std::printf("\n[ALL PASS] test_exl3_tc_microtile completed cleanly.\n");
    return 0;
}
