#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../src/runners/flash_next_launchers.hpp"

namespace {

#define CUDA_CHECK(call) do {                                                          \
    cudaError_t _e = (call);                                                           \
    if (_e != cudaSuccess) {                                                           \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1);                                                                  \
    }                                                                                  \
} while (0)

float rand_sym(uint32_t& s, float amp) {
    s = s * 1664525u + 1013904223u;
    const float u = static_cast<float>((s >> 8) & 0xFFFFFFu) * (1.0f / 16777216.0f);
    return (u * 2.0f - 1.0f) * amp;
}

void run_case(int K, bool with_suh, uint32_t& rng) {
    // 4 active experts with non-multiple-of-64 bucket counts (exercises partial-tile CTA barrier safety!)
    const int counts[4]   = {13, 64, 79, 131};
    const int active[4]   = {0, 2, 5, 7};
    constexpr int E_total = 8;
    constexpr int U_act   = 4;
    const int T_tokens    = 128;

    std::vector<int32_t> h_offsets(U_act + 1, 0);
    for (int u = 0; u < U_act; ++u) h_offsets[u + 1] = h_offsets[u] + counts[u];
    const int total_slots = h_offsets[U_act];
    const int max_tiles64 = U_act + (total_slots / 64);

    std::vector<int32_t> h_tok_ids(total_slots);
    for (int p = 0; p < total_slots; ++p) h_tok_ids[p] = (p * 17) % T_tokens;

    std::vector<__half> h_X(static_cast<size_t>(T_tokens) * K);
    for (auto& v : h_X) v = __float2half_rn(rand_sym(rng, 2.5f));

    std::vector<__half> h_suh(static_cast<size_t>(E_total) * K);
    for (auto& v : h_suh) v = __float2half_rn((rand_sym(rng, 1.0f) >= 0.0f) ? 1.0f : -1.0f);

    __half*  d_X      = nullptr;
    __half*  d_suh    = nullptr;
    int32_t* d_u_act  = nullptr;
    int32_t* d_active = nullptr;
    int32_t* d_offs   = nullptr;
    int32_t* d_tids   = nullptr;
    int8_t*  d_xq_ref = nullptr;
    int8_t*  d_xq_fst = nullptr;
    float*   d_sc_ref = nullptr;
    float*   d_sc_fst = nullptr;
    void*    d_ws     = nullptr;

    const size_t xq_bytes = static_cast<size_t>(max_tiles64) * 64ULL * static_cast<size_t>(K);
    const size_t ws_bytes = 65536ULL;
    CUDA_CHECK(cudaMalloc(&d_X,      h_X.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_suh,    h_suh.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_u_act,  sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_active, U_act * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_offs,   (U_act + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tids,   total_slots * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_xq_ref, xq_bytes));
    CUDA_CHECK(cudaMalloc(&d_xq_fst, xq_bytes));
    CUDA_CHECK(cudaMalloc(&d_sc_ref, total_slots * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sc_fst, total_slots * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ws,     ws_bytes));

    const int32_t u_act_v = U_act;
    CUDA_CHECK(cudaMemcpy(d_X,      h_X.data(),       h_X.size() * sizeof(__half),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh,    h_suh.data(),     h_suh.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_act,  &u_act_v,         sizeof(int32_t),              cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_active, active,           U_act * sizeof(int32_t),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offs,   h_offsets.data(), (U_act + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tids,   h_tok_ids.data(), total_slots * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_xq_ref, 0x33, xq_bytes));
    CUDA_CHECK(cudaMemset(d_xq_fst, 0x33, xq_bytes));
    CUDA_CHECK(cudaMemset(d_sc_ref, 0, total_slots * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_sc_fst, 0, total_slots * sizeof(float)));

    optc::fn_launch::Exl3ExpertWeightsPod ew{};
    ew.suh_base = with_suh ? d_suh : nullptr;

    optc::fn_launch::Exl3MoeCsrDescPod csr{};
    csr.d_u_active  = d_u_act;
    csr.active_exp  = d_active;
    csr.tok_offsets = d_offs;
    csr.tok_ids     = d_tids;
    csr.max_active  = U_act;

    CUDA_CHECK(optc::fn_launch::exl3_moe_input_had_tile_win_bm64_f16(
        d_X, ew, csr, d_xq_ref, d_sc_ref, d_ws, ws_bytes, total_slots, K, /*use_fast=*/false, nullptr));
    CUDA_CHECK(optc::fn_launch::exl3_moe_input_had_tile_win_bm64_f16(
        d_X, ew, csr, d_xq_fst, d_sc_fst, d_ws, ws_bytes, total_slots, K, /*use_fast=*/true, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int8_t> h_xq_ref(xq_bytes), h_xq_fst(xq_bytes);
    std::vector<float>  h_sc_ref(total_slots), h_sc_fst(total_slots);
    CUDA_CHECK(cudaMemcpy(h_xq_ref.data(), d_xq_ref, xq_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_xq_fst.data(), d_xq_fst, xq_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sc_ref.data(), d_sc_ref, total_slots * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sc_fst.data(), d_sc_fst, total_slots * sizeof(float), cudaMemcpyDeviceToHost));

    size_t xq_diffs = 0;
    for (size_t i = 0; i < xq_bytes; ++i) {
        if (h_xq_ref[i] != h_xq_fst[i]) ++xq_diffs;
    }
    size_t sc_diffs = 0;
    for (int i = 0; i < total_slots; ++i) {
        uint32_t b0, b1;
        std::memcpy(&b0, &h_sc_ref[i], 4);
        std::memcpy(&b1, &h_sc_fst[i], 4);
        if (b0 != b1) ++sc_diffs;
    }
    if (xq_diffs != 0 || sc_diffs != 0) {
        std::fprintf(stderr, "FAIL K=%d with_suh=%d: xq_diffs=%zu sc_diffs=%zu\n",
                     K, with_suh ? 1 : 0, xq_diffs, sc_diffs);
        std::exit(1);
    }
    std::printf("[PASS] E4c input_had_tile_win_fast vs legacy: K=%4d with_suh=%d -> 0-bit exact (xq_diffs=0, sc_diffs=0)\n",
                K, with_suh ? 1 : 0);

    cudaFree(d_X); cudaFree(d_suh); cudaFree(d_u_act); cudaFree(d_active);
    cudaFree(d_offs); cudaFree(d_tids); cudaFree(d_xq_ref); cudaFree(d_xq_fst);
    cudaFree(d_sc_ref); cudaFree(d_sc_fst); cudaFree(d_ws);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    uint32_t rng = 0xE4C12345u;
    run_case(256,  true,  rng);
    run_case(256,  false, rng);
    run_case(2048, true,  rng);
    run_case(2048, false, rng);
    std::printf("[ALL PASS] test_e4c_had_fast_parity\n");
    return 0;
}
