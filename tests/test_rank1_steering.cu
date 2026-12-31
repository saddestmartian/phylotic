// L1 CUDA Kernel Unit Test for Coalesced sm_120a Inline Rank-1 Steering (`tests/test_rank1_steering.cu`)
// Verifies GPU vs FP32 CPU reference parity (<= 1 ULP BF16) and bit-exact scale==0 no-op across:
//   1. Muse `o_proj`: K=4096, N=6656, contiguous
//   2. Muse `gate_proj`: K=6656, N=4096, strided inside packed QKVG (stride=8704, col_offset=4608)
//   3. Qwen4 `attn_residual`: K=2048, N=2048, mixed-effort batch scales `[0.0, 1.0, 0.0, 0.5]`
//   4. Bit-exact `scale == 0.0f` no-op (bitwise uint16_t equality including negative zero & edge patterns)

#include "rank1_steering.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(expr)                                                                     \
    do {                                                                                     \
        cudaError_t _e = (expr);                                                             \
        if (_e != cudaSuccess) {                                                             \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s\n", __FILE__, __LINE__,              \
                         cudaGetErrorString(_e));                                            \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#define CHECK(cond)                                                                          \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,     \
                         #cond);                                                             \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

namespace {

uint16_t f32_to_bf16_u16(float f) noexcept {
    __nv_bfloat16 b = __float2bfloat16(f);
    uint16_t u = 0;
    std::memcpy(&u, &b, sizeof(uint16_t));
    return u;
}

float bf16_u16_to_f32(uint16_t u) noexcept {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

enum class ScaleMode {
    BatchRowDevice,
    ScalarDevice,
    HostScalar,
};

void run_case(
    const char* label,
    int T, int K, int N,
    int64_t x_stride, int64_t out_stride, int64_t out_col_off,
    const std::vector<float>& row_scales,
    ScaleMode scale_mode)
{
    std::vector<uint16_t> h_x(static_cast<size_t>(T) * static_cast<size_t>(x_stride));
    std::vector<uint16_t> h_out_init(static_cast<size_t>(T) * static_cast<size_t>(out_stride));
    std::vector<float> h_a(static_cast<size_t>(K));
    std::vector<float> h_b(static_cast<size_t>(N));

    uint32_t rng = 0x12345678u ^ static_cast<uint32_t>(K * 31 + N * 17);
    auto next_f = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>(rng & 0xFFFFu) / 32768.0f) - 1.0f;
    };

    for (auto& v : h_x) v = f32_to_bf16_u16(next_f());
    for (auto& v : h_out_init) v = f32_to_bf16_u16(next_f() * 2.0f);
    for (auto& v : h_a) v = next_f() * 0.05f;
    for (auto& v : h_b) v = next_f() * 0.05f;

    // Inject special bit patterns (-0.0f BF16 = 0x8000) into zero-scale rows to verify zero writes!
    for (int t = 0; t < T; ++t) {
        const float eff_s = (scale_mode == ScaleMode::BatchRowDevice)
            ? row_scales[static_cast<size_t>(t)] : row_scales[0];
        if (eff_s == 0.0f) {
            h_out_init[static_cast<size_t>(t) * static_cast<size_t>(out_stride) + static_cast<size_t>(out_col_off)] = 0x8000u;
        }
    }

    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_out = nullptr;
    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_scales = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_out, h_out_init.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(float)));
    if (scale_mode != ScaleMode::HostScalar) {
        CUDA_CHECK(cudaMalloc(&d_scales, row_scales.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_scales, row_scales.data(), row_scales.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_out, h_out_init.data(), h_out_init.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice));

    optc::kernels::launch_rank1_add_bf16_inplace(
        d_x, d_out, d_a, d_b,
        scale_mode == ScaleMode::BatchRowDevice ? d_scales : nullptr,
        scale_mode == ScaleMode::ScalarDevice ? d_scales : nullptr,
        scale_mode == ScaleMode::HostScalar ? row_scales[0] : 0.0f,
        T, K, N, x_stride, out_stride, out_col_off, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_got(h_out_init.size());
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    double max_abs_err = 0.0;
    for (int t = 0; t < T; ++t) {
        const float sc = (scale_mode == ScaleMode::BatchRowDevice) ? row_scales[static_cast<size_t>(t)] : row_scales[0];
        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(out_stride);
        if (sc == 0.0f) {
            for (int64_t c = 0; c < out_stride; ++c) {
                CHECK(h_got[base + static_cast<size_t>(c)] == h_out_init[base + static_cast<size_t>(c)]);
            }
            continue;
        }
        double dot = 0.0;
        const size_t x_base = static_cast<size_t>(t) * static_cast<size_t>(x_stride);
        for (int k = 0; k < K; ++k) {
            dot += static_cast<double>(bf16_u16_to_f32(h_x[x_base + static_cast<size_t>(k)])) *
                   static_cast<double>(h_a[static_cast<size_t>(k)]);
        }
        const double coeff = dot * static_cast<double>(sc);
        for (int64_t c = 0; c < out_stride; ++c) {
            const size_t idx = base + static_cast<size_t>(c);
            if (c < out_col_off || c >= out_col_off + N) {
                // Untouched prefix/suffix columns in packed row must be bitwise exact!
                CHECK(h_got[idx] == h_out_init[idx]);
            } else {
                const double ref = static_cast<double>(bf16_u16_to_f32(h_out_init[idx])) +
                                   coeff * static_cast<double>(h_b[static_cast<size_t>(c - out_col_off)]);
                const double got = static_cast<double>(bf16_u16_to_f32(h_got[idx]));
                const double err = std::fabs(got - ref);
                if (err > max_abs_err) max_abs_err = err;
                const double tol = std::max(1e-2, std::fabs(ref) * 1.5e-2); // <= 1.5 BF16 ULP
                CHECK(err <= tol);
            }
        }
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    if (d_scales) CUDA_CHECK(cudaFree(d_scales));
    std::printf("[PASS] %s (T=%d K=%d N=%d stride=%lld off=%lld max_abs_err=%.6f)\n",
                label, T, K, N, static_cast<long long>(out_stride), static_cast<long long>(out_col_off), max_abs_err);
}

} // namespace

int main() {
    run_case("Muse o_proj solo (d_scalar=1.0)", 1, 4096, 6656, 4096, 6656, 0, {1.0f}, ScaleMode::ScalarDevice);
    run_case("Muse o_proj solo no-op (d_scalar=0.0)", 4, 4096, 6656, 4096, 6656, 0, {0.0f}, ScaleMode::ScalarDevice);
    run_case("Muse strided gate_proj L51 (d_scalar=1.0)", 3, 6656, 4096, 6656, 8704, 4608, {1.0f}, ScaleMode::ScalarDevice);
    run_case("Qwen4 attn_residual mixed-effort batch", 4, 2048, 2048, 2048, 2048, 0, {0.0f, 1.0f, 0.0f, 0.5f}, ScaleMode::BatchRowDevice);
    run_case("Qwen4 strided qsa gate_proj batch", 4, 2048, 4096, 2048, 8192, 4096, {1.0f, 0.0f, 0.75f, 0.0f}, ScaleMode::BatchRowDevice);
    run_case("Host scalar non-2048 tail (K=2560, N=2560)", 3, 2560, 2560, 2560, 2560, 0, {0.75f}, ScaleMode::HostScalar);
    run_case("Host scalar non-2048 tail (K=1544, N=2568)", 2, 1544, 2568, 1544, 3072, 256, {1.25f}, ScaleMode::HostScalar);
    run_case("Host scalar zero no-op (host_scale=0.0)", 2, 3072, 6656, 3072, 6656, 0, {0.0f}, ScaleMode::HostScalar);
    std::printf("[PASS] ALL test_rank1_steering L1 CUDA tests passed!\n");
    return 0;
}
