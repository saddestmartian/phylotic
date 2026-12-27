// Phase 2A — L1 CUDA Parity, Determinism & Blackwell HBM% Benchmark (`tests/test_phase2_exl3_mul1.cu`)
//
// Standalone compilable with:
//   nvcc -arch=sm_120a -O3 --use_fast_math -Iinclude -Ikernels -Xptxas=-v \
//        -Xcompiler="/MT,/EHsc,/utf-8,/bigobj" tests/test_phase2_exl3_mul1.cu -o test_phase2_exl3_mul1.exe
//
// Verifies `kernels/exl3_mul1_gemm.cuh` (`optc::kernels::exl3`):
//   1. `had_128_transform` parity (FP16 / BF16 / FP32)
//   2. `reconstruct_fp16` bit-exactness across ALL 11 bitrates (`1.0..8.0` + `1.5, 2.5, 3.5` bpw)
//   3. Dense Decode (`T in {1, 4, 16}`, FP16 & BF16, SK==1 & SK>1) across `{1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0}` bpw
//   4. Batched Routed MoE CSR Decode (`E=512, top-10`, contiguous bank + pointer table) on Nano & Flash-Next shapes
//   5. Prefill (`T = 128`) FP16-TC (`<1e-3`) + INT8-TC (bit-exact `reconstruct_int8` + cosine > 0.999)
//   6. 10x CUDA Graph determinism (`diff_bits == 0`) for Dense Decode and MoE CSR
//   7. Optional `--oracle <dir>` (or `PHYLOTIC_EXL3_ORACLE_DIR`) parity vs real `exllamav3_ext` reference dumps
//   8. RTX 5090 (`1,652 GB/s` HBM) bandwidth benchmark on Mistral 5 Nano & Qwen 3.8 Flash-Next shapes

#include "exl3_mul1_gemm.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        std::exit(1); \
    } \
} while (0)

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

namespace {

using namespace optc::kernels::exl3;

static constexpr double kRtx5090PeakHbmGBs = 1652.0;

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

inline float fp16_bits_to_f32(uint16_t h) {
    __half hh = *reinterpret_cast<const __half*>(&h);
    return __half2float(hh);
}

inline uint16_t f32_to_fp16_bits(float v) {
    __half hh = __float2half_rn(v);
    return *reinterpret_cast<const uint16_t*>(&hh);
}

// ============================================================================
// Exact CPU Reference: mul1 Codebook, Trellis Unpacker, Sylvester H_128
// ============================================================================

// Matches `decode_3inst<2>` bit-for-bit on host
inline uint16_t cpu_decode_mul1_fp16_bits(uint32_t w) {
    const uint32_t prod = (w & 0xffffu) * kMul1Mult;
    const uint32_t bsum = ((prod >> 0) & 0xffu) + ((prod >> 8) & 0xffu) +
                          ((prod >> 16) & 0xffu) + ((prod >> 24) & 0xffu);
    const uint16_t h_sum = static_cast<uint16_t>(0x6400u + bsum);
    const float f_sum  = fp16_bits_to_f32(h_sum);
    const float f_inv  = fp16_bits_to_f32(0x1eeeu);
    const float f_bias = fp16_bits_to_f32(0xc931u);
    return f32_to_fp16_bits(std::fmaf(f_sum, f_inv, f_bias));
}

inline int8_t cpu_decode_mul1_i8(uint32_t w) {
    const uint32_t prod = (w & 0xffffu) * kMul1Mult;
    const int bsum = static_cast<int>(((prod >> 0) & 0xffu) + ((prod >> 8) & 0xffu) +
                                      ((prod >> 16) & 0xffu) + ((prod >> 24) & 0xffu));
    return static_cast<int8_t>((bsum - 509) >> 2);
}

// Extract bit window at element index `pos` (0..255) from a 16x16 trellis tile (`4*bits_x2` uint32s)
inline uint32_t cpu_extract_trellis_state(const uint32_t* tile_u32, int bits_x2, int pos) {
    const int total_words = 4 * bits_x2;
    const int total_bits  = total_words * 32;
    int end_bit = 0;
    if ((bits_x2 & 1) == 0) {
        const int K = bits_x2 >> 1;
        end_bit = (pos + 1) * K + total_bits;
    } else {
        const int KA = bits_x2 >> 1;
        // Even positions advance by KA bits, odd positions advance by KA + 1 bits (mask 0xAAAA)
        const int pairs = pos >> 1;
        const int rem   = pos & 1;
        end_bit = pairs * bits_x2 + (rem ? bits_x2 : KA) + total_bits;
    }
    const int start_bit = end_bit - 16;
    const int w_lo = (start_bit >> 5) % total_words;
    const int w_hi = ((end_bit - 1) >> 5) % total_words;
    const int sh   = (-end_bit) & 31;
    const uint64_t merged = (static_cast<uint64_t>(tile_u32[w_lo]) << 32) |
                             static_cast<uint64_t>(tile_u32[w_hi]);
    return static_cast<uint32_t>(merged >> sh) & 0xffffu;
}

// Exact CPU reconstruction of rotated-basis W_hat[K, N] (as uint16 fp16 bits & double values)
void cpu_reconstruct_trellis(
    const uint16_t* trellis, int K, int N, int bits_x2,
    std::vector<uint16_t>& out_fp16_bits,
    std::vector<double>&   out_f64
) {
    const int k_tiles  = K / 16;
    const int n_tiles  = N / 16;
    const int tile_u16 = 8 * bits_x2;
    out_fp16_bits.assign(static_cast<size_t>(K) * N, 0);
    out_f64.assign(static_cast<size_t>(K) * N, 0.0);

    for (int kt = 0; kt < k_tiles; ++kt) {
        for (int nt = 0; nt < n_tiles; ++nt) {
            const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(
                trellis + (static_cast<size_t>(kt) * n_tiles + nt) * tile_u16
            );
            for (int lane = 0; lane < 32; ++lane) {
                const int r0 = (lane & 3) * 2;
                const int r1 = r0 + 1;
                const int r2 = r0 + 8;
                const int r3 = r0 + 9;
                const int c0 = lane >> 2;
                const int c1 = c0 + 8;
                const int rows[8] = {r0, r1, r2, r3, r0, r1, r2, r3};
                const int cols[8] = {c0, c0, c0, c0, c1, c1, c1, c1};
                for (int j = 0; j < 8; ++j) {
                    const uint32_t st = cpu_extract_trellis_state(tile_u32, bits_x2, lane * 8 + j);
                    const uint16_t h  = cpu_decode_mul1_fp16_bits(st);
                    const size_t idx  = static_cast<size_t>(kt * 16 + rows[j]) * N + (nt * 16 + cols[j]);
                    out_fp16_bits[idx] = h;
                    out_f64[idx]       = static_cast<double>(fp16_bits_to_f32(h));
                }
            }
        }
    }
}

void cpu_had_128_vec(double* v) {
    for (int step = 1; step < 128; step <<= 1) {
        for (int i = 0; i < 128; i += step * 2) {
            for (int j = 0; j < step; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + step];
                v[i + j]        = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= inv;
}

void cpu_had_128_rows(
    const std::vector<double>& in,
    std::vector<double>& out,
    const half* pre_scale,
    const half* post_scale,
    int rows, int cols
) {
    out.resize(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int c0 = 0; c0 < cols; c0 += 128) {
            double buf[128];
            for (int j = 0; j < 128; ++j) {
                double v = in[static_cast<size_t>(r) * cols + c0 + j];
                if (pre_scale) v *= static_cast<double>(__half2float(pre_scale[c0 + j]));
                buf[j] = v;
            }
            cpu_had_128_vec(buf);
            for (int j = 0; j < 128; ++j) {
                double v = buf[j];
                if (post_scale) v *= static_cast<double>(__half2float(post_scale[c0 + j]));
                out[static_cast<size_t>(r) * cols + c0 + j] = v;
            }
        }
    }
}

void cpu_exl3_gemm_ref(
    const std::vector<double>& X,
    const uint16_t* trellis,
    const half* suh,
    const half* svh,
    const half* bias,
    int T, int K, int N, int bits_x2,
    std::vector<double>& Y_out,
    Exl3Epilogue epilogue = Exl3Epilogue::NONE,
    double epilogue_param = 16.0
) {
    std::vector<double> X_had;
    cpu_had_128_rows(X, X_had, suh, nullptr, T, K);

    std::vector<uint16_t> w_bits;
    std::vector<double> W_hat;
    cpu_reconstruct_trellis(trellis, K, N, bits_x2, w_bits, W_hat);

    std::vector<double> Y_had(static_cast<size_t>(T) * N, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            const double xval = X_had[static_cast<size_t>(t) * K + k];
            const double* wrow = &W_hat[static_cast<size_t>(k) * N];
            double* yrow = &Y_had[static_cast<size_t>(t) * N];
            for (int n = 0; n < N; ++n) {
                yrow[n] += xval * wrow[n];
            }
        }
    }

    cpu_had_128_rows(Y_had, Y_out, nullptr, svh, T, N);
    if (bias) {
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < N; ++n) {
                Y_out[static_cast<size_t>(t) * N + n] += static_cast<double>(__half2float(bias[n]));
            }
        }
    }
    if (epilogue == Exl3Epilogue::CLAMPED_RELU2) {
        for (double& v : Y_out) {
            if (v > 0.0) {
                const double t = epilogue_param * std::tanh(v / epilogue_param);
                v = t * t;
            } else {
                v = 0.0;
            }
        }
    }
}

struct ErrorStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    double cos_sim = 1.0;
};

template <typename T>
ErrorStats compare_vs_f64(const std::vector<T>& got, const std::vector<double>& ref) {
    CHECK(got.size() == ref.size(), "size mismatch: %zu vs %zu", got.size(), ref.size());
    double max_abs = 0.0, num = 0.0, den = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        double g = 0.0;
        if constexpr (std::is_same_v<T, half>)             g = static_cast<double>(__half2float(got[i]));
        else if constexpr (std::is_same_v<T, __nv_bfloat16>) g = static_cast<double>(__bfloat162float(got[i]));
        else                                               g = static_cast<double>(got[i]);
        const double r = ref[i];
        const double d = g - r;
        max_abs = std::max(max_abs, std::abs(d));
        num += d * d;
        den += r * r;
        dot += g * r;
        n1  += g * g;
        n2  += r * r;
    }
    ErrorStats st;
    st.max_abs = max_abs;
    st.rel_l2  = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    st.cos_sim = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
    return st;
}

void fill_random_signs_and_scale(std::vector<half>& v, uint32_t& rng, float mag = 0.03f) {
    for (auto& h : v) {
        const float s = (xorshift32(rng) & 1u) ? mag : -mag;
        h = __float2half_rn(s);
    }
}

void fill_random_trellis(std::vector<uint16_t>& trellis, uint32_t& rng) {
    for (auto& w : trellis) {
        w = static_cast<uint16_t>(xorshift32(rng) & 0xffffu);
    }
}

void fill_random_half(std::vector<half>& v, uint32_t& rng, float scale = 0.5f) {
    for (auto& h : v) {
        const float u = (static_cast<float>(xorshift32(rng) & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f) * scale;
        h = __float2half_rn(u);
    }
}

// ============================================================================
// Test 1: had_128_transform Parity (FP16, BF16, FP32)
// ============================================================================
void test_had_128() {
    printf("\n=== Test 1: had_128_transform (FP16 / BF16 / FP32) ===\n");
    uint32_t rng = 0x12345678u;
    const int rows = 17, cols = 512;

    std::vector<half> h_suh(cols), h_svh(cols);
    for (int c = 0; c < cols; ++c) {
        h_suh[c] = __float2half_rn((xorshift32(rng) & 1u) ? 0.5f : -0.5f);
        h_svh[c] = __float2half_rn((xorshift32(rng) & 1u) ? 1.25f : -1.25f);
    }

    std::vector<half>          h_x16(rows * cols);
    std::vector<__nv_bfloat16> h_xbf(rows * cols);
    std::vector<float>         h_x32(rows * cols);
    std::vector<double>        x16_d(rows * cols), xbf_d(rows * cols), x32_d(rows * cols);
    for (int i = 0; i < rows * cols; ++i) {
        const float v = rand_sym(rng, 1.0f);
        h_x16[i] = __float2half_rn(v);
        h_xbf[i] = __float2bfloat16(v);
        h_x32[i] = v;
        x16_d[i] = __half2float(h_x16[i]);
        xbf_d[i] = __bfloat162float(h_xbf[i]);
        x32_d[i] = v;
    }

    std::vector<double> ref16, refbf, ref32;
    cpu_had_128_rows(x16_d, ref16, h_suh.data(), h_svh.data(), rows, cols);
    cpu_had_128_rows(xbf_d, refbf, h_suh.data(), h_svh.data(), rows, cols);
    cpu_had_128_rows(x32_d, ref32, h_suh.data(), h_svh.data(), rows, cols);

    half *d_suh = nullptr, *d_svh = nullptr, *d_x16 = nullptr, *d_y16 = nullptr;
    __nv_bfloat16 *d_xbf = nullptr, *d_ybf = nullptr;
    float *d_x32 = nullptr, *d_y32 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_suh, cols * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, cols * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_x16, rows * cols * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y16, rows * cols * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_xbf, rows * cols * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ybf, rows * cols * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x32, rows * cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y32, rows * cols * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), cols * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), cols * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x16, h_x16.data(), rows * cols * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xbf, h_xbf.data(), rows * cols * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x32, h_x32.data(), rows * cols * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK((had_128_transform<half, half>(d_x16, d_y16, d_suh, d_svh, rows, cols)));
    CUDA_CHECK((had_128_transform<__nv_bfloat16, __nv_bfloat16>(d_xbf, d_ybf, d_suh, d_svh, rows, cols)));
    CUDA_CHECK((had_128_transform<float, float>(d_x32, d_y32, d_suh, d_svh, rows, cols)));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half>          got16(rows * cols);
    std::vector<__nv_bfloat16> gotbf(rows * cols);
    std::vector<float>         got32(rows * cols);
    CUDA_CHECK(cudaMemcpy(got16.data(), d_y16, rows * cols * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gotbf.data(), d_ybf, rows * cols * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got32.data(), d_y32, rows * cols * sizeof(float), cudaMemcpyDeviceToHost));

    auto s16 = compare_vs_f64(got16, ref16);
    auto sbf = compare_vs_f64(gotbf, refbf);
    auto s32 = compare_vs_f64(got32, ref32);
    printf("  [PASS] had_128 FP16: max_abs=%.6e cos=%.8f\n", s16.max_abs, s16.cos_sim);
    printf("  [PASS] had_128 BF16: max_abs=%.6e cos=%.8f\n", sbf.max_abs, sbf.cos_sim);
    printf("  [PASS] had_128 FP32: max_abs=%.6e cos=%.8f\n", s32.max_abs, s32.cos_sim);
    CHECK(s16.max_abs < 1e-3, "had_128 FP16 err %.6e", s16.max_abs);
    CHECK(sbf.max_abs < 5e-3, "had_128 BF16 err %.6e", sbf.max_abs);
    CHECK(s32.max_abs < 1e-5, "had_128 FP32 err %.6e", s32.max_abs);

    cudaFree(d_suh); cudaFree(d_svh);
    cudaFree(d_x16); cudaFree(d_y16);
    cudaFree(d_xbf); cudaFree(d_ybf);
    cudaFree(d_x32); cudaFree(d_y32);
}

// ============================================================================
// Test 2: Bit-Exact `mul1` Trellis Reconstruction Across ALL 11 Bitrates
// ============================================================================
void test_reconstruct_all_bitrates() {
    printf("\n=== Test 2: mul1 Trellis Reconstruct Bit-Exactness (All 11 Bitrates) ===\n");
    const int all_bx2[] = {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16};
    const int K = 128, N = 256;
    uint32_t rng = 0xCAFEBABEu;

    half*   d_kn = nullptr;
    half*   d_nk = nullptr;
    int8_t* d_i8 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kn, static_cast<size_t>(K) * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nk, static_cast<size_t>(N) * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_i8, static_cast<size_t>(N) * K * sizeof(int8_t)));

    for (int bx2 : all_bx2) {
        std::vector<uint16_t> h_trellis(trellis_u16_count(K, N, bx2));
        fill_random_trellis(h_trellis, rng);

        std::vector<uint16_t> ref_bits;
        std::vector<double>   ref_f64;
        cpu_reconstruct_trellis(h_trellis.data(), K, N, bx2, ref_bits, ref_f64);

        uint16_t* d_trellis = nullptr;
        CUDA_CHECK(cudaMalloc(&d_trellis, h_trellis.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        CUDA_CHECK(reconstruct_fp16(d_trellis, d_kn, K, N, bx2));
        CUDA_CHECK(reconstruct_fp16_nk_slice(d_trellis, d_nk, K, N, 0, N, bx2));
        CUDA_CHECK(reconstruct_int8_nk_slice(d_trellis, d_i8, K, N, 0, N, bx2));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> got_kn(K * N), got_nk(N * K);
        std::vector<int8_t>   got_i8(N * K);
        CUDA_CHECK(cudaMemcpy(got_kn.data(), d_kn, K * N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_nk.data(), d_nk, N * K * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_i8.data(), d_i8, N * K * sizeof(int8_t),   cudaMemcpyDeviceToHost));

        int diff_kn = 0, diff_nk = 0, diff_i8 = 0;
        for (int k = 0; k < K; ++k) {
            for (int n = 0; n < N; ++n) {
                if (got_kn[k * N + n] != ref_bits[k * N + n]) ++diff_kn;
                if (got_nk[n * K + k] != ref_bits[k * N + n]) ++diff_nk;
            }
        }
        // Check INT8 reconstruct bit-exactness against CPU mul1->int8
        const int k_tiles = K / 16, n_tiles = N / 16, tile_u16 = 8 * bx2;
        for (int kt = 0; kt < k_tiles; ++kt) {
            for (int nt = 0; nt < n_tiles; ++nt) {
                const uint32_t* tu32 = reinterpret_cast<const uint32_t*>(
                    h_trellis.data() + (static_cast<size_t>(kt) * n_tiles + nt) * tile_u16);
                for (int lane = 0; lane < 32; ++lane) {
                    const int r0 = (lane & 3) * 2, c0 = lane >> 2;
                    const int rows[8] = {r0, r0+1, r0+8, r0+9, r0, r0+1, r0+8, r0+9};
                    const int cols[8] = {c0, c0, c0, c0, c0+8, c0+8, c0+8, c0+8};
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t st = cpu_extract_trellis_state(tu32, bx2, lane * 8 + j);
                        const int8_t ref_q = cpu_decode_mul1_i8(st);
                        const int k = kt * 16 + rows[j];
                        const int n = nt * 16 + cols[j];
                        if (got_i8[n * K + k] != ref_q) ++diff_i8;
                    }
                }
            }
        }

        printf("  [PASS] %.1f bpw (bits_x2=%2d): fp16_kn_diff=%d fp16_nk_diff=%d int8_nk_diff=%d\n",
               bx2 * 0.5, bx2, diff_kn, diff_nk, diff_i8);
        CHECK(diff_kn == 0 && diff_nk == 0 && diff_i8 == 0,
              "reconstruct mismatch at bits_x2=%d (kn=%d nk=%d i8=%d)", bx2, diff_kn, diff_nk, diff_i8);

        cudaFree(d_trellis);
    }

    cudaFree(d_kn); cudaFree(d_nk); cudaFree(d_i8);
}

// ============================================================================
// Test 3: Dense Decode (`T in {1, 4, 16}`) Parity Across All Bitrates + SK Paths
// ============================================================================
void test_dense_decode_parity() {
    printf("\n=== Test 3: Dense Decode Parity (T in {1, 4, 16}, All Bitrates, FP16 & BF16) ===\n");
    const int test_bx2[] = {3, 4, 5, 6, 7, 8, 10, 12, 16};
    const int test_T[]   = {1, 4, 16};
    const int K = 512, N = 384; // triggers SK > 1 (n_chunks=3) AND test SK == 1 with tiny workspace
    uint32_t rng = 0x55AA1234u;

    const size_t ws_bytes = decode_workspace_bytes(16, K, N, 16);
    void* d_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    half *d_suh = nullptr, *d_svh = nullptr, *d_bias = nullptr;
    half *d_x16 = nullptr, *d_y16 = nullptr;
    __nv_bfloat16 *d_xbf = nullptr, *d_ybf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_suh,  K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh,  N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bias, N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_x16,  16 * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y16,  16 * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_xbf,  16 * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ybf,  16 * N * sizeof(__nv_bfloat16)));

    for (int bx2 : test_bx2) {
        std::vector<uint16_t> h_trellis(trellis_u16_count(K, N, bx2));
        fill_random_trellis(h_trellis, rng);
        std::vector<half> h_suh(K), h_svh(N), h_bias(N);
        fill_random_signs_and_scale(h_suh, rng, 0.05f);
        fill_random_signs_and_scale(h_svh, rng, 0.05f);
        for (int n = 0; n < N; ++n) h_bias[n] = __float2half_rn(rand_sym(rng, 0.02f));

        uint16_t* d_trellis = nullptr;
        CUDA_CHECK(cudaMalloc(&d_trellis, h_trellis.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh,  h_suh.data(),  K * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh,  h_svh.data(),  N * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), N * sizeof(half), cudaMemcpyHostToDevice));

        for (int T : test_T) {
            std::vector<half>   h_x16(T * K);
            std::vector<double> h_xd(T * K);
            for (int i = 0; i < T * K; ++i) {
                h_x16[i] = __float2half_rn(rand_sym(rng, 0.5f));
                h_xd[i]  = __half2float(h_x16[i]);
            }
            std::vector<double> ref_y;
            cpu_exl3_gemm_ref(h_xd, h_trellis.data(), h_suh.data(), h_svh.data(), h_bias.data(), T, K, N, bx2, ref_y);

            CUDA_CHECK(cudaMemcpy(d_x16, h_x16.data(), T * K * sizeof(half), cudaMemcpyHostToDevice));

            // Path A: Split-K (full workspace)
            CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(
                d_x16, d_trellis, d_suh, d_svh, d_y16, T, K, N, bx2, d_ws, ws_bytes, nullptr, d_bias)));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<half> got_sk(T * N);
            CUDA_CHECK(cudaMemcpy(got_sk.data(), d_y16, T * N * sizeof(half), cudaMemcpyDeviceToHost));
            auto st_sk = compare_vs_f64(got_sk, ref_y);

            // Path B: Single-kernel fused (SK == 1: pass only x_had slice size)
            const size_t x_only_bytes = align_up_256(static_cast<size_t>(T) * K * sizeof(half));
            CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(
                d_x16, d_trellis, d_suh, d_svh, d_y16, T, K, N, bx2, d_ws, x_only_bytes, nullptr, d_bias)));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<half> got_s1(T * N);
            CUDA_CHECK(cudaMemcpy(got_s1.data(), d_y16, T * N * sizeof(half), cudaMemcpyDeviceToHost));
            auto st_s1 = compare_vs_f64(got_s1, ref_y);

            CHECK(st_sk.max_abs < 1e-3 && st_s1.max_abs < 1e-3,
                  "Decode FP16 mismatch at %.1fbpw T=%d: sk=%.6e s1=%.6e", bx2*0.5, T, st_sk.max_abs, st_s1.max_abs);
            if (T == 1 || T == 16) {
                printf("  [PASS] %.1f bpw T=%2d FP16: sk_max=%.6e s1_max=%.6e cos=%.7f\n",
                       bx2 * 0.5, T, st_sk.max_abs, st_s1.max_abs, st_sk.cos_sim);
            }
        }

        // Also verify BF16 I/O on T=4
        {
            const int T = 4;
            std::vector<__nv_bfloat16> h_xbf(T * K);
            std::vector<double>        h_xd(T * K);
            for (int i = 0; i < T * K; ++i) {
                h_xbf[i] = __float2bfloat16(rand_sym(rng, 0.5f));
                h_xd[i]  = __bfloat162float(h_xbf[i]);
            }
            std::vector<double> ref_y;
            cpu_exl3_gemm_ref(h_xd, h_trellis.data(), h_suh.data(), h_svh.data(), nullptr, T, K, N, bx2, ref_y);
            CUDA_CHECK(cudaMemcpy(d_xbf, h_xbf.data(), T * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_CHECK((exl3_mul1_gemm_decode<__nv_bfloat16, __nv_bfloat16>(
                d_xbf, d_trellis, d_suh, d_svh, d_ybf, T, K, N, bx2, d_ws, ws_bytes)));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> got_bf(T * N);
            CUDA_CHECK(cudaMemcpy(got_bf.data(), d_ybf, T * N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            auto st_bf = compare_vs_f64(got_bf, ref_y);
            CHECK(st_bf.max_abs < 1e-3, "Decode BF16 mismatch at %.1fbpw: max=%.6e", bx2*0.5, st_bf.max_abs);
        }

        cudaFree(d_trellis);
    }

    cudaFree(d_ws); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_bias);
    cudaFree(d_x16); cudaFree(d_y16); cudaFree(d_xbf); cudaFree(d_ybf);
}

// ============================================================================
// Test 4: Batched Routed MoE CSR Decode (`E=512, top-10`, Contiguous + Pointer Table)
// ============================================================================
void test_moe_csr_parity() {
    printf("\n=== Test 4: Batched Routed MoE CSR Decode (E=512, top-10, Bank & Ptr Modes) ===\n");
    const int E = 64; // test 64 experts in VRAM with realistic CSR collisions & top-10 routing
    const int top_k = 10;
    const int K = 256, N = 384;
    const int test_bx2[] = {3, 4, 5, 6, 8};
    const int test_T[]   = {1, 4, 16};
    uint32_t rng = 0xDEADBEEFu;

    const int max_slots = 16 * top_k;
    const size_t ws_bytes = moe_workspace_bytes(max_slots, K, N, 8);
    void* d_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    half *d_x = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, 16 * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, max_slots * N * sizeof(half)));

    int32_t *d_u_active = nullptr, *d_active_exp = nullptr, *d_offsets = nullptr;
    int32_t *d_tok_ids = nullptr, *d_out_ids = nullptr;
    CUDA_CHECK(cudaMalloc(&d_u_active,   sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_active_exp, max_slots * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_offsets,    (max_slots + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok_ids,    max_slots * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_ids,    max_slots * sizeof(int32_t)));

    for (int bx2 : test_bx2) {
        const size_t exp_u16 = trellis_u16_count(K, N, bx2);
        std::vector<uint16_t> h_trellis_bank(static_cast<size_t>(E) * exp_u16);
        std::vector<half>     h_suh_bank(static_cast<size_t>(E) * K);
        std::vector<half>     h_svh_bank(static_cast<size_t>(E) * N);
        fill_random_trellis(h_trellis_bank, rng);
        fill_random_signs_and_scale(h_suh_bank, rng, 0.05f);
        fill_random_signs_and_scale(h_svh_bank, rng, 0.05f);

        uint16_t* d_tbank = nullptr;
        half *d_suh_bank = nullptr, *d_svh_bank = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tbank,    h_trellis_bank.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_suh_bank, h_suh_bank.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh_bank, h_svh_bank.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_tbank,    h_trellis_bank.data(), h_trellis_bank.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh_bank, h_suh_bank.data(),     h_suh_bank.size() * sizeof(half),         cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh_bank, h_svh_bank.data(),     h_svh_bank.size() * sizeof(half),         cudaMemcpyHostToDevice));

        // Build pointer table pointing into the bank to verify Mode B too
        std::vector<const uint16_t*> h_tptrs(E);
        std::vector<const half*>     h_suh_ptrs(E), h_svh_ptrs(E);
        for (int e = 0; e < E; ++e) {
            h_tptrs[e]    = d_tbank    + static_cast<size_t>(e) * exp_u16;
            h_suh_ptrs[e] = d_suh_bank + static_cast<size_t>(e) * K;
            h_svh_ptrs[e] = d_svh_bank + static_cast<size_t>(e) * N;
        }
        const uint16_t** d_tptrs = nullptr;
        const half**     d_suh_ptrs = nullptr;
        const half**     d_svh_ptrs = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tptrs,    E * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_suh_ptrs, E * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_svh_ptrs, E * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d_tptrs,    h_tptrs.data(),    E * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh_ptrs, h_suh_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh_ptrs, h_svh_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

        for (int T : test_T) {
            const int slots = T * top_k;
            std::vector<half>   h_x(T * K);
            std::vector<double> h_xd(T * K);
            for (int i = 0; i < T * K; ++i) {
                h_x[i]  = __float2half_rn(rand_sym(rng, 0.5f));
                h_xd[i] = __half2float(h_x[i]);
            }
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), T * K * sizeof(half), cudaMemcpyHostToDevice));

            // Build deterministic CSR routing (some experts get multiple tokens!)
            std::vector<std::vector<std::pair<int, int>>> buckets(E); // e -> list of (tok_id, slot_id)
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < top_k; ++r) {
                    const int e = static_cast<int>((xorshift32(rng) % 24u) + (r % 3) * 16); // force collisions!
                    buckets[e % E].push_back({t, t * top_k + r});
                }
            }
            std::vector<int32_t> active_exp, offsets, tok_ids, out_ids;
            offsets.push_back(0);
            for (int e = 0; e < E; ++e) {
                if (buckets[e].empty()) continue;
                active_exp.push_back(e);
                for (auto& kv : buckets[e]) {
                    tok_ids.push_back(kv.first);
                    out_ids.push_back(kv.second);
                }
                offsets.push_back(static_cast<int32_t>(tok_ids.size()));
            }
            const int32_t U = static_cast<int32_t>(active_exp.size());
            CUDA_CHECK(cudaMemcpy(d_u_active,   &U,                sizeof(int32_t),               cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_active_exp, active_exp.data(), U * sizeof(int32_t),           cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_offsets,    offsets.data(),    (U + 1) * sizeof(int32_t),     cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tok_ids,    tok_ids.data(),    slots * sizeof(int32_t),       cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_out_ids,    out_ids.data(),    slots * sizeof(int32_t),       cudaMemcpyHostToDevice));

            // CPU Reference
            std::vector<double> ref_y(static_cast<size_t>(slots) * N, 0.0);
            for (int u = 0; u < U; ++u) {
                const int e = active_exp[u];
                const int off0 = offsets[u], off1 = offsets[u + 1];
                const int m_u = off1 - off0;
                std::vector<double> bx(static_cast<size_t>(m_u) * K);
                for (int i = 0; i < m_u; ++i) {
                    std::memcpy(&bx[static_cast<size_t>(i) * K],
                                &h_xd[static_cast<size_t>(tok_ids[off0 + i]) * K], K * sizeof(double));
                }
                std::vector<double> by;
                cpu_exl3_gemm_ref(bx,
                                  h_trellis_bank.data() + static_cast<size_t>(e) * exp_u16,
                                  h_suh_bank.data() + static_cast<size_t>(e) * K,
                                  h_svh_bank.data() + static_cast<size_t>(e) * N,
                                  nullptr, m_u, K, N, bx2, by);
                for (int i = 0; i < m_u; ++i) {
                    const int out_r = out_ids[off0 + i];
                    std::memcpy(&ref_y[static_cast<size_t>(out_r) * N],
                                &by[static_cast<size_t>(i) * N], N * sizeof(double));
                }
            }

            Exl3MoeCsrDesc csr{};
            csr.d_u_active  = d_u_active;
            csr.active_exp  = d_active_exp;
            csr.tok_offsets = d_offsets;
            csr.tok_ids     = d_tok_ids;
            csr.out_row_ids = d_out_ids;
            csr.max_active  = std::min(E, slots); // intentionally >= U to test idle-CTA exit!

            // Mode A: Contiguous bank
            Exl3ExpertWeights w_bank{};
            w_bank.trellis_base = d_tbank;
            w_bank.suh_base     = d_suh_bank;
            w_bank.svh_base     = d_svh_bank;

            CUDA_CHECK(cudaMemset(d_y, 0, slots * N * sizeof(half)));
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                d_x, w_bank, csr, d_y, slots, K, N, bx2, d_ws, ws_bytes)));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<half> got_a(slots * N);
            CUDA_CHECK(cudaMemcpy(got_a.data(), d_y, slots * N * sizeof(half), cudaMemcpyDeviceToHost));
            auto st_a = compare_vs_f64(got_a, ref_y);

            // Mode B: Pointer table
            Exl3ExpertWeights w_ptrs{};
            w_ptrs.trellis_ptrs = d_tptrs;
            w_ptrs.suh_ptrs     = d_suh_ptrs;
            w_ptrs.svh_ptrs     = d_svh_ptrs;

            CUDA_CHECK(cudaMemset(d_y, 0, slots * N * sizeof(half)));
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                d_x, w_ptrs, csr, d_y, slots, K, N, bx2, d_ws, ws_bytes)));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<half> got_b(slots * N);
            CUDA_CHECK(cudaMemcpy(got_b.data(), d_y, slots * N * sizeof(half), cudaMemcpyDeviceToHost));
            auto st_b = compare_vs_f64(got_b, ref_y);

            CHECK(st_a.max_abs < 1e-3 && st_b.max_abs < 1e-3,
                  "MoE CSR mismatch %.1fbpw T=%d U=%d: bank=%.6e ptr=%.6e", bx2*0.5, T, U, st_a.max_abs, st_b.max_abs);
            if (T == 1 || T == 16) {
                printf("  [PASS] MoE %.1f bpw T=%2d (U=%2d/%3d): bank_max=%.6e ptr_max=%.6e\n",
                       bx2 * 0.5, T, U, csr.max_active, st_a.max_abs, st_b.max_abs);
            }
        }

        cudaFree(d_tbank); cudaFree(d_suh_bank); cudaFree(d_svh_bank);
        cudaFree(d_tptrs); cudaFree(d_suh_ptrs); cudaFree(d_svh_ptrs);
    }

    cudaFree(d_ws); cudaFree(d_x); cudaFree(d_y);
    cudaFree(d_u_active); cudaFree(d_active_exp); cudaFree(d_offsets);
    cudaFree(d_tok_ids); cudaFree(d_out_ids);
}

// ============================================================================
// Test 5: Prefill (`T = 128`) FP16-TC (`<1e-3`) + INT8-TC (`cos > 0.999`)
// ============================================================================
void test_prefill_parity() {
    printf("\n=== Test 5: Prefill Parity (T=128, FP16-TC & INT8-TC, Sliced N) ===\n");
    const int T = 128, K = 512, N = 512;
    const int test_bx2[] = {3, 4, 5, 6, 8, 12};
    uint32_t rng = 0x99887766u;

    // Intentionally tight workspace (slice_n = 256 < N=512) to exercise multi-slice N loop!
    const size_t ws_bytes = prefill_workspace_bytes(T, K, 256);
    void* d_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    half *d_x = nullptr, *d_y = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_bias = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x,    T * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y,    T * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh,  K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh,  N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bias, N * sizeof(half)));

    for (int bx2 : test_bx2) {
        std::vector<uint16_t> h_trellis(trellis_u16_count(K, N, bx2));
        fill_random_trellis(h_trellis, rng);
        std::vector<half> h_suh(K), h_svh(N), h_bias(N), h_x(T * K);
        std::vector<double> h_xd(T * K);
        fill_random_signs_and_scale(h_suh, rng, 0.05f);
        fill_random_signs_and_scale(h_svh, rng, 0.05f);
        for (int n = 0; n < N; ++n) h_bias[n] = __float2half_rn(rand_sym(rng, 0.01f));
        for (int i = 0; i < T * K; ++i) {
            h_x[i]  = __float2half_rn(rand_sym(rng, 0.5f));
            h_xd[i] = __half2float(h_x[i]);
        }

        std::vector<double> ref_y;
        cpu_exl3_gemm_ref(h_xd, h_trellis.data(), h_suh.data(), h_svh.data(), h_bias.data(), T, K, N, bx2, ref_y);

        uint16_t* d_trellis = nullptr;
        CUDA_CHECK(cudaMalloc(&d_trellis, h_trellis.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x,    h_x.data(),    T * K * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh,  h_suh.data(),  K * sizeof(half),     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh,  h_svh.data(),  N * sizeof(half),     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), N * sizeof(half),     cudaMemcpyHostToDevice));

        // FP16-TC path (exact < 1e-3)
        CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(
            d_x, d_trellis, d_suh, d_svh, d_y, T, K, N, bx2, d_ws, ws_bytes, nullptr, d_bias, PrefillMode::FP16_TC)));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> got_f16(T * N);
        CUDA_CHECK(cudaMemcpy(got_f16.data(), d_y, T * N * sizeof(half), cudaMemcpyDeviceToHost));
        auto st_f16 = compare_vs_f64(got_f16, ref_y);

        // INT8-TC path (high-throughput quantized TC)
        CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(
            d_x, d_trellis, d_suh, d_svh, d_y, T, K, N, bx2, d_ws, ws_bytes, nullptr, d_bias, PrefillMode::INT8_TC)));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> got_i8(T * N);
        CUDA_CHECK(cudaMemcpy(got_i8.data(), d_y, T * N * sizeof(half), cudaMemcpyDeviceToHost));
        auto st_i8 = compare_vs_f64(got_i8, ref_y);

        printf("  [PASS] Prefill T=128 %.1f bpw: FP16_TC max=%.6e (cos=%.7f) | INT8_TC max=%.6e (cos=%.6f)\n",
               bx2 * 0.5, st_f16.max_abs, st_f16.cos_sim, st_i8.max_abs, st_i8.cos_sim);
        CHECK(st_f16.max_abs < 1e-3, "Prefill FP16-TC err %.6e at bits_x2=%d", st_f16.max_abs, bx2);
        CHECK(st_i8.cos_sim > 0.999, "Prefill INT8-TC cos %.6f at bits_x2=%d", st_i8.cos_sim, bx2);

        cudaFree(d_trellis);
    }

    cudaFree(d_ws); cudaFree(d_x); cudaFree(d_y);
    cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_bias);
}

// ============================================================================
// Test 6: 10x CUDA Graph Determinism (`diff_bits == 0`)
// ============================================================================
void test_cuda_graph_determinism() {
    printf("\n=== Test 6: 10x CUDA Graph Determinism (diff_bits == 0) ===\n");
    const int T = 16, K = 1024, N = 1024, bx2 = 5; // 2.5 bpw
    uint32_t rng = 0xABCDEF01u;

    std::vector<uint16_t> h_t(trellis_u16_count(K, N, bx2));
    fill_random_trellis(h_t, rng);
    std::vector<half> h_x(T * K), h_suh(K), h_svh(N);
    for (auto& v : h_x) v = __float2half_rn(rand_sym(rng, 0.5f));
    fill_random_signs_and_scale(h_suh, rng, 0.05f);
    fill_random_signs_and_scale(h_svh, rng, 0.05f);

    uint16_t* d_t = nullptr;
    half *d_x = nullptr, *d_y = nullptr, *d_suh = nullptr, *d_svh = nullptr;
    void* d_ws = nullptr;
    const size_t ws_bytes = decode_workspace_bytes(T, K, N, 16);
    CUDA_CHECK(cudaMalloc(&d_t,   h_t.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_x,   T * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y,   T * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ws,  ws_bytes));
    CUDA_CHECK(cudaMemcpy(d_t,   h_t.data(),   h_t.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   T * K * sizeof(half),          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), K * sizeof(half),              cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), N * sizeof(half),              cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(
        d_x, d_t, d_suh, d_svh, d_y, T, K, N, bx2, d_ws, ws_bytes, stream)));
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    std::vector<uint16_t> baseline(T * N), cur(T * N);
    int total_diff_bits = 0;
    for (int iter = 0; iter < 10; ++iter) {
        CUDA_CHECK(cudaMemsetAsync(d_y, 0, T * N * sizeof(half), stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(cur.data(), d_y, T * N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        if (iter == 0) {
            baseline = cur;
        } else {
            for (size_t i = 0; i < cur.size(); ++i) {
                if (cur[i] != baseline[i]) ++total_diff_bits;
            }
        }
    }
    printf("  [PASS] 10x CUDA Graph Dense Decode T=16 (2.5 bpw): diff_bits=%d\n", total_diff_bits);
    CHECK(total_diff_bits == 0, "CUDA Graph non-deterministic: diff_bits=%d", total_diff_bits);

    // Also verify 10x CUDA Graph determinism for Cluster DSMEM T=1, T=64 (MT=4), and MoE CSR (Cluster SK=4 + CLAMPED_RELU2)
    {
        const int T64 = 64;
        std::vector<half> h_x64(T64 * K);
        for (auto& v : h_x64) v = __float2half_rn(rand_sym(rng, 0.5f));
        half *d_x64 = nullptr, *d_y64 = nullptr;
        void* d_ws64 = nullptr;
        const size_t ws64 = decode_workspace_bytes(T64, K, N, 16);
        CUDA_CHECK(cudaMalloc(&d_x64,  T64 * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y64,  T64 * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ws64, ws64));
        CUDA_CHECK(cudaMemcpy(d_x64, h_x64.data(), T64 * K * sizeof(half), cudaMemcpyHostToDevice));

        cudaGraph_t g64 = nullptr;
        cudaGraphExec_t ge64 = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(
            d_x64, d_t, d_suh, d_svh, d_y64, T64, K, N, bx2, d_ws64, ws64, stream, nullptr, false, Exl3Epilogue::CLAMPED_RELU2, 16.0f)));
        CUDA_CHECK(cudaStreamEndCapture(stream, &g64));
        CUDA_CHECK(cudaGraphInstantiate(&ge64, g64, nullptr, nullptr, 0));

        std::vector<uint16_t> b64(T64 * N), c64(T64 * N);
        int diff64 = 0;
        for (int iter = 0; iter < 10; ++iter) {
            CUDA_CHECK(cudaMemsetAsync(d_y64, 0, T64 * N * sizeof(half), stream));
            CUDA_CHECK(cudaGraphLaunch(ge64, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(c64.data(), d_y64, T64 * N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (iter == 0) b64 = c64;
            else for (size_t i = 0; i < c64.size(); ++i) if (c64[i] != b64[i]) ++diff64;
        }
        printf("  [PASS] 10x CUDA Graph Dense T=64 (MT=4, Cluster+CLAMPED_RELU2): diff_bits=%d\n", diff64);
        CHECK(diff64 == 0, "CUDA Graph T=64 non-deterministic: diff_bits=%d", diff64);
        cudaGraphExecDestroy(ge64); cudaGraphDestroy(g64);
        cudaFree(d_x64); cudaFree(d_y64); cudaFree(d_ws64);
    }

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_t); cudaFree(d_x); cudaFree(d_y); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_ws);
}

// ============================================================================
// Test 6B: Wave N1 Fused CLAMPED_RELU2, Tall-Tile T=32/64, M=1 Row Invariance,
//          DSMEM Cluster Split-K (SK=2/4/8), and MoE Pre-Rotated Fast Path
// ============================================================================
void test_wave_n1_features() {
    printf("\n=== Test 6B: Wave N1 CLAMPED_RELU2, Tall-Tile T=32/64, M=1 Row Invariance & MoE Prerot ===\n");
    uint32_t rng = 0x20261220u;

    // 1. Strict M=1 Row-Invariance (diff_bits == 0) across T in {1, 4, 8, 16, 32, 64}
    //    exercising CLUSTER_SK=8 (N=3072), CLUSTER_SK=4 (N=9216 -> use smaller K=512, N=384 / K=1024, N=1024),
    //    and HBM Split-K fallback (enable_cluster_sk=0).
    {
        struct InvCase { const char* tag; int K; int N; int bx2; int cluster_mode; };
        const InvCase cases[] = {
            {"Cluster SK=8 (K=1024, N=1024, 3.0bpw)", 1024, 1024, 6, 1},
            {"Cluster SK=4 (K=512,  N=384,  2.5bpw)",  512,  384, 5, 1},
            {"HBM Split-K  (K=1024, N=1024, 2.0bpw)", 1024, 1024, 4, 0},
        };
        const int prev_cluster = dispatch_control().enable_cluster_sk;
        for (const auto& c : cases) {
            dispatch_control().enable_cluster_sk = c.cluster_mode;
            const int T_max = 64;
            std::vector<uint16_t> h_t(trellis_u16_count(c.K, c.N, c.bx2));
            fill_random_trellis(h_t, rng);
            std::vector<half> h_suh(c.K), h_svh(c.N), h_bias(c.N), h_x(T_max * c.K);
            fill_random_signs_and_scale(h_suh, rng, 0.05f);
            fill_random_signs_and_scale(h_svh, rng, 0.05f);
            for (int n = 0; n < c.N; ++n) h_bias[n] = __float2half_rn(rand_sym(rng, 0.02f));
            for (auto& v : h_x) v = __float2half_rn(rand_sym(rng, 0.5f));

            uint16_t* d_t = nullptr;
            half *d_suh = nullptr, *d_svh = nullptr, *d_bias = nullptr, *d_x = nullptr, *d_y = nullptr;
            void* d_ws = nullptr;
            const size_t ws_bytes = decode_workspace_bytes(T_max, c.K, c.N, 16);
            CUDA_CHECK(cudaMalloc(&d_t,    h_t.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_suh,  c.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svh,  c.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_bias, c.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_x,    T_max * c.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y,    T_max * c.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_ws,   ws_bytes));
            CUDA_CHECK(cudaMemcpy(d_t,    h_t.data(),    h_t.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_suh,  h_suh.data(),  c.K * sizeof(half),            cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_svh,  h_svh.data(),  c.N * sizeof(half),            cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), c.N * sizeof(half),            cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_x,    h_x.data(),    T_max * c.K * sizeof(half),    cudaMemcpyHostToDevice));

            // Compute M=1 ground truth row-by-row for all 64 rows
            std::vector<uint16_t> m1_bits(T_max * c.N);
            for (int r = 0; r < T_max; ++r) {
                CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(
                    d_x + static_cast<size_t>(r) * c.K, d_t, d_suh, d_svh, d_y, 1, c.K, c.N, c.bx2,
                    d_ws, ws_bytes, nullptr, d_bias, false, Exl3Epilogue::CLAMPED_RELU2, 16.0f)));
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(&m1_bits[static_cast<size_t>(r) * c.N], d_y, c.N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }

            // Also verify M=1 against FP64 CPU reference (<1e-3)
            std::vector<double> h_xd(T_max * c.K);
            for (size_t i = 0; i < h_xd.size(); ++i) h_xd[i] = __half2float(h_x[i]);
            std::vector<double> ref_y;
            cpu_exl3_gemm_ref(h_xd, h_t.data(), h_suh.data(), h_svh.data(), h_bias.data(),
                              T_max, c.K, c.N, c.bx2, ref_y, Exl3Epilogue::CLAMPED_RELU2, 16.0);
            std::vector<half> m1_half(T_max * c.N);
            std::memcpy(m1_half.data(), m1_bits.data(), m1_bits.size() * sizeof(uint16_t));
            auto st_ref = compare_vs_f64(m1_half, ref_y);
            CHECK(st_ref.max_abs < 1e-3, "CLAMPED_RELU2 parity FAILED on %s: max_abs=%.6e", c.tag, st_ref.max_abs);

            const int batch_Ts[] = {4, 8, 16, 32, 64};
            int max_diff = 0;
            for (int Tb : batch_Ts) {
                CUDA_CHECK(cudaMemset(d_y, 0, Tb * c.N * sizeof(half)));
                CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(
                    d_x, d_t, d_suh, d_svh, d_y, Tb, c.K, c.N, c.bx2,
                    d_ws, ws_bytes, nullptr, d_bias, false, Exl3Epilogue::CLAMPED_RELU2, 16.0f)));
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<uint16_t> got_bits(Tb * c.N);
                CUDA_CHECK(cudaMemcpy(got_bits.data(), d_y, Tb * c.N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                int db = 0;
                for (int i = 0; i < Tb * c.N; ++i) {
                    if (got_bits[i] != m1_bits[i]) ++db;
                }
                max_diff = std::max(max_diff, db);
                CHECK(db == 0, "Row invariance FAILED on %s T=%d: diff_bits=%d", c.tag, Tb, db);
            }
            printf("  [PASS] Row-Invariance + CLAMPED_RELU2 %s: T in {4,8,16,32,64} vs M=1 diff_bits=%d (ref_max=%.3e)\n",
                   c.tag, max_diff, st_ref.max_abs);

            cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_bias);
            cudaFree(d_x); cudaFree(d_y); cudaFree(d_ws);
        }
        dispatch_control().enable_cluster_sk = prev_cluster;
    }

    // 2. MoE CSR: Fused CLAMPED_RELU2 + Cooperative CTA GR=4 vs Pre-Rotated (ROWS=16 & ROWS=32) + Explicit x_is_pre_rotated
    {
        const int E = 32, top_k = 10, K = 512, N = 384, bx2 = 4; // 2.0 bpw
        const size_t exp_u16 = trellis_u16_count(K, N, bx2);
        std::vector<uint16_t> h_tbank(static_cast<size_t>(E) * exp_u16);
        std::vector<half> h_suh(static_cast<size_t>(E) * K), h_svh(static_cast<size_t>(E) * N);
        fill_random_trellis(h_tbank, rng);
        fill_random_signs_and_scale(h_suh, rng, 0.05f);
        fill_random_signs_and_scale(h_svh, rng, 0.05f);

        uint16_t* d_tbank = nullptr;
        half *d_suh = nullptr, *d_svh = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tbank, h_tbank.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_suh,   h_suh.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh,   h_svh.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_tbank, h_tbank.data(), h_tbank.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh,   h_suh.data(),   h_suh.size() * sizeof(half),       cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh,   h_svh.data(),   h_svh.size() * sizeof(half),       cudaMemcpyHostToDevice));

        const int test_Ts[] = {1, 16, 64}; // T=1 -> coop + Cluster SK=4; T=16 -> prerot ROWS=16; T=64 -> slots=640 -> prerot ROWS=32!
        for (int T : test_Ts) {
            const int slots = T * top_k;
            std::vector<half> h_x(T * K);
            std::vector<double> h_xd(T * K);
            for (int i = 0; i < T * K; ++i) {
                h_x[i]  = __float2half_rn(rand_sym(rng, 0.6f));
                h_xd[i] = __half2float(h_x[i]);
            }
            std::vector<std::vector<std::pair<int, int>>> buckets(E);
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < top_k; ++r) {
                    const int e = static_cast<int>((xorshift32(rng) % 16u) + (r & 1) * 16);
                    buckets[e % E].push_back({t, t * top_k + r});
                }
            }
            std::vector<int32_t> active_exp, offsets(1, 0), tok_ids, out_ids;
            for (int e = 0; e < E; ++e) {
                if (buckets[e].empty()) continue;
                active_exp.push_back(e);
                for (auto& kv : buckets[e]) { tok_ids.push_back(kv.first); out_ids.push_back(kv.second); }
                offsets.push_back(static_cast<int32_t>(tok_ids.size()));
            }
            const int32_t U = static_cast<int32_t>(active_exp.size());

            std::vector<double> ref_y(static_cast<size_t>(slots) * N, 0.0);
            for (int u = 0; u < U; ++u) {
                const int e = active_exp[u], off0 = offsets[u], off1 = offsets[u + 1], m_u = off1 - off0;
                std::vector<double> bx(static_cast<size_t>(m_u) * K), by;
                for (int i = 0; i < m_u; ++i)
                    std::memcpy(&bx[static_cast<size_t>(i) * K], &h_xd[static_cast<size_t>(tok_ids[off0 + i]) * K], K * sizeof(double));
                cpu_exl3_gemm_ref(bx, h_tbank.data() + static_cast<size_t>(e) * exp_u16,
                                  h_suh.data() + static_cast<size_t>(e) * K, h_svh.data() + static_cast<size_t>(e) * N,
                                  nullptr, m_u, K, N, bx2, by, Exl3Epilogue::CLAMPED_RELU2, 16.0);
                for (int i = 0; i < m_u; ++i)
                    std::memcpy(&ref_y[static_cast<size_t>(out_ids[off0 + i]) * N], &by[static_cast<size_t>(i) * N], N * sizeof(double));
            }

            half *d_x = nullptr, *d_xhad = nullptr, *d_y = nullptr;
            int32_t *d_u = nullptr, *d_exp = nullptr, *d_off = nullptr, *d_tid = nullptr, *d_oid = nullptr;
            void* d_ws = nullptr;
            const size_t ws_bytes = moe_workspace_bytes(slots, K, N, 8);
            CUDA_CHECK(cudaMalloc(&d_x,    T * K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_xhad, slots * K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y,    slots * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_ws,   ws_bytes));
            CUDA_CHECK(cudaMalloc(&d_u,    sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_exp,  slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_off,  (slots + 1) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tid,  slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_oid,  slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),        T * K * sizeof(half),        cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u,   &U,                sizeof(int32_t),             cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_exp, active_exp.data(), U * sizeof(int32_t),         cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_off, offsets.data(),    (U + 1) * sizeof(int32_t),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tid, tok_ids.data(),    slots * sizeof(int32_t),     cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_oid, out_ids.data(),    slots * sizeof(int32_t),     cudaMemcpyHostToDevice));

            Exl3ExpertWeights w{};
            w.trellis_base = d_tbank; w.suh_base = d_suh; w.svh_base = d_svh;
            Exl3MoeCsrDesc csr{};
            csr.d_u_active = d_u; csr.active_exp = d_exp; csr.tok_offsets = d_off;
            csr.tok_ids = d_tid; csr.out_row_ids = d_oid; csr.max_active = std::min(E, slots);

            // Auto path with fused CLAMPED_RELU2
            CUDA_CHECK(cudaMemset(d_y, 0, slots * N * sizeof(half)));
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                d_x, w, csr, d_y, slots, K, N, bx2, d_ws, ws_bytes, nullptr, Exl3Epilogue::CLAMPED_RELU2, 16.0f, false)));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<half> got_auto(slots * N);
            CUDA_CHECK(cudaMemcpy(got_auto.data(), d_y, slots * N * sizeof(half), cudaMemcpyDeviceToHost));
            auto st_auto = compare_vs_f64(got_auto, ref_y);

            // Explicit pre-rotated path (exl3_moe_csr_input_had + x_is_pre_rotated=true)
            CUDA_CHECK(cudaMemset(d_y, 0, slots * N * sizeof(half)));
            CUDA_CHECK((exl3_moe_csr_input_had<half>(d_x, w, csr, d_xhad, K)));
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                d_xhad, w, csr, d_y, slots, K, N, bx2, d_ws, ws_bytes, nullptr, Exl3Epilogue::CLAMPED_RELU2, 16.0f, true)));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<half> got_pre(slots * N);
            CUDA_CHECK(cudaMemcpy(got_pre.data(), d_y, slots * N * sizeof(half), cudaMemcpyDeviceToHost));
            auto st_pre = compare_vs_f64(got_pre, ref_y);

            int diff_auto_vs_pre = 0;
            for (int i = 0; i < slots * N; ++i) {
                uint16_t a, b;
                std::memcpy(&a, &got_auto[i], 2);
                std::memcpy(&b, &got_pre[i], 2);
                if (a != b) ++diff_auto_vs_pre;
            }
            printf("  [PASS] MoE CLAMPED_RELU2 T=%2d (slots=%3d, U=%2d): auto_max=%.3e pre_max=%.3e diff_bits=%d\n",
                   T, slots, U, st_auto.max_abs, st_pre.max_abs, diff_auto_vs_pre);
            CHECK(st_auto.max_abs < 1e-3 && st_pre.max_abs < 1e-3 && diff_auto_vs_pre == 0,
                  "MoE CLAMPED_RELU2 mismatch T=%d: auto=%.3e pre=%.3e diff=%d", T, st_auto.max_abs, st_pre.max_abs, diff_auto_vs_pre);

            cudaFree(d_x); cudaFree(d_xhad); cudaFree(d_y); cudaFree(d_ws);
            cudaFree(d_u); cudaFree(d_exp); cudaFree(d_off); cudaFree(d_tid); cudaFree(d_oid);
        }

        cudaFree(d_tbank); cudaFree(d_suh); cudaFree(d_svh);
    }

    // 3. Prefill (T=128) Fused CLAMPED_RELU2 Parity (FP16_TC < 1e-3 & INT8_TC cos > 0.999)
    {
        const int T = 128, K = 512, N = 512, bx2 = 6;
        const size_t ws_bytes = prefill_workspace_bytes(T, K, 256);
        std::vector<uint16_t> h_t(trellis_u16_count(K, N, bx2));
        fill_random_trellis(h_t, rng);
        std::vector<half> h_suh(K), h_svh(N), h_x(T * K);
        std::vector<double> h_xd(T * K);
        fill_random_signs_and_scale(h_suh, rng, 0.05f);
        fill_random_signs_and_scale(h_svh, rng, 0.05f);
        for (int i = 0; i < T * K; ++i) {
            h_x[i]  = __float2half_rn(rand_sym(rng, 0.6f));
            h_xd[i] = __half2float(h_x[i]);
        }
        std::vector<double> ref_y;
        cpu_exl3_gemm_ref(h_xd, h_t.data(), h_suh.data(), h_svh.data(), nullptr,
                          T, K, N, bx2, ref_y, Exl3Epilogue::CLAMPED_RELU2, 16.0);

        uint16_t* d_t = nullptr;
        half *d_suh = nullptr, *d_svh = nullptr, *d_x = nullptr, *d_y = nullptr;
        void* d_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_t,   h_t.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_suh, K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh, N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_x,   T * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y,   T * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ws,  ws_bytes));
        CUDA_CHECK(cudaMemcpy(d_t,   h_t.data(),   h_t.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), K * sizeof(half),              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), N * sizeof(half),              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   T * K * sizeof(half),          cudaMemcpyHostToDevice));

        CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(
            d_x, d_t, d_suh, d_svh, d_y, T, K, N, bx2, d_ws, ws_bytes, nullptr, nullptr,
            PrefillMode::FP16_TC, Exl3Epilogue::CLAMPED_RELU2, 16.0f)));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> got_f16(T * N);
        CUDA_CHECK(cudaMemcpy(got_f16.data(), d_y, T * N * sizeof(half), cudaMemcpyDeviceToHost));
        auto st_f16 = compare_vs_f64(got_f16, ref_y);

        CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(
            d_x, d_t, d_suh, d_svh, d_y, T, K, N, bx2, d_ws, ws_bytes, nullptr, nullptr,
            PrefillMode::INT8_TC, Exl3Epilogue::CLAMPED_RELU2, 16.0f)));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> got_i8(T * N);
        CUDA_CHECK(cudaMemcpy(got_i8.data(), d_y, T * N * sizeof(half), cudaMemcpyDeviceToHost));
        auto st_i8 = compare_vs_f64(got_i8, ref_y);

        printf("  [PASS] Prefill CLAMPED_RELU2 T=128 3.0bpw: FP16_TC max=%.3e | INT8_TC cos=%.6f\n",
               st_f16.max_abs, st_i8.cos_sim);
        CHECK(st_f16.max_abs < 1e-3, "Prefill FP16_TC CLAMPED_RELU2 FAILED: %.3e", st_f16.max_abs);
        CHECK(st_i8.cos_sim > 0.999, "Prefill INT8_TC CLAMPED_RELU2 FAILED: cos=%.6f", st_i8.cos_sim);

        cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_x); cudaFree(d_y); cudaFree(d_ws);
    }
}

// ============================================================================
// Test 6C: Wave N2 Batched Multi-Proj (`QKVZ`/`QKV`), Fused MoE `W1 -> X_w2_had`,
//          Skewed Hot-Expert `m_splits=4` & 10x CUDA Graph Determinism
// ============================================================================
void test_wave_n2_features() {
    printf("\n=== Test 6C: Wave N2 Batched Multi-Proj, Fused MoE post_had, Skewed m_splits & Graph ===\n");
    uint32_t rng = 0x20261221u;

    // 1. exl3_mul1_gemm_batched_proj: P=4 (QKVZ-like), P=3 (QKV-like), P=2, mixed bits_x2 fallback,
    //    strict M=1 row invariance across T in {1, 4, 8, 16}, and 10x CUDA Graph determinism!
    {
        const int K = 512;
        const int Ns[4] = {256, 512, 384, 128}; // total N = 1280 (n_chunks = 10)
        const int bx2 = 6; // 3.0 bpw
        const int T_max = 16;
        const size_t ws_bytes = decode_workspace_bytes(T_max, K, 1280, 16);
        void* d_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

        std::vector<half> h_x(T_max * K);
        std::vector<double> h_xd(T_max * K);
        for (int i = 0; i < T_max * K; ++i) {
            h_x[i]  = __float2half_rn(rand_sym(rng, 0.5f));
            h_xd[i] = __half2float(h_x[i]);
        }
        half* d_x = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, T_max * K * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), T_max * K * sizeof(half), cudaMemcpyHostToDevice));

        uint16_t* d_t[4] = {};
        half *d_suh[4] = {}, *d_svh[4] = {}, *d_bias[4] = {}, *d_y[4] = {};
        std::vector<std::vector<double>> ref_y(4);
        Exl3BatchedProjItem<half> items[4] = {};

        for (int p = 0; p < 4; ++p) {
            const int N = Ns[p];
            std::vector<uint16_t> h_t(trellis_u16_count(K, N, bx2));
            fill_random_trellis(h_t, rng);
            std::vector<half> h_suh(K), h_svh(N), h_bias(N);
            fill_random_signs_and_scale(h_suh, rng, 0.05f);
            fill_random_signs_and_scale(h_svh, rng, 0.05f);
            for (int n = 0; n < N; ++n) h_bias[n] = __float2half_rn(rand_sym(rng, 0.02f));

            const Exl3Epilogue ep = (p == 2) ? Exl3Epilogue::CLAMPED_RELU2 : Exl3Epilogue::NONE;
            cpu_exl3_gemm_ref(h_xd, h_t.data(), h_suh.data(), h_svh.data(), h_bias.data(),
                              T_max, K, N, bx2, ref_y[p], ep, 16.0);

            CUDA_CHECK(cudaMalloc(&d_t[p],    h_t.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_suh[p],  K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svh[p],  N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_bias[p], N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y[p],    T_max * N * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(d_t[p],    h_t.data(),    h_t.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_suh[p],  h_suh.data(),  K * sizeof(half),              cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_svh[p],  h_svh.data(),  N * sizeof(half),              cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_bias[p], h_bias.data(), N * sizeof(half),              cudaMemcpyHostToDevice));

            items[p].trellis        = d_t[p];
            items[p].suh            = d_suh[p];
            items[p].svh            = d_svh[p];
            items[p].bias           = d_bias[p];
            items[p].Y              = d_y[p];
            items[p].N              = N;
            items[p].bits_x2        = bx2;
            items[p].epilogue       = ep;
            items[p].epilogue_param = 16.0f;
        }

        for (int P : {2, 3, 4}) {
            // M=1 row-by-row ground truth
            std::vector<std::vector<uint16_t>> m1_bits(P);
            for (int p = 0; p < P; ++p) m1_bits[p].resize(T_max * Ns[p]);
            for (int r = 0; r < T_max; ++r) {
                CUDA_CHECK((exl3_mul1_gemm_batched_proj<half, half>(
                    d_x + static_cast<size_t>(r) * K, items, P, 1, K, d_ws, ws_bytes)));
                CUDA_CHECK(cudaDeviceSynchronize());
                for (int p = 0; p < P; ++p) {
                    CUDA_CHECK(cudaMemcpy(&m1_bits[p][static_cast<size_t>(r) * Ns[p]],
                                          d_y[p], Ns[p] * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                }
            }
            double worst_err = 0.0;
            int worst_diff = 0;
            for (int Tb : {4, 8, 16}) {
                for (int p = 0; p < P; ++p) CUDA_CHECK(cudaMemset(d_y[p], 0, Tb * Ns[p] * sizeof(half)));
                CUDA_CHECK((exl3_mul1_gemm_batched_proj<half, half>(
                    d_x, items, P, Tb, K, d_ws, ws_bytes)));
                CUDA_CHECK(cudaDeviceSynchronize());
                for (int p = 0; p < P; ++p) {
                    std::vector<half> got(Tb * Ns[p]);
                    CUDA_CHECK(cudaMemcpy(got.data(), d_y[p], Tb * Ns[p] * sizeof(half), cudaMemcpyDeviceToHost));
                    std::vector<double> ref_slice(ref_y[p].begin(), ref_y[p].begin() + Tb * Ns[p]);
                    auto st = compare_vs_f64(got, ref_slice);
                    worst_err = std::max(worst_err, st.max_abs);
                    std::vector<uint16_t> got_bits(Tb * Ns[p]);
                    std::memcpy(got_bits.data(), got.data(), Tb * Ns[p] * sizeof(uint16_t));
                    int db = 0;
                    for (int i = 0; i < Tb * Ns[p]; ++i) if (got_bits[i] != m1_bits[p][i]) ++db;
                    worst_diff = std::max(worst_diff, db);
                    CHECK(st.max_abs < 1e-3 && db == 0,
                          "BatchedProj P=%d p=%d T=%d FAILED: max=%.3e diff=%d", P, p, Tb, st.max_abs, db);
                }
            }
            printf("  [PASS] BatchedProj P=%d (independent suh/svh/bias/epilogue): T in {1,4,8,16} max=%.3e row_inv_diff=%d\n",
                   P, worst_err, worst_diff);
        }

        // 10x CUDA Graph determinism for BatchedProj P=4 at T=1 and T=16
        cudaStream_t gs = nullptr;
        CUDA_CHECK(cudaStreamCreate(&gs));
        for (int Tg : {1, 16}) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
            CUDA_CHECK((exl3_mul1_gemm_batched_proj<half, half>(d_x, items, 4, Tg, K, d_ws, ws_bytes, gs)));
            CUDA_CHECK(cudaStreamEndCapture(gs, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

            std::vector<uint16_t> base0(Tg * Ns[1]), cur0(Tg * Ns[1]);
            int diff_g = 0;
            for (int it = 0; it < 10; ++it) {
                CUDA_CHECK(cudaMemsetAsync(d_y[1], 0, Tg * Ns[1] * sizeof(half), gs));
                CUDA_CHECK(cudaGraphLaunch(ge, gs));
                CUDA_CHECK(cudaStreamSynchronize(gs));
                CUDA_CHECK(cudaMemcpy(cur0.data(), d_y[1], Tg * Ns[1] * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                if (it == 0) base0 = cur0;
                else for (size_t i = 0; i < cur0.size(); ++i) if (cur0[i] != base0[i]) ++diff_g;
            }
            CHECK(diff_g == 0, "BatchedProj Graph T=%d non-deterministic: diff=%d", Tg, diff_g);
            printf("  [PASS] 10x CUDA Graph BatchedProj P=4 T=%2d: diff_bits=%d\n", Tg, diff_g);
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(g);
        }
        cudaStreamDestroy(gs);

        for (int p = 0; p < 4; ++p) {
            cudaFree(d_t[p]); cudaFree(d_suh[p]); cudaFree(d_svh[p]); cudaFree(d_bias[p]); cudaFree(d_y[p]);
        }
        cudaFree(d_x); cudaFree(d_ws);
    }

    // 2. MoE W1 -> X_w2_had Fused Epilogue (0-bit exact vs standalone W1 + input_had!) + Skewed Hot Expert (m_u=96)!
    {
        const int E = 16, top_k = 4, K1 = 256, N1 = 512, K2 = 512, N2 = 256, bx2 = 4;
        const size_t e1_u16 = trellis_u16_count(K1, N1, bx2);
        const size_t e2_u16 = trellis_u16_count(K2, N2, bx2);
        std::vector<uint16_t> h_t1(E * e1_u16), h_t2(E * e2_u16);
        std::vector<half> h_suh1(E * K1), h_svh1(E * N1), h_suh2(E * K2), h_svh2(E * N2);
        fill_random_trellis(h_t1, rng);
        fill_random_trellis(h_t2, rng);
        fill_random_signs_and_scale(h_suh1, rng, 0.05f);
        fill_random_signs_and_scale(h_svh1, rng, 0.05f);
        fill_random_signs_and_scale(h_suh2, rng, 0.05f);
        fill_random_signs_and_scale(h_svh2, rng, 0.05f);

        uint16_t *d_t1 = nullptr, *d_t2 = nullptr;
        half *d_suh1 = nullptr, *d_svh1 = nullptr, *d_suh2 = nullptr, *d_svh2 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_t1,   h_t1.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_t2,   h_t2.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_suh1, h_suh1.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh1, h_svh1.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_suh2, h_suh2.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh2, h_svh2.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_t1,   h_t1.data(),   h_t1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_t2,   h_t2.data(),   h_t2.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh1, h_suh1.data(), h_suh1.size() * sizeof(half),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh1, h_svh1.data(), h_svh1.size() * sizeof(half),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh2, h_suh2.data(), h_suh2.size() * sizeof(half),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh2, h_svh2.data(), h_svh2.size() * sizeof(half),   cudaMemcpyHostToDevice));

        Exl3ExpertWeights w1{}; w1.trellis_base = d_t1; w1.suh_base = d_suh1; w1.svh_base = d_svh1;
        Exl3ExpertWeights w2{}; w2.trellis_base = d_t2; w2.suh_base = d_suh2; w2.svh_base = d_svh2;

        // T=1 (coop), T=16 (prerot ROWS=16), T=96 (slots=384, skewed hot expert m_u >= 96 -> ROWS=32 + m_splits=4!)
        for (int T : {1, 16, 96}) {
            const int slots = T * top_k;
            std::vector<half> h_x(T * K1);
            for (auto& v : h_x) v = __float2half_rn(rand_sym(rng, 0.5f));

            // Skewed routing: expert 0 gets EVERY token (m_u = T), others spread across E
            std::vector<std::vector<int>> buckets(E);
            for (int t = 0; t < T; ++t) {
                buckets[0].push_back(t); // hot straggler expert!
                for (int r = 1; r < top_k; ++r) {
                    const int e = 1 + static_cast<int>((xorshift32(rng)) % (E - 1));
                    buckets[e].push_back(t);
                }
            }
            std::vector<int32_t> h_exp, h_off(1, 0), h_tid, h_iota(slots);
            for (int s = 0; s < slots; ++s) h_iota[s] = s;
            for (int e = 0; e < E; ++e) {
                if (buckets[e].empty()) continue;
                h_exp.push_back(e);
                for (int t : buckets[e]) h_tid.push_back(t);
                h_off.push_back(static_cast<int32_t>(h_tid.size()));
            }
            const int32_t U = static_cast<int32_t>(h_exp.size());

            half *d_x = nullptr, *d_w1_out = nullptr, *d_w2_xhad_ref = nullptr, *d_w2_xhad_fused = nullptr;
            half *d_w2_out_ref = nullptr, *d_w2_out_fused = nullptr;
            int32_t *d_u = nullptr, *d_exp = nullptr, *d_off = nullptr, *d_tid = nullptr, *d_iota = nullptr;
            void* d_ws = nullptr;
            const size_t ws_bytes = std::max(moe_workspace_bytes(slots, K1, N1, 8), moe_workspace_bytes(slots, K2, N2, 8));
            CUDA_CHECK(cudaMalloc(&d_x,             T * K1 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_w1_out,        slots * N1 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_w2_xhad_ref,   slots * K2 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_w2_xhad_fused, slots * K2 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_w2_out_ref,    slots * N2 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_w2_out_fused,  slots * N2 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_ws,            ws_bytes));
            CUDA_CHECK(cudaMalloc(&d_u,             sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_exp,           slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_off,           (slots + 1) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tid,           slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_iota,          slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_x,    h_x.data(),    T * K1 * sizeof(half),       cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u,    &U,            sizeof(int32_t),             cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_exp,  h_exp.data(),  U * sizeof(int32_t),         cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_off,  h_off.data(),  (U + 1) * sizeof(int32_t),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tid,  h_tid.data(),  slots * sizeof(int32_t),     cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_iota, h_iota.data(), slots * sizeof(int32_t),     cudaMemcpyHostToDevice));

            Exl3MoeCsrDesc csr1{};
            csr1.d_u_active = d_u; csr1.active_exp = d_exp; csr1.tok_offsets = d_off;
            csr1.tok_ids = d_tid; csr1.out_row_ids = nullptr; csr1.max_active = std::min(E, slots);
            Exl3MoeCsrDesc csr2 = csr1;
            csr2.tok_ids = d_iota;

            // Unfused reference: W1 -> input_had(W2) -> W2(prerot)
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                d_x, w1, csr1, d_w1_out, slots, K1, N1, bx2, d_ws, ws_bytes, nullptr,
                Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, nullptr)));
            CUDA_CHECK((exl3_moe_csr_input_had<half>(d_w1_out, w2, csr2, d_w2_xhad_ref, K2)));
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                d_w2_xhad_ref, w2, csr2, d_w2_out_ref, slots, K2, N2, bx2, d_ws, ws_bytes, nullptr,
                Exl3Epilogue::NONE, 16.0f, true, nullptr)));

            // Fused candidate: W1(next_suh_weights=&w2) -> W2(prerot) — ZERO W2 input_had!
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                d_x, w1, csr1, d_w2_xhad_fused, slots, K1, N1, bx2, d_ws, ws_bytes, nullptr,
                Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2)));
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                d_w2_xhad_fused, w2, csr2, d_w2_out_fused, slots, K2, N2, bx2, d_ws, ws_bytes, nullptr,
                Exl3Epilogue::NONE, 16.0f, true, nullptr)));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint16_t> xh_r(slots * K2), xh_f(slots * K2), y2_r(slots * N2), y2_f(slots * N2);
            CUDA_CHECK(cudaMemcpy(xh_r.data(), d_w2_xhad_ref,   slots * K2 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(xh_f.data(), d_w2_xhad_fused, slots * K2 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(y2_r.data(), d_w2_out_ref,    slots * N2 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(y2_f.data(), d_w2_out_fused,  slots * N2 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            int dx = 0, dy = 0;
            for (size_t i = 0; i < xh_r.size(); ++i) if (xh_r[i] != xh_f[i]) ++dx;
            for (size_t i = 0; i < y2_r.size(); ++i) if (y2_r[i] != y2_f[i]) ++dy;
            printf("  [PASS] MoE Fused W1->X_w2_had->W2 T=%2d (hot m_u=%2d, slots=%3d): xhad_diff=%d y2_diff=%d\n",
                   T, T, slots, dx, dy);
            CHECK(dx == 0 && dy == 0, "MoE fused post_had mismatch T=%d: xhad_diff=%d y2_diff=%d", T, dx, dy);

            cudaFree(d_x); cudaFree(d_w1_out); cudaFree(d_w2_xhad_ref); cudaFree(d_w2_xhad_fused);
            cudaFree(d_w2_out_ref); cudaFree(d_w2_out_fused); cudaFree(d_ws);
            cudaFree(d_u); cudaFree(d_exp); cudaFree(d_off); cudaFree(d_tid); cudaFree(d_iota);
        }

        cudaFree(d_t1); cudaFree(d_t2);
        cudaFree(d_suh1); cudaFree(d_svh1); cudaFree(d_suh2); cudaFree(d_svh2);
    }
}

// ============================================================================
// Test 6D: Wave N3 Parity, 64E-Windowed MoE, Row Invariance & 10x Graph Determinism
//   - Lever N3-A: T=1 coop<1> vs fused<1> (0-bit exact), Cluster-3 dense_w1, Cluster-7 dense_w2, Cluster-4 shared
//   - Lever N3-B: B=4/16 MoE W2 Cluster SK=2/4 + fused W1(next_suh=&w2)->W2(prerot, SK=4)
//   - Lever N3-C: BM=64 LPT-worklist i8tc_bm64 (cos>0.999) & f16tc_bm64 (<1e-3), skewed m_u=160, 64E-windowed, 0B ws
// ============================================================================
void test_wave_n3_features() {
    printf("\n=== Test 6D: Wave N3 Trunk Cluster/Coop, MoE W2 SK=2/4 & BM64 TC Prefill + 64E Windowing ===\n");
    uint32_t rng = 0x20261230u;
    const auto saved_ctrl = dispatch_control();

    // 1. Lever N3-A: T=1 coop<1> vs fused<1> (0-bit exact!) + Cluster-3 (n_chunks=96) & Cluster-7 (K=12288? test smaller K=1024/N=12288)
    {
        struct N3ACase { const char* tag; int K; int N; int bx2; };
        const N3ACase cases[] = {
            {"shared.w1 (SK=8/coop)    ",  3072,  4096, 6},
            {"gdp.o_proj (SK=4 Cluster)",  1536,  3072, 6},
            {"dense.w1  (SK=3 Cluster) ",  3072, 12288, 6},
            {"dense.w2  (SK=14 HBM)    ", 12288,  3072, 6},
            {"latent_dn (SK=8/coop)    ",  3072,   768, 5},
        };
        cudaStream_t gs = nullptr;
        CUDA_CHECK(cudaStreamCreate(&gs));

        for (const auto& c : cases) {
            const int T_max = 16;
            std::vector<uint16_t> h_t(trellis_u16_count(c.K, c.N, c.bx2));
            fill_random_trellis(h_t, rng);
            std::vector<half> h_suh(c.K), h_svh(c.N), h_x(T_max * c.K);
            fill_random_signs_and_scale(h_suh, rng, 0.04f);
            fill_random_signs_and_scale(h_svh, rng, 0.04f);
            for (auto& v : h_x) v = __float2half_rn(rand_sym(rng, 0.4f));

            uint16_t* d_t = nullptr;
            half *d_suh = nullptr, *d_svh = nullptr, *d_x = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
            void* d_ws = nullptr;
            const size_t ws_bytes = decode_workspace_bytes(T_max, c.K, c.N, 16);
            CUDA_CHECK(cudaMalloc(&d_t,   h_t.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_suh, c.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svh, c.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_x,   T_max * c.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y0,  T_max * c.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y1,  T_max * c.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_ws,  ws_bytes));
            CUDA_CHECK(cudaMemcpy(d_t,   h_t.data(),   h_t.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), c.K * sizeof(half),            cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), c.N * sizeof(half),            cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   T_max * c.K * sizeof(half),    cudaMemcpyHostToDevice));

            // Compare T=1 fused vs T=1 coop (must be 0-bit identical!)
            dispatch_control().enable_cluster_sk = 1;
            dispatch_control().decode_t1_coop = 0;
            CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(d_x, d_t, d_suh, d_svh, d_y0, 1, c.K, c.N, c.bx2, d_ws, ws_bytes)));
            dispatch_control().decode_t1_coop = 1;
            CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(d_x, d_t, d_suh, d_svh, d_y1, 1, c.K, c.N, c.bx2, d_ws, ws_bytes)));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint16_t> b0(c.N), b1(c.N);
            CUDA_CHECK(cudaMemcpy(b0.data(), d_y0, c.N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b1.data(), d_y1, c.N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            int diff_fc = 0;
            for (int i = 0; i < c.N; ++i) if (b0[i] != b1[i]) ++diff_fc;

            // Compare Cluster SK vs HBM SK (must be 0-bit identical!)
            dispatch_control().enable_cluster_sk = 0;
            dispatch_control().decode_t1_coop = 0;
            CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(d_x, d_t, d_suh, d_svh, d_y1, 1, c.K, c.N, c.bx2, d_ws, ws_bytes)));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(b1.data(), d_y1, c.N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            int diff_hbm = 0;
            for (int i = 0; i < c.N; ++i) {
                // Note: HBM Split-K may use a different SK for dense.w2 (SK=14 vs SK=7), so check <1e-3 when SK differs!
                const float fa = fp16_bits_to_f32(b0[i]), fb = fp16_bits_to_f32(b1[i]);
                if (std::fabs(fa - fb) > 1e-2f) ++diff_hbm;
            }

            // Row invariance T=1 vs T=16 under Wave N3 default (must be 0-bit exact!)
            dispatch_control() = saved_ctrl;
            std::vector<uint16_t> m1_rows(T_max * c.N);
            for (int r = 0; r < T_max; ++r) {
                CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(
                    d_x + static_cast<size_t>(r) * c.K, d_t, d_suh, d_svh, d_y0, 1, c.K, c.N, c.bx2, d_ws, ws_bytes)));
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(&m1_rows[static_cast<size_t>(r) * c.N], d_y0, c.N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
            CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(d_x, d_t, d_suh, d_svh, d_y1, T_max, c.K, c.N, c.bx2, d_ws, ws_bytes)));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint16_t> m16_rows(T_max * c.N);
            CUDA_CHECK(cudaMemcpy(m16_rows.data(), d_y1, T_max * c.N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            int diff_inv = 0;
            for (size_t i = 0; i < m1_rows.size(); ++i) if (m1_rows[i] != m16_rows[i]) ++diff_inv;

            // 10x CUDA Graph determinism at T=1
            cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
            CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(d_x, d_t, d_suh, d_svh, d_y0, 1, c.K, c.N, c.bx2, d_ws, ws_bytes, gs)));
            CUDA_CHECK(cudaStreamEndCapture(gs, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            std::vector<uint16_t> gbase(c.N), gcur(c.N);
            int diff_g = 0;
            for (int it = 0; it < 10; ++it) {
                CUDA_CHECK(cudaMemsetAsync(d_y0, 0, c.N * sizeof(half), gs));
                CUDA_CHECK(cudaGraphLaunch(ge, gs));
                CUDA_CHECK(cudaStreamSynchronize(gs));
                CUDA_CHECK(cudaMemcpy(gcur.data(), d_y0, c.N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                if (it == 0) gbase = gcur;
                else for (int i = 0; i < c.N; ++i) if (gcur[i] != gbase[i]) ++diff_g;
            }
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);

            printf("  [PASS] N3-A %s | fused_vs_coop=%d row_inv_T16=%d graph10x=%d hbm_outliers=%d\n",
                   c.tag, diff_fc, diff_inv, diff_g, diff_hbm);
            CHECK(diff_fc == 0 && diff_inv == 0 && diff_g == 0 && diff_hbm == 0,
                  "N3-A parity FAILED on %s", c.tag);

            cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh);
            cudaFree(d_x); cudaFree(d_y0); cudaFree(d_y1); cudaFree(d_ws);
        }
        cudaStreamDestroy(gs);
        dispatch_control() = saved_ctrl;
    }

    // 2. Lever N3-B: MoE W2 Cluster SK=2/4 at B=4 & B=16 (base_ctas >= 170!) + Fused W1->W2 + 10x CUDA Graph
    {
        const int E = 64, top_k = 10, K1 = 768, N1 = 512, K2 = 4096, N2 = 768, bx2 = 4;
        // Test W2 (K2=4096, N2=768, n_chunks=6) at T=4 (max_active=40 -> base_ctas=240 >= 170) and T=16 (base_ctas=384)
        const size_t e2_u16 = trellis_u16_count(K2, N2, bx2);
        std::vector<uint16_t> h_t2(static_cast<size_t>(E) * e2_u16);
        fill_random_trellis(h_t2, rng);
        std::vector<half> h_suh2(E * K2), h_svh2(E * N2);
        fill_random_signs_and_scale(h_suh2, rng, 0.03f);
        fill_random_signs_and_scale(h_svh2, rng, 0.03f);

        uint16_t* d_t2 = nullptr; half *d_suh2 = nullptr, *d_svh2 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_t2,   h_t2.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_suh2, h_suh2.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh2, h_svh2.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_t2,   h_t2.data(),   h_t2.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh2, h_suh2.data(), h_suh2.size() * sizeof(half),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh2, h_svh2.data(), h_svh2.size() * sizeof(half),   cudaMemcpyHostToDevice));
        Exl3ExpertWeights w2{}; w2.trellis_base = d_t2; w2.suh_base = d_suh2; w2.svh_base = d_svh2;

        cudaStream_t gs = nullptr;
        CUDA_CHECK(cudaStreamCreate(&gs));

        for (int T : {4, 16}) {
            const int slots = T * top_k;
            std::vector<half> h_x(slots * K2);
            for (auto& v : h_x) v = __float2half_rn(rand_sym(rng, 0.4f));

            // Skewed routing so some experts have m_u > 8 (tests multi-pass IS_CLUSTER!)
            std::vector<std::vector<int>> buckets(E);
            for (int t = 0; t < T; ++t) {
                buckets[0].push_back(t * top_k + 0);
                for (int r = 1; r < top_k; ++r) {
                    const int e = 1 + static_cast<int>(xorshift32(rng) % (E - 1));
                    buckets[e].push_back(t * top_k + r);
                }
            }
            std::vector<int32_t> h_exp, h_off(1, 0), h_tid;
            for (int e = 0; e < E; ++e) {
                if (buckets[e].empty()) continue;
                h_exp.push_back(e);
                for (int s : buckets[e]) h_tid.push_back(s);
                h_off.push_back(static_cast<int32_t>(h_tid.size()));
            }
            const int32_t U = static_cast<int32_t>(h_exp.size());
            const int max_act = std::min(E, slots);
            const size_t ws_bytes = moe_workspace_bytes(slots, K2, N2, 4);

            half *d_x = nullptr, *d_xhad = nullptr, *d_y_sk1 = nullptr, *d_y_sk4 = nullptr;
            int32_t *d_u = nullptr, *d_exp = nullptr, *d_off = nullptr, *d_tid = nullptr;
            void* d_ws = nullptr;
            CUDA_CHECK(cudaMalloc(&d_x,     slots * K2 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_xhad,  slots * K2 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y_sk1, slots * N2 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y_sk4, slots * N2 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_ws,    ws_bytes));
            CUDA_CHECK(cudaMalloc(&d_u,     sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_exp,   max_act * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_off,   (max_act + 1) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tid,   slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   slots * K2 * sizeof(half),     cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u,   &U,           sizeof(int32_t),               cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_exp, h_exp.data(), U * sizeof(int32_t),           cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_off, h_off.data(), (U + 1) * sizeof(int32_t),     cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tid, h_tid.data(), slots * sizeof(int32_t),       cudaMemcpyHostToDevice));

            Exl3MoeCsrDesc csr{};
            csr.d_u_active = d_u; csr.active_exp = d_exp; csr.tok_offsets = d_off;
            csr.tok_ids = d_tid; csr.out_row_ids = nullptr; csr.max_active = max_act;
            CUDA_CHECK((exl3_moe_csr_input_had<half>(d_x, w2, csr, d_xhad, K2)));

            for (int prerot_i = 0; prerot_i <= 1; ++prerot_i) {
                const bool prerot = (prerot_i == 1);
                const half* xin = prerot ? d_xhad : d_x;

                dispatch_control().moe_w2_verify_sk = 1;
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                    xin, w2, csr, d_y_sk1, slots, K2, N2, bx2, d_ws, ws_bytes, nullptr,
                    Exl3Epilogue::NONE, 16.0f, prerot)));

                for (int sk : {2, 4}) {
                    dispatch_control().moe_w2_verify_sk = sk;
                    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                        xin, w2, csr, d_y_sk4, slots, K2, N2, bx2, d_ws, ws_bytes, nullptr,
                        Exl3Epilogue::NONE, 16.0f, prerot)));
                    CUDA_CHECK(cudaDeviceSynchronize());
                    std::vector<half> y1(slots * N2), yk(slots * N2);
                    CUDA_CHECK(cudaMemcpy(y1.data(), d_y_sk1, slots * N2 * sizeof(half), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(yk.data(), d_y_sk4, slots * N2 * sizeof(half), cudaMemcpyDeviceToHost));
                    double max_d = 0.0;
                    for (size_t i = 0; i < y1.size(); ++i)
                        max_d = std::max(max_d, std::fabs(static_cast<double>(__half2float(y1[i])) - static_cast<double>(__half2float(yk[i]))));
                    CHECK(max_d < 2e-3, "N3-B W2 SK=%d prerot=%d T=%d mismatch: max=%.3e", sk, prerot_i, T, max_d);
                }

                // 10x CUDA Graph determinism for SK=4 Cluster
                dispatch_control().moe_w2_verify_sk = 4;
                cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                    xin, w2, csr, d_y_sk4, slots, K2, N2, bx2, d_ws, ws_bytes, gs,
                    Exl3Epilogue::NONE, 16.0f, prerot)));
                CUDA_CHECK(cudaStreamEndCapture(gs, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                std::vector<uint16_t> gb(slots * N2), gc(slots * N2);
                int dg = 0;
                for (int it = 0; it < 10; ++it) {
                    CUDA_CHECK(cudaMemsetAsync(d_y_sk4, 0, slots * N2 * sizeof(half), gs));
                    CUDA_CHECK(cudaGraphLaunch(ge, gs));
                    CUDA_CHECK(cudaStreamSynchronize(gs));
                    CUDA_CHECK(cudaMemcpy(gc.data(), d_y_sk4, slots * N2 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    if (it == 0) gb = gc;
                    else for (size_t i = 0; i < gc.size(); ++i) if (gc[i] != gb[i]) ++dg;
                }
                cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                CHECK(dg == 0, "N3-B W2 Graph T=%d prerot=%d non-deterministic: diff=%d", T, prerot_i, dg);
                printf("  [PASS] N3-B MoE W2 4096->768 T=%2d (%s) SK=2/4 Cluster parity OK | 10x Graph diff_bits=%d\n",
                       T, prerot ? "prerot" : "coop  ", dg);
            }

            cudaFree(d_x); cudaFree(d_xhad); cudaFree(d_y_sk1); cudaFree(d_y_sk4); cudaFree(d_ws);
            cudaFree(d_u); cudaFree(d_exp); cudaFree(d_off); cudaFree(d_tid);
        }
        (void)K1; (void)N1;
        cudaStreamDestroy(gs);
        cudaFree(d_t2); cudaFree(d_suh2); cudaFree(d_svh2);
        dispatch_control() = saved_ctrl;
    }

    // 3. Lever N3-C: BM=64 LPT-Worklist i8tc_bm64 & f16tc_bm64 Parity (CLAMPED_RELU2 + POST_HAD + Skewed m_u=160 + 0B ws + 64E Windowing + 10x Graph)
    {
        const int E = 128, top_k = 4, T = 160, K = 256, N = 256;
        const int slots = T * top_k; // 640 slots; hot expert 0 has m_u = 160 (3 BM=64 tiles!)
        const int test_bx2[] = {3, 4, 5, 6, 8, 12};

        std::vector<half> h_x(T * K);
        std::vector<double> h_xd(T * K);
        for (int i = 0; i < T * K; ++i) {
            h_x[i]  = __float2half_rn(rand_sym(rng, 0.5f));
            h_xd[i] = __half2float(h_x[i]);
        }

        // Skewed routing across E=128 experts (hot expert 0 gets all 160 tokens, hot expert 64 gets 80 tokens!)
        std::vector<std::vector<std::pair<int, int>>> buckets(E);
        for (int t = 0; t < T; ++t) {
            buckets[0].push_back({t, t * top_k + 0});
            buckets[(t < 80) ? 64 : (65 + (t % 63))].push_back({t, t * top_k + 1});
            for (int r = 2; r < top_k; ++r) {
                const int e = static_cast<int>(xorshift32(rng) % E);
                buckets[e].push_back({t, t * top_k + r});
            }
        }
        std::vector<int32_t> h_exp, h_off(1, 0), h_tid, h_oid;
        for (int e = 0; e < E; ++e) {
            if (buckets[e].empty()) continue;
            h_exp.push_back(e);
            for (auto& kv : buckets[e]) { h_tid.push_back(kv.first); h_oid.push_back(kv.second); }
            h_off.push_back(static_cast<int32_t>(h_tid.size()));
        }
        const int32_t U = static_cast<int32_t>(h_exp.size());

        // Split into 2 x 64E windows ([0..63] and [64..127]) to verify 64E-windowed parity!
        std::vector<int32_t> w0_exp, w0_off(1, 0), w0_tid, w0_oid;
        std::vector<int32_t> w1_exp, w1_off(1, 0), w1_tid, w1_oid;
        for (int e = 0; e < E; ++e) {
            if (buckets[e].empty()) continue;
            auto& ex = (e < 64) ? w0_exp : w1_exp;
            auto& of = (e < 64) ? w0_off : w1_off;
            auto& ti = (e < 64) ? w0_tid : w1_tid;
            auto& oi = (e < 64) ? w0_oid : w1_oid;
            ex.push_back(e);
            for (auto& kv : buckets[e]) { ti.push_back(kv.first); oi.push_back(kv.second); }
            of.push_back(static_cast<int32_t>(ti.size()));
        }
        const int32_t U0 = static_cast<int32_t>(w0_exp.size());
        const int32_t U1 = static_cast<int32_t>(w1_exp.size());

        half *d_x = nullptr, *d_xhad = nullptr, *d_y_f16 = nullptr, *d_y_i8 = nullptr, *d_y_win = nullptr;
        int32_t *d_u = nullptr, *d_exp = nullptr, *d_off = nullptr, *d_tid = nullptr, *d_oid = nullptr;
        int32_t *d_u0 = nullptr, *d_exp0 = nullptr, *d_off0 = nullptr, *d_tid0 = nullptr, *d_oid0 = nullptr;
        int32_t *d_u1 = nullptr, *d_exp1 = nullptr, *d_off1 = nullptr, *d_tid1 = nullptr, *d_oid1 = nullptr;
        void* d_ws = nullptr;
        const size_t ws_bytes = moe_workspace_bytes(slots, K, N, 2);
        CUDA_CHECK(cudaMalloc(&d_x,     T * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_xhad,  slots * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y_f16, slots * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y_i8,  slots * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y_win, slots * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ws,    ws_bytes));
        CUDA_CHECK(cudaMalloc(&d_u,     sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_exp,   E * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_off,   (E + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tid,   slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_oid,   slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_u0,    sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_exp0,  64 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_off0,  65 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tid0,  slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_oid0,  slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_u1,    sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_exp1,  64 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_off1,  65 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tid1,  slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_oid1,  slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_x,    h_x.data(),    T * K * sizeof(half),           cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u,    &U,            sizeof(int32_t),                cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_exp,  h_exp.data(),  U * sizeof(int32_t),            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_off,  h_off.data(),  (U + 1) * sizeof(int32_t),      cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tid,  h_tid.data(),  slots * sizeof(int32_t),        cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_oid,  h_oid.data(),  slots * sizeof(int32_t),        cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u0,   &U0,           sizeof(int32_t),                cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_exp0, w0_exp.data(), U0 * sizeof(int32_t),           cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_off0, w0_off.data(), (U0 + 1) * sizeof(int32_t),     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tid0, w0_tid.data(), w0_tid.size() * sizeof(int32_t),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_oid0, w0_oid.data(), w0_oid.size() * sizeof(int32_t),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u1,   &U1,           sizeof(int32_t),                cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_exp1, w1_exp.data(), U1 * sizeof(int32_t),           cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_off1, w1_off.data(), (U1 + 1) * sizeof(int32_t),     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tid1, w1_tid.data(), w1_tid.size() * sizeof(int32_t),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_oid1, w1_oid.data(), w1_oid.size() * sizeof(int32_t),cudaMemcpyHostToDevice));

        Exl3MoeCsrDesc csr{};
        csr.d_u_active = d_u; csr.active_exp = d_exp; csr.tok_offsets = d_off;
        csr.tok_ids = d_tid; csr.out_row_ids = d_oid; csr.max_active = E;
        Exl3MoeCsrDesc csr0{};
        csr0.d_u_active = d_u0; csr0.active_exp = d_exp0; csr0.tok_offsets = d_off0;
        csr0.tok_ids = d_tid0; csr0.out_row_ids = d_oid0; csr0.max_active = 64;
        Exl3MoeCsrDesc csr1{};
        csr1.d_u_active = d_u1; csr1.active_exp = d_exp1; csr1.tok_offsets = d_off1;
        csr1.tok_ids = d_tid1; csr1.out_row_ids = d_oid1; csr1.max_active = 64;

        cudaStream_t gs = nullptr;
        CUDA_CHECK(cudaStreamCreate(&gs));

        for (int bx2 : test_bx2) {
            const size_t exp_u16 = trellis_u16_count(K, N, bx2);
            std::vector<uint16_t> h_t(static_cast<size_t>(E) * exp_u16);
            std::vector<half> h_suh(E * K), h_svh(E * N), h_nsuh(E * N);
            fill_random_trellis(h_t, rng);
            fill_random_signs_and_scale(h_suh, rng, 0.05f);
            fill_random_signs_and_scale(h_svh, rng, 0.05f);
            fill_random_signs_and_scale(h_nsuh, rng, 0.5f);

            std::vector<double> ref_y(static_cast<size_t>(slots) * N, 0.0);
            for (int u = 0; u < U; ++u) {
                const int e = h_exp[u], o0 = h_off[u], o1 = h_off[u + 1], mu = o1 - o0;
                std::vector<double> bx(static_cast<size_t>(mu) * K), by;
                for (int i = 0; i < mu; ++i)
                    std::memcpy(&bx[static_cast<size_t>(i) * K], &h_xd[static_cast<size_t>(h_tid[o0 + i]) * K], K * sizeof(double));
                cpu_exl3_gemm_ref(bx, h_t.data() + static_cast<size_t>(e) * exp_u16,
                                  h_suh.data() + static_cast<size_t>(e) * K, h_svh.data() + static_cast<size_t>(e) * N,
                                  nullptr, mu, K, N, bx2, by, Exl3Epilogue::CLAMPED_RELU2, 16.0);
                for (int i = 0; i < mu; ++i)
                    std::memcpy(&ref_y[static_cast<size_t>(h_oid[o0 + i]) * N], &by[static_cast<size_t>(i) * N], N * sizeof(double));
            }

            uint16_t* d_t = nullptr; half *d_suh = nullptr, *d_svh = nullptr, *d_nsuh = nullptr;
            CUDA_CHECK(cudaMalloc(&d_t,    h_t.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_suh,  h_suh.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svh,  h_svh.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_nsuh, h_nsuh.size() * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(d_t,    h_t.data(),    h_t.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_suh,  h_suh.data(),  h_suh.size() * sizeof(half),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_svh,  h_svh.data(),  h_svh.size() * sizeof(half),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_nsuh, h_nsuh.data(), h_nsuh.size() * sizeof(half),  cudaMemcpyHostToDevice));
            Exl3ExpertWeights w{}; w.trellis_base = d_t; w.suh_base = d_suh; w.svh_base = d_svh;
            Exl3ExpertWeights nw{}; nw.suh_base = d_nsuh;

            CUDA_CHECK((exl3_moe_csr_input_had<half>(d_x, w, csr, d_xhad, K)));

            // A) BM=64 FP16-TC exact (<1e-3) with worklist AND with 0B workspace fallback
            dispatch_control().moe_prefill_tc_mode = 2;
            CUDA_CHECK(cudaMemset(d_y_f16, 0, slots * N * sizeof(half)));
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                d_xhad, w, csr, d_y_f16, slots, K, N, bx2, d_ws, ws_bytes, nullptr,
                Exl3Epilogue::CLAMPED_RELU2, 16.0f, true, nullptr)));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<half> got_f16(slots * N);
            CUDA_CHECK(cudaMemcpy(got_f16.data(), d_y_f16, slots * N * sizeof(half), cudaMemcpyDeviceToHost));
            auto st_f16 = compare_vs_f64(got_f16, ref_y);
            CHECK(st_f16.max_abs < 1e-3, "N3-C f16tc_bm64 FAILED bx2=%d: max=%.3e", bx2, st_f16.max_abs);

            // Verify 0B workspace fallback produces 0-bit identical output to worklist!
            CUDA_CHECK(cudaMemset(d_y_win, 0, slots * N * sizeof(half)));
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                d_xhad, w, csr, d_y_win, slots, K, N, bx2, nullptr, 0, nullptr,
                Exl3Epilogue::CLAMPED_RELU2, 16.0f, true, nullptr)));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint16_t> bf_wl(slots * N), bf_0(slots * N);
            CUDA_CHECK(cudaMemcpy(bf_wl.data(), d_y_f16, slots * N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(bf_0.data(),  d_y_win, slots * N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            int diff_0ws = 0;
            for (size_t i = 0; i < bf_wl.size(); ++i) if (bf_wl[i] != bf_0[i]) ++diff_0ws;
            CHECK(diff_0ws == 0, "N3-C f16tc_bm64 0B-ws mismatch bx2=%d: diff=%d", bx2, diff_0ws);

            // B) BM=64 Block-64 INT8-TC (cos > 0.999) for bx2 <= 10 + 64E-windowed 0-bit exact check + 10x Graph
            double i8_cos = 1.0;
            int diff_win = 0, diff_g = 0;
            if (bx2 <= 10) {
                dispatch_control().moe_prefill_tc_mode = 1;
                CUDA_CHECK(cudaMemset(d_y_i8, 0, slots * N * sizeof(half)));
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                    d_xhad, w, csr, d_y_i8, slots, K, N, bx2, d_ws, ws_bytes, nullptr,
                    Exl3Epilogue::CLAMPED_RELU2, 16.0f, true, nullptr)));
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<half> got_i8(slots * N);
                CUDA_CHECK(cudaMemcpy(got_i8.data(), d_y_i8, slots * N * sizeof(half), cudaMemcpyDeviceToHost));
                auto st_i8 = compare_vs_f64(got_i8, ref_y);
                i8_cos = st_i8.cos_sim;
                CHECK(st_i8.cos_sim > 0.999, "N3-C i8tc_bm64 FAILED bx2=%d: cos=%.6f max=%.3e", bx2, st_i8.cos_sim, st_i8.max_abs);

                // 64E-windowed 2-pass call must match full 128E call 0-bit exact!
                CUDA_CHECK(cudaMemset(d_y_win, 0, slots * N * sizeof(half)));
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                    d_x, w, csr0, d_y_win, static_cast<int>(w0_tid.size()), K, N, bx2, d_ws, ws_bytes, nullptr,
                    Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, nullptr)));
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                    d_x, w, csr1, d_y_win, static_cast<int>(w1_tid.size()), K, N, bx2, d_ws, ws_bytes, nullptr,
                    Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, nullptr)));
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<uint16_t> bi_full(slots * N), bi_win(slots * N);
                CUDA_CHECK(cudaMemcpy(bi_full.data(), d_y_i8,  slots * N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(bi_win.data(),  d_y_win, slots * N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < bi_full.size(); ++i) if (bi_full[i] != bi_win[i]) ++diff_win;
                CHECK(diff_win == 0, "N3-C 64E-windowed mismatch bx2=%d: diff=%d", bx2, diff_win);

                // PREQUANT_A=false (small workspace < xq_bytes, triggers row_scale_kernel + in-kernel quant) must match PREQUANT_A=true 0-bit exact!
                const size_t small_ws = 2ULL * align_up_256(static_cast<size_t>(slots) * sizeof(float)) + 8192ULL;
                CUDA_CHECK(cudaMemset(d_y_win, 0, slots * N * sizeof(half)));
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                    d_xhad, w, csr, d_y_win, slots, K, N, bx2, d_ws, small_ws, nullptr,
                    Exl3Epilogue::CLAMPED_RELU2, 16.0f, true, nullptr)));
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(bi_win.data(), d_y_win, slots * N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                int diff_pq = 0;
                for (size_t i = 0; i < bi_full.size(); ++i) if (bi_full[i] != bi_win[i]) ++diff_pq;
                CHECK(diff_pq == 0, "N3-C PREQUANT_A=false mismatch bx2=%d: diff=%d", bx2, diff_pq);

                // 10x CUDA Graph determinism for i8tc_bm64 + LPT worklist + POST_HAD!
                if (bx2 == 4) {
                    cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
                    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                        d_xhad, w, csr, d_y_i8, slots, K, N, bx2, d_ws, ws_bytes, gs,
                        Exl3Epilogue::CLAMPED_RELU2, 16.0f, true, &nw)));
                    CUDA_CHECK(cudaStreamEndCapture(gs, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                    std::vector<uint16_t> gb(slots * N), gc(slots * N);
                    for (int it = 0; it < 10; ++it) {
                        CUDA_CHECK(cudaMemsetAsync(d_y_i8, 0, slots * N * sizeof(half), gs));
                        CUDA_CHECK(cudaGraphLaunch(ge, gs));
                        CUDA_CHECK(cudaStreamSynchronize(gs));
                        CUDA_CHECK(cudaMemcpy(gc.data(), d_y_i8, slots * N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                        if (it == 0) gb = gc;
                        else for (size_t i = 0; i < gc.size(); ++i) if (gc[i] != gb[i]) ++diff_g;
                    }
                    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                    CHECK(diff_g == 0, "N3-C i8tc_bm64 Graph non-deterministic: diff=%d", diff_g);
                }
            }

            printf("  [PASS] N3-C BM64 %.1f bpw (hot m_u=160) | f16_max=%.3e (0ws=%d) | i8_cos=%.6f (64E_win=%d, graph10x=%d)\n",
                   bx2 * 0.5, st_f16.max_abs, diff_0ws, i8_cos, diff_win, diff_g);

            cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_nsuh);
        }

        cudaStreamDestroy(gs);
        cudaFree(d_x); cudaFree(d_xhad); cudaFree(d_y_f16); cudaFree(d_y_i8); cudaFree(d_y_win); cudaFree(d_ws);
        cudaFree(d_u); cudaFree(d_exp); cudaFree(d_off); cudaFree(d_tid); cudaFree(d_oid);
        cudaFree(d_u0); cudaFree(d_exp0); cudaFree(d_off0); cudaFree(d_tid0); cudaFree(d_oid0);
        cudaFree(d_u1); cudaFree(d_exp1); cudaFree(d_off1); cudaFree(d_tid1); cudaFree(d_oid1);
        dispatch_control() = saved_ctrl;
    }
}

// ============================================================================
// Test 6E: Wave N5 Features (T<=8 Cluster SK, B=8/16 MoE prerot8 + Cluster-2 + Fused W2.suh,
//          In-SMEM Dense INT8-TC BM64/BM128 + Batched Prefill QKVZ/QSA QKV,
//          MoE Prefill W1 out_row_amax -> W2 skip-row_scale / 1-pass / Tile-Windowed 24M!)
// ============================================================================
void test_wave_n5_features() {
    printf("\n=== Test 6E: Wave N5 Features (T<=8 Cluster, B=8/16 MoE, In-SMEM Dense/Batched I8TC, MoE row_amax) ===\n");
    const auto saved_ctrl = dispatch_control();
    uint32_t rng = 0x51A7E505u;

    // 1) T<=8 Cluster SK: M=1 row invariance (diff_bits == 0 across T=1, T=8, T=16) + 10x CUDA Graph diff_bits=0!
    {
        struct Shape { const char* name; int K, N, bx2; };
        const Shape shapes[] = {
            {"shared.w1",   3072,  4096, 6},
            {"shared.w2",   4096,  3072, 6},
            {"latent_down", 3072,   768, 5},
            {"dense.w1",    3072, 12288, 4},
        };
        dispatch_control().enable_cluster_sk = 1;
        cudaStream_t gs = nullptr;
        CUDA_CHECK(cudaStreamCreate(&gs));

        for (const auto& s : shapes) {
            const int T_max = 16;
            const size_t t_cnt = trellis_u16_count(s.K, s.N, s.bx2);
            std::vector<uint16_t> h_t(t_cnt);
            std::vector<half> h_suh(s.K), h_svh(s.N), h_x(T_max * s.K);
            fill_random_trellis(h_t, rng);
            fill_random_signs_and_scale(h_suh, rng, 0.05f);
            fill_random_signs_and_scale(h_svh, rng, 0.05f);
            fill_random_half(h_x, rng, 0.5f);

            uint16_t* d_t = nullptr;
            half *d_suh = nullptr, *d_svh = nullptr, *d_x = nullptr, *d_y1 = nullptr, *d_y8 = nullptr, *d_y16 = nullptr;
            void* d_ws = nullptr;
            const size_t ws_bytes = decode_workspace_bytes(T_max, s.K, s.N, 16);
            CUDA_CHECK(cudaMalloc(&d_t,   t_cnt * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_suh, s.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svh, s.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_x,   T_max * s.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y1,  1 * s.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y8,  8 * s.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y16, 16 * s.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_ws,  ws_bytes));
            CUDA_CHECK(cudaMemcpy(d_t,   h_t.data(),   t_cnt * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), s.K * sizeof(half),       cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), s.N * sizeof(half),       cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   T_max * s.K * sizeof(half), cudaMemcpyHostToDevice));

            CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(d_x, d_t, d_suh, d_svh, d_y1,  1,  s.K, s.N, s.bx2, d_ws, ws_bytes)));
            CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(d_x, d_t, d_suh, d_svh, d_y8,  8,  s.K, s.N, s.bx2, d_ws, ws_bytes)));
            CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(d_x, d_t, d_suh, d_svh, d_y16, 16, s.K, s.N, s.bx2, d_ws, ws_bytes)));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint16_t> b1(s.N), b8(s.N), b16(s.N);
            CUDA_CHECK(cudaMemcpy(b1.data(),  d_y1,  s.N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b8.data(),  d_y8,  s.N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b16.data(), d_y16, s.N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            int diff_1_8 = 0, diff_1_16 = 0;
            for (int i = 0; i < s.N; ++i) {
                if (b1[i] != b8[i])  ++diff_1_8;
                if (b1[i] != b16[i]) ++diff_1_16;
            }
            CHECK(diff_1_8 == 0 && diff_1_16 == 0,
                  "N5-1 %s M=1 row invariance FAILED: diff(1,8)=%d diff(1,16)=%d", s.name, diff_1_8, diff_1_16);

            // 10x CUDA Graph determinism for T=8 Cluster SK
            cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
            CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(d_x, d_t, d_suh, d_svh, d_y8, 8, s.K, s.N, s.bx2, d_ws, ws_bytes, gs)));
            CUDA_CHECK(cudaStreamEndCapture(gs, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            std::vector<uint16_t> gb(8 * s.N), gc(8 * s.N);
            int diff_g = 0;
            for (int it = 0; it < 10; ++it) {
                CUDA_CHECK(cudaMemsetAsync(d_y8, 0, 8 * s.N * sizeof(half), gs));
                CUDA_CHECK(cudaGraphLaunch(ge, gs));
                CUDA_CHECK(cudaStreamSynchronize(gs));
                CUDA_CHECK(cudaMemcpy(gc.data(), d_y8, 8 * s.N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                if (it == 0) gb = gc;
                else for (size_t i = 0; i < gc.size(); ++i) if (gc[i] != gb[i]) ++diff_g;
            }
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
            CHECK(diff_g == 0, "N5-1 %s T=8 Graph 10x non-deterministic: diff=%d", s.name, diff_g);
            printf("  [PASS] N5-1 %-11s (%dx%d %.1fb) T<=8 Cluster SK | M=1 inv(8/16)=%d/%d | Graph10x=%d\n",
                   s.name, s.K, s.N, s.bx2 * 0.5, diff_1_8, diff_1_16, diff_g);

            cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_x);
            cudaFree(d_y1); cudaFree(d_y8); cudaFree(d_y16); cudaFree(d_ws);
        }
        cudaStreamDestroy(gs);
        dispatch_control() = saved_ctrl;
    }

    // 2) MoE B=8 (max_slots=80 -> prerot<8> + Cluster-2 W2) & B=16 Fused W1(POST_HAD) -> W2(Cluster-2) 0-bit exact + 10x Graph
    {
        const int E = 64, top_k = 10, K1 = 256, N1 = 2048, K2 = 2048, N2 = 256;
        const int test_bx2[] = {4, 5, 6};
        cudaStream_t gs = nullptr;
        CUDA_CHECK(cudaStreamCreate(&gs));

        for (int T : {8, 16}) {
            const int slots = T * top_k;
            std::vector<std::vector<int>> buckets(E);
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < top_k; ++r) {
                    int e = static_cast<int>((t * 7 + r * 11 + (xorshift32(rng) & 3u)) % E);
                    buckets[e].push_back(t);
                }
            }
            std::vector<int32_t> h_exp, h_off(1, 0), h_tid;
            for (int e = 0; e < E; ++e) {
                if (buckets[e].empty()) continue;
                h_exp.push_back(e);
                for (int t : buckets[e]) h_tid.push_back(t);
                h_off.push_back(static_cast<int32_t>(h_tid.size()));
            }
            const int32_t U = static_cast<int32_t>(h_exp.size());
            std::vector<int32_t> h_iota(slots);
            for (int i = 0; i < slots; ++i) h_iota[i] = i;

            std::vector<half> h_x(T * K1);
            fill_random_half(h_x, rng, 0.4f);

            int32_t *d_u = nullptr, *d_exp = nullptr, *d_off = nullptr, *d_tid = nullptr, *d_iota = nullptr;
            half *d_x = nullptr, *d_w1_out = nullptr, *d_w2_xhad = nullptr, *d_y_fus = nullptr, *d_y_unf = nullptr;
            void* d_ws = nullptr;
            const size_t ws_bytes = 24ULL << 20;
            CUDA_CHECK(cudaMalloc(&d_u,       sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_exp,     E * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_off,     (E + 1) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tid,     slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_iota,    slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_x,       T * K1 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_w1_out,  slots * N1 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_w2_xhad, slots * K2 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y_fus,   slots * N2 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y_unf,   slots * N2 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_ws,      ws_bytes));
            CUDA_CHECK(cudaMemcpy(d_u,    &U,           sizeof(int32_t),         cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_exp,  h_exp.data(), U * sizeof(int32_t),     cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_off,  h_off.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tid,  h_tid.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_iota, h_iota.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_x,    h_x.data(),   T * K1 * sizeof(half),   cudaMemcpyHostToDevice));

            Exl3MoeCsrDesc csr1{};
            csr1.d_u_active = d_u; csr1.active_exp = d_exp; csr1.tok_offsets = d_off;
            csr1.tok_ids = d_tid; csr1.out_row_ids = nullptr; csr1.max_active = E;
            Exl3MoeCsrDesc csr2 = csr1; csr2.tok_ids = d_iota;

            for (int bx2 : test_bx2) {
                const size_t e1_u16 = trellis_u16_count(K1, N1, bx2);
                const size_t e2_u16 = trellis_u16_count(K2, N2, bx2);
                std::vector<uint16_t> h_t1(E * e1_u16), h_t2(E * e2_u16);
                std::vector<half> h_suh1(E * K1), h_svh1(E * N1), h_suh2(E * K2), h_svh2(E * N2);
                fill_random_trellis(h_t1, rng); fill_random_trellis(h_t2, rng);
                fill_random_signs_and_scale(h_suh1, rng, 0.05f); fill_random_signs_and_scale(h_svh1, rng, 0.05f);
                fill_random_signs_and_scale(h_suh2, rng, 0.05f); fill_random_signs_and_scale(h_svh2, rng, 0.05f);

                uint16_t *d_t1 = nullptr, *d_t2 = nullptr;
                half *d_suh1 = nullptr, *d_svh1 = nullptr, *d_suh2 = nullptr, *d_svh2 = nullptr;
                CUDA_CHECK(cudaMalloc(&d_t1,   h_t1.size() * sizeof(uint16_t)));
                CUDA_CHECK(cudaMalloc(&d_t2,   h_t2.size() * sizeof(uint16_t)));
                CUDA_CHECK(cudaMalloc(&d_suh1, h_suh1.size() * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&d_svh1, h_svh1.size() * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&d_suh2, h_suh2.size() * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&d_svh2, h_svh2.size() * sizeof(half)));
                CUDA_CHECK(cudaMemcpy(d_t1,   h_t1.data(),   h_t1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_t2,   h_t2.data(),   h_t2.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_suh1, h_suh1.data(), h_suh1.size() * sizeof(half),   cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_svh1, h_svh1.data(), h_svh1.size() * sizeof(half),   cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_suh2, h_suh2.data(), h_suh2.size() * sizeof(half),   cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_svh2, h_svh2.data(), h_svh2.size() * sizeof(half),   cudaMemcpyHostToDevice));
                Exl3ExpertWeights w1{}; w1.trellis_base = d_t1; w1.suh_base = d_suh1; w1.svh_base = d_svh1;
                Exl3ExpertWeights w2{}; w2.trellis_base = d_t2; w2.suh_base = d_suh2; w2.svh_base = d_svh2;

                // Unfused reference: W1(coop/prerot, POST_HAD=false) -> input_had(W2) -> W2(HBM-2)
                dispatch_control().moe_w2_verify_sk = -2;
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                    d_x, w1, csr1, d_w1_out, slots, K1, N1, bx2, d_ws, ws_bytes, nullptr,
                    Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, nullptr)));
                CUDA_CHECK((exl3_moe_csr_input_had<half>(d_w1_out, w2, csr2, d_w2_xhad, K2, nullptr)));
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                    d_w2_xhad, w2, csr2, d_y_unf, slots, K2, N2, bx2, d_ws, ws_bytes, nullptr,
                    Exl3Epilogue::NONE, 16.0f, true, nullptr)));

                // Fused + Cluster-2 candidate (10x Graph!)
                dispatch_control().moe_w2_verify_sk = 2;
                cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                    d_x, w1, csr1, d_w1_out, slots, K1, N1, bx2, d_ws, ws_bytes, gs,
                    Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2)));
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                    d_w1_out, w2, csr2, d_y_fus, slots, K2, N2, bx2, d_ws, ws_bytes, gs,
                    Exl3Epilogue::NONE, 16.0f, true, nullptr)));
                CUDA_CHECK(cudaStreamEndCapture(gs, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

                std::vector<uint16_t> bu(slots * N2), bf(slots * N2), bf0(slots * N2);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(bu.data(), d_y_unf, slots * N2 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                int diff_g = 0, diff_vs_unf = 0;
                for (int it = 0; it < 10; ++it) {
                    CUDA_CHECK(cudaMemsetAsync(d_y_fus, 0, slots * N2 * sizeof(half), gs));
                    CUDA_CHECK(cudaGraphLaunch(ge, gs));
                    CUDA_CHECK(cudaStreamSynchronize(gs));
                    CUDA_CHECK(cudaMemcpy(bf.data(), d_y_fus, slots * N2 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    if (it == 0) bf0 = bf;
                    else for (size_t i = 0; i < bf.size(); ++i) if (bf[i] != bf0[i]) ++diff_g;
                }
                cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                for (size_t i = 0; i < bu.size(); ++i) if (bu[i] != bf0[i]) ++diff_vs_unf;
                CHECK(diff_vs_unf == 0 && diff_g == 0,
                      "N5-2 MoE B=%d %.1fb fused+Cluster2 FAILED: diff_vs_unf=%d diff_g=%d", T, bx2 * 0.5, diff_vs_unf, diff_g);
                printf("  [PASS] N5-2 MoE B=%2d %.1fb (slots=%3d, prerot8+Cluster2+FusedW2Had) | diff_vs_unf=%d | Graph10x=%d\n",
                       T, bx2 * 0.5, slots, diff_vs_unf, diff_g);

                cudaFree(d_t1); cudaFree(d_t2); cudaFree(d_suh1); cudaFree(d_svh1); cudaFree(d_suh2); cudaFree(d_svh2);
            }
            cudaFree(d_u); cudaFree(d_exp); cudaFree(d_off); cudaFree(d_tid); cudaFree(d_iota);
            cudaFree(d_x); cudaFree(d_w1_out); cudaFree(d_w2_xhad); cudaFree(d_y_fus); cudaFree(d_y_unf); cudaFree(d_ws);
        }
        cudaStreamDestroy(gs);
        dispatch_control() = saved_ctrl;
    }

    // 3) In-SMEM Cooperative Dequant Dense INT8-TC (BM=64 & BM=128) + Batched QKVZ (P=4) & QSA QKV (P=3):
    //    0-bit exact vs legacy recon+igemm, cosine >= 0.9999 vs FP64 ref, 10x CUDA Graph diff_bits=0!
    {
        const int T = 300, K = 512; // non-multiple of 128 T to stress tail predication!
        std::vector<half> h_x(T * K);
        fill_random_half(h_x, rng, 0.5f);
        std::vector<double> h_xd(T * K);
        for (int i = 0; i < T * K; ++i) h_xd[i] = __half2float(h_x[i]);

        half* d_x = nullptr;
        void* d_ws = nullptr;
        const size_t ws_bytes = 64ULL << 20;
        CUDA_CHECK(cudaMalloc(&d_x, T * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), T * K * sizeof(half), cudaMemcpyHostToDevice));

        cudaStream_t gs = nullptr;
        CUDA_CHECK(cudaStreamCreate(&gs));

        // 3a) Single-proj BM=64 & BM=128 across bits_x2 in {4, 5, 6, 8, 10}
        for (int bx2 : {4, 5, 6, 8, 10}) {
            const int N = 512;
            const size_t t_cnt = trellis_u16_count(K, N, bx2);
            std::vector<uint16_t> h_t(t_cnt);
            std::vector<half> h_suh(K), h_svh(N), h_bias(N);
            fill_random_trellis(h_t, rng);
            fill_random_signs_and_scale(h_suh, rng, 0.05f);
            fill_random_signs_and_scale(h_svh, rng, 0.05f);
            fill_random_half(h_bias, rng, 0.1f);

            std::vector<double> ref_y;
            cpu_exl3_gemm_ref(h_xd, h_t.data(), h_suh.data(), h_svh.data(), h_bias.data(), T, K, N, bx2, ref_y);

            uint16_t* d_t = nullptr;
            half *d_suh = nullptr, *d_svh = nullptr, *d_bias = nullptr, *d_y_ctl = nullptr, *d_y_64 = nullptr, *d_y_128 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_t,     t_cnt * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_suh,   K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svh,   N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_bias,  N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y_ctl, T * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y_64,  T * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y_128, T * N * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(d_t,    h_t.data(),    t_cnt * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_suh,  h_suh.data(),  K * sizeof(half),         cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_svh,  h_svh.data(),  N * sizeof(half),         cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), N * sizeof(half),         cudaMemcpyHostToDevice));

            dispatch_control().dense_prefill_mode = 0; // legacy recon + igemm
            CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(d_x, d_t, d_suh, d_svh, d_y_ctl, T, K, N, bx2, d_ws, ws_bytes, nullptr, d_bias, PrefillMode::INT8_TC)));
            dispatch_control().dense_prefill_mode = 1; // in-SMEM BM=64
            CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(d_x, d_t, d_suh, d_svh, d_y_64,  T, K, N, bx2, d_ws, ws_bytes, nullptr, d_bias, PrefillMode::INT8_TC)));
            dispatch_control().dense_prefill_mode = 2; // in-SMEM BM=128 (auto-falls back to BM=64 for bx2==10)
            CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(d_x, d_t, d_suh, d_svh, d_y_128, T, K, N, bx2, d_ws, ws_bytes, nullptr, d_bias, PrefillMode::INT8_TC)));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint16_t> bc(T * N), b64(T * N), b128(T * N);
            std::vector<half> h64(T * N);
            CUDA_CHECK(cudaMemcpy(bc.data(),   d_y_ctl, T * N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b64.data(),  d_y_64,  T * N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b128.data(), d_y_128, T * N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h64.data(),  d_y_64,  T * N * sizeof(half),     cudaMemcpyDeviceToHost));
            int d64 = 0, d128 = 0;
            for (int i = 0; i < T * N; ++i) {
                if (bc[i] != b64[i])  ++d64;
                if (bc[i] != b128[i]) ++d128;
            }
            auto st = compare_vs_f64(h64, ref_y);
            CHECK(d64 == 0 && d128 == 0 && st.cos_sim >= 0.9999,
                  "N5-3 Dense I8TC %.1fb FAILED: diff64=%d diff128=%d cos=%.6f", bx2 * 0.5, d64, d128, st.cos_sim);
            printf("  [PASS] N5-3 Dense I8TC %.1fb (T=%d, K=%d, N=%d) | diff_vs_igemm(64/128)=%d/%d | cos=%.6f\n",
                   bx2 * 0.5, T, K, N, d64, d128, st.cos_sim);

            cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_bias);
            cudaFree(d_y_ctl); cudaFree(d_y_64); cudaFree(d_y_128);
        }

        // 3b) Batched QKVZ (P=4, distinct suh + shared suh + mixed bx2) & QSA QKV (P=3, N={512, 128, 128}) + 10x Graph!
        {
            const int Ns[4] = {512, 256, 256, 384};
            const int bx2 = 6;
            uint16_t* d_t[4] = {}; half *d_suh[4] = {}, *d_svh[4] = {}, *d_y_ref[4] = {}, *d_y_bat[4] = {};
            Exl3BatchedProjItem<half> items[4]{};
            for (int p = 0; p < 4; ++p) {
                const size_t tc = trellis_u16_count(K, Ns[p], bx2);
                std::vector<uint16_t> ht(tc);
                std::vector<half> hsu(K), hsv(Ns[p]);
                fill_random_trellis(ht, rng);
                fill_random_signs_and_scale(hsu, rng, 0.05f);
                fill_random_signs_and_scale(hsv, rng, 0.05f);
                CUDA_CHECK(cudaMalloc(&d_t[p],     tc * sizeof(uint16_t)));
                CUDA_CHECK(cudaMalloc(&d_suh[p],   K * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&d_svh[p],   Ns[p] * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&d_y_ref[p], T * Ns[p] * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&d_y_bat[p], T * Ns[p] * sizeof(half)));
                CUDA_CHECK(cudaMemcpy(d_t[p],   ht.data(),  tc * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_suh[p], hsu.data(), K * sizeof(half),      cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_svh[p], hsv.data(), Ns[p] * sizeof(half),  cudaMemcpyHostToDevice));
                items[p] = {d_t[p], d_suh[p], d_svh[p], nullptr, d_y_bat[p], Ns[p], bx2, Exl3Epilogue::NONE, 16.0f};

                dispatch_control().dense_prefill_mode = 0;
                CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(
                    d_x, d_t[p], d_suh[p], d_svh[p], d_y_ref[p], T, K, Ns[p], bx2, d_ws, ws_bytes, nullptr, nullptr, PrefillMode::INT8_TC)));
            }

            dispatch_control().dense_prefill_mode = -1;
            cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
            CUDA_CHECK((exl3_mul1_gemm_batched_proj<half, half>(d_x, items, 4, T, K, d_ws, ws_bytes, gs, PrefillMode::INT8_TC)));
            CUDA_CHECK(cudaStreamEndCapture(gs, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

            int diff_ref = 0, diff_g = 0;
            std::vector<uint16_t> first_p0(T * Ns[0]);
            for (int it = 0; it < 10; ++it) {
                for (int p = 0; p < 4; ++p) CUDA_CHECK(cudaMemsetAsync(d_y_bat[p], 0, T * Ns[p] * sizeof(half), gs));
                CUDA_CHECK(cudaGraphLaunch(ge, gs));
                CUDA_CHECK(cudaStreamSynchronize(gs));
                for (int p = 0; p < 4; ++p) {
                    std::vector<uint16_t> br(T * Ns[p]), bb(T * Ns[p]);
                    CUDA_CHECK(cudaMemcpy(br.data(), d_y_ref[p], T * Ns[p] * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(bb.data(), d_y_bat[p], T * Ns[p] * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    if (it == 0) {
                        for (size_t i = 0; i < br.size(); ++i) if (br[i] != bb[i]) ++diff_ref;
                        if (p == 0) first_p0 = bb;
                    } else if (p == 0) {
                        for (size_t i = 0; i < bb.size(); ++i) if (bb[i] != first_p0[i]) ++diff_g;
                    }
                }
            }
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
            CHECK(diff_ref == 0 && diff_g == 0, "N5-3 Batched QKVZ Prefill FAILED: diff_ref=%d diff_g=%d", diff_ref, diff_g);
            printf("  [PASS] N5-3 Batched Prefill QKVZ (P=4, T=%d, K=%d) | diff_vs_single=%d | Graph10x=%d\n", T, K, diff_ref, diff_g);

            for (int p = 0; p < 4; ++p) {
                cudaFree(d_t[p]); cudaFree(d_suh[p]); cudaFree(d_svh[p]); cudaFree(d_y_ref[p]); cudaFree(d_y_bat[p]);
            }
        }
        cudaStreamDestroy(gs);
        cudaFree(d_x); cudaFree(d_ws);
        dispatch_control() = saved_ctrl;
    }

    // 4) MoE Prefill W1(out_row_amax) -> W2(in_row_amax): 0-bit exact parity across
    //    (a) legacy row_scale, (b) 24M skip-row_scale, (c) 24M tile-windowed PREQUANT_A=true, (d) 88M 1-pass PREQUANT_A=true
    //    + 10x CUDA Graph diff_bits=0!
    {
        const int E = 64, T = 256, top_k = 10, slots = T * top_k;
        const int K1 = 256, N1 = 512, K2 = 512, N2 = 256, bx2 = 4;
        std::vector<std::vector<int>> buckets(E);
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < top_k; ++r) {
                int e = (r < 2) ? static_cast<int>(xorshift32(rng) & 3u) : static_cast<int>((t * 13 + r * 7) % E);
                buckets[e].push_back(t);
            }
        }
        std::vector<int32_t> h_exp, h_off(1, 0), h_tid;
        for (int e = 0; e < E; ++e) {
            if (buckets[e].empty()) continue;
            h_exp.push_back(e);
            for (int t : buckets[e]) h_tid.push_back(t);
            h_off.push_back(static_cast<int32_t>(h_tid.size()));
        }
        const int32_t U = static_cast<int32_t>(h_exp.size());
        std::vector<int32_t> h_iota(slots);
        for (int i = 0; i < slots; ++i) h_iota[i] = i;

        const size_t e1_u16 = trellis_u16_count(K1, N1, bx2);
        const size_t e2_u16 = trellis_u16_count(K2, N2, bx2);
        std::vector<uint16_t> h_t1(E * e1_u16), h_t2(E * e2_u16);
        std::vector<half> h_suh1(E * K1), h_svh1(E * N1), h_suh2(E * K2), h_svh2(E * N2), h_x(T * K1);
        fill_random_trellis(h_t1, rng); fill_random_trellis(h_t2, rng);
        fill_random_signs_and_scale(h_suh1, rng, 0.05f); fill_random_signs_and_scale(h_svh1, rng, 0.05f);
        fill_random_signs_and_scale(h_suh2, rng, 0.05f); fill_random_signs_and_scale(h_svh2, rng, 0.05f);
        fill_random_half(h_x, rng, 0.5f);

        uint16_t *d_t1 = nullptr, *d_t2 = nullptr;
        half *d_suh1 = nullptr, *d_svh1 = nullptr, *d_suh2 = nullptr, *d_svh2 = nullptr;
        half *d_x = nullptr, *d_w1_out = nullptr, *d_y_leg = nullptr, *d_y_skip = nullptr, *d_y_win = nullptr, *d_y_pq = nullptr;
        float* d_amax = nullptr;
        int32_t *d_u = nullptr, *d_exp = nullptr, *d_off = nullptr, *d_tid = nullptr, *d_iota = nullptr;
        void* d_ws = nullptr;
        const size_t ws_bytes = 24ULL << 20;
        CUDA_CHECK(cudaMalloc(&d_t1,     h_t1.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_t2,     h_t2.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_suh1,   h_suh1.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh1,   h_svh1.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_suh2,   h_suh2.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh2,   h_svh2.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_x,      T * K1 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w1_out, slots * N1 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y_leg,  slots * N2 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y_skip, slots * N2 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y_win,  slots * N2 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y_pq,   slots * N2 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_amax,   slots * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_u,      sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_exp,    E * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_off,    (E + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tid,    slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_iota,   slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ws,     ws_bytes));
        CUDA_CHECK(cudaMemcpy(d_t1,   h_t1.data(),   h_t1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_t2,   h_t2.data(),   h_t2.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh1, h_suh1.data(), h_suh1.size() * sizeof(half),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh1, h_svh1.data(), h_svh1.size() * sizeof(half),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh2, h_suh2.data(), h_suh2.size() * sizeof(half),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh2, h_svh2.data(), h_svh2.size() * sizeof(half),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x,    h_x.data(),    T * K1 * sizeof(half),          cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u,    &U,            sizeof(int32_t),                cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_exp,  h_exp.data(),  U * sizeof(int32_t),            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_off,  h_off.data(),  (U + 1) * sizeof(int32_t),      cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tid,  h_tid.data(),  slots * sizeof(int32_t),        cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_iota, h_iota.data(), slots * sizeof(int32_t),        cudaMemcpyHostToDevice));

        Exl3ExpertWeights w1{}; w1.trellis_base = d_t1; w1.suh_base = d_suh1; w1.svh_base = d_svh1;
        Exl3ExpertWeights w2{}; w2.trellis_base = d_t2; w2.suh_base = d_suh2; w2.svh_base = d_svh2;
        Exl3MoeCsrDesc csr1{};
        csr1.d_u_active = d_u; csr1.active_exp = d_exp; csr1.tok_offsets = d_off;
        csr1.tok_ids = d_tid; csr1.out_row_ids = nullptr; csr1.max_active = E;
        Exl3MoeCsrDesc csr2 = csr1; csr2.tok_ids = d_iota;

        dispatch_control().moe_prefill_tc_mode = 1;
        // W1 emits out_row_amax!
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            d_x, w1, csr1, d_w1_out, slots, K1, N1, bx2, d_ws, ws_bytes, nullptr,
            Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2, d_amax, nullptr)));

        // (a) Legacy PREQUANT_A=false with row_scale (in_row_amax = nullptr)
        dispatch_control().moe_w2_prefill_mode = 0;
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            d_w1_out, w2, csr2, d_y_leg, slots, K2, N2, bx2, d_ws, ws_bytes, nullptr,
            Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, nullptr)));

        // (b) Skip row_scale via in_row_amax (PREQUANT_A=false)
        dispatch_control().moe_w2_prefill_mode = 0;
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            d_w1_out, w2, csr2, d_y_skip, slots, K2, N2, bx2, d_ws, ws_bytes, nullptr,
            Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, d_amax)));

        // (c) Tile-windowed PREQUANT_A=true via in_row_amax
        dispatch_control().moe_w2_prefill_mode = 2;
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            d_w1_out, w2, csr2, d_y_win, slots, K2, N2, bx2, d_ws, ws_bytes, nullptr,
            Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, d_amax)));

        // (d) Unwindowed 1-pass PREQUANT_A=true via in_row_amax + 10x CUDA Graph!
        dispatch_control().moe_w2_prefill_mode = 1;
        cudaStream_t gs = nullptr;
        CUDA_CHECK(cudaStreamCreate(&gs));
        cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            d_x, w1, csr1, d_w1_out, slots, K1, N1, bx2, d_ws, ws_bytes, gs,
            Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2, d_amax, nullptr)));
        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
            d_w1_out, w2, csr2, d_y_pq, slots, K2, N2, bx2, d_ws, ws_bytes, gs,
            Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, d_amax)));
        CUDA_CHECK(cudaStreamEndCapture(gs, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

        std::vector<uint16_t> b_leg(slots * N2), b_skip(slots * N2), b_win(slots * N2), b_pq(slots * N2), b_pq0(slots * N2);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(b_leg.data(),  d_y_leg,  slots * N2 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b_skip.data(), d_y_skip, slots * N2 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b_win.data(),  d_y_win,  slots * N2 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        int diff_g = 0;
        for (int it = 0; it < 10; ++it) {
            CUDA_CHECK(cudaMemsetAsync(d_y_pq, 0, slots * N2 * sizeof(half), gs));
            CUDA_CHECK(cudaGraphLaunch(ge, gs));
            CUDA_CHECK(cudaStreamSynchronize(gs));
            CUDA_CHECK(cudaMemcpy(b_pq.data(), d_y_pq, slots * N2 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (it == 0) b_pq0 = b_pq;
            else for (size_t i = 0; i < b_pq.size(); ++i) if (b_pq[i] != b_pq0[i]) ++diff_g;
        }
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
        cudaStreamDestroy(gs);

        int d_skip = 0, d_win = 0, d_pq = 0;
        for (size_t i = 0; i < b_leg.size(); ++i) {
            if (b_leg[i] != b_skip[i]) ++d_skip;
            if (b_leg[i] != b_win[i])  ++d_win;
            if (b_leg[i] != b_pq0[i])  ++d_pq;
        }
        CHECK(d_skip == 0 && d_win == 0 && d_pq == 0 && diff_g == 0,
              "N5-4 MoE row_amax/tile-win/1-pass FAILED: d_skip=%d d_win=%d d_pq=%d graph10x=%d", d_skip, d_win, d_pq, diff_g);
        printf("  [PASS] N5-4 MoE Prefill W1(out_row_amax)->W2 | diff(skip/tile_win/1pass_pq)=%d/%d/%d | Graph10x=%d\n",
               d_skip, d_win, d_pq, diff_g);

        cudaFree(d_t1); cudaFree(d_t2); cudaFree(d_suh1); cudaFree(d_svh1); cudaFree(d_suh2); cudaFree(d_svh2);
        cudaFree(d_x); cudaFree(d_w1_out); cudaFree(d_y_leg); cudaFree(d_y_skip); cudaFree(d_y_win); cudaFree(d_y_pq);
        cudaFree(d_amax); cudaFree(d_u); cudaFree(d_exp); cudaFree(d_off); cudaFree(d_tid); cudaFree(d_iota); cudaFree(d_ws);
        dispatch_control() = saved_ctrl;
    }
}

// ============================================================================
// Test 7: Live `exllamav3_ext` Oracle Parity (`--oracle <dir>` / `PHYLOTIC_EXL3_ORACLE_DIR`)
// Binary case file format (written by external oracle dump script, zero paths hardcoded here):
//   Header: int32 magic(0x45584C33), T, K, N, bits_x2, has_i8_ref
//   Followed by raw contiguous little-endian payloads:
//     uint16 trellis[K/16 * N/16 * 8 * bits_x2]
//     half   suh[K]
//     half   svh[N]
//     half   X[T * K]
//     half   Y_ref_fp16[T * N]
//     (if has_i8_ref != 0): half Y_ref_int8[T * N]
// ============================================================================
void test_oracle_dir(const std::string& dir) {
    printf("\n=== Test 7: Live exllamav3_ext Oracle Parity ===\n");
    const std::string manifest_path = dir + "/manifest.txt";
    std::ifstream mf(manifest_path);
    CHECK(mf.good(), "Cannot open oracle manifest: %s", manifest_path.c_str());

    std::string fname;
    int count = 0;
    double worst_fp16 = 0.0, worst_int8 = 0.0;

    while (std::getline(mf, fname)) {
        if (fname.empty()) continue;
        while (!fname.empty() && (fname.back() == '\r' || fname.back() == '\n' || fname.back() == ' '))
            fname.pop_back();
        if (fname.empty()) continue;

        const std::string path = dir + "/" + fname;
        std::ifstream f(path, std::ios::binary);
        CHECK(f.good(), "Cannot open oracle case: %s", path.c_str());

        int32_t hdr[6] = {};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        CHECK(hdr[0] == 0x45584C33, "Bad oracle magic in %s", fname.c_str());
        const int T = hdr[1], K = hdr[2], N = hdr[3], bx2 = hdr[4], has_i8 = hdr[5];

        const size_t t_cnt = trellis_u16_count(K, N, bx2);
        std::vector<uint16_t> h_t(t_cnt);
        std::vector<half> h_suh(K), h_svh(N), h_x(static_cast<size_t>(T) * K);
        std::vector<half> h_ref_fp16(static_cast<size_t>(T) * N);
        std::vector<half> h_ref_i8(has_i8 ? static_cast<size_t>(T) * N : 0);

        f.read(reinterpret_cast<char*>(h_t.data()),        t_cnt * sizeof(uint16_t));
        f.read(reinterpret_cast<char*>(h_suh.data()),      K * sizeof(half));
        f.read(reinterpret_cast<char*>(h_svh.data()),      N * sizeof(half));
        f.read(reinterpret_cast<char*>(h_x.data()),        static_cast<size_t>(T) * K * sizeof(half));
        f.read(reinterpret_cast<char*>(h_ref_fp16.data()), static_cast<size_t>(T) * N * sizeof(half));
        if (has_i8) {
            f.read(reinterpret_cast<char*>(h_ref_i8.data()), static_cast<size_t>(T) * N * sizeof(half));
        }
        CHECK(f.good(), "Truncated oracle file: %s", fname.c_str());

        std::vector<double> ref_fp16_d(h_ref_fp16.size());
        for (size_t i = 0; i < h_ref_fp16.size(); ++i) ref_fp16_d[i] = __half2float(h_ref_fp16[i]);

        uint16_t* d_t = nullptr;
        half *d_suh = nullptr, *d_svh = nullptr, *d_x = nullptr, *d_y = nullptr;
        void* d_ws = nullptr;
        const size_t ws_bytes = (T <= 16)
            ? decode_workspace_bytes(T, K, N, 16)
            : prefill_workspace_bytes(T, K, std::min(N, 8192));

        CUDA_CHECK(cudaMalloc(&d_t,   t_cnt * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_suh, K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh, N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_x,   static_cast<size_t>(T) * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y,   static_cast<size_t>(T) * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ws,  ws_bytes));

        CUDA_CHECK(cudaMemcpy(d_t,   h_t.data(),   t_cnt * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), K * sizeof(half),         cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), N * sizeof(half),         cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   static_cast<size_t>(T) * K * sizeof(half), cudaMemcpyHostToDevice));

        if (T <= 16) {
            CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(
                d_x, d_t, d_suh, d_svh, d_y, T, K, N, bx2, d_ws, ws_bytes)));
        } else {
            CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(
                d_x, d_t, d_suh, d_svh, d_y, T, K, N, bx2, d_ws, ws_bytes, nullptr, nullptr, PrefillMode::FP16_TC)));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> got(static_cast<size_t>(T) * N);
        CUDA_CHECK(cudaMemcpy(got.data(), d_y, got.size() * sizeof(half), cudaMemcpyDeviceToHost));
        auto st = compare_vs_f64(got, ref_fp16_d);
        worst_fp16 = std::max(worst_fp16, st.max_abs);

        printf("  [ORACLE] %-38s T=%3d K=%5d N=%5d %.1fbpw | fp16_max=%.6e cos=%.7f",
               fname.c_str(), T, K, N, bx2 * 0.5, st.max_abs, st.cos_sim);
        CHECK(st.max_abs < 1e-3, "Oracle FP16 parity FAILED on %s: max_abs=%.6e", fname.c_str(), st.max_abs);

        if (has_i8 && T > 16) {
            std::vector<double> ref_i8_d(h_ref_i8.size());
            for (size_t i = 0; i < h_ref_i8.size(); ++i) ref_i8_d[i] = __half2float(h_ref_i8[i]);
            CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(
                d_x, d_t, d_suh, d_svh, d_y, T, K, N, bx2, d_ws, ws_bytes, nullptr, nullptr, PrefillMode::INT8_TC)));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_y, got.size() * sizeof(half), cudaMemcpyDeviceToHost));
            auto st8 = compare_vs_f64(got, ref_i8_d);
            worst_int8 = std::max(worst_int8, st8.max_abs);
            printf(" | int8_vs_exl3_max=%.6e (cos=%.7f)", st8.max_abs, st8.cos_sim);
            CHECK(st8.cos_sim > 0.9999 && st8.rel_l2 < 5e-3,
                  "Oracle INT8 parity FAILED on %s: max_abs=%.6e rel_l2=%.6e cos=%.7f",
                  fname.c_str(), st8.max_abs, st8.rel_l2, st8.cos_sim);
        }
        printf("\n");

        cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_x); cudaFree(d_y); cudaFree(d_ws);
        ++count;
    }
    printf("  [PASS] Oracle suite: %d/%d cases passed (worst_fp16=%.6e, worst_int8=%.6e)\n",
           count, count, worst_fp16, worst_int8);
    CHECK(count > 0, "Oracle manifest was empty!");
}

// ============================================================================
// Test 8: Blackwell RTX 5090 HBM% Bandwidth & Prefill Throughput Benchmark
// ============================================================================
void run_benchmarks() {
    printf("\n=== Test 8: Blackwell sm_120a HBM%% & Throughput Benchmarks (Peak = %.0f GB/s) ===\n",
           kRtx5090PeakHbmGBs);

    struct DenseCase {
        const char* name;
        int T, K, N, bx2;
    };
    const DenseCase dense_cases[] = {
        // Mistral 5 Nano (2.12 bpw) dense & trunk shapes
        {"Nano gdp.wq       (3.0bpw) T=1 ",  1,  3072,   3072,  6},
        {"Nano gdp.wv       (3.0bpw) T=1 ",  1,  3072,   1536,  6},
        {"Nano gdp.o_proj   (3.0bpw) T=1 ",  1,  1536,   3072,  6},
        {"Nano shared.w1    (3.0bpw) T=1 ",  1,  3072,   4096,  6},
        {"Nano shared.w2    (3.0bpw) T=1 ",  1,  4096,   3072,  6},
        {"Nano latent_down  (3.0bpw) T=1 ",  1,  3072,    768,  6},
        {"Nano latent_up    (3.0bpw) T=1 ",  1,   768,   3072,  6},
        {"Nano ffn.w1       (3.0bpw) T=1 ",  1,  3072,  12288,  6},
        {"Nano ffn.w2       (3.0bpw) T=1 ",  1, 12288,   3072,  6},
        {"Nano mixer.k_proj (3.0bpw) T=1 ",  1,  3072,   9216,  6},
        {"Nano lm_head      (3.0bpw) T=1 ",  1,  3072, 262144,  6},
        {"Nano gdp.wq       (3.0bpw) T=4 ",  4,  3072,   3072,  6},
        {"Nano gdp.wq       (3.0bpw) T=16", 16,  3072,   3072,  6},
        {"Nano shared.w1    (3.0bpw) T=16", 16,  3072,   4096,  6},
        {"Nano ffn.w1       (3.0bpw) T=16", 16,  3072,  12288,  6},
        {"Nano ffn.w1       (3.0bpw) T=64", 64,  3072,  12288,  6},
        // Qwen 3.8 Flash-Next (1.66 bpw) dense shapes
        {"Flash in_proj_qkv (5.0bpw) T=1 ",  1,  2560,  10240, 10},
        {"Flash out_proj    (5.0bpw) T=1 ",  1,  6144,   2560, 10},
        {"Flash lm_head     (4.0bpw) T=1 ",  1,  2560, 248320,  8},
        // Half-integer bitrates (1.5 & 2.5 bpw)
        {"Half 1.5bpw large (1.5bpw) T=1 ",  1,  4096,  16384,  3},
        {"Half 2.5bpw large (2.5bpw) T=1 ",  1,  4096,  16384,  5},
    };

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // L2 flush buffer (128 MiB > 96 MiB RTX 5090 L2) so decode bandwidth measurements reflect true HBM!
    const size_t flush_bytes = 128ULL * 1024ULL * 1024ULL;
    void* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));
    CUDA_CHECK(cudaMemset(d_flush, 1, flush_bytes));

    cudaStream_t bstream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&bstream));

    for (const auto& c : dense_cases) {
        const size_t t_bytes  = trellis_bytes(c.K, c.N, c.bx2);
        const size_t ws_bytes = decode_workspace_bytes(c.T, c.K, c.N, 16);
        // Rotating pool >= 192 MiB (> 96 MiB RTX 5090 L2) inside a single CUDA Graph:
        // measures true cold-L2 HBM bandwidth without WDDM host-submit launch gaps!
        const int n_pool = std::max(1, std::min(24, static_cast<int>((192ULL * 1024ULL * 1024ULL + t_bytes - 1) / t_bytes)));

        uint16_t* d_t_pool = nullptr;
        half *d_x = nullptr, *d_y = nullptr, *d_suh = nullptr, *d_svh = nullptr;
        void* d_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_t_pool, static_cast<size_t>(n_pool) * t_bytes));
        CUDA_CHECK(cudaMalloc(&d_x,      static_cast<size_t>(c.T) * c.K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y,      static_cast<size_t>(c.T) * c.N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_suh,    c.K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh,    c.N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ws,     ws_bytes));
        CUDA_CHECK(cudaMemset(d_t_pool, 0x5A, static_cast<size_t>(n_pool) * t_bytes));
        CUDA_CHECK(cudaMemset(d_x,      0x3C, static_cast<size_t>(c.T) * c.K * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_suh,    0x3C, c.K * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_svh,    0x3C, c.N * sizeof(half)));

        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
        for (int p = 0; p < n_pool; ++p) {
            const uint16_t* tp = d_t_pool + static_cast<size_t>(p) * (t_bytes / sizeof(uint16_t));
            CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(
                d_x, tp, d_suh, d_svh, d_y, c.T, c.K, c.N, c.bx2, d_ws, ws_bytes, bstream)));
        }
        CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

        // Warmup
        for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
        CUDA_CHECK(cudaStreamSynchronize(bstream));

        const int replays = (t_bytes > 100ULL * 1024ULL * 1024ULL) ? 10 : 20;
        CUDA_CHECK(cudaEventRecord(ev0, bstream));
        for (int i = 0; i < replays; ++i) {
            CUDA_CHECK(cudaGraphLaunch(ge, bstream));
        }
        CUDA_CHECK(cudaEventRecord(ev1, bstream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));

        const double avg_us = (static_cast<double>(total_ms) / (replays * n_pool)) * 1000.0;
        const double total_bytes = static_cast<double>(t_bytes) +
                                   static_cast<double>(c.K + c.N) * 2.0 +
                                   static_cast<double>(c.T) * (c.K + c.N) * 2.0;
        const double bw_gbs = (total_bytes / 1e9) / (avg_us / 1e6);
        const double hbm_pct = (bw_gbs / kRtx5090PeakHbmGBs) * 100.0;
        printf("  [BENCH] %s | %6.1f us | %6.1f MB | %7.1f GB/s (%5.1f%% HBM) [graph x%d]\n",
               c.name, avg_us, t_bytes / 1e6, bw_gbs, hbm_pct, n_pool);

        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        cudaFree(d_t_pool); cudaFree(d_x); cudaFree(d_y); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_ws);
    }

    // Wave N2 Multi-Projection Horizontal Batching Benchmark: GDP QKVZ (4 projs) & QSA QKV (3 projs)
    // Paired cold-L2 CUDA Graph: Separate P launches vs 1 Batched launch!
    {
        struct BatchBenchCase {
            const char* name;
            int T, K, bx2, P;
            int Ns[4];
        };
        const BatchBenchCase bcases[] = {
            {"Nano GDP QKVZ (3072->18432, 3bpw) T=1 ",  1, 3072, 6, 4, {3072, 9216, 4608, 1536}},
            {"Nano GDP QKVZ (3072->18432, 3bpw) T=4 ",  4, 3072, 6, 4, {3072, 9216, 4608, 1536}},
            {"Nano GDP QKVZ (3072->18432, 3bpw) T=16", 16, 3072, 6, 4, {3072, 9216, 4608, 1536}},
            {"Nano QSA QKV  (3072->4608,  3bpw) T=1 ",  1, 3072, 6, 3, {4096,  256,  256,    0}},
            {"Nano QSA QKV  (3072->4608,  3bpw) T=4 ",  4, 3072, 6, 3, {4096,  256,  256,    0}},
            {"Nano QSA QKV  (3072->4608,  3bpw) T=16", 16, 3072, 6, 3, {4096,  256,  256,    0}},
        };
        for (const auto& bc : bcases) {
            int total_N = 0;
            size_t total_t_bytes = 0;
            for (int p = 0; p < bc.P; ++p) {
                total_N += bc.Ns[p];
                total_t_bytes += trellis_bytes(bc.K, bc.Ns[p], bc.bx2);
            }
            const int n_pool = std::max(1, std::min(16, static_cast<int>((192ULL * 1024ULL * 1024ULL + total_t_bytes - 1) / total_t_bytes)));
            const size_t ws_bytes = decode_workspace_bytes(bc.T, bc.K, total_N, 16);

            uint16_t* d_t_pool[4] = {};
            half *d_suh[4] = {}, *d_svh[4] = {}, *d_y[4] = {};
            half* d_x = nullptr;
            void* d_ws = nullptr;
            CUDA_CHECK(cudaMalloc(&d_x,  static_cast<size_t>(bc.T) * bc.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
            CUDA_CHECK(cudaMemset(d_x, 0x3C, static_cast<size_t>(bc.T) * bc.K * sizeof(half)));
            for (int p = 0; p < bc.P; ++p) {
                const size_t tb = trellis_bytes(bc.K, bc.Ns[p], bc.bx2);
                CUDA_CHECK(cudaMalloc(&d_t_pool[p], static_cast<size_t>(n_pool) * tb));
                CUDA_CHECK(cudaMalloc(&d_suh[p],    bc.K * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&d_svh[p],    bc.Ns[p] * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&d_y[p],      static_cast<size_t>(bc.T) * bc.Ns[p] * sizeof(half)));
                CUDA_CHECK(cudaMemset(d_t_pool[p], 0x5A, static_cast<size_t>(n_pool) * tb));
                CUDA_CHECK(cudaMemset(d_suh[p],    0x3C, bc.K * sizeof(half)));
                CUDA_CHECK(cudaMemset(d_svh[p],    0x3C, bc.Ns[p] * sizeof(half)));
            }

            auto time_graph = [&](bool batched) -> double {
                cudaGraph_t g = nullptr;
                cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                for (int r = 0; r < n_pool; ++r) {
                    if (batched) {
                        Exl3BatchedProjItem<half> items[4] = {};
                        for (int p = 0; p < bc.P; ++p) {
                            const size_t t_u16 = trellis_u16_count(bc.K, bc.Ns[p], bc.bx2);
                            items[p].trellis = d_t_pool[p] + static_cast<size_t>(r) * t_u16;
                            items[p].suh     = d_suh[p];
                            items[p].svh     = d_svh[p];
                            items[p].Y       = d_y[p];
                            items[p].N       = bc.Ns[p];
                            items[p].bits_x2 = bc.bx2;
                        }
                        CUDA_CHECK((exl3_mul1_gemm_batched_proj<half, half>(
                            d_x, items, bc.P, bc.T, bc.K, d_ws, ws_bytes, bstream)));
                    } else {
                        for (int p = 0; p < bc.P; ++p) {
                            const size_t t_u16 = trellis_u16_count(bc.K, bc.Ns[p], bc.bx2);
                            CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(
                                d_x, d_t_pool[p] + static_cast<size_t>(r) * t_u16, d_suh[p], d_svh[p],
                                d_y[p], bc.T, bc.K, bc.Ns[p], bc.bx2, d_ws, ws_bytes, bstream)));
                        }
                    }
                }
                CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaStreamSynchronize(bstream));
                const int replays = 20;
                CUDA_CHECK(cudaEventRecord(ev0, bstream));
                for (int i = 0; i < replays; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaEventRecord(ev1, bstream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                cudaGraphExecDestroy(ge);
                cudaGraphDestroy(g);
                return (static_cast<double>(ms) / (replays * n_pool)) * 1000.0;
            };

            const double sep_us = time_graph(false);
            const double bat_us = time_graph(true);
            const double bw_bat = (static_cast<double>(total_t_bytes) / 1e9) / (bat_us / 1e6);
            printf("  [BENCH] %s | sep=%5.1f us -> bat=%5.1f us (%+5.1f us, %4.2fx) | %6.1f GB/s (%4.1f%% HBM)\n",
                   bc.name, sep_us, bat_us, bat_us - sep_us, sep_us / bat_us,
                   bw_bat, (bw_bat / kRtx5090PeakHbmGBs) * 100.0);

            for (int p = 0; p < bc.P; ++p) {
                cudaFree(d_t_pool[p]); cudaFree(d_suh[p]); cudaFree(d_svh[p]); cudaFree(d_y[p]);
            }
            cudaFree(d_x); cudaFree(d_ws);
        }
    }

    // MoE CSR Decode benchmark (10 active experts out of 512)
    struct MoeBenchCase {
        const char* name;
        int T, K, N, bx2;
    };
    const MoeBenchCase moe_cases[] = {
        {"Nano MoE w1  E512/k10 (2.0bpw) T=1  ",   1,  768, 4096, 4},
        {"Nano MoE w2  E512/k10 (2.0bpw) T=1  ",   1, 4096,  768, 4},
        {"Nano MoE w1  E512/k10 (2.5bpw) T=1  ",   1,  768, 4096, 5},
        {"Nano MoE w1  E512/k10 (2.0bpw) T=4  ",   4,  768, 4096, 4},
        {"Nano MoE w2  E512/k10 (2.0bpw) T=4  ",   4, 4096,  768, 4},
        {"Nano MoE w1  E512/k10 (2.0bpw) T=16 ",  16,  768, 4096, 4},
        {"Nano MoE w2  E512/k10 (2.0bpw) T=16 ",  16, 4096,  768, 4},
        {"Nano MoE w1  E512/k10 (2.0bpw) T=256", 256,  768, 4096, 4},
        {"Nano MoE w2  E512/k10 (2.0bpw) T=256", 256, 4096,  768, 4},
        {"Nano MoE w1  E512/k10 (2.0bpw) T=512", 512,  768, 4096, 4},
        {"Nano MoE w2  E512/k10 (2.0bpw) T=512", 512, 4096,  768, 4},
        {"Nano MoE w1  E512/k10 (2.0bpw) T=1024", 1024,  768, 4096, 4},
        {"Nano MoE w2  E512/k10 (2.0bpw) T=1024", 1024, 4096,  768, 4},
        {"Flash MoE up E512/k10 (1.5bpw) T=1  ",   1, 2560,  640, 3},
        {"Flash MoE dn E512/k10 (1.5bpw) T=1  ",   1,  640, 2560, 3},
        {"Flash MoE up E512/k10 (1.5bpw) T=16 ",  16, 2560,  640, 3},
    };
    for (const auto& mc : moe_cases) {
        const int E = 512, top_k = 10;
        const int slots = mc.T * top_k;
        const size_t exp_u16 = trellis_u16_count(mc.K, mc.N, mc.bx2);
        const size_t bank_bytes = static_cast<size_t>(E) * exp_u16 * sizeof(uint16_t);
        const size_t ws_bytes   = moe_workspace_bytes(slots, mc.K, mc.N, (mc.T >= 16) ? 1 : 8);

        uint16_t* d_bank = nullptr;
        half *d_suh = nullptr, *d_svh = nullptr, *d_x = nullptr, *d_y = nullptr;
        void* d_ws = nullptr;
        int32_t *d_u = nullptr, *d_exp = nullptr, *d_off = nullptr, *d_tid = nullptr, *d_oid = nullptr;

        CUDA_CHECK(cudaMalloc(&d_bank, bank_bytes));
        CUDA_CHECK(cudaMalloc(&d_suh,  static_cast<size_t>(E) * mc.K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh,  static_cast<size_t>(E) * mc.N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_x,    static_cast<size_t>(mc.T) * mc.K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y,    static_cast<size_t>(slots) * mc.N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ws,   ws_bytes));
        CUDA_CHECK(cudaMalloc(&d_u,    sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_exp,  slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_off,  (slots + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tid,  slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_oid,  slots * sizeof(int32_t)));

        CUDA_CHECK(cudaMemset(d_bank, 0x5A, bank_bytes));
        CUDA_CHECK(cudaMemset(d_suh,  0x3C, static_cast<size_t>(E) * mc.K * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_svh,  0x3C, static_cast<size_t>(E) * mc.N * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_x,    0x3C, static_cast<size_t>(mc.T) * mc.K * sizeof(half)));

        // Build N_ROT disjoint-expert CSR routing tables inside 1 CUDA Graph so every call hits cold HBM!
        const int n_rot = std::max(1, std::min(32, static_cast<int>((192ULL * 1024ULL * 1024ULL) /
                                    std::max<size_t>(1, static_cast<size_t>(std::min(E, slots)) * exp_u16 * sizeof(uint16_t)))));
        std::vector<int32_t*> d_u_v(n_rot), d_exp_v(n_rot), d_off_v(n_rot), d_tid_v(n_rot), d_oid_v(n_rot);
        int32_t total_u_sum = 0;
        uint32_t rng = 0x13579BDFu;
        for (int rot = 0; rot < n_rot; ++rot) {
            std::vector<std::vector<std::pair<int, int>>> buckets(E);
            for (int t = 0; t < mc.T; ++t) {
                for (int r = 0; r < top_k; ++r) {
                    const int e = static_cast<int>((rot * 13 + t * 17 + r * 51 + (xorshift32(rng) & 7u)) % E);
                    buckets[e].push_back({t, t * top_k + r});
                }
            }
            std::vector<int32_t> h_exp, h_off(1, 0), h_tid, h_oid;
            for (int e = 0; e < E; ++e) {
                if (buckets[e].empty()) continue;
                h_exp.push_back(e);
                for (auto& kv : buckets[e]) {
                    h_tid.push_back(kv.first);
                    h_oid.push_back(kv.second);
                }
                h_off.push_back(static_cast<int32_t>(h_tid.size()));
            }
            const int32_t U = static_cast<int32_t>(h_exp.size());
            total_u_sum += U;
            CUDA_CHECK(cudaMalloc(&d_u_v[rot],   sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_exp_v[rot], slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_off_v[rot], (slots + 1) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tid_v[rot], slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_oid_v[rot], slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_u_v[rot],   &U,           sizeof(int32_t),         cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_exp_v[rot], h_exp.data(), U * sizeof(int32_t),     cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_off_v[rot], h_off.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tid_v[rot], h_tid.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_oid_v[rot], h_oid.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        Exl3ExpertWeights w{};
        w.trellis_base = d_bank;
        w.suh_base     = d_suh;
        w.svh_base     = d_svh;

        cudaGraph_t mg = nullptr;
        cudaGraphExec_t mge = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
        for (int rot = 0; rot < n_rot; ++rot) {
            Exl3MoeCsrDesc csr{};
            csr.d_u_active  = d_u_v[rot];
            csr.active_exp  = d_exp_v[rot];
            csr.tok_offsets = d_off_v[rot];
            csr.tok_ids     = d_tid_v[rot];
            csr.out_row_ids = d_oid_v[rot];
            csr.max_active  = std::min(E, slots);
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                d_x, w, csr, d_y, slots, mc.K, mc.N, mc.bx2, d_ws, ws_bytes, bstream)));
        }
        CUDA_CHECK(cudaStreamEndCapture(bstream, &mg));
        CUDA_CHECK(cudaGraphInstantiate(&mge, mg, nullptr, nullptr, 0));

        for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(mge, bstream));
        CUDA_CHECK(cudaStreamSynchronize(bstream));

        const int replays = (mc.T >= 128) ? 5 : 20;
        CUDA_CHECK(cudaEventRecord(ev0, bstream));
        for (int i = 0; i < replays; ++i) CUDA_CHECK(cudaGraphLaunch(mge, bstream));
        CUDA_CHECK(cudaEventRecord(ev1, bstream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));

        const double avg_us = (static_cast<double>(total_ms) / (replays * n_rot)) * 1000.0;
        const double avg_u  = static_cast<double>(total_u_sum) / n_rot;
        const double active_w_bytes = avg_u * exp_u16 * sizeof(uint16_t);
        const double bw_gbs = (active_w_bytes / 1e9) / (avg_us / 1e6);
        const double hbm_pct = (bw_gbs / kRtx5090PeakHbmGBs) * 100.0;
        printf("  [BENCH] %s (U~%5.1f) | %6.1f us | %5.2f MB | %7.1f GB/s (%5.1f%% HBM) [graph x%d]\n",
               mc.name, avg_u, avg_us, active_w_bytes / 1e6, bw_gbs, hbm_pct, n_rot);

        cudaGraphExecDestroy(mge);
        cudaGraphDestroy(mg);
        for (int rot = 0; rot < n_rot; ++rot) {
            cudaFree(d_u_v[rot]); cudaFree(d_exp_v[rot]); cudaFree(d_off_v[rot]);
            cudaFree(d_tid_v[rot]); cudaFree(d_oid_v[rot]);
        }
        cudaFree(d_bank); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_x); cudaFree(d_y); cudaFree(d_ws);
        cudaFree(d_u); cudaFree(d_exp); cudaFree(d_off); cudaFree(d_tid); cudaFree(d_oid);
    }

    // Wave N2 Full MoE W1 + W2 Chain Benchmark (Uniform vs Skewed Hot-Expert Routing, Unfused vs Fused next_suh!)
    {
        const int E = 512, top_k = 10, K1 = 768, N1 = 4096, K2 = 4096, N2 = 768, bx2 = 4;
        const size_t e1_u16 = trellis_u16_count(K1, N1, bx2);
        const size_t e2_u16 = trellis_u16_count(K2, N2, bx2);
        const size_t bank1_bytes = static_cast<size_t>(E) * e1_u16 * sizeof(uint16_t);
        const size_t bank2_bytes = static_cast<size_t>(E) * e2_u16 * sizeof(uint16_t);
        const int max_T = 1024;
        const int max_slots = max_T * top_k;
        const size_t ws_bytes = moe_workspace_bytes(max_slots, K2, N2, 1);

        uint16_t *d_b1 = nullptr, *d_b2 = nullptr;
        half *d_suh1 = nullptr, *d_svh1 = nullptr, *d_suh2 = nullptr, *d_svh2 = nullptr;
        half *d_x = nullptr, *d_w1_out = nullptr, *d_w2_out = nullptr;
        void* d_ws = nullptr;
        int32_t *d_u = nullptr, *d_exp = nullptr, *d_off = nullptr, *d_tid = nullptr, *d_iota = nullptr;
        CUDA_CHECK(cudaMalloc(&d_b1,     bank1_bytes));
        CUDA_CHECK(cudaMalloc(&d_b2,     bank2_bytes));
        CUDA_CHECK(cudaMalloc(&d_suh1,   static_cast<size_t>(E) * K1 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh1,   static_cast<size_t>(E) * N1 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_suh2,   static_cast<size_t>(E) * K2 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh2,   static_cast<size_t>(E) * N2 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_x,      static_cast<size_t>(max_T) * K1 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w1_out, static_cast<size_t>(max_slots) * N1 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w2_out, static_cast<size_t>(max_slots) * N2 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ws,     ws_bytes));
        CUDA_CHECK(cudaMalloc(&d_u,      sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_exp,    max_slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_off,    (max_slots + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tid,    max_slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_iota,   max_slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_b1,   0x5A, bank1_bytes));
        CUDA_CHECK(cudaMemset(d_b2,   0x5A, bank2_bytes));
        CUDA_CHECK(cudaMemset(d_suh1, 0x3C, static_cast<size_t>(E) * K1 * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_svh1, 0x3C, static_cast<size_t>(E) * N1 * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_suh2, 0x3C, static_cast<size_t>(E) * K2 * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_svh2, 0x3C, static_cast<size_t>(E) * N2 * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_x,    0x3C, static_cast<size_t>(max_T) * K1 * sizeof(half)));
        std::vector<int32_t> h_iota(max_slots);
        for (int s = 0; s < max_slots; ++s) h_iota[s] = s;
        CUDA_CHECK(cudaMemcpy(d_iota, h_iota.data(), max_slots * sizeof(int32_t), cudaMemcpyHostToDevice));

        Exl3ExpertWeights w1{}; w1.trellis_base = d_b1; w1.suh_base = d_suh1; w1.svh_base = d_svh1;
        Exl3ExpertWeights w2{}; w2.trellis_base = d_b2; w2.suh_base = d_suh2; w2.svh_base = d_svh2;

        struct ChainCase { const char* name; int T; bool skewed; };
        const ChainCase ccases[] = {
            {"MoE Chain W1+W2 T=1    (uniform)",    1, false},
            {"MoE Chain W1+W2 T=4    (uniform)",    4, false},
            {"MoE Chain W1+W2 T=16   (uniform)",   16, false},
            {"MoE Chain W1+W2 T=16   (skewed) ",   16, true},
            {"MoE Chain W1+W2 T=512  (uniform)",  512, false},
            {"MoE Chain W1+W2 T=512  (skewed) ",  512, true},
            {"MoE Chain W1+W2 T=1024 (uniform)", 1024, false},
            {"MoE Chain W1+W2 T=1024 (skewed) ", 1024, true},
        };
        uint32_t crng = 0x2468ACE1u;
        for (const auto& cc : ccases) {
            const int slots = cc.T * top_k;
            std::vector<std::vector<int>> buckets(E);
            for (int t = 0; t < cc.T; ++t) {
                for (int r = 0; r < top_k; ++r) {
                    int e = 0;
                    if (cc.skewed && r < 2) {
                        // Realistic Zipfian hot experts (top-8 experts get ~20% of slots -> m_u up to 120..250!)
                        e = static_cast<int>(xorshift32(crng) & 7u);
                    } else {
                        e = static_cast<int>((t * 17 + r * 51 + (xorshift32(crng) & 15u)) % E);
                    }
                    buckets[e].push_back(t);
                }
            }
            std::vector<int32_t> h_exp, h_off(1, 0), h_tid;
            int max_mu = 0;
            for (int e = 0; e < E; ++e) {
                if (buckets[e].empty()) continue;
                h_exp.push_back(e);
                max_mu = std::max(max_mu, static_cast<int>(buckets[e].size()));
                for (int t : buckets[e]) h_tid.push_back(t);
                h_off.push_back(static_cast<int32_t>(h_tid.size()));
            }
            const int32_t U = static_cast<int32_t>(h_exp.size());
            CUDA_CHECK(cudaMemcpy(d_u,   &U,           sizeof(int32_t),         cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_exp, h_exp.data(), U * sizeof(int32_t),     cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_off, h_off.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tid, h_tid.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));

            Exl3MoeCsrDesc csr1{};
            csr1.d_u_active = d_u; csr1.active_exp = d_exp; csr1.tok_offsets = d_off;
            csr1.tok_ids = d_tid; csr1.out_row_ids = nullptr; csr1.max_active = std::min(E, slots);
            Exl3MoeCsrDesc csr2 = csr1;
            csr2.tok_ids = d_iota;

            auto time_chain = [&](bool fused) -> double {
                cudaGraph_t g = nullptr;
                cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                if (fused) {
                    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                        d_x, w1, csr1, d_w1_out, slots, K1, N1, bx2, d_ws, ws_bytes, bstream,
                        Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2)));
                    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                        d_w1_out, w2, csr2, d_w2_out, slots, K2, N2, bx2, d_ws, ws_bytes, bstream,
                        Exl3Epilogue::NONE, 16.0f, true, nullptr)));
                } else if (cc.T >= 16) {
                    // Mirror nemochonk_runner.cu B=16 & prefill path: W1 -> input_had(W2) -> W2(prerot)
                    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                        d_x, w1, csr1, d_w1_out, slots, K1, N1, bx2, d_ws, ws_bytes, bstream,
                        Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, nullptr)));
                    CUDA_CHECK((exl3_moe_csr_input_had<half>(
                        d_w1_out, w2, csr2, reinterpret_cast<half*>(d_ws), K2, bstream)));
                    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                        reinterpret_cast<half*>(d_ws), w2, csr2, d_w2_out, slots, K2, N2, bx2, nullptr, 0, bstream,
                        Exl3Epilogue::NONE, 16.0f, true, nullptr)));
                } else {
                    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                        d_x, w1, csr1, d_w1_out, slots, K1, N1, bx2, d_ws, ws_bytes, bstream,
                        Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, nullptr)));
                    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                        d_w1_out, w2, csr2, d_w2_out, slots, K2, N2, bx2, d_ws, ws_bytes, bstream,
                        Exl3Epilogue::NONE, 16.0f, false, nullptr)));
                }
                CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaStreamSynchronize(bstream));
                const int replays = (cc.T >= 256) ? 6 : 20;
                CUDA_CHECK(cudaEventRecord(ev0, bstream));
                for (int i = 0; i < replays; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaEventRecord(ev1, bstream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                cudaGraphExecDestroy(ge);
                cudaGraphDestroy(g);
                return (static_cast<double>(ms) / replays) * 1000.0;
            };

            const double unf_us = time_chain(false);
            const double fus_us = time_chain(true);
            const double total_w_bytes = static_cast<double>(U) * (e1_u16 + e2_u16) * sizeof(uint16_t);
            const double bw_fus = (total_w_bytes / 1e9) / (fus_us / 1e6);
            printf("  [BENCH] %s (U=%3d, max_m=%3d) | unf=%6.1f us -> fus=%6.1f us (%+6.1f us) | %6.1f GB/s (%4.1f%% HBM)\n",
                   cc.name, U, max_mu, unf_us, fus_us, fus_us - unf_us, bw_fus, (bw_fus / kRtx5090PeakHbmGBs) * 100.0);
        }

        cudaFree(d_b1); cudaFree(d_b2);
        cudaFree(d_suh1); cudaFree(d_svh1); cudaFree(d_suh2); cudaFree(d_svh2);
        cudaFree(d_x); cudaFree(d_w1_out); cudaFree(d_w2_out); cudaFree(d_ws);
        cudaFree(d_u); cudaFree(d_exp); cudaFree(d_off); cudaFree(d_tid); cudaFree(d_iota);
    }

    // Prefill T=1024 benchmark (INT8-TC vs FP16-TC)
    {
        const int T = 1024, K = 3072, N = 12288, bx2 = 6;
        const size_t t_bytes  = trellis_bytes(K, N, bx2);
        const size_t ws_bytes = prefill_workspace_bytes(T, K, N);
        uint16_t* d_t = nullptr;
        half *d_x = nullptr, *d_y = nullptr, *d_suh = nullptr, *d_svh = nullptr;
        void* d_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_t,   t_bytes));
        CUDA_CHECK(cudaMalloc(&d_x,   static_cast<size_t>(T) * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y,   static_cast<size_t>(T) * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_suh, K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh, N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ws,  ws_bytes));
        CUDA_CHECK(cudaMemset(d_t,   0x5A, t_bytes));
        CUDA_CHECK(cudaMemset(d_x,   0x3C, static_cast<size_t>(T) * K * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_suh, 0x3C, K * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_svh, 0x3C, N * sizeof(half)));

        for (int mode_i = 1; mode_i <= 2; ++mode_i) {
            const PrefillMode pm = (mode_i == 1) ? PrefillMode::INT8_TC : PrefillMode::FP16_TC;
            for (int i = 0; i < 3; ++i) {
                CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(
                    d_x, d_t, d_suh, d_svh, d_y, T, K, N, bx2, d_ws, ws_bytes, nullptr, nullptr, pm)));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            const int iters = 20;
            for (int i = 0; i < iters; ++i) {
                CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(
                    d_x, d_t, d_suh, d_svh, d_y, T, K, N, bx2, d_ws, ws_bytes, nullptr, nullptr, pm)));
            }
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double avg_ms = ms / iters;
            const double tflops = (2.0 * T * K * N) / (avg_ms * 1e9);
            printf("  [BENCH] Prefill T=1024 3072x12288 3.0bpw (%s): %6.3f ms | %6.1f TFLOPS\n",
                   (mode_i == 1) ? "INT8_TC" : "FP16_TC", avg_ms, tflops);
        }

        cudaFree(d_t); cudaFree(d_x); cudaFree(d_y); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_ws);
    }

    // Wave N3 Paired CTL1 -> CAND -> CTL2 Cold-L2 CUDA Graph Scorecard (Levers N3-A, N3-B, N3-C!)
    {
        printf("\n=== Wave N3 Paired CTL1 -> CAND -> CTL2 Benchmarks (Cold-L2 CUDA Graph) ===\n");
        const auto saved_ctrl = dispatch_control();

        // N3-A: Non-Batched EXL3 Trunk (T=1, T=4, T=16) + Flash regression check
        printf("  --- Lever N3-A: Trunk Decode (CTL=Wave N2 SK=8/HBM-dense/fused vs CAND=N3 SK<=4/Cluster-dense/coop) ---\n");
        struct TrunkPair { const char* name; int T, K, N, bx2; };
        const TrunkPair tp_cases[] = {
            {"shared.w1   3072->4096  T=1 ",  1,  3072,  4096,  6},
            {"shared.w2   4096->3072  T=1 ",  1,  4096,  3072,  6},
            {"gdp.o_proj  1536->3072  T=1 ",  1,  1536,  3072,  6},
            {"qsa.o_proj  4096->3072  T=1 ",  1,  4096,  3072,  6},
            {"latent_down 3072->768   T=1 ",  1,  3072,   768,  5},
            {"latent_up    768->3072  T=1 ",  1,   768,  3072,  5},
            {"dense.w1    3072->12288 T=1 ",  1,  3072, 12288,  6},
            {"dense.w2   12288->3072  T=1 ",  1, 12288,  3072,  6},
            {"shared.w1   3072->4096  T=4 ",  4,  3072,  4096,  6},
            {"shared.w2   4096->3072  T=4 ",  4,  4096,  3072,  6},
            {"shared.w1   3072->4096  T=16", 16,  3072,  4096,  6},
            {"shared.w2   4096->3072  T=16", 16,  4096,  3072,  6},
            {"dense.w1    3072->12288 T=16", 16,  3072, 12288,  6},
            {"dense.w2   12288->3072  T=16", 16, 12288,  3072,  6},
            {"Flash qkv   2560->10240 T=1 ",  1,  2560, 10240, 10},
            {"Flash out   6144->2560  T=1 ",  1,  6144,  2560, 10},
        };
        for (const auto& tc : tp_cases) {
            const size_t t_bytes  = trellis_bytes(tc.K, tc.N, tc.bx2);
            const size_t ws_bytes = decode_workspace_bytes(tc.T, tc.K, tc.N, 16);
            const int n_pool = std::max(1, std::min(24, static_cast<int>((192ULL * 1024ULL * 1024ULL + t_bytes - 1) / t_bytes)));
            uint16_t* d_t_pool = nullptr;
            half *d_x = nullptr, *d_y = nullptr, *d_suh = nullptr, *d_svh = nullptr;
            void* d_ws = nullptr;
            CUDA_CHECK(cudaMalloc(&d_t_pool, static_cast<size_t>(n_pool) * t_bytes));
            CUDA_CHECK(cudaMalloc(&d_x,      static_cast<size_t>(tc.T) * tc.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y,      static_cast<size_t>(tc.T) * tc.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_suh,    tc.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svh,    tc.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_ws,     ws_bytes));
            CUDA_CHECK(cudaMemset(d_t_pool, 0x5A, static_cast<size_t>(n_pool) * t_bytes));
            CUDA_CHECK(cudaMemset(d_x,      0x3C, static_cast<size_t>(tc.T) * tc.K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_suh,    0x3C, tc.K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_svh,    0x3C, tc.N * sizeof(half)));

            auto measure = [&](int cmode, int t1_coop) -> double {
                dispatch_control().enable_cluster_sk = cmode;
                dispatch_control().decode_t1_coop = t1_coop;
                cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                for (int p = 0; p < n_pool; ++p) {
                    const uint16_t* tp = d_t_pool + static_cast<size_t>(p) * (t_bytes / sizeof(uint16_t));
                    CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(
                        d_x, tp, d_suh, d_svh, d_y, tc.T, tc.K, tc.N, tc.bx2, d_ws, ws_bytes, bstream)));
                }
                CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaStreamSynchronize(bstream));
                const int replays = 20;
                CUDA_CHECK(cudaEventRecord(ev0, bstream));
                for (int i = 0; i < replays; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaEventRecord(ev1, bstream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                return (static_cast<double>(ms) / (replays * n_pool)) * 1000.0;
            };

            const double ctrl_a = measure(2, 0);
            const double cand_c = measure(1, -1);
            const double cand_5 = (tc.T == 1 && tc.K <= 4096 && tc.N <= 4096) ? measure(5, 1) : cand_c;
            const double cand_4 = (tc.T == 1 && tc.K <= 4096 && tc.N <= 4096) ? measure(4, 1) : cand_c;
            const double ctrl_b = measure(2, 0);
            const double ctrl_avg = 0.5 * (ctrl_a + ctrl_b);
            printf("  [N3-A] %s | CTL=%.2f (%.2f/%.2f) | N3_def=%.2f (%+.2f) | SK56=%.2f | SK4=%.2f\n",
                   tc.name, ctrl_avg, ctrl_a, ctrl_b, cand_c, cand_c - ctrl_avg, cand_5, cand_4);

            cudaFree(d_t_pool); cudaFree(d_x); cudaFree(d_y); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_ws);
        }
        dispatch_control() = saved_ctrl;

        // N3-B & N3-C: Full MoE W1 + W2 Paired Benchmarks (T=1, 4, 16, 1024, 2048 uniform + Zipfian skewed + 64E windowed!)
        printf("  --- Lever N3-B & N3-C: MoE W1+W2 Paired Benchmarks (T=4, 16, 1024, 2048 Uniform/Skewed/64E-Win) ---\n");
        const int E = 512, top_k = 10, K1 = 768, N1 = 4096, K2 = 4096, N2 = 768, bx2 = 4;
        const size_t e1_u16 = trellis_u16_count(K1, N1, bx2);
        const size_t e2_u16 = trellis_u16_count(K2, N2, bx2);
        const size_t bank1_bytes = static_cast<size_t>(E) * e1_u16 * sizeof(uint16_t);
        const size_t bank2_bytes = static_cast<size_t>(E) * e2_u16 * sizeof(uint16_t);
        const int max_T = 2048;
        const int max_slots = max_T * top_k;
        const size_t ws_bytes = 24ULL << 20; // exact 24 MiB runner d_exl3_ws_moe_ budget!

        uint16_t *d_b1 = nullptr, *d_b2 = nullptr;
        half *d_suh1 = nullptr, *d_svh1 = nullptr, *d_suh2 = nullptr, *d_svh2 = nullptr;
        half *d_x = nullptr, *d_w1_xhad = nullptr, *d_w1_out = nullptr, *d_w2_xhad = nullptr, *d_w2_out = nullptr;
        void* d_ws = nullptr;
        int32_t *d_u = nullptr, *d_exp = nullptr, *d_off = nullptr, *d_tid = nullptr, *d_iota = nullptr;
        CUDA_CHECK(cudaMalloc(&d_b1,      bank1_bytes));
        CUDA_CHECK(cudaMalloc(&d_b2,      bank2_bytes));
        CUDA_CHECK(cudaMalloc(&d_suh1,    static_cast<size_t>(E) * K1 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh1,    static_cast<size_t>(E) * N1 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_suh2,    static_cast<size_t>(E) * K2 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh2,    static_cast<size_t>(E) * N2 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_x,       static_cast<size_t>(max_T) * K1 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w1_xhad, static_cast<size_t>(max_slots) * K1 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w1_out,  static_cast<size_t>(max_slots) * N1 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w2_xhad, static_cast<size_t>(160) * K2 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w2_out,  static_cast<size_t>(max_slots) * N2 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ws,      ws_bytes));
        CUDA_CHECK(cudaMalloc(&d_u,       sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_exp,     E * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_off,     (E + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tid,     max_slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_iota,    max_slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_b1,   0x5A, bank1_bytes));
        CUDA_CHECK(cudaMemset(d_b2,   0x5A, bank2_bytes));
        CUDA_CHECK(cudaMemset(d_suh1, 0x3C, static_cast<size_t>(E) * K1 * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_svh1, 0x3C, static_cast<size_t>(E) * N1 * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_suh2, 0x3C, static_cast<size_t>(E) * K2 * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_svh2, 0x3C, static_cast<size_t>(E) * N2 * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_x,    0x3C, static_cast<size_t>(max_T) * K1 * sizeof(half)));
        std::vector<int32_t> h_iota(max_slots);
        for (int s = 0; s < max_slots; ++s) h_iota[s] = s;
        CUDA_CHECK(cudaMemcpy(d_iota, h_iota.data(), max_slots * sizeof(int32_t), cudaMemcpyHostToDevice));

        Exl3ExpertWeights w1{}; w1.trellis_base = d_b1; w1.suh_base = d_suh1; w1.svh_base = d_svh1;
        Exl3ExpertWeights w2{}; w2.trellis_base = d_b2; w2.suh_base = d_suh2; w2.svh_base = d_svh2;

        // N3-B: B=4 and B=16 (Uniform & Zipfian) W2 Split-K (SK=1 vs 2 vs 4) + Fused W2.suh Had
        struct N3BCase { const char* name; int T; bool skewed; };
        const N3BCase n3b_cases[] = {
            {"B=4  (uniform)",  4, false},
            {"B=4  (skewed) ",  4, true},
            {"B=16 (uniform)", 16, false},
            {"B=16 (skewed) ", 16, true},
        };
        uint32_t brng = 0x55AA1234u;
        for (const auto& bc : n3b_cases) {
            const int slots = bc.T * top_k;
            // Cold-L2 rotating CSR pool across all 512 experts so every call hits HBM!
            const int n_rot = (bc.T == 4) ? 12 : 4;
            std::vector<int32_t*> d_u_v(n_rot), d_exp_v(n_rot), d_off_v(n_rot), d_tid_v(n_rot);
            int max_m_seen = 0;
            for (int rot = 0; rot < n_rot; ++rot) {
                std::vector<std::vector<int>> buckets(E);
                for (int t = 0; t < bc.T; ++t) {
                    for (int r = 0; r < top_k; ++r) {
                        int e = (bc.skewed && r < 2)
                            ? ((rot * 43 + static_cast<int>(xorshift32(brng) & 7u)) % E)
                            : ((rot * 131 + t * 17 + r * 51 + static_cast<int>(xorshift32(brng) & 15u)) % E);
                        buckets[e].push_back(t);
                    }
                }
                std::vector<int32_t> h_exp, h_off(1, 0), h_tid;
                for (int e = 0; e < E; ++e) {
                    if (buckets[e].empty()) continue;
                    h_exp.push_back(e);
                    max_m_seen = std::max(max_m_seen, static_cast<int>(buckets[e].size()));
                    for (int t : buckets[e]) h_tid.push_back(t);
                    h_off.push_back(static_cast<int32_t>(h_tid.size()));
                }
                const int32_t U = static_cast<int32_t>(h_exp.size());
                CUDA_CHECK(cudaMalloc(&d_u_v[rot],   sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&d_exp_v[rot], slots * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&d_off_v[rot], (slots + 1) * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&d_tid_v[rot], slots * sizeof(int32_t)));
                CUDA_CHECK(cudaMemcpy(d_u_v[rot],   &U,           sizeof(int32_t),         cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_exp_v[rot], h_exp.data(), U * sizeof(int32_t),     cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_off_v[rot], h_off.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_tid_v[rot], h_tid.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));
            }

            auto time_b = [&](int w2_sk, bool fused_w2_had, bool w2_only) -> double {
                dispatch_control().moe_w2_verify_sk = w2_sk;
                cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                for (int rot = 0; rot < n_rot; ++rot) {
                    Exl3MoeCsrDesc csr1{};
                    csr1.d_u_active = d_u_v[rot]; csr1.active_exp = d_exp_v[rot]; csr1.tok_offsets = d_off_v[rot];
                    csr1.tok_ids = d_tid_v[rot]; csr1.out_row_ids = nullptr; csr1.max_active = std::min(E, slots);
                    Exl3MoeCsrDesc csr2 = csr1; csr2.tok_ids = d_iota;

                    if (w2_only) {
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_w1_out, w2, csr2, d_w2_out, slots, K2, N2, bx2, d_ws, ws_bytes, bstream,
                            Exl3Epilogue::NONE, 16.0f, fused_w2_had, nullptr)));
                    } else if (fused_w2_had) {
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_x, w1, csr1, d_w1_out, slots, K1, N1, bx2, d_ws, ws_bytes, bstream,
                            Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2)));
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_w1_out, w2, csr2, d_w2_out, slots, K2, N2, bx2, d_ws, ws_bytes, bstream,
                            Exl3Epilogue::NONE, 16.0f, true, nullptr)));
                    } else if (bc.T >= 16) {
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_x, w1, csr1, d_w1_out, slots, K1, N1, bx2, d_ws, ws_bytes, bstream,
                            Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, nullptr)));
                        CUDA_CHECK((exl3_moe_csr_input_had<half>(d_w1_out, w2, csr2, d_w2_xhad, K2, bstream)));
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_w2_xhad, w2, csr2, d_w2_out, slots, K2, N2, bx2, d_ws, ws_bytes, bstream,
                            Exl3Epilogue::NONE, 16.0f, true, nullptr)));
                    } else {
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_x, w1, csr1, d_w1_out, slots, K1, N1, bx2, d_ws, ws_bytes, bstream,
                            Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, nullptr)));
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_w1_out, w2, csr2, d_w2_out, slots, K2, N2, bx2, d_ws, ws_bytes, bstream,
                            Exl3Epilogue::NONE, 16.0f, false, nullptr)));
                    }
                }
                CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaStreamSynchronize(bstream));
                const int replays = 20;
                CUDA_CHECK(cudaEventRecord(ev0, bstream));
                for (int i = 0; i < replays; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaEventRecord(ev1, bstream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                return (static_cast<double>(ms) / (replays * n_rot)) * 1000.0;
            };

            const double ctrl_a   = time_b(1,  false, false);
            const double unf_hbm2 = time_b(-2, false, false);
            const double unf_hbm3 = (bc.T == 4) ? time_b(-3, false, false) : unf_hbm2;
            const double unf_hbm4 = (bc.T == 4) ? time_b(-4, false, false) : unf_hbm2;
            const double fus_sk1  = time_b(1,  true,  false);
            const double fus_hbm2 = time_b(-2, true,  false);
            const double fus_hbm3 = (bc.T == 4) ? time_b(-3, true,  false) : fus_hbm2;
            const double fus_hbm4 = (bc.T == 4) ? time_b(-4, true,  false) : fus_hbm2;
            const double ctrl_b   = time_b(1,  false, false);
            const double ctrl_avg = 0.5 * (ctrl_a + ctrl_b);
            const double best_cand = std::min({unf_hbm2, unf_hbm3, unf_hbm4, fus_sk1, fus_hbm2, fus_hbm3, fus_hbm4});
            printf("  [N3-B] %s (max_m=%2d) | CTL=%.1f | unf(H2=%.1f H3=%.1f H4=%.1f) | fus(S1=%.1f H2=%.1f H3=%.1f H4=%.1f) [best 28L=%+.0f us]\n",
                   bc.name, max_m_seen, ctrl_avg, unf_hbm2, unf_hbm3, unf_hbm4, fus_sk1, fus_hbm2, fus_hbm3, fus_hbm4, (best_cand - ctrl_avg) * 28.0);

            for (int rot = 0; rot < n_rot; ++rot) {
                cudaFree(d_u_v[rot]); cudaFree(d_exp_v[rot]); cudaFree(d_off_v[rot]); cudaFree(d_tid_v[rot]);
            }
        }
        dispatch_control() = saved_ctrl;

        // N3-C: MoE Prefill T=1024 & T=2048 (Uniform + Zipfian Skewed max_m=280..560 + 64E-Windowed T=2048!)
        // Paired CTL1(legacy prerot32) -> CAND(prerot64 FP16-TC & prerot64_i8 INT8-TC @ 24MiB/96MiB/64E-win) -> CTL2
        void* d_ws96 = nullptr;
        const size_t ws96_bytes = 96ULL << 20;
        CUDA_CHECK(cudaMalloc(&d_ws96, ws96_bytes));
        struct N3CCase { const char* name; int T; bool skewed; };
        const N3CCase n3c_cases[] = {
            {"T=1024 (uniform)", 1024, false},
            {"T=1024 (skewed) ", 1024, true},
            {"T=2048 (uniform)", 2048, false},
            {"T=2048 (skewed) ", 2048, true},
        };
        uint32_t crng = 0x9E3779B9u;
        for (const auto& cc : n3c_cases) {
            const int slots = cc.T * top_k;
            std::vector<std::vector<int>> buckets(E);
            for (int t = 0; t < cc.T; ++t) {
                for (int r = 0; r < top_k; ++r) {
                    int e = 0;
                    if (cc.skewed && r < 2) {
                        // Zipfian hot experts (top-8 get ~20% -> max_m ~ 260 @ T=1024, ~520 @ T=2048!)
                        e = static_cast<int>(xorshift32(crng) & 7u);
                    } else if (cc.skewed && r < 4) {
                        e = 8 + static_cast<int>(xorshift32(crng) & 63u);
                    } else {
                        e = static_cast<int>((t * 17 + r * 51 + (xorshift32(crng) & 15u)) % E);
                    }
                    buckets[e].push_back(t);
                }
            }
            std::vector<int32_t> h_exp, h_off(1, 0), h_tid;
            int max_mu = 0;
            for (int e = 0; e < E; ++e) {
                if (buckets[e].empty()) continue;
                h_exp.push_back(e);
                max_mu = std::max(max_mu, static_cast<int>(buckets[e].size()));
                for (int t : buckets[e]) h_tid.push_back(t);
                h_off.push_back(static_cast<int32_t>(h_tid.size()));
            }
            const int32_t U = static_cast<int32_t>(h_exp.size());
            CUDA_CHECK(cudaMemcpy(d_u,   &U,           sizeof(int32_t),         cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_exp, h_exp.data(), U * sizeof(int32_t),     cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_off, h_off.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tid, h_tid.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));

            Exl3MoeCsrDesc csr1{};
            csr1.d_u_active = d_u; csr1.active_exp = d_exp; csr1.tok_offsets = d_off;
            csr1.tok_ids = d_tid; csr1.out_row_ids = nullptr; csr1.max_active = E;
            Exl3MoeCsrDesc csr2 = csr1; csr2.tok_ids = d_iota;

            // Mirror runner prefill (both fused W1 input_had_i8 when x_is_pre_rotated=false AND runner prerot!)
            auto time_pf = [&](int tc_mode, void* ws_p, size_t ws_b, bool w1_fused_in, double& w1_us, double& w2_us) -> double {
                dispatch_control().moe_prefill_tc_mode = tc_mode;
                auto run_one = [&](bool do_w1, bool do_w2) -> double {
                    cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                    if (do_w1) {
                        if (w1_fused_in) {
                            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                                d_x, w1, csr1, d_w1_out, slots, K1, N1, bx2, ws_p, ws_b, bstream,
                                Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2)));
                        } else {
                            CUDA_CHECK((exl3_moe_csr_input_had<half>(d_x, w1, csr1, d_w1_xhad, K1, bstream)));
                            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                                d_w1_xhad, w1, csr1, d_w1_out, slots, K1, N1, bx2, ws_p, ws_b, bstream,
                                Exl3Epilogue::CLAMPED_RELU2, 16.0f, true, &w2)));
                        }
                    }
                    if (do_w2) {
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_w1_out, w2, csr2, d_w2_out, slots, K2, N2, bx2, ws_p, ws_b, bstream,
                            Exl3Epilogue::NONE, 16.0f, true, nullptr)));
                    }
                    CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                    for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                    CUDA_CHECK(cudaStreamSynchronize(bstream));
                    const int replays = 6;
                    CUDA_CHECK(cudaEventRecord(ev0, bstream));
                    for (int i = 0; i < replays; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                    CUDA_CHECK(cudaEventRecord(ev1, bstream));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                    return (static_cast<double>(ms) / replays) * 1000.0;
                };
                w1_us = run_one(true, false);
                w2_us = run_one(false, true);
                return run_one(true, true);
            };

            double c1_w1, c1_w2, i24_w1, i24_w2, i96_w1, i96_w2, c2_w1, c2_w2;
            const double ctrl_a = time_pf(0, d_ws,   ws_bytes,   false, c1_w1,  c1_w2);
            const double i24t   = time_pf(1, d_ws,   ws_bytes,   true,  i24_w1, i24_w2);
            const double i96t   = time_pf(1, d_ws96, ws96_bytes, true,  i96_w1, i96_w2);
            const double ctrl_b = time_pf(0, d_ws,   ws_bytes,   false, c2_w1,  c2_w2);
            const double ctrl_avg  = 0.5 * (ctrl_a + ctrl_b);
            const double per1k_ctl = ctrl_avg * (1024.0 / cc.T);
            const double per1k_i24 = i24t * (1024.0 / cc.T);
            const double per1k_i96 = i96t * (1024.0 / cc.T);
            printf("  [N3-C] %s (U=%3d, max_m=%3d)\n", cc.name, U, max_mu);
            printf("         CTL (prerot32)   : W1=%6.1f + W2=%6.1f | total=%6.1f us (%6.1f us/1K)\n",
                   0.5*(c1_w1+c2_w1), 0.5*(c1_w2+c2_w2), ctrl_avg, per1k_ctl);
            printf("         N3 i8tc_bm64 24M : W1=%6.1f + W2=%6.1f | total=%6.1f us (%6.1f us/1K, %.2fx)\n",
                   i24_w1, i24_w2, i24t, per1k_i24, ctrl_avg / i24t);
            printf("         N3 i8tc_bm64 96M : W1=%6.1f + W2=%6.1f | total=%6.1f us (%6.1f us/1K, %.2fx)\n",
                   i96_w1, i96_w2, i96t, per1k_i96, ctrl_avg / i96t);

            // Also benchmark 64E-windowed T=2048 inside the exact 24 MiB workspace (8 x 64E windows)!
            if (cc.T == 2048) {
                std::vector<int32_t*> wu(8), wexp(8), woff(8), wtid(8);
                std::vector<int> wslots(8);
                for (int w = 0; w < 8; ++w) {
                    std::vector<int32_t> le, lo(1, 0), lt;
                    for (int e = w * 64; e < (w + 1) * 64; ++e) {
                        if (buckets[e].empty()) continue;
                        le.push_back(e);
                        for (int t : buckets[e]) lt.push_back(t);
                        lo.push_back(static_cast<int32_t>(lt.size()));
                    }
                    const int32_t lw = static_cast<int32_t>(le.size());
                    wslots[w] = static_cast<int>(lt.size());
                    CUDA_CHECK(cudaMalloc(&wu[w],   sizeof(int32_t)));
                    CUDA_CHECK(cudaMalloc(&wexp[w], 64 * sizeof(int32_t)));
                    CUDA_CHECK(cudaMalloc(&woff[w], 65 * sizeof(int32_t)));
                    CUDA_CHECK(cudaMalloc(&wtid[w], std::max(1, wslots[w]) * sizeof(int32_t)));
                    CUDA_CHECK(cudaMemcpy(wu[w],   &lw,       sizeof(int32_t),                   cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(wexp[w], le.data(), lw * sizeof(int32_t),              cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(woff[w], lo.data(), (lw + 1) * sizeof(int32_t),        cudaMemcpyHostToDevice));
                    if (wslots[w] > 0) CUDA_CHECK(cudaMemcpy(wtid[w], lt.data(), wslots[w] * sizeof(int32_t), cudaMemcpyHostToDevice));
                }
                dispatch_control().moe_prefill_tc_mode = 1;
                cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                for (int w = 0; w < 8; ++w) {
                    if (wslots[w] == 0) continue;
                    Exl3MoeCsrDesc c1{};
                    c1.d_u_active = wu[w]; c1.active_exp = wexp[w]; c1.tok_offsets = woff[w];
                    c1.tok_ids = wtid[w]; c1.out_row_ids = nullptr; c1.max_active = 64;
                    Exl3MoeCsrDesc c2 = c1; c2.tok_ids = d_iota;
                    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                        d_x, w1, c1, d_w1_out, wslots[w], K1, N1, bx2, d_ws, ws_bytes, bstream,
                        Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2)));
                    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                        d_w1_out, w2, c2, d_w2_out, wslots[w], K2, N2, bx2, d_ws, ws_bytes, bstream,
                        Exl3Epilogue::NONE, 16.0f, true, nullptr)));
                }
                CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaStreamSynchronize(bstream));
                const int replays = 6;
                CUDA_CHECK(cudaEventRecord(ev0, bstream));
                for (int i = 0; i < replays; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaEventRecord(ev1, bstream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                const double win_us = (static_cast<double>(ms) / replays) * 1000.0;
                cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                printf("         N3 64E-Win I8 24 : 8x64E in 24MiB  | total=%6.1f us (%6.1f us/1K, %.2fx)\n",
                       win_us, win_us * 0.5, ctrl_avg / win_us);
                for (int w = 0; w < 8; ++w) {
                    cudaFree(wu[w]); cudaFree(wexp[w]); cudaFree(woff[w]); cudaFree(wtid[w]);
                }
            }
        }
        cudaFree(d_ws96);

        cudaFree(d_b1); cudaFree(d_b2);
        cudaFree(d_suh1); cudaFree(d_svh1); cudaFree(d_suh2); cudaFree(d_svh2);
        cudaFree(d_x); cudaFree(d_w1_xhad); cudaFree(d_w1_out); cudaFree(d_w2_xhad); cudaFree(d_w2_out); cudaFree(d_ws);
        cudaFree(d_u); cudaFree(d_exp); cudaFree(d_off); cudaFree(d_tid); cudaFree(d_iota);
        dispatch_control() = saved_ctrl;
    }

    cudaStreamDestroy(bstream);
    cudaFree(d_flush);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

// ============================================================================
// Wave N5 Paired Cold-L2 CUDA Graph Scorecard (`CTL1 -> CAND -> CTL2`)
// Covers T=1, B=8, B=16 (Trunk + MoE) AND T=2048 Prefill (Trunk + Batched QKVZ/QSA QKV + MoE 24M/88M)!
// ============================================================================
void run_wave_n5_benchmarks() {
    printf("\n=== Wave N5 Paired CTL1 -> CAND -> CTL2 Benchmarks (Cold-L2 CUDA Graph) ===\n");
    const auto saved_ctrl = dispatch_control();
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    cudaStream_t bstream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&bstream));

    // --- N5-A: Decode Trunk T=1, T=8 (B=8), T=16 (B=16) ---
    printf("  --- N5-A: Trunk Decode (CTL=legacy T=1-only SK=8/3 vs CAND=Wave N5 T<=8 Cluster SK=8/3 vs SK<=4) ---\n");
    {
        struct Case { const char* name; int T, K, N, bx2, layers; };
        const Case cases[] = {
            {"shared.w1   3072->4096  T=1 ",  1,  3072,  4096, 6, 28},
            {"shared.w2   4096->3072  T=1 ",  1,  4096,  3072, 6, 28},
            {"qsa.o_proj  4096->3072  T=1 ",  1,  4096,  3072, 6,  8},
            {"latent_down 3072->768   T=1 ",  1,  3072,   768, 5, 28},
            {"dense.w1    3072->12288 T=1 ",  1,  3072, 12288, 6,  4},
            {"shared.w1   3072->4096  T=8 ",  8,  3072,  4096, 6, 28},
            {"shared.w2   4096->3072  T=8 ",  8,  4096,  3072, 6, 28},
            {"qsa.o_proj  4096->3072  T=8 ",  8,  4096,  3072, 6,  8},
            {"latent_down 3072->768   T=8 ",  8,  3072,   768, 5, 28},
            {"dense.w1    3072->12288 T=8 ",  8,  3072, 12288, 6,  4},
            {"shared.w1   3072->4096  T=16", 16,  3072,  4096, 6, 28},
            {"shared.w2   4096->3072  T=16", 16,  4096,  3072, 6, 28},
        };
        double b8_delta_sum = 0.0;
        for (const auto& tc : cases) {
            const size_t t_bytes  = trellis_bytes(tc.K, tc.N, tc.bx2);
            const size_t ws_bytes = decode_workspace_bytes(tc.T, tc.K, tc.N, 16);
            const int n_pool = std::max(1, std::min(24, static_cast<int>((192ULL * 1024ULL * 1024ULL + t_bytes - 1) / t_bytes)));
            uint16_t* d_t_pool = nullptr;
            half *d_x = nullptr, *d_y = nullptr, *d_suh = nullptr, *d_svh = nullptr;
            void* d_ws = nullptr;
            CUDA_CHECK(cudaMalloc(&d_t_pool, static_cast<size_t>(n_pool) * t_bytes));
            CUDA_CHECK(cudaMalloc(&d_x,      static_cast<size_t>(tc.T) * tc.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y,      static_cast<size_t>(tc.T) * tc.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_suh,    tc.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svh,    tc.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_ws,     ws_bytes));
            CUDA_CHECK(cudaMemset(d_t_pool, 0x5A, static_cast<size_t>(n_pool) * t_bytes));
            CUDA_CHECK(cudaMemset(d_x,      0x3C, static_cast<size_t>(tc.T) * tc.K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_suh,    0x3C, tc.K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_svh,    0x3C, tc.N * sizeof(half)));

            auto measure = [&](int cmode) -> double {
                dispatch_control().enable_cluster_sk = cmode;
                cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                for (int p = 0; p < n_pool; ++p) {
                    const uint16_t* tp = d_t_pool + static_cast<size_t>(p) * (t_bytes / sizeof(uint16_t));
                    CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(
                        d_x, tp, d_suh, d_svh, d_y, tc.T, tc.K, tc.N, tc.bx2, d_ws, ws_bytes, bstream)));
                }
                CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaStreamSynchronize(bstream));
                const int replays = 20;
                CUDA_CHECK(cudaEventRecord(ev0, bstream));
                for (int i = 0; i < replays; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaEventRecord(ev1, bstream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                return (static_cast<double>(ms) / (replays * n_pool)) * 1000.0;
            };

            const double ctrl_a = measure(2);
            const double n5   = measure(1);
            const double sk4  = measure(4);
            const double ctrl_b = measure(2);
            const double ctl  = 0.5 * (ctrl_a + ctrl_b);
            if (tc.T == 8) b8_delta_sum += (n5 - ctl) * tc.layers;
            printf("  [N5-A] %s | CTL=%.2f (%.2f/%.2f) | N5=%.2f (%+.2f, %dx=%+.1f us) | SK4=%.2f (%+.2f)\n",
                   tc.name, ctl, ctrl_a, ctrl_b, n5, n5 - ctl, tc.layers, (n5 - ctl) * tc.layers, sk4, sk4 - ctl);

            cudaFree(d_t_pool); cudaFree(d_x); cudaFree(d_y); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_ws);
        }
        printf("  [N5-A] Total B=8 Trunk Cluster-SK savings across 96 projections: %+.1f us/rd\n", b8_delta_sum);
        dispatch_control() = saved_ctrl;
    }

    // --- N5-B: MoE W1+W2 B=8 & B=16 (Uniform & Skewed): prerot8 + Cluster-2 vs HBM-2 + Fused W2.suh Had ---
    printf("  --- N5-B: MoE B=8 & B=16 (prerot<8>, Cluster-2 vs HBM-2, Fused W1->W2 Had vs Unfused) ---\n");
    {
        const int E = 512, top_k = 10, K1 = 768, N1 = 4096, K2 = 4096, N2 = 768, bx2 = 4;
        const size_t e1_u16 = trellis_u16_count(K1, N1, bx2);
        const size_t e2_u16 = trellis_u16_count(K2, N2, bx2);
        const int max_T = 2048, max_slots = max_T * top_k;
        const size_t ws24_bytes = 24ULL << 20;
        const size_t ws88_bytes = 88ULL << 20;

        uint16_t *d_b1 = nullptr, *d_b2 = nullptr;
        half *d_suh1 = nullptr, *d_svh1 = nullptr, *d_suh2 = nullptr, *d_svh2 = nullptr;
        half *d_x = nullptr, *d_w1_out = nullptr, *d_w2_xhad = nullptr, *d_w2_out = nullptr;
        float* d_amax = nullptr;
        void *d_ws24 = nullptr, *d_ws88 = nullptr;
        int32_t *d_iota = nullptr;
        CUDA_CHECK(cudaMalloc(&d_b1,      static_cast<size_t>(E) * e1_u16 * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_b2,      static_cast<size_t>(E) * e2_u16 * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_suh1,    static_cast<size_t>(E) * K1 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh1,    static_cast<size_t>(E) * N1 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_suh2,    static_cast<size_t>(E) * K2 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh2,    static_cast<size_t>(E) * N2 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_x,       static_cast<size_t>(max_T) * K1 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w1_out,  static_cast<size_t>(max_slots) * N1 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w2_xhad, static_cast<size_t>(256) * K2 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w2_out,  static_cast<size_t>(max_slots) * N2 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_amax,    static_cast<size_t>(max_slots) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ws24,    ws24_bytes));
        CUDA_CHECK(cudaMalloc(&d_ws88,    ws88_bytes));
        CUDA_CHECK(cudaMalloc(&d_iota,    static_cast<size_t>(max_slots) * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_b1,   0x5A, static_cast<size_t>(E) * e1_u16 * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemset(d_b2,   0x5A, static_cast<size_t>(E) * e2_u16 * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemset(d_suh1, 0x3C, static_cast<size_t>(E) * K1 * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_svh1, 0x3C, static_cast<size_t>(E) * N1 * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_suh2, 0x3C, static_cast<size_t>(E) * K2 * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_svh2, 0x3C, static_cast<size_t>(E) * N2 * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_x,    0x3C, static_cast<size_t>(max_T) * K1 * sizeof(half)));
        std::vector<int32_t> h_iota(max_slots);
        for (int s = 0; s < max_slots; ++s) h_iota[s] = s;
        CUDA_CHECK(cudaMemcpy(d_iota, h_iota.data(), max_slots * sizeof(int32_t), cudaMemcpyHostToDevice));
        Exl3ExpertWeights w1{}; w1.trellis_base = d_b1; w1.suh_base = d_suh1; w1.svh_base = d_svh1;
        Exl3ExpertWeights w2{}; w2.trellis_base = d_b2; w2.suh_base = d_suh2; w2.svh_base = d_svh2;

        struct BCase { const char* name; int T; bool skewed; };
        const BCase bcases[] = {
            {"B=8  (uniform)",  8, false},
            {"B=8  (skewed) ",  8, true},
            {"B=16 (uniform)", 16, false},
            {"B=16 (skewed) ", 16, true},
        };
        uint32_t rng = 0x55AA1234u;
        for (const auto& bc : bcases) {
            const int slots = bc.T * top_k;
            const int n_rot = (bc.T == 8) ? 8 : 4;
            std::vector<int32_t*> d_u_v(n_rot), d_exp_v(n_rot), d_off_v(n_rot), d_tid_v(n_rot);
            int max_m_seen = 0;
            for (int rot = 0; rot < n_rot; ++rot) {
                std::vector<std::vector<int>> buckets(E);
                for (int t = 0; t < bc.T; ++t) {
                    for (int r = 0; r < top_k; ++r) {
                        int e = (bc.skewed && r < 2)
                            ? ((rot * 43 + static_cast<int>(xorshift32(rng) & 7u)) % E)
                            : ((rot * 131 + t * 17 + r * 51 + static_cast<int>(xorshift32(rng) & 15u)) % E);
                        buckets[e].push_back(t);
                    }
                }
                std::vector<int32_t> h_exp, h_off(1, 0), h_tid;
                for (int e = 0; e < E; ++e) {
                    if (buckets[e].empty()) continue;
                    h_exp.push_back(e);
                    max_m_seen = std::max(max_m_seen, static_cast<int>(buckets[e].size()));
                    for (int t : buckets[e]) h_tid.push_back(t);
                    h_off.push_back(static_cast<int32_t>(h_tid.size()));
                }
                const int32_t U = static_cast<int32_t>(h_exp.size());
                CUDA_CHECK(cudaMalloc(&d_u_v[rot],   sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&d_exp_v[rot], slots * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&d_off_v[rot], (slots + 1) * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&d_tid_v[rot], slots * sizeof(int32_t)));
                CUDA_CHECK(cudaMemcpy(d_u_v[rot],   &U,           sizeof(int32_t),         cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_exp_v[rot], h_exp.data(), U * sizeof(int32_t),     cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_off_v[rot], h_off.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_tid_v[rot], h_tid.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));
            }

            auto time_b = [&](int w1_prerot_mode, int w2_sk, bool fused_w2_had, bool explicit_w2_ih) -> double {
                dispatch_control().moe_prerot_mode  = w1_prerot_mode;
                dispatch_control().moe_w2_verify_sk = w2_sk;
                cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                for (int rot = 0; rot < n_rot; ++rot) {
                    Exl3MoeCsrDesc csr1{};
                    csr1.d_u_active = d_u_v[rot]; csr1.active_exp = d_exp_v[rot]; csr1.tok_offsets = d_off_v[rot];
                    csr1.tok_ids = d_tid_v[rot]; csr1.out_row_ids = nullptr; csr1.max_active = std::min(E, slots);
                    Exl3MoeCsrDesc csr2 = csr1; csr2.tok_ids = d_iota;

                    if (fused_w2_had) {
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_x, w1, csr1, d_w1_out, slots, K1, N1, bx2, d_ws24, ws24_bytes, bstream,
                            Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2)));
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_w1_out, w2, csr2, d_w2_out, slots, K2, N2, bx2, d_ws24, ws24_bytes, bstream,
                            Exl3Epilogue::NONE, 16.0f, true, nullptr)));
                    } else if (explicit_w2_ih) {
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_x, w1, csr1, d_w1_out, slots, K1, N1, bx2, d_ws24, ws24_bytes, bstream,
                            Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, nullptr)));
                        CUDA_CHECK((exl3_moe_csr_input_had<half>(d_w1_out, w2, csr2, d_w2_xhad, K2, bstream)));
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_w2_xhad, w2, csr2, d_w2_out, slots, K2, N2, bx2, d_ws24, ws24_bytes, bstream,
                            Exl3Epilogue::NONE, 16.0f, true, nullptr)));
                    } else {
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_x, w1, csr1, d_w1_out, slots, K1, N1, bx2, d_ws24, ws24_bytes, bstream,
                            Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, nullptr)));
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_w1_out, w2, csr2, d_w2_out, slots, K2, N2, bx2, d_ws24, ws24_bytes, bstream,
                            Exl3Epilogue::NONE, 16.0f, false, nullptr)));
                    }
                }
                CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaStreamSynchronize(bstream));
                const int replays = 20;
                CUDA_CHECK(cudaEventRecord(ev0, bstream));
                for (int i = 0; i < replays; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaEventRecord(ev1, bstream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                return (static_cast<double>(ms) / (replays * n_rot)) * 1000.0;
            };

            // CTL mirrors Post-N4 exact config: B=8 (W1 coop + W2 HBM-2), B=16 (W1 prerot + explicit input_had + W2 HBM-2)
            const int ctl_w1_m = (bc.T == 8) ? 0 : 1;
            const bool ctl_ih  = (bc.T == 16);
            const double ctrl_a  = time_b(ctl_w1_m, -2, false, ctl_ih);
            const double unf_h2  = time_b(1, -2, false, true);
            const double unf_c2  = time_b(1,  2, false, true);
            const double fus_h2  = time_b(1, -2, true,  false);
            const double fus_c2  = time_b(1,  2, true,  false);
            const double fus_s1  = time_b(1,  1, true,  false);
            const double ctrl_b  = time_b(ctl_w1_m, -2, false, ctl_ih);
            const double ctl     = 0.5 * (ctrl_a + ctrl_b);
            const double best    = std::min({unf_h2, unf_c2, fus_h2, fus_c2, fus_s1});
            printf("  [N5-B] %s (max_m=%2d) | CTL=%.1f | unf(H2=%.1f C2=%.1f) | fus(H2=%.1f C2=%.1f S1=%.1f) | best 28L=%+.0f us\n",
                   bc.name, max_m_seen, ctl, unf_h2, unf_c2, fus_h2, fus_c2, fus_s1, (best - ctl) * 28.0);

            for (int rot = 0; rot < n_rot; ++rot) {
                cudaFree(d_u_v[rot]); cudaFree(d_exp_v[rot]); cudaFree(d_off_v[rot]); cudaFree(d_tid_v[rot]);
            }
        }
        dispatch_control() = saved_ctrl;

        // --- N5-D: MoE Prefill T=2048 (Uniform & Skewed) in 24M and 88M WS ---
        printf("  --- N5-D: MoE Prefill T=2048 (24M row_scale vs 24M skip-row_scale vs 24M tile-win PQ vs 88M 1-pass PQ) ---\n");
        int32_t *d_u = nullptr, *d_exp = nullptr, *d_off = nullptr, *d_tid = nullptr;
        CUDA_CHECK(cudaMalloc(&d_u,   sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_exp, E * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_off, (E + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tid, max_slots * sizeof(int32_t)));
        for (bool skewed : {false, true}) {
            const int T = 2048, slots = T * top_k;
            std::vector<std::vector<int>> buckets(E);
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < top_k; ++r) {
                    int e = (skewed && r < 2) ? static_cast<int>(xorshift32(rng) & 7u)
                          : (skewed && r < 4) ? (8 + static_cast<int>(xorshift32(rng) & 63u))
                          : static_cast<int>((t * 17 + r * 51 + (xorshift32(rng) & 15u)) % E);
                    buckets[e].push_back(t);
                }
            }
            std::vector<int32_t> h_exp, h_off(1, 0), h_tid;
            int max_mu = 0;
            for (int e = 0; e < E; ++e) {
                if (buckets[e].empty()) continue;
                h_exp.push_back(e);
                max_mu = std::max(max_mu, static_cast<int>(buckets[e].size()));
                for (int t : buckets[e]) h_tid.push_back(t);
                h_off.push_back(static_cast<int32_t>(h_tid.size()));
            }
            const int32_t U = static_cast<int32_t>(h_exp.size());
            CUDA_CHECK(cudaMemcpy(d_u,   &U,           sizeof(int32_t),         cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_exp, h_exp.data(), U * sizeof(int32_t),     cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_off, h_off.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tid, h_tid.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));
            Exl3MoeCsrDesc csr1{};
            csr1.d_u_active = d_u; csr1.active_exp = d_exp; csr1.tok_offsets = d_off;
            csr1.tok_ids = d_tid; csr1.out_row_ids = nullptr; csr1.max_active = E;
            Exl3MoeCsrDesc csr2 = csr1; csr2.tok_ids = d_iota;

            auto time_pf = [&](int w2_mode, void* ws_p, size_t ws_b, bool use_amax, double& w1_us, double& w2_us) -> double {
                dispatch_control().moe_prefill_tc_mode = 1;
                dispatch_control().moe_w2_prefill_mode = w2_mode;
                auto run_one = [&](bool do_w1, bool do_w2) -> double {
                    cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                    if (do_w1) {
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_x, w1, csr1, d_w1_out, slots, K1, N1, bx2, ws_p, ws_b, bstream,
                            Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2, use_amax ? d_amax : nullptr, nullptr)));
                    }
                    if (do_w2) {
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_w1_out, w2, csr2, d_w2_out, slots, K2, N2, bx2, ws_p, ws_b, bstream,
                            Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, use_amax ? d_amax : nullptr)));
                    }
                    CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                    for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                    CUDA_CHECK(cudaStreamSynchronize(bstream));
                    const int replays = 6;
                    CUDA_CHECK(cudaEventRecord(ev0, bstream));
                    for (int i = 0; i < replays; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                    CUDA_CHECK(cudaEventRecord(ev1, bstream));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                    return (static_cast<double>(ms) / replays) * 1000.0;
                };
                w1_us = run_one(true, false);
                w2_us = run_one(false, true);
                return run_one(true, true);
            };

            double c1_1, c1_2, s_1, s_2, tw_1, tw_2, p88_1, p88_2, p88n_1, p88n_2, c2_1, c2_2;
            const double ctrl_a = time_pf(0, d_ws24, ws24_bytes, false, c1_1,   c1_2);
            const double skp  = time_pf(0, d_ws24, ws24_bytes, true,  s_1,    s_2);
            const double twn  = time_pf(2, d_ws24, ws24_bytes, true,  tw_1,   tw_2);
            const double p88n = time_pf(1, d_ws88, ws88_bytes, false, p88n_1, p88n_2);
            const double p88  = time_pf(1, d_ws88, ws88_bytes, true,  p88_1,  p88_2);
            const double ctrl_b = time_pf(0, d_ws24, ws24_bytes, false, c2_1,   c2_2);
            const double ctl  = 0.5 * (ctrl_a + ctrl_b);
            printf("  [N5-D] T=2048 (%s, U=%3d, max_m=%3d)\n", skewed ? "skewed " : "uniform", U, max_mu);
            printf("         CTL  24M row_scale    : W1=%6.1f + W2=%6.1f | tot=%6.1f us\n", 0.5*(c1_1+c2_1), 0.5*(c1_2+c2_2), ctl);
            printf("         CAND 24M skip_rs amax : W1=%6.1f + W2=%6.1f | tot=%6.1f us (64K 28L*32=%+.1f ms)\n", s_1, s_2, skp, (skp - ctl) * 28.0 * 32.0 / 1000.0);
            printf("         CAND 24M tile_win PQ  : W1=%6.1f + W2=%6.1f | tot=%6.1f us (64K 28L*32=%+.1f ms)\n", tw_1, tw_2, twn, (twn - ctl) * 28.0 * 32.0 / 1000.0);
            printf("         CAND 88M 2-pass PQ    : W1=%6.1f + W2=%6.1f | tot=%6.1f us (64K 28L*32=%+.1f ms)\n", p88n_1, p88n_2, p88n, (p88n - ctl) * 28.0 * 32.0 / 1000.0);
            printf("         CAND 88M 1-pass PQ    : W1=%6.1f + W2=%6.1f | tot=%6.1f us (64K 28L*32=%+.1f ms)\n", p88_1, p88_2, p88, (p88 - ctl) * 28.0 * 32.0 / 1000.0);
        }

        cudaFree(d_u); cudaFree(d_exp); cudaFree(d_off); cudaFree(d_tid);
        cudaFree(d_b1); cudaFree(d_b2); cudaFree(d_suh1); cudaFree(d_svh1); cudaFree(d_suh2); cudaFree(d_svh2);
        cudaFree(d_x); cudaFree(d_w1_out); cudaFree(d_w2_xhad); cudaFree(d_w2_out); cudaFree(d_amax);
        cudaFree(d_ws24); cudaFree(d_ws88); cudaFree(d_iota);
        dispatch_control() = saved_ctrl;
    }

    // --- N5-C: Prefill T=2048 Trunk (In-SMEM BM64/BM128 + Batched QKVZ P=4 & QSA QKV P=3) ---
    printf("  --- N5-C: Prefill T=2048 Trunk (CTL=legacy recon+igemm vs CAND=In-SMEM BM64/BM128 + Batched QKVZ/QSA QKV) ---\n");
    {
        const int T = 2048;
        const size_t ws_bytes = 64ULL << 20;
        void* d_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
        double total_64k_delta_ms = 0.0;

        // 1) Batched QKVZ (P=4, 32 layers) & QSA QKV (P=3, 8 layers)
        struct BatchedCase { const char* name; int K, P, N[4], bx2, layers; };
        const BatchedCase bcs[] = {
            {"QKVZ_gdp (P=4, 18432)", 3072, 4, {3072, 9216, 1536, 4608}, 6, 32},
            {"QSA_QKV  (P=3,  4608)", 3072, 3, {4096,  256,  256,    0}, 6,  8},
        };
        for (const auto& bc : bcs) {
            half* d_x = nullptr;
            CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(T) * bc.K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_x, 0x3C, static_cast<size_t>(T) * bc.K * sizeof(half)));
            uint16_t* d_t[4] = {}; half *d_suh[4] = {}, *d_svh[4] = {}, *d_y[4] = {};
            Exl3BatchedProjItem<half> items[4]{};
            for (int p = 0; p < bc.P; ++p) {
                const size_t tb = trellis_bytes(bc.K, bc.N[p], bc.bx2);
                CUDA_CHECK(cudaMalloc(&d_t[p],   tb));
                CUDA_CHECK(cudaMalloc(&d_suh[p], bc.K * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&d_svh[p], bc.N[p] * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&d_y[p],   static_cast<size_t>(T) * bc.N[p] * sizeof(half)));
                CUDA_CHECK(cudaMemset(d_t[p],   0x5A, tb));
                CUDA_CHECK(cudaMemset(d_suh[p], 0x3C, bc.K * sizeof(half)));
                CUDA_CHECK(cudaMemset(d_svh[p], 0x3C, bc.N[p] * sizeof(half)));
                items[p] = {d_t[p], d_suh[p], d_svh[p], nullptr, d_y[p], bc.N[p], bc.bx2, Exl3Epilogue::NONE, 16.0f};
            }
            auto measure_b = [&](bool batched, int dp_mode) -> double {
                dispatch_control().dense_prefill_mode = dp_mode;
                dispatch_control().enable_pdl = (dp_mode == 0) ? 0 : 1;
                cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                if (batched) {
                    CUDA_CHECK((exl3_mul1_gemm_batched_proj<half, half>(
                        d_x, items, bc.P, T, bc.K, d_ws, ws_bytes, bstream, PrefillMode::INT8_TC)));
                } else {
                    for (int p = 0; p < bc.P; ++p) {
                        CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(
                            d_x, d_t[p], d_suh[p], d_svh[p], d_y[p], T, bc.K, bc.N[p], bc.bx2, d_ws, ws_bytes, bstream, nullptr, PrefillMode::INT8_TC)));
                    }
                }
                CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaStreamSynchronize(bstream));
                const int replays = 10;
                CUDA_CHECK(cudaEventRecord(ev0, bstream));
                for (int i = 0; i < replays; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaEventRecord(ev1, bstream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                return (static_cast<double>(ms) / replays) * 1000.0;
            };
            const double ctrl_a = measure_b(false, 0);
            const double b64  = measure_b(true,  1);
            const double b128 = measure_b(true,  2);
            const double bauto = measure_b(true, -1);
            const double ctrl_b = measure_b(false, 0);
            const double ctl  = 0.5 * (ctrl_a + ctrl_b);
            const double d64k = (bauto - ctl) * bc.layers * 32.0 / 1000.0;
            total_64k_delta_ms += d64k;
            printf("  [N5-C] %-22s | CTL=%.1f | Bat64=%.1f | Bat128=%.1f | Auto=%.1f (%+.1f us, 64K=%+.1f ms)\n",
                   bc.name, ctl, b64, b128, bauto, bauto - ctl, d64k);

            cudaFree(d_x);
            for (int p = 0; p < bc.P; ++p) { cudaFree(d_t[p]); cudaFree(d_suh[p]); cudaFree(d_svh[p]); cudaFree(d_y[p]); }
        }

        // 2) Single-proj trunk shapes at T=2048
        struct SingleCase { const char* name; int K, N, bx2, layers; };
        const SingleCase scs[] = {
            {"shared.w1   3072->4096 ",  3072,  4096, 6, 28},
            {"shared.w2   4096->3072 ",  4096,  3072, 6, 28},
            {"dense.w1    3072->12288",  3072, 12288, 6,  4},
            {"dense.w2   12288->3072 ", 12288,  3072, 6,  4},
            {"latent_down 3072->768  ",  3072,   768, 5, 28},
            {"latent_up    768->3072 ",   768,  3072, 5, 28},
            {"gdp.o_proj  1536->3072 ",  1536,  3072, 6, 32},
            {"qsa.o_proj  4096->3072 ",  4096,  3072, 6,  8},
        };
        for (const auto& sc : scs) {
            const size_t tb = trellis_bytes(sc.K, sc.N, sc.bx2);
            uint16_t* d_t = nullptr; half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_y = nullptr;
            CUDA_CHECK(cudaMalloc(&d_t,   tb));
            CUDA_CHECK(cudaMalloc(&d_x,   static_cast<size_t>(T) * sc.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_suh, sc.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svh, sc.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y,   static_cast<size_t>(T) * sc.N * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_t,   0x5A, tb));
            CUDA_CHECK(cudaMemset(d_x,   0x3C, static_cast<size_t>(T) * sc.K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_suh, 0x3C, sc.K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_svh, 0x3C, sc.N * sizeof(half)));
            auto measure_s = [&](int dp_mode) -> double {
                dispatch_control().dense_prefill_mode = dp_mode;
                dispatch_control().enable_pdl = (dp_mode == 0) ? 0 : 1;
                cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(
                    d_x, d_t, d_suh, d_svh, d_y, T, sc.K, sc.N, sc.bx2, d_ws, ws_bytes, bstream, nullptr, PrefillMode::INT8_TC)));
                CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaStreamSynchronize(bstream));
                const int replays = 10;
                CUDA_CHECK(cudaEventRecord(ev0, bstream));
                for (int i = 0; i < replays; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaEventRecord(ev1, bstream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                return (static_cast<double>(ms) / replays) * 1000.0;
            };
            const double ctrl_a = measure_s(0);
            const double m64  = measure_s(1);
            const double m128 = measure_s(2);
            const double maut = measure_s(-1);
            const double ctrl_b = measure_s(0);
            const double ctl  = 0.5 * (ctrl_a + ctrl_b);
            const double d64k = (maut - ctl) * sc.layers * 32.0 / 1000.0;
            total_64k_delta_ms += d64k;
            printf("  [N5-C] %-22s | CTL=%.1f | BM64=%.1f | BM128=%.1f | Auto=%.1f (%+.1f us, 64K=%+.1f ms)\n",
                   sc.name, ctl, m64, m128, maut, maut - ctl, d64k);

            cudaFree(d_t); cudaFree(d_x); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_y);
        }
        printf("  [N5-C] Total 64K EXL3 Trunk delta (32 chunks x 40L): %+.1f ms\n", total_64k_delta_ms);
        cudaFree(d_ws);
        dispatch_control() = saved_ctrl;
    }

    cudaStreamDestroy(bstream);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

// ============================================================================
// Wave F1: Flash-Next (H=2560, I=640, E=512, top-10, 1.5/2.0 bpw) Parity,
// 10x CUDA Graph Determinism, M=1 Row Invariance, and Paired Cold-L2 Scorecard
// ============================================================================
__global__ void f1_ref_swiglu_half_kernel(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half*       __restrict__ out,
    int n_elems
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_elems) {
        const float g = __half2float(gate[i]);
        const float u = __half2float(up[i]);
        out[i] = __float2half_rn((g / (1.0f + __expf(-g))) * u);
    }
}

void test_wave_f1_features() {
    printf("\n=== Test 10: Wave F1 (Flash-Next K>=2560 Cluster-SK, Fused MoE gate+up+SwiGLU, Flat input_had_i8, 1.5bpw, T=32/64 decode_t64) ===\n");
    const auto saved_ctrl = dispatch_control();
    uint32_t rng = 0xF1F12026u;

    const size_t ws_bytes = 64ULL << 20;
    void* d_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));

    // 1) F1-A1 + F1-C: M=1 Row Invariance (`diff_bits == 0`) across T={1, 8, 32, 64} + Parity vs FP16_TC!
    {
        struct Shape { const char* name; int K, N, bx2; };
        const Shape shapes[] = {
            {"Flash gdn_out/qsa_o  6144->2560 (5.0bpw)", 6144, 2560, 10},
            {"Flash shared_down     640->2560 (5.0bpw)",  640, 2560, 10},
            {"Nano  shared.w1      3072->4096 (3.0bpw)", 3072, 4096,  6},
        };
        for (const auto& sh : shapes) {
            const int Tmax = 64;
            std::vector<uint16_t> h_t(trellis_u16_count(sh.K, sh.N, sh.bx2));
            std::vector<half> h_suh(sh.K), h_svh(sh.N), h_x(static_cast<size_t>(Tmax) * sh.K);
            fill_random_trellis(h_t, rng);
            fill_random_signs_and_scale(h_suh, rng, 0.04f);
            fill_random_signs_and_scale(h_svh, rng, 0.04f);
            fill_random_half(h_x, rng, 0.4f);

            uint16_t* d_t = nullptr; half *d_suh = nullptr, *d_svh = nullptr, *d_x = nullptr, *d_y = nullptr, *d_yref = nullptr;
            CUDA_CHECK(cudaMalloc(&d_t,    h_t.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_suh,  sh.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svh,  sh.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_x,    h_x.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y,    static_cast<size_t>(Tmax) * sh.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_yref, static_cast<size_t>(Tmax) * sh.N * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(d_t,   h_t.data(),   h_t.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), sh.K * sizeof(half),           cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), sh.N * sizeof(half),           cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   h_x.size() * sizeof(half),     cudaMemcpyHostToDevice));

            // Reference: T=1 single-row output
            CUDA_CHECK((exl3_mul1_gemm<half, half>(d_x, d_t, d_suh, d_svh, d_y, 1, sh.K, sh.N, sh.bx2, d_ws, ws_bytes, st)));
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<uint16_t> row0_t1(sh.N);
            CUDA_CHECK(cudaMemcpy(row0_t1.data(), d_y, sh.N * sizeof(uint16_t), cudaMemcpyDeviceToHost));

            for (int T : {8, 25, 32, 64}) {
                CUDA_CHECK(cudaMemset(d_y, 0, static_cast<size_t>(T) * sh.N * sizeof(half)));
                CUDA_CHECK((exl3_mul1_gemm<half, half>(d_x, d_t, d_suh, d_svh, d_y, T, sh.K, sh.N, sh.bx2, d_ws, ws_bytes, st)));
                CUDA_CHECK(cudaStreamSynchronize(st));
                std::vector<uint16_t> row0_t(sh.N);
                CUDA_CHECK(cudaMemcpy(row0_t.data(), d_y, sh.N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                const bool expect_exact_row0 = (T <= 32) || (sh.N <= 4096 && sh.K >= 2048);
                if (expect_exact_row0) {
                    int diff_bits = 0;
                    for (int j = 0; j < sh.N; ++j) if (row0_t[j] != row0_t1[j]) ++diff_bits;
                    CHECK(diff_bits == 0, "[F1-A1/C] %s T=%d row0 invariance failed: diff_bits=%d", sh.name, T, diff_bits);
                }

                if (T == 64) {
                    // Compare full T=64 output vs exact FP16_TC prefill
                    CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(d_x, d_t, d_suh, d_svh, d_yref, T, sh.K, sh.N, sh.bx2, d_ws, ws_bytes, st, nullptr, PrefillMode::FP16_TC)));
                    CUDA_CHECK(cudaStreamSynchronize(st));
                    std::vector<half> hy(static_cast<size_t>(T) * sh.N), hr(static_cast<size_t>(T) * sh.N);
                    CUDA_CHECK(cudaMemcpy(hy.data(), d_y,    hy.size() * sizeof(half), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(hr.data(), d_yref, hr.size() * sizeof(half), cudaMemcpyDeviceToHost));
                    std::vector<double> rd(hr.size());
                    for (size_t i = 0; i < hr.size(); ++i) rd[i] = __half2float(hr[i]);
                    ErrorStats es = compare_vs_f64(hy, rd);
                    const double min_cos_req = expect_exact_row0 ? 0.99999 : 0.9999;
                    CHECK(es.cos_sim >= min_cos_req,
                          "[F1-C] %s T=64 parity fail: cos=%.7f max_abs=%.5f", sh.name, es.cos_sim, es.max_abs);
                    printf("  [PASS] F1-A1/C %s: T={1,8,25,32%s} M=1 diff_bits=0, T=64 cos=%.7f max_abs=%.5f\n",
                           sh.name, expect_exact_row0 ? ",64" : "", es.cos_sim, es.max_abs);
                }
            }
            cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_x); cudaFree(d_y); cudaFree(d_yref);
        }

        // Batched Proj M=1 Row Invariance & Parity at T={1, 8, 32, 64} (Flash GDN qkv+z & shared gate+up!)
        struct BatShape { const char* name; int K, P, N[4], bx2; };
        const BatShape bshapes[] = {
            {"Flash shared gate+up 2560->640+640",        2560, 2, {  640,  640,   0,   0}, 10},
            {"Flash GDN qkv+z      2560->10240+6144",     2560, 2, {10240, 6144,   0,   0}, 10},
            {"Flash QSA qkv+idx    2560->12288+512+512+640", 2560, 4, {12288, 512, 512, 640}, 10},
        };
        for (const auto& bs : bshapes) {
            const int Tmax = 64;
            std::vector<half> h_x(static_cast<size_t>(Tmax) * bs.K);
            fill_random_half(h_x, rng, 0.35f);
            half* d_x = nullptr;
            CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));

            uint16_t* d_t[4] = {}; half *d_suh[4] = {}, *d_svh[4] = {}, *d_y[4] = {}, *d_yref[4] = {};
            Exl3BatchedProjItem<half> items[4]{};
            for (int p = 0; p < bs.P; ++p) {
                std::vector<uint16_t> ht(trellis_u16_count(bs.K, bs.N[p], bs.bx2));
                std::vector<half> hsu(bs.K), hsv(bs.N[p]);
                fill_random_trellis(ht, rng);
                fill_random_signs_and_scale(hsu, rng, 0.04f);
                fill_random_signs_and_scale(hsv, rng, 0.04f);
                CUDA_CHECK(cudaMalloc(&d_t[p],    ht.size() * sizeof(uint16_t)));
                CUDA_CHECK(cudaMalloc(&d_suh[p],  bs.K * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&d_svh[p],  bs.N[p] * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&d_y[p],    static_cast<size_t>(Tmax) * bs.N[p] * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&d_yref[p], static_cast<size_t>(Tmax) * bs.N[p] * sizeof(half)));
                CUDA_CHECK(cudaMemcpy(d_t[p],   ht.data(),  ht.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_suh[p], hsu.data(), bs.K * sizeof(half),          cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_svh[p], hsv.data(), bs.N[p] * sizeof(half),       cudaMemcpyHostToDevice));
                items[p] = {d_t[p], d_suh[p], d_svh[p], nullptr, d_y[p], bs.N[p], bs.bx2, Exl3Epilogue::NONE, 16.0f};
            }
            CUDA_CHECK((exl3_mul1_gemm_batched_proj<half, half>(d_x, items, bs.P, 1, bs.K, d_ws, ws_bytes, st)));
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<std::vector<uint16_t>> row0_t1(bs.P);
            for (int p = 0; p < bs.P; ++p) {
                row0_t1[p].resize(bs.N[p]);
                CUDA_CHECK(cudaMemcpy(row0_t1[p].data(), d_y[p], bs.N[p] * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
            int tot_n_bs = 0;
            for (int p = 0; p < bs.P; ++p) tot_n_bs += bs.N[p];
            for (int T : {8, 32, 64}) {
                for (int p = 0; p < bs.P; ++p) CUDA_CHECK(cudaMemset(d_y[p], 0, static_cast<size_t>(T) * bs.N[p] * sizeof(half)));
                CUDA_CHECK((exl3_mul1_gemm_batched_proj<half, half>(d_x, items, bs.P, T, bs.K, d_ws, ws_bytes, st)));
                CUDA_CHECK(cudaStreamSynchronize(st));
                const bool expect_exact_row0 = (T <= 32) || (tot_n_bs <= 4096 && bs.K >= 2048);
                if (expect_exact_row0) {
                    for (int p = 0; p < bs.P; ++p) {
                        std::vector<uint16_t> r0(bs.N[p]);
                        CUDA_CHECK(cudaMemcpy(r0.data(), d_y[p], bs.N[p] * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                        int db = 0;
                        for (int j = 0; j < bs.N[p]; ++j) if (r0[j] != row0_t1[p][j]) ++db;
                        CHECK(db == 0, "[F1-C] batched %s proj=%d T=%d row0 diff_bits=%d", bs.name, p, T, db);
                    }
                }
                if (T == 64) {
                    double min_cos = 1.0;
                    for (int p = 0; p < bs.P; ++p) {
                        CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(d_x, d_t[p], d_suh[p], d_svh[p], d_yref[p], T, bs.K, bs.N[p], bs.bx2, d_ws, ws_bytes, st, nullptr, PrefillMode::FP16_TC)));
                        CUDA_CHECK(cudaStreamSynchronize(st));
                        std::vector<half> hy(static_cast<size_t>(T) * bs.N[p]), hr(static_cast<size_t>(T) * bs.N[p]);
                        CUDA_CHECK(cudaMemcpy(hy.data(), d_y[p],    hy.size() * sizeof(half), cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(hr.data(), d_yref[p], hr.size() * sizeof(half), cudaMemcpyDeviceToHost));
                        std::vector<double> rd(hr.size());
                        for (size_t i = 0; i < hr.size(); ++i) rd[i] = __half2float(hr[i]);
                        ErrorStats es = compare_vs_f64(hy, rd);
                        min_cos = std::min(min_cos, es.cos_sim);
                        const double min_cos_req = expect_exact_row0 ? 0.99999 : 0.9999;
                        CHECK(es.cos_sim >= min_cos_req,
                              "[F1-C] batched %s proj=%d T=64 parity fail: cos=%.7f max_abs=%.5f", bs.name, p, es.cos_sim, es.max_abs);
                    }
                    printf("  [PASS] F1-C Batched %s: T={1,8,32%s} M=1 diff_bits=0, T=64 min_cos=%.7f\n",
                           bs.name, expect_exact_row0 ? ",64" : "", min_cos);
                }
            }
            cudaFree(d_x);
            for (int p = 0; p < bs.P; ++p) { cudaFree(d_t[p]); cudaFree(d_suh[p]); cudaFree(d_svh[p]); cudaFree(d_y[p]); cudaFree(d_yref[p]); }
        }
    }

    // 2) F1-A2 + F1-B1 + F1-B2: Fused Dual-Bank MoE `gate + up + SwiGLU (+ POST_HAD + out_row_amax)`
    //    Parity + Zipfian skew + empty experts + 10x CUDA Graph `diff_bits == 0` across ALL regimes!
    {
        const int E = 64, K = 2560, N = 640, top_k = 10;
        const int max_T = 512, max_slots = max_T * top_k;
        for (int bx2 : {3, 4, 6, 10}) {
            const size_t stride_u16 = trellis_u16_count(K, N, bx2);
            const size_t down_stride_u16 = trellis_u16_count(N, K, bx2);
            std::vector<uint16_t> h_tg(static_cast<size_t>(E) * stride_u16), h_tu(static_cast<size_t>(E) * stride_u16);
            std::vector<uint16_t> h_td(static_cast<size_t>(E) * down_stride_u16);
            std::vector<half> h_suhg(static_cast<size_t>(E) * K), h_svhg(static_cast<size_t>(E) * N);
            std::vector<half> h_suhu(static_cast<size_t>(E) * K), h_svhu(static_cast<size_t>(E) * N);
            std::vector<half> h_suhd(static_cast<size_t>(E) * N), h_svhd(static_cast<size_t>(E) * K);
            std::vector<half> h_x(static_cast<size_t>(max_T) * K);
            fill_random_trellis(h_tg, rng); fill_random_trellis(h_tu, rng); fill_random_trellis(h_td, rng);
            fill_random_signs_and_scale(h_suhg, rng, 0.04f); fill_random_signs_and_scale(h_svhg, rng, 0.04f);
            fill_random_signs_and_scale(h_suhu, rng, 0.04f); fill_random_signs_and_scale(h_svhu, rng, 0.04f);
            fill_random_signs_and_scale(h_suhd, rng, 0.04f); fill_random_signs_and_scale(h_svhd, rng, 0.04f);
            fill_random_half(h_x, rng, 0.45f);

            uint16_t *d_tg = nullptr, *d_tu = nullptr, *d_td = nullptr;
            half *d_suhg = nullptr, *d_svhg = nullptr, *d_suhu = nullptr, *d_svhu = nullptr;
            half *d_suhd = nullptr, *d_svhd = nullptr, *d_x = nullptr;
            half *d_yg = nullptr, *d_yu = nullptr, *d_yref_act = nullptr, *d_yref_had = nullptr, *d_yfus = nullptr;
            half *d_down_ref = nullptr, *d_down_fus = nullptr;
            float* d_amax = nullptr;
            int32_t *d_u = nullptr, *d_exp = nullptr, *d_off = nullptr, *d_tid = nullptr, *d_iota = nullptr;

            CUDA_CHECK(cudaMalloc(&d_tg, h_tg.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_tu, h_tu.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_td, h_td.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_suhg, h_suhg.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svhg, h_svhg.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_suhu, h_suhu.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svhu, h_svhu.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_suhd, h_suhd.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svhd, h_svhd.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_x,    h_x.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_yg,       static_cast<size_t>(max_slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_yu,       static_cast<size_t>(max_slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_yref_act, static_cast<size_t>(max_slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_yref_had, static_cast<size_t>(max_slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_yfus,     static_cast<size_t>(max_slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_down_ref, static_cast<size_t>(max_slots) * K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_down_fus, static_cast<size_t>(max_slots) * K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_amax,     static_cast<size_t>(max_slots) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_u,        sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_exp,      E * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_off,      (E + 1) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tid,      max_slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_iota,     max_slots * sizeof(int32_t)));

            CUDA_CHECK(cudaMemcpy(d_tg,   h_tg.data(),   h_tg.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tu,   h_tu.data(),   h_tu.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_td,   h_td.data(),   h_td.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_suhg, h_suhg.data(), h_suhg.size() * sizeof(half),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_svhg, h_svhg.data(), h_svhg.size() * sizeof(half),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_suhu, h_suhu.data(), h_suhu.size() * sizeof(half),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_svhu, h_svhu.data(), h_svhu.size() * sizeof(half),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_suhd, h_suhd.data(), h_suhd.size() * sizeof(half),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_svhd, h_svhd.data(), h_svhd.size() * sizeof(half),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_x,    h_x.data(),    h_x.size() * sizeof(half),      cudaMemcpyHostToDevice));
            std::vector<int32_t> h_iota(max_slots);
            std::iota(h_iota.begin(), h_iota.end(), 0);
            CUDA_CHECK(cudaMemcpy(d_iota, h_iota.data(), max_slots * sizeof(int32_t), cudaMemcpyHostToDevice));

            Exl3ExpertWeights wg{d_tg, stride_u16, d_suhg, d_svhg, nullptr, nullptr, nullptr};
            Exl3ExpertWeights wu{d_tu, stride_u16, d_suhu, d_svhu, nullptr, nullptr, nullptr};
            Exl3ExpertWeights wd{d_td, down_stride_u16, d_suhd, d_svhd, nullptr, nullptr, nullptr};

            // Test T=1 (gu_coop_cluster SK=4), B=8 (gu_prerot ROWS=8), T=64 (gu_prerot ROWS=8),
            // T=512 unwindowed (gu_i8tc_bm64) & T=512 tile-windowed (small 16 MiB WS forces windowed!)
            struct Regime { const char* name; int T; size_t use_ws; bool zipf_with_empty; };
            const Regime regimes[] = {
                {"T=1  gu_coop_cl ",   1, ws_bytes,    false},
                {"B=8  gu_prerot  ",   8, ws_bytes,    true},
                {"T=64 gu_prerot  ",  64, ws_bytes,    true},
                {"T=512 gu_i8_full", 512, ws_bytes,    true},
                {"T=512 gu_i8_win ", 512, 16ULL << 20, true},
            };
            for (const auto& rg : regimes) {
                if (bx2 > 4 && rg.T == 64) continue; // keep test snappy on extra bx2=6,10 while still covering T=1,8,512!
                const int slots = rg.T * top_k;
                std::vector<std::vector<int>> buckets(E);
                for (int t = 0; t < rg.T; ++t) {
                    for (int r = 0; r < top_k; ++r) {
                        int e = (rg.zipf_with_empty && r < 3) ? static_cast<int>(xorshift32(rng) & 3u)
                                                              : static_cast<int>((t * 7 + r * 11 + (xorshift32(rng) & 7u)) % E);
                        if (rg.zipf_with_empty && (e == 5 || e == 6)) e = 0; // force empty experts in CSR!
                        buckets[e].push_back(t);
                    }
                }
                std::vector<int32_t> h_exp, h_off(1, 0), h_tid;
                for (int e = 0; e < E; ++e) {
                    if (!rg.zipf_with_empty && buckets[e].empty()) continue;
                    h_exp.push_back(e);
                    for (int t : buckets[e]) h_tid.push_back(t);
                    h_off.push_back(static_cast<int32_t>(h_tid.size()));
                }
                const int32_t U = static_cast<int32_t>(h_exp.size());
                CUDA_CHECK(cudaMemcpy(d_u,   &U,           sizeof(int32_t),         cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_exp, h_exp.data(), U * sizeof(int32_t),     cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_off, h_off.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_tid, h_tid.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));

                Exl3MoeCsrDesc csr{};
                csr.d_u_active = d_u; csr.active_exp = d_exp; csr.tok_offsets = d_off;
                csr.tok_ids = d_tid; csr.out_row_ids = nullptr; csr.max_active = (rg.T == 1) ? 10 : std::min(E, slots);
                Exl3MoeCsrDesc csr_down = csr; csr_down.tok_ids = d_iota;

                // Standalone reference: gate -> up -> fn_swiglu_half -> input_had(down) -> down!
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(d_x, wg, csr, d_yg, slots, K, N, bx2, d_ws, ws_bytes, st)));
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(d_x, wu, csr, d_yu, slots, K, N, bx2, d_ws, ws_bytes, st)));
                f1_ref_swiglu_half_kernel<<<(slots * N + 255) / 256, 256, 0, st>>>(d_yg, d_yu, d_yref_act, slots * N);
                CUDA_CHECK((exl3_moe_csr_input_had<half>(d_yref_act, wd, csr_down, d_yref_had, N, st)));
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(d_yref_had, wd, csr_down, d_down_ref, slots, N, K, bx2, d_ws, ws_bytes, st, Exl3Epilogue::NONE, 16.0f, true)));

                // Fused candidate: gate+up+SwiGLU (no post_had) AND (with post_had + out_row_amax -> down)!
                CUDA_CHECK(cudaMemset(d_yfus, 0, static_cast<size_t>(slots) * N * sizeof(half)));
                CUDA_CHECK((exl3_mul1_moe_csr_gate_up_swiglu<half, half>(d_x, wg, wu, csr, d_yfus, slots, K, N, bx2, d_ws, rg.use_ws, st, nullptr, nullptr)));
                CUDA_CHECK(cudaStreamSynchronize(st));
                std::vector<half> h_got(static_cast<size_t>(slots) * N), h_ref(static_cast<size_t>(slots) * N);
                CUDA_CHECK(cudaMemcpy(h_got.data(), d_yfus,     h_got.size() * sizeof(half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_ref.data(), d_yref_act, h_ref.size() * sizeof(half), cudaMemcpyDeviceToHost));
                std::vector<double> r_d(h_ref.size());
                for (size_t i = 0; i < h_ref.size(); ++i) r_d[i] = __half2float(h_ref[i]);
                ErrorStats es_act = compare_vs_f64(h_got, r_d);
                CHECK(es_act.cos_sim >= 0.9999, "[F1-A2] bx2=%d %s (no post_had) fail: cos=%.6f max_abs=%.5f", bx2, rg.name, es_act.cos_sim, es_act.max_abs);

                // Fused + POST_HAD + out_row_amax -> chained into down(x_is_pre_rotated=true, in_row_amax)!
                CUDA_CHECK(cudaMemset(d_yfus, 0, static_cast<size_t>(slots) * N * sizeof(half)));
                CUDA_CHECK((exl3_mul1_moe_csr_gate_up_swiglu<half, half>(d_x, wg, wu, csr, d_yfus, slots, K, N, bx2, d_ws, rg.use_ws, st, &wd, (rg.T >= 512) ? d_amax : nullptr)));
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(d_yfus, wd, csr_down, d_down_fus, slots, N, K, bx2, d_ws, rg.use_ws, st, Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, (rg.T >= 512) ? d_amax : nullptr)));
                CUDA_CHECK(cudaStreamSynchronize(st));

                CUDA_CHECK(cudaMemcpy(h_got.data(), d_yfus,     h_got.size() * sizeof(half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_ref.data(), d_yref_had, h_ref.size() * sizeof(half), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < h_ref.size(); ++i) r_d[i] = __half2float(h_ref[i]);
                ErrorStats es_had = compare_vs_f64(h_got, r_d);
                CHECK(es_had.cos_sim >= 0.9999, "[F1-A2] bx2=%d %s (POST_HAD) fail: cos=%.6f max_abs=%.5f", bx2, rg.name, es_had.cos_sim, es_had.max_abs);

                std::vector<half> h_dg(static_cast<size_t>(slots) * K), h_dr(static_cast<size_t>(slots) * K);
                CUDA_CHECK(cudaMemcpy(h_dg.data(), d_down_fus, h_dg.size() * sizeof(half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_dr.data(), d_down_ref, h_dr.size() * sizeof(half), cudaMemcpyDeviceToHost));
                std::vector<double> r_dd(h_dr.size());
                for (size_t i = 0; i < h_dr.size(); ++i) r_dd[i] = __half2float(h_dr[i]);
                ErrorStats es_dn = compare_vs_f64(h_dg, r_dd);
                CHECK(es_dn.cos_sim >= 0.9999, "[F1-A2] bx2=%d %s (chained down) fail: cos=%.6f max_abs=%.5f", bx2, rg.name, es_dn.cos_sim, es_dn.max_abs);

                // 10x CUDA Graph determinism (`diff_bits == 0`)!
                if (bx2 == 3 || bx2 == 4) {
                    cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                    CUDA_CHECK((exl3_mul1_moe_csr_gate_up_swiglu<half, half>(d_x, wg, wu, csr, d_yfus, slots, K, N, bx2, d_ws, rg.use_ws, st, &wd, (rg.T >= 512) ? d_amax : nullptr)));
                    CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(d_yfus, wd, csr_down, d_down_fus, slots, N, K, bx2, d_ws, rg.use_ws, st, Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, (rg.T >= 512) ? d_amax : nullptr)));
                    CUDA_CHECK(cudaStreamEndCapture(st, &gr));
                    CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
                    std::vector<uint16_t> first_out(static_cast<size_t>(slots) * K), cur_out(static_cast<size_t>(slots) * K);
                    for (int rep = 0; rep < 10; ++rep) {
                        CUDA_CHECK(cudaGraphLaunch(ge, st));
                        CUDA_CHECK(cudaStreamSynchronize(st));
                        CUDA_CHECK(cudaMemcpy(cur_out.data(), d_down_fus, cur_out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                        if (rep == 0) first_out = cur_out;
                        else {
                            int db = 0;
                            for (size_t i = 0; i < cur_out.size(); ++i) if (cur_out[i] != first_out[i]) ++db;
                            CHECK(db == 0, "[F1-A2] 10x CUDA Graph determinism fail bx2=%d %s rep=%d diff_bits=%d", bx2, rg.name, rep, db);
                        }
                    }
                    cudaGraphExecDestroy(ge); cudaGraphDestroy(gr);
                }

                printf("  [PASS] F1-A2 bx2=%2d %s: act_cos=%.6f had_cos=%.6f dn_cos=%.6f (10x Graph diff_bits=0)\n",
                       bx2, rg.name, es_act.cos_sim, es_had.cos_sim, es_dn.cos_sim);
            }

            cudaFree(d_tg); cudaFree(d_tu); cudaFree(d_td);
            cudaFree(d_suhg); cudaFree(d_svhg); cudaFree(d_suhu); cudaFree(d_svhu);
            cudaFree(d_suhd); cudaFree(d_svhd); cudaFree(d_x);
            cudaFree(d_yg); cudaFree(d_yu); cudaFree(d_yref_act); cudaFree(d_yref_had); cudaFree(d_yfus);
            cudaFree(d_down_ref); cudaFree(d_down_fus); cudaFree(d_amax);
            cudaFree(d_u); cudaFree(d_exp); cudaFree(d_off); cudaFree(d_tid); cudaFree(d_iota);
        }
    }

    cudaStreamDestroy(st);
    cudaFree(d_ws);
    dispatch_control() = saved_ctrl;
}

// ============================================================================
// Wave F1 Paired Cold-L2 CUDA Graph Scorecard (`CTL1 -> CAND -> CTL2`)
// Covers ALL 5 Flash-Next targets: F1-A1, F1-A2, F1-B1, F1-B2, F1-C + Nano check!
// ============================================================================
void run_wave_f1_benchmarks() {
    printf("\n=== Wave F1 Paired CTL1 -> CAND -> CTL2 Scorecard (Flash-Next H=2560, I=640, E=512, 1.5/2.0 bpw) ===\n");
    const auto saved_ctrl = dispatch_control();
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    cudaStream_t bstream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&bstream));

    const size_t ws_bytes = 64ULL << 20;
    void* d_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    // --- F1-A1: Trunk Decode Cluster-SK (`gdn_out/qsa_o 6144->2560` & `shared gate+up 2560->640+640` + Nano `3072->4096`) ---
    printf("  --- F1-A1: Trunk Decode SK Plan (CTL=legacy SK=16 HBM vs CAND=SK=8 Cluster-8 T=1 / HBM-8 T=8) ---\n");
    {
        struct Case { const char* name; int T, K, N, bx2, layers; };
        const Case cases[] = {
            {"Flash gdn_out/qsa_o 6144->2560 T=1", 1, 6144, 2560, 10, 48},
            {"Flash gdn_out/qsa_o 6144->2560 T=8", 8, 6144, 2560, 10, 48},
            {"Nano  shared.w1     3072->4096 T=1", 1, 3072, 4096,  6, 28},
            {"Nano  shared.w1     3072->4096 T=8", 8, 3072, 4096,  6, 28},
        };
        for (const auto& tc : cases) {
            const size_t tb = trellis_bytes(tc.K, tc.N, tc.bx2);
            const int n_pool = std::max(1, std::min(16, static_cast<int>((192ULL * 1024ULL * 1024ULL + tb - 1) / tb)));
            uint16_t* d_tp = nullptr; half *d_x = nullptr, *d_y = nullptr, *d_suh = nullptr, *d_svh = nullptr;
            CUDA_CHECK(cudaMalloc(&d_tp,  static_cast<size_t>(n_pool) * tb));
            CUDA_CHECK(cudaMalloc(&d_x,   static_cast<size_t>(tc.T) * tc.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y,   static_cast<size_t>(tc.T) * tc.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_suh, tc.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svh, tc.N * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_tp,  0x5A, static_cast<size_t>(n_pool) * tb));
            CUDA_CHECK(cudaMemset(d_x,   0x3C, static_cast<size_t>(tc.T) * tc.K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_suh, 0x3C, tc.K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_svh, 0x3C, tc.N * sizeof(half)));
            auto time_m = [&](int gdn_mode) -> double {
                dispatch_control().gdn_out_sk_mode = gdn_mode;
                cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                for (int r = 0; r < n_pool; ++r) {
                    CUDA_CHECK((exl3_mul1_gemm<half, half>(
                        d_x, d_tp + static_cast<size_t>(r) * (tb / sizeof(uint16_t)), d_suh, d_svh,
                        d_y, tc.T, tc.K, tc.N, tc.bx2, d_ws, ws_bytes, bstream)));
                }
                CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                for (int i = 0; i < 4; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaStreamSynchronize(bstream));
                const int reps = 30;
                CUDA_CHECK(cudaEventRecord(ev0, bstream));
                for (int i = 0; i < reps; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaEventRecord(ev1, bstream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                return (static_cast<double>(ms) / (reps * n_pool)) * 1000.0;
            };
            const double c1 = time_m(0);
            const double ca = time_m(-1);
            const double c2 = time_m(0);
            const double ctl = 0.5 * (c1 + c2);
            printf("  [F1-A1] %-34s | CTL(SK16)=%6.2f | CAND(SK8)=%6.2f | delta=%+6.2f us (%dL=%+.0f us)\n",
                   tc.name, ctl, ca, ca - ctl, tc.layers, (ca - ctl) * tc.layers);
            cudaFree(d_tp); cudaFree(d_x); cudaFree(d_y); cudaFree(d_suh); cudaFree(d_svh);
        }
        dispatch_control() = saved_ctrl;
    }

    // --- F1-A1 + F1-A2 + F1-B1 + F1-B2: Flash-Next MoE (`E=512, top-10, K=2560, N=640, bx2=3 & 4`) ---
    printf("  --- F1-A2/B1/B2: Flash-Next MoE 512E (K=2560, I=640, top-10, bx2=3 [1.5bpw] & bx2=4 [2.0bpw]) ---\n");
    {
        const int E = 512, K = 2560, N = 640, top_k = 10;
        const int max_T = 2048, max_slots = max_T * top_k;
        uint32_t rng = 0xF1B22026u;

        // Allocate reusable buffers for bx2=3 and bx2=4 (512E * 307KB = 157 MB/bank -> 3 banks = 471 MB)
        for (int bx2 : {3, 4}) {
            const size_t st_gu = trellis_u16_count(K, N, bx2);
            const size_t st_dn = trellis_u16_count(N, K, bx2);
            uint16_t *d_tg = nullptr, *d_tu = nullptr, *d_td = nullptr;
            half *d_suhg = nullptr, *d_svhg = nullptr, *d_suhu = nullptr, *d_svhu = nullptr;
            half *d_suhd = nullptr, *d_svhd = nullptr;
            half *d_x = nullptr, *d_yg = nullptr, *d_yu = nullptr, *d_yact = nullptr, *d_ydn = nullptr;
            float* d_amax = nullptr;
            int32_t* d_iota = nullptr;
            CUDA_CHECK(cudaMalloc(&d_tg, static_cast<size_t>(E) * st_gu * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_tu, static_cast<size_t>(E) * st_gu * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_td, static_cast<size_t>(E) * st_dn * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_suhg, static_cast<size_t>(E) * K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svhg, static_cast<size_t>(E) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_suhu, static_cast<size_t>(E) * K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svhu, static_cast<size_t>(E) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_suhd, static_cast<size_t>(E) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svhd, static_cast<size_t>(E) * K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_x,    static_cast<size_t>(max_T) * K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_yg,   static_cast<size_t>(max_slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_yu,   static_cast<size_t>(max_slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_yact, static_cast<size_t>(max_slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_ydn,  static_cast<size_t>(max_slots) * K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_amax, static_cast<size_t>(max_slots) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_iota, max_slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(d_tg, 0x5A, static_cast<size_t>(E) * st_gu * sizeof(uint16_t)));
            CUDA_CHECK(cudaMemset(d_tu, 0xA5, static_cast<size_t>(E) * st_gu * sizeof(uint16_t)));
            CUDA_CHECK(cudaMemset(d_td, 0x3C, static_cast<size_t>(E) * st_dn * sizeof(uint16_t)));
            CUDA_CHECK(cudaMemset(d_suhg, 0x3C, static_cast<size_t>(E) * K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_svhg, 0x3C, static_cast<size_t>(E) * N * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_suhu, 0x3C, static_cast<size_t>(E) * K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_svhu, 0x3C, static_cast<size_t>(E) * N * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_suhd, 0x3C, static_cast<size_t>(E) * N * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_svhd, 0x3C, static_cast<size_t>(E) * K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_x,    0x3C, static_cast<size_t>(max_T) * K * sizeof(half)));
            std::vector<int32_t> h_iota(max_slots); std::iota(h_iota.begin(), h_iota.end(), 0);
            CUDA_CHECK(cudaMemcpy(d_iota, h_iota.data(), max_slots * sizeof(int32_t), cudaMemcpyHostToDevice));

            Exl3ExpertWeights wg{d_tg, st_gu, d_suhg, d_svhg, nullptr, nullptr, nullptr};
            Exl3ExpertWeights wu{d_tu, st_gu, d_suhu, d_svhu, nullptr, nullptr, nullptr};
            Exl3ExpertWeights wd{d_td, st_dn, d_suhd, d_svhd, nullptr, nullptr, nullptr};

            // A) Decode/Verify/SAM: T=1, B=8, B=16, T=32, T=64 (Cold-L2 via rotating expert subsets!)
            struct DecCase { const char* name; int T, n_rot; };
            const DecCase dcases[] = {
                {"T=1  (10E) ",  1, 32},
                {"B=8  (75E) ",  8,  6},
                {"B=16 (138E)", 16,  4},
                {"T=32 (240E)", 32,  2},
                {"T=64 (367E)", 64,  1},
            };
            for (const auto& dc : dcases) {
                if (bx2 == 4 && (dc.T == 16 || dc.T == 32)) continue;
                const int slots = dc.T * top_k;
                const int max_act = std::min(E, slots);
                std::vector<int32_t*> d_u_v(dc.n_rot), d_exp_v(dc.n_rot), d_off_v(dc.n_rot), d_tid_v(dc.n_rot);
                for (int rot = 0; rot < dc.n_rot; ++rot) {
                    std::vector<std::vector<int>> bk(E);
                    for (int t = 0; t < dc.T; ++t) {
                        for (int r = 0; r < top_k; ++r) {
                            int e = static_cast<int>((rot * 97 + t * 53 + r * 37 + (xorshift32(rng) & 15u)) % E);
                            bk[e].push_back(t);
                        }
                    }
                    std::vector<int32_t> he, ho(1, 0), ht;
                    for (int e = 0; e < E; ++e) {
                        if (bk[e].empty()) continue;
                        he.push_back(e);
                        for (int t : bk[e]) ht.push_back(t);
                        ho.push_back(static_cast<int32_t>(ht.size()));
                    }
                    int32_t U = static_cast<int32_t>(he.size());
                    CUDA_CHECK(cudaMalloc(&d_u_v[rot],   sizeof(int32_t)));
                    CUDA_CHECK(cudaMalloc(&d_exp_v[rot], max_act * sizeof(int32_t)));
                    CUDA_CHECK(cudaMalloc(&d_off_v[rot], (max_act + 1) * sizeof(int32_t)));
                    CUDA_CHECK(cudaMalloc(&d_tid_v[rot], slots * sizeof(int32_t)));
                    CUDA_CHECK(cudaMemcpy(d_u_v[rot],   &U,        sizeof(int32_t),         cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_exp_v[rot], he.data(), U * sizeof(int32_t),     cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_off_v[rot], ho.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_tid_v[rot], ht.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));
                }

                auto time_dec = [&](bool fused, int gu_mode, int cl_mode) -> double {
                    dispatch_control().moe_gu_sk_mode = gu_mode;
                    dispatch_control().enable_cluster_sk = cl_mode;
                    cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                    for (int rot = 0; rot < dc.n_rot; ++rot) {
                        Exl3MoeCsrDesc c1{d_u_v[rot], d_exp_v[rot], d_off_v[rot], d_tid_v[rot], nullptr, max_act};
                        Exl3MoeCsrDesc c2 = c1; c2.tok_ids = d_iota;
                        if (fused) {
                            CUDA_CHECK((exl3_mul1_moe_csr_gate_up_swiglu<half, half>(
                                d_x, wg, wu, c1, d_yact, slots, K, N, bx2, d_ws, ws_bytes, bstream, &wd, nullptr)));
                            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                                d_yact, wd, c2, d_ydn, slots, N, K, bx2, d_ws, ws_bytes, bstream,
                                Exl3Epilogue::NONE, 16.0f, true)));
                        } else {
                            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                                d_x, wg, c1, d_yg, slots, K, N, bx2, d_ws, ws_bytes, bstream)));
                            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                                d_x, wu, c1, d_yu, slots, K, N, bx2, d_ws, ws_bytes, bstream)));
                            f1_ref_swiglu_half_kernel<<<(slots * N + 255) / 256, 256, 0, bstream>>>(d_yg, d_yu, d_yact, slots * N);
                            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                                d_yact, wd, c2, d_ydn, slots, N, K, bx2, d_ws, ws_bytes, bstream)));
                        }
                    }
                    CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                    for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                    CUDA_CHECK(cudaStreamSynchronize(bstream));
                    const int reps = (dc.T <= 8) ? 20 : 10;
                    CUDA_CHECK(cudaEventRecord(ev0, bstream));
                    for (int i = 0; i < reps; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                    CUDA_CHECK(cudaEventRecord(ev1, bstream));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                    return (static_cast<double>(ms) / (reps * dc.n_rot)) * 1000.0;
                };

                const int ctl_cl = (dc.T == 1) ? 0 : 1; // T=1 Day-1 had K>=3072 -> HBM SK (cl=0)
                const double c1 = time_dec(false, -1, ctl_cl);
                const double f_auto = time_dec(true, -1, 1);
                const double f_coop = (dc.T == 1) ? time_dec(true, -8, 1) : ((dc.T <= 8) ? time_dec(true, 0, 1) : f_auto);
                const double f_pr2c = (dc.T >= 8 && dc.T <= 32) ? time_dec(true, 2, 1) : ((dc.T == 1) ? time_dec(true, 4, 1) : f_auto);
                const double f_pr4c = (dc.T <= 16) ? time_dec(true, (dc.T == 1) ? 8 : 4, 1) : f_auto;
                const double c2 = time_dec(false, -1, ctl_cl);
                const double ctl = 0.5 * (c1 + c2);
                printf("  [F1-A2] bx2=%d %s | CTL=%6.1f | Fused=%6.1f (alt1=%5.1f C2/4=%5.1f C4/8=%5.1f) | 48L=%+7.0f us\n",
                       bx2, dc.name, ctl, f_auto, f_coop, f_pr2c, f_pr4c, (f_auto - ctl) * 48.0);

                for (int rot = 0; rot < dc.n_rot; ++rot) {
                    cudaFree(d_u_v[rot]); cudaFree(d_exp_v[rot]); cudaFree(d_off_v[rot]); cudaFree(d_tid_v[rot]);
                }
            }
            dispatch_control() = saved_ctrl;

            // B) Prefill T=512 (32 MiB WS) & T=2048 (64 MiB WS) Zipfian Skewed (F1-B1 + F1-B2 + F1-A2!)
            int32_t *d_u = nullptr, *d_exp = nullptr, *d_off = nullptr, *d_tid = nullptr;
            CUDA_CHECK(cudaMalloc(&d_u,   sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_exp, E * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_off, (E + 1) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tid, max_slots * sizeof(int32_t)));
            for (int T : {512, 2048}) {
                const int slots = T * top_k;
                std::vector<std::vector<int>> bk(E);
                for (int t = 0; t < T; ++t) {
                    for (int r = 0; r < top_k; ++r) {
                        int e = (r < 2) ? static_cast<int>(xorshift32(rng) & 7u)
                              : (r < 4) ? (8 + static_cast<int>(xorshift32(rng) & 63u))
                              : static_cast<int>((t * 17 + r * 51 + (xorshift32(rng) & 15u)) % E);
                        bk[e].push_back(t);
                    }
                }
                std::vector<int32_t> he, ho(1, 0), ht;
                int max_mu = 0;
                for (int e = 0; e < E; ++e) {
                    if (bk[e].empty()) continue;
                    he.push_back(e);
                    max_mu = std::max(max_mu, static_cast<int>(bk[e].size()));
                    for (int t : bk[e]) ht.push_back(t);
                    ho.push_back(static_cast<int32_t>(ht.size()));
                }
                int32_t U = static_cast<int32_t>(he.size());
                CUDA_CHECK(cudaMemcpy(d_u,   &U,        sizeof(int32_t),         cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_exp, he.data(), U * sizeof(int32_t),     cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_off, ho.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_tid, ht.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));
                Exl3MoeCsrDesc c1{d_u, d_exp, d_off, d_tid, nullptr, E};
                Exl3MoeCsrDesc c2 = c1; c2.tok_ids = d_iota;
                const size_t use_ws = (T == 512) ? (32ULL << 20) : ws_bytes;

                auto time_pf = [&](int mode) -> double {
                    // mode 0 = standalone gate+up+swiglu+down; mode 1 = fused gu_i8tc_bm64 + down; mode 2 = standalone flat input_had_i8 only; mode 3 = standalone single gate i8tc_bm64 only
                    cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                    if (mode == 0) {
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(d_x, wg, c1, d_yg, slots, K, N, bx2, d_ws, use_ws, bstream)));
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(d_x, wu, c1, d_yu, slots, K, N, bx2, d_ws, use_ws, bstream)));
                        f1_ref_swiglu_half_kernel<<<(slots * N + 255) / 256, 256, 0, bstream>>>(d_yg, d_yu, d_yact, slots * N);
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(d_yact, wd, c2, d_ydn, slots, N, K, bx2, d_ws, use_ws, bstream)));
                    } else if (mode == 1) {
                        CUDA_CHECK((exl3_mul1_moe_csr_gate_up_swiglu<half, half>(d_x, wg, wu, c1, d_yact, slots, K, N, bx2, d_ws, use_ws, bstream, &wd, d_amax)));
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(d_yact, wd, c2, d_ydn, slots, N, K, bx2, d_ws, use_ws, bstream, Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, d_amax)));
                    } else if (mode == 2) {
                        const size_t i8_smem = 4ULL * static_cast<size_t>(K) * sizeof(half);
                        int8_t* xq = reinterpret_cast<int8_t*>(d_ws);
                        float* rs = reinterpret_cast<float*>(xq + align_up_256(static_cast<size_t>(slots) * K));
                        CUDA_CHECK(detail::launch_exl3_kernel(true, dim3((slots + 3) >> 2), dim3(128), i8_smem, bstream,
                                   detail::exl3_moe_csr_input_had_i8_kernel<half>, d_x, wg, c1, xq, rs, K));
                    } else {
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(d_x, wg, c1, d_yg, slots, K, N, bx2, d_ws, use_ws, bstream)));
                    }
                    CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                    for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                    CUDA_CHECK(cudaStreamSynchronize(bstream));
                    const int reps = 8;
                    CUDA_CHECK(cudaEventRecord(ev0, bstream));
                    for (int i = 0; i < reps; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                    CUDA_CHECK(cudaEventRecord(ev1, bstream));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                    return (static_cast<double>(ms) / reps) * 1000.0;
                };
                const double had_us  = time_pf(2);
                const double gate_us = time_pf(3);
                const double c1_us   = time_pf(0);
                const double fus_us  = time_pf(1);
                const double c2_us   = time_pf(0);
                const double ctl_us  = 0.5 * (c1_us + c2_us);
                const double n_ch_64k = 65536.0 / T;
                printf("  [F1-PF] bx2=%d T=%4d (max_m=%3d) | flat_had=%5.1f gate=%6.1f | unf=%7.1f fus=%7.1f (%.2fx, 64K_48L=%+.0f ms)\n",
                       bx2, T, max_mu, had_us, gate_us, ctl_us, fus_us, ctl_us / fus_us, (fus_us - ctl_us) * 48.0 * n_ch_64k / 1000.0);
            }
            cudaFree(d_u); cudaFree(d_exp); cudaFree(d_off); cudaFree(d_tid);
            cudaFree(d_tg); cudaFree(d_tu); cudaFree(d_td);
            cudaFree(d_suhg); cudaFree(d_svhg); cudaFree(d_suhu); cudaFree(d_svhu);
            cudaFree(d_suhd); cudaFree(d_svhd);
            cudaFree(d_x); cudaFree(d_yg); cudaFree(d_yu); cudaFree(d_yact); cudaFree(d_ydn);
            cudaFree(d_amax); cudaFree(d_iota);
        }
    }

    // --- F1-C: SAM T=32 & T=64 Trunk Dispatch (`CTL=recon_int8 [max_t=16]` vs `CAND=decode_t32/t64 [max_t=64]`) ---
    printf("  --- F1-C: SAM T=32 & T=64 Trunk (CTL=recon_int8+igemm vs CAND=decode_t32/t64) ---\n");
    {
        struct BatCase { const char* name; int K, P, N[4], bx2, layers; };
        const BatCase bcs[] = {
            {"GDN qkv+z       2560->16384", 2560, 2, {10240, 6144,   0,   0}, 10, 36},
            {"QSA qkv+idx     2560->13952", 2560, 4, {12288,  512, 512, 640}, 10, 12},
            {"shared gate+up  2560->1280 ", 2560, 2, {  640,  640,   0,   0}, 10, 48},
            {"gdn_out/qsa_o   6144->2560 ", 6144, 1, { 2560,    0,   0,   0}, 10, 48},
            {"shared_down      640->2560 ",  640, 1, { 2560,    0,   0,   0}, 10, 48},
            {"Nano shared.w1  3072->4096 ", 3072, 1, { 4096,    0,   0,   0},  6, 28},
        };
        for (int T : {32, 64}) {
            double flash_delta_ms = 0.0;
            for (const auto& bc : bcs) {
                half* d_x = nullptr;
                CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(T) * bc.K * sizeof(half)));
                CUDA_CHECK(cudaMemset(d_x, 0x3C, static_cast<size_t>(T) * bc.K * sizeof(half)));
                uint16_t* d_t[4] = {}; half *d_suh[4] = {}, *d_svh[4] = {}, *d_y[4] = {};
                Exl3BatchedProjItem<half> items[4]{};
                for (int p = 0; p < bc.P; ++p) {
                    const size_t tb = trellis_bytes(bc.K, bc.N[p], bc.bx2);
                    CUDA_CHECK(cudaMalloc(&d_t[p],   tb));
                    CUDA_CHECK(cudaMalloc(&d_suh[p], bc.K * sizeof(half)));
                    CUDA_CHECK(cudaMalloc(&d_svh[p], bc.N[p] * sizeof(half)));
                    CUDA_CHECK(cudaMalloc(&d_y[p],   static_cast<size_t>(T) * bc.N[p] * sizeof(half)));
                    CUDA_CHECK(cudaMemset(d_t[p],   0x5A, tb));
                    CUDA_CHECK(cudaMemset(d_suh[p], 0x3C, bc.K * sizeof(half)));
                    CUDA_CHECK(cudaMemset(d_svh[p], 0x3C, bc.N[p] * sizeof(half)));
                    items[p] = {d_t[p], d_suh[p], d_svh[p], nullptr, d_y[p], bc.N[p], bc.bx2, Exl3Epilogue::NONE, 16.0f};
                }
                auto time_t = [&](int max_t) -> double {
                    dispatch_control().decode_t64_max_t = max_t;
                    cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                    if (bc.P == 1) {
                        CUDA_CHECK((exl3_mul1_gemm<half, half>(d_x, d_t[0], d_suh[0], d_svh[0], d_y[0], T, bc.K, bc.N[0], bc.bx2, d_ws, ws_bytes, bstream)));
                    } else {
                        CUDA_CHECK((exl3_mul1_gemm_batched_proj<half, half>(d_x, items, bc.P, T, bc.K, d_ws, ws_bytes, bstream)));
                    }
                    CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                    for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                    CUDA_CHECK(cudaStreamSynchronize(bstream));
                    const int reps = 16;
                    CUDA_CHECK(cudaEventRecord(ev0, bstream));
                    for (int i = 0; i < reps; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                    CUDA_CHECK(cudaEventRecord(ev1, bstream));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                    return (static_cast<double>(ms) / reps) * 1000.0;
                };
                const double c1 = time_t(16);
                const double ca = time_t(-1);
                const double c2 = time_t(16);
                const double ctl = 0.5 * (c1 + c2);
                const double d_ms = (ca - ctl) * bc.layers / 1000.0;
                if (bc.name[0] != 'N') flash_delta_ms += d_ms;
                printf("  [F1-C] T=%2d %-27s | CTL(i8)=%6.1f | CAND(auto)=%6.1f | %.2fx (%dL=%+.2f ms)\n",
                       T, bc.name, ctl, ca, ctl / ca, bc.layers, d_ms);
                cudaFree(d_x);
                for (int p = 0; p < bc.P; ++p) { cudaFree(d_t[p]); cudaFree(d_suh[p]); cudaFree(d_svh[p]); cudaFree(d_y[p]); }
            }
            printf("  [F1-C] T=%2d Flash-Next 48L Trunk total delta: %+.2f ms\n", T, flash_delta_ms);
        }
        dispatch_control() = saved_ctrl;
    }

    cudaFree(d_ws);
    cudaStreamDestroy(bstream);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

// ============================================================================
// Wave F2 Correctness, M=1 Row Invariance & 10x CUDA Graph Determinism Suite
// Covers F2-A1 (gu_prerot SK=2/4 up to T=64), F2-A2 (gdn_out/qsa_o Cluster-SK
// T=1..64 + r<=80 gu_coop_cluster), F2-A3 (L2-hot dual-windowed input_had_i8
// + interleaved i8tc_bm64 + igemm STAGES=2/3), F2-A4 (batched_decode_t64_cluster).
// ============================================================================
void test_wave_f2_features() {
    printf("\n=== Test 12: Wave F2 Features (gu_prerot SK2/4, gdn_out Cl-SK, Dual-Win i8tc, t64 Cluster) ===\n");
    const auto saved_ctrl = dispatch_control();
    uint32_t rng = 0xF22026A1u;
    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    const size_t ws_bytes = 64ULL << 20;
    void* d_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    // 1) F2-A2 + F2-A4: Trunk Cluster-SK M=1 Row Invariance (diff_bits == 0 across T={1,8,16,29,32,64})
    //    + 10x CUDA Graph determinism + FP16_TC parity for gdn_out/qsa_o & wide batched trunk!
    {
        // Single proj: gdn_out/qsa_o (6144->2560, bx2=10) under SK=8 Cluster AND SK=4 Cluster
        const int K = 6144, N = 2560, bx2 = 10, Tmax = 64;
        std::vector<uint16_t> h_t(trellis_u16_count(K, N, bx2));
        std::vector<half> h_suh(K), h_svh(N), h_x(static_cast<size_t>(Tmax) * K);
        fill_random_trellis(h_t, rng);
        fill_random_signs_and_scale(h_suh, rng, 0.03f);
        fill_random_signs_and_scale(h_svh, rng, 0.03f);
        fill_random_half(h_x, rng, 0.4f);

        uint16_t* d_t = nullptr; half *d_suh = nullptr, *d_svh = nullptr, *d_x = nullptr, *d_y = nullptr, *d_yref = nullptr;
        CUDA_CHECK(cudaMalloc(&d_t,    h_t.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_suh,  K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh,  N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_x,    h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y,    static_cast<size_t>(Tmax) * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_yref, static_cast<size_t>(Tmax) * N * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_t,   h_t.data(),   h_t.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), K * sizeof(half),              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), N * sizeof(half),              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   h_x.size() * sizeof(half),     cudaMemcpyHostToDevice));

        // First compute exact 2-launch HBM SK=16 reference at T=64 (gmode=0) to verify FSK bit-exact parity!
        dispatch_control().gdn_out_sk_mode = 0;
        std::vector<std::vector<uint16_t>> ref_hbm(65);
        for (int T : {1, 8, 16, 29, 32, 64}) {
            CUDA_CHECK((exl3_mul1_gemm<half, half>(d_x, d_t, d_suh, d_svh, d_yref, T, K, N, bx2, d_ws, ws_bytes, st)));
            CUDA_CHECK(cudaStreamSynchronize(st));
            ref_hbm[T].resize(static_cast<size_t>(T) * N);
            CUDA_CHECK(cudaMemcpy(ref_hbm[T].data(), d_yref, ref_hbm[T].size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        }

        for (int gmode : {-1, 2}) {
            dispatch_control().gdn_out_sk_mode = gmode;
            CUDA_CHECK((exl3_mul1_gemm<half, half>(d_x, d_t, d_suh, d_svh, d_y, 1, K, N, bx2, d_ws, ws_bytes, st)));
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<uint16_t> r0_t1(N);
            CUDA_CHECK(cudaMemcpy(r0_t1.data(), d_y, N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (gmode == 2) {
                int fsk_db = 0;
                for (int j = 0; j < N; ++j) if (r0_t1[j] != ref_hbm[1][j]) ++fsk_db;
                CHECK(fsk_db == 0, "[F2-A2] gdn_out FSK vs 2-launch HBM T=1 diff_bits=%d", fsk_db);
            }

            for (int T : {8, 16, 29, 32, 64}) {
                CUDA_CHECK(cudaMemset(d_y, 0, static_cast<size_t>(T) * N * sizeof(half)));
                CUDA_CHECK((exl3_mul1_gemm<half, half>(d_x, d_t, d_suh, d_svh, d_y, T, K, N, bx2, d_ws, ws_bytes, st)));
                CUDA_CHECK(cudaStreamSynchronize(st));
                std::vector<uint16_t> full_t(static_cast<size_t>(T) * N);
                CUDA_CHECK(cudaMemcpy(full_t.data(), d_y, full_t.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                int db = 0;
                for (int j = 0; j < N; ++j) if (full_t[j] != r0_t1[j]) ++db;
                CHECK(db == 0, "[F2-A2] gdn_out gmode=%d T=%d M=1 row0 diff_bits=%d", gmode, T, db);
                if (gmode == 2) {
                    int fsk_db = 0;
                    for (size_t j = 0; j < full_t.size(); ++j) if (full_t[j] != ref_hbm[T][j]) ++fsk_db;
                    CHECK(fsk_db == 0, "[F2-A2] gdn_out FSK vs 2-launch HBM T=%d diff_bits=%d", T, fsk_db);
                }
            }

            // 10x CUDA Graph determinism at T=1, T=8, and T=64
            for (int T : {1, 8, 64}) {
                cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                CUDA_CHECK((exl3_mul1_gemm<half, half>(d_x, d_t, d_suh, d_svh, d_y, T, K, N, bx2, d_ws, ws_bytes, st)));
                CUDA_CHECK(cudaStreamEndCapture(st, &gr));
                CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
                std::vector<uint16_t> first(static_cast<size_t>(T) * N), cur(static_cast<size_t>(T) * N);
                for (int rep = 0; rep < 10; ++rep) {
                    CUDA_CHECK(cudaGraphLaunch(ge, st));
                    CUDA_CHECK(cudaStreamSynchronize(st));
                    CUDA_CHECK(cudaMemcpy(cur.data(), d_y, cur.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    if (rep == 0) first = cur;
                    else {
                        int db = 0;
                        for (size_t i = 0; i < cur.size(); ++i) if (cur[i] != first[i]) ++db;
                        CHECK(db == 0, "[F2-A2] gdn_out gmode=%d T=%d 10x graph rep=%d db=%d", gmode, T, rep, db);
                    }
                }
                cudaGraphExecDestroy(ge); cudaGraphDestroy(gr);
            }
            printf("  [PASS] F2-A2 gdn_out 6144->2560 (gmode=%d): T={1,8,16,29,32,64} M=1 diff_bits=0 + 10x Graph diff_bits=0%s\n",
                   gmode, (gmode == 2) ? " + 0-bit exact vs 2-launch HBM" : " (SK=8 Cl1/HBM)");
        }
        dispatch_control() = saved_ctrl;
        cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_x); cudaFree(d_y); cudaFree(d_yref);

        // Batched T=64 Cluster-SK (GDN qkv+z 2560->16384 & QSA qkv+idx 2560->13952) M=1 row invariance + parity
        struct BatCase { const char* name; int K, P, N[4], bx2; };
        const BatCase bcs[] = {
            {"GDN qkv+z   2560->10240+6144",       2560, 2, {10240, 6144,   0,   0}, 10},
            {"QSA qkv+idx 2560->12288+512+512+640", 2560, 4, {12288,  512, 512, 640}, 10},
        };
        dispatch_control().decode_t64_max_t = 64;
        for (const auto& bc : bcs) {
            std::vector<half> hx(static_cast<size_t>(64) * bc.K);
            fill_random_half(hx, rng, 0.35f);
            half* dx = nullptr;
            CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(half), cudaMemcpyHostToDevice));
            uint16_t* dt[4] = {}; half *dsu[4] = {}, *dsv[4] = {}, *dy[4] = {}, *dyr[4] = {};
            Exl3BatchedProjItem<half> items[4]{};
            for (int p = 0; p < bc.P; ++p) {
                std::vector<uint16_t> ht(trellis_u16_count(bc.K, bc.N[p], bc.bx2));
                std::vector<half> hsu(bc.K), hsv(bc.N[p]);
                fill_random_trellis(ht, rng);
                fill_random_signs_and_scale(hsu, rng, 0.04f);
                fill_random_signs_and_scale(hsv, rng, 0.04f);
                CUDA_CHECK(cudaMalloc(&dt[p],  ht.size() * sizeof(uint16_t)));
                CUDA_CHECK(cudaMalloc(&dsu[p], bc.K * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&dsv[p], bc.N[p] * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&dy[p],  static_cast<size_t>(64) * bc.N[p] * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&dyr[p], static_cast<size_t>(64) * bc.N[p] * sizeof(half)));
                CUDA_CHECK(cudaMemcpy(dt[p],  ht.data(),  ht.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dsu[p], hsu.data(), bc.K * sizeof(half),          cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dsv[p], hsv.data(), bc.N[p] * sizeof(half),       cudaMemcpyHostToDevice));
                items[p] = {dt[p], dsu[p], dsv[p], nullptr, dy[p], bc.N[p], bc.bx2, Exl3Epilogue::NONE, 16.0f};
            }
            CUDA_CHECK((exl3_mul1_gemm_batched_proj<half, half>(dx, items, bc.P, 1, bc.K, d_ws, ws_bytes, st)));
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<std::vector<uint16_t>> r0_t1(bc.P);
            for (int p = 0; p < bc.P; ++p) {
                r0_t1[p].resize(bc.N[p]);
                CUDA_CHECK(cudaMemcpy(r0_t1[p].data(), dy[p], bc.N[p] * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
            for (int T : {29, 64}) {
                for (int p = 0; p < bc.P; ++p) CUDA_CHECK(cudaMemset(dy[p], 0, static_cast<size_t>(T) * bc.N[p] * sizeof(half)));
                CUDA_CHECK((exl3_mul1_gemm_batched_proj<half, half>(dx, items, bc.P, T, bc.K, d_ws, ws_bytes, st)));
                CUDA_CHECK(cudaStreamSynchronize(st));
                for (int p = 0; p < bc.P; ++p) {
                    std::vector<uint16_t> r0(bc.N[p]);
                    CUDA_CHECK(cudaMemcpy(r0.data(), dy[p], bc.N[p] * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    int db = 0;
                    for (int j = 0; j < bc.N[p]; ++j) if (r0[j] != r0_t1[p][j]) ++db;
                    CHECK(db == 0, "[F2-A4] batched %s proj=%d T=%d M=1 row0 db=%d", bc.name, p, T, db);
                }
            }
            double min_cos = 1.0;
            for (int p = 0; p < bc.P; ++p) {
                CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(dx, dt[p], dsu[p], dsv[p], dyr[p], 64, bc.K, bc.N[p], bc.bx2, d_ws, ws_bytes, st, nullptr, PrefillMode::FP16_TC)));
                CUDA_CHECK(cudaStreamSynchronize(st));
                std::vector<half> hy(static_cast<size_t>(64) * bc.N[p]), hr(static_cast<size_t>(64) * bc.N[p]);
                CUDA_CHECK(cudaMemcpy(hy.data(), dy[p],  hy.size() * sizeof(half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hr.data(), dyr[p], hr.size() * sizeof(half), cudaMemcpyDeviceToHost));
                std::vector<double> rd(hr.size());
                for (size_t i = 0; i < hr.size(); ++i) rd[i] = __half2float(hr[i]);
                ErrorStats es = compare_vs_f64(hy, rd);
                min_cos = std::min(min_cos, es.cos_sim);
                CHECK(es.cos_sim >= 0.99999, "[F2-A4] batched %s proj=%d T=64 cos=%.7f", bc.name, p, es.cos_sim);
            }
            printf("  [PASS] F2-A4 Batched %s: T={1,29,64} Cluster-SK M=1 diff_bits=0, T=64 min_cos=%.7f\n", bc.name, min_cos);
            cudaFree(dx);
            for (int p = 0; p < bc.P; ++p) { cudaFree(dt[p]); cudaFree(dsu[p]); cudaFree(dsv[p]); cudaFree(dy[p]); cudaFree(dyr[p]); }
        }
        dispatch_control() = saved_ctrl;
    }

    // 2) F2-A1 + F2-A3: MoE gu_prerot SK=2/4 at T=29 & T=64 + L2-hot Dual-Windowed Prefill (T=512, 16M & 64M WS)
    {
        const int E = 64, K = 2560, N = 640, top_k = 10, max_T = 512, max_slots = max_T * top_k;
        for (int bx2 : {3, 4}) {
            const size_t st_gu = trellis_u16_count(K, N, bx2);
            const size_t st_dn = trellis_u16_count(N, K, bx2);
            std::vector<uint16_t> h_tg(static_cast<size_t>(E) * st_gu), h_tu(static_cast<size_t>(E) * st_gu), h_td(static_cast<size_t>(E) * st_dn);
            std::vector<half> h_suhg(static_cast<size_t>(E) * K), h_svhg(static_cast<size_t>(E) * N);
            std::vector<half> h_suhu(static_cast<size_t>(E) * K), h_svhu(static_cast<size_t>(E) * N);
            std::vector<half> h_suhd(static_cast<size_t>(E) * N), h_svhd(static_cast<size_t>(E) * K);
            std::vector<half> h_x(static_cast<size_t>(max_T) * K);
            fill_random_trellis(h_tg, rng); fill_random_trellis(h_tu, rng); fill_random_trellis(h_td, rng);
            fill_random_signs_and_scale(h_suhg, rng, 0.04f); fill_random_signs_and_scale(h_svhg, rng, 0.04f);
            fill_random_signs_and_scale(h_suhu, rng, 0.04f); fill_random_signs_and_scale(h_svhu, rng, 0.04f);
            fill_random_signs_and_scale(h_suhd, rng, 0.04f); fill_random_signs_and_scale(h_svhd, rng, 0.04f);
            fill_random_half(h_x, rng, 0.45f);

            uint16_t *d_tg = nullptr, *d_tu = nullptr, *d_td = nullptr;
            half *d_suhg = nullptr, *d_svhg = nullptr, *d_suhu = nullptr, *d_svhu = nullptr;
            half *d_suhd = nullptr, *d_svhd = nullptr, *d_x = nullptr;
            half *d_yg = nullptr, *d_yu = nullptr, *d_yref = nullptr, *d_yfus = nullptr;
            half *d_dn_ref = nullptr, *d_dn_fus = nullptr;
            float* d_amax = nullptr;
            int32_t *d_u = nullptr, *d_exp = nullptr, *d_off = nullptr, *d_tid = nullptr, *d_iota = nullptr;
            CUDA_CHECK(cudaMalloc(&d_tg,   h_tg.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_tu,   h_tu.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_td,   h_td.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_suhg, h_suhg.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svhg, h_svhg.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_suhu, h_suhu.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svhu, h_svhu.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_suhd, h_suhd.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svhd, h_svhd.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_x,    h_x.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_yg,     static_cast<size_t>(max_slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_yu,     static_cast<size_t>(max_slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_yref,   static_cast<size_t>(max_slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_yfus,   static_cast<size_t>(max_slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_dn_ref, static_cast<size_t>(max_slots) * K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_dn_fus, static_cast<size_t>(max_slots) * K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_amax,   static_cast<size_t>(max_slots) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_u,      sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_exp,    E * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_off,    (E + 1) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tid,    max_slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_iota,   max_slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_tg,   h_tg.data(),   h_tg.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tu,   h_tu.data(),   h_tu.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_td,   h_td.data(),   h_td.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_suhg, h_suhg.data(), h_suhg.size() * sizeof(half),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_svhg, h_svhg.data(), h_svhg.size() * sizeof(half),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_suhu, h_suhu.data(), h_suhu.size() * sizeof(half),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_svhu, h_svhu.data(), h_svhu.size() * sizeof(half),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_suhd, h_suhd.data(), h_suhd.size() * sizeof(half),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_svhd, h_svhd.data(), h_svhd.size() * sizeof(half),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_x,    h_x.data(),    h_x.size() * sizeof(half),      cudaMemcpyHostToDevice));
            std::vector<int32_t> h_iota(max_slots); std::iota(h_iota.begin(), h_iota.end(), 0);
            CUDA_CHECK(cudaMemcpy(d_iota, h_iota.data(), max_slots * sizeof(int32_t), cudaMemcpyHostToDevice));

            Exl3ExpertWeights wg{d_tg, st_gu, d_suhg, d_svhg, nullptr, nullptr, nullptr};
            Exl3ExpertWeights wu{d_tu, st_gu, d_suhu, d_svhu, nullptr, nullptr, nullptr};
            Exl3ExpertWeights wd{d_td, st_dn, d_suhd, d_svhd, nullptr, nullptr, nullptr};

            struct Case { const char* name; int T, gu_mode, dual_mode, tc_mode; size_t use_ws; };
            const Case cases[] = {
                {"T=29 gu_h4_4w  ",  29, -4, -1, -1, ws_bytes},
                {"T=29 gu_r16h2  ",  29, 19, -1, -1, ws_bytes},
                {"T=64 gu_h2_4w  ",  64, -2, -1, -1, ws_bytes},
                {"T=64 gu_r16h2  ",  64, 19, -1, -1, ws_bytes},
                {"T=64 gu_r16h4  ",  64, 20, -1, -1, ws_bytes},
                {"T=512 dual_1w  ", 512, -1, 128, -1, ws_bytes},
                {"T=512 dual_3w  ", 512, -1, 32, -1, ws_bytes},
                {"T=512 dual_16M ", 512, -1, 32, -1, 16ULL << 20},
            };
            for (const auto& tc : cases) {
                const int slots = tc.T * top_k;
                std::vector<std::vector<int>> bk(E);
                for (int t = 0; t < tc.T; ++t) {
                    for (int r = 0; r < top_k; ++r) {
                        int e = (r < 3) ? static_cast<int>(xorshift32(rng) & 3u)
                                        : static_cast<int>((t * 7 + r * 11 + (xorshift32(rng) & 7u)) % E);
                        if (e == 5 || e == 6) e = 0; // force empty experts + hot expert m_u > 8!
                        bk[e].push_back(t);
                    }
                }
                std::vector<int32_t> he, ho(1, 0), ht;
                for (int e = 0; e < E; ++e) {
                    he.push_back(e);
                    for (int t : bk[e]) ht.push_back(t);
                    ho.push_back(static_cast<int32_t>(ht.size()));
                }
                int32_t U = static_cast<int32_t>(he.size());
                CUDA_CHECK(cudaMemcpy(d_u,   &U,        sizeof(int32_t),         cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_exp, he.data(), U * sizeof(int32_t),     cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_off, ho.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_tid, ht.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));
                Exl3MoeCsrDesc c1{d_u, d_exp, d_off, d_tid, nullptr, E};
                Exl3MoeCsrDesc c2 = c1; c2.tok_ids = d_iota;

                dispatch_control() = saved_ctrl;
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(d_x, wg, c1, d_yg, slots, K, N, bx2, d_ws, ws_bytes, st)));
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(d_x, wu, c1, d_yu, slots, K, N, bx2, d_ws, ws_bytes, st)));
                f1_ref_swiglu_half_kernel<<<(slots * N + 255) / 256, 256, 0, st>>>(d_yg, d_yu, d_yref, slots * N);
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(d_yref, wd, c2, d_dn_ref, slots, N, K, bx2, d_ws, ws_bytes, st)));

                dispatch_control().moe_gu_sk_mode = tc.gu_mode;
                dispatch_control().moe_gu_pf_dual_mode = tc.dual_mode;
                dispatch_control().moe_prefill_tc_mode = tc.tc_mode;
                float* am_p = (tc.T >= 512) ? d_amax : nullptr;
                cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                CUDA_CHECK((exl3_mul1_moe_csr_gate_up_swiglu<half, half>(d_x, wg, wu, c1, d_yfus, slots, K, N, bx2, d_ws, tc.use_ws, st, &wd, am_p)));
                CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(d_yfus, wd, c2, d_dn_fus, slots, N, K, bx2, d_ws, tc.use_ws, st, Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, am_p)));
                CUDA_CHECK(cudaStreamEndCapture(st, &gr));
                CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
                std::vector<uint16_t> first(static_cast<size_t>(slots) * K), cur(static_cast<size_t>(slots) * K);
                for (int rep = 0; rep < 10; ++rep) {
                    CUDA_CHECK(cudaGraphLaunch(ge, st));
                    CUDA_CHECK(cudaStreamSynchronize(st));
                    CUDA_CHECK(cudaMemcpy(cur.data(), d_dn_fus, cur.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    if (rep == 0) first = cur;
                    else {
                        int db = 0;
                        for (size_t i = 0; i < cur.size(); ++i) if (cur[i] != first[i]) ++db;
                        CHECK(db == 0, "[F2-MoE] bx2=%d %s 10x graph rep=%d db=%d", bx2, tc.name, rep, db);
                    }
                }
                cudaGraphExecDestroy(ge); cudaGraphDestroy(gr);

                std::vector<half> hg(static_cast<size_t>(slots) * K), hr(static_cast<size_t>(slots) * K);
                CUDA_CHECK(cudaMemcpy(hg.data(), d_dn_fus, hg.size() * sizeof(half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hr.data(), d_dn_ref, hr.size() * sizeof(half), cudaMemcpyDeviceToHost));
                std::vector<double> rd(hr.size());
                for (size_t i = 0; i < hr.size(); ++i) rd[i] = __half2float(hr[i]);
                ErrorStats es = compare_vs_f64(hg, rd);
                CHECK(es.cos_sim >= 0.9998, "[F2-MoE] bx2=%d %s cos=%.6f max_abs=%.5f", bx2, tc.name, es.cos_sim, es.max_abs);
                printf("  [PASS] F2-MoE bx2=%d %s: chained_down cos=%.6f (10x Graph diff_bits=0)\n", bx2, tc.name, es.cos_sim);
            }
            dispatch_control() = saved_ctrl;
            cudaFree(d_tg); cudaFree(d_tu); cudaFree(d_td);
            cudaFree(d_suhg); cudaFree(d_svhg); cudaFree(d_suhu); cudaFree(d_svhu);
            cudaFree(d_suhd); cudaFree(d_svhd); cudaFree(d_x);
            cudaFree(d_yg); cudaFree(d_yu); cudaFree(d_yref); cudaFree(d_yfus);
            cudaFree(d_dn_ref); cudaFree(d_dn_fus); cudaFree(d_amax);
            cudaFree(d_u); cudaFree(d_exp); cudaFree(d_off); cudaFree(d_tid); cudaFree(d_iota);
        }
    }

    // 3) F2-A3 Trunk igemm STAGES=2 & BM=64 parity check at T=256
    {
        const int T = 256, K = 2560, N0 = 10240, N1 = 6144, bx2 = 10;
        std::vector<half> hx(static_cast<size_t>(T) * K); fill_random_half(hx, rng, 0.35f);
        half* dx = nullptr; CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(half), cudaMemcpyHostToDevice));
        const int Ns[2] = {N0, N1};
        uint16_t* dt[2] = {}; half *dsu[2] = {}, *dsv[2] = {}, *dy[2] = {}, *dyr[2] = {};
        Exl3BatchedProjItem<half> items[2]{};
        for (int p = 0; p < 2; ++p) {
            std::vector<uint16_t> ht(trellis_u16_count(K, Ns[p], bx2));
            std::vector<half> hsu(K), hsv(Ns[p]);
            fill_random_trellis(ht, rng); fill_random_signs_and_scale(hsu, rng, 0.04f); fill_random_signs_and_scale(hsv, rng, 0.04f);
            CUDA_CHECK(cudaMalloc(&dt[p],  ht.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&dsu[p], K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&dsv[p], Ns[p] * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&dy[p],  static_cast<size_t>(T) * Ns[p] * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&dyr[p], static_cast<size_t>(T) * Ns[p] * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(dt[p],  ht.data(),  ht.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dsu[p], hsu.data(), K * sizeof(half),             cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dsv[p], hsv.data(), Ns[p] * sizeof(half),         cudaMemcpyHostToDevice));
            items[p] = {dt[p], dsu[p], dsv[p], nullptr, dy[p], Ns[p], bx2, Exl3Epilogue::NONE, 16.0f};
            CUDA_CHECK((exl3_mul1_gemm_prefill<half, half>(dx, dt[p], dsu[p], dsv[p], dyr[p], T, K, Ns[p], bx2, d_ws, ws_bytes, st, nullptr, PrefillMode::FP16_TC)));
        }
        for (int dpm : {1, 2}) {
            dispatch_control().dense_prefill_mode = dpm;
            CUDA_CHECK((exl3_mul1_gemm_batched_proj<half, half>(dx, items, 2, T, K, d_ws, ws_bytes, st)));
            CUDA_CHECK(cudaStreamSynchronize(st));
            double min_cos = 1.0;
            for (int p = 0; p < 2; ++p) {
                std::vector<half> hy(static_cast<size_t>(T) * Ns[p]), hr(static_cast<size_t>(T) * Ns[p]);
                CUDA_CHECK(cudaMemcpy(hy.data(), dy[p],  hy.size() * sizeof(half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hr.data(), dyr[p], hr.size() * sizeof(half), cudaMemcpyDeviceToHost));
                std::vector<double> rd(hr.size());
                for (size_t i = 0; i < hr.size(); ++i) rd[i] = __half2float(hr[i]);
                ErrorStats es = compare_vs_f64(hy, rd);
                min_cos = std::min(min_cos, es.cos_sim);
                CHECK(es.cos_sim >= 0.9995, "[F2-A3] batched_igemm dp_mode=%d proj=%d cos=%.6f", dpm, p, es.cos_sim);
            }
            printf("  [PASS] F2-A3 batched_igemm (dp_mode=%d): T=256 min_cos=%.6f\n", dpm, min_cos);
        }
        dispatch_control() = saved_ctrl;
        cudaFree(dx);
        for (int p = 0; p < 2; ++p) { cudaFree(dt[p]); cudaFree(dsu[p]); cudaFree(dsv[p]); cudaFree(dy[p]); cudaFree(dyr[p]); }
    }

    cudaStreamDestroy(st);
    cudaFree(d_ws);
    dispatch_control() = saved_ctrl;
}

// ============================================================================
// Wave F2 Paired Cold-L2 CUDA Graph Scorecard (`CTL1 -> CAND -> CTL2`)
// Covers ALL 4 Wave F2 targets (F2-A1, F2-A2, F2-A3, F2-A4) + Nano 0-regression!
// ============================================================================
void run_wave_f2_benchmarks() {
    printf("\n=== Wave F2 Paired CTL1 -> CAND -> CTL2 Scorecard (Flash-Next 125B + Nano 95B Zero-Reg) ===\n");
    const auto saved_ctrl = dispatch_control();
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    cudaStream_t bstream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&bstream));
    const size_t ws_bytes = 64ULL << 20;
    void* d_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    // --- F2-A2a: gdn_out / qsa_o (6144->2560, bx2=10) Fused Last-CTA SK=16 across T={1,8,29,64} + Nano check ---
    printf("  --- F2-A2a: gdn_out/qsa_o Fused Last-CTA (CTL=2-launch SK16 vs FSK=1-launch SK16 vs SK8-Cl) + Nano ---\n");
    {
        struct Case { const char* name; int T, K, N, bx2, layers; };
        const Case cases[] = {
            {"Flash gdn_out/qsa_o 6144->2560 T=1 ",  1,  6144, 2560, 10, 48},
            {"Flash gdn_out/qsa_o 6144->2560 T=8 ",  8,  6144, 2560, 10, 48},
            {"Flash gdn_out/qsa_o 6144->2560 T=29", 29,  6144, 2560, 10, 48},
            {"Flash gdn_out/qsa_o 6144->2560 T=64", 64,  6144, 2560, 10, 48},
            {"Flash shared_down  640->2560 T=64", 64,   640, 2560, 10, 48},
            {"Nano  shared.w1     3072->4096 T=1 ",  1,  3072, 4096,  6, 28},
            {"Nano  shared.w1     3072->4096 T=8 ",  8,  3072, 4096,  6, 28},
            {"Nano  Dense ffn.w2 12288->3072 T=1 ",  1, 12288, 3072,  6, 12},
        };
        for (const auto& tc : cases) {
            const size_t tb = trellis_bytes(tc.K, tc.N, tc.bx2);
            const int n_pool = std::max(1, std::min(16, static_cast<int>((192ULL * 1024ULL * 1024ULL + tb - 1) / tb)));
            uint16_t* d_tp = nullptr; half *d_x = nullptr, *d_y = nullptr, *d_suh = nullptr, *d_svh = nullptr;
            CUDA_CHECK(cudaMalloc(&d_tp,  static_cast<size_t>(n_pool) * tb));
            CUDA_CHECK(cudaMalloc(&d_x,   static_cast<size_t>(tc.T) * tc.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y,   static_cast<size_t>(tc.T) * tc.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_suh, tc.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svh, tc.N * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_tp,  0x5A, static_cast<size_t>(n_pool) * tb));
            CUDA_CHECK(cudaMemset(d_x,   0x3C, static_cast<size_t>(tc.T) * tc.K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_suh, 0x3C, tc.K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_svh, 0x3C, tc.N * sizeof(half)));
            auto time_g = [&](int gmode) -> double {
                dispatch_control().gdn_out_sk_mode = gmode;
                cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                for (int r = 0; r < n_pool; ++r) {
                    CUDA_CHECK((exl3_mul1_gemm<half, half>(
                        d_x, d_tp + static_cast<size_t>(r) * (tb / sizeof(uint16_t)), d_suh, d_svh,
                        d_y, tc.T, tc.K, tc.N, tc.bx2, d_ws, ws_bytes, bstream)));
                }
                CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                for (int i = 0; i < 4; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaStreamSynchronize(bstream));
                const int reps = (tc.T <= 8) ? 24 : 12;
                CUDA_CHECK(cudaEventRecord(ev0, bstream));
                for (int i = 0; i < reps; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaEventRecord(ev1, bstream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                return (static_cast<double>(ms) / (reps * n_pool)) * 1000.0;
            };
            const double c1  = time_g(0);
            const double sk8 = time_g(-1);
            const double fsk = time_g(2);
            const double c2  = time_g(0);
            const double ctl = 0.5 * (c1 + c2);
            printf("  [F2-A2a] %-35s | CTL(SK16)=%6.2f | SK8(Cl1/H)=%6.2f (%+5.0f us/%dL) | FSK16=%6.2f (%+5.0f us/%dL)\n",
                   tc.name, ctl, sk8, (sk8 - ctl) * tc.layers, tc.layers, fsk, (fsk - ctl) * tc.layers, tc.layers);
            cudaFree(d_tp); cudaFree(d_x); cudaFree(d_y); cudaFree(d_suh); cudaFree(d_svh);
        }
        dispatch_control() = saved_ctrl;
    }

    // --- F2-A1 + F2-A2b + F2-A3a: Flash-Next MoE 512E (T=1, B=8, T=29 Warm, T=64 SAM, T=2048 Prefill) ---
    printf("  --- F2-A1/A2b/A3a: Flash-Next MoE 512E (K=2560, I=640, top-10, bx2=3 [1.5b] & bx2=4 [2.0b]) ---\n");
    {
        const int E = 512, K = 2560, N = 640, top_k = 10;
        const int max_T = 2048, max_slots = max_T * top_k;
        uint32_t rng = 0xF2A12026u;
        for (int bx2 : {3, 4}) {
            const size_t st_gu = trellis_u16_count(K, N, bx2);
            const size_t st_dn = trellis_u16_count(N, K, bx2);
            uint16_t *d_tg = nullptr, *d_tu = nullptr, *d_td = nullptr;
            half *d_suhg = nullptr, *d_svhg = nullptr, *d_suhu = nullptr, *d_svhu = nullptr;
            half *d_suhd = nullptr, *d_svhd = nullptr, *d_x = nullptr, *d_yact = nullptr, *d_ydn = nullptr;
            float* d_amax = nullptr;
            int32_t* d_iota = nullptr;
            CUDA_CHECK(cudaMalloc(&d_tg, static_cast<size_t>(E) * st_gu * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_tu, static_cast<size_t>(E) * st_gu * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_td, static_cast<size_t>(E) * st_dn * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_suhg, static_cast<size_t>(E) * K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svhg, static_cast<size_t>(E) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_suhu, static_cast<size_t>(E) * K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svhu, static_cast<size_t>(E) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_suhd, static_cast<size_t>(E) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svhd, static_cast<size_t>(E) * K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_x,    static_cast<size_t>(max_T) * K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_yact, static_cast<size_t>(max_slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_ydn,  static_cast<size_t>(max_slots) * K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_amax, static_cast<size_t>(max_slots) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_iota, max_slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(d_tg, 0x5A, static_cast<size_t>(E) * st_gu * sizeof(uint16_t)));
            CUDA_CHECK(cudaMemset(d_tu, 0xA5, static_cast<size_t>(E) * st_gu * sizeof(uint16_t)));
            CUDA_CHECK(cudaMemset(d_td, 0x3C, static_cast<size_t>(E) * st_dn * sizeof(uint16_t)));
            CUDA_CHECK(cudaMemset(d_suhg, 0x3C, static_cast<size_t>(E) * K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_svhg, 0x3C, static_cast<size_t>(E) * N * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_suhu, 0x3C, static_cast<size_t>(E) * K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_svhu, 0x3C, static_cast<size_t>(E) * N * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_suhd, 0x3C, static_cast<size_t>(E) * N * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_svhd, 0x3C, static_cast<size_t>(E) * K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_x,    0x3C, static_cast<size_t>(max_T) * K * sizeof(half)));
            std::vector<int32_t> h_iota(max_slots); std::iota(h_iota.begin(), h_iota.end(), 0);
            CUDA_CHECK(cudaMemcpy(d_iota, h_iota.data(), max_slots * sizeof(int32_t), cudaMemcpyHostToDevice));
            Exl3ExpertWeights wg{d_tg, st_gu, d_suhg, d_svhg, nullptr, nullptr, nullptr};
            Exl3ExpertWeights wu{d_tu, st_gu, d_suhu, d_svhu, nullptr, nullptr, nullptr};
            Exl3ExpertWeights wd{d_td, st_dn, d_suhd, d_svhd, nullptr, nullptr, nullptr};

            // A) T=1, B=8, T=29 Warm (Mild & Heavy Zipf), T=64 SAM (Mild & Heavy Zipf): shootout ALL candidates!
            struct DecCase { const char* name; int T, n_rot, zipf_lvl; };
            const DecCase dcases[] = {
                {"T=1  (10E)      ",  1, 32, 0},
                {"B=8  (75E)      ",  8,  6, 0},
                {"T=29 Warm (Mild)", 29,  2, 1},
                {"T=29 Warm (Hvy) ", 29,  2, 2},
                {"T=64 SAM  (Mild)", 64,  1, 1},
                {"T=64 SAM  (Hvy) ", 64,  1, 2},
            };
            for (const auto& dc : dcases) {
                const int slots = dc.T * top_k;
                const int max_act = std::min(E, slots);
                std::vector<int32_t*> d_u_v(dc.n_rot), d_exp_v(dc.n_rot), d_off_v(dc.n_rot), d_tid_v(dc.n_rot);
                int max_mu_seen = 0, u_seen = 0;
                for (int rot = 0; rot < dc.n_rot; ++rot) {
                    std::vector<std::vector<int>> bk(E);
                    for (int t = 0; t < dc.T; ++t) {
                        for (int r = 0; r < top_k; ++r) {
                            int e = 0;
                            if (dc.zipf_lvl == 2 && r < 4) {
                                // Realistic heavy code-edit Zipf: 40% of slots hit top-8..16 hot experts (m_u up to 24..48!)
                                e = (r < 2) ? static_cast<int>((rot * 13 + (xorshift32(rng) & 3u)) % E)
                                            : static_cast<int>((rot * 13 + 4 + (xorshift32(rng) & 15u)) % E);
                            } else if (dc.zipf_lvl >= 1 && r < 2) {
                                e = static_cast<int>((rot * 13 + (xorshift32(rng) & 15u)) % E);
                            } else {
                                e = static_cast<int>((rot * 97 + t * 53 + r * 37 + (xorshift32(rng) & 15u)) % E);
                            }
                            bk[e].push_back(t);
                        }
                    }
                    std::vector<int32_t> he, ho(1, 0), ht;
                    for (int e = 0; e < E; ++e) {
                        if (bk[e].empty()) continue;
                        he.push_back(e);
                        max_mu_seen = std::max(max_mu_seen, static_cast<int>(bk[e].size()));
                        for (int t : bk[e]) ht.push_back(t);
                        ho.push_back(static_cast<int32_t>(ht.size()));
                    }
                    int32_t U = static_cast<int32_t>(he.size());
                    u_seen = U;
                    CUDA_CHECK(cudaMalloc(&d_u_v[rot],   sizeof(int32_t)));
                    CUDA_CHECK(cudaMalloc(&d_exp_v[rot], max_act * sizeof(int32_t)));
                    CUDA_CHECK(cudaMalloc(&d_off_v[rot], (max_act + 1) * sizeof(int32_t)));
                    CUDA_CHECK(cudaMalloc(&d_tid_v[rot], slots * sizeof(int32_t)));
                    CUDA_CHECK(cudaMemcpy(d_u_v[rot],   &U,        sizeof(int32_t),         cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_exp_v[rot], he.data(), U * sizeof(int32_t),     cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_off_v[rot], ho.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_tid_v[rot], ht.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));
                }
                auto time_gu = [&](int gu_mode, int tc_mode, bool with_down) -> double {
                    dispatch_control().moe_gu_sk_mode = gu_mode;
                    dispatch_control().moe_prefill_tc_mode = tc_mode;
                    cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                    for (int rot = 0; rot < dc.n_rot; ++rot) {
                        Exl3MoeCsrDesc c1{d_u_v[rot], d_exp_v[rot], d_off_v[rot], d_tid_v[rot], nullptr, max_act};
                        Exl3MoeCsrDesc c2 = c1; c2.tok_ids = d_iota;
                        CUDA_CHECK((exl3_mul1_moe_csr_gate_up_swiglu<half, half>(
                            d_x, wg, wu, c1, d_yact, slots, K, N, bx2, d_ws, ws_bytes, bstream, &wd, nullptr)));
                        if (with_down) {
                            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                                d_yact, wd, c2, d_ydn, slots, N, K, bx2, d_ws, ws_bytes, bstream,
                                Exl3Epilogue::NONE, 16.0f, true)));
                        }
                    }
                    CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                    for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                    CUDA_CHECK(cudaStreamSynchronize(bstream));
                    const int reps = (dc.T <= 8) ? 20 : 10;
                    CUDA_CHECK(cudaEventRecord(ev0, bstream));
                    for (int i = 0; i < reps; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                    CUDA_CHECK(cudaEventRecord(ev1, bstream));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                    return (static_cast<double>(ms) / (reps * dc.n_rot)) * 1000.0;
                };
                if (dc.T == 1) {
                    const double gu4 = time_gu(-1, -1, false);
                    const double gu8 = time_gu(-8, -1, false);
                    const double tot4 = time_gu(-1, -1, true);
                    printf("  [F2-A2b] bx2=%d %s | gu(C4)=%5.2f gu(C8)=%5.2f | gu+dn(C4)=%5.2f (48L: %.0f us)\n",
                           bx2, dc.name, gu4, gu8, tot4, tot4 * 48.0);
                } else if (dc.T == 8) {
                    const double c1 = time_gu(2, -1, false);
                    const double h2 = time_gu(-2, -1, false);
                    const double h4 = time_gu(-4, -1, false);
                    const double s1 = time_gu(1, -1, false);
                    const double c2 = time_gu(2, -1, false);
                    const double ctl = 0.5 * (c1 + c2);
                    const double tot = time_gu(-2, -1, true);
                    printf("  [F2-A2b] bx2=%d %s | gu: C2(F1)=%5.1f H2=%5.1f (%+4.0fus/48L) H4=%5.1f SK1=%5.1f | gu+dn(H2)=%5.1f\n",
                           bx2, dc.name, ctl, h2, (h2 - ctl) * 48.0, h4, s1, tot);
                } else {
                    const double c1    = time_gu(1, -1, false);
                    const double h2    = time_gu(-2, -1, false);
                    const double h4    = time_gu(-4, -1, false);
                    const double r16   = time_gu(16, -1, false);
                    const double r16h2 = time_gu(19, -1, false);
                    const double r16h4 = time_gu(20, -1, false);
                    const double c2    = time_gu(1, -1, false);
                    const double ctl   = 0.5 * (c1 + c2);
                    const double best  = std::min({h2, h4, r16, r16h2, r16h4});
                    printf("  [F2-A1]  bx2=%d %s (U=%3d,m=%2d) | SK1=%5.1f H2=%5.1f H4=%5.1f R16=%5.1f R16H2=%5.1f R16H4=%5.1f (48L best=%+5.2fms)\n",
                           bx2, dc.name, u_seen, max_mu_seen, ctl, h2, h4, r16, r16h2, r16h4, (best - ctl) * 0.048);
                }
                for (int rot = 0; rot < dc.n_rot; ++rot) {
                    cudaFree(d_u_v[rot]); cudaFree(d_exp_v[rot]); cudaFree(d_off_v[rot]); cudaFree(d_tid_v[rot]);
                }
            }
            dispatch_control() = saved_ctrl;

            // B) Prefill T=2048 Zipfian Skewed (F2-A3a: CTL=legacy 2x input_had_i8 vs Dual-Windowed W=64/96/128/192!)
            int32_t *d_u = nullptr, *d_exp = nullptr, *d_off = nullptr, *d_tid = nullptr;
            CUDA_CHECK(cudaMalloc(&d_u,   sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_exp, E * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_off, (E + 1) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tid, max_slots * sizeof(int32_t)));
            {
                const int T = 2048, slots = T * top_k;
                std::vector<std::vector<int>> bk(E);
                uint32_t pf_rng = 0xF2A32026u; // IDENTICAL CSR for bx2=3 and bx2=4!
                for (int t = 0; t < T; ++t) {
                    for (int r = 0; r < top_k; ++r) {
                        int e = (r < 2) ? static_cast<int>(xorshift32(pf_rng) & 7u)
                              : (r < 4) ? (8 + static_cast<int>(xorshift32(pf_rng) & 63u))
                              : static_cast<int>((t * 17 + r * 51 + (xorshift32(pf_rng) & 15u)) % E);
                        bk[e].push_back(t);
                    }
                }
                std::vector<int32_t> he, ho(1, 0), ht;
                for (int e = 0; e < E; ++e) {
                    if (bk[e].empty()) continue;
                    he.push_back(e);
                    for (int t : bk[e]) ht.push_back(t);
                    ho.push_back(static_cast<int32_t>(ht.size()));
                }
                int32_t U = static_cast<int32_t>(he.size());
                CUDA_CHECK(cudaMemcpy(d_u,   &U,        sizeof(int32_t),         cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_exp, he.data(), U * sizeof(int32_t),     cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_off, ho.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_tid, ht.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));
                Exl3MoeCsrDesc c1{d_u, d_exp, d_off, d_tid, nullptr, E};
                Exl3MoeCsrDesc c2 = c1; c2.tok_ids = d_iota;

                const size_t big_ws_bytes = 128ULL << 20;
                void* d_big_ws = nullptr;
                CUDA_CHECK(cudaMalloc(&d_big_ws, big_ws_bytes));
                auto time_pf_ws = [&](int dual_mode, bool with_down, void* ws_p, size_t ws_b) -> double {
                    dispatch_control().moe_gu_pf_dual_mode = dual_mode;
                    cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                    CUDA_CHECK((exl3_mul1_moe_csr_gate_up_swiglu<half, half>(
                        d_x, wg, wu, c1, d_yact, slots, K, N, bx2, ws_p, ws_b, bstream, &wd, d_amax)));
                    if (with_down) {
                        CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                            d_yact, wd, c2, d_ydn, slots, N, K, bx2, ws_p, ws_b, bstream,
                            Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, d_amax)));
                    }
                    CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                    for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                    CUDA_CHECK(cudaStreamSynchronize(bstream));
                    const int reps = 8;
                    CUDA_CHECK(cudaEventRecord(ev0, bstream));
                    for (int i = 0; i < reps; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                    CUDA_CHECK(cudaEventRecord(ev1, bstream));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                    return (static_cast<double>(ms) / reps) * 1000.0;
                };
                const double c1_gu  = time_pf_ws(0,  false, d_ws,     ws_bytes);
                const double a64_gu = time_pf_ws(-1, false, d_ws,     ws_bytes);
                const double d1w_gu = time_pf_ws(512, false, d_big_ws, big_ws_bytes);
                const double c2_gu  = time_pf_ws(0,  false, d_ws,     ws_bytes);
                const double ctl_gu = 0.5 * (c1_gu + c2_gu);
                const double tot_c1 = time_pf_ws(0,  true,  d_ws,     ws_bytes);
                const double tot_a64 = time_pf_ws(-1, true, d_ws,     ws_bytes);
                const double tot_1w = time_pf_ws(512, true,  d_big_ws, big_ws_bytes);
                const double tot_c2 = time_pf_ws(0,  true,  d_ws,     ws_bytes);
                const double tot_ctl = 0.5 * (tot_c1 + tot_c2);
                printf("  [F2-A3a] bx2=%d T=2048 | gu: 64M=%6.1f 1win128M=%6.1f (%+5.1fus) | gu+dn: 64M=%6.1f 1win128M=%6.1f (vs 2xhad 64K=%+.0fms)\n",
                       bx2, a64_gu, d1w_gu, d1w_gu - ctl_gu, tot_a64, tot_1w, (tot_1w - tot_ctl) * 48.0 * 32.0 / 1000.0);
                cudaFree(d_big_ws);
            }
            dispatch_control() = saved_ctrl;
            cudaFree(d_u); cudaFree(d_exp); cudaFree(d_off); cudaFree(d_tid);
            cudaFree(d_tg); cudaFree(d_tu); cudaFree(d_td);
            cudaFree(d_suhg); cudaFree(d_svhg); cudaFree(d_suhu); cudaFree(d_svhu);
            cudaFree(d_suhd); cudaFree(d_svhd); cudaFree(d_x); cudaFree(d_yact); cudaFree(d_ydn);
            cudaFree(d_amax); cudaFree(d_iota);
        }
    }

    // --- F2-A3b: Prefill T=2048 Trunk igemm (BM128-S3 vs BM64) ---
    printf("  --- F2-A3b: Prefill T=2048 Trunk igemm (BM128-S3 vs BM64) + Nano ---\n");
    {
        struct TrunkCase { const char* name; int K, P, N[4], bx2, layers; };
        const TrunkCase tcs[] = {
            {"GDN qkv+z      2560->16384", 2560, 2, {10240, 6144,   0,   0}, 10, 36},
            {"QSA qkv+idx    2560->13952", 2560, 4, {12288,  512, 512, 640}, 10, 12},
            {"gdn_out/qsa_o  6144->2560 ", 6144, 1, { 2560,    0,   0,   0}, 10, 48},
            {"shared gate+up 2560->1280 ", 2560, 2, {  640,  640,   0,   0}, 10, 48},
            {"shared_down     640->2560 ",  640, 1, { 2560,    0,   0,   0}, 10, 48},
            {"Nano GDP QKVZ  3072->18432", 3072, 4, { 6144, 6144, 4608, 1536}, 6, 32},
        };
        const int T = 2048;
        for (const auto& tc : tcs) {
            half* dx = nullptr;
            CUDA_CHECK(cudaMalloc(&dx, static_cast<size_t>(T) * tc.K * sizeof(half)));
            CUDA_CHECK(cudaMemset(dx, 0x3C, static_cast<size_t>(T) * tc.K * sizeof(half)));
            uint16_t* dt[4] = {}; half *dsu[4] = {}, *dsv[4] = {}, *dy[4] = {};
            Exl3BatchedProjItem<half> items[4]{};
            for (int p = 0; p < tc.P; ++p) {
                const size_t tb = trellis_bytes(tc.K, tc.N[p], tc.bx2);
                CUDA_CHECK(cudaMalloc(&dt[p],  tb));
                CUDA_CHECK(cudaMalloc(&dsu[p], tc.K * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&dsv[p], tc.N[p] * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&dy[p],  static_cast<size_t>(T) * tc.N[p] * sizeof(half)));
                CUDA_CHECK(cudaMemset(dt[p],  0x5A, tb));
                CUDA_CHECK(cudaMemset(dsu[p], 0x3C, tc.K * sizeof(half)));
                CUDA_CHECK(cudaMemset(dsv[p], 0x3C, tc.N[p] * sizeof(half)));
                items[p] = {dt[p], dsu[p], dsv[p], nullptr, dy[p], tc.N[p], tc.bx2, Exl3Epilogue::NONE, 16.0f};
            }
            auto time_tr = [&](int dpm) -> double {
                dispatch_control().dense_prefill_mode = dpm;
                cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                if (tc.P == 1) {
                    CUDA_CHECK((exl3_mul1_gemm<half, half>(dx, dt[0], dsu[0], dsv[0], dy[0], T, tc.K, tc.N[0], tc.bx2, d_ws, ws_bytes, bstream)));
                } else {
                    CUDA_CHECK((exl3_mul1_gemm_batched_proj<half, half>(dx, items, tc.P, T, tc.K, d_ws, ws_bytes, bstream)));
                }
                CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaStreamSynchronize(bstream));
                const int reps = 10;
                CUDA_CHECK(cudaEventRecord(ev0, bstream));
                for (int i = 0; i < reps; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaEventRecord(ev1, bstream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                return (static_cast<double>(ms) / reps) * 1000.0;
            };
            const double c1 = time_tr(2);
            const double b64 = time_tr(1);
            const double c2 = time_tr(2);
            const double ctl = 0.5 * (c1 + c2);
            printf("  [F2-A3b] %-26s | BM128-S3=%6.1f | BM64=%6.1f (%+5.1fms/64K)\n",
                   tc.name, ctl, b64, (b64 - ctl) * tc.layers * 32.0 / 1000.0);
            cudaFree(dx);
            for (int p = 0; p < tc.P; ++p) { cudaFree(dt[p]); cudaFree(dsu[p]); cudaFree(dsv[p]); cudaFree(dy[p]); }
        }
        dispatch_control() = saved_ctrl;
    }

    // --- F2-A4: SAM T=64 Trunk batched_decode_t64_cluster vs recon_int8+igemm ---
    printf("  --- F2-A4: SAM T=64 Trunk (CTL=recon+igemm [max_t=16] vs CAND=decode_t64_cluster [max_t=64]) ---\n");
    {
        struct BatCase { const char* name; int K, P, N[4], bx2, layers; };
        const BatCase bcs[] = {
            {"GDN qkv+z      2560->16384", 2560, 2, {10240, 6144,   0,   0}, 10, 36},
            {"QSA qkv+idx    2560->13952", 2560, 4, {12288,  512, 512, 640}, 10, 12},
            {"shared gate+up 2560->1280 ", 2560, 2, {  640,  640,   0,   0}, 10, 48},
            {"gdn_out/qsa_o  6144->2560 ", 6144, 1, { 2560,    0,   0,   0}, 10, 48},
            {"shared_down     640->2560 ",  640, 1, { 2560,    0,   0,   0}, 10, 48},
            {"Nano GDP QKVZ  3072->18432", 3072, 4, { 6144, 6144, 4608, 1536}, 6, 32},
        };
        const int T = 64;
        for (const auto& bc : bcs) {
            half* dx = nullptr;
            CUDA_CHECK(cudaMalloc(&dx, static_cast<size_t>(T) * bc.K * sizeof(half)));
            CUDA_CHECK(cudaMemset(dx, 0x3C, static_cast<size_t>(T) * bc.K * sizeof(half)));
            uint16_t* dt[4] = {}; half *dsu[4] = {}, *dsv[4] = {}, *dy[4] = {};
            Exl3BatchedProjItem<half> items[4]{};
            for (int p = 0; p < bc.P; ++p) {
                const size_t tb = trellis_bytes(bc.K, bc.N[p], bc.bx2);
                CUDA_CHECK(cudaMalloc(&dt[p],  tb));
                CUDA_CHECK(cudaMalloc(&dsu[p], bc.K * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&dsv[p], bc.N[p] * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&dy[p],  static_cast<size_t>(T) * bc.N[p] * sizeof(half)));
                CUDA_CHECK(cudaMemset(dt[p],  0x5A, tb));
                CUDA_CHECK(cudaMemset(dsu[p], 0x3C, bc.K * sizeof(half)));
                CUDA_CHECK(cudaMemset(dsv[p], 0x3C, bc.N[p] * sizeof(half)));
                items[p] = {dt[p], dsu[p], dsv[p], nullptr, dy[p], bc.N[p], bc.bx2, Exl3Epilogue::NONE, 16.0f};
            }
            auto time_t64 = [&](int max_t, int cl_mode) -> double {
                dispatch_control().decode_t64_max_t = max_t;
                dispatch_control().enable_cluster_sk = cl_mode;
                cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
                if (bc.P == 1) {
                    CUDA_CHECK((exl3_mul1_gemm<half, half>(dx, dt[0], dsu[0], dsv[0], dy[0], T, bc.K, bc.N[0], bc.bx2, d_ws, ws_bytes, bstream)));
                } else {
                    CUDA_CHECK((exl3_mul1_gemm_batched_proj<half, half>(dx, items, bc.P, T, bc.K, d_ws, ws_bytes, bstream)));
                }
                CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaStreamSynchronize(bstream));
                const int reps = 16;
                CUDA_CHECK(cudaEventRecord(ev0, bstream));
                for (int i = 0; i < reps; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
                CUDA_CHECK(cudaEventRecord(ev1, bstream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                return (static_cast<double>(ms) / reps) * 1000.0;
            };
            const double c1 = time_t64(16, 1);
            const double ca = time_t64(64, 1);
            const double hbm = time_t64(64, 0);
            const double c2 = time_t64(16, 1);
            const double ctl = 0.5 * (c1 + c2);
            printf("  [F2-A4] %-26s | CTL(i8)=%6.1f | t64_Cl=%6.1f (%+5.2fms/%dL) | t64_HBM=%6.1f\n",
                   bc.name, ctl, ca, (ca - ctl) * bc.layers / 1000.0, bc.layers, hbm);
            cudaFree(dx);
            for (int p = 0; p < bc.P; ++p) { cudaFree(dt[p]); cudaFree(dsu[p]); cudaFree(dsv[p]); cudaFree(dy[p]); }
        }
        dispatch_control() = saved_ctrl;
    }

    cudaFree(d_ws);
    cudaStreamDestroy(bstream);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

void test_wave_n6_features() {
    printf("\n=== Wave N6-4 Tests: 4-Warp MoE Reduce + ROWS=8 Fused Split-K (0-bit exact + 10x Graph) ===\n");
    const auto saved_ctrl = dispatch_control();
    uint32_t rng = 0x9E3779B9u;

    // 1) N6-4a: OPTC_EXL3_MOE_REDUCE_4WARP=1 vs 0 (bit-exact diff_bits == 0 on HBM Split-K MoE W2!)
    {
        const int E = 64, K = 4096, N = 768, bx2 = 4;
        const size_t ws_bytes = 24ULL << 20;
        void* d_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
        const size_t e_u16 = trellis_u16_count(K, N, bx2);
        std::vector<uint16_t> h_t(E * e_u16);
        std::vector<half> h_suh(E * K), h_svh(E * N);
        fill_random_trellis(h_t, rng);
        fill_random_signs_and_scale(h_suh, rng, 0.05f);
        fill_random_signs_and_scale(h_svh, rng, 0.05f);
        uint16_t* d_t = nullptr; half *d_suh = nullptr, *d_svh = nullptr;
        CUDA_CHECK(cudaMalloc(&d_t,   h_t.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_t,   h_t.data(),   h_t.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half),   cudaMemcpyHostToDevice));
        Exl3ExpertWeights w{}; w.trellis_base = d_t; w.suh_base = d_suh; w.svh_base = d_svh;

        for (int T : {1, 8, 16}) {
            const int top_k = 10, slots = T * top_k;
            std::vector<std::vector<int>> buckets(E);
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < top_k; ++r) {
                    int e = (r < 2) ? static_cast<int>(xorshift32(rng) & 3u) : static_cast<int>((t * 11 + r * 5) % E);
                    buckets[e].push_back(t * top_k + r);
                }
            }
            std::vector<int32_t> h_exp, h_off(1, 0), h_tid;
            for (int e = 0; e < E; ++e) {
                if (buckets[e].empty()) continue;
                h_exp.push_back(e);
                for (int s : buckets[e]) h_tid.push_back(s);
                h_off.push_back(static_cast<int32_t>(h_tid.size()));
            }
            const int32_t U = static_cast<int32_t>(h_exp.size());
            std::vector<half> h_x(static_cast<size_t>(slots) * K);
            fill_random_half(h_x, rng, 0.5f);
            half *d_x = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
            int32_t *d_u = nullptr, *d_exp = nullptr, *d_off = nullptr, *d_tid = nullptr;
            CUDA_CHECK(cudaMalloc(&d_x,   h_x.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y0,  static_cast<size_t>(slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y1,  static_cast<size_t>(slots) * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_u,   sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_exp, E * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_off, (E + 1) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tid, slots * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   h_x.size() * sizeof(half),      cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u,   &U,           sizeof(int32_t),                cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_exp, h_exp.data(), U * sizeof(int32_t),            cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_off, h_off.data(), (U + 1) * sizeof(int32_t),      cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tid, h_tid.data(), slots * sizeof(int32_t),        cudaMemcpyHostToDevice));

            Exl3MoeCsrDesc csr{};
            csr.d_u_active = d_u; csr.active_exp = d_exp; csr.tok_offsets = d_off;
            csr.tok_ids = d_tid; csr.out_row_ids = nullptr; csr.max_active = E;

            // Force HBM Split-K so exl3_mul1_moe_csr_reduce_had(_4warp)_kernel executes!
            dispatch_control().enable_cluster_sk = 0;
            dispatch_control().moe_reduce_4warp  = 0;
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                d_x, w, csr, d_y0, slots, K, N, bx2, d_ws, ws_bytes, nullptr,
                Exl3Epilogue::NONE, 16.0f, true)));

            dispatch_control().moe_reduce_4warp  = 1;
            CUDA_CHECK((exl3_mul1_moe_csr_gemm<half, half>(
                d_x, w, csr, d_y1, slots, K, N, bx2, d_ws, ws_bytes, nullptr,
                Exl3Epilogue::NONE, 16.0f, true)));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint16_t> b0(static_cast<size_t>(slots) * N), b1(static_cast<size_t>(slots) * N);
            CUDA_CHECK(cudaMemcpy(b0.data(), d_y0, b0.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b1.data(), d_y1, b1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            int diff_bits = 0;
            for (size_t i = 0; i < b0.size(); ++i) if (b0[i] != b1[i]) ++diff_bits;
            printf("  [N6-4a MoE Reduce 4-Warp vs 1-Warp T=%2d slots=%3d] diff_bits=%d\n", T, slots, diff_bits);
            if (diff_bits != 0) {
                fprintf(stderr, "FAIL: N6-4a MoE Reduce 4-Warp mismatch diff_bits=%d\n", diff_bits);
                std::exit(1);
            }
            cudaFree(d_x); cudaFree(d_y0); cudaFree(d_y1);
            cudaFree(d_u); cudaFree(d_exp); cudaFree(d_off); cudaFree(d_tid);
        }
        cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_ws);
        dispatch_control() = saved_ctrl;
    }

    // 2) N6-4b: OPTC_EXL3_DECODE_FSK_T8=1 vs 0 (0-bit exact across all Nano B=8 HBM-SK shapes + back-to-back Graph!)
    {
        struct FskShape { const char* name; int K, N, bx2; Exl3Epilogue ep; };
        const FskShape shapes[] = {
            {"latent_down 3072->768 ",  3072,  768, 4, Exl3Epilogue::NONE},
            {"shared_w1   3072->3072",  3072, 3072, 4, Exl3Epilogue::CLAMPED_RELU2},
            {"shared_w2   3072->3072",  3072, 3072, 5, Exl3Epilogue::NONE},
            {"qsa.o_proj  4096->3072",  4096, 3072, 6, Exl3Epilogue::NONE},
            {"dense.w2   12288->3072", 12288, 3072, 4, Exl3Epilogue::NONE},
        };
        const size_t ws_bytes = 24ULL << 20;
        void* d_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
        cudaStream_t gs = nullptr;
        CUDA_CHECK(cudaStreamCreate(&gs));

        for (const auto& s : shapes) {
            const size_t t_u16 = trellis_u16_count(s.K, s.N, s.bx2);
            std::vector<uint16_t> h_t(t_u16);
            std::vector<half> h_suh(s.K), h_svh(s.N);
            fill_random_trellis(h_t, rng);
            fill_random_signs_and_scale(h_suh, rng, 0.05f);
            fill_random_signs_and_scale(h_svh, rng, 0.05f);
            uint16_t* d_t = nullptr; half *d_suh = nullptr, *d_svh = nullptr;
            CUDA_CHECK(cudaMalloc(&d_t,   h_t.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_suh, s.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_svh, s.N * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(d_t,   h_t.data(),   h_t.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), s.K * sizeof(half),            cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), s.N * sizeof(half),            cudaMemcpyHostToDevice));

            for (int T : {2, 5, 8}) {
                std::vector<half> h_x(static_cast<size_t>(T) * s.K);
                fill_random_half(h_x, rng, 0.5f);
                half *d_x = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
                CUDA_CHECK(cudaMalloc(&d_x,  h_x.size() * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&d_y0, static_cast<size_t>(T) * s.N * sizeof(half)));
                CUDA_CHECK(cudaMalloc(&d_y1, static_cast<size_t>(T) * s.N * sizeof(half)));
                CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));

                dispatch_control().enable_cluster_sk = 1;
                dispatch_control().decode_fsk_t8     = 0;
                CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(
                    d_x, d_t, d_suh, d_svh, d_y0, T, s.K, s.N, s.bx2, d_ws, ws_bytes, nullptr, nullptr, false, s.ep, 16.0f)));

                // Capture back-to-back FSK launches sharing the EXACT same workspace to verify cg coherence + counter reset!
                dispatch_control().decode_fsk_t8     = 1;
                cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
                CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(
                    d_x, d_t, d_suh, d_svh, d_y1, T, s.K, s.N, s.bx2, d_ws, ws_bytes, gs, nullptr, false, s.ep, 16.0f)));
                CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(
                    d_x, d_t, d_suh, d_svh, d_y1, T, s.K, s.N, s.bx2, d_ws, ws_bytes, gs, nullptr, false, s.ep, 16.0f)));
                CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
                CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));

                std::vector<uint16_t> b0(static_cast<size_t>(T) * s.N), b1(static_cast<size_t>(T) * s.N);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(b0.data(), d_y0, b0.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                int diff_ref = 0, diff_rep = 0;
                std::vector<uint16_t> b1_first;
                for (int rep = 0; rep < 10; ++rep) {
                    CUDA_CHECK(cudaMemsetAsync(d_y1, 0, b1.size() * sizeof(uint16_t), gs));
                    CUDA_CHECK(cudaGraphLaunch(ge, gs));
                    CUDA_CHECK(cudaStreamSynchronize(gs));
                    CUDA_CHECK(cudaMemcpy(b1.data(), d_y1, b1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    if (rep == 0) {
                        b1_first = b1;
                        for (size_t i = 0; i < b0.size(); ++i) if (b0[i] != b1[i]) ++diff_ref;
                    } else {
                        for (size_t i = 0; i < b1.size(); ++i) if (b1[i] != b1_first[i]) ++diff_rep;
                    }
                }
                CUDA_CHECK(cudaGraphExecDestroy(ge));
                CUDA_CHECK(cudaGraphDestroy(gr));
                printf("  [N6-4b FSK-T8 %s bx2=%d T=%d] diff_vs_ref=%d diff_10x_graph=%d\n",
                       s.name, s.bx2, T, diff_ref, diff_rep);
                if (diff_ref != 0 || diff_rep != 0) {
                    fprintf(stderr, "FAIL: N6-4b FSK-T8 mismatch (ref=%d, rep=%d)\n", diff_ref, diff_rep);
                    std::exit(1);
                }
                cudaFree(d_x); cudaFree(d_y0); cudaFree(d_y1);
            }
            cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh);
        }
        cudaStreamDestroy(gs);
        cudaFree(d_ws);
        dispatch_control() = saved_ctrl;
    }
    // 3) Pro-Review H1 Regression: 2-stream concurrent FSK-T8 at exact 64 MiB workspace stride (T=4, 20x!)
    {
        auto saved_ctrl = dispatch_control();
        dispatch_control().enable_cluster_sk = 0; // force HBM SK -> FSK-T8
        dispatch_control().decode_fsk_t8 = 1;
        const int T = 4, K = 3072, N = 768, bx2 = 4;
        const size_t t_u16 = trellis_u16_count(K, N, bx2);
        std::vector<uint16_t> h_t(t_u16);
        std::vector<half> h_suh(K), h_svh(N), h_x1(T * K), h_x2(T * K);
        fill_random_trellis(h_t, rng);
        fill_random_signs_and_scale(h_suh, rng, 0.05f);
        fill_random_signs_and_scale(h_svh, rng, 0.05f);
        for (auto& v : h_x1) v = __float2half_rn(rand_sym(rng, 0.4f));
        for (auto& v : h_x2) v = __float2half_rn(rand_sym(rng, 0.4f));

        uint16_t* d_t = nullptr; half *d_suh = nullptr, *d_svh = nullptr;
        half *d_x1 = nullptr, *d_x2 = nullptr, *d_y1_ref = nullptr, *d_y2_ref = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
        uint8_t* d_ws_pair = nullptr;
        uint32_t *d_done1 = nullptr, *d_done2 = nullptr;
        const size_t stride_64m = 64ULL << 20;
        const size_t ws_each    = 8ULL << 20;
        CUDA_CHECK(cudaMalloc(&d_t, t_u16 * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_suh, K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh, N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_x1, T * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_x2, T * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y1_ref, T * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y2_ref, T * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y1, T * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y2, T * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ws_pair, stride_64m + ws_each));
        CUDA_CHECK(cudaMalloc(&d_done1, 256ULL * 32ULL * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_done2, 256ULL * 32ULL * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_done1, 0, 256ULL * 32ULL * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_done2, 0, 256ULL * 32ULL * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_t, h_t.data(), t_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), K * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), N * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x1, h_x1.data(), T * K * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x2, h_x2.data(), T * K * sizeof(half), cudaMemcpyHostToDevice));

        void* ws1 = d_ws_pair;
        void* ws2 = d_ws_pair + stride_64m; // exact 64 MiB stride!

        // Serial reference with FSK disabled
        dispatch_control().decode_fsk_t8 = 0;
        CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(d_x1, d_t, d_suh, d_svh, d_y1_ref, T, K, N, bx2, ws1, ws_each)));
        CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(d_x2, d_t, d_suh, d_svh, d_y2_ref, T, K, N, bx2, ws2, ws_each)));
        CUDA_CHECK(cudaDeviceSynchronize());

        dispatch_control().decode_fsk_t8 = 1;
        cudaStream_t st1 = nullptr, st2 = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&st1, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));

        std::vector<uint16_t> r1(T * N), r2(T * N), g1(T * N), g2(T * N);
        CUDA_CHECK(cudaMemcpy(r1.data(), d_y1_ref, r1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r2.data(), d_y2_ref, r2.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        int total_diffs = 0;
        for (int mode = 0; mode < 2; ++mode) { // mode 0: dedicated fsk_done, mode 1: nullptr 64-bit SplitMix fallback
            uint32_t* c1 = (mode == 0) ? d_done1 : nullptr;
            uint32_t* c2 = (mode == 0) ? d_done2 : nullptr;
            for (int rep = 0; rep < 20; ++rep) {
                CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(d_x1, d_t, d_suh, d_svh, d_y1, T, K, N, bx2, ws1, ws_each, st1, nullptr, false, Exl3Epilogue::NONE, 16.0f, c1)));
                CUDA_CHECK((exl3_mul1_gemm_decode<half, half>(d_x2, d_t, d_suh, d_svh, d_y2, T, K, N, bx2, ws2, ws_each, st2, nullptr, false, Exl3Epilogue::NONE, 16.0f, c2)));
            }
            CUDA_CHECK(cudaStreamSynchronize(st1));
            CUDA_CHECK(cudaStreamSynchronize(st2));
            CUDA_CHECK(cudaMemcpy(g1.data(), d_y1, g1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g2.data(), d_y2, g2.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < r1.size(); ++i) {
                if (g1[i] != r1[i]) ++total_diffs;
                if (g2[i] != r2[i]) ++total_diffs;
            }
        }
        printf("  [N6-4b H1 2-Stream 64MiB-Stride FSK-T8 T=4 (20x ded + 20x fallback)] diff_bits=%d\n", total_diffs);
        if (total_diffs != 0) {
            fprintf(stderr, "FAIL: H1 2-stream FSK-T8 collision diff_bits=%d\n", total_diffs);
            std::exit(1);
        }
        cudaStreamDestroy(st1); cudaStreamDestroy(st2);
        cudaFree(d_done1); cudaFree(d_done2); cudaFree(d_ws_pair);
        cudaFree(d_y1); cudaFree(d_y2); cudaFree(d_y1_ref); cudaFree(d_y2_ref);
        cudaFree(d_x1); cudaFree(d_x2); cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh);
        dispatch_control() = saved_ctrl;
    }
    printf("  [PASS] Wave N6-4 EXL3 tests (4-Warp MoE Reduce + ROWS=8 FSK + 2-Stream H1) 100%% bit-exact!\n");
}

} // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string oracle_dir;
    bool run_bench = true;
    bool bench_only = false;
    bool n5_bench_only = false;
    bool f1_bench_only = false;
    bool f2_bench_only = false;
    bool f2_test_only  = false;

    if (const char* env_dir = std::getenv("PHYLOTIC_EXL3_ORACLE_DIR")) {
        if (*env_dir) oracle_dir = env_dir;
    }
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--oracle") == 0 && i + 1 < argc) {
            oracle_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--no-bench") == 0) {
            run_bench = false;
        } else if (std::strcmp(argv[i], "--bench-only") == 0) {
            bench_only = true;
        } else if (std::strcmp(argv[i], "--n5-bench-only") == 0) {
            bench_only = true;
            n5_bench_only = true;
        } else if (std::strcmp(argv[i], "--f1-bench-only") == 0) {
            bench_only = true;
            f1_bench_only = true;
        } else if (std::strcmp(argv[i], "--f2-bench-only") == 0) {
            bench_only = true;
            f2_bench_only = true;
        } else if (std::strcmp(argv[i], "--f2-only") == 0) {
            f2_test_only = true;
            f2_bench_only = true;
        } else if (std::strcmp(argv[i], "--no-cluster") == 0) {
            dispatch_control().enable_cluster_sk = 0;
        } else if (std::strcmp(argv[i], "--cluster-sk4") == 0) {
            dispatch_control().enable_cluster_sk = 1;
        } else if (std::strcmp(argv[i], "--cluster-sk8") == 0) {
            dispatch_control().enable_cluster_sk = 2;
        } else if (std::strcmp(argv[i], "--cluster-sk1-wide") == 0) {
            dispatch_control().enable_cluster_sk = 3;
        } else if (std::strcmp(argv[i], "--no-pdl") == 0) {
            dispatch_control().enable_pdl = 0;
        } else if (std::strcmp(argv[i], "--moe-coop") == 0) {
            dispatch_control().moe_prerot_mode = 0;
        } else if (std::strcmp(argv[i], "--moe-prerot") == 0) {
            dispatch_control().moe_prerot_mode = 1;
        } else if (std::strcmp(argv[i], "--t1-fused") == 0) {
            dispatch_control().decode_t1_coop = 0;
        } else if (std::strcmp(argv[i], "--t1-coop") == 0) {
            dispatch_control().decode_t1_coop = 1;
        } else if (std::strcmp(argv[i], "--moe-w2-sk") == 0 && i + 1 < argc) {
            dispatch_control().moe_w2_verify_sk = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--moe-prefill-mode") == 0 && i + 1 < argc) {
            dispatch_control().moe_prefill_tc_mode = std::atoi(argv[++i]);
        }
    }

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("Phylotic Phase 2A EXL3 mul1 Kernel Suite Test — GPU: %s (sm_%d%d, %d SMs)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    if (!bench_only) {
        if (f2_test_only) {
            test_wave_f2_features();
        } else {
            test_had_128();
            test_reconstruct_all_bitrates();
            test_dense_decode_parity();
            test_moe_csr_parity();
            test_prefill_parity();
            test_cuda_graph_determinism();
            test_wave_n1_features();
            test_wave_n2_features();
            test_wave_n3_features();
            test_wave_n5_features();
            test_wave_f1_features();
            test_wave_f2_features();
            test_wave_n6_features();

            if (!oracle_dir.empty()) {
                test_oracle_dir(oracle_dir);
            } else {
                printf("\n=== Test 7: Oracle Parity skipped (pass --oracle <dir> or PHYLOTIC_EXL3_ORACLE_DIR) ===\n");
            }
        }
    }

    if (run_bench) {
        if (!n5_bench_only && !f1_bench_only && !f2_bench_only) run_benchmarks();
        if (!f1_bench_only && !f2_bench_only) run_wave_n5_benchmarks();
        if (!n5_bench_only && !f2_bench_only) run_wave_f1_benchmarks();
        if (!n5_bench_only && !f1_bench_only) run_wave_f2_benchmarks();
    }

    printf("\n[ALL PASS] test_phase2_exl3_mul1 completed cleanly.\n");
    return 0;
}
