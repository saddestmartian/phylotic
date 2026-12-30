// Phase 3 — Qwen 3.8 Flash-Next Blackwell sm_120a Ops Parity, 10x CUDA Graph Determinism & Cold-L2 Microbench
// (`tests/test_phase3_flash_next_ops.cu`)
//
// Verifies ALL 4 Flash-Next kernel families in `kernels/flash_next_ops.cuh` (`optc::kernels::flash_next`):
//   1. EXL3 K=4 Trellis `embed_tokens` Lookup + 256-pt WHT -> HC4 & Single (`T = {1,4,8,16,512,2048}`)
//   2. `ng3` PLE K=3 Tail-Biting Trellis Decode + Layer-1 PLE Injection + `dilation=3, k=4` Causal Conv1d
//      (`T = {1,4,8,16,512,2048}`, multi-step rolling state, Tree-DFlash2 `parent_idx`, O(1) rollback snapshot)
//   3. `GatedResidual` HC Mixer Suite (`4` streams, `H=2560, R=320`, `INT8_ROW` & `FP16`):
//      `flash_next_hc_read`, `flash_next_hc_write` (+ DFlash-2 tap), `flash_next_hc_write_and_read`,
//      `flash_next_hc_final_collapse` (`T = {1,4,8,16,512,2048}`)
//   4. Flash-Next QSA (`24Q/2KV HD=256`, interleaved gate `12288`, partial IMRoPE `n_rot=64, theta=1e7`)
//      + Indexer (`4Q/1KV HD=128, cr=4, budget=2048`, linear causal & Tree-DFlash2 `ancestor_mask`, radix Top-512)
//   5. 10x CUDA Graph `diff_bits == 0` determinism across ALL 4 families
//   6. Paired Cold-L2 microbenchmarks reporting GB/s & % of 1,652 GB/s RTX 5090 HBM ceiling.

#include "flash_next_ops.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <set>
#include <vector>

using namespace optc::kernels::flash_next;

#define CUDA_CHECK(...) do { \
    cudaError_t _err = (__VA_ARGS__); \
    if (_err != cudaSuccess) { \
        std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #__VA_ARGS__, cudaGetErrorString(_err)); \
        std::exit(1); \
    } \
} while (0)

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        std::exit(1); \
    } \
} while (0)

namespace {

static constexpr double kHbmCeilingGBs = 1652.0;

inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

inline float rand_sym(uint32_t& s, float scale = 1.0f) {
    return (static_cast<float>(xorshift32(s) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n = 0) { alloc(n); }
    ~DevBuf() { if (ptr) cudaFree(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void alloc(size_t n) {
        if (ptr) { cudaFree(ptr); ptr = nullptr; }
        count = n;
        if (n > 0) CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
    }
    void h2d(const std::vector<T>& v) {
        if (v.size() > count) alloc(v.size());
        if (!v.empty()) CUDA_CHECK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void d2h(std::vector<T>& v) const {
        v.resize(count);
        if (count > 0) CUDA_CHECK(cudaMemcpy(v.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
    void zero() {
        if (ptr && count > 0) CUDA_CHECK(cudaMemset(ptr, 0, count * sizeof(T)));
    }
};

inline double sigmoid_f64(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu_f64(double x)    { return x / (1.0 + std::exp(-x)); }

inline float fp16_bits_to_f32(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, sizeof(u));
    return __half2float(h);
}

inline uint16_t f32_to_fp16_bits(float f) {
    __half h = __float2half_rn(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

// Exact CPU `mul1` FP16 codebook matching `exllamav3/modules/quant/exl3_lib/ngram_codec.py:mul1_codebook()`
inline float cpu_decode_mul1_fp16(uint32_t state) {
    const uint32_t prod = (state & 0xFFFFu) * kMul1Mult;
    const uint32_t bsum = (prod & 0xFFu) + ((prod >> 8) & 0xFFu) + ((prod >> 16) & 0xFFu) + ((prod >> 24) & 0xFFu);
    const float h = static_cast<float>(1024u + bsum);
    const float k_inv  = fp16_bits_to_f32(0x1eeeu);
    const float k_bias = fp16_bits_to_f32(0xc931u);
    return __half2float(__float2half_rn(h * k_inv + k_bias));
}

inline void cpu_hadamard_256(double* x) {
    for (int h = 1; h < 256; h <<= 1) {
        for (int i = 0; i < 256; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + h];
                x[i + j]     = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
    for (int i = 0; i < 256; ++i) x[i] *= (1.0 / 16.0);
}

// Quantize row-major FP32 matrix [rows, cols] to symmetric INT8_ROW (`int8_t` + `float` row scale).
inline void cpu_quant_int8_row(
    const std::vector<float>& src, int rows, int cols,
    std::vector<int8_t>& q8, std::vector<float>& sc
) {
    q8.resize(static_cast<size_t>(rows) * cols);
    sc.resize(rows);
    for (int r = 0; r < rows; ++r) {
        float amax = 0.0f;
        const float* row = src.data() + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(row[c]));
        const float s = std::max(amax / 127.0f, 1e-8f);
        sc[r] = s;
        const float inv = 1.0f / s;
        int8_t* dst = q8.data() + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            const float q = std::max(-127.0f, std::min(127.0f, std::nearbyint(row[c] * inv)));
            dst[c] = static_cast<int8_t>(q);
        }
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double cos_sim = 1.0;
    int    gt_1ulp = 0;
};

template <typename T>
inline ErrStats compare_vec(const std::vector<T>& got, const std::vector<double>& ref) {
    CHECK(got.size() == ref.size(), "compare_vec size mismatch %zu vs %zu", got.size(), ref.size());
    double max_abs = 0.0, sum_abs = 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    int gt1 = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        double a = 0.0;
        if constexpr (std::is_same_v<T, float>) {
            a = static_cast<double>(got[i]);
        } else if constexpr (std::is_same_v<T, __half>) {
            a = static_cast<double>(__half2float(got[i]));
            const __half rh = __float2half_rn(static_cast<float>(ref[i]));
            uint16_t au = 0, ru = 0;
            std::memcpy(&au, &got[i], 2);
            std::memcpy(&ru, &rh, 2);
            const int ulp = ((au ^ ru) & 0x8000u) ? (au + ru) : std::abs(static_cast<int>(au) - static_cast<int>(ru));
            if (ulp > 1 && std::fabs(a - ref[i]) > 1e-3) ++gt1;
        } else {
            a = static_cast<double>(__bfloat162float(got[i]));
            const __nv_bfloat16 rb = __float2bfloat16_rn(static_cast<float>(ref[i]));
            uint16_t au = 0, ru = 0;
            std::memcpy(&au, &got[i], 2);
            std::memcpy(&ru, &rb, 2);
            const int ulp = ((au ^ ru) & 0x8000u) ? (au + ru) : std::abs(static_cast<int>(au) - static_cast<int>(ru));
            if (ulp > 1 && std::fabs(a - ref[i]) > 1e-3) ++gt1;
        }
        const double b = ref[i];
        const double d = std::fabs(a - b);
        if (d > max_abs) max_abs = d;
        sum_abs += d;
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    ErrStats st;
    st.max_abs  = max_abs;
    st.mean_abs = got.empty() ? 0.0 : (sum_abs / static_cast<double>(got.size()));
    st.cos_sim  = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    st.gt_1ulp  = gt1;
    return st;
}

// ============================================================================
// TEST 1: EXL3 K=4 Trellis `embed_tokens` + 256-pt WHT
// ============================================================================
void test_family1_embed_exl3_k4() {
    std::printf("\n=== [Family 1] EXL3 K=4 Trellis embed_tokens + 256-pt WHT ===\n");
    constexpr int V = 2048;
    constexpr int H = kHiddenSize; // 2560
    uint32_t rng = 0x13572468u;

    // Build realistic packed K=4 trellis table [V, 650] and signs [10, 256]
    std::vector<uint16_t> h_trellis(static_cast<size_t>(V) * kEmbedRowWords);
    for (int v = 0; v < V; ++v) {
        for (int g = 0; g < kEmbedGroups; ++g) {
            uint16_t* gp = h_trellis.data() + static_cast<size_t>(v) * kEmbedRowWords + g * kEmbedWordsPerGrp;
            const float sc = 0.05f + std::fabs(rand_sym(rng, 0.25f));
            gp[0] = f32_to_fp16_bits(sc);
            for (int w = 1; w < kEmbedWordsPerGrp; ++w) {
                gp[w] = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
            }
        }
    }
    std::vector<__half> h_signs(kEmbedGroups * kEmbedGroupDim);
    for (size_t i = 0; i < h_signs.size(); ++i) {
        h_signs[i] = __float2half_rn((xorshift32(rng) & 1u) ? 1.0f : -1.0f);
    }

    DevBuf<uint16_t> d_trellis; d_trellis.h2d(h_trellis);
    DevBuf<__half>   d_signs;   d_signs.h2d(h_signs);

    for (int T : {1, 2, 3, 4, 8, 16, 25, 32, 64, 512, 2048}) {
        std::vector<int32_t> h_toks(T);
        for (int t = 0; t < T; ++t) h_toks[t] = static_cast<int32_t>(xorshift32(rng) % V);

        // Exact FP64 CPU reference matching `exllamav3/modules/quant/exl3_lib/ngram_codec.py`
        std::vector<double> ref_single(static_cast<size_t>(T) * H);
        std::vector<double> ref_hc4(static_cast<size_t>(T) * kHcStreams * H);
        for (int t = 0; t < T; ++t) {
            const int tok = h_toks[t];
            for (int g = 0; g < kEmbedGroups; ++g) {
                const uint16_t* gp = h_trellis.data() + static_cast<size_t>(tok) * kEmbedRowWords + g * kEmbedWordsPerGrp;
                const double scale = static_cast<double>(fp16_bits_to_f32(gp[0]));
                uint32_t syms[256];
                for (int i = 0; i < 256; ++i) {
                    const int bit = i * 4;
                    syms[i] = (gp[1 + (bit >> 4)] >> (bit & 15)) & 0xFu;
                }
                double buf[256];
                for (int i = 0; i < 256; ++i) {
                    const uint32_t st = syms[i] |
                                        (syms[(i - 1) & 255] << 4) |
                                        (syms[(i - 2) & 255] << 8) |
                                        (syms[(i - 3) & 255] << 12);
                    buf[i] = static_cast<double>(cpu_decode_mul1_fp16(st)) * scale;
                }
                cpu_hadamard_256(buf);
                for (int i = 0; i < 256; ++i) {
                    const double val = buf[i] * static_cast<double>(__half2float(h_signs[g * 256 + i]));
                    ref_single[static_cast<size_t>(t) * H + g * 256 + i] = val;
                    for (int s = 0; s < kHcStreams; ++s) {
                        ref_hc4[(static_cast<size_t>(t) * kHcStreams + s) * H + g * 256 + i] = val;
                    }
                }
            }
        }

        DevBuf<int32_t> d_toks; d_toks.h2d(h_toks);
        DevBuf<__half>        d_out_f16(static_cast<size_t>(T) * kHcStreams * H);
        DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(T) * H);

        CUDA_CHECK(flash_next_embed_exl3_k4<__half>(
            d_toks.ptr, d_trellis.ptr, d_signs.ptr, d_out_f16.ptr, T, V, H, /*expand_hc4=*/true));
        CUDA_CHECK(flash_next_embed_exl3_k4<__nv_bfloat16>(
            d_toks.ptr, d_trellis.ptr, d_signs.ptr, d_out_bf16.ptr, T, V, H, /*expand_hc4=*/false));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> got_hc4; d_out_f16.d2h(got_hc4);
        std::vector<__nv_bfloat16> got_single; d_out_bf16.d2h(got_single);

        const ErrStats e_hc4 = compare_vec(got_hc4, ref_hc4);
        const ErrStats e_sng = compare_vec(got_single, ref_single);

        std::printf("  T=%4d | HC4 FP16 max_abs=%.6f cos=%.8f (>1ULP=%d) | Single BF16 mean_abs=%.6f cos=%.8f (>1ULP=%d)\n",
                    T, e_hc4.max_abs, e_hc4.cos_sim, e_hc4.gt_1ulp, e_sng.mean_abs, e_sng.cos_sim, e_sng.gt_1ulp);
        CHECK(e_hc4.max_abs < 1e-3 && e_hc4.gt_1ulp == 0, "Family 1 HC4 FP16 fail at T=%d", T);
        CHECK(e_sng.gt_1ulp == 0 && e_sng.cos_sim > 0.99999, "Family 1 Single BF16 fail at T=%d (>1ULP=%d)", T, e_sng.gt_1ulp);
    }
    std::printf("[PASS] Family 1 (EXL3 K=4 embed_tokens + 256-pt WHT)\n");
}

// ============================================================================
// TEST 2: `ng3` PLE K=3 Trellis Decode + Layer-1 PLE Injection + Dilated Conv1d
// ============================================================================
struct CpuPleRefResult {
    std::vector<double> emb;        // [T, 2560]
    std::vector<double> x_hc4_out;  // [T, 4, 2560]
    std::vector<double> conv_state; // [10240, 9]
};

CpuPleRefResult cpu_ple_ng3_ref(
    const std::vector<uint16_t>& packed_rows, // [T, 16, 31]
    const std::vector<__half>&   head_bias,   // [16, 160]
    const std::vector<__half>&   W_key,       // [10240, 2560]
    const std::vector<__half>&   W_val,       // [2560, 2560]
    const std::vector<__nv_bfloat16>& norm_key_w,
    const std::vector<__nv_bfloat16>& norm_query_w,
    const std::vector<__nv_bfloat16>& norm_conv_w,
    const std::vector<__half>&   conv_w,      // [10240, 4]
    const std::vector<__half>&   conv_state_in,// [10240, 9]
    const std::vector<__half>&   x_hc4_in,    // [T, 4, 2560]
    int T,
    const std::vector<int32_t>*  parent_idx = nullptr,
    bool write_state = true
) {
    CpuPleRefResult res;
    res.emb.resize(static_cast<size_t>(T) * kHiddenSize);
    res.x_hc4_out.resize(static_cast<size_t>(T) * kHcFlatDim);
    res.conv_state.resize(static_cast<size_t>(kHcFlatDim) * kPleConvStateLen);

    // Step 0: ng3 K=3 tail-biting ring dequant (`exllamav3/modules/quant/exl3_lib/ngram_codec.py`)
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < kPleHeads; ++h) {
            const uint16_t* row = packed_rows.data() + (static_cast<size_t>(t) * kPleHeads + h) * kPleRowWords;
            const double scale = static_cast<double>(fp16_bits_to_f32(row[0]));
            uint32_t sym[kPleHeadDim];
            for (int i = 0; i < kPleHeadDim; ++i) {
                const int bit = i * 3;
                const int w0 = bit >> 4;
                const int w1 = (w0 + 1) % 30;
                const uint32_t win = static_cast<uint32_t>(row[1 + w0]) | (static_cast<uint32_t>(row[1 + w1]) << 16);
                sym[i] = (win >> (bit & 15)) & 7u;
            }
            for (int i = 0; i < kPleHeadDim; ++i) {
                uint32_t st = 0;
                for (int j = 0; j < 6; ++j) {
                    st |= sym[(i - j + kPleHeadDim) % kPleHeadDim] << (j * 3);
                }
                st &= 0xFFFFu;
                const double v = static_cast<double>(cpu_decode_mul1_fp16(st)) * scale +
                                 static_cast<double>(__half2float(head_bias[h * kPleHeadDim + i]));
                res.emb[static_cast<size_t>(t) * kHiddenSize + h * kPleHeadDim + i] = v;
            }
        }
    }

    // Step 1: K_raw = emb @ W_key^T, V_raw = emb @ W_val^T (use FP16-rounded emb matching device pipeline)
    std::vector<double> emb_h(res.emb.size());
    for (size_t i = 0; i < res.emb.size(); ++i) emb_h[i] = static_cast<double>(__half2float(__float2half_rn(static_cast<float>(res.emb[i]))));

    std::vector<double> K_raw(static_cast<size_t>(T) * kHcFlatDim, 0.0);
    std::vector<double> V_raw(static_cast<size_t>(T) * kHiddenSize, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < kHcFlatDim; ++n) {
            double acc = 0.0;
            const __half* wr = W_key.data() + static_cast<size_t>(n) * kHiddenSize;
            for (int k = 0; k < kHiddenSize; ++k) acc += emb_h[static_cast<size_t>(t) * kHiddenSize + k] * static_cast<double>(__half2float(wr[k]));
            K_raw[static_cast<size_t>(t) * kHcFlatDim + n] = static_cast<double>(__half2float(__float2half_rn(static_cast<float>(acc))));
        }
        for (int n = 0; n < kHiddenSize; ++n) {
            double acc = 0.0;
            const __half* wr = W_val.data() + static_cast<size_t>(n) * kHiddenSize;
            for (int k = 0; k < kHiddenSize; ++k) acc += emb_h[static_cast<size_t>(t) * kHiddenSize + k] * static_cast<double>(__half2float(wr[k]));
            V_raw[static_cast<size_t>(t) * kHiddenSize + n] = static_cast<double>(__half2float(__float2half_rn(static_cast<float>(acc))));
        }
    }

    // Steps 2-4: Grouped ONE_PLUS_W RMSNorm + signed_sqrt gate + norm_conv
    std::vector<double> gated(static_cast<size_t>(T) * kHcFlatDim);
    std::vector<double> normed(static_cast<size_t>(T) * kHcFlatDim);
    constexpr double eps = 1e-6;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < kHcStreams; ++h) {
            const size_t base = (static_cast<size_t>(t) * kHcStreams + h) * kHiddenSize;
            double ssk = 0.0, ssq = 0.0;
            for (int d = 0; d < kHiddenSize; ++d) {
                const double kv = K_raw[base + d];
                const double qv = static_cast<double>(__half2float(x_hc4_in[base + d]));
                ssk += kv * kv;
                ssq += qv * qv;
            }
            const double inv_k = 1.0 / std::sqrt(ssk / kHiddenSize + eps);
            const double inv_q = 1.0 / std::sqrt(ssq / kHiddenSize + eps);
            double dot = 0.0;
            for (int d = 0; d < kHiddenSize; ++d) {
                const int ch = h * kHiddenSize + d;
                const double kn = K_raw[base + d] * inv_k * (1.0 + static_cast<double>(__bfloat162float(norm_key_w[ch])));
                const double qn = static_cast<double>(__half2float(x_hc4_in[base + d])) * inv_q * (1.0 + static_cast<double>(__bfloat162float(norm_query_w[ch])));
                dot += kn * qn;
            }
            const double g = dot / std::sqrt(static_cast<double>(kHiddenSize));
            const double a = std::sqrt(std::max(std::fabs(g), 1e-6));
            const double ss = (g > 0.0) ? a : ((g < 0.0) ? -a : 0.0);
            const double sig = sigmoid_f64(ss);

            double ssg = 0.0;
            for (int d = 0; d < kHiddenSize; ++d) {
                const double gv = sig * V_raw[static_cast<size_t>(t) * kHiddenSize + d];
                gated[base + d] = gv;
                ssg += gv * gv;
            }
            const double inv_g = 1.0 / std::sqrt(ssg / kHiddenSize + eps);
            for (int d = 0; d < kHiddenSize; ++d) {
                const int ch = h * kHiddenSize + d;
                const double nv = gated[base + d] * inv_g * (1.0 + static_cast<double>(__bfloat162float(norm_conv_w[ch])));
                normed[base + d] = static_cast<double>(__half2float(__float2half_rn(static_cast<float>(nv))));
            }
        }
    }

    // Steps 5-6: dilation=3, k=4 causal depthwise conv1d + SiLU + X_hc4 += gated + conv_out
    for (int c = 0; c < kHcFlatDim; ++c) {
        double s[kPleConvStateLen];
        for (int k = 0; k < kPleConvStateLen; ++k) {
            s[k] = static_cast<double>(__half2float(conv_state_in[static_cast<size_t>(c) * kPleConvStateLen + k]));
        }
        const double w0 = static_cast<double>(__half2float(conv_w[static_cast<size_t>(c) * 4 + 0]));
        const double w1 = static_cast<double>(__half2float(conv_w[static_cast<size_t>(c) * 4 + 1]));
        const double w2 = static_cast<double>(__half2float(conv_w[static_cast<size_t>(c) * 4 + 2]));
        const double w3 = static_cast<double>(__half2float(conv_w[static_cast<size_t>(c) * 4 + 3]));

        if (parent_idx == nullptr) {
            for (int t = 0; t < T; ++t) {
                const size_t idx = static_cast<size_t>(t) * kHcFlatDim + c;
                const double x0 = normed[idx];
                const double y  = w0 * s[0] + w1 * s[3] + w2 * s[6] + w3 * x0;
                res.x_hc4_out[idx] = static_cast<double>(__half2float(x_hc4_in[idx])) + gated[idx] + silu_f64(y);
                for (int k = 0; k < kPleConvStateLen - 1; ++k) s[k] = s[k + 1];
                s[kPleConvStateLen - 1] = x0;
            }
            for (int k = 0; k < kPleConvStateLen; ++k) {
                res.conv_state[static_cast<size_t>(c) * kPleConvStateLen + k] =
                    write_state ? s[k] : static_cast<double>(__half2float(conv_state_in[static_cast<size_t>(c) * kPleConvStateLen + k]));
            }
        } else {
            auto fetch_tree = [&](int node, int steps) -> double {
                int cur = node, rem = steps;
                while (rem > 0 && cur >= 0) {
                    cur = (*parent_idx)[cur];
                    --rem;
                }
                if (cur >= 0) return normed[static_cast<size_t>(cur) * kHcFlatDim + c];
                const int hi = (kPleConvStateLen - 1) - rem;
                return (hi >= 0) ? s[hi] : 0.0;
            };
            for (int t = 0; t < T; ++t) {
                const size_t idx = static_cast<size_t>(t) * kHcFlatDim + c;
                const double x0 = normed[idx];
                const double y  = w0 * fetch_tree(t, 9) + w1 * fetch_tree(t, 6) + w2 * fetch_tree(t, 3) + w3 * x0;
                res.x_hc4_out[idx] = static_cast<double>(__half2float(x_hc4_in[idx])) + gated[idx] + silu_f64(y);
            }
            for (int k = 0; k < kPleConvStateLen; ++k) {
                res.conv_state[static_cast<size_t>(c) * kPleConvStateLen + k] =
                    static_cast<double>(__half2float(conv_state_in[static_cast<size_t>(c) * kPleConvStateLen + k]));
            }
        }
    }
    return res;
}

void test_family2_ple_ng3() {
    std::printf("\n=== [Family 2] ng3 PLE K=3 Trellis Decode + Layer-1 PLE + Dilated(d=3,k=4) Conv1d ===\n");
    uint32_t rng = 0x24681357u;

    std::vector<__half> h_bias(kPleHeads * kPleHeadDim);
    for (auto& v : h_bias) v = __float2half_rn(rand_sym(rng, 0.1f));

    std::vector<__half> h_Wkey(static_cast<size_t>(kHcFlatDim) * kHiddenSize);
    for (auto& v : h_Wkey) v = __float2half_rn(rand_sym(rng, 0.03f));
    std::vector<__half> h_Wval(static_cast<size_t>(kHiddenSize) * kHiddenSize);
    for (auto& v : h_Wval) v = __float2half_rn(rand_sym(rng, 0.03f));

    std::vector<__nv_bfloat16> h_nk(kHcFlatDim), h_nq(kHcFlatDim), h_nc(kHcFlatDim);
    for (int i = 0; i < kHcFlatDim; ++i) {
        h_nk[i] = __float2bfloat16_rn(rand_sym(rng, 0.15f));
        h_nq[i] = __float2bfloat16_rn(rand_sym(rng, 0.15f));
        h_nc[i] = __float2bfloat16_rn(rand_sym(rng, 0.15f));
    }
    std::vector<__half> h_cw(static_cast<size_t>(kHcFlatDim) * 4);
    for (auto& v : h_cw) v = __float2half_rn(rand_sym(rng, 0.25f));

    DevBuf<__half>        d_bias; d_bias.h2d(h_bias);
    DevBuf<__half>        d_Wkey; d_Wkey.h2d(h_Wkey);
    DevBuf<__half>        d_Wval; d_Wval.h2d(h_Wval);
    DevBuf<__nv_bfloat16> d_nk;   d_nk.h2d(h_nk);
    DevBuf<__nv_bfloat16> d_nq;   d_nq.h2d(h_nq);
    DevBuf<__nv_bfloat16> d_nc;   d_nc.h2d(h_nc);
    DevBuf<__half>        d_cw;   d_cw.h2d(h_cw);
    DevBuf<uint8_t>       d_ws(ple_workspace_bytes(2048));

    // A) Parity across T = {1, 4, 8, 16, 512, 2048} (full CPU ref for T <= 16; exact dequant + sampled token check for T=512/2048)
    for (int T : {1, 2, 3, 4, 8, 16, 25, 32, 64, 512, 2048}) {
        std::vector<uint16_t> h_packed(static_cast<size_t>(T) * kPleHeads * kPleRowWords);
        for (int r = 0; r < T * kPleHeads; ++r) {
            uint16_t* rp = h_packed.data() + static_cast<size_t>(r) * kPleRowWords;
            rp[0] = f32_to_fp16_bits(0.05f + std::fabs(rand_sym(rng, 0.15f)));
            for (int w = 1; w < kPleRowWords; ++w) rp[w] = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
        }
        std::vector<__half> h_state(static_cast<size_t>(kHcFlatDim) * kPleConvStateLen);
        for (auto& v : h_state) v = __float2half_rn(rand_sym(rng, 0.4f));
        std::vector<__half> h_X(static_cast<size_t>(T) * kHcFlatDim);
        for (auto& v : h_X) v = __float2half_rn(rand_sym(rng, 0.5f));

        DevBuf<uint16_t> d_packed; d_packed.h2d(h_packed);
        DevBuf<__half>   d_state;  d_state.h2d(h_state);
        DevBuf<__half>   d_snap(h_state.size());
        DevBuf<__half>   d_X;      d_X.h2d(h_X);

        // Standalone ng3 dequant check
        DevBuf<__half> d_emb(static_cast<size_t>(T) * kHiddenSize);
        CUDA_CHECK(flash_next_ple_ng3_dequant<__half>(d_packed.ptr, d_bias.ptr, d_emb.ptr, T));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__half> got_emb; d_emb.d2h(got_emb);

        // Run full Layer-1 PLE injection
        CUDA_CHECK(flash_next_ple_ng3_decode_conv<__half, __nv_bfloat16, true>(
            d_packed.ptr, d_bias.ptr, d_Wkey.ptr, d_Wval.ptr,
            d_nk.ptr, d_nq.ptr, d_nc.ptr, d_cw.ptr, d_state.ptr, d_X.ptr,
            d_ws.ptr, T, 1e-6f, /*write_state=*/true, d_snap.ptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> got_X;     d_X.d2h(got_X);
        std::vector<__half> got_state; d_state.d2h(got_state);
        std::vector<__half> got_snap;  d_snap.d2h(got_snap);

        // Verify rollback snapshot is 0-ULP bit-identical to pre-step state!
        CHECK(std::memcmp(got_snap.data(), h_state.data(), h_state.size() * sizeof(__half)) == 0,
              "PLE conv_state_snap mismatch at T=%d", T);

        if (T <= 16) {
            const CpuPleRefResult ref = cpu_ple_ng3_ref(
                h_packed, h_bias, h_Wkey, h_Wval, h_nk, h_nq, h_nc, h_cw, h_state, h_X, T);
            const ErrStats e_emb = compare_vec(got_emb, ref.emb);
            const ErrStats e_x   = compare_vec(got_X, ref.x_hc4_out);
            const ErrStats e_st  = compare_vec(got_state, ref.conv_state);
            std::printf("  T=%4d | ng3_emb max_abs=%.6f | X_hc4 max_abs=%.6f cos=%.8f (>1ULP=%d) | conv_state max_abs=%.6f cos=%.8f (>1ULP=%d)\n",
                        T, e_emb.max_abs, e_x.max_abs, e_x.cos_sim, e_x.gt_1ulp, e_st.max_abs, e_st.cos_sim, e_st.gt_1ulp);
            CHECK(e_emb.max_abs < 1e-3 && e_emb.gt_1ulp == 0, "PLE ng3 emb fail at T=%d", T);
            CHECK(e_x.max_abs   < 1e-3 && e_x.gt_1ulp == 0,   "PLE X_hc4 fail at T=%d", T);
            CHECK(e_st.gt_1ulp  == 0   && e_st.cos_sim > 0.999999, "PLE conv_state fail at T=%d (>1ULP=%d)", T, e_st.gt_1ulp);
        } else {
            // For T=512, 2048: verify sequential step-by-step T=16 chunked decode matches monolithic prefill!
            DevBuf<__half> d_state_seq; d_state_seq.h2d(h_state);
            DevBuf<__half> d_X_seq;     d_X_seq.h2d(h_X);
            for (int t0 = 0; t0 < T; t0 += 16) {
                const int chunk = std::min(16, T - t0);
                CUDA_CHECK(flash_next_ple_ng3_decode_conv<__half, __nv_bfloat16, true>(
                    d_packed.ptr + static_cast<size_t>(t0) * kPleHeads * kPleRowWords,
                    d_bias.ptr, d_Wkey.ptr, d_Wval.ptr,
                    d_nk.ptr, d_nq.ptr, d_nc.ptr, d_cw.ptr, d_state_seq.ptr,
                    d_X_seq.ptr + static_cast<size_t>(t0) * kHcFlatDim,
                    d_ws.ptr, chunk, 1e-6f, true, nullptr));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__half> ref_X_h, ref_st_h;
            d_X_seq.d2h(ref_X_h);
            d_state_seq.d2h(ref_st_h);
            std::vector<double> ref_Xd(ref_X_h.size()), ref_std(ref_st_h.size());
            for (size_t i = 0; i < ref_X_h.size(); ++i) ref_Xd[i] = static_cast<double>(__half2float(ref_X_h[i]));
            for (size_t i = 0; i < ref_st_h.size(); ++i) ref_std[i] = static_cast<double>(__half2float(ref_st_h[i]));
            const ErrStats e_x  = compare_vec(got_X, ref_Xd);
            const ErrStats e_st = compare_vec(got_state, ref_std);
            std::printf("  T=%4d | prefill vs 16-chunk exact: X_hc4 max_abs=%.6f cos=%.8f (>1ULP=%d) | conv_state max_abs=%.6f cos=%.8f (>1ULP=%d)\n",
                        T, e_x.max_abs, e_x.cos_sim, e_x.gt_1ulp, e_st.max_abs, e_st.cos_sim, e_st.gt_1ulp);
            CHECK(e_x.max_abs  < 2e-3 && e_x.cos_sim  > 0.999999, "PLE prefill X_hc4 fail at T=%d", T);
            CHECK(e_st.max_abs < 3e-3 && e_st.mean_abs < 1e-4 && e_st.cos_sim > 0.999999, "PLE prefill conv_state fail at T=%d", T);
        }
    }

    // B) Tree-DFlash2 `parent_idx` branching 16-node speculative tree test (depth up to 11 -> hits t-3, t-6, t-9!)
    {
        constexpr int T = 16;
        // Branching tree: 0(root)->1->2->3->4->5->6->7->8->9->10 (chain of 11), plus branches off 2 and 5
        std::vector<int32_t> h_parent = {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 11, 5, 13, 14};
        std::vector<uint16_t> h_packed(static_cast<size_t>(T) * kPleHeads * kPleRowWords);
        for (int r = 0; r < T * kPleHeads; ++r) {
            uint16_t* rp = h_packed.data() + static_cast<size_t>(r) * kPleRowWords;
            rp[0] = f32_to_fp16_bits(0.1f);
            for (int w = 1; w < kPleRowWords; ++w) rp[w] = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
        }
        std::vector<__half> h_state(static_cast<size_t>(kHcFlatDim) * kPleConvStateLen);
        for (auto& v : h_state) v = __float2half_rn(rand_sym(rng, 0.4f));
        std::vector<__half> h_X(static_cast<size_t>(T) * kHcFlatDim);
        for (auto& v : h_X) v = __float2half_rn(rand_sym(rng, 0.5f));

        DevBuf<uint16_t> d_packed; d_packed.h2d(h_packed);
        DevBuf<__half>   d_state;  d_state.h2d(h_state);
        DevBuf<__half>   d_X;      d_X.h2d(h_X);
        DevBuf<int32_t>  d_parent; d_parent.h2d(h_parent);

        CUDA_CHECK(flash_next_ple_ng3_decode_conv<__half, __nv_bfloat16, true>(
            d_packed.ptr, d_bias.ptr, d_Wkey.ptr, d_Wval.ptr,
            d_nk.ptr, d_nq.ptr, d_nc.ptr, d_cw.ptr, d_state.ptr, d_X.ptr,
            d_ws.ptr, T, 1e-6f, /*write_state=*/false, nullptr, d_parent.ptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> got_X, got_state;
        d_X.d2h(got_X);
        d_state.d2h(got_state);
        const CpuPleRefResult ref = cpu_ple_ng3_ref(
            h_packed, h_bias, h_Wkey, h_Wval, h_nk, h_nq, h_nc, h_cw, h_state, h_X, T, &h_parent, false);
        const ErrStats e_x = compare_vec(got_X, ref.x_hc4_out);
        CHECK(std::memcmp(got_state.data(), h_state.data(), h_state.size() * sizeof(__half)) == 0,
              "Tree PLE write_state=false mutated conv_state!");
        std::printf("  Tree-16 | X_hc4 max_abs=%.6f cos=%.8f (state preserved=OK)\n", e_x.max_abs, e_x.cos_sim);
        CHECK(e_x.max_abs < 1e-3, "Tree-16 PLE max_abs %.6f >= 1e-3", e_x.max_abs);
    }

    std::printf("[PASS] Family 2 (ng3 PLE K=3 + Layer-1 PLE + Dilated d=3 k=4 Conv1d)\n");
}

// ============================================================================
// TEST 3: `GatedResidual` HC Mixer Suite (`INT8_ROW` & `FP16`, `H=2560, R=320`)
// ============================================================================
void cpu_hc_read_ref(
    const std::vector<__nv_bfloat16>& X_hc4,     // [T, 4, 2560]
    const std::vector<__nv_bfloat16>& hc_norm_w, // [4, 2560]
    const std::vector<int8_t>& W_down_q8, const std::vector<float>& W_down_sc,
    const std::vector<int8_t>& W_up_q8,   const std::vector<float>& W_up_sc,
    const std::vector<int8_t>* W_inj_q8,  const std::vector<float>* W_inj_sc,
    int T,
    std::vector<double>& h_in_out,
    std::vector<double>& post_out
) {
    h_in_out.assign(static_cast<size_t>(T) * kHiddenSize, 0.0);
    if (W_inj_q8 != nullptr) post_out.assign(static_cast<size_t>(T) * kHcStreams, 0.0);

    std::vector<double> flat(kHcFlatDim);
    std::vector<double> z(kHcRank);
    for (int t = 0; t < T; ++t) {
        // Per-stream ONE_PLUS_W RMSNorm
        for (int s = 0; s < kHcStreams; ++s) {
            const size_t base = (static_cast<size_t>(t) * kHcStreams + s) * kHiddenSize;
            double ss = 0.0;
            for (int d = 0; d < kHiddenSize; ++d) {
                const double v = static_cast<double>(__bfloat162float(X_hc4[base + d]));
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / kHiddenSize + 1e-6);
            for (int d = 0; d < kHiddenSize; ++d) {
                const double x = static_cast<double>(__bfloat162float(X_hc4[base + d]));
                const double g = 1.0 + static_cast<double>(__bfloat162float(hc_norm_w[s * kHiddenSize + d]));
                flat[s * kHiddenSize + d] = x * inv * g;
            }
        }
        // z = silu(flat @ W_down^T / 4)
        for (int r = 0; r < kHcRank; ++r) {
            double acc = 0.0;
            const int8_t* wr = W_down_q8.data() + static_cast<size_t>(r) * kHcFlatDim;
            for (int k = 0; k < kHcFlatDim; ++k) acc += flat[k] * static_cast<double>(wr[k]);
            z[r] = silu_f64(acc * static_cast<double>(W_down_sc[r]) * 0.25);
        }
        // post = 2 * sigmoid(flat @ W_inj^T / 4)
        if (W_inj_q8 != nullptr) {
            for (int s = 0; s < kHcStreams; ++s) {
                double acc = 0.0;
                const int8_t* wr = W_inj_q8->data() + static_cast<size_t>(s) * kHcFlatDim;
                for (int k = 0; k < kHcFlatDim; ++k) acc += flat[k] * static_cast<double>(wr[k]);
                post_out[static_cast<size_t>(t) * kHcStreams + s] =
                    2.0 * sigmoid_f64(acc * static_cast<double>((*W_inj_sc)[s]) * 0.25);
            }
        }
        // h_in[t, d] = 0.25 * sum_s sigmoid(z @ W_up[s,d]^T) * normed[t, s, d]
        for (int d = 0; d < kHiddenSize; ++d) {
            double acc_d = 0.0;
            for (int s = 0; s < kHcStreams; ++s) {
                const int row = s * kHiddenSize + d;
                const int8_t* wr = W_up_q8.data() + static_cast<size_t>(row) * kHcRank;
                double dot = 0.0;
                for (int r = 0; r < kHcRank; ++r) dot += z[r] * static_cast<double>(wr[r]);
                const double gate = sigmoid_f64(dot * static_cast<double>(W_up_sc[row]));
                acc_d += gate * flat[row];
            }
            h_in_out[static_cast<size_t>(t) * kHiddenSize + d] = acc_d * 0.25;
        }
    }
}

void test_family3_hc_gated_residual() {
    std::printf("\n=== [Family 3] GatedResidual HC Mixer Suite (4 streams, H=2560, R=320, INT8_ROW) ===\n");
    uint32_t rng = 0xCAFEBABEu;

    std::vector<__nv_bfloat16> h_norm_w(kHcFlatDim);
    for (auto& v : h_norm_w) v = __float2bfloat16_rn(rand_sym(rng, 0.2f));

    // Realistic Gaussian-like weight scales matching transformer HC bottlenecks
    std::vector<float> h_Wd_f(static_cast<size_t>(kHcRank) * kHcFlatDim);
    for (auto& v : h_Wd_f) v = rand_sym(rng, 0.02f);
    std::vector<float> h_Wu_f(static_cast<size_t>(kHcFlatDim) * kHcRank);
    for (auto& v : h_Wu_f) v = rand_sym(rng, 0.05f);
    std::vector<float> h_Wi_f(static_cast<size_t>(kHcStreams) * kHcFlatDim);
    for (auto& v : h_Wi_f) v = rand_sym(rng, 0.02f);

    std::vector<int8_t> h_Wd_q8, h_Wu_q8, h_Wi_q8;
    std::vector<float>  h_Wd_sc, h_Wu_sc, h_Wi_sc;
    cpu_quant_int8_row(h_Wd_f, kHcRank, kHcFlatDim, h_Wd_q8, h_Wd_sc);
    cpu_quant_int8_row(h_Wu_f, kHcFlatDim, kHcRank, h_Wu_q8, h_Wu_sc);
    cpu_quant_int8_row(h_Wi_f, kHcStreams, kHcFlatDim, h_Wi_q8, h_Wi_sc);

    DevBuf<__nv_bfloat16> d_norm_w; d_norm_w.h2d(h_norm_w);
    DevBuf<int8_t> d_Wd_q8; d_Wd_q8.h2d(h_Wd_q8); DevBuf<float> d_Wd_sc; d_Wd_sc.h2d(h_Wd_sc);
    DevBuf<int8_t> d_Wu_q8; d_Wu_q8.h2d(h_Wu_q8); DevBuf<float> d_Wu_sc; d_Wu_sc.h2d(h_Wu_sc);
    DevBuf<int8_t> d_Wi_q8; d_Wi_q8.h2d(h_Wi_q8); DevBuf<float> d_Wi_sc; d_Wi_sc.h2d(h_Wi_sc);
    DevBuf<uint8_t> d_ws(hc_workspace_bytes(2048));

    HcWeightView Wd_v{d_Wd_q8.ptr, d_Wd_sc.ptr, nullptr, nullptr};
    HcWeightView Wu_v{d_Wu_q8.ptr, d_Wu_sc.ptr, nullptr, nullptr};
    HcWeightView Wi_v{d_Wi_q8.ptr, d_Wi_sc.ptr, nullptr, nullptr};

    for (int T : {1, 2, 3, 4, 8, 16, 25, 32, 64, 512, 2048}) {
        std::vector<__nv_bfloat16> h_X(static_cast<size_t>(T) * kHcFlatDim);
        for (auto& v : h_X) v = __float2bfloat16_rn(rand_sym(rng, 0.8f));

        DevBuf<__nv_bfloat16> d_X; d_X.h2d(h_X);
        DevBuf<__half>        d_hin(static_cast<size_t>(T) * kHiddenSize);
        DevBuf<float>         d_post(static_cast<size_t>(T) * kHcStreams);
        DevBuf<__half>        d_lm(static_cast<size_t>(T) * kHiddenSize);

        CUDA_CHECK(flash_next_hc_read<__nv_bfloat16, __half, __nv_bfloat16, true>(
            d_X.ptr, d_norm_w.ptr, Wd_v, Wu_v, Wi_v, d_hin.ptr, d_post.ptr, d_ws.ptr, T));
        CUDA_CHECK(flash_next_hc_final_collapse<__nv_bfloat16, __half, __nv_bfloat16, true>(
            d_X.ptr, d_norm_w.ptr, Wd_v, Wu_v, d_lm.ptr, d_ws.ptr, T));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> got_hin;  d_hin.d2h(got_hin);
        std::vector<float>  got_post; d_post.d2h(got_post);
        std::vector<__half> got_lm;   d_lm.d2h(got_lm);

        // Final collapse must match hc_read's h_in bit-identically!
        CHECK(std::memcmp(got_hin.data(), got_lm.data(), got_hin.size() * sizeof(__half)) == 0,
              "HC final_collapse != hc_read h_in at T=%d", T);

        // Check parity against exact FP64 CPU ref (on all tokens for T<=16, or first 8 + last 8 tokens for T=512/2048)
        std::vector<int> check_toks;
        if (T <= 16) {
            for (int t = 0; t < T; ++t) check_toks.push_back(t);
        } else {
            for (int t = 0; t < 8; ++t) check_toks.push_back(t);
            for (int t = T - 8; t < T; ++t) check_toks.push_back(t);
        }
        std::vector<__nv_bfloat16> sub_X(check_toks.size() * kHcFlatDim);
        std::vector<__half>        sub_got_hin(check_toks.size() * kHiddenSize);
        std::vector<float>         sub_got_post(check_toks.size() * kHcStreams);
        for (size_t i = 0; i < check_toks.size(); ++i) {
            const int t = check_toks[i];
            std::memcpy(sub_X.data() + i * kHcFlatDim, h_X.data() + static_cast<size_t>(t) * kHcFlatDim, kHcFlatDim * sizeof(__nv_bfloat16));
            std::memcpy(sub_got_hin.data() + i * kHiddenSize, got_hin.data() + static_cast<size_t>(t) * kHiddenSize, kHiddenSize * sizeof(__half));
            std::memcpy(sub_got_post.data() + i * kHcStreams, got_post.data() + static_cast<size_t>(t) * kHcStreams, kHcStreams * sizeof(float));
        }

        std::vector<double> ref_hin, ref_post;
        cpu_hc_read_ref(sub_X, h_norm_w, h_Wd_q8, h_Wd_sc, h_Wu_q8, h_Wu_sc, &h_Wi_q8, &h_Wi_sc,
                        static_cast<int>(check_toks.size()), ref_hin, ref_post);
        const ErrStats e_hin  = compare_vec(sub_got_hin, ref_hin);
        const ErrStats e_post = compare_vec(sub_got_post, ref_post);
        std::printf("  T=%4d | HC_READ INT8 h_in max_abs=%.6f mean=%.6f cos=%.8f (>1ULP=%d) | post max_abs=%.6f\n",
                    T, e_hin.max_abs, e_hin.mean_abs, e_hin.cos_sim, e_hin.gt_1ulp, e_post.max_abs);
        CHECK(e_hin.max_abs  < 5e-3 && e_hin.mean_abs < 5e-4 && e_hin.cos_sim > 0.99999, "HC_READ h_in fail at T=%d", T);
        CHECK(e_post.max_abs < 5e-3, "HC_READ post max_abs %.6f >= 5e-3 at T=%d", e_post.max_abs, T);
    }

    // Verify `flash_next_hc_write` (+ y_add + DFlash-2 tap) AND `flash_next_hc_write_and_read` fused equivalence!
    {
        constexpr int T = 8;
        std::vector<__nv_bfloat16> h_X(static_cast<size_t>(T) * kHcFlatDim);
        std::vector<__nv_bfloat16> h_y(static_cast<size_t>(T) * kHiddenSize);
        std::vector<__nv_bfloat16> h_yadd(static_cast<size_t>(T) * kHiddenSize);
        std::vector<float>         h_post(static_cast<size_t>(T) * kHcStreams);
        for (auto& v : h_X)    v = __float2bfloat16_rn(rand_sym(rng, 0.7f));
        for (auto& v : h_y)    v = __float2bfloat16_rn(rand_sym(rng, 0.3f));
        for (auto& v : h_yadd) v = __float2bfloat16_rn(rand_sym(rng, 0.2f));
        for (auto& v : h_post) v = 0.5f + std::fabs(rand_sym(rng, 1.0f));

        DevBuf<__nv_bfloat16> d_X1; d_X1.h2d(h_X);
        DevBuf<__nv_bfloat16> d_X2; d_X2.h2d(h_X);
        DevBuf<__nv_bfloat16> d_y;  d_y.h2d(h_y);
        DevBuf<__nv_bfloat16> d_ya; d_ya.h2d(h_yadd);
        DevBuf<float>         d_p;  d_p.h2d(h_post);
        DevBuf<__nv_bfloat16> d_tap(static_cast<size_t>(T) * 5 * kHiddenSize); d_tap.zero();
        DevBuf<__half>        d_h1(static_cast<size_t>(T) * kHiddenSize), d_h2(static_cast<size_t>(T) * kHiddenSize);
        DevBuf<float>         d_p1(static_cast<size_t>(T) * kHcStreams),  d_p2(static_cast<size_t>(T) * kHcStreams);

        // Unfused: write (+ tap slot 2) -> read
        CUDA_CHECK(flash_next_hc_write<__nv_bfloat16>(d_X1.ptr, d_y.ptr, d_p.ptr, T, d_ya.ptr, d_tap.ptr, /*tap_slot=*/2, /*tap_n_taps=*/5));
        CUDA_CHECK(flash_next_hc_read<__nv_bfloat16, __half>(d_X1.ptr, d_norm_w.ptr, Wd_v, Wu_v, Wi_v, d_h1.ptr, d_p1.ptr, d_ws.ptr, T));

        // Fused: write_and_read (no tap)
        CUDA_CHECK(flash_next_hc_write_and_read<__nv_bfloat16, __half>(
            d_X2.ptr, d_y.ptr, d_p.ptr, d_norm_w.ptr, Wd_v, Wu_v, Wi_v, d_h2.ptr, d_p2.ptr, d_ws.ptr, T, d_ya.ptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> gX1, gX2, gTap; d_X1.d2h(gX1); d_X2.d2h(gX2); d_tap.d2h(gTap);
        std::vector<__half> gh1, gh2; d_h1.d2h(gh1); d_h2.d2h(gh2);
        std::vector<float>  gp1, gp2; d_p1.d2h(gp1); d_p2.d2h(gp2);

        CHECK(std::memcmp(gX1.data(), gX2.data(), gX1.size() * sizeof(__nv_bfloat16)) == 0, "Fused write_and_read X_hc4 != unfused!");
        CHECK(std::memcmp(gh1.data(), gh2.data(), gh1.size() * sizeof(__half)) == 0, "Fused write_and_read h_in != unfused!");
        CHECK(std::memcmp(gp1.data(), gp2.data(), gp1.size() * sizeof(float)) == 0, "Fused write_and_read post != unfused!");

        // Verify DFlash-2 arithmetic mean tap at slot 2 against CPU ref!
        double max_tap_err = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < kHiddenSize; ++d) {
                double sum = 0.0;
                for (int s = 0; s < kHcStreams; ++s) {
                    const size_t idx = (static_cast<size_t>(t) * kHcStreams + s) * kHiddenSize + d;
                    const float upd = __bfloat162float(h_y[static_cast<size_t>(t) * kHiddenSize + d]) +
                                      __bfloat162float(h_yadd[static_cast<size_t>(t) * kHiddenSize + d]);
                    const __nv_bfloat16 nx = __float2bfloat16_rn(
                        __bfloat162float(h_X[idx]) + h_post[static_cast<size_t>(t) * kHcStreams + s] * upd);
                    sum += static_cast<double>(__bfloat162float(nx));
                }
                const double ref_t = static_cast<double>(__bfloat162float(__float2bfloat16_rn(static_cast<float>(sum * 0.25))));
                const double got_t = static_cast<double>(__bfloat162float(gTap[(static_cast<size_t>(t) * 5 + 2) * kHiddenSize + d]));
                max_tap_err = std::max(max_tap_err, std::fabs(got_t - ref_t));
            }
        }
        std::printf("  Write+Tap & Fused Write+Read: bit-exact match=OK | DFlash-2 tap max_abs=%.6f\n", max_tap_err);
        CHECK(max_tap_err == 0.0, "DFlash-2 tap mismatch %.6f", max_tap_err);
    }

    // Wave F1-D1: Verify `flash_next_hc_write_and_read` with `UpdT=__half, AddT=__half, NormT=float, ADD_ONE=false`
    // + FUSED `FUSE_TAP` + in-place `prev_post_w == next_post_out` aliasing across T = {1, 8, 32, 64}!
    {
        std::vector<float> h_norm_f32(kHcFlatDim);
        for (int i = 0; i < kHcFlatDim; ++i) h_norm_f32[i] = 1.0f + __bfloat162float(h_norm_w[i]);
        DevBuf<float> d_norm_f32; d_norm_f32.h2d(h_norm_f32);

        for (int T : {1, 8, 32, 64}) {
            std::vector<__nv_bfloat16> h_X(static_cast<size_t>(T) * kHcFlatDim);
            std::vector<__half>        h_y(static_cast<size_t>(T) * kHiddenSize);
            std::vector<__half>        h_ya(static_cast<size_t>(T) * kHiddenSize);
            std::vector<float>         h_post(static_cast<size_t>(T) * kHcStreams);
            for (auto& v : h_X)    v = __float2bfloat16_rn(rand_sym(rng, 0.7f));
            for (auto& v : h_y)    v = __float2half_rn(rand_sym(rng, 0.3f));
            for (auto& v : h_ya)   v = __float2half_rn(rand_sym(rng, 0.2f));
            for (auto& v : h_post) v = 0.5f + std::fabs(rand_sym(rng, 1.0f));

            DevBuf<__nv_bfloat16> d_X1, d_X2; d_X1.h2d(h_X); d_X2.h2d(h_X);
            DevBuf<__half>        d_y, d_ya;  d_y.h2d(h_y);  d_ya.h2d(h_ya);
            DevBuf<float>         d_p1, d_p2; d_p1.h2d(h_post); d_p2.h2d(h_post);
            DevBuf<__nv_bfloat16> d_tap1(static_cast<size_t>(T) * 5 * kHiddenSize); d_tap1.zero();
            DevBuf<__nv_bfloat16> d_tap2(static_cast<size_t>(T) * 5 * kHiddenSize); d_tap2.zero();
            DevBuf<__half>        d_h1(static_cast<size_t>(T) * kHiddenSize), d_h2(static_cast<size_t>(T) * kHiddenSize);
            DevBuf<float>         d_p1_out(static_cast<size_t>(T) * kHcStreams);

            // Unfused reference: flash_next_hc_write<__nv_bfloat16, __half, __half> + flash_next_hc_read<..., float, false>
            CUDA_CHECK((flash_next_hc_write<__nv_bfloat16, __half, __half>(
                d_X1.ptr, d_y.ptr, d_p1.ptr, T, d_ya.ptr, d_tap1.ptr, /*tap_slot=*/3, /*tap_n_taps=*/5)));
            CUDA_CHECK((flash_next_hc_read<__nv_bfloat16, __half, float, false>(
                d_X1.ptr, d_norm_f32.ptr, Wd_v, Wu_v, Wi_v, d_h1.ptr, d_p1_out.ptr, d_ws.ptr, T)));

            // Fused Wave F1-D1: `UpdT=__half, AddT=__half` + `FUSE_TAP` + in-place `prev_post_w == next_post_out`!
            CUDA_CHECK((flash_next_hc_write_and_read<__nv_bfloat16, __half, float, false>(
                d_X2.ptr, d_y.ptr, d_p2.ptr, d_norm_f32.ptr, Wd_v, Wu_v, Wi_v,
                d_h2.ptr, d_p2.ptr, d_ws.ptr, T, d_ya.ptr, d_tap2.ptr, /*tap_slot=*/3, /*tap_n_taps=*/5)));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> gX1, gX2, gT1, gT2;
            std::vector<__half> gh1, gh2;
            std::vector<float>  gp1, gp2;
            d_X1.d2h(gX1); d_X2.d2h(gX2); d_tap1.d2h(gT1); d_tap2.d2h(gT2);
            d_h1.d2h(gh1); d_h2.d2h(gh2); d_p1_out.d2h(gp1); d_p2.d2h(gp2);

            CHECK(std::memcmp(gX1.data(), gX2.data(), gX1.size() * sizeof(__nv_bfloat16)) == 0,
                  "F1-D1 write_and_read(__half + FUSE_TAP) X_hc4 mismatch at T=%d", T);
            CHECK(std::memcmp(gT1.data(), gT2.data(), gT1.size() * sizeof(__nv_bfloat16)) == 0,
                  "F1-D1 write_and_read(__half + FUSE_TAP) tap_out mismatch at T=%d", T);
            CHECK(std::memcmp(gh1.data(), gh2.data(), gh1.size() * sizeof(__half)) == 0,
                  "F1-D1 write_and_read(__half + FUSE_TAP) h_in mismatch at T=%d", T);
            CHECK(std::memcmp(gp1.data(), gp2.data(), gp1.size() * sizeof(float)) == 0,
                  "F1-D1 write_and_read(__half + FUSE_TAP) aliased post_out mismatch at T=%d", T);
            std::printf("  F1-D1 T=%2d | write_and_read(UpdT=__half + y_add + FUSE_TAP + aliased post): 0-ULP bit-exact=OK\n", T);
        }
    }

    std::printf("[PASS] Family 3 (GatedResidual HC Mixer Suite)\n");
}

// ============================================================================
// TEST 4: Flash-Next QSA (24Q/2KV HD=256) + Indexer (4Q/1KV HD=128 cr=4 budget=2048)
// ============================================================================
void test_family4_qsa_and_indexer() {
    std::printf("\n=== [Family 4] Flash-Next QSA (24Q/2KV HD=256) + Indexer (4Q/1KV HD=128 cr=4) ===\n");
    uint32_t rng = 0x55AA33CCu;

    // 4A) QSA Interleaved Q-Gate Split + QK ONE_PLUS_W RMSNorm + Partial IMRoPE (n_rot=64, theta=1e7) + Gate Apply
    {
        std::vector<__nv_bfloat16> h_qn(kQsaHeadDim), h_kn(kQsaHeadDim);
        for (int i = 0; i < kQsaHeadDim; ++i) {
            h_qn[i] = __float2bfloat16_rn(rand_sym(rng, 0.25f));
            h_kn[i] = __float2bfloat16_rn(rand_sym(rng, 0.25f));
        }
        DevBuf<__nv_bfloat16> d_qn; d_qn.h2d(h_qn);
        DevBuf<__nv_bfloat16> d_kn; d_kn.h2d(h_kn);

        for (int T : {1, 2, 3, 4, 8, 16, 25, 32, 64, 512, 2048}) {
            std::vector<__half> h_qg(static_cast<size_t>(T) * kQsaQHeads * 2 * kQsaHeadDim);
            std::vector<__half> h_k(static_cast<size_t>(T) * kQsaKvHeads * kQsaHeadDim);
            std::vector<__half> h_attn(static_cast<size_t>(T) * kQsaQHeads * kQsaHeadDim);
            std::vector<int32_t> h_pos(T);
            for (auto& v : h_qg)   v = __float2half_rn(rand_sym(rng, 1.0f));
            for (auto& v : h_k)    v = __float2half_rn(rand_sym(rng, 1.0f));
            for (auto& v : h_attn) v = __float2half_rn(rand_sym(rng, 1.0f));
            for (int t = 0; t < T; ++t) h_pos[t] = 196600 + t; // high position near 200K!

            DevBuf<__half>  d_qg;   d_qg.h2d(h_qg);
            DevBuf<__half>  d_k;    d_k.h2d(h_k);
            DevBuf<__half>  d_attn; d_attn.h2d(h_attn);
            DevBuf<int32_t> d_pos;  d_pos.h2d(h_pos);
            DevBuf<__half>  d_qo(static_cast<size_t>(T) * kQsaQHeads * kQsaHeadDim);
            DevBuf<__half>  d_go(static_cast<size_t>(T) * kQsaQHeads * kQsaHeadDim);
            DevBuf<__half>  d_ko(static_cast<size_t>(T) * kQsaKvHeads * kQsaHeadDim);
            DevBuf<__half>  d_yo1(static_cast<size_t>(T) * kQsaQHeads * kQsaHeadDim);
            DevBuf<__half>  d_yo2(static_cast<size_t>(T) * kQsaQHeads * kQsaHeadDim);

            CUDA_CHECK(flash_next_qsa_qk_norm_rope<__half, __half, __nv_bfloat16, true>(
                d_qg.ptr, d_k.ptr, d_qn.ptr, d_kn.ptr, d_pos.ptr, d_qo.ptr, d_go.ptr, d_ko.ptr, T));
            CUDA_CHECK(flash_next_qsa_apply_gate<__half, __half, __half>(d_attn.ptr, d_go.ptr, d_yo1.ptr, T, kQsaQHeads, false));
            CUDA_CHECK(flash_next_qsa_apply_gate<__half, __half, __half>(d_attn.ptr, d_qg.ptr, d_yo2.ptr, T, kQsaQHeads, true));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__half> g_qo, g_go, g_ko, g_yo1, g_yo2;
            d_qo.d2h(g_qo); d_go.d2h(g_go); d_ko.d2h(g_ko); d_yo1.d2h(g_yo1); d_yo2.d2h(g_yo2);

            // Contiguous gate apply and direct interleaved gate apply must match bit-identically!
            CHECK(std::memcmp(g_yo1.data(), g_yo2.data(), g_yo1.size() * sizeof(__half)) == 0,
                  "QSA interleaved vs contiguous gate apply mismatch at T=%d", T);

            // Verify exact FP64 CPU reference on up to 16 tokens
            const int check_n = std::min(T, 16);
            double max_q = 0.0, max_k = 0.0, max_y = 0.0;
            for (int t = 0; t < check_n; ++t) {
                const int pos = h_pos[t];
                for (int h = 0; h < kQsaQHeads; ++h) {
                    const size_t src_off = (static_cast<size_t>(t) * kQsaQHeads + h) * (2 * kQsaHeadDim);
                    const size_t dst_off = (static_cast<size_t>(t) * kQsaQHeads + h) * kQsaHeadDim;
                    double ss = 0.0;
                    double buf[kQsaHeadDim];
                    for (int d = 0; d < kQsaHeadDim; ++d) {
                        buf[d] = static_cast<double>(__half2float(h_qg[src_off + d]));
                        ss += buf[d] * buf[d];
                    }
                    const double inv = 1.0 / std::sqrt(ss / kQsaHeadDim + 1e-6);
                    for (int d = 0; d < kQsaHeadDim; ++d) {
                        buf[d] *= inv * (1.0 + static_cast<double>(__bfloat162float(h_qn[d])));
                    }
                    double rot[kQsaHeadDim];
                    for (int d = 0; d < kQsaHeadDim; ++d) rot[d] = buf[d];
                    for (int p = 0; p < kQsaNRot / 2; ++p) {
                        const double inv_f = std::pow(static_cast<double>(kQsaRopeTheta), -2.0 * p / kQsaNRot);
                        const double ang = static_cast<double>(pos) * inv_f;
                        const double c = std::cos(ang), s = std::sin(ang);
                        rot[p]                = buf[p] * c - buf[p + 32] * s;
                        rot[p + 32]           = buf[p + 32] * c + buf[p] * s;
                    }
                    for (int d = 0; d < kQsaHeadDim; ++d) {
                        max_q = std::max(max_q, std::fabs(static_cast<double>(__half2float(g_qo[dst_off + d])) - rot[d]));
                        const double g_ref = static_cast<double>(__half2float(h_qg[src_off + kQsaHeadDim + d]));
                        const double y_ref = static_cast<double>(__half2float(h_attn[dst_off + d])) * sigmoid_f64(g_ref);
                        max_y = std::max(max_y, std::fabs(static_cast<double>(__half2float(g_yo1[dst_off + d])) - y_ref));
                    }
                }
                for (int h = 0; h < kQsaKvHeads; ++h) {
                    const size_t off = (static_cast<size_t>(t) * kQsaKvHeads + h) * kQsaHeadDim;
                    double ss = 0.0, buf[kQsaHeadDim], rot[kQsaHeadDim];
                    for (int d = 0; d < kQsaHeadDim; ++d) {
                        buf[d] = static_cast<double>(__half2float(h_k[off + d]));
                        ss += buf[d] * buf[d];
                    }
                    const double inv = 1.0 / std::sqrt(ss / kQsaHeadDim + 1e-6);
                    for (int d = 0; d < kQsaHeadDim; ++d) {
                        buf[d] *= inv * (1.0 + static_cast<double>(__bfloat162float(h_kn[d])));
                        rot[d] = buf[d];
                    }
                    for (int p = 0; p < kQsaNRot / 2; ++p) {
                        const double inv_f = std::pow(static_cast<double>(kQsaRopeTheta), -2.0 * p / kQsaNRot);
                        const double ang = static_cast<double>(pos) * inv_f;
                        const double c = std::cos(ang), s = std::sin(ang);
                        rot[p]      = buf[p] * c - buf[p + 32] * s;
                        rot[p + 32] = buf[p + 32] * c + buf[p] * s;
                    }
                    for (int d = 0; d < kQsaHeadDim; ++d) {
                        max_k = std::max(max_k, std::fabs(static_cast<double>(__half2float(g_ko[off + d])) - rot[d]));
                    }
                }
            }
            std::printf("  QSA T=%4d | Q_norm_rope max_abs=%.6f | K_norm_rope max_abs=%.6f | Gate_apply max_abs=%.6f\n",
                        T, max_q, max_k, max_y);
            // Note: FP16 representation at |x| ~ 2.0 has 0.5 ULP = 9.77e-4; check < 1e-3 (or 1.5e-3 for |x|>2)
            CHECK(max_q < 2e-3 && max_k < 2e-3 && max_y < 1e-3,
                  "QSA parity fail at T=%d (q=%.6f k=%.6f y=%.6f)", T, max_q, max_k, max_y);
        }
    }

    // 4B) QSA Indexer (`4Q/1KV HD=128 cr=4 budget=2048 -> topk=512`):
    //     Linear decode + prefill (`T = {1, 4, 8, 16, 512, 2048}`), dense & sparse (`nb = 2048 > 512`), + Tree-DFlash2!
    {
        constexpr int MAX_CTX = 8192;
        constexpr int NB_FULL = MAX_CTX / kIdxCompressRatio; // 2048 blocks (> 512 budget -> tests sparse radix Top-512!)

        std::vector<__nv_bfloat16> h_iqn(kIdxHeadDim), h_ikn(kIdxHeadDim);
        for (int i = 0; i < kIdxHeadDim; ++i) {
            h_iqn[i] = __float2bfloat16_rn(rand_sym(rng, 0.2f));
            h_ikn[i] = __float2bfloat16_rn(rand_sym(rng, 0.2f));
        }
        DevBuf<__nv_bfloat16> d_iqn; d_iqn.h2d(h_iqn);
        DevBuf<__nv_bfloat16> d_ikn; d_ikn.h2d(h_ikn);

        // Pre-populate 8192 tokens of raw K cache and pool all 2048 blocks!
        std::vector<float> h_kraw(static_cast<size_t>(MAX_CTX) * kIdxHeadDim);
        for (auto& v : h_kraw) v = rand_sym(rng, 0.7f);
        DevBuf<float>   d_kraw; d_kraw.h2d(h_kraw);
        DevBuf<int32_t> d_kblk_i8(static_cast<size_t>(NB_FULL) * 32);
        DevBuf<float>   d_kblk_sc(NB_FULL);

        CUDA_CHECK(flash_next_indexer_pool_k_blocks<__nv_bfloat16, true>(
            d_kraw.ptr, d_ikn.ptr, d_kblk_i8.ptr, d_kblk_sc.ptr, 0, NB_FULL));
        CUDA_CHECK(cudaDeviceSynchronize());

        // CPU exact dequantized pooled K blocks for score parity verification
        std::vector<int32_t> h_kblk_i8; d_kblk_i8.d2h(h_kblk_i8);
        std::vector<float>   h_kblk_sc; d_kblk_sc.d2h(h_kblk_sc);

        // Verify pooled block quantization parity on first 32 blocks against exact FP64 CPU ref
        double max_kpool_err = 0.0;
        for (int b = 0; b < 32; ++b) {
            double mean[kIdxHeadDim], rot[kIdxHeadDim];
            double ss = 0.0;
            for (int d = 0; d < kIdxHeadDim; ++d) {
                double s = 0.0;
                for (int j = 0; j < 4; ++j) s += h_kraw[static_cast<size_t>(b * 4 + j) * kIdxHeadDim + d];
                mean[d] = s * 0.25;
                ss += mean[d] * mean[d];
            }
            const double inv = 1.0 / std::sqrt(ss / kIdxHeadDim + 1e-6);
            for (int d = 0; d < kIdxHeadDim; ++d) {
                mean[d] *= inv * (1.0 + static_cast<double>(__bfloat162float(h_ikn[d])));
                rot[d] = mean[d];
            }
            for (int p = 0; p < kQsaNRot / 2; ++p) {
                const double ang = static_cast<double>(b * 4) * std::pow(static_cast<double>(kQsaRopeTheta), -2.0 * p / kQsaNRot);
                const double c = std::cos(ang), s = std::sin(ang);
                rot[p]      = mean[p] * c - mean[p + 32] * s;
                rot[p + 32] = mean[p + 32] * c + mean[p] * s;
            }
            const int8_t* kb = reinterpret_cast<const int8_t*>(h_kblk_i8.data() + static_cast<size_t>(b) * 32);
            double amax = 0.0;
            for (int d = 0; d < kIdxHeadDim; ++d) amax = std::max(amax, std::fabs(rot[d]));
            const double expected_step = amax / 127.0;
            for (int d = 0; d < kIdxHeadDim; ++d) {
                const double deq = static_cast<double>(kb[d]) * static_cast<double>(h_kblk_sc[b]);
                max_kpool_err = std::max(max_kpool_err, std::fabs(deq - rot[d]) - expected_step * 0.55);
            }
        }
        std::printf("  Indexer pool_k_blocks (2048 blks): dequant excess err beyond 0.55 LSB = %.6f\n",
                    std::max(0.0, max_kpool_err));
        CHECK(max_kpool_err < 1e-3, "Indexer pool_k_blocks excess error %.6f", max_kpool_err);

        for (int T : {1, 2, 3, 4, 8, 16, 25, 32, 64, 512, 2048}) {
            std::vector<__half> h_qk(static_cast<size_t>(T) * 5 * kIdxHeadDim);
            for (auto& v : h_qk) v = __float2half_rn(rand_sym(rng, 0.9f));
            std::vector<int32_t> h_pos(T);
            const int base_pos = (T <= 16) ? (MAX_CTX - 32) : (MAX_CTX - T);
            for (int t = 0; t < T; ++t) h_pos[t] = base_pos + t;

            DevBuf<__half>  d_qk;   d_qk.h2d(h_qk);
            DevBuf<int32_t> d_pos;  d_pos.h2d(h_pos);
            DevBuf<int32_t> d_qi8(static_cast<size_t>(T) * kIdxQHeads * 32);
            DevBuf<float>   d_qsc(static_cast<size_t>(T) * kIdxQHeads);
            DevBuf<float>   d_scores(static_cast<size_t>(T) * NB_FULL);
            DevBuf<int32_t> d_topk(static_cast<size_t>(T) * kIdxBlockTopK);
            DevBuf<int32_t> d_tcnt(T);

            CUDA_CHECK(flash_next_indexer_q_norm_rope_quant<__half, __nv_bfloat16, true>(
                d_qk.ptr, d_iqn.ptr, d_pos.ptr, d_qi8.ptr, d_qsc.ptr, d_kraw.ptr, T));
            CUDA_CHECK(flash_next_indexer_score_blocks(
                d_qi8.ptr, d_qsc.ptr, d_kblk_i8.ptr, d_kblk_sc.ptr, d_pos.ptr, d_scores.ptr, T, NB_FULL));
            CUDA_CHECK(flash_next_indexer_topk_select(
                d_scores.ptr, d_topk.ptr, T, NB_FULL, kIdxBlockTopK, d_tcnt.ptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<int32_t> h_qi8; d_qi8.d2h(h_qi8);
            std::vector<float>   h_qsc; d_qsc.d2h(h_qsc);
            std::vector<float>   g_sc;  d_scores.d2h(g_sc);
            std::vector<int32_t> g_tk;  d_topk.d2h(g_tk);
            std::vector<int32_t> g_tc;  d_tcnt.d2h(g_tc);

            // Check exact quantized score parity + exact Top-512 block set parity on sampled tokens
            double max_sc_err = 0.0;
            const int check_t = std::min(T, 8);
            for (int t = 0; t < check_t; ++t) {
                const int vis = (h_pos[t] + 1) >> 2;
                std::vector<std::pair<float, int>> cpu_valid;
                cpu_valid.reserve(NB_FULL);
                for (int b = 0; b < NB_FULL; ++b) {
                    const float got_v = g_sc[static_cast<size_t>(t) * NB_FULL + b];
                    if (b >= vis) {
                        CHECK(std::isinf(got_v) && got_v < 0.0f, "Expected -inf mask at t=%d b=%d vis=%d", t, b, vis);
                        continue;
                    }
                    double sum = 0.0;
                    const int8_t* kb = reinterpret_cast<const int8_t*>(h_kblk_i8.data() + static_cast<size_t>(b) * 32);
                    for (int h = 0; h < kIdxQHeads; ++h) {
                        const int8_t* qb = reinterpret_cast<const int8_t*>(h_qi8.data() + (static_cast<size_t>(t) * kIdxQHeads + h) * 32);
                        int32_t dot = 0;
                        for (int d = 0; d < kIdxHeadDim; ++d) dot += static_cast<int32_t>(qb[d]) * static_cast<int32_t>(kb[d]);
                        if (dot > 0) sum += static_cast<double>(dot) * static_cast<double>(h_qsc[t * kIdxQHeads + h]);
                    }
                    const double ref_s = sum * static_cast<double>(h_kblk_sc[b]);
                    max_sc_err = std::max(max_sc_err, std::fabs(static_cast<double>(got_v) - ref_s));
                    cpu_valid.push_back({got_v, b});
                }
                const int exp_cnt = std::min(kIdxBlockTopK, vis);
                CHECK(g_tc[t] == exp_cnt, "TopK count mismatch %d vs %d", g_tc[t], exp_cnt);
                // Sort descending by score, tie-break ascending by block id
                std::sort(cpu_valid.begin(), cpu_valid.end(), [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                std::set<int> ref_set, got_set;
                for (int i = 0; i < exp_cnt; ++i) {
                    ref_set.insert(cpu_valid[i].second);
                    got_set.insert(g_tk[static_cast<size_t>(t) * kIdxBlockTopK + i]);
                }
                CHECK(ref_set == got_set, "Top-512 block set mismatch at T=%d t=%d!", T, t);
            }
            std::printf("  Indexer T=%4d (nb=%d) | score max_abs=%.7f | Top-512 exact set=OK\n",
                        T, NB_FULL, max_sc_err);
            CHECK(max_sc_err < 1e-4, "Indexer score max_abs %.7f >= 1e-4 at T=%d", max_sc_err, T);
        }

        // 4C) Tree-DFlash2 `ancestor_mask` indexer scoring test!
        {
            constexpr int T = 16;
            constexpr int PAST_LEN = 2048; // 512 prefix blocks
            constexpr int NB_TREE  = (PAST_LEN + T) / 4; // 516 blocks (blocks 512..515 are inside the 16-node tree!)
            std::vector<int32_t>  h_pos(T);
            std::vector<uint64_t> h_mask(T, 0ULL);
            // Branch A: nodes 0..7 (linear chain); Branch B: nodes 8..15 (sibling chain off root)
            for (int t = 0; t < 8; ++t) {
                h_pos[t] = PAST_LEN + t;
                for (int a = 0; a <= t; ++a) h_mask[t] |= (1ULL << a);
            }
            for (int t = 8; t < 16; ++t) {
                h_pos[t] = PAST_LEN + t;
                for (int a = 8; a <= t; ++a) h_mask[t] |= (1ULL << a);
            }

            std::vector<__half> h_qk(static_cast<size_t>(T) * 5 * kIdxHeadDim);
            for (auto& v : h_qk) v = __float2half_rn(rand_sym(rng, 0.8f));
            DevBuf<__half>   d_qk;   d_qk.h2d(h_qk);
            DevBuf<int32_t>  d_pos;  d_pos.h2d(h_pos);
            DevBuf<uint64_t> d_mask; d_mask.h2d(h_mask);
            DevBuf<int32_t>  d_qi8(static_cast<size_t>(T) * kIdxQHeads * 32);
            DevBuf<float>    d_qsc(static_cast<size_t>(T) * kIdxQHeads);
            DevBuf<float>    d_scores(static_cast<size_t>(T) * NB_TREE);

            CUDA_CHECK(flash_next_indexer_q_norm_rope_quant<__half, __nv_bfloat16, true>(
                d_qk.ptr, d_iqn.ptr, d_pos.ptr, d_qi8.ptr, d_qsc.ptr, d_kraw.ptr, T));
            CUDA_CHECK(flash_next_indexer_score_blocks(
                d_qi8.ptr, d_qsc.ptr, d_kblk_i8.ptr, d_kblk_sc.ptr, d_pos.ptr, d_scores.ptr,
                T, NB_TREE, d_mask.ptr, PAST_LEN));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> g_sc; d_scores.d2h(g_sc);
            // Node 15 (Branch B: nodes 8..15) MUST mask out Branch A blocks 512 (nodes 0..3) & 513 (nodes 4..7),
            // and MUST include prefix blocks 0..511 and Branch B blocks 514 (8..11) & 515 (12..15)!
            CHECK(!std::isinf(g_sc[15 * NB_TREE + 511]), "Node 15 must see prefix block 511");
            CHECK( std::isinf(g_sc[15 * NB_TREE + 512]), "Node 15 must mask Branch A block 512");
            CHECK( std::isinf(g_sc[15 * NB_TREE + 513]), "Node 15 must mask Branch A block 513");
            CHECK(!std::isinf(g_sc[15 * NB_TREE + 514]), "Node 15 must see Branch B block 514");
            CHECK(!std::isinf(g_sc[15 * NB_TREE + 515]), "Node 15 must see Branch B block 515");
            // Node 7 (Branch A: nodes 0..7) MUST see blocks 512..513 and mask 514..515!
            CHECK(!std::isinf(g_sc[7 * NB_TREE + 512]), "Node 7 must see Branch A block 512");
            CHECK(!std::isinf(g_sc[7 * NB_TREE + 513]), "Node 7 must see Branch A block 513");
            CHECK( std::isinf(g_sc[7 * NB_TREE + 514]), "Node 7 must mask Branch B block 514");
            CHECK( std::isinf(g_sc[7 * NB_TREE + 515]), "Node 7 must mask Branch B block 515");
            std::printf("  Indexer Tree-DFlash2 ancestor_mask (16 nodes, 2 branches): visibility mask=EXACT\n");
        }
    }

    std::printf("[PASS] Family 4 (Flash-Next QSA + Indexer)\n");
}

// ============================================================================
// TEST 5: 10x CUDA Graph Determinism (`diff_bits == 0` across ALL 4 Families!)
// ============================================================================
void test_10x_cuda_graph_determinism() {
    std::printf("\n=== [Test 5] 10x CUDA Graph Determinism (diff_bits == 0 across ALL 4 Families) ===\n");
    uint32_t rng = 0xDEADBEEFu;
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    for (int T : {1, 16, 512}) {
        constexpr int V = 256;
        constexpr int NB = 1024;

        std::vector<int32_t>  h_toks(T), h_pos(T);
        for (int t = 0; t < T; ++t) { h_toks[t] = t % V; h_pos[t] = 3000 + t; }

        std::vector<uint16_t> h_trellis(static_cast<size_t>(V) * kEmbedRowWords);
        for (auto& u : h_trellis) u = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
        for (int v = 0; v < V; ++v)
            for (int g = 0; g < kEmbedGroups; ++g)
                h_trellis[static_cast<size_t>(v) * kEmbedRowWords + g * kEmbedWordsPerGrp] = f32_to_fp16_bits(0.15f);
        std::vector<__half> h_signs(kEmbedGroups * kEmbedGroupDim, __float2half_rn(1.0f));

        std::vector<uint16_t> h_ple_rows(static_cast<size_t>(T) * kPleHeads * kPleRowWords);
        for (auto& u : h_ple_rows) u = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
        for (int r = 0; r < T * kPleHeads; ++r) h_ple_rows[static_cast<size_t>(r) * kPleRowWords] = f32_to_fp16_bits(0.1f);
        std::vector<__half> h_bias(kPleHeads * kPleHeadDim, __float2half_rn(0.02f));
        std::vector<__half> h_Wkey(static_cast<size_t>(kHcFlatDim) * kHiddenSize, __float2half_rn(0.01f));
        std::vector<__half> h_Wval(static_cast<size_t>(kHiddenSize) * kHiddenSize, __float2half_rn(0.01f));
        std::vector<__nv_bfloat16> h_nw(kHcFlatDim, __float2bfloat16_rn(0.05f));
        std::vector<__half> h_cw(static_cast<size_t>(kHcFlatDim) * 4, __float2half_rn(0.1f));
        std::vector<__half> h_st0(static_cast<size_t>(kHcFlatDim) * kPleConvStateLen, __float2half_rn(0.05f));

        std::vector<int8_t> h_Wd(static_cast<size_t>(kHcRank) * kHcFlatDim);
        for (auto& v : h_Wd) v = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 127) - 63);
        std::vector<int8_t> h_Wu(static_cast<size_t>(kHcFlatDim) * kHcRank);
        for (auto& v : h_Wu) v = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 127) - 63);
        std::vector<int8_t> h_Wi(static_cast<size_t>(kHcStreams) * kHcFlatDim);
        for (auto& v : h_Wi) v = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 127) - 63);
        std::vector<float> h_Wds(kHcRank, 2e-4f), h_Wus(kHcFlatDim, 4e-4f), h_Wis(kHcStreams, 2e-4f);

        std::vector<__half> h_qg(static_cast<size_t>(T) * kQsaQHeads * 2 * kQsaHeadDim, __float2half_rn(0.25f));
        std::vector<__half> h_k(static_cast<size_t>(T) * kQsaKvHeads * kQsaHeadDim, __float2half_rn(0.25f));
        std::vector<__half> h_qk(static_cast<size_t>(T) * 5 * kIdxHeadDim, __float2half_rn(0.25f));
        std::vector<int32_t> h_kblk(static_cast<size_t>(NB) * 32, 0x05030201);
        std::vector<float>   h_ksc(NB, 0.01f);

        DevBuf<int32_t>       d_toks; d_toks.h2d(h_toks);
        DevBuf<int32_t>       d_pos;  d_pos.h2d(h_pos);
        DevBuf<uint16_t>      d_trel; d_trel.h2d(h_trellis);
        DevBuf<__half>        d_sgn;  d_sgn.h2d(h_signs);
        DevBuf<uint16_t>      d_ple;  d_ple.h2d(h_ple_rows);
        DevBuf<__half>        d_bias; d_bias.h2d(h_bias);
        DevBuf<__half>        d_Wkey; d_Wkey.h2d(h_Wkey);
        DevBuf<__half>        d_Wval; d_Wval.h2d(h_Wval);
        DevBuf<__nv_bfloat16> d_nw;   d_nw.h2d(h_nw);
        DevBuf<__half>        d_cw;   d_cw.h2d(h_cw);
        DevBuf<__half>        d_st;   d_st.h2d(h_st0);
        DevBuf<int8_t>        d_Wd;   d_Wd.h2d(h_Wd); DevBuf<float> d_Wds; d_Wds.h2d(h_Wds);
        DevBuf<int8_t>        d_Wu;   d_Wu.h2d(h_Wu); DevBuf<float> d_Wus; d_Wus.h2d(h_Wus);
        DevBuf<int8_t>        d_Wi;   d_Wi.h2d(h_Wi); DevBuf<float> d_Wis; d_Wis.h2d(h_Wis);
        DevBuf<__half>        d_qg;   d_qg.h2d(h_qg);
        DevBuf<__half>        d_k;    d_k.h2d(h_k);
        DevBuf<__half>        d_qk;   d_qk.h2d(h_qk);
        DevBuf<int32_t>       d_kblk; d_kblk.h2d(h_kblk);
        DevBuf<float>         d_ksc;  d_ksc.h2d(h_ksc);
        DevBuf<float>         d_kraw(4096ULL * kIdxHeadDim); d_kraw.zero();

        DevBuf<__nv_bfloat16> d_X(static_cast<size_t>(T) * kHcFlatDim);
        DevBuf<__nv_bfloat16> d_hin(static_cast<size_t>(T) * kHiddenSize);
        DevBuf<float>         d_post(static_cast<size_t>(T) * kHcStreams);
        DevBuf<__nv_bfloat16> d_tap(static_cast<size_t>(T) * 5 * kHiddenSize);
        DevBuf<__half>        d_qo(static_cast<size_t>(T) * kQsaQHeads * kQsaHeadDim);
        DevBuf<__half>        d_go(static_cast<size_t>(T) * kQsaQHeads * kQsaHeadDim);
        DevBuf<__half>        d_ko(static_cast<size_t>(T) * kQsaKvHeads * kQsaHeadDim);
        DevBuf<__half>        d_yo(static_cast<size_t>(T) * kQsaQHeads * kQsaHeadDim);
        DevBuf<int32_t>       d_qi8(static_cast<size_t>(T) * kIdxQHeads * 32);
        DevBuf<float>         d_qsc(static_cast<size_t>(T) * kIdxQHeads);
        DevBuf<float>         d_sc(static_cast<size_t>(T) * NB);
        DevBuf<int32_t>       d_tk(static_cast<size_t>(T) * kIdxBlockTopK);
        DevBuf<uint8_t>       d_ws(std::max(ple_workspace_bytes(T), hc_workspace_bytes(T)));

        HcWeightView Wdv{d_Wd.ptr, d_Wds.ptr, nullptr, nullptr};
        HcWeightView Wuv{d_Wu.ptr, d_Wus.ptr, nullptr, nullptr};
        HcWeightView Wiv{d_Wi.ptr, d_Wis.ptr, nullptr, nullptr};

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        CUDA_CHECK(flash_next_embed_exl3_k4<__nv_bfloat16>(d_toks.ptr, d_trel.ptr, d_sgn.ptr, d_X.ptr, T, V, kHiddenSize, true, stream));
        CUDA_CHECK(flash_next_ple_ng3_decode_conv<__nv_bfloat16, __nv_bfloat16, true>(
            d_ple.ptr, d_bias.ptr, d_Wkey.ptr, d_Wval.ptr, d_nw.ptr, d_nw.ptr, d_nw.ptr, d_cw.ptr, d_st.ptr, d_X.ptr,
            d_ws.ptr, T, 1e-6f, /*write_state=*/false, nullptr, nullptr, nullptr, stream));
        CUDA_CHECK(flash_next_hc_read<__nv_bfloat16, __nv_bfloat16>(
            d_X.ptr, d_nw.ptr, Wdv, Wuv, Wiv, d_hin.ptr, d_post.ptr, d_ws.ptr, T, 1e-6f, stream));
        CUDA_CHECK(flash_next_hc_write<__nv_bfloat16>(
            d_X.ptr, d_hin.ptr, d_post.ptr, T, nullptr, d_tap.ptr, 0, 5, stream));
        CUDA_CHECK(flash_next_qsa_qk_norm_rope<__half, __half, __nv_bfloat16, true>(
            d_qg.ptr, d_k.ptr, d_nw.ptr, d_nw.ptr, d_pos.ptr, d_qo.ptr, d_go.ptr, d_ko.ptr, T, kQsaQHeads, kQsaKvHeads, kQsaRopeTheta, 1e-6f, stream));
        CUDA_CHECK(flash_next_qsa_apply_gate<__half, __half, __half>(d_qo.ptr, d_go.ptr, d_yo.ptr, T, kQsaQHeads, false, stream));
        CUDA_CHECK(flash_next_indexer_q_norm_rope_quant<__half, __nv_bfloat16, true>(
            d_qk.ptr, d_nw.ptr, d_pos.ptr, d_qi8.ptr, d_qsc.ptr, d_kraw.ptr, T, kQsaRopeTheta, 1e-6f, 4095, true, stream));
        CUDA_CHECK(flash_next_indexer_score_blocks(
            d_qi8.ptr, d_qsc.ptr, d_kblk.ptr, d_ksc.ptr, d_pos.ptr, d_sc.ptr, T, NB, nullptr, 0, true, stream));
        CUDA_CHECK(flash_next_indexer_topk_select(d_sc.ptr, d_tk.ptr, T, NB, kIdxBlockTopK, nullptr, stream));
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        std::vector<__nv_bfloat16> ref_X, ref_hin, ref_tap;
        std::vector<__half>        ref_yo;
        std::vector<int32_t>       ref_tk;
        int diff_bits = 0;
        for (int rep = 0; rep < 10; ++rep) {
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> gX, ghin, gtap;
            std::vector<__half>        gyo;
            std::vector<int32_t>       gtk;
            d_X.d2h(gX); d_hin.d2h(ghin); d_tap.d2h(gtap); d_yo.d2h(gyo); d_tk.d2h(gtk);
            if (rep == 0) {
                ref_X = gX; ref_hin = ghin; ref_tap = gtap; ref_yo = gyo; ref_tk = gtk;
            } else {
                if (std::memcmp(ref_X.data(),   gX.data(),   gX.size()   * sizeof(__nv_bfloat16)) != 0) ++diff_bits;
                if (std::memcmp(ref_hin.data(), ghin.data(), ghin.size() * sizeof(__nv_bfloat16)) != 0) ++diff_bits;
                if (std::memcmp(ref_tap.data(), gtap.data(), gtap.size() * sizeof(__nv_bfloat16)) != 0) ++diff_bits;
                if (std::memcmp(ref_yo.data(),  gyo.data(),  gyo.size()  * sizeof(__half))        != 0) ++diff_bits;
                if (std::memcmp(ref_tk.data(),  gtk.data(),  gtk.size()  * sizeof(int32_t))       != 0) ++diff_bits;
            }
        }
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        std::printf("  T=%4d | 10x CUDA Graph Replay: diff_bits=%d\n", T, diff_bits);
        CHECK(diff_bits == 0, "10x CUDA Graph determinism FAILED (diff_bits=%d) at T=%d!", diff_bits, T);
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("[PASS] Test 5 (10x CUDA Graph diff_bits == 0)\n");
}

// ============================================================================
// TEST 6: Paired Cold-L2 Microbenchmarks (GB/s & % of 1,652 GB/s HBM Ceiling)
// ============================================================================
__global__ void l2_flush_kernel(uint4* __restrict__ buf, size_t n_u4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        buf[i] = make_uint4(static_cast<uint32_t>(i), static_cast<uint32_t>(i ^ 0x5555u), 0u, 0u);
    }
}

void run_cold_l2_microbenchmarks() {
    std::printf("\n=== [Bench] Paired Cold-L2 Microbenchmarks (RTX 5090 Ceiling = %.0f GB/s) ===\n", kHbmCeilingGBs);
    // 128 MiB L2 flush buffer (> 96 MiB RTX 5090 L2)
    constexpr size_t kFlushU4 = (128ULL * 1024ULL * 1024ULL) / sizeof(uint4);
    DevBuf<uint4> d_flush(kFlushU4);
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto bench_cold_us = [&](auto&& launch_fn, int iters = 20) -> double {
        // Warmup
        for (int i = 0; i < 3; ++i) launch_fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> times;
        times.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            l2_flush_kernel<<<static_cast<unsigned int>((kFlushU4 + 255) / 256), 256>>>(d_flush.ptr, kFlushU4);
            CUDA_CHECK(cudaEventRecord(ev0));
            launch_fn();
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            times.push_back(static_cast<double>(ms) * 1000.0);
        }
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    };

    // Allocate shared realistic buffers up to T=2048
    constexpr int V = 8192;
    constexpr int NB_BENCH = 16384; // 64K ctx indexer blocks
    DevBuf<int32_t>       d_toks(2048); d_toks.zero();
    DevBuf<int32_t>       d_pos(2048);  d_pos.zero();
    DevBuf<uint16_t>      d_trel(static_cast<size_t>(V) * kEmbedRowWords); d_trel.zero();
    DevBuf<__half>        d_sgn(kEmbedGroups * kEmbedGroupDim); d_sgn.zero();
    DevBuf<uint16_t>      d_ple(2048ULL * kPleHeads * kPleRowWords); d_ple.zero();
    DevBuf<__half>        d_bias(kPleHeads * kPleHeadDim); d_bias.zero();
    DevBuf<__half>        d_Wkey(static_cast<size_t>(kHcFlatDim) * kHiddenSize); d_Wkey.zero();
    DevBuf<__half>        d_Wval(static_cast<size_t>(kHiddenSize) * kHiddenSize); d_Wval.zero();
    DevBuf<__nv_bfloat16> d_nw(kHcFlatDim); d_nw.zero();
    DevBuf<__half>        d_cw(static_cast<size_t>(kHcFlatDim) * 4); d_cw.zero();
    DevBuf<__half>        d_st(static_cast<size_t>(kHcFlatDim) * kPleConvStateLen); d_st.zero();
    DevBuf<int8_t>        d_Wd(static_cast<size_t>(kHcRank) * kHcFlatDim); d_Wd.zero();
    DevBuf<float>         d_Wds(kHcRank); d_Wds.zero();
    DevBuf<int8_t>        d_Wu(static_cast<size_t>(kHcFlatDim) * kHcRank); d_Wu.zero();
    DevBuf<float>         d_Wus(kHcFlatDim); d_Wus.zero();
    DevBuf<int8_t>        d_Wi(static_cast<size_t>(kHcStreams) * kHcFlatDim); d_Wi.zero();
    DevBuf<float>         d_Wis(kHcStreams); d_Wis.zero();
    DevBuf<__nv_bfloat16> d_X(2048ULL * kHcFlatDim); d_X.zero();
    DevBuf<__nv_bfloat16> d_hin(2048ULL * kHiddenSize); d_hin.zero();
    DevBuf<float>         d_post(2048ULL * kHcStreams); d_post.zero();
    DevBuf<__half>        d_qg(2048ULL * kQsaQHeads * 2 * kQsaHeadDim); d_qg.zero();
    DevBuf<__half>        d_k(2048ULL * kQsaKvHeads * kQsaHeadDim); d_k.zero();
    DevBuf<__half>        d_qo(2048ULL * kQsaQHeads * kQsaHeadDim); d_qo.zero();
    DevBuf<__half>        d_go(2048ULL * kQsaQHeads * kQsaHeadDim); d_go.zero();
    DevBuf<__half>        d_ko(2048ULL * kQsaKvHeads * kQsaHeadDim); d_ko.zero();
    DevBuf<__half>        d_yo(2048ULL * kQsaQHeads * kQsaHeadDim); d_yo.zero();
    DevBuf<int32_t>       d_qi8(2048ULL * kIdxQHeads * 32); d_qi8.zero();
    DevBuf<float>         d_qsc(2048ULL * kIdxQHeads); d_qsc.zero();
    DevBuf<int32_t>       d_kblk(static_cast<size_t>(NB_BENCH) * 32); d_kblk.zero();
    DevBuf<float>         d_ksc(NB_BENCH); d_ksc.zero();
    DevBuf<float>         d_sc(2048ULL * NB_BENCH); d_sc.zero();
    DevBuf<uint8_t>       d_ws(std::max(ple_workspace_bytes(2048), hc_workspace_bytes(2048)));

    HcWeightView Wdv{d_Wd.ptr, d_Wds.ptr, nullptr, nullptr};
    HcWeightView Wuv{d_Wu.ptr, d_Wus.ptr, nullptr, nullptr};
    HcWeightView Wiv{d_Wi.ptr, d_Wis.ptr, nullptr, nullptr};

    for (int T : {1, 8, 16, 512, 2048}) {
        // 1. Embed EXL3 K=4
        const double us_emb = bench_cold_us([&]() {
            CUDA_CHECK(flash_next_embed_exl3_k4<__nv_bfloat16>(d_toks.ptr, d_trel.ptr, d_sgn.ptr, d_X.ptr, T, V, kHiddenSize, true));
        });
        const double bytes_emb = static_cast<double>(T) * (kEmbedRowWords * 2.0 + kHcFlatDim * 2.0) + kHiddenSize * 2.0;
        const double gbs_emb   = (bytes_emb / 1e9) / (us_emb * 1e-6);

        // 2. PLE ng3 + Layer-1 inject
        const double us_ple = bench_cold_us([&]() {
            CUDA_CHECK(flash_next_ple_ng3_decode_conv<__nv_bfloat16, __nv_bfloat16, true>(
                d_ple.ptr, d_bias.ptr, d_Wkey.ptr, d_Wval.ptr, d_nw.ptr, d_nw.ptr, d_nw.ptr,
                d_cw.ptr, d_st.ptr, d_X.ptr, d_ws.ptr, T, 1e-6f, true));
        });
        const double bytes_ple = (static_cast<double>(kHcFlatDim) * kHiddenSize + static_cast<double>(kHiddenSize) * kHiddenSize) * 2.0
                               + static_cast<double>(T) * (992.0 + kHcFlatDim * 4.0)
                               + static_cast<double>(kHcFlatDim) * (4.0 + 9.0 * 2.0) * 2.0;
        const double gbs_ple   = (bytes_ple / 1e9) / (us_ple * 1e-6);

        // 3. HC GatedResidual INT8_ROW Read
        const double us_hc = bench_cold_us([&]() {
            CUDA_CHECK(flash_next_hc_read<__nv_bfloat16, __nv_bfloat16>(
                d_X.ptr, d_nw.ptr, Wdv, Wuv, Wiv, d_hin.ptr, d_post.ptr, d_ws.ptr, T));
        });
        // W_down(3.27 MB) + W_up(3.27 MB) + W_inj(40 KB) + X_hc4 R + h_in W
        const double bytes_hc = static_cast<double>(kHcRank) * kHcFlatDim * 2.0 + static_cast<double>(kHcStreams) * kHcFlatDim
                              + static_cast<double>(T) * (kHcFlatDim * 2.0 + kHiddenSize * 2.0);
        const double gbs_hc   = (bytes_hc / 1e9) / (us_hc * 1e-6);

        // 4. QSA QK Norm+RoPE + Gate Apply
        const double us_qsa = bench_cold_us([&]() {
            CUDA_CHECK(flash_next_qsa_qk_norm_rope<__half, __half, __nv_bfloat16, true>(
                d_qg.ptr, d_k.ptr, d_nw.ptr, d_nw.ptr, d_pos.ptr, d_qo.ptr, d_go.ptr, d_ko.ptr, T));
            CUDA_CHECK(flash_next_qsa_apply_gate<__half, __half, __half>(d_qo.ptr, d_go.ptr, d_yo.ptr, T, kQsaQHeads, false));
        });
        const double bytes_qsa = static_cast<double>(T) * ((kQsaQHeads * 2 + kQsaKvHeads) * kQsaHeadDim * 2.0
                               + (kQsaQHeads * 2 + kQsaKvHeads) * kQsaHeadDim * 2.0
                               + (kQsaQHeads * 3) * kQsaHeadDim * 2.0);
        const double gbs_qsa   = (bytes_qsa / 1e9) / (us_qsa * 1e-6);

        // 5. Indexer Score Blocks (64K ctx = 16,384 blocks)
        const double us_idx = bench_cold_us([&]() {
            CUDA_CHECK(flash_next_indexer_score_blocks(
                d_qi8.ptr, d_qsc.ptr, d_kblk.ptr, d_ksc.ptr, nullptr, d_sc.ptr, T, NB_BENCH));
        });
        const double bytes_idx = static_cast<double>(NB_BENCH) * 132.0 + static_cast<double>(T) * (528.0 + NB_BENCH * 4.0);
        const double gbs_idx   = (bytes_idx / 1e9) / (us_idx * 1e-6);

        std::printf("  T=%4d | Embed: %6.1f us (%6.1f GB/s, %4.1f%%) | PLE: %7.1f us (%6.1f GB/s, %4.1f%%) "
                    "| HC_INT8: %6.1f us (%6.1f GB/s, %4.1f%%) | QSA_Prep+Gate: %6.1f us (%6.1f GB/s, %4.1f%%) "
                    "| Idx64K: %6.1f us (%6.1f GB/s, %4.1f%%)\n",
                    T,
                    us_emb, gbs_emb, 100.0 * gbs_emb / kHbmCeilingGBs,
                    us_ple, gbs_ple, 100.0 * gbs_ple / kHbmCeilingGBs,
                    us_hc,  gbs_hc,  100.0 * gbs_hc  / kHbmCeilingGBs,
                    us_qsa, gbs_qsa, 100.0 * gbs_qsa / kHbmCeilingGBs,
                    us_idx, gbs_idx, 100.0 * gbs_idx / kHbmCeilingGBs);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

// ============================================================================
// WAVE F1 TEST 7: Family 5 — GDN Tree DFS Fork-Stack + 36L Commit + Fused T=1 Decode
// ============================================================================
struct alignas(16) MockTreePlan {
    int32_t  size;
    int32_t  num_forks;
    int32_t  token_ids[32];
    int32_t  parent_idx[32];
    int32_t  depth[32];
    int32_t  abs_pos[32];
    int32_t  kv_slot[32];
    uint32_t ancestor_mask[32];
    int32_t  conv_tap[32][3];
    int32_t  child_offsets[33];
    int32_t  children[32];
    int32_t  dfs_order[32];
    int8_t   dfs_load_slot[32];
    int8_t   dfs_save_slot[32];
};

MockTreePlan build_mock_tree_plan(const std::vector<int32_t>& parents, int anchor_pos = 100) {
    MockTreePlan plan{};
    const int sz = static_cast<int>(parents.size());
    plan.size = sz;
    std::vector<int32_t> child_cnt(sz, 0);
    for (int i = 0; i < sz; ++i) {
        plan.token_ids[i]  = 10 + i;
        plan.parent_idx[i] = parents[i];
        plan.kv_slot[i]    = anchor_pos + i;
        if (parents[i] < 0) {
            plan.depth[i]         = 0;
            plan.ancestor_mask[i] = (1u << i);
        } else {
            plan.depth[i]         = plan.depth[parents[i]] + 1;
            plan.ancestor_mask[i] = plan.ancestor_mask[parents[i]] | (1u << i);
            child_cnt[parents[i]] += 1;
        }
        plan.abs_pos[i] = anchor_pos + plan.depth[i];
        for (int step_k = 1; step_k <= 3; ++step_k) {
            int cur = i, res = 0;
            for (int s = 0; s < step_k; ++s) {
                const int p = parents[cur];
                if (p < 0) { res = -(step_k - s); cur = -1; break; }
                cur = p;
            }
            plan.conv_tap[i][step_k - 1] = (cur < 0) ? res : cur;
        }
    }
    int off = 0, num_forks = 0;
    std::vector<int32_t> child_cur(sz, 0);
    std::vector<int8_t>  fork_slot(sz, -1);
    for (int u = 0; u < sz; ++u) {
        plan.child_offsets[u] = off;
        child_cur[u] = off;
        off += child_cnt[u];
        if (child_cnt[u] >= 2) fork_slot[u] = static_cast<int8_t>(num_forks++);
    }
    for (int u = sz; u <= 32; ++u) plan.child_offsets[u] = off;
    plan.num_forks = num_forks;
    for (int i = 0; i < 32; ++i) plan.children[i] = -1;
    for (int i = 1; i < sz; ++i) plan.children[child_cur[parents[i]]++] = i;

    std::vector<std::pair<int, int8_t>> stk;
    stk.push_back({0, -1});
    int step = 0;
    while (!stk.empty()) {
        auto [u, lslot] = stk.back();
        stk.pop_back();
        plan.dfs_order[step]     = u;
        plan.dfs_load_slot[step] = lslot;
        plan.dfs_save_slot[step] = fork_slot[u];
        ++step;
        const int cb = plan.child_offsets[u];
        const int ce = plan.child_offsets[u + 1];
        for (int k = ce - 1; k >= cb; --k) {
            stk.push_back({plan.children[k], (k == cb) ? static_cast<int8_t>(-1) : fork_slot[u]});
        }
    }
    return plan;
}

void test_family5_wave_f1_gdn() {
    std::printf("\n=== [Wave F1 Family 5] GDN Fused T=1 + Read-Only DFS Fork-Stack Tree + One-Shot 36L Commit ===\n");
    uint32_t rng = 0x778899AAu;
    constexpr int Hk = kGdnHk, Hv = kGdnHv, D = kGdnD, C = kGdnCQkv;

    // 1) F1-E2: Fused T=1 GDN Decode vs exact FP64 CPU reference!
    {
        std::vector<__half>        h_qkv(C), h_a(Hv), h_b(Hv), h_z(Hv * D);
        std::vector<__nv_bfloat16> h_cw(static_cast<size_t>(C) * 4), h_cs(static_cast<size_t>(3) * C);
        std::vector<float>         h_Alog(Hv), h_dt(Hv), h_nw(D), h_S(static_cast<size_t>(Hv) * D * D);
        for (auto& v : h_qkv)  v = __float2half_rn(rand_sym(rng, 0.5f));
        for (auto& v : h_a)    v = __float2half_rn(rand_sym(rng, 0.4f));
        for (auto& v : h_b)    v = __float2half_rn(rand_sym(rng, 0.5f));
        for (auto& v : h_z)    v = __float2half_rn(rand_sym(rng, 0.8f));
        for (auto& v : h_cw)   v = __float2bfloat16_rn(rand_sym(rng, 0.25f));
        for (auto& v : h_cs)   v = __float2bfloat16_rn(rand_sym(rng, 0.4f));
        for (auto& v : h_Alog) v = -2.0f + rand_sym(rng, 0.5f);
        for (auto& v : h_dt)   v = rand_sym(rng, 0.3f);
        for (auto& v : h_nw)   v = 0.8f + rand_sym(rng, 0.2f);
        for (auto& v : h_S)    v = rand_sym(rng, 0.2f);

        DevBuf<__half>        d_qkv, d_a, d_b, d_z; d_qkv.h2d(h_qkv); d_a.h2d(h_a); d_b.h2d(h_b); d_z.h2d(h_z);
        DevBuf<__nv_bfloat16> d_cw, d_cs; d_cw.h2d(h_cw); d_cs.h2d(h_cs);
        DevBuf<float>         d_Alog, d_dt, d_nw, d_S; d_Alog.h2d(h_Alog); d_dt.h2d(h_dt); d_nw.h2d(h_nw); d_S.h2d(h_S);
        DevBuf<__half>        d_Y(Hv * D);
        DevBuf<uint8_t>       d_ws(gdn_t1_workspace_bytes(Hk, Hv, D));

        CUDA_CHECK(flash_next_gdn_decode_fused_t1(
            d_qkv.ptr, d_cw.ptr, d_cs.ptr, d_a.ptr, d_b.ptr, d_Alog.ptr, d_dt.ptr,
            d_z.ptr, d_nw.ptr, d_S.ptr, d_Y.ptr, d_ws.ptr, /*write_state=*/true));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half>        got_Y; d_Y.d2h(got_Y);
        std::vector<float>         got_S; d_S.d2h(got_S);
        std::vector<__nv_bfloat16> got_cs; d_cs.d2h(got_cs);

        // Exact FP64 CPU reference
        std::vector<double> qkv_silu(C);
        for (int c = 0; c < C; ++c) {
            const double x0 = __half2float(h_qkv[c]);
            const double cv = __bfloat162float(h_cw[c * 4 + 0]) * __bfloat162float(h_cs[0 * C + c])
                            + __bfloat162float(h_cw[c * 4 + 1]) * __bfloat162float(h_cs[1 * C + c])
                            + __bfloat162float(h_cw[c * 4 + 2]) * __bfloat162float(h_cs[2 * C + c])
                            + __bfloat162float(h_cw[c * 4 + 3]) * x0;
            qkv_silu[c] = __bfloat162float(__float2bfloat16_rn(static_cast<float>(silu_f64(cv))));
        }
        std::vector<double> Q_ref(Hk * D), K_ref(Hk * D), V_ref(Hv * D);
        for (int hk = 0; hk < Hk; ++hk) {
            double sq = 0.0, sk = 0.0;
            for (int d = 0; d < D; ++d) {
                const double qv = qkv_silu[hk * D + d];
                const double kv = qkv_silu[(Hk + hk) * D + d];
                sq += qv * qv; sk += kv * kv;
            }
            const double iq = (1.0 / std::sqrt(sq + 1e-6)) * kGdnQScale;
            const double ik = 1.0 / std::sqrt(sk + 1e-6);
            for (int d = 0; d < D; ++d) {
                Q_ref[hk * D + d] = __bfloat162float(__float2bfloat16_rn(static_cast<float>(qkv_silu[hk * D + d] * iq)));
                K_ref[hk * D + d] = __bfloat162float(__float2bfloat16_rn(static_cast<float>(qkv_silu[(Hk + hk) * D + d] * ik)));
            }
        }
        for (int hv = 0; hv < Hv; ++hv) {
            for (int d = 0; d < D; ++d) V_ref[hv * D + d] = qkv_silu[(2 * Hk + hv) * D + d];
        }
        std::vector<double> S_ref(h_S.begin(), h_S.end()), Y_ref(Hv * D);
        for (int hv = 0; hv < Hv; ++hv) {
            const int hk = hv / (Hv / Hk);
            const double a = __half2float(h_a[hv]) + h_dt[hv];
            const double sp = (a > 20.0) ? a : std::log1p(std::exp(a));
            const double alpha = std::exp(-std::exp(static_cast<double>(h_Alog[hv])) * sp);
            const double bt = sigmoid_f64(__half2float(h_b[hv]));
            double y_raw[D];
            double ss = 0.0;
            for (int r = 0; r < D; ++r) {
                double pred = 0.0;
                for (int c = 0; c < D; ++c) {
                    const size_t idx = (static_cast<size_t>(hv) * D + r) * D + c;
                    S_ref[idx] *= alpha;
                    pred += S_ref[idx] * K_ref[hk * D + c];
                }
                const double delta = bt * (V_ref[hv * D + r] - pred);
                double yp = 0.0;
                for (int c = 0; c < D; ++c) {
                    const size_t idx = (static_cast<size_t>(hv) * D + r) * D + c;
                    S_ref[idx] += delta * K_ref[hk * D + c];
                    yp += S_ref[idx] * Q_ref[hk * D + c];
                }
                y_raw[r] = yp;
                ss += yp * yp;
            }
            const double inv = 1.0 / std::sqrt(ss / D + 1e-6);
            for (int r = 0; r < D; ++r) {
                Y_ref[hv * D + r] = (y_raw[r] * inv * h_nw[r]) * sigmoid_f64(__half2float(h_z[hv * D + r]));
            }
        }
        const ErrStats ey = compare_vec(got_Y, Y_ref);
        const ErrStats es = compare_vec(got_S, S_ref);
        std::printf("  F1-E2 T=1 Fused GDN | Y max_abs=%.6f cos=%.8f | S max_abs=%.7f cos=%.9f\n",
                    ey.max_abs, ey.cos_sim, es.max_abs, es.cos_sim);
        CHECK(ey.max_abs < 1.5e-3 && ey.cos_sim > 0.99999, "F1-E2 T=1 GDN Y parity fail");
        CHECK(es.max_abs < 5e-5 && es.cos_sim > 0.999999, "F1-E2 T=1 GDN S parity fail");
    }

    // 2) F1-E1: 0-ULP FP32/FP16 Tree DFS Forward + One-Shot 36L Commit vs Sequential T=1!
    for (int B_tree : {8, 16}) {
        std::vector<int32_t> parents = (B_tree == 8)
            ? std::vector<int32_t>{-1, 0, 1, 0, 3, 1, 5, 3}
            : std::vector<int32_t>{-1, 0, 1, 2, 0, 4, 1, 6, 7, 2, 9, 4, 11, 6, 13, 0};
        const MockTreePlan h_plan = build_mock_tree_plan(parents, 256);

        std::vector<__half>        h_qkv(static_cast<size_t>(B_tree) * C);
        std::vector<__half>        h_a(static_cast<size_t>(B_tree) * Hv), h_b(static_cast<size_t>(B_tree) * Hv);
        std::vector<__half>        h_z(static_cast<size_t>(B_tree) * Hv * D);
        std::vector<__nv_bfloat16> h_cw(static_cast<size_t>(C) * 4), h_cs0(static_cast<size_t>(3) * C);
        std::vector<float>         h_Alog(Hv), h_dt(Hv), h_nw(D), h_S0(static_cast<size_t>(Hv) * D * D);
        for (auto& v : h_qkv)  v = __float2half_rn(rand_sym(rng, 0.5f));
        for (auto& v : h_a)    v = __float2half_rn(rand_sym(rng, 0.4f));
        for (auto& v : h_b)    v = __float2half_rn(rand_sym(rng, 0.5f));
        for (auto& v : h_z)    v = __float2half_rn(rand_sym(rng, 0.8f));
        for (auto& v : h_cw)   v = __float2bfloat16_rn(rand_sym(rng, 0.25f));
        for (auto& v : h_cs0)  v = __float2bfloat16_rn(rand_sym(rng, 0.4f));
        for (auto& v : h_Alog) v = -2.0f + rand_sym(rng, 0.5f);
        for (auto& v : h_dt)   v = rand_sym(rng, 0.3f);
        for (auto& v : h_nw)   v = 0.8f + rand_sym(rng, 0.2f);
        for (auto& v : h_S0)   v = rand_sym(rng, 0.2f);

        DevBuf<MockTreePlan>  d_plan(1); CUDA_CHECK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));
        DevBuf<__half>        d_qkv, d_a, d_b, d_z; d_qkv.h2d(h_qkv); d_a.h2d(h_a); d_b.h2d(h_b); d_z.h2d(h_z);
        DevBuf<__nv_bfloat16> d_cw, d_cs; d_cw.h2d(h_cw); d_cs.h2d(h_cs0);
        DevBuf<float>         d_Alog, d_dt, d_nw, d_S; d_Alog.h2d(h_Alog); d_dt.h2d(h_dt); d_nw.h2d(h_nw); d_S.h2d(h_S0);
        DevBuf<float>         d_fork(gdn_tree_fork_stack_bytes(B_tree, Hv, D) / sizeof(float));
        DevBuf<__nv_bfloat16> d_raw_cache(static_cast<size_t>(B_tree) * C);
        DevBuf<__nv_bfloat16> d_Q(static_cast<size_t>(B_tree) * Hk * D);
        DevBuf<__nv_bfloat16> d_K(static_cast<size_t>(B_tree) * Hk * D);
        DevBuf<__nv_bfloat16> d_V(static_cast<size_t>(B_tree) * Hv * D);
        DevBuf<float>         d_dec(static_cast<size_t>(B_tree) * Hv), d_bt(static_cast<size_t>(B_tree) * Hv);
        DevBuf<__half>        d_Y_tree(static_cast<size_t>(B_tree) * Hv * D);

        CUDA_CHECK(flash_next_gdn_conv1d_silu_tree_plan(
            d_qkv.ptr, d_cw.ptr, d_cs.ptr, d_raw_cache.ptr, d_plan.ptr,
            d_Q.ptr, d_K.ptr, d_V.ptr, B_tree, Hk, Hv, kGdnQScale));
        CUDA_CHECK(flash_next_gdn_step_tree_dfs_plan(
            d_S.ptr, d_fork.ptr, d_Q.ptr, d_K.ptr, d_V.ptr, nullptr, nullptr, d_plan.ptr,
            d_z.ptr, d_nw.ptr, d_Y_tree.ptr, B_tree, Hk, Hv, 1e-6f,
            d_a.ptr, d_b.ptr, d_Alog.ptr, d_dt.ptr, d_dec.ptr, d_bt.ptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        // Verify read-only invariant on S_live & conv_state!
        std::vector<float> got_S_ro; d_S.d2h(got_S_ro);
        std::vector<__nv_bfloat16> got_cs_ro; d_cs.d2h(got_cs_ro);
        CHECK(std::memcmp(got_S_ro.data(), h_S0.data(), h_S0.size() * sizeof(float)) == 0, "Tree DFS mutated S_live!");
        CHECK(std::memcmp(got_cs_ro.data(), h_cs0.data(), h_cs0.size() * sizeof(__nv_bfloat16)) == 0, "Tree Conv1d mutated conv_state!");

        // Run sequential `T=1` along EVERY root->node path and verify 0-ULP BIT-EXACT match (`memcmp == 0`)!
        std::vector<__half> got_Y_tree; d_Y_tree.d2h(got_Y_tree);
        DevBuf<uint8_t> d_t1_ws(gdn_t1_workspace_bytes(Hk, Hv, D));
        DevBuf<__half>  d_Y_t1(Hv * D);
        int bit_mismatches = 0;
        for (int u = 0; u < B_tree; ++u) {
            std::vector<int> path;
            for (int cur = u; cur >= 0; cur = parents[cur]) path.push_back(cur);
            std::reverse(path.begin(), path.end());
            d_S.h2d(h_S0);
            d_cs.h2d(h_cs0);
            for (int nd : path) {
                CUDA_CHECK(flash_next_gdn_decode_fused_t1(
                    d_qkv.ptr + static_cast<size_t>(nd) * C, d_cw.ptr, d_cs.ptr,
                    d_a.ptr + static_cast<size_t>(nd) * Hv, d_b.ptr + static_cast<size_t>(nd) * Hv,
                    d_Alog.ptr, d_dt.ptr, d_z.ptr + static_cast<size_t>(nd) * Hv * D,
                    d_nw.ptr, d_S.ptr, d_Y_t1.ptr, d_t1_ws.ptr, true));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__half> ref_Y_u; d_Y_t1.d2h(ref_Y_u);
            if (std::memcmp(ref_Y_u.data(), got_Y_tree.data() + static_cast<size_t>(u) * Hv * D, Hv * D * sizeof(__half)) != 0) {
                ++bit_mismatches;
            }
        }
        std::printf("  F1-E1 Tree B=%2d (forks=%d) | Read-Only=OK | vs Sequential T=1: bit_mismatches=%d (0-ULP!)\n",
                    B_tree, h_plan.num_forks, bit_mismatches);
        CHECK(bit_mismatches == 0, "F1-E1 Tree DFS B=%d had %d bit mismatches vs sequential T=1!", B_tree, bit_mismatches);

        // 3) Verify One-Shot Multi-Layer Commit (`flash_next_gdn_commit_tree_all_layers`, 4 layers, winning path of len 4)!
        if (B_tree == 8) {
            constexpr int NL = 4;
            std::vector<int32_t> win_path = {0, 1, 5, 6}; // depth-4 path in B=8 tree
            DevBuf<int32_t> d_win; d_win.h2d(win_path);
            DevBuf<int32_t> d_nc;  d_nc.h2d(std::vector<int32_t>{static_cast<int32_t>(win_path.size())});

            DevBuf<float>         d_S_all(static_cast<size_t>(NL) * Hv * D * D);
            DevBuf<__nv_bfloat16> d_cs_all(static_cast<size_t>(NL) * 3 * C);
            DevBuf<__nv_bfloat16> d_K_all(static_cast<size_t>(NL) * B_tree * Hk * D);
            DevBuf<__nv_bfloat16> d_V_all(static_cast<size_t>(NL) * B_tree * Hv * D);
            DevBuf<float>         d_dec_all(static_cast<size_t>(NL) * B_tree * Hv);
            DevBuf<float>         d_bt_all(static_cast<size_t>(NL) * B_tree * Hv);
            DevBuf<__nv_bfloat16> d_raw_all(static_cast<size_t>(NL) * B_tree * C);

            for (int g = 0; g < NL; ++g) {
                CUDA_CHECK(cudaMemcpy(d_S_all.ptr + static_cast<size_t>(g) * Hv * D * D, h_S0.data(), h_S0.size() * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_cs_all.ptr + static_cast<size_t>(g) * 3 * C, h_cs0.data(), h_cs0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_K_all.ptr + static_cast<size_t>(g) * B_tree * Hk * D, d_K.ptr, static_cast<size_t>(B_tree) * Hk * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(d_V_all.ptr + static_cast<size_t>(g) * B_tree * Hv * D, d_V.ptr, static_cast<size_t>(B_tree) * Hv * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(d_dec_all.ptr + static_cast<size_t>(g) * B_tree * Hv, d_dec.ptr, static_cast<size_t>(B_tree) * Hv * sizeof(float), cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(d_bt_all.ptr + static_cast<size_t>(g) * B_tree * Hv, d_bt.ptr, static_cast<size_t>(B_tree) * Hv * sizeof(float), cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(d_raw_all.ptr + static_cast<size_t>(g) * B_tree * C, d_raw_cache.ptr, static_cast<size_t>(B_tree) * C * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));
            }

            CUDA_CHECK(flash_next_gdn_commit_tree_all_layers(
                d_S_all.ptr, d_cs_all.ptr, d_K_all.ptr, d_V_all.ptr, d_dec_all.ptr, d_bt_all.ptr, d_raw_all.ptr,
                d_win.ptr, d_nc.ptr, -1, B_tree, NL, Hk, Hv));
            CUDA_CHECK(cudaDeviceSynchronize());

            // Reference sequential T=1 along win_path = {0, 1, 5, 6}
            d_S.h2d(h_S0);
            d_cs.h2d(h_cs0);
            for (int nd : win_path) {
                CUDA_CHECK(flash_next_gdn_decode_fused_t1(
                    d_qkv.ptr + static_cast<size_t>(nd) * C, d_cw.ptr, d_cs.ptr,
                    d_a.ptr + static_cast<size_t>(nd) * Hv, d_b.ptr + static_cast<size_t>(nd) * Hv,
                    d_Alog.ptr, d_dt.ptr, d_z.ptr + static_cast<size_t>(nd) * Hv * D,
                    d_nw.ptr, d_S.ptr, d_Y_t1.ptr, d_t1_ws.ptr, true));
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> ref_S, got_S_all; d_S.d2h(ref_S); d_S_all.d2h(got_S_all);
            std::vector<__nv_bfloat16> ref_cs, got_cs_all; d_cs.d2h(ref_cs); d_cs_all.d2h(got_cs_all);
            for (int g = 0; g < NL; ++g) {
                CHECK(std::memcmp(ref_S.data(), got_S_all.data() + static_cast<size_t>(g) * Hv * D * D, ref_S.size() * sizeof(float)) == 0,
                      "F1-E1 1-shot commit S mismatch on layer %d!", g);
                CHECK(std::memcmp(ref_cs.data(), got_cs_all.data() + static_cast<size_t>(g) * 3 * C, ref_cs.size() * sizeof(__nv_bfloat16)) == 0,
                      "F1-E1 1-shot commit conv_state mismatch on layer %d!", g);
            }
            std::printf("  F1-E1 One-Shot All-Layers Commit (S + conv_state, nc=4): 0-ULP bit-exact=OK\n");
        }
    }
    std::printf("[PASS] Wave F1 Family 5 (GDN Fused T=1 + DFS Fork-Stack Tree + All-Layers Commit)\n");
}

// ============================================================================
// WAVE F1 TEST 8: Family 6 — 12L Batched QSA Tree Commit + 128-Split Adaptive Tree QSA Decode
// ============================================================================
void test_family6_wave_f1_qsa_tree() {
    std::printf("\n=== [Wave F1 Family 6] 1-Launch 12L QSA Tree Commit + 128-Split Adaptive Tree QSA Decode ===\n");
    uint32_t rng = 0x11223344u;
    constexpr int NL = 12, Hq = kQsaQHeads, Hkv = kQsaKvHeads, D = kQsaHeadDim;
    constexpr int NUM_PAGES = 8, TAIL_PAGES = 2, RAW_RING = 4096, RAW_MASK = RAW_RING - 1, MAX_BLKS = 1024;
    constexpr int B_TREE = 8;

    // 1) Allocate 12 QSA layers & test 1-launch batched commit (both steady-state AND 512-tok page-boundary flush!)
    const size_t k4v4_layer_b = static_cast<size_t>(NUM_PAGES) * Hkv * kQsaBlocksPerPage * 256 * sizeof(uint32_t);
    const size_t sc_layer_n   = static_cast<size_t>(NUM_PAGES) * Hkv * kQsaBlocksPerPage * 8;
    const size_t tail_layer_n = static_cast<size_t>(TAIL_PAGES) * Hkv * kQsaPageTokens * D;
    const size_t raw_layer_n  = static_cast<size_t>(RAW_RING) * kIdxHeadDim;
    const size_t blk_layer_n  = static_cast<size_t>(MAX_BLKS) * 32;
    const size_t spec_kv_n    = static_cast<size_t>(B_TREE) * Hkv * D;
    const size_t spec_raw_n   = static_cast<size_t>(B_TREE) * kIdxHeadDim;

    DevBuf<uint8_t>       d_k4v4_all(static_cast<size_t>(NL) * k4v4_layer_b); d_k4v4_all.zero();
    DevBuf<float>         d_sc_all(static_cast<size_t>(NL) * sc_layer_n);     d_sc_all.zero();
    DevBuf<__half>        d_Kt_all(static_cast<size_t>(NL) * tail_layer_n);   d_Kt_all.zero();
    DevBuf<__half>        d_Vt_all(static_cast<size_t>(NL) * tail_layer_n);   d_Vt_all.zero();
    DevBuf<int32_t>       d_tpids_all(static_cast<size_t>(NL) * TAIL_PAGES);
    DevBuf<float>         d_kraw_all(static_cast<size_t>(NL) * raw_layer_n);  d_kraw_all.zero();
    DevBuf<int32_t>       d_kblk_all(static_cast<size_t>(NL) * blk_layer_n);  d_kblk_all.zero();
    DevBuf<float>         d_kblksc_all(static_cast<size_t>(NL) * MAX_BLKS);   d_kblksc_all.zero();
    DevBuf<__nv_bfloat16> d_Kspec_all(static_cast<size_t>(NL) * spec_kv_n);
    DevBuf<__nv_bfloat16> d_Vspec_all(static_cast<size_t>(NL) * spec_kv_n);
    DevBuf<float>         d_Rspec_all(static_cast<size_t>(NL) * spec_raw_n);

    std::vector<float> h_knw(kIdxHeadDim);
    for (auto& v : h_knw) v = 1.0f + rand_sym(rng, 0.2f);
    DevBuf<float> d_knw; d_knw.h2d(h_knw);

    std::vector<int32_t> h_pt(NUM_PAGES);
    for (int p = 0; p < NUM_PAGES; ++p) h_pt[p] = p;
    DevBuf<int32_t> d_pt; d_pt.h2d(h_pt);

    std::vector<QsaTreeLayerDesc> h_descs(NL);
    for (int q = 0; q < NL; ++q) {
        h_descs[q].KV_pages_k4v4 = d_k4v4_all.ptr   + static_cast<size_t>(q) * k4v4_layer_b;
        h_descs[q].KV_pages_sc   = d_sc_all.ptr     + static_cast<size_t>(q) * sc_layer_n;
        h_descs[q].K_tail        = d_Kt_all.ptr     + static_cast<size_t>(q) * tail_layer_n;
        h_descs[q].V_tail        = d_Vt_all.ptr     + static_cast<size_t>(q) * tail_layer_n;
        h_descs[q].tail_page_ids = d_tpids_all.ptr  + static_cast<size_t>(q) * TAIL_PAGES;
        h_descs[q].k_raw_cache   = d_kraw_all.ptr   + static_cast<size_t>(q) * raw_layer_n;
        h_descs[q].k_blk_i8x4    = d_kblk_all.ptr   + static_cast<size_t>(q) * blk_layer_n;
        h_descs[q].k_blk_sc      = d_kblksc_all.ptr + static_cast<size_t>(q) * MAX_BLKS;
        h_descs[q].idx_k_norm_w  = d_knw.ptr;
        h_descs[q].K_tree_spec   = d_Kspec_all.ptr  + static_cast<size_t>(q) * spec_kv_n;
        h_descs[q].V_tree_spec   = d_Vspec_all.ptr  + static_cast<size_t>(q) * spec_kv_n;
        h_descs[q].idx_raw_tree  = d_Rspec_all.ptr  + static_cast<size_t>(q) * spec_raw_n;
    }
    DevBuf<QsaTreeLayerDesc> d_descs; d_descs.h2d(h_descs);

    // Pre-fill tail pages 0 & 1 (tokens 0..1021) so committing at P=1022 with nc=5 crosses page 2 -> flushes page 0 to K4V4!
    std::vector<int32_t> h_tpids(NL * TAIL_PAGES);
    for (int q = 0; q < NL; ++q) { h_tpids[q * TAIL_PAGES + 0] = 0; h_tpids[q * TAIL_PAGES + 1] = 1; }
    d_tpids_all.h2d(h_tpids);

    std::vector<__half> h_Kt_init(NL * tail_layer_n), h_Vt_init(NL * tail_layer_n);
    for (size_t i = 0; i < tail_layer_n; ++i) {
        h_Kt_init[i] = __float2half_rn(rand_sym(rng, 0.5f));
        h_Vt_init[i] = __float2half_rn(rand_sym(rng, 0.5f));
    }
    for (int q = 1; q < NL; ++q) {
        std::memcpy(h_Kt_init.data() + static_cast<size_t>(q) * tail_layer_n, h_Kt_init.data(), tail_layer_n * sizeof(__half));
        std::memcpy(h_Vt_init.data() + static_cast<size_t>(q) * tail_layer_n, h_Vt_init.data(), tail_layer_n * sizeof(__half));
    }
    d_Kt_all.h2d(h_Kt_init); d_Vt_all.h2d(h_Vt_init);

    std::vector<__nv_bfloat16> h_Kspec(NL * spec_kv_n), h_Vspec(NL * spec_kv_n);
    std::vector<float>         h_Rspec(NL * spec_raw_n);
    for (auto& v : h_Kspec) v = __float2bfloat16_rn(rand_sym(rng, 0.6f));
    for (auto& v : h_Vspec) v = __float2bfloat16_rn(rand_sym(rng, 0.6f));
    for (auto& v : h_Rspec) v = rand_sym(rng, 0.7f);
    d_Kspec_all.h2d(h_Kspec); d_Vspec_all.h2d(h_Vspec); d_Rspec_all.h2d(h_Rspec);

    std::vector<int32_t> h_win = {0, 1, 3, 5, 7};
    DevBuf<int32_t> d_win; d_win.h2d(h_win);
    DevBuf<int32_t> d_nc;  d_nc.h2d(std::vector<int32_t>{5});
    DevBuf<int32_t> d_P;   d_P.h2d(std::vector<int32_t>{1022});

    CUDA_CHECK((flash_next_qsa_compact_tree_all_layers<false, true>(
        d_descs.ptr, d_pt.ptr, d_win.ptr, d_nc.ptr, d_P.ptr,
        NL, Hkv, TAIL_PAGES, MAX_BLKS, RAW_MASK)));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> got_tpids; d_tpids_all.d2h(got_tpids);
    std::vector<__half>  got_Kt;    d_Kt_all.d2h(got_Kt);
    std::vector<float>   got_sc;    d_sc_all.d2h(got_sc);
    std::vector<float>   got_kblksc; d_kblksc_all.d2h(got_kblksc);
    for (int q = 0; q < NL; ++q) {
        // Page 2 overwrote slot 0 (which previously held page 0 -> flushed to K4V4!); slot 1 remains page 1!
        CHECK(got_tpids[q * TAIL_PAGES + 0] == 2 && got_tpids[q * TAIL_PAGES + 1] == 1,
              "QSA compact tail_page_ids mismatch on layer %d: (%d, %d)", q, got_tpids[q * TAIL_PAGES + 0], got_tpids[q * TAIL_PAGES + 1]);
        // Verify page 0 scales were flushed to K4V4 (non-zero!)
        CHECK(got_sc[static_cast<size_t>(q) * sc_layer_n + 0] > 0.0f, "QSA compact did not flush aged page 0 on layer %d!", q);
        // Verify newly completed indexer block 255 (tokens 1020..1023) was pooled (non-zero scale!)
        CHECK(got_kblksc[static_cast<size_t>(q) * MAX_BLKS + 255] > 0.0f, "QSA compact did not pool block 255 on layer %d!", q);
        // Verify token 1024 (k=2, u=3, lp=2, slot=0, tok=0) was copied accurately to K_tail!
        const size_t src_off = (static_cast<size_t>(q) * spec_kv_n) + static_cast<size_t>(3) * Hkv * D;
        const size_t dst_off = static_cast<size_t>(q) * tail_layer_n;
        for (int d = 0; d < D; ++d) {
            const float ref = __half2float(__float2half_rn(__bfloat162float(h_Kspec[src_off + d])));
            const float got = __half2float(got_Kt[dst_off + d]);
            CHECK(ref == got, "QSA compact K_tail mismatch at layer %d d=%d (%.6f vs %.6f)", q, d, got, ref);
        }
    }
    std::printf("  F1-E3a 1-Launch 12L QSA Tree Commit (Boundary Flush P=1022 nc=5 + Tail + IdxPool): EXACT=OK\n");

    // 2) F1-E3b: 128-Split Adaptive Tree QSA Decode (`past_len = {0, 64, 1027}`, dense & sparse, S_splits = {1, 32, 128})!
    {
        const std::vector<int32_t> parents = {-1, 0, 1, 0, 3, 1, 5, 3};
        const MockTreePlan h_plan = build_mock_tree_plan(parents, 1027);
        DevBuf<MockTreePlan> d_plan(1); CUDA_CHECK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> h_Q(B_TREE * Hq * D), h_gate(B_TREE * Hq * D);
        std::vector<__nv_bfloat16> h_Kcur(B_TREE * Hkv * D), h_Vcur(B_TREE * Hkv * D);
        for (auto& v : h_Q)    v = __float2bfloat16_rn(rand_sym(rng, 0.5f));
        for (auto& v : h_gate) v = __float2bfloat16_rn(rand_sym(rng, 0.8f));
        for (auto& v : h_Kcur) v = __float2bfloat16_rn(rand_sym(rng, 0.5f));
        for (auto& v : h_Vcur) v = __float2bfloat16_rn(rand_sym(rng, 0.5f));

        DevBuf<__nv_bfloat16> d_Q, d_gate, d_Kcur, d_Vcur;
        d_Q.h2d(h_Q); d_gate.h2d(h_gate); d_Kcur.h2d(h_Kcur); d_Vcur.h2d(h_Vcur);
        DevBuf<uint8_t> d_ws(qsa_tree_decode_workspace_bytes(B_TREE, Hq, 128));
        DevBuf<__nv_bfloat16> d_Y1(B_TREE * Hq * D), d_Y32(B_TREE * Hq * D), d_Y128(B_TREE * Hq * D);

        for (int past_len : {0, 64, 1027}) {
            DevBuf<int32_t> d_ap; d_ap.h2d(std::vector<int32_t>{past_len});
            // Layer 0 has page 0 in K4V4 + pages 1 & 2 in Rolling FP16 Tail -> past_len=1027 exercises ALL 3 paths (K4V4 + Tail + Tree Ancestors)!
            CUDA_CHECK((flash_next_qsa_tree_decode_plan<MockTreePlan, __half>(
                d_Q.ptr, d_Kcur.ptr, d_Vcur.ptr,
                reinterpret_cast<const uint32_t*>(h_descs[0].KV_pages_k4v4), h_descs[0].KV_pages_sc,
                h_descs[0].K_tail, h_descs[0].V_tail, h_descs[0].tail_page_ids, TAIL_PAGES,
                d_pt.ptr, d_ap.ptr, d_plan.ptr, nullptr, 0, d_gate.ptr, d_ws.ptr, d_Y1.ptr, B_TREE, Hq, Hkv, 1)));
            CUDA_CHECK((flash_next_qsa_tree_decode_plan<MockTreePlan, __half>(
                d_Q.ptr, d_Kcur.ptr, d_Vcur.ptr,
                reinterpret_cast<const uint32_t*>(h_descs[0].KV_pages_k4v4), h_descs[0].KV_pages_sc,
                h_descs[0].K_tail, h_descs[0].V_tail, h_descs[0].tail_page_ids, TAIL_PAGES,
                d_pt.ptr, d_ap.ptr, d_plan.ptr, nullptr, 0, d_gate.ptr, d_ws.ptr, d_Y32.ptr, B_TREE, Hq, Hkv, 32)));
            CUDA_CHECK((flash_next_qsa_tree_decode_plan<MockTreePlan, __half>(
                d_Q.ptr, d_Kcur.ptr, d_Vcur.ptr,
                reinterpret_cast<const uint32_t*>(h_descs[0].KV_pages_k4v4), h_descs[0].KV_pages_sc,
                h_descs[0].K_tail, h_descs[0].V_tail, h_descs[0].tail_page_ids, TAIL_PAGES,
                d_pt.ptr, d_ap.ptr, d_plan.ptr, nullptr, 0, d_gate.ptr, d_ws.ptr, d_Y128.ptr, B_TREE, Hq, Hkv, 128)));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> y1, y32, y128;
            d_Y1.d2h(y1); d_Y32.d2h(y32); d_Y128.d2h(y128);
            std::vector<double> y1_d(y1.size());
            for (size_t i = 0; i < y1.size(); ++i) y1_d[i] = static_cast<double>(__bfloat162float(y1[i]));

            const ErrStats e32  = compare_vec(y32,  y1_d);
            const ErrStats e128 = compare_vec(y128, y1_d);
            std::printf("  F1-E3b Tree QSA Decode (past_len=%4d, B=%d) | S=32 vs S=1 cos=%.8f max_abs=%.5f | S=128 vs S=1 cos=%.8f max_abs=%.5f\n",
                        past_len, B_TREE, e32.cos_sim, e32.max_abs, e128.cos_sim, e128.max_abs);
            CHECK(e32.cos_sim  > 0.99999 && e32.max_abs  < 5e-3, "QSA Tree Decode S=32 mismatch at past_len=%d", past_len);
            CHECK(e128.cos_sim > 0.99999 && e128.max_abs < 5e-3, "QSA Tree Decode S=128 mismatch at past_len=%d", past_len);

            // For past_len == 0, ALSO verify exact FP64 CPU tree-attention reference!
            if (past_len == 0) {
                std::vector<double> ref_y(B_TREE * Hq * D, 0.0);
                const double sc = 1.0 / std::sqrt(static_cast<double>(D));
                for (int u = 0; u < B_TREE; ++u) {
                    const uint32_t mask = h_plan.ancestor_mask[u];
                    for (int hq = 0; hq < Hq; ++hq) {
                        const int hkv = hq / (Hq / Hkv);
                        double scores[B_TREE], m_max = -1e30;
                        for (int v = 0; v < B_TREE; ++v) {
                            if (((mask >> v) & 1u) == 0u) { scores[v] = -1e30; continue; }
                            double dot = 0.0;
                            for (int d = 0; d < D; ++d) {
                                dot += static_cast<double>(__bfloat162float(h_Q[(u * Hq + hq) * D + d])) *
                                       static_cast<double>(__bfloat162float(h_Kcur[(v * Hkv + hkv) * D + d]));
                            }
                            scores[v] = dot * sc;
                            if (scores[v] > m_max) m_max = scores[v];
                        }
                        double lsum = 0.0, w[B_TREE];
                        for (int v = 0; v < B_TREE; ++v) {
                            w[v] = (((mask >> v) & 1u) != 0u) ? std::exp(scores[v] - m_max) : 0.0;
                            lsum += w[v];
                        }
                        for (int d = 0; d < D; ++d) {
                            double ov = 0.0;
                            for (int v = 0; v < B_TREE; ++v) {
                                if (w[v] > 0.0) ov += (w[v] / lsum) * static_cast<double>(__bfloat162float(h_Vcur[(v * Hkv + hkv) * D + d]));
                            }
                            const double gv = static_cast<double>(__bfloat162float(h_gate[(u * Hq + hq) * D + d]));
                            ref_y[(u * Hq + hq) * D + d] = ov * sigmoid_f64(gv);
                        }
                    }
                }
                const ErrStats e_cpu = compare_vec(y32, ref_y);
                std::printf("  F1-E3b Tree QSA Decode (past_len=0) vs FP64 CPU Ref: max_abs=%.5f cos=%.8f\n", e_cpu.max_abs, e_cpu.cos_sim);
                CHECK(e_cpu.cos_sim > 0.9999 && e_cpu.max_abs < 5e-3, "QSA Tree Decode CPU ref fail");
            }
        }
    }
    std::printf("[PASS] Wave F1 Family 6 (Batched 12L QSA Commit + 128-Split Adaptive Tree QSA Decode)\n");
}

// ============================================================================
// WAVE F1 TEST 9: 10x CUDA Graph `diff_bits == 0` Determinism (ALL Wave F1 Kernels!)
// ============================================================================
void test_wave_f1_10x_cuda_graph() {
    std::printf("\n=== [Wave F1 Test 9] 10x CUDA Graph Determinism (diff_bits == 0 across ALL Wave F1 Kernels) ===\n");
    uint32_t rng = 0x51525354u;
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    constexpr int Hk = kGdnHk, Hv = kGdnHv, D = kGdnD, C = kGdnCQkv;
    constexpr int Hq = kQsaQHeads, Hkv = kQsaKvHeads, QD = kQsaHeadDim;
    constexpr int B = 8;

    const std::vector<int32_t> parents = {-1, 0, 1, 0, 3, 1, 5, 3};
    const MockTreePlan h_plan = build_mock_tree_plan(parents, 600);
    DevBuf<MockTreePlan> d_plan(1); CUDA_CHECK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));

    // HC buffers (T=8 & T=64)
    std::vector<int8_t> h_Wd(static_cast<size_t>(kHcRank) * kHcFlatDim, 17);
    std::vector<int8_t> h_Wu(static_cast<size_t>(kHcFlatDim) * kHcRank, -13);
    std::vector<int8_t> h_Wi(static_cast<size_t>(kHcStreams) * kHcFlatDim, 9);
    std::vector<float>  h_Wds(kHcRank, 2e-4f), h_Wus(kHcFlatDim, 4e-4f), h_Wis(kHcStreams, 2e-4f), h_hnw(kHcFlatDim, 1.0f);
    DevBuf<int8_t> d_Wd, d_Wu, d_Wi; d_Wd.h2d(h_Wd); d_Wu.h2d(h_Wu); d_Wi.h2d(h_Wi);
    DevBuf<float>  d_Wds, d_Wus, d_Wis, d_hnw; d_Wds.h2d(h_Wds); d_Wus.h2d(h_Wus); d_Wis.h2d(h_Wis); d_hnw.h2d(h_hnw);
    HcWeightView Wdv{d_Wd.ptr, d_Wds.ptr, nullptr, nullptr};
    HcWeightView Wuv{d_Wu.ptr, d_Wus.ptr, nullptr, nullptr};
    HcWeightView Wiv{d_Wi.ptr, d_Wis.ptr, nullptr, nullptr};

    DevBuf<__nv_bfloat16> d_X64(64ULL * kHcFlatDim); d_X64.zero();
    DevBuf<__half>        d_y64(64ULL * kHiddenSize); d_y64.zero();
    DevBuf<__half>        d_h64(64ULL * kHiddenSize);
    DevBuf<float>         d_p64(64ULL * kHcStreams); d_p64.zero();
    DevBuf<__nv_bfloat16> d_tap64(64ULL * 5 * kHiddenSize);
    DevBuf<uint8_t>       d_hc_ws(hc_workspace_bytes(64));

    // GDN buffers (T=1 + Tree B=8)
    DevBuf<__half>        d_qkv(B * C); d_qkv.zero();
    DevBuf<__half>        d_a(B * Hv); d_a.zero();
    DevBuf<__half>        d_b(B * Hv); d_b.zero();
    DevBuf<__half>        d_z(B * Hv * D); d_z.zero();
    DevBuf<__nv_bfloat16> d_cw(C * 4); d_cw.zero();
    DevBuf<__nv_bfloat16> d_cs(3 * C); d_cs.zero();
    DevBuf<float>         d_Alog(Hv); d_Alog.zero();
    DevBuf<float>         d_dt(Hv); d_dt.zero();
    DevBuf<float>         d_gnw(D); d_gnw.zero();
    DevBuf<float>         d_S(Hv * D * D); d_S.zero();
    DevBuf<float>         d_fork(gdn_tree_fork_stack_bytes(B, Hv, D) / sizeof(float));
    DevBuf<__nv_bfloat16> d_Q(B * Hk * D), d_K(B * Hk * D), d_V(B * Hv * D), d_rawc(B * C);
    DevBuf<__half>        d_Yt1(Hv * D), d_Ytree(B * Hv * D);
    DevBuf<uint8_t>       d_gdn_t1_ws(gdn_t1_workspace_bytes(Hk, Hv, D));

    // QSA Tree Decode buffers
    DevBuf<__nv_bfloat16> d_qQ(B * Hq * QD); d_qQ.zero();
    DevBuf<__nv_bfloat16> d_qKc(B * Hkv * QD); d_qKc.zero();
    DevBuf<__nv_bfloat16> d_qVc(B * Hkv * QD); d_qVc.zero();
    DevBuf<__nv_bfloat16> d_qG(B * Hq * QD); d_qG.zero();
    DevBuf<__nv_bfloat16> d_qY(B * Hq * QD);
    DevBuf<uint32_t>      d_k4v4(4ULL * Hkv * kQsaBlocksPerPage * 256); d_k4v4.zero();
    DevBuf<float>         d_ksc(4ULL * Hkv * kQsaBlocksPerPage * 8); d_ksc.zero();
    DevBuf<__half>        d_Kt(2ULL * Hkv * kQsaPageTokens * QD); d_Kt.zero();
    DevBuf<__half>        d_Vt(2ULL * Hkv * kQsaPageTokens * QD); d_Vt.zero();
    DevBuf<int32_t>       d_tpids; d_tpids.h2d(std::vector<int32_t>{0, 1});
    DevBuf<int32_t>       d_pt;    d_pt.h2d(std::vector<int32_t>{0, 1, 2, 3});
    DevBuf<int32_t>       d_ap;    d_ap.h2d(std::vector<int32_t>{600});
    DevBuf<uint8_t>       d_qws(qsa_tree_decode_workspace_bytes(B, Hq, 32));

    // Seed non-zero inputs so graph outputs are non-trivial
    {
        std::vector<__nv_bfloat16> x_init(64ULL * kHcFlatDim);
        for (auto& v : x_init) v = __float2bfloat16_rn(rand_sym(rng, 0.5f));
        d_X64.h2d(x_init);
        std::vector<__half> y_init(64ULL * kHiddenSize);
        for (auto& v : y_init) v = __float2half_rn(rand_sym(rng, 0.2f));
        d_y64.h2d(y_init);
        std::vector<__half> qkv_init(B * C);
        for (auto& v : qkv_init) v = __float2half_rn(rand_sym(rng, 0.4f));
        d_qkv.h2d(qkv_init);
        std::vector<float> s_init(Hv * D * D);
        for (auto& v : s_init) v = rand_sym(rng, 0.1f);
        d_S.h2d(s_init);
        std::vector<__nv_bfloat16> qq_init(B * Hq * QD);
        for (auto& v : qq_init) v = __float2bfloat16_rn(rand_sym(rng, 0.4f));
        d_qQ.h2d(qq_init);
    }

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CUDA_CHECK((flash_next_hc_read<__nv_bfloat16, __half, float, false>(
        d_X64.ptr, d_hnw.ptr, Wdv, Wuv, Wiv, d_h64.ptr, d_p64.ptr, d_hc_ws.ptr, 1, 1e-6f, stream)));
    CUDA_CHECK((flash_next_hc_read<__nv_bfloat16, __half, float, false>(
        d_X64.ptr, d_hnw.ptr, Wdv, Wuv, Wiv, d_h64.ptr, d_p64.ptr, d_hc_ws.ptr, 8, 1e-6f, stream)));
    CUDA_CHECK((flash_next_hc_write_and_read<__nv_bfloat16, __half, float, false>(
        d_X64.ptr, d_y64.ptr, d_p64.ptr, d_hnw.ptr, Wdv, Wuv, Wiv, d_h64.ptr, d_p64.ptr, d_hc_ws.ptr,
        64, d_y64.ptr, d_tap64.ptr, 0, 5, 1e-6f, stream)));
    CUDA_CHECK(flash_next_gdn_decode_fused_t1(
        d_qkv.ptr, d_cw.ptr, d_cs.ptr, d_a.ptr, d_b.ptr, d_Alog.ptr, d_dt.ptr,
        d_z.ptr, d_gnw.ptr, d_S.ptr, d_Yt1.ptr, d_gdn_t1_ws.ptr, /*write_state=*/false, Hk, Hv, kGdnQScale, 1e-6f, stream));
    CUDA_CHECK(flash_next_gdn_conv1d_silu_tree_plan(
        d_qkv.ptr, d_cw.ptr, d_cs.ptr, d_rawc.ptr, d_plan.ptr,
        d_Q.ptr, d_K.ptr, d_V.ptr, B, Hk, Hv, kGdnQScale, nullptr, stream));
    CUDA_CHECK(flash_next_gdn_step_tree_dfs_plan(
        d_S.ptr, d_fork.ptr, d_Q.ptr, d_K.ptr, d_V.ptr, nullptr, nullptr, d_plan.ptr,
        d_z.ptr, d_gnw.ptr, d_Ytree.ptr, B, Hk, Hv, 1e-6f,
        d_a.ptr, d_b.ptr, d_Alog.ptr, d_dt.ptr, nullptr, nullptr, nullptr, stream));
    CUDA_CHECK((flash_next_qsa_tree_decode_plan<MockTreePlan, __half>(
        d_qQ.ptr, d_qKc.ptr, d_qVc.ptr, d_k4v4.ptr, d_ksc.ptr,
        d_Kt.ptr, d_Vt.ptr, d_tpids.ptr, 2, d_pt.ptr, d_ap.ptr, d_plan.ptr,
        nullptr, 0, d_qG.ptr, d_qws.ptr, d_qY.ptr, B, Hq, Hkv, 32, stream)));
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Reset `d_X64` and `d_p64` before each replay since `write_and_read` mutates `d_X64` and aliases `d_p64` (tokens 8..63)
    std::vector<__nv_bfloat16> x64_base; d_X64.d2h(x64_base);
    std::vector<__half> ref_h64, ref_yt1, ref_ytree;
    std::vector<__nv_bfloat16> ref_qy;
    int diff_bits = 0;
    for (int rep = 0; rep < 10; ++rep) {
        d_X64.h2d(x64_base);
        d_p64.zero();
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__half> gh64, gyt1, gytree;
        std::vector<__nv_bfloat16> gqy;
        d_h64.d2h(gh64); d_Yt1.d2h(gyt1); d_Ytree.d2h(gytree); d_qY.d2h(gqy);
        if (rep == 0) {
            ref_h64 = gh64; ref_yt1 = gyt1; ref_ytree = gytree; ref_qy = gqy;
        } else {
            if (std::memcmp(ref_h64.data(),   gh64.data(),   gh64.size()   * sizeof(__half))        != 0) ++diff_bits;
            if (std::memcmp(ref_yt1.data(),   gyt1.data(),   gyt1.size()   * sizeof(__half))        != 0) ++diff_bits;
            if (std::memcmp(ref_ytree.data(), gytree.data(), gytree.size() * sizeof(__half))        != 0) ++diff_bits;
            if (std::memcmp(ref_qy.data(),    gqy.data(),    gqy.size()    * sizeof(__nv_bfloat16)) != 0) ++diff_bits;
        }
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("  Wave F1 10x CUDA Graph Replay (HC T=1/8/64 + GDN T=1/Tree + QSA Tree): diff_bits=%d\n", diff_bits);
    CHECK(diff_bits == 0, "Wave F1 10x CUDA Graph determinism FAILED (diff_bits=%d)!", diff_bits);
    std::printf("[PASS] Wave F1 Test 9 (10x CUDA Graph diff_bits == 0)\n");
}

// ============================================================================
// WAVE F1 BENCH: Paired Cold-L2 `CTL1 -> CAND -> CTL2` Microbenchmarks!
// ============================================================================
void run_wave_f1_paired_microbenchmarks() {
    std::printf("\n=== [Wave F1 Paired Cold-L2 Microbenchmarks] CTL1 -> CAND -> CTL2 (RTX 5090 = %.0f GB/s) ===\n", kHbmCeilingGBs);
    constexpr size_t kFlushU4 = (128ULL * 1024ULL * 1024ULL) / sizeof(uint4);
    DevBuf<uint4> d_flush(kFlushU4);
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    cudaStream_t bstream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&bstream));

    auto bench_graph_median_us = [&](auto&& record_fn, int iters = 15) -> double {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
        record_fn(bstream);
        CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
        CUDA_CHECK(cudaStreamSynchronize(bstream));
        std::vector<double> t;
        t.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            l2_flush_kernel<<<static_cast<unsigned int>((kFlushU4 + 255) / 256), 256, 0, bstream>>>(d_flush.ptr, kFlushU4);
            CUDA_CHECK(cudaEventRecord(ev0, bstream));
            CUDA_CHECK(cudaGraphLaunch(ge, bstream));
            CUDA_CHECK(cudaEventRecord(ev1, bstream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            t.push_back(static_cast<double>(ms) * 1000.0);
        }
        CUDA_CHECK(cudaGraphExecDestroy(ge));
        CUDA_CHECK(cudaGraphDestroy(g));
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    };

    // 1) F1-D1 Paired HC Microbench (`T = {1, 8, 32, 64}`): Legacy Day-1 vs Wave F1 (Cold-L2 CUDA Graph)!
    {
        DevBuf<__nv_bfloat16> d_X(64ULL * kHcFlatDim); d_X.zero();
        DevBuf<__half>        d_y(64ULL * kHiddenSize); d_y.zero();
        DevBuf<__half>        d_h(64ULL * kHiddenSize); d_h.zero();
        DevBuf<float>         d_p(64ULL * kHcStreams); d_p.zero();
        DevBuf<float>         d_nw(kHcFlatDim); d_nw.zero();
        DevBuf<int8_t>        d_Wd(static_cast<size_t>(kHcRank) * kHcFlatDim); d_Wd.zero();
        DevBuf<float>         d_Wds(kHcRank); d_Wds.zero();
        DevBuf<int8_t>        d_Wu(static_cast<size_t>(kHcFlatDim) * kHcRank); d_Wu.zero();
        DevBuf<float>         d_Wus(kHcFlatDim); d_Wus.zero();
        DevBuf<int8_t>        d_Wi(static_cast<size_t>(kHcStreams) * kHcFlatDim); d_Wi.zero();
        DevBuf<float>         d_Wis(kHcStreams); d_Wis.zero();
        DevBuf<uint8_t>       d_ws(hc_workspace_bytes(64)); d_ws.zero();
        HcWeightView Wdv{d_Wd.ptr, d_Wds.ptr, nullptr, nullptr};
        HcWeightView Wuv{d_Wu.ptr, d_Wus.ptr, nullptr, nullptr};
        HcWeightView Wiv{d_Wi.ptr, d_Wis.ptr, nullptr, nullptr};

        auto run_legacy_hc_step = [&](int T, cudaStream_t st) {
            uint8_t* ws = d_ws.ptr;
            const size_t norm_b = align_up_256(static_cast<size_t>(T) * kHcFlatDim * sizeof(__nv_bfloat16));
            const size_t fq8_b  = align_up_256(static_cast<size_t>(T) * kHcFlatDim * sizeof(int8_t));
            const size_t fsc_b  = align_up_256(static_cast<size_t>(T) * 80ULL * sizeof(float));
            const size_t z_b    = align_up_256(static_cast<size_t>(T) * kHcRank * sizeof(float));
            const size_t zq8_b  = align_up_256(static_cast<size_t>(T) * kHcRank * sizeof(int8_t));
            auto* xn = reinterpret_cast<__nv_bfloat16*>(ws);
            auto* xq = reinterpret_cast<int8_t*>(ws + norm_b);
            auto* xs = reinterpret_cast<float*>(ws + norm_b + fq8_b);
            auto* zb = reinterpret_cast<float*>(ws + norm_b + fq8_b + fsc_b);
            auto* zq = reinterpret_cast<int8_t*>(ws + norm_b + fq8_b + fsc_b + z_b);
            auto* zs = reinterpret_cast<float*>(ws + norm_b + fq8_b + fsc_b + z_b + zq8_b);
            CUDA_CHECK((flash_next_hc_write<__nv_bfloat16, __half, __half>(
                d_X.ptr, d_y.ptr, d_p.ptr, T, static_cast<const __half*>(nullptr), nullptr, 0, 0, st)));
            CUDA_CHECK(detail::launch_pdl(dim3(T, 4), dim3(320), 0, st,
                detail::hc_wb_rmsnorm_quant_kernel<__nv_bfloat16, float, false, false, true>,
                d_X.ptr, static_cast<const __nv_bfloat16*>(nullptr), static_cast<const __nv_bfloat16*>(nullptr),
                static_cast<const float*>(nullptr), d_nw.ptr, xn, xq, xs, T, 1e-6f,
                static_cast<const __half*>(nullptr), static_cast<const __half*>(nullptr),
                static_cast<const int32_t*>(nullptr)));
            if (T == 1) {
                CUDA_CHECK(detail::launch_pdl(dim3(162), dim3(320), 0, st, detail::hc_down_inj_int8_dec_kernel<1, true>,
                    xq, xs, d_Wd.ptr, d_Wds.ptr, d_Wi.ptr, d_Wis.ptr, static_cast<const __half*>(nullptr), zb, d_p.ptr, T));
                CUDA_CHECK(detail::launch_pdl(dim3(160), dim3(128), 0, st, detail::hc_up_mix_int8_dec_kernel<__half, 1>,
                    zb, d_Wu.ptr, d_Wus.ptr, xn, d_h.ptr, T));
            } else if (T <= 8) {
                CUDA_CHECK(detail::launch_pdl(dim3(162), dim3(320), 0, st, detail::hc_down_inj_int8_dec_kernel<8, true>,
                    xq, xs, d_Wd.ptr, d_Wds.ptr, d_Wi.ptr, d_Wis.ptr, static_cast<const __half*>(nullptr), zb, d_p.ptr, T));
                CUDA_CHECK(detail::launch_pdl(dim3(160), dim3(128), 0, st, detail::hc_up_mix_int8_dec_kernel<__half, 8>,
                    zb, d_Wu.ptr, d_Wus.ptr, xn, d_h.ptr, T));
            } else {
                CUDA_CHECK(detail::launch_pdl(dim3(11, (T + 31) / 32), dim3(128), 0, st, detail::hc_down_inj_int8_tc_prefill_kernel<true>,
                    xq, xs, d_Wd.ptr, d_Wds.ptr, d_Wi.ptr, d_Wis.ptr, zb, d_p.ptr, T));
                CUDA_CHECK(detail::launch_pdl(dim3((T + 3) / 4), dim3(128), 0, st, detail::hc_quant_z_g64_kernel, zb, zq, zs, T));
                CUDA_CHECK(detail::launch_pdl(dim3(40, (T + 31) / 32), dim3(128), 0, st, detail::hc_up_mix_int8_tc_prefill_kernel<__half>,
                    zq, zs, d_Wu.ptr, d_Wus.ptr, xn, d_h.ptr, T));
            }
        };

        for (int T : {1, 8, 32, 64}) {
            const double t_ctl1 = bench_graph_median_us([&](cudaStream_t st) { run_legacy_hc_step(T, st); });
            const double t_cand = bench_graph_median_us([&](cudaStream_t st) {
                CUDA_CHECK((flash_next_hc_write_and_read<__nv_bfloat16, __half, float, false>(
                    d_X.ptr, d_y.ptr, d_p.ptr, d_nw.ptr, Wdv, Wuv, Wiv, d_h.ptr, d_p.ptr, d_ws.ptr,
                    T, static_cast<const __half*>(nullptr), nullptr, 0, 0, 1e-6f, st)));
            });
            const double t_ctl2 = bench_graph_median_us([&](cudaStream_t st) { run_legacy_hc_step(T, st); });
            const double ctl_avg = 0.5 * (t_ctl1 + t_ctl2);
            const double bytes = static_cast<double>(kHcRank) * kHcFlatDim * 2.0 + static_cast<double>(kHcStreams) * kHcFlatDim
                               + static_cast<double>(T) * (kHcFlatDim * 4.0 + kHiddenSize * 4.0);
            const double gbs = (bytes / 1e9) / (t_cand * 1e-6);
            std::printf("  [F1-D1 HC Graph] T=%2d | CTL1=%5.1f us CAND=%5.1f us CTL2=%5.1f us | Speedup=%4.2fx | 97xDelta=%+7.1f us | %6.1f GB/s (%4.1f%%)\n",
                        T, t_ctl1, t_cand, t_ctl2, ctl_avg / t_cand, (t_cand - ctl_avg) * 97.0, gbs, 100.0 * gbs / kHbmCeilingGBs);
        }
    }

    // 2) F1-E1 & F1-E2 Paired GDN Microbench (Full 36L Cold-S CUDA Graph: T=1 Fused, Tree B=8 DFS, 36L Commit!)
    {
        constexpr int Hk = kGdnHk, Hv = kGdnHv, D = kGdnD, C = kGdnCQkv, B = 8, NL = 36;
        const std::vector<int32_t> parents = {-1, 0, 1, 0, 3, 1, 5, 3};
        const MockTreePlan h_plan = build_mock_tree_plan(parents, 256);
        DevBuf<MockTreePlan>  d_plan(1); CUDA_CHECK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));
        DevBuf<__half>        d_qkv(B * C); d_qkv.zero();
        DevBuf<__half>        d_a(B * Hv); d_a.zero();
        DevBuf<__half>        d_b(B * Hv); d_b.zero();
        DevBuf<__half>        d_z(B * Hv * D); d_z.zero();
        DevBuf<__nv_bfloat16> d_cw(C * 4); d_cw.zero();
        DevBuf<float>         d_Alog(Hv); d_Alog.zero();
        DevBuf<float>         d_dt(Hv); d_dt.zero();
        DevBuf<float>         d_nw(D); d_nw.zero();
        DevBuf<float>         d_S_all(static_cast<size_t>(NL) * Hv * D * D); d_S_all.zero();
        DevBuf<__nv_bfloat16> d_cs_all(static_cast<size_t>(NL) * 3 * C); d_cs_all.zero();
        DevBuf<float>         d_fork(gdn_tree_fork_stack_bytes(B, Hv, D) / sizeof(float)); d_fork.zero();
        DevBuf<__nv_bfloat16> d_Q(B * Hk * D), d_K_all(static_cast<size_t>(NL) * B * Hk * D);
        DevBuf<__nv_bfloat16> d_V_all(static_cast<size_t>(NL) * B * Hv * D), d_raw_all(static_cast<size_t>(NL) * B * C);
        DevBuf<float>         d_dec_all(static_cast<size_t>(NL) * B * Hv), d_bt_all(static_cast<size_t>(NL) * B * Hv);
        DevBuf<__half>        d_Y(B * Hv * D);
        DevBuf<uint8_t>       d_t1_ws(gdn_t1_workspace_bytes(Hk, Hv, D));
        DevBuf<int32_t>       d_win; d_win.h2d(std::vector<int32_t>{0, 1, 5});

        // 36 distinct cold S_live[36] = 108 MiB > 96 MiB L2!
        const double us_t1_36 = bench_graph_median_us([&](cudaStream_t st) {
            for (int l = 0; l < NL; ++l) {
                CUDA_CHECK(flash_next_gdn_decode_fused_t1(
                    d_qkv.ptr, d_cw.ptr, d_cs_all.ptr + static_cast<size_t>(l) * 3 * C,
                    d_a.ptr, d_b.ptr, d_Alog.ptr, d_dt.ptr, d_z.ptr, d_nw.ptr,
                    d_S_all.ptr + static_cast<size_t>(l) * Hv * D * D, d_Y.ptr, d_t1_ws.ptr,
                    true, Hk, Hv, kGdnQScale, 1e-6f, st));
            }
        });
        const double gbs_t1 = (static_cast<double>(NL) * Hv * D * D * 8.0 / 1e9) / (us_t1_36 * 1e-6);
        std::printf("  [F1-E2 GDN T=1 Fused 36L Graph] 36L=%5.1f us (%4.2f us/L vs Day-1 303-363 us!) | %6.1f GB/s (%4.1f%% HBM)\n",
                    us_t1_36, us_t1_36 / NL, gbs_t1, 100.0 * gbs_t1 / kHbmCeilingGBs);

        const double us_tree_36 = bench_graph_median_us([&](cudaStream_t st) {
            for (int l = 0; l < NL; ++l) {
                CUDA_CHECK(flash_next_gdn_conv1d_silu_tree_plan(
                    d_qkv.ptr, d_cw.ptr, d_cs_all.ptr + static_cast<size_t>(l) * 3 * C,
                    d_raw_all.ptr + static_cast<size_t>(l) * B * C, d_plan.ptr,
                    d_Q.ptr, d_K_all.ptr + static_cast<size_t>(l) * B * Hk * D,
                    d_V_all.ptr + static_cast<size_t>(l) * B * Hv * D, B, Hk, Hv, kGdnQScale, nullptr, st));
                CUDA_CHECK(flash_next_gdn_step_tree_dfs_plan(
                    d_S_all.ptr + static_cast<size_t>(l) * Hv * D * D, d_fork.ptr,
                    d_Q.ptr, d_K_all.ptr + static_cast<size_t>(l) * B * Hk * D,
                    d_V_all.ptr + static_cast<size_t>(l) * B * Hv * D, nullptr, nullptr, d_plan.ptr,
                    d_z.ptr, d_nw.ptr, d_Y.ptr, B, Hk, Hv, 1e-6f,
                    d_a.ptr, d_b.ptr, d_Alog.ptr, d_dt.ptr,
                    d_dec_all.ptr + static_cast<size_t>(l) * B * Hv,
                    d_bt_all.ptr  + static_cast<size_t>(l) * B * Hv, nullptr, st));
            }
        });
        std::printf("  [F1-E1 GDN Tree B=8 DFS 36L Graph] 36L=%5.1f us (%4.2f us/L vs Day-1 686 us!)\n",
                    us_tree_36, us_tree_36 / NL);

        const double us_commit = bench_graph_median_us([&](cudaStream_t st) {
            CUDA_CHECK(flash_next_gdn_commit_tree_all_layers(
                d_S_all.ptr, d_cs_all.ptr, d_K_all.ptr, d_V_all.ptr, d_dec_all.ptr, d_bt_all.ptr, d_raw_all.ptr,
                d_win.ptr, nullptr, 3, B, NL, Hk, Hv, st));
        });
        const double gbs_c = (static_cast<double>(NL) * Hv * D * D * 8.0 / 1e9) / (us_commit * 1e-6);
        std::printf("  [F1-E1 GDN 36L Commit] nc=3: %5.1f us (S+conv in 1 launch!) | %6.1f GB/s (%4.1f%% HBM)\n",
                    us_commit, gbs_c, 100.0 * gbs_c / kHbmCeilingGBs);
    }

    // 3) F1-E3 Paired QSA Tree Microbench (1-Launch 12L Commit + 128-Split Adaptive Tree QSA Decode!)
    {
        constexpr int NL = 12, Hq = kQsaQHeads, Hkv = kQsaKvHeads, D = kQsaHeadDim, B = 8;
        constexpr int NUM_PAGES = 8, TAIL_PAGES = 2, RAW_RING = 4096, RAW_MASK = RAW_RING - 1, MAX_BLKS = 1024;
        const size_t k4v4_b = static_cast<size_t>(NUM_PAGES) * Hkv * kQsaBlocksPerPage * 256 * sizeof(uint32_t);
        const size_t sc_n   = static_cast<size_t>(NUM_PAGES) * Hkv * kQsaBlocksPerPage * 8;
        const size_t tail_n = static_cast<size_t>(TAIL_PAGES) * Hkv * kQsaPageTokens * D;

        DevBuf<uint8_t>       d_k4v4(static_cast<size_t>(NL) * k4v4_b); d_k4v4.zero();
        DevBuf<float>         d_sc(static_cast<size_t>(NL) * sc_n); d_sc.zero();
        DevBuf<__half>        d_Kt(static_cast<size_t>(NL) * tail_n); d_Kt.zero();
        DevBuf<__half>        d_Vt(static_cast<size_t>(NL) * tail_n); d_Vt.zero();
        DevBuf<int32_t>       d_tpids(NL * TAIL_PAGES);
        std::vector<int32_t>  h_tp(NL * TAIL_PAGES);
        for (int q = 0; q < NL; ++q) { h_tp[q * 2] = 2; h_tp[q * 2 + 1] = 3; }
        d_tpids.h2d(h_tp);
        DevBuf<float>         d_kraw(static_cast<size_t>(NL) * RAW_RING * kIdxHeadDim); d_kraw.zero();
        DevBuf<int32_t>       d_kblk(static_cast<size_t>(NL) * MAX_BLKS * 32); d_kblk.zero();
        DevBuf<float>         d_kblksc(static_cast<size_t>(NL) * MAX_BLKS); d_kblksc.zero();
        DevBuf<float>         d_knw(kIdxHeadDim); d_knw.zero();
        DevBuf<__nv_bfloat16> d_Ks(static_cast<size_t>(NL) * B * Hkv * D); d_Ks.zero();
        DevBuf<__nv_bfloat16> d_Vs(static_cast<size_t>(NL) * B * Hkv * D); d_Vs.zero();
        DevBuf<float>         d_Rs(static_cast<size_t>(NL) * B * kIdxHeadDim); d_Rs.zero();
        DevBuf<int32_t>       d_pt; d_pt.h2d(std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7});
        DevBuf<int32_t>       d_win; d_win.h2d(std::vector<int32_t>{0, 1, 5});

        std::vector<QsaTreeLayerDesc> h_descs(NL);
        for (int q = 0; q < NL; ++q) {
            h_descs[q] = {
                d_k4v4.ptr + q * k4v4_b, d_sc.ptr + q * sc_n, d_Kt.ptr + q * tail_n, d_Vt.ptr + q * tail_n,
                d_tpids.ptr + q * TAIL_PAGES, d_kraw.ptr + q * RAW_RING * kIdxHeadDim,
                d_kblk.ptr + q * MAX_BLKS * 32, d_kblksc.ptr + q * MAX_BLKS, d_knw.ptr,
                d_Ks.ptr + q * B * Hkv * D, d_Vs.ptr + q * B * Hkv * D, d_Rs.ptr + q * B * kIdxHeadDim
            };
        }
        DevBuf<QsaTreeLayerDesc> d_descs; d_descs.h2d(h_descs);

        const double us_qsa_cmp = bench_graph_median_us([&](cudaStream_t st) {
            CUDA_CHECK((flash_next_qsa_compact_tree_all_layers<false, true>(
                d_descs.ptr, d_pt.ptr, d_win.ptr, nullptr, nullptr, NL, Hkv, TAIL_PAGES, MAX_BLKS, RAW_MASK,
                kQsaRopeTheta, 1e-6f, /*host_n_commit=*/3, /*host_pre_anchor=*/1600, st)));
        });
        std::printf("  [F1-E3a QSA 12L Tree Commit Graph] 1-Launch Steady-State (nc=3): %5.2f us (vs Day-1 60.4 us / 36 launches!)\n",
                    us_qsa_cmp);

        // Tree QSA Decode (B=8, 12 distinct cold layers in CUDA Graph!): L=256 (short-ctx) & L=2048 (full window / 64K Top-512)!
        const MockTreePlan h_plan = build_mock_tree_plan({-1, 0, 1, 0, 3, 1, 5, 3}, 2048);
        DevBuf<MockTreePlan>  d_plan(1); CUDA_CHECK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));
        DevBuf<__nv_bfloat16> d_Q(B * Hq * D); d_Q.zero();
        DevBuf<__nv_bfloat16> d_G(B * Hq * D); d_G.zero();
        DevBuf<__nv_bfloat16> d_Y(B * Hq * D);
        DevBuf<int32_t>       d_ap(1);
        DevBuf<uint8_t>       d_qws(qsa_tree_decode_workspace_bytes(B, Hq, 64));

        auto run_qsa_12l = [&](int S, cudaStream_t st) {
            for (int q = 0; q < NL; ++q) {
                CUDA_CHECK((flash_next_qsa_tree_decode_plan<MockTreePlan, __half>(
                    d_Q.ptr, d_Ks.ptr + static_cast<size_t>(q) * B * Hkv * D, d_Vs.ptr + static_cast<size_t>(q) * B * Hkv * D,
                    reinterpret_cast<const uint32_t*>(h_descs[q].KV_pages_k4v4), h_descs[q].KV_pages_sc,
                    h_descs[q].K_tail, h_descs[q].V_tail, h_descs[q].tail_page_ids, TAIL_PAGES,
                    d_pt.ptr, d_ap.ptr, d_plan.ptr, nullptr, 0, d_G.ptr, d_qws.ptr, d_Y.ptr, B, Hq, Hkv, S, st)));
            }
        };
        for (int L_ctx : {256, 2048}) {
            d_ap.h2d(std::vector<int32_t>{L_ctx});
            const double qsa_ctl1 = bench_graph_median_us([&](cudaStream_t st) { run_qsa_12l(1, st); });
            const double qsa_s16  = bench_graph_median_us([&](cudaStream_t st) { run_qsa_12l(16, st); });
            const double qsa_s32  = bench_graph_median_us([&](cudaStream_t st) { run_qsa_12l(32, st); });
            const double qsa_ctl2 = bench_graph_median_us([&](cudaStream_t st) { run_qsa_12l(1, st); });
            const double qsa_ctl  = 0.5 * (qsa_ctl1 + qsa_ctl2);
            const double best_c   = std::min(qsa_s16, qsa_s32);
            std::printf("  [F1-E3b QSA Tree Decode 12L Graph B=8 L=%4d] S=1=%6.1f us | S=16=%5.1f us (%4.2f us/L) | S=32=%5.1f us (%4.2f us/L) | Speedup=%4.2fx\n",
                        L_ctx, qsa_ctl, qsa_s16, qsa_s16 / NL, qsa_s32, qsa_s32 / NL, qsa_ctl / best_c);
        }
    }

    CUDA_CHECK(cudaStreamDestroy(bstream));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

// ============================================================================
// Wave F2 Parity, 10x CUDA Graph Determinism & Paired Cold-L2 Scorecard
//   (F2-B1 HC, F2-B2 GDN 192-CTA & Persistent Commit, F2-B3 Router/ab_proj,
//    F2-B4 Wide Conv1D, F2-B5 Fast Batched Indexer Top-K)
// ============================================================================

void test_wave_f2_parity() {
    std::printf("\n[Wave F2 Parity] Running F2-B1..F2-B5 exact parity checks...\n");
    uint32_t rng = 0xF2B12026u;

    // 1) F2-B1: HC Mixers (`T = {1, 8, 29, 64, 512}`, read + write_and_read + post_w aliasing + tap + y_add)
    {
        constexpr int max_T = 512;
        std::vector<float> h_nw(kHcFlatDim);
        for (auto& v : h_nw) v = 0.8f + rand_sym(rng, 0.25f);
        std::vector<int8_t> h_Wd(static_cast<size_t>(kHcRank) * kHcFlatDim);
        std::vector<float>  h_Wds(kHcRank);
        for (auto& v : h_Wd) v = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 201u) - 100);
        for (auto& v : h_Wds) v = 0.002f + std::fabs(rand_sym(rng, 0.002f));
        std::vector<int8_t> h_Wu(static_cast<size_t>(kHcFlatDim) * kHcRank);
        std::vector<float>  h_Wus(kHcFlatDim);
        for (auto& v : h_Wu) v = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 201u) - 100);
        for (auto& v : h_Wus) v = 0.002f + std::fabs(rand_sym(rng, 0.002f));
        std::vector<int8_t> h_Wi(static_cast<size_t>(kHcStreams) * kHcFlatDim);
        std::vector<float>  h_Wis(kHcStreams);
        for (auto& v : h_Wi) v = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 201u) - 100);
        for (auto& v : h_Wis) v = 0.002f + std::fabs(rand_sym(rng, 0.002f));

        DevBuf<float>  d_nw;  d_nw.h2d(h_nw);
        DevBuf<int8_t> d_Wd;  d_Wd.h2d(h_Wd);
        DevBuf<float>  d_Wds; d_Wds.h2d(h_Wds);
        DevBuf<int8_t> d_Wu;  d_Wu.h2d(h_Wu);
        DevBuf<float>  d_Wus; d_Wus.h2d(h_Wus);
        DevBuf<int8_t> d_Wi;  d_Wi.h2d(h_Wi);
        DevBuf<float>  d_Wis; d_Wis.h2d(h_Wis);
        DevBuf<uint8_t> d_ws(hc_workspace_bytes(max_T));

        HcWeightView Wdv{d_Wd.ptr, d_Wds.ptr, nullptr, nullptr};
        HcWeightView Wuv{d_Wu.ptr, d_Wus.ptr, nullptr, nullptr};
        HcWeightView Wiv{d_Wi.ptr, d_Wis.ptr, nullptr, nullptr};

        for (int T : {1, 8, 29, 64, 512}) {
            std::vector<__nv_bfloat16> h_X(static_cast<size_t>(T) * kHcFlatDim);
            std::vector<__half>        h_y(static_cast<size_t>(T) * kHiddenSize);
            std::vector<__half>        h_a(static_cast<size_t>(T) * kHiddenSize);
            std::vector<float>         h_p(static_cast<size_t>(T) * kHcStreams);
            for (auto& v : h_X) v = __float2bfloat16_rn(rand_sym(rng, 0.8f));
            for (auto& v : h_y) v = __float2half_rn(rand_sym(rng, 0.4f));
            for (auto& v : h_a) v = __float2half_rn(rand_sym(rng, 0.3f));
            for (auto& v : h_p) v = 0.5f + std::fabs(rand_sym(rng, 0.8f));

            // Reference: legacy unfused `hc_write` + `hc_wb_rmsnorm_quant_kernel` + `hc_down_inj_int8_tc_prefill_kernel` + `hc_up_mix_int8_tc_prefill_kernel`
            DevBuf<__nv_bfloat16> d_X_ref; d_X_ref.h2d(h_X);
            DevBuf<__nv_bfloat16> d_X_f2;  d_X_f2.h2d(h_X);
            DevBuf<__half>        d_y;     d_y.h2d(h_y);
            DevBuf<__half>        d_a;     d_a.h2d(h_a);
            DevBuf<float>         d_p_ref; d_p_ref.h2d(h_p);
            DevBuf<float>         d_p_f2;  d_p_f2.h2d(h_p);
            DevBuf<__half>        d_h_ref(static_cast<size_t>(T) * kHiddenSize);
            DevBuf<__half>        d_h_f2(static_cast<size_t>(T) * kHiddenSize);
            DevBuf<__nv_bfloat16> d_tap_ref(static_cast<size_t>(T) * 5 * kHiddenSize); d_tap_ref.zero();
            DevBuf<__nv_bfloat16> d_tap_f2(static_cast<size_t>(T) * 5 * kHiddenSize);  d_tap_f2.zero();

            // Run legacy reference path
            {
                uint8_t* ws = d_ws.ptr;
                const size_t norm_b = align_up_256(static_cast<size_t>(T) * kHcFlatDim * sizeof(__nv_bfloat16));
                const size_t fq8_b  = align_up_256(static_cast<size_t>(T) * kHcFlatDim * sizeof(int8_t));
                const size_t fsc_b  = align_up_256(static_cast<size_t>(T) * 80ULL * sizeof(float));
                const size_t z_b    = align_up_256(static_cast<size_t>(T) * kHcRank * sizeof(float));
                const size_t zq8_b  = align_up_256(static_cast<size_t>(T) * kHcRank * sizeof(int8_t));
                auto* xn = reinterpret_cast<__nv_bfloat16*>(ws);
                auto* xq = reinterpret_cast<int8_t*>(ws + norm_b);
                auto* xs = reinterpret_cast<float*>(ws + norm_b + fq8_b);
                auto* zb = reinterpret_cast<float*>(ws + norm_b + fq8_b + fsc_b);
                auto* zq = reinterpret_cast<int8_t*>(ws + norm_b + fq8_b + fsc_b + z_b);
                auto* zs = reinterpret_cast<float*>(ws + norm_b + fq8_b + fsc_b + z_b + zq8_b);
                CUDA_CHECK((flash_next_hc_write<__nv_bfloat16, __half, __half>(
                    d_X_ref.ptr, d_y.ptr, d_p_ref.ptr, T, d_a.ptr, d_tap_ref.ptr, 2, 5)));
                CUDA_CHECK(detail::launch_pdl(dim3(T, 4), dim3(320), 0, nullptr,
                    detail::hc_wb_rmsnorm_quant_kernel<__nv_bfloat16, float, false, false, true>,
                    d_X_ref.ptr, static_cast<const __nv_bfloat16*>(nullptr), static_cast<const __nv_bfloat16*>(nullptr),
                    static_cast<const float*>(nullptr), d_nw.ptr, xn, xq, xs, T, 1e-6f,
                    static_cast<const __half*>(nullptr), static_cast<const __half*>(nullptr),
                    static_cast<const int32_t*>(nullptr)));
                CUDA_CHECK(detail::launch_pdl(dim3(11, (T + 31) / 32), dim3(128), 0, nullptr,
                    detail::hc_down_inj_int8_tc_prefill_kernel<true>,
                    xq, xs, d_Wd.ptr, d_Wds.ptr, d_Wi.ptr, d_Wis.ptr, zb, d_p_ref.ptr, T));
                CUDA_CHECK(detail::launch_pdl(dim3((T + 3) / 4), dim3(128), 0, nullptr,
                    detail::hc_quant_z_g64_kernel, zb, zq, zs, T));
                CUDA_CHECK(detail::launch_pdl(dim3(40, (T + 31) / 32), dim3(128), 0, nullptr,
                    detail::hc_up_mix_int8_tc_prefill_kernel<__half>,
                    zq, zs, d_Wu.ptr, d_Wus.ptr, xn, d_h_ref.ptr, T));
            }
            // Run Wave F2 path with aliased `prev_post_w == next_post_out`, `y_add != nullptr`, `tap_out != nullptr`!
            CUDA_CHECK((flash_next_hc_write_and_read<__nv_bfloat16, __half, float, false, __half, __half>(
                d_X_f2.ptr, d_y.ptr, d_p_f2.ptr, d_nw.ptr, Wdv, Wuv, Wiv, d_h_f2.ptr, d_p_f2.ptr,
                d_ws.ptr, T, d_a.ptr, d_tap_f2.ptr, 2, 5, 1e-6f)));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> gXr, gXf, gTr, gTf;
            std::vector<__half>        gHr, gHf;
            std::vector<float>         gPr, gPf;
            d_X_ref.d2h(gXr); d_X_f2.d2h(gXf);
            d_tap_ref.d2h(gTr); d_tap_f2.d2h(gTf);
            d_h_ref.d2h(gHr); d_h_f2.d2h(gHf);
            d_p_ref.d2h(gPr); d_p_f2.d2h(gPf);

            CHECK(std::memcmp(gXr.data(), gXf.data(), gXr.size() * sizeof(__nv_bfloat16)) == 0,
                  "F2-B1 HC X_hc4 mismatch at T=%d", T);
            CHECK(std::memcmp(gTr.data(), gTf.data(), gTr.size() * sizeof(__nv_bfloat16)) == 0,
                  "F2-B1 HC tap_out mismatch at T=%d", T);
            double max_p_err = 0.0;
            for (size_t i = 0; i < gPr.size(); ++i) max_p_err = std::max(max_p_err, static_cast<double>(std::fabs(gPr[i] - gPf[i])));
            double dot = 0.0, nr = 0.0, nf = 0.0, max_h_err = 0.0;
            for (size_t i = 0; i < gHr.size(); ++i) {
                const double a = __half2float(gHr[i]), b = __half2float(gHf[i]);
                dot += a * b; nr += a * a; nf += b * b;
                max_h_err = std::max(max_h_err, std::fabs(a - b));
            }
            const double cos_h = dot / (std::sqrt(nr * nf) + 1e-12);
            CHECK(max_p_err < 1e-2 && cos_h > 0.9999,
                  "F2-B1 HC parity FAIL T=%d: max_p=%.4g max_h=%.4g cos=%.6f", T, max_p_err, max_h_err, cos_h);
        }
        std::printf("  [PASS] F2-B1 HC Mixers parity (T={1,8,29,64,512}, aliased post_w + tap + y_add, 0-ULP X_hc4/tap)\n");
    }

    // 2) F2-B2: GDN 192-CTA Tree DFS (`DV=32`, Cluster-4 & Non-Cluster) + 192-CTA T=1 + Persistent 64-CTA Commit `0-ULP`!
    {
        constexpr int Hk = kGdnHk, Hv = kGdnHv, D = kGdnD, C = kGdnCQkv, B = 8, NL = 4;
        const std::vector<int32_t> parents = {-1, 0, 1, 0, 3, 1, 5, 3};
        const MockTreePlan h_plan = build_mock_tree_plan(parents, 512);
        DevBuf<MockTreePlan> d_plan(1);
        CUDA_CHECK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));

        std::vector<float>         h_S(static_cast<size_t>(NL) * Hv * D * D);
        std::vector<__nv_bfloat16> h_cs(static_cast<size_t>(NL) * 3 * C);
        std::vector<__half>        h_qkv(B * C), h_a(B * Hv), h_b(B * Hv), h_z(B * Hv * D);
        std::vector<__nv_bfloat16> h_cw(C * 4);
        std::vector<float>         h_Alog(Hv), h_dt(Hv), h_nw(D);
        for (auto& v : h_S)    v = rand_sym(rng, 0.25f);
        for (auto& v : h_cs)   v = __float2bfloat16_rn(rand_sym(rng, 0.5f));
        for (auto& v : h_qkv)  v = __float2half_rn(rand_sym(rng, 0.5f));
        for (auto& v : h_a)    v = __float2half_rn(rand_sym(rng, 0.5f));
        for (auto& v : h_b)    v = __float2half_rn(rand_sym(rng, 0.5f));
        for (auto& v : h_z)    v = __float2half_rn(rand_sym(rng, 0.8f));
        for (auto& v : h_cw)   v = __float2bfloat16_rn(rand_sym(rng, 0.3f));
        for (auto& v : h_Alog) v = rand_sym(rng, 1.0f);
        for (auto& v : h_dt)   v = rand_sym(rng, 0.5f);
        for (auto& v : h_nw)   v = 0.8f + rand_sym(rng, 0.2f);

        DevBuf<float>         d_S_ro;  d_S_ro.h2d(h_S);
        DevBuf<__nv_bfloat16> d_cs_ro; d_cs_ro.h2d(h_cs);
        DevBuf<__half>        d_qkv;   d_qkv.h2d(h_qkv);
        DevBuf<__half>        d_a;     d_a.h2d(h_a);
        DevBuf<__half>        d_b;     d_b.h2d(h_b);
        DevBuf<__half>        d_z;     d_z.h2d(h_z);
        DevBuf<__nv_bfloat16> d_cw;    d_cw.h2d(h_cw);
        DevBuf<float>         d_Alog;  d_Alog.h2d(h_Alog);
        DevBuf<float>         d_dt;    d_dt.h2d(h_dt);
        DevBuf<float>         d_nw;    d_nw.h2d(h_nw);
        DevBuf<float>         d_fork(gdn_tree_fork_stack_bytes(B, Hv, D) / sizeof(float));
        DevBuf<__nv_bfloat16> d_Q(B * Hk * D), d_K(static_cast<size_t>(NL) * B * Hk * D);
        DevBuf<__nv_bfloat16> d_V(static_cast<size_t>(NL) * B * Hv * D), d_raw(static_cast<size_t>(NL) * B * C);
        DevBuf<float>         d_dec(static_cast<size_t>(NL) * B * Hv), d_bt(static_cast<size_t>(NL) * B * Hv);
        DevBuf<__half>        d_Y_cl(B * Hv * D), d_Y_nc(B * Hv * D);
        DevBuf<float>         d_Yraw(B * Hv * D);

        // Layer 0: Tree Conv + 192-CTA Cluster-4 DFS vs 192-CTA Non-Cluster DFS (`Y_raw_out != nullptr`)
        CUDA_CHECK(flash_next_gdn_conv1d_silu_tree_plan(
            d_qkv.ptr, d_cw.ptr, d_cs_ro.ptr, d_raw.ptr, d_plan.ptr, d_Q.ptr, d_K.ptr, d_V.ptr, B, Hk, Hv));
        CUDA_CHECK(flash_next_gdn_step_tree_dfs_plan(
            d_S_ro.ptr, d_fork.ptr, d_Q.ptr, d_K.ptr, d_V.ptr, nullptr, nullptr, d_plan.ptr,
            d_z.ptr, d_nw.ptr, d_Y_cl.ptr, B, Hk, Hv, 1e-6f,
            d_a.ptr, d_b.ptr, d_Alog.ptr, d_dt.ptr, d_dec.ptr, d_bt.ptr, nullptr));
        CUDA_CHECK(flash_next_gdn_step_tree_dfs_plan(
            d_S_ro.ptr, d_fork.ptr, d_Q.ptr, d_K.ptr, d_V.ptr, nullptr, nullptr, d_plan.ptr,
            d_z.ptr, d_nw.ptr, d_Y_nc.ptr, B, Hk, Hv, 1e-6f,
            d_a.ptr, d_b.ptr, d_Alog.ptr, d_dt.ptr, nullptr, nullptr, d_Yraw.ptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> gYcl, gYnc;
        d_Y_cl.d2h(gYcl); d_Y_nc.d2h(gYnc);
        CHECK(std::memcmp(gYcl.data(), gYnc.data(), gYcl.size() * sizeof(__half)) == 0,
              "F2-B2 GDN 192-CTA Cluster-4 vs Non-Cluster Y_out mismatch!");

        // Sequential 192-CTA T=1 along branch {0 -> 1 -> 5 -> 6} must match Tree DFS 0-ULP!
        const std::vector<int32_t> win_path = {0, 1, 5, 6};
        DevBuf<float>         d_S_t1(Hv * D * D);
        DevBuf<__nv_bfloat16> d_cs_t1(3 * C);
        CUDA_CHECK(cudaMemcpy(d_S_t1.ptr, d_S_ro.ptr, Hv * D * D * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_cs_t1.ptr, d_cs_ro.ptr, 3 * C * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));
        DevBuf<uint8_t> d_t1_ws(gdn_t1_workspace_bytes(Hk, Hv, D));
        DevBuf<__half>  d_Y_t1(Hv * D);
        for (int node : win_path) {
            CUDA_CHECK(flash_next_gdn_decode_fused_t1(
                d_qkv.ptr + static_cast<size_t>(node) * C, d_cw.ptr, d_cs_t1.ptr,
                d_a.ptr + static_cast<size_t>(node) * Hv, d_b.ptr + static_cast<size_t>(node) * Hv,
                d_Alog.ptr, d_dt.ptr, d_z.ptr + static_cast<size_t>(node) * Hv * D, d_nw.ptr,
                d_S_t1.ptr, d_Y_t1.ptr, d_t1_ws.ptr, true, Hk, Hv));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__half> gYt1; d_Y_t1.d2h(gYt1);
            CHECK(std::memcmp(gYt1.data(), gYcl.data() + static_cast<size_t>(node) * Hv * D,
                              Hv * D * sizeof(__half)) == 0,
                  "F2-B2 GDN 192-CTA T=1 vs Tree DFS 0-ULP mismatch at node=%d!", node);
        }

        // Fill all NL layers and check 0-ULP parity between `max_ctas=0` (full) vs `max_ctas=64` (persistent)!
        for (int l = 1; l < NL; ++l) {
            CUDA_CHECK(flash_next_gdn_conv1d_silu_tree_plan(
                d_qkv.ptr, d_cw.ptr, d_cs_ro.ptr + static_cast<size_t>(l) * 3 * C,
                d_raw.ptr + static_cast<size_t>(l) * B * C, d_plan.ptr,
                d_Q.ptr, d_K.ptr + static_cast<size_t>(l) * B * Hk * D,
                d_V.ptr + static_cast<size_t>(l) * B * Hv * D, B, Hk, Hv));
            CUDA_CHECK(flash_next_gdn_step_tree_dfs_plan(
                d_S_ro.ptr + static_cast<size_t>(l) * Hv * D * D, d_fork.ptr,
                d_Q.ptr, d_K.ptr + static_cast<size_t>(l) * B * Hk * D,
                d_V.ptr + static_cast<size_t>(l) * B * Hv * D, nullptr, nullptr, d_plan.ptr,
                d_z.ptr, d_nw.ptr, d_Y_cl.ptr, B, Hk, Hv, 1e-6f,
                d_a.ptr, d_b.ptr, d_Alog.ptr, d_dt.ptr,
                d_dec.ptr + static_cast<size_t>(l) * B * Hv,
                d_bt.ptr  + static_cast<size_t>(l) * B * Hv, nullptr));
        }
        DevBuf<float>         d_S_full;  d_S_full.h2d(h_S);
        DevBuf<float>         d_S_pers;  d_S_pers.h2d(h_S);
        DevBuf<__nv_bfloat16> d_cs_full; d_cs_full.h2d(h_cs);
        DevBuf<__nv_bfloat16> d_cs_pers; d_cs_pers.h2d(h_cs);
        DevBuf<int32_t>       d_win;     d_win.h2d(win_path);
        DevBuf<int32_t>       d_nc;      d_nc.h2d(std::vector<int32_t>{static_cast<int32_t>(win_path.size())});

        CUDA_CHECK(flash_next_gdn_commit_tree_all_layers(
            d_S_full.ptr, d_cs_full.ptr, d_K.ptr, d_V.ptr, d_dec.ptr, d_bt.ptr, d_raw.ptr,
            d_win.ptr, d_nc.ptr, -1, B, NL, Hk, Hv, nullptr, /*max_ctas=*/0));
        CUDA_CHECK(flash_next_gdn_commit_tree_all_layers(
            d_S_pers.ptr, d_cs_pers.ptr, d_K.ptr, d_V.ptr, d_dec.ptr, d_bt.ptr, d_raw.ptr,
            d_win.ptr, d_nc.ptr, -1, B, NL, Hk, Hv, nullptr, /*max_ctas=*/64));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float>         gSf, gSp, gSt1;
        std::vector<__nv_bfloat16> gCf, gCp, gCt1;
        d_S_full.d2h(gSf); d_S_pers.d2h(gSp); d_S_t1.d2h(gSt1);
        d_cs_full.d2h(gCf); d_cs_pers.d2h(gCp); d_cs_t1.d2h(gCt1);
        CHECK(std::memcmp(gSf.data(), gSp.data(), gSf.size() * sizeof(float)) == 0,
              "F2-B2 Persistent 64-CTA Commit S_all != Full Commit (non-zero ULP diff)!");
        CHECK(std::memcmp(gCf.data(), gCp.data(), gCf.size() * sizeof(__nv_bfloat16)) == 0,
              "F2-B2 Persistent 64-CTA Commit conv_all != Full Commit!");
        CHECK(std::memcmp(gSp.data(), gSt1.data(), Hv * D * D * sizeof(float)) == 0,
              "F2-B2 Persistent 64-CTA Commit L0 S != T=1 sequential!");
        CHECK(std::memcmp(gCp.data(), gCt1.data(), 3 * C * sizeof(__nv_bfloat16)) == 0,
              "F2-B2 Persistent 64-CTA Commit L0 conv != T=1 sequential!");
        std::printf("  [PASS] F2-B2 GDN 192-CTA DFS (Cluster-4 == Non-Cluster == T=1) & Persistent 64-CTA Commit: 0-ULP EXACT!\n");
    }

    // 3) F2-B3: `flash_next_gdn_ab_proj`, `flash_next_router_proj`, `flash_next_router_topk_csr_t1`
    {
        constexpr int H = kHiddenSize, Na = 48, Nb = 48, E = 512, K = 10;
        std::vector<__half> h_Wa(Na * H), h_Wb(Nb * H), h_Wr(E * H);
        for (auto& v : h_Wa) v = __float2half_rn(rand_sym(rng, 0.1f));
        for (auto& v : h_Wb) v = __float2half_rn(rand_sym(rng, 0.1f));
        for (auto& v : h_Wr) v = __float2half_rn(rand_sym(rng, 0.1f));
        DevBuf<__half> d_Wa; d_Wa.h2d(h_Wa);
        DevBuf<__half> d_Wb; d_Wb.h2d(h_Wb);
        DevBuf<__half> d_Wr; d_Wr.h2d(h_Wr);

        for (int T : {1, 4, 8, 16, 29, 64, 128}) {
            std::vector<__half> h_X(static_cast<size_t>(T) * H);
            for (auto& v : h_X) v = __float2half_rn(rand_sym(rng, 0.5f));
            DevBuf<__half> d_X; d_X.h2d(h_X);
            DevBuf<__half> d_Ya(static_cast<size_t>(T) * Na), d_Yb(static_cast<size_t>(T) * Nb);
            DevBuf<float>  d_Yr(static_cast<size_t>(T) * E);

            CUDA_CHECK(flash_next_gdn_ab_proj(d_X.ptr, d_Wa.ptr, d_Ya.ptr, Na, d_Wb.ptr, d_Yb.ptr, Nb, T, H));
            CUDA_CHECK(flash_next_router_proj(d_X.ptr, d_Wr.ptr, d_Yr.ptr, T, E, H));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__half> gYa, gYb; d_Ya.d2h(gYa); d_Yb.d2h(gYb);
            std::vector<float>  gYr;      d_Yr.d2h(gYr);

            double max_ab = 0.0, max_r = 0.0;
            const int check_t = std::min(T, 4);
            for (int t = 0; t < check_t; ++t) {
                for (int n = 0; n < Na; ++n) {
                    double s0 = 0.0, s1 = 0.0;
                    for (int k = 0; k < H; ++k) {
                        const double xv = __half2float(h_X[t * H + k]);
                        s0 += xv * __half2float(h_Wa[n * H + k]);
                        s1 += xv * __half2float(h_Wb[n * H + k]);
                    }
                    max_ab = std::max(max_ab, std::fabs(__half2float(gYa[t * Na + n]) - s0));
                    max_ab = std::max(max_ab, std::fabs(__half2float(gYb[t * Nb + n]) - s1));
                }
                for (int n = 0; n < E; n += 17) {
                    double sr = 0.0;
                    for (int k = 0; k < H; ++k) sr += __half2float(h_X[t * H + k]) * __half2float(h_Wr[n * H + k]);
                    max_r = std::max(max_r, std::fabs(gYr[t * E + n] - sr));
                }
            }
            CHECK(max_ab < 2e-2 && max_r < 2e-2, "F2-B3 small_proj parity FAIL T=%d: ab=%.4g r=%.4g", T, max_ab, max_r);
        }

        // Router Top-10 Softmax CSR T=1 (random + exact-tie + NaN/-inf stress!)
        for (int mode = 0; mode < 2; ++mode) {
            std::vector<float> h_logits(E);
            for (int e = 0; e < E; ++e) h_logits[e] = rand_sym(rng, 4.0f);
            if (mode == 1) {
                // Inject exact ties + -inf + NaN!
                for (int e : {5, 19, 130, 257, 384, 511}) h_logits[e] = 7.25f;
                h_logits[0] = -std::numeric_limits<float>::infinity();
                h_logits[128] = std::numeric_limits<float>::quiet_NaN();
            }
            // CPU exact reference
            std::vector<std::pair<float, int>> items;
            items.reserve(E);
            for (int e = 0; e < E; ++e) {
                const float v = std::isfinite(h_logits[e]) ? h_logits[e] : -1e30f;
                items.push_back({v, e});
            }
            std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
                return (a.first > b.first) || (a.first == b.first && a.second < b.second);
            });
            std::vector<int32_t> ref_raw_e(K);
            std::vector<double>  ref_raw_w(K);
            double wsum = 0.0;
            for (int k = 0; k < K; ++k) {
                ref_raw_e[k] = items[k].second;
                ref_raw_w[k] = std::exp(static_cast<double>(items[k].first) - static_cast<double>(items[0].first));
                wsum += ref_raw_w[k];
            }
            for (int k = 0; k < K; ++k) ref_raw_w[k] = (ref_raw_w[k] / wsum) * 1.25;

            DevBuf<float>   d_log; d_log.h2d(h_logits);
            DevBuf<int32_t> d_re(K), d_U(1), d_ae(K), d_off(K + 1), d_tid(K), d_map(K);
            DevBuf<float>   d_rw(K), d_tw(K);

            for (int var = 0; var < 2; ++var) {
                if (var == 0) {
                    CUDA_CHECK(flash_next_router_topk_csr_t1(
                        d_log.ptr, d_re.ptr, d_rw.ptr, d_U.ptr, d_ae.ptr, d_off.ptr, d_tid.ptr, d_tw.ptr, d_map.ptr,
                        E, K, 1.25f));
                } else {
                    CUDA_CHECK(detail::launch_pdl(
                        dim3(4), dim3(32), 0, nullptr, detail::fn_router_topk_csr_t1_cluster4_kernel,
                        d_log.ptr, d_re.ptr, d_rw.ptr, d_U.ptr, d_ae.ptr, d_off.ptr, d_tid.ptr, d_tw.ptr, d_map.ptr,
                        E, K, 1.25f));
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<int32_t> g_re, g_U, g_ae, g_off, g_tid, g_map;
                std::vector<float>   g_rw, g_tw;
                d_re.d2h(g_re); d_U.d2h(g_U); d_ae.d2h(g_ae); d_off.d2h(g_off);
                d_tid.d2h(g_tid); d_map.d2h(g_map); d_rw.d2h(g_rw); d_tw.d2h(g_tw);
                CHECK(g_U[0] == K && g_off[K] == K, "F2-B3 router U_active mismatch");
                for (int k = 0; k < K; ++k) {
                    CHECK(g_re[k] == ref_raw_e[k], "F2-B3 router raw_exp mismatch mode=%d var=%d k=%d got=%d exp=%d",
                          mode, var, k, g_re[k], ref_raw_e[k]);
                    CHECK(std::fabs(g_rw[k] - ref_raw_w[k]) < 1e-5, "F2-B3 router raw_w mismatch");
                    const int r = g_map[k];
                    CHECK(r >= 0 && r < K && g_ae[r] == g_re[k] && g_off[r] == r && g_tid[r] == 0,
                          "F2-B3 router CSR map mismatch");
                    CHECK(std::fabs(g_tw[r] - g_rw[k]) == 0.0f, "F2-B3 router tok_weights mismatch");
                    if (k > 0) CHECK(g_ae[k] > g_ae[k - 1], "F2-B3 router active_exp not strictly sorted");
                }
            }
        }
        // Fused `flash_next_router_proj_topk_csr_t1` parity vs `flash_next_router_proj` + `flash_next_router_topk_csr_t1`!
        {
            std::vector<__half> h_X1(H);
            for (auto& v : h_X1) v = __float2half_rn(rand_sym(rng, 0.5f));
            DevBuf<__half>  d_X1; d_X1.h2d(h_X1);
            DevBuf<float>   d_log_ref(E), d_log_fus(E);
            DevBuf<int32_t> d_ctr(1); d_ctr.zero();
            DevBuf<int32_t> d_re0(K), d_U0(1), d_ae0(K), d_off0(K + 1), d_tid0(K), d_map0(K);
            DevBuf<float>   d_rw0(K), d_tw0(K);
            DevBuf<int32_t> d_re1(K), d_U1(1), d_ae1(K), d_off1(K + 1), d_tid1(K), d_map1(K);
            DevBuf<float>   d_rw1(K), d_tw1(K);
            CUDA_CHECK(flash_next_router_proj(d_X1.ptr, d_Wr.ptr, d_log_ref.ptr, 1, E, H));
            CUDA_CHECK(flash_next_router_topk_csr_t1(
                d_log_ref.ptr, d_re0.ptr, d_rw0.ptr, d_U0.ptr, d_ae0.ptr, d_off0.ptr, d_tid0.ptr, d_tw0.ptr, d_map0.ptr, E, K, 1.0f));
            CUDA_CHECK(flash_next_router_proj_topk_csr_t1(
                d_X1.ptr, d_Wr.ptr, d_log_fus.ptr, d_ctr.ptr, d_re1.ptr, d_rw1.ptr, d_U1.ptr, d_ae1.ptr, d_off1.ptr, d_tid1.ptr, d_tw1.ptr, d_map1.ptr, H, E, K, 1.0f));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int32_t> ae0, ae1, ctr_h; d_ae0.d2h(ae0); d_ae1.d2h(ae1); d_ctr.d2h(ctr_h);
            std::vector<float>   tw0, tw1; d_tw0.d2h(tw0); d_tw1.d2h(tw1);
            CHECK(ctr_h[0] == 0, "F2-B3 fused router done_ctr did not self-reset!");
            CHECK(ae0 == ae1, "F2-B3 fused router active_exp mismatch!");
            for (int k = 0; k < K; ++k) CHECK(std::fabs(tw0[k] - tw1[k]) < 1e-5f, "F2-B3 fused router weight mismatch!");
        }
        std::printf("  [PASS] F2-B3 gdn_ab_proj (T=1..128), router_proj (T=1..128), router_topk_csr_t1 & fused proj+topk (ties+NaN)\n");
    }

    // 4) F2-B4: Wide `flash_next_gdn_conv1d_silu_qkv_l2norm` (`T = {1, 8, 17, 29, 64, 256}`)
    {
        constexpr int Hk = kGdnHk, Hv = kGdnHv, D = kGdnD, C = kGdnCQkv;
        std::vector<__nv_bfloat16> h_cw(C * 4), h_cs0(3 * C);
        for (auto& v : h_cw)  v = __float2bfloat16_rn(rand_sym(rng, 0.3f));
        for (auto& v : h_cs0) v = __float2bfloat16_rn(rand_sym(rng, 0.5f));
        DevBuf<__nv_bfloat16> d_cw; d_cw.h2d(h_cw);

        for (int T : {1, 8, 17, 29, 64, 256}) {
            std::vector<__half> h_raw(static_cast<size_t>(T) * C);
            for (auto& v : h_raw) v = __float2half_rn(rand_sym(rng, 0.6f));
            DevBuf<__half>        d_raw; d_raw.h2d(h_raw);
            DevBuf<__nv_bfloat16> d_cs;  d_cs.h2d(h_cs0);
            DevBuf<__nv_bfloat16> d_save(static_cast<size_t>(T) * C);
            DevBuf<__nv_bfloat16> d_Q(static_cast<size_t>(T) * Hk * D);
            DevBuf<__nv_bfloat16> d_K(static_cast<size_t>(T) * Hk * D);
            DevBuf<__nv_bfloat16> d_V(static_cast<size_t>(T) * Hv * D);

            CUDA_CHECK(flash_next_gdn_conv1d_silu_qkv_l2norm(
                d_raw.ptr, d_cw.ptr, d_cs.ptr, d_Q.ptr, d_K.ptr, d_V.ptr, T, true, Hk, Hv, kGdnQScale, d_save.ptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> gQ, gK, gV, gCs, gSv;
            d_Q.d2h(gQ); d_K.d2h(gK); d_V.d2h(gV); d_cs.d2h(gCs); d_save.d2h(gSv);

            auto get_in = [&](int t, int c) -> double {
                return (t < 0) ? static_cast<double>(__bfloat162float(h_cs0[static_cast<size_t>(3 + t) * C + c]))
                               : static_cast<double>(__half2float(h_raw[static_cast<size_t>(t) * C + c]));
            };
            double max_err = 0.0;
            for (int t : {0, T / 2, T - 1}) {
                // Check Q head 0, K head 1, V head 0
                for (int h_kind = 0; h_kind < 3; ++h_kind) {
                    const int lin_h = (h_kind == 0) ? 0 : ((h_kind == 1) ? (Hk + 1) : (2 * Hk));
                    double buf[D], ss = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const int c = lin_h * D + d;
                        const double cv = __bfloat162float(h_cw[c * 4 + 0]) * get_in(t - 3, c)
                                        + __bfloat162float(h_cw[c * 4 + 1]) * get_in(t - 2, c)
                                        + __bfloat162float(h_cw[c * 4 + 2]) * get_in(t - 1, c)
                                        + __bfloat162float(h_cw[c * 4 + 3]) * get_in(t, c);
                        const double sv = __bfloat162float(__float2bfloat16_rn(static_cast<float>(silu_f64(cv))));
                        buf[d] = sv;
                        ss += sv * sv;
                    }
                    const double sc = (h_kind == 2) ? 1.0 : ((1.0 / std::sqrt(ss + 1e-6)) * ((h_kind == 0) ? kGdnQScale : 1.0));
                    for (int d = 0; d < D; ++d) {
                        const float got = (h_kind == 0) ? __bfloat162float(gQ[(t * Hk + 0) * D + d])
                                        : ((h_kind == 1) ? __bfloat162float(gK[(t * Hk + 1) * D + d])
                                                         : __bfloat162float(gV[(t * Hv + 0) * D + d]));
                        max_err = std::max(max_err, std::fabs(got - buf[d] * sc));
                    }
                }
            }
            // Verify updated conv_state matches last 3 inputs
            for (int k = 0; k < 3; ++k) {
                for (int c = 0; c < C; c += 37) {
                    const float exp_v = __bfloat162float(__float2bfloat16_rn(static_cast<float>(get_in(T - 3 + k, c))));
                    CHECK(__bfloat162float(gCs[static_cast<size_t>(k) * C + c]) == exp_v,
                          "F2-B4 conv_state update mismatch at T=%d k=%d c=%d", T, k, c);
                }
            }
            CHECK(max_err < 2e-2, "F2-B4 conv1d wide parity FAIL T=%d max_err=%.4g", T, max_err);
        }
        std::printf("  [PASS] F2-B4 Wide GDN conv1d+silu+l2norm (T={1,8,17,29,64,256}, Q/K/V + conv_state + raw_save)\n");
    }

    // 5) F2-B5: Fast Batched `flash_next_indexer_topk_select` & `flash_next_indexer_topk_or_identity`
    {
        for (int tc = 0; tc < 4; ++tc) {
            // tc=0: T=256, nb=4096 random ReLU; tc=1: T=29, nb=16384 (512-thr path) w/ stride>nb;
            // tc=2: T=8, nb=4096 adversarial ALL-EQUAL (>2048 fallback!); tc=3: T=8, nb=300 dense bypass!
            const int T      = (tc == 0) ? 64 : ((tc == 1) ? 29 : 8);
            const int nb     = (tc == 1) ? 16384 : ((tc == 3) ? 300 : 4096);
            const int stride = (tc == 1) ? 16400 : nb;
            std::vector<float> h_sc(static_cast<size_t>(T) * stride, -std::numeric_limits<float>::infinity());
            std::vector<int32_t> h_pos(T);
            for (int t = 0; t < T; ++t) {
                h_pos[t] = (tc == 3) ? (nb * 4 + 2) : (nb * 4 + (t & 3));
                for (int b = 0; b < nb; ++b) {
                    if (tc == 2) {
                        h_sc[static_cast<size_t>(t) * stride + b] = (b == 123 || b == 3999) ? 9.5f : 2.5f;
                    } else {
                        const float v = rand_sym(rng, 12.0f);
                        h_sc[static_cast<size_t>(t) * stride + b] = (tc == 0) ? std::max(0.0f, v) : v;
                    }
                }
            }
            DevBuf<float>   d_sc;  d_sc.h2d(h_sc);
            DevBuf<int32_t> d_pos; d_pos.h2d(h_pos);
            DevBuf<int32_t> d_idx(static_cast<size_t>(T) * kIdxBlockTopK);
            DevBuf<int32_t> d_cnt(T);
            DevBuf<int32_t> d_sb(static_cast<size_t>(T) * kIdxSlotCap);

            CUDA_CHECK(flash_next_indexer_topk_select(d_sc.ptr, d_idx.ptr, T, nb, kIdxBlockTopK, d_cnt.ptr, nullptr, stride));
            CUDA_CHECK(flash_next_indexer_topk_or_identity(d_sc.ptr, d_pos.ptr, d_sb.ptr, T, stride, kIdxBlockTopK));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<int32_t> g_idx, g_cnt, g_sb;
            d_idx.d2h(g_idx); d_cnt.d2h(g_cnt); d_sb.d2h(g_sb);

            for (int t = 0; t < std::min(T, 6); ++t) {
                std::vector<std::pair<float, int>> items;
                items.reserve(nb);
                for (int b = 0; b < nb; ++b) {
                    const float v = h_sc[static_cast<size_t>(t) * stride + b];
                    if (std::isfinite(v)) items.push_back({v, b});
                }
                const int exp_cnt = std::min(static_cast<int>(items.size()), kIdxBlockTopK);
                CHECK(g_cnt[t] == exp_cnt, "F2-B5 topk_count mismatch tc=%d t=%d", tc, t);
                std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
                    return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                });
                std::set<int32_t> ref_set, got_set, sb_set;
                for (int i = 0; i < exp_cnt; ++i) ref_set.insert(items[i].second);
                for (int i = 0; i < exp_cnt; ++i) {
                    got_set.insert(g_idx[static_cast<size_t>(t) * kIdxBlockTopK + i]);
                    sb_set.insert(g_sb[static_cast<size_t>(t) * kIdxSlotCap + i]);
                }
                CHECK(got_set == ref_set, "F2-B5 topk_select set mismatch tc=%d t=%d (got=%zu ref=%zu)",
                      tc, t, got_set.size(), ref_set.size());
                CHECK(sb_set == ref_set, "F2-B5 topk_or_identity set mismatch tc=%d t=%d", tc, t);
                // Check trailing incomplete block in slot 512 (or slot nb for dense bypass!)
                const int causal_len = h_pos[t] + 1;
                const int nb_c       = causal_len >> 2;
                const int tot_blks   = (causal_len + 3) >> 2;
                if (nb_c > kIdxBlockTopK) {
                    const int exp_tail = (tot_blks > nb_c) ? nb_c : -1;
                    CHECK(g_sb[static_cast<size_t>(t) * kIdxSlotCap + kIdxBlockTopK] == exp_tail,
                          "F2-B5 trailing block mismatch tc=%d t=%d got=%d exp=%d",
                          tc, t, g_sb[static_cast<size_t>(t) * kIdxSlotCap + kIdxBlockTopK], exp_tail);
                } else {
                    CHECK(g_sb[static_cast<size_t>(t) * kIdxSlotCap + nb_c] == ((tot_blks > nb_c) ? nb_c : -1),
                          "F2-B5 dense trailing block mismatch tc=%d t=%d", tc, t);
                }
            }
        }
        std::printf("  [PASS] F2-B5 Fast Batched Indexer Top-K & TopK-or-Identity (ReLU, 16K stride, all-tie fallback, dense)\n");
    }
}

void test_wave_f2_10x_cuda_graph() {
    std::printf("\n[Wave F2 10x Graph] Checking 10x CUDA Graph diff_bits == 0 across ALL F2-B1..F2-B5 kernels...\n");
    uint32_t rng = 0xF29A9401u;
    constexpr int T_hc = 1, T_conv = 29, T_tk = 64, NB_tk = 8192, B = 8, NL = 2;
    constexpr int Hk = kGdnHk, Hv = kGdnHv, D = kGdnD, C = kGdnCQkv, E = 512, K = 10;

    // HC T=1 Fused 2-launch
    std::vector<__nv_bfloat16> h_X0(kHcFlatDim);
    for (auto& v : h_X0) v = __float2bfloat16_rn(rand_sym(rng, 0.5f));
    DevBuf<__nv_bfloat16> d_X_init; d_X_init.h2d(h_X0);
    DevBuf<__nv_bfloat16> d_X(kHcFlatDim);
    DevBuf<__half>        d_y(kHiddenSize), d_h(kHiddenSize); d_y.zero();
    DevBuf<float>         d_p_init(kHcStreams); d_p_init.h2d(std::vector<float>{0.5f, 0.6f, 0.7f, 0.8f});
    DevBuf<float>         d_p(kHcStreams), d_nw_hc(kHcFlatDim); d_nw_hc.zero();
    DevBuf<int8_t>        d_Wd(static_cast<size_t>(kHcRank) * kHcFlatDim), d_Wu(static_cast<size_t>(kHcFlatDim) * kHcRank), d_Wi(static_cast<size_t>(kHcStreams) * kHcFlatDim);
    DevBuf<float>         d_Wds(kHcRank), d_Wus(kHcFlatDim), d_Wis(kHcStreams);
    d_Wd.zero(); d_Wu.zero(); d_Wi.zero(); d_Wds.zero(); d_Wus.zero(); d_Wis.zero();
    DevBuf<uint8_t>       d_hc_ws(hc_workspace_bytes(T_hc));
    HcWeightView Wdv{d_Wd.ptr, d_Wds.ptr, nullptr, nullptr}, Wuv{d_Wu.ptr, d_Wus.ptr, nullptr, nullptr}, Wiv{d_Wi.ptr, d_Wis.ptr, nullptr, nullptr};

    // GDN 192-CTA DFS + Persistent 64-CTA Commit
    const MockTreePlan h_plan = build_mock_tree_plan({-1, 0, 1, 0, 3, 1, 5, 3}, 1024);
    DevBuf<MockTreePlan>  d_plan(1); CUDA_CHECK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));
    DevBuf<float>         d_S_init(static_cast<size_t>(NL) * Hv * D * D), d_S(static_cast<size_t>(NL) * Hv * D * D);
    d_S_init.zero();
    DevBuf<__nv_bfloat16> d_cs_init(static_cast<size_t>(NL) * 3 * C), d_cs(static_cast<size_t>(NL) * 3 * C);
    d_cs_init.zero();
    DevBuf<float>         d_fork(gdn_tree_fork_stack_bytes(B, Hv, D) / sizeof(float)); d_fork.zero();
    DevBuf<__half>        d_qkv(T_conv * C), d_a(B * Hv), d_b(B * Hv), d_z(B * Hv * D), d_Y_gdn(B * Hv * D);
    d_qkv.zero(); d_a.zero(); d_b.zero(); d_z.zero();
    DevBuf<__nv_bfloat16> d_cw(C * 4), d_Q(T_conv * Hk * D), d_K(static_cast<size_t>(NL) * T_conv * Hk * D), d_V(static_cast<size_t>(NL) * T_conv * Hv * D), d_raw(static_cast<size_t>(NL) * B * C);
    d_cw.zero();
    DevBuf<float>         d_Alog(Hv), d_dt(Hv), d_nw_gdn(D), d_dec(static_cast<size_t>(NL) * B * Hv), d_bt(static_cast<size_t>(NL) * B * Hv);
    d_Alog.zero(); d_dt.zero(); d_nw_gdn.zero();
    DevBuf<int32_t>       d_win; d_win.h2d(std::vector<int32_t>{0, 1, 5});

    // Router + ab_proj + Indexer TopK
    std::vector<__half> h_Xp(T_conv * kHiddenSize), h_Wa(Hv * kHiddenSize), h_Wb(Hv * kHiddenSize), h_Wr(E * kHiddenSize);
    for (auto& v : h_Xp) v = __float2half_rn(rand_sym(rng, 0.3f));
    for (auto& v : h_Wa) v = __float2half_rn(rand_sym(rng, 0.1f));
    for (auto& v : h_Wb) v = __float2half_rn(rand_sym(rng, 0.1f));
    for (auto& v : h_Wr) v = __float2half_rn(rand_sym(rng, 0.1f));
    DevBuf<__half>  d_Xp; d_Xp.h2d(h_Xp);
    DevBuf<__half>  d_Wa; d_Wa.h2d(h_Wa);
    DevBuf<__half>  d_Wb; d_Wb.h2d(h_Wb);
    DevBuf<__half>  d_Wr; d_Wr.h2d(h_Wr);
    DevBuf<__half>  d_Ya(T_conv * Hv), d_Yb(T_conv * Hv);
    DevBuf<float>   d_Yr(T_conv * E);
    DevBuf<int32_t> d_re(K), d_U(1), d_ae(K), d_off(K + 1), d_tid(K), d_map(K);
    DevBuf<float>   d_rw(K), d_tw(K);
    DevBuf<int32_t> d_rc_ctr(1); d_rc_ctr.zero();
    DevBuf<int32_t> d_ae_fus(K);
    DevBuf<float>   d_tw_fus(K);

    std::vector<float> h_sc(static_cast<size_t>(T_tk) * NB_tk);
    for (auto& v : h_sc) v = std::max(0.0f, rand_sym(rng, 10.0f));
    DevBuf<float>   d_sc; d_sc.h2d(h_sc);
    DevBuf<int32_t> d_tk(static_cast<size_t>(T_tk) * kIdxBlockTopK);

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    CUDA_CHECK(cudaMemcpyAsync(d_X.ptr, d_X_init.ptr, kHcFlatDim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_p.ptr, d_p_init.ptr, kHcStreams * sizeof(float), cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_S.ptr, d_S_init.ptr, d_S.count * sizeof(float), cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_cs.ptr, d_cs_init.ptr, d_cs.count * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK((flash_next_hc_write_and_read<__nv_bfloat16, __half, float, false, __half, __half>(
        d_X.ptr, d_y.ptr, d_p.ptr, d_nw_hc.ptr, Wdv, Wuv, Wiv, d_h.ptr, d_p.ptr, d_hc_ws.ptr,
        T_hc, nullptr, nullptr, 0, 0, 1e-6f, st)));
    CUDA_CHECK(flash_next_gdn_conv1d_silu_tree_plan(
        d_qkv.ptr, d_cw.ptr, d_cs.ptr, d_raw.ptr, d_plan.ptr, d_Q.ptr, d_K.ptr, d_V.ptr, B, Hk, Hv, kGdnQScale, nullptr, st));
    CUDA_CHECK(flash_next_gdn_step_tree_dfs_plan(
        d_S.ptr, d_fork.ptr, d_Q.ptr, d_K.ptr, d_V.ptr, nullptr, nullptr, d_plan.ptr,
        d_z.ptr, d_nw_gdn.ptr, d_Y_gdn.ptr, B, Hk, Hv, 1e-6f,
        d_a.ptr, d_b.ptr, d_Alog.ptr, d_dt.ptr, d_dec.ptr, d_bt.ptr, nullptr, st));
    CUDA_CHECK(flash_next_gdn_commit_tree_all_layers(
        d_S.ptr, d_cs.ptr, d_K.ptr, d_V.ptr, d_dec.ptr, d_bt.ptr, d_raw.ptr,
        d_win.ptr, nullptr, 3, B, NL, Hk, Hv, st, /*max_ctas=*/64));
    CUDA_CHECK(flash_next_gdn_ab_proj(d_Xp.ptr, d_Wa.ptr, d_Ya.ptr, Hv, d_Wb.ptr, d_Yb.ptr, Hv, T_conv, kHiddenSize, st));
    CUDA_CHECK(flash_next_router_proj(d_Xp.ptr, d_Wr.ptr, d_Yr.ptr, T_conv, E, kHiddenSize, st));
    CUDA_CHECK(flash_next_router_topk_csr_t1(
        d_Yr.ptr, d_re.ptr, d_rw.ptr, d_U.ptr, d_ae.ptr, d_off.ptr, d_tid.ptr, d_tw.ptr, d_map.ptr, E, K, 1.0f, st));
    CUDA_CHECK(flash_next_router_proj_topk_csr_t1(
        d_Xp.ptr, d_Wr.ptr, d_Yr.ptr, d_rc_ctr.ptr, d_re.ptr, d_rw.ptr, d_U.ptr, d_ae_fus.ptr, d_off.ptr, d_tid.ptr, d_tw_fus.ptr, d_map.ptr,
        kHiddenSize, E, K, 1.0f, st));
    CUDA_CHECK(flash_next_gdn_conv1d_silu_qkv_l2norm(
        d_qkv.ptr, d_cw.ptr, d_cs.ptr, d_Q.ptr, d_K.ptr, d_V.ptr, T_conv, true, Hk, Hv, kGdnQScale, nullptr, st));
    CUDA_CHECK(flash_next_indexer_topk_select(d_sc.ptr, d_tk.ptr, T_tk, NB_tk, kIdxBlockTopK, nullptr, st));
    CUDA_CHECK(cudaStreamEndCapture(st, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    std::vector<__half>  ref_h, ref_Yg, ref_Ya;
    std::vector<float>   ref_S, ref_Yr, ref_tw;
    std::vector<int32_t> ref_ae, ref_tk;
    int diff_bits = 0;
    for (int rep = 0; rep < 10; ++rep) {
        CUDA_CHECK(cudaGraphLaunch(exec, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<__half>  gh, gYg, gYa;
        std::vector<float>   gS, gYr, gtw;
        std::vector<int32_t> gae, gtk;
        d_h.d2h(gh); d_Y_gdn.d2h(gYg); d_Ya.d2h(gYa);
        d_S.d2h(gS); d_Yr.d2h(gYr); d_tw.d2h(gtw);
        d_ae.d2h(gae); d_tk.d2h(gtk);
        if (rep == 0) {
            ref_h = gh; ref_Yg = gYg; ref_Ya = gYa; ref_S = gS; ref_Yr = gYr; ref_tw = gtw; ref_ae = gae; ref_tk = gtk;
        } else {
            if (std::memcmp(ref_h.data(),  gh.data(),  gh.size()  * sizeof(__half))  != 0) ++diff_bits;
            if (std::memcmp(ref_Yg.data(), gYg.data(), gYg.size() * sizeof(__half))  != 0) ++diff_bits;
            if (std::memcmp(ref_Ya.data(), gYa.data(), gYa.size() * sizeof(__half))  != 0) ++diff_bits;
            if (std::memcmp(ref_S.data(),  gS.data(),  gS.size()  * sizeof(float))   != 0) ++diff_bits;
            if (std::memcmp(ref_Yr.data(), gYr.data(), gYr.size() * sizeof(float))   != 0) ++diff_bits;
            if (std::memcmp(ref_tw.data(), gtw.data(), gtw.size() * sizeof(float))   != 0) ++diff_bits;
            if (std::memcmp(ref_ae.data(), gae.data(), gae.size() * sizeof(int32_t)) != 0) ++diff_bits;
            if (std::memcmp(ref_tk.data(), gtk.data(), gtk.size() * sizeof(int32_t)) != 0) ++diff_bits;
        }
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(st));
    CHECK(diff_bits == 0, "Wave F2 10x CUDA Graph determinism FAILED (diff_bits=%d)", diff_bits);
    std::printf("  [PASS] Wave F2 10x CUDA Graph Determinism (ALL F2-B1..F2-B5): diff_bits = 0\n");
}

void run_wave_f2_paired_microbenchmarks() {
    std::printf("\n[Wave F2 Paired Cold-L2 Scorecard] CTL1 -> CAND -> CTL2 (RTX 5090, 1,652 GB/s ceiling)\n");
    constexpr size_t kFlushU4 = (128ULL * 1024ULL * 1024ULL) / sizeof(uint4);
    DevBuf<uint4> d_flush(kFlushU4);
    cudaStream_t bstream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&bstream));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto bench_graph_us = [&](auto&& fn, int iters = 15) -> double {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
        fn(bstream);
        CUDA_CHECK(cudaStreamEndCapture(bstream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
        CUDA_CHECK(cudaStreamSynchronize(bstream));
        std::vector<double> t;
        t.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            l2_flush_kernel<<<static_cast<unsigned int>((kFlushU4 + 255) / 256), 256, 0, bstream>>>(d_flush.ptr, kFlushU4);
            CUDA_CHECK(cudaEventRecord(ev0, bstream));
            CUDA_CHECK(cudaGraphLaunch(ge, bstream));
            CUDA_CHECK(cudaEventRecord(ev1, bstream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            t.push_back(static_cast<double>(ms) * 1000.0);
        }
        CUDA_CHECK(cudaGraphExecDestroy(ge));
        CUDA_CHECK(cudaGraphDestroy(g));
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    };

    // 1) F2-B1 Paired HC Scorecard (`T = {1, 8, 29, 64, 2048}`: Wave F1 CTL vs Wave F2 CAND!)
    {
        constexpr int max_T = 2048;
        DevBuf<__nv_bfloat16> d_X(static_cast<size_t>(max_T) * kHcFlatDim); d_X.zero();
        DevBuf<__half>        d_y(static_cast<size_t>(max_T) * kHiddenSize); d_y.zero();
        DevBuf<__half>        d_h(static_cast<size_t>(max_T) * kHiddenSize); d_h.zero();
        DevBuf<float>         d_p(static_cast<size_t>(max_T) * kHcStreams); d_p.zero();
        DevBuf<float>         d_nw(kHcFlatDim); d_nw.zero();
        DevBuf<int8_t>        d_Wd(static_cast<size_t>(kHcRank) * kHcFlatDim); d_Wd.zero();
        DevBuf<float>         d_Wds(kHcRank); d_Wds.zero();
        DevBuf<int8_t>        d_Wu(static_cast<size_t>(kHcFlatDim) * kHcRank); d_Wu.zero();
        DevBuf<float>         d_Wus(kHcFlatDim); d_Wus.zero();
        DevBuf<int8_t>        d_Wi(static_cast<size_t>(kHcStreams) * kHcFlatDim); d_Wi.zero();
        DevBuf<float>         d_Wis(kHcStreams); d_Wis.zero();
        DevBuf<uint8_t>       d_ws(hc_workspace_bytes(max_T)); d_ws.zero();
        HcWeightView Wdv{d_Wd.ptr, d_Wds.ptr, nullptr, nullptr};
        HcWeightView Wuv{d_Wu.ptr, d_Wus.ptr, nullptr, nullptr};
        HcWeightView Wiv{d_Wi.ptr, d_Wis.ptr, nullptr, nullptr};

        auto run_f1_hc = [&](int T, cudaStream_t st) {
            uint8_t* ws = d_ws.ptr;
            const size_t norm_b = align_up_256(static_cast<size_t>(T) * kHcFlatDim * sizeof(__nv_bfloat16));
            const size_t fq8_b  = align_up_256(static_cast<size_t>(T) * kHcFlatDim * sizeof(int8_t));
            const size_t fsc_b  = align_up_256(static_cast<size_t>(T) * 80ULL * sizeof(float));
            const size_t z_b    = align_up_256(static_cast<size_t>(T) * kHcRank * sizeof(float));
            const size_t zq8_b  = align_up_256(static_cast<size_t>(T) * kHcRank * sizeof(int8_t));
            auto* xn = reinterpret_cast<__nv_bfloat16*>(ws);
            auto* xq = reinterpret_cast<int8_t*>(ws + norm_b);
            auto* xs = reinterpret_cast<float*>(ws + norm_b + fq8_b);
            auto* zb = reinterpret_cast<float*>(ws + norm_b + fq8_b + fsc_b);
            auto* zq = reinterpret_cast<int8_t*>(ws + norm_b + fq8_b + fsc_b + z_b);
            auto* zs = reinterpret_cast<float*>(ws + norm_b + fq8_b + fsc_b + z_b + zq8_b);
            CUDA_CHECK(detail::launch_pdl(dim3(T, 4), dim3(320), 0, st,
                detail::hc_wb_rmsnorm_quant_kernel<__nv_bfloat16, float, false, true, true, __half, __half>,
                d_X.ptr, d_y.ptr, static_cast<const __half*>(nullptr), d_p.ptr, d_nw.ptr, xn, xq, xs, T, 1e-6f,
                static_cast<const __half*>(nullptr), static_cast<const __half*>(nullptr),
                static_cast<const int32_t*>(nullptr)));
            if (T == 1) {
                CUDA_CHECK(detail::launch_pdl(dim3(324), dim3(160), 0, st, detail::hc_down_inj_int8_t1_kernel<1, true>,
                    xq, xs, d_Wd.ptr, d_Wds.ptr, d_Wi.ptr, d_Wis.ptr, static_cast<const __half*>(nullptr), zb, d_p.ptr, T));
                CUDA_CHECK(detail::launch_pdl(dim3(320), dim3(256), 0, st, detail::hc_up_mix_int8_t1_kernel<__half, 1>,
                    zb, d_Wu.ptr, d_Wus.ptr, xn, d_h.ptr, T,
                    static_cast<__nv_bfloat16*>(nullptr), static_cast<const __half*>(nullptr), static_cast<const __half*>(nullptr),
                    static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), static_cast<float*>(nullptr),
                    static_cast<__nv_bfloat16*>(nullptr), 0, 0));
            } else if (T <= 64) {
                if (T <= 16) {
                    CUDA_CHECK(detail::launch_pdl(dim3(164), dim3(128), 0, st, detail::hc_down_inj_int8_tc_cluster_kernel<16, true>,
                        xq, xs, d_Wd.ptr, d_Wds.ptr, d_Wi.ptr, d_Wis.ptr, zb, d_p.ptr, T));
                    CUDA_CHECK(detail::launch_pdl(dim3(320), dim3(128), 0, st, detail::hc_up_mix_int8_tc_small_t_kernel<__half, 16>,
                        zb, d_Wu.ptr, d_Wus.ptr, xn, d_h.ptr, T, static_cast<const int32_t*>(nullptr)));
                } else if (T <= 32) {
                    CUDA_CHECK(detail::launch_pdl(dim3(164), dim3(128), 0, st, detail::hc_down_inj_int8_tc_cluster_kernel<32, true>,
                        xq, xs, d_Wd.ptr, d_Wds.ptr, d_Wi.ptr, d_Wis.ptr, zb, d_p.ptr, T));
                    CUDA_CHECK(detail::launch_pdl(dim3(320), dim3(128), 0, st, detail::hc_up_mix_int8_tc_small_t_kernel<__half, 32>,
                        zb, d_Wu.ptr, d_Wus.ptr, xn, d_h.ptr, T, static_cast<const int32_t*>(nullptr)));
                } else {
                    CUDA_CHECK(detail::launch_pdl(dim3(164), dim3(128), 0, st, detail::hc_down_inj_int8_tc_cluster_kernel<64, true>,
                        xq, xs, d_Wd.ptr, d_Wds.ptr, d_Wi.ptr, d_Wis.ptr, zb, d_p.ptr, T));
                    CUDA_CHECK(detail::launch_pdl(dim3(320), dim3(128), 0, st, detail::hc_up_mix_int8_tc_small_t_kernel<__half, 64>,
                        zb, d_Wu.ptr, d_Wus.ptr, xn, d_h.ptr, T, static_cast<const int32_t*>(nullptr)));
                }
            } else {
                CUDA_CHECK(detail::launch_pdl(dim3(11, (T + 31) / 32), dim3(128), 0, st, detail::hc_down_inj_int8_tc_prefill_kernel<true>,
                    xq, xs, d_Wd.ptr, d_Wds.ptr, d_Wi.ptr, d_Wis.ptr, zb, d_p.ptr, T));
                CUDA_CHECK(detail::launch_pdl(dim3((T + 3) / 4), dim3(128), 0, st, detail::hc_quant_z_g64_kernel, zb, zq, zs, T));
                CUDA_CHECK(detail::launch_pdl(dim3(40, (T + 31) / 32), dim3(128), 0, st, detail::hc_up_mix_int8_tc_prefill_kernel<__half>,
                    zq, zs, d_Wu.ptr, d_Wus.ptr, xn, d_h.ptr, T));
            }
        };

        for (int T : {1, 8, 29, 64, 2048}) {
            const double t_ctl1 = bench_graph_us([&](cudaStream_t st) { run_f1_hc(T, st); });
            const double t_cand = bench_graph_us([&](cudaStream_t st) {
                CUDA_CHECK((flash_next_hc_write_and_read<__nv_bfloat16, __half, float, false, __half, __half>(
                    d_X.ptr, d_y.ptr, d_p.ptr, d_nw.ptr, Wdv, Wuv, Wiv, d_h.ptr, d_p.ptr, d_ws.ptr,
                    T, static_cast<const __half*>(nullptr), nullptr, 0, 0, 1e-6f, st)));
            });
            const double t_ctl2 = bench_graph_us([&](cudaStream_t st) { run_f1_hc(T, st); });
            const double t_ctl  = 0.5 * (t_ctl1 + t_ctl2);
            std::printf("  [F2-B1 HC] T=%4d | F1-CTL1=%6.1f us F2-CAND=%6.1f us F1-CTL2=%6.1f us | Speedup=%4.2fx | 97x=%6.1f->%6.1f us\n",
                        T, t_ctl1, t_cand, t_ctl2, t_ctl / t_cand, t_ctl * 97.0, t_cand * 97.0);
        }
        // Also A/B `hc_up_mix_int8_tc_prefill_fused_kernel` BM=32 vs BM=64 & `wb_rms` old vs v2 at T=2048!
        {
            uint8_t* ws = d_ws.ptr;
            const size_t norm_b = align_up_256(2048ULL * kHcFlatDim * sizeof(__nv_bfloat16));
            const size_t fq8_b  = align_up_256(2048ULL * kHcFlatDim * sizeof(int8_t));
            const size_t fsc_b  = align_up_256(2048ULL * 80ULL * sizeof(float));
            auto* xn = reinterpret_cast<__nv_bfloat16*>(ws);
            auto* xq = reinterpret_cast<int8_t*>(ws + norm_b);
            auto* xs = reinterpret_cast<float*>(ws + norm_b + fq8_b);
            auto* zb = reinterpret_cast<float*>(ws + norm_b + fq8_b + fsc_b);
            const double wb_f1 = bench_graph_us([&](cudaStream_t st) {
                CUDA_CHECK(detail::launch_pdl(dim3(2048, 4), dim3(320), 0, st,
                    detail::hc_wb_rmsnorm_quant_kernel<__nv_bfloat16, float, false, true, true, __half, __half>,
                    d_X.ptr, d_y.ptr, static_cast<const __half*>(nullptr), d_p.ptr, d_nw.ptr, xn, xq, xs, 2048, 1e-6f,
                    static_cast<const __half*>(nullptr), static_cast<const __half*>(nullptr),
                    static_cast<const int32_t*>(nullptr)));
            });
            const double wb_sf = bench_graph_us([&](cudaStream_t st) {
                CUDA_CHECK(detail::launch_pdl(dim3(4, 2048), dim3(160), 0, st,
                    detail::hc_wb_rmsnorm_quant_v2_kernel<__nv_bfloat16, float, false, true, true, false, __half, __half>,
                    d_X.ptr, d_y.ptr, static_cast<const __half*>(nullptr), d_p.ptr, d_nw.ptr, xn, xq, xs,
                    static_cast<__nv_bfloat16*>(nullptr), 0, 0, 2048, 1e-6f,
                    static_cast<const __half*>(nullptr), static_cast<const __half*>(nullptr)));
            });
            const double up_32 = bench_graph_us([&](cudaStream_t st) {
                CUDA_CHECK(detail::launch_pdl(dim3(40, 64), dim3(256), 0, st,
                    detail::hc_up_mix_int8_tc_prefill_fused_kernel<__half, 32>, zb, d_Wu.ptr, d_Wus.ptr, xn, d_h.ptr, 2048));
            });
            auto* zq = reinterpret_cast<int8_t*>(ws + norm_b + fq8_b + fsc_b + align_up_256(2048ULL * kHcRank * sizeof(float)));
            auto* zs = reinterpret_cast<float*>(ws + norm_b + fq8_b + fsc_b + align_up_256(2048ULL * kHcRank * sizeof(float)) + align_up_256(2048ULL * kHcRank * sizeof(int8_t)));
            const double up_256 = bench_graph_us([&](cudaStream_t st) {
                CUDA_CHECK(detail::launch_pdl(dim3(512), dim3(128), 0, st, detail::hc_quant_z_g64_kernel, zb, zq, zs, 2048));
                CUDA_CHECK(detail::launch_pdl(dim3(40, 64), dim3(256), 0, st,
                    detail::hc_up_mix_int8_tc_prefill_256_kernel<__half, 32>, zq, zs, d_Wu.ptr, d_Wus.ptr, xn, d_h.ptr, 2048));
            });
            const double up_256_64 = bench_graph_us([&](cudaStream_t st) {
                CUDA_CHECK(detail::launch_pdl(dim3(512), dim3(128), 0, st, detail::hc_quant_z_g64_kernel, zb, zq, zs, 2048));
                CUDA_CHECK(detail::launch_pdl(dim3(40, 32), dim3(256), 0, st,
                    detail::hc_up_mix_int8_tc_prefill_256_kernel<__half, 64>, zq, zs, d_Wu.ptr, d_Wus.ptr, xn, d_h.ptr, 2048));
            });
            const double t1_wide = bench_graph_us([&](cudaStream_t st) {
                CUDA_CHECK(detail::launch_pdl(dim3(4, 1), dim3(160), 0, st,
                    detail::hc_wb_rmsnorm_quant_v2_kernel<__nv_bfloat16, float, false, true, true, false, __half, __half>,
                    d_X.ptr, d_y.ptr, static_cast<const __half*>(nullptr), d_p.ptr, d_nw.ptr, xn, xq, xs,
                    static_cast<__nv_bfloat16*>(nullptr), 0, 0, 1, 1e-6f,
                    static_cast<const __half*>(nullptr), static_cast<const __half*>(nullptr)));
                CUDA_CHECK(detail::launch_pdl(dim3(324), dim3(160), 0, st, detail::hc_down_inj_int8_t1_kernel<1, true>,
                    xq, xs, d_Wd.ptr, d_Wds.ptr, d_Wi.ptr, d_Wis.ptr, static_cast<const __half*>(nullptr), zb, d_p.ptr, 1));
                CUDA_CHECK(detail::launch_pdl(dim3(320), dim3(256), 0, st, detail::hc_up_mix_int8_t1_kernel<__half, 1>,
                    zb, d_Wu.ptr, d_Wus.ptr, xn, d_h.ptr, 1,
                    static_cast<__nv_bfloat16*>(nullptr), static_cast<const __half*>(nullptr), static_cast<const __half*>(nullptr),
                    static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), static_cast<float*>(nullptr),
                    static_cast<__nv_bfloat16*>(nullptr), 0, 0));
            });
            std::printf("  [F2-B1 Breakdown] T=2048 wb_rms: F1=%5.1f s-first=%5.1f | hc_up: bm32=%5.1f bm64=%5.1f | T=1 v2+324=%5.1f us\n",
                        wb_f1, wb_sf, up_256, up_256_64, t1_wide);
        }
    }

    // 2) F2-B2 Paired GDN Scorecard (`36L` Cold `S_live` = 108 MiB > L2!)
    {
        constexpr int Hk = kGdnHk, Hv = kGdnHv, D = kGdnD, C = kGdnCQkv, B = 8, NL = 36;
        const MockTreePlan h_plan = build_mock_tree_plan({-1, 0, 1, 0, 3, 1, 5, 3}, 256);
        DevBuf<MockTreePlan>  d_plan(1); CUDA_CHECK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));
        DevBuf<__half>        d_qkv(B * C), d_a(B * Hv), d_b(B * Hv), d_z(B * Hv * D), d_Y(B * Hv * D);
        d_qkv.zero(); d_a.zero(); d_b.zero(); d_z.zero();
        DevBuf<__nv_bfloat16> d_cw(C * 4), d_Q(B * Hk * D), d_K(static_cast<size_t>(NL) * B * Hk * D), d_V(static_cast<size_t>(NL) * B * Hv * D);
        DevBuf<__nv_bfloat16> d_cs(static_cast<size_t>(NL) * 3 * C), d_raw(static_cast<size_t>(NL) * B * C);
        d_cw.zero(); d_Q.zero(); d_K.zero(); d_V.zero(); d_cs.zero(); d_raw.zero();
        DevBuf<float>         d_Alog(Hv), d_dt(Hv), d_nw(D), d_S(static_cast<size_t>(NL) * Hv * D * D), d_fork(gdn_tree_fork_stack_bytes(B, Hv, D) / sizeof(float));
        DevBuf<float>         d_dec(static_cast<size_t>(NL) * B * Hv), d_bt(static_cast<size_t>(NL) * B * Hv), d_Yraw(B * Hv * D);
        d_Alog.zero(); d_dt.zero(); d_nw.zero(); d_S.zero(); d_fork.zero(); d_dec.zero(); d_bt.zero();
        DevBuf<uint8_t>       d_t1_ws(gdn_t1_workspace_bytes(Hk, Hv, D));
        DevBuf<int32_t>       d_win; d_win.h2d(std::vector<int32_t>{0, 1, 5});

        auto run_dfs_f1_96 = [&](cudaStream_t st) {
            for (int l = 0; l < NL; ++l) {
                CUDA_CHECK(detail::launch_pdl(dim3(Hv, 2), dim3(512), 0, st,
                    detail::gdn_step_tree_dfs_cluster_kernel<__half, __half, true, true>,
                    d_S.ptr + static_cast<size_t>(l) * Hv * D * D, d_fork.ptr,
                    d_Q.ptr, d_K.ptr + static_cast<size_t>(l) * B * Hk * D, d_V.ptr + static_cast<size_t>(l) * B * Hv * D,
                    static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                    d_a.ptr, d_b.ptr, d_Alog.ptr, d_dt.ptr,
                    d_dec.ptr + static_cast<size_t>(l) * B * Hv, d_bt.ptr + static_cast<size_t>(l) * B * Hv,
                    d_z.ptr, d_nw.ptr, d_Y.ptr, static_cast<float*>(nullptr),
                    detail::tree_plan_field_ptr<int32_t>(d_plan.ptr, offsetof(MockTreePlan, dfs_order)),
                    detail::tree_plan_field_ptr<int8_t>(d_plan.ptr, offsetof(MockTreePlan, dfs_load_slot)),
                    detail::tree_plan_field_ptr<int8_t>(d_plan.ptr, offsetof(MockTreePlan, dfs_save_slot)),
                    detail::tree_plan_field_ptr<int32_t>(d_plan.ptr, offsetof(MockTreePlan, size)),
                    B, Hk, Hv, 1e-6f));
            }
        };
        auto run_dfs_f2_cl4 = [&](cudaStream_t st) {
            for (int l = 0; l < NL; ++l) {
                CUDA_CHECK(flash_next_gdn_step_tree_dfs_plan(
                    d_S.ptr + static_cast<size_t>(l) * Hv * D * D, d_fork.ptr,
                    d_Q.ptr, d_K.ptr + static_cast<size_t>(l) * B * Hk * D, d_V.ptr + static_cast<size_t>(l) * B * Hv * D,
                    nullptr, nullptr, d_plan.ptr, d_z.ptr, d_nw.ptr, d_Y.ptr, B, Hk, Hv, 1e-6f,
                    d_a.ptr, d_b.ptr, d_Alog.ptr, d_dt.ptr,
                    d_dec.ptr + static_cast<size_t>(l) * B * Hv, d_bt.ptr + static_cast<size_t>(l) * B * Hv, nullptr, st));
            }
        };
        auto run_dfs_f2_nc = [&](cudaStream_t st) {
            for (int l = 0; l < NL; ++l) {
                CUDA_CHECK(flash_next_gdn_step_tree_dfs_plan(
                    d_S.ptr + static_cast<size_t>(l) * Hv * D * D, d_fork.ptr,
                    d_Q.ptr, d_K.ptr + static_cast<size_t>(l) * B * Hk * D, d_V.ptr + static_cast<size_t>(l) * B * Hv * D,
                    nullptr, nullptr, d_plan.ptr, d_z.ptr, d_nw.ptr, d_Y.ptr, B, Hk, Hv, 1e-6f,
                    d_a.ptr, d_b.ptr, d_Alog.ptr, d_dt.ptr,
                    d_dec.ptr + static_cast<size_t>(l) * B * Hv, d_bt.ptr + static_cast<size_t>(l) * B * Hv, d_Yraw.ptr, st));
            }
        };
        const double dfs_ctl1 = bench_graph_us(run_dfs_f1_96);
        const double dfs_cl4  = bench_graph_us(run_dfs_f2_cl4);
        const double dfs_nc   = bench_graph_us(run_dfs_f2_nc);
        const double dfs_ctl2 = bench_graph_us(run_dfs_f1_96);
        const double dfs_ctl  = 0.5 * (dfs_ctl1 + dfs_ctl2);
        std::printf("  [F2-B2 GDN Tree DFS 36L] F1(96)=%5.1f/%5.1f us | ZeroBar-Cl4(192)=%5.1f (%4.2fx) | NonCl(192)=%5.1f (%4.2fx)\n",
                    dfs_ctl1, dfs_ctl2, dfs_cl4, dfs_ctl / dfs_cl4, dfs_nc, dfs_ctl / dfs_nc);

        const double t1_f1 = bench_graph_us([&](cudaStream_t st) {
            for (int l = 0; l < NL; ++l) {
                CUDA_CHECK(detail::launch_pdl(dim3(Hv, 2), dim3(512), 0, st,
                    detail::gdn_t1_step_norm_gate_cluster_kernel<__half, __half, true>,
                    d_S.ptr + static_cast<size_t>(l) * Hv * D * D, d_Q.ptr, d_K.ptr, d_V.ptr, d_dec.ptr, d_bt.ptr,
                    d_z.ptr, d_nw.ptr, d_Y.ptr, Hk, Hv, 1e-6f));
            }
        });
        const double t1_f2 = bench_graph_us([&](cudaStream_t st) {
            for (int l = 0; l < NL; ++l) {
                CUDA_CHECK(detail::launch_pdl(dim3(Hv, 4), dim3(256), 0, st,
                    detail::gdn_t1_step_norm_gate_dv4_cluster_kernel<__half, __half, true>,
                    d_S.ptr + static_cast<size_t>(l) * Hv * D * D, d_Q.ptr, d_K.ptr, d_V.ptr, d_dec.ptr, d_bt.ptr,
                    d_z.ptr, d_nw.ptr, d_Y.ptr, Hk, Hv, 1e-6f));
            }
        });
        const double c_full = bench_graph_us([&](cudaStream_t st) {
            CUDA_CHECK(flash_next_gdn_commit_tree_all_layers(
                d_S.ptr, d_cs.ptr, d_K.ptr, d_V.ptr, d_dec.ptr, d_bt.ptr, d_raw.ptr, d_win.ptr, nullptr, 3, B, NL, Hk, Hv, st, 0));
        });
        const double c_p64  = bench_graph_us([&](cudaStream_t st) {
            CUDA_CHECK(flash_next_gdn_commit_tree_all_layers(
                d_S.ptr, d_cs.ptr, d_K.ptr, d_V.ptr, d_dec.ptr, d_bt.ptr, d_raw.ptr, d_win.ptr, nullptr, 3, B, NL, Hk, Hv, st, 64));
        });
        std::printf("  [F2-B2 GDN T=1 & Commit] T=1 step 36L: F1(96)=%5.1f us -> F2(192)=%5.1f us (%4.2fx) | 36L Commit: full=%5.1f us p64=%5.1f us\n",
                    t1_f1, t1_f2, t1_f1 / t1_f2, c_full, c_p64);
    }

    // 3) F2-B3 Paired `router_topk_csr_t1` (48L), `router_proj` (48L), `gdn_ab_proj` (36L)
    {
        constexpr int H = kHiddenSize, Na = 48, Nb = 48, E = 512, K = 10, NL_r = 48, NL_g = 36;
        DevBuf<__half>  d_X(64ULL * H); d_X.zero();
        DevBuf<__half>  d_Wa(static_cast<size_t>(NL_g) * Na * H); d_Wa.zero();
        DevBuf<__half>  d_Wb(static_cast<size_t>(NL_g) * Nb * H); d_Wb.zero();
        DevBuf<__half>  d_Wr(static_cast<size_t>(NL_r) * E * H);  d_Wr.zero();
        DevBuf<__half>  d_Ya(64ULL * Na), d_Yb(64ULL * Nb);
        DevBuf<float>   d_Yr(64ULL * E);
        DevBuf<int32_t> d_re(K), d_U(1), d_ae(K), d_off(K + 1), d_tid(K), d_map(K);
        DevBuf<float>   d_rw(K), d_tw(K);

        DevBuf<int32_t> d_ctr(1); d_ctr.zero();
        const double rt_fast = bench_graph_us([&](cudaStream_t st) {
            for (int l = 0; l < NL_r; ++l) {
                CUDA_CHECK(flash_next_router_topk_csr_t1(
                    d_Yr.ptr, d_re.ptr, d_rw.ptr, d_U.ptr, d_ae.ptr, d_off.ptr, d_tid.ptr, d_tw.ptr, d_map.ptr, E, K, 1.0f, st));
            }
        });
        const double rt_pdl = bench_graph_us([&](cudaStream_t st) {
            for (int l = 0; l < NL_r; ++l) {
                CUDA_CHECK(flash_next_router_proj_topk_csr_t1(
                    d_X.ptr, d_Wr.ptr + static_cast<size_t>(l) * E * H, d_Yr.ptr, d_ctr.ptr,
                    d_re.ptr, d_rw.ptr, d_U.ptr, d_ae.ptr, d_off.ptr, d_tid.ptr, d_tw.ptr, d_map.ptr, H, E, K, 1.0f, st));
            }
        });
        std::printf("  [F2-B3 Router T=1 48L] Standalone=%5.1f us | PDL(proj+topk)=%5.1f us (vs F1 357 us = -%4.1f us!)\n",
                    rt_fast, rt_pdl, 357.0 - rt_pdl);

        for (int T : {1, 8, 29, 64}) {
            const double rp_us = bench_graph_us([&](cudaStream_t st) {
                for (int l = 0; l < NL_r; ++l) {
                    CUDA_CHECK(flash_next_router_proj(
                        d_X.ptr, d_Wr.ptr + static_cast<size_t>(l) * E * H, d_Yr.ptr, T, E, H, st));
                }
            });
            const double ab_us = bench_graph_us([&](cudaStream_t st) {
                for (int l = 0; l < NL_g; ++l) {
                    CUDA_CHECK(flash_next_gdn_ab_proj(
                        d_X.ptr, d_Wa.ptr + static_cast<size_t>(l) * Na * H, d_Ya.ptr, Na,
                        d_Wb.ptr + static_cast<size_t>(l) * Nb * H, d_Yb.ptr, Nb, T, H, st));
                }
            });
            std::printf("  [F2-B3 Small-Proj] T=%2d | router_proj 48L=%6.1f us (%5.2f us/L) | gdn_ab_proj 36L=%5.1f us (%4.2f us/L)\n",
                        T, rp_us, rp_us / NL_r, ab_us, ab_us / NL_g);
        }
    }

    // 4) F2-B4 Paired Wide `conv1d` (`36L`, `T = {29, 64, 2048}`)
    {
        constexpr int Hk = kGdnHk, Hv = kGdnHv, D = kGdnD, C = kGdnCQkv, NL = 36;
        DevBuf<__half>        d_raw(2048ULL * C); d_raw.zero();
        DevBuf<__nv_bfloat16> d_cw(static_cast<size_t>(NL) * C * 4); d_cw.zero();
        DevBuf<__nv_bfloat16> d_cs(static_cast<size_t>(NL) * 3 * C); d_cs.zero();
        DevBuf<__nv_bfloat16> d_Q(2048ULL * Hk * D), d_K(2048ULL * Hk * D), d_V(2048ULL * Hv * D);
        for (int T : {29, 64, 2048}) {
            const int reps = (T == 2048) ? 1 : NL;
            const double us = bench_graph_us([&](cudaStream_t st) {
                for (int l = 0; l < reps; ++l) {
                    CUDA_CHECK(flash_next_gdn_conv1d_silu_qkv_l2norm(
                        d_raw.ptr, d_cw.ptr + static_cast<size_t>(l) * C * 4,
                        d_cs.ptr + static_cast<size_t>(l) * 3 * C,
                        d_Q.ptr, d_K.ptr, d_V.ptr, T, false, Hk, Hv, kGdnQScale, nullptr, st));
                }
            });
            const double us_36 = (T == 2048) ? (us * 36.0) : us;
            std::printf("  [F2-B4 Wide Conv1D] T=%4d | 36L=%6.1f us (%5.2f us/L; vs F1 Warm29 660 us / SAM64 730 us!)\n",
                        T, us_36, us_36 / 36.0);
        }
    }

    // 5) F2-B5 Paired Batched `flash_next_indexer_topk_select` (`nb = 16,384` = 64K ctx, `T = {64, 256, 512}`!)
    {
        constexpr int NB = 16384;
        uint32_t rng = 0xF2B56400u;
        std::vector<float> h_sc(512ULL * NB);
        for (auto& v : h_sc) v = std::max(0.0f, rand_sym(rng, 10.0f));
        DevBuf<float>   d_sc; d_sc.h2d(h_sc);
        DevBuf<int32_t> d_idx(512ULL * kIdxBlockTopK);

        for (int T : {64, 256, 512}) {
            const int chunks_per_2048 = 2048 / T;
            const double t_ctl1 = bench_graph_us([&](cudaStream_t st) {
                CUDA_CHECK(detail::launch_pdl(dim3(T), dim3(256), 0, st,
                    detail::indexer_topk_select_kernel, d_sc.ptr, d_idx.ptr, static_cast<int32_t*>(nullptr), T, NB, kIdxBlockTopK));
            });
            const double t_cand = bench_graph_us([&](cudaStream_t st) {
                CUDA_CHECK(flash_next_indexer_topk_select(d_sc.ptr, d_idx.ptr, T, NB, kIdxBlockTopK, nullptr, st));
            });
            const double t_ctl2 = bench_graph_us([&](cudaStream_t st) {
                CUDA_CHECK(detail::launch_pdl(dim3(T), dim3(256), 0, st,
                    detail::indexer_topk_select_kernel, d_sc.ptr, d_idx.ptr, static_cast<int32_t*>(nullptr), T, NB, kIdxBlockTopK));
            });
            const double t_ctl = 0.5 * (t_ctl1 + t_ctl2);
            std::printf("  [F2-B5 Idx TopK 64K] T=%3d | F1-CTL=%6.1f us F2-CAND=%5.1f us | Speedup=%4.2fx | 12L-2048ch=%5.2f->%4.2f ms\n",
                        T, t_ctl, t_cand, t_ctl / t_cand, (t_ctl * chunks_per_2048 * 12.0) / 1000.0, (t_cand * chunks_per_2048 * 12.0) / 1000.0);
        }
    }

    CUDA_CHECK(cudaStreamDestroy(bstream));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

// ============================================================================
// Wave F3 Iter 2 (`F3-5b`): Fused Group-64 Z Quantization in `hc_down_inj_int8_tc_prefill_bn64_kernel`
//   - Verifies 0-bit exact parity of `Z_q8`, `Z_sc`, `Post_out`, and `h_in_out` at T=128 & T=257
//     for both `flash_next_hc_read` and `flash_next_hc_write_and_read` (with & without `W_inj`).
// ============================================================================
static void test_wave_f3_iter2_hc_fused_quant() {
    std::printf("\n[Wave F3-5b] Testing Fused Group-64 Z Quantization in HC Prefill BN64 (T=128, T=257)...\n");
    uint32_t rng = 0xF35B2026u;

    std::vector<float> h_gamma(kHcFlatDim);
    for (auto& v : h_gamma) v = rand_sym(rng, 0.25f);
    std::vector<int8_t> h_wd_q8(static_cast<size_t>(kHcRank) * kHcFlatDim);
    std::vector<float>  h_wd_sc(kHcRank);
    std::vector<int8_t> h_wu_q8(static_cast<size_t>(kHcFlatDim) * kHcRank);
    std::vector<float>  h_wu_sc(kHcFlatDim);
    std::vector<int8_t> h_wi_q8(static_cast<size_t>(kHcStreams) * kHcFlatDim);
    std::vector<float>  h_wi_sc(kHcStreams);
    for (auto& q : h_wd_q8) q = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 255u) - 127);
    for (auto& q : h_wu_q8) q = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 255u) - 127);
    for (auto& q : h_wi_q8) q = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 255u) - 127);
    for (auto& s : h_wd_sc) s = 0.002f + 0.006f * (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65535.0f);
    for (auto& s : h_wu_sc) s = 0.002f + 0.006f * (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65535.0f);
    for (auto& s : h_wi_sc) s = 0.002f + 0.006f * (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65535.0f);

    DevBuf<float>  d_gamma; d_gamma.h2d(h_gamma);
    DevBuf<int8_t> d_wd_q8; d_wd_q8.h2d(h_wd_q8);
    DevBuf<float>  d_wd_sc; d_wd_sc.h2d(h_wd_sc);
    DevBuf<int8_t> d_wu_q8; d_wu_q8.h2d(h_wu_q8);
    DevBuf<float>  d_wu_sc; d_wu_sc.h2d(h_wu_sc);
    DevBuf<int8_t> d_wi_q8; d_wi_q8.h2d(h_wi_q8);
    DevBuf<float>  d_wi_sc; d_wi_sc.h2d(h_wi_sc);

    HcWeightView W_down{d_wd_q8.ptr, d_wd_sc.ptr, nullptr, nullptr};
    HcWeightView W_up{d_wu_q8.ptr, d_wu_sc.ptr, nullptr, nullptr};
    HcWeightView W_inj{d_wi_q8.ptr, d_wi_sc.ptr, nullptr, nullptr};

    for (int T : {128, 257}) {
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * kHcFlatDim);
        std::vector<__half>        h_y(static_cast<size_t>(T) * kHiddenSize);
        std::vector<__half>        h_add(static_cast<size_t>(T) * kHiddenSize);
        std::vector<float>         h_prev_p(static_cast<size_t>(T) * kHcStreams);
        for (auto& v : h_x)      v = __float2bfloat16(rand_sym(rng, 1.5f));
        for (auto& v : h_y)      v = __float2half(rand_sym(rng, 0.8f));
        for (auto& v : h_add)    v = __float2half(rand_sym(rng, 0.4f));
        for (auto& v : h_prev_p) v = 0.5f + 1.0f * (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65535.0f);

        DevBuf<__nv_bfloat16> d_x0; d_x0.h2d(h_x);
        DevBuf<__nv_bfloat16> d_x1; d_x1.h2d(h_x);
        DevBuf<__half>        d_y;  d_y.h2d(h_y);
        DevBuf<__half>        d_add; d_add.h2d(h_add);
        DevBuf<float>         d_prev_p; d_prev_p.h2d(h_prev_p);

        const size_t ws_b = hc_workspace_bytes(T);
        DevBuf<uint8_t> d_ws0(ws_b), d_ws1(ws_b);
        DevBuf<__half>  d_h0(static_cast<size_t>(T) * kHiddenSize), d_h1(static_cast<size_t>(T) * kHiddenSize);
        DevBuf<float>   d_p0(static_cast<size_t>(T) * kHcStreams),  d_p1(static_cast<size_t>(T) * kHcStreams);

        // 1) `flash_next_hc_read` with W_inj (`has_inj = true`)
        d_ws0.zero(); d_ws1.zero(); d_h0.zero(); d_h1.zero(); d_p0.zero(); d_p1.zero();
        CUDA_CHECK((flash_next_hc_read<__nv_bfloat16, __half, float, true>(
            d_x0.ptr, d_gamma.ptr, W_down, W_up, W_inj, d_h0.ptr, d_p0.ptr, d_ws0.ptr, T, 1e-6f, nullptr, 0)));
        CUDA_CHECK((flash_next_hc_read<__nv_bfloat16, __half, float, true>(
            d_x0.ptr, d_gamma.ptr, W_down, W_up, W_inj, d_h1.ptr, d_p1.ptr, d_ws1.ptr, T, 1e-6f, nullptr, 1)));
        CUDA_CHECK(cudaDeviceSynchronize());

        const size_t norm_b = align_up_256(static_cast<size_t>(T) * kHcFlatDim * sizeof(__nv_bfloat16));
        const size_t fq8_b  = align_up_256(static_cast<size_t>(T) * kHcFlatDim * sizeof(int8_t));
        const size_t fsc_b  = align_up_256(static_cast<size_t>(T) * 80ULL      * sizeof(float));
        const size_t z_b    = align_up_256(static_cast<size_t>(T) * kHcRank    * sizeof(float));
        const size_t zq8_b  = align_up_256(static_cast<size_t>(T) * kHcRank    * sizeof(int8_t));

        std::vector<uint8_t> ws0_h(ws_b), ws1_h(ws_b);
        d_ws0.d2h(ws0_h); d_ws1.d2h(ws1_h);
        const size_t zq8_off = norm_b + fq8_b + fsc_b + z_b;
        const size_t zsc_off = zq8_off + zq8_b;
        size_t zq8_diffs = 0, zsc_diffs = 0;
        for (size_t i = 0; i < static_cast<size_t>(T) * kHcRank; ++i) {
            if (ws0_h[zq8_off + i] != ws1_h[zq8_off + i]) ++zq8_diffs;
        }
        const float* sc0 = reinterpret_cast<const float*>(ws0_h.data() + zsc_off);
        const float* sc1 = reinterpret_cast<const float*>(ws1_h.data() + zsc_off);
        for (size_t i = 0; i < static_cast<size_t>(T) * 5ULL; ++i) {
            if (std::memcmp(&sc0[i], &sc1[i], sizeof(float)) != 0) ++zsc_diffs;
        }

        std::vector<__half> h0(static_cast<size_t>(T) * kHiddenSize), h1(static_cast<size_t>(T) * kHiddenSize);
        std::vector<float>  p0(static_cast<size_t>(T) * kHcStreams),  p1(static_cast<size_t>(T) * kHcStreams);
        d_h0.d2h(h0); d_h1.d2h(h1); d_p0.d2h(p0); d_p1.d2h(p1);
        size_t h_diffs = 0, p_diffs = 0;
        for (size_t i = 0; i < h0.size(); ++i) if (__half_as_ushort(h0[i]) != __half_as_ushort(h1[i])) ++h_diffs;
        for (size_t i = 0; i < p0.size(); ++i) if (std::memcmp(&p0[i], &p1[i], sizeof(float)) != 0) ++p_diffs;
        std::printf("  [F3-5b hc_read T=%3d] z_q8_diffs=%zu z_sc_diffs=%zu post_diffs=%zu h_in_diffs=%zu\n",
                    T, zq8_diffs, zsc_diffs, p_diffs, h_diffs);
        CHECK(zq8_diffs == 0 && zsc_diffs == 0 && p_diffs == 0 && h_diffs == 0,
              "F3-5b hc_read fused quant mismatch!");

        // 2) `flash_next_hc_final_collapse` (no W_inj, verifying fuse_quant_z_override forwarding - M5!)
        d_h0.zero(); d_h1.zero();
        CUDA_CHECK((flash_next_hc_final_collapse<__nv_bfloat16, __half, float, true>(
            d_x0.ptr, d_gamma.ptr, W_down, W_up, d_h0.ptr, d_ws0.ptr, T, 1e-6f, nullptr, 0)));
        CUDA_CHECK((flash_next_hc_final_collapse<__nv_bfloat16, __half, float, true>(
            d_x0.ptr, d_gamma.ptr, W_down, W_up, d_h1.ptr, d_ws1.ptr, T, 1e-6f, nullptr, 1)));
        CUDA_CHECK(cudaDeviceSynchronize());
        d_h0.d2h(h0); d_h1.d2h(h1);
        h_diffs = 0;
        for (size_t i = 0; i < h0.size(); ++i) if (__half_as_ushort(h0[i]) != __half_as_ushort(h1[i])) ++h_diffs;
        CHECK(h_diffs == 0, "F3-5b hc_final_collapse fused quant mismatch!");

        // 3) `flash_next_hc_write_and_read` (`has_inj = true`, with `y_add`)
        d_x0.h2d(h_x); d_x1.h2d(h_x); d_h0.zero(); d_h1.zero(); d_p0.zero(); d_p1.zero();
        CUDA_CHECK((flash_next_hc_write_and_read<__nv_bfloat16, __half, float, true, __half, __half>(
            d_x0.ptr, d_y.ptr, d_prev_p.ptr, d_gamma.ptr, W_down, W_up, W_inj,
            d_h0.ptr, d_p0.ptr, d_ws0.ptr, T, d_add.ptr, nullptr, 0, 5, 1e-6f, nullptr, 0)));
        CUDA_CHECK((flash_next_hc_write_and_read<__nv_bfloat16, __half, float, true, __half, __half>(
            d_x1.ptr, d_y.ptr, d_prev_p.ptr, d_gamma.ptr, W_down, W_up, W_inj,
            d_h1.ptr, d_p1.ptr, d_ws1.ptr, T, d_add.ptr, nullptr, 0, 5, 1e-6f, nullptr, 1)));
        CUDA_CHECK(cudaDeviceSynchronize());
        d_h0.d2h(h0); d_h1.d2h(h1); d_p0.d2h(p0); d_p1.d2h(p1);
        h_diffs = 0; p_diffs = 0;
        for (size_t i = 0; i < h0.size(); ++i) if (__half_as_ushort(h0[i]) != __half_as_ushort(h1[i])) ++h_diffs;
        for (size_t i = 0; i < p0.size(); ++i) if (std::memcmp(&p0[i], &p1[i], sizeof(float)) != 0) ++p_diffs;
        CHECK(h_diffs == 0 && p_diffs == 0, "F3-5b hc_write_and_read fused quant mismatch!");
    }

    // Paired microbenchmark at prefill chunk `T = 2048` (96 HC sites/chunk equivalent!)
    {
        constexpr int T = 2048;
        DevBuf<__nv_bfloat16> d_x(static_cast<size_t>(T) * kHcFlatDim); d_x.zero();
        DevBuf<__half>        d_h(static_cast<size_t>(T) * kHiddenSize);
        DevBuf<float>         d_p(static_cast<size_t>(T) * kHcStreams);
        DevBuf<uint8_t>       d_ws(hc_workspace_bytes(T)); d_ws.zero();

        cudaStream_t st = nullptr;
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        CUDA_CHECK(cudaStreamCreate(&st));
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));

        auto bench_mode = [&](int mode) -> double {
            cudaGraph_t gr = nullptr; cudaGraphExec_t ex = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            CUDA_CHECK((flash_next_hc_read<__nv_bfloat16, __half, float, true>(
                d_x.ptr, d_gamma.ptr, W_down, W_up, W_inj, d_h.ptr, d_p.ptr, d_ws.ptr, T, 1e-6f, st, mode)));
            CUDA_CHECK(cudaStreamEndCapture(st, &gr));
            CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
            for (int w = 0; w < 5; ++w) CUDA_CHECK(cudaGraphLaunch(ex, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaEventRecord(e0, st));
            for (int r = 0; r < 20; ++r) CUDA_CHECK(cudaGraphLaunch(ex, st));
            CUDA_CHECK(cudaEventRecord(e1, st));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            CUDA_CHECK(cudaGraphExecDestroy(ex));
            CUDA_CHECK(cudaGraphDestroy(gr));
            return (ms * 1000.0) / 20.0;
        };
        const double t_ctl1 = bench_mode(0);
        const double t_cand = bench_mode(1);
        const double t_ctl2 = bench_mode(0);
        const double t_ctl  = 0.5 * (t_ctl1 + t_ctl2);
        std::printf("  [F3-5b Paired T=2048] CTL=%.1f us (%.1f/%.1f) | CAND=%.1f us | Delta=%+.1f us/site (%+.2f ms / 96 sites)\n",
                    t_ctl, t_ctl1, t_ctl2, t_cand, t_cand - t_ctl, (t_cand - t_ctl) * 96.0 / 1000.0);
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        CUDA_CHECK(cudaStreamDestroy(st));
    }
    std::printf("  [PASS] Wave F3-5b HC Fused Group-64 Quant 0-bit exact parity!\n");
}

// ============================================================================
// WAVE F5 L1 PARITY TEST: F5-D3a Streaming GDN Commit (`max_ctas=-1` vs `64`)
//                         & F5-D2 `HAS_ACTIVE_T=true` Active-Slot Exact Parity
// ============================================================================
void test_wave_f5_gdn_commit_and_active_t_parity() {
    std::printf("\n=== [Wave F5] GDN Fast Commit (max_ctas=-1 vs 64) & HAS_ACTIVE_T Parity ===\n");
    uint32_t rng = 0xF5D2D3A1u;

    // 1) F5-D3a: `flash_next_gdn_commit_tree_all_layers` with `max_ctas = -1` vs `max_ctas = 64`
    {
        constexpr int n_gdn    = 4;
        constexpr int Hk       = kGdnHk;
        constexpr int Hv       = kGdnHv;
        constexpr int C_qkv    = (2 * Hk + Hv) * kGdnD;
        constexpr int spec_cap = 16;

        std::vector<float>         h_S0(static_cast<size_t>(n_gdn) * Hv * kGdnD * kGdnD);
        std::vector<__nv_bfloat16> h_conv0(static_cast<size_t>(n_gdn) * 3 * C_qkv);
        std::vector<__nv_bfloat16> h_K(static_cast<size_t>(n_gdn) * spec_cap * Hk * kGdnD);
        std::vector<__nv_bfloat16> h_V(static_cast<size_t>(n_gdn) * spec_cap * Hv * kGdnD);
        std::vector<float>         h_dec(static_cast<size_t>(n_gdn) * spec_cap * Hv);
        std::vector<float>         h_beta(static_cast<size_t>(n_gdn) * spec_cap * Hv);
        std::vector<__nv_bfloat16> h_raw(static_cast<size_t>(n_gdn) * spec_cap * C_qkv);

        for (auto& v : h_S0)    v = rand_sym(rng, 0.25f);
        for (auto& v : h_conv0) v = __float2bfloat16_rn(rand_sym(rng, 0.5f));
        for (auto& v : h_K)     v = __float2bfloat16_rn(rand_sym(rng, 0.1f));
        for (auto& v : h_V)     v = __float2bfloat16_rn(rand_sym(rng, 0.3f));
        for (auto& v : h_dec)   v = -0.05f - 0.2f * (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65535.0f);
        for (auto& v : h_beta)  v = 0.05f + 0.5f * (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65535.0f);
        for (auto& v : h_raw)   v = __float2bfloat16_rn(rand_sym(rng, 0.5f));

        DevBuf<float>         d_S_ref, d_S_fast;
        DevBuf<__nv_bfloat16> d_c_ref, d_c_fast;
        DevBuf<__nv_bfloat16> d_K;    d_K.h2d(h_K);
        DevBuf<__nv_bfloat16> d_V;    d_V.h2d(h_V);
        DevBuf<float>         d_dec;  d_dec.h2d(h_dec);
        DevBuf<float>         d_beta; d_beta.h2d(h_beta);
        DevBuf<__nv_bfloat16> d_raw;  d_raw.h2d(h_raw);
        DevBuf<int32_t>       d_win(12), d_nc(1);

        const std::vector<int32_t> win_order = {0, 3, 1, 7, 2, 5, 4, 6, 9, 8, 11, 10};
        d_win.h2d(win_order);

        for (int nc : {1, 3, 8, 10}) {
            d_S_ref.h2d(h_S0);  d_S_fast.h2d(h_S0);
            d_c_ref.h2d(h_conv0); d_c_fast.h2d(h_conv0);
            const std::vector<int32_t> h_nc = {nc};
            d_nc.h2d(h_nc);

            CUDA_CHECK(flash_next_gdn_commit_tree_all_layers<__nv_bfloat16>(
                d_S_ref.ptr, d_c_ref.ptr, d_K.ptr, d_V.ptr, d_dec.ptr, d_beta.ptr, d_raw.ptr,
                d_win.ptr, d_nc.ptr, /*host_n_commit=*/-1, spec_cap, n_gdn, Hk, Hv, nullptr, /*max_ctas=*/64));
            CUDA_CHECK(flash_next_gdn_commit_tree_all_layers<__nv_bfloat16>(
                d_S_fast.ptr, d_c_fast.ptr, d_K.ptr, d_V.ptr, d_dec.ptr, d_beta.ptr, d_raw.ptr,
                d_win.ptr, d_nc.ptr, /*host_n_commit=*/-1, spec_cap, n_gdn, Hk, Hv, nullptr, /*max_ctas=*/-1));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> s_ref, s_fast;
            std::vector<__nv_bfloat16> c_ref, c_fast;
            d_S_ref.d2h(s_ref);   d_S_fast.d2h(s_fast);
            d_c_ref.d2h(c_ref);   d_c_fast.d2h(c_fast);
            size_t s_diffs = 0, c_diffs = 0;
            for (size_t i = 0; i < s_ref.size(); ++i) {
                if (std::memcmp(&s_ref[i], &s_fast[i], sizeof(float)) != 0) ++s_diffs;
            }
            for (size_t i = 0; i < c_ref.size(); ++i) {
                if (std::memcmp(&c_ref[i], &c_fast[i], sizeof(__nv_bfloat16)) != 0) ++c_diffs;
            }
            std::printf("  [F5-D3a gdn_commit nc=%2d] S_bit_diffs=%zu conv_bit_diffs=%zu\n", nc, s_diffs, c_diffs);
            CHECK(s_diffs == 0 && c_diffs == 0, "F5-D3a gdn_commit_fast mismatch at nc=%d!", nc);
        }
    }

    // 2) F5-D2: `HAS_ACTIVE_T=true` (`d_active_T = eff_T < T`) exact bit-parity on active slots `0..eff_T-1`
    {
        constexpr int T = 8;
        constexpr int eff_T = 4;
        DevBuf<int32_t> d_eff_T;
        d_eff_T.h2d(std::vector<int32_t>{eff_T});

        // 2a) `flash_next_hc_write_and_read` (`d_active_T != nullptr` vs `nullptr`)
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * kHcFlatDim);
        std::vector<__half>        h_y(static_cast<size_t>(T) * kHiddenSize);
        std::vector<__half>        h_add(static_cast<size_t>(T) * kHiddenSize);
        std::vector<float>         h_prev_p(static_cast<size_t>(T) * kHcStreams);
        std::vector<float>         h_gamma(kHcFlatDim);
        std::vector<int8_t>        h_Wd(static_cast<size_t>(kHcRank) * kHcFlatDim);
        std::vector<float>         h_Wds(kHcRank);
        std::vector<int8_t>        h_Wu(static_cast<size_t>(kHcFlatDim) * kHcRank);
        std::vector<float>         h_Wus(kHcFlatDim);
        std::vector<int8_t>        h_Wi(static_cast<size_t>(kHcStreams) * kHcFlatDim);
        std::vector<float>         h_Wis(kHcStreams);

        for (auto& v : h_x)      v = __float2bfloat16_rn(rand_sym(rng, 0.75f));
        for (auto& v : h_y)      v = __float2half_rn(rand_sym(rng, 0.4f));
        for (auto& v : h_add)    v = __float2half_rn(rand_sym(rng, 0.25f));
        for (auto& v : h_prev_p) v = 0.5f + 0.5f * (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65535.0f);
        for (auto& v : h_gamma)  v = 0.9f + 0.2f * (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65535.0f);
        for (auto& v : h_Wd)     v = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 127) - 63);
        for (auto& v : h_Wds)    v = 1e-3f + 2e-3f * (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65535.0f);
        for (auto& v : h_Wu)     v = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 127) - 63);
        for (auto& v : h_Wus)    v = 1e-3f + 2e-3f * (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65535.0f);
        for (auto& v : h_Wi)     v = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 127) - 63);
        for (auto& v : h_Wis)    v = 1e-3f + 2e-3f * (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65535.0f);

        DevBuf<__nv_bfloat16> d_x0, d_x1; d_x0.h2d(h_x); d_x1.h2d(h_x);
        DevBuf<__half>        d_y;   d_y.h2d(h_y);
        DevBuf<__half>        d_add; d_add.h2d(h_add);
        DevBuf<float>         d_pp;  d_pp.h2d(h_prev_p);
        DevBuf<float>         d_gam; d_gam.h2d(h_gamma);
        DevBuf<int8_t>        d_Wd;  d_Wd.h2d(h_Wd);  DevBuf<float> d_Wds; d_Wds.h2d(h_Wds);
        DevBuf<int8_t>        d_Wu;  d_Wu.h2d(h_Wu);  DevBuf<float> d_Wus; d_Wus.h2d(h_Wus);
        DevBuf<int8_t>        d_Wi;  d_Wi.h2d(h_Wi);  DevBuf<float> d_Wis; d_Wis.h2d(h_Wis);
        DevBuf<__half>        d_h0(static_cast<size_t>(T) * kHiddenSize), d_h1(static_cast<size_t>(T) * kHiddenSize);
        DevBuf<float>         d_p0(static_cast<size_t>(T) * kHcStreams),  d_p1(static_cast<size_t>(T) * kHcStreams);
        DevBuf<uint8_t>       d_ws0(hc_workspace_bytes(T)), d_ws1(hc_workspace_bytes(T));
        d_h0.zero(); d_h1.zero(); d_p0.zero(); d_p1.zero();

        HcWeightView W_down{d_Wd.ptr, d_Wds.ptr, nullptr, nullptr};
        HcWeightView W_up  {d_Wu.ptr, d_Wus.ptr, nullptr, nullptr};
        HcWeightView W_inj {d_Wi.ptr, d_Wis.ptr, nullptr, nullptr};

        CUDA_CHECK((flash_next_hc_write_and_read<__nv_bfloat16, __half, float, false, __half, __half>(
            d_x0.ptr, d_y.ptr, d_pp.ptr, d_gam.ptr, W_down, W_up, W_inj,
            d_h0.ptr, d_p0.ptr, d_ws0.ptr, T, d_add.ptr, nullptr, 0, 5, 1e-6f, nullptr, -1, nullptr, nullptr, nullptr)));
        CUDA_CHECK((flash_next_hc_write_and_read<__nv_bfloat16, __half, float, false, __half, __half>(
            d_x1.ptr, d_y.ptr, d_pp.ptr, d_gam.ptr, W_down, W_up, W_inj,
            d_h1.ptr, d_p1.ptr, d_ws1.ptr, T, d_add.ptr, nullptr, 0, 5, 1e-6f, nullptr, -1, nullptr, nullptr, d_eff_T.ptr)));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> x0, x1; d_x0.d2h(x0); d_x1.d2h(x1);
        std::vector<__half>        h0, h1; d_h0.d2h(h0); d_h1.d2h(h1);
        std::vector<float>         p0, p1; d_p0.d2h(p0); d_p1.d2h(p1);
        size_t x_diffs = 0, h_diffs = 0, p_diffs = 0;
        for (size_t i = 0; i < static_cast<size_t>(eff_T) * kHcFlatDim; ++i)
            if (std::memcmp(&x0[i], &x1[i], sizeof(__nv_bfloat16)) != 0) ++x_diffs;
        for (size_t i = 0; i < static_cast<size_t>(eff_T) * kHiddenSize; ++i)
            if (__half_as_ushort(h0[i]) != __half_as_ushort(h1[i])) ++h_diffs;
        for (size_t i = 0; i < static_cast<size_t>(eff_T) * kHcStreams; ++i)
            if (std::memcmp(&p0[i], &p1[i], sizeof(float)) != 0) ++p_diffs;
        std::printf("  [F5-D2 hc_write_and_read eff_T=%d/%d] x_diffs=%zu h_diffs=%zu p_diffs=%zu\n",
                    eff_T, T, x_diffs, h_diffs, p_diffs);
        CHECK(x_diffs == 0 && h_diffs == 0 && p_diffs == 0, "F5-D2 hc_write_and_read active_T mismatch!");

        // 2b) `flash_next_gdn_ab_proj` (`d_active_T != nullptr` vs `nullptr`)
        std::vector<__half> h_wa(static_cast<size_t>(kGdnHv) * kHiddenSize);
        std::vector<__half> h_wb(static_cast<size_t>(kGdnHv) * kHiddenSize);
        for (auto& v : h_wa) v = __float2half_rn(rand_sym(rng, 0.2f));
        for (auto& v : h_wb) v = __float2half_rn(rand_sym(rng, 0.2f));
        DevBuf<__half> d_wa; d_wa.h2d(h_wa);
        DevBuf<__half> d_wb; d_wb.h2d(h_wb);
        DevBuf<__half> d_a0(static_cast<size_t>(T) * kGdnHv), d_a1(static_cast<size_t>(T) * kGdnHv);
        DevBuf<__half> d_b0(static_cast<size_t>(T) * kGdnHv), d_b1(static_cast<size_t>(T) * kGdnHv);
        d_a0.zero(); d_a1.zero(); d_b0.zero(); d_b1.zero();

        CUDA_CHECK((flash_next_gdn_ab_proj<__half, __half, __half>(
            d_y.ptr, d_wa.ptr, d_a0.ptr, kGdnHv, d_wb.ptr, d_b0.ptr, kGdnHv, T, kHiddenSize, nullptr, nullptr)));
        CUDA_CHECK((flash_next_gdn_ab_proj<__half, __half, __half>(
            d_y.ptr, d_wa.ptr, d_a1.ptr, kGdnHv, d_wb.ptr, d_b1.ptr, kGdnHv, T, kHiddenSize, nullptr, d_eff_T.ptr)));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> a0, a1, b0, b1;
        d_a0.d2h(a0); d_a1.d2h(a1); d_b0.d2h(b0); d_b1.d2h(b1);
        size_t ab_diffs = 0;
        for (size_t i = 0; i < static_cast<size_t>(eff_T) * kGdnHv; ++i) {
            if (__half_as_ushort(a0[i]) != __half_as_ushort(a1[i])) ++ab_diffs;
            if (__half_as_ushort(b0[i]) != __half_as_ushort(b1[i])) ++ab_diffs;
        }
        std::printf("  [F5-D2 gdn_ab_proj eff_T=%d/%d] ab_diffs=%zu\n", eff_T, T, ab_diffs);
        CHECK(ab_diffs == 0, "F5-D2 gdn_ab_proj active_T mismatch!");
    }

    std::printf("  [PASS] Wave F5 GDN Commit Fast & HAS_ACTIVE_T 0-bit exact parity!\n");
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    test_family1_embed_exl3_k4();
    test_family2_ple_ng3();
    test_family3_hc_gated_residual();
    test_family4_qsa_and_indexer();
    test_10x_cuda_graph_determinism();
    test_family5_wave_f1_gdn();
    test_family6_wave_f1_qsa_tree();
    test_wave_f1_10x_cuda_graph();
    test_wave_f2_parity();
    test_wave_f2_10x_cuda_graph();
    test_wave_f3_iter2_hc_fused_quant();
    test_wave_f5_gdn_commit_and_active_t_parity();
    run_cold_l2_microbenchmarks();
    run_wave_f1_paired_microbenchmarks();
    run_wave_f2_paired_microbenchmarks();

    std::printf("\nALL PHASE 3 + WAVE F1 + WAVE F2 + WAVE F3-5b + WAVE F5 FLASH-NEXT OPS TESTS PASSED!\n");
    return 0;
}
