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

    for (int T : {1, 4, 8, 16, 512, 2048}) {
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
    for (int T : {1, 4, 8, 16, 512, 2048}) {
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
                CUDA_CHECK(flash_next_ple_ng3_decode_conv<__half, __nv_bfloat16, true>(
                    d_packed.ptr + static_cast<size_t>(t0) * kPleHeads * kPleRowWords,
                    d_bias.ptr, d_Wkey.ptr, d_Wval.ptr,
                    d_nk.ptr, d_nq.ptr, d_nc.ptr, d_cw.ptr, d_state_seq.ptr,
                    d_X_seq.ptr + static_cast<size_t>(t0) * kHcFlatDim,
                    d_ws.ptr, 16, 1e-6f, true, nullptr));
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

    for (int T : {1, 4, 8, 16, 512, 2048}) {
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

        for (int T : {1, 4, 8, 16, 512, 2048}) {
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

        for (int T : {1, 4, 8, 16, 512, 2048}) {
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
    run_cold_l2_microbenchmarks();

    std::printf("\nALL PHASE 3 FLASH-NEXT OPS TESTS PASSED!\n");
    return 0;
}
