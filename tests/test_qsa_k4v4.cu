// Standalone H256-Rotated K4V4 QSA KV Cache Unit Test, Accuracy Gate,
// 10x CUDA-Graph Determinism & Cold-L2 Benchmark vs K8V8 (`test_qsa_k4v4.cu`)
//
// Build (sm_120a, CUDA 13.2):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas=-v -Xcompiler "/EHsc /utf-8" \
//        -Itools/optc-engine/include -Itools/optc-engine/kernels \
//        tools/optc-engine/tests/test_qsa_k4v4.cu -o test_qsa_k4v4.exe

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "qsa_k4v4.cuh"
#include "qsa_prefill_k8v8.cuh"
#include "qsa_flash_decode.cuh"

using namespace optc::kernels;

#define CK(call) do {                                                        \
    cudaError_t err__ = (call);                                              \
    if (err__ != cudaSuccess) {                                              \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n",                     \
                     cudaGetErrorString(err__), __FILE__, __LINE__);         \
        std::exit(1);                                                        \
    }                                                                        \
} while (0)

namespace {

// ============================================================================
// L2 Cache Flusher (128 MiB > RTX 5090 96 MiB L2)
// ============================================================================
__global__ void l2_flush_kernel(uint4* __restrict__ buf, size_t n_u4, uint32_t salt) {
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4 v = make_uint4(salt, salt ^ 0x9e3779b9u, salt + 1u, salt ^ 0x85ebca6bu);
    for (size_t i = idx; i < n_u4; i += stride) buf[i] = v;
}

struct L2Flusher {
    uint4*   d_buf = nullptr;
    size_t   n_u4  = 0;
    uint32_t ctr   = 1;

    void init(size_t bytes = 128ULL * 1024ULL * 1024ULL) {
        n_u4 = bytes / sizeof(uint4);
        CK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4)));
        CK(cudaMemset(d_buf, 0, n_u4 * sizeof(uint4)));
    }
    void flush(cudaStream_t st = nullptr) {
        l2_flush_kernel<<<1024, 256, 0, st>>>(d_buf, n_u4, ctr++);
    }
    void destroy() {
        if (d_buf) { cudaFree(d_buf); d_buf = nullptr; }
    }
};

template <typename Fn>
double bench_cold_l2_us(L2Flusher& flusher, Fn&& fn, int warmup = 3, int iters = 11) {
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    for (int i = 0; i < warmup; ++i) {
        flusher.flush();
        fn();
    }
    CK(cudaDeviceSynchronize());
    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        flusher.flush();
        CK(cudaEventRecord(ev0));
        fn();
        CK(cudaEventRecord(ev1));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

// ============================================================================
// Comparison Utilities
// ============================================================================
struct DiffStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    double cos_sim = 1.0;
    int    nan_inf = 0;
};

static DiffStats compare_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    DiffStats s{};
    double dot = 0.0, na = 0.0, nb = 0.0, d2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float fx = ref[i], fy = got[i];
        if (!std::isfinite(fx) || !std::isfinite(fy)) { ++s.nan_inf; continue; }
        const double x = fx, y = fy;
        const double d = std::fabs(x - y);
        if (d > s.max_abs) s.max_abs = d;
        d2  += d * d;
        dot += x * y;
        na  += x * x;
        nb  += y * y;
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    s.cos_sim = (den > 0.0) ? (dot / den) : ((na == 0.0 && nb == 0.0) ? 1.0 : 0.0);
    s.rel_l2  = std::sqrt(d2) / (std::sqrt(na) + 1e-12);
    return s;
}

static std::vector<float> download_bf16_as_f32(const __nv_bfloat16* d_ptr, size_t n) {
    std::vector<__nv_bfloat16> h(n);
    CK(cudaMemcpy(h.data(), d_ptr, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = __bfloat162float(h[i]);
    return out;
}

static std::vector<float> download_fp16_as_f32(const __half* d_ptr, size_t n) {
    std::vector<__half> h(n);
    CK(cudaMemcpy(h.data(), d_ptr, n * sizeof(__half), cudaMemcpyDeviceToHost));
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = __half2float(h[i]);
    return out;
}

static size_t count_diff_bits(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint8_t x = a[i] ^ b[i];
        while (x) { diff += (x & 1u); x >>= 1; }
    }
    return diff;
}

// ============================================================================
// GPU Test Kernels for H256 Algebraic Identities & Exact FP32 BF16 Attention Reference
// ============================================================================
__global__ void test_wht256_identities_kernel(
    const float* __restrict__ x_in,
    float* __restrict__ out_h256_h256,
    float* __restrict__ out_h64_h256,
    float* __restrict__ out_h4_i64,
    float* __restrict__ out_4warp_h256,
    int N_vecs
) {
    const int row  = blockIdx.x;
    if (row >= N_vecs) return;
    const int tid  = threadIdx.x; // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Warp 0 tests 1-warp 8-dims/lane identities: H256(H256(x)) and H64(H256(x)) vs (H4 x I_64)(x)
    if (warp == 0) {
        float v0[8], v1[8], v2[8];
        const float* xp = x_in + static_cast<size_t>(row) * 256 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v0[i] = v1[i] = v2[i] = xp[i];

        // 1) H256(H256(x)) == x
        qsa_k4v4_detail::wht256_warp_8(v0, lane);
        qsa_k4v4_detail::wht256_warp_8(v0, lane);

        // 2) Explicit H64(H256(x))
        qsa_k4v4_detail::wht256_warp_8(v1, lane);
        qsa_k4v4_detail::wht64_warp_8(v1, lane);

        // 3) Simplified (H4 x I_64)(x)
        qsa_k4v4_detail::wht4_x_i64_warp_8(v2, lane);

        float* p0 = out_h256_h256 + static_cast<size_t>(row) * 256 + lane * 8;
        float* p1 = out_h64_h256  + static_cast<size_t>(row) * 256 + lane * 8;
        float* p2 = out_h4_i64    + static_cast<size_t>(row) * 256 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p0[i] = v0[i];
            p1[i] = v1[i];
            p2[i] = v2[i];
        }
    }

    // All 4 warps test 4-warp H256 (as in reduce_gate_k4v4) vs 1-warp H256
    __shared__ float sh_o[256];
    const float* xp2 = x_in + static_cast<size_t>(row) * 256;
    float o0 = xp2[tid * 2 + 0];
    float o1 = xp2[tid * 2 + 1];
    qsa_k4v4_detail::wht64_warp_2_unscaled(o0, o1, lane);
    sh_o[tid * 2 + 0] = o0 * 0.0625f;
    sh_o[tid * 2 + 1] = o1 * 0.0625f;
    __syncthreads();
    const int j = lane * 2;
    const float2 q0 = *reinterpret_cast<const float2*>(&sh_o[  0 + j]);
    const float2 q1 = *reinterpret_cast<const float2*>(&sh_o[ 64 + j]);
    const float2 q2 = *reinterpret_cast<const float2*>(&sh_o[128 + j]);
    const float2 q3 = *reinterpret_cast<const float2*>(&sh_o[192 + j]);
    const float s0 = (warp & 1) ? -1.0f : 1.0f;
    const float s1 = (warp & 2) ? -1.0f : 1.0f;
    float y0 = (q0.x + s0 * q1.x) + s1 * (q2.x + s0 * q3.x);
    float y1 = (q0.y + s0 * q1.y) + s1 * (q2.y + s0 * q3.y);
    // Apply 1-warp H256 again on the 4-warp result? No, store direct 4-warp H256 and compare against CPU H256!
    out_4warp_h256[static_cast<size_t>(row) * 256 + tid * 2 + 0] = y0;
    out_4warp_h256[static_cast<size_t>(row) * 256 + tid * 2 + 1] = y1;
}

// Exact FP32 Reference Attention reading BF16 Q, K_pages_bf16, V_pages_bf16 (dense or sparse!)
// Applies exact FP32 dot, softmax, weighted V, sigmoid(gate), and optional WHT-64!
template <bool FUSE_H64_ROT>
__global__ void exact_fp32_bf16_attn_ref_kernel(
    const __nv_bfloat16* __restrict__ Q,             // [T, Hq, 256]
    const __nv_bfloat16* __restrict__ K_pages_bf16,  // [P, Hkv, 512, 256]
    const __nv_bfloat16* __restrict__ V_pages_bf16,  // [P, Hkv, 512, 256]
    const int32_t* __restrict__ page_table,          // [max_pages]
    const int32_t* __restrict__ pos_ids,             // [T]
    const int32_t* __restrict__ sparse_blocks,       // [T, n_sparse_blocks] or nullptr
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,          // [T, gate_row_stride] or nullptr
    int gate_row_stride,
    float* __restrict__ Y_f32,                       // [T, Hq, 256] exact FP32 output
    int T, int Hq, int Hkv, float scale
) {
    const int t    = blockIdx.x;
    const int hq   = blockIdx.y;
    const int lane = threadIdx.x; // 32 threads = 1 warp, 8 dims/lane!
    if (t >= T || hq >= Hq) return;

    const int gqa = Hq / Hkv;
    const int hkv = hq / gqa;
    const int causal_len = pos_ids[t] + 1;
    const bool use_sparse = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks  = use_sparse ? n_sparse_blocks : ((causal_len + 3) >> 2);
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;

    float qf[8];
    const size_t q_off = (static_cast<size_t>(t) * Hq + hq) * 256 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) qf[i] = __bfloat162float(Q[q_off + i]) * scale;

    float o8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int bi = 0; bi < total_blks; ++bi) {
        const int blk_id = use_sparse ? sblk_row[bi] : bi;
        if (blk_id < 0) continue;
        const int base_pos = blk_id << 2;
        if (base_pos >= causal_len) continue;
        const int page_id = page_table[blk_id >> 7];
        const int slot0   = (blk_id & 127) << 2;

        for (int j = 0; j < 4; ++j) {
            const int kp = base_pos + j;
            if (kp >= causal_len) break;
            const size_t kv_off = (((static_cast<size_t>(page_id) * Hkv + hkv) * 512) + (slot0 + j)) * 256 + lane * 8;
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot += qf[i] * __bfloat162float(K_pages_bf16[kv_off + i]);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);

            const float m_new   = fmaxf(m_i, dot);
            const float exp_old = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float w       = expf(dot - m_new);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                o8[i] = o8[i] * exp_old + w * __bfloat162float(V_pages_bf16[kv_off + i]);
            }
            l_i = l_i * exp_old + w;
            m_i = m_new;
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] *= inv_l;

    if (gate != nullptr) {
        const size_t g_off = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * 256 + lane * 8)
            : q_off;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float gf = __bfloat162float(gate[g_off + i]);
            o8[i] *= (1.0f / (1.0f + expf(-gf)));
        }
    }

    if constexpr (FUSE_H64_ROT) {
        qsa_k4v4_detail::wht64_warp_8(o8, lane, 1.0f);
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) Y_f32[q_off + i] = o8[i];
}

// ============================================================================
// Heavy-Tailed Outlier QG / KV Generator (10x Outlier Channels Mimicking Qwen4 QSA!)
//   - Realistic transformer hidden-state structure (anisotropic head direction +
//     low-rank token-dependent semantic basis + Gaussian variation)
//   - PLUS 8 persistent 10x outlier channels per 256-dim head!
// ============================================================================
__global__ void fill_heavy_tailed_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    size_t n_rows,
    int row_stride,
    int head_dim,
    uint32_t seed,
    float outlier_mult,
    int structured_mode
) {
    const size_t idx   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = n_rows * static_cast<size_t>(row_stride);
    if (idx >= total) return;

    const int row = static_cast<int>(idx / static_cast<size_t>(row_stride));
    const int col = static_cast<int>(idx % static_cast<size_t>(row_stride));
    const int h   = col / head_dim;
    const int d   = col % head_dim;

    // Fast stateless hash -> Box-Muller approximate Gaussian
    uint32_t h1 = static_cast<uint32_t>(idx) ^ seed;
    h1 ^= h1 >> 16; h1 *= 0x7feb352du; h1 ^= h1 >> 15; h1 *= 0x846ca68bu; h1 ^= h1 >> 16;
    uint32_t h2 = h1 ^ 0x9e3779b9u;
    h2 ^= h2 >> 16; h2 *= 0x45d9f3bu; h2 ^= h2 >> 16;
    const float u1 = (static_cast<float>(h1 & 0xFFFFu) + 1.0f) * (1.0f / 65537.0f);
    const float u2 = (static_cast<float>(h2 & 0xFFFFu) + 1.0f) * (1.0f / 65537.0f);
    const float g  = sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);

    float base = g * 0.45f;
    if (structured_mode) {
        // Realistic anisotropic LLM head subspace (rank-4 token-modulated + persistent head mean)
        const float df = static_cast<float>(d);
        const float hf = static_cast<float>(h + 1);
        const float rf = static_cast<float>(row + (seed & 1023u));
        const float head_dir = 0.65f * sinf(df * 0.137f + hf * 1.13f) + 0.40f * cosf(df * 0.293f - hf * 0.71f);
        const float tok_mod  = 0.30f * sinf(rf * 0.031f + hf) * cosf(df * 0.073f + hf * 0.5f)
                             + 0.20f * cosf(rf * 0.019f - hf) * sinf(df * 0.191f + hf * 1.7f);
        base = head_dir + tok_mod + g * 0.20f;
    }

    // 8 persistent 10x outlier channels per 256-dim head (mimicking Qwen4 QSA massive activations!)
    const bool is_outlier = (d == 3 || d == 19 || d == 47 || d == 71 || d == 113 || d == 157 || d == 201 || d == 243);
    const float val = is_outlier ? (base * outlier_mult) : base;
    dst[idx] = __float2bfloat16(val);
}

static void fill_heavy_tailed_gpu(
    __nv_bfloat16* d_buf, size_t n_rows, int row_stride, uint32_t seed,
    float outlier_mult = 10.0f, int structured_mode = 1
) {
    const size_t total = n_rows * static_cast<size_t>(row_stride);
    const int blocks = static_cast<int>((total + 255) / 256);
    fill_heavy_tailed_bf16_kernel<<<blocks, 256>>>(d_buf, n_rows, row_stride, 256, seed, outlier_mult, structured_mode);
}

// ============================================================================
// TEST 1: H256 Self-Inverse & H64(H256(x)) == (H4 x I_64)(x) Algebraic Verification
// ============================================================================
static bool run_test_h256_identities() {
    std::printf("\n=== [TEST 1] H256 Self-Inverse & H64(H256(x)) == (H4 x I_64)(x) ===\n");
    const int N = 256;
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_in(N * 256);
    for (int r = 0; r < N; ++r) {
        for (int d = 0; d < 256; ++d) {
            float v = nd(rng);
            if (d == 3 || d == 71 || d == 157 || d == 243) v *= 10.0f; // 10x outliers
            h_in[r * 256 + d] = v;
        }
    }

    // CPU exact Sylvester H256 reference for cross-checking 4-warp H256
    std::vector<float> h_cpu_h256 = h_in;
    for (int r = 0; r < N; ++r) {
        float* row = h_cpu_h256.data() + r * 256;
        for (int stride = 1; stride < 256; stride <<= 1) {
            for (int i = 0; i < 256; i += stride * 2) {
                for (int j = 0; j < stride; ++j) {
                    const float a = row[i + j], b = row[i + j + stride];
                    row[i + j]          = a + b;
                    row[i + j + stride] = a - b;
                }
            }
        }
        for (int d = 0; d < 256; ++d) row[d] *= 0.0625f;
    }

    float *d_in, *d_hh, *d_h64h256, *d_h4i64, *d_4w;
    CK(cudaMalloc(&d_in,      N * 256 * sizeof(float)));
    CK(cudaMalloc(&d_hh,      N * 256 * sizeof(float)));
    CK(cudaMalloc(&d_h64h256, N * 256 * sizeof(float)));
    CK(cudaMalloc(&d_h4i64,   N * 256 * sizeof(float)));
    CK(cudaMalloc(&d_4w,      N * 256 * sizeof(float)));
    CK(cudaMemcpy(d_in, h_in.data(), N * 256 * sizeof(float), cudaMemcpyHostToDevice));

    test_wht256_identities_kernel<<<N, 128>>>(d_in, d_hh, d_h64h256, d_h4i64, d_4w, N);
    CK(cudaDeviceSynchronize());

    std::vector<float> h_hh(N * 256), h_h64h256(N * 256), h_h4i64(N * 256), h_4w(N * 256);
    CK(cudaMemcpy(h_hh.data(),      d_hh,      N * 256 * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_h64h256.data(), d_h64h256, N * 256 * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_h4i64.data(),   d_h4i64,   N * 256 * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_4w.data(),      d_4w,      N * 256 * sizeof(float), cudaMemcpyDeviceToHost));

    const DiffStats st_inv  = compare_f32(h_in, h_hh);
    const DiffStats st_fus  = compare_f32(h_h64h256, h_h4i64);
    const DiffStats st_4w   = compare_f32(h_cpu_h256, h_4w);

    std::printf("  H256(H256(x)) vs x              : max_abs=%.3e  cos=%.7f  rel_l2=%.3e\n",
                st_inv.max_abs, st_inv.cos_sim, st_inv.rel_l2);
    std::printf("  H64(H256(x)) vs (H4 x I_64)(x)  : max_abs=%.3e  cos=%.7f  rel_l2=%.3e\n",
                st_fus.max_abs, st_fus.cos_sim, st_fus.rel_l2);
    std::printf("  4-warp H256 vs CPU exact H256   : max_abs=%.3e  cos=%.7f  rel_l2=%.3e\n",
                st_4w.max_abs, st_4w.cos_sim, st_4w.rel_l2);

    CK(cudaFree(d_in)); CK(cudaFree(d_hh)); CK(cudaFree(d_h64h256)); CK(cudaFree(d_h4i64)); CK(cudaFree(d_4w));

    const bool ok = (st_inv.max_abs < 1e-5 && st_fus.max_abs < 1e-5 && st_4w.max_abs < 1e-5 &&
                     st_inv.cos_sim > 0.9999999 && st_fus.cos_sim > 0.9999999);
    std::printf("  Status: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// TEST 2: scatter_k4v4 + dense_k4v4 (T in {64, 512, 2048}, FUSE_H64_ROT in {0, 1})
//         + Cold-L2 timing vs K8V8 dense prefill
// ============================================================================
static bool run_test_dense(L2Flusher& flusher) {
    std::printf("\n=== [TEST 2] scatter_k4v4 + dense_k4v4 (10x Outlier Channels) + Cold-L2 vs K8V8 ===\n");
    const int Hq = 16, Hkv = 2, D = 256;
    const int C_q = Hq * D, C_kv = Hkv * D;
    const int max_T = 2048;
    const int max_pages = 8; // 8 * 512 = 4096 tokens
    const float scale = 1.0f / std::sqrt(256.0f);

    __nv_bfloat16 *d_QG, *d_KV, *d_Q, *d_Gate_out, *d_spec_kv, *d_K_bf, *d_V_bf, *d_Y_k4, *d_Y_k8;
    uint8_t *d_kv_k4, *d_kv_k8;
    float *d_sc_k4, *d_sc_k8, *d_qgam, *d_kgam, *d_Y_ref;
    int32_t *d_pt, *d_pos;

    CK(cudaMalloc(&d_QG,       static_cast<size_t>(max_T) * 2 * C_q  * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_KV,       static_cast<size_t>(max_T) * 2 * C_kv * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Q,        static_cast<size_t>(max_T) * C_q      * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Gate_out, static_cast<size_t>(max_T) * C_q      * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_spec_kv,  static_cast<size_t>(max_T) * 2 * C_kv * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_K_bf,     static_cast<size_t>(max_pages) * Hkv * 512 * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_V_bf,     static_cast<size_t>(max_pages) * Hkv * 512 * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_kv_k4,    static_cast<size_t>(max_pages) * Hkv * 128 * 1024));
    CK(cudaMalloc(&d_kv_k8,    static_cast<size_t>(max_pages) * Hkv * 128 * 2048));
    CK(cudaMalloc(&d_sc_k4,    static_cast<size_t>(max_pages) * Hkv * 128 * 8 * sizeof(float)));
    CK(cudaMalloc(&d_sc_k8,    static_cast<size_t>(max_pages) * Hkv * 128 * 8 * sizeof(float)));
    CK(cudaMalloc(&d_qgam,     D * sizeof(float)));
    CK(cudaMalloc(&d_kgam,     D * sizeof(float)));
    CK(cudaMalloc(&d_pt,       max_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos,      max_T * sizeof(int32_t)));
    CK(cudaMalloc(&d_Y_k4,     static_cast<size_t>(max_T) * C_q * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_k8,     static_cast<size_t>(max_T) * C_q * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_ref,    static_cast<size_t>(max_T) * C_q * sizeof(float)));

    std::vector<float> h_gam(D);
    for (int d = 0; d < D; ++d) h_gam[d] = 0.8f + 0.4f * std::sin(static_cast<float>(d) * 0.17f);
    CK(cudaMemcpy(d_qgam, h_gam.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kgam, h_gam.data(), D * sizeof(float), cudaMemcpyHostToDevice));

    // Permuted page table
    std::vector<int32_t> h_pt(max_pages);
    for (int p = 0; p < max_pages; ++p) h_pt[p] = (p * 5 + 3) % max_pages;
    CK(cudaMemcpy(d_pt, h_pt.data(), max_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<int32_t> h_pos(max_T);
    for (int t = 0; t < max_T; ++t) h_pos[t] = t;
    CK(cudaMemcpy(d_pos, h_pos.data(), max_T * sizeof(int32_t), cudaMemcpyHostToDevice));

    fill_heavy_tailed_gpu(d_QG, max_T, 2 * C_q,  1001u, 10.0f);
    fill_heavy_tailed_gpu(d_KV, max_T, 2 * C_kv, 2002u, 10.0f);
    CK(cudaDeviceSynchronize());

    bool all_ok = true;
    const int Ts[] = {64, 512, 2048};
    for (int T : Ts) {
        // Scatter K4V4 (+ BF16 reference + Gate_out + spec_kv_save) AND K8V8 for benchmark comparison
        launch_qsa_fused_norm_rope_scatter_k4v4<256, 64>(
            d_QG, d_KV, d_Q, d_qgam, d_kgam, d_K_bf, d_V_bf,
            d_kv_k4, d_sc_k4, d_pt, d_pos, T, Hq, Hkv, 1000000.0f, 1e-6f, nullptr, nullptr,
            d_Gate_out, d_spec_kv);
        launch_qsa_fused_norm_rope_scatter_k8v8<256, 64>(
            d_QG, d_KV, d_Q, d_qgam, d_kgam, nullptr, nullptr,
            d_kv_k8, d_sc_k8, d_pt, d_pos, T, Hq, Hkv);
        CK(cudaDeviceSynchronize());

        // Check Gate_out & spec_kv_save exactness AND BF16->K4V4 page converter on T=512
        if (T == 512) {
            uint8_t* d_kv_conv = nullptr;
            float*   d_sc_conv = nullptr;
            const size_t p_bytes  = static_cast<size_t>(max_pages) * Hkv * 128 * 1024;
            const size_t p_floats = static_cast<size_t>(max_pages) * Hkv * 128 * 8;
            CK(cudaMalloc(&d_kv_conv, p_bytes));
            CK(cudaMalloc(&d_sc_conv, p_floats * sizeof(float)));
            CK(cudaMemset(d_kv_conv, 0, p_bytes));
            CK(cudaMemset(d_sc_conv, 0, p_floats * sizeof(float)));
            qsa_quantize_bf16_pages_to_k4v4_kernel<256><<<dim3(max_pages, Hkv, 128), 128>>>(
                d_K_bf, d_V_bf, d_kv_conv, d_sc_conv, max_pages, Hkv);
            CK(cudaDeviceSynchronize());
            // Compare page h_pt[0] (positions 0..511) against scatter_k4v4 via dense_k4v4!
            launch_qsa_flash_dense_k4v4<256, false>(
                d_Q, reinterpret_cast<const uint32_t*>(d_kv_conv), d_sc_conv, d_pt, d_pos,
                d_QG + C_q, 2 * C_q, d_Y_k8, T, Hq, Hkv, scale);
            launch_qsa_flash_dense_k4v4<256, false>(
                d_Q, reinterpret_cast<const uint32_t*>(d_kv_k4), d_sc_k4, d_pt, d_pos,
                d_QG + C_q, 2 * C_q, d_Y_k4, T, Hq, Hkv, scale);
            CK(cudaDeviceSynchronize());
            auto h_a = download_bf16_as_f32(d_Y_k4, static_cast<size_t>(T) * C_q);
            auto h_b = download_bf16_as_f32(d_Y_k8, static_cast<size_t>(T) * C_q);
            const DiffStats st_c = compare_f32(h_a, h_b);
            std::printf("  bf16->k4v4 page converter parity (T=512): cos=%.7f rel_l2=%.5f [%s]\n",
                        st_c.cos_sim, st_c.rel_l2, st_c.cos_sim >= 0.9999 ? "PASS" : "FAIL");
            if (st_c.cos_sim < 0.9999) all_ok = false;
            CK(cudaFree(d_kv_conv));
            CK(cudaFree(d_sc_conv));
        }
        if (T == 64) {
            std::vector<__nv_bfloat16> h_qg(static_cast<size_t>(T) * 2 * C_q);
            std::vector<__nv_bfloat16> h_go(static_cast<size_t>(T) * C_q);
            std::vector<__nv_bfloat16> h_kv(static_cast<size_t>(T) * 2 * C_kv);
            std::vector<__nv_bfloat16> h_sk(static_cast<size_t>(T) * 2 * C_kv);
            CK(cudaMemcpy(h_qg.data(), d_QG,       h_qg.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_go.data(), d_Gate_out, h_go.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_kv.data(), d_KV,       h_kv.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_sk.data(), d_spec_kv,  h_sk.size() * 2, cudaMemcpyDeviceToHost));
            int gate_mis = 0, sk_mis = 0;
            for (int t = 0; t < T; ++t) {
                for (int c = 0; c < C_q; ++c) {
                    if (std::memcmp(&h_go[t * C_q + c], &h_qg[t * 2 * C_q + C_q + c], 2) != 0) ++gate_mis;
                }
            }
            for (size_t i = 0; i < h_kv.size(); ++i) {
                if (std::memcmp(&h_kv[i], &h_sk[i], 2) != 0) ++sk_mis;
            }
            std::printf("  scatter_k4v4 Gate_out/spec_kv_save check (T=64): gate_mis=%d spec_kv_mis=%d\n",
                        gate_mis, sk_mis);
            if (gate_mis != 0 || sk_mis != 0) all_ok = false;
        }

        for (int fuse_h64 = 0; fuse_h64 <= 1; ++fuse_h64) {
            // Test with gate (production Qwen4) across all T, plus ungated H4xI64 fast-path at T>=512!
            for (int use_gate = 1; use_gate >= ((fuse_h64 && T >= 512) ? 0 : 1); --use_gate) {
                const __nv_bfloat16* g_ptr = use_gate ? (d_QG + C_q) : nullptr;
                const int g_stride = use_gate ? (2 * C_q) : 0;

                if (fuse_h64) {
                    exact_fp32_bf16_attn_ref_kernel<true><<<dim3(T, Hq), 32>>>(
                        d_Q, d_K_bf, d_V_bf, d_pt, d_pos, nullptr, 0, g_ptr, g_stride, d_Y_ref, T, Hq, Hkv, scale);
                    launch_qsa_flash_dense_k4v4<256, true>(
                        d_Q, reinterpret_cast<const uint32_t*>(d_kv_k4), d_sc_k4, d_pt, d_pos,
                        g_ptr, g_stride, d_Y_k4, T, Hq, Hkv, scale);
                } else {
                    exact_fp32_bf16_attn_ref_kernel<false><<<dim3(T, Hq), 32>>>(
                        d_Q, d_K_bf, d_V_bf, d_pt, d_pos, nullptr, 0, g_ptr, g_stride, d_Y_ref, T, Hq, Hkv, scale);
                    launch_qsa_flash_dense_k4v4<256, false>(
                        d_Q, reinterpret_cast<const uint32_t*>(d_kv_k4), d_sc_k4, d_pt, d_pos,
                        g_ptr, g_stride, d_Y_k4, T, Hq, Hkv, scale);
                }
                CK(cudaDeviceSynchronize());

                std::vector<float> h_ref(static_cast<size_t>(T) * C_q);
                CK(cudaMemcpy(h_ref.data(), d_Y_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
                std::vector<float> h_got = fuse_h64
                    ? download_fp16_as_f32(reinterpret_cast<const __half*>(d_Y_k4), static_cast<size_t>(T) * C_q)
                    : download_bf16_as_f32(d_Y_k4, static_cast<size_t>(T) * C_q);

                const DiffStats st = compare_f32(h_ref, h_got);
                const bool pass = (st.nan_inf == 0 && st.cos_sim >= 0.996);
                if (!pass) all_ok = false;

                if (use_gate == 1) {
                    const double us_k4 = bench_cold_l2_us(flusher, [&]() {
                        if (fuse_h64) {
                            launch_qsa_flash_dense_k4v4<256, true>(
                                d_Q, reinterpret_cast<const uint32_t*>(d_kv_k4), d_sc_k4, d_pt, d_pos,
                                g_ptr, g_stride, d_Y_k4, T, Hq, Hkv, scale);
                        } else {
                            launch_qsa_flash_dense_k4v4<256, false>(
                                d_Q, reinterpret_cast<const uint32_t*>(d_kv_k4), d_sc_k4, d_pt, d_pos,
                                g_ptr, g_stride, d_Y_k4, T, Hq, Hkv, scale);
                        }
                    });
                    const double us_k8 = bench_cold_l2_us(flusher, [&]() {
                        if (fuse_h64) {
                            launch_qsa_flash_dense_k8v8_prefill<256, true>(
                                d_Q, reinterpret_cast<const uint32_t*>(d_kv_k8), d_sc_k8, d_pt, d_pos,
                                g_ptr, g_stride, d_Y_k8, T, Hq, Hkv, scale);
                        } else {
                            launch_qsa_flash_dense_k8v8_prefill<256, false>(
                                d_Q, reinterpret_cast<const uint32_t*>(d_kv_k8), d_sc_k8, d_pt, d_pos,
                                g_ptr, g_stride, d_Y_k8, T, Hq, Hkv, scale);
                        }
                    });
                    std::printf("  Dense T=%4d h64=%d gate=%d : cos=%.6f rel_l2=%.5f nan=%d | Cold-L2 K4V4=%7.1f us vs K8V8=%7.1f us (%.2fx) [%s]\n",
                                T, fuse_h64, use_gate, st.cos_sim, st.rel_l2, st.nan_inf,
                                us_k4, us_k8, us_k8 / us_k4, pass ? "PASS" : "FAIL");
                } else {
                    std::printf("  Dense T=%4d h64=%d gate=%d : cos=%.6f rel_l2=%.5f nan=%d (H4xI64 fast-path) [%s]\n",
                                T, fuse_h64, use_gate, st.cos_sim, st.rel_l2, st.nan_inf, pass ? "PASS" : "FAIL");
                }
            }
        }
    }

    CK(cudaFree(d_QG)); CK(cudaFree(d_KV)); CK(cudaFree(d_Q)); CK(cudaFree(d_Gate_out)); CK(cudaFree(d_spec_kv));
    CK(cudaFree(d_K_bf)); CK(cudaFree(d_V_bf)); CK(cudaFree(d_kv_k4)); CK(cudaFree(d_kv_k8));
    CK(cudaFree(d_sc_k4)); CK(cudaFree(d_sc_k8)); CK(cudaFree(d_qgam)); CK(cudaFree(d_kgam));
    CK(cudaFree(d_pt)); CK(cudaFree(d_pos)); CK(cudaFree(d_Y_k4)); CK(cudaFree(d_Y_k8)); CK(cudaFree(d_Y_ref));
    return all_ok;
}

// ============================================================================
// TEST 3: scatter_k4v4 + sparse_k4v4_prefill (T=4096, kv_len=65536, K_blk=512)
//         Accuracy vs exact FP32 sparse reference + Cold-L2 timing vs K8V8 H3
// ============================================================================
static bool run_test_sparse_prefill(L2Flusher& flusher) {
    std::printf("\n=== [TEST 3] scatter_k4v4 + sparse_k4v4_prefill (T=4096, kv_len=65536, K_blk=512) ===\n");
    const int Hq = 16, Hkv = 2, D = 256;
    const int C_q = Hq * D, C_kv = Hkv * D;
    const int T = 4096;
    const int kv_len = 65536;
    const int n_pages = kv_len / 512; // 128 pages
    const int K_blk = 512;            // 512 blocks x 4 tok = 2048 selected KV tokens/query
    const float scale = 1.0f / std::sqrt(256.0f);

    __nv_bfloat16 *d_QG, *d_KV_chunk, *d_Q, *d_K_bf, *d_V_bf, *d_Y_k4, *d_Y_k8;
    uint8_t *d_kv_k4, *d_kv_k8;
    float *d_sc_k4, *d_sc_k8, *d_qgam, *d_kgam, *d_Y_ref;
    int32_t *d_pt, *d_pos_chunk, *d_pos_q, *d_sparse;

    CK(cudaMalloc(&d_QG,        static_cast<size_t>(T) * 2 * C_q  * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_KV_chunk,  static_cast<size_t>(T) * 2 * C_kv * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Q,         static_cast<size_t>(T) * C_q      * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_K_bf,      static_cast<size_t>(n_pages) * Hkv * 512 * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_V_bf,      static_cast<size_t>(n_pages) * Hkv * 512 * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_kv_k4,     static_cast<size_t>(n_pages) * Hkv * 128 * 1024));
    CK(cudaMalloc(&d_kv_k8,     static_cast<size_t>(n_pages) * Hkv * 128 * 2048));
    CK(cudaMalloc(&d_sc_k4,     static_cast<size_t>(n_pages) * Hkv * 128 * 8 * sizeof(float)));
    CK(cudaMalloc(&d_sc_k8,     static_cast<size_t>(n_pages) * Hkv * 128 * 8 * sizeof(float)));
    CK(cudaMalloc(&d_qgam,      D * sizeof(float)));
    CK(cudaMalloc(&d_kgam,      D * sizeof(float)));
    CK(cudaMalloc(&d_pt,        n_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_chunk, T * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_q,     T * sizeof(int32_t)));
    CK(cudaMalloc(&d_sparse,    static_cast<size_t>(T) * K_blk * sizeof(int32_t)));
    CK(cudaMalloc(&d_Y_k4,      static_cast<size_t>(T) * C_q * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_k8,      static_cast<size_t>(T) * C_q * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_ref,     static_cast<size_t>(T) * C_q * sizeof(float)));

    std::vector<float> h_gam(D);
    for (int d = 0; d < D; ++d) h_gam[d] = 0.85f + 0.35f * std::cos(static_cast<float>(d) * 0.13f);
    CK(cudaMemcpy(d_qgam, h_gam.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kgam, h_gam.data(), D * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<int32_t> h_pt(n_pages);
    for (int p = 0; p < n_pages; ++p) h_pt[p] = (p * 37 + 11) % n_pages;
    CK(cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Populate all 65,536 KV positions in chunks of T=4096 via scatter_k4v4 + scatter_k8v8
    std::vector<int32_t> h_pos(T);
    for (int base = 0; base < kv_len; base += T) {
        for (int i = 0; i < T; ++i) h_pos[i] = base + i;
        CK(cudaMemcpy(d_pos_chunk, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        fill_heavy_tailed_gpu(d_QG,       T, 2 * C_q,  3000u + base, 10.0f);
        fill_heavy_tailed_gpu(d_KV_chunk, T, 2 * C_kv, 7000u + base, 10.0f);
        launch_qsa_fused_norm_rope_scatter_k4v4<256, 64>(
            d_QG, d_KV_chunk, d_Q, d_qgam, d_kgam, d_K_bf, d_V_bf,
            d_kv_k4, d_sc_k4, d_pt, d_pos_chunk, T, Hq, Hkv);
        launch_qsa_fused_norm_rope_scatter_k8v8<256, 64>(
            d_QG, d_KV_chunk, d_Q, d_qgam, d_kgam, nullptr, nullptr,
            d_kv_k8, d_sc_k8, d_pt, d_pos_chunk, T, Hq, Hkv);
    }
    // Last chunk (positions 61440..65535) is our active query chunk (d_Q, d_QG)!
    CK(cudaMemcpy(d_pos_q, d_pos_chunk, T * sizeof(int32_t), cudaMemcpyDeviceToDevice));

    // Build shared-G=4 realistic sparse block indices across [0..15359] (plus local window)
    std::mt19937 rng(777u);
    std::vector<int32_t> h_sparse(static_cast<size_t>(T) * K_blk);
    for (int t0 = 0; t0 < T; t0 += 4) {
        const int max_blk = (kv_len - T + t0) / 4; // causal for all 4 tokens in group
        std::vector<int32_t> blks;
        blks.reserve(K_blk);
        // 64 recent local blocks + 448 strided/random global blocks across 65K
        const int n_local = 64;
        for (int i = 0; i < n_local; ++i) blks.push_back(max_blk - n_local + i);
        std::uniform_int_distribution<int> dist(0, max_blk - n_local - 1);
        for (int i = n_local; i < K_blk; ++i) blks.push_back(dist(rng));
        std::sort(blks.begin(), blks.end());
        for (int q = 0; q < 4; ++q) {
            std::memcpy(h_sparse.data() + static_cast<size_t>(t0 + q) * K_blk, blks.data(), K_blk * sizeof(int32_t));
        }
    }
    CK(cudaMemcpy(d_sparse, h_sparse.data(), h_sparse.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());

    bool all_ok = true;
    const int groups[] = {4, 1};
    for (int idx_group : groups) {
        for (int fuse_h64 = 0; fuse_h64 <= 1; ++fuse_h64) {
            const __nv_bfloat16* g_ptr = d_QG + C_q;
            const int g_stride = 2 * C_q;

            // Compute exact FP32 reference on first 256 query tokens (saves test runtime while testing full 65K KV)
            const int T_acc = 256;
            if (fuse_h64) {
                exact_fp32_bf16_attn_ref_kernel<true><<<dim3(T_acc, Hq), 32>>>(
                    d_Q, d_K_bf, d_V_bf, d_pt, d_pos_q, d_sparse, K_blk, g_ptr, g_stride, d_Y_ref, T_acc, Hq, Hkv, scale);
                launch_qsa_flash_sparse_k4v4_prefill<256, true>(
                    d_Q, reinterpret_cast<const uint32_t*>(d_kv_k4), d_sc_k4, d_pt, d_pos_q,
                    d_sparse, K_blk, g_ptr, g_stride, d_Y_k4, T, Hq, Hkv, scale, idx_group);
            } else {
                exact_fp32_bf16_attn_ref_kernel<false><<<dim3(T_acc, Hq), 32>>>(
                    d_Q, d_K_bf, d_V_bf, d_pt, d_pos_q, d_sparse, K_blk, g_ptr, g_stride, d_Y_ref, T_acc, Hq, Hkv, scale);
                launch_qsa_flash_sparse_k4v4_prefill<256, false>(
                    d_Q, reinterpret_cast<const uint32_t*>(d_kv_k4), d_sc_k4, d_pt, d_pos_q,
                    d_sparse, K_blk, g_ptr, g_stride, d_Y_k4, T, Hq, Hkv, scale, idx_group);
            }
            CK(cudaDeviceSynchronize());

            std::vector<float> h_ref(static_cast<size_t>(T_acc) * C_q);
            CK(cudaMemcpy(h_ref.data(), d_Y_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> h_got = fuse_h64
                ? download_fp16_as_f32(reinterpret_cast<const __half*>(d_Y_k4), static_cast<size_t>(T_acc) * C_q)
                : download_bf16_as_f32(d_Y_k4, static_cast<size_t>(T_acc) * C_q);

            const DiffStats st = compare_f32(h_ref, h_got);
            const bool pass = (st.nan_inf == 0 && st.cos_sim >= 0.996);
            if (!pass) all_ok = false;

            const double us_k4 = bench_cold_l2_us(flusher, [&]() {
                if (fuse_h64) {
                    launch_qsa_flash_sparse_k4v4_prefill<256, true>(
                        d_Q, reinterpret_cast<const uint32_t*>(d_kv_k4), d_sc_k4, d_pt, d_pos_q,
                        d_sparse, K_blk, g_ptr, g_stride, d_Y_k4, T, Hq, Hkv, scale, idx_group);
                } else {
                    launch_qsa_flash_sparse_k4v4_prefill<256, false>(
                        d_Q, reinterpret_cast<const uint32_t*>(d_kv_k4), d_sc_k4, d_pt, d_pos_q,
                        d_sparse, K_blk, g_ptr, g_stride, d_Y_k4, T, Hq, Hkv, scale, idx_group);
                }
            }, 2, 7);
            const double us_k8 = bench_cold_l2_us(flusher, [&]() {
                if (fuse_h64) {
                    launch_qsa_flash_sparse_k8v8_shared_idx<256, true>(
                        d_Q, reinterpret_cast<const uint32_t*>(d_kv_k8), d_sc_k8, d_pt, d_pos_q,
                        d_sparse, K_blk, g_ptr, g_stride, d_Y_k8, T, Hq, Hkv, scale, idx_group);
                } else {
                    launch_qsa_flash_sparse_k8v8_shared_idx<256, false>(
                        d_Q, reinterpret_cast<const uint32_t*>(d_kv_k8), d_sc_k8, d_pt, d_pos_q,
                        d_sparse, K_blk, g_ptr, g_stride, d_Y_k8, T, Hq, Hkv, scale, idx_group);
                }
            }, 2, 7);

            std::printf("  Sparse G=%d h64=%d (T=4096, 65K, K_blk=512): cos=%.6f rel_l2=%.5f nan=%d | Cold-L2 K4V4=%7.2f ms vs K8V8=%7.2f ms (%.2fx) [%s]\n",
                        idx_group, fuse_h64, st.cos_sim, st.rel_l2, st.nan_inf,
                        us_k4 * 1e-3, us_k8 * 1e-3, us_k8 / us_k4, pass ? "PASS" : "FAIL");
        }
    }

    CK(cudaFree(d_QG)); CK(cudaFree(d_KV_chunk)); CK(cudaFree(d_Q));
    CK(cudaFree(d_K_bf)); CK(cudaFree(d_V_bf));
    CK(cudaFree(d_kv_k4)); CK(cudaFree(d_kv_k8)); CK(cudaFree(d_sc_k4)); CK(cudaFree(d_sc_k8));
    CK(cudaFree(d_qgam)); CK(cudaFree(d_kgam)); CK(cudaFree(d_pt));
    CK(cudaFree(d_pos_chunk)); CK(cudaFree(d_pos_q)); CK(cudaFree(d_sparse));
    CK(cudaFree(d_Y_k4)); CK(cudaFree(d_Y_k8)); CK(cudaFree(d_Y_ref));
    return all_ok;
}

// ============================================================================
// TEST 4: scatter_k4v4 + decode_k4v4 (T in {1, 6, 8, 16}, kv_len in {256, 2048, 32768, 262144},
//         dense + sparse K_blk=512, FUSE_H64_ROT in {0, 1})
//         + 10x CUDA Graph Determinism (`diff_bits == 0`) + Cold-L2 Timing vs K8V8 Wave R2!
// ============================================================================
static bool run_test_decode(L2Flusher& flusher) {
    std::printf("\n=== [TEST 4] scatter_k4v4 + decode_k4v4 (T={1,6,8,16}, kv_len={256,2K,32K,256K}, 10x Graph, Cold-L2 vs K8V8) ===\n");
    const int Hq = 16, Hkv = 2, D = 256;
    const int C_q = Hq * D, C_kv = Hkv * D;
    const int max_T = 16;
    const int max_kv_len = 262144; // 256K tokens = 512 pages!
    const int max_pages  = max_kv_len / 512; // 512 pages
    const int K_blk      = 512;
    const float scale    = 1.0f / std::sqrt(256.0f);

    // 256K KV VRAM footprint:
    //   BF16 K+V (for exact FP32 ref): 512 * 2 * 512 * 256 * 2 * 2 B = 512 MiB
    //   K4V4: 512 * 2 * 128 * 1024 B = 128 MiB
    //   K8V8: 512 * 2 * 128 * 2048 B = 256 MiB
    //   Total ~900 MiB (fits effortlessly in 31 GiB RTX 5090!)
    __nv_bfloat16 *d_QG_fill, *d_KV_fill, *d_Q_fill, *d_QG_dec, *d_KV_dec, *d_Q_dec;
    __nv_bfloat16 *d_K_bf, *d_V_bf, *d_Y_k4, *d_Y_k8, *d_Y_g1, *d_Y_g2;
    uint8_t *d_kv_k4, *d_kv_k8;
    float *d_sc_k4, *d_sc_k8, *d_qgam, *d_kgam, *d_pm, *d_pl, *d_po, *d_Y_ref;
    int32_t *d_pt, *d_pos_fill, *d_pos_dec, *d_sparse;

    const int fill_chunk = 4096;
    CK(cudaMalloc(&d_QG_fill,  static_cast<size_t>(fill_chunk) * 2 * C_q  * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_KV_fill,  static_cast<size_t>(fill_chunk) * 2 * C_kv * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Q_fill,   static_cast<size_t>(fill_chunk) * C_q      * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_QG_dec,   static_cast<size_t>(max_T) * 2 * C_q       * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_KV_dec,   static_cast<size_t>(max_T) * 2 * C_kv      * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Q_dec,    static_cast<size_t>(max_T) * C_q           * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_K_bf,     static_cast<size_t>(max_pages) * Hkv * 512 * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_V_bf,     static_cast<size_t>(max_pages) * Hkv * 512 * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_kv_k4,    static_cast<size_t>(max_pages) * Hkv * 128 * 1024));
    CK(cudaMalloc(&d_kv_k8,    static_cast<size_t>(max_pages) * Hkv * 128 * 2048));
    CK(cudaMalloc(&d_sc_k4,    static_cast<size_t>(max_pages) * Hkv * 128 * 8 * sizeof(float)));
    CK(cudaMalloc(&d_sc_k8,    static_cast<size_t>(max_pages) * Hkv * 128 * 8 * sizeof(float)));
    CK(cudaMalloc(&d_qgam,     D * sizeof(float)));
    CK(cudaMalloc(&d_kgam,     D * sizeof(float)));
    CK(cudaMalloc(&d_pt,       max_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_fill, fill_chunk * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_dec,  max_T * sizeof(int32_t)));
    CK(cudaMalloc(&d_sparse,   static_cast<size_t>(max_T) * K_blk * sizeof(int32_t)));
    CK(cudaMalloc(&d_pm,       static_cast<size_t>(max_T) * Hq * kQsaK4V4FlashSplits * sizeof(float)));
    CK(cudaMalloc(&d_pl,       static_cast<size_t>(max_T) * Hq * kQsaK4V4FlashSplits * sizeof(float)));
    CK(cudaMalloc(&d_po,       static_cast<size_t>(max_T) * Hq * kQsaK4V4FlashSplits * D * sizeof(float)));
    CK(cudaMalloc(&d_Y_k4,     static_cast<size_t>(max_T) * C_q * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_k8,     static_cast<size_t>(max_T) * C_q * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_g1,     static_cast<size_t>(max_T) * C_q * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_g2,     static_cast<size_t>(max_T) * C_q * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_ref,    static_cast<size_t>(max_T) * C_q * sizeof(float)));

    std::vector<float> h_gam(D);
    for (int d = 0; d < D; ++d) h_gam[d] = 0.9f + 0.3f * std::sin(static_cast<float>(d) * 0.21f);
    CK(cudaMemcpy(d_qgam, h_gam.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kgam, h_gam.data(), D * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<int32_t> h_pt(max_pages);
    for (int p = 0; p < max_pages; ++p) h_pt[p] = (p * 131 + 17) % max_pages;
    CK(cudaMemcpy(d_pt, h_pt.data(), max_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Populate all 262,144 KV positions with 10x outlier channels!
    std::vector<int32_t> h_pos_fill(fill_chunk);
    for (int base = 0; base < max_kv_len; base += fill_chunk) {
        for (int i = 0; i < fill_chunk; ++i) h_pos_fill[i] = base + i;
        CK(cudaMemcpy(d_pos_fill, h_pos_fill.data(), fill_chunk * sizeof(int32_t), cudaMemcpyHostToDevice));
        fill_heavy_tailed_gpu(d_KV_fill, fill_chunk, 2 * C_kv, 90000u + base, 10.0f);
        launch_qsa_fused_norm_rope_scatter_k4v4<256, 64>(
            d_QG_fill, d_KV_fill, d_Q_fill, d_qgam, d_kgam, d_K_bf, d_V_bf,
            d_kv_k4, d_sc_k4, d_pt, d_pos_fill, fill_chunk, Hq, Hkv);
        launch_qsa_fused_norm_rope_scatter_k8v8<256, 64>(
            d_QG_fill, d_KV_fill, d_Q_fill, d_qgam, d_kgam, nullptr, nullptr,
            d_kv_k8, d_sc_k8, d_pt, d_pos_fill, fill_chunk, Hq, Hkv);
    }
    CK(cudaDeviceSynchronize());

    bool all_ok = true;
    const int Ts[]      = {1, 6, 8, 16};
    const int kv_lens[] = {256, 2048, 32768, 262144};
    std::mt19937 rng(2026u);

    for (int kv_len : kv_lens) {
        const bool is_sparse = (kv_len > K_blk * 4);
        for (int T : Ts) {
            std::vector<int32_t> h_pos_dec(T);
            for (int t = 0; t < T; ++t) h_pos_dec[t] = kv_len - T + t;
            CK(cudaMemcpy(d_pos_dec, h_pos_dec.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

            fill_heavy_tailed_gpu(d_QG_dec, T, 2 * C_q,  50000u + kv_len + T, 10.0f);
            fill_heavy_tailed_gpu(d_KV_dec, T, 2 * C_kv, 60000u + kv_len + T, 10.0f);

            // Scatter the decode tokens into their exact tail slots in BF16, K4V4, and K8V8
            launch_qsa_fused_norm_rope_scatter_k4v4<256, 64>(
                d_QG_dec, d_KV_dec, d_Q_dec, d_qgam, d_kgam, d_K_bf, d_V_bf,
                d_kv_k4, d_sc_k4, d_pt, d_pos_dec, T, Hq, Hkv);
            launch_qsa_fused_norm_rope_scatter_k8v8<256, 64>(
                d_QG_dec, d_KV_dec, d_Q_dec, d_qgam, d_kgam, nullptr, nullptr,
                d_kv_k8, d_sc_k8, d_pt, d_pos_dec, T, Hq, Hkv);

            if (is_sparse) {
                std::vector<int32_t> h_sp(static_cast<size_t>(T) * K_blk);
                for (int t = 0; t < T; ++t) {
                    const int max_blk = (h_pos_dec[t] + 1) / 4;
                    std::uniform_int_distribution<int> dist(0, max_blk - 1);
                    std::vector<int32_t> blks(K_blk);
                    for (int i = 0; i < K_blk; ++i) blks[i] = dist(rng);
                    std::sort(blks.begin(), blks.end());
                    std::memcpy(h_sp.data() + static_cast<size_t>(t) * K_blk, blks.data(), K_blk * sizeof(int32_t));
                }
                CK(cudaMemcpy(d_sparse, h_sp.data(), h_sp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            }
            const int32_t* sp_ptr = is_sparse ? d_sparse : nullptr;
            const __nv_bfloat16* g_ptr = d_QG_dec + C_q;
            const int g_stride = 2 * C_q;

            for (int fuse_h64 = 0; fuse_h64 <= 1; ++fuse_h64) {
                // Exact FP32 reference
                if (fuse_h64) {
                    exact_fp32_bf16_attn_ref_kernel<true><<<dim3(T, Hq), 32>>>(
                        d_Q_dec, d_K_bf, d_V_bf, d_pt, d_pos_dec, sp_ptr, K_blk, g_ptr, g_stride,
                        d_Y_ref, T, Hq, Hkv, scale);
                    launch_qsa_flash_decode_k4v4<256, true>(
                        d_Q_dec, reinterpret_cast<const uint32_t*>(d_kv_k4), d_sc_k4, d_pt, d_pos_dec,
                        sp_ptr, K_blk, g_ptr, d_pm, d_pl, d_po, d_Y_k4, T, Hq, Hkv, nullptr, g_stride);
                } else {
                    exact_fp32_bf16_attn_ref_kernel<false><<<dim3(T, Hq), 32>>>(
                        d_Q_dec, d_K_bf, d_V_bf, d_pt, d_pos_dec, sp_ptr, K_blk, g_ptr, g_stride,
                        d_Y_ref, T, Hq, Hkv, scale);
                    // Also exercise the runtime bool overload here!
                    launch_qsa_flash_decode_k4v4(
                        d_Q_dec, reinterpret_cast<const uint32_t*>(d_kv_k4), d_sc_k4, d_pt, d_pos_dec,
                        sp_ptr, K_blk, g_ptr, d_pm, d_pl, d_po, d_Y_k4, T, Hq, Hkv, false, nullptr, g_stride);
                }
                CK(cudaDeviceSynchronize());

                std::vector<float> h_ref(static_cast<size_t>(T) * C_q);
                CK(cudaMemcpy(h_ref.data(), d_Y_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
                std::vector<float> h_got = fuse_h64
                    ? download_fp16_as_f32(reinterpret_cast<const __half*>(d_Y_k4), static_cast<size_t>(T) * C_q)
                    : download_bf16_as_f32(d_Y_k4, static_cast<size_t>(T) * C_q);

                const DiffStats st = compare_f32(h_ref, h_got);

                // Also verify gate==nullptr H4xI64 shortcut on T=6, kv_len=2048
                if (fuse_h64 == 1 && T == 6 && kv_len == 2048) {
                    exact_fp32_bf16_attn_ref_kernel<true><<<dim3(T, Hq), 32>>>(
                        d_Q_dec, d_K_bf, d_V_bf, d_pt, d_pos_dec, sp_ptr, K_blk, nullptr, 0,
                        d_Y_ref, T, Hq, Hkv, scale);
                    launch_qsa_flash_decode_k4v4<256, true>(
                        d_Q_dec, reinterpret_cast<const uint32_t*>(d_kv_k4), d_sc_k4, d_pt, d_pos_dec,
                        sp_ptr, K_blk, nullptr, d_pm, d_pl, d_po, d_Y_g1, T, Hq, Hkv, nullptr, 0);
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(h_ref.data(), d_Y_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    auto h_ng = download_fp16_as_f32(reinterpret_cast<const __half*>(d_Y_g1), static_cast<size_t>(T) * C_q);
                    const DiffStats st_ng = compare_f32(h_ref, h_ng);
                    std::printf("  Decode T=%2d kv=%6d h64=1 gate=0 (H4xI64 fast-path): cos=%.6f rel_l2=%.5f [%s]\n",
                                T, kv_len, st_ng.cos_sim, st_ng.rel_l2, st_ng.cos_sim >= 0.996 ? "PASS" : "FAIL");
                    if (st_ng.cos_sim < 0.996) all_ok = false;
                }

                // 10x CUDA Graph capture & replay determinism check (`diff_bits == 0`!)
                size_t graph_diff_bits = 0;
                {
                    cudaStream_t gst;
                    CK(cudaStreamCreate(&gst));
                    cudaGraph_t graph;
                    cudaGraphExec_t exec;
                    CK(cudaStreamBeginCapture(gst, cudaStreamCaptureModeGlobal));
                    for (int r = 0; r < 10; ++r) {
                        if (fuse_h64) {
                            launch_qsa_flash_decode_k4v4<256, true>(
                                d_Q_dec, reinterpret_cast<const uint32_t*>(d_kv_k4), d_sc_k4, d_pt, d_pos_dec,
                                sp_ptr, K_blk, g_ptr, d_pm, d_pl, d_po, d_Y_g1, T, Hq, Hkv, gst, g_stride);
                        } else {
                            launch_qsa_flash_decode_k4v4<256, false>(
                                d_Q_dec, reinterpret_cast<const uint32_t*>(d_kv_k4), d_sc_k4, d_pt, d_pos_dec,
                                sp_ptr, K_blk, g_ptr, d_pm, d_pl, d_po, d_Y_g1, T, Hq, Hkv, gst, g_stride);
                        }
                    }
                    CK(cudaStreamEndCapture(gst, &graph));
                    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

                    const size_t y_bytes = static_cast<size_t>(T) * C_q * 2;
                    std::vector<uint8_t> h_b0(y_bytes), h_b1(y_bytes);
                    CK(cudaMemsetAsync(d_Y_g1, 0, y_bytes, gst));
                    CK(cudaGraphLaunch(exec, gst));
                    CK(cudaStreamSynchronize(gst));
                    CK(cudaMemcpy(h_b0.data(), d_Y_g1, y_bytes, cudaMemcpyDeviceToHost));

                    for (int rep = 0; rep < 3; ++rep) {
                        CK(cudaMemsetAsync(d_Y_g1, 0, y_bytes, gst));
                        CK(cudaGraphLaunch(exec, gst));
                        CK(cudaStreamSynchronize(gst));
                        CK(cudaMemcpy(h_b1.data(), d_Y_g1, y_bytes, cudaMemcpyDeviceToHost));
                        graph_diff_bits += count_diff_bits(h_b0, h_b1);
                    }
                    // Also check graph output vs eager output bit-for-bit!
                    std::vector<uint8_t> h_be(y_bytes);
                    CK(cudaMemcpy(h_be.data(), d_Y_k4, y_bytes, cudaMemcpyDeviceToHost));
                    graph_diff_bits += count_diff_bits(h_b0, h_be);

                    CK(cudaGraphExecDestroy(exec));
                    CK(cudaGraphDestroy(graph));
                    CK(cudaStreamDestroy(gst));
                }

                const bool pass = (st.nan_inf == 0 && st.cos_sim >= 0.996 && graph_diff_bits == 0);
                if (!pass) all_ok = false;

                // Cold-L2 timing vs K8V8 Wave R2 (report on fuse_h64=0, plus fuse_h64=1 for T=1,16)
                if (fuse_h64 == 0 || T == 1 || T == 16) {
                    const double us_k4 = bench_cold_l2_us(flusher, [&]() {
                        launch_qsa_flash_decode_k4v4(
                            d_Q_dec, reinterpret_cast<const uint32_t*>(d_kv_k4), d_sc_k4, d_pt, d_pos_dec,
                            sp_ptr, K_blk, g_ptr, d_pm, d_pl, d_po, d_Y_k4, T, Hq, Hkv, (fuse_h64 != 0), nullptr, g_stride);
                    }, 3, 15);
                    const double us_k8 = bench_cold_l2_us(flusher, [&]() {
                        launch_qsa_flash_decode_k8v8(
                            d_Q_dec, reinterpret_cast<const uint32_t*>(d_kv_k8), d_sc_k8, d_pt, d_pos_dec,
                            sp_ptr, K_blk, g_ptr, d_pm, d_pl, d_po, d_Y_k8, T, Hq, Hkv, (fuse_h64 != 0), nullptr, g_stride);
                    }, 3, 15);
                    std::printf("  Decode T=%2d kv=%6d %s h64=%d : cos=%.6f rel_l2=%.5f g10_bits=%zu | Cold-L2 K4V4=%6.1f us vs K8V8=%6.1f us (%.2fx) [%s]\n",
                                T, kv_len, is_sparse ? "sparse" : "dense ", fuse_h64,
                                st.cos_sim, st.rel_l2, graph_diff_bits, us_k4, us_k8, us_k8 / us_k4,
                                pass ? "PASS" : "FAIL");
                } else {
                    std::printf("  Decode T=%2d kv=%6d %s h64=%d : cos=%.6f rel_l2=%.5f g10_bits=%zu [%s]\n",
                                T, kv_len, is_sparse ? "sparse" : "dense ", fuse_h64,
                                st.cos_sim, st.rel_l2, graph_diff_bits, pass ? "PASS" : "FAIL");
                }
            }
        }
    }

    CK(cudaFree(d_QG_fill)); CK(cudaFree(d_KV_fill)); CK(cudaFree(d_Q_fill));
    CK(cudaFree(d_QG_dec)); CK(cudaFree(d_KV_dec)); CK(cudaFree(d_Q_dec));
    CK(cudaFree(d_K_bf)); CK(cudaFree(d_V_bf));
    CK(cudaFree(d_kv_k4)); CK(cudaFree(d_kv_k8)); CK(cudaFree(d_sc_k4)); CK(cudaFree(d_sc_k8));
    CK(cudaFree(d_qgam)); CK(cudaFree(d_kgam)); CK(cudaFree(d_pt));
    CK(cudaFree(d_pos_fill)); CK(cudaFree(d_pos_dec)); CK(cudaFree(d_sparse));
    CK(cudaFree(d_pm)); CK(cudaFree(d_pl)); CK(cudaFree(d_po));
    CK(cudaFree(d_Y_k4)); CK(cudaFree(d_Y_k8)); CK(cudaFree(d_Y_g1)); CK(cudaFree(d_Y_g2)); CK(cudaFree(d_Y_ref));
    return all_ok;
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("===========================================================================\n");
    std::printf(" QSA H256-Rotated K4V4 Standalone Kernel Test & Cold-L2 Benchmark Suite\n");
    std::printf(" Device 0: %s (SM %d.%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));
    std::printf("===========================================================================\n");

    L2Flusher flusher;
    flusher.init(128ULL * 1024ULL * 1024ULL);

    const bool ok1 = run_test_h256_identities();
    const bool ok2 = run_test_dense(flusher);
    const bool ok3 = run_test_sparse_prefill(flusher);
    const bool ok4 = run_test_decode(flusher);

    flusher.destroy();

    const bool all_pass = ok1 && ok2 && ok3 && ok4;
    std::printf("\n===========================================================================\n");
    std::printf(" SUMMARY: T1(H256)=%s  T2(Dense)=%s  T3(Sparse)=%s  T4(Decode+Graph10)=%s  => %s\n",
                ok1 ? "PASS" : "FAIL", ok2 ? "PASS" : "FAIL",
                ok3 ? "PASS" : "FAIL", ok4 ? "PASS" : "FAIL",
                all_pass ? "ALL PASS" : "FAILED");
    std::printf("===========================================================================\n");
    return all_pass ? 0 : 1;
}
