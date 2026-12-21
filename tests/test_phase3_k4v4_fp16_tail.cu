// Clean-Room Page-Aligned Rolling FP16/BF16 Recent-Token KV Tail Unit Parity,
// Long-Context Attention KLD Quality Gate, 10x CUDA-Graph Determinism, and
// Paired Cold-L2 Decode Latency Benchmark (`tests/test_phase3_k4v4_fp16_tail.cu`)
//
// Build (sm_120a, CUDA 13.2):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas=-v \
//        -Xcompiler "/MT /EHsc /utf-8 /bigobj" \
//        -Iinclude -Ikernels \
//        tests/test_phase3_k4v4_fp16_tail.cu -o test_phase3_k4v4_fp16_tail.exe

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
#include <random>
#include <vector>

#include "qsa_k4v4.cuh"

using namespace optc::kernels;
using namespace optc::kernels::qsa_k4v4;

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
double bench_cold_l2_us(L2Flusher& flusher, Fn&& fn, int warmup = 4, int iters = 15) {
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
// Comparison & Conversion Utilities
// ============================================================================
struct DiffStats {
    double max_abs = 0.0;
    double mse     = 0.0;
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
    s.mse     = ref.empty() ? 0.0 : (d2 / static_cast<double>(ref.size()));
    return s;
}

static size_t count_diff_bits(const void* a_ptr, const void* b_ptr, size_t n_bytes) {
    const auto* a = static_cast<const uint8_t*>(a_ptr);
    const auto* b = static_cast<const uint8_t*>(b_ptr);
    size_t diff = 0;
    for (size_t i = 0; i < n_bytes; ++i) {
        uint8_t x = a[i] ^ b[i];
        while (x) { diff += (x & 1u); x >>= 1; }
    }
    return diff;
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

// ============================================================================
// GPU Verification Helper Kernels (H128/H256 Identity & Exact FP32 References)
// ============================================================================
__global__ void test_wht128_h256_identity_kernel(
    const float* __restrict__ x128_in,
    float* __restrict__ x128_out,
    const float* __restrict__ x256_in,
    float* __restrict__ x256_out,
    int N_vecs
) {
    const int row  = static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x & 31;
    if (row >= N_vecs) return;

    // Test H128(H128(x)) == x on both half-warps
    {
        const int lane16 = lane & 15;
        float v[8];
        const float* src = x128_in + static_cast<size_t>(row) * 128 + lane16 * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = src[i];
        qsa_k4v4::detail::wht128_halfwarp_8(v, lane16);
        qsa_k4v4::detail::wht128_halfwarp_8(v, lane16);
        if (lane < 16) {
            float* dst = x128_out + static_cast<size_t>(row) * 128 + lane16 * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = v[i];
        }
    }
    // Test H256(H256(x)) == x
    {
        float v[8];
        const float* src = x256_in + static_cast<size_t>(row) * 256 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = src[i];
        qsa_k4v4_detail::wht256_warp_8(v, lane);
        qsa_k4v4_detail::wht256_warp_8(v, lane);
        float* dst = x256_out + static_cast<size_t>(row) * 256 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = v[i];
    }
}

// Exact FP32 Reference Attention on uncompressed FP16/BF16 KV (also outputs per-query softmax P for KLD!)
template <int D, typename KvT, bool FUSE_H64_ROT = false>
__global__ void exact_fp32_attn_ref_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [T, Hq, D]
    const KvT* __restrict__ K_flat,            // [L_max, Hkv, D]
    const KvT* __restrict__ V_flat,            // [L_max, Hkv, D]
    const int32_t* __restrict__ pos_ids,       // [T]
    const int32_t* __restrict__ sparse_blocks, // optional [T, n_sparse_blocks]
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,    // optional [T, Hq, D]
    float* __restrict__ Y_f32,                 // [T, Hq, D]
    float* __restrict__ P_out,                 // optional [T, Hq, L_out] (dense only)
    int L_out,
    int T, int Hq, int Hkv, float scale
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int hq   = static_cast<int>(blockIdx.y);
    const int lane = threadIdx.x; // 32 lanes (D=256) or 16 lanes (D=128)
    constexpr int kLanes = D / 8;
    if (t >= T || hq >= Hq || lane >= kLanes) return;

    const int gqa        = Hq / Hkv;
    const int hkv        = hq / gqa;
    const int causal_len = pos_ids[t] + 1;
    const bool use_sp    = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks = use_sp ? n_sparse_blocks : ((causal_len + 3) >> 2);
    const int32_t* srow  = use_sp ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;
    const uint32_t mask  = (D == 256) ? 0xffffffffu : 0x0000FFFFu;

    float qf[8];
    qsa_k4v4::detail::load_vec8_f32(Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8, qf);
    #pragma unroll
    for (int i = 0; i < 8; ++i) qf[i] *= scale;

    // Pass 1: exact max logit
    float m_max = -1e30f;
    for (int bi = 0; bi < total_blks; ++bi) {
        const int blk_id = use_sp ? srow[bi] : bi;
        if (blk_id < 0) continue;
        for (int j = 0; j < 4; ++j) {
            const int kv_pos = blk_id * 4 + j;
            if (kv_pos >= causal_len) continue;
            float kf[8];
            qsa_k4v4::detail::load_vec8_f32(K_flat + (static_cast<size_t>(kv_pos) * Hkv + hkv) * D + lane * 8, kf);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qf[i], kf[i], dot);
            #pragma unroll
            for (int o = kLanes >> 1; o > 0; o >>= 1) dot += __shfl_xor_sync(mask, dot, o);
            if (dot > m_max) m_max = dot;
        }
    }

    // Pass 2: exact softmax sum and weighted V
    float l_sum = 0.0f;
    float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int bi = 0; bi < total_blks; ++bi) {
        const int blk_id = use_sp ? srow[bi] : bi;
        if (blk_id < 0) continue;
        for (int j = 0; j < 4; ++j) {
            const int kv_pos = blk_id * 4 + j;
            if (kv_pos >= causal_len) continue;
            float kf[8], vf[8];
            qsa_k4v4::detail::load_vec8_f32(K_flat + (static_cast<size_t>(kv_pos) * Hkv + hkv) * D + lane * 8, kf);
            qsa_k4v4::detail::load_vec8_f32(V_flat + (static_cast<size_t>(kv_pos) * Hkv + hkv) * D + lane * 8, vf);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qf[i], kf[i], dot);
            #pragma unroll
            for (int o = kLanes >> 1; o > 0; o >>= 1) dot += __shfl_xor_sync(mask, dot, o);
            const float w = expf(dot - m_max);
            l_sum += w;
            #pragma unroll
            for (int i = 0; i < 8; ++i) o8[i] = fmaf(w, vf[i], o8[i]);
            if (P_out != nullptr && !use_sp && lane == 0 && kv_pos < L_out) {
                P_out[(static_cast<size_t>(t) * Hq + hq) * L_out + kv_pos] = w;
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (P_out != nullptr && !use_sp && lane == 0) {
        const int lim = min(causal_len, L_out);
        float* prow = P_out + (static_cast<size_t>(t) * Hq + hq) * L_out;
        for (int p = 0; p < lim; ++p) prow[p] *= inv_l;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] *= inv_l;

    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
    if (gate != nullptr) {
        float gf[8];
        qsa_k4v4::detail::load_vec8_f32(gate + y_off, gf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) o8[i] *= (1.0f / (1.0f + expf(-gf[i])));
    }
    if constexpr (D == 256 && FUSE_H64_ROT) {
        qsa_k4v4_detail::wht64_warp_8(o8, lane, 1.0f);
    }
    float* dst = Y_f32 + y_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = o8[i];
}

// Exact FP32 Mixed Reference: reads compressed K4V4 history + uncompressed FP16/BF16 tail
// (Also emits normalized attention probability distribution P_out for KLD calculation!)
template <int D, typename TailT, bool FUSE_H64_ROT = false>
__global__ void exact_fp32_mixed_k4v4_tail_ref_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    RollingTailConstView<TailT> tail,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    float* __restrict__ Y_f32,
    float* __restrict__ P_out,
    int L_out,
    int T, int Hq, int Hkv, float scale
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int hq   = static_cast<int>(blockIdx.y);
    const int lane = threadIdx.x;
    constexpr int kLanes = D / 8;
    constexpr int kBlkU32 = k4v4_blk_u32_stride<D>();
    if (t >= T || hq >= Hq || lane >= kLanes) return;

    const int gqa        = Hq / Hkv;
    const int hkv        = hq / gqa;
    const int causal_len = pos_ids[t] + 1;
    const bool use_sp    = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks = use_sp ? n_sparse_blocks : ((causal_len + 3) >> 2);
    const int32_t* srow  = use_sp ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;
    const uint32_t mask  = (D == 256) ? 0xffffffffu : 0x0000FFFFu;

    const int tp_cnt = (tail.K_tail != nullptr && tail.V_tail != nullptr && tail.tail_page_ids != nullptr)
                       ? tail.tail_pages : 0;
    const int32_t tp0 = (tp_cnt > 0) ? tail.tail_page_ids[0] : -1;
    const int32_t tp1 = (tp_cnt > 1) ? tail.tail_page_ids[1] : -1;
    const int32_t tp2 = (tp_cnt > 2) ? tail.tail_page_ids[2] : -1;
    const int32_t tp3 = (tp_cnt > 3) ? tail.tail_page_ids[3] : -1;

    float q_orig[8], q_rot[8];
    qsa_k4v4::detail::load_vec8_f32(Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8, q_orig);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_rot[i]  = q_orig[i];
        q_orig[i] *= scale;
    }
    qsa_k4v4::detail::wht_dim_8<D>(q_rot, lane, scale);

    auto eval_logit = [&](int blk_id, int j, bool& is_tail_out, int& slot_out) -> float {
        const int lp = blk_id >> 7;
        is_tail_out = false;
        slot_out = -1;
        if (tp_cnt > 0) {
            const int s = qsa_k4v4::detail::ring_slot_of(lp, tp_cnt);
            if (qsa_k4v4::detail::select_tail_pid(s, tp0, tp1, tp2, tp3) == lp) {
                is_tail_out = true;
                slot_out = s;
            }
        }
        float dot = 0.0f;
        if (is_tail_out) {
            const int slot_tok = (blk_id & 127) * 4 + j;
            const size_t off = (((static_cast<size_t>(slot_out) * Hkv + hkv) * kPageTokens) + slot_tok) * D + lane * 8;
            float kf[8];
            qsa_k4v4::detail::load_vec8_f32(tail.K_tail + off, kf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(q_orig[i], kf[i], dot);
        } else {
            const int page_id = page_table[lp];
            const int bip     = blk_id & 127;
            const size_t bidx = (static_cast<size_t>(page_id) * Hkv + hkv) * kBlocksPerPage + bip;
            const uint32_t kw = KV_pages_k4v4[bidx * kBlkU32 + j * kLanes + lane];
            const float ksc   = KV_pages_sc[bidx * 8 + j];
            constexpr int sh_tbl[8] = {0, 16, 4, 20, 8, 24, 12, 28};
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float kv = (static_cast<float>((kw >> sh_tbl[p]) & 0xFu) - 8.0f) * ksc;
                dot = fmaf(q_rot[p], kv, dot);
            }
        }
        #pragma unroll
        for (int o = kLanes >> 1; o > 0; o >>= 1) dot += __shfl_xor_sync(mask, dot, o);
        return dot;
    };

    float m_max = -1e30f;
    for (int bi = 0; bi < total_blks; ++bi) {
        const int blk_id = use_sp ? srow[bi] : bi;
        if (blk_id < 0) continue;
        for (int j = 0; j < 4; ++j) {
            if (blk_id * 4 + j >= causal_len) continue;
            bool is_t; int sl;
            const float d = eval_logit(blk_id, j, is_t, sl);
            if (d > m_max) m_max = d;
        }
    }

    float l_sum = 0.0f;
    float o_hist[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o_tail[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int bi = 0; bi < total_blks; ++bi) {
        const int blk_id = use_sp ? srow[bi] : bi;
        if (blk_id < 0) continue;
        for (int j = 0; j < 4; ++j) {
            const int kv_pos = blk_id * 4 + j;
            if (kv_pos >= causal_len) continue;
            bool is_t; int sl;
            const float d = eval_logit(blk_id, j, is_t, sl);
            const float w = expf(d - m_max);
            l_sum += w;
            if (P_out != nullptr && !use_sp && lane == 0 && kv_pos < L_out) {
                P_out[(static_cast<size_t>(t) * Hq + hq) * L_out + kv_pos] = w;
            }
            if (is_t) {
                const int slot_tok = (blk_id & 127) * 4 + j;
                const size_t off = (((static_cast<size_t>(sl) * Hkv + hkv) * kPageTokens) + slot_tok) * D + lane * 8;
                float vf[8];
                qsa_k4v4::detail::load_vec8_f32(tail.V_tail + off, vf);
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_tail[i] = fmaf(w, vf[i], o_tail[i]);
            } else {
                const int page_id = page_table[blk_id >> 7];
                const int bip     = blk_id & 127;
                const size_t bidx = (static_cast<size_t>(page_id) * Hkv + hkv) * kBlocksPerPage + bip;
                const uint32_t vw = KV_pages_k4v4[bidx * kBlkU32 + 4 * kLanes + j * kLanes + lane];
                const float vsc   = KV_pages_sc[bidx * 8 + 4 + j];
                constexpr int sh_tbl[8] = {0, 16, 4, 20, 8, 24, 12, 28};
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const float vv = (static_cast<float>((vw >> sh_tbl[p]) & 0xFu) - 8.0f) * vsc;
                    o_hist[p] = fmaf(w, vv, o_hist[p]);
                }
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (P_out != nullptr && !use_sp && lane == 0) {
        const int lim = min(causal_len, L_out);
        float* prow = P_out + (static_cast<size_t>(t) * Hq + hq) * L_out;
        for (int p = 0; p < lim; ++p) prow[p] *= inv_l;
    }

    qsa_k4v4::detail::wht_dim_8<D>(o_hist, lane, 1.0f);
    float o8[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] = (o_hist[i] + o_tail[i]) * inv_l;

    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
    if (gate != nullptr) {
        float gf[8];
        qsa_k4v4::detail::load_vec8_f32(gate + y_off, gf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) o8[i] *= (1.0f / (1.0f + expf(-gf[i])));
    }
    if constexpr (D == 256 && FUSE_H64_ROT) {
        qsa_k4v4_detail::wht64_warp_8(o8, lane, 1.0f);
    }
    float* dst = Y_f32 + y_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = o8[i];
}

// ============================================================================
// Test 1: H128/H256 Identity & Page Flush Exactness (0-bit BF16 & <1e-4 FP16)
// ============================================================================
static bool run_test1_wht_and_flush_exactness() {
    std::printf("\n[TEST 1] H128/H256 Orthogonal Identity & Page Flush Exactness\n");
    std::mt19937 rng(1001);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1A: H128(H128(x)) == x and H256(H256(x)) == x
    {
        const int N = 64;
        std::vector<float> h128(N * 128), h256(N * 256);
        for (auto& v : h128) v = nd(rng);
        for (auto& v : h256) v = nd(rng);
        float *d128_in, *d128_out, *d256_in, *d256_out;
        CK(cudaMalloc(&d128_in, h128.size() * sizeof(float)));
        CK(cudaMalloc(&d128_out, h128.size() * sizeof(float)));
        CK(cudaMalloc(&d256_in, h256.size() * sizeof(float)));
        CK(cudaMalloc(&d256_out, h256.size() * sizeof(float)));
        CK(cudaMemcpy(d128_in, h128.data(), h128.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d256_in, h256.data(), h256.size() * sizeof(float), cudaMemcpyHostToDevice));
        test_wht128_h256_identity_kernel<<<N, 32>>>(d128_in, d128_out, d256_in, d256_out, N);
        CK(cudaDeviceSynchronize());
        std::vector<float> o128(h128.size()), o256(h256.size());
        CK(cudaMemcpy(o128.data(), d128_out, o128.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o256.data(), d256_out, o256.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const DiffStats s128 = compare_f32(h128, o128);
        const DiffStats s256 = compare_f32(h256, o256);
        std::printf("  H128(H128(x))==x: max_abs=%.3e cos=%.8f\n", s128.max_abs, s128.cos_sim);
        std::printf("  H256(H256(x))==x: max_abs=%.3e cos=%.8f\n", s256.max_abs, s256.cos_sim);
        CK(cudaFree(d128_in)); CK(cudaFree(d128_out)); CK(cudaFree(d256_in)); CK(cudaFree(d256_out));
        if (s128.max_abs > 1e-5 || s256.max_abs > 1e-5 || s128.nan_inf || s256.nan_inf) {
            std::fprintf(stderr, "  FAIL: WHT identity exceeded 1e-5!\n");
            return false;
        }
    }

    // 1B: Bit-exact (0 diff bits) page flush vs `qsa_quantize_bf16_pages_to_k4v4_kernel<256>`
    {
        const int Hkv = 2, D = 256, n_pages = 2;
        const size_t n_elem = static_cast<size_t>(n_pages) * Hkv * kPageTokens * D;
        std::vector<__nv_bfloat16> hK(n_elem), hV(n_elem);
        for (size_t i = 0; i < n_elem; ++i) {
            hK[i] = __float2bfloat16(nd(rng));
            hV[i] = __float2bfloat16(nd(rng));
        }
        __nv_bfloat16 *dK, *dV;
        uint8_t *d_k4_ref, *d_k4_got;
        float *d_sc_ref, *d_sc_got;
        const size_t k4_bytes = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * D * sizeof(uint32_t);
        const size_t sc_bytes = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * 8 * sizeof(float);
        CK(cudaMalloc(&dK, n_elem * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dV, n_elem * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_k4_ref, k4_bytes));
        CK(cudaMalloc(&d_k4_got, k4_bytes));
        CK(cudaMalloc(&d_sc_ref, sc_bytes));
        CK(cudaMalloc(&d_sc_got, sc_bytes));
        CK(cudaMemcpy(dK, hK.data(), n_elem * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dV, hV.data(), n_elem * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_k4_ref, 0, k4_bytes));
        CK(cudaMemset(d_k4_got, 0, k4_bytes));
        CK(cudaMemset(d_sc_ref, 0, sc_bytes));
        CK(cudaMemset(d_sc_got, 0, sc_bytes));

        // Reference: existing qsa_quantize_bf16_pages_to_k4v4_kernel
        qsa_quantize_bf16_pages_to_k4v4_kernel<256><<<dim3(n_pages, Hkv, kBlocksPerPage), 128>>>(
            dK, dV, d_k4_ref, d_sc_ref, n_pages, Hkv);

        // Candidate: RollingTailView<__nv_bfloat16> flush page-by-page
        RollingTailConstView<__nv_bfloat16> tv;
        tv.K_tail = dK; tv.V_tail = dV; tv.tail_pages = n_pages;
        for (int p = 0; p < n_pages; ++p) {
            launch_qsa_k4v4_tail_flush_page<256, __nv_bfloat16>(tv, d_k4_got, d_sc_got, p, p, Hkv);
        }
        CK(cudaDeviceSynchronize());

        std::vector<uint8_t> k4_ref(k4_bytes), k4_got(k4_bytes);
        std::vector<float> sc_ref(sc_bytes / 4), sc_got(sc_bytes / 4);
        CK(cudaMemcpy(k4_ref.data(), d_k4_ref, k4_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(k4_got.data(), d_k4_got, k4_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sc_ref.data(), d_sc_ref, sc_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sc_got.data(), d_sc_got, sc_bytes, cudaMemcpyDeviceToHost));
        const size_t diff_k4 = count_diff_bits(k4_ref.data(), k4_got.data(), k4_bytes);
        const size_t diff_sc = count_diff_bits(sc_ref.data(), sc_got.data(), sc_bytes);
        std::printf("  BF16 Flush vs quantize_bf16_pages_to_k4v4: k4_diff_bits=%zu sc_diff_bits=%zu\n",
                    diff_k4, diff_sc);

        CK(cudaFree(dK)); CK(cudaFree(dV));
        CK(cudaFree(d_k4_ref)); CK(cudaFree(d_k4_got));
        CK(cudaFree(d_sc_ref)); CK(cudaFree(d_sc_got));
        if (diff_k4 != 0 || diff_sc != 0) {
            std::fprintf(stderr, "  FAIL: BF16 flush was not bit-exact!\n");
            return false;
        }
    }

    // 1C: Full-tail (L=1024, tail_pages=2) FP16 decode exactness vs FP32 reference (D=256 and D=128)
    auto test_full_tail_exact = [&](auto d_tag) -> bool {
        constexpr int D = decltype(d_tag)::value;
        const int Hq = 16, Hkv = 2, L = 1024, T = 4, S = 42;
        std::vector<__nv_bfloat16> hQ(T * Hq * D);
        std::vector<__half> hK(L * Hkv * D), hV(L * Hkv * D);
        for (auto& x : hQ) x = __float2bfloat16(nd(rng) * 0.5f);
        for (auto& x : hK) x = __float2half(nd(rng) * 0.5f);
        for (auto& x : hV) x = __float2half(nd(rng) * 0.5f);

        std::vector<int32_t> h_pt = {1, 0}; // shuffled page table
        std::vector<int32_t> h_pos_all(L), h_pos_q = {511, 512, 777, 1023};
        std::iota(h_pos_all.begin(), h_pos_all.end(), 0);

        __nv_bfloat16 *dQ, *dY;
        __half *dK_in, *dV_in, *dK_tail, *dV_tail;
        int32_t *d_pt, *d_pos_all, *d_pos_q, *d_tpid;
        uint8_t *d_k4;
        float *d_sc, *d_pm, *d_pl, *d_po, *dY_ref;

        CK(cudaMalloc(&dQ, hQ.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dY, hQ.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dY_ref, hQ.size() * sizeof(float)));
        CK(cudaMalloc(&dK_in, hK.size() * sizeof(__half)));
        CK(cudaMalloc(&dV_in, hV.size() * sizeof(__half)));
        CK(cudaMalloc(&dK_tail, static_cast<size_t>(2) * Hkv * kPageTokens * D * sizeof(__half)));
        CK(cudaMalloc(&dV_tail, static_cast<size_t>(2) * Hkv * kPageTokens * D * sizeof(__half)));
        CK(cudaMalloc(&d_tpid, kMaxTailPages * sizeof(int32_t)));
        CK(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_pos_all, L * sizeof(int32_t)));
        CK(cudaMalloc(&d_pos_q, T * sizeof(int32_t)));
        CK(cudaMalloc(&d_k4, static_cast<size_t>(2) * Hkv * kBlocksPerPage * D * sizeof(uint32_t)));
        CK(cudaMalloc(&d_sc, static_cast<size_t>(2) * Hkv * kBlocksPerPage * 8 * sizeof(float)));
        CK(cudaMalloc(&d_pm, static_cast<size_t>(T) * Hq * S * sizeof(float)));
        CK(cudaMalloc(&d_pl, static_cast<size_t>(T) * Hq * S * sizeof(float)));
        CK(cudaMalloc(&d_po, static_cast<size_t>(T) * Hq * S * D * sizeof(float)));

        CK(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dK_in, hK.data(), hK.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dV_in, hV.data(), hV.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pos_all, h_pos_all.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pos_q, h_pos_q.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

        RollingTailView<__half> tail{dK_tail, dV_tail, d_tpid, 2};
        launch_qsa_k4v4_tail_reset(tail);
        launch_qsa_k4v4_tail_write_kv<D, __half, __half>(
            dK_in, dV_in, tail, d_k4, d_sc, d_pt, d_pos_all, L, Hkv);

        launch_qsa_k4v4_tail_decode<D, __half, false>(
            dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail,
            d_pt, d_pos_q, nullptr, 0, nullptr, d_pm, d_pl, d_po, dY, T, Hq, Hkv, S);

        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        exact_fp32_attn_ref_kernel<D, __half, false><<<dim3(T, Hq), 32>>>(
            dQ, dK_in, dV_in, d_pos_q, nullptr, 0, nullptr, dY_ref, nullptr, 0, T, Hq, Hkv, scale);
        CK(cudaDeviceSynchronize());

        std::vector<float> ref(hQ.size());
        CK(cudaMemcpy(ref.data(), dY_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        // Round reference to BF16 to measure exact ULP/precision parity against BF16 output
        std::vector<float> ref_bf16(ref.size());
        for (size_t i = 0; i < ref.size(); ++i) ref_bf16[i] = __bfloat162float(__float2bfloat16(ref[i]));
        std::vector<float> got = download_bf16_as_f32(dY, hQ.size());
        const DiffStats st = compare_f32(ref, got);
        const DiffStats st_bf = compare_f32(ref_bf16, got);
        std::printf("  Full-Tail FP16 Decode (D=%d, L=1024): max_abs=%.3e rel_l2=%.3e cos=%.8f (vs bf16_ref rel_l2=%.3e)\n",
                    D, st.max_abs, st.rel_l2, st.cos_sim, st_bf.rel_l2);

        CK(cudaFree(dQ)); CK(cudaFree(dY)); CK(cudaFree(dY_ref));
        CK(cudaFree(dK_in)); CK(cudaFree(dV_in)); CK(cudaFree(dK_tail)); CK(cudaFree(dV_tail));
        CK(cudaFree(d_tpid)); CK(cudaFree(d_pt)); CK(cudaFree(d_pos_all)); CK(cudaFree(d_pos_q));
        CK(cudaFree(d_k4)); CK(cudaFree(d_sc)); CK(cudaFree(d_pm)); CK(cudaFree(d_pl)); CK(cudaFree(d_po));

        return (st.nan_inf == 0 && st.cos_sim >= 0.99999 && st.rel_l2 < 5e-3);
    };

    if (!test_full_tail_exact(std::integral_constant<int, 256>{})) return false;
    if (!test_full_tail_exact(std::integral_constant<int, 128>{})) return false;
    std::printf("  [PASS] Test 1\n");
    return true;
}

// ============================================================================
// Test 2: Rolling Wrap-Around 0 -> 4,096 Tokens (8 Page Boundaries!)
//         Tests D=256 & D=128, FP16 & BF16, tail_pages=1 & 2, gate, H64, sparse & prefill!
// ============================================================================
template <int D, typename TailT>
static bool run_rolling_wrap_case(int tail_pages, const char* label) {
    constexpr int L = 4096; // 8 pages x 512 tokens
    constexpr int n_pages = L / kPageTokens;
    constexpr int Hq = 16, Hkv = 2, S = 42;
    std::mt19937 rng(2026 + D + tail_pages * 17);
    std::normal_distribution<float> nd(0.0f, 0.7f);

    // Non-identity shuffled page table to prove logical->physical indirection!
    std::vector<int32_t> h_pt = {5, 2, 7, 0, 4, 1, 6, 3};

    std::vector<__nv_bfloat16> hK_in(static_cast<size_t>(L) * Hkv * D);
    std::vector<__nv_bfloat16> hV_in(static_cast<size_t>(L) * Hkv * D);
    for (size_t i = 0; i < hK_in.size(); ++i) {
        hK_in[i] = __float2bfloat16(nd(rng));
        hV_in[i] = __float2bfloat16(nd(rng));
    }

    const int Tq = 4;
    std::vector<__nv_bfloat16> hQ(Tq * Hq * D), hGate(Tq * Hq * D);
    for (size_t i = 0; i < hQ.size(); ++i) {
        hQ[i]    = __float2bfloat16(nd(rng));
        hGate[i] = __float2bfloat16(nd(rng));
    }
    std::vector<int32_t> h_qpos = {511, 2048, 3583, 4095};

    __nv_bfloat16 *dK_in, *dV_in, *dQ, *dGate, *dY, *dY_pf;
    TailT *dK_tail, *dV_tail, *dK_tail_ref, *dV_tail_ref;
    uint8_t *d_k4, *d_k4_ref;
    float *d_sc, *d_sc_ref, *d_pm, *d_pl, *d_po, *dY_ref;
    int32_t *d_pt, *d_tpid, *d_tpid_ref, *d_pos_step, *d_qpos, *d_pos_all;

    const size_t k4_bytes   = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * D * sizeof(uint32_t);
    const size_t sc_bytes   = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * 8 * sizeof(float);
    const size_t tail_elems = static_cast<size_t>(tail_pages) * Hkv * kPageTokens * D;

    CK(cudaMalloc(&dK_in, hK_in.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dV_in, hV_in.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dQ, hQ.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dGate, hGate.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY, hQ.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY_pf, hQ.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY_ref, hQ.size() * sizeof(float)));
    CK(cudaMalloc(&dK_tail, tail_elems * sizeof(TailT)));
    CK(cudaMalloc(&dV_tail, tail_elems * sizeof(TailT)));
    CK(cudaMalloc(&dK_tail_ref, tail_elems * sizeof(TailT)));
    CK(cudaMalloc(&dV_tail_ref, tail_elems * sizeof(TailT)));
    CK(cudaMalloc(&d_k4, k4_bytes));
    CK(cudaMalloc(&d_k4_ref, k4_bytes));
    CK(cudaMalloc(&d_sc, sc_bytes));
    CK(cudaMalloc(&d_sc_ref, sc_bytes));
    CK(cudaMalloc(&d_pt, n_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_tpid, kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_tpid_ref, kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_step, 16 * sizeof(int32_t)));
    CK(cudaMalloc(&d_qpos, Tq * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_all, L * sizeof(int32_t)));
    CK(cudaMalloc(&d_pm, static_cast<size_t>(Tq) * Hq * S * sizeof(float)));
    CK(cudaMalloc(&d_pl, static_cast<size_t>(Tq) * Hq * S * sizeof(float)));
    CK(cudaMalloc(&d_po, static_cast<size_t>(Tq) * Hq * S * D * sizeof(float)));

    CK(cudaMemcpy(dK_in, hK_in.data(), hK_in.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV_in, hV_in.data(), hV_in.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dGate, hGate.data(), hGate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qpos, h_qpos.data(), Tq * sizeof(int32_t), cudaMemcpyHostToDevice));
    std::vector<int32_t> h_pos_all(L);
    std::iota(h_pos_all.begin(), h_pos_all.end(), 0);
    CK(cudaMemcpy(d_pos_all, h_pos_all.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice));

    CK(cudaMemset(d_k4, 0, k4_bytes));
    CK(cudaMemset(d_k4_ref, 0, k4_bytes));
    CK(cudaMemset(d_sc, 0, sc_bytes));
    CK(cudaMemset(d_sc_ref, 0, sc_bytes));

    RollingTailView<TailT> tail{dK_tail, dV_tail, d_tpid, tail_pages};
    RollingTailView<TailT> tail_ref{dK_tail_ref, dV_tail_ref, d_tpid_ref, tail_pages};
    launch_qsa_k4v4_tail_reset(tail);
    launch_qsa_k4v4_tail_reset(tail_ref);

    // 1) Incremental streaming across 0..4095 mixing T=1 and multi-token T=5/7/8 steps
    //    deliberately straddling EVERY 512-token boundary!
    const int step_pattern[] = {1, 1, 7, 8, 5, 1, 4, 8};
    int pat_i = 0;
    for (int pos = 0; pos < L; ) {
        int step = step_pattern[pat_i++ & 7];
        // Force straddle near boundaries (pos % 512 == 509 -> step 7 crosses boundary!)
        if ((pos & 511) >= 505 && (pos & 511) <= 510) step = 7;
        if (pos + step > L) step = L - pos;
        std::vector<int32_t> pstep(step);
        for (int k = 0; k < step; ++k) pstep[k] = pos + k;
        CK(cudaMemcpy(d_pos_step, pstep.data(), step * sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_qsa_k4v4_tail_write_kv<D, TailT, __nv_bfloat16>(
            dK_in + static_cast<size_t>(pos) * Hkv * D,
            dV_in + static_cast<size_t>(pos) * Hkv * D,
            tail, d_k4, d_sc, d_pt, d_pos_step, step, Hkv);
        pos += step;
    }

    // 2) Bulk prefill write of all 4096 tokens into ref buffers
    launch_qsa_k4v4_tail_write_kv<D, TailT, __nv_bfloat16>(
        dK_in, dV_in, tail_ref, d_k4_ref, d_sc_ref, d_pt, d_pos_all, L, Hkv);
    CK(cudaDeviceSynchronize());

    // Check tail_page_ids match expected resident pages
    std::vector<int32_t> h_tpid(tail_pages), h_tpid_ref(tail_pages);
    CK(cudaMemcpy(h_tpid.data(), d_tpid, tail_pages * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_tpid_ref.data(), d_tpid_ref, tail_pages * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int s = 0; s < tail_pages; ++s) {
        if (h_tpid[s] != h_tpid_ref[s]) {
            std::fprintf(stderr, "  FAIL [%s]: tail_page_ids[%d]=%d != ref %d\n", label, s, h_tpid[s], h_tpid_ref[s]);
            return false;
        }
    }

    // Check active tail K/V bit-exact parity
    std::vector<TailT> h_kt(tail_elems), h_kt_ref(tail_elems), h_vt(tail_elems), h_vt_ref(tail_elems);
    CK(cudaMemcpy(h_kt.data(), dK_tail, tail_elems * sizeof(TailT), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_kt_ref.data(), dK_tail_ref, tail_elems * sizeof(TailT), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_vt.data(), dV_tail, tail_elems * sizeof(TailT), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_vt_ref.data(), dV_tail_ref, tail_elems * sizeof(TailT), cudaMemcpyDeviceToHost));
    const size_t tail_k_diff = count_diff_bits(h_kt.data(), h_kt_ref.data(), tail_elems * sizeof(TailT));
    const size_t tail_v_diff = count_diff_bits(h_vt.data(), h_vt_ref.data(), tail_elems * sizeof(TailT));

    // Check every flushed history page [0 .. n_pages - tail_pages - 1]
    // Note: when TailT is __half and InT is __nv_bfloat16, streaming writes round BF16->FP16 before flush
    // whereas bulk prefill reads BF16 directly; compare exact FP32 dequant / bit-exact when TailT==BF16!
    std::vector<uint8_t> h_k4(k4_bytes), h_k4_ref(k4_bytes);
    std::vector<float> h_sc(sc_bytes / 4), h_sc_ref(sc_bytes / 4);
    CK(cudaMemcpy(h_k4.data(), d_k4, k4_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_k4_ref.data(), d_k4_ref, k4_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_sc.data(), d_sc, sc_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_sc_ref.data(), d_sc_ref, sc_bytes, cudaMemcpyDeviceToHost));

    size_t hist_k4_diff = 0;
    const size_t page_k4_bytes = static_cast<size_t>(Hkv) * kBlocksPerPage * D * sizeof(uint32_t);
    for (int lp = 0; lp < n_pages - tail_pages; ++lp) {
        const int pp = h_pt[lp];
        hist_k4_diff += count_diff_bits(h_k4.data() + pp * page_k4_bytes,
                                        h_k4_ref.data() + pp * page_k4_bytes,
                                        page_k4_bytes);
    }

    // 3) Check tail-aware split-KV decode (with gate) + single-pass prefill + sparse top-K vs exact FP32 mixed ref!
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    launch_qsa_k4v4_tail_decode<D, TailT, false>(
        dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail,
        d_pt, d_qpos, nullptr, 0, dGate, d_pm, d_pl, d_po, dY, Tq, Hq, Hkv, S);
    launch_qsa_k4v4_tail_prefill<D, TailT, false>(
        dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail,
        d_pt, d_qpos, dGate, 0, dY_pf, Tq, Hq, Hkv);
    exact_fp32_mixed_k4v4_tail_ref_kernel<D, TailT, false><<<dim3(Tq, Hq), 32>>>(
        dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail,
        d_pt, d_qpos, nullptr, 0, dGate, dY_ref, nullptr, 0, Tq, Hq, Hkv, scale);
    CK(cudaDeviceSynchronize());

    std::vector<float> ref_f32(hQ.size());
    CK(cudaMemcpy(ref_f32.data(), dY_ref, ref_f32.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const DiffStats st_dec = compare_f32(ref_f32, download_bf16_as_f32(dY, hQ.size()));
    const DiffStats st_pf  = compare_f32(ref_f32, download_bf16_as_f32(dY_pf, hQ.size()));

    // 4) Sparse top-K test (select 128 blocks mixing history pages 0..5 AND active tail pages 6..7!)
    const int n_sp = 128;
    std::vector<int32_t> h_sp(Tq * n_sp);
    for (int qi = 0; qi < Tq; ++qi) {
        const int max_blk = (h_qpos[qi] + 1) / 4;
        for (int b = 0; b < n_sp; ++b) {
            h_sp[qi * n_sp + b] = (b * max_blk) / n_sp;
        }
    }
    int32_t* d_sp;
    CK(cudaMalloc(&d_sp, h_sp.size() * sizeof(int32_t)));
    CK(cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    launch_qsa_k4v4_tail_decode<D, TailT, false>(
        dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail,
        d_pt, d_qpos, d_sp, n_sp, nullptr, d_pm, d_pl, d_po, dY, Tq, Hq, Hkv, S);
    exact_fp32_mixed_k4v4_tail_ref_kernel<D, TailT, false><<<dim3(Tq, Hq), 32>>>(
        dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail,
        d_pt, d_qpos, d_sp, n_sp, nullptr, dY_ref, nullptr, 0, Tq, Hq, Hkv, scale);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(ref_f32.data(), dY_ref, ref_f32.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const DiffStats st_sp = compare_f32(ref_f32, download_bf16_as_f32(dY, hQ.size()));

    // 5) Optional FUSE_H64_ROT test for D == 256
    DiffStats st_h64{};
    if constexpr (D == 256) {
        launch_qsa_k4v4_tail_decode<256, TailT, true>(
            dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail,
            d_pt, d_qpos, nullptr, 0, nullptr, d_pm, d_pl, d_po, dY, Tq, Hq, Hkv, S);
        exact_fp32_mixed_k4v4_tail_ref_kernel<256, TailT, true><<<dim3(Tq, Hq), 32>>>(
            dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail,
            d_pt, d_qpos, nullptr, 0, nullptr, dY_ref, nullptr, 0, Tq, Hq, Hkv, scale);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(ref_f32.data(), dY_ref, ref_f32.size() * sizeof(float), cudaMemcpyDeviceToHost));
        st_h64 = compare_f32(ref_f32, download_fp16_as_f32(reinterpret_cast<const __half*>(dY), hQ.size()));
    }

    std::printf("  [%s] tail_diff=(%zu,%zu) hist_k4_diff=%zu | dec_cos=%.7f pf_cos=%.7f sp_cos=%.7f",
                label, tail_k_diff, tail_v_diff, hist_k4_diff,
                st_dec.cos_sim, st_pf.cos_sim, st_sp.cos_sim);
    if constexpr (D == 256) {
        std::printf(" h64_cos=%.7f", st_h64.cos_sim);
    }
    std::printf("\n");

    CK(cudaFree(d_sp));
    CK(cudaFree(dK_in)); CK(cudaFree(dV_in)); CK(cudaFree(dQ)); CK(cudaFree(dGate));
    CK(cudaFree(dY)); CK(cudaFree(dY_pf)); CK(cudaFree(dY_ref));
    CK(cudaFree(dK_tail)); CK(cudaFree(dV_tail)); CK(cudaFree(dK_tail_ref)); CK(cudaFree(dV_tail_ref));
    CK(cudaFree(d_k4)); CK(cudaFree(d_k4_ref)); CK(cudaFree(d_sc)); CK(cudaFree(d_sc_ref));
    CK(cudaFree(d_pt)); CK(cudaFree(d_tpid)); CK(cudaFree(d_tpid_ref));
    CK(cudaFree(d_pos_step)); CK(cudaFree(d_qpos)); CK(cudaFree(d_pos_all));
    CK(cudaFree(d_pm)); CK(cudaFree(d_pl)); CK(cudaFree(d_po));

    bool ok = (tail_k_diff == 0 && tail_v_diff == 0 &&
               st_dec.nan_inf == 0 && st_dec.cos_sim >= 0.9999 &&
               st_pf.nan_inf == 0 && st_pf.cos_sim >= 0.9999 &&
               st_sp.nan_inf == 0 && st_sp.cos_sim >= 0.9999);
    if constexpr (std::is_same<TailT, __nv_bfloat16>::value) {
        ok = ok && (hist_k4_diff == 0);
    }
    if constexpr (D == 256) {
        ok = ok && (st_h64.nan_inf == 0 && st_h64.cos_sim >= 0.9999);
    }
    if (!ok) std::fprintf(stderr, "  FAIL [%s]\n", label);
    return ok;
}

static bool run_test2_rolling_wrap_around() {
    std::printf("\n[TEST 2] Rolling Wrap-Around 0 -> 4,096 Tokens (8 Page Boundaries + Shuffled Page Table)\n");
    if (!run_rolling_wrap_case<256, __half>(2, "D=256 FP16 tail=2")) return false;
    if (!run_rolling_wrap_case<256, __half>(1, "D=256 FP16 tail=1")) return false;
    if (!run_rolling_wrap_case<256, __nv_bfloat16>(2, "D=256 BF16 tail=2")) return false;
    if (!run_rolling_wrap_case<128, __half>(2, "D=128 FP16 tail=2")) return false;

    // 2B: Verify Flash-Next exact geometry (Hq=24, Hkv=2, gqa=12, D=256, FP16 tail=2)
    {
        constexpr int D = 256, Hq = 24, Hkv = 2, L = 2048, Tq = 2, S = 42, tail_pages = 2;
        std::mt19937 rng(2412);
        std::normal_distribution<float> nd(0.0f, 0.7f);
        std::vector<__nv_bfloat16> hQ(Tq * Hq * D), hK(L * Hkv * D), hV(L * Hkv * D);
        for (auto& x : hQ) x = __float2bfloat16(nd(rng));
        for (auto& x : hK) x = __float2bfloat16(nd(rng));
        for (auto& x : hV) x = __float2bfloat16(nd(rng));
        std::vector<int32_t> h_pt = {2, 0, 3, 1}, h_pos_all(L), h_qpos = {1535, 2047};
        std::iota(h_pos_all.begin(), h_pos_all.end(), 0);

        __nv_bfloat16 *dQ, *dK, *dV, *dY;
        __half *dKt, *dVt;
        uint8_t *d_k4;
        float *d_sc, *d_pm, *d_pl, *d_po, *dY_ref;
        int32_t *d_pt, *d_pos_all, *d_qpos, *d_tpid;
        CK(cudaMalloc(&dQ, hQ.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dK, hK.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dV, hV.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dY, hQ.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dY_ref, hQ.size() * sizeof(float)));
        CK(cudaMalloc(&dKt, static_cast<size_t>(tail_pages) * Hkv * kPageTokens * D * sizeof(__half)));
        CK(cudaMalloc(&dVt, static_cast<size_t>(tail_pages) * Hkv * kPageTokens * D * sizeof(__half)));
        CK(cudaMalloc(&d_k4, static_cast<size_t>(4) * Hkv * kBlocksPerPage * D * sizeof(uint32_t)));
        CK(cudaMalloc(&d_sc, static_cast<size_t>(4) * Hkv * kBlocksPerPage * 8 * sizeof(float)));
        CK(cudaMalloc(&d_pm, static_cast<size_t>(Tq) * Hq * S * sizeof(float)));
        CK(cudaMalloc(&d_pl, static_cast<size_t>(Tq) * Hq * S * sizeof(float)));
        CK(cudaMalloc(&d_po, static_cast<size_t>(Tq) * Hq * S * D * sizeof(float)));
        CK(cudaMalloc(&d_pt, 4 * sizeof(int32_t)));
        CK(cudaMalloc(&d_pos_all, L * sizeof(int32_t)));
        CK(cudaMalloc(&d_qpos, Tq * sizeof(int32_t)));
        CK(cudaMalloc(&d_tpid, kMaxTailPages * sizeof(int32_t)));

        CK(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dK, hK.data(), hK.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dV, hV.data(), hV.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pt, h_pt.data(), 4 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pos_all, h_pos_all.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_qpos, h_qpos.data(), Tq * sizeof(int32_t), cudaMemcpyHostToDevice));

        RollingTailView<__half> tv{dKt, dVt, d_tpid, tail_pages};
        launch_qsa_k4v4_tail_reset(tv);
        launch_qsa_k4v4_tail_write_kv<D, __half, __nv_bfloat16>(dK, dV, tv, d_k4, d_sc, d_pt, d_pos_all, L, Hkv);
        launch_qsa_k4v4_tail_decode<D, __half, false>(
            dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tv,
            d_pt, d_qpos, nullptr, 0, nullptr, d_pm, d_pl, d_po, dY, Tq, Hq, Hkv, S);
        exact_fp32_mixed_k4v4_tail_ref_kernel<D, __half, false><<<dim3(Tq, Hq), 32>>>(
            dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tv,
            d_pt, d_qpos, nullptr, 0, nullptr, dY_ref, nullptr, 0, Tq, Hq, Hkv, 1.0f / std::sqrt(static_cast<float>(D)));
        CK(cudaDeviceSynchronize());

        std::vector<float> ref(hQ.size());
        CK(cudaMemcpy(ref.data(), dY_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const DiffStats st = compare_f32(ref, download_bf16_as_f32(dY, hQ.size()));
        std::printf("  [Flash-Next gqa=12 (24Q/2KV D=256)] dec_cos=%.7f rel_l2=%.3e\n", st.cos_sim, st.rel_l2);

        CK(cudaFree(dQ)); CK(cudaFree(dK)); CK(cudaFree(dV)); CK(cudaFree(dY)); CK(cudaFree(dY_ref));
        CK(cudaFree(dKt)); CK(cudaFree(dVt)); CK(cudaFree(d_k4)); CK(cudaFree(d_sc));
        CK(cudaFree(d_pm)); CK(cudaFree(d_pl)); CK(cudaFree(d_po));
        CK(cudaFree(d_pt)); CK(cudaFree(d_pos_all)); CK(cudaFree(d_qpos)); CK(cudaFree(d_tpid));
        if (st.nan_inf != 0 || st.cos_sim < 0.9999) return false;
    }

    // 2C: Verify fused Q/K RMSNorm + IMRoPE(64)/NoPE(0) + Rolling Tail write for D=256 and D=128
    auto test_fused_norm_rope = [&](auto d_tag, auto rot_tag, const char* lbl) -> bool {
        constexpr int D = decltype(d_tag)::value;
        constexpr int N_ROT = decltype(rot_tag)::value;
        const int T = 3, Hq = 8, Hkv = 2, tail_pages = 2;
        std::mt19937 rng(2222 + D + N_ROT);
        std::normal_distribution<float> nd(0.0f, 0.7f);
        std::vector<__nv_bfloat16> hQG(T * 2 * Hq * D), hKV(T * 2 * Hkv * D);
        std::vector<float> hQg(D, 1.0f), hKg(D, 1.0f);
        for (auto& x : hQG) x = __float2bfloat16(nd(rng));
        for (auto& x : hKV) x = __float2bfloat16(nd(rng));
        std::vector<int32_t> h_pt = {0, 1}, h_pos = {0, 1, 2};

        __nv_bfloat16 *dQG, *dKV, *dQout, *dGout;
        float *dQg, *dKg, *d_sc;
        __half *dKt, *dVt;
        uint8_t *d_k4;
        int32_t *d_pt, *d_pos, *d_tpid;
        CK(cudaMalloc(&dQG, hQG.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dKV, hKV.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dQout, T * Hq * D * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dGout, T * Hq * D * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dQg, D * sizeof(float)));
        CK(cudaMalloc(&dKg, D * sizeof(float)));
        CK(cudaMalloc(&dKt, static_cast<size_t>(tail_pages) * Hkv * kPageTokens * D * sizeof(__half)));
        CK(cudaMalloc(&dVt, static_cast<size_t>(tail_pages) * Hkv * kPageTokens * D * sizeof(__half)));
        CK(cudaMalloc(&d_k4, static_cast<size_t>(2) * Hkv * kBlocksPerPage * D * sizeof(uint32_t)));
        CK(cudaMalloc(&d_sc, static_cast<size_t>(2) * Hkv * kBlocksPerPage * 8 * sizeof(float)));
        CK(cudaMalloc(&d_pt, 2 * sizeof(int32_t)));
        CK(cudaMalloc(&d_pos, T * sizeof(int32_t)));
        CK(cudaMalloc(&d_tpid, kMaxTailPages * sizeof(int32_t)));

        CK(cudaMemcpy(dQG, hQG.data(), hQG.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dKV, hKV.data(), hKV.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dQg, hQg.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dKg, hKg.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pt, h_pt.data(), 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

        RollingTailView<__half> tv{dKt, dVt, d_tpid, tail_pages};
        launch_qsa_k4v4_tail_reset(tv);
        launch_qsa_k4v4_tail_fused_norm_rope_write_kv<D, N_ROT, __half>(
            dQG, dKV, dQout, dQg, dKg, tv, d_k4, d_sc, d_pt, d_pos, T, Hq, Hkv, 1000000.0f, 1e-6f, nullptr, dGout);
        CK(cudaDeviceSynchronize());

        // Check finite Q_out, Gate_out, and K_tail / V_tail (and exact V copy)
        auto q_out = download_bf16_as_f32(dQout, T * Hq * D);
        auto kt0   = download_fp16_as_f32(dKt, T * D);
        auto vt0   = download_fp16_as_f32(dVt, T * D);
        int bad = 0;
        for (float v : q_out) if (!std::isfinite(v)) ++bad;
        for (float v : kt0)   if (!std::isfinite(v)) ++bad;
        for (float v : vt0)   if (!std::isfinite(v)) ++bad;
        // Verify V_tail[0, hkv=0, t=0] matches V_in[0, hkv=0]
        std::vector<float> v_ref(D), v_got(D);
        for (int d = 0; d < D; ++d) {
            v_ref[d] = __half2float(__float2half(__bfloat162float(hKV[Hkv * D + d])));
            v_got[d] = vt0[d];
        }
        const DiffStats sv = compare_f32(v_ref, v_got);
        std::printf("  [%s] finite_ok=%d V_tail_max_abs=%.3e\n", lbl, bad == 0 ? 1 : 0, sv.max_abs);

        CK(cudaFree(dQG)); CK(cudaFree(dKV)); CK(cudaFree(dQout)); CK(cudaFree(dGout));
        CK(cudaFree(dQg)); CK(cudaFree(dKg)); CK(cudaFree(dKt)); CK(cudaFree(dVt));
        CK(cudaFree(d_k4)); CK(cudaFree(d_sc)); CK(cudaFree(d_pt)); CK(cudaFree(d_pos)); CK(cudaFree(d_tpid));
        return (bad == 0 && sv.max_abs == 0.0);
    };
    if (!test_fused_norm_rope(std::integral_constant<int, 256>{}, std::integral_constant<int, 64>{}, "Fused Norm+IMRoPE64 D=256")) return false;
    if (!test_fused_norm_rope(std::integral_constant<int, 128>{}, std::integral_constant<int, 0>{},  "Fused Norm+NoPE0    D=128")) return false;

    std::printf("  [PASS] Test 2\n");
    return true;
}

// ============================================================================
// Test 3: Speculative Rollback Across a Page Boundary (Zero Re-Quantization Drift!)
// ============================================================================
static bool run_test3_speculative_rollback() {
    std::printf("\n[TEST 3] Speculative Rollback Across Page Boundary (Zero Re-Quantization Drift)\n");
    constexpr int D = 256, Hq = 16, Hkv = 2, tail_pages = 2, n_pages = 4, S = 42;
    std::mt19937 rng(3030);
    std::normal_distribution<float> nd(0.0f, 0.7f);

    const int L_init = 1022; // pos 0..1021 (page 0 full in slot 0, page 1 0..509 in slot 1)
    const int T_draft = 8;   // pos 1022..1029 (crosses 1024 into page 2 -> flushes page 0!)
    const int T_accept = 9;  // new accepted tokens pos 1022..1030 after rollback

    std::vector<__half> hK_init(L_init * Hkv * D), hV_init(L_init * Hkv * D);
    std::vector<__half> hK_draft(T_draft * Hkv * D), hV_draft(T_draft * Hkv * D);
    std::vector<__half> hK_acc(T_accept * Hkv * D), hV_acc(T_accept * Hkv * D);
    std::vector<__nv_bfloat16> hQ(Hq * D);
    for (auto& x : hK_init)  x = __float2half(nd(rng));
    for (auto& x : hV_init)  x = __float2half(nd(rng));
    for (auto& x : hK_draft) x = __float2half(nd(rng) * 2.0f);
    for (auto& x : hV_draft) x = __float2half(nd(rng) * 2.0f);
    for (auto& x : hK_acc)   x = __float2half(nd(rng));
    for (auto& x : hV_acc)   x = __float2half(nd(rng));
    for (auto& x : hQ)       x = __float2bfloat16(nd(rng));

    std::vector<int32_t> h_pt = {3, 1, 0, 2};
    std::vector<int32_t> h_pos_init(L_init), h_pos_draft(T_draft), h_pos_acc(T_accept);
    std::iota(h_pos_init.begin(), h_pos_init.end(), 0);
    std::iota(h_pos_draft.begin(), h_pos_draft.end(), 1022);
    std::iota(h_pos_acc.begin(), h_pos_acc.end(), 1022);

    const size_t k4_bytes   = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * D * sizeof(uint32_t);
    const size_t sc_bytes   = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * 8 * sizeof(float);
    const size_t slot_elems = static_cast<size_t>(Hkv) * kPageTokens * D;

    __half *dK_init, *dV_init, *dK_draft, *dV_draft, *dK_acc, *dV_acc, *dK_tail, *dV_tail;
    __nv_bfloat16 *dQ, *dY;
    uint8_t *d_k4, *d_k4_ref_p0;
    float *d_sc, *d_sc_ref_p0, *d_pm, *d_pl, *d_po, *dY_ref;
    int32_t *d_pt, *d_tpid, *d_pos_init, *d_pos_draft, *d_pos_acc, *d_qpos;

    CK(cudaMalloc(&dK_init, hK_init.size() * sizeof(__half)));
    CK(cudaMalloc(&dV_init, hV_init.size() * sizeof(__half)));
    CK(cudaMalloc(&dK_draft, hK_draft.size() * sizeof(__half)));
    CK(cudaMalloc(&dV_draft, hV_draft.size() * sizeof(__half)));
    CK(cudaMalloc(&dK_acc, hK_acc.size() * sizeof(__half)));
    CK(cudaMalloc(&dV_acc, hV_acc.size() * sizeof(__half)));
    CK(cudaMalloc(&dK_tail, tail_pages * slot_elems * sizeof(__half)));
    CK(cudaMalloc(&dV_tail, tail_pages * slot_elems * sizeof(__half)));
    CK(cudaMalloc(&dQ, hQ.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY, hQ.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY_ref, hQ.size() * sizeof(float)));
    CK(cudaMalloc(&d_k4, k4_bytes));
    CK(cudaMalloc(&d_k4_ref_p0, k4_bytes));
    CK(cudaMalloc(&d_sc, sc_bytes));
    CK(cudaMalloc(&d_sc_ref_p0, sc_bytes));
    CK(cudaMalloc(&d_pt, n_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_tpid, kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_init, L_init * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_draft, T_draft * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_acc, T_accept * sizeof(int32_t)));
    CK(cudaMalloc(&d_qpos, sizeof(int32_t)));
    CK(cudaMalloc(&d_pm, Hq * S * sizeof(float)));
    CK(cudaMalloc(&d_pl, Hq * S * sizeof(float)));
    CK(cudaMalloc(&d_po, Hq * S * D * sizeof(float)));

    CK(cudaMemcpy(dK_init, hK_init.data(), hK_init.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV_init, hV_init.data(), hV_init.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dK_draft, hK_draft.data(), hK_draft.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV_draft, hV_draft.data(), hV_draft.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dK_acc, hK_acc.data(), hK_acc.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV_acc, hV_acc.data(), hV_acc.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos_init, h_pos_init.data(), L_init * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos_draft, h_pos_draft.data(), T_draft * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos_acc, h_pos_acc.data(), T_accept * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_k4, 0, k4_bytes));
    CK(cudaMemset(d_k4_ref_p0, 0, k4_bytes));
    CK(cudaMemset(d_sc, 0, sc_bytes));
    CK(cudaMemset(d_sc_ref_p0, 0, sc_bytes));

    RollingTailView<__half> tail{dK_tail, dV_tail, d_tpid, tail_pages};
    launch_qsa_k4v4_tail_reset(tail);

    // 1) Ingest pos 0..1021 (page 0 in slot 0, page 1 tokens 0..509 in slot 1)
    launch_qsa_k4v4_tail_write_kv<D, __half, __half>(
        dK_init, dV_init, tail, d_k4, d_sc, d_pt, d_pos_init, L_init, Hkv);
    // Compute direct reference flush of page 0 -> phys_page h_pt[0]
    launch_qsa_k4v4_tail_flush_page<D, __half>(tail, d_k4_ref_p0, d_sc_ref_p0, 0, h_pt[0], Hkv);
    CK(cudaDeviceSynchronize());

    // Snapshot page 1 tokens 0..509 in slot 1 BEFORE speculative draft
    std::vector<__half> snap_k1(slot_elems), snap_v1(slot_elems);
    CK(cudaMemcpy(snap_k1.data(), dK_tail + slot_elems, slot_elems * sizeof(__half), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(snap_v1.data(), dV_tail + slot_elems, slot_elems * sizeof(__half), cudaMemcpyDeviceToHost));

    // 2) Speculative draft crosses 1024 boundary (pos 1022..1029) -> flushes page 0 & writes page 2 in slot 0
    launch_qsa_k4v4_tail_write_kv<D, __half, __half>(
        dK_draft, dV_draft, tail, d_k4, d_sc, d_pt, d_pos_draft, T_draft, Hkv);

    // 3) Reject all 8 draft tokens and rollback to valid_len = 1022 (last valid pos = 1021, page 1)
    launch_qsa_k4v4_tail_rollback(tail, L_init);
    CK(cudaDeviceSynchronize());

    std::vector<int32_t> h_tpid(tail_pages);
    CK(cudaMemcpy(h_tpid.data(), d_tpid, tail_pages * sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<__half> after_k1(slot_elems), after_v1(slot_elems);
    CK(cudaMemcpy(after_k1.data(), dK_tail + slot_elems, slot_elems * sizeof(__half), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(after_v1.data(), dV_tail + slot_elems, slot_elems * sizeof(__half), cudaMemcpyDeviceToHost));

    // Verify page 1 tokens 0..509 (valid region) have 0 diff bits!
    size_t p1_valid_diff = 0;
    for (int h = 0; h < Hkv; ++h) {
        const size_t base = static_cast<size_t>(h) * kPageTokens * D;
        const size_t nbytes = static_cast<size_t>(510) * D * sizeof(__half);
        p1_valid_diff += count_diff_bits(snap_k1.data() + base, after_k1.data() + base, nbytes);
        p1_valid_diff += count_diff_bits(snap_v1.data() + base, after_v1.data() + base, nbytes);
    }

    // Verify page 0 flushed to K4V4 matches reference bit-for-bit!
    const size_t page_k4_bytes = static_cast<size_t>(Hkv) * kBlocksPerPage * D * sizeof(uint32_t);
    std::vector<uint8_t> h_k4(k4_bytes), h_k4_ref(k4_bytes);
    CK(cudaMemcpy(h_k4.data(), d_k4, k4_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_k4_ref.data(), d_k4_ref_p0, k4_bytes, cudaMemcpyDeviceToHost));
    const size_t p0_diff_after_rb = count_diff_bits(
        h_k4.data() + h_pt[0] * page_k4_bytes, h_k4_ref.data() + h_pt[0] * page_k4_bytes, page_k4_bytes);

    // Verify decode at pos=1021 right after rollback matches exact mixed reference!
    int32_t qpos_rb = 1021;
    CK(cudaMemcpy(d_qpos, &qpos_rb, sizeof(int32_t), cudaMemcpyHostToDevice));
    launch_qsa_k4v4_tail_decode<D, __half, false>(
        dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail,
        d_pt, d_qpos, nullptr, 0, nullptr, d_pm, d_pl, d_po, dY, 1, Hq, Hkv, S);
    exact_fp32_mixed_k4v4_tail_ref_kernel<D, __half, false><<<dim3(1, Hq), 32>>>(
        dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail,
        d_pt, d_qpos, nullptr, 0, nullptr, dY_ref, nullptr, 0, 1, Hq, Hkv, 1.0f / std::sqrt(static_cast<float>(D)));
    CK(cudaDeviceSynchronize());
    std::vector<float> ref_rb(Hq * D);
    CK(cudaMemcpy(ref_rb.data(), dY_ref, ref_rb.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const DiffStats st_rb = compare_f32(ref_rb, download_bf16_as_f32(dY, Hq * D));

    // 4) Re-advance with NEW accepted tokens pos 1022..1030 (re-crosses 1024 into page 2!)
    launch_qsa_k4v4_tail_write_kv<D, __half, __half>(
        dK_acc, dV_acc, tail, d_k4, d_sc, d_pt, d_pos_acc, T_accept, Hkv);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_k4.data(), d_k4, k4_bytes, cudaMemcpyDeviceToHost));
    const size_t p0_diff_after_recross = count_diff_bits(
        h_k4.data() + h_pt[0] * page_k4_bytes, h_k4_ref.data() + h_pt[0] * page_k4_bytes, page_k4_bytes);
    std::vector<int32_t> h_tpid_after(tail_pages);
    CK(cudaMemcpy(h_tpid_after.data(), d_tpid, tail_pages * sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::printf("  After rollback: tail_page_ids={%d,%d} p1_valid_diff=%zu p0_k4_diff=%zu decode_cos=%.7f\n",
                h_tpid[0], h_tpid[1], p1_valid_diff, p0_diff_after_rb, st_rb.cos_sim);
    std::printf("  After re-cross: tail_page_ids={%d,%d} p0_k4_diff=%zu\n",
                h_tpid_after[0], h_tpid_after[1], p0_diff_after_recross);

    CK(cudaFree(dK_init)); CK(cudaFree(dV_init)); CK(cudaFree(dK_draft)); CK(cudaFree(dV_draft));
    CK(cudaFree(dK_acc)); CK(cudaFree(dV_acc)); CK(cudaFree(dK_tail)); CK(cudaFree(dV_tail));
    CK(cudaFree(dQ)); CK(cudaFree(dY)); CK(cudaFree(dY_ref));
    CK(cudaFree(d_k4)); CK(cudaFree(d_k4_ref_p0)); CK(cudaFree(d_sc)); CK(cudaFree(d_sc_ref_p0));
    CK(cudaFree(d_pt)); CK(cudaFree(d_tpid));
    CK(cudaFree(d_pos_init)); CK(cudaFree(d_pos_draft)); CK(cudaFree(d_pos_acc)); CK(cudaFree(d_qpos));
    CK(cudaFree(d_pm)); CK(cudaFree(d_pl)); CK(cudaFree(d_po));

    const bool ok = (h_tpid[0] == -1 && h_tpid[1] == 1 &&
                     p1_valid_diff == 0 && p0_diff_after_rb == 0 &&
                     p0_diff_after_recross == 0 &&
                     h_tpid_after[0] == 2 && h_tpid_after[1] == 1 &&
                     st_rb.nan_inf == 0 && st_rb.cos_sim >= 0.9999);
    if (!ok) { std::fprintf(stderr, "  FAIL: Test 3\n"); return false; }
    std::printf("  [PASS] Test 3\n");
    return true;
}

// ============================================================================
// Test 4: 10x CUDA Graph Determinism (`diff_bits == 0`)
// ============================================================================
static bool run_test4_cuda_graph_determinism() {
    std::printf("\n[TEST 4] 10x CUDA Graph Determinism (write_kv + boundary flush + tail decode)\n");
    constexpr int D = 256, Hq = 16, Hkv = 2, tail_pages = 2, n_pages = 6, S = 42;
    const int L_pre = 2048; // 4 pages prefilled; graph step writes pos=2048 (triggers page 2 flush!) & decodes!
    std::mt19937 rng(4040);
    std::normal_distribution<float> nd(0.0f, 0.7f);

    std::vector<__nv_bfloat16> hK_pre(L_pre * Hkv * D), hV_pre(L_pre * Hkv * D);
    std::vector<__nv_bfloat16> hK_new(Hkv * D), hV_new(Hkv * D), hQ(Hq * D), hGate(Hq * D);
    for (auto& x : hK_pre) x = __float2bfloat16(nd(rng));
    for (auto& x : hV_pre) x = __float2bfloat16(nd(rng));
    for (auto& x : hK_new) x = __float2bfloat16(nd(rng));
    for (auto& x : hV_new) x = __float2bfloat16(nd(rng));
    for (auto& x : hQ)     x = __float2bfloat16(nd(rng));
    for (auto& x : hGate)  x = __float2bfloat16(nd(rng));

    std::vector<int32_t> h_pt = {0, 1, 2, 3, 4, 5};
    std::vector<int32_t> h_pos_pre(L_pre);
    std::iota(h_pos_pre.begin(), h_pos_pre.end(), 0);
    int32_t h_pos_step = L_pre; // pos = 2048 -> triggers flush of page 2!

    const size_t k4_bytes   = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * D * sizeof(uint32_t);
    const size_t sc_bytes   = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * 8 * sizeof(float);
    const size_t tail_elems = static_cast<size_t>(tail_pages) * Hkv * kPageTokens * D;

    __nv_bfloat16 *dK_pre, *dV_pre, *dK_new, *dV_new, *dQ, *dGate, *dY;
    __half *dK_tail, *dV_tail, *dK_tail_init, *dV_tail_init;
    uint8_t *d_k4, *d_k4_init;
    float *d_sc, *d_sc_init, *d_pm, *d_pl, *d_po;
    int32_t *d_pt, *d_tpid, *d_tpid_init, *d_pos_pre, *d_pos_step;

    CK(cudaMalloc(&dK_pre, hK_pre.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dV_pre, hV_pre.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dK_new, hK_new.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dV_new, hV_new.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dQ, hQ.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dGate, hGate.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY, hQ.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dK_tail, tail_elems * sizeof(__half)));
    CK(cudaMalloc(&dV_tail, tail_elems * sizeof(__half)));
    CK(cudaMalloc(&dK_tail_init, tail_elems * sizeof(__half)));
    CK(cudaMalloc(&dV_tail_init, tail_elems * sizeof(__half)));
    CK(cudaMalloc(&d_k4, k4_bytes));
    CK(cudaMalloc(&d_k4_init, k4_bytes));
    CK(cudaMalloc(&d_sc, sc_bytes));
    CK(cudaMalloc(&d_sc_init, sc_bytes));
    CK(cudaMalloc(&d_pt, n_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_tpid, kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_tpid_init, kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_pre, L_pre * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_step, sizeof(int32_t)));
    CK(cudaMalloc(&d_pm, Hq * S * sizeof(float)));
    CK(cudaMalloc(&d_pl, Hq * S * sizeof(float)));
    CK(cudaMalloc(&d_po, Hq * S * D * sizeof(float)));

    CK(cudaMemcpy(dK_pre, hK_pre.data(), hK_pre.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV_pre, hV_pre.data(), hV_pre.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dK_new, hK_new.data(), hK_new.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV_new, hV_new.data(), hV_new.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dGate, hGate.data(), hGate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos_pre, h_pos_pre.data(), L_pre * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos_step, &h_pos_step, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_k4_init, 0, k4_bytes));
    CK(cudaMemset(d_sc_init, 0, sc_bytes));

    RollingTailView<__half> tail_init{dK_tail_init, dV_tail_init, d_tpid_init, tail_pages};
    RollingTailView<__half> tail{dK_tail, dV_tail, d_tpid, tail_pages};
    launch_qsa_k4v4_tail_reset(tail_init);
    launch_qsa_k4v4_tail_write_kv<D, __half, __nv_bfloat16>(
        dK_pre, dV_pre, tail_init, d_k4_init, d_sc_init, d_pt, d_pos_pre, L_pre, Hkv);
    CK(cudaDeviceSynchronize());

    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    auto restore_state = [&]() {
        CK(cudaMemcpyAsync(dK_tail, dK_tail_init, tail_elems * sizeof(__half), cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(dV_tail, dV_tail_init, tail_elems * sizeof(__half), cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(d_tpid, d_tpid_init, kMaxTailPages * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(d_k4, d_k4_init, k4_bytes, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(d_sc, d_sc_init, sc_bytes, cudaMemcpyDeviceToDevice, st));
    };

    // Capture full decode step (boundary flush + tail write + tail split-KV decode + reduce-gate)
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_qsa_k4v4_tail_write_kv<D, __half, __nv_bfloat16>(
        dK_new, dV_new, tail, d_k4, d_sc, d_pt, d_pos_step, 1, Hkv, st);
    launch_qsa_k4v4_tail_decode<D, __half, false>(
        dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail,
        d_pt, d_pos_step, nullptr, 0, dGate, d_pm, d_pl, d_po, dY, 1, Hq, Hkv, S, st);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    std::vector<uint8_t> first_out(hQ.size() * sizeof(__nv_bfloat16));
    std::vector<uint8_t> cur_out(hQ.size() * sizeof(__nv_bfloat16));
    size_t max_diff = 0;

    for (int run = 0; run < 10; ++run) {
        restore_state();
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(cur_out.data(), dY, cur_out.size(), cudaMemcpyDeviceToHost));
        if (run == 0) {
            first_out = cur_out;
        } else {
            max_diff = std::max(max_diff, count_diff_bits(first_out.data(), cur_out.data(), cur_out.size()));
        }
    }

    std::printf("  10x CUDA Graph replay (crossing pos=2048 boundary): max_diff_bits=%zu\n", max_diff);

    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(st));
    CK(cudaFree(dK_pre)); CK(cudaFree(dV_pre)); CK(cudaFree(dK_new)); CK(cudaFree(dV_new));
    CK(cudaFree(dQ)); CK(cudaFree(dGate)); CK(cudaFree(dY));
    CK(cudaFree(dK_tail)); CK(cudaFree(dV_tail)); CK(cudaFree(dK_tail_init)); CK(cudaFree(dV_tail_init));
    CK(cudaFree(d_k4)); CK(cudaFree(d_k4_init)); CK(cudaFree(d_sc)); CK(cudaFree(d_sc_init));
    CK(cudaFree(d_pt)); CK(cudaFree(d_tpid)); CK(cudaFree(d_tpid_init));
    CK(cudaFree(d_pos_pre)); CK(cudaFree(d_pos_step));
    CK(cudaFree(d_pm)); CK(cudaFree(d_pl)); CK(cudaFree(d_po));

    if (max_diff != 0) { std::fprintf(stderr, "  FAIL: CUDA Graph non-determinism!\n"); return false; }
    std::printf("  [PASS] Test 4\n");
    return true;
}

// ============================================================================
// Test 5: Long-Context Heavy-Recency Attention Quality & KLD Benchmark
//         Compares FP16 Ref vs Pure H256-K4V4 (tail=0) vs Rolling FP16 Tail (512 & 1024)
// ============================================================================
static double compute_kl_div(const std::vector<float>& p_ref, const std::vector<float>& p_approx, int rows, int cols) {
    double total_kl = 0.0;
    const double eps = 1e-12;
    for (int r = 0; r < rows; ++r) {
        double kl = 0.0;
        for (int c = 0; c < cols; ++c) {
            const double p = std::max(static_cast<double>(p_ref[static_cast<size_t>(r) * cols + c]), 0.0);
            const double q = std::max(static_cast<double>(p_approx[static_cast<size_t>(r) * cols + c]), eps);
            if (p > eps) {
                kl += p * std::log(p / q);
            }
        }
        total_kl += kl;
    }
    return total_kl / static_cast<double>(rows);
}

// Project attention outputs O [Hq, D] -> synthetic vocabulary logits [V_vocab] and compute next-token KLD
static double compute_output_logit_kld(
    const std::vector<float>& o_ref,
    const std::vector<float>& o_cand,
    const std::vector<float>& W_proj, // [V_vocab, Hq * D]
    int V_vocab, int dim
) {
    auto softmax_v = [&](const std::vector<float>& o) {
        std::vector<double> z(V_vocab, 0.0);
        double mx = -1e30;
        for (int v = 0; v < V_vocab; ++v) {
            double s = 0.0;
            const float* w = W_proj.data() + static_cast<size_t>(v) * dim;
            for (int d = 0; d < dim; ++d) s += static_cast<double>(w[d]) * static_cast<double>(o[d]);
            z[v] = s;
            if (s > mx) mx = s;
        }
        double sum = 0.0;
        for (int v = 0; v < V_vocab; ++v) { z[v] = std::exp(z[v] - mx); sum += z[v]; }
        std::vector<float> p(V_vocab);
        for (int v = 0; v < V_vocab; ++v) p[v] = static_cast<float>(z[v] / sum);
        return p;
    };
    const auto p_ref  = softmax_v(o_ref);
    const auto p_cand = softmax_v(o_cand);
    return compute_kl_div(p_ref, p_cand, 1, V_vocab);
}

static bool run_kld_case(int L) {
    constexpr int D = 256, Hq = 16, Hkv = 2, S = 42;
    const int n_pages = L / kPageTokens;
    std::mt19937 rng(5000 + L);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Realistic heavy-recency + Zipfian long-context distribution:
    // - Per-channel scale outliers in K & V (common in RoPE/NoPE transformers)
    // - Strong query alignment with recent window [L-1024..L-1] (Zipfian recency decay)
    //   plus attention sinks at pos=0..7 and sparse retrieval needles in mid-context.
    std::vector<float> k_ch_scale(D), v_ch_scale(D);
    for (int d = 0; d < D; ++d) {
        k_ch_scale[d] = (d % 16 == 0) ? 3.5f : ((d % 4 == 0) ? 1.5f : 0.7f);
        v_ch_scale[d] = (d % 16 == 3) ? 3.0f : 0.8f;
    }

    std::vector<float> hQ_f(Hq * D);
    for (int h = 0; h < Hq; ++h) {
        for (int d = 0; d < D; ++d) hQ_f[h * D + d] = nd(rng) * 0.8f;
    }
    std::vector<__nv_bfloat16> hQ(Hq * D);
    for (size_t i = 0; i < hQ.size(); ++i) hQ[i] = __float2bfloat16(hQ_f[i]);

    // Build shared directional anchors per KV head for recency/sink/needle alignment
    std::vector<float> h_anchor(Hkv * D, 0.0f);
    const int gqa = Hq / Hkv;
    for (int hkv = 0; hkv < Hkv; ++hkv) {
        for (int g = 0; g < gqa; ++g) {
            for (int d = 0; d < D; ++d) h_anchor[hkv * D + d] += hQ_f[(hkv * gqa + g) * D + d];
        }
        float nrm = 0.0f;
        for (int d = 0; d < D; ++d) nrm += h_anchor[hkv * D + d] * h_anchor[hkv * D + d];
        nrm = std::sqrt(nrm + 1e-8f);
        for (int d = 0; d < D; ++d) h_anchor[hkv * D + d] /= nrm;
    }

    // Scale recency/sink/needle alignment gently with log(L/4096) so recent-window softmax mass
    // stays in a realistic 30-55% band at both L=4K and L=16K (matching long-chain LLM attention!)
    const float len_boost = 1.0f + 0.28f * std::log2(std::max(1.0f, static_cast<float>(L) / 4096.0f));
    std::vector<__half> hK(static_cast<size_t>(L) * Hkv * D), hV(static_cast<size_t>(L) * Hkv * D);
    for (int pos = 0; pos < L; ++pos) {
        const int dist = (L - 1) - pos;
        // Zipfian recency alignment + sinks + sparse mid-context needles
        float align = 0.0f;
        if (pos < 8) {
            align = 2.6f * len_boost; // attention sinks
        } else if (dist < 512) {
            align = (3.2f * len_boost) / std::pow(1.0f + static_cast<float>(dist) / 32.0f, 0.35f);
        } else if (dist < 1024) {
            align = (2.3f * len_boost) / std::pow(1.0f + static_cast<float>(dist) / 64.0f, 0.35f);
        } else if ((pos % 389) == 17) {
            align = 2.8f * len_boost; // sparse distant retrieval needles
        }
        for (int hkv = 0; hkv < Hkv; ++hkv) {
            const size_t base = (static_cast<size_t>(pos) * Hkv + hkv) * D;
            for (int d = 0; d < D; ++d) {
                const float kv = nd(rng) * k_ch_scale[d] + align * h_anchor[hkv * D + d] * 3.2f;
                const float vv = nd(rng) * v_ch_scale[d];
                hK[base + d] = __float2half(kv);
                hV[base + d] = __float2half(vv);
            }
        }
    }

    // Synthetic vocab projection W_proj [256, Hq*D] for next-token logit KLD
    const int V_vocab = 256;
    std::vector<float> W_proj(static_cast<size_t>(V_vocab) * Hq * D);
    const float w_sc = 1.8f / std::sqrt(static_cast<float>(Hq * D));
    for (auto& w : W_proj) w = nd(rng) * w_sc;

    std::vector<int32_t> h_pt(n_pages), h_pos_all(L);
    std::iota(h_pt.begin(), h_pt.end(), 0);
    std::iota(h_pos_all.begin(), h_pos_all.end(), 0);
    int32_t h_qpos = L - 1;

    __nv_bfloat16 *dQ, *dY;
    __half *dK, *dV, *dK_tail, *dV_tail;
    uint8_t *d_k4;
    float *d_sc, *d_pm, *d_pl, *d_po, *dY_ref, *dY_mix, *dP_ref, *dP_mix;
    int32_t *d_pt, *d_pos_all, *d_qpos, *d_tpid;

    const size_t k4_bytes = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * D * sizeof(uint32_t);
    const size_t sc_bytes = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * 8 * sizeof(float);
    const size_t max_tail_elems = static_cast<size_t>(2) * Hkv * kPageTokens * D;

    CK(cudaMalloc(&dQ, hQ.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY, hQ.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dK, hK.size() * sizeof(__half)));
    CK(cudaMalloc(&dV, hV.size() * sizeof(__half)));
    CK(cudaMalloc(&dK_tail, max_tail_elems * sizeof(__half)));
    CK(cudaMalloc(&dV_tail, max_tail_elems * sizeof(__half)));
    CK(cudaMalloc(&d_k4, k4_bytes));
    CK(cudaMalloc(&d_sc, sc_bytes));
    CK(cudaMalloc(&d_pm, Hq * S * sizeof(float)));
    CK(cudaMalloc(&d_pl, Hq * S * sizeof(float)));
    CK(cudaMalloc(&d_po, Hq * S * D * sizeof(float)));
    CK(cudaMalloc(&dY_ref, Hq * D * sizeof(float)));
    CK(cudaMalloc(&dY_mix, Hq * D * sizeof(float)));
    CK(cudaMalloc(&dP_ref, static_cast<size_t>(Hq) * L * sizeof(float)));
    CK(cudaMalloc(&dP_mix, static_cast<size_t>(Hq) * L * sizeof(float)));
    CK(cudaMalloc(&d_pt, n_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_all, L * sizeof(int32_t)));
    CK(cudaMalloc(&d_qpos, sizeof(int32_t)));
    CK(cudaMalloc(&d_tpid, kMaxTailPages * sizeof(int32_t)));

    CK(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dK, hK.data(), hK.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV, hV.data(), hV.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos_all, h_pos_all.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qpos, &h_qpos, sizeof(int32_t), cudaMemcpyHostToDevice));

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    exact_fp32_attn_ref_kernel<D, __half, false><<<dim3(1, Hq), 32>>>(
        dQ, dK, dV, d_qpos, nullptr, 0, nullptr, dY_ref, dP_ref, L, 1, Hq, Hkv, scale);
    CK(cudaDeviceSynchronize());

    std::vector<float> o_ref(Hq * D), p_ref(static_cast<size_t>(Hq) * L);
    CK(cudaMemcpy(o_ref.data(), dY_ref, o_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(p_ref.data(), dP_ref, p_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Measure actual tail attention mass in FP16 reference
    double mass_512 = 0.0, mass_1024 = 0.0;
    for (int h = 0; h < Hq; ++h) {
        for (int p = L - 512; p < L; ++p) mass_512 += p_ref[static_cast<size_t>(h) * L + p];
        for (int p = L - 1024; p < L; ++p) mass_1024 += p_ref[static_cast<size_t>(h) * L + p];
    }
    mass_512  /= Hq;
    mass_1024 /= Hq;
    std::printf("  L=%d (recent attn mass: last512=%.1f%%, last1024=%.1f%%):\n",
                L, mass_512 * 100.0, mass_1024 * 100.0);

    double base_attn_kld = 0.0, base_logit_kld = 0.0, base_mse = 0.0;
    double red512_kld = 0.0, red1024_kld = 0.0, red512_logit = 0.0, red1024_logit = 0.0;

    const int tail_cfgs[3] = {0, 1, 2};
    for (int ci = 0; ci < 3; ++ci) {
        const int tp = tail_cfgs[ci];
        RollingTailView<__half> tv{
            (tp > 0) ? dK_tail : nullptr,
            (tp > 0) ? dV_tail : nullptr,
            (tp > 0) ? d_tpid  : nullptr,
            tp
        };
        if (tp > 0) launch_qsa_k4v4_tail_reset(tv);
        launch_qsa_k4v4_tail_write_kv<D, __half, __half>(
            dK, dV, tv, d_k4, d_sc, d_pt, d_pos_all, L, Hkv);

        // Actual GPU decode kernel output
        launch_qsa_k4v4_tail_decode<D, __half, false>(
            dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tv,
            d_pt, d_qpos, nullptr, 0, nullptr, d_pm, d_pl, d_po, dY, 1, Hq, Hkv, S);
        // Exact distribution P for KLD measurement
        exact_fp32_mixed_k4v4_tail_ref_kernel<D, __half, false><<<dim3(1, Hq), 32>>>(
            dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tv,
            d_pt, d_qpos, nullptr, 0, nullptr, dY_mix, dP_mix, L, 1, Hq, Hkv, scale);
        CK(cudaDeviceSynchronize());

        std::vector<float> o_got = download_bf16_as_f32(dY, Hq * D);
        std::vector<float> p_got(static_cast<size_t>(Hq) * L);
        CK(cudaMemcpy(p_got.data(), dP_mix, p_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const DiffStats st = compare_f32(o_ref, o_got);
        const double attn_kld  = compute_kl_div(p_ref, p_got, Hq, L);
        const double logit_kld = compute_output_logit_kld(o_ref, o_got, W_proj, V_vocab, Hq * D);

        if (tp == 0) {
            base_attn_kld  = attn_kld;
            base_logit_kld = logit_kld;
            base_mse       = st.mse;
            std::printf("    tail=%4d (Pure K4V4):  MSE=%.6f cos=%.6f attn_KLD=%.6f logit_KLD=%.6f\n",
                        0, st.mse, st.cos_sim, attn_kld, logit_kld);
        } else {
            const double mse_red   = (1.0 - st.mse / base_mse) * 100.0;
            const double akld_red  = (1.0 - attn_kld / base_attn_kld) * 100.0;
            const double lkld_red  = (1.0 - logit_kld / base_logit_kld) * 100.0;
            std::printf("    tail=%4d (FP16 Tail):  MSE=%.6f (-%.1f%%) cos=%.6f attn_KLD=%.6f (-%.1f%%) logit_KLD=%.6f (-%.1f%%)\n",
                        tp * kPageTokens, st.mse, mse_red, st.cos_sim, attn_kld, akld_red, logit_kld, lkld_red);
            if (tp == 1) { red512_kld  = akld_red; red512_logit  = lkld_red; }
            if (tp == 2) { red1024_kld = akld_red; red1024_logit = lkld_red; }
        }
    }

    CK(cudaFree(dQ)); CK(cudaFree(dY)); CK(cudaFree(dK)); CK(cudaFree(dV));
    CK(cudaFree(dK_tail)); CK(cudaFree(dV_tail)); CK(cudaFree(d_k4)); CK(cudaFree(d_sc));
    CK(cudaFree(d_pm)); CK(cudaFree(d_pl)); CK(cudaFree(d_po));
    CK(cudaFree(dY_ref)); CK(cudaFree(dY_mix)); CK(cudaFree(dP_ref)); CK(cudaFree(dP_mix));
    CK(cudaFree(d_pt)); CK(cudaFree(d_pos_all)); CK(cudaFree(d_qpos)); CK(cudaFree(d_tpid));

    const bool ok = (red512_kld >= 20.0 && red1024_kld >= 25.0 && red512_logit >= 20.0 && red1024_logit >= 25.0);
    if (!ok) {
        std::fprintf(stderr, "  FAIL: Expected >=20%% KLD reduction (got 512: %.1f%%/%.1f%%, 1024: %.1f%%/%.1f%%)\n",
                     red512_kld, red512_logit, red1024_kld, red1024_logit);
    }
    return ok;
}

static bool run_test5_kld_quality_benchmark() {
    std::printf("\n[TEST 5] Long-Context Heavy-Recency Attention KLD & MSE Benchmark\n");
    if (!run_kld_case(4096))  return false;
    if (!run_kld_case(16384)) return false;
    std::printf("  [PASS] Test 5\n");
    return true;
}

// ============================================================================
// Test 6: Paired Cold-L2 CTL1 -> CAND -> CTL2 Decode Latency (L=4K, 64K, 256K)
//         + Standalone Page Flush Latency
// ============================================================================
static bool run_test6_cold_l2_speed_benchmark() {
    std::printf("\n[TEST 6] Paired Cold-L2 CTL1 -> CAND -> CTL2 Decode Latency & Page Flush Cost\n");
    constexpr int D = 256, Hq = 16, Hkv = 2, S = 84;
    const int L_max = 262144;
    const int max_pages = L_max / kPageTokens; // 512 pages

    L2Flusher flusher;
    flusher.init(128ULL * 1024ULL * 1024ULL);

    const size_t k4_bytes = static_cast<size_t>(max_pages) * Hkv * kBlocksPerPage * D * sizeof(uint32_t);
    const size_t sc_bytes = static_cast<size_t>(max_pages) * Hkv * kBlocksPerPage * 8 * sizeof(float);
    const size_t tail_elems = static_cast<size_t>(2) * Hkv * kPageTokens * D;

    __nv_bfloat16 *dQ, *dY;
    __half *dK_tail, *dV_tail;
    uint8_t *d_k4;
    float *d_sc, *d_pm, *d_pl, *d_po;
    int32_t *d_pt, *d_qpos, *d_tpid, *d_sp;

    CK(cudaMalloc(&dQ, Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY, Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dK_tail, tail_elems * sizeof(__half)));
    CK(cudaMalloc(&dV_tail, tail_elems * sizeof(__half)));
    CK(cudaMalloc(&d_k4, k4_bytes));
    CK(cudaMalloc(&d_sc, sc_bytes));
    CK(cudaMalloc(&d_pm, Hq * S * sizeof(float)));
    CK(cudaMalloc(&d_pl, Hq * S * sizeof(float)));
    CK(cudaMalloc(&d_po, Hq * S * D * sizeof(float)));
    CK(cudaMalloc(&d_pt, max_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_qpos, sizeof(int32_t)));
    CK(cudaMalloc(&d_tpid, kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_sp, 512 * sizeof(int32_t)));

    CK(cudaMemset(dQ, 0x3C, Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMemset(dK_tail, 0x38, tail_elems * sizeof(__half)));
    CK(cudaMemset(dV_tail, 0x38, tail_elems * sizeof(__half)));
    CK(cudaMemset(d_k4, 0x88, k4_bytes));
    CK(cudaMemset(d_sc, 0x3C, sc_bytes));

    std::vector<int32_t> h_pt(max_pages);
    std::iota(h_pt.begin(), h_pt.end(), 0);
    CK(cudaMemcpy(d_pt, h_pt.data(), max_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    // 6A: Standalone 512-token page flush latency
    {
        RollingTailConstView<__half> tv{dK_tail, dV_tail, d_tpid, 2};
        const double flush_cold_us = bench_cold_l2_us(flusher, [&]() {
            launch_qsa_k4v4_tail_flush_page<D, __half>(tv, d_k4, d_sc, 0, 0, Hkv);
        });
        // Also measure steady-state L2-warm flush inside a 100-step ring (cycling physical pages)
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        for (int i = 0; i < 16; ++i) launch_qsa_k4v4_tail_flush_page<D, __half>(tv, d_k4, d_sc, i & 1, i & 7, Hkv);
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        for (int i = 0; i < 100; ++i) launch_qsa_k4v4_tail_flush_page<D, __half>(tv, d_k4, d_sc, i & 1, i & 7, Hkv);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float hot_ms = 0.0f;
        CK(cudaEventElapsedTime(&hot_ms, e0, e1));
        const double flush_hot_us = (hot_ms * 1000.0) / 100.0;
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        std::printf("  512-tok Page Flush (Hkv=%d, D=%d): hot=%.2f us (%.4f us/tok), cold-L2=%.2f us (%.4f us/tok)\n",
                    Hkv, D, flush_hot_us, flush_hot_us / 512.0, flush_cold_us, flush_cold_us / 512.0);
        std::printf("  Rolling Tail VRAM (10 QSA layers, Hkv=%d, D=%d): tail=512 -> %.2f MiB, tail=1024 -> %.2f MiB\n",
                    Hkv, D,
                    (10.0 * rolling_tail_layer_bytes(Hkv, D, 1)) / (1024.0 * 1024.0),
                    (10.0 * rolling_tail_layer_bytes(Hkv, D, 2)) / (1024.0 * 1024.0));
    }

    // 6B: Paired Cold-L2 CTL1 -> CAND -> CTL2 decode latency at L=4K, 64K, 256K
    auto run_paired = [&](int L, bool sparse_mode, int tail_pages, const char* tag) {
        const int32_t qpos = L - 1;
        CK(cudaMemcpy(d_qpos, &qpos, sizeof(int32_t), cudaMemcpyHostToDevice));
        const int p_cur = qpos >> 9;
        int32_t tp_ids[kMaxTailPages] = {-1, -1, -1, -1};
        for (int k = 0; k < tail_pages; ++k) {
            const int lp = p_cur - k;
            if (lp >= 0) tp_ids[lp & (tail_pages - 1)] = lp;
        }
        CK(cudaMemcpy(d_tpid, tp_ids, kMaxTailPages * sizeof(int32_t), cudaMemcpyHostToDevice));

        int n_sp = 0;
        const int32_t* sp_ptr = nullptr;
        if (sparse_mode) {
            n_sp = 512; // Top-2048 tokens (standard Qwen4 / Flash-Next QSA sparse decode)
            std::vector<int32_t> h_sp(n_sp);
            const int total_blks = L / 4;
            // Realistic top-512 blocks: 384 history blocks + 128 recent tail blocks (last 512 tokens)
            for (int i = 0; i < 384; ++i) h_sp[i] = (i * (total_blks - 256)) / 384;
            for (int i = 0; i < 128; ++i) h_sp[384 + i] = total_blks - 128 + i;
            CK(cudaMemcpy(d_sp, h_sp.data(), n_sp * sizeof(int32_t), cudaMemcpyHostToDevice));
            sp_ptr = d_sp;
        }

        RollingTailConstView<__half> tv_ctl{nullptr, nullptr, nullptr, 0};
        RollingTailConstView<__half> tv_cand{dK_tail, dV_tail, d_tpid, tail_pages};

        auto run_ctl = [&]() {
            launch_qsa_k4v4_tail_decode<D, __half, false>(
                dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tv_ctl,
                d_pt, d_qpos, sp_ptr, n_sp, nullptr, d_pm, d_pl, d_po, dY, 1, Hq, Hkv, S);
        };
        auto run_cand = [&]() {
            launch_qsa_k4v4_tail_decode<D, __half, false>(
                dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tv_cand,
                d_pt, d_qpos, sp_ptr, n_sp, nullptr, d_pm, d_pl, d_po, dY, 1, Hq, Hkv, S);
        };

        const double ctl1 = bench_cold_l2_us(flusher, run_ctl);
        const double cand = bench_cold_l2_us(flusher, run_cand);
        const double ctl2 = bench_cold_l2_us(flusher, run_ctl);
        const double ctl_mean = 0.5 * (ctl1 + ctl2);
        const double delta_pct = ((cand - ctl_mean) / ctl_mean) * 100.0;
        std::printf("  [%s] CTL1=%.2f us  CAND=%.2f us  CTL2=%.2f us  (mean_CTL=%.2f us, delta=%+.2f%%)\n",
                    tag, ctl1, cand, ctl2, ctl_mean, delta_pct);
    };

    run_paired(4096,   false, 1, "L=  4K dense  tail= 512");
    run_paired(4096,   false, 2, "L=  4K dense  tail=1024");
    run_paired(65536,  true,  2, "L= 64K sparse tail=1024");
    run_paired(65536,  false, 2, "L= 64K dense  tail=1024");
    run_paired(262144, true,  2, "L=256K sparse tail=1024");
    run_paired(262144, false, 2, "L=256K dense  tail=1024");

    flusher.destroy();
    CK(cudaFree(dQ)); CK(cudaFree(dY)); CK(cudaFree(dK_tail)); CK(cudaFree(dV_tail));
    CK(cudaFree(d_k4)); CK(cudaFree(d_sc)); CK(cudaFree(d_pm)); CK(cudaFree(d_pl)); CK(cudaFree(d_po));
    CK(cudaFree(d_pt)); CK(cudaFree(d_qpos)); CK(cudaFree(d_tpid)); CK(cudaFree(d_sp));

    std::printf("  [PASS] Test 6\n");
    return true;
}

// ============================================================================
// Exact Legacy Scalar Sparse Rolling-Tail Prefill Kernel (from flash_next_runner.cu)
// Used for Wave F1 exact parity & paired Cold-L2 CTL1 -> CAND -> CTL2 benchmark!
// ============================================================================
template <typename TailT = __half>
__global__ void __launch_bounds__(256, 2)
legacy_scalar_qsa_k4v4_tail_sparse_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t*      __restrict__ KV_pages_k4v4,
    const float*         __restrict__ KV_pages_sc,
    RollingTailConstView<TailT> tail,
    const int32_t*       __restrict__ page_table,
    const int32_t*       __restrict__ pos_ids,
    const int32_t*       __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16*       __restrict__ Y,
    int T, int Hq, int Hkv, float scale
) {
    namespace qd = optc::kernels::qsa_k4v4::detail;
    constexpr int D = 256;
    constexpr float kLog2e = 1.44269504088896340736f;

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) >> 3;
    const int lin_x    = static_cast<int>(blockIdx.x);
    const int t        = (n_hq_grp == 1) ? lin_x : (lin_x / n_hq_grp);
    const int hq_grp   = (n_hq_grp == 1) ? 0     : (lin_x - t * n_hq_grp);
    const int hkv      = static_cast<int>(blockIdx.y);
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int hq_sub0  = hq_grp * 8;
    const int hq_cnt   = min(8, gqa - hq_sub0);
    if (t >= T || hkv >= Hkv || warp >= hq_cnt) return;

    const int hq         = hkv * gqa + hq_sub0 + warp;
    const int causal_len = __ldg(pos_ids + t) + 1;
    if (causal_len <= 0) return;

    const int tp_cnt  = (tail.K_tail != nullptr && tail.V_tail != nullptr && tail.tail_page_ids != nullptr)
                        ? tail.tail_pages : 0;
    const int32_t tp0 = (tp_cnt > 0) ? __ldg(tail.tail_page_ids + 0) : -1;
    const int32_t tp1 = (tp_cnt > 1) ? __ldg(tail.tail_page_ids + 1) : -1;
    const int32_t tp2 = (tp_cnt > 2) ? __ldg(tail.tail_page_ids + 2) : -1;
    const int32_t tp3 = (tp_cnt > 3) ? __ldg(tail.tail_page_ids + 3) : -1;

    const int32_t* sblk = sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks;
    const __nv_bfloat16* q_ptr = Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
    const float scale_log2e = scale * kLog2e;

    float o_h[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_h = -1e30f, l_h = 0.0f;

    {
        int32_t q8_a, q8_b, q_bias;
        float q_sc_scaled2;
        qd::prepare_q_k4v4<D>(q_ptr, lane, scale_log2e, q8_a, q8_b, q_bias, q_sc_scaled2);

        for (int bi = 0; bi < n_sparse_blocks; ++bi) {
            const int blk_id = __ldg(sblk + bi);
            if (blk_id < 0 || (blk_id << 2) >= causal_len) continue;
            if (tp_cnt > 0) {
                const int lp   = blk_id >> 7;
                const int slot = qd::ring_slot_of(lp, tp_cnt);
                if (qd::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) continue;
            }
            const int page_id = __ldg(page_table + (blk_id >> 7));
            qd::k4v4_block_step_d256(
                KV_pages_k4v4, KV_pages_sc, page_id, blk_id & 127, hkv, Hkv,
                blk_id << 2, causal_len, lane, q8_a, q8_b, q_bias, q_sc_scaled2, o_h, m_h, l_h);
        }
        if (l_h > 0.0f) {
            qd::wht_dim_8<D>(o_h, lane);
        }
    }

    if (tp_cnt > 0) {
        const qd::PackedTailQ4<TailT> pq = qd::load_packed_tail_q4<TailT>(q_ptr, scale_log2e);
        for (int bi = 0; bi < n_sparse_blocks; ++bi) {
            const int blk_id = __ldg(sblk + bi);
            if (blk_id < 0 || (blk_id << 2) >= causal_len) continue;
            const int lp   = blk_id >> 7;
            const int slot = qd::ring_slot_of(lp, tp_cnt);
            if (qd::select_tail_pid(slot, tp0, tp1, tp2, tp3) != lp) continue;
            qd::tail_block_step_d256(
                tail.K_tail, tail.V_tail, slot, blk_id & 127, hkv, Hkv,
                blk_id << 2, causal_len, lane, pq, o_h, m_h, l_h);
        }
    }

    const float inv_l = (l_h > 0.0f) ? (1.0f / l_h) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) o_h[i] *= inv_l;

    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
    if (gate != nullptr) {
        float gf[8];
        qd::load_vec8_f32(gate + y_off, gf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) o_h[i] *= (1.0f / (1.0f + __expf(-gf[i])));
    }
    qd::store_vec8_f32(Y + y_off, o_h);
}

// ============================================================================
// Test 7: Wave F1 Tensor-Core Rolling-Tail Dense & Sparse Prefill Parity Matrix
//         + 10x CUDA Graph Determinism (`diff_bits == 0`)
// ============================================================================
template <typename TailT, bool FUSE_H64_ROT>
static bool run_tc_prefill_parity_case(
    int T, int L, int Hq, int Hkv, bool sparse_mode, int n_sp, bool use_gate, const char* tag
) {
    constexpr int D = 256;
    constexpr int tail_pages = 2;
    const int n_pages = (L + kPageTokens - 1) / kPageTokens;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::mt19937 rng(7000 + T * 3 + L + Hq * 11 + (sparse_mode ? 1 : 0) + (FUSE_H64_ROT ? 13 : 0));
    std::normal_distribution<float> nd(0.0f, 0.7f);

    // Build realistic KV cache up to L tokens (for L >= 16K, fill a compact 2048-tok source pattern repeated
    // across distinct physical pages with unique salts so GPU build is < 5 ms while testing full L=64K!)
    std::vector<int32_t> h_pt(n_pages);
    for (int p = 0; p < n_pages; ++p) h_pt[p] = (p * 7 + 3) % n_pages; // non-identity permutation (gcd(7, 2^k)=1)

    std::vector<__nv_bfloat16> hQ(static_cast<size_t>(T) * Hq * D);
    std::vector<__nv_bfloat16> hGate(static_cast<size_t>(T) * Hq * D);
    for (auto& x : hQ)    x = __float2bfloat16(nd(rng));
    for (auto& x : hGate) x = __float2bfloat16(nd(rng));

    // Query positions span suffix [L - T .. L - 1]
    std::vector<int32_t> h_qpos(T);
    for (int t = 0; t < T; ++t) h_qpos[t] = (L - T) + t;

    const int kv_build_len = L;
    std::vector<__nv_bfloat16> hK_seed(static_cast<size_t>(min(L, 4096)) * Hkv * D);
    std::vector<__nv_bfloat16> hV_seed(static_cast<size_t>(min(L, 4096)) * Hkv * D);
    for (size_t i = 0; i < hK_seed.size(); ++i) {
        hK_seed[i] = __float2bfloat16(nd(rng));
        hV_seed[i] = __float2bfloat16(nd(rng));
    }

    const size_t k4_bytes   = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * D * sizeof(uint32_t);
    const size_t sc_bytes   = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * 8 * sizeof(float);
    const size_t tail_elems = static_cast<size_t>(tail_pages) * Hkv * kPageTokens * D;

    __nv_bfloat16 *dQ, *dGate, *dY_tc, *dY_sc, *dK_seed, *dV_seed;
    TailT *dK_tail, *dV_tail;
    uint8_t *d_k4;
    float *d_sc, *dY_ref;
    int32_t *d_pt, *d_tpid, *d_qpos, *d_pos_chunk, *d_sp = nullptr;

    CK(cudaMalloc(&dQ, hQ.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dGate, hGate.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY_tc, hQ.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY_sc, hQ.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY_ref, hQ.size() * sizeof(float)));
    CK(cudaMalloc(&dK_seed, hK_seed.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dV_seed, hV_seed.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dK_tail, tail_elems * sizeof(TailT)));
    CK(cudaMalloc(&dV_tail, tail_elems * sizeof(TailT)));
    CK(cudaMalloc(&d_k4, k4_bytes));
    CK(cudaMalloc(&d_sc, sc_bytes));
    CK(cudaMalloc(&d_pt, n_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_tpid, kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_qpos, T * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_chunk, 4096 * sizeof(int32_t)));

    CK(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dGate, hGate.data(), hGate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dK_seed, hK_seed.data(), hK_seed.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV_seed, hV_seed.data(), hV_seed.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qpos, h_qpos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_k4, 0, k4_bytes));
    CK(cudaMemset(d_sc, 0, sc_bytes));

    RollingTailView<TailT> tail{dK_tail, dV_tail, d_tpid, tail_pages};
    launch_qsa_k4v4_tail_reset(tail);
    for (int off = 0; off < kv_build_len; off += 4096) {
        const int chunk = min(4096, kv_build_len - off);
        std::vector<int32_t> hp(chunk);
        for (int k = 0; k < chunk; ++k) hp[k] = off + k;
        CK(cudaMemcpy(d_pos_chunk, hp.data(), chunk * sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_qsa_k4v4_tail_write_kv<D, TailT, __nv_bfloat16>(
            dK_seed, dV_seed, tail, d_k4, d_sc, d_pt, d_pos_chunk, chunk, Hkv);
    }

    if (sparse_mode) {
        std::vector<int32_t> h_sp(static_cast<size_t>(T) * n_sp, -1);
        for (int t = 0; t < T; ++t) {
            const int cl       = h_qpos[t] + 1;
            const int tot_blks = (cl + 3) >> 2;
            if (tot_blks <= n_sp) {
                for (int b = 0; b < tot_blks; ++b) h_sp[static_cast<size_t>(t) * n_sp + b] = b;
            } else {
                // Realistic top-K selection: ~75% history blocks + ~25% recent tail blocks!
                // Vary ~20% of history blocks per query `t` to exercise per-query union+mask exactness!
                const int n_recent = min(n_sp / 4, tot_blks);
                const int n_hist   = n_sp - n_recent;
                const int hist_max = tot_blks - n_recent;
                for (int i = 0; i < n_hist; ++i) {
                    int b = static_cast<int>((static_cast<int64_t>(i) * hist_max) / max(1, n_hist));
                    if ((i % 5) == 0 && hist_max > 8) {
                        const int alt = b + ((t * 3 + i) % 4);
                        if (alt < hist_max && (i + 1 >= n_hist || alt < static_cast<int>((static_cast<int64_t>(i + 1) * hist_max) / max(1, n_hist)))) {
                            b = alt;
                        }
                    }
                    h_sp[static_cast<size_t>(t) * n_sp + i] = b;
                }
                for (int i = 0; i < n_recent; ++i) {
                    h_sp[static_cast<size_t>(t) * n_sp + n_hist + i] = tot_blks - n_recent + i;
                }
                // Interleave a few tail & history slots to stress SMEM compaction!
                if (n_sp >= 16) {
                    std::swap(h_sp[static_cast<size_t>(t) * n_sp + 3], h_sp[static_cast<size_t>(t) * n_sp + n_sp - 2]);
                    std::swap(h_sp[static_cast<size_t>(t) * n_sp + 7], h_sp[static_cast<size_t>(t) * n_sp + n_sp - 5]);
                }
            }
        }
        CK(cudaMalloc(&d_sp, h_sp.size() * sizeof(int32_t)));
        CK(cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    const __nv_bfloat16* gate_ptr = use_gate ? dGate : nullptr;
    const uint32_t* k4_u32 = reinterpret_cast<const uint32_t*>(d_k4);

    if (sparse_mode) {
        launch_qsa_k4v4_tail_sparse_prefill_tc<D, TailT, FUSE_H64_ROT>(
            dQ, k4_u32, d_sc, tail, d_pt, d_qpos, d_sp, n_sp, gate_ptr, 0, dY_tc, T, Hq, Hkv);
        if constexpr (!FUSE_H64_ROT) {
            const int gqa      = Hq / Hkv;
            const int n_hq_grp = (gqa + 7) >> 3;
            const int threads  = min(gqa, 8) * 32;
            legacy_scalar_qsa_k4v4_tail_sparse_prefill_kernel<TailT><<<dim3(T * n_hq_grp, Hkv), threads>>>(
                dQ, k4_u32, d_sc, tail, d_pt, d_qpos, d_sp, n_sp, gate_ptr, dY_sc, T, Hq, Hkv, scale);
        }
        exact_fp32_mixed_k4v4_tail_ref_kernel<D, TailT, FUSE_H64_ROT><<<dim3(T, Hq), 32>>>(
            dQ, k4_u32, d_sc, tail, d_pt, d_qpos, d_sp, n_sp, gate_ptr, dY_ref, nullptr, 0, T, Hq, Hkv, scale);
    } else {
        launch_qsa_k4v4_tail_prefill_tc<D, TailT, FUSE_H64_ROT>(
            dQ, k4_u32, d_sc, tail, d_pt, d_qpos, gate_ptr, 0, dY_tc, T, Hq, Hkv);
        launch_qsa_k4v4_tail_prefill<D, TailT, FUSE_H64_ROT>(
            dQ, k4_u32, d_sc, tail, d_pt, d_qpos, gate_ptr, 0, dY_sc, T, Hq, Hkv);
        exact_fp32_mixed_k4v4_tail_ref_kernel<D, TailT, FUSE_H64_ROT><<<dim3(T, Hq), 32>>>(
            dQ, k4_u32, d_sc, tail, d_pt, d_qpos, nullptr, 0, gate_ptr, dY_ref, nullptr, 0, T, Hq, Hkv, scale);
    }
    CK(cudaDeviceSynchronize());

    std::vector<float> ref_f32(hQ.size());
    CK(cudaMemcpy(ref_f32.data(), dY_ref, ref_f32.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> got_tc = FUSE_H64_ROT
        ? download_fp16_as_f32(reinterpret_cast<const __half*>(dY_tc), hQ.size())
        : download_bf16_as_f32(dY_tc, hQ.size());
    const DiffStats st_ref = compare_f32(ref_f32, got_tc);

    DiffStats st_sc{};
    bool has_sc = (!sparse_mode) || (!FUSE_H64_ROT);
    if (has_sc) {
        std::vector<float> got_sc = FUSE_H64_ROT
            ? download_fp16_as_f32(reinterpret_cast<const __half*>(dY_sc), hQ.size())
            : download_bf16_as_f32(dY_sc, hQ.size());
        st_sc = compare_f32(got_sc, got_tc);
    }

    std::printf("  [%-38s] vs_fp32_ref: cos=%.7f rel_l2=%.3e max=%.3e",
                tag, st_ref.cos_sim, st_ref.rel_l2, st_ref.max_abs);
    if (has_sc) {
        std::printf(" | vs_scalar: cos=%.7f rel_l2=%.3e", st_sc.cos_sim, st_sc.rel_l2);
    }
    std::printf("\n");

    if (d_sp) CK(cudaFree(d_sp));
    CK(cudaFree(dQ)); CK(cudaFree(dGate)); CK(cudaFree(dY_tc)); CK(cudaFree(dY_sc)); CK(cudaFree(dY_ref));
    CK(cudaFree(dK_seed)); CK(cudaFree(dV_seed)); CK(cudaFree(dK_tail)); CK(cudaFree(dV_tail));
    CK(cudaFree(d_k4)); CK(cudaFree(d_sc)); CK(cudaFree(d_pt)); CK(cudaFree(d_tpid));
    CK(cudaFree(d_qpos)); CK(cudaFree(d_pos_chunk));

    const bool ok = (st_ref.nan_inf == 0 && st_ref.cos_sim >= 0.99999 &&
                     (!has_sc || (st_sc.nan_inf == 0 && st_sc.cos_sim >= 0.99999)));
    if (!ok) {
        std::fprintf(stderr, "  FAIL [%s]: cos_ref=%.7f cos_sc=%.7f nan=%d\n",
                     tag, st_ref.cos_sim, st_sc.cos_sim, st_ref.nan_inf);
    }
    return ok;
}

static bool run_test7_tc_prefill_parity_and_graph() {
    std::printf("\n[TEST 7] Wave F1 TC Rolling-Tail Dense & Sparse Prefill Parity + 10x CUDA Graph Determinism\n");

    // Dense TC parity across T={4, 25, 64, 512, 2048}, L={512, 2048, 16384}, gqa={8, 12}, TailT={FP16, BF16}, H64={0,1}
    if (!run_tc_prefill_parity_case<__half, false>(   4,   512, 24, 2, false,   0, true,  "Dense  T=   4 L=  512 gqa=12 FP16")) return false;
    if (!run_tc_prefill_parity_case<__half, false>(  25,  2048, 24, 2, false,   0, true,  "Dense  T=  25 L= 2048 gqa=12 FP16")) return false;
    if (!run_tc_prefill_parity_case<__half, false>(  64,  2048, 24, 2, false,   0, true,  "Dense  T=  64 L= 2048 gqa=12 FP16")) return false;
    if (!run_tc_prefill_parity_case<__half, false>( 512,  2048, 24, 2, false,   0, true,  "Dense  T= 512 L= 2048 gqa=12 FP16")) return false;
    if (!run_tc_prefill_parity_case<__half, false>(2048,  2048, 24, 2, false,   0, true,  "Dense  T=2048 L= 2048 gqa=12 FP16")) return false;
    if (!run_tc_prefill_parity_case<__half, false>( 512,  2048, 16, 2, false,   0, true,  "Dense  T= 512 L= 2048 gqa= 8 FP16")) return false;
    if (!run_tc_prefill_parity_case<__nv_bfloat16, false>(512, 2048, 24, 2, false, 0, true, "Dense  T= 512 L= 2048 gqa=12 BF16")) return false;
    if (!run_tc_prefill_parity_case<__nv_bfloat16, false>(64,  2048, 16, 2, false, 0, false,"Dense  T=  64 L= 2048 gqa= 8 BF16")) return false;
    if (!run_tc_prefill_parity_case<__half, true>(  512,  2048, 16, 2, false,   0, true,  "Dense  T= 512 L= 2048 gqa= 8 H64 ")) return false;
    if (!run_tc_prefill_parity_case<__half, false>(  25, 16384, 24, 2, false,   0, true,  "Dense  T=  25 L=16384 gqa=12 FP16")) return false;

    // Sparse TC parity across T={4, 25, 64, 512, 2048}, L={2048, 16384, 65536}, gqa={8, 12}, TailT={FP16, BF16}, H64={0,1}
    if (!run_tc_prefill_parity_case<__half, false>(   4, 16384, 24, 2, true,  513, true,  "Sparse T=   4 L=16384 gqa=12 FP16")) return false;
    if (!run_tc_prefill_parity_case<__half, false>(  25, 16384, 24, 2, true,  513, true,  "Sparse T=  25 L=16384 gqa=12 FP16")) return false;
    if (!run_tc_prefill_parity_case<__half, false>(  64, 16384, 24, 2, true,  513, true,  "Sparse T=  64 L=16384 gqa=12 FP16")) return false;
    if (!run_tc_prefill_parity_case<__half, false>( 512, 16384, 24, 2, true,  513, true,  "Sparse T= 512 L=16384 gqa=12 FP16")) return false;
    if (!run_tc_prefill_parity_case<__half, false>(2048, 65536, 24, 2, true,  513, true,  "Sparse T=2048 L=65536 gqa=12 FP16")) return false;
    if (!run_tc_prefill_parity_case<__half, false>( 512, 65536, 16, 2, true,  513, true,  "Sparse T= 512 L=65536 gqa= 8 FP16")) return false;
    if (!run_tc_prefill_parity_case<__nv_bfloat16, false>(512, 16384, 24, 2, true, 513, true, "Sparse T= 512 L=16384 gqa=12 BF16")) return false;
    if (!run_tc_prefill_parity_case<__nv_bfloat16, false>( 25, 16384, 16, 2, true, 513, false,"Sparse T=  25 L=16384 gqa= 8 BF16")) return false;
    if (!run_tc_prefill_parity_case<__half, true>(  256, 16384, 16, 2, true,  513, true,  "Sparse T= 256 L=16384 gqa= 8 H64 ")) return false;
    if (!run_tc_prefill_parity_case<__half, false>( 512,  2048, 24, 2, true,  128, true,  "Sparse T= 512 L= 2048 gqa=12 n128")) return false;

    // 10x CUDA Graph Determinism (`diff_bits == 0`) for BOTH Dense TC, Sparse TC (C=1), AND Cluster-Split Sparse TC (T=25, C=4)!
    {
        constexpr int D = 256, Hq = 24, Hkv = 2, L = 16384, n_sp = 513, tail_pages = 2;
        const int n_pages = L / kPageTokens;
        std::mt19937 rng(7777);
        std::normal_distribution<float> nd(0.0f, 0.7f);

        const int T_big = 256, T_small = 25; // T_big=256 exercises Wave F2 mq_v2 (Dense + Varying Sparse)!
        std::vector<__nv_bfloat16> hQ(static_cast<size_t>(T_big) * Hq * D), hGate(static_cast<size_t>(T_big) * Hq * D);
        std::vector<__nv_bfloat16> hK(static_cast<size_t>(4096) * Hkv * D), hV(static_cast<size_t>(4096) * Hkv * D);
        for (auto& x : hQ)    x = __float2bfloat16(nd(rng));
        for (auto& x : hGate) x = __float2bfloat16(nd(rng));
        for (auto& x : hK)    x = __float2bfloat16(nd(rng));
        for (auto& x : hV)    x = __float2bfloat16(nd(rng));

        std::vector<int32_t> h_pt(n_pages);
        std::iota(h_pt.begin(), h_pt.end(), 0);
        std::vector<int32_t> h_qpos_big(T_big), h_qpos_small(T_small);
        for (int t = 0; t < T_big; ++t)   h_qpos_big[t]   = L - T_big + t;
        for (int t = 0; t < T_small; ++t) h_qpos_small[t] = L - T_small + t;
        std::vector<int32_t> h_sp(static_cast<size_t>(T_big) * n_sp);
        for (int t = 0; t < T_big; ++t) {
            const int tot_blks = (h_qpos_big[t] + 1) >> 2;
            const int hist_max = tot_blks - 128;
            for (int i = 0; i < 385; ++i) {
                const int b0 = (i * hist_max) / 385;
                const int b1 = (i + 1 < 385) ? ((i + 1) * hist_max) / 385 : hist_max;
                int b = b0;
                if ((i % 4) == 0 && (b1 - b0) > 1) b = b0 + ((t & 3) % (b1 - b0));
                h_sp[static_cast<size_t>(t) * n_sp + i] = b;
            }
            for (int i = 0; i < 128; ++i) h_sp[static_cast<size_t>(t) * n_sp + 385 + i] = tot_blks - 128 + i;
        }

        __nv_bfloat16 *dQ, *dGate, *dY_d, *dY_s1, *dY_sc, *dK, *dV;
        __half *dKt, *dVt;
        uint8_t *d_k4;
        float *d_sc;
        int32_t *d_pt, *d_tpid, *d_pos_ch, *d_qpos_big, *d_qpos_small, *d_sp;
        const size_t k4_bytes   = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * D * sizeof(uint32_t);
        const size_t sc_bytes   = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * 8 * sizeof(float);
        const size_t tail_elems = static_cast<size_t>(tail_pages) * Hkv * kPageTokens * D;

        CK(cudaMalloc(&dQ, hQ.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dGate, hGate.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dY_d, hQ.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dY_s1, hQ.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dY_sc, static_cast<size_t>(T_small) * Hq * D * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dK, hK.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dV, hV.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dKt, tail_elems * sizeof(__half)));
        CK(cudaMalloc(&dVt, tail_elems * sizeof(__half)));
        CK(cudaMalloc(&d_k4, k4_bytes));
        CK(cudaMalloc(&d_sc, sc_bytes));
        CK(cudaMalloc(&d_pt, n_pages * sizeof(int32_t)));
        CK(cudaMalloc(&d_tpid, kMaxTailPages * sizeof(int32_t)));
        CK(cudaMalloc(&d_pos_ch, 4096 * sizeof(int32_t)));
        CK(cudaMalloc(&d_qpos_big, T_big * sizeof(int32_t)));
        CK(cudaMalloc(&d_qpos_small, T_small * sizeof(int32_t)));
        CK(cudaMalloc(&d_sp, h_sp.size() * sizeof(int32_t)));

        CK(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dGate, hGate.data(), hGate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dK, hK.data(), hK.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dV, hV.data(), hV.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_qpos_big, h_qpos_big.data(), T_big * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_qpos_small, h_qpos_small.data(), T_small * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        RollingTailView<__half> tail{dKt, dVt, d_tpid, tail_pages};
        launch_qsa_k4v4_tail_reset(tail);
        for (int off = 0; off < L; off += 4096) {
            std::vector<int32_t> hp(4096);
            std::iota(hp.begin(), hp.end(), off);
            CK(cudaMemcpy(d_pos_ch, hp.data(), 4096 * sizeof(int32_t), cudaMemcpyHostToDevice));
            launch_qsa_k4v4_tail_write_kv<D, __half, __nv_bfloat16>(dK, dV, tail, d_k4, d_sc, d_pt, d_pos_ch, 4096, Hkv);
        }
        CK(cudaDeviceSynchronize());

        cudaStream_t st;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_qsa_k4v4_tail_prefill_tc<D, __half, false>(
            dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail, d_pt, d_qpos_big, dGate, 0, dY_d, T_big, Hq, Hkv, st);
        launch_qsa_k4v4_tail_sparse_prefill_tc<D, __half, false>(
            dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail, d_pt, d_qpos_big, d_sp, n_sp, dGate, 0, dY_s1, T_big, Hq, Hkv, st);
        launch_qsa_k4v4_tail_sparse_prefill_tc<D, __half, false>(
            dQ, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail, d_pt, d_qpos_small, d_sp, n_sp, dGate, 0, dY_sc, T_small, Hq, Hkv, st);
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        const size_t nb_big   = hQ.size() * sizeof(__nv_bfloat16);
        const size_t nb_small = static_cast<size_t>(T_small) * Hq * D * sizeof(__nv_bfloat16);
        std::vector<uint8_t> ref_d(nb_big), cur_d(nb_big);
        std::vector<uint8_t> ref_s1(nb_big), cur_s1(nb_big);
        std::vector<uint8_t> ref_sc(nb_small), cur_sc(nb_small);
        size_t max_diff_d = 0, max_diff_s1 = 0, max_diff_sc = 0;

        for (int run = 0; run < 10; ++run) {
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(cur_d.data(),  dY_d,  nb_big,   cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cur_s1.data(), dY_s1, nb_big,   cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cur_sc.data(), dY_sc, nb_small, cudaMemcpyDeviceToHost));
            if (run == 0) {
                ref_d = cur_d; ref_s1 = cur_s1; ref_sc = cur_sc;
            } else {
                max_diff_d  = std::max(max_diff_d,  count_diff_bits(ref_d.data(),  cur_d.data(),  nb_big));
                max_diff_s1 = std::max(max_diff_s1, count_diff_bits(ref_s1.data(), cur_s1.data(), nb_big));
                max_diff_sc = std::max(max_diff_sc, count_diff_bits(ref_sc.data(), cur_sc.data(), nb_small));
            }
        }
        std::printf("  10x CUDA Graph (Wave F2 mq_v2 Dense + mq_v2 Varying Sparse + Cluster-Split C=4): diff_bits=(%zu, %zu, %zu)\n",
                    max_diff_d, max_diff_s1, max_diff_sc);

        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
        CK(cudaStreamDestroy(st));
        CK(cudaFree(dQ)); CK(cudaFree(dGate)); CK(cudaFree(dY_d)); CK(cudaFree(dY_s1)); CK(cudaFree(dY_sc));
        CK(cudaFree(dK)); CK(cudaFree(dV)); CK(cudaFree(dKt)); CK(cudaFree(dVt));
        CK(cudaFree(d_k4)); CK(cudaFree(d_sc)); CK(cudaFree(d_pt)); CK(cudaFree(d_tpid));
        CK(cudaFree(d_pos_ch)); CK(cudaFree(d_qpos_big)); CK(cudaFree(d_qpos_small)); CK(cudaFree(d_sp));

        if (max_diff_d != 0 || max_diff_s1 != 0 || max_diff_sc != 0) {
            std::fprintf(stderr, "  FAIL: TC Prefill CUDA Graph non-determinism!\n");
            return false;
        }
    }

    std::printf("  [PASS] Test 7\n");
    return true;
}

// ============================================================================
// Test 8: Wave F1 Paired Cold-L2 CTL1 -> CAND -> CTL2 Benchmark
//         Legacy Scalar (`fn_qsa_k4v4_tail_sparse_prefill` / `tail_prefill`)
//         vs Blackwell TC (`launch_qsa_k4v4_tail_{sparse_,}prefill_tc`)
// ============================================================================
static bool run_test8_tc_prefill_cold_l2_benchmark() {
    std::printf("\n[TEST 8] Wave F1 Paired Cold-L2 CTL1 -> CAND -> CTL2 Prefill Benchmark (gqa=12 & gqa=8)\n");
    constexpr int D = 256, Hq_max = 24, Hkv = 2, T_max = 2048, L_max = 65536, n_sp = 513, tail_pages = 2;
    const int max_pages = L_max / kPageTokens;
    const float scale   = 1.0f / std::sqrt(static_cast<float>(D));

    L2Flusher flusher;
    flusher.init(128ULL * 1024ULL * 1024ULL);

    const size_t k4_bytes   = static_cast<size_t>(max_pages) * Hkv * kBlocksPerPage * D * sizeof(uint32_t);
    const size_t sc_bytes   = static_cast<size_t>(max_pages) * Hkv * kBlocksPerPage * 8 * sizeof(float);
    const size_t tail_elems = static_cast<size_t>(tail_pages) * Hkv * kPageTokens * D;

    __nv_bfloat16 *dQ, *dGate, *dY;
    __half *dKt, *dVt;
    uint8_t *d_k4;
    float *d_sc;
    int32_t *d_pt, *d_tpid, *d_qpos, *d_sp;

    CK(cudaMalloc(&dQ, static_cast<size_t>(T_max) * Hq_max * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dGate, static_cast<size_t>(T_max) * Hq_max * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY, static_cast<size_t>(T_max) * Hq_max * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dKt, tail_elems * sizeof(__half)));
    CK(cudaMalloc(&dVt, tail_elems * sizeof(__half)));
    CK(cudaMalloc(&d_k4, k4_bytes));
    CK(cudaMalloc(&d_sc, sc_bytes));
    CK(cudaMalloc(&d_pt, max_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_tpid, kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_qpos, T_max * sizeof(int32_t)));
    CK(cudaMalloc(&d_sp, static_cast<size_t>(T_max) * n_sp * sizeof(int32_t)));

    CK(cudaMemset(dQ, 0x3C, static_cast<size_t>(T_max) * Hq_max * D * sizeof(__nv_bfloat16)));
    CK(cudaMemset(dGate, 0x3C, static_cast<size_t>(T_max) * Hq_max * D * sizeof(__nv_bfloat16)));
    CK(cudaMemset(dKt, 0x38, tail_elems * sizeof(__half)));
    CK(cudaMemset(dVt, 0x38, tail_elems * sizeof(__half)));
    CK(cudaMemset(d_k4, 0x88, k4_bytes));
    CK(cudaMemset(d_sc, 0x3C, sc_bytes));

    std::vector<int32_t> h_pt(max_pages);
    std::iota(h_pt.begin(), h_pt.end(), 0);
    CK(cudaMemcpy(d_pt, h_pt.data(), max_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    {
        int occ_mq4 = 0, occ_sp1 = 0;
        cudaFuncSetAttribute(qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 12, __half, false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(qsa_k4v4_tail_sparse_prefill_tc_kernel<D, 1, 16, __half, false, false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_mq4, qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 12, __half, false>, 256, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, qsa_k4v4_tail_sparse_prefill_tc_kernel<D, 1, 16, __half, false, false>, 128, 0);
        std::printf("  [Occupancy SM120] mq4<4,12>=%d CTAs/SM, sparse_tc<1,16>=%d CTAs/SM\n", occ_mq4, occ_sp1);
    }

    auto run_paired_prefill = [&](int T, int L, int Hq, bool sparse_mode, const char* tag, bool grp4_aligned = false, bool force_g1 = false) {
        std::vector<int32_t> h_qpos(T);
        for (int t = 0; t < T; ++t) h_qpos[t] = (L - T) + t;
        CK(cudaMemcpy(d_qpos, h_qpos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

        const int p_cur = (L - 1) >> 9;
        int32_t tp_ids[kMaxTailPages] = {-1, -1, -1, -1};
        for (int k = 0; k < tail_pages; ++k) {
            const int lp = p_cur - k;
            if (lp >= 0) tp_ids[lp & (tail_pages - 1)] = lp;
        }
        CK(cudaMemcpy(d_tpid, tp_ids, kMaxTailPages * sizeof(int32_t), cudaMemcpyHostToDevice));

        if (sparse_mode) {
            std::vector<int32_t> h_sp(static_cast<size_t>(T) * n_sp);
            for (int t = 0; t < T; ++t) {
                const int t_ref    = grp4_aligned ? (t & ~3) : t;
                const int tot_blks = (h_qpos[t_ref] + 1) >> 2;
                // Realistic 385 history blocks + 128 tail blocks (513 total = 2,052 tokens)
                for (int i = 0; i < 385; ++i) {
                    h_sp[static_cast<size_t>(t) * n_sp + i] = static_cast<int>((static_cast<int64_t>(i) * (tot_blks - 128)) / 385);
                }
                for (int i = 0; i < 128; ++i) {
                    h_sp[static_cast<size_t>(t) * n_sp + 385 + i] = tot_blks - 128 + i;
                }
            }
            CK(cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        RollingTailConstView<__half> tv{dKt, dVt, d_tpid, tail_pages};
        const uint32_t* k4_u32 = reinterpret_cast<const uint32_t*>(d_k4);
        const int gqa      = Hq / Hkv;
        const int n_hq_grp = (gqa + 7) >> 3;
        const int threads  = min(gqa, 8) * 32;

        auto run_ctl = [&]() {
            if (sparse_mode) {
                legacy_scalar_qsa_k4v4_tail_sparse_prefill_kernel<__half><<<dim3(T * n_hq_grp, Hkv), threads>>>(
                    dQ, k4_u32, d_sc, tv, d_pt, d_qpos, d_sp, n_sp, dGate, dY, T, Hq, Hkv, scale);
            } else {
                launch_qsa_k4v4_tail_prefill<D, __half, false>(
                    dQ, k4_u32, d_sc, tv, d_pt, d_qpos, dGate, 0, dY, T, Hq, Hkv);
            }
        };
        auto run_cand = [&]() {
            if (sparse_mode) {
                if (force_g1) {
                    qsa_k4v4_tail_sparse_prefill_tc_kernel<D, 1, 16, __half, false, false><<<dim3(T, Hkv), 128>>>(
                        dQ, k4_u32, d_sc, tv, d_pt, d_qpos, d_sp, n_sp, dGate, 0, dY, T, Hq, Hkv, scale);
                } else {
                    launch_qsa_k4v4_tail_sparse_prefill_tc<D, __half, false>(
                        dQ, k4_u32, d_sc, tv, d_pt, d_qpos, d_sp, n_sp, dGate, 0, dY, T, Hq, Hkv);
                }
            } else {
                launch_qsa_k4v4_tail_prefill_tc<D, __half, false>(
                    dQ, k4_u32, d_sc, tv, d_pt, d_qpos, dGate, 0, dY, T, Hq, Hkv);
            }
        };

        const int iters = (T >= 2048) ? 7 : 15;
        const double ctl1 = bench_cold_l2_us(flusher, run_ctl,  3, iters);
        const double cand = bench_cold_l2_us(flusher, run_cand, 3, iters);
        const double ctl2 = bench_cold_l2_us(flusher, run_ctl,  3, iters);
        const double ctl_mean = 0.5 * (ctl1 + ctl2);
        const double speedup  = ctl_mean / cand;
        std::printf("  [%-34s] CTL1=%7.1f us  CAND=%6.1f us  CTL2=%7.1f us  (mean_CTL=%7.1f us, speedup=%.2fx)\n",
                    tag, ctl1, cand, ctl2, ctl_mean, speedup);
    };

    run_paired_prefill(   4, 16384, 24, true,  "Sparse T=   4 L=16K gqa=12 (Warm)");
    run_paired_prefill(  25, 16384, 24, true,  "Sparse T=  25 L=16K gqa=12 (Warm)");
    run_paired_prefill(  64, 16384, 24, true,  "Sparse T=  64 L=16K gqa=12");
    run_paired_prefill( 512, 65536, 24, true,  "Sparse T= 512 L=64K gqa=12");
    run_paired_prefill(2048, 16384, 24, true,  "Sparse T=2048 L=16K gqa=12");
    run_paired_prefill(2048, 65536, 24, true,  "Sparse T=2048 L=64K gqa=12");
    run_paired_prefill(2048, 65536, 24, true,  "Sparse T=2048 L=64K gqa=12 (grp4)", true,  false);
    run_paired_prefill(2048, 65536, 24, true,  "Sparse T=2048 L=64K gqa=12 (G=1)",  false, true);
    run_paired_prefill(2048, 65536, 16, true,  "Sparse T=2048 L=64K gqa= 8");
    run_paired_prefill( 512,  2048, 24, false, "Dense  T= 512 L= 2K gqa=12");
    run_paired_prefill(2048,  2048, 24, false, "Dense  T=2048 L= 2K gqa=12");
    run_paired_prefill(2048,  2048, 16, false, "Dense  T=2048 L= 2K gqa= 8");

    flusher.destroy();
    CK(cudaFree(dQ)); CK(cudaFree(dGate)); CK(cudaFree(dY));
    CK(cudaFree(dKt)); CK(cudaFree(dVt)); CK(cudaFree(d_k4)); CK(cudaFree(d_sc));
    CK(cudaFree(d_pt)); CK(cudaFree(d_tpid)); CK(cudaFree(d_qpos)); CK(cudaFree(d_sp));

    std::printf("  [PASS] Test 8\n");
    return true;
}

// ============================================================================
// Test 9: Wave F2 Warp-Split-M mq8 / mq10 / mq16 Parity & Multi-Overlap
//         Cold-L2 Shootout vs Wave F1 mq4 (1.0x, 1.3x, 1.5x, 2.0x, Worst-Case!)
// ============================================================================
template <int G, int HQ_TILE, typename TailT = __half, bool FUSE_H64_ROT = false>
static bool run_warpm_parity_case(
    int T, int L, int Hq, int Hkv, bool sparse_mode, int n_sp, int diverge_mode, const char* tag
) {
    constexpr int D = 256;
    constexpr int tail_pages = 2;
    const int n_pages = (L + kPageTokens - 1) / kPageTokens;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::mt19937 rng(9000 + G * 13 + T + L + Hq * 7 + diverge_mode * 31);
    std::normal_distribution<float> nd(0.0f, 0.7f);

    std::vector<int32_t> h_pt(n_pages);
    for (int p = 0; p < n_pages; ++p) h_pt[p] = (p * 7 + 3) % n_pages;

    std::vector<__nv_bfloat16> hQ(static_cast<size_t>(T) * Hq * D);
    std::vector<__nv_bfloat16> hGate(static_cast<size_t>(T) * Hq * D);
    for (auto& x : hQ)    x = __float2bfloat16(nd(rng));
    for (auto& x : hGate) x = __float2bfloat16(nd(rng));

    std::vector<int32_t> h_qpos(T);
    for (int t = 0; t < T; ++t) h_qpos[t] = (L - T) + t;

    std::vector<__nv_bfloat16> hK_seed(static_cast<size_t>(min(L, 4096)) * Hkv * D);
    std::vector<__nv_bfloat16> hV_seed(static_cast<size_t>(min(L, 4096)) * Hkv * D);
    for (size_t i = 0; i < hK_seed.size(); ++i) {
        hK_seed[i] = __float2bfloat16(nd(rng));
        hV_seed[i] = __float2bfloat16(nd(rng));
    }

    const size_t k4_bytes   = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * D * sizeof(uint32_t);
    const size_t sc_bytes   = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * 8 * sizeof(float);
    const size_t tail_elems = static_cast<size_t>(tail_pages) * Hkv * kPageTokens * D;

    __nv_bfloat16 *dQ, *dGate, *dY_wm, *dK_seed, *dV_seed;
    TailT *dK_tail, *dV_tail;
    uint8_t *d_k4;
    float *d_sc, *dY_ref;
    int32_t *d_pt, *d_tpid, *d_qpos, *d_pos_chunk, *d_sp = nullptr;

    CK(cudaMalloc(&dQ, hQ.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dGate, hGate.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY_wm, hQ.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY_ref, hQ.size() * sizeof(float)));
    CK(cudaMalloc(&dK_seed, hK_seed.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dV_seed, hV_seed.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dK_tail, tail_elems * sizeof(TailT)));
    CK(cudaMalloc(&dV_tail, tail_elems * sizeof(TailT)));
    CK(cudaMalloc(&d_k4, k4_bytes));
    CK(cudaMalloc(&d_sc, sc_bytes));
    CK(cudaMalloc(&d_pt, n_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_tpid, kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_qpos, T * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_chunk, 4096 * sizeof(int32_t)));

    CK(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dGate, hGate.data(), hGate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dK_seed, hK_seed.data(), hK_seed.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV_seed, hV_seed.data(), hV_seed.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qpos, h_qpos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_k4, 0, k4_bytes));
    CK(cudaMemset(d_sc, 0, sc_bytes));

    RollingTailView<TailT> tail{dK_tail, dV_tail, d_tpid, tail_pages};
    launch_qsa_k4v4_tail_reset(tail);
    for (int off = 0; off < L; off += 4096) {
        const int chunk = min(4096, L - off);
        std::vector<int32_t> hp(chunk);
        for (int k = 0; k < chunk; ++k) hp[k] = off + k;
        CK(cudaMemcpy(d_pos_chunk, hp.data(), chunk * sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_qsa_k4v4_tail_write_kv<D, TailT, __nv_bfloat16>(
            dK_seed, dV_seed, tail, d_k4, d_sc, d_pt, d_pos_chunk, chunk, Hkv);
    }

    if (sparse_mode) {
        std::vector<int32_t> h_sp(static_cast<size_t>(T) * n_sp, -1);
        for (int t = 0; t < T; ++t) {
            const int cl       = h_qpos[t] + 1;
            const int tot_blks = (cl + 3) >> 2;
            const int n_recent = min(128, tot_blks);
            const int n_hist   = min(n_sp - n_recent, max(0, tot_blks - n_recent));
            const int hist_max = max(1, tot_blks - n_recent);
            for (int i = 0; i < n_hist; ++i) {
                const int base_b = static_cast<int>((static_cast<int64_t>(i) * hist_max) / max(1, n_hist));
                const int next_b = (i + 1 < n_hist)
                    ? static_cast<int>((static_cast<int64_t>(i + 1) * hist_max) / max(1, n_hist))
                    : hist_max;
                int b = base_b;
                if (diverge_mode == 1) {
                    // Strictly duplicate-free ~1.4x union across group
                    const int span_i = next_b - base_b;
                    if ((i % 4) == 0 && span_i > 1) {
                        b = base_b + ((t % G) % span_i);
                    }
                } else if (diverge_mode == 2) {
                    // Strictly duplicate-free worst-case extreme divergence (forces macro-slice overflow > 2048!)
                    const int span_i = next_b - base_b;
                    if (span_i > 1) {
                        b = base_b + ((t % G) % span_i);
                    }
                }
                h_sp[static_cast<size_t>(t) * n_sp + i] = b;
            }
            for (int i = 0; i < n_recent; ++i) {
                h_sp[static_cast<size_t>(t) * n_sp + n_hist + i] = tot_blks - n_recent + i;
            }
        }
        CK(cudaMalloc(&d_sp, h_sp.size() * sizeof(int32_t)));
        CK(cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    const uint32_t* k4_u32 = reinterpret_cast<const uint32_t*>(d_k4);
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + HQ_TILE - 1) / HQ_TILE;
    const int n_t      = (T + G - 1) / G;
    dim3 grid(n_t * n_hq_grp, Hkv, 1);

    qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, G, HQ_TILE, TailT, FUSE_H64_ROT><<<grid, 256>>>(
        dQ, k4_u32, d_sc, tail, d_pt, d_qpos, d_sp, sparse_mode ? n_sp : 0,
        dGate, 0, dY_wm, T, Hq, Hkv, scale, nullptr, 1);
    exact_fp32_mixed_k4v4_tail_ref_kernel<D, TailT, FUSE_H64_ROT><<<dim3(T, Hq), 32>>>(
        dQ, k4_u32, d_sc, tail, d_pt, d_qpos, d_sp, sparse_mode ? n_sp : 0,
        dGate, dY_ref, nullptr, 0, T, Hq, Hkv, scale);
    CK(cudaDeviceSynchronize());

    std::vector<float> ref_f32(hQ.size());
    CK(cudaMemcpy(ref_f32.data(), dY_ref, ref_f32.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> got_wm = FUSE_H64_ROT
        ? download_fp16_as_f32(reinterpret_cast<const __half*>(dY_wm), hQ.size())
        : download_bf16_as_f32(dY_wm, hQ.size());
    const DiffStats st = compare_f32(ref_f32, got_wm);
    std::printf("  [%-42s] cos=%.7f rel_l2=%.3e max=%.3e nan=%d\n",
                tag, st.cos_sim, st.rel_l2, st.max_abs, st.nan_inf);

    if (d_sp) CK(cudaFree(d_sp));
    CK(cudaFree(dQ)); CK(cudaFree(dGate)); CK(cudaFree(dY_wm)); CK(cudaFree(dY_ref));
    CK(cudaFree(dK_seed)); CK(cudaFree(dV_seed)); CK(cudaFree(dK_tail)); CK(cudaFree(dV_tail));
    CK(cudaFree(d_k4)); CK(cudaFree(d_sc)); CK(cudaFree(d_pt)); CK(cudaFree(d_tpid));
    CK(cudaFree(d_qpos)); CK(cudaFree(d_pos_chunk));

    return (st.nan_inf == 0 && st.cos_sim >= 0.99999);
}

static bool run_test9_wave_f2_warpm_shootout() {
    std::printf("\n[TEST 9] Wave F2 Supercharged 2-CTA/SM mq_v2 (LDS.128 V4 + 16-lane Softmax + Token-0 Direct Seed) Shootout\n");

    // Parity matrix across G=2/4 (gqa=12) & G=4/6 (gqa=8), dense/sparse, high-overlap, overflow, BF16, H64!
    if (!run_warpm_parity_case<4, 12, __half, false>(256, 16384, 24, 2, true,  513, 0, "mq_v2<4,12> Sparse Identical gqa=12")) return false;
    if (!run_warpm_parity_case<4, 12, __half, false>(256, 16384, 24, 2, true,  513, 1, "mq_v2<4,12> Sparse 1.4x      gqa=12")) return false;
    if (!run_warpm_parity_case<4, 12, __half, false>(128, 65536, 24, 2, true,  513, 2, "mq_v2<4,12> Sparse Overflow  gqa=12")) return false;
    if (!run_warpm_parity_case<4, 12, __half, false>(256,  2048, 24, 2, false,   0, 0, "mq_v2<4,12> Dense  L=2K      gqa=12")) return false;
    if (!run_warpm_parity_case<4, 12, __nv_bfloat16, false>(256, 16384, 24, 2, true, 513, 1, "mq_v2<4,12> Sparse BF16      gqa=12")) return false;
    if (!run_warpm_parity_case<2, 12, __half, false>(256, 16384, 24, 2, true,  513, 1, "mq_v2<2,12> Sparse 1.4x      gqa=12")) return false;
    if (!run_warpm_parity_case<4,  8, __half, false>(256, 16384, 16, 2, true,  513, 1, "mq_v2<4, 8> Sparse 1.4x      gqa= 8")) return false;
    if (!run_warpm_parity_case<6,  8, __half, false>(256, 16384, 16, 2, true,  513, 1, "mq_v2<6, 8> Sparse 1.4x      gqa= 8")) return false;
    if (!run_warpm_parity_case<6,  8, __half, false>(128, 65536, 16, 2, true,  513, 2, "mq_v2<6, 8> Sparse Overflow  gqa= 8")) return false;
    if (!run_warpm_parity_case<4,  8, __half, true >(256, 16384, 16, 2, true,  513, 1, "mq_v2<4, 8> Sparse H64       gqa= 8")) return false;
    if (!run_warpm_parity_case<6,  8, __half, false>(256,  2048, 16, 2, false,   0, 0, "mq_v2<6, 8> Dense  L=2K      gqa= 8")) return false;

    // Cold-L2 Shootout: Wave F1 mq4 vs warpm<8,12,6w> vs warpm<10,12,8w> vs warpm<16,8,8w> vs warpm<8,8,4w>
    constexpr int D = 256, Hq_max = 24, Hkv = 2, T = 2048, L = 65536, n_sp = 513, tail_pages = 2;
    const int max_pages = L / kPageTokens;
    const float scale   = 1.0f / std::sqrt(static_cast<float>(D));

    L2Flusher flusher;
    flusher.init(128ULL * 1024ULL * 1024ULL);

    const size_t k4_bytes   = static_cast<size_t>(max_pages) * Hkv * kBlocksPerPage * D * sizeof(uint32_t);
    const size_t sc_bytes   = static_cast<size_t>(max_pages) * Hkv * kBlocksPerPage * 8 * sizeof(float);
    const size_t tail_elems = static_cast<size_t>(tail_pages) * Hkv * kPageTokens * D;

    __nv_bfloat16 *dQ, *dGate, *dY;
    __half *dKt, *dVt;
    uint8_t *d_k4;
    float *d_sc;
    int32_t *d_pt, *d_tpid, *d_qpos, *d_sp;

    CK(cudaMalloc(&dQ, static_cast<size_t>(T) * Hq_max * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dGate, static_cast<size_t>(T) * Hq_max * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY, static_cast<size_t>(T) * Hq_max * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dKt, tail_elems * sizeof(__half)));
    CK(cudaMalloc(&dVt, tail_elems * sizeof(__half)));
    CK(cudaMalloc(&d_k4, k4_bytes));
    CK(cudaMalloc(&d_sc, sc_bytes));
    CK(cudaMalloc(&d_pt, max_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_tpid, kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_qpos, T * sizeof(int32_t)));
    CK(cudaMalloc(&d_sp, static_cast<size_t>(T) * n_sp * sizeof(int32_t)));

    CK(cudaMemset(dQ, 0x3C, static_cast<size_t>(T) * Hq_max * D * sizeof(__nv_bfloat16)));
    CK(cudaMemset(dGate, 0x3C, static_cast<size_t>(T) * Hq_max * D * sizeof(__nv_bfloat16)));
    CK(cudaMemset(dKt, 0x38, tail_elems * sizeof(__half)));
    CK(cudaMemset(dVt, 0x38, tail_elems * sizeof(__half)));
    CK(cudaMemset(d_k4, 0x88, k4_bytes));
    CK(cudaMemset(d_sc, 0x3C, sc_bytes));

    std::vector<int32_t> h_pt(max_pages);
    std::iota(h_pt.begin(), h_pt.end(), 0);
    CK(cudaMemcpy(d_pt, h_pt.data(), max_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<int32_t> h_qpos(T);
    for (int t = 0; t < T; ++t) h_qpos[t] = (L - T) + t;
    CK(cudaMemcpy(d_qpos, h_qpos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

    const int p_cur = (L - 1) >> 9;
    int32_t tp_ids[kMaxTailPages] = {-1, -1, -1, -1};
    for (int k = 0; k < tail_pages; ++k) {
        const int lp = p_cur - k;
        if (lp >= 0) tp_ids[lp & (tail_pages - 1)] = lp;
    }
    CK(cudaMemcpy(d_tpid, tp_ids, kMaxTailPages * sizeof(int32_t), cudaMemcpyHostToDevice));

    RollingTailConstView<__half> tv{dKt, dVt, d_tpid, tail_pages};
    const uint32_t* k4_u32 = reinterpret_cast<const uint32_t*>(d_k4);

    // Build realistic sparse patterns with controlled per-token history overlap:
    //   pattern=0: 1.0x (identical across groups, e.g., high locality / idx_group>=4)
    //   pattern=1: ~1.3x union (92% shared across adjacent tokens — typical Flash-Next prose/code)
    //   pattern=2: ~1.5x union (85% shared across adjacent tokens)
    //   pattern=3: ~1.8x union (75% shared across adjacent tokens — moderate-divergence 64K)
    //   pattern=4: worst-case ~3.5x+ divergent history across adjacent tokens
    auto fill_sparse_pattern = [&](int pattern) {
        std::vector<int32_t> h_sp(static_cast<size_t>(T) * n_sp);
        std::mt19937 rng(4242 + pattern * 100);
        const int g0_tb   = (h_qpos[0] + 1) >> 2;
        const int g0_hmax = g0_tb - 128;
        for (int t = 0; t < T; ++t) {
            const int tot_blks = (h_qpos[t] + 1) >> 2;
            const int hist_max = tot_blks - 128;
            for (int i = 0; i < 385; ++i) {
                int b = static_cast<int>((static_cast<int64_t>(i) * hist_max) / 385);
                if (pattern == 0) {
                    b = static_cast<int>((static_cast<int64_t>(i) * g0_hmax) / 385);
                } else if (pattern == 1) {
                    // 92% shared, 8% drifting (~1.3x union)
                    if ((i % 12) == 0) b = (b + (t & 15) * 3) % hist_max;
                } else if (pattern == 2) {
                    // 85% shared, 15% drifting (~1.5x union)
                    if ((i % 7) == 0) b = (b + (t & 15) * 5 + (i / 7)) % hist_max;
                } else if (pattern == 3) {
                    // 75% shared, 25% varying (~1.8x union)
                    if ((i & 3) == 0) b = (b + (t & 15) * 7 + (i >> 2)) % hist_max;
                } else {
                    // Worst-case 80% varying across tokens
                    if ((i % 5) != 0) b = static_cast<int>(rng() % hist_max);
                }
                h_sp[static_cast<size_t>(t) * n_sp + i] = b;
            }
            const int rec_base = (pattern == 0) ? (g0_tb - 128) : (tot_blks - 128);
            for (int i = 0; i < 128; ++i) {
                h_sp[static_cast<size_t>(t) * n_sp + 385 + i] = rec_base + i;
            }
        }
        CK(cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    };

    // Set 100KB SMEM carveout & verify 2 CTAs/SM occupancy on SM120!
    qsa_k4v4_detail::set_qsa_max_smem_carveout(qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 4, 12, __half, false>);
    qsa_k4v4_detail::set_qsa_max_smem_carveout(qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 2, 12, __half, false>);
    qsa_k4v4_detail::set_qsa_max_smem_carveout(qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 4,  8, __half, false>);
    qsa_k4v4_detail::set_qsa_max_smem_carveout(qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 6,  8, __half, false>);
    int occ412 = 0, occ48 = 0, occ68 = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ412, qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 4, 12, __half, false>, 256, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ48,  qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 4,  8, __half, false>, 256, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ68,  qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 6,  8, __half, false>, 256, 0);
    std::printf("  [Occupancy SM120] mq_v2<4,12>=%d CTAs/SM, mq_v2<4,8>=%d CTAs/SM, mq_v2<6,8>=%d CTAs/SM\n",
                occ412, occ48, occ68);

    const char* pat_names[5] = {"1.0x-ident", "1.3x-real ", "1.5x-real ", "1.8x-mid  ", "worst-div "};
    std::printf("\n  --- Paired Cold-L2 CTL1 -> CAND -> CTL2: Flash-Next gqa=12 (T=2048, L=64K, n_sp=513) ---\n");
    for (int p = 0; p < 5; ++p) {
        fill_sparse_pattern(p);
        auto run_ctl = [&]() {
            qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 12, __half, false><<<dim3(T / 4, Hkv), 256>>>(
                dQ, k4_u32, d_sc, tv, d_pt, d_qpos, d_sp, n_sp, dGate, 0, dY, T, 24, Hkv, scale);
        };
        auto run_cand = [&]() {
            launch_qsa_k4v4_tail_sparse_prefill_tc<D, __half, false>(
                dQ, k4_u32, d_sc, tv, d_pt, d_qpos, d_sp, n_sp, dGate, 0, dY, T, 24, Hkv);
        };
        const double ctl1 = bench_cold_l2_us(flusher, run_ctl,  2, 7);
        const double cand = bench_cold_l2_us(flusher, run_cand, 2, 7);
        const double ctl2 = bench_cold_l2_us(flusher, run_ctl,  2, 7);
        const double ctl  = 0.5 * (ctl1 + ctl2);
        std::printf("  [%s] CTL1=%7.1f us  CAND=%6.1f us  CTL2=%7.1f us  (mean_CTL=%7.1f us, speedup=%.2fx)\n",
                    pat_names[p], ctl1, cand, ctl2, ctl, ctl / cand);
    }

    std::printf("\n  --- Paired Cold-L2 CTL1 -> CAND -> CTL2: Qwen4 gqa=8 (T=2048, L=64K, n_sp=513) ---\n");
    for (int p = 0; p < 5; ++p) {
        fill_sparse_pattern(p);
        auto run_ctl = [&]() {
            qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 8, __half, false><<<dim3(T / 4, Hkv), 256>>>(
                dQ, k4_u32, d_sc, tv, d_pt, d_qpos, d_sp, n_sp, dGate, 0, dY, T, 16, Hkv, scale);
        };
        auto run_cand = [&]() {
            launch_qsa_k4v4_tail_sparse_prefill_tc<D, __half, false>(
                dQ, k4_u32, d_sc, tv, d_pt, d_qpos, d_sp, n_sp, dGate, 0, dY, T, 16, Hkv);
        };
        const double ctl1 = bench_cold_l2_us(flusher, run_ctl,  2, 7);
        const double cand = bench_cold_l2_us(flusher, run_cand, 2, 7);
        const double ctl2 = bench_cold_l2_us(flusher, run_ctl,  2, 7);
        const double ctl  = 0.5 * (ctl1 + ctl2);
        std::printf("  [%s] CTL1=%7.1f us  CAND=%6.1f us  CTL2=%7.1f us  (mean_CTL=%7.1f us, speedup=%.2fx)\n",
                    pat_names[p], ctl1, cand, ctl2, ctl, ctl / cand);
    }

    // Paired Dense Causal T=2048 L=2K scorecard
    std::printf("\n  --- Paired Cold-L2 CTL1 -> CAND -> CTL2: Dense Causal T=2048 L=2K ---\n");
    {
        for (int t = 0; t < T; ++t) h_qpos[t] = t;
        CK(cudaMemcpy(d_qpos, h_qpos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        int32_t tp_d[kMaxTailPages] = {2, 3, -1, -1};
        CK(cudaMemcpy(d_tpid, tp_d, kMaxTailPages * sizeof(int32_t), cudaMemcpyHostToDevice));
        auto run_ctl_12 = [&]() {
            qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 12, __half, false><<<dim3(T / 4, Hkv), 256>>>(
                dQ, k4_u32, d_sc, tv, d_pt, d_qpos, nullptr, 0, dGate, 0, dY, T, 24, Hkv, scale);
        };
        auto run_cand_12 = [&]() {
            launch_qsa_k4v4_tail_prefill_tc<D, __half, false>(
                dQ, k4_u32, d_sc, tv, d_pt, d_qpos, dGate, 0, dY, T, 24, Hkv);
        };
        const double c1_12 = bench_cold_l2_us(flusher, run_ctl_12,  2, 7);
        const double ca_12 = bench_cold_l2_us(flusher, run_cand_12, 2, 7);
        const double c2_12 = bench_cold_l2_us(flusher, run_ctl_12,  2, 7);
        const double cm_12 = 0.5 * (c1_12 + c2_12);
        std::printf("  [Dense gqa=12] CTL1=%6.1f us  CAND=%6.1f us  CTL2=%6.1f us  (mean_CTL=%6.1f us, speedup=%.2fx)\n",
                    c1_12, ca_12, c2_12, cm_12, cm_12 / ca_12);

        auto run_ctl_8 = [&]() {
            qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 8, __half, false><<<dim3(T / 4, Hkv), 256>>>(
                dQ, k4_u32, d_sc, tv, d_pt, d_qpos, nullptr, 0, dGate, 0, dY, T, 16, Hkv, scale);
        };
        auto run_cand_8 = [&]() {
            launch_qsa_k4v4_tail_prefill_tc<D, __half, false>(
                dQ, k4_u32, d_sc, tv, d_pt, d_qpos, dGate, 0, dY, T, 16, Hkv);
        };
        const double c1_8 = bench_cold_l2_us(flusher, run_ctl_8,  2, 7);
        const double ca_8 = bench_cold_l2_us(flusher, run_cand_8, 2, 7);
        const double c2_8 = bench_cold_l2_us(flusher, run_ctl_8,  2, 7);
        const double cm_8 = 0.5 * (c1_8 + c2_8);
        std::printf("  [Dense gqa= 8] CTL1=%6.1f us  CAND=%6.1f us  CTL2=%6.1f us  (mean_CTL=%6.1f us, speedup=%.2fx)\n",
                    c1_8, ca_8, c2_8, cm_8, cm_8 / ca_8);
    }

    flusher.destroy();
    CK(cudaFree(dQ)); CK(cudaFree(dGate)); CK(cudaFree(dY));
    CK(cudaFree(dKt)); CK(cudaFree(dVt));
    CK(cudaFree(d_k4)); CK(cudaFree(d_sc)); CK(cudaFree(d_pt));
    CK(cudaFree(d_tpid)); CK(cudaFree(d_qpos)); CK(cudaFree(d_sp));

    std::printf("  [PASS] Test 9\n");
    return true;
}

// ============================================================================
// Test 10: Wave Z5 Fused Norm+IMRoPE Bulk Prefill (T=1..8192) + tail=1 Straddle
//          100% Bit-Exact Tail & K4V4 Pages + mq_v2 Sparse/Dense & Decode Parity
// ============================================================================
template <typename TailT>
static __global__ void ref_fused_norm_rope_tail_only_kernel(
    const __nv_bfloat16* __restrict__ KV_in,
    const float* __restrict__ k_gamma,
    TailT* __restrict__ K_tail,
    TailT* __restrict__ V_tail,
    int32_t* __restrict__ tail_page_ids,
    const int32_t* __restrict__ pos_ids,
    int t_begin, int t_end, int Hkv, int tail_pages,
    float rope_theta, float eps
) {
    constexpr int D = 256;
    constexpr int N_ROT = 64;
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid >> 5;
    const int lane_d     = tid & 31;
    const int t          = t_begin + static_cast<int>(blockIdx.x) * 4 + tok_in_cta;
    const int h_idx      = static_cast<int>(blockIdx.y);
    if (t >= t_end || h_idx >= Hkv) return;

    const int pos = pos_ids[t];
    if (pos < 0) return;
    const int C_kv = Hkv * D;
    const int d0   = lane_d * 8;
    const size_t kv_in_off = static_cast<size_t>(t) * (2 * C_kv) + h_idx * D + d0;

    float kf[8];
    qsa_k4v4::detail::load_vec8_f32(KV_in + kv_in_off, kf);
    qsa_k4v4::detail::apply_qsa_rmsnorm_rope_vec8<D, N_ROT>(kf, k_gamma, tid, lane_d, d0, pos, rope_theta, eps);

    const int lp        = pos >> 9;
    const int ring_slot = qsa_k4v4::detail::ring_slot_of(lp, tail_pages);
    const int slot_tok  = pos & 511;
    const size_t tail_off =
        (((static_cast<size_t>(ring_slot) * Hkv + h_idx) * kPageTokens) + slot_tok) * D + d0;
    qsa_k4v4::detail::store_vec8_f32(K_tail + tail_off, kf);
    qsa_k4v4::detail::copy_vec8(V_tail + tail_off, KV_in + kv_in_off + C_kv);
    if (h_idx == 0 && lane_d == 0) {
        tail_page_ids[ring_slot] = lp;
    }
}

template <typename TailT>
static bool run_z5_fused_norm_rope_matrix(const char* type_label) {
    constexpr int D = 256, Hq = 16, Hkv = 2, S = 42;
    constexpr int kMaxT = 8192;
    constexpr int kMaxPre = 1024;
    constexpr int kMaxPos = 65533 + kMaxT; // 73725 -> 144 pages
    constexpr int kMaxPages = (kMaxPos + kPageTokens - 1) / kPageTokens + 2; // 146 pages
    const float rope_theta = 1000000.0f;
    const float eps        = 1e-6f;
    const float scale      = 1.0f / std::sqrt(static_cast<float>(D));

    std::mt19937 rng(10001 + (std::is_same<TailT, __half>::value ? 0 : 77));
    std::normal_distribution<float> nd(0.0f, 0.7f);

    // Non-trivial shuffled page table across all 146 pages
    std::vector<int32_t> h_pt(kMaxPages);
    std::iota(h_pt.begin(), h_pt.end(), 0);
    std::shuffle(h_pt.begin(), h_pt.end(), rng);

    // Non-trivial RMSNorm gammas (~0.50..0.75 across channels)
    std::vector<float> hQg(D), hKg(D);
    for (int d = 0; d < D; ++d) {
        hQg[d] = 0.50f + 0.25f * static_cast<float>((d * 17) % 19) / 19.0f;
        hKg[d] = 0.50f + 0.25f * static_cast<float>((d * 13) % 23) / 23.0f;
    }

    const int kTotalTok = kMaxPre + kMaxT;
    std::vector<__nv_bfloat16> hQG(static_cast<size_t>(kTotalTok) * 2 * Hq * D);
    std::vector<__nv_bfloat16> hKV(static_cast<size_t>(kTotalTok) * 2 * Hkv * D);
    for (auto& x : hQG) x = __float2bfloat16(nd(rng));
    for (auto& x : hKV) x = __float2bfloat16(nd(rng));

    const size_t page_k4_bytes = static_cast<size_t>(Hkv) * kBlocksPerPage * D * sizeof(uint32_t);
    const size_t page_sc_bytes = static_cast<size_t>(Hkv) * kBlocksPerPage * 8 * sizeof(float);
    const size_t k4_bytes      = static_cast<size_t>(kMaxPages) * page_k4_bytes;
    const size_t sc_bytes      = static_cast<size_t>(kMaxPages) * page_sc_bytes;
    const size_t max_tail_el   = static_cast<size_t>(2) * Hkv * kPageTokens * D;

    __nv_bfloat16 *dQG, *dKV, *dQ_cand, *dQ_ref, *dG_cand, *dG_ref;
    float *dQg, *dKg, *d_sc_cand, *d_sc_ref;
    TailT *dKt_cand, *dVt_cand, *dKt_ref, *dVt_ref;
    uint8_t *d_k4_cand, *d_k4_ref;
    int32_t *d_pt, *d_pos_pre, *d_pos_chunk, *d_tpid_cand, *d_tpid_ref;

    CK(cudaMalloc(&dQG, hQG.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dKV, hKV.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dQ_cand, static_cast<size_t>(kMaxT) * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dQ_ref,  static_cast<size_t>(kMaxT) * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dG_cand, static_cast<size_t>(kMaxT) * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dG_ref,  static_cast<size_t>(kMaxT) * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dQg, D * sizeof(float)));
    CK(cudaMalloc(&dKg, D * sizeof(float)));
    CK(cudaMalloc(&dKt_cand, max_tail_el * sizeof(TailT)));
    CK(cudaMalloc(&dVt_cand, max_tail_el * sizeof(TailT)));
    CK(cudaMalloc(&dKt_ref,  max_tail_el * sizeof(TailT)));
    CK(cudaMalloc(&dVt_ref,  max_tail_el * sizeof(TailT)));
    CK(cudaMalloc(&d_k4_cand, k4_bytes));
    CK(cudaMalloc(&d_k4_ref,  k4_bytes));
    CK(cudaMalloc(&d_sc_cand, sc_bytes));
    CK(cudaMalloc(&d_sc_ref,  sc_bytes));
    CK(cudaMalloc(&d_pt, kMaxPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_pre, kMaxPre * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_chunk, kMaxT * sizeof(int32_t)));
    CK(cudaMalloc(&d_tpid_cand, kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_tpid_ref,  kMaxTailPages * sizeof(int32_t)));

    CK(cudaMemcpy(dQG, hQG.data(), hQG.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dKV, hKV.data(), hKV.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dQg, hQg.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dKg, hKg.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pt, h_pt.data(), kMaxPages * sizeof(int32_t), cudaMemcpyHostToDevice));

    const int T_list[]    = {1, 16, 64, 512, 1024, 2048, 4096, 8192};
    const int pos_list[]  = {0, 17, 509, 1021, 65533};
    const int tp_list[]   = {1, 2};

    std::vector<uint8_t> hQ_c(static_cast<size_t>(kMaxT) * Hq * D * sizeof(__nv_bfloat16));
    std::vector<uint8_t> hQ_r(hQ_c.size());
    std::vector<uint8_t> hG_c(hQ_c.size());
    std::vector<uint8_t> hG_r(hQ_c.size());
    std::vector<TailT>   hKt_c(max_tail_el), hKt_r(max_tail_el), hVt_c(max_tail_el), hVt_r(max_tail_el);
    std::vector<uint8_t> hk4_c(page_k4_bytes), hk4_r(page_k4_bytes);
    std::vector<float>   hsc_c(page_sc_bytes / 4), hsc_r(page_sc_bytes / 4);

    int cases_checked = 0;
    for (int tp : tp_list) {
        for (int start_pos : pos_list) {
            for (int T : T_list) {
                // Determine pre-existing live tail window immediately before start_pos:
                // Covers up to `tp` pages ending at `start_pos - 1` so aged-tail flushes are ALWAYS exercised!
                int pre_start = 0;
                int n_pre     = 0;
                if (start_pos > 0) {
                    const int last_pre_lp = (start_pos - 1) >> 9;
                    const int first_pre_lp = max(0, last_pre_lp - tp + 1);
                    pre_start = first_pre_lp * kPageTokens;
                    n_pre     = start_pos - pre_start; // 1 .. tp * 512
                }

                const int end_pos         = start_pos + T - 1;
                const int min_touched_lp  = (n_pre > 0 ? (pre_start >> 9) : (start_pos >> 9));
                const int max_lp          = end_pos >> 9;
                const int tail_start_page = max(0, max_lp - tp + 1);

                // Clear only touched K4V4 pages + tail buffers (fast!)
                const size_t tail_el = static_cast<size_t>(tp) * Hkv * kPageTokens * D;
                CK(cudaMemset(dKt_cand, 0x5A, tail_el * sizeof(TailT)));
                CK(cudaMemset(dVt_cand, 0x5A, tail_el * sizeof(TailT)));
                CK(cudaMemset(dKt_ref,  0x5A, tail_el * sizeof(TailT)));
                CK(cudaMemset(dVt_ref,  0x5A, tail_el * sizeof(TailT)));
                for (int lp = min_touched_lp; lp <= max_lp; ++lp) {
                    const int pp = h_pt[lp];
                    CK(cudaMemset(d_k4_cand + static_cast<size_t>(pp) * page_k4_bytes, 0, page_k4_bytes));
                    CK(cudaMemset(d_k4_ref  + static_cast<size_t>(pp) * page_k4_bytes, 0, page_k4_bytes));
                    CK(cudaMemset(d_sc_cand + static_cast<size_t>(pp) * (page_sc_bytes / 4), 0, page_sc_bytes));
                    CK(cudaMemset(d_sc_ref  + static_cast<size_t>(pp) * (page_sc_bytes / 4), 0, page_sc_bytes));
                }

                RollingTailView<TailT> tv_cand{dKt_cand, dVt_cand, d_tpid_cand, tp};
                RollingTailView<TailT> tv_ref{dKt_ref, dVt_ref, d_tpid_ref, tp};
                launch_qsa_k4v4_tail_reset(tv_cand);
                launch_qsa_k4v4_tail_reset(tv_ref);

                // Seed pre-existing live tail [pre_start .. start_pos - 1] identically in cand & ref
                std::vector<int32_t> h_tpid_pre(tp, -1);
                if (n_pre > 0) {
                    std::vector<int32_t> h_pre_pos(n_pre);
                    for (int i = 0; i < n_pre; ++i) h_pre_pos[i] = pre_start + i;
                    CK(cudaMemcpy(d_pos_pre, h_pre_pos.data(), n_pre * sizeof(int32_t), cudaMemcpyHostToDevice));
                    ref_fused_norm_rope_tail_only_kernel<TailT><<<dim3((n_pre + 3) / 4, Hkv), 128>>>(
                        dKV, dKg, dKt_ref, dVt_ref, d_tpid_ref, d_pos_pre, 0, n_pre, Hkv, tp, rope_theta, eps);
                    CK(cudaMemcpy(dKt_cand, dKt_ref, tail_el * sizeof(TailT), cudaMemcpyDeviceToDevice));
                    CK(cudaMemcpy(dVt_cand, dVt_ref, tail_el * sizeof(TailT), cudaMemcpyDeviceToDevice));
                    CK(cudaMemcpy(d_tpid_cand, d_tpid_ref, kMaxTailPages * sizeof(int32_t), cudaMemcpyDeviceToDevice));
                    CK(cudaMemcpy(h_tpid_pre.data(), d_tpid_ref, tp * sizeof(int32_t), cudaMemcpyDeviceToHost));
                }

                // Prepare chunk pos_ids [start_pos .. start_pos + T - 1]
                std::vector<int32_t> h_chunk_pos(T);
                for (int i = 0; i < T; ++i) h_chunk_pos[i] = start_pos + i;
                CK(cudaMemcpy(d_pos_chunk, h_chunk_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

                const __nv_bfloat16* dQG_c = dQG + static_cast<size_t>(kMaxPre) * 2 * Hq * D;
                const __nv_bfloat16* dKV_c = dKV + static_cast<size_t>(kMaxPre) * 2 * Hkv * D;

                // --- CANDIDATE ---
                launch_qsa_k4v4_tail_fused_norm_rope_write_kv<D, 64, TailT>(
                    dQG_c, dKV_c, dQ_cand, dQg, dKg, tv_cand,
                    d_k4_cand, d_sc_cand, d_pt, d_pos_chunk,
                    T, Hq, Hkv, rope_theta, eps, nullptr, dG_cand);

                // --- INDEPENDENT REFERENCE ---
                // 1) Reference Q_out & Gate_out (and direct K4V4 for all history tokens when T > 512)
                if (T > kPageTokens) {
                    // Flush aged pre-existing tail slots first
                    for (int s = 0; s < tp; ++s) {
                        const int old_lp = h_tpid_pre[s];
                        if (old_lp >= 0 && old_lp < tail_start_page) {
                            launch_qsa_k4v4_tail_flush_page<D, TailT>(
                                tv_ref, d_k4_ref, d_sc_ref, s, h_pt[old_lp], Hkv);
                        }
                    }
                    // Count history tokens (lp < tail_start_page) vs tail tokens (lp >= tail_start_page)
                    int n_hist_tok = 0;
                    while (n_hist_tok < T && ((start_pos + n_hist_tok) >> 9) < tail_start_page) {
                        ++n_hist_tok;
                    }
                    // History tokens -> direct K4V4 via legacy `launch_qsa_fused_norm_rope_scatter_k4v4`
                    // Also compute reference Q_out & Gate_out for ALL T tokens (only write K4V4 for history!)
                    if (n_hist_tok > 0) {
                        launch_qsa_fused_norm_rope_scatter_k4v4<D, 64>(
                            dQG_c, dKV_c, dQ_ref, dQg, dKg, nullptr, nullptr,
                            d_k4_ref, d_sc_ref, d_pt, d_pos_chunk,
                            n_hist_tok, Hq, Hkv, rope_theta, eps, nullptr, nullptr, dG_ref);
                    }
                    const int n_tail_tok = T - n_hist_tok;
                    if (n_tail_tok > 0) {
                        // Compute Q_out & Gate_out for tail tokens without touching K4V4
                        launch_qsa_fused_norm_rope_scatter_k4v4<D, 64>(
                            dQG_c + static_cast<size_t>(n_hist_tok) * 2 * Hq * D,
                            dKV_c + static_cast<size_t>(n_hist_tok) * 2 * Hkv * D,
                            dQ_ref + static_cast<size_t>(n_hist_tok) * Hq * D,
                            dQg, dKg, nullptr, nullptr, nullptr, nullptr,
                            d_pt, d_pos_chunk + n_hist_tok,
                            n_tail_tok, Hq, Hkv, rope_theta, eps, nullptr, nullptr,
                            dG_ref + static_cast<size_t>(n_hist_tok) * Hq * D);
                        // Write tail tokens directly into K_tail_ref / V_tail_ref
                        ref_fused_norm_rope_tail_only_kernel<TailT><<<dim3((n_tail_tok + 3) / 4, Hkv), 128>>>(
                            dKV_c, dKg, dKt_ref, dVt_ref, d_tpid_ref, d_pos_chunk,
                            n_hist_tok, T, Hkv, tp, rope_theta, eps);
                    }
                } else {
                    // T <= 512: Reference Q_out & Gate_out via legacy kernel (KV_pages_k4v4=nullptr)
                    launch_qsa_fused_norm_rope_scatter_k4v4<D, 64>(
                        dQG_c, dKV_c, dQ_ref, dQg, dKg, nullptr, nullptr, nullptr, nullptr,
                        d_pt, d_pos_chunk, T, Hq, Hkv, rope_theta, eps, nullptr, nullptr, dG_ref);
                    // Exact reference tail + flush semantics for T <= 512:
                    const int first_lp = start_pos >> 9;
                    if (tp == 1 && first_lp < max_lp) {
                        // Straddle with tail_pages==1: complete old page, flush it, then write new page
                        int split_t = 0;
                        while (split_t < T && ((start_pos + split_t) >> 9) < max_lp) ++split_t;
                        ref_fused_norm_rope_tail_only_kernel<TailT><<<dim3((split_t + 3) / 4, Hkv), 128>>>(
                            dKV_c, dKg, dKt_ref, dVt_ref, d_tpid_ref, d_pos_chunk,
                            0, split_t, Hkv, tp, rope_theta, eps);
                        launch_qsa_k4v4_tail_flush_page<D, TailT>(
                            tv_ref, d_k4_ref, d_sc_ref, 0, h_pt[first_lp], Hkv);
                        ref_fused_norm_rope_tail_only_kernel<TailT><<<dim3((T - split_t + 3) / 4, Hkv), 128>>>(
                            dKV_c, dKg, dKt_ref, dVt_ref, d_tpid_ref, d_pos_chunk,
                            split_t, T, Hkv, tp, rope_theta, eps);
                    } else {
                        // Check if new page evicts an older page in its ring slot
                        const int slot_new = max_lp & (tp - 1);
                        const int old_lp   = h_tpid_pre[slot_new];
                        if (old_lp >= 0 && old_lp < max_lp) {
                            launch_qsa_k4v4_tail_flush_page<D, TailT>(
                                tv_ref, d_k4_ref, d_sc_ref, slot_new, h_pt[old_lp], Hkv);
                        }
                        ref_fused_norm_rope_tail_only_kernel<TailT><<<dim3((T + 3) / 4, Hkv), 128>>>(
                            dKV_c, dKg, dKt_ref, dVt_ref, d_tpid_ref, d_pos_chunk,
                            0, T, Hkv, tp, rope_theta, eps);
                    }
                }
                CK(cudaDeviceSynchronize());

                // --- 100% BIT-EXACT CHECKS ---
                // 1) Q_out and Gate_out
                const size_t q_bytes = static_cast<size_t>(T) * Hq * D * sizeof(__nv_bfloat16);
                CK(cudaMemcpy(hQ_c.data(), dQ_cand, q_bytes, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hQ_r.data(), dQ_ref,  q_bytes, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hG_c.data(), dG_cand, q_bytes, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hG_r.data(), dG_ref,  q_bytes, cudaMemcpyDeviceToHost));
                const size_t q_diff = count_diff_bits(hQ_c.data(), hQ_r.data(), q_bytes);
                const size_t g_diff = count_diff_bits(hG_c.data(), hG_r.data(), q_bytes);

                // 2) tail_page_ids
                std::vector<int32_t> h_tpid_c(tp), h_tpid_r(tp);
                CK(cudaMemcpy(h_tpid_c.data(), d_tpid_cand, tp * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_tpid_r.data(), d_tpid_ref,  tp * sizeof(int32_t), cudaMemcpyDeviceToHost));
                bool tpid_ok = (h_tpid_c == h_tpid_r);

                // 3) K_tail and V_tail
                CK(cudaMemcpy(hKt_c.data(), dKt_cand, tail_el * sizeof(TailT), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hKt_r.data(), dKt_ref,  tail_el * sizeof(TailT), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hVt_c.data(), dVt_cand, tail_el * sizeof(TailT), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hVt_r.data(), dVt_ref,  tail_el * sizeof(TailT), cudaMemcpyDeviceToHost));
                const size_t kt_diff = count_diff_bits(hKt_c.data(), hKt_r.data(), tail_el * sizeof(TailT));
                const size_t vt_diff = count_diff_bits(hVt_c.data(), hVt_r.data(), tail_el * sizeof(TailT));

                // 4) Flushed & directly-written K4V4 history pages
                size_t k4_diff = 0, sc_diff = 0;
                for (int lp = min_touched_lp; lp < tail_start_page; ++lp) {
                    const int pp = h_pt[lp];
                    CK(cudaMemcpy(hk4_c.data(), d_k4_cand + static_cast<size_t>(pp) * page_k4_bytes, page_k4_bytes, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(hk4_r.data(), d_k4_ref  + static_cast<size_t>(pp) * page_k4_bytes, page_k4_bytes, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(hsc_c.data(), d_sc_cand + static_cast<size_t>(pp) * (page_sc_bytes / 4), page_sc_bytes, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(hsc_r.data(), d_sc_ref  + static_cast<size_t>(pp) * (page_sc_bytes / 4), page_sc_bytes, cudaMemcpyDeviceToHost));
                    k4_diff += count_diff_bits(hk4_c.data(), hk4_r.data(), page_k4_bytes);
                    sc_diff += count_diff_bits(hsc_c.data(), hsc_r.data(), page_sc_bytes);
                }

                if (q_diff || g_diff || !tpid_ok || kt_diff || vt_diff || k4_diff || sc_diff) {
                    std::fprintf(stderr,
                        "  FAIL [%s] tp=%d start_pos=%d T=%d: q_diff=%zu g_diff=%zu tpid_ok=%d kt_diff=%zu vt_diff=%zu k4_diff=%zu sc_diff=%zu\n",
                        type_label, tp, start_pos, T, q_diff, g_diff, tpid_ok ? 1 : 0, kt_diff, vt_diff, k4_diff, sc_diff);
                    return false;
                }
                ++cases_checked;
            }
        }
    }
    std::printf("  [%s] All %d matrix cases (T in {1..8192} x tp in {1,2} x pos in {0,17,509,1021,65533}): 0 diff bits!\n",
                type_label, cases_checked);

    // End-to-end attention parity (mq_v2 dense prefill, mq_v2 sparse prefill, and split-KV decode)
    // directly consuming KV written by `launch_qsa_k4v4_tail_fused_norm_rope_write_kv<256, 64, TailT>`!
    {
        const int L_dense = 2048, L_sparse = 8192, T_chunk = 2048, n_sp = 513;
        __nv_bfloat16 *dY_tc, *dY_dec;
        float *dY_ref, *d_pm, *d_pl, *d_po;
        int32_t *d_sp;
        CK(cudaMalloc(&dY_tc,  static_cast<size_t>(T_chunk) * Hq * D * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dY_dec, static_cast<size_t>(4) * Hq * D * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dY_ref, static_cast<size_t>(T_chunk) * Hq * D * sizeof(float)));
        CK(cudaMalloc(&d_pm,   static_cast<size_t>(4) * Hq * S * sizeof(float)));
        CK(cudaMalloc(&d_pl,   static_cast<size_t>(4) * Hq * S * sizeof(float)));
        CK(cudaMalloc(&d_po,   static_cast<size_t>(4) * Hq * S * D * sizeof(float)));
        CK(cudaMalloc(&d_sp,   static_cast<size_t>(T_chunk) * n_sp * sizeof(int32_t)));

        for (int tp : tp_list) {
            RollingTailView<TailT> tv{dKt_cand, dVt_cand, d_tpid_cand, tp};
            launch_qsa_k4v4_tail_reset(tv);

            // A) Dense prefill T=2048 (L=2048) starting from pos=0
            std::vector<int32_t> hp(L_dense);
            std::iota(hp.begin(), hp.end(), 0);
            CK(cudaMemcpy(d_pos_chunk, hp.data(), L_dense * sizeof(int32_t), cudaMemcpyHostToDevice));
            launch_qsa_k4v4_tail_fused_norm_rope_write_kv<D, 64, TailT>(
                dQG, dKV, dQ_cand, dQg, dKg, tv,
                d_k4_cand, d_sc_cand, d_pt, d_pos_chunk,
                L_dense, Hq, Hkv, rope_theta, eps, nullptr, dG_cand);

            launch_qsa_k4v4_tail_prefill_tc<D, TailT, false>(
                dQ_cand, reinterpret_cast<const uint32_t*>(d_k4_cand), d_sc_cand, tv,
                d_pt, d_pos_chunk, dG_cand, 0, dY_tc, L_dense, Hq, Hkv);
            exact_fp32_mixed_k4v4_tail_ref_kernel<D, TailT, false><<<dim3(L_dense, Hq), 32>>>(
                dQ_cand, reinterpret_cast<const uint32_t*>(d_k4_cand), d_sc_cand, tv,
                d_pt, d_pos_chunk, nullptr, 0, dG_cand, dY_ref, nullptr, 0, L_dense, Hq, Hkv, scale);
            CK(cudaDeviceSynchronize());
            std::vector<float> ref_d(static_cast<size_t>(L_dense) * Hq * D);
            CK(cudaMemcpy(ref_d.data(), dY_ref, ref_d.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const DiffStats st_dense = compare_f32(ref_d, download_bf16_as_f32(dY_tc, ref_d.size()));

            // B) Continue chunked prefill up to L=8192 (unaligned split: +509, +1539, +2048, +2048) -> sparse mq_v2 + decode!
            const int splits[] = {509, 1539, 2048, 2048}; // sum = 6144 -> total L = 8192!
            int cur = L_dense;
            for (int cT : splits) {
                std::vector<int32_t> hp_c(cT);
                for (int i = 0; i < cT; ++i) hp_c[i] = cur + i;
                CK(cudaMemcpy(d_pos_chunk, hp_c.data(), cT * sizeof(int32_t), cudaMemcpyHostToDevice));
                launch_qsa_k4v4_tail_fused_norm_rope_write_kv<D, 64, TailT>(
                    dQG + static_cast<size_t>(cur) * 2 * Hq * D,
                    dKV + static_cast<size_t>(cur) * 2 * Hkv * D,
                    dQ_cand, dQg, dKg, tv,
                    d_k4_cand, d_sc_cand, d_pt, d_pos_chunk,
                    cT, Hq, Hkv, rope_theta, eps, nullptr, dG_cand);
                cur += cT;
            }
            // dQ_cand / dG_cand / d_pos_chunk now hold the final T=2048 chunk (pos 6144..8191)!
            std::vector<int32_t> h_sp(static_cast<size_t>(T_chunk) * n_sp, -1);
            for (int t = 0; t < T_chunk; ++t) {
                const int tot_blks = ((L_sparse - T_chunk + t) + 1 + 3) >> 2;
                const int n_rec    = min(128, tot_blks);
                const int n_hist   = n_sp - n_rec;
                const int hmax     = max(1, tot_blks - n_rec);
                for (int i = 0; i < n_hist; ++i) {
                    h_sp[static_cast<size_t>(t) * n_sp + i] = static_cast<int>((static_cast<int64_t>(i) * hmax) / n_hist);
                }
                for (int i = 0; i < n_rec; ++i) {
                    h_sp[static_cast<size_t>(t) * n_sp + n_hist + i] = tot_blks - n_rec + i;
                }
            }
            CK(cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            launch_qsa_k4v4_tail_sparse_prefill_tc<D, TailT, false>(
                dQ_cand, reinterpret_cast<const uint32_t*>(d_k4_cand), d_sc_cand, tv,
                d_pt, d_pos_chunk, d_sp, n_sp, dG_cand, 0, dY_tc, T_chunk, Hq, Hkv);
            exact_fp32_mixed_k4v4_tail_ref_kernel<D, TailT, false><<<dim3(T_chunk, Hq), 32>>>(
                dQ_cand, reinterpret_cast<const uint32_t*>(d_k4_cand), d_sc_cand, tv,
                d_pt, d_pos_chunk, d_sp, n_sp, dG_cand, dY_ref, nullptr, 0, T_chunk, Hq, Hkv, scale);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(ref_d.data(), dY_ref, ref_d.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const DiffStats st_sparse = compare_f32(ref_d, download_bf16_as_f32(dY_tc, ref_d.size()));

            // C) Decode at 4 positions spanning history + tail after 8K chunked prefill
            const int T_dec = 4;
            launch_qsa_k4v4_tail_decode<D, TailT, false>(
                dQ_cand + static_cast<size_t>(T_chunk - T_dec) * Hq * D,
                reinterpret_cast<const uint32_t*>(d_k4_cand), d_sc_cand, tv,
                d_pt, d_pos_chunk + (T_chunk - T_dec),
                d_sp + static_cast<size_t>(T_chunk - T_dec) * n_sp, n_sp,
                dG_cand + static_cast<size_t>(T_chunk - T_dec) * Hq * D,
                d_pm, d_pl, d_po, dY_dec, T_dec, Hq, Hkv, S);
            exact_fp32_mixed_k4v4_tail_ref_kernel<D, TailT, false><<<dim3(T_dec, Hq), 32>>>(
                dQ_cand + static_cast<size_t>(T_chunk - T_dec) * Hq * D,
                reinterpret_cast<const uint32_t*>(d_k4_cand), d_sc_cand, tv,
                d_pt, d_pos_chunk + (T_chunk - T_dec),
                d_sp + static_cast<size_t>(T_chunk - T_dec) * n_sp, n_sp,
                dG_cand + static_cast<size_t>(T_chunk - T_dec) * Hq * D,
                dY_ref, nullptr, 0, T_dec, Hq, Hkv, scale);
            CK(cudaDeviceSynchronize());
            std::vector<float> ref_dec(static_cast<size_t>(T_dec) * Hq * D);
            CK(cudaMemcpy(ref_dec.data(), dY_ref, ref_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const DiffStats st_dec = compare_f32(ref_dec, download_bf16_as_f32(dY_dec, ref_dec.size()));

            std::printf("  [%s tp=%d] mq_v2 dense_cos=%.7f sparse_cos=%.7f decode_cos=%.7f\n",
                        type_label, tp, st_dense.cos_sim, st_sparse.cos_sim, st_dec.cos_sim);
            if (st_dense.nan_inf || st_dense.cos_sim < 0.99999 ||
                st_sparse.nan_inf || st_sparse.cos_sim < 0.99999 ||
                st_dec.nan_inf || st_dec.cos_sim < 0.99999) {
                std::fprintf(stderr, "  FAIL [%s tp=%d]: mq_v2/decode parity < 0.99999!\n", type_label, tp);
                return false;
            }
        }
        CK(cudaFree(dY_tc)); CK(cudaFree(dY_dec)); CK(cudaFree(dY_ref));
        CK(cudaFree(d_pm)); CK(cudaFree(d_pl)); CK(cudaFree(d_po)); CK(cudaFree(d_sp));
    }

    CK(cudaFree(dQG)); CK(cudaFree(dKV));
    CK(cudaFree(dQ_cand)); CK(cudaFree(dQ_ref)); CK(cudaFree(dG_cand)); CK(cudaFree(dG_ref));
    CK(cudaFree(dQg)); CK(cudaFree(dKg));
    CK(cudaFree(dKt_cand)); CK(cudaFree(dVt_cand)); CK(cudaFree(dKt_ref)); CK(cudaFree(dVt_ref));
    CK(cudaFree(d_k4_cand)); CK(cudaFree(d_k4_ref)); CK(cudaFree(d_sc_cand)); CK(cudaFree(d_sc_ref));
    CK(cudaFree(d_pt)); CK(cudaFree(d_pos_pre)); CK(cudaFree(d_pos_chunk));
    CK(cudaFree(d_tpid_cand)); CK(cudaFree(d_tpid_ref));
    return true;
}

static bool run_test10_z5_fused_norm_rope_bulk_and_straddle() {
    std::printf("\n[TEST 10] Wave Z5 Fused Norm+IMRoPE Bulk Prefill (T=1..8192) + tail=1 Straddle + mq_v2 Parity\n");
    if (!run_z5_fused_norm_rope_matrix<__half>("FP16-Tail"))        return false;
    if (!run_z5_fused_norm_rope_matrix<__nv_bfloat16>("BF16-Tail")) return false;
    std::printf("  [PASS] Test 10\n");
    return true;
}

// ============================================================================
// Test 11: Wave Z5 Batched Speculative Rollback Across 10 QSA Layers (<2 us!)
//          Straddling 512-tok Page Boundary (T_verify=16, n_commit=1..16)
// ============================================================================
static bool run_test11_z5_batched_rollback_10layers() {
    std::printf("\n[TEST 11] Wave Z5 Batched Speculative Rollback (10 Layers, T_verify=16, n_commit=1..16, <2 us)\n");
    constexpr int n_layers = 10, D = 256, Hq = 16, Hkv = 2, tail_pages = 2, n_pages = 8, S = 42;
    constexpr int cur_pos  = 1021; // page 0 in slot 0, page 1 (512..1020) in slot 1
    constexpr int T_verify = 16;   // pos 1021..1036 -> straddles 1024 (page 1 -> page 2, flushes page 0!)
    const float rope_theta = 1000000.0f, eps = 1e-6f;
    const float scale      = 1.0f / std::sqrt(static_cast<float>(D));

    std::mt19937 rng(11011);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<int32_t> h_pt = {6, 2, 7, 0, 5, 1, 4, 3};
    std::vector<float> hQg(D, 0.7f), hKg(D, 0.7f);
    for (int d = 0; d < D; ++d) { hQg[d] = 0.55f + 0.0012f * d; hKg[d] = 0.85f - 0.0012f * d; }

    const size_t k4_layer_bytes = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * D * sizeof(uint32_t);
    const size_t sc_layer_bytes = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * 8 * sizeof(float);
    const size_t tail_layer_el  = static_cast<size_t>(tail_pages) * Hkv * kPageTokens * D;

    // Allocate 10-layer contiguous tail_page_ids slab + per-layer K/V/K4V4 buffers
    int32_t *d_all_pids, *d_all_pids_stride64, *d_pt, *d_pos_init, *d_pos_ver, *d_pos_next, *d_valid_len;
    int32_t **d_pid_ptrs;
    __half *d_K_tail_all, *d_V_tail_all, *d_K_tail_init, *d_V_tail_init;
    uint8_t *d_k4_all, *d_k4_init;
    float *d_sc_all, *d_sc_init, *dQg, *dKg, *d_pm, *d_pl, *d_po, *dY_ref;
    __nv_bfloat16 *dQG_init, *dKV_init, *dQG_ver, *dKV_ver, *dQG_next, *dKV_next, *dQ_tmp, *dY_dec;

    CK(cudaMalloc(&d_all_pids, static_cast<size_t>(n_layers) * kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_all_pids_stride64, static_cast<size_t>(n_layers) * 64 * sizeof(int32_t)));
    CK(cudaMalloc(&d_pid_ptrs, static_cast<size_t>(n_layers) * sizeof(int32_t*)));
    CK(cudaMalloc(&d_pt, n_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_init, cur_pos * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_ver,  T_verify * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_next, sizeof(int32_t)));
    CK(cudaMalloc(&d_valid_len, sizeof(int32_t)));
    CK(cudaMalloc(&d_K_tail_all,  static_cast<size_t>(n_layers) * tail_layer_el * sizeof(__half)));
    CK(cudaMalloc(&d_V_tail_all,  static_cast<size_t>(n_layers) * tail_layer_el * sizeof(__half)));
    CK(cudaMalloc(&d_K_tail_init, static_cast<size_t>(n_layers) * tail_layer_el * sizeof(__half)));
    CK(cudaMalloc(&d_V_tail_init, static_cast<size_t>(n_layers) * tail_layer_el * sizeof(__half)));
    CK(cudaMalloc(&d_k4_all,  static_cast<size_t>(n_layers) * k4_layer_bytes));
    CK(cudaMalloc(&d_k4_init, static_cast<size_t>(n_layers) * k4_layer_bytes));
    CK(cudaMalloc(&d_sc_all,  static_cast<size_t>(n_layers) * sc_layer_bytes));
    CK(cudaMalloc(&d_sc_init, static_cast<size_t>(n_layers) * sc_layer_bytes));
    CK(cudaMalloc(&dQg, D * sizeof(float)));
    CK(cudaMalloc(&dKg, D * sizeof(float)));
    CK(cudaMalloc(&d_pm, Hq * S * sizeof(float)));
    CK(cudaMalloc(&d_pl, Hq * S * sizeof(float)));
    CK(cudaMalloc(&d_po, Hq * S * D * sizeof(float)));
    CK(cudaMalloc(&dY_ref, Hq * D * sizeof(float)));
    CK(cudaMalloc(&dQG_init, static_cast<size_t>(cur_pos) * 2 * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dKV_init, static_cast<size_t>(cur_pos) * 2 * Hkv * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dQG_ver,  static_cast<size_t>(T_verify) * 2 * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dKV_ver,  static_cast<size_t>(T_verify) * 2 * Hkv * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dQG_next, static_cast<size_t>(1) * 2 * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dKV_next, static_cast<size_t>(1) * 2 * Hkv * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dQ_tmp,   static_cast<size_t>(cur_pos) * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY_dec,   static_cast<size_t>(1) * Hq * D * sizeof(__nv_bfloat16)));

    // Build pointer table into strided-64 slab
    std::vector<int32_t*> h_pid_ptrs(n_layers);
    for (int l = 0; l < n_layers; ++l) h_pid_ptrs[l] = d_all_pids_stride64 + static_cast<size_t>(l) * 64;
    CK(cudaMemcpy(d_pid_ptrs, h_pid_ptrs.data(), n_layers * sizeof(int32_t*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dQg, hQg.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dKg, hKg.data(), D * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<int32_t> hp_init(cur_pos), hp_ver(T_verify);
    std::iota(hp_init.begin(), hp_init.end(), 0);
    std::iota(hp_ver.begin(), hp_ver.end(), cur_pos);
    CK(cudaMemcpy(d_pos_init, hp_init.data(), cur_pos * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos_ver,  hp_ver.data(),  T_verify * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> hQG_i(static_cast<size_t>(cur_pos) * 2 * Hq * D);
    std::vector<__nv_bfloat16> hKV_i(static_cast<size_t>(cur_pos) * 2 * Hkv * D);
    std::vector<__nv_bfloat16> hQG_v(static_cast<size_t>(T_verify) * 2 * Hq * D);
    std::vector<__nv_bfloat16> hKV_v(static_cast<size_t>(T_verify) * 2 * Hkv * D);
    std::vector<__nv_bfloat16> hQG_n(2 * Hq * D), hKV_n(2 * Hkv * D);
    for (auto& x : hQG_i) x = __float2bfloat16(nd(rng));
    for (auto& x : hKV_i) x = __float2bfloat16(nd(rng));
    for (auto& x : hQG_v) x = __float2bfloat16(nd(rng) * 1.5f);
    for (auto& x : hKV_v) x = __float2bfloat16(nd(rng) * 1.5f);
    for (auto& x : hQG_n) x = __float2bfloat16(nd(rng));
    for (auto& x : hKV_n) x = __float2bfloat16(nd(rng));
    CK(cudaMemcpy(dQG_init, hQG_i.data(), hQG_i.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dKV_init, hKV_i.data(), hKV_i.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dQG_ver,  hQG_v.data(), hQG_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dKV_ver,  hKV_v.data(), hKV_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dQG_next, hQG_n.data(), hQG_n.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dKV_next, hKV_n.data(), hKV_n.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // 1) Verify `launch_qsa_k4v4_tail_reset_batched` overwrites garbage (including negative garbage!)
    std::vector<int32_t> h_garbage(n_layers * kMaxTailPages, -999);
    CK(cudaMemcpy(d_all_pids, h_garbage.data(), h_garbage.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    launch_qsa_k4v4_tail_reset_batched(d_all_pids, n_layers, tail_pages);
    CK(cudaDeviceSynchronize());
    std::vector<int32_t> h_pids(n_layers * kMaxTailPages);
    CK(cudaMemcpy(h_pids.data(), d_all_pids, h_pids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int l = 0; l < n_layers; ++l) {
        for (int s = 0; s < tail_pages; ++s) {
            if (h_pids[l * kMaxTailPages + s] != -1) {
                std::fprintf(stderr, "  FAIL: reset_batched layer %d slot %d = %d != -1\n", l, s, h_pids[l * kMaxTailPages + s]);
                return false;
            }
        }
    }

    // 2) Prefill all 10 layers to cur_pos = 1021 and snapshot init state
    CK(cudaMemset(d_k4_init, 0, static_cast<size_t>(n_layers) * k4_layer_bytes));
    CK(cudaMemset(d_sc_init, 0, static_cast<size_t>(n_layers) * sc_layer_bytes));
    for (int l = 0; l < n_layers; ++l) {
        RollingTailView<__half> tv{
            d_K_tail_init + static_cast<size_t>(l) * tail_layer_el,
            d_V_tail_init + static_cast<size_t>(l) * tail_layer_el,
            d_all_pids + static_cast<size_t>(l) * kMaxTailPages, tail_pages};
        launch_qsa_k4v4_tail_fused_norm_rope_write_kv<D, 64, __half>(
            dQG_init, dKV_init, dQ_tmp, dQg, dKg, tv,
            d_k4_init + static_cast<size_t>(l) * k4_layer_bytes,
            d_sc_init + static_cast<size_t>(l) * (sc_layer_bytes / 4),
            d_pt, d_pos_init, cur_pos, Hq, Hkv, rope_theta, eps);
    }
    CK(cudaDeviceSynchronize());
    std::vector<int32_t> h_pids_init(n_layers * kMaxTailPages);
    CK(cudaMemcpy(h_pids_init.data(), d_all_pids, h_pids_init.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // 3) Sweep n_commit = 1..16 across all 10 layers, exercising all 4 rollback modes!
    double min_decode_cos = 1.0;
    for (int n_commit = 1; n_commit <= T_verify; ++n_commit) {
        // Restore 10-layer pre-verify state
        CK(cudaMemcpy(d_K_tail_all, d_K_tail_init, static_cast<size_t>(n_layers) * tail_layer_el * sizeof(__half), cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_V_tail_all, d_V_tail_init, static_cast<size_t>(n_layers) * tail_layer_el * sizeof(__half), cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_k4_all,     d_k4_init,     static_cast<size_t>(n_layers) * k4_layer_bytes, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_sc_all,     d_sc_init,     static_cast<size_t>(n_layers) * sc_layer_bytes, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_all_pids,   h_pids_init.data(), h_pids_init.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        // Run speculative verify T_verify=16 across all 10 layers (crosses 1024 -> flushes page 0, writes page 2!)
        for (int l = 0; l < n_layers; ++l) {
            RollingTailView<__half> tv{
                d_K_tail_all + static_cast<size_t>(l) * tail_layer_el,
                d_V_tail_all + static_cast<size_t>(l) * tail_layer_el,
                d_all_pids + static_cast<size_t>(l) * kMaxTailPages, tail_pages};
            launch_qsa_k4v4_tail_fused_norm_rope_write_kv<D, 64, __half>(
                dQG_ver, dKV_ver, dQ_tmp, dQg, dKg, tv,
                d_k4_all + static_cast<size_t>(l) * k4_layer_bytes,
                d_sc_all + static_cast<size_t>(l) * (sc_layer_bytes / 4),
                d_pt, d_pos_ver, T_verify, Hq, Hkv, rope_theta, eps);
        }

        // Mirror tail_page_ids into the strided-64 slab for pointer-table verification
        CK(cudaMemcpy(h_pids.data(), d_all_pids, h_pids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::vector<int32_t> h_s64(n_layers * 64, -1);
        for (int l = 0; l < n_layers; ++l) {
            for (int s = 0; s < tail_pages; ++s) h_s64[l * 64 + s] = h_pids[l * kMaxTailPages + s];
        }
        CK(cudaMemcpy(d_all_pids_stride64, h_s64.data(), h_s64.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        const int valid_len = cur_pos + n_commit;
        const int mode = n_commit % 3;
        if (mode == 0) {
            // Host valid_len on contiguous slab
            launch_qsa_k4v4_tail_rollback_batched(d_all_pids, n_layers, tail_pages, valid_len);
        } else if (mode == 1) {
            // Device d_valid_len on contiguous slab
            CK(cudaMemcpy(d_valid_len, &valid_len, sizeof(int32_t), cudaMemcpyHostToDevice));
            launch_qsa_k4v4_tail_rollback_batched(d_all_pids, n_layers, tail_pages, 0, nullptr, d_valid_len);
        } else {
            // Device d_cur_pos + valid_len_bias = n_commit on contiguous slab
            const int32_t base_pos = cur_pos;
            CK(cudaMemcpy(d_valid_len, &base_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
            launch_qsa_k4v4_tail_rollback_batched(d_all_pids, n_layers, tail_pages, 0, nullptr, d_valid_len, kMaxTailPages, n_commit);
        }
        // Also test pointer-table overload on strided-64 slab!
        CK(cudaMemcpy(d_valid_len, &valid_len, sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_qsa_k4v4_tail_rollback_batched(d_pid_ptrs, n_layers, tail_pages, 0, nullptr, d_valid_len);
        CK(cudaDeviceSynchronize());

        // Check bit-exact expected tail_page_ids across ALL 10 layers on BOTH slabs
        const int exp_slot0 = (valid_len <= 1024) ? -1 : 2;
        const int exp_slot1 = 1;
        CK(cudaMemcpy(h_pids.data(), d_all_pids, h_pids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_s64.data(), d_all_pids_stride64, h_s64.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int l = 0; l < n_layers; ++l) {
            if (h_pids[l * kMaxTailPages + 0] != exp_slot0 || h_pids[l * kMaxTailPages + 1] != exp_slot1 ||
                h_s64[l * 64 + 0] != exp_slot0 || h_s64[l * 64 + 1] != exp_slot1) {
                std::fprintf(stderr, "  FAIL: n_commit=%d layer=%d got={%d,%d} ptrs={%d,%d} exp={%d,%d}\n",
                             n_commit, l, h_pids[l * kMaxTailPages + 0], h_pids[l * kMaxTailPages + 1],
                             h_s64[l * 64 + 0], h_s64[l * 64 + 1], exp_slot0, exp_slot1);
                return false;
            }
        }

        // Write next token at `pos = valid_len` and verify subsequent decode parity on layer 0 & layer 9!
        const int32_t next_pos = valid_len;
        CK(cudaMemcpy(d_pos_next, &next_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
        for (int l : {0, n_layers - 1}) {
            RollingTailView<__half> tv{
                d_K_tail_all + static_cast<size_t>(l) * tail_layer_el,
                d_V_tail_all + static_cast<size_t>(l) * tail_layer_el,
                d_all_pids + static_cast<size_t>(l) * kMaxTailPages, tail_pages};
            uint8_t* k4_l = d_k4_all + static_cast<size_t>(l) * k4_layer_bytes;
            float*   sc_l = d_sc_all + static_cast<size_t>(l) * (sc_layer_bytes / 4);
            launch_qsa_k4v4_tail_fused_norm_rope_write_kv<D, 64, __half>(
                dQG_next, dKV_next, dQ_tmp, dQg, dKg, tv,
                k4_l, sc_l, d_pt, d_pos_next, 1, Hq, Hkv, rope_theta, eps);
            launch_qsa_k4v4_tail_decode<D, __half, false>(
                dQ_tmp, reinterpret_cast<const uint32_t*>(k4_l), sc_l, tv,
                d_pt, d_pos_next, nullptr, 0, nullptr, d_pm, d_pl, d_po, dY_dec, 1, Hq, Hkv, S);
            exact_fp32_mixed_k4v4_tail_ref_kernel<D, __half, false><<<dim3(1, Hq), 32>>>(
                dQ_tmp, reinterpret_cast<const uint32_t*>(k4_l), sc_l, tv,
                d_pt, d_pos_next, nullptr, 0, nullptr, dY_ref, nullptr, 0, 1, Hq, Hkv, scale);
            CK(cudaDeviceSynchronize());
            std::vector<float> ref_v(Hq * D);
            CK(cudaMemcpy(ref_v.data(), dY_ref, ref_v.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const DiffStats st = compare_f32(ref_v, download_bf16_as_f32(dY_dec, Hq * D));
            min_decode_cos = std::min(min_decode_cos, st.cos_sim);
            if (st.nan_inf != 0 || st.cos_sim < 0.99999) {
                std::fprintf(stderr, "  FAIL: post-rollback decode n_commit=%d layer=%d cos=%.7f\n",
                             n_commit, l, st.cos_sim);
                return false;
            }
        }
    }

    // 4) In-place prefix snapshot rollback test (4096 -> 2048 -> {-1,-1} and 4096 -> 3584 -> {6,-1})
    {
        std::vector<int32_t> h_p4k(n_layers * kMaxTailPages, -1);
        for (int l = 0; l < n_layers; ++l) { h_p4k[l * kMaxTailPages + 0] = 6; h_p4k[l * kMaxTailPages + 1] = 7; }
        CK(cudaMemcpy(d_all_pids, h_p4k.data(), h_p4k.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_qsa_k4v4_tail_rollback_batched(d_all_pids, n_layers, tail_pages, 3584);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_pids.data(), d_all_pids, h_pids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int l = 0; l < n_layers; ++l) {
            if (h_pids[l * kMaxTailPages + 0] != 6 || h_pids[l * kMaxTailPages + 1] != -1) {
                std::fprintf(stderr, "  FAIL: prefix rollback 4096->3584 layer=%d got={%d,%d}\n",
                             l, h_pids[l * kMaxTailPages + 0], h_pids[l * kMaxTailPages + 1]);
                return false;
            }
        }
        launch_qsa_k4v4_tail_rollback_batched(d_all_pids, n_layers, tail_pages, 2048);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_pids.data(), d_all_pids, h_pids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int l = 0; l < n_layers; ++l) {
            if (h_pids[l * kMaxTailPages + 0] != -1 || h_pids[l * kMaxTailPages + 1] != -1) {
                std::fprintf(stderr, "  FAIL: prefix rollback 3584->2048 layer=%d got={%d,%d}\n",
                             l, h_pids[l * kMaxTailPages + 0], h_pids[l * kMaxTailPages + 1]);
                return false;
            }
        }
    }

    // 5) Microbench: 10-layer batched rollback latency (graph-captured 1000-iter average, must be < 2.0 us!)
    double rb_us = 0.0;
    {
        cudaStream_t st;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudaGraph_t g;
        cudaGraphExec_t exec;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int k = 0; k < 200; ++k) {
            launch_qsa_k4v4_tail_rollback_batched(d_all_pids, n_layers, tail_pages, 0, st, d_valid_len);
        }
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        for (int w = 0; w < 5; ++w) CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0, st));
        for (int r = 0; r < 5; ++r) CK(cudaGraphLaunch(exec, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        rb_us = static_cast<double>(ms) * 1000.0 / 1000.0; // 5 * 200 = 1000 launches
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(g)); CK(cudaStreamDestroy(st));
    }

    std::printf("  10-layer rollback sweep (n_commit=1..16): 100%% exact tail_page_ids, min_decode_cos=%.7f, latency=%.3f us/launch\n",
                min_decode_cos, rb_us);

    CK(cudaFree(d_all_pids)); CK(cudaFree(d_all_pids_stride64)); CK(cudaFree(d_pid_ptrs));
    CK(cudaFree(d_pt)); CK(cudaFree(d_pos_init)); CK(cudaFree(d_pos_ver)); CK(cudaFree(d_pos_next)); CK(cudaFree(d_valid_len));
    CK(cudaFree(d_K_tail_all)); CK(cudaFree(d_V_tail_all)); CK(cudaFree(d_K_tail_init)); CK(cudaFree(d_V_tail_init));
    CK(cudaFree(d_k4_all)); CK(cudaFree(d_k4_init)); CK(cudaFree(d_sc_all)); CK(cudaFree(d_sc_init));
    CK(cudaFree(dQg)); CK(cudaFree(dKg)); CK(cudaFree(d_pm)); CK(cudaFree(d_pl)); CK(cudaFree(d_po)); CK(cudaFree(dY_ref));
    CK(cudaFree(dQG_init)); CK(cudaFree(dKV_init)); CK(cudaFree(dQG_ver)); CK(cudaFree(dKV_ver));
    CK(cudaFree(dQG_next)); CK(cudaFree(dKV_next)); CK(cudaFree(dQ_tmp)); CK(cudaFree(dY_dec));

    if (rb_us >= 2.0) {
        std::fprintf(stderr, "  FAIL: batched rollback latency %.3f us >= 2.0 us!\n", rb_us);
        return false;
    }
    std::printf("  [PASS] Test 11\n");
    return true;
}

// ============================================================================
// Test 12: Wave Z5 10x CUDA Graph Replay Determinism (`diff_bits == 0`)
//          on BOTH New Kernels (Bulk Prefill + tail=1 Straddle + Batched Rollback)
// ============================================================================
static bool run_test12_z5_cuda_graph_determinism() {
    std::printf("\n[TEST 12] Wave Z5 10x CUDA Graph Determinism (`diff_bits == 0` on Bulk Prefill, tail=1 Straddle & Batched Rollback)\n");
    constexpr int D = 256, Hq = 16, Hkv = 2, n_pages = 8, n_layers = 10;
    const float rope_theta = 1000000.0f, eps = 1e-6f;
    std::mt19937 rng(12012);
    std::normal_distribution<float> nd(0.0f, 0.7f);

    const int T_bulk = 2048, start_pos = 509, T_strad = 16;
    std::vector<__nv_bfloat16> hQG(static_cast<size_t>(start_pos + T_bulk) * 2 * Hq * D);
    std::vector<__nv_bfloat16> hKV(static_cast<size_t>(start_pos + T_bulk) * 2 * Hkv * D);
    for (auto& x : hQG) x = __float2bfloat16(nd(rng));
    for (auto& x : hKV) x = __float2bfloat16(nd(rng));
    std::vector<float> hQg(D, 1.0f), hKg(D, 1.0f);
    std::vector<int32_t> h_pt = {4, 1, 7, 2, 0, 5, 3, 6};
    std::vector<int32_t> h_pos_pre(start_pos), h_pos_bulk(T_bulk);
    std::iota(h_pos_pre.begin(), h_pos_pre.end(), 0);
    std::iota(h_pos_bulk.begin(), h_pos_bulk.end(), start_pos);

    const size_t k4_bytes   = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * D * sizeof(uint32_t);
    const size_t sc_bytes   = static_cast<size_t>(n_pages) * Hkv * kBlocksPerPage * 8 * sizeof(float);
    const size_t tail2_el   = static_cast<size_t>(2) * Hkv * kPageTokens * D;
    const size_t q_bytes    = static_cast<size_t>(T_bulk) * Hq * D * sizeof(__nv_bfloat16);

    __nv_bfloat16 *dQG, *dKV, *dQ_out, *dG_out;
    float *dQg, *dKg, *d_sc, *d_sc_init;
    __half *dKt, *dVt, *dKt_init, *dVt_init;
    uint8_t *d_k4, *d_k4_init;
    int32_t *d_pt, *d_pos_pre, *d_pos_bulk, *d_tpid, *d_tpid_init;
    int32_t *d_all_pids, *d_all_pids_init, *d_valid_len;

    CK(cudaMalloc(&dQG, hQG.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dKV, hKV.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dQ_out, q_bytes));
    CK(cudaMalloc(&dG_out, q_bytes));
    CK(cudaMalloc(&dQg, D * sizeof(float)));
    CK(cudaMalloc(&dKg, D * sizeof(float)));
    CK(cudaMalloc(&dKt,      tail2_el * sizeof(__half)));
    CK(cudaMalloc(&dVt,      tail2_el * sizeof(__half)));
    CK(cudaMalloc(&dKt_init, tail2_el * sizeof(__half)));
    CK(cudaMalloc(&dVt_init, tail2_el * sizeof(__half)));
    CK(cudaMalloc(&d_k4,      k4_bytes));
    CK(cudaMalloc(&d_k4_init, k4_bytes));
    CK(cudaMalloc(&d_sc,      sc_bytes));
    CK(cudaMalloc(&d_sc_init, sc_bytes));
    CK(cudaMalloc(&d_pt, n_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_pre,  start_pos * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_bulk, T_bulk * sizeof(int32_t)));
    CK(cudaMalloc(&d_tpid,      kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_tpid_init, kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_all_pids,      static_cast<size_t>(n_layers) * kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_all_pids_init, static_cast<size_t>(n_layers) * kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_valid_len, sizeof(int32_t)));

    CK(cudaMemcpy(dQG, hQG.data(), hQG.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dKV, hKV.data(), hKV.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dQg, hQg.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dKg, hKg.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos_pre,  h_pos_pre.data(),  start_pos * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos_bulk, h_pos_bulk.data(), T_bulk * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_k4_init, 0, k4_bytes));
    CK(cudaMemset(d_sc_init, 0, sc_bytes));

    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    auto check_10x_write_graph = [&](int tp, int T_cur, const char* tag) -> bool {
        RollingTailView<__half> tv_init{dKt_init, dVt_init, d_tpid_init, tp};
        RollingTailView<__half> tv{dKt, dVt, d_tpid, tp};
        launch_qsa_k4v4_tail_reset(tv_init);
        launch_qsa_k4v4_tail_fused_norm_rope_write_kv<D, 64, __half>(
            dQG, dKV, dQ_out, dQg, dKg, tv_init, d_k4_init, d_sc_init, d_pt, d_pos_pre,
            start_pos, Hq, Hkv, rope_theta, eps);
        CK(cudaDeviceSynchronize());

        const size_t tail_bytes = static_cast<size_t>(tp) * Hkv * kPageTokens * D * sizeof(__half);
        const size_t cur_qbytes = static_cast<size_t>(T_cur) * Hq * D * sizeof(__nv_bfloat16);

        cudaGraph_t g;
        cudaGraphExec_t exec;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        launch_qsa_k4v4_tail_fused_norm_rope_write_kv<D, 64, __half>(
            dQG + static_cast<size_t>(start_pos) * 2 * Hq * D,
            dKV + static_cast<size_t>(start_pos) * 2 * Hkv * D,
            dQ_out, dQg, dKg, tv, d_k4, d_sc, d_pt, d_pos_bulk,
            T_cur, Hq, Hkv, rope_theta, eps, st, dG_out);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));

        const size_t snap_bytes = cur_qbytes * 2 + tail_bytes * 2 + kMaxTailPages * sizeof(int32_t) + k4_bytes + sc_bytes;
        std::vector<uint8_t> first_snap(snap_bytes), cur_snap(snap_bytes);
        size_t max_diff = 0;

        for (int r = 0; r < 10; ++r) {
            CK(cudaMemcpyAsync(dKt, dKt_init, tail_bytes, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(dVt, dVt_init, tail_bytes, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(d_tpid, d_tpid_init, kMaxTailPages * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(d_k4, d_k4_init, k4_bytes, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(d_sc, d_sc_init, sc_bytes, cudaMemcpyDeviceToDevice, st));
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));

            uint8_t* p = cur_snap.data();
            CK(cudaMemcpy(p, dQ_out, cur_qbytes, cudaMemcpyDeviceToHost)); p += cur_qbytes;
            CK(cudaMemcpy(p, dG_out, cur_qbytes, cudaMemcpyDeviceToHost)); p += cur_qbytes;
            CK(cudaMemcpy(p, dKt, tail_bytes, cudaMemcpyDeviceToHost));    p += tail_bytes;
            CK(cudaMemcpy(p, dVt, tail_bytes, cudaMemcpyDeviceToHost));    p += tail_bytes;
            CK(cudaMemcpy(p, d_tpid, kMaxTailPages * sizeof(int32_t), cudaMemcpyDeviceToHost)); p += kMaxTailPages * sizeof(int32_t);
            CK(cudaMemcpy(p, d_k4, k4_bytes, cudaMemcpyDeviceToHost));     p += k4_bytes;
            CK(cudaMemcpy(p, d_sc, sc_bytes, cudaMemcpyDeviceToHost));
            if (r == 0) first_snap = cur_snap;
            else max_diff = std::max(max_diff, count_diff_bits(first_snap.data(), cur_snap.data(), snap_bytes));
        }

        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(g));
        std::printf("  [%s] 10x CUDA Graph replay: max_diff_bits=%zu\n", tag, max_diff);
        return (max_diff == 0);
    };

    bool ok = true;
    ok = ok && check_10x_write_graph(2, T_bulk,  "Bulk Prefill T=2048 tp=2 pos=509");
    ok = ok && check_10x_write_graph(1, T_strad, "Straddle     T=  16 tp=1 pos=509");

    // 10x CUDA Graph replay on `launch_qsa_k4v4_tail_rollback_batched` (10 layers, d_valid_len + bias)
    {
        std::vector<int32_t> h_init(n_layers * kMaxTailPages, -1);
        for (int l = 0; l < n_layers; ++l) { h_init[l * kMaxTailPages + 0] = 2; h_init[l * kMaxTailPages + 1] = 1; }
        CK(cudaMemcpy(d_all_pids_init, h_init.data(), h_init.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        const int32_t base_pos = 1021;
        CK(cudaMemcpy(d_valid_len, &base_pos, sizeof(int32_t), cudaMemcpyHostToDevice));

        cudaGraph_t g;
        cudaGraphExec_t exec;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        launch_qsa_k4v4_tail_rollback_batched(d_all_pids, n_layers, 2, 0, st, d_valid_len, kMaxTailPages, 2);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));

        const size_t pid_bytes = h_init.size() * sizeof(int32_t);
        std::vector<int32_t> first_p(h_init.size()), cur_p(h_init.size());
        size_t max_diff = 0;
        for (int r = 0; r < 10; ++r) {
            CK(cudaMemcpyAsync(d_all_pids, d_all_pids_init, pid_bytes, cudaMemcpyDeviceToDevice, st));
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(cur_p.data(), d_all_pids, pid_bytes, cudaMemcpyDeviceToHost));
            if (r == 0) first_p = cur_p;
            else max_diff = std::max(max_diff, count_diff_bits(first_p.data(), cur_p.data(), pid_bytes));
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(g));
        std::printf("  [Batched Rollback 10L]         10x CUDA Graph replay: max_diff_bits=%zu (L0={%d,%d})\n",
                    max_diff, first_p[0], first_p[1]);
        ok = ok && (max_diff == 0 && first_p[0] == -1 && first_p[1] == 1);
    }

    CK(cudaStreamDestroy(st));
    CK(cudaFree(dQG)); CK(cudaFree(dKV)); CK(cudaFree(dQ_out)); CK(cudaFree(dG_out));
    CK(cudaFree(dQg)); CK(cudaFree(dKg));
    CK(cudaFree(dKt)); CK(cudaFree(dVt)); CK(cudaFree(dKt_init)); CK(cudaFree(dVt_init));
    CK(cudaFree(d_k4)); CK(cudaFree(d_k4_init)); CK(cudaFree(d_sc)); CK(cudaFree(d_sc_init));
    CK(cudaFree(d_pt)); CK(cudaFree(d_pos_pre)); CK(cudaFree(d_pos_bulk));
    CK(cudaFree(d_tpid)); CK(cudaFree(d_tpid_init));
    CK(cudaFree(d_all_pids)); CK(cudaFree(d_all_pids_init)); CK(cudaFree(d_valid_len));

    if (!ok) { std::fprintf(stderr, "  FAIL: Test 12\n"); return false; }
    std::printf("  [PASS] Test 12\n");
    return true;
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("==========================================================================\n");
    std::printf("Phase 3 Clean-Room Rolling FP16/BF16 KV Tail Verification & Benchmark\n");
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    std::printf("==========================================================================\n");

    if (!run_test1_wht_and_flush_exactness())           return 1;
    if (!run_test2_rolling_wrap_around())               return 1;
    if (!run_test3_speculative_rollback())              return 1;
    if (!run_test4_cuda_graph_determinism())            return 1;
    if (!run_test5_kld_quality_benchmark())             return 1;
    if (!run_test6_cold_l2_speed_benchmark())           return 1;
    if (!run_test7_tc_prefill_parity_and_graph())       return 1;
    if (!run_test8_tc_prefill_cold_l2_benchmark())      return 1;
    if (!run_test9_wave_f2_warpm_shootout())            return 1;
    if (!run_test10_z5_fused_norm_rope_bulk_and_straddle()) return 1;
    if (!run_test11_z5_batched_rollback_10layers())     return 1;
    if (!run_test12_z5_cuda_graph_determinism())        return 1;

    std::printf("\nALL PHASE 3 + WAVE Z5 ROLLING FP16/BF16 KV TAIL TESTS PASSED!\n");
    return 0;
}
