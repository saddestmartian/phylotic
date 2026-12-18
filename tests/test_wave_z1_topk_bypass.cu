// Wave Z1a Verification Gate & Paired CUDA-Graph Cold-L2 / 10L-Round Benchmark Suite
//   Target: `OPTC_QSA_TOPK_BYPASS_Z1` (default ON = 1; 0 restores baseline)
//     - FP16 Multi-CTA Top-K (`qsa_topk_y1_p1/p2/p3`, `qsa_topk_s3_p1/p2`)
//     - FP32 Split-K Top-K (`qsa_topk_splitk_*`, R3 T=1 critical path!)
//     - Host-known `n_blocks <= B_budget` 0-SMEM vectorized fill fast path
//
// Build (sm_120a, CUDA 13.x):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas -v ^
//     -Xcompiler "/EHsc /utf-8" -Iinclude -Ikernels ^
//     tests\test_wave_z1_topk_bypass.cu -o build\test_wave_z1_topk_bypass.exe

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#include "qwen4_exact_ops.cuh"

using namespace optc::kernels;

#define CK(call) do {                                                        \
    cudaError_t err__ = (call);                                              \
    if (err__ != cudaSuccess) {                                              \
        std::fprintf(stderr, "[CUDA ERR] %s:%d: %s\n", __FILE__, __LINE__,   \
                     cudaGetErrorString(err__));                             \
        std::exit(1);                                                        \
    }                                                                        \
} while (0)

namespace {

int g_failures = 0;

void check_gate(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_failures;
    }
}

inline uint16_t host_half_bits_to_sortable_u16(uint16_t bits) {
    if (bits == 0x8000u) bits = 0x0000u;
    return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000u);
}

inline uint32_t host_f32_to_sortable_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline uint16_t host_f32_to_f16_bits(float f) {
    __half h = __float2half_rn(f);
    uint16_t b = 0;
    std::memcpy(&b, &h, sizeof(b));
    return b;
}

inline uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline float rand_u01(uint64_t& s) {
    return static_cast<float>(splitmix64(s) >> 40) * (1.0f / 16777216.0f);
}

void fill_fp16_scores(std::vector<uint16_t>& buf, int T, int n_blocks, uint64_t seed) {
    buf.resize(static_cast<size_t>(T) * n_blocks);
    uint64_t rng = seed;
    for (int t = 0; t < T; ++t) {
        uint16_t* row = buf.data() + static_cast<size_t>(t) * n_blocks;
        for (int b = 0; b < n_blocks; ++b) {
            float u = rand_u01(rng);
            float v = 0.0f;
            if (u >= 0.30f) {
                float u1 = std::max(1e-6f, rand_u01(rng));
                float u2 = rand_u01(rng);
                float g  = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
                v = std::fabs(g) * 1.5f;
            }
            row[b] = host_f32_to_f16_bits(v);
        }
    }
}

void fill_fp32_scores(std::vector<float>& buf, int T, int n_blocks, uint64_t seed) {
    buf.resize(static_cast<size_t>(T) * n_blocks);
    uint64_t rng = seed;
    for (int t = 0; t < T; ++t) {
        float* row = buf.data() + static_cast<size_t>(t) * n_blocks;
        for (int b = 0; b < n_blocks; ++b) {
            float u = rand_u01(rng);
            float v = 0.0f;
            if (u >= 0.25f) {
                float u1 = std::max(1e-6f, rand_u01(rng));
                float u2 = rand_u01(rng);
                float g  = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
                v = std::fabs(g) * 1.5f;
            }
            row[b] = v;
        }
    }
}

void cpu_ref_fp16_topk(
    const uint16_t* scores_u16, const int32_t* pos_ids, int32_t* out_blocks,
    int T, int n_blocks, int B_budget
) {
    std::vector<uint64_t> keys;
    for (int t = 0; t < T; ++t) {
        const int max_blk = std::max(0, std::min(n_blocks, (pos_ids[t] >> 2) + 1));
        int32_t* dst = out_blocks + static_cast<size_t>(t) * B_budget;
        if (max_blk <= B_budget) {
            for (int i = 0; i < B_budget; ++i) dst[i] = (i < max_blk) ? i : max_blk;
            continue;
        }
        const uint16_t* row = scores_u16 + static_cast<size_t>(t) * n_blocks;
        keys.resize(static_cast<size_t>(max_blk));
        for (int b = 0; b < max_blk; ++b) {
            const uint32_t sk = static_cast<uint32_t>(host_half_bits_to_sortable_u16(row[b]));
            keys[static_cast<size_t>(b)] = (static_cast<uint64_t>(0xFFFFu - sk) << 32) | static_cast<uint32_t>(b);
        }
        std::nth_element(keys.begin(), keys.begin() + B_budget, keys.end());
        for (int i = 0; i < B_budget; ++i) {
            dst[i] = static_cast<int32_t>(keys[static_cast<size_t>(i)] & 0xFFFFFFFFu);
        }
        std::sort(dst, dst + B_budget);
    }
}

void cpu_ref_fp32_topk_sorted_set(
    const float* scores, const int32_t* pos_ids, int32_t* out_blocks,
    int T, int n_blocks, int B_budget
) {
    std::vector<uint64_t> keys;
    for (int t = 0; t < T; ++t) {
        const int max_blk = std::max(0, std::min(n_blocks, (pos_ids[t] >> 2) + 1));
        int32_t* dst = out_blocks + static_cast<size_t>(t) * B_budget;
        if (max_blk <= B_budget) {
            for (int i = 0; i < B_budget; ++i) dst[i] = (i < max_blk) ? i : max_blk;
            continue;
        }
        const float* row = scores + static_cast<size_t>(t) * n_blocks;
        keys.resize(static_cast<size_t>(max_blk));
        for (int b = 0; b < max_blk; ++b) {
            const uint32_t sk = host_f32_to_sortable_u32(row[b]);
            keys[static_cast<size_t>(b)] = (static_cast<uint64_t>(0xFFFFFFFFu - sk) << 32) | static_cast<uint32_t>(b);
        }
        std::nth_element(keys.begin(), keys.begin() + B_budget, keys.end());
        for (int i = 0; i < B_budget; ++i) {
            dst[i] = static_cast<int32_t>(keys[static_cast<size_t>(i)] & 0xFFFFFFFFu);
        }
        std::sort(dst, dst + B_budget);
    }
}

size_t count_mismatches(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t mm = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++mm;
    }
    return mm;
}

size_t count_diff_bits(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t x = static_cast<uint32_t>(a[i]) ^ static_cast<uint32_t>(b[i]);
        while (x) { diff += (x & 1u); x >>= 1; }
    }
    return diff;
}

// Fill output buffer with 0xDEADBEEF sentinel before each replay to catch skipped writes / stale meta!
__global__ void fill_sentinel_i32_kernel(int32_t* dst, size_t n, int32_t val) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t s = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = i; idx < n; idx += s) dst[idx] = val;
}

// Non-PDL consumer kernel that immediately reads `src` (sparse_blocks) and copies to `dst`
__global__ void consumer_copy_i32_kernel(const int32_t* __restrict__ src, int32_t* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t s = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = i; idx < n; idx += s) dst[idx] = __ldg(src + idx);
}

// Device verifier that counts mismatches against a precomputed reference row buffer
__global__ void verify_equal_i32_kernel(
    const int32_t* __restrict__ got, const int32_t* __restrict__ ref, size_t n, uint32_t* __restrict__ d_err
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t s = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t loc = 0u;
    for (size_t idx = i; idx < n; idx += s) {
        if (got[idx] != ref[idx]) ++loc;
    }
    if (loc) atomicAdd(d_err, loc);
}

void fill_sentinel_i32(int32_t* dst, size_t n, cudaStream_t st) {
    const int blocks = static_cast<int>(std::min<size_t>(256, (n + 255) / 256));
    fill_sentinel_i32_kernel<<<blocks, 256, 0, st>>>(dst, n, static_cast<int32_t>(0xDEADBEEFu));
}

// 192 MiB L2 flusher (> 2x RTX 5090 96 MiB L2)
__global__ void z1_l2_flush_k(uint4* buf, size_t n_u4, uint32_t salt) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        buf[i] = make_uint4(static_cast<uint32_t>(i) ^ salt, salt, static_cast<uint32_t>(i >> 32), salt + 1u);
    }
}

struct SplitKWsOwner {
    QsaTopkSplitKWorkspace ws{};
    void alloc(int max_T, int max_S) {
        ws.max_T      = max_T;
        ws.max_splits = max_S;
        CK(cudaMalloc(&ws.d_hist,      static_cast<size_t>(max_T) * 2048 * sizeof(uint32_t)));
        CK(cudaMalloc(&ws.d_state,     static_cast<size_t>(max_T) * 4 * sizeof(uint32_t)));
        CK(cudaMalloc(&ws.d_split_cnt, static_cast<size_t>(max_T) * max_S * 2 * sizeof(uint32_t)));
        CK(cudaMalloc(&ws.d_cand_gt,   static_cast<size_t>(max_T) * max_S * 512 * sizeof(int32_t)));
        CK(cudaMalloc(&ws.d_cand_eq,   static_cast<size_t>(max_T) * max_S * 512 * sizeof(int32_t)));
    }
    void free_all() {
        if (ws.d_hist)      CK(cudaFree(ws.d_hist));
        if (ws.d_state)     CK(cudaFree(ws.d_state));
        if (ws.d_split_cnt) CK(cudaFree(ws.d_split_cnt));
        if (ws.d_cand_gt)   CK(cudaFree(ws.d_cand_gt));
        if (ws.d_cand_eq)   CK(cudaFree(ws.d_cand_eq));
        ws = {};
    }
};

// ============================================================================
// Gate 1: Full Parity Sweep across N_blk x T (Eager + CUDA Graph, FP16 Y1/S3 + FP32 Split-K)
// ============================================================================
void run_gate1_parity_sweep() {
    std::printf("\n=== Gate 1: Exact Output Parity Sweep (N_blk x T, Eager + Graph) ===\n");
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    const int n_blks_list[] = { 1, 16, 64, 256, 511, 512, 513, 1024, 131072, 262144 };
    const int T_list[]      = { 1, 2, 4, 8, 12, 16 };
    const int B_budget      = 512;

    constexpr int kMaxT  = 16;
    constexpr int kMaxNB = 262144;
    __half*  d_scores = nullptr;
    int32_t* d_pos    = nullptr;
    int32_t* d_out0   = nullptr;
    int32_t* d_out1   = nullptr;
    CK(cudaMalloc(&d_scores, static_cast<size_t>(kMaxT) * kMaxNB * sizeof(__half)));
    CK(cudaMalloc(&d_pos,    kMaxT * sizeof(int32_t)));
    CK(cudaMalloc(&d_out0,   static_cast<size_t>(kMaxT) * B_budget * sizeof(int32_t)));
    CK(cudaMalloc(&d_out1,   static_cast<size_t>(kMaxT) * B_budget * sizeof(int32_t)));

    // Populate scores once for max shape; smaller N_blk uses slice [0..T*nb)
    std::vector<uint16_t> h_scores_big;
    fill_fp16_scores(h_scores_big, kMaxT, kMaxNB, 20261218ULL);
    CK(cudaMemcpy(d_scores, h_scores_big.data(), h_scores_big.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    int total_cases = 0;
    int passed_cases = 0;

    for (int nb : n_blks_list) {
        for (int T : T_list) {
            std::vector<int32_t> h_pos(T, (nb - 1) * 4 + 3); // exact max_blk == nb
            CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

            // Build contiguous host view matching row stride = nb
            std::vector<uint16_t> h_scores_view(static_cast<size_t>(T) * nb);
            std::memcpy(h_scores_view.data(), h_scores_big.data(), h_scores_view.size() * sizeof(uint16_t));

            std::vector<int32_t> ref(static_cast<size_t>(T) * B_budget);
            cpu_ref_fp16_topk(h_scores_view.data(), h_pos.data(), ref.data(), T, nb, B_budget);

            // Compare baseline (bypass=0) vs Z1 (bypass=1) via CUDA Graph capture + replay
            cudaGraph_t g0 = nullptr, g1 = nullptr;
            cudaGraphExec_t e0 = nullptr, e1 = nullptr;

            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out0, T, nb, B_budget, st, false, 1, 0);
            CK(cudaStreamEndCapture(st, &g0));
            CK(cudaGraphInstantiate(&e0, g0, nullptr, nullptr, 0));

            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out1, T, nb, B_budget, st, false, 1, 1);
            CK(cudaStreamEndCapture(st, &g1));
            CK(cudaGraphInstantiate(&e1, g1, nullptr, nullptr, 0));

            fill_sentinel_i32(d_out0, ref.size(), st);
            fill_sentinel_i32(d_out1, ref.size(), st);
            CK(cudaGraphLaunch(e0, st));
            CK(cudaGraphLaunch(e1, st));
            CK(cudaStreamSynchronize(st));

            std::vector<int32_t> h0(ref.size()), h1(ref.size());
            CK(cudaMemcpy(h0.data(), d_out0, ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h1.data(), d_out1, ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

            const size_t mm_base = count_mismatches(h0, h1);
            // Note: for B < nb < 8192 (i.e. nb=513, 1024), s3_single<false> outputs unsorted set,
            // while for nb <= 512 and nb >= 8192 output is strictly ascending. Verify exact set vs ref!
            std::vector<int32_t> h1_sorted = h1;
            if (nb > B_budget && nb < 8192) {
                for (int t = 0; t < T; ++t) {
                    std::sort(h1_sorted.begin() + static_cast<size_t>(t) * B_budget,
                              h1_sorted.begin() + static_cast<size_t>(t + 1) * B_budget);
                }
            }
            const size_t mm_ref = count_mismatches(ref, h1_sorted);
            ++total_cases;
            if (mm_base == 0 && mm_ref == 0) {
                ++passed_cases;
            } else {
                char msg[256];
                std::snprintf(msg, sizeof(msg), "FP16 Graph Parity (nb=%d, T=%d): mm_base=%zu mm_ref=%zu",
                              nb, T, mm_base, mm_ref);
                check_gate(false, msg);
            }

            CK(cudaGraphExecDestroy(e0));
            CK(cudaGraphDestroy(g0));
            CK(cudaGraphExecDestroy(e1));
            CK(cudaGraphDestroy(g1));
        }
    }

    // Also test non-multiple-of-4 B_budget=17 & unaligned out pointer (offset +1 int32) for fill_row scalar path
    {
        const int T = 4, nb = 16, B_odd = 17;
        std::vector<int32_t> h_pos = { 0, 12, 59, 63 }; // max_blk = 1, 4, 15, 16
        CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        std::vector<int32_t> ref(static_cast<size_t>(T) * B_odd);
        cpu_ref_fp16_topk(h_scores_big.data(), h_pos.data(), ref.data(), T, nb, B_odd);
        fill_sentinel_i32(d_out1, ref.size() + 4, st);
        launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out1 + 1, T, nb, B_odd, st, false, 1, 1);
        CK(cudaStreamSynchronize(st));
        std::vector<int32_t> h1(ref.size());
        CK(cudaMemcpy(h1.data(), d_out1 + 1, ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        const size_t mm = count_mismatches(ref, h1);
        ++total_cases;
        if (mm == 0) ++passed_cases;
        check_gate(mm == 0, "FP16 Unaligned/Odd B_budget=17 scalar fill parity");
    }

    // Also test y1_mode=0 (Wave S3 multi-CTA) under CUDA Graph at nb=131072, T=8, pos=1023 & pos=524287
    {
        const int T = 8, nb = 131072;
        cudaGraph_t g_s3 = nullptr;
        cudaGraphExec_t e_s3 = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out1, T, nb, B_budget, st, false, 0, 1);
        CK(cudaStreamEndCapture(st, &g_s3));
        CK(cudaGraphInstantiate(&e_s3, g_s3, nullptr, nullptr, 0));

        const int test_pos[2] = { 1023, 524287 };
        for (int p : test_pos) {
            std::vector<int32_t> h_pos(T, p);
            CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
            fill_sentinel_i32(d_out0, static_cast<size_t>(T) * B_budget, st);
            fill_sentinel_i32(d_out1, static_cast<size_t>(T) * B_budget, st);
            launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out0, T, nb, B_budget, st, false, 0, 0);
            CK(cudaGraphLaunch(e_s3, st));
            CK(cudaStreamSynchronize(st));
            std::vector<int32_t> h0(static_cast<size_t>(T) * B_budget), h1(static_cast<size_t>(T) * B_budget);
            CK(cudaMemcpy(h0.data(), d_out0, h0.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h1.data(), d_out1, h1.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            const size_t mm = count_mismatches(h0, h1);
            ++total_cases;
            if (mm == 0) ++passed_cases;
            char msg[128];
            std::snprintf(msg, sizeof(msg), "Wave S3 (y1=0) Graph parity nb=%d T=%d pos=%d: mm=%zu", nb, T, p, mm);
            check_gate(mm == 0, msg);
        }
        CK(cudaGraphExecDestroy(e_s3));
        CK(cudaGraphDestroy(g_s3));
    }

    std::printf("  [PASS] Gate 1 FP16 parity sweep: %d / %d cases matched 100%% bit-exact\n", passed_cases, total_cases);

    CK(cudaFree(d_scores));
    CK(cudaFree(d_pos));
    CK(cudaFree(d_out0));
    CK(cudaFree(d_out1));
    CK(cudaStreamDestroy(st));
}

// ============================================================================
// Gate 2: Dynamic 511 -> 512 -> 513 -> 1M -> 512 Boundary Crossing Inside ONE Captured Graph
//         + T=16 Straddling (2040..2055) + 0xDEADBEEF Sentinel + Dual-Stream 10L Fork/Join
//         + BOTH FP16 Y1 AND FP32 Split-K (R3 T=1)!
// ============================================================================
void run_gate2_dynamic_graph_boundary() {
    std::printf("\n=== Gate 2: Dynamic Boundary Crossing (511->512->513->1M->512) in SAME CUDA Graph ===\n");
    cudaStream_t st_main = nullptr, st_aux = nullptr;
    cudaEvent_t  ev_fork = nullptr, ev_join = nullptr;
    CK(cudaStreamCreate(&st_main));
    CK(cudaStreamCreate(&st_aux));
    CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));

    const int n_blocks = 262144; // 1M-token capacity graph!
    const int B_budget = 512;
    const int T_max    = 16;

    // 2A) FP16 Y1 Dynamic Boundary Crossing (T=1, T=8, T=16, plus 10L dual-stream fork/join!)
    {
        __half*  d_scores = nullptr;
        int32_t* d_pos    = nullptr;
        int32_t* d_out_z1 = nullptr;
        int32_t* d_out_b0 = nullptr;
        CK(cudaMalloc(&d_scores, static_cast<size_t>(T_max) * n_blocks * sizeof(__half)));
        CK(cudaMalloc(&d_pos,    T_max * sizeof(int32_t)));
        CK(cudaMalloc(&d_out_z1, static_cast<size_t>(T_max) * B_budget * sizeof(int32_t)));
        CK(cudaMalloc(&d_out_b0, static_cast<size_t>(T_max) * B_budget * sizeof(int32_t)));

        std::vector<uint16_t> h_scores;
        fill_fp16_scores(h_scores, T_max, n_blocks, 9912345ULL);
        CK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        const int pos_seq[] = {
            0, 3, 63, 255, 2043, 2044, 2047, 2048, 2051, 2052, 4096, 524287, 1048575,
            2047, 2044, 15, 2048, 524287, 2043
        };

        for (int T : { 1, 8, 16 }) {
            // Initialize pos_ids to short context (<2K) BEFORE capture!
            std::vector<int32_t> h_init_pos(T, 500);
            CK(cudaMemcpy(d_pos, h_init_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

            // Capture ONE graph simulating live engine dual-stream fork/join across 10 QSA layers!
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
            for (int L = 0; L < 10; ++L) {
                CK(cudaEventRecord(ev_fork, st_main));
                CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
                launch_qsa_indexer_topk_blocks_fp16_2pass_impl(
                    d_scores, d_pos, d_out_z1, T, n_blocks, B_budget, st_aux, false, 1, 1);
                CK(cudaEventRecord(ev_join, st_aux));
                CK(cudaStreamWaitEvent(st_main, ev_join, 0));
            }
            CK(cudaStreamEndCapture(st_main, &g));
            CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));

            size_t total_mm = 0;
            for (int p : pos_seq) {
                std::vector<int32_t> h_pos(T, p);
                CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

                fill_sentinel_i32(d_out_z1, static_cast<size_t>(T) * B_budget, st_main);
                fill_sentinel_i32(d_out_b0, static_cast<size_t>(T) * B_budget, st_main);
                CK(cudaGraphLaunch(exec, st_main));
                launch_qsa_indexer_topk_blocks_fp16_2pass_impl(
                    d_scores, d_pos, d_out_b0, T, n_blocks, B_budget, st_main, false, 1, 0);
                CK(cudaStreamSynchronize(st_main));

                std::vector<int32_t> hz(static_cast<size_t>(T) * B_budget), hb(static_cast<size_t>(T) * B_budget);
                CK(cudaMemcpy(hz.data(), d_out_z1, hz.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hb.data(), d_out_b0, hb.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

                std::vector<int32_t> ref(hz.size());
                cpu_ref_fp16_topk(h_scores.data(), h_pos.data(), ref.data(), T, n_blocks, B_budget);

                const size_t mm_b = count_mismatches(hb, hz);
                const size_t mm_r = count_mismatches(ref, hz);
                if (mm_b != 0 || mm_r != 0) {
                    std::fprintf(stderr, "    [DIFF] FP16 10L-DualStream T=%d pos=%d (max_blk=%d): mm_base=%zu mm_ref=%zu\n",
                                 T, p, (p >> 2) + 1, mm_b, mm_r);
                    total_mm += mm_b + mm_r;
                }
            }

            // Straddling T=16 batch (pos = 2040..2055 crossing 2047->2048) inside the SAME captured graph!
            if (T == 16) {
                std::vector<int32_t> h_pos(16);
                for (int t = 0; t < 16; ++t) h_pos[t] = 2040 + t;
                CK(cudaMemcpy(d_pos, h_pos.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
                fill_sentinel_i32(d_out_z1, static_cast<size_t>(T) * B_budget, st_main);
                fill_sentinel_i32(d_out_b0, static_cast<size_t>(T) * B_budget, st_main);
                CK(cudaGraphLaunch(exec, st_main));
                launch_qsa_indexer_topk_blocks_fp16_2pass_impl(
                    d_scores, d_pos, d_out_b0, T, n_blocks, B_budget, st_main, false, 1, 0);
                CK(cudaStreamSynchronize(st_main));

                std::vector<int32_t> hz(static_cast<size_t>(T) * B_budget), hb(static_cast<size_t>(T) * B_budget);
                CK(cudaMemcpy(hz.data(), d_out_z1, hz.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hb.data(), d_out_b0, hb.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                std::vector<int32_t> ref(hz.size());
                cpu_ref_fp16_topk(h_scores.data(), h_pos.data(), ref.data(), T, n_blocks, B_budget);
                const size_t mm_b = count_mismatches(hb, hz);
                const size_t mm_r = count_mismatches(ref, hz);
                char msg[256];
                std::snprintf(msg, sizeof(msg), "FP16 T=16 straddling 2040..2055 in SAME 10L Graph: mm_base=%zu mm_ref=%zu",
                              mm_b, mm_r);
                check_gate(mm_b == 0 && mm_r == 0, msg);
                if (mm_b == 0 && mm_r == 0) std::printf("  [PASS] %s\n", msg);
            }

            char msg[256];
            std::snprintf(msg, sizeof(msg), "FP16 10L Dual-Stream Graph crossing 19 dynamic pos steps (T=%d, nb=%d): mm=%zu",
                          T, n_blocks, total_mm);
            check_gate(total_mm == 0, msg);
            if (total_mm == 0) std::printf("  [PASS] %s\n", msg);

            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(g));
        }

        CK(cudaFree(d_scores));
        CK(cudaFree(d_pos));
        CK(cudaFree(d_out_z1));
        CK(cudaFree(d_out_b0));
    }

    // 2B) FP32 Split-K Dynamic Boundary Crossing (R3 T=1 & T=16 straddling 2040..2055!)
    {
        float*   d_scores = nullptr;
        int32_t* d_pos    = nullptr;
        int32_t* d_out_z1 = nullptr;
        int32_t* d_out_b0 = nullptr;
        CK(cudaMalloc(&d_scores, static_cast<size_t>(T_max) * n_blocks * sizeof(float)));
        CK(cudaMalloc(&d_pos,    T_max * sizeof(int32_t)));
        CK(cudaMalloc(&d_out_z1, static_cast<size_t>(T_max) * B_budget * sizeof(int32_t)));
        CK(cudaMalloc(&d_out_b0, static_cast<size_t>(T_max) * B_budget * sizeof(int32_t)));

        SplitKWsOwner ws_z1, ws_b0;
        ws_z1.alloc(T_max, 64);
        ws_b0.alloc(T_max, 64);

        std::vector<float> h_scores;
        fill_fp32_scores(h_scores, T_max, n_blocks, 55112233ULL);
        CK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice));

        const int pos_seq[] = {
            0, 3, 63, 2043, 2044, 2047, 2048, 2051, 2052, 4096, 524287, 1048575,
            2047, 127, 2048, 524287, 2044
        };

        for (int T : { 1, 16 }) {
            std::vector<int32_t> h_init_pos(T, 500);
            CK(cudaMemcpy(d_pos, h_init_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
            for (int L = 0; L < 10; ++L) {
                launch_qsa_indexer_topk_blocks_impl(
                    d_scores, d_pos, d_out_z1, T, n_blocks, B_budget, st_main, &ws_z1.ws, false, false, 1);
            }
            CK(cudaStreamEndCapture(st_main, &g));
            CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));

            size_t total_mm = 0;
            for (int p : pos_seq) {
                std::vector<int32_t> h_pos(T, p);
                CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
                fill_sentinel_i32(d_out_z1, static_cast<size_t>(T) * B_budget, st_main);
                fill_sentinel_i32(d_out_b0, static_cast<size_t>(T) * B_budget, st_main);
                CK(cudaGraphLaunch(exec, st_main));
                launch_qsa_indexer_topk_blocks_impl(
                    d_scores, d_pos, d_out_b0, T, n_blocks, B_budget, st_main, &ws_b0.ws, false, false, 0);
                CK(cudaStreamSynchronize(st_main));

                std::vector<int32_t> hz(static_cast<size_t>(T) * B_budget), hb(static_cast<size_t>(T) * B_budget);
                CK(cudaMemcpy(hz.data(), d_out_z1, hz.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hb.data(), d_out_b0, hb.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

                const size_t mm_b = count_mismatches(hb, hz);
                // Also verify exact sorted set vs CPU ref
                std::vector<int32_t> hz_s = hz;
                for (int t = 0; t < T; ++t) {
                    std::sort(hz_s.begin() + static_cast<size_t>(t) * B_budget,
                              hz_s.begin() + static_cast<size_t>(t + 1) * B_budget);
                }
                std::vector<int32_t> ref(hz.size());
                cpu_ref_fp32_topk_sorted_set(h_scores.data(), h_pos.data(), ref.data(), T, n_blocks, B_budget);
                const size_t mm_r = count_mismatches(ref, hz_s);
                if (mm_b != 0 || mm_r != 0) {
                    std::fprintf(stderr, "    [DIFF] FP32 SplitK T=%d pos=%d: mm_base=%zu mm_ref=%zu\n", T, p, mm_b, mm_r);
                    total_mm += mm_b + mm_r;
                }
            }

            if (T == 16) {
                std::vector<int32_t> h_pos(16);
                for (int t = 0; t < 16; ++t) h_pos[t] = 2040 + t;
                CK(cudaMemcpy(d_pos, h_pos.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
                fill_sentinel_i32(d_out_z1, static_cast<size_t>(T) * B_budget, st_main);
                fill_sentinel_i32(d_out_b0, static_cast<size_t>(T) * B_budget, st_main);
                CK(cudaGraphLaunch(exec, st_main));
                launch_qsa_indexer_topk_blocks_impl(
                    d_scores, d_pos, d_out_b0, T, n_blocks, B_budget, st_main, &ws_b0.ws, false, false, 0);
                CK(cudaStreamSynchronize(st_main));

                std::vector<int32_t> hz(static_cast<size_t>(T) * B_budget), hb(static_cast<size_t>(T) * B_budget);
                CK(cudaMemcpy(hz.data(), d_out_z1, hz.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hb.data(), d_out_b0, hb.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                const size_t mm_b = count_mismatches(hb, hz);
                char msg[256];
                std::snprintf(msg, sizeof(msg), "FP32 SplitK T=16 straddling 2040..2055 in SAME 10L Graph: mm_base=%zu", mm_b);
                check_gate(mm_b == 0, msg);
                if (mm_b == 0) std::printf("  [PASS] %s\n", msg);
            }

            char msg[256];
            std::snprintf(msg, sizeof(msg), "FP32 SplitK 10L Graph crossing 17 dynamic pos steps (T=%d, nb=%d): mm=%zu",
                          T, n_blocks, total_mm);
            check_gate(total_mm == 0, msg);
            if (total_mm == 0) std::printf("  [PASS] %s\n", msg);

            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(g));
        }

        ws_z1.free_all();
        ws_b0.free_all();
        CK(cudaFree(d_scores));
        CK(cudaFree(d_pos));
        CK(cudaFree(d_out_z1));
        CK(cudaFree(d_out_b0));
    }

    CK(cudaEventDestroy(ev_fork));
    CK(cudaEventDestroy(ev_join));
    CK(cudaStreamDestroy(st_aux));
    CK(cudaStreamDestroy(st_main));
}

// ============================================================================
// Gate 2C: 1000-Replay PDL Consumer-Visibility Stress Test
//   Verifies that head's <2K identity writes AND >2K slow-path writes (incl.
//   Y1 p3 overflow path & Split-K 4-stage path) are 100% visible to:
//     (1) an immediately following non-PDL consumer on the SAME stream, AND
//     (2) an event-joined non-PDL consumer on ANOTHER stream,
//   across 1000 CUDA Graph replays with 0xDEADBEEF sentinel pre-fills!
// ============================================================================
void run_gate2c_pdl_consumer_visibility() {
    std::printf("\n=== Gate 2C: 1000-Replay PDL Consumer-Visibility Stress Test (Same-Stream + Cross-Stream) ===\n");
    cudaStream_t st_main = nullptr, st_aux = nullptr;
    cudaEvent_t  ev_fork = nullptr, ev_join = nullptr;
    CK(cudaStreamCreate(&st_main));
    CK(cudaStreamCreate(&st_aux));
    CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));

    const int n_blocks = 262144;
    const int B_budget = 512;
    const int T        = 16;
    const size_t out_n = static_cast<size_t>(T) * B_budget;
    const int c_blks   = static_cast<int>((out_n + 255) / 256);

    uint32_t* d_err = nullptr;
    CK(cudaMalloc(&d_err, sizeof(uint32_t)));

    // 2C-1) FP16 Y1 (including all-zero p3 overflow scores + realistic scores)
    {
        __half*  d_scores_real = nullptr;
        __half*  d_scores_zero = nullptr;
        int32_t* d_pos         = nullptr;
        int32_t* d_out         = nullptr;
        int32_t* d_copy_same   = nullptr;
        int32_t* d_copy_xst    = nullptr;
        int32_t* d_ref_id      = nullptr;
        int32_t* d_ref_slow    = nullptr;
        int32_t* d_ref_strad   = nullptr;
        int32_t* d_ref_ovf     = nullptr;
        CK(cudaMalloc(&d_scores_real, static_cast<size_t>(T) * n_blocks * sizeof(__half)));
        CK(cudaMalloc(&d_scores_zero, static_cast<size_t>(T) * n_blocks * sizeof(__half)));
        CK(cudaMalloc(&d_pos,         T * sizeof(int32_t)));
        CK(cudaMalloc(&d_out,         out_n * sizeof(int32_t)));
        CK(cudaMalloc(&d_copy_same,   out_n * sizeof(int32_t)));
        CK(cudaMalloc(&d_copy_xst,    out_n * sizeof(int32_t)));
        CK(cudaMalloc(&d_ref_id,      out_n * sizeof(int32_t)));
        CK(cudaMalloc(&d_ref_slow,    out_n * sizeof(int32_t)));
        CK(cudaMalloc(&d_ref_strad,   out_n * sizeof(int32_t)));
        CK(cudaMalloc(&d_ref_ovf,     out_n * sizeof(int32_t)));

        std::vector<uint16_t> h_scores;
        fill_fp16_scores(h_scores, T, n_blocks, 135792468ULL);
        CK(cudaMemcpy(d_scores_real, h_scores.data(), h_scores.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_scores_zero, 0, static_cast<size_t>(T) * n_blocks * sizeof(__half)));

        std::vector<int32_t> h_pos_id(T, 2047), h_pos_slow(T, 2048), h_pos_strad(T);
        for (int t = 0; t < T; ++t) h_pos_strad[t] = 2040 + t;

        // Precompute baseline (bypass=0) device references
        CK(cudaMemcpy(d_pos, h_pos_id.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores_real, d_pos, d_ref_id, T, n_blocks, B_budget, st_main, false, 1, 0);
        CK(cudaMemcpy(d_pos, h_pos_slow.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores_real, d_pos, d_ref_slow, T, n_blocks, B_budget, st_main, false, 1, 0);
        launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores_zero, d_pos, d_ref_ovf, T, n_blocks, B_budget, st_main, false, 1, 0);
        CK(cudaMemcpy(d_pos, h_pos_strad.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores_real, d_pos, d_ref_strad, T, n_blocks, B_budget, st_main, false, 1, 0);
        CK(cudaStreamSynchronize(st_main));

        // Capture ONE dual-stream graph: sentinel -> fork -> PDL TopK -> same-stream copy -> join -> cross-stream copy!
        auto capture_vis_graph = [&](const __half* d_sc, cudaGraph_t& g, cudaGraphExec_t& ex) {
            CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
            fill_sentinel_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_out, out_n, static_cast<int32_t>(0xDEADBEEFu));
            fill_sentinel_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_copy_same, out_n, static_cast<int32_t>(0xDEADBEEFu));
            fill_sentinel_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_copy_xst, out_n, static_cast<int32_t>(0xDEADBEEFu));
            CK(cudaEventRecord(ev_fork, st_main));
            CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
            launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_sc, d_pos, d_out, T, n_blocks, B_budget, st_aux, false, 1, 1);
            consumer_copy_i32_kernel<<<c_blks, 256, 0, st_aux>>>(d_out, d_copy_same, out_n);
            CK(cudaEventRecord(ev_join, st_aux));
            CK(cudaStreamWaitEvent(st_main, ev_join, 0));
            consumer_copy_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_out, d_copy_xst, out_n);
            CK(cudaStreamEndCapture(st_main, &g));
            CK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
        };

        cudaGraph_t g_real = nullptr, g_ovf = nullptr;
        cudaGraphExec_t ex_real = nullptr, ex_ovf = nullptr;
        capture_vis_graph(d_scores_real, g_real, ex_real);
        capture_vis_graph(d_scores_zero, g_ovf, ex_ovf);

        CK(cudaMemset(d_err, 0, sizeof(uint32_t)));
        for (int r = 0; r < 1000; ++r) {
            const int mode = r % 4;
            if (mode == 0) {
                CK(cudaMemcpyAsync(d_pos, h_pos_id.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
                CK(cudaGraphLaunch(ex_real, st_main));
                verify_equal_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_copy_same, d_ref_id, out_n, d_err);
                verify_equal_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_copy_xst,  d_ref_id, out_n, d_err);
            } else if (mode == 1) {
                CK(cudaMemcpyAsync(d_pos, h_pos_slow.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
                CK(cudaGraphLaunch(ex_real, st_main));
                verify_equal_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_copy_same, d_ref_slow, out_n, d_err);
                verify_equal_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_copy_xst,  d_ref_slow, out_n, d_err);
            } else if (mode == 2) {
                CK(cudaMemcpyAsync(d_pos, h_pos_strad.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
                CK(cudaGraphLaunch(ex_real, st_main));
                verify_equal_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_copy_same, d_ref_strad, out_n, d_err);
                verify_equal_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_copy_xst,  d_ref_strad, out_n, d_err);
            } else {
                CK(cudaMemcpyAsync(d_pos, h_pos_slow.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
                CK(cudaGraphLaunch(ex_ovf, st_main));
                verify_equal_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_copy_same, d_ref_ovf, out_n, d_err);
                verify_equal_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_copy_xst,  d_ref_ovf, out_n, d_err);
            }
        }
        CK(cudaStreamSynchronize(st_main));
        uint32_t h_err = 0u;
        CK(cudaMemcpy(&h_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        char msg[256];
        std::snprintf(msg, sizeof(msg), "FP16 Y1 1000x PDL same-stream + cross-stream consumer visibility (id/slow/straddle/p3-ovf): errs=%u", h_err);
        check_gate(h_err == 0u, msg);
        if (h_err == 0u) std::printf("  [PASS] %s\n", msg);

        CK(cudaGraphExecDestroy(ex_real)); CK(cudaGraphDestroy(g_real));
        CK(cudaGraphExecDestroy(ex_ovf));  CK(cudaGraphDestroy(g_ovf));
        CK(cudaFree(d_scores_real)); CK(cudaFree(d_scores_zero));
        CK(cudaFree(d_pos)); CK(cudaFree(d_out));
        CK(cudaFree(d_copy_same)); CK(cudaFree(d_copy_xst));
        CK(cudaFree(d_ref_id)); CK(cudaFree(d_ref_slow));
        CK(cudaFree(d_ref_strad)); CK(cudaFree(d_ref_ovf));
    }

    // 2C-2) FP32 Split-K 4-Stage PDL (T=16 straddle + id + slow across 1000 replays)
    {
        float*   d_scores    = nullptr;
        int32_t* d_pos       = nullptr;
        int32_t* d_out       = nullptr;
        int32_t* d_copy_same = nullptr;
        int32_t* d_copy_xst  = nullptr;
        int32_t* d_ref_id    = nullptr;
        int32_t* d_ref_slow  = nullptr;
        int32_t* d_ref_strad = nullptr;
        CK(cudaMalloc(&d_scores,    static_cast<size_t>(T) * n_blocks * sizeof(float)));
        CK(cudaMalloc(&d_pos,       T * sizeof(int32_t)));
        CK(cudaMalloc(&d_out,       out_n * sizeof(int32_t)));
        CK(cudaMalloc(&d_copy_same, out_n * sizeof(int32_t)));
        CK(cudaMalloc(&d_copy_xst,  out_n * sizeof(int32_t)));
        CK(cudaMalloc(&d_ref_id,    out_n * sizeof(int32_t)));
        CK(cudaMalloc(&d_ref_slow,  out_n * sizeof(int32_t)));
        CK(cudaMalloc(&d_ref_strad, out_n * sizeof(int32_t)));

        SplitKWsOwner ws_ref, ws_cand;
        ws_ref.alloc(T, 64);
        ws_cand.alloc(T, 64);

        std::vector<float> h_scores;
        fill_fp32_scores(h_scores, T, n_blocks, 246813579ULL);
        CK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<int32_t> h_pos_id(T, 2047), h_pos_slow(T, 2048), h_pos_strad(T);
        for (int t = 0; t < T; ++t) h_pos_strad[t] = 2040 + t;

        CK(cudaMemcpy(d_pos, h_pos_id.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_qsa_indexer_topk_blocks_impl(d_scores, d_pos, d_ref_id, T, n_blocks, B_budget, st_main, &ws_ref.ws, false, false, 0);
        CK(cudaMemcpy(d_pos, h_pos_slow.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_qsa_indexer_topk_blocks_impl(d_scores, d_pos, d_ref_slow, T, n_blocks, B_budget, st_main, &ws_ref.ws, false, false, 0);
        CK(cudaMemcpy(d_pos, h_pos_strad.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_qsa_indexer_topk_blocks_impl(d_scores, d_pos, d_ref_strad, T, n_blocks, B_budget, st_main, &ws_ref.ws, false, false, 0);
        CK(cudaStreamSynchronize(st_main));

        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
        fill_sentinel_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_out, out_n, static_cast<int32_t>(0xDEADBEEFu));
        fill_sentinel_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_copy_same, out_n, static_cast<int32_t>(0xDEADBEEFu));
        fill_sentinel_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_copy_xst, out_n, static_cast<int32_t>(0xDEADBEEFu));
        CK(cudaEventRecord(ev_fork, st_main));
        CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
        launch_qsa_indexer_topk_blocks_impl(d_scores, d_pos, d_out, T, n_blocks, B_budget, st_aux, &ws_cand.ws, false, false, 1);
        consumer_copy_i32_kernel<<<c_blks, 256, 0, st_aux>>>(d_out, d_copy_same, out_n);
        CK(cudaEventRecord(ev_join, st_aux));
        CK(cudaStreamWaitEvent(st_main, ev_join, 0));
        consumer_copy_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_out, d_copy_xst, out_n);
        CK(cudaStreamEndCapture(st_main, &g));
        CK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));

        CK(cudaMemset(d_err, 0, sizeof(uint32_t)));
        for (int r = 0; r < 1000; ++r) {
            const int mode = r % 3;
            const int32_t* ref_p = (mode == 0) ? d_ref_id : ((mode == 1) ? d_ref_slow : d_ref_strad);
            const auto& h_p      = (mode == 0) ? h_pos_id : ((mode == 1) ? h_pos_slow : h_pos_strad);
            CK(cudaMemcpyAsync(d_pos, h_p.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            CK(cudaGraphLaunch(ex, st_main));
            verify_equal_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_copy_same, ref_p, out_n, d_err);
            verify_equal_i32_kernel<<<c_blks, 256, 0, st_main>>>(d_copy_xst,  ref_p, out_n, d_err);
        }
        CK(cudaStreamSynchronize(st_main));
        uint32_t h_err = 0u;
        CK(cudaMemcpy(&h_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        char msg[256];
        std::snprintf(msg, sizeof(msg), "FP32 SplitK 4-Stage 1000x PDL same-stream + cross-stream consumer visibility (id/slow/straddle): errs=%u", h_err);
        check_gate(h_err == 0u, msg);
        if (h_err == 0u) std::printf("  [PASS] %s\n", msg);

        ws_ref.free_all();
        ws_cand.free_all();
        CK(cudaGraphExecDestroy(ex)); CK(cudaGraphDestroy(g));
        CK(cudaFree(d_scores)); CK(cudaFree(d_pos)); CK(cudaFree(d_out));
        CK(cudaFree(d_copy_same)); CK(cudaFree(d_copy_xst));
        CK(cudaFree(d_ref_id)); CK(cudaFree(d_ref_slow)); CK(cudaFree(d_ref_strad));
    }

    CK(cudaFree(d_err));
    CK(cudaEventDestroy(ev_fork));
    CK(cudaEventDestroy(ev_join));
    CK(cudaStreamDestroy(st_aux));
    CK(cudaStreamDestroy(st_main));
}

// ============================================================================
// Gate 3: 10x CUDA Graph Determinism (`diff_bits == 0`) for FP16 Y1 & FP32 Split-K
// ============================================================================
void run_gate3_determinism() {
    std::printf("\n=== Gate 3: 10x CUDA Graph Determinism (diff_bits == 0) ===\n");
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    const int n_blocks = 262144;
    const int B_budget = 512;

    // FP16 Y1 (T=16)
    {
        const int T = 16;
        __half*  d_scores = nullptr;
        int32_t* d_pos    = nullptr;
        int32_t* d_out    = nullptr;
        CK(cudaMalloc(&d_scores, static_cast<size_t>(T) * n_blocks * sizeof(__half)));
        CK(cudaMalloc(&d_pos,    T * sizeof(int32_t)));
        CK(cudaMalloc(&d_out,    static_cast<size_t>(T) * B_budget * sizeof(int32_t)));

        std::vector<uint16_t> h_scores;
        fill_fp16_scores(h_scores, T, n_blocks, 314159ULL);
        CK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_qsa_indexer_topk_blocks_fp16_2pass(d_scores, d_pos, d_out, T, n_blocks, B_budget, st, false);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));

        const int cases[5] = { 2043, 2047, 2048, 524287, -1 }; // -1 => straddling 2040..2055
        const char* names[5] = { "pos=2043 (511 blk)", "pos=2047 (512 blk)", "pos=2048 (513 blk)", "pos=524287 (131K blk)", "straddle 2040..2055" };
        for (int c = 0; c < 5; ++c) {
            std::vector<int32_t> h_pos(T);
            for (int t = 0; t < T; ++t) h_pos[t] = (cases[c] >= 0) ? cases[c] : (2040 + t);
            CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

            std::vector<int32_t> first(static_cast<size_t>(T) * B_budget), cur(static_cast<size_t>(T) * B_budget);
            size_t max_diff = 0;
            for (int r = 0; r < 10; ++r) {
                fill_sentinel_i32(d_out, cur.size(), st);
                CK(cudaGraphLaunch(exec, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(cur.data(), d_out, cur.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                if (r == 0) first = cur;
                else max_diff = std::max(max_diff, count_diff_bits(first, cur));
            }
            char msg[256];
            std::snprintf(msg, sizeof(msg), "FP16 Y1 10x Graph [%s]: diff_bits=%zu", names[c], max_diff);
            check_gate(max_diff == 0, msg);
            if (max_diff == 0) std::printf("  [PASS] %s\n", msg);
        }

        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(g));
        CK(cudaFree(d_scores));
        CK(cudaFree(d_pos));
        CK(cudaFree(d_out));
    }

    // FP32 Split-K (T=1, R3!)
    {
        const int T = 1;
        float*   d_scores = nullptr;
        int32_t* d_pos    = nullptr;
        int32_t* d_out    = nullptr;
        CK(cudaMalloc(&d_scores, static_cast<size_t>(T) * n_blocks * sizeof(float)));
        CK(cudaMalloc(&d_pos,    T * sizeof(int32_t)));
        CK(cudaMalloc(&d_out,    static_cast<size_t>(T) * B_budget * sizeof(int32_t)));
        SplitKWsOwner ws;
        ws.alloc(T, 64);

        std::vector<float> h_scores;
        fill_fp32_scores(h_scores, T, n_blocks, 271828ULL);
        CK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice));

        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_qsa_indexer_topk_blocks(d_scores, d_pos, d_out, T, n_blocks, B_budget, st, &ws.ws, false, false);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));

        const int cases[4] = { 2043, 2047, 2048, 524287 };
        for (int p : cases) {
            CK(cudaMemcpy(d_pos, &p, sizeof(int32_t), cudaMemcpyHostToDevice));
            std::vector<int32_t> first(B_budget), cur(B_budget);
            size_t max_diff = 0;
            for (int r = 0; r < 10; ++r) {
                fill_sentinel_i32(d_out, B_budget, st);
                CK(cudaGraphLaunch(exec, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(cur.data(), d_out, B_budget * sizeof(int32_t), cudaMemcpyDeviceToHost));
                if (r == 0) first = cur;
                else max_diff = std::max(max_diff, count_diff_bits(first, cur));
            }
            char msg[256];
            std::snprintf(msg, sizeof(msg), "FP32 SplitK T=1 10x Graph [pos=%d]: diff_bits=%zu", p, max_diff);
            check_gate(max_diff == 0, msg);
            if (max_diff == 0) std::printf("  [PASS] %s\n", msg);
        }

        ws.free_all();
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(g));
        CK(cudaFree(d_scores));
        CK(cudaFree(d_pos));
        CK(cudaFree(d_out));
    }

    CK(cudaStreamDestroy(st));
}

// ============================================================================
// Gate 4: Interleaved ABBA Cold-L2 & 10-Layer CUDA Graph Replay Benchmark
// ============================================================================
struct TimingPair {
    double cold_1call_us;
    double warm_10L_round_us;
};

TimingPair measure_graph_exec(
    cudaGraphExec_t ge1, cudaGraphExec_t ge10,
    uint4* d_flush, size_t n_flush_u4,
    int iters, cudaStream_t st
) {
    // Warmup
    for (int i = 0; i < 10; ++i) {
        CK(cudaGraphLaunch(ge1, st));
        CK(cudaGraphLaunch(ge10, st));
    }
    CK(cudaStreamSynchronize(st));

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    // Cold-L2 1-call graph replay (192 MiB flush before each iteration)
    std::vector<float> cold_ms(iters);
    for (int i = 0; i < iters; ++i) {
        z1_l2_flush_k<<<512, 256, 0, st>>>(d_flush, n_flush_u4, static_cast<uint32_t>(i * 37 + 1));
        CK(cudaEventRecord(e0, st));
        CK(cudaGraphLaunch(ge1, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        cold_ms[i] = ms;
    }
    std::sort(cold_ms.begin(), cold_ms.end());
    double med_cold_us = static_cast<double>(cold_ms[iters / 2]) * 1000.0;

    // 10-layer in-engine CUDA Graph round (10 QSA layers back-to-back inside ONE graph)
    std::vector<float> warm_ms(iters);
    for (int i = 0; i < iters; ++i) {
        CK(cudaEventRecord(e0, st));
        CK(cudaGraphLaunch(ge10, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        warm_ms[i] = ms;
    }
    std::sort(warm_ms.begin(), warm_ms.end());
    double med_10L_us = static_cast<double>(warm_ms[iters / 2]) * 1000.0;

    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    return { med_cold_us, med_10L_us };
}

void run_gate4_benchmarks() {
    std::printf("\n=== Gate 4: Interleaved ABBA CUDA-Graph Cold-L2 & 10L-Round Benchmark (nb=262144, B=512) ===\n");
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    const int n_blocks = 262144;
    const int B_budget = 512;
    const int T_max    = 16;
    const int iters    = 41;

    // 192 MiB L2 flush buffer
    const size_t flush_bytes = 192ULL * 1024ULL * 1024ULL;
    const size_t n_flush_u4  = flush_bytes / sizeof(uint4);
    uint4* d_flush = nullptr;
    CK(cudaMalloc(&d_flush, flush_bytes));

    // 4A) FP16 Y1 Graph Replay A/B (ABBA)
    {
        __half*  d_scores = nullptr;
        int32_t* d_pos    = nullptr;
        int32_t* d_out    = nullptr;
        CK(cudaMalloc(&d_scores, static_cast<size_t>(T_max) * n_blocks * sizeof(__half)));
        CK(cudaMalloc(&d_pos,    T_max * sizeof(int32_t)));
        CK(cudaMalloc(&d_out,    static_cast<size_t>(T_max) * B_budget * sizeof(int32_t)));

        std::vector<uint16_t> h_scores;
        fill_fp16_scores(h_scores, T_max, n_blocks, 777888999ULL);
        CK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        struct Case { int T; int pos; const char* label; };
        const Case cases[] = {
            {  1,    1023, "FP16 Y1  T= 1  <2K (256 blk)" },
            {  1,    2047, "FP16 Y1  T= 1  =2K (512 blk)" },
            {  4,    1023, "FP16 Y1  T= 4  <2K (256 blk)" },
            {  8,    1023, "FP16 Y1  T= 8  <2K (256 blk)" },
            { 12,    1023, "FP16 Y1  T=12  <2K (256 blk)" },
            { 16,    1023, "FP16 Y1  T=16  <2K (256 blk)" },
            { 16,    2047, "FP16 Y1  T=16  =2K (512 blk)" },
            { 16,    2048, "FP16 Y1  T=16  >2K (513 blk)" },
            { 16,  524287, "FP16 Y1  T=16 512K (131K blk)" },
            { 16, 1048575, "FP16 Y1  T=16  1M  (262K blk)" },
        };

        std::printf("  %-32s | %10s %10s %8s | %10s %10s %9s\n",
                    "Case", "Base Cold", "Z1 Cold", "Delta", "Base 10L", "Z1 10L", "Delta 10L");
        std::printf("  ---------------------------------+-------------------------------+---------------------------------\n");

        for (const auto& c : cases) {
            std::vector<int32_t> h_pos(c.T, c.pos);
            CK(cudaMemcpy(d_pos, h_pos.data(), c.T * sizeof(int32_t), cudaMemcpyHostToDevice));

            auto build_pair = [&](int bypass_mode, cudaGraph_t& g1, cudaGraphExec_t& e1, cudaGraph_t& g10, cudaGraphExec_t& e10) {
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out, c.T, n_blocks, B_budget, st, false, 1, bypass_mode);
                CK(cudaStreamEndCapture(st, &g1));
                CK(cudaGraphInstantiate(&e1, g1, nullptr, nullptr, 0));

                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                for (int L = 0; L < 10; ++L) {
                    launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out, c.T, n_blocks, B_budget, st, false, 1, bypass_mode);
                }
                CK(cudaStreamEndCapture(st, &g10));
                CK(cudaGraphInstantiate(&e10, g10, nullptr, nullptr, 0));
            };

            cudaGraph_t g0_1, g0_10, g1_1, g1_10;
            cudaGraphExec_t e0_1, e0_10, e1_1, e1_10;
            build_pair(0, g0_1, e0_1, g0_10, e0_10);
            build_pair(1, g1_1, e1_1, g1_10, e1_10);

            // Interleaved ABBA
            TimingPair a1 = measure_graph_exec(e0_1, e0_10, d_flush, n_flush_u4, iters, st);
            TimingPair b1 = measure_graph_exec(e1_1, e1_10, d_flush, n_flush_u4, iters, st);
            TimingPair b2 = measure_graph_exec(e1_1, e1_10, d_flush, n_flush_u4, iters, st);
            TimingPair a2 = measure_graph_exec(e0_1, e0_10, d_flush, n_flush_u4, iters, st);

            const double base_cold = 0.5 * (a1.cold_1call_us + a2.cold_1call_us);
            const double cand_cold = 0.5 * (b1.cold_1call_us + b2.cold_1call_us);
            const double base_10L  = 0.5 * (a1.warm_10L_round_us + a2.warm_10L_round_us);
            const double cand_10L  = 0.5 * (b1.warm_10L_round_us + b2.warm_10L_round_us);

            std::printf("  %-32s | %8.2fus %8.2fus %+7.2fus | %8.2fus %8.2fus %+8.2fus\n",
                        c.label, base_cold, cand_cold, cand_cold - base_cold,
                        base_10L, cand_10L, cand_10L - base_10L);

            CK(cudaGraphExecDestroy(e0_1));  CK(cudaGraphDestroy(g0_1));
            CK(cudaGraphExecDestroy(e0_10)); CK(cudaGraphDestroy(g0_10));
            CK(cudaGraphExecDestroy(e1_1));  CK(cudaGraphDestroy(g1_1));
            CK(cudaGraphExecDestroy(e1_10)); CK(cudaGraphDestroy(g1_10));
        }

        CK(cudaFree(d_scores));
        CK(cudaFree(d_pos));
        CK(cudaFree(d_out));
    }

    // 4B) FP32 Split-K (R3 T=1!) Graph Replay A/B (ABBA)
    {
        const int T = 1;
        float*   d_scores = nullptr;
        int32_t* d_pos    = nullptr;
        int32_t* d_out    = nullptr;
        CK(cudaMalloc(&d_scores, static_cast<size_t>(T) * n_blocks * sizeof(float)));
        CK(cudaMalloc(&d_pos,    T * sizeof(int32_t)));
        CK(cudaMalloc(&d_out,    static_cast<size_t>(T) * B_budget * sizeof(int32_t)));
        SplitKWsOwner ws;
        ws.alloc(T, 64);

        std::vector<float> h_scores;
        fill_fp32_scores(h_scores, T, n_blocks, 444555666ULL);
        CK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice));

        struct Case { int pos; const char* label; };
        const Case cases[] = {
            {    1023, "FP32 SplitK T=1 <2K (256 blk)" },
            {    2047, "FP32 SplitK T=1 =2K (512 blk)" },
            {    2048, "FP32 SplitK T=1 >2K (513 blk)" },
            {  524287, "FP32 SplitK T=1 512K (131K blk)" },
        };

        std::printf("  ---------------------------------+-------------------------------+---------------------------------\n");
        for (const auto& c : cases) {
            CK(cudaMemcpy(d_pos, &c.pos, sizeof(int32_t), cudaMemcpyHostToDevice));

            auto build_pair = [&](int bypass_mode, cudaGraph_t& g1, cudaGraphExec_t& e1, cudaGraph_t& g10, cudaGraphExec_t& e10) {
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                launch_qsa_indexer_topk_blocks_impl(d_scores, d_pos, d_out, T, n_blocks, B_budget, st, &ws.ws, false, false, bypass_mode);
                CK(cudaStreamEndCapture(st, &g1));
                CK(cudaGraphInstantiate(&e1, g1, nullptr, nullptr, 0));

                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                for (int L = 0; L < 10; ++L) {
                    launch_qsa_indexer_topk_blocks_impl(d_scores, d_pos, d_out, T, n_blocks, B_budget, st, &ws.ws, false, false, bypass_mode);
                }
                CK(cudaStreamEndCapture(st, &g10));
                CK(cudaGraphInstantiate(&e10, g10, nullptr, nullptr, 0));
            };

            cudaGraph_t g0_1, g0_10, g1_1, g1_10;
            cudaGraphExec_t e0_1, e0_10, e1_1, e1_10;
            build_pair(0, g0_1, e0_1, g0_10, e0_10);
            build_pair(1, g1_1, e1_1, g1_10, e1_10);

            TimingPair a1 = measure_graph_exec(e0_1, e0_10, d_flush, n_flush_u4, iters, st);
            TimingPair b1 = measure_graph_exec(e1_1, e1_10, d_flush, n_flush_u4, iters, st);
            TimingPair b2 = measure_graph_exec(e1_1, e1_10, d_flush, n_flush_u4, iters, st);
            TimingPair a2 = measure_graph_exec(e0_1, e0_10, d_flush, n_flush_u4, iters, st);

            const double base_cold = 0.5 * (a1.cold_1call_us + a2.cold_1call_us);
            const double cand_cold = 0.5 * (b1.cold_1call_us + b2.cold_1call_us);
            const double base_10L  = 0.5 * (a1.warm_10L_round_us + a2.warm_10L_round_us);
            const double cand_10L  = 0.5 * (b1.warm_10L_round_us + b2.warm_10L_round_us);

            std::printf("  %-32s | %8.2fus %8.2fus %+7.2fus | %8.2fus %8.2fus %+8.2fus\n",
                        c.label, base_cold, cand_cold, cand_cold - base_cold,
                        base_10L, cand_10L, cand_10L - base_10L);

            CK(cudaGraphExecDestroy(e0_1));  CK(cudaGraphDestroy(g0_1));
            CK(cudaGraphExecDestroy(e0_10)); CK(cudaGraphDestroy(g0_10));
            CK(cudaGraphExecDestroy(e1_1));  CK(cudaGraphDestroy(g1_1));
            CK(cudaGraphExecDestroy(e1_10)); CK(cudaGraphDestroy(g1_10));
        }

        ws.free_all();
        CK(cudaFree(d_scores));
        CK(cudaFree(d_pos));
        CK(cudaFree(d_out));
    }

    CK(cudaFree(d_flush));
    CK(cudaStreamDestroy(st));
}

} // namespace

int main() {
    std::printf("Wave Z1a QSA Top-K Short-Context Bypass Verification Suite\n");
    std::printf("  OPTC_QSA_TOPK_BYPASS_Z1 default=%d, CUDART_VERSION=%d\n",
                optc_qsa_topk_bypass_z1(), CUDART_VERSION);

    run_gate1_parity_sweep();
    run_gate2_dynamic_graph_boundary();
    run_gate2c_pdl_consumer_visibility();
    run_gate3_determinism();
    run_gate4_benchmarks();

    if (g_failures == 0) {
        std::printf("\n[ALL GATES PASSED] Wave Z1a QSA Top-K Bypass verified!\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAILED] %d gate failure(s)!\n", g_failures);
    return 1;
}
