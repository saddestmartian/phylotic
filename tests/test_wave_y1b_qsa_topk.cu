// Wave Y1b Verification Gate & Paired Cold-L2 Benchmark Suite
//   Target: `launch_qsa_indexer_topk_blocks_fp16_2pass`
//     - Wave Y1b: 11-bit + 5-bit Multi-CTA 3-Stage Exact FP16 Top-K
//       (`qsa_topk_y1_p1_kernel` + `qsa_topk_y1_p2_kernel` + `qsa_topk_y1_p3_kernel`)
//     - Toggle: `OPTC_QSA_TOPK_Y1` (default ON = 1; = 0 restores Wave S3 baseline).
//
// Build (sm_120a, CUDA 13.x):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas -v ^
//     -Xcompiler "/EHsc /utf-8" -Iinclude -Ikernels ^
//     tests\test_wave_y1b_qsa_topk.cu -o build\test_wave_y1b.exe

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
    if (bits == 0x8000u) bits = 0x0000u; // canonicalize -0.0 == +0.0
    return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000u);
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

// Exact CPU canonical reference:
//   Selects top B_budget blocks in [0, max_blk) by sortable FP16 key descending,
//   breaking equal-key ties by strictly ascending block ID, then sorting selected IDs ascending.
void cpu_ref_topk_blocks(
    const uint16_t* scores_u16,
    const int32_t* pos_ids,
    int32_t* out_blocks,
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
        // Pack descending score key in upper 16 bits (inverted so ascending sort picks highest score),
        // and ascending block ID in lower 32 bits!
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

// Distribution generators for realistic & adversarial FP16 QSA indexer scores
enum class DistKind {
    RealisticQwen4,      // Heavy 0.0 + exponential/Zipf + clustered positive scores (causes 8-bit S3 overflow at 88K-1M!)
    NarrowUniformTail,   // Dense Gaussian/uniform in [1.0, 2.0) (many 8-bit collisions, 11-bit stays compact)
    HeavyCollision,      // Adversarial: 100K in same 11-bit bin, 10K in exact tie bin + strict winners above
    AllEqualZeroMix,     // Adversarial: all elements +0.0 / -0.0 (gt_hi = 0, gt_lo = 0, cnt_eq_lo = max_blk)
    ScatteredSliceTies,  // Adversarial: sparse ties in early slices + 10K ties in final slice (including tail)
    ExactHiBoundary,     // Adversarial: exact_hi == true (cnt_eq_hi == rem1)
    SparseSharpZipf,     // Sharp Zipf tail (both S3 and Y1b stay compact_ok == true -> tests zero regression)
};

void fill_scores_dist(
    std::vector<uint16_t>& buf, int T, int n_blocks, DistKind kind, uint64_t seed
) {
    buf.resize(static_cast<size_t>(T) * n_blocks);
    uint64_t rng = seed;
    for (int t = 0; t < T; ++t) {
        uint16_t* row = buf.data() + static_cast<size_t>(t) * n_blocks;
        if (kind == DistKind::RealisticQwen4) {
            // ReLU-summed INT8 indexer score distribution at long context:
            // ~30% exact 0.0, ~70% half-normal positive scores (scale ~2.5) -> scales naturally with n_blocks!
            for (int b = 0; b < n_blocks; ++b) {
                float u = rand_u01(rng);
                float v = 0.0f;
                if (u >= 0.30f) {
                    // Box-Muller half-normal with sigma=1.5 -> tail at 1M sits around [5.0, 7.5], dense in 8-bit bins!
                    float u1 = std::max(1e-6f, rand_u01(rng));
                    float u2 = rand_u01(rng);
                    float g  = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
                    v = std::fabs(g) * 1.5f;
                }
                row[b] = host_f32_to_f16_bits(v);
            }
        } else if (kind == DistKind::NarrowUniformTail) {
            for (int b = 0; b < n_blocks; ++b) {
                float v = 1.0f + 1.0f * rand_u01(rng);
                row[b] = host_f32_to_f16_bits(v);
            }
        } else if (kind == DistKind::HeavyCollision) {
            // 200 strict hi > t_hi winners, 150 strict lo > t_lo winners in t_hi, 10K exact ties, rest in same t_hi!
            const uint16_t k_hi_gt   = host_f32_to_f16_bits(8.0f);
            const uint16_t k_base    = host_f32_to_f16_bits(2.0f); // sortable 0xC000 -> hi11=1536, lo5=0
            const uint16_t k_tie     = static_cast<uint16_t>(k_base + 12u); // same hi11, lo5=12
            const uint16_t k_lo_gt   = static_cast<uint16_t>(k_base + 20u); // same hi11, lo5=20
            const uint16_t k_lo_lt   = static_cast<uint16_t>(k_base + 3u);  // same hi11, lo5=3
            for (int b = 0; b < n_blocks; ++b) {
                uint64_t r = splitmix64(rng) % 100000u;
                if (b < 200) {
                    row[b] = k_hi_gt;
                } else if (b % 997 == 17 && b < 150000) {
                    row[b] = k_lo_gt;
                } else if (r < 40000u) {
                    row[b] = k_tie;
                } else {
                    row[b] = k_lo_lt;
                }
            }
        } else if (kind == DistKind::AllEqualZeroMix) {
            for (int b = 0; b < n_blocks; ++b) {
                row[b] = ((splitmix64(rng) & 1u) ? 0x8000u : 0x0000u); // mix -0.0 and +0.0!
            }
        } else if (kind == DistKind::ScatteredSliceTies) {
            // Place 1 tie every 2048 blocks + flood last 12000 blocks (including tail!) with ties
            const uint16_t k_low  = host_f32_to_f16_bits(-4.0f);
            const uint16_t k_tie  = host_f32_to_f16_bits(1.5f);
            const uint16_t k_high = host_f32_to_f16_bits(4.0f);
            for (int b = 0; b < n_blocks; ++b) row[b] = k_low;
            for (int b = 0; b < std::min(100, n_blocks); ++b) row[b * 3 % n_blocks] = k_high;
            for (int b = 7; b < n_blocks; b += 2048) row[b] = k_tie;
            int start_flood = std::max(0, n_blocks - 12000);
            for (int b = start_flood; b < n_blocks; ++b) {
                if (row[b] == k_low) row[b] = k_tie;
            }
        } else if (kind == DistKind::ExactHiBoundary) {
            // Exactly 300 elements in high bucket + exactly 212 elements in second bucket -> cnt_eq_hi == rem1!
            const uint16_t k_a = host_f32_to_f16_bits(16.0f);
            const uint16_t k_b = host_f32_to_f16_bits(8.0f);
            const uint16_t k_c = host_f32_to_f16_bits(0.5f);
            for (int b = 0; b < n_blocks; ++b) row[b] = k_c;
            for (int i = 0; i < 300 && i < n_blocks; ++i) row[(i * 73 + 5) % n_blocks] = k_a;
            int placed = 0;
            for (int b = n_blocks - 1; b >= 0 && placed < 212; --b) {
                if (row[b] == k_c) { row[b] = k_b; ++placed; }
            }
        } else { // SparseSharpZipf
            for (int b = 0; b < n_blocks; ++b) {
                float u = rand_u01(rng);
                // Exponential decay across wide range [0.01, 200.0] -> sharp top-512 tail
                float v = -16.0f * std::log(std::max(1e-6f, 1.0f - u));
                row[b] = host_f32_to_f16_bits(v);
            }
        }
    }
}

// 192 MiB L2 flusher (> 2x RTX 5090 96 MiB L2)
__global__ void y1_l2_flush_k(uint4* buf, size_t n_u4, uint32_t salt) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        buf[i] = make_uint4(static_cast<uint32_t>(i) ^ salt, salt, static_cast<uint32_t>(i >> 32), salt + 1u);
    }
}

void run_exactness_case(
    const char* name,
    int T, int n_blocks, int B_budget,
    DistKind kind,
    int align_offset_elems,
    bool sort_asc,
    bool mixed_pos,
    uint64_t seed
) {
    std::vector<uint16_t> h_scores;
    fill_scores_dist(h_scores, T, n_blocks, kind, seed);

    std::vector<int32_t> h_pos(T);
    for (int t = 0; t < T; ++t) {
        if (mixed_pos) {
            if (t % 3 == 0) {
                h_pos[t] = (std::min(n_blocks, B_budget / 2) - 1) * 4; // max_blk <= B_budget!
            } else if (t % 3 == 1) {
                h_pos[t] = (std::max(1, n_blocks - 3) - 1) * 4;        // non-multiple-of-8 tail!
            } else {
                h_pos[t] = (n_blocks - 1) * 4;
            }
        } else {
            h_pos[t] = (n_blocks - 1) * 4;
        }
    }

    std::vector<int32_t> ref_out(static_cast<size_t>(T) * B_budget, -1);
    cpu_ref_topk_blocks(h_scores.data(), h_pos.data(), ref_out.data(), T, n_blocks, B_budget);

    const size_t total_elems = h_scores.size() + static_cast<size_t>(align_offset_elems);
    __half* d_scores_raw = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_out_s3 = nullptr;
    int32_t* d_out_y1 = nullptr;

    CK(cudaMalloc(&d_scores_raw, total_elems * sizeof(__half)));
    CK(cudaMalloc(&d_pos, T * sizeof(int32_t)));
    CK(cudaMalloc(&d_out_s3, ref_out.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_out_y1, ref_out.size() * sizeof(int32_t)));

    __half* d_scores = d_scores_raw + align_offset_elems;
    CK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_out_s3, 0xFF, ref_out.size() * sizeof(int32_t)));
    CK(cudaMemset(d_out_y1, 0xFF, ref_out.size() * sizeof(int32_t)));

    launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out_s3, T, n_blocks, B_budget, nullptr, sort_asc, 0);
    launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out_y1, T, n_blocks, B_budget, nullptr, sort_asc, 1);
    CK(cudaDeviceSynchronize());

    std::vector<int32_t> h_s3(ref_out.size()), h_y1(ref_out.size());
    CK(cudaMemcpy(h_s3.data(), d_out_s3, ref_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_y1.data(), d_out_y1, ref_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    const size_t mm_ref = count_mismatches(ref_out, h_y1);
    const size_t mm_s3  = count_mismatches(h_s3, h_y1);
    char msg[256];
    std::snprintf(msg, sizeof(msg), "%s (T=%d n_blk=%d B=%d off=%d asc=%d): mm_ref=%zu mm_s3=%zu",
                  name, T, n_blocks, B_budget, align_offset_elems, sort_asc ? 1 : 0, mm_ref, mm_s3);
    check_gate(mm_ref == 0 && mm_s3 == 0, msg);
    if (mm_ref == 0 && mm_s3 == 0) {
        std::printf("  [PASS] %s\n", msg);
    } else {
        for (size_t i = 0; i < ref_out.size(); ++i) {
            if (ref_out[i] != h_y1[i]) {
                std::fprintf(stderr, "    first diff idx=%zu (t=%zu slot=%zu): ref=%d s3=%d y1=%d\n",
                             i, i / B_budget, i % B_budget, ref_out[i], h_s3[i], h_y1[i]);
                break;
            }
        }
    }

    CK(cudaFree(d_scores_raw));
    CK(cudaFree(d_pos));
    CK(cudaFree(d_out_s3));
    CK(cudaFree(d_out_y1));
}

void run_cuda_graph_determinism_test(int T, int n_blocks, int B_budget) {
    std::printf("\n=== Gate 2: 10x CUDA Graph Determinism & Self-Reset (T=%d, n_blocks=%d, B=%d) ===\n",
                T, n_blocks, B_budget);
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    const size_t score_elems = static_cast<size_t>(T) * n_blocks;
    const size_t out_elems   = static_cast<size_t>(T) * B_budget;
    __half*  d_scores = nullptr;
    int32_t* d_pos    = nullptr;
    int32_t* d_out    = nullptr;
    CK(cudaMalloc(&d_scores, score_elems * sizeof(__half)));
    CK(cudaMalloc(&d_pos, T * sizeof(int32_t)));
    CK(cudaMalloc(&d_out, out_elems * sizeof(int32_t)));

    std::vector<int32_t> h_pos(T, (n_blocks - 1) * 4);
    CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Capture CUDA Graph using the public entrypoint (default OPTC_QSA_TOPK_Y1=1)
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_qsa_indexer_topk_blocks_fp16_2pass(d_scores, d_pos, d_out, T, n_blocks, B_budget, st, false);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Test 10x repeated launches on SAME input (diff_bits == 0) across BOTH compact & overflow inputs,
    // plus interleaved changing inputs to prove 100% self-resetting turnstiles/histograms!
    const DistKind kinds[4] = {
        DistKind::RealisticQwen4,
        DistKind::HeavyCollision,
        DistKind::AllEqualZeroMix,
        DistKind::ScatteredSliceTies
    };
    const char* k_names[4] = { "RealisticQwen4", "HeavyCollision", "AllEqualZeroMix", "ScatteredSliceTies" };

    for (int k = 0; k < 4; ++k) {
        std::vector<uint16_t> h_scores;
        fill_scores_dist(h_scores, T, n_blocks, kinds[k], 7777ULL + static_cast<uint64_t>(k) * 131ULL);
        std::vector<int32_t> ref(out_elems);
        cpu_ref_topk_blocks(h_scores.data(), h_pos.data(), ref.data(), T, n_blocks, B_budget);
        CK(cudaMemcpy(d_scores, h_scores.data(), score_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));

        std::vector<int32_t> first_run(out_elems), cur_run(out_elems);
        size_t max_diff_bits = 0;
        size_t max_mm_ref    = 0;
        for (int rep = 0; rep < 10; ++rep) {
            CK(cudaMemsetAsync(d_out, 0xFF, out_elems * sizeof(int32_t), st));
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(cur_run.data(), d_out, out_elems * sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (rep == 0) {
                first_run = cur_run;
            } else {
                max_diff_bits = std::max(max_diff_bits, count_diff_bits(first_run, cur_run));
            }
            max_mm_ref = std::max(max_mm_ref, count_mismatches(ref, cur_run));
        }
        char msg[256];
        std::snprintf(msg, sizeof(msg), "10x CUDA Graph [%s]: diff_bits=%zu mm_ref=%zu",
                      k_names[k], max_diff_bits, max_mm_ref);
        check_gate(max_diff_bits == 0 && max_mm_ref == 0, msg);
        if (max_diff_bits == 0 && max_mm_ref == 0) std::printf("  [PASS] %s\n", msg);
    }

    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaFree(d_scores));
    CK(cudaFree(d_pos));
    CK(cudaFree(d_out));
    CK(cudaStreamDestroy(st));
}

struct BenchResult {
    double us_call_cold;
    double us_call_warm;
};

BenchResult bench_one(
    const __half* d_scores, const int32_t* d_pos, int32_t* d_out,
    uint4* d_l2_flush, size_t n_flush_u4,
    int T, int n_blocks, int B_budget, int y1_mode, int iters, cudaStream_t st
) {
    // Capture 1-call graph for Cold-L2 and 11-call-in-1-graph for in-engine Warm-L2 11L round!
    cudaGraph_t g1 = nullptr, g11 = nullptr;
    cudaGraphExec_t ge1 = nullptr, ge11 = nullptr;

    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out, T, n_blocks, B_budget, st, false, y1_mode);
    CK(cudaStreamEndCapture(st, &g1));
    CK(cudaGraphInstantiate(&ge1, g1, nullptr, nullptr, 0));

    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int L = 0; L < 11; ++L) {
        launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out, T, n_blocks, B_budget, st, false, y1_mode);
    }
    CK(cudaStreamEndCapture(st, &g11));
    CK(cudaGraphInstantiate(&ge11, g11, nullptr, nullptr, 0));

    // Warmup clocks
    for (int i = 0; i < 8; ++i) {
        y1_l2_flush_k<<<512, 256, 0, st>>>(d_l2_flush, n_flush_u4, static_cast<uint32_t>(i));
        CK(cudaGraphLaunch(ge11, st));
    }
    CK(cudaStreamSynchronize(st));

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    // 1) Cold-L2: flush 192 MiB L2 before EVERY timed 1-call launch
    std::vector<float> cold_ms(iters);
    for (int i = 0; i < iters; ++i) {
        y1_l2_flush_k<<<512, 256, 0, st>>>(d_l2_flush, n_flush_u4, static_cast<uint32_t>(i * 17 + y1_mode));
        CK(cudaEventRecord(ev0, st));
        CK(cudaGraphLaunch(ge1, st));
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        CK(cudaEventElapsedTime(&cold_ms[i], ev0, ev1));
    }
    std::sort(cold_ms.begin(), cold_ms.end());
    double med_cold_us = static_cast<double>(cold_ms[iters / 2]) * 1000.0;

    // 2) Warm-L2 11-layer-in-1-graph (zero inter-layer host WDDM gap, matching real CUDA-Graphed engine!)
    std::vector<float> warm11_ms(iters);
    for (int i = 0; i < iters; ++i) {
        CK(cudaEventRecord(ev0, st));
        CK(cudaGraphLaunch(ge11, st));
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        CK(cudaEventElapsedTime(&warm11_ms[i], ev0, ev1));
    }
    std::sort(warm11_ms.begin(), warm11_ms.end());
    double warm_us_per_call = (static_cast<double>(warm11_ms[iters / 2]) * 1000.0) / 11.0;

    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaGraphExecDestroy(ge1));
    CK(cudaGraphDestroy(g1));
    CK(cudaGraphExecDestroy(ge11));
    CK(cudaGraphDestroy(g11));
    return { med_cold_us, warm_us_per_call };
}

void run_benchmarks() {
    std::printf("\n=== Gate 3: Paired Cold-L2 & Warm-L2 Benchmark (Wave S3 vs Wave Y1b, 11 QSA Layers/Round) ===\n");
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    const size_t flush_bytes = 192ULL * 1024ULL * 1024ULL;
    const size_t n_flush_u4  = flush_bytes / sizeof(uint4);
    uint4* d_l2_flush = nullptr;
    CK(cudaMalloc(&d_l2_flush, flush_bytes));

    const int ctx_blks[3]   = { 22195, 125527, 251245 };
    const char* ctx_lbl[3]  = { "88K (22K blk)", "502K (125K blk)", "1M (251K blk)" };
    const int T_list[4]     = { 1, 4, 8, 16 };
    const int B_budget      = 512;

    const DistKind d_list[4] = {
        DistKind::RealisticQwen4,
        DistKind::NarrowUniformTail,
        DistKind::HeavyCollision,
        DistKind::SparseSharpZipf
    };
    const char* d_names[4]   = {
        "RealisticQwen4 (ReLU 30% zero + half-normal)",
        "NarrowUniformTail (8-bit S3 overflow at 88K-1M, 10-bit Y1 compact!)",
        "HeavyCollision (100K in 10-bit bin -> multi-CTA p3!)",
        "SparseSharpZipf (both compact -> zero-regression check)"
    };

    for (int di = 0; di < 4; ++di) {
        std::printf("\n--- Distribution: %s ---\n", d_names[di]);
        std::printf("%-16s | %2s | %10s %10s %7s | %10s %10s | %10s %10s\n",
                    "Context", "T",
                    "S3 Cold", "Y1 Cold", "Speedup",
                    "S3 11L", "Y1 11L",
                    "S3 Warm11L", "Y1 Warm11L");
        std::printf("-----------------+----+-------------------------------+-----------------------+----------------------\n");
        for (int ci = 0; ci < 3; ++ci) {
            const int n_blocks = ctx_blks[ci];
            for (int ti = 0; ti < 4; ++ti) {
                const int T = T_list[ti];
                std::vector<uint16_t> h_scores;
                fill_scores_dist(h_scores, T, n_blocks, d_list[di], 202600ULL + di * 100 + ci * 10 + ti);
                std::vector<int32_t> h_pos(T, (n_blocks - 1) * 4);

                __half*  d_scores = nullptr;
                int32_t* d_pos    = nullptr;
                int32_t* d_out    = nullptr;
                CK(cudaMalloc(&d_scores, h_scores.size() * sizeof(__half)));
                CK(cudaMalloc(&d_pos, T * sizeof(int32_t)));
                CK(cudaMalloc(&d_out, static_cast<size_t>(T) * B_budget * sizeof(int32_t)));
                CK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

                const int iters = 21;
                BenchResult r_s3 = bench_one(d_scores, d_pos, d_out, d_l2_flush, n_flush_u4, T, n_blocks, B_budget, 0, iters, st);
                BenchResult r_y1 = bench_one(d_scores, d_pos, d_out, d_l2_flush, n_flush_u4, T, n_blocks, B_budget, 1, iters, st);

                const double sp = r_s3.us_call_cold / std::max(0.01, r_y1.us_call_cold);
                std::printf("%-16s | %2d | %8.2fus %8.2fus %6.2fx | %8.2fus %8.2fus | %8.2fus %8.2fus\n",
                            ctx_lbl[ci], T,
                            r_s3.us_call_cold, r_y1.us_call_cold, sp,
                            r_s3.us_call_cold * 11.0, r_y1.us_call_cold * 11.0,
                            r_s3.us_call_warm * 11.0, r_y1.us_call_warm * 11.0);

                CK(cudaFree(d_scores));
                CK(cudaFree(d_pos));
                CK(cudaFree(d_out));
            }
        }
    }

    // Stage breakdown at 1M (T=1, T=16) to inspect p1 / p2 / p3 microsecond split
    std::printf("\n--- Stage Breakdown at 1M (251245 blk, 11-layer graph avg us/call) ---\n");
    for (int ti = 0; ti < 2; ++ti) {
        const int T = (ti == 0) ? 1 : 16;
        const int n_blocks = 251245;
        const int S_s3 = std::min(std::max(1, n_blocks / 2048), std::max(1, 512 / T));
        const int S_y1 = std::min(S_s3, kY1TopkMaxS);
        for (int di = 0; di < 2; ++di) {
            const DistKind dk = (di == 0) ? DistKind::RealisticQwen4 : DistKind::HeavyCollision;
            const char* dn    = (di == 0) ? "Realistic" : "HeavyColl";
            std::vector<uint16_t> h_scores;
            fill_scores_dist(h_scores, T, n_blocks, dk, 99900ULL + ti * 10 + di);
            std::vector<int32_t> h_pos(T, (n_blocks - 1) * 4);
            __half*  d_scores = nullptr;
            int32_t* d_pos    = nullptr;
            int32_t* d_out    = nullptr;
            CK(cudaMalloc(&d_scores, h_scores.size() * sizeof(__half)));
            CK(cudaMalloc(&d_pos, T * sizeof(int32_t)));
            CK(cudaMalloc(&d_out, static_cast<size_t>(T) * B_budget * sizeof(int32_t)));
            CK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

            // Run full pipelines via events around each individual stage (direct stream launch)
            double s3_p1 = 0, s3_p2 = 0, y1_p1 = 0, y1_p2 = 0, y1_p3 = 0;
            {
                cudaEvent_t a, b, c;
                CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); CK(cudaEventCreate(&c));
                const int R = 20;
                for (int i = 0; i < 5; ++i) {
                    qsa_topk_s3_p1_kernel<<<dim3(S_s3, T), 256, 0, st>>>(d_scores, d_pos, d_out, T, n_blocks, B_budget, S_s3);
                    qsa_topk_s3_p2_kernel<<<dim3(S_s3, T), 256, 0, st>>>(d_scores, d_pos, d_out, T, n_blocks, B_budget, S_s3);
                }
                CK(cudaStreamSynchronize(st));
                for (int i = 0; i < R; ++i) {
                    CK(cudaEventRecord(a, st));
                    qsa_topk_s3_p1_kernel<<<dim3(S_s3, T), 256, 0, st>>>(d_scores, d_pos, d_out, T, n_blocks, B_budget, S_s3);
                    CK(cudaEventRecord(b, st));
                    qsa_topk_s3_p2_kernel<<<dim3(S_s3, T), 256, 0, st>>>(d_scores, d_pos, d_out, T, n_blocks, B_budget, S_s3);
                    CK(cudaEventRecord(c, st));
                    CK(cudaEventSynchronize(c));
                    float m1 = 0, m2 = 0;
                    CK(cudaEventElapsedTime(&m1, a, b));
                    CK(cudaEventElapsedTime(&m2, b, c));
                    s3_p1 += m1 * 1000.0; s3_p2 += m2 * 1000.0;
                }
                s3_p1 /= R; s3_p2 /= R;

                cudaEvent_t d;
                CK(cudaEventCreate(&d));
                for (int i = 0; i < 5; ++i) {
                    qsa_topk_y1_p1_kernel<<<dim3(S_y1, T), 256, 0, st>>>(d_scores, d_pos, d_out, T, n_blocks, B_budget, S_y1);
                    qsa_topk_y1_p2_kernel<<<dim3(S_y1, T), 256, 0, st>>>(d_scores, d_pos, d_out, T, n_blocks, B_budget, S_y1);
                    qsa_topk_y1_p3_kernel<<<dim3(S_y1, T), 256, 0, st>>>(d_scores, d_pos, d_out, T, n_blocks, B_budget, S_y1);
                }
                CK(cudaStreamSynchronize(st));
                for (int i = 0; i < R; ++i) {
                    CK(cudaEventRecord(a, st));
                    qsa_topk_y1_p1_kernel<<<dim3(S_y1, T), 256, 0, st>>>(d_scores, d_pos, d_out, T, n_blocks, B_budget, S_y1);
                    CK(cudaEventRecord(b, st));
                    qsa_topk_y1_p2_kernel<<<dim3(S_y1, T), 256, 0, st>>>(d_scores, d_pos, d_out, T, n_blocks, B_budget, S_y1);
                    CK(cudaEventRecord(c, st));
                    qsa_topk_y1_p3_kernel<<<dim3(S_y1, T), 256, 0, st>>>(d_scores, d_pos, d_out, T, n_blocks, B_budget, S_y1);
                    CK(cudaEventRecord(d, st));
                    CK(cudaEventSynchronize(d));
                    float m1 = 0, m2 = 0, m3 = 0;
                    CK(cudaEventElapsedTime(&m1, a, b));
                    CK(cudaEventElapsedTime(&m2, b, c));
                    CK(cudaEventElapsedTime(&m3, c, d));
                    y1_p1 += m1 * 1000.0; y1_p2 += m2 * 1000.0; y1_p3 += m3 * 1000.0;
                }
                y1_p1 /= R; y1_p2 /= R; y1_p3 /= R;
                CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b)); CK(cudaEventDestroy(c)); CK(cudaEventDestroy(d));
            }
            std::printf("  T=%2d %-9s (S=%3d): S3[p1=%6.2fus p2=%6.2fus]  Y1[p1=%6.2fus p2=%6.2fus p3=%6.2fus]\n",
                        T, dn, S_y1, s3_p1, s3_p2, y1_p1, y1_p2, y1_p3);
            CK(cudaFree(d_scores));
            CK(cudaFree(d_pos));
            CK(cudaFree(d_out));
        }
    }

    CK(cudaFree(d_l2_flush));
    CK(cudaStreamDestroy(st));
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU 0: %s (SM %d.%d, %d SMs, L2 %.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));
    std::printf("OPTC_QSA_TOPK_Y1 = %d, OPTC_QSA_TOPK_S3 = %d\n",
                optc_qsa_topk_y1_mode(), optc_qsa_topk_s3_mode());

    std::printf("\n=== Gate 1: Exactness & Edge-Case Verification (vs CPU Canonical Reference & Wave S3) ===\n");
    const int n_blks_list[5] = { 256, 2048, 22195, 125527, 251245 };
    const int T_list[5]      = { 1, 4, 8, 12, 16 };

    // Realistic distribution across ALL (n_blocks, T) combinations
    for (int nb : n_blks_list) {
        for (int T : T_list) {
            run_exactness_case("RealisticQwen4", T, nb, 512, DistKind::RealisticQwen4, 0, false, false, 1000ULL + nb + T);
        }
    }

    // Adversarial & edge-case matrix at 22K, 125K, 251K
    const int adv_blks[3] = { 22195, 125527, 251245 };
    for (int nb : adv_blks) {
        run_exactness_case("NarrowUniformTail",  8,  nb, 512, DistKind::NarrowUniformTail,  0, true,  false, 2000ULL + nb);
        run_exactness_case("HeavyCollision",     12, nb, 512, DistKind::HeavyCollision,     0, false, false, 3000ULL + nb);
        run_exactness_case("AllEqualZeroMix",    8,  nb, 512, DistKind::AllEqualZeroMix,    0, true,  false, 4000ULL + nb);
        run_exactness_case("ScatteredSliceTies", 16, nb, 512, DistKind::ScatteredSliceTies, 0, false, false, 5000ULL + nb);
        run_exactness_case("ExactHiBoundary",    4,  nb, 512, DistKind::ExactHiBoundary,    0, true,  false, 6000ULL + nb);
        run_exactness_case("SparseSharpZipf",    16, nb, 512, DistKind::SparseSharpZipf,    0, false, false, 7000ULL + nb);
    }

    // Unaligned srow pointers, non-pow2 B_budget, mixed pos_ids (including max_blk <= B_budget & non-8 tail)
    run_exactness_case("UnalignedOff1_Heavy",   8,  251245, 512, DistKind::HeavyCollision,     1, false, false, 8101ULL);
    run_exactness_case("UnalignedOff3_AllEq",   4,  125527, 512, DistKind::AllEqualZeroMix,    3, true,  false, 8102ULL);
    run_exactness_case("UnalignedOff5_Real",    12, 22195,  512, DistKind::RealisticQwen4,     5, false, true,  8103ULL);
    run_exactness_case("NonPow2_B300_Heavy",    8,  251245, 300, DistKind::HeavyCollision,     0, true,  true,  8104ULL);
    run_exactness_case("NonPow2_B127_AllEq",    4,  22195,  127, DistKind::AllEqualZeroMix,    0, false, false, 8105ULL);
    run_exactness_case("MixedPos_1M_Heavy",     16, 251245, 512, DistKind::HeavyCollision,     0, true,  true,  8106ULL);
    run_exactness_case("SmallMaxBlk_lt_B",      4,  22195,  512, DistKind::RealisticQwen4,     0, false, true,  8107ULL);

    // 10x CUDA Graph determinism & self-resetting state across 1M context
    run_cuda_graph_determinism_test(16, 251245, 512);
    run_cuda_graph_determinism_test(1,  251245, 512);

    // Paired Cold-L2 & Warm-L2 Benchmarks
    run_benchmarks();

    std::printf("\n============================================================\n");
    if (g_failures == 0) {
        std::printf("ALL WAVE Y1b GATES PASSED (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "WAVE Y1b GATES FAILED (%d failures)\n", g_failures);
    return 1;
}
