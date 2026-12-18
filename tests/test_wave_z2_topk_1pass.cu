// Wave Z2a Verification Gate & Paired ABBA Cold-L2 / Warm-L2 Benchmark Suite
//   Targets:
//     1. Decode QSA_TOPK (`OPTC_QSA_TOPK_Z2`, default ON = 1; 0 restores Wave Z1 baseline)
//     2. Prefill Grouped Top-K (`OPTC_QSA_TOPK_PREFILL_Z2`, default ON = 1; 0 restores baseline)
//
// Build (sm_120a, CUDA 13.x):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas -v ^
//     -Xcompiler "/EHsc /utf-8" -Iinclude -Ikernels ^
//     tests\test_wave_z2_topk_1pass.cu -o build\test_wave_z2_topk_1pass.exe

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

__global__ void z2_l2_flush_k(uint4* __restrict__ buf, size_t n_u4, uint32_t salt) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4 v = make_uint4(salt, salt ^ 0x9e3779b9u, salt + 17u, ~salt);
    for (size_t i = tid; i < n_u4; i += stride) {
        buf[i] = v;
    }
}

__global__ void z2_verify_simd_u16x2_kernel(uint32_t* __restrict__ err_cnt) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 65536u) return;
    const uint16_t lo_raw = static_cast<uint16_t>(idx);
    const uint16_t hi_raw = static_cast<uint16_t>((idx * 40503u + 0x8000u) & 0xFFFFu);
    const uint32_t packed = static_cast<uint32_t>(lo_raw) | (static_cast<uint32_t>(hi_raw) << 16);
    const uint32_t simd = qsa_half2_bits_to_sortable_u16x2(packed);
    const uint16_t ref_lo = qsa_half_bits_to_sortable_u16(lo_raw);
    const uint16_t ref_hi = qsa_half_bits_to_sortable_u16(hi_raw);
    const uint32_t ref = static_cast<uint32_t>(ref_lo) | (static_cast<uint32_t>(ref_hi) << 16);
    if (simd != ref) atomicAdd(err_cnt, 1u);

    // Also test symmetric pair (hi=0x8000, lo=0xFFFF) and (hi=0xFFFF, lo=0x8000) cross-lane carry!
    const uint32_t edge_pairs[6] = {
        0x8000FFFFu, 0xFFFF8000u, 0x80008000u, 0x7FFF8000u, 0x80007FFFu, 0x7E00FE00u
    };
    if (idx < 6u) {
        const uint32_t ep = edge_pairs[idx];
        const uint32_t s2 = qsa_half2_bits_to_sortable_u16x2(ep);
        const uint16_t r0 = qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(ep & 0xFFFFu));
        const uint16_t r1 = qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(ep >> 16));
        if (s2 != (static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16))) atomicAdd(err_cnt, 1u);
    }
}

inline uint16_t host_half_bits_to_sortable_u16(uint16_t bits) {
    if (bits == 0x8000u) bits = 0x0000u;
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

enum class DistKind {
    RealisticQwen4,
    NarrowUniformTail,
    HeavyCollision,
    HeavyCollisionWithGtLo,
    AllEqualZeroMix,
    ScatteredSliceTies,
    ExactHiBoundary,
    SparseSharpZipf,
    NaNAndInfAdversarial
};

void fill_scores_dist(std::vector<uint16_t>& buf, int n_rows, int n_blocks, DistKind kind, uint64_t seed) {
    buf.resize(static_cast<size_t>(n_rows) * n_blocks);
    uint64_t rng = seed;
    for (int t = 0; t < n_rows; ++t) {
        uint16_t* row = buf.data() + static_cast<size_t>(t) * n_blocks;
        if (kind == DistKind::RealisticQwen4) {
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
        } else if (kind == DistKind::NarrowUniformTail) {
            // Concentrated in [1.0, 2.0) -> 8-bit overflows, 10-bit stays compact!
            for (int b = 0; b < n_blocks; ++b) {
                float u = rand_u01(rng);
                float v = (u < 0.05f) ? (1.0f + rand_u01(rng)) : (u * 0.5f);
                row[b] = host_f32_to_f16_bits(v);
            }
        } else if (kind == DistKind::HeavyCollision) {
            // 100K+ elements collide in the exact same 10-bit & 16-bit bin (>4096 -> !compact_ok!)
            const uint16_t tie_val = host_f32_to_f16_bits(2.0f);
            const uint16_t hi_val  = host_f32_to_f16_bits(5.0f);
            for (int b = 0; b < n_blocks; ++b) {
                float u = rand_u01(rng);
                row[b] = (u < 0.50f) ? tie_val : host_f32_to_f16_bits(u * 0.5f);
            }
            for (int i = 0; i < std::min(150, n_blocks); ++i) {
                row[(i * 997 + t * 31) % n_blocks] = hi_val;
            }
        } else if (kind == DistKind::HeavyCollisionWithGtLo) {
            // Same 10-bit bin has >6000 elements, WITH both lo > t_lo (~120) AND lo == t_lo (~5000+)!
            // 2.0f in FP16 = 0x4000 (sortable 0xC000 -> hi10 = 768, lo6 = 0).
            // 0x4000..0x403F all share hi10 = 768!
            const uint16_t base_bin = 0x4010u; // lo6 = 16
            for (int b = 0; b < n_blocks; ++b) {
                float u = rand_u01(rng);
                row[b] = (u < 0.40f) ? base_bin : 0x3800u;
            }
            // Add 100 strict hi > t_hi winners
            for (int i = 0; i < std::min(100, n_blocks); ++i) {
                row[(i * 1009 + t * 17) % n_blocks] = 0x4800u;
            }
            // Add 120 strict lo > t_lo winners INSIDE the same 10-bit bin!
            for (int i = 0; i < std::min(120, n_blocks); ++i) {
                row[(i * 733 + t * 29 + 7) % n_blocks] = static_cast<uint16_t>(0x4020u + (i & 15));
            }
        } else if (kind == DistKind::AllEqualZeroMix) {
            // Mix of +0.0 (0x0000) and -0.0 (0x8000): canonicalized equal -> smallest IDs 0..B-1!
            for (int b = 0; b < n_blocks; ++b) {
                row[b] = ((splitmix64(rng) & 1u) != 0u) ? 0x8000u : 0x0000u;
            }
        } else if (kind == DistKind::ScatteredSliceTies) {
            // ~800 ties scattered across all slices, with 200 strict winners
            const uint16_t tie_v = host_f32_to_f16_bits(3.0f);
            for (int b = 0; b < n_blocks; ++b) row[b] = host_f32_to_f16_bits(rand_u01(rng));
            for (int i = 0; i < std::min(200, n_blocks); ++i) {
                row[(i * 613 + t * 13) % n_blocks] = host_f32_to_f16_bits(8.0f + rand_u01(rng));
            }
            for (int i = 0; i < std::min(800, n_blocks); ++i) {
                row[(i * 311 + t * 19 + 5) % n_blocks] = tie_v;
            }
        } else if (kind == DistKind::ExactHiBoundary) {
            // Exactly 512 elements in high bins -> exact_hi == true!
            for (int b = 0; b < n_blocks; ++b) row[b] = 0x0000u;
            const int hi_n = std::min(512, n_blocks);
            for (int i = 0; i < hi_n; ++i) {
                int pos = static_cast<int>((static_cast<uint64_t>(i) * 2654435761ULL + t * 97ULL) % static_cast<uint64_t>(n_blocks));
                // Ensure unique positions by linear probing
                while (row[pos] != 0x0000u) pos = (pos + 1) % n_blocks;
                row[pos] = (i < 256) ? 0x5000u : 0x4800u;
            }
        } else if (kind == DistKind::SparseSharpZipf) {
            for (int b = 0; b < n_blocks; ++b) {
                float u = rand_u01(rng);
                float v = (u < 0.004f) ? (4.0f + 12.0f * rand_u01(rng)) : (0.1f * u);
                row[b] = host_f32_to_f16_bits(v);
            }
        } else { // NaNAndInfAdversarial
            const uint16_t specials[8] = {
                0x7E00u, // +qNaN (sortable 0xFE00)
                0xFE00u, // -qNaN (sortable 0x01FF)
                0x7C00u, // +inf  (sortable 0xFC00)
                0xFC00u, // -inf  (sortable 0x03FF)
                0x0000u, // +0.0  (sortable 0x8000)
                0x8000u, // -0.0  (sortable 0x8000)
                0x7FFFu, // +sNaN (sortable 0xFFFF)
                0xFFFFu  // -sNaN (sortable 0x0000)
            };
            for (int b = 0; b < n_blocks; ++b) {
                uint64_t r = splitmix64(rng);
                if ((r & 0xFFu) < 4u) {
                    row[b] = specials[(r >> 8) & 7u];
                } else {
                    float f = (static_cast<float>((r >> 16) & 0xFFFFu) / 32768.0f - 1.0f) * 10.0f;
                    row[b] = host_f32_to_f16_bits(f);
                }
            }
        }
    }
}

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

void cpu_ref_grouped_topk_blocks(
    const uint16_t* scores_grp_u16,
    const int32_t* pos_ids,
    int32_t* out_blocks,
    int T, int G, int n_blocks, int B_budget
) {
    const int T_grp = (T + G - 1) / G;
    std::vector<uint64_t> keys;
    for (int g = 0; g < T_grp; ++g) {
        const int t0  = g * G;
        const int cnt = std::min(G, T - t0);
        int32_t pos_min = pos_ids[t0];
        for (int u = 1; u < cnt; ++u) pos_min = std::min(pos_min, pos_ids[t0 + u]);
        const int max_blk = std::max(0, std::min(n_blocks, (pos_min >> 2) + 1));
        if (max_blk <= B_budget) {
            for (int u = 0; u < cnt; ++u) {
                const int mb_u = std::max(0, std::min(n_blocks, (pos_ids[t0 + u] >> 2) + 1));
                int32_t* dst = out_blocks + static_cast<size_t>(t0 + u) * B_budget;
                for (int i = 0; i < B_budget; ++i) dst[i] = (i < mb_u) ? i : mb_u;
            }
            continue;
        }
        const uint16_t* row = scores_grp_u16 + static_cast<size_t>(g) * n_blocks;
        keys.resize(static_cast<size_t>(max_blk));
        for (int b = 0; b < max_blk; ++b) {
            const uint32_t sk = static_cast<uint32_t>(host_half_bits_to_sortable_u16(row[b]));
            keys[static_cast<size_t>(b)] = (static_cast<uint64_t>(0xFFFFu - sk) << 32) | static_cast<uint32_t>(b);
        }
        std::nth_element(keys.begin(), keys.begin() + B_budget, keys.end());
        std::vector<int32_t> sel(B_budget);
        for (int i = 0; i < B_budget; ++i) sel[i] = static_cast<int32_t>(keys[static_cast<size_t>(i)] & 0xFFFFFFFFu);
        std::sort(sel.begin(), sel.end());
        for (int u = 0; u < cnt; ++u) {
            std::memcpy(out_blocks + static_cast<size_t>(t0 + u) * B_budget, sel.data(), static_cast<size_t>(B_budget) * sizeof(int32_t));
        }
    }
}

size_t count_mismatches(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t mm = 0;
    for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) ++mm;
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

void run_decode_exactness_case(
    const char* name, int T, int n_blocks, int B_budget,
    DistKind kind, int ptr_offset_halfs, bool mixed_pos, uint64_t seed
) {
    std::vector<uint16_t> h_scores;
    fill_scores_dist(h_scores, T, n_blocks, kind, seed);

    std::vector<int32_t> h_pos(T);
    for (int t = 0; t < T; ++t) {
        if (mixed_pos) {
            if (t % 4 == 0)      h_pos[t] = std::max(0, (B_budget - 1) * 4);
            else if (t % 4 == 1) h_pos[t] = (B_budget) * 4;
            else if (t % 4 == 2) h_pos[t] = std::max(0, (n_blocks - 1 - (t * 7 % std::max(1, n_blocks / 4))) * 4);
            else                 h_pos[t] = (n_blocks - 1) * 4;
        } else {
            h_pos[t] = (n_blocks - 1) * 4;
        }
    }

    std::vector<int32_t> h_ref(static_cast<size_t>(T) * B_budget);
    cpu_ref_topk_blocks(h_scores.data(), h_pos.data(), h_ref.data(), T, n_blocks, B_budget);

    const size_t pad_elems = static_cast<size_t>(ptr_offset_halfs);
    __half*  d_scores_raw = nullptr;
    int32_t* d_pos        = nullptr;
    int32_t* d_out_z2     = nullptr;
    int32_t* d_out_z2_m2  = nullptr;
    int32_t* d_out_z1     = nullptr;
    CK(cudaMalloc(&d_scores_raw, (h_scores.size() + pad_elems + 16) * sizeof(__half)));
    CK(cudaMalloc(&d_pos, T * sizeof(int32_t)));
    CK(cudaMalloc(&d_out_z2,    static_cast<size_t>(T) * B_budget * sizeof(int32_t)));
    CK(cudaMalloc(&d_out_z2_m2, static_cast<size_t>(T) * B_budget * sizeof(int32_t)));
    CK(cudaMalloc(&d_out_z1,    static_cast<size_t>(T) * B_budget * sizeof(int32_t)));

    __half* d_scores = d_scores_raw + ptr_offset_halfs;
    CK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_out_z2,    0xCC, static_cast<size_t>(T) * B_budget * sizeof(int32_t)));
    CK(cudaMemset(d_out_z2_m2, 0xCC, static_cast<size_t>(T) * B_budget * sizeof(int32_t)));
    CK(cudaMemset(d_out_z1,    0xCC, static_cast<size_t>(T) * B_budget * sizeof(int32_t)));

    // Wave Z2 mode=1 (340 CTAs), mode=2 (170 CTAs), and Wave Z1 kill-switch (z2_mode=0)
    launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out_z2,    T, n_blocks, B_budget, nullptr, true, 1, 1, 1);
    launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out_z2_m2, T, n_blocks, B_budget, nullptr, true, 1, 1, 2);
    launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out_z1,    T, n_blocks, B_budget, nullptr, true, 1, 1, 0);
    CK(cudaDeviceSynchronize());

    std::vector<int32_t> h_z2(h_ref.size()), h_z2_m2(h_ref.size()), h_z1(h_ref.size());
    CK(cudaMemcpy(h_z2.data(),    d_out_z2,    h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_z2_m2.data(), d_out_z2_m2, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_z1.data(),    d_out_z1,    h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    const size_t mm1  = count_mismatches(h_z2, h_ref);
    const size_t mm2  = count_mismatches(h_z2_m2, h_ref);
    const size_t mmz1 = count_mismatches(h_z1, h_ref);
    char msg[256];
    std::snprintf(msg, sizeof(msg), "Decode %-24s T=%2d NB=%6d B=%3d off=%d mix=%d -> z2_m1=%zu z2_m2=%zu z1=%zu",
                  name, T, n_blocks, B_budget, ptr_offset_halfs, mixed_pos ? 1 : 0, mm1, mm2, mmz1);
    check_gate(mm1 == 0 && mm2 == 0 && mmz1 == 0, msg);

    CK(cudaFree(d_scores_raw));
    CK(cudaFree(d_pos));
    CK(cudaFree(d_out_z2));
    CK(cudaFree(d_out_z2_m2));
    CK(cudaFree(d_out_z1));
}

template <int G>
void run_prefill_grouped_exactness_case(
    const char* name, int T, int n_blocks, int B_budget,
    DistKind kind, int ptr_offset_halfs, bool mixed_pos, uint64_t seed
) {
    const int T_grp = (T + G - 1) / G;
    std::vector<uint16_t> h_scores;
    fill_scores_dist(h_scores, T_grp, n_blocks, kind, seed);

    std::vector<int32_t> h_pos(T);
    for (int t = 0; t < T; ++t) {
        if (mixed_pos) {
            const int g = t / G;
            if (g % 4 == 0) {
                // Straddle pos_min <= B_budget while next token in group has mb_u > B_budget!
                h_pos[t] = (B_budget - 1) * 4 + (t % G) * 4;
            } else if (g % 4 == 1) {
                h_pos[t] = std::max(0, (B_budget / 2) * 4 + (t % G));
            } else {
                h_pos[t] = std::max(0, (n_blocks - 1 - ((g * 13) % std::max(1, n_blocks / 4))) * 4 + (t % G));
            }
        } else {
            h_pos[t] = (n_blocks - 1) * 4;
        }
    }

    std::vector<int32_t> h_ref(static_cast<size_t>(T) * B_budget);
    cpu_ref_grouped_topk_blocks(h_scores.data(), h_pos.data(), h_ref.data(), T, G, n_blocks, B_budget);

    const size_t pad_elems = static_cast<size_t>(ptr_offset_halfs);
    __half*  d_scores_raw = nullptr;
    int32_t* d_pos        = nullptr;
    int32_t* d_out_m1     = nullptr;
    int32_t* d_out_m2     = nullptr;
    CK(cudaMalloc(&d_scores_raw, (h_scores.size() + pad_elems + 16) * sizeof(__half)));
    CK(cudaMalloc(&d_pos, T * sizeof(int32_t)));
    CK(cudaMalloc(&d_out_m1, h_ref.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_out_m2, h_ref.size() * sizeof(int32_t)));

    __half* d_scores = d_scores_raw + ptr_offset_halfs;
    CK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_out_m1, 0xCC, h_ref.size() * sizeof(int32_t)));
    CK(cudaMemset(d_out_m2, 0xCC, h_ref.size() * sizeof(int32_t)));

    // pf_z2=1 (auto Split-K/1CTA) and pf_z2=2 (forced 512t 1-CTA)
    launch_qsa_indexer_topk_blocks_grouped_fp16_2pass_impl<G>(d_scores, d_pos, d_out_m1, T, n_blocks, B_budget, nullptr, true, 1);
    launch_qsa_indexer_topk_blocks_grouped_fp16_2pass_impl<G>(d_scores, d_pos, d_out_m2, T, n_blocks, B_budget, nullptr, true, 2);
    CK(cudaDeviceSynchronize());

    std::vector<int32_t> h_m1(h_ref.size()), h_m2(h_ref.size());
    CK(cudaMemcpy(h_m1.data(), d_out_m1, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_m2.data(), d_out_m2, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    const size_t mm1 = count_mismatches(h_m1, h_ref);
    const size_t mm2 = count_mismatches(h_m2, h_ref);
    char msg[256];
    std::snprintf(msg, sizeof(msg), "Prefill G=%d %-20s T=%4d (Tgrp=%3d) NB=%6d B=%3d off=%d mix=%d -> m1=%zu m2=%zu",
                  G, name, T, T_grp, n_blocks, B_budget, ptr_offset_halfs, mixed_pos ? 1 : 0, mm1, mm2);
    check_gate(mm1 == 0 && mm2 == 0, msg);

    CK(cudaFree(d_scores_raw));
    CK(cudaFree(d_pos));
    CK(cudaFree(d_out_m1));
    CK(cudaFree(d_out_m2));
}

void run_graph_boundary_and_determinism_tests() {
    std::printf("\n=== Gate 3: 10x CUDA Graph Determinism & Boundary Transitions ===\n");
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    // 3A. Single captured graph with dynamic pos_ids sweeping 511 -> 512 -> 513 -> 8191 -> 8192 -> 125527 -> 251245 -> 512!
    {
        const int T = 4;
        const int n_blocks = 251245;
        const int B_budget = 512;
        std::vector<uint16_t> h_scores;
        fill_scores_dist(h_scores, T, n_blocks, DistKind::RealisticQwen4, 777001ULL);

        __half*  d_scores = nullptr;
        int32_t* d_pos    = nullptr;
        int32_t* d_out    = nullptr;
        CK(cudaMalloc(&d_scores, h_scores.size() * sizeof(__half)));
        CK(cudaMalloc(&d_pos, T * sizeof(int32_t)));
        CK(cudaMalloc(&d_out, static_cast<size_t>(T) * B_budget * sizeof(int32_t)));
        CK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out, T, n_blocks, B_budget, st, true, 1, 1, 1);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));

        const int sweep_blks[8] = { 511, 512, 513, 8191, 8192, 125527, 251245, 512 };
        size_t tot_mm = 0, tot_db = 0;
        for (int si = 0; si < 8; ++si) {
            const int mb = sweep_blks[si];
            std::vector<int32_t> h_pos(T, (mb - 1) * 4);
            std::vector<int32_t> h_ref(static_cast<size_t>(T) * B_budget);
            cpu_ref_topk_blocks(h_scores.data(), h_pos.data(), h_ref.data(), T, n_blocks, B_budget);
            CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

            std::vector<int32_t> prev(h_ref.size()), cur(h_ref.size());
            for (int r = 0; r < 10; ++r) {
                CK(cudaGraphLaunch(ge, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(cur.data(), d_out, cur.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                tot_mm += count_mismatches(cur, h_ref);
                if (r > 0) tot_db += count_diff_bits(cur, prev);
                prev = cur;
            }
        }
        char msg[200];
        std::snprintf(msg, sizeof(msg), "Decode 1-Graph Boundary Sweep (511->512->513->8191->8192->502K->1M->512) 10x: mm=%zu diff_bits=%zu",
                      tot_mm, tot_db);
        check_gate(tot_mm == 0 && tot_db == 0, msg);
        if (tot_mm == 0 && tot_db == 0) std::printf("  [PASS] %s\n", msg);

        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(gr));
        CK(cudaFree(d_scores));
        CK(cudaFree(d_pos));
        CK(cudaFree(d_out));
    }

    // 3B. Decode 10x Graph Determinism on HeavyCollision (T=16, 1M) & AllEqual (T=3, 1M) & DMTP (T=1, 8192)
    struct DecGraphCfg { const char* lbl; int T; int NB; DistKind kind; };
    const DecGraphCfg dcfgs[4] = {
        { "Decode 1M T=3 Realistic",       3,  251245, DistKind::RealisticQwen4 },
        { "Decode 1M T=16 HeavyCollGtLo",  16, 251245, DistKind::HeavyCollisionWithGtLo },
        { "Decode 1M T=3 AllEqualZeroMix", 3,  251245, DistKind::AllEqualZeroMix },
        { "Decode DMTP T=1 NB=8192",       1,  8192,   DistKind::RealisticQwen4 }
    };
    for (int ci = 0; ci < 4; ++ci) {
        const auto& c = dcfgs[ci];
        std::vector<uint16_t> h_scores;
        fill_scores_dist(h_scores, c.T, c.NB, c.kind, 888000ULL + ci);
        std::vector<int32_t> h_pos(c.T, (c.NB - 1) * 4);
        std::vector<int32_t> h_ref(static_cast<size_t>(c.T) * 512);
        cpu_ref_topk_blocks(h_scores.data(), h_pos.data(), h_ref.data(), c.T, c.NB, 512);

        __half* d_s = nullptr; int32_t* d_p = nullptr; int32_t* d_o = nullptr;
        CK(cudaMalloc(&d_s, h_scores.size() * sizeof(__half)));
        CK(cudaMalloc(&d_p, c.T * sizeof(int32_t)));
        CK(cudaMalloc(&d_o, h_ref.size() * sizeof(int32_t)));
        CK(cudaMemcpy(d_s, h_scores.data(), h_scores.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_p, h_pos.data(), c.T * sizeof(int32_t), cudaMemcpyHostToDevice));

        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_s, d_p, d_o, c.T, c.NB, 512, st, true, 1, 1, 1);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));

        std::vector<int32_t> prev(h_ref.size()), cur(h_ref.size());
        size_t mm = 0, db = 0;
        for (int r = 0; r < 10; ++r) {
            CK(cudaGraphLaunch(ge, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(cur.data(), d_o, cur.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            mm += count_mismatches(cur, h_ref);
            if (r > 0) db += count_diff_bits(cur, prev);
            prev = cur;
        }
        char msg[200];
        std::snprintf(msg, sizeof(msg), "%-32s 10x Graph: mm=%zu diff_bits=%zu", c.lbl, mm, db);
        check_gate(mm == 0 && db == 0, msg);
        if (mm == 0 && db == 0) std::printf("  [PASS] %s\n", msg);

        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr));
        CK(cudaFree(d_s)); CK(cudaFree(d_p)); CK(cudaFree(d_o));
    }

    // 3C. Prefill Grouped 10x Graph Determinism (Split-K T_grp=128 G=4 & 1-CTA T_grp=400 G=2)
    {
        const int T = 512, G = 4, NB = 125527;
        const int T_grp = T / G;
        std::vector<uint16_t> h_scores;
        fill_scores_dist(h_scores, T_grp, NB, DistKind::HeavyCollisionWithGtLo, 999001ULL);
        std::vector<int32_t> h_pos(T, (NB - 1) * 4);
        std::vector<int32_t> h_ref(static_cast<size_t>(T) * 512);
        cpu_ref_grouped_topk_blocks(h_scores.data(), h_pos.data(), h_ref.data(), T, G, NB, 512);

        __half* d_s = nullptr; int32_t* d_p = nullptr; int32_t* d_o = nullptr;
        CK(cudaMalloc(&d_s, h_scores.size() * sizeof(__half)));
        CK(cudaMalloc(&d_p, T * sizeof(int32_t)));
        CK(cudaMalloc(&d_o, h_ref.size() * sizeof(int32_t)));
        CK(cudaMemcpy(d_s, h_scores.data(), h_scores.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_p, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_qsa_indexer_topk_blocks_grouped_fp16_2pass_impl<4>(d_s, d_p, d_o, T, NB, 512, st, true, 1);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));

        std::vector<int32_t> prev(h_ref.size()), cur(h_ref.size());
        size_t mm = 0, db = 0;
        for (int r = 0; r < 10; ++r) {
            CK(cudaGraphLaunch(ge, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(cur.data(), d_o, cur.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            mm += count_mismatches(cur, h_ref);
            if (r > 0) db += count_diff_bits(cur, prev);
            prev = cur;
        }
        char msg[200];
        std::snprintf(msg, sizeof(msg), "Prefill Split-K G=4 T_grp=128 HeavyCollGtLo 10x Graph: mm=%zu diff_bits=%zu", mm, db);
        check_gate(mm == 0 && db == 0, msg);
        if (mm == 0 && db == 0) std::printf("  [PASS] %s\n", msg);

        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr));
        CK(cudaFree(d_s)); CK(cudaFree(d_p)); CK(cudaFree(d_o));
    }

    CK(cudaStreamDestroy(st));
}

struct BenchPair {
    double cold_us;
    double warm_us;
};

BenchPair bench_decode_mode(
    const __half* d_scores, const int32_t* d_pos, int32_t* d_out,
    uint4* d_l2_flush, size_t n_flush_u4,
    int T, int n_blocks, int B_budget, int z2_mode, int iters, cudaStream_t st
) {
    cudaGraph_t g1 = nullptr, g10 = nullptr;
    cudaGraphExec_t ge1 = nullptr, ge10 = nullptr;

    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out, T, n_blocks, B_budget, st, false, 1, 1, z2_mode);
    CK(cudaStreamEndCapture(st, &g1));
    CK(cudaGraphInstantiate(&ge1, g1, nullptr, nullptr, 0));

    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int L = 0; L < 10; ++L) {
        launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores, d_pos, d_out, T, n_blocks, B_budget, st, false, 1, 1, z2_mode);
    }
    CK(cudaStreamEndCapture(st, &g10));
    CK(cudaGraphInstantiate(&ge10, g10, nullptr, nullptr, 0));

    for (int i = 0; i < 6; ++i) {
        z2_l2_flush_k<<<512, 256, 0, st>>>(d_l2_flush, n_flush_u4, static_cast<uint32_t>(i));
        CK(cudaGraphLaunch(ge10, st));
    }
    CK(cudaStreamSynchronize(st));

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));

    std::vector<float> cold_ms(iters), warm10_ms(iters);
    for (int i = 0; i < iters; ++i) {
        z2_l2_flush_k<<<512, 256, 0, st>>>(d_l2_flush, n_flush_u4, static_cast<uint32_t>(i * 19 + z2_mode));
        CK(cudaEventRecord(ev0, st));
        CK(cudaGraphLaunch(ge1, st));
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        CK(cudaEventElapsedTime(&cold_ms[i], ev0, ev1));
    }
    for (int i = 0; i < iters; ++i) {
        CK(cudaEventRecord(ev0, st));
        CK(cudaGraphLaunch(ge10, st));
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        CK(cudaEventElapsedTime(&warm10_ms[i], ev0, ev1));
    }
    std::sort(cold_ms.begin(), cold_ms.end());
    std::sort(warm10_ms.begin(), warm10_ms.end());

    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    CK(cudaGraphExecDestroy(ge1)); CK(cudaGraphDestroy(g1));
    CK(cudaGraphExecDestroy(ge10)); CK(cudaGraphDestroy(g10));
    return {
        static_cast<double>(cold_ms[iters / 2]) * 1000.0,
        (static_cast<double>(warm10_ms[iters / 2]) * 1000.0) / 10.0
    };
}

template <int G>
BenchPair bench_prefill_mode(
    const __half* d_scores, const int32_t* d_pos, int32_t* d_out,
    uint4* d_l2_flush, size_t n_flush_u4,
    int T, int n_blocks, int B_budget, int pf_mode, int iters, cudaStream_t st
) {
    cudaGraph_t g1 = nullptr;
    cudaGraphExec_t ge1 = nullptr;

    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_qsa_indexer_topk_blocks_grouped_fp16_2pass_impl<G>(d_scores, d_pos, d_out, T, n_blocks, B_budget, st, true, pf_mode);
    CK(cudaStreamEndCapture(st, &g1));
    CK(cudaGraphInstantiate(&ge1, g1, nullptr, nullptr, 0));

    for (int i = 0; i < 4; ++i) CK(cudaGraphLaunch(ge1, st));
    CK(cudaStreamSynchronize(st));

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));

    std::vector<float> cold_ms(iters), warm_ms(iters);
    for (int i = 0; i < iters; ++i) {
        z2_l2_flush_k<<<512, 256, 0, st>>>(d_l2_flush, n_flush_u4, static_cast<uint32_t>(i * 23 + pf_mode));
        CK(cudaEventRecord(ev0, st));
        CK(cudaGraphLaunch(ge1, st));
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        CK(cudaEventElapsedTime(&cold_ms[i], ev0, ev1));
    }
    // Warm-L2: run once to heat L2 (just like qsa_rows_int8_tc_prefill_v3_fp16 writing dIdxScores <= 64 MiB!)
    CK(cudaGraphLaunch(ge1, st));
    CK(cudaStreamSynchronize(st));
    for (int i = 0; i < iters; ++i) {
        CK(cudaEventRecord(ev0, st));
        CK(cudaGraphLaunch(ge1, st));
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        CK(cudaEventElapsedTime(&warm_ms[i], ev0, ev1));
    }
    std::sort(cold_ms.begin(), cold_ms.end());
    std::sort(warm_ms.begin(), warm_ms.end());

    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    CK(cudaGraphExecDestroy(ge1)); CK(cudaGraphDestroy(g1));
    return {
        static_cast<double>(cold_ms[iters / 2]) * 1000.0,
        static_cast<double>(warm_ms[iters / 2]) * 1000.0
    };
}

void run_benchmarks() {
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    const size_t flush_bytes = 192ULL * 1024ULL * 1024ULL;
    const size_t n_flush_u4  = flush_bytes / sizeof(uint4);
    uint4* d_l2_flush = nullptr;
    CK(cudaMalloc(&d_l2_flush, flush_bytes));

    // GPU clock-boost warmup
    for (int i = 0; i < 8; ++i) z2_l2_flush_k<<<512, 256, 0, st>>>(d_l2_flush, n_flush_u4, static_cast<uint32_t>(i));
    CK(cudaStreamSynchronize(st));

    std::printf("\n=== Gate 4A: Decode QSA_TOPK Paired ABBA (Wave Z1 vs Wave Z2a, 10L Graph) ===\n");
    std::printf("%-18s | %2s | %9s %9s %9s | %9s %9s %9s | %8s\n",
                "Context", "T",
                "Z1 Cold10", "Z2m1 C10", "Z2m2 C10",
                "Z1 Warm10", "Z2m1 W10", "Z2m2 W10", "WarmSave");
    std::printf("-------------------+----+-------------------------------+-------------------------------+---------\n");

    struct DecBench { const char* lbl; int NB; int T; };
    const DecBench db[] = {
        { "<2K (512 blk)",    512,    1  },
        { "<2K (512 blk)",    512,    3  },
        { "<2K (512 blk)",    512,    16 },
        { "<2K (1024 blk)",   1024,   16 },
        { "<2K (2048 blk)",   2048,   3  },
        { "DMTP (8192 blk)",  8192,   1  },
        { "88K (22195 blk)",  22195,  3  },
        { "88K (22195 blk)",  22195,  16 },
        { "502K (125K blk)",  125527, 3  },
        { "502K (125K blk)",  125527, 4  },
        { "502K (125K blk)",  125527, 16 },
        { "1M (251245 odd)",  251245, 1  },
        { "1M (251245 odd)",  251245, 3  },
        { "1M (251245 odd)",  251245, 4  },
        { "1M (251245 odd)",  251245, 6  },
        { "1M (251245 odd)",  251245, 16 },
        { "1M (262144 aln)",  262144, 3  },
        { "1M (262144 aln)",  262144, 16 },
    };
    const int iters = 21;
    for (const auto& c : db) {
        std::vector<uint16_t> h_s;
        fill_scores_dist(h_s, c.T, c.NB, DistKind::RealisticQwen4, 303000ULL + c.NB + c.T);
        std::vector<int32_t> h_p(c.T, (c.NB - 1) * 4);
        __half* d_s = nullptr; int32_t* d_p = nullptr; int32_t* d_o = nullptr;
        CK(cudaMalloc(&d_s, h_s.size() * sizeof(__half)));
        CK(cudaMalloc(&d_p, c.T * sizeof(int32_t)));
        CK(cudaMalloc(&d_o, static_cast<size_t>(c.T) * 512 * sizeof(int32_t)));
        CK(cudaMemcpy(d_s, h_s.data(), h_s.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_p, h_p.data(), c.T * sizeof(int32_t), cudaMemcpyHostToDevice));

        // ABBA: Z1 -> Z2m1 -> Z2m2 -> Z1
        BenchPair z1a = bench_decode_mode(d_s, d_p, d_o, d_l2_flush, n_flush_u4, c.T, c.NB, 512, 0, iters, st);
        BenchPair m1  = bench_decode_mode(d_s, d_p, d_o, d_l2_flush, n_flush_u4, c.T, c.NB, 512, 1, iters, st);
        BenchPair m2  = bench_decode_mode(d_s, d_p, d_o, d_l2_flush, n_flush_u4, c.T, c.NB, 512, 2, iters, st);
        BenchPair z1b = bench_decode_mode(d_s, d_p, d_o, d_l2_flush, n_flush_u4, c.T, c.NB, 512, 0, iters, st);
        const double z1_c = 0.5 * (z1a.cold_us + z1b.cold_us);
        const double z1_w = 0.5 * (z1a.warm_us + z1b.warm_us);
        const double best_w = std::min(m1.warm_us, m2.warm_us);

        std::printf("%-18s | %2d | %7.1fus %7.1fus %7.1fus | %7.1fus %7.1fus %7.1fus | %+6.1fus\n",
                    c.lbl, c.T,
                    z1_c * 10.0, m1.cold_us * 10.0, m2.cold_us * 10.0,
                    z1_w * 10.0, m1.warm_us * 10.0, m2.warm_us * 10.0,
                    (best_w - z1_w) * 10.0);

        CK(cudaFree(d_s)); CK(cudaFree(d_p)); CK(cudaFree(d_o));
    }

    // Per-stage breakdown at 1M T=3
    {
        const int T = 3, NB = 251245, B = 512;
        std::vector<uint16_t> h_s;
        fill_scores_dist(h_s, T, NB, DistKind::RealisticQwen4, 404040ULL);
        std::vector<int32_t> h_p(T, (NB - 1) * 4);
        __half* d_s = nullptr; int32_t* d_p = nullptr; int32_t* d_o = nullptr;
        CK(cudaMalloc(&d_s, h_s.size() * sizeof(__half)));
        CK(cudaMalloc(&d_p, T * sizeof(int32_t)));
        CK(cudaMalloc(&d_o, static_cast<size_t>(T) * B * sizeof(int32_t)));
        CK(cudaMemcpy(d_s, h_s.data(), h_s.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_p, h_p.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

        cudaEvent_t a, b;
        CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        const int S_y1 = 128;
        const int S_z2_1 = std::min(128, 340 / T);
        const int S_z2_2 = std::min(128, 170 / T);
        auto time_graph10 = [&](auto fn) -> double {
            cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            for (int L = 0; L < 10; ++L) fn();
            CK(cudaStreamEndCapture(st, &gr));
            CK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
            for (int i = 0; i < 4; ++i) CK(cudaGraphLaunch(ge, st));
            CK(cudaStreamSynchronize(st));
            std::vector<float> ms(21);
            for (int i = 0; i < 21; ++i) {
                CK(cudaEventRecord(a, st));
                CK(cudaGraphLaunch(ge, st));
                CK(cudaEventRecord(b, st));
                CK(cudaEventSynchronize(b));
                CK(cudaEventElapsedTime(&ms[i], a, b));
            }
            std::sort(ms.begin(), ms.end());
            CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr));
            return (static_cast<double>(ms[10]) * 1000.0) / 10.0;
        };
        const double y1_p1   = time_graph10([&]() { qsa_topk_y1_p1_kernel<false><<<dim3(S_y1, T), 256, 0, st>>>(d_s, d_p, d_o, T, NB, B, S_y1); });
        const double y1_p12  = time_graph10([&]() {
            qsa_topk_y1_p1_kernel<false><<<dim3(S_y1, T), 256, 0, st>>>(d_s, d_p, d_o, T, NB, B, S_y1);
            qsa_topk_y1_p2_kernel<false><<<dim3(S_y1, T), 256, 0, st>>>(d_s, d_p, d_o, T, NB, B, S_y1);
        });
        const double y1_p123 = time_graph10([&]() {
            qsa_topk_y1_p1_kernel<false><<<dim3(S_y1, T), 256, 0, st>>>(d_s, d_p, d_o, T, NB, B, S_y1);
            qsa_topk_y1_p2_kernel<false><<<dim3(S_y1, T), 256, 0, st>>>(d_s, d_p, d_o, T, NB, B, S_y1);
            qsa_topk_y1_p3_kernel<false><<<dim3(S_y1, T), 256, 0, st>>>(d_s, d_p, d_o, T, NB, B, S_y1);
        });
        std::printf("  1M T=3 10L-Graph split Y1   (S=%3d): p1=%5.2fus  p2=%5.2fus  p3=%5.2fus  tot=%5.2fus/call\n",
                    S_y1, y1_p1, y1_p12 - y1_p1, y1_p123 - y1_p12, y1_p123);
        for (int mi = 0; mi < 2; ++mi) {
            const int S_u = (mi == 0) ? S_z2_1 : S_z2_2;
            const double zp1  = time_graph10([&]() { qsa_topk_z2_p1_kernel<false><<<dim3(S_u, T), 256, 0, st>>>(d_s, d_p, d_o, T, NB, B, S_u); });
            const double zp12 = time_graph10([&]() {
                qsa_topk_z2_p1_kernel<false><<<dim3(S_u, T), 256, 0, st>>>(d_s, d_p, d_o, T, NB, B, S_u);
                qsa_topk_z2_p2_kernel<false><<<dim3(S_u, T), 256, 0, st>>>(d_s, d_p, d_o, T, NB, B, S_u);
            });
            std::printf("  1M T=3 10L-Graph split Z2m%d (S=%3d): p1=%5.2fus  p2=%5.2fus  p3= 0.00us  tot=%5.2fus/call\n",
                        mi + 1, S_u, zp1, zp12 - zp1, zp12);
        }
        CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
        CK(cudaFree(d_s)); CK(cudaFree(d_p)); CK(cudaFree(d_o));
    }

    std::printf("\n=== Gate 4B: Prefill Grouped Top-K Paired ABBA (G=4, Baseline vs Z2 SplitK vs Z2 1CTA) ===\n");
    std::printf("%-24s | %9s %9s %9s %9s | %9s %9s %9s %9s | %6s\n",
                "Shape (T_grp x NB)",
                "Base Cold", "Z2SK Cold", "Z2-1C C", "Z2S510 C",
                "Base Warm", "Z2SK Warm", "Z2-1C W", "Z2S510 W", "WarmSp");
    std::printf("-------------------------+-----------------------------------------+-----------------------------------------+-------\n");

    struct PfBench { const char* lbl; int T_grp; int NB; DistKind kind; };
    const PfBench pb[] = {
        { "64 x 251K (Real)",     64,  251245, DistKind::RealisticQwen4 },
        { "128 x 251K (Real)",    128, 251245, DistKind::RealisticQwen4 },
        { "128 x 251K (Narrow)",  128, 251245, DistKind::NarrowUniformTail },
        { "144 x 230K (Real)",    144, 230000, DistKind::RealisticQwen4 },
        { "160 x 200K (Real)",    160, 200000, DistKind::RealisticQwen4 },
        { "192 x 170K (Real)",    192, 170000, DistKind::RealisticQwen4 },
        { "256 x 128K (Real)",    256, 128000, DistKind::RealisticQwen4 },
        { "336 x 96K (Real)",     336, 96000,  DistKind::RealisticQwen4 },
        { "400 x 80K (Real)",     400, 80000,  DistKind::RealisticQwen4 },
    };
    const int pf_iters = 15;
    for (const auto& c : pb) {
        const int T = c.T_grp * 4;
        std::vector<uint16_t> h_s;
        fill_scores_dist(h_s, c.T_grp, c.NB, c.kind, 505000ULL + c.T_grp * 10 + c.NB);
        std::vector<int32_t> h_p(T, (c.NB - 1) * 4);
        __half* d_s = nullptr; int32_t* d_p = nullptr; int32_t* d_o = nullptr;
        CK(cudaMalloc(&d_s, h_s.size() * sizeof(__half)));
        CK(cudaMalloc(&d_p, T * sizeof(int32_t)));
        CK(cudaMalloc(&d_o, static_cast<size_t>(T) * 512 * sizeof(int32_t)));
        CK(cudaMemcpy(d_s, h_s.data(), h_s.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_p, h_p.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

        BenchPair ba = bench_prefill_mode<4>(d_s, d_p, d_o, d_l2_flush, n_flush_u4, T, c.NB, 512, 0, pf_iters, st);
        BenchPair m1 = bench_prefill_mode<4>(d_s, d_p, d_o, d_l2_flush, n_flush_u4, T, c.NB, 512, 1, pf_iters, st);
        BenchPair m2 = bench_prefill_mode<4>(d_s, d_p, d_o, d_l2_flush, n_flush_u4, T, c.NB, 512, 2, pf_iters, st);
        BenchPair m3 = bench_prefill_mode<4>(d_s, d_p, d_o, d_l2_flush, n_flush_u4, T, c.NB, 512, 3, pf_iters, st);
        BenchPair bb = bench_prefill_mode<4>(d_s, d_p, d_o, d_l2_flush, n_flush_u4, T, c.NB, 512, 0, pf_iters, st);

        const double base_c = 0.5 * (ba.cold_us + bb.cold_us);
        const double base_w = 0.5 * (ba.warm_us + bb.warm_us);
        const double best_w = std::min(m1.warm_us, std::min(m2.warm_us, m3.warm_us));

        std::printf("%-24s | %7.1fus %7.1fus %7.1fus %7.1fus | %7.1fus %7.1fus %7.1fus %7.1fus | %5.2fx\n",
                    c.lbl,
                    base_c, m1.cold_us, m2.cold_us, m3.cold_us,
                    base_w, m1.warm_us, m2.warm_us, m3.warm_us,
                    base_w / std::max(0.01, best_w));

        CK(cudaFree(d_s)); CK(cudaFree(d_p)); CK(cudaFree(d_o));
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
    std::printf("OPTC_QSA_TOPK_Z2 = %d, OPTC_QSA_TOPK_PREFILL_Z2 = %d\n",
                optc_qsa_topk_z2_mode(), optc_qsa_topk_prefill_z2_mode());

    // Gate 0: Exhaustive 65,536-value SIMD u16x2 parity
    std::printf("\n=== Gate 0: Exhaustive SIMD qsa_half2_bits_to_sortable_u16x2 Parity ===\n");
    {
        uint32_t* d_err = nullptr;
        CK(cudaMalloc(&d_err, sizeof(uint32_t)));
        CK(cudaMemset(d_err, 0, sizeof(uint32_t)));
        z2_verify_simd_u16x2_kernel<<<256, 256>>>(d_err);
        CK(cudaDeviceSynchronize());
        uint32_t h_err = 0;
        CK(cudaMemcpy(&h_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaFree(d_err));
        check_gate(h_err == 0u, "SIMD u16x2 exhaustive 65536 + cross-lane carry parity");
        if (h_err == 0u) std::printf("  [PASS] 65,536 + 6 cross-lane edge pairs: 0 errors\n");
    }

    // Gate 1: Decode QSA_TOPK exactness & adversarial matrix
    std::printf("\n=== Gate 1: Decode QSA_TOPK Exactness & Adversarial Matrix ===\n");
    const int dec_nbs[] = { 511, 512, 513, 2048, 8191, 8192, 8193, 16384, 16385, 22195, 125527, 251245 };
    const int dec_ts[]  = { 1, 3, 4, 8, 16, 33 };
    for (int nb : dec_nbs) {
        for (int T : dec_ts) {
            if (nb == 251245 && T == 33) continue; // keep matrix brisk
            run_decode_exactness_case("RealisticQwen4", T, nb, 512, DistKind::RealisticQwen4, 0, false, 10000ULL + nb + T);
        }
    }
    const int adv_nbs[4] = { 8192, 22195, 125527, 251245 };
    for (int nb : adv_nbs) {
        run_decode_exactness_case("NarrowUniformTail",      6,  nb, 512, DistKind::NarrowUniformTail,      0, true,  20000ULL + nb);
        run_decode_exactness_case("HeavyCollision",         4,  nb, 512, DistKind::HeavyCollision,         0, false, 30000ULL + nb);
        run_decode_exactness_case("HeavyCollisionWithGtLo", 6,  nb, 512, DistKind::HeavyCollisionWithGtLo, 0, true,  35000ULL + nb);
        run_decode_exactness_case("AllEqualZeroMix",        4,  nb, 512, DistKind::AllEqualZeroMix,        0, true,  40000ULL + nb);
        run_decode_exactness_case("ScatteredSliceTies",     16, nb, 512, DistKind::ScatteredSliceTies,     0, false, 50000ULL + nb);
        run_decode_exactness_case("ExactHiBoundary",        4,  nb, 512, DistKind::ExactHiBoundary,        0, true,  60000ULL + nb);
        run_decode_exactness_case("SparseSharpZipf",        8,  nb, 512, DistKind::SparseSharpZipf,        0, false, 70000ULL + nb);
        run_decode_exactness_case("NaNAndInfAdversarial",   6,  nb, 512, DistKind::NaNAndInfAdversarial,   0, true,  75000ULL + nb);
    }
    // Unaligned srow offsets (+1, +3, +5, +7, +8 halfs -> exercises scalar AND 16B-only AND 32B paths) + odd B_budget
    const int offs[5] = { 1, 3, 5, 7, 8 };
    for (int off : offs) {
        run_decode_exactness_case("Unaligned_1M_Real",  4, 251245, 512, DistKind::RealisticQwen4,         off, true,  81000ULL + off);
        run_decode_exactness_case("Unaligned_1M_Heavy", 3, 251245, 512, DistKind::HeavyCollisionWithGtLo, off, false, 82000ULL + off);
        run_decode_exactness_case("Unaligned_8K_NaN",   4, 8192,   512, DistKind::NaNAndInfAdversarial,   off, true,  83000ULL + off);
    }
    run_decode_exactness_case("OddB17_1M_Heavy",   4, 251245, 17,  DistKind::HeavyCollisionWithGtLo, 3, true,  84001ULL);
    run_decode_exactness_case("OddB127_8K_AllEq",  4, 8192,   127, DistKind::AllEqualZeroMix,        1, false, 84002ULL);
    run_decode_exactness_case("OddB300_502K_NaN",  6, 125527, 300, DistKind::NaNAndInfAdversarial,   8, true,  84003ULL);
    if (g_failures == 0) std::printf("  [PASS] All Decode QSA_TOPK exactness & adversarial cases passed (0 mismatches)\n");

    // Gate 2: Prefill Grouped Top-K exactness & adversarial matrix (G=2 and G=4)
    std::printf("\n=== Gate 2: Prefill Grouped Top-K Exactness & Adversarial Matrix (G=2, G=4) ===\n");
    const int pf_ts[]  = { 1, 5, 64, 512, 513, 1408, 1412 }; // T_grp=1,2,16,128,129,352,353 for G=4!
    const int pf_nbs[] = { 256, 511, 512, 513, 8192, 22195, 125527 };
    for (int T : pf_ts) {
        for (int nb : pf_nbs) {
            if (T >= 1408 && nb >= 125527) continue; // keep host CPU ref brisk
            run_prefill_grouped_exactness_case<4>("RealG4", T, nb, 512, DistKind::RealisticQwen4, 0, false, 91000ULL + T + nb);
            run_prefill_grouped_exactness_case<2>("RealG2", T, nb, 512, DistKind::RealisticQwen4, 0, false, 92000ULL + T + nb);
        }
    }
    // Adversarial matrix on Split-K (T_grp=128) AND 1-CTA (T_grp=360) AND 1M (NB=251245)!
    run_prefill_grouped_exactness_case<4>("1M_SplitK_Real",       512, 251245, 512, DistKind::RealisticQwen4,         0, true,  93001ULL);
    run_prefill_grouped_exactness_case<4>("1M_SplitK_Narrow",     512, 251245, 512, DistKind::NarrowUniformTail,      0, false, 93002ULL);
    run_prefill_grouped_exactness_case<4>("1M_SplitK_HeavyGtLo",  128, 251245, 512, DistKind::HeavyCollisionWithGtLo, 0, true,  93003ULL);
    run_prefill_grouped_exactness_case<4>("1M_SplitK_AllEq",      128, 251245, 512, DistKind::AllEqualZeroMix,        3, true,  93004ULL);
    run_prefill_grouped_exactness_case<4>("1M_SplitK_NaNInf",     128, 251245, 512, DistKind::NaNAndInfAdversarial,   8, true,  93005ULL);
    run_prefill_grouped_exactness_case<4>("1M_SplitK_ExactHi",    128, 251245, 512, DistKind::ExactHiBoundary,        1, false, 93006ULL);
    run_prefill_grouped_exactness_case<2>("502K_SplitK_OddB17",   65,  125527, 17,  DistKind::HeavyCollisionWithGtLo, 5, true,  93007ULL);
    run_prefill_grouped_exactness_case<4>("88K_1CTA_HeavyGtLo",   1440, 22195, 512, DistKind::HeavyCollisionWithGtLo, 0, true,  93008ULL);
    run_prefill_grouped_exactness_case<4>("88K_1CTA_NaNInf",      1440, 22195, 300, DistKind::NaNAndInfAdversarial,   7, true,  93009ULL);
    run_prefill_grouped_exactness_case<2>("88K_1CTA_AllEq",       722,  22195, 512, DistKind::AllEqualZeroMix,        3, true,  93010ULL);
    if (g_failures == 0) std::printf("  [PASS] All Prefill Grouped Top-K exactness & adversarial cases passed (0 mismatches)\n");

    // Gate 3: 10x CUDA Graph determinism & boundary transitions
    run_graph_boundary_and_determinism_tests();

    // Gate 4: Paired ABBA Cold-L2 & Warm-L2 Benchmarks
    run_benchmarks();

    std::printf("\n============================================================\n");
    if (g_failures == 0) {
        std::printf("ALL WAVE Z2a GATES PASSED (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "WAVE Z2a GATES FAILED (%d failures)\n", g_failures);
    return 1;
}
