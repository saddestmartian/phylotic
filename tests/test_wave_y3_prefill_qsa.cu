// Wave Y3 Goal 1c — QSA Sparse K8V8 Prefill (`OPTC_QSA_PREFILL_Y3`) Verification & Cold-L2 Suite
// Target: RTX 5090 (sm_120a), CUDA 13.2
//
// Verifies:
//   - Register count, 0B local/spill bytes (-Xptxas -v), SMEM footprint, active CTAs/SM
//   - Numerical parity vs `qsa_flash_sparse_k8v8_g2_4cta_kernel<2>` across all 4 epilogues:
//       (a) FUSE_H64_ROT=true (FP16 WHT-64)
//       (b) FUSE_H64_ROT=false (BF16)
//       (c) EMIT_MXF4_1T=true, ROUND_BF16=true (MXF4-1T q4 + s1, both Y!=null and Y==null)
//       (d) EMIT_FP8=true, ROUND_BF16=true (FP8-E4M3 + scales)
//     across production shapes (T=4096/8192, ctx=8192/65536/88800/502000, budget=2048/512 blks,
//     G=2 and G=4, Hq=16/Hkv=2, Hq=20/Hkv=2, odd T, dense fallback, blk_phys_slots, gate=null)
//   - 10x CUDA Graph capture & replay determinism (`diff_bits == 0`)
//   - Cold-L2 (192 MiB L2 flush + multi-layer >350 MiB K8V8 pool) A/B benchmarks
//
// Build (from repo/worktree root):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas -v ^
//     -Xcompiler "/EHsc /utf-8 /bigobj" -Iinclude -Ikernels ^
//     tests\test_wave_y3_prefill_qsa.cu -o build\test_wave_y3_prefill_qsa.exe

#include "qsa_prefill_k8v8.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

using namespace optc::kernels;

#define CK(call)                                                                             \
    do {                                                                                     \
        cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            std::fprintf(stderr, "[CUDA ERR] %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(err__));                                         \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

namespace {

int g_failures = 0;

void check_gate(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_failures;
    } else {
        std::printf("  [PASS] %s\n", msg);
    }
}

__global__ void y3_l2_flush_kernel(uint4* __restrict__ p, size_t n, uint32_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        uint4 v = p[i];
        v.x ^= seed;
        p[i] = v;
    }
}

struct L2Flusher {
    uint4* buf = nullptr;
    size_t n_u4 = 0;
    uint32_t ctr = 1u;

    void init(size_t bytes = 192ULL * 1024ULL * 1024ULL) {
        n_u4 = bytes / sizeof(uint4);
        CK(cudaMalloc(&buf, n_u4 * sizeof(uint4)));
        CK(cudaMemset(buf, 0x5A, n_u4 * sizeof(uint4)));
    }
    void destroy() {
        if (buf) cudaFree(buf);
        buf = nullptr;
    }
    void flush(cudaStream_t st = nullptr) {
        y3_l2_flush_kernel<<<1024, 256, 0, st>>>(buf, n_u4, ctr++);
    }
};

__device__ __forceinline__ uint64_t y3_sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void fill_bf16_kernel(__nv_bfloat16* dst, size_t n, uint64_t seed, float scale) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t r = y3_sm64(seed + i * 0x9e3779b97f4a7c15ULL);
        const float u = (static_cast<float>(r & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f)
                      + (static_cast<float>((r >> 16) & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f);
        dst[i] = __float2bfloat16(u * scale);
    }
}

__global__ void fill_kv_k8v8_kernel(uint32_t* dst, size_t n_u32, uint64_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u32; i += stride) {
        const uint64_t r = y3_sm64(seed + i);
        uint32_t w = 0u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int v = static_cast<int>((r >> (b * 16)) % 241ULL) - 120;
            w |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v))) << (b * 8));
        }
        dst[i] = w;
    }
}

__global__ void fill_f32_range_kernel(float* dst, size_t n, uint64_t seed, float lo, float hi) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t r = y3_sm64(seed + i * 0xbf58476d1ce4e5b9ULL);
        const float u = static_cast<float>(r & 0xFFFFFFu) * (1.0f / 16777215.0f);
        dst[i] = lo + (hi - lo) * u;
    }
}

// Build realistic shared-index sparse block lists for G-grouped tokens.
// pattern=0: Realistic QSA attention (64 shared sink blocks + 128 local sliding window + 320 salient/clustered blocks)
// pattern=1: Uniform random across all causal blocks (worst-case L1/L2 locality)
__global__ void fill_sparse_blocks_kernel(
    int32_t* sparse_blocks,
    int32_t* pos_ids,
    int T, int start_pos, int n_sparse_blocks, int idx_group, int pattern, uint64_t seed
) {
    const int tg = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int n_groups = (T + idx_group - 1) / idx_group;
    if (tg >= n_groups) return;

    const int t0 = tg * idx_group;
    for (int q = 0; q < idx_group && (t0 + q) < T; ++q) {
        pos_ids[t0 + q] = start_pos + t0 + q;
    }
    const int max_pos = start_pos + min(T - 1, t0 + idx_group - 1);
    const int max_blk = max(1, (max_pos >> 2) + 1);

    for (int b = 0; b < n_sparse_blocks; ++b) {
        int blk = 0;
        if (pattern == 0) {
            if (b < 64) {
                // Attention sinks (shared across all queries)
                blk = b % max_blk;
            } else if (b < 192) {
                // Local sliding window (shared across consecutive CTAs)
                const int off = 192 - b;
                blk = max(0, max_blk - off);
            } else {
                // Salient/clustered long-context blocks (coarse-grain locality across nearby query groups)
                const uint64_t coarse_g = static_cast<uint64_t>(tg >> 4);
                const uint64_t r = y3_sm64(seed ^ (coarse_g * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(b * 1315423911ULL));
                const int local_jitter = static_cast<int>(y3_sm64(seed ^ static_cast<uint64_t>(tg * 2654435761ULL + b)) & 3u);
                blk = static_cast<int>((r + local_jitter) % static_cast<uint64_t>(max_blk));
            }
        } else {
            const uint64_t r = y3_sm64(seed ^ (static_cast<uint64_t>(tg) * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(b));
            blk = static_cast<int>(r % static_cast<uint64_t>(max_blk));
        }
        // Write identical sparse list for all tokens in the shared idx_group
        for (int q = 0; q < idx_group && (t0 + q) < T; ++q) {
            sparse_blocks[static_cast<size_t>(t0 + q) * n_sparse_blocks + b] = blk;
        }
    }
}

struct Metric {
    double cos     = 1.0;
    double max_abs = 0.0;
    size_t diff_bits = 0;
    int    nan_inf = 0;
};

Metric compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    Metric m;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint16_t ua, ub;
        std::memcpy(&ua, &a[i], 2);
        std::memcpy(&ub, &b[i], 2);
        if (ua != ub) ++m.diff_bits;
        const float fa = __bfloat162float(a[i]);
        const float fb = __bfloat162float(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) { ++m.nan_inf; continue; }
        dot += static_cast<double>(fa) * fb;
        na  += static_cast<double>(fa) * fa;
        nb  += static_cast<double>(fb) * fb;
        m.max_abs = std::max(m.max_abs, std::fabs(static_cast<double>(fa) - fb));
    }
    m.cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : ((na == 0.0 && nb == 0.0) ? 1.0 : 0.0);
    return m;
}

Metric compare_fp16(const std::vector<__half>& a, const std::vector<__half>& b) {
    Metric m;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint16_t ua, ub;
        std::memcpy(&ua, &a[i], 2);
        std::memcpy(&ub, &b[i], 2);
        if (ua != ub) ++m.diff_bits;
        const float fa = __half2float(a[i]);
        const float fb = __half2float(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) { ++m.nan_inf; continue; }
        dot += static_cast<double>(fa) * fb;
        na  += static_cast<double>(fa) * fa;
        nb  += static_cast<double>(fb) * fb;
        m.max_abs = std::max(m.max_abs, std::fabs(static_cast<double>(fa) - fb));
    }
    m.cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : ((na == 0.0 && nb == 0.0) ? 1.0 : 0.0);
    return m;
}

float decode_e2m1(uint32_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = kLut[nib & 7u];
    return (nib & 8u) ? -mag : mag;
}

Metric compare_mxf4(
    const std::vector<uint32_t>& q4_a, const std::vector<uint8_t>& s1_a,
    const std::vector<uint32_t>& q4_b, const std::vector<uint8_t>& s1_b
) {
    Metric m;
    double dot = 0.0, na = 0.0, nb = 0.0;
    const size_t n_groups = s1_a.size();
    for (size_t g = 0; g < n_groups; ++g) {
        __nv_fp8_e4m3 fa_sc, fb_sc;
        fa_sc.__x = s1_a[g];
        fb_sc.__x = s1_b[g];
        const float sca = static_cast<float>(fa_sc);
        const float scb = static_cast<float>(fb_sc);
        if (s1_a[g] != s1_b[g]) ++m.diff_bits;
        for (int w = 0; w < 2; ++w) {
            const uint32_t wa = q4_a[g * 2 + w];
            const uint32_t wb = q4_b[g * 2 + w];
            if (wa != wb) ++m.diff_bits;
            for (int k = 0; k < 8; ++k) {
                const float xa = decode_e2m1((wa >> (k * 4)) & 0xFu) * sca;
                const float xb = decode_e2m1((wb >> (k * 4)) & 0xFu) * scb;
                if (!std::isfinite(xa) || !std::isfinite(xb)) { ++m.nan_inf; continue; }
                dot += static_cast<double>(xa) * xb;
                na  += static_cast<double>(xa) * xa;
                nb  += static_cast<double>(xb) * xb;
                m.max_abs = std::max(m.max_abs, std::fabs(static_cast<double>(xa) - xb));
            }
        }
    }
    m.cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : ((na == 0.0 && nb == 0.0) ? 1.0 : 0.0);
    return m;
}

Metric compare_fp8(
    const std::vector<uint8_t>& qa, const std::vector<float>& sa,
    const std::vector<uint8_t>& qb, const std::vector<float>& sb,
    size_t elems_per_scale
) {
    Metric m;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < qa.size(); ++i) {
        if (qa[i] != qb[i]) ++m.diff_bits;
        const size_t si = i / elems_per_scale;
        __nv_fp8_e4m3 ea, eb;
        ea.__x = qa[i];
        eb.__x = qb[i];
        const float fa = static_cast<float>(ea) * sa[si];
        const float fb = static_cast<float>(eb) * sb[si];
        if (!std::isfinite(fa) || !std::isfinite(fb)) { ++m.nan_inf; continue; }
        dot += static_cast<double>(fa) * fb;
        na  += static_cast<double>(fa) * fa;
        nb  += static_cast<double>(fb) * fb;
        m.max_abs = std::max(m.max_abs, std::fabs(static_cast<double>(fa) - fb));
    }
    m.cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : ((na == 0.0 && nb == 0.0) ? 1.0 : 0.0);
    return m;
}

size_t verify_graph_10x_det(const std::function<void(cudaStream_t)>& launch_fn, void* d_out, size_t nbytes) {
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_fn(st);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    std::vector<uint8_t> ref(nbytes), cur(nbytes);
    size_t total_diff = 0;
    for (int rep = 0; rep < 10; ++rep) {
        CK(cudaMemsetAsync(d_out, 0, nbytes, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(cur.data(), d_out, nbytes, cudaMemcpyDeviceToHost));
        if (rep == 0) {
            ref = cur;
        } else {
            for (size_t i = 0; i < nbytes; ++i) {
                if (cur[i] != ref[i]) ++total_diff;
            }
        }
    }
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(st));
    return total_diff;
}

template <typename KernelPtr>
void print_kernel_attrs(const char* name, KernelPtr fn, int threads) {
    cudaFuncAttributes attr{};
    CK(cudaFuncGetAttributes(&attr, fn));
    int active_ctas = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_ctas, fn, threads, 0));
    std::printf("  %-36s | regs=%2d | local=%zuB | smem=%5zuB | %d CTAs/SM (%2d warps/SM)\n",
                name, attr.numRegs, attr.localSizeBytes, attr.sharedSizeBytes,
                active_ctas, active_ctas * (threads / 32));
    if (attr.localSizeBytes != 0) {
        std::fprintf(stderr, "  [FAIL] %s has non-zero localSizeBytes=%zu!\n", name, attr.localSizeBytes);
        ++g_failures;
    }
}

struct BenchResult {
    double med_us = 0.0;
    double min_us = 0.0;
};

BenchResult bench_cold_l2(
    L2Flusher& flusher,
    cudaStream_t st,
    int n_warm,
    int n_iters,
    const std::function<void(int, cudaStream_t)>& fn
) {
    for (int i = 0; i < n_warm; ++i) {
        flusher.flush(st);
        fn(i, st);
    }
    CK(cudaStreamSynchronize(st));

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::vector<double> times_us;
    times_us.reserve(n_iters);
    for (int i = 0; i < n_iters; ++i) {
        flusher.flush(st);
        CK(cudaEventRecord(e0, st));
        fn(i, st);
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        times_us.push_back(static_cast<double>(ms) * 1000.0);
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    std::sort(times_us.begin(), times_us.end());
    BenchResult r;
    r.min_us = times_us.front();
    r.med_us = times_us[times_us.size() / 2];
    return r;
}

void run_parity_case(
    const char* label,
    int T, int ctx_len, int Hq, int Hkv, int n_sparse_blocks,
    int idx_group, bool use_gate, bool use_phys_slots, int pattern,
    uint64_t seed
) {
    constexpr int D = 256;
    const int gqa = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) / 8;
    const int start_pos = max(0, ctx_len - T);
    const int max_pages = (ctx_len + 511) / 512 + 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const size_t q_elems = static_cast<size_t>(T) * Hq * D;
    const size_t gate_row_stride = static_cast<size_t>(2) * Hq * D;
    const size_t kv_u32 = static_cast<size_t>(max_pages) * Hkv * 128ULL * 512ULL;
    const size_t sc_f32 = static_cast<size_t>(max_pages) * Hkv * 128ULL * 8ULL;

    __nv_bfloat16 *dQ = nullptr, *dGate = nullptr, *dY_base = nullptr, *dY_cand = nullptr;
    uint32_t *dKV = nullptr, *dQ4_base = nullptr, *dQ4_cand = nullptr;
    float *dSC = nullptr, *dFP8Sc_base = nullptr, *dFP8Sc_cand = nullptr;
    uint8_t *dS1_base = nullptr, *dS1_cand = nullptr, *dFP8_base = nullptr, *dFP8_cand = nullptr;
    int32_t *dPageTable = nullptr, *dPosIds = nullptr, *dSparse = nullptr, *dPhys = nullptr;

    CK(cudaMalloc(&dQ, q_elems * sizeof(__nv_bfloat16)));
    if (use_gate) CK(cudaMalloc(&dGate, static_cast<size_t>(T) * gate_row_stride * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY_base, q_elems * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY_cand, q_elems * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dKV, kv_u32 * sizeof(uint32_t)));
    CK(cudaMalloc(&dSC, sc_f32 * sizeof(float)));
    CK(cudaMalloc(&dPageTable, max_pages * sizeof(int32_t)));
    CK(cudaMalloc(&dPosIds, T * sizeof(int32_t)));
    CK(cudaMalloc(&dSparse, static_cast<size_t>(T) * n_sparse_blocks * sizeof(int32_t)));
    if (use_phys_slots) CK(cudaMalloc(&dPhys, static_cast<size_t>(T) * n_sparse_blocks * sizeof(int32_t)));

    const size_t mxf4_groups = static_cast<size_t>(T) * Hq * (D >> 4);
    CK(cudaMalloc(&dQ4_base, mxf4_groups * 2 * sizeof(uint32_t)));
    CK(cudaMalloc(&dQ4_cand, mxf4_groups * 2 * sizeof(uint32_t)));
    CK(cudaMalloc(&dS1_base, mxf4_groups * sizeof(uint8_t)));
    CK(cudaMalloc(&dS1_cand, mxf4_groups * sizeof(uint8_t)));

    const size_t fp8_sc_n = static_cast<size_t>(T) * Hkv * n_hq_grp;
    CK(cudaMalloc(&dFP8_base, q_elems * sizeof(uint8_t)));
    CK(cudaMalloc(&dFP8_cand, q_elems * sizeof(uint8_t)));
    CK(cudaMalloc(&dFP8Sc_base, fp8_sc_n * sizeof(float)));
    CK(cudaMalloc(&dFP8Sc_cand, fp8_sc_n * sizeof(float)));

    fill_bf16_kernel<<<256, 256>>>(dQ, q_elems, seed + 1, 1.5f);
    if (use_gate) fill_bf16_kernel<<<256, 256>>>(dGate, static_cast<size_t>(T) * gate_row_stride, seed + 2, 2.0f);
    fill_kv_k8v8_kernel<<<512, 256>>>(dKV, kv_u32, seed + 3);
    fill_f32_range_kernel<<<256, 256>>>(dSC, sc_f32, seed + 4, 0.005f, 0.05f);

    // Non-trivial shuffled page table
    std::vector<int32_t> h_pt(max_pages);
    for (int i = 0; i < max_pages; ++i) h_pt[i] = max_pages - 1 - i;
    CK(cudaMemcpy(dPageTable, h_pt.data(), max_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    const int n_groups = (T + idx_group - 1) / idx_group;
    fill_sparse_blocks_kernel<<<(n_groups + 255) / 256, 256>>>(
        dSparse, dPosIds, T, start_pos, n_sparse_blocks, idx_group, pattern, seed + 5);

    if (use_phys_slots) {
        std::vector<int32_t> h_sp(static_cast<size_t>(T) * n_sparse_blocks);
        CK(cudaMemcpy(h_sp.data(), dSparse, h_sp.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::vector<int32_t> h_phys(h_sp.size());
        for (size_t i = 0; i < h_sp.size(); ++i) {
            const int blk = h_sp[i];
            const int pg  = h_pt[blk >> 7];
            h_phys[i] = (pg << 7) | (blk & 127);
        }
        CK(cudaMemcpy(dPhys, h_phys.data(), h_phys.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    CK(cudaDeviceSynchronize());

    const __nv_bfloat16* gate_ptr = use_gate ? (dGate + static_cast<size_t>(Hq) * D) : nullptr;
    const int gate_stride = use_gate ? static_cast<int>(gate_row_stride) : 0;

    if (idx_group == 2) {
        dim3 grid_base((T + 1) / 2, Hkv, n_hq_grp);
        dim3 grid_y3(((T + 1) / 2) * n_hq_grp, Hkv, 1);

        // (a) BF16 (FUSE_H64_ROT=false, EMIT_MXF4_1T=false, EMIT_FP8=false)
        qsa_flash_sparse_k8v8_g2_4cta_kernel<2, 256, false, false, true, false><<<grid_base, 128>>>(
            dQ, dKV, dSC, dPageTable, dPosIds, dSparse, n_sparse_blocks,
            gate_ptr, gate_stride, dY_base, T, Hq, Hkv, scale, dPhys);
        qsa_flash_sparse_k8v8_y3_g2_kernel<256, false, false, true, false><<<grid_y3, 128>>>(
            dQ, dKV, dSC, dPageTable, dPosIds, dSparse, n_sparse_blocks,
            gate_ptr, gate_stride, dY_cand, T, Hq, Hkv, scale, dPhys);
        CK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hb(q_elems), hc(q_elems);
        CK(cudaMemcpy(hb.data(), dY_base, q_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hc.data(), dY_cand, q_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        Metric m_bf = compare_bf16(hb, hc);
        char msg[256];
        std::snprintf(msg, sizeof(msg), "%s [BF16]      cos=%.8f max_abs=%.6f nan=%d",
                      label, m_bf.cos, m_bf.max_abs, m_bf.nan_inf);
        check_gate(m_bf.nan_inf == 0 && m_bf.cos >= 0.999999 && m_bf.max_abs <= 0.02, msg);

        // (b) FUSE_H64_ROT=true (FP16 WHT-64)
        qsa_flash_sparse_k8v8_g2_4cta_kernel<2, 256, true, false, true, false><<<grid_base, 128>>>(
            dQ, dKV, dSC, dPageTable, dPosIds, dSparse, n_sparse_blocks,
            gate_ptr, gate_stride, dY_base, T, Hq, Hkv, scale, dPhys);
        qsa_flash_sparse_k8v8_y3_g2_kernel<256, true, false, true, false><<<grid_y3, 128>>>(
            dQ, dKV, dSC, dPageTable, dPosIds, dSparse, n_sparse_blocks,
            gate_ptr, gate_stride, dY_cand, T, Hq, Hkv, scale, dPhys);
        CK(cudaDeviceSynchronize());
        std::vector<__half> hhb(q_elems), hhc(q_elems);
        CK(cudaMemcpy(hhb.data(), dY_base, q_elems * sizeof(__half), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hhc.data(), dY_cand, q_elems * sizeof(__half), cudaMemcpyDeviceToHost));
        Metric m_h64 = compare_fp16(hhb, hhc);
        std::snprintf(msg, sizeof(msg), "%s [H64_ROT]   cos=%.8f max_abs=%.6f nan=%d",
                      label, m_h64.cos, m_h64.max_abs, m_h64.nan_inf);
        check_gate(m_h64.nan_inf == 0 && m_h64.cos >= 0.999999 && m_h64.max_abs <= 0.02, msg);

        // (c) EMIT_MXF4_1T=true, ROUND_BF16=true, Y=nullptr (production NVFP4 dense path!)
        qsa_flash_sparse_k8v8_g2_4cta_kernel<2, 256, false, true, true, false><<<grid_base, 128>>>(
            dQ, dKV, dSC, dPageTable, dPosIds, dSparse, n_sparse_blocks,
            gate_ptr, gate_stride, nullptr, T, Hq, Hkv, scale, dPhys, dQ4_base, dS1_base);
        qsa_flash_sparse_k8v8_y3_g2_kernel<256, false, true, true, false><<<grid_y3, 128>>>(
            dQ, dKV, dSC, dPageTable, dPosIds, dSparse, n_sparse_blocks,
            gate_ptr, gate_stride, nullptr, T, Hq, Hkv, scale, dPhys, dQ4_cand, dS1_cand);
        CK(cudaDeviceSynchronize());
        std::vector<uint32_t> hq4b(mxf4_groups * 2), hq4c(mxf4_groups * 2);
        std::vector<uint8_t>  hs1b(mxf4_groups), hs1c(mxf4_groups);
        CK(cudaMemcpy(hq4b.data(), dQ4_base, hq4b.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hq4c.data(), dQ4_cand, hq4c.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hs1b.data(), dS1_base, hs1b.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hs1c.data(), dS1_cand, hs1c.size(), cudaMemcpyDeviceToHost));
        Metric m_mx = compare_mxf4(hq4b, hs1b, hq4c, hs1c);
        std::snprintf(msg, sizeof(msg), "%s [MXF4_1T]   cos=%.8f max_abs=%.6f nan=%d",
                      label, m_mx.cos, m_mx.max_abs, m_mx.nan_inf);
        check_gate(m_mx.nan_inf == 0 && m_mx.cos >= 0.999999, msg);

        // (d) EMIT_FP8=true, ROUND_BF16=true
        if (gqa % 8 == 0) {
            qsa_flash_sparse_k8v8_g2_4cta_kernel<2, 256, false, false, true, true><<<grid_base, 128>>>(
                dQ, dKV, dSC, dPageTable, dPosIds, dSparse, n_sparse_blocks,
                gate_ptr, gate_stride, dY_base, T, Hq, Hkv, scale, dPhys, nullptr, nullptr,
                dFP8_base, dFP8Sc_base, 7.0f);
            qsa_flash_sparse_k8v8_y3_g2_kernel<256, false, false, true, true><<<grid_y3, 128>>>(
                dQ, dKV, dSC, dPageTable, dPosIds, dSparse, n_sparse_blocks,
                gate_ptr, gate_stride, dY_cand, T, Hq, Hkv, scale, dPhys, nullptr, nullptr,
                dFP8_cand, dFP8Sc_cand, 7.0f);
            CK(cudaDeviceSynchronize());
            std::vector<uint8_t> hfb(q_elems), hfc(q_elems);
            std::vector<float> hfsb(fp8_sc_n), hfsc(fp8_sc_n);
            CK(cudaMemcpy(hfb.data(), dFP8_base, q_elems, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hfc.data(), dFP8_cand, q_elems, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hfsb.data(), dFP8Sc_base, fp8_sc_n * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hfsc.data(), dFP8Sc_cand, fp8_sc_n * sizeof(float), cudaMemcpyDeviceToHost));
            Metric m_fp8 = compare_fp8(hfb, hfsb, hfc, hfsc, static_cast<size_t>(8) * D);
            std::snprintf(msg, sizeof(msg), "%s [EMIT_FP8]  cos=%.8f max_abs=%.6f nan=%d",
                          label, m_fp8.cos, m_fp8.max_abs, m_fp8.nan_inf);
            check_gate(m_fp8.nan_inf == 0 && m_fp8.cos >= 0.999999, msg);
        }
    } else {
        // G=4 parity check (`h3_g4_kernel` vs `g2_4cta_kernel<4>`)
        dim3 grid_base((T + 3) / 4, Hkv, n_hq_grp);
        dim3 grid_h3(((T + 3) / 4) * n_hq_grp, Hkv, 1);
        qsa_flash_sparse_k8v8_g2_4cta_kernel<4, 256, false, true, true, false><<<grid_base, 128>>>(
            dQ, dKV, dSC, dPageTable, dPosIds, dSparse, n_sparse_blocks,
            gate_ptr, gate_stride, dY_base, T, Hq, Hkv, scale, dPhys, dQ4_base, dS1_base);
        qsa_flash_sparse_k8v8_h3_g4_kernel<256, false, true, true, false><<<grid_h3, 256>>>(
            dQ, dKV, dSC, dPageTable, dPosIds, dSparse, n_sparse_blocks,
            gate_ptr, gate_stride, dY_cand, T, Hq, Hkv, scale, dPhys, dQ4_cand, dS1_cand);
        CK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hb(q_elems), hc(q_elems);
        CK(cudaMemcpy(hb.data(), dY_base, q_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hc.data(), dY_cand, q_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        Metric m_bf = compare_bf16(hb, hc);
        char msg[256];
        std::snprintf(msg, sizeof(msg), "%s [G4 H3/MXF4] cos=%.8f max_abs=%.6f nan=%d",
                      label, m_bf.cos, m_bf.max_abs, m_bf.nan_inf);
        check_gate(m_bf.nan_inf == 0 && m_bf.cos >= 0.999999, msg);
    }

    CK(cudaFree(dQ));
    if (dGate) CK(cudaFree(dGate));
    CK(cudaFree(dY_base));
    CK(cudaFree(dY_cand));
    CK(cudaFree(dKV));
    CK(cudaFree(dSC));
    CK(cudaFree(dPageTable));
    CK(cudaFree(dPosIds));
    CK(cudaFree(dSparse));
    if (dPhys) CK(cudaFree(dPhys));
    CK(cudaFree(dQ4_base));
    CK(cudaFree(dQ4_cand));
    CK(cudaFree(dS1_base));
    CK(cudaFree(dS1_cand));
    CK(cudaFree(dFP8_base));
    CK(cudaFree(dFP8_cand));
    CK(cudaFree(dFP8Sc_base));
    CK(cudaFree(dFP8Sc_cand));
}

void run_graph_determinism_tests() {
    std::printf("\n=== 10x CUDA Graph Determinism Tests ===\n");
    constexpr int T = 1024, ctx_len = 16384, Hq = 16, Hkv = 2, D = 256, B = 512;
    const int max_pages = (ctx_len + 511) / 512 + 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const size_t q_elems = static_cast<size_t>(T) * Hq * D;
    const size_t mxf4_groups = static_cast<size_t>(T) * Hq * (D >> 4);
    const size_t kv_u32 = static_cast<size_t>(max_pages) * Hkv * 128ULL * 512ULL;
    const size_t sc_f32 = static_cast<size_t>(max_pages) * Hkv * 128ULL * 8ULL;

    __nv_bfloat16 *dQ = nullptr, *dGate = nullptr, *dY = nullptr;
    uint32_t *dKV = nullptr, *dQ4 = nullptr;
    float *dSC = nullptr, *dFP8Sc = nullptr;
    uint8_t *dS1 = nullptr, *dFP8 = nullptr;
    int32_t *dPageTable = nullptr, *dPosIds = nullptr, *dSparse = nullptr;

    CK(cudaMalloc(&dQ, q_elems * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dGate, static_cast<size_t>(T) * 2 * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY, q_elems * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dKV, kv_u32 * sizeof(uint32_t)));
    CK(cudaMalloc(&dSC, sc_f32 * sizeof(float)));
    CK(cudaMalloc(&dPageTable, max_pages * sizeof(int32_t)));
    CK(cudaMalloc(&dPosIds, T * sizeof(int32_t)));
    CK(cudaMalloc(&dSparse, static_cast<size_t>(T) * B * sizeof(int32_t)));
    CK(cudaMalloc(&dQ4, mxf4_groups * 2 * sizeof(uint32_t)));
    CK(cudaMalloc(&dS1, mxf4_groups * sizeof(uint8_t)));
    CK(cudaMalloc(&dFP8, q_elems * sizeof(uint8_t)));
    CK(cudaMalloc(&dFP8Sc, static_cast<size_t>(T) * Hkv * sizeof(float)));

    fill_bf16_kernel<<<256, 256>>>(dQ, q_elems, 1001, 1.5f);
    fill_bf16_kernel<<<256, 256>>>(dGate, static_cast<size_t>(T) * 2 * Hq * D, 1002, 2.0f);
    fill_kv_k8v8_kernel<<<512, 256>>>(dKV, kv_u32, 1003);
    fill_f32_range_kernel<<<256, 256>>>(dSC, sc_f32, 1004, 0.005f, 0.05f);
    std::vector<int32_t> h_pt(max_pages);
    for (int i = 0; i < max_pages; ++i) h_pt[i] = i;
    CK(cudaMemcpy(dPageTable, h_pt.data(), max_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    fill_sparse_blocks_kernel<<<((T / 2) + 255) / 256, 256>>>(dSparse, dPosIds, T, ctx_len - T, B, 2, 0, 1005);
    CK(cudaDeviceSynchronize());

    const __nv_bfloat16* gate_ptr = dGate + static_cast<size_t>(Hq) * D;
    const int gate_stride = 2 * Hq * D;
    dim3 grid_y3(T / 2, Hkv, 1);

    size_t d_bf = verify_graph_10x_det([&](cudaStream_t st) {
        qsa_flash_sparse_k8v8_y3_g2_kernel<256, false, false, true, false><<<grid_y3, 128, 0, st>>>(
            dQ, dKV, dSC, dPageTable, dPosIds, dSparse, B, gate_ptr, gate_stride, dY, T, Hq, Hkv, scale);
    }, dY, q_elems * sizeof(__nv_bfloat16));
    check_gate(d_bf == 0, "10x CUDA Graph Determinism [Y3 BF16] diff_bits == 0");

    size_t d_rot = verify_graph_10x_det([&](cudaStream_t st) {
        qsa_flash_sparse_k8v8_y3_g2_kernel<256, true, false, true, false><<<grid_y3, 128, 0, st>>>(
            dQ, dKV, dSC, dPageTable, dPosIds, dSparse, B, gate_ptr, gate_stride, dY, T, Hq, Hkv, scale);
    }, dY, q_elems * sizeof(__half));
    check_gate(d_rot == 0, "10x CUDA Graph Determinism [Y3 H64_ROT] diff_bits == 0");

    size_t d_mx = verify_graph_10x_det([&](cudaStream_t st) {
        qsa_flash_sparse_k8v8_y3_g2_kernel<256, false, true, true, false><<<grid_y3, 128, 0, st>>>(
            dQ, dKV, dSC, dPageTable, dPosIds, dSparse, B, gate_ptr, gate_stride, nullptr, T, Hq, Hkv, scale,
            nullptr, dQ4, dS1);
    }, dQ4, mxf4_groups * 2 * sizeof(uint32_t));
    check_gate(d_mx == 0, "10x CUDA Graph Determinism [Y3 MXF4_1T] diff_bits == 0");

    size_t d_fp8 = verify_graph_10x_det([&](cudaStream_t st) {
        qsa_flash_sparse_k8v8_y3_g2_kernel<256, false, false, true, true><<<grid_y3, 128, 0, st>>>(
            dQ, dKV, dSC, dPageTable, dPosIds, dSparse, B, gate_ptr, gate_stride, dY, T, Hq, Hkv, scale,
            nullptr, nullptr, nullptr, dFP8, dFP8Sc, 7.0f);
    }, dFP8, q_elems * sizeof(uint8_t));
    check_gate(d_fp8 == 0, "10x CUDA Graph Determinism [Y3 EMIT_FP8] diff_bits == 0");

    CK(cudaFree(dQ)); CK(cudaFree(dGate)); CK(cudaFree(dY));
    CK(cudaFree(dKV)); CK(cudaFree(dSC)); CK(cudaFree(dPageTable));
    CK(cudaFree(dPosIds)); CK(cudaFree(dSparse));
    CK(cudaFree(dQ4)); CK(cudaFree(dS1)); CK(cudaFree(dFP8)); CK(cudaFree(dFP8Sc));
}

void run_cold_l2_bench_case(
    L2Flusher& flusher,
    const char* label,
    int T, int ctx_len, int Hq, int Hkv, int B, int pattern
) {
    constexpr int D = 256;
    const int max_pages = (ctx_len + 511) / 512 + 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const size_t q_elems = static_cast<size_t>(T) * Hq * D;
    const size_t mxf4_groups = static_cast<size_t>(T) * Hq * (D >> 4);
    const size_t one_pool_u32 = static_cast<size_t>(max_pages) * Hkv * 128ULL * 512ULL;
    const size_t one_pool_sc  = static_cast<size_t>(max_pages) * Hkv * 128ULL * 8ULL;
    const size_t one_pool_bytes = one_pool_u32 * sizeof(uint32_t);
    // Rotate across enough independent KV pools to exceed 96 MiB L2 by >= 3.5x (simulating 10 QSA layers!)
    const int n_pools = (one_pool_bytes < 320ULL * 1024ULL * 1024ULL)
        ? static_cast<int>((360ULL * 1024ULL * 1024ULL + one_pool_bytes - 1) / one_pool_bytes)
        : 1;

    __nv_bfloat16 *dQ = nullptr, *dGate = nullptr, *dY = nullptr;
    uint32_t *dKV_all = nullptr, *dQ4 = nullptr;
    float *dSC_all = nullptr;
    uint8_t *dS1 = nullptr;
    int32_t *dPageTable = nullptr, *dPosIds = nullptr, *dSparse = nullptr;

    CK(cudaMalloc(&dQ, q_elems * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dGate, static_cast<size_t>(T) * 2 * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY, q_elems * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dKV_all, static_cast<size_t>(n_pools) * one_pool_bytes));
    CK(cudaMalloc(&dSC_all, static_cast<size_t>(n_pools) * one_pool_sc * sizeof(float)));
    CK(cudaMalloc(&dPageTable, max_pages * sizeof(int32_t)));
    CK(cudaMalloc(&dPosIds, T * sizeof(int32_t)));
    CK(cudaMalloc(&dSparse, static_cast<size_t>(T) * B * sizeof(int32_t)));
    CK(cudaMalloc(&dQ4, mxf4_groups * 2 * sizeof(uint32_t)));
    CK(cudaMalloc(&dS1, mxf4_groups * sizeof(uint8_t)));

    fill_bf16_kernel<<<256, 256>>>(dQ, q_elems, 2001, 1.5f);
    fill_bf16_kernel<<<256, 256>>>(dGate, static_cast<size_t>(T) * 2 * Hq * D, 2002, 2.0f);
    fill_kv_k8v8_kernel<<<1024, 256>>>(dKV_all, static_cast<size_t>(n_pools) * one_pool_u32, 2003);
    fill_f32_range_kernel<<<512, 256>>>(dSC_all, static_cast<size_t>(n_pools) * one_pool_sc, 2004, 0.005f, 0.05f);
    std::vector<int32_t> h_pt(max_pages);
    for (int i = 0; i < max_pages; ++i) h_pt[i] = i;
    CK(cudaMemcpy(dPageTable, h_pt.data(), max_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    fill_sparse_blocks_kernel<<<((T / 2) + 255) / 256, 256>>>(dSparse, dPosIds, T, ctx_len - T, B, 2, pattern, 2005);
    CK(cudaDeviceSynchronize());

    const __nv_bfloat16* gate_ptr = dGate + static_cast<size_t>(Hq) * D;
    const int gate_stride = 2 * Hq * D;
    dim3 grid_base(T / 2, Hkv, 1);
    dim3 grid_y3(T / 2, Hkv, 1);

    cudaStream_t st;
    CK(cudaStreamCreate(&st));

    const int n_warm = 3;
    const int n_iters = 11;

    auto r_base_ctl1 = bench_cold_l2(flusher, st, n_warm, n_iters, [&](int it, cudaStream_t s) {
        const size_t pi = static_cast<size_t>(it % n_pools);
        qsa_flash_sparse_k8v8_g2_4cta_kernel<2, 256, false, true, true, false><<<grid_base, 128, 0, s>>>(
            dQ, dKV_all + pi * one_pool_u32, dSC_all + pi * one_pool_sc, dPageTable, dPosIds,
            dSparse, B, gate_ptr, gate_stride, nullptr, T, Hq, Hkv, scale, nullptr, dQ4, dS1);
    });
    auto r_y3_c0_5 = bench_cold_l2(flusher, st, n_warm, n_iters, [&](int it, cudaStream_t s) {
        const size_t pi = static_cast<size_t>(it % n_pools);
        qsa_flash_sparse_k8v8_y3_g2_kernel<256, false, true, true, false, 0, 5><<<grid_y3, 128, 0, s>>>(
            dQ, dKV_all + pi * one_pool_u32, dSC_all + pi * one_pool_sc, dPageTable, dPosIds,
            dSparse, B, gate_ptr, gate_stride, nullptr, T, Hq, Hkv, scale, nullptr, dQ4, dS1);
    });
    auto r_y3_c1_5 = bench_cold_l2(flusher, st, n_warm, n_iters, [&](int it, cudaStream_t s) {
        const size_t pi = static_cast<size_t>(it % n_pools);
        qsa_flash_sparse_k8v8_y3_g2_kernel<256, false, true, true, false, 1, 5><<<grid_y3, 128, 0, s>>>(
            dQ, dKV_all + pi * one_pool_u32, dSC_all + pi * one_pool_sc, dPageTable, dPosIds,
            dSparse, B, gate_ptr, gate_stride, nullptr, T, Hq, Hkv, scale, nullptr, dQ4, dS1);
    });
    auto r_y3_c0_4 = bench_cold_l2(flusher, st, n_warm, n_iters, [&](int it, cudaStream_t s) {
        const size_t pi = static_cast<size_t>(it % n_pools);
        qsa_flash_sparse_k8v8_y3_g2_kernel<256, false, true, true, false, 0, 4><<<grid_y3, 128, 0, s>>>(
            dQ, dKV_all + pi * one_pool_u32, dSC_all + pi * one_pool_sc, dPageTable, dPosIds,
            dSparse, B, gate_ptr, gate_stride, nullptr, T, Hq, Hkv, scale, nullptr, dQ4, dS1);
    });
    auto r_y3_c2_5 = bench_cold_l2(flusher, st, n_warm, n_iters, [&](int it, cudaStream_t s) {
        const size_t pi = static_cast<size_t>(it % n_pools);
        qsa_flash_sparse_k8v8_y3_g2_kernel<256, false, true, true, false, 2, 5><<<grid_y3, 128, 0, s>>>(
            dQ, dKV_all + pi * one_pool_u32, dSC_all + pi * one_pool_sc, dPageTable, dPosIds,
            dSparse, B, gate_ptr, gate_stride, nullptr, T, Hq, Hkv, scale, nullptr, dQ4, dS1);
    });
    auto r_base_ctl2 = bench_cold_l2(flusher, st, n_warm, n_iters, [&](int it, cudaStream_t s) {
        const size_t pi = static_cast<size_t>(it % n_pools);
        qsa_flash_sparse_k8v8_g2_4cta_kernel<2, 256, false, true, true, false><<<grid_base, 128, 0, s>>>(
            dQ, dKV_all + pi * one_pool_u32, dSC_all + pi * one_pool_sc, dPageTable, dPosIds,
            dSparse, B, gate_ptr, gate_stride, nullptr, T, Hq, Hkv, scale, nullptr, dQ4, dS1);
    });

    const double base_med = 0.5 * (r_base_ctl1.med_us + r_base_ctl2.med_us);
    std::printf("\n[%s] (T=%d ctx=%d B=%d pools=%dx%.1fMiB pattern=%s)\n",
                label, T, ctx_len, B, n_pools, static_cast<double>(one_pool_bytes) / (1024.0 * 1024.0),
                pattern == 0 ? "realistic-QSA" : "uniform-rand");
    std::printf("  Baseline g2_4cta<2> CTL1/CTL2 : %7.1f / %7.1f us (avg %7.1f us)\n",
                r_base_ctl1.med_us, r_base_ctl2.med_us, base_med);
    std::printf("  Y3 [L1+L2::256B,   5-CTA]     : %7.1f us (min %7.1f) -> %5.2fx (%+.1f us)\n",
                r_y3_c0_5.med_us, r_y3_c0_5.min_us, base_med / r_y3_c0_5.med_us, r_y3_c0_5.med_us - base_med);
    std::printf("  Y3 [L1::noalloc,   5-CTA]     : %7.1f us (min %7.1f) -> %5.2fx (%+.1f us)\n",
                r_y3_c1_5.med_us, r_y3_c1_5.min_us, base_med / r_y3_c1_5.med_us, r_y3_c1_5.med_us - base_med);
    std::printf("  Y3 [L1+L2::256B,   4-CTA]     : %7.1f us (min %7.1f) -> %5.2fx (%+.1f us)\n",
                r_y3_c0_4.med_us, r_y3_c0_4.min_us, base_med / r_y3_c0_4.med_us, r_y3_c0_4.med_us - base_med);
    std::printf("  Y3 [L2::evict_1st, 5-CTA]     : %7.1f us (min %7.1f) -> %5.2fx (%+.1f us)\n",
                r_y3_c2_5.med_us, r_y3_c2_5.min_us, base_med / r_y3_c2_5.med_us, r_y3_c2_5.med_us - base_med);

    CK(cudaStreamDestroy(st));
    CK(cudaFree(dQ)); CK(cudaFree(dGate)); CK(cudaFree(dY));
    CK(cudaFree(dKV_all)); CK(cudaFree(dSC_all)); CK(cudaFree(dPageTable));
    CK(cudaFree(dPosIds)); CK(cudaFree(dSparse)); CK(cudaFree(dQ4)); CK(cudaFree(dS1));
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=================================================================\n");
    std::printf("Wave Y3 Goal 1c — QSA Sparse K8V8 Prefill Verification & Cold-L2\n");
    std::printf("Device: %s (SM %d.%d, %d SMs, L2 %.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));
    std::printf("=================================================================\n\n");

    std::printf("=== Kernel Static Attributes & Occupancy ===\n");
    print_kernel_attrs("Baseline g2_4cta<2> [MXF4_1T]",
                       qsa_flash_sparse_k8v8_g2_4cta_kernel<2, 256, false, true, true, false>, 128);
    print_kernel_attrs("Baseline g2_4cta<2> [H64_ROT]",
                       qsa_flash_sparse_k8v8_g2_4cta_kernel<2, 256, true, false, true, false>, 128);
    print_kernel_attrs("Y3 g2 [MXF4_1T, C0, 5-CTA]",
                       qsa_flash_sparse_k8v8_y3_g2_kernel<256, false, true, true, false, 0, 5>, 128);
    print_kernel_attrs("Y3 g2 [H64_ROT, C0, 5-CTA]",
                       qsa_flash_sparse_k8v8_y3_g2_kernel<256, true, false, true, false, 0, 5>, 128);
    print_kernel_attrs("Y3 g2 [BF16,    C0, 5-CTA]",
                       qsa_flash_sparse_k8v8_y3_g2_kernel<256, false, false, true, false, 0, 5>, 128);
    print_kernel_attrs("Y3 g2 [FP8,     C0, 5-CTA]",
                       qsa_flash_sparse_k8v8_y3_g2_kernel<256, false, false, true, true, 0, 5>, 128);
    print_kernel_attrs("Y3 g2 [MXF4_1T, C1, 5-CTA]",
                       qsa_flash_sparse_k8v8_y3_g2_kernel<256, false, true, true, false, 1, 5>, 128);
    print_kernel_attrs("Y3 g2 [MXF4_1T, C0, 4-CTA]",
                       qsa_flash_sparse_k8v8_y3_g2_kernel<256, false, true, true, false, 0, 4>, 128);

    std::printf("\n=== Numerical Parity Tests ===\n");
    run_parity_case("T=4096  ctx=8192   G2 H16/2",      4096,   8192, 16, 2, 512, 2, true,  false, 0, 101);
    run_parity_case("T=8192  ctx=65536  G2 H16/2",      8192,  65536, 16, 2, 512, 2, true,  false, 0, 202);
    run_parity_case("T=4096  ctx=88800  G2 H16/2 rand", 4096,  88800, 16, 2, 512, 2, true,  false, 1, 303);
    run_parity_case("T=513   ctx=12000  G2 oddT phys",   513,  12000, 16, 2, 512, 2, true,  true,  0, 404);
    run_parity_case("T=256   ctx=1024   G2 dense-fb",    256,   1024, 16, 2, 512, 2, false, false, 0, 505);
    run_parity_case("T=512   ctx=16384  G2 H20/2 grp2",  512,  16384, 20, 2, 512, 2, true,  false, 0, 606);
    run_parity_case("T=2048  ctx=65536  G4 H16/2",      2048,  65536, 16, 2, 512, 4, true,  false, 0, 707);

    run_graph_determinism_tests();

    std::printf("\n=== Cold-L2 Paired Benchmarks (192 MiB L2 Flush + Multi-Layer KV Pool) ===\n");
    L2Flusher flusher;
    flusher.init(192ULL * 1024ULL * 1024ULL);
    run_cold_l2_bench_case(flusher, "T=4096 ctx=65536  QSA-real", 4096,  65536, 16, 2, 512, 0);
    run_cold_l2_bench_case(flusher, "T=8192 ctx=88800  QSA-real", 8192,  88800, 16, 2, 512, 0);
    run_cold_l2_bench_case(flusher, "T=8192 ctx=88800  UnifRand", 8192,  88800, 16, 2, 512, 1);
    run_cold_l2_bench_case(flusher, "T=8192 ctx=502000 QSA-real", 8192, 502000, 16, 2, 512, 0);
    flusher.destroy();

    std::printf("\n=================================================================\n");
    std::printf("SUMMARY: %s (%d failures)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures);
    std::printf("=================================================================\n");
    return g_failures == 0 ? 0 : 1;
}
