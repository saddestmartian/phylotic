// Wave X2 — QSA K8V8 FlashDecode + INT8 Indexer + RoPE/Scatter Verification & Paired Cold-L2 Suite
// Target: RTX 5090 (sm_120a), CUDA 13.2
// Shape: Qwen4-35B-A3B (Hq=16, Hkv=2, D=256, idx_H=4, idx_D=128, B=512) + 125B (Hq=20, gqa=10)
//
// Build:
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math --ptxas-options=-v -Xcompiler "/EHsc /utf-8 /bigobj" ^
//     -Itools/optc-engine/include -Itools/optc-engine/kernels ^
//     tools/optc-engine/tests/test_wave_x2_qsa_k8v8_t16.cu -o test_wave_x2_qsa_k8v8_t16.exe

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#include "qsa_flash_decode.cuh"
#include "qsa_prefill_k8v8.cuh"
#include "qsa_rows_int8.cuh"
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

__device__ __forceinline__ uint64_t x2_sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void init_k8v8_k(uint32_t* dst, size_t n, uint64_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t r = x2_sm64(seed + i);
        uint32_t w = 0u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int v = static_cast<int>((r >> (b * 16)) % 241ULL) - 120;
            w |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v))) << (b * 8));
        }
        dst[i] = w;
    }
}

__global__ void init_f32_k(float* dst, size_t n, float lo, float hi, uint64_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t r = x2_sm64(seed + i);
        const float u = static_cast<float>(r & 0xFFFFFFu) * (1.0f / 16777216.0f);
        dst[i] = lo + (hi - lo) * u;
    }
}

__global__ void init_bf16_k(__nv_bfloat16* dst, size_t n, float scale, uint64_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t r = x2_sm64(seed + i);
        const float u = (static_cast<float>(r & 0xFFFFu) * (2.0f / 65535.0f)) - 1.0f;
        dst[i] = __float2bfloat16_rn(u * scale);
    }
}

__global__ void l2_flush_k(uint4* __restrict__ buf, size_t n_u4, uint32_t salt) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 v = make_uint4(salt, salt ^ 0x9e3779b9u, salt + 1u, salt ^ 0x85ebca6bu);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        buf[i] = v;
    }
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    size_t n_u4  = 0;
    uint32_t ctr = 1;
    void init(size_t bytes = 128ULL * 1024ULL * 1024ULL) {
        n_u4 = bytes / sizeof(uint4);
        CK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4)));
        CK(cudaMemset(d_buf, 0, n_u4 * sizeof(uint4)));
    }
    void flush(cudaStream_t st) {
        l2_flush_k<<<1024, 256, 0, st>>>(d_buf, n_u4, ctr++);
    }
    void destroy() {
        if (d_buf) cudaFree(d_buf);
        d_buf = nullptr;
    }
};

struct Metric {
    double cos     = 1.0;
    double max_abs = 0.0;
    int    nan_inf = 0;
};

template <typename T> float elem_to_f32(T x);
template <> float elem_to_f32<float>(float x) { return x; }
template <> float elem_to_f32<__half>(__half x) { return __half2float(x); }
template <> float elem_to_f32<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename A, typename B>
Metric compare_vecs(const std::vector<A>& ref, const std::vector<B>& got) {
    Metric m{};
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float fx = elem_to_f32(ref[i]);
        const float fy = elem_to_f32(got[i]);
        if (!std::isfinite(fx) || !std::isfinite(fy)) { ++m.nan_inf; continue; }
        const double x = fx, y = fy;
        m.max_abs = std::max(m.max_abs, std::fabs(x - y));
        dot += x * y; na += x * x; nb += y * y;
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    m.cos = (den > 0.0) ? (dot / den) : ((na == 0.0 && nb == 0.0) ? 1.0 : 0.0);
    return m;
}

static size_t verify_graph_10x_det(
    std::function<void(cudaStream_t)> fn,
    const void* d_out, size_t out_bytes
) {
    cudaStream_t st; CK(cudaStreamCreate(&st));
    fn(st);
    CK(cudaStreamSynchronize(st));
    std::vector<uint8_t> eager(out_bytes);
    CK(cudaMemcpy(eager.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));

    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    fn(st);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

    std::vector<uint8_t> ref(out_bytes), cur(out_bytes);
    size_t max_diff = 0;
    for (int rep = 0; rep < 10; ++rep) {
        CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(cur.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
        const std::vector<uint8_t>& cmp = (rep == 0) ? eager : ref;
        size_t diff_bits = 0;
        for (size_t i = 0; i < out_bytes; ++i) {
            uint8_t x = cur[i] ^ cmp[i];
            while (x) { diff_bits += (x & 1u); x >>= 1; }
        }
        max_diff = std::max(max_diff, diff_bits);
        if (rep == 0) ref = cur;
    }
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    CK(cudaStreamDestroy(st));
    return max_diff;
}

// Cold-L2 timing of a 10-layer (or 1-layer) CUDA Graph with 128 MiB L2 flush BEFORE each graph launch!
// For 10L: captures `n_layers` calls cycling across `n_banks` distinct KV/K_i8 banks, flushing L2 before each rep.
static double time_cold_l2_graph_us(
    L2Flusher& flusher,
    std::function<void(int, cudaStream_t)> fn_layer,
    int n_layers,
    int warmup = 3, int reps = 15
) {
    cudaStream_t st; CK(cudaStreamCreate(&st));
    fn_layer(0, st);
    CK(cudaStreamSynchronize(st));

    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < n_layers; ++l) fn_layer(l, st);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    for (int i = 0; i < warmup; ++i) {
        flusher.flush(st);
        CK(cudaGraphLaunch(ge, st));
    }
    CK(cudaStreamSynchronize(st));

    std::vector<double> us(reps);
    for (int i = 0; i < reps; ++i) {
        flusher.flush(st);
        CK(cudaEventRecord(e0, st));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        us[i] = static_cast<double>(ms) * 1000.0;
    }
    std::sort(us.begin(), us.end());
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
    CK(cudaStreamDestroy(st));
    return us[reps / 2];
}

struct Paired {
    double ctl_us  = 0.0;
    double cand_us = 0.0;
};

static Paired measure_paired_cold(
    L2Flusher& flusher,
    std::function<void(int, cudaStream_t)> ctl_fn,
    std::function<void(int, cudaStream_t)> cand_fn,
    int n_layers, int reps = 15
) {
    const double c1 = time_cold_l2_graph_us(flusher, ctl_fn, n_layers, 3, reps);
    const double ca = time_cold_l2_graph_us(flusher, cand_fn, n_layers, 3, reps);
    const double c2 = time_cold_l2_graph_us(flusher, ctl_fn, n_layers, 3, reps);
    return {0.5 * (c1 + c2), ca};
}

// ============================================================================
// SUITE 1: QSA K8V8 FlashDecode (`launch_qsa_flash_decode_k8v8`)
// ============================================================================
void run_flash_decode_k8v8_suite(L2Flusher& flusher) {
    std::printf("\n====================================================================\n");
    std::printf("SUITE 1: QSA K8V8 FlashDecode (`OPTC_QSA_K8V8_X2`)\n");
    std::printf("====================================================================\n");

    constexpr int D = 256, MAX_T = 16, B = 512, MAX_HQ = 20, HKV = 2;
    constexpr int MAX_CTX = 524288;
    constexpr int MAX_PAGES = MAX_CTX / 512; // 1024 pages = 536.9 MB/bank
    constexpr int N_BANKS = 4;               // 4 x 536.9 MB = 2.15 GB >> 96 MB L2!
    const size_t kv_u32  = static_cast<size_t>(MAX_PAGES) * HKV * 128 * 512;
    const size_t sc_f32  = static_cast<size_t>(MAX_PAGES) * HKV * 128 * 8;
    const size_t q_elems = static_cast<size_t>(MAX_T) * MAX_HQ * D;

    uint32_t* dKV; float* dSc; int32_t *dPT, *dPos, *dSB;
    __nv_bfloat16 *dQ, *dGate, *dY0, *dY1;
    float *dPm, *dPl, *dPo;
    CK(cudaMalloc(&dKV,   N_BANKS * kv_u32 * sizeof(uint32_t)));
    CK(cudaMalloc(&dSc,   N_BANKS * sc_f32 * sizeof(float)));
    CK(cudaMalloc(&dPT,   MAX_PAGES * sizeof(int32_t)));
    CK(cudaMalloc(&dPos,  MAX_T * sizeof(int32_t)));
    CK(cudaMalloc(&dSB,   MAX_T * B * sizeof(int32_t)));
    CK(cudaMalloc(&dQ,    q_elems * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dGate, 2 * q_elems * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY0,   q_elems * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY1,   q_elems * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dPm,   static_cast<size_t>(MAX_T) * MAX_HQ * kQsaFlashSplits * sizeof(float)));
    CK(cudaMalloc(&dPl,   static_cast<size_t>(MAX_T) * MAX_HQ * kQsaFlashSplits * sizeof(float)));
    CK(cudaMalloc(&dPo,   static_cast<size_t>(MAX_T) * MAX_HQ * kQsaFlashSplits * D * sizeof(float)));

    init_k8v8_k<<<2048, 256>>>(dKV, N_BANKS * kv_u32, 2001ULL);
    init_f32_k<<<2048, 256>>>(dSc, N_BANKS * sc_f32, 0.005f, 0.04f, 2002ULL);
    init_bf16_k<<<256, 256>>>(dQ, q_elems, 1.0f, 2003ULL);
    init_bf16_k<<<512, 256>>>(dGate, 2 * q_elems, 1.0f, 2004ULL);

    // Non-trivial permuted page table
    std::vector<int32_t> hPT(MAX_PAGES);
    for (int i = 0; i < MAX_PAGES; ++i) hPT[i] = (i * 17 + 5) % MAX_PAGES;
    CK(cudaMemcpy(dPT, hPT.data(), MAX_PAGES * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());

    auto fill_ctx = [&](int ctx, int T) {
        const int n_blks = (ctx + 3) / 4;
        std::vector<int32_t> hPos(T), hSB(T * B);
        for (int t = 0; t < T; ++t) {
            hPos[t] = std::max(0, ctx - 1 - (T - 1 - t));
            for (int b = 0; b < B; ++b) {
                int id = (b < 384)
                    ? static_cast<int>((static_cast<uint64_t>(b) * n_blks) / 384)
                    : static_cast<int>((static_cast<uint64_t>(b * 131 + t * 977) * 2654435761u) % static_cast<uint32_t>(std::max(1, n_blks)));
                if (id >= n_blks) id = n_blks - 1;
                hSB[t * B + b] = id;
            }
        }
        CK(cudaMemcpy(dPos, hPos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dSB, hSB.data(), T * B * sizeof(int32_t), cudaMemcpyHostToDevice));
    };

    // [1A] Parity Gate
    std::printf("\n[1A] Parity vs R2 Baseline (gate: cos >= 0.999999, 0 NaN/Inf)\n");
    struct Case { const char* name; int ctx; int T; int Hq; bool sparse; bool h64; bool gated; };
    Case cases[] = {
        {"35B dense tail ctx=5",      5,      1, 16, false, false, true},
        {"35B dense tail ctx=203",    203,    8, 16, false, true,  true},
        {"35B dense 2K T=1 bf16",     2048,   1, 16, false, false, true},
        {"35B dense 2K T=8 bf16",     2048,   8, 16, false, false, true},
        {"35B dense 2K T=16 bf16",    2048,  16, 16, false, false, true},
        {"35B dense 2K T=16 h64",     2048,  16, 16, false, true,  true},
        {"35B dense 2K T=16 nogate",  2048,  16, 16, false, false, false},
        {"35B sparse 64K T=1 bf16",   65536,  1, 16, true,  false, true},
        {"35B sparse 64K T=8 bf16",   65536,  8, 16, true,  false, true},
        {"35B sparse 64K T=16 bf16",  65536, 16, 16, true,  false, true},
        {"35B sparse 256K T=1 bf16",  262144, 1, 16, true,  false, true},
        {"35B sparse 256K T=8 h64",   262144, 8, 16, true,  true,  true},
        {"35B sparse 256K T=16 bf16", 262144,16, 16, true,  false, true},
        {"35B sparse 512K T=16 h64",  524288,16, 16, true,  true,  true},
        {"125B gqa=10 256K T=8 bf16", 262144, 8, 20, true,  false, true},
    };
    for (const auto& c : cases) {
        fill_ctx(c.ctx, c.T);
        const int32_t* sb_p = c.sparse ? dSB : nullptr;
        const int sb_n      = c.sparse ? B : 0;
        const __nv_bfloat16* g_p = c.gated ? (dGate + c.Hq * D) : nullptr;
        const int g_str     = c.gated ? (2 * c.Hq * D) : 0;

        optc_set_qsa_k8v8_x2(false);
        launch_qsa_flash_decode_k8v8(dQ, dKV, dSc, dPT, dPos, sb_p, sb_n, g_p, dPm, dPl, dPo, dY0, c.T, c.Hq, HKV, c.h64, nullptr, g_str, nullptr);
        optc_set_qsa_k8v8_x2(true);
        launch_qsa_flash_decode_k8v8(dQ, dKV, dSc, dPT, dPos, sb_p, sb_n, g_p, dPm, dPl, dPo, dY1, c.T, c.Hq, HKV, c.h64, nullptr, g_str, nullptr);
        CK(cudaDeviceSynchronize());

        const size_t n = static_cast<size_t>(c.T) * c.Hq * D;
        Metric m{};
        if (c.h64) {
            std::vector<__half> a(n), b(n);
            CK(cudaMemcpy(a.data(), dY0, n * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), dY1, n * 2, cudaMemcpyDeviceToHost));
            m = compare_vecs(a, b);
        } else {
            std::vector<__nv_bfloat16> a(n), b(n);
            CK(cudaMemcpy(a.data(), dY0, n * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), dY1, n * 2, cudaMemcpyDeviceToHost));
            m = compare_vecs(a, b);
        }
        std::printf("  %-26s | cos=%.9f | max_abs=%.6f | nan=%d\n", c.name, m.cos, m.max_abs, m.nan_inf);
        check_gate(m.cos >= 0.999999 && m.nan_inf == 0, c.name);
    }

    // [1B] 10x CUDA Graph Determinism
    std::printf("\n[1B] 10x CUDA Graph Capture & Replay Determinism (gate: diff_bits == 0)\n");
    optc_set_qsa_k8v8_x2(true);
    for (int ctx : {2048, 262144}) {
        const bool sp = (ctx > 2048);
        for (int T : {1, 8, 16}) {
            fill_ctx(ctx, T);
            const size_t bytes = static_cast<size_t>(T) * 16 * D * 2;
            const size_t db = verify_graph_10x_det([&](cudaStream_t st) {
                launch_qsa_flash_decode_k8v8(
                    dQ, dKV, dSc, dPT, dPos, sp ? dSB : nullptr, sp ? B : 0,
                    dGate + 16 * D, dPm, dPl, dPo, dY1, T, 16, HKV, false, st, 2 * 16 * D, nullptr);
            }, dY1, bytes);
            std::printf("  K8V8 X2 ctx=%6d T=%2d | 10x Graph diff_bits = %zu\n", ctx, T, db);
            check_gate(db == 0, "K8V8 X2 10x Graph determinism");
        }
    }

    // [1C] Paired Cold-L2 Timing (10L chained Graph + 128 MiB L2 flush per rep!)
    std::printf("\n[1C] Paired Cold-L2 10L QSA K8V8 FlashDecode (CTL1->CAND->CTL2, 4x537MB KV ring + 128MiB flush)\n");
    std::printf("  %-7s %-3s | %10s | %10s | %8s | %10s | %s\n",
                "Ctx", "T", "Base10L(u)", "X2_10L(u)", "Delta%", "Save(us)", "S_x2");
    for (int ctx : {2048, 65536, 262144, 524288}) {
        const bool sp = (ctx > 2048);
        for (int T : {1, 8, 16}) {
            fill_ctx(ctx, T);
            auto r = measure_paired_cold(
                flusher,
                [&](int layer, cudaStream_t st) {
                    const int bank = layer % N_BANKS;
                    optc_set_qsa_k8v8_x2(false);
                    launch_qsa_flash_decode_k8v8(
                        dQ, dKV + bank * kv_u32, dSc + bank * sc_f32, dPT, dPos,
                        sp ? dSB : nullptr, sp ? B : 0, dGate + 16 * D, dPm, dPl, dPo, dY0,
                        T, 16, HKV, false, st, 2 * 16 * D, nullptr);
                },
                [&](int layer, cudaStream_t st) {
                    const int bank = layer % N_BANKS;
                    optc_set_qsa_k8v8_x2(true);
                    launch_qsa_flash_decode_k8v8(
                        dQ, dKV + bank * kv_u32, dSc + bank * sc_f32, dPT, dPos,
                        sp ? dSB : nullptr, sp ? B : 0, dGate + 16 * D, dPm, dPl, dPo, dY1,
                        T, 16, HKV, false, st, 2 * 16 * D, nullptr);
                },
                10);
            const double pct = (r.cand_us - r.ctl_us) / r.ctl_us * 100.0;
            const int s_x2 = qsa_k8v8_x2_pick_splits(T, HKV, sp ? B : 0, sp);
            std::printf("  %7d %3d | %10.2f | %10.2f | %+7.1f%% | %+9.2f | S=%d\n",
                        ctx, T, r.ctl_us, r.cand_us, pct, r.cand_us - r.ctl_us, s_x2);
            check_gate(r.cand_us < r.ctl_us, "K8V8 X2 FlashDecode must beat baseline on Cold-L2");
        }
    }

    // [1D] 1x MTP-T1 Cold-L2 FlashDecode
    std::printf("\n[1D] Paired Cold-L2 1x MTP-T1 FlashDecode (T=1)\n");
    for (int ctx : {2048, 65536, 262144, 524288}) {
        const bool sp = (ctx > 2048);
        fill_ctx(ctx, 1);
        auto r = measure_paired_cold(
            flusher,
            [&](int, cudaStream_t st) {
                optc_set_qsa_k8v8_x2(false);
                launch_qsa_flash_decode_k8v8(
                    dQ, dKV, dSc, dPT, dPos, sp ? dSB : nullptr, sp ? B : 0,
                    dGate + 16 * D, dPm, dPl, dPo, dY0, 1, 16, HKV, false, st, 2 * 16 * D, nullptr);
            },
            [&](int, cudaStream_t st) {
                optc_set_qsa_k8v8_x2(true);
                launch_qsa_flash_decode_k8v8(
                    dQ, dKV, dSc, dPT, dPos, sp ? dSB : nullptr, sp ? B : 0,
                    dGate + 16 * D, dPm, dPl, dPo, dY1, 1, 16, HKV, false, st, 2 * 16 * D, nullptr);
            },
            1);
        const double pct = (r.cand_us - r.ctl_us) / r.ctl_us * 100.0;
        std::printf("  MTP-T1 ctx=%6d | Base=%6.2f us | X2=%6.2f us | %+6.1f%% (%+.2f us)\n",
                    ctx, r.ctl_us, r.cand_us, pct, r.cand_us - r.ctl_us);
        check_gate(r.cand_us < r.ctl_us, "MTP-T1 FlashDecode X2 must beat baseline on Cold-L2");
    }

    cudaFree(dKV); cudaFree(dSc); cudaFree(dPT); cudaFree(dPos); cudaFree(dSB);
    cudaFree(dQ); cudaFree(dGate); cudaFree(dY0); cudaFree(dY1);
    cudaFree(dPm); cudaFree(dPl); cudaFree(dPo);
}

// ============================================================================
// SUITE 2: QSA INT8 Indexer Scorer (`launch_qsa_rows_int8` & `launch_qsa_rows_int8_fp16`)
// ============================================================================
void run_indexer_suite(L2Flusher& flusher) {
    std::printf("\n====================================================================\n");
    std::printf("SUITE 2: QSA INT8 Indexer Scorer FP32 & FP16 (`OPTC_QSA_K8V8_X2`)\n");
    std::printf("====================================================================\n");

    constexpr int MAX_T = 16, IDX_H = 4, IDX_D = 128;
    constexpr int MAX_CTX = 524288;
    constexpr int MAX_BLKS = MAX_CTX / 4; // 131072
    constexpr int N_BANKS = 4;            // 4 x 17.3 MB = 69 MB + 128 MB L2 flush!

    int32_t *dQi8, *dKi8, *dPos;
    float *dQsc, *dKsc, *dSf32_0, *dSf32_1;
    __half *dSf16_0, *dSf16_1;

    const size_t ki8_n = static_cast<size_t>(MAX_BLKS) * (IDX_D / 4);
    CK(cudaMalloc(&dQi8,    static_cast<size_t>(MAX_T) * IDX_H * (IDX_D / 4) * sizeof(int32_t)));
    CK(cudaMalloc(&dQsc,    static_cast<size_t>(MAX_T) * IDX_H * sizeof(float)));
    CK(cudaMalloc(&dKi8,    N_BANKS * ki8_n * sizeof(int32_t)));
    CK(cudaMalloc(&dKsc,    N_BANKS * MAX_BLKS * sizeof(float)));
    CK(cudaMalloc(&dPos,    MAX_T * sizeof(int32_t)));
    CK(cudaMalloc(&dSf32_0, static_cast<size_t>(MAX_T) * MAX_BLKS * sizeof(float)));
    CK(cudaMalloc(&dSf32_1, static_cast<size_t>(MAX_T) * MAX_BLKS * sizeof(float)));
    CK(cudaMalloc(&dSf16_0, static_cast<size_t>(MAX_T) * MAX_BLKS * sizeof(__half)));
    CK(cudaMalloc(&dSf16_1, static_cast<size_t>(MAX_T) * MAX_BLKS * sizeof(__half)));

    init_k8v8_k<<<256, 256>>>(reinterpret_cast<uint32_t*>(dQi8), static_cast<size_t>(MAX_T) * IDX_H * (IDX_D / 4), 3001ULL);
    init_f32_k<<<16, 256>>>(dQsc, static_cast<size_t>(MAX_T) * IDX_H, 0.005f, 0.04f, 3002ULL);
    init_k8v8_k<<<2048, 256>>>(reinterpret_cast<uint32_t*>(dKi8), N_BANKS * ki8_n, 3003ULL);
    init_f32_k<<<512, 256>>>(dKsc, N_BANKS * MAX_BLKS, 0.005f, 0.04f, 3004ULL);
    CK(cudaDeviceSynchronize());

    // [2A] Parity Gate (FP32 and FP16, including non-aligned tail NB=515!)
    std::printf("\n[2A] Indexer Parity vs Baseline (gate: cos >= 0.999999, 0 NaN/Inf)\n");
    struct IdxCase { int T; int NB; int pos_last; };
    IdxCase icases[] = {
        {1,  515,    2059},
        {3,  515,    2059},
        {4,  512,    2047},
        {8,  512,    2047},
        {16, 512,    2047},
        {1,  16384,  65535},
        {8,  16384,  65535},
        {12, 16384,  65535},
        {16, 16384,  65535},
        {1,  65536,  262143},
        {8,  65536,  262143},
        {16, 65536,  262143},
        {1,  131072, 2047}, // CUDA-graph large NB with small d_pos_last!
        {16, 131072, 2047},
    };
    for (const auto& c : icases) {
        std::vector<int32_t> hPos(c.T, c.pos_last);
        CK(cudaMemcpy(dPos, hPos.data(), c.T * sizeof(int32_t), cudaMemcpyHostToDevice));
        const int nb_eff = std::min(c.NB, (c.pos_last >> 2) + 1);
        const size_t tot = static_cast<size_t>(c.T) * c.NB;
        CK(cudaMemset(dSf32_0, 0, tot * sizeof(float)));
        CK(cudaMemset(dSf32_1, 0, tot * sizeof(float)));
        CK(cudaMemset(dSf16_0, 0, tot * sizeof(__half)));
        CK(cudaMemset(dSf16_1, 0, tot * sizeof(__half)));

        optc_set_qsa_k8v8_x2(false);
        launch_qsa_rows_int8(dQi8, dQsc, dKi8, dKsc, dSf32_0, c.T, c.NB, IDX_D, 170, nullptr, dPos + (c.T - 1));
        launch_qsa_rows_int8_fp16(dQi8, dQsc, dKi8, dKsc, dSf16_0, c.T, c.NB, IDX_D, nullptr, dPos + (c.T - 1));
        optc_set_qsa_k8v8_x2(true);
        launch_qsa_rows_int8(dQi8, dQsc, dKi8, dKsc, dSf32_1, c.T, c.NB, IDX_D, 170, nullptr, dPos + (c.T - 1));
        launch_qsa_rows_int8_fp16(dQi8, dQsc, dKi8, dKsc, dSf16_1, c.T, c.NB, IDX_D, nullptr, dPos + (c.T - 1));
        CK(cudaDeviceSynchronize());

        std::vector<float> f0(tot), f1(tot);
        std::vector<__half> h0(tot), h1(tot);
        CK(cudaMemcpy(f0.data(), dSf32_0, tot * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(f1.data(), dSf32_1, tot * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h0.data(), dSf16_0, tot * sizeof(__half), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h1.data(), dSf16_1, tot * sizeof(__half), cudaMemcpyDeviceToHost));
        // Compare active range [0..nb_eff) for each token
        std::vector<float> fa, fb; std::vector<__half> ha, hb;
        fa.reserve(c.T * nb_eff); fb.reserve(c.T * nb_eff);
        ha.reserve(c.T * nb_eff); hb.reserve(c.T * nb_eff);
        for (int t = 0; t < c.T; ++t) {
            for (int b = 0; b < nb_eff; ++b) {
                fa.push_back(f0[static_cast<size_t>(t) * c.NB + b]);
                fb.push_back(f1[static_cast<size_t>(t) * c.NB + b]);
                ha.push_back(h0[static_cast<size_t>(t) * c.NB + b]);
                hb.push_back(h1[static_cast<size_t>(t) * c.NB + b]);
            }
        }
        Metric mf = compare_vecs(fa, fb);
        Metric mh = compare_vecs(ha, hb);
        std::printf("  T=%2d NB=%6d eff=%6d | F32 cos=%.9f max=%.2e | F16 cos=%.9f max=%.2e\n",
                    c.T, c.NB, nb_eff, mf.cos, mf.max_abs, mh.cos, mh.max_abs);
        check_gate(mf.cos >= 0.999999 && mf.nan_inf == 0, "Indexer F32 parity");
        check_gate(mh.cos >= 0.999999 && mh.nan_inf == 0, "Indexer F16 parity");
    }

    // [2B] 10x Graph Determinism
    std::printf("\n[2B] Indexer 10x CUDA Graph Determinism (gate: diff_bits == 0)\n");
    optc_set_qsa_k8v8_x2(true);
    for (int T : {1, 8, 16}) {
        std::vector<int32_t> hPos(T, 262143);
        CK(cudaMemcpy(dPos, hPos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        const int nb = 65536;
        const size_t db_f32 = verify_graph_10x_det([&](cudaStream_t st) {
            launch_qsa_rows_int8(dQi8, dQsc, dKi8, dKsc, dSf32_1, T, nb, IDX_D, 170, st, dPos + (T - 1));
        }, dSf32_1, static_cast<size_t>(T) * nb * sizeof(float));
        const size_t db_f16 = verify_graph_10x_det([&](cudaStream_t st) {
            launch_qsa_rows_int8_fp16(dQi8, dQsc, dKi8, dKsc, dSf16_1, T, nb, IDX_D, st, dPos + (T - 1));
        }, dSf16_1, static_cast<size_t>(T) * nb * sizeof(__half));
        std::printf("  Idx 256K T=%2d | F32 diff_bits=%zu | F16 diff_bits=%zu\n", T, db_f32, db_f16);
        check_gate(db_f32 == 0 && db_f16 == 0, "Indexer 10x Graph determinism");
    }

    // [2C] Paired Cold-L2 Timing (10L chained Graph + 128 MiB L2 flush)
    std::printf("\n[2C] Paired Cold-L2 10L Indexer Scorer (FP32 & FP16)\n");
    std::printf("  %-7s %-3s | %9s %9s %7s | %9s %9s %7s\n",
                "Ctx", "T", "F32_Base", "F32_X2", "Delta%", "F16_Base", "F16_X2", "Delta%");
    for (int ctx : {2048, 65536, 262144, 524288}) {
        const int nb = (ctx + 3) / 4;
        for (int T : {1, 8, 16}) {
            std::vector<int32_t> hPos(T, ctx - 1);
            CK(cudaMemcpy(dPos, hPos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
            auto rf = measure_paired_cold(
                flusher,
                [&](int l, cudaStream_t st) {
                    const int b = l % N_BANKS;
                    optc_set_qsa_k8v8_x2(false);
                    launch_qsa_rows_int8(dQi8, dQsc, dKi8 + b * ki8_n, dKsc + b * MAX_BLKS, dSf32_0, T, nb, IDX_D, 170, st, dPos + (T - 1));
                },
                [&](int l, cudaStream_t st) {
                    const int b = l % N_BANKS;
                    optc_set_qsa_k8v8_x2(true);
                    launch_qsa_rows_int8(dQi8, dQsc, dKi8 + b * ki8_n, dKsc + b * MAX_BLKS, dSf32_1, T, nb, IDX_D, 170, st, dPos + (T - 1));
                },
                10);
            auto rh = measure_paired_cold(
                flusher,
                [&](int l, cudaStream_t st) {
                    const int b = l % N_BANKS;
                    optc_set_qsa_k8v8_x2(false);
                    launch_qsa_rows_int8_fp16(dQi8, dQsc, dKi8 + b * ki8_n, dKsc + b * MAX_BLKS, dSf16_0, T, nb, IDX_D, st, dPos + (T - 1));
                },
                [&](int l, cudaStream_t st) {
                    const int b = l % N_BANKS;
                    optc_set_qsa_k8v8_x2(true);
                    launch_qsa_rows_int8_fp16(dQi8, dQsc, dKi8 + b * ki8_n, dKsc + b * MAX_BLKS, dSf16_1, T, nb, IDX_D, st, dPos + (T - 1));
                },
                10);
            const double pf = (rf.cand_us - rf.ctl_us) / rf.ctl_us * 100.0;
            const double ph = (rh.cand_us - rh.ctl_us) / rh.ctl_us * 100.0;
            std::printf("  %7d %3d | %9.2f %9.2f %+6.1f%% | %9.2f %9.2f %+6.1f%%\n",
                        ctx, T, rf.ctl_us, rf.cand_us, pf, rh.ctl_us, rh.cand_us, ph);
        }
    }

    cudaFree(dQi8); cudaFree(dQsc); cudaFree(dKi8); cudaFree(dKsc); cudaFree(dPos);
    cudaFree(dSf32_0); cudaFree(dSf32_1); cudaFree(dSf16_0); cudaFree(dSf16_1);
}

// ============================================================================
// SUITE 3: QSA RoPE + KV Scatter (`launch_qsa_tree_norm_rope_transient` & K8V8 KV write parity)
// ============================================================================
void run_rope_scatter_suite(L2Flusher& flusher) {
    std::printf("\n====================================================================\n");
    std::printf("SUITE 3: QSA RoPE + Transient/K8V8 Scatter (`OPTC_QSA_K8V8_X2`)\n");
    std::printf("====================================================================\n");

    constexpr int MAX_T = 16, HQ = 16, HKV = 2, D = 256;
    constexpr int C_q = HQ * D, C_kv = HKV * D;
    constexpr int MAX_PAGES = 16;

    __nv_bfloat16 *dQG, *dKV, *dQ0, *dQ1, *dK0, *dK1, *dV0, *dV1;
    float *dQgam, *dKgam;
    int32_t *dPos, *dPT;
    uint8_t *dK8_0, *dK8_1;
    float *dSc_0, *dSc_1;

    CK(cudaMalloc(&dQG,   static_cast<size_t>(MAX_T) * 2 * C_q * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dKV,   static_cast<size_t>(MAX_T) * 2 * C_kv * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dQ0,   static_cast<size_t>(MAX_T) * C_q * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dQ1,   static_cast<size_t>(MAX_T) * C_q * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dK0,   static_cast<size_t>(MAX_T) * C_kv * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dK1,   static_cast<size_t>(MAX_T) * C_kv * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dV0,   static_cast<size_t>(MAX_T) * C_kv * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dV1,   static_cast<size_t>(MAX_T) * C_kv * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dQgam, D * sizeof(float)));
    CK(cudaMalloc(&dKgam, D * sizeof(float)));
    CK(cudaMalloc(&dPos,  MAX_T * sizeof(int32_t)));
    CK(cudaMalloc(&dPT,   MAX_PAGES * sizeof(int32_t)));
    const size_t k8_bytes = static_cast<size_t>(MAX_PAGES) * HKV * 128 * 2048;
    const size_t sc_cnt   = static_cast<size_t>(MAX_PAGES) * HKV * 128 * 8;
    CK(cudaMalloc(&dK8_0, k8_bytes)); CK(cudaMalloc(&dK8_1, k8_bytes));
    CK(cudaMalloc(&dSc_0, sc_cnt * sizeof(float))); CK(cudaMalloc(&dSc_1, sc_cnt * sizeof(float)));
    CK(cudaMemset(dK8_0, 0, k8_bytes)); CK(cudaMemset(dK8_1, 0, k8_bytes));
    CK(cudaMemset(dSc_0, 0, sc_cnt * sizeof(float))); CK(cudaMemset(dSc_1, 0, sc_cnt * sizeof(float)));

    init_bf16_k<<<512, 256>>>(dQG, static_cast<size_t>(MAX_T) * 2 * C_q, 1.0f, 4001ULL);
    init_bf16_k<<<256, 256>>>(dKV, static_cast<size_t>(MAX_T) * 2 * C_kv, 1.0f, 4002ULL);
    init_f32_k<<<16, 256>>>(dQgam, D, 0.5f, 1.5f, 4003ULL);
    init_f32_k<<<16, 256>>>(dKgam, D, 0.5f, 1.5f, 4004ULL);
    std::vector<int32_t> hPT(MAX_PAGES), hPos(MAX_T);
    for (int i = 0; i < MAX_PAGES; ++i) hPT[i] = i;
    for (int t = 0; t < MAX_T; ++t) hPos[t] = 2040 + t;
    CK(cudaMemcpy(dPT, hPT.data(), MAX_PAGES * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPos, hPos.data(), MAX_T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());

    // [3A] Tree Norm+RoPE Transient Parity & Paired 10L Cold-L2 Timing
    for (int T : {1, 8, 16}) {
        optc_set_qsa_k8v8_x2(false);
        launch_qsa_tree_norm_rope_transient(dQG, dKV, dQ0, dK0, dV0, dQgam, dKgam, dPos, T, HQ, HKV, nullptr, 1000000.0f, 1e-6f, 2 * C_q, 2 * C_kv);
        optc_set_qsa_k8v8_x2(true);
        launch_qsa_tree_norm_rope_transient(dQG, dKV, dQ1, dK1, dV1, dQgam, dKgam, dPos, T, HQ, HKV, nullptr, 1000000.0f, 1e-6f, 2 * C_q, 2 * C_kv);
        CK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> q0(T * C_q), q1(T * C_q), k0(T * C_kv), k1(T * C_kv), v0(T * C_kv), v1(T * C_kv);
        CK(cudaMemcpy(q0.data(), dQ0, T * C_q * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(q1.data(), dQ1, T * C_q * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(k0.data(), dK0, T * C_kv * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(k1.data(), dK1, T * C_kv * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(v0.data(), dV0, T * C_kv * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(v1.data(), dV1, T * C_kv * 2, cudaMemcpyDeviceToHost));
        Metric mq = compare_vecs(q0, q1), mk = compare_vecs(k0, k1), mv = compare_vecs(v0, v1);
        auto r = measure_paired_cold(
            flusher,
            [&](int, cudaStream_t st) {
                optc_set_qsa_k8v8_x2(false);
                launch_qsa_tree_norm_rope_transient(dQG, dKV, dQ0, dK0, dV0, dQgam, dKgam, dPos, T, HQ, HKV, st, 1000000.0f, 1e-6f, 2 * C_q, 2 * C_kv);
            },
            [&](int, cudaStream_t st) {
                optc_set_qsa_k8v8_x2(true);
                launch_qsa_tree_norm_rope_transient(dQG, dKV, dQ1, dK1, dV1, dQgam, dKgam, dPos, T, HQ, HKV, st, 1000000.0f, 1e-6f, 2 * C_q, 2 * C_kv);
            },
            10);
        const double pct = (r.cand_us - r.ctl_us) / r.ctl_us * 100.0;
        std::printf("  TreeRoPE T=%2d | Q_cos=%.9f K_cos=%.9f V_cos=%.9f | 10L: %.2f -> %.2f us (%+.1f%%)\n",
                    T, mq.cos, mk.cos, mv.cos, r.ctl_us, r.cand_us, pct);
        check_gate(mq.cos >= 0.999999 && mk.cos >= 0.999999 && mv.max_abs == 0.0, "TreeRoPE parity");
    }

    // [3B] Exact K8V8 KV write parity check (scalar vs vec scatter + commit_tree_path_k8v8_x2)
    qsa_fused_norm_rope_scatter_k8v8_kernel<256, 64><<<dim3(16, HQ + HKV), 256>>>(
        dQG, dKV, dQ0, dQgam, dKgam, nullptr, nullptr, dK8_0, dSc_0, dPT, dPos, 16, HQ, HKV, 1000000.0f, 1e-6f, nullptr);
    qsa_fused_norm_rope_scatter_k8v8_vec_kernel<256, 64><<<dim3(4, HQ + HKV), 128>>>(
        dQG, dKV, dQ1, dQgam, dKgam, nullptr, nullptr, dK8_1, dSc_1, dPT, dPos, 16, HQ, HKV, 1000000.0f, 1e-6f, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> hK8_0(k8_bytes), hK8_1(k8_bytes);
    std::vector<float> hSc_0(sc_cnt), hSc_1(sc_cnt);
    CK(cudaMemcpy(hK8_0.data(), dK8_0, k8_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hK8_1.data(), dK8_1, k8_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hSc_0.data(), dSc_0, sc_cnt * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hSc_1.data(), dSc_1, sc_cnt * sizeof(float), cudaMemcpyDeviceToHost));
    size_t k8_byte_diffs = 0;
    for (size_t i = 0; i < k8_bytes; ++i) if (hK8_0[i] != hK8_1[i]) ++k8_byte_diffs;
    Metric msc = compare_vecs(hSc_0, hSc_1);
    std::printf("  K8V8 Scatter KV write parity (T=16): byte_diffs=%zu sc_cos=%.9f sc_max=%.2e\n",
                k8_byte_diffs, msc.cos, msc.max_abs);
    check_gate(k8_byte_diffs == 0 && msc.cos >= 0.999999 && msc.nan_inf == 0, "K8V8 scatter parity");

    // [3C] Exact K8V8 Tree Commit KV write parity (`launch_qsa_commit_tree_path_k8v8` X2 vs legacy)
    int32_t* dWin;
    CK(cudaMalloc(&dWin, MAX_T * sizeof(int32_t)));
    std::vector<int32_t> hWin(MAX_T);
    for (int i = 0; i < MAX_T; ++i) hWin[i] = i;
    CK(cudaMemcpy(dWin, hWin.data(), MAX_T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(dK8_0, 0, k8_bytes)); CK(cudaMemset(dK8_1, 0, k8_bytes));
    CK(cudaMemset(dSc_0, 0, sc_cnt * sizeof(float))); CK(cudaMemset(dSc_1, 0, sc_cnt * sizeof(float)));
    optc_set_qsa_k8v8_x2(false);
    launch_qsa_commit_tree_path_k8v8(dK0, dV0, dWin, 2040, 16, HKV, dK8_0, dSc_0, dPT);
    optc_set_qsa_k8v8_x2(true);
    launch_qsa_commit_tree_path_k8v8(dK0, dV0, dWin, 2040, 16, HKV, dK8_1, dSc_1, dPT);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hK8_0.data(), dK8_0, k8_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hK8_1.data(), dK8_1, k8_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hSc_0.data(), dSc_0, sc_cnt * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hSc_1.data(), dSc_1, sc_cnt * sizeof(float), cudaMemcpyDeviceToHost));
    size_t commit_diffs = 0;
    for (size_t i = 0; i < k8_bytes; ++i) if (hK8_0[i] != hK8_1[i]) ++commit_diffs;
    Metric mcsc = compare_vecs(hSc_0, hSc_1);
    std::printf("  K8V8 TreeCommit KV write parity (T=16): byte_diffs=%zu sc_cos=%.9f sc_max=%.2e\n",
                commit_diffs, mcsc.cos, mcsc.max_abs);
    check_gate(commit_diffs == 0 && mcsc.max_abs == 0.0, "K8V8 TreeCommit exact KV parity");
    cudaFree(dWin);

    const size_t db_tr = verify_graph_10x_det([&](cudaStream_t st) {
        optc_set_qsa_k8v8_x2(true);
        launch_qsa_tree_norm_rope_transient(dQG, dKV, dQ1, dK1, dV1, dQgam, dKgam, dPos, 16, HQ, HKV, st, 1000000.0f, 1e-6f, 2 * C_q, 2 * C_kv);
    }, dQ1, static_cast<size_t>(16) * C_q * 2);
    std::printf("  TreeRoPE X2 T=16 | 10x Graph diff_bits = %zu\n", db_tr);
    check_gate(db_tr == 0, "TreeRoPE 10x Graph determinism");

    cudaFree(dQG); cudaFree(dKV); cudaFree(dQ0); cudaFree(dQ1); cudaFree(dK0); cudaFree(dK1); cudaFree(dV0); cudaFree(dV1);
    cudaFree(dQgam); cudaFree(dKgam); cudaFree(dPos); cudaFree(dPT);
    cudaFree(dK8_0); cudaFree(dK8_1); cudaFree(dSc_0); cudaFree(dSc_1);
}

} // namespace

int main() {
    L2Flusher flusher;
    flusher.init(128ULL * 1024ULL * 1024ULL);

    run_flash_decode_k8v8_suite(flusher);
    run_indexer_suite(flusher);
    run_rope_scatter_suite(flusher);

    flusher.destroy();
    std::printf("\n====================================================================\n");
    std::printf("WAVE X2 VERIFICATION RESULT: %s (failures=%d)\n",
                (g_failures == 0) ? "PASS" : "FAIL", g_failures);
    std::printf("====================================================================\n");
    return (g_failures == 0) ? 0 : 1;
}
