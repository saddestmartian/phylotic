// Wave V2 (WT-V2) Standalone Verification, 10x CUDA-Graph Determinism, and Paired Cold-L2 Benchmark
//   Target A: T=2..16 Fused LDG.256 Router (`OPTC_ROUTER_T16_V2`, both BF16TC worklist & CSR paths)
//   Target B: T=8..16 0-SMEM 0-Barrier LDG.256 MoE GU & Down + Vec8 Combine (`OPTC_MOE_T16_V2`)
//
// Build (sm_120a, CUDA 13.2):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math --ptxas-options=-v -Xcompiler "/EHsc /utf-8" \
//        -Itools/optc-engine/include -Itools/optc-engine/kernels \
//        tools/optc-engine/tests/test_wave_v2_moe_router_t16.cu -o test_wave_v2_moe_router_t16.exe

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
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

#include "router_topk_sort.cuh"
#include "moe_nvfp4_bf16tc_decode.cuh"

using namespace optc::kernels;

#define CK(call)                                                                           \
    do {                                                                                   \
        cudaError_t err__ = (call);                                                        \
        if (err__ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "[CUDA ERR] %s:%d: %s\n", __FILE__, __LINE__,             \
                         cudaGetErrorString(err__));                                       \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

#define CHECK(cond, ...)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);                    \
            std::fprintf(stderr, __VA_ARGS__);                                             \
            std::fprintf(stderr, "\n");                                                    \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

// ============================================================================
// Deterministic GPU Initializers & L2 Flush
// ============================================================================
__device__ __forceinline__ uint64_t v2_sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void v2_init_bf16_kernel(__nv_bfloat16* dst, size_t n, float scale, bool outliers, uint64_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint64_t r = v2_sm64(seed + i);
        float u = (static_cast<float>(r & 0xFFFFu) * (2.0f / 65535.0f)) - 1.0f;
        if (outliers && ((r & 0x3F0000u) == 0u)) u *= 5.0f;
        dst[i] = __float2bfloat16_rn(u * scale);
    }
}

__global__ void v2_init_f32_kernel(float* dst, size_t n, float lo, float hi, uint64_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float u = static_cast<float>(v2_sm64(seed + i) & 0xFFFFFFu) * (1.0f / 16777216.0f);
        dst[i] = lo + (hi - lo) * u;
    }
}

__global__ void v2_init_nvfp4_kernel(uint64_t* W_q4, uint8_t* W_s1, size_t n_g16, uint64_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_g16) {
        W_q4[i] = v2_sm64(seed + i * 2ULL);
        const uint64_t rs = v2_sm64(seed + i * 2ULL + 1ULL);
        W_s1[i] = ((rs & 0xFFu) == 0u) ? static_cast<uint8_t>(0u)
                                       : static_cast<uint8_t>(0x14u + (rs % 0x2Fu));
    }
}

__global__ void v2_flush_l2_kernel(uint4* buf, size_t n_u4, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        uint4 v = buf[i];
        v.x ^= salt;
        buf[i] = v;
    }
}

static double calc_cos_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b, float* max_abs_out = nullptr) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = __bfloat162float(a[i]);
        const float fb = __bfloat162float(b[i]);
        dot += static_cast<double>(fa) * static_cast<double>(fb);
        na  += static_cast<double>(fa) * static_cast<double>(fa);
        nb  += static_cast<double>(fb) * static_cast<double>(fb);
        mx   = std::max(mx, std::fabs(fa - fb));
    }
    if (max_abs_out) *max_abs_out = mx;
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

static size_t count_diff_bits_u16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    size_t diff = 0;
    const auto* pa = reinterpret_cast<const uint16_t*>(a.data());
    const auto* pb = reinterpret_cast<const uint16_t*>(b.data());
    for (size_t i = 0; i < a.size(); ++i) {
        if (pa[i] != pb[i]) ++diff;
    }
    return diff;
}

// ============================================================================
// Routing Worklist Generator (Zipf Real-Like & Uniform & Edge Cases)
// ============================================================================
enum class RouteDist { Zipf, Uniform, EdgeU1, EdgeU128 };

struct HostWorklist {
    int32_t  U = 0;
    int32_t  unique_exp[128] = {};
    uint32_t slot_mask_lo[128] = {};
    uint32_t slot_mask_hi[128] = {};
    uint32_t slot_mask_w2[128] = {};
    uint32_t slot_mask_w3[128] = {};
    float    tok_weights[128] = {};
};

static HostWorklist build_worklist(int T, int K, int E, RouteDist dist, uint64_t seed) {
    HostWorklist hw{};
    std::mt19937_64 rng(seed);
    std::vector<int> perm(E);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<double> cdf(E, 0.0);
    double sum = 0.0;
    for (int i = 0; i < E; ++i) {
        sum += 1.0 / std::pow(static_cast<double>(i + 1), 1.05);
        cdf[i] = sum;
    }
    for (int i = 0; i < E; ++i) cdf[i] /= sum;

    std::vector<int> exp_to_u(E, -1);
    int next_e = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<int> picked;
        if (dist == RouteDist::EdgeU1) {
            for (int k = 0; k < K; ++k) picked.push_back(perm[0]);
        } else if (dist == RouteDist::EdgeU128) {
            for (int k = 0; k < K; ++k) picked.push_back(perm[(next_e++) % E]);
        } else {
            while (static_cast<int>(picked.size()) < K) {
                int cand = 0;
                if (dist == RouteDist::Zipf) {
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    int idx = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                    if (idx >= E) idx = E - 1;
                    cand = perm[idx];
                } else {
                    cand = static_cast<int>(rng() % static_cast<uint64_t>(E));
                }
                if (std::find(picked.begin(), picked.end(), cand) == picked.end()) {
                    picked.push_back(cand);
                }
            }
        }
        float wsum = 0.0f;
        float ws[8] = {};
        for (int k = 0; k < K; ++k) {
            ws[k] = 0.1f + static_cast<float>(rng() & 0xFFFFu) / 65535.0f;
            wsum += ws[k];
        }
        for (int k = 0; k < K; ++k) {
            const int e = picked[k];
            int u = exp_to_u[e];
            if (u < 0) {
                u = hw.U++;
                exp_to_u[e] = u;
                hw.unique_exp[u] = e;
            }
            const int slot = t * 8 + k;
            if (slot < 32)       hw.slot_mask_lo[u] |= (1u << slot);
            else if (slot < 64)  hw.slot_mask_hi[u] |= (1u << (slot - 32));
            else if (slot < 96)  hw.slot_mask_w2[u] |= (1u << (slot - 64));
            else                 hw.slot_mask_w3[u] |= (1u << (slot - 96));
            hw.tok_weights[slot] = ws[k] / wsum;
        }
    }
    return hw;
}

static void upload_worklist(const MoeBf16TcWorkspace& ws, const HostWorklist& hw) {
    CK(cudaMemcpy(ws.d_u_active,   &hw.U,           sizeof(int32_t),         cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ws.unique_exp,   hw.unique_exp,   128 * sizeof(int32_t),   cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ws.slot_mask_lo, hw.slot_mask_lo, 128 * sizeof(uint32_t),  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ws.slot_mask_hi, hw.slot_mask_hi, 128 * sizeof(uint32_t),  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ws.slot_mask_w2, hw.slot_mask_w2, 128 * sizeof(uint32_t),  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ws.slot_mask_w3, hw.slot_mask_w3, 128 * sizeof(uint32_t),  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ws.tok_weights,  hw.tok_weights,  128 * sizeof(float),     cudaMemcpyHostToDevice));
}

// ============================================================================
// PART 1: Target A — Router Parity, 10x Graph Replay & Cold-L2 Benchmark
// ============================================================================
static void run_router_bf16tc_suite(uint4* d_l2_flush, size_t l2_flush_u4) {
    std::printf("\n==========================================================================================\n");
    std::printf("TARGET A1: BF16TC Worklist Router (`launch_moe_bf16tc_router_worklist`) Parity & Cold-L2\n");
    std::printf("==========================================================================================\n");

    const int E = 256, H = 2048;
    void* d_ws_base = nullptr;
    CK(cudaMalloc(&d_ws_base, moe_bf16tc_workspace_bytes(E, 512)));
    MoeBf16TcWorkspace ws = make_moe_bf16tc_workspace(d_ws_base, E, 512);
    CK(init_moe_bf16tc_workspace(ws));

    __nv_bfloat16 *d_X = nullptr, *d_W = nullptr, *d_Wsh = nullptr;
    int32_t* d_raw_e = nullptr;
    float*   d_raw_w = nullptr;
    CK(cudaMalloc(&d_X,     16ULL * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_W,     static_cast<size_t>(E) * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Wsh,   static_cast<size_t>(H) * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_raw_e, 128 * sizeof(int32_t)));
    CK(cudaMalloc(&d_raw_w, 128 * sizeof(float)));

    v2_init_bf16_kernel<<<(16 * H + 255) / 256, 256>>>(d_X, 16 * H, 0.35f, true, 101);
    v2_init_bf16_kernel<<<(E * H + 255) / 256, 256>>>(d_W, E * H, 0.25f, false, 202);
    v2_init_bf16_kernel<<<(H + 255) / 256, 256>>>(d_Wsh, H, 0.25f, false, 303);
    CK(cudaDeviceSynchronize());

    struct RouterSnap {
        int32_t  U = 0;
        std::vector<int32_t>  raw_e, unique_exp;
        std::vector<uint32_t> m0, m1, m2, m3;
        std::vector<float>    raw_w, tok_w, sh_g;
    };
    auto run_snap = [&](int mode, int T, int K, bool with_sh) -> RouterSnap {
        optc_set_router_t16_v2_mode(mode);
        CK(cudaMemset(ws.unique_exp,   0, 128 * sizeof(int32_t)));
        CK(cudaMemset(ws.slot_mask_lo, 0, 128 * sizeof(uint32_t)));
        CK(cudaMemset(ws.slot_mask_hi, 0, 128 * sizeof(uint32_t)));
        CK(cudaMemset(ws.slot_mask_w2, 0, 128 * sizeof(uint32_t)));
        CK(cudaMemset(ws.slot_mask_w3, 0, 128 * sizeof(uint32_t)));
        launch_moe_bf16tc_router_worklist(
            d_X, d_W, with_sh ? d_Wsh : nullptr, ws, T, H, E, K, nullptr, d_raw_e, d_raw_w);
        CK(cudaDeviceSynchronize());
        RouterSnap s;
        s.raw_e.resize(T * K); s.raw_w.resize(T * K);
        s.unique_exp.resize(128); s.m0.resize(128); s.m1.resize(128); s.m2.resize(128); s.m3.resize(128);
        s.tok_w.resize(128); s.sh_g.resize(16);
        CK(cudaMemcpy(&s.U, ws.d_u_active, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.raw_e.data(),      d_raw_e,         T * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.raw_w.data(),      d_raw_w,         T * K * sizeof(float),   cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.unique_exp.data(), ws.unique_exp,   128 * sizeof(int32_t),   cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.m0.data(),         ws.slot_mask_lo, 128 * sizeof(uint32_t),  cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.m1.data(),         ws.slot_mask_hi, 128 * sizeof(uint32_t),  cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.m2.data(),         ws.slot_mask_w2, 128 * sizeof(uint32_t),  cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.m3.data(),         ws.slot_mask_w3, 128 * sizeof(uint32_t),  cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.tok_w.data(),      ws.tok_weights,  128 * sizeof(float),     cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.sh_g.data(),       ws.sh_gate,      16 * sizeof(float),      cudaMemcpyDeviceToHost));
        return s;
    };

    const int Ts[] = {1, 2, 4, 8, 16};
    const int Ks[] = {4, 6, 8};
    for (int mode : {1}) {
        std::printf("--- Parity Check: V2 Mode %d vs Baseline (Mode 0) ---\n", mode);
        for (int T : Ts) {
            for (int K : Ks) {
                for (bool with_sh : {true, false}) {
                    RouterSnap ref = run_snap(0, T, K, with_sh);
                    RouterSnap tst = run_snap(mode, T, K, with_sh);
                    CHECK(tst.U == ref.U, "T=%d K=%d sh=%d U mismatch: %d vs %d", T, K, with_sh, tst.U, ref.U);
                    for (int i = 0; i < T * K; ++i) {
                        CHECK(tst.raw_e[i] == ref.raw_e[i], "T=%d K=%d idx mismatch at %d: %d vs %d", T, K, i, tst.raw_e[i], ref.raw_e[i]);
                    }
                    float max_dw = 0.0f, max_dsh = 0.0f;
                    for (int i = 0; i < T * K; ++i) max_dw = std::max(max_dw, std::fabs(tst.raw_w[i] - ref.raw_w[i]));
                    for (int i = 0; i < T; ++i)     max_dsh = std::max(max_dsh, std::fabs(tst.sh_g[i] - ref.sh_g[i]));
                    for (int u = 0; u < ref.U; ++u) {
                        CHECK(tst.unique_exp[u] == ref.unique_exp[u], "unique_exp[%d] mismatch", u);
                        CHECK(tst.m0[u] == ref.m0[u] && tst.m1[u] == ref.m1[u], "mask lo/hi mismatch at u=%d", u);
                        if (T > 8) CHECK(tst.m2[u] == ref.m2[u] && tst.m3[u] == ref.m3[u], "mask w2/w3 mismatch at u=%d", u);
                    }
                    CHECK(max_dw < 1e-6f && max_dsh < 1e-6f, "T=%d K=%d max_dw=%.3e max_dsh=%.3e", T, K, max_dw, max_dsh);
                }
            }
            std::printf("  Mode %d T=%2d (K=4,6,8; with/without W_sh_gate): exact top-K & worklist, max_abs < 1e-6 PASS\n", mode, T);
        }
    }

    // 10x CUDA Graph Determinism (40L)
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    for (int mode : {1}) {
        optc_set_router_t16_v2_mode(mode);
        for (int T : {8, 16}) {
            cudaGraph_t graph; cudaGraphExec_t exec;
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int l = 0; l < 40; ++l) {
                launch_moe_bf16tc_router_worklist(d_X, d_W, d_Wsh, ws, T, H, E, 8, stream, d_raw_e, d_raw_w);
            }
            CK(cudaStreamEndCapture(stream, &graph));
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            std::vector<uint32_t> ref_e(T * 8), ref_w(T * 8), cur_e(T * 8), cur_w(T * 8);
            for (int rep = 0; rep < 10; ++rep) {
                CK(cudaGraphLaunch(exec, stream));
                CK(cudaStreamSynchronize(stream));
                CK(cudaMemcpy(cur_e.data(), d_raw_e, T * 8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(cur_w.data(), d_raw_w, T * 8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                if (rep == 0) { ref_e = cur_e; ref_w = cur_w; }
                else {
                    CHECK(cur_e == ref_e && cur_w == ref_w, "Graph replay mismatch mode=%d T=%d rep=%d", mode, T, rep);
                }
            }
            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));
        }
        std::printf("  Mode %d (T=8,16): 10x 40L CUDA Graph replay diff_bits == 0 PASS\n", mode);
    }

    // Paired Cold-L2 40L Benchmark (40 distinct layers = 40 MiB + 144 MiB L2 flush every iter!)
    constexpr int N_LAYERS = 40;
    __nv_bfloat16 *d_W40 = nullptr, *d_Wsh40 = nullptr;
    CK(cudaMalloc(&d_W40,   static_cast<size_t>(N_LAYERS) * E * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Wsh40, static_cast<size_t>(N_LAYERS) * H * sizeof(__nv_bfloat16)));
    v2_init_bf16_kernel<<<(static_cast<size_t>(N_LAYERS) * E * H + 255) / 256, 256>>>(d_W40, static_cast<size_t>(N_LAYERS) * E * H, 0.25f, false, 555);
    v2_init_bf16_kernel<<<(static_cast<size_t>(N_LAYERS) * H + 255) / 256, 256>>>(d_Wsh40, static_cast<size_t>(N_LAYERS) * H, 0.25f, false, 666);
    CK(cudaDeviceSynchronize());

    auto measure_rtr_40l = [&](int mode, int T, int n_iters = 15) -> double {
        optc_set_router_t16_v2_mode(mode);
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < N_LAYERS; ++l) {
            launch_moe_bf16tc_router_worklist(
                d_X, d_W40 + static_cast<size_t>(l) * E * H, d_Wsh40 + static_cast<size_t>(l) * H,
                ws, T, H, E, 8, stream);
        }
        CK(cudaStreamEndCapture(stream, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        for (int i = 0; i < 3; ++i) {
            v2_flush_l2_kernel<<<static_cast<unsigned>((l2_flush_u4 + 255) / 256), 256, 0, stream>>>(d_l2_flush, l2_flush_u4, i + 1u);
            CK(cudaGraphLaunch(ge, stream));
        }
        CK(cudaStreamSynchronize(stream));
        std::vector<double> ts;
        for (int i = 0; i < n_iters; ++i) {
            v2_flush_l2_kernel<<<static_cast<unsigned>((l2_flush_u4 + 255) / 256), 256, 0, stream>>>(d_l2_flush, l2_flush_u4, i + 100u);
            CK(cudaEventRecord(e0, stream));
            CK(cudaGraphLaunch(ge, stream));
            CK(cudaEventRecord(e1, stream));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1));
            ts.push_back(static_cast<double>(ms) * 1000.0);
        }
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };

    std::printf("\n--- Paired Cold-L2 40-Layer Router Benchmark (us/40L, CTL1 -> CAND -> CTL2) ---\n");
    std::printf("  T  | Cand   | CTL1(us) | CAND(us) | CTL2(us) | CTLavg | Saved(us) | Speedup\n");
    std::printf("-----+--------+----------+----------+----------+--------+-----------+--------\n");
    for (int T : {2, 4, 8, 16}) {
        for (int mode : {1}) {
            double c1 = measure_rtr_40l(0, T);
            double cd = measure_rtr_40l(mode, T);
            double c2 = measure_rtr_40l(0, T);
            double ctl = 0.5 * (c1 + c2);
            std::printf(" %2d  | V2-M%d  | %8.1f | %8.1f | %8.1f | %6.1f | %+9.1f |  %5.2fx\n",
                        T, mode, c1, cd, c2, ctl, ctl - cd, ctl / cd);
        }
    }

    CK(cudaFree(d_W40)); CK(cudaFree(d_Wsh40));
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_X)); CK(cudaFree(d_W)); CK(cudaFree(d_Wsh));
    CK(cudaFree(d_raw_e)); CK(cudaFree(d_raw_w)); CK(cudaFree(d_ws_base));
}

static void run_router_csr_suite(uint4* d_l2_flush, size_t l2_flush_u4) {
    std::printf("\n==========================================================================================\n");
    std::printf("TARGET A2: CSR Router (`launch_router_topk_sort` in router_topk_sort.cuh) Parity & Cold-L2\n");
    std::printf("==========================================================================================\n");

    const int E = 256, H = 2048;
    __nv_bfloat16 *d_X = nullptr, *d_W = nullptr;
    float *d_logits = nullptr, *d_raw_w = nullptr, *d_tok_w = nullptr;
    int32_t *d_raw_e = nullptr, *d_U = nullptr, *d_aexp = nullptr, *d_toff = nullptr, *d_tids = nullptr, *d_smap = nullptr;
    CK(cudaMalloc(&d_X,      16ULL * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_W,      static_cast<size_t>(E) * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_logits, 16ULL * E * 8 * sizeof(float)));
    CK(cudaMalloc(&d_raw_e,  128 * sizeof(int32_t)));
    CK(cudaMalloc(&d_raw_w,  128 * sizeof(float)));
    CK(cudaMalloc(&d_U,      sizeof(int32_t)));
    CK(cudaMalloc(&d_aexp,   256 * sizeof(int32_t)));
    CK(cudaMalloc(&d_toff,   257 * sizeof(int32_t)));
    CK(cudaMalloc(&d_tids,   128 * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok_w,  128 * sizeof(float)));
    CK(cudaMalloc(&d_smap,   128 * sizeof(int32_t)));

    v2_init_bf16_kernel<<<(16 * H + 255) / 256, 256>>>(d_X, 16 * H, 0.35f, true, 701);
    v2_init_bf16_kernel<<<(E * H + 255) / 256, 256>>>(d_W, E * H, 0.25f, false, 802);
    CK(cudaDeviceSynchronize());

    struct CsrSnap {
        int32_t U = 0;
        std::vector<int32_t> raw_e, aexp, toff, tids, smap;
        std::vector<float>   raw_w, tok_w;
    };
    auto run_csr = [&](bool v2, int T, int K) -> CsrSnap {
        optc_set_csr_router_t16_v2_enabled(v2);
        launch_router_topk_sort(
            d_X, d_W, d_logits, d_raw_e, d_raw_w, d_U, d_aexp, d_toff, d_tids, d_tok_w, d_smap,
            T, H, E, K, nullptr, false);
        CK(cudaDeviceSynchronize());
        CsrSnap s;
        CK(cudaMemcpy(&s.U, d_U, sizeof(int32_t), cudaMemcpyDeviceToHost));
        s.raw_e.resize(T * K); s.raw_w.resize(T * K);
        s.aexp.resize(s.U); s.toff.resize(s.U + 1);
        s.tids.resize(T * K); s.tok_w.resize(T * K); s.smap.resize(T * K);
        CK(cudaMemcpy(s.raw_e.data(), d_raw_e, T * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.raw_w.data(), d_raw_w, T * K * sizeof(float),   cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.aexp.data(),  d_aexp,  s.U * sizeof(int32_t),   cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.toff.data(),  d_toff,  (s.U + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.tids.data(),  d_tids,  T * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.tok_w.data(), d_tok_w, T * K * sizeof(float),   cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.smap.data(),  d_smap,  T * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        return s;
    };

    for (int T : {1, 2, 4, 8, 16}) {
        for (int K : {4, 6, 8}) {
            CsrSnap ref = run_csr(false, T, K);
            CsrSnap tst = run_csr(true,  T, K);
            CHECK(tst.U == ref.U, "CSR T=%d K=%d U mismatch %d vs %d", T, K, tst.U, ref.U);
            CHECK(tst.raw_e == ref.raw_e, "CSR T=%d K=%d raw_e mismatch", T, K);
            CHECK(tst.aexp == ref.aexp && tst.toff == ref.toff, "CSR T=%d K=%d aexp/toff mismatch", T, K);
            CHECK(tst.tids == ref.tids && tst.smap == ref.smap, "CSR T=%d K=%d tids/smap mismatch", T, K);
            float max_dw = 0.0f;
            for (int i = 0; i < T * K; ++i) {
                max_dw = std::max(max_dw, std::fabs(tst.raw_w[i] - ref.raw_w[i]));
                max_dw = std::max(max_dw, std::fabs(tst.tok_w[i] - ref.tok_w[i]));
            }
            CHECK(max_dw < 1e-6f, "CSR T=%d K=%d max_dw=%.3e", T, K, max_dw);
        }
        std::printf("  CSR Router T=%2d (K=4,6,8): exact top-K & CSR arrays, max_abs < 1e-6 PASS\n", T);
    }

    // Paired Cold-L2 40L Benchmark
    constexpr int N_LAYERS = 40;
    __nv_bfloat16* d_W40 = nullptr;
    CK(cudaMalloc(&d_W40, static_cast<size_t>(N_LAYERS) * E * H * sizeof(__nv_bfloat16)));
    v2_init_bf16_kernel<<<(static_cast<size_t>(N_LAYERS) * E * H + 255) / 256, 256>>>(d_W40, static_cast<size_t>(N_LAYERS) * E * H, 0.25f, false, 909);
    CK(cudaDeviceSynchronize());

    cudaStream_t stream; CK(cudaStreamCreate(&stream));
    auto measure_csr_40l = [&](bool v2, int T, int n_iters = 15) -> double {
        optc_set_csr_router_t16_v2_enabled(v2);
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < N_LAYERS; ++l) {
            launch_router_topk_sort(
                d_X, d_W40 + static_cast<size_t>(l) * E * H, d_logits, d_raw_e, d_raw_w,
                d_U, d_aexp, d_toff, d_tids, d_tok_w, d_smap, T, H, E, 8, stream, false);
        }
        CK(cudaStreamEndCapture(stream, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        for (int i = 0; i < 3; ++i) {
            v2_flush_l2_kernel<<<static_cast<unsigned>((l2_flush_u4 + 255) / 256), 256, 0, stream>>>(d_l2_flush, l2_flush_u4, i + 1u);
            CK(cudaGraphLaunch(ge, stream));
        }
        CK(cudaStreamSynchronize(stream));
        std::vector<double> ts;
        for (int i = 0; i < n_iters; ++i) {
            v2_flush_l2_kernel<<<static_cast<unsigned>((l2_flush_u4 + 255) / 256), 256, 0, stream>>>(d_l2_flush, l2_flush_u4, i + 200u);
            CK(cudaEventRecord(e0, stream));
            CK(cudaGraphLaunch(ge, stream));
            CK(cudaEventRecord(e1, stream));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1));
            ts.push_back(static_cast<double>(ms) * 1000.0);
        }
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };

    std::printf("\n--- Paired Cold-L2 40-Layer CSR Router Benchmark (us/40L) ---\n");
    std::printf("  T  | CTL1(us) | CAND(us) | CTL2(us) | CTLavg | Saved(us) | Speedup\n");
    std::printf("-----+----------+----------+----------+--------+-----------+--------\n");
    for (int T : {2, 4, 8, 16}) {
        double c1 = measure_csr_40l(false, T);
        double cd = measure_csr_40l(true,  T);
        double c2 = measure_csr_40l(false, T);
        double ctl = 0.5 * (c1 + c2);
        std::printf(" %2d  | %8.1f | %8.1f | %8.1f | %6.1f | %+9.1f |  %5.2fx\n",
                    T, c1, cd, c2, ctl, ctl - cd, ctl / cd);
    }

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_W40)); CK(cudaFree(d_X)); CK(cudaFree(d_W)); CK(cudaFree(d_logits));
    CK(cudaFree(d_raw_e)); CK(cudaFree(d_raw_w)); CK(cudaFree(d_U)); CK(cudaFree(d_aexp));
    CK(cudaFree(d_toff)); CK(cudaFree(d_tids)); CK(cudaFree(d_tok_w)); CK(cudaFree(d_smap));
}

// ============================================================================
// PART 2: Target B — MoE GU & Down Parity, 10x Graph Replay & Cold-L2 Benchmark
// ============================================================================
struct ExpertBank {
    uint64_t *wg_q4 = nullptr, *wu_q4 = nullptr, *wd_q4 = nullptr;
    uint8_t  *wg_s1 = nullptr, *wu_s1 = nullptr, *wd_s1 = nullptr;
    float    *wg_s2 = nullptr, *wu_s2 = nullptr, *wd_s2 = nullptr;

    void alloc_init(int E, int H, int I, uint64_t seed) {
        const size_t gu_g16 = static_cast<size_t>(E) * I * (H >> 4);
        const size_t dn_g16 = static_cast<size_t>(E) * H * (I >> 4);
        CK(cudaMalloc(&wg_q4, gu_g16 * sizeof(uint64_t)));
        CK(cudaMalloc(&wg_s1, gu_g16 * sizeof(uint8_t)));
        CK(cudaMalloc(&wg_s2, E * sizeof(float)));
        CK(cudaMalloc(&wu_q4, gu_g16 * sizeof(uint64_t)));
        CK(cudaMalloc(&wu_s1, gu_g16 * sizeof(uint8_t)));
        CK(cudaMalloc(&wu_s2, E * sizeof(float)));
        CK(cudaMalloc(&wd_q4, dn_g16 * sizeof(uint64_t)));
        CK(cudaMalloc(&wd_s1, dn_g16 * sizeof(uint8_t)));
        CK(cudaMalloc(&wd_s2, E * sizeof(float)));
        v2_init_nvfp4_kernel<<<static_cast<unsigned>((gu_g16 + 255) / 256), 256>>>(wg_q4, wg_s1, gu_g16, seed + 1);
        v2_init_nvfp4_kernel<<<static_cast<unsigned>((gu_g16 + 255) / 256), 256>>>(wu_q4, wu_s1, gu_g16, seed + 2);
        v2_init_nvfp4_kernel<<<static_cast<unsigned>((dn_g16 + 255) / 256), 256>>>(wd_q4, wd_s1, dn_g16, seed + 3);
        v2_init_f32_kernel<<<1, 256>>>(wg_s2, E, 0.004f, 0.012f, seed + 4);
        v2_init_f32_kernel<<<1, 256>>>(wu_s2, E, 0.004f, 0.012f, seed + 5);
        v2_init_f32_kernel<<<1, 256>>>(wd_s2, E, 0.004f, 0.012f, seed + 6);
    }
    void free_all() {
        cudaFree(wg_q4); cudaFree(wg_s1); cudaFree(wg_s2);
        cudaFree(wu_q4); cudaFree(wu_s1); cudaFree(wu_s2);
        cudaFree(wd_q4); cudaFree(wd_s1); cudaFree(wd_s2);
    }
};

static void run_moe_suite(uint4* d_l2_flush, size_t l2_flush_u4) {
    std::printf("\n==========================================================================================\n");
    std::printf("TARGET B: MoE GU & Down (`OPTC_MOE_T16_V2`) Parity, 10x Graph Replay & Cold-L2 (1.81 GB)\n");
    std::printf("==========================================================================================\n");

    static constexpr int E = 256, K = 8, H = 2048, I = 512, N_BANKS = 4, N_LAYERS = 40;
    ExpertBank banks[N_BANKS];
    for (int b = 0; b < N_BANKS; ++b) banks[b].alloc_init(E, H, I, 0x100000ULL + b * 10007ULL);

    void* d_ws_base = nullptr;
    CK(cudaMalloc(&d_ws_base, moe_bf16tc_workspace_bytes(E, I)));
    MoeBf16TcWorkspace base_ws = make_moe_bf16tc_workspace(d_ws_base, E, I);
    CK(init_moe_bf16tc_workspace(base_ws));

    void* d_route_buf = nullptr;
    const size_t per_layer_bytes = 4096;
    CK(cudaMalloc(&d_route_buf, N_LAYERS * per_layer_bytes));
    MoeBf16TcWorkspace layer_ws[N_LAYERS];
    for (int l = 0; l < N_LAYERS; ++l) {
        layer_ws[l] = base_ws;
        uint8_t* p = static_cast<uint8_t*>(d_route_buf) + l * per_layer_bytes;
        layer_ws[l].d_u_active   = reinterpret_cast<int32_t*>(p + 0);
        layer_ws[l].unique_exp   = reinterpret_cast<int32_t*>(p + 256);
        layer_ws[l].slot_mask_lo = reinterpret_cast<uint32_t*>(p + 768);
        layer_ws[l].slot_mask_hi = reinterpret_cast<uint32_t*>(p + 1280);
        layer_ws[l].slot_mask_w2 = reinterpret_cast<uint32_t*>(p + 1792);
        layer_ws[l].slot_mask_w3 = reinterpret_cast<uint32_t*>(p + 2304);
        layer_ws[l].tok_weights  = reinterpret_cast<float*>(p + 2816);
    }

    __nv_bfloat16 *d_X = nullptr, *d_Shared = nullptr, *d_Xhc4_a = nullptr, *d_Xhc4_b = nullptr, *d_Y_a = nullptr, *d_Y_b = nullptr;
    float* d_hc_inj = nullptr;
    CK(cudaMalloc(&d_X,      16ULL * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Shared, 16ULL * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Xhc4_a, 16ULL * 4 * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Xhc4_b, 16ULL * 4 * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_a,    16ULL * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_b,    16ULL * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_hc_inj, 16ULL * 4 * sizeof(float)));

    v2_init_bf16_kernel<<<(16 * H + 255) / 256, 256>>>(d_X, 16 * H, 0.7f, true, 3001);
    v2_init_bf16_kernel<<<(16 * H + 255) / 256, 256>>>(d_Shared, 16 * H, 0.5f, false, 3002);
    v2_init_f32_kernel<<<1, 64>>>(d_hc_inj, 64, -1.5f, 1.5f, 3004);
    v2_init_f32_kernel<<<1, 32>>>(base_ws.sh_gate, 16, 0.1f, 0.9f, 3005);
    CK(cudaDeviceSynchronize());

    // 1. Parity Suite across T=2, 4, 8, 12, 16 and Zipf / Uniform / EdgeU1 / EdgeU128
    std::printf("--- Gate 1: Parity vs Baseline (`OPTC_MOE_T16_V2=0`) ---\n");
    for (int mode : {1}) {
        for (int T : {2, 4, 8, 12, 16}) {
            const RouteDist dists[] = {RouteDist::Zipf, RouteDist::Uniform, RouteDist::EdgeU1, RouteDist::EdgeU128};
            const char* dnames[] = {"Zipf", "Unif", "EdgeU1", "EdgeU128"};
            for (int di = 0; di < 4; ++di) {
                HostWorklist hw = build_worklist(T, K, E, dists[di], 0x20000ULL + T * 31 + di * 7);
                upload_worklist(base_ws, hw);

                // GU Parity
                CK(cudaMemset(base_ws.mid_bf16, 0, 128ULL * I * sizeof(__nv_bfloat16)));
                optc_set_moe_t16_v2_mode(0);
                launch_moe_bf16tc_gu_swiglu(d_X, banks[0].wg_q4, banks[0].wg_s1, banks[0].wg_s2,
                                            banks[0].wu_q4, banks[0].wu_s1, banks[0].wu_s2, base_ws, T, K, H, I, E);
                CK(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> mid_ref(T * 8 * I), mid_tst(T * 8 * I);
                CK(cudaMemcpy(mid_ref.data(), base_ws.mid_bf16, T * 8 * I * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

                CK(cudaMemset(base_ws.mid_bf16, 0, 128ULL * I * sizeof(__nv_bfloat16)));
                optc_set_moe_t16_v2_mode(mode);
                launch_moe_bf16tc_gu_swiglu(d_X, banks[0].wg_q4, banks[0].wg_s1, banks[0].wg_s2,
                                            banks[0].wu_q4, banks[0].wu_s1, banks[0].wu_s2, base_ws, T, K, H, I, E);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(mid_tst.data(), base_ws.mid_bf16, T * 8 * I * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

                float max_gu = 0.0f;
                const double cos_gu = calc_cos_bf16(mid_ref, mid_tst, &max_gu);
                CHECK(cos_gu >= 0.999999, "GU parity fail mode=%d T=%d dist=%s cos=%.9f max=%.4e", mode, T, dnames[di], cos_gu, max_gu);

                // Down + Combine + HC4 Parity (using identical mid_ref so Down is isolated!)
                CK(cudaMemcpy(base_ws.mid_bf16, mid_ref.data(), T * 8 * I * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                v2_init_bf16_kernel<<<(16 * 4 * H + 255) / 256, 256>>>(d_Xhc4_a, 16 * 4 * H, 0.6f, false, 4001);
                CK(cudaMemcpy(d_Xhc4_b, d_Xhc4_a, 16ULL * 4 * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));

                optc_set_moe_t16_v2_mode(0);
                launch_moe_bf16tc_down_combine_hc(banks[0].wd_q4, banks[0].wd_s1, banks[0].wd_s2,
                                                  base_ws, d_Shared, d_hc_inj, d_Xhc4_a, T, K, H, I, nullptr, nullptr);
                optc_set_moe_t16_v2_mode(mode);
                launch_moe_bf16tc_down_combine_hc(banks[0].wd_q4, banks[0].wd_s1, banks[0].wd_s2,
                                                  base_ws, d_Shared, d_hc_inj, d_Xhc4_b, T, K, H, I, nullptr, nullptr);
                CK(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> hc_ref(T * 4 * H), hc_tst(T * 4 * H);
                CK(cudaMemcpy(hc_ref.data(), d_Xhc4_a, T * 4 * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hc_tst.data(), d_Xhc4_b, T * 4 * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                float max_dn = 0.0f;
                const double cos_dn = calc_cos_bf16(hc_ref, hc_tst, &max_dn);
                CHECK(cos_dn >= 0.999999, "Down HC4 parity fail mode=%d T=%d dist=%s cos=%.9f max=%.4e", mode, T, dnames[di], cos_dn, max_dn);

                // Also verify Y_out mode (static MLP path)
                optc_set_moe_t16_v2_mode(0);
                launch_moe_bf16tc_down_combine_hc(banks[0].wd_q4, banks[0].wd_s1, banks[0].wd_s2,
                                                  base_ws, d_Shared, nullptr, nullptr, T, K, H, I, nullptr, d_Y_a);
                optc_set_moe_t16_v2_mode(mode);
                launch_moe_bf16tc_down_combine_hc(banks[0].wd_q4, banks[0].wd_s1, banks[0].wd_s2,
                                                  base_ws, d_Shared, nullptr, nullptr, T, K, H, I, nullptr, d_Y_b);
                CK(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> y_ref(T * H), y_tst(T * H);
                CK(cudaMemcpy(y_ref.data(), d_Y_a, T * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(y_tst.data(), d_Y_b, T * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                const double cos_y = calc_cos_bf16(y_ref, y_tst);
                CHECK(cos_y >= 0.999999, "Down Y_out parity fail mode=%d T=%d dist=%s cos=%.9f", mode, T, dnames[di], cos_y);

                if (di == 0) {
                    std::printf("  Mode %d T=%2d (Zipf U=%2d + Unif/EdgeU1/EdgeU128): GU cos=%.9f | Down HC4 cos=%.9f | Y_out cos=%.9f PASS\n",
                                mode, T, hw.U, cos_gu, cos_dn, cos_y);
                }
            }
        }
    }

    // 2. 10x CUDA Graph Determinism (40L GU + Down)
    cudaStream_t stream; CK(cudaStreamCreate(&stream));
    std::printf("--- Gate 2: 10x 40-Layer CUDA Graph Replay Determinism ---\n");
    for (int mode : {1}) {
        optc_set_moe_t16_v2_mode(mode);
        for (int T : {8, 16}) {
            for (int l = 0; l < N_LAYERS; ++l) {
                upload_worklist(layer_ws[l], build_worklist(T, K, E, RouteDist::Zipf, 0x50000ULL + T * 100 + l * 13));
            }
            cudaGraph_t g; cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int l = 0; l < N_LAYERS; ++l) {
                const ExpertBank& bk = banks[l % N_BANKS];
                launch_moe_bf16tc_gu_swiglu(d_X, bk.wg_q4, bk.wg_s1, bk.wg_s2, bk.wu_q4, bk.wu_s1, bk.wu_s2,
                                            layer_ws[l], T, K, H, I, E, stream);
                launch_moe_bf16tc_down_combine_hc(bk.wd_q4, bk.wd_s1, bk.wd_s2,
                                                  layer_ws[l], d_Shared, d_hc_inj, d_Xhc4_a, T, K, H, I, stream, nullptr);
            }
            CK(cudaStreamEndCapture(stream, &g));
            CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

            std::vector<__nv_bfloat16> ref_out(T * 4 * H), cur_out(T * 4 * H);
            for (int rep = 0; rep < 10; ++rep) {
                v2_init_bf16_kernel<<<(16 * 4 * H + 255) / 256, 256, 0, stream>>>(d_Xhc4_a, 16 * 4 * H, 0.6f, false, 7777);
                CK(cudaGraphLaunch(ge, stream));
                CK(cudaStreamSynchronize(stream));
                CK(cudaMemcpy(cur_out.data(), d_Xhc4_a, T * 4 * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                if (rep == 0) ref_out = cur_out;
                else {
                    const size_t db = count_diff_bits_u16(ref_out, cur_out);
                    CHECK(db == 0, "Graph replay diff_bits=%zu mode=%d T=%d rep=%d", db, mode, T, rep);
                }
            }
            CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
        }
        std::printf("  Mode %d (T=8,16): 10x 40L GU+Down CUDA Graph replay diff_bits == 0 PASS\n", mode);
    }

    // 3. Paired Cold-L2 40-Layer Benchmark (CTL1 -> CAND -> CTL2)
    auto measure_moe_40l = [&](int mode, int T, int which, int n_iters = 11) -> double {
        optc_set_moe_t16_v2_mode(mode);
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < N_LAYERS; ++l) {
            const ExpertBank& bk = banks[l % N_BANKS];
            if (which == 0 || which == 2) {
                launch_moe_bf16tc_gu_swiglu(d_X, bk.wg_q4, bk.wg_s1, bk.wg_s2, bk.wu_q4, bk.wu_s1, bk.wu_s2,
                                            layer_ws[l], T, K, H, I, E, stream);
            }
            if (which == 1 || which == 2) {
                launch_moe_bf16tc_down_combine_hc(bk.wd_q4, bk.wd_s1, bk.wd_s2,
                                                  layer_ws[l], d_Shared, d_hc_inj, d_Xhc4_a, T, K, H, I, stream, nullptr);
            }
        }
        CK(cudaStreamEndCapture(stream, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        for (int i = 0; i < 3; ++i) {
            v2_flush_l2_kernel<<<static_cast<unsigned>((l2_flush_u4 + 255) / 256), 256, 0, stream>>>(d_l2_flush, l2_flush_u4, i + 1u);
            CK(cudaGraphLaunch(ge, stream));
        }
        CK(cudaStreamSynchronize(stream));
        std::vector<double> ts;
        for (int i = 0; i < n_iters; ++i) {
            v2_flush_l2_kernel<<<static_cast<unsigned>((l2_flush_u4 + 255) / 256), 256, 0, stream>>>(d_l2_flush, l2_flush_u4, i + 300u);
            CK(cudaEventRecord(e0, stream));
            CK(cudaGraphLaunch(ge, stream));
            CK(cudaEventRecord(e1, stream));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1));
            ts.push_back(static_cast<double>(ms) * 1000.0);
        }
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };

    std::printf("\n--- Gate 3: Paired Cold-L2 40-Layer MoE GU & Down Benchmark (CTL1 -> CAND -> CTL2, 1.81 GB) ---\n");
    for (int di = 0; di < 2; ++di) {
        const RouteDist dist = (di == 0) ? RouteDist::Zipf : RouteDist::Uniform;
        std::printf("\n[%s Routing]\n", (di == 0) ? "Zipf" : "Uniform");
        std::printf("  T | AvgU | Cand  | Kernel | CTL1(us) | CAND(us) | CTL2(us) | CTLavg | Saved(us) | Speedup |  GB/s | %%Roof1550\n");
        std::printf("----+------+-------+--------+----------+----------+----------+--------+-----------+---------+-------+----------\n");
        for (int T : {8, 16}) {
            int totU = 0;
            for (int l = 0; l < N_LAYERS; ++l) {
                HostWorklist hw = build_worklist(T, K, E, dist, 0x600000ULL + T * 100 + di * 50 + l * 7919ULL);
                upload_worklist(layer_ws[l], hw);
                totU += hw.U;
            }
            v2_init_bf16_kernel<<<(128 * I + 255) / 256, 256>>>(base_ws.mid_bf16, 128 * I, 0.8f, true, 9999);
            CK(cudaDeviceSynchronize());

            const double mb_gu = static_cast<double>(totU) * 1.179648;
            const double mb_dn = static_cast<double>(totU) * 0.589824;
            const double mbs[3] = {mb_gu, mb_dn, mb_gu + mb_dn};
            const char* knames[3] = {"GU    ", "DOWN  ", "TOTAL "};
            for (int mode : {1}) {
                for (int w = 0; w < 3; ++w) {
                    double c1 = measure_moe_40l(0, T, w);
                    double cd = measure_moe_40l(mode, T, w);
                    double c2 = measure_moe_40l(0, T, w);
                    double ctl = 0.5 * (c1 + c2);
                    double gbps = mbs[w] * 1e3 / cd;
                    std::printf(" %2d | %4.1f | V2-M%d | %s | %8.1f | %8.1f | %8.1f | %6.1f | %+9.1f |  %5.2fx | %5.0f | %7.1f%%\n",
                                T, totU / 40.0, mode, knames[w], c1, cd, c2, ctl, ctl - cd, ctl / cd, gbps, 100.0 * gbps / 1550.0);
                }
            }
        }
    }

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_X)); CK(cudaFree(d_Shared)); CK(cudaFree(d_Xhc4_a)); CK(cudaFree(d_Xhc4_b));
    CK(cudaFree(d_Y_a)); CK(cudaFree(d_Y_b)); CK(cudaFree(d_hc_inj));
    CK(cudaFree(d_route_buf)); CK(cudaFree(d_ws_base));
    for (int b = 0; b < N_BANKS; ++b) banks[b].free_all();
}

int main() {
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Wave V2 Test Suite | Device 0: %s | SMs=%d | L2=%.1f MiB | sm_%d%d\n",
                prop.name, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0), prop.major, prop.minor);

    const size_t l2_flush_u4 = (144ULL * 1024 * 1024) / sizeof(uint4);
    uint4* d_l2_flush = nullptr;
    CK(cudaMalloc(&d_l2_flush, l2_flush_u4 * sizeof(uint4)));
    CK(cudaMemset(d_l2_flush, 0, l2_flush_u4 * sizeof(uint4)));

    run_router_bf16tc_suite(d_l2_flush, l2_flush_u4);
    run_router_csr_suite(d_l2_flush, l2_flush_u4);
    run_moe_suite(d_l2_flush, l2_flush_u4);

    CK(cudaFree(d_l2_flush));
    std::printf("\n[ALL WAVE V2 CHECKS PASSED]\n");
    return 0;
}
