// Wave Y4b — LM-Head INT6-g32 Tile-Tail Balance, Prefetch & Hardware Ceiling Suite
// (`tests/test_wave_y4_lmhead_tail.cu`)
//
// Verifies:
//   1) `OPTC_LM_HEAD_TAIL_Y4` env toggle & runtime mode setter (default=0)
//   2) Bit-exact parity (0-bit diff, cos=1.0) vs Wave V3 baseline across:
//        - V in {248320, 248077, 151939}, H=2048 & V=248320, H=2560
//        - T in {1, 2, 4, 8, 12, 16}
//        - logits_only, arg_only, log+arg
//        - V4_PREFETCH (mode=2) and V4_WARPBAL (mode=3)
//   3) 10x CUDA Graph determinism (`diff_bits == 0`) for V=248320 and V=248077
//   4) Physical HBM streaming roofline probe (`STREAM_ROOFLINE`) reading exact 3-plane INT6-g32 layout
//   5) Interleaved round-robin Cold-L2 (128 MiB flush) benchmark + grid sweep
//      ({162, 170, 194, 277, 340, 388}) reporting both p50 and min us, GB/s, and % of measured ceiling.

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
#include <string>
#include <vector>

#include "lm_head_int6_g32.cuh"

using namespace optc::kernels;

#define CK(call)                                                                 \
    do {                                                                         \
        cudaError_t err_ = (call);                                               \
        if (err_ != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                         cudaGetErrorString(err_));                              \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

namespace {

__device__ __forceinline__ uint64_t y4_sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void y4_init_bf16_kernel(__nv_bfloat16* dst, size_t n, uint64_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint64_t r = y4_sm64(seed + i);
        float u = (static_cast<float>(r & 0xFFFFu) * (2.0f / 65535.0f)) - 1.0f;
        if ((r & 0x3F0000u) == 0u) u *= 4.0f;
        dst[i] = __float2bfloat16(u);
    }
}

__global__ void y4_init_int6_lmhead_kernel(
    uint32_t* W_qlo, uint16_t* W_qhi, __half* W_sc, size_t n_u32, size_t n_sc, uint64_t seed
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = i; idx < n_u32; idx += stride) {
        const uint64_t r = y4_sm64(seed + idx);
        W_qlo[idx] = static_cast<uint32_t>(r);
        W_qhi[idx] = static_cast<uint16_t>(r >> 32);
    }
    for (size_t idx = i; idx < n_sc; idx += stride) {
        const uint64_t r = y4_sm64(seed + 0x100000000ULL + idx);
        const float sc = 0.005f + 0.04f * (static_cast<float>(r & 0xFFFFu) / 65535.0f);
        W_sc[idx] = __float2half_rn(sc);
    }
}

// Pure streaming-read hardware HBM ceiling probe over the exact 3-plane INT6-g32 layout.
__global__ void __launch_bounds__(256, 2)
lmh_y4_stream_roofline_kernel(
    const uint32_t* __restrict__ W_qlo,
    const uint16_t* __restrict__ W_qhi,
    const __half*   __restrict__ W_sc,
    uint32_t*       __restrict__ sink,
    int V,
    int H
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int p    = lane & 3;
    const int n_k256 = H >> 8;
    const size_t stride_w = static_cast<size_t>(H >> 3);
    const int n_g32 = H >> 5;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    uint32_t acc = 0u;
    const int total_wtiles = (V + 15) >> 4;
    const int w_stride = 8 * static_cast<int>(gridDim.x);
    for (int wt = warp * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
         wt < total_wtiles; wt += w_stride) {
        const int r0 = wt * 16 + g;
        const int r1 = r0 + 8;
        const size_t s0 = static_cast<size_t>((r0 < V) ? r0 : 0);
        const size_t s1 = static_cast<size_t>((r1 < V) ? r1 : 0);
        const uint32_t* wlo0 = W_qlo + s0 * stride_w;
        const uint32_t* wlo1 = W_qlo + s1 * stride_w;
        const uint16_t* whi0 = W_qhi + s0 * stride_w;
        const uint16_t* whi1 = W_qhi + s1 * stride_w;
        const __half*   sc0  = W_sc  + s0 * n_g32;
        const __half*   sc1  = W_sc  + s1 * n_g32;
        for (int k = 0; k < n_k256; ++k) {
            uint4 lo0_a, lo0_b, lo1_a, lo1_b;
            lmh_r2_ldg_stream_256b_nopf(wlo0 + k * 32 + p * 8, l2_pol, lo0_a, lo0_b);
            lmh_r2_ldg_stream_256b_nopf(wlo1 + k * 32 + p * 8, l2_pol, lo1_a, lo1_b);
            uint4 hi0 = lmh_r2_ldg_stream_na_u4(whi0 + k * 32 + p * 8, l2_pol);
            uint4 hi1 = lmh_r2_ldg_stream_na_u4(whi1 + k * 32 + p * 8, l2_pol);
            uint32_t s0u = lmh_r2_ldg_stream_na_u32(sc0 + k * 8 + p * 2, l2_pol);
            uint32_t s1u = lmh_r2_ldg_stream_na_u32(sc1 + k * 8 + p * 2, l2_pol);
            acc ^= lo0_a.x ^ lo0_b.w ^ lo1_a.y ^ lo1_b.z ^ hi0.x ^ hi1.w ^ s0u ^ s1u;
        }
    }
    if (acc == 0xdeadbeefu && tid == 0) sink[blockIdx.x] = acc;
}

struct L2Flusher {
    uint4* buf = nullptr;
    size_t n_u4 = 0;
    void init(size_t bytes = 128ULL * 1024 * 1024) {
        n_u4 = bytes / sizeof(uint4);
        CK(cudaMalloc(&buf, n_u4 * sizeof(uint4)));
        CK(cudaMemset(buf, 0x5A, n_u4 * sizeof(uint4)));
        CK(cudaDeviceSynchronize());
    }
    void flush(cudaStream_t st) const {
        CK(cudaMemsetAsync(buf, 0xA5, n_u4 * sizeof(uint4), st));
    }
    void release() {
        if (buf) { cudaFree(buf); buf = nullptr; }
    }
};

struct CmpResult {
    int    diff_bits = 0;
    double max_abs   = 0.0;
    double cos_sim   = 1.0;
};

static CmpResult compare_fp32(const float* a, const float* b, size_t n) {
    CmpResult r{};
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, a + i, 4);
        std::memcpy(&ub, b + i, 4);
        if (ua != ub) ++r.diff_bits;
        const double fa = static_cast<double>(a[i]);
        const double fb = static_cast<double>(b[i]);
        r.max_abs = std::max(r.max_abs, std::fabs(fa - fb));
        dot += fa * fb;
        na  += fa * fa;
        nb  += fb * fb;
    }
    r.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return r;
}

static bool test_env_toggle() {
    std::printf("[Test 1] OPTC_LM_HEAD_TAIL_Y4 env toggle\n");
    const int orig = optc_lmhead_tail_y4_mode();
    optc_set_lmhead_tail_y4_mode(0);
    if (optc_use_lmhead_tail_y4() || optc_lmhead_tail_y4_mode() != 0) return false;
    optc_set_lmhead_tail_y4_mode(2);
    if (!optc_use_lmhead_tail_y4() || optc_lmhead_tail_y4_mode() != 2) return false;
    optc_set_lmhead_tail_y4_mode(3);
    if (!optc_use_lmhead_tail_y4() || optc_lmhead_tail_y4_mode() != 3) return false;
    optc_set_lmhead_tail_y4(true);
    if (optc_lmhead_tail_y4_mode() != 1) return false;
    optc_set_lmhead_tail_y4(false);
    if (optc_lmhead_tail_y4_mode() != 0) return false;
    optc_set_lmhead_tail_y4_mode(orig);
    std::printf("  PASS (default=%d, runtime modes 0/1/2/3 OK)\n", orig);
    return true;
}

template <typename LaunchFn>
static int check_graph10_bytes(cudaStream_t st, void* d_buf, size_t bytes, LaunchFn&& fn) {
    CK(cudaStreamSynchronize(st));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    fn(st);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(graph));

    std::vector<uint8_t> ref(bytes), cur(bytes);
    CK(cudaMemsetAsync(d_buf, 0x3C, bytes, st));
    CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(ref.data(), d_buf, bytes, cudaMemcpyDeviceToHost));

    int max_diffs = 0;
    for (int r = 0; r < 10; ++r) {
        CK(cudaMemsetAsync(d_buf, 0x3C, bytes, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(cur.data(), d_buf, bytes, cudaMemcpyDeviceToHost));
        int d = 0;
        for (size_t i = 0; i < bytes; ++i) if (ref[i] != cur[i]) ++d;
        max_diffs = std::max(max_diffs, d);
    }
    CK(cudaGraphExecDestroy(exec));
    return max_diffs;
}

struct BenchArm {
    std::string name;
    std::function<void(cudaStream_t)> fn;
    cudaGraphExec_t exec = nullptr;
    std::vector<double> samples_us;
};

struct BenchStat {
    double p50 = 0.0;
    double min_v = 0.0;
};

// Interleaved round-robin Cold-L2 graph benchmark: prevents sequential clock-drift bias!
static std::vector<BenchStat> bench_interleaved_cold_graphs(
    cudaStream_t st, const L2Flusher& flusher, std::vector<BenchArm>& arms,
    int warmup = 6, int iters = 25
) {
    for (auto& a : arms) {
        a.fn(st);
        CK(cudaStreamSynchronize(st));
        cudaGraph_t g = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        a.fn(st);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&a.exec, g, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(g));
        a.samples_us.clear();
        a.samples_us.reserve(static_cast<size_t>(iters));
    }

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    for (int w = 0; w < warmup; ++w) {
        for (auto& a : arms) {
            flusher.flush(st);
            CK(cudaGraphLaunch(a.exec, st));
        }
    }
    CK(cudaStreamSynchronize(st));

    for (int it = 0; it < iters; ++it) {
        for (size_t k = 0; k < arms.size(); ++k) {
            const size_t idx = (it & 1) ? (arms.size() - 1 - k) : k; // ABBA-style per-iter reversal
            auto& a = arms[idx];
            flusher.flush(st);
            CK(cudaEventRecord(ev0, st));
            CK(cudaGraphLaunch(a.exec, st));
            CK(cudaEventRecord(ev1, st));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            a.samples_us.push_back(static_cast<double>(ms) * 1000.0);
        }
    }

    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    std::vector<BenchStat> out(arms.size());
    for (size_t i = 0; i < arms.size(); ++i) {
        CK(cudaGraphExecDestroy(arms[i].exec));
        arms[i].exec = nullptr;
        auto& v = arms[i].samples_us;
        std::sort(v.begin(), v.end());
        out[i].min_v = v.front();
        out[i].p50   = v[v.size() / 2];
    }
    return out;
}

static bool test_parity_and_graph10(cudaStream_t st) {
    std::printf("\n[Test 2] Bit-Exact Parity vs Wave V3 Baseline\n");
    struct Shape { const char* name; int V; int H; };
    const Shape shapes[] = {
        {"Qwen4_pad",  248320, 2048},
        {"Qwen4_tok",  248077, 2048},
        {"Odd_small",  151939, 2048},
        {"H2560_pad",  248320, 2560},
    };
    const int Ts[] = {1, 2, 4, 8, 12, 16};

    bool ok = true;
    for (const auto& sh : shapes) {
        const size_t n_u32 = static_cast<size_t>(sh.V) * (sh.H >> 3);
        const size_t n_sc  = static_cast<size_t>(sh.V) * (sh.H >> 5);
        uint32_t* d_qlo = nullptr;
        uint16_t* d_qhi = nullptr;
        __half*   d_sc  = nullptr;
        __nv_bfloat16* d_h = nullptr;
        float* d_log_ref = nullptr;
        float* d_log_cand = nullptr;
        float* d_bval = nullptr;
        int32_t* d_bidx = nullptr;
        int32_t* d_tok_ref = nullptr;
        int32_t* d_tok_cand = nullptr;

        CK(cudaMalloc(&d_qlo, n_u32 * sizeof(uint32_t)));
        CK(cudaMalloc(&d_qhi, n_u32 * sizeof(uint16_t)));
        CK(cudaMalloc(&d_sc,  n_sc  * sizeof(__half)));
        CK(cudaMalloc(&d_h,   16ULL * sh.H * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_log_ref,  16ULL * sh.V * sizeof(float)));
        CK(cudaMalloc(&d_log_cand, 16ULL * sh.V * sizeof(float)));
        CK(cudaMalloc(&d_bval, 2048ULL * 16ULL * sizeof(float)));
        CK(cudaMalloc(&d_bidx, 2048ULL * 16ULL * sizeof(int32_t)));
        CK(cudaMalloc(&d_tok_ref,  16ULL * sizeof(int32_t)));
        CK(cudaMalloc(&d_tok_cand, 16ULL * sizeof(int32_t)));

        y4_init_int6_lmhead_kernel<<<1024, 256, 0, st>>>(d_qlo, d_qhi, d_sc, n_u32, n_sc, 0xCAFE0000ULL + sh.V + sh.H);
        y4_init_bf16_kernel<<<(16 * sh.H + 255) / 256, 256, 0, st>>>(d_h, 16ULL * sh.H, 0xBEEF0000ULL + sh.V);
        CK(cudaStreamSynchronize(st));

        std::vector<float> h_ref(16ULL * sh.V), h_cand(16ULL * sh.V);
        std::vector<int32_t> t_ref(16), t_cand(16);

        for (int T : Ts) {
            const size_t n_log = static_cast<size_t>(T) * sh.V;
            // Reference: V3 baseline (tail_y4 = 0)
            optc_set_lmhead_t16_v3(true);
            optc_set_lmhead_tail_y4_mode(0);
            launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, d_log_ref, T, sh.V, sh.H, st, d_bval, d_bidx, d_tok_ref);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h_ref.data(), d_log_ref, n_log * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(t_ref.data(), d_tok_ref, T * sizeof(int32_t), cudaMemcpyDeviceToHost));

            for (int mode : {1, 2, 3}) {
                if (mode == 3 && sh.H != 2048) continue;
                optc_set_lmhead_tail_y4_mode(mode);

                // (a) log+arg via tc_batch
                CK(cudaMemsetAsync(d_log_cand, 0x3C, n_log * sizeof(float), st));
                CK(cudaMemsetAsync(d_tok_cand, 0xFF, T * sizeof(int32_t), st));
                launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, d_log_cand, T, sh.V, sh.H, st, d_bval, d_bidx, d_tok_cand);
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(h_cand.data(), d_log_cand, n_log * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(t_cand.data(), d_tok_cand, T * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CmpResult c1 = compare_fp32(h_ref.data(), h_cand.data(), n_log);
                int td1 = 0;
                for (int i = 0; i < T; ++i) if (t_ref[i] != t_cand[i]) ++td1;

                // (b) logits_only via tc_batch
                CK(cudaMemsetAsync(d_log_cand, 0x3C, n_log * sizeof(float), st));
                launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, d_log_cand, T, sh.V, sh.H, st);
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(h_cand.data(), d_log_cand, n_log * sizeof(float), cudaMemcpyDeviceToHost));
                CmpResult c2 = compare_fp32(h_ref.data(), h_cand.data(), n_log);

                // (c) arg_only via tc_batch
                CK(cudaMemsetAsync(d_tok_cand, 0xFF, T * sizeof(int32_t), st));
                launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, nullptr, T, sh.V, sh.H, st, d_bval, d_bidx, d_tok_cand);
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(t_cand.data(), d_tok_cand, T * sizeof(int32_t), cudaMemcpyDeviceToHost));
                int td3 = 0;
                for (int i = 0; i < T; ++i) if (t_ref[i] != t_cand[i]) ++td3;

                // (d) launch_lm_head_int6_g32 for T >= 6
                int d4 = 0;
                if (T >= 6) {
                    CK(cudaMemsetAsync(d_log_cand, 0x3C, n_log * sizeof(float), st));
                    launch_lm_head_int6_g32(d_h, d_qlo, d_qhi, d_sc, d_log_cand, T, sh.V, sh.H, st);
                    CK(cudaStreamSynchronize(st));
                    CK(cudaMemcpy(h_cand.data(), d_log_cand, n_log * sizeof(float), cudaMemcpyDeviceToHost));
                    d4 = compare_fp32(h_ref.data(), h_cand.data(), n_log).diff_bits;
                }

                const bool pass = (c1.diff_bits == 0 && c2.diff_bits == 0 && d4 == 0 && td1 == 0 && td3 == 0);
                if (!pass) ok = false;
                if (!pass || T == 1 || T == 8 || T == 16) {
                    std::printf("  [%s V=%d H=%d T=%2d mode=%d] log+arg=%dbit(cos=%.8f) log=%dbit r2=%dbit tok=%d/%d -> %s\n",
                                sh.name, sh.V, sh.H, T, mode, c1.diff_bits, c1.cos_sim, c2.diff_bits, d4, td1, td3,
                                pass ? "PASS" : "FAIL");
                }
            }
        }

        // Graph-10 determinism on production shapes
        if (sh.H == 2048 && (sh.V == 248320 || sh.V == 248077)) {
            std::printf("[Test 3] 10x CUDA Graph Determinism (%s V=%d H=%d)\n", sh.name, sh.V, sh.H);
            for (int mode : {2, 3}) {
                optc_set_lmhead_tail_y4_mode(mode);
                for (int T : {8, 16}) {
                    int gd_log = check_graph10_bytes(st, d_log_cand, static_cast<size_t>(T) * sh.V * sizeof(float), [&](cudaStream_t s) {
                        launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, d_log_cand, T, sh.V, sh.H, s);
                    });
                    int gd_arg = check_graph10_bytes(st, d_tok_cand, static_cast<size_t>(T) * sizeof(int32_t), [&](cudaStream_t s) {
                        launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, nullptr, T, sh.V, sh.H, s, d_bval, d_bidx, d_tok_cand);
                    });
                    if (gd_log != 0 || gd_arg != 0) ok = false;
                    std::printf("  mode=%d T=%2d: logits_diff=%dB argmax_diff=%dB -> %s\n",
                                mode, T, gd_log, gd_arg, (gd_log == 0 && gd_arg == 0) ? "PASS" : "FAIL");
                }
            }
        }

        CK(cudaFree(d_qlo)); CK(cudaFree(d_qhi)); CK(cudaFree(d_sc));
        CK(cudaFree(d_h)); CK(cudaFree(d_log_ref)); CK(cudaFree(d_log_cand));
        CK(cudaFree(d_bval)); CK(cudaFree(d_bidx)); CK(cudaFree(d_tok_ref)); CK(cudaFree(d_tok_cand));
    }
    optc_set_lmhead_tail_y4_mode(0);
    return ok;
}

static void run_roofline_and_cold_l2_bench(cudaStream_t st, const L2Flusher& flusher) {
    struct Shape { const char* name; int V; int H; };
    const Shape shapes[] = {
        {"Qwen4_pad", 248320, 2048},
        {"Qwen4_tok", 248077, 2048},
    };

    for (const auto& sh : shapes) {
        const size_t n_u32 = static_cast<size_t>(sh.V) * (sh.H >> 3);
        const size_t n_sc  = static_cast<size_t>(sh.V) * (sh.H >> 5);
        const double w_bytes = static_cast<double>(n_u32) * 6.0 + static_cast<double>(n_sc) * 2.0;

        uint32_t* d_qlo = nullptr;
        uint16_t* d_qhi = nullptr;
        __half*   d_sc  = nullptr;
        __nv_bfloat16* d_h = nullptr;
        float* d_logits = nullptr;
        float* d_bval = nullptr;
        int32_t* d_bidx = nullptr;
        int32_t* d_tok = nullptr;
        uint32_t* d_sink = nullptr;

        CK(cudaMalloc(&d_qlo, n_u32 * sizeof(uint32_t)));
        CK(cudaMalloc(&d_qhi, n_u32 * sizeof(uint16_t)));
        CK(cudaMalloc(&d_sc,  n_sc  * sizeof(__half)));
        CK(cudaMalloc(&d_h,   16ULL * sh.H * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_logits, 16ULL * sh.V * sizeof(float)));
        CK(cudaMalloc(&d_bval, 2048ULL * 16ULL * sizeof(float)));
        CK(cudaMalloc(&d_bidx, 2048ULL * 16ULL * sizeof(int32_t)));
        CK(cudaMalloc(&d_tok,  16ULL * sizeof(int32_t)));
        CK(cudaMalloc(&d_sink, 1024ULL * sizeof(uint32_t)));

        y4_init_int6_lmhead_kernel<<<1024, 256, 0, st>>>(d_qlo, d_qhi, d_sc, n_u32, n_sc, 0x12345678ULL + sh.V);
        y4_init_bf16_kernel<<<(16 * sh.H + 255) / 256, 256, 0, st>>>(d_h, 16ULL * sh.H, 0x87654321ULL);
        CK(cudaStreamSynchronize(st));

        // 4) Hardware HBM Streaming Roofline Probe
        std::printf("\n[Test 4] Hardware Streaming Roofline (%s V=%d H=%d, weights=%.2f MB)\n",
                    sh.name, sh.V, sh.H, w_bytes / 1e6);
        double best_roof_us = 1e9;
        {
            std::vector<BenchArm> arms;
            for (int g : {170, 340, 510, 680}) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "STREAM_g%d", g);
                arms.push_back({buf, [&, g](cudaStream_t s) {
                    lmh_y4_stream_roofline_kernel<<<g, 256, 0, s>>>(d_qlo, d_qhi, d_sc, d_sink, sh.V, sh.H);
                }});
            }
            auto stats = bench_interleaved_cold_graphs(st, flusher, arms, 6, 25);
            for (size_t i = 0; i < arms.size(); ++i) {
                const double gbs = (w_bytes / (stats[i].p50 * 1e-6)) / 1e9;
                best_roof_us = std::min(best_roof_us, stats[i].p50);
                std::printf("  %-14s | p50=%6.2f us  min=%6.2f us | %7.1f GB/s\n",
                            arms[i].name.c_str(), stats[i].p50, stats[i].min_v, gbs);
            }
        }
        const double roof_gbs = (w_bytes / (best_roof_us * 1e-6)) / 1e9;
        std::printf("  => Measured 3-plane INT6-g32 HBM ceiling: %.2f us (%.1f GB/s)\n", best_roof_us, roof_gbs);

        // 5A) Interleaved Grid Sweep + Variant Comparison (logits_only, T=8 & T=16)
        std::printf("\n[Test 5] Interleaved Cold-L2 Sweep (%s V=%d H=%d)\n", sh.name, sh.V, sh.H);
        const int grids_all[] = {162, 170, 194, 277, 340, 388};
        for (int T : {8, 16}) {
            const double tot_bytes = w_bytes + static_cast<double>(T) * sh.V * 4.0;
            const double floor_us  = tot_bytes / (roof_gbs * 1e3);
            std::vector<BenchArm> arms;

            // Baseline V3 at default + swept grids
            for (int g : grids_all) {
                char buf[48];
                std::snprintf(buf, sizeof(buf), "V3_base_g%d", g);
                arms.push_back({buf, [&, T, g](cudaStream_t s) {
                    if (T <= 8) {
                        lm_head_int6_g32_v3_tc_bk256_kernel<8, false, true><<<g, 256, 0, s>>>(
                            d_h, d_qlo, d_qhi, d_sc, d_logits, nullptr, nullptr, sh.V, sh.H, T);
                    } else {
                        lm_head_int6_g32_v3_tc_bk256_kernel<16, false, true><<<g, 256, 0, s>>>(
                            d_h, d_qlo, d_qhi, d_sc, d_logits, nullptr, nullptr, sh.V, sh.H, T);
                    }
                }});
            }
            // V4_PREFETCH at swept grids
            for (int g : grids_all) {
                char buf[48];
                std::snprintf(buf, sizeof(buf), "V4_pref_g%d", g);
                arms.push_back({buf, [&, T, g](cudaStream_t s) {
                    if (T <= 8) {
                        launch_lm_head_y4_bk256_dispatch<8, false, true>(
                            d_h, d_qlo, d_qhi, d_sc, d_logits, nullptr, nullptr, sh.V, sh.H, T, 2, 0, g, s);
                    } else {
                        launch_lm_head_y4_bk256_dispatch<16, false, true>(
                            d_h, d_qlo, d_qhi, d_sc, d_logits, nullptr, nullptr, sh.V, sh.H, T, 2, 0, g, s);
                    }
                }});
            }
            // V4_WARPBAL at swept grids (170, 340, 162, 194; plus 277/388 for T<=8)
            for (int g : grids_all) {
                if (T > 8 && (g == 277 || g == 388)) continue;
                char buf[48];
                std::snprintf(buf, sizeof(buf), "V4_wbal_g%d", g);
                arms.push_back({buf, [&, T, g](cudaStream_t s) {
                    if (T <= 8) {
                        launch_lm_head_y4_bk256_dispatch<8, false, true>(
                            d_h, d_qlo, d_qhi, d_sc, d_logits, nullptr, nullptr, sh.V, sh.H, T, 3, 0, g, s);
                    } else {
                        launch_lm_head_y4_bk256_dispatch<16, false, true>(
                            d_h, d_qlo, d_qhi, d_sc, d_logits, nullptr, nullptr, sh.V, sh.H, T, 3, 0, g, s);
                    }
                }});
            }

            auto stats = bench_interleaved_cold_graphs(st, flusher, arms, 6, 21);
            const int def_idx = (T <= 8) ? 1 : 4; // V3_base_g170 (T=8) or V3_base_g340 (T=16)
            const double base_p50 = stats[def_idx].p50;
            std::printf("  --- %s logits_only T=%2d (bytes=%.2f MB | floor@roof=%.2f us | V3_def=%.2f us) ---\n",
                        sh.name, T, tot_bytes / 1e6, floor_us, base_p50);
            for (size_t i = 0; i < arms.size(); ++i) {
                const double gbs = (tot_bytes / (stats[i].p50 * 1e-6)) / 1e9;
                const double pct_roof = 100.0 * (floor_us / stats[i].p50);
                std::printf("    %-14s | p50=%6.2f us  min=%6.2f us | d=%+6.2f us | %7.1f GB/s (%5.1f%% roof)\n",
                            arms[i].name.c_str(), stats[i].p50, stats[i].min_v,
                            stats[i].p50 - base_p50, gbs, pct_roof);
            }
        }

        // 5B) Default mode=1 A/B (logits_only, log+arg, arg_only) + V4_pref_g162 vs V4_wbal_g170 on arg_only
        if (sh.V == 248320) {
            for (int T : {8, 16}) {
                std::vector<BenchArm> arms;
                arms.push_back({"V3_arg_g340", [&, T](cudaStream_t s) {
                    optc_set_lmhead_tail_y4_mode(0);
                    launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, nullptr, T, sh.V, sh.H, s, d_bval, d_bidx, d_tok);
                }});
                arms.push_back({"V4_pref_g162", [&, T](cudaStream_t s) {
                    optc_set_lmhead_tail_y4_mode(2);
                    launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, nullptr, T, sh.V, sh.H, s, d_bval, d_bidx, d_tok);
                }});
                arms.push_back({"V4_auto_m1", [&, T](cudaStream_t s) {
                    optc_set_lmhead_tail_y4_mode(1);
                    launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, nullptr, T, sh.V, sh.H, s, d_bval, d_bidx, d_tok);
                }});
                auto stats = bench_interleaved_cold_graphs(st, flusher, arms, 6, 25);
                const double base_p50 = stats[0].p50;
                std::printf("  --- %s arg_only T=%2d (bytes=%.2f MB | floor@roof=%.2f us) ---\n",
                            sh.name, T, w_bytes / 1e6, best_roof_us);
                for (size_t i = 0; i < arms.size(); ++i) {
                    const double gbs = (w_bytes / (stats[i].p50 * 1e-6)) / 1e9;
                    const double pct_roof = 100.0 * (best_roof_us / stats[i].p50);
                    std::printf("    %-14s | p50=%6.2f us  min=%6.2f us | d=%+6.2f us | %7.1f GB/s (%5.1f%% roof)\n",
                                arms[i].name.c_str(), stats[i].p50, stats[i].min_v,
                                stats[i].p50 - base_p50, gbs, pct_roof);
                }
            }
            for (int T : {8, 16}) {
                const double tot_bytes = w_bytes + static_cast<double>(T) * sh.V * 4.0;
                const double floor_us  = tot_bytes / (roof_gbs * 1e3);
                std::vector<BenchArm> arms;
                arms.push_back({"V3_log_def", [&, T](cudaStream_t s) {
                    optc_set_lmhead_tail_y4_mode(0);
                    launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, d_logits, T, sh.V, sh.H, s);
                }});
                arms.push_back({"V4_auto_m1", [&, T](cudaStream_t s) {
                    optc_set_lmhead_tail_y4_mode(1);
                    launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, d_logits, T, sh.V, sh.H, s);
                }});
                arms.push_back({"V3_logarg_def", [&, T](cudaStream_t s) {
                    optc_set_lmhead_tail_y4_mode(0);
                    launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, d_logits, T, sh.V, sh.H, s, d_bval, d_bidx, d_tok);
                }});
                arms.push_back({"V4_logarg_m1", [&, T](cudaStream_t s) {
                    optc_set_lmhead_tail_y4_mode(1);
                    launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, d_logits, T, sh.V, sh.H, s, d_bval, d_bidx, d_tok);
                }});
                auto stats = bench_interleaved_cold_graphs(st, flusher, arms, 6, 25);
                std::printf("  --- %s default mode=1 A/B T=%2d (bytes=%.2f MB | floor@roof=%.2f us) ---\n",
                            sh.name, T, tot_bytes / 1e6, floor_us);
                for (size_t i = 0; i < arms.size(); ++i) {
                    const double ref = stats[(i < 2) ? 0 : 2].p50;
                    const double gbs = (tot_bytes / (stats[i].p50 * 1e-6)) / 1e9;
                    const double pct_roof = 100.0 * (floor_us / stats[i].p50);
                    std::printf("    %-14s | p50=%6.2f us  min=%6.2f us | d=%+6.2f us | %7.1f GB/s (%5.1f%% roof)\n",
                                arms[i].name.c_str(), stats[i].p50, stats[i].min_v,
                                stats[i].p50 - ref, gbs, pct_roof);
                }
            }
            optc_set_lmhead_tail_y4_mode(1);
        }

        CK(cudaFree(d_qlo)); CK(cudaFree(d_qhi)); CK(cudaFree(d_sc));
        CK(cudaFree(d_h)); CK(cudaFree(d_logits));
        CK(cudaFree(d_bval)); CK(cudaFree(d_bidx)); CK(cudaFree(d_tok));
        CK(cudaFree(d_sink));
    }
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Wave Y4b LM-Head Tail-Balance & Prefetch Suite on GPU 0: %s (sm_%d%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));

    if (!test_env_toggle()) {
        std::fprintf(stderr, "FAIL: env toggle test\n");
        return 1;
    }

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    const bool ok_par = test_parity_and_graph10(st);
    if (!ok_par) {
        std::fprintf(stderr, "FAIL: parity or 10x CUDA Graph determinism failed!\n");
        CK(cudaStreamDestroy(st));
        return 1;
    }

    L2Flusher flusher;
    flusher.init(128ULL * 1024ULL * 1024ULL);
    run_roofline_and_cold_l2_bench(st, flusher);
    flusher.release();

    CK(cudaStreamDestroy(st));
    std::printf("\n[PASS] test_wave_y4_lmhead_tail: ALL parity & 10x Graph checks passed!\n");
    return 0;
}
