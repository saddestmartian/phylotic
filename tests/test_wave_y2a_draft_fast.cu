// Wave Y2a Unit Test & Cold-L2 Microbenchmark (`tests/test_wave_y2a_draft_fast.cu`):
//   1) DMTP HC Readout S1+S2 (`OPTC_DMTP_HC_Y2`): T=16, T=8, T=11, T=5, HAS_INJ=true & false
//   2) DMTP Candidate Selector (`OPTC_DMTP_SELECT_Y2`): slots=14, 6, 1; greedy & sampled (T=1.0, cut=0.95 & 1.0), tree OFF/ON
//   3) DMTP BF16 GEMV (`OPTC_DMTP_GEMV_Y2`): M=14/6/20 256x2048 (FP32) & M=1 256x2048 / 2048x256 (BF16)
//   4) Strict Parity (`cos >= 0.999999`, `0` bit diffs for selector!), 10x CUDA Graph `diff_bits == 0`, Cold-L2 us.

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

#include "optc/drafter_dmtp.hpp"

namespace dmtp = optc::dmtp;

#define CK(call)                                                                 \
    do {                                                                         \
        cudaError_t err_ = (call);                                               \
        if (err_ != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                         cudaGetErrorString(err_));                              \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

struct L2Flusher {
    uint4* buf = nullptr;
    size_t n_u4 = 0;
    void init(size_t bytes = 128ULL * 1024 * 1024) {
        n_u4 = bytes / sizeof(uint4);
        CK(cudaMalloc(&buf, n_u4 * sizeof(uint4)));
        CK(cudaMemset(buf, 0x5A, n_u4 * sizeof(uint4)));
    }
    void flush(cudaStream_t st) const {
        CK(cudaMemsetAsync(buf, 0xA5, n_u4 * sizeof(uint4), st));
    }
    void release() {
        if (buf) { cudaFree(buf); buf = nullptr; }
    }
};

struct ParityStats {
    double cos_sim = 1.0;
    double max_abs = 0.0;
    int    diff_bits = 0;
};

static ParityStats compare_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
    ParityStats s{};
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double fa = static_cast<double>(__bfloat162float(a[i]));
        const double fb = static_cast<double>(__bfloat162float(b[i]));
        dot += fa * fb; na += fa * fa; nb += fb * fb;
        s.max_abs = std::max(s.max_abs, std::fabs(fa - fb));
        uint16_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 2);
        std::memcpy(&ub, &b[i], 2);
        if (ua != ub) ++s.diff_bits;
    }
    s.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return s;
}

static ParityStats compare_f32(const float* a, const float* b, size_t n) {
    ParityStats s{};
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double fa = static_cast<double>(a[i]);
        const double fb = static_cast<double>(b[i]);
        dot += fa * fb; na += fa * fa; nb += fb * fb;
        s.max_abs = std::max(s.max_abs, std::fabs(fa - fb));
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++s.diff_bits;
    }
    s.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return s;
}

static int count_byte_diffs(const void* a, const void* b, size_t bytes) {
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    int diffs = 0;
    for (size_t i = 0; i < bytes; ++i) {
        if (pa[i] != pb[i]) ++diffs;
    }
    return diffs;
}

template <typename LaunchFn>
static double bench_cold_graph_us(cudaStream_t st, const L2Flusher& flusher, LaunchFn&& fn, int warmup = 8, int iters = 31) {
    fn(st);
    CK(cudaStreamSynchronize(st));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    fn(st);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(graph));

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    for (int i = 0; i < warmup; ++i) {
        flusher.flush(st);
        CK(cudaGraphLaunch(exec, st));
    }
    CK(cudaStreamSynchronize(st));

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        flusher.flush(st);
        CK(cudaEventRecord(ev0, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaGraphExecDestroy(exec));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename LaunchFn>
static int check_graph_10x_bytes(cudaStream_t st, void* d_buf, size_t bytes, LaunchFn&& fn) {
    CK(cudaStreamSynchronize(st));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    fn(st);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(graph));

    std::vector<uint8_t> ref(bytes), cur(bytes);
    CK(cudaMemsetAsync(d_buf, 0, bytes, st));
    CK(cudaGraphLaunch(exec, st));
    CK(cudaMemcpyAsync(ref.data(), d_buf, bytes, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));

    int total_diffs = 0;
    for (int r = 0; r < 10; ++r) {
        CK(cudaMemsetAsync(d_buf, 0xCC, bytes, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaMemcpyAsync(cur.data(), d_buf, bytes, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        total_diffs += count_byte_diffs(ref.data(), cur.data(), bytes);
    }
    CK(cudaGraphExecDestroy(exec));
    return total_diffs;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("[Y2a] GPU: %s (sm_%d%d, %d SMs, L2=%.1f MiB, PDL=%d)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                dmtp::dmtp_pdl_supported() ? 1 : 0);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    L2Flusher flusher;
    flusher.init(128ULL * 1024 * 1024);

    std::mt19937 rng(20261218u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    bool all_ok = true;

    // ========================================================================
    // 1) DMTP HC Readout S1+S2 (`OPTC_DMTP_HC_Y2` = 0 vs 1)
    // ========================================================================
    {
        std::printf("\n=== [1] DMTP HC Readout S1+S2 (OPTC_DMTP_HC_Y2) ===\n");
        constexpr int Tmax = 16, H = 2048, H4 = 8192, R = 256;
        std::vector<__nv_bfloat16> h_X(Tmax * H4), h_Winj(4 * H4);
        std::vector<__half>        h_Xh16(Tmax * H4);
        std::vector<float>         h_Xsc(Tmax * 32), h_ir(Tmax * 4), h_gamma(H4), h_wd_sc(R), h_wu_sc(H4);
        std::vector<int8_t>        h_wd_q8(R * H4), h_wu_q8(H4 * R);
        for (auto& v : h_X)     v = __float2bfloat16_rn(dist(rng));
        for (auto& v : h_Winj)  v = __float2bfloat16_rn(dist(rng) * 0.1f);
        for (auto& v : h_Xh16)  v = __float2half_rn(dist(rng));
        for (auto& v : h_Xsc)   v = 0.05f + std::fabs(dist(rng)) * 0.1f;
        for (auto& v : h_ir)    v = 0.8f + std::fabs(dist(rng)) * 0.4f;
        for (auto& v : h_gamma) v = 1.0f + dist(rng) * 0.2f;
        for (auto& v : h_wd_sc) v = 0.004f + std::fabs(dist(rng)) * 0.004f;
        for (auto& v : h_wu_sc) v = 0.004f + std::fabs(dist(rng)) * 0.004f;
        for (auto& v : h_wd_q8) v = static_cast<int8_t>((rng() % 251) - 125);
        for (auto& v : h_wu_q8) v = static_cast<int8_t>((rng() % 251) - 125);

        __nv_bfloat16 *d_X, *d_Winj, *d_Y0, *d_Y1;
        __half *d_Xh16;
        float *d_Xsc, *d_ir, *d_gamma, *d_wd_sc, *d_wu_sc, *d_inj0, *d_inj1;
        int8_t *d_wd_q8, *d_wu_q8;
        void* d_ws;
        uint32_t* d_done;
        CK(cudaMalloc(&d_X, h_X.size() * 2));
        CK(cudaMalloc(&d_Winj, h_Winj.size() * 2));
        CK(cudaMalloc(&d_Y0, Tmax * H * 2));
        CK(cudaMalloc(&d_Y1, Tmax * H * 2));
        CK(cudaMalloc(&d_Xh16, h_Xh16.size() * 2));
        CK(cudaMalloc(&d_Xsc, h_Xsc.size() * 4));
        CK(cudaMalloc(&d_ir, h_ir.size() * 4));
        CK(cudaMalloc(&d_gamma, h_gamma.size() * 4));
        CK(cudaMalloc(&d_wd_sc, h_wd_sc.size() * 4));
        CK(cudaMalloc(&d_wu_sc, h_wu_sc.size() * 4));
        CK(cudaMalloc(&d_inj0, Tmax * 4 * 4));
        CK(cudaMalloc(&d_inj1, Tmax * 4 * 4));
        CK(cudaMalloc(&d_wd_q8, h_wd_q8.size()));
        CK(cudaMalloc(&d_wu_q8, h_wu_q8.size()));
        CK(cudaMalloc(&d_ws, 2 * 1024 * 1024));
        CK(cudaMalloc(&d_done, 64 * sizeof(uint32_t)));
        CK(cudaMemset(d_done, 0, 64 * sizeof(uint32_t)));

        CK(cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Winj, h_Winj.data(), h_Winj.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Xh16, h_Xh16.data(), h_Xh16.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Xsc, h_Xsc.data(), h_Xsc.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ir, h_ir.data(), h_ir.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wd_sc, h_wd_sc.data(), h_wd_sc.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wu_sc, h_wu_sc.data(), h_wu_sc.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wd_q8, h_wd_q8.data(), h_wd_q8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wu_q8, h_wu_q8.data(), h_wu_q8.size(), cudaMemcpyHostToDevice));

        for (int T : {16, 8, 11, 5}) {
            for (int has_inj : {1, 0}) {
                CK(cudaMemsetAsync(d_Y0, 0, T * H * 2, st));
                CK(cudaMemsetAsync(d_Y1, 0, T * H * 2, st));
                CK(cudaMemsetAsync(d_inj0, 0, T * 4 * 4, st));
                CK(cudaMemsetAsync(d_inj1, 0, T * 4 * 4, st));

                dmtp::set_dmtp_hc_y2(false);
                dmtp::launch_dmtp_hc_readout_prenorm_w2(
                    d_X, d_gamma, d_Xh16, d_Xsc, d_ir,
                    d_wd_q8, d_wd_sc, d_wu_q8, d_wu_sc,
                    has_inj ? d_Winj : nullptr, has_inj ? d_inj0 : nullptr, d_Y0,
                    d_ws, d_done, T, H, R, st);

                dmtp::set_dmtp_hc_y2(true);
                dmtp::launch_dmtp_hc_readout_prenorm_w2(
                    d_X, d_gamma, d_Xh16, d_Xsc, d_ir,
                    d_wd_q8, d_wd_sc, d_wu_q8, d_wu_sc,
                    has_inj ? d_Winj : nullptr, has_inj ? d_inj1 : nullptr, d_Y1,
                    d_ws, d_done, T, H, R, st);
                CK(cudaStreamSynchronize(st));

                std::vector<__nv_bfloat16> h_y0(T * H), h_y1(T * H);
                std::vector<float> h_i0(T * 4), h_i1(T * 4);
                CK(cudaMemcpy(h_y0.data(), d_Y0, T * H * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_y1.data(), d_Y1, T * H * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_i0.data(), d_inj0, T * 4 * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_i1.data(), d_inj1, T * 4 * 4, cudaMemcpyDeviceToHost));
                const auto py = compare_bf16(h_y0.data(), h_y1.data(), T * H);
                const auto pi = has_inj ? compare_f32(h_i0.data(), h_i1.data(), T * 4) : ParityStats{};

                dmtp::set_dmtp_hc_y2(true);
                const int gdiff_y = check_graph_10x_bytes(st, d_Y1, T * H * 2, [&](cudaStream_t s) {
                    dmtp::launch_dmtp_hc_readout_prenorm_w2(
                        d_X, d_gamma, d_Xh16, d_Xsc, d_ir,
                        d_wd_q8, d_wd_sc, d_wu_q8, d_wu_sc,
                        has_inj ? d_Winj : nullptr, has_inj ? d_inj1 : nullptr, d_Y1,
                        d_ws, d_done, T, H, R, s);
                });

                double us0 = 0.0, us1 = 0.0;
                if (T == 16 || T == 8) {
                    dmtp::set_dmtp_hc_y2(false);
                    us0 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
                        dmtp::launch_dmtp_hc_readout_prenorm_w2(
                            d_X, d_gamma, d_Xh16, d_Xsc, d_ir,
                            d_wd_q8, d_wd_sc, d_wu_q8, d_wu_sc,
                            has_inj ? d_Winj : nullptr, has_inj ? d_inj0 : nullptr, d_Y0,
                            d_ws, d_done, T, H, R, s);
                    });
                    dmtp::set_dmtp_hc_y2(true);
                    us1 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
                        dmtp::launch_dmtp_hc_readout_prenorm_w2(
                            d_X, d_gamma, d_Xh16, d_Xsc, d_ir,
                            d_wd_q8, d_wd_sc, d_wu_q8, d_wu_sc,
                            has_inj ? d_Winj : nullptr, has_inj ? d_inj1 : nullptr, d_Y1,
                            d_ws, d_done, T, H, R, s);
                    });
                }
                const bool pass = (py.cos_sim >= 0.999999) && (!has_inj || pi.cos_sim >= 0.999999) && (gdiff_y == 0);
                if (!pass) all_ok = false;
                std::printf("  T=%2d inj=%d | Y cos=%.8f max=%.2e | Inj cos=%.8f | g10x=%d | Cold-L2: %6.2f -> %6.2f us (%+.2f us, %.2fx) [%s]\n",
                            T, has_inj, py.cos_sim, py.max_abs, pi.cos_sim, gdiff_y,
                            us0, us1, us1 - us0, (us1 > 0.0 ? us0 / us1 : 0.0), pass ? "PASS" : "FAIL");
            }
        }

        // Isolated S1 / S2 & 10-layer back-to-back Cold-L2 breakdown (eliminates single-launch event overhead!)
        {
            constexpr int T = 16;
            auto align256 = [](uintptr_t p) -> uintptr_t { return (p + 255ULL) & ~255ULL; };
            uintptr_t cur = align256(reinterpret_cast<uintptr_t>(d_ws));
            __half* m_down = reinterpret_cast<__half*>(cur);
            cur = align256(cur + 16ULL * R * sizeof(__half));
            float* partial = reinterpret_cast<float*>(cur);

            double s1_w2 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
                dmtp::dmtp_hc_s1_prenorm_w2_kernel<true, 16><<<dim3(17u, 8u), 256, 0, s>>>(
                    d_Xh16, d_Xsc, d_ir, d_wd_q8, d_wd_sc, d_Winj, partial, m_down, d_inj0, d_done, T);
            });
            double s1_y2 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
                dmtp::dmtp_hc_s1_prenorm_y2_kernel<true, 16><<<dim3(17u, 16u), 256, 0, s>>>(
                    d_Xh16, d_Xsc, d_ir, d_wd_q8, d_wd_sc, d_Winj, partial, m_down, d_inj1, d_done, T);
            });
            double s2_w2 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
                dmtp::dmtp_hc_s2_fast2_kernel<16><<<static_cast<unsigned>(H >> 4), 128, 0, s>>>(
                    d_X, d_ir, d_gamma, m_down, d_wu_q8, d_wu_sc, d_Y0, T);
            });
            double s2_y2 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
                dmtp::dmtp_hc_s2_y2_kernel<16, false><<<static_cast<unsigned>(H >> 2), 128, 0, s>>>(
                    d_X, d_ir, d_gamma, m_down, d_wu_q8, d_wu_sc, d_Y1, T);
            });
            // 10 distinct cold-weight HC layers (40 MB total weights -> zero L2 reuse across layers!)
            int8_t *d_wd10, *d_wu10;
            CK(cudaMalloc(&d_wd10, 10ULL * R * H4));
            CK(cudaMalloc(&d_wu10, 10ULL * H4 * R));
            CK(cudaMemset(d_wd10, 0x11, 10ULL * R * H4));
            CK(cudaMemset(d_wu10, 0x22, 10ULL * H4 * R));
            dmtp::set_dmtp_hc_y2(false);
            double b10_w2 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
                for (int l = 0; l < 10; ++l) {
                    dmtp::launch_dmtp_hc_readout_prenorm_w2(
                        d_X, d_gamma, d_Xh16, d_Xsc, d_ir,
                        d_wd10 + static_cast<size_t>(l) * R * H4, d_wd_sc,
                        d_wu10 + static_cast<size_t>(l) * H4 * R, d_wu_sc,
                        d_Winj, d_inj0, d_Y0, d_ws, d_done, T, H, R, s);
                }
            });
            dmtp::set_dmtp_hc_y2(true);
            double b10_y2 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
                for (int l = 0; l < 10; ++l) {
                    dmtp::launch_dmtp_hc_readout_prenorm_w2(
                        d_X, d_gamma, d_Xh16, d_Xsc, d_ir,
                        d_wd10 + static_cast<size_t>(l) * R * H4, d_wd_sc,
                        d_wu10 + static_cast<size_t>(l) * H4 * R, d_wu_sc,
                        d_Winj, d_inj1, d_Y1, d_ws, d_done, T, H, R, s);
                }
            });
            cudaFree(d_wd10); cudaFree(d_wu10);
            std::printf("  [HC-DIAG T=16] S1 alone: %.2f -> %.2f us | S2 alone: %.2f -> %.2f us | 10-layer Cold-L2: %.2f -> %.2f us (%+.2f us, %.2f -> %.2f us/layer)\n",
                        s1_w2, s1_y2, s2_w2, s2_y2, b10_w2, b10_y2, b10_y2 - b10_w2, b10_w2 * 0.1, b10_y2 * 0.1);
        }

        cudaFree(d_X); cudaFree(d_Winj); cudaFree(d_Y0); cudaFree(d_Y1); cudaFree(d_Xh16);
        cudaFree(d_Xsc); cudaFree(d_ir); cudaFree(d_gamma);
        cudaFree(d_wd_sc); cudaFree(d_wu_sc); cudaFree(d_inj0); cudaFree(d_inj1);
        cudaFree(d_wd_q8); cudaFree(d_wu_q8); cudaFree(d_ws); cudaFree(d_done);
    }

    // ========================================================================
    // 2) Candidate Selector (`OPTC_DMTP_SELECT_Y2` = 0 vs 1) — STRICT 0 BIT DIFFS!
    // ========================================================================
    {
        std::printf("\n=== [2] Candidate Selector (OPTC_DMTP_SELECT_Y2) — 0 Bit Diff Gate ===\n");
        constexpr int V = 248320, Rank = 256, MaxSlots = 14, TopK = 16;
        __nv_bfloat16 *d_pred_cb, *d_succ_cb;
        CK(cudaMalloc(&d_pred_cb, static_cast<size_t>(V) * Rank * 2));
        CK(cudaMalloc(&d_succ_cb, static_cast<size_t>(V) * Rank * 2));
        // Fill deterministic non-trivial bit patterns
        std::vector<__nv_bfloat16> h_cb_tile(4096 * Rank);
        for (auto& v : h_cb_tile) v = __float2bfloat16_rn(dist(rng));
        for (int off = 0; off < V; off += 4096) {
            const int rows = std::min(4096, V - off);
            CK(cudaMemcpy(d_pred_cb + static_cast<size_t>(off) * Rank, h_cb_tile.data(), static_cast<size_t>(rows) * Rank * 2, cudaMemcpyHostToDevice));
        }
        for (auto& v : h_cb_tile) v = __float2bfloat16_rn(dist(rng));
        for (int off = 0; off < V; off += 4096) {
            const int rows = std::min(4096, V - off);
            CK(cudaMemcpy(d_succ_cb + static_cast<size_t>(off) * Rank, h_cb_tile.data(), static_cast<size_t>(rows) * Rank * 2, cudaMemcpyHostToDevice));
        }

        std::vector<float> h_tvals(MaxSlots * TopK), h_t1vals(TopK), h_gproj(MaxSlots * Rank);
        std::vector<int32_t> h_tids(MaxSlots * TopK), h_t1ids(TopK);
        for (int s = 0; s < MaxSlots; ++s) {
            for (int k = 0; k < TopK; ++k) {
                h_tvals[s * TopK + k] = 10.0f - 0.35f * k + dist(rng) * 0.2f;
                h_tids[s * TopK + k]  = static_cast<int32_t>((rng() % (V - 10)) + 1);
            }
            for (int r = 0; r < Rank; ++r) h_gproj[s * Rank + r] = dist(rng);
        }
        for (int k = 0; k < TopK; ++k) {
            h_t1vals[k] = 10.0f - 0.3f * k;
            h_t1ids[k]  = static_cast<int32_t>((rng() % (V - 10)) + 1);
        }

        float *d_tvals, *d_t1vals, *d_gproj, *d_score_ws;
        int32_t *d_tids, *d_t1ids, *d_anchor, *d_frontier, *d_drafts0, *d_drafts1;
        uint32_t *d_seq, *d_done;
        dmtp::DmtpSamplingConfig *d_cfg_greedy, *d_cfg_samp95, *d_cfg_samp100;
        dmtp::DmtpDraftDist *d_dists0, *d_dists1;
        dmtp::DmtpTreeExtras *d_tree0, *d_tree1;
        CK(cudaMalloc(&d_tvals, h_tvals.size() * 4));
        CK(cudaMalloc(&d_t1vals, h_t1vals.size() * 4));
        CK(cudaMalloc(&d_gproj, h_gproj.size() * 4));
        CK(cudaMalloc(&d_tids, h_tids.size() * 4));
        CK(cudaMalloc(&d_t1ids, h_t1ids.size() * 4));
        CK(cudaMalloc(&d_anchor, 4));
        CK(cudaMalloc(&d_frontier, 4));
        CK(cudaMalloc(&d_seq, 4));
        CK(cudaMalloc(&d_drafts0, MaxSlots * 4));
        CK(cudaMalloc(&d_drafts1, MaxSlots * 4));
        CK(cudaMalloc(&d_score_ws, MaxSlots * 16 * 16 * 4));
        CK(cudaMalloc(&d_done, 4));
        CK(cudaMalloc(&d_cfg_greedy, sizeof(dmtp::DmtpSamplingConfig)));
        CK(cudaMalloc(&d_cfg_samp95, sizeof(dmtp::DmtpSamplingConfig)));
        CK(cudaMalloc(&d_cfg_samp100, sizeof(dmtp::DmtpSamplingConfig)));
        CK(cudaMalloc(&d_dists0, MaxSlots * sizeof(dmtp::DmtpDraftDist)));
        CK(cudaMalloc(&d_dists1, MaxSlots * sizeof(dmtp::DmtpDraftDist)));
        CK(cudaMalloc(&d_tree0, sizeof(dmtp::DmtpTreeExtras)));
        CK(cudaMalloc(&d_tree1, sizeof(dmtp::DmtpTreeExtras)));
        CK(cudaMemset(d_done, 0, 4));

        CK(cudaMemcpy(d_tvals, h_tvals.data(), h_tvals.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_t1vals, h_t1vals.data(), h_t1vals.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gproj, h_gproj.data(), h_gproj.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tids, h_tids.data(), h_tids.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_t1ids, h_t1ids.data(), h_t1ids.size() * 4, cudaMemcpyHostToDevice));
        int32_t anchor = h_t1ids[0], frontier = 1024;
        uint32_t seq = 42u;
        CK(cudaMemcpy(d_anchor, &anchor, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_frontier, &frontier, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_seq, &seq, 4, cudaMemcpyHostToDevice));

        dmtp::DmtpSamplingConfig h_cg{}, h_cs95{}, h_cs100{};
        h_cg.temperature = 0.0f;
        h_cs95.temperature = 1.0f; h_cs95.seed = 0x123456789ABCDEF0ULL;
        h_cs100.temperature = 1.0f; h_cs100.seed = 0xFEDCBA9876543210ULL;
        for (int i = 0; i < 16; ++i) {
            h_cs95.draft_temp_scale[i] = (i % 2 == 0) ? 1.0f : 0.85f;
            h_cs95.draft_cut[i] = 0.95f;
            h_cs100.draft_temp_scale[i] = 1.0f;
            h_cs100.draft_cut[i] = 1.0f;
        }
        CK(cudaMemcpy(d_cfg_greedy, &h_cg, sizeof(h_cg), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cfg_samp95, &h_cs95, sizeof(h_cs95), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cfg_samp100, &h_cs100, sizeof(h_cs100), cudaMemcpyHostToDevice));

        struct SelCase { const char* name; int slots; dmtp::DmtpSamplingConfig* cfg; bool tree; };
        std::vector<SelCase> cases = {
            {"s14/greedy/notree",  14, d_cfg_greedy,  false},
            {"s14/greedy/tree",    14, d_cfg_greedy,  true},
            {"s14/samp95/notree",  14, d_cfg_samp95,  false},
            {"s14/samp95/tree",    14, d_cfg_samp95,  true},
            {"s14/samp100/tree",   14, d_cfg_samp100, true},
            {"s06/greedy/notree",   6, d_cfg_greedy,  false},
            {"s06/samp95/notree",   6, d_cfg_samp95,  false},
            {"s06/samp95/tree",     6, d_cfg_samp95,  true},
            {"s01/samp95/tree",     1, d_cfg_samp95,  true},
        };

        for (const auto& c : cases) {
            CK(cudaMemsetAsync(d_drafts0, 0, MaxSlots * 4, st));
            CK(cudaMemsetAsync(d_drafts1, 0, MaxSlots * 4, st));
            CK(cudaMemsetAsync(d_dists0,  0, MaxSlots * sizeof(dmtp::DmtpDraftDist), st));
            CK(cudaMemsetAsync(d_dists1,  0, MaxSlots * sizeof(dmtp::DmtpDraftDist), st));
            CK(cudaMemsetAsync(d_tree0,   0, sizeof(dmtp::DmtpTreeExtras), st));
            CK(cudaMemsetAsync(d_tree1,   0, sizeof(dmtp::DmtpTreeExtras), st));

            dmtp::set_dmtp_select_y2(false);
            dmtp::launch_dflash_select_candidates(
                d_tvals, d_tids, d_gproj, d_pred_cb, d_succ_cb,
                d_anchor, d_frontier, d_seq, c.cfg, c.slots,
                d_drafts0, d_dists0, st, 1,
                c.tree ? d_t1vals : nullptr, c.tree ? d_t1ids : nullptr, c.tree ? d_tree0 : nullptr,
                d_score_ws, d_done);

            dmtp::set_dmtp_select_y2(true);
            dmtp::launch_dflash_select_candidates(
                d_tvals, d_tids, d_gproj, d_pred_cb, d_succ_cb,
                d_anchor, d_frontier, d_seq, c.cfg, c.slots,
                d_drafts1, d_dists1, st, 1,
                c.tree ? d_t1vals : nullptr, c.tree ? d_t1ids : nullptr, c.tree ? d_tree1 : nullptr,
                d_score_ws, d_done);
            CK(cudaStreamSynchronize(st));

            std::vector<int32_t> hd0(c.slots), hd1(c.slots);
            std::vector<dmtp::DmtpDraftDist> hdi0(c.slots), hdi1(c.slots);
            dmtp::DmtpTreeExtras ht0{}, ht1{};
            CK(cudaMemcpy(hd0.data(), d_drafts0, c.slots * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hd1.data(), d_drafts1, c.slots * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hdi0.data(), d_dists0, c.slots * sizeof(dmtp::DmtpDraftDist), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hdi1.data(), d_dists1, c.slots * sizeof(dmtp::DmtpDraftDist), cudaMemcpyDeviceToHost));
            if (c.tree) {
                CK(cudaMemcpy(&ht0, d_tree0, sizeof(ht0), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&ht1, d_tree1, sizeof(ht1), cudaMemcpyDeviceToHost));
            }
            const int diff_d  = count_byte_diffs(hd0.data(), hd1.data(), c.slots * 4);
            const int diff_di = count_byte_diffs(hdi0.data(), hdi1.data(), c.slots * sizeof(dmtp::DmtpDraftDist));
            const int diff_tr = c.tree ? count_byte_diffs(&ht0, &ht1, sizeof(ht0)) : 0;

            dmtp::set_dmtp_select_y2(true);
            const int g10x = check_graph_10x_bytes(st, d_dists1, c.slots * sizeof(dmtp::DmtpDraftDist), [&](cudaStream_t s) {
                dmtp::launch_dflash_select_candidates(
                    d_tvals, d_tids, d_gproj, d_pred_cb, d_succ_cb,
                    d_anchor, d_frontier, d_seq, c.cfg, c.slots,
                    d_drafts1, d_dists1, s, 1,
                    c.tree ? d_t1vals : nullptr, c.tree ? d_t1ids : nullptr, c.tree ? d_tree1 : nullptr,
                    d_score_ws, d_done);
            });

            dmtp::set_dmtp_select_y2(false);
            const double us0 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
                dmtp::launch_dflash_select_candidates(
                    d_tvals, d_tids, d_gproj, d_pred_cb, d_succ_cb,
                    d_anchor, d_frontier, d_seq, c.cfg, c.slots,
                    d_drafts0, d_dists0, s, 1,
                    c.tree ? d_t1vals : nullptr, c.tree ? d_t1ids : nullptr, c.tree ? d_tree0 : nullptr,
                    d_score_ws, d_done);
            });
            dmtp::set_dmtp_select_y2(true);
            const double us1 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
                dmtp::launch_dflash_select_candidates(
                    d_tvals, d_tids, d_gproj, d_pred_cb, d_succ_cb,
                    d_anchor, d_frontier, d_seq, c.cfg, c.slots,
                    d_drafts1, d_dists1, s, 1,
                    c.tree ? d_t1vals : nullptr, c.tree ? d_t1ids : nullptr, c.tree ? d_tree1 : nullptr,
                    d_score_ws, d_done);
            });
            const bool pass = (diff_d == 0) && (diff_di == 0) && (diff_tr == 0) && (g10x == 0);
            if (!pass) all_ok = false;
            std::printf("  %-18s | diffs(tok/dist/tree)=%d/%d/%d | g10x=%d | Cold-L2: %6.2f -> %6.2f us (%+.2f us, %.2fx) [%s]\n",
                        c.name, diff_d, diff_di, diff_tr, g10x, us0, us1, us1 - us0, us0 / us1, pass ? "PASS" : "FAIL");
        }

        cudaFree(d_pred_cb); cudaFree(d_succ_cb); cudaFree(d_tvals); cudaFree(d_t1vals);
        cudaFree(d_gproj); cudaFree(d_tids); cudaFree(d_t1ids); cudaFree(d_anchor);
        cudaFree(d_frontier); cudaFree(d_seq); cudaFree(d_drafts0); cudaFree(d_drafts1);
        cudaFree(d_score_ws); cudaFree(d_done); cudaFree(d_cfg_greedy);
        cudaFree(d_cfg_samp95); cudaFree(d_cfg_samp100);
        cudaFree(d_dists0); cudaFree(d_dists1); cudaFree(d_tree0); cudaFree(d_tree1);
    }

    // ========================================================================
    // 3) BF16 GEMV (`OPTC_DMTP_GEMV_Y2` = 0 vs 1)
    // ========================================================================
    {
        std::printf("\n=== [3] DMTP BF16 GEMV (OPTC_DMTP_GEMV_Y2) ===\n");
        std::vector<__nv_bfloat16> h_X(32 * 2048), h_W(2048 * 2048);
        for (auto& v : h_X) v = __float2bfloat16_rn(dist(rng));
        for (auto& v : h_W) v = __float2bfloat16_rn(dist(rng) * 0.2f);

        __nv_bfloat16 *d_X, *d_W, *d_Y16_0, *d_Y16_1;
        float *d_Y32_0, *d_Y32_1;
        CK(cudaMalloc(&d_X, h_X.size() * 2));
        CK(cudaMalloc(&d_W, h_W.size() * 2));
        CK(cudaMalloc(&d_Y16_0, 32 * 2048 * 2));
        CK(cudaMalloc(&d_Y16_1, 32 * 2048 * 2));
        CK(cudaMalloc(&d_Y32_0, 32 * 2048 * 4));
        CK(cudaMalloc(&d_Y32_1, 32 * 2048 * 4));
        CK(cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_W, h_W.data(), h_W.size() * 2, cudaMemcpyHostToDevice));

        struct GemvCase { const char* name; int M, N, K; bool fp32; };
        std::vector<GemvCase> cases = {
            {"M14 256x2048 fp32", 14,  256, 2048, true},
            {"M06 256x2048 fp32",  6,  256, 2048, true},
            {"M20 256x2048 fp32", 20,  256, 2048, true},
            {"M01 256x2048 bf16",  1,  256, 2048, false},
            {"M01 2048x256 bf16",  1, 2048,  256, false},
        };

        for (const auto& c : cases) {
            ParityStats ps{};
            int g10x = 0;
            double us0 = 0.0, us1 = 0.0;
            if (c.fp32) {
                dmtp::set_dmtp_gemv_y2(false);
                dmtp::launch_dmtp_bf16_gemv<true>(d_X, d_W, d_Y32_0, c.M, c.N, c.K, st);
                dmtp::set_dmtp_gemv_y2(true);
                dmtp::launch_dmtp_bf16_gemv<true>(d_X, d_W, d_Y32_1, c.M, c.N, c.K, st);
                CK(cudaStreamSynchronize(st));
                std::vector<float> y0(c.M * c.N), y1(c.M * c.N);
                CK(cudaMemcpy(y0.data(), d_Y32_0, c.M * c.N * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(y1.data(), d_Y32_1, c.M * c.N * 4, cudaMemcpyDeviceToHost));
                ps = compare_f32(y0.data(), y1.data(), c.M * c.N);
                g10x = check_graph_10x_bytes(st, d_Y32_1, c.M * c.N * 4, [&](cudaStream_t s) {
                    dmtp::launch_dmtp_bf16_gemv<true>(d_X, d_W, d_Y32_1, c.M, c.N, c.K, s);
                });
                dmtp::set_dmtp_gemv_y2(false);
                us0 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
                    dmtp::launch_dmtp_bf16_gemv<true>(d_X, d_W, d_Y32_0, c.M, c.N, c.K, s);
                });
                dmtp::set_dmtp_gemv_y2(true);
                us1 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
                    dmtp::launch_dmtp_bf16_gemv<true>(d_X, d_W, d_Y32_1, c.M, c.N, c.K, s);
                });
            } else {
                dmtp::set_dmtp_gemv_y2(false);
                dmtp::launch_dmtp_bf16_gemv<false>(d_X, d_W, d_Y16_0, c.M, c.N, c.K, st);
                dmtp::set_dmtp_gemv_y2(true);
                dmtp::launch_dmtp_bf16_gemv<false>(d_X, d_W, d_Y16_1, c.M, c.N, c.K, st);
                CK(cudaStreamSynchronize(st));
                std::vector<__nv_bfloat16> y0(c.M * c.N), y1(c.M * c.N);
                CK(cudaMemcpy(y0.data(), d_Y16_0, c.M * c.N * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(y1.data(), d_Y16_1, c.M * c.N * 2, cudaMemcpyDeviceToHost));
                ps = compare_bf16(y0.data(), y1.data(), c.M * c.N);
                g10x = check_graph_10x_bytes(st, d_Y16_1, c.M * c.N * 2, [&](cudaStream_t s) {
                    dmtp::launch_dmtp_bf16_gemv<false>(d_X, d_W, d_Y16_1, c.M, c.N, c.K, s);
                });
                dmtp::set_dmtp_gemv_y2(false);
                us0 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
                    dmtp::launch_dmtp_bf16_gemv<false>(d_X, d_W, d_Y16_0, c.M, c.N, c.K, s);
                });
                dmtp::set_dmtp_gemv_y2(true);
                us1 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
                    dmtp::launch_dmtp_bf16_gemv<false>(d_X, d_W, d_Y16_1, c.M, c.N, c.K, s);
                });
            }
            const bool pass = (ps.cos_sim >= 0.999999) && (g10x == 0);
            if (!pass) all_ok = false;
            std::printf("  %-18s | cos=%.8f max=%.2e | g10x=%d | Cold-L2: %6.2f -> %6.2f us (%+.2f us, %.2fx) [%s]\n",
                        c.name, ps.cos_sim, ps.max_abs, g10x, us0, us1, us1 - us0, us0 / us1, pass ? "PASS" : "FAIL");
        }

        std::printf("  [GEMV-10x Cold-L2 distinct W] ");
        __nv_bfloat16* d_W10;
        CK(cudaMalloc(&d_W10, 10ULL * 256 * 2048 * 2));
        CK(cudaMemset(d_W10, 0x3B, 10ULL * 256 * 2048 * 2));
        dmtp::set_dmtp_gemv_y2(false);
        double g10_0 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
            for (int k = 0; k < 10; ++k) dmtp::launch_dmtp_bf16_gemv<true>(d_X, d_W10 + static_cast<size_t>(k) * 256 * 2048, d_Y32_0, 14, 256, 2048, s);
        });
        dmtp::set_dmtp_gemv_y2(true);
        double g10_1 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
            for (int k = 0; k < 10; ++k) dmtp::launch_dmtp_bf16_gemv<true>(d_X, d_W10 + static_cast<size_t>(k) * 256 * 2048, d_Y32_1, 14, 256, 2048, s);
        });
        dmtp::set_dmtp_gemv_y2(false);
        double g10_c1_0 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
            for (int k = 0; k < 10; ++k) dmtp::launch_dmtp_bf16_gemv<false>(d_X, d_W10 + static_cast<size_t>(k) * 256 * 2048, d_Y16_0, 1, 256, 2048, s);
        });
        dmtp::set_dmtp_gemv_y2(true);
        double g10_c1_1 = bench_cold_graph_us(st, flusher, [&](cudaStream_t s) {
            for (int k = 0; k < 10; ++k) dmtp::launch_dmtp_bf16_gemv<false>(d_X, d_W10 + static_cast<size_t>(k) * 256 * 2048, d_Y16_1, 1, 256, 2048, s);
        });
        cudaFree(d_W10);
        std::printf("M14 256x2048: %.2f -> %.2f us/call (%.2fx) | M1 256x2048: %.2f -> %.2f us/call (%.2fx)\n",
                    g10_0 * 0.1, g10_1 * 0.1, g10_0 / g10_1, g10_c1_0 * 0.1, g10_c1_1 * 0.1, g10_c1_0 / g10_c1_1);

        cudaFree(d_X); cudaFree(d_W); cudaFree(d_Y16_0); cudaFree(d_Y16_1);
        cudaFree(d_Y32_0); cudaFree(d_Y32_1);
    }

    flusher.release();
    CK(cudaStreamDestroy(st));
    std::printf("\n[Y2a] OVERALL: %s\n", all_ok ? "ALL PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
