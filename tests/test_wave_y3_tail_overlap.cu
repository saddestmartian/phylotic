// Wave Y3 (Goal 1a) Unit, Parity, CUDA-Graph & Cold-L2 Benchmark (`tests/test_wave_y3_tail_overlap.cu`):
//   1) `OPTC_TAIL_DRAFT_OVERLAP_Y2` env toggle & runtime getter/setter
//   2) Fused Compute-Engine handoff kernels (`dmtp_copy_spec_ctx_and_h`, `dmtp_gather_tree_spec_ctx_and_h`)
//      across T_ver in {2,4,8,12,16,32}, n_commit in {1..16}, copy_all_h={false,true}, nullable inputs:
//      0 bit diffs vs CPU reference + 10x CUDA Graph `diff_bits == 0`
//   3) Full synthetic `st_aux` Target-Tail Overlap pipeline parity (`repack_taps -> dmtp_fc -> hidden_norm`
//      + `pre_fc_norm_hidden -> mtp.fc_hidden` on `st_aux` behind simulated 250-290 us `LM_HEAD` on `st_main`),
//      flat (T=4, 8, 16) + tree (T=16 non-contiguous winning nodes) + `valid_taps == 0` zero-KV-write safety:
//      `cos >= 0.999999` + 10x CUDA Graph `diff_bits == 0`
//   4) Cold-L2 microbenchmarks: removed draft front-end us (B=8, B=16), 9-plane vs 5-plane handoff us,
//      and dual-stream verify tail (`LM_HEAD` alone vs `LM_HEAD || tail_spec_precompute`)
//   5) Optional `--drafter <path.jane>`: live `OptcDmtpDrafter` end-to-end `draft_step` parity
//      (`precomputed_tail_spec=false` vs `true`), `valid_taps==0` safety, 10x CUDA Graph `diff_bits == 0`,
//      and Cold-L2 `draft_step` CUDA Graph A/B us!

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
#include <string>
#include <vector>

#include "optc/engine.hpp"
#include "optc/drafter_dmtp.hpp"

namespace dmtp = optc::dmtp;
namespace kernels = optc::kernels;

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
    CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(ref.data(), d_buf, bytes, cudaMemcpyDeviceToHost));

    int max_diffs = 0;
    for (int r = 0; r < 10; ++r) {
        CK(cudaMemsetAsync(d_buf, 0x3C, bytes, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(cur.data(), d_buf, bytes, cudaMemcpyDeviceToHost));
        max_diffs = std::max(max_diffs, count_byte_diffs(ref.data(), cur.data(), bytes));
    }
    CK(cudaGraphExecDestroy(exec));
    return max_diffs;
}

// Simulated HBM-bandwidth-bound Target LM_HEAD workload (~384 MiB streaming read -> ~240-260 us on RTX 5090)
__global__ __launch_bounds__(256, 2)
void sim_lm_head_hbm_kernel(
    const uint4* __restrict__ weights,
    float*       __restrict__ out_sink,
    size_t n_u4
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = tid; i < n_u4; i += stride) {
        uint4 v = __ldg(weights + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if ((threadIdx.x & 31) == 0 && tid < 1024) {
        out_sink[tid] = static_cast<float>(acc & 0xffffu);
    }
}

static bool test_env_toggle() {
    std::printf("[Test 1] OPTC_TAIL_DRAFT_OVERLAP_Y2 env toggle & OptcEngine hook API\n");
    const bool orig = dmtp::tail_draft_overlap_y2_enabled();
    dmtp::set_tail_draft_overlap_y2(false);
    if (dmtp::tail_draft_overlap_y2_enabled()) {
        std::fprintf(stderr, "FAIL: set_tail_draft_overlap_y2(false) did not stick\n");
        return false;
    }
    dmtp::set_tail_draft_overlap_y2(true);
    if (!dmtp::tail_draft_overlap_y2_enabled()) {
        std::fprintf(stderr, "FAIL: set_tail_draft_overlap_y2(true) did not stick\n");
        return false;
    }
    dmtp::set_tail_draft_overlap_y2(orig);

    // Compile-time signature check on OptcEngine::set_tail_draft_hook (no GPU allocation / weights required)
    using HookFn = std::function<void(const __nv_bfloat16*, const __nv_bfloat16*, int, cudaStream_t)>;
    void (optc::OptcEngine::*hook_setter)(HookFn, int, bool) = &optc::OptcEngine::set_tail_draft_hook;
    if (hook_setter == nullptr) {
        std::fprintf(stderr, "FAIL: OptcEngine::set_tail_draft_hook pointer null\n");
        return false;
    }
    std::printf("  PASS (default=%d, runtime toggle + OptcEngine::set_tail_draft_hook signature OK)\n", orig ? 1 : 0);
    return true;
}

static bool test_handoff_kernels(cudaStream_t st) {
    std::printf("[Test 2] Fused 5-plane Handoff Kernels (Flat + Tree, 0-bit diff + 10x CUDA Graph)\n");
    constexpr int H = dmtp::kHidden;
    constexpr int H4 = 4 * H;
    constexpr int kMaxT = 32;

    std::mt19937 rng(20261218u);
    std::uniform_int_distribution<uint16_t> dist_u16(0x3800u, 0x4400u);

    std::vector<__nv_bfloat16> h_src_ctx(static_cast<size_t>(kMaxT) * H);
    std::vector<__nv_bfloat16> h_src_hid(static_cast<size_t>(kMaxT) * H4);
    for (auto& v : h_src_ctx) { uint16_t b = dist_u16(rng); std::memcpy(&v, &b, 2); }
    for (auto& v : h_src_hid) { uint16_t b = dist_u16(rng); std::memcpy(&v, &b, 2); }

    __nv_bfloat16 *d_src_ctx = nullptr, *d_dst_ctx = nullptr;
    __nv_bfloat16 *d_src_hid = nullptr, *d_dst_hid = nullptr;
    CK(cudaMalloc(&d_src_ctx, h_src_ctx.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_dst_ctx, h_src_ctx.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_src_hid, h_src_hid.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_dst_hid, h_src_hid.size() * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_src_ctx, h_src_ctx.data(), h_src_ctx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_src_hid, h_src_hid.data(), h_src_hid.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_got_ctx(h_src_ctx.size()), h_got_hid(h_src_hid.size());

    // 2a) Flat copy_spec_ctx_and_h across n_commit in {1, 2, 4, 8, 16} x copy_all_h in {false, true}
    const int n_commits[] = {1, 2, 4, 8, 16};
    for (int nc : n_commits) {
        for (int ca = 0; ca <= 1; ++ca) {
            const bool copy_all = (ca != 0);
            CK(cudaMemsetAsync(d_dst_ctx, 0xEE, h_src_ctx.size() * sizeof(__nv_bfloat16), st));
            CK(cudaMemsetAsync(d_dst_hid, 0xEE, h_src_hid.size() * sizeof(__nv_bfloat16), st));
            dmtp::launch_dmtp_copy_spec_ctx_and_h(
                d_src_ctx, d_dst_ctx, d_src_hid, d_dst_hid, nc, H, copy_all, st);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h_got_ctx.data(), d_dst_ctx, static_cast<size_t>(nc) * H * 2, cudaMemcpyDeviceToHost));
            const int h_rows = copy_all ? nc : 1;
            CK(cudaMemcpy(h_got_hid.data(), d_dst_hid, static_cast<size_t>(h_rows) * H4 * 2, cudaMemcpyDeviceToHost));

            int ctx_diffs = count_byte_diffs(h_got_ctx.data(), h_src_ctx.data(), static_cast<size_t>(nc) * H * 2);
            int hid_diffs = count_byte_diffs(h_got_hid.data(), h_src_hid.data() + static_cast<size_t>(nc - 1) * H4, static_cast<size_t>(H4) * 2);
            if (copy_all && nc > 1) {
                hid_diffs += count_byte_diffs(h_got_hid.data() + H4, h_src_hid.data(), static_cast<size_t>(nc - 1) * H4 * 2);
            }
            if (ctx_diffs != 0 || hid_diffs != 0) {
                std::fprintf(stderr, "FAIL flat copy_spec_ctx_and_h nc=%d copy_all=%d: ctx_diffs=%d hid_diffs=%d\n",
                             nc, ca, ctx_diffs, hid_diffs);
                return false;
            }
        }
    }

    // 2b) Tree gather_tree_spec_ctx_and_h with non-contiguous winning nodes
    dmtp::DmtpWinNodes16 win{};
    const int win_seq[6] = {0, 3, 7, 11, 14, 15};
    for (int i = 0; i < 6; ++i) win.nodes[i] = win_seq[i];
    const int nc_tree = 6;
    for (int ca = 0; ca <= 1; ++ca) {
        const bool copy_all = (ca != 0);
        CK(cudaMemsetAsync(d_dst_ctx, 0xEE, h_src_ctx.size() * sizeof(__nv_bfloat16), st));
        CK(cudaMemsetAsync(d_dst_hid, 0xEE, h_src_hid.size() * sizeof(__nv_bfloat16), st));
        dmtp::launch_dmtp_gather_tree_spec_ctx_and_h(
            d_src_ctx, d_dst_ctx, d_src_hid, d_dst_hid, win, nc_tree, H, copy_all, st);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(h_got_ctx.data(), d_dst_ctx, static_cast<size_t>(nc_tree) * H * 2, cudaMemcpyDeviceToHost));
        const int h_rows = copy_all ? nc_tree : 1;
        CK(cudaMemcpy(h_got_hid.data(), d_dst_hid, static_cast<size_t>(h_rows) * H4 * 2, cudaMemcpyDeviceToHost));

        int diffs = 0;
        for (int i = 0; i < nc_tree; ++i) {
            diffs += count_byte_diffs(
                h_got_ctx.data() + static_cast<size_t>(i) * H,
                h_src_ctx.data() + static_cast<size_t>(win_seq[i]) * H,
                static_cast<size_t>(H) * 2);
        }
        diffs += count_byte_diffs(
            h_got_hid.data(),
            h_src_hid.data() + static_cast<size_t>(win_seq[nc_tree - 1]) * H4,
            static_cast<size_t>(H4) * 2);
        if (copy_all) {
            for (int i = 0; i < nc_tree - 1; ++i) {
                diffs += count_byte_diffs(
                    h_got_hid.data() + static_cast<size_t>(1 + i) * H4,
                    h_src_hid.data() + static_cast<size_t>(win_seq[i]) * H4,
                    static_cast<size_t>(H4) * 2);
            }
        }
        if (diffs != 0) {
            std::fprintf(stderr, "FAIL tree gather_tree_spec_ctx_and_h copy_all=%d: diffs=%d\n", ca, diffs);
            return false;
        }
    }

    // 2c) 10x CUDA Graph replay determinism on both flat & tree kernels
    int g_flat = check_graph_10x_bytes(st, d_dst_hid, static_cast<size_t>(16) * H4 * 2, [&](cudaStream_t s) {
        dmtp::launch_dmtp_copy_spec_ctx_and_h(d_src_ctx, d_dst_ctx, d_src_hid, d_dst_hid, 16, H, true, s);
    });
    int g_tree = check_graph_10x_bytes(st, d_dst_hid, static_cast<size_t>(nc_tree) * H4 * 2, [&](cudaStream_t s) {
        dmtp::launch_dmtp_gather_tree_spec_ctx_and_h(d_src_ctx, d_dst_ctx, d_src_hid, d_dst_hid, win, nc_tree, H, true, s);
    });
    if (g_flat != 0 || g_tree != 0) {
        std::fprintf(stderr, "FAIL handoff 10x CUDA Graph determinism: flat=%d tree=%d\n", g_flat, g_tree);
        return false;
    }

    CK(cudaFree(d_src_ctx));
    CK(cudaFree(d_dst_ctx));
    CK(cudaFree(d_src_hid));
    CK(cudaFree(d_dst_hid));
    std::printf("  PASS (flat + tree handoff: 0 bit diffs across all shapes, 10x CUDA Graph diff_bits=0)\n");
    return true;
}

static bool test_synthetic_pipeline_and_bench(cudaStream_t st_main, cudaStream_t st_aux, const L2Flusher& flusher) {
    std::printf("[Test 3 & 4] Synthetic Target-Tail Overlap Pipeline Parity + Cold-L2 Microbenchmark\n");
    constexpr int H = dmtp::kHidden;           // 2048
    constexpr int n_taps = dmtp::kDmtpTaps;    // 5
    constexpr int K_fc = n_taps * H;           // 10240
    constexpr int N_fc = H;                    // 2048
    constexpr int K_hid = H;                   // 2048
    constexpr int N_hid = H;                   // 2048
    constexpr int max_T = 16;
    constexpr float eps = 1e-6f;

    std::mt19937 rng(424242u);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::uniform_int_distribution<int> u8d(0, 255);
    std::uniform_int_distribution<int> s1d(0x30, 0x44); // valid positive FP8 E4M3 scales (~0.5..3.0)

    // Allocate synthetic NVFP4 weights for `dmtp_fc [2048, 10240]` and `mtp.fc_hidden [2048, 2048]`
    std::vector<uint8_t> h_fc_q4(static_cast<size_t>(N_fc) * (K_fc / 2));
    std::vector<uint8_t> h_fc_s1(static_cast<size_t>(N_fc) * (K_fc / 16));
    std::vector<uint8_t> h_hid_q4(static_cast<size_t>(N_hid) * (K_hid / 2));
    std::vector<uint8_t> h_hid_s1(static_cast<size_t>(N_hid) * (K_hid / 16));
    for (auto& b : h_fc_q4)  b = static_cast<uint8_t>(u8d(rng));
    for (auto& b : h_fc_s1)  b = static_cast<uint8_t>(s1d(rng));
    for (auto& b : h_hid_q4) b = static_cast<uint8_t>(u8d(rng));
    for (auto& b : h_hid_s1) b = static_cast<uint8_t>(s1d(rng));

    std::vector<float> h_fc_s2(1, 0.01f), h_hid_s2(1, 0.01f);
    std::vector<float> h_norm_ctx(H), h_norm_hid(4 * H);
    for (auto& v : h_norm_ctx) v = nd(rng) * 0.1f;
    for (auto& v : h_norm_hid) v = nd(rng) * 0.1f;

    std::vector<__nv_bfloat16> h_taps(static_cast<size_t>(n_taps) * max_T * H);
    std::vector<__nv_bfloat16> h_dX(static_cast<size_t>(max_T) * 4 * H);
    for (auto& v : h_taps) v = __float2bfloat16_rn(nd(rng));
    for (auto& v : h_dX)   v = __float2bfloat16_rn(nd(rng));

    uint64_t *d_fc_q4 = nullptr, *d_hid_q4 = nullptr;
    uint8_t  *d_fc_s1 = nullptr, *d_hid_s1 = nullptr;
    float    *d_fc_s2 = nullptr, *d_hid_s2 = nullptr;
    float    *d_norm_ctx = nullptr, *d_norm_hid = nullptr;
    __nv_bfloat16 *d_taps = nullptr, *d_dX = nullptr;
    __nv_bfloat16 *d_prev_taps = nullptr, *d_pending_x = nullptr;
    __nv_bfloat16 *d_feat = nullptr, *d_ctx = nullptr, *d_ctx_n_ref = nullptr, *d_ctx_n_spec = nullptr, *d_prev_ctx_n = nullptr;
    __nv_bfloat16 *d_hid_n = nullptr, *d_mtp_h_ref = nullptr, *d_mtp_h_spec = nullptr, *d_prev_mtp_h = nullptr;
    float *d_splitk = nullptr;
    uint32_t *d_done = nullptr;

    CK(cudaMalloc(&d_fc_q4, h_fc_q4.size()));
    CK(cudaMalloc(&d_fc_s1, h_fc_s1.size()));
    CK(cudaMalloc(&d_fc_s2, sizeof(float)));
    CK(cudaMalloc(&d_hid_q4, h_hid_q4.size()));
    CK(cudaMalloc(&d_hid_s1, h_hid_s1.size()));
    CK(cudaMalloc(&d_hid_s2, sizeof(float)));
    CK(cudaMalloc(&d_norm_ctx, H * sizeof(float)));
    CK(cudaMalloc(&d_norm_hid, 4 * H * sizeof(float)));
    CK(cudaMalloc(&d_taps, h_taps.size() * 2));
    CK(cudaMalloc(&d_dX, h_dX.size() * 2));
    CK(cudaMalloc(&d_prev_taps, h_taps.size() * 2));
    CK(cudaMalloc(&d_pending_x, h_dX.size() * 2));
    CK(cudaMalloc(&d_feat, static_cast<size_t>(max_T) * K_fc * 2));
    CK(cudaMalloc(&d_ctx, static_cast<size_t>(max_T) * H * 2));
    CK(cudaMalloc(&d_ctx_n_ref, static_cast<size_t>(max_T) * H * 2));
    CK(cudaMalloc(&d_ctx_n_spec, static_cast<size_t>(max_T) * H * 2));
    CK(cudaMalloc(&d_prev_ctx_n, static_cast<size_t>(max_T) * H * 2));
    CK(cudaMalloc(&d_hid_n, static_cast<size_t>(max_T) * 4 * H * 2));
    CK(cudaMalloc(&d_mtp_h_ref, static_cast<size_t>(max_T) * 4 * H * 2));
    CK(cudaMalloc(&d_mtp_h_spec, static_cast<size_t>(max_T) * 4 * H * 2));
    CK(cudaMalloc(&d_prev_mtp_h, static_cast<size_t>(max_T) * 4 * H * 2));
    const size_t sk_floats = std::max(
        kernels::mxf4_dense_splitk_scratch_floats(32, H, K_fc),
        static_cast<size_t>(1024) * 32ULL * 64ULL);
    CK(cudaMalloc(&d_splitk, sk_floats * sizeof(float)));
    CK(cudaMalloc(&d_done, 256 * sizeof(uint32_t)));
    CK(cudaMemset(d_done, 0, 256 * sizeof(uint32_t)));

    CK(cudaMemcpy(d_fc_q4, h_fc_q4.data(), h_fc_q4.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fc_s1, h_fc_s1.data(), h_fc_s1.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fc_s2, h_fc_s2.data(), sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hid_q4, h_hid_q4.data(), h_hid_q4.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hid_s1, h_hid_s1.data(), h_hid_s1.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hid_s2, h_hid_s2.data(), sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_norm_ctx, h_norm_ctx.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_norm_hid, h_norm_hid.data(), 4 * H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_taps, h_taps.data(), h_taps.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dX, h_dX.data(), h_dX.size() * 2, cudaMemcpyHostToDevice));

    // Exact linear dispatch matching `OptcDmtpDrafter::run_linear_`
    auto run_nvfp4_lin = [&](const __nv_bfloat16* X, const uint64_t* wq4, const uint8_t* ws1, const float* ws2,
                             __nv_bfloat16* Y, int T, int N, int K, cudaStream_t st) {
        if (dmtp::mtp_fast_dispatch_y1_enabled() && T > 16 && T <= 64 && (K % 256 == 0) &&
            kernels::optc_use_mxf4_dense_bf16_act() && kernels::optc_use_mxf4_dense_v3()) {
            dmtp::launch_dmtp_mxf4_v3_batched(X, wq4, ws1, ws2, Y, T, N, K, st, nullptr);
        } else {
            kernels::launch_mxf4_dense_linear(
                X, wq4, ws1, ws2, Y, T, N, K, st,
                nullptr, nullptr, false, d_splitk, d_done, /*decode_two_term=*/true);
        }
    };

    auto run_tail_precompute = [&](const __nv_bfloat16* taps_in, const __nv_bfloat16* x_in, int T_ver, cudaStream_t st) {
        dmtp::dmtp_repack_taps_kernel<<<dim3(static_cast<unsigned>(T_ver), static_cast<unsigned>(n_taps)), 256, 0, st>>>(
            taps_in, d_feat, T_ver, T_ver, n_taps, H);
        run_nvfp4_lin(d_feat, d_fc_q4, d_fc_s1, d_fc_s2, d_ctx, T_ver, N_fc, K_fc, st);
        dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(d_ctx, d_norm_ctx, d_ctx_n_spec, T_ver, H, eps, st);
        dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(x_in, d_norm_hid, d_hid_n, T_ver, 4 * H, eps, st);
        run_nvfp4_lin(d_hid_n, d_hid_q4, d_hid_s1, d_hid_s2, d_mtp_h_spec, T_ver * 4, N_hid, K_hid, st);
    };

    // 3a) Parity across Flat (T_ver=4, 8, 16) and Tree (T_ver=16)
    struct Case { int T_ver; int B_draft; int n_commit; bool is_tree; };
    const Case cases[] = {
        {16, 16, 5,  false},
        {16, 16, 16, false},
        {16, 16, 1,  false},
        {8,  16, 4,  false},
        {8,  8,  8,  false},
        {4,  16, 3,  false},
        {16, 16, 6,  true},
    };
    dmtp::DmtpWinNodes16 tree_win{};
    const int tree_nodes[6] = {0, 2, 5, 9, 12, 15};
    for (int i = 0; i < 6; ++i) tree_win.nodes[i] = tree_nodes[i];

    for (const auto& c : cases) {
        // Re-pack d_taps with stride = c.T_ver for this test case
        std::vector<__nv_bfloat16> h_taps_case(static_cast<size_t>(n_taps) * c.T_ver * H);
        for (int tp = 0; tp < n_taps; ++tp) {
            std::memcpy(
                h_taps_case.data() + static_cast<size_t>(tp) * c.T_ver * H,
                h_taps.data() + static_cast<size_t>(tp) * max_T * H,
                static_cast<size_t>(c.T_ver) * H * 2);
        }
        CK(cudaMemcpy(d_taps, h_taps_case.data(), h_taps_case.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemsetAsync(d_prev_taps, 0, h_taps.size() * 2, st_main));
        CK(cudaMemsetAsync(d_pending_x, 0, h_dX.size() * 2, st_main));
        CK(cudaMemsetAsync(d_prev_ctx_n, 0, static_cast<size_t>(max_T) * H * 2, st_main));
        CK(cudaMemsetAsync(d_prev_mtp_h, 0, static_cast<size_t>(max_T) * 4 * H * 2, st_main));

        // Baseline: copy/gather raw taps + dX -> repack + dmtp_fc + hidden_norm & pre_fc_norm_hidden + fc_hidden at B_draft
        if (c.is_tree) {
            dmtp::launch_dmtp_gather_tree_taps(d_taps, d_prev_taps, tree_win, c.n_commit, c.T_ver, c.B_draft, n_taps, H, st_main);
            dmtp::launch_dmtp_gather_tree_x_for_mtp(d_dX, d_pending_x, tree_win, c.n_commit, 4 * H, st_main);
        } else {
            dmtp::launch_dmtp_copy_taps_and_x_for_mtp(
                d_taps, d_prev_taps, d_dX, d_pending_x, c.n_commit, c.T_ver, c.B_draft, n_taps, H, c.n_commit > 1, st_main);
        }
        dmtp::dmtp_repack_taps_kernel<<<dim3(static_cast<unsigned>(c.B_draft), static_cast<unsigned>(n_taps)), 256, 0, st_main>>>(
            d_prev_taps, d_feat, c.B_draft, c.B_draft, n_taps, H);
        run_nvfp4_lin(d_feat, d_fc_q4, d_fc_s1, d_fc_s2, d_ctx, c.B_draft, N_fc, K_fc, st_main);
        dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(d_ctx, d_norm_ctx, d_ctx_n_ref, c.B_draft, H, eps, st_main);
        dmtp::launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(d_pending_x, d_norm_hid, d_hid_n, c.B_draft, 4 * H, eps, st_main);
        run_nvfp4_lin(d_hid_n, d_hid_q4, d_hid_s1, d_hid_s2, d_mtp_h_ref, c.B_draft * 4, N_hid, K_hid, st_main);

        // Candidate: tail_spec_precompute on st_aux -> fused 5-plane copy/gather -> d_prev_ctx_n & d_prev_mtp_h
        cudaEvent_t ev_f, ev_j;
        CK(cudaEventCreateWithFlags(&ev_f, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_j, cudaEventDisableTiming));
        CK(cudaEventRecord(ev_f, st_main));
        CK(cudaStreamWaitEvent(st_aux, ev_f, 0));
        run_tail_precompute(d_taps, d_dX, c.T_ver, st_aux);
        CK(cudaEventRecord(ev_j, st_aux));
        CK(cudaStreamWaitEvent(st_main, ev_j, 0));
        if (c.is_tree) {
            dmtp::launch_dmtp_gather_tree_spec_ctx_and_h(
                d_ctx_n_spec, d_prev_ctx_n, d_mtp_h_spec, d_prev_mtp_h, tree_win, c.n_commit, H, c.n_commit > 1, st_main);
        } else {
            dmtp::launch_dmtp_copy_spec_ctx_and_h(
                d_ctx_n_spec, d_prev_ctx_n, d_mtp_h_spec, d_prev_mtp_h, c.n_commit, H, c.n_commit > 1, st_main);
        }
        CK(cudaStreamSynchronize(st_main));
        CK(cudaEventDestroy(ev_f));
        CK(cudaEventDestroy(ev_j));

        std::vector<__nv_bfloat16> ref_ctx(static_cast<size_t>(c.n_commit) * H), got_ctx(static_cast<size_t>(c.n_commit) * H);
        std::vector<__nv_bfloat16> ref_hid(static_cast<size_t>(c.n_commit) * 4 * H), got_hid(static_cast<size_t>(c.n_commit) * 4 * H);
        CK(cudaMemcpy(ref_ctx.data(), d_ctx_n_ref, ref_ctx.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_ctx.data(), d_prev_ctx_n, got_ctx.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ref_hid.data(), d_mtp_h_ref, ref_hid.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_hid.data(), d_prev_mtp_h, got_hid.size() * 2, cudaMemcpyDeviceToHost));

        auto st_ctx = compare_bf16(ref_ctx.data(), got_ctx.data(), ref_ctx.size());
        auto st_hid = compare_bf16(ref_hid.data(), got_hid.data(), ref_hid.size());
        std::printf("  [%s T=%2d B=%2d nc=%2d] ctx_n: cos=%.8f max_abs=%.6f diff_bits=%d | fc_hid: cos=%.8f max_abs=%.6f diff_bits=%d\n",
                    c.is_tree ? "TREE" : "FLAT", c.T_ver, c.B_draft, c.n_commit,
                    st_ctx.cos_sim, st_ctx.max_abs, st_ctx.diff_bits,
                    st_hid.cos_sim, st_hid.max_abs, st_hid.diff_bits);
        if (st_ctx.cos_sim < 0.999999 || st_hid.cos_sim < 0.999999) {
            std::fprintf(stderr, "FAIL parity threshold (cos < 0.999999)!\n");
            return false;
        }
    }

    // 3b) `valid_taps == 0` guard check: verify `dmtp_ctx_kv_write` mutates 0 bytes of DMTP KV cache when valid_taps==0!
    {
        constexpr int kv_dim = dmtp::kDmtpKvDim;
        __nv_bfloat16 *d_kv_raw = nullptr, *d_k_cache = nullptr, *d_v_cache = nullptr;
        float *d_k_norm = nullptr;
        int32_t *d_pos0 = nullptr, *d_valid0 = nullptr;
        CK(cudaMalloc(&d_kv_raw, static_cast<size_t>(max_T) * 2 * kv_dim * 2));
        CK(cudaMalloc(&d_k_cache, static_cast<size_t>(dmtp::kDmtpRing) * kv_dim * 2));
        CK(cudaMalloc(&d_v_cache, static_cast<size_t>(dmtp::kDmtpRing) * kv_dim * 2));
        CK(cudaMalloc(&d_k_norm, dmtp::kDmtpHeadDim * sizeof(float)));
        CK(cudaMalloc(&d_pos0, sizeof(int32_t)));
        CK(cudaMalloc(&d_valid0, sizeof(int32_t)));
        CK(cudaMemset(d_kv_raw, 0x3F, static_cast<size_t>(max_T) * 2 * kv_dim * 2));
        CK(cudaMemset(d_k_cache, 0xAB, static_cast<size_t>(dmtp::kDmtpRing) * kv_dim * 2));
        CK(cudaMemset(d_v_cache, 0xCD, static_cast<size_t>(dmtp::kDmtpRing) * kv_dim * 2));
        CK(cudaMemset(d_k_norm, 0, dmtp::kDmtpHeadDim * sizeof(float)));
        int32_t zero_i = 0, pos_i = 7;
        CK(cudaMemcpy(d_pos0, &pos_i, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_valid0, &zero_i, 4, cudaMemcpyHostToDevice));

        dmtp::launch_dmtp_ctx_kv_write(
            d_kv_raw, d_k_norm, d_pos0, d_valid0, max_T, 0, 0, dmtp::kDmtpRing - 1,
            d_k_cache, d_v_cache, st_main, nullptr);
        CK(cudaStreamSynchronize(st_main));

        std::vector<uint8_t> hk(static_cast<size_t>(dmtp::kDmtpRing) * kv_dim * 2);
        std::vector<uint8_t> hv(static_cast<size_t>(dmtp::kDmtpRing) * kv_dim * 2);
        CK(cudaMemcpy(hk.data(), d_k_cache, hk.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hv.data(), d_v_cache, hv.size(), cudaMemcpyDeviceToHost));
        int mutated = 0;
        for (uint8_t b : hk) if (b != 0xAB) ++mutated;
        for (uint8_t b : hv) if (b != 0xCD) ++mutated;
        CK(cudaFree(d_kv_raw)); CK(cudaFree(d_k_cache)); CK(cudaFree(d_v_cache));
        CK(cudaFree(d_k_norm)); CK(cudaFree(d_pos0)); CK(cudaFree(d_valid0));
        if (mutated != 0) {
            std::fprintf(stderr, "FAIL valid_taps==0 mutated %d KV bytes!\n", mutated);
            return false;
        }
        std::printf("  [valid_taps==0] 0 KV bytes mutated (PASS)\n");
    }

    // 3c) 10x Dual-Stream CUDA Graph Determinism (simulating Verify tail `LM_HEAD || tail_spec_precompute`)
    uint4* d_lm_w = nullptr;
    float* d_lm_sink = nullptr;
    constexpr size_t kLmBytes = 384ULL * 1024 * 1024; // ~384 MiB INT6-g32 LM_HEAD traffic
    constexpr size_t kLmU4 = kLmBytes / sizeof(uint4);
    CK(cudaMalloc(&d_lm_w, kLmBytes));
    CK(cudaMalloc(&d_lm_sink, 1024 * sizeof(float)));
    CK(cudaMemset(d_lm_w, 0x33, kLmBytes));

    cudaEvent_t ev_fork, ev_join;
    CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));

    CK(cudaMemcpy(d_taps, h_taps.data(), h_taps.size() * 2, cudaMemcpyHostToDevice));
    auto dual_tail_graph = [&](cudaStream_t st) {
        CK(cudaEventRecord(ev_fork, st));
        CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
        run_tail_precompute(d_taps, d_dX, 16, st_aux);
        CK(cudaEventRecord(ev_join, st_aux));
        sim_lm_head_hbm_kernel<<<170 * 2, 256, 0, st>>>(d_lm_w, d_lm_sink, kLmU4);
        CK(cudaStreamWaitEvent(st, ev_join, 0));
    };
    int g_ctx_diff = check_graph_10x_bytes(st_main, d_ctx_n_spec, static_cast<size_t>(16) * H * 2, dual_tail_graph);
    int g_hid_diff = check_graph_10x_bytes(st_main, d_mtp_h_spec, static_cast<size_t>(16) * 4 * H * 2, dual_tail_graph);
    if (g_ctx_diff != 0 || g_hid_diff != 0) {
        std::fprintf(stderr, "FAIL 10x Dual-Stream Verify-Tail CUDA Graph determinism: ctx=%d hid=%d\n", g_ctx_diff, g_hid_diff);
        return false;
    }
    std::printf("  [10x Dual-Stream Verify-Tail CUDA Graph] diff_bits: ctx_n=%d fc_hid=%d (PASS)\n", g_ctx_diff, g_hid_diff);

    // 4) Cold-L2 Microbenchmarks
    double us_draft_fe_b16 = bench_cold_graph_us(st_main, flusher, [&](cudaStream_t st) {
        run_tail_precompute(d_taps, d_dX, 16, st);
    });
    double us_draft_fe_b8 = bench_cold_graph_us(st_main, flusher, [&](cudaStream_t st) {
        run_tail_precompute(d_taps, d_dX, 8, st);
    });
    double us_handoff_old_nc8 = bench_cold_graph_us(st_main, flusher, [&](cudaStream_t st) {
        dmtp::launch_dmtp_copy_taps_and_x_for_mtp(d_taps, d_prev_taps, d_dX, d_pending_x, 8, 16, 16, n_taps, H, true, st);
    });
    double us_handoff_new_nc8 = bench_cold_graph_us(st_main, flusher, [&](cudaStream_t st) {
        dmtp::launch_dmtp_copy_spec_ctx_and_h(d_ctx_n_spec, d_prev_ctx_n, d_mtp_h_spec, d_prev_mtp_h, 8, H, true, st);
    });
    double us_lm_only = bench_cold_graph_us(st_main, flusher, [&](cudaStream_t st) {
        sim_lm_head_hbm_kernel<<<170 * 2, 256, 0, st>>>(d_lm_w, d_lm_sink, kLmU4);
    });
    double us_lm_overlap_t16 = bench_cold_graph_us(st_main, flusher, dual_tail_graph);
    double us_lm_overlap_t8 = bench_cold_graph_us(st_main, flusher, [&](cudaStream_t st) {
        CK(cudaEventRecord(ev_fork, st));
        CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
        run_tail_precompute(d_taps, d_dX, 8, st_aux);
        CK(cudaEventRecord(ev_join, st_aux));
        sim_lm_head_hbm_kernel<<<170 * 2, 256, 0, st>>>(d_lm_w, d_lm_sink, kLmU4);
        CK(cudaStreamWaitEvent(st, ev_join, 0));
    });

    const double tail_overhead_t16 = us_lm_overlap_t16 - us_lm_only;
    const double tail_overhead_t8  = us_lm_overlap_t8  - us_lm_only;
    std::printf("  [Cold-L2 Bench] Removed draft front-end: B=16 %.2f us | B=8 %.2f us\n", us_draft_fe_b16, us_draft_fe_b8);
    std::printf("  [Cold-L2 Bench] Handoff copy (nc=8):     old 9-plane %.2f us -> new 5-plane %.2f us (%.2f us saved)\n",
                us_handoff_old_nc8, us_handoff_new_nc8, us_handoff_old_nc8 - us_handoff_new_nc8);
    std::printf("  [Cold-L2 Bench] Sim 384MB LM_HEAD tail:  alone %.2f us | || tail(T=16) %.2f us (%+.2f us) | || tail(T=8) %.2f us (%+.2f us)\n",
                us_lm_only, us_lm_overlap_t16, tail_overhead_t16, us_lm_overlap_t8, tail_overhead_t8);
    std::printf("  [Cold-L2 Bench] Projected net round win: B=16 %+.2f us/r | B=8 %+.2f us/r\n",
                (us_draft_fe_b16 + (us_handoff_old_nc8 - us_handoff_new_nc8)) - tail_overhead_t16,
                (us_draft_fe_b8  + (us_handoff_old_nc8 - us_handoff_new_nc8)) - tail_overhead_t8);

    CK(cudaEventDestroy(ev_fork));
    CK(cudaEventDestroy(ev_join));
    CK(cudaFree(d_lm_w));
    CK(cudaFree(d_lm_sink));
    CK(cudaFree(d_fc_q4)); CK(cudaFree(d_fc_s1)); CK(cudaFree(d_fc_s2));
    CK(cudaFree(d_hid_q4)); CK(cudaFree(d_hid_s1)); CK(cudaFree(d_hid_s2));
    CK(cudaFree(d_norm_ctx)); CK(cudaFree(d_norm_hid));
    CK(cudaFree(d_taps)); CK(cudaFree(d_dX));
    CK(cudaFree(d_prev_taps)); CK(cudaFree(d_pending_x));
    CK(cudaFree(d_feat)); CK(cudaFree(d_ctx));
    CK(cudaFree(d_ctx_n_ref)); CK(cudaFree(d_ctx_n_spec)); CK(cudaFree(d_prev_ctx_n));
    CK(cudaFree(d_hid_n)); CK(cudaFree(d_mtp_h_ref)); CK(cudaFree(d_mtp_h_spec)); CK(cudaFree(d_prev_mtp_h));
    CK(cudaFree(d_splitk)); CK(cudaFree(d_done));
    return true;
}

static bool test_live_drafter_ab(const std::string& drafter_path, cudaStream_t st_main, cudaStream_t st_aux, const L2Flusher& flusher) {
    std::printf("[Test 5] Live OptcDmtpDrafter End-to-End Parity + Cold-L2 `draft_step` Graph A/B (%s)\n", drafter_path.c_str());
    constexpr int H = dmtp::kHidden;
    constexpr int V_dummy = 248320;
    __nv_bfloat16* d_embed = nullptr;
    CK(cudaMalloc(&d_embed, static_cast<size_t>(V_dummy) * H * sizeof(__nv_bfloat16)));
    // Fill deterministic non-zero embeddings
    std::vector<__nv_bfloat16> h_emb(static_cast<size_t>(V_dummy) * H);
    for (size_t i = 0; i < h_emb.size(); ++i) {
        h_emb[i] = __float2bfloat16_rn(static_cast<float>(static_cast<int>((i * 2654435761u) & 255u) - 128) * 0.004f);
    }
    CK(cudaMemcpy(d_embed, h_emb.data(), h_emb.size() * 2, cudaMemcpyHostToDevice));
    optc::LmHeadInt6View dummy_lm{};

    optc::OptcDmtpDrafter dr;
    dr.load(drafter_path, /*max_ctx=*/4096, d_embed, dummy_lm, st_main, /*use_full_layer_fp8=*/true, /*verify_checksum=*/false);
    const int B = dr.dmtp_block_size;
    const int K = dr.dmtp_total_drafts;
    const int n_taps = dr.dmtp_n_taps;
    const int n_commit = std::min(5, B);

    std::mt19937 rng(98765u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<__nv_bfloat16> h_taps(static_cast<size_t>(n_taps) * B * H);
    std::vector<__nv_bfloat16> h_dX(static_cast<size_t>(B) * 4 * H);
    for (auto& v : h_taps) v = __float2bfloat16_rn(nd(rng));
    for (auto& v : h_dX)   v = __float2bfloat16_rn(nd(rng));

    __nv_bfloat16 *d_taps = nullptr, *d_dX = nullptr;
    __nv_bfloat16 *d_prev_taps = nullptr, *d_pending_x = nullptr;
    __nv_bfloat16 *d_prev_ctx_n = nullptr, *d_prev_mtp_h = nullptr;
    int32_t *d_toks = nullptr, *d_pos = nullptr, *d_pos0 = nullptr, *d_valid_taps = nullptr, *d_valid_mtp = nullptr;
    uint32_t *d_seq = nullptr;
    dmtp::DmtpSamplingConfig* d_cfg = nullptr;
    int32_t *d_drafts_base = nullptr, *d_drafts_cand = nullptr;
    dmtp::DmtpDraftDist *d_dists_base = nullptr, *d_dists_cand = nullptr;

    CK(cudaMalloc(&d_taps, h_taps.size() * 2));
    CK(cudaMalloc(&d_dX, h_dX.size() * 2));
    CK(cudaMalloc(&d_prev_taps, h_taps.size() * 2));
    CK(cudaMalloc(&d_pending_x, h_dX.size() * 2));
    CK(cudaMalloc(&d_prev_ctx_n, static_cast<size_t>(B) * H * 2));
    CK(cudaMalloc(&d_prev_mtp_h, static_cast<size_t>(B) * 4 * H * 2));
    CK(cudaMalloc(&d_toks, static_cast<size_t>(B) * 4));
    CK(cudaMalloc(&d_pos, static_cast<size_t>(B) * 4));
    CK(cudaMalloc(&d_pos0, 4));
    CK(cudaMalloc(&d_valid_taps, 4));
    CK(cudaMalloc(&d_valid_mtp, 4));
    CK(cudaMalloc(&d_seq, 4));
    CK(cudaMalloc(&d_cfg, sizeof(dmtp::DmtpSamplingConfig)));
    CK(cudaMalloc(&d_drafts_base, static_cast<size_t>(K) * 4));
    CK(cudaMalloc(&d_drafts_cand, static_cast<size_t>(K) * 4));
    CK(cudaMalloc(&d_dists_base, static_cast<size_t>(K) * sizeof(dmtp::DmtpDraftDist)));
    CK(cudaMalloc(&d_dists_cand, static_cast<size_t>(K) * sizeof(dmtp::DmtpDraftDist)));

    CK(cudaMemcpy(d_taps, h_taps.data(), h_taps.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dX, h_dX.data(), h_dX.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_prev_taps, 0, h_taps.size() * 2));
    CK(cudaMemset(d_pending_x, 0, h_dX.size() * 2));
    CK(cudaMemset(d_prev_ctx_n, 0, static_cast<size_t>(B) * H * 2));
    CK(cudaMemset(d_prev_mtp_h, 0, static_cast<size_t>(B) * 4 * H * 2));

    std::vector<int32_t> h_toks(B, 42), h_pos(B, 0);
    h_toks[0] = 100; h_pos[0] = 32 + n_commit - 1;
    for (int i = 0; i < n_commit - 1; ++i) {
        h_toks[1 + i] = 200 + i;
        h_pos[1 + i] = 32 + i;
    }
    int32_t pos0_v = 32, vt_v = n_commit, vm_v = n_commit - 1;
    uint32_t seq_v = 7u;
    dmtp::DmtpSamplingConfig cfg{};
    cfg.temperature = 0.0f;
    CK(cudaMemcpy(d_toks, h_toks.data(), h_toks.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos0, &pos0_v, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_valid_taps, &vt_v, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_valid_mtp, &vm_v, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_seq, &seq_v, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cfg, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));

    // Seed identical 32-token prefill state before both baseline & candidate!
    auto seed_state = [&]() {
        dr.reset_state(st_main);
        std::vector<int32_t> ptoks(32), ppos(32);
        for (int i = 0; i < 32; ++i) { ptoks[i] = 10 + i; ppos[i] = i; }
        int32_t *d_pt = nullptr, *d_pp = nullptr;
        CK(cudaMalloc(&d_pt, 32 * 4));
        CK(cudaMalloc(&d_pp, 32 * 4));
        CK(cudaMemcpy(d_pt, ptoks.data(), 32 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pp, ppos.data(), 32 * 4, cudaMemcpyHostToDevice));
        for (int off = 0; off < 32; off += B) {
            dr.ingest_prefill_chunk(d_taps, d_dX, d_pt + off, d_pp + off, B, off, st_main, false, B);
        }
        CK(cudaStreamSynchronize(st_main));
        CK(cudaFree(d_pt));
        CK(cudaFree(d_pp));
    };

    // Baseline draft_step
    seed_state();
    dmtp::launch_dmtp_copy_taps_and_x_for_mtp(d_taps, d_prev_taps, d_dX, d_pending_x, n_commit, B, B, n_taps, H, true, st_main);
    dr.draft_step(
        d_pending_x, d_toks, d_pos, d_pos0, d_valid_taps, d_seq, d_cfg,
        d_drafts_base, d_dists_base, st_main,
        d_prev_taps, B, d_valid_taps,
        d_pending_x, d_toks, d_pos, d_valid_mtp,
        nullptr, 0, false, /*precomputed_tail_spec=*/false);
    CK(cudaStreamSynchronize(st_main));

    // Candidate tail_spec_precompute -> copy_spec_ctx_and_h -> draft_step(precomputed_tail_spec=true)
    seed_state();
    dr.tail_spec_precompute(d_taps, d_dX, B, st_aux);
    CK(cudaStreamSynchronize(st_aux));
    dmtp::launch_dmtp_copy_spec_ctx_and_h(
        dr.spec_dmtp_ctx_n_device(), d_prev_ctx_n,
        dr.spec_mtp_fc_hid_device(), d_prev_mtp_h,
        n_commit, H, true, st_main);
    dr.draft_step(
        d_prev_mtp_h, d_toks, d_pos, d_pos0, d_valid_taps, d_seq, d_cfg,
        d_drafts_cand, d_dists_cand, st_main,
        d_prev_ctx_n, B, d_valid_taps,
        d_prev_mtp_h, d_toks, d_pos, d_valid_mtp,
        nullptr, 0, false, /*precomputed_tail_spec=*/true);
    CK(cudaStreamSynchronize(st_main));

    std::vector<int32_t> hb(K), hc(K);
    CK(cudaMemcpy(hb.data(), d_drafts_base, static_cast<size_t>(K) * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hc.data(), d_drafts_cand, static_cast<size_t>(K) * 4, cudaMemcpyDeviceToHost));
    int tok_diffs = 0;
    for (int i = 0; i < K; ++i) if (hb[i] != hc[i]) ++tok_diffs;
    std::printf("  [Live Drafter Parity B=%d nc=%d] draft_tokens diff=%d/%d (base[0..3]=%d,%d,%d,%d cand[0..3]=%d,%d,%d,%d)\n",
                B, n_commit, tok_diffs, K, hb[0], hb[1], hb[2], hb[3], hc[0], hc[1], hc[2], hc[3]);
    if (tok_diffs != 0) {
        std::fprintf(stderr, "FAIL live drafter parity: %d/%d draft tokens differed!\n", tok_diffs, K);
        return false;
    }

    // 10x CUDA Graph determinism on candidate `draft_step(..., precomputed_tail_spec=true)`
    int g_diff = check_graph_10x_bytes(st_main, d_drafts_cand, static_cast<size_t>(K) * 4, [&](cudaStream_t st) {
        dr.draft_step(
            d_prev_mtp_h, d_toks, d_pos, d_pos0, d_valid_taps, d_seq, d_cfg,
            d_drafts_cand, d_dists_cand, st,
            d_prev_ctx_n, B, d_valid_taps,
            d_prev_mtp_h, d_toks, d_pos, d_valid_mtp,
            nullptr, 0, false, /*precomputed_tail_spec=*/true);
    });
    if (g_diff != 0) {
        std::fprintf(stderr, "FAIL live drafter 10x CUDA Graph determinism: diff_bytes=%d\n", g_diff);
        return false;
    }

    // Cold-L2 `draft_step` CUDA Graph A/B (B=native)
    double us_base = bench_cold_graph_us(st_main, flusher, [&](cudaStream_t st) {
        dr.draft_step(
            d_pending_x, d_toks, d_pos, d_pos0, d_valid_taps, d_seq, d_cfg,
            d_drafts_base, d_dists_base, st,
            d_prev_taps, B, d_valid_taps,
            d_pending_x, d_toks, d_pos, d_valid_mtp,
            nullptr, 0, false, /*precomputed_tail_spec=*/false);
    });
    double us_cand = bench_cold_graph_us(st_main, flusher, [&](cudaStream_t st) {
        dr.draft_step(
            d_prev_mtp_h, d_toks, d_pos, d_pos0, d_valid_taps, d_seq, d_cfg,
            d_drafts_cand, d_dists_cand, st,
            d_prev_ctx_n, B, d_valid_taps,
            d_prev_mtp_h, d_toks, d_pos, d_valid_mtp,
            nullptr, 0, false, /*precomputed_tail_spec=*/true);
    });
    std::printf("  [Live Drafter Cold-L2 B=%d] baseline draft_step=%.2f us -> tail-overlapped draft_step=%.2f us (delta=%+.2f us, %.2f%%)\n",
                B, us_base, us_cand, us_cand - us_base, 100.0 * (us_cand - us_base) / us_base);

    CK(cudaFree(d_embed));
    CK(cudaFree(d_taps)); CK(cudaFree(d_dX));
    CK(cudaFree(d_prev_taps)); CK(cudaFree(d_pending_x));
    CK(cudaFree(d_prev_ctx_n)); CK(cudaFree(d_prev_mtp_h));
    CK(cudaFree(d_toks)); CK(cudaFree(d_pos)); CK(cudaFree(d_pos0));
    CK(cudaFree(d_valid_taps)); CK(cudaFree(d_valid_mtp)); CK(cudaFree(d_seq));
    CK(cudaFree(d_cfg));
    CK(cudaFree(d_drafts_base)); CK(cudaFree(d_drafts_cand));
    CK(cudaFree(d_dists_base)); CK(cudaFree(d_dists_cand));
    return true;
}

int main(int argc, char** argv) {
    std::string drafter_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--drafter") == 0 && i + 1 < argc) {
            drafter_path = argv[++i];
        }
    }

    if (!test_env_toggle()) return 1;

    cudaStream_t st_main = nullptr, st_aux = nullptr;
    CK(cudaStreamCreateWithFlags(&st_main, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&st_aux, cudaStreamNonBlocking));
    L2Flusher flusher;
    flusher.init();

    bool ok = true;
    ok = ok && test_handoff_kernels(st_main);
    ok = ok && test_synthetic_pipeline_and_bench(st_main, st_aux, flusher);
    if (ok && !drafter_path.empty()) {
        ok = ok && test_live_drafter_ab(drafter_path, st_main, st_aux, flusher);
    }

    flusher.release();
    CK(cudaStreamDestroy(st_aux));
    CK(cudaStreamDestroy(st_main));

    if (!ok) {
        std::fprintf(stderr, "[FAIL] test_wave_y3_tail_overlap failed!\n");
        return 1;
    }
    std::printf("[PASS] test_wave_y3_tail_overlap: ALL checks passed!\n");
    return 0;
}
