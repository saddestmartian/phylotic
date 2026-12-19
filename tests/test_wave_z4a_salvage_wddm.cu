// Wave Z4a-Salvage (W-2 / W-3 / W-4 / W-5) WDDM Sync, Mapped-Wait PLE & Concurrency Unit Test:
//   1) W-4: `st.release.sys` mapped output visibility (`sample_top20_gumbel_stage2_dev_kernel` greedy & stochastic +
//      `argmax_stage2_kernel`, T=1 & T=7) + Hybrid Sleep-then-Spin without `cudaStreamSynchronize` + 10x Graph `diff_bits == 0`
//   2) W-3: `ple_dequant_fp8_mapped_wait_kernel` async CPU-produce / GPU-consume overlap + `ld.acquire.sys` +
//      `ld.global.cv.v2.u32` fresh PCIe read across 10x CUDA Graph replays (`diff_bits == 0` vs `ple_dequant_fp8_e4m3_kernel`)
//      + `clock64()` TDR safety guard exit test
//   3) W-3: `HostPleStore::gather_tokens(..., force_serial=true)` bit-exact parity vs default path
//   4) W-5: `cudaDeviceGetStreamPriorityRange` + `cudaStreamCreateWithPriority` high/low priority stream creation
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "optc/ple_store.hpp"
#include "kernels/ple_embed_conv.cuh"
#include "kernels/sampler.cuh"

using namespace optc;
using namespace optc::kernels;

#define CK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

static uint32_t lcg(uint32_t& s) { s = s * 1664525u + 1013904223u; return s; }
static float rf(uint32_t& s) { return (static_cast<float>(lcg(s) & 0xFFFFu) / 32768.0f) - 1.0f; }

// Lightweight device copy mimicking pre-L0 `optc_copy_u4_vec_kernel` (copies target seq from mapped RAM -> HBM)
__global__ void test_copy_u64_kernel(const uint64_t* __restrict__ src, uint64_t* __restrict__ dst) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *dst = *src;
    }
}

// Small busy-wait kernel mimicking ~80 us Layer-0 compute window before Layer-1 PLE wait
__global__ void test_delay_cycles_kernel(uint64_t cycles, uint64_t* __restrict__ sink) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const uint64_t t0 = static_cast<uint64_t>(clock64());
        while ((static_cast<uint64_t>(clock64()) - t0) < cycles) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            asm volatile("nanosleep.u32 64;");
#endif
        }
        *sink = static_cast<uint64_t>(clock64()) - t0;
    }
}

static void store_release_u64(uint64_t* p, uint64_t v) noexcept {
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile uint64_t*>(p) = v;
}

static bool poll_mapped_out_hybrid(int32_t* h_out, int T, int sleep_us, int timeout_ms = 50) {
    const auto t0 = std::chrono::steady_clock::now();
    auto all_ready = [&]() noexcept -> bool {
        for (int t = 0; t < T; ++t) {
            if (*reinterpret_cast<const volatile int32_t*>(h_out + t) == -1) return false;
        }
        return true;
    };
    if (!all_ready() && sleep_us >= 200) {
#ifdef _WIN32
        HANDLE hTimer = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002u, TIMER_ALL_ACCESS);
        if (hTimer != nullptr) {
            LARGE_INTEGER due{};
            due.QuadPart = -static_cast<LONGLONG>(sleep_us) * 10LL;
            if (SetWaitableTimer(hTimer, &due, 0, nullptr, nullptr, FALSE)) {
                WaitForSingleObject(hTimer, static_cast<DWORD>(timeout_ms));
            }
            CloseHandle(hTimer);
        }
#else
        std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
#endif
    }
    uint32_t spins = 0;
    while (!all_ready()) {
        OPTC_CPU_PAUSE();
        if ((++spins & 1023u) == 0u) {
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (ms >= timeout_ms) return false;
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return true;
}

static void test_w4_release_sys_mapped_output(cudaStream_t st) {
    constexpr int V = 248320;
    constexpr int kMaxT = 7;
    uint32_t rng = 0x5A451234u;

    std::vector<float> h_logits(static_cast<size_t>(kMaxT) * V);
    for (float& x : h_logits) x = rf(rng) * 4.0f;

    // Plant distinct clear winners for each t in 0..kMaxT-1
    std::vector<int32_t> expected_greedy(kMaxT);
    for (int t = 0; t < kMaxT; ++t) {
        int32_t win = 1000 + t * 31337;
        h_logits[static_cast<size_t>(t) * V + win] = 18.0f + static_cast<float>(t);
        expected_greedy[t] = win;
    }

    float* d_logits = nullptr;
    float* d_blk_val = nullptr;
    int32_t* d_blk_idx = nullptr;
    int32_t* d_pos = nullptr;
    SampleParamsDevice* d_sp = nullptr;
    int32_t* h_out_mapped = nullptr;
    int32_t* d_out_mapped = nullptr;

    CK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CK(cudaMalloc(&d_blk_val, static_cast<size_t>(kMaxT) * 256ULL * kMaxGumbelTopK * sizeof(float)));
    CK(cudaMalloc(&d_blk_idx, static_cast<size_t>(kMaxT) * 256ULL * kMaxGumbelTopK * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos, kMaxT * sizeof(int32_t)));
    CK(cudaMalloc(&d_sp, sizeof(SampleParamsDevice)));
    CK(cudaHostAlloc(&h_out_mapped, 64 * sizeof(int32_t), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&d_out_mapped, h_out_mapped, 0));

    std::vector<int32_t> h_pos(kMaxT);
    for (int t = 0; t < kMaxT; ++t) h_pos[t] = 42 + t;
    CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos, h_pos.data(), kMaxT * sizeof(int32_t), cudaMemcpyHostToDevice));

    // A) T=1 greedy + stochastic via captured CUDA Graph (10x replays, ZERO cudaStreamSynchronize between replays!)
    SampleParamsDevice h_sp{};
    h_sp.top_k = 1;
    h_sp.temperature = 0.0f;
    h_sp.top_p = 1.0f;
    h_sp.seed = 0x123456789ABCDEF0ULL;
    h_sp.presence_penalty = 0.0f;
    h_sp.frequency_penalty = 0.0f;
    h_sp.apply_batch_pen = 0;
    CK(cudaMemcpy(d_sp, &h_sp, sizeof(h_sp), cudaMemcpyHostToDevice));

    cudaGraph_t g1 = nullptr;
    cudaGraphExec_t exec1 = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    launch_sample_top20_gumbel_248k_dev(d_logits, d_blk_val, d_blk_idx, d_pos, d_out_mapped, 1, V, d_sp, nullptr, nullptr, st);
    CK(cudaStreamEndCapture(st, &g1));
    CK(cudaGraphInstantiate(&exec1, g1, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(g1));

    for (int rep = 0; rep < 10; ++rep) {
        *reinterpret_cast<volatile int32_t*>(h_out_mapped) = -1;
        std::atomic_thread_fence(std::memory_order_release);
        CK(cudaGraphLaunch(exec1, st));
        (void)cudaStreamQuery(st);
        if (!poll_mapped_out_hybrid(h_out_mapped, 1, /*sleep_us=*/(rep == 0 ? 300 : 0))) {
            std::fprintf(stderr, "FAIL W-4 T=1 greedy timeout on replay %d\n", rep);
            std::exit(1);
        }
        const int32_t got = *reinterpret_cast<const volatile int32_t*>(h_out_mapped);
        if (got != expected_greedy[0]) {
            std::fprintf(stderr, "FAIL W-4 T=1 greedy mismatch on replay %d: got=%d exp=%d\n", rep, got, expected_greedy[0]);
            std::exit(1);
        }
    }
    CK(cudaStreamSynchronize(st));

    // B) T=1 stochastic (temp=0.8, top_k=20, top_p=0.95) 10x replays -> diff_bits == 0 across all 10 replays!
    h_sp.top_k = 20;
    h_sp.temperature = 0.8f;
    h_sp.top_p = 0.95f;
    CK(cudaMemcpy(d_sp, &h_sp, sizeof(h_sp), cudaMemcpyHostToDevice));
    int32_t stoch_ref = -1;
    for (int rep = 0; rep < 10; ++rep) {
        *reinterpret_cast<volatile int32_t*>(h_out_mapped) = -1;
        std::atomic_thread_fence(std::memory_order_release);
        CK(cudaGraphLaunch(exec1, st));
        (void)cudaStreamQuery(st);
        if (!poll_mapped_out_hybrid(h_out_mapped, 1, 0)) {
            std::fprintf(stderr, "FAIL W-4 T=1 stochastic timeout on replay %d\n", rep);
            std::exit(1);
        }
        const int32_t got = *reinterpret_cast<const volatile int32_t*>(h_out_mapped);
        if (got < 0 || got >= V) {
            std::fprintf(stderr, "FAIL W-4 T=1 stochastic invalid token %d\n", got);
            std::exit(1);
        }
        if (rep == 0) stoch_ref = got;
        else if (got != stoch_ref) {
            std::fprintf(stderr, "FAIL W-4 T=1 stochastic non-deterministic replay %d: got=%d ref=%d\n", rep, got, stoch_ref);
            std::exit(1);
        }
    }
    CK(cudaStreamSynchronize(st));
    CK(cudaGraphExecDestroy(exec1));

    // C) T=7 multi-CTA mapped visibility (all 7 CTAs writing h_out_mapped[0..6] with st.release.sys!)
    h_sp.top_k = 1;
    h_sp.temperature = 0.0f;
    h_sp.top_p = 1.0f;
    CK(cudaMemcpy(d_sp, &h_sp, sizeof(h_sp), cudaMemcpyHostToDevice));

    cudaGraph_t g7 = nullptr;
    cudaGraphExec_t exec7 = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    launch_sample_top20_gumbel_248k_dev(d_logits, d_blk_val, d_blk_idx, d_pos, d_out_mapped, kMaxT, V, d_sp, nullptr, nullptr, st);
    CK(cudaStreamEndCapture(st, &g7));
    CK(cudaGraphInstantiate(&exec7, g7, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(g7));

    for (int rep = 0; rep < 10; ++rep) {
        for (int t = 0; t < kMaxT; ++t) {
            *reinterpret_cast<volatile int32_t*>(h_out_mapped + t) = -1;
        }
        std::atomic_thread_fence(std::memory_order_release);
        CK(cudaGraphLaunch(exec7, st));
        (void)cudaStreamQuery(st);
        if (!poll_mapped_out_hybrid(h_out_mapped, kMaxT, 0)) {
            std::fprintf(stderr, "FAIL W-4 T=7 timeout on replay %d\n", rep);
            std::exit(1);
        }
        for (int t = 0; t < kMaxT; ++t) {
            const int32_t got = *reinterpret_cast<const volatile int32_t*>(h_out_mapped + t);
            if (got != expected_greedy[t]) {
                std::fprintf(stderr, "FAIL W-4 T=7 mismatch rep=%d t=%d got=%d exp=%d\n", rep, t, got, expected_greedy[t]);
                std::exit(1);
            }
        }
    }
    CK(cudaStreamSynchronize(st));
    CK(cudaGraphExecDestroy(exec7));

    // D) Direct argmax_248k mapped visibility
    for (int t = 0; t < kMaxT; ++t) *reinterpret_cast<volatile int32_t*>(h_out_mapped + t) = -1;
    std::atomic_thread_fence(std::memory_order_release);
    launch_argmax_248k(d_logits, d_blk_val, d_blk_idx, d_out_mapped, kMaxT, V, st);
    (void)cudaStreamQuery(st);
    if (!poll_mapped_out_hybrid(h_out_mapped, kMaxT, 0)) {
        std::fprintf(stderr, "FAIL W-4 argmax_248k timeout\n");
        std::exit(1);
    }
    for (int t = 0; t < kMaxT; ++t) {
        if (h_out_mapped[t] != expected_greedy[t]) {
            std::fprintf(stderr, "FAIL W-4 argmax_248k mismatch t=%d got=%d exp=%d\n", t, h_out_mapped[t], expected_greedy[t]);
            std::exit(1);
        }
    }
    CK(cudaStreamSynchronize(st));

    CK(cudaFreeHost(h_out_mapped));
    CK(cudaFree(d_sp));
    CK(cudaFree(d_pos));
    CK(cudaFree(d_blk_idx));
    CK(cudaFree(d_blk_val));
    CK(cudaFree(d_logits));
    std::printf("[PASS] W-4 st.release.sys mapped output visibility + Hybrid Sleep-then-Spin (T=1 greedy/stoch, T=7, argmax_248k, 10x Graph diff_bits=0)\n");
}

static void test_w3_ple_mapped_wait_and_graph(cudaStream_t st) {
    constexpr int kDim = kPleEmbedDim; // 2048
    constexpr float kScale = 0.03125f;
    uint32_t rng = 0xCAFEBABEu;

    uint8_t* h_ple_raw = nullptr;
    uint8_t* d_ple_raw_mapped = nullptr;
    uint64_t* h_ready_seq = nullptr;
    uint64_t* d_ready_seq_mapped = nullptr;
    uint64_t* h_target_seq = nullptr;
    uint64_t* d_target_seq_mapped = nullptr;
    uint64_t* d_target_seq_dev = nullptr;
    uint64_t* d_sink = nullptr;
    uint8_t* d_ref_raw = nullptr;
    __nv_bfloat16* d_out_ref = nullptr;
    __nv_bfloat16* d_out_wait = nullptr;

    CK(cudaHostAlloc(&h_ple_raw, kDim, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&d_ple_raw_mapped, h_ple_raw, 0));
    CK(cudaHostAlloc(&h_ready_seq, 64, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&d_ready_seq_mapped, h_ready_seq, 0));
    CK(cudaHostAlloc(&h_target_seq, 64, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&d_target_seq_mapped, h_target_seq, 0));
    CK(cudaMalloc(&d_target_seq_dev, sizeof(uint64_t)));
    CK(cudaMalloc(&d_sink, sizeof(uint64_t)));
    CK(cudaMalloc(&d_ref_raw, kDim));
    CK(cudaMalloc(&d_out_ref, kDim * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_out_wait, kDim * sizeof(__nv_bfloat16)));

    std::memset(h_ple_raw, 0, kDim);
    std::memset(h_ready_seq, 0, 64);
    std::memset(h_target_seq, 0, 64);
    CK(cudaMemset(d_target_seq_dev, 0, sizeof(uint64_t)));

    // Capture CUDA Graph: pre-L0 copy target_seq -> ~80 us L0 compute delay -> ple_dequant_fp8_mapped_wait_kernel
    constexpr uint64_t kDelayCycles = 200000ULL;    // ~70-80 us on 2.5-3.0 GHz GPU
    constexpr uint64_t kMaxWaitCycles = 600000000ULL; // ~200 ms safety guard

    cudaGraph_t g = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    test_copy_u64_kernel<<<1, 1, 0, st>>>(d_target_seq_mapped, d_target_seq_dev);
    test_delay_cycles_kernel<<<1, 1, 0, st>>>(kDelayCycles, d_sink);
    launch_ple_dequant_fp8_mapped_wait(
        d_ple_raw_mapped, d_ready_seq_mapped, d_target_seq_dev,
        kScale, d_out_wait, kMaxWaitCycles, st);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(g));

    std::vector<uint8_t> payload(kDim);
    std::vector<uint16_t> h_ref(kDim), h_got(kDim);

    // 10x CUDA Graph replays with 10 distinct random FP8 payloads!
    // Odd replays delay host write by ~150 us so GPU actually enters the ld.acquire.sys spin loop!
    int total_diff_bits = 0;
    for (uint64_t seq = 1; seq <= 10; ++seq) {
        for (int i = 0; i < kDim; ++i) {
            uint8_t b = static_cast<uint8_t>(lcg(rng) & 0xFFu);
            if ((b & 0x7Fu) == 0x7Fu) b = 0x00u; // avoid OCP FP8 E4M3 NaN
            payload[i] = b;
        }

        // Compute exact GPU reference using `ple_dequant_fp8_e4m3_kernel`
        CK(cudaMemcpy(d_ref_raw, payload.data(), kDim, cudaMemcpyHostToDevice));
        launch_ple_dequant(d_ref_raw, /*is_int4=*/false, kScale, d_out_ref, 1, st);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(h_ref.data(), d_out_ref, kDim * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        // Now run overlapped W-3 CUDA Graph replay: launch FIRST, then CPU writes h_ple_raw + release-stores seq!
        *reinterpret_cast<volatile uint64_t*>(h_target_seq) = seq;
        std::atomic_thread_fence(std::memory_order_release);
        CK(cudaGraphLaunch(exec, st));
        (void)cudaStreamQuery(st);

        if ((seq & 1ULL) == 1ULL) {
            // Deliberate host delay > kDelayCycles to force GPU thread 0 to spin on ld.acquire.sys!
            const auto t_spin = std::chrono::steady_clock::now();
            while (std::chrono::duration_cast<std::chrono::microseconds>(
                       std::chrono::steady_clock::now() - t_spin).count() < 250) {
                OPTC_CPU_PAUSE();
            }
        }
        std::memcpy(h_ple_raw, payload.data(), kDim);
        store_release_u64(h_ready_seq, seq);

        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(h_got.data(), d_out_wait, kDim * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        for (int i = 0; i < kDim; ++i) {
            if (h_got[i] != h_ref[i]) {
                ++total_diff_bits;
            }
        }
    }
    if (total_diff_bits != 0) {
        std::fprintf(stderr, "FAIL W-3 ple_dequant_fp8_mapped_wait_kernel 10x Graph diff_bits=%d (expected 0)\n", total_diff_bits);
        std::exit(1);
    }

    // Verify clock64() safety guard exits cleanly when host never advances ready_seq
    const uint64_t unreachable_seq = 999999ULL;
    CK(cudaMemcpy(d_target_seq_dev, &unreachable_seq, sizeof(uint64_t), cudaMemcpyHostToDevice));
    launch_ple_dequant_fp8_mapped_wait(
        d_ple_raw_mapped, d_ready_seq_mapped, d_target_seq_dev,
        kScale, d_out_wait, /*max_wait_cycles=*/500000ULL, st);
    CK(cudaStreamSynchronize(st));

    CK(cudaGraphExecDestroy(exec));
    CK(cudaFree(d_out_wait));
    CK(cudaFree(d_out_ref));
    CK(cudaFree(d_ref_raw));
    CK(cudaFree(d_sink));
    CK(cudaFree(d_target_seq_dev));
    CK(cudaFreeHost(h_target_seq));
    CK(cudaFreeHost(h_ready_seq));
    CK(cudaFreeHost(h_ple_raw));
    std::printf("[PASS] W-3 ple_dequant_fp8_mapped_wait_kernel async overlap + 10x CUDA Graph diff_bits=0 + clock64 guard\n");
}

static void test_w3_ple_store_force_serial() {
    PleHashParams p{};
    p.multipliers[0] = 1000003LL;
    p.multipliers[1] = 2000003LL;
    p.multipliers[2] = 3000017LL;
    p.eos = kQwen4EosToken;
    p.weight_scale = 0.05f;
    p.shard_rows = 64;
    p.total_rows = 128;
    for (int h = 0; h < kPleNgramHeads; ++h) {
        p.head_sizes[h] = 8;
        p.head_offsets[h] = h * 8;
    }
    p.valid = true;

    std::vector<uint8_t> table(static_cast<size_t>(p.total_rows) * kPleFp8RowBytes);
    uint32_t rng = 0x13572468u;
    for (uint8_t& b : table) b = static_cast<uint8_t>(lcg(rng) & 0x7Eu);

    HostPleStore store;
    store.open_from_memory_fp8(p, table.data(), /*n_shards=*/2, /*use_int4=*/false);

    int32_t tok = 12345;
    PleNgramHistory hist = PleNgramHistory::start(p.eos);
    std::vector<uint8_t> out_def(kPleEmbedDim), out_ser(kPleEmbedDim);
    store.gather_tokens(&tok, 1, hist, out_def.data(), /*force_serial=*/false);
    store.gather_tokens(&tok, 1, hist, out_ser.data(), /*force_serial=*/true);
    if (std::memcmp(out_def.data(), out_ser.data(), kPleEmbedDim) != 0) {
        std::fprintf(stderr, "FAIL W-3 HostPleStore::gather_tokens(force_serial=true) mismatch\n");
        std::exit(1);
    }
    std::printf("[PASS] W-3 HostPleStore::gather_tokens(force_serial=true) bit-exact parity\n");
}

static void test_w5_stream_priorities() {
    int least_prio = 0, greatest_prio = 0;
    CK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    cudaStream_t st_hi = nullptr, st_lo = nullptr;
    CK(cudaStreamCreateWithPriority(&st_hi, cudaStreamDefault, greatest_prio));
    CK(cudaStreamCreateWithPriority(&st_lo, cudaStreamNonBlocking, least_prio));
    int p_hi = 0, p_lo = 0;
    unsigned int f_hi = 0, f_lo = 0;
    CK(cudaStreamGetPriority(st_hi, &p_hi));
    CK(cudaStreamGetPriority(st_lo, &p_lo));
    CK(cudaStreamGetFlags(st_hi, &f_hi));
    CK(cudaStreamGetFlags(st_lo, &f_lo));
    CK(cudaStreamDestroy(st_hi));
    CK(cudaStreamDestroy(st_lo));
    if (greatest_prio < least_prio && !(p_hi < p_lo)) {
        std::fprintf(stderr, "FAIL W-5 stream priorities not ordered: hi=%d lo=%d (range %d..%d)\n",
                     p_hi, p_lo, greatest_prio, least_prio);
        std::exit(1);
    }
    std::printf("[PASS] W-5 priority streams (greatest=%d, least=%d, st_main=%d, st_commit=%d)\n",
                greatest_prio, least_prio, p_hi, p_lo);
}

int main() {
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    test_w4_release_sys_mapped_output(st);
    test_w3_ple_mapped_wait_and_graph(st);
    test_w3_ple_store_force_serial();
    test_w5_stream_priorities();
    CK(cudaStreamDestroy(st));
    std::printf("ALL WAVE Z4A-SALVAGE WDDM UNIT TESTS PASSED!\n");
    return 0;
}
