// Heterogeneous 3-Tier Mega-MoE Streaming Verification & Silicon Crossover Suite
// (`tests/test_tiered_moe_streaming.cu`)
//
// Modes:
//   --cpu-only             : Pure-CPU unit & negative tests (ZERO CUDA device calls) — layout,
//                            Zipf tracker, prompt-buffer lending + in-flight swap rejection,
//                            Tier-1 slot pinning/rollback, CpuWorkerPool exception safety,
//                            Tier-2 Win32 IOCP NVMe pack + corrupt/overflow header rejection,
//                            UE8M0=0x00/0xFF + AVX2 vs Scalar parity, MICRO skip hook, and
//                            L3-cold CPU-cold bandwidth probe.
//   (default, no flags)    : All CPU tests + Full GPU parity suite (0-ULP PCIe-cold, <=5e-5
//                            CPU-AVX2 with both host-X and real D2H `h_x_f32_opt==nullptr`,
//                            ACT_MODE=1 ClampedReluSq, layer>0, UE8M0=0x00/0xFF, sync_end=false
//                            pipeline, dynamic verify-time async swap stress, 0 B VRAM leak,
//                            and 3-tier NVMe->RAM->VRAM promotion parity).
//   --bench                : L2/L3-cold GPU + CPU crossover micro-benchmark on a realistic 512E
//                            MXFP4 SwiGLU MoE layer rotating across >300 MiB working sets
//                            (hot_hit = 50%, 75%, 87.5%, 90%, 95%, 100% at T=1 decode and
//                            shared-routing T=4/8 micro-batch), plus L2/L3-cold raw PCIe/DDR5/
//                            NVMe bandwidths and drifting-Zipf real verify-time swap overhead.
//   --shape 400b|700b      : Benchmark layer shape:
//                              400b -> H=4096, I=1024, E=512, K=8 (6.375 MiB/expert, default)
//                              700b -> H=4096, I=1536, E=512, K=8 (9.563 MiB/expert)
//   --iters N              : Measured iterations per benchmark point (default: 60, must be > 0)
//   --threads N            : CPU worker threads (default: 0 = auto 12T P-core sweet spot)
//   --json-out <path>      : Write structured JSON benchmark report

#include "optc/mxfp4_format.hpp"
#include "optc/tiered_moe_cache.hpp"
#include "tiered_moe_dispatch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define OPTC_TEST_GETPID() static_cast<unsigned long>(_getpid())
#else
#include <unistd.h>
#define OPTC_TEST_GETPID() static_cast<unsigned long>(::getpid())
#endif

using namespace optc::tiered_moe;
using namespace optc::kernels::tiered_moe;

#define CHECK_TRUE(cond, msg)                                                                    \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__);              \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK_CUDA(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _err = (expr);                                                               \
        if (_err != cudaSuccess) {                                                               \
            std::fprintf(stderr, "[FAIL] CUDA error %s at %s:%d\n",                              \
                         cudaGetErrorString(_err), __FILE__, __LINE__);                          \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

static inline uint64_t splitmix64(uint64_t& s) noexcept {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static std::filesystem::path unique_temp_opme_path(const char* tag) {
    static std::atomic<uint64_t> seq{0};
    const uint64_t tick = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const uint64_t id = ++seq;
    std::ostringstream oss;
    oss << "phylotic_" << tag << "_p" << OPTC_TEST_GETPID() << "_" << tick << "_" << id << ".opme";
    return std::filesystem::temp_directory_path() / oss.str();
}

static void fill_deterministic_mxfp4_slab(
    const TieredMoeShape& shape,
    const ExpertSlotLayout& layout,
    int layer,
    int expert_id,
    uint8_t* slab
) {
    std::memset(slab, 0, static_cast<size_t>(layout.slab_bytes));
    uint64_t seed = 0x517cc1b727220a95ULL ^
                    (static_cast<uint64_t>(layer + 1) * 0x9e3779b97f4a7c15ULL) ^
                    (static_cast<uint64_t>(expert_id + 17) * 0xbf58476d1ce4e5b9ULL);

    auto fill_q4 = [&](uint64_t off, uint64_t bytes) {
        uint64_t* p64 = reinterpret_cast<uint64_t*>(slab + off);
        const uint64_t n64 = bytes / 8ULL;
        for (uint64_t i = 0; i < n64; ++i) p64[i] = splitmix64(seed);
        for (uint64_t b = n64 * 8ULL; b < bytes; ++b) {
            slab[off + b] = static_cast<uint8_t>(splitmix64(seed) & 0xFFu);
        }
    };

    auto fill_sc = [&](uint64_t off, uint64_t bytes) {
        for (uint64_t i = 0; i < bytes; ++i) {
            const uint64_t r = splitmix64(seed);
            slab[off + i] = static_cast<uint8_t>(118u + (r % 5u));
        }
    };

    if (shape.act == MoeActivationKind::SWIGLU) {
        fill_q4(layout.gate_q4_off, layout.gate_q4_bytes);
        fill_sc(layout.gate_sc_off, layout.gate_sc_bytes);
    }
    fill_q4(layout.up_q4_off, layout.up_q4_bytes);
    fill_sc(layout.up_sc_off, layout.up_sc_bytes);
    fill_q4(layout.down_q4_off, layout.down_q4_bytes);
    fill_sc(layout.down_sc_off, layout.down_sc_bytes);
}

static void fill_deterministic_bf16_x(
    std::vector<uint16_t>& x_bf16_u16,
    std::vector<float>& x_f32,
    int T,
    int H,
    uint64_t seed
) {
    const size_t n = static_cast<size_t>(T) * static_cast<size_t>(H);
    x_bf16_u16.resize(n);
    x_f32.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const double u = static_cast<double>(splitmix64(seed) >> 11) * (1.0 / 9007199254740992.0);
        const float v = static_cast<float>((u * 2.0 - 1.0) * 0.75);
        const uint16_t b = optc::mxfp4_f32_to_bf16_rne(v);
        x_bf16_u16[i] = b;
        x_f32[i]      = optc::mxfp4_bf16_to_f32(b);
    }
}

struct DiffMetrics {
    float  max_abs_diff     = 0.0f;
    float  cosine           = 1.0f;
    size_t exact_f32_diffs  = 0;
    size_t exact_bf16_diffs = 0;
};

static DiffMetrics compare_vectors(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK_TRUE(a.size() == b.size(), "compare_vectors size mismatch");
    DiffMetrics m{};
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m.max_abs_diff) m.max_abs_diff = d;
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++m.exact_f32_diffs;
        if (optc::mxfp4_f32_to_bf16_rne(a[i]) != optc::mxfp4_f32_to_bf16_rne(b[i])) {
            ++m.exact_bf16_diffs;
        }
    }
    m.cosine = static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12));
    return m;
}

struct LatencyStats {
    double med  = 0.0;
    double p95  = 0.0;
    double mean = 0.0;
};

static LatencyStats summarize_samples(std::vector<double> v) {
    LatencyStats s{};
    if (v.empty()) return s;
    const double sum = std::accumulate(v.begin(), v.end(), 0.0);
    s.mean = sum / static_cast<double>(v.size());
    std::sort(v.begin(), v.end());
    s.med = v[v.size() / 2];
    const size_t idx95 = (std::min)(v.size() - 1, static_cast<size_t>(std::ceil(0.95 * static_cast<double>(v.size()))) - 1);
    s.p95 = v[idx95];
    return s;
}

// ============================================================================
// CPU Test 1: Slab Layout Alignment & 700B-Class Capacity Math
// ============================================================================
void test_cpu_layout_and_capacity() {
    TieredMoeShape s700{};
    s700.num_layers  = 64;
    s700.num_experts = 512;
    s700.top_k       = 8;
    s700.hidden_dim  = 4096;
    s700.inter_dim   = 1536;
    s700.act         = MoeActivationKind::SWIGLU;

    const ExpertSlotLayout l700 = ExpertSlotLayout::compute(s700);
    CHECK_TRUE((l700.gate_q4_off & 255ULL) == 0ULL, "gate_q4 256B aligned");
    CHECK_TRUE((l700.gate_sc_off & 255ULL) == 0ULL, "gate_sc 256B aligned");
    CHECK_TRUE((l700.up_q4_off   & 255ULL) == 0ULL, "up_q4 256B aligned");
    CHECK_TRUE((l700.up_sc_off   & 255ULL) == 0ULL, "up_sc 256B aligned");
    CHECK_TRUE((l700.down_q4_off & 255ULL) == 0ULL, "down_q4 256B aligned");
    CHECK_TRUE((l700.down_sc_off & 255ULL) == 0ULL, "down_sc 256B aligned");
    CHECK_TRUE((l700.slab_bytes  & 4095ULL) == 0ULL, "slab 4096B sector aligned");
    CHECK_TRUE(l700.slab_bytes == 10027008ULL, "700B SwiGLU H=4096 I=1536 slab == 9.5625 MiB");
    CHECK_TRUE(s700.total_moe_params() == 618475290624ULL, "64L x 512E x 18.87M == 618.5B MoE params");

    TieredMoeShape s400 = s700;
    s400.inter_dim = 1024;
    const ExpertSlotLayout l400 = ExpertSlotLayout::compute(s400);
    CHECK_TRUE(l400.slab_bytes == 6684672ULL, "400B SwiGLU H=4096 I=1024 slab == 6.375 MiB");

    TieredMoeShape s_relu = s400;
    s_relu.act = MoeActivationKind::CLAMPED_RELU_SQ;
    const ExpertSlotLayout l_relu = ExpertSlotLayout::compute(s_relu);
    CHECK_TRUE(l_relu.gate_q4_bytes == 0ULL && l_relu.slab_bytes < l400.slab_bytes,
               "ClampedReluSq omits gate_proj cleanly");

    std::printf("[PASS] CPU-1: ExpertSlotLayout alignment & 700B-class footprint math "
                "(6.375 MiB / 9.563 MiB per expert, 618.5B MoE = %.1f GiB MXFP4)\n",
                static_cast<double>(l700.total_model_bytes(s700)) / (1024.0 * 1024.0 * 1024.0));
}

// ============================================================================
// CPU Test 2: Zipf Tracker, Prompt-Buffer Lending Negative Guard, Duplicate Preload,
//             Tier-1 Pinning Wrap-Around & Rollback, and CpuWorkerPool Exception Safety
// ============================================================================
void test_cpu_state_machine_and_negative_guards() {
    TieredMoeShape shape{};
    shape.num_layers  = 2;
    shape.num_experts = 64;
    shape.top_k       = 4;
    shape.hidden_dim  = 256;
    shape.inter_dim   = 128;
    const ExpertSlotLayout layout = ExpertSlotLayout::compute(shape);

    Tier0VramExpertPool tier0;
    CHECK_TRUE(tier0.allocate(shape, layout, /*slots_per_layer=*/16, /*cold_scratch=*/4, /*allocate_gpu=*/false),
               "CPU-only Tier0 state machine allocate");
    Tier1HostExpertStore tier1;
    CHECK_TRUE(tier1.allocate(shape, layout, /*capacity_slots=*/64, /*use_cuda_pinned=*/false),
               "CPU-only Tier1 allocate");

    for (int e = 0; e < shape.num_experts; ++e) {
        CHECK_TRUE(tier1.bind_or_alloc_slot(0, e) != nullptr, "bind tier1 slot");
    }
    for (int s = 0; s < 16; ++s) {
        CHECK_TRUE(tier0.preload_expert_sync(0, s, s, tier1.expert_ptr(0, s)), "preload slot");
    }
    // Negative test: duplicate resident expert into a different slot must be rejected!
    CHECK_TRUE(!tier0.preload_expert_sync(0, 0, 5, tier1.expert_ptr(0, 0)),
               "duplicate expert preload into different slot must fail");
    CHECK_TRUE(tier0.lookup_hot_slot(0, 0) == 0 && tier0.lookup_hot_slot(0, 5) == 5,
               "failed duplicate preload must preserve existing mappings");

    // Drive heavy Zipf accesses to cold experts 40, 41 while hot experts 0..1 stay warm
    for (int step = 0; step < 30; ++step) {
        int32_t ids[4] = {0, 1, 40, 41};
        float   wts[4] = {0.4f, 0.3f, 0.2f, 0.1f};
        tier0.tracker().record_access(0, ids, 4, wts);
    }

    int32_t active_ids[4] = {0, 1, 40, 41};
    const int launched = tier0.schedule_zipf_verify_swaps(0, tier1, active_ids, 4, nullptr, /*max_swaps=*/2);
    CHECK_TRUE(launched == 2, "must schedule 2 Zipf swaps for cold experts 40 & 41");
    CHECK_TRUE(tier0.inflight_swap_count() == 2, "2 swaps inflight before commit");
    // Verify Tier-1 source slots are pinned while swaps are in-flight!
    CHECK_TRUE(tier1.pin_count(tier1.find_slot(0, 40)) == 1u &&
               tier1.pin_count(tier1.find_slot(0, 41)) == 1u,
               "in-flight swap must pin Tier-1 source slabs");
    CHECK_TRUE(tier0.lookup_hot_slot(0, 40) == -1 && tier0.lookup_hot_slot(0, 41) == -1,
               "in-flight promoted experts must stay hidden until commit");

    // Negative test: prompt-buffer lending overlapping an in-flight swap MUST be rejected!
    LentPrefillBuffer bad_lend = tier0.lend_slots_for_prefill(0, 16);
    CHECK_TRUE(!bad_lend.active() && tier0.active_slots(0) == 16,
               "lend_slots_for_prefill MUST reject range overlapping SWAPPING_IN slots!");

    const int committed = tier0.poll_and_commit_swaps();
    CHECK_TRUE(committed == 2, "commit 2 completed swaps");
    // After commit, Tier-1 source pins must be released back to 0!
    CHECK_TRUE(tier1.pinned_slot_total() == 0, "Tier-1 swap pins released after commit");
    CHECK_TRUE(tier0.lookup_hot_slot(0, 40) >= 0 && tier0.lookup_hot_slot(0, 41) >= 0,
               "committed experts now resident in Tier 0");
    CHECK_TRUE(tier0.lookup_hot_slot(0, 0) >= 0 && tier0.lookup_hot_slot(0, 1) >= 0,
               "warm active experts must not be evicted");

    // Prompt-buffer VRAM lending succeeds cleanly when no swaps overlap
    LentPrefillBuffer lent = tier0.lend_slots_for_prefill(0, 6);
    CHECK_TRUE(lent.active() && lent.slot_begin == 10 && lent.slot_count == 6 &&
               lent.byte_size == 6ULL * layout.slab_bytes, "prompt-buffer lending geometry");
    CHECK_TRUE(tier0.active_slots(0) == 10, "active_slots shrinks during lending");
    CHECK_TRUE(tier0.reclaim_lent_slots(lent), "reclaim lent slots");
    CHECK_TRUE(!lent.active() && tier0.active_slots(0) == 16, "active_slots restored to 16");

    tier0.reset_conversation(true);
    CHECK_TRUE(tier0.tracker().score(0, 40) == 0.0f && tier0.lookup_hot_slot(0, 40) == -1,
               "conversation reset clears tracker & mappings");

    // Tier-1 wrap-around pinning + all-slots-pinned failure + abort_reserved_slot rollback
    {
        Tier1HostExpertStore tiny_t1;
        CHECK_TRUE(tiny_t1.allocate(shape, layout, /*capacity_slots=*/3, false), "tiny_t1 alloc");
        int s0 = -1, s1 = -1, s2 = -1;
        CHECK_TRUE(tiny_t1.bind_or_alloc_slot(0, 10, &s0) != nullptr, "bind 10");
        CHECK_TRUE(tiny_t1.bind_or_alloc_slot(0, 11, &s1) != nullptr, "bind 11");
        CHECK_TRUE(tiny_t1.bind_or_alloc_slot(0, 12, &s2) != nullptr, "bind 12");
        CHECK_TRUE(tiny_t1.pin_slot(s0) && tiny_t1.pin_slot(s2), "pin s0 & s2");
        // Next reserve must skip pinned s0 and evict unpinned s1!
        const int r = tiny_t1.reserve_unmapped_slot();
        CHECK_TRUE(r == s1 && tiny_t1.find_slot(0, 10) == s0 && tiny_t1.find_slot(0, 12) == s2,
                   "reserve must skip pinned slots and keep pinned mappings intact");
        // Now all 3 slots (s0, s1=reserved, s2) are pinned -> next reserve MUST fail cleanly!
        CHECK_TRUE(tiny_t1.reserve_unmapped_slot() == -1, "all-pinned reserve must fail cleanly");
        // Rollback reserved slot -> unpins s1 and leaves unmapped!
        tiny_t1.abort_reserved_slot(r);
        CHECK_TRUE(tiny_t1.pin_count(r) == 0u && tiny_t1.find_slot(0, 11) == -1,
                   "abort_reserved_slot must unpin and leave slot unmapped");
        tiny_t1.unpin_slot(s0);
        tiny_t1.unpin_slot(s2);
        CHECK_TRUE(tiny_t1.pinned_slot_total() == 0, "all pins released cleanly");
    }

    // CpuWorkerPool exception propagation test (must NOT std::terminate or leave hung workers!)
    {
        CpuWorkerPool pool(4);
        bool caught = false;
        try {
            pool.parallel_for_threads(4, [](int tid, int /*nt*/) {
                if (tid == 2) throw std::runtime_error("simulated_worker_error");
            });
        } catch (const std::runtime_error& e) {
            caught = (std::string(e.what()) == "simulated_worker_error");
        }
        CHECK_TRUE(caught, "CpuWorkerPool must cleanly catch, drain, and rethrow worker exceptions");
        // Pool remains completely healthy after exception!
        std::atomic<int> ok_sum{0};
        pool.parallel_for_threads(4, [&](int tid, int /*nt*/) { ok_sum.fetch_add(tid + 1); });
        CHECK_TRUE(ok_sum.load() == 10, "CpuWorkerPool remains usable after worker exception");
    }

    // Chunked Tier-1 multi-chunk alignment/lookup + lossless 2-Tier bidirectional swap (CPU-only)
    {
        // 32 slots, chunk_bytes = 3 * slab_bytes -> 11 chunks (10x3 + 1x2), NO slab crosses a chunk!
        const size_t chunk_b = static_cast<size_t>(layout.slab_bytes) * 3ULL;
        Tier1HostExpertStore chunked_t1;
        CHECK_TRUE(chunked_t1.allocate(shape, layout, /*capacity_slots=*/32, /*use_cuda_pinned=*/false, chunk_b),
                   "CPU chunked Tier1 allocate");
        CHECK_TRUE(chunked_t1.is_chunked_mode() && chunked_t1.slabs_per_chunk() == 3 &&
                   chunked_t1.num_chunks() == 11 && chunked_t1.cuda_pinned_slots() == 0,
                   "CPU chunked geometry mismatch");
        for (int s = 0; s < 32; ++s) {
            uint8_t* p = chunked_t1.slab_ptr(s);
            CHECK_TRUE(p != nullptr && (reinterpret_cast<uintptr_t>(p) & 4095ULL) == 0ULL,
                       "every chunked slab_ptr must be 4 KiB aligned");
            p[0] = static_cast<uint8_t>(s ^ 0x5Au);
            p[layout.slab_bytes - 1] = static_cast<uint8_t>((s * 7) & 0xFF);
        }
        for (int s = 0; s < 32; ++s) {
            const uint8_t* p = chunked_t1.slot_ptr(s);
            CHECK_TRUE(p[0] == static_cast<uint8_t>(s ^ 0x5Au) &&
                       p[layout.slab_bytes - 1] == static_cast<uint8_t>((s * 7) & 0xFF),
                       "multi-chunk slab contents must stay isolated and exact");
        }

        // Lossless 2-Tier CPU bidirectional swap: VRAM holds [0..7], RAM holds ONLY [8..31] (NO hot mirror!)
        TieredMoeShape sh2 = shape;
        sh2.num_layers  = 1;
        sh2.num_experts = 32;
        Tier0VramExpertPool t0_2t;
        Tier1HostExpertStore t1_2t;
        CHECK_TRUE(t0_2t.allocate(sh2, layout, /*slots_per_layer=*/8, /*cold_scratch=*/4, /*allocate_gpu=*/false),
                   "CPU 2-tier t0 alloc");
        CHECK_TRUE(t1_2t.allocate(sh2, layout, /*capacity_slots=*/24, /*use_cuda_pinned=*/false, chunk_b),
                   "CPU 2-tier t1 alloc");
        std::vector<uint8_t> dummy(static_cast<size_t>(layout.slab_bytes), 0u);
        for (int e = 0; e < 8; ++e) CHECK_TRUE(t0_2t.preload_expert_sync(0, e, e, dummy.data()), "preload 2t hot");
        for (int e = 8; e < 32; ++e) CHECK_TRUE(t1_2t.bind_or_alloc_slot(0, e) != nullptr, "bind 2t cold");

        for (int step = 0; step < 20; ++step) {
            int32_t ids[4] = {0, 1, 20, 21};
            t0_2t.tracker().record_access(0, ids, 4, nullptr);
        }
        int32_t act[4] = {0, 1, 20, 21};
        const int n_sw = t0_2t.schedule_zipf_verify_swaps(0, t1_2t, act, 4, nullptr, /*max_swaps=*/2);
        CHECK_TRUE(n_sw == 2 && t0_2t.has_inflight_bidir_swap(0), "CPU 2-tier must schedule 2 bidirectional swaps");
        const int n_cm = t0_2t.flush_layer_swaps(0);
        CHECK_TRUE(n_cm == 2 && t0_2t.bidir_swaps_committed() == 2 && t1_2t.pinned_slot_total() == 0,
                   "CPU 2-tier must commit 2 bidirectional swaps & release pins");
        // Partition invariant: EVERY expert 0..31 lives in EXACTLY ONE tier (VRAM XOR RAM)!
        int in_vram = 0, in_ram = 0;
        for (int e = 0; e < 32; ++e) {
            const bool v = (t0_2t.lookup_hot_slot(0, e) >= 0);
            const bool r = (t1_2t.find_slot(0, e) >= 0);
            CHECK_TRUE(v != r, "2-tier lossless invariant violated: expert missing or duplicated!");
            if (v) ++in_vram;
            if (r) ++in_ram;
        }
        CHECK_TRUE(in_vram == 8 && in_ram == 24 && t0_2t.lookup_hot_slot(0, 20) >= 0 && t0_2t.lookup_hot_slot(0, 21) >= 0,
                   "CPU 2-tier promoted 20,21 to VRAM and preserved evicted victims in RAM!");
    }

    std::printf("[PASS] CPU-2: Zipf tracker, lending overlap guard, duplicate preload guard, "
                "Tier-1 chunked/pinning/rollback, 2-tier bidir invariant & pool exception safety\n");
}

// ============================================================================
// CPU Test 3: Opt-In MICRO Predictive Skip Hook (Default OFF -> TVD=0)
// ============================================================================
void test_cpu_micro_skip_policy() {
    const int32_t ids[8]    = {10, 20, 30, 40, 50, 60, 70, 80};
    const float   wts[8]    = {0.35f, 0.25f, 0.15f, 0.10f, 0.06f, 0.04f, 0.03f, 0.02f};
    const uint8_t is_hot[8] = {1, 1, 1, 0, 0, 1, 0, 0};
    uint8_t mask[8]{};

    MicroSkipPolicy pol_off;
    CHECK_TRUE(!pol_off.config().enabled, "MICRO skip must default OFF");
    CHECK_TRUE(pol_off.evaluate(0, ids, wts, is_hot, 8, mask) == 0, "default OFF skips 0");
    for (int k = 0; k < 8; ++k) CHECK_TRUE(mask[k] == 1u, "all active when OFF");

    MicroSkipConfig cfg{};
    cfg.enabled          = true;
    cfg.min_weight_ratio = 0.20f;
    cfg.min_keep_k       = 4;
    cfg.cold_only        = true;
    MicroSkipPolicy pol_on(cfg);
    CHECK_TRUE(pol_on.evaluate(0, ids, wts, is_hot, 8, mask) == 3, "skip exactly 3 cold tail experts");
    CHECK_TRUE(mask[5] == 1 && mask[4] == 0 && mask[6] == 0 && mask[7] == 0, "cold_only preserved hot idx 5");

    MicroSkipConfig cfg_pred{};
    cfg_pred.enabled        = true;
    cfg_pred.max_pred_error = 0.05f;
    cfg_pred.min_keep_k     = 5;
    cfg_pred.cold_only      = true;
    MicroSkipPolicy pol_pred(cfg_pred, [](int /*l*/, int expert_id, float /*w*/, bool /*hot*/) -> float {
        return (expert_id >= 70) ? 0.01f : 0.20f;
    });
    CHECK_TRUE(pol_pred.evaluate(0, ids, wts, is_hot, 8, mask) == 2 && mask[6] == 0 && mask[7] == 0 && mask[4] == 1,
               "predictor callback skips only low-error cold experts");

    std::printf("[PASS] CPU-3: Opt-in MICRO predictive skip hook (default OFF=TVD0 + cold_only + predictor)\n");
}

// ============================================================================
// CPU Test 4: Tier-2 Win32 Direct IOCP NVMe Pack + Exhaustive Header Negative Tests
// ============================================================================
void test_cpu_tier2_nvme_iocp() {
    TieredMoeShape shape{};
    shape.num_layers  = 1;
    shape.num_experts = 8;
    shape.top_k       = 4;
    shape.hidden_dim  = 1024;
    shape.inter_dim   = 512;
    shape.act         = MoeActivationKind::SWIGLU;
    const ExpertSlotLayout layout = ExpertSlotLayout::compute(shape);

    const auto tmp_path = unique_temp_opme_path("t2_nvme");
    std::vector<std::vector<uint8_t>> expected(static_cast<size_t>(shape.num_experts));
    for (int e = 0; e < shape.num_experts; ++e) {
        expected[static_cast<size_t>(e)].resize(static_cast<size_t>(layout.slab_bytes));
        fill_deterministic_mxfp4_slab(shape, layout, 0, e, expected[static_cast<size_t>(e)].data());
    }

    CHECK_TRUE(Tier2NvmeExpertStore::write_pack_file(
        tmp_path, shape, layout,
        [&](int /*layer*/, int e, uint8_t* dst) {
            std::memcpy(dst, expected[static_cast<size_t>(e)].data(), static_cast<size_t>(layout.slab_bytes));
        }), "write OPMEv001 pack file");

    Tier2NvmeExpertStore store;
    CHECK_TRUE(store.open(tmp_path), "open OPMEv001 pack file");
    CHECK_TRUE(store.matches_shape(shape, layout), "matches_shape exact");

    Tier1HostExpertStore t1;
    CHECK_TRUE(t1.allocate(shape, layout, 4, false), "alloc Tier1 for NVMe test");
    const int pick[4] = {7, 2, 5, 0};
    Tier2NvmeReadReq reqs[4]{};
    for (int i = 0; i < 4; ++i) {
        reqs[i].layer     = 0;
        reqs[i].expert_id = pick[i];
        reqs[i].dst_4k    = t1.bind_or_alloc_slot(0, pick[i]);
    }
    Tier2NvmeStats stats{};
    CHECK_TRUE(store.read_experts_batch(reqs, 4, /*queue_depth=*/4, &stats), "IOCP batch read");
    CHECK_TRUE(stats.reads_completed == 4 && stats.bytes_read == 4ULL * layout.slab_bytes, "exact bytes read");
    for (int i = 0; i < 4; ++i) {
        CHECK_TRUE(std::memcmp(t1.expert_ptr(0, pick[i]), expected[static_cast<size_t>(pick[i])].data(),
                               static_cast<size_t>(layout.slab_bytes)) == 0,
                   "Tier-2 NVMe IOCP read must be bit-exact");
    }
    store.close();

    // Helper to write a crafted header with valid CRC to test semantic header rejections!
    auto write_crafted_hdr = [&](const std::filesystem::path& p, OpMePackHeader h, size_t extra_bytes) {
        h.header_crc_fnv1a = optc::fnv1a_64(&h, offsetof(OpMePackHeader, header_crc_fnv1a));
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        std::vector<uint8_t> page(4096ULL, 0u);
        std::memcpy(page.data(), &h, sizeof(h));
        ofs.write(reinterpret_cast<const char*>(page.data()), static_cast<std::streamsize>(page.size()));
        if (extra_bytes > 0) {
            std::vector<uint8_t> pad(extra_bytes, 0u);
            ofs.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(pad.size()));
        }
    };

    OpMePackHeader good_hdr{};
    {
        std::ifstream ifs(tmp_path, std::ios::binary);
        ifs.read(reinterpret_cast<char*>(&good_hdr), sizeof(good_hdr));
    }

    const auto bad_path = unique_temp_opme_path("t2_bad");
    // Neg 1: corrupt CRC
    {
        std::fstream fs(tmp_path, std::ios::binary | std::ios::in | std::ios::out);
        fs.seekp(16);
        char bad = 0x5A;
        fs.write(&bad, 1);
    }
    CHECK_TRUE(!store.open(tmp_path), "corrupt CRC must be rejected");
    // Neg 2: data_offset == 0 (valid CRC)
    {
        OpMePackHeader h = good_hdr;
        h.data_offset = 0;
        write_crafted_hdr(bad_path, h, static_cast<size_t>(layout.slab_bytes * 8ULL));
        CHECK_TRUE(!store.open(bad_path), "data_offset=0 must be rejected");
    }
    // Neg 3: mismatched slab_bytes (valid CRC)
    {
        OpMePackHeader h = good_hdr;
        h.slab_bytes += 4096ULL;
        write_crafted_hdr(bad_path, h, static_cast<size_t>(h.slab_bytes * 8ULL));
        CHECK_TRUE(!store.open(bad_path), "mismatched slab_bytes must be rejected");
    }
    // Neg 4: uint64_t overflow in data_offset + total_slabs * slab_bytes (valid CRC)
    {
        OpMePackHeader h = good_hdr;
        h.data_offset = (std::numeric_limits<uint64_t>::max)() & ~4095ULL;
        write_crafted_hdr(bad_path, h, 4096ULL);
        CHECK_TRUE(!store.open(bad_path), "data_offset overflow must be rejected");
    }
    // Neg 5: truncated file (valid CRC, too short for total_slabs * slab_bytes)
    {
        write_crafted_hdr(bad_path, good_hdr, 4096ULL);
        CHECK_TRUE(!store.open(bad_path), "truncated OPMEv001 file must be rejected");
    }

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    std::filesystem::remove(bad_path, ec);

    const double gbps = (stats.total_read_ms > 0.0)
        ? (static_cast<double>(stats.bytes_read) / (stats.total_read_ms * 1e6))
        : 0.0;
    std::printf("[PASS] CPU-4: Tier-2 NVMe OPMEv001 IOCP bit-exact + 5 negative header rejections "
                "(direct_iocp=%s, %.2f MiB in %.3f ms = %.2f GB/s)\n",
                stats.direct_iocp ? "YES" : "NO",
                static_cast<double>(stats.bytes_read) / (1024.0 * 1024.0),
                stats.total_read_ms, gbps);
}

// ============================================================================
// CPU Test 5: AVX2+FMA vs Scalar Parity (incl. UE8M0=0x00/0xFF) + L3-Cold BW Probe
// ============================================================================
void test_cpu_avx2_parity_and_bw(int num_threads) {
    for (int act_i = 0; act_i < 2; ++act_i) {
        TieredMoeShape shape{};
        shape.num_layers  = 1;
        shape.num_experts = 4;
        shape.top_k       = 4;
        shape.hidden_dim  = 512;
        shape.inter_dim   = 256;
        shape.act         = (act_i == 0) ? MoeActivationKind::SWIGLU : MoeActivationKind::CLAMPED_RELU_SQ;
        const ExpertSlotLayout layout = ExpertSlotLayout::compute(shape);

        Tier1HostExpertStore t1;
        CHECK_TRUE(t1.allocate(shape, layout, 4, false), "alloc t1 parity");
        const uint8_t* slabs[4]{};
        for (int e = 0; e < 4; ++e) {
            uint8_t* p = t1.bind_or_alloc_slot(0, e);
            fill_deterministic_mxfp4_slab(shape, layout, 0, e, p);
            if (e == 3) {
                // Inject UE8M0 edge values: 0x00 (subnormal 2^-127) and 0xFF (NaN-safe skip -> 0.0f)
                p[layout.up_sc_off + 0]   = 0x00u;
                p[layout.up_sc_off + 1]   = 0xFFu;
                p[layout.down_sc_off + 0] = 0x00u;
                p[layout.down_sc_off + 1] = 0xFFu;
            }
            slabs[e] = p;
        }

        const int T = 4;
        std::vector<uint16_t> x_u16;
        std::vector<float> x_f32;
        fill_deterministic_bf16_x(x_u16, x_f32, T, shape.hidden_dim, 0x12345678ULL + act_i);

        CpuColdMxfp4Executor exec(num_threads, true);
        std::vector<float> mid(static_cast<size_t>(4 * T * shape.inter_dim));
        std::vector<float> y_avx2(static_cast<size_t>(4 * T * shape.hidden_dim));
        std::vector<float> y_scal(static_cast<size_t>(4 * T * shape.hidden_dim));

        exec.run_experts_batch(shape, layout, slabs, 4, x_f32.data(), T, mid.data(), y_avx2.data(), false);
        exec.run_experts_batch(shape, layout, slabs, 4, x_f32.data(), T, mid.data(), y_scal.data(), true);

        for (float v : y_avx2) CHECK_TRUE(std::isfinite(v), "AVX2 output must stay finite on UE8M0=0x00/0xFF");
        const DiffMetrics dm = compare_vectors(y_avx2, y_scal);
        CHECK_TRUE(dm.max_abs_diff < 2e-5f && dm.cosine > 0.9999999f,
                   "CPU AVX2+FMA vs Scalar parity failed");
    }

    // L3-Cold CPU-Cold DDR5 throughput probe rotating across 16 experts (>102 MiB > 36 MiB L3!)
    TieredMoeShape bench_s{};
    bench_s.num_layers  = 1;
    bench_s.num_experts = 16;
    bench_s.top_k       = 8;
    bench_s.hidden_dim  = 4096;
    bench_s.inter_dim   = 1024;
    bench_s.act         = MoeActivationKind::SWIGLU;
    const ExpertSlotLayout bench_l = ExpertSlotLayout::compute(bench_s);

    Tier1HostExpertStore t1;
    CHECK_TRUE(t1.allocate(bench_s, bench_l, 16, false), "alloc t1 l3-cold bw");
    for (int e = 0; e < 16; ++e) {
        uint8_t* p = t1.bind_or_alloc_slot(0, e);
        fill_deterministic_mxfp4_slab(bench_s, bench_l, 0, e, p);
    }
    std::vector<uint16_t> x_u16;
    std::vector<float> x_f32;
    fill_deterministic_bf16_x(x_u16, x_f32, 1, bench_s.hidden_dim, 0xCAFEBABEULL);

    CpuColdMxfp4Executor exec(num_threads, true);
    std::vector<float> mid(8ULL * bench_s.inter_dim);
    std::vector<float> y_out(8ULL * bench_s.hidden_dim);

    std::printf("[PASS] CPU-5: AVX2+FMA vs Scalar parity (SwiGLU + ClampedReluSq + UE8M0=0x00/0xFF, avx2=%s, threads=%d)\n",
                exec.using_avx2() ? "ON" : "OFF", exec.num_threads());

    for (int kc : {1, 2, 4}) {
        const uint8_t* slabs[4]{};
        for (int w = 0; w < 4; ++w) {
            for (int c = 0; c < kc; ++c) slabs[c] = t1.expert_ptr(0, (w * kc + c) % 16);
            exec.run_experts_batch(bench_s, bench_l, slabs, kc, x_f32.data(), 1, mid.data(), y_out.data());
        }
        std::vector<double> samples;
        samples.reserve(16);
        for (int it = 0; it < 16; ++it) {
            for (int c = 0; c < kc; ++c) slabs[c] = t1.expert_ptr(0, (it * kc + c) % 16);
            const auto t0 = std::chrono::steady_clock::now();
            exec.run_experts_batch(bench_s, bench_l, slabs, kc, x_f32.data(), 1, mid.data(), y_out.data());
            const auto t1_now = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(t1_now - t0).count() * 1000.0);
        }
        const LatencyStats ls = summarize_samples(samples);
        const double bytes = static_cast<double>(kc) * static_cast<double>(bench_l.slab_bytes);
        const double gbps  = (ls.med > 0.0) ? (bytes / (ls.med * 1e3)) : 0.0;
        std::printf("       CPU-Cold AVX2 L3-cold (>102 MiB rot, H=4096, I=1024): k_cold=%d -> med %.1f us / p95 %.1f us (%.2f GB/s)\n",
                    kc, ls.med, ls.p95, gbps);
    }
}

struct ScopedEnvGuard {
    std::string name;
    std::string prev;
    bool had_prev = false;
    ScopedEnvGuard(const char* n, const char* val) : name(n) {
        if (const char* p = std::getenv(n)) {
            had_prev = true;
            prev = p;
        }
        set_val(val);
    }
    ~ScopedEnvGuard() {
        if (had_prev) set_val(prev.c_str());
        else set_val(nullptr);
    }
    void set_val(const char* v) {
#ifdef _WIN32
        _putenv_s(name.c_str(), v ? v : "");
#else
        if (v) setenv(name.c_str(), v, 1);
        else unsetenv(name.c_str());
#endif
    }
};

// ============================================================================
// GPU Test 6: Comprehensive Parity (0-ULP PCIe, D2H & Host-X CPU-AVX2, ACT_MODE=1,
//             layer>0, UE8M0=0x00/0xFF, sync_end=false), Swap Stress, 3-Tier, 0 B Leak
// ============================================================================
void test_gpu_parity_swap_and_leak(int num_threads) {
    // 2-layer pool to explicitly exercise `layer > 0` (`layer == 1`)!
    TieredMoeShape shape{};
    shape.num_layers  = 2;
    shape.num_experts = 32;
    shape.top_k       = 8;
    shape.hidden_dim  = 1024;
    shape.inter_dim   = 512;
    shape.act         = MoeActivationKind::SWIGLU;
    const ExpertSlotLayout layout = ExpertSlotLayout::compute(shape);

    Tier1HostExpertStore tier1;
    CHECK_TRUE(tier1.allocate(shape, layout, shape.num_layers * shape.num_experts, true), "Tier1 pinned alloc");
    for (int l = 0; l < shape.num_layers; ++l) {
        for (int e = 0; e < shape.num_experts; ++e) {
            uint8_t* p = tier1.bind_or_alloc_slot(l, e);
            fill_deterministic_mxfp4_slab(shape, layout, l, e, p);
            if (e == 20) {
                // Inject UE8M0=0x00 (subnormal) and 0xFF (NaN-safe skip) on GPU + CPU!
                p[layout.up_sc_off + 0]   = 0x00u;
                p[layout.up_sc_off + 1]   = 0xFFu;
                p[layout.down_sc_off + 0] = 0x00u;
                p[layout.down_sc_off + 1] = 0xFFu;
            }
        }
    }

    Tier0VramExpertPool ref_pool;
    CHECK_TRUE(ref_pool.allocate(shape, layout, shape.num_experts, 0, true), "ref_pool alloc");
    Tier0VramExpertPool test_pool;
    CHECK_TRUE(test_pool.allocate(shape, layout, 16, 8, true), "test_pool alloc");
    for (int l = 0; l < shape.num_layers; ++l) {
        for (int e = 0; e < shape.num_experts; ++e) {
            CHECK_TRUE(ref_pool.preload_expert_sync(l, e, e, tier1.expert_ptr(l, e)), "ref preload");
        }
        for (int s = 0; s < 16; ++s) {
            CHECK_TRUE(test_pool.preload_expert_sync(l, s, s, tier1.expert_ptr(l, s)), "test preload");
        }
    }
    // Negative test: GPU preload with nullptr host_slab must fail cleanly without corrupting slot!
    CHECK_TRUE(!test_pool.preload_expert_sync(1, 25, 0, nullptr), "null host_slab preload must fail");
    CHECK_TRUE(test_pool.lookup_hot_slot(1, 0) == 0, "failed preload must keep existing slot 0 mapping");

    TieredMoeLayerRunner runner;
    CHECK_TRUE(runner.allocate(shape, 8), "runner alloc");
    CpuColdMxfp4Executor cpu_exec(num_threads, true);

    cudaStream_t st_comp = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st_comp, cudaStreamNonBlocking));

    const int T = 4;
    std::vector<uint16_t> x_u16;
    std::vector<float> x_f32;
    fill_deterministic_bf16_x(x_u16, x_f32, T, shape.hidden_dim, 0xDEADBEEFULL);

    __nv_bfloat16* d_X = nullptr;
    float* d_Y_ref = nullptr;
    float* d_Y_got = nullptr;
    CHECK_CUDA(cudaMalloc(&d_X, x_u16.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y_ref, static_cast<size_t>(T * shape.hidden_dim) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Y_got, static_cast<size_t>(T * shape.hidden_dim) * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_X, x_u16.data(), x_u16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    std::vector<float> h_ref(static_cast<size_t>(T * shape.hidden_dim));
    std::vector<float> h_got(static_cast<size_t>(T * shape.hidden_dim));

    const int hot_counts[5] = {0, 4, 6, 7, 8};
    const float wts[8]      = {0.22f, 0.18f, 0.15f, 0.13f, 0.11f, 0.09f, 0.07f, 0.05f};

    // Test BOTH layer=0 and layer=1 (exercises layer > 0 offsets!)
    for (int test_layer : {0, 1}) {
        for (int hc : hot_counts) {
            int32_t ids[8]{};
            for (int k = 0; k < 8; ++k) {
                ids[k] = (k < hc) ? (k * 2) : (16 + (k - hc) * 2); // includes expert 20 (UE8M0=0x00/0xFF) when cold!
            }

            TieredMoeDispatchParams dp{};
            dp.layer       = test_layer;
            dp.d_X         = d_X;
            dp.h_x_f32_opt = x_f32.data();
            dp.T           = T;
            dp.topk_ids    = ids;
            dp.topk_wts    = wts;
            dp.strategy    = ColdExecutionStrategy::PCIE_ASYNC_STREAM;
            dp.d_Y_out_f32 = d_Y_ref;
            dp.st_compute  = st_comp;

            CHECK_TRUE(runner.dispatch_layer(dp, ref_pool, tier1, cpu_exec), "ref dispatch");
            CHECK_CUDA(cudaMemcpy(h_ref.data(), d_Y_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (float v : h_ref) CHECK_TRUE(std::isfinite(v), "GPU ref finite on UE8M0=0x00/0xFF");

            // (a) PCIE_ASYNC_STREAM -> strict 0-ULP FP32 & BF16!
            dp.d_Y_out_f32 = d_Y_got;
            dp.strategy    = ColdExecutionStrategy::PCIE_ASYNC_STREAM;
            CHECK_TRUE(runner.dispatch_layer(dp, test_pool, tier1, cpu_exec), "pcie dispatch");
            CHECK_CUDA(cudaMemcpy(h_got.data(), d_Y_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const DiffMetrics dm_pcie = compare_vectors(h_ref, h_got);
            CHECK_TRUE(dm_pcie.exact_f32_diffs == 0 && dm_pcie.exact_bf16_diffs == 0,
                       "GPU-Hot + PCIe-Cold MUST be 0-ULP bit-exact vs All-VRAM Reference!");

            // (b) CPU_SIMULTANEOUS_AVX2 with REAL GPU D2H (`h_x_f32_opt == nullptr`)!
            dp.strategy    = ColdExecutionStrategy::CPU_SIMULTANEOUS_AVX2;
            dp.h_x_f32_opt = nullptr;
            CHECK_TRUE(runner.dispatch_layer(dp, test_pool, tier1, cpu_exec), "cpu d2h dispatch");
            CHECK_CUDA(cudaMemcpy(h_got.data(), d_Y_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const DiffMetrics dm_cpu_d2h = compare_vectors(h_ref, h_got);
            CHECK_TRUE(dm_cpu_d2h.cosine >= 0.9999999f && dm_cpu_d2h.max_abs_diff < 5e-5f,
                       "GPU-Hot + CPU-Cold AVX2 (real D2H h_x_f32_opt=nullptr) parity failed!");

            // (c) HYBRID_SPLIT with sync_end=false back-to-back async pipeline!
            dp.strategy    = ColdExecutionStrategy::HYBRID_SPLIT;
            dp.h_x_f32_opt = x_f32.data();
            dp.sync_end    = false;
            CHECK_TRUE(runner.dispatch_layer(dp, test_pool, tier1, cpu_exec), "hybrid async dispatch 1");
            dp.sync_end    = true;
            CHECK_TRUE(runner.dispatch_layer(dp, test_pool, tier1, cpu_exec), "hybrid async dispatch 2");
            CHECK_CUDA(cudaMemcpy(h_got.data(), d_Y_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const DiffMetrics dm_hyb = compare_vectors(h_ref, h_got);
            CHECK_TRUE(dm_hyb.cosine >= 0.9999999f && dm_hyb.max_abs_diff < 5e-5f,
                       "GPU-Hot + Hybrid-Split (sync_end=false->true) parity failed!");
        }
    }
    CHECK_TRUE(tier1.pinned_slot_total() == 0, "all Tier-1 pins released after parity matrix");
    std::printf("[PASS] GPU-6a: Parity Matrix across layer={0,1}, hot_hit={0%%..100%%}, UE8M0=0x00/0xFF, "
                "real D2H (h_x_f32_opt=nullptr), & sync_end=false pipeline (PCIe=0 F32 bit diffs, CPU/Hybrid cos>=0.9999999)\n");

    // 6b) ACT_MODE=1 (Clamped-ReLU^2) GPU parity (both PCIe 0-ULP and CPU-AVX2)
    {
        TieredMoeShape rshape = shape;
        rshape.num_layers = 1;
        rshape.act        = MoeActivationKind::CLAMPED_RELU_SQ;
        const ExpertSlotLayout rlay = ExpertSlotLayout::compute(rshape);
        Tier1HostExpertStore rt1;
        CHECK_TRUE(rt1.allocate(rshape, rlay, rshape.num_experts, true), "relu t1 alloc");
        for (int e = 0; e < rshape.num_experts; ++e) {
            fill_deterministic_mxfp4_slab(rshape, rlay, 0, e, rt1.bind_or_alloc_slot(0, e));
        }
        Tier0VramExpertPool rref, rtest;
        CHECK_TRUE(rref.allocate(rshape, rlay, rshape.num_experts, 0, true), "relu ref alloc");
        CHECK_TRUE(rtest.allocate(rshape, rlay, 16, 8, true), "relu test alloc");
        for (int e = 0; e < rshape.num_experts; ++e) CHECK_TRUE(rref.preload_expert_sync(0, e, e, rt1.expert_ptr(0, e)), "rref");
        for (int s = 0; s < 16; ++s) CHECK_TRUE(rtest.preload_expert_sync(0, s, s, rt1.expert_ptr(0, s)), "rtest");
        TieredMoeLayerRunner rrun;
        CHECK_TRUE(rrun.allocate(rshape, 4), "relu runner alloc");
        const int32_t rids[8] = {0, 2, 4, 6, 18, 20, 22, 24};
        TieredMoeDispatchParams rdp{};
        rdp.layer = 0; rdp.d_X = d_X; rdp.h_x_f32_opt = nullptr; rdp.T = 2;
        rdp.topk_ids = rids; rdp.topk_wts = wts; rdp.st_compute = st_comp;
        rdp.strategy = ColdExecutionStrategy::PCIE_ASYNC_STREAM; rdp.d_Y_out_f32 = d_Y_ref;
        CHECK_TRUE(rrun.dispatch_layer(rdp, rref, rt1, cpu_exec), "relu ref");
        std::vector<float> rr_ref(2ULL * rshape.hidden_dim), rr_got(2ULL * rshape.hidden_dim);
        CHECK_CUDA(cudaMemcpy(rr_ref.data(), d_Y_ref, rr_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

        rdp.d_Y_out_f32 = d_Y_got;
        CHECK_TRUE(rrun.dispatch_layer(rdp, rtest, rt1, cpu_exec), "relu pcie");
        CHECK_CUDA(cudaMemcpy(rr_got.data(), d_Y_got, rr_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_TRUE(compare_vectors(rr_ref, rr_got).exact_f32_diffs == 0, "ClampedReluSq PCIe must be 0-ULP");

        rdp.strategy = ColdExecutionStrategy::CPU_SIMULTANEOUS_AVX2;
        CHECK_TRUE(rrun.dispatch_layer(rdp, rtest, rt1, cpu_exec), "relu cpu");
        CHECK_CUDA(cudaMemcpy(rr_got.data(), d_Y_got, rr_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const DiffMetrics rdm = compare_vectors(rr_ref, rr_got);
        CHECK_TRUE(rdm.cosine >= 0.9999999f && rdm.max_abs_diff < 5e-5f, "ClampedReluSq CPU-AVX2 parity failed");
        std::printf("[PASS] GPU-6b: ACT_MODE=1 (Clamped-ReLU^2) GPU parity PASS (PCIe=0 F32 bit diffs, CPU-AVX2 cos=%.7f)\n",
                    rdm.cosine);
    }

    // 6c) Dynamic Verify-Time Async Swap Race-Freedom Stress Test (120 steps with live st_swap H2D!)
    test_pool.reset_conversation(false);
    uint64_t rng = 0x7777111199993333ULL;
    uint64_t total_swaps_committed = 0;
    for (int step = 0; step < 120; ++step) {
        const int topic_base = ((step / 40) * 10) % 24;
        int32_t ids[8]{};
        for (int k = 0; k < 8; ++k) {
            ids[k] = (topic_base + k + static_cast<int>(splitmix64(rng) % 3)) % shape.num_experts;
            for (int j = 0; j < k; ++j) {
                if (ids[j] == ids[k]) { ids[k] = (ids[k] + 1) % shape.num_experts; j = -1; }
            }
        }
        TieredMoeDispatchParams sp{};
        sp.layer = 0; sp.d_X = d_X; sp.h_x_f32_opt = x_f32.data(); sp.T = 1;
        sp.topk_ids = ids; sp.topk_wts = wts; sp.st_compute = st_comp;
        sp.strategy = ColdExecutionStrategy::PCIE_ASYNC_STREAM; sp.d_Y_out_f32 = d_Y_ref;
        CHECK_TRUE(runner.dispatch_layer(sp, ref_pool, tier1, cpu_exec), "stress ref");
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_Y_ref, static_cast<size_t>(shape.hidden_dim) * sizeof(float),
                              cudaMemcpyDeviceToHost));

        TieredMoeStepStats st{};
        sp.d_Y_out_f32        = d_Y_got;
        sp.enable_async_swap  = true;
        sp.max_swaps_per_step = 2;
        sp.out_stats          = &st;
        CHECK_TRUE(runner.dispatch_layer(sp, test_pool, tier1, cpu_exec), "stress swap");
        CHECK_CUDA(cudaMemcpy(h_got.data(), d_Y_got, static_cast<size_t>(shape.hidden_dim) * sizeof(float),
                              cudaMemcpyDeviceToHost));

        std::vector<float> r1(h_ref.begin(), h_ref.begin() + shape.hidden_dim);
        std::vector<float> g1(h_got.begin(), h_got.begin() + shape.hidden_dim);
        const DiffMetrics dm = compare_vectors(r1, g1);
        CHECK_TRUE(dm.exact_f32_diffs == 0 && dm.exact_bf16_diffs == 0,
                   "Verify-time async swap MUST produce 0-ULP bit-exact output (zero data race)!");
        total_swaps_committed += static_cast<uint64_t>(st.swaps_done);
    }
    total_swaps_committed += static_cast<uint64_t>(test_pool.flush_swaps());
    CHECK_TRUE(total_swaps_committed >= 8 && tier1.pinned_slot_total() == 0,
               "stress test must commit real swaps & release all Tier-1 pins");
    std::printf("[PASS] GPU-6c: Verify-time async swap race-freedom stress (120 steps, %llu live swaps committed, 0 F32 bit diffs!)\n",
                static_cast<unsigned long long>(total_swaps_committed));

    // 6d) End-to-End 3-Tier NVMe (Tier 2) -> Pinned RAM (Tier 1) -> GPU (Tier 0) Promotion Parity
    {
        const auto tmp_pack = unique_temp_opme_path("e2e_3tier");
        CHECK_TRUE(Tier2NvmeExpertStore::write_pack_file(
            tmp_pack, shape, layout,
            [&](int layer, int e, uint8_t* dst) {
                std::memcpy(dst, tier1.expert_ptr(layer, e), static_cast<size_t>(layout.slab_bytes));
            }), "write e2e 3-tier pack");
        Tier2NvmeExpertStore tier2;
        CHECK_TRUE(tier2.open(tmp_pack), "open e2e 3-tier pack");

        Tier1HostExpertStore small_t1;
        CHECK_TRUE(small_t1.allocate(shape, layout, /*capacity_slots=*/8, true), "small_t1 alloc");
        Tier0VramExpertPool small_t0;
        CHECK_TRUE(small_t0.allocate(shape, layout, /*slots_per_layer=*/4, /*cold_scratch=*/4, true), "small_t0 alloc");
        for (int s = 0; s < 4; ++s) {
            CHECK_TRUE(small_t0.preload_expert_sync(1, s, s, tier1.expert_ptr(1, s)), "small_t0 preload");
        }
        int32_t ids[8] = {0, 1, 2, 3, 20, 21, 22, 23};
        TieredMoeDispatchParams tp{};
        tp.layer = 1; tp.d_X = d_X; tp.h_x_f32_opt = x_f32.data(); tp.T = 1;
        tp.topk_ids = ids; tp.topk_wts = wts; tp.st_compute = st_comp;
        tp.strategy = ColdExecutionStrategy::PCIE_ASYNC_STREAM; tp.d_Y_out_f32 = d_Y_ref;
        CHECK_TRUE(runner.dispatch_layer(tp, ref_pool, tier1, cpu_exec), "3tier ref");
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_Y_ref, static_cast<size_t>(shape.hidden_dim) * sizeof(float),
                              cudaMemcpyDeviceToHost));

        TieredMoeStepStats st3{};
        tp.d_Y_out_f32 = d_Y_got;
        tp.tier2_opt   = &tier2;
        tp.out_stats   = &st3;
        CHECK_TRUE(runner.dispatch_layer(tp, small_t0, small_t1, cpu_exec), "3tier dispatch");
        CHECK_CUDA(cudaMemcpy(h_got.data(), d_Y_got, static_cast<size_t>(shape.hidden_dim) * sizeof(float),
                              cudaMemcpyDeviceToHost));
        CHECK_TRUE(st3.hot_count == 4 && st3.nvme_faults == 4 && small_t1.pinned_slot_total() == 0,
                   "must serve 4 hot + 4 NVMe Tier-2 faults and release all pins");
        std::vector<float> r1(h_ref.begin(), h_ref.begin() + shape.hidden_dim);
        std::vector<float> g1(h_got.begin(), h_got.begin() + shape.hidden_dim);
        CHECK_TRUE(compare_vectors(r1, g1).exact_f32_diffs == 0, "3-tier NVMe->RAM->GPU must be 0-ULP bit-exact!");

        tier2.close();
        std::error_code ec;
        std::filesystem::remove(tmp_pack, ec);
        std::printf("[PASS] GPU-6d: 3-Tier NVMe IOCP -> Pinned RAM -> GPU (layer=1) 0-ULP exact (4 hot + 4 NVMe faults)\n");
    }

    // 6d2) Chunked Pinned Tier-1 (Partial Pin + Pageable Overflow) + 100+ Forced 2-Tier Lossless
    //      VRAM<->RAM Bidirectional Zipf Swaps (ZERO NVMe reads, 0-ULP bit-exact vs All-VRAM!)
    {
        TieredMoeShape sh2 = shape;
        sh2.num_layers  = 1;
        sh2.num_experts = 32;
        const ExpertSlotLayout lay2 = ExpertSlotLayout::compute(sh2);
        const int kVram2 = 8;
        const int kRam2  = 24; // Exact cold_needed: NO hot mirroring, NO Tier-2 NVMe!

        // Force multi-chunk (3 slabs/chunk -> 8 chunks) with pinned budget = 5 chunks (15 pinned + 9 pageable)!
        const size_t chunk_b  = static_cast<size_t>(lay2.slab_bytes) * 3ULL;
        const int64_t pin_cap = static_cast<int64_t>(chunk_b * 5ULL);
        Tier1HostExpertStore t1_chunked;
        CHECK_TRUE(t1_chunked.allocate(sh2, lay2, kRam2, /*use_cuda_pinned=*/true, chunk_b, pin_cap),
                   "chunked partial-pinned Tier1 alloc");
        CHECK_TRUE(t1_chunked.is_chunked_mode() && t1_chunked.num_chunks() == 8 &&
                   t1_chunked.slabs_per_chunk() == 3 && t1_chunked.cuda_pinned_slots() == 15 &&
                   t1_chunked.cuda_pinned_bytes() == static_cast<size_t>(pin_cap) &&
                   t1_chunked.is_cuda_pinned() && !t1_chunked.is_fully_pinned(),
                   "chunked partial-pinned geometry/budget accounting mismatch");
        for (int s = 0; s < kRam2; ++s) {
            CHECK_TRUE((reinterpret_cast<uintptr_t>(t1_chunked.slab_ptr(s)) & 4095ULL) == 0ULL,
                       "chunked GPU slab_ptr 4 KiB aligned");
            CHECK_TRUE(t1_chunked.is_slot_cuda_pinned(s) == (s < 15),
                       "first 15 slots must be CUDA-pinned and tail 9 pageable");
        }

        Tier0VramExpertPool t0_2tier;
        CHECK_TRUE(t0_2tier.allocate(sh2, lay2, kVram2, /*cold_scratch=*/8, true), "2-tier t0 alloc");
        for (int e = 0; e < kVram2; ++e) {
            CHECK_TRUE(t0_2tier.preload_expert_sync(0, e, e, tier1.expert_ptr(0, e)), "2-tier hot preload");
        }
        for (int e = kVram2; e < sh2.num_experts; ++e) {
            uint8_t* dst = t1_chunked.bind_or_alloc_slot(0, e);
            CHECK_TRUE(dst != nullptr, "2-tier cold bind");
            std::memcpy(dst, tier1.expert_ptr(0, e), static_cast<size_t>(lay2.slab_bytes));
        }

        // Drive drifting hot topics across 640 steps -> forces >= 100 lossless bidirectional swaps with tier2_opt == nullptr!
        for (int step = 0; step < 640; ++step) {
            const int topic = (kVram2 + (step / 16) * 8) % sh2.num_experts;
            int32_t ids[8]{};
            for (int k = 0; k < 8; ++k) ids[k] = (topic + k) % sh2.num_experts;

            TieredMoeDispatchParams sp{};
            sp.layer = 0; sp.d_X = d_X; sp.h_x_f32_opt = x_f32.data(); sp.T = 1;
            sp.topk_ids = ids; sp.topk_wts = wts; sp.st_compute = st_comp;
            sp.strategy = ColdExecutionStrategy::PCIE_ASYNC_STREAM; sp.d_Y_out_f32 = d_Y_ref;
            CHECK_TRUE(runner.dispatch_layer(sp, ref_pool, tier1, cpu_exec), "2tier ref");
            CHECK_CUDA(cudaMemcpy(h_ref.data(), d_Y_ref, static_cast<size_t>(sh2.hidden_dim) * sizeof(float),
                                  cudaMemcpyDeviceToHost));

            TieredMoeStepStats st2{};
            sp.d_Y_out_f32        = d_Y_got;
            sp.tier2_opt          = nullptr; // STRICT 0 NVMe BACKING!
            sp.enable_async_swap  = true;
            sp.max_swaps_per_step = 2;
            sp.sync_end           = true;
            sp.out_stats          = &st2;
            CHECK_TRUE(runner.dispatch_layer(sp, t0_2tier, t1_chunked, cpu_exec), "2tier bidir dispatch");
            CHECK_CUDA(cudaMemcpy(h_got.data(), d_Y_got, static_cast<size_t>(sh2.hidden_dim) * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            CHECK_TRUE(st2.nvme_faults == 0, "2-tier lossless swap must have 0 NVMe faults");

            std::vector<float> r1(h_ref.begin(), h_ref.begin() + sh2.hidden_dim);
            std::vector<float> g1(h_got.begin(), h_got.begin() + sh2.hidden_dim);
            const DiffMetrics dm = compare_vectors(r1, g1);
            CHECK_TRUE(dm.exact_f32_diffs == 0 && dm.exact_bf16_diffs == 0,
                       "2-tier lossless VRAM<->RAM Zipf swap MUST be 0-ULP bit-exact vs All-VRAM!");
        }
        t0_2tier.flush_swaps();
        CHECK_TRUE(t0_2tier.bidir_swaps_committed() >= 100ULL,
                   "2-tier stress must commit >= 100 lossless bidirectional swaps!");
        CHECK_TRUE(t1_chunked.pinned_slot_total() == 0, "all Tier-1 pins released after 100+ bidir swaps");

        // Verify exact partition invariant after 100+ live GPU swaps: every expert 0..31 in VRAM XOR RAM!
        for (int e = 0; e < sh2.num_experts; ++e) {
            const bool v = (t0_2tier.lookup_hot_slot(0, e) >= 0);
            const bool r = (t1_chunked.find_slot(0, e) >= 0);
            CHECK_TRUE(v != r, "after 100+ GPU bidir swaps, every expert must reside in VRAM XOR RAM!");
        }
        std::printf("[PASS] GPU-6d2: Chunked Pinned Tier-1 (15/24 pinned across 8 chunks) + %llu Lossless 2-Tier "
                    "VRAM<->RAM Zipf Swaps (0 NVMe reads, 0 F32 bit diffs!)\n",
                    static_cast<unsigned long long>(t0_2tier.bidir_swaps_committed()));
        t0_2tier.release();
        t1_chunked.release();
    }

    // 6d3) Lever #1a Round-Robin Multi-Layer Pinned Tier-1 + Lazy Warm-Victim Pin Migration +
    //      Lever #2 GPU Prefill Bulk Zipf Promotion (0-ULP bit-exact vs All-VRAM + =0 rollback!)
    {
        TieredMoeShape sh4 = shape;
        sh4.num_layers  = 4;
        sh4.num_experts = 16;
        const ExpertSlotLayout lay4 = ExpertSlotLayout::compute(sh4);
        const int kVram4 = 4;
        const int kRam4  = sh4.num_layers * (sh4.num_experts - kVram4); // 48 cold slots
        const size_t chunk4 = static_cast<size_t>(lay4.slab_bytes) * 6ULL; // 8 chunks
        const int64_t pin4  = static_cast<int64_t>(chunk4 * 6ULL);         // 36 pinned (75%) + 12 pageable (25%)

        // Verify OPTC_M5_ROUND_ROBIN_PIN=0 legacy linear cliff (layers 0..2 = 12 pinned, layer 3 = 0 pinned!)
        {
            ScopedEnvGuard g_rr0("OPTC_M5_ROUND_ROBIN_PIN", "0");
            Tier1HostExpertStore t1_leg;
            CHECK_TRUE(t1_leg.allocate(sh4, lay4, kRam4, true, chunk4, pin4), "rr0 t1 alloc");
            for (int l = 0; l < sh4.num_layers; ++l) {
                for (int e = kVram4; e < sh4.num_experts; ++e) {
                    CHECK_TRUE(t1_leg.bind_or_alloc_slot(l, e) != nullptr, "rr0 bind");
                }
            }
            CHECK_TRUE(t1_leg.layer_cuda_pinned_slots(0) == 12 && t1_leg.layer_cuda_pinned_slots(3) == 0,
                       "OPTC_M5_ROUND_ROBIN_PIN=0 rollback must reproduce legacy sequential pinning");
            t1_leg.release();
        }

        // Verify OPTC_M5_ROUND_ROBIN_PIN=1 even distribution (9 pinned + 3 pageable in EVERY layer!)
        ScopedEnvGuard g_rr1("OPTC_M5_ROUND_ROBIN_PIN", "1");
        Tier1HostExpertStore t1_rr;
        CHECK_TRUE(t1_rr.allocate(sh4, lay4, kRam4, true, chunk4, pin4), "rr1 t1 alloc");
        Tier0VramExpertPool t0_rr;
        CHECK_TRUE(t0_rr.allocate(sh4, lay4, kVram4, /*cold_scratch=*/8, true), "rr1 t0 alloc");
        Tier0VramExpertPool ref4;
        CHECK_TRUE(ref4.allocate(sh4, lay4, sh4.num_experts, 8, true), "ref4 alloc");

        std::vector<uint8_t> tmp_slab(static_cast<size_t>(lay4.slab_bytes));
        for (int l = 0; l < sh4.num_layers; ++l) {
            for (int e = 0; e < sh4.num_experts; ++e) {
                fill_deterministic_mxfp4_slab(sh4, lay4, l, e, tmp_slab.data());
                CHECK_TRUE(ref4.preload_expert_sync(l, e, e, tmp_slab.data()), "ref4 preload");
                if (e < kVram4) {
                    CHECK_TRUE(t0_rr.preload_expert_sync(l, e, e, tmp_slab.data()), "t0_rr preload");
                } else {
                    uint8_t* dst = t1_rr.bind_or_alloc_slot(l, e);
                    CHECK_TRUE(dst != nullptr, "t1_rr bind");
                    std::memcpy(dst, tmp_slab.data(), static_cast<size_t>(lay4.slab_bytes));
                }
            }
        }
        for (int l = 0; l < sh4.num_layers; ++l) {
            CHECK_TRUE(t1_rr.layer_cuda_pinned_slots(l) == 9,
                       "OPTC_M5_ROUND_ROBIN_PIN=1 must give every layer exactly 9/12 pinned slots");
        }

        // Find the 3 pageable cold experts in layer 3, heat them during simulated prefill, and bulk-promote!
        // Because they live in pageable RAM while layer 3 has 9 unhit pinned RAM experts, lazy migration
        // MUST move 3 coldest pinned experts to pageable RAM so the evicted VRAM victims land in PINNED RAM!
        std::vector<int32_t> l3_pageable;
        for (int e = kVram4; e < sh4.num_experts; ++e) {
            const int s = t1_rr.find_slot(3, e);
            if (s >= 0 && !t1_rr.is_slot_pinned(s)) l3_pageable.push_back(e);
        }
        CHECK_TRUE(l3_pageable.size() == 3, "layer 3 must have 3 pageable cold experts");
        for (int step = 0; step < 10; ++step) {
            t0_rr.tracker().record_access(3, l3_pageable.data(), static_cast<int>(l3_pageable.size()), nullptr);
        }
        // Also give VRAM experts 0..2 score=1.0 so they are strictly warmer than unhit pinned RAM experts (score=0.0)
        int32_t vram_warm[3] = {0, 1, 2};
        t0_rr.tracker().record_access(3, vram_warm, 3, nullptr);

        const int promoted = promote_prefill_hot_experts(sh4.num_layers, t0_rr, t1_rr, st_comp, 16);
        CHECK_TRUE(promoted == 3, "GPU prefill bulk promotion must promote all 3 hot pageable experts in layer 3");
        CHECK_TRUE(t0_rr.tier1_pin_migrations() >= 2ULL, "evicted warm VRAM victims must trigger lazy pinned migration");
        CHECK_TRUE(t1_rr.pinned_slot_total() == 0, "GPU prefill bulk promotion leaked Tier-1 pins");

        // Verify 0-ULP bit-exact GPU execution on layer 3 for BOTH promoted experts & evicted-to-RAM experts!
        int32_t check_ids[8] = {l3_pageable[0], l3_pageable[1], l3_pageable[2], 3, 0, 1, 2, 4};
        TieredMoeLayerRunner runner4;
        CHECK_TRUE(runner4.allocate(sh4, 1), "runner4 alloc");
        TieredMoeDispatchParams dp4{};
        dp4.layer = 3; dp4.d_X = d_X; dp4.h_x_f32_opt = x_f32.data(); dp4.T = 1;
        dp4.topk_ids = check_ids; dp4.topk_wts = wts; dp4.st_compute = st_comp;
        dp4.strategy = ColdExecutionStrategy::PCIE_ASYNC_STREAM;
        dp4.d_Y_out_f32 = d_Y_ref;
        CHECK_TRUE(runner4.dispatch_layer(dp4, ref4, t1_rr, cpu_exec), "gpu6d3 ref");
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_Y_ref, static_cast<size_t>(sh4.hidden_dim) * sizeof(float),
                              cudaMemcpyDeviceToHost));
        TieredMoeStepStats st4{};
        dp4.d_Y_out_f32 = d_Y_got;
        dp4.out_stats   = &st4;
        CHECK_TRUE(runner4.dispatch_layer(dp4, t0_rr, t1_rr, cpu_exec), "gpu6d3 got");
        CHECK_CUDA(cudaMemcpy(h_got.data(), d_Y_got, static_cast<size_t>(sh4.hidden_dim) * sizeof(float),
                              cudaMemcpyDeviceToHost));
        CHECK_TRUE(st4.hot_count == 4 && st4.cold_pcie == 4 && st4.nvme_faults == 0,
                   "promoted layer-3 experts must now hit Tier-0 VRAM hot");
        std::vector<float> r4(h_ref.begin(), h_ref.begin() + sh4.hidden_dim);
        std::vector<float> g4(h_got.begin(), h_got.begin() + sh4.hidden_dim);
        CHECK_TRUE(compare_vectors(r4, g4).exact_f32_diffs == 0,
                   "GPU prefill bulk promotion + lazy pinned migration MUST be 0-ULP bit-exact!");
        std::printf("[PASS] GPU-6d3: Lever #1a Round-Robin Pinned (9/12 every layer, %llu pin migrations) + "
                    "Lever #2 GPU Prefill Bulk Zipf (0-ULP exact, 0 NVMe!)\n",
                    static_cast<unsigned long long>(t0_rr.tier1_pin_migrations()));
        runner4.release();
        t0_rr.release();
        ref4.release();
        t1_rr.release();
    }

    CHECK_CUDA(cudaFree(d_X));
    CHECK_CUDA(cudaFree(d_Y_ref));
    CHECK_CUDA(cudaFree(d_Y_got));
    CHECK_CUDA(cudaStreamDestroy(st_comp));
    runner.release();
    test_pool.release();
    ref_pool.release();
    tier1.release();

    // 6e) Strict 0 B VRAM Leak Check across allocate -> lend -> reclaim -> reset -> release cycles
    CHECK_CUDA(cudaDeviceSynchronize());
    size_t free_before = 0, total_vram = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_before, &total_vram));
    for (int cyc = 0; cyc < 5; ++cyc) {
        Tier0VramExpertPool p;
        TieredMoeLayerRunner r;
        CHECK_TRUE(p.allocate(shape, layout, 16, 8, true), "leak cycle pool alloc");
        CHECK_TRUE(r.allocate(shape, 4), "leak cycle runner alloc");
        LentPrefillBuffer lb = p.lend_slots_for_prefill(0, 8);
        CHECK_TRUE(lb.active(), "leak cycle lend");
        CHECK_TRUE(p.reclaim_lent_slots(lb), "leak cycle reclaim");
        p.reset_conversation(true);
        r.release();
        p.release();
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    size_t free_after = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_after, &total_vram));
    const long long delta = static_cast<long long>(free_before) - static_cast<long long>(free_after);
    CHECK_TRUE(delta == 0LL, "VRAM leak detected across allocate/lend/reclaim/reset/release!");
    std::printf("[PASS] GPU-6e: Strict 0 B VRAM leak check across 5 allocate/lend/reclaim/reset/release cycles (delta=0 B)\n");
}

// ============================================================================
// GPU Silicon Micro-Benchmark: L2/L3-Cold RTX 5090 + Host CPU 512E Crossover
// ============================================================================
void run_silicon_benchmark(const std::string& shape_tag, int iters, int num_threads, const std::string& json_out) {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

    TieredMoeShape shape{};
    shape.num_layers  = 1;
    shape.num_experts = 512;
    shape.top_k       = 8;
    shape.hidden_dim  = 4096;
    shape.inter_dim   = (shape_tag == "700b") ? 1536 : 1024;
    shape.act         = MoeActivationKind::SWIGLU;
    const ExpertSlotLayout layout = ExpertSlotLayout::compute(shape);

    // Working-set rotation sizing to guarantee BOTH GPU L2 (96 MiB) AND CPU L3 (36 MiB) are COLD!
    //   48 hot experts in VRAM = 306 MiB (400b) / 459 MiB (700b) -> >3.2x-4.8x GPU L2!
    //   48 cold experts in RAM = 306 MiB (400b) / 459 MiB (700b) -> >8.5x-12.7x CPU L3!
    const int kHotSlots      = 48;
    const int kColdSlots     = 48;
    const int kTotalResident = kHotSlots + kColdSlots; // 96 distinct experts (612-918 MiB)

    const double slab_mib   = static_cast<double>(layout.slab_bytes) / (1024.0 * 1024.0);
    const double layer_gib  = static_cast<double>(layout.slab_bytes * 512ULL) / (1024.0 * 1024.0 * 1024.0);
    const double full64_gib = layer_gib * 64.0;
    const double hot_ws_mib  = static_cast<double>(kHotSlots)  * slab_mib;
    const double cold_ws_mib = static_cast<double>(kColdSlots) * slab_mib;

    std::printf("====================================================================================================\n");
    std::printf("Phylotic 3-Tier Mega-MoE RTX 5090 L2/L3-Cold Silicon Crossover Benchmark\n");
    std::printf("  GPU        : %s (%.1f GiB VRAM, L2=%.0f MiB)\n",
                prop.name, static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));
    std::printf("  Layer      : 512E K=8 MXFP4 SwiGLU (H=%d, I=%d, %.3f MiB/exp, %.2f GiB/L, 64L=%.1f GiB)\n",
                shape.hidden_dim, shape.inter_dim, slab_mib, layer_gib, full64_gib);
    std::printf("  Rotation   : %d hot VRAM (%.0f MiB > L2) + %d cold RAM (%.0f MiB > L3), iters=%d\n",
                kHotSlots, hot_ws_mib, kColdSlots, cold_ws_mib, iters);
    std::printf("====================================================================================================\n");

    TieredMoeShape alloc_shape = shape;
    alloc_shape.num_experts    = kTotalResident;

    Tier1HostExpertStore tier1;
    CHECK_TRUE(tier1.allocate(alloc_shape, layout, kTotalResident, /*use_cuda_pinned=*/true), "bench Tier1 alloc");
    for (int e = 0; e < kTotalResident; ++e) {
        fill_deterministic_mxfp4_slab(alloc_shape, layout, 0, e, tier1.bind_or_alloc_slot(0, e));
    }

    Tier0VramExpertPool tier0;
    CHECK_TRUE(tier0.allocate(alloc_shape, layout, kHotSlots, /*cold_scratch=*/16, true), "bench Tier0 alloc");
    for (int s = 0; s < kHotSlots; ++s) {
        CHECK_TRUE(tier0.preload_expert_sync(0, s, s, tier1.expert_ptr(0, s)), "bench preload");
    }

    TieredMoeLayerRunner runner;
    CHECK_TRUE(runner.allocate(alloc_shape, /*max_T=*/8), "bench runner alloc");
    CpuColdMxfp4Executor cpu_exec(num_threads, true);

    cudaStream_t st_comp = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st_comp, cudaStreamNonBlocking));

    // 1. L3-Cold Raw PCIe 5.0 Pinned H2D Bandwidth Probe (rotates across all 48 cold slabs!)
    double pcie_h2d_1exp_gbps = 0.0, pcie_h2d_4exp_gbps = 0.0;
    {
        std::vector<double> s1, s4;
        for (int it = 0; it < 36; ++it) {
            const int e0 = kHotSlots + (it % kColdSlots);
            const auto t0 = std::chrono::steady_clock::now();
            CHECK_CUDA(cudaMemcpyAsync(tier0.cold_scratch_slot_ptr(0), tier1.expert_ptr(0, e0),
                                       static_cast<size_t>(layout.slab_bytes), cudaMemcpyHostToDevice, st_comp));
            CHECK_CUDA(cudaStreamSynchronize(st_comp));
            const auto t1 = std::chrono::steady_clock::now();
            if (it >= 6) s1.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() * 1000.0);

            const auto t2 = std::chrono::steady_clock::now();
            for (int c = 0; c < 4; ++c) {
                const int ec = kHotSlots + ((it * 4 + c) % kColdSlots);
                CHECK_CUDA(cudaMemcpyAsync(tier0.cold_scratch_slot_ptr(c), tier1.expert_ptr(0, ec),
                                           static_cast<size_t>(layout.slab_bytes), cudaMemcpyHostToDevice, st_comp));
            }
            CHECK_CUDA(cudaStreamSynchronize(st_comp));
            const auto t3 = std::chrono::steady_clock::now();
            if (it >= 6) s4.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count() * 1000.0);
        }
        const LatencyStats l1 = summarize_samples(s1);
        const LatencyStats l4 = summarize_samples(s4);
        pcie_h2d_1exp_gbps = static_cast<double>(layout.slab_bytes) / (l1.med * 1e3);
        pcie_h2d_4exp_gbps = (4.0 * static_cast<double>(layout.slab_bytes)) / (l4.med * 1e3);
        std::printf("[BW] PCIe Pinned H2D (L3-cold): 1 exp = med %.1f / p95 %.1f us (%.2f GB/s) | "
                    "4 exp = med %.1f / p95 %.1f us (%.2f GB/s)\n",
                    l1.med, l1.p95, pcie_h2d_1exp_gbps, l4.med, l4.p95, pcie_h2d_4exp_gbps);
    }

    // 2. L3-Cold Raw CPU AVX2+FMA DDR5 Cold-Expert GEMV Bandwidth Probe (rotates across all 48 cold slabs!)
    std::vector<uint16_t> x_u16;
    std::vector<float> x_f32;
    fill_deterministic_bf16_x(x_u16, x_f32, 8, shape.hidden_dim, 0xFACEB00CULL);

    double cpu_avx2_1exp_gbps = 0.0, cpu_avx2_4exp_gbps = 0.0;
    {
        std::vector<float> mid(4ULL * shape.inter_dim);
        std::vector<float> yout(4ULL * shape.hidden_dim);
        std::vector<double> s1, s4;
        for (int it = 0; it < 28; ++it) {
            const uint8_t* p1[1] = {tier1.expert_ptr(0, kHotSlots + (it % kColdSlots))};
            const auto t0 = std::chrono::steady_clock::now();
            cpu_exec.run_experts_batch(alloc_shape, layout, p1, 1, x_f32.data(), 1, mid.data(), yout.data());
            const auto t1 = std::chrono::steady_clock::now();
            if (it >= 4) s1.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() * 1000.0);

            const uint8_t* p4[4]{};
            for (int c = 0; c < 4; ++c) p4[c] = tier1.expert_ptr(0, kHotSlots + ((it * 4 + c) % kColdSlots));
            const auto t2 = std::chrono::steady_clock::now();
            cpu_exec.run_experts_batch(alloc_shape, layout, p4, 4, x_f32.data(), 1, mid.data(), yout.data());
            const auto t3 = std::chrono::steady_clock::now();
            if (it >= 4) s4.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count() * 1000.0);
        }
        const LatencyStats l1 = summarize_samples(s1);
        const LatencyStats l4 = summarize_samples(s4);
        cpu_avx2_1exp_gbps = static_cast<double>(layout.slab_bytes) / (l1.med * 1e3);
        cpu_avx2_4exp_gbps = (4.0 * static_cast<double>(layout.slab_bytes)) / (l4.med * 1e3);
        std::printf("[BW] CPU-Cold AVX2 L3-cold (%dT, avx2=%s): 1 exp = med %.1f / p95 %.1f us (%.2f GB/s) | "
                    "4 exp = med %.1f / p95 %.1f us (%.2f GB/s)\n",
                    cpu_exec.num_threads(), cpu_exec.using_avx2() ? "ON" : "OFF",
                    l1.med, l1.p95, cpu_avx2_1exp_gbps, l4.med, l4.p95, cpu_avx2_4exp_gbps);
    }

    // 3. Tier-2 Win32 Direct IOCP NVMe Read Bandwidth Probe (8-expert burst)
    double nvme_iocp_gbps = 0.0;
    bool nvme_direct_iocp = false;
    {
        TieredMoeShape nv_s = alloc_shape;
        nv_s.num_experts = 8;
        const auto tmp_pack = unique_temp_opme_path("bench_nvme");
        CHECK_TRUE(Tier2NvmeExpertStore::write_pack_file(
            tmp_pack, nv_s, layout,
            [&](int /*l*/, int e, uint8_t* dst) {
                std::memcpy(dst, tier1.expert_ptr(0, kHotSlots + e), static_cast<size_t>(layout.slab_bytes));
            }), "write bench nvme pack");
        Tier2NvmeExpertStore t2;
        CHECK_TRUE(t2.open(tmp_pack), "open bench nvme pack");
        nvme_direct_iocp = t2.using_direct_iocp();
        Tier2NvmeReadReq reqs[8]{};
        for (int i = 0; i < 8; ++i) {
            reqs[i] = Tier2NvmeReadReq{0, i, const_cast<uint8_t*>(tier1.expert_ptr(0, kHotSlots + 16 + i))};
        }
        Tier2NvmeStats st{};
        CHECK_TRUE(t2.read_experts_batch(reqs, 8, /*qd=*/4, &st), "bench nvme iocp read");
        nvme_iocp_gbps = (st.total_read_ms > 0.0)
            ? (static_cast<double>(st.bytes_read) / (st.total_read_ms * 1e6))
            : 0.0;
        std::printf("[BW] Tier-2 NVMe IOCP (direct=%s): 8 exp (%.1f MiB) in %.2f ms (%.2f GB/s, %.2f ms/exp)\n",
                    nvme_direct_iocp ? "YES" : "NO",
                    static_cast<double>(st.bytes_read) / (1024.0 * 1024.0),
                    st.total_read_ms, nvme_iocp_gbps, st.total_read_ms / 8.0);
        t2.close();
        std::error_code ec;
        std::filesystem::remove(tmp_pack, ec);
    }

    __nv_bfloat16* d_X = nullptr;
    float* d_Y = nullptr;
    CHECK_CUDA(cudaMalloc(&d_X, x_u16.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y, 8ULL * shape.hidden_dim * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_X, x_u16.data(), x_u16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    const float wts[8] = {0.22f, 0.18f, 0.15f, 0.13f, 0.11f, 0.09f, 0.07f, 0.05f};

    // Build L2/L3-cold rotating routing schedules across ALL 48 hot & 48 cold experts!
    auto build_rotating_trace = [&](const std::vector<int>& n_hot_pattern, int len) {
        std::vector<std::array<int32_t, 8>> tr(static_cast<size_t>(len));
        int hot_cursor  = 0;
        int cold_cursor = 0;
        for (int i = 0; i < len; ++i) {
            const int nh = n_hot_pattern[static_cast<size_t>(i) % n_hot_pattern.size()];
            for (int k = 0; k < 8; ++k) {
                if (k < nh) {
                    tr[static_cast<size_t>(i)][static_cast<size_t>(k)] = (hot_cursor++) % kHotSlots;
                } else {
                    tr[static_cast<size_t>(i)][static_cast<size_t>(k)] = kHotSlots + ((cold_cursor++) % kColdSlots);
                }
            }
        }
        return tr;
    };

    const int tr_len = (std::max)(iters, 60);
    const auto tr_100 = build_rotating_trace({8}, tr_len);
    const auto tr_95  = build_rotating_trace({7, 8, 7, 8, 8, 7, 8, 8, 7, 8}, tr_len); // exact 95.0% hot
    const auto tr_90  = build_rotating_trace({7, 7, 7, 7, 8, 7, 7, 7, 7, 8}, tr_len); // exact 90.0% hot
    const auto tr_875 = build_rotating_trace({7}, tr_len);
    const auto tr_75  = build_rotating_trace({6}, tr_len);
    const auto tr_50  = build_rotating_trace({4}, tr_len);

    auto measure_trace = [&](const std::vector<std::array<int32_t, 8>>& trace,
                             int T, ColdExecutionStrategy strat, bool pass_host_x) -> LatencyStats {
        const int warmup = 12;
        for (int w = 0; w < warmup; ++w) {
            const auto& ids = trace[static_cast<size_t>(w) % trace.size()];
            TieredMoeDispatchParams dp{};
            dp.layer = 0; dp.d_X = d_X; dp.h_x_f32_opt = pass_host_x ? x_f32.data() : nullptr;
            dp.T = T; dp.topk_ids = ids.data(); dp.topk_wts = wts;
            dp.strategy = strat; dp.d_Y_out_f32 = d_Y; dp.st_compute = st_comp;
            CHECK_TRUE(runner.dispatch_layer(dp, tier0, tier1, cpu_exec), "warmup");
        }
        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(iters));
        for (int it = 0; it < iters; ++it) {
            const auto& ids = trace[static_cast<size_t>(warmup + it) % trace.size()];
            TieredMoeDispatchParams dp{};
            dp.layer = 0; dp.d_X = d_X; dp.h_x_f32_opt = pass_host_x ? x_f32.data() : nullptr;
            dp.T = T; dp.topk_ids = ids.data(); dp.topk_wts = wts;
            dp.strategy = strat; dp.d_Y_out_f32 = d_Y; dp.st_compute = st_comp;
            const auto t0 = std::chrono::steady_clock::now();
            CHECK_TRUE(runner.dispatch_layer(dp, tier0, tier1, cpu_exec), "timed");
            const auto t1 = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() * 1000.0);
        }
        return summarize_samples(samples);
    };

    const LatencyStats oracle_t1 = measure_trace(tr_100, 1, ColdExecutionStrategy::PCIE_ASYNC_STREAM, false);
    const LatencyStats oracle_t4 = measure_trace(tr_100, 4, ColdExecutionStrategy::PCIE_ASYNC_STREAM, false);
    const LatencyStats oracle_t8 = measure_trace(tr_100, 8, ColdExecutionStrategy::PCIE_ASYNC_STREAM, false);

    struct BenchRow {
        std::string  label;
        int          T = 1;
        bool         shared_routing = false;
        double       hot_hit_pct = 0.0;
        LatencyStats cpu_d2h;   // Honest standalone layer (h_x_f32_opt == nullptr)
        LatencyStats cpu_hostx; // Host-resident X upper bound
        LatencyStats pcie;
        LatencyStats hybrid;
        LatencyStats oracle;
    };
    std::vector<BenchRow> rows;

    struct SweepSpec {
        const char* label;
        int T;
        bool shared_routing;
        double pct;
        const std::vector<std::array<int32_t, 8>>* tr;
        LatencyStats oracle;
        bool use_mean_headline;
    };
    const std::vector<SweepSpec> sweeps = {
        {"T1_hot50",        1, false,  50.0, &tr_50,  oracle_t1, false},
        {"T1_hot75",        1, false,  75.0, &tr_75,  oracle_t1, false},
        {"T1_hot875",       1, false,  87.5, &tr_875, oracle_t1, false},
        {"T1_hot90",        1, false,  90.0, &tr_90,  oracle_t1, true},
        {"T1_hot95",        1, false,  95.0, &tr_95,  oracle_t1, true},
        {"T1_hot100",       1, false, 100.0, &tr_100, oracle_t1, false},
        {"T4_shared_hot50", 4, true,   50.0, &tr_50,  oracle_t4, false},
        {"T4_shared_hot75", 4, true,   75.0, &tr_75,  oracle_t4, false},
        {"T8_shared_hot50", 8, true,   50.0, &tr_50,  oracle_t8, false},
        {"T8_shared_hot75", 8, true,   75.0, &tr_75,  oracle_t8, false},
    };

    std::printf("\n%-16s | %2s | %5s | %15s | %15s | %15s | %15s | %10s | Winner\n",
                "Scenario", "T", "Hot%", "CPU-D2H (m/p95)", "CPU-HostX(m/p95)",
                "PCIe-5.0(m/p95)", "Hybrid (m/p95)", "All-VRAM");
    std::printf("----------------------------------------------------------------------------------------------------------------------------\n");

    for (const auto& sw : sweeps) {
        BenchRow r{};
        r.label          = sw.label;
        r.T              = sw.T;
        r.shared_routing = sw.shared_routing;
        r.hot_hit_pct    = sw.pct;
        r.oracle         = sw.oracle;
        r.cpu_d2h        = measure_trace(*sw.tr, sw.T, ColdExecutionStrategy::CPU_SIMULTANEOUS_AVX2, false);
        r.cpu_hostx      = measure_trace(*sw.tr, sw.T, ColdExecutionStrategy::CPU_SIMULTANEOUS_AVX2, true);
        r.pcie           = measure_trace(*sw.tr, sw.T, ColdExecutionStrategy::PCIE_ASYNC_STREAM, false);
        r.hybrid         = measure_trace(*sw.tr, sw.T, ColdExecutionStrategy::HYBRID_SPLIT, false);
        rows.push_back(r);

        const double v_cpu_d = sw.use_mean_headline ? r.cpu_d2h.mean   : r.cpu_d2h.med;
        const double v_cpu_h = sw.use_mean_headline ? r.cpu_hostx.mean : r.cpu_hostx.med;
        const double v_pcie  = sw.use_mean_headline ? r.pcie.mean      : r.pcie.med;
        const double v_hyb   = sw.use_mean_headline ? r.hybrid.mean    : r.hybrid.med;
        const double v_ora   = sw.use_mean_headline ? r.oracle.mean    : r.oracle.med;

        const char* winner = "TIE";
        const double best = (std::min)({v_cpu_d, v_pcie, v_hyb});
        if (r.hot_hit_pct >= 99.9) winner = "ALL-VRAM";
        else if (best == v_cpu_d)  winner = "CPU-D2H";
        else if (best == v_pcie)   winner = "PCIE-5.0";
        else                       winner = "HYBRID";

        std::printf("%-16s | %2d | %4.1f%% | %7.1f/%7.1f | %7.1f/%7.1f | %7.1f/%7.1f | %7.1f/%7.1f | %10.1f | %s\n",
                    r.label.c_str(), r.T, r.hot_hit_pct,
                    v_cpu_d, r.cpu_d2h.p95,
                    v_cpu_h, r.cpu_hostx.p95,
                    v_pcie,  r.pcie.p95,
                    v_hyb,   r.hybrid.p95,
                    v_ora,   winner);
    }

    // 4. Real Drifting-Zipf Verify-Time Async Swap Overhead Probe!
    //    Topic shifts every 6 steps across cold experts [48..95] so timed loop genuinely executes
    //    active concurrent `st_swap` H2D promotions!
    auto run_drift_swap_probe = [&](bool enable_swap, uint64_t& out_timed_swaps) -> LatencyStats {
        for (int s = 0; s < kHotSlots; ++s) {
            CHECK_TRUE(tier0.preload_expert_sync(0, s, s, tier1.expert_ptr(0, s)), "reload drift probe");
        }
        tier0.reset_conversation(false);
        const int drift_iters = (std::max)(48, iters);
        // Short warmup
        for (int w = 0; w < 6; ++w) {
            int32_t ids[8] = {0, 1, 2, 3, 4, 5, 48, 49};
            TieredMoeDispatchParams dp{};
            dp.layer = 0; dp.d_X = d_X; dp.T = 1; dp.topk_ids = ids; dp.topk_wts = wts;
            dp.strategy = ColdExecutionStrategy::PCIE_ASYNC_STREAM; dp.d_Y_out_f32 = d_Y;
            dp.st_compute = st_comp; dp.enable_async_swap = false;
            CHECK_TRUE(runner.dispatch_layer(dp, tier0, tier1, cpu_exec), "drift warmup");
        }
        const uint64_t swaps_before = tier0.swaps_committed();
        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(drift_iters));
        for (int it = 0; it < drift_iters; ++it) {
            const int topic_slot = (it / 6) % 20;
            const int cold_a = kHotSlots + (topic_slot * 2) % kColdSlots;
            const int cold_b = kHotSlots + (topic_slot * 2 + 1) % kColdSlots;
            int32_t ids[8] = {
                (it * 6 + 0) % 32, (it * 6 + 1) % 32, (it * 6 + 2) % 32,
                (it * 6 + 3) % 32, (it * 6 + 4) % 32, (it * 6 + 5) % 32,
                cold_a, cold_b
            };
            TieredMoeDispatchParams dp{};
            dp.layer = 0; dp.d_X = d_X; dp.T = 1; dp.topk_ids = ids; dp.topk_wts = wts;
            dp.strategy = ColdExecutionStrategy::PCIE_ASYNC_STREAM; dp.d_Y_out_f32 = d_Y;
            dp.st_compute = st_comp; dp.enable_async_swap = enable_swap; dp.max_swaps_per_step = 1;
            const auto t0 = std::chrono::steady_clock::now();
            CHECK_TRUE(runner.dispatch_layer(dp, tier0, tier1, cpu_exec), "drift timed");
            const auto t1 = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() * 1000.0);
        }
        tier0.flush_swaps();
        out_timed_swaps = tier0.swaps_committed() - swaps_before;
        return summarize_samples(samples);
    };

    uint64_t swaps_off_cnt = 0, swaps_on_cnt = 0;
    const LatencyStats swap_off = run_drift_swap_probe(false, swaps_off_cnt);
    const LatencyStats swap_on  = run_drift_swap_probe(true,  swaps_on_cnt);
    CHECK_TRUE(swaps_on_cnt > 0, "drifting-Zipf swap probe MUST execute real timed swaps!");
    std::printf("\n[SWAP] Drifting-Zipf Verify-Time Async Swap Probe (T=1, 1 swap/step): "
                "off=med %.1f / p95 %.1f us (0 swaps) vs on=med %.1f / p95 %.1f us (%llu REAL timed swaps, med delta=%+.1f us)\n",
                swap_off.med, swap_off.p95, swap_on.med, swap_on.p95,
                static_cast<unsigned long long>(swaps_on_cnt), swap_on.med - swap_off.med);

    for (const auto& r : rows) {
        if (r.label == "T1_hot90" || r.label == "T1_hot95" || r.label == "T1_hot75") {
            const bool use_m = (r.label == "T1_hot90" || r.label == "T1_hot95");
            const double best_us = (std::min)({
                use_m ? r.cpu_d2h.mean : r.cpu_d2h.med,
                use_m ? r.pcie.mean    : r.pcie.med,
                use_m ? r.hybrid.mean  : r.hybrid.med
            });
            const double moe_64l_ms = best_us * 64.0 / 1000.0;
            std::printf("[PROJ] 64-Layer MoE Ceiling (%s): best=%.1f us/L -> %.2f ms/tok (%.1f tok/s MoE-only)\n",
                        r.label.c_str(), best_us, moe_64l_ms, 1000.0 / moe_64l_ms);
        }
    }

    if (!json_out.empty()) {
        std::ofstream ofs(json_out, std::ios::trunc);
        CHECK_TRUE(ofs.is_open(), "failed to open --json-out file");
        ofs << "{\n";
        ofs << "  \"gpu\": \"" << prop.name << "\",\n";
        ofs << "  \"gpu_l2_bytes\": " << prop.l2CacheSize << ",\n";
        ofs << "  \"shape_tag\": \"" << shape_tag << "\",\n";
        ofs << "  \"hidden_dim\": " << shape.hidden_dim << ",\n";
        ofs << "  \"inter_dim\": " << shape.inter_dim << ",\n";
        ofs << "  \"num_experts_logical\": " << shape.num_experts << ",\n";
        ofs << "  \"top_k\": " << shape.top_k << ",\n";
        ofs << "  \"slab_bytes\": " << layout.slab_bytes << ",\n";
        ofs << "  \"hot_working_set_slots\": " << kHotSlots << ",\n";
        ofs << "  \"cold_working_set_slots\": " << kColdSlots << ",\n";
        ofs << "  \"cpu_threads\": " << cpu_exec.num_threads() << ",\n";
        ofs << "  \"cpu_avx2\": " << (cpu_exec.using_avx2() ? "true" : "false") << ",\n";
        ofs << "  \"bandwidths_gbps\": {\n";
        ofs << "    \"pcie_h2d_1exp\": " << std::fixed << std::setprecision(2) << pcie_h2d_1exp_gbps << ",\n";
        ofs << "    \"pcie_h2d_4exp\": " << pcie_h2d_4exp_gbps << ",\n";
        ofs << "    \"cpu_avx2_1exp\": " << cpu_avx2_1exp_gbps << ",\n";
        ofs << "    \"cpu_avx2_4exp\": " << cpu_avx2_4exp_gbps << ",\n";
        ofs << "    \"nvme_iocp_8exp\": " << nvme_iocp_gbps << ",\n";
        ofs << "    \"nvme_direct_iocp\": " << (nvme_direct_iocp ? "true" : "false") << "\n";
        ofs << "  },\n";
        ofs << "  \"verify_swap_probe\": {\n";
        ofs << "    \"swap_off_med_us\": " << std::setprecision(1) << swap_off.med << ",\n";
        ofs << "    \"swap_off_p95_us\": " << swap_off.p95 << ",\n";
        ofs << "    \"swap_on_med_us\": " << swap_on.med << ",\n";
        ofs << "    \"swap_on_p95_us\": " << swap_on.p95 << ",\n";
        ofs << "    \"timed_swaps_committed\": " << swaps_on_cnt << "\n";
        ofs << "  },\n";
        ofs << "  \"sweeps\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            ofs << "    {\"label\": \"" << r.label << "\", \"T\": " << r.T
                << ", \"shared_routing\": " << (r.shared_routing ? "true" : "false")
                << ", \"hot_hit_pct\": " << r.hot_hit_pct
                << ", \"cpu_d2h_med_us\": " << r.cpu_d2h.med
                << ", \"cpu_d2h_p95_us\": " << r.cpu_d2h.p95
                << ", \"cpu_d2h_mean_us\": " << r.cpu_d2h.mean
                << ", \"cpu_hostx_med_us\": " << r.cpu_hostx.med
                << ", \"cpu_hostx_p95_us\": " << r.cpu_hostx.p95
                << ", \"cpu_hostx_mean_us\": " << r.cpu_hostx.mean
                << ", \"pcie_med_us\": " << r.pcie.med
                << ", \"pcie_p95_us\": " << r.pcie.p95
                << ", \"pcie_mean_us\": " << r.pcie.mean
                << ", \"hybrid_med_us\": " << r.hybrid.med
                << ", \"hybrid_p95_us\": " << r.hybrid.p95
                << ", \"hybrid_mean_us\": " << r.hybrid.mean
                << ", \"all_vram_med_us\": " << r.oracle.med
                << ", \"all_vram_p95_us\": " << r.oracle.p95 << "}"
                << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n";
        ofs << "}\n";
        std::printf("[JSON] Wrote benchmark report to %s\n", json_out.c_str());
    }

    CHECK_CUDA(cudaFree(d_X));
    CHECK_CUDA(cudaFree(d_Y));
    CHECK_CUDA(cudaStreamDestroy(st_comp));
    runner.release();
    tier0.release();
    tier1.release();
}

void test_cpu_m5_levers12_roundrobin_avx2_prefill_zipf(int num_threads) {
    TieredMoeShape sh{};
    sh.num_layers  = 4;
    sh.num_experts = 16;
    sh.top_k       = 4;
    sh.hidden_dim  = 128;
    sh.inter_dim   = 64;
    sh.act         = MoeActivationKind::SWIGLU;
    const ExpertSlotLayout lay = ExpertSlotLayout::compute(sh);
    const int kVram = 4;
    const int kColdPerLayer = sh.num_experts - kVram; // 12
    const int kRam = sh.num_layers * kColdPerLayer;   // 48
    const size_t chunk_b = static_cast<size_t>(lay.slab_bytes) * 6ULL; // 8 chunks total
    // Use non-CUDA-pinned? No: allocate with use_cuda_pinned=false for --cpu-only if no GPU;
    // Actually in CPU-only mode we still test round-robin when cuda_pinned_slots > 0 if CUDA exists,
    // plus AVX2 parallel copy and prefill bulk promotion (which work 100% in CPU-only mode!).

    // 1) Parallel AVX2 non-temporal copy bit-exact verification across small & 3.57 MiB slabs
    {
        CpuWorkerPool pool(num_threads > 0 ? num_threads : 4);
        const size_t test_sizes[] = {4096ULL, 65536ULL, 524288ULL, 3743744ULL};
        for (size_t sz : test_sizes) {
            uint8_t* src = static_cast<uint8_t*>(aligned_alloc_4k(sz));
            uint8_t* dst = static_cast<uint8_t*>(aligned_alloc_4k(sz));
            CHECK_TRUE(src != nullptr && dst != nullptr, "avx2 copy alloc");
            for (size_t i = 0; i < sz; ++i) {
                src[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (sz & 0xFFu));
                dst[i] = 0xA5u;
            }
            parallel_copy_to_pinned_avx2(pool, dst, src, sz);
            CHECK_TRUE(std::memcmp(src, dst, sz) == 0, "parallel_copy_to_pinned_avx2 must be byte-exact!");
            aligned_free_4k(src);
            aligned_free_4k(dst);
        }
    }

    // 2) Prefill-tracked Zipf bulk promotion (CPU-only metadata mode) + OPTC_M5_PREFILL_ZIPF=0 rollback
    {
        Tier0VramExpertPool t0;
        Tier1HostExpertStore t1;
        CHECK_TRUE(t0.allocate(sh, lay, kVram, /*cold_scratch=*/8, /*allocate_gpu=*/false), "cpu prefill t0 alloc");
        CHECK_TRUE(t1.allocate(sh, lay, kRam, /*use_cuda_pinned=*/false, chunk_b, 0), "cpu prefill t1 alloc");
        for (int l = 0; l < sh.num_layers; ++l) {
            for (int e = 0; e < kVram; ++e) {
                CHECK_TRUE(t0.preload_expert_sync(l, e, e, nullptr), "cpu prefill preload hot");
            }
            for (int e = kVram; e < sh.num_experts; ++e) {
                CHECK_TRUE(t1.bind_or_alloc_slot(l, e) != nullptr, "cpu prefill bind cold");
            }
        }
        // Simulate prefill hits strongly favoring cold experts {10, 11, 12, 13} in every layer
        int32_t hot_prefill_ids[4] = {10, 11, 12, 13};
        for (int l = 0; l < sh.num_layers; ++l) {
            for (int step = 0; step < 8; ++step) {
                t0.tracker().record_access(l, hot_prefill_ids, 4, nullptr);
            }
        }
        // Rollback =0 must do 0 promotions
        {
            ScopedEnvGuard g_off("OPTC_M5_PREFILL_ZIPF", "0");
            const int n0 = promote_prefill_hot_experts(sh.num_layers, t0, t1, nullptr, 32);
            CHECK_TRUE(n0 == 0, "OPTC_M5_PREFILL_ZIPF=0 rollback must promote 0 experts");
        }
        // Default =1 must bulk-promote all 4 cold experts in every layer (16 total)
        {
            ScopedEnvGuard g_on("OPTC_M5_PREFILL_ZIPF", "1");
            const int n1 = promote_prefill_hot_experts(sh.num_layers, t0, t1, nullptr, 32);
            CHECK_TRUE(n1 == 16, "OPTC_M5_PREFILL_ZIPF=1 must promote all 16 prefill-hot experts");
            CHECK_TRUE(t1.pinned_slot_total() == 0, "prefill bulk promotion leaked Tier-1 pins");
            for (int l = 0; l < sh.num_layers; ++l) {
                for (int e : hot_prefill_ids) {
                    CHECK_TRUE(t0.lookup_hot_slot(l, e) >= 0, "promoted prefill expert must be hot in VRAM");
                }
                for (int e = 0; e < sh.num_experts; ++e) {
                    const bool in_v = (t0.lookup_hot_slot(l, e) >= 0);
                    const bool in_r = (t1.find_slot(l, e) >= 0);
                    CHECK_TRUE(in_v != in_r, "prefill bulk promotion violated VRAM XOR RAM partition");
                }
            }
        }
    }

    std::printf("[PASS] CPU-5b: Lever #1b AVX2 NT parallel copy (4 KiB..3.57 MiB exact) & Lever #2 prefill bulk Zipf (+ =0 rollback)\n");
}

} // namespace

int main(int argc, char** argv) {
    bool cpu_only  = false;
    bool run_bench = false;
    std::string shape_tag = "400b";
    int iters = 60;
    int num_threads = 0;
    std::string json_out;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--cpu-only") {
            cpu_only = true;
        } else if (arg == "--bench") {
            run_bench = true;
        } else if (arg == "--shape" && i + 1 < argc) {
            shape_tag = argv[++i];
            if (shape_tag != "400b" && shape_tag != "700b") {
                std::fprintf(stderr, "Invalid --shape '%s' (expected '400b' or '700b')\n", shape_tag.c_str());
                return 2;
            }
        } else if (arg == "--iters" && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
            if (iters <= 0) {
                std::fprintf(stderr, "Invalid --iters %d (must be > 0)\n", iters);
                return 2;
            }
        } else if (arg == "--threads" && i + 1 < argc) {
            num_threads = std::atoi(argv[++i]);
            if (num_threads < 0) {
                std::fprintf(stderr, "Invalid --threads %d (must be >= 0)\n", num_threads);
                return 2;
            }
        } else if (arg == "--json-out" && i + 1 < argc) {
            json_out = argv[++i];
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    test_cpu_layout_and_capacity();
    test_cpu_state_machine_and_negative_guards();
    test_cpu_micro_skip_policy();
    test_cpu_tier2_nvme_iocp();
    test_cpu_avx2_parity_and_bw(num_threads);
    test_cpu_m5_levers12_roundrobin_avx2_prefill_zipf(num_threads);

    if (cpu_only) {
        std::printf("ALL CPU-ONLY TIERED MOE STREAMING TESTS PASSED!\n");
        return 0;
    }

    test_gpu_parity_swap_and_leak(num_threads);

    if (run_bench) {
        run_silicon_benchmark(shape_tag, iters, num_threads, json_out);
    }

    std::printf("ALL TIERED MOE STREAMING TESTS PASSED!\n");
    return 0;
}
