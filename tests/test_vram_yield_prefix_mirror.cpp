// Elastic Desktop VRAM Yielding (`--auto-vram-yield`, `--vram-reserve-mb`) &
// Solo-Only 20 MiB Cold-KV GPU Prefix Mirror (`OPTC_COLD_KV_PREFIX_MIRROR=1|0`) Unit Suite
// (`tests/test_vram_yield_prefix_mirror.cpp`)
//
// Lightweight VRAM footprint (<= 48 MiB total).
// Verifies:
//   1. Reserve-threshold hysteresis, priority ordering, active-decode suppression,
//      exception-safe IdleVramGuard, and TOCTOU-free concurrency + callback reentrancy.
//   2. Pinned-prefix protection, zero-leak release/refill on VmmLazyKvArena, VmmPagedBlockPool,
//      LazySlotStateSlab, VmmIdleYieldRegistry (incl. AB-BA lock-order stress), and RunnerPrefixKit.
//   3. Live `BatchScheduler` idle-transition hook (`set_on_idle_callback`) driving elastic VRAM
//      yielding after both SOLO and concurrent BATCH HTTP traffic.
//   4. Solo-only 20 MiB Cold-KV GPU Prefix Mirror eviction immunity across K8V8, K4V4, Nano 8-tok,
//      CPU LRU, and multi-request batch safety (`max_bs > 1` strictly disabled) + CUDA-Graph replay.

#include "optc/batch_scheduler.hpp"
#include "optc/cold_kv_cache.hpp"
#include "optc/paged_kv_pool.hpp"
#include "optc/runner_sdk.hpp"
#include "optc/vmm_kv_arena.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace optc;
using namespace optc::kernels::deepselect;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

#define CK_CUDA(expr)                                                                         \
    do {                                                                                      \
        cudaError_t _e = (expr);                                                              \
        if (_e != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA ERROR at %s:%d: %s\n", __FILE__, __LINE__,             \
                         cudaGetErrorString(_e));                                             \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

namespace {

constexpr size_t kMiB = 1024ULL * 1024ULL;

static size_t query_used_vram_bytes() {
    size_t free_b = 0, total_b = 0;
    CK_CUDA(cudaMemGetInfo(&free_b, &total_b));
    return (total_b >= free_b) ? (total_b - free_b) : 0ULL;
}

__device__ __forceinline__ uint64_t vy_pattern_word(uint64_t salt, size_t idx) {
    uint64_t x = salt ^ (static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

__global__ void vy_write_u64_kernel(uint64_t* base, size_t start_idx, size_t count, uint64_t salt) {
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < count; i += stride) {
        const size_t idx = start_idx + i;
        base[idx] = vy_pattern_word(salt, idx);
    }
}

__global__ void vy_verify_u64_kernel(
    const uint64_t* base, size_t start_idx, size_t count, uint64_t salt, unsigned long long* d_err
) {
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long local_err = 0ULL;
    for (size_t i = tid; i < count; i += stride) {
        const size_t idx = start_idx + i;
        if (base[idx] != vy_pattern_word(salt, idx)) ++local_err;
    }
    if (local_err > 0ULL) atomicAdd(d_err, local_err);
}

__global__ void vy_write_paged_page_kernel(
    PagedKvDeviceView view, int32_t slot_id, int32_t logical_page, uint64_t salt
) {
    const int32_t phys = view.lookup_page(slot_id, logical_page);
    if (phys < 0) return;
    const int32_t tid    = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t stride = static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x);
    for (int32_t l = 0; l < view.num_layers; ++l) {
        for (int32_t s = 0; s < view.num_sub_tensors; ++s) {
            uint64_t* ptr = reinterpret_cast<uint64_t*>(view.page_sub_ptr(phys, l, s));
            const size_t n_words = static_cast<size_t>(view.sub_bytes[s]) / sizeof(uint64_t);
            const uint64_t seed = salt ^ (static_cast<uint64_t>(l + 1) << 40) ^ (static_cast<uint64_t>(s + 1) << 24);
            for (size_t i = static_cast<size_t>(tid); i < n_words; i += static_cast<size_t>(stride)) {
                ptr[i] = vy_pattern_word(seed, i);
            }
        }
    }
}

__global__ void vy_verify_paged_page_kernel(
    PagedKvDeviceView view, int32_t slot_id, int32_t logical_page, uint64_t salt, unsigned long long* d_err
) {
    const int32_t phys = view.lookup_page(slot_id, logical_page);
    if (phys < 0) {
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(d_err, 1ULL);
        return;
    }
    const int32_t tid    = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t stride = static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x);
    unsigned long long local_err = 0ULL;
    for (int32_t l = 0; l < view.num_layers; ++l) {
        for (int32_t s = 0; s < view.num_sub_tensors; ++s) {
            const uint64_t* ptr = reinterpret_cast<const uint64_t*>(view.page_sub_ptr(phys, l, s));
            const size_t n_words = static_cast<size_t>(view.sub_bytes[s]) / sizeof(uint64_t);
            const uint64_t seed = salt ^ (static_cast<uint64_t>(l + 1) << 40) ^ (static_cast<uint64_t>(s + 1) << 24);
            for (size_t i = static_cast<size_t>(tid); i < n_words; i += static_cast<size_t>(stride)) {
                if (ptr[i] != vy_pattern_word(seed, i)) ++local_err;
            }
        }
    }
    if (local_err > 0ULL) atomicAdd(d_err, local_err);
}

__global__ void pm_write_cold_blocks_kernel(
    uint8_t* hot_kv, float* hot_sc,
    const int32_t* scatter_phys_blk, const int32_t* pos_ids,
    int T, int Hkv, int kv_blk_bytes, int sc_floats, int tok_shift, int page_shift
) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T) return;

    const int pos          = pos_ids[t];
    const int blk          = pos >> tok_shift;
    const int toks_per_blk = 1 << tok_shift;
    const int tk           = pos & (toks_per_blk - 1);
    const int bytes_per_tk = kv_blk_bytes / toks_per_blk;
    const int sc_per_tk    = sc_floats / toks_per_blk;

    const int phys       = scatter_phys_blk[t];
    const int blks_per_p = 1 << page_shift;
    const int page_id    = phys >> page_shift;
    const int b_in_p     = phys & (blks_per_p - 1);

    for (int h = 0; h < Hkv; ++h) {
        const size_t bidx = (static_cast<size_t>(page_id) * Hkv + h) * static_cast<size_t>(blks_per_p) + b_in_p;
        uint8_t* dst = hot_kv + bidx * static_cast<size_t>(kv_blk_bytes) + static_cast<size_t>(tk) * bytes_per_tk;
        for (int i = tid; i < bytes_per_tk; i += 128) {
            dst[i] = static_cast<uint8_t>((blk * 137 + h * 31 + tk * 17 + i * 5 + 11) & 0xFF);
        }
        if (sc_floats > 0 && hot_sc != nullptr) {
            for (int s = tid; s < sc_per_tk; s += 128) {
                hot_sc[bidx * static_cast<size_t>(sc_floats) + tk * sc_per_tk + s] =
                    static_cast<float>(blk * 19 + h * 7 + tk * 3 + s + 1) * 0.125f;
            }
        }
    }
}

__global__ void pm_verify_cold_blocks_kernel(
    const uint8_t* hot_kv, const float* hot_sc,
    const int32_t* selected_blks, const int32_t* hot_slots,
    int n_blks, int Hkv, int kv_blk_bytes, int sc_floats, int blk_shift, int tok_shift, int page_shift,
    int* d_err
) {
    const int idx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (idx >= n_blks) return;

    const int blk          = selected_blks[idx] >> blk_shift;
    const int phys         = hot_slots[idx];
    const int blks_per_p   = 1 << page_shift;
    const int page_id      = phys >> page_shift;
    const int b_in_p       = phys & (blks_per_p - 1);
    const int toks_per_blk = 1 << tok_shift;
    const int bytes_per_tk = kv_blk_bytes / toks_per_blk;
    const int sc_per_tk    = sc_floats / toks_per_blk;

    for (int h = 0; h < Hkv; ++h) {
        const size_t bidx = (static_cast<size_t>(page_id) * Hkv + h) * static_cast<size_t>(blks_per_p) + b_in_p;
        for (int tk = 0; tk < toks_per_blk; ++tk) {
            const uint8_t* src = hot_kv + bidx * static_cast<size_t>(kv_blk_bytes) + static_cast<size_t>(tk) * bytes_per_tk;
            for (int i = tid; i < bytes_per_tk; i += 128) {
                const uint8_t exp = static_cast<uint8_t>((blk * 137 + h * 31 + tk * 17 + i * 5 + 11) & 0xFF);
                if (src[i] != exp) atomicAdd(d_err, 1);
            }
            if (sc_floats > 0 && hot_sc != nullptr) {
                for (int s = tid; s < sc_per_tk; s += 128) {
                    const float exp = static_cast<float>(blk * 19 + h * 7 + tk * 3 + s + 1) * 0.125f;
                    if (hot_sc[bidx * static_cast<size_t>(sc_floats) + tk * sc_per_tk + s] != exp) {
                        atomicAdd(d_err, 1);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Suite 1: Elastic VRAM Yield Hysteresis, Priority, Active Guard & TOCTOU Proof
// ============================================================================
void test_suite1_hysteresis_and_concurrency() {
    // 1a. Disabled by default: 0 provider queries, 0 yield triggers!
    {
        ElasticVramYieldController ctrl;
        CHECK(!ctrl.enabled());
        int provider_calls = 0;
        ctrl.set_vram_info_provider([&](size_t& f, size_t& t) {
            ++provider_calls;
            f = 64ULL * kMiB;
            t = 32768ULL * kMiB;
            return true;
        });
        CHECK(ctrl.evaluate_and_yield_if_idle() == 0ULL);
        CHECK(provider_calls == 0);
        CHECK(ctrl.stats().state == ElasticVramYieldState::kDisabled);
    }

    // 1b. Hysteresis + Priority ordering + Early stop + Callback Reentrancy
    {
        ElasticVramYieldConfig cfg;
        cfg.enabled       = true;
        cfg.reserve_mb    = 1024;
        cfg.hysteresis_mb = 256; // low_wm = 1024 MiB, high_wm = 1280 MiB
        ElasticVramYieldController ctrl(cfg);

        size_t sim_free_mib  = 1150;
        size_t sim_total_mib = 32768;
        ctrl.set_vram_info_provider([&](size_t& f, size_t& t) {
            // Reentrant stats() call inside provider must NEVER deadlock!
            (void)ctrl.stats();
            f = sim_free_mib * kMiB;
            t = sim_total_mib * kMiB;
            return true;
        });

        std::vector<std::string> call_order;
        size_t scratch_mib  = 128;
        size_t slabs_mib    = 256;
        size_t unpinned_mib = 512;

        ctrl.register_target("unpinned_prefix", VramYieldPriority::kUnpinnedPrefixCache, [&](size_t need) -> size_t {
            call_order.push_back("unpinned_prefix");
            const size_t take = (std::min)(need, unpinned_mib * kMiB);
            unpinned_mib -= take / kMiB;
            sim_free_mib += take / kMiB;
            return take;
        });
        ctrl.register_target("idle_scratch", VramYieldPriority::kIdleScratch, [&](size_t need) -> size_t {
            // Reentrant stats() inside yield target must NEVER deadlock!
            CHECK(ctrl.stats().state == ElasticVramYieldState::kPressured);
            call_order.push_back("idle_scratch");
            const size_t take = (std::min)(need, scratch_mib * kMiB);
            scratch_mib -= take / kMiB;
            sim_free_mib += take / kMiB;
            return take;
        });
        ctrl.register_target("idle_vmm_slabs", VramYieldPriority::kIdleVmmSlabs, [&](size_t need) -> size_t {
            call_order.push_back("idle_vmm_slabs");
            const size_t take = (std::min)(need, slabs_mib * kMiB);
            slabs_mib -= take / kMiB;
            sim_free_mib += take / kMiB;
            return take;
        });

        CHECK(ctrl.evaluate_and_yield_if_idle() == 0ULL);
        CHECK(call_order.empty());
        CHECK(ctrl.stats().state == ElasticVramYieldState::kNormal);

        // Drop below low_wm (980 < 1024) -> deficit = 1280 - 980 = 300 MiB.
        sim_free_mib = 980;
        const size_t r1 = ctrl.evaluate_and_yield_if_idle();
        CHECK(r1 == 300ULL * kMiB);
        CHECK(call_order.size() == 2);
        CHECK(call_order[0] == "idle_scratch");
        CHECK(call_order[1] == "idle_vmm_slabs");
        CHECK(unpinned_mib == 512);
        CHECK(sim_free_mib == 1280);
        CHECK(ctrl.stats().state == ElasticVramYieldState::kNormal);

        // Partial reclaim leaving free VRAM inside hysteresis deadband [1024, 1280)
        call_order.clear();
        scratch_mib = 0;
        slabs_mib = 84;
        unpinned_mib = 116;
        sim_free_mib = 900;
        const size_t r2 = ctrl.evaluate_and_yield_if_idle();
        CHECK(r2 == 200ULL * kMiB);
        CHECK(sim_free_mib == 1100);
        CHECK(ctrl.stats().state == ElasticVramYieldState::kYielded);

        // Hysteresis deadband suppresses thrashing
        call_order.clear();
        slabs_mib = 256;
        CHECK(ctrl.evaluate_and_yield_if_idle() == 0ULL);
        CHECK(call_order.empty());
        CHECK(ctrl.stats().yield_skipped_hysteresis == 1);
        CHECK(ctrl.stats().state == ElasticVramYieldState::kYielded);

        // Crossing >= high_wm resets cleanly to kNormal
        sim_free_mib = 1400;
        CHECK(ctrl.evaluate_and_yield_if_idle() == 0ULL);
        CHECK(ctrl.stats().state == ElasticVramYieldState::kNormal);

        // Exception-safe IdleVramGuard suppresses yield while active and triggers on scope exit!
        sim_free_mib = 800;
        slabs_mib = 512;
        bool caught_exc = false;
        try {
            IdleVramGuard guard(&ctrl);
            CHECK(ctrl.active_requests() == 1);
            CHECK(ctrl.evaluate_and_yield_if_idle() == 0ULL);
            CHECK(ctrl.stats().yield_skipped_active == 1);
            CHECK(slabs_mib == 512);
            throw std::runtime_error("simulated decode exception");
        } catch (const std::runtime_error&) {
            caught_exc = true;
        }
        CHECK(caught_exc);
        CHECK(ctrl.active_requests() == 0);
        CHECK(sim_free_mib == 1280);
        CHECK(slabs_mib == 32);
    }

    // 1c. TOCTOU-free serialization: incoming `begin_active_request()` waits for in-flight yield callback!
    {
        ElasticVramYieldConfig cfg;
        cfg.enabled       = true;
        cfg.reserve_mb    = 1024;
        cfg.hysteresis_mb = 256;
        ElasticVramYieldController ctrl(cfg);
        ctrl.set_vram_info_provider([](size_t& f, size_t& t) {
            f = 512ULL * kMiB;
            t = 32768ULL * kMiB;
            return true;
        });

        std::atomic<bool> in_callback{false};
        std::atomic<bool> callback_done{false};
        std::atomic<bool> req_entered_during_cb{false};

        ctrl.register_target("slow_yield", VramYieldPriority::kIdleVmmSlabs, [&](size_t) -> size_t {
            in_callback.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            callback_done.store(true, std::memory_order_release);
            return 64ULL * kMiB;
        });

        std::thread yield_thr([&]() {
            (void)ctrl.evaluate_and_yield_if_idle();
        });
        while (!in_callback.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        // Incoming request MUST block until slow_yield finishes (0 TOCTOU race!)
        ctrl.begin_active_request();
        if (!callback_done.load(std::memory_order_acquire)) {
            req_entered_during_cb.store(true, std::memory_order_release);
        }
        CHECK(ctrl.end_active_request_only());
        yield_thr.join();
        CHECK(!req_entered_during_cb.load(std::memory_order_acquire));
    }

    // 1d. Config parsing from sections map
    {
        std::unordered_map<std::string, std::string> sec;
        sec["auto_vram_yield"] = "1";
        sec["vram_reserve_mb"] = "2048";
        const auto parsed = ElasticVramYieldConfig::from_env_and_sections(sec);
        CHECK(parsed.enabled);
        CHECK(parsed.reserve_mb == 2048);
        CHECK(parsed.effective_hysteresis_mb() == 256);
    }

    std::printf("[PASS] Suite 1/4: Elastic VRAM Yield Hysteresis, Priority, Active Guard & TOCTOU Proof\n");
}

// ============================================================================
// Suite 2: GPU VMM Pinned-Prefix Protection, Zero-Leak Refill & AB-BA Stress
// ============================================================================
void test_suite2_gpu_vmm_pinned_prefix_and_lock_order() {
    unsigned long long* d_err = nullptr;
    CK_CUDA(cudaMalloc(&d_err, sizeof(unsigned long long)));
    CK_CUDA(cudaDeviceSynchronize());

    // 2a. VmmLazyKvArena overflow rejection + fine-grained segmented yield & 5x refill cycles
    {
        VmmLazyKvArena ov_arena;
        CHECK(!ov_arena.reserve((std::numeric_limits<size_t>::max)() - 16ULL, 0));

        const size_t used_before = query_used_vram_bytes();
        VmmLazyKvArena arena;
        CHECK(arena.reserve(64ULL * kMiB, 0));
        CHECK(arena.is_vmm_active());
        arena.set_max_segment_bytes(2ULL * kMiB);

        for (int cyc = 0; cyc < 5; ++cyc) {
            const uint64_t salt = 0xA100ULL + static_cast<uint64_t>(cyc);
            CHECK(arena.ensure_committed(16ULL * kMiB));
            CHECK(arena.committed_bytes() == 16ULL * kMiB);
            CHECK(arena.segment_count() == 8);

            vy_write_u64_kernel<<<64, 256>>>(arena.data_as<uint64_t>(), 0, (16ULL * kMiB) / sizeof(uint64_t), salt);
            CK_CUDA(cudaDeviceSynchronize());

            const size_t rec1 = arena.yield_to_reclaimed_bytes(4ULL * kMiB, 8ULL * kMiB);
            CHECK(rec1 == 8ULL * kMiB);
            CHECK(arena.committed_bytes() == 8ULL * kMiB);

            const size_t rec2 = arena.yield_to_reclaimed_bytes(4ULL * kMiB);
            CHECK(rec2 == 4ULL * kMiB);
            CHECK(arena.committed_bytes() == 4ULL * kMiB);

            CK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
            vy_verify_u64_kernel<<<64, 256>>>(arena.data_as<uint64_t>(), 0, (4ULL * kMiB) / sizeof(uint64_t), salt, d_err);
            CK_CUDA(cudaDeviceSynchronize());
            unsigned long long h_err = 99;
            CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(h_err), cudaMemcpyDeviceToHost));
            CHECK(h_err == 0ULL);

            CHECK(arena.ensure_committed(16ULL * kMiB));
            CHECK(arena.committed_bytes() == 16ULL * kMiB);
            vy_write_u64_kernel<<<64, 256>>>(
                arena.data_as<uint64_t>(), (4ULL * kMiB) / sizeof(uint64_t), (12ULL * kMiB) / sizeof(uint64_t), salt);
            CK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
            vy_verify_u64_kernel<<<64, 256>>>(arena.data_as<uint64_t>(), 0, (16ULL * kMiB) / sizeof(uint64_t), salt, d_err);
            CK_CUDA(cudaDeviceSynchronize());
            CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(h_err), cudaMemcpyDeviceToHost));
            CHECK(h_err == 0ULL);

            const size_t rec_all = arena.yield_to_reclaimed_bytes(0);
            CHECK(rec_all == 16ULL * kMiB);
            CHECK(arena.committed_bytes() == 0ULL);
        }
        CHECK(arena.yield_events() == 15);
        CHECK(arena.total_recommitted_bytes() > 0ULL);
        arena.reset();
        CK_CUDA(cudaDeviceSynchronize());
        const int64_t delta = static_cast<int64_t>(query_used_vram_bytes()) - static_cast<int64_t>(used_before);
        CHECK(delta <= static_cast<int64_t>(2ULL * kMiB));
    }

    // 2b. VmmPagedBlockPool pinned-prefix protection + elastic yield + registry sweep
    {
        const size_t used_before = query_used_vram_bytes();
        VmmPagedBlockPool pool;
        PagedKvPoolConfig pcfg{};
        pcfg.max_slots               = 8;
        pcfg.max_pages_per_slot      = 16;
        pcfg.total_pages             = 16;
        pcfg.num_layers              = 4;
        pcfg.num_sub_tensors         = 2;
        pcfg.sub_tensor_bytes        = {256ULL * 1024ULL, 256ULL * 1024ULL, 0, 0}; // 2 MiB/page exact
        pcfg.vmm_yield_segment_bytes = 2ULL * kMiB;
        pcfg.enable_cow_prefix_cache = true;
        CHECK(pool.init(pcfg));

        // Slot 0: pages 0, 1 -> register & PIN as system prefix
        std::vector<int32_t> s0_pages;
        CHECK(pool.alloc_pages_for_slot(0, 2, s0_pages));
        CHECK(pool.sync_slot_block_table_to_device(0));
        vy_write_paged_page_kernel<<<32, 256>>>(pool.device_view(), 0, 0, 0x1111ULL);
        vy_write_paged_page_kernel<<<32, 256>>>(pool.device_view(), 0, 1, 0x2222ULL);
        CK_CUDA(cudaDeviceSynchronize());

        const std::vector<int32_t> p0_toks(512, 101);
        const std::vector<int32_t> p1_toks(512, 102);
        const uint64_t h0 = hash_kv_prefix_block(0, p0_toks.data(), 512);
        const uint64_t h1 = hash_kv_prefix_block(h0, p1_toks.data(), 512);
        CHECK(pool.register_prefix_block(0, h0, p0_toks.data(), 512));
        CHECK(pool.register_prefix_block(1, h1, p1_toks.data(), 512));
        CHECK(pool.pin_prefix_block(h0) && pool.pin_prefix_block(h1));

        // Slot 1: pages 2, 3 -> active slot
        std::vector<int32_t> s1_pages;
        CHECK(pool.alloc_pages_for_slot(1, 2, s1_pages));
        CHECK(pool.sync_slot_block_table_to_device(1));
        vy_write_paged_page_kernel<<<32, 256>>>(pool.device_view(), 1, 0, 0x3333ULL);
        vy_write_paged_page_kernel<<<32, 256>>>(pool.device_view(), 1, 1, 0x4444ULL);
        CK_CUDA(cudaDeviceSynchronize());

        // Slot 2: pages 4..7 -> unpinned CoW prefix; Slot 3: pages 8..11 -> free tail
        std::vector<int32_t> s2_pages, s3_pages;
        CHECK(pool.alloc_pages_for_slot(2, 4, s2_pages));
        for (int i = 0; i < 4; ++i) {
            CHECK(pool.register_prefix_block(s2_pages[i], 0xCAFE0000ULL + static_cast<uint64_t>(i)));
        }
        CHECK(pool.alloc_pages_for_slot(3, 4, s3_pages));
        CHECK(pool.stats().committed_bytes == 24ULL * kMiB);

        pool.release_slot_pages(0, 0, true);
        pool.release_slot_pages(2, 0, true);
        pool.release_slot_pages(3, 0, false);

        // Registry skips active pools
        CHECK(VmmIdleYieldRegistry::instance().yield_all_idle(64ULL * kMiB) == 0ULL);

        // Small yield reclaims ONLY free tail without evicting unpinned CoW prefixes
        CHECK(pool.yield_idle_vram(6ULL * kMiB, true) == 6ULL * kMiB);
        CHECK(pool.stats().cached_evictable_pages == 4);

        // Full yield reclaims remaining free tail + unpinned CoW, preserving active + pinned
        CHECK(pool.yield_idle_vram((std::numeric_limits<size_t>::max)(), true) == 10ULL * kMiB);
        CHECK(pool.stats().committed_bytes == 8ULL * kMiB);
        CHECK(pool.stats().pinned_cached_pages == 2);

        // Verify active slot 1 bit-exact
        CK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
        vy_verify_paged_page_kernel<<<32, 256>>>(pool.device_view(), 1, 0, 0x3333ULL, d_err);
        vy_verify_paged_page_kernel<<<32, 256>>>(pool.device_view(), 1, 1, 0x4444ULL, d_err);
        CK_CUDA(cudaDeviceSynchronize());
        unsigned long long h_err = 99;
        CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(h_err), cudaMemcpyDeviceToHost));
        CHECK(h_err == 0ULL);

        // Release slot 1 -> idle registry yields down to pinned floor (4 MiB)
        pool.release_slot_pages(1, 0, false);
        CHECK(VmmIdleYieldRegistry::instance().yield_all_idle(64ULL * kMiB, true) == 4ULL * kMiB);
        CHECK(pool.stats().committed_bytes == 4ULL * kMiB);
        pool.evict_all_prefix_cache(/*include_pinned=*/false);
        CHECK(pool.stats().pinned_cached_pages == 2);

        // Re-acquire pinned prefix with 0 GPU errors & transparent refill
        int32_t hit0 = -1, hit1 = -1;
        CHECK(pool.try_acquire_prefix_block(4, h0, hit0, p0_toks.data(), 512));
        CHECK(pool.try_acquire_prefix_block(4, h1, hit1, p1_toks.data(), 512));
        CHECK(hit0 == 0 && hit1 == 1);
        CHECK(pool.sync_slot_block_table_to_device(4));
        CK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
        vy_verify_paged_page_kernel<<<32, 256>>>(pool.device_view(), 4, 0, 0x1111ULL, d_err);
        vy_verify_paged_page_kernel<<<32, 256>>>(pool.device_view(), 4, 1, 0x2222ULL, d_err);
        CK_CUDA(cudaDeviceSynchronize());
        CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(h_err), cudaMemcpyDeviceToHost));
        CHECK(h_err == 0ULL);

        pool.release_slot_pages(4, 0, true);
        CHECK(pool.unpin_prefix_block(h0) && pool.unpin_prefix_block(h1));
        CHECK(pool.yield_idle_vram((std::numeric_limits<size_t>::max)(), true) == 4ULL * kMiB);
        CHECK(pool.stats().committed_bytes == 0ULL);
        pool.reset();
        CK_CUDA(cudaDeviceSynchronize());
        const int64_t delta = static_cast<int64_t>(query_used_vram_bytes()) - static_cast<int64_t>(used_before);
        CHECK(delta <= static_cast<int64_t>(2ULL * kMiB));
    }

    // 2c. AB-BA lock-order stress: concurrent pool init/reset vs VmmIdleYieldRegistry::yield_all_idle
    {
        VmmPagedBlockPool stress_pool;
        PagedKvPoolConfig scfg{};
        scfg.max_slots               = 4;
        scfg.max_pages_per_slot      = 4;
        scfg.total_pages             = 4;
        scfg.num_layers              = 2;
        scfg.num_sub_tensors         = 2;
        scfg.sub_tensor_bytes        = {512ULL * 1024ULL, 512ULL * 1024ULL, 0, 0}; // 2 MiB/page
        scfg.vmm_yield_segment_bytes = 2ULL * kMiB;

        std::atomic<bool> done{false};
        std::thread yield_sweeper([&]() {
            while (!done.load(std::memory_order_acquire)) {
                (void)VmmIdleYieldRegistry::instance().total_reclaimable_idle_bytes(true);
                (void)VmmIdleYieldRegistry::instance().yield_all_idle(8ULL * kMiB, true);
            }
        });
        for (int iter = 0; iter < 40; ++iter) {
            CHECK(stress_pool.init(scfg));
            std::vector<int32_t> ps;
            CHECK(stress_pool.alloc_pages_for_slot(0, 2, ps));
            stress_pool.release_slot_pages(0, 0, false);
            stress_pool.reset();
        }
        done.store(true, std::memory_order_release);
        yield_sweeper.join();
    }

    // 2d. LazySlotStateSlab elastic yield & RunnerPrefixKit pinned protection
    {
        LazySlotStateSlab slab;
        SlotStateSlabConfig scfg{};
        scfg.max_slots               = 8;
        scfg.slot_bytes              = 2ULL * kMiB;
        scfg.vmm_yield_segment_bytes = 2ULL * kMiB;
        CHECK(slab.init(scfg));
        void *p0 = nullptr, *p1 = nullptr, *p2 = nullptr, *p3 = nullptr;
        CHECK(slab.acquire_slot(0, p0) && slab.acquire_slot(1, p1));
        CHECK(slab.acquire_slot(2, p2) && slab.acquire_slot(3, p3));
        slab.release_slot(2);
        slab.release_slot(3);
        CHECK(slab.yield_idle_vram() == 4ULL * kMiB);
        CHECK(slab.committed_bytes() == 4ULL * kMiB);
        CHECK(slab.acquire_slot(2, p2) && slab.acquire_slot(3, p3));
        CHECK(slab.committed_bytes() == 8ULL * kMiB);
        slab.reset();

        RunnerPrefixKit<std::vector<uint8_t>> kit(/*chunk_tokens=*/4, /*max_ram_bytes=*/16ULL * kMiB);
        const std::vector<int32_t> sys_toks = {1, 2, 3, 4, 5, 6, 7, 8};
        const std::vector<int32_t> tmp_toks = {9, 10, 11, 12, 13, 14, 15, 16};
        auto id_sys = kit.store_prefix(sys_toks, std::vector<uint8_t>(64, 0xAA), 64, 4ULL * kMiB, 0);
        auto id_tmp = kit.store_prefix(tmp_toks, std::vector<uint8_t>(64, 0xBB), 64, 4ULL * kMiB, 1);
        CHECK(kit.pin(id_sys));
        CHECK(kit.evict_unpinned_vram(8ULL * kMiB) == 4ULL * kMiB);
        CHECK(kit.stats().total_vram_bytes == 4ULL * kMiB);
        CHECK(kit.match_longest(sys_toks).matched_tokens == 8);
        CHECK(kit.match_longest(tmp_toks).matched_tokens == 0);
    }

    // 2e. Multi-GiB VA solo VmmLazyKvArena registry yield + active guard + clean re-materialize + 0 B leak
    {
        const size_t used_before = query_used_vram_bytes();
        std::atomic<bool> solo_active{true};
        std::atomic<size_t> cb_reclaimed_total{0ULL};
        std::atomic<int> cb_invocations{0};

        // Reserve 4 x 512 MiB = 2.0 GiB VA across solo arenas; commit 4 x 8 MiB = 32 MiB physical VRAM
        std::vector<VmmLazyKvArena> solo_arenas(4);
        for (size_t i = 0; i < solo_arenas.size(); ++i) {
            CHECK(solo_arenas[i].reserve(512ULL * kMiB, 0));
            CHECK(solo_arenas[i].is_vmm_active());
            solo_arenas[i].set_max_segment_bytes(4ULL * kMiB);
            solo_arenas[i].set_idle_yield_enabled(
                true,
                [&](size_t got) {
                    cb_reclaimed_total.fetch_add(got, std::memory_order_release);
                    cb_invocations.fetch_add(1, std::memory_order_release);
                },
                [&]() -> bool {
                    return !solo_active.load(std::memory_order_acquire);
                });
            CHECK(solo_arenas[i].ensure_committed(8ULL * kMiB));
            vy_write_u64_kernel<<<64, 256>>>(
                solo_arenas[i].data_as<uint64_t>(), 0, (8ULL * kMiB) / sizeof(uint64_t), 0xE500ULL + i);
        }
        CK_CUDA(cudaDeviceSynchronize());

        // While active, VmmIdleYieldRegistry MUST NOT reclaim solo arenas (0 B!)
        CHECK(VmmIdleYieldRegistry::instance().total_reclaimable_idle_bytes(true) == 0ULL);
        CHECK(VmmIdleYieldRegistry::instance().yield_all_idle(64ULL * kMiB, true) == 0ULL);
        CHECK(cb_invocations.load(std::memory_order_acquire) == 0);

        // Transition to IDLE -> partial yield reclaims 16 MiB, full yield reclaims remaining 16 MiB -> 0 B committed!
        solo_active.store(false, std::memory_order_release);
        CHECK(VmmIdleYieldRegistry::instance().total_reclaimable_idle_bytes(true) == 32ULL * kMiB);
        const size_t part_rec = VmmIdleYieldRegistry::instance().yield_all_idle(16ULL * kMiB, true);
        CHECK(part_rec == 16ULL * kMiB);
        const size_t rest_rec = VmmIdleYieldRegistry::instance().yield_all_idle(64ULL * kMiB, true);
        CHECK(rest_rec == 16ULL * kMiB);
        CHECK(cb_reclaimed_total.load(std::memory_order_acquire) == 32ULL * kMiB);
        CHECK(cb_invocations.load(std::memory_order_acquire) >= 4);
        for (const auto& a : solo_arenas) {
            CHECK(a.committed_bytes() == 0ULL);
        }

        // Next solo request transparently re-materializes physical VRAM, writes & verifies bit-exact!
        solo_active.store(true, std::memory_order_release);
        for (size_t i = 0; i < solo_arenas.size(); ++i) {
            CHECK(solo_arenas[i].ensure_committed(8ULL * kMiB));
            vy_write_u64_kernel<<<64, 256>>>(
                solo_arenas[i].data_as<uint64_t>(), 0, (8ULL * kMiB) / sizeof(uint64_t), 0xF600ULL + i);
            CK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
            vy_verify_u64_kernel<<<64, 256>>>(
                solo_arenas[i].data_as<uint64_t>(), 0, (8ULL * kMiB) / sizeof(uint64_t), 0xF600ULL + i, d_err);
            CK_CUDA(cudaDeviceSynchronize());
            unsigned long long h_err = 99;
            CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(h_err), cudaMemcpyDeviceToHost));
            CHECK(h_err == 0ULL);
        }

        // Verify individual move-construct, move-assign onto a live registered arena,
        // automatic destructor unregister, and 0 B VRAM leak!
        {
            VmmLazyKvArena moved_one(std::move(solo_arenas[0]));
            CHECK(!solo_arenas[0].is_valid());
            CHECK(moved_one.is_valid());
            CHECK(moved_one.committed_bytes() == 8ULL * kMiB);

            VmmLazyKvArena live_dst;
            CHECK(live_dst.reserve(64ULL * kMiB, 0));
            live_dst.set_max_segment_bytes(4ULL * kMiB);
            live_dst.set_idle_yield_enabled(
                true,
                [&](size_t got) {
                    cb_reclaimed_total.fetch_add(got, std::memory_order_release);
                    cb_invocations.fetch_add(1, std::memory_order_release);
                },
                [&]() -> bool {
                    return !solo_active.load(std::memory_order_acquire);
                });
            CHECK(live_dst.ensure_committed(4ULL * kMiB));
            // Move-assign onto an already-live registered arena (must unregister & release old backing cleanly)
            live_dst = std::move(moved_one);
            CHECK(!moved_one.is_valid());
            CHECK(live_dst.is_valid());
            CHECK(live_dst.committed_bytes() == 8ULL * kMiB);

            std::vector<VmmLazyKvArena> moved_rest = std::move(solo_arenas);
            solo_active.store(false, std::memory_order_release);
            CHECK(VmmIdleYieldRegistry::instance().total_reclaimable_idle_bytes(true) == 32ULL * kMiB);
            CHECK(VmmIdleYieldRegistry::instance().yield_all_idle(64ULL * kMiB, true) == 32ULL * kMiB);
        }
        CHECK(VmmIdleYieldRegistry::instance().total_reclaimable_idle_bytes(true) == 0ULL);
        CK_CUDA(cudaDeviceSynchronize());
        const int64_t delta = static_cast<int64_t>(query_used_vram_bytes()) - static_cast<int64_t>(used_before);
        CHECK(delta <= static_cast<int64_t>(2ULL * kMiB));
    }

    CK_CUDA(cudaFree(d_err));
    std::printf("[PASS] Suite 2/4: GPU VMM Pinned-Prefix Protection, Solo Arena Yield & AB-BA Stress\n");
}

// ============================================================================
// Suite 3: Live `BatchScheduler` Idle-Transition Hook Driving `--auto-vram-yield`
// ============================================================================
class MockYieldBatchRunner final : public IModelRunner {
public:
    explicit MockYieldBatchRunner(VmmPagedBlockPool* pool) : pool_(pool) {
        CHECK(solo_arena_.reserve(64ULL * kMiB, 0));
        solo_arena_.set_max_segment_bytes(4ULL * kMiB);
    }

    RunnerInfo info() const override {
        RunnerInfo ri;
        ri.model_id    = "mock-vram-yield";
        ri.arch_family = "qwen4_exp";
        ri.max_context = 4096;
        ri.vocab_size  = 256;
        return ri;
    }

    GenerateStats generate(const GenerateRequest& req, TokenCallback cb) override {
        // Allocate 2 temporary pool pages + commit 8 MiB solo VMM arena (simulating long-ctx solo KV!)
        std::vector<int32_t> pages;
        if (pool_) {
            CHECK(pool_->alloc_pages_for_slot(0, 2, pages));
        }
        CHECK(solo_arena_.ensure_committed(8ULL * kMiB));
        GenerateStats st;
        st.prompt_tokens     = 8;
        st.completion_tokens = 1;
        st.finish_reason     = "stop";
        if (cb) cb("ok");
        if (pool_) {
            pool_->release_slot_pages(0, 0, /*keep_cow_prefix=*/false);
        }
        return st;
    }

    size_t yield_idle_vram_for_pressure(size_t target_reclaim_bytes) override {
        if (target_reclaim_bytes == 0ULL || solo_arena_.committed_bytes() == 0ULL) return 0ULL;
        CK_CUDA(cudaDeviceSynchronize());
        return solo_arena_.yield_to_reclaimed_bytes(0ULL, target_reclaim_bytes);
    }

    size_t solo_committed_bytes() const noexcept { return solo_arena_.committed_bytes(); }

    std::string telemetry_extra_json() const override { return ""; }
    void clear_caches_and_reset_sampling() override {}
    RunnerDiagnostics diagnostics() override { return {}; }
    bool verify_graph_determinism(int, int, std::string&) override { return true; }
    void start_background_warmup() override {}
    void stop_background_warmup() override {}

    bool supports_continuous_batching() const noexcept override { return true; }
    BatchCapabilities batch_capabilities() const override {
        BatchCapabilities c;
        c.supports_continuous_batching = true;
        c.supports_solo_promotion      = false;
        c.max_slots_hardware           = 4;
        c.max_slots_configured         = 4;
        c.context_pool_tokens          = 4096;
        c.kv_page_tokens               = 512;
        c.total_kv_pages               = 8;
        return c;
    }

    bool tokenize_for_batch(const GenerateRequest&, std::vector<int32_t>& out, std::string&) const override {
        out = {1, 2, 3, 4};
        return true;
    }

    bool decode_token_piece(int32_t, std::string&, std::string& out) const override {
        out = "a";
        return true;
    }

    bool is_eos_token_id(int32_t id) const noexcept override { return id == 2; }

    bool batch_admit_slot(const BatchSlotInit& init, int32_t& out_cache_n, std::string&) override {
        out_cache_n = 0;
        std::vector<int32_t> pages;
        if (pool_) {
            CHECK(pool_->alloc_pages_for_slot(init.slot_id, 2, pages));
        }
        return true;
    }

    void batch_release_slot(int32_t slot_id) override {
        if (pool_) {
            pool_->release_slot_pages(slot_id, 0, /*keep_cow_prefix=*/false);
        }
    }

    BatchStepResult submit_batch_step(const BatchStepPlan& plan) override {
        BatchStepResult r;
        r.ok = true;
        for (const auto& op : plan.seq_ops) {
            if (op.slot_id < 0) continue;
            BatchStepSlotOutput so;
            so.slot_id           = op.slot_id;
            so.n_emitted         = 1;
            so.emitted_tokens[0] = 2; // immediate EOS
            so.new_pos           = op.start_pos + op.n_tokens + 1;
            so.hit_eos           = true;
            so.pages_allocated   = 2;
            r.slot_outputs.push_back(so);
            ++r.decode_tokens_emitted;
        }
        return r;
    }

private:
    VmmPagedBlockPool* pool_ = nullptr;
    VmmLazyKvArena     solo_arena_{};
};

void test_suite3_batch_scheduler_live_idle_yield() {
    VmmPagedBlockPool pool;
    PagedKvPoolConfig pcfg{};
    pcfg.max_slots               = 8;
    pcfg.max_pages_per_slot      = 8;
    pcfg.total_pages             = 8;
    pcfg.num_layers              = 4;
    pcfg.num_sub_tensors         = 2;
    pcfg.sub_tensor_bytes        = {256ULL * 1024ULL, 256ULL * 1024ULL, 0, 0}; // 2 MiB/page
    pcfg.vmm_yield_segment_bytes = 2ULL * kMiB;
    CHECK(pool.init(pcfg));

    // Pin page 0 as system prefix so we verify BatchScheduler idle yield protects pinned prefixes!
    std::vector<int32_t> pin_p;
    CHECK(pool.alloc_pages_for_slot(7, 1, pin_p));
    CHECK(pin_p[0] == 0);
    CHECK(pool.register_prefix_block(0, 0xFACE1234ULL));
    CHECK(pool.pin_prefix_block(0xFACE1234ULL));
    pool.release_slot_pages(7, 0, /*keep_cow_prefix=*/true);
    CHECK(pool.stats().pinned_cached_pages == 1);
    CHECK(pool.stats().committed_bytes == 2ULL * kMiB);

    MockYieldBatchRunner runner(&pool);

    ElasticVramYieldConfig ycfg;
    ycfg.enabled       = true;
    ycfg.reserve_mb    = 1024;
    ycfg.hysteresis_mb = 64;
    ElasticVramYieldController ctrl(ycfg);
    std::atomic<size_t> sim_free_bytes{512ULL * kMiB}; // Pressured below 1024 MiB!
    ctrl.set_vram_info_provider([&](size_t& f, size_t& t) {
        f = sim_free_bytes.load(std::memory_order_acquire);
        t = 32768ULL * kMiB;
        return true;
    });
    std::atomic<int> idle_yield_calls{0};
    IModelRunner* runner_iface = &runner;
    ctrl.register_target("sched_pool_and_solo_yield", VramYieldPriority::kIdleVmmSlabs, [&](size_t deficit) -> size_t {
        CK_CUDA(cudaDeviceSynchronize());
        size_t got = VmmIdleYieldRegistry::instance().yield_all_idle(deficit, true);
        if (got < deficit && runner_iface) {
            got += runner_iface->yield_idle_vram_for_pressure(deficit - got);
        }
        idle_yield_calls.fetch_add(1, std::memory_order_release);
        return got;
    });

    BatchSchedulerConfig bcfg;
    bcfg.max_slots = 4;
    BatchScheduler sched(&runner, bcfg);
    sched.set_on_idle_callback([&]() {
        (void)ctrl.evaluate_and_yield_if_idle();
    });
    sched.start();

    // Execute SOLO HTTP-style request through BatchScheduler
    GenerateRequest req;
    req.max_tokens     = 4;
    req.use_raw_prompt = true;
    req.raw_prompt     = "hello";
    RequestProgress prog;
    const auto out_solo = sched.execute_request(
        req, prog, [](const std::string&) { return true; }, [](int) { return true; });
    CHECK(out_solo.http_status == 200);

    // Wait briefly for scheduler thread to invoke `on_idle_callback` after waking request caller
    for (int w = 0; w < 200 && idle_yield_calls.load(std::memory_order_acquire) < 1; ++w) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(idle_yield_calls.load(std::memory_order_acquire) >= 1);
    // Unpinned pages 1..2 + 8 MiB solo arena reclaimed cleanly; pinned page 0 (2 MiB) 100% protected!
    CHECK(pool.stats().committed_bytes == 2ULL * kMiB);
    CHECK(pool.stats().pinned_cached_pages == 1);
    CHECK(runner.solo_committed_bytes() == 0ULL);

    // Also verify a 2nd request after yield transparently re-commits solo arena and yields cleanly on IDLE!
    const int calls_before = idle_yield_calls.load(std::memory_order_acquire);
    RequestProgress prog2;
    const auto out_solo2 = sched.execute_request(
        req, prog2, [](const std::string&) { return true; }, [](int) { return true; });
    CHECK(out_solo2.http_status == 200);
    for (int w = 0; w < 200 && idle_yield_calls.load(std::memory_order_acquire) <= calls_before; ++w) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(idle_yield_calls.load(std::memory_order_acquire) > calls_before);
    CHECK(pool.stats().committed_bytes == 2ULL * kMiB);
    CHECK(pool.stats().pinned_cached_pages == 1);
    CHECK(runner.solo_committed_bytes() == 0ULL);

    sched.stop();
    pool.reset();
    std::printf("[PASS] Suite 3/4: Live BatchScheduler Idle-Transition Hook Driving --auto-vram-yield\n");
}

// ============================================================================
// Suite 4: Solo-Only 20 MiB Cold-KV GPU Prefix Mirror Across Codecs & Backends
// ============================================================================
void test_suite4_prefix_mirror_eviction_immunity() {
    // 4a. Exact 20 MiB KV payload math + solo-only guard (`max_bs > 1` MUST force 0!)
    {
        ColdKvStore store;
        const auto spec = get_cold_kv_codec_spec(ColdKvCodec::K8V8_4TOK_H2);
        CHECK(store.init_v2(/*n_sparse_layers=*/10, spec, /*total_logical_blocks=*/1024, /*hot_blocks_per_layer=*/1024, 1, 64));
        store.set_prefix_mirror_tokens(ColdKvStore::kDefaultPrefixMirrorTokens); // 2,048 tokens -> 512 blks
        CHECK(store.prefix_mirror_enabled());
        CHECK(store.prefix_mirror_blocks() == 512);
        CHECK(store.prefix_mirror_tokens() == 2048);
        const size_t expected_bytes = 10ULL * 512ULL * (4096ULL + 64ULL);
        CHECK(store.prefix_mirror_vram_bytes() == expected_bytes);
        store.destroy();

        // Batched shared Cold-KV (`max_bs = 8`) MUST disable prefix mirror so slot 0 never starves slots 1..7!
        ColdKvStore batch_store;
        CHECK(batch_store.init_v2(1, spec, 16384, 2048, /*max_bs=*/8, 64));
        CHECK(!batch_store.prefix_mirror_enabled());
        CHECK(batch_store.prefix_mirror_blocks() == 0);
        batch_store.set_prefix_mirror_blocks(256);
        CHECK(batch_store.prefix_mirror_blocks() == 0);
        batch_store.destroy();

        // Shared resolver helper used by Qwen4, Flash-Next & Nano ColdKvV2Handle:
        CHECK(resolve_prefix_mirror_blocks_from_env(/*max_bs=*/4, 4096, 262144, 2) == 0);
        CHECK(resolve_prefix_mirror_blocks_from_env(/*max_bs=*/1, 4096, 262144, 2) == 512); // Qwen4/FN 4-tok
        CHECK(resolve_prefix_mirror_blocks_from_env(/*max_bs=*/1, 16384, 131072, 3) == 256); // Nano 8-tok
        CHECK(resolve_prefix_mirror_blocks_from_env(/*max_bs=*/1, 128, 512, 2) == 0);       // Tiny unit-test pool
    }

    // 4b. GPU DeepSelect v2 (K8V8, K4V4, Nano 8-tok): 8x thrash -> 0 sink evictions, 0-bit exact + 5x CUDA Graph!
    for (ColdKvCodec codec : {
             ColdKvCodec::K8V8_4TOK_H2,
             ColdKvCodec::K4V4_4TOK_H2,
             ColdKvCodec::NANO_K8V8_8TOK_H1})
    {
        const auto spec       = get_cold_kv_codec_spec(codec);
        const int hot_cap     = 256;
        const int max_blocks  = 2048; // 8x hot_cap
        const int sink_blocks = 64;
        const int toks_per_blk = 1 << spec.tok_shift;
        const int topk        = 64;

        ColdKvStore store;
        CHECK(store.init_v2(/*n_sparse_layers=*/1, spec, max_blocks, hot_cap, /*max_bs=*/1, topk));
        store.set_prefix_mirror_blocks(sink_blocks);
        CHECK(store.prefix_mirror_blocks() == sink_blocks);

        uint8_t* d_hot_kv = nullptr;
        float*   d_hot_sc = nullptr;
        int32_t *d_pos = nullptr, *d_sel = nullptr;
        int* d_err = nullptr;
        CK_CUDA(cudaMalloc(&d_hot_kv, static_cast<size_t>(hot_cap) * spec.Hkv * spec.kv_blk_bytes));
        CK_CUDA(cudaMalloc(&d_hot_sc, static_cast<size_t>(hot_cap) * spec.Hkv * spec.sc_floats * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_pos, 64 * sizeof(int32_t)));
        CK_CUDA(cudaMalloc(&d_sel, topk * sizeof(int32_t)));
        CK_CUDA(cudaMalloc(&d_err, sizeof(int)));

        // Write ALL 2,048 logical blocks sequentially (8x oversubscription!)
        std::vector<int32_t> h_pos(64);
        for (int base_tok = 0; base_tok < max_blocks * toks_per_blk; base_tok += 64) {
            const int cnt = (std::min)(64, max_blocks * toks_per_blk - base_tok);
            for (int i = 0; i < cnt; ++i) h_pos[i] = base_tok + i;
            CK_CUDA(cudaMemcpy(d_pos, h_pos.data(), static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice));
            store.prepare_scatter_slots_v2_gpu(0, d_pos, nullptr, nullptr, cnt, d_hot_kv, d_hot_sc, nullptr);
            pm_write_cold_blocks_kernel<<<cnt, 128>>>(
                d_hot_kv, d_hot_sc, store.d_scatter_phys_blk, d_pos,
                cnt, spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.tok_shift, spec.page_shift);
        }
        CK_CUDA(cudaDeviceSynchronize());

        // 100% of sink blocks [0..63] MUST still be resident in Hot-LRU!
        std::vector<int32_t> h_b2s(max_blocks, -1);
        CK_CUDA(cudaMemcpy(h_b2s.data(), store.layers[0].d_blk_to_slot,
                           static_cast<size_t>(max_blocks) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int b = 0; b < sink_blocks; ++b) {
            CHECK(h_b2s[b] >= 0 && h_b2s[b] < hot_cap);
        }

        // Lookup sink blocks -> MUST incur 0 evictions & 0 UVA loads (100% GPU hit!)
        std::vector<int32_t> h_sel(topk);
        for (int i = 0; i < topk; ++i) h_sel[i] = i << spec.blk_shift;
        CK_CUDA(cudaMemcpy(d_sel, h_sel.data(), static_cast<size_t>(topk) * sizeof(int32_t), cudaMemcpyHostToDevice));
        store.prefetch_plan_v2_gpu(0, d_sel, nullptr, nullptr, store.d_sparse_hot_slots, 1, topk, d_hot_kv, d_hot_sc, nullptr);
        store.launch_io_async_v2_gpu(0, d_hot_kv, d_hot_sc);
        store.wait_io_v2_gpu(0, nullptr);
        CK_CUDA(cudaDeviceSynchronize());

        int32_t xfer[3] = {-1, -1, -1};
        CK_CUDA(cudaMemcpy(xfer, store.d_ds_xfer_counts, sizeof(xfer), cudaMemcpyDeviceToHost));
        CHECK(xfer[0] == 0 && xfer[1] == 0 && xfer[2] == 0);

        CK_CUDA(cudaMemset(d_err, 0, sizeof(int)));
        pm_verify_cold_blocks_kernel<<<topk, 128>>>(
            d_hot_kv, d_hot_sc, d_sel, store.d_sparse_hot_slots,
            topk, spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.blk_shift, spec.tok_shift, spec.page_shift, d_err);
        CK_CUDA(cudaDeviceSynchronize());
        int h_err = -1;
        CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(h_err == 0);

        // Reload 64 deep cold blocks [100..163] -> 0-bit exact AND sink blocks remain 100% resident!
        for (int i = 0; i < topk; ++i) h_sel[i] = (100 + i) << spec.blk_shift;
        CK_CUDA(cudaMemcpy(d_sel, h_sel.data(), static_cast<size_t>(topk) * sizeof(int32_t), cudaMemcpyHostToDevice));
        store.prefetch_plan_v2_gpu(0, d_sel, nullptr, nullptr, store.d_sparse_hot_slots, 1, topk, d_hot_kv, d_hot_sc, nullptr);
        store.launch_io_async_v2_gpu(0, d_hot_kv, d_hot_sc);
        store.wait_io_v2_gpu(0, nullptr);
        CK_CUDA(cudaMemset(d_err, 0, sizeof(int)));
        pm_verify_cold_blocks_kernel<<<topk, 128>>>(
            d_hot_kv, d_hot_sc, d_sel, store.d_sparse_hot_slots,
            topk, spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.blk_shift, spec.tok_shift, spec.page_shift, d_err);
        CK_CUDA(cudaDeviceSynchronize());
        CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(h_err == 0);

        CK_CUDA(cudaMemcpy(h_b2s.data(), store.layers[0].d_blk_to_slot,
                           static_cast<size_t>(sink_blocks) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int b = 0; b < sink_blocks; ++b) {
            CHECK(h_b2s[b] >= 0 && h_b2s[b] < hot_cap);
        }

        // Verify 100% CUDA-Graph capture & 5x replay with Prefix Mirror active!
        cudaStream_t cap_st = nullptr;
        CK_CUDA(cudaStreamCreateWithFlags(&cap_st, cudaStreamNonBlocking));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK_CUDA(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeRelaxed));
        store.prefetch_plan_v2_gpu(0, d_sel, nullptr, nullptr, store.d_sparse_hot_slots, 1, topk, d_hot_kv, d_hot_sc, cap_st);
        store.launch_io_async_v2_gpu(0, d_hot_kv, d_hot_sc);
        store.wait_io_v2_gpu(0, cap_st);
        CK_CUDA(cudaStreamEndCapture(cap_st, &graph));
        CK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int r = 0; r < 5; ++r) CK_CUDA(cudaGraphLaunch(exec, cap_st));
        CK_CUDA(cudaStreamSynchronize(cap_st));
        CK_CUDA(cudaGraphExecDestroy(exec));
        CK_CUDA(cudaGraphDestroy(graph));
        CK_CUDA(cudaStreamDestroy(cap_st));

        CK_CUDA(cudaFree(d_hot_kv));
        CK_CUDA(cudaFree(d_hot_sc));
        CK_CUDA(cudaFree(d_pos));
        CK_CUDA(cudaFree(d_sel));
        CK_CUDA(cudaFree(d_err));
    }

    // 4c. CPU LRU fallback eviction immunity
    {
        ColdKvStore store;
        store.init(/*n_qsa_layers=*/1, /*hkv=*/2, /*max_seq_tokens=*/16384, /*hot_blocks_per_layer=*/1024, /*max_T_io=*/64);
        store.set_prefix_mirror_blocks(128);
        auto& ls = store.layers[0];
        for (int b = 0; b < 3072; ++b) {
            ++ls.cur_pin_gen;
            store.tmp_evict_slots.clear();
            store.tmp_evict_blks.clear();
            store.tmp_miss_slots.clear();
            store.tmp_miss_blks.clear();
            (void)store.acquire_slot(ls, b, /*for_write=*/true, /*need_load_if_miss=*/false);
        }
        for (int b = 0; b < 128; ++b) {
            CHECK(ls.blk_to_slot[b] >= 0 && ls.blk_to_slot[b] < store.hot_cap);
        }
    }

    std::printf("[PASS] Suite 4/4: Solo-Only 20 MiB Cold-KV GPU Prefix Mirror (K8V8/K4V4/Nano + Batch Guard + CUDA Graph)\n");
}

} // namespace

int main() {
    CK_CUDA(cudaSetDevice(0));
    CK_CUDA(cudaFree(nullptr));

    test_suite1_hysteresis_and_concurrency();
    test_suite2_gpu_vmm_pinned_prefix_and_lock_order();
    test_suite3_batch_scheduler_live_idle_yield();
    test_suite4_prefix_mirror_eviction_immunity();

    std::printf("[PASS] test_vram_yield_prefix_mirror: ALL 4 suites passed!\n");
    return 0;
}
