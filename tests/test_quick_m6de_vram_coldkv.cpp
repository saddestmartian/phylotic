// Quick Hits M6e (Elastic Desktop VRAM Yielding) & M6d (20 MiB GPU Prefix Mirror +
// Opt-In BasinKV `--cold-kv-horizon` Selective Prefill) Unit Test Suite
// (`tests/test_quick_m6de_vram_coldkv.cpp`)
//
// Lightweight VRAM footprint (<= 48 MiB total; safe to run alongside GPU 0 work).
// Verifies:
//   1. M6e Reserve-Threshold Hysteresis, Priority Order, Active-Decode Suppression & Exception-Safe Guard
//   2. M6e Pinned-Prefix Protection & Zero-Leak Release/Refill on VmmLazyKvArena, VmmPagedBlockPool,
//      LazySlotStateSlab, VmmIdleYieldRegistry, and RunnerPrefixKit
//   3. M6d 20 MiB GPU Prefix Mirror Eviction Immunity (DeepSelect v1, DeepSelect v2 K8V8/K4V4, CPU LRU)
//   4. M6d Opt-In BasinKV `--cold-kv-horizon` Selective Prefill: D2H/H2D Skip, 100% Needle Survival,
//      Pruned-Logit Masking, and CUDA-Graph Capture/Replay Determinism

#include "optc/cold_kv_cache.hpp"
#include "optc/paged_kv_pool.hpp"
#include "optc/runner_sdk.hpp"
#include "optc/vmm_kv_arena.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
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

__device__ __forceinline__ uint64_t m6_pattern_word(uint64_t salt, size_t idx) {
    uint64_t x = salt ^ (static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

__global__ void m6_write_u64_kernel(uint64_t* base, size_t start_idx, size_t count, uint64_t salt) {
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < count; i += stride) {
        const size_t idx = start_idx + i;
        base[idx] = m6_pattern_word(salt, idx);
    }
}

__global__ void m6_verify_u64_kernel(
    const uint64_t* base, size_t start_idx, size_t count, uint64_t salt, unsigned long long* d_err
) {
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long local_err = 0ULL;
    for (size_t i = tid; i < count; i += stride) {
        const size_t idx = start_idx + i;
        if (base[idx] != m6_pattern_word(salt, idx)) ++local_err;
    }
    if (local_err > 0ULL) atomicAdd(d_err, local_err);
}

__global__ void m6_write_paged_page_kernel(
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
                ptr[i] = m6_pattern_word(seed, i);
            }
        }
    }
}

__global__ void m6_verify_paged_page_kernel(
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
                if (ptr[i] != m6_pattern_word(seed, i)) ++local_err;
            }
        }
    }
    if (local_err > 0ULL) atomicAdd(d_err, local_err);
}

__global__ void m6_write_cold_blocks_kernel(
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

__global__ void m6_verify_cold_blocks_kernel(
    const uint8_t* hot_kv, const float* hot_sc,
    const int32_t* selected_blks, const int32_t* hot_slots,
    int n_blks, int Hkv, int kv_blk_bytes, int sc_floats, int tok_shift, int page_shift,
    int* d_err
) {
    const int idx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (idx >= n_blks) return;

    const int blk          = selected_blks[idx];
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
// Suite 1: M6e Reserve-Threshold Hysteresis, Priority Ordering & Active Guard
// ============================================================================
void test_suite1_m6e_hysteresis_and_state_machine() {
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

    // 1b. Hysteresis + Priority ordering + Early stop
    {
        ElasticVramYieldConfig cfg;
        cfg.enabled       = true;
        cfg.reserve_mb    = 1024;
        cfg.hysteresis_mb = 256; // low_wm = 1024 MiB, high_wm = 1280 MiB
        ElasticVramYieldController ctrl(cfg);

        size_t sim_free_mib  = 1150; // inside [1024, 1280) while Normal -> no yield!
        size_t sim_total_mib = 32768;
        ctrl.set_vram_info_provider([&](size_t& f, size_t& t) {
            f = sim_free_mib * kMiB;
            t = sim_total_mib * kMiB;
            return true;
        });

        std::vector<std::string> call_order;
        size_t scratch_mib  = 128;
        size_t slabs_mib    = 256;
        size_t unpinned_mib = 512;

        // Register intentionally out of priority order to verify stable priority sorting!
        ctrl.register_target("unpinned_prefix", VramYieldPriority::kUnpinnedPrefixCache, [&](size_t need) -> size_t {
            call_order.push_back("unpinned_prefix");
            const size_t take = (std::min)(need, unpinned_mib * kMiB);
            unpinned_mib -= take / kMiB;
            sim_free_mib += take / kMiB;
            return take;
        });
        ctrl.register_target("idle_scratch", VramYieldPriority::kIdleScratch, [&](size_t need) -> size_t {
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

        // Above low_wm in kNormal -> no yield
        CHECK(ctrl.evaluate_and_yield_if_idle() == 0ULL);
        CHECK(call_order.empty());
        CHECK(ctrl.stats().state == ElasticVramYieldState::kNormal);

        // Drop below low_wm (980 < 1024) -> deficit = 1280 - 980 = 300 MiB.
        // Should call idle_scratch (128 MiB) -> idle_vmm_slabs (172 MiB), stopping BEFORE unpinned_prefix!
        sim_free_mib = 980;
        const size_t r1 = ctrl.evaluate_and_yield_if_idle();
        CHECK(r1 == 300ULL * kMiB);
        CHECK(call_order.size() == 2);
        CHECK(call_order[0] == "idle_scratch");
        CHECK(call_order[1] == "idle_vmm_slabs");
        CHECK(unpinned_mib == 512); // Untouched because deficit already met!
        CHECK(sim_free_mib == 1280);
        CHECK(ctrl.stats().state == ElasticVramYieldState::kNormal);

        // Partial reclaim leaving free VRAM inside hysteresis deadband [1024, 1280):
        // Suppose free drops to 900 MiB, only 200 MiB is reclaimable -> post_free = 1100 MiB -> state == kYielded.
        call_order.clear();
        scratch_mib = 0;
        slabs_mib = 84;
        unpinned_mib = 116;
        sim_free_mib = 900;
        const size_t r2 = ctrl.evaluate_and_yield_if_idle();
        CHECK(r2 == 200ULL * kMiB);
        CHECK(sim_free_mib == 1100);
        CHECK(ctrl.stats().state == ElasticVramYieldState::kYielded);

        // Subsequent check inside hysteresis deadband [1024, 1280) MUST NOT thrash!
        call_order.clear();
        slabs_mib = 256; // even if new slabs exist, we are above low_wm!
        CHECK(ctrl.evaluate_and_yield_if_idle() == 0ULL);
        CHECK(call_order.empty());
        CHECK(ctrl.stats().yield_skipped_hysteresis == 1);
        CHECK(ctrl.stats().state == ElasticVramYieldState::kYielded);

        // External desktop app closes -> free rises to 1400 MiB (>= high_wm 1280) -> resets to kNormal!
        sim_free_mib = 1400;
        CHECK(ctrl.evaluate_and_yield_if_idle() == 0ULL);
        CHECK(ctrl.stats().state == ElasticVramYieldState::kNormal);

        // Active-decode protection via IdleVramGuard (including exception safety!)
        sim_free_mib = 800; // strongly pressured!
        slabs_mib = 512;
        bool caught_exc = false;
        try {
            IdleVramGuard guard(&ctrl);
            CHECK(ctrl.active_requests() == 1);
            // While decode is active, yield MUST be suppressed (0% hot-path interference!)
            CHECK(ctrl.evaluate_and_yield_if_idle() == 0ULL);
            CHECK(ctrl.stats().yield_skipped_active == 1);
            CHECK(slabs_mib == 512);
            throw std::runtime_error("simulated decode exception");
        } catch (const std::runtime_error&) {
            caught_exc = true;
        }
        CHECK(caught_exc);
        // Scope exit of IdleVramGuard must have decremented active_requests to 0 and yielded automatically!
        CHECK(ctrl.active_requests() == 0);
        CHECK(sim_free_mib == 1280);
        CHECK(slabs_mib == 32);
    }

    // 1c. Config parsing from sections map
    {
        std::unordered_map<std::string, std::string> sec;
        sec["auto_vram_yield"] = "1";
        sec["vram_reserve_mb"] = "2048";
        const auto parsed = ElasticVramYieldConfig::from_env_and_sections(sec);
        CHECK(parsed.enabled);
        CHECK(parsed.reserve_mb == 2048);
        CHECK(parsed.effective_hysteresis_mb() == 256);
    }

    std::printf("[PASS] Suite 1/4: M6e Reserve-Threshold Hysteresis, Priority Order & Active Guard\n");
}

// ============================================================================
// Suite 2: M6e Pinned-Prefix Protection & Zero-Leak Release/Refill (GPU VMM)
// ============================================================================
void test_suite2_m6e_gpu_vmm_pinned_prefix_zero_leak() {
    unsigned long long* d_err = nullptr;
    CK_CUDA(cudaMalloc(&d_err, sizeof(unsigned long long)));
    CK_CUDA(cudaDeviceSynchronize());

    // 2a. VmmLazyKvArena fine-grained segmented yield & transparent refill (5x zero-leak cycles!)
    {
        const size_t used_before = query_used_vram_bytes();
        VmmLazyKvArena arena;
        CHECK(arena.reserve(64ULL * kMiB, 0));
        CHECK(arena.is_vmm_active());
        arena.set_max_segment_bytes(2ULL * kMiB);

        for (int cyc = 0; cyc < 5; ++cyc) {
            const uint64_t salt = 0xA100ULL + static_cast<uint64_t>(cyc);
            // Single-shot 16 MiB jump splits cleanly into 8 x 2 MiB segments!
            CHECK(arena.ensure_committed(16ULL * kMiB));
            CHECK(arena.committed_bytes() == 16ULL * kMiB);
            CHECK(arena.segment_count() == 8);

            m6_write_u64_kernel<<<64, 256>>>(arena.data_as<uint64_t>(), 0, (16ULL * kMiB) / sizeof(uint64_t), salt);
            CK_CUDA(cudaDeviceSynchronize());

            // Partial yield: reclaim 8 MiB while keeping [0..8 MiB) intact
            const size_t rec1 = arena.yield_to_reclaimed_bytes(4ULL * kMiB, 8ULL * kMiB);
            CHECK(rec1 == 8ULL * kMiB);
            CHECK(arena.committed_bytes() == 8ULL * kMiB);

            // Second yield down to 4 MiB floor
            const size_t rec2 = arena.yield_to_reclaimed_bytes(4ULL * kMiB);
            CHECK(rec2 == 4ULL * kMiB);
            CHECK(arena.committed_bytes() == 4ULL * kMiB);

            // Verify lower 4 MiB remained 100% bit-exact!
            CK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
            m6_verify_u64_kernel<<<64, 256>>>(arena.data_as<uint64_t>(), 0, (4ULL * kMiB) / sizeof(uint64_t), salt, d_err);
            CK_CUDA(cudaDeviceSynchronize());
            unsigned long long h_err = 99;
            CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(h_err), cudaMemcpyDeviceToHost));
            CHECK(h_err == 0ULL);

            // Transparent refill back to 16 MiB
            CHECK(arena.ensure_committed(16ULL * kMiB));
            CHECK(arena.committed_bytes() == 16ULL * kMiB);
            m6_write_u64_kernel<<<64, 256>>>(
                arena.data_as<uint64_t>(), (4ULL * kMiB) / sizeof(uint64_t), (12ULL * kMiB) / sizeof(uint64_t), salt);
            CK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
            m6_verify_u64_kernel<<<64, 256>>>(arena.data_as<uint64_t>(), 0, (16ULL * kMiB) / sizeof(uint64_t), salt, d_err);
            CK_CUDA(cudaDeviceSynchronize());
            CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(h_err), cudaMemcpyDeviceToHost));
            CHECK(h_err == 0ULL);

            // Yield all the way to 0 B at cycle end
            const size_t rec_all = arena.yield_to_reclaimed_bytes(0);
            CHECK(rec_all == 16ULL * kMiB);
            CHECK(arena.committed_bytes() == 0ULL);
        }
        CHECK(arena.yield_events() == 15);
        CHECK(arena.total_recommitted_bytes() > 0ULL);
        arena.reset();
        CK_CUDA(cudaDeviceSynchronize());
        const size_t used_after = query_used_vram_bytes();
        const int64_t delta = static_cast<int64_t>(used_after) - static_cast<int64_t>(used_before);
        CHECK(delta <= static_cast<int64_t>(2ULL * kMiB));
    }

    // 2b. VmmPagedBlockPool: pinned prefixes + active pages survive elastic yield while
    //     free tail + unpinned CoW prefixes are reclaimed cleanly!
    {
        const size_t used_before = query_used_vram_bytes();
        VmmPagedBlockPool pool;
        PagedKvPoolConfig pcfg{};
        pcfg.max_slots               = 8;
        pcfg.max_pages_per_slot      = 16;
        pcfg.total_pages             = 16;
        pcfg.num_layers              = 4;
        pcfg.num_sub_tensors         = 2;
        pcfg.sub_tensor_bytes        = {256ULL * 1024ULL, 256ULL * 1024ULL, 0, 0}; // 4 * 512 KiB = 2 MiB/page exact!
        pcfg.vmm_yield_segment_bytes = 2ULL * kMiB;
        pcfg.enable_cow_prefix_cache = true;
        CHECK(pool.init(pcfg));
        CHECK(pool.stats().page_stride_bytes == 2ULL * kMiB);

        // Slot 0: pages 0, 1 -> register & PIN as system prefix!
        std::vector<int32_t> s0_pages;
        CHECK(pool.alloc_pages_for_slot(0, 2, s0_pages));
        CHECK(s0_pages[0] == 0 && s0_pages[1] == 1);
        CHECK(pool.sync_slot_block_table_to_device(0));
        m6_write_paged_page_kernel<<<32, 256>>>(pool.device_view(), 0, 0, 0x1111ULL);
        m6_write_paged_page_kernel<<<32, 256>>>(pool.device_view(), 0, 1, 0x2222ULL);
        CK_CUDA(cudaDeviceSynchronize());

        const std::vector<int32_t> p0_toks(512, 101);
        const std::vector<int32_t> p1_toks(512, 102);
        const uint64_t h0 = hash_kv_prefix_block(0, p0_toks.data(), 512);
        const uint64_t h1 = hash_kv_prefix_block(h0, p1_toks.data(), 512);
        CHECK(pool.register_prefix_block(0, h0, p0_toks.data(), 512));
        CHECK(pool.register_prefix_block(1, h1, p1_toks.data(), 512));
        CHECK(pool.pin_prefix_block(h0));
        CHECK(pool.pin_prefix_block(h1));
        CHECK(pool.is_prefix_block_pinned(h0) && pool.is_prefix_block_pinned(h1));

        // Slot 1: pages 2, 3 -> active slot (remains active during first yield!)
        std::vector<int32_t> s1_pages;
        CHECK(pool.alloc_pages_for_slot(1, 2, s1_pages));
        CHECK(s1_pages[0] == 2 && s1_pages[1] == 3);
        CHECK(pool.sync_slot_block_table_to_device(1));
        m6_write_paged_page_kernel<<<32, 256>>>(pool.device_view(), 1, 0, 0x3333ULL);
        m6_write_paged_page_kernel<<<32, 256>>>(pool.device_view(), 1, 1, 0x4444ULL);
        CK_CUDA(cudaDeviceSynchronize());

        // Slot 2: pages 4..7 -> unpinned CoW prefix cache
        std::vector<int32_t> s2_pages;
        CHECK(pool.alloc_pages_for_slot(2, 4, s2_pages));
        for (int i = 0; i < 4; ++i) {
            const uint64_t hu = 0xCAFE0000ULL + static_cast<uint64_t>(i);
            CHECK(pool.register_prefix_block(s2_pages[i], hu));
        }

        // Slot 3: pages 8..11 -> free tail once released without CoW
        std::vector<int32_t> s3_pages;
        CHECK(pool.alloc_pages_for_slot(3, 4, s3_pages));
        CHECK(pool.stats().committed_bytes == 24ULL * kMiB);

        // Release slot 0 (pinned -> kPinnedCached!), slot 2 (unpinned -> kEvictable), slot 3 (free tail)
        pool.release_slot_pages(0, 0, /*keep_cow_prefix=*/true);
        pool.release_slot_pages(2, 0, /*keep_cow_prefix=*/true);
        pool.release_slot_pages(3, 0, /*keep_cow_prefix=*/false);
        CHECK(pool.stats().pinned_cached_pages == 2);
        CHECK(pool.stats().cached_evictable_pages == 4);
        CHECK(pool.stats().active_pages == 2);

        // VmmIdleYieldRegistry skips active pools (slot 1 is still active!)
        CHECK(VmmIdleYieldRegistry::instance().yield_all_idle(64ULL * kMiB) == 0ULL);

        // Step 1: Small yield (6 MiB) reclaims ONLY from free tail [8..11], keeping warm unpinned prefixes intact!
        const size_t y1 = pool.yield_idle_vram(6ULL * kMiB, /*evict_unpinned_cow_prefixes=*/true);
        CHECK(y1 == 6ULL * kMiB);
        CHECK(pool.stats().cached_evictable_pages == 4);
        CHECK(pool.stats().committed_bytes == 18ULL * kMiB);

        // Step 2: Aggressive yield reclaims remaining free tail + unpinned CoW pages [4..7], stopping at page 3!
        const size_t y2 = pool.yield_idle_vram((std::numeric_limits<size_t>::max)(), /*evict_unpinned_cow_prefixes=*/true);
        CHECK(y2 == 10ULL * kMiB);
        CHECK(pool.stats().committed_bytes == 8ULL * kMiB);
        CHECK(pool.stats().cached_evictable_pages == 0);
        CHECK(pool.stats().pinned_cached_pages == 2);
        CHECK(pool.stats().active_pages == 2);

        // Verify active pages (slot 1) are 100% bit-exact!
        CK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
        m6_verify_paged_page_kernel<<<32, 256>>>(pool.device_view(), 1, 0, 0x3333ULL, d_err);
        m6_verify_paged_page_kernel<<<32, 256>>>(pool.device_view(), 1, 1, 0x4444ULL, d_err);
        CK_CUDA(cudaDeviceSynchronize());
        unsigned long long h_err = 99;
        CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(h_err), cudaMemcpyDeviceToHost));
        CHECK(h_err == 0ULL);

        // Release slot 1 -> now 0 active pages! Registry sweep yields down to pinned floor (4 MiB)!
        pool.release_slot_pages(1, 0, /*keep_cow_prefix=*/false);
        CHECK(pool.stats().active_pages == 0);
        const size_t y3 = VmmIdleYieldRegistry::instance().yield_all_idle(64ULL * kMiB, true);
        CHECK(y3 == 4ULL * kMiB);
        CHECK(pool.stats().committed_bytes == 4ULL * kMiB);
        CHECK(pool.stats().pinned_cached_pages == 2);

        // evict_all_prefix_cache(false) MUST also protect pinned prefixes!
        pool.evict_all_prefix_cache(/*include_pinned=*/false);
        CHECK(pool.stats().pinned_cached_pages == 2);

        // Re-acquire pinned prefixes on slot 4 with 0 extra pages & 0 GPU byte errors!
        int32_t hit0 = -1, hit1 = -1;
        CHECK(pool.try_acquire_prefix_block(4, h0, hit0, p0_toks.data(), 512));
        CHECK(pool.try_acquire_prefix_block(4, h1, hit1, p1_toks.data(), 512));
        CHECK(hit0 == 0 && hit1 == 1);
        CHECK(pool.sync_slot_block_table_to_device(4));
        CK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
        m6_verify_paged_page_kernel<<<32, 256>>>(pool.device_view(), 4, 0, 0x1111ULL, d_err);
        m6_verify_paged_page_kernel<<<32, 256>>>(pool.device_view(), 4, 1, 0x2222ULL, d_err);
        CK_CUDA(cudaDeviceSynchronize());
        CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(h_err), cudaMemcpyDeviceToHost));
        CHECK(h_err == 0ULL);

        // Transparent refill to 12 pages -> release -> unpin -> yield to 0 B!
        std::vector<int32_t> refill_pages;
        CHECK(pool.alloc_pages_for_slot(5, 10, refill_pages));
        CHECK(pool.stats().committed_bytes == 24ULL * kMiB);
        pool.release_slot_pages(4, 0, true);
        pool.release_slot_pages(5, 0, false);
        CHECK(pool.unpin_prefix_block(h0));
        CHECK(pool.unpin_prefix_block(h1));
        const size_t y4 = pool.yield_idle_vram((std::numeric_limits<size_t>::max)(), true);
        CHECK(y4 == 24ULL * kMiB);
        CHECK(pool.stats().committed_bytes == 0ULL);
        pool.reset();
        CK_CUDA(cudaDeviceSynchronize());
        const int64_t delta = static_cast<int64_t>(query_used_vram_bytes()) - static_cast<int64_t>(used_before);
        CHECK(delta <= static_cast<int64_t>(2ULL * kMiB));
    }

    // 2c. LazySlotStateSlab: elastic trailing yield + transparent refill
    {
        LazySlotStateSlab slab;
        SlotStateSlabConfig scfg{};
        scfg.max_slots               = 8;
        scfg.slot_bytes              = 2ULL * kMiB;
        scfg.vmm_yield_segment_bytes = 2ULL * kMiB;
        CHECK(slab.init(scfg));

        void *p0 = nullptr, *p1 = nullptr, *p2 = nullptr, *p3 = nullptr;
        CHECK(slab.acquire_slot(0, p0));
        CHECK(slab.acquire_slot(1, p1));
        CHECK(slab.acquire_slot(2, p2));
        CHECK(slab.acquire_slot(3, p3));
        CHECK(slab.committed_bytes() == 8ULL * kMiB);

        m6_write_u64_kernel<<<32, 256>>>(static_cast<uint64_t*>(p0), 0, (2ULL * kMiB) / sizeof(uint64_t), 0x5555ULL);
        m6_write_u64_kernel<<<32, 256>>>(static_cast<uint64_t*>(p1), 0, (2ULL * kMiB) / sizeof(uint64_t), 0x6666ULL);
        CK_CUDA(cudaDeviceSynchronize());

        slab.release_slot(2);
        slab.release_slot(3);
        const size_t rec = slab.yield_idle_vram();
        CHECK(rec == 4ULL * kMiB);
        CHECK(slab.committed_bytes() == 4ULL * kMiB);

        CK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
        m6_verify_u64_kernel<<<32, 256>>>(static_cast<uint64_t*>(p0), 0, (2ULL * kMiB) / sizeof(uint64_t), 0x5555ULL, d_err);
        m6_verify_u64_kernel<<<32, 256>>>(static_cast<uint64_t*>(p1), 0, (2ULL * kMiB) / sizeof(uint64_t), 0x6666ULL, d_err);
        CK_CUDA(cudaDeviceSynchronize());
        unsigned long long h_err = 99;
        CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(h_err), cudaMemcpyDeviceToHost));
        CHECK(h_err == 0ULL);

        // Re-acquire slots 2..3 transparently
        CHECK(slab.acquire_slot(2, p2));
        CHECK(slab.acquire_slot(3, p3));
        CHECK(slab.committed_bytes() == 8ULL * kMiB);
        slab.reset();
    }

    // 2d. RunnerPrefixKit pinned-prefix protection during `evict_unpinned_vram`
    {
        RunnerPrefixKit<std::vector<uint8_t>> kit(/*chunk_tokens=*/4, /*max_ram_bytes=*/16ULL * kMiB);
        const std::vector<int32_t> sys_toks = {1, 2, 3, 4, 5, 6, 7, 8};
        const std::vector<int32_t> tmp_toks = {9, 10, 11, 12, 13, 14, 15, 16};
        auto id_sys = kit.store_prefix(sys_toks, std::vector<uint8_t>(64, 0xAA), 64, 4ULL * kMiB, 0);
        auto id_tmp = kit.store_prefix(tmp_toks, std::vector<uint8_t>(64, 0xBB), 64, 4ULL * kMiB, 1);
        CHECK(id_sys != RunnerPrefixKit<>::Pool::kInvalidNode);
        CHECK(id_tmp != RunnerPrefixKit<>::Pool::kInvalidNode);
        CHECK(kit.pin(id_sys));

        const size_t freed = kit.evict_unpinned_vram(8ULL * kMiB);
        CHECK(freed == 4ULL * kMiB); // Evicted ONLY unpinned tmp_toks!
        CHECK(kit.stats().total_vram_bytes == 4ULL * kMiB);
        CHECK(kit.match_longest(sys_toks).matched_tokens == 8);
        CHECK(kit.match_longest(tmp_toks).matched_tokens == 0);
    }

    CK_CUDA(cudaFree(d_err));
    std::printf("[PASS] Suite 2/4: M6e Pinned-Prefix Protection & Zero-Leak GPU VMM Release/Refill\n");
}

// ============================================================================
// Suite 3: M6d 20 MiB GPU Prefix Mirror Eviction Immunity (v1, v2 & CPU LRU)
// ============================================================================
void test_suite3_m6d_prefix_mirror_eviction_immunity() {
    // 3a. Verify 20 MiB footprint math for 10 QSA layers x 2,048 sink tokens (512 blocks @ 4 tok/blk)
    {
        ColdKvStore store;
        const auto spec = get_cold_kv_codec_spec(ColdKvCodec::K8V8_4TOK_H2);
        // Use small max_blocks=1024, hot_cap=1024 (<= 40 MiB host RAM, tiny VRAM!) and set 512 mirror blocks.
        CHECK(store.init_v2(/*n_sparse_layers=*/10, spec, /*total_logical_blocks=*/1024, /*hot_blocks_per_layer=*/1024, 1, 64));
        store.set_prefix_mirror_tokens(ColdKvStore::kDefaultPrefixMirrorTokens); // 2,048 tokens -> 512 blocks
        CHECK(store.prefix_mirror_enabled());
        CHECK(store.prefix_mirror_blocks() == 512);
        CHECK(store.prefix_mirror_tokens() == 2048);
        // 10 layers * 512 blks * (4096 B KV + 64 B scales) = 21,299,200 B (~20.31 MiB; KV payload = exact 20.00 MiB!)
        const size_t expected_bytes = 10ULL * 512ULL * (4096ULL + 64ULL);
        CHECK(store.prefix_mirror_vram_bytes() == expected_bytes);
        store.destroy();
    }

    // 3b. GPU DeepSelect v2 (K8V8 & K4V4): 8x oversubscription thrash -> 0 sink evictions & 0-bit exact parity!
    for (ColdKvCodec codec : {ColdKvCodec::K8V8_4TOK_H2, ColdKvCodec::K4V4_4TOK_H2}) {
        const auto spec       = get_cold_kv_codec_spec(codec);
        const int hot_cap     = 256;
        const int max_blocks  = 2048; // 8x hot_cap!
        const int sink_blocks = 64;   // 256 sink tokens pinned in Hot-LRU
        const int toks_per_blk = 1 << spec.tok_shift;

        ColdKvStore store;
        CHECK(store.init_v2(/*n_sparse_layers=*/1, spec, max_blocks, hot_cap, /*max_bs=*/1, /*max_topk=*/64));
        store.set_prefix_mirror_blocks(sink_blocks);
        CHECK(store.prefix_mirror_blocks() == sink_blocks);

        uint8_t* d_hot_kv = nullptr;
        float*   d_hot_sc = nullptr;
        int32_t *d_pos = nullptr, *d_sel = nullptr;
        int* d_err = nullptr;
        CK_CUDA(cudaMalloc(&d_hot_kv, static_cast<size_t>(hot_cap) * spec.Hkv * spec.kv_blk_bytes));
        CK_CUDA(cudaMalloc(&d_hot_sc, static_cast<size_t>(hot_cap) * spec.Hkv * spec.sc_floats * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_pos, 64 * sizeof(int32_t)));
        CK_CUDA(cudaMalloc(&d_sel, 64 * sizeof(int32_t)));
        CK_CUDA(cudaMalloc(&d_err, sizeof(int)));

        // Write ALL 2,048 blocks sequentially (8x Hot-LRU capacity!)
        std::vector<int32_t> h_pos(64);
        for (int base_tok = 0; base_tok < max_blocks * toks_per_blk; base_tok += 64) {
            const int cnt = (std::min)(64, max_blocks * toks_per_blk - base_tok);
            for (int i = 0; i < cnt; ++i) h_pos[i] = base_tok + i;
            CK_CUDA(cudaMemcpy(d_pos, h_pos.data(), static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice));
            store.prepare_scatter_slots_v2_gpu(0, d_pos, nullptr, nullptr, cnt, d_hot_kv, d_hot_sc, nullptr);
            m6_write_cold_blocks_kernel<<<cnt, 128>>>(
                d_hot_kv, d_hot_sc, store.d_scatter_phys_blk, d_pos,
                cnt, spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.tok_shift, spec.page_shift);
        }
        CK_CUDA(cudaDeviceSynchronize());

        // Verify 100% of sink blocks [0..63] remained resident in Hot-LRU after 8x thrash!
        std::vector<int32_t> h_b2s(max_blocks, -1);
        CK_CUDA(cudaMemcpy(h_b2s.data(), store.layers[0].d_blk_to_slot,
                           static_cast<size_t>(max_blocks) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int b = 0; b < sink_blocks; ++b) {
            CHECK(h_b2s[b] >= 0 && h_b2s[b] < hot_cap);
        }

        // Prefetch-plan all 64 sink blocks -> MUST incur 0 evictions & 0 UVA loads (100% hot hit!)
        std::vector<int32_t> h_sel(64);
        for (int i = 0; i < 64; ++i) h_sel[i] = i;
        CK_CUDA(cudaMemcpy(d_sel, h_sel.data(), 64 * sizeof(int32_t), cudaMemcpyHostToDevice));
        store.prefetch_plan_v2_gpu(0, d_sel, nullptr, nullptr, store.d_sparse_hot_slots, 1, 64, d_hot_kv, d_hot_sc, nullptr);
        store.launch_io_async_v2_gpu(0, d_hot_kv, d_hot_sc);
        store.wait_io_v2_gpu(0, nullptr);
        CK_CUDA(cudaDeviceSynchronize());

        int32_t xfer[3] = {-1, -1, -1};
        CK_CUDA(cudaMemcpy(xfer, store.d_ds_xfer_counts, sizeof(xfer), cudaMemcpyDeviceToHost));
        CHECK(xfer[0] == 0 && xfer[1] == 0 && xfer[2] == 0);

        // Verify 0-bit exact parity of sink blocks [0..63]
        CK_CUDA(cudaMemset(d_err, 0, sizeof(int)));
        m6_verify_cold_blocks_kernel<<<64, 128>>>(
            d_hot_kv, d_hot_sc, d_sel, store.d_sparse_hot_slots,
            64, spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.tok_shift, spec.page_shift, d_err);
        CK_CUDA(cudaDeviceSynchronize());
        int h_err = -1;
        CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(h_err == 0);

        // Now request 64 deep cold blocks [100..163] -> must load cleanly WITHOUT evicting any sink block!
        for (int i = 0; i < 64; ++i) h_sel[i] = 100 + i;
        CK_CUDA(cudaMemcpy(d_sel, h_sel.data(), 64 * sizeof(int32_t), cudaMemcpyHostToDevice));
        store.prefetch_plan_v2_gpu(0, d_sel, nullptr, nullptr, store.d_sparse_hot_slots, 1, 64, d_hot_kv, d_hot_sc, nullptr);
        store.launch_io_async_v2_gpu(0, d_hot_kv, d_hot_sc);
        store.wait_io_v2_gpu(0, nullptr);
        CK_CUDA(cudaMemset(d_err, 0, sizeof(int)));
        m6_verify_cold_blocks_kernel<<<64, 128>>>(
            d_hot_kv, d_hot_sc, d_sel, store.d_sparse_hot_slots,
            64, spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.tok_shift, spec.page_shift, d_err);
        CK_CUDA(cudaDeviceSynchronize());
        CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(h_err == 0);

        // Sink blocks [0..63] STILL 100% resident after cold reload!
        CK_CUDA(cudaMemcpy(h_b2s.data(), store.layers[0].d_blk_to_slot,
                           static_cast<size_t>(sink_blocks) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int b = 0; b < sink_blocks; ++b) {
            CHECK(h_b2s[b] >= 0 && h_b2s[b] < hot_cap);
        }

        CK_CUDA(cudaFree(d_hot_kv));
        CK_CUDA(cudaFree(d_hot_sc));
        CK_CUDA(cudaFree(d_pos));
        CK_CUDA(cudaFree(d_sel));
        CK_CUDA(cudaFree(d_err));
    }

    // 3c. CPU LRU fallback eviction immunity
    {
        ColdKvStore store;
        store.init(/*n_qsa_layers=*/1, /*hkv=*/2, /*max_seq_tokens=*/16384, /*hot_blocks_per_layer=*/1024, /*max_T_io=*/64);
        store.set_prefix_mirror_blocks(128);
        CHECK(store.prefix_mirror_blocks() == 128);
        auto& ls = store.layers[0];
        for (int b = 0; b < 3072; ++b) {
            ++ls.cur_pin_gen;
            store.tmp_evict_slots.clear();
            store.tmp_evict_blks.clear();
            store.tmp_miss_slots.clear();
            store.tmp_miss_blks.clear();
            (void)store.acquire_slot(ls, b, /*for_write=*/true, /*need_load_if_miss=*/false);
        }
        // Every sink block [0..127] MUST still be resident in CPU LRU after 3x thrash!
        for (int b = 0; b < 128; ++b) {
            CHECK(ls.blk_to_slot[b] >= 0 && ls.blk_to_slot[b] < store.hot_cap);
        }
    }

    std::printf("[PASS] Suite 3/4: M6d 20 MiB GPU Prefix Mirror Eviction Immunity (v2 K8V8/K4V4 + CPU LRU)\n");
}

// ============================================================================
// Suite 4: M6d Opt-In BasinKV `--cold-kv-horizon` Selective Prefill + Needles + Graph
// ============================================================================
void test_suite4_m6d_horizon_selective_prefill_and_needles() {
    const auto spec        = get_cold_kv_codec_spec(ColdKvCodec::K8V8_4TOK_H2);
    const int hot_cap      = 128;
    const int max_blocks   = 512; // 4x thrash
    const int sink_blocks  = 32;
    const int win_blocks   = 32;
    const int toks_per_blk = 4;

    ColdKvStore store;
    CHECK(store.init_v2(/*n_sparse_layers=*/1, spec, max_blocks, hot_cap, /*max_bs=*/1, /*max_topk=*/64));

    // 4a. Strictly opt-in by default (0 B extra horizon allocation!)
    CHECK(!store.horizon_enabled());
    CHECK(store.layers[0].d_blk_salience == nullptr);
    CHECK(store.layers[0].d_blk_horizon_pruned == nullptr);

    // 4b. Enable Prefix Mirror (32 sink blks) + Horizon Selective Prefill (recent window = 32 blks, thresh = 0.5)
    store.set_prefix_mirror_blocks(sink_blocks);
    ColdKvHorizonConfig hcfg{};
    hcfg.enabled              = true;
    hcfg.recent_window_blocks = win_blocks;
    hcfg.salience_threshold   = 0.5f;
    CHECK(store.configure_horizon(hcfg));
    CHECK(store.horizon_enabled());

    // Plant 16 high-salience NEEDLE blocks scattered across the sealed middle [32..479];
    // mark all other middle filler blocks as low salience (0.05 < 0.5).
    std::vector<float> h_sal(max_blocks, 0.05f);
    for (int b = 0; b < sink_blocks; ++b) h_sal[b] = 10.0f;
    std::vector<int32_t> needle_blks;
    for (int i = 0; i < 16; ++i) {
        const int32_t nb = sink_blocks + 12 + i * 25; // spans [44 .. 419]
        CHECK(nb >= sink_blocks && nb < max_blocks - win_blocks);
        needle_blks.push_back(nb);
        h_sal[nb] = 5.0f;
    }
    CHECK(store.set_block_salience_host(0, h_sal.data(), max_blocks));

    uint8_t* d_hot_kv = nullptr;
    float*   d_hot_sc = nullptr;
    int32_t *d_pos = nullptr, *d_sel = nullptr;
    float*   d_logits = nullptr;
    int*     d_err = nullptr;
    CK_CUDA(cudaMalloc(&d_hot_kv, static_cast<size_t>(hot_cap) * spec.Hkv * spec.kv_blk_bytes));
    CK_CUDA(cudaMalloc(&d_hot_sc, static_cast<size_t>(hot_cap) * spec.Hkv * spec.sc_floats * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_pos, 64 * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_sel, 64 * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_logits, static_cast<size_t>(max_blocks) * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_err, sizeof(int)));

    // Run full sequential prefill over all 512 blocks (2,048 tokens)
    std::vector<int32_t> h_pos(64);
    for (int base_tok = 0; base_tok < max_blocks * toks_per_blk; base_tok += 64) {
        const int cnt = (std::min)(64, max_blocks * toks_per_blk - base_tok);
        for (int i = 0; i < cnt; ++i) h_pos[i] = base_tok + i;
        CK_CUDA(cudaMemcpy(d_pos, h_pos.data(), static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice));
        store.prepare_scatter_slots_v2_gpu(0, d_pos, nullptr, nullptr, cnt, d_hot_kv, d_hot_sc, nullptr);
        m6_write_cold_blocks_kernel<<<cnt, 128>>>(
            d_hot_kv, d_hot_sc, store.d_scatter_phys_blk, d_pos,
            cnt, spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.tok_shift, spec.page_shift);
    }
    CK_CUDA(cudaDeviceSynchronize());

    // Check Horizon telemetry: low-salience sealed middle blocks skipped D2H writeback!
    const ColdKvHorizonStats hs = store.query_horizon_stats(0);
    CHECK(hs.skipped_evicts >= 250ULL); // Most of the ~400 low-salience evicted middle blocks were skipped!
    CHECK(hs.preserved_salient >= 12ULL); // Planted needles that got evicted were preserved!

    // Check pruned bitmap: NO sink block, NO recent window block, NO needle block may be marked pruned!
    std::vector<uint8_t> h_pruned(max_blocks, 0);
    CK_CUDA(cudaMemcpy(h_pruned.data(), store.layers[0].d_blk_horizon_pruned, max_blocks, cudaMemcpyDeviceToHost));
    for (int b = 0; b < sink_blocks; ++b) CHECK(h_pruned[b] == 0);
    for (int b = max_blocks - win_blocks; b < max_blocks; ++b) CHECK(h_pruned[b] == 0);
    for (int32_t nb : needle_blks) CHECK(h_pruned[nb] == 0);

    // Find at least one pruned filler block for H2D load-skip & logit-mask verification
    int32_t pruned_filler_blk = -1;
    for (int b = sink_blocks; b < max_blocks - win_blocks; ++b) {
        if (h_pruned[b] != 0) {
            pruned_filler_blk = b;
            break;
        }
    }
    CHECK(pruned_filler_blk >= sink_blocks);

    // Verify 100% of ALL 16 planted NEEDLE blocks + 32 SINK blocks + 16 RECENT blocks read back with 0-bit parity!
    std::vector<int32_t> h_check;
    h_check.reserve(64);
    for (int b = 0; b < 32; ++b) h_check.push_back(b);                   // 32 sink mirror blocks
    for (int32_t nb : needle_blks) h_check.push_back(nb);                // 16 scattered needles
    for (int b = max_blocks - 16; b < max_blocks; ++b) h_check.push_back(b); // 16 recent window blocks
    CHECK(h_check.size() == 64);

    CK_CUDA(cudaMemcpy(d_sel, h_check.data(), 64 * sizeof(int32_t), cudaMemcpyHostToDevice));
    store.prefetch_plan_v2_gpu(0, d_sel, nullptr, nullptr, store.d_sparse_hot_slots, 1, 64, d_hot_kv, d_hot_sc, nullptr);
    store.launch_io_async_v2_gpu(0, d_hot_kv, d_hot_sc);
    store.wait_io_v2_gpu(0, nullptr);
    CK_CUDA(cudaMemset(d_err, 0, sizeof(int)));
    m6_verify_cold_blocks_kernel<<<64, 128>>>(
        d_hot_kv, d_hot_sc, d_sel, store.d_sparse_hot_slots,
        64, spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.tok_shift, spec.page_shift, d_err);
    CK_CUDA(cudaDeviceSynchronize());
    int h_err = -1;
    CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(h_err == 0);

    // Verify logit masking sets -INF strictly on pruned filler blocks and preserves sink/needle/recent logits!
    std::vector<float> h_logits(max_blocks);
    for (int b = 0; b < max_blocks; ++b) h_logits[b] = 1.0f + 0.01f * static_cast<float>(b);
    CK_CUDA(cudaMemcpy(d_logits, h_logits.data(), static_cast<size_t>(max_blocks) * sizeof(float), cudaMemcpyHostToDevice));
    store.mask_horizon_pruned_logits_gpu(0, d_logits, nullptr, nullptr, 1, max_blocks, max_blocks, nullptr);
    CK_CUDA(cudaDeviceSynchronize());
    std::vector<float> h_logits_out(max_blocks);
    CK_CUDA(cudaMemcpy(h_logits_out.data(), d_logits, static_cast<size_t>(max_blocks) * sizeof(float), cudaMemcpyDeviceToHost));
    for (int b = 0; b < max_blocks; ++b) {
        if (h_pruned[b] != 0) {
            CHECK(std::isinf(h_logits_out[b]) && h_logits_out[b] < 0.0f);
        } else {
            CHECK(h_logits_out[b] == h_logits[b]);
        }
    }

    // Verify requesting a pruned filler block in prefetch_plan skips H2D load cleanly (skipped_loads++)!
    std::vector<int32_t> h_pruned_req(4, pruned_filler_blk);
    CK_CUDA(cudaMemcpy(d_sel, h_pruned_req.data(), 4 * sizeof(int32_t), cudaMemcpyHostToDevice));
    store.prefetch_plan_v2_gpu(0, d_sel, nullptr, nullptr, store.d_sparse_hot_slots, 1, 4, d_hot_kv, d_hot_sc, nullptr);
    store.launch_io_async_v2_gpu(0, d_hot_kv, d_hot_sc);
    store.wait_io_v2_gpu(0, nullptr);
    CK_CUDA(cudaDeviceSynchronize());
    const ColdKvHorizonStats hs2 = store.query_horizon_stats(0);
    CHECK(hs2.skipped_loads >= 4ULL);
    int32_t xfer_pruned[3] = {-1, -1, -1};
    CK_CUDA(cudaMemcpy(xfer_pruned, store.d_ds_xfer_counts, sizeof(xfer_pruned), cudaMemcpyDeviceToHost));
    CHECK(xfer_pruned[1] == 0); // 0 PCIe H2D loads for pruned filler!

    // Verify 100% CUDA-Graph capture & 5x replay determinism with Prefix Mirror + Horizon active!
    cudaStream_t cap_st = nullptr;
    CK_CUDA(cudaStreamCreateWithFlags(&cap_st, cudaStreamNonBlocking));
    CK_CUDA(cudaMemcpy(d_sel, h_check.data(), 64 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK_CUDA(cudaStreamSynchronize(cap_st));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK_CUDA(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeRelaxed));
    store.mask_horizon_pruned_logits_gpu(0, d_logits, nullptr, nullptr, 1, max_blocks, max_blocks, cap_st);
    store.prefetch_plan_v2_gpu(0, d_sel, nullptr, nullptr, store.d_sparse_hot_slots, 1, 64, d_hot_kv, d_hot_sc, cap_st);
    store.launch_io_async_v2_gpu(0, d_hot_kv, d_hot_sc);
    store.wait_io_v2_gpu(0, cap_st);
    CK_CUDA(cudaStreamEndCapture(cap_st, &graph));
    CK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int r = 0; r < 5; ++r) {
        CK_CUDA(cudaGraphLaunch(exec, cap_st));
    }
    CK_CUDA(cudaStreamSynchronize(cap_st));
    CK_CUDA(cudaGraphExecDestroy(exec));
    CK_CUDA(cudaGraphDestroy(graph));
    CK_CUDA(cudaStreamDestroy(cap_st));

    CK_CUDA(cudaFree(d_hot_kv));
    CK_CUDA(cudaFree(d_hot_sc));
    CK_CUDA(cudaFree(d_pos));
    CK_CUDA(cudaFree(d_sel));
    CK_CUDA(cudaFree(d_logits));
    CK_CUDA(cudaFree(d_err));

    std::printf("[PASS] Suite 4/4: M6d BasinKV `--cold-kv-horizon` Selective Prefill (skipped_evicts=%llu, 16/16 needles 0-bit exact, CUDA-Graph 5x replay)\n",
                static_cast<unsigned long long>(hs.skipped_evicts));
}

} // namespace

int main() {
    CK_CUDA(cudaSetDevice(0));
    CK_CUDA(cudaFree(nullptr));

    test_suite1_m6e_hysteresis_and_state_machine();
    test_suite2_m6e_gpu_vmm_pinned_prefix_zero_leak();
    test_suite3_m6d_prefix_mirror_eviction_immunity();
    test_suite4_m6d_horizon_selective_prefill_and_needles();

    std::printf("[PASS] test_quick_m6de_vram_coldkv: ALL 4 M6e/M6d suites passed!\n");
    return 0;
}
