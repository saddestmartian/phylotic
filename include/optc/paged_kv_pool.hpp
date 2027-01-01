#pragma once
// Phylotic v3 D1 — Multi-Slot VMM Paged KV Block Pool & Lazy Slot State Slab
// (`include/optc/paged_kv_pool.hpp`)
//
// ZERO STATIC `nvcuda.dll` IMPORT CONTRACT:
//   All CUDA Driver VMM operations go strictly through `VmmLazyKvArena` (`vmm_kv_arena.hpp`).
//
// Single-Block Multi-Layer Packing:
//   Packs all KV layers + up to 4 sub-tensors per physical 512-token page into ONE contiguous
//   `VmmLazyKvArena`, eliminating `n_layers * 2 MiB` granule waste (e.g., 2 MiB min commit
//   instead of 52 MiB on 13-layer hybrid architectures).

#include "vmm_kv_arena.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <list>
#include <mutex>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace optc {

inline constexpr int    kPagedKvMaxSlots      = 64;
inline constexpr int    kPagedKvPageTokens    = 512;
inline constexpr int    kPagedKvMaxSubTensors = 4;
inline constexpr size_t kPagedKvAlignBytes    = 256ULL;

inline constexpr size_t paged_kv_align_up(size_t n, size_t align = kPagedKvAlignBytes) noexcept {
    return (align <= 1ULL) ? n : ((n + align - 1ULL) & ~(align - 1ULL));
}

inline constexpr size_t paged_kv_align_up_any(size_t n, size_t align) noexcept {
    return (align <= 1ULL) ? n : (((n % align) == 0ULL) ? n : (n + (align - (n % align))));
}

// Deterministic 64-bit chained FNV-1a + SplitMix64 hash for an immutable 512-token prefix block.
// Pass parent_hash = 0 for block 0, or the previous block's hash for block k > 0.
inline uint64_t hash_kv_prefix_block(uint64_t parent_hash, const int32_t* tokens, int n_tokens) noexcept {
    uint64_t h = parent_hash ^ 0xCBF29CE484222325ULL;
    h ^= static_cast<uint64_t>(n_tokens) * 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < n_tokens; ++i) {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) + 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        h ^= x ^ (x >> 31);
        h *= 0x100000001B3ULL;
    }
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    return h;
}

struct PagedKvPoolConfig {
    int    max_slots                  = kPagedKvMaxSlots;   // [1..64]
    int    max_pages_per_slot         = 2048;               // Logical page table width (2048 * 512 = 1M ctx)
    int    total_pages                = 0;                  // Physical pool capacity (0 = derive from vram_budget_bytes)
    int    page_tokens                = kPagedKvPageTokens; // 512
    int    num_layers                 = 1;                  // Number of global/QSA KV layers packed per page
    int    num_sub_tensors            = 2;                  // [1..4], e.g. {kv_q, kv_sc} or {kv_q, kv_sc, idx_k, idx_sc}
    std::array<size_t, kPagedKvMaxSubTensors> sub_tensor_bytes{}; // Per-layer bytes of each sub-tensor for 1 page
    size_t vram_budget_bytes          = 0;                  // Hard physical commit cap (0 = unbounded up to total_pages)
    size_t vmm_chunk_bytes            = VmmLazyKvArena::kDefaultChunkBytes; // 2 MiB
    size_t vmm_yield_segment_bytes    = 0;                  // Optional cap per VMM segment for partial elastic yielding (0 = unbounded)
    int    device                     = 0;
    bool   force_cuda_malloc_fallback = false;
    bool   enable_cow_prefix_cache    = true;
};

struct PagedKvPoolStats {
    int    total_pages            = 0; // Configured pool page capacity
    int    free_pages             = 0; // Immediately free (unmapped or unbound) pages
    int    cached_evictable_pages = 0; // Refcount==0 unpinned CoW prefix blocks retained in LRU cache
    int    pinned_cached_pages    = 0; // Refcount==0 pinned CoW prefix blocks immune to eviction/yielding
    int    active_pages           = 0; // Pages with refcount > 0
    int    leased_pages           = 0; // Journaled pre-charged page leases (always >= active_pages)
    int    committed_pages        = 0; // High-water physical VMM-backed page count
    size_t page_stride_bytes      = 0; // Total bytes per physical page across all layers
    size_t layer_stride_bytes     = 0; // Bytes per layer inside one physical page
    size_t committed_bytes        = 0; // Physical VRAM currently committed by VMM arena
    size_t reserved_bytes         = 0; // Contiguous VA reserved by VMM arena
    size_t vram_budget_bytes      = 0;
    uint64_t cow_hits             = 0;
    uint64_t cow_evictions        = 0;
    uint64_t cow_copies           = 0;
    uint64_t oom_rollbacks        = 0;
    uint64_t yield_events         = 0;
    size_t   yield_reclaimed_bytes = 0;
    bool   using_vmm              = false;
};

// POD device descriptor passed by value into batched CUDA kernels (zero extra indirection!).
struct PagedKvDeviceView {
    uint8_t* pool_base          = nullptr;
    int32_t* d_block_tables     = nullptr; // [max_slots, bt_stride]
    int32_t  bt_stride          = 0;       // == max_pages_per_slot
    int32_t  max_slots          = 0;
    int32_t  num_layers         = 0;
    int32_t  page_tokens        = kPagedKvPageTokens;
    int32_t  num_sub_tensors    = 0;
    uint64_t page_stride_bytes  = 0;
    uint64_t layer_stride_bytes = 0;
    uint64_t sub_offsets[kPagedKvMaxSubTensors] = {0, 0, 0, 0};
    uint64_t sub_bytes[kPagedKvMaxSubTensors]   = {0, 0, 0, 0};

    __host__ __device__ inline int32_t lookup_page(int32_t slot_id, int32_t logical_page) const noexcept {
        return d_block_tables[static_cast<size_t>(slot_id) * static_cast<size_t>(bt_stride) +
                              static_cast<size_t>(logical_page)];
    }

    __host__ __device__ inline uint8_t* page_sub_ptr(
        int32_t phys_page, int32_t layer_idx, int32_t sub_idx
    ) const noexcept {
        return pool_base
             + static_cast<size_t>(phys_page) * static_cast<size_t>(page_stride_bytes)
             + static_cast<size_t>(layer_idx) * static_cast<size_t>(layer_stride_bytes)
             + static_cast<size_t>(sub_offsets[sub_idx]);
    }
};

class VmmPagedBlockPool;
class LazySlotStateSlab;

// Process-wide registry of live `VmmPagedBlockPool` & `LazySlotStateSlab` instances for
// opt-in between-request elastic VRAM yielding (`--auto-vram-yield`).
// Zero overhead during active decode: only queried when `--auto-vram-yield` triggers between requests.
class VmmIdleYieldRegistry {
public:
    static VmmIdleYieldRegistry& instance() noexcept {
        static auto* s_reg = new VmmIdleYieldRegistry();
        return *s_reg;
    }

    void register_pool(VmmPagedBlockPool* p) {
        if (!p) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (std::find(pools_.begin(), pools_.end(), p) == pools_.end()) {
            pools_.push_back(p);
        }
    }

    void unregister_pool(VmmPagedBlockPool* p) noexcept {
        if (!p) return;
        std::lock_guard<std::mutex> lk(mu_);
        pools_.erase(std::remove(pools_.begin(), pools_.end(), p), pools_.end());
    }

    void register_slab(LazySlotStateSlab* s) {
        if (!s) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (std::find(slabs_.begin(), slabs_.end(), s) == slabs_.end()) {
            slabs_.push_back(s);
        }
    }

    void unregister_slab(LazySlotStateSlab* s) noexcept {
        if (!s) return;
        std::lock_guard<std::mutex> lk(mu_);
        slabs_.erase(std::remove(slabs_.begin(), slabs_.end(), s), slabs_.end());
    }

    void register_solo_arena(VmmLazyKvArena* a) {
        VmmSoloArenaRegistry::instance().register_arena(a);
    }

    void unregister_solo_arena(VmmLazyKvArena* a) noexcept {
        VmmSoloArenaRegistry::instance().unregister_arena(a);
    }

    size_t total_reclaimable_idle_bytes(bool include_unpinned_cow_prefixes = true) const;
    size_t yield_all_idle(
        size_t target_reclaim_bytes = (std::numeric_limits<size_t>::max)(),
        bool evict_unpinned_cow_prefixes = true);

private:
    VmmIdleYieldRegistry() = default;
    mutable std::mutex              mu_;
    std::vector<VmmPagedBlockPool*> pools_;
    std::vector<LazySlotStateSlab*> slabs_;
};

class VmmPagedBlockPool {
public:
    VmmPagedBlockPool() = default;
    ~VmmPagedBlockPool() {
        reset();
    }

    VmmPagedBlockPool(const VmmPagedBlockPool&) = delete;
    VmmPagedBlockPool& operator=(const VmmPagedBlockPool&) = delete;

    // Reserve contiguous VA for all layers packed per physical page (0 VRAM committed at init!).
    // Allocates `d_block_tables` (`max_slots * max_pages_per_slot * sizeof(int32_t)`).
    bool init(const PagedKvPoolConfig& cfg) {
        // Strict lock-order invariant: ALWAYS unregister/register outside `mu_` (registry::mu_ -> pool::mu_).
        VmmIdleYieldRegistry::instance().unregister_pool(this);
        bool init_ok = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            reset_locked();
            last_error_.clear();

        if (cfg.max_slots < 1 || cfg.max_slots > kPagedKvMaxSlots) {
            last_error_ = "VmmPagedBlockPool: max_slots must be in [1..64]";
            return false;
        }
        if (cfg.max_pages_per_slot < 1) {
            last_error_ = "VmmPagedBlockPool: max_pages_per_slot must be >= 1";
            return false;
        }
        if (cfg.page_tokens < 1) {
            last_error_ = "VmmPagedBlockPool: page_tokens must be >= 1";
            return false;
        }
        if (cfg.num_layers < 1) {
            last_error_ = "VmmPagedBlockPool: num_layers must be >= 1";
            return false;
        }
        if (cfg.num_sub_tensors < 1 || cfg.num_sub_tensors > kPagedKvMaxSubTensors) {
            last_error_ = "VmmPagedBlockPool: num_sub_tensors must be in [1..4]";
            return false;
        }

        // Compute 256-byte aligned sub-tensor layout per layer, packed across all layers per page.
        size_t layer_cursor = 0;
        std::array<uint64_t, kPagedKvMaxSubTensors> sub_offsets{0, 0, 0, 0};
        std::array<uint64_t, kPagedKvMaxSubTensors> sub_bytes{0, 0, 0, 0};
        for (int s = 0; s < cfg.num_sub_tensors; ++s) {
            const size_t sb = cfg.sub_tensor_bytes[static_cast<size_t>(s)];
            if (sb == 0) {
                last_error_ = "VmmPagedBlockPool: active sub_tensor_bytes must be > 0";
                return false;
            }
            const size_t aligned_sb = paged_kv_align_up(sb, kPagedKvAlignBytes);
            if (aligned_sb < sb || layer_cursor > (std::numeric_limits<size_t>::max)() - aligned_sb) {
                last_error_ = "VmmPagedBlockPool: sub-tensor byte size overflow";
                return false;
            }
            sub_offsets[static_cast<size_t>(s)] = static_cast<uint64_t>(layer_cursor);
            sub_bytes[static_cast<size_t>(s)]   = static_cast<uint64_t>(sb);
            layer_cursor += aligned_sb;
        }

        const size_t layer_stride = paged_kv_align_up(layer_cursor, kPagedKvAlignBytes);
        const size_t layers_u = static_cast<size_t>(cfg.num_layers);
        if (layer_stride == 0 || layers_u > (std::numeric_limits<size_t>::max)() / layer_stride) {
            last_error_ = "VmmPagedBlockPool: page_stride_bytes overflow";
            return false;
        }
        const size_t page_stride = layers_u * layer_stride;

        int derived_pages = cfg.total_pages;
        if (derived_pages < 0) {
            last_error_ = "VmmPagedBlockPool: total_pages must be >= 0";
            return false;
        }
        const size_t max_int_u = static_cast<size_t>((std::numeric_limits<int>::max)());
        if (cfg.vram_budget_bytes > 0ULL) {
            const size_t raw_budget_pages = cfg.vram_budget_bytes / page_stride;
            if (raw_budget_pages == 0ULL) {
                last_error_ = "VmmPagedBlockPool: vram_budget_bytes too small for 1 physical page";
                return false;
            }
            const int raw_cap = static_cast<int>((std::min)(raw_budget_pages, max_int_u));
            if (derived_pages == 0) {
                const size_t chunk = (cfg.vmm_chunk_bytes > 0ULL) ? cfg.vmm_chunk_bytes : VmmLazyKvArena::kDefaultChunkBytes;
                size_t usable_budget = cfg.vram_budget_bytes;
                if (!cfg.force_cuda_malloc_fallback && usable_budget >= chunk) {
                    usable_budget = (usable_budget / chunk) * chunk;
                }
                const size_t count_u = usable_budget / page_stride;
                if (count_u == 0ULL) {
                    last_error_ = "VmmPagedBlockPool: vram_budget_bytes too small for 1 physical page";
                    return false;
                }
                derived_pages = static_cast<int>((std::min)(count_u, max_int_u));
            } else {
                // Clamp BEFORE arena_.reserve() so cudaMalloc fallback NEVER allocates > vram_budget_bytes.
                derived_pages = (std::min)(derived_pages, raw_cap);
            }
        } else if (derived_pages == 0) {
            last_error_ = "VmmPagedBlockPool: either total_pages > 0 or vram_budget_bytes > 0 is required";
            return false;
        }

        const size_t total_pages_u = static_cast<size_t>(derived_pages);
        if (total_pages_u > (std::numeric_limits<size_t>::max)() / page_stride) {
            last_error_ = "VmmPagedBlockPool: total VA reservation overflow";
            return false;
        }
        const size_t reserve_bytes = total_pages_u * page_stride;

        if (!arena_.reserve(reserve_bytes, cfg.device, cfg.force_cuda_malloc_fallback, cfg.vmm_chunk_bytes)) {
            last_error_ = arena_.last_error();
            return false;
        }
        if (cfg.vmm_yield_segment_bytes > 0ULL) {
            arena_.set_max_segment_bytes(cfg.vmm_yield_segment_bytes);
        }

        int effective_pages = derived_pages;
        if (cfg.vram_budget_bytes > 0ULL && arena_.is_vmm_active()) {
            const size_t gran = arena_.granularity_bytes();
            if (cfg.vram_budget_bytes < gran) {
                last_error_ = "VmmPagedBlockPool: vram_budget_bytes (" +
                              std::to_string(cfg.vram_budget_bytes) +
                              ") is smaller than VMM granularity (" +
                              std::to_string(gran) +
                              "); cannot commit even 1 VMM granule within budget";
                arena_.reset();
                return false;
            }
            const size_t usable_vmm = (cfg.vram_budget_bytes / gran) * gran;
            const size_t vmm_pages  = usable_vmm / page_stride;
            if (vmm_pages == 0ULL) {
                last_error_ = "VmmPagedBlockPool: vram_budget_bytes too small for 1 VMM-aligned physical page";
                arena_.reset();
                return false;
            }
            effective_pages = (std::min)(derived_pages, static_cast<int>((std::min)(vmm_pages, max_int_u)));
        }

        const size_t bt_elems = static_cast<size_t>(cfg.max_slots) * static_cast<size_t>(cfg.max_pages_per_slot);
        const size_t bt_bytes = bt_elems * sizeof(int32_t);
        int32_t* d_bt = nullptr;
        cudaError_t ce = cudaMalloc(reinterpret_cast<void**>(&d_bt), bt_bytes);
        if (ce != cudaSuccess || d_bt == nullptr) {
            last_error_ = std::string("VmmPagedBlockPool: cudaMalloc(d_block_tables) failed: ") + cudaGetErrorString(ce);
            arena_.reset();
            return false;
        }
        ce = cudaMemset(d_bt, 0xFF, bt_bytes);
        if (ce != cudaSuccess) {
            last_error_ = std::string("VmmPagedBlockPool: cudaMemset(d_block_tables) failed: ") + cudaGetErrorString(ce);
            (void)cudaFree(d_bt);
            arena_.reset();
            return false;
        }

        cfg_                  = cfg;
        cfg_.total_pages      = effective_pages;
        total_pages_          = effective_pages;
        effective_total_pages_= effective_pages;
        max_slots_            = cfg.max_slots;
        max_pages_per_slot_   = cfg.max_pages_per_slot;
        page_stride_bytes_    = page_stride;
        layer_stride_bytes_   = layer_stride;
        vram_budget_bytes_    = cfg.vram_budget_bytes;
        d_block_tables_       = d_bt;

        h_block_tables_.assign(bt_elems, -1);
        slot_pages_.assign(static_cast<size_t>(max_slots_), {});
        pages_.assign(static_cast<size_t>(total_pages_), PageMeta{});
        free_heap_ = MinHeap{};
        for (int32_t p = 0; p < static_cast<int32_t>(total_pages_); ++p) {
            free_heap_.push(p);
        }
        cow_hash_to_page_.clear();
        cow_lru_.clear();
        leases_.clear();
        next_lease_id_          = 1ULL;
        active_pages_           = 0;
        cached_evictable_pages_ = 0;
        pinned_cached_pages_    = 0;
        cow_hits_               = 0;
        cow_evictions_          = 0;
        cow_copies_             = 0;
        oom_rollbacks_          = 0;
        yield_events_           = 0;
        yield_reclaimed_bytes_  = 0;

        view_ = PagedKvDeviceView{};
        view_.pool_base          = arena_.data_as<uint8_t>();
        view_.d_block_tables     = d_block_tables_;
        view_.bt_stride          = max_pages_per_slot_;
        view_.max_slots          = max_slots_;
        view_.num_layers         = cfg.num_layers;
        view_.page_tokens        = cfg.page_tokens;
        view_.num_sub_tensors    = cfg.num_sub_tensors;
        view_.page_stride_bytes  = static_cast<uint64_t>(page_stride_bytes_);
        view_.layer_stride_bytes = static_cast<uint64_t>(layer_stride_bytes_);
        for (int s = 0; s < kPagedKvMaxSubTensors; ++s) {
            view_.sub_offsets[s] = sub_offsets[static_cast<size_t>(s)];
            view_.sub_bytes[s]   = sub_bytes[static_cast<size_t>(s)];
        }

            valid_.store(true, std::memory_order_release);
            init_ok = true;
        }
        if (init_ok) {
            VmmIdleYieldRegistry::instance().register_pool(this);
        }
        return init_ok;
    }

    void reset() noexcept {
        // Unregister BEFORE acquiring `mu_` so `registry::mu_` is never nested inside `mu_`
        // and any in-flight `yield_all_idle()` finishes before this pool tears down.
        VmmIdleYieldRegistry::instance().unregister_pool(this);
        std::lock_guard<std::mutex> lk(mu_);
        reset_locked();
    }

    bool is_valid() const noexcept {
        return valid_.load(std::memory_order_acquire);
    }

    const std::string& last_error() const noexcept {
        return last_error_;
    }

    PagedKvDeviceView device_view() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return view_;
    }

    PagedKvPoolStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        PagedKvPoolStats s;
        if (!valid_.load(std::memory_order_acquire)) return s;
        s.total_pages            = total_pages_;
        s.free_pages             = static_cast<int>(free_heap_.size());
        s.cached_evictable_pages = cached_evictable_pages_;
        s.pinned_cached_pages    = pinned_cached_pages_;
        s.active_pages           = active_pages_;
        s.leased_pages           = leased_pages_locked();
        s.page_stride_bytes      = page_stride_bytes_;
        s.layer_stride_bytes     = layer_stride_bytes_;
        s.committed_bytes        = arena_.committed_bytes();
        s.reserved_bytes         = arena_.reserved_bytes();
        s.vram_budget_bytes      = vram_budget_bytes_;
        s.committed_pages        = (page_stride_bytes_ > 0)
            ? (std::min)(total_pages_, static_cast<int>(s.committed_bytes / page_stride_bytes_))
            : 0;
        s.cow_hits               = cow_hits_;
        s.cow_evictions          = cow_evictions_;
        s.cow_copies             = cow_copies_;
        s.oom_rollbacks          = oom_rollbacks_;
        s.yield_events           = yield_events_;
        s.yield_reclaimed_bytes  = yield_reclaimed_bytes_;
        s.using_vmm              = arena_.is_vmm_active();
        return s;
    }

    // --- Journaled Lease Accounting (charge BEFORE alloc, release ONLY AFTER physical free) ---
    // Reserves `pages_needed` from `total_pages - leased_pages` atomically.
    // Returns false with zero mutation if insufficient headroom.
    bool try_reserve_lease(int slot_id, int pages_needed, uint64_t& out_lease_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire)) {
            last_error_ = "VmmPagedBlockPool not initialized";
            return false;
        }
        if (slot_id < 0 || slot_id >= max_slots_ || pages_needed < 0) {
            last_error_ = "try_reserve_lease: invalid slot_id or pages_needed";
            return false;
        }
        const int cur_leased = leased_pages_locked();
        const int headroom = effective_total_pages_ - cur_leased;
        if (pages_needed > headroom) {
            last_error_ = "try_reserve_lease: insufficient page headroom";
            return false;
        }
        const uint64_t lid = next_lease_id_++;
        leases_[lid] = LeaseRecord{lid, slot_id, pages_needed, 0};
        out_lease_id = lid;
        return true;
    }

    // Grows an existing lease by `delta_pages` (e.g. decode crossing a 512-token boundary).
    bool try_extend_lease(uint64_t lease_id, int delta_pages) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || lease_id == 0 || delta_pages < 0) {
            last_error_ = "try_extend_lease: invalid state, lease_id, or delta_pages";
            return false;
        }
        auto it = leases_.find(lease_id);
        if (it == leases_.end()) {
            last_error_ = "try_extend_lease: unknown lease_id";
            return false;
        }
        if (delta_pages == 0) return true;
        const int headroom = effective_total_pages_ - leased_pages_locked();
        if (delta_pages > headroom) {
            last_error_ = "try_extend_lease: insufficient page headroom";
            return false;
        }
        it->second.reserved += delta_pages;
        return true;
    }

    // Releases unmaterialized pages (or full lease after slot pages are physically freed).
    void release_lease(uint64_t lease_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (lease_id == 0) return;
        leases_.erase(lease_id);
    }

    // --- Page Allocation, CoW Prefix Sharing, and Free ---
    // Allocates `count` private writable pages (refcount=1) for `slot_id`, appending them to
    // `slot_id`'s block table and `out_pages`. Ensures VMM physical backing via `ensure_committed`.
    // Transactional rollback: on OOM / VMM commit failure, returns ALL popped pages to free_list
    // and leaves slot block table & refcounts completely unchanged.
    bool alloc_pages_for_slot(
        int slot_id,
        int count,
        std::vector<int32_t>& out_pages,
        uint64_t lease_id = 0)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire)) {
            last_error_ = "VmmPagedBlockPool not initialized";
            return false;
        }
        if (slot_id < 0 || slot_id >= max_slots_ || count < 0) {
            last_error_ = "alloc_pages_for_slot: invalid slot_id or count";
            return false;
        }
        if (count == 0) return true;

        auto& slot_vec = slot_pages_[static_cast<size_t>(slot_id)];
        if (count > max_pages_per_slot_ - static_cast<int>(slot_vec.size())) {
            last_error_ = "alloc_pages_for_slot: exceeds max_pages_per_slot";
            ++oom_rollbacks_;
            return false;
        }

        LeaseRecord* lease_ptr = nullptr;
        int lease_unmat = 0;
        if (lease_id != 0) {
            auto lit = leases_.find(lease_id);
            if (lit == leases_.end() || lit->second.slot_id != slot_id) {
                last_error_ = "alloc_pages_for_slot: unknown or mismatched lease_id";
                ++oom_rollbacks_;
                return false;
            }
            lease_ptr = &lit->second;
            lease_unmat = (std::max)(0, lease_ptr->reserved - lease_ptr->materialized);
        }

        // Verify lease/headroom capacity BEFORE mutating anything.
        const int covered_by_lease = (std::min)(count, lease_unmat);
        const int extra_needed     = count - covered_by_lease;
        const int headroom         = effective_total_pages_ - leased_pages_locked();
        if (extra_needed > headroom) {
            last_error_ = "alloc_pages_for_slot: insufficient unleased page headroom";
            ++oom_rollbacks_;
            return false;
        }

        const int64_t physically_available =
            static_cast<int64_t>(free_heap_.size()) + static_cast<int64_t>(cached_evictable_pages_);
        if (static_cast<int64_t>(count) > physically_available) {
            last_error_ = "alloc_pages_for_slot: insufficient free + evictable pages";
            ++oom_rollbacks_;
            return false;
        }

        std::vector<AcquiredCandidate> acquired;
        acquired.reserve(static_cast<size_t>(count));

        for (int i = 0; i < count; ++i) {
            AcquiredCandidate cand;
            if (!acquire_single_page_candidate_locked(cand)) {
                rollback_candidates_locked(acquired);
                ++oom_rollbacks_;
                return false;
            }
            acquired.push_back(std::move(cand));
        }

        // Commit transaction atomically.
        const int base_logical = static_cast<int>(slot_vec.size());
        slot_vec.reserve(slot_vec.size() + static_cast<size_t>(count));
        out_pages.reserve(out_pages.size() + static_cast<size_t>(count));

        for (int i = 0; i < count; ++i) {
            const int32_t pid = acquired[static_cast<size_t>(i)].page_id;
            PageMeta& pm = pages_[static_cast<size_t>(pid)];
            pm.state          = PageState::kActive;
            pm.refcount       = 1;
            pm.pinned         = false;
            pm.has_hash       = false;
            pm.block_hash     = 0;
            pm.block_tokens.clear();
            pm.owner_lease_id = (i < covered_by_lease && lease_ptr != nullptr) ? lease_ptr->lease_id : 0ULL;
            ++active_pages_;

            slot_vec.push_back(pid);
            h_block_tables_[static_cast<size_t>(slot_id) * static_cast<size_t>(max_pages_per_slot_) +
                            static_cast<size_t>(base_logical + i)] = pid;
            out_pages.push_back(pid);
        }

        if (lease_ptr != nullptr && covered_by_lease > 0) {
            lease_ptr->materialized += covered_by_lease;
        }
        return true;
    }

    // Look up an immutable full 512-token prefix block by `block_hash`.
    // On hit: increments refcount (promoting from LRU evictable queue if 0->1), appends page to
    // `slot_id`'s block table, returns true (ZERO new physical page consumed!).
    // When `block_tokens != nullptr && n_tokens > 0` and tokens were stored at registration,
    // verifies exact token-sequence equality to eliminate 64-bit hash collision risk.
    bool try_acquire_prefix_block(
        int slot_id,
        uint64_t block_hash,
        int32_t& out_page_id,
        const int32_t* block_tokens = nullptr,
        int n_tokens = 0)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || !cfg_.enable_cow_prefix_cache) {
            return false;
        }
        if (slot_id < 0 || slot_id >= max_slots_) {
            return false;
        }
        auto& slot_vec = slot_pages_[static_cast<size_t>(slot_id)];
        if (static_cast<int>(slot_vec.size()) >= max_pages_per_slot_) {
            return false;
        }

        auto it = cow_hash_to_page_.find(block_hash);
        if (it == cow_hash_to_page_.end()) {
            return false;
        }
        const int32_t pid = it->second;
        if (pid < 0 || pid >= total_pages_) {
            return false;
        }

        PageMeta& pm = pages_[static_cast<size_t>(pid)];
        if (block_tokens != nullptr && n_tokens > 0 && !pm.block_tokens.empty()) {
            if (pm.block_tokens.size() != static_cast<size_t>(n_tokens) ||
                !std::equal(pm.block_tokens.begin(), pm.block_tokens.end(), block_tokens)) {
                return false;
            }
        }
        if (pm.state == PageState::kEvictable || pm.state == PageState::kPinnedCached) {
            // Promoting refcount 0 -> 1 consumes 1 physical page from cached pool;
            // respect pre-charged leases held by other slots.
            LeaseRecord* slot_lease = find_unmaterialized_lease_for_slot_locked(slot_id);
            if (slot_lease == nullptr && leased_pages_locked() >= effective_total_pages_) {
                return false;
            }
            if (pm.state == PageState::kEvictable) {
                cow_lru_.erase(pm.lru_it);
                --cached_evictable_pages_;
            } else {
                --pinned_cached_pages_;
            }
            pm.state    = PageState::kActive;
            pm.refcount = 1;
            if (slot_lease != nullptr) {
                pm.owner_lease_id = slot_lease->lease_id;
                ++slot_lease->materialized;
            } else {
                pm.owner_lease_id = 0ULL;
            }
            ++active_pages_;
        } else if (pm.state == PageState::kActive && pm.refcount > 0) {
            ++pm.refcount;
        } else {
            return false;
        }

        const int logical_idx = static_cast<int>(slot_vec.size());
        slot_vec.push_back(pid);
        h_block_tables_[static_cast<size_t>(slot_id) * static_cast<size_t>(max_pages_per_slot_) +
                        static_cast<size_t>(logical_idx)] = pid;
        ++cow_hits_;
        out_page_id = pid;
        return true;
    }

    // Register a filled immutable 512-token block (already owned by `slot_id`) into the CoW hash table.
    // Optional `block_tokens`/`n_tokens` enables exact token-sequence collision checks on lookup.
    bool register_prefix_block(
        int32_t page_id,
        uint64_t block_hash,
        const int32_t* block_tokens = nullptr,
        int n_tokens = 0)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || !cfg_.enable_cow_prefix_cache) {
            return false;
        }
        if (page_id < 0 || page_id >= total_pages_) {
            return false;
        }
        PageMeta& pm = pages_[static_cast<size_t>(page_id)];
        if (pm.state != PageState::kActive || pm.refcount <= 0) {
            return false;
        }
        if (pm.has_hash) {
            if (pm.block_hash == block_hash) {
                if (pm.block_tokens.empty() && block_tokens != nullptr && n_tokens > 0) {
                    pm.block_tokens.assign(block_tokens, block_tokens + n_tokens);
                }
                return true;
            }
            if (pm.refcount > 1) return false;
            cow_hash_to_page_.erase(pm.block_hash);
            pm.has_hash   = false;
            pm.block_hash = 0;
            pm.block_tokens.clear();
        }
        auto existing = cow_hash_to_page_.find(block_hash);
        if (existing != cow_hash_to_page_.end()) {
            return (existing->second == page_id);
        }
        pm.has_hash   = true;
        pm.block_hash = block_hash;
        if (block_tokens != nullptr && n_tokens > 0) {
            pm.block_tokens.assign(block_tokens, block_tokens + n_tokens);
        } else {
            pm.block_tokens.clear();
        }
        cow_hash_to_page_[block_hash] = page_id;
        return true;
    }

    // Copy-on-Write guard before mutating `slot_id`'s `logical_page`:
    //   - If refcount == 1: returns existing page_id in-place (0 bytes copied).
    //   - If refcount > 1: allocates a fresh page, copies `page_stride_bytes` asynchronously on
    //     `stream`, decrements old refcount, updates `slot_id`'s block table, returns new page_id.
    // Returns -1 on allocation failure (leaving original mapping intact).
    int32_t ensure_writable_page(
        int slot_id,
        int logical_page,
        cudaStream_t stream = nullptr,
        uint64_t lease_id = 0)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire)) {
            last_error_ = "VmmPagedBlockPool not initialized";
            return -1;
        }
        if (slot_id < 0 || slot_id >= max_slots_) {
            last_error_ = "ensure_writable_page: invalid slot_id";
            return -1;
        }
        auto& slot_vec = slot_pages_[static_cast<size_t>(slot_id)];
        if (logical_page < 0 || logical_page >= static_cast<int>(slot_vec.size())) {
            last_error_ = "ensure_writable_page: logical_page out of range";
            return -1;
        }
        const int32_t old_pid = slot_vec[static_cast<size_t>(logical_page)];
        if (old_pid < 0 || old_pid >= total_pages_) {
            last_error_ = "ensure_writable_page: invalid physical page mapping";
            return -1;
        }

        PageMeta& old_pm = pages_[static_cast<size_t>(old_pid)];
        if (old_pm.state != PageState::kActive || old_pm.refcount <= 0) {
            last_error_ = "ensure_writable_page: page is not active";
            return -1;
        }

        // Fast path: sole owner -> detach from immutable CoW hash table and mutate in-place (0 bytes copied).
        if (old_pm.refcount == 1) {
            if (old_pm.has_hash) {
                cow_hash_to_page_.erase(old_pm.block_hash);
                old_pm.has_hash   = false;
                old_pm.block_hash = 0;
                old_pm.block_tokens.clear();
            }
            old_pm.pinned = false;
            return old_pid;
        }

        // Shared page (refcount > 1): allocate fresh page and async D2D copy.
        LeaseRecord* lease_ptr = nullptr;
        bool use_lease_unmat = false;
        if (lease_id != 0) {
            auto lit = leases_.find(lease_id);
            if (lit == leases_.end() || lit->second.slot_id != slot_id) {
                last_error_ = "ensure_writable_page: unknown or mismatched lease_id";
                ++oom_rollbacks_;
                return -1;
            }
            lease_ptr = &lit->second;
            use_lease_unmat = (lease_ptr->materialized < lease_ptr->reserved);
        }
        if (!use_lease_unmat && leased_pages_locked() >= effective_total_pages_) {
            last_error_ = "ensure_writable_page: insufficient unleased page headroom";
            ++oom_rollbacks_;
            return -1;
        }

        AcquiredCandidate cand;
        if (!acquire_single_page_candidate_locked(cand)) {
            ++oom_rollbacks_;
            return -1;
        }

        const uint8_t* src = arena_.data_as<uint8_t>() + static_cast<size_t>(old_pid) * page_stride_bytes_;
        uint8_t*       dst = arena_.data_as<uint8_t>() + static_cast<size_t>(cand.page_id) * page_stride_bytes_;
        cudaError_t ce = cudaMemcpyAsync(dst, src, page_stride_bytes_, cudaMemcpyDeviceToDevice, stream);
        if (ce != cudaSuccess) {
            std::vector<AcquiredCandidate> single;
            single.push_back(std::move(cand));
            rollback_candidates_locked(single);
            last_error_ = std::string("ensure_writable_page: cudaMemcpyAsync D2D failed: ") + cudaGetErrorString(ce);
            ++oom_rollbacks_;
            return -1;
        }

        const int32_t new_pid = cand.page_id;
        PageMeta& new_pm = pages_[static_cast<size_t>(new_pid)];
        new_pm.state          = PageState::kActive;
        new_pm.refcount       = 1;
        new_pm.pinned         = false;
        new_pm.has_hash       = false;
        new_pm.block_hash     = 0;
        new_pm.block_tokens.clear();
        new_pm.owner_lease_id = (use_lease_unmat && lease_ptr != nullptr) ? lease_ptr->lease_id : 0ULL;
        if (use_lease_unmat && lease_ptr != nullptr) {
            ++lease_ptr->materialized;
        }
        ++active_pages_;

        --old_pm.refcount;
        slot_vec[static_cast<size_t>(logical_page)] = new_pid;
        h_block_tables_[static_cast<size_t>(slot_id) * static_cast<size_t>(max_pages_per_slot_) +
                        static_cast<size_t>(logical_page)] = new_pid;
        ++cow_copies_;
        return new_pid;
    }

    // Release ALL pages owned by `slot_id`. Decrements refcounts; pages reaching 0 either enter
    // the CoW LRU evictable queue (if hashed & keep_cow_prefix) or return immediately to free_list.
    // Releases `lease_id` (if != 0) ONLY AFTER all pages are physically returned/marked evictable.
    void release_slot_pages(int slot_id, uint64_t lease_id = 0, bool keep_cow_prefix = true) {
        std::lock_guard<std::mutex> lk(mu_);
        if (valid_.load(std::memory_order_acquire) && slot_id >= 0 && slot_id < max_slots_) {
            auto& slot_vec = slot_pages_[static_cast<size_t>(slot_id)];
            const size_t row_base = static_cast<size_t>(slot_id) * static_cast<size_t>(max_pages_per_slot_);
            // Iterate in reverse logical order (block N-1 down to block 0) so chained prefix
            // tails enter the LRU front before root blocks and always evict first!
            for (size_t i = slot_vec.size(); i-- > 0;) {
                const int32_t pid = slot_vec[i];
                h_block_tables_[row_base + i] = -1;
                if (pid < 0 || pid >= total_pages_) continue;
                PageMeta& pm = pages_[static_cast<size_t>(pid)];
                if (pm.state == PageState::kActive && pm.refcount > 0) {
                    --pm.refcount;
                    if (pm.refcount == 0) {
                        --active_pages_;
                        if (pm.owner_lease_id != 0ULL) {
                            auto lit = leases_.find(pm.owner_lease_id);
                            if (lit != leases_.end() && lit->second.materialized > 0) {
                                --lit->second.materialized;
                            }
                            pm.owner_lease_id = 0ULL;
                        }
                        if (keep_cow_prefix && cfg_.enable_cow_prefix_cache && pm.has_hash) {
                            if (pm.pinned) {
                                pm.state = PageState::kPinnedCached;
                                ++pinned_cached_pages_;
                            } else {
                                pm.state = PageState::kEvictable;
                                cow_lru_.push_back(pid);
                                pm.lru_it = std::prev(cow_lru_.end());
                                ++cached_evictable_pages_;
                            }
                        } else {
                            if (pm.has_hash) {
                                cow_hash_to_page_.erase(pm.block_hash);
                                pm.has_hash   = false;
                                pm.block_hash = 0;
                                pm.block_tokens.clear();
                            }
                            pm.pinned = false;
                            pm.state  = PageState::kFree;
                            free_heap_.push(pid);
                        }
                    }
                }
            }
            slot_vec.clear();
        }
        if (lease_id != 0) {
            leases_.erase(lease_id);
        }
    }

    // Pin / unpin a registered CoW prefix block so idle VRAM yielding & LRU eviction never evict it.
    bool pin_prefix_block(uint64_t block_hash) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || !cfg_.enable_cow_prefix_cache) return false;
        auto it = cow_hash_to_page_.find(block_hash);
        if (it == cow_hash_to_page_.end()) return false;
        return pin_page_locked(it->second);
    }

    bool unpin_prefix_block(uint64_t block_hash) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || !cfg_.enable_cow_prefix_cache) return false;
        auto it = cow_hash_to_page_.find(block_hash);
        if (it == cow_hash_to_page_.end()) return false;
        return unpin_page_locked(it->second);
    }

    bool pin_page(int32_t page_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire)) return false;
        return pin_page_locked(page_id);
    }

    bool unpin_page(int32_t page_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire)) return false;
        return unpin_page_locked(page_id);
    }

    bool is_prefix_block_pinned(uint64_t block_hash) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire)) return false;
        auto it = cow_hash_to_page_.find(block_hash);
        if (it == cow_hash_to_page_.end()) return false;
        const int32_t pid = it->second;
        return (pid >= 0 && pid < total_pages_) ? pages_[static_cast<size_t>(pid)].pinned : false;
    }

    // Evicts refcount==0 cached prefix blocks back to `free_list_` (for reset / leak checks).
    // Pinned prefixes (`kPinnedCached`) remain protected unless `include_pinned == true`.
    void evict_all_prefix_cache(bool include_pinned = false) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire)) return;
        while (!cow_lru_.empty()) {
            const int32_t pid = cow_lru_.front();
            cow_lru_.pop_front();
            PageMeta& pm = pages_[static_cast<size_t>(pid)];
            if (pm.has_hash) {
                cow_hash_to_page_.erase(pm.block_hash);
                pm.has_hash   = false;
                pm.block_hash = 0;
                pm.block_tokens.clear();
            }
            pm.pinned   = false;
            pm.state    = PageState::kFree;
            pm.refcount = 0;
            free_heap_.push(pid);
            --cached_evictable_pages_;
            ++cow_evictions_;
        }
        if (include_pinned && pinned_cached_pages_ > 0) {
            for (int32_t p = 0; p < total_pages_; ++p) {
                PageMeta& pm = pages_[static_cast<size_t>(p)];
                if (pm.state != PageState::kPinnedCached) continue;
                if (pm.has_hash) {
                    cow_hash_to_page_.erase(pm.block_hash);
                    pm.has_hash   = false;
                    pm.block_hash = 0;
                    pm.block_tokens.clear();
                }
                pm.pinned   = false;
                pm.state    = PageState::kFree;
                pm.refcount = 0;
                free_heap_.push(p);
                --pinned_cached_pages_;
                ++cow_evictions_;
            }
        }
    }

    // Minimum VMM bytes currently protected by active OR pinned-cached pages.
    size_t pinned_protected_vmm_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || !arena_.is_vmm_active()) {
            return 0ULL;
        }
        const int32_t highest_prot = highest_protected_page_locked();
        if (highest_prot < 0) return 0ULL;
        const size_t raw_bytes = (static_cast<size_t>(highest_prot) + 1ULL) * page_stride_bytes_;
        const size_t gran = arena_.granularity_bytes();
        return (gran > 0ULL) ? paged_kv_align_up_any(raw_bytes, gran) : raw_bytes;
    }

    // Physical VMM bytes reclaimable right now without touching active or pinned prefix pages.
    size_t reclaimable_idle_vmm_bytes(
        bool include_unpinned_cow_prefixes = true,
        bool require_zero_active = false
    ) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || !arena_.is_vmm_active()) {
            return 0ULL;
        }
        if (require_zero_active && active_pages_ > 0) {
            return 0ULL;
        }
        const int32_t floor_page = include_unpinned_cow_prefixes
            ? highest_protected_page_locked()
            : highest_used_page_locked();
        const size_t keep_bytes = (floor_page < 0)
            ? 0ULL
            : (static_cast<size_t>(floor_page) + 1ULL) * page_stride_bytes_;
        return arena_.reclaimable_bytes(keep_bytes);
    }

    // Elastic desktop VRAM yield: safely releases trailing free VMM segments and (if needed
    // to meet `target_reclaim_bytes`) unpinned `kEvictable` prefix pages strictly above the highest
    // active or pinned prefix page. Active slots & pinned prefixes stay 100% intact.
    // Caller MUST synchronize GPU streams touching this pool before calling!
    size_t yield_idle_vram(
        size_t target_reclaim_bytes = (std::numeric_limits<size_t>::max)(),
        bool evict_unpinned_cow_prefixes = true,
        bool require_zero_active = false
    ) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || !arena_.is_vmm_active() || target_reclaim_bytes == 0ULL) {
            return 0ULL;
        }
        if (require_zero_active && active_pages_ > 0) {
            return 0ULL;
        }

        const int32_t highest_prot = highest_protected_page_locked();
        int32_t highest_used = highest_used_page_locked();
        auto keep_bytes_for = [this](int32_t page_idx) noexcept -> size_t {
            return (page_idx < 0) ? 0ULL : (static_cast<size_t>(page_idx) + 1ULL) * page_stride_bytes_;
        };

        size_t cur_keep = keep_bytes_for(highest_used);
        if (evict_unpinned_cow_prefixes &&
            arena_.reclaimable_bytes(cur_keep) < target_reclaim_bytes &&
            highest_used > highest_prot)
        {
            for (int32_t p = highest_used; p > highest_prot; --p) {
                PageMeta& pm = pages_[static_cast<size_t>(p)];
                if (pm.state == PageState::kEvictable) {
                    cow_lru_.erase(pm.lru_it);
                    if (pm.has_hash) {
                        cow_hash_to_page_.erase(pm.block_hash);
                        pm.has_hash   = false;
                        pm.block_hash = 0;
                        pm.block_tokens.clear();
                    }
                    pm.pinned   = false;
                    pm.state    = PageState::kFree;
                    pm.refcount = 0;
                    free_heap_.push(p);
                    --cached_evictable_pages_;
                    ++cow_evictions_;

                    highest_used = highest_used_page_locked();
                    cur_keep = keep_bytes_for(highest_used);
                    if (arena_.reclaimable_bytes(cur_keep) >= target_reclaim_bytes) {
                        break;
                    }
                }
            }
        }

        const size_t reclaimed = arena_.yield_to_reclaimed_bytes(cur_keep, target_reclaim_bytes);
        if (reclaimed > 0ULL) {
            ++yield_events_;
            yield_reclaimed_bytes_ += reclaimed;
        }
        return reclaimed;
    }

    // Minimum VMM bytes currently pinned by active (non-evictable) pages (0 when VMM is inactive or idle).
    size_t pinned_active_vmm_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || !arena_.is_vmm_active()) {
            return 0ULL;
        }
        int32_t highest_active = -1;
        for (int32_t p = static_cast<int32_t>(total_pages_) - 1; p >= 0; --p) {
            if (pages_[static_cast<size_t>(p)].state == PageState::kActive) {
                highest_active = p;
                break;
            }
        }
        if (highest_active < 0) return 0ULL;
        const size_t raw_bytes = (static_cast<size_t>(highest_active) + 1ULL) * page_stride_bytes_;
        const size_t gran = arena_.granularity_bytes();
        return (gran > 0ULL) ? paged_kv_align_up_any(raw_bytes, gran) : raw_bytes;
    }

    // Returns true if trimming unused trailing VMM segments would reclaim at least one VMM segment.
    bool has_trimmable_vmm_tail() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || !arena_.is_vmm_active()) {
            return false;
        }
        int32_t highest_used = -1;
        for (int32_t p = static_cast<int32_t>(total_pages_) - 1; p >= 0; --p) {
            if (pages_[static_cast<size_t>(p)].state != PageState::kFree) {
                highest_used = p;
                break;
            }
        }
        const size_t keep_bytes = (highest_used < 0)
            ? 0ULL
            : (static_cast<size_t>(highest_used) + 1ULL) * page_stride_bytes_;
        return arena_.has_trimmable_segments(keep_bytes);
    }

    // Optional shrink: trims trailing uncommitted/unused VMM segments above highest active/cached page.
    // Caller MUST synchronize all GPU streams touching this pool before calling!
    bool trim_unused_vmm_tail() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire)) {
            last_error_ = "VmmPagedBlockPool not initialized";
            return false;
        }
        int32_t highest_used = -1;
        for (int32_t p = static_cast<int32_t>(total_pages_) - 1; p >= 0; --p) {
            if (pages_[static_cast<size_t>(p)].state != PageState::kFree) {
                highest_used = p;
                break;
            }
        }
        const size_t keep_bytes = (highest_used < 0)
            ? 0ULL
            : (static_cast<size_t>(highest_used) + 1ULL) * page_stride_bytes_;
        const bool ok = arena_.trim_to(keep_bytes);
        if (!ok) last_error_ = arena_.last_error();
        return ok;
    }

    // Sync host block tables -> device `d_block_tables_` (full table or single slot row).
    bool sync_slot_block_table_to_device(int slot_id, cudaStream_t stream = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || d_block_tables_ == nullptr) {
            last_error_ = "VmmPagedBlockPool not initialized";
            return false;
        }
        if (slot_id < 0 || slot_id >= max_slots_) {
            last_error_ = "sync_slot_block_table_to_device: invalid slot_id";
            return false;
        }
        const size_t offset = static_cast<size_t>(slot_id) * static_cast<size_t>(max_pages_per_slot_);
        const size_t bytes  = static_cast<size_t>(max_pages_per_slot_) * sizeof(int32_t);
        cudaError_t ce = (stream == nullptr)
            ? cudaMemcpy(d_block_tables_ + offset, h_block_tables_.data() + offset, bytes, cudaMemcpyHostToDevice)
            : cudaMemcpyAsync(d_block_tables_ + offset, h_block_tables_.data() + offset, bytes, cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) {
            last_error_ = std::string("sync_slot_block_table_to_device failed: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    bool sync_all_block_tables_to_device(cudaStream_t stream = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || d_block_tables_ == nullptr) {
            last_error_ = "VmmPagedBlockPool not initialized";
            return false;
        }
        const size_t bytes = h_block_tables_.size() * sizeof(int32_t);
        cudaError_t ce = (stream == nullptr)
            ? cudaMemcpy(d_block_tables_, h_block_tables_.data(), bytes, cudaMemcpyHostToDevice)
            : cudaMemcpyAsync(d_block_tables_, h_block_tables_.data(), bytes, cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) {
            last_error_ = std::string("sync_all_block_tables_to_device failed: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    // Read-only inspection helpers (host-side, thread-safe).
    int32_t page_refcount(int32_t page_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || page_id < 0 || page_id >= total_pages_) {
            return 0;
        }
        return pages_[static_cast<size_t>(page_id)].refcount;
    }

    std::vector<int32_t> slot_block_table_copy(int slot_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || slot_id < 0 || slot_id >= max_slots_) {
            return {};
        }
        return slot_pages_[static_cast<size_t>(slot_id)];
    }

    uint8_t* host_page_sub_ptr(int32_t phys_page, int32_t layer_idx, int32_t sub_idx) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire)) return nullptr;
        if (phys_page < 0 || phys_page >= total_pages_) return nullptr;
        if (layer_idx < 0 || layer_idx >= view_.num_layers) return nullptr;
        if (sub_idx < 0 || sub_idx >= view_.num_sub_tensors) return nullptr;
        return view_.page_sub_ptr(phys_page, layer_idx, sub_idx);
    }

private:
    enum class PageState : uint8_t {
        kFree         = 0,
        kActive       = 1,
        kEvictable    = 2,
        kPinnedCached = 3,
    };

    struct PageMeta {
        int32_t                      refcount       = 0;
        PageState                    state          = PageState::kFree;
        bool                         pinned         = false;
        bool                         has_hash       = false;
        uint64_t                     block_hash     = 0;
        uint64_t                     owner_lease_id = 0;
        std::vector<int32_t>         block_tokens;
        std::list<int32_t>::iterator lru_it{};
    };

    int32_t highest_protected_page_locked() const noexcept {
        for (int32_t p = static_cast<int32_t>(total_pages_) - 1; p >= 0; --p) {
            const PageState st = pages_[static_cast<size_t>(p)].state;
            if (st == PageState::kActive || st == PageState::kPinnedCached) {
                return p;
            }
        }
        return -1;
    }

    int32_t highest_used_page_locked() const noexcept {
        for (int32_t p = static_cast<int32_t>(total_pages_) - 1; p >= 0; --p) {
            if (pages_[static_cast<size_t>(p)].state != PageState::kFree) {
                return p;
            }
        }
        return -1;
    }

    bool pin_page_locked(int32_t pid) {
        if (pid < 0 || pid >= total_pages_) return false;
        PageMeta& pm = pages_[static_cast<size_t>(pid)];
        if (pm.state == PageState::kFree) return false;
        if (pm.pinned) return true;
        pm.pinned = true;
        if (pm.state == PageState::kEvictable) {
            cow_lru_.erase(pm.lru_it);
            --cached_evictable_pages_;
            pm.state = PageState::kPinnedCached;
            ++pinned_cached_pages_;
        }
        return true;
    }

    bool unpin_page_locked(int32_t pid) {
        if (pid < 0 || pid >= total_pages_) return false;
        PageMeta& pm = pages_[static_cast<size_t>(pid)];
        if (pm.state == PageState::kFree) return false;
        if (!pm.pinned) return true;
        pm.pinned = false;
        if (pm.state == PageState::kPinnedCached) {
            --pinned_cached_pages_;
            if (cfg_.enable_cow_prefix_cache && pm.has_hash) {
                pm.state = PageState::kEvictable;
                cow_lru_.push_back(pid);
                pm.lru_it = std::prev(cow_lru_.end());
                ++cached_evictable_pages_;
            } else {
                pm.state = PageState::kFree;
                free_heap_.push(pid);
            }
        }
        return true;
    }

    struct LeaseRecord {
        uint64_t lease_id     = 0;
        int      slot_id      = -1;
        int      reserved     = 0;
        int      materialized = 0;
    };

    struct AcquiredCandidate {
        int32_t              page_id      = -1;
        bool                 from_cow     = false;
        uint64_t             evicted_hash = 0;
        std::vector<int32_t> evicted_tokens;
    };

    using MinHeap = std::priority_queue<int32_t, std::vector<int32_t>, std::greater<int32_t>>;

    int leased_pages_locked() const noexcept {
        int64_t unmat_sum = 0;
        for (const auto& kv : leases_) {
            const int64_t rem = static_cast<int64_t>(kv.second.reserved) -
                                static_cast<int64_t>(kv.second.materialized);
            if (rem > 0) unmat_sum += rem;
        }
        const int64_t total = static_cast<int64_t>(active_pages_) + unmat_sum;
        const int64_t max_i = static_cast<int64_t>((std::numeric_limits<int>::max)());
        return static_cast<int>((std::min)(total, max_i));
    }

    LeaseRecord* find_unmaterialized_lease_for_slot_locked(int slot_id) noexcept {
        for (auto& kv : leases_) {
            if (kv.second.slot_id == slot_id && kv.second.materialized < kv.second.reserved) {
                return &kv.second;
            }
        }
        return nullptr;
    }

    bool ensure_page_committed_locked(int32_t page_id) {
        const size_t needed_bytes = (static_cast<size_t>(page_id) + 1ULL) * page_stride_bytes_;
        if (vram_budget_bytes_ > 0ULL) {
            if (needed_bytes > vram_budget_bytes_) {
                last_error_ = "VmmPagedBlockPool: VRAM budget exceeded";
                return false;
            }
            if (arena_.is_vmm_active()) {
                const size_t target = (std::min)(
                    arena_.reserved_bytes(),
                    paged_kv_align_up_any(needed_bytes, arena_.granularity_bytes()));
                if (target > vram_budget_bytes_) {
                    last_error_ = "VmmPagedBlockPool: physical VMM commit exceeds vram_budget_bytes";
                    return false;
                }
            }
        }
        if (!arena_.ensure_committed(needed_bytes)) {
            last_error_ = arena_.last_error();
            return false;
        }
        return true;
    }

    bool acquire_single_page_candidate_locked(AcquiredCandidate& out) {
        // 1. Prefer lowest-index free page (keeps VMM tail minimal & preserves CoW cache until pressure).
        if (!free_heap_.empty()) {
            const int32_t pid = free_heap_.top();
            if (ensure_page_committed_locked(pid)) {
                free_heap_.pop();
                out = AcquiredCandidate{pid, false, 0ULL, {}};
                return true;
            }
            // If committing a new free page failed (e.g. VRAM budget reached), fall through to evict
            // an already-committed CoW prefix page if available!
        }

        // 2. Evict least-recently-used cached prefix block (already physically committed).
        if (!cow_lru_.empty()) {
            const int32_t pid = cow_lru_.front();
            PageMeta& pm = pages_[static_cast<size_t>(pid)];
            if (!ensure_page_committed_locked(pid)) {
                return false;
            }
            cow_lru_.pop_front();
            const uint64_t old_hash = pm.block_hash;
            std::vector<int32_t> old_tokens = std::move(pm.block_tokens);
            pm.block_tokens.clear();
            if (pm.has_hash) {
                cow_hash_to_page_.erase(old_hash);
                pm.has_hash   = false;
                pm.block_hash = 0;
            }
            pm.state = PageState::kFree;
            --cached_evictable_pages_;
            ++cow_evictions_;
            last_error_.clear();
            out = AcquiredCandidate{pid, true, old_hash, std::move(old_tokens)};
            return true;
        }

        if (last_error_.empty()) {
            last_error_ = "VmmPagedBlockPool: out of physical pages";
        }
        return false;
    }

    void rollback_candidates_locked(std::vector<AcquiredCandidate>& acquired) noexcept {
        for (auto it = acquired.rbegin(); it != acquired.rend(); ++it) {
            const int32_t pid = it->page_id;
            PageMeta& pm = pages_[static_cast<size_t>(pid)];
            if (it->from_cow) {
                pm.state        = PageState::kEvictable;
                pm.refcount     = 0;
                pm.has_hash     = true;
                pm.block_hash   = it->evicted_hash;
                pm.block_tokens = std::move(it->evicted_tokens);
                cow_hash_to_page_[it->evicted_hash] = pid;
                cow_lru_.push_front(pid);
                pm.lru_it = cow_lru_.begin();
                ++cached_evictable_pages_;
                if (cow_evictions_ > 0) --cow_evictions_;
            } else {
                pm.state          = PageState::kFree;
                pm.refcount       = 0;
                pm.has_hash       = false;
                pm.block_hash     = 0;
                pm.block_tokens.clear();
                pm.owner_lease_id = 0;
                free_heap_.push(pid);
            }
        }
    }

    void reset_locked() noexcept {
        valid_.store(false, std::memory_order_release);
        if (d_block_tables_ != nullptr) {
            (void)cudaFree(d_block_tables_);
            d_block_tables_ = nullptr;
        }
        arena_.reset();
        view_ = PagedKvDeviceView{};
        h_block_tables_.clear();
        slot_pages_.clear();
        pages_.clear();
        free_heap_ = MinHeap{};
        cow_hash_to_page_.clear();
        cow_lru_.clear();
        leases_.clear();
        total_pages_            = 0;
        effective_total_pages_  = 0;
        max_slots_              = 0;
        max_pages_per_slot_     = 0;
        page_stride_bytes_      = 0;
        layer_stride_bytes_     = 0;
        vram_budget_bytes_      = 0;
        active_pages_           = 0;
        cached_evictable_pages_ = 0;
        pinned_cached_pages_    = 0;
        next_lease_id_          = 1ULL;
        cow_hits_               = 0;
        cow_evictions_          = 0;
        cow_copies_             = 0;
        oom_rollbacks_          = 0;
        yield_events_           = 0;
        yield_reclaimed_bytes_  = 0;
    }

    mutable std::mutex mu_;
    std::atomic<bool>  valid_{false};
    PagedKvPoolConfig  cfg_{};
    VmmLazyKvArena     arena_{};
    PagedKvDeviceView  view_{};

    int32_t*             d_block_tables_     = nullptr;
    std::vector<int32_t> h_block_tables_;
    std::vector<std::vector<int32_t>> slot_pages_;
    std::vector<PageMeta> pages_;
    MinHeap              free_heap_;

    std::unordered_map<uint64_t, int32_t>     cow_hash_to_page_;
    std::list<int32_t>                        cow_lru_;
    std::unordered_map<uint64_t, LeaseRecord> leases_;

    int      total_pages_            = 0;
    int      effective_total_pages_  = 0;
    int      max_slots_              = 0;
    int      max_pages_per_slot_     = 0;
    size_t   page_stride_bytes_      = 0;
    size_t   layer_stride_bytes_     = 0;
    size_t   vram_budget_bytes_      = 0;
    int      active_pages_           = 0;
    int      cached_evictable_pages_ = 0;
    int      pinned_cached_pages_    = 0;
    uint64_t next_lease_id_          = 1ULL;
    uint64_t cow_hits_               = 0;
    uint64_t cow_evictions_          = 0;
    uint64_t cow_copies_             = 0;
    uint64_t oom_rollbacks_          = 0;
    uint64_t yield_events_           = 0;
    size_t   yield_reclaimed_bytes_  = 0;
    std::string last_error_;
};

// ============================================================================
// LazySlotStateSlab: Per-slot fixed recurrent state (`GDN`/`GDP`/`SWA`/draft rings)
// Lazily VMM-mapped on 1st token -> idle slots cost ~0 VRAM, Slot[0] aliases solo!
// ============================================================================
struct SlotStateSlabConfig {
    int    max_slots                  = kPagedKvMaxSlots; // e.g. 64 for target SWA/GDN, <=16 for draft SWA
    size_t slot_bytes                 = 0;                // Exact bytes per slot (aligned up to 256 B)
    void*  solo_slot0_alias           = nullptr;          // Non-null -> Slot[0] aliases existing solo buffer (0 VMM!)
    size_t vram_budget_bytes          = 0;                // Hard commit cap (0 = unbounded up to max_slots)
    size_t vmm_chunk_bytes            = VmmLazyKvArena::kDefaultChunkBytes;
    size_t vmm_yield_segment_bytes    = 0;                // Optional cap per VMM segment for partial elastic yielding (0 = unbounded)
    int    device                     = 0;
    bool   force_cuda_malloc_fallback = false;
};

struct SlotStateSlabStats {
    int      max_slots             = 0;
    int      active_slots          = 0;
    int      committed_slabs       = 0;
    size_t   slot_stride_bytes     = 0;
    size_t   committed_bytes       = 0;
    size_t   reserved_bytes        = 0;
    uint64_t yield_events          = 0;
    size_t   yield_reclaimed_bytes = 0;
    bool     slot0_aliased         = false;
    bool     using_vmm             = false;
};

class LazySlotStateSlab {
public:
    LazySlotStateSlab() = default;
    ~LazySlotStateSlab() {
        reset();
    }

    LazySlotStateSlab(const LazySlotStateSlab&) = delete;
    LazySlotStateSlab& operator=(const LazySlotStateSlab&) = delete;

    // Reserves VA for dynamic slots (0 physical VRAM committed at boot!).
    // Allocates `d_slot_ptrs_` (`max_slots * sizeof(void*)`, 512 B for 64 slots).
    bool init(const SlotStateSlabConfig& cfg) {
        // Strict lock-order invariant: ALWAYS unregister/register outside `mu_` (registry::mu_ -> slab::mu_).
        VmmIdleYieldRegistry::instance().unregister_slab(this);
        bool init_ok = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            reset_locked();
            last_error_.clear();

        if (cfg.max_slots < 1 || cfg.max_slots > kPagedKvMaxSlots) {
            last_error_ = "LazySlotStateSlab: max_slots must be in [1..64]";
            return false;
        }
        if (cfg.slot_bytes == 0) {
            last_error_ = "LazySlotStateSlab: slot_bytes must be > 0";
            return false;
        }

        const size_t stride = paged_kv_align_up(cfg.slot_bytes, kPagedKvAlignBytes);
        if (stride < cfg.slot_bytes) {
            last_error_ = "LazySlotStateSlab: slot_bytes alignment overflow";
            return false;
        }

        const bool slot0_aliased = (cfg.solo_slot0_alias != nullptr);
        int        dyn_count     = slot0_aliased ? (cfg.max_slots - 1) : cfg.max_slots;

        if (dyn_count > 0) {
            if (cfg.vram_budget_bytes > 0ULL) {
                const size_t max_slabs_raw = cfg.vram_budget_bytes / stride;
                if (max_slabs_raw == 0ULL) {
                    last_error_ = "LazySlotStateSlab: vram_budget_bytes too small for 1 dynamic slot slab";
                    return false;
                }
                // Clamp BEFORE arena_.reserve() so cudaMalloc fallback NEVER allocates > vram_budget_bytes.
                const size_t max_int_u = static_cast<size_t>((std::numeric_limits<int>::max)());
                dyn_count = (std::min)(dyn_count, static_cast<int>((std::min)(max_slabs_raw, max_int_u)));
            }
            const size_t dyn_u = static_cast<size_t>(dyn_count);
            if (dyn_u > (std::numeric_limits<size_t>::max)() / stride) {
                last_error_ = "LazySlotStateSlab: VA reservation overflow";
                return false;
            }
            const size_t reserve_bytes = dyn_u * stride;
            if (!arena_.reserve(reserve_bytes, cfg.device, cfg.force_cuda_malloc_fallback, cfg.vmm_chunk_bytes)) {
                last_error_ = arena_.last_error();
                return false;
            }
            if (cfg.vmm_yield_segment_bytes > 0ULL) {
                arena_.set_max_segment_bytes(cfg.vmm_yield_segment_bytes);
            }
            if (cfg.vram_budget_bytes > 0ULL && arena_.is_vmm_active()) {
                const size_t gran = arena_.granularity_bytes();
                if (cfg.vram_budget_bytes < gran) {
                    last_error_ = "LazySlotStateSlab: vram_budget_bytes (" +
                                  std::to_string(cfg.vram_budget_bytes) +
                                  ") is smaller than VMM granularity (" +
                                  std::to_string(gran) +
                                  "); cannot commit even 1 VMM granule within budget";
                    arena_.reset();
                    return false;
                }
                const size_t usable_vmm = (cfg.vram_budget_bytes / gran) * gran;
                const size_t vmm_slabs  = usable_vmm / stride;
                if (vmm_slabs == 0ULL) {
                    last_error_ = "LazySlotStateSlab: vram_budget_bytes too small for 1 VMM-aligned dynamic slot slab";
                    arena_.reset();
                    return false;
                }
                const size_t max_int_u = static_cast<size_t>((std::numeric_limits<int>::max)());
                dyn_count = (std::min)(dyn_count, static_cast<int>((std::min)(vmm_slabs, max_int_u)));
            }
        } else {
            // 0 dynamic slots (`max_slots == 1 && solo_slot0_alias != nullptr`):
            // 0 VMM reservation, still initialize CUDA context & allocate `d_slot_ptrs_` (1 entry).
            if (cfg.device >= 0) {
                cudaError_t ce = cudaSetDevice(cfg.device);
                if (ce != cudaSuccess) {
                    last_error_ = std::string("LazySlotStateSlab: cudaSetDevice failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
            cudaError_t ce = cudaFree(nullptr);
            if (ce != cudaSuccess) {
                last_error_ = std::string("LazySlotStateSlab: cudaFree(0) context init failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }

        const size_t ptrs_bytes = static_cast<size_t>(cfg.max_slots) * sizeof(void*);
        void** d_ptrs = nullptr;
        cudaError_t ce = cudaMalloc(reinterpret_cast<void**>(&d_ptrs), ptrs_bytes);
        if (ce != cudaSuccess || d_ptrs == nullptr) {
            last_error_ = std::string("LazySlotStateSlab: cudaMalloc(d_slot_ptrs) failed: ") + cudaGetErrorString(ce);
            arena_.reset();
            return false;
        }

        std::vector<void*> h_ptrs(static_cast<size_t>(cfg.max_slots), nullptr);
        if (slot0_aliased) {
            h_ptrs[0] = cfg.solo_slot0_alias;
        }
        ce = cudaMemcpy(d_ptrs, h_ptrs.data(), ptrs_bytes, cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            last_error_ = std::string("LazySlotStateSlab: initial cudaMemcpy(d_slot_ptrs) failed: ") + cudaGetErrorString(ce);
            (void)cudaFree(d_ptrs);
            arena_.reset();
            return false;
        }

        max_slots_          = cfg.max_slots;
        dynamic_slab_count_ = dyn_count;
        slot_stride_bytes_  = stride;
        vram_budget_bytes_  = cfg.vram_budget_bytes;
        slot0_aliased_      = slot0_aliased;
        solo_slot0_alias_   = cfg.solo_slot0_alias;
        d_slot_ptrs_        = d_ptrs;
        h_slot_ptrs_        = std::move(h_ptrs);
        slot_to_slab_.assign(static_cast<size_t>(max_slots_), -1);
        slot_active_.assign(static_cast<size_t>(max_slots_), false);
        slab_in_use_.assign(static_cast<size_t>(dynamic_slab_count_), false);
        free_slabs_ = MinHeap{};
        for (int i = 0; i < dynamic_slab_count_; ++i) {
            free_slabs_.push(i);
        }
        active_slots_          = 0;
        yield_events_          = 0;
        yield_reclaimed_bytes_ = 0;

            valid_.store(true, std::memory_order_release);
            init_ok = true;
        }
        if (init_ok) {
            VmmIdleYieldRegistry::instance().register_slab(this);
        }
        return init_ok;
    }

    void reset() noexcept {
        // Unregister BEFORE acquiring `mu_` so `registry::mu_` is never nested inside `mu_`
        // and any in-flight `yield_all_idle()` finishes before this slab tears down.
        VmmIdleYieldRegistry::instance().unregister_slab(this);
        std::lock_guard<std::mutex> lk(mu_);
        reset_locked();
    }

    bool is_valid() const noexcept {
        return valid_.load(std::memory_order_acquire);
    }

    const std::string& last_error() const noexcept {
        return last_error_;
    }

    SlotStateSlabStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        SlotStateSlabStats s;
        if (!valid_.load(std::memory_order_acquire)) return s;
        s.max_slots             = max_slots_;
        s.active_slots          = active_slots_;
        s.slot_stride_bytes     = slot_stride_bytes_;
        s.yield_events          = yield_events_;
        s.yield_reclaimed_bytes = yield_reclaimed_bytes_;
        s.slot0_aliased         = slot0_aliased_;
        if (dynamic_slab_count_ > 0 && arena_.is_valid()) {
            s.committed_bytes = arena_.committed_bytes();
            s.reserved_bytes  = arena_.reserved_bytes();
            s.using_vmm       = arena_.is_vmm_active();
            s.committed_slabs = (slot_stride_bytes_ > 0ULL)
                ? (std::min)(dynamic_slab_count_, static_cast<int>(s.committed_bytes / slot_stride_bytes_))
                : 0;
        }
        return s;
    }

    // Lazily binds & VMM-commits backing memory for `slot_id` on 1st use.
    // If `slot_id == 0` and `solo_slot0_alias != nullptr`, returns `solo_slot0_alias` with 0 VMM commits.
    // When `max_slots == 1 && solo_slot0_alias != nullptr` (0 dynamic slots), `init()` MUST succeed
    // with 0 VMM reservation while still allocating `d_slot_ptrs_` (1 entry) pointing at `solo_slot0_alias`.
    // Reuses lowest-index freed slab before committing new physical VMM memory.
    //
    // Note: Reused dynamic slabs retain prior slot bytes unless cleared by the caller or
    // `zero_on_acquire == true` (which asynchronously zeroes `slot_stride_bytes_` on `zero_stream`;
    // `solo_slot0_alias` is never zeroed so in-place promotion state stays intact).
    bool acquire_slot(
        int slot_id,
        void*& out_ptr,
        bool zero_on_acquire = false,
        cudaStream_t zero_stream = nullptr)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire)) {
            last_error_ = "LazySlotStateSlab not initialized";
            return false;
        }
        if (slot_id < 0 || slot_id >= max_slots_) {
            last_error_ = "LazySlotStateSlab::acquire_slot: slot_id out of range";
            return false;
        }

        if (slot_id == 0 && slot0_aliased_) {
            if (!slot_active_[0]) {
                slot_active_[0] = true;
                ++active_slots_;
            }
            h_slot_ptrs_[0] = solo_slot0_alias_;
            out_ptr         = solo_slot0_alias_;
            return true;
        }

        if (slot_active_[static_cast<size_t>(slot_id)]) {
            out_ptr = h_slot_ptrs_[static_cast<size_t>(slot_id)];
            return true;
        }

        if (free_slabs_.empty()) {
            last_error_ = "LazySlotStateSlab::acquire_slot: no free slabs remaining";
            return false;
        }

        const int slab_idx = free_slabs_.top();
        const size_t needed_bytes = (static_cast<size_t>(slab_idx) + 1ULL) * slot_stride_bytes_;
        if (vram_budget_bytes_ > 0ULL) {
            if (needed_bytes > vram_budget_bytes_) {
                last_error_ = "LazySlotStateSlab: VRAM budget exceeded";
                return false;
            }
            if (arena_.is_vmm_active()) {
                const size_t target = (std::min)(
                    arena_.reserved_bytes(),
                    paged_kv_align_up_any(needed_bytes, arena_.granularity_bytes()));
                if (target > vram_budget_bytes_) {
                    last_error_ = "LazySlotStateSlab: physical VMM commit exceeds vram_budget_bytes";
                    return false;
                }
            }
        }
        if (!arena_.ensure_committed(needed_bytes)) {
            last_error_ = arena_.last_error();
            return false;
        }

        void* ptr = arena_.data_as<uint8_t>() + static_cast<size_t>(slab_idx) * slot_stride_bytes_;
        if (zero_on_acquire) {
            cudaError_t ce = cudaMemsetAsync(ptr, 0, slot_stride_bytes_, zero_stream);
            if (ce != cudaSuccess) {
                last_error_ = std::string("LazySlotStateSlab::acquire_slot: cudaMemsetAsync zero failed: ") +
                              cudaGetErrorString(ce);
                return false;
            }
        }

        free_slabs_.pop();
        slab_in_use_[static_cast<size_t>(slab_idx)] = true;
        slot_to_slab_[static_cast<size_t>(slot_id)] = slab_idx;
        slot_active_[static_cast<size_t>(slot_id)]  = true;
        ++active_slots_;

        h_slot_ptrs_[static_cast<size_t>(slot_id)] = ptr;
        out_ptr = ptr;
        return true;
    }

    // Releases `slot_id`'s slab index back to the free-list (LIFO/min-index reuse).
    void release_slot(int slot_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || slot_id < 0 || slot_id >= max_slots_) {
            return;
        }
        if (!slot_active_[static_cast<size_t>(slot_id)]) {
            return;
        }
        slot_active_[static_cast<size_t>(slot_id)] = false;
        --active_slots_;

        if (slot_id == 0 && slot0_aliased_) {
            h_slot_ptrs_[0] = solo_slot0_alias_;
            return;
        }

        const int slab_idx = slot_to_slab_[static_cast<size_t>(slot_id)];
        slot_to_slab_[static_cast<size_t>(slot_id)] = -1;
        h_slot_ptrs_[static_cast<size_t>(slot_id)]  = nullptr;
        if (slab_idx >= 0 && slab_idx < dynamic_slab_count_) {
            slab_in_use_[static_cast<size_t>(slab_idx)] = false;
            free_slabs_.push(slab_idx);
        }
    }

    // Live physically committed dynamic slab bytes (noexcept, thread-safe).
    size_t committed_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire)) return 0ULL;
        return arena_.committed_bytes();
    }

    // Returns true if trimming trailing unused dynamic slabs would reclaim at least one VMM segment.
    bool has_trimmable_tail() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || !arena_.is_vmm_active() || dynamic_slab_count_ == 0) {
            return false;
        }
        int highest_used = -1;
        for (int i = dynamic_slab_count_ - 1; i >= 0; --i) {
            if (slab_in_use_[static_cast<size_t>(i)]) {
                highest_used = i;
                break;
            }
        }
        const size_t keep_bytes = (highest_used < 0)
            ? 0ULL
            : (static_cast<size_t>(highest_used) + 1ULL) * slot_stride_bytes_;
        return arena_.has_trimmable_segments(keep_bytes);
    }

    // Physical VMM bytes reclaimable right now without touching active dynamic slabs.
    size_t reclaimable_idle_vmm_bytes(bool require_zero_active = false) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || !arena_.is_vmm_active() || dynamic_slab_count_ == 0) {
            return 0ULL;
        }
        if (require_zero_active && active_slots_ > 0) {
            return 0ULL;
        }
        int highest_used = -1;
        for (int i = dynamic_slab_count_ - 1; i >= 0; --i) {
            if (slab_in_use_[static_cast<size_t>(i)]) {
                highest_used = i;
                break;
            }
        }
        const size_t keep_bytes = (highest_used < 0)
            ? 0ULL
            : (static_cast<size_t>(highest_used) + 1ULL) * slot_stride_bytes_;
        return arena_.reclaimable_bytes(keep_bytes);
    }

    // Elastic desktop VRAM yield: releases trailing unused dynamic VMM segments up to
    // `target_reclaim_bytes`, leaving all active slots 100% intact. Caller must sync GPU streams first!
    size_t yield_idle_vram(
        size_t target_reclaim_bytes = (std::numeric_limits<size_t>::max)(),
        bool require_zero_active = false
    ) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || !arena_.is_vmm_active() ||
            dynamic_slab_count_ == 0 || target_reclaim_bytes == 0ULL) {
            return 0ULL;
        }
        if (require_zero_active && active_slots_ > 0) {
            return 0ULL;
        }
        int highest_used = -1;
        for (int i = dynamic_slab_count_ - 1; i >= 0; --i) {
            if (slab_in_use_[static_cast<size_t>(i)]) {
                highest_used = i;
                break;
            }
        }
        const size_t keep_bytes = (highest_used < 0)
            ? 0ULL
            : (static_cast<size_t>(highest_used) + 1ULL) * slot_stride_bytes_;
        const size_t reclaimed = arena_.yield_to_reclaimed_bytes(keep_bytes, target_reclaim_bytes);
        if (reclaimed > 0ULL) {
            ++yield_events_;
            yield_reclaimed_bytes_ += reclaimed;
        }
        return reclaimed;
    }

    // Releases trailing unused physical VMM segments (caller MUST synchronize GPU streams first!).
    bool trim_unused_tail() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire)) {
            last_error_ = "LazySlotStateSlab not initialized";
            return false;
        }
        if (dynamic_slab_count_ == 0) {
            return true;
        }
        int highest_used = -1;
        for (int i = dynamic_slab_count_ - 1; i >= 0; --i) {
            if (slab_in_use_[static_cast<size_t>(i)]) {
                highest_used = i;
                break;
            }
        }
        const size_t keep_bytes = (highest_used < 0)
            ? 0ULL
            : (static_cast<size_t>(highest_used) + 1ULL) * slot_stride_bytes_;
        const bool ok = arena_.trim_to(keep_bytes);
        if (!ok) last_error_ = arena_.last_error();
        return ok;
    }

    // Sync host slot pointer table -> device `d_slot_ptrs_`.
    bool sync_slot_ptrs_to_device(cudaStream_t stream = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || d_slot_ptrs_ == nullptr) {
            last_error_ = "LazySlotStateSlab not initialized";
            return false;
        }
        const size_t bytes = static_cast<size_t>(max_slots_) * sizeof(void*);
        cudaError_t ce = (stream == nullptr)
            ? cudaMemcpy(d_slot_ptrs_, h_slot_ptrs_.data(), bytes, cudaMemcpyHostToDevice)
            : cudaMemcpyAsync(d_slot_ptrs_, h_slot_ptrs_.data(), bytes, cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) {
            last_error_ = std::string("sync_slot_ptrs_to_device failed: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    void* slot_ptr(int slot_id) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!valid_.load(std::memory_order_acquire) || slot_id < 0 || slot_id >= max_slots_) {
            return nullptr;
        }
        return h_slot_ptrs_[static_cast<size_t>(slot_id)];
    }

    void* const* d_slot_ptrs() const noexcept {
        return d_slot_ptrs_;
    }

    size_t slot_stride_bytes() const noexcept {
        return slot_stride_bytes_;
    }

private:
    using MinHeap = std::priority_queue<int, std::vector<int>, std::greater<int>>;

    void reset_locked() noexcept {
        valid_.store(false, std::memory_order_release);
        if (d_slot_ptrs_ != nullptr) {
            (void)cudaFree(d_slot_ptrs_);
            d_slot_ptrs_ = nullptr;
        }
        arena_.reset();
        h_slot_ptrs_.clear();
        slot_to_slab_.clear();
        slot_active_.clear();
        slab_in_use_.clear();
        free_slabs_            = MinHeap{};
        max_slots_             = 0;
        dynamic_slab_count_    = 0;
        active_slots_          = 0;
        slot_stride_bytes_     = 0;
        vram_budget_bytes_     = 0;
        yield_events_          = 0;
        yield_reclaimed_bytes_ = 0;
        slot0_aliased_         = false;
        solo_slot0_alias_      = nullptr;
    }

    mutable std::mutex mu_;
    std::atomic<bool>  valid_{false};
    VmmLazyKvArena     arena_{};

    void**             d_slot_ptrs_ = nullptr;
    std::vector<void*> h_slot_ptrs_;
    std::vector<int>   slot_to_slab_;
    std::vector<bool>  slot_active_;
    std::vector<bool>  slab_in_use_;
    MinHeap            free_slabs_;

    int         max_slots_             = 0;
    int         dynamic_slab_count_    = 0;
    int         active_slots_          = 0;
    size_t      slot_stride_bytes_     = 0;
    size_t      vram_budget_bytes_     = 0;
    uint64_t    yield_events_          = 0;
    size_t      yield_reclaimed_bytes_ = 0;
    bool        slot0_aliased_         = false;
    void*       solo_slot0_alias_      = nullptr;
    std::string last_error_;
};

inline size_t VmmIdleYieldRegistry::total_reclaimable_idle_bytes(bool include_unpinned_cow_prefixes) const {
    size_t total = 0ULL;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto* s : slabs_) {
            if (s && s->is_valid()) {
                total += s->reclaimable_idle_vmm_bytes(/*require_zero_active=*/true);
            }
        }
        for (const auto* p : pools_) {
            if (p && p->is_valid()) {
                total += p->reclaimable_idle_vmm_bytes(include_unpinned_cow_prefixes, /*require_zero_active=*/true);
            }
        }
    }
    total += VmmSoloArenaRegistry::instance().total_reclaimable_idle_bytes();
    return total;
}

inline size_t VmmIdleYieldRegistry::yield_all_idle(
    size_t target_reclaim_bytes,
    bool evict_unpinned_cow_prefixes
) {
    if (target_reclaim_bytes == 0ULL) return 0ULL;
    size_t reclaimed = 0ULL;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto* s : slabs_) {
            if (reclaimed >= target_reclaim_bytes) break;
            if (s && s->is_valid()) {
                reclaimed += s->yield_idle_vram(target_reclaim_bytes - reclaimed, /*require_zero_active=*/true);
            }
        }
        for (auto* p : pools_) {
            if (reclaimed >= target_reclaim_bytes) break;
            if (p && p->is_valid()) {
                reclaimed += p->yield_idle_vram(
                    target_reclaim_bytes - reclaimed,
                    /*evict_unpinned_cow_prefixes=*/false,
                    /*require_zero_active=*/true);
            }
        }
        if (evict_unpinned_cow_prefixes && reclaimed < target_reclaim_bytes) {
            for (auto* p : pools_) {
                if (reclaimed >= target_reclaim_bytes) break;
                if (p && p->is_valid()) {
                    reclaimed += p->yield_idle_vram(
                        target_reclaim_bytes - reclaimed,
                        /*evict_unpinned_cow_prefixes=*/true,
                        /*require_zero_active=*/true);
                }
            }
        }
    }
    if (reclaimed < target_reclaim_bytes) {
        reclaimed += VmmSoloArenaRegistry::instance().yield_all_idle(target_reclaim_bytes - reclaimed);
    }
    return reclaimed;
}

} // namespace optc
