#pragma once
// Phylotic Cross-Model CUDA VMM Lazy KV Arena (`vmm_kv_arena.hpp`)
//
// Reserves contiguous virtual address space up front for max context (e.g. 1M KV)
// and lazily commits 2 MiB-aligned physical VRAM chunks on demand via `ensure_committed(bytes)`.
//
// ZERO STATIC `nvcuda.dll` IMPORT CONTRACT:
//   All CUDA Driver VMM functions (`cuMemGetAllocationGranularity`, `cuMemAddressReserve`,
//   `cuMemCreate`, `cuMemMap`, `cuMemSetAccess`, `cuMemUnmap`, `cuMemRelease`, `cuMemAddressFree`)
//   are resolved strictly dynamically via `cudaGetDriverEntryPointByVersion(...)`, with a dynamic
//   `LoadLibraryA("nvcuda.dll")` / `dlopen("libcuda.so.1")` fallback ONLY if needed.
//   Never links `cuda.lib` (`CUDA::cuda_driver`), keeping `dumpbin /dependents` strictly clean
//   (`WS2_32.dll + KERNEL32.dll` ONLY!).
//
// Gracefully falls back to `cudaMalloc` when VMM is unsupported on a device/driver,
// and releases 100% of physical handles + virtual address ranges on destruction (zero VRAM leak
// across live Cockpit model hot-swaps).

#include <cuda.h>
#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace optc {

namespace detail {

struct VmmDriverApi {
    using FnDevGetAttr     = CUresult(CUDAAPI*)(int*, CUdevice_attribute, CUdevice);
    using FnGetGranularity = CUresult(CUDAAPI*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
    using FnAddressReserve = CUresult(CUDAAPI*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
    using FnAddressFree    = CUresult(CUDAAPI*)(CUdeviceptr, size_t);
    using FnMemCreate      = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
    using FnMemRelease     = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle);
    using FnMemMap         = CUresult(CUDAAPI*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    using FnMemUnmap       = CUresult(CUDAAPI*)(CUdeviceptr, size_t);
    using FnMemSetAccess   = CUresult(CUDAAPI*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);

    FnDevGetAttr     p_cuDeviceGetAttribute          = nullptr;
    FnGetGranularity p_cuMemGetAllocationGranularity = nullptr;
    FnAddressReserve p_cuMemAddressReserve           = nullptr;
    FnAddressFree    p_cuMemAddressFree              = nullptr;
    FnMemCreate      p_cuMemCreate                   = nullptr;
    FnMemRelease     p_cuMemRelease                  = nullptr;
    FnMemMap         p_cuMemMap                      = nullptr;
    FnMemUnmap       p_cuMemUnmap                    = nullptr;
    FnMemSetAccess   p_cuMemSetAccess                = nullptr;

    bool loaded = false;
    bool used_dynlib_fallback = false;

    static const VmmDriverApi& instance() {
        static VmmDriverApi api = load_once();
        return api;
    }

private:
    static void* resolve_via_cudart(const char* sym) noexcept {
        void* fn = nullptr;
        cudaDriverEntryPointQueryResult qres = cudaDriverEntryPointSymbolNotFound;
        // Prefer CUDA 12.0+ ABI entry point; fall back to 11.0 (VMM introduced in CUDA 10.2)
        cudaError_t err = cudaGetDriverEntryPointByVersion(sym, &fn, 12000u, cudaEnableDefault, &qres);
        if (err == cudaSuccess && qres == cudaDriverEntryPointSuccess && fn != nullptr) {
            return fn;
        }
        fn = nullptr;
        qres = cudaDriverEntryPointSymbolNotFound;
        err = cudaGetDriverEntryPointByVersion(sym, &fn, 11000u, cudaEnableDefault, &qres);
        if (err == cudaSuccess && qres == cudaDriverEntryPointSuccess && fn != nullptr) {
            return fn;
        }
        return nullptr;
    }

    static void* resolve_via_dynlib(const char* sym) noexcept {
#ifdef _WIN32
        static HMODULE mod = LoadLibraryA("nvcuda.dll");
        if (!mod) return nullptr;
        return reinterpret_cast<void*>(GetProcAddress(mod, sym));
#else
        static void* mod = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!mod) return nullptr;
        return dlsym(mod, sym);
#endif
    }

    template <typename FnT>
    static bool bind_sym(const char* sym, FnT& out, bool& used_fallback) noexcept {
        void* p = resolve_via_cudart(sym);
        if (!p) {
            p = resolve_via_dynlib(sym);
            if (p) used_fallback = true;
        }
        out = reinterpret_cast<FnT>(p);
        return (out != nullptr);
    }

    static VmmDriverApi load_once() noexcept {
        VmmDriverApi api;
        bool ok = true;
        (void)bind_sym("cuDeviceGetAttribute",         api.p_cuDeviceGetAttribute,          api.used_dynlib_fallback);
        ok = bind_sym("cuMemGetAllocationGranularity", api.p_cuMemGetAllocationGranularity, api.used_dynlib_fallback) && ok;
        ok = bind_sym("cuMemAddressReserve",           api.p_cuMemAddressReserve,           api.used_dynlib_fallback) && ok;
        ok = bind_sym("cuMemAddressFree",              api.p_cuMemAddressFree,              api.used_dynlib_fallback) && ok;
        ok = bind_sym("cuMemCreate",                   api.p_cuMemCreate,                   api.used_dynlib_fallback) && ok;
        ok = bind_sym("cuMemRelease",                  api.p_cuMemRelease,                  api.used_dynlib_fallback) && ok;
        ok = bind_sym("cuMemMap",                      api.p_cuMemMap,                      api.used_dynlib_fallback) && ok;
        ok = bind_sym("cuMemUnmap",                    api.p_cuMemUnmap,                    api.used_dynlib_fallback) && ok;
        ok = bind_sym("cuMemSetAccess",                api.p_cuMemSetAccess,                api.used_dynlib_fallback) && ok;
        api.loaded = ok;
        return api;
    }
};

} // namespace detail

class VmmLazyKvArena;

// Process-wide registry of opt-in standalone/solo `VmmLazyKvArena` instances eligible
// for elastic between-request VRAM yielding (`--auto-vram-yield`).
// Strict lock ordering: `VmmSoloArenaRegistry::mu_` -> `VmmLazyKvArena::mu_`.
// Zero active-decode overhead: only queried when `--auto-vram-yield` triggers on IDLE.
class VmmSoloArenaRegistry {
public:
    static VmmSoloArenaRegistry& instance() noexcept {
        static auto* s_reg = new VmmSoloArenaRegistry();
        return *s_reg;
    }

    void register_arena(VmmLazyKvArena* a) {
        if (!a) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (std::find(arenas_.begin(), arenas_.end(), a) == arenas_.end()) {
            arenas_.push_back(a);
        }
    }

    void unregister_arena(VmmLazyKvArena* a) noexcept {
        if (!a) return;
        std::lock_guard<std::mutex> lk(mu_);
        arenas_.erase(std::remove(arenas_.begin(), arenas_.end(), a), arenas_.end());
    }

    size_t total_reclaimable_idle_bytes() const;
    size_t yield_all_idle(size_t target_reclaim_bytes = (std::numeric_limits<size_t>::max)());

private:
    VmmSoloArenaRegistry() = default;
    mutable std::mutex           mu_;
    std::vector<VmmLazyKvArena*> arenas_;
};

class VmmLazyKvArena {
public:
    static constexpr size_t kDefaultChunkBytes = 2ULL * 1024ULL * 1024ULL; // 2 MiB alignment

    VmmLazyKvArena() = default;

    ~VmmLazyKvArena() {
        reset();
    }

    VmmLazyKvArena(const VmmLazyKvArena&) = delete;
    VmmLazyKvArena& operator=(const VmmLazyKvArena&) = delete;

    VmmLazyKvArena(VmmLazyKvArena&& other) noexcept {
        move_from(std::move(other));
    }

    VmmLazyKvArena& operator=(VmmLazyKvArena&& other) noexcept {
        if (this != &other) {
            reset();
            move_from(std::move(other));
        }
        return *this;
    }

    // Opt-in elastic idle-yield registration with `VmmSoloArenaRegistry` / `VmmIdleYieldRegistry`.
    // Default is OFF so arenas owned by `VmmPagedBlockPool` / `LazySlotStateSlab` or runners with
    // cached committed-page watermarks are never unmapped without invalidating owner metadata.
    // `on_yield_cb(reclaimed_bytes)` runs outside `arena::mu_` whenever >0 bytes are reclaimed.
    // `can_yield_cb()` (optional) returns false if the owner is currently active/pinned.
    void set_idle_yield_enabled(
        bool enable,
        std::function<void(size_t)> on_yield_cb = nullptr,
        std::function<bool()> can_yield_cb = nullptr
    ) {
        VmmSoloArenaRegistry::instance().unregister_arena(this);
        {
            std::lock_guard<std::mutex> lk(mu_);
            idle_yield_enabled_ = enable;
            on_idle_yield_cb_   = enable ? std::move(on_yield_cb) : std::function<void(size_t)>{};
            can_idle_yield_cb_  = enable ? std::move(can_yield_cb) : std::function<bool()>{};
        }
        if (enable) {
            VmmSoloArenaRegistry::instance().register_arena(this);
        }
    }

    bool is_idle_yield_enabled() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return idle_yield_enabled_;
    }

    // Reserve `reserve_bytes` of contiguous device virtual address space.
    // On VMM-capable devices, ZERO physical VRAM is committed until `ensure_committed(bytes)`.
    // On unsupported devices/drivers (or when `force_cuda_malloc_fallback == true`), falls back
    // gracefully to `cudaMalloc(reserve_bytes)`.
    bool reserve(
        size_t reserve_bytes,
        int device = -1,
        bool force_cuda_malloc_fallback = false,
        size_t min_chunk_bytes = kDefaultChunkBytes
    ) {
        bool ok = false;
        bool was_yield_enabled = false;
        std::function<void(size_t)> saved_on_yield;
        std::function<bool()>       saved_can_yield;
        VmmSoloArenaRegistry::instance().unregister_arena(this);
        {
            std::lock_guard<std::mutex> lk(mu_);
            was_yield_enabled = idle_yield_enabled_;
            saved_on_yield    = std::move(on_idle_yield_cb_);
            saved_can_yield   = std::move(can_idle_yield_cb_);
            reset_locked();
            idle_yield_enabled_ = false;
            on_idle_yield_cb_   = nullptr;
            can_idle_yield_cb_  = nullptr;
            last_error_.clear();

            if (reserve_bytes == 0) {
                last_error_ = "reserve_bytes must be > 0";
                return false;
            }

            int dev = device;
            if (dev < 0) {
                cudaError_t ce = cudaGetDevice(&dev);
                if (ce != cudaSuccess) {
                    last_error_ = std::string("cudaGetDevice failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            } else {
                cudaError_t ce = cudaSetDevice(dev);
                if (ce != cudaSuccess) {
                    last_error_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
            // Ensure CUDA primary context is initialized for `dev` before invoking Driver VMM APIs
            if (cudaError_t ce = cudaFree(nullptr); ce != cudaSuccess) {
                last_error_ = std::string("cudaFree(0) context init failed: ") + cudaGetErrorString(ce);
                return false;
            }
            device_ = dev;

            const auto& api = detail::VmmDriverApi::instance();
            bool can_vmm = !force_cuda_malloc_fallback && api.loaded;
            if (can_vmm && api.p_cuDeviceGetAttribute) {
                int vmm_supported = 0;
                CUresult cr = api.p_cuDeviceGetAttribute(
                    &vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, static_cast<CUdevice>(dev));
                if (cr != CUDA_SUCCESS || vmm_supported == 0) {
                    can_vmm = false;
                }
            }

            if (can_vmm) {
                CUmemAllocationProp prop{};
                prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
                prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                prop.location.id = dev;

                size_t min_gran = 0;
                CUresult cr = api.p_cuMemGetAllocationGranularity(&min_gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
                if (cr == CUDA_SUCCESS && min_gran > 0) {
                    const size_t wanted_chunk = (std::max)(min_chunk_bytes, min_gran);
                    const size_t chunk = align_up(wanted_chunk, min_gran);
                    const size_t aligned_reserve = align_up(reserve_bytes, chunk);
                    if (chunk == (std::numeric_limits<size_t>::max)() ||
                        aligned_reserve == (std::numeric_limits<size_t>::max)() ||
                        aligned_reserve < reserve_bytes) {
                        last_error_ = "reserve_bytes alignment overflow";
                        return false;
                    }

                    CUdeviceptr va = 0;
                    cr = api.p_cuMemAddressReserve(&va, aligned_reserve, chunk, 0, 0);
                    if (cr == CUDA_SUCCESS && va != 0) {
                        va_base_        = va;
                        reserved_bytes_ = aligned_reserve;
                        committed_bytes_ = 0;
                        committed_bytes_atomic_.store(0, std::memory_order_release);
                        granularity_    = chunk;
                        hw_granularity_ = min_gran;
                        using_vmm_      = true;
                        ok              = true;
                    } else {
                        last_error_ = "cuMemAddressReserve failed (CUresult=" + std::to_string(static_cast<int>(cr)) + ")";
                    }
                } else {
                    last_error_ = "cuMemGetAllocationGranularity failed (CUresult=" + std::to_string(static_cast<int>(cr)) + ")";
                }
                // Fall through to cudaMalloc fallback if VMM reserve was rejected by driver
            }

            if (!ok) {
                // Graceful cudaMalloc fallback
                void* ptr = nullptr;
                cudaError_t ce = cudaMalloc(&ptr, reserve_bytes);
                if (ce != cudaSuccess || !ptr) {
                    last_error_ = std::string("cudaMalloc fallback failed: ") + cudaGetErrorString(ce);
                    return false;
                }
                fallback_ptr_    = ptr;
                reserved_bytes_  = reserve_bytes;
                committed_bytes_ = reserve_bytes;
                committed_bytes_atomic_.store(reserve_bytes, std::memory_order_release);
                granularity_     = kDefaultChunkBytes;
                hw_granularity_  = kDefaultChunkBytes;
                using_vmm_       = false;
                ok               = true;
            }
            if (ok && was_yield_enabled) {
                idle_yield_enabled_ = true;
                on_idle_yield_cb_   = std::move(saved_on_yield);
                can_idle_yield_cb_  = std::move(saved_can_yield);
            }
        }
        if (ok && was_yield_enabled) {
            VmmSoloArenaRegistry::instance().register_arena(this);
        }
        return ok;
    }

    // Lazily commits 2 MiB-aligned physical VRAM so `[0, needed_bytes)` is mapped read/write on device.
    // Fast-path O(1) lock-free no-op when `needed_bytes <= committed_bytes_`.
    bool ensure_committed(size_t needed_bytes) {
        if (needed_bytes > 0 && needed_bytes <= committed_bytes_atomic_.load(std::memory_order_acquire)) {
            return true;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_valid_locked()) {
            last_error_ = "VmmLazyKvArena not reserved";
            return false;
        }
        if (needed_bytes <= committed_bytes_) {
            return true;
        }
        if (needed_bytes > reserved_bytes_) {
            last_error_ = "ensure_committed(" + std::to_string(needed_bytes) +
                          ") exceeds reserved_bytes(" + std::to_string(reserved_bytes_) + ")";
            return false;
        }
        if (!using_vmm_) {
            // In cudaMalloc fallback, full reserved range is already backed
            return true;
        }

        const auto& api = detail::VmmDriverApi::instance();
        const size_t target = (std::min)(reserved_bytes_, align_up(needed_bytes, granularity_));
        if (target <= committed_bytes_) {
            return true;
        }

        const size_t total_delta = target - committed_bytes_;
        const size_t seg_cap = (max_segment_bytes_ > 0)
            ? (std::min)(total_delta, align_up(max_segment_bytes_, granularity_))
            : total_delta;
        const size_t orig_committed = committed_bytes_;
        const size_t orig_seg_count = segments_.size();
        const size_t needed_segs    = (seg_cap > 0) ? ((total_delta - 1ULL) / seg_cap + 1ULL) : 1ULL;
        try {
            segments_.reserve(orig_seg_count + needed_segs);
        } catch (const std::bad_alloc&) {
            last_error_ = "ensure_committed: host OOM reserving segment metadata";
            return false;
        }

        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;

        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id   = device_;
        access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        auto rollback_new_segments = [&]() noexcept {
            while (segments_.size() > orig_seg_count) {
                const Segment seg = segments_.back();
                segments_.pop_back();
                (void)api.p_cuMemUnmap(va_base_ + static_cast<CUdeviceptr>(seg.offset), seg.size);
                (void)api.p_cuMemRelease(seg.handle);
            }
            committed_bytes_ = orig_committed;
            committed_bytes_atomic_.store(orig_committed, std::memory_order_release);
        };

        while (committed_bytes_ < target) {
            const size_t remaining  = target - committed_bytes_;
            const size_t delta      = (std::min)(remaining, seg_cap);
            const size_t seg_offset = committed_bytes_;

            CUmemGenericAllocationHandle handle = 0;
            CUresult cr = api.p_cuMemCreate(&handle, delta, &prop, 0);
            if (cr != CUDA_SUCCESS) {
                rollback_new_segments();
                last_error_ = "cuMemCreate(" + std::to_string(delta) + " B) failed (CUresult=" +
                              std::to_string(static_cast<int>(cr)) + ")";
                return false;
            }

            const CUdeviceptr map_va = va_base_ + static_cast<CUdeviceptr>(seg_offset);
            cr = api.p_cuMemMap(map_va, delta, 0, handle, 0);
            if (cr != CUDA_SUCCESS) {
                (void)api.p_cuMemRelease(handle);
                rollback_new_segments();
                last_error_ = "cuMemMap failed (CUresult=" + std::to_string(static_cast<int>(cr)) + ")";
                return false;
            }

            cr = api.p_cuMemSetAccess(map_va, delta, &access, 1);
            if (cr != CUDA_SUCCESS) {
                (void)api.p_cuMemUnmap(map_va, delta);
                (void)api.p_cuMemRelease(handle);
                rollback_new_segments();
                last_error_ = "cuMemSetAccess failed (CUresult=" + std::to_string(static_cast<int>(cr)) + ")";
                return false;
            }

            segments_.push_back(Segment{seg_offset, delta, handle});
            committed_bytes_ += delta;
        }
        committed_bytes_atomic_.store(committed_bytes_, std::memory_order_release);

        if (yield_events_ > 0) {
            total_recommitted_bytes_ += total_delta;
        }
        return true;
    }

    // Optional upper cap on each newly created physical VMM segment (0 = unbounded, default).
    // Setting e.g. 2 MiB..8 MiB allows fine-grained partial trailing yields even after a large commit.
    void set_max_segment_bytes(size_t bytes) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        max_segment_bytes_ = bytes;
    }

    size_t max_segment_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return max_segment_bytes_;
    }

    // Exact physical bytes in whole trailing segments strictly above `keep_bytes`.
    size_t reclaimable_bytes(size_t keep_bytes) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return reclaimable_bytes_locked(keep_bytes);
    }

    // Returns true iff `trim_to(keep_bytes)` would unmap at least one trailing physical segment.
    bool has_trimmable_segments(size_t keep_bytes) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_valid_locked() || !using_vmm_ || segments_.empty()) return false;
        const size_t aligned_keep = align_up(keep_bytes, granularity_);
        return segments_.back().offset >= aligned_keep;
    }

    // Unmaps & releases whole trailing physical segments strictly above `keep_bytes`, stopping
    // early once `reclaimed >= target_reclaim_bytes`. Returns exact physical bytes reclaimed.
    // Caller must synchronize GPU streams touching trimmed memory before calling.
    size_t yield_to_reclaimed_bytes(
        size_t keep_bytes,
        size_t target_reclaim_bytes = (std::numeric_limits<size_t>::max)()
    ) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return yield_to_reclaimed_bytes_locked(keep_bytes, target_reclaim_bytes);
    }

    // Optional shrink helper: unmaps & releases whole trailing physical segments strictly above `keep_bytes`.
    // Caller must synchronize GPU streams touching trimmed memory before calling `trim_to`.
    bool trim_to(size_t keep_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_valid_locked() || !using_vmm_) return true;
        (void)yield_to_reclaimed_bytes_locked(keep_bytes, (std::numeric_limits<size_t>::max)());
        return true;
    }

    // Releases 100% of physical handles + virtual address space (or fallback cudaFree).
    void reset() noexcept {
        VmmSoloArenaRegistry::instance().unregister_arena(this);
        std::lock_guard<std::mutex> lk(mu_);
        reset_locked();
        idle_yield_enabled_ = false;
        on_idle_yield_cb_   = nullptr;
        can_idle_yield_cb_  = nullptr;
    }

    void* data() const noexcept {
        if (using_vmm_) return reinterpret_cast<void*>(static_cast<uintptr_t>(va_base_));
        return fallback_ptr_;
    }

    template <typename T>
    T* data_as() const noexcept {
        return reinterpret_cast<T*>(data());
    }

    size_t committed_bytes() const noexcept         { return committed_bytes_atomic_.load(std::memory_order_acquire); }
    size_t reserved_bytes() const noexcept          { return reserved_bytes_; }
    size_t granularity_bytes() const noexcept       { return granularity_; }
    size_t hw_granularity_bytes() const noexcept    { return hw_granularity_; }
    size_t segment_count() const noexcept           { std::lock_guard<std::mutex> lk(mu_); return segments_.size(); }
    uint64_t yield_events() const noexcept          { std::lock_guard<std::mutex> lk(mu_); return yield_events_; }
    size_t total_reclaimed_bytes() const noexcept   { std::lock_guard<std::mutex> lk(mu_); return total_reclaimed_bytes_; }
    size_t total_recommitted_bytes() const noexcept { std::lock_guard<std::mutex> lk(mu_); return total_recommitted_bytes_; }
    int    device() const noexcept                  { return device_; }
    bool   is_vmm_active() const noexcept           { return using_vmm_; }
    bool   is_valid() const noexcept                { return using_vmm_ ? (va_base_ != 0) : (fallback_ptr_ != nullptr); }
    const std::string& last_error() const noexcept  { return last_error_; }

    static bool driver_vmm_symbols_loaded() noexcept {
        return detail::VmmDriverApi::instance().loaded;
    }

    static bool used_dynlib_fallback() noexcept {
        return detail::VmmDriverApi::instance().used_dynlib_fallback;
    }

private:
    friend class VmmSoloArenaRegistry;

    struct Segment {
        size_t offset = 0;
        size_t size   = 0;
        CUmemGenericAllocationHandle handle = 0;
    };

    bool is_valid_locked() const noexcept {
        return using_vmm_ ? (va_base_ != 0) : (fallback_ptr_ != nullptr);
    }

    size_t reclaimable_bytes_locked(size_t keep_bytes) const noexcept {
        if (!is_valid_locked() || !using_vmm_ || segments_.empty()) return 0;
        const size_t aligned_keep = align_up(keep_bytes, granularity_);
        size_t total = 0;
        for (auto it = segments_.rbegin(); it != segments_.rend(); ++it) {
            if (it->offset < aligned_keep) break;
            total += it->size;
        }
        return total;
    }

    size_t yield_to_reclaimed_bytes_locked(size_t keep_bytes, size_t target_reclaim_bytes) noexcept {
        if (!is_valid_locked() || !using_vmm_ || target_reclaim_bytes == 0) return 0;
        const auto& api = detail::VmmDriverApi::instance();
        const size_t aligned_keep = align_up(keep_bytes, granularity_);
        size_t reclaimed = 0;
        while (!segments_.empty() &&
               segments_.back().offset >= aligned_keep &&
               reclaimed < target_reclaim_bytes) {
            const Segment seg = segments_.back();
            segments_.pop_back();
            (void)api.p_cuMemUnmap(va_base_ + static_cast<CUdeviceptr>(seg.offset), seg.size);
            (void)api.p_cuMemRelease(seg.handle);
            committed_bytes_ = seg.offset;
            reclaimed += seg.size;
        }
        committed_bytes_atomic_.store(committed_bytes_, std::memory_order_release);
        if (reclaimed > 0) {
            ++yield_events_;
            total_reclaimed_bytes_ += reclaimed;
        }
        return reclaimed;
    }

    void reset_locked() noexcept {
        if (using_vmm_) {
            const auto& api = detail::VmmDriverApi::instance();
            if (api.loaded && va_base_ != 0) {
                for (auto it = segments_.rbegin(); it != segments_.rend(); ++it) {
                    (void)api.p_cuMemUnmap(va_base_ + static_cast<CUdeviceptr>(it->offset), it->size);
                    (void)api.p_cuMemRelease(it->handle);
                }
                segments_.clear();
                (void)api.p_cuMemAddressFree(va_base_, reserved_bytes_);
            }
            va_base_ = 0;
        } else if (fallback_ptr_ != nullptr) {
            (void)cudaFree(fallback_ptr_);
            fallback_ptr_ = nullptr;
        }
        segments_.clear();
        reserved_bytes_          = 0;
        committed_bytes_         = 0;
        committed_bytes_atomic_.store(0, std::memory_order_release);
        granularity_             = 0;
        hw_granularity_          = 0;
        max_segment_bytes_       = 0;
        yield_events_            = 0;
        total_reclaimed_bytes_   = 0;
        total_recommitted_bytes_ = 0;
        using_vmm_               = false;
        device_                  = -1;
    }

    size_t reclaimable_for_registry() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!idle_yield_enabled_ || !is_valid_locked() || !using_vmm_) return 0ULL;
        if (can_idle_yield_cb_ && !can_idle_yield_cb_()) return 0ULL;
        return reclaimable_bytes_locked(0ULL);
    }

    size_t yield_for_registry(size_t target_reclaim_bytes, std::function<void(size_t)>& out_on_cb) {
        out_on_cb = nullptr;
        if (target_reclaim_bytes == 0ULL) return 0ULL;
        std::lock_guard<std::mutex> lk(mu_);
        if (!idle_yield_enabled_ || !is_valid_locked() || !using_vmm_) return 0ULL;
        if (can_idle_yield_cb_ && !can_idle_yield_cb_()) return 0ULL;
        const size_t reclaimed = yield_to_reclaimed_bytes_locked(0ULL, target_reclaim_bytes);
        if (reclaimed > 0ULL && on_idle_yield_cb_) {
            out_on_cb = on_idle_yield_cb_;
        }
        return reclaimed;
    }

    static inline size_t align_up(size_t value, size_t alignment) noexcept {
        if (alignment <= 1) return value;
        const size_t rem = value % alignment;
        if (rem == 0) return value;
        const size_t add = alignment - rem;
        if (value > (std::numeric_limits<size_t>::max)() - add) {
            return (std::numeric_limits<size_t>::max)();
        }
        return value + add;
    }

    void move_from(VmmLazyKvArena&& other) noexcept {
        VmmSoloArenaRegistry::instance().unregister_arena(&other);
        bool re_register = false;
        {
            std::lock_guard<std::mutex> lk(other.mu_);
            va_base_                 = other.va_base_;
            fallback_ptr_            = other.fallback_ptr_;
            reserved_bytes_          = other.reserved_bytes_;
            committed_bytes_         = other.committed_bytes_;
            committed_bytes_atomic_.store(other.committed_bytes_, std::memory_order_release);
            granularity_             = other.granularity_;
            hw_granularity_          = other.hw_granularity_;
            max_segment_bytes_       = other.max_segment_bytes_;
            yield_events_            = other.yield_events_;
            total_reclaimed_bytes_   = other.total_reclaimed_bytes_;
            total_recommitted_bytes_ = other.total_recommitted_bytes_;
            device_                  = other.device_;
            using_vmm_               = other.using_vmm_;
            segments_                = std::move(other.segments_);
            last_error_              = std::move(other.last_error_);
            idle_yield_enabled_      = other.idle_yield_enabled_;
            on_idle_yield_cb_        = std::move(other.on_idle_yield_cb_);
            can_idle_yield_cb_       = std::move(other.can_idle_yield_cb_);
            re_register              = idle_yield_enabled_;

            other.va_base_                 = 0;
            other.fallback_ptr_            = nullptr;
            other.reserved_bytes_          = 0;
            other.committed_bytes_         = 0;
            other.committed_bytes_atomic_.store(0, std::memory_order_release);
            other.granularity_             = 0;
            other.hw_granularity_          = 0;
            other.max_segment_bytes_       = 0;
            other.yield_events_            = 0;
            other.total_reclaimed_bytes_   = 0;
            other.total_recommitted_bytes_ = 0;
            other.device_                  = -1;
            other.using_vmm_               = false;
            other.idle_yield_enabled_      = false;
            other.on_idle_yield_cb_        = nullptr;
            other.can_idle_yield_cb_       = nullptr;
            other.segments_.clear();
        }
        if (re_register) {
            VmmSoloArenaRegistry::instance().register_arena(this);
        }
    }

    mutable std::mutex  mu_;
    CUdeviceptr         va_base_                 = 0;
    void*               fallback_ptr_            = nullptr;
    size_t              reserved_bytes_          = 0;
    size_t              committed_bytes_         = 0;
    std::atomic<size_t> committed_bytes_atomic_{0};
    size_t              granularity_             = 0;
    size_t              hw_granularity_          = 0;
    size_t              max_segment_bytes_       = 0;
    uint64_t            yield_events_            = 0;
    size_t              total_reclaimed_bytes_   = 0;
    size_t              total_recommitted_bytes_ = 0;
    int                 device_                  = -1;
    bool                using_vmm_               = false;
    bool                idle_yield_enabled_      = false;
    std::function<void(size_t)> on_idle_yield_cb_;
    std::function<bool()>       can_idle_yield_cb_;
    std::vector<Segment> segments_;
    std::string last_error_;
};

inline size_t VmmSoloArenaRegistry::total_reclaimable_idle_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    size_t total = 0ULL;
    for (const auto* a : arenas_) {
        if (a) total += a->reclaimable_for_registry();
    }
    return total;
}

inline size_t VmmSoloArenaRegistry::yield_all_idle(size_t target_reclaim_bytes) {
    if (target_reclaim_bytes == 0ULL) return 0ULL;
    size_t reclaimed = 0ULL;
    std::vector<std::pair<std::function<void(size_t)>, size_t>> pending_cbs;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto* a : arenas_) {
            if (reclaimed >= target_reclaim_bytes) break;
            if (a) {
                std::function<void(size_t)> cb;
                const size_t got = a->yield_for_registry(target_reclaim_bytes - reclaimed, cb);
                if (got > 0ULL) {
                    reclaimed += got;
                    if (cb) pending_cbs.emplace_back(std::move(cb), got);
                }
            }
        }
    }
    for (auto& entry : pending_cbs) {
        entry.first(entry.second);
    }
    return reclaimed;
}

} // namespace optc
