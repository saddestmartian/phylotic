// CUDA L1 GPU Unit Test for Multi-Slot VMM Paged KV Pool & Lazy Slot State Slab
// (`tests/test_paged_kv_pool.cu`)
//
// Verifies:
//   1. Init 0-VRAM commit + single-arena multi-layer packing (13 layers x 2 subs simulating
//      K4V4 global KV -> 1 physical page commits <= 4 MiB, not 52 MiB!).
//   2. Alloc/free/refcount + GPU kernel read/write verification via `PagedKvDeviceView::lookup_page`
//      and `page_sub_ptr`.
//   3. CoW prefix block hash hit (0 extra pages), `ensure_writable_page` in-place (ref==1) vs
//      async D2D copy (ref>1) preserving original bytes, LRU promotion + eviction under pressure.
//   4. Journaled lease pre-charge & post-free accounting + OOM transactional rollback (0 leaked pages).
//   5. `LazySlotStateSlab` slot-0 alias (0 VMM), lazy commit on slot 1+, lowest-index reuse without
//      growing committed bytes, 5x create/destroy leak check, and `max_slots == 1` alias edge case.

#include "optc/paged_kv_pool.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

using namespace optc;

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

__device__ __forceinline__ uint64_t pattern_word(uint64_t seed, size_t idx) {
    uint64_t x = seed ^ (static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

__global__ void write_paged_kv_slot_page_kernel(
    PagedKvDeviceView view,
    int32_t slot_id,
    int32_t logical_page,
    uint64_t salt
) {
    const int32_t phys_page = view.lookup_page(slot_id, logical_page);
    if (phys_page < 0) return;

    const int32_t tid    = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t stride = static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x);

    for (int32_t l = 0; l < view.num_layers; ++l) {
        for (int32_t s = 0; s < view.num_sub_tensors; ++s) {
            uint64_t* ptr = reinterpret_cast<uint64_t*>(view.page_sub_ptr(phys_page, l, s));
            const size_t n_words = static_cast<size_t>(view.sub_bytes[s]) / sizeof(uint64_t);
            const uint64_t seed = salt ^ (static_cast<uint64_t>(l + 1) << 40) ^ (static_cast<uint64_t>(s + 1) << 24);
            for (size_t i = static_cast<size_t>(tid); i < n_words; i += static_cast<size_t>(stride)) {
                ptr[i] = pattern_word(seed, i);
            }
        }
    }
}

__global__ void verify_paged_kv_slot_page_kernel(
    PagedKvDeviceView view,
    int32_t slot_id,
    int32_t logical_page,
    uint64_t salt,
    unsigned long long* err_count
) {
    const int32_t phys_page = view.lookup_page(slot_id, logical_page);
    if (phys_page < 0) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            atomicAdd(err_count, 1ULL);
        }
        return;
    }

    const int32_t tid    = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t stride = static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x);
    unsigned long long local_err = 0;

    for (int32_t l = 0; l < view.num_layers; ++l) {
        for (int32_t s = 0; s < view.num_sub_tensors; ++s) {
            const uint64_t* ptr = reinterpret_cast<const uint64_t*>(view.page_sub_ptr(phys_page, l, s));
            const size_t n_words = static_cast<size_t>(view.sub_bytes[s]) / sizeof(uint64_t);
            const uint64_t seed = salt ^ (static_cast<uint64_t>(l + 1) << 40) ^ (static_cast<uint64_t>(s + 1) << 24);
            for (size_t i = static_cast<size_t>(tid); i < n_words; i += static_cast<size_t>(stride)) {
                if (ptr[i] != pattern_word(seed, i)) {
                    ++local_err;
                }
            }
        }
    }
    if (local_err > 0) {
        atomicAdd(err_count, local_err);
    }
}

__global__ void write_slab_slot_kernel(void* const* d_slot_ptrs, int32_t slot_id, size_t n_words, uint64_t salt) {
    uint64_t* ptr = reinterpret_cast<uint64_t*>(d_slot_ptrs[slot_id]);
    if (!ptr) return;
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_words; i += stride) {
        ptr[i] = pattern_word(salt, i);
    }
}

__global__ void verify_slab_slot_kernel(
    void* const* d_slot_ptrs,
    int32_t slot_id,
    size_t n_words,
    uint64_t salt,
    unsigned long long* err_count
) {
    const uint64_t* ptr = reinterpret_cast<const uint64_t*>(d_slot_ptrs[slot_id]);
    if (!ptr) {
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(err_count, 1ULL);
        return;
    }
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long local_err = 0;
    for (size_t i = tid; i < n_words; i += stride) {
        if (ptr[i] != pattern_word(salt, i)) {
            ++local_err;
        }
    }
    if (local_err > 0) atomicAdd(err_count, local_err);
}

__global__ void check_ptr_eq_kernel(void* const* d_slot_ptrs, int32_t slot_id, void* expected, unsigned long long* err_count) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (d_slot_ptrs[slot_id] != expected) {
            atomicAdd(err_count, 1ULL);
        }
    }
}

static size_t query_used_vram_bytes() {
    size_t free_b = 0, total_b = 0;
    CK_CUDA(cudaMemGetInfo(&free_b, &total_b));
    return (total_b >= free_b) ? (total_b - free_b) : 0;
}

static double bytes_to_mib(int64_t b) {
    return static_cast<double>(b) / (1024.0 * 1024.0);
}

static void write_slot_page(
    const PagedKvDeviceView& view,
    int32_t slot_id,
    int32_t logical_page,
    uint64_t salt,
    cudaStream_t stream = nullptr
) {
    write_paged_kv_slot_page_kernel<<<128, 256, 0, stream>>>(view, slot_id, logical_page, salt);
    CK_CUDA(cudaGetLastError());
    if (stream == nullptr) CK_CUDA(cudaDeviceSynchronize());
}

static void verify_slot_page(
    const PagedKvDeviceView& view,
    int32_t slot_id,
    int32_t logical_page,
    uint64_t salt,
    unsigned long long* d_err,
    cudaStream_t stream = nullptr
) {
    CK_CUDA(cudaMemsetAsync(d_err, 0, sizeof(unsigned long long), stream));
    verify_paged_kv_slot_page_kernel<<<128, 256, 0, stream>>>(view, slot_id, logical_page, salt, d_err);
    CK_CUDA(cudaGetLastError());
    if (stream == nullptr) {
        CK_CUDA(cudaDeviceSynchronize());
    } else {
        CK_CUDA(cudaStreamSynchronize(stream));
    }
    unsigned long long h_err = 9999;
    CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CHECK(h_err == 0ULL);
}

// ----------------------------------------------------------------------------
// 1. Init 0-VRAM commit + Single-arena multi-layer packing (13L x 2 subs K4V4)
// ----------------------------------------------------------------------------
static void test_init_zero_commit_and_multilayer_packing() {
    constexpr size_t kMiB = 1024ULL * 1024ULL;
    CK_CUDA(cudaDeviceSynchronize());
    const size_t used_base = query_used_vram_bytes();

    // 13 layers x 2 sub-tensors simulating K4V4 global KV (~1.727 MiB per 512-token page)
    PagedKvPoolConfig cfg;
    cfg.max_slots          = 64;
    cfg.max_pages_per_slot = 512;
    cfg.total_pages        = 256;
    cfg.page_tokens        = 512;
    cfg.num_layers         = 13;
    cfg.num_sub_tensors    = 2;
    cfg.sub_tensor_bytes   = {131072ULL, 8192ULL, 0ULL, 0ULL}; // 139,264 B/layer -> 1,810,432 B/page (~1.727 MiB)
    cfg.device             = 0;

    VmmPagedBlockPool pool;
    CHECK(pool.init(cfg));
    CHECK(pool.is_valid());

    const PagedKvPoolStats st0 = pool.stats();
    CHECK(st0.using_vmm);
    CHECK(st0.total_pages == 256);
    CHECK(st0.free_pages == 256);
    CHECK(st0.active_pages == 0);
    CHECK(st0.leased_pages == 0);
    CHECK(st0.committed_pages == 0);
    CHECK(st0.committed_bytes == 0ULL);
    CHECK(st0.layer_stride_bytes == 139264ULL);
    CHECK(st0.page_stride_bytes == 13ULL * 139264ULL);
    CHECK(st0.reserved_bytes >= 256ULL * st0.page_stride_bytes);

    CK_CUDA(cudaDeviceSynchronize());
    const int64_t delta_init = static_cast<int64_t>(query_used_vram_bytes()) - static_cast<int64_t>(used_base);
    CHECK(delta_init <= static_cast<int64_t>(8ULL * kMiB));

    // Allocate 1 physical page across all 13 layers -> MUST commit <= 4 MiB (specifically 2 MiB!)
    std::vector<int32_t> pages;
    CHECK(pool.alloc_pages_for_slot(0, 1, pages));
    CHECK(pages.size() == 1 && pages[0] == 0);

    const PagedKvPoolStats st1 = pool.stats();
    CHECK(st1.active_pages == 1);
    CHECK(st1.free_pages == 255);
    CHECK(st1.committed_bytes > 0ULL);
    CHECK(st1.committed_bytes <= 4ULL * kMiB);

    // Release & trim back to 0 physical committed bytes
    pool.release_slot_pages(0, 0, /*keep_cow_prefix=*/false);
    CK_CUDA(cudaDeviceSynchronize());
    CHECK(pool.trim_unused_vmm_tail());
    const PagedKvPoolStats st2 = pool.stats();
    CHECK(st2.active_pages == 0);
    CHECK(st2.free_pages == 256);
    CHECK(st2.committed_bytes == 0ULL);
    CHECK(st2.committed_pages == 0);

    std::printf("[PASS] 1/6 Init 0-VRAM commit (delta=%.2f MiB) + 13Lx2 single-arena 1-page commit=%.2f MiB (<= 4 MiB) + trim=0\n",
                bytes_to_mib(delta_init), bytes_to_mib(static_cast<int64_t>(st1.committed_bytes)));
}

// ----------------------------------------------------------------------------
// 2. Alloc/Free/Refcount & GPU Kernel Read/Write via PagedKvDeviceView
// ----------------------------------------------------------------------------
static void test_alloc_free_and_gpu_view_rw(unsigned long long* d_err) {
    PagedKvPoolConfig cfg;
    cfg.max_slots          = 16;
    cfg.max_pages_per_slot = 64;
    cfg.total_pages        = 32;
    cfg.num_layers         = 6;
    cfg.num_sub_tensors    = 4;
    cfg.sub_tensor_bytes   = {16384ULL, 1024ULL, 4096ULL, 512ULL}; // 4 sub-tensors all 256B aligned
    cfg.device             = 0;

    VmmPagedBlockPool pool;
    CHECK(pool.init(cfg));

    std::vector<int32_t> s0_pages, s1_pages, s7_pages;
    CHECK(pool.alloc_pages_for_slot(0, 2, s0_pages));
    CHECK(pool.alloc_pages_for_slot(1, 3, s1_pages));
    CHECK(pool.alloc_pages_for_slot(7, 2, s7_pages));
    CHECK(s0_pages.size() == 2 && s1_pages.size() == 3 && s7_pages.size() == 2);
    CHECK(pool.slot_block_table_copy(0) == s0_pages);
    CHECK(pool.slot_block_table_copy(1) == s1_pages);
    CHECK(pool.slot_block_table_copy(7) == s7_pages);

    for (int32_t p : s0_pages) CHECK(pool.page_refcount(p) == 1);
    for (int32_t p : s1_pages) CHECK(pool.page_refcount(p) == 1);
    for (int32_t p : s7_pages) CHECK(pool.page_refcount(p) == 1);

    CHECK(pool.sync_all_block_tables_to_device());
    const PagedKvDeviceView view = pool.device_view();

    // Verify host_page_sub_ptr matches device view pointer arithmetic
    for (int32_t l = 0; l < cfg.num_layers; ++l) {
        for (int32_t s = 0; s < cfg.num_sub_tensors; ++s) {
            CHECK(pool.host_page_sub_ptr(s1_pages[1], l, s) == view.page_sub_ptr(s1_pages[1], l, s));
        }
    }
    CHECK(pool.host_page_sub_ptr(-1, 0, 0) == nullptr);
    CHECK(pool.host_page_sub_ptr(0, cfg.num_layers, 0) == nullptr);
    CHECK(pool.host_page_sub_ptr(0, 0, cfg.num_sub_tensors) == nullptr);

    // Write distinct patterns across all slots & logical pages on GPU, then verify all readbacks
    write_slot_page(view, 0, 0, 0xA000ULL);
    write_slot_page(view, 0, 1, 0xA001ULL);
    write_slot_page(view, 1, 0, 0xB000ULL);
    write_slot_page(view, 1, 1, 0xB001ULL);
    write_slot_page(view, 1, 2, 0xB002ULL);
    write_slot_page(view, 7, 0, 0xC000ULL);
    write_slot_page(view, 7, 1, 0xC001ULL);

    verify_slot_page(view, 0, 0, 0xA000ULL, d_err);
    verify_slot_page(view, 0, 1, 0xA001ULL, d_err);
    verify_slot_page(view, 1, 0, 0xB000ULL, d_err);
    verify_slot_page(view, 1, 1, 0xB001ULL, d_err);
    verify_slot_page(view, 1, 2, 0xB002ULL, d_err);
    verify_slot_page(view, 7, 0, 0xC000ULL, d_err);
    verify_slot_page(view, 7, 1, 0xC001ULL, d_err);

    // Free slot 0 and verify lowest-index page reuse without growing committed_bytes
    const size_t committed_before = pool.stats().committed_bytes;
    pool.release_slot_pages(0, 0, /*keep_cow_prefix=*/false);
    CHECK(pool.slot_block_table_copy(0).empty());
    CHECK(pool.page_refcount(s0_pages[0]) == 0);
    CHECK(pool.page_refcount(s0_pages[1]) == 0);

    std::vector<int32_t> reused;
    CHECK(pool.alloc_pages_for_slot(2, 2, reused));
    CHECK(reused[0] == s0_pages[0] && reused[1] == s0_pages[1]);
    CHECK(pool.stats().committed_bytes == committed_before);

    CHECK(pool.sync_slot_block_table_to_device(2));
    write_slot_page(view, 2, 0, 0xD000ULL);
    write_slot_page(view, 2, 1, 0xD001ULL);
    verify_slot_page(view, 2, 0, 0xD000ULL, d_err);
    verify_slot_page(view, 2, 1, 0xD001ULL, d_err);
    // Neighboring slots untouched
    verify_slot_page(view, 1, 2, 0xB002ULL, d_err);
    verify_slot_page(view, 7, 1, 0xC001ULL, d_err);

    std::printf("[PASS] 2/6 Alloc/free/refcount + GPU PagedKvDeviceView R/W (6L x 4 sub-tensors, 0 errors, min-index reuse)\n");
}

// ----------------------------------------------------------------------------
// 3. CoW Prefix Cache Hit, ensure_writable_page (In-Place vs Async D2D), LRU Eviction
// ----------------------------------------------------------------------------
static void test_cow_prefix_copy_and_lru_eviction(unsigned long long* d_err) {
    cudaStream_t stream = nullptr;
    CK_CUDA(cudaStreamCreate(&stream));

    PagedKvPoolConfig cfg;
    cfg.max_slots               = 8;
    cfg.max_pages_per_slot      = 16;
    cfg.total_pages             = 4;
    cfg.num_layers              = 4;
    cfg.num_sub_tensors         = 2;
    cfg.sub_tensor_bytes        = {32768ULL, 2048ULL, 0ULL, 0ULL};
    cfg.enable_cow_prefix_cache = true;
    cfg.device                  = 0;

    VmmPagedBlockPool pool;
    CHECK(pool.init(cfg));
    const PagedKvDeviceView view = pool.device_view();

    // Build deterministic chained block hashes
    std::vector<int32_t> tok_b0(512), tok_b1(512), tok_b2(512), tok_b3(512);
    for (int i = 0; i < 512; ++i) {
        tok_b0[i] = 100 + i;
        tok_b1[i] = 2000 + i;
        tok_b2[i] = 5000 + i;
        tok_b3[i] = 9000 + i;
    }
    const uint64_t h0 = hash_kv_prefix_block(0ULL, tok_b0.data(), 512);
    const uint64_t h1 = hash_kv_prefix_block(h0, tok_b1.data(), 512);
    const uint64_t h2 = hash_kv_prefix_block(h1, tok_b2.data(), 512);
    const uint64_t h3 = hash_kv_prefix_block(h2, tok_b3.data(), 512);
    CHECK(h0 != 0 && h1 != h0 && h2 != h1 && h3 != h2);

    // Slot 0 allocates 2 pages, fills GPU memory, registers prefix hashes
    std::vector<int32_t> s0;
    CHECK(pool.alloc_pages_for_slot(0, 2, s0));
    CHECK(pool.sync_slot_block_table_to_device(0, stream));
    write_slot_page(view, 0, 0, 0x1111ULL, stream);
    write_slot_page(view, 0, 1, 0x2222ULL, stream);
    CK_CUDA(cudaStreamSynchronize(stream));
    CHECK(pool.register_prefix_block(s0[0], h0));
    CHECK(pool.register_prefix_block(s0[1], h1));

    // Slot 1 hits BOTH prefix blocks -> 0 extra physical pages consumed!
    int32_t hit0 = -1, hit1 = -1;
    CHECK(pool.try_acquire_prefix_block(1, h0, hit0));
    CHECK(pool.try_acquire_prefix_block(1, h1, hit1));
    CHECK(hit0 == s0[0] && hit1 == s0[1]);
    CHECK(pool.page_refcount(hit0) == 2 && pool.page_refcount(hit1) == 2);
    {
        const PagedKvPoolStats st = pool.stats();
        CHECK(st.active_pages == 2);
        CHECK(st.free_pages == 2);
        CHECK(st.cow_hits == 2);
    }
    CHECK(pool.sync_slot_block_table_to_device(1, stream));
    verify_slot_page(view, 1, 0, 0x1111ULL, d_err, stream);
    verify_slot_page(view, 1, 1, 0x2222ULL, d_err, stream);

    // CoW split on Slot 1 logical page 1 (ref==2 -> async D2D copy on `stream`)
    const int32_t copied_pid = pool.ensure_writable_page(1, 1, stream);
    CHECK(copied_pid >= 0 && copied_pid != hit1);
    CHECK(pool.page_refcount(hit1) == 1);
    CHECK(pool.page_refcount(copied_pid) == 1);
    CHECK(pool.stats().cow_copies == 1);
    CHECK(pool.sync_slot_block_table_to_device(1, stream));
    // Copied page MUST contain original 0x2222 pattern!
    verify_slot_page(view, 1, 1, 0x2222ULL, d_err, stream);

    // Mutating Slot 1's private page MUST NOT affect Slot 0's original page!
    write_slot_page(view, 1, 1, 0x9999ULL, stream);
    verify_slot_page(view, 1, 1, 0x9999ULL, d_err, stream);
    verify_slot_page(view, 0, 1, 0x2222ULL, d_err, stream);

    // ensure_writable_page on ref==1 MUST stay in-place (0 bytes copied)
    const int32_t inplace_pid = pool.ensure_writable_page(1, 1, stream);
    CHECK(inplace_pid == copied_pid);
    CHECK(pool.stats().cow_copies == 1);

    // Release Slot 1 and Slot 0 (keeping CoW prefixes) -> h0 and h1 move into LRU evictable queue
    pool.release_slot_pages(1, 0, /*keep_cow_prefix=*/true);
    pool.release_slot_pages(0, 0, /*keep_cow_prefix=*/true);
    {
        const PagedKvPoolStats st = pool.stats();
        CHECK(st.active_pages == 0);
        CHECK(st.cached_evictable_pages == 2); // s0[0] (h0) & s0[1] (h1)
        CHECK(st.free_pages == 2);
    }

    // Re-acquire h0 from LRU cache (ref 0->1) and verify bytes survived!
    int32_t promoted = -1;
    CHECK(pool.try_acquire_prefix_block(2, h0, promoted));
    CHECK(promoted == s0[0]);
    CHECK(pool.page_refcount(promoted) == 1);
    CHECK(pool.stats().cached_evictable_pages == 1);
    CHECK(pool.sync_slot_block_table_to_device(2, stream));
    verify_slot_page(view, 2, 0, 0x1111ULL, d_err, stream);

    // Now test LRU eviction order under full pressure (total_pages == 4)
    pool.release_slot_pages(2, 0, /*keep_cow_prefix=*/false);
    pool.evict_all_prefix_cache();
    CHECK(pool.stats().free_pages == 4 && pool.stats().cached_evictable_pages == 0);

    // Fill 4 blocks in distinct slots so we control exact release order: h0 (oldest), h1, h2, h3 (newest)
    std::vector<int32_t> b0, b1, b2, b3;
    CHECK(pool.alloc_pages_for_slot(0, 1, b0) && pool.register_prefix_block(b0[0], h0));
    CHECK(pool.alloc_pages_for_slot(1, 1, b1) && pool.register_prefix_block(b1[0], h1));
    CHECK(pool.alloc_pages_for_slot(2, 1, b2) && pool.register_prefix_block(b2[0], h2));
    CHECK(pool.alloc_pages_for_slot(3, 1, b3) && pool.register_prefix_block(b3[0], h3));
    pool.release_slot_pages(0, 0, true); // LRU front = h0
    pool.release_slot_pages(1, 0, true); // next = h1
    pool.release_slot_pages(2, 0, true); // next = h2
    pool.release_slot_pages(3, 0, true); // LRU back (MRU) = h3
    CHECK(pool.stats().free_pages == 0 && pool.stats().cached_evictable_pages == 4);

    // Allocate 2 new pages -> MUST evict oldest two (h0 and h1), retaining h2 and h3!
    const uint64_t evictions_before = pool.stats().cow_evictions;
    std::vector<int32_t> pressure_pages;
    CHECK(pool.alloc_pages_for_slot(4, 2, pressure_pages));
    CHECK(pressure_pages.size() == 2);
    CHECK(pressure_pages[0] == b0[0] && pressure_pages[1] == b1[0]);
    CHECK(pool.stats().cow_evictions == evictions_before + 2);

    int32_t probe = -1;
    CHECK(!pool.try_acquire_prefix_block(5, h0, probe));
    CHECK(!pool.try_acquire_prefix_block(5, h1, probe));
    CHECK(pool.try_acquire_prefix_block(5, h2, probe) && probe == b2[0]);
    CHECK(pool.try_acquire_prefix_block(5, h3, probe) && probe == b3[0]);

    pool.release_slot_pages(4, 0, false);
    pool.release_slot_pages(5, 0, false);
    pool.evict_all_prefix_cache();
    CHECK(pool.stats().active_pages == 0 && pool.stats().cached_evictable_pages == 0 && pool.stats().free_pages == 4);

    // 3b. Reverse-order chained prefix LRU eviction: single slot with 4 chained blocks [h0,h1,h2,h3]
    //     MUST evict deepest leaf blocks (h3, h2) BEFORE root prefix blocks (h0, h1)!
    {
        std::vector<int32_t> chain;
        CHECK(pool.alloc_pages_for_slot(0, 4, chain));
        CHECK(pool.register_prefix_block(chain[0], h0, tok_b0.data(), 512));
        CHECK(pool.register_prefix_block(chain[1], h1, tok_b1.data(), 512));
        CHECK(pool.register_prefix_block(chain[2], h2, tok_b2.data(), 512));
        CHECK(pool.register_prefix_block(chain[3], h3, tok_b3.data(), 512));

        // Exact token-sequence collision check: same hash + mismatched tokens MUST miss!
        std::vector<int32_t> tok_mismatch = tok_b0;
        tok_mismatch[17] ^= 1;
        int32_t col_probe = -1;
        CHECK(!pool.try_acquire_prefix_block(1, h0, col_probe, tok_mismatch.data(), 512));
        CHECK(pool.try_acquire_prefix_block(1, h0, col_probe, tok_b0.data(), 512) && col_probe == chain[0]);
        pool.release_slot_pages(1, 0, /*keep_cow_prefix=*/true);
        CHECK(pool.page_refcount(chain[0]) == 1);

        // Release slot 0: reverse push -> LRU front is chain[3] (h3), then chain[2] (h2), then h1, h0
        pool.release_slot_pages(0, 0, /*keep_cow_prefix=*/true);
        CHECK(pool.stats().free_pages == 0 && pool.stats().cached_evictable_pages == 4);

        // Allocate 2 new pages -> MUST evict h3 (chain[3]) and h2 (chain[2]) first, preserving h0 & h1!
        std::vector<int32_t> evicted_leaf;
        CHECK(pool.alloc_pages_for_slot(2, 2, evicted_leaf));
        CHECK(evicted_leaf.size() == 2);
        CHECK(evicted_leaf[0] == chain[3] && evicted_leaf[1] == chain[2]);

        int32_t p = -1;
        CHECK(!pool.try_acquire_prefix_block(3, h3, p));
        CHECK(!pool.try_acquire_prefix_block(3, h2, p));
        CHECK(pool.try_acquire_prefix_block(3, h0, p, tok_b0.data(), 512) && p == chain[0]);
        CHECK(pool.try_acquire_prefix_block(3, h1, p, tok_b1.data(), 512) && p == chain[1]);

        pool.release_slot_pages(2, 0, false);
        pool.release_slot_pages(3, 0, false);
        pool.evict_all_prefix_cache();
        CHECK(pool.stats().active_pages == 0 && pool.stats().cached_evictable_pages == 0 && pool.stats().free_pages == 4);
    }

    CK_CUDA(cudaStreamDestroy(stream));
    std::printf("[PASS] 3/6 CoW prefix hit + exact token collision guard + async D2D split + reverse-order prefix LRU eviction verified\n");
}

// ----------------------------------------------------------------------------
// 4. Journaled Lease Pre-Charge / Post-Free + OOM Transactional Rollback
// ----------------------------------------------------------------------------
static void test_leases_and_oom_transactional_rollback() {
    constexpr size_t kMiB = 1024ULL * 1024ULL;

    // 4a. Journaled lease pre-charge, extend, partial unmaterialized release, post-free release
    {
        PagedKvPoolConfig cfg;
        cfg.max_slots          = 8;
        cfg.max_pages_per_slot = 16;
        cfg.total_pages        = 8;
        cfg.num_layers         = 2;
        cfg.num_sub_tensors    = 2;
        cfg.sub_tensor_bytes   = {65536ULL, 4096ULL, 0ULL, 0ULL};
        cfg.device             = 0;

        VmmPagedBlockPool pool;
        CHECK(pool.init(cfg));

        uint64_t lease0 = 0, lease1 = 0, lease_fail = 777;
        CHECK(pool.try_reserve_lease(0, 5, lease0));
        CHECK(lease0 != 0);
        CHECK(pool.stats().leased_pages == 5 && pool.stats().active_pages == 0);

        // Over-headroom reserve must fail with zero mutation
        CHECK(!pool.try_reserve_lease(1, 4, lease_fail));
        CHECK(lease_fail == 777);
        CHECK(pool.stats().leased_pages == 5);

        // Exact remaining headroom succeeds
        CHECK(pool.try_reserve_lease(1, 3, lease1));
        CHECK(lease1 != 0 && lease1 != lease0);
        CHECK(pool.stats().leased_pages == 8);

        // Unleased slot cannot steal leased headroom
        std::vector<int32_t> denied;
        CHECK(!pool.alloc_pages_for_slot(2, 1, denied, /*lease_id=*/0));
        CHECK(denied.empty());
        CHECK(pool.stats().oom_rollbacks == 1);

        // Slot 0 CAN materialize its 5 pre-charged pages even though leased_pages == total_pages
        std::vector<int32_t> s0;
        CHECK(pool.alloc_pages_for_slot(0, 5, s0, lease0));
        CHECK(s0.size() == 5);
        CHECK(pool.stats().active_pages == 5 && pool.stats().leased_pages == 8);

        // Extend fails when no headroom remains
        CHECK(!pool.try_extend_lease(lease0, 1));
        CHECK(pool.stats().leased_pages == 8);

        // Release unmaterialized lease1 -> frees 3 pages of headroom
        pool.release_lease(lease1);
        CHECK(pool.stats().leased_pages == 5 && pool.stats().active_pages == 5);

        // Now extend lease0 by 2 and materialize 1 -> 1 remains unmaterialized
        CHECK(pool.try_extend_lease(lease0, 2));
        CHECK(pool.stats().leased_pages == 7);
        std::vector<int32_t> s0_ext;
        CHECK(pool.alloc_pages_for_slot(0, 1, s0_ext, lease0));
        CHECK(pool.stats().active_pages == 6 && pool.stats().leased_pages == 7);

        // Calling release_lease BEFORE freeing pages releases only the 1 unmaterialized page (leased >= active!)
        pool.release_lease(lease0);
        CHECK(pool.stats().leased_pages == 6 && pool.stats().active_pages == 6);

        // Physical free drops both active and leased to 0
        pool.release_slot_pages(0, 0, /*keep_cow_prefix=*/false);
        CHECK(pool.stats().active_pages == 0 && pool.stats().leased_pages == 0 && pool.stats().free_pages == 8);
    }

    // 4b. Budget-bounded lease capacity + OOM transactional rollback (0 leaked pages!)
    {
        PagedKvPoolConfig cfg;
        cfg.max_slots          = 8;
        cfg.max_pages_per_slot = 16;
        cfg.total_pages        = 8; // Requested 8 pages, but hard 6 MiB budget caps effective pool at 3 pages!
        cfg.num_layers         = 1;
        cfg.num_sub_tensors    = 1;
        cfg.sub_tensor_bytes   = {2ULL * kMiB, 0ULL, 0ULL, 0ULL};
        cfg.vram_budget_bytes  = 6ULL * kMiB;
        cfg.device             = 0;

        VmmPagedBlockPool pool;
        CHECK(pool.init(cfg));
        CHECK(pool.stats().total_pages == 3);
        CHECK(pool.stats().free_pages == 3);

        // Lease MUST NOT promise more pages than vram_budget_bytes can physically supply!
        uint64_t bad_lease = 999, ok_lease = 0;
        CHECK(!pool.try_reserve_lease(0, 4, bad_lease));
        CHECK(bad_lease == 999);
        CHECK(pool.try_reserve_lease(0, 3, ok_lease) && ok_lease != 0);
        CHECK(!pool.try_extend_lease(ok_lease, 1));
        pool.release_lease(ok_lease);

        std::vector<int32_t> s0;
        CHECK(pool.alloc_pages_for_slot(0, 1, s0));
        CHECK(s0.size() == 1 && s0[0] == 0);
        CHECK(pool.stats().active_pages == 1 && pool.stats().free_pages == 2);

        // Slot 1 asks for 4 pages (exceeds remaining 2 budgeted pages) -> clean transactional rollback!
        std::vector<int32_t> s1;
        CHECK(!pool.alloc_pages_for_slot(1, 4, s1));
        CHECK(s1.empty());
        CHECK(pool.slot_block_table_copy(1).empty());

        const PagedKvPoolStats st = pool.stats();
        CHECK(st.oom_rollbacks == 1);
        CHECK(st.active_pages == 1);
        CHECK(st.free_pages == 2);
        CHECK(st.leased_pages == 1);
        CHECK(st.committed_bytes <= 6ULL * kMiB);
        CHECK(pool.page_refcount(0) == 1);
        CHECK(pool.page_refcount(1) == 0);
        CHECK(pool.page_refcount(2) == 0);

        // Subsequent valid allocation of 2 pages (pages 1 & 2) MUST succeed cleanly (0 leaked pages!)
        CHECK(pool.alloc_pages_for_slot(1, 2, s1));
        CHECK(s1.size() == 2 && s1[0] == 1 && s1[1] == 2);
        CHECK(pool.stats().active_pages == 3 && pool.stats().free_pages == 0);
        CHECK(pool.stats().committed_bytes <= 6ULL * kMiB);
    }

    std::printf("[PASS] 4/6 Journaled leases (pre-charge/extend/unmat-release/post-free) + OOM transactional rollback (0 leaks)\n");
}

// ----------------------------------------------------------------------------
// 5. LazySlotStateSlab: Slot-0 Alias, Lazy Commit, Min-Index Reuse, 5x Leak Check, max_slots==1
// ----------------------------------------------------------------------------
static void test_lazy_slot_state_slab(unsigned long long* d_err) {
    constexpr size_t kMiB = 1024ULL * 1024ULL;
    constexpr size_t kSlotBytes = 4ULL * kMiB;
    constexpr size_t kSlotWords = kSlotBytes / sizeof(uint64_t);

    void* d_solo = nullptr;
    CK_CUDA(cudaMalloc(&d_solo, kSlotBytes));
    CK_CUDA(cudaDeviceSynchronize());

    // 5a. Slot-0 alias + lazy commit on slot 1+ + GPU verification + lowest-index reuse + trim
    {
        SlotStateSlabConfig cfg;
        cfg.max_slots        = 16;
        cfg.slot_bytes       = kSlotBytes;
        cfg.solo_slot0_alias = d_solo;
        cfg.device           = 0;

        LazySlotStateSlab slab;
        CHECK(slab.init(cfg));
        CHECK(slab.is_valid());
        {
            const SlotStateSlabStats st = slab.stats();
            CHECK(st.max_slots == 16);
            CHECK(st.active_slots == 0);
            CHECK(st.committed_slabs == 0);
            CHECK(st.committed_bytes == 0ULL);
            CHECK(st.slot0_aliased);
            CHECK(st.using_vmm);
            CHECK(st.slot_stride_bytes == kSlotBytes);
        }

        // Slot 0 aliases solo buffer with 0 VMM commits
        void* p0 = nullptr;
        CHECK(slab.acquire_slot(0, p0));
        CHECK(p0 == d_solo);
        CHECK(slab.slot_ptr(0) == d_solo);
        CHECK(slab.stats().committed_bytes == 0ULL);
        CHECK(slab.stats().active_slots == 1);

        // Slot 1 lazily commits 1st dynamic slab (4 MiB)
        void* p1 = nullptr;
        CHECK(slab.acquire_slot(1, p1));
        CHECK(p1 != nullptr && p1 != d_solo);
        CHECK(slab.stats().committed_bytes == 4ULL * kMiB);
        CHECK(slab.stats().committed_slabs == 1);
        CHECK(slab.stats().active_slots == 2);

        // Slot 2 lazily commits 2nd dynamic slab (8 MiB)
        void* p2 = nullptr;
        CHECK(slab.acquire_slot(2, p2));
        CHECK(p2 != nullptr && p2 != p1 && p2 != d_solo);
        CHECK(slab.stats().committed_bytes == 8ULL * kMiB);
        CHECK(slab.stats().committed_slabs == 2);

        // Sync d_slot_ptrs_ and verify GPU kernel writes/reads via d_slot_ptrs()
        CHECK(slab.sync_slot_ptrs_to_device());
        write_slab_slot_kernel<<<128, 256>>>(slab.d_slot_ptrs(), 0, kSlotWords, 0x5010ULL);
        write_slab_slot_kernel<<<128, 256>>>(slab.d_slot_ptrs(), 1, kSlotWords, 0x5011ULL);
        write_slab_slot_kernel<<<128, 256>>>(slab.d_slot_ptrs(), 2, kSlotWords, 0x5012ULL);
        CK_CUDA(cudaDeviceSynchronize());

        for (int s = 0; s < 3; ++s) {
            CK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
            verify_slab_slot_kernel<<<128, 256>>>(slab.d_slot_ptrs(), s, kSlotWords, 0x5010ULL + static_cast<uint64_t>(s), d_err);
            CK_CUDA(cudaDeviceSynchronize());
            unsigned long long h_err = 9999;
            CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            CHECK(h_err == 0ULL);
        }

        // Release slot 1, acquire slot 3 -> MUST reuse slab 0 (p1) without growing committed_bytes!
        slab.release_slot(1);
        CHECK(slab.slot_ptr(1) == nullptr);
        void* p3 = nullptr;
        CHECK(slab.acquire_slot(3, p3));
        CHECK(p3 == p1);
        CHECK(slab.stats().committed_bytes == 8ULL * kMiB);

        // Release all dynamic slots and trim tail back to 0 MiB
        slab.release_slot(2);
        slab.release_slot(3);
        CK_CUDA(cudaDeviceSynchronize());
        CHECK(slab.trim_unused_tail());
        CHECK(slab.stats().committed_bytes == 0ULL);
        CHECK(slab.stats().committed_slabs == 0);
        // Slot 0 solo alias remains valid and intact!
        slab.release_slot(0);
        CHECK(slab.stats().active_slots == 0);
    }

    // 5b. `max_slots == 1 && solo_slot0_alias != nullptr` edge case (0 dynamic slots!)
    {
        SlotStateSlabConfig cfg1;
        cfg1.max_slots        = 1;
        cfg1.slot_bytes       = kSlotBytes;
        cfg1.solo_slot0_alias = d_solo;
        cfg1.device           = 0;

        LazySlotStateSlab slab1;
        CHECK(slab1.init(cfg1));
        CHECK(slab1.is_valid());
        const SlotStateSlabStats st1 = slab1.stats();
        CHECK(st1.max_slots == 1);
        CHECK(st1.slot0_aliased);
        CHECK(st1.reserved_bytes == 0ULL);
        CHECK(st1.committed_bytes == 0ULL);
        CHECK(st1.committed_slabs == 0);
        CHECK(slab1.d_slot_ptrs() != nullptr);
        CHECK(slab1.slot_ptr(0) == d_solo);

        // Verify device d_slot_ptrs()[0] ALREADY points to d_solo right after init()
        CK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
        check_ptr_eq_kernel<<<1, 1>>>(slab1.d_slot_ptrs(), 0, d_solo, d_err);
        CK_CUDA(cudaDeviceSynchronize());
        unsigned long long h_err = 9999;
        CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CHECK(h_err == 0ULL);

        void* p0 = nullptr;
        CHECK(slab1.acquire_slot(0, p0) && p0 == d_solo);
        void* p_bad = nullptr;
        CHECK(!slab1.acquire_slot(1, p_bad));
        CHECK(slab1.trim_unused_tail());
        slab1.release_slot(0);
    }

    // 5c. 5x create/destroy cycle leak check (both VmmPagedBlockPool + LazySlotStateSlab)
    CK_CUDA(cudaDeviceSynchronize());
    const size_t used_before_5x = query_used_vram_bytes();
    for (int cyc = 0; cyc < 5; ++cyc) {
        PagedKvPoolConfig pcfg;
        pcfg.max_slots          = 16;
        pcfg.max_pages_per_slot = 64;
        pcfg.total_pages        = 64;
        pcfg.num_layers         = 13;
        pcfg.num_sub_tensors    = 2;
        pcfg.sub_tensor_bytes   = {131072ULL, 8192ULL, 0ULL, 0ULL};
        pcfg.device             = 0;

        VmmPagedBlockPool pool;
        CHECK(pool.init(pcfg));
        std::vector<int32_t> pages;
        CHECK(pool.alloc_pages_for_slot(0, 8, pages));
        CHECK(pool.sync_slot_block_table_to_device(0));
        write_slot_page(pool.device_view(), 0, 0, 0x7000ULL + static_cast<uint64_t>(cyc));
        verify_slot_page(pool.device_view(), 0, 0, 0x7000ULL + static_cast<uint64_t>(cyc), d_err);

        SlotStateSlabConfig scfg;
        scfg.max_slots        = 16;
        scfg.slot_bytes       = kSlotBytes;
        scfg.solo_slot0_alias = d_solo;
        scfg.device           = 0;

        LazySlotStateSlab slab;
        CHECK(slab.init(scfg));
        void* p1 = nullptr;
        void* p2 = nullptr;
        CHECK(slab.acquire_slot(1, p1));
        CHECK(slab.acquire_slot(2, p2));
        CHECK(slab.sync_slot_ptrs_to_device());
        write_slab_slot_kernel<<<64, 256>>>(slab.d_slot_ptrs(), 1, kSlotWords, 0x8000ULL + static_cast<uint64_t>(cyc));
        CK_CUDA(cudaDeviceSynchronize());
    }
    CK_CUDA(cudaDeviceSynchronize());
    const int64_t leak_5x = static_cast<int64_t>(query_used_vram_bytes()) - static_cast<int64_t>(used_before_5x);
    CHECK(leak_5x <= static_cast<int64_t>(4ULL * kMiB));

    CK_CUDA(cudaFree(d_solo));
    std::printf("[PASS] 5/6 LazySlotStateSlab slot0-alias + lazy commit + reuse + max_slots==1 + 5x cycle delta=%.2f MiB (0 leak)\n",
                bytes_to_mib(leak_5x));
}

// ----------------------------------------------------------------------------
// 6. Hardening Edge Cases: Sub-Granule Budget Rejection, cudaMalloc Fallback,
//    Null Solo Alias, Tight-Budget CoW Split, and Concurrent Host Inspection
// ----------------------------------------------------------------------------
static void test_hardening_and_edge_cases(unsigned long long* d_err) {
    constexpr size_t kMiB = 1024ULL * 1024ULL;

    // 6a. Sub-granule vram_budget_bytes (< 2 MiB VMM chunk) MUST fail init() cleanly
    {
        PagedKvPoolConfig pcfg;
        pcfg.max_slots         = 4;
        pcfg.max_pages_per_slot = 8;
        pcfg.total_pages       = 4;
        pcfg.num_layers        = 1;
        pcfg.num_sub_tensors   = 1;
        pcfg.sub_tensor_bytes  = {262144ULL, 0ULL, 0ULL, 0ULL};
        pcfg.vram_budget_bytes = 1ULL * kMiB; // < 2 MiB VMM granule!
        pcfg.device            = 0;

        VmmPagedBlockPool pool;
        CHECK(!pool.init(pcfg));
        CHECK(!pool.is_valid());
        CHECK(!pool.last_error().empty());

        // Same check for total_pages == 0 derived path
        pcfg.total_pages = 0;
        CHECK(!pool.init(pcfg));
        CHECK(!pool.is_valid());
        CHECK(!pool.last_error().empty());

        SlotStateSlabConfig scfg;
        scfg.max_slots         = 4;
        scfg.slot_bytes        = 262144ULL;
        scfg.vram_budget_bytes = 1ULL * kMiB; // < 2 MiB VMM granule!
        scfg.device            = 0;

        LazySlotStateSlab slab;
        CHECK(!slab.init(scfg));
        CHECK(!slab.is_valid());
        CHECK(!slab.last_error().empty());
    }

    // 6b. Graceful force_cuda_malloc_fallback = true for both VmmPagedBlockPool & LazySlotStateSlab
    //     MUST enforce vram_budget_bytes BEFORE cudaMalloc reservation (committed_bytes <= vram_budget_bytes!)
    {
        const size_t page_bytes = 2ULL * (65536ULL + 4096ULL);
        PagedKvPoolConfig pcfg;
        pcfg.max_slots                  = 4;
        pcfg.max_pages_per_slot         = 8;
        pcfg.total_pages                = 4;
        pcfg.num_layers                 = 2;
        pcfg.num_sub_tensors            = 2;
        pcfg.sub_tensor_bytes           = {65536ULL, 4096ULL, 0ULL, 0ULL};
        pcfg.vram_budget_bytes          = 3ULL * page_bytes; // clamps reservation from 4 -> 3 pages!
        pcfg.force_cuda_malloc_fallback = true;
        pcfg.device                     = 0;

        VmmPagedBlockPool pool;
        CHECK(pool.init(pcfg));
        CHECK(pool.is_valid());
        CHECK(!pool.stats().using_vmm);
        CHECK(pool.stats().total_pages == 3);
        CHECK(pool.stats().committed_bytes == pool.stats().reserved_bytes);
        CHECK(pool.stats().committed_bytes <= pcfg.vram_budget_bytes);

        std::vector<int32_t> pages;
        CHECK(pool.alloc_pages_for_slot(0, 3, pages));
        CHECK(pool.sync_slot_block_table_to_device(0));
        write_slot_page(pool.device_view(), 0, 1, 0xFB01ULL);
        verify_slot_page(pool.device_view(), 0, 1, 0xFB01ULL, d_err);

        // 4th page exceeds clamped budget capacity under cudaMalloc fallback
        std::vector<int32_t> over;
        CHECK(!pool.alloc_pages_for_slot(1, 1, over));
        CHECK(over.empty());
        CHECK(pool.stats().oom_rollbacks == 1);

        // Fallback with budget < 1 page MUST fail init() cleanly
        pcfg.vram_budget_bytes = page_bytes - 1ULL;
        CHECK(!pool.init(pcfg));
        CHECK(!pool.is_valid());

        SlotStateSlabConfig scfg;
        scfg.max_slots                  = 4;
        scfg.slot_bytes                 = 262144ULL;
        scfg.vram_budget_bytes          = 2ULL * 262144ULL; // clamps cudaMalloc fallback from 4 -> 2 slabs!
        scfg.force_cuda_malloc_fallback = true;
        scfg.device                     = 0;

        LazySlotStateSlab slab;
        CHECK(slab.init(scfg));
        CHECK(slab.is_valid());
        CHECK(!slab.stats().using_vmm);
        CHECK(slab.stats().committed_bytes <= scfg.vram_budget_bytes);
        CHECK(slab.stats().reserved_bytes <= scfg.vram_budget_bytes);

        void* p0 = nullptr;
        void* p1 = nullptr;
        void* p2 = nullptr;
        CHECK(slab.acquire_slot(0, p0) && p0 != nullptr);
        CHECK(slab.acquire_slot(1, p1) && p1 != nullptr);
        CHECK(!slab.acquire_slot(2, p2)); // only 2 slabs fit in vram_budget_bytes
        CHECK(slab.sync_slot_ptrs_to_device());
        write_slab_slot_kernel<<<32, 256>>>(slab.d_slot_ptrs(), 0, 262144ULL / sizeof(uint64_t), 0xFB02ULL);
        CK_CUDA(cudaDeviceSynchronize());
        CK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
        verify_slab_slot_kernel<<<32, 256>>>(slab.d_slot_ptrs(), 0, 262144ULL / sizeof(uint64_t), 0xFB02ULL, d_err);
        CK_CUDA(cudaDeviceSynchronize());
        unsigned long long h_err = 9999;
        CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CHECK(h_err == 0ULL);

        // Verify optional zero_on_acquire clears reused slab bytes cleanly!
        slab.release_slot(0);
        void* p0_zeroed = nullptr;
        CHECK(slab.acquire_slot(2, p0_zeroed, /*zero_on_acquire=*/true) && p0_zeroed == p0);
        CK_CUDA(cudaDeviceSynchronize());
        uint64_t first_word = 12345ULL;
        CK_CUDA(cudaMemcpy(&first_word, p0_zeroed, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CHECK(first_word == 0ULL);

        // Fallback slab with budget < 1 slab MUST fail init() cleanly
        scfg.vram_budget_bytes = 262144ULL - 1ULL;
        CHECK(!slab.init(scfg));
        CHECK(!slab.is_valid());
    }

    // 6c. LazySlotStateSlab with solo_slot0_alias == nullptr (slot 0 lazily VMM-backed)
    {
        constexpr size_t kSlabBytes = 2ULL * kMiB;
        SlotStateSlabConfig scfg;
        scfg.max_slots        = 4;
        scfg.slot_bytes       = kSlabBytes;
        scfg.solo_slot0_alias = nullptr;
        scfg.device           = 0;

        LazySlotStateSlab slab;
        CHECK(slab.init(scfg));
        CHECK(!slab.stats().slot0_aliased);
        CHECK(slab.stats().using_vmm);
        CHECK(slab.stats().committed_bytes == 0ULL);
        CHECK(slab.slot_ptr(0) == nullptr);

        void* p0 = nullptr;
        CHECK(slab.acquire_slot(0, p0) && p0 != nullptr);
        CHECK(slab.slot_ptr(0) == p0);
        CHECK(slab.stats().committed_bytes == kSlabBytes);
        CHECK(slab.sync_slot_ptrs_to_device());

        write_slab_slot_kernel<<<64, 256>>>(slab.d_slot_ptrs(), 0, kSlabBytes / sizeof(uint64_t), 0x6C00ULL);
        CK_CUDA(cudaDeviceSynchronize());
        CK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
        verify_slab_slot_kernel<<<64, 256>>>(slab.d_slot_ptrs(), 0, kSlabBytes / sizeof(uint64_t), 0x6C00ULL, d_err);
        CK_CUDA(cudaDeviceSynchronize());
        unsigned long long h_err = 9999;
        CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CHECK(h_err == 0ULL);

        slab.release_slot(0);
        CHECK(slab.slot_ptr(0) == nullptr);
        CK_CUDA(cudaDeviceSynchronize());
        CHECK(slab.trim_unused_tail());
        CHECK(slab.stats().committed_bytes == 0ULL);
    }

    // 6d. ensure_writable_page under tight VRAM budget: rollback when full + CoW-eviction recovery!
    {
        cudaStream_t stream = nullptr;
        CK_CUDA(cudaStreamCreate(&stream));

        PagedKvPoolConfig pcfg;
        pcfg.max_slots               = 4;
        pcfg.max_pages_per_slot      = 8;
        pcfg.total_pages             = 4; // 8 MiB VA, hard budget caps physical commits at 4 MiB (2 pages!)
        pcfg.num_layers              = 1;
        pcfg.num_sub_tensors         = 1;
        pcfg.sub_tensor_bytes        = {2ULL * kMiB, 0ULL, 0ULL, 0ULL};
        pcfg.vram_budget_bytes       = 4ULL * kMiB;
        pcfg.enable_cow_prefix_cache = true;
        pcfg.device                  = 0;

        VmmPagedBlockPool pool;
        CHECK(pool.init(pcfg));
        const PagedKvDeviceView view = pool.device_view();

        std::vector<int32_t> s0, s2;
        CHECK(pool.alloc_pages_for_slot(0, 1, s0)); // page 0 (2 MiB)
        CHECK(pool.alloc_pages_for_slot(2, 1, s2)); // page 1 (4 MiB == budget cap)
        CHECK(pool.sync_all_block_tables_to_device(stream));
        write_slot_page(view, 0, 0, 0x6D00ULL, stream);
        write_slot_page(view, 2, 0, 0x6D02ULL, stream);
        CK_CUDA(cudaStreamSynchronize(stream));

        const uint64_t h0 = 0xCAFE0001ULL;
        const uint64_t h2 = 0xCAFE0002ULL;
        CHECK(pool.register_prefix_block(s0[0], h0));
        CHECK(pool.register_prefix_block(s2[0], h2));

        int32_t shared_p0 = -1;
        CHECK(pool.try_acquire_prefix_block(1, h0, shared_p0) && shared_p0 == s0[0]);
        CHECK(pool.page_refcount(s0[0]) == 2);

        // Budget is full (4 MiB) and cow_lru_ is empty -> CoW split MUST fail cleanly (-1) with intact mapping
        CHECK(pool.ensure_writable_page(1, 0, stream) == -1);
        CHECK(pool.stats().oom_rollbacks == 1);
        CHECK(pool.page_refcount(s0[0]) == 2);
        CHECK(pool.slot_block_table_copy(1).size() == 1 && pool.slot_block_table_copy(1)[0] == s0[0]);

        // Release slot 2 keeping its CoW prefix -> page 1 enters cow_lru_ (already committed within 4 MiB!)
        pool.release_slot_pages(2, 0, /*keep_cow_prefix=*/true);
        CHECK(pool.stats().cached_evictable_pages == 1);

        // Retry CoW split: evicts page 1 from cow_lru_ (within 4 MiB budget!), copies page 0 -> page 1!
        const int32_t split_pid = pool.ensure_writable_page(1, 0, stream);
        CHECK(split_pid == s2[0]);
        CHECK(pool.last_error().empty());
        CHECK(pool.page_refcount(s0[0]) == 1);
        CHECK(pool.page_refcount(split_pid) == 1);
        CHECK(pool.stats().cow_copies == 1);
        CHECK(pool.stats().cow_evictions == 1);
        CHECK(pool.stats().committed_bytes <= 4ULL * kMiB);

        CHECK(pool.sync_slot_block_table_to_device(1, stream));
        verify_slot_page(view, 1, 0, 0x6D00ULL, d_err, stream);
        verify_slot_page(view, 0, 0, 0x6D00ULL, d_err, stream);

        CK_CUDA(cudaStreamDestroy(stream));
    }

    // 6e. Concurrent host inspection (`slot_ptr()`, `host_page_sub_ptr()`, `device_view()`, `stats()`)
    {
        PagedKvPoolConfig pcfg;
        pcfg.max_slots          = 8;
        pcfg.max_pages_per_slot = 16;
        pcfg.total_pages        = 16;
        pcfg.num_layers         = 2;
        pcfg.num_sub_tensors    = 2;
        pcfg.sub_tensor_bytes   = {65536ULL, 4096ULL, 0ULL, 0ULL};
        pcfg.device             = 0;

        VmmPagedBlockPool pool;
        CHECK(pool.init(pcfg));

        SlotStateSlabConfig scfg;
        scfg.max_slots  = 8;
        scfg.slot_bytes = 262144ULL;
        scfg.device     = 0;

        LazySlotStateSlab slab;
        CHECK(slab.init(scfg));

        std::atomic<bool> reader_started{false};
        std::atomic<bool> stop_reader{false};
        std::atomic<uint64_t> reads_done{0};

        std::thread reader([&]() {
            reader_started.store(true, std::memory_order_release);
            while (!stop_reader.load(std::memory_order_acquire)) {
                const PagedKvDeviceView v = pool.device_view();
                uint8_t* p = pool.host_page_sub_ptr(0, 0, 0);
                CHECK(v.pool_base != nullptr && p == v.page_sub_ptr(0, 0, 0));
                const PagedKvPoolStats pst = pool.stats();
                CHECK(pst.free_pages + pst.active_pages + pst.cached_evictable_pages == pst.total_pages);
                (void)slab.slot_ptr(0);
                (void)slab.slot_ptr(1);
                const SlotStateSlabStats sst = slab.stats();
                CHECK(sst.active_slots >= 0 && sst.active_slots <= sst.max_slots);
                reads_done.fetch_add(1, std::memory_order_relaxed);
            }
        });

        while (!reader_started.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }

        for (int iter = 0; iter < 100; ++iter) {
            std::vector<int32_t> pages;
            CHECK(pool.alloc_pages_for_slot(iter % 4, 2, pages));
            pool.release_slot_pages(iter % 4, 0, false);

            void* sp = nullptr;
            CHECK(slab.acquire_slot(iter % 4, sp) && sp != nullptr);
            slab.release_slot(iter % 4);
        }

        while (reads_done.load(std::memory_order_relaxed) == 0ULL) {
            std::this_thread::yield();
        }
        stop_reader.store(true, std::memory_order_release);
        reader.join();
        CHECK(reads_done.load() > 0ULL);
    }

    std::printf("[PASS] 6/6 Hardening checks (sub-granule budget reject, cudaMalloc fallback, null alias, tight-budget CoW, concurrent inspect)\n");
}

int main() {
    CK_CUDA(cudaSetDevice(0));
    CK_CUDA(cudaFree(nullptr));
    unsigned long long* d_err = nullptr;
    CK_CUDA(cudaMalloc(&d_err, sizeof(unsigned long long)));
    CK_CUDA(cudaDeviceSynchronize());

    CHECK(VmmLazyKvArena::driver_vmm_symbols_loaded());

    test_init_zero_commit_and_multilayer_packing();
    test_alloc_free_and_gpu_view_rw(d_err);
    test_cow_prefix_copy_and_lru_eviction(d_err);
    test_leases_and_oom_transactional_rollback();
    test_lazy_slot_state_slab(d_err);
    test_hardening_and_edge_cases(d_err);

    CK_CUDA(cudaFree(d_err));
    std::printf("[PASS] test_paged_kv_pool: ALL 6 GPU paged KV pool & lazy slot slab checks verified!\n");
    return 0;
}
