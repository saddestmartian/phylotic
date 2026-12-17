#pragma once
// Option C Static Zero-Fragmentation GPU VRAM Arena + TensorFold 512-Token Paged KV Pool
// + Windows WDDM Anti-Deadlock Event Polling Guard (NEVER memory-only spin!).

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <chrono>
#include <vector>

namespace optc {

inline void cuda_check(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("CUDA error at ") + file + ":" + std::to_string(line) + " — " + cudaGetErrorString(err)
        );
    }
}
#define OPTC_CK(expr) ::optc::cuda_check((expr), __FILE__, __LINE__)

// Hard Invariant #2 (from TensorFold/Strata audit):
// Under Windows WDDM, never spin on pinned host memory without pumping the CUDA driver queue!
// Polling cudaEventQuery() guarantees WDDM flushes command buffers immediately with sub-10us latency.
inline void wddm_safe_wait_event(cudaEvent_t ev, int spin_yield_every = 64) {
    int polls = 0;
    while (true) {
        cudaError_t st = cudaEventQuery(ev);
        if (st == cudaSuccess) return;
        if (st != cudaErrorNotReady) OPTC_CK(st);
        if ((++polls % spin_yield_every) == 0) {
            std::this_thread::yield();
        }
    }
}

class StaticVramArena {
public:
    static constexpr size_t kAlign = 256;

    explicit StaticVramArena(size_t capacity_bytes) : cap_(capacity_bytes) {
        OPTC_CK(cudaMalloc(&base_, cap_));
    }

    ~StaticVramArena() {
        if (base_) cudaFree(base_);
    }

    StaticVramArena(const StaticVramArena&) = delete;
    StaticVramArena& operator=(const StaticVramArena&) = delete;

    void* alloc(size_t bytes) {
        size_t aligned = (offset_ + kAlign - 1) & ~(kAlign - 1);
        if (aligned + bytes > cap_) {
            throw std::runtime_error("StaticVramArena OOM: requested " + std::to_string(bytes) +
                                     " bytes, remaining " + std::to_string(cap_ - aligned));
        }
        void* ptr = static_cast<uint8_t*>(base_) + aligned;
        offset_ = aligned + bytes;
        if (offset_ > peak_) peak_ = offset_;
        return ptr;
    }

    template <typename T>
    T* alloc_typed(size_t count) {
        return static_cast<T*>(alloc(count * sizeof(T)));
    }

    size_t save_mark() const { return offset_; }
    void rewind(size_t mark) { offset_ = mark; }
    size_t used_bytes() const { return offset_; }
    size_t peak_bytes() const { return peak_; }
    size_t capacity_bytes() const { return cap_; }

private:
    void* base_ = nullptr;
    size_t cap_ = 0;
    size_t offset_ = 0;
    size_t peak_ = 0;
};

// TensorFold-style 512-token Paged KV Pool Allocator (supports 64+ concurrent streams with zero per-stream 1M reservation)
class PagedKvPool {
public:
    PagedKvPool(StaticVramArena& arena, int num_pages, int page_tokens, size_t bytes_per_token_all_layers)
        : num_pages_(num_pages), page_tokens_(page_tokens),
          page_bytes_(static_cast<size_t>(page_tokens) * bytes_per_token_all_layers) {
        pool_base_ = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(num_pages_) * page_bytes_));
        free_list_.reserve(num_pages_);
        for (int i = num_pages_ - 1; i >= 0; --i) free_list_.push_back(i);
    }

    int acquire_page() {
        if (free_list_.empty()) throw std::runtime_error("PagedKvPool exhausted");
        int id = free_list_.back();
        free_list_.pop_back();
        return id;
    }

    void release_page(int page_id) {
        free_list_.push_back(page_id);
    }

    uint8_t* page_ptr(int page_id) const {
        return pool_base_ + static_cast<size_t>(page_id) * page_bytes_;
    }

    int free_pages() const { return static_cast<int>(free_list_.size()); }
    int total_pages() const { return num_pages_; }
    int page_tokens() const { return page_tokens_; }
    size_t page_bytes() const { return page_bytes_; }

private:
    uint8_t* pool_base_ = nullptr;
    int num_pages_ = 0;
    int page_tokens_ = 512;
    size_t page_bytes_ = 0;
    std::vector<int> free_list_;
};

} // namespace optc
