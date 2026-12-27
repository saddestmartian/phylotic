#pragma once
// Phylotic CUDA Async DMA Companion for Persistent NVMe Disk KV Cache (`disk_kv_dma.hpp`)
//
// Keeps `include/optc/disk_kv_cache.hpp` 100% pure C++20 (zero CUDA headers) while providing:
//   - `DiskKvDmaStagingRing`: lazy-allocated (0 B idle when unused) reusable ring of N x 4 MiB
//     4 KiB-aligned `cudaHostAlloc(..., cudaHostAllocDefault)` pinned buffers + per-slot `cudaEvent_t`.
//   - `DiskKvDeviceSpan`: scatter target descriptor `{void* dst; size_t offset; size_t bytes;}`.
//   - `restore_spans_async(...)`: pipelines `DiskKvCache::get_streamed()` Win32 direct IOCP
//     chunks straight from NVMe -> pinned staging slot -> `cudaMemcpyAsync(..., st_dma)` across
//     arbitrary GPU/host KV spans, recording `cudaEvent_t` per slot before recycling back to IOCP.
//   - Atomicity: returns `DiskKvStatus::kOk` ONLY after full Merkle-root / SHA-256 verification
//     passes (on `kErrCorruptPayload` or any error, drains in-flight slot DMA cleanly and returns
//     non-kOk so caller resets inactive KV buffers).

#include "optc/disk_kv_cache.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace optc {

struct DiskKvDeviceSpan {
    void*          dst    = nullptr;
    size_t         offset = 0;
    size_t         bytes  = 0;
    cudaMemcpyKind kind   = cudaMemcpyHostToDevice;
};

struct DiskKvDmaRestoreOptions {
    int  queue_depth    = 4;
    int  hash_threads   = 4;
    bool force_buffered = false;
    bool sync_stream    = true; // Synchronize st_dma before returning kOk so GPU buffers are ready
};

struct DiskKvDmaStats {
    uint64_t payload_bytes    = 0;
    uint64_t bytes_scattered  = 0;
    size_t   chunks_received  = 0;
    size_t   dma_copies       = 0;
    double   total_ms         = 0.0;
    double   h2d_tail_ms      = 0.0;
    bool     used_direct_iocp = false;
    uint32_t format_version   = 0;
};

class DiskKvDmaStagingRing {
public:
    static constexpr int    kDefaultNumSlots = 4;
    static constexpr int    kMinNumSlots     = 2;
    static constexpr int    kMaxNumSlots     = 16;
    static constexpr size_t kDefaultSlotBytes = DiskKvCache::kDefaultMerkleChunkBytes; // 4 MiB

    explicit DiskKvDmaStagingRing(
        int num_slots = kDefaultNumSlots,
        size_t slot_bytes = kDefaultSlotBytes
    ) noexcept
        : num_slots_((std::max)(kMinNumSlots, (std::min)(num_slots, kMaxNumSlots))),
          slot_bytes_(align_slot_bytes(slot_bytes)) {}

    ~DiskKvDmaStagingRing() {
        release();
    }

    DiskKvDmaStagingRing(const DiskKvDmaStagingRing&) = delete;
    DiskKvDmaStagingRing& operator=(const DiskKvDmaStagingRing&) = delete;

    DiskKvDmaStagingRing(DiskKvDmaStagingRing&& other) noexcept
        : num_slots_(other.num_slots_),
          slot_bytes_(other.slot_bytes_),
          ptrs_(std::move(other.ptrs_)),
          events_(std::move(other.events_)),
          slot_pending_(std::move(other.slot_pending_)) {
        other.ptrs_.clear();
        other.events_.clear();
        other.slot_pending_.clear();
    }

    DiskKvDmaStagingRing& operator=(DiskKvDmaStagingRing&& other) noexcept {
        if (this != &other) {
            release();
            num_slots_    = other.num_slots_;
            slot_bytes_   = other.slot_bytes_;
            ptrs_         = std::move(other.ptrs_);
            events_       = std::move(other.events_);
            slot_pending_ = std::move(other.slot_pending_);
            other.ptrs_.clear();
            other.events_.clear();
            other.slot_pending_.clear();
        }
        return *this;
    }

    int num_slots() const noexcept { return num_slots_; }
    size_t slot_bytes() const noexcept { return slot_bytes_; }
    bool is_allocated() const noexcept { return !ptrs_.empty(); }
    size_t allocated_bytes() const noexcept {
        return ptrs_.empty() ? 0u : (ptrs_.size() * slot_bytes_);
    }

    void* const* slot_ptrs() const noexcept {
        return ptrs_.empty() ? nullptr : ptrs_.data();
    }

    cudaEvent_t slot_event(int idx) const noexcept {
        if (idx < 0 || static_cast<size_t>(idx) >= events_.size()) return nullptr;
        return events_[static_cast<size_t>(idx)];
    }

    // Lazily allocates `num_slots_` x `slot_bytes_` 4 KiB-aligned pinned host buffers + events.
    // Remains 0 B allocated until first call!
    cudaError_t ensure_allocated() noexcept {
        if (!ptrs_.empty()) {
            return cudaSuccess;
        }
        ptrs_.assign(static_cast<size_t>(num_slots_), nullptr);
        events_.assign(static_cast<size_t>(num_slots_), nullptr);
        slot_pending_.assign(static_cast<size_t>(num_slots_), false);

        for (int i = 0; i < num_slots_; ++i) {
            void* p = nullptr;
            cudaError_t ce = cudaHostAlloc(&p, slot_bytes_, cudaHostAllocDefault);
            if (ce != cudaSuccess || p == nullptr) {
                release();
                return (ce != cudaSuccess) ? ce : cudaErrorMemoryAllocation;
            }
            ptrs_[static_cast<size_t>(i)] = p;

            cudaEvent_t ev = nullptr;
            ce = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            if (ce != cudaSuccess || ev == nullptr) {
                release();
                return (ce != cudaSuccess) ? ce : cudaErrorUnknown;
            }
            events_[static_cast<size_t>(i)] = ev;
        }
        return cudaSuccess;
    }

    cudaError_t record_slot(int idx, cudaStream_t st) noexcept {
        if (idx < 0 || static_cast<size_t>(idx) >= events_.size()) {
            return cudaErrorInvalidValue;
        }
        const cudaError_t ce = cudaEventRecord(events_[static_cast<size_t>(idx)], st);
        if (ce == cudaSuccess) {
            slot_pending_[static_cast<size_t>(idx)] = true;
        }
        return ce;
    }

    cudaError_t wait_slot(int idx) noexcept {
        if (idx < 0 || static_cast<size_t>(idx) >= events_.size()) {
            return cudaErrorInvalidValue;
        }
        if (!slot_pending_[static_cast<size_t>(idx)]) {
            return cudaSuccess;
        }
        const cudaError_t ce = cudaEventSynchronize(events_[static_cast<size_t>(idx)]);
        slot_pending_[static_cast<size_t>(idx)] = false;
        return ce;
    }

    cudaError_t sync_all_slots() noexcept {
        cudaError_t first_err = cudaSuccess;
        for (size_t i = 0; i < events_.size(); ++i) {
            if (slot_pending_[i] && events_[i] != nullptr) {
                const cudaError_t ce = cudaEventSynchronize(events_[i]);
                if (ce != cudaSuccess && first_err == cudaSuccess) {
                    first_err = ce;
                }
                slot_pending_[i] = false;
            }
        }
        return first_err;
    }

    void release() noexcept {
        (void)sync_all_slots();
        for (cudaEvent_t ev : events_) {
            if (ev != nullptr) {
                (void)cudaEventDestroy(ev);
            }
        }
        for (void* p : ptrs_) {
            if (p != nullptr) {
                (void)cudaFreeHost(p);
            }
        }
        events_.clear();
        ptrs_.clear();
        slot_pending_.clear();
    }

    // Convenience member wrapper around `optc::restore_spans_async`.
    DiskKvStatus restore_spans_async(
        DiskKvCache& cache,
        const std::string& expected_model_fingerprint,
        const std::string& prefix_hash_hex,
        const std::string& expected_kv_mode,
        const DiskKvDeviceSpan* spans,
        size_t span_count,
        cudaStream_t st_dma,
        DiskKvEntryMeta* out_meta = nullptr,
        const DiskKvDmaRestoreOptions& dma_opts = {},
        DiskKvDmaStats* out_stats = nullptr
    );

    DiskKvStatus restore_spans_async(
        DiskKvCache& cache,
        const std::string& expected_model_fingerprint,
        const std::string& prefix_hash_hex,
        const std::string& expected_kv_mode,
        const std::vector<DiskKvDeviceSpan>& spans,
        cudaStream_t st_dma,
        DiskKvEntryMeta* out_meta = nullptr,
        const DiskKvDmaRestoreOptions& dma_opts = {},
        DiskKvDmaStats* out_stats = nullptr
    );

private:
    static size_t align_slot_bytes(size_t bytes) noexcept {
        constexpr size_t kAlign = DiskKvCache::kSectorAlign;
        if (bytes < kAlign) bytes = kAlign;
        if (bytes > DiskKvCache::kMaxMerkleChunkBytes) bytes = DiskKvCache::kMaxMerkleChunkBytes;
        return (bytes + (kAlign - 1)) & ~(kAlign - 1);
    }

    int                      num_slots_  = kDefaultNumSlots;
    size_t                   slot_bytes_ = kDefaultSlotBytes;
    std::vector<void*>       ptrs_;
    std::vector<cudaEvent_t> events_;
    std::vector<bool>        slot_pending_;
};

// Stream-restore a cached NVMe KV snapshot directly into GPU/host spans via pipelined IOCP + CUDA DMA.
// - Lazily allocates `ring` ONLY on a cache hit (0 B allocated on cache miss / unused).
// - Pipelines `get_streamed()` chunks into `cudaMemcpyAsync(..., st_dma)` across all overlapping spans,
//   recording per-slot `cudaEvent_t` and synchronizing before slot reuse.
// - Returns `DiskKvStatus::kOk` ONLY after full Merkle-root / SHA-256 verification completes!
//   On `kErrCorruptPayload` (or any error), drains pending slot DMA events cleanly so pinned memory
//   stays safe, and returns the error status so caller resets inactive KV state.
inline DiskKvStatus restore_spans_async(
    DiskKvCache& cache,
    DiskKvDmaStagingRing& ring,
    const std::string& expected_model_fingerprint,
    const std::string& prefix_hash_hex,
    const std::string& expected_kv_mode,
    const DiskKvDeviceSpan* spans,
    size_t span_count,
    cudaStream_t st_dma,
    DiskKvEntryMeta* out_meta = nullptr,
    const DiskKvDmaRestoreOptions& dma_opts = {},
    DiskKvDmaStats* out_stats = nullptr
) {
    const auto t0 = std::chrono::steady_clock::now();
    if (out_stats) *out_stats = DiskKvDmaStats{};
    if (out_meta) *out_meta = DiskKvEntryMeta{};

    if (expected_model_fingerprint.empty() || prefix_hash_hex.empty()) {
        return DiskKvStatus::kErrInvalidArg;
    }
    if (span_count > 0 && spans == nullptr) {
        return DiskKvStatus::kErrInvalidArg;
    }

    // Build sorted span index for O(log S + k) chunk overlap lookup
    std::vector<DiskKvDeviceSpan> sorted_spans;
    sorted_spans.reserve(span_count);
    for (size_t i = 0; i < span_count; ++i) {
        if (spans[i].bytes == 0) continue;
        if (spans[i].dst == nullptr) {
            return DiskKvStatus::kErrInvalidArg;
        }
        sorted_spans.push_back(spans[i]);
    }
    std::sort(sorted_spans.begin(), sorted_spans.end(),
              [](const DiskKvDeviceSpan& a, const DiskKvDeviceSpan& b) {
                  if (a.offset != b.offset) return a.offset < b.offset;
                  return a.bytes < b.bytes;
              });
    std::vector<uint64_t> prefix_max_end(sorted_spans.size(), 0ULL);
    uint64_t running_max = 0;
    for (size_t i = 0; i < sorted_spans.size(); ++i) {
        const uint64_t end_i = static_cast<uint64_t>(sorted_spans[i].offset) +
                               static_cast<uint64_t>(sorted_spans[i].bytes);
        if (end_i > running_max) running_max = end_i;
        prefix_max_end[i] = running_max;
    }

    // Preserve 0 B idle pinned allocation on cache miss!
    {
        std::error_code ec;
        const auto p = cache.entry_path(expected_model_fingerprint, prefix_hash_hex);
        if (!std::filesystem::exists(p, ec) || !std::filesystem::is_regular_file(p, ec)) {
            return DiskKvStatus::kNotFound;
        }
    }

    // Ensure no prior un-synced async restore still holds any slot
    if (ring.is_allocated()) {
        if (ring.sync_all_slots() != cudaSuccess) {
            return DiskKvStatus::kErrIo;
        }
    }
    if (ring.ensure_allocated() != cudaSuccess) {
        return DiskKvStatus::kErrIo;
    }

    StreamReadOptions sopt;
    sopt.chunk_bytes           = ring.slot_bytes();
    sopt.queue_depth           = dma_opts.queue_depth;
    sopt.hash_threads          = dma_opts.hash_threads;
    sopt.external_aligned_bufs = ring.slot_ptrs();
    sopt.external_buf_count    = ring.num_slots();
    sopt.force_buffered        = dma_opts.force_buffered;
    sopt.wait_slot_ready       = [&](int buf_idx) -> bool {
        return ring.wait_slot(buf_idx) == cudaSuccess;
    };

    uint64_t bytes_scattered = 0;
    size_t chunks_received = 0;
    size_t dma_copies = 0;
    cudaError_t cuda_err = cudaSuccess;

    auto on_chunk = [&](const uint8_t* buf, size_t len, uint64_t payload_off, int buf_idx) -> bool {
        ++chunks_received;
        if (sorted_spans.empty() || len == 0) {
            return true;
        }

        const uint64_t chunk_start = payload_off;
        const uint64_t chunk_end   = payload_off + static_cast<uint64_t>(len);

        // Upper bound: first span with offset >= chunk_end
        const auto hi_it = std::lower_bound(
            sorted_spans.begin(), sorted_spans.end(), chunk_end,
            [](const DiskKvDeviceSpan& s, uint64_t v) { return static_cast<uint64_t>(s.offset) < v; });
        const size_t hi = static_cast<size_t>(hi_it - sorted_spans.begin());
        if (hi == 0) {
            return true;
        }

        // Lower bound: first span with prefix_max_end > chunk_start
        const auto lo_it = std::upper_bound(
            prefix_max_end.begin(), prefix_max_end.begin() + static_cast<std::ptrdiff_t>(hi), chunk_start);
        const size_t lo = static_cast<size_t>(lo_it - prefix_max_end.begin());

        bool did_dma = false;
        for (size_t i = lo; i < hi; ++i) {
            const DiskKvDeviceSpan& sp = sorted_spans[i];
            const uint64_t sp_start = static_cast<uint64_t>(sp.offset);
            const uint64_t sp_end   = sp_start + static_cast<uint64_t>(sp.bytes);
            if (sp_end <= chunk_start || sp_start >= chunk_end) continue;

            const uint64_t ov_start = (std::max)(chunk_start, sp_start);
            const uint64_t ov_end   = (std::min)(chunk_end, sp_end);
            const size_t   ov_len   = static_cast<size_t>(ov_end - ov_start);

            const uint8_t* src_ptr = buf + static_cast<size_t>(ov_start - chunk_start);
            uint8_t* dst_ptr = static_cast<uint8_t*>(sp.dst) + static_cast<size_t>(ov_start - sp_start);

            if (sp.kind == cudaMemcpyHostToHost) {
                std::memcpy(dst_ptr, src_ptr, ov_len);
            } else {
                const cudaError_t ce = cudaMemcpyAsync(dst_ptr, src_ptr, ov_len, sp.kind, st_dma);
                if (ce != cudaSuccess) {
                    cuda_err = ce;
                    if (did_dma) {
                        (void)ring.record_slot(buf_idx, st_dma);
                    }
                    return false;
                }
                did_dma = true;
                ++dma_copies;
            }
            bytes_scattered += static_cast<uint64_t>(ov_len);
        }

        if (did_dma) {
            const cudaError_t ce = ring.record_slot(buf_idx, st_dma);
            if (ce != cudaSuccess) {
                cuda_err = ce;
                return false;
            }
        }
        return true;
    };

    DiskKvEntryMeta meta;
    const DiskKvStatus st = cache.get_streamed(
        expected_model_fingerprint, prefix_hash_hex, expected_kv_mode, meta, sopt, on_chunk);

    const auto t_tail0 = std::chrono::steady_clock::now();
    // On ANY error (including kErrCorruptPayload or CUDA error) or when sync_stream==true, synchronize
    // all in-flight DMA events AND st_dma before returning so staging buffers are safe to reuse/destroy.
    cudaError_t sync_err = cudaSuccess;
    if (st != DiskKvStatus::kOk || cuda_err != cudaSuccess) {
        sync_err = ring.sync_all_slots();
        if (dma_copies > 0) {
            const cudaError_t se = cudaStreamSynchronize(st_dma);
            if (sync_err == cudaSuccess) sync_err = se;
        }
    } else if (dma_opts.sync_stream) {
        sync_err = ring.sync_all_slots();
        if (sync_err == cudaSuccess && dma_copies > 0) {
            sync_err = cudaStreamSynchronize(st_dma);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

    if (out_meta) *out_meta = meta;
    if (out_stats) {
        out_stats->payload_bytes    = meta.payload_bytes;
        out_stats->bytes_scattered  = bytes_scattered;
        out_stats->chunks_received  = chunks_received;
        out_stats->dma_copies       = dma_copies;
        out_stats->total_ms         = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out_stats->h2d_tail_ms      = std::chrono::duration<double, std::milli>(t1 - t_tail0).count();
        out_stats->used_direct_iocp = meta.used_direct_iocp;
        out_stats->format_version   = meta.format_version;
    }

    if (st != DiskKvStatus::kOk) {
        return st;
    }
    if (cuda_err != cudaSuccess || sync_err != cudaSuccess) {
        return DiskKvStatus::kErrIo;
    }
    return DiskKvStatus::kOk;
}

inline DiskKvStatus restore_spans_async(
    DiskKvCache& cache,
    DiskKvDmaStagingRing& ring,
    const std::string& expected_model_fingerprint,
    const std::string& prefix_hash_hex,
    const std::string& expected_kv_mode,
    const std::vector<DiskKvDeviceSpan>& spans,
    cudaStream_t st_dma,
    DiskKvEntryMeta* out_meta = nullptr,
    const DiskKvDmaRestoreOptions& dma_opts = {},
    DiskKvDmaStats* out_stats = nullptr
) {
    return restore_spans_async(
        cache, ring, expected_model_fingerprint, prefix_hash_hex, expected_kv_mode,
        spans.data(), spans.size(), st_dma, out_meta, dma_opts, out_stats);
}

inline DiskKvStatus DiskKvDmaStagingRing::restore_spans_async(
    DiskKvCache& cache,
    const std::string& expected_model_fingerprint,
    const std::string& prefix_hash_hex,
    const std::string& expected_kv_mode,
    const DiskKvDeviceSpan* spans,
    size_t span_count,
    cudaStream_t st_dma,
    DiskKvEntryMeta* out_meta,
    const DiskKvDmaRestoreOptions& dma_opts,
    DiskKvDmaStats* out_stats
) {
    return optc::restore_spans_async(
        cache, *this, expected_model_fingerprint, prefix_hash_hex, expected_kv_mode,
        spans, span_count, st_dma, out_meta, dma_opts, out_stats);
}

inline DiskKvStatus DiskKvDmaStagingRing::restore_spans_async(
    DiskKvCache& cache,
    const std::string& expected_model_fingerprint,
    const std::string& prefix_hash_hex,
    const std::string& expected_kv_mode,
    const std::vector<DiskKvDeviceSpan>& spans,
    cudaStream_t st_dma,
    DiskKvEntryMeta* out_meta,
    const DiskKvDmaRestoreOptions& dma_opts,
    DiskKvDmaStats* out_stats
) {
    return optc::restore_spans_async(
        cache, *this, expected_model_fingerprint, prefix_hash_hex, expected_kv_mode,
        spans.data(), spans.size(), st_dma, out_meta, dma_opts, out_stats);
}

} // namespace optc
