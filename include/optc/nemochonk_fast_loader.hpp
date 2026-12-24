#pragma once
// Wave N3 Fast Overlapped Boot Loader for NemoChonk `.jane` Containers (`nemochonk_fast_loader.hpp`)
//
// Architecture (v4 — Zero-Memcpy Hybrid Pre-Read + Direct-Pinned Decoupled IOCP):
//   1. Phase 1 (t = 0 ms, BEFORE `cudaGetDeviceProperties()`, `cudaMalloc()`, and `cudaHostAlloc()`!):
//      Opens `.jane` container(s) with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` + Win32 IOCP
//      and immediately streams 32 MiB sector-aligned chunks at full NVMe ceiling into a lazily-
//      committed `VirtualAlloc` pre-read buffer (`<= 1.5 GiB`) while the main thread initializes
//      CUDA, allocates VRAM arenas, and allocates the pinned staging ring (`~200 ms` 100% hidden!).
//   2. Phase 2 (Zero-Memcpy Direct-to-Pinned Streaming):
//      The instant `cudaHostAlloc` finishes (`~200 ms`), the EXACT SAME open IOCP handle transitions
//      seamlessly (zero re-open, zero queue drain!) to reading 128 MiB chunks DIRECTLY into the
//      `cudaHostAlloc` pinned ring (ZERO CPU `memcpy` for the remaining ~96% of the 28 GB model!),
//      while a decoupled H2D consumer thread submits 1:1 contiguous `cudaMemcpyAsync` DMA transfers
//      with immediate WDDM queue pumping (`h2d_tail ~ 3 ms`!).
//   3. Concurrent Pre-Read Drain + Runtime Init Overlap:
//      The ~1.2 GB pre-read prefix is drained concurrently on a second non-blocking copy stream and
//      immediately `VirtualFree`d ~3.8 s before boot completes (zero tail/cleanup penalty!), while
//      the main thread executes `allocate_runtime_arena()` (`cuLibraryLoadData`, `cudaMemsetAsync`),
//      `allocate_mapped_io()`, and `finish_tok_load()` 100% IN PARALLEL!
//   4. Graceful fallback on non-Windows, small files (<4 MiB), checksum verification, or
//      non-contiguous layouts, plus safe opt-in/auto `MMAP_WARM` fast reload when host RAM >= 2x model.

#include "container.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace optc {
namespace fast_boot {

enum class BootIoMode : int {
    AUTO        = 0, // Safe warmth probe (only if RAM >= 2x model) -> MMAP_WARM if hot, else DIRECT_IOCP
    DIRECT_IOCP = 1, // FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED + decoupled IOCP (0 page-cache bloat)
    MMAP_WARM   = 2, // MapViewOfFile + MT memcpy -> pinned ring (opt-in or auto on >=2x RAM warm host)
    LEGACY      = 3, // Fallback to OptcCudaBulkUploader
};

inline const char* boot_io_mode_name(BootIoMode m) noexcept {
    switch (m) {
        case BootIoMode::AUTO:        return "AUTO";
        case BootIoMode::DIRECT_IOCP: return "DIRECT_IOCP";
        case BootIoMode::MMAP_WARM:   return "MMAP_WARM";
        case BootIoMode::LEGACY:      return "LEGACY";
    }
    return "UNKNOWN";
}

inline size_t parse_boot_env_sz(const char* key, size_t def_val, size_t lo, size_t hi) noexcept {
    const char* v = std::getenv(key);
    if (!v || !*v) return def_val;
    long long p = std::strtoll(v, nullptr, 10);
    if (p <= static_cast<long long>(lo)) return lo;
    if (static_cast<unsigned long long>(p) >= static_cast<unsigned long long>(hi)) return hi;
    return static_cast<size_t>(p);
}

inline BootIoMode parse_boot_io_mode() noexcept {
    const char* v = std::getenv("OPTC_NANO_BOOT_IO_MODE");
    if (!v || !*v) return BootIoMode::AUTO;
    if (std::strcmp(v, "direct") == 0 || std::strcmp(v, "DIRECT") == 0 || std::strcmp(v, "iocp") == 0) {
        return BootIoMode::DIRECT_IOCP;
    }
    if (std::strcmp(v, "mmap") == 0 || std::strcmp(v, "MMAP") == 0 || std::strcmp(v, "warm") == 0) {
        return BootIoMode::MMAP_WARM;
    }
    if (std::strcmp(v, "legacy") == 0 || std::strcmp(v, "LEGACY") == 0) {
        return BootIoMode::LEGACY;
    }
    return BootIoMode::AUTO;
}

inline bool boot_profile_enabled() noexcept {
    const char* v = std::getenv("OPTC_NANO_BOOT_PROFILE");
    if (!v || !*v) return false;
    return !(v[0] == '0' && v[1] == '\0');
}

inline bool fast_boot_enabled() noexcept {
    const char* v = std::getenv("OPTC_NANO_FAST_BOOT");
    if (!v || !*v) return true;
    return !(v[0] == '0' && v[1] == '\0');
}

inline bool can_map_contiguous(
    const OptcReader& rd,
    uint64_t& out_file_start,
    uint64_t& out_file_end
) noexcept {
    const auto& hdr = rd.header();
    if (hdr.total_file_bytes <= hdr.data_offset) return false;
    if ((hdr.data_offset % kOptcAlign) != 0) return false;

    uint64_t sum_aligned = 0;
    for (const auto& e : rd.entries()) {
        if (e.nbytes == 0) continue;
        if (e.data_offset < hdr.data_offset) return false;
        if (e.data_offset + e.nbytes > hdr.total_file_bytes) return false;
        if ((e.data_offset % kOptcAlign) != 0) return false;
        sum_aligned += align_up(e.nbytes, kOptcAlign);
    }
    const uint64_t payload = hdr.total_file_bytes - hdr.data_offset;
    if (payload == 0) return false;
    if (payload > sum_aligned + (4ULL << 20)) return false;

    out_file_start = hdr.data_offset;
    out_file_end   = hdr.total_file_bytes;
    return true;
}

struct FastLoadSegment {
    std::string path;
    uint64_t    file_start = 0;
    uint64_t    file_end   = 0;
    uint8_t*    d_dst      = nullptr;
};

struct FastBootStats {
    BootIoMode chosen_mode   = BootIoMode::DIRECT_IOCP;
    bool       stage_va      = false; // false = zero-memcpy direct-pinned hybrid!
    size_t     chunk_bytes   = 0;
    size_t     qd            = 0;
    size_t     n_slots       = 0;
    uint64_t   total_bytes   = 0;
    uint64_t   preread_bytes = 0;
    size_t     dma_copies    = 0;
    double     probe_ms      = 0.0;
    double     pin_alloc_ms  = 0.0;
    double     iocp_ms       = 0.0;
    double     h2d_tail_ms   = 0.0;
    double     cleanup_ms    = 0.0;
    double     stream_ms     = 0.0;
};

#if defined(_WIN32) && defined(__CUDACC__)

inline bool probe_file_warm_in_ram(
    const std::string& path, uint64_t file_start, uint64_t file_end, double& out_probe_ms
) noexcept {
    auto t0 = std::chrono::steady_clock::now();
    out_probe_ms = 0.0;
    if (file_end <= file_start + (64ULL << 20)) return false;

    HANDLE h = CreateFileA(
        path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;

    constexpr int kProbes = 16;
    constexpr DWORD kPage = 4096;
    alignas(4096) uint8_t scratch[kPage];
    const uint64_t span = (file_end - file_start) - kPage;
    bool all_ok = true;
    for (int i = 0; i < kProbes; ++i) {
        const uint64_t off = (file_start + (span * static_cast<uint64_t>(i)) / static_cast<uint64_t>(kProbes - 1)) & ~4095ULL;
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        DWORD got = 0;
        if (!ReadFile(h, scratch, kPage, &got, &ov) || got < kPage) {
            all_ok = false;
            break;
        }
    }
    CloseHandle(h);
    auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    out_probe_ms = us * 1e-3;
    const size_t thresh_us = parse_boot_env_sz("OPTC_NANO_BOOT_WARM_THRESH_US", 250, 20, 5000);
    return all_ok && (us < static_cast<double>(thresh_us));
}

class OverlappedJaneBootLoader {
public:
    OverlappedJaneBootLoader() = default;
    ~OverlappedJaneBootLoader() { abort_and_cleanup(); }

    OverlappedJaneBootLoader(const OverlappedJaneBootLoader&) = delete;
    OverlappedJaneBootLoader& operator=(const OverlappedJaneBootLoader&) = delete;

    // Step 1 (pure CPU, BEFORE cudaGetDeviceProperties / cudaMalloc!):
    void start_preread(std::vector<FastLoadSegment> segments) {
        segments_ = std::move(segments);
        if (segments_.empty()) return;

        uint64_t total_bytes = 0;
        for (const auto& s : segments_) {
            if (s.file_end > s.file_start) total_bytes += (s.file_end - s.file_start);
        }
        stats_.total_bytes = total_bytes;
        if (total_bytes == 0) return;

        uint64_t total_phys = 0;
        uint64_t avail_phys = 0;
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            total_phys = ms.ullTotalPhys;
            avail_phys = ms.ullAvailPhys;
        }

        // Optimal defaults on RTX 5090 + PCIe Gen4/Gen5 NVMe:
        //   128 MiB direct-into-pinned chunks, QD=6, 8 pinned slots (1 GiB, auto-scaled on low-RAM hosts)
        size_t chunk_mb = parse_boot_env_sz("OPTC_NANO_BOOT_CHUNK_MB", 128, 1, 256);
        size_t qd_cfg   = parse_boot_env_sz("OPTC_NANO_BOOT_QD", 6, 2, 32);
        if (total_bytes < (64ULL << 20)) {
            chunk_mb = 1;
            qd_cfg   = 4;
        } else if (total_bytes < (512ULL << 20)) {
            chunk_mb = std::min<size_t>(chunk_mb, 16);
        }
        // Keep pinned pool <= avail_phys / 4 so low-RAM hosts never hit commit limits
        if (avail_phys > 0) {
            while (chunk_mb > 16 && static_cast<uint64_t>(qd_cfg + 2) * (chunk_mb << 20) > avail_phys / 4ULL) {
                chunk_mb >>= 1;
            }
        }
        chunk_bytes_ = chunk_mb << 20;
        qd_          = qd_cfg;
        n_pin_slots_ = parse_boot_env_sz("OPTC_NANO_BOOT_PIN_SLOTS", qd_ + 2, qd_ + 1, 32);

        stats_.stage_va    = false;
        stats_.chunk_bytes = chunk_bytes_;
        stats_.qd          = qd_;
        stats_.n_slots     = n_pin_slots_;

        BootIoMode req_mode = parse_boot_io_mode();
        if (req_mode == BootIoMode::AUTO) {
            const bool ram_can_hold_warm = (total_phys >= total_bytes * 2ULL);
            if (ram_can_hold_warm && total_bytes >= (64ULL << 20) &&
                probe_file_warm_in_ram(segments_[0].path, segments_[0].file_start, segments_[0].file_end, stats_.probe_ms)) {
                mode_ = BootIoMode::MMAP_WARM;
            } else {
                mode_ = BootIoMode::DIRECT_IOCP;
            }
        } else {
            mode_ = req_mode;
        }
        stats_.chosen_mode = mode_;

        if (mode_ != BootIoMode::DIRECT_IOCP || total_bytes < (64ULL << 20)) {
            return;
        }

        // Open ALL segments NOW with FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED and bind to ONE IOCP!
        if (!open_direct_handles_and_iocp()) {
            mode_ = BootIoMode::MMAP_WARM;
            stats_.chosen_mode = mode_;
            return;
        }

        // Phase 1 pre-read into VirtualAlloc (32 MiB chunks -> <5 ms handoff latency to Phase 2!)
        const size_t preread_mb = parse_boot_env_sz("OPTC_NANO_BOOT_PREREAD_MB", 1536, 0, 4096);
        if (preread_mb == 0) return;

        pre_chunk_bytes_ = 32ULL << 20;
        uint64_t pre_cap = static_cast<uint64_t>(preread_mb) << 20;
        if (avail_phys > 0) {
            pre_cap = std::min<uint64_t>(pre_cap, avail_phys / 4ULL);
        }
        const uint64_t s0_a0 = segments_[0].file_start & ~4095ULL;
        const uint64_t s0_a1 = (segments_[0].file_end + 4095ULL) & ~4095ULL;
        const uint64_t s0_aligned = s0_a1 - s0_a0;
        if (pre_cap > s0_aligned) {
            pre_cap = ((s0_aligned + pre_chunk_bytes_ - 1) / pre_chunk_bytes_) * pre_chunk_bytes_;
        }
        pre_cap_chunks_ = static_cast<size_t>(pre_cap / pre_chunk_bytes_);
        if (pre_cap_chunks_ < qd_) {
            pre_cap_chunks_ = 0;
            return;
        }

        pre_buf_ = static_cast<uint8_t*>(
            VirtualAlloc(nullptr, pre_cap_chunks_ * pre_chunk_bytes_, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        if (!pre_buf_) {
            pre_cap_chunks_ = 0;
            return;
        }
        pre_got_.assign(pre_cap_chunks_, 0);
        pre_active_ = true;

        // Immediately start IOCP worker: Phase 1 pre-read -> Phase 2 direct-to-pinned!
        iocp_thread_ = std::thread([this]() { run_hybrid_iocp_producer(); });
    }

    // Step 2a (IMMEDIATELY after weight + drafter VRAM arenas are allocated!):
    void start_streaming_async(const std::vector<uint8_t*>& d_dsts) {
        if (d_dsts.size() != segments_.size()) {
            throw std::invalid_argument("OverlappedJaneBootLoader: d_dsts size mismatch");
        }
        for (size_t i = 0; i < segments_.size(); ++i) {
            segments_[i].d_dst = d_dsts[i];
        }
        if (stats_.total_bytes == 0) return;

        t_stream0_ = std::chrono::steady_clock::now();
        consumer_thread_ = std::thread([this]() {
            try {
                cudaError_t err = cudaSetDevice(0);
                if (err != cudaSuccess) {
                    throw std::runtime_error(std::string("cudaSetDevice(0): ") + cudaGetErrorString(err));
                }
                if (mode_ == BootIoMode::MMAP_WARM) {
                    run_mmap_warm_all();
                } else {
                    run_hybrid_h2d_consumer();
                }
            } catch (...) {
                record_error(std::current_exception());
            }
        });
    }

    // Step 2b (after runtime arena + mapped IO + tokenizer are ready): wait for weight upload!
    // Wave Z6-4 (E3): When `defer_cleanup_async=true`, closes OS file handles & frees VirtualAlloc
    // pre-read immediately (<0.2 ms), deferring the ~44 ms `cudaFreeHost(pinned_pool_)` teardown
    // to `join_async_cleanup()` (invoked off the boot critical path after eager graph capture!).
    FastBootStats wait_streaming(bool defer_cleanup_async = false) {
        if (stats_.total_bytes == 0) return stats_;

        if (consumer_thread_.joinable()) consumer_thread_.join();
        if (pre_drain_thread_.joinable()) pre_drain_thread_.join();
        if (iocp_thread_.joinable()) iocp_thread_.join();

        auto t_cl0 = std::chrono::steady_clock::now();
        if (first_err_) {
            cleanup_all();
            std::rethrow_exception(first_err_);
        }
        const uint64_t got_total = total_copied_bytes_.load(std::memory_order_acquire);
        stats_.dma_copies = dma_copies_atomic_.load(std::memory_order_acquire);
        if (got_total != stats_.total_bytes) {
            cleanup_all();
            throw std::runtime_error(
                "OverlappedJaneBootLoader: byte count mismatch (copied=" +
                std::to_string(got_total) + " expected=" + std::to_string(stats_.total_bytes) + ")");
        }
        if (defer_cleanup_async) {
            close_handles();
            if (pre_buf_) { VirtualFree(pre_buf_, 0, MEM_RELEASE); pre_buf_ = nullptr; }
            pre_active_ = false;
        } else {
            cleanup_all();
        }
        auto t_cl1 = std::chrono::steady_clock::now();
        stats_.cleanup_ms = std::chrono::duration<double, std::milli>(t_cl1 - t_cl0).count();

        auto t_stream1 = std::chrono::steady_clock::now();
        stats_.stream_ms = std::chrono::duration<double, std::milli>(t_stream1 - t_stream0_).count();
        return stats_;
    }

    void join_async_cleanup() noexcept {
        cleanup_all();
    }

private:
    struct IocpReq {
        OVERLAPPED ov{};
        bool       is_preread = false;
        size_t     seg_idx    = 0;
        size_t     slot_id    = 0; // pre_ov_idx (Phase 1) or pinned slot_id (Phase 2)
        size_t     pre_k      = 0; // chunk idx into pre_buf_ (Phase 1)
        uint64_t   chunk_off  = 0;
        DWORD      want       = 0;
    };

    struct ReadyPin {
        size_t   seg_idx   = 0;
        size_t   slot_id   = 0;
        uint64_t chunk_off = 0;
        DWORD    got       = 0;
    };

    void record_error(std::exception_ptr ep) {
        {
            std::lock_guard<std::mutex> lk(err_mu_);
            if (!first_err_) first_err_ = ep;
            failed_.store(true, std::memory_order_release);
        }
        cv_pin_ready_flag_.notify_all();
        cv_pre_done_.notify_all();
        cv_pin_free_.notify_all();
        cv_pin_ready_.notify_all();
    }

    bool open_direct_handles_and_iocp() noexcept {
        if (!handles_.empty() && iocp_ != nullptr) return true;
        handles_.assign(segments_.size(), INVALID_HANDLE_VALUE);
        for (size_t i = 0; i < segments_.size(); ++i) {
            HANDLE h = CreateFileA(
                segments_[i].path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                close_handles();
                return false;
            }
            handles_[i] = h;
        }
        iocp_ = CreateIoCompletionPort(handles_[0], nullptr, 1, 1);
        if (!iocp_) {
            close_handles();
            return false;
        }
        for (size_t i = 1; i < handles_.size(); ++i) {
            if (!CreateIoCompletionPort(handles_[i], iocp_, static_cast<ULONG_PTR>(i + 1), 1)) {
                close_handles();
                return false;
            }
        }
        return true;
    }

    void close_handles() noexcept {
        if (iocp_) { CloseHandle(iocp_); iocp_ = nullptr; }
        for (auto& h : handles_) {
            if (h != INVALID_HANDLE_VALUE) { CloseHandle(h); h = INVALID_HANDLE_VALUE; }
        }
        handles_.clear();
    }

    void cleanup_all() noexcept {
        close_handles();
        if (pre_buf_) { VirtualFree(pre_buf_, 0, MEM_RELEASE); pre_buf_ = nullptr; }
        for (auto ev : pin_events_)   { if (ev) cudaEventDestroy(ev); }
        pin_events_.clear();
        for (auto ev : drain_events_) { if (ev) cudaEventDestroy(ev); }
        drain_events_.clear();
        if (copy_stream_)  { cudaStreamDestroy(copy_stream_);  copy_stream_  = nullptr; }
        if (drain_stream_) { cudaStreamDestroy(drain_stream_); drain_stream_ = nullptr; }
        if (pinned_pool_)  { cudaFreeHost(pinned_pool_);       pinned_pool_  = nullptr; }
        drain_pinned_ = nullptr;
        pre_active_ = false;
    }

    void abort_and_cleanup() noexcept {
        abort_.store(true, std::memory_order_release);
        for (auto h : handles_) {
            if (h != INVALID_HANDLE_VALUE) CancelIoEx(h, nullptr);
        }
        cv_pin_ready_flag_.notify_all();
        cv_pre_done_.notify_all();
        cv_pin_free_.notify_all();
        cv_pin_ready_.notify_all();
        if (consumer_thread_.joinable()) consumer_thread_.join();
        if (pre_drain_thread_.joinable()) pre_drain_thread_.join();
        if (iocp_thread_.joinable()) iocp_thread_.join();
        cleanup_all();
    }

    // Pure Win32 IOCP Producer (ZERO CUDA calls EVER!):
    //   Phase 1: 32 MiB pre-read chunks into VirtualAlloc while CUDA init + cudaMalloc + cudaHostAlloc run
    //   Phase 2: 128 MiB zero-memcpy chunks DIRECTLY into `pinned_pool_` across ALL segments!
    void run_hybrid_iocp_producer() {
        auto t_io0 = std::chrono::steady_clock::now();
        try {
            struct SegCur { uint64_t a0, a1, next; };
            std::vector<SegCur> curs(segments_.size());
            for (size_t i = 0; i < segments_.size(); ++i) {
                curs[i].a0   = segments_[i].file_start & ~4095ULL;
                curs[i].a1   = (segments_[i].file_end + 4095ULL) & ~4095ULL;
                curs[i].next = curs[i].a0;
            }

            std::vector<IocpReq> pre_reqs(qd_);
            size_t pre_in_flight = 0;
            size_t pre_next_k    = 0;
            bool   pre_frozen    = !pre_active_;
            bool   pre_notified  = !pre_active_;

            auto notify_pre_done = [&]() {
                if (!pre_notified) {
                    pre_notified = true;
                    {
                        std::lock_guard<std::mutex> lk(pre_mu_);
                        pre_chunks_submitted_ = pre_next_k;
                        pre_phase_done_.store(true, std::memory_order_release);
                    }
                    cv_pre_done_.notify_all();
                }
            };

            auto submit_pre = [&](size_t ov_idx) -> bool {
                if (pre_frozen || abort_.load(std::memory_order_acquire) || failed_.load(std::memory_order_acquire)) {
                    return false;
                }
                if (pre_next_k >= pre_cap_chunks_ || curs[0].next >= curs[0].a1) return false;

                const uint64_t off = curs[0].next;
                const uint64_t rem = curs[0].a1 - off;
                const DWORD want   = static_cast<DWORD>(std::min<uint64_t>(pre_chunk_bytes_, rem));
                curs[0].next += want;

                IocpReq& rq = pre_reqs[ov_idx];
                std::memset(&rq.ov, 0, sizeof(OVERLAPPED));
                rq.ov.Offset     = static_cast<DWORD>(off & 0xFFFFFFFFULL);
                rq.ov.OffsetHigh = static_cast<DWORD>(off >> 32);
                rq.is_preread = true;
                rq.seg_idx    = 0;
                rq.slot_id    = ov_idx;
                rq.pre_k      = pre_next_k;
                rq.chunk_off  = off;
                rq.want       = want;

                uint8_t* dst = pre_buf_ + pre_next_k * pre_chunk_bytes_;
                ++pre_next_k;
                ++pre_in_flight;

                BOOL ok = ReadFile(handles_[0], dst, want, nullptr, &rq.ov);
                if (!ok) {
                    DWORD e = GetLastError();
                    if (e != ERROR_IO_PENDING) {
                        --pre_in_flight;
                        throw std::runtime_error("IOCP preread ReadFile err=" + std::to_string(e));
                    }
                }
                return true;
            };

            // Kick off Phase 1 immediately (QD=6 x 32 MiB)
            if (!pre_frozen) {
                for (size_t i = 0; i < qd_; ++i) {
                    if (!submit_pre(i)) break;
                }
                if (pre_in_flight == 0) {
                    pre_frozen = true;
                    notify_pre_done();
                }
            }

            // Pump Phase 1 until `pinned_pool_` is allocated & ready!
            while (!pinned_ready_.load(std::memory_order_acquire) &&
                   !abort_.load(std::memory_order_acquire) &&
                   !failed_.load(std::memory_order_acquire)) {
                if (pre_in_flight == 0) {
                    pre_frozen = true;
                    notify_pre_done();
                    std::unique_lock<std::mutex> lk(pre_mu_);
                    cv_pin_ready_flag_.wait(lk, [this]() {
                        return pinned_ready_.load(std::memory_order_acquire) ||
                               abort_.load(std::memory_order_acquire) ||
                               failed_.load(std::memory_order_acquire);
                    });
                    break;
                }
                DWORD got = 0; ULONG_PTR key = 0; LPOVERLAPPED pov = nullptr;
                BOOL ok = GetQueuedCompletionStatus(iocp_, &got, &key, &pov, 5);
                if (!ok) {
                    DWORD e = GetLastError();
                    if (e == WAIT_TIMEOUT) continue;
                    if (abort_.load(std::memory_order_acquire)) return;
                    throw std::runtime_error("IOCP preread GQCS err=" + std::to_string(e));
                }
                IocpReq* rq = reinterpret_cast<IocpReq*>(pov);
                const uint64_t need_end = std::min<uint64_t>(rq->chunk_off + rq->want, segments_[0].file_end);
                if (rq->chunk_off + static_cast<uint64_t>(got) < need_end) {
                    throw std::runtime_error("Short preread at offset " + std::to_string(rq->chunk_off));
                }
                pre_got_[rq->pre_k] = got;
                --pre_in_flight;

                if (!pinned_ready_.load(std::memory_order_acquire)) {
                    submit_pre(rq->slot_id);
                } else {
                    pre_frozen = true;
                    if (pre_in_flight == 0) notify_pre_done();
                    break;
                }
            }

            if (abort_.load(std::memory_order_acquire) || failed_.load(std::memory_order_acquire)) {
                notify_pre_done();
                return;
            }
            pre_frozen = true;
            if (pre_in_flight == 0) notify_pre_done();

            // Phase 2: Seamless zero-memcpy 128 MiB streaming DIRECTLY into `pinned_pool_`!
            std::vector<IocpReq> pin_reqs(n_pin_slots_);
            size_t cur_seg = 0;
            size_t pin_in_flight = 0;

            auto submit_pin = [&]() -> bool {
                while (cur_seg < segments_.size() && curs[cur_seg].next >= curs[cur_seg].a1) {
                    ++cur_seg;
                }
                if (cur_seg >= segments_.size()) return false;

                size_t sid = 0;
                {
                    std::unique_lock<std::mutex> lk(pin_mu_);
                    cv_pin_free_.wait(lk, [this]() {
                        return !pin_free_q_.empty() ||
                               failed_.load(std::memory_order_acquire) ||
                               abort_.load(std::memory_order_acquire);
                    });
                    if (failed_.load(std::memory_order_acquire) || abort_.load(std::memory_order_acquire)) {
                        return false;
                    }
                    sid = pin_free_q_.front();
                    pin_free_q_.pop_front();
                }

                const uint64_t off = curs[cur_seg].next;
                const uint64_t rem = curs[cur_seg].a1 - off;
                const DWORD want   = static_cast<DWORD>(std::min<uint64_t>(chunk_bytes_, rem));
                curs[cur_seg].next += want;

                IocpReq& rq = pin_reqs[sid];
                std::memset(&rq.ov, 0, sizeof(OVERLAPPED));
                rq.ov.Offset     = static_cast<DWORD>(off & 0xFFFFFFFFULL);
                rq.ov.OffsetHigh = static_cast<DWORD>(off >> 32);
                rq.is_preread = false;
                rq.seg_idx    = cur_seg;
                rq.slot_id    = sid;
                rq.pre_k      = 0;
                rq.chunk_off  = off;
                rq.want       = want;

                ++pin_in_flight;
                BOOL ok = ReadFile(handles_[cur_seg], pinned_pool_ + sid * chunk_bytes_, want, nullptr, &rq.ov);
                if (!ok) {
                    DWORD e = GetLastError();
                    if (e != ERROR_IO_PENDING) {
                        --pin_in_flight;
                        throw std::runtime_error("IOCP pin ReadFile err=" + std::to_string(e));
                    }
                }
                return true;
            };

            while ((pin_in_flight + pre_in_flight) < qd_) {
                if (!submit_pin()) break;
            }

            while ((pin_in_flight + pre_in_flight) > 0) {
                if (abort_.load(std::memory_order_acquire) || failed_.load(std::memory_order_acquire)) break;

                DWORD got = 0; ULONG_PTR key = 0; LPOVERLAPPED pov = nullptr;
                BOOL ok = GetQueuedCompletionStatus(iocp_, &got, &key, &pov, INFINITE);
                if (!ok) {
                    DWORD e = GetLastError();
                    if (abort_.load(std::memory_order_acquire)) break;
                    throw std::runtime_error("IOCP pin GQCS err=" + std::to_string(e));
                }

                IocpReq* rq = reinterpret_cast<IocpReq*>(pov);
                const auto& seg = segments_[rq->seg_idx];
                const uint64_t need_end = std::min<uint64_t>(rq->chunk_off + rq->want, seg.file_end);
                if (rq->chunk_off + static_cast<uint64_t>(got) < need_end) {
                    throw std::runtime_error("Short direct read in " + seg.path + " at " + std::to_string(rq->chunk_off));
                }

                if (rq->is_preread) {
                    pre_got_[rq->pre_k] = got;
                    --pre_in_flight;
                    if (pre_in_flight == 0) notify_pre_done();
                } else {
                    --pin_in_flight;
                    {
                        std::lock_guard<std::mutex> lk(pin_mu_);
                        pin_ready_q_.push_back(ReadyPin{rq->seg_idx, rq->slot_id, rq->chunk_off, got});
                    }
                    cv_pin_ready_.notify_one();
                }

                while ((pin_in_flight + pre_in_flight) < qd_) {
                    if (!submit_pin()) break;
                }
            }

            notify_pre_done();
            auto t_io1 = std::chrono::steady_clock::now();
            t_iocp_end_ = t_io1;
            stats_.iocp_ms = std::chrono::duration<double, std::milli>(t_io1 - t_io0).count();
            {
                std::lock_guard<std::mutex> lk(pin_mu_);
                iocp_done_.store(true, std::memory_order_release);
            }
            cv_pin_ready_.notify_all();
        } catch (...) {
            record_error(std::current_exception());
        }
    }

    // Drain Phase-1 `pre_buf_` concurrently on `drain_stream_` and VirtualFree immediately!
    void run_preread_drain_worker(size_t drain_chunk_bytes, size_t drain_slots) {
        try {
            cudaError_t err = cudaSetDevice(0);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("drain cudaSetDevice(0): ") + cudaGetErrorString(err));
            }
            {
                std::unique_lock<std::mutex> lk(pre_mu_);
                cv_pre_done_.wait(lk, [this]() {
                    return pre_phase_done_.load(std::memory_order_acquire) ||
                           failed_.load(std::memory_order_acquire) ||
                           abort_.load(std::memory_order_acquire);
                });
            }
            if (failed_.load(std::memory_order_acquire) || abort_.load(std::memory_order_acquire)) return;

            if (pre_chunks_submitted_ > 0 && pre_buf_ != nullptr) {
                const auto& s0 = segments_[0];
                const uint64_t a_start = s0.file_start & ~4095ULL;
                const uint64_t lead0   = s0.file_start - a_start;

                uint64_t valid_end_file = a_start;
                for (size_t k = 0; k < pre_chunks_submitted_; ++k) {
                    const uint64_t c_off = a_start + static_cast<uint64_t>(k) * pre_chunk_bytes_;
                    const uint64_t c_end = c_off + static_cast<uint64_t>(pre_got_[k]);
                    if (c_end > valid_end_file) valid_end_file = c_end;
                }
                const uint64_t clamped_end = std::min(valid_end_file, s0.file_end);
                if (clamped_end > s0.file_start) {
                    const uint64_t total_valid = clamped_end - s0.file_start;
                    stats_.preread_bytes = total_valid;
                    const uint8_t* src_base = pre_buf_ + lead0;
                    uint8_t*       dst_base = s0.d_dst;

                    size_t slot_cur = 0;
                    std::vector<bool> busy(drain_slots, false);
                    uint64_t off = 0;
                    while (off < total_valid) {
                        if (failed_.load(std::memory_order_acquire)) return;
                        if (busy[slot_cur]) {
                            err = cudaEventSynchronize(drain_events_[slot_cur]);
                            if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
                            busy[slot_cur] = false;
                        }
                        const size_t take = static_cast<size_t>(std::min<uint64_t>(drain_chunk_bytes, total_valid - off));
                        uint8_t* pbuf = drain_pinned_ + slot_cur * drain_chunk_bytes;
                        std::memcpy(pbuf, src_base + off, take);
                        err = cudaMemcpyAsync(dst_base + off, pbuf, take, cudaMemcpyHostToDevice, drain_stream_);
                        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
                        err = cudaEventRecord(drain_events_[slot_cur], drain_stream_);
                        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
                        cudaEventQuery(drain_events_[slot_cur]); // WDDM kick
                        busy[slot_cur] = true;
                        slot_cur = (slot_cur + 1) % drain_slots;
                        off += take;
                        total_copied_bytes_.fetch_add(take, std::memory_order_relaxed);
                        dma_copies_atomic_.fetch_add(1, std::memory_order_relaxed);
                    }
                    err = cudaStreamSynchronize(drain_stream_);
                    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
                }
            }
            // Free pre_buf_ ~3.8s BEFORE boot ends (zero tail/cleanup penalty!)
            if (pre_buf_) {
                VirtualFree(pre_buf_, 0, MEM_RELEASE);
                pre_buf_ = nullptr;
            }
        } catch (...) {
            record_error(std::current_exception());
        }
    }

    // Decoupled H2D Consumer: allocates pinned pool (overlapped with Phase 1 pre-read!),
    // signals IOCP producer to transition to direct-pinned, and pumps async H2D DMA!
    void run_hybrid_h2d_consumer() {
        auto ck = [](cudaError_t err, const char* what) {
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("OverlappedJaneBootLoader: ") + what + ": " + cudaGetErrorString(err));
            }
        };

        if (!pre_active_) {
            if (!open_direct_handles_and_iocp()) {
                run_mmap_warm_all();
                return;
            }
        }

        const size_t drain_chunk_bytes = 32ULL << 20;
        const size_t drain_slots       = pre_active_ ? 2ULL : 0ULL;
        const size_t total_pinned      = n_pin_slots_ * chunk_bytes_ + drain_slots * drain_chunk_bytes;

        auto t_pa0 = std::chrono::steady_clock::now();
        ck(cudaHostAlloc(&pinned_pool_, total_pinned, cudaHostAllocDefault), "cudaHostAlloc");
        ck(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags(main)");
        pin_events_.assign(n_pin_slots_, nullptr);
        for (size_t s = 0; s < n_pin_slots_; ++s) {
            ck(cudaEventCreateWithFlags(&pin_events_[s], cudaEventDisableTiming), "cudaEventCreateWithFlags");
        }
        if (drain_slots > 0) {
            drain_pinned_ = pinned_pool_ + n_pin_slots_ * chunk_bytes_;
            ck(cudaStreamCreateWithFlags(&drain_stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags(drain)");
            drain_events_.assign(drain_slots, nullptr);
            for (size_t s = 0; s < drain_slots; ++s) {
                ck(cudaEventCreateWithFlags(&drain_events_[s], cudaEventDisableTiming), "cudaEventCreateWithFlags(drain)");
            }
        }
        auto t_pa1 = std::chrono::steady_clock::now();
        stats_.pin_alloc_ms = std::chrono::duration<double, std::milli>(t_pa1 - t_pa0).count();

        {
            std::lock_guard<std::mutex> lk(pin_mu_);
            pin_free_q_.clear();
            for (size_t s = 0; s < n_pin_slots_; ++s) pin_free_q_.push_back(s);
        }

        // Flip `pinned_ready_` so IOCP immediately switches to zero-memcpy direct-pinned!
        {
            std::lock_guard<std::mutex> lk(pre_mu_);
            pinned_ready_.store(true, std::memory_order_release);
        }
        cv_pin_ready_flag_.notify_all();

        if (!pre_active_) {
            iocp_thread_ = std::thread([this]() { run_hybrid_iocp_producer(); });
        } else {
            pre_drain_thread_ = std::thread([this, drain_chunk_bytes, drain_slots]() {
                run_preread_drain_worker(drain_chunk_bytes, drain_slots);
            });
        }

        std::deque<size_t> h2d_in_flight;
        auto reclaim = [&]() {
            while (!h2d_in_flight.empty()) {
                const size_t sid = h2d_in_flight.front();
                cudaError_t q = cudaEventQuery(pin_events_[sid]);
                if (q == cudaSuccess) {
                    h2d_in_flight.pop_front();
                    {
                        std::lock_guard<std::mutex> lk(pin_mu_);
                        pin_free_q_.push_back(sid);
                    }
                    cv_pin_free_.notify_one();
                } else if (q == cudaErrorNotReady) {
                    break;
                } else {
                    ck(q, "cudaEventQuery");
                }
            }
        };

        try {
            for (;;) {
                reclaim();
                ReadyPin rc{};
                bool have = false, need_sync = false;
                {
                    std::unique_lock<std::mutex> lk(pin_mu_);
                    if (failed_.load(std::memory_order_acquire)) break;
                    if (!pin_ready_q_.empty()) {
                        rc = pin_ready_q_.front();
                        pin_ready_q_.pop_front();
                        have = true;
                    } else if (iocp_done_.load(std::memory_order_acquire)) {
                        break;
                    } else if (pin_free_q_.empty() && !h2d_in_flight.empty()) {
                        need_sync = true;
                    } else if (!h2d_in_flight.empty()) {
                        cv_pin_ready_.wait_for(lk, std::chrono::microseconds(100), [this]() {
                            return !pin_ready_q_.empty() ||
                                   iocp_done_.load(std::memory_order_acquire) ||
                                   failed_.load(std::memory_order_acquire);
                        });
                        if (failed_.load(std::memory_order_acquire)) break;
                        if (!pin_ready_q_.empty()) {
                            rc = pin_ready_q_.front();
                            pin_ready_q_.pop_front();
                            have = true;
                        }
                    } else {
                        cv_pin_ready_.wait(lk, [this]() {
                            return !pin_ready_q_.empty() ||
                                   iocp_done_.load(std::memory_order_acquire) ||
                                   failed_.load(std::memory_order_acquire);
                        });
                        if (failed_.load(std::memory_order_acquire)) break;
                        if (!pin_ready_q_.empty()) {
                            rc = pin_ready_q_.front();
                            pin_ready_q_.pop_front();
                            have = true;
                        }
                    }
                }
                if (need_sync) {
                    const size_t sid = h2d_in_flight.front();
                    ck(cudaEventSynchronize(pin_events_[sid]), "cudaEventSynchronize");
                    h2d_in_flight.pop_front();
                    {
                        std::lock_guard<std::mutex> lk(pin_mu_);
                        pin_free_q_.push_back(sid);
                    }
                    cv_pin_free_.notify_one();
                    continue;
                }
                if (!have) continue;

                const auto& seg = segments_[rc.seg_idx];
                const uint64_t valid_lo = std::max(rc.chunk_off, seg.file_start);
                const uint64_t valid_hi = std::min(rc.chunk_off + static_cast<uint64_t>(rc.got), seg.file_end);
                if (valid_hi > valid_lo) {
                    const size_t src_off = static_cast<size_t>(valid_lo - rc.chunk_off);
                    const size_t dst_off = static_cast<size_t>(valid_lo - seg.file_start);
                    const size_t nbytes  = static_cast<size_t>(valid_hi - valid_lo);
                    ck(cudaMemcpyAsync(
                        seg.d_dst + dst_off, pinned_pool_ + rc.slot_id * chunk_bytes_ + src_off,
                        nbytes, cudaMemcpyHostToDevice, copy_stream_), "cudaMemcpyAsync");
                    ck(cudaEventRecord(pin_events_[rc.slot_id], copy_stream_), "cudaEventRecord");
                    h2d_in_flight.push_back(rc.slot_id);
                    total_copied_bytes_.fetch_add(nbytes, std::memory_order_relaxed);
                    dma_copies_atomic_.fetch_add(1, std::memory_order_relaxed);
                    reclaim(); // immediate WDDM queue kick!
                } else {
                    {
                        std::lock_guard<std::mutex> lk(pin_mu_);
                        pin_free_q_.push_back(rc.slot_id);
                    }
                    cv_pin_free_.notify_one();
                }
            }
        } catch (...) {
            record_error(std::current_exception());
        }

        if (pre_drain_thread_.joinable()) pre_drain_thread_.join();
        if (iocp_thread_.joinable()) iocp_thread_.join();
        if (!first_err_) {
            ck(cudaStreamSynchronize(copy_stream_), "cudaStreamSynchronize(main)");
        } else {
            cudaStreamSynchronize(copy_stream_);
        }
        auto t_h2d_end = std::chrono::steady_clock::now();
        if (iocp_done_.load(std::memory_order_acquire)) {
            stats_.h2d_tail_ms = std::chrono::duration<double, std::milli>(t_h2d_end - t_iocp_end_).count();
        }
    }

    // Warm-cache fast path: MapViewOfFile + MT memcpy into pinned ring + async H2D
    void run_mmap_warm_all() {
        auto ck = [](cudaError_t err, const char* what) {
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("OverlappedJaneBootLoader(mmap): ") + what + ": " + cudaGetErrorString(err));
            }
        };

        const size_t m_chunk = std::min<size_t>(chunk_bytes_, 16ULL << 20);
        const size_t n_threads = std::min<size_t>(
            parse_boot_env_sz("OPTC_NANO_BOOT_MMAP_THREADS", 16, 1, 32),
            std::max<size_t>(1, std::thread::hardware_concurrency()));
        const size_t m_slots = std::max<size_t>(12, n_threads + 4);
        stats_.n_slots = m_slots;

        auto t_pa0 = std::chrono::steady_clock::now();
        ck(cudaHostAlloc(&pinned_pool_, m_slots * m_chunk, cudaHostAllocDefault), "cudaHostAlloc");
        ck(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        pin_events_.assign(m_slots, nullptr);
        for (size_t s = 0; s < m_slots; ++s) {
            ck(cudaEventCreateWithFlags(&pin_events_[s], cudaEventDisableTiming), "cudaEventCreateWithFlags");
        }
        auto t_pa1 = std::chrono::steady_clock::now();
        stats_.pin_alloc_ms = std::chrono::duration<double, std::milli>(t_pa1 - t_pa0).count();

        struct MappedFile {
            HANDLE h_file = INVALID_HANDLE_VALUE;
            HANDLE h_map  = nullptr;
            const uint8_t* base = nullptr;
            ~MappedFile() {
                if (base) UnmapViewOfFile(base);
                if (h_map) CloseHandle(h_map);
                if (h_file != INVALID_HANDLE_VALUE) CloseHandle(h_file);
            }
        };
        std::vector<MappedFile> maps(segments_.size());
        struct ChunkTask { size_t seg_idx; uint64_t src_off; uint64_t dst_off; size_t nbytes; };
        std::vector<ChunkTask> tasks;

        for (size_t i = 0; i < segments_.size(); ++i) {
            const auto& seg = segments_[i];
            maps[i].h_file = CreateFileA(
                seg.path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL, nullptr);
            if (maps[i].h_file == INVALID_HANDLE_VALUE) throw std::runtime_error("mmap open failed: " + seg.path);
            maps[i].h_map = CreateFileMappingA(maps[i].h_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (!maps[i].h_map) throw std::runtime_error("CreateFileMappingA failed: " + seg.path);
            maps[i].base = static_cast<const uint8_t*>(MapViewOfFile(maps[i].h_map, FILE_MAP_READ, 0, 0, 0));
            if (!maps[i].base) throw std::runtime_error("MapViewOfFile failed: " + seg.path);
            const uint64_t len = seg.file_end - seg.file_start;
            for (uint64_t off = 0; off < len; off += m_chunk) {
                const size_t take = static_cast<size_t>(std::min<uint64_t>(m_chunk, len - off));
                tasks.push_back(ChunkTask{i, seg.file_start + off, off, take});
            }
        }

        struct ReadyMmap { size_t sid; size_t task_idx; };
        std::mutex qmu;
        std::condition_variable cv_free, cv_ready;
        std::deque<size_t> free_q;
        std::deque<ReadyMmap> ready_q;
        for (size_t s = 0; s < m_slots; ++s) free_q.push_back(s);

        std::atomic<size_t> next_ti{0};
        std::atomic<bool>   mfail{false};
        std::exception_ptr  merr = nullptr;

        const size_t active_threads = std::min(n_threads, tasks.size());
        std::vector<std::thread> workers;
        workers.reserve(active_threads);
        for (size_t w = 0; w < active_threads; ++w) {
            workers.emplace_back([&]() {
                try {
                    for (;;) {
                        if (mfail.load(std::memory_order_acquire)) break;
                        const size_t ti = next_ti.fetch_add(1, std::memory_order_relaxed);
                        if (ti >= tasks.size()) break;
                        size_t sid = 0;
                        {
                            std::unique_lock<std::mutex> lk(qmu);
                            cv_free.wait(lk, [&]() { return !free_q.empty() || mfail.load(std::memory_order_acquire); });
                            if (mfail.load(std::memory_order_acquire)) break;
                            sid = free_q.front();
                            free_q.pop_front();
                        }
                        const auto& tk = tasks[ti];
                        std::memcpy(pinned_pool_ + sid * m_chunk, maps[tk.seg_idx].base + tk.src_off, tk.nbytes);
                        {
                            std::lock_guard<std::mutex> lk(qmu);
                            ready_q.push_back(ReadyMmap{sid, ti});
                        }
                        cv_ready.notify_one();
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(qmu);
                    if (!merr) merr = std::current_exception();
                    mfail.store(true, std::memory_order_release);
                    cv_free.notify_all();
                    cv_ready.notify_all();
                }
            });
        }

        std::deque<size_t> in_flight;
        size_t dispatched = 0;
        auto reclaim = [&]() {
            while (!in_flight.empty()) {
                const size_t sid = in_flight.front();
                cudaError_t q = cudaEventQuery(pin_events_[sid]);
                if (q == cudaSuccess) {
                    in_flight.pop_front();
                    { std::lock_guard<std::mutex> lk(qmu); free_q.push_back(sid); }
                    cv_free.notify_one();
                } else if (q == cudaErrorNotReady) {
                    break;
                } else {
                    ck(q, "cudaEventQuery");
                }
            }
        };

        try {
            while (dispatched < tasks.size()) {
                reclaim();
                ReadyMmap item{};
                bool got = false, need_sync = false;
                {
                    std::unique_lock<std::mutex> lk(qmu);
                    if (mfail.load(std::memory_order_acquire)) break;
                    if (!ready_q.empty()) {
                        item = ready_q.front(); ready_q.pop_front(); got = true;
                    } else if (free_q.empty() && !in_flight.empty()) {
                        need_sync = true;
                    } else if (!in_flight.empty()) {
                        cv_ready.wait_for(lk, std::chrono::microseconds(100), [&]() {
                            return !ready_q.empty() || mfail.load(std::memory_order_acquire);
                        });
                        if (mfail.load(std::memory_order_acquire)) break;
                        if (!ready_q.empty()) { item = ready_q.front(); ready_q.pop_front(); got = true; }
                    } else {
                        cv_ready.wait(lk, [&]() { return !ready_q.empty() || mfail.load(std::memory_order_acquire); });
                        if (mfail.load(std::memory_order_acquire)) break;
                        item = ready_q.front(); ready_q.pop_front(); got = true;
                    }
                }
                if (need_sync) {
                    const size_t sid = in_flight.front();
                    ck(cudaEventSynchronize(pin_events_[sid]), "cudaEventSynchronize");
                    in_flight.pop_front();
                    { std::lock_guard<std::mutex> lk(qmu); free_q.push_back(sid); }
                    cv_free.notify_one();
                    continue;
                }
                if (!got) continue;
                const auto& tk = tasks[item.task_idx];
                ck(cudaMemcpyAsync(
                    segments_[tk.seg_idx].d_dst + tk.dst_off,
                    pinned_pool_ + item.sid * m_chunk,
                    tk.nbytes, cudaMemcpyHostToDevice, copy_stream_), "cudaMemcpyAsync");
                ck(cudaEventRecord(pin_events_[item.sid], copy_stream_), "cudaEventRecord");
                in_flight.push_back(item.sid);
                total_copied_bytes_.fetch_add(tk.nbytes, std::memory_order_relaxed);
                dma_copies_atomic_.fetch_add(1, std::memory_order_relaxed);
                reclaim();
                ++dispatched;
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(qmu);
            if (!merr) merr = std::current_exception();
            mfail.store(true, std::memory_order_release);
            cv_free.notify_all();
        }

        for (auto& w : workers) { if (w.joinable()) w.join(); }
        if (merr) {
            cudaStreamSynchronize(copy_stream_);
            std::rethrow_exception(merr);
        }
        ck(cudaStreamSynchronize(copy_stream_), "cudaStreamSynchronize");
    }

    std::vector<FastLoadSegment> segments_;
    BootIoMode  mode_            = BootIoMode::DIRECT_IOCP;
    size_t      chunk_bytes_     = 128ULL << 20;
    size_t      qd_              = 6;
    size_t      n_pin_slots_     = 8;
    size_t      pre_chunk_bytes_ = 32ULL << 20;
    size_t      pre_cap_chunks_  = 0;
    bool        pre_active_      = false;
    FastBootStats stats_{};
    std::chrono::steady_clock::time_point t_stream0_{};
    std::chrono::steady_clock::time_point t_iocp_end_{};

    // Win32 handles & Phase 1 pre-read VirtualAlloc buffer
    std::vector<HANDLE> handles_;
    HANDLE              iocp_    = nullptr;
    uint8_t*            pre_buf_ = nullptr;
    std::vector<DWORD>  pre_got_;
    size_t              pre_chunks_submitted_ = 0;

    // Phase 2 pinned staging ring + 2nd drain copy stream
    uint8_t*                 pinned_pool_  = nullptr;
    uint8_t*                 drain_pinned_ = nullptr;
    cudaStream_t             copy_stream_  = nullptr;
    cudaStream_t             drain_stream_ = nullptr;
    std::vector<cudaEvent_t> pin_events_;
    std::vector<cudaEvent_t> drain_events_;

    // Split mutexes & threads
    std::thread             iocp_thread_;
    std::thread             consumer_thread_;
    std::thread             pre_drain_thread_;
    std::mutex              pre_mu_;
    std::mutex              pin_mu_;
    std::mutex              err_mu_;
    std::condition_variable cv_pin_ready_flag_;
    std::condition_variable cv_pre_done_;
    std::condition_variable cv_pin_free_;
    std::condition_variable cv_pin_ready_;
    std::deque<size_t>      pin_free_q_;
    std::deque<ReadyPin>    pin_ready_q_;
    std::atomic<bool>       pinned_ready_{false};
    std::atomic<bool>       pre_phase_done_{false};
    std::atomic<bool>       iocp_done_{false};
    std::atomic<bool>       abort_{false};
    std::atomic<bool>       failed_{false};
    std::atomic<uint64_t>   total_copied_bytes_{0};
    std::atomic<size_t>     dma_copies_atomic_{0};
    std::exception_ptr      first_err_ = nullptr;
};

#endif // _WIN32 && __CUDACC__

} // namespace fast_boot
} // namespace optc
