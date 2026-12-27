#pragma once
// Option C `.optc` Zero-Repack Binary Weight Container (Single-Mmap, 256-Byte Aligned)
// Eliminates load-time repacking & fragmentation: tensors are stored in exact sm_120a kernel layouts.

#include "model_shape.hpp"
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
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace optc {

static constexpr char kOptcMagic[8] = {'O', 'P', 'T', 'C', 'v', '0', '0', '1'};
static constexpr char kJaneMagic[8] = {'J', 'A', 'N', 'E', 'v', '0', '0', '1'};
static constexpr uint64_t kOptcAlign = 256;

#pragma pack(push, 1)
struct OptcFileHeader {
    char magic[8];
    uint32_t version;
    uint32_t tensor_count;
    uint64_t directory_offset;
    uint64_t data_offset;
    uint64_t metadata_json_offset;
    uint64_t metadata_json_bytes;
    uint64_t total_file_bytes;
};

struct OptcTensorEntry {
    char name[128];
    uint8_t format;      // QuantFormat
    uint8_t ndim;        // 1..4
    uint16_t reserved;
    uint32_t shape[4];
    uint64_t data_offset; // Absolute byte offset in file (256-byte aligned)
    uint64_t nbytes;
    uint64_t fnv1a_64;    // Fast load-time integrity check
};
#pragma pack(pop)

inline uint64_t fnv1a_64_update(uint64_t h, const void* data, size_t nbytes) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t fnv1a_64(const void* data, size_t nbytes) noexcept {
    return fnv1a_64_update(14695981039346656037ULL, data, nbytes);
}

inline uint64_t align_up(uint64_t v, uint64_t align = kOptcAlign) {
    return (v + align - 1) & ~(align - 1);
}

namespace detail {

#ifdef _WIN32
inline HANDLE optc_open_read_handle(const std::string& path, bool direct_io = false) {
    const DWORD flags = direct_io
        ? (FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING)
        : FILE_ATTRIBUTE_NORMAL;
    HANDLE h = CreateFileA(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        flags,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("failed to open: " + path);
    }
    return h;
}

inline void optc_read_exact_handle_direct(
    HANDLE h, uint64_t offset, void* aligned_dst, size_t dst_cap, size_t nbytes,
    size_t& out_lead, const std::string& ctx
) {
    constexpr uint64_t kSec = 4096ULL;
    const uint64_t aligned_off = offset & ~(kSec - 1ULL);
    const size_t lead = static_cast<size_t>(offset - aligned_off);
    out_lead = lead;
    const size_t total_need = lead + nbytes;
    const size_t aligned_len = static_cast<size_t>(align_up(total_need, kSec));
    if (aligned_len > dst_cap) {
        throw std::runtime_error("direct read buffer overflow for " + ctx);
    }
    auto* out = static_cast<uint8_t*>(aligned_dst);
    size_t done = 0;
    constexpr size_t kMaxChunk = 64ULL << 20; // multiple of 4096
    while (done < total_need) {
        const uint64_t cur_off = aligned_off + done;
        const DWORD want = static_cast<DWORD>(std::min(kMaxChunk, aligned_len - done));
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(cur_off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
        DWORD got = 0;
        if (!ReadFile(h, out + done, want, &got, &ov) || got == 0) {
            throw std::runtime_error("short direct read for " + ctx);
        }
        done += static_cast<size_t>(got);
    }
}

inline uint64_t optc_file_size_handle(HANDLE h, const std::string& path) {
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart < 0) {
        throw std::runtime_error("failed to query file size: " + path);
    }
    return static_cast<uint64_t>(fsz.QuadPart);
}

inline void optc_read_exact_handle(HANDLE h, uint64_t offset, void* dst, size_t nbytes, const std::string& ctx) {
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    constexpr size_t kMaxChunk = 64ULL << 20; // 64 MiB per ReadFile call
    while (done < nbytes) {
        const uint64_t cur_off = offset + done;
        const DWORD want = static_cast<DWORD>(std::min(kMaxChunk, nbytes - done));
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(cur_off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
        DWORD got = 0;
        if (!ReadFile(h, out + done, want, &got, &ov) || got == 0) {
            throw std::runtime_error("short read for " + ctx);
        }
        done += static_cast<size_t>(got);
    }
}
#else
inline int optc_open_read_fd(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("failed to open: " + path);
    }
    return fd;
}

inline uint64_t optc_file_size_fd(int fd, const std::string& path) {
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        throw std::runtime_error("failed to query file size: " + path);
    }
    return static_cast<uint64_t>(st.st_size);
}

inline void optc_read_exact_fd(int fd, uint64_t offset, void* dst, size_t nbytes, const std::string& ctx) {
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t got = ::pread(fd, out + done, nbytes - done, static_cast<off_t>(offset + done));
        if (got <= 0) {
            throw std::runtime_error("short read for " + ctx);
        }
        done += static_cast<size_t>(got);
    }
}
#endif

} // namespace detail

class OptcWriter {
public:
    struct Pending {
        OptcTensorEntry entry{};
        const void* ptr = nullptr;
    };

    void add_tensor(const std::string& name, QuantFormat fmt, const std::vector<uint32_t>& shape,
                    const void* data, uint64_t nbytes) {
        if (name.size() >= sizeof(OptcTensorEntry::name))
            throw std::invalid_argument("tensor name too long: " + name);
        if (shape.empty() || shape.size() > 4)
            throw std::invalid_argument("invalid tensor ndim");
        Pending p;
        std::memset(&p.entry, 0, sizeof(p.entry));
        std::memcpy(p.entry.name, name.data(), name.size());
        p.entry.format = static_cast<uint8_t>(fmt);
        p.entry.ndim = static_cast<uint8_t>(shape.size());
        for (size_t i = 0; i < shape.size(); ++i) p.entry.shape[i] = shape[i];
        p.entry.nbytes = nbytes;
        p.entry.fnv1a_64 = fnv1a_64(data, static_cast<size_t>(nbytes));
        p.ptr = data;
        items_.push_back(p);
    }

    void write(const std::string& path, const std::string& metadata_json) {
        OptcFileHeader hdr{};
        std::memcpy(hdr.magic, kOptcMagic, 8);
        hdr.version = 1;
        hdr.tensor_count = static_cast<uint32_t>(items_.size());
        hdr.metadata_json_offset = align_up(sizeof(OptcFileHeader));
        hdr.metadata_json_bytes = metadata_json.size();
        hdr.directory_offset = align_up(hdr.metadata_json_offset + hdr.metadata_json_bytes);
        hdr.data_offset = align_up(hdr.directory_offset + sizeof(OptcTensorEntry) * items_.size());

        uint64_t cursor = hdr.data_offset;
        for (auto& it : items_) {
            it.entry.data_offset = cursor;
            cursor = align_up(cursor + it.entry.nbytes);
        }
        hdr.total_file_bytes = cursor;

        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("failed to open for write: " + path);

        auto pad_to = [&](uint64_t target) {
            uint64_t pos = static_cast<uint64_t>(out.tellp());
            if (target > pos) {
                std::vector<char> zeros(static_cast<size_t>(target - pos), 0);
                out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
            }
        };

        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        pad_to(hdr.metadata_json_offset);
        out.write(metadata_json.data(), static_cast<std::streamsize>(metadata_json.size()));
        pad_to(hdr.directory_offset);
        for (const auto& it : items_) {
            out.write(reinterpret_cast<const char*>(&it.entry), sizeof(OptcTensorEntry));
        }
        for (const auto& it : items_) {
            pad_to(it.entry.data_offset);
            out.write(reinterpret_cast<const char*>(it.ptr), static_cast<std::streamsize>(it.entry.nbytes));
        }
        pad_to(hdr.total_file_bytes);
        out.flush();
    }

private:
    std::vector<Pending> items_;
};

class OptcReader {
public:
    explicit OptcReader(const std::string& path) : path_(path) {
#ifdef _WIN32
        h_file_ = detail::optc_open_read_handle(path_);
#else
        fd_ = detail::optc_open_read_fd(path_);
#endif
        try {
#ifdef _WIN32
            const uint64_t file_size = detail::optc_file_size_handle(h_file_, path_);
#else
            const uint64_t file_size = detail::optc_file_size_fd(fd_, path_);
#endif
            if (file_size < sizeof(OptcFileHeader))
                throw std::runtime_error("truncated .jane/.optc header");

            read_at_unlocked(0, &hdr_, sizeof(hdr_), "header in " + path_);
            const bool magic_ok = (std::memcmp(hdr_.magic, kJaneMagic, 8) == 0) ||
                                  (std::memcmp(hdr_.magic, kOptcMagic, 8) == 0);
            if (!magic_ok || hdr_.version != 1)
                throw std::runtime_error("invalid .jane/.optc magic/version");

            static constexpr uint64_t kMaxMetadataJsonBytes = 64ULL << 20; // 64 MiB
            static constexpr uint32_t kMaxTensorCount       = 262144u;
            if (hdr_.total_file_bytes != file_size)
                throw std::runtime_error("header total_file_bytes does not match actual file size");
            if (hdr_.metadata_json_bytes > kMaxMetadataJsonBytes)
                throw std::runtime_error("metadata_json_bytes exceeds 64 MiB limit");
            if (hdr_.metadata_json_offset > file_size ||
                hdr_.metadata_json_bytes > file_size - hdr_.metadata_json_offset)
                throw std::runtime_error("metadata JSON range exceeds file bounds");
            if (hdr_.tensor_count > kMaxTensorCount)
                throw std::runtime_error("tensor_count exceeds 262144 limit");
            const uint64_t dir_bytes = static_cast<uint64_t>(hdr_.tensor_count) * sizeof(OptcTensorEntry);
            if (hdr_.directory_offset > file_size || dir_bytes > file_size - hdr_.directory_offset)
                throw std::runtime_error("tensor directory range exceeds file bounds");
            if (hdr_.data_offset > file_size)
                throw std::runtime_error("data_offset exceeds file bounds");

            metadata_json_.resize(static_cast<size_t>(hdr_.metadata_json_bytes));
            if (hdr_.metadata_json_bytes > 0) {
                read_at_unlocked(hdr_.metadata_json_offset, metadata_json_.data(),
                                 static_cast<size_t>(hdr_.metadata_json_bytes), "metadata in " + path_);
            }

            entries_.resize(hdr_.tensor_count);
            if (hdr_.tensor_count > 0) {
                read_at_unlocked(hdr_.directory_offset, entries_.data(),
                                 static_cast<size_t>(dir_bytes), "directory in " + path_);
            }
            index_.reserve(entries_.size() * 2 + 1);
            for (size_t i = 0; i < entries_.size(); ++i) {
                if ((entries_[i].data_offset % kOptcAlign) != 0)
                    throw std::runtime_error("unaligned tensor offset in .optc");
                if (entries_[i].data_offset > file_size ||
                    entries_[i].nbytes > file_size - entries_[i].data_offset)
                    throw std::runtime_error("tensor payload range exceeds file bounds in .optc");
                const size_t name_len = ::strnlen(entries_[i].name, sizeof(entries_[i].name));
                if (name_len == 0)
                    throw std::runtime_error("empty tensor name in .optc");
                std::string tname(entries_[i].name, name_len);
                auto [it, inserted] = index_.emplace(std::move(tname), i);
                if (!inserted)
                    throw std::runtime_error("duplicate tensor name in .optc: " + it->first);
            }
        } catch (...) {
            close_handle();
            throw;
        }
    }

    ~OptcReader() { close_handle(); }

    OptcReader(const OptcReader&) = delete;
    OptcReader& operator=(const OptcReader&) = delete;

    OptcReader(OptcReader&& o) noexcept
        : path_(std::move(o.path_)),
          hdr_(o.hdr_),
          metadata_json_(std::move(o.metadata_json_)),
          entries_(std::move(o.entries_)),
          index_(std::move(o.index_)) {
#ifdef _WIN32
        h_file_ = o.h_file_;
        o.h_file_ = INVALID_HANDLE_VALUE;
#else
        fd_ = o.fd_;
        o.fd_ = -1;
#endif
    }

    const std::string& path() const noexcept { return path_; }
    const OptcFileHeader& header() const { return hdr_; }
    const std::string& metadata_json() const { return metadata_json_; }
    const std::vector<OptcTensorEntry>& entries() const noexcept { return entries_; }
    bool has(const std::string& name) const { return index_.find(name) != index_.end(); }
    const OptcTensorEntry& entry(const std::string& name) const {
        return entries_.at(index_.at(name));
    }

    void read_at(uint64_t offset, void* dst, size_t nbytes, const std::string& ctx = "tensor") const {
        if (nbytes == 0) return;
#ifdef _WIN32
        std::lock_guard<std::mutex> lk(io_mu_);
        detail::optc_read_exact_handle(h_file_, offset, dst, nbytes, ctx);
#else
        detail::optc_read_exact_fd(fd_, offset, dst, nbytes, ctx);
#endif
    }

    void read_tensor_into(const std::string& name, void* dst, bool verify_checksum = true) const {
        const auto& e = entry(name);
        read_at(e.data_offset, dst, static_cast<size_t>(e.nbytes), "tensor: " + name);
        if (verify_checksum && e.fnv1a_64 != 0 &&
            fnv1a_64(dst, static_cast<size_t>(e.nbytes)) != e.fnv1a_64) {
            throw std::runtime_error("FNV-1a checksum mismatch for tensor: " + name);
        }
    }

    std::vector<uint8_t> read_tensor(const std::string& name, bool verify_checksum = true) const {
        const auto& e = entry(name);
        std::vector<uint8_t> buf(static_cast<size_t>(e.nbytes));
        read_tensor_into(name, buf.data(), verify_checksum);
        return buf;
    }

private:
    void read_at_unlocked(uint64_t offset, void* dst, size_t nbytes, const std::string& ctx) const {
        if (nbytes == 0) return;
#ifdef _WIN32
        detail::optc_read_exact_handle(h_file_, offset, dst, nbytes, ctx);
#else
        detail::optc_read_exact_fd(fd_, offset, dst, nbytes, ctx);
#endif
    }

    void close_handle() noexcept {
#ifdef _WIN32
        if (h_file_ != INVALID_HANDLE_VALUE) {
            CloseHandle(h_file_);
            h_file_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

    std::string path_;
    OptcFileHeader hdr_{};
    std::string metadata_json_;
    std::vector<OptcTensorEntry> entries_;
    std::unordered_map<std::string, size_t> index_;
#ifdef _WIN32
    HANDLE h_file_ = INVALID_HANDLE_VALUE;
    mutable std::mutex io_mu_;
#else
    int fd_ = -1;
#endif
};

#if defined(__CUDACC__)
// Wave T1: High-throughput sequential multi-threaded OS reader + multi-buffered pinned host
// staging ring + non-blocking async H2D DMA uploader for `.optc` weight containers.
// Eliminates per-tensor `std::ifstream` open, pageable `std::vector` zero-fault churn, and
// synchronous pageable `cudaMemcpy` stalls while remaining 100% bit-exact!
struct OptcTensorUploadJob {
    uint64_t    file_offset = 0;
    uint64_t    nbytes      = 0;
    void*       d_dst       = nullptr;
    uint64_t    fnv1a_64    = 0;
    std::string name;
};

struct OptcBulkUploadStats {
    size_t   tensor_count   = 0;
    uint64_t total_bytes    = 0;
    size_t   batch_count    = 0;
    size_t   dma_copies     = 0;
    size_t   n_threads      = 0;
    size_t   n_slots        = 0;
    size_t   slot_bytes     = 0;
    bool     used_mmap      = false;
    bool     used_direct_io = false;
};

class OptcCudaBulkUploader {
public:
    static OptcBulkUploadStats upload_all(
        const OptcReader& rd,
        std::vector<OptcTensorUploadJob> jobs,
        bool verify_checksum = false,
        cudaStream_t /*target_stream*/ = nullptr
    ) {
        OptcBulkUploadStats stats{};
        stats.tensor_count = jobs.size();
        if (jobs.empty()) return stats;

        // 1) Sort by file offset for 100% sequential disk/cache streaming.
        std::sort(jobs.begin(), jobs.end(), [](const OptcTensorUploadJob& a, const OptcTensorUploadJob& b) {
            return a.file_offset < b.file_offset;
        });

        uint64_t total_bytes = 0;
        for (const auto& j : jobs) total_bytes += j.nbytes;
        stats.total_bytes = total_bytes;
        if (total_bytes == 0) return stats;

        auto parse_env_sz = [](const char* key, size_t def_val, size_t lo, size_t hi) -> size_t {
            const char* v = std::getenv(key);
            if (!v || !*v) return def_val;
            long long p = std::strtoll(v, nullptr, 10);
            if (p <= static_cast<long long>(lo)) return lo;
            if (static_cast<unsigned long long>(p) >= static_cast<unsigned long long>(hi)) return hi;
            return static_cast<size_t>(p);
        };

        const size_t cfg_slot_mb  = parse_env_sz("OPTC_LOAD_SLOT_MB", 16, 1, 64);
        const size_t cfg_slots    = parse_env_sz("OPTC_LOAD_SLOTS", 8, 2, 16);
        const size_t cfg_threads  = parse_env_sz("OPTC_LOAD_THREADS", 8, 1, 16);
        const bool   want_mmap    = (parse_env_sz("OPTC_LOAD_USE_MMAP", 0, 0, 1) != 0);
#ifdef _WIN32
        // Direct unbuffered NVMe I/O (FILE_FLAG_NO_BUFFERING) for large containers (>= 64 MiB):
        // Streams at 100% NVMe hardware ceiling (~7.15 GB/s Gen4) with ZERO Windows Standby cache
        // pollution, keeping the 16.05 GiB DF11 PLE table 100% hot in RAM across loads!
        const size_t default_direct = (!want_mmap && total_bytes >= (64ULL << 20)) ? 1ULL : 0ULL;
        const bool   use_direct_io  = !want_mmap && (parse_env_sz("OPTC_LOAD_DIRECT_IO", default_direct, 0, 1) != 0);
#else
        const bool   use_direct_io  = false;
#endif
        stats.used_direct_io = use_direct_io;

        // Right-size pinned staging for small models (e.g. 4 MiB smoke/unit tests avoid 128 MiB cudaHostAlloc!)
        size_t slot_bytes = cfg_slot_mb << 20;
        size_t n_slots    = cfg_slots;
        if (total_bytes <= (16ULL << 20)) {
            slot_bytes = std::max<size_t>(256ULL << 10, static_cast<size_t>(align_up(total_bytes + 8192ULL, 4096)));
            if (slot_bytes > (4ULL << 20)) slot_bytes = (4ULL << 20);
            n_slots = 2;
        }
        // Leave 8 KiB alignment headroom inside each pinned slot when Direct I/O rounds offset down & end up to 4 KiB
        const size_t max_batch_bytes = use_direct_io ? (slot_bytes - 8192ULL) : slot_bytes;

        // 2) Build work items:
        //    - Coalesced small/medium batches (read_bytes <= slot_bytes, gap <= 4096B)
        //    - Large tensors (> slot_bytes):
        //        * verify == false -> split into independent <= slot_bytes batches for max MT parallelism!
        //        * verify == true  -> single LargeStreamTask streamed in-order by 1 worker for exact FNV-1a!
        struct DmaSlice {
            size_t      buf_off = 0;
            size_t      nbytes  = 0;
            void*       d_dst   = nullptr;
            uint64_t    expected_crc = 0; // non-zero only if single-slice verify needed
            const char* name    = nullptr;
        };
        struct ReadBatch {
            uint64_t              file_offset = 0;
            size_t                read_bytes  = 0;
            std::vector<DmaSlice> slices;
        };
        struct WorkTask {
            bool      is_large_verify = false;
            ReadBatch batch;         // used when !is_large_verify
            size_t    large_job_idx = 0; // used when is_large_verify
        };

        std::vector<WorkTask> tasks;
        tasks.reserve(jobs.size() + static_cast<size_t>(total_bytes / slot_bytes) + 8);

        size_t ji = 0;
        while (ji < jobs.size()) {
            const auto& job = jobs[ji];
            if (job.nbytes == 0) {
                ++ji;
                continue;
            }
            if (job.nbytes > max_batch_bytes) {
                if (verify_checksum && job.fnv1a_64 != 0) {
                    WorkTask wt{};
                    wt.is_large_verify = true;
                    wt.large_job_idx = ji;
                    tasks.push_back(std::move(wt));
                } else {
                    for (uint64_t off = 0; off < job.nbytes; off += max_batch_bytes) {
                        const size_t take = static_cast<size_t>(std::min<uint64_t>(max_batch_bytes, job.nbytes - off));
                        WorkTask wt{};
                        wt.batch.file_offset = job.file_offset + off;
                        wt.batch.read_bytes  = take;
                        wt.batch.slices.push_back(DmaSlice{
                            0, take, static_cast<uint8_t*>(job.d_dst) + off, 0, job.name.c_str()
                        });
                        tasks.push_back(std::move(wt));
                    }
                }
                ++ji;
                continue;
            }

            // Coalesce consecutive small/medium tensors within max_batch_bytes and small gap (<= 4096 B)
            WorkTask wt{};
            const uint64_t base_off = job.file_offset;
            uint64_t cur_end = job.file_offset;
            while (ji < jobs.size()) {
                const auto& cur = jobs[ji];
                if (cur.nbytes == 0) { ++ji; continue; }
                const uint64_t span = (cur.file_offset + cur.nbytes) - base_off;
                const uint64_t gap  = (cur.file_offset >= cur_end) ? (cur.file_offset - cur_end) : 0;
                if (!wt.batch.slices.empty() && (span > max_batch_bytes || gap > 4096ULL)) break;
                if (wt.batch.slices.empty() && cur.nbytes > max_batch_bytes) break;
                wt.batch.slices.push_back(DmaSlice{
                    static_cast<size_t>(cur.file_offset - base_off),
                    static_cast<size_t>(cur.nbytes),
                    cur.d_dst,
                    (verify_checksum ? cur.fnv1a_64 : 0ULL),
                    cur.name.c_str()
                });
                cur_end = std::max(cur_end, cur.file_offset + cur.nbytes);
                ++ji;
            }
            wt.batch.file_offset = base_off;
            wt.batch.read_bytes  = static_cast<size_t>(cur_end - base_off);
            tasks.push_back(std::move(wt));
        }

        // Count total expected DMA batches (each chunk of a large verify task counts as 1 DMA batch)
        size_t total_dma_batches = 0;
        for (const auto& t : tasks) {
            if (t.is_large_verify) {
                total_dma_batches += static_cast<size_t>((jobs[t.large_job_idx].nbytes + max_batch_bytes - 1) / max_batch_bytes);
            } else {
                total_dma_batches += 1;
            }
        }
        stats.batch_count = total_dma_batches;

        const unsigned hw = std::thread::hardware_concurrency();
        const size_t max_hw = hw ? static_cast<size_t>(hw) : 8ULL;
        const size_t n_threads = std::min({cfg_threads, max_hw, tasks.size()});
        n_slots = std::min(n_slots, std::max<size_t>(2, total_dma_batches));
        stats.n_threads  = n_threads;
        stats.n_slots    = n_slots;
        stats.slot_bytes = slot_bytes;

        // 3) Allocate pinned staging pool + dedicated non-blocking copy stream + per-slot completion events (RAII!)
        struct CudaResources {
            uint8_t*                 pinned_pool = nullptr;
            cudaStream_t             copy_stream = nullptr;
            std::vector<cudaEvent_t> slot_events;
            void*                    mmap_ptr    = nullptr;
            size_t                   mmap_size   = 0;
#ifdef _WIN32
            HANDLE                   h_map_file  = INVALID_HANDLE_VALUE;
            HANDLE                   h_map       = nullptr;
#else
            int                      mmap_fd     = -1;
#endif
            ~CudaResources() {
                for (auto ev : slot_events) {
                    if (ev) cudaEventDestroy(ev);
                }
                if (copy_stream) cudaStreamDestroy(copy_stream);
                if (pinned_pool) cudaFreeHost(pinned_pool);
#ifdef _WIN32
                if (mmap_ptr) UnmapViewOfFile(mmap_ptr);
                if (h_map) CloseHandle(h_map);
                if (h_map_file != INVALID_HANDLE_VALUE) CloseHandle(h_map_file);
#else
                if (mmap_ptr) ::munmap(mmap_ptr, mmap_size);
                if (mmap_fd >= 0) ::close(mmap_fd);
#endif
            }
        } res;

        auto ck_cuda = [](cudaError_t err, const char* what) {
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("OptcCudaBulkUploader: ") + what + ": " + cudaGetErrorString(err));
            }
        };

        ck_cuda(cudaHostAlloc(&res.pinned_pool, n_slots * slot_bytes, cudaHostAllocDefault), "cudaHostAlloc");
        ck_cuda(cudaStreamCreateWithFlags(&res.copy_stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        res.slot_events.assign(n_slots, nullptr);
        for (size_t s = 0; s < n_slots; ++s) {
            ck_cuda(cudaEventCreateWithFlags(&res.slot_events[s], cudaEventDisableTiming), "cudaEventCreateWithFlags");
        }

        // Optional OS mmap mode (OPTC_LOAD_USE_MMAP=1)
        const uint8_t* mmap_base = nullptr;
        if (want_mmap) {
#ifdef _WIN32
            res.h_map_file = CreateFileA(
                rd.path().c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
            if (res.h_map_file != INVALID_HANDLE_VALUE) {
                LARGE_INTEGER fsz{};
                if (GetFileSizeEx(res.h_map_file, &fsz) && fsz.QuadPart >= static_cast<LONGLONG>(rd.header().total_file_bytes)) {
                    res.mmap_size = static_cast<size_t>(fsz.QuadPart);
                    res.h_map = CreateFileMappingA(res.h_map_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
                    if (res.h_map) {
                        res.mmap_ptr = MapViewOfFile(res.h_map, FILE_MAP_READ, 0, 0, 0);
                        if (res.mmap_ptr) mmap_base = static_cast<const uint8_t*>(res.mmap_ptr);
                    }
                }
            }
#else
            res.mmap_fd = ::open(rd.path().c_str(), O_RDONLY);
            if (res.mmap_fd >= 0) {
                struct stat st{};
                if (::fstat(res.mmap_fd, &st) == 0 && static_cast<uint64_t>(st.st_size) >= rd.header().total_file_bytes) {
                    res.mmap_size = static_cast<size_t>(st.st_size);
                    void* p = ::mmap(nullptr, res.mmap_size, PROT_READ, MAP_PRIVATE, res.mmap_fd, 0);
                    if (p != MAP_FAILED) {
                        res.mmap_ptr = p;
                        ::madvise(p, res.mmap_size, MADV_SEQUENTIAL);
                        mmap_base = static_cast<const uint8_t*>(p);
                    }
                }
            }
#endif
        }
        stats.used_mmap = (mmap_base != nullptr);

        // 4) Producer-consumer pinned staging ring:
        //    - N worker threads read sequentially from OS handles into free pinned slots & optionally verify FNV-1a
        //    - Main thread dispatches async H2D DMA on copy_stream and recycles completed slots via cudaEventQuery/Sync
        struct ReadyItem {
            size_t              slot_id = 0;
            bool                use_inline_slice = false;
            size_t              task_idx = 0; // when !use_inline_slice
            DmaSlice            inline_slice{}; // when use_inline_slice (large verify chunks)
            size_t              lead = 0; // 4KB alignment lead offset when use_direct_io
        };

        std::mutex mu;
        std::condition_variable cv_free;
        std::condition_variable cv_ready;
        std::deque<size_t> free_slots;
        std::deque<ReadyItem> ready_q;
        for (size_t s = 0; s < n_slots; ++s) free_slots.push_back(s);

        std::atomic<size_t> next_task{0};
        std::atomic<bool>   failed{false};
        std::exception_ptr  first_err = nullptr;

        auto record_error = [&](std::exception_ptr ep) {
            std::lock_guard<std::mutex> lk(mu);
            if (!first_err) first_err = ep;
            failed.store(true, std::memory_order_release);
            cv_free.notify_all();
            cv_ready.notify_all();
        };

        auto acquire_slot = [&](size_t& out_slot) -> bool {
            std::unique_lock<std::mutex> lk(mu);
            cv_free.wait(lk, [&]() { return !free_slots.empty() || failed.load(std::memory_order_acquire); });
            if (failed.load(std::memory_order_acquire)) return false;
            out_slot = free_slots.front();
            free_slots.pop_front();
            return true;
        };

        auto push_ready = [&](ReadyItem item) {
            {
                std::lock_guard<std::mutex> lk(mu);
                ready_q.push_back(item);
            }
            cv_ready.notify_one();
        };

        // Launch parallel reader workers
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (size_t wid = 0; wid < n_threads; ++wid) {
            workers.emplace_back([&]() {
#ifdef _WIN32
                HANDLE h_local = INVALID_HANDLE_VALUE;
#else
                int fd_local = -1;
#endif
                try {
                    if (mmap_base == nullptr) {
#ifdef _WIN32
                        h_local = detail::optc_open_read_handle(rd.path(), use_direct_io);
#else
                        fd_local = detail::optc_open_read_fd(rd.path());
#endif
                    }
                    auto read_bytes = [&](uint64_t off, uint8_t* dst, size_t len, const char* ctx) -> size_t {
                        if (mmap_base != nullptr) {
                            std::memcpy(dst, mmap_base + off, len);
                            return 0;
                        } else {
#ifdef _WIN32
                            if (use_direct_io) {
                                size_t lead = 0;
                                detail::optc_read_exact_handle_direct(
                                    h_local, off, dst, slot_bytes, len, lead,
                                    ctx ? std::string(ctx) : std::string("batch"));
                                return lead;
                            }
                            detail::optc_read_exact_handle(h_local, off, dst, len, ctx ? std::string(ctx) : std::string("batch"));
                            return 0;
#else
                            detail::optc_read_exact_fd(fd_local, off, dst, len, ctx ? std::string(ctx) : std::string("batch"));
                            return 0;
#endif
                        }
                    };

                    for (;;) {
                        if (failed.load(std::memory_order_acquire)) break;
                        const size_t ti = next_task.fetch_add(1, std::memory_order_relaxed);
                        if (ti >= tasks.size()) break;
                        const auto& task = tasks[ti];

                        if (!task.is_large_verify) {
                            size_t slot_id = 0;
                            if (!acquire_slot(slot_id)) break;
                            uint8_t* slot_ptr = res.pinned_pool + slot_id * slot_bytes;
                            const size_t lead = read_bytes(
                                task.batch.file_offset, slot_ptr, task.batch.read_bytes,
                                task.batch.slices.empty() ? "batch" : task.batch.slices[0].name);
                            if (verify_checksum) {
                                for (const auto& sl : task.batch.slices) {
                                    if (sl.expected_crc != 0 &&
                                        fnv1a_64(slot_ptr + lead + sl.buf_off, sl.nbytes) != sl.expected_crc) {
                                        throw std::runtime_error(
                                            std::string("FNV-1a checksum mismatch for tensor: ") + (sl.name ? sl.name : ""));
                                    }
                                }
                            }
                            push_ready(ReadyItem{slot_id, false, ti, DmaSlice{}, lead});
                        } else {
                            const auto& job = jobs[task.large_job_idx];
                            uint64_t h = 14695981039346656037ULL;
                            for (uint64_t off = 0; off < job.nbytes; off += max_batch_bytes) {
                                if (failed.load(std::memory_order_acquire)) break;
                                const size_t take = static_cast<size_t>(std::min<uint64_t>(max_batch_bytes, job.nbytes - off));
                                size_t slot_id = 0;
                                if (!acquire_slot(slot_id)) break;
                                uint8_t* slot_ptr = res.pinned_pool + slot_id * slot_bytes;
                                const size_t lead = read_bytes(job.file_offset + off, slot_ptr, take, job.name.c_str());
                                h = fnv1a_64_update(h, slot_ptr + lead, take);
                                const bool is_last = (off + take >= job.nbytes);
                                if (is_last && h != job.fnv1a_64) {
                                    throw std::runtime_error("FNV-1a checksum mismatch for tensor: " + job.name);
                                }
                                ReadyItem ri{};
                                ri.slot_id = slot_id;
                                ri.use_inline_slice = true;
                                ri.inline_slice = DmaSlice{
                                    lead, take, static_cast<uint8_t*>(job.d_dst) + off, 0, job.name.c_str()
                                };
                                push_ready(ri);
                            }
                        }
                    }
                } catch (...) {
                    record_error(std::current_exception());
                }
#ifdef _WIN32
                if (h_local != INVALID_HANDLE_VALUE) CloseHandle(h_local);
#else
                if (fd_local >= 0) ::close(fd_local);
#endif
            });
        }

        // Main thread: async DMA dispatcher + slot recycler
        std::deque<size_t> in_flight;
        size_t dispatched = 0;
        size_t dma_copies = 0;

        auto reclaim_completed = [&]() -> bool {
            bool reclaimed = false;
            while (!in_flight.empty()) {
                const size_t sid = in_flight.front();
                cudaError_t q = cudaEventQuery(res.slot_events[sid]);
                if (q == cudaSuccess) {
                    in_flight.pop_front();
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        free_slots.push_back(sid);
                    }
                    cv_free.notify_one();
                    reclaimed = true;
                } else if (q == cudaErrorNotReady) {
                    break;
                } else {
                    ck_cuda(q, "cudaEventQuery");
                }
            }
            return reclaimed;
        };

        auto reclaim_oldest_blocking = [&]() {
            if (in_flight.empty()) return;
            const size_t sid = in_flight.front();
            ck_cuda(cudaEventSynchronize(res.slot_events[sid]), "cudaEventSynchronize");
            in_flight.pop_front();
            {
                std::lock_guard<std::mutex> lk(mu);
                free_slots.push_back(sid);
            }
            cv_free.notify_one();
        };

        try {
            while (dispatched < total_dma_batches) {
                reclaim_completed();

                ReadyItem item{};
                bool have_item = false;
                bool need_reclaim = false;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    if (failed.load(std::memory_order_acquire)) break;
                    if (!ready_q.empty()) {
                        item = ready_q.front();
                        ready_q.pop_front();
                        have_item = true;
                    } else if (free_slots.empty() && !in_flight.empty()) {
                        need_reclaim = true;
                    } else if (!in_flight.empty()) {
                        cv_ready.wait_for(lk, std::chrono::microseconds(200), [&]() {
                            return !ready_q.empty() || failed.load(std::memory_order_acquire);
                        });
                        if (failed.load(std::memory_order_acquire)) break;
                        if (!ready_q.empty()) {
                            item = ready_q.front();
                            ready_q.pop_front();
                            have_item = true;
                        }
                    } else {
                        cv_ready.wait(lk, [&]() {
                            return !ready_q.empty() || failed.load(std::memory_order_acquire);
                        });
                        if (failed.load(std::memory_order_acquire)) break;
                        item = ready_q.front();
                        ready_q.pop_front();
                        have_item = true;
                    }
                }

                if (need_reclaim) {
                    reclaim_oldest_blocking();
                    continue;
                }
                if (!have_item) continue;

                const uint8_t* slot_ptr = res.pinned_pool + item.slot_id * slot_bytes;
                if (item.use_inline_slice) {
                    ck_cuda(cudaMemcpyAsync(
                        item.inline_slice.d_dst,
                        slot_ptr + item.inline_slice.buf_off,
                        item.inline_slice.nbytes,
                        cudaMemcpyHostToDevice,
                        res.copy_stream), "cudaMemcpyAsync(large)");
                    ++dma_copies;
                } else {
                    const auto& slices = tasks[item.task_idx].batch.slices;
                    const uint8_t* base_src = slot_ptr + item.lead;
                    // Merge strictly contiguous (host & device) slices into one DMA call
                    size_t si = 0;
                    while (si < slices.size()) {
                        uint8_t* dst_start = static_cast<uint8_t*>(slices[si].d_dst);
                        size_t   src_start = slices[si].buf_off;
                        size_t   run_bytes = slices[si].nbytes;
                        ++si;
                        while (si < slices.size()) {
                            uint8_t* next_dst = static_cast<uint8_t*>(slices[si].d_dst);
                            if (next_dst == dst_start + run_bytes &&
                                slices[si].buf_off == src_start + run_bytes) {
                                run_bytes += slices[si].nbytes;
                                ++si;
                            } else {
                                break;
                            }
                        }
                        ck_cuda(cudaMemcpyAsync(
                            dst_start, base_src + src_start, run_bytes,
                            cudaMemcpyHostToDevice, res.copy_stream), "cudaMemcpyAsync(batch)");
                        ++dma_copies;
                    }
                }

                ck_cuda(cudaEventRecord(res.slot_events[item.slot_id], res.copy_stream), "cudaEventRecord");
                in_flight.push_back(item.slot_id);
                ++dispatched;
            }
        } catch (...) {
            record_error(std::current_exception());
        }

        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
        if (first_err) {
            cudaStreamSynchronize(res.copy_stream);
            std::rethrow_exception(first_err);
        }
        ck_cuda(cudaStreamSynchronize(res.copy_stream), "cudaStreamSynchronize");
        stats.dma_copies = dma_copies;
        return stats;
    }
};
#endif // __CUDACC__ || CUDA_VERSION

} // namespace optc
