// Phase 3 Unit Test & Microbenchmark for `PleStoreMode::DIRECT_NVME_CACHE` (`DirectNvmePleStore` + `HostPleStore`)
//
// Suites:
//   Suite 1: 100% bit-exactness across unaligned row strides (384 B, 1024 B, 2048 B), unaligned base offsets,
//            multi-table addressing, unaligned EOF sector handling, and HostPleStore bridge parity.
//   Suite 2: Intra-batch deduplication & 4 KiB sector coalescing on T=2048 batches.
//   Suite 3: 2-bit CLOCK-Sweep eviction under 2.5x over-subscription + strict max_cache_bytes RAM cap.
//   Suite 4: Concurrent multi-thread direct NVMe reads (8 threads, mixed hot/cold/eviction).
//   Suite 5: Double-buffered async pinned H2D staging (`fetch_rows_async_h2d`) + GPU bit-exact kernel verification.
//   Suite 6: Zipfian hot-hit latency (T=1, T=16, T=2048), cold NVMe random-miss throughput on C: NVMe,
//            2.0 GiB default-budget geometry check (~1M rows), and empirical Process Working Set bound proof.
//
// Usage:
//   test_phase3_ple_nvme_cache.exe [--size-mb <N>]   (default: 256 MiB; e.g. --size-mb 1024 for 1 GiB bench)

#include "optc/ple_store.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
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
#else
#include <sys/resource.h>
#include <unistd.h>
#endif

#define NVME_CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA ERROR %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

#define REQUIRE(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        std::exit(1); \
    } \
} while (0)

namespace {

// Deterministic SplitMix64 word generator used identically on CPU and GPU for zero-RAM reference verification!
__host__ __device__ static inline uint64_t expected_u64(uint64_t word_idx, uint64_t file_seed) noexcept {
    uint64_t x = word_idx ^ (file_seed * 0x9e3779b97f4a7c15ULL);
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__host__ __device__ static inline uint8_t expected_byte(uint64_t byte_off, uint64_t file_seed) noexcept {
    const uint64_t w = expected_u64(byte_off >> 3, file_seed);
    return static_cast<uint8_t>((w >> ((byte_off & 7ULL) * 8ULL)) & 0xFFULL);
}

// Clean 0B-spill GPU verification kernel: validates every byte of `count` fetched rows against expected file bytes!
__global__ void __launch_bounds__(256) verify_rows_gpu_kernel(
    const uint8_t* __restrict__ d_rows,
    const uint64_t* __restrict__ d_row_ids,
    int count,
    uint64_t base_offset,
    uint64_t row_bytes,
    uint64_t file_seed,
    uint32_t* __restrict__ d_err_count
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= count) return;
    const uint64_t rid = d_row_ids[r];
    const uint64_t file_row_off = base_offset + rid * row_bytes;
    const uint8_t* row_ptr = d_rows + static_cast<uint64_t>(r) * row_bytes;

    uint32_t local_err = 0;
    for (uint64_t b = static_cast<uint64_t>(threadIdx.x); b < row_bytes; b += static_cast<uint64_t>(blockDim.x)) {
        if (row_ptr[b] != expected_byte(file_row_off + b, file_seed)) {
            local_err++;
        }
    }
    if (local_err > 0) {
        atomicAdd(d_err_count, local_err);
    }
}

static bool verify_row_cpu(
    const uint8_t* row,
    uint64_t file_byte_off,
    size_t row_bytes,
    uint64_t file_seed,
    size_t* first_bad_byte = nullptr
) noexcept {
    // Fast 8-byte aligned path when file_byte_off is 8-byte aligned
    size_t b = 0;
    if ((file_byte_off & 7ULL) == 0) {
        for (; b + 8 <= row_bytes; b += 8) {
            uint64_t got = 0;
            std::memcpy(&got, row + b, 8);
            const uint64_t exp = expected_u64((file_byte_off + b) >> 3, file_seed);
            if (got != exp) {
                for (size_t k = 0; k < 8; ++k) {
                    if (row[b + k] != expected_byte(file_byte_off + b + k, file_seed)) {
                        if (first_bad_byte) *first_bad_byte = b + k;
                        return false;
                    }
                }
            }
        }
    }
    for (; b < row_bytes; ++b) {
        if (row[b] != expected_byte(file_byte_off + b, file_seed)) {
            if (first_bad_byte) *first_bad_byte = b;
            return false;
        }
    }
    return true;
}

static double percentile_us(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1, static_cast<size_t>(std::floor(p * static_cast<double>(v.size() - 1))));
    return v[idx];
}

// Query current process resident RAM (Working Set on Windows via KERNEL32 dynamic lookup -> zero extra DLL imports!)
static size_t current_process_rss_bytes() noexcept {
#ifdef _WIN32
    struct ProcessMemoryCountersMin {
        DWORD  cb;
        DWORD  PageFaultCount;
        SIZE_T PeakWorkingSetSize;
        SIZE_T WorkingSetSize;
        SIZE_T QuotaPeakPagedPoolUsage;
        SIZE_T QuotaPagedPoolUsage;
        SIZE_T QuotaPeakNonPagedPoolUsage;
        SIZE_T QuotaNonPagedPoolUsage;
        SIZE_T PagefileUsage;
        SIZE_T PeakPagefileUsage;
    };
    using Fn = BOOL(WINAPI*)(HANDLE, ProcessMemoryCountersMin*, DWORD);
    static Fn fn = reinterpret_cast<Fn>(GetProcAddress(GetModuleHandleA("kernel32.dll"), "K32GetProcessMemoryInfo"));
    if (!fn) return 0;
    ProcessMemoryCountersMin pmc{};
    pmc.cb = sizeof(pmc);
    if (!fn(GetCurrentProcess(), &pmc, sizeof(pmc))) return 0;
    return static_cast<size_t>(pmc.WorkingSetSize);
#else
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0;
    return static_cast<size_t>(ru.ru_maxrss) * 1024ULL;
#endif
}

static std::string make_temp_nvme_path(const std::string& tag) {
#ifdef _WIN32
    char buf[MAX_PATH] = {};
    DWORD n = GetTempPathA(MAX_PATH, buf);
    std::string dir = (n > 0 && n < MAX_PATH) ? std::string(buf) : std::string("C:\\Windows\\Temp\\");
    // Enforce C: NVMe storage rule
    if (dir.size() < 2 || (dir[0] != 'C' && dir[0] != 'c') || dir[1] != ':') {
        dir = "C:\\Windows\\Temp\\";
    }
    const DWORD pid = GetCurrentProcessId();
    return dir + "phylotic_ple_nvme_" + tag + "_" + std::to_string(pid) + ".bin";
#else
    return "/tmp/phylotic_ple_nvme_" + tag + "_" + std::to_string(static_cast<long>(getpid())) + ".bin";
#endif
}

struct TempFileGuard {
    std::string path;
    explicit TempFileGuard(std::string p) : path(std::move(p)) {}
    ~TempFileGuard() noexcept {
        if (!path.empty()) {
            std::remove(path.c_str());
        }
    }
    TempFileGuard(const TempFileGuard&) = delete;
    TempFileGuard& operator=(const TempFileGuard&) = delete;
};

// Writes a deterministic synthetic file on C: NVMe using FILE_FLAG_NO_BUFFERING on Windows (zero page-cache pollution!)
// when `file_bytes` is a multiple of 4096; otherwise writes via standard binary stream (for unaligned-EOF test).
static double write_synthetic_nvme_file(const std::string& path, uint64_t file_bytes, uint64_t file_seed) {
    auto t0 = std::chrono::steady_clock::now();
    constexpr size_t kChunkBytes = 4ULL << 20; // 4 MiB aligned write chunks

#ifdef _WIN32
    if ((file_bytes & 4095ULL) == 0 && file_bytes > 0) {
        std::wstring wpath;
        int wn = MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), nullptr, 0);
        wpath.resize(static_cast<size_t>(wn));
        MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), wpath.data(), wn);

        HANDLE h = CreateFileW(
            wpath.c_str(),
            GENERIC_WRITE,
            0,
            nullptr,
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING,
            nullptr);
        REQUIRE(h != INVALID_HANDLE_VALUE, "CreateFileW for synthetic NVMe file failed");

        void* raw = _aligned_malloc(kChunkBytes, 4096);
        REQUIRE(raw != nullptr, "_aligned_malloc failed");
        auto* words = static_cast<uint64_t*>(raw);

        uint64_t written_total = 0;
        while (written_total < file_bytes) {
            const size_t take = static_cast<size_t>(std::min<uint64_t>(kChunkBytes, file_bytes - written_total));
            const uint64_t base_word = written_total >> 3;
            const size_t n_words = take >> 3;
            for (size_t i = 0; i < n_words; ++i) {
                words[i] = expected_u64(base_word + i, file_seed);
            }
            DWORD wrote = 0;
            BOOL ok = WriteFile(h, raw, static_cast<DWORD>(take), &wrote, nullptr);
            if (!ok || wrote != static_cast<DWORD>(take)) {
                _aligned_free(raw);
                CloseHandle(h);
                REQUIRE(false, "WriteFile failed while creating synthetic NVMe file");
            }
            written_total += take;
        }
        _aligned_free(raw);
        CloseHandle(h);
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
#endif
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(static_cast<bool>(out), "Cannot create synthetic file");
    std::vector<uint8_t> buf(std::min<uint64_t>(kChunkBytes, std::max<uint64_t>(4096, file_bytes)));
    uint64_t written = 0;
    while (written < file_bytes) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(buf.size(), file_bytes - written));
        size_t i = 0;
        for (; i + 8 <= take && ((written + i) & 7ULL) == 0; i += 8) {
            const uint64_t w = expected_u64((written + i) >> 3, file_seed);
            std::memcpy(buf.data() + i, &w, 8);
        }
        for (; i < take; ++i) {
            buf[i] = expected_byte(written + i, file_seed);
        }
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(take));
        REQUIRE(static_cast<bool>(out), "Short write while creating synthetic file");
        written += take;
    }
    out.flush();
    out.close();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Fast discrete Zipf sampler over [0 .. N-1] using inverse CDF binary search
class ZipfSampler {
public:
    ZipfSampler(uint64_t n, double alpha) : n_(n) {
        // Exact CDF for top K=65536 hot ranks + uniform tail across remaining [K .. N-1]
        const size_t k = static_cast<size_t>(std::min<uint64_t>(n, 65536ULL));
        cdf_.resize(k);
        double sum = 0.0;
        for (size_t i = 0; i < k; ++i) {
            sum += 1.0 / std::pow(static_cast<double>(i + 1), alpha);
            cdf_[i] = sum;
        }
        // Approximate tail mass integral from k+1 to n
        double tail = 0.0;
        if (n > k) {
            const double p = 1.0 - alpha;
            if (std::abs(p) > 1e-6) {
                tail = (std::pow(static_cast<double>(n), p) - std::pow(static_cast<double>(k), p)) / p;
            } else {
                tail = std::log(static_cast<double>(n) / static_cast<double>(k));
            }
            if (tail < 0.0) tail = 0.0;
        }
        const double total = sum + tail;
        for (double& v : cdf_) v /= total;
        hot_mass_ = sum / total;
        k_ = k;
    }

    uint64_t sample(std::mt19937_64& rng) const noexcept {
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        const double u = u01(rng);
        if (u < hot_mass_ || n_ <= k_) {
            auto it = std::lower_bound(cdf_.begin(), cdf_.end(), u);
            size_t rank = static_cast<size_t>(it - cdf_.begin());
            if (rank >= k_) rank = k_ - 1;
            return static_cast<uint64_t>(rank);
        }
        std::uniform_int_distribution<uint64_t> tail_dist(k_, n_ - 1);
        return tail_dist(rng);
    }

private:
    uint64_t n_ = 0;
    size_t   k_ = 0;
    double   hot_mass_ = 1.0;
    std::vector<double> cdf_;
};

// ============================================================================
// Suite 1: Bit-exactness across unaligned strides (384 B, 1024 B, 2048 B),
//          unaligned offsets, multi-table addressing, unaligned EOF, & HostPleStore bridge
// ============================================================================
static void run_suite1_bit_exactness(
    const std::string& main_path,
    uint64_t main_bytes,
    uint64_t main_seed,
    const std::string& unaligned_eof_path,
    uint64_t unaligned_eof_bytes,
    uint64_t unaligned_eof_seed
) {
    std::printf("\n[Suite 1] Bit-Exactness (Unaligned Strides 384/1024/2048 B, Offsets, Multi-Table, EOF, HostPleStore)\n");
    std::mt19937_64 rng(20260401ULL);

    struct StrideCase {
        size_t   row_bytes;
        uint64_t base_offset;
        const char* label;
    };
    const StrideCase cases[] = {
        {62,   137,  "stride=62B   base_off=137  (ng3 unaligned straddle)"},
        {62,   8192, "stride=62B   base_off=8192 (ng3 OPNG3v01 aligned)"},
        {384,  137,  "stride=384B  base_off=137  (unaligned straddle)"},
        {1024, 773,  "stride=1024B base_off=773  (unaligned straddle)"},
        {2048, 4096, "stride=2048B base_off=4096 (sector-aligned)"},
        {2048, 517,  "stride=2048B base_off=517  (unaligned straddle)"},
    };

    for (const auto& sc : cases) {
        const uint64_t max_rows = (main_bytes - sc.base_offset) / sc.row_bytes;
        optc::DirectNvmeCacheConfig cfg{};
        cfg.max_cache_bytes = 16ULL << 20;
        cfg.row_bytes = sc.row_bytes;
        cfg.io_queue_depth = 64;
        cfg.use_direct_io = true;

        optc::DirectNvmePleStore store;
        store.open_flat(main_path, sc.base_offset, max_rows, cfg);
#ifdef _WIN32
        REQUIRE(store.direct_io_active(), "Expected FILE_FLAG_NO_BUFFERING direct I/O active on C: NVMe");
#endif
        REQUIRE(store.cache_allocated_bytes() <= cfg.max_cache_bytes, "Cache allocation exceeded max_cache_bytes");

        // Test boundary rows (0, 1, sector straddlers, last row) + 2000 random rows
        std::vector<uint64_t> ids;
        ids.reserve(2048);
        ids.push_back(0);
        ids.push_back(1);
        ids.push_back(max_rows - 2);
        ids.push_back(max_rows - 1);
        std::uniform_int_distribution<uint64_t> dist(0, max_rows - 1);
        while (ids.size() < 2048) ids.push_back(dist(rng));

        std::vector<uint8_t> dst(ids.size() * sc.row_bytes);
        // Cold pass
        store.fetch_rows(ids.data(), static_cast<int>(ids.size()), dst.data());
        for (size_t i = 0; i < ids.size(); ++i) {
            const uint64_t off = sc.base_offset + ids[i] * sc.row_bytes;
            REQUIRE(verify_row_cpu(dst.data() + i * sc.row_bytes, off, sc.row_bytes, main_seed),
                    "Bit mismatch on cold direct NVMe fetch");
        }
        // Warm pass (100% cache hit!)
        const uint64_t reads_before = store.stats().nvme_read_ops;
        std::fill(dst.begin(), dst.end(), uint8_t{0xAA});
        store.fetch_rows(ids.data(), static_cast<int>(ids.size()), dst.data());
        REQUIRE(store.stats().nvme_read_ops == reads_before, "Warm pass unexpectedly issued NVMe reads");
        for (size_t i = 0; i < ids.size(); ++i) {
            const uint64_t off = sc.base_offset + ids[i] * sc.row_bytes;
            REQUIRE(verify_row_cpu(dst.data() + i * sc.row_bytes, off, sc.row_bytes, main_seed),
                    "Bit mismatch on warm cache-hit fetch");
        }
        std::printf("  [PASS] %s: 2048 cold + 2048 warm rows bit-exact (direct_io=%d, alloc=%.2f MiB)\n",
                    sc.label, store.direct_io_active() ? 1 : 0,
                    static_cast<double>(store.cache_allocated_bytes()) / (1024.0 * 1024.0));
    }

    // Multi-table addressing across 2 backing files & unaligned EOF sector
    {
        const size_t rb = 384;
        const uint64_t t0_off = 99;
        const uint64_t t0_rows = 4096;
        const uint64_t t1_off = 32ULL << 20;
        const uint64_t t1_rows = 4096;
        const uint64_t t2_off = 19;
        const uint64_t t2_rows = (unaligned_eof_bytes - t2_off) / rb; // reaches exact unaligned EOF!

        std::vector<optc::DirectNvmeTableDesc> tables = {
            {main_path,          t0_off, t0_rows},
            {main_path,          t1_off, t1_rows},
            {unaligned_eof_path, t2_off, t2_rows},
        };
        optc::DirectNvmeCacheConfig cfg{};
        cfg.max_cache_bytes = 8ULL << 20;
        cfg.row_bytes = rb;
        cfg.io_queue_depth = 32;

        optc::DirectNvmePleStore store;
        store.open_tables(tables, cfg);
        REQUIRE(store.num_tables() == 3, "Expected 3 tables");
        REQUIRE(store.total_rows() == t0_rows + t1_rows + t2_rows, "Unexpected total_rows");

        std::vector<uint64_t> ids = {
            store.encode_table_row_id(0, 0),
            store.encode_table_row_id(0, t0_rows - 1),
            store.encode_table_row_id(1, 17),
            store.encode_table_row_id(1, t1_rows - 1),
            store.encode_table_row_id(2, 0),
            store.encode_table_row_id(2, t2_rows - 2),
            store.encode_table_row_id(2, t2_rows - 1), // very last row right at unaligned EOF!
        };
        std::vector<uint8_t> dst(ids.size() * rb);
        store.fetch_rows(ids.data(), static_cast<int>(ids.size()), dst.data());

        auto verify_tbl = [&](size_t out_i, size_t tidx, uint64_t local) {
            const uint64_t off = tables[tidx].base_offset + local * rb;
            const uint64_t seed = (tidx == 2) ? unaligned_eof_seed : main_seed;
            REQUIRE(verify_row_cpu(dst.data() + out_i * rb, off, rb, seed),
                    "Multi-table / unaligned-EOF bit mismatch");
        };
        verify_tbl(0, 0, 0);
        verify_tbl(1, 0, t0_rows - 1);
        verify_tbl(2, 1, 17);
        verify_tbl(3, 1, t1_rows - 1);
        verify_tbl(4, 2, 0);
        verify_tbl(5, 2, t2_rows - 2);
        verify_tbl(6, 2, t2_rows - 1);

        // Also test fetch_table_rows helper on table 2
        uint64_t local_ids[3] = {0, t2_rows / 2, t2_rows - 1};
        std::vector<uint8_t> dst_tbl(3 * rb);
        store.fetch_table_rows(2, local_ids, 3, dst_tbl.data());
        for (int k = 0; k < 3; ++k) {
            REQUIRE(verify_row_cpu(dst_tbl.data() + k * rb, t2_off + local_ids[k] * rb, rb, unaligned_eof_seed),
                    "fetch_table_rows bit mismatch");
        }
        std::printf("  [PASS] Multi-table (2 files, 3 segments) + unaligned-EOF (%llu B) bit-exact\n",
                    static_cast<unsigned long long>(unaligned_eof_bytes));
    }

    // HostPleStore DIRECT_NVME_CACHE bridge + gather_tokens parity
    {
        const uint64_t n_rows = 16384; // 16384 * 128 B = 2 MiB
        optc::PleHashParams hp{};
        hp.multipliers[0] = 1000003LL;
        hp.multipliers[1] = 2000003LL;
        hp.multipliers[2] = 3000017LL;
        hp.eos = optc::kQwen4EosToken;
        hp.weight_scale = 0.0125f;
        hp.shard_rows = n_rows;
        hp.total_rows = n_rows;
        for (int h = 0; h < optc::kPleNgramHeads; ++h) {
            hp.head_sizes[h] = static_cast<int64_t>(n_rows / optc::kPleNgramHeads);
            hp.head_offsets[h] = static_cast<int64_t>(h) * hp.head_sizes[h];
        }
        hp.valid = true;

        std::vector<uint8_t> ref_tbl(n_rows * optc::kPleFp8RowBytes);
        for (size_t b = 0; b < ref_tbl.size(); ++b) {
            ref_tbl[b] = expected_byte(4096ULL + b, main_seed);
        }

        optc::HostPleStore mem_store;
        mem_store.open_from_memory_fp8(hp, ref_tbl.data(), 1, false);

        optc::DirectNvmeCacheConfig cfg{};
        cfg.max_cache_bytes = 4ULL << 20;
        cfg.row_bytes = optc::kPleFp8RowBytes;
        optc::HostPleStore nvme_host_store;
        nvme_host_store.open_direct_nvme(main_path, 4096ULL, n_rows, cfg, hp);
        REQUIRE(nvme_host_store.is_direct_nvme(), "HostPleStore::is_direct_nvme should be true");
        REQUIRE(nvme_host_store.ple_store_mode() == optc::PleStoreMode::DIRECT_NVME_CACHE,
                "HostPleStore::ple_store_mode should be DIRECT_NVME_CACHE");

        const int32_t toks[8] = {101, 202, 303, 101, 404, 505, 606, 707};
        auto hist = optc::PleNgramHistory::start(hp.eos);
        std::vector<uint8_t> out_ref(8 * mem_store.token_bytes());
        std::vector<uint8_t> out_nvme(8 * nvme_host_store.token_bytes());
        mem_store.gather_tokens(toks, 8, hist, out_ref.data());
        nvme_host_store.gather_tokens(toks, 8, hist, out_nvme.data());
        REQUIRE(std::memcmp(out_ref.data(), out_nvme.data(), out_ref.size()) == 0,
                "HostPleStore::gather_tokens mismatch between memory and DIRECT_NVME_CACHE");
        std::printf("  [PASS] HostPleStore DIRECT_NVME_CACHE bridge + gather_tokens 100%% bit-exact\n");
    }

    // Flash-Next ng3: 128-shard 62 B/row multi-table + OPNG3v01 `.ple` round-trip + Euclidean-mod hash
    {
        constexpr size_t kNg3Rb = optc::kOpNg3RowBytes; // 62 B
        constexpr uint64_t kShardRows = 2048;
        std::vector<optc::DirectNvmeTableDesc> shards128(optc::kPleShards);
        for (int s = 0; s < optc::kPleShards; ++s) {
            // Deliberately non-4KiB-aligned per-shard offsets inside the single backing file!
            const uint64_t off = 137ULL + static_cast<uint64_t>(s) * (kShardRows * kNg3Rb + 19ULL);
            shards128[s] = optc::DirectNvmeTableDesc{main_path, off, kShardRows};
        }
        optc::DirectNvmeCacheConfig scfg{};
        scfg.max_cache_bytes = 8ULL << 20;
        scfg.row_bytes = kNg3Rb;
        scfg.io_queue_depth = 64;
        optc::DirectNvmePleStore shard_store;
        shard_store.open_tables(shards128, scfg);
        REQUIRE(shard_store.num_tables() == optc::kPleShards, "Expected 128 ng3 shards");
        REQUIRE(shard_store.row_bytes() == kNg3Rb, "Expected row_bytes == 62");

        std::vector<uint64_t> s_ids;
        s_ids.reserve(optc::kPleShards * 4);
        for (int s = 0; s < optc::kPleShards; ++s) {
            s_ids.push_back(shard_store.encode_table_row_id(static_cast<size_t>(s), 0));
            s_ids.push_back(shard_store.encode_table_row_id(static_cast<size_t>(s), 66)); // crosses 4096
            s_ids.push_back(shard_store.encode_table_row_id(static_cast<size_t>(s), 1023));
            s_ids.push_back(shard_store.encode_table_row_id(static_cast<size_t>(s), kShardRows - 1));
        }
        std::vector<uint8_t> s_dst(s_ids.size() * kNg3Rb);
        shard_store.fetch_rows(s_ids.data(), static_cast<int>(s_ids.size()), s_dst.data());
        for (size_t i = 0; i < s_ids.size(); ++i) {
            const size_t sh = static_cast<size_t>(s_ids[i] / kShardRows);
            const uint64_t lo = s_ids[i] - static_cast<uint64_t>(sh) * kShardRows;
            const uint64_t off = shards128[sh].base_offset + lo * kNg3Rb;
            REQUIRE(verify_row_cpu(s_dst.data() + i * kNg3Rb, off, kNg3Rb, main_seed),
                    "128-shard ng3 62B/row bit mismatch");
        }

        // Write & open a real OPNG3v01 `.ple` container on C: NVMe (header + head_bias + 8192-aligned 62B rows)
        TempFileGuard ng3_guard(make_temp_nvme_path("opng3v01"));
        const uint64_t ng3_seed = 0x51A54E3712345678ULL;
        const uint64_t ng3_rows = 4096;
        const uint64_t data_off = 8192;
        const uint64_t data_bytes = ng3_rows * kNg3Rb;
        const uint64_t total_file_bytes = (data_off + data_bytes + 4095ULL) & ~4095ULL;

        std::vector<uint8_t> ng3_file(static_cast<size_t>(total_file_bytes), 0u);
        optc::OpNg3Header hdr{};
        std::memcpy(hdr.magic, optc::kOpNg3Magic, 8);
        hdr.version = optc::kOpNg3Version;
        hdr.flags = 0;
        hdr.trellis_k = 3;
        hdr.head_dim = optc::kOpNg3HeadDim;
        hdr.row_bytes = optc::kOpNg3RowBytes;
        hdr.num_heads = optc::kPleNgramHeads;
        hdr.n_shards = 128;
        hdr.mul1_magic = optc::kOpNg3Mul1Magic;
        hdr.eos_token_id = optc::kQwen4EosToken;
        hdr.ngram_size = 3;
        hdr.shard_rows = ng3_rows / 128;
        hdr.total_rows = ng3_rows;
        hdr.data_offset = data_off;
        hdr.data_bytes = data_bytes;
        hdr.head_bias_offset = 512;
        hdr.head_bias_bytes = optc::kPleNgramHeads * optc::kOpNg3HeadDim * sizeof(uint16_t); // 5120 B
        hdr.multipliers[0] = 23703573157769LL;
        hdr.multipliers[1] = 20109073645365LL;
        hdr.multipliers[2] = 8052911324071LL;
        for (int h = 0; h < optc::kPleNgramHeads; ++h) {
            hdr.head_sizes[h] = static_cast<int64_t>(ng3_rows / optc::kPleNgramHeads);
            hdr.head_offsets[h] = static_cast<int64_t>(h) * hdr.head_sizes[h];
        }
        hdr.header_crc_fnv1a = optc::ple_fnv1a_64(&hdr, offsetof(optc::OpNg3Header, header_crc_fnv1a));
        std::memcpy(ng3_file.data(), &hdr, sizeof(hdr));

        std::vector<uint16_t> exp_bias(optc::kPleNgramHeads * optc::kOpNg3HeadDim);
        for (size_t i = 0; i < exp_bias.size(); ++i) {
            exp_bias[i] = static_cast<uint16_t>(0x3C00u ^ (i * 37u));
        }
        std::memcpy(ng3_file.data() + hdr.head_bias_offset, exp_bias.data(), static_cast<size_t>(hdr.head_bias_bytes));
        for (uint64_t b = 0; b < data_bytes; ++b) {
            ng3_file[static_cast<size_t>(data_off + b)] = expected_byte(data_off + b, ng3_seed);
        }
        {
            std::ofstream out(ng3_guard.path, std::ios::binary | std::ios::trunc);
            REQUIRE(static_cast<bool>(out), "Failed to create temp OPNG3v01 file");
            out.write(reinterpret_cast<const char*>(ng3_file.data()), static_cast<std::streamsize>(ng3_file.size()));
            REQUIRE(static_cast<bool>(out), "Failed to write temp OPNG3v01 file");
        }

        optc::HostPleStore ng3_store;
        std::vector<uint16_t> got_bias;
        optc::DirectNvmeCacheConfig ncfg{};
        ncfg.max_cache_bytes = 4ULL << 20;
        ng3_store.open_ng3_direct_nvme(ng3_guard.path, ncfg, &got_bias);
        REQUIRE(ng3_store.is_direct_nvme() && ng3_store.row_bytes() == kNg3Rb, "OPNG3v01 store state mismatch");
        REQUIRE(got_bias == exp_bias, "OPNG3v01 head_bias mismatch");

        const int32_t toks[4] = {12345, 248044, 67890, 42};
        uint64_t euclid_ids[4 * optc::kPleNgramHeads];
        optc::ple_ngram_row_ids_euclid(ng3_store.params(), toks, 4, optc::PleNgramHistory::start(), euclid_ids);
        std::vector<uint8_t> ng3_out(4 * optc::kPleNgramHeads * kNg3Rb);
        ng3_store.fetch_rows(euclid_ids, 4 * optc::kPleNgramHeads, ng3_out.data());
        for (int i = 0; i < 4 * optc::kPleNgramHeads; ++i) {
            REQUIRE(euclid_ids[i] < ng3_rows, "Euclidean row_id out of bounds");
            const uint64_t off = data_off + euclid_ids[i] * kNg3Rb;
            REQUIRE(verify_row_cpu(ng3_out.data() + static_cast<size_t>(i) * kNg3Rb, off, kNg3Rb, ng3_seed),
                    "OPNG3v01 62B/row fetch bit mismatch");
        }
        std::printf("  [PASS] Flash-Next ng3 (62 B/row, 128-shard multi-table + OPNG3v01 .ple + head_bias + euclid hash) 100%% bit-exact\n");
    }
}

// ============================================================================
// Suite 2: Batch Deduplication & 4 KiB Sector Coalescing
// ============================================================================
static void run_suite2_batch_dedup(const std::string& main_path, uint64_t main_bytes, uint64_t main_seed) {
    std::printf("\n[Suite 2] Intra-Batch Deduplication & 4 KiB Sector Coalescing (T=2048)\n");
    const size_t rb = 2048;
    const uint64_t total_rows = main_bytes / rb;

    optc::DirectNvmeCacheConfig cfg{};
    cfg.max_cache_bytes = 32ULL << 20;
    cfg.row_bytes = rb;
    cfg.io_queue_depth = 64;

    optc::DirectNvmePleStore store;
    store.open_flat(main_path, 0, total_rows, cfg);

    // Build T=2048 batch with exactly 400 unique row IDs (5.12x duplication, realistic prefill burst)
    std::mt19937_64 rng(777);
    std::vector<uint64_t> unique_pool(400);
    // Space them far apart (> 128 KiB) to isolate dedup first
    for (size_t i = 0; i < 400; ++i) {
        unique_pool[i] = (i * 197ULL + 13ULL) % total_rows;
    }
    std::vector<uint64_t> batch(2048);
    for (size_t i = 0; i < 2048; ++i) {
        batch[i] = unique_pool[i % 400];
    }
    std::shuffle(batch.begin(), batch.end(), rng);

    std::vector<uint8_t> dst(batch.size() * rb);
    store.fetch_rows(batch.data(), static_cast<int>(batch.size()), dst.data());
    auto st = store.stats();
    REQUIRE(st.cache_misses == 2048, "Expected 2048 cold misses");
    REQUIRE(st.unique_nvme_rows == 400, "Expected exactly 400 unique NVMe rows");
    REQUIRE(st.batch_dedup_saved == 1648, "Expected 1648 deduplicated reads");
    REQUIRE(st.nvme_read_ops <= 400, "Expected <= 400 NVMe read ops");

    for (size_t i = 0; i < batch.size(); ++i) {
        REQUIRE(verify_row_cpu(dst.data() + i * rb, batch[i] * rb, rb, main_seed),
                "Bit mismatch on deduplicated T=2048 batch");
    }

    // Re-run identical batch -> 100% cache hit, 0 new NVMe reads!
    const uint64_t ops_before = st.nvme_read_ops;
    store.fetch_rows(batch.data(), static_cast<int>(batch.size()), dst.data());
    auto st2 = store.stats();
    REQUIRE(st2.nvme_read_ops == ops_before, "Expected 0 NVMe reads on warm duplicate batch");
    REQUIRE(st2.cache_hits == 2048, "Expected 2048 cache hits on second pass");

    // Sector coalescing test: 64 contiguous 2048 B rows (= 128 KiB) should coalesce into <= 2 reads (64 KiB max span)!
    store.clear_cache();
    store.reset_stats();
    std::vector<uint64_t> contig(64);
    for (size_t i = 0; i < 64; ++i) contig[i] = 1000 + i;
    std::vector<uint8_t> contig_dst(64 * rb);
    store.fetch_rows(contig.data(), 64, contig_dst.data());
    auto st3 = store.stats();
    REQUIRE(st3.nvme_read_ops <= 2, "Expected 64 contiguous 2 KiB rows to coalesce into <= 2 NVMe reads");
    for (size_t i = 0; i < 64; ++i) {
        REQUIRE(verify_row_cpu(contig_dst.data() + i * rb, contig[i] * rb, rb, main_seed),
                "Bit mismatch on coalesced contiguous batch");
    }

    std::printf("  [PASS] T=2048 dedup: 2048 reqs -> %llu unique NVMe rows (%llu saved, %llu ops); "
                "64 contiguous rows coalesced into %llu NVMe ops\n",
                static_cast<unsigned long long>(st.unique_nvme_rows),
                static_cast<unsigned long long>(st.batch_dedup_saved),
                static_cast<unsigned long long>(st.nvme_read_ops),
                static_cast<unsigned long long>(st3.nvme_read_ops));
}

// ============================================================================
// Suite 3: 2-Bit CLOCK-Sweep Eviction Under 2.5x Over-Subscription & Strict Cap
// ============================================================================
static void run_suite3_clock_eviction(const std::string& main_path, uint64_t main_bytes, uint64_t main_seed) {
    std::printf("\n[Suite 3] 2-Bit CLOCK-Sweep Eviction (2.5x Over-Subscription + Scan Resistance + Tiny-Cache Edge)\n");
    const size_t rb = 2048;
    const uint64_t total_rows = main_bytes / rb;

    optc::DirectNvmeCacheConfig cfg{};
    cfg.max_cache_bytes = 16ULL << 20; // 16 MiB strict budget (~7,500 rows)
    cfg.row_bytes = rb;
    cfg.io_queue_depth = 32;

    optc::DirectNvmePleStore store;
    store.open_flat(main_path, 0, total_rows, cfg);
    const size_t cap = store.cache_capacity_rows();
    REQUIRE(cap > 1000 && cap < 9000, "Unexpected cache capacity for 16 MiB / 2048 B");
    REQUIRE(store.cache_allocated_bytes() <= cfg.max_cache_bytes, "Allocated bytes exceeded 16 MiB budget");

    // 1) Pin a hot set of 1000 rows by accessing them 4 times each (elevates CLOCK ref -> 3!)
    const size_t n_hot = 1000;
    std::vector<uint64_t> hot_ids(n_hot);
    for (size_t i = 0; i < n_hot; ++i) hot_ids[i] = i * 7ULL;
    std::vector<uint8_t> buf(std::max<size_t>(n_hot, 2048) * rb);
    for (int rep = 0; rep < 4; ++rep) {
        store.fetch_rows(hot_ids.data(), static_cast<int>(n_hot), buf.data());
    }

    // 2) Stream 2.5x cache capacity of unique one-hit-wonder cold rows!
    const size_t n_cold = (cap * 5) / 2;
    for (size_t off = 0; off < n_cold; off += 512) {
        const size_t cnt = std::min<size_t>(512, n_cold - off);
        std::vector<uint64_t> cold_ids(cnt);
        for (size_t i = 0; i < cnt; ++i) {
            cold_ids[i] = 20000ULL + off + i;
        }
        store.fetch_rows(cold_ids.data(), static_cast<int>(cnt), buf.data());
        for (size_t i = 0; i < cnt; ++i) {
            REQUIRE(verify_row_cpu(buf.data() + i * rb, cold_ids[i] * rb, rb, main_seed),
                    "Bit mismatch during 2.5x CLOCK eviction stream");
        }
    }

    auto st_mid = store.stats();
    REQUIRE(st_mid.evictions > cap, "Expected substantial CLOCK evictions under 2.5x over-subscription");
    REQUIRE(st_mid.cache_used_rows <= cap, "Cache used rows exceeded capacity");

    // 3) Re-probe hot set: 2-bit CLOCK probation should protect hot rows from 2.5x cold scan!
    store.reset_stats();
    store.fetch_rows(hot_ids.data(), static_cast<int>(n_hot), buf.data());
    auto st_hot = store.stats();
    const double hot_retained = st_hot.hit_rate();
    for (size_t i = 0; i < n_hot; ++i) {
        REQUIRE(verify_row_cpu(buf.data() + i * rb, hot_ids[i] * rb, rb, main_seed),
                "Bit mismatch on hot set re-probe after eviction");
    }
    REQUIRE(hot_retained >= 0.90, "Expected >= 90% hot-set retention after 2.5x cold scan");

    // 4) Extreme edge case: single batch count (512) > cache_capacity_rows (~180)
    {
        optc::DirectNvmeCacheConfig tiny{};
        tiny.max_cache_bytes = 512ULL << 10; // 512 KiB
        tiny.row_bytes = rb;
        tiny.io_queue_depth = 16;
        optc::DirectNvmePleStore tiny_store;
        tiny_store.open_flat(main_path, 0, total_rows, tiny);
        REQUIRE(tiny_store.cache_allocated_bytes() <= tiny.max_cache_bytes, "Tiny cache exceeded budget");
        REQUIRE(tiny_store.cache_capacity_rows() < 512, "Expected tiny cache capacity < 512 rows");

        std::vector<uint64_t> ids(512);
        for (size_t i = 0; i < 512; ++i) ids[i] = 50000ULL + i * 3ULL;
        std::vector<uint8_t> tiny_dst(512 * rb);
        tiny_store.fetch_rows(ids.data(), 512, tiny_dst.data());
        for (size_t i = 0; i < 512; ++i) {
            REQUIRE(verify_row_cpu(tiny_dst.data() + i * rb, ids[i] * rb, rb, main_seed),
                    "Bit mismatch when single batch exceeds cache capacity");
        }
    }

    std::printf("  [PASS] 16 MiB cap (cap=%zu rows, alloc=%.2f MiB): %llu evictions under 2.5x cold scan, "
                "hot retention=%.1f%%, batch>cap bit-exact\n",
                cap,
                static_cast<double>(store.cache_allocated_bytes()) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(st_mid.evictions),
                hot_retained * 100.0);
}

// ============================================================================
// Suite 4: Concurrent Multi-Thread Direct NVMe Reads (8 Threads)
// ============================================================================
static void run_suite4_multithread(const std::string& main_path, uint64_t main_bytes, uint64_t main_seed) {
    std::printf("\n[Suite 4] Concurrent Multi-Thread Reads (8 threads x 200 batches)\n");
    const size_t rb = 2048;
    const uint64_t total_rows = main_bytes / rb;

    optc::DirectNvmeCacheConfig cfg{};
    cfg.max_cache_bytes = 32ULL << 20;
    cfg.row_bytes = rb;
    cfg.io_queue_depth = 32;
    cfg.num_shards = 64;

    optc::DirectNvmePleStore store;
    store.open_flat(main_path, 0, total_rows, cfg);

    constexpr int kThreads = 8;
    constexpr int kBatches = 200;
    constexpr int kBatchRows = 64;
    std::atomic<uint64_t> mismatch_count{0};
    std::atomic<bool> threw{false};

    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            try {
                std::mt19937_64 rng(9000ULL + static_cast<uint64_t>(t) * 1337ULL);
                std::uniform_int_distribution<uint64_t> hot_dist(0, 1023);
                std::uniform_int_distribution<uint64_t> cold_dist(0, total_rows - 1);
                std::vector<uint64_t> ids(kBatchRows);
                std::vector<uint8_t> dst(kBatchRows * rb);

                for (int b = 0; b < kBatches; ++b) {
                    for (int i = 0; i < kBatchRows; ++i) {
                        ids[i] = ((rng() & 3ULL) != 0ULL) ? hot_dist(rng) : cold_dist(rng);
                    }
                    store.fetch_rows(ids.data(), kBatchRows, dst.data());
                    for (int i = 0; i < kBatchRows; ++i) {
                        if (!verify_row_cpu(dst.data() + static_cast<size_t>(i) * rb, ids[i] * rb, rb, main_seed)) {
                            mismatch_count.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "Thread %d exception: %s\n", t, ex.what());
                threw.store(true, std::memory_order_release);
            }
        });
    }
    for (auto& w : workers) w.join();

    REQUIRE(!threw.load(), "Exception thrown during multi-threaded fetch_rows");
    REQUIRE(mismatch_count.load() == 0, "Bit mismatch during multi-threaded fetch_rows");
    auto st = store.stats();
    std::printf("  [PASS] 8 threads x %d rows = %llu lookups, 0 mismatches (hit_rate=%.1f%%, nvme_ops=%llu)\n",
                kBatches * kBatchRows,
                static_cast<unsigned long long>(st.lookups),
                st.hit_rate() * 100.0,
                static_cast<unsigned long long>(st.nvme_read_ops));
}

// ============================================================================
// Suite 5: Double-Buffered Async Pinned H2D Staging & GPU Bit-Exact Verification
// ============================================================================
static void run_suite5_async_h2d_gpu(const std::string& main_path, uint64_t main_bytes, uint64_t main_seed) {
    std::printf("\n[Suite 5] Double-Buffered Async Pinned H2D Staging + GPU Kernel Verification\n");
    const size_t rb = 2048;
    const uint64_t base_off = 517; // intentionally unaligned!
    const uint64_t total_rows = (main_bytes - base_off) / rb;

    optc::DirectNvmeCacheConfig cfg{};
    cfg.max_cache_bytes = 64ULL << 20;
    cfg.row_bytes = rb;
    cfg.io_queue_depth = 64;
    cfg.staging_max_rows = 2048;

    optc::HostPleStore host_store;
    host_store.open_direct_nvme(main_path, base_off, total_rows, cfg);

    cudaStream_t stream = nullptr;
    NVME_CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    constexpr int kMaxT = 2048;
    uint8_t*  d_rows[2] = {nullptr, nullptr};
    uint64_t* d_ids[2]  = {nullptr, nullptr};
    uint32_t* d_err     = nullptr;
    for (int s = 0; s < 2; ++s) {
        NVME_CK(cudaMalloc(&d_rows[s], static_cast<size_t>(kMaxT) * rb));
        NVME_CK(cudaMalloc(&d_ids[s], static_cast<size_t>(kMaxT) * sizeof(uint64_t)));
    }
    NVME_CK(cudaMalloc(&d_err, sizeof(uint32_t)));
    NVME_CK(cudaMemset(d_err, 0, sizeof(uint32_t)));

    std::mt19937_64 rng(424242ULL);
    std::uniform_int_distribution<uint64_t> dist(0, total_rows - 1);

    // Fire 16 back-to-back overlapping double-buffered batches across T={1, 16, 512, 2048} (cold + warm!)
    const int sizes[] = {1, 16, 512, 2048, 2048, 16, 1, 512};
    std::vector<uint64_t> h_ids[2];
    for (int step = 0; step < 16; ++step) {
        const int slot = step & 1;
        const int T = sizes[step % 8];
        h_ids[slot].resize(static_cast<size_t>(T));
        for (int i = 0; i < T; ++i) {
            // Mix hot and cold rows + duplicates
            h_ids[slot][i] = (step >= 8 && (i & 1) == 0) ? static_cast<uint64_t>(i % 256) : dist(rng);
        }

        // Async pinned host gather + H2D DMA on stream
        host_store.fetch_rows_async_h2d(h_ids[slot].data(), T, d_rows[slot], stream);
        NVME_CK(cudaMemcpyAsync(
            d_ids[slot], h_ids[slot].data(),
            static_cast<size_t>(T) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));

        verify_rows_gpu_kernel<<<T, 256, 0, stream>>>(
            d_rows[slot], d_ids[slot], T, base_off, rb, main_seed, d_err);
    }

    NVME_CK(cudaStreamSynchronize(stream));
    host_store.nvme_store().sync_pinned_staging();

    uint32_t h_err = 0;
    NVME_CK(cudaMemcpy(&h_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    REQUIRE(h_err == 0, "GPU bit-exact verification found mismatched bytes in fetch_rows_async_h2d");

    for (int s = 0; s < 2; ++s) {
        cudaFree(d_rows[s]);
        cudaFree(d_ids[s]);
    }
    cudaFree(d_err);
    cudaStreamDestroy(stream);

    auto st = host_store.nvme_cache_stats();
    std::printf("  [PASS] 16 overlapped double-buffered async H2D batches (T=1..2048): 0 GPU byte mismatches "
                "(pinned_staging=%.1f MiB)\n",
                static_cast<double>(st.pinned_staging_bytes) / (1024.0 * 1024.0));
}

// ============================================================================
// Suite 6: Zipfian Latency (T=1, 16, 2048), Cold NVMe Throughput on C: SN850,
//          Default 2.0 GiB Budget Check & Process Working Set Proof
// ============================================================================
static void run_suite6_microbench_and_ram_bound(
    const std::string& main_path,
    uint64_t main_bytes,
    uint64_t main_seed
) {
    std::printf("\n[Suite 6] C: NVMe Microbenchmark (Zipf Latency T=1/16/2048, Cold NVMe BW, RAM Ceiling)\n");
    const size_t rb = 2048;
    const uint64_t total_rows = main_bytes / rb;

    // 6A) Prove default 2.0 GiB config strictly stays <= 2.0 GiB and holds ~1M 2048B rows
    {
        optc::DirectNvmeCacheConfig def_cfg{}; // default: 2.0 GiB, 2048 B rows
        optc::DirectNvmePleStore big_store;
        big_store.open_flat(main_path, 0, total_rows, def_cfg);
        const size_t alloc_b = big_store.cache_allocated_bytes();
        const size_t cap_r   = big_store.cache_capacity_rows();
        REQUIRE(alloc_b <= (2ULL << 30), "Default 2.0 GiB config exceeded 2.0 GiB ceiling!");
        REQUIRE(cap_r >= 950000ULL, "Expected ~1M cached 2048B rows in 2.0 GiB budget");
        std::printf("  [PASS] Default 2.0 GiB config: capacity=%zu rows (~%.2fM), allocated=%.3f GiB (<= 2.000 GiB STRICT)\n",
                    cap_r,
                    static_cast<double>(cap_r) / 1e6,
                    static_cast<double>(alloc_b) / static_cast<double>(1ULL << 30));
    }

    // 6B) Bounded 64 MiB cache on 256 MiB..1 GiB unbuffered C: NVMe file:
    //     Prove RSS stays bounded even after streaming 100% of the file cold!
    const size_t rss_before = current_process_rss_bytes();

    optc::DirectNvmeCacheConfig cfg{};
    cfg.max_cache_bytes = 64ULL << 20; // 64 MiB strict cap (4x..16x smaller than file!)
    cfg.row_bytes = rb;
    cfg.io_queue_depth = 64;

    optc::DirectNvmePleStore store;
    store.open_flat(main_path, 0, total_rows, cfg);
    REQUIRE(store.cache_allocated_bytes() <= cfg.max_cache_bytes, "64 MiB cache exceeded budget");

    // Cold random-miss NVMe throughput (T=2048 batches of unique random rows, clearing cache each batch)
    std::mt19937_64 rng(314159ULL);
    std::uniform_int_distribution<uint64_t> full_dist(0, total_rows - 1);
    std::vector<uint64_t> cold_ids(2048);
    std::vector<uint8_t>  dst(2048 * rb);

    constexpr int kColdBatches = 16;
    double cold_total_ms = 0.0;
    uint64_t cold_unique_rows = 0;
    uint64_t cold_read_ops = 0;
    uint64_t cold_bytes_disk = 0;

    for (int b = 0; b < kColdBatches; ++b) {
        store.clear_cache();
        store.reset_stats();
        for (int i = 0; i < 2048; ++i) cold_ids[i] = full_dist(rng);

        auto t0 = std::chrono::steady_clock::now();
        store.fetch_rows(cold_ids.data(), 2048, dst.data());
        auto t1 = std::chrono::steady_clock::now();

        cold_total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        auto st = store.stats();
        cold_unique_rows += st.unique_nvme_rows;
        cold_read_ops    += st.nvme_read_ops;
        cold_bytes_disk  += st.nvme_bytes_read;

        // Spot-check bit-exactness
        REQUIRE(verify_row_cpu(dst.data(), cold_ids[0] * rb, rb, main_seed), "Cold bench spot check failed");
        REQUIRE(verify_row_cpu(dst.data() + 2047ULL * rb, cold_ids[2047] * rb, rb, main_seed), "Cold bench spot check failed");
    }

    const double cold_sec = cold_total_ms * 1e-3;
    const double cold_rows_per_s = static_cast<double>(cold_unique_rows) / cold_sec;
    const double cold_iops = static_cast<double>(cold_read_ops) / cold_sec;
    const double cold_mb_s = (static_cast<double>(cold_bytes_disk) / (1024.0 * 1024.0)) / cold_sec;
    const double cold_payload_mb_s = (static_cast<double>(cold_unique_rows * rb) / (1024.0 * 1024.0)) / cold_sec;

    // Stream an additional full scan of the file through the 64 MiB cache to verify RSS never balloons
    {
        const uint64_t stride = std::max<uint64_t>(1, total_rows / 65536ULL);
        std::vector<uint64_t> scan_ids(1024);
        for (uint64_t r = 0; r < total_rows; r += stride * 1024ULL) {
            int cnt = 0;
            for (int i = 0; i < 1024 && (r + static_cast<uint64_t>(i) * stride) < total_rows; ++i) {
                scan_ids[i] = r + static_cast<uint64_t>(i) * stride;
                cnt++;
            }
            store.fetch_rows(scan_ids.data(), cnt, dst.data());
        }
    }
    const size_t rss_after_scan = current_process_rss_bytes();
    const double rss_delta_mb = (rss_after_scan > rss_before)
        ? static_cast<double>(rss_after_scan - rss_before) / (1024.0 * 1024.0)
        : 0.0;

    // Zipfian (alpha=1.20, matching BPE token/n-gram skew) warmup + steady-state hot-hit latency for T=1, T=16, T=2048
    store.clear_cache();
    store.reset_stats();
    ZipfSampler zipf(total_rows, 1.20);

    // Warm up Zipfian working set (200k lookups)
    std::vector<uint64_t> warm_ids(2048);
    for (int iter = 0; iter < 100; ++iter) {
        for (int i = 0; i < 2048; ++i) warm_ids[i] = zipf.sample(rng);
        store.fetch_rows(warm_ids.data(), 2048, dst.data());
    }

    // Measure Zipfian hit rate & latency across T=1, T=16, T=2048
    auto bench_zipf = [&](int T, int iters, double& out_p50_us, double& out_p99_us, double& out_hit_rate) {
        store.reset_stats();
        std::vector<double> lat_us;
        lat_us.reserve(static_cast<size_t>(iters));
        std::vector<uint64_t> ids(static_cast<size_t>(T));
        for (int it = 0; it < iters; ++it) {
            for (int i = 0; i < T; ++i) ids[i] = zipf.sample(rng);
            auto t0 = std::chrono::steady_clock::now();
            store.fetch_rows(ids.data(), T, dst.data());
            auto t1 = std::chrono::steady_clock::now();
            lat_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        auto st = store.stats();
        out_p50_us = percentile_us(lat_us, 0.50);
        out_p99_us = percentile_us(lat_us, 0.99);
        out_hit_rate = st.hit_rate();
    };

    double t1_p50 = 0, t1_p99 = 0, t1_hr = 0;
    double t16_p50 = 0, t16_p99 = 0, t16_hr = 0;
    double t2048_p50 = 0, t2048_p99 = 0, t2048_hr = 0;
    bench_zipf(1,    5000, t1_p50,    t1_p99,    t1_hr);
    bench_zipf(16,   1000, t16_p50,   t16_p99,   t16_hr);
    bench_zipf(2048, 50,   t2048_p50, t2048_p99, t2048_hr);

    // Pure hot-row latency (100% cache hit, T=1, T=16, T=2048)
    auto bench_pure_hot = [&](int T, int iters, double& out_p50_us) {
        std::vector<uint64_t> ids(static_cast<size_t>(T));
        for (int i = 0; i < T; ++i) ids[i] = static_cast<uint64_t>(i % 256);
        store.fetch_rows(ids.data(), T, dst.data()); // ensure resident
        const int inner = (T == 1) ? 100 : 1;
        std::vector<double> lat_us;
        lat_us.reserve(static_cast<size_t>(iters));
        for (int it = 0; it < iters; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < inner; ++r) {
                store.fetch_rows(ids.data(), T, dst.data());
            }
            auto t1 = std::chrono::steady_clock::now();
            lat_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(inner));
        }
        out_p50_us = percentile_us(lat_us, 0.50);
    };
    double hot1_p50 = 0, hot16_p50 = 0, hot2048_p50 = 0;
    bench_pure_hot(1,    500,   hot1_p50);
    bench_pure_hot(16,   2000,  hot16_p50);
    bench_pure_hot(2048, 100,   hot2048_p50);

    std::printf("  Cold NVMe Random-Miss (QD=64, T=2048 x %d, file=%.0f MiB, direct_io=%d):\n"
                "    %.0f rows/s | %.0f IOPS | %.1f MB/s raw NVMe (%.1f MB/s payload)\n",
                kColdBatches,
                static_cast<double>(main_bytes) / (1024.0 * 1024.0),
                store.direct_io_active() ? 1 : 0,
                cold_rows_per_s, cold_iops, cold_mb_s, cold_payload_mb_s);
    std::printf("  Zipf(alpha=1.20, 64 MiB cache / %.0f MiB file):\n"
                "    T=1   : hit=%.2f%% | p50=%.2f us | p99=%.2f us (pure-hot p50=%.3f us)\n"
                "    T=16  : hit=%.2f%% | p50=%.2f us | p99=%.2f us (pure-hot p50=%.2f us)\n"
                "    T=2048: hit=%.2f%% | p50=%.1f us | p99=%.1f us (pure-hot p50=%.1f us)\n",
                static_cast<double>(main_bytes) / (1024.0 * 1024.0),
                t1_hr * 100.0, t1_p50, t1_p99, hot1_p50,
                t16_hr * 100.0, t16_p50, t16_p99, hot16_p50,
                t2048_hr * 100.0, t2048_p50, t2048_p99, hot2048_p50);
    std::printf("  Host RAM Bound Proof:\n"
                "    cache_allocated=%.2f MiB (cap=64.00 MiB) | process_rss_delta=%.2f MiB (before=%.1f MiB -> after=%.1f MiB)\n",
                static_cast<double>(store.cache_allocated_bytes()) / (1024.0 * 1024.0),
                rss_delta_mb,
                static_cast<double>(rss_before) / (1024.0 * 1024.0),
                static_cast<double>(rss_after_scan) / (1024.0 * 1024.0));

    REQUIRE(hot1_p50 < 50.0, "Hot-row T=1 latency exceeded 50 us target!");
    REQUIRE(t1_p50 < 50.0, "Zipf T=1 median latency exceeded 50 us target!");
    REQUIRE(t1_hr >= 0.90, "Expected Zipf hit rate >= 90%");
    REQUIRE(rss_delta_mb < 128.0, "Process RSS delta exceeded 2x cache cap (possible page-cache or leak bloat!)");
}

// ============================================================================
// Suite 7: Wave F1 DirectNvmeAsyncPrefetcher (Zero-CV Spin-Park + Split Root/Children)
//          & Frequency-Seeded CLOCK Pre-Warm (`warm_top_rows` / `warm_vocab_unigrams`)
// ============================================================================
static void run_suite7_async_prefetcher_and_prewarm(
    const std::string& main_path,
    uint64_t main_bytes,
    uint64_t main_seed
) {
    std::printf("\n[Suite 7] Wave F1 DirectNvmeAsyncPrefetcher (Split Root+Children, <1us Wake) & CLOCK Pre-Warm\n");
    constexpr size_t kNg3Rb = optc::kOpNg3RowBytes; // 62 B
    const uint64_t base_off = 8192;
    const uint64_t total_rows = (main_bytes - base_off) / kNg3Rb;

    optc::PleHashParams hp{};
    hp.multipliers[0] = 23703573157769LL;
    hp.multipliers[1] = 20109073645365LL;
    hp.multipliers[2] = 8052911324071LL;
    hp.eos = optc::kQwen4EosToken;
    hp.total_rows = total_rows;
    hp.shard_rows = total_rows / optc::kPleShards;
    const uint64_t per_head = total_rows / optc::kPleNgramHeads;
    for (int h = 0; h < optc::kPleNgramHeads; ++h) {
        hp.head_sizes[h] = static_cast<int64_t>(per_head);
        hp.head_offsets[h] = static_cast<int64_t>(h) * hp.head_sizes[h];
    }
    hp.valid = true;

    optc::DirectNvmeCacheConfig cfg{};
    cfg.max_cache_bytes   = 32ULL << 20;
    cfg.row_bytes         = kNg3Rb;
    cfg.io_queue_depth    = 128;
    cfg.io_submit_threads = 4;
    cfg.io_spin_us        = 2000;

    optc::HostPleStore host_store;
    host_store.open_direct_nvme(main_path, base_off, total_rows, cfg, hp);
    REQUIRE(host_store.nvme_store().compact_32bit_keys_active(), "Expected 32-bit compact keys active");
    REQUIRE(host_store.nvme_store().cache_allocated_bytes() <= cfg.max_cache_bytes, "Cache alloc exceeded 32 MiB");

    // 7A) Pre-warm top unigrams + common bigrams and verify 100% cache hit & sub-us latency
    const int32_t hot_toks[16] = {11, 13, 198, 220, 256, 257, 260, 279, 300, 311, 323, 374, 419, 458, 512, 640};
    const size_t warmed = host_store.warm_vocab_unigrams(hot_toks, 16, hot_toks, 16, /*use_euclid=*/true, /*ref=*/2);
    REQUIRE(warmed > 0, "Expected warm_vocab_unigrams to warm > 0 rows");
    REQUIRE(host_store.nvme_store().cache_allocated_bytes() <= cfg.max_cache_bytes, "Prewarm exceeded cache cap");

    // Verify warmed unigram `(hot_toks[0], EOS, EOS)` hits 100% with 0 NVMe reads and is bit-exact!
    {
        uint64_t rids[16];
        optc::ple_ngram_row_ids_euclid(hp, &hot_toks[0], 1, optc::PleNgramHistory::start(hp.eos), rids);
        const uint64_t reads_before = host_store.nvme_cache_stats().nvme_read_ops;
        std::vector<uint8_t> dst(16 * kNg3Rb);
        host_store.fetch_rows(rids, 16, dst.data());
        REQUIRE(host_store.nvme_cache_stats().nvme_read_ops == reads_before, "Warmed unigram unexpectedly missed NVMe");
        for (int h = 0; h < 16; ++h) {
            REQUIRE(verify_row_cpu(dst.data() + static_cast<size_t>(h) * kNg3Rb, base_off + rids[h] * kNg3Rb, kNg3Rb, main_seed),
                    "Warmed unigram bit mismatch");
        }
    }

    // Background warmer smoke + clean cancel
    {
        std::vector<uint64_t> bg_ids(2048);
        for (size_t i = 0; i < bg_ids.size(); ++i) bg_ids[i] = (i * 97ULL + 5ULL) % total_rows;
        host_store.start_background_warm_rows(std::move(bg_ids), 2);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        host_store.stop_background_warm();
        REQUIRE(!host_store.nvme_store().is_background_warming(), "Background warmer did not stop cleanly");
    }

    // 7B) DirectNvmeAsyncPrefetcher: linear T=8, Split Root + Children Tree B=8, hot wake (< 20 us), idle park + CV wake
    optc::DirectNvmeAsyncPrefetcher prefetcher;
    optc::DirectNvmeAsyncPrefetcher::Config pcfg{};
    pcfg.spin_us = 2000; // 2 ms active spin then 0% CPU park
    pcfg.use_euclid_mod = true;
    host_store.start_async_prefetcher(prefetcher, pcfg);
    REQUIRE(prefetcher.is_running(), "DirectNvmeAsyncPrefetcher failed to start");

    // Linear T=8 bit-exactness
    {
        const int32_t toks[8] = {101, 202, 303, 404, 505, 606, 707, 808};
        const optc::PleNgramHistory hist{999, 888};
        std::vector<uint8_t> ref_buf(8 * 16 * kNg3Rb, 0);
        std::vector<uint8_t> async_buf(8 * 16 * kNg3Rb, 0xCC);
        uint64_t ref_ids[8 * 16];
        optc::ple_ngram_row_ids_euclid(hp, toks, 8, hist, ref_ids);
        host_store.fetch_rows(ref_ids, 8 * 16, ref_buf.data());

        std::atomic<uint32_t> ready{0};
        const uint64_t tk = prefetcher.submit_ng3_tokens(toks, 8, hist, async_buf.data(), &ready, 42u);
        prefetcher.wait_ticket(tk);
        REQUIRE(ready.load(std::memory_order_acquire) == 42u, "ready_flag_ptr not updated to expected value");
        REQUIRE(std::memcmp(ref_buf.data(), async_buf.data(), ref_buf.size()) == 0,
                "DirectNvmeAsyncPrefetcher linear T=8 bit mismatch");
    }

    // Split Root + Children Tree B=8 bit-exactness (Branching tree!)
    {
        // Tree topology: 0=root, 1->0, 2->0, 3->1, 4->1, 5->2, 6->3, 7->5
        const int32_t tree_toks[8]    = {1201, 2302, 3403, 4504, 5605, 6706, 7807, 8908};
        const int32_t tree_parents[8] = {-1, 0, 0, 1, 1, 2, 3, 5};
        const optc::PleNgramHistory hist{7777, 6666};

        // Compute ground-truth tree rows synchronously
        std::vector<uint8_t> ref_buf(8 * 16 * kNg3Rb, 0);
        uint64_t ref_ids[8 * 16];
        for (int u = 0; u < 8; ++u) {
            const int p1 = tree_parents[u];
            const int32_t prev1 = (p1 < 0) ? hist.prev1 : tree_toks[p1];
            const int32_t prev2 = (p1 < 0) ? hist.prev2 : ((tree_parents[p1] < 0) ? hist.prev1 : tree_toks[tree_parents[p1]]);
            optc::ple_ngram_row_ids_euclid(hp, &tree_toks[u], 1, optc::PleNgramHistory{prev1, prev2}, ref_ids + u * 16);
        }
        host_store.fetch_rows(ref_ids, 8 * 16, ref_buf.data());

        // Clear cache so both root & children exercise real Direct NVMe reads!
        host_store.nvme_store().clear_cache();
        std::vector<uint8_t> split_buf(8 * 16 * kNg3Rb, 0xEE);
        std::atomic<uint32_t> root_flag{0};
        std::atomic<uint32_t> child_flag{0};
        volatile uint32_t mapped_ack = 0;

        // Phase 1: submit root immediately (while Drafter 5L would run)
        const uint64_t tk_root = prefetcher.submit_ng3_root(tree_toks[0], hist, split_buf.data(), &root_flag, 1u);
        prefetcher.wait_ticket(tk_root);
        REQUIRE(root_flag.load(std::memory_order_acquire) == 1u, "Root ready flag not set");

        // Phase 2: submit ONLY the B-1 = 7 drafted children (`start_idx = 1`)
        const uint64_t tk_child = prefetcher.submit_ng3_tree_tokens(
            tree_toks, tree_parents, 8, hist, split_buf.data(), &child_flag, 7u, /*start_idx=*/1, &mapped_ack);
        prefetcher.wait_ticket(tk_child);
        REQUIRE(child_flag.load(std::memory_order_acquire) == 7u, "Children ready flag not set");
        REQUIRE(mapped_ack == 7u, "Volatile mapped ack_seq not updated");
        REQUIRE(std::memcmp(ref_buf.data(), split_buf.data(), ref_buf.size()) == 0,
                "Split Root + Children Tree B=8 bit mismatch vs synchronous reference");
    }

    // Measure hot lock-free wakeup latency (warm 1-row hits back-to-back within 2 ms spin window)
    std::vector<double> wake_us;
    wake_us.reserve(64);
    {
        std::vector<uint8_t> tmp(16 * kNg3Rb);
        std::atomic<uint32_t> flag{0};
        for (int it = 0; it < 64; ++it) {
            flag.store(0, std::memory_order_relaxed);
            const uint64_t tk = prefetcher.submit_ng3_root(hot_toks[0], optc::PleNgramHistory::start(hp.eos), tmp.data(), &flag, 1u);
            prefetcher.wait_ticket(tk);
            if (it >= 4) wake_us.push_back(prefetcher.stats().last_wakeup_us);
        }
    }
    const double wake_p50 = percentile_us(wake_us, 0.50);
    const auto st_hot = prefetcher.stats();
    REQUIRE(st_hot.hot_wakeups >= 50, "Expected lock-free hot wakeups during active spin");
    REQUIRE(wake_p50 < 20.0, "Hot async prefetcher wakeup exceeded 20 us!");

    // Park test: sleep > 2 ms spin_us so worker enters 0% CPU CV sleep, then verify clean CV wakeup!
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        std::vector<uint8_t> tmp(16 * kNg3Rb);
        std::atomic<uint32_t> flag{0};
        const uint64_t tk = prefetcher.submit_ng3_root(hot_toks[0], optc::PleNgramHistory::start(hp.eos), tmp.data(), &flag, 99u);
        prefetcher.wait_ticket(tk);
        REQUIRE(flag.load(std::memory_order_acquire) == 99u, "Post-park CV wakeup failed");
    }
    const auto st_after_park = prefetcher.stats();

    // Wave F2: Verify zero-queue-hop inline fast-paths (fetch_ng3_tokens_inline, fetch_ng3_tree_tokens_inline,
    // fetch_row_ids_inline, and HostPleStore::fetch_ng3_tokens_inline) are 100% bit-exact!
    {
        const int32_t tree_toks[8]    = {1201, 2302, 3403, 4504, 5605, 6706, 7807, 8908};
        const int32_t tree_parents[8] = {-1, 0, 0, 1, 1, 2, 3, 5};
        const optc::PleNgramHistory hist{7777, 6666};

        std::vector<uint8_t> ref_lin(8 * 16 * kNg3Rb, 0);
        uint64_t lin_ids[8 * 16];
        optc::ple_ngram_row_ids_euclid(hp, tree_toks, 8, hist, lin_ids);
        host_store.fetch_rows(lin_ids, 8 * 16, ref_lin.data());

        std::vector<uint8_t> inl_lin(8 * 16 * kNg3Rb, 0xAA);
        std::atomic<uint32_t> f1{0};
        volatile uint32_t v1 = 0;
        prefetcher.fetch_ng3_tokens_inline(tree_toks, 8, hist, inl_lin.data(), &f1, 11u, &v1);
        REQUIRE(f1.load(std::memory_order_acquire) == 11u && v1 == 11u, "fetch_ng3_tokens_inline ready flags mismatch");
        REQUIRE(std::memcmp(ref_lin.data(), inl_lin.data(), ref_lin.size()) == 0,
                "fetch_ng3_tokens_inline bit mismatch");

        std::vector<uint8_t> hs_inl(8 * 16 * kNg3Rb, 0xBB);
        std::atomic<uint32_t> f2{0};
        volatile uint32_t v2 = 0;
        host_store.fetch_ng3_tokens_inline(tree_toks, 8, hist, hs_inl.data(), true, &f2, 22u, &v2);
        REQUIRE(f2.load(std::memory_order_acquire) == 22u && v2 == 22u, "HostPleStore::fetch_ng3_tokens_inline flags mismatch");
        REQUIRE(std::memcmp(ref_lin.data(), hs_inl.data(), ref_lin.size()) == 0,
                "HostPleStore::fetch_ng3_tokens_inline bit mismatch");

        std::vector<uint8_t> inl_raw(8 * 16 * kNg3Rb, 0xCC);
        std::atomic<uint32_t> f3{0};
        prefetcher.fetch_row_ids_inline(lin_ids, 8 * 16, inl_raw.data(), &f3, 33u);
        REQUIRE(f3.load(std::memory_order_acquire) == 33u, "fetch_row_ids_inline ready flag mismatch");
        REQUIRE(std::memcmp(ref_lin.data(), inl_raw.data(), ref_lin.size()) == 0,
                "fetch_row_ids_inline bit mismatch");

        // Split async root + inline children (`start_idx = 1`) tree bit-exactness
        std::vector<uint8_t> ref_tree(8 * 16 * kNg3Rb, 0);
        uint64_t tree_ids[8 * 16];
        for (int u = 0; u < 8; ++u) {
            const int p1 = tree_parents[u];
            const int32_t prev1 = (p1 < 0) ? hist.prev1 : tree_toks[p1];
            const int32_t prev2 = (p1 < 0) ? hist.prev2 : ((tree_parents[p1] < 0) ? hist.prev1 : tree_toks[tree_parents[p1]]);
            optc::ple_ngram_row_ids_euclid(hp, &tree_toks[u], 1, optc::PleNgramHistory{prev1, prev2}, tree_ids + u * 16);
        }
        host_store.fetch_rows(tree_ids, 8 * 16, ref_tree.data());

        host_store.nvme_store().clear_cache();
        std::vector<uint8_t> inl_tree(8 * 16 * kNg3Rb, 0xDD);
        std::atomic<uint32_t> fr{0}, fc{0};
        volatile uint32_t vc = 0;
        prefetcher.submit_ng3_root(tree_toks[0], hist, inl_tree.data(), &fr, 1u);
        prefetcher.fetch_ng3_tree_tokens_inline(tree_toks, tree_parents, 8, hist, inl_tree.data(), &fc, 77u, 1, &vc);
        REQUIRE(fr.load(std::memory_order_acquire) == 1u, "Inline tree did not drain pending async root");
        REQUIRE(fc.load(std::memory_order_acquire) == 77u && vc == 77u, "Inline tree ready flags mismatch");
        REQUIRE(std::memcmp(ref_tree.data(), inl_tree.data(), ref_tree.size()) == 0,
                "Split async root + inline tree children bit mismatch");
        REQUIRE(prefetcher.stats().inline_calls >= 3, "Expected inline_calls stat >= 3");
    }

    prefetcher.stop();
    REQUIRE(!prefetcher.is_running(), "Prefetcher did not stop cleanly");

    std::printf("  [PASS] AsyncPrefetcher + Split Root/Children + Inline Fast-Paths + Pre-Warm (warmed=%zu rows): "
                "100%% bit-exact | hot_wake_p50=%.2f us (hot_wakes=%llu, cv_wakes=%llu)\n",
                warmed, wake_p50,
                static_cast<unsigned long long>(st_after_park.hot_wakeups),
                static_cast<unsigned long long>(st_after_park.cv_wakeups));
}

// ============================================================================
// Suite 8: Wave F2 Paired CTL1 -> CAND -> CTL2 Cold-Miss Latency Microbench
//          Compares Day-1 (1T/QD64), Wave F1 (4T/min_par=24/spin=2ms), and
//          Wave F2 (8T/min_par=8/spin=15ms + zero-queue-hop inline T=1!)
//          Runs on real OPNG3v01 .ple if `--ng3-ple <path>` or `OPTC_NG3_PLE_PATH`
//          is provided (default: self-contained synthetic NVMe file).
// ============================================================================
static void busy_wait_us_local(int us) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto dur = std::chrono::microseconds(us);
    while ((std::chrono::steady_clock::now() - t0) < dur) {
        OPTC_CPU_PAUSE();
    }
}

static void run_suite8_paired_lowlat_nvme_bench(
    const std::string& fallback_path,
    uint64_t fallback_bytes,
    const std::string& ng3_ple_path
) {
    std::printf("\n[Suite 8] Wave F2 Paired CTL1 -> CAND -> CTL2 Low-Latency NVMe PLE Microbench\n");

    std::string real_ple = ng3_ple_path;
    if (real_ple.empty()) {
        if (const char* env_p = std::getenv("OPTC_NG3_PLE_PATH")) {
            if (*env_p) real_ple = env_p;
        }
    }
    bool using_real_ple = false;
    if (!real_ple.empty()) {
        std::ifstream chk(real_ple, std::ios::binary);
        using_real_ple = static_cast<bool>(chk);
    }

    auto open_ng3_bench_store = [&](
        optc::HostPleStore& hs,
        size_t max_mb,
        size_t qd,
        size_t threads,
        size_t min_par,
        size_t spin_us,
        bool compact32
    ) {
        optc::DirectNvmeCacheConfig cfg{};
        cfg.max_cache_bytes        = max_mb << 20;
        cfg.row_bytes              = optc::kOpNg3RowBytes;
        cfg.io_queue_depth         = qd;
        cfg.io_submit_threads      = threads;
        cfg.io_min_parallel_reads  = min_par;
        cfg.io_spin_us             = spin_us;
        cfg.use_compact_32bit_keys = compact32;
        cfg.use_direct_io          = true;
        if (using_real_ple) {
            hs.open_ng3_direct_nvme(real_ple, cfg, nullptr);
        } else {
            const uint64_t total_rows = (fallback_bytes - 8192ULL) / optc::kOpNg3RowBytes;
            hs.open_direct_nvme(fallback_path, 8192ULL, total_rows, cfg);
        }
        hs.nvme_store().warm_io_workers();
    };

    // 8A) Verify default 2.0 GiB Wave F2 ng3 budget (strict <= 2.000 GiB, 8T, min_par=8, compact 32-bit, NOT RAM-resident!)
    {
        optc::HostPleStore ctl_big, cand_big;
        open_ng3_bench_store(ctl_big,  2048,  64, 1, 24,  2000, false);
        open_ng3_bench_store(cand_big, 2048, 128, 8,  8, 15000, true);
        const size_t ctl_cap   = ctl_big.nvme_store().cache_capacity_rows();
        const size_t cand_cap  = cand_big.nvme_store().cache_capacity_rows();
        const size_t cand_al   = cand_big.nvme_store().cache_allocated_bytes();
        REQUIRE(!cand_big.is_ram_resident(), "Default 2.0 GiB mode must NOT auto-enable full-RAM resident!");
        REQUIRE(cand_big.nvme_store().io_min_parallel_reads() == 8, "Expected Wave F2 io_min_parallel_reads == 8");
        REQUIRE(cand_al <= (2ULL << 30), "Wave F2 2.0 GiB ng3 store exceeded 2.000 GiB strict ceiling!");
        REQUIRE(cand_cap > ctl_cap, "Expected compact 32-bit keys to expand 62B ng3 row capacity");
        std::printf("  [PASS] 2.0 GiB ng3 Budget (%s): CTL=%zu rows (%.2fM) -> CAND=%zu rows (%.2fM, +%.1f%%), alloc=%.3f GiB (<=2.000 GiB, lanes=%zu, min_par=%zu)\n",
                    using_real_ple ? "REAL OPNG3v01 .ple" : "synthetic NVMe",
                    ctl_cap, static_cast<double>(ctl_cap) / 1e6,
                    cand_cap, static_cast<double>(cand_cap) / 1e6,
                    100.0 * static_cast<double>(cand_cap - ctl_cap) / static_cast<double>(ctl_cap),
                    static_cast<double>(cand_al) / static_cast<double>(1ULL << 30),
                    cand_big.nvme_store().io_submit_threads(),
                    cand_big.nvme_store().io_min_parallel_reads());
    }

    // 8B) Paired CTL1 (Day-1 1T/QD64) -> CAND (Wave F2 8T/min_par=8/QD128) -> CTL2 on 64 MiB bounded cache
    optc::HostPleStore ctl_store, cand_store;
    open_ng3_bench_store(ctl_store,  64,  64, 1, 24,  2000, false);
    open_ng3_bench_store(cand_store, 64, 128, 8,  8, 15000, true);
    const uint64_t total_rows = cand_store.nvme_store().total_rows();

    struct BenchResult { double p50; double p90; double warm_p50; };
    auto run_cold_bench = [&](optc::HostPleStore& hs, int n_rows, int n_iters, uint64_t seed) -> BenchResult {
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<uint64_t> dist(0, total_rows - 1);
        std::vector<std::vector<uint64_t>> batches(static_cast<size_t>(n_iters), std::vector<uint64_t>(static_cast<size_t>(n_rows)));
        for (int it = 0; it < n_iters; ++it) {
            for (int i = 0; i < n_rows; ++i) batches[static_cast<size_t>(it)][static_cast<size_t>(i)] = dist(rng);
        }
        std::vector<uint8_t> dst(static_cast<size_t>(n_rows) * optc::kOpNg3RowBytes);

        for (int w = 0; w < 5; ++w) {
            hs.nvme_store().clear_cache();
            hs.fetch_rows(batches[static_cast<size_t>(w)].data(), n_rows, dst.data());
        }

        hs.nvme_store().clear_cache();
        std::vector<double> cold_us;
        cold_us.reserve(static_cast<size_t>(n_iters));
        for (int it = 0; it < n_iters; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            hs.fetch_rows(batches[static_cast<size_t>(it)].data(), n_rows, dst.data());
            auto t1 = std::chrono::steady_clock::now();
            cold_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }

        hs.fetch_rows(batches[0].data(), n_rows, dst.data());
        std::vector<double> warm_us;
        warm_us.reserve(200);
        for (int it = 0; it < 200; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            hs.fetch_rows(batches[0].data(), n_rows, dst.data());
            auto t1 = std::chrono::steady_clock::now();
            warm_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        return BenchResult{percentile_us(cold_us, 0.50), percentile_us(cold_us, 0.90), percentile_us(warm_us, 0.50)};
    };

    const int row_counts[] = {16, 64, 112, 128};
    const char* labels[]   = {
        "T=1 cold  (16 rows)       ",
        "B=8 50%hit(64 cold rows)  ",
        "B-1=7 split(112 cold rows)",
        "B=8 cold  (128 rows)      "
    };
    for (int c = 0; c < 4; ++c) {
        const int nr = row_counts[c];
        const int iters = 80;
        const auto ctl1 = run_cold_bench(ctl_store,  nr, iters, 10001ULL + static_cast<uint64_t>(c) * 17ULL);
        const auto cand = run_cold_bench(cand_store, nr, iters, 20001ULL + static_cast<uint64_t>(c) * 17ULL);
        const auto ctl2 = run_cold_bench(ctl_store,  nr, iters, 30001ULL + static_cast<uint64_t>(c) * 17ULL);
        const double ctl_p50 = 0.5 * (ctl1.p50 + ctl2.p50);
        const double ctl_p90 = 0.5 * (ctl1.p90 + ctl2.p90);
        const double speedup = ctl_p50 / std::max(1e-6, cand.p50);
        std::printf("  %s | CTL1=%6.1f -> CAND=%6.1f -> CTL2=%6.1f us p50 (p90: %6.1f -> %6.1f us, %.2fx) | warm=%5.2f us\n",
                    labels[c], ctl1.p50, cand.p50, ctl2.p50, ctl_p90, cand.p90, speedup, cand.warm_p50);

        if (nr == 128) {
            REQUIRE(cand.p50 < ctl_p50 * 0.70, "Expected CAND 128-row p50 to beat 1T CTL by >= 30%!");
            REQUIRE(cand.warm_p50 < 15.0, "Expected warm 128-row cache hit < 15 us!");
        }
        if (nr == 16) {
            REQUIRE(cand.warm_p50 < 5.0, "Expected warm 16-row cache hit < 5 us!");
        }
    }

    // 8C) Realistic inference-paced paired CTL1 (Wave F1: 4T/min_par=24/spin=2ms async)
    //     -> CAND (Wave F2: 8T/min_par=8/spin=15ms inline T=1 & hot async B-1=7) -> CTL2!
    if (using_real_ple) {
        optc::HostPleStore f1_store;
        open_ng3_bench_store(f1_store, 64, 128, 4, 24, 2000, true);
        optc::DirectNvmeAsyncPrefetcher pf_f1, pf_f2;
        optc::DirectNvmeAsyncPrefetcher::Config pc_f1{}, pc_f2{};
        pc_f1.spin_us = 2000;  pc_f1.use_euclid_mod = true;
        pc_f2.spin_us = 15000; pc_f2.use_euclid_mod = true;
        f1_store.start_async_prefetcher(pf_f1, pc_f1);
        cand_store.start_async_prefetcher(pf_f2, pc_f2);

        std::mt19937_64 rng(20261222ULL);
        std::uniform_int_distribution<int32_t> td(100, 240000);
        optc::PleNgramHistory hist{111, 222};
        std::vector<uint8_t> dst(128 * optc::kOpNg3RowBytes);

        auto run_paced_t1 = [&](optc::DirectNvmeAsyncPrefetcher& pf, bool use_inline, int iters) {
            std::vector<double> us;
            us.reserve(static_cast<size_t>(iters));
            for (int it = 0; it < iters; ++it) {
                busy_wait_us_local(4800);
                int32_t tok = td(rng);
                auto t0 = std::chrono::steady_clock::now();
                if (use_inline) {
                    pf.fetch_ng3_tokens_inline(&tok, 1, hist, dst.data());
                } else {
                    const uint64_t tk = pf.submit_ng3_tokens(&tok, 1, hist, dst.data());
                    pf.wait_ticket(tk);
                }
                auto t1 = std::chrono::steady_clock::now();
                if (it >= 3) us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            return std::pair<double, double>{percentile_us(us, 0.50), percentile_us(us, 0.90)};
        };

        auto run_paced_b7 = [&](optc::DirectNvmeAsyncPrefetcher& pf, int iters) {
            std::vector<double> us;
            us.reserve(static_cast<size_t>(iters));
            for (int it = 0; it < iters; ++it) {
                busy_wait_us_local(8400);
                int32_t toks[8];
                for (int k = 0; k < 8; ++k) toks[k] = td(rng);
                auto t0 = std::chrono::steady_clock::now();
                const uint64_t tk = pf.submit_ng3_tree_tokens(toks, nullptr, 8, hist, dst.data(), nullptr, 1u, 1);
                pf.wait_ticket(tk);
                auto t1 = std::chrono::steady_clock::now();
                if (it >= 3) us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            return std::pair<double, double>{percentile_us(us, 0.50), percentile_us(us, 0.90)};
        };

        const auto t1_ctl1 = run_paced_t1(pf_f1, false, 25);
        const auto t1_cand = run_paced_t1(pf_f2, true,  25);
        const auto t1_ctl2 = run_paced_t1(pf_f1, false, 25);
        const double t1_ctl_p50 = 0.5 * (t1_ctl1.first + t1_ctl2.first);

        const auto b7_ctl1 = run_paced_b7(pf_f1, 20);
        const auto b7_cand = run_paced_b7(pf_f2, 20);
        const auto b7_ctl2 = run_paced_b7(pf_f1, 20);
        const double b7_ctl_p50 = 0.5 * (b7_ctl1.first + b7_ctl2.first);

        std::printf("  Paced 4.8ms T=1 (16r)     | F1_CTL1=%6.1f -> F2_INLINE=%6.1f -> F1_CTL2=%6.1f us p50 (p90: %6.1f -> %6.1f us, -%.1f us, %.2fx)\n",
                    t1_ctl1.first, t1_cand.first, t1_ctl2.first,
                    0.5 * (t1_ctl1.second + t1_ctl2.second), t1_cand.second,
                    t1_ctl_p50 - t1_cand.first, t1_ctl_p50 / std::max(1e-6, t1_cand.first));
        std::printf("  Paced 8.4ms B-1=7 (112r)  | F1_CTL1=%6.1f -> F2_8T_HOT=%6.1f -> F1_CTL2=%6.1f us p50 (p90: %6.1f -> %6.1f us, -%.1f us, %.2fx)\n",
                    b7_ctl1.first, b7_cand.first, b7_ctl2.first,
                    0.5 * (b7_ctl1.second + b7_ctl2.second), b7_cand.second,
                    b7_ctl_p50 - b7_cand.first, b7_ctl_p50 / std::max(1e-6, b7_cand.first));

        pf_f1.stop();
        pf_f2.stop();
    }

    // Verify 100% bit-exact parity between CTL and CAND on 128 random rows
    {
        std::mt19937_64 rng(20261221ULL);
        std::uniform_int_distribution<uint64_t> dist(0, total_rows - 1);
        std::vector<uint64_t> ids(128);
        for (int i = 0; i < 128; ++i) ids[i] = dist(rng);
        std::vector<uint8_t> d_ctl(128 * optc::kOpNg3RowBytes);
        std::vector<uint8_t> d_cand(128 * optc::kOpNg3RowBytes);
        ctl_store.nvme_store().clear_cache();
        cand_store.nvme_store().clear_cache();
        ctl_store.fetch_rows(ids.data(), 128, d_ctl.data());
        cand_store.fetch_rows(ids.data(), 128, d_cand.data());
        REQUIRE(std::memcmp(d_ctl.data(), d_cand.data(), d_ctl.size()) == 0,
                "CTL vs CAND bit-exact mismatch on 128-row ng3 fetch!");
        std::printf("  [PASS] CTL vs CAND 128-row ng3 fetch: 100%% bit-exact!\n");
    }
}

// ============================================================================
// Suite 9: Wave F2 Opt-In Full-RAM Resident Mode (`RAM_RESIDENT_NG3` / `--ple-cache-mb 20480`)
//          Verifies bit-exact parity vs Direct-NVMe across flat unaligned offsets,
//          unaligned EOF, multi-table, OPNG3v01 `.ple`, DirectNvmeAsyncPrefetcher
//          ram_inline_mode, GPU H2D, and optional real 18.48 GiB `--ple-cache-mb 20480`!
// ============================================================================
static void run_suite9_ram_resident_mode(
    const std::string& main_path,
    uint64_t main_bytes,
    uint64_t main_seed,
    const std::string& unaligned_eof_path,
    uint64_t unaligned_eof_bytes,
    uint64_t unaligned_eof_seed,
    const std::string& ng3_ple_path,
    bool cpu_only,
    bool bench_real_ram_resident
) {
    std::printf("\n[Suite 9] Wave F2 Opt-In Full-RAM Resident Mode (RAM_RESIDENT_NG3 / --ple-cache-mb >= 19500)\n");
    constexpr size_t kNg3Rb = optc::kOpNg3RowBytes; // 62 B

    // 9A) Flat unaligned offset (137 B) on synthetic file + auto-threshold check
    {
        const uint64_t base_off = 137ULL;
        const uint64_t n_rows = 262144ULL; // ~15.5 MiB
        optc::DirectNvmeCacheConfig nvme_cfg{};
        nvme_cfg.max_cache_bytes = 4ULL << 20;
        nvme_cfg.row_bytes = kNg3Rb;

        optc::DirectNvmeCacheConfig ram_cfg{};
        ram_cfg.max_cache_bytes = 32ULL << 20;
        ram_cfg.row_bytes = kNg3Rb;
        ram_cfg.allow_full_ram_resident = true;
        ram_cfg.ram_preload_threads = 4;

        optc::HostPleStore nvme_store, ram_store;
        nvme_store.open_direct_nvme(main_path, base_off, n_rows, nvme_cfg);
        ram_store.open_direct_nvme(main_path, base_off, n_rows, ram_cfg);

        REQUIRE(nvme_store.is_direct_nvme() && !nvme_store.is_ram_resident(), "Bounded store must be DIRECT_NVME_CACHE");
        REQUIRE(ram_store.is_ram_resident() && ram_store.mode() == optc::HostPleStorageMode::RAM_RESIDENT_NG3,
                "Opt-in store must be RAM_RESIDENT_NG3");
        REQUIRE(ram_store.nvme_cache_stats().ram_resident_active, "Stats must report ram_resident_active=true");

        std::mt19937_64 rng(991122ULL);
        std::uniform_int_distribution<uint64_t> dist(0, n_rows - 1);
        std::vector<uint64_t> ids(2048);
        ids[0] = 0;
        ids[1] = 1;
        ids[2] = 66; // straddles 4 KiB
        ids[3] = n_rows - 1;
        for (size_t i = 4; i < ids.size(); ++i) ids[i] = dist(rng);

        std::vector<uint8_t> d_nvme(ids.size() * kNg3Rb), d_ram(ids.size() * kNg3Rb);
        nvme_store.fetch_rows(ids.data(), static_cast<int>(ids.size()), d_nvme.data());
        ram_store.fetch_rows(ids.data(), static_cast<int>(ids.size()), d_ram.data());
        REQUIRE(std::memcmp(d_nvme.data(), d_ram.data(), d_nvme.size()) == 0,
                "Flat unaligned RAM_RESIDENT_NG3 vs DIRECT_NVME_CACHE bit mismatch");
        for (size_t i = 0; i < ids.size(); ++i) {
            REQUIRE(verify_row_cpu(d_ram.data() + i * kNg3Rb, base_off + ids[i] * kNg3Rb, kNg3Rb, main_seed),
                    "Flat unaligned RAM_RESIDENT_NG3 vs generator bit mismatch");
        }
        const auto st = ram_store.nvme_cache_stats();
        REQUIRE(st.cache_misses == 0 && st.cache_hits == ids.size() && st.hit_rate() == 1.0,
                "Expected 100% RAM hit rate with 0 misses");

        // Verify DirectNvmeAsyncPrefetcher works seamlessly in zero-thread ram_inline_mode!
        optc::PleHashParams hp{};
        hp.multipliers[0] = 23703573157769LL;
        hp.multipliers[1] = 20109073645365LL;
        hp.multipliers[2] = 8052911324071LL;
        hp.eos = optc::kQwen4EosToken;
        hp.total_rows = n_rows;
        hp.shard_rows = n_rows / optc::kPleShards;
        for (int h = 0; h < optc::kPleNgramHeads; ++h) {
            hp.head_sizes[h] = static_cast<int64_t>(n_rows / optc::kPleNgramHeads);
            hp.head_offsets[h] = static_cast<int64_t>(h) * hp.head_sizes[h];
        }
        hp.valid = true;

        optc::HostPleStore ram_hp_store;
        ram_hp_store.open_direct_nvme(main_path, base_off, n_rows, ram_cfg, hp);
        optc::DirectNvmeAsyncPrefetcher rpf;
        ram_hp_store.start_async_prefetcher(rpf);
        REQUIRE(rpf.is_running() && rpf.is_ram_inline_mode(), "Expected RAM-resident prefetcher in ram_inline_mode");

        const int32_t tree_toks[8] = {1201, 2302, 3403, 4504, 5605, 6706, 7807, 8908};
        const int32_t tree_pars[8] = {-1, 0, 0, 1, 1, 2, 3, 5};
        const optc::PleNgramHistory hist{7777, 6666};
        std::vector<uint8_t> ref_tree(8 * 16 * kNg3Rb, 0), got_tree(8 * 16 * kNg3Rb, 0xEE);
        uint64_t tids[8 * 16];
        for (int u = 0; u < 8; ++u) {
            const int p1 = tree_pars[u];
            const int32_t prev1 = (p1 < 0) ? hist.prev1 : tree_toks[p1];
            const int32_t prev2 = (p1 < 0) ? hist.prev2 : ((tree_pars[p1] < 0) ? hist.prev1 : tree_toks[tree_pars[p1]]);
            optc::ple_ngram_row_ids_euclid(hp, &tree_toks[u], 1, optc::PleNgramHistory{prev1, prev2}, tids + u * 16);
        }
        nvme_store.fetch_rows(tids, 8 * 16, ref_tree.data());
        std::atomic<uint32_t> rf{0}, cf{0};
        volatile uint32_t vack = 0;
        const uint64_t tk0 = rpf.submit_ng3_root(tree_toks[0], hist, got_tree.data(), &rf, 1u);
        const uint64_t tk1 = rpf.submit_ng3_tree_tokens(tree_toks, tree_pars, 8, hist, got_tree.data(), &cf, 9u, 1, &vack);
        REQUIRE(rpf.is_ticket_done(tk0) && rpf.is_ticket_done(tk1), "RAM inline tickets must complete immediately");
        rpf.wait_ticket(tk1);
        REQUIRE(rf.load() == 1u && cf.load() == 9u && vack == 9u, "RAM inline ready flags mismatch");
        REQUIRE(std::memcmp(ref_tree.data(), got_tree.data(), ref_tree.size()) == 0,
                "RAM-resident DirectNvmeAsyncPrefetcher split tree mismatch");
        rpf.stop();

        // Optional GPU H2D verification on RAM-resident store
        if (!cpu_only) {
            cudaStream_t st_gpu = nullptr;
            NVME_CK(cudaStreamCreateWithFlags(&st_gpu, cudaStreamNonBlocking));
            uint8_t* d_rows = nullptr;
            uint64_t* d_ids = nullptr;
            uint32_t* d_err = nullptr;
            const int n_gpu = 256;
            NVME_CK(cudaMalloc(&d_rows, static_cast<size_t>(n_gpu) * kNg3Rb));
            NVME_CK(cudaMalloc(&d_ids, static_cast<size_t>(n_gpu) * sizeof(uint64_t)));
            NVME_CK(cudaMalloc(&d_err, sizeof(uint32_t)));
            NVME_CK(cudaMemset(d_err, 0, sizeof(uint32_t)));
            ram_store.fetch_rows_async_h2d(ids.data(), n_gpu, d_rows, st_gpu);
            NVME_CK(cudaMemcpyAsync(d_ids, ids.data(), static_cast<size_t>(n_gpu) * sizeof(uint64_t), cudaMemcpyHostToDevice, st_gpu));
            verify_rows_gpu_kernel<<<n_gpu, 256, 0, st_gpu>>>(d_rows, d_ids, n_gpu, base_off, kNg3Rb, main_seed, d_err);
            NVME_CK(cudaStreamSynchronize(st_gpu));
            uint32_t h_err = 0;
            NVME_CK(cudaMemcpy(&h_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            REQUIRE(h_err == 0, "GPU bit-exact check failed on RAM_RESIDENT_NG3 fetch_rows_async_h2d");
            cudaFree(d_rows); cudaFree(d_ids); cudaFree(d_err); cudaStreamDestroy(st_gpu);
        }

        std::printf("  [PASS] Flat unaligned RAM_RESIDENT_NG3 (262K x 62B, preload=%.1f ms): 100%% bit-exact vs Direct-NVMe%s\n",
                    ram_store.nvme_store().ram_preload_ms(), cpu_only ? "" : " + GPU H2D");
    }

    // 9B) Unaligned-EOF file + Multi-table RAM-resident bit-exactness
    {
        const size_t rb = 62;
        const uint64_t eof_off = 19;
        const uint64_t eof_rows = (unaligned_eof_bytes - eof_off) / rb;
        optc::DirectNvmeCacheConfig eof_cfg{};
        eof_cfg.max_cache_bytes = 4ULL << 20;
        eof_cfg.row_bytes = rb;
        eof_cfg.allow_full_ram_resident = true;

        optc::DirectNvmePleStore eof_ram;
        eof_ram.open_flat(unaligned_eof_path, eof_off, eof_rows, eof_cfg);
        REQUIRE(eof_ram.is_ram_resident(), "Expected unaligned-EOF store to be RAM resident");
        uint64_t eids[4] = {0, 1, eof_rows / 2, eof_rows - 1};
        std::vector<uint8_t> edst(4 * rb);
        eof_ram.fetch_rows(eids, 4, edst.data());
        for (int k = 0; k < 4; ++k) {
            REQUIRE(verify_row_cpu(edst.data() + k * rb, eof_off + eids[k] * rb, rb, unaligned_eof_seed),
                    "RAM-resident unaligned-EOF bit mismatch");
        }

        // Multi-table RAM-resident across 2 files
        std::vector<optc::DirectNvmeTableDesc> tbls = {
            {main_path, 99ULL, 4096ULL},
            {unaligned_eof_path, eof_off, eof_rows},
        };
        optc::DirectNvmePleStore mt_ram;
        mt_ram.open_tables(tbls, eof_cfg);
        REQUIRE(mt_ram.is_ram_resident(), "Expected multi-table store to be RAM resident");
        uint64_t mids[4] = {
            mt_ram.encode_table_row_id(0, 0),
            mt_ram.encode_table_row_id(0, 4095),
            mt_ram.encode_table_row_id(1, 0),
            mt_ram.encode_table_row_id(1, eof_rows - 1)
        };
        std::vector<uint8_t> mdst(4 * rb);
        mt_ram.fetch_rows(mids, 4, mdst.data());
        REQUIRE(verify_row_cpu(mdst.data() + 0 * rb, 99ULL, rb, main_seed), "MT RAM t0[0] mismatch");
        REQUIRE(verify_row_cpu(mdst.data() + 1 * rb, 99ULL + 4095ULL * rb, rb, main_seed), "MT RAM t0[last] mismatch");
        REQUIRE(verify_row_cpu(mdst.data() + 2 * rb, eof_off, rb, unaligned_eof_seed), "MT RAM t1[0] mismatch");
        REQUIRE(verify_row_cpu(mdst.data() + 3 * rb, eof_off + (eof_rows - 1) * rb, rb, unaligned_eof_seed), "MT RAM t1[last] mismatch");

        std::printf("  [PASS] Unaligned-EOF (%llu B) + Multi-table RAM_RESIDENT_NG3: 100%% bit-exact\n",
                    static_cast<unsigned long long>(unaligned_eof_bytes));
    }

    // 9C) Optional REAL 18.48 GiB `--ple-cache-mb 20480` auto-threshold benchmark & bit-exact parity!
    if (bench_real_ram_resident && !ng3_ple_path.empty()) {
        std::ifstream chk(ng3_ple_path, std::ios::binary);
        if (chk) {
            chk.close();
            std::printf("  Testing REAL 18.48 GiB --ple-cache-mb 20480 auto-threshold preload on: %s\n", ng3_ple_path.c_str());
            optc::HostPleStore ram_big;
            optc::DirectNvmeCacheConfig cfg20g{};
            cfg20g.max_cache_bytes = 20480ULL << 20; // Exact `--ple-cache-mb 20480` path (allow_full_ram_resident=false!)
            cfg20g.row_bytes = kNg3Rb;
            ram_big.open_ng3_direct_nvme(ng3_ple_path, cfg20g, nullptr);
            REQUIRE(ram_big.is_ram_resident(), "Expected --ple-cache-mb 20480 to auto-enable RAM_RESIDENT_NG3!");
            const double preload_ms = ram_big.nvme_store().ram_preload_ms();
            const double data_gb = static_cast<double>(ram_big.nvme_store().total_rows() * kNg3Rb) / 1e9;
            std::printf("    Preloaded %.2f GiB in %.1f ms (%.2f GB/s) | alloc=%.3f GiB\n",
                        static_cast<double>(ram_big.nvme_store().total_rows() * kNg3Rb) / double(1ULL << 30),
                        preload_ms, data_gb / std::max(1e-6, preload_ms * 1e-3),
                        static_cast<double>(ram_big.nvme_store().cache_allocated_bytes()) / double(1ULL << 30));

            // Compare 256 random rows + boundaries against strict 64 MiB Direct-NVMe
            optc::HostPleStore nvme_ref;
            optc::DirectNvmeCacheConfig ncfg{};
            ncfg.max_cache_bytes = 64ULL << 20;
            ncfg.row_bytes = kNg3Rb;
            nvme_ref.open_ng3_direct_nvme(ng3_ple_path, ncfg, nullptr);

            const uint64_t tr = ram_big.nvme_store().total_rows();
            std::mt19937_64 rng(20261221ULL);
            std::uniform_int_distribution<uint64_t> dist(0, tr - 1);
            std::vector<uint64_t> ids(256);
            ids[0] = 0; ids[1] = 1; ids[2] = tr - 2; ids[3] = tr - 1;
            for (size_t i = 4; i < ids.size(); ++i) ids[i] = dist(rng);
            std::vector<uint8_t> d_ram(ids.size() * kNg3Rb), d_nvme(ids.size() * kNg3Rb);
            ram_big.fetch_rows(ids.data(), static_cast<int>(ids.size()), d_ram.data());
            nvme_ref.fetch_rows(ids.data(), static_cast<int>(ids.size()), d_nvme.data());
            REQUIRE(std::memcmp(d_ram.data(), d_nvme.data(), d_ram.size()) == 0,
                    "REAL 18.48 GiB RAM_RESIDENT_NG3 vs Direct-NVMe bit mismatch!");

            // Measure T=1 (16 rows) and B-1=7 (112 rows) uniform random RAM lookup latency across full 18.48 GiB
            for (int nr : {16, 112, 128}) {
                std::vector<std::vector<uint64_t>> batches(500, std::vector<uint64_t>(static_cast<size_t>(nr)));
                for (int it = 0; it < 500; ++it)
                    for (int i = 0; i < nr; ++i) batches[static_cast<size_t>(it)][static_cast<size_t>(i)] = dist(rng);
                std::vector<uint8_t> dst(static_cast<size_t>(nr) * kNg3Rb);
                std::vector<double> us;
                us.reserve(450);
                for (int it = 0; it < 500; ++it) {
                    auto t0 = std::chrono::steady_clock::now();
                    ram_big.fetch_rows(batches[static_cast<size_t>(it)].data(), nr, dst.data());
                    auto t1 = std::chrono::steady_clock::now();
                    if (it >= 50) us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                }
                const double p50 = percentile_us(us, 0.50);
                const double p90 = percentile_us(us, 0.90);
                std::printf("    REAL 18.48 GiB RAM-Resident rows=%3d | p50=%5.2f us (%.1f ns/row) | p90=%5.2f us\n",
                            nr, p50, p50 * 1000.0 / nr, p90);
                REQUIRE(p50 < 25.0, "RAM-resident lookup unexpectedly exceeded 25 us!");
            }
            std::printf("  [PASS] REAL 18.48 GiB --ple-cache-mb 20480 RAM_RESIDENT_NG3: 100%% bit-exact!\n");
        }
    }
}

// ============================================================================
// Suite 10 (Track A A9): Low-RAM (<128 MB) Zipf-Pinned DirectNvmePleStore + Tree-32 Async Prefetcher
// ============================================================================
static void run_suite10_a9_zipf_pinned_and_tree32(
    const std::string& path,
    uint64_t file_bytes,
    uint64_t file_seed
) {
    std::printf("\n[Suite 10] Track A A9: Low-RAM (<128 MB) Zipf-Pinned CLOCK + Tree-32 Async Prefetcher...\n");
    constexpr size_t kNg3Rb = 62;
    const uint64_t total_rows = file_bytes / kNg3Rb;

    optc::DirectNvmeCacheConfig cfg{};
    cfg.max_cache_bytes        = 16ULL << 20; // Strictly <128 MB (16 MiB tight low-RAM stress!)
    cfg.row_bytes              = kNg3Rb;
    cfg.io_queue_depth         = 64;
    cfg.io_submit_threads      = 4;
    cfg.io_spin_us             = 1000;
    cfg.use_compact_32bit_keys = true;

    optc::DirectNvmePleStore store;
    store.open_flat(path, 0, total_rows, cfg);
    const auto st_open = store.stats();
    REQUIRE(st_open.cache_allocated_bytes <= cfg.max_cache_bytes,
            "Suite 10: allocated bytes exceeded 16 MiB budget");
    REQUIRE(st_open.cache_capacity_rows > 4096,
            "Suite 10: unexpectedly small cache capacity");

    // 1) Pin top 16,384 Zipf rows (well within 25% shard pin cap) with kPinnedClockRef
    const size_t n_hot = std::min<size_t>(16384ULL, st_open.cache_capacity_rows / 8ULL);
    std::vector<uint64_t> hot_rids(n_hot);
    for (size_t i = 0; i < n_hot; ++i) hot_rids[i] = (static_cast<uint64_t>(i) * 19ULL + 5ULL) % total_rows;
    const size_t warmed = store.warm_top_rows(hot_rids.data(), hot_rids.size(), optc::DirectNvmePleStore::kPinnedClockRef);
    const auto st_warm = store.stats();
    REQUIRE(warmed > 0 && st_warm.pinned_rows == n_hot,
            "Suite 10: expected all n_hot Zipf rows to be pinned");

    // 2) Sweep 3x cache capacity of cold rows to force massive CLOCK-Sweep evictions
    const size_t sweep_rows = std::min<size_t>(static_cast<size_t>(total_rows), st_open.cache_capacity_rows * 3ULL);
    constexpr size_t kBatch = 8192;
    std::vector<uint64_t> cold_batch(kBatch);
    std::vector<uint8_t> cold_dst(kBatch * kNg3Rb);
    for (size_t off = 0; off < sweep_rows; off += kBatch) {
        const size_t take = std::min(kBatch, sweep_rows - off);
        for (size_t i = 0; i < take; ++i) cold_batch[i] = (static_cast<uint64_t>(off + i) * 31ULL + 7ULL) % total_rows;
        store.fetch_rows(cold_batch.data(), static_cast<int>(take), cold_dst.data());
    }
    const auto st_sweep = store.stats();
    REQUIRE(st_sweep.evictions > 0, "Suite 10: expected evictions > 0 after 3x sweep");
    REQUIRE(st_sweep.pinned_rows == n_hot, "Suite 10: pinned_rows count drifted during eviction");

    // 3) Re-query ALL n_hot pinned Zipf rows -> MUST incur 0 NVMe reads and 0 cache misses!
    store.reset_stats();
    std::vector<uint8_t> hot_dst(n_hot * kNg3Rb);
    store.fetch_rows(hot_rids.data(), static_cast<int>(n_hot), hot_dst.data());
    const auto st_check = store.stats();
    REQUIRE(st_check.cache_misses == 0, "Suite 10: pinned Zipf rows suffered cache misses after 3x sweep!");
    REQUIRE(st_check.nvme_read_ops == 0, "Suite 10: pinned Zipf rows triggered NVMe reads after 3x sweep!");
    for (size_t i = 0; i < n_hot; ++i) {
        REQUIRE(verify_row_cpu(hot_dst.data() + i * kNg3Rb, hot_rids[i] * kNg3Rb, kNg3Rb, file_seed),
                "Suite 10: pinned Zipf row byte mismatch!");
    }

    // 4) Tree-32 async prefetcher exactness (`T = 32` branching tree with `start_idx = 1` split root+children!)
    optc::PleHashParams params{};
    params.multipliers[0] = 1000003LL;
    params.multipliers[1] = 2000003LL;
    params.multipliers[2] = 3000017LL;
    params.eos            = 2;
    params.total_rows     = total_rows;
    params.shard_rows     = total_rows;
    const int64_t per_h   = static_cast<int64_t>(total_rows / optc::kPleNgramHeads);
    for (int h = 0; h < optc::kPleNgramHeads; ++h) {
        params.head_sizes[h]   = per_h;
        params.head_offsets[h] = static_cast<int64_t>(h) * per_h;
    }
    params.valid = true;

    optc::DirectNvmeAsyncPrefetcher pre;
    optc::DirectNvmeAsyncPrefetcher::Config pcfg{};
    pcfg.spin_us        = 1000;
    pcfg.use_euclid_mod = true;
    pre.start(&store, params, pcfg);

    constexpr int kTreeT = 32;
    int32_t toks[kTreeT];
    int32_t pars[kTreeT];
    std::mt19937 rng(777);
    toks[0] = 42;
    pars[0] = -1;
    for (int u = 1; u < kTreeT; ++u) {
        toks[u] = static_cast<int32_t>(rng() % 4096u);
        pars[u] = static_cast<int32_t>(rng() % static_cast<uint32_t>(u));
    }
    const optc::PleNgramHistory hist{17, 99};
    std::vector<uint8_t> async_dst(static_cast<size_t>(kTreeT) * 16 * kNg3Rb, 0);
    std::vector<uint8_t> sync_dst(static_cast<size_t>(kTreeT) * 16 * kNg3Rb, 0);
    volatile uint32_t ack_seq = 0u;

    const uint64_t tk_root = pre.submit_ng3_root(toks[0], hist, async_dst.data());
    const uint64_t tk_tree = pre.submit_ng3_tree_tokens(
        toks, pars, kTreeT, hist, async_dst.data(), nullptr, 55u, /*start_idx=*/1, &ack_seq);
    pre.wait_ticket(tk_root);
    pre.wait_ticket(tk_tree);
    REQUIRE(ack_seq == 55u, "Suite 10: Tree-32 async prefetcher did not publish ack_seq=55");

    // Reference synchronous compute
    std::vector<uint64_t> ref_ids(static_cast<size_t>(kTreeT) * 16);
    for (int u = 0; u < kTreeT; ++u) {
        const int p1 = pars[u];
        const int32_t prev1 = (p1 < 0) ? hist.prev1 : toks[p1];
        const int p2 = (p1 < 0) ? -1 : pars[p1];
        const int32_t prev2 = (p1 < 0) ? hist.prev2 : ((p2 < 0) ? hist.prev1 : toks[p2]);
        optc::ple_ngram_row_ids_euclid(params, &toks[u], 1, optc::PleNgramHistory{prev1, prev2}, ref_ids.data() + static_cast<size_t>(u) * 16);
    }
    store.fetch_rows(ref_ids.data(), kTreeT * 16, sync_dst.data());
    REQUIRE(std::memcmp(async_dst.data(), sync_dst.data(), async_dst.size()) == 0,
            "Suite 10: Tree-32 async prefetcher output mismatch vs sync reference!");

    pre.stop();
    store.close();
    std::printf("  [PASS] Suite 10: 16 MiB Zipf-Pinned CLOCK (%zu pinned, %llu evictions, 0 cold NVMe reads on re-check!) + Tree-32 split-root async prefetcher 0-bit exact!\n",
                n_hot, static_cast<unsigned long long>(st_sweep.evictions));
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    uint64_t size_mb = 256;
    bool cpu_only = false;
    bool bench_ram_resident = false;
    std::string ng3_ple_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--size-mb") == 0 && i + 1 < argc) {
            size_mb = std::max<uint64_t>(64, static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10)));
        } else if (std::strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = true;
        } else if (std::strcmp(argv[i], "--ng3-ple") == 0 && i + 1 < argc) {
            ng3_ple_path = argv[++i];
        } else if (std::strcmp(argv[i], "--bench-ram-resident") == 0) {
            bench_ram_resident = true;
        }
    }

    const uint64_t main_bytes = size_mb << 20;
    const uint64_t main_seed  = 0x2026CAFEBABE1234ULL;
    const uint64_t eof_bytes  = 1000003ULL; // intentionally NOT a multiple of 4096!
    const uint64_t eof_seed   = 0xFEEDFACE98765432ULL;

    TempFileGuard main_guard(make_temp_nvme_path("main"));
    TempFileGuard eof_guard(make_temp_nvme_path("unaligned_eof"));

    std::printf("=== Phase 3 + Wave F2 Direct NVMe & RAM-Resident PLE Cache Unit Test & Microbench ===\n");
    std::printf("Creating synthetic unbuffered file (%llu MiB) on C: NVMe: %s\n",
                static_cast<unsigned long long>(size_mb), main_guard.path.c_str());
    const double write_ms = write_synthetic_nvme_file(main_guard.path, main_bytes, main_seed);
    write_synthetic_nvme_file(eof_guard.path, eof_bytes, eof_seed);
    std::printf("Created in %.1f ms (%.1f MB/s unbuffered write)\n",
                write_ms, (static_cast<double>(main_bytes) / (1024.0 * 1024.0)) / (write_ms * 1e-3));

    run_suite1_bit_exactness(main_guard.path, main_bytes, main_seed, eof_guard.path, eof_bytes, eof_seed);
    run_suite2_batch_dedup(main_guard.path, main_bytes, main_seed);
    run_suite3_clock_eviction(main_guard.path, main_bytes, main_seed);
    run_suite4_multithread(main_guard.path, main_bytes, main_seed);
    if (!cpu_only) {
        run_suite5_async_h2d_gpu(main_guard.path, main_bytes, main_seed);
    } else {
        std::printf("\n[Suite 5] Skipped (--cpu-only)\n");
    }
    run_suite6_microbench_and_ram_bound(main_guard.path, main_bytes, main_seed);
    run_suite7_async_prefetcher_and_prewarm(main_guard.path, main_bytes, main_seed);
    run_suite8_paired_lowlat_nvme_bench(main_guard.path, main_bytes, ng3_ple_path);
    run_suite9_ram_resident_mode(
        main_guard.path, main_bytes, main_seed,
        eof_guard.path, eof_bytes, eof_seed,
        ng3_ple_path, cpu_only, bench_ram_resident);
    run_suite10_a9_zipf_pinned_and_tree32(main_guard.path, main_bytes, main_seed);

    std::printf("\n[ALL PASS] Phase 3 + Wave F2 + A9 Direct NVMe & RAM-Resident PLE Cache: all %s suites passed!\n",
                cpu_only ? "9 CPU" : "10");
    return 0;
}
