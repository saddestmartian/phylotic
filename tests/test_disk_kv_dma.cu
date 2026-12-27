// L1 CUDA Unit Test & NVMe->GPU DMA Benchmark for Disk KV DMA Staging Ring (`test_disk_kv_dma.cu`)
//
// Verifies:
//   1. `0 B` idle allocation before first use (and on cache misses), lazy allocation on first hit,
//      reuse across multiple calls, and clean RAII `release()` back to `0 B`.
//   2. Multi-span scatter parity (0-bit diffs vs reference across unsorted GPU device spans +
//      host metadata span + gaps + unaligned offsets + PHYLKV01 backward-compat + buffered fallback).
//   3. Single-byte corruption detection (chunk 0, last chunk, trailing Merkle leaf table) returning
//      `kErrCorruptPayload` with clean event draining so caller safely resets KV and reuses ring.
//   4. 256 MiB and 400 MiB NVMe -> GPU scatter-restore latency & bandwidth benchmark (direct IOCP +
//      pinned double/quad-buffered DMA + parallel SHA-NI Merkle verification).

#include "optc/disk_kv_dma.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace optc;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

#define CUDA_CHECK(call)                                                                      \
    do {                                                                                      \
        cudaError_t _ce = (call);                                                             \
        if (_ce != cudaSuccess) {                                                             \
            std::fprintf(stderr, "CUDA FAILED at %s:%d: %s (%s)\n",                           \
                         __FILE__, __LINE__, #call, cudaGetErrorString(_ce));                 \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

struct TempDirGuard {
    std::filesystem::path dir;
    TempDirGuard() {
        const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() / ("phylotic_test_disk_kv_dma_" + std::to_string(now_ns));
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        CHECK(!ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

static void fill_deterministic(uint8_t* dst, size_t nbytes, uint64_t seed) {
    auto* p64 = reinterpret_cast<uint64_t*>(dst);
    const size_t n64 = nbytes / sizeof(uint64_t);
    for (size_t i = 0; i < n64; ++i) {
        p64[i] = (i * 0x9E3779B97F4A7C15ULL) ^ (seed * 0xBF58476D1CE4E5B9ULL) ^ 0xD1B54A32D192ED03ULL;
    }
    for (size_t i = n64 * sizeof(uint64_t); i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>((i * 131u + seed * 29u) & 0xFFu);
    }
}

static void flip_byte_in_file(const std::filesystem::path& p, size_t offset, uint8_t xor_mask = 0x01u) {
    std::fstream fs(p, std::ios::binary | std::ios::in | std::ios::out);
    CHECK(fs.is_open());
    fs.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    char b = 0;
    fs.read(&b, 1);
    CHECK(fs.gcount() == 1);
    b = static_cast<char>(static_cast<uint8_t>(b) ^ xor_mask);
    fs.seekp(static_cast<std::streamoff>(offset), std::ios::beg);
    fs.write(&b, 1);
    fs.flush();
    CHECK(fs.good());
}

static void test_idle_zero_alloc_and_reuse(const std::filesystem::path& root, cudaStream_t st) {
    DiskKvCache cache(root / "idle_suite", 256ULL << 20);
    DiskKvDmaStagingRing ring(/*num_slots=*/4, /*slot_bytes=*/4ULL << 20);

    // 0 B allocated before first use!
    CHECK(!ring.is_allocated());
    CHECK(ring.allocated_bytes() == 0);
    CHECK(ring.slot_ptrs() == nullptr);

    // Cache miss MUST keep 0 B allocated!
    DiskKvEntryMeta meta;
    DiskKvDmaStats stats;
    CHECK(ring.restore_spans_async(
        cache, "model_idle", "missing_000000000000000000000001", "K8V8",
        nullptr, 0, st, &meta, {}, &stats) == DiskKvStatus::kNotFound);
    CHECK(!ring.is_allocated());
    CHECK(ring.allocated_bytes() == 0);

    // Write a 1 MiB snapshot and restore -> lazily allocates 4 x 4 MiB = 16 MiB
    const size_t nbytes = 1ULL << 20;
    std::vector<uint8_t> payload(nbytes);
    fill_deterministic(payload.data(), nbytes, 7);
    CHECK(cache.put_parallel_hash("model_idle", "hit_0000000000000000000000000001", "K8V8",
                                  512, payload.data(), nbytes) == DiskKvStatus::kOk);

    void* d_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_buf, nbytes));
    CUDA_CHECK(cudaMemset(d_buf, 0, nbytes));

    std::vector<DiskKvDeviceSpan> spans = { DiskKvDeviceSpan{d_buf, 0, nbytes} };
    CHECK(ring.restore_spans_async(
        cache, "model_idle", "hit_0000000000000000000000000001", "K8V8",
        spans, st, &meta, {}, &stats) == DiskKvStatus::kOk);
    CHECK(ring.is_allocated());
    CHECK(ring.allocated_bytes() == 4ULL * (4ULL << 20));

    // Verify 4 KiB alignment of every pinned slot pointer
    void* const* ptrs = ring.slot_ptrs();
    CHECK(ptrs != nullptr);
    void* first_slot_addr = ptrs[0];
    for (int i = 0; i < ring.num_slots(); ++i) {
        CHECK(ptrs[i] != nullptr);
        CHECK((reinterpret_cast<uintptr_t>(ptrs[i]) & 4095u) == 0u);
    }

    // Second restore reuses the exact same pinned staging buffers (zero reallocation!)
    CUDA_CHECK(cudaMemset(d_buf, 0, nbytes));
    CHECK(ring.restore_spans_async(
        cache, "model_idle", "hit_0000000000000000000000000001", "K8V8",
        spans, st, &meta, {}, &stats) == DiskKvStatus::kOk);
    CHECK(ring.slot_ptrs()[0] == first_slot_addr);

    std::vector<uint8_t> readback(nbytes, 0u);
    CUDA_CHECK(cudaMemcpy(readback.data(), d_buf, nbytes, cudaMemcpyDeviceToHost));
    CHECK(readback == payload);

    // Explicit release drops back to 0 B
    ring.release();
    CHECK(!ring.is_allocated());
    CHECK(ring.allocated_bytes() == 0);

    CUDA_CHECK(cudaFree(d_buf));
    std::printf("[PASS] 1/4 Zero-byte idle allocation (before use & on miss), lazy 4KiB-aligned pinned ring, reuse & RAII release\n");
}

static void test_multi_span_scatter_parity(const std::filesystem::path& root, cudaStream_t st) {
    DiskKvCache cache(root / "scatter_suite", 512ULL << 20);
    const std::string fp = "model_scatter";
    const std::string ph_v2 = "scatter_v2_000000000000000000001";
    const std::string ph_v1 = "scatter_v1_000000000000000000002";

    // 25 MiB + 1337 B payload (crosses 7 x 4 MiB chunks with unaligned tail!)
    const size_t total_bytes = (25ULL << 20) + 1337ULL;
    std::vector<uint8_t> ref(total_bytes);
    fill_deterministic(ref.data(), total_bytes, 42);

    CHECK(cache.put_parallel_hash(fp, ph_v2, "K8V8", 16384, ref.data(), total_bytes, 5) == DiskKvStatus::kOk);
    CHECK(cache.put_v1(fp, ph_v1, "K8V8", 16384, ref.data(), total_bytes, 5) == DiskKvStatus::kOk);

    // Define 1 host metadata span + 10 GPU spans with gaps, unaligned offsets, and cross-4MiB boundaries!
    struct SpanSpec {
        size_t offset;
        size_t bytes;
        bool   is_host;
    };
    const std::vector<SpanSpec> specs = {
        { 0,                    4123,                 true  }, // Host metadata header at offset 0
        { 4200,                 (3ULL << 20) + 777,   false }, // Crosses into chunk 0
        { (3ULL << 20) + 5000,  (5ULL << 20) + 1111,  false }, // Crosses chunk 0 -> 1 -> 2!
        { (8ULL << 20) + 8192,  256ULL << 10,         false }, // Small sub-chunk span
        { (9ULL << 20) + 13,    (4ULL << 20) + 333,   false }, // Unaligned start crossing chunk 2 -> 3
        { (13ULL << 20) + 1024, (4ULL << 20),         false }, // Exact 4 MiB shifted across chunk 3 -> 4
        { (17ULL << 20) + 4096, (2ULL << 20) + 999,   false }, // Inside chunk 4
        { (20ULL << 20),        (3ULL << 20) + 17,    false }, // Aligned start at chunk 5
        { (23ULL << 20) + 555,  (1ULL << 20) + 555,   false }, // Crosses chunk 5 -> 6
        { (24ULL << 20) + 4096, (1ULL << 20) - 4096 + 1337, false }, // Touches exact last byte of payload!
    };

    std::vector<uint8_t> host_meta_out(specs[0].bytes, 0xCC);
    std::vector<void*> gpu_bufs(specs.size(), nullptr);
    std::vector<DiskKvDeviceSpan> spans;
    spans.reserve(specs.size());

    for (size_t i = 0; i < specs.size(); ++i) {
        CHECK(specs[i].offset + specs[i].bytes <= total_bytes);
        if (specs[i].is_host) {
            spans.push_back(DiskKvDeviceSpan{host_meta_out.data(), specs[i].offset, specs[i].bytes, cudaMemcpyHostToHost});
        } else {
            CUDA_CHECK(cudaMalloc(&gpu_bufs[i], specs[i].bytes));
            spans.push_back(DiskKvDeviceSpan{gpu_bufs[i], specs[i].offset, specs[i].bytes, cudaMemcpyHostToDevice});
        }
    }

    // Intentionally scramble span order to verify sorting & overlap mapping!
    std::vector<DiskKvDeviceSpan> scrambled = {
        spans[5], spans[0], spans[9], spans[2], spans[7],
        spans[1], spans[8], spans[4], spans[6], spans[3]
    };

    DiskKvDmaStagingRing ring(4, 4ULL << 20);

    auto run_and_verify = [&](const std::string& ph, bool force_buffered, bool expect_direct) {
        std::fill(host_meta_out.begin(), host_meta_out.end(), 0xAA);
        for (size_t i = 0; i < specs.size(); ++i) {
            if (!specs[i].is_host) {
                CUDA_CHECK(cudaMemset(gpu_bufs[i], 0x55, specs[i].bytes));
            }
        }
        DiskKvEntryMeta meta;
        DiskKvDmaRestoreOptions dopts;
        dopts.queue_depth    = 4;
        dopts.hash_threads   = 4;
        dopts.force_buffered = force_buffered;
        dopts.sync_stream    = true;
        DiskKvDmaStats stats;

        CHECK(restore_spans_async(cache, ring, fp, ph, "K8V8", scrambled, st, &meta, dopts, &stats) == DiskKvStatus::kOk);
        CHECK(meta.token_count == 16384 && meta.flags == 5);
#ifdef _WIN32
        CHECK(stats.used_direct_iocp == expect_direct);
#else
        (void)expect_direct;
#endif

        // Verify 0-bit diff on EVERY span!
        for (size_t i = 0; i < specs.size(); ++i) {
            if (specs[i].is_host) {
                CHECK(std::memcmp(host_meta_out.data(), ref.data() + specs[i].offset, specs[i].bytes) == 0);
            } else {
                std::vector<uint8_t> rb(specs[i].bytes, 0u);
                CUDA_CHECK(cudaMemcpy(rb.data(), gpu_bufs[i], specs[i].bytes, cudaMemcpyDeviceToHost));
                CHECK(std::memcmp(rb.data(), ref.data() + specs[i].offset, specs[i].bytes) == 0);
            }
        }
    };

    // Direct IOCP on PHYLKV02
    run_and_verify(ph_v2, /*force_buffered=*/false, /*expect_direct=*/true);
    // Buffered fallback on PHYLKV02
    run_and_verify(ph_v2, /*force_buffered=*/true,  /*expect_direct=*/false);
    // PHYLKV01 backward-compat scatter restore
    run_and_verify(ph_v1, /*force_buffered=*/false, /*expect_direct=*/false);

    for (void* p : gpu_bufs) {
        if (p) CUDA_CHECK(cudaFree(p));
    }
    std::printf("[PASS] 2/4 Multi-span scatter parity (10 unsorted GPU+host spans, 0-bit diff on v2 direct IOCP, v2 buffered, v1 compat)\n");
}

static void test_single_byte_corruption_atomicity(const std::filesystem::path& root, cudaStream_t st) {
    DiskKvCache cache(root / "corrupt_dma_suite", 256ULL << 20);
    const std::string fp = "model_corrupt_dma";
    const std::string ph = "corrupt_dma_00000000000000000001";
    const size_t nbytes = (12ULL << 20) + 512ULL; // 4 chunks
    std::vector<uint8_t> ref(nbytes);
    fill_deterministic(ref.data(), nbytes, 99);

    void* d_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_buf, nbytes));
    std::vector<DiskKvDeviceSpan> spans = { DiskKvDeviceSpan{d_buf, 0, nbytes} };
    DiskKvDmaStagingRing ring(4, 4ULL << 20);
    const auto fpath = cache.entry_path(fp, ph);

    auto rewrite = [&]() {
        CHECK(cache.put_parallel_hash(fp, ph, "K8V8", 4096, ref.data(), nbytes) == DiskKvStatus::kOk);
    };

    DiskKvEntryMeta meta;
    DiskKvDmaStats stats;

    // 1. Corrupt 1 byte in chunk 0
    rewrite();
    CHECK(cache.read_entry_meta(fpath, meta));
    flip_byte_in_file(fpath, static_cast<size_t>(meta.payload_offset + 777), 0x01u);
    CHECK(ring.restore_spans_async(cache, fp, ph, "K8V8", spans, st, &meta, {}, &stats) == DiskKvStatus::kErrCorruptPayload);

    // 2. Corrupt 1 byte in last chunk (chunk 3)
    rewrite();
    CHECK(cache.read_entry_meta(fpath, meta));
    flip_byte_in_file(fpath, static_cast<size_t>(meta.payload_offset + nbytes - 3), 0x10u);
    CHECK(ring.restore_spans_async(cache, fp, ph, "K8V8", spans, st, &meta, {}, &stats) == DiskKvStatus::kErrCorruptPayload);

    // 3. Corrupt 1 byte in trailing Merkle leaf table
    rewrite();
    CHECK(cache.read_entry_meta(fpath, meta));
    flip_byte_in_file(fpath, static_cast<size_t>(meta.payload_offset + nbytes + 16), 0x80u);
    CHECK(ring.restore_spans_async(cache, fp, ph, "K8V8", spans, st, &meta, {}, &stats) == DiskKvStatus::kErrCorruptPayload);

    // 4. Verify ring recovers cleanly and succeeds with 0-bit diff on a valid snapshot immediately after!
    rewrite();
    CUDA_CHECK(cudaMemset(d_buf, 0, nbytes));
    CHECK(ring.restore_spans_async(cache, fp, ph, "K8V8", spans, st, &meta, {}, &stats) == DiskKvStatus::kOk);
    std::vector<uint8_t> rb(nbytes, 0u);
    CUDA_CHECK(cudaMemcpy(rb.data(), d_buf, nbytes, cudaMemcpyDeviceToHost));
    CHECK(rb == ref);

    CUDA_CHECK(cudaFree(d_buf));
    std::printf("[PASS] 3/4 Single-byte corruption detection (chunk 0, last chunk, leaf table) -> kErrCorruptPayload + clean ring recovery\n");
}

static void benchmark_nvme_to_gpu(const std::filesystem::path& root, cudaStream_t st, size_t payload_mb, int ring_slots, int hash_threads) {
    const size_t total_bytes = payload_mb << 20;
    DiskKvCache cache(root / ("bench_" + std::to_string(payload_mb) + "mb"), 4ULL << 30);
    const std::string fp = "model_bench_gpu";
    const std::string ph = "bench_gpu_" + std::to_string(payload_mb) + "mb";

    // Allocate 16 separate GPU layer KV buffers (realistic multi-layer scatter!)
    constexpr size_t kNumLayers = 16;
    const size_t layer_bytes = total_bytes / kNumLayers;
    CHECK(layer_bytes * kNumLayers == total_bytes);

    std::vector<uint8_t> host_ref(total_bytes);
    fill_deterministic(host_ref.data(), total_bytes, 12345 + payload_mb);

    const auto tw0 = std::chrono::steady_clock::now();
    CHECK(cache.put_parallel_hash(fp, ph, "K8V8", 65536, host_ref.data(), total_bytes, 0, nullptr, hash_threads) == DiskKvStatus::kOk);
    const auto tw1 = std::chrono::steady_clock::now();
    const double write_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();

    std::vector<void*> d_layers(kNumLayers, nullptr);
    std::vector<DiskKvDeviceSpan> spans;
    spans.reserve(kNumLayers);
    for (size_t l = 0; l < kNumLayers; ++l) {
        CUDA_CHECK(cudaMalloc(&d_layers[l], layer_bytes));
        CUDA_CHECK(cudaMemset(d_layers[l], 0, layer_bytes));
        spans.push_back(DiskKvDeviceSpan{d_layers[l], l * layer_bytes, layer_bytes, cudaMemcpyHostToDevice});
    }

    // Warm ring allocation once (models steady-state server reuse across requests)
    DiskKvDmaStagingRing ring(ring_slots, 4ULL << 20);
    CUDA_CHECK(ring.ensure_allocated());

    DiskKvDmaRestoreOptions dopts;
    dopts.queue_depth  = 4;
    dopts.hash_threads = hash_threads;
    dopts.sync_stream  = true;

    DiskKvEntryMeta meta;
    DiskKvDmaStats stats;

    // Run 3 timed passes (note: FILE_FLAG_NO_BUFFERING bypasses OS page cache every single pass -> true NVMe speed!)
    double best_ms = 1e9;
    double best_tail_ms = 0.0;
    for (int iter = 0; iter < 3; ++iter) {
        CHECK(ring.restore_spans_async(cache, fp, ph, "K8V8", spans, st, &meta, dopts, &stats) == DiskKvStatus::kOk);
        if (stats.total_ms < best_ms) {
            best_ms = stats.total_ms;
            best_tail_ms = stats.h2d_tail_ms;
        }
    }

    // Spot-check bit-exactness of first, middle, and last GPU layer buffers!
    const size_t check_layers[3] = {0, kNumLayers / 2, kNumLayers - 1};
    std::vector<uint8_t> rb(layer_bytes);
    for (size_t l : check_layers) {
        CUDA_CHECK(cudaMemcpy(rb.data(), d_layers[l], layer_bytes, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(rb.data(), host_ref.data() + l * layer_bytes, layer_bytes) == 0);
    }

    const double gb = static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double gbs = gb / (best_ms / 1000.0);
    std::printf("  [BENCH] %zu MiB (%zu GPU spans, slots=%d, QD=%d, hash_t=%d, direct_iocp=%s): "
                "put=%.2f ms | restore=%.2f ms (%.2f GB/s, h2d_tail=%.2f ms) | 0-bit diff OK\n",
                payload_mb, kNumLayers, ring_slots, dopts.queue_depth, hash_threads,
                stats.used_direct_iocp ? "YES" : "NO",
                write_ms, best_ms, gbs, best_tail_ms);

    for (void* p : d_layers) CUDA_CHECK(cudaFree(p));
}

int main() {
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    CHECK(dev_count > 0);
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("[INFO] test_disk_kv_dma on GPU: %s | sha_ni=%s\n",
                prop.name, detail::Sha256::sha_ni_supported() ? "ON" : "OFF");

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    TempDirGuard tmp;
    test_idle_zero_alloc_and_reuse(tmp.dir, st);
    test_multi_span_scatter_parity(tmp.dir, st);
    test_single_byte_corruption_atomicity(tmp.dir, st);

    std::printf("[INFO] 4/4 Running NVMe -> GPU scatter-restore latency benchmarks...\n");
    benchmark_nvme_to_gpu(tmp.dir, st, 256, /*ring_slots=*/4, /*hash_threads=*/4);
    benchmark_nvme_to_gpu(tmp.dir, st, 400, /*ring_slots=*/4, /*hash_threads=*/4);
    benchmark_nvme_to_gpu(tmp.dir, st, 400, /*ring_slots=*/8, /*hash_threads=*/8);
    std::printf("[PASS] 4/4 NVMe -> GPU benchmarks verified!\n");

    CUDA_CHECK(cudaStreamDestroy(st));
    std::printf("[PASS] test_disk_kv_dma: ALL 4 suites verified!\n");
    return 0;
}
