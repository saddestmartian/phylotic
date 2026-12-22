// Pure C++20 L0 CPU Unit Test for Persistent NVMe Disk KV Prefix Cache (`test_disk_kv_cache.cpp`)
// ZERO CUDA required!
//
// Verifies:
//   1. FIPS 180-4 SHA-256 NIST test vector & deterministic token prefix hashing.
//   2. Round-trip write/read + structured directory layout `<dir>/<model_fp>/<hash>.kvcache` + `list_entries`.
//   3. Strict model-fingerprint & kv-mode mismatch rejection.
//   4. Bit-flip corruption detection (payload bit-flip, header bit-flip, bad magic, bad version, truncation).
//   5. Atomic temp-file + rename replace with zero leftover `.tmp.*` files.
//   6. Global LRU eviction under byte cap (including hit-refresh recency & multi-model eviction).

#include "optc/disk_kv_cache.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

struct TempDirGuard {
    std::filesystem::path dir;
    TempDirGuard() {
        const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() / ("phylotic_test_disk_kv_" + std::to_string(now_ns));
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

static std::vector<uint8_t> make_pattern(size_t n, uint8_t seed) {
    std::vector<uint8_t> buf(n);
    for (size_t i = 0; i < n; ++i) {
        buf[i] = static_cast<uint8_t>((i * 131u + seed * 17u + (i >> 5)) & 0xFFu);
    }
    return buf;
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

static void test_sha256_and_prefix_hashing() {
    const std::string h_abc = DiskKvCache::sha256_hex("abc", 3);
    CHECK(h_abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    const std::string h_empty = DiskKvCache::sha256_hex("", 0);
    CHECK(h_empty == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    std::vector<int32_t> toks1 = {1, 42, 999, 12345, 7};
    std::vector<int32_t> toks2 = {1, 42, 999, 12346, 7};
    const std::string ph1 = DiskKvCache::hash_tokens_hex(toks1);
    const std::string ph1b = DiskKvCache::hash_tokens_hex(toks1);
    const std::string ph2 = DiskKvCache::hash_tokens_hex(toks2);
    CHECK(ph1.size() == 32);
    CHECK(ph1 == ph1b);
    CHECK(ph1 != ph2);

    const std::string fp = DiskKvCache::make_model_fingerprint("Muse-Glimmer-1.5-30B", "dense_hybrid", 16000000000ULL);
    CHECK(!fp.empty() && fp.find("Muse-Glimmer") != std::string::npos);

    std::printf("[PASS] 1/6 SHA-256 NIST vectors & deterministic prefix hashing\n");
}

static void test_roundtrip_and_mismatch_rejection(const std::filesystem::path& root) {
    DiskKvCache cache(root, 64ULL * 1024ULL * 1024ULL);

    const std::string fp_a = DiskKvCache::make_model_fingerprint("ModelA", "qwen4_exp", 20000000000ULL);
    const std::string fp_b = DiskKvCache::make_model_fingerprint("ModelB", "dense_hybrid", 16000000000ULL);
    const std::vector<int32_t> prefix = {10, 20, 30, 40, 50, 60};
    const std::string p_hash = DiskKvCache::hash_tokens_hex(prefix);
    const std::vector<uint8_t> payload = make_pattern(65536, 0x3A);

    CHECK(cache.put(fp_a, p_hash, "K8V8", 4096, payload.data(), payload.size(), /*flags=*/7) == DiskKvStatus::kOk);

    // Check expected file path structure
    const auto expected_file = cache.entry_path(fp_a, p_hash);
    CHECK(std::filesystem::exists(expected_file));
    CHECK(expected_file.extension() == ".kvcache");

    // Round-trip read
    std::vector<uint8_t> read_back;
    uint64_t tok_cnt = 0;
    uint32_t flags = 0;
    CHECK(cache.get(fp_a, p_hash, "K8V8", read_back, &tok_cnt, &flags) == DiskKvStatus::kOk);
    CHECK(tok_cnt == 4096);
    CHECK(flags == 7);
    CHECK(read_back == payload);

    // list_entries check
    const auto entries = cache.list_entries(fp_a);
    CHECK(entries.size() == 1);
    CHECK(entries[0].token_count == 4096);
    CHECK(entries[0].kv_mode == "K8V8");
    CHECK(entries[0].payload_bytes == payload.size());

    // KV-mode mismatch rejection (e.g. switched server from K8V8 to K4V4)
    read_back.assign(16, 0xFF);
    CHECK(cache.get(fp_a, p_hash, "K4V4", read_back, &tok_cnt) == DiskKvStatus::kErrKvModeMismatch);
    CHECK(read_back.empty());

    // Model-fingerprint mismatch rejection (simulate misfiled snapshot under ModelB directory)
    const auto spoof_dst = cache.entry_path(fp_b, p_hash);
    std::filesystem::create_directories(spoof_dst.parent_path());
    std::filesystem::copy_file(expected_file, spoof_dst, std::filesystem::copy_options::overwrite_existing);
    CHECK(cache.get(fp_b, p_hash, "K8V8", read_back, &tok_cnt) == DiskKvStatus::kErrModelMismatch);
    CHECK(read_back.empty());
    CHECK(cache.remove(fp_b, p_hash));

    // Not found check
    CHECK(cache.get(fp_a, "deadbeef00000000deadbeef00000000", "K8V8", read_back) == DiskKvStatus::kNotFound);

    std::printf("[PASS] 2/6 Round-trip write/read, directory layout, model-fp & kv-mode mismatch rejection\n");
}

static void test_corruption_detection(const std::filesystem::path& root) {
    DiskKvCache cache(root / "corrupt_suite", 16ULL * 1024ULL * 1024ULL);
    const std::string fp = "model_corrupt_test";
    const std::string ph = "0123456789abcdef0123456789abcdef";
    const std::vector<uint8_t> payload = make_pattern(8192, 0x77);
    std::vector<uint8_t> out;

    // 1. Payload single-bit flip -> kErrCorruptPayload
    CHECK(cache.put(fp, ph, "K4V4", 1024, payload.data(), payload.size()) == DiskKvStatus::kOk);
    const auto fpath = cache.entry_path(fp, ph);
    const size_t fsize = static_cast<size_t>(std::filesystem::file_size(fpath));
    flip_byte_in_file(fpath, fsize - 123, 0x04u);
    CHECK(cache.get(fp, ph, "K4V4", out) == DiskKvStatus::kErrCorruptPayload);
    CHECK(out.empty());

    // 2. Header token_count bit flip -> kErrCorruptHeader (CRC32C catches it!)
    CHECK(cache.put(fp, ph, "K4V4", 1024, payload.data(), payload.size()) == DiskKvStatus::kOk);
    flip_byte_in_file(fpath, 16, 0x01u);
    CHECK(cache.get(fp, ph, "K4V4", out) == DiskKvStatus::kErrCorruptHeader);
    CHECK(out.empty());

    // 3. Bad magic -> kErrBadMagic
    CHECK(cache.put(fp, ph, "K4V4", 1024, payload.data(), payload.size()) == DiskKvStatus::kOk);
    flip_byte_in_file(fpath, 0, 0xFFu);
    CHECK(cache.get(fp, ph, "K4V4", out) == DiskKvStatus::kErrBadMagic);

    // 4. Bad format version -> kErrBadVersion
    CHECK(cache.put(fp, ph, "K4V4", 1024, payload.data(), payload.size()) == DiskKvStatus::kOk);
    flip_byte_in_file(fpath, 8, 0x02u);
    CHECK(cache.get(fp, ph, "K4V4", out) == DiskKvStatus::kErrBadVersion);

    // 5. Truncated file -> kErrCorruptHeader
    CHECK(cache.put(fp, ph, "K4V4", 1024, payload.data(), payload.size()) == DiskKvStatus::kOk);
    std::filesystem::resize_file(fpath, fsize - 17);
    CHECK(cache.get(fp, ph, "K4V4", out) == DiskKvStatus::kErrCorruptHeader);

    std::printf("[PASS] 3/6 Corruption detection (payload bit-flip, header CRC32C, bad magic, bad version, truncation)\n");
}

static void test_atomic_replace(const std::filesystem::path& root) {
    const auto sub = root / "atomic_suite";
    DiskKvCache cache(sub, 16ULL * 1024ULL * 1024ULL);
    const std::string fp = "model_atomic";
    const std::string ph = "abcdef0123456789abcdef0123456789";

    const std::vector<uint8_t> p1 = make_pattern(4096, 0x11);
    const std::vector<uint8_t> p2 = make_pattern(12288, 0x99);

    CHECK(cache.put(fp, ph, "K8V8", 512, p1.data(), p1.size()) == DiskKvStatus::kOk);
    CHECK(cache.put(fp, ph, "K8V8", 2048, p2.data(), p2.size()) == DiskKvStatus::kOk);

    std::vector<uint8_t> out;
    uint64_t toks = 0;
    CHECK(cache.get(fp, ph, "K8V8", out, &toks) == DiskKvStatus::kOk);
    CHECK(toks == 2048);
    CHECK(out == p2);

    // Verify ZERO orphan `.tmp.*` files remain
    int tmp_files = 0;
    for (const auto& de : std::filesystem::recursive_directory_iterator(sub)) {
        if (de.path().filename().string().find(".tmp.") != std::string::npos) {
            ++tmp_files;
        }
    }
    CHECK(tmp_files == 0);

    std::printf("[PASS] 4/6 Atomic temp-file + rename replace (0 orphan .tmp files)\n");
}

static void test_lru_eviction_under_byte_cap(const std::filesystem::path& root) {
    const auto sub = root / "lru_suite";
    // Each 4096-byte payload + 96-byte header + ~12-byte fp + 4-byte kv_mode = ~4208 bytes on disk.
    // Cap at 9500 bytes -> holds at most 2 entries, triggers eviction on 3rd!
    DiskKvCache cache(sub, 9500ULL);

    const std::string fp1 = "model_one";
    const std::string fp2 = "model_two";
    const std::vector<uint8_t> pA = make_pattern(4096, 0xA1);
    const std::vector<uint8_t> pB = make_pattern(4096, 0xB2);
    const std::vector<uint8_t> pC = make_pattern(4096, 0xC3);

    CHECK(cache.put(fp1, "aaaa000000000001", "K8V8", 100, pA.data(), pA.size()) == DiskKvStatus::kOk);
    CHECK(cache.put(fp2, "bbbb000000000002", "K8V8", 200, pB.data(), pB.size()) == DiskKvStatus::kOk);
    CHECK(cache.total_cached_bytes() <= 9500ULL);

    // Touch A via cache hit -> A becomes MRU, B becomes LRU victim!
    std::vector<uint8_t> out;
    CHECK(cache.get(fp1, "aaaa000000000001", "K8V8", out) == DiskKvStatus::kOk);
    CHECK(out == pA);

    // Write C -> exceeds 9500 bytes -> must evict B (oldest), keeping A and C!
    DiskKvEvictStats ev{};
    CHECK(cache.put(fp1, "cccc000000000003", "K8V8", 300, pC.data(), pC.size(), 0, &ev) == DiskKvStatus::kOk);
    CHECK(ev.files_evicted == 1);
    CHECK(ev.bytes_evicted >= 4096ULL);
    CHECK(cache.total_cached_bytes() <= 9500ULL);

    // Verify B was evicted while A and C remain readable and exact!
    CHECK(cache.get(fp2, "bbbb000000000002", "K8V8", out) == DiskKvStatus::kNotFound);
    CHECK(cache.get(fp1, "aaaa000000000001", "K8V8", out) == DiskKvStatus::kOk && out == pA);
    CHECK(cache.get(fp1, "cccc000000000003", "K8V8", out) == DiskKvStatus::kOk && out == pC);

    // Now lower cap to 5000 bytes and call explicit enforce_quota -> must evict A (older than C)!
    cache.set_max_bytes(5000ULL);
    const DiskKvEvictStats ev2 = cache.enforce_quota();
    CHECK(ev2.files_evicted == 1);
    CHECK(cache.total_cached_bytes() <= 5000ULL);
    CHECK(cache.get(fp1, "aaaa000000000001", "K8V8", out) == DiskKvStatus::kNotFound);
    CHECK(cache.get(fp1, "cccc000000000003", "K8V8", out) == DiskKvStatus::kOk && out == pC);

    std::printf("[PASS] 5/6 Global multi-model LRU eviction under byte cap (hit-refresh protected MRU entry)\n");
}

static void test_from_gb_factory(const std::filesystem::path& root) {
    DiskKvCache c = DiskKvCache::from_gb(root / "gb_check", 32);
    CHECK(c.max_bytes() == 32ULL * 1024ULL * 1024ULL * 1024ULL);
    std::printf("[PASS] 6/7 DiskKvCache::from_gb(32) default quota verified\n");
}

static void test_shani_vs_scalar_exactness_and_throughput() {
    // Verify 100% FIPS 180-4 bit-exactness across block boundaries, unaligned lengths, and streaming chunked updates!
    const size_t test_sizes[] = {0, 1, 3, 55, 56, 57, 63, 64, 65, 127, 128, 129, 1000, 4096, 65537, 1024 * 1024};
    for (size_t sz : test_sizes) {
        const std::vector<uint8_t> data = make_pattern(sz, static_cast<uint8_t>(sz & 0xFFu));
        const auto d_fast   = detail::Sha256::digest(data.data(), data.size());
        const auto d_scalar = detail::Sha256::digest_scalar(data.data(), data.size());
        CHECK(d_fast == d_scalar);

        // Also verify streaming chunked update (odd chunk size 37 bytes) matches single-shot bit-for-bit!
        detail::Sha256 streamed;
        size_t off = 0;
        while (off < data.size()) {
            const size_t n = (std::min)(static_cast<size_t>(37), data.size() - off);
            streamed.update(data.data() + off, n);
            off += n;
        }
        CHECK(streamed.final_bytes() == d_scalar);
    }

    // Throughput benchmark on 32 MiB buffer: scalar vs active (SHA-NI on supported x86-64 CPUs)
    constexpr size_t kBenchBytes = 32ULL * 1024ULL * 1024ULL;
    const std::vector<uint8_t> big = make_pattern(kBenchBytes, 0x5Au);

    const auto t0 = std::chrono::steady_clock::now();
    const auto d_sc = detail::Sha256::digest_scalar(big.data(), big.size());
    const auto t1 = std::chrono::steady_clock::now();
    const auto d_hw = detail::Sha256::digest(big.data(), big.size());
    const auto t2 = std::chrono::steady_clock::now();
    CHECK(d_hw == d_sc);

    const double sc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double hw_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double mb    = static_cast<double>(kBenchBytes) / (1024.0 * 1024.0);
    const double sc_mbs = mb / (sc_ms / 1000.0);
    const double hw_mbs = mb / (hw_ms / 1000.0);
    const double speedup = hw_mbs / (sc_mbs > 1e-6 ? sc_mbs : 1e-6);

    std::printf("[PASS] 7/7 SHA-256 bit-exactness (16 sizes + chunked) & throughput: sha_ni=%s | scalar=%.1f MB/s (%.2f ms) | active=%.1f MB/s (%.2f ms) | speedup=%.2fx\n",
                detail::Sha256::sha_ni_supported() ? "ON" : "OFF(scalar)",
                sc_mbs, sc_ms, hw_mbs, hw_ms, speedup);
}

int main() {
    TempDirGuard tmp;
    test_sha256_and_prefix_hashing();
    test_roundtrip_and_mismatch_rejection(tmp.dir);
    test_corruption_detection(tmp.dir);
    test_atomic_replace(tmp.dir);
    test_lru_eviction_under_byte_cap(tmp.dir);
    test_from_gb_factory(tmp.dir);
    test_shani_vs_scalar_exactness_and_throughput();
    std::printf("[PASS] test_disk_kv_cache: ALL 7 suites verified!\n");
    return 0;
}
