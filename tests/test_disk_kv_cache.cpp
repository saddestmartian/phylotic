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

    std::printf("[PASS] 1/13 SHA-256 NIST vectors & deterministic prefix hashing\n");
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

    std::printf("[PASS] 2/13 Round-trip write/read, directory layout, model-fp & kv-mode mismatch rejection\n");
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

    std::printf("[PASS] 3/13 Corruption detection (payload bit-flip, header CRC32C, bad magic, bad version, truncation)\n");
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

    std::printf("[PASS] 4/13 Atomic temp-file + rename replace (0 orphan .tmp files)\n");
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

    std::printf("[PASS] 5/13 Global multi-model LRU eviction under byte cap (hit-refresh protected MRU entry)\n");
}

static void test_from_gb_factory(const std::filesystem::path& root) {
    DiskKvCache c = DiskKvCache::from_gb(root / "gb_check", 32);
    CHECK(c.max_bytes() == 32ULL * 1024ULL * 1024ULL * 1024ULL);
    std::printf("[PASS] 6/13 DiskKvCache::from_gb(32) default quota verified\n");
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

    std::printf("[PASS] 7/13 SHA-256 bit-exactness (16 sizes + chunked) & throughput: sha_ni=%s | scalar=%.1f MB/s (%.2f ms) | active=%.1f MB/s (%.2f ms) | speedup=%.2fx\n",
                detail::Sha256::sha_ni_supported() ? "ON" : "OFF(scalar)",
                sc_mbs, sc_ms, hw_mbs, hw_ms, speedup);
}

static void test_v2_roundtrip_and_merkle_exactness(const std::filesystem::path& root) {
    DiskKvCache cache(root / "v2_suite", 256ULL * 1024ULL * 1024ULL);
    const std::string fp = "model_v2_merkle";

    // 1. Empty payload (0 B) in PHYLKV02
    {
        const std::string ph = "v2_empty_00000000000000000000001";
        CHECK(cache.put_parallel_hash(fp, ph, "K8V8", 0, nullptr, 0, /*flags=*/11) == DiskKvStatus::kOk);
        DiskKvEntryMeta meta;
        CHECK(cache.read_entry_meta(cache.entry_path(fp, ph), meta));
        CHECK(meta.format_version == 2);
        CHECK((meta.payload_offset % 4096ULL) == 0ULL);
        CHECK(meta.payload_bytes == 0);
        CHECK(meta.flags == 11);

        std::vector<uint8_t> out;
        uint64_t toks = 99;
        uint32_t fl = 0;
        CHECK(cache.get(fp, ph, "K8V8", out, &toks, &fl) == DiskKvStatus::kOk);
        CHECK(out.empty() && toks == 0 && fl == 11);

        size_t cb_calls = 0;
        DiskKvEntryMeta smeta;
        CHECK(cache.get_streamed(fp, ph, "K8V8", smeta, StreamReadOptions{},
            [&](const uint8_t*, size_t, uint64_t, int) { ++cb_calls; return true; }) == DiskKvStatus::kOk);
        CHECK(cb_calls == 0 && smeta.format_version == 2);
    }

    // 2. Small unaligned payload (13 B) in PHYLKV02
    {
        const std::string ph = "v2_small_00000000000000000000002";
        const std::vector<uint8_t> payload = make_pattern(13, 0x2B);
        CHECK(cache.put_parallel_hash(fp, ph, "K4V4", 64, payload.data(), payload.size(), 3) == DiskKvStatus::kOk);

        std::vector<uint8_t> got;
        uint64_t toks = 0;
        uint32_t fl = 0;
        CHECK(cache.get(fp, ph, "K4V4", got, &toks, &fl) == DiskKvStatus::kOk);
        CHECK(got == payload && toks == 64 && fl == 3);
    }

    // 3. Multi-chunk unaligned payload (9 MiB + 123 B = 3 Merkle chunks of 4 MiB)
    {
        const std::string ph = "v2_multi_00000000000000000000003";
        const size_t nbytes = (9ULL << 20) + 123ULL;
        const std::vector<uint8_t> payload = make_pattern(nbytes, 0x6D);
        CHECK(cache.put_parallel_hash(fp, ph, "K8V8", 8192, payload.data(), payload.size(), 42, nullptr, /*hash_threads=*/4) == DiskKvStatus::kOk);

        const auto fpath = cache.entry_path(fp, ph);
        DiskKvEntryMeta meta;
        CHECK(cache.read_entry_meta(fpath, meta));
        CHECK(meta.format_version == 2);
        CHECK((meta.payload_offset % 4096ULL) == 0ULL);
        CHECK(meta.payload_bytes == nbytes);
        CHECK(meta.merkle_chunk_bytes == (4u << 20));
        CHECK(meta.file_bytes == meta.payload_offset + nbytes + 3ULL * 32ULL);

        // Independently verify on-disk magic, leaf table, and Merkle root against scalar SHA-256!
        std::ifstream ifs(fpath, std::ios::binary);
        CHECK(ifs.is_open());
        std::array<uint8_t, 96> raw_hdr{};
        ifs.read(reinterpret_cast<char*>(raw_hdr.data()), 96);
        CHECK(std::memcmp(raw_hdr.data(), "PHYLKV02", 8) == 0);
        CHECK(detail::get_u32_le(raw_hdr.data() + 8) == 2u);

        std::vector<uint8_t> expected_leaves(3 * 32);
        for (size_t c = 0; c < 3; ++c) {
            const size_t off = c * (4ULL << 20);
            const size_t len = (std::min)(static_cast<size_t>(4ULL << 20), nbytes - off);
            const auto leaf = detail::Sha256::digest_scalar(payload.data() + off, len);
            std::memcpy(expected_leaves.data() + c * 32, leaf.data(), 32);
        }
        const auto expected_root = detail::Sha256::digest_scalar(expected_leaves.data(), expected_leaves.size());
        CHECK(std::memcmp(raw_hdr.data() + 56, expected_root.data(), 32) == 0);

        std::vector<uint8_t> disk_leaves(3 * 32);
        ifs.seekg(static_cast<std::streamoff>(meta.payload_offset + nbytes), std::ios::beg);
        ifs.read(reinterpret_cast<char*>(disk_leaves.data()), static_cast<std::streamsize>(disk_leaves.size()));
        CHECK(ifs.gcount() == static_cast<std::streamsize>(disk_leaves.size()));
        CHECK(disk_leaves == expected_leaves);

        // Verify get() round-trip
        std::vector<uint8_t> out_get;
        uint64_t toks = 0;
        uint32_t fl = 0;
        CHECK(cache.get(fp, ph, "K8V8", out_get, &toks, &fl) == DiskKvStatus::kOk);
        CHECK(toks == 8192 && fl == 42);
        CHECK(out_get == payload);

        // Verify get_streamed() round-trip
        std::vector<uint8_t> out_stream(nbytes, 0u);
        DiskKvEntryMeta smeta;
        StreamReadOptions sopt;
        sopt.chunk_bytes = 4ULL << 20;
        sopt.queue_depth = 4;
        sopt.hash_threads = 4;
        CHECK(cache.get_streamed(fp, ph, "K8V8", smeta, sopt,
            [&](const uint8_t* chunk, size_t len, uint64_t off, int) -> bool {
                CHECK(off + len <= nbytes);
                std::memcpy(out_stream.data() + off, chunk, len);
                return true;
            }) == DiskKvStatus::kOk);
        CHECK(out_stream == payload);
        CHECK(smeta.token_count == 8192 && smeta.flags == 42 && smeta.format_version == 2);
    }

    std::printf("[PASS] 8/13 PHYLKV02 round-trip (0B, 13B, 9MiB+123B), 4KiB payload_offset & Merkle SHA-256 exactness\n");
}

static void test_v1_backward_compat_streamed(const std::filesystem::path& root) {
    DiskKvCache cache(root / "v1_compat_suite", 128ULL * 1024ULL * 1024ULL);
    const std::string fp = "model_legacy_v1";
    const std::string ph = "v1_compat_0000000000000000000001";
    const size_t nbytes = (9ULL << 20) + 77ULL;
    const std::vector<uint8_t> payload = make_pattern(nbytes, 0xE3);

    CHECK(cache.put_v1(fp, ph, "K8V8", 3333, payload.data(), payload.size(), 9) == DiskKvStatus::kOk);

    const auto fpath = cache.entry_path(fp, ph);
    DiskKvEntryMeta meta;
    CHECK(cache.read_entry_meta(fpath, meta));
    CHECK(meta.format_version == 1);
    CHECK(meta.payload_bytes == nbytes);

    std::vector<uint8_t> out_get;
    uint64_t toks = 0;
    uint32_t fl = 0;
    CHECK(cache.get(fp, ph, "K8V8", out_get, &toks, &fl) == DiskKvStatus::kOk);
    CHECK(toks == 3333 && fl == 9 && out_get == payload);

    std::vector<uint8_t> out_stream(nbytes, 0u);
    DiskKvEntryMeta smeta;
    CHECK(cache.get_streamed(fp, ph, "K8V8", smeta, StreamReadOptions{},
        [&](const uint8_t* chunk, size_t len, uint64_t off, int) -> bool {
            std::memcpy(out_stream.data() + off, chunk, len);
            return true;
        }) == DiskKvStatus::kOk);
    CHECK(smeta.format_version == 1 && !smeta.used_direct_iocp);
    CHECK(out_stream == payload);

    // Flip 1 byte in v1 payload -> get_streamed must reject with kErrCorruptPayload
    flip_byte_in_file(fpath, static_cast<size_t>(meta.payload_offset + (5ULL << 20)), 0x80u);
    CHECK(cache.get_streamed(fp, ph, "K8V8", smeta, StreamReadOptions{},
        [](const uint8_t*, size_t, uint64_t, int) { return true; }) == DiskKvStatus::kErrCorruptPayload);

    std::printf("[PASS] 9/13 PHYLKV01 backward compatibility via get(), get_streamed() & corruption rejection\n");
}

static void test_v2_corruption_rejection(const std::filesystem::path& root) {
    DiskKvCache cache(root / "v2_corrupt_suite", 128ULL * 1024ULL * 1024ULL);
    const std::string fp = "model_v2_corrupt";
    const std::string ph = "v2_corrupt_000000000000000000001";
    const size_t nbytes = (8ULL << 20) + 513ULL; // 3 chunks
    const std::vector<uint8_t> payload = make_pattern(nbytes, 0x4C);
    const auto fpath = cache.entry_path(fp, ph);

    auto rewrite = [&]() {
        CHECK(cache.put_parallel_hash(fp, ph, "K8V8", 4096, payload.data(), payload.size()) == DiskKvStatus::kOk);
    };

    DiskKvEntryMeta meta;
    std::vector<uint8_t> out;

    // 1. Flip 1 byte in chunk 0 of payload
    rewrite();
    CHECK(cache.read_entry_meta(fpath, meta));
    flip_byte_in_file(fpath, static_cast<size_t>(meta.payload_offset + 12345), 0x01u);
    CHECK(cache.get(fp, ph, "K8V8", out) == DiskKvStatus::kErrCorruptPayload);
    CHECK(cache.get_streamed(fp, ph, "K8V8", meta, StreamReadOptions{},
        [](const uint8_t*, size_t, uint64_t, int) { return true; }) == DiskKvStatus::kErrCorruptPayload);

    // 2. Flip 1 byte in last (partial) chunk of payload
    rewrite();
    CHECK(cache.read_entry_meta(fpath, meta));
    flip_byte_in_file(fpath, static_cast<size_t>(meta.payload_offset + nbytes - 1), 0x02u);
    CHECK(cache.get(fp, ph, "K8V8", out) == DiskKvStatus::kErrCorruptPayload);
    CHECK(cache.get_streamed(fp, ph, "K8V8", meta, StreamReadOptions{},
        [](const uint8_t*, size_t, uint64_t, int) { return true; }) == DiskKvStatus::kErrCorruptPayload);

    // 3. Flip 1 byte in trailing Merkle leaf table
    rewrite();
    CHECK(cache.read_entry_meta(fpath, meta));
    flip_byte_in_file(fpath, static_cast<size_t>(meta.payload_offset + nbytes + 40), 0x40u);
    CHECK(cache.get(fp, ph, "K8V8", out) == DiskKvStatus::kErrCorruptPayload);
    CHECK(cache.get_streamed(fp, ph, "K8V8", meta, StreamReadOptions{},
        [](const uint8_t*, size_t, uint64_t, int) { return true; }) == DiskKvStatus::kErrCorruptPayload);

    // 4. Flip 1 byte in header merkle_chunk_bytes -> CRC32C / header validation catches it
    rewrite();
    flip_byte_in_file(fpath, 88, 0x01u);
    CHECK(cache.get_streamed(fp, ph, "K8V8", meta, StreamReadOptions{},
        [](const uint8_t*, size_t, uint64_t, int) { return true; }) == DiskKvStatus::kErrCorruptHeader);

    // 5. Truncate trailing leaf table -> kErrCorruptHeader
    rewrite();
    CHECK(cache.read_entry_meta(fpath, meta));
    std::filesystem::resize_file(fpath, static_cast<uintmax_t>(meta.file_bytes - 8));
    CHECK(cache.get_streamed(fp, ph, "K8V8", meta, StreamReadOptions{},
        [](const uint8_t*, size_t, uint64_t, int) { return true; }) == DiskKvStatus::kErrCorruptHeader);

    std::printf("[PASS] 10/13 PHYLKV02 single-byte corruption rejection (chunk 0, last chunk, leaf table, header, truncation)\n");
}

static void test_iocp_direct_and_unaligned_fallbacks(const std::filesystem::path& root) {
    DiskKvCache cache(root / "iocp_fallback_suite", 128ULL * 1024ULL * 1024ULL);
    const std::string fp = "model_iocp_test";
    const std::string ph = "iocp_test_0000000000000000000001";
    const size_t nbytes = (12ULL << 20) + 4095ULL; // 4 chunks (3x4MiB + 4095B)
    const std::vector<uint8_t> payload = make_pattern(nbytes, 0x91);
    CHECK(cache.put_parallel_hash(fp, ph, "K8V8", 12000, payload.data(), payload.size()) == DiskKvStatus::kOk);

    // 1. Direct IOCP with aligned external buffers
    {
        constexpr size_t kChunk = 4ULL << 20;
        constexpr int kBufs = 4;
        std::vector<void*> aligned_ptrs(kBufs, nullptr);
        for (int i = 0; i < kBufs; ++i) {
#ifdef _WIN32
            aligned_ptrs[i] = _aligned_malloc(kChunk, 4096);
#else
            CHECK(posix_memalign(&aligned_ptrs[i], 4096, kChunk) == 0);
#endif
            CHECK(aligned_ptrs[i] != nullptr);
        }

        std::vector<uint8_t> out(nbytes, 0u);
        std::atomic<int> slot_sync_calls{0};
        StreamReadOptions sopt;
        sopt.chunk_bytes           = kChunk;
        sopt.queue_depth           = 4;
        sopt.hash_threads          = 4;
        sopt.external_aligned_bufs = aligned_ptrs.data();
        sopt.external_buf_count    = kBufs;
        sopt.wait_slot_ready       = [&](int buf_idx) -> bool {
            CHECK(buf_idx >= 0 && buf_idx < kBufs);
            slot_sync_calls.fetch_add(1, std::memory_order_relaxed);
            return true;
        };

        DiskKvEntryMeta meta;
        CHECK(cache.get_streamed(fp, ph, "K8V8", meta, sopt,
            [&](const uint8_t* chunk, size_t len, uint64_t off, int buf_idx) -> bool {
                CHECK(buf_idx >= 0 && buf_idx < kBufs);
                CHECK(chunk == static_cast<const uint8_t*>(aligned_ptrs[static_cast<size_t>(buf_idx)]));
                std::memcpy(out.data() + off, chunk, len);
                return true;
            }) == DiskKvStatus::kOk);
        CHECK(out == payload);
#ifdef _WIN32
        CHECK(meta.used_direct_iocp);
#endif
        for (void* p : aligned_ptrs) {
#ifdef _WIN32
            _aligned_free(p);
#else
            std::free(p);
#endif
        }
    }

    // 2. Deliberately unaligned external buffer -> automatic buffered fallback!
    {
        constexpr size_t kChunk = 4ULL << 20;
        std::vector<uint8_t> raw0(kChunk + 64, 0u);
        std::vector<uint8_t> raw1(kChunk + 64, 0u);
        void* unaligned_ptrs[2] = { raw0.data() + 17, raw1.data() + 23 };

        std::vector<uint8_t> out(nbytes, 0u);
        StreamReadOptions sopt;
        sopt.chunk_bytes           = kChunk;
        sopt.queue_depth           = 2;
        sopt.hash_threads          = 2;
        sopt.external_aligned_bufs = unaligned_ptrs;
        sopt.external_buf_count    = 2;

        DiskKvEntryMeta meta;
        CHECK(cache.get_streamed(fp, ph, "K8V8", meta, sopt,
            [&](const uint8_t* chunk, size_t len, uint64_t off, int) -> bool {
                std::memcpy(out.data() + off, chunk, len);
                return true;
            }) == DiskKvStatus::kOk);
        CHECK(!meta.used_direct_iocp);
        CHECK(out == payload);
    }

    // 3. Sub-leaf chunk size (1 MiB chunks reading a 4 MiB Merkle file) -> rolling leaf verification!
    {
        std::vector<uint8_t> out(nbytes, 0u);
        StreamReadOptions sopt;
        sopt.chunk_bytes = 1ULL << 20;
        sopt.queue_depth = 2;
        sopt.hash_threads = 2;

        DiskKvEntryMeta meta;
        CHECK(cache.get_streamed(fp, ph, "K8V8", meta, sopt,
            [&](const uint8_t* chunk, size_t len, uint64_t off, int) -> bool {
                std::memcpy(out.data() + off, chunk, len);
                return true;
            }) == DiskKvStatus::kOk);
        CHECK(!meta.used_direct_iocp);
        CHECK(out == payload);
    }

    // 4. force_buffered = true
    {
        std::vector<uint8_t> out(nbytes, 0u);
        StreamReadOptions sopt;
        sopt.force_buffered = true;
        DiskKvEntryMeta meta;
        CHECK(cache.get_streamed(fp, ph, "K8V8", meta, sopt,
            [&](const uint8_t* chunk, size_t len, uint64_t off, int) -> bool {
                std::memcpy(out.data() + off, chunk, len);
                return true;
            }) == DiskKvStatus::kOk);
        CHECK(!meta.used_direct_iocp);
        CHECK(out == payload);
    }

    std::printf("[PASS] 11/13 Win32 Direct IOCP + unaligned buffer + sub-leaf chunk + force_buffered fallback verified\n");
}

static void test_early_abort_safety(const std::filesystem::path& root) {
    DiskKvCache cache(root / "abort_suite", 64ULL * 1024ULL * 1024ULL);
    const std::string fp = "model_abort";
    const std::string ph = "abort_test_000000000000000000001";
    const std::vector<uint8_t> payload = make_pattern(20ULL << 20, 0x33);
    CHECK(cache.put_parallel_hash(fp, ph, "K8V8", 2048, payload.data(), payload.size()) == DiskKvStatus::kOk);

    std::atomic<int> seen{0};
    DiskKvEntryMeta meta;
    StreamReadOptions sopt;
    sopt.queue_depth = 4;
    sopt.hash_threads = 4;
    const DiskKvStatus st = cache.get_streamed(fp, ph, "K8V8", meta, sopt,
        [&](const uint8_t*, size_t, uint64_t, int) -> bool {
            return seen.fetch_add(1) < 1; // abort on 2nd chunk
        });
    CHECK(st == DiskKvStatus::kErrIo);
    CHECK(seen.load() >= 2);
    std::printf("[PASS] 12/13 Early callback abort cleanly cancels & drains IOCP + hash pool\n");
}

static void test_256mb_throughput_check(const std::filesystem::path& root) {
    constexpr size_t kBytes = 256ULL << 20;
    DiskKvCache cache(root / "bench_256mb", 1024ULL * 1024ULL * 1024ULL);
    const std::string fp = "model_bench_256mb";
    const std::string ph = "bench_256mb_00000000000000000001";

    std::vector<uint8_t> payload(kBytes);
    // Fast deterministic fill (64-bit pattern)
    auto* p64 = reinterpret_cast<uint64_t*>(payload.data());
    const size_t n64 = kBytes / sizeof(uint64_t);
    for (size_t i = 0; i < n64; ++i) {
        p64[i] = i * 0x9E3779B97F4A7C15ULL ^ 0xA5A55A5A12345678ULL;
    }

    const auto tw0 = std::chrono::steady_clock::now();
    CHECK(cache.put_parallel_hash(fp, ph, "K8V8", 32768, payload.data(), payload.size(), 0, nullptr, /*hash_threads=*/8) == DiskKvStatus::kOk);
    const auto tw1 = std::chrono::steady_clock::now();
    const double write_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();

    // Stream-read 256 MiB with direct IOCP + 8T SHA-NI (zero pageable alloc inside stream!)
    uint64_t total_rx = 0;
    uint64_t checksum_xor = 0;
    uint64_t ref_xor = 0;
    for (size_t i = 0; i < n64; i += 512) ref_xor ^= p64[i];

    DiskKvEntryMeta meta;
    StreamReadOptions sopt;
    sopt.chunk_bytes  = 4ULL << 20;
    sopt.queue_depth  = 4;
    sopt.hash_threads = 8;

    const auto tr0 = std::chrono::steady_clock::now();
    CHECK(cache.get_streamed(fp, ph, "K8V8", meta, sopt,
        [&](const uint8_t* chunk, size_t len, uint64_t off, int) -> bool {
            total_rx += len;
            const auto* c64 = reinterpret_cast<const uint64_t*>(chunk);
            const size_t cn64 = len / sizeof(uint64_t);
            const size_t base64 = static_cast<size_t>(off / sizeof(uint64_t));
            for (size_t i = 0; i < cn64; i += 512) {
                if (((base64 + i) % 512) == 0) checksum_xor ^= c64[i];
            }
            return true;
        }) == DiskKvStatus::kOk);
    const auto tr1 = std::chrono::steady_clock::now();
    const double read_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
    CHECK(total_rx == kBytes);
    CHECK(checksum_xor == ref_xor);

    const double gb = static_cast<double>(kBytes) / (1024.0 * 1024.0 * 1024.0);
    const double write_gbs = gb / (write_ms / 1000.0);
    const double read_gbs  = gb / (read_ms / 1000.0);

    std::printf("[PASS] 13/13 256 MiB PHYLKV02 benchmark: direct_iocp=%s | put_parallel_hash=%.2f ms (%.2f GB/s) | get_streamed=%.2f ms (%.2f GB/s)\n",
                meta.used_direct_iocp ? "YES" : "NO",
                write_ms, write_gbs, read_ms, read_gbs);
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
    test_v2_roundtrip_and_merkle_exactness(tmp.dir);
    test_v1_backward_compat_streamed(tmp.dir);
    test_v2_corruption_rejection(tmp.dir);
    test_iocp_direct_and_unaligned_fallbacks(tmp.dir);
    test_early_abort_safety(tmp.dir);
    test_256mb_throughput_check(tmp.dir);
    std::printf("[PASS] test_disk_kv_cache: ALL 13 suites verified!\n");
    return 0;
}
