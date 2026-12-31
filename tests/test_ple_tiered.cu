// CPU Unit Test Suite: Zipf-Tiered Contiguous PLE Hot Tier (`OPZHv001`)
// Covers:
//   1. OpZipfHotHeader binary layout, FNV-1a CRC, source_identity_fnv1a, & PleZipfHotTable lookup parity
//   2. DirectNvmePleStore (62 B/row ng3) + Zipf-Hot Tier: 0-ULP parity, >=85% NVMe fault reduction,
//      zero duplication into dynamic CLOCK cache, skip-hot-tier telemetry accuracy, & clear fallback
//   3. HostPleStore (128 B/row DF11_FP8) + Zipf-Hot Tier + PleHostZipfCache: 0-ULP parity across
//      fetch_fp8_row, fetch_rows, gather_tokens (serial & parallel), and gather_tokens_tree
//   4. Strict corrupt-header, overflow, disjoint-section, euclid-flag, & cross-model identity rejection (16 cases!)
//   5. Multi-threaded lock-free concurrency stress test (8 threads x 100K probes)
//   6. Optional cross-language Python -> C++ real-file verification (`--verify-ng3`, `--verify-df11`)

#include "optc/ple_store.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace optc;

#define CHECK(cond)                                                                               \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

namespace {

static uint64_t xorshift64(uint64_t& s) noexcept {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

static PleHashParams make_test_params(uint64_t total_rows, int32_t eos = 248044) {
    PleHashParams p{};
    p.eos = eos;
    p.weight_scale = 0.005126953125f;
    p.multipliers[0] = 23703573157769LL;
    p.multipliers[1] = 20109073645365LL;
    p.multipliers[2] = 8052911324071LL;
    const int64_t per_head = static_cast<int64_t>(total_rows / kPleNgramHeads);
    for (int h = 0; h < kPleNgramHeads; ++h) {
        p.head_sizes[h] = per_head - (h % 3);
        p.head_offsets[h] = static_cast<int64_t>(h) * per_head;
    }
    p.shard_rows = total_rows / 4;
    p.total_rows = total_rows;
    p.valid = true;
    return p;
}

static uint64_t compute_table_identity(
    const std::vector<uint8_t>& full_table,
    uint64_t total_rows,
    size_t row_bytes,
    uint64_t backing_header_crc = 0ULL
) {
    uint64_t rids[16];
    ple_source_identity_sample_rows(total_rows, rids);
    std::vector<uint8_t> sample(16ULL * row_bytes);
    for (int i = 0; i < 16; ++i) {
        std::memcpy(sample.data() + static_cast<size_t>(i) * row_bytes,
                    full_table.data() + rids[i] * row_bytes, row_bytes);
    }
    return ple_compute_source_identity_fnv1a(
        backing_header_crc, total_rows, static_cast<uint32_t>(row_bytes), sample.data());
}

static std::string write_opzh_file(
    const std::string& path,
    const std::vector<uint32_t>& row_ids,
    const std::vector<uint8_t>& rows_data,
    size_t row_bytes,
    const PleHashParams& params,
    bool is_euclid,
    uint64_t source_identity_fnv1a
) {
    const size_t n_hot = row_ids.size();
    size_t ht_cap = 2;
    while (ht_cap <= n_hot || ht_cap * 7ULL < n_hot * 10ULL) ht_cap <<= 1;

    std::vector<PleZipfHotTable::Bucket> buckets(ht_cap, PleZipfHotTable::Bucket{PleZipfHotTable::kEmptyKey, 0u});
    const size_t mask = ht_cap - 1ULL;
    for (size_t i = 0; i < n_hot; ++i) {
        const uint32_t k = row_ids[i];
        size_t b = static_cast<size_t>(PleZipfHotTable::hash64(static_cast<uint64_t>(k))) & mask;
        while (buckets[b].key != PleZipfHotTable::kEmptyKey) {
            b = (b + 1ULL) & mask;
        }
        buckets[b] = PleZipfHotTable::Bucket{k, static_cast<uint32_t>(i)};
    }

    const size_t buckets_off = 4096ULL;
    const size_t buckets_bytes = ht_cap * sizeof(PleZipfHotTable::Bucket);
    const size_t rows_off = PleZipfHotTable::align4k(buckets_off + buckets_bytes);
    const size_t rows_bytes = n_hot * row_bytes;
    const size_t end_pad = PleZipfHotTable::align4k(rows_off + rows_bytes);

    OpZipfHotHeader hdr{};
    std::memcpy(hdr.magic, kOpZipfHotMagic, 8);
    hdr.version = kOpZipfHotVersion;
    hdr.flags = is_euclid ? kOpZipfHotFlagEuclid : 0u;
    hdr.row_bytes = static_cast<uint32_t>(row_bytes);
    hdr.eos_token_id = params.eos;
    hdr.total_table_rows = params.total_rows;
    hdr.num_hot_rows = n_hot;
    hdr.ht_cap = ht_cap;
    hdr.buckets_offset = buckets_off;
    hdr.buckets_bytes = buckets_bytes;
    hdr.rows_offset = rows_off;
    hdr.rows_bytes = rows_bytes;
    hdr.params_fnv1a = ple_hash_params_fnv1a(params);
    hdr.source_identity_fnv1a = source_identity_fnv1a;
    for (int i = 0; i < 3; ++i) hdr.multipliers[i] = params.multipliers[i];
    for (int h = 0; h < kPleNgramHeads; ++h) {
        hdr.head_sizes[h] = params.head_sizes[h];
        hdr.head_offsets[h] = params.head_offsets[h];
    }
    hdr.header_crc_fnv1a = ple_fnv1a_64(&hdr, offsetof(OpZipfHotHeader, header_crc_fnv1a));

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot create " + path);
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    std::vector<uint8_t> zeros(4096, 0);
    f.seekp(static_cast<std::streamoff>(buckets_off));
    f.write(reinterpret_cast<const char*>(buckets.data()), static_cast<std::streamsize>(buckets_bytes));
    f.seekp(static_cast<std::streamoff>(rows_off));
    f.write(reinterpret_cast<const char*>(rows_data.data()), static_cast<std::streamsize>(rows_bytes));
    if (end_pad > rows_off + rows_bytes) {
        f.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(end_pad - (rows_off + rows_bytes)));
    }
    f.close();
    return path;
}

static void expect_throws(const char* label, const std::function<void()>& fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) {
        std::fprintf(stderr, "FAIL: expected exception for %s\n", label);
        std::exit(1);
    }
}

static void test_suite1_hot_table_parity_and_boundaries(const std::filesystem::path& tmp_dir) {
    const uint64_t total_rows = 16384;
    const size_t rb = kOpNg3RowBytes; // 62 B
    const auto params = make_test_params(total_rows);

    std::vector<uint8_t> full_table(total_rows * rb);
    uint64_t rng = 0x123456789ABCDEFULL;
    for (size_t i = 0; i < full_table.size(); ++i) {
        full_table[i] = static_cast<uint8_t>(xorshift64(rng) & 0xFFu);
    }
    const uint64_t src_id = compute_table_identity(full_table, total_rows, rb);

    std::vector<uint32_t> hot_ids;
    std::vector<uint8_t> hot_rows;
    for (uint32_t r = 0; r < total_rows; ++r) {
        if (r == 0 || r == total_rows - 1 || (r % 4 == 0)) {
            hot_ids.push_back(r);
            hot_rows.insert(hot_rows.end(), full_table.begin() + r * rb, full_table.begin() + (r + 1) * rb);
        }
    }

    const std::string hot_path = (tmp_dir / "suite1.ple.hot").string();
    write_opzh_file(hot_path, hot_ids, hot_rows, rb, params, /*is_euclid=*/true, src_id);

    size_t probed_bytes = 0;
    const auto phdr = PleZipfHotTable::probe_header(hot_path, &probed_bytes, &params, rb, 1, src_id);
    CHECK(phdr.num_hot_rows == hot_ids.size());
    CHECK(phdr.row_bytes == rb);
    CHECK(phdr.source_identity_fnv1a == src_id);
    CHECK(probed_bytes > 0);

    PleZipfHotTable tbl;
    tbl.load_file(hot_path, &params, rb, /*expected_euclid=*/1, src_id);
    CHECK(tbl.enabled());
#ifdef _WIN32
    CHECK(tbl.loaded_via_iocp());
#endif
    CHECK(tbl.num_hot_rows() == hot_ids.size());
    CHECK(tbl.allocated_bytes() == probed_bytes);

    std::vector<uint8_t> out(rb);
    size_t hits = 0, misses = 0;
    for (uint64_t r = 0; r < total_rows; ++r) {
        const bool expect_hit = (r == 0 || r == total_rows - 1 || (r % 4 == 0));
        const bool got = tbl.lookup_and_copy(r, out.data());
        CHECK(got == expect_hit);
        if (got) {
            CHECK(std::memcmp(out.data(), full_table.data() + r * rb, rb) == 0);
            ++hits;
        } else {
            ++misses;
        }
    }
    CHECK(!tbl.lookup_and_copy(total_rows, out.data()));
    CHECK(!tbl.lookup_and_copy(UINT32_MAX, out.data()));
    CHECK(!tbl.lookup_and_copy(UINT64_MAX, out.data()));
    std::printf("[PASS] Suite 1: PleZipfHotTable OPZHv001 file roundtrip & boundaries (%zu hits, %zu misses, %.2f ms)\n",
                hits, misses, tbl.load_ms());
}

static void test_suite2_direct_nvme_fault_reduction(const std::filesystem::path& tmp_dir) {
    const uint64_t total_rows = 32768;
    const size_t rb = kOpNg3RowBytes; // 62 B
    const auto params = make_test_params(total_rows);

    std::vector<uint8_t> full_table(total_rows * rb);
    uint64_t rng = 0xCAFEBABE1337ULL;
    for (size_t i = 0; i < full_table.size(); ++i) {
        full_table[i] = static_cast<uint8_t>(xorshift64(rng) & 0xFFu);
    }
    const uint64_t src_id = compute_table_identity(full_table, total_rows, rb);

    const std::string flat_path = (tmp_dir / "suite2_backing.ple").string();
    {
        std::ofstream f(flat_path, std::ios::binary | std::ios::trunc);
        std::vector<uint8_t> hdr_pad(4096, 0);
        f.write(reinterpret_cast<const char*>(hdr_pad.data()), 4096);
        f.write(reinterpret_cast<const char*>(full_table.data()), static_cast<std::streamsize>(full_table.size()));
        const size_t rem = full_table.size() & 4095ULL;
        if (rem != 0) {
            std::vector<uint8_t> tail(4096 - rem, 0);
            f.write(reinterpret_cast<const char*>(tail.data()), static_cast<std::streamsize>(tail.size()));
        }
    }

    const size_t n_hot = 4096;
    std::vector<uint32_t> hot_ids(n_hot);
    std::vector<uint8_t> hot_rows(n_hot * rb);
    for (size_t i = 0; i < n_hot; ++i) {
        hot_ids[i] = static_cast<uint32_t>(i);
        std::memcpy(hot_rows.data() + i * rb, full_table.data() + i * rb, rb);
    }
    const std::string hot_path = (tmp_dir / "suite2.ple.hot").string();
    write_opzh_file(hot_path, hot_ids, hot_rows, rb, params, /*is_euclid=*/true, src_id);

    const size_t N_Q = 16384;
    std::vector<uint64_t> query_rids(N_Q);
    for (size_t i = 0; i < N_Q; ++i) {
        const uint64_t u = xorshift64(rng) % 100;
        if (u < 90) {
            query_rids[i] = xorshift64(rng) % n_hot;
        } else {
            query_rids[i] = n_hot + (xorshift64(rng) % (total_rows - n_hot));
        }
    }

    DirectNvmeCacheConfig cfg{};
    cfg.max_cache_bytes = 8ULL << 20;
    cfg.row_bytes = rb;
    cfg.io_submit_threads = 2;
    cfg.use_direct_io = true;
    cfg.strict_direct_io = false;

    DirectNvmePleStore base_store;
    base_store.open_flat(flat_path, 4096, total_rows, cfg);
    std::vector<uint8_t> base_out(N_Q * rb);
    for (size_t off = 0; off < N_Q; off += 256) {
        base_store.fetch_rows(query_rids.data() + off, 256, base_out.data() + off * rb);
    }
    const auto base_st = base_store.stats();

    DirectNvmePleStore hot_store;
    hot_store.open_flat(flat_path, 4096, total_rows, cfg);
    hot_store.load_zipf_hot_tier(hot_path, &params, /*expected_euclid=*/true, /*backing_header_crc=*/0ULL);
    CHECK(hot_store.has_zipf_hot_tier());

    // 100%-hot batch performs ZERO NVMe read ops and ZERO dynamic CLOCK insertions (clear CLOCK from identity probe first)
    hot_store.clear_cache();
    hot_store.reset_stats();
    std::vector<uint64_t> pure_hot_q(256);
    for (size_t i = 0; i < 256; ++i) pure_hot_q[i] = i * 7;
    std::vector<uint8_t> pure_hot_out(256 * rb);
    hot_store.fetch_rows(pure_hot_q.data(), 256, pure_hot_out.data());
    const auto st0 = hot_store.stats();
    CHECK(st0.nvme_read_ops == 0);
    CHECK(st0.hot_tier_hits == 256);
    CHECK(st0.hot_tier_misses == 0);
    CHECK(st0.cache_used_rows == 0);
    for (size_t i = 0; i < 256; ++i) {
        CHECK(std::memcmp(pure_hot_out.data() + i * rb, full_table.data() + pure_hot_q[i] * rb, rb) == 0);
    }

    // Verify fetch_rows_skip_hot_tier does NOT double-count hot_tier_misses!
    uint64_t cold_rid = n_hot + 17;
    std::vector<uint8_t> cold_row(rb);
    hot_store.fetch_rows_skip_hot_tier(&cold_rid, 1, cold_row.data());
    CHECK(std::memcmp(cold_row.data(), full_table.data() + cold_rid * rb, rb) == 0);
    const auto st_skip = hot_store.stats();
    CHECK(st_skip.hot_tier_misses == 0);
    hot_store.reset_hot_tier_stats();
    CHECK(hot_store.stats().hot_tier_hits == 0);

    hot_store.clear_cache();
    hot_store.reset_stats();
    std::vector<uint8_t> hot_out(N_Q * rb);
    for (size_t off = 0; off < N_Q; off += 256) {
        hot_store.fetch_rows(query_rids.data() + off, 256, hot_out.data() + off * rb);
    }
    const auto hot_st = hot_store.stats();

    CHECK(std::memcmp(base_out.data(), hot_out.data(), N_Q * rb) == 0);
    const double fault_red = 1.0 - static_cast<double>(hot_st.unique_nvme_rows) / static_cast<double>(N_Q);
    const double nvme_ops_red = 1.0 - static_cast<double>(hot_st.nvme_read_ops) / static_cast<double>(std::max<uint64_t>(base_st.nvme_read_ops, 1));
    CHECK(hot_st.hit_rate() >= 0.89);
    CHECK(fault_red >= 0.89);
    CHECK(hot_st.nvme_read_ops < base_st.nvme_read_ops);
    CHECK(hot_st.cache_used_rows <= hot_st.unique_nvme_rows);

    hot_store.clear_zipf_hot_tier();
    CHECK(!hot_store.has_zipf_hot_tier());
    std::vector<uint8_t> after_clear(256 * rb);
    hot_store.fetch_rows(query_rids.data(), 256, after_clear.data());
    CHECK(std::memcmp(after_clear.data(), base_out.data(), 256 * rb) == 0);

    std::printf(
        "[PASS] Suite 2: DirectNvmePleStore Zipf-Hot Tier 0-ULP parity | hit_rate=%.2f%% | "
        "NVMe rows %llu->%llu (fault_red=%.2f%%, read_ops -%.1f%%)\n",
        hot_st.hit_rate() * 100.0,
        static_cast<unsigned long long>(base_st.unique_nvme_rows),
        static_cast<unsigned long long>(hot_st.unique_nvme_rows),
        fault_red * 100.0,
        nvme_ops_red * 100.0);
}

static void test_suite3_host_ple_df11_tiered(const std::filesystem::path& tmp_dir) {
    const uint64_t total_rows = 4096;
    const auto params = make_test_params(total_rows);
    std::vector<uint8_t> fp8_table(total_rows * kPleFp8RowBytes);
    uint64_t rng = 0x55AA55AA11223344ULL;
    for (size_t i = 0; i < fp8_table.size(); ++i) {
        fp8_table[i] = static_cast<uint8_t>(xorshift64(rng) & 0xFFu);
    }
    const uint64_t src_id = compute_table_identity(fp8_table, total_rows, kPleFp8RowBytes);

    HostPleStore ref_store;
    ref_store.open_from_memory_fp8(params, fp8_table.data(), /*n_shards=*/4, /*use_int4=*/false);

    HostPleStore tiered_store;
    tiered_store.open_from_memory_fp8(params, fp8_table.data(), /*n_shards=*/4, /*use_int4=*/false);

    std::vector<uint32_t> hot_ids;
    std::vector<uint8_t> hot_rows;
    for (uint32_t r = 0; r < total_rows; r += 2) {
        hot_ids.push_back(r);
        hot_rows.insert(hot_rows.end(),
                        fp8_table.begin() + r * kPleFp8RowBytes,
                        fp8_table.begin() + (r + 1) * kPleFp8RowBytes);
    }
    const std::string hot_path = (tmp_dir / "suite3_df11.hot").string();
    write_opzh_file(hot_path, hot_ids, hot_rows, kPleFp8RowBytes, params, /*is_euclid=*/false, src_id);

    tiered_store.load_zipf_hot_tier(hot_path);
    tiered_store.enable_host_zipf_cache(4ULL << 20, /*try_mlock=*/false);
    CHECK(tiered_store.has_zipf_hot_tier());
    CHECK(tiered_store.has_host_zipf_cache());

    const PleNgramHistory hist = PleNgramHistory::start(params.eos);
    for (int T : {1, 8, 32, 64}) {
        std::vector<int32_t> toks(T);
        for (int t = 0; t < T; ++t) toks[t] = static_cast<int32_t>(xorshift64(rng) % 50000);
        std::vector<uint8_t> ref_buf(T * kPleEmbedDim);
        std::vector<uint8_t> got_buf(T * kPleEmbedDim);
        ref_store.gather_tokens(toks.data(), T, hist, ref_buf.data(), /*force_serial=*/(T == 1));
        tiered_store.gather_tokens(toks.data(), T, hist, got_buf.data(), /*force_serial=*/(T == 1));
        CHECK(std::memcmp(ref_buf.data(), got_buf.data(), T * kPleEmbedDim) == 0);
    }

    {
        constexpr int T = 16;
        int32_t toks[T];
        int32_t parents[T] = {-1, 0, 1, 2, 0, 4, 5, 1, 7, 8, 2, 10, 4, 12, 0, 14};
        for (int t = 0; t < T; ++t) toks[t] = static_cast<int32_t>(xorshift64(rng) % 50000);
        std::vector<uint8_t> ref_buf(T * kPleEmbedDim);
        std::vector<uint8_t> got_buf(T * kPleEmbedDim);
        ref_store.gather_tokens_tree(toks, parents, T, hist, ref_buf.data());
        tiered_store.gather_tokens_tree(toks, parents, T, hist, got_buf.data());
        CHECK(std::memcmp(ref_buf.data(), got_buf.data(), T * kPleEmbedDim) == 0);
    }

    uint8_t r0[kPleFp8RowBytes], r1[kPleFp8RowBytes];
    for (uint64_t rid : {0ULL, 1ULL, 2ULL, 17ULL, 4094ULL, 4095ULL}) {
        ref_store.fetch_fp8_row(rid, r0);
        tiered_store.fetch_fp8_row(rid, r1);
        CHECK(std::memcmp(r0, r1, kPleFp8RowBytes) == 0);
    }

    const auto zs = tiered_store.zipf_hot_stats();
    CHECK(zs.active && zs.hits > 0 && zs.misses > 0);
    std::printf("[PASS] Suite 3: HostPleStore FP8 Zipf-Hot + CLOCK 0-ULP parity (hot hits=%llu, misses=%llu, rate=%.1f%%)\n",
                static_cast<unsigned long long>(zs.hits),
                static_cast<unsigned long long>(zs.misses),
                zs.hit_rate() * 100.0);
}

static void test_suite4_corrupt_header_rejection(const std::filesystem::path& tmp_dir) {
    const uint64_t total_rows = 4096;
    const size_t rb = kOpNg3RowBytes;
    const auto params = make_test_params(total_rows);
    std::vector<uint8_t> full_table(total_rows * rb, 0x33);
    const uint64_t src_id = compute_table_identity(full_table, total_rows, rb);
    std::vector<uint32_t> hot_ids = {0, 5, 10, 100};
    std::vector<uint8_t> hot_rows(hot_ids.size() * rb, 0xAB);

    const std::string good_path = (tmp_dir / "suite4_good.hot").string();
    write_opzh_file(good_path, hot_ids, hot_rows, rb, params, /*is_euclid=*/true, src_id);

    std::ifstream in(good_path, std::ios::binary);
    std::vector<uint8_t> good_bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();

    auto write_mutated = [&](const std::string& name, const std::vector<uint8_t>& buf) {
        const std::string p = (tmp_dir / name).string();
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        return p;
    };

    auto resign = [](std::vector<uint8_t>& b, const std::function<void(OpZipfHotHeader&)>& mutate) {
        OpZipfHotHeader h{};
        std::memcpy(&h, b.data(), sizeof(h));
        mutate(h);
        h.header_crc_fnv1a = ple_fnv1a_64(&h, offsetof(OpZipfHotHeader, header_crc_fnv1a));
        std::memcpy(b.data(), &h, sizeof(h));
    };

    // 1. Bad magic
    {
        auto b = good_bytes; b[0] = 'X';
        const auto p = write_mutated("bad_magic.hot", b);
        expect_throws("bad_magic", [&]() { PleZipfHotTable t; t.load_file(p, &params, rb, 1, src_id); });
    }
    // 2. Corrupted CRC
    {
        auto b = good_bytes; b[376] ^= 0x01;
        const auto p = write_mutated("bad_crc.hot", b);
        expect_throws("bad_crc", [&]() { PleZipfHotTable t; t.load_file(p, &params, rb, 1, src_id); });
    }
    // 3. Bad version
    {
        auto b = good_bytes;
        resign(b, [](OpZipfHotHeader& h) { h.version = 99; });
        const auto p = write_mutated("bad_ver.hot", b);
        expect_throws("bad_ver", [&]() { PleZipfHotTable t; t.load_file(p, &params, rb, 1, src_id); });
    }
    // 4. Non-power-of-2 ht_cap
    {
        auto b = good_bytes;
        resign(b, [](OpZipfHotHeader& h) { h.ht_cap = 6; h.buckets_bytes = 6 * 8; });
        const auto p = write_mutated("bad_pow2.hot", b);
        expect_throws("bad_pow2", [&]() { PleZipfHotTable t; t.load_file(p, &params, rb, 1, src_id); });
    }
    // 5. Truncated file
    {
        auto b = good_bytes; b.resize(4096 + 8);
        const auto p = write_mutated("truncated.hot", b);
        expect_throws("truncated", [&]() { PleZipfHotTable t; t.load_file(p, &params, rb, 1, src_id); });
    }
    // 6. Mismatched row_bytes
    expect_throws("mismatch_row_bytes", [&]() { PleZipfHotTable t; t.load_file(good_path, &params, 128, 1, src_id); });
    // 7. Mismatched PleHashParams
    {
        auto bad_p = params; bad_p.multipliers[0] ^= 1LL;
        expect_throws("mismatch_params", [&]() { PleZipfHotTable t; t.load_file(good_path, &bad_p, rb, 1, src_id); });
    }
    // 8. Corrupt bucket slot >= num_hot_rows
    {
        auto b = good_bytes;
        auto* bk = reinterpret_cast<PleZipfHotTable::Bucket*>(b.data() + 4096);
        for (size_t i = 0; i < 8; ++i) {
            if (bk[i].key != PleZipfHotTable::kEmptyKey) { bk[i].slot = 9999; break; }
        }
        const auto p = write_mutated("bad_slot.hot", b);
        expect_throws("bad_slot", [&]() { PleZipfHotTable t; t.load_file(p, &params, rb, 1, src_id); });
    }
    // 9. Zero empty buckets
    {
        auto b = good_bytes;
        auto* bk = reinterpret_cast<PleZipfHotTable::Bucket*>(b.data() + 4096);
        for (size_t i = 0; i < 8; ++i) bk[i] = PleZipfHotTable::Bucket{static_cast<uint32_t>(i), 0u};
        const auto p = write_mutated("no_empty_bucket.hot", b);
        expect_throws("no_empty_bucket", [&]() { PleZipfHotTable t; t.load_file(p, &params, rb, 1, src_id); });
    }
    // 10. [CRITICAL] ht_cap = 1ULL << 61 overflow attack (buckets_bytes wraps to 0!)
    {
        auto b = good_bytes;
        resign(b, [](OpZipfHotHeader& h) {
            h.ht_cap = (1ULL << 61);
            h.buckets_bytes = h.ht_cap * sizeof(PleZipfHotTable::Bucket); // wraps to 0 in uint64!
        });
        const auto p = write_mutated("ht_cap_overflow.hot", b);
        expect_throws("ht_cap_overflow", [&]() { PleZipfHotTable t; t.load_file(p, &params, rb, 1, src_id); });
    }
    // 11. Overlapping buckets & rows sections
    {
        auto b = good_bytes;
        resign(b, [](OpZipfHotHeader& h) { h.rows_offset = h.buckets_offset + 16; });
        const auto p = write_mutated("overlap_sections.hot", b);
        expect_throws("overlap_sections", [&]() { PleZipfHotTable t; t.load_file(p, &params, rb, 1, src_id); });
    }
    // 12. Mismatched euclid flag (header has euclid=1, caller expects euclid=0)
    expect_throws("mismatch_euclid", [&]() { PleZipfHotTable t; t.load_file(good_path, &params, rb, /*expected_euclid=*/0, src_id); });
    // 13. Unknown flag bits set
    {
        auto b = good_bytes;
        resign(b, [](OpZipfHotHeader& h) { h.flags |= 0x80u; });
        const auto p = write_mutated("unknown_flags.hot", b);
        expect_throws("unknown_flags", [&]() { PleZipfHotTable t; t.load_file(p, &params, rb, 1, src_id); });
    }
    // 14. Cross-model / stale backing-table identity digest mismatch (IDENTICAL PleHashParams, different weights!)
    expect_throws("mismatch_source_identity", [&]() {
        PleZipfHotTable t;
        t.load_file(good_path, &params, rb, 1, src_id ^ 0x1ULL);
    });
    // 15. Zero source_identity_fnv1a rejected
    {
        auto b = good_bytes;
        resign(b, [](OpZipfHotHeader& h) { h.source_identity_fnv1a = 0ULL; });
        const auto p = write_mutated("zero_src_id.hot", b);
        expect_throws("zero_src_id", [&]() { PleZipfHotTable t; t.load_file(p, &params, rb, 1, src_id); });
    }
    // 16. Invalid head_offsets + head_sizes > total_table_rows
    {
        auto b = good_bytes;
        resign(b, [](OpZipfHotHeader& h) {
            h.head_sizes[0] = static_cast<int64_t>(h.total_table_rows) + 1;
            h.params_fnv1a = ple_hash_params_fnv1a(h.eos_token_id, h.multipliers, h.head_sizes, h.head_offsets);
        });
        const auto p = write_mutated("bad_head_bounds.hot", b);
        expect_throws("bad_head_bounds", [&]() { PleZipfHotTable t; t.load_file(p, nullptr, rb, 1, src_id); });
    }

    std::printf("[PASS] Suite 4: All 16 corrupt-header, overflow, overlap, flag, & cross-model identity checks rejected!\n");
}

static void test_suite5_mt_lockfree_stress() {
    const uint64_t total_rows = 65536;
    const size_t n_hot = 16384;
    const size_t rb = kOpNg3RowBytes;

    std::vector<uint32_t> hot_ids(n_hot);
    std::vector<uint8_t> hot_rows(n_hot * rb);
    for (size_t i = 0; i < n_hot; ++i) {
        hot_ids[i] = static_cast<uint32_t>(i * 3);
        for (size_t b = 0; b < rb; ++b) {
            hot_rows[i * rb + b] = static_cast<uint8_t>((hot_ids[i] * 31u + b * 17u) & 0xFFu);
        }
    }

    PleZipfHotTable tbl;
    tbl.open_from_memory(hot_ids.data(), hot_rows.data(), n_hot, rb, total_rows);

    std::atomic<bool> failed{false};
    constexpr int kThreads = 8;
    constexpr int kIters = 100000;
    std::vector<std::thread> ts;
    for (int t = 0; t < kThreads; ++t) {
        ts.emplace_back([&, t]() {
            uint64_t s = 0x9001ULL + static_cast<uint64_t>(t) * 1337ULL;
            uint8_t buf[kOpNg3RowBytes];
            for (int it = 0; it < kIters; ++it) {
                const uint64_t r = xorshift64(s) % total_rows;
                const bool expect = (r % 3 == 0) && (r < n_hot * 3);
                const bool got = tbl.lookup_and_copy(r, buf);
                if (got != expect) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                if (got) {
                    for (size_t b = 0; b < rb; ++b) {
                        if (buf[b] != static_cast<uint8_t>((r * 31u + b * 17u) & 0xFFu)) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            }
        });
    }
    for (auto& th : ts) th.join();
    CHECK(!failed.load());
    std::printf("[PASS] Suite 5: Multi-threaded lock-free stress (%d threads x %d probes = %d lookups, 0 errors)\n",
                kThreads, kIters, kThreads * kIters);
}

static void verify_real_ng3_pair(const std::string& ple_path, const std::string& hot_path) {
    DirectNvmeCacheConfig cfg{};
    cfg.max_cache_bytes = 64ULL << 20;
    cfg.row_bytes = kOpNg3RowBytes;
    cfg.io_submit_threads = 4;
    cfg.use_direct_io = true;

    HostPleStore ref_store;
    ref_store.open_ng3_direct_nvme(ple_path, cfg, nullptr);

    HostPleStore hot_store;
    hot_store.open_ng3_direct_nvme(ple_path, cfg, nullptr);
    hot_store.load_zipf_hot_tier(hot_path);
    const auto zs = hot_store.zipf_hot_stats();
    CHECK(zs.active && zs.hot_rows > 0);
#ifdef _WIN32
    CHECK(hot_store.zipf_hot_tier().loaded_via_iocp());
#endif

    const PleHashParams& hp = hot_store.params();
    constexpr int T = 256;
    std::vector<int32_t> toks(T);
    for (int t = 0; t < T; ++t) toks[t] = (t * 7 + 13) % 2048;
    std::vector<uint64_t> rids(static_cast<size_t>(T) * kPleNgramHeads);
    ple_ngram_row_ids_euclid(hp, toks.data(), T, PleNgramHistory::start(hp.eos), rids.data());

    std::vector<uint8_t> ref_buf(rids.size() * kOpNg3RowBytes);
    std::vector<uint8_t> hot_buf(rids.size() * kOpNg3RowBytes);
    ref_store.fetch_rows(rids.data(), static_cast<int>(rids.size()), ref_buf.data());
    hot_store.fetch_rows(rids.data(), static_cast<int>(rids.size()), hot_buf.data());

    CHECK(std::memcmp(ref_buf.data(), hot_buf.data(), ref_buf.size()) == 0);
    const auto ns = hot_store.nvme_cache_stats();
    std::printf(
        "[PASS] Real NG3 C++ <-> Python OPZHv001 parity: rows=%zu (%.1f MiB) loaded in %.1f ms (iocp=%d) | "
        "4096 rows 0-byte mismatch (hot_hits=%llu, nvme_ops=%llu)\n",
        zs.hot_rows, static_cast<double>(zs.allocated_bytes) / 1048576.0, zs.load_ms,
        hot_store.zipf_hot_tier().loaded_via_iocp() ? 1 : 0,
        static_cast<unsigned long long>(ns.hot_tier_hits),
        static_cast<unsigned long long>(ns.nvme_read_ops));
}

static void verify_real_df11_pair(const std::string& df11_path, const std::string& hot_path) {
    HostPleStore ref_store;
    ref_store.load_df11(df11_path);

    HostPleStore hot_store;
    hot_store.load_df11(df11_path);
    hot_store.load_zipf_hot_tier(hot_path);
    hot_store.enable_host_zipf_cache(64ULL << 20, /*try_mlock=*/false);
    const auto zs = hot_store.zipf_hot_stats();
    CHECK(zs.active && zs.hot_rows > 0);
#ifdef _WIN32
    CHECK(hot_store.zipf_hot_tier().loaded_via_iocp());
#endif

    const PleHashParams& hp = hot_store.params();
    constexpr int T = 256;
    std::vector<int32_t> toks(T);
    for (int t = 0; t < T; ++t) toks[t] = (t * 7 + 13) % 2048;

    std::vector<uint8_t> ref_buf(static_cast<size_t>(T) * kPleEmbedDim);
    std::vector<uint8_t> hot_buf(static_cast<size_t>(T) * kPleEmbedDim);
    ref_store.gather_tokens(toks.data(), T, PleNgramHistory::start(hp.eos), ref_buf.data());
    hot_store.gather_tokens(toks.data(), T, PleNgramHistory::start(hp.eos), hot_buf.data());

    CHECK(std::memcmp(ref_buf.data(), hot_buf.data(), ref_buf.size()) == 0);
    const auto zs_after = hot_store.zipf_hot_stats();
    std::printf(
        "[PASS] Real DF11 C++ <-> Python OPZHv001 parity: rows=%zu (%.1f MiB) loaded in %.1f ms (iocp=%d) | "
        "4096 rows 0-byte mismatch (hot_hits=%llu, hot_misses=%llu)\n",
        zs_after.hot_rows, static_cast<double>(zs_after.allocated_bytes) / 1048576.0, zs_after.load_ms,
        hot_store.zipf_hot_tier().loaded_via_iocp() ? 1 : 0,
        static_cast<unsigned long long>(zs_after.hits),
        static_cast<unsigned long long>(zs_after.misses));
}

} // namespace

int main(int argc, char** argv) {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "phylotic_test_ple_tiered";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir);

    try {
        test_suite1_hot_table_parity_and_boundaries(tmp_dir);
        test_suite2_direct_nvme_fault_reduction(tmp_dir);
        test_suite3_host_ple_df11_tiered(tmp_dir);
        test_suite4_corrupt_header_rejection(tmp_dir);
        test_suite5_mt_lockfree_stress();

        for (int i = 1; i + 2 < argc; ++i) {
            if (std::strcmp(argv[i], "--verify-ng3") == 0) {
                verify_real_ng3_pair(argv[i + 1], argv[i + 2]);
                i += 2;
            } else if (std::strcmp(argv[i], "--verify-df11") == 0) {
                verify_real_df11_pair(argv[i + 1], argv[i + 2]);
                i += 2;
            }
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FAIL: unhandled exception: %s\n", ex.what());
        std::filesystem::remove_all(tmp_dir, ec);
        return 1;
    }

    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("=== ALL test_ple_tiered SUITES PASSED (5/5, 0-ULP exact) ===\n");
    return 0;
}
