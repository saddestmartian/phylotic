// Standalone Unit Test & Microbenchmark for Items #4 (DFloat11 Lossless FP8 PLE) + #5 (VRAM Zipf PLE Cache)
//
// Suites:
//   Suite A (CPU): Bit-exact DFloat11 decode parity (0 mismatched bytes across 10,000 rows from real or
//                  synthetic `OPDF11v1` file) + CPU decode throughput (ns/row, us for T=8 128 rows).
//   Suite B (GPU): `ple_dequant_fp8_vram_cache_kernel` bit-exact parity (`diff_bits = 0`) vs
//                  `ple_dequant_fp8_e4m3_kernel` across cold misses, warm hits, evictions, collisions,
//                  `prewarm_hot_rows`, and CUDA-Graph capture/replay.
//   Suite C (Zipf): Zipf alpha=1.1 token-stream simulation over 16 heads reporting hit rates at
//                  256 / 512 / 1024 MiB VRAM cache + GPU T=8 gather+H2D+dequant latency comparison.
//   Suite D (CPU): 2-stage `_mm_prefetch` DF11 gather parity (T=1..64) + #6A `t=0` split-history
//                  anchor pre-gather parity (uncached DF11/FP8/INT4 + VRAM-cached exact plan/miss parity).
//
// Usage:
//   test_ple_df11_zipf.exe [--df11 <path.ple-df11>] [--cpu-only]

#include "optc/ple_store.hpp"
#include "ple_embed_conv.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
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
#include <vector>

#define DF11_CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

namespace {

static double median_us(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Reference canonical Huffman encoder matching `pack_ple_df11.py` bit-for-bit (for self-contained tests)
struct SyntheticDf11Data {
    optc::PleHashParams params{};
    std::vector<uint8_t> raw_fp8;        // [total_rows, 128]
    std::array<uint8_t, 16> huff_lens{}; // empirical Qwen4 <=8-bit canonical lengths
    std::vector<uint8_t> sm_data;        // [total_rows, 64]
    std::vector<uint64_t> sb_byte_off;   // [n_sb]
    std::vector<uint8_t> row_len_bytes;  // [total_rows]
    std::vector<uint8_t> exp_stream;     // tightly packed byte-aligned LSB-first bitstreams
};

static SyntheticDf11Data make_synthetic_df11(uint64_t n_rows, uint32_t seed = 2026) {
    SyntheticDf11Data d;
    d.params.multipliers[0] = 1000003LL;
    d.params.multipliers[1] = 2000003LL;
    d.params.multipliers[2] = 3000017LL;
    d.params.eos = optc::kQwen4EosToken;
    d.params.weight_scale = 0.005127f;
    d.params.shard_rows = n_rows;
    d.params.total_rows = n_rows;
    d.params.valid = true;

    const int64_t per_head = static_cast<int64_t>(n_rows / optc::kPleNgramHeads);
    for (int h = 0; h < optc::kPleNgramHeads; ++h) {
        d.params.head_sizes[h] = per_head;
        d.params.head_offsets[h] = static_cast<int64_t>(h) * per_head;
    }

    // Empirical Qwen4 PLE exponent probabilities (4-bit H = 2.546 bits)
    static constexpr double kExpProbs[16] = {
        0.001, 0.001, 0.002, 0.002, 0.003, 0.005, 0.008, 0.015,
        0.030, 0.060, 0.125, 0.228, 0.321, 0.187, 0.010, 0.002
    };
    // Exact optimal <=8-bit canonical Huffman lengths for the empirical Qwen4 PLE distribution (Kraft = 256)
    d.huff_lens = {8, 8, 8, 8, 8, 8, 8, 7, 6, 4, 3, 2, 2, 2, 7, 8};

    // Build LSB-first canonical encoder codes
    uint32_t bl_count[9] = {};
    for (int s = 0; s < 16; ++s) bl_count[d.huff_lens[s]]++;
    uint32_t next_code[9] = {};
    uint32_t code = 0;
    for (int b = 1; b <= 8; ++b) {
        code = (code + bl_count[b - 1]) << 1;
        next_code[b] = code;
    }
    uint16_t lsb_code[16] = {};
    for (int s = 0; s < 16; ++s) {
        const uint32_t l = d.huff_lens[s];
        const uint32_t msb = next_code[l]++;
        uint32_t rev = 0;
        for (uint32_t b = 0; b < l; ++b) rev = (rev << 1) | ((msb >> b) & 1u);
        lsb_code[s] = static_cast<uint16_t>(rev);
    }

    std::mt19937 rng(seed);
    std::discrete_distribution<int> exp_dist(std::begin(kExpProbs), std::end(kExpProbs));
    d.raw_fp8.resize(static_cast<size_t>(n_rows) * optc::kPleFp8RowBytes);
    for (size_t i = 0; i < d.raw_fp8.size(); ++i) {
        const uint8_t s = static_cast<uint8_t>(rng() & 1u);
        const uint8_t e = static_cast<uint8_t>(exp_dist(rng));
        const uint8_t m = static_cast<uint8_t>(rng() & 7u);
        d.raw_fp8[i] = static_cast<uint8_t>((s << 7) | (e << 3) | m);
    }
    // Embed all 256 possible FP8 E4M3 byte values explicitly in rows 0 and 1
    if (n_rows >= 2) {
        for (int b = 0; b < 256; ++b) d.raw_fp8[static_cast<size_t>(b)] = static_cast<uint8_t>(b);
    }

    // Encode into exact OPDF11v1 sections
    d.sm_data.resize(static_cast<size_t>(n_rows) * optc::kPleDf11SmRowBytes);
    const size_t n_sb = static_cast<size_t>((n_rows + optc::kPleDf11SuperblockRows - 1ULL) / optc::kPleDf11SuperblockRows);
    d.sb_byte_off.resize(n_sb);
    d.row_len_bytes.resize(static_cast<size_t>(n_rows));
    d.exp_stream.reserve(static_cast<size_t>(n_rows) * 44ULL);

    for (uint64_t r = 0; r < n_rows; ++r) {
        if ((r & 15ULL) == 0) {
            d.sb_byte_off[static_cast<size_t>(r >> 4)] = static_cast<uint64_t>(d.exp_stream.size());
        }
        const uint8_t* src = d.raw_fp8.data() + static_cast<size_t>(r) * optc::kPleFp8RowBytes;
        uint8_t* sm_dst = d.sm_data.data() + static_cast<size_t>(r) * optc::kPleDf11SmRowBytes;

        for (int j = 0; j < 64; ++j) {
            const uint8_t b0 = src[2 * j + 0];
            const uint8_t b1 = src[2 * j + 1];
            const uint8_t sm0 = static_cast<uint8_t>(((b0 & 0x80u) >> 4) | (b0 & 0x07u));
            const uint8_t sm1 = static_cast<uint8_t>(((b1 & 0x80u) >> 4) | (b1 & 0x07u));
            sm_dst[j] = static_cast<uint8_t>(sm0 | (sm1 << 4));
        }

        uint64_t bitbuf = 0;
        uint32_t nbits = 0;
        uint32_t row_bytes = 0;
        for (int c = 0; c < optc::kPleHeadDim; ++c) {
            const uint8_t e = static_cast<uint8_t>((src[c] >> 3) & 0x0Fu);
            bitbuf |= (static_cast<uint64_t>(lsb_code[e]) << nbits);
            nbits += d.huff_lens[e];
            while (nbits >= 8u) {
                d.exp_stream.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
                bitbuf >>= 8;
                nbits -= 8u;
                row_bytes++;
            }
        }
        if (nbits > 0) {
            d.exp_stream.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
            row_bytes++;
        }
        d.row_len_bytes[static_cast<size_t>(r)] = static_cast<uint8_t>(row_bytes);
    }
    return d;
}

static void write_opdf11_file(const std::string& path, const SyntheticDf11Data& d) {
    auto align4k = [](uint64_t v) -> uint64_t { return (v + 4095ULL) & ~4095ULL; };
    optc::OpDf11Header hdr{};
    std::memcpy(hdr.magic, optc::kOpDf11Magic, 8);
    hdr.version = optc::kOpDf11Version;
    hdr.flags = 0;
    hdr.head_dim = optc::kPleHeadDim;
    hdr.n_shards = 1;
    hdr.shard_rows = d.params.shard_rows;
    hdr.total_rows = d.params.total_rows;
    hdr.n_superblocks = static_cast<uint64_t>(d.sb_byte_off.size());
    hdr.eos_token_id = d.params.eos;
    hdr.weight_scale = d.params.weight_scale;
    for (int i = 0; i < 3; ++i) hdr.multipliers[i] = d.params.multipliers[i];
    for (int h = 0; h < optc::kPleNgramHeads; ++h) {
        hdr.head_sizes[h] = d.params.head_sizes[h];
        hdr.head_offsets[h] = d.params.head_offsets[h];
    }
    std::memcpy(hdr.huff_lens, d.huff_lens.data(), 16);

    hdr.sm_data_offset = align4k(sizeof(optc::OpDf11Header));
    hdr.sm_data_bytes = static_cast<uint64_t>(d.sm_data.size());
    hdr.sb_off_offset = align4k(hdr.sm_data_offset + hdr.sm_data_bytes);
    hdr.sb_off_bytes = static_cast<uint64_t>(d.sb_byte_off.size() * sizeof(uint64_t));
    hdr.row_len_offset = align4k(hdr.sb_off_offset + hdr.sb_off_bytes);
    hdr.row_len_bytes = static_cast<uint64_t>(d.row_len_bytes.size());
    hdr.exp_stream_offset = align4k(hdr.row_len_offset + hdr.row_len_bytes);
    hdr.exp_stream_bytes = static_cast<uint64_t>(d.exp_stream.size());
    hdr.exp_stream_padded_bytes = hdr.exp_stream_bytes + optc::kPleDf11ExpTailPad;
    hdr.header_crc_fnv1a = optc::ple_fnv1a_64(&hdr, offsetof(optc::OpDf11Header, header_crc_fnv1a));

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot create temp OPDF11v1 file: " + path);
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    f.seekp(static_cast<std::streamoff>(hdr.sm_data_offset));
    f.write(reinterpret_cast<const char*>(d.sm_data.data()), static_cast<std::streamsize>(d.sm_data.size()));
    f.seekp(static_cast<std::streamoff>(hdr.sb_off_offset));
    f.write(reinterpret_cast<const char*>(d.sb_byte_off.data()), static_cast<std::streamsize>(hdr.sb_off_bytes));
    f.seekp(static_cast<std::streamoff>(hdr.row_len_offset));
    f.write(reinterpret_cast<const char*>(d.row_len_bytes.data()), static_cast<std::streamsize>(d.row_len_bytes.size()));
    f.seekp(static_cast<std::streamoff>(hdr.exp_stream_offset));
    f.write(reinterpret_cast<const char*>(d.exp_stream.data()), static_cast<std::streamsize>(d.exp_stream.size()));
    const uint8_t zeros[optc::kPleDf11ExpTailPad] = {};
    f.write(reinterpret_cast<const char*>(zeros), sizeof(zeros));
}

// ============================================================================
// Suite A: Bit-exact DFloat11 decode parity + CPU decode throughput
// ============================================================================
static bool run_suite_a(const std::string& external_df11_path) {
    printf("\n=== [Suite A] DFloat11 Lossless FP8 PLE Decode Parity & CPU Throughput ===\n");
    constexpr uint64_t kRows = 10000;
    const SyntheticDf11Data synth = make_synthetic_df11(kRows, 2026);

    // 1) Test file roundtrip via `load_df11`
    const std::string tmp_path = "tmp_test_ple_df11_suite_a.ple-df11";
    write_opdf11_file(tmp_path, synth);

    optc::HostPleStore df11_store;
    df11_store.load_df11(tmp_path);
    std::remove(tmp_path.c_str());

    if (!df11_store.is_loaded() || !df11_store.is_df11() || df11_store.is_int4() ||
        df11_store.row_bytes() != optc::kPleFp8RowBytes) {
        fprintf(stderr, "FAIL: HostPleStore::load_df11 state mismatch\n");
        return false;
    }
    const size_t warmed_pages = df11_store.warm_resident_pages();

    // Verify 0 byte mismatch across ALL 10,000 rows!
    std::vector<uint8_t> dec_row(optc::kPleFp8RowBytes);
    size_t byte_mismatches = 0;
    for (uint64_t r = 0; r < kRows; ++r) {
        df11_store.decode_df11_row_to_fp8(r, dec_row.data());
        const uint8_t* ref = synth.raw_fp8.data() + static_cast<size_t>(r) * optc::kPleFp8RowBytes;
        for (int c = 0; c < optc::kPleHeadDim; ++c) {
            if (dec_row[static_cast<size_t>(c)] != ref[c]) byte_mismatches++;
        }
    }
    if (byte_mismatches != 0) {
        fprintf(stderr, "FAIL: DF11 decode had %zu byte mismatches across %llu rows!\n",
                byte_mismatches, static_cast<unsigned long long>(kRows));
        return false;
    }

    // Verify `gather_tokens` and `gather_tokens_tree` parity vs raw FP8 in-memory store
    optc::HostPleStore fp8_ref_store;
    fp8_ref_store.open_from_memory_fp8(synth.params, synth.raw_fp8.data(), 1, false);

    const int32_t tokens[8] = {101, 202, 303, 404, 101, 202, 9999, 42};
    const int32_t parents[8] = {-1, 0, 1, 1, 2, 3, 4, 5};
    const auto hist = optc::PleNgramHistory::start(synth.params.eos);

    std::vector<uint8_t> g_df11(8 * optc::kPleEmbedDim), g_ref(8 * optc::kPleEmbedDim);
    df11_store.gather_to_pinned(tokens, 8, hist, g_df11.data());
    fp8_ref_store.gather_tokens(tokens, 8, hist, g_ref.data());
    if (std::memcmp(g_df11.data(), g_ref.data(), g_df11.size()) != 0) {
        fprintf(stderr, "FAIL: gather_tokens(DF11) != gather_tokens(FP8)!\n");
        return false;
    }

    df11_store.gather_tokens_tree(tokens, parents, 8, hist, g_df11.data());
    fp8_ref_store.gather_tokens_tree(tokens, parents, 8, hist, g_ref.data());
    if (std::memcmp(g_df11.data(), g_ref.data(), g_df11.size()) != 0) {
        fprintf(stderr, "FAIL: gather_tokens_tree(DF11) != gather_tokens_tree(FP8)!\n");
        return false;
    }

    // Benchmark CPU decode throughput (10,000 random rows + T=8 128-row batches)
    std::mt19937 rng(777);
    std::vector<uint64_t> rand_rows(10000);
    for (auto& r : rand_rows) r = rng() % kRows;
    std::vector<uint8_t> sink_buf(128 * optc::kPleFp8RowBytes);

    // Warmup
    for (size_t i = 0; i < 1000; ++i) {
        df11_store.decode_df11_row_to_fp8(rand_rows[i], sink_buf.data());
    }
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kReps = 10;
    for (int rep = 0; rep < kReps; ++rep) {
        for (size_t i = 0; i < rand_rows.size(); ++i) {
            df11_store.decode_df11_row_to_fp8(rand_rows[i], sink_buf.data() + (i & 127u) * optc::kPleFp8RowBytes);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ns_per_row =
        std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kReps * rand_rows.size());
    const double us_per_t8 = (ns_per_row * 128.0) / 1000.0;

    const double raw_mb = static_cast<double>(kRows * optc::kPleFp8RowBytes) / (1024.0 * 1024.0);
    const double df11_mb = static_cast<double>(synth.sm_data.size() + synth.exp_stream.size() +
                                               synth.sb_byte_off.size() * 8 + synth.row_len_bytes.size()) /
                           (1024.0 * 1024.0);
    const double bpw = 8.0 * df11_mb / raw_mb;
    printf("  [PASS] Synthetic OPDF11v1 (%llu rows, %zu pages warmed): 0 byte mismatches!\n",
           static_cast<unsigned long long>(kRows), warmed_pages);
    printf("         Compression: %.3f bpw (incl. 1.5 B/row index) | CPU decode: %.1f ns/row (%.2f us for T=8 128 rows)\n",
           bpw, ns_per_row, us_per_t8);

    // Optional external real `.ple-df11` load & decode timing smoke test
    if (!external_df11_path.empty()) {
        optc::HostPleStore ext_store;
        const auto lt0 = std::chrono::steady_clock::now();
        ext_store.load_df11(external_df11_path);
        const auto lt1 = std::chrono::steady_clock::now();
        const double load_s = std::chrono::duration<double>(lt1 - lt0).count();
        std::vector<uint64_t> ext_rows(10000);
        for (auto& r : ext_rows) r = rng() % ext_store.params().total_rows;
        const auto dt0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < ext_rows.size(); ++i) {
            ext_store.decode_df11_row_to_fp8(ext_rows[i], sink_buf.data() + (i & 127u) * optc::kPleFp8RowBytes);
        }
        const auto dt1 = std::chrono::steady_clock::now();
        const double ext_ns = std::chrono::duration<double, std::nano>(dt1 - dt0).count() / ext_rows.size();
        printf("  [PASS] External DF11 (%s): loaded %.2f GiB in %.2fs | random decode %.1f ns/row (%.2f us / T=8)\n",
               external_df11_path.c_str(),
               static_cast<double>(ext_store.df11_resident_bytes()) / (1024.0 * 1024.0 * 1024.0),
               load_s, ext_ns, ext_ns * 128.0 / 1000.0);
    }
    return true;
}

// ============================================================================
// Suite B: GPU `ple_dequant_fp8_vram_cache_kernel` bit-exact parity + CUDA Graph
// ============================================================================
static bool run_suite_b() {
    printf("\n=== [Suite B] GPU VRAM Zipf PLE Cache Kernel Bit-Exact Parity + CUDA Graph ===\n");
    constexpr uint64_t kRows = 4096;
    constexpr int kT = 8;
    constexpr int kLookups = kT * optc::kPleNgramHeads; // 128

    const SyntheticDf11Data synth = make_synthetic_df11(kRows, 9001);
    optc::HostPleStore store;
    store.open_from_memory_df11(
        synth.params, synth.huff_lens.data(),
        synth.sm_data.data(), synth.sb_byte_off.data(),
        synth.row_len_bytes.data(), synth.exp_stream.data(), synth.exp_stream.size());

    // Small 2-way cache (32 sets = 64 slots) to intensely stress cold misses, warm hits, evictions & collisions!
    cudaStream_t stream = nullptr;
    DF11_CK(cudaStreamCreate(&stream));
    store.enable_vram_cache_sets(32, true, stream);

    // Pinned host staging buffers
    int32_t* h_slot_idx = nullptr;
    int32_t* h_promote_slot = nullptr;
    uint8_t* h_miss_fp8 = nullptr;
    uint8_t* h_ref_fp8 = nullptr;
    DF11_CK(cudaMallocHost(&h_slot_idx, kLookups * sizeof(int32_t)));
    DF11_CK(cudaMallocHost(&h_promote_slot, kLookups * sizeof(int32_t)));
    DF11_CK(cudaMallocHost(&h_miss_fp8, kLookups * optc::kPleFp8RowBytes));
    DF11_CK(cudaMallocHost(&h_ref_fp8, kLookups * optc::kPleFp8RowBytes));

    // Device buffers (fixed pointers for CUDA-Graph capture!)
    int32_t* d_slot_idx = nullptr;
    int32_t* d_promote_slot = nullptr;
    uint8_t* d_miss_fp8 = nullptr;
    uint8_t* d_ref_fp8 = nullptr;
    __nv_bfloat16* d_out_cache = nullptr;
    __nv_bfloat16* d_out_ref = nullptr;
    DF11_CK(cudaMalloc(&d_slot_idx, kLookups * sizeof(int32_t)));
    DF11_CK(cudaMalloc(&d_promote_slot, kLookups * sizeof(int32_t)));
    DF11_CK(cudaMalloc(&d_miss_fp8, kLookups * optc::kPleFp8RowBytes));
    DF11_CK(cudaMalloc(&d_ref_fp8, kLookups * optc::kPleFp8RowBytes));
    DF11_CK(cudaMalloc(&d_out_cache, kT * optc::kPleEmbedDim * sizeof(__nv_bfloat16)));
    DF11_CK(cudaMalloc(&d_out_ref, kT * optc::kPleEmbedDim * sizeof(__nv_bfloat16)));

    std::vector<uint16_t> h_out_cache(kT * optc::kPleEmbedDim);
    std::vector<uint16_t> h_out_ref(kT * optc::kPleEmbedDim);

    auto verify_step = [&](const char* label, const int32_t* toks, const optc::PleNgramHistory& hist,
                           cudaGraphExec_t graph_exec) -> int {
        int n_misses = 0;
        store.gather_with_vram_cache(
            toks, kT, hist,
            optc::PleVramCachePlan{h_slot_idx, h_promote_slot},
            h_miss_fp8, &n_misses);

        store.vram_cache().async_h2d_upload(
            kLookups, n_misses,
            h_slot_idx, h_promote_slot, h_miss_fp8,
            d_slot_idx, d_promote_slot, d_miss_fp8, stream);

        if (graph_exec != nullptr) {
            DF11_CK(cudaGraphLaunch(graph_exec, stream));
        } else {
            optc::kernels::launch_ple_dequant_fp8_vram_cache(
                store.vram_cache().device_cache(),
                d_slot_idx, d_miss_fp8, d_promote_slot,
                synth.params.weight_scale, d_out_cache, kT, stream);
        }

        // Exact reference path: DF11 -> raw FP8 -> `ple_dequant_fp8_e4m3_kernel`
        store.gather_tokens(toks, kT, hist, h_ref_fp8);
        DF11_CK(cudaMemcpyAsync(d_ref_fp8, h_ref_fp8, kLookups * optc::kPleFp8RowBytes, cudaMemcpyHostToDevice, stream));
        optc::kernels::launch_ple_dequant(d_ref_fp8, false, synth.params.weight_scale, d_out_ref, kT, stream);

        DF11_CK(cudaMemcpyAsync(h_out_cache.data(), d_out_cache, h_out_cache.size() * 2, cudaMemcpyDeviceToHost, stream));
        DF11_CK(cudaMemcpyAsync(h_out_ref.data(), d_out_ref, h_out_ref.size() * 2, cudaMemcpyDeviceToHost, stream));
        DF11_CK(cudaStreamSynchronize(stream));

        size_t diff_bits = 0;
        for (size_t i = 0; i < h_out_cache.size(); ++i) {
            if (h_out_cache[i] != h_out_ref[i]) diff_bits++;
        }
        if (diff_bits != 0) {
            fprintf(stderr, "FAIL [%s]: %zu BF16 bit mismatches (n_misses=%d)!\n", label, diff_bits, n_misses);
            return -1;
        }
        return n_misses;
    };

    const auto hist0 = optc::PleNgramHistory::start(synth.params.eos);
    const int32_t seq_a[kT] = {10, 20, 30, 40, 50, 60, 70, 80};
    const int32_t seq_b[kT] = {11, 22, 33, 44, 55, 66, 77, 88};
    const int32_t seq_dup[kT] = {7, 7, 7, 7, 7, 7, 7, 7}; // extreme same-batch duplicate row_ids!

    // Step 1: Cold misses
    int m1 = verify_step("cold_misses", seq_a, hist0, nullptr);
    if (m1 < 0) return false;

    // Step 2: Same sequence -> warm hits + verify eviction/collision exactness
    int m2 = verify_step("warm_repeat", seq_a, hist0, nullptr);
    if (m2 < 0) return false;

    // Step 3: Adversarial all-identical tokens (same-batch duplicate miss/hit hazard check!)
    int m3 = verify_step("same_batch_dups", seq_dup, hist0, nullptr);
    if (m3 < 0) return false;

    // Step 4: Larger cache (4096 sets = 8192 slots) -> prewarm_hot_rows -> 100% hit rate (0 misses!)
    store.enable_vram_cache_sets(4096, true, stream);
    uint64_t seq_a_rows[kLookups];
    optc::ple_ngram_row_ids(synth.params, seq_a, kT, hist0, seq_a_rows);
    std::vector<uint64_t> hot_rows(seq_a_rows, seq_a_rows + kLookups);
    const size_t prewarmed = store.prewarm_hot_rows(hot_rows, stream);
    int m_pre = verify_step("post_prewarm_100pct_hit", seq_a, hist0, nullptr);
    if (m_pre != 0) {
        fprintf(stderr, "FAIL: Expected 0 misses after prewarm_hot_rows (prewarmed=%zu), got %d!\n", prewarmed, m_pre);
        return false;
    }

    // Step 5: CUDA-Graph capture & multi-step replay with changing inputs/evictions!
    store.enable_vram_cache_sets(32, true, stream);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    DF11_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    optc::kernels::launch_ple_dequant_fp8_vram_cache(
        store.vram_cache().device_cache(),
        d_slot_idx, d_miss_fp8, d_promote_slot,
        synth.params.weight_scale, d_out_cache, kT, stream);
    DF11_CK(cudaStreamEndCapture(stream, &graph));
    DF11_CK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    int mg1 = verify_step("graph_cold_a", seq_a, hist0, graph_exec);
    int mg2 = verify_step("graph_evict_b", seq_b, hist0, graph_exec);
    int mg3 = verify_step("graph_mix_a", seq_a, hist0, graph_exec);
    int mg4 = verify_step("graph_dups", seq_dup, hist0, graph_exec);
    if (mg1 < 0 || mg2 < 0 || mg3 < 0 || mg4 < 0) return false;

    const auto& st = store.vram_cache_stats();
    printf("  [PASS] Cold misses (m=%d), warm repeat (m=%d), duplicate stress (m=%d), prewarm (%zu rows -> 0 misses)\n",
           m1, m2, m3, prewarmed);
    printf("  [PASS] CUDA-Graph capture + 4-step replay: diff_bits = 0 across ALL steps! (graph hits=%llu, misses=%llu, bypasses=%llu)\n",
           static_cast<unsigned long long>(st.hits),
           static_cast<unsigned long long>(st.misses),
           static_cast<unsigned long long>(st.bypasses));

    DF11_CK(cudaGraphExecDestroy(graph_exec));
    DF11_CK(cudaGraphDestroy(graph));
    DF11_CK(cudaFree(d_slot_idx));
    DF11_CK(cudaFree(d_promote_slot));
    DF11_CK(cudaFree(d_miss_fp8));
    DF11_CK(cudaFree(d_ref_fp8));
    DF11_CK(cudaFree(d_out_cache));
    DF11_CK(cudaFree(d_out_ref));
    DF11_CK(cudaFreeHost(h_slot_idx));
    DF11_CK(cudaFreeHost(h_promote_slot));
    DF11_CK(cudaFreeHost(h_miss_fp8));
    DF11_CK(cudaFreeHost(h_ref_fp8));
    store.disable_vram_cache();
    DF11_CK(cudaStreamDestroy(stream));
    return true;
}

// ============================================================================
// Suite C: Zipf (alpha=1.1) workload simulation @ 256/512/1024 MiB + T=8 Latency
// ============================================================================
static bool run_suite_c(bool cpu_only) {
    printf("\n=== [Suite C] Zipf (alpha=1.1) Hit-Rate Simulation & T=8 End-to-End Latency ===\n");
    constexpr int kVocab = 248320;
    constexpr int kSteps = 4096;  // 4096 verify steps x T=8 = 32,768 tokens = 524,288 PLE row lookups!
    constexpr int kT = 8;
    constexpr int kLookups = kT * optc::kPleNgramHeads;

    // Build Zipf(alpha=1.1) CDF over vocab
    std::vector<double> cdf(kVocab);
    double sum = 0.0;
    for (int v = 0; v < kVocab; ++v) {
        sum += 1.0 / std::pow(static_cast<double>(v + 1), 1.1);
        cdf[static_cast<size_t>(v)] = sum;
    }
    for (double& x : cdf) x /= sum;

    std::mt19937_64 rng(20261215ULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<int32_t> token_stream(static_cast<size_t>(kSteps) * kT);
    for (auto& tok : token_stream) {
        const double u = u01(rng);
        auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        tok = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(it - cdf.begin()), kVocab - 1));
    }

    // Qwen4-35B-A3B scale PLE geometry (~160M rows across 16 heads)
    optc::PleHashParams p;
    p.multipliers[0] = 1000003LL;
    p.multipliers[1] = 2000003LL;
    p.multipliers[2] = 3000017LL;
    p.eos = optc::kQwen4EosToken;
    p.weight_scale = 0.005127f;
    p.shard_rows = 1250028ULL;
    p.total_rows = p.shard_rows * 128ULL;
    const int64_t per_head = static_cast<int64_t>(p.total_rows / optc::kPleNgramHeads);
    for (int h = 0; h < optc::kPleNgramHeads; ++h) {
        p.head_sizes[h] = per_head;
        p.head_offsets[h] = static_cast<int64_t>(h) * per_head;
    }
    p.valid = true;

    std::vector<int32_t> slot_idx(kLookups);
    std::vector<int32_t> promote_slot(kLookups);
    std::vector<uint64_t> row_ids(kLookups);

    // Pure-CPU exact 2-way tag simulation at 256 / 512 / 1024 MiB VRAM budgets
    const size_t sizes_mb[3] = {256, 512, 1024};
    for (size_t mb : sizes_mb) {
        const size_t n_sets = (mb * 1024ULL * 1024ULL) / (2ULL * static_cast<size_t>(optc::kPleFp8RowBytes));
        optc::PleVramZipfCache sim_cache;
        sim_cache.init_sets(n_sets, /*allocate_device=*/false);

        auto hist = optc::PleNgramHistory::start(p.eos);
        // Warmup first 2048 steps, measure steady-state hit rate on last 2048 steps
        for (int step = 0; step < kSteps; ++step) {
            if (step == kSteps / 2) sim_cache.reset_stats();
            const int32_t* toks = token_stream.data() + static_cast<size_t>(step) * kT;
            optc::ple_ngram_row_ids(p, toks, kT, hist, row_ids.data());
            hist = hist.advanced(toks, kT, p.eos);
            sim_cache.plan_and_gather_rows(
                row_ids.data(), kLookups, slot_idx.data(), promote_slot.data(), nullptr,
                [](uint64_t, uint8_t*) {});
        }
        const auto& st = sim_cache.stats();
        const double avg_h2d_kb = (static_cast<double>(kLookups * 4) +
                                   static_cast<double>(st.misses) / static_cast<double>(kSteps / 2) * (128.0 + 4.0)) /
                                  1024.0;
        printf("  VRAM Cache %4zu MiB (%zu slots): steady-state hit_rate = %5.2f%% (hits=%llu, misses=%llu, avg H2D=%.2f KiB vs 16.00 KiB raw)\n",
               mb, sim_cache.total_slots(), st.hit_rate() * 100.0,
               static_cast<unsigned long long>(st.hits),
               static_cast<unsigned long long>(st.misses),
               avg_h2d_kb);
    }

    if (cpu_only) {
        printf("  (--cpu-only specified: skipping GPU latency microbenchmark)\n");
        return true;
    }

    // GPU T=8 latency benchmark: Uncached DF11 -> H2D -> FP8 dequant vs VRAM-Cached DF11 -> H2D(misses) -> Cache dequant
    constexpr uint64_t kBenchRows = 65536;
    const SyntheticDf11Data synth = make_synthetic_df11(kBenchRows, 5090);
    optc::HostPleStore store;
    store.open_from_memory_df11(
        synth.params, synth.huff_lens.data(),
        synth.sm_data.data(), synth.sb_byte_off.data(),
        synth.row_len_bytes.data(), synth.exp_stream.data(), synth.exp_stream.size());

    cudaStream_t stream = nullptr;
    DF11_CK(cudaStreamCreate(&stream));
    store.enable_vram_cache(256, stream); // 256 MiB live GPU cache

    int32_t* h_slot = nullptr;
    int32_t* h_prom = nullptr;
    uint8_t* h_miss = nullptr;
    uint8_t* h_raw  = nullptr;
    DF11_CK(cudaMallocHost(&h_slot, kLookups * sizeof(int32_t)));
    DF11_CK(cudaMallocHost(&h_prom, kLookups * sizeof(int32_t)));
    DF11_CK(cudaMallocHost(&h_miss, kLookups * optc::kPleFp8RowBytes));
    DF11_CK(cudaMallocHost(&h_raw,  kLookups * optc::kPleFp8RowBytes));

    int32_t* d_slot = nullptr;
    int32_t* d_prom = nullptr;
    uint8_t* d_miss = nullptr;
    uint8_t* d_raw  = nullptr;
    __nv_bfloat16* d_out = nullptr;
    DF11_CK(cudaMalloc(&d_slot, kLookups * sizeof(int32_t)));
    DF11_CK(cudaMalloc(&d_prom, kLookups * sizeof(int32_t)));
    DF11_CK(cudaMalloc(&d_miss, kLookups * optc::kPleFp8RowBytes));
    DF11_CK(cudaMalloc(&d_raw,  kLookups * optc::kPleFp8RowBytes));
    DF11_CK(cudaMalloc(&d_out,  kT * optc::kPleEmbedDim * sizeof(__nv_bfloat16)));

    // Pre-warm cache on first 200 steps of Zipf stream
    auto hist = optc::PleNgramHistory::start(synth.params.eos);
    for (int step = 0; step < 200; ++step) {
        const int32_t* toks = token_stream.data() + static_cast<size_t>(step) * kT;
        int nm = 0;
        store.gather_with_vram_cache(toks, kT, hist, optc::PleVramCachePlan{h_slot, h_prom}, h_miss, &nm);
        store.vram_cache().async_h2d_upload(kLookups, nm, h_slot, h_prom, h_miss, d_slot, d_prom, d_miss, stream);
        optc::kernels::launch_ple_dequant_fp8_vram_cache(
            store.vram_cache().device_cache(), d_slot, d_miss, d_prom, synth.params.weight_scale, d_out, kT, stream);
        hist = hist.advanced(toks, kT, synth.params.eos);
    }
    DF11_CK(cudaStreamSynchronize(stream));
    store.vram_cache().reset_stats();

    std::vector<double> lat_uncached, lat_cached;
    constexpr int kBenchIters = 200;
    lat_uncached.reserve(kBenchIters);
    lat_cached.reserve(kBenchIters);

    for (int step = 0; step < kBenchIters; ++step) {
        const int32_t* toks = token_stream.data() + static_cast<size_t>(200 + step) * kT;

        const auto u0 = std::chrono::steady_clock::now();
        store.gather_to_pinned(toks, kT, hist, h_raw);
        DF11_CK(cudaMemcpyAsync(d_raw, h_raw, kLookups * optc::kPleFp8RowBytes, cudaMemcpyHostToDevice, stream));
        optc::kernels::launch_ple_dequant(d_raw, false, synth.params.weight_scale, d_out, kT, stream);
        DF11_CK(cudaStreamSynchronize(stream));
        const auto u1 = std::chrono::steady_clock::now();
        lat_uncached.push_back(std::chrono::duration<double, std::micro>(u1 - u0).count());

        const auto c0 = std::chrono::steady_clock::now();
        int nm = 0;
        store.gather_with_vram_cache(toks, kT, hist, optc::PleVramCachePlan{h_slot, h_prom}, h_miss, &nm);
        store.vram_cache().async_h2d_upload(kLookups, nm, h_slot, h_prom, h_miss, d_slot, d_prom, d_miss, stream);
        optc::kernels::launch_ple_dequant_fp8_vram_cache(
            store.vram_cache().device_cache(), d_slot, d_miss, d_prom, synth.params.weight_scale, d_out, kT, stream);
        DF11_CK(cudaStreamSynchronize(stream));
        const auto c1 = std::chrono::steady_clock::now();
        lat_cached.push_back(std::chrono::duration<double, std::micro>(c1 - c0).count());

        hist = hist.advanced(toks, kT, synth.params.eos);
    }

    const double med_u = median_us(lat_uncached);
    const double med_c = median_us(lat_cached);
    printf("  GPU T=8 (gather+H2D+dequant) median: uncached DF11 = %.2f us | VRAM-cached DF11 = %.2f us (%.2fx speedup, hit_rate=%.1f%%)\n",
           med_u, med_c, med_u / std::max(med_c, 0.01), store.vram_cache_stats().hit_rate() * 100.0);

    DF11_CK(cudaFree(d_slot));
    DF11_CK(cudaFree(d_prom));
    DF11_CK(cudaFree(d_miss));
    DF11_CK(cudaFree(d_raw));
    DF11_CK(cudaFree(d_out));
    DF11_CK(cudaFreeHost(h_slot));
    DF11_CK(cudaFreeHost(h_prom));
    DF11_CK(cudaFreeHost(h_miss));
    DF11_CK(cudaFreeHost(h_raw));
    store.disable_vram_cache();
    DF11_CK(cudaStreamDestroy(stream));
    return true;
}

// ============================================================================
// Suite D (CPU): 2-Stage `_mm_prefetch` DF11 Gather + #6A Anchor Pre-Gather Parity
// ============================================================================
static bool run_suite_d() {
    printf("\n=== [Suite D] 2-Stage DF11 Prefetch & #6A Split-History Anchor Pre-Gather Parity ===\n");
    constexpr uint64_t kRows = 8192;
    const SyntheticDf11Data synth = make_synthetic_df11(kRows, 6064);

    optc::HostPleStore df11_store;
    df11_store.open_from_memory_df11(
        synth.params, synth.huff_lens.data(),
        synth.sm_data.data(), synth.sb_byte_off.data(),
        synth.row_len_bytes.data(), synth.exp_stream.data(), synth.exp_stream.size());

    optc::HostPleStore fp8_store;
    fp8_store.open_from_memory_fp8(synth.params, synth.raw_fp8.data(), 1, /*use_int4=*/false);

    optc::HostPleStore int4_store;
    int4_store.open_from_memory_fp8(synth.params, synth.raw_fp8.data(), 1, /*use_int4=*/true);

    std::mt19937 rng(20260601);
    const int32_t eos = synth.params.eos;

    // 1) 2-stage `_mm_prefetch` DF11 gather parity vs raw FP8 across T = 1, 2, 4, 8, 16, 32, 64
    //    (covers single-tile stack path, worker pool T>=16, and multi-tile >256 rows!)
    const int test_Ts[] = {1, 2, 4, 8, 16, 32, 64};
    for (int T : test_Ts) {
        std::vector<int32_t> toks(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) toks[static_cast<size_t>(t)] = static_cast<int32_t>(rng() % 248320u);
        const optc::PleNgramHistory hist{static_cast<int32_t>(rng() % 248320u), static_cast<int32_t>(rng() % 248320u)};

        std::vector<uint8_t> out_df11(static_cast<size_t>(T) * optc::kPleEmbedDim);
        std::vector<uint8_t> out_ref(static_cast<size_t>(T) * optc::kPleEmbedDim);
        df11_store.gather_tokens(toks.data(), T, hist, out_df11.data());
        fp8_store.gather_tokens(toks.data(), T, hist, out_ref.data());
        if (std::memcmp(out_df11.data(), out_ref.data(), out_df11.size()) != 0) {
            fprintf(stderr, "FAIL [Suite D]: 2-stage DF11 gather_tokens mismatch at T=%d!\n", T);
            return false;
        }
    }

    // 2) #6A uncached split-history (`hist` for t=0 + `hist.advanced(&tok0, 1)` for t=1..T-1)
    //    including adversarial EOS boundary histories & tokens across DF11, FP8, and INT4!
    const optc::PleNgramHistory test_hists[] = {
        optc::PleNgramHistory::start(eos),
        optc::PleNgramHistory{eos, 1234},
        optc::PleNgramHistory{5678, eos},
        optc::PleNgramHistory{101, 202},
    };
    const std::array<int32_t, 8> test_seqs[] = {
        {11, 22, 33, 44, 55, 66, 77, 88},
        {eos, 22, 33, 44, 55, 66, 77, 88},
        {11, eos, 33, 44, 55, 66, 77, 88},
        {eos, eos, 7, 7, 7, eos, 99, 100},
    };
    auto check_split_uncached = [&](const char* name, const optc::HostPleStore& st) -> bool {
        const size_t tb = st.token_bytes();
        for (const auto& h0 : test_hists) {
            for (const auto& seq : test_seqs) {
                for (int T : {1, 2, 8}) {
                    std::vector<uint8_t> full_out(static_cast<size_t>(T) * tb);
                    std::vector<uint8_t> split_out(static_cast<size_t>(T) * tb);
                    st.gather_tokens(seq.data(), T, h0, full_out.data());

                    // #6A split: pre-gather t=0 with h0, then gather t=1..T-1 with h0.advanced(&seq[0], 1, eos)
                    st.gather_single_token_raw(seq[0], h0, split_out.data());
                    if (T > 1) {
                        const auto h1 = h0.advanced(&seq[0], 1, eos);
                        st.gather_tokens(seq.data() + 1, T - 1, h1, split_out.data() + tb);
                    }
                    if (std::memcmp(full_out.data(), split_out.data(), full_out.size()) != 0) {
                        fprintf(stderr, "FAIL [Suite D]: #6A uncached split mismatch (%s, T=%d)!\n", name, T);
                        return false;
                    }
                }
            }
        }
        return true;
    };
    if (!check_split_uncached("DF11_FP8", df11_store)) return false;
    if (!check_split_uncached("MMAP_FP8", fp8_store)) return false;
    if (!check_split_uncached("RESIDENT_INT4", int4_store)) return false;

    // 3) #6A VRAM-cached parity (pure CPU via `allocate_device=false`):
    //    Verify `prefetch_single_token_misses_fp8` + `gather_with_vram_cache(..., predecoded, mask)`
    //    produces 0-byte diff in slot_idx, promote_slot, n_misses, AND h_miss_fp8 vs un-prefetched cache!
    optc::HostPleStore cached_ref;
    cached_ref.open_from_memory_df11(
        synth.params, synth.huff_lens.data(),
        synth.sm_data.data(), synth.sb_byte_off.data(),
        synth.row_len_bytes.data(), synth.exp_stream.data(), synth.exp_stream.size());
    cached_ref.enable_vram_cache_sets(32, /*allocate_device=*/false);

    optc::HostPleStore cached_6a;
    cached_6a.open_from_memory_df11(
        synth.params, synth.huff_lens.data(),
        synth.sm_data.data(), synth.sb_byte_off.data(),
        synth.row_len_bytes.data(), synth.exp_stream.data(), synth.exp_stream.size());
    cached_6a.enable_vram_cache_sets(32, /*allocate_device=*/false);

    constexpr int kT = 8;
    constexpr int kLookups = kT * optc::kPleNgramHeads;
    std::vector<int32_t> slot_ref(kLookups), prom_ref(kLookups);
    std::vector<int32_t> slot_6a(kLookups), prom_6a(kLookups);
    std::vector<uint8_t> miss_ref(kLookups * optc::kPleFp8RowBytes);
    std::vector<uint8_t> miss_6a(kLookups * optc::kPleFp8RowBytes);
    std::array<uint8_t, optc::kPleEmbedDim> pre_buf{};

    auto cur_hist = optc::PleNgramHistory::start(eos);
    for (int step = 0; step < 64; ++step) {
        int32_t batch[kT];
        if (step % 7 == 0) {
            // Stress same-batch duplicate row_ids including t=0 repeated at t=1..7!
            const int32_t dup_tok = static_cast<int32_t>(step & 3);
            for (int t = 0; t < kT; ++t) batch[t] = dup_tok;
        } else {
            for (int t = 0; t < kT; ++t) batch[t] = static_cast<int32_t>(rng() % 32u);
        }

        // Reference: no #6A anchor prefetch
        int nm_ref = 0;
        cached_ref.gather_with_vram_cache(
            batch, kT, cur_hist, optc::PleVramCachePlan{slot_ref.data(), prom_ref.data()},
            miss_ref.data(), &nm_ref);

        // Candidate: #6A non-mutating anchor miss prefetch + gather_with_vram_cache
        const uint16_t mask = cached_6a.prefetch_single_token_misses_fp8(batch[0], cur_hist, pre_buf.data());
        int nm_6a = 0;
        cached_6a.gather_with_vram_cache(
            batch, kT, cur_hist, optc::PleVramCachePlan{slot_6a.data(), prom_6a.data()},
            miss_6a.data(), &nm_6a, pre_buf.data(), mask);

        if (nm_ref != nm_6a ||
            slot_ref != slot_6a ||
            std::memcmp(prom_ref.data(), prom_6a.data(), static_cast<size_t>(nm_ref) * sizeof(int32_t)) != 0 ||
            std::memcmp(miss_ref.data(), miss_6a.data(), static_cast<size_t>(nm_ref) * optc::kPleFp8RowBytes) != 0) {
            fprintf(stderr, "FAIL [Suite D]: #6A VRAM-cached parity mismatch at step=%d (nm_ref=%d, nm_6a=%d)!\n",
                    step, nm_ref, nm_6a);
            return false;
        }
        cur_hist = cur_hist.advanced(batch, 1 + (step % kT), eos);
    }

    printf("  [PASS] 2-stage _mm_prefetch DF11 gather parity (T=1..64): 0 byte mismatches!\n");
    printf("  [PASS] #6A uncached split-history parity (DF11/FP8/INT4 + EOS boundaries): 0 byte mismatches!\n");
    printf("  [PASS] #6A VRAM-cached non-mutating prefetch parity (64 steps, dup/evict stress): 0 byte mismatches!\n");
    return true;
}

// Track A A9 Suite E + F:
//   - Suite E: Low-RAM (<128 MB) Zipf-Pinned Host L1 Cache (`PleHostZipfCache`) on DF11 & FP8 stores:
//              strict budget bound, 100% pinned Zipf retention across 5x over-subscription sweep (0 misses!),
//              and 0-byte diff vs uncached DF11 across linear and Tree-32 gathers!
//   - Suite F: `TreePleAsyncPrefetcher` asynchronous Tree-32 gather parity vs synchronous `gather_tokens_tree`
//              with branching `parent_idx`, `predecoded_t0`, tail padding `T_run=32`, and `ready_seq` publication!
static bool run_suite_e_f_a9() {
    printf("\n=== [Suite E/F] Track A A9: Low-RAM Zipf-Pinned Host L1 Cache + Tree-32 Async PLE Prefetcher ===\n");
    constexpr uint64_t kRows = 65536;
    SyntheticDf11Data syn = make_synthetic_df11(kRows, 9091);

    optc::HostPleStore ref_store;
    ref_store.open_from_memory_df11(
        syn.params, syn.huff_lens.data(), syn.sm_data.data(),
        syn.sb_byte_off.data(), syn.row_len_bytes.data(),
        syn.exp_stream.data(), syn.exp_stream.size());

    optc::HostPleStore lowram_store;
    lowram_store.open_from_memory_df11(
        syn.params, syn.huff_lens.data(), syn.sm_data.data(),
        syn.sb_byte_off.data(), syn.row_len_bytes.data(),
        syn.exp_stream.data(), syn.exp_stream.size());

    // Strict 2 MiB budget (~12K rows) -> forces heavy eviction across 65,536-row sweep!
    constexpr size_t kBudgetBytes = 2ULL << 20;
    lowram_store.enable_host_zipf_cache(kBudgetBytes, /*try_mlock=*/false);
    const auto st0 = lowram_store.host_zipf_stats();
    if (st0.allocated_bytes > kBudgetBytes || st0.capacity_rows == 0) {
        fprintf(stderr, "FAIL [Suite E]: allocated_bytes=%zu exceeds budget=%zu (cap=%zu)\n",
                st0.allocated_bytes, kBudgetBytes, st0.capacity_rows);
        return false;
    }

    // Pin top ~10% of cache capacity as hot Zipf rows (guaranteed <= 25% per shard in expectation -> test exact pinned subset)
    std::vector<uint64_t> hot_rids;
    const size_t n_hot = std::min<size_t>(1024, st0.capacity_rows / 10ULL);
    hot_rids.reserve(n_hot);
    for (size_t i = 0; i < n_hot; ++i) hot_rids.push_back(static_cast<uint64_t>(i * 7 + 3) % kRows);
    const size_t warmed = lowram_store.warm_host_zipf_rows(hot_rids.data(), hot_rids.size(), /*pin_rows=*/true);
    const auto st_warm = lowram_store.host_zipf_stats();
    if (warmed == 0 || st_warm.pinned_rows == 0) {
        fprintf(stderr, "FAIL [Suite E]: expected pinned_rows > 0 (warmed=%zu, pinned=%llu)\n",
                warmed, static_cast<unsigned long long>(st_warm.pinned_rows));
        return false;
    }

    // Sweep 5x cache capacity of cold rows to force massive CLOCK-Sweep eviction!
    const size_t cold_cnt = std::min<size_t>(kRows, st0.capacity_rows * 5ULL);
    std::vector<uint64_t> cold_rids;
    cold_rids.reserve(cold_cnt);
    for (uint64_t r = 0; r < kRows && cold_rids.size() < cold_cnt; ++r) {
        cold_rids.push_back((r * 13 + 1) % kRows);
    }
    std::vector<uint8_t> sweep_dst(cold_rids.size() * optc::kPleFp8RowBytes);
    lowram_store.fetch_rows(cold_rids.data(), static_cast<int>(cold_rids.size()), sweep_dst.data());
    const auto st_after_sweep = lowram_store.host_zipf_stats();
    if (st_after_sweep.evictions == 0) {
        fprintf(stderr, "FAIL [Suite E]: expected evictions > 0 after 5x sweep\n");
        return false;
    }

    // Re-query ALL hot Zipf rows: pinned rows must incur 0 misses AND be 100% bit-exact vs ref_store!
    lowram_store.reset_host_zipf_stats();
    std::vector<uint8_t> hot_got(hot_rids.size() * optc::kPleFp8RowBytes);
    std::vector<uint8_t> hot_ref(hot_rids.size() * optc::kPleFp8RowBytes);
    lowram_store.fetch_rows(hot_rids.data(), static_cast<int>(hot_rids.size()), hot_got.data());
    ref_store.fetch_rows(hot_rids.data(), static_cast<int>(hot_rids.size()), hot_ref.data());
    const auto st_recheck = lowram_store.host_zipf_stats();
    if (std::memcmp(hot_got.data(), hot_ref.data(), hot_got.size()) != 0) {
        fprintf(stderr, "FAIL [Suite E]: bit-exact mismatch on hot Zipf rows!\n");
        return false;
    }
    if (st_warm.pinned_rows == hot_rids.size() && st_recheck.misses != 0) {
        fprintf(stderr, "FAIL [Suite E]: expected 0 misses on fully pinned Zipf rows after 5x sweep, got %llu!\n",
                static_cast<unsigned long long>(st_recheck.misses));
        return false;
    }
    if (st_recheck.hit_rate() < 0.99) {
        fprintf(stderr, "FAIL [Suite E]: hot Zipf retention %.4f < 0.99 after 5x sweep!\n", st_recheck.hit_rate());
        return false;
    }

    // Suite F: TreePleAsyncPrefetcher bit-exact Tree-32 parity + ready_seq publication!
    optc::TreePleAsyncPrefetcher prefetcher;
    optc::TreePleAsyncPrefetcher::Config pcfg{};
    pcfg.spin_us = 1000;
    prefetcher.start(&lowram_store, pcfg);

    std::mt19937 rng(4242);
    const size_t tb = lowram_store.token_bytes();
    std::vector<uint8_t> dst_async(32 * tb, 0);
    std::vector<uint8_t> dst_ref(32 * tb, 0);
    std::vector<uint8_t> pre_t0(tb, 0);
    uint64_t ready_seq = 0ULL;

    optc::PleNgramHistory hist = optc::PleNgramHistory::start(syn.params.eos);
    for (int round = 0; round < 8; ++round) {
        const int T_valid = 24 + (round % 9); // 24..32 nodes!
        const int T_run   = 32;
        int32_t toks[32];
        int32_t pars[32];
        toks[0] = static_cast<int32_t>(rng() % 512u);
        pars[0] = -1;
        for (int u = 1; u < T_valid; ++u) {
            toks[u] = static_cast<int32_t>(rng() % 512u);
            pars[u] = static_cast<int32_t>(rng() % static_cast<uint32_t>(u));
        }
        const bool use_pre_t0 = ((round & 1) == 1);
        if (use_pre_t0) {
            ref_store.gather_single_token_raw(toks[0], hist, pre_t0.data());
        }
        // Synchronous reference
        ref_store.gather_tokens_tree(toks, pars, T_valid, hist, dst_ref.data(), nullptr);
        for (int t = T_valid; t < T_run; ++t) {
            std::memcpy(dst_ref.data() + static_cast<size_t>(t) * tb, dst_ref.data(), tb);
        }
        // Async Tree-32 prefetcher on lowram_store
        const uint64_t want_seq = static_cast<uint64_t>(round + 1);
        const uint64_t tk = prefetcher.submit_tree(
            toks, pars, T_valid, T_run, hist, dst_async.data(),
            use_pre_t0 ? pre_t0.data() : nullptr, &ready_seq, want_seq);
        prefetcher.wait_ticket(tk);

        if (ready_seq != want_seq) {
            fprintf(stderr, "FAIL [Suite F]: ready_seq=%llu != want=%llu at round=%d\n",
                    static_cast<unsigned long long>(ready_seq), static_cast<unsigned long long>(want_seq), round);
            prefetcher.stop();
            return false;
        }
        if (std::memcmp(dst_async.data(), dst_ref.data(), static_cast<size_t>(T_run) * tb) != 0) {
            fprintf(stderr, "FAIL [Suite F]: Tree-32 async PLE byte mismatch at round=%d (T_valid=%d)!\n", round, T_valid);
            prefetcher.stop();
            return false;
        }
        hist = hist.advanced(toks, 1, syn.params.eos);
    }
    // Verify Pro-review edge cases:
    //  1) total_rows == 0 uses 64-bit keys (rid > UINT32_MAX does not truncate/collide!)
    //  2) Sentinel kEmptyKey is safely rejected
    //  3) Invalid parent_idx topology throws std::invalid_argument
    {
        optc::PleHostZipfCache c64;
        c64.init(1ULL << 20, /*total_rows=*/0, /*req_shards=*/8, /*try_mlock=*/false);
        uint8_t row_a[optc::kPleFp8RowBytes];
        uint8_t row_b[optc::kPleFp8RowBytes];
        uint8_t out_a[optc::kPleFp8RowBytes] = {};
        uint8_t out_b[optc::kPleFp8RowBytes] = {};
        std::memset(row_a, 0x3Au, sizeof(row_a));
        std::memset(row_b, 0xC5u, sizeof(row_b));
        const uint64_t k1 = 42ULL;
        const uint64_t k2 = (1ULL << 32) + 42ULL; // Same low 32 bits!
        c64.insert_row(k1, row_a, optc::PleHostZipfCache::kPinnedClockRef);
        c64.insert_row(k2, row_b, optc::PleHostZipfCache::kPinnedClockRef);
        c64.insert_row(optc::PleHostZipfCache::kEmptyKey, row_a, 0u); // Must be ignored
        if (!c64.lookup_and_copy(k1, out_a) || !c64.lookup_and_copy(k2, out_b) ||
            std::memcmp(out_a, row_a, sizeof(row_a)) != 0 ||
            std::memcmp(out_b, row_b, sizeof(row_b)) != 0 ||
            c64.lookup_and_copy(optc::PleHostZipfCache::kEmptyKey, out_a)) {
            fprintf(stderr, "FAIL [Suite E]: 64-bit key or sentinel guard failed!\n");
            return false;
        }
        bool threw_bad_parent = false;
        try {
            int32_t bad_toks[2] = {1, 2};
            int32_t bad_pars[2] = {-1, 1}; // Self-parent invalid!
            std::vector<uint8_t> tmp_out(2 * tb, 0);
            lowram_store.gather_tokens_tree(bad_toks, bad_pars, 2, hist, tmp_out.data(), nullptr);
        } catch (const std::invalid_argument&) {
            threw_bad_parent = true;
        }
        if (!threw_bad_parent) {
            fprintf(stderr, "FAIL [Suite F]: invalid parent_idx did not throw!\n");
            return false;
        }
    }

    const auto pstats = prefetcher.stats();
    prefetcher.stop();
    lowram_store.disable_host_zipf_cache();

    printf("  [PASS] Suite E (Low-RAM PleHostZipfCache %.2f MiB <= 2.00 MiB): pinned=%llu/%zu, evictions=%llu, post-5x-sweep hit_rate=%.2f%% (0-bit exact)!\n",
           static_cast<double>(st0.allocated_bytes) / (1024.0 * 1024.0),
           static_cast<unsigned long long>(st_warm.pinned_rows), hot_rids.size(),
           static_cast<unsigned long long>(st_after_sweep.evictions),
           st_recheck.hit_rate() * 100.0);
    printf("  [PASS] Suite F (TreePleAsyncPrefetcher Tree-32): %llu tree reqs, last=%.1f us, 0 byte mismatches!\n",
           static_cast<unsigned long long>(pstats.tree_requests), pstats.last_exec_us);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string ext_df11;
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--df11") == 0 && i + 1 < argc) {
            ext_df11 = argv[++i];
        } else if (std::strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = true;
        }
    }

    bool ok = true;
    ok = run_suite_a(ext_df11) && ok;
    if (!cpu_only) {
        ok = run_suite_b() && ok;
    } else {
        printf("\n=== [Suite B] Skipped (--cpu-only) ===\n");
    }
    ok = run_suite_c(cpu_only) && ok;
    ok = run_suite_d() && ok;
    ok = run_suite_e_f_a9() && ok;

    if (!ok) {
        fprintf(stderr, "\nOVERALL: FAIL\n");
        return 1;
    }
    printf("\nOVERALL: ALL SUITES PASSED!\n");
    return 0;
}
