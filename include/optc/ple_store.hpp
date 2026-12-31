#pragma once
// Option C Host-RAM PLE Streaming Store (`ple_store.hpp`)
// Exact Qwen4-35B-A3B Layer-1 Per-Layer N-gram Embedding (PLE) host-RAM / mmap store:
//   - Exact Qwen4MoeTextNGramEmbedding hash (16 heads: 8 bigram + 8 trigram, EOS history tracking)
//   - Zero-copy mmap FP8 E4M3 mode (128 B/head = 2048 B/token) OR resident INT4-mid host RAM mode
//     (72 B/head = 1152 B/token, ~10.73 GiB aligned host RAM, parallel load + quantize)
//   - Pinned host staging buffer -> async H2D DMA -> GPU `ple_dequant_*_kernel` (100% CUDA-Graph safe!)
//   - Cross-platform Windows (CreateFileMapping/MapViewOfFile/_aligned_malloc) + POSIX (mmap/pread).

#include "model_shape.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#include <emmintrin.h>
#include <xmmintrin.h>
#define OPTC_PREFETCH(p) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0)
#define OPTC_CPU_PAUSE() _mm_pause()
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define OPTC_PREFETCH(p) __builtin_prefetch((p), 0, 1)
#if defined(__x86_64__) || defined(__i386__)
#include <emmintrin.h>
#define OPTC_CPU_PAUSE() _mm_pause()
#elif defined(__aarch64__)
#define OPTC_CPU_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define OPTC_CPU_PAUSE() std::this_thread::yield()
#endif
#endif

namespace optc {

static constexpr int kPleNgramHeads         = 16;
static constexpr int kPleNgramHeadsPerOrder = 8;
static constexpr int kPleHeadDim            = 128;
static constexpr int kPleEmbedDim           = kPleNgramHeads * kPleHeadDim; // 2048
static constexpr int kPleFp8RowBytes        = kPleHeadDim;                  // 128 B
static constexpr int kPleInt4RowBytes       = 72;                           // 64 B INT4 + 8 B FP8 g16 scales
static constexpr int kPleDf11SmRowBytes     = 64;                           // 128 x 4-bit (sign+mantissa) packed 2/byte
static constexpr int kPleDf11SuperblockRows = 16;                           // 16 rows per superblock
static constexpr int kPleDf11ExpTailPad     = 16;                           // >=8B zero guard for 64-bit bit-refill
static constexpr int kPleDf11MaxHuffLen     = 8;                            // <=8-bit canonical Huffman -> 256-entry L1 LUT
static constexpr int kPleShards             = 128;
static constexpr int32_t kQwen4EosToken     = 248044;

// Detect total physical host RAM in bytes (0 if unavailable).
// Used by Track A A9 to auto-enable <128 MB Zipf-pinned low-RAM PLE on <=28 GiB hosts.
inline uint64_t detect_host_total_ram_bytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return static_cast<uint64_t>(ms.ullTotalPhys);
    }
    return 0ULL;
#else
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long psz   = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && psz > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(psz);
    }
    return 0ULL;
#endif
}

enum class HostPleStorageMode : uint8_t {
    NONE              = 0,
    MMAP_FP8          = 1,
    RESIDENT_INT4     = 2,
    DF11_FP8          = 3,
    DIRECT_NVME_CACHE = 4, // Direct unbuffered NVMe + bounded <=2 GiB CLOCK row cache
    RAM_RESIDENT_NG3  = 5, // Opt-in full-RAM flat resident ng3 store (100% RAM hits, 0 us NVMe!)
};

static constexpr char kOpDf11Magic[8] = {'O', 'P', 'D', 'F', '1', '1', 'v', '1'};
static constexpr uint32_t kOpDf11Version = 1;

// Exact 512-byte little-endian binary header matching `pack_ple_df11.py` (`OPDF11v1`)
struct alignas(8) OpDf11Header {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t head_dim;
    uint32_t n_shards;
    uint64_t shard_rows;
    uint64_t total_rows;
    uint64_t n_superblocks;
    int32_t  eos_token_id;
    float    weight_scale;
    int64_t  multipliers[3];
    int64_t  head_sizes[kPleNgramHeads];
    int64_t  head_offsets[kPleNgramHeads];
    uint8_t  huff_lens[16];
    uint64_t sm_data_offset;
    uint64_t sm_data_bytes;
    uint64_t sb_off_offset;
    uint64_t sb_off_bytes;
    uint64_t row_len_offset;
    uint64_t row_len_bytes;
    uint64_t exp_stream_offset;
    uint64_t exp_stream_bytes;
    uint64_t exp_stream_padded_bytes;
    uint64_t header_crc_fnv1a;
    uint8_t  reserved[80];
};
static_assert(sizeof(OpDf11Header) == 512, "OpDf11Header must be exactly 512 bytes");
static_assert(offsetof(OpDf11Header, header_crc_fnv1a) == 424, "OpDf11Header CRC offset mismatch");

static constexpr char     kOpNg3Magic[8]      = {'O', 'P', 'N', 'G', '3', 'v', '0', '1'};
static constexpr char     kOpPleNg3MagicV1[8] = {'O', 'P', 'N', 'G', '3', 'v', '1', '\0'};
static constexpr uint32_t kOpNg3Version       = 1;
static constexpr uint32_t kOpNg3Mul1Magic     = 0x83DCD12Du;
static constexpr uint32_t kOpNg3RowBytes      = 62;  // 31 x int16 (1 fp16 scale + 30 uint16 K=3 trellis)
static constexpr uint32_t kOpNg3HeadDim       = 160; // 16 heads x 160 = 2560

// Exact 512-byte little-endian binary header for sector-aligned `ng3` PLE `.ple` files (`OPNG3v01`):
//   Python struct: '<8s8I2i6Q3q16q16qQ128s'
//   - Bytes [0..511]:                    OpNg3Header
//   - Bytes [head_bias_offset .. +5120): F16 [16, 160] head_bias (optional; 0 if stored only in `.jane`)
//   - Bytes [data_offset .. +data_bytes): contiguous flat [total_rows, row_bytes] (4 KiB-aligned start & EOF pad)
struct alignas(8) OpNg3Header {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t trellis_k;
    uint32_t head_dim;
    uint32_t row_bytes;
    uint32_t num_heads;
    uint32_t n_shards;
    uint32_t mul1_magic;
    int32_t  eos_token_id;
    int32_t  ngram_size;
    uint64_t shard_rows;
    uint64_t total_rows;
    uint64_t data_offset;
    uint64_t data_bytes;
    uint64_t head_bias_offset;
    uint64_t head_bias_bytes;
    int64_t  multipliers[3];
    int64_t  head_sizes[kPleNgramHeads];
    int64_t  head_offsets[kPleNgramHeads];
    uint64_t header_crc_fnv1a;
    uint8_t  reserved[128];
};
static_assert(sizeof(OpNg3Header) == 512, "OpNg3Header must be exactly 512 bytes");
static_assert(offsetof(OpNg3Header, header_crc_fnv1a) == 376, "OpNg3Header CRC offset mismatch");

// Alternate compact header layout (`OPNG3v1\0`, `<8sIIIIIIQQQQiIII3q16q16qQQ136s`)
struct alignas(8) OpPleNg3HeaderV1 {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t row_bytes;
    uint32_t head_dim;
    uint32_t n_heads;
    uint32_t n_shards;
    uint64_t shard_rows;
    uint64_t total_rows;
    uint64_t data_offset;
    uint64_t data_bytes;
    int32_t  eos_token_id;
    uint32_t trellis_k;
    uint32_t codebook_mul1;
    uint32_t reserved0;
    int64_t  multipliers[3];
    int64_t  head_sizes[kPleNgramHeads];
    int64_t  head_offsets[kPleNgramHeads];
    uint64_t payload_fnv1a;
    uint64_t header_crc_fnv1a;
    uint8_t  reserved[136];
};
static_assert(sizeof(OpPleNg3HeaderV1) == 512, "OpPleNg3HeaderV1 must be exactly 512 bytes");
static_assert(offsetof(OpPleNg3HeaderV1, header_crc_fnv1a) == 368, "OpPleNg3HeaderV1 CRC offset mismatch");

static constexpr char     kOpZipfHotMagic[8] = {'O', 'P', 'Z', 'H', 'v', '0', '0', '1'};
static constexpr uint32_t kOpZipfHotVersion  = 1;
static constexpr uint32_t kOpZipfHotFlagEuclid = 1u << 0;

// Exact 512-byte little-endian header for pre-hashed contiguous Zipf-Hot PLE tier (`OPZHv001`):
//   Python struct: '<8s3Ii9Q3q16q16qQ128s' (pre-CRC prefix = bytes [0..376))
//   - Bytes [buckets_offset .. +buckets_bytes): flat open-addressing Bucket[ht_cap] = {uint32_t key, uint32_t slot}
//   - Bytes [rows_offset    .. +rows_bytes):    contiguous lossless rows [num_hot_rows, row_bytes]
struct alignas(8) OpZipfHotHeader {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t row_bytes;
    int32_t  eos_token_id;
    uint64_t total_table_rows;
    uint64_t num_hot_rows;
    uint64_t ht_cap;
    uint64_t buckets_offset;
    uint64_t buckets_bytes;
    uint64_t rows_offset;
    uint64_t rows_bytes;
    uint64_t params_fnv1a;
    uint64_t source_identity_fnv1a;
    int64_t  multipliers[3];
    int64_t  head_sizes[kPleNgramHeads];
    int64_t  head_offsets[kPleNgramHeads];
    uint64_t header_crc_fnv1a;
    uint8_t  reserved[128];
};
static_assert(sizeof(OpZipfHotHeader) == 512, "OpZipfHotHeader must be exactly 512 bytes");
static_assert(offsetof(OpZipfHotHeader, header_crc_fnv1a) == 376, "OpZipfHotHeader CRC offset mismatch");

inline uint64_t ple_fnv1a_64(const void* data, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// Reconstructs sign(bit 7) + mantissa(bits 2..0) from packed 4-bit sm4 = ((b & 0x80) >> 4) | (b & 0x07)
static constexpr uint8_t kPleDf11Sm4Base[16] = {
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
    0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87
};

// Builds 256-entry L1 Huffman decode LUTs from 16 canonical code lengths (1..8 bits, LSB-first).
// `lut_packed[idx]` packs `(code_len << 8) | (exp4 << 3)` so one uint16 load gives both shifted exp4 & len!
inline void build_df11_huff_luts(
    const uint8_t huff_lens[16],
    uint16_t lut_packed[256],
    uint8_t lut_sym[256],
    uint8_t lut_len[256]
) {
    uint32_t bl_count[kPleDf11MaxHuffLen + 1] = {};
    uint32_t kraft = 0;
    for (int s = 0; s < 16; ++s) {
        const uint8_t l = huff_lens[s];
        if (l < 1 || l > kPleDf11MaxHuffLen) {
            throw std::runtime_error("OPDF11v1: invalid Huffman code length (must be 1..8)");
        }
        bl_count[l]++;
        kraft += (1u << (kPleDf11MaxHuffLen - l));
    }
    if (kraft != (1u << kPleDf11MaxHuffLen)) {
        throw std::runtime_error("OPDF11v1: incomplete canonical Huffman table (Kraft != 256)");
    }

    uint32_t next_code[kPleDf11MaxHuffLen + 1] = {};
    uint32_t code = 0;
    for (int bits = 1; bits <= kPleDf11MaxHuffLen; ++bits) {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }

    std::memset(lut_packed, 0, sizeof(uint16_t) * 256);
    std::memset(lut_sym, 0, 256);
    std::memset(lut_len, 0, 256);

    for (int s = 0; s < 16; ++s) {
        const uint32_t l = huff_lens[s];
        const uint32_t msb = next_code[l]++;
        uint32_t lsb = 0;
        for (uint32_t b = 0; b < l; ++b) {
            lsb = (lsb << 1) | ((msb >> b) & 1u);
        }
        const uint32_t step = 1u << l;
        const uint16_t packed = static_cast<uint16_t>((l << 8) | (static_cast<uint32_t>(s) << 3));
        for (uint32_t idx = lsb; idx < 256u; idx += step) {
            lut_packed[idx] = packed;
            lut_sym[idx] = static_cast<uint8_t>(s);
            lut_len[idx] = static_cast<uint8_t>(l);
        }
    }
}

struct PleHashParams {
    int64_t  multipliers[3]                 = {};
    int64_t  head_sizes[kPleNgramHeads]     = {};
    int64_t  head_offsets[kPleNgramHeads]   = {};
    int32_t  eos                            = kQwen4EosToken;
    float    weight_scale                   = 1.0f;
    uint64_t shard_rows                     = 0;
    uint64_t total_rows                     = 0;
    bool     valid                          = false;
};

// Deterministic 64-bit FNV-1a fingerprint of PLE hash geometry (`<i3q16q16q`, 284 bytes LE)
inline uint64_t ple_hash_params_fnv1a(
    int32_t eos,
    const int64_t multipliers[3],
    const int64_t head_sizes[kPleNgramHeads],
    const int64_t head_offsets[kPleNgramHeads]
) noexcept {
    uint8_t buf[284];
    std::memcpy(buf + 0,   &eos, 4);
    std::memcpy(buf + 4,   multipliers, 24);
    std::memcpy(buf + 28,  head_sizes, 128);
    std::memcpy(buf + 156, head_offsets, 128);
    return ple_fnv1a_64(buf, sizeof(buf));
}

inline uint64_t ple_hash_params_fnv1a(const PleHashParams& p) noexcept {
    return ple_hash_params_fnv1a(p.eos, p.multipliers, p.head_sizes, p.head_offsets);
}

// Deterministic 16-row sample indices across [0 .. total_rows - 1] for backing-table identity verification
inline void ple_source_identity_sample_rows(uint64_t total_rows, uint64_t out_rids[16]) noexcept {
    if (total_rows <= 1ULL) {
        for (int i = 0; i < 16; ++i) out_rids[i] = 0ULL;
        return;
    }
    const uint64_t last = total_rows - 1ULL;
    for (int i = 0; i < 16; ++i) {
        out_rids[i] = (static_cast<uint64_t>(i) * last) / 15ULL;
    }
}

// Deterministic 64-bit FNV-1a backing-table identity digest (always non-zero):
//   FNV-1a over `<QQI` (backing_header_crc, total_rows, row_bytes) + 16 sampled backing rows `[16 * row_bytes]`.
inline uint64_t ple_compute_source_identity_fnv1a(
    uint64_t backing_header_crc,
    uint64_t total_rows,
    uint32_t row_bytes,
    const uint8_t* sample16_rows
) noexcept {
    uint8_t meta[20];
    std::memcpy(meta + 0,  &backing_header_crc, 8);
    std::memcpy(meta + 8,  &total_rows, 8);
    std::memcpy(meta + 16, &row_bytes, 4);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < sizeof(meta); ++i) {
        h ^= static_cast<uint64_t>(meta[i]);
        h *= 1099511628211ULL;
    }
    const size_t sample_bytes = 16ULL * static_cast<size_t>(row_bytes);
    for (size_t i = 0; i < sample_bytes; ++i) {
        h ^= static_cast<uint64_t>(sample16_rows[i]);
        h *= 1099511628211ULL;
    }
    return (h == 0ULL) ? 1ULL : h;
}

// ============================================================================
// Immutable Lock-Free Pre-Hashed Zipf-Hot Contiguous PLE Tier (`OPZHv001`)
//   - Zero locks, zero atomics, zero hash-table build at boot!
//   - Contiguous on-disk file loads sequentially at ~6.9 GB/s (Win32 unbuffered IOCP)
//     in ~60-120 ms with zero OS page-cache bloat.
//   - Exact 0-ULP / TVD=0 lossless rows (62 B for Flash-Next ng3, 128 B for Qwen4 FP8).
// ============================================================================
struct PleZipfHotStats {
    uint64_t hits            = 0;
    uint64_t misses          = 0;
    size_t   hot_rows        = 0;
    size_t   ht_cap          = 0;
    size_t   row_bytes       = 0;
    size_t   allocated_bytes = 0;
    double   load_ms         = 0.0;
    bool     active          = false;

    double hit_rate() const noexcept {
        const uint64_t tot = hits + misses;
        return tot ? static_cast<double>(hits) / static_cast<double>(tot) : 0.0;
    }
};

class PleZipfHotTable {
public:
    static constexpr uint32_t kEmptyKey = UINT32_MAX;

    struct alignas(8) Bucket {
        uint32_t key;
        uint32_t slot;
    };
    static_assert(sizeof(Bucket) == 8, "PleZipfHotTable::Bucket must be 8 bytes");

    PleZipfHotTable() = default;
    ~PleZipfHotTable() { close(); }

    PleZipfHotTable(const PleZipfHotTable&) = delete;
    PleZipfHotTable& operator=(const PleZipfHotTable&) = delete;

    static inline uint64_t hash64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static constexpr uint64_t kMaxHtCap      = 1ULL << 33; // <= 64 GiB buckets, prevents ht_cap * 8 overflow
    static constexpr uint64_t kMaxHotRows    = (1ULL << 31) - 1ULL;

    static inline size_t align4k_checked(uint64_t v) {
        if (v > static_cast<uint64_t>(SIZE_MAX) - 4095ULL) {
            throw std::runtime_error("PleZipfHotTable: align4k size overflow");
        }
        return static_cast<size_t>((v + 4095ULL) & ~4095ULL);
    }

    static inline size_t align4k(size_t v) noexcept {
        return (v + 4095ULL) & ~4095ULL;
    }

    static void validate_header(
        const OpZipfHotHeader& hdr,
        uint64_t file_size,
        const PleHashParams* expected_params = nullptr,
        size_t expected_row_bytes = 0,
        int expected_euclid = -1, // -1 = skip check, 0 = require unsigned, 1 = require euclid
        uint64_t expected_source_identity = 0
    ) {
        if (std::memcmp(hdr.magic, kOpZipfHotMagic, 8) != 0) {
            throw std::runtime_error("PleZipfHotTable: invalid magic (expected OPZHv001)");
        }
        if (hdr.version != kOpZipfHotVersion) {
            throw std::runtime_error("PleZipfHotTable: unsupported OPZHv001 version");
        }
        if ((hdr.flags & ~kOpZipfHotFlagEuclid) != 0u) {
            throw std::runtime_error("PleZipfHotTable: unsupported/unknown header flags");
        }
        const uint64_t crc = ple_fnv1a_64(&hdr, offsetof(OpZipfHotHeader, header_crc_fnv1a));
        if (hdr.header_crc_fnv1a != crc) {
            throw std::runtime_error("PleZipfHotTable: header FNV-1a CRC mismatch");
        }
        if (hdr.row_bytes == 0 || hdr.row_bytes > 4096u) {
            throw std::runtime_error("PleZipfHotTable: invalid row_bytes");
        }
        if (hdr.total_table_rows == 0 || hdr.total_table_rows >= static_cast<uint64_t>(UINT32_MAX)) {
            throw std::runtime_error("PleZipfHotTable: invalid total_table_rows");
        }
        if (hdr.ht_cap < 2ULL || hdr.ht_cap > kMaxHtCap || (hdr.ht_cap & (hdr.ht_cap - 1ULL)) != 0ULL) {
            throw std::runtime_error("PleZipfHotTable: ht_cap must be a power of 2 in [2, 2^33]");
        }
        if (hdr.num_hot_rows == 0 || hdr.num_hot_rows > kMaxHotRows ||
            hdr.num_hot_rows >= hdr.ht_cap || hdr.num_hot_rows > hdr.total_table_rows) {
            throw std::runtime_error("PleZipfHotTable: invalid num_hot_rows vs ht_cap/total_table_rows");
        }
        const uint64_t exp_buckets_bytes = hdr.ht_cap * static_cast<uint64_t>(sizeof(Bucket));
        const uint64_t exp_rows_bytes    = hdr.num_hot_rows * static_cast<uint64_t>(hdr.row_bytes);
        if (hdr.buckets_bytes == 0 || hdr.buckets_bytes != exp_buckets_bytes) {
            throw std::runtime_error("PleZipfHotTable: buckets_bytes mismatch");
        }
        if (hdr.rows_bytes == 0 || hdr.rows_bytes != exp_rows_bytes) {
            throw std::runtime_error("PleZipfHotTable: rows_bytes mismatch");
        }
        const size_t b_pad = align4k_checked(hdr.buckets_bytes);
        const size_t r_pad = align4k_checked(hdr.rows_bytes);
        if (b_pad > SIZE_MAX - r_pad) {
            throw std::runtime_error("PleZipfHotTable: total allocation size overflow");
        }
        if (hdr.buckets_offset < sizeof(OpZipfHotHeader) || hdr.rows_offset < sizeof(OpZipfHotHeader)) {
            throw std::runtime_error("PleZipfHotTable: section overlaps header");
        }
        const uint64_t b_end = hdr.buckets_offset + hdr.buckets_bytes;
        const uint64_t r_end = hdr.rows_offset + hdr.rows_bytes;
        if (b_end < hdr.buckets_offset || r_end < hdr.rows_offset ||
            b_end > file_size || r_end > file_size) {
            throw std::runtime_error("PleZipfHotTable: truncated OPZHv001 file");
        }
        // Strictly require disjoint buckets & rows byte ranges
        if (!(b_end <= hdr.rows_offset || r_end <= hdr.buckets_offset)) {
            throw std::runtime_error("PleZipfHotTable: overlapping buckets and rows sections");
        }
        // Strictly validate head geometry bounds
        for (int h = 0; h < kPleNgramHeads; ++h) {
            if (hdr.head_sizes[h] <= 0 || hdr.head_offsets[h] < 0) {
                throw std::runtime_error("PleZipfHotTable: invalid non-positive head_size or negative head_offset");
            }
            const uint64_t ho = static_cast<uint64_t>(hdr.head_offsets[h]);
            const uint64_t hs = static_cast<uint64_t>(hdr.head_sizes[h]);
            if (ho > hdr.total_table_rows || hs > hdr.total_table_rows - ho) {
                throw std::runtime_error("PleZipfHotTable: head_offset + head_size exceeds total_table_rows");
            }
        }
        const uint64_t p_crc = ple_hash_params_fnv1a(hdr.eos_token_id, hdr.multipliers, hdr.head_sizes, hdr.head_offsets);
        if (hdr.params_fnv1a != p_crc) {
            throw std::runtime_error("PleZipfHotTable: params_fnv1a mismatch in header");
        }
        if (hdr.source_identity_fnv1a == 0ULL) {
            throw std::runtime_error("PleZipfHotTable: missing backing source_identity_fnv1a digest");
        }
        if (expected_row_bytes != 0 && static_cast<size_t>(hdr.row_bytes) != expected_row_bytes) {
            throw std::runtime_error("PleZipfHotTable: row_bytes mismatch with backing PLE store");
        }
        if (expected_euclid >= 0) {
            const bool hdr_euclid = (hdr.flags & kOpZipfHotFlagEuclid) != 0u;
            if (hdr_euclid != (expected_euclid != 0)) {
                throw std::runtime_error("PleZipfHotTable: euclid-mod flag mismatch with backing PLE store");
            }
        }
        if (expected_params != nullptr && expected_params->valid) {
            if (expected_params->total_rows > 0 && hdr.total_table_rows != expected_params->total_rows) {
                throw std::runtime_error("PleZipfHotTable: total_table_rows mismatch with backing PLE store");
            }
            const uint64_t exp_crc = ple_hash_params_fnv1a(*expected_params);
            if (hdr.params_fnv1a != exp_crc || hdr.eos_token_id != expected_params->eos) {
                throw std::runtime_error("PleZipfHotTable: PLE hash parameters mismatch with backing store");
            }
        }
        if (expected_source_identity != 0ULL && hdr.source_identity_fnv1a != expected_source_identity) {
            throw std::runtime_error("PleZipfHotTable: backing table identity digest mismatch (cross-model or stale sidecar)");
        }
    }

    // Fast header-only probe returning exact RAM bytes needed without allocating or reading payload
    static OpZipfHotHeader probe_header(
        const std::string& path,
        size_t* out_alloc_bytes = nullptr,
        const PleHashParams* expected_params = nullptr,
        size_t expected_row_bytes = 0,
        int expected_euclid = -1,
        uint64_t expected_source_identity = 0
    ) {
        OpZipfHotHeader hdr{};
        uint64_t fsz = 0;
        if (!read_header_unbuffered(path, hdr, fsz)) {
            std::ifstream f(path, std::ios::binary | std::ios::ate);
            if (!f) throw std::runtime_error("PleZipfHotTable::probe_header: cannot open " + path);
            const std::streamoff pos = f.tellg();
            if (pos < static_cast<std::streamoff>(sizeof(OpZipfHotHeader))) {
                throw std::runtime_error("PleZipfHotTable::probe_header: truncated or unreadable file " + path);
            }
            fsz = static_cast<uint64_t>(pos);
            f.seekg(0, std::ios::beg);
            f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (!f) throw std::runtime_error("PleZipfHotTable::probe_header: truncated header in " + path);
        }
        validate_header(hdr, fsz, expected_params, expected_row_bytes, expected_euclid, expected_source_identity);
        if (out_alloc_bytes != nullptr) {
            *out_alloc_bytes = align4k_checked(hdr.buckets_bytes) + align4k_checked(hdr.rows_bytes);
        }
        return hdr;
    }

    void load_file(
        const std::string& path,
        const PleHashParams* expected_params = nullptr,
        size_t expected_row_bytes = 0,
        int expected_euclid = -1,
        uint64_t expected_source_identity = 0
    ) {
        close();
        const auto t0 = std::chrono::steady_clock::now();

        OpZipfHotHeader hdr{};
        uint64_t fsz = 0;
        if (!read_header_unbuffered(path, hdr, fsz)) {
            std::ifstream f(path, std::ios::binary | std::ios::ate);
            if (!f) throw std::runtime_error("PleZipfHotTable::load_file: cannot open " + path);
            const std::streamoff pos = f.tellg();
            if (pos < static_cast<std::streamoff>(sizeof(OpZipfHotHeader))) {
                throw std::runtime_error("PleZipfHotTable::load_file: truncated or unreadable file " + path);
            }
            fsz = static_cast<uint64_t>(pos);
            f.seekg(0, std::ios::beg);
            f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (!f) throw std::runtime_error("PleZipfHotTable::load_file: truncated header in " + path);
        }
        validate_header(hdr, fsz, expected_params, expected_row_bytes, expected_euclid, expected_source_identity);

        const size_t b_pad = align4k_checked(hdr.buckets_bytes);
        const size_t r_pad = align4k_checked(hdr.rows_bytes);
        const size_t total_alloc = b_pad + r_pad;

        uint8_t* slab = nullptr;
#ifdef _WIN32
        slab = static_cast<uint8_t*>(_aligned_malloc(total_alloc, 4096));
#else
        void* p = nullptr;
        if (posix_memalign(&p, 4096, total_alloc) == 0) slab = static_cast<uint8_t*>(p);
#endif
        if (slab == nullptr) {
            throw std::runtime_error("PleZipfHotTable::load_file: aligned allocation failed");
        }

        bool iocp_ok = false;
        try {
#ifdef _WIN32
            const bool sec_4k = ((hdr.buckets_offset & 4095ULL) == 0ULL) &&
                                ((hdr.rows_offset & 4095ULL) == 0ULL);
            if (sec_4k) {
                iocp_ok = read_sections_iocp_win32(
                    path,
                    hdr.buckets_offset, slab, static_cast<size_t>(hdr.buckets_bytes),
                    hdr.rows_offset, slab + b_pad, static_cast<size_t>(hdr.rows_bytes));
            }
#endif
            if (!iocp_ok) {
                read_sections_buffered(
                    path,
                    hdr.buckets_offset, slab, static_cast<size_t>(hdr.buckets_bytes),
                    hdr.rows_offset, slab + b_pad, static_cast<size_t>(hdr.rows_bytes));
            }

            // Fast linear integrity check: ensure every non-empty bucket has slot < num_hot_rows and >=1 empty slot exists
            const auto* buckets = reinterpret_cast<const Bucket*>(slab);
            const size_t cap = static_cast<size_t>(hdr.ht_cap);
            const uint32_t max_slot = static_cast<uint32_t>(hdr.num_hot_rows);
            size_t empty_cnt = 0;
            for (size_t i = 0; i < cap; ++i) {
                const uint32_t k = buckets[i].key;
                if (k == kEmptyKey) {
                    ++empty_cnt;
                } else if (buckets[i].slot >= max_slot || static_cast<uint64_t>(k) >= hdr.total_table_rows) {
                    throw std::runtime_error("PleZipfHotTable::load_file: corrupt bucket key/slot out of range");
                }
            }
            if (empty_cnt == 0) {
                throw std::runtime_error("PleZipfHotTable::load_file: corrupt hash table has zero empty buckets");
            }
        } catch (...) {
#ifdef _WIN32
            _aligned_free(slab);
#else
            std::free(slab);
#endif
            throw;
        }

        slab_            = slab;
        buckets_         = reinterpret_cast<const Bucket*>(slab);
        rows_            = slab + b_pad;
        ht_cap_          = static_cast<size_t>(hdr.ht_cap);
        ht_mask_         = ht_cap_ - 1ULL;
        num_hot_rows_    = static_cast<size_t>(hdr.num_hot_rows);
        row_bytes_       = static_cast<size_t>(hdr.row_bytes);
        total_table_rows_= hdr.total_table_rows;
        allocated_bytes_ = total_alloc;
        load_ms_         = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        loaded_via_iocp_ = iocp_ok;
        enabled_         = true;
    }

    // Build an immutable lock-free table in memory (used by CPU unit tests & direct builders)
    void open_from_memory(
        const uint32_t* row_ids,
        const uint8_t* rows_data,
        size_t num_hot_rows,
        size_t row_bytes,
        uint64_t total_table_rows
    ) {
        close();
        if (row_ids == nullptr || rows_data == nullptr || num_hot_rows == 0 ||
            static_cast<uint64_t>(num_hot_rows) > kMaxHotRows ||
            row_bytes == 0 || row_bytes > 4096ULL ||
            total_table_rows == 0 || total_table_rows >= static_cast<uint64_t>(UINT32_MAX) ||
            static_cast<uint64_t>(num_hot_rows) > total_table_rows) {
            throw std::invalid_argument("PleZipfHotTable::open_from_memory: invalid arguments");
        }
        const auto t0 = std::chrono::steady_clock::now();

        uint64_t cap = 2ULL;
        const uint64_t n64 = static_cast<uint64_t>(num_hot_rows);
        while (cap <= n64 || (cap * 7ULL) < (n64 * 10ULL)) {
            if (cap >= kMaxHtCap) {
                throw std::overflow_error("PleZipfHotTable::open_from_memory: ht_cap exceeds bound");
            }
            cap <<= 1;
        }
        const uint64_t b_bytes = cap * static_cast<uint64_t>(sizeof(Bucket));
        const uint64_t r_bytes = n64 * static_cast<uint64_t>(row_bytes);
        const size_t b_pad = align4k_checked(b_bytes);
        const size_t r_pad = align4k_checked(r_bytes);
        if (b_pad > SIZE_MAX - r_pad) {
            throw std::overflow_error("PleZipfHotTable::open_from_memory: allocation size overflow");
        }
        const size_t total_alloc = b_pad + r_pad;

        uint8_t* slab = nullptr;
#ifdef _WIN32
        slab = static_cast<uint8_t*>(_aligned_malloc(total_alloc, 4096));
#else
        void* p = nullptr;
        if (posix_memalign(&p, 4096, total_alloc) == 0) slab = static_cast<uint8_t*>(p);
#endif
        if (slab == nullptr) throw std::bad_alloc();

        auto* bptr = reinterpret_cast<Bucket*>(slab);
        for (size_t i = 0; i < cap; ++i) bptr[i] = Bucket{kEmptyKey, 0u};
        const size_t mask = cap - 1ULL;
        uint8_t* rptr = slab + b_pad;
        size_t unique_n = 0;

        for (size_t i = 0; i < num_hot_rows; ++i) {
            const uint32_t k = row_ids[i];
            if (static_cast<uint64_t>(k) >= total_table_rows || k == kEmptyKey) {
#ifdef _WIN32
                _aligned_free(slab);
#else
                std::free(slab);
#endif
                throw std::out_of_range("PleZipfHotTable::open_from_memory: row_id out of range");
            }
            size_t b = static_cast<size_t>(hash64(static_cast<uint64_t>(k))) & mask;
            bool dup = false;
            while (bptr[b].key != kEmptyKey) {
                if (bptr[b].key == k) { dup = true; break; }
                b = (b + 1ULL) & mask;
            }
            if (dup) continue;
            const uint32_t slot = static_cast<uint32_t>(unique_n++);
            bptr[b] = Bucket{k, slot};
            std::memcpy(rptr + static_cast<size_t>(slot) * row_bytes, rows_data + i * row_bytes, row_bytes);
        }

        slab_            = slab;
        buckets_         = bptr;
        rows_            = rptr;
        ht_cap_          = cap;
        ht_mask_         = mask;
        num_hot_rows_    = unique_n;
        row_bytes_       = row_bytes;
        total_table_rows_= total_table_rows;
        allocated_bytes_ = total_alloc;
        load_ms_         = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        loaded_via_iocp_ = false;
        enabled_         = true;
    }

    void close() noexcept {
        enabled_ = false;
        if (slab_ != nullptr) {
#ifdef _WIN32
            _aligned_free(slab_);
#else
            std::free(slab_);
#endif
            slab_ = nullptr;
        }
        buckets_          = nullptr;
        rows_             = nullptr;
        ht_cap_           = 0;
        ht_mask_          = 0;
        num_hot_rows_     = 0;
        row_bytes_        = 0;
        total_table_rows_ = 0;
        allocated_bytes_  = 0;
        load_ms_          = 0.0;
        loaded_via_iocp_  = false;
    }

    bool   enabled() const noexcept { return enabled_; }
    bool   loaded_via_iocp() const noexcept { return loaded_via_iocp_; }
    size_t num_hot_rows() const noexcept { return num_hot_rows_; }
    size_t ht_cap() const noexcept { return ht_cap_; }
    size_t row_bytes() const noexcept { return row_bytes_; }
    size_t allocated_bytes() const noexcept { return allocated_bytes_; }
    double load_ms() const noexcept { return load_ms_; }

    inline void prefetch_bucket(uint64_t rid) const noexcept {
        if (!enabled_) return;
        const size_t b = static_cast<size_t>(hash64(rid)) & ht_mask_;
        OPTC_PREFETCH(&buckets_[b]);
    }

    inline const uint8_t* lookup_ptr(uint64_t rid) const noexcept {
        if (!enabled_ || rid >= static_cast<uint64_t>(kEmptyKey)) return nullptr;
        const uint32_t k32 = static_cast<uint32_t>(rid);
        size_t b = static_cast<size_t>(hash64(rid)) & ht_mask_;
        for (;;) {
            const Bucket bk = buckets_[b];
            if (bk.key == k32) {
                return rows_ + static_cast<size_t>(bk.slot) * row_bytes_;
            }
            if (bk.key == kEmptyKey) return nullptr;
            b = (b + 1ULL) & ht_mask_;
        }
    }

    inline bool lookup_and_copy(uint64_t rid, uint8_t* dst) const noexcept {
        const uint8_t* p = lookup_ptr(rid);
        if (p == nullptr) return false;
        std::memcpy(dst, p, row_bytes_);
        return true;
    }

    // Unbuffered 512-byte header read (FILE_FLAG_NO_BUFFERING on Windows so NTFS never attaches CcCache!)
    static bool read_raw_512_unbuffered(const std::string& path, uint8_t out_512[512], uint64_t* out_fsz = nullptr) {
#ifdef _WIN32
        int wn = MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), nullptr, 0);
        std::wstring wpath;
        if (wn > 0) {
            wpath.resize(static_cast<size_t>(wn));
            MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), wpath.data(), wn);
        } else {
            return false;
        }
        HANDLE h = CreateFileW(
            wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER li{};
        bool ok = false;
        if (GetFileSizeEx(h, &li) && li.QuadPart >= 512LL) {
            if (out_fsz != nullptr) *out_fsz = static_cast<uint64_t>(li.QuadPart);
            void* abuf = _aligned_malloc(4096, 4096);
            if (abuf != nullptr) {
                DWORD got = 0;
                if (ReadFile(h, abuf, 4096, &got, nullptr) && got >= 512u) {
                    std::memcpy(out_512, abuf, 512);
                    ok = true;
                }
                _aligned_free(abuf);
            }
        }
        CloseHandle(h);
        return ok;
#else
        (void)path; (void)out_512; (void)out_fsz;
        return false;
#endif
    }

private:
    static bool read_header_unbuffered(const std::string& path, OpZipfHotHeader& out_hdr, uint64_t& out_fsz) {
        uint8_t raw[512];
        if (!read_raw_512_unbuffered(path, raw, &out_fsz)) return false;
        std::memcpy(&out_hdr, raw, sizeof(OpZipfHotHeader));
        return true;
    }

#ifdef _WIN32
    static bool read_sections_iocp_win32(
        const std::string& path,
        uint64_t off0, uint8_t* dst0, size_t len0,
        uint64_t off1, uint8_t* dst1, size_t len1
    ) {
        int wn = MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), nullptr, 0);
        if (wn <= 0) return false;
        std::wstring wpath(static_cast<size_t>(wn), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), wpath.data(), wn);

        constexpr DWORD kFlags =
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN;
        HANDLE h_probe = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, kFlags, nullptr);
        if (h_probe == INVALID_HANDLE_VALUE) return false;
        CloseHandle(h_probe);

        struct Job { uint64_t file_off; uint8_t* dst; DWORD read_len; DWORD need; };
        std::vector<Job> jobs;
        auto push_sec = [&](uint64_t foff, uint8_t* dst, size_t bytes) {
            constexpr size_t kChunk = 4ULL << 20;
            for (size_t done = 0; done < bytes; done += kChunk) {
                const size_t take = std::min(kChunk, bytes - done);
                const size_t rlen = align4k(take);
                jobs.push_back(Job{foff + done, dst + done, static_cast<DWORD>(rlen), static_cast<DWORD>(take)});
            }
        };
        push_sec(off0, dst0, len0);
        push_sec(off1, dst1, len1);
        if (jobs.empty()) return true;

        const unsigned hw = std::thread::hardware_concurrency();
        const size_t n_threads = std::max<size_t>(1U, std::min<size_t>({jobs.size(), 8U, static_cast<size_t>(hw ? hw : 8U)}));
        std::atomic<size_t> next_job{0};
        std::atomic<bool>   failed{false};

        auto worker = [&]() {
            HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, kFlags, nullptr);
            if (h == INVALID_HANDLE_VALUE) { failed.store(true, std::memory_order_release); return; }
            SetFileCompletionNotificationModes(h, FILE_SKIP_SET_EVENT_ON_HANDLE);
            HANDLE iocp = CreateIoCompletionPort(h, nullptr, 1, 0);
            if (!iocp) { CloseHandle(h); failed.store(true, std::memory_order_release); return; }

            constexpr size_t kQd = 4;
            struct SeqSlot { OVERLAPPED ov{}; DWORD need = 0; };
            SeqSlot slots[kQd];
            size_t in_flight = 0;

            auto submit_next = [&](size_t s) -> bool {
                if (failed.load(std::memory_order_acquire)) return false;
                const size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
                if (ji >= jobs.size()) return false;
                const auto& jb = jobs[ji];
                std::memset(&slots[s].ov, 0, sizeof(OVERLAPPED));
                slots[s].ov.Offset     = static_cast<DWORD>(jb.file_off & 0xFFFFFFFFULL);
                slots[s].ov.OffsetHigh = static_cast<DWORD>(jb.file_off >> 32);
                slots[s].need          = jb.need;
                BOOL ok = ReadFile(h, jb.dst, jb.read_len, nullptr, &slots[s].ov);
                if (!ok && GetLastError() != ERROR_IO_PENDING) {
                    failed.store(true, std::memory_order_release);
                    return false;
                }
                in_flight++;
                return true;
            };

            for (size_t s = 0; s < kQd; ++s) {
                if (!submit_next(s)) break;
            }
            OVERLAPPED_ENTRY ents[kQd];
            bool cancelled = false;
            while (in_flight > 0) {
                ULONG removed = 0;
                if (!GetQueuedCompletionStatusEx(iocp, ents, static_cast<ULONG>(kQd), &removed, INFINITE, FALSE) || removed == 0) {
                    failed.store(true, std::memory_order_release);
                    if (!cancelled) {
                        CancelIoEx(h, nullptr);
                        cancelled = true;
                    }
                    // Strictly drain all in-flight completions so kernel never writes to stack `slots` after return!
                    while (in_flight > 0) {
                        ULONG drained = 0;
                        if (!GetQueuedCompletionStatusEx(iocp, ents, static_cast<ULONG>(kQd), &drained, 1000, FALSE) || drained == 0) {
                            break;
                        }
                        in_flight = (drained >= in_flight) ? 0 : (in_flight - static_cast<size_t>(drained));
                    }
                    break;
                }
                in_flight -= static_cast<size_t>(removed);
                for (ULONG c = 0; c < removed; ++c) {
                    auto* sl = reinterpret_cast<SeqSlot*>(ents[c].lpOverlapped);
                    const size_t s = static_cast<size_t>(sl - slots);
                    const uint32_t ntstatus = static_cast<uint32_t>(ents[c].Internal);
                    if ((ntstatus != 0u && ntstatus != 0xC0000011u) || ents[c].dwNumberOfBytesTransferred < sl->need) {
                        failed.store(true, std::memory_order_release);
                        if (!cancelled) {
                            CancelIoEx(h, nullptr);
                            cancelled = true;
                        }
                    } else if (!cancelled) {
                        submit_next(s);
                    }
                }
            }
            CloseHandle(iocp);
            CloseHandle(h);
        };

        if (n_threads <= 1) {
            worker();
        } else {
            std::vector<std::thread> ws;
            ws.reserve(n_threads);
            struct ThreadJoinGuard {
                std::vector<std::thread>& threads;
                std::atomic<bool>& stop_flag;
                bool completed = false;
                ~ThreadJoinGuard() noexcept {
                    if (!completed) {
                        stop_flag.store(true, std::memory_order_release);
                    }
                    for (auto& th : threads) {
                        if (th.joinable()) th.join();
                    }
                }
            } join_guard{ws, failed};
            for (size_t t = 0; t < n_threads; ++t) ws.emplace_back(worker);
            for (auto& w : ws) w.join();
            join_guard.completed = true;
        }
        return !failed.load(std::memory_order_acquire);
    }
#endif

    static void read_sections_buffered(
        const std::string& path,
        uint64_t off0, uint8_t* dst0, size_t len0,
        uint64_t off1, uint8_t* dst1, size_t len1
    ) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("PleZipfHotTable: cannot open " + path);
        f.seekg(static_cast<std::streamoff>(off0));
        f.read(reinterpret_cast<char*>(dst0), static_cast<std::streamsize>(len0));
        if (!f) throw std::runtime_error("PleZipfHotTable: short read on buckets in " + path);
        f.seekg(static_cast<std::streamoff>(off1));
        f.read(reinterpret_cast<char*>(dst1), static_cast<std::streamsize>(len1));
        if (!f) throw std::runtime_error("PleZipfHotTable: short read on rows in " + path);
    }

    uint8_t*      slab_             = nullptr;
    const Bucket* buckets_          = nullptr;
    const uint8_t* rows_            = nullptr;
    size_t        ht_cap_           = 0;
    size_t        ht_mask_          = 0;
    size_t        num_hot_rows_     = 0;
    size_t        row_bytes_        = 0;
    uint64_t      total_table_rows_ = 0;
    size_t        allocated_bytes_  = 0;
    double        load_ms_          = 0.0;
    bool          loaded_via_iocp_  = false;
    bool          enabled_          = false;
};

struct PleNgramHistory {
    int32_t prev1 = kQwen4EosToken;
    int32_t prev2 = kQwen4EosToken;

    bool operator==(const PleNgramHistory& o) const noexcept {
        return prev1 == o.prev1 && prev2 == o.prev2;
    }
    bool operator!=(const PleNgramHistory& o) const noexcept {
        return !(*this == o);
    }

    static PleNgramHistory start(int32_t eos = kQwen4EosToken) {
        return PleNgramHistory{eos, eos};
    }

    PleNgramHistory advanced(const int32_t* tokens, int n, int32_t eos = kQwen4EosToken) const {
        if (n <= 0) return *this;
        if (n == 1) return PleNgramHistory{tokens[0], prev1 == eos ? eos : prev1};
        return PleNgramHistory{tokens[n - 1], tokens[n - 2]};
    }
};

// Exact Qwen4MoeTextNGramEmbedding row-ID hash
inline void ple_ngram_row_ids(
    const PleHashParams& p,
    const int32_t* tokens,
    int T,
    const PleNgramHistory& history,
    uint64_t* out
) {
    int32_t prev1 = history.prev1;
    int32_t prev2 = history.prev2;
    const int64_t m0 = p.multipliers[0];
    const int64_t m1 = p.multipliers[1];
    const int64_t m2 = p.multipliers[2];
    for (int t = 0; t < T; ++t) {
        const int32_t x0 = tokens[t];
        const int32_t h1 = prev1;
        const int32_t h2 = (prev1 == p.eos) ? p.eos : prev2;
        const int64_t mixed2 = (static_cast<int64_t>(x0) * m0) ^ (static_cast<int64_t>(h1) * m1);
        const int64_t mixed3 = mixed2 ^ (static_cast<int64_t>(h2) * m2);
        const uint64_t u2 = static_cast<uint64_t>(mixed2);
        const uint64_t u3 = static_cast<uint64_t>(mixed3);
        uint64_t* row = out + static_cast<size_t>(t) * kPleNgramHeads;
        for (int h = 0; h < kPleNgramHeadsPerOrder; ++h) {
            row[h] = (u2 % static_cast<uint64_t>(p.head_sizes[h])) + static_cast<uint64_t>(p.head_offsets[h]);
        }
        for (int h = kPleNgramHeadsPerOrder; h < kPleNgramHeads; ++h) {
            row[h] = (u3 % static_cast<uint64_t>(p.head_sizes[h])) + static_cast<uint64_t>(p.head_offsets[h]);
        }
        prev2 = prev1;
        prev1 = x0;
    }
}

// Exact Flash-Next `ng3` row-ID hash using signed Euclidean modulo (matches torch.remainder bit-for-bit!)
inline void ple_ngram_row_ids_euclid(
    const PleHashParams& p,
    const int32_t* tokens,
    int T,
    const PleNgramHistory& history,
    uint64_t* out
) {
    int32_t prev1 = history.prev1;
    int32_t prev2 = history.prev2;
    const int64_t m0 = p.multipliers[0];
    const int64_t m1 = p.multipliers[1];
    const int64_t m2 = p.multipliers[2];
    auto euclid_mod = [](int64_t x, int64_t sz) noexcept -> uint64_t {
        int64_t r = x % sz;
        if (r < 0) r += sz;
        return static_cast<uint64_t>(r);
    };
    for (int t = 0; t < T; ++t) {
        const int32_t x0 = tokens[t];
        const int32_t h1 = prev1;
        const int32_t h2 = (prev1 == p.eos) ? p.eos : prev2;
        const int64_t mixed2 = (static_cast<int64_t>(x0) * m0) ^ (static_cast<int64_t>(h1) * m1);
        const int64_t mixed3 = mixed2 ^ (static_cast<int64_t>(h2) * m2);
        uint64_t* row = out + static_cast<size_t>(t) * kPleNgramHeads;
        for (int h = 0; h < kPleNgramHeadsPerOrder; ++h) {
            row[h] = euclid_mod(mixed2, p.head_sizes[h]) + static_cast<uint64_t>(p.head_offsets[h]);
        }
        for (int h = kPleNgramHeadsPerOrder; h < kPleNgramHeads; ++h) {
            row[h] = euclid_mod(mixed3, p.head_sizes[h]) + static_cast<uint64_t>(p.head_offsets[h]);
        }
        prev2 = prev1;
        prev1 = x0;
    }
}

// Shared frequency-ordered Zipf unigram + bigram PLE row-ID generator (reused by VRAM & Host Zipf caches).
inline std::vector<uint64_t> build_zipf_vocab_row_ids(
    const PleHashParams& params,
    const int32_t* hot_tokens,
    size_t n_tokens,
    const int32_t* hot_prev_tokens,
    size_t n_prev,
    bool use_euclid_mod,
    size_t row_cap,
    const std::atomic<bool>* cancel_flag = nullptr
) {
    std::vector<uint64_t> rids;
    if (!params.valid || params.total_rows == 0 || row_cap == 0 || n_tokens == 0) return rids;

    std::vector<int32_t> tok_buf;
    const int32_t* toks = hot_tokens;
    if (toks == nullptr) {
        tok_buf.reserve(n_tokens + 1);
        for (size_t i = 0; i < n_tokens; ++i) tok_buf.push_back(static_cast<int32_t>(i));
        tok_buf.push_back(params.eos);
        toks = tok_buf.data();
        n_tokens = tok_buf.size();
    }

    std::vector<int32_t> prev_buf;
    const int32_t* prevs = hot_prev_tokens;
    if (prevs == nullptr && n_prev > 0) {
        prev_buf.reserve(n_prev + 1);
        for (size_t i = 0; i < n_prev; ++i) prev_buf.push_back(static_cast<int32_t>(i));
        prev_buf.push_back(params.eos);
        prevs = prev_buf.data();
        n_prev = prev_buf.size();
    }

    const size_t est = std::min<size_t>(
        row_cap,
        n_tokens * static_cast<size_t>(kPleNgramHeads) +
        n_tokens * n_prev * static_cast<size_t>(kPleNgramHeadsPerOrder));
    rids.reserve(est);
    std::unordered_set<uint64_t> seen;
    seen.reserve(est);

    uint64_t tmp16[kPleNgramHeads];
    const PleNgramHistory eos_hist = PleNgramHistory::start(params.eos);
    for (size_t i = 0; i < n_tokens && rids.size() < row_cap; ++i) {
        if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire)) break;
        if (use_euclid_mod) {
            ple_ngram_row_ids_euclid(params, &toks[i], 1, eos_hist, tmp16);
        } else {
            ple_ngram_row_ids(params, &toks[i], 1, eos_hist, tmp16);
        }
        for (int h = 0; h < kPleNgramHeads && rids.size() < row_cap; ++h) {
            if (tmp16[h] < params.total_rows && seen.insert(tmp16[h]).second) {
                rids.push_back(tmp16[h]);
            }
        }
    }
    for (size_t p = 0; p < n_prev && rids.size() < row_cap; ++p) {
        if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire)) break;
        const PleNgramHistory h_pair{prevs[p], params.eos};
        for (size_t i = 0; i < n_tokens && rids.size() < row_cap; ++i) {
            if (use_euclid_mod) {
                ple_ngram_row_ids_euclid(params, &toks[i], 1, h_pair, tmp16);
            } else {
                ple_ngram_row_ids(params, &toks[i], 1, h_pair, tmp16);
            }
            for (int h = 0; h < kPleNgramHeadsPerOrder && rids.size() < row_cap; ++h) {
                if (tmp16[h] < params.total_rows && seen.insert(tmp16[h]).second) {
                    rids.push_back(tmp16[h]);
                }
            }
        }
    }
    return rids;
}

struct PleFp8E4M3Luts {
    std::array<float, 256> fval{};
    std::array<float, 128> inv_step{};

    PleFp8E4M3Luts() {
        for (int b = 0; b < 256; ++b) {
            const int sign = (b >> 7) & 1;
            const int exp  = (b >> 3) & 0xF;
            const int man  = b & 0x7;
            float v = 0.0f;
            if (exp == 15 && man == 7) {
                v = 0.0f; // OCP E4M3 NaN -> 0
            } else if (exp == 0) {
                v = std::ldexp(static_cast<float>(man), -9);
            } else {
                v = std::ldexp(static_cast<float>(8 + man), exp - 10);
            }
            fval[static_cast<size_t>(b)] = sign ? -v : v;
        }
        inv_step[0] = 0.0f;
        for (int a = 1; a < 127; ++a) {
            inv_step[static_cast<size_t>(a)] = 7.5f / fval[static_cast<size_t>(a)];
        }
        inv_step[127] = 0.0f;
    }
};

inline const PleFp8E4M3Luts& ple_fp8_luts() {
    static const PleFp8E4M3Luts kLuts;
    return kLuts;
}

// Mid-tread INT4 + FP8 E4M3 g16 scale quantization (64 B INT4 + 8 B FP8 scales per row)
inline void quantize_ple_row_fp8_to_int4(const uint8_t* src_fp8, uint8_t* dst_int4) noexcept {
    const auto& luts = ple_fp8_luts();
    uint8_t* scales = dst_int4 + 64;
    for (int g = 0; g < 8; ++g) {
        const uint8_t* s = src_fp8 + g * 16;
        uint8_t amax_u7 = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t u = s[j] & 0x7Fu;
            if (u != 0x7Fu && u > amax_u7) amax_u7 = u;
        }
        scales[g] = amax_u7;
        const float inv = luts.inv_step[amax_u7];
        uint8_t* d = dst_int4 + g * 8;
        if (amax_u7 == 0) {
            std::memset(d, 0x88, 8);
            continue;
        }
        for (int j = 0; j < 8; ++j) {
            int q0 = static_cast<int>(std::floor(luts.fval[s[2 * j + 0]] * inv));
            int q1 = static_cast<int>(std::floor(luts.fval[s[2 * j + 1]] * inv));
            q0 = q0 < -8 ? -8 : (q0 > 7 ? 7 : q0);
            q1 = q1 < -8 ? -8 : (q1 > 7 ? 7 : q1);
            d[j] = static_cast<uint8_t>((q0 + 8) | ((q1 + 8) << 4));
        }
    }
}

namespace kernels {

// GPU FP8 E4M3 -> BF16 PLE dequantizer: 1 CTA per token, 256 threads x 8 elems = 2048 BF16 outputs!
static __global__ void ple_dequant_fp8_e4m3_kernel(
    const uint8_t* __restrict__ raw_rows, // [T, 16, 128] = T * 2048 B
    float weight_scale,
    __nv_bfloat16* __restrict__ out_bf16, // [T, 2048]
    int T
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    if (t >= T) return;
    const uint8_t* src = raw_rows + static_cast<size_t>(t) * kPleEmbedDim + tid * 8;
    __nv_bfloat16 out[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __nv_fp8_e4m3 f;
        f.__x = src[i];
        out[i] = __float2bfloat16(static_cast<float>(f) * weight_scale);
    }
    *reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(t) * kPleEmbedDim + tid * 8) =
        *reinterpret_cast<const uint4*>(out);
}

// GPU INT4-mid g16 -> BF16 PLE dequantizer: 1 CTA per token, 256 threads = 16 heads x 16 threads/head (8 elems/thread)!
static __global__ void ple_dequant_int4_mid_kernel(
    const uint8_t* __restrict__ raw_rows, // [T, 16, 72] = T * 1152 B
    float scale_div_7_5,
    __nv_bfloat16* __restrict__ out_bf16, // [T, 2048]
    int T
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    if (t >= T) return;
    const int head = tid >> 4; // 0..15
    const int sub  = tid & 15; // 0..15 (8 elems/thread, 2 threads per group-16)
    const uint8_t* hrow = raw_rows + static_cast<size_t>(t) * (kPleNgramHeads * kPleInt4RowBytes) + head * kPleInt4RowBytes;
    const uint32_t packed = *reinterpret_cast<const uint32_t*>(hrow + sub * 4);
    const uint8_t sb = hrow[64 + (sub >> 1)];
    __nv_fp8_e4m3 sf;
    sf.__x = sb;
    const float sc = static_cast<float>(sf) * scale_div_7_5;
    __nv_bfloat16 out[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int u = static_cast<int>((packed >> (4 * i)) & 0xFu);
        out[i] = __float2bfloat16((static_cast<float>(u) - 7.5f) * sc);
    }
    *reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(t) * kPleEmbedDim + tid * 8) =
        *reinterpret_cast<const uint4*>(out);
}

inline void launch_ple_dequant(
    const uint8_t* d_raw_rows,
    bool is_int4,
    float weight_scale,
    __nv_bfloat16* d_out_bf16,
    int T,
    cudaStream_t st = nullptr
) {
    if (T <= 0) return;
    if (is_int4) {
        ple_dequant_int4_mid_kernel<<<T, 256, 0, st>>>(d_raw_rows, weight_scale / 7.5f, d_out_bf16, T);
    } else {
        ple_dequant_fp8_e4m3_kernel<<<T, 256, 0, st>>>(d_raw_rows, weight_scale, d_out_bf16, T);
    }
}

// Fast batched prewarm scatter for Item #5 VRAM Zipf PLE cache (0B spills, coalesced 128B copy)
static __global__ void __launch_bounds__(128) ple_vram_cache_scatter_kernel(
    uint8_t* __restrict__ d_cache_fp8,       // [total_slots, 128]
    const uint8_t* __restrict__ d_src_fp8,   // [n_rows, 128]
    const int32_t* __restrict__ d_dst_slots, // [n_rows]
    int n_rows
) {
    const int i = blockIdx.x;
    const int d = threadIdx.x; // 0..127
    if (i >= n_rows) return;
    const int32_t slot = d_dst_slots[i];
    if (slot >= 0) {
        d_cache_fp8[static_cast<size_t>(slot) * 128ULL + static_cast<size_t>(d)] =
            d_src_fp8[static_cast<size_t>(i) * 128ULL + static_cast<size_t>(d)];
    }
}

} // namespace kernels

// Lightweight JSON metadata helpers (zero external deps!)
namespace detail {

inline bool parse_json_int64_array(const std::string& json, const std::string& key, int64_t* dst, size_t count) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos = json.find('[', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    for (size_t i = 0; i < count; ++i) {
        while (pos < json.size() && (json[pos] == ' ' || json[pos] == ',' || json[pos] == '\n' || json[pos] == '\r' || json[pos] == '\t')) ++pos;
        if (pos >= json.size() || json[pos] == ']') return false;
        char* endp = nullptr;
        dst[i] = std::strtoll(json.c_str() + pos, &endp, 10);
        if (endp == json.c_str() + pos) return false;
        pos = static_cast<size_t>(endp - json.c_str());
    }
    return true;
}

inline bool parse_json_double(const std::string& json, const std::string& key, double& out) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) ++pos;
    char* endp = nullptr;
    out = std::strtod(json.c_str() + pos, &endp);
    return endp != json.c_str() + pos;
}

inline bool parse_json_string(const std::string& json, const std::string& key, std::string& out) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    pos = json.find('"', pos + 1);
    if (pos == std::string::npos) return false;
    size_t endq = json.find('"', pos + 1);
    if (endq == std::string::npos) return false;
    out = json.substr(pos + 1, endq - pos - 1);
    return true;
}

struct StTensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_begin = 0;
    uint64_t data_end = 0;
};

inline bool find_safetensors_entry(const std::string& hdr, const std::string& tensor_name, StTensorMeta& out) {
    const std::string pat = "\"" + tensor_name + "\"";
    size_t pos = hdr.find(pat);
    if (pos == std::string::npos) return false;
    size_t obj_beg = hdr.find('{', pos + pat.size());
    if (obj_beg == std::string::npos) return false;
    size_t obj_end = hdr.find('}', obj_beg + 1);
    if (obj_end == std::string::npos) return false;
    std::string sub = hdr.substr(obj_beg, obj_end - obj_beg + 1);
    if (!parse_json_string(sub, "dtype", out.dtype)) return false;
    int64_t offs[2] = {0, 0};
    if (!parse_json_int64_array(sub, "data_offsets", offs, 2)) return false;
    out.data_begin = static_cast<uint64_t>(offs[0]);
    out.data_end   = static_cast<uint64_t>(offs[1]);

    // Parse shape array (0..4 dims)
    out.shape.clear();
    size_t sp = sub.find("\"shape\"");
    if (sp != std::string::npos) {
        size_t lb = sub.find('[', sp);
        size_t rb = sub.find(']', lb);
        if (lb != std::string::npos && rb != std::string::npos) {
            size_t cur = lb + 1;
            while (cur < rb) {
                while (cur < rb && (sub[cur] == ' ' || sub[cur] == ',')) ++cur;
                if (cur >= rb) break;
                char* endp = nullptr;
                int64_t dim = std::strtoll(sub.c_str() + cur, &endp, 10);
                if (endp == sub.c_str() + cur) break;
                out.shape.push_back(dim);
                cur = static_cast<size_t>(endp - sub.c_str());
            }
        }
    }
    return true;
}

inline bool parse_ple_params_from_optc_meta(const std::string& meta_json, PleHashParams& out) {
    size_t p = meta_json.find("\"ple_params\"");
    if (p == std::string::npos) return false;
    size_t ob = meta_json.find('{', p);
    size_t oe = meta_json.find('}', ob);
    if (ob == std::string::npos || oe == std::string::npos) return false;
    std::string sub = meta_json.substr(ob, oe - ob + 1);
    if (!parse_json_int64_array(sub, "multipliers", out.multipliers, 3)) return false;
    if (!parse_json_int64_array(sub, "head_sizes", out.head_sizes, kPleNgramHeads)) return false;
    if (!parse_json_int64_array(sub, "head_offsets", out.head_offsets, kPleNgramHeads)) return false;
    double ws = 1.0, eos = kQwen4EosToken, sr = 0.0, tr = 0.0;
    if (parse_json_double(sub, "weight_scale", ws)) out.weight_scale = static_cast<float>(ws);
    if (parse_json_double(sub, "eos_token_id", eos)) out.eos = static_cast<int32_t>(eos);
    if (parse_json_double(sub, "shard_rows", sr)) out.shard_rows = static_cast<uint64_t>(sr);
    if (parse_json_double(sub, "total_rows", tr)) out.total_rows = static_cast<uint64_t>(tr);
    out.valid = true;
    return true;
}

} // namespace detail

// ============================================================================
// Item #5: GPU-Resident 2-Way Set-Associative VRAM Zipf Hot-Row PLE Cache
//   - Host-mirrored tag table (`h_tags_[2 * n_sets]`) + 1-bit MRU (`h_mru_[n_sets]`)
//   - 100% CUDA-Graph safe: fixed device pointers `(d_cache_fp8, d_slot_idx, d_miss_fp8, d_promote_slot)`
//   - 100% race-free within every batch via epoch-stamped scratch slot conflict tracking:
//     * Never promotes into a slot read or promoted earlier in the same batch (zero GPU data races!)
//     * Reuses already-decoded miss bytes if the same missed row_id recurs within one batch!
// ============================================================================
struct PleVramCachePlan {
    int32_t* slot_idx     = nullptr; // pinned host [16 * T]
    int32_t* promote_slot = nullptr; // pinned host [16 * T]
};

struct PleVramCacheStats {
    uint64_t hits      = 0;
    uint64_t misses    = 0;
    uint64_t bypasses  = 0;
    uint64_t prewarmed = 0;

    double hit_rate() const noexcept {
        const uint64_t tot = hits + misses;
        return tot ? static_cast<double>(hits) / static_cast<double>(tot) : 0.0;
    }
};

class PleVramZipfCache {
public:
    PleVramZipfCache() = default;
    ~PleVramZipfCache() { free(); }

    PleVramZipfCache(const PleVramZipfCache&) = delete;
    PleVramZipfCache& operator=(const PleVramZipfCache&) = delete;

    static inline uint64_t hash64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    // Initialize VRAM cache sized to `cache_mb` MiB (rounded down to largest power-of-2 2-way set count).
    // Example: 1024 MiB -> 2^22 sets x 2 ways = 8,388,608 slots x 128 B = exact 1024 MiB VRAM!
    void init(size_t cache_mb, cudaStream_t st = nullptr) {
        if (cache_mb == 0) {
            free();
            return;
        }
        const size_t raw_slots = (cache_mb * 1024ULL * 1024ULL) / static_cast<size_t>(kPleFp8RowBytes);
        const size_t raw_sets = raw_slots / 2ULL;
        if (raw_sets == 0) {
            throw std::invalid_argument("PleVramZipfCache::init: cache_mb too small");
        }
        size_t n_sets = 1ULL;
        while ((n_sets << 1) <= raw_sets) n_sets <<= 1;
        init_sets(n_sets, true, st);
    }

    // Explicit power-of-2 set count initializer (`allocate_device=false` enables pure-CPU Zipf simulation).
    void init_sets(size_t n_sets, bool allocate_device = true, cudaStream_t st = nullptr) {
        free();
        if (n_sets == 0 || (n_sets & (n_sets - 1ULL)) != 0) {
            throw std::invalid_argument("PleVramZipfCache::init_sets: n_sets must be a non-zero power of 2");
        }
        const size_t total_slots = n_sets * 2ULL;
        if (total_slots > static_cast<size_t>(INT32_MAX)) {
            throw std::invalid_argument("PleVramZipfCache::init_sets: total_slots exceeds int32 range");
        }
        if (allocate_device) {
            const size_t bytes = total_slots * static_cast<size_t>(kPleFp8RowBytes);
            cudaError_t err = cudaMalloc(&d_cache_fp8_, bytes);
            if (err != cudaSuccess) {
                d_cache_fp8_ = nullptr;
                throw std::runtime_error(std::string("PleVramZipfCache: cudaMalloc failed: ") + cudaGetErrorString(err));
            }
            if (st != nullptr) {
                cudaMemsetAsync(d_cache_fp8_, 0, bytes, st);
            } else {
                cudaMemset(d_cache_fp8_, 0, bytes);
            }
        }
        n_sets_ = n_sets;
        set_mask_ = n_sets - 1ULL;
        total_slots_ = total_slots;
        h_tags_.assign(total_slots, UINT64_MAX);
        h_mru_.assign(n_sets, 0);
        ensure_scratch(2048);
        stats_ = PleVramCacheStats{};
        enabled_ = true;
    }

    void reset() {
        std::fill(h_tags_.begin(), h_tags_.end(), UINT64_MAX);
        std::fill(h_mru_.begin(), h_mru_.end(), uint8_t{0});
        stats_ = PleVramCacheStats{};
    }

    void free() {
        if (d_cache_fp8_ != nullptr) {
            cudaFree(d_cache_fp8_);
            d_cache_fp8_ = nullptr;
        }
        h_tags_.clear();
        h_mru_.clear();
        n_sets_ = 0;
        set_mask_ = 0;
        total_slots_ = 0;
        stats_ = PleVramCacheStats{};
        enabled_ = false;
    }

    bool enabled() const noexcept { return enabled_; }
    uint8_t* device_cache() const noexcept { return d_cache_fp8_; }
    size_t num_sets() const noexcept { return n_sets_; }
    size_t total_slots() const noexcept { return total_slots_; }
    size_t vram_bytes() const noexcept { return total_slots_ * static_cast<size_t>(kPleFp8RowBytes); }
    const PleVramCacheStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = PleVramCacheStats{}; }

    struct MissGatherItem {
        uint64_t row_id;
        int32_t  miss_idx;
        int32_t  dup_of_mi;  // >= 0: duplicate of earlier miss_idx in same batch; -1: unique miss
        int32_t  lookup_idx; // original i in 0..n_lookups-1 (0..15 == t=0 anchor heads)
    };

    // Read-only probe for #6A anchor pre-gather (does NOT mutate tags, MRU, or stats!)
    inline bool contains_row(uint64_t rid) const noexcept {
        if (!enabled_) return false;
        const uint64_t set = hash64(rid) & set_mask_;
        const uint32_t s0 = static_cast<uint32_t>(set << 1);
        return (h_tags_[s0] == rid) || (h_tags_[s0 + 1u] == rid);
    }

    // Plans one batch of `n_lookups` (= 16 * T) lookups against the 2-way tag table WITHOUT decoding bytes yet.
    // Populates `h_slot_idx[0..n_lookups-1]`, `h_promote_slot[0..n_misses-1]`, and `out_misses[0..n_misses-1]`,
    // enabling 2-stage `_mm_prefetch` DF11 decoding across all unique misses + #6A pre-decoded t=0 reuse!
    int plan_rows_only(
        const uint64_t* row_ids,
        int n_lookups,
        int32_t* h_slot_idx,
        int32_t* h_promote_slot,
        MissGatherItem* out_misses
    ) {
        if (!enabled_ || n_lookups <= 0) return 0;
        ensure_scratch(static_cast<size_t>(n_lookups) * 4ULL);
        const uint32_t epoch = next_epoch();
        const size_t smask = scratch_cap_ - 1ULL;

        auto find_scratch = [&](uint32_t slot) -> int {
            size_t pos = static_cast<size_t>(hash64(slot)) & smask;
            while (scratch_epoch_[pos] == epoch) {
                if (scratch_slot_[pos] == slot) return static_cast<int>(pos);
                pos = (pos + 1ULL) & smask;
            }
            return -1;
        };
        auto insert_scratch = [&](uint32_t slot, uint8_t kind, int32_t mi) {
            size_t pos = static_cast<size_t>(hash64(slot)) & smask;
            while (scratch_epoch_[pos] == epoch) {
                if (scratch_slot_[pos] == slot) {
                    scratch_kind_[pos] = kind;
                    scratch_mi_[pos] = mi;
                    return;
                }
                pos = (pos + 1ULL) & smask;
            }
            scratch_epoch_[pos] = epoch;
            scratch_slot_[pos] = slot;
            scratch_kind_[pos] = kind;
            scratch_mi_[pos] = mi;
        };

        constexpr int kTagPre = 4;
        const int pe = std::min(n_lookups, kTagPre);
        for (int i = 0; i < pe; ++i) {
            const uint64_t set = hash64(row_ids[i]) & set_mask_;
            OPTC_PREFETCH(&h_tags_[static_cast<size_t>(set << 1)]);
        }

        int n_misses = 0;
        for (int i = 0; i < n_lookups; ++i) {
            if (i + kTagPre < n_lookups) {
                const uint64_t nset = hash64(row_ids[i + kTagPre]) & set_mask_;
                OPTC_PREFETCH(&h_tags_[static_cast<size_t>(nset << 1)]);
            }
            const uint64_t rid = row_ids[i];
            const uint64_t set = hash64(rid) & set_mask_;
            const uint32_t s0 = static_cast<uint32_t>(set << 1);
            const uint32_t s1 = s0 + 1u;

            int32_t hit_slot = -1;
            if (h_tags_[s0] == rid) {
                hit_slot = static_cast<int32_t>(s0);
            } else if (h_tags_[s1] == rid) {
                hit_slot = static_cast<int32_t>(s1);
            }

            if (hit_slot >= 0) {
                const int sp = find_scratch(static_cast<uint32_t>(hit_slot));
                if (sp < 0 || scratch_kind_[sp] == kScratchReadHit) {
                    if (sp < 0) insert_scratch(static_cast<uint32_t>(hit_slot), kScratchReadHit, -1);
                    h_mru_[set] = static_cast<uint8_t>(static_cast<uint32_t>(hit_slot) & 1u);
                    h_slot_idx[i] = hit_slot;
                    stats_.hits++;
                    continue;
                }
                const int mi = n_misses++;
                if (out_misses != nullptr) {
                    out_misses[mi] = MissGatherItem{rid, mi, scratch_mi_[sp], i};
                }
                h_slot_idx[i] = -(mi + 1);
                h_promote_slot[mi] = -1;
                stats_.misses++;
                stats_.bypasses++;
                continue;
            }

            const int mi = n_misses++;
            if (out_misses != nullptr) {
                out_misses[mi] = MissGatherItem{rid, mi, -1, i};
            }
            h_slot_idx[i] = -(mi + 1);
            stats_.misses++;

            uint32_t vic;
            if (h_tags_[s0] == UINT64_MAX) {
                vic = s0;
            } else if (h_tags_[s1] == UINT64_MAX) {
                vic = s1;
            } else {
                const uint32_t lru_way = 1u - (static_cast<uint32_t>(h_mru_[set]) & 1u);
                vic = s0 + lru_way;
            }

            if (find_scratch(vic) >= 0) {
                h_promote_slot[mi] = -1;
                stats_.bypasses++;
            } else {
                h_tags_[vic] = rid;
                h_mru_[set] = static_cast<uint8_t>(vic & 1u);
                h_promote_slot[mi] = static_cast<int32_t>(vic);
                insert_scratch(vic, kScratchPromote, mi);
            }
        }
        return n_misses;
    }

    // Plans one batch of `n_lookups` (= 16 * T) row lookups against the host-mirrored 2-way tag table,
    // fetches/decodes ONLY cache misses via `fetch_fp8_row(row_id, dst_128)`, and returns `n_misses`.
    // `h_miss_fp8` may be nullptr for pure-CPU hit-rate simulation (skips byte fetch/copy).
    template <typename FetchRowFn>
    int plan_and_gather_rows(
        const uint64_t* row_ids,
        int n_lookups,
        int32_t* h_slot_idx,
        int32_t* h_promote_slot,
        uint8_t* h_miss_fp8,
        FetchRowFn&& fetch_fp8_row
    ) {
        if (!enabled_ || n_lookups <= 0) return 0;
        ensure_scratch(static_cast<size_t>(n_lookups) * 4ULL);
        const uint32_t epoch = next_epoch();
        const size_t smask = scratch_cap_ - 1ULL;

        auto find_scratch = [&](uint32_t slot) -> int {
            size_t pos = static_cast<size_t>(hash64(slot)) & smask;
            while (scratch_epoch_[pos] == epoch) {
                if (scratch_slot_[pos] == slot) return static_cast<int>(pos);
                pos = (pos + 1ULL) & smask;
            }
            return -1;
        };
        auto insert_scratch = [&](uint32_t slot, uint8_t kind, int32_t mi) {
            size_t pos = static_cast<size_t>(hash64(slot)) & smask;
            while (scratch_epoch_[pos] == epoch) {
                if (scratch_slot_[pos] == slot) {
                    scratch_kind_[pos] = kind;
                    scratch_mi_[pos] = mi;
                    return;
                }
                pos = (pos + 1ULL) & smask;
            }
            scratch_epoch_[pos] = epoch;
            scratch_slot_[pos] = slot;
            scratch_kind_[pos] = kind;
            scratch_mi_[pos] = mi;
        };

        int n_misses = 0;
        for (int i = 0; i < n_lookups; ++i) {
            const uint64_t rid = row_ids[i];
            const uint64_t set = hash64(rid) & set_mask_;
            const uint32_t s0 = static_cast<uint32_t>(set << 1);
            const uint32_t s1 = s0 + 1u;

            int32_t hit_slot = -1;
            if (h_tags_[s0] == rid) {
                hit_slot = static_cast<int32_t>(s0);
            } else if (h_tags_[s1] == rid) {
                hit_slot = static_cast<int32_t>(s1);
            }

            if (hit_slot >= 0) {
                const int sp = find_scratch(static_cast<uint32_t>(hit_slot));
                if (sp < 0 || scratch_kind_[sp] == kScratchReadHit) {
                    // Pure VRAM HIT: zero Host DF11 decode, zero 128B H2D copy!
                    if (sp < 0) insert_scratch(static_cast<uint32_t>(hit_slot), kScratchReadHit, -1);
                    h_mru_[set] = static_cast<uint8_t>(static_cast<uint32_t>(hit_slot) & 1u);
                    h_slot_idx[i] = hit_slot;
                    stats_.hits++;
                    continue;
                }
                // Same row_id already missed & scheduled for promotion in this batch:
                // reuse its already-decoded 128B miss buffer to avoid GPU read/write race!
                const int mi = n_misses++;
                if (h_miss_fp8 != nullptr) {
                    const int32_t prev_mi = scratch_mi_[sp];
                    std::memcpy(
                        h_miss_fp8 + static_cast<size_t>(mi) * kPleFp8RowBytes,
                        h_miss_fp8 + static_cast<size_t>(prev_mi) * kPleFp8RowBytes,
                        kPleFp8RowBytes);
                }
                h_slot_idx[i] = -(mi + 1);
                h_promote_slot[mi] = -1;
                stats_.misses++;
                stats_.bypasses++;
                continue;
            }

            // MISS: fetch/decode 128B FP8 row into pinned miss buffer
            const int mi = n_misses++;
            if (h_miss_fp8 != nullptr) {
                fetch_fp8_row(rid, h_miss_fp8 + static_cast<size_t>(mi) * kPleFp8RowBytes);
            }
            h_slot_idx[i] = -(mi + 1);
            stats_.misses++;

            // Pick victim way: prefer empty slot, else LRU way (1 - mru[set])
            uint32_t vic;
            if (h_tags_[s0] == UINT64_MAX) {
                vic = s0;
            } else if (h_tags_[s1] == UINT64_MAX) {
                vic = s1;
            } else {
                const uint32_t lru_way = 1u - (static_cast<uint32_t>(h_mru_[set]) & 1u);
                vic = s0 + lru_way;
            }

            if (find_scratch(vic) >= 0) {
                // Victim slot is busy in this batch (read hit or earlier promotion); bypass to stay race-free!
                h_promote_slot[mi] = -1;
                stats_.bypasses++;
            } else {
                h_tags_[vic] = rid;
                h_mru_[set] = static_cast<uint8_t>(vic & 1u);
                h_promote_slot[mi] = static_cast<int32_t>(vic);
                insert_scratch(vic, kScratchPromote, mi);
            }
        }
        return n_misses;
    }

    // Async H2D copy of ONLY the tiny slot plan + `n_misses` rows (100% CUDA-Graph compatible staging!)
    void async_h2d_upload(
        int n_lookups,
        int n_misses,
        const int32_t* h_slot_idx_pinned,
        const int32_t* h_promote_slot_pinned,
        const uint8_t* h_miss_fp8_pinned,
        int32_t* d_slot_idx,
        int32_t* d_promote_slot,
        uint8_t* d_miss_fp8,
        cudaStream_t st = nullptr
    ) const {
        if (n_lookups <= 0) return;
        cudaMemcpyAsync(
            d_slot_idx, h_slot_idx_pinned,
            static_cast<size_t>(n_lookups) * sizeof(int32_t),
            cudaMemcpyHostToDevice, st);
        if (n_misses > 0) {
            cudaMemcpyAsync(
                d_promote_slot, h_promote_slot_pinned,
                static_cast<size_t>(n_misses) * sizeof(int32_t),
                cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(
                d_miss_fp8, h_miss_fp8_pinned,
                static_cast<size_t>(n_misses) * static_cast<size_t>(kPleFp8RowBytes),
                cudaMemcpyHostToDevice, st);
        }
    }

    // Batched prewarm of hot Zipf row_ids into VRAM cache (uses 4 MiB chunked scatter kernel).
    template <typename FetchRowFn>
    size_t prewarm_hot_rows(
        const std::vector<uint64_t>& hot_row_ids,
        FetchRowFn&& fetch_fp8_row,
        cudaStream_t st = nullptr
    ) {
        if (!enabled_ || hot_row_ids.empty()) return 0;

        constexpr size_t kChunkRows = 32768; // 4 MiB FP8 staging per chunk
        std::vector<uint8_t> h_fp8;
        std::vector<int32_t> h_slots;
        h_fp8.reserve(std::min(hot_row_ids.size(), kChunkRows) * static_cast<size_t>(kPleFp8RowBytes));
        h_slots.reserve(std::min(hot_row_ids.size(), kChunkRows));

        uint8_t* d_tmp_fp8 = nullptr;
        int32_t* d_tmp_slots = nullptr;
        if (d_cache_fp8_ != nullptr) {
            const size_t max_c = std::min(hot_row_ids.size(), kChunkRows);
            cudaError_t e1 = cudaMalloc(&d_tmp_fp8, max_c * static_cast<size_t>(kPleFp8RowBytes));
            cudaError_t e2 = cudaMalloc(&d_tmp_slots, max_c * sizeof(int32_t));
            if (e1 != cudaSuccess || e2 != cudaSuccess) {
                if (d_tmp_fp8) cudaFree(d_tmp_fp8);
                if (d_tmp_slots) cudaFree(d_tmp_slots);
                throw std::runtime_error("PleVramZipfCache::prewarm_hot_rows: cudaMalloc failed");
            }
        }

        auto flush_chunk = [&]() {
            if (h_slots.empty()) return;
            const int n = static_cast<int>(h_slots.size());
            if (d_cache_fp8_ != nullptr) {
                cudaMemcpyAsync(
                    d_tmp_fp8, h_fp8.data(),
                    static_cast<size_t>(n) * static_cast<size_t>(kPleFp8RowBytes),
                    cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(
                    d_tmp_slots, h_slots.data(),
                    static_cast<size_t>(n) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, st);
                kernels::ple_vram_cache_scatter_kernel<<<n, kPleHeadDim, 0, st>>>(
                    d_cache_fp8_, d_tmp_fp8, d_tmp_slots, n);
                cudaStreamSynchronize(st);
            }
            h_fp8.clear();
            h_slots.clear();
        };

        size_t inserted = 0;
        for (uint64_t rid : hot_row_ids) {
            const uint64_t set = hash64(rid) & set_mask_;
            const uint32_t s0 = static_cast<uint32_t>(set << 1);
            const uint32_t s1 = s0 + 1u;
            if (h_tags_[s0] == rid) {
                h_mru_[set] = 0;
                continue;
            }
            if (h_tags_[s1] == rid) {
                h_mru_[set] = 1;
                continue;
            }
            uint32_t vic;
            if (h_tags_[s0] == UINT64_MAX) {
                vic = s0;
            } else if (h_tags_[s1] == UINT64_MAX) {
                vic = s1;
            } else {
                vic = s0 + (1u - (static_cast<uint32_t>(h_mru_[set]) & 1u));
            }
            h_tags_[vic] = rid;
            h_mru_[set] = static_cast<uint8_t>(vic & 1u);
            if (d_cache_fp8_ != nullptr) {
                const size_t off = h_fp8.size();
                h_fp8.resize(off + static_cast<size_t>(kPleFp8RowBytes));
                fetch_fp8_row(rid, h_fp8.data() + off);
                h_slots.push_back(static_cast<int32_t>(vic));
                if (h_slots.size() >= kChunkRows) flush_chunk();
            }
            inserted++;
        }
        flush_chunk();

        if (d_tmp_fp8) cudaFree(d_tmp_fp8);
        if (d_tmp_slots) cudaFree(d_tmp_slots);
        stats_.prewarmed += inserted;
        return inserted;
    }

private:
    static constexpr uint8_t kScratchReadHit = 1;
    static constexpr uint8_t kScratchPromote = 2;

    void ensure_scratch(size_t min_cap) {
        size_t cap = std::max<size_t>(2048, scratch_cap_);
        while (cap < min_cap) cap <<= 1;
        if (cap == scratch_cap_ && !scratch_epoch_.empty()) return;
        scratch_cap_ = cap;
        scratch_epoch_.assign(cap, 0);
        scratch_slot_.assign(cap, 0);
        scratch_kind_.assign(cap, 0);
        scratch_mi_.assign(cap, -1);
        cur_epoch_ = 1;
    }

    uint32_t next_epoch() {
        uint32_t e = ++cur_epoch_;
        if (e == 0) {
            std::fill(scratch_epoch_.begin(), scratch_epoch_.end(), 0u);
            cur_epoch_ = 1;
            e = 1;
        }
        return e;
    }

    bool enabled_ = false;
    uint8_t* d_cache_fp8_ = nullptr;
    size_t n_sets_ = 0;
    size_t set_mask_ = 0;
    size_t total_slots_ = 0;
    std::vector<uint64_t> h_tags_;
    std::vector<uint8_t> h_mru_;
    PleVramCacheStats stats_{};

    size_t scratch_cap_ = 0;
    uint32_t cur_epoch_ = 0;
    std::vector<uint32_t> scratch_epoch_;
    std::vector<uint32_t> scratch_slot_;
    std::vector<uint8_t> scratch_kind_;
    std::vector<int32_t> scratch_mi_;
};

// ============================================================================
// Phase 3 (`PleStoreMode::DIRECT_NVME_CACHE`): Direct Unbuffered NVMe PLE Store
//   - Direct unbuffered NVMe I/O:
//       * Windows: CreateFileW(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS)
//                  + 4 KiB sector-aligned pooled buffers + Win32 IOCP (GetQueuedCompletionStatusEx)
//       * POSIX:   O_DIRECT + pread (graceful buffered pread fallback if FS rejects O_DIRECT)
//   - Strictly bounded host RAM (`max_cache_bytes`, default 2.0 GiB):
//       * Sharded power-of-2 open-addressing hash table (backward-shift deletion: zero tombstones)
//       * 2-bit saturating CLOCK-Sweep eviction (cold probation at ref=0, hot rows up to ref=3)
//       * Pre-allocated 4 KiB-aligned row slab + reusable per-context batch scratch (zero steady-state malloc)
//   - Automatic intra-batch row_id deduplication + sorted 4 KiB sector coalescing
//   - Double-buffered pinned host staging (`cudaHostAlloc`) + `fetch_rows_async_h2d`
//   - Thread-safe concurrent reads across independent pooled IOCP contexts & sharded cache
// ============================================================================
struct DirectNvmeTableDesc {
    std::string path;            // Backing NVMe file path (UTF-8)
    uint64_t    base_offset = 0; // Arbitrary byte offset in file (need not be 4 KiB aligned)
    uint64_t    num_rows    = 0; // Row count in this table segment
};

struct DirectNvmeCacheConfig {
    size_t max_cache_bytes        = 2ULL << 30; // Strict host RAM budget (default 2.0 GiB)
    size_t row_bytes              = 2048;       // Fixed row stride in bytes (arbitrary >= 1)
    size_t io_queue_depth         = 128;        // Max concurrent overlapped NVMe reads (default 128: full B=8 in 1 wave!)
    size_t coalesce_max_bytes     = 65536;      // Max coalesced 4 KiB-aligned NVMe read span
    size_t coalesce_gap_bytes     = 0;          // Max gap between aligned sectors to coalesce (0 = same/adjacent)
    size_t num_shards             = 64;         // Power-of-2 cache shards for low-contention MT access
    size_t staging_max_rows       = 0;          // Optional upfront double-buffered pinned staging capacity (0 = lazy)
    bool   use_direct_io          = true;       // FILE_FLAG_NO_BUFFERING (Win32) / O_DIRECT (POSIX)
    bool   strict_direct_io       = false;      // If true, throw instead of falling back when O_DIRECT unavailable
    // Wave F1/F2 Low-Latency NVMe additions (100% backward-compatible defaults):
    size_t io_submit_threads             = 8;                // Persistent spin-parked parallel NVMe submit/IOCP lanes (1..8; 8 wins on SN850!)
    size_t io_min_parallel_reads         = 8;                // Minimum coalesced reads to fan out across parallel lanes (T=1 16 rows fans out!)
    size_t io_spin_us                    = 15000;            // Active spin (15 ms: bridges 4.8ms T=1 & 8.4ms B=8 -> 0 CV wakes, 0% CPU when idle!)
    bool   use_compact_32bit_keys        = true;             // 32-bit hash keys/slots when total_rows < 2^32 (+15..37% capacity for 62B ng3!)
    // Wave F2 Optional Full-RAM Resident Mode (DEFAULT OFF: strict <= 2.0 GiB RSS!):
    // Activates ONLY when `allow_full_ram_resident == true` OR `max_cache_bytes >= full_ram_auto_threshold_bytes` (19,500 MiB)
    // AND the full table fits inside `max_cache_bytes`. Preloads via multi-threaded unbuffered IOCP sequential read!
    bool   allow_full_ram_resident       = false;
    size_t full_ram_auto_threshold_bytes = (19500ULL << 20); // 19,500 MiB (~19.04 GiB) -> `--ple-cache-mb 20480` auto-enables RAM resident!
    size_t ram_preload_threads           = 8;                // Parallel IOCP sequential preload threads (1..16)
};

struct DirectNvmeCacheStats {
    uint64_t lookups               = 0;
    uint64_t cache_hits            = 0;
    uint64_t cache_misses          = 0;
    uint64_t batch_dedup_saved     = 0;
    uint64_t unique_nvme_rows      = 0;
    uint64_t nvme_read_ops         = 0;
    uint64_t nvme_bytes_read       = 0;
    uint64_t evictions             = 0;
    size_t   cache_capacity_rows   = 0;
    size_t   cache_used_rows       = 0;
    size_t   cache_allocated_bytes = 0;
    size_t   pinned_staging_bytes  = 0;
    bool     direct_io_active      = false;
    size_t   io_queue_depth        = 0;
    size_t   io_submit_threads     = 0;
    uint64_t warmed_rows           = 0;
    uint64_t pinned_rows           = 0;
    bool     ram_resident_active   = false;
    double   ram_preload_ms        = 0.0;
    uint64_t hot_tier_hits         = 0;
    uint64_t hot_tier_misses       = 0;
    size_t   hot_tier_rows         = 0;
    size_t   hot_tier_bytes        = 0;
    double   hot_tier_load_ms      = 0.0;
    bool     hot_tier_active       = false;

    double hit_rate() const noexcept {
        return lookups ? static_cast<double>(cache_hits) / static_cast<double>(lookups) : 0.0;
    }
    double hot_tier_hit_rate() const noexcept {
        const uint64_t tot = hot_tier_hits + hot_tier_misses;
        return tot ? static_cast<double>(hot_tier_hits) / static_cast<double>(tot) : 0.0;
    }
};

class DirectNvmePleStore {
public:
    static constexpr uint64_t kSectorSize  = 4096ULL;
    static constexpr uint64_t kEmptyKey    = UINT64_MAX;
    static constexpr uint32_t kEmptyKey32  = UINT32_MAX;
    static constexpr uint32_t kInvalidSlot    = UINT32_MAX;
    static constexpr uint8_t  kMaxClockRef    = 3;
    static constexpr uint8_t  kPinnedClockRef = 0xFF; // Non-evictable Zipf-pinned hot slot (capped <=25% per shard)

    DirectNvmePleStore() = default;
    ~DirectNvmePleStore() { close(); }

    DirectNvmePleStore(const DirectNvmePleStore&) = delete;
    DirectNvmePleStore& operator=(const DirectNvmePleStore&) = delete;

    static inline uint64_t hash64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    void open_flat(
        const std::string& path,
        uint64_t base_offset,
        uint64_t total_rows,
        const DirectNvmeCacheConfig& cfg = DirectNvmeCacheConfig{}
    ) {
        std::vector<DirectNvmeTableDesc> tables(1);
        tables[0].path = path;
        tables[0].base_offset = base_offset;
        tables[0].num_rows = total_rows;
        open_tables(tables, cfg);
    }

    void open_tables(
        const std::vector<DirectNvmeTableDesc>& tables,
        const DirectNvmeCacheConfig& cfg = DirectNvmeCacheConfig{}
    ) {
        close();
        if (tables.empty()) {
            throw std::invalid_argument("DirectNvmePleStore::open_tables: empty table list");
        }
        if (cfg.row_bytes == 0) {
            throw std::invalid_argument("DirectNvmePleStore::open_tables: row_bytes must be > 0");
        }
        if (cfg.max_cache_bytes == 0) {
            throw std::invalid_argument("DirectNvmePleStore::open_tables: max_cache_bytes must be > 0");
        }

        cfg_ = cfg;
        row_bytes_ = cfg.row_bytes;
        const size_t min_aligned_row = static_cast<size_t>(
            ((kSectorSize - 1ULL) + static_cast<uint64_t>(row_bytes_) + (kSectorSize - 1ULL)) & ~(kSectorSize - 1ULL));
        slot_io_bytes_ = std::max<size_t>(
            align_up_sector(std::max<size_t>(cfg.coalesce_max_bytes, static_cast<size_t>(kSectorSize))),
            min_aligned_row);
        io_qd_ = std::max<size_t>(1, std::min<size_t>(cfg.io_queue_depth ? cfg.io_queue_depth : 128, 512));
        coalesce_gap_bytes_ = align_up_sector(cfg.coalesce_gap_bytes);
        io_min_parallel_reads_ = std::max<size_t>(2, cfg.io_min_parallel_reads ? cfg.io_min_parallel_reads : 8);
        if (const char* v = std::getenv("OPTC_PLE_NVME_MIN_PARALLEL_READS")) {
            if (*v) {
                const long long parsed = std::strtoll(v, nullptr, 10);
                if (parsed >= 2 && parsed <= 256LL) io_min_parallel_reads_ = static_cast<size_t>(parsed);
            }
        }
        io_spin_us_ = cfg.io_spin_us;
        if (const char* v = std::getenv("OPTC_PLE_NVME_SPIN_US")) {
            if (*v) {
                const long long parsed = std::strtoll(v, nullptr, 10);
                if (parsed >= 0 && parsed <= 100000LL) io_spin_us_ = static_cast<size_t>(parsed);
            }
        }
        size_t req_submit_t = cfg.io_submit_threads ? cfg.io_submit_threads : 1;
        if (const char* v = std::getenv("OPTC_PLE_NVME_SUBMIT_THREADS")) {
            if (*v) {
                const long long parsed = std::strtoll(v, nullptr, 10);
                if (parsed >= 1 && parsed <= 8LL) req_submit_t = static_cast<size_t>(parsed);
            }
        }
        const unsigned hw_c = std::thread::hardware_concurrency();
        const size_t max_submit_t = std::min<size_t>(8, std::max<size_t>(1, hw_c ? static_cast<size_t>(hw_c) : 4ULL));
        io_submit_threads_ = std::max<size_t>(1, std::min<size_t>(req_submit_t, max_submit_t));

        // Deduplicate backing file paths and build table index
        unique_files_.clear();
        table_metas_.clear();
        table_row_ends_.clear();
        table_metas_.reserve(tables.size());
        table_row_ends_.reserve(tables.size());

        uint64_t running_rows = 0;
        bool all_equal = true;
        const uint64_t first_rows = tables[0].num_rows;
        for (size_t i = 0; i < tables.size(); ++i) {
            const auto& td = tables[i];
            if (td.path.empty() || td.num_rows == 0) {
                throw std::invalid_argument("DirectNvmePleStore::open_tables: invalid table path or num_rows");
            }
            if (td.num_rows != first_rows) all_equal = false;
            uint32_t fidx = UINT32_MAX;
            for (uint32_t j = 0; j < unique_files_.size(); ++j) {
                if (unique_files_[j].path == td.path) {
                    fidx = j;
                    break;
                }
            }
            if (fidx == UINT32_MAX) {
                fidx = static_cast<uint32_t>(unique_files_.size());
                FileMeta fm{};
                fm.path = td.path;
#ifdef _WIN32
                fm.wpath = utf8_to_wide(td.path);
#endif
                unique_files_.push_back(std::move(fm));
            }
            TableMeta tm{};
            tm.file_idx = fidx;
            tm.base_offset = td.base_offset;
            tm.row_start = running_rows;
            tm.num_rows = td.num_rows;
            running_rows += td.num_rows;
            table_metas_.push_back(tm);
            table_row_ends_.push_back(running_rows);
        }
        total_rows_ = running_rows;
        uniform_table_rows_ = (all_equal && first_rows > 0) ? first_rows : 0;

        // Check Wave F2 optional Full-RAM Resident preload (ONLY when explicitly opted-in OR max_cache_bytes >= threshold)
        const bool data_mul_ok = (total_rows_ > 0) &&
            (total_rows_ <= (UINT64_MAX / static_cast<uint64_t>(row_bytes_)));
        const uint64_t total_data_bytes_u64 = data_mul_ok
            ? (total_rows_ * static_cast<uint64_t>(row_bytes_))
            : UINT64_MAX;
        const bool want_ram_resident = data_mul_ok &&
            (cfg_.allow_full_ram_resident ||
             (cfg_.full_ram_auto_threshold_bytes > 0 && cfg_.max_cache_bytes >= cfg_.full_ram_auto_threshold_bytes)) &&
            (total_data_bytes_u64 <= static_cast<uint64_t>(cfg_.max_cache_bytes));

        if (want_ram_resident) {
            try {
                preload_ram_resident(static_cast<size_t>(total_data_bytes_u64));
                is_open_ = true;
                if (cfg_.staging_max_rows > 0) {
                    init_pinned_staging(cfg_.staging_max_rows);
                }
                return;
            } catch (...) {
                close();
                throw;
            }
        }

        // Open and validate primary I/O context (verifies files exist, sizes cover all tables, and Direct I/O status)
        try {
            // Scale primary IO queue depth if max_cache_bytes is very small so IO buffers fit cleanly in budget
            while (io_qd_ > 1 && io_qd_ * slot_io_bytes_ > cfg_.max_cache_bytes / 4ULL) {
                io_qd_ >>= 1;
            }
            if (io_qd_ == 1 && slot_io_bytes_ > cfg_.max_cache_bytes / 4ULL &&
                min_aligned_row < slot_io_bytes_) {
                slot_io_bytes_ = min_aligned_row;
            }
            io_submit_threads_ = std::min<size_t>(io_submit_threads_, io_qd_);
            const size_t primary_io_bytes = io_qd_ * slot_io_bytes_;

            auto primary_ctx = create_io_context(io_submit_threads_);
            direct_io_active_ = primary_ctx->direct_io;

            // Validate every table's byte range against actual on-disk file size
            for (size_t i = 0; i < table_metas_.size(); ++i) {
                const auto& tm = table_metas_[i];
                const uint64_t fsz = unique_files_[tm.file_idx].file_size;
                const uint64_t need = tm.base_offset + tm.num_rows * static_cast<uint64_t>(row_bytes_);
                if (need > fsz) {
                    throw std::runtime_error(
                        "DirectNvmePleStore::open_tables: table " + std::to_string(i) +
                        " exceeds file size (need=" + std::to_string(need) +
                        " file_size=" + std::to_string(fsz) + ")");
                }
            }

            primary_ctx_ = std::move(primary_ctx);
            primary_in_use_.store(false, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(io_pool_mu_);
                io_ctx_count_ = 1;
            }

            // Allocate strictly bounded sharded CLOCK cache within max_cache_bytes
            use_keys32_ = cfg_.use_compact_32bit_keys && (total_rows_ < static_cast<uint64_t>(UINT32_MAX));
            const size_t cache_budget = (cfg_.max_cache_bytes > primary_io_bytes)
                ? (cfg_.max_cache_bytes - primary_io_bytes)
                : 0;
            init_cache_shards(cache_budget, primary_io_bytes);

            is_open_ = true;

            if (cfg_.staging_max_rows > 0) {
                init_pinned_staging(cfg_.staging_max_rows);
            }
        } catch (...) {
            close();
            throw;
        }
    }

    void close() noexcept {
        // Cancel background warming & stop persistent NVMe submit workers BEFORE freeing handles/slabs!
        stop_background_warm();
        stop_io_workers();

        // Synchronize and release pinned H2D staging buffers
        free_pinned_staging();

        is_open_ = false;

        // Release primary & pooled I/O contexts
        primary_ctx_.reset();
        primary_in_use_.store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(io_pool_mu_);
            io_pool_.clear();
            io_ctx_count_ = 0;
        }

        // Release cache slabs and shard metadata
        hot_tier_.close();
        shards_.clear();
        if (ram_resident_raw_ != nullptr) {
#ifdef _WIN32
            VirtualFree(ram_resident_raw_, 0, MEM_RELEASE);
#else
            aligned_free_4k(ram_resident_raw_);
#endif
            ram_resident_raw_ = nullptr;
        }
        ram_resident_buf_ = nullptr;
        ram_resident_alloc_bytes_ = 0;
        ram_resident_active_ = false;
        ram_preload_ms_ = 0.0;
        if (data_slab_ != nullptr) {
            aligned_free_4k(data_slab_);
            data_slab_ = nullptr;
        }
        data_slab_bytes_ = 0;
        cache_capacity_rows_ = 0;
        cache_allocated_bytes_ = 0;
        shard_mask_ = 0;
        shard_bits_ = 0;
        total_rows_ = 0;
        uniform_table_rows_ = 0;
        row_bytes_ = 0;
        use_keys32_ = false;
        direct_io_active_ = false;
        unique_files_.clear();
        table_metas_.clear();
        table_row_ends_.clear();
        reset_global_stats();
    }

    bool is_open() const noexcept { return is_open_; }
    bool direct_io_active() const noexcept { return direct_io_active_; }
    bool is_ram_resident() const noexcept { return ram_resident_active_; }
    double ram_preload_ms() const noexcept { return ram_preload_ms_; }
    size_t row_bytes() const noexcept { return row_bytes_; }
    uint64_t total_rows() const noexcept { return total_rows_; }
    size_t num_tables() const noexcept { return table_metas_.size(); }
    size_t cache_capacity_rows() const noexcept { return cache_capacity_rows_; }
    size_t cache_allocated_bytes() const noexcept { return cache_allocated_bytes_; }
    size_t max_cache_bytes() const noexcept { return cfg_.max_cache_bytes; }
    size_t io_queue_depth() const noexcept { return io_qd_; }
    size_t io_submit_threads() const noexcept { return io_submit_threads_; }
    size_t io_min_parallel_reads() const noexcept { return io_min_parallel_reads_; }
    bool compact_32bit_keys_active() const noexcept { return use_keys32_; }

    // Deterministic 64-bit FNV-1a backing-table identity digest (16 sampled backing rows + backing_header_crc)
    uint64_t compute_source_identity_fnv1a(uint64_t backing_header_crc = 0ULL) {
        if (!is_open_ || total_rows_ == 0 || row_bytes_ == 0) {
            throw std::logic_error("DirectNvmePleStore::compute_source_identity_fnv1a: store is not open");
        }
        uint64_t rids[16];
        ple_source_identity_sample_rows(total_rows_, rids);
        std::vector<uint8_t> sample(16ULL * row_bytes_);
        fetch_rows_internal(rids, 16, sample.data(), /*insert_init_ref=*/0u, /*skip_hot_tier=*/true);
        return ple_compute_source_identity_fnv1a(
            backing_header_crc, total_rows_, static_cast<uint32_t>(row_bytes_), sample.data());
    }

    // Lock-free contiguous Zipf-Hot Tier (`OPZHv001`) attachment (requires valid params, euclid flag, & backing identity!)
    void load_zipf_hot_tier(
        const std::string& hot_path,
        const PleHashParams* expected_params,
        bool expected_euclid,
        uint64_t backing_header_crc = 0ULL
    ) {
        if (!is_open_) {
            throw std::logic_error("DirectNvmePleStore::load_zipf_hot_tier: store is not open");
        }
        if (expected_params == nullptr || !expected_params->valid) {
            throw std::invalid_argument("DirectNvmePleStore::load_zipf_hot_tier: valid expected_params required");
        }
        const uint64_t expected_identity = compute_source_identity_fnv1a(backing_header_crc);
        hot_tier_.load_file(hot_path, expected_params, row_bytes_, expected_euclid ? 1 : 0, expected_identity);
        stat_hot_tier_hits_.store(0, std::memory_order_relaxed);
        stat_hot_tier_misses_.store(0, std::memory_order_relaxed);
    }

    void open_zipf_hot_tier_from_memory(
        const uint32_t* row_ids,
        const uint8_t* rows_data,
        size_t num_hot_rows
    ) {
        if (!is_open_) {
            throw std::logic_error("DirectNvmePleStore::open_zipf_hot_tier_from_memory: store is not open");
        }
        hot_tier_.open_from_memory(row_ids, rows_data, num_hot_rows, row_bytes_, total_rows_);
        stat_hot_tier_hits_.store(0, std::memory_order_relaxed);
        stat_hot_tier_misses_.store(0, std::memory_order_relaxed);
    }

    void clear_zipf_hot_tier() noexcept {
        hot_tier_.close();
        stat_hot_tier_hits_.store(0, std::memory_order_relaxed);
        stat_hot_tier_misses_.store(0, std::memory_order_relaxed);
    }

    void reset_hot_tier_stats() noexcept {
        stat_hot_tier_hits_.store(0, std::memory_order_relaxed);
        stat_hot_tier_misses_.store(0, std::memory_order_relaxed);
    }

    bool has_zipf_hot_tier() const noexcept { return hot_tier_.enabled(); }
    const PleZipfHotTable& zipf_hot_tier() const noexcept { return hot_tier_; }
    void note_hot_tier_hits(uint64_t n) const noexcept {
        if (n > 0) stat_hot_tier_hits_.fetch_add(n, std::memory_order_relaxed);
    }
    void note_hot_tier_misses(uint64_t n) const noexcept {
        if (n > 0) stat_hot_tier_misses_.fetch_add(n, std::memory_order_relaxed);
    }

    // Eagerly spin up persistent parallel NVMe submit workers (otherwise lazily started on first parallel miss batch)
    void warm_io_workers() {
        if (!is_open_ || ram_resident_active_ || io_submit_threads_ <= 1) return;
        ensure_io_workers();
    }

    // Frequency-seeded / pre-warm API: batch-loads specified hot `row_ids` into the CLOCK cache
    // with elevated `initial_clock_ref` (default 2, clamped to kMaxClockRef=3) while strictly
    // honoring `cache_capacity_rows()` and `max_cache_bytes()`. Returns number of newly cached rows.
    size_t warm_top_rows(
        const uint64_t* row_ids,
        size_t count,
        uint8_t initial_clock_ref = 2,
        const std::atomic<bool>* cancel_flag = nullptr
    ) {
        if (!is_open_ || ram_resident_active_ || row_ids == nullptr || count == 0 || cache_capacity_rows_ == 0) return 0;
        const size_t cap_limit = std::min(count, cache_capacity_rows_);
        const uint8_t init_ref = (initial_clock_ref == kPinnedClockRef)
            ? kPinnedClockRef
            : std::min<uint8_t>(initial_clock_ref, kMaxClockRef);

        constexpr size_t kChunk = 1024;
        std::vector<uint64_t> miss_chunk;
        miss_chunk.reserve(kChunk);
        std::vector<uint8_t> scratch_dst;
        size_t warmed = 0;

        for (size_t off = 0; off < cap_limit; off += kChunk) {
            if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire)) break;
            const size_t take = std::min(kChunk, cap_limit - off);
            miss_chunk.clear();
            for (size_t i = 0; i < take; ++i) {
                const uint64_t rid = row_ids[off + i];
                if (rid >= total_rows_) continue;
                if (!contains_row_and_bump(rid, init_ref)) {
                    miss_chunk.push_back(rid);
                }
            }
            if (miss_chunk.empty()) continue;
            scratch_dst.resize(miss_chunk.size() * row_bytes_);
            fetch_rows_internal(miss_chunk.data(), static_cast<int>(miss_chunk.size()), scratch_dst.data(), init_ref);
            warmed += miss_chunk.size();
        }
        stat_warmed_rows_.fetch_add(static_cast<uint64_t>(warmed), std::memory_order_relaxed);
        return warmed;
    }

    // Pre-warm common vocab unigrams `(tok, EOS, EOS)` (all 16 heads) + optional `(tok, prev)` bigrams (heads 0..7)
    // directly into the bounded CLOCK cache. If `hot_tokens == nullptr`, defaults to BPE frequency-ordered
    // IDs `[0 .. n_tokens-1]` (plus `params.eos`). Capped at `max_rows` (0 => min(262144, cache_capacity_rows / 4)).
    size_t warm_vocab_unigrams(
        const PleHashParams& params,
        const int32_t* hot_tokens = nullptr,
        size_t n_tokens = 256,
        const int32_t* hot_prev_tokens = nullptr,
        size_t n_prev = 0,
        bool use_euclid_mod = true,
        uint8_t initial_clock_ref = 2,
        size_t max_rows = 0,
        const std::atomic<bool>* cancel_flag = nullptr
    ) {
        if (!is_open_ || ram_resident_active_ || !params.valid || cache_capacity_rows_ == 0 || n_tokens == 0) return 0;
        const size_t row_cap = (max_rows > 0)
            ? std::min(max_rows, cache_capacity_rows_)
            : std::min<size_t>(262144ULL, std::max<size_t>(1024ULL, cache_capacity_rows_ / 4ULL));

        std::vector<int32_t> tok_buf;
        const int32_t* toks = hot_tokens;
        if (toks == nullptr) {
            tok_buf.reserve(n_tokens + 1);
            for (size_t i = 0; i < n_tokens; ++i) tok_buf.push_back(static_cast<int32_t>(i));
            tok_buf.push_back(params.eos);
            toks = tok_buf.data();
            n_tokens = tok_buf.size();
        }

        std::vector<int32_t> prev_buf;
        const int32_t* prevs = hot_prev_tokens;
        if (prevs == nullptr && n_prev > 0) {
            prev_buf.reserve(n_prev + 1);
            for (size_t i = 0; i < n_prev; ++i) prev_buf.push_back(static_cast<int32_t>(i));
            prev_buf.push_back(params.eos);
            prevs = prev_buf.data();
            n_prev = prev_buf.size();
        }

        std::vector<uint64_t> rids;
        rids.reserve(std::min<size_t>(row_cap, n_tokens * static_cast<size_t>(kPleNgramHeads) + n_tokens * n_prev * static_cast<size_t>(kPleNgramHeadsPerOrder)));

        uint64_t tmp16[kPleNgramHeads];
        const PleNgramHistory eos_hist = PleNgramHistory::start(params.eos);
        for (size_t i = 0; i < n_tokens && rids.size() < row_cap; ++i) {
            if (use_euclid_mod) {
                ple_ngram_row_ids_euclid(params, &toks[i], 1, eos_hist, tmp16);
            } else {
                ple_ngram_row_ids(params, &toks[i], 1, eos_hist, tmp16);
            }
            for (int h = 0; h < kPleNgramHeads && rids.size() < row_cap; ++h) {
                if (tmp16[h] < total_rows_) rids.push_back(tmp16[h]);
            }
        }
        // Bigram heads 0..7 depend ONLY on (tok, prev1), independent of prev2!
        for (size_t p = 0; p < n_prev && rids.size() < row_cap; ++p) {
            if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire)) break;
            const PleNgramHistory h_pair{prevs[p], params.eos};
            for (size_t i = 0; i < n_tokens && rids.size() < row_cap; ++i) {
                if (use_euclid_mod) {
                    ple_ngram_row_ids_euclid(params, &toks[i], 1, h_pair, tmp16);
                } else {
                    ple_ngram_row_ids(params, &toks[i], 1, h_pair, tmp16);
                }
                for (int h = 0; h < kPleNgramHeadsPerOrder && rids.size() < row_cap; ++h) {
                    if (tmp16[h] < total_rows_) rids.push_back(tmp16[h]);
                }
            }
        }

        return warm_top_rows(rids.data(), rids.size(), initial_clock_ref, cancel_flag);
    }

    // Asynchronous non-blocking background warmer (zero boot stall; safely cancelled in close())
    void start_background_warm_rows(std::vector<uint64_t> row_ids, uint8_t initial_clock_ref = 2) {
        stop_background_warm();
        if (!is_open_ || ram_resident_active_ || row_ids.empty() || cache_capacity_rows_ == 0) return;
        bg_warm_stop_.store(false, std::memory_order_release);
        bg_warm_active_.store(true, std::memory_order_release);
        bg_warm_thread_ = std::thread([this, ids = std::move(row_ids), initial_clock_ref]() {
#ifdef _WIN32
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
            try {
                warm_top_rows(ids.data(), ids.size(), initial_clock_ref, &bg_warm_stop_);
            } catch (...) {
                // Best-effort background warmup; never terminate process
            }
            bg_warm_active_.store(false, std::memory_order_release);
        });
    }

    void start_background_warm_vocab_unigrams(
        const PleHashParams& params,
        std::vector<int32_t> hot_tokens,
        std::vector<int32_t> hot_prev_tokens = {},
        bool use_euclid_mod = true,
        uint8_t initial_clock_ref = 2,
        size_t max_rows = 0
    ) {
        stop_background_warm();
        if (!is_open_ || ram_resident_active_ || !params.valid || cache_capacity_rows_ == 0) return;
        bg_warm_stop_.store(false, std::memory_order_release);
        bg_warm_active_.store(true, std::memory_order_release);
        bg_warm_thread_ = std::thread(
            [this, params, toks = std::move(hot_tokens), prevs = std::move(hot_prev_tokens),
             use_euclid_mod, initial_clock_ref, max_rows]() {
#ifdef _WIN32
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
                try {
                    const int32_t* tp = toks.empty() ? nullptr : toks.data();
                    const size_t nt = toks.empty() ? 256ULL : toks.size();
                    const int32_t* pp = prevs.empty() ? nullptr : prevs.data();
                    const size_t np = prevs.size();
                    warm_vocab_unigrams(params, tp, nt, pp, np, use_euclid_mod, initial_clock_ref, max_rows, &bg_warm_stop_);
                } catch (...) {
                    // Best-effort background warmup
                }
                bg_warm_active_.store(false, std::memory_order_release);
            });
    }

    void stop_background_warm() noexcept {
        bg_warm_stop_.store(true, std::memory_order_release);
        if (bg_warm_thread_.joinable()) {
            bg_warm_thread_.join();
        }
        bg_warm_active_.store(false, std::memory_order_release);
        bg_warm_stop_.store(false, std::memory_order_relaxed);
    }

    bool is_background_warming() const noexcept {
        return bg_warm_active_.load(std::memory_order_acquire);
    }

    uint64_t encode_table_row_id(size_t table_idx, uint64_t local_row) const {
        if (table_idx >= table_metas_.size() || local_row >= table_metas_[table_idx].num_rows) {
            throw std::out_of_range("DirectNvmePleStore::encode_table_row_id: out of range");
        }
        return table_metas_[table_idx].row_start + local_row;
    }

    void clear_cache() {
        if (!is_open_ || ram_resident_active_) return;
        for (auto& sp : shards_) {
            SpinLockGuard lk(sp->mu);
            if (use_keys32_) {
                std::fill(sp->ht_keys32.begin(), sp->ht_keys32.end(), kEmptyKey32);
                std::fill(sp->slot_keys32.begin(), sp->slot_keys32.end(), kEmptyKey32);
            } else {
                std::fill(sp->ht_keys.begin(), sp->ht_keys.end(), kEmptyKey);
                std::fill(sp->slot_keys.begin(), sp->slot_keys.end(), kEmptyKey);
            }
            std::fill(sp->ht_slots.begin(), sp->ht_slots.end(), kInvalidSlot);
            std::fill(sp->slot_ref.begin(), sp->slot_ref.end(), uint8_t{0});
            sp->used_slots = 0;
            sp->pinned_slots = 0;
            sp->clock_hand = 0;
        }
    }

    void reset_stats() {
        for (auto& sp : shards_) {
            SpinLockGuard lk(sp->mu);
            sp->hits = 0;
            sp->misses = 0;
            sp->evictions = 0;
        }
        reset_global_stats();
    }

    DirectNvmeCacheStats stats() const {
        DirectNvmeCacheStats st{};
        st.cache_capacity_rows = cache_capacity_rows_;
        st.cache_allocated_bytes = cache_allocated_bytes_;
        st.direct_io_active = direct_io_active_;
        st.io_queue_depth = io_qd_;
        st.io_submit_threads = io_submit_threads_;
        st.ram_resident_active = ram_resident_active_;
        st.ram_preload_ms = ram_preload_ms_;
        st.hot_tier_active = hot_tier_.enabled();
        st.hot_tier_rows   = hot_tier_.num_hot_rows();
        st.hot_tier_bytes  = hot_tier_.allocated_bytes();
        st.hot_tier_load_ms = hot_tier_.load_ms();
        st.hot_tier_hits   = stat_hot_tier_hits_.load(std::memory_order_relaxed);
        st.hot_tier_misses = stat_hot_tier_misses_.load(std::memory_order_relaxed);
        if (ram_resident_active_) {
            st.cache_hits = stat_ram_hits_.load(std::memory_order_relaxed);
            st.cache_misses = 0;
            st.evictions = 0;
            st.cache_used_rows = cache_capacity_rows_;
        } else {
            for (const auto& sp : shards_) {
                SpinLockGuard lk(sp->mu);
                st.cache_hits += sp->hits;
                st.cache_misses += sp->misses;
                st.evictions += sp->evictions;
                st.cache_used_rows += sp->used_slots;
                st.pinned_rows += sp->pinned_slots;
            }
            st.cache_hits += st.hot_tier_hits;
        }
        st.lookups = st.cache_hits + st.cache_misses;
        st.batch_dedup_saved = stat_dedup_saved_.load(std::memory_order_relaxed);
        st.unique_nvme_rows  = stat_unique_nvme_rows_.load(std::memory_order_relaxed);
        st.nvme_read_ops     = stat_nvme_read_ops_.load(std::memory_order_relaxed);
        st.nvme_bytes_read   = stat_nvme_bytes_read_.load(std::memory_order_relaxed);
        st.warmed_rows       = stat_warmed_rows_.load(std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(staging_mu_);
            st.pinned_staging_bytes = h_staging_cap_rows_ * row_bytes_ * 2ULL;
        }
        return st;
    }

    // Core synchronous batch row gather (thread-safe, deduped, coalesced, direct unbuffered NVMe).
    // `dst_pinned_or_host` must have room for `count * row_bytes()` bytes.
    void fetch_rows(const uint64_t* row_ids, int count, void* dst_pinned_or_host) {
        fetch_rows_internal(row_ids, count, dst_pinned_or_host, /*insert_init_ref=*/0u, /*skip_hot_tier=*/false);
    }

    // Cold-miss fallback gather skipping `hot_tier_` probe (prevents double-probing & double-counting
    // when an outer fast-path already checked `zipf_hot_tier()` and recorded hits/misses).
    void fetch_rows_skip_hot_tier(const uint64_t* row_ids, int count, void* dst_pinned_or_host) {
        fetch_rows_internal(row_ids, count, dst_pinned_or_host, /*insert_init_ref=*/0u, /*skip_hot_tier=*/true);
    }

private:
    void fetch_rows_internal(
        const uint64_t* row_ids,
        int count,
        void* dst_pinned_or_host,
        uint8_t insert_init_ref,
        bool skip_hot_tier = false
    ) {
        if (count <= 0) return;
        if (!is_open_) {
            throw std::logic_error("DirectNvmePleStore::fetch_rows: store is not open");
        }
        if (row_ids == nullptr || dst_pinned_or_host == nullptr) {
            throw std::invalid_argument("DirectNvmePleStore::fetch_rows: null pointer");
        }

        auto* dst_bytes = static_cast<uint8_t*>(dst_pinned_or_host);
        if (ram_resident_buf_ != nullptr) {
            fetch_rows_ram_resident(row_ids, count, dst_bytes);
            return;
        }
        const size_t rb = row_bytes_;

        constexpr int kSmallMissCap = 128;
        struct RawMiss {
            uint64_t rid;
            int32_t  dst_pos;
        };
        RawMiss small_misses[kSmallMissCap];
        int n_small_misses = 0;

        // Lazily acquired only if > 0 misses occur (zero pool locking on 100%-hit batches!)
        IoContext* io_ctx = nullptr;
        bool using_primary = false;
        std::unique_ptr<IoContext> pooled_ctx;
        struct IoCtxGuard {
            DirectNvmePleStore* self;
            IoContext*& ctx;
            bool& is_primary;
            std::unique_ptr<IoContext>& owned;
            ~IoCtxGuard() noexcept {
                if (is_primary) {
                    self->primary_in_use_.store(false, std::memory_order_release);
                    ctx = nullptr;
                    is_primary = false;
                } else if (owned) {
                    self->release_io_context(std::move(owned));
                    ctx = nullptr;
                }
            }
        } ctx_guard{this, io_ctx, using_primary, pooled_ctx};

        auto ensure_ctx_with_raw_misses = [&]() {
            if (!io_ctx) {
                bool expected = false;
                if (primary_ctx_ != nullptr &&
                    primary_in_use_.compare_exchange_strong(expected, true, std::memory_order_acquire, std::memory_order_relaxed)) {
                    io_ctx = primary_ctx_.get();
                    using_primary = true;
                } else {
                    pooled_ctx = acquire_io_context();
                    io_ctx = pooled_ctx.get();
                    using_primary = false;
                }
                io_ctx->scratch.raw_misses.clear();
                for (int k = 0; k < n_small_misses; ++k) {
                    io_ctx->scratch.raw_misses.push_back(
                        BatchScratch::RawMissItem{small_misses[k].rid, small_misses[k].dst_pos});
                }
            }
        };

        // Pass 1: Probe lock-free Zipf-Hot Tier (if attached and not skipped) then sharded CLOCK cache
        const bool has_hot   = (!skip_hot_tier) && hot_tier_.enabled();
        const bool has_cache = (cache_capacity_rows_ > 0);
        if (has_hot) {
            constexpr int kHotPre = 8;
            const int hpe = std::min(count, kHotPre);
            for (int i = 0; i < hpe; ++i) {
                hot_tier_.prefetch_bucket(row_ids[i]);
            }
            uint64_t hot_hits = 0;
            for (int i = 0; i < count; ++i) {
                if (i + kHotPre < count) {
                    hot_tier_.prefetch_bucket(row_ids[i + kHotPre]);
                }
                const uint64_t rid = row_ids[i];
                if (rid >= total_rows_) {
                    throw std::out_of_range("DirectNvmePleStore::fetch_rows: row_id out of bounds");
                }
                uint8_t* out_p = dst_bytes + static_cast<size_t>(i) * rb;
                if (hot_tier_.lookup_and_copy(rid, out_p)) {
                    ++hot_hits;
                    continue;
                }
                bool hit = false;
                if (has_cache) {
                    hit = lookup_and_copy(rid, out_p);
                }
                if (!hit) {
                    if (io_ctx) {
                        io_ctx->scratch.raw_misses.push_back(BatchScratch::RawMissItem{rid, static_cast<int32_t>(i)});
                    } else if (n_small_misses < kSmallMissCap) {
                        small_misses[n_small_misses++] = RawMiss{rid, static_cast<int32_t>(i)};
                    } else {
                        ensure_ctx_with_raw_misses();
                        io_ctx->scratch.raw_misses.push_back(BatchScratch::RawMissItem{rid, static_cast<int32_t>(i)});
                    }
                }
            }
            if (hot_hits > 0) stat_hot_tier_hits_.fetch_add(hot_hits, std::memory_order_relaxed);
            const uint64_t hot_misses = static_cast<uint64_t>(count) - hot_hits;
            if (hot_misses > 0) stat_hot_tier_misses_.fetch_add(hot_misses, std::memory_order_relaxed);
        } else {
            constexpr int kPre = 4;
            const int pe = std::min(count, kPre);
            for (int i = 0; i < pe; ++i) {
                prefetch_shard_bucket(row_ids[i]);
            }

            for (int i = 0; i < count; ++i) {
                if (i + kPre < count) {
                    prefetch_shard_bucket(row_ids[i + kPre]);
                }
                const uint64_t rid = row_ids[i];
                if (rid >= total_rows_) {
                    throw std::out_of_range("DirectNvmePleStore::fetch_rows: row_id out of bounds");
                }
                bool hit = false;
                if (has_cache) {
                    hit = lookup_and_copy(rid, dst_bytes + static_cast<size_t>(i) * rb);
                }
                if (!hit) {
                    if (io_ctx) {
                        io_ctx->scratch.raw_misses.push_back(BatchScratch::RawMissItem{rid, static_cast<int32_t>(i)});
                    } else if (n_small_misses < kSmallMissCap) {
                        small_misses[n_small_misses++] = RawMiss{rid, static_cast<int32_t>(i)};
                    } else {
                        ensure_ctx_with_raw_misses();
                        io_ctx->scratch.raw_misses.push_back(BatchScratch::RawMissItem{rid, static_cast<int32_t>(i)});
                    }
                }
            }
        }

        if (!io_ctx && n_small_misses == 0) {
            return; // 100% cache hit fast path!
        }

        // Pass 2: Deduplicate misses, sort by (file_idx, aligned_off), coalesce sectors, issue Direct NVMe I/O
        ensure_ctx_with_raw_misses();
        auto& sc = io_ctx->scratch;
        const size_t n_misses = sc.raw_misses.size();
        if (n_misses == 0) return;

        sc.prepare_dedup(n_misses * 2ULL);
        const uint32_t epoch = sc.next_epoch();
        const size_t dmask = sc.dedup_cap - 1ULL;

        sc.unique_misses.clear();
        sc.miss_refs.clear();
        sc.unique_misses.reserve(n_misses);
        sc.miss_refs.reserve(n_misses);

        uint64_t dedup_saved = 0;
        for (size_t m = 0; m < n_misses; ++m) {
            const uint64_t rid = sc.raw_misses[m].rid;
            const int32_t  pos = sc.raw_misses[m].dst_pos;

            size_t b = static_cast<size_t>(hash64(rid)) & dmask;
            int32_t uidx = -1;
            while (sc.dedup_epochs[b] == epoch) {
                if (sc.dedup_keys[b] == rid) {
                    uidx = sc.dedup_uidx[b];
                    break;
                }
                b = (b + 1ULL) & dmask;
            }

            if (uidx >= 0) {
                const int32_t ref_id = static_cast<int32_t>(sc.miss_refs.size());
                sc.miss_refs.push_back(BatchScratch::MissRef{pos, sc.unique_misses[static_cast<size_t>(uidx)].head_ref});
                sc.unique_misses[static_cast<size_t>(uidx)].head_ref = ref_id;
                dedup_saved++;
            } else {
                uint32_t fidx = 0;
                uint64_t byte_off = 0;
                resolve_row_location(rid, fidx, byte_off);
                const uint64_t a_off = byte_off & ~(kSectorSize - 1ULL);
                const uint64_t a_end = (byte_off + static_cast<uint64_t>(rb) + (kSectorSize - 1ULL)) & ~(kSectorSize - 1ULL);

                const int32_t new_uidx = static_cast<int32_t>(sc.unique_misses.size());
                const int32_t ref_id = static_cast<int32_t>(sc.miss_refs.size());
                sc.miss_refs.push_back(BatchScratch::MissRef{pos, -1});
                sc.unique_misses.push_back(BatchScratch::UniqueMiss{rid, fidx, byte_off, a_off, a_end, ref_id});

                sc.dedup_epochs[b] = epoch;
                sc.dedup_keys[b] = rid;
                sc.dedup_uidx[b] = new_uidx;
            }
        }

        const size_t n_unique = sc.unique_misses.size();
        sc.sorted_order.resize(n_unique);
        for (size_t i = 0; i < n_unique; ++i) sc.sorted_order[i] = static_cast<uint32_t>(i);
        if (n_unique > 1) {
            std::sort(sc.sorted_order.begin(), sc.sorted_order.end(), [&](uint32_t a, uint32_t b) {
                const auto& ua = sc.unique_misses[a];
                const auto& ub = sc.unique_misses[b];
                if (ua.file_idx != ub.file_idx) return ua.file_idx < ub.file_idx;
                return ua.aligned_off < ub.aligned_off;
            });
        }

        // Coalesce sorted unique misses into aligned NVMe reads <= slot_io_bytes_
        sc.reads.clear();
        const uint64_t max_span = static_cast<uint64_t>(slot_io_bytes_);
        const uint64_t max_gap  = static_cast<uint64_t>(coalesce_gap_bytes_);
        {
            size_t i = 0;
            while (i < n_unique) {
                const auto& first = sc.unique_misses[sc.sorted_order[i]];
                uint32_t fidx = first.file_idx;
                uint64_t r_beg = first.aligned_off;
                uint64_t r_end = first.aligned_end;
                size_t j = i + 1;
                while (j < n_unique) {
                    const auto& nxt = sc.unique_misses[sc.sorted_order[j]];
                    if (nxt.file_idx != fidx) break;
                    if (nxt.aligned_off > r_end + max_gap) break;
                    const uint64_t cand_end = std::max(r_end, nxt.aligned_end);
                    if (cand_end - r_beg > max_span) break;
                    r_end = cand_end;
                    ++j;
                }
                sc.reads.push_back(BatchScratch::CoalescedRead{
                    fidx, r_beg, static_cast<size_t>(r_end - r_beg), i, j - i
                });
                i = j;
            }
        }

        uint64_t bytes_read = 0;
        execute_coalesced_reads(*io_ctx, using_primary, dst_bytes, has_cache, insert_init_ref, bytes_read);

        if (dedup_saved > 0) {
            stat_dedup_saved_.fetch_add(dedup_saved, std::memory_order_relaxed);
        }
        stat_unique_nvme_rows_.fetch_add(static_cast<uint64_t>(n_unique), std::memory_order_relaxed);
        stat_nvme_read_ops_.fetch_add(static_cast<uint64_t>(sc.reads.size()), std::memory_order_relaxed);
        stat_nvme_bytes_read_.fetch_add(bytes_read, std::memory_order_relaxed);
    }

public:
    // Table-scoped synchronous convenience helper
    void fetch_table_rows(size_t table_idx, const uint64_t* local_row_ids, int count, void* dst_pinned_or_host) {
        if (count <= 0) return;
        if (table_idx >= table_metas_.size()) {
            throw std::out_of_range("DirectNvmePleStore::fetch_table_rows: table_idx out of range");
        }
        const auto& tm = table_metas_[table_idx];
        constexpr int kStackCap = 256;
        uint64_t stack_ids[kStackCap];
        std::vector<uint64_t> heap_ids;
        uint64_t* gids = stack_ids;
        if (count > kStackCap) {
            heap_ids.resize(static_cast<size_t>(count));
            gids = heap_ids.data();
        }
        for (int i = 0; i < count; ++i) {
            if (local_row_ids[i] >= tm.num_rows) {
                throw std::out_of_range("DirectNvmePleStore::fetch_table_rows: local_row_id out of range");
            }
            gids[i] = tm.row_start + local_row_ids[i];
        }
        fetch_rows(gids, count, dst_pinned_or_host);
    }

    // Pre-allocate or resize double-buffered pinned host staging buffers (`cudaHostAlloc`)
    void init_pinned_staging(size_t max_batch_rows) {
        if (!is_open_) {
            throw std::logic_error("DirectNvmePleStore::init_pinned_staging: store is not open");
        }
        if (max_batch_rows == 0) return;
        std::lock_guard<std::mutex> lk(staging_mu_);
        std::lock_guard<std::mutex> lk0(staging_slot_mu_[0]);
        std::lock_guard<std::mutex> lk1(staging_slot_mu_[1]);
        realloc_pinned_staging_locked(max_batch_rows);
    }

    void sync_pinned_staging() {
        std::lock_guard<std::mutex> lk(staging_mu_);
        std::lock_guard<std::mutex> lk0(staging_slot_mu_[0]);
        std::lock_guard<std::mutex> lk1(staging_slot_mu_[1]);
        for (int s = 0; s < 2; ++s) {
            if (h_staging_in_flight_[s] && h_staging_done_[s] != nullptr) {
                cudaEventSynchronize(h_staging_done_[s]);
                h_staging_in_flight_[s] = false;
            }
        }
    }

    size_t pinned_staging_capacity_rows() const {
        std::lock_guard<std::mutex> lk(staging_mu_);
        return h_staging_cap_rows_;
    }

    // Double-buffered async pinned H2D row fetch:
    //   1) Alternates between 2 pinned staging buffers (syncing ONLY the chosen buffer's prior DMA event)
    //   2) Gathers rows into pinned staging (cache hits + deduped Direct NVMe misses)
    //   3) Launches `cudaMemcpyAsync(d_dst, pinned_buf, count * row_bytes, H2D, stream)` + records completion event!
    void fetch_rows_async_h2d(
        const uint64_t* row_ids,
        int count,
        void* d_dst,
        cudaStream_t stream = nullptr
    ) {
        if (count <= 0) return;
        if (!is_open_) {
            throw std::logic_error("DirectNvmePleStore::fetch_rows_async_h2d: store is not open");
        }
        if (row_ids == nullptr || d_dst == nullptr) {
            throw std::invalid_argument("DirectNvmePleStore::fetch_rows_async_h2d: null pointer");
        }

        int slot = 0;
        std::unique_lock<std::mutex> slot_lk;
        {
            std::lock_guard<std::mutex> lk(staging_mu_);
            if (static_cast<size_t>(count) > h_staging_cap_rows_) {
                std::lock_guard<std::mutex> lk0(staging_slot_mu_[0]);
                std::lock_guard<std::mutex> lk1(staging_slot_mu_[1]);
                size_t next_cap = std::max<size_t>(256, h_staging_cap_rows_);
                while (next_cap < static_cast<size_t>(count)) next_cap <<= 1;
                realloc_pinned_staging_locked(next_cap);
            }
            slot = h_staging_cur_;
            h_staging_cur_ ^= 1;
            slot_lk = std::unique_lock<std::mutex>(staging_slot_mu_[slot]);
        }

        if (h_staging_in_flight_[slot]) {
            cudaError_t se = cudaEventSynchronize(h_staging_done_[slot]);
            h_staging_in_flight_[slot] = false;
            if (se != cudaSuccess) {
                throw std::runtime_error(
                    std::string("DirectNvmePleStore::fetch_rows_async_h2d: cudaEventSynchronize failed: ") +
                    cudaGetErrorString(se));
            }
        }

        fetch_rows(row_ids, count, h_staging_[slot]);

        const size_t bytes = static_cast<size_t>(count) * row_bytes_;
        cudaError_t ce = cudaMemcpyAsync(d_dst, h_staging_[slot], bytes, cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) {
            throw std::runtime_error(
                std::string("DirectNvmePleStore::fetch_rows_async_h2d: cudaMemcpyAsync failed: ") +
                cudaGetErrorString(ce));
        }
        cudaError_t ee = cudaEventRecord(h_staging_done_[slot], stream);
        if (ee != cudaSuccess) {
            throw std::runtime_error(
                std::string("DirectNvmePleStore::fetch_rows_async_h2d: cudaEventRecord failed: ") +
                cudaGetErrorString(ee));
        }
        h_staging_in_flight_[slot] = true;
    }

    void fetch_table_rows_async_h2d(
        size_t table_idx,
        const uint64_t* local_row_ids,
        int count,
        void* d_dst,
        cudaStream_t stream = nullptr
    ) {
        if (count <= 0) return;
        if (table_idx >= table_metas_.size()) {
            throw std::out_of_range("DirectNvmePleStore::fetch_table_rows_async_h2d: table_idx out of range");
        }
        const auto& tm = table_metas_[table_idx];
        constexpr int kStackCap = 256;
        uint64_t stack_ids[kStackCap];
        std::vector<uint64_t> heap_ids;
        uint64_t* gids = stack_ids;
        if (count > kStackCap) {
            heap_ids.resize(static_cast<size_t>(count));
            gids = heap_ids.data();
        }
        for (int i = 0; i < count; ++i) {
            if (local_row_ids[i] >= tm.num_rows) {
                throw std::out_of_range("DirectNvmePleStore::fetch_table_rows_async_h2d: local_row_id out of range");
            }
            gids[i] = tm.row_start + local_row_ids[i];
        }
        fetch_rows_async_h2d(gids, count, d_dst, stream);
    }

private:
    struct FileMeta {
        std::string path;
#ifdef _WIN32
        std::wstring wpath;
#endif
        uint64_t file_size = 0;
    };

    struct TableMeta {
        uint32_t file_idx    = 0;
        uint64_t base_offset = 0;
        uint64_t row_start   = 0;
        uint64_t num_rows    = 0;
    };

    struct CacheSpinLock {
        std::atomic_flag flag = ATOMIC_FLAG_INIT;
        inline void lock() noexcept {
            while (flag.test_and_set(std::memory_order_acquire)) {
                OPTC_CPU_PAUSE();
            }
        }
        inline void unlock() noexcept {
            flag.clear(std::memory_order_release);
        }
    };

    struct SpinLockGuard {
        CacheSpinLock& lk;
        explicit SpinLockGuard(CacheSpinLock& m) noexcept : lk(m) { lk.lock(); }
        ~SpinLockGuard() noexcept { lk.unlock(); }
        SpinLockGuard(const SpinLockGuard&) = delete;
        SpinLockGuard& operator=(const SpinLockGuard&) = delete;
    };

    struct alignas(64) CacheShard {
        mutable CacheSpinLock mu;
        uint8_t*              slab       = nullptr; // slice of global data_slab_
        size_t                cap_slots        = 0;
        size_t                used_slots       = 0;
        size_t                pinned_slots     = 0;
        size_t                max_pinned_slots = 0;
        size_t                clock_hand       = 0;
        size_t                ht_mask    = 0;
        std::vector<uint64_t> ht_keys;
        std::vector<uint32_t> ht_keys32;
        std::vector<uint32_t> ht_slots;
        std::vector<uint64_t> slot_keys;
        std::vector<uint32_t> slot_keys32;
        std::vector<uint8_t>  slot_ref;
        uint64_t              hits      = 0;
        uint64_t              misses    = 0;
        uint64_t              evictions = 0;
    };

    struct BatchScratch {
        struct RawMissItem {
            uint64_t rid;
            int32_t  dst_pos;
        };
        struct MissRef {
            int32_t dst_pos;
            int32_t next_same;
        };
        struct UniqueMiss {
            uint64_t rid;
            uint32_t file_idx;
            uint64_t byte_off;
            uint64_t aligned_off;
            uint64_t aligned_end;
            int32_t  head_ref;
        };
        struct CoalescedRead {
            uint32_t file_idx;
            uint64_t aligned_off;
            size_t   aligned_len;
            size_t   first_sorted;
            size_t   num_rows;
        };

        std::vector<RawMissItem>   raw_misses;
        std::vector<MissRef>       miss_refs;
        std::vector<UniqueMiss>    unique_misses;
        std::vector<uint32_t>      sorted_order;
        std::vector<CoalescedRead> reads;

        size_t                dedup_cap   = 0;
        uint32_t              dedup_epoch = 0;
        std::vector<uint32_t> dedup_epochs;
        std::vector<uint64_t> dedup_keys;
        std::vector<int32_t>  dedup_uidx;

        void prepare_dedup(size_t min_cap) {
            size_t cap = std::max<size_t>(256, dedup_cap);
            while (cap < min_cap) cap <<= 1;
            if (cap == dedup_cap && !dedup_epochs.empty()) return;
            dedup_cap = cap;
            dedup_epochs.assign(cap, 0u);
            dedup_keys.assign(cap, 0ULL);
            dedup_uidx.assign(cap, -1);
            dedup_epoch = 1u;
        }

        uint32_t next_epoch() {
            uint32_t e = ++dedup_epoch;
            if (e == 0u) {
                std::fill(dedup_epochs.begin(), dedup_epochs.end(), 0u);
                dedup_epoch = 1u;
                e = 1u;
            }
            return e;
        }
    };

    struct IoSlot {
#ifdef _WIN32
        OVERLAPPED ov{}; // MUST be first member for IOCP pointer recovery!
#endif
        uint8_t* buf      = nullptr;
        size_t   read_idx = 0;
        size_t   slot_id  = 0;
    };

    struct IoLane {
        std::vector<IoSlot> slots;
#ifdef _WIN32
        std::vector<HANDLE>           handles;
        HANDLE                        iocp = nullptr;
        std::vector<OVERLAPPED_ENTRY> completions;
        bool                          skip_iocp_on_success = false;
#else
        std::vector<int> fds;
#endif
        void close_handles() noexcept {
#ifdef _WIN32
            if (iocp != nullptr) {
                CloseHandle(iocp);
                iocp = nullptr;
            }
            for (HANDLE& h : handles) {
                if (h != INVALID_HANDLE_VALUE) {
                    CloseHandle(h);
                    h = INVALID_HANDLE_VALUE;
                }
            }
            handles.clear();
#else
            for (int& fd : fds) {
                if (fd >= 0) {
                    ::close(fd);
                    fd = -1;
                }
            }
            fds.clear();
#endif
        }
        ~IoLane() noexcept { close_handles(); }
    };

    struct IoContext {
        bool                               direct_io = false;
        uint8_t*                           io_mem    = nullptr;
        size_t                             io_bytes  = 0;
        std::vector<std::unique_ptr<IoLane>> lanes;
        BatchScratch                       scratch;

        ~IoContext() noexcept {
            lanes.clear();
            if (io_mem != nullptr) {
                aligned_free_4k(io_mem);
                io_mem = nullptr;
            }
        }
    };

    static inline size_t align_up_sector(size_t v) noexcept {
        return (v + static_cast<size_t>(kSectorSize) - 1ULL) & ~(static_cast<size_t>(kSectorSize) - 1ULL);
    }

    static inline size_t next_pow2(size_t v) noexcept {
        size_t p = 1;
        while (p < v) p <<= 1;
        return p;
    }

    static inline void* aligned_alloc_4k(size_t bytes) noexcept {
        if (bytes == 0) return nullptr;
#ifdef _WIN32
        return _aligned_malloc(bytes, static_cast<size_t>(kSectorSize));
#else
        void* p = nullptr;
        if (posix_memalign(&p, static_cast<size_t>(kSectorSize), bytes) != 0) return nullptr;
        return p;
#endif
    }

    static inline void aligned_free_4k(void* p) noexcept {
        if (!p) return;
#ifdef _WIN32
        _aligned_free(p);
#else
        std::free(p);
#endif
    }

#ifdef _WIN32
    static inline std::wstring utf8_to_wide(const std::string& s) {
        if (s.empty()) return std::wstring();
        int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
        if (n <= 0) {
            n = MultiByteToWideChar(CP_ACP, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
            if (n <= 0) {
                throw std::runtime_error("DirectNvmePleStore: failed to convert path to wide string");
            }
            std::wstring ws(static_cast<size_t>(n), L'\0');
            MultiByteToWideChar(CP_ACP, 0, s.data(), static_cast<int>(s.size()), ws.data(), n);
            return ws;
        }
        std::wstring ws(static_cast<size_t>(n), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), ws.data(), n);
        return ws;
    }
#endif

    void reset_global_stats() noexcept {
        stat_dedup_saved_.store(0, std::memory_order_relaxed);
        stat_unique_nvme_rows_.store(0, std::memory_order_relaxed);
        stat_nvme_read_ops_.store(0, std::memory_order_relaxed);
        stat_nvme_bytes_read_.store(0, std::memory_order_relaxed);
        stat_warmed_rows_.store(0, std::memory_order_relaxed);
        stat_ram_hits_.store(0, std::memory_order_relaxed);
        stat_hot_tier_hits_.store(0, std::memory_order_relaxed);
        stat_hot_tier_misses_.store(0, std::memory_order_relaxed);
    }

    // Wave F2: Lock-free, zero-hash flat-RAM row fetch (100% RAM hits: ~0.7 us T=1 / ~3.9 us B-1=7!)
    void fetch_rows_ram_resident(const uint64_t* row_ids, int count, uint8_t* dst) const {
        const uint8_t* base = ram_resident_buf_;
        const size_t rb = row_bytes_;
        const uint64_t tr = total_rows_;
        constexpr int kPre = 8;
        const int pe = (count < kPre) ? count : kPre;

        if (rb == static_cast<size_t>(kOpNg3RowBytes)) {
            constexpr size_t kNg3 = static_cast<size_t>(kOpNg3RowBytes);
            for (int i = 0; i < pe; ++i) {
                const uint64_t rid = row_ids[i];
                if (rid < tr) {
                    const uint8_t* p = base + rid * kNg3;
                    OPTC_PREFETCH(p);
                    OPTC_PREFETCH(p + (kNg3 - 1ULL));
                }
            }
            for (int i = 0; i < count; ++i) {
                if (i + kPre < count) {
                    const uint64_t nrid = row_ids[i + kPre];
                    if (nrid < tr) {
                        const uint8_t* pn = base + nrid * kNg3;
                        OPTC_PREFETCH(pn);
                        OPTC_PREFETCH(pn + (kNg3 - 1ULL));
                    }
                }
                const uint64_t rid = row_ids[i];
                if (rid >= tr) {
                    throw std::out_of_range("DirectNvmePleStore::fetch_rows: row_id out of bounds");
                }
                std::memcpy(dst + static_cast<size_t>(i) * kNg3, base + rid * kNg3, kNg3);
            }
        } else {
            const size_t second_line = (rb > 64ULL) ? 64ULL : (rb - 1ULL);
            for (int i = 0; i < pe; ++i) {
                const uint64_t rid = row_ids[i];
                if (rid < tr) {
                    const uint8_t* p = base + rid * static_cast<uint64_t>(rb);
                    OPTC_PREFETCH(p);
                    if (rb > 1ULL) OPTC_PREFETCH(p + second_line);
                }
            }
            for (int i = 0; i < count; ++i) {
                if (i + kPre < count) {
                    const uint64_t nrid = row_ids[i + kPre];
                    if (nrid < tr) {
                        const uint8_t* pn = base + nrid * static_cast<uint64_t>(rb);
                        OPTC_PREFETCH(pn);
                        if (rb > 1ULL) OPTC_PREFETCH(pn + second_line);
                    }
                }
                const uint64_t rid = row_ids[i];
                if (rid >= tr) {
                    throw std::out_of_range("DirectNvmePleStore::fetch_rows: row_id out of bounds");
                }
                std::memcpy(
                    dst + static_cast<size_t>(i) * rb,
                    base + rid * static_cast<uint64_t>(rb),
                    rb);
            }
        }
        stat_ram_hits_.fetch_add(static_cast<uint64_t>(count), std::memory_order_relaxed);
    }

    // Wave F2: Multi-threaded unbuffered IOCP sequential preload of the full table into flat host RAM.
    // Zero OS page-cache bloat on Windows (FILE_FLAG_NO_BUFFERING + VirtualAlloc -> ~6.4 GB/s on SN850!).
    void preload_ram_resident(size_t total_data_bytes) {
        const auto t0 = std::chrono::steady_clock::now();

        // 1) Probe backing file sizes & Direct-I/O capability without populating OS page cache
        bool all_direct = cfg_.use_direct_io;
        for (size_t i = 0; i < unique_files_.size(); ++i) {
#ifdef _WIN32
            const DWORD dflags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN;
            const DWORD fflags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN;
            HANDLE h = INVALID_HANDLE_VALUE;
            if (cfg_.use_direct_io) {
                h = CreateFileW(unique_files_[i].wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                nullptr, OPEN_EXISTING, dflags, nullptr);
            }
            if (h == INVALID_HANDLE_VALUE && !cfg_.strict_direct_io) {
                all_direct = false;
                h = CreateFileW(unique_files_[i].wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                nullptr, OPEN_EXISTING, fflags, nullptr);
            }
            if (h == INVALID_HANDLE_VALUE) {
                throw std::runtime_error("DirectNvmePleStore::preload_ram_resident: CreateFileW failed for '" +
                                         unique_files_[i].path + "' (err=" + std::to_string(GetLastError()) + ")");
            }
            LARGE_INTEGER fsz{};
            if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart < 0) {
                CloseHandle(h);
                throw std::runtime_error("DirectNvmePleStore::preload_ram_resident: GetFileSizeEx failed for '" +
                                         unique_files_[i].path + "'");
            }
            unique_files_[i].file_size = static_cast<uint64_t>(fsz.QuadPart);
            CloseHandle(h);
#else
            int fd = -1;
#ifdef O_DIRECT
            if (cfg_.use_direct_io) fd = ::open(unique_files_[i].path.c_str(), O_RDONLY | O_DIRECT);
#endif
            if (fd < 0 && !cfg_.strict_direct_io) {
                all_direct = false;
                fd = ::open(unique_files_[i].path.c_str(), O_RDONLY);
            }
            if (fd < 0) {
                throw std::runtime_error("DirectNvmePleStore::preload_ram_resident: open failed for '" +
                                         unique_files_[i].path + "' (errno=" + std::to_string(errno) + ")");
            }
            struct stat st{};
            if (::fstat(fd, &st) != 0 || st.st_size < 0) {
                ::close(fd);
                throw std::runtime_error("DirectNvmePleStore::preload_ram_resident: fstat failed for '" +
                                         unique_files_[i].path + "'");
            }
            unique_files_[i].file_size = static_cast<uint64_t>(st.st_size);
            ::close(fd);
#endif
        }
        direct_io_active_ = all_direct;

        for (size_t i = 0; i < table_metas_.size(); ++i) {
            const auto& tm = table_metas_[i];
            const uint64_t fsz = unique_files_[tm.file_idx].file_size;
            const uint64_t need = tm.base_offset + tm.num_rows * static_cast<uint64_t>(row_bytes_);
            if (need > fsz) {
                throw std::runtime_error(
                    "DirectNvmePleStore::preload_ram_resident: table " + std::to_string(i) +
                    " exceeds file size (need=" + std::to_string(need) + " file_size=" + std::to_string(fsz) + ")");
            }
        }

        const unsigned hw = std::thread::hardware_concurrency();
        const size_t req_t = cfg_.ram_preload_threads ? cfg_.ram_preload_threads : 8ULL;
        const size_t n_threads = std::max<size_t>(1ULL, std::min<size_t>(req_t, std::min<size_t>(16ULL, hw ? static_cast<size_t>(hw) : 8ULL)));
        constexpr size_t kChunkBytes = 4ULL << 20; // 4 MiB aligned sequential chunks

        if (table_metas_.size() == 1) {
            // Zero-copy single-table DMA directly into flat VirtualAlloc buffer!
            const auto& tm = table_metas_[0];
            const uint64_t aligned_start = tm.base_offset & ~(kSectorSize - 1ULL);
            const uint64_t lead_pad      = tm.base_offset - aligned_start;
            const size_t   alloc_bytes   = align_up_sector(static_cast<size_t>(lead_pad) + total_data_bytes);

#ifdef _WIN32
            void* raw_mem = VirtualAlloc(nullptr, alloc_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
            void* raw_mem = aligned_alloc_4k(alloc_bytes);
#endif
            if (!raw_mem) {
                throw std::runtime_error(
                    "DirectNvmePleStore::preload_ram_resident: failed to allocate " +
                    std::to_string(alloc_bytes >> 20) + " MiB flat host RAM");
            }
            ram_resident_raw_         = static_cast<uint8_t*>(raw_mem);
            ram_resident_buf_         = ram_resident_raw_ + lead_pad;
            ram_resident_alloc_bytes_ = alloc_bytes;

            const size_t n_chunks = (alloc_bytes + kChunkBytes - 1ULL) / kChunkBytes;
            const size_t active_t = std::min<size_t>(n_threads, std::max<size_t>(1ULL, n_chunks));
            std::atomic<size_t> next_chunk{0};
            std::atomic<bool>   had_err{false};
            std::mutex          err_mu;
            std::exception_ptr  first_ex = nullptr;

            const uint64_t data_end_file = tm.base_offset + static_cast<uint64_t>(total_data_bytes);
            const auto& fm = unique_files_[tm.file_idx];

            auto worker_fn = [&]() {
                try {
#ifdef _WIN32
                    const DWORD flags = all_direct
                        ? (FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN)
                        : (FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN);
                    HANDLE h = CreateFileW(
                        fm.wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                        nullptr, OPEN_EXISTING, flags, nullptr);
                    if (h == INVALID_HANDLE_VALUE) {
                        throw std::runtime_error("preload_ram_resident: CreateFileW failed (err=" + std::to_string(GetLastError()) + ")");
                    }
                    SetFileCompletionNotificationModes(h, FILE_SKIP_SET_EVENT_ON_HANDLE);
                    HANDLE iocp = CreateIoCompletionPort(h, nullptr, 1, 0);
                    if (!iocp) {
                        CloseHandle(h);
                        throw std::runtime_error("preload_ram_resident: CreateIoCompletionPort failed");
                    }

                    constexpr size_t kQd = 4;
                    struct SeqSlot { OVERLAPPED ov{}; uint64_t need = 0; };
                    SeqSlot slots[kQd];
                    size_t in_flight = 0;
                    std::string lane_err;

                    auto submit_chunk = [&](size_t s) -> bool {
                        if (had_err.load(std::memory_order_acquire)) return false;
                        const size_t ci = next_chunk.fetch_add(1, std::memory_order_relaxed);
                        if (ci >= n_chunks) return false;
                        const uint64_t rel  = static_cast<uint64_t>(ci) * static_cast<uint64_t>(kChunkBytes);
                        const size_t   take = static_cast<size_t>(std::min<uint64_t>(kChunkBytes, static_cast<uint64_t>(alloc_bytes) - rel));
                        const uint64_t foff = aligned_start + rel;
                        const uint64_t vend = std::min<uint64_t>(foff + static_cast<uint64_t>(take), data_end_file);
                        slots[s].need = (vend > foff) ? (vend - foff) : 0ULL;
                        std::memset(&slots[s].ov, 0, sizeof(OVERLAPPED));
                        slots[s].ov.Offset     = static_cast<DWORD>(foff & 0xFFFFFFFFULL);
                        slots[s].ov.OffsetHigh = static_cast<DWORD>(foff >> 32);
                        DWORD sync_got = 0;
                        BOOL ok = ReadFile(h, ram_resident_raw_ + rel, static_cast<DWORD>(take), &sync_got, &slots[s].ov);
                        if (!ok && GetLastError() != ERROR_IO_PENDING) {
                            lane_err = "preload_ram_resident: ReadFile failed (err=" + std::to_string(GetLastError()) + ")";
                            had_err.store(true, std::memory_order_release);
                            return false;
                        }
                        in_flight++;
                        return true;
                    };

                    for (size_t s = 0; s < kQd; ++s) {
                        if (!submit_chunk(s)) break;
                    }
                    OVERLAPPED_ENTRY ents[kQd];
                    while (in_flight > 0) {
                        ULONG removed = 0;
                        if (!GetQueuedCompletionStatusEx(iocp, ents, static_cast<ULONG>(kQd), &removed, INFINITE, FALSE) || removed == 0) {
                            if (lane_err.empty()) lane_err = "preload_ram_resident: GetQueuedCompletionStatusEx failed";
                            had_err.store(true, std::memory_order_release);
                            CancelIoEx(h, nullptr);
                            break;
                        }
                        in_flight -= static_cast<size_t>(removed);
                        for (ULONG c = 0; c < removed; ++c) {
                            auto* sl = reinterpret_cast<SeqSlot*>(ents[c].lpOverlapped);
                            const size_t s = static_cast<size_t>(sl - slots);
                            const uint32_t ntstatus = static_cast<uint32_t>(ents[c].Internal);
                            if (ntstatus != 0u && ntstatus != 0xC0000011u) {
                                if (lane_err.empty()) lane_err = "preload_ram_resident: IOCP NTSTATUS=" + std::to_string(ntstatus);
                                had_err.store(true, std::memory_order_release);
                            } else if (static_cast<uint64_t>(ents[c].dwNumberOfBytesTransferred) < sl->need) {
                                if (lane_err.empty()) lane_err = "preload_ram_resident: short IOCP read";
                                had_err.store(true, std::memory_order_release);
                            } else {
                                submit_chunk(s);
                            }
                        }
                    }
                    CloseHandle(iocp);
                    CloseHandle(h);
                    if (!lane_err.empty()) throw std::runtime_error(lane_err);
#else
                    int fd = -1;
#ifdef O_DIRECT
                    if (all_direct) fd = ::open(fm.path.c_str(), O_RDONLY | O_DIRECT);
#endif
                    if (fd < 0) fd = ::open(fm.path.c_str(), O_RDONLY);
                    if (fd < 0) throw std::runtime_error("preload_ram_resident: open failed");
                    for (;;) {
                        if (had_err.load(std::memory_order_acquire)) break;
                        const size_t ci = next_chunk.fetch_add(1, std::memory_order_relaxed);
                        if (ci >= n_chunks) break;
                        const uint64_t rel  = static_cast<uint64_t>(ci) * static_cast<uint64_t>(kChunkBytes);
                        const size_t   take = static_cast<size_t>(std::min<uint64_t>(kChunkBytes, static_cast<uint64_t>(alloc_bytes) - rel));
                        const uint64_t foff = aligned_start + rel;
                        const uint64_t vend = std::min<uint64_t>(foff + static_cast<uint64_t>(take), data_end_file);
                        const size_t   need = (vend > foff) ? static_cast<size_t>(vend - foff) : 0ULL;
                        size_t got_tot = 0;
                        while (got_tot < take) {
                            ssize_t n = ::pread(fd, ram_resident_raw_ + rel + got_tot, take - got_tot, static_cast<off_t>(foff + got_tot));
                            if (n < 0) {
                                if (errno == EINTR) continue;
                                ::close(fd);
                                throw std::runtime_error("preload_ram_resident: pread failed");
                            }
                            if (n == 0) break;
                            got_tot += static_cast<size_t>(n);
                        }
                        if (got_tot < need) {
                            ::close(fd);
                            throw std::runtime_error("preload_ram_resident: short pread");
                        }
                    }
                    ::close(fd);
#endif
                } catch (...) {
                    had_err.store(true, std::memory_order_release);
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_ex) first_ex = std::current_exception();
                }
            };

            if (active_t <= 1) {
                worker_fn();
            } else {
                std::vector<std::thread> ths;
                ths.reserve(active_t);
                for (size_t t = 0; t < active_t; ++t) ths.emplace_back(worker_fn);
                for (auto& th : ths) th.join();
            }
            if (first_ex) std::rethrow_exception(first_ex);
        } else {
            // Multi-table preload into contiguous flat RAM array via 4 MiB aligned staging buffers
            const size_t alloc_bytes = align_up_sector(total_data_bytes);
#ifdef _WIN32
            void* raw_mem = VirtualAlloc(nullptr, alloc_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
            void* raw_mem = aligned_alloc_4k(alloc_bytes);
#endif
            if (!raw_mem) {
                throw std::runtime_error("DirectNvmePleStore::preload_ram_resident: failed to allocate multi-table flat RAM");
            }
            ram_resident_raw_         = static_cast<uint8_t*>(raw_mem);
            ram_resident_buf_         = ram_resident_raw_;
            ram_resident_alloc_bytes_ = alloc_bytes;

            const size_t active_t = std::min<size_t>(n_threads, table_metas_.size());
            std::atomic<size_t> next_tbl{0};
            std::mutex err_mu;
            std::exception_ptr first_ex = nullptr;

            auto mt_worker = [&]() {
                uint8_t* stage = static_cast<uint8_t*>(aligned_alloc_4k(kChunkBytes));
                if (!stage) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_ex) first_ex = std::make_exception_ptr(std::runtime_error("preload_ram_resident: stage alloc failed"));
                    return;
                }
                try {
                    for (;;) {
                        const size_t ti = next_tbl.fetch_add(1, std::memory_order_relaxed);
                        if (ti >= table_metas_.size()) break;
                        const auto& tm = table_metas_[ti];
                        const auto& fm = unique_files_[tm.file_idx];
                        const uint64_t seg_bytes = tm.num_rows * static_cast<uint64_t>(row_bytes_);
                        uint8_t* dst = ram_resident_buf_ + tm.row_start * static_cast<uint64_t>(row_bytes_);
#ifdef _WIN32
                        const DWORD flags = all_direct
                            ? (FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN)
                            : (FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN);
                        HANDLE h = CreateFileW(fm.wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                               nullptr, OPEN_EXISTING, flags, nullptr);
                        if (h == INVALID_HANDLE_VALUE) {
                            throw std::runtime_error("preload_ram_resident: CreateFileW failed");
                        }
                        uint64_t done = 0;
                        while (done < seg_bytes) {
                            const uint64_t cur_off  = tm.base_offset + done;
                            const uint64_t a_off    = cur_off & ~(kSectorSize - 1ULL);
                            const uint64_t lead     = cur_off - a_off;
                            const size_t   want_raw = static_cast<size_t>(std::min<uint64_t>(
                                static_cast<uint64_t>(kChunkBytes) - lead, seg_bytes - done));
                            const size_t   a_len    = align_up_sector(static_cast<size_t>(lead) + want_raw);
                            LARGE_INTEGER li{};
                            li.QuadPart = static_cast<LONGLONG>(a_off);
                            if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) {
                                CloseHandle(h);
                                throw std::runtime_error("preload_ram_resident: SetFilePointerEx failed");
                            }
                            DWORD got = 0;
                            if (!ReadFile(h, stage, static_cast<DWORD>(a_len), &got, nullptr) ||
                                static_cast<uint64_t>(got) < lead + want_raw) {
                                CloseHandle(h);
                                throw std::runtime_error("preload_ram_resident: ReadFile short read");
                            }
                            std::memcpy(dst + done, stage + lead, want_raw);
                            done += want_raw;
                        }
                        CloseHandle(h);
#else
                        int fd = ::open(fm.path.c_str(), O_RDONLY);
                        if (fd < 0) throw std::runtime_error("preload_ram_resident: open failed");
                        uint64_t done = 0;
                        while (done < seg_bytes) {
                            const size_t take = static_cast<size_t>(std::min<uint64_t>(kChunkBytes, seg_bytes - done));
                            ssize_t n = ::pread(fd, dst + done, take, static_cast<off_t>(tm.base_offset + done));
                            if (n <= 0) {
                                if (n < 0 && errno == EINTR) continue;
                                ::close(fd);
                                throw std::runtime_error("preload_ram_resident: pread failed");
                            }
                            done += static_cast<uint64_t>(n);
                        }
                        ::close(fd);
#endif
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_ex) first_ex = std::current_exception();
                }
                aligned_free_4k(stage);
            };

            if (active_t <= 1) {
                mt_worker();
            } else {
                std::vector<std::thread> ths;
                ths.reserve(active_t);
                for (size_t t = 0; t < active_t; ++t) ths.emplace_back(mt_worker);
                for (auto& th : ths) th.join();
            }
            if (first_ex) std::rethrow_exception(first_ex);
        }

        const auto t1 = std::chrono::steady_clock::now();
        ram_preload_ms_        = std::chrono::duration<double, std::milli>(t1 - t0).count();
        ram_resident_active_   = true;
        cache_capacity_rows_   = static_cast<size_t>(total_rows_);
        cache_allocated_bytes_ = ram_resident_alloc_bytes_;
        stat_nvme_bytes_read_.fetch_add(static_cast<uint64_t>(total_data_bytes), std::memory_order_relaxed);
    }

    size_t ht_cap_for(size_t slots_per_shard) const noexcept {
        if (slots_per_shard == 0) return 0;
        // 32-bit keys pack 16 keys per 64B cache line -> 75% max load; 64-bit keys -> 65% max load
        const size_t min_buckets = use_keys32_
            ? ((slots_per_shard * 4ULL + 2ULL) / 3ULL)
            : ((slots_per_shard * 20ULL + 12ULL) / 13ULL);
        return next_pow2(std::max<size_t>(2, min_buckets));
    }

    size_t shard_bytes_for(size_t slots_per_shard) const noexcept {
        if (slots_per_shard == 0) return 0;
        const size_t ht_cap = ht_cap_for(slots_per_shard);
        const size_t key_sz = use_keys32_ ? sizeof(uint32_t) : sizeof(uint64_t);
        const size_t data_b = align_up_sector(slots_per_shard * row_bytes_);
        const size_t meta_b = slots_per_shard * (key_sz + sizeof(uint8_t))
                            + ht_cap * (key_sz + sizeof(uint32_t));
        return data_b + meta_b;
    }

    void init_cache_shards(size_t cache_budget, size_t primary_io_bytes) {
        size_t req_shards = 1;
        while ((req_shards << 1) <= std::max<size_t>(1, cfg_.num_shards)) req_shards <<= 1;

        const size_t min_one_shard = shard_bytes_for(1);
        size_t n_shards = req_shards;
        while (n_shards > 1 && n_shards * min_one_shard > cache_budget) {
            n_shards >>= 1;
        }

        size_t slots_per_shard = 0;
        if (cache_budget >= min_one_shard) {
            size_t lo = 1;
            size_t hi = cache_budget / (n_shards * std::max<size_t>(1, row_bytes_));
            if (hi < 1) hi = 1;
            while (lo < hi) {
                const size_t mid = lo + ((hi - lo + 1ULL) >> 1);
                if (n_shards * shard_bytes_for(mid) <= cache_budget) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            slots_per_shard = (n_shards * shard_bytes_for(lo) <= cache_budget) ? lo : 0;
        }

        shards_.clear();
        shards_.reserve(n_shards);
        shard_mask_ = n_shards - 1ULL;
        shard_bits_ = 0;
        for (size_t s = n_shards; s > 1; s >>= 1) shard_bits_++;

        const size_t per_shard_slab = (slots_per_shard > 0) ? align_up_sector(slots_per_shard * row_bytes_) : 0;
        data_slab_bytes_ = per_shard_slab * n_shards;
        if (data_slab_bytes_ > 0) {
            data_slab_ = static_cast<uint8_t*>(aligned_alloc_4k(data_slab_bytes_));
            if (data_slab_ == nullptr) {
                throw std::runtime_error("DirectNvmePleStore: failed to allocate aligned cache data slab");
            }
        }

        size_t meta_total = 0;
        const size_t ht_cap = (slots_per_shard > 0) ? ht_cap_for(slots_per_shard) : 0;
        const size_t key_sz = use_keys32_ ? sizeof(uint32_t) : sizeof(uint64_t);
        for (size_t s = 0; s < n_shards; ++s) {
            auto sp = std::make_unique<CacheShard>();
            sp->slab = (per_shard_slab > 0) ? (data_slab_ + s * per_shard_slab) : nullptr;
            sp->cap_slots = slots_per_shard;
            sp->used_slots = 0;
            sp->pinned_slots = 0;
            sp->max_pinned_slots = slots_per_shard / 4ULL; // Strictly <=25% pinned so >=75% stays evictable!
            sp->clock_hand = 0;
            if (slots_per_shard > 0) {
                sp->ht_mask = ht_cap - 1ULL;
                if (use_keys32_) {
                    sp->ht_keys32.assign(ht_cap, kEmptyKey32);
                    sp->slot_keys32.assign(slots_per_shard, kEmptyKey32);
                } else {
                    sp->ht_keys.assign(ht_cap, kEmptyKey);
                    sp->slot_keys.assign(slots_per_shard, kEmptyKey);
                }
                sp->ht_slots.assign(ht_cap, kInvalidSlot);
                sp->slot_ref.assign(slots_per_shard, 0u);
                meta_total += slots_per_shard * (key_sz + sizeof(uint8_t))
                            + ht_cap * (key_sz + sizeof(uint32_t));
            }
            shards_.push_back(std::move(sp));
        }

        cache_capacity_rows_ = slots_per_shard * n_shards;
        cache_allocated_bytes_ = data_slab_bytes_ + meta_total + primary_io_bytes;
    }

    inline void prefetch_shard_bucket(uint64_t rid) const noexcept {
        if (shards_.empty() || cache_capacity_rows_ == 0) return;
        const uint64_t h = hash64(rid);
        const auto& sp = shards_[static_cast<size_t>(h & shard_mask_)];
        const size_t b = static_cast<size_t>((h >> shard_bits_) & sp->ht_mask);
        if (use_keys32_) {
            OPTC_PREFETCH(&sp->ht_keys32[b]);
        } else {
            OPTC_PREFETCH(&sp->ht_keys[b]);
        }
        OPTC_PREFETCH(&sp->ht_slots[b]);
    }

    inline bool contains_row_and_bump(uint64_t rid, uint8_t min_ref) noexcept {
        if (cache_capacity_rows_ == 0) return false;
        const uint64_t h = hash64(rid);
        auto& sp = *shards_[static_cast<size_t>(h & shard_mask_)];
        const size_t mask = sp.ht_mask;
        size_t b = static_cast<size_t>((h >> shard_bits_) & mask);
        SpinLockGuard lk(sp.mu);
        if (use_keys32_) {
            const uint32_t k32 = static_cast<uint32_t>(rid);
            while (sp.ht_keys32[b] != kEmptyKey32) {
                if (sp.ht_keys32[b] == k32) {
                    const uint32_t slot = sp.ht_slots[b];
                    if (min_ref == kPinnedClockRef) {
                        if (sp.slot_ref[slot] != kPinnedClockRef) {
                            if (sp.pinned_slots < sp.max_pinned_slots) {
                                sp.slot_ref[slot] = kPinnedClockRef;
                                sp.pinned_slots++;
                            } else if (sp.slot_ref[slot] < kMaxClockRef) {
                                sp.slot_ref[slot] = kMaxClockRef;
                            }
                        }
                    } else if (sp.slot_ref[slot] < min_ref) {
                        sp.slot_ref[slot] = std::min<uint8_t>(min_ref, kMaxClockRef);
                    }
                    return true;
                }
                b = (b + 1ULL) & mask;
            }
        } else {
            while (sp.ht_keys[b] != kEmptyKey) {
                if (sp.ht_keys[b] == rid) {
                    const uint32_t slot = sp.ht_slots[b];
                    if (min_ref == kPinnedClockRef) {
                        if (sp.slot_ref[slot] != kPinnedClockRef) {
                            if (sp.pinned_slots < sp.max_pinned_slots) {
                                sp.slot_ref[slot] = kPinnedClockRef;
                                sp.pinned_slots++;
                            } else if (sp.slot_ref[slot] < kMaxClockRef) {
                                sp.slot_ref[slot] = kMaxClockRef;
                            }
                        }
                    } else if (sp.slot_ref[slot] < min_ref) {
                        sp.slot_ref[slot] = std::min<uint8_t>(min_ref, kMaxClockRef);
                    }
                    return true;
                }
                b = (b + 1ULL) & mask;
            }
        }
        return false;
    }

    inline bool lookup_and_copy(uint64_t rid, uint8_t* dst) noexcept {
        const uint64_t h = hash64(rid);
        auto& sp = *shards_[static_cast<size_t>(h & shard_mask_)];
        const size_t mask = sp.ht_mask;
        size_t b = static_cast<size_t>((h >> shard_bits_) & mask);

        SpinLockGuard lk(sp.mu);
        if (use_keys32_) {
            const uint32_t k32 = static_cast<uint32_t>(rid);
            while (sp.ht_keys32[b] != kEmptyKey32) {
                if (sp.ht_keys32[b] == k32) {
                    const uint32_t slot = sp.ht_slots[b];
                    if (sp.slot_ref[slot] < kMaxClockRef) {
                        sp.slot_ref[slot]++;
                    }
                    std::memcpy(dst, sp.slab + static_cast<size_t>(slot) * row_bytes_, row_bytes_);
                    sp.hits++;
                    return true;
                }
                b = (b + 1ULL) & mask;
            }
        } else {
            while (sp.ht_keys[b] != kEmptyKey) {
                if (sp.ht_keys[b] == rid) {
                    const uint32_t slot = sp.ht_slots[b];
                    if (sp.slot_ref[slot] < kMaxClockRef) {
                        sp.slot_ref[slot]++;
                    }
                    std::memcpy(dst, sp.slab + static_cast<size_t>(slot) * row_bytes_, row_bytes_);
                    sp.hits++;
                    return true;
                }
                b = (b + 1ULL) & mask;
            }
        }
        sp.misses++;
        return false;
    }

    inline void ht_erase_backward_shift(CacheShard& sp, size_t idx) const noexcept {
        const size_t mask = sp.ht_mask;
        size_t cur = idx;
        size_t nxt = (cur + 1ULL) & mask;
        if (use_keys32_) {
            while (sp.ht_keys32[nxt] != kEmptyKey32) {
                const size_t home = static_cast<size_t>((hash64(static_cast<uint64_t>(sp.ht_keys32[nxt])) >> shard_bits_) & mask);
                if (((cur - home) & mask) < ((nxt - home) & mask)) {
                    sp.ht_keys32[cur] = sp.ht_keys32[nxt];
                    sp.ht_slots[cur] = sp.ht_slots[nxt];
                    cur = nxt;
                }
                nxt = (nxt + 1ULL) & mask;
            }
            sp.ht_keys32[cur] = kEmptyKey32;
            sp.ht_slots[cur] = kInvalidSlot;
        } else {
            while (sp.ht_keys[nxt] != kEmptyKey) {
                const size_t home = static_cast<size_t>((hash64(sp.ht_keys[nxt]) >> shard_bits_) & mask);
                if (((cur - home) & mask) < ((nxt - home) & mask)) {
                    sp.ht_keys[cur] = sp.ht_keys[nxt];
                    sp.ht_slots[cur] = sp.ht_slots[nxt];
                    cur = nxt;
                }
                nxt = (nxt + 1ULL) & mask;
            }
            sp.ht_keys[cur] = kEmptyKey;
            sp.ht_slots[cur] = kInvalidSlot;
        }
    }

    inline void insert_row_clock(uint64_t rid, const uint8_t* src, uint8_t init_ref = 0u) noexcept {
        if (cache_capacity_rows_ == 0) return;
        const uint64_t h = hash64(rid);
        auto& sp = *shards_[static_cast<size_t>(h & shard_mask_)];
        if (sp.cap_slots == 0) return;
        const size_t mask = sp.ht_mask;

        SpinLockGuard lk(sp.mu);

        // Check if already inserted concurrently by another thread
        size_t b = static_cast<size_t>((h >> shard_bits_) & mask);
        if (use_keys32_) {
            const uint32_t k32 = static_cast<uint32_t>(rid);
            while (sp.ht_keys32[b] != kEmptyKey32) {
                if (sp.ht_keys32[b] == k32) {
                    const uint32_t slot = sp.ht_slots[b];
                    if (init_ref == kPinnedClockRef) {
                        if (sp.slot_ref[slot] != kPinnedClockRef) {
                            if (sp.pinned_slots < sp.max_pinned_slots) {
                                sp.slot_ref[slot] = kPinnedClockRef;
                                sp.pinned_slots++;
                            } else if (sp.slot_ref[slot] < kMaxClockRef) {
                                sp.slot_ref[slot] = kMaxClockRef;
                            }
                        }
                    } else if (sp.slot_ref[slot] < kMaxClockRef) {
                        const uint8_t clamped_init = std::min<uint8_t>(init_ref, kMaxClockRef);
                        sp.slot_ref[slot] = std::max<uint8_t>(static_cast<uint8_t>(sp.slot_ref[slot] + 1u), clamped_init);
                        if (sp.slot_ref[slot] > kMaxClockRef) sp.slot_ref[slot] = kMaxClockRef;
                    }
                    return;
                }
                b = (b + 1ULL) & mask;
            }
        } else {
            while (sp.ht_keys[b] != kEmptyKey) {
                if (sp.ht_keys[b] == rid) {
                    const uint32_t slot = sp.ht_slots[b];
                    if (init_ref == kPinnedClockRef) {
                        if (sp.slot_ref[slot] != kPinnedClockRef) {
                            if (sp.pinned_slots < sp.max_pinned_slots) {
                                sp.slot_ref[slot] = kPinnedClockRef;
                                sp.pinned_slots++;
                            } else if (sp.slot_ref[slot] < kMaxClockRef) {
                                sp.slot_ref[slot] = kMaxClockRef;
                            }
                        }
                    } else if (sp.slot_ref[slot] < kMaxClockRef) {
                        const uint8_t clamped_init = std::min<uint8_t>(init_ref, kMaxClockRef);
                        sp.slot_ref[slot] = std::max<uint8_t>(static_cast<uint8_t>(sp.slot_ref[slot] + 1u), clamped_init);
                        if (sp.slot_ref[slot] > kMaxClockRef) sp.slot_ref[slot] = kMaxClockRef;
                    }
                    return;
                }
                b = (b + 1ULL) & mask;
            }
        }

        // Claim a slot: fill empty prefix first, then 2-bit CLOCK-Sweep eviction
        uint32_t target_slot = 0;
        if (sp.used_slots < sp.cap_slots) {
            target_slot = static_cast<uint32_t>(sp.used_slots++);
        } else {
            size_t hand = sp.clock_hand;
            for (;;) {
                const uint8_t r = sp.slot_ref[hand];
                if (r == 0u) {
                    target_slot = static_cast<uint32_t>(hand);
                    sp.clock_hand = (hand + 1ULL == sp.cap_slots) ? 0ULL : (hand + 1ULL);
                    break;
                }
                if (r != kPinnedClockRef) {
                    sp.slot_ref[hand] = static_cast<uint8_t>(r - 1u);
                }
                hand = (hand + 1ULL == sp.cap_slots) ? 0ULL : (hand + 1ULL);
            }
            // Erase victim key from open-addressing hash table via tombstone-free backward-shift
            if (use_keys32_) {
                const uint32_t vic_key32 = sp.slot_keys32[target_slot];
                if (vic_key32 != kEmptyKey32) {
                    size_t vb = static_cast<size_t>((hash64(static_cast<uint64_t>(vic_key32)) >> shard_bits_) & mask);
                    while (sp.ht_keys32[vb] != kEmptyKey32) {
                        if (sp.ht_keys32[vb] == vic_key32) {
                            ht_erase_backward_shift(sp, vb);
                            break;
                        }
                        vb = (vb + 1ULL) & mask;
                    }
                    sp.evictions++;
                }
            } else {
                const uint64_t vic_key = sp.slot_keys[target_slot];
                if (vic_key != kEmptyKey) {
                    size_t vb = static_cast<size_t>((hash64(vic_key) >> shard_bits_) & mask);
                    while (sp.ht_keys[vb] != kEmptyKey) {
                        if (sp.ht_keys[vb] == vic_key) {
                            ht_erase_backward_shift(sp, vb);
                            break;
                        }
                        vb = (vb + 1ULL) & mask;
                    }
                    sp.evictions++;
                }
            }
        }

        // Copy payload into slab and install hash entry with probation ref (0 for misses, >=1 for prewarm, 0xFF for pinned)
        std::memcpy(sp.slab + static_cast<size_t>(target_slot) * row_bytes_, src, row_bytes_);
        if (init_ref == kPinnedClockRef && sp.pinned_slots < sp.max_pinned_slots) {
            sp.slot_ref[target_slot] = kPinnedClockRef;
            sp.pinned_slots++;
        } else {
            sp.slot_ref[target_slot] = std::min<uint8_t>(init_ref, kMaxClockRef);
        }

        // Re-locate insertion bucket (backward-shift may have shifted entries)
        size_t ib = static_cast<size_t>((h >> shard_bits_) & mask);
        if (use_keys32_) {
            const uint32_t k32 = static_cast<uint32_t>(rid);
            sp.slot_keys32[target_slot] = k32;
            while (sp.ht_keys32[ib] != kEmptyKey32) {
                ib = (ib + 1ULL) & mask;
            }
            sp.ht_keys32[ib] = k32;
            sp.ht_slots[ib] = target_slot;
        } else {
            sp.slot_keys[target_slot] = rid;
            while (sp.ht_keys[ib] != kEmptyKey) {
                ib = (ib + 1ULL) & mask;
            }
            sp.ht_keys[ib] = rid;
            sp.ht_slots[ib] = target_slot;
        }
    }

    inline void resolve_row_location(uint64_t rid, uint32_t& out_file_idx, uint64_t& out_byte_off) const noexcept {
        if (table_metas_.size() == 1) {
            out_file_idx = table_metas_[0].file_idx;
            out_byte_off = table_metas_[0].base_offset + rid * static_cast<uint64_t>(row_bytes_);
            return;
        }
        if (uniform_table_rows_ > 0) {
            const size_t tidx = static_cast<size_t>(rid / uniform_table_rows_);
            const uint64_t local = rid - static_cast<uint64_t>(tidx) * uniform_table_rows_;
            out_file_idx = table_metas_[tidx].file_idx;
            out_byte_off = table_metas_[tidx].base_offset + local * static_cast<uint64_t>(row_bytes_);
            return;
        }
        auto it = std::upper_bound(table_row_ends_.begin(), table_row_ends_.end(), rid);
        const size_t tidx = static_cast<size_t>(it - table_row_ends_.begin());
        const auto& tm = table_metas_[tidx];
        out_file_idx = tm.file_idx;
        out_byte_off = tm.base_offset + (rid - tm.row_start) * static_cast<uint64_t>(row_bytes_);
    }

    std::unique_ptr<IoContext> create_io_context(size_t n_lanes = 1) {
        const size_t lanes_cnt = std::max<size_t>(1, std::min<size_t>(n_lanes, io_qd_));
        auto ctx = std::make_unique<IoContext>();
        ctx->io_bytes = io_qd_ * slot_io_bytes_;
        ctx->io_mem = static_cast<uint8_t*>(aligned_alloc_4k(ctx->io_bytes));
        if (!ctx->io_mem) {
            throw std::runtime_error("DirectNvmePleStore: failed to allocate 4 KiB-aligned I/O buffers");
        }
        ctx->lanes.reserve(lanes_cnt);

        bool all_direct = cfg_.use_direct_io;
        size_t slot_cursor = 0;
        for (size_t l = 0; l < lanes_cnt; ++l) {
            const size_t lane_slots = (io_qd_ / lanes_cnt) + ((l < (io_qd_ % lanes_cnt)) ? 1ULL : 0ULL);
            auto lane = std::make_unique<IoLane>();
            lane->slots.resize(lane_slots);
            for (size_t s = 0; s < lane_slots; ++s) {
                lane->slots[s].buf = ctx->io_mem + (slot_cursor + s) * slot_io_bytes_;
                lane->slots[s].slot_id = s;
            }
            slot_cursor += lane_slots;

#ifdef _WIN32
            lane->handles.assign(unique_files_.size(), INVALID_HANDLE_VALUE);
            lane->completions.resize(lane_slots);
            const DWORD direct_flags =
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
            const DWORD fallback_flags =
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;

            for (size_t i = 0; i < unique_files_.size(); ++i) {
                HANDLE h = INVALID_HANDLE_VALUE;
                if (cfg_.use_direct_io) {
                    h = CreateFileW(
                        unique_files_[i].wpath.c_str(),
                        GENERIC_READ,
                        FILE_SHARE_READ | FILE_SHARE_WRITE,
                        nullptr,
                        OPEN_EXISTING,
                        direct_flags,
                        nullptr);
                }
                if (h == INVALID_HANDLE_VALUE && !cfg_.strict_direct_io) {
                    all_direct = false;
                    h = CreateFileW(
                        unique_files_[i].wpath.c_str(),
                        GENERIC_READ,
                        FILE_SHARE_READ | FILE_SHARE_WRITE,
                        nullptr,
                        OPEN_EXISTING,
                        fallback_flags,
                        nullptr);
                }
                if (h == INVALID_HANDLE_VALUE) {
                    const DWORD err = GetLastError();
                    throw std::runtime_error(
                        "DirectNvmePleStore: CreateFileW failed for '" + unique_files_[i].path +
                        "' (err=" + std::to_string(err) + ")");
                }
                // Skip legacy handle event + skip IOCP enqueue on synchronous completion when supported
                const BOOL skip_both = SetFileCompletionNotificationModes(
                    h, FILE_SKIP_SET_EVENT_ON_HANDLE | FILE_SKIP_COMPLETION_PORT_ON_SUCCESS);
                if (!skip_both) {
                    lane->skip_iocp_on_success = false;
                    SetFileCompletionNotificationModes(h, FILE_SKIP_SET_EVENT_ON_HANDLE);
                } else if (i == 0) {
                    lane->skip_iocp_on_success = true;
                }
                if (l == 0) {
                    LARGE_INTEGER fsz{};
                    if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart < 0) {
                        CloseHandle(h);
                        throw std::runtime_error("DirectNvmePleStore: GetFileSizeEx failed for '" + unique_files_[i].path + "'");
                    }
                    if (unique_files_[i].file_size == 0) {
                        unique_files_[i].file_size = static_cast<uint64_t>(fsz.QuadPart);
                    }
                }
                lane->handles[i] = h;
            }

            lane->iocp = CreateIoCompletionPort(lane->handles[0], nullptr, 1, 0);
            if (!lane->iocp) {
                const DWORD err = GetLastError();
                throw std::runtime_error("DirectNvmePleStore: CreateIoCompletionPort failed (err=" + std::to_string(err) + ")");
            }
            for (size_t i = 1; i < lane->handles.size(); ++i) {
                if (!CreateIoCompletionPort(lane->handles[i], lane->iocp, static_cast<ULONG_PTR>(i + 1), 0)) {
                    const DWORD err = GetLastError();
                    throw std::runtime_error("DirectNvmePleStore: CreateIoCompletionPort attach failed (err=" + std::to_string(err) + ")");
                }
            }
#else
            lane->fds.assign(unique_files_.size(), -1);
            for (size_t i = 0; i < unique_files_.size(); ++i) {
                int fd = -1;
#ifdef O_DIRECT
                if (cfg_.use_direct_io) {
                    fd = ::open(unique_files_[i].path.c_str(), O_RDONLY | O_DIRECT);
                }
#endif
                if (fd < 0 && !cfg_.strict_direct_io) {
                    all_direct = false;
                    fd = ::open(unique_files_[i].path.c_str(), O_RDONLY);
                }
                if (fd < 0) {
                    throw std::runtime_error(
                        "DirectNvmePleStore: open failed for '" + unique_files_[i].path +
                        "' (errno=" + std::to_string(errno) + ")");
                }
                if (l == 0) {
                    struct stat st{};
                    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
                        ::close(fd);
                        throw std::runtime_error("DirectNvmePleStore: fstat failed for '" + unique_files_[i].path + "'");
                    }
                    if (unique_files_[i].file_size == 0) {
                        unique_files_[i].file_size = static_cast<uint64_t>(st.st_size);
                    }
                }
                lane->fds[i] = fd;
            }
#endif
            ctx->lanes.push_back(std::move(lane));
        }
        ctx->direct_io = all_direct;
        return ctx;
    }

    std::unique_ptr<IoContext> acquire_io_context() {
        {
            std::lock_guard<std::mutex> lk(io_pool_mu_);
            if (!io_pool_.empty()) {
                auto ctx = std::move(io_pool_.back());
                io_pool_.pop_back();
                return ctx;
            }
        }
        auto ctx = create_io_context(/*n_lanes=*/1);
        {
            std::lock_guard<std::mutex> lk(io_pool_mu_);
            io_ctx_count_++;
        }
        return ctx;
    }

    void release_io_context(std::unique_ptr<IoContext> ctx) noexcept {
        if (!ctx) return;
        std::lock_guard<std::mutex> lk(io_pool_mu_);
        io_pool_.push_back(std::move(ctx));
    }

    void scatter_completed_read(
        const BatchScratch& sc,
        size_t read_idx,
        const uint8_t* buf,
        size_t got_bytes,
        uint8_t* dst_bytes,
        bool has_cache,
        uint8_t insert_init_ref
    ) {
        const auto& rd = sc.reads[read_idx];
        const size_t rb = row_bytes_;
        for (size_t k = 0; k < rd.num_rows; ++k) {
            const auto& um = sc.unique_misses[sc.sorted_order[rd.first_sorted + k]];
            const uint64_t rel = um.byte_off - rd.aligned_off;
            if (rel + static_cast<uint64_t>(rb) > static_cast<uint64_t>(got_bytes)) {
                throw std::runtime_error(
                    "DirectNvmePleStore: short NVMe read for row " + std::to_string(um.rid) +
                    " (got=" + std::to_string(got_bytes) +
                    " need=" + std::to_string(rel + rb) + ")");
            }
            const uint8_t* src_row = buf + rel;
            if (has_cache) {
                insert_row_clock(um.rid, src_row, insert_init_ref);
            }
            for (int32_t r = um.head_ref; r >= 0; r = sc.miss_refs[static_cast<size_t>(r)].next_same) {
                const size_t pos = static_cast<size_t>(sc.miss_refs[static_cast<size_t>(r)].dst_pos);
                std::memcpy(dst_bytes + pos * rb, src_row, rb);
            }
        }
    }

    // Execute coalesced reads `[beg_read, end_read)` on a single dedicated IoLane (handle + IOCP + aligned slots).
    // Thread-safe across disjoint read ranges: each lane submits, reaps IOCP, scatters, and updates CLOCK in parallel!
    void execute_lane_reads(
        IoLane& lane,
        const BatchScratch& sc,
        size_t beg_read,
        size_t end_read,
        uint8_t* dst_bytes,
        bool has_cache,
        uint8_t insert_init_ref,
        uint64_t& out_bytes_read
    ) {
        out_bytes_read = 0;
        if (beg_read >= end_read) return;
        const size_t n_reads = end_read - beg_read;

#ifdef _WIN32
        static_assert(offsetof(IoSlot, ov) == 0, "IoSlot::ov must be at offset 0");
        const size_t max_qd = std::min(lane.slots.size(), n_reads);
        size_t next_submit = beg_read;
        size_t in_flight = 0;
        std::string first_err;

        enum class SubmitRes : uint8_t { PENDING = 0, SYNC_DONE = 1, FAILED = 2 };
        auto submit_slot = [&](size_t slot_id, size_t ridx) -> SubmitRes {
            IoSlot& sl = lane.slots[slot_id];
            const auto& rd = sc.reads[ridx];
            sl.read_idx = ridx;
            std::memset(&sl.ov, 0, sizeof(OVERLAPPED));
            sl.ov.Offset     = static_cast<DWORD>(rd.aligned_off & 0xFFFFFFFFULL);
            sl.ov.OffsetHigh = static_cast<DWORD>(rd.aligned_off >> 32);

            DWORD sync_got = 0;
            BOOL ok = ReadFile(
                lane.handles[rd.file_idx],
                sl.buf,
                static_cast<DWORD>(rd.aligned_len),
                &sync_got,
                &sl.ov);
            if (ok) {
                if (lane.skip_iocp_on_success) {
                    out_bytes_read += static_cast<uint64_t>(sync_got);
                    try {
                        scatter_completed_read(sc, ridx, sl.buf, static_cast<size_t>(sync_got), dst_bytes, has_cache, insert_init_ref);
                    } catch (const std::exception& ex) {
                        if (first_err.empty()) first_err = ex.what();
                        return SubmitRes::FAILED;
                    }
                    return SubmitRes::SYNC_DONE;
                }
                in_flight++;
                return SubmitRes::PENDING;
            }
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                if (first_err.empty()) {
                    first_err = "DirectNvmePleStore: overlapped ReadFile failed (err=" + std::to_string(err) + ")";
                }
                return SubmitRes::FAILED;
            }
            in_flight++;
            return SubmitRes::PENDING;
        };

        auto cancel_and_drain = [&]() noexcept {
            for (HANDLE h : lane.handles) {
                if (h != INVALID_HANDLE_VALUE) CancelIoEx(h, nullptr);
            }
            while (in_flight > 0) {
                ULONG removed = 0;
                BOOL ok = GetQueuedCompletionStatusEx(
                    lane.iocp,
                    lane.completions.data(),
                    static_cast<ULONG>(std::min(in_flight, lane.completions.size())),
                    &removed,
                    INFINITE,
                    FALSE);
                if (!ok || removed == 0) break;
                in_flight -= static_cast<size_t>(removed);
            }
        };

        for (size_t s = 0; s < max_qd && next_submit < end_read; ++s) {
            while (next_submit < end_read) {
                const SubmitRes sr = submit_slot(s, next_submit++);
                if (sr == SubmitRes::PENDING) break;
                if (sr == SubmitRes::FAILED) {
                    cancel_and_drain();
                    throw std::runtime_error(first_err);
                }
            }
        }

        while (in_flight > 0) {
            ULONG removed = 0;
            BOOL ok = GetQueuedCompletionStatusEx(
                lane.iocp,
                lane.completions.data(),
                static_cast<ULONG>(std::min(in_flight, lane.completions.size())),
                &removed,
                INFINITE,
                FALSE);
            if (!ok || removed == 0) {
                const DWORD err = GetLastError();
                cancel_and_drain();
                throw std::runtime_error(
                    "DirectNvmePleStore: GetQueuedCompletionStatusEx failed (err=" + std::to_string(err) + ")");
            }
            in_flight -= static_cast<size_t>(removed);

            for (ULONG c = 0; c < removed; ++c) {
                const auto& ent = lane.completions[c];
                auto* sl = reinterpret_cast<IoSlot*>(ent.lpOverlapped);
                const uint32_t ntstatus = static_cast<uint32_t>(ent.Internal);
                if (ntstatus != 0u && ntstatus != 0xC0000011u) {
                    if (first_err.empty()) {
                        first_err = "DirectNvmePleStore: IOCP read completion error (NTSTATUS=" + std::to_string(ntstatus) + ")";
                    }
                    continue;
                }
                const size_t got = static_cast<size_t>(ent.dwNumberOfBytesTransferred);
                out_bytes_read += static_cast<uint64_t>(got);

                if (first_err.empty()) {
                    try {
                        scatter_completed_read(sc, sl->read_idx, sl->buf, got, dst_bytes, has_cache, insert_init_ref);
                    } catch (const std::exception& ex) {
                        first_err = ex.what();
                    }
                }

                while (first_err.empty() && next_submit < end_read) {
                    const SubmitRes sr = submit_slot(sl->slot_id, next_submit++);
                    if (sr == SubmitRes::PENDING) break;
                    if (sr == SubmitRes::FAILED) break;
                }
            }

            if (!first_err.empty() && in_flight > 0) {
                cancel_and_drain();
                break;
            }
        }

        if (!first_err.empty()) {
            throw std::runtime_error(first_err);
        }
#else
        uint8_t* buf = lane.slots[0].buf;
        for (size_t r = beg_read; r < end_read; ++r) {
            const auto& rd = sc.reads[r];
            const int fd = lane.fds[rd.file_idx];
            size_t total_got = 0;
            while (total_got < rd.aligned_len) {
                ssize_t n = ::pread(
                    fd,
                    buf + total_got,
                    rd.aligned_len - total_got,
                    static_cast<off_t>(rd.aligned_off + total_got));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    throw std::runtime_error("DirectNvmePleStore: pread failed (errno=" + std::to_string(errno) + ")");
                }
                if (n == 0) break;
                total_got += static_cast<size_t>(n);
            }
            out_bytes_read += static_cast<uint64_t>(total_got);
            scatter_completed_read(sc, r, buf, total_got, dst_bytes, has_cache, insert_init_ref);
        }
#endif
    }

    // Persistent spin-then-park parallel NVMe submit/IOCP worker loop (Dekker protocol: < 1 us hot wake, 0% idle CPU)
    void io_worker_loop(size_t wid) noexcept {
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif
        uint64_t my_epoch = 0;
        const auto spin_dur = std::chrono::microseconds(io_spin_us_);
        for (;;) {
            uint64_t cur = io_job_.epoch.load(std::memory_order_acquire);
            if (cur == my_epoch) {
                if (io_job_.stop.load(std::memory_order_acquire)) return;
                bool woke = false;
                if (io_spin_us_ > 0) {
                    const auto t_spin0 = std::chrono::steady_clock::now();
                    for (;;) {
                        for (int k = 0; k < 256; ++k) {
                            OPTC_CPU_PAUSE();
                            cur = io_job_.epoch.load(std::memory_order_acquire);
                            if (cur != my_epoch || io_job_.stop.load(std::memory_order_acquire)) {
                                woke = true;
                                break;
                            }
                        }
                        if (woke) break;
                        if ((std::chrono::steady_clock::now() - t_spin0) >= spin_dur) break;
                    }
                }
                if (!woke) {
                    std::unique_lock<std::mutex> lk(io_worker_mu_);
                    io_sync_.sleeping.fetch_add(1, std::memory_order_seq_cst);
                    io_worker_cv_.wait(lk, [&]() {
                        return io_job_.stop.load(std::memory_order_seq_cst) ||
                               io_job_.epoch.load(std::memory_order_seq_cst) != my_epoch;
                    });
                    io_sync_.sleeping.fetch_sub(1, std::memory_order_relaxed);
                    cur = io_job_.epoch.load(std::memory_order_acquire);
                }
            }
            if (io_job_.stop.load(std::memory_order_acquire)) return;
            if (cur == my_epoch) continue;
            my_epoch = cur;

            const size_t active = io_job_.active_lanes;
            uint64_t lane_bytes = 0;
            if (wid < active) {
                const size_t n_reads = io_job_.ctx->scratch.reads.size();
                const size_t beg = (n_reads * wid) / active;
                const size_t end = (n_reads * (wid + 1)) / active;
                try {
                    execute_lane_reads(
                        *io_job_.ctx->lanes[wid],
                        io_job_.ctx->scratch,
                        beg, end,
                        io_job_.dst_bytes,
                        io_job_.has_cache,
                        io_job_.insert_init_ref,
                        lane_bytes);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(io_worker_mu_);
                    if (!io_worker_ex_) io_worker_ex_ = std::current_exception();
                    io_sync_.has_exception.store(true, std::memory_order_release);
                }
            }
            io_job_.lane_bytes[wid] = lane_bytes;
            io_sync_.remaining.fetch_sub(1, std::memory_order_release);
        }
    }

    void ensure_io_workers() {
        if (io_workers_started_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(io_worker_mu_);
        if (io_workers_started_.load(std::memory_order_relaxed)) return;
        const size_t nt = (primary_ctx_ != nullptr) ? primary_ctx_->lanes.size() : 1ULL;
        if (nt <= 1) {
            io_workers_started_.store(true, std::memory_order_release);
            return;
        }
        io_job_.stop.store(false, std::memory_order_relaxed);
        io_job_.epoch.store(0, std::memory_order_relaxed);
        io_sync_.remaining.store(0, std::memory_order_relaxed);
        io_sync_.sleeping.store(0, std::memory_order_relaxed);
        io_sync_.has_exception.store(false, std::memory_order_relaxed);
        io_worker_ex_ = nullptr;
        io_workers_.reserve(nt - 1);
        for (size_t wid = 1; wid < nt; ++wid) {
            io_workers_.emplace_back([this, wid]() { io_worker_loop(wid); });
        }
        io_workers_started_.store(true, std::memory_order_release);
    }

    void stop_io_workers() noexcept {
        {
            std::lock_guard<std::mutex> lk(io_worker_mu_);
            if (io_workers_.empty()) {
                io_workers_started_.store(false, std::memory_order_relaxed);
                return;
            }
            io_job_.stop.store(true, std::memory_order_seq_cst);
        }
        io_worker_cv_.notify_all();
        for (auto& th : io_workers_) {
            if (th.joinable()) th.join();
        }
        io_workers_.clear();
        io_job_.stop.store(false, std::memory_order_relaxed);
        io_job_.epoch.store(0, std::memory_order_relaxed);
        io_sync_.remaining.store(0, std::memory_order_relaxed);
        io_sync_.sleeping.store(0, std::memory_order_relaxed);
        io_sync_.has_exception.store(false, std::memory_order_relaxed);
        io_worker_ex_ = nullptr;
        io_workers_started_.store(false, std::memory_order_relaxed);
    }

    void execute_coalesced_reads(
        IoContext& ctx,
        bool using_primary,
        uint8_t* dst_bytes,
        bool has_cache,
        uint8_t insert_init_ref,
        uint64_t& out_bytes_read
    ) {
        const auto& sc = ctx.scratch;
        const size_t n_reads = sc.reads.size();
        out_bytes_read = 0;
        if (n_reads == 0) return;

        const size_t n_lanes = ctx.lanes.size();
        if (!using_primary || n_lanes <= 1 || n_reads < io_min_parallel_reads_) {
            execute_lane_reads(*ctx.lanes[0], sc, 0, n_reads, dst_bytes, has_cache, insert_init_ref, out_bytes_read);
            return;
        }

        ensure_io_workers();
        const size_t active_lanes = std::min<size_t>(n_lanes, std::max<size_t>(1ULL, n_reads / 2ULL));
        if (active_lanes <= 1) {
            execute_lane_reads(*ctx.lanes[0], sc, 0, n_reads, dst_bytes, has_cache, insert_init_ref, out_bytes_read);
            return;
        }

        // Dispatch lanes 1..n_lanes-1 via lock-free Dekker epoch wake (workers >= active_lanes return instantly)
        io_job_.ctx             = &ctx;
        io_job_.dst_bytes       = dst_bytes;
        io_job_.has_cache       = has_cache;
        io_job_.insert_init_ref = insert_init_ref;
        io_job_.active_lanes    = active_lanes;
        for (size_t l = 0; l < n_lanes; ++l) io_job_.lane_bytes[l] = 0;
        io_sync_.has_exception.store(false, std::memory_order_relaxed);
        io_sync_.remaining.store(n_lanes - 1, std::memory_order_relaxed);

        io_job_.epoch.fetch_add(1, std::memory_order_seq_cst);
        if (io_sync_.sleeping.load(std::memory_order_seq_cst) > 0) {
            {
                std::lock_guard<std::mutex> lk(io_worker_mu_);
            }
            io_worker_cv_.notify_all();
        }

        std::exception_ptr main_ex = nullptr;
        uint64_t bytes0 = 0;
        const size_t end0 = n_reads / active_lanes;
        try {
            execute_lane_reads(*ctx.lanes[0], sc, 0, end0, dst_bytes, has_cache, insert_init_ref, bytes0);
        } catch (...) {
            main_ex = std::current_exception();
        }
        io_job_.lane_bytes[0] = bytes0;

        while (io_sync_.remaining.load(std::memory_order_acquire) != 0) {
            OPTC_CPU_PAUSE();
        }

        uint64_t total_b = 0;
        for (size_t l = 0; l < active_lanes; ++l) total_b += io_job_.lane_bytes[l];
        out_bytes_read = total_b;

        std::exception_ptr ex = main_ex;
        if (io_sync_.has_exception.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(io_worker_mu_);
            if (!ex) ex = io_worker_ex_;
            io_worker_ex_ = nullptr;
        }
        if (ex) std::rethrow_exception(ex);
    }

    void realloc_pinned_staging_locked(size_t max_batch_rows) {
        for (int s = 0; s < 2; ++s) {
            if (h_staging_in_flight_[s] && h_staging_done_[s] != nullptr) {
                cudaEventSynchronize(h_staging_done_[s]);
                h_staging_in_flight_[s] = false;
            }
            if (h_staging_[s] != nullptr) {
                cudaFreeHost(h_staging_[s]);
                h_staging_[s] = nullptr;
            }
            if (h_staging_done_[s] == nullptr) {
                cudaError_t ee = cudaEventCreateWithFlags(&h_staging_done_[s], cudaEventDisableTiming);
                if (ee != cudaSuccess) {
                    throw std::runtime_error(
                        std::string("DirectNvmePleStore: cudaEventCreateWithFlags failed: ") +
                        cudaGetErrorString(ee));
                }
            }
        }
        const size_t bytes = max_batch_rows * row_bytes_;
        for (int s = 0; s < 2; ++s) {
            cudaError_t ae = cudaHostAlloc(&h_staging_[s], bytes, cudaHostAllocDefault);
            if (ae != cudaSuccess) {
                for (int k = 0; k < s; ++k) {
                    if (h_staging_[k]) { cudaFreeHost(h_staging_[k]); h_staging_[k] = nullptr; }
                }
                h_staging_cap_rows_ = 0;
                throw std::runtime_error(
                    std::string("DirectNvmePleStore: cudaHostAlloc failed: ") + cudaGetErrorString(ae));
            }
        }
        h_staging_cap_rows_ = max_batch_rows;
        h_staging_cur_ = 0;
    }

    void free_pinned_staging() noexcept {
        std::lock_guard<std::mutex> lk(staging_mu_);
        std::lock_guard<std::mutex> lk0(staging_slot_mu_[0]);
        std::lock_guard<std::mutex> lk1(staging_slot_mu_[1]);
        for (int s = 0; s < 2; ++s) {
            if (h_staging_in_flight_[s] && h_staging_done_[s] != nullptr) {
                cudaEventSynchronize(h_staging_done_[s]);
                h_staging_in_flight_[s] = false;
            }
            if (h_staging_done_[s] != nullptr) {
                cudaEventDestroy(h_staging_done_[s]);
                h_staging_done_[s] = nullptr;
            }
            if (h_staging_[s] != nullptr) {
                cudaFreeHost(h_staging_[s]);
                h_staging_[s] = nullptr;
            }
        }
        h_staging_cap_rows_ = 0;
        h_staging_cur_ = 0;
    }

    DirectNvmeCacheConfig cfg_{};
    bool     is_open_               = false;
    bool     direct_io_active_      = false;
    bool     use_keys32_            = false;
    size_t   row_bytes_             = 0;
    size_t   slot_io_bytes_         = 65536;
    size_t   io_qd_                 = 128;
    size_t   io_submit_threads_     = 8;
    size_t   io_min_parallel_reads_ = 8;
    size_t   io_spin_us_            = 15000;
    size_t   coalesce_gap_bytes_    = 0;
    uint64_t total_rows_            = 0;
    uint64_t uniform_table_rows_    = 0;

    // Wave F2 Optional Full-RAM Resident flat table storage (nullptr in default <= 2.0 GiB mode!)
    uint8_t* ram_resident_raw_         = nullptr;
    uint8_t* ram_resident_buf_         = nullptr;
    size_t   ram_resident_alloc_bytes_ = 0;
    bool     ram_resident_active_      = false;
    double   ram_preload_ms_           = 0.0;

    std::vector<FileMeta>  unique_files_;
    std::vector<TableMeta> table_metas_;
    std::vector<uint64_t>  table_row_ends_;

    uint8_t* data_slab_             = nullptr;
    size_t   data_slab_bytes_       = 0;
    size_t   cache_capacity_rows_   = 0;
    size_t   cache_allocated_bytes_ = 0;
    size_t   shard_mask_            = 0;
    unsigned shard_bits_            = 0;
    std::vector<std::unique_ptr<CacheShard>> shards_;

    std::unique_ptr<IoContext> primary_ctx_;
    std::atomic<bool>          primary_in_use_{false};

    static constexpr size_t kMaxParallelLanes = 8;
    struct alignas(64) ParallelIoJob {
        IoContext*            ctx             = nullptr;
        uint8_t*              dst_bytes       = nullptr;
        bool                  has_cache       = false;
        uint8_t               insert_init_ref = 0;
        size_t                active_lanes    = 1;
        uint64_t              lane_bytes[kMaxParallelLanes] = {};
        std::atomic<uint64_t> epoch{0};
        std::atomic<bool>     stop{false};
    };
    struct alignas(64) ParallelIoSync {
        std::atomic<size_t> remaining{0};
        std::atomic<size_t> sleeping{0};
        std::atomic<bool>   has_exception{false};
    };
    ParallelIoJob            io_job_{};
    ParallelIoSync           io_sync_{};
    std::mutex               io_worker_mu_;
    std::condition_variable  io_worker_cv_;
    std::vector<std::thread> io_workers_;
    std::exception_ptr       io_worker_ex_ = nullptr;
    std::atomic<bool>        io_workers_started_{false};

    std::atomic<bool> bg_warm_stop_{false};
    std::atomic<bool> bg_warm_active_{false};
    std::thread       bg_warm_thread_;

    std::mutex io_pool_mu_;
    std::vector<std::unique_ptr<IoContext>> io_pool_;
    size_t io_ctx_count_ = 0;

    mutable std::mutex staging_mu_;
    std::mutex         staging_slot_mu_[2];
    void*              h_staging_[2]           = {nullptr, nullptr};
    cudaEvent_t        h_staging_done_[2]      = {nullptr, nullptr};
    bool               h_staging_in_flight_[2] = {false, false};
    size_t             h_staging_cap_rows_     = 0;
    int                h_staging_cur_          = 0;

    std::atomic<uint64_t> stat_dedup_saved_{0};
    std::atomic<uint64_t> stat_unique_nvme_rows_{0};
    std::atomic<uint64_t> stat_nvme_read_ops_{0};
    std::atomic<uint64_t> stat_nvme_bytes_read_{0};
    std::atomic<uint64_t> stat_warmed_rows_{0};
    mutable std::atomic<uint64_t> stat_ram_hits_{0};
    PleZipfHotTable hot_tier_;
    mutable std::atomic<uint64_t> stat_hot_tier_hits_{0};
    mutable std::atomic<uint64_t> stat_hot_tier_misses_{0};
};

// ============================================================================
// Wave F1: Zero-CV-Wakeup Persistent Async NVMe PLE Prefetcher
//   - Lock-free SPSC ring (Dekker spin-then-park: ~2 ms active spin -> <1 us hot wakeup,
//     0.0% CPU when idle!) accepting host or mapped-pinned PLE fetch requests.
//   - Supports full token batches (`submit_ng3_tokens`), tree batches (`submit_ng3_tree_tokens`),
//     raw row IDs (`submit_row_ids`), AND Split Root + Children Prefetch (`submit_ng3_root`
//     overlapped behind Drafter 5L = 0 us wait, followed by `submit_ng3_tree_tokens(..., start_idx=1)`
//     or `submit_ng3_children(...)` the instant CandidateSelector finishes!).
// ============================================================================
class DirectNvmeAsyncPrefetcher {
public:
    static constexpr size_t kQueueCap    = 16; // Power of 2
    static constexpr size_t kQueueMask   = kQueueCap - 1ULL;
    static constexpr int    kMaxInlineT  = 64;

    struct Config {
        size_t spin_us          = 15000; // 15 ms active spin (bridges 4.8ms T=1 & 8.4ms B=8 -> 0 CV wakes, 0% idle CPU!)
        bool   use_euclid_mod   = true;  // Flash-Next ng3 Euclidean modulo (false = Qwen4 unsigned mod)
        bool   elevate_priority = true;  // THREAD_PRIORITY_ABOVE_NORMAL on Windows
    };

    struct Stats {
        uint64_t requests_submitted = 0;
        uint64_t requests_completed = 0;
        uint64_t rows_fetched       = 0;
        uint64_t hot_wakeups        = 0;
        uint64_t cv_wakeups         = 0;
        uint64_t inline_calls       = 0;
        double   last_wakeup_us     = 0.0;
        double   last_exec_us       = 0.0;
    };

    DirectNvmeAsyncPrefetcher() = default;
    ~DirectNvmeAsyncPrefetcher() { stop(); }

    DirectNvmeAsyncPrefetcher(const DirectNvmeAsyncPrefetcher&) = delete;
    DirectNvmeAsyncPrefetcher& operator=(const DirectNvmeAsyncPrefetcher&) = delete;

    void start(DirectNvmePleStore* store, const PleHashParams& params, Config cfg = Config{}) {
        stop();
        if (store == nullptr || !store->is_open()) {
            throw std::invalid_argument("DirectNvmeAsyncPrefetcher::start: store must be open");
        }
        store_  = store;
        params_ = params;
        cfg_    = cfg;
        ram_inline_mode_ = store_->is_ram_resident();

        head_.store(0, std::memory_order_relaxed);
        tail_.store(0, std::memory_order_relaxed);
        completed_ticket_.store(0, std::memory_order_relaxed);
        sleeping_.store(false, std::memory_order_relaxed);
        stop_.store(false, std::memory_order_relaxed);
        has_exception_.store(false, std::memory_order_relaxed);
        reset_stats();
        {
            std::lock_guard<std::mutex> lk(mu_);
            last_ex_ = nullptr;
        }
        if (!ram_inline_mode_) {
            store_->warm_io_workers();
            worker_ = std::thread([this]() { worker_loop(); });
        }
        running_.store(true, std::memory_order_release);
    }

    void stop() noexcept {
        if (!worker_.joinable()) {
            running_.store(false, std::memory_order_relaxed);
            ram_inline_mode_ = false;
            store_ = nullptr;
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_seq_cst);
        }
        cv_.notify_one();
        worker_.join();
        running_.store(false, std::memory_order_relaxed);
        stop_.store(false, std::memory_order_relaxed);
        ram_inline_mode_ = false;
        store_ = nullptr;
    }

    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    bool is_ram_inline_mode() const noexcept { return ram_inline_mode_; }

    void reset_stats() noexcept {
        stat_submitted_.store(0, std::memory_order_relaxed);
        stat_completed_.store(0, std::memory_order_relaxed);
        stat_rows_.store(0, std::memory_order_relaxed);
        stat_hot_wakes_.store(0, std::memory_order_relaxed);
        stat_cv_wakes_.store(0, std::memory_order_relaxed);
        stat_inline_calls_.store(0, std::memory_order_relaxed);
        last_wakeup_ns_.store(0, std::memory_order_relaxed);
        last_exec_ns_.store(0, std::memory_order_relaxed);
    }

    Stats stats() const noexcept {
        Stats s{};
        s.requests_submitted = stat_submitted_.load(std::memory_order_relaxed);
        s.requests_completed = stat_completed_.load(std::memory_order_relaxed);
        s.rows_fetched       = stat_rows_.load(std::memory_order_relaxed);
        s.hot_wakeups        = stat_hot_wakes_.load(std::memory_order_relaxed);
        s.cv_wakeups         = stat_cv_wakes_.load(std::memory_order_relaxed);
        s.inline_calls       = stat_inline_calls_.load(std::memory_order_relaxed);
        s.last_wakeup_us     = static_cast<double>(last_wakeup_ns_.load(std::memory_order_relaxed)) * 1e-3;
        s.last_exec_us       = static_cast<double>(last_exec_ns_.load(std::memory_order_relaxed)) * 1e-3;
        return s;
    }

    // Wave F2 Zero-Queue-Hop Inline Fast-Path for T=1 (or any T <= 64):
    // Bypasses the SPSC ring and prefetcher worker hop completely -> calls `store_->fetch_rows()` directly
    // on the calling thread (parallel 8-lane NVMe IOCP in <=2 GiB mode OR 0.7 us flat-RAM copy in RAM-resident mode!).
    void fetch_ng3_tokens_inline(
        const int32_t* tokens,
        int count,
        const PleNgramHistory& history,
        void* dst_pinned,
        std::atomic<uint32_t>* ready_flag_ptr = nullptr,
        uint32_t ready_value = 1u,
        volatile uint32_t* ready_volatile_ptr = nullptr
    ) {
        if (!running_.load(std::memory_order_acquire) || store_ == nullptr) {
            throw std::logic_error("DirectNvmeAsyncPrefetcher::fetch_ng3_tokens_inline: prefetcher not running");
        }
        if (count <= 0 || tokens == nullptr || dst_pinned == nullptr) {
            throw std::invalid_argument("DirectNvmeAsyncPrefetcher::fetch_ng3_tokens_inline: invalid arguments");
        }
        if (count > kMaxInlineT) {
            throw std::invalid_argument("DirectNvmeAsyncPrefetcher::fetch_ng3_tokens_inline: count exceeds kMaxInlineT (64)");
        }
        drain_pending_async_if_needed();

        uint64_t row_ids[kMaxInlineT * kPleNgramHeads];
        const int n_rows = count * kPleNgramHeads;
        if (cfg_.use_euclid_mod) {
            ple_ngram_row_ids_euclid(params_, tokens, count, history, row_ids);
        } else {
            ple_ngram_row_ids(params_, tokens, count, history, row_ids);
        }
        store_->fetch_rows(row_ids, n_rows, dst_pinned);

        if (ready_flag_ptr != nullptr) {
            ready_flag_ptr->store(ready_value, std::memory_order_release);
        }
        if (ready_volatile_ptr != nullptr) {
            std::atomic_thread_fence(std::memory_order_release);
            *ready_volatile_ptr = ready_value;
        }
        stat_submitted_.fetch_add(1, std::memory_order_relaxed);
        stat_completed_.fetch_add(1, std::memory_order_relaxed);
        stat_inline_calls_.fetch_add(1, std::memory_order_relaxed);
        stat_rows_.fetch_add(static_cast<uint64_t>(n_rows), std::memory_order_relaxed);
    }

    // Wave F2 Zero-Queue-Hop Inline Tree/Split-Children Fast-Path (`start_idx = 1` skips prefetched root!)
    void fetch_ng3_tree_tokens_inline(
        const int32_t* tokens,
        const int32_t* parents,
        int count,
        const PleNgramHistory& history,
        void* dst_pinned,
        std::atomic<uint32_t>* ready_flag_ptr = nullptr,
        uint32_t ready_value = 1u,
        int start_idx = 0,
        volatile uint32_t* ready_volatile_ptr = nullptr
    ) {
        if (!running_.load(std::memory_order_acquire) || store_ == nullptr) {
            throw std::logic_error("DirectNvmeAsyncPrefetcher::fetch_ng3_tree_tokens_inline: prefetcher not running");
        }
        if (count <= 0 || tokens == nullptr || dst_pinned == nullptr || start_idx < 0 || start_idx >= count) {
            throw std::invalid_argument("DirectNvmeAsyncPrefetcher::fetch_ng3_tree_tokens_inline: invalid arguments");
        }
        if (count > kMaxInlineT) {
            throw std::invalid_argument("DirectNvmeAsyncPrefetcher::fetch_ng3_tree_tokens_inline: count exceeds kMaxInlineT (64)");
        }
        drain_pending_async_if_needed();

        uint64_t row_ids[kMaxInlineT * kPleNgramHeads];
        int out_r = 0;
        for (int u = start_idx; u < count; ++u) {
            const int p1 = (parents != nullptr) ? parents[u] : (u - 1);
            if (p1 < -1 || p1 >= u) {
                throw std::invalid_argument("DirectNvmeAsyncPrefetcher::fetch_ng3_tree_tokens_inline: invalid parent topology");
            }
            const int p2 = (p1 < 0) ? -1 : ((parents != nullptr) ? parents[p1] : (p1 - 1));
            if (p1 >= 0 && (p2 < -1 || p2 >= p1)) {
                throw std::invalid_argument("DirectNvmeAsyncPrefetcher::fetch_ng3_tree_tokens_inline: invalid grandparent topology");
            }
            const int32_t prev1 = (p1 < 0) ? history.prev1 : tokens[p1];
            const int32_t prev2 = (p1 < 0) ? history.prev2 : ((p2 < 0) ? history.prev1 : tokens[p2]);
            const PleNgramHistory node_hist{prev1, prev2};
            if (cfg_.use_euclid_mod) {
                ple_ngram_row_ids_euclid(params_, &tokens[u], 1, node_hist, row_ids + static_cast<size_t>(out_r));
            } else {
                ple_ngram_row_ids(params_, &tokens[u], 1, node_hist, row_ids + static_cast<size_t>(out_r));
            }
            out_r += kPleNgramHeads;
        }
        uint8_t* dst_off = static_cast<uint8_t*>(dst_pinned) +
            static_cast<size_t>(start_idx) * static_cast<size_t>(kPleNgramHeads) * store_->row_bytes();
        store_->fetch_rows(row_ids, out_r, dst_off);

        if (ready_flag_ptr != nullptr) {
            ready_flag_ptr->store(ready_value, std::memory_order_release);
        }
        if (ready_volatile_ptr != nullptr) {
            std::atomic_thread_fence(std::memory_order_release);
            *ready_volatile_ptr = ready_value;
        }
        stat_submitted_.fetch_add(1, std::memory_order_relaxed);
        stat_completed_.fetch_add(1, std::memory_order_relaxed);
        stat_inline_calls_.fetch_add(1, std::memory_order_relaxed);
        stat_rows_.fetch_add(static_cast<uint64_t>(out_r), std::memory_order_relaxed);
    }

    // Wave F2 Zero-Queue-Hop Inline Raw Row-ID Fast-Path
    void fetch_row_ids_inline(
        const uint64_t* row_ids,
        int count,
        void* dst_pinned,
        std::atomic<uint32_t>* ready_flag_ptr = nullptr,
        uint32_t ready_value = 1u,
        volatile uint32_t* ready_volatile_ptr = nullptr
    ) {
        if (!running_.load(std::memory_order_acquire) || store_ == nullptr) {
            throw std::logic_error("DirectNvmeAsyncPrefetcher::fetch_row_ids_inline: prefetcher not running");
        }
        if (count <= 0 || row_ids == nullptr || dst_pinned == nullptr) {
            throw std::invalid_argument("DirectNvmeAsyncPrefetcher::fetch_row_ids_inline: invalid arguments");
        }
        drain_pending_async_if_needed();

        store_->fetch_rows(row_ids, count, dst_pinned);
        if (ready_flag_ptr != nullptr) {
            ready_flag_ptr->store(ready_value, std::memory_order_release);
        }
        if (ready_volatile_ptr != nullptr) {
            std::atomic_thread_fence(std::memory_order_release);
            *ready_volatile_ptr = ready_value;
        }
        stat_submitted_.fetch_add(1, std::memory_order_relaxed);
        stat_completed_.fetch_add(1, std::memory_order_relaxed);
        stat_inline_calls_.fetch_add(1, std::memory_order_relaxed);
        stat_rows_.fetch_add(static_cast<uint64_t>(count), std::memory_order_relaxed);
    }

    // Lock-free submission of `count` sequential ng3 tokens -> `dst_pinned` (`count * 16 * row_bytes`).
    // In RAM-resident mode (`is_ram_inline_mode()`), executes zero-queue-hop inline in ~0.7 us!
    uint64_t submit_ng3_tokens(
        const int32_t* tokens,
        int count,
        const PleNgramHistory& history,
        void* dst_pinned,
        std::atomic<uint32_t>* ready_flag_ptr = nullptr,
        uint32_t ready_value = 1u,
        volatile uint32_t* ready_volatile_ptr = nullptr
    ) {
        if (!running_.load(std::memory_order_acquire)) {
            throw std::logic_error("DirectNvmeAsyncPrefetcher::submit_ng3_tokens: prefetcher not running");
        }
        if (count <= 0 || tokens == nullptr || dst_pinned == nullptr) {
            throw std::invalid_argument("DirectNvmeAsyncPrefetcher::submit_ng3_tokens: invalid arguments");
        }
        if (count > kMaxInlineT) {
            throw std::invalid_argument("DirectNvmeAsyncPrefetcher::submit_ng3_tokens: count exceeds kMaxInlineT (64)");
        }
        if (ram_inline_mode_) {
            fetch_ng3_tokens_inline(tokens, count, history, dst_pinned, ready_flag_ptr, ready_value, ready_volatile_ptr);
            return advance_inline_ticket();
        }
        RequestSlot& slot = claim_slot();
        slot.kind               = ReqKind::NG3_LINEAR;
        slot.count              = count;
        slot.start_idx          = 0;
        slot.history            = history;
        slot.dst_pinned         = dst_pinned;
        slot.ready_flag_ptr     = ready_flag_ptr;
        slot.ready_volatile_ptr = ready_volatile_ptr;
        slot.ready_value        = ready_value;
        std::memcpy(slot.tokens, tokens, static_cast<size_t>(count) * sizeof(int32_t));
        return publish_slot(slot);
    }

    // Split Root + Children Prefetch (Phase 1): submit ONLY the root token (`t=0`, 16 rows) immediately
    // after verify commits while Drafter 5L runs -> writes into `dst_pinned[0 .. 16 * row_bytes)`.
    uint64_t submit_ng3_root(
        int32_t root_token,
        const PleNgramHistory& history,
        void* dst_pinned,
        std::atomic<uint32_t>* ready_flag_ptr = nullptr,
        uint32_t ready_value = 1u,
        volatile uint32_t* ready_volatile_ptr = nullptr
    ) {
        return submit_ng3_tokens(&root_token, 1, history, dst_pinned, ready_flag_ptr, ready_value, ready_volatile_ptr);
    }

    // Tree or Split-Children submission: computes exact topological n-gram histories via `parents[0..count-1]`,
    // then fetches nodes `[start_idx .. count-1]` into `dst_pinned + start_idx * 16 * row_bytes`!
    // Pass `start_idx = 1` after `submit_ng3_root` so ONLY the `B-1` drafted children are fetched!
    // (When `parents == nullptr`, treats tokens as a linear chain where parent(u) = u - 1.)
    uint64_t submit_ng3_tree_tokens(
        const int32_t* tokens,
        const int32_t* parents,
        int count,
        const PleNgramHistory& history,
        void* dst_pinned,
        std::atomic<uint32_t>* ready_flag_ptr = nullptr,
        uint32_t ready_value = 1u,
        int start_idx = 0,
        volatile uint32_t* ready_volatile_ptr = nullptr
    ) {
        if (!running_.load(std::memory_order_acquire)) {
            throw std::logic_error("DirectNvmeAsyncPrefetcher::submit_ng3_tree_tokens: prefetcher not running");
        }
        if (count <= 0 || tokens == nullptr || dst_pinned == nullptr || start_idx < 0 || start_idx >= count) {
            throw std::invalid_argument("DirectNvmeAsyncPrefetcher::submit_ng3_tree_tokens: invalid arguments");
        }
        if (count > kMaxInlineT) {
            throw std::invalid_argument("DirectNvmeAsyncPrefetcher::submit_ng3_tree_tokens: count exceeds kMaxInlineT (64)");
        }
        if (ram_inline_mode_) {
            fetch_ng3_tree_tokens_inline(
                tokens, parents, count, history, dst_pinned,
                ready_flag_ptr, ready_value, start_idx, ready_volatile_ptr);
            return advance_inline_ticket();
        }
        RequestSlot& slot = claim_slot();
        slot.kind               = ReqKind::NG3_TREE;
        slot.count              = count;
        slot.start_idx          = start_idx;
        slot.history            = history;
        slot.dst_pinned         = dst_pinned;
        slot.ready_flag_ptr     = ready_flag_ptr;
        slot.ready_volatile_ptr = ready_volatile_ptr;
        slot.ready_value        = ready_value;
        std::memcpy(slot.tokens, tokens, static_cast<size_t>(count) * sizeof(int32_t));
        if (parents != nullptr) {
            std::memcpy(slot.parents, parents, static_cast<size_t>(count) * sizeof(int32_t));
        } else {
            for (int i = 0; i < count; ++i) slot.parents[i] = i - 1;
        }
        return publish_slot(slot);
    }

    // Raw pre-hashed row_ids submission (up to `kMaxInlineT * 16 = 1024` rows)
    uint64_t submit_row_ids(
        const uint64_t* row_ids,
        int count,
        void* dst_pinned,
        std::atomic<uint32_t>* ready_flag_ptr = nullptr,
        uint32_t ready_value = 1u,
        volatile uint32_t* ready_volatile_ptr = nullptr
    ) {
        if (!running_.load(std::memory_order_acquire)) {
            throw std::logic_error("DirectNvmeAsyncPrefetcher::submit_row_ids: prefetcher not running");
        }
        if (count <= 0 || row_ids == nullptr || dst_pinned == nullptr) {
            throw std::invalid_argument("DirectNvmeAsyncPrefetcher::submit_row_ids: invalid arguments");
        }
        if (count > kMaxInlineT * kPleNgramHeads) {
            throw std::invalid_argument("DirectNvmeAsyncPrefetcher::submit_row_ids: count exceeds 1024");
        }
        if (ram_inline_mode_) {
            fetch_row_ids_inline(row_ids, count, dst_pinned, ready_flag_ptr, ready_value, ready_volatile_ptr);
            return advance_inline_ticket();
        }
        RequestSlot& slot = claim_slot();
        slot.kind               = ReqKind::RAW_ROWS;
        slot.count              = count;
        slot.start_idx          = 0;
        slot.dst_pinned         = dst_pinned;
        slot.ready_flag_ptr     = ready_flag_ptr;
        slot.ready_volatile_ptr = ready_volatile_ptr;
        slot.ready_value        = ready_value;
        std::memcpy(slot.row_ids, row_ids, static_cast<size_t>(count) * sizeof(uint64_t));
        return publish_slot(slot);
    }

    bool is_ticket_done(uint64_t ticket) const noexcept {
        return completed_ticket_.load(std::memory_order_acquire) >= ticket;
    }

    void wait_ticket(uint64_t ticket) const {
        while (completed_ticket_.load(std::memory_order_acquire) < ticket) {
            OPTC_CPU_PAUSE();
        }
        if (has_exception_.load(std::memory_order_acquire)) {
            std::exception_ptr ex;
            {
                std::lock_guard<std::mutex> lk(mu_);
                ex = last_ex_;
                last_ex_ = nullptr;
                has_exception_.store(false, std::memory_order_relaxed);
            }
            if (ex) std::rethrow_exception(ex);
        }
    }

private:
    inline void drain_pending_async_if_needed() const {
        if (ram_inline_mode_) return;
        const uint64_t pending = tail_.load(std::memory_order_acquire);
        if (pending > completed_ticket_.load(std::memory_order_acquire)) {
            wait_ticket(pending);
        }
    }

    inline uint64_t advance_inline_ticket() noexcept {
        const uint64_t tk = tail_.load(std::memory_order_relaxed) + 1ULL;
        tail_.store(tk, std::memory_order_relaxed);
        head_.store(tk, std::memory_order_relaxed);
        completed_ticket_.store(tk, std::memory_order_release);
        return tk;
    }
    enum class ReqKind : uint8_t { NG3_LINEAR = 0, NG3_TREE = 1, RAW_ROWS = 2 };

    struct alignas(64) RequestSlot {
        ReqKind                kind               = ReqKind::NG3_LINEAR;
        int                    count              = 0;
        int                    start_idx          = 0;
        PleNgramHistory        history{};
        void*                  dst_pinned         = nullptr;
        std::atomic<uint32_t>* ready_flag_ptr     = nullptr;
        volatile uint32_t*     ready_volatile_ptr = nullptr;
        uint32_t               ready_value        = 1u;
        uint64_t               ticket             = 0;
        std::chrono::steady_clock::time_point submit_tp{};
        int32_t                tokens[kMaxInlineT] = {};
        int32_t                parents[kMaxInlineT] = {};
        uint64_t               row_ids[kMaxInlineT * kPleNgramHeads] = {};
    };

    RequestSlot& claim_slot() noexcept {
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        while ((t - head_.load(std::memory_order_acquire)) >= kQueueCap) {
            OPTC_CPU_PAUSE();
        }
        RequestSlot& s = ring_[t & kQueueMask];
        s.ticket = t + 1ULL;
        return s;
    }

    uint64_t publish_slot(RequestSlot& s) noexcept {
        const uint64_t ticket = s.ticket;
        s.submit_tp = std::chrono::steady_clock::now();
        stat_submitted_.fetch_add(1, std::memory_order_relaxed);
        tail_.store(ticket, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst)) {
            stat_cv_wakes_.fetch_add(1, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(mu_);
            }
            cv_.notify_one();
        } else {
            stat_hot_wakes_.fetch_add(1, std::memory_order_relaxed);
        }
        return ticket;
    }

    void worker_loop() noexcept {
#ifdef _WIN32
        if (cfg_.elevate_priority) {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        }
#endif
        uint64_t row_ids[kMaxInlineT * kPleNgramHeads];
        const auto spin_dur = std::chrono::microseconds(cfg_.spin_us);

        for (;;) {
            uint64_t h = head_.load(std::memory_order_relaxed);
            if (tail_.load(std::memory_order_acquire) == h) {
                if (stop_.load(std::memory_order_acquire)) return;
                bool woke = false;
                if (cfg_.spin_us > 0) {
                    const auto t_spin0 = std::chrono::steady_clock::now();
                    for (;;) {
                        for (int k = 0; k < 256; ++k) {
                            OPTC_CPU_PAUSE();
                            if (tail_.load(std::memory_order_acquire) != h ||
                                stop_.load(std::memory_order_acquire)) {
                                woke = true;
                                break;
                            }
                        }
                        if (woke) break;
                        if ((std::chrono::steady_clock::now() - t_spin0) >= spin_dur) break;
                    }
                }
                if (!woke) {
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.store(true, std::memory_order_seq_cst);
                    cv_.wait(lk, [&]() {
                        return stop_.load(std::memory_order_seq_cst) ||
                               tail_.load(std::memory_order_seq_cst) != h;
                    });
                    sleeping_.store(false, std::memory_order_relaxed);
                }
            }

            if (stop_.load(std::memory_order_acquire) && tail_.load(std::memory_order_acquire) == h) {
                return;
            }
            if (tail_.load(std::memory_order_acquire) == h) continue;

            const auto t_wake = std::chrono::steady_clock::now();
            const RequestSlot& req = ring_[h & kQueueMask];
            const int64_t wake_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t_wake - req.submit_tp).count();
            last_wakeup_ns_.store(wake_ns > 0 ? static_cast<uint64_t>(wake_ns) : 0ULL, std::memory_order_relaxed);

            const size_t rb = store_->row_bytes();
            int n_rows = 0;
            uint8_t* dst = static_cast<uint8_t*>(req.dst_pinned);
            try {
                if (req.kind == ReqKind::RAW_ROWS) {
                    n_rows = req.count;
                    store_->fetch_rows(req.row_ids, n_rows, dst);
                } else if (req.kind == ReqKind::NG3_LINEAR) {
                    n_rows = req.count * kPleNgramHeads;
                    if (cfg_.use_euclid_mod) {
                        ple_ngram_row_ids_euclid(params_, req.tokens, req.count, req.history, row_ids);
                    } else {
                        ple_ngram_row_ids(params_, req.tokens, req.count, req.history, row_ids);
                    }
                    store_->fetch_rows(row_ids, n_rows, dst);
                } else {
                    // NG3_TREE with optional start_idx (e.g. start_idx=1 skips root already fetched by submit_ng3_root!)
                    int out_r = 0;
                    for (int u = req.start_idx; u < req.count; ++u) {
                        const int p1 = req.parents[u];
                        if (p1 < -1 || p1 >= u) {
                            throw std::invalid_argument("DirectNvmeAsyncPrefetcher::worker_loop: invalid parent topology");
                        }
                        const int p2 = (p1 < 0) ? -1 : req.parents[p1];
                        if (p1 >= 0 && (p2 < -1 || p2 >= p1)) {
                            throw std::invalid_argument("DirectNvmeAsyncPrefetcher::worker_loop: invalid grandparent topology");
                        }
                        const int32_t prev1 = (p1 < 0) ? req.history.prev1 : req.tokens[p1];
                        const int32_t prev2 = (p1 < 0)
                            ? req.history.prev2
                            : ((p2 < 0) ? req.history.prev1 : req.tokens[p2]);
                        const PleNgramHistory node_hist{prev1, prev2};
                        if (cfg_.use_euclid_mod) {
                            ple_ngram_row_ids_euclid(params_, &req.tokens[u], 1, node_hist, row_ids + static_cast<size_t>(out_r));
                        } else {
                            ple_ngram_row_ids(params_, &req.tokens[u], 1, node_hist, row_ids + static_cast<size_t>(out_r));
                        }
                        out_r += kPleNgramHeads;
                    }
                    n_rows = out_r;
                    uint8_t* dst_off = dst + static_cast<size_t>(req.start_idx) * static_cast<size_t>(kPleNgramHeads) * rb;
                    store_->fetch_rows(row_ids, n_rows, dst_off);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu_);
                if (!last_ex_) last_ex_ = std::current_exception();
                has_exception_.store(true, std::memory_order_release);
            }

            const auto t_done = std::chrono::steady_clock::now();
            const int64_t exec_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t_done - t_wake).count();
            last_exec_ns_.store(exec_ns > 0 ? static_cast<uint64_t>(exec_ns) : 0ULL, std::memory_order_relaxed);
            stat_rows_.fetch_add(static_cast<uint64_t>(n_rows), std::memory_order_relaxed);
            stat_completed_.fetch_add(1, std::memory_order_relaxed);

            if (req.ready_flag_ptr != nullptr) {
                req.ready_flag_ptr->store(req.ready_value, std::memory_order_release);
            }
            if (req.ready_volatile_ptr != nullptr) {
                std::atomic_thread_fence(std::memory_order_release);
                *req.ready_volatile_ptr = req.ready_value;
            }
            const uint64_t done_ticket = req.ticket;
            head_.store(h + 1ULL, std::memory_order_release);
            completed_ticket_.store(done_ticket, std::memory_order_release);
        }
    }

    DirectNvmePleStore* store_ = nullptr;
    PleHashParams       params_{};
    Config              cfg_{};
    RequestSlot         ring_[kQueueCap]{};

    alignas(64) std::atomic<uint64_t> head_{0};
    alignas(64) std::atomic<uint64_t> tail_{0};
    alignas(64) std::atomic<uint64_t> completed_ticket_{0};
    alignas(64) std::atomic<bool>     sleeping_{false};
    alignas(64) std::atomic<bool>     stop_{false};
    std::atomic<bool>                 running_{false};
    bool                              ram_inline_mode_ = false;
    mutable std::atomic<bool>         has_exception_{false};

    mutable std::mutex         mu_;
    std::condition_variable    cv_;
    std::thread                worker_;
    mutable std::exception_ptr last_ex_ = nullptr;

    std::atomic<uint64_t> stat_submitted_{0};
    std::atomic<uint64_t> stat_completed_{0};
    std::atomic<uint64_t> stat_rows_{0};
    std::atomic<uint64_t> stat_hot_wakes_{0};
    std::atomic<uint64_t> stat_cv_wakes_{0};
    std::atomic<uint64_t> stat_inline_calls_{0};
    std::atomic<uint64_t> last_wakeup_ns_{0};
    std::atomic<uint64_t> last_exec_ns_{0};
};

// ============================================================================
// Track A A9: Strictly Bounded (<128 MB) Zipf-Pinned Host RAM PLE L1 Cache
//   - For low-RAM (16-24 GB) systems using Qwen4 DF11 / FP8 mmap PLE:
//     * Suppresses full 16 GiB mmap warming (0 OS page-cache thrashing!)
//     * Stores decoded 128 B FP8 rows in a strictly bounded <=budget_bytes slab
//     * Permanently pins top Zipf vocab unigrams/bigrams (<=25% per shard, kPinnedClockRef=0xFF)
//     * Uses best-effort VirtualLock/mlock when <=128 MiB so hot Zipf rows never swap out!
//     * Remaining >=75% uses 2-bit CLOCK-Sweep for active session trigrams (0 cold NVMe faults!)
// ============================================================================
struct PleHostZipfStats {
    uint64_t hits            = 0;
    uint64_t misses          = 0;
    uint64_t evictions       = 0;
    uint64_t pinned_rows     = 0;
    uint64_t warmed_rows     = 0;
    size_t   capacity_rows   = 0;
    size_t   used_rows       = 0;
    size_t   allocated_bytes = 0;
    bool     mlocked         = false;

    double hit_rate() const noexcept {
        const uint64_t tot = hits + misses;
        return tot ? static_cast<double>(hits) / static_cast<double>(tot) : 0.0;
    }
};

class PleHostZipfCache {
public:
    static constexpr uint64_t kEmptyKey       = UINT64_MAX;
    static constexpr uint32_t kEmptyKey32     = UINT32_MAX;
    static constexpr uint32_t kInvalidSlot    = UINT32_MAX;
    static constexpr uint8_t  kMaxClockRef    = 3;
    static constexpr uint8_t  kPinnedClockRef = 0xFF;

    PleHostZipfCache() = default;
    ~PleHostZipfCache() { free(); }

    PleHostZipfCache(const PleHostZipfCache&) = delete;
    PleHostZipfCache& operator=(const PleHostZipfCache&) = delete;

    static inline uint64_t hash64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    void init(size_t budget_bytes, uint64_t total_rows = 0, size_t req_shards = 64, bool try_mlock = true) {
        free();
        if (budget_bytes < (1ULL << 20)) {
            throw std::invalid_argument("PleHostZipfCache::init: budget_bytes must be >= 1 MiB");
        }
        use_keys32_ = (total_rows > 0 && total_rows < static_cast<uint64_t>(UINT32_MAX));

        size_t n_shards = 1;
        while ((n_shards << 1) <= std::max<size_t>(1, req_shards)) n_shards <<= 1;
        const size_t min_one = shard_bytes_for(1);
        while (n_shards > 1 && n_shards * min_one > budget_bytes) n_shards >>= 1;

        size_t slots_per_shard = 0;
        if (budget_bytes >= n_shards * min_one) {
            size_t lo = 1;
            size_t hi = budget_bytes / (n_shards * static_cast<size_t>(kPleFp8RowBytes));
            if (hi < 1) hi = 1;
            while (lo < hi) {
                const size_t mid = lo + ((hi - lo + 1ULL) >> 1);
                if (n_shards * shard_bytes_for(mid) <= budget_bytes) lo = mid;
                else hi = mid - 1;
            }
            slots_per_shard = (n_shards * shard_bytes_for(lo) <= budget_bytes) ? lo : 0;
        }
        if (slots_per_shard == 0) {
            throw std::runtime_error("PleHostZipfCache::init: budget too small for any cache slots");
        }

        const size_t per_shard_slab = align4k(slots_per_shard * static_cast<size_t>(kPleFp8RowBytes));
        data_slab_bytes_ = per_shard_slab * n_shards;
#ifdef _WIN32
        data_slab_ = static_cast<uint8_t*>(_aligned_malloc(data_slab_bytes_, 4096));
#else
        void* p = nullptr;
        if (posix_memalign(&p, 4096, data_slab_bytes_) == 0) data_slab_ = static_cast<uint8_t*>(p);
#endif
        if (data_slab_ == nullptr) {
            data_slab_bytes_ = 0;
            throw std::runtime_error("PleHostZipfCache::init: aligned allocation failed");
        }

        // Best-effort OS page lock for <=128 MiB low-RAM hot cache (never fatal if OS quota denies)
        mlocked_ = false;
        if (try_mlock && budget_bytes <= (128ULL << 20)) {
#ifdef _WIN32
            if (VirtualLock(data_slab_, data_slab_bytes_)) mlocked_ = true;
#else
            if (::mlock(data_slab_, data_slab_bytes_) == 0) mlocked_ = true;
#endif
        }

        shards_.clear();
        shards_.reserve(n_shards);
        shard_mask_ = n_shards - 1ULL;
        shard_bits_ = 0;
        for (size_t s = n_shards; s > 1; s >>= 1) shard_bits_++;

        const size_t ht_cap = ht_cap_for(slots_per_shard);
        const size_t key_sz = use_keys32_ ? sizeof(uint32_t) : sizeof(uint64_t);
        size_t meta_total = 0;
        for (size_t s = 0; s < n_shards; ++s) {
            auto sp = std::make_unique<Shard>();
            sp->slab             = data_slab_ + s * per_shard_slab;
            sp->cap_slots        = slots_per_shard;
            sp->used_slots       = 0;
            sp->pinned_slots     = 0;
            sp->max_pinned_slots = slots_per_shard / 4ULL;
            sp->clock_hand       = 0;
            sp->ht_mask          = ht_cap - 1ULL;
            if (use_keys32_) {
                sp->ht_keys32.assign(ht_cap, kEmptyKey32);
                sp->slot_keys32.assign(slots_per_shard, kEmptyKey32);
            } else {
                sp->ht_keys.assign(ht_cap, kEmptyKey);
                sp->slot_keys.assign(slots_per_shard, kEmptyKey);
            }
            sp->ht_slots.assign(ht_cap, kInvalidSlot);
            sp->slot_ref.assign(slots_per_shard, 0u);
            meta_total += slots_per_shard * (key_sz + sizeof(uint8_t))
                        + ht_cap * (key_sz + sizeof(uint32_t));
            shards_.push_back(std::move(sp));
        }

        capacity_rows_   = slots_per_shard * n_shards;
        allocated_bytes_ = data_slab_bytes_ + meta_total;
        budget_bytes_    = budget_bytes;
        stat_warmed_rows_.store(0, std::memory_order_relaxed);
        enabled_.store(true, std::memory_order_release);
    }

    void free() noexcept {
        enabled_.store(false, std::memory_order_release);
        shards_.clear();
        if (data_slab_ != nullptr) {
            if (mlocked_) {
#ifdef _WIN32
                VirtualUnlock(data_slab_, data_slab_bytes_);
#else
                ::munlock(data_slab_, data_slab_bytes_);
#endif
                mlocked_ = false;
            }
#ifdef _WIN32
            _aligned_free(data_slab_);
#else
            std::free(data_slab_);
#endif
            data_slab_ = nullptr;
        }
        data_slab_bytes_ = 0;
        capacity_rows_   = 0;
        allocated_bytes_ = 0;
        budget_bytes_    = 0;
        shard_mask_      = 0;
        shard_bits_      = 0;
        stat_warmed_rows_.store(0, std::memory_order_relaxed);
    }

    void clear() noexcept {
        if (!enabled_.load(std::memory_order_acquire)) return;
        for (auto& sp : shards_) {
            SpinGuard lk(sp->mu);
            if (use_keys32_) {
                std::fill(sp->ht_keys32.begin(), sp->ht_keys32.end(), kEmptyKey32);
                std::fill(sp->slot_keys32.begin(), sp->slot_keys32.end(), kEmptyKey32);
            } else {
                std::fill(sp->ht_keys.begin(), sp->ht_keys.end(), kEmptyKey);
                std::fill(sp->slot_keys.begin(), sp->slot_keys.end(), kEmptyKey);
            }
            std::fill(sp->ht_slots.begin(), sp->ht_slots.end(), kInvalidSlot);
            std::fill(sp->slot_ref.begin(), sp->slot_ref.end(), uint8_t{0});
            sp->used_slots   = 0;
            sp->pinned_slots = 0;
            sp->clock_hand   = 0;
            sp->hits         = 0;
            sp->misses       = 0;
            sp->evictions    = 0;
        }
        stat_warmed_rows_.store(0, std::memory_order_relaxed);
    }

    void reset_stats() noexcept {
        for (auto& sp : shards_) {
            SpinGuard lk(sp->mu);
            sp->hits      = 0;
            sp->misses    = 0;
            sp->evictions = 0;
        }
    }

    bool enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }
    size_t capacity_rows() const noexcept { return capacity_rows_; }
    size_t allocated_bytes() const noexcept { return allocated_bytes_; }
    size_t budget_bytes() const noexcept { return budget_bytes_; }
    bool mlocked() const noexcept { return mlocked_; }

    void note_warmed(size_t n) noexcept {
        stat_warmed_rows_.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
    }

    PleHostZipfStats stats() const noexcept {
        PleHostZipfStats st{};
        st.capacity_rows   = capacity_rows_;
        st.allocated_bytes = allocated_bytes_;
        st.mlocked         = mlocked_;
        st.warmed_rows     = stat_warmed_rows_.load(std::memory_order_relaxed);
        for (const auto& sp : shards_) {
            SpinGuard lk(sp->mu);
            st.hits        += sp->hits;
            st.misses      += sp->misses;
            st.evictions   += sp->evictions;
            st.pinned_rows += sp->pinned_slots;
            st.used_rows   += sp->used_slots;
        }
        return st;
    }

    inline void prefetch_bucket(uint64_t rid) const noexcept {
        if (!enabled_.load(std::memory_order_relaxed) || shards_.empty()) return;
        const uint64_t h = hash64(rid);
        const auto& sp = shards_[static_cast<size_t>(h & shard_mask_)];
        const size_t b = static_cast<size_t>((h >> shard_bits_) & sp->ht_mask);
        if (use_keys32_) OPTC_PREFETCH(&sp->ht_keys32[b]);
        else OPTC_PREFETCH(&sp->ht_keys[b]);
        OPTC_PREFETCH(&sp->ht_slots[b]);
    }

    inline bool is_invalid_key(uint64_t rid) const noexcept {
        return use_keys32_ ? (rid >= static_cast<uint64_t>(kEmptyKey32)) : (rid == kEmptyKey);
    }

    inline bool contains_and_bump(uint64_t rid, uint8_t min_ref) noexcept {
        if (!enabled_.load(std::memory_order_relaxed) || shards_.empty() || is_invalid_key(rid)) return false;
        const uint64_t h = hash64(rid);
        auto& sp = *shards_[static_cast<size_t>(h & shard_mask_)];
        const size_t mask = sp.ht_mask;
        size_t b = static_cast<size_t>((h >> shard_bits_) & mask);
        SpinGuard lk(sp.mu);
        if (use_keys32_) {
            const uint32_t k32 = static_cast<uint32_t>(rid);
            while (sp.ht_keys32[b] != kEmptyKey32) {
                if (sp.ht_keys32[b] == k32) {
                    bump_ref_locked(sp, sp.ht_slots[b], min_ref);
                    return true;
                }
                b = (b + 1ULL) & mask;
            }
        } else {
            while (sp.ht_keys[b] != kEmptyKey) {
                if (sp.ht_keys[b] == rid) {
                    bump_ref_locked(sp, sp.ht_slots[b], min_ref);
                    return true;
                }
                b = (b + 1ULL) & mask;
            }
        }
        return false;
    }

    inline bool lookup_and_copy(uint64_t rid, uint8_t* dst_128) noexcept {
        if (!enabled_.load(std::memory_order_relaxed) || shards_.empty() || is_invalid_key(rid)) return false;
        const uint64_t h = hash64(rid);
        auto& sp = *shards_[static_cast<size_t>(h & shard_mask_)];
        const size_t mask = sp.ht_mask;
        size_t b = static_cast<size_t>((h >> shard_bits_) & mask);
        SpinGuard lk(sp.mu);
        if (use_keys32_) {
            const uint32_t k32 = static_cast<uint32_t>(rid);
            while (sp.ht_keys32[b] != kEmptyKey32) {
                if (sp.ht_keys32[b] == k32) {
                    const uint32_t slot = sp.ht_slots[b];
                    if (sp.slot_ref[slot] < kMaxClockRef) sp.slot_ref[slot]++;
                    std::memcpy(dst_128, sp.slab + static_cast<size_t>(slot) * kPleFp8RowBytes, kPleFp8RowBytes);
                    sp.hits++;
                    return true;
                }
                b = (b + 1ULL) & mask;
            }
        } else {
            while (sp.ht_keys[b] != kEmptyKey) {
                if (sp.ht_keys[b] == rid) {
                    const uint32_t slot = sp.ht_slots[b];
                    if (sp.slot_ref[slot] < kMaxClockRef) sp.slot_ref[slot]++;
                    std::memcpy(dst_128, sp.slab + static_cast<size_t>(slot) * kPleFp8RowBytes, kPleFp8RowBytes);
                    sp.hits++;
                    return true;
                }
                b = (b + 1ULL) & mask;
            }
        }
        sp.misses++;
        return false;
    }

    inline void insert_row(uint64_t rid, const uint8_t* src_128, uint8_t init_ref = 0u) noexcept {
        if (!enabled_.load(std::memory_order_relaxed) || shards_.empty() || is_invalid_key(rid)) return;
        const uint64_t h = hash64(rid);
        auto& sp = *shards_[static_cast<size_t>(h & shard_mask_)];
        if (sp.cap_slots == 0) return;
        const size_t mask = sp.ht_mask;

        SpinGuard lk(sp.mu);
        size_t b = static_cast<size_t>((h >> shard_bits_) & mask);
        if (use_keys32_) {
            const uint32_t k32 = static_cast<uint32_t>(rid);
            while (sp.ht_keys32[b] != kEmptyKey32) {
                if (sp.ht_keys32[b] == k32) {
                    bump_ref_locked(sp, sp.ht_slots[b], init_ref);
                    return;
                }
                b = (b + 1ULL) & mask;
            }
        } else {
            while (sp.ht_keys[b] != kEmptyKey) {
                if (sp.ht_keys[b] == rid) {
                    bump_ref_locked(sp, sp.ht_slots[b], init_ref);
                    return;
                }
                b = (b + 1ULL) & mask;
            }
        }

        uint32_t target_slot = 0;
        if (sp.used_slots < sp.cap_slots) {
            target_slot = static_cast<uint32_t>(sp.used_slots++);
        } else {
            size_t hand = sp.clock_hand;
            for (;;) {
                const uint8_t r = sp.slot_ref[hand];
                if (r == 0u) {
                    target_slot = static_cast<uint32_t>(hand);
                    sp.clock_hand = (hand + 1ULL == sp.cap_slots) ? 0ULL : (hand + 1ULL);
                    break;
                }
                if (r != kPinnedClockRef) {
                    sp.slot_ref[hand] = static_cast<uint8_t>(r - 1u);
                }
                hand = (hand + 1ULL == sp.cap_slots) ? 0ULL : (hand + 1ULL);
            }
            if (use_keys32_) {
                const uint32_t vic = sp.slot_keys32[target_slot];
                if (vic != kEmptyKey32) {
                    size_t vb = static_cast<size_t>((hash64(static_cast<uint64_t>(vic)) >> shard_bits_) & mask);
                    while (sp.ht_keys32[vb] != kEmptyKey32) {
                        if (sp.ht_keys32[vb] == vic) { ht_erase(sp, vb); break; }
                        vb = (vb + 1ULL) & mask;
                    }
                    sp.evictions++;
                }
            } else {
                const uint64_t vic = sp.slot_keys[target_slot];
                if (vic != kEmptyKey) {
                    size_t vb = static_cast<size_t>((hash64(vic) >> shard_bits_) & mask);
                    while (sp.ht_keys[vb] != kEmptyKey) {
                        if (sp.ht_keys[vb] == vic) { ht_erase(sp, vb); break; }
                        vb = (vb + 1ULL) & mask;
                    }
                    sp.evictions++;
                }
            }
        }

        std::memcpy(sp.slab + static_cast<size_t>(target_slot) * kPleFp8RowBytes, src_128, kPleFp8RowBytes);
        if (init_ref == kPinnedClockRef && sp.pinned_slots < sp.max_pinned_slots) {
            sp.slot_ref[target_slot] = kPinnedClockRef;
            sp.pinned_slots++;
        } else {
            sp.slot_ref[target_slot] = std::min<uint8_t>(init_ref, kMaxClockRef);
        }

        size_t ib = static_cast<size_t>((h >> shard_bits_) & mask);
        if (use_keys32_) {
            const uint32_t k32 = static_cast<uint32_t>(rid);
            sp.slot_keys32[target_slot] = k32;
            while (sp.ht_keys32[ib] != kEmptyKey32) ib = (ib + 1ULL) & mask;
            sp.ht_keys32[ib] = k32;
            sp.ht_slots[ib]  = target_slot;
        } else {
            sp.slot_keys[target_slot] = rid;
            while (sp.ht_keys[ib] != kEmptyKey) ib = (ib + 1ULL) & mask;
            sp.ht_keys[ib]  = rid;
            sp.ht_slots[ib] = target_slot;
        }
    }

private:
    struct SpinLock {
        std::atomic<bool> locked{false};
        inline void lock() noexcept {
            for (;;) {
                if (!locked.exchange(true, std::memory_order_acquire)) return;
                while (locked.load(std::memory_order_relaxed)) OPTC_CPU_PAUSE();
            }
        }
        inline void unlock() noexcept { locked.store(false, std::memory_order_release); }
    };
    struct SpinGuard {
        SpinLock& lk;
        explicit SpinGuard(SpinLock& m) noexcept : lk(m) { lk.lock(); }
        ~SpinGuard() noexcept { lk.unlock(); }
    };
    struct alignas(64) Shard {
        mutable SpinLock      mu;
        uint8_t*              slab             = nullptr;
        size_t                cap_slots        = 0;
        size_t                used_slots       = 0;
        size_t                pinned_slots     = 0;
        size_t                max_pinned_slots = 0;
        size_t                clock_hand       = 0;
        size_t                ht_mask          = 0;
        std::vector<uint64_t> ht_keys;
        std::vector<uint32_t> ht_keys32;
        std::vector<uint32_t> ht_slots;
        std::vector<uint64_t> slot_keys;
        std::vector<uint32_t> slot_keys32;
        std::vector<uint8_t>  slot_ref;
        uint64_t              hits      = 0;
        uint64_t              misses    = 0;
        uint64_t              evictions = 0;
    };

    static inline size_t align4k(size_t v) noexcept { return (v + 4095ULL) & ~4095ULL; }
    static inline size_t ht_cap_for(size_t slots) noexcept {
        size_t cap = 4;
        const size_t need = slots * 2ULL;
        while (cap < need) cap <<= 1;
        return cap;
    }
    inline size_t shard_bytes_for(size_t slots) const noexcept {
        const size_t key_sz = use_keys32_ ? sizeof(uint32_t) : sizeof(uint64_t);
        const size_t data_b = align4k(slots * static_cast<size_t>(kPleFp8RowBytes));
        const size_t meta_b = slots * (key_sz + sizeof(uint8_t)) + ht_cap_for(slots) * (key_sz + sizeof(uint32_t));
        return data_b + meta_b;
    }
    static inline void bump_ref_locked(Shard& sp, uint32_t slot, uint8_t min_ref) noexcept {
        if (min_ref == kPinnedClockRef) {
            if (sp.slot_ref[slot] != kPinnedClockRef) {
                if (sp.pinned_slots < sp.max_pinned_slots) {
                    sp.slot_ref[slot] = kPinnedClockRef;
                    sp.pinned_slots++;
                } else if (sp.slot_ref[slot] < kMaxClockRef) {
                    sp.slot_ref[slot] = kMaxClockRef;
                }
            }
        } else if (sp.slot_ref[slot] < kMaxClockRef) {
            const uint8_t c = std::min<uint8_t>(min_ref, kMaxClockRef);
            if (sp.slot_ref[slot] < c) sp.slot_ref[slot] = c;
        }
    }
    inline void ht_erase(Shard& sp, size_t idx) const noexcept {
        const size_t mask = sp.ht_mask;
        size_t cur = idx;
        size_t nxt = (cur + 1ULL) & mask;
        if (use_keys32_) {
            while (sp.ht_keys32[nxt] != kEmptyKey32) {
                const size_t home = static_cast<size_t>((hash64(static_cast<uint64_t>(sp.ht_keys32[nxt])) >> shard_bits_) & mask);
                if (((cur - home) & mask) < ((nxt - home) & mask)) {
                    sp.ht_keys32[cur] = sp.ht_keys32[nxt];
                    sp.ht_slots[cur]  = sp.ht_slots[nxt];
                    cur = nxt;
                }
                nxt = (nxt + 1ULL) & mask;
            }
            sp.ht_keys32[cur] = kEmptyKey32;
            sp.ht_slots[cur]  = kInvalidSlot;
        } else {
            while (sp.ht_keys[nxt] != kEmptyKey) {
                const size_t home = static_cast<size_t>((hash64(sp.ht_keys[nxt]) >> shard_bits_) & mask);
                if (((cur - home) & mask) < ((nxt - home) & mask)) {
                    sp.ht_keys[cur]  = sp.ht_keys[nxt];
                    sp.ht_slots[cur] = sp.ht_slots[nxt];
                    cur = nxt;
                }
                nxt = (nxt + 1ULL) & mask;
            }
            sp.ht_keys[cur]  = kEmptyKey;
            sp.ht_slots[cur] = kInvalidSlot;
        }
    }

    std::atomic<bool>              enabled_{false};
    bool                           use_keys32_      = true;
    bool                           mlocked_         = false;
    uint8_t*                       data_slab_       = nullptr;
    size_t                         data_slab_bytes_ = 0;
    size_t                         capacity_rows_   = 0;
    size_t                         allocated_bytes_ = 0;
    size_t                         budget_bytes_    = 0;
    size_t                         shard_mask_      = 0;
    size_t                         shard_bits_      = 0;
    std::vector<std::unique_ptr<Shard>> shards_;
    std::atomic<uint64_t>          stat_warmed_rows_{0};
};

class HostPleStore {
public:
    HostPleStore() = default;
    ~HostPleStore() { close(); }

    HostPleStore(const HostPleStore&) = delete;
    HostPleStore& operator=(const HostPleStore&) = delete;

    const PleHashParams& params() const noexcept { return params_; }
    HostPleStorageMode mode() const noexcept { return mode_; }
    PleStoreMode ple_store_mode() const noexcept {
        return uses_nvme_store()
            ? PleStoreMode::DIRECT_NVME_CACHE
            : PleStoreMode::RAM_INT4_RESIDENT;
    }
    bool is_int4() const noexcept { return int4_; }
    bool is_df11() const noexcept { return mode_ == HostPleStorageMode::DF11_FP8; }
    bool is_df11_mmap() const noexcept { return mode_ == HostPleStorageMode::DF11_FP8 && df11_is_mmap_; }
    bool is_direct_nvme() const noexcept { return mode_ == HostPleStorageMode::DIRECT_NVME_CACHE; }
    bool is_ram_resident() const noexcept { return mode_ == HostPleStorageMode::RAM_RESIDENT_NG3; }
    bool uses_nvme_store() const noexcept {
        return mode_ == HostPleStorageMode::DIRECT_NVME_CACHE || mode_ == HostPleStorageMode::RAM_RESIDENT_NG3;
    }
    size_t row_bytes() const noexcept { return row_bytes_; }
    size_t token_bytes() const noexcept { return static_cast<size_t>(kPleNgramHeads) * row_bytes_; }
    size_t df11_resident_bytes() const noexcept { return df11_bytes_; }
    bool is_loaded() const noexcept {
        if (mode_ == HostPleStorageMode::DF11_FP8) return df11_sm_ != nullptr && df11_exp_ != nullptr;
        if (uses_nvme_store()) return nvme_store_.is_open();
        return !shard_base_.empty() && shard_base_[0] != nullptr;
    }

    DirectNvmePleStore& nvme_store() noexcept { return nvme_store_; }
    const DirectNvmePleStore& nvme_store() const noexcept { return nvme_store_; }
    DirectNvmeCacheStats nvme_cache_stats() const { return nvme_store_.stats(); }

    // Wave F1: Frequency-seeded CLOCK cache pre-warming forwarders for DIRECT_NVME_CACHE mode
    size_t warm_top_rows(const uint64_t* row_ids, size_t count, uint8_t initial_clock_ref = 2) const {
        if (!uses_nvme_store()) return 0;
        return nvme_store_.warm_top_rows(row_ids, count, initial_clock_ref);
    }

    size_t warm_vocab_unigrams(
        const int32_t* hot_tokens = nullptr,
        size_t n_tokens = 256,
        const int32_t* hot_prev_tokens = nullptr,
        size_t n_prev = 0,
        bool use_euclid_mod = true,
        uint8_t initial_clock_ref = 2,
        size_t max_rows = 0
    ) const {
        if (!uses_nvme_store()) return 0;
        return nvme_store_.warm_vocab_unigrams(
            params_, hot_tokens, n_tokens, hot_prev_tokens, n_prev, use_euclid_mod, initial_clock_ref, max_rows);
    }

    void start_background_warm_rows(std::vector<uint64_t> row_ids, uint8_t initial_clock_ref = 2) const {
        if (!uses_nvme_store()) return;
        nvme_store_.start_background_warm_rows(std::move(row_ids), initial_clock_ref);
    }

    void start_background_warm_vocab_unigrams(
        std::vector<int32_t> hot_tokens = {},
        std::vector<int32_t> hot_prev_tokens = {},
        bool use_euclid_mod = true,
        uint8_t initial_clock_ref = 2,
        size_t max_rows = 0
    ) const {
        if (!uses_nvme_store()) return;
        nvme_store_.start_background_warm_vocab_unigrams(
            params_, std::move(hot_tokens), std::move(hot_prev_tokens), use_euclid_mod, initial_clock_ref, max_rows);
    }

    void stop_background_warm() const noexcept {
        if (uses_nvme_store()) {
            nvme_store_.stop_background_warm();
        }
    }

    void start_async_prefetcher(
        DirectNvmeAsyncPrefetcher& prefetcher,
        DirectNvmeAsyncPrefetcher::Config cfg = DirectNvmeAsyncPrefetcher::Config{}
    ) const {
        if (!uses_nvme_store()) {
            throw std::logic_error("HostPleStore::start_async_prefetcher: requires DIRECT_NVME_CACHE or RAM_RESIDENT_NG3 mode");
        }
        prefetcher.start(&nvme_store_, params_, cfg);
    }

    // Wave F2 Zero-Queue-Hop Inline ng3 Token Fetch directly on HostPleStore (no async prefetcher required!)
    void fetch_ng3_tokens_inline(
        const int32_t* tokens,
        int count,
        const PleNgramHistory& history,
        void* dst_pinned,
        bool use_euclid_mod = true,
        std::atomic<uint32_t>* ready_flag_ptr = nullptr,
        uint32_t ready_value = 1u,
        volatile uint32_t* ready_volatile_ptr = nullptr
    ) const {
        if (!uses_nvme_store() || !nvme_store_.is_open()) {
            throw std::logic_error("HostPleStore::fetch_ng3_tokens_inline: requires DIRECT_NVME_CACHE or RAM_RESIDENT_NG3 mode");
        }
        if (count <= 0 || tokens == nullptr || dst_pinned == nullptr) {
            throw std::invalid_argument("HostPleStore::fetch_ng3_tokens_inline: invalid arguments");
        }
        constexpr int kStackT = 64;
        uint64_t stack_ids[kStackT * kPleNgramHeads];
        std::vector<uint64_t> heap_ids;
        uint64_t* rids = stack_ids;
        const int n_rows = count * kPleNgramHeads;
        if (count > kStackT) {
            heap_ids.resize(static_cast<size_t>(n_rows));
            rids = heap_ids.data();
        }
        if (use_euclid_mod) {
            ple_ngram_row_ids_euclid(params_, tokens, count, history, rids);
        } else {
            ple_ngram_row_ids(params_, tokens, count, history, rids);
        }
        nvme_store_.fetch_rows(rids, n_rows, dst_pinned);
        if (ready_flag_ptr != nullptr) {
            ready_flag_ptr->store(ready_value, std::memory_order_release);
        }
        if (ready_volatile_ptr != nullptr) {
            std::atomic_thread_fence(std::memory_order_release);
            *ready_volatile_ptr = ready_value;
        }
    }

    // Opt-in knob to enable synchronous Windows PrefetchVirtualMemory at T < 4 (default false: zero OS syscall at T=1!).
    bool prefetch_t1 = false;

    // Faults in all 4KB OS physical pages for resident/mmap DF11 or INT4 host RAM across worker threads
    // so page faults happen once at load time rather than stalling decode.
    // Returns the number of 4KB pages touched (0 if not in resident/df11 mode).
    size_t warm_resident_pages() const {
        const uint8_t* base = nullptr;
        size_t n_bytes = 0;
        if (mode_ == HostPleStorageMode::DF11_FP8 && df11_buf_ != nullptr && df11_bytes_ > 0) {
            base = static_cast<const uint8_t*>(df11_buf_);
            n_bytes = df11_bytes_;
        } else if (mode_ == HostPleStorageMode::DF11_FP8 && df11_is_mmap_ && mmap_ptr_ != nullptr && mmap_size_ > 0) {
            base = static_cast<const uint8_t*>(mmap_ptr_);
            n_bytes = mmap_size_;
        } else if (resident_buf_ != nullptr && resident_bytes_ > 0) {
            base = static_cast<const uint8_t*>(resident_buf_);
            n_bytes = resident_bytes_;
        } else if (int4_ && !owned_mem_.empty()) {
            base = owned_mem_.data();
            n_bytes = owned_mem_.size();
        } else {
            return 0;
        }
        constexpr size_t kPageSize = 4096;
        const size_t n_pages = (n_bytes + kPageSize - 1) / kPageSize;
        std::atomic<uint64_t> checksum{0};
        auto touch_range = [&](size_t beg_page, size_t end_page) {
            uint64_t acc = 0;
            for (size_t p = beg_page; p < end_page; ++p) {
                acc += base[p * kPageSize];
            }
            checksum.fetch_add(acc, std::memory_order_relaxed);
        };
        if (n_pages >= pool_threads() * 16) {
            run_parallel_pool(n_pages, touch_range);
        } else {
            touch_range(0, n_pages);
        }
        volatile uint64_t sink = checksum.load(std::memory_order_relaxed);
        (void)sink;
        return n_pages;
    }

    // Wave T1: Asynchronous background page-table & working-set warmer for zero-copy mmap DF11.
    // Touches hot index tables (sb_off + row_len = ~240 MiB) FIRST, then streams PrefetchVirtualMemory
    // + 4KB PTE touches across sm_data and exp_stream without blocking server startup!
    // Safe cancellation: `stop_df11_bg_warm()` is always invoked in `close()` BEFORE unmapping!
    void start_background_df11_warm() {
        stop_df11_bg_warm();
        if (mode_ != HostPleStorageMode::DF11_FP8 || !df11_is_mmap_ || mmap_ptr_ == nullptr || mmap_size_ == 0) {
            return;
        }
        if (!parse_env_bool("OPTC_PLE_DF11_BG_WARM", true)) {
            return;
        }
        df11_bg_warm_stop_.store(false, std::memory_order_release);

        struct WarmRange { const uint8_t* ptr; size_t bytes; };
        std::vector<WarmRange> ranges;
        // 1) Hot superblock + row_len index tables first (~240 MiB)
        if (df11_sb_off_ && df11_n_sb_ > 0) {
            ranges.push_back(WarmRange{reinterpret_cast<const uint8_t*>(df11_sb_off_), df11_n_sb_ * sizeof(uint64_t)});
        }
        if (df11_row_len_ && params_.total_rows > 0) {
            ranges.push_back(WarmRange{df11_row_len_, static_cast<size_t>(params_.total_rows)});
        }
        // 2) Bulk sm_data & exp_stream
        if (df11_sm_ && params_.total_rows > 0) {
            ranges.push_back(WarmRange{df11_sm_, static_cast<size_t>(params_.total_rows) * static_cast<size_t>(kPleDf11SmRowBytes)});
        }
        if (df11_exp_ && df11_exp_bytes_ > 0) {
            ranges.push_back(WarmRange{df11_exp_, df11_exp_bytes_});
        }

        const unsigned hw = std::thread::hardware_concurrency();
        const size_t bg_threads = parse_env_size(
            "OPTC_PLE_DF11_BG_WARM_THREADS",
            std::min<size_t>(4U, std::max<size_t>(1U, (hw ? hw : 8U) / 4U)),
            1U, 8U);

        df11_bg_warm_thread_ = std::thread([this, ranges = std::move(ranges), bg_threads]() {
#ifdef _WIN32
            // Wave Z6-1b: Keep background 16 GiB mmap warming below normal priority so it never
            // preempts foreground decode/prefill threads or WDDM GPU submission!
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
            constexpr size_t kChunk = 64ULL << 20; // 64 MiB
            constexpr size_t kPage  = 4096ULL;
            std::atomic<uint64_t> sink_acc{0};

            auto warm_slice = [&](const uint8_t* ptr, size_t len) {
                for (size_t off = 0; off < len; off += kChunk) {
                    if (df11_bg_warm_stop_.load(std::memory_order_acquire)) return;
                    const size_t take = std::min(kChunk, len - off);
                    const uint8_t* p = ptr + off;
#ifdef _WIN32
                    WIN32_MEMORY_RANGE_ENTRY ent{};
                    ent.VirtualAddress = const_cast<uint8_t*>(p);
                    ent.NumberOfBytes  = take;
                    PrefetchVirtualMemory(GetCurrentProcess(), 1, &ent, 0);
#else
                    ::madvise(const_cast<uint8_t*>(p), take, MADV_WILLNEED);
#endif
                    uint64_t acc = 0;
                    for (size_t i = 0; i < take; i += kPage) {
                        if ((i & ((4ULL << 20) - 1ULL)) == 0 &&
                            df11_bg_warm_stop_.load(std::memory_order_acquire)) {
                            return;
                        }
                        acc += p[i];
                    }
                    sink_acc.fetch_add(acc, std::memory_order_relaxed);
                }
            };

            if (bg_threads <= 1) {
                for (const auto& r : ranges) {
                    if (df11_bg_warm_stop_.load(std::memory_order_acquire)) break;
                    warm_slice(r.ptr, r.bytes);
                }
            } else {
                // Build 64 MiB work chunks (index tables first, then sm & exp)
                struct ChunkJob { const uint8_t* ptr; size_t len; };
                std::vector<ChunkJob> chunks;
                for (const auto& r : ranges) {
                    for (size_t off = 0; off < r.bytes; off += kChunk) {
                        chunks.push_back(ChunkJob{r.ptr + off, std::min(kChunk, r.bytes - off)});
                    }
                }
                std::atomic<size_t> next_c{0};
                std::vector<std::thread> sub;
                sub.reserve(bg_threads - 1);
                auto worker = [&]() {
#ifdef _WIN32
                    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
                    for (;;) {
                        if (df11_bg_warm_stop_.load(std::memory_order_acquire)) return;
                        const size_t ci = next_c.fetch_add(1, std::memory_order_relaxed);
                        if (ci >= chunks.size()) return;
                        warm_slice(chunks[ci].ptr, chunks[ci].len);
                    }
                };
                for (size_t t = 1; t < bg_threads; ++t) sub.emplace_back(worker);
                worker();
                for (auto& th : sub) {
                    if (th.joinable()) th.join();
                }
            }
            volatile uint64_t keep = sink_acc.load(std::memory_order_relaxed);
            (void)keep;
        });
    }

    void stop_df11_bg_warm() noexcept {
        df11_bg_warm_stop_.store(true, std::memory_order_release);
        if (df11_bg_warm_thread_.joinable()) {
            df11_bg_warm_thread_.join();
        }
        df11_bg_warm_stop_.store(false, std::memory_order_relaxed);
    }

    // Open `model-fp8-mtp-ple.safetensors` with hash params from `.optc` metadata (or safetensors).
    //   use_int4 = false -> zero-copy read-only mmap FP8 E4M3 (instant open, 2048 B/tok)
    //   use_int4 = true  -> parallel read + quantize into ~10.73 GiB aligned resident host RAM (1152 B/tok)
    void open_safetensors(const std::string& ple_safetensors_path, const PleHashParams& base_params, bool use_int4 = false) {
        close();
        params_ = base_params;
        int4_ = use_int4;
        mode_ = use_int4 ? HostPleStorageMode::RESIDENT_INT4 : HostPleStorageMode::MMAP_FP8;
        row_bytes_ = int4_ ? kPleInt4RowBytes : kPleFp8RowBytes;

        std::ifstream f(ple_safetensors_path, std::ios::binary);
        if (!f) throw std::runtime_error("HostPleStore: cannot open " + ple_safetensors_path);
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (64ULL << 20)) {
            throw std::runtime_error("HostPleStore: invalid safetensors header length in " + ple_safetensors_path);
        }
        std::string hdr(static_cast<size_t>(hdr_len), '\0');
        f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
        if (!f) throw std::runtime_error("HostPleStore: truncated safetensors header in " + ple_safetensors_path);
        const uint64_t data_base = 8ULL + hdr_len;

        const std::string kPrefix = "model.language_model.layers.1.ple.ple_embedding.";

        // Read weight_scale from safetensors if present (overrides default 1.0f)
        detail::StTensorMeta ws_meta;
        if (detail::find_safetensors_entry(hdr, kPrefix + "ngram_embedding.weight_scale", ws_meta)) {
            f.seekg(static_cast<std::streamoff>(data_base + ws_meta.data_begin));
            if (ws_meta.dtype == "F32") {
                float v = 1.0f;
                f.read(reinterpret_cast<char*>(&v), 4);
                params_.weight_scale = v;
            } else if (ws_meta.dtype == "BF16") {
                uint16_t bits = 0;
                f.read(reinterpret_cast<char*>(&bits), 2);
                uint32_t u = static_cast<uint32_t>(bits) << 16;
                std::memcpy(&params_.weight_scale, &u, 4);
            }
        }
        f.close();

        // Locate all 128 FP8 shards
        struct ShardLoc { uint64_t offset; uint64_t bytes; };
        std::vector<ShardLoc> locs(kPleShards);
        for (int s = 0; s < kPleShards; ++s) {
            detail::StTensorMeta m;
            std::string key = kPrefix + "ngram_embedding.shard_" + std::to_string(s) + ".weight";
            if (!detail::find_safetensors_entry(hdr, key, m)) {
                throw std::runtime_error("HostPleStore: missing shard tensor " + key);
            }
            if (m.dtype != "F8_E4M3" || m.shape.size() != 2 || m.shape[1] != kPleFp8RowBytes) {
                throw std::runtime_error("HostPleStore: unexpected shard shape/dtype for " + key);
            }
            uint64_t rows = static_cast<uint64_t>(m.shape[0]);
            if (s == 0) params_.shard_rows = rows;
            else if (rows != params_.shard_rows) {
                throw std::runtime_error("HostPleStore: unequal shard row count in " + key);
            }
            locs[s] = ShardLoc{data_base + m.data_begin, m.data_end - m.data_begin};
        }
        params_.total_rows = params_.shard_rows * kPleShards;
        params_.valid = true;
        shard_base_.assign(kPleShards, nullptr);

        if (!int4_) {
            // Mode 0: Read-only mmap FP8 E4M3
#ifdef _WIN32
            hFile_ = CreateFileA(ple_safetensors_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (hFile_ == INVALID_HANDLE_VALUE) {
                throw std::runtime_error("HostPleStore: CreateFileA failed for " + ple_safetensors_path);
            }
            LARGE_INTEGER fsz{};
            GetFileSizeEx(hFile_, &fsz);
            mmap_size_ = static_cast<size_t>(fsz.QuadPart);
            hMap_ = CreateFileMappingA(hFile_, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (!hMap_) {
                close();
                throw std::runtime_error("HostPleStore: CreateFileMappingA failed for " + ple_safetensors_path);
            }
            mmap_ptr_ = MapViewOfFile(hMap_, FILE_MAP_READ, 0, 0, 0);
            if (!mmap_ptr_) {
                close();
                throw std::runtime_error("HostPleStore: MapViewOfFile failed for " + ple_safetensors_path);
            }
#else
            fd_ = ::open(ple_safetensors_path.c_str(), O_RDONLY);
            if (fd_ < 0) throw std::runtime_error("HostPleStore: open failed for " + ple_safetensors_path);
            struct stat st{};
            fstat(fd_, &st);
            mmap_size_ = static_cast<size_t>(st.st_size);
            mmap_ptr_ = ::mmap(nullptr, mmap_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
            if (mmap_ptr_ == MAP_FAILED) {
                mmap_ptr_ = nullptr;
                close();
                throw std::runtime_error("HostPleStore: mmap failed for " + ple_safetensors_path);
            }
            ::madvise(mmap_ptr_, mmap_size_, MADV_RANDOM);
#endif
            const auto* base = static_cast<const uint8_t*>(mmap_ptr_);
            for (int s = 0; s < kPleShards; ++s) {
                shard_base_[s] = base + locs[s].offset;
            }
        } else {
            // Mode 1: Resident INT4-mid host RAM (~10.73 GiB aligned, parallel read + quantize!)
            const uint64_t dst_shard_bytes = params_.shard_rows * kPleInt4RowBytes;
            const size_t total = static_cast<size_t>(dst_shard_bytes * kPleShards);
            constexpr size_t kAlign = 4096;
#ifdef _WIN32
            resident_buf_ = _aligned_malloc(total, kAlign);
#else
            if (posix_memalign(&resident_buf_, kAlign, total) != 0) resident_buf_ = nullptr;
#endif
            if (!resident_buf_) throw std::runtime_error("HostPleStore: failed to allocate resident INT4 buffer");
            resident_bytes_ = total;
            auto* base = static_cast<uint8_t*>(resident_buf_);
            for (int s = 0; s < kPleShards; ++s) {
                shard_base_[s] = base + static_cast<size_t>(s) * dst_shard_bytes;
            }

            const unsigned hw = std::thread::hardware_concurrency();
            const size_t n_threads = std::min<size_t>(std::max<size_t>(hw ? hw : 8U, 4U), 12U);
            std::atomic<int> next_shard{0};
            std::mutex err_mu;
            std::exception_ptr err;
            std::vector<std::thread> workers;
            workers.reserve(n_threads);
            for (size_t th = 0; th < n_threads; ++th) {
                workers.emplace_back([&] {
                    constexpr size_t kChunkRows = 32768; // 4 MiB FP8 per read
                    std::vector<uint8_t> chunk(kChunkRows * kPleFp8RowBytes);
                    try {
                        std::ifstream in(ple_safetensors_path, std::ios::binary);
                        if (!in) throw std::runtime_error("HostPleStore: worker cannot open " + ple_safetensors_path);
                        for (;;) {
                            int s = next_shard.fetch_add(1, std::memory_order_relaxed);
                            if (s >= kPleShards) break;
                            auto* dst = base + static_cast<size_t>(s) * dst_shard_bytes;
                            in.seekg(static_cast<std::streamoff>(locs[s].offset));
                            for (uint64_t r = 0; r < params_.shard_rows; r += kChunkRows) {
                                size_t cnt = static_cast<size_t>(std::min<uint64_t>(kChunkRows, params_.shard_rows - r));
                                in.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(cnt * kPleFp8RowBytes));
                                if (!in) throw std::runtime_error("HostPleStore: short read on shard " + std::to_string(s));
                                for (size_t i = 0; i < cnt; ++i) {
                                    quantize_ple_row_fp8_to_int4(
                                        chunk.data() + i * kPleFp8RowBytes,
                                        dst + (r + i) * kPleInt4RowBytes);
                                }
                            }
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!err) err = std::current_exception();
                    }
                });
            }
            for (auto& w : workers) w.join();
            if (err) {
                close();
                std::rethrow_exception(err);
            }
        }
    }

    // In-memory loader for self-contained unit tests (FP8 [total_rows, 128] split across n_shards)
    void open_from_memory_fp8(const PleHashParams& p, const uint8_t* fp8_table, int n_shards, bool use_int4 = false) {
        close();
        params_ = p;
        params_.valid = true;
        int4_ = use_int4;
        mode_ = use_int4 ? HostPleStorageMode::RESIDENT_INT4 : HostPleStorageMode::MMAP_FP8;
        row_bytes_ = int4_ ? kPleInt4RowBytes : kPleFp8RowBytes;
        shard_base_.assign(static_cast<size_t>(n_shards), nullptr);
        const size_t total_rows = static_cast<size_t>(params_.total_rows);
        if (!int4_) {
            owned_mem_.assign(fp8_table, fp8_table + total_rows * kPleFp8RowBytes);
            for (int s = 0; s < n_shards; ++s) {
                shard_base_[s] = owned_mem_.data() + static_cast<size_t>(s) * params_.shard_rows * kPleFp8RowBytes;
            }
        } else {
            owned_mem_.resize(total_rows * kPleInt4RowBytes);
            for (size_t r = 0; r < total_rows; ++r) {
                quantize_ple_row_fp8_to_int4(fp8_table + r * kPleFp8RowBytes, owned_mem_.data() + r * kPleInt4RowBytes);
            }
            for (int s = 0; s < n_shards; ++s) {
                shard_base_[s] = owned_mem_.data() + static_cast<size_t>(s) * params_.shard_rows * kPleInt4RowBytes;
            }
        }
    }

    // Item #4: Load compact lossless `OPDF11v1` binary file into 4096-aligned resident Host RAM
    // with parallel multi-threaded disk I/O (~16.05 GiB for Qwen4-35B-A3B, 100% bit-exact FP8 E4M3!).
    void load_df11(const std::string& df11_path, const PleHashParams& base_params = PleHashParams{}) {
        close();

        std::ifstream f(df11_path, std::ios::binary);
        if (!f) throw std::runtime_error("HostPleStore::load_df11: cannot open " + df11_path);
        OpDf11Header hdr{};
        f.read(reinterpret_cast<char*>(&hdr), sizeof(OpDf11Header));
        if (!f) throw std::runtime_error("HostPleStore::load_df11: truncated header in " + df11_path);
        f.close();

        if (std::memcmp(hdr.magic, kOpDf11Magic, 8) != 0 || hdr.version != kOpDf11Version) {
            throw std::runtime_error("HostPleStore::load_df11: bad magic/version in " + df11_path);
        }
        const uint64_t expected_crc = ple_fnv1a_64(&hdr, offsetof(OpDf11Header, header_crc_fnv1a));
        if (hdr.header_crc_fnv1a != expected_crc) {
            throw std::runtime_error("HostPleStore::load_df11: header FNV-1a checksum mismatch in " + df11_path);
        }
        if (hdr.head_dim != kPleHeadDim || hdr.total_rows == 0 ||
            hdr.total_rows != hdr.shard_rows * static_cast<uint64_t>(hdr.n_shards)) {
            throw std::runtime_error("HostPleStore::load_df11: invalid geometry in " + df11_path);
        }
        const uint64_t expect_sb = (hdr.total_rows + kPleDf11SuperblockRows - 1ULL) / kPleDf11SuperblockRows;
        if (hdr.n_superblocks != expect_sb ||
            hdr.sm_data_bytes != hdr.total_rows * static_cast<uint64_t>(kPleDf11SmRowBytes) ||
            hdr.sb_off_bytes != hdr.n_superblocks * sizeof(uint64_t) ||
            hdr.row_len_bytes != hdr.total_rows ||
            hdr.exp_stream_padded_bytes < hdr.exp_stream_bytes + static_cast<uint64_t>(kPleDf11ExpTailPad)) {
            throw std::runtime_error("HostPleStore::load_df11: inconsistent section sizes in " + df11_path);
        }

        build_df11_huff_luts(hdr.huff_lens, df11_lut_, df11_lut_sym_, df11_lut_len_);
        std::memcpy(df11_huff_lens_, hdr.huff_lens, 16);

        params_ = base_params;
        params_.weight_scale = hdr.weight_scale;
        params_.shard_rows = hdr.shard_rows;
        params_.total_rows = hdr.total_rows;
        if (hdr.head_sizes[0] > 0) {
            for (int i = 0; i < 3; ++i) params_.multipliers[i] = hdr.multipliers[i];
            for (int h = 0; h < kPleNgramHeads; ++h) {
                params_.head_sizes[h] = hdr.head_sizes[h];
                params_.head_offsets[h] = hdr.head_offsets[h];
            }
            params_.eos = hdr.eos_token_id;
        }
        params_.valid = true;

        // Wave T1: Fast zero-copy read-only OS mmap path for `OPDF11v1` (<1 ms open, saves 16 GiB duplicate RAM!).
        // Requires on-disk file coverage >= exp_stream_offset + exp_stream_padded_bytes with zeroed trailing guard
        // bytes and 8-byte-aligned sb_off; falls back automatically to resident copy if not satisfied or disabled.
        const bool want_mmap = parse_env_bool("OPTC_PLE_DF11_MMAP", true);
        if (want_mmap && (hdr.sb_off_offset % 8ULL) == 0) {
            bool mapped_ok = false;
            const uint64_t need_end = hdr.exp_stream_offset + hdr.exp_stream_padded_bytes;
#ifdef _WIN32
            HANDLE hf = CreateFileA(
                df11_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (hf != INVALID_HANDLE_VALUE) {
                LARGE_INTEGER fsz{};
                if (GetFileSizeEx(hf, &fsz) && static_cast<uint64_t>(fsz.QuadPart) >= need_end) {
                    HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
                    if (hm != nullptr) {
                        void* mp = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
                        if (mp != nullptr) {
                            const auto* mbase = static_cast<const uint8_t*>(mp);
                            const uint64_t pad_len = hdr.exp_stream_padded_bytes - hdr.exp_stream_bytes;
                            bool pad_zero = true;
                            for (uint64_t k = 0; k < pad_len; ++k) {
                                if (mbase[hdr.exp_stream_offset + hdr.exp_stream_bytes + k] != 0) {
                                    pad_zero = false;
                                    break;
                                }
                            }
                            if (pad_zero) {
                                hFile_          = hf;
                                hMap_           = hm;
                                mmap_ptr_       = mp;
                                mmap_size_      = static_cast<size_t>(fsz.QuadPart);
                                df11_bytes_     = mmap_size_;
                                df11_is_mmap_   = true;
                                df11_sm_        = mbase + hdr.sm_data_offset;
                                df11_sb_off_    = reinterpret_cast<const uint64_t*>(mbase + hdr.sb_off_offset);
                                df11_row_len_   = mbase + hdr.row_len_offset;
                                df11_exp_       = mbase + hdr.exp_stream_offset;
                                df11_exp_bytes_ = static_cast<size_t>(hdr.exp_stream_bytes);
                                df11_n_sb_      = static_cast<size_t>(hdr.n_superblocks);
                                int4_           = false;
                                row_bytes_      = kPleFp8RowBytes;
                                mode_           = HostPleStorageMode::DF11_FP8;
                                backing_header_crc_ = hdr.header_crc_fnv1a;
                                backing_is_euclid_  = false;
                                mapped_ok       = true;
                            } else {
                                UnmapViewOfFile(mp);
                            }
                        }
                        if (!mapped_ok) CloseHandle(hm);
                    }
                }
                if (!mapped_ok) CloseHandle(hf);
            }
#else
            int fd = ::open(df11_path.c_str(), O_RDONLY);
            if (fd >= 0) {
                struct stat st{};
                if (::fstat(fd, &st) == 0 && static_cast<uint64_t>(st.st_size) >= need_end) {
                    void* mp = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
                    if (mp != MAP_FAILED) {
                        const auto* mbase = static_cast<const uint8_t*>(mp);
                        const uint64_t pad_len = hdr.exp_stream_padded_bytes - hdr.exp_stream_bytes;
                        bool pad_zero = true;
                        for (uint64_t k = 0; k < pad_len; ++k) {
                            if (mbase[hdr.exp_stream_offset + hdr.exp_stream_bytes + k] != 0) {
                                pad_zero = false;
                                break;
                            }
                        }
                        if (pad_zero) {
                            ::madvise(mp, static_cast<size_t>(st.st_size), MADV_RANDOM);
                            fd_             = fd;
                            mmap_ptr_       = mp;
                            mmap_size_      = static_cast<size_t>(st.st_size);
                            df11_bytes_     = mmap_size_;
                            df11_is_mmap_   = true;
                            df11_sm_        = mbase + hdr.sm_data_offset;
                            df11_sb_off_    = reinterpret_cast<const uint64_t*>(mbase + hdr.sb_off_offset);
                            df11_row_len_   = mbase + hdr.row_len_offset;
                            df11_exp_       = mbase + hdr.exp_stream_offset;
                            df11_exp_bytes_ = static_cast<size_t>(hdr.exp_stream_bytes);
                            df11_n_sb_      = static_cast<size_t>(hdr.n_superblocks);
                            int4_           = false;
                            row_bytes_      = kPleFp8RowBytes;
                            mode_           = HostPleStorageMode::DF11_FP8;
                            backing_header_crc_ = hdr.header_crc_fnv1a;
                            backing_is_euclid_  = false;
                            mapped_ok       = true;
                        } else {
                            ::munmap(mp, static_cast<size_t>(st.st_size));
                        }
                    }
                }
                if (!mapped_ok) ::close(fd);
            }
#endif
            if (mapped_ok) return;
        }

        auto align4k = [](size_t v) -> size_t { return (v + 4095ULL) & ~4095ULL; };
        const size_t off_sm  = 0;
        const size_t off_sb  = align4k(static_cast<size_t>(hdr.sm_data_bytes));
        const size_t off_rl  = align4k(off_sb + static_cast<size_t>(hdr.sb_off_bytes));
        const size_t off_exp = align4k(off_rl + static_cast<size_t>(hdr.row_len_bytes));
        const size_t total_alloc = align4k(off_exp + static_cast<size_t>(hdr.exp_stream_padded_bytes));

        constexpr size_t kAlign = 4096;
#ifdef _WIN32
        df11_buf_ = _aligned_malloc(total_alloc, kAlign);
#else
        if (posix_memalign(&df11_buf_, kAlign, total_alloc) != 0) df11_buf_ = nullptr;
#endif
        if (!df11_buf_) {
            throw std::runtime_error("HostPleStore::load_df11: failed to allocate resident DF11 buffer");
        }
        df11_bytes_ = total_alloc;
        auto* base = static_cast<uint8_t*>(df11_buf_);

        bool iocp_loaded = false;
#ifdef _WIN32
        // Wave Z5-D: When `OPTC_PLE_DF11_MMAP=0` (explicit resident RAM fallback), stream the 4 4KiB-aligned
        // sections directly into `_aligned_malloc` RAM via Win32 `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`
        // IOCP (matches `RAM_RESIDENT_NG3` ~6.9 GB/s with zero OS page-cache bloat!).
        const bool want_direct_iocp = parse_env_bool("OPTC_PLE_DF11_DIRECT_IOCP", true);
        const bool all_sec_4k =
            ((hdr.sm_data_offset & 4095ULL) == 0ULL) &&
            ((hdr.sb_off_offset & 4095ULL) == 0ULL) &&
            ((hdr.row_len_offset & 4095ULL) == 0ULL) &&
            ((hdr.exp_stream_offset & 4095ULL) == 0ULL);
        if (want_direct_iocp && all_sec_4k) {
            constexpr DWORD kDf11DirectFlags =
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN;
            HANDLE h_probe = CreateFileA(
                df11_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, kDf11DirectFlags, nullptr);
            if (h_probe != INVALID_HANDLE_VALUE) {
                LARGE_INTEGER fsz{};
                const bool size_ok = GetFileSizeEx(h_probe, &fsz) &&
                    static_cast<uint64_t>(fsz.QuadPart) >= (hdr.exp_stream_offset + hdr.exp_stream_bytes);
                CloseHandle(h_probe);
                if (size_ok) {
                    struct DirectJob { uint64_t file_off; uint8_t* dst; DWORD read_len; DWORD need; };
                    std::vector<DirectJob> djobs;
                    auto add_direct_jobs = [&](uint64_t file_off, uint8_t* dst, size_t bytes) {
                        constexpr size_t kChunk = 4ULL << 20; // 4 MiB sector-aligned chunks
                        for (size_t done = 0; done < bytes; done += kChunk) {
                            const size_t take = std::min(kChunk, bytes - done);
                            const size_t rlen = align4k(take);
                            djobs.push_back(DirectJob{
                                file_off + static_cast<uint64_t>(done),
                                dst + done,
                                static_cast<DWORD>(rlen),
                                static_cast<DWORD>(take)
                            });
                        }
                    };
                    add_direct_jobs(hdr.sm_data_offset, base + off_sm, static_cast<size_t>(hdr.sm_data_bytes));
                    add_direct_jobs(hdr.sb_off_offset, base + off_sb, static_cast<size_t>(hdr.sb_off_bytes));
                    add_direct_jobs(hdr.row_len_offset, base + off_rl, static_cast<size_t>(hdr.row_len_bytes));
                    add_direct_jobs(hdr.exp_stream_offset, base + off_exp, static_cast<size_t>(hdr.exp_stream_bytes));

                    const unsigned hw = std::thread::hardware_concurrency();
                    const size_t cfg_t = parse_env_size("OPTC_PLE_DF11_LOAD_THREADS", 8U, 1U, 16U);
                    const size_t n_threads = std::max<size_t>(
                        1U, std::min<size_t>({djobs.size(), cfg_t, static_cast<size_t>(hw ? hw : 8U)}));
                    std::atomic<size_t> next_job{0};
                    std::atomic<bool>   had_err{false};
                    std::mutex          err_mu;
                    std::exception_ptr  err;

                    auto iocp_worker = [&]() {
                        try {
                            HANDLE h = CreateFileA(
                                df11_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                OPEN_EXISTING, kDf11DirectFlags, nullptr);
                            if (h == INVALID_HANDLE_VALUE) {
                                throw std::runtime_error("HostPleStore::load_df11: IOCP CreateFileA failed for " + df11_path);
                            }
                            SetFileCompletionNotificationModes(h, FILE_SKIP_SET_EVENT_ON_HANDLE);
                            HANDLE iocp = CreateIoCompletionPort(h, nullptr, 1, 0);
                            if (!iocp) {
                                CloseHandle(h);
                                throw std::runtime_error("HostPleStore::load_df11: CreateIoCompletionPort failed");
                            }

                            constexpr size_t kQd = 4;
                            struct SeqSlot { OVERLAPPED ov{}; DWORD need = 0; };
                            SeqSlot slots[kQd];
                            size_t in_flight = 0;
                            std::string lane_err;

                            auto submit_next = [&](size_t s) -> bool {
                                if (had_err.load(std::memory_order_acquire)) return false;
                                const size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
                                if (ji >= djobs.size()) return false;
                                const auto& jb = djobs[ji];
                                std::memset(&slots[s].ov, 0, sizeof(OVERLAPPED));
                                slots[s].ov.Offset     = static_cast<DWORD>(jb.file_off & 0xFFFFFFFFULL);
                                slots[s].ov.OffsetHigh = static_cast<DWORD>(jb.file_off >> 32);
                                slots[s].need          = jb.need;
                                DWORD sync_got = 0;
                                BOOL ok = ReadFile(h, jb.dst, jb.read_len, &sync_got, &slots[s].ov);
                                if (!ok && GetLastError() != ERROR_IO_PENDING) {
                                    lane_err = "HostPleStore::load_df11: IOCP ReadFile err=" + std::to_string(GetLastError());
                                    had_err.store(true, std::memory_order_release);
                                    return false;
                                }
                                in_flight++;
                                return true;
                            };

                            for (size_t s = 0; s < kQd; ++s) {
                                if (!submit_next(s)) break;
                            }
                            OVERLAPPED_ENTRY ents[kQd];
                            while (in_flight > 0) {
                                ULONG removed = 0;
                                if (!GetQueuedCompletionStatusEx(iocp, ents, static_cast<ULONG>(kQd), &removed, INFINITE, FALSE) || removed == 0) {
                                    if (lane_err.empty()) lane_err = "HostPleStore::load_df11: IOCP GetQueuedCompletionStatusEx failed";
                                    had_err.store(true, std::memory_order_release);
                                    CancelIoEx(h, nullptr);
                                    while (in_flight > 0) {
                                        ULONG drained = 0;
                                        if (!GetQueuedCompletionStatusEx(iocp, ents, static_cast<ULONG>(kQd), &drained, 1000, FALSE) || drained == 0) {
                                            break;
                                        }
                                        in_flight = (drained >= in_flight) ? 0 : (in_flight - static_cast<size_t>(drained));
                                    }
                                    break;
                                }
                                in_flight -= static_cast<size_t>(removed);
                                for (ULONG c = 0; c < removed; ++c) {
                                    auto* sl = reinterpret_cast<SeqSlot*>(ents[c].lpOverlapped);
                                    const size_t s = static_cast<size_t>(sl - slots);
                                    const uint32_t ntstatus = static_cast<uint32_t>(ents[c].Internal);
                                    if (ntstatus != 0u && ntstatus != 0xC0000011u) {
                                        if (lane_err.empty()) lane_err = "HostPleStore::load_df11: IOCP NTSTATUS=" + std::to_string(ntstatus);
                                        had_err.store(true, std::memory_order_release);
                                    } else if (ents[c].dwNumberOfBytesTransferred < sl->need) {
                                        if (lane_err.empty()) lane_err = "HostPleStore::load_df11: short IOCP read in " + df11_path;
                                        had_err.store(true, std::memory_order_release);
                                    } else {
                                        submit_next(s);
                                    }
                                }
                            }
                            CloseHandle(iocp);
                            CloseHandle(h);
                            if (!lane_err.empty()) throw std::runtime_error(lane_err);
                        } catch (...) {
                            had_err.store(true, std::memory_order_release);
                            std::lock_guard<std::mutex> lk(err_mu);
                            if (!err) err = std::current_exception();
                        }
                    };

                    if (n_threads <= 1) {
                        iocp_worker();
                    } else {
                        std::vector<std::thread> workers;
                        workers.reserve(n_threads);
                        for (size_t th = 0; th < n_threads; ++th) workers.emplace_back(iocp_worker);
                        for (auto& w : workers) w.join();
                    }
                    if (err) {
                        close();
                        std::rethrow_exception(err);
                    }
                    iocp_loaded = true;
                }
            }
        }
#endif

        if (!iocp_loaded) {
            // Portable fallback: 16 MiB parallel buffered read jobs across all 4 sections
            struct ReadJob { uint64_t file_off; uint8_t* dst; size_t bytes; };
            std::vector<ReadJob> jobs;
            auto add_section_jobs = [&](uint64_t file_off, uint8_t* dst, size_t bytes) {
                constexpr size_t kChunk = 16ULL << 20; // 16 MiB
                for (size_t done = 0; done < bytes; done += kChunk) {
                    const size_t take = std::min(kChunk, bytes - done);
                    jobs.push_back(ReadJob{file_off + done, dst + done, take});
                }
            };
            add_section_jobs(hdr.sm_data_offset, base + off_sm, static_cast<size_t>(hdr.sm_data_bytes));
            add_section_jobs(hdr.sb_off_offset, base + off_sb, static_cast<size_t>(hdr.sb_off_bytes));
            add_section_jobs(hdr.row_len_offset, base + off_rl, static_cast<size_t>(hdr.row_len_bytes));
            add_section_jobs(hdr.exp_stream_offset, base + off_exp, static_cast<size_t>(hdr.exp_stream_bytes));

            const unsigned hw = std::thread::hardware_concurrency();
            const size_t n_threads = std::min<size_t>(
                std::max<size_t>(1U, std::min<size_t>(jobs.size(), hw ? hw : 8U)), 12U);
            std::atomic<size_t> next_job{0};
            std::mutex err_mu;
            std::exception_ptr err;
            std::vector<std::thread> workers;
            workers.reserve(n_threads);
            for (size_t th = 0; th < n_threads; ++th) {
                workers.emplace_back([&]() {
                    try {
                        std::ifstream in(df11_path, std::ios::binary);
                        if (!in) throw std::runtime_error("HostPleStore::load_df11: worker cannot open " + df11_path);
                        for (;;) {
                            const size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
                            if (ji >= jobs.size()) break;
                            const auto& jb = jobs[ji];
                            in.seekg(static_cast<std::streamoff>(jb.file_off));
                            in.read(reinterpret_cast<char*>(jb.dst), static_cast<std::streamsize>(jb.bytes));
                            if (!in) throw std::runtime_error("HostPleStore::load_df11: short read in " + df11_path);
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!err) err = std::current_exception();
                    }
                });
            }
            for (auto& w : workers) w.join();
            if (err) {
                close();
                std::rethrow_exception(err);
            }
        }

        // Zero trailing guard bytes for safe 64-bit bit-refill on the final row
        std::memset(base + off_exp + hdr.exp_stream_bytes, 0,
                    static_cast<size_t>(hdr.exp_stream_padded_bytes - hdr.exp_stream_bytes));

        df11_sm_        = base + off_sm;
        df11_sb_off_    = reinterpret_cast<const uint64_t*>(base + off_sb);
        df11_row_len_   = base + off_rl;
        df11_exp_       = base + off_exp;
        df11_exp_bytes_ = static_cast<size_t>(hdr.exp_stream_bytes);
        df11_n_sb_      = static_cast<size_t>(hdr.n_superblocks);
        int4_           = false;
        row_bytes_      = kPleFp8RowBytes;
        mode_           = HostPleStorageMode::DF11_FP8;
        backing_header_crc_ = hdr.header_crc_fnv1a;
        backing_is_euclid_  = false;
    }

    // Alias matching `open_safetensors` naming convention
    void open_df11(const std::string& df11_path, const PleHashParams& base_params = PleHashParams{}) {
        load_df11(df11_path, base_params);
    }

    // Phase 3 (`PleStoreMode::DIRECT_NVME_CACHE`): Open a flat table directly on NVMe with <=2 GiB CLOCK cache
    void open_direct_nvme(
        const std::string& path,
        uint64_t base_offset,
        uint64_t total_rows,
        const DirectNvmeCacheConfig& cfg = DirectNvmeCacheConfig{},
        const PleHashParams& base_params = PleHashParams{}
    ) {
        close();
        nvme_store_.open_flat(path, base_offset, total_rows, cfg);
        params_ = base_params;
        if (params_.total_rows == 0) params_.total_rows = total_rows;
        if (params_.shard_rows == 0) params_.shard_rows = total_rows;
        params_.valid = true;
        int4_ = false;
        row_bytes_ = nvme_store_.row_bytes();
        mode_ = nvme_store_.is_ram_resident()
            ? HostPleStorageMode::RAM_RESIDENT_NG3
            : HostPleStorageMode::DIRECT_NVME_CACHE;
    }

    // Phase 3 (`PleStoreMode::DIRECT_NVME_CACHE`): Open multi-table PLE segments directly on NVMe
    void open_direct_nvme_tables(
        const std::vector<DirectNvmeTableDesc>& tables,
        const DirectNvmeCacheConfig& cfg = DirectNvmeCacheConfig{},
        const PleHashParams& base_params = PleHashParams{}
    ) {
        close();
        nvme_store_.open_tables(tables, cfg);
        params_ = base_params;
        if (params_.total_rows == 0) params_.total_rows = nvme_store_.total_rows();
        if (params_.shard_rows == 0 && !tables.empty()) params_.shard_rows = tables[0].num_rows;
        params_.valid = true;
        int4_ = false;
        row_bytes_ = nvme_store_.row_bytes();
        mode_ = nvme_store_.is_ram_resident()
            ? HostPleStorageMode::RAM_RESIDENT_NG3
            : HostPleStorageMode::DIRECT_NVME_CACHE;
    }

    // Phase 3 (`PleStoreMode::DIRECT_NVME_CACHE`): Open a 128-shard FP8 PLE safetensors file via Direct NVMe
    // without OS page-cache bloat (<= max_cache_bytes host RAM).
    void open_safetensors_direct_nvme(
        const std::string& ple_safetensors_path,
        const PleHashParams& base_params,
        const DirectNvmeCacheConfig& base_cfg = DirectNvmeCacheConfig{}
    ) {
        close();
        PleHashParams p = base_params;

        std::ifstream f(ple_safetensors_path, std::ios::binary);
        if (!f) throw std::runtime_error("HostPleStore::open_safetensors_direct_nvme: cannot open " + ple_safetensors_path);
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (64ULL << 20)) {
            throw std::runtime_error("HostPleStore::open_safetensors_direct_nvme: invalid safetensors header length");
        }
        std::string hdr(static_cast<size_t>(hdr_len), '\0');
        f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
        if (!f) throw std::runtime_error("HostPleStore::open_safetensors_direct_nvme: truncated safetensors header");
        const uint64_t data_base = 8ULL + hdr_len;

        const std::string kPrefix = "model.language_model.layers.1.ple.ple_embedding.";
        detail::StTensorMeta ws_meta;
        if (detail::find_safetensors_entry(hdr, kPrefix + "ngram_embedding.weight_scale", ws_meta)) {
            f.seekg(static_cast<std::streamoff>(data_base + ws_meta.data_begin));
            if (ws_meta.dtype == "F32") {
                float v = 1.0f;
                f.read(reinterpret_cast<char*>(&v), 4);
                p.weight_scale = v;
            } else if (ws_meta.dtype == "BF16") {
                uint16_t bits = 0;
                f.read(reinterpret_cast<char*>(&bits), 2);
                uint32_t u = static_cast<uint32_t>(bits) << 16;
                std::memcpy(&p.weight_scale, &u, 4);
            }
        }
        f.close();

        std::vector<DirectNvmeTableDesc> tables(kPleShards);
        for (int s = 0; s < kPleShards; ++s) {
            detail::StTensorMeta m;
            std::string key = kPrefix + "ngram_embedding.shard_" + std::to_string(s) + ".weight";
            if (!detail::find_safetensors_entry(hdr, key, m)) {
                throw std::runtime_error("HostPleStore::open_safetensors_direct_nvme: missing shard " + key);
            }
            if (m.dtype != "F8_E4M3" || m.shape.size() != 2 || m.shape[1] != kPleFp8RowBytes) {
                throw std::runtime_error("HostPleStore::open_safetensors_direct_nvme: unexpected shape/dtype for " + key);
            }
            uint64_t rows = static_cast<uint64_t>(m.shape[0]);
            if (s == 0) p.shard_rows = rows;
            else if (rows != p.shard_rows) {
                throw std::runtime_error("HostPleStore::open_safetensors_direct_nvme: unequal shard rows in " + key);
            }
            tables[s] = DirectNvmeTableDesc{ple_safetensors_path, data_base + m.data_begin, rows};
        }
        p.total_rows = p.shard_rows * kPleShards;
        p.valid = true;

        DirectNvmeCacheConfig cfg = base_cfg;
        cfg.row_bytes = kPleFp8RowBytes;
        open_direct_nvme_tables(tables, cfg, p);
    }

    // Phase 3 (`PleStoreMode::DIRECT_NVME_CACHE`): Open flat sector-aligned `OPNG3v01` (or `OPNG3v1`) `.ple` file
    // (62 B/row `K=3` mul1 trellis for Flash-Next; optional `out_head_bias_f16` receives embedded F16 [16, 160] bias).
    // Wave F1: Reads header & optional head_bias via unbuffered FILE_FLAG_NO_BUFFERING on Windows so NTFS never
    // attaches a CcCache section to the 18+ GiB `.ple` file (avoids 14x initial overlapped ReadFile serialization!).
    void open_ng3_direct_nvme(
        const std::string& ple_path,
        const DirectNvmeCacheConfig& base_cfg = DirectNvmeCacheConfig{},
        std::vector<uint16_t>* out_head_bias_f16 = nullptr
    ) {
        close();
        uint8_t raw_hdr[512] = {};
        std::vector<uint8_t> unbuf_head;
        bool read_unbuffered = false;
#ifdef _WIN32
        {
            int wn = MultiByteToWideChar(CP_UTF8, 0, ple_path.data(), static_cast<int>(ple_path.size()), nullptr, 0);
            std::wstring wpath;
            if (wn > 0) {
                wpath.resize(static_cast<size_t>(wn));
                MultiByteToWideChar(CP_UTF8, 0, ple_path.data(), static_cast<int>(ple_path.size()), wpath.data(), wn);
            } else {
                int an = MultiByteToWideChar(CP_ACP, 0, ple_path.data(), static_cast<int>(ple_path.size()), nullptr, 0);
                if (an > 0) {
                    wpath.resize(static_cast<size_t>(an));
                    MultiByteToWideChar(CP_ACP, 0, ple_path.data(), static_cast<int>(ple_path.size()), wpath.data(), an);
                }
            }
            if (!wpath.empty()) {
                HANDLE h = CreateFileW(
                    wpath.c_str(),
                    GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    nullptr,
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING,
                    nullptr);
                if (h != INVALID_HANDLE_VALUE) {
                    constexpr size_t kHeadReadBytes = 8192; // Covers 512B header + 5120B head_bias (<= 8192)
                    void* abuf = _aligned_malloc(kHeadReadBytes, 4096);
                    if (abuf != nullptr) {
                        DWORD got = 0;
                        if (ReadFile(h, abuf, static_cast<DWORD>(kHeadReadBytes), &got, nullptr) && got >= sizeof(raw_hdr)) {
                            std::memcpy(raw_hdr, abuf, sizeof(raw_hdr));
                            unbuf_head.assign(static_cast<const uint8_t*>(abuf), static_cast<const uint8_t*>(abuf) + got);
                            read_unbuffered = true;
                        }
                        _aligned_free(abuf);
                    }
                    CloseHandle(h);
                }
            }
        }
#endif
        if (!read_unbuffered) {
            std::ifstream f(ple_path, std::ios::binary);
            if (!f) throw std::runtime_error("HostPleStore::open_ng3_direct_nvme: cannot open " + ple_path);
            f.read(reinterpret_cast<char*>(raw_hdr), sizeof(raw_hdr));
            if (!f) throw std::runtime_error("HostPleStore::open_ng3_direct_nvme: truncated header in " + ple_path);
        }

        PleHashParams p{};
        uint64_t data_offset = 0;
        uint64_t total_rows = 0;
        uint32_t row_bytes = 0;
        uint64_t ng3_hdr_crc = 0;

        if (std::memcmp(raw_hdr, kOpNg3Magic, 8) == 0) {
            OpNg3Header hdr{};
            std::memcpy(&hdr, raw_hdr, sizeof(hdr));
            if (hdr.version != kOpNg3Version) {
                throw std::runtime_error("HostPleStore::open_ng3_direct_nvme: unsupported OPNG3v01 version");
            }
            const uint64_t crc = ple_fnv1a_64(&hdr, offsetof(OpNg3Header, header_crc_fnv1a));
            if (hdr.header_crc_fnv1a != crc) {
                throw std::runtime_error("HostPleStore::open_ng3_direct_nvme: OPNG3v01 header CRC mismatch");
            }
            if (hdr.row_bytes == 0 || hdr.total_rows == 0 ||
                hdr.data_bytes != hdr.total_rows * static_cast<uint64_t>(hdr.row_bytes)) {
                throw std::runtime_error("HostPleStore::open_ng3_direct_nvme: invalid OPNG3v01 geometry");
            }
            p.eos = hdr.eos_token_id;
            p.shard_rows = hdr.shard_rows;
            p.total_rows = hdr.total_rows;
            for (int i = 0; i < 3; ++i) p.multipliers[i] = hdr.multipliers[i];
            for (int h = 0; h < kPleNgramHeads; ++h) {
                p.head_sizes[h] = hdr.head_sizes[h];
                p.head_offsets[h] = hdr.head_offsets[h];
            }
            p.valid = true;
            data_offset = hdr.data_offset;
            total_rows = hdr.total_rows;
            row_bytes = hdr.row_bytes;
            ng3_hdr_crc = hdr.header_crc_fnv1a;

            if (out_head_bias_f16 != nullptr) {
                out_head_bias_f16->clear();
                if (hdr.head_bias_bytes > 0 && (hdr.head_bias_bytes % sizeof(uint16_t)) == 0) {
                    out_head_bias_f16->resize(static_cast<size_t>(hdr.head_bias_bytes / sizeof(uint16_t)));
                    if (read_unbuffered && hdr.head_bias_offset + hdr.head_bias_bytes <= unbuf_head.size()) {
                        std::memcpy(
                            out_head_bias_f16->data(),
                            unbuf_head.data() + static_cast<size_t>(hdr.head_bias_offset),
                            static_cast<size_t>(hdr.head_bias_bytes));
                    } else {
                        std::ifstream f(ple_path, std::ios::binary);
                        if (!f) throw std::runtime_error("HostPleStore::open_ng3_direct_nvme: cannot reopen for head_bias");
                        f.seekg(static_cast<std::streamoff>(hdr.head_bias_offset));
                        f.read(reinterpret_cast<char*>(out_head_bias_f16->data()),
                               static_cast<std::streamsize>(hdr.head_bias_bytes));
                        if (!f) throw std::runtime_error("HostPleStore::open_ng3_direct_nvme: truncated head_bias");
                    }
                }
            }
        } else if (std::memcmp(raw_hdr, kOpPleNg3MagicV1, 8) == 0) {
            OpPleNg3HeaderV1 hdr{};
            std::memcpy(&hdr, raw_hdr, sizeof(hdr));
            if (hdr.version != kOpNg3Version) {
                throw std::runtime_error("HostPleStore::open_ng3_direct_nvme: unsupported OPNG3v1 version");
            }
            const uint64_t crc = ple_fnv1a_64(&hdr, offsetof(OpPleNg3HeaderV1, header_crc_fnv1a));
            if (hdr.header_crc_fnv1a != crc) {
                throw std::runtime_error("HostPleStore::open_ng3_direct_nvme: OPNG3v1 header CRC mismatch");
            }
            if (hdr.row_bytes == 0 || hdr.total_rows == 0 ||
                hdr.data_bytes != hdr.total_rows * static_cast<uint64_t>(hdr.row_bytes)) {
                throw std::runtime_error("HostPleStore::open_ng3_direct_nvme: invalid OPNG3v1 geometry");
            }
            p.eos = hdr.eos_token_id;
            p.shard_rows = hdr.shard_rows;
            p.total_rows = hdr.total_rows;
            for (int i = 0; i < 3; ++i) p.multipliers[i] = hdr.multipliers[i];
            for (int h = 0; h < kPleNgramHeads; ++h) {
                p.head_sizes[h] = hdr.head_sizes[h];
                p.head_offsets[h] = hdr.head_offsets[h];
            }
            p.valid = true;
            data_offset = hdr.data_offset;
            total_rows = hdr.total_rows;
            row_bytes = hdr.row_bytes;
            ng3_hdr_crc = hdr.header_crc_fnv1a;
            if (out_head_bias_f16 != nullptr) out_head_bias_f16->clear();
        } else {
            throw std::runtime_error("HostPleStore::open_ng3_direct_nvme: unrecognized magic in " + ple_path);
        }

        DirectNvmeCacheConfig cfg = base_cfg;
        cfg.row_bytes = static_cast<size_t>(row_bytes);
        // For compact 62B ng3 rows, 16 KiB max read span covers 264 contiguous rows while keeping
        // per-lane I/O buffers 4x smaller and L2-cache resident (2 MiB total @ QD=128 vs 8 MiB).
        if (cfg.row_bytes <= 256 && cfg.coalesce_max_bytes == 65536) {
            cfg.coalesce_max_bytes = 16384;
        }
        // If explicit RAM-resident opt-in is requested with a smaller default budget, expand budget to cover the table
        const uint64_t data_bytes_need = total_rows * static_cast<uint64_t>(row_bytes);
        if (cfg.allow_full_ram_resident && static_cast<uint64_t>(cfg.max_cache_bytes) < data_bytes_need) {
            cfg.max_cache_bytes = static_cast<size_t>(data_bytes_need);
        }
        open_direct_nvme(ple_path, data_offset, total_rows, cfg, p);
        backing_header_crc_ = ng3_hdr_crc;
        backing_is_euclid_  = true;
    }

    // Wave F2 Opt-In Full-RAM Resident `OPNG3v01`/`OPNG3v1` loader:
    // Preloads the entire flat `ng3` table into host RAM via multi-threaded unbuffered IOCP sequential read
    // (~6.4 GB/s -> ~3.0s for 18.48 GiB, zero OS page-cache bloat) for 0.7 us T=1 / 3.9 us B-1=7 RAM hits!
    void open_ng3_ram_resident(
        const std::string& ple_path,
        const DirectNvmeCacheConfig& base_cfg = DirectNvmeCacheConfig{},
        std::vector<uint16_t>* out_head_bias_f16 = nullptr
    ) {
        DirectNvmeCacheConfig cfg = base_cfg;
        cfg.allow_full_ram_resident = true;
        open_ng3_direct_nvme(ple_path, cfg, out_head_bias_f16);
    }

    // Phase 3 (`PleStoreMode::DIRECT_NVME_CACHE`): Open raw 128-shard `ngram_embedding.safetensors` (`I16 [R, 31]` = 62 B/row)
    // directly off NVMe with zero repacking and zero OS page-cache bloat!
    void open_safetensors_ng3_direct_nvme(
        const std::string& ple_safetensors_path,
        const PleHashParams& base_params = PleHashParams{},
        const DirectNvmeCacheConfig& base_cfg = DirectNvmeCacheConfig{}
    ) {
        close();
        PleHashParams p = base_params;

        std::ifstream f(ple_safetensors_path, std::ios::binary);
        if (!f) throw std::runtime_error("HostPleStore::open_safetensors_ng3_direct_nvme: cannot open " + ple_safetensors_path);
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (64ULL << 20)) {
            throw std::runtime_error("HostPleStore::open_safetensors_ng3_direct_nvme: invalid safetensors header length");
        }
        std::string hdr(static_cast<size_t>(hdr_len), '\0');
        f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
        if (!f) throw std::runtime_error("HostPleStore::open_safetensors_ng3_direct_nvme: truncated safetensors header");
        f.close();
        const uint64_t data_base = 8ULL + hdr_len;

        const std::string kPrefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
        std::vector<DirectNvmeTableDesc> tables(kPleShards);
        size_t detected_row_bytes = 0;
        for (int s = 0; s < kPleShards; ++s) {
            detail::StTensorMeta m;
            std::string key = kPrefix + "shard_" + std::to_string(s) + ".weight";
            if (!detail::find_safetensors_entry(hdr, key, m)) {
                key = "ngram_embedding.shard_" + std::to_string(s) + ".weight";
                if (!detail::find_safetensors_entry(hdr, key, m)) {
                    key = "shard_" + std::to_string(s) + ".weight";
                    if (!detail::find_safetensors_entry(hdr, key, m)) {
                        throw std::runtime_error("HostPleStore::open_safetensors_ng3_direct_nvme: missing shard " + std::to_string(s));
                    }
                }
            }
            if (m.shape.size() != 2 || m.shape[0] <= 0 || m.shape[1] <= 0) {
                throw std::runtime_error("HostPleStore::open_safetensors_ng3_direct_nvme: unexpected shape for " + key);
            }
            const uint64_t rows = static_cast<uint64_t>(m.shape[0]);
            const uint64_t nbytes = m.data_end - m.data_begin;
            if (rows == 0 || (nbytes % rows) != 0) {
                throw std::runtime_error("HostPleStore::open_safetensors_ng3_direct_nvme: misaligned byte span for " + key);
            }
            const size_t rb = static_cast<size_t>(nbytes / rows);
            if (s == 0) {
                p.shard_rows = rows;
                detected_row_bytes = rb;
            } else if (rows != p.shard_rows || rb != detected_row_bytes) {
                throw std::runtime_error("HostPleStore::open_safetensors_ng3_direct_nvme: unequal shard geometry in " + key);
            }
            tables[s] = DirectNvmeTableDesc{ple_safetensors_path, data_base + m.data_begin, rows};
        }
        p.total_rows = p.shard_rows * kPleShards;
        p.valid = true;

        DirectNvmeCacheConfig cfg = base_cfg;
        cfg.row_bytes = detected_row_bytes;
        open_direct_nvme_tables(tables, cfg, p);
    }

    // Batch arbitrary-stride row fetch (`DIRECT_NVME_CACHE` / `RAM_RESIDENT_NG3` primary path; also resident/mmap/DF11!)
    void fetch_rows(const uint64_t* row_ids, int count, void* dst_pinned_or_host) const {
        if (count <= 0) return;
        if (uses_nvme_store()) {
            nvme_store_.fetch_rows(row_ids, count, dst_pinned_or_host);
            return;
        }
        auto* dst = static_cast<uint8_t*>(dst_pinned_or_host);
        if (host_hot_tier_.enabled() || host_zipf_cache_.enabled()) {
            fetch_fp8_rows_with_host_zipf(row_ids, static_cast<size_t>(count), dst, nullptr, /*force_serial=*/false);
            return;
        }
        if (mode_ == HostPleStorageMode::DF11_FP8) {
            decode_df11_batch_pipelined(row_ids, static_cast<size_t>(count), dst);
            return;
        }
        const uint64_t sr = params_.shard_rows;
        const size_t rb = row_bytes_;
        const size_t n_shards = shard_base_.size();
        for (int i = 0; i < count; ++i) {
            const uint64_t r = row_ids[i];
            const uint64_t sh = r / sr;
            const uint64_t lo = r - sh * sr;
            if (sh >= n_shards || shard_base_[static_cast<size_t>(sh)] == nullptr || lo >= sr) {
                throw std::out_of_range("HostPleStore::fetch_rows: row/shard out of bounds");
            }
            std::memcpy(dst + static_cast<size_t>(i) * rb, shard_base_[static_cast<size_t>(sh)] + lo * rb, rb);
        }
    }

    void fetch_rows_skip_hot_tier(const uint64_t* row_ids, int count, void* dst_pinned_or_host) const {
        if (count <= 0) return;
        if (uses_nvme_store()) {
            nvme_store_.fetch_rows_skip_hot_tier(row_ids, count, dst_pinned_or_host);
            return;
        }
        fetch_rows(row_ids, count, dst_pinned_or_host);
    }

    // Double-buffered async pinned H2D row fetch (`DIRECT_NVME_CACHE` / `RAM_RESIDENT_NG3` mode)
    void fetch_rows_async_h2d(
        const uint64_t* row_ids,
        int count,
        void* d_dst,
        cudaStream_t stream = nullptr
    ) const {
        if (count <= 0) return;
        if (!uses_nvme_store()) {
            throw std::logic_error("HostPleStore::fetch_rows_async_h2d: requires DIRECT_NVME_CACHE or RAM_RESIDENT_NG3 mode");
        }
        nvme_store_.fetch_rows_async_h2d(row_ids, count, d_dst, stream);
    }

    // In-memory DF11 loader for self-contained unit tests
    void open_from_memory_df11(
        const PleHashParams& p,
        const uint8_t huff_lens[16],
        const uint8_t* sm_data,
        const uint64_t* sb_byte_off,
        const uint8_t* row_len_bytes,
        const uint8_t* exp_stream,
        size_t exp_stream_bytes
    ) {
        close();
        params_ = p;
        params_.valid = true;
        build_df11_huff_luts(huff_lens, df11_lut_, df11_lut_sym_, df11_lut_len_);
        std::memcpy(df11_huff_lens_, huff_lens, 16);

        const size_t total_rows = static_cast<size_t>(params_.total_rows);
        const size_t n_sb = (total_rows + kPleDf11SuperblockRows - 1ULL) / kPleDf11SuperblockRows;
        auto align4k = [](size_t v) -> size_t { return (v + 4095ULL) & ~4095ULL; };
        const size_t sm_bytes = total_rows * static_cast<size_t>(kPleDf11SmRowBytes);
        const size_t sb_bytes = n_sb * sizeof(uint64_t);
        const size_t rl_bytes = total_rows;
        const size_t exp_padded = exp_stream_bytes + static_cast<size_t>(kPleDf11ExpTailPad);

        const size_t off_sm  = 0;
        const size_t off_sb  = align4k(sm_bytes);
        const size_t off_rl  = align4k(off_sb + sb_bytes);
        const size_t off_exp = align4k(off_rl + rl_bytes);
        const size_t total_alloc = align4k(off_exp + exp_padded);

        constexpr size_t kAlign = 4096;
#ifdef _WIN32
        df11_buf_ = _aligned_malloc(total_alloc, kAlign);
#else
        if (posix_memalign(&df11_buf_, kAlign, total_alloc) != 0) df11_buf_ = nullptr;
#endif
        if (!df11_buf_) throw std::runtime_error("HostPleStore::open_from_memory_df11: allocation failed");
        df11_bytes_ = total_alloc;
        auto* base = static_cast<uint8_t*>(df11_buf_);
        std::memcpy(base + off_sm, sm_data, sm_bytes);
        std::memcpy(base + off_sb, sb_byte_off, sb_bytes);
        std::memcpy(base + off_rl, row_len_bytes, rl_bytes);
        std::memcpy(base + off_exp, exp_stream, exp_stream_bytes);
        std::memset(base + off_exp + exp_stream_bytes, 0, kPleDf11ExpTailPad);

        df11_sm_        = base + off_sm;
        df11_sb_off_    = reinterpret_cast<const uint64_t*>(base + off_sb);
        df11_row_len_   = base + off_rl;
        df11_exp_       = base + off_exp;
        df11_exp_bytes_ = exp_stream_bytes;
        df11_n_sb_      = n_sb;
        int4_           = false;
        row_bytes_      = kPleFp8RowBytes;
        mode_           = HostPleStorageMode::DF11_FP8;
        backing_header_crc_ = 0ULL;
        backing_is_euclid_  = false;
    }

    // Stage-1 helper: resolve `sm_ptr` and `exp_ptr` for a single DF11 row (bit-exact offset arithmetic!)
    inline void resolve_df11_row_ptrs(
        uint64_t row_id,
        const uint8_t*& out_sm,
        const uint8_t*& out_exp
    ) const noexcept {
        const uint64_t sb = row_id >> 4;
        const uint64_t base_r = sb << 4;
        uint64_t byte_off = df11_sb_off_[sb];
        const uint8_t* rlens = df11_row_len_ + base_r;
        const uint32_t rem = static_cast<uint32_t>(row_id & 15ULL);
        for (uint32_t k = 0; k < rem; ++k) {
            byte_off += rlens[k];
        }
        out_sm  = df11_sm_ + row_id * static_cast<uint64_t>(kPleDf11SmRowBytes);
        out_exp = df11_exp_ + byte_off;
    }

    // Stage-2 helper: tightly unrolled branchless 64-bit LSB-first DFloat11 decode from pre-resolved pointers!
    inline void decode_df11_ptrs_to_fp8(
        const uint8_t* sm,
        const uint8_t* p,
        uint8_t* dst_128
    ) const noexcept {
        const uint16_t* lut = df11_lut_;
        uint32_t bit_off = 0;

        for (int j = 0; j < 32; ++j) {
            uint64_t w;
            std::memcpy(&w, p, 8);
            w >>= bit_off;

            const uint16_t e0 = lut[w & 0xFFu];
            const uint32_t l0 = e0 >> 8;
            w >>= l0;

            const uint16_t e1 = lut[w & 0xFFu];
            const uint32_t l1 = e1 >> 8;
            w >>= l1;

            const uint16_t e2 = lut[w & 0xFFu];
            const uint32_t l2 = e2 >> 8;
            w >>= l2;

            const uint16_t e3 = lut[w & 0xFFu];
            const uint32_t l3 = e3 >> 8;

            bit_off += l0 + l1 + l2 + l3;
            p += (bit_off >> 3);
            bit_off &= 7u;

            const uint8_t sm0 = sm[2 * j + 0];
            const uint8_t sm1 = sm[2 * j + 1];
            const uint32_t out4 =
                  static_cast<uint32_t>(kPleDf11Sm4Base[sm0 & 0x0Fu] | (e0 & 0xFFu))
                | (static_cast<uint32_t>(kPleDf11Sm4Base[sm0 >> 4]    | (e1 & 0xFFu)) << 8)
                | (static_cast<uint32_t>(kPleDf11Sm4Base[sm1 & 0x0Fu] | (e2 & 0xFFu)) << 16)
                | (static_cast<uint32_t>(kPleDf11Sm4Base[sm1 >> 4]    | (e3 & 0xFFu)) << 24);
            std::memcpy(dst_128 + j * 4, &out4, 4);
        }
    }

    // Tightly unrolled branchless 64-bit LSB-first DFloat11 row decode -> exact 128B FP8 E4M3 (100% bit-exact!)
    inline void decode_df11_row_to_fp8(uint64_t row_id, uint8_t* dst_128) const noexcept {
        const uint8_t* sm = nullptr;
        const uint8_t* p  = nullptr;
        resolve_df11_row_ptrs(row_id, sm, p);
        decode_df11_ptrs_to_fp8(sm, p, dst_128);
    }

    // Runtime configuration for Wave M1 low-latency DF11 MT decode pool (env-initialized on first use:
    //   OPTC_PLE_DF11_MT_DECODE   (default true)
    //   OPTC_PLE_DF11_MT_THREADS  (default 6, clamped [1..16])
    //   OPTC_PLE_DF11_MT_MIN_ROWS (default 16)
    //   OPTC_PLE_DF11_MT_SPIN_ITERS (default 4000))
    void configure_df11_mt_decode(
        bool enabled,
        size_t threads,
        size_t min_rows = kDefaultDf11MtMinRows
    ) const {
        ensure_df11_mt_config();
        const size_t clamped_threads = std::max<size_t>(1, std::min<size_t>(threads, kMaxDf11MtThreads));
        const size_t clamped_min_rows = std::max<size_t>(1, min_rows);
        if (!enabled || clamped_threads <= 1 || clamped_threads != df11_pool_active_threads_) {
            stop_df11_pool();
        }
        df11_mt_enabled_ = enabled;
        df11_mt_threads_ = clamped_threads;
        df11_mt_min_rows_ = clamped_min_rows;
    }

    bool df11_mt_decode_enabled() const noexcept {
        ensure_df11_mt_config();
        return df11_mt_enabled_;
    }
    size_t df11_mt_threads() const noexcept {
        ensure_df11_mt_config();
        return df11_mt_threads_;
    }
    size_t df11_mt_min_rows() const noexcept {
        ensure_df11_mt_config();
        return df11_mt_min_rows_;
    }

    // 2-Stage `_mm_prefetch` DF11 batch decoder (serial core):
    //   Pass 1: prefetches `sb_byte_off` + `row_len_bytes` 4 rows ahead while resolving `(sm_ptr, exp_ptr)`
    //           and priming early prefetches on the first 4 `(sm_ptr, exp_ptr)` rows!
    //   Pass 2: prefetches `sm_ptr` + `exp_ptr` (+64B cacheline) 4 rows ahead while running bit-exact decode!
    // Processes in L1-hot 256-row tiles on the stack (zero heap allocation for any batch size!).
    void decode_df11_batch_pipelined_serial(
        const uint64_t* row_ids,
        size_t cnt,
        uint8_t* dst_fp8,
        const int32_t* dst_row_indices = nullptr
    ) const {
        if (cnt == 0) return;
        const uint64_t tr = params_.total_rows;
        constexpr size_t kTile = 256;
        constexpr size_t kPre  = 4;
        const uint8_t* sm_ptrs[kTile];
        const uint8_t* exp_ptrs[kTile];

        for (size_t base = 0; base < cnt; base += kTile) {
            const size_t m = std::min(kTile, cnt - base);
            const uint64_t* rids = row_ids + base;

            // Pass 1: resolve (sm_ptr, exp_ptr) with 4-ahead prefetch on sb_byte_off & row_len_bytes
            const size_t pe1 = std::min(m, kPre);
            for (size_t i = 0; i < pe1; ++i) {
                const uint64_t r = rids[i];
                if (r < tr) {
                    OPTC_PREFETCH(df11_sb_off_ + (r >> 4));
                    OPTC_PREFETCH(df11_row_len_ + (r & ~15ULL));
                }
            }
            for (size_t i = 0; i < m; ++i) {
                if (i + kPre < m) {
                    const uint64_t rn = rids[i + kPre];
                    if (rn < tr) {
                        OPTC_PREFETCH(df11_sb_off_ + (rn >> 4));
                        OPTC_PREFETCH(df11_row_len_ + (rn & ~15ULL));
                    }
                }
                const uint64_t r = rids[i];
                if (r >= tr) {
                    throw std::out_of_range("HostPleStore::decode_df11_batch_pipelined: row out of bounds");
                }
                resolve_df11_row_ptrs(r, sm_ptrs[i], exp_ptrs[i]);
                if (i < kPre) {
                    OPTC_PREFETCH(sm_ptrs[i]);
                    OPTC_PREFETCH(exp_ptrs[i]);
                    OPTC_PREFETCH(exp_ptrs[i] + 64);
                }
            }

            // Pass 2: decode with 4-ahead prefetch on sm_ptr & exp_ptr
            for (size_t i = 0; i < m; ++i) {
                if (i + kPre < m) {
                    OPTC_PREFETCH(sm_ptrs[i + kPre]);
                    OPTC_PREFETCH(exp_ptrs[i + kPre]);
                    OPTC_PREFETCH(exp_ptrs[i + kPre] + 64);
                }
                const size_t dst_slot = (dst_row_indices != nullptr)
                    ? static_cast<size_t>(dst_row_indices[base + i])
                    : (base + i);
                decode_df11_ptrs_to_fp8(
                    sm_ptrs[i], exp_ptrs[i],
                    dst_fp8 + dst_slot * static_cast<size_t>(kPleFp8RowBytes));
            }
        }
    }

    // Wave M1: Multi-threaded DF11 batch decoder using persistent spin-then-park worker pool
    // (100% bit-exact vs `decode_df11_batch_pipelined_serial`, zero heap alloc per call, exception-safe).
    void decode_df11_batch_pipelined(
        const uint64_t* row_ids,
        size_t cnt,
        uint8_t* dst_fp8,
        const int32_t* dst_row_indices = nullptr
    ) const {
        if (cnt == 0) return;
        ensure_df11_mt_config();
        const size_t nt = df11_mt_threads_;
        if (!df11_mt_enabled_ || nt <= 1 || cnt < df11_mt_min_rows_) {
            decode_df11_batch_pipelined_serial(row_ids, cnt, dst_fp8, dst_row_indices);
            return;
        }

        // Guard against concurrent callers (e.g. external multi-threading): fallback cleanly to serial
        bool expected = false;
        if (!df11_sync_.busy.compare_exchange_strong(
                expected, true, std::memory_order_acquire, std::memory_order_relaxed)) {
            decode_df11_batch_pipelined_serial(row_ids, cnt, dst_fp8, dst_row_indices);
            return;
        }
        struct BusyGuard {
            std::atomic<bool>& flag;
            ~BusyGuard() noexcept { flag.store(false, std::memory_order_release); }
        } busy_guard{df11_sync_.busy};

        ensure_df11_pool(nt);

        df11_job_.row_ids         = row_ids;
        df11_job_.dst_row_indices = dst_row_indices;
        df11_job_.dst_fp8         = dst_fp8;
        df11_job_.cnt             = cnt;
        df11_job_.n_threads       = nt;
        df11_sync_.has_exception.store(false, std::memory_order_relaxed);
        df11_sync_.remaining.store(nt - 1, std::memory_order_relaxed);

        // Publish job epoch (seq_cst) before checking sleeping count (Dekker protocol: zero lost wakeups!)
        df11_job_.epoch.fetch_add(1, std::memory_order_seq_cst);
        if (df11_sync_.sleeping.load(std::memory_order_seq_cst) > 0) {
            {
                std::lock_guard<std::mutex> lk(df11_mu_);
            }
            df11_cv_.notify_all();
        }

        std::exception_ptr main_ex = nullptr;
        const size_t e0 = cnt / nt;
        if (e0 > 0) {
            try {
                decode_df11_batch_pipelined_serial(row_ids, e0, dst_fp8, dst_row_indices);
            } catch (...) {
                main_ex = std::current_exception();
            }
        }

        // Spin-wait for all workers to finish (caller never sleeps on CV; workers always decrement remaining)
        while (df11_sync_.remaining.load(std::memory_order_acquire) != 0) {
            OPTC_CPU_PAUSE();
        }

        std::exception_ptr ex = main_ex;
        if (df11_sync_.has_exception.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(df11_mu_);
            if (!ex) ex = df11_ex_;
            df11_ex_ = nullptr;
        }
        if (ex) std::rethrow_exception(ex);
    }

    // Unified single-row exact 128B FP8 fetch (works for DF11_FP8, MMAP_FP8, DIRECT_NVME_CACHE, and RAM_RESIDENT_NG3!)
    inline void fetch_fp8_row(uint64_t row_id, uint8_t* dst_128) const {
        if (uses_nvme_store()) {
            if (row_bytes_ != static_cast<size_t>(kPleFp8RowBytes)) {
                throw std::logic_error("HostPleStore::fetch_fp8_row: nvme store row_bytes != 128");
            }
            nvme_store_.fetch_rows(&row_id, 1, dst_128);
            return;
        }
        if (host_hot_tier_.enabled()) {
            if (host_hot_tier_.lookup_and_copy(row_id, dst_128)) {
                stat_host_hot_hits_.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            stat_host_hot_misses_.fetch_add(1, std::memory_order_relaxed);
        }
        if (host_zipf_cache_.enabled()) {
            if (host_zipf_cache_.lookup_and_copy(row_id, dst_128)) return;
            fetch_fp8_row_uncached(row_id, dst_128);
            host_zipf_cache_.insert_row(row_id, dst_128, /*init_ref=*/0u);
            return;
        }
        fetch_fp8_row_uncached(row_id, dst_128);
    }

    // Deterministic 64-bit FNV-1a backing-table identity digest (matches `pack_ple_hot_tier.py`)
    uint64_t compute_source_identity_fnv1a() const {
        if (uses_nvme_store()) {
            return nvme_store_.compute_source_identity_fnv1a(backing_header_crc_);
        }
        if (int4_ || !params_.valid || params_.total_rows == 0) {
            throw std::logic_error("HostPleStore::compute_source_identity_fnv1a: requires FP8/DF11 or Direct-NVMe store");
        }
        uint64_t rids[16];
        ple_source_identity_sample_rows(params_.total_rows, rids);
        uint8_t sample[16 * kPleFp8RowBytes];
        fetch_fp8_rows_uncached(rids, 16, sample, nullptr, /*force_serial=*/true);
        return ple_compute_source_identity_fnv1a(
            backing_header_crc_, params_.total_rows, static_cast<uint32_t>(kPleFp8RowBytes), sample);
    }

    uint64_t backing_header_crc() const noexcept { return backing_header_crc_; }
    bool backing_is_euclid() const noexcept { return backing_is_euclid_; }

    // Contiguous Pre-Hashed Zipf-Hot Tier (`OPZHv001`) attachment for DF11/FP8 OR Direct-NVMe NG3!
    void load_zipf_hot_tier(const std::string& hot_path) {
        if (uses_nvme_store()) {
            nvme_store_.load_zipf_hot_tier(hot_path, &params_, backing_is_euclid_, backing_header_crc_);
            return;
        }
        if (int4_) {
            throw std::logic_error("HostPleStore::load_zipf_hot_tier: requires FP8/DF11 or Direct-NVMe store");
        }
        if (!params_.valid) {
            throw std::logic_error("HostPleStore::load_zipf_hot_tier: backing PleHashParams invalid");
        }
        const uint64_t expected_identity = compute_source_identity_fnv1a();
        host_hot_tier_.load_file(
            hot_path, &params_, kPleFp8RowBytes, backing_is_euclid_ ? 1 : 0, expected_identity);
        stat_host_hot_hits_.store(0, std::memory_order_relaxed);
        stat_host_hot_misses_.store(0, std::memory_order_relaxed);
    }

    void open_zipf_hot_tier_from_memory(
        const uint32_t* row_ids,
        const uint8_t* rows_data,
        size_t num_hot_rows
    ) {
        if (uses_nvme_store()) {
            nvme_store_.open_zipf_hot_tier_from_memory(row_ids, rows_data, num_hot_rows);
            return;
        }
        if (int4_) {
            throw std::logic_error("HostPleStore::open_zipf_hot_tier_from_memory: requires FP8/DF11 or Direct-NVMe store");
        }
        host_hot_tier_.open_from_memory(row_ids, rows_data, num_hot_rows, kPleFp8RowBytes, params_.total_rows);
        stat_host_hot_hits_.store(0, std::memory_order_relaxed);
        stat_host_hot_misses_.store(0, std::memory_order_relaxed);
    }

    void clear_zipf_hot_tier() noexcept {
        if (uses_nvme_store()) {
            nvme_store_.clear_zipf_hot_tier();
            return;
        }
        host_hot_tier_.close();
        stat_host_hot_hits_.store(0, std::memory_order_relaxed);
        stat_host_hot_misses_.store(0, std::memory_order_relaxed);
    }

    bool has_zipf_hot_tier() const noexcept {
        return uses_nvme_store() ? nvme_store_.has_zipf_hot_tier() : host_hot_tier_.enabled();
    }

    const PleZipfHotTable& zipf_hot_tier() const noexcept {
        return uses_nvme_store() ? nvme_store_.zipf_hot_tier() : host_hot_tier_;
    }

    PleZipfHotStats zipf_hot_stats() const noexcept {
        PleZipfHotStats st{};
        if (uses_nvme_store()) {
            const auto ns = nvme_store_.stats();
            st.hits            = ns.hot_tier_hits;
            st.misses          = ns.hot_tier_misses;
            st.hot_rows        = ns.hot_tier_rows;
            st.ht_cap          = nvme_store_.zipf_hot_tier().ht_cap();
            st.row_bytes       = nvme_store_.zipf_hot_tier().row_bytes();
            st.allocated_bytes = ns.hot_tier_bytes;
            st.load_ms         = ns.hot_tier_load_ms;
            st.active          = ns.hot_tier_active;
            return st;
        }
        st.hits            = stat_host_hot_hits_.load(std::memory_order_relaxed);
        st.misses          = stat_host_hot_misses_.load(std::memory_order_relaxed);
        st.hot_rows        = host_hot_tier_.num_hot_rows();
        st.ht_cap          = host_hot_tier_.ht_cap();
        st.row_bytes       = host_hot_tier_.row_bytes();
        st.allocated_bytes = host_hot_tier_.allocated_bytes();
        st.load_ms         = host_hot_tier_.load_ms();
        st.active          = host_hot_tier_.enabled();
        return st;
    }

    void reset_zipf_hot_stats() const noexcept {
        if (uses_nvme_store()) {
            nvme_store_.reset_hot_tier_stats();
        }
        stat_host_hot_hits_.store(0, std::memory_order_relaxed);
        stat_host_hot_misses_.store(0, std::memory_order_relaxed);
    }

    // Track A A9: Low-RAM (<128 MB) Zipf-Pinned Host L1 Cache API for DF11_FP8 / MMAP_FP8
    void enable_host_zipf_cache(size_t budget_bytes, bool try_mlock = true) {
        stop_host_zipf_bg_warm();
        if (int4_ || uses_nvme_store()) {
            throw std::logic_error("HostPleStore::enable_host_zipf_cache: requires DF11_FP8 or MMAP_FP8 store");
        }
        host_zipf_cache_.init(budget_bytes, params_.total_rows, /*req_shards=*/64, try_mlock);
    }

    void disable_host_zipf_cache() noexcept {
        stop_host_zipf_bg_warm();
        host_zipf_cache_.free();
    }

    bool has_host_zipf_cache() const noexcept { return host_zipf_cache_.enabled(); }
    PleHostZipfStats host_zipf_stats() const noexcept { return host_zipf_cache_.stats(); }
    void reset_host_zipf_stats() const noexcept { host_zipf_cache_.reset_stats(); }

    size_t warm_host_zipf_rows(
        const uint64_t* row_ids,
        size_t count,
        bool pin_rows = true,
        const std::atomic<bool>* cancel_flag = nullptr
    ) const {
        if (!host_zipf_cache_.enabled() || row_ids == nullptr || count == 0) return 0;
        const uint8_t ref = pin_rows ? PleHostZipfCache::kPinnedClockRef : uint8_t{2};
        const size_t cap_limit = std::min(count, host_zipf_cache_.capacity_rows());
        constexpr size_t kChunk = 1024;
        std::vector<uint64_t> miss_rids;
        miss_rids.reserve(kChunk);
        std::vector<uint8_t> tmp_fp8;
        size_t warmed = 0;

        for (size_t off = 0; off < cap_limit; off += kChunk) {
            if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire)) break;
            const size_t take = std::min(kChunk, cap_limit - off);
            miss_rids.clear();
            for (size_t i = 0; i < take; ++i) {
                const uint64_t rid = row_ids[off + i];
                if (rid >= params_.total_rows) continue;
                if (!host_zipf_cache_.contains_and_bump(rid, ref)) {
                    miss_rids.push_back(rid);
                }
            }
            if (miss_rids.empty()) continue;
            tmp_fp8.resize(miss_rids.size() * static_cast<size_t>(kPleFp8RowBytes));
            fetch_fp8_rows_uncached(miss_rids.data(), miss_rids.size(), tmp_fp8.data(), nullptr, /*force_serial=*/true);
            for (size_t i = 0; i < miss_rids.size(); ++i) {
                host_zipf_cache_.insert_row(miss_rids[i], tmp_fp8.data() + i * kPleFp8RowBytes, ref);
            }
            warmed += miss_rids.size();
        }
        host_zipf_cache_.note_warmed(warmed);
        return warmed;
    }

    size_t warm_host_zipf_vocab(
        const int32_t* hot_tokens = nullptr,
        size_t n_tokens = 256,
        const int32_t* hot_prev_tokens = nullptr,
        size_t n_prev = 0,
        bool pin_rows = true,
        size_t max_rows = 0,
        const std::atomic<bool>* cancel_flag = nullptr
    ) const {
        if (!host_zipf_cache_.enabled() || !params_.valid || n_tokens == 0) return 0;
        const size_t row_cap = (max_rows > 0)
            ? std::min(max_rows, host_zipf_cache_.capacity_rows())
            : std::min<size_t>(262144ULL, std::max<size_t>(1024ULL, host_zipf_cache_.capacity_rows() / 4ULL));
        auto rids = build_zipf_vocab_row_ids(
            params_, hot_tokens, n_tokens, hot_prev_tokens, n_prev, /*use_euclid_mod=*/false, row_cap, cancel_flag);
        return warm_host_zipf_rows(rids.data(), rids.size(), pin_rows, cancel_flag);
    }

    void start_background_warm_host_zipf_vocab(
        std::vector<int32_t> hot_tokens = {},
        std::vector<int32_t> hot_prev_tokens = {},
        bool pin_rows = true,
        size_t max_rows = 0
    ) {
        stop_host_zipf_bg_warm();
        if (!host_zipf_cache_.enabled() || !params_.valid) return;
        host_zipf_bg_warm_stop_.store(false, std::memory_order_release);
        host_zipf_bg_warm_thread_ = std::thread(
            [this, toks = std::move(hot_tokens), prevs = std::move(hot_prev_tokens), pin_rows, max_rows]() {
#ifdef _WIN32
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
                try {
                    const int32_t* tp = toks.empty() ? nullptr : toks.data();
                    const size_t   nt = toks.empty() ? 256ULL : toks.size();
                    const int32_t* pp = prevs.empty() ? nullptr : prevs.data();
                    const size_t   np = prevs.size();
                    warm_host_zipf_vocab(tp, nt, pp, np, pin_rows, max_rows, &host_zipf_bg_warm_stop_);
                } catch (...) {
                    // Best-effort background warmup; never terminate process
                }
            });
    }

    void stop_host_zipf_bg_warm() noexcept {
        host_zipf_bg_warm_stop_.store(true, std::memory_order_release);
        if (host_zipf_bg_warm_thread_.joinable()) {
            host_zipf_bg_warm_thread_.join();
        }
        host_zipf_bg_warm_stop_.store(false, std::memory_order_relaxed);
    }

    // Batch-prewarm PleVramZipfCache with frequency-ordered vocab unigrams + bigrams
    size_t prewarm_vram_zipf_vocab(
        const int32_t* hot_tokens = nullptr,
        size_t n_tokens = 256,
        const int32_t* hot_prev_tokens = nullptr,
        size_t n_prev = 0,
        size_t max_rows = 0,
        cudaStream_t st = nullptr
    ) {
        if (!vram_cache_.enabled() || !params_.valid || n_tokens == 0) return 0;
        const size_t row_cap = (max_rows > 0)
            ? std::min(max_rows, vram_cache_.total_slots() / 4ULL)
            : std::min<size_t>(131072ULL, std::max<size_t>(1024ULL, vram_cache_.total_slots() / 8ULL));
        auto rids = build_zipf_vocab_row_ids(
            params_, hot_tokens, n_tokens, hot_prev_tokens, n_prev, /*use_euclid_mod=*/false, row_cap);
        return prewarm_hot_rows(rids, st);
    }

    // Item #5 VRAM Zipf Hot-Row Cache integration on HostPleStore
    void enable_vram_cache(size_t cache_mb, cudaStream_t st = nullptr) {
        if (int4_) {
            throw std::logic_error("HostPleStore::enable_vram_cache: VRAM cache requires FP8 or DF11_FP8 store");
        }
        vram_cache_.init(cache_mb, st);
    }

    void enable_vram_cache_sets(size_t n_sets, bool allocate_device = true, cudaStream_t st = nullptr) {
        if (int4_) {
            throw std::logic_error("HostPleStore::enable_vram_cache_sets: VRAM cache requires FP8 or DF11_FP8 store");
        }
        vram_cache_.init_sets(n_sets, allocate_device, st);
    }

    void disable_vram_cache() { vram_cache_.free(); }
    bool has_vram_cache() const noexcept { return vram_cache_.enabled(); }
    PleVramZipfCache& vram_cache() noexcept { return vram_cache_; }
    const PleVramZipfCache& vram_cache() const noexcept { return vram_cache_; }
    const PleVramCacheStats& vram_cache_stats() const noexcept { return vram_cache_.stats(); }

    size_t prewarm_hot_rows(const std::vector<uint64_t>& hot_row_ids, cudaStream_t st = nullptr) {
        return vram_cache_.prewarm_hot_rows(
            hot_row_ids,
            [this](uint64_t rid, uint8_t* dst) { this->fetch_fp8_row(rid, dst); },
            st);
    }

    // #6A Helper: Single-token uncached raw gather (`token_bytes()`: 2048B FP8/DF11 or 1152B INT4)
    void gather_single_token_raw(
        int32_t tok,
        const PleNgramHistory& hist,
        uint8_t* dst_row_bytes
    ) const {
        gather_tokens(&tok, 1, hist, dst_row_bytes);
    }

    // #6A Helper (VRAM-cache mode): Non-mutating probe of `tok`'s 16 heads against `vram_cache_`.
    // Decodes ONLY missed heads into `dst_16x128 + h * 128` via the 2-stage DF11 prefetch pipeline
    // (zero tag/MRU/epoch mutation!) and returns the 16-bit mask of heads decoded into `dst_16x128`.
    uint16_t prefetch_single_token_misses_fp8(
        int32_t tok,
        const PleNgramHistory& hist,
        uint8_t* dst_16x128
    ) const {
        if (!vram_cache_.enabled() || int4_) return 0;
        uint64_t row_ids[kPleNgramHeads];
        ple_ngram_row_ids(params_, &tok, 1, hist, row_ids);

        uint64_t miss_rids[kPleNgramHeads];
        int32_t  miss_heads[kPleNgramHeads];
        size_t   n_miss = 0;
        uint16_t valid_mask = 0;
        for (int h = 0; h < kPleNgramHeads; ++h) {
            if (!vram_cache_.contains_row(row_ids[h])) {
                miss_rids[n_miss]  = row_ids[h];
                miss_heads[n_miss] = h;
                valid_mask |= static_cast<uint16_t>(1u << h);
                ++n_miss;
            }
        }
        if (n_miss == 0) return 0;
        if (uses_nvme_store()) {
            if (row_bytes_ != static_cast<size_t>(kPleFp8RowBytes)) {
                throw std::logic_error("HostPleStore::prefetch_single_token_misses_fp8: nvme store row_bytes != 128");
            }
            uint8_t tmp[kPleNgramHeads * kPleFp8RowBytes];
            nvme_store_.fetch_rows(miss_rids, static_cast<int>(n_miss), tmp);
            for (size_t k = 0; k < n_miss; ++k) {
                std::memcpy(
                    dst_16x128 + static_cast<size_t>(miss_heads[k]) * kPleFp8RowBytes,
                    tmp + k * kPleFp8RowBytes, kPleFp8RowBytes);
            }
            return valid_mask;
        }
        if (host_hot_tier_.enabled() || host_zipf_cache_.enabled()) {
            fetch_fp8_rows_with_host_zipf(miss_rids, n_miss, dst_16x128, miss_heads, /*force_serial=*/false);
            return valid_mask;
        }
        if (mode_ == HostPleStorageMode::DF11_FP8) {
            decode_df11_batch_pipelined(miss_rids, n_miss, dst_16x128, miss_heads);
        } else {
            const uint64_t sr = params_.shard_rows;
            const size_t n_shards = shard_base_.size();
            const uint8_t* ptrs[kPleNgramHeads];
            for (size_t k = 0; k < n_miss; ++k) {
                const uint64_t r = miss_rids[k];
                const uint64_t sh = r / sr;
                const uint64_t lo = r - sh * sr;
                if (sh >= n_shards || shard_base_[static_cast<size_t>(sh)] == nullptr || lo >= sr) {
                    throw std::out_of_range("HostPleStore::prefetch_single_token_misses_fp8: row out of bounds");
                }
                const uint8_t* p = shard_base_[static_cast<size_t>(sh)] + lo * kPleFp8RowBytes;
                ptrs[k] = p;
                OPTC_PREFETCH(p);
                OPTC_PREFETCH(p + 64);
            }
            for (size_t k = 0; k < n_miss; ++k) {
                std::memcpy(
                    dst_16x128 + static_cast<size_t>(miss_heads[k]) * kPleFp8RowBytes,
                    ptrs[k], kPleFp8RowBytes);
            }
        }
        return valid_mask;
    }

    // Core VRAM-cache planner + 2-stage `_mm_prefetch` miss decoder over precomputed `row_ids[0..n_lookups-1]`.
    // Optional `predecoded_t0_fp8` + `predecoded_t0_valid_mask` (from #6A `prefetch_single_token_misses_fp8`)
    // copies pre-decoded t=0 miss rows in ~80 ns without re-decoding DF11 while keeping exact 2-way MRU/epoch state!
    void gather_row_ids_with_vram_cache(
        const uint64_t* row_ids,
        int n_lookups,
        int32_t* h_slot_idx_pinned,
        int32_t* h_promote_slot_pinned,
        uint8_t* h_miss_fp8_pinned,
        int* out_n_misses,
        const uint8_t* predecoded_t0_fp8 = nullptr,
        uint16_t predecoded_t0_valid_mask = 0
    ) {
        if (n_lookups <= 0) {
            if (out_n_misses) *out_n_misses = 0;
            return;
        }
        constexpr int kStackLookups = 64 * kPleNgramHeads; // 1024 lookups (T <= 64) on stack, zero heap alloc!
        PleVramZipfCache::MissGatherItem stack_misses[kStackLookups];
        std::vector<PleVramZipfCache::MissGatherItem> heap_misses;
        PleVramZipfCache::MissGatherItem* misses = stack_misses;
        if (n_lookups > kStackLookups) {
            heap_misses.resize(static_cast<size_t>(n_lookups));
            misses = heap_misses.data();
        }

        const int nm = vram_cache_.plan_rows_only(
            row_ids, n_lookups, h_slot_idx_pinned, h_promote_slot_pinned,
            (h_miss_fp8_pinned != nullptr) ? misses : nullptr);

        if (h_miss_fp8_pinned != nullptr && nm > 0) {
            uint64_t stack_dec_rids[kStackLookups];
            int32_t  stack_dec_mi[kStackLookups];
            std::vector<uint64_t> heap_dec_rids;
            std::vector<int32_t>  heap_dec_mi;
            uint64_t* dec_rids = stack_dec_rids;
            int32_t*  dec_mi   = stack_dec_mi;
            if (nm > kStackLookups) {
                heap_dec_rids.resize(static_cast<size_t>(nm));
                heap_dec_mi.resize(static_cast<size_t>(nm));
                dec_rids = heap_dec_rids.data();
                dec_mi   = heap_dec_mi.data();
            }

            size_t n_dec = 0;
            bool has_dups = false;
            for (int m = 0; m < nm; ++m) {
                const auto& item = misses[m];
                if (item.dup_of_mi >= 0) {
                    has_dups = true;
                    continue;
                }
                if (predecoded_t0_fp8 != nullptr && item.lookup_idx < kPleNgramHeads &&
                    ((predecoded_t0_valid_mask >> item.lookup_idx) & 1u)) {
                    std::memcpy(
                        h_miss_fp8_pinned + static_cast<size_t>(item.miss_idx) * kPleFp8RowBytes,
                        predecoded_t0_fp8 + static_cast<size_t>(item.lookup_idx) * kPleFp8RowBytes,
                        kPleFp8RowBytes);
                    continue;
                }
                dec_rids[n_dec] = item.row_id;
                dec_mi[n_dec]   = item.miss_idx;
                ++n_dec;
            }

            if (n_dec > 0) {
                if (uses_nvme_store()) {
                    if (row_bytes_ != static_cast<size_t>(kPleFp8RowBytes)) {
                        throw std::logic_error("HostPleStore::gather_row_ids_with_vram_cache: nvme store row_bytes != 128");
                    }
                    std::vector<uint8_t> tmp_rows(n_dec * static_cast<size_t>(kPleFp8RowBytes));
                    nvme_store_.fetch_rows(dec_rids, static_cast<int>(n_dec), tmp_rows.data());
                    for (size_t k = 0; k < n_dec; ++k) {
                        std::memcpy(
                            h_miss_fp8_pinned + static_cast<size_t>(dec_mi[k]) * kPleFp8RowBytes,
                            tmp_rows.data() + k * static_cast<size_t>(kPleFp8RowBytes),
                            kPleFp8RowBytes);
                    }
                } else if (host_hot_tier_.enabled() || host_zipf_cache_.enabled()) {
                    fetch_fp8_rows_with_host_zipf(dec_rids, n_dec, h_miss_fp8_pinned, dec_mi, /*force_serial=*/false);
                } else if (mode_ == HostPleStorageMode::DF11_FP8) {
                    decode_df11_batch_pipelined(dec_rids, n_dec, h_miss_fp8_pinned, dec_mi);
                } else {
                    if (int4_) {
                        throw std::logic_error("HostPleStore::gather_row_ids_with_vram_cache: VRAM cache requires FP8/DF11");
                    }
                    const uint64_t sr = params_.shard_rows;
                    const size_t n_shards = shard_base_.size();
                    constexpr size_t kPre = 4;
                    auto checked_fp8_ptr = [&](uint64_t r) -> const uint8_t* {
                        const uint64_t sh = r / sr;
                        const uint64_t lo = r - sh * sr;
                        if (sh >= n_shards || shard_base_[static_cast<size_t>(sh)] == nullptr || lo >= sr) {
                            throw std::out_of_range("HostPleStore::gather_row_ids_with_vram_cache: row out of bounds");
                        }
                        return shard_base_[static_cast<size_t>(sh)] + lo * kPleFp8RowBytes;
                    };
                    const size_t pe = std::min(n_dec, kPre);
                    for (size_t k = 0; k < pe; ++k) {
                        const uint8_t* p = checked_fp8_ptr(dec_rids[k]);
                        OPTC_PREFETCH(p);
                        OPTC_PREFETCH(p + 64);
                    }
                    for (size_t k = 0; k < n_dec; ++k) {
                        if (k + kPre < n_dec) {
                            const uint8_t* pn = checked_fp8_ptr(dec_rids[k + kPre]);
                            OPTC_PREFETCH(pn);
                            OPTC_PREFETCH(pn + 64);
                        }
                        std::memcpy(
                            h_miss_fp8_pinned + static_cast<size_t>(dec_mi[k]) * kPleFp8RowBytes,
                            checked_fp8_ptr(dec_rids[k]),
                            kPleFp8RowBytes);
                    }
                }
            }

            if (has_dups) {
                for (int m = 0; m < nm; ++m) {
                    const auto& item = misses[m];
                    if (item.dup_of_mi >= 0) {
                        std::memcpy(
                            h_miss_fp8_pinned + static_cast<size_t>(item.miss_idx) * kPleFp8RowBytes,
                            h_miss_fp8_pinned + static_cast<size_t>(item.dup_of_mi) * kPleFp8RowBytes,
                            kPleFp8RowBytes);
                    }
                }
            }
        }
        if (out_n_misses) *out_n_misses = nm;
    }

    // Plans & gathers misses for `T` sequential tokens into pinned host buffers (100% CUDA-Graph safe!).
    void gather_with_vram_cache(
        const int32_t* tokens,
        int T,
        const PleNgramHistory& history,
        int32_t* h_slot_idx_pinned,
        int32_t* h_promote_slot_pinned,
        uint8_t* h_miss_fp8_pinned,
        int* out_n_misses,
        const uint8_t* predecoded_t0_fp8 = nullptr,
        uint16_t predecoded_t0_valid_mask = 0
    ) {
        if (T <= 0) {
            if (out_n_misses) *out_n_misses = 0;
            return;
        }
        constexpr int kStackMaxT = 64;
        uint64_t stack_ids[kStackMaxT * kPleNgramHeads];
        std::vector<uint64_t> heap_ids;
        uint64_t* ids = stack_ids;
        const int n = T * kPleNgramHeads;
        if (T > kStackMaxT) {
            heap_ids.resize(static_cast<size_t>(n));
            ids = heap_ids.data();
        }
        ple_ngram_row_ids(params_, tokens, T, history, ids);
        gather_row_ids_with_vram_cache(
            ids, n, h_slot_idx_pinned, h_promote_slot_pinned, h_miss_fp8_pinned, out_n_misses,
            predecoded_t0_fp8, predecoded_t0_valid_mask);
    }

    void gather_with_vram_cache(
        const int32_t* tokens,
        int T,
        const PleNgramHistory& history,
        PleVramCachePlan h_plan_pinned,
        uint8_t* h_miss_fp8_pinned,
        int* out_n_misses,
        const uint8_t* predecoded_t0_fp8 = nullptr,
        uint16_t predecoded_t0_valid_mask = 0
    ) {
        gather_with_vram_cache(
            tokens, T, history, h_plan_pinned.slot_idx, h_plan_pinned.promote_slot, h_miss_fp8_pinned, out_n_misses,
            predecoded_t0_fp8, predecoded_t0_valid_mask);
    }

    // Tree-32 variant of `gather_with_vram_cache` (optional `T_pad > T` duplicates root node 0's row_ids for tail padding,
    // optional `predecoded_t0_fp8` + `predecoded_t0_valid_mask` reuses #6A prefetched root anchor misses!)
    void gather_tree_with_vram_cache(
        const int32_t* tokens,
        const int32_t* parents,
        int T,
        const PleNgramHistory& history,
        PleVramCachePlan h_plan_pinned,
        uint8_t* h_miss_fp8_pinned,
        int* out_n_misses,
        int T_pad = 0,
        const uint8_t* predecoded_t0_fp8 = nullptr,
        uint16_t predecoded_t0_valid_mask = 0
    ) {
        if (T <= 0) {
            if (out_n_misses) *out_n_misses = 0;
            return;
        }
        const int T_tot = (T_pad > T) ? T_pad : T;
        constexpr int kMaxTreeT = 64;
        if (T_tot > kMaxTreeT) {
            throw std::invalid_argument("HostPleStore::gather_tree_with_vram_cache: T exceeds 64");
        }
        PleNgramHistory hist[kMaxTreeT];
        uint64_t stack_ids[kMaxTreeT * kPleNgramHeads];
        for (int t = 0; t < T; ++t) {
            if (t == 0) {
                hist[0] = history;
            } else {
                const int p = parents[t];
                hist[t] = hist[p].advanced(&tokens[p], 1, params_.eos);
            }
            ple_ngram_row_ids(params_, &tokens[t], 1, hist[t], stack_ids + static_cast<size_t>(t) * kPleNgramHeads);
        }
        for (int t = T; t < T_tot; ++t) {
            std::memcpy(
                stack_ids + static_cast<size_t>(t) * kPleNgramHeads,
                stack_ids,
                static_cast<size_t>(kPleNgramHeads) * sizeof(uint64_t));
        }
        gather_row_ids_with_vram_cache(
            stack_ids, T_tot * kPleNgramHeads,
            h_plan_pinned.slot_idx, h_plan_pinned.promote_slot, h_miss_fp8_pinned, out_n_misses,
            predecoded_t0_fp8, predecoded_t0_valid_mask);
    }

    // Alias for pinned host staging gather (works identically for MMAP_FP8, RESIDENT_INT4, and DF11_FP8!)
    void gather_to_pinned(
        const int32_t* tokens,
        int T,
        const PleNgramHistory& history,
        uint8_t* pinned_dst
    ) const {
        gather_tokens(tokens, T, history, pinned_dst);
    }

    // Gathers raw FP8 [T, 16, 128] or INT4 [T, 16, 72] rows into pinned host staging buffer!
    // When `force_serial == true` (Wave Z4s W-3 overlapped T=1 decode), runs DF11 decode on the
    // calling thread without waking the 5-core spin-then-park worker pool!
    void gather_tokens(
        const int32_t* tokens,
        int T,
        const PleNgramHistory& history,
        uint8_t* staging_dst,
        bool force_serial = false
    ) const {
        if (T <= 0) return;
        constexpr int kStackMaxT = 16;
        uint64_t stack_ids[kStackMaxT * kPleNgramHeads];
        const uint8_t* stack_ptrs[kStackMaxT * kPleNgramHeads];
        std::vector<uint64_t> heap_ids;
        uint64_t* ids = stack_ids;
        const size_t n = static_cast<size_t>(T) * kPleNgramHeads;
        if (T > kStackMaxT) {
            heap_ids.resize(n);
            ids = heap_ids.data();
        }
        ple_ngram_row_ids(params_, tokens, T, history, ids);
        if (uses_nvme_store()) {
            nvme_store_.fetch_rows(ids, static_cast<int>(n), staging_dst);
            return;
        }
        if (host_hot_tier_.enabled() || host_zipf_cache_.enabled()) {
            fetch_fp8_rows_with_host_zipf(ids, n, staging_dst, nullptr, force_serial);
            return;
        }
        if (mode_ == HostPleStorageMode::DF11_FP8) {
            if (force_serial) {
                decode_df11_batch_pipelined_serial(ids, n, staging_dst);
            } else if (T >= 16) {
                run_parallel_pool(n, [&](size_t beg, size_t end) {
                    decode_df11_batch_pipelined_serial(
                        ids + beg, end - beg,
                        staging_dst + beg * static_cast<size_t>(kPleFp8RowBytes));
                });
            } else {
                decode_df11_batch_pipelined(ids, n, staging_dst);
            }
            return;
        }
        const uint64_t sr = params_.shard_rows;
        const size_t rb = row_bytes_;
        const size_t n_shards = shard_base_.size();
        auto checked_ptr = [&](size_t i) -> const uint8_t* {
            const uint64_t row   = ids[i];
            const uint64_t shard = row / sr;
            const uint64_t local = row - shard * sr;
            if (shard >= n_shards || shard_base_[static_cast<size_t>(shard)] == nullptr || local >= sr) {
                throw std::out_of_range("HostPleStore::gather_tokens: row/shard out of bounds");
            }
            return shard_base_[static_cast<size_t>(shard)] + local * rb;
        };

        if (T <= kStackMaxT) {
            for (size_t i = 0; i < n; ++i) {
                const uint8_t* src = checked_ptr(i);
                stack_ptrs[i] = src;
                OPTC_PREFETCH(src);
                OPTC_PREFETCH(src + 64);
            }
            // When FP8-mmap backed by SSD (`!int4_` && `mmap_ptr_ != nullptr`), batch-prefetch all T*16 pages
            // into OS page cache in ONE concurrent NVMe I/O submission + parallelize copy across worker pool!
            // Guard on T >= 4 (unless opt-in prefetch_t1=true) so T=1 decode uses non-blocking _mm_prefetch + memcpy (zero OS syscall!).
#ifdef _WIN32
            if (!int4_ && mmap_ptr_ != nullptr && (T >= 4 || prefetch_t1)) {
                WIN32_MEMORY_RANGE_ENTRY entries[kStackMaxT * kPleNgramHeads];
                for (size_t i = 0; i < n; ++i) {
                    entries[i].VirtualAddress = const_cast<uint8_t*>(stack_ptrs[i]);
                    entries[i].NumberOfBytes  = rb;
                }
                PrefetchVirtualMemory(GetCurrentProcess(), n, entries, 0);
            }
#endif
            if (!int4_ && mmap_ptr_ != nullptr && T >= 4) {
                run_parallel_pool(n, [&](size_t beg, size_t end) {
                    for (size_t i = beg; i < end; ++i) {
                        std::memcpy(staging_dst + i * rb, stack_ptrs[i], rb);
                    }
                });
            } else {
                for (size_t i = 0; i < n; ++i) {
                    std::memcpy(staging_dst + i * rb, stack_ptrs[i], rb);
                }
            }
        } else {
            auto slice_fn = [&](size_t beg, size_t end) {
                constexpr size_t kPre = 8;
                const size_t pe = std::min(end, beg + kPre);
                for (size_t i = beg; i < pe; ++i) {
                    const uint8_t* p = checked_ptr(i);
                    OPTC_PREFETCH(p);
                    OPTC_PREFETCH(p + 64);
                }
                for (size_t i = beg; i < end; ++i) {
                    if (i + kPre < end) {
                        const uint8_t* p = checked_ptr(i + kPre);
                        OPTC_PREFETCH(p);
                        OPTC_PREFETCH(p + 64);
                    }
                    std::memcpy(staging_dst + i * rb, checked_ptr(i), rb);
                }
            };
            if (T >= 64) {
                run_parallel_pool(n, slice_fn);
            } else {
                slice_fn(0, n);
            }
        }
    }

    // Batched Tree-32 gather: hashes each node `t in 0..T-1` along its exact topological ancestor chain,
    // then issues ONE concurrent `PrefetchVirtualMemory` + parallel worker-pool copy across all T*16 pages!
    // Optional `predecoded_t0_raw` reuses #6A prefetched root anchor `t=0` bytes!
    void gather_tokens_tree(
        const int32_t* tokens,
        const int32_t* parents,
        int T,
        const PleNgramHistory& history,
        uint8_t* staging_dst,
        const uint8_t* predecoded_t0_raw = nullptr
    ) const {
        if (T <= 0) return;
        constexpr int kMaxTreeT = 32;
        if (T > kMaxTreeT) {
            throw std::invalid_argument("HostPleStore::gather_tokens_tree: T exceeds 32");
        }
        PleNgramHistory hist[kMaxTreeT];
        uint64_t stack_ids[kMaxTreeT * kPleNgramHeads];
        const uint8_t* stack_ptrs[kMaxTreeT * kPleNgramHeads];
        for (int t = 0; t < T; ++t) {
            if (t == 0) {
                hist[0] = history;
            } else {
                if (parents == nullptr) {
                    throw std::invalid_argument("HostPleStore::gather_tokens_tree: null parents for T > 1");
                }
                const int p = parents[t];
                if (p < 0 || p >= t) {
                    throw std::invalid_argument("HostPleStore::gather_tokens_tree: invalid topological parent_idx");
                }
                hist[t] = hist[p].advanced(&tokens[p], 1, params_.eos);
            }
            if (t == 0 && predecoded_t0_raw != nullptr) continue;
            ple_ngram_row_ids(params_, &tokens[t], 1, hist[t], stack_ids + static_cast<size_t>(t) * kPleNgramHeads);
        }

        const size_t n_start = (predecoded_t0_raw != nullptr) ? static_cast<size_t>(kPleNgramHeads) : 0ULL;
        const size_t n = static_cast<size_t>(T) * kPleNgramHeads;
        if (predecoded_t0_raw != nullptr) {
            std::memcpy(staging_dst, predecoded_t0_raw, token_bytes());
        }
        if (n_start >= n) return;
        const size_t n_rem = n - n_start;

        if (uses_nvme_store()) {
            nvme_store_.fetch_rows(stack_ids + n_start, static_cast<int>(n_rem), staging_dst + n_start * row_bytes_);
            return;
        }
        if (host_hot_tier_.enabled() || host_zipf_cache_.enabled()) {
            fetch_fp8_rows_with_host_zipf(
                stack_ids + n_start, n_rem,
                staging_dst + n_start * static_cast<size_t>(kPleFp8RowBytes),
                nullptr, /*force_serial=*/false);
            return;
        }
        if (mode_ == HostPleStorageMode::DF11_FP8) {
            if (T >= 16) {
                run_parallel_pool(n_rem, [&](size_t beg, size_t end) {
                    decode_df11_batch_pipelined_serial(
                        stack_ids + n_start + beg, end - beg,
                        staging_dst + (n_start + beg) * static_cast<size_t>(kPleFp8RowBytes));
                });
            } else {
                decode_df11_batch_pipelined(
                    stack_ids + n_start, n_rem,
                    staging_dst + n_start * static_cast<size_t>(kPleFp8RowBytes));
            }
            return;
        }
        const uint64_t sr = params_.shard_rows;
        const size_t rb = row_bytes_;
        const size_t n_shards = shard_base_.size();
        for (size_t i = n_start; i < n; ++i) {
            const uint64_t row   = stack_ids[i];
            const uint64_t shard = row / sr;
            const uint64_t local = row - shard * sr;
            if (shard >= n_shards || shard_base_[static_cast<size_t>(shard)] == nullptr || local >= sr) {
                throw std::out_of_range("HostPleStore::gather_tokens_tree: row/shard out of bounds");
            }
            const uint8_t* src = shard_base_[static_cast<size_t>(shard)] + local * rb;
            stack_ptrs[i] = src;
            OPTC_PREFETCH(src);
            OPTC_PREFETCH(src + 64);
        }
#ifdef _WIN32
        if (!int4_ && mmap_ptr_ != nullptr && (T >= 4 || prefetch_t1)) {
            WIN32_MEMORY_RANGE_ENTRY entries[kMaxTreeT * kPleNgramHeads];
            for (size_t i = 0; i < n_rem; ++i) {
                entries[i].VirtualAddress = const_cast<uint8_t*>(stack_ptrs[n_start + i]);
                entries[i].NumberOfBytes  = rb;
            }
            PrefetchVirtualMemory(GetCurrentProcess(), n_rem, entries, 0);
        }
#endif
        if (!int4_ && mmap_ptr_ != nullptr && T >= 4) {
            run_parallel_pool(n_rem, [&](size_t beg, size_t end) {
                for (size_t i = beg; i < end; ++i) {
                    const size_t idx = n_start + i;
                    std::memcpy(staging_dst + idx * rb, stack_ptrs[idx], rb);
                }
            });
        } else {
            for (size_t i = n_start; i < n; ++i) {
                std::memcpy(staging_dst + i * rb, stack_ptrs[i], rb);
            }
        }
    }

    // CPU reference dequantization -> float[T * 2048] (for parity unit tests)
    void gather_and_dequant_f32_ref(
        const int32_t* tokens,
        int T,
        const PleNgramHistory& history,
        float* out_f32
    ) const {
        std::vector<uint8_t> raw(static_cast<size_t>(T) * token_bytes());
        gather_tokens(tokens, T, history, raw.data());
        const auto& luts = ple_fp8_luts();
        if (!int4_) {
            for (size_t i = 0; i < static_cast<size_t>(T) * kPleEmbedDim; ++i) {
                out_f32[i] = luts.fval[raw[i]] * params_.weight_scale;
            }
        } else {
            const float scale_div = params_.weight_scale / 7.5f;
            for (int t = 0; t < T; ++t) {
                for (int h = 0; h < kPleNgramHeads; ++h) {
                    const uint8_t* hr = raw.data() + (static_cast<size_t>(t) * kPleNgramHeads + h) * kPleInt4RowBytes;
                    float* dst = out_f32 + static_cast<size_t>(t) * kPleEmbedDim + h * kPleHeadDim;
                    for (int g = 0; g < 8; ++g) {
                        const float sc = luts.fval[hr[64 + g]] * scale_div;
                        for (int j = 0; j < 8; ++j) {
                            uint8_t b = hr[g * 8 + j];
                            int u0 = b & 0xFu;
                            int u1 = b >> 4;
                            dst[g * 16 + 2 * j + 0] = (static_cast<float>(u0) - 7.5f) * sc;
                            dst[g * 16 + 2 * j + 1] = (static_cast<float>(u1) - 7.5f) * sc;
                        }
                    }
                }
            }
        }
    }

    void close() {
        stop_host_zipf_bg_warm();
        stop_df11_bg_warm();
        stop_df11_pool();
        stop_pool();
        host_hot_tier_.close();
        stat_host_hot_hits_.store(0, std::memory_order_relaxed);
        stat_host_hot_misses_.store(0, std::memory_order_relaxed);
        host_zipf_cache_.free();
        vram_cache_.free();
        nvme_store_.close();
#ifdef _WIN32
        if (mmap_ptr_) { UnmapViewOfFile(mmap_ptr_); mmap_ptr_ = nullptr; }
        if (hMap_)     { CloseHandle(hMap_); hMap_ = nullptr; }
        if (hFile_ != INVALID_HANDLE_VALUE) { CloseHandle(hFile_); hFile_ = INVALID_HANDLE_VALUE; }
        if (resident_buf_) { _aligned_free(resident_buf_); resident_buf_ = nullptr; }
        if (df11_buf_) { _aligned_free(df11_buf_); df11_buf_ = nullptr; }
#else
        if (mmap_ptr_) { ::munmap(mmap_ptr_, mmap_size_); mmap_ptr_ = nullptr; }
        if (fd_ >= 0)  { ::close(fd_); fd_ = -1; }
        if (resident_buf_) { std::free(resident_buf_); resident_buf_ = nullptr; }
        if (df11_buf_) { std::free(df11_buf_); df11_buf_ = nullptr; }
#endif
        mmap_size_ = 0;
        resident_bytes_ = 0;
        df11_bytes_ = 0;
        df11_is_mmap_ = false;
        df11_sm_ = nullptr;
        df11_sb_off_ = nullptr;
        df11_row_len_ = nullptr;
        df11_exp_ = nullptr;
        df11_exp_bytes_ = 0;
        df11_n_sb_ = 0;
        mode_ = HostPleStorageMode::NONE;
        backing_header_crc_ = 0ULL;
        backing_is_euclid_ = false;
        owned_mem_.clear();
        shard_base_.clear();
    }

private:
    PleHashParams params_{};
    HostPleStorageMode mode_ = HostPleStorageMode::NONE;
    bool int4_ = false;
    size_t row_bytes_ = kPleFp8RowBytes;
    std::vector<const uint8_t*> shard_base_;
    std::vector<uint8_t> owned_mem_;
    void* mmap_ptr_ = nullptr;
    size_t mmap_size_ = 0;
    void* resident_buf_ = nullptr;
    size_t resident_bytes_ = 0;
    // Item #4 DFloat11 resident/mmap buffers + 256-entry L1 Huffman LUT
    void* df11_buf_ = nullptr;
    size_t df11_bytes_ = 0;
    bool df11_is_mmap_ = false;
    std::atomic<bool> df11_bg_warm_stop_{false};
    std::thread df11_bg_warm_thread_;
    const uint8_t*  df11_sm_      = nullptr;
    const uint64_t* df11_sb_off_  = nullptr;
    const uint8_t*  df11_row_len_ = nullptr;
    const uint8_t*  df11_exp_     = nullptr;
    size_t df11_exp_bytes_ = 0;
    size_t df11_n_sb_ = 0;
    uint8_t  df11_huff_lens_[16] = {};
    uint16_t df11_lut_[256]      = {};
    uint8_t  df11_lut_sym_[256]  = {};
    uint8_t  df11_lut_len_[256]  = {};
    // Item #5 GPU-resident VRAM Zipf hot-row PLE cache
    PleVramZipfCache vram_cache_;
    // Track A A9: Low-RAM (<128 MB) Zipf-Pinned Host RAM L1 Cache for DF11/FP8 mmap
    mutable PleHostZipfCache host_zipf_cache_;
    std::atomic<bool>        host_zipf_bg_warm_stop_{false};
    std::thread              host_zipf_bg_warm_thread_;
    // Lock-free immutable contiguous Zipf-Hot Tier (`OPZHv001`) for DF11/FP8
    PleZipfHotTable          host_hot_tier_;
    uint64_t                 backing_header_crc_ = 0ULL;
    bool                     backing_is_euclid_  = false;
    mutable std::atomic<uint64_t> stat_host_hot_hits_{0};
    mutable std::atomic<uint64_t> stat_host_hot_misses_{0};
    // Phase 3 Direct unbuffered NVMe + <=2 GiB bounded CLOCK row cache
    mutable DirectNvmePleStore nvme_store_;

    inline void fetch_fp8_row_uncached(uint64_t row_id, uint8_t* dst_128) const {
        if (mode_ == HostPleStorageMode::DF11_FP8) {
            if (row_id >= params_.total_rows) {
                throw std::out_of_range("HostPleStore::fetch_fp8_row: row_id out of bounds");
            }
            decode_df11_row_to_fp8(row_id, dst_128);
            return;
        }
        if (int4_) {
            throw std::logic_error("HostPleStore::fetch_fp8_row: cannot fetch raw FP8 from INT4 store");
        }
        const uint64_t sr = params_.shard_rows;
        const uint64_t shard = row_id / sr;
        const uint64_t local = row_id - shard * sr;
        if (shard >= shard_base_.size() || shard_base_[static_cast<size_t>(shard)] == nullptr || local >= sr) {
            throw std::out_of_range("HostPleStore::fetch_fp8_row: row/shard out of bounds");
        }
        std::memcpy(dst_128, shard_base_[static_cast<size_t>(shard)] + local * kPleFp8RowBytes, kPleFp8RowBytes);
    }

    void fetch_fp8_rows_uncached(
        const uint64_t* row_ids,
        size_t cnt,
        uint8_t* dst_fp8,
        const int32_t* dst_row_indices,
        bool force_serial
    ) const {
        if (cnt == 0) return;
        if (mode_ == HostPleStorageMode::DF11_FP8) {
            if (force_serial) {
                decode_df11_batch_pipelined_serial(row_ids, cnt, dst_fp8, dst_row_indices);
            } else if (cnt >= 256 && dst_row_indices == nullptr) {
                run_parallel_pool(cnt, [&](size_t beg, size_t end) {
                    decode_df11_batch_pipelined_serial(
                        row_ids + beg, end - beg,
                        dst_fp8 + beg * static_cast<size_t>(kPleFp8RowBytes));
                });
            } else {
                decode_df11_batch_pipelined(row_ids, cnt, dst_fp8, dst_row_indices);
            }
            return;
        }
        if (int4_) {
            throw std::logic_error("HostPleStore::fetch_fp8_rows_uncached: requires FP8/DF11 store");
        }
        const uint64_t sr = params_.shard_rows;
        const size_t n_shards = shard_base_.size();
        constexpr size_t kPre = 4;
        auto checked_ptr = [&](uint64_t r) -> const uint8_t* {
            const uint64_t sh = r / sr;
            const uint64_t lo = r - sh * sr;
            if (sh >= n_shards || shard_base_[static_cast<size_t>(sh)] == nullptr || lo >= sr) {
                throw std::out_of_range("HostPleStore::fetch_fp8_rows_uncached: row out of bounds");
            }
            return shard_base_[static_cast<size_t>(sh)] + lo * kPleFp8RowBytes;
        };
        const size_t pe = std::min(cnt, kPre);
        for (size_t i = 0; i < pe; ++i) {
            const uint8_t* p = checked_ptr(row_ids[i]);
            OPTC_PREFETCH(p);
            OPTC_PREFETCH(p + 64);
        }
        for (size_t i = 0; i < cnt; ++i) {
            if (i + kPre < cnt) {
                const uint8_t* pn = checked_ptr(row_ids[i + kPre]);
                OPTC_PREFETCH(pn);
                OPTC_PREFETCH(pn + 64);
            }
            const size_t slot = (dst_row_indices != nullptr) ? static_cast<size_t>(dst_row_indices[i]) : i;
            std::memcpy(dst_fp8 + slot * kPleFp8RowBytes, checked_ptr(row_ids[i]), kPleFp8RowBytes);
        }
    }

    void fetch_fp8_rows_with_host_zipf(
        const uint64_t* row_ids,
        size_t cnt,
        uint8_t* dst_fp8,
        const int32_t* dst_row_indices,
        bool force_serial
    ) const {
        if (cnt == 0) return;
        constexpr size_t kStackCap = 1024; // T <= 64 on stack (zero heap alloc!)
        uint64_t stack_miss_rids[kStackCap];
        int32_t  stack_miss_slots[kStackCap];
        std::vector<uint64_t> heap_miss_rids;
        std::vector<int32_t>  heap_miss_slots;
        uint64_t* miss_rids  = stack_miss_rids;
        int32_t*  miss_slots = stack_miss_slots;
        if (cnt > kStackCap) {
            heap_miss_rids.resize(cnt);
            heap_miss_slots.resize(cnt);
            miss_rids  = heap_miss_rids.data();
            miss_slots = heap_miss_slots.data();
        }

        const bool has_hot = host_hot_tier_.enabled();
        const bool has_dyn = host_zipf_cache_.enabled();
        size_t n_miss = 0;

        if (has_hot) {
            constexpr size_t kHotPre = 8;
            const size_t hpe = std::min(cnt, kHotPre);
            for (size_t i = 0; i < hpe; ++i) host_hot_tier_.prefetch_bucket(row_ids[i]);

            uint64_t hot_hits = 0;
            for (size_t i = 0; i < cnt; ++i) {
                if (i + kHotPre < cnt) host_hot_tier_.prefetch_bucket(row_ids[i + kHotPre]);
                const size_t slot = (dst_row_indices != nullptr) ? static_cast<size_t>(dst_row_indices[i]) : i;
                uint8_t* out_p = dst_fp8 + slot * kPleFp8RowBytes;
                if (host_hot_tier_.lookup_and_copy(row_ids[i], out_p)) {
                    ++hot_hits;
                    continue;
                }
                if (has_dyn && host_zipf_cache_.lookup_and_copy(row_ids[i], out_p)) {
                    continue;
                }
                miss_rids[n_miss]  = row_ids[i];
                miss_slots[n_miss] = static_cast<int32_t>(slot);
                ++n_miss;
            }
            if (hot_hits > 0) stat_host_hot_hits_.fetch_add(hot_hits, std::memory_order_relaxed);
            const uint64_t hot_misses = static_cast<uint64_t>(cnt) - hot_hits;
            if (hot_misses > 0) stat_host_hot_misses_.fetch_add(hot_misses, std::memory_order_relaxed);
        } else {
            constexpr size_t kPre = 4;
            const size_t pe = std::min(cnt, kPre);
            for (size_t i = 0; i < pe; ++i) host_zipf_cache_.prefetch_bucket(row_ids[i]);

            for (size_t i = 0; i < cnt; ++i) {
                if (i + kPre < cnt) host_zipf_cache_.prefetch_bucket(row_ids[i + kPre]);
                const size_t slot = (dst_row_indices != nullptr) ? static_cast<size_t>(dst_row_indices[i]) : i;
                uint8_t* out_p = dst_fp8 + slot * kPleFp8RowBytes;
                if (!host_zipf_cache_.lookup_and_copy(row_ids[i], out_p)) {
                    miss_rids[n_miss]  = row_ids[i];
                    miss_slots[n_miss] = static_cast<int32_t>(slot);
                    ++n_miss;
                }
            }
        }
        if (n_miss == 0) return;

        fetch_fp8_rows_uncached(miss_rids, n_miss, dst_fp8, miss_slots, force_serial);
        if (has_dyn) {
            for (size_t i = 0; i < n_miss; ++i) {
                const uint8_t* src_p = dst_fp8 + static_cast<size_t>(miss_slots[i]) * kPleFp8RowBytes;
                host_zipf_cache_.insert_row(miss_rids[i], src_p, /*init_ref=*/0u);
            }
        }
    }
#ifdef _WIN32
    HANDLE hFile_ = INVALID_HANDLE_VALUE;
    HANDLE hMap_  = nullptr;
#else
    int fd_ = -1;
#endif

    // Persistent worker pool for T >= 64 host PLE gather (eliminates per-chunk OS std::thread spawn!)
    // Wave G1e: default 16 threads (env-overridable via OPTC_PLE_POOL_THREADS, clamped to hardware_concurrency)
    static constexpr size_t kDefaultPoolThreads = 16;
    static size_t pool_threads() noexcept {
        static const size_t n = []() -> size_t {
            size_t hw = static_cast<size_t>(std::thread::hardware_concurrency());
            if (hw == 0) hw = kDefaultPoolThreads;
            size_t req = kDefaultPoolThreads;
            if (const char* v = std::getenv("OPTC_PLE_POOL_THREADS")) {
                if (*v) {
                    const long parsed = std::strtol(v, nullptr, 10);
                    if (parsed > 0) req = static_cast<size_t>(parsed);
                }
            }
            return std::max<size_t>(1, std::min(req, hw));
        }();
        return n;
    }
    mutable std::mutex pool_call_mu_;
    mutable std::mutex pool_mu_;
    mutable std::condition_variable pool_cv_;
    mutable std::condition_variable pool_done_cv_;
    mutable std::vector<std::thread> pool_workers_;
    mutable bool pool_stop_ = false;
    mutable uint64_t pool_gen_ = 0;
    mutable size_t pool_n_ = 0;
    mutable const std::function<void(size_t, size_t)>* pool_fn_ = nullptr;
    mutable std::atomic<size_t> pool_remaining_{0};
    mutable std::exception_ptr pool_ex_ = nullptr;

    void ensure_pool() const {
        if (!pool_workers_.empty()) return;
        const size_t n_threads = pool_threads();
        if (n_threads <= 1) return;
        pool_stop_ = false;
        pool_workers_.reserve(n_threads - 1);
        for (size_t wid = 1; wid < n_threads; ++wid) {
            pool_workers_.emplace_back([this, wid, n_threads]() {
                uint64_t my_gen = 0;
                while (true) {
                    const std::function<void(size_t, size_t)>* fn = nullptr;
                    size_t n_tot = 0;
                    {
                        std::unique_lock<std::mutex> lk(pool_mu_);
                        pool_cv_.wait(lk, [&]() { return pool_stop_ || pool_gen_ != my_gen; });
                        if (pool_stop_) return;
                        my_gen = pool_gen_;
                        fn = pool_fn_;
                        n_tot = pool_n_;
                    }
                    const size_t b = (n_tot * wid) / n_threads;
                    const size_t e = (n_tot * (wid + 1)) / n_threads;
                    try {
                        if (b < e) (*fn)(b, e);
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(pool_mu_);
                        if (!pool_ex_) pool_ex_ = std::current_exception();
                    }
                    if (pool_remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> lk(pool_mu_);
                        pool_done_cv_.notify_one();
                    }
                }
            });
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            if (pool_workers_.empty()) return;
            pool_stop_ = true;
        }
        pool_cv_.notify_all();
        for (auto& th : pool_workers_) {
            if (th.joinable()) th.join();
        }
        pool_workers_.clear();
        pool_stop_ = false;
    }

    void run_parallel_pool(size_t n_tot, const std::function<void(size_t, size_t)>& fn) const {
        const size_t n_threads = pool_threads();
        if (n_threads <= 1) {
            if (n_tot > 0) fn(0, n_tot);
            return;
        }
        std::lock_guard<std::mutex> call_lk(pool_call_mu_);
        std::unique_lock<std::mutex> lk(pool_mu_);
        ensure_pool();
        pool_fn_ = &fn;
        pool_n_ = n_tot;
        pool_ex_ = nullptr;
        pool_remaining_.store(n_threads - 1, std::memory_order_release);
        ++pool_gen_;
        lk.unlock();
        pool_cv_.notify_all();

        std::exception_ptr main_ex = nullptr;
        try {
            const size_t e0 = n_tot / n_threads;
            if (e0 > 0) fn(0, e0);
        } catch (...) {
            main_ex = std::current_exception();
        }

        lk.lock();
        pool_done_cv_.wait(lk, [&]() { return pool_remaining_.load(std::memory_order_acquire) == 0; });
        pool_fn_ = nullptr;
        std::exception_ptr ex = main_ex ? main_ex : pool_ex_;
        lk.unlock();
        if (ex) std::rethrow_exception(ex);
    }

    // ========================================================================
    // Wave M1: Persistent Low-Latency Spin-Then-Park Worker Pool for DF11 Decode
    //   - Atomic epoch dispatch + hybrid _mm_pause() spin (2M iters ~15 ms: stays awake across
    //     5-7 ms L1/L2 decode rounds for 4.9x speedup [43.6 -> 8.9 us @ 6T] instead of paying
    //     ~250 us Windows CV wake latency, then parks to 0% CPU whenever idle >15 ms!)
    //   - Caller runs slice 0 and spin-waits on atomic completion counter (zero CV on completion!)
    // ========================================================================
    static constexpr size_t kDefaultDf11MtThreads   = 6;
    static constexpr size_t kMaxDf11MtThreads       = 16;
    static constexpr size_t kDefaultDf11MtMinRows   = 16;
    static constexpr size_t kDefaultDf11MtSpinIters = 2000000;
    static constexpr size_t kMaxDf11MtSpinIters     = 10000000;

    struct alignas(64) Df11JobState {
        const uint64_t*       row_ids         = nullptr;
        const int32_t*        dst_row_indices = nullptr;
        uint8_t*              dst_fp8         = nullptr;
        size_t                cnt             = 0;
        size_t                n_threads       = 1;
        std::atomic<uint64_t> epoch{0};
        std::atomic<bool>     stop{false};
    };

    struct alignas(64) Df11SyncState {
        std::atomic<size_t> remaining{0};
        std::atomic<size_t> sleeping{0};
        std::atomic<bool>   has_exception{false};
        std::atomic<bool>   busy{false};
    };

    mutable Df11JobState             df11_job_{};
    mutable Df11SyncState            df11_sync_{};
    mutable std::mutex               df11_mu_;
    mutable std::condition_variable  df11_cv_;
    mutable std::vector<std::thread> df11_workers_;
    mutable std::exception_ptr       df11_ex_ = nullptr;
    mutable size_t                   df11_pool_active_threads_ = 0;

    mutable std::atomic<bool> df11_mt_config_init_{false};
    mutable bool              df11_mt_enabled_    = true;
    mutable size_t            df11_mt_threads_    = kDefaultDf11MtThreads;
    mutable size_t            df11_mt_min_rows_   = kDefaultDf11MtMinRows;
    mutable size_t            df11_mt_spin_iters_ = kDefaultDf11MtSpinIters;

    static bool parse_env_bool(const char* name, bool default_val) noexcept {
        const char* v = std::getenv(name);
        if (!v || !*v) return default_val;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        if (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return true;
        if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return false;
        if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'n' || v[1] == 'N')) return true;
        return default_val;
    }

    static size_t parse_env_size(const char* name, size_t default_val, size_t lo, size_t hi) noexcept {
        const char* v = std::getenv(name);
        if (!v || !*v) return default_val;
        char* endp = nullptr;
        const long long parsed = std::strtoll(v, &endp, 10);
        if (endp == v) return default_val;
        if (parsed <= static_cast<long long>(lo)) return lo;
        if (static_cast<unsigned long long>(parsed) >= static_cast<unsigned long long>(hi)) return hi;
        return static_cast<size_t>(parsed);
    }

    void init_df11_mt_config_from_env_locked() const noexcept {
        df11_mt_enabled_    = parse_env_bool("OPTC_PLE_DF11_MT_DECODE", true);
        df11_mt_threads_    = parse_env_size("OPTC_PLE_DF11_MT_THREADS", kDefaultDf11MtThreads, 1, kMaxDf11MtThreads);
        df11_mt_min_rows_   = parse_env_size("OPTC_PLE_DF11_MT_MIN_ROWS", kDefaultDf11MtMinRows, 1, 1ULL << 20);
        df11_mt_spin_iters_ = parse_env_size("OPTC_PLE_DF11_MT_SPIN_ITERS", kDefaultDf11MtSpinIters, 0, kMaxDf11MtSpinIters);
    }

    void ensure_df11_mt_config() const noexcept {
        if (df11_mt_config_init_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(df11_mu_);
        if (df11_mt_config_init_.load(std::memory_order_relaxed)) return;
        init_df11_mt_config_from_env_locked();
        df11_mt_config_init_.store(true, std::memory_order_release);
    }

    void df11_worker_loop(size_t wid, size_t spin_iters) const noexcept {
        uint64_t my_epoch = 0;
        for (;;) {
            uint64_t cur = df11_job_.epoch.load(std::memory_order_acquire);
            if (cur == my_epoch) {
                if (df11_job_.stop.load(std::memory_order_acquire)) return;
                bool woke = false;
                for (size_t s = 0; s < spin_iters; ++s) {
                    OPTC_CPU_PAUSE();
                    cur = df11_job_.epoch.load(std::memory_order_acquire);
                    if (cur != my_epoch || df11_job_.stop.load(std::memory_order_acquire)) {
                        woke = true;
                        break;
                    }
                }
                if (!woke) {
                    std::unique_lock<std::mutex> lk(df11_mu_);
                    df11_sync_.sleeping.fetch_add(1, std::memory_order_seq_cst);
                    df11_cv_.wait(lk, [&]() {
                        return df11_job_.stop.load(std::memory_order_seq_cst) ||
                               df11_job_.epoch.load(std::memory_order_seq_cst) != my_epoch;
                    });
                    df11_sync_.sleeping.fetch_sub(1, std::memory_order_relaxed);
                    cur = df11_job_.epoch.load(std::memory_order_acquire);
                }
            }

            if (df11_job_.stop.load(std::memory_order_acquire)) return;
            if (cur == my_epoch) continue;

            my_epoch = cur;
            const uint64_t* rids    = df11_job_.row_ids;
            const int32_t*  dst_idx = df11_job_.dst_row_indices;
            uint8_t*        dst     = df11_job_.dst_fp8;
            const size_t    n_tot   = df11_job_.cnt;
            const size_t    nt      = df11_job_.n_threads;

            const size_t b = (n_tot * wid) / nt;
            const size_t e = (n_tot * (wid + 1)) / nt;
            if (b < e) {
                uint8_t* slice_dst = (dst_idx != nullptr)
                    ? dst
                    : (dst + b * static_cast<size_t>(kPleFp8RowBytes));
                const int32_t* slice_idx = (dst_idx != nullptr) ? (dst_idx + b) : nullptr;
                try {
                    decode_df11_batch_pipelined_serial(rids + b, e - b, slice_dst, slice_idx);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(df11_mu_);
                    if (!df11_ex_) df11_ex_ = std::current_exception();
                    df11_sync_.has_exception.store(true, std::memory_order_release);
                }
            }
            df11_sync_.remaining.fetch_sub(1, std::memory_order_release);
        }
    }

    void ensure_df11_pool(size_t n_threads) const {
        if (df11_pool_active_threads_ == n_threads && df11_workers_.size() + 1 == n_threads) return;
        if (!df11_workers_.empty()) {
            stop_df11_pool();
        }
        if (n_threads <= 1) return;
        df11_job_.stop.store(false, std::memory_order_relaxed);
        df11_job_.epoch.store(0, std::memory_order_relaxed);
        df11_sync_.remaining.store(0, std::memory_order_relaxed);
        df11_sync_.sleeping.store(0, std::memory_order_relaxed);
        df11_sync_.has_exception.store(false, std::memory_order_relaxed);
        df11_ex_ = nullptr;
        const size_t spin_iters = df11_mt_spin_iters_;
        df11_workers_.reserve(n_threads - 1);
        try {
            for (size_t wid = 1; wid < n_threads; ++wid) {
                df11_workers_.emplace_back([this, wid, spin_iters]() {
                    df11_worker_loop(wid, spin_iters);
                });
            }
            df11_pool_active_threads_ = n_threads;
        } catch (...) {
            stop_df11_pool();
            throw;
        }
    }

    void stop_df11_pool() const noexcept {
        {
            std::lock_guard<std::mutex> lk(df11_mu_);
            if (df11_workers_.empty()) {
                df11_pool_active_threads_ = 0;
                return;
            }
            df11_job_.stop.store(true, std::memory_order_seq_cst);
        }
        df11_cv_.notify_all();
        for (auto& th : df11_workers_) {
            if (th.joinable()) th.join();
        }
        df11_workers_.clear();
        df11_job_.stop.store(false, std::memory_order_relaxed);
        df11_job_.epoch.store(0, std::memory_order_relaxed);
        df11_sync_.remaining.store(0, std::memory_order_relaxed);
        df11_sync_.sleeping.store(0, std::memory_order_relaxed);
        df11_sync_.has_exception.store(false, std::memory_order_relaxed);
        df11_ex_ = nullptr;
        df11_pool_active_threads_ = 0;
    }
};

// ============================================================================
// Track A A9: Persistent Spin-Parked Async `Tree-32` / Linear PLE Prefetcher for `HostPleStore`
//   - Overlaps topological Tree-32 (`T <= 32`) or linear (`T <= 64`) HostPleStore gather/DF11 decode
//     (automatically using `<128 MB` PleHostZipfCache when active!) behind GPU drafter or Layer 0!
//   - Optional atomic/volatile `ready_seq_ptr` publication integrates directly with GPU mapped-wait kernels.
// ============================================================================
class TreePleAsyncPrefetcher {
public:
    static constexpr size_t kQueueCap   = 16;
    static constexpr size_t kQueueMask  = kQueueCap - 1ULL;
    static constexpr int    kMaxTreeT   = 32;
    static constexpr int    kMaxLinearT = 64;

    struct Config {
        size_t spin_us          = 2000; // 2 ms active spin -> <1 us hot wake, 0% CPU when idle!
        bool   elevate_priority = true;
    };

    struct Stats {
        uint64_t requests_submitted = 0;
        uint64_t requests_completed = 0;
        uint64_t tree_requests      = 0;
        uint64_t hot_wakeups        = 0;
        uint64_t cv_wakeups         = 0;
        double   last_exec_us       = 0.0;
    };

    TreePleAsyncPrefetcher() = default;
    ~TreePleAsyncPrefetcher() { stop(); }

    TreePleAsyncPrefetcher(const TreePleAsyncPrefetcher&) = delete;
    TreePleAsyncPrefetcher& operator=(const TreePleAsyncPrefetcher&) = delete;

    void start(const HostPleStore* store, Config cfg = Config{}) {
        stop();
        if (store == nullptr || !store->is_loaded()) {
            throw std::invalid_argument("TreePleAsyncPrefetcher::start: store must be loaded");
        }
        store_ = store;
        cfg_   = cfg;
        head_.store(0, std::memory_order_relaxed);
        tail_.store(0, std::memory_order_relaxed);
        completed_ticket_.store(0, std::memory_order_relaxed);
        sleeping_.store(false, std::memory_order_relaxed);
        stop_.store(false, std::memory_order_relaxed);
        has_exception_.store(false, std::memory_order_relaxed);
        reset_stats();
        {
            std::lock_guard<std::mutex> lk(mu_);
            last_ex_ = nullptr;
        }
        worker_ = std::thread([this]() { worker_loop(); });
        running_.store(true, std::memory_order_release);
    }

    void stop() noexcept {
        if (!worker_.joinable()) {
            running_.store(false, std::memory_order_relaxed);
            store_ = nullptr;
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_seq_cst);
        }
        cv_.notify_one();
        worker_.join();
        running_.store(false, std::memory_order_relaxed);
        stop_.store(false, std::memory_order_relaxed);
        store_ = nullptr;
    }

    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }

    void reset_stats() noexcept {
        stat_submitted_.store(0, std::memory_order_relaxed);
        stat_completed_.store(0, std::memory_order_relaxed);
        stat_tree_reqs_.store(0, std::memory_order_relaxed);
        stat_hot_wakes_.store(0, std::memory_order_relaxed);
        stat_cv_wakes_.store(0, std::memory_order_relaxed);
        last_exec_ns_.store(0, std::memory_order_relaxed);
    }

    Stats stats() const noexcept {
        Stats s{};
        s.requests_submitted = stat_submitted_.load(std::memory_order_relaxed);
        s.requests_completed = stat_completed_.load(std::memory_order_relaxed);
        s.tree_requests      = stat_tree_reqs_.load(std::memory_order_relaxed);
        s.hot_wakeups        = stat_hot_wakes_.load(std::memory_order_relaxed);
        s.cv_wakeups         = stat_cv_wakes_.load(std::memory_order_relaxed);
        s.last_exec_us       = static_cast<double>(last_exec_ns_.load(std::memory_order_relaxed)) * 1e-3;
        return s;
    }

    uint64_t submit_tree(
        const int32_t* tokens,
        const int32_t* parents,
        int T_valid,
        int T_run,
        const PleNgramHistory& history,
        uint8_t* dst_pinned,
        const uint8_t* predecoded_t0_raw = nullptr,
        uint64_t* ready_seq_host_ptr = nullptr,
        uint64_t ready_seq_val = 0ULL
    ) {
        if (!running_.load(std::memory_order_acquire)) {
            throw std::logic_error("TreePleAsyncPrefetcher::submit_tree: not running");
        }
        if (tokens == nullptr || parents == nullptr || dst_pinned == nullptr ||
            T_valid <= 0 || T_valid > kMaxTreeT || T_run < T_valid || T_run > kMaxTreeT) {
            throw std::invalid_argument("TreePleAsyncPrefetcher::submit_tree: invalid arguments");
        }
        if (predecoded_t0_raw != nullptr && store_->token_bytes() > sizeof(Slot::predecoded_t0)) {
            throw std::invalid_argument("TreePleAsyncPrefetcher::submit_tree: token_bytes exceeds predecoded_t0 buffer");
        }
        for (int u = 1; u < T_valid; ++u) {
            if (parents[u] < 0 || parents[u] >= u) {
                throw std::invalid_argument("TreePleAsyncPrefetcher::submit_tree: invalid topological parent_idx");
            }
        }
        Slot& s = claim_slot();
        s.is_tree           = true;
        s.T_valid           = T_valid;
        s.T_run             = T_run;
        s.history           = history;
        s.dst_pinned        = dst_pinned;
        s.has_predecoded_t0 = (predecoded_t0_raw != nullptr);
        if (s.has_predecoded_t0) {
            std::memcpy(s.predecoded_t0, predecoded_t0_raw, store_->token_bytes());
        }
        s.ready_seq_host_ptr = ready_seq_host_ptr;
        s.ready_seq_val      = ready_seq_val;
        std::memcpy(s.tokens, tokens, static_cast<size_t>(T_valid) * sizeof(int32_t));
        std::memcpy(s.parents, parents, static_cast<size_t>(T_valid) * sizeof(int32_t));
        stat_tree_reqs_.fetch_add(1, std::memory_order_relaxed);
        return publish_slot(s);
    }

    uint64_t submit_linear(
        const int32_t* tokens,
        int T,
        const PleNgramHistory& history,
        uint8_t* dst_pinned,
        uint64_t* ready_seq_host_ptr = nullptr,
        uint64_t ready_seq_val = 0ULL
    ) {
        if (!running_.load(std::memory_order_acquire)) {
            throw std::logic_error("TreePleAsyncPrefetcher::submit_linear: not running");
        }
        if (tokens == nullptr || dst_pinned == nullptr || T <= 0 || T > kMaxLinearT) {
            throw std::invalid_argument("TreePleAsyncPrefetcher::submit_linear: invalid arguments");
        }
        Slot& s = claim_slot();
        s.is_tree            = false;
        s.T_valid            = T;
        s.T_run              = T;
        s.history            = history;
        s.dst_pinned         = dst_pinned;
        s.has_predecoded_t0  = false;
        s.ready_seq_host_ptr = ready_seq_host_ptr;
        s.ready_seq_val      = ready_seq_val;
        std::memcpy(s.tokens, tokens, static_cast<size_t>(T) * sizeof(int32_t));
        return publish_slot(s);
    }

    bool is_ticket_done(uint64_t ticket) const noexcept {
        return completed_ticket_.load(std::memory_order_acquire) >= ticket;
    }

    void wait_ticket(uint64_t ticket) const {
        while (completed_ticket_.load(std::memory_order_acquire) < ticket) {
            OPTC_CPU_PAUSE();
        }
        if (has_exception_.load(std::memory_order_acquire)) {
            std::exception_ptr ex;
            {
                std::lock_guard<std::mutex> lk(mu_);
                ex = last_ex_;
                last_ex_ = nullptr;
                has_exception_.store(false, std::memory_order_relaxed);
            }
            if (ex) std::rethrow_exception(ex);
        }
    }

private:
    struct alignas(64) Slot {
        bool            is_tree            = true;
        bool            has_predecoded_t0  = false;
        int             T_valid            = 0;
        int             T_run              = 0;
        PleNgramHistory history{};
        uint8_t*        dst_pinned         = nullptr;
        uint64_t*       ready_seq_host_ptr = nullptr;
        uint64_t        ready_seq_val      = 0ULL;
        uint64_t        ticket             = 0ULL;
        int32_t         tokens[kMaxLinearT]   = {};
        int32_t         parents[kMaxTreeT]    = {};
        uint8_t         predecoded_t0[kPleEmbedDim] = {};
    };

    Slot& claim_slot() noexcept {
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        while ((t - head_.load(std::memory_order_acquire)) >= kQueueCap) {
            OPTC_CPU_PAUSE();
        }
        Slot& s = ring_[t & kQueueMask];
        s.ticket = t + 1ULL;
        return s;
    }

    uint64_t publish_slot(Slot& s) noexcept {
        const uint64_t ticket = s.ticket;
        stat_submitted_.fetch_add(1, std::memory_order_relaxed);
        tail_.store(ticket, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst)) {
            stat_cv_wakes_.fetch_add(1, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(mu_);
            }
            cv_.notify_one();
        } else {
            stat_hot_wakes_.fetch_add(1, std::memory_order_relaxed);
        }
        return ticket;
    }

    void worker_loop() noexcept {
#ifdef _WIN32
        if (cfg_.elevate_priority) {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        }
#endif
        const auto spin_dur = std::chrono::microseconds(cfg_.spin_us);
        for (;;) {
            const uint64_t h = head_.load(std::memory_order_relaxed);
            if (tail_.load(std::memory_order_acquire) == h) {
                if (stop_.load(std::memory_order_acquire)) return;
                bool woke = false;
                if (cfg_.spin_us > 0) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (;;) {
                        for (int k = 0; k < 256; ++k) {
                            OPTC_CPU_PAUSE();
                            if (tail_.load(std::memory_order_acquire) != h ||
                                stop_.load(std::memory_order_acquire)) {
                                woke = true;
                                break;
                            }
                        }
                        if (woke) break;
                        if ((std::chrono::steady_clock::now() - t0) >= spin_dur) break;
                    }
                }
                if (!woke) {
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.store(true, std::memory_order_seq_cst);
                    cv_.wait(lk, [&]() {
                        return stop_.load(std::memory_order_seq_cst) ||
                               tail_.load(std::memory_order_seq_cst) != h;
                    });
                    sleeping_.store(false, std::memory_order_relaxed);
                }
            }
            if (stop_.load(std::memory_order_acquire) && tail_.load(std::memory_order_acquire) == h) return;
            if (tail_.load(std::memory_order_acquire) == h) continue;

            const auto t_beg = std::chrono::steady_clock::now();
            const Slot& req = ring_[h & kQueueMask];
            try {
                if (req.is_tree) {
                    store_->gather_tokens_tree(
                        req.tokens, req.parents, req.T_valid, req.history, req.dst_pinned,
                        req.has_predecoded_t0 ? req.predecoded_t0 : nullptr);
                    const size_t tb = store_->token_bytes();
                    for (int t = req.T_valid; t < req.T_run; ++t) {
                        std::memcpy(req.dst_pinned + static_cast<size_t>(t) * tb, req.dst_pinned, tb);
                    }
                } else {
                    store_->gather_tokens(req.tokens, req.T_valid, req.history, req.dst_pinned);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu_);
                if (!last_ex_) last_ex_ = std::current_exception();
                has_exception_.store(true, std::memory_order_release);
            }

            if (req.ready_seq_host_ptr != nullptr) {
                std::atomic_thread_fence(std::memory_order_release);
                *reinterpret_cast<volatile uint64_t*>(req.ready_seq_host_ptr) = req.ready_seq_val;
            }
            const auto t_end = std::chrono::steady_clock::now();
            const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_beg).count();
            last_exec_ns_.store(ns > 0 ? static_cast<uint64_t>(ns) : 0ULL, std::memory_order_relaxed);
            stat_completed_.fetch_add(1, std::memory_order_relaxed);

            const uint64_t done_tk = req.ticket;
            head_.store(h + 1ULL, std::memory_order_release);
            completed_ticket_.store(done_tk, std::memory_order_release);
        }
    }

    const HostPleStore* store_ = nullptr;
    Config              cfg_{};
    Slot                ring_[kQueueCap]{};

    alignas(64) std::atomic<uint64_t> head_{0};
    alignas(64) std::atomic<uint64_t> tail_{0};
    alignas(64) std::atomic<uint64_t> completed_ticket_{0};
    alignas(64) std::atomic<bool>     sleeping_{false};
    alignas(64) std::atomic<bool>     stop_{false};
    std::atomic<bool>                 running_{false};
    mutable std::atomic<bool>         has_exception_{false};

    mutable std::mutex         mu_;
    std::condition_variable    cv_;
    std::thread                worker_;
    mutable std::exception_ptr last_ex_ = nullptr;

    std::atomic<uint64_t> stat_submitted_{0};
    std::atomic<uint64_t> stat_completed_{0};
    std::atomic<uint64_t> stat_tree_reqs_{0};
    std::atomic<uint64_t> stat_hot_wakes_{0};
    std::atomic<uint64_t> stat_cv_wakes_{0};
    std::atomic<uint64_t> last_exec_ns_{0};
};

} // namespace optc
