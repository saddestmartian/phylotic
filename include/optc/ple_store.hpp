#pragma once
// Option C Host-RAM PLE Streaming Store (`ple_store.hpp`)
// Exact Qwen4-35B-A3B Layer-1 Per-Layer N-gram Embedding (PLE) host-RAM / mmap store:
//   - Exact Qwen4MoeTextNGramEmbedding hash (16 heads: 8 bigram + 8 trigram, EOS history tracking)
//   - Zero-copy mmap FP8 E4M3 mode (128 B/head = 2048 B/token) OR resident INT4-mid host RAM mode
//     (72 B/head = 1152 B/token, ~10.73 GiB aligned host RAM, parallel load + quantize)
//   - Pinned host staging buffer -> async H2D DMA -> GPU `ple_dequant_*_kernel` (100% CUDA-Graph safe!)
//   - Cross-platform Windows (CreateFileMapping/MapViewOfFile/_aligned_malloc) + POSIX (mmap/pread).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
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

enum class HostPleStorageMode : uint8_t {
    NONE          = 0,
    MMAP_FP8      = 1,
    RESIDENT_INT4 = 2,
    DF11_FP8      = 3,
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
__global__ void ple_dequant_fp8_e4m3_kernel(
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
__global__ void ple_dequant_int4_mid_kernel(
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
__global__ void __launch_bounds__(128) ple_vram_cache_scatter_kernel(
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

class HostPleStore {
public:
    HostPleStore() = default;
    ~HostPleStore() { close(); }

    HostPleStore(const HostPleStore&) = delete;
    HostPleStore& operator=(const HostPleStore&) = delete;

    const PleHashParams& params() const noexcept { return params_; }
    HostPleStorageMode mode() const noexcept { return mode_; }
    bool is_int4() const noexcept { return int4_; }
    bool is_df11() const noexcept { return mode_ == HostPleStorageMode::DF11_FP8; }
    bool is_df11_mmap() const noexcept { return mode_ == HostPleStorageMode::DF11_FP8 && df11_is_mmap_; }
    size_t row_bytes() const noexcept { return row_bytes_; }
    size_t token_bytes() const noexcept { return static_cast<size_t>(kPleNgramHeads) * row_bytes_; }
    size_t df11_resident_bytes() const noexcept { return df11_bytes_; }
    bool is_loaded() const noexcept {
        if (mode_ == HostPleStorageMode::DF11_FP8) return df11_sm_ != nullptr && df11_exp_ != nullptr;
        return !shard_base_.empty() && shard_base_[0] != nullptr;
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

        // Build 16 MiB parallel read jobs across all 4 sections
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
    }

    // Alias matching `open_safetensors` naming convention
    void open_df11(const std::string& df11_path, const PleHashParams& base_params = PleHashParams{}) {
        load_df11(df11_path, base_params);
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

    // Unified single-row exact 128B FP8 fetch (works for both DF11_FP8 and MMAP_FP8 modes!)
    inline void fetch_fp8_row(uint64_t row_id, uint8_t* dst_128) const {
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
                if (mode_ == HostPleStorageMode::DF11_FP8) {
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
                const int p = parents[t];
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
        stop_df11_bg_warm();
        stop_df11_pool();
        stop_pool();
        vram_cache_.free();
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

} // namespace optc
