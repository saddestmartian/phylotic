#pragma once
// Phylotic Cross-Model Persistent NVMe Disk KV Prefix Cache (`disk_kv_cache.hpp`)
// Pure C++20 header-only — ZERO CUDA headers, ZERO third-party dependencies!
//
// Layout:
//   <kv_cache_dir>/<sanitized_model_fingerprint>/<prefix_hash_hex>.kvcache
//
// Binary format (`DiskKvFileHeader`, 96 bytes fixed little-endian + variable strings + payload):
//   [0..7]   magic            = "PHYLKV01"
//   [8..11]  format_version   = 1
//   [12..15] header_bytes     = 96
//   [16..23] token_count      (uint64_t)
//   [24..31] payload_bytes    (uint64_t)
//   [32..39] created_unix_ms  (uint64_t)
//   [40..43] model_fp_len     (uint32_t)
//   [44..47] kv_mode_len      (uint32_t)
//   [48..51] flags            (uint32_t)
//   [52..55] header_crc32c    (uint32_t — CRC32C of header fields [0..52) + payload_sha256 + model_fp + kv_mode)
//   [56..87] payload_sha256   (32 bytes — FIPS 180-4 SHA-256 of payload)
//   [88..95] reserved         (uint64_t = 0)
//   [96..]   model_fingerprint bytes (`model_fp_len`)
//            kv_mode bytes (`kv_mode_len`)
//            raw binary payload (`payload_bytes`)
//
// Guarantees:
//   - Atomic writes via same-directory temp file + atomic replace (`MoveFileExW` on Windows / `rename` on POSIX)
//   - Full SHA-256 payload integrity + CRC32C header integrity + model_fingerprint & kv_mode strict matching
//   - Global LRU eviction across all model subdirectories enforcing `--kv-cache-max-gb` / `max_bytes`

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#if defined(_M_X64) || defined(__x86_64__)
#  define OPTC_DISK_KV_X86_64 1
#  if defined(_MSC_VER)
#    include <intrin.h>
#    include <immintrin.h>
#  else
#    include <cpuid.h>
#    include <immintrin.h>
#  endif
#else
#  define OPTC_DISK_KV_X86_64 0
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace optc {

enum class DiskKvStatus : uint8_t {
    kOk               = 0,
    kNotFound         = 1,
    kErrIo            = 2,
    kErrBadMagic      = 3,
    kErrBadVersion    = 4,
    kErrCorruptHeader = 5,
    kErrModelMismatch = 6,
    kErrKvModeMismatch = 7,
    kErrCorruptPayload = 8,
    kErrInvalidArg    = 9,
};

inline const char* disk_kv_status_str(DiskKvStatus st) noexcept {
    switch (st) {
        case DiskKvStatus::kOk:                return "ok";
        case DiskKvStatus::kNotFound:          return "not_found";
        case DiskKvStatus::kErrIo:             return "io_error";
        case DiskKvStatus::kErrBadMagic:       return "bad_magic";
        case DiskKvStatus::kErrBadVersion:     return "bad_version";
        case DiskKvStatus::kErrCorruptHeader:  return "corrupt_header";
        case DiskKvStatus::kErrModelMismatch:  return "model_mismatch";
        case DiskKvStatus::kErrKvModeMismatch: return "kv_mode_mismatch";
        case DiskKvStatus::kErrCorruptPayload: return "corrupt_payload";
        case DiskKvStatus::kErrInvalidArg:     return "invalid_arg";
    }
    return "unknown";
}

struct DiskKvEvictStats {
    size_t   files_evicted   = 0;
    uint64_t bytes_evicted   = 0;
    uint64_t remaining_bytes = 0;
};

struct DiskKvEntryMeta {
    std::string model_fingerprint;
    std::string prefix_hash_hex;
    std::string kv_mode;
    uint64_t    token_count     = 0;
    uint64_t    payload_bytes   = 0;
    uint64_t    file_bytes      = 0;
    uint64_t    created_unix_ms = 0;
    std::filesystem::path path;
};

namespace detail {

// Pure C++20 Castagnoli CRC32C (0x82F63B78 reflected polynomial)
class Crc32c {
public:
    static uint32_t update(uint32_t crc, const void* data, size_t len) noexcept {
        const auto& tbl = table();
        const auto* p = static_cast<const uint8_t*>(data);
        uint32_t c = ~crc;
        for (size_t i = 0; i < len; ++i) {
            c = tbl[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
        }
        return ~c;
    }

    static uint32_t compute(const void* data, size_t len) noexcept {
        return update(0u, data, len);
    }

private:
    static const std::array<uint32_t, 256>& table() noexcept {
        static const std::array<uint32_t, 256> t = []() {
            std::array<uint32_t, 256> arr{};
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (int k = 0; k < 8; ++k) {
                    c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
                }
                arr[i] = c;
            }
            return arr;
        }();
        return t;
    }
};

// Pure C++20 FIPS 180-4 SHA-256 with runtime-CPUID x86-64 SHA-NI acceleration (zero external DLLs!)
class Sha256 {
public:
    Sha256() noexcept { reset(); }

    static bool sha_ni_supported() noexcept {
        static const bool s_supported = detect_sha_ni();
        return s_supported;
    }

    void reset() noexcept {
        state_ = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
        };
        total_bytes_ = 0;
        buf_len_ = 0;
    }

    void update(const void* data, size_t len) noexcept {
        update_impl(data, len, sha_ni_supported());
    }

    void update_scalar(const void* data, size_t len) noexcept {
        update_impl(data, len, /*use_shani=*/false);
    }

    std::array<uint8_t, 32> final_bytes() noexcept {
        return final_bytes_impl(sha_ni_supported());
    }

    std::array<uint8_t, 32> final_bytes_scalar() noexcept {
        return final_bytes_impl(/*use_shani=*/false);
    }

    static std::array<uint8_t, 32> digest(const void* data, size_t len) noexcept {
        Sha256 h;
        h.update(data, len);
        return h.final_bytes();
    }

    static std::array<uint8_t, 32> digest_scalar(const void* data, size_t len) noexcept {
        Sha256 h;
        h.update_scalar(data, len);
        return h.final_bytes_scalar();
    }

    static std::string to_hex(const std::array<uint8_t, 32>& d) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (size_t i = 0; i < 32; ++i) {
            out[i * 2 + 0] = kHex[(d[i] >> 4) & 0xFu];
            out[i * 2 + 1] = kHex[d[i] & 0xFu];
        }
        return out;
    }

private:
    static bool detect_sha_ni() noexcept {
#if OPTC_DISK_KV_X86_64
#  if defined(_MSC_VER)
        int info0[4] = {0, 0, 0, 0};
        __cpuid(info0, 0);
        if (info0[0] < 7) return false;
        int info1[4] = {0, 0, 0, 0};
        __cpuid(info1, 1);
        const bool has_ssse3  = (info1[2] & (1 << 9)) != 0;
        const bool has_sse4_1 = (info1[2] & (1 << 19)) != 0;
        if (!has_ssse3 || !has_sse4_1) return false;
        int info7[4] = {0, 0, 0, 0};
        __cpuidex(info7, 7, 0);
        return (info7[1] & (1 << 29)) != 0;
#  else
        if (__get_cpuid_max(0, nullptr) < 7u) return false;
        unsigned int a = 0, b = 0, c = 0, d = 0;
        __cpuid(1, a, b, c, d);
        const bool has_ssse3  = (c & (1u << 9)) != 0u;
        const bool has_sse4_1 = (c & (1u << 19)) != 0u;
        if (!has_ssse3 || !has_sse4_1) return false;
        __cpuid_count(7, 0, a, b, c, d);
        return (b & (1u << 29)) != 0u;
#  endif
#else
        return false;
#endif
    }

    void update_impl(const void* data, size_t len, bool use_shani) noexcept {
        if (!data || len == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        total_bytes_ += static_cast<uint64_t>(len);
        if (buf_len_ > 0) {
            const size_t take = (std::min)(len, 64 - buf_len_);
            std::memcpy(buf_.data() + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64) {
                compress_blocks(buf_.data(), 1, use_shani);
                buf_len_ = 0;
            }
        }
        const size_t full_blocks = len / 64;
        if (full_blocks > 0) {
            compress_blocks(p, full_blocks, use_shani);
            p += full_blocks * 64;
            len -= full_blocks * 64;
        }
        if (len > 0) {
            std::memcpy(buf_.data(), p, len);
            buf_len_ = len;
        }
    }

    std::array<uint8_t, 32> final_bytes_impl(bool use_shani) noexcept {
        const uint64_t total_bits = total_bytes_ * 8ULL;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            std::memset(buf_.data() + buf_len_, 0, 64 - buf_len_);
            compress_blocks(buf_.data(), 1, use_shani);
            buf_len_ = 0;
        }
        std::memset(buf_.data() + buf_len_, 0, 56 - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xFFu);
        }
        compress_blocks(buf_.data(), 1, use_shani);

        std::array<uint8_t, 32> digest{};
        for (int i = 0; i < 8; ++i) {
            digest[i * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
            digest[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
            digest[i * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
            digest[i * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
        }
        return digest;
    }

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress_blocks(const uint8_t* p, size_t n_blocks, bool use_shani) noexcept {
#if OPTC_DISK_KV_X86_64
        if (use_shani) {
            compress_blocks_shani(p, n_blocks);
            return;
        }
#else
        (void)use_shani;
#endif
        for (size_t i = 0; i < n_blocks; ++i) {
            compress_scalar(p + i * 64);
        }
    }

#if OPTC_DISK_KV_X86_64
#if !defined(_MSC_VER)
    __attribute__((target("sha,sse4.1,ssse3")))
#endif
    void compress_blocks_shani(const uint8_t* p, size_t n_blocks) noexcept {
        const __m128i shuf_mask = _mm_set_epi8(
            12, 13, 14, 15,  8,  9, 10, 11,
             4,  5,  6,  7,  0,  1,  2,  3);

        // Load state_[0..7] = {a,b,c,d, e,f,g,h} -> state0 = [a,b,e,f], state1 = [c,d,g,h]
        const __m128i abcd_rev = _mm_shuffle_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(state_.data())), 0x1B);
        const __m128i efgh_rev = _mm_shuffle_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(state_.data() + 4)), 0x1B);
        __m128i state0 = _mm_unpackhi_epi64(efgh_rev, abcd_rev); // [a, b, e, f]
        __m128i state1 = _mm_unpacklo_epi64(efgh_rev, abcd_rev); // [c, d, g, h]

        for (size_t blk = 0; blk < n_blocks; ++blk, p += 64) {
            const __m128i abef_save = state0;
            const __m128i cdgh_save = state1;

            __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p +  0)), shuf_mask);
            __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16)), shuf_mask);
            __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32)), shuf_mask);
            __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48)), shuf_mask);

            __m128i msg, tmp;

            // Rounds 0..3
            msg    = _mm_add_epi32(msg0, _mm_set_epi32(0xe9b5dba5u, 0xb5c0fbcfu, 0x71374491u, 0x428a2f98u));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            msg    = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

            // Rounds 4..7
            msg    = _mm_add_epi32(msg1, _mm_set_epi32(0xab1c5ed5u, 0x923f82a4u, 0x59f111f1u, 0x3956c25bu));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            msg    = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            msg0   = _mm_sha256msg1_epu32(msg0, msg1);

            // Rounds 8..11
            msg    = _mm_add_epi32(msg2, _mm_set_epi32(0x550c7dc3u, 0x243185beu, 0x12835b01u, 0xd807aa98u));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            msg    = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            msg1   = _mm_sha256msg1_epu32(msg1, msg2);

            // Rounds 12..15
            msg    = _mm_add_epi32(msg3, _mm_set_epi32(0xc19bf174u, 0x9bdc06a7u, 0x80deb1feu, 0x72be5d74u));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            tmp    = _mm_alignr_epi8(msg3, msg2, 4);
            msg0   = _mm_add_epi32(msg0, tmp);
            msg0   = _mm_sha256msg2_epu32(msg0, msg3);
            msg    = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            msg2   = _mm_sha256msg1_epu32(msg2, msg3);

            // Rounds 16..19
            msg    = _mm_add_epi32(msg0, _mm_set_epi32(0x240ca1ccu, 0x0fc19dc6u, 0xefbe4786u, 0xe49b69c1u));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            tmp    = _mm_alignr_epi8(msg0, msg3, 4);
            msg1   = _mm_add_epi32(msg1, tmp);
            msg1   = _mm_sha256msg2_epu32(msg1, msg0);
            msg    = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            msg3   = _mm_sha256msg1_epu32(msg3, msg0);

            // Rounds 20..23
            msg    = _mm_add_epi32(msg1, _mm_set_epi32(0x76f988dau, 0x5cb0a9dcu, 0x4a7484aau, 0x2de92c6fu));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            tmp    = _mm_alignr_epi8(msg1, msg0, 4);
            msg2   = _mm_add_epi32(msg2, tmp);
            msg2   = _mm_sha256msg2_epu32(msg2, msg1);
            msg    = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            msg0   = _mm_sha256msg1_epu32(msg0, msg1);

            // Rounds 24..27
            msg    = _mm_add_epi32(msg2, _mm_set_epi32(0xbf597fc7u, 0xb00327c8u, 0xa831c66du, 0x983e5152u));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            tmp    = _mm_alignr_epi8(msg2, msg1, 4);
            msg3   = _mm_add_epi32(msg3, tmp);
            msg3   = _mm_sha256msg2_epu32(msg3, msg2);
            msg    = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            msg1   = _mm_sha256msg1_epu32(msg1, msg2);

            // Rounds 28..31
            msg    = _mm_add_epi32(msg3, _mm_set_epi32(0x14292967u, 0x06ca6351u, 0xd5a79147u, 0xc6e00bf3u));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            tmp    = _mm_alignr_epi8(msg3, msg2, 4);
            msg0   = _mm_add_epi32(msg0, tmp);
            msg0   = _mm_sha256msg2_epu32(msg0, msg3);
            msg    = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            msg2   = _mm_sha256msg1_epu32(msg2, msg3);

            // Rounds 32..35
            msg    = _mm_add_epi32(msg0, _mm_set_epi32(0x53380d13u, 0x4d2c6dfcu, 0x2e1b2138u, 0x27b70a85u));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            tmp    = _mm_alignr_epi8(msg0, msg3, 4);
            msg1   = _mm_add_epi32(msg1, tmp);
            msg1   = _mm_sha256msg2_epu32(msg1, msg0);
            msg    = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            msg3   = _mm_sha256msg1_epu32(msg3, msg0);

            // Rounds 36..39
            msg    = _mm_add_epi32(msg1, _mm_set_epi32(0x92722c85u, 0x81c2c92eu, 0x766a0abbu, 0x650a7354u));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            tmp    = _mm_alignr_epi8(msg1, msg0, 4);
            msg2   = _mm_add_epi32(msg2, tmp);
            msg2   = _mm_sha256msg2_epu32(msg2, msg1);
            msg    = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            msg0   = _mm_sha256msg1_epu32(msg0, msg1);

            // Rounds 40..43
            msg    = _mm_add_epi32(msg2, _mm_set_epi32(0xc76c51a3u, 0xc24b8b70u, 0xa81a664bu, 0xa2bfe8a1u));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            tmp    = _mm_alignr_epi8(msg2, msg1, 4);
            msg3   = _mm_add_epi32(msg3, tmp);
            msg3   = _mm_sha256msg2_epu32(msg3, msg2);
            msg    = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            msg1   = _mm_sha256msg1_epu32(msg1, msg2);

            // Rounds 44..47
            msg    = _mm_add_epi32(msg3, _mm_set_epi32(0x106aa070u, 0xf40e3585u, 0xd6990624u, 0xd192e819u));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            tmp    = _mm_alignr_epi8(msg3, msg2, 4);
            msg0   = _mm_add_epi32(msg0, tmp);
            msg0   = _mm_sha256msg2_epu32(msg0, msg3);
            msg    = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            msg2   = _mm_sha256msg1_epu32(msg2, msg3);

            // Rounds 48..51
            msg    = _mm_add_epi32(msg0, _mm_set_epi32(0x34b0bcb5u, 0x2748774cu, 0x1e376c08u, 0x19a4c116u));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            tmp    = _mm_alignr_epi8(msg0, msg3, 4);
            msg1   = _mm_add_epi32(msg1, tmp);
            msg1   = _mm_sha256msg2_epu32(msg1, msg0);
            msg    = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            msg3   = _mm_sha256msg1_epu32(msg3, msg0);

            // Rounds 52..55
            msg    = _mm_add_epi32(msg1, _mm_set_epi32(0x682e6ff3u, 0x5b9cca4fu, 0x4ed8aa4au, 0x391c0cb3u));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            tmp    = _mm_alignr_epi8(msg1, msg0, 4);
            msg2   = _mm_add_epi32(msg2, tmp);
            msg2   = _mm_sha256msg2_epu32(msg2, msg1);
            msg    = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

            // Rounds 56..59
            msg    = _mm_add_epi32(msg2, _mm_set_epi32(0x8cc70208u, 0x84c87814u, 0x78a5636fu, 0x748f82eeu));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            tmp    = _mm_alignr_epi8(msg2, msg1, 4);
            msg3   = _mm_add_epi32(msg3, tmp);
            msg3   = _mm_sha256msg2_epu32(msg3, msg2);
            msg    = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

            // Rounds 60..63
            msg    = _mm_add_epi32(msg3, _mm_set_epi32(0xc67178f2u, 0xbef9a3f7u, 0xa4506cebu, 0x90befffau));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            msg    = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

            state0 = _mm_add_epi32(state0, abef_save);
            state1 = _mm_add_epi32(state1, cdgh_save);
        }

        // Unpack [a,b,e,f] & [c,d,g,h] back to state_[0..7] = {a,b,c,d, e,f,g,h}
        const __m128i out_abcd = _mm_shuffle_epi32(_mm_unpackhi_epi64(state1, state0), 0x1B);
        const __m128i out_efgh = _mm_shuffle_epi32(_mm_unpacklo_epi64(state1, state0), 0x1B);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(state_.data()),     out_abcd);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(state_.data() + 4), out_efgh);
    }
#endif

    void compress_scalar(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8)  |
                   (static_cast<uint32_t>(block[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    std::array<uint8_t, 64> buf_{};
    uint64_t total_bytes_ = 0;
    size_t   buf_len_     = 0;
};

inline void put_u32_le(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void put_u64_le(uint8_t* p, uint64_t v) noexcept {
    put_u32_le(p,     static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    put_u32_le(p + 4, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFULL));
}

inline uint32_t get_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t get_u64_le(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(get_u32_le(p)) |
           (static_cast<uint64_t>(get_u32_le(p + 4)) << 32);
}

} // namespace detail

class DiskKvCache {
public:
    static constexpr uint32_t kFormatVersion    = 1;
    static constexpr uint32_t kHeaderBytes      = 96;
    static constexpr uint64_t kDefaultMaxGb     = 32;
    static constexpr uint32_t kMaxMetaStrLen    = 512;
    static constexpr char     kMagic[8]         = {'P', 'H', 'Y', 'L', 'K', 'V', '0', '1'};

    explicit DiskKvCache(std::filesystem::path root_dir, uint64_t max_bytes = kDefaultMaxGb * 1024ULL * 1024ULL * 1024ULL)
        : root_dir_(std::move(root_dir)), max_bytes_(max_bytes) {}

    static DiskKvCache from_gb(std::filesystem::path root_dir, size_t max_gb = kDefaultMaxGb) {
        const uint64_t gb = static_cast<uint64_t>((std::max)(static_cast<size_t>(1), max_gb));
        return DiskKvCache(std::move(root_dir), gb * 1024ULL * 1024ULL * 1024ULL);
    }

    const std::filesystem::path& root_dir() const noexcept { return root_dir_; }
    uint64_t max_bytes() const noexcept { return max_bytes_; }
    void set_max_bytes(uint64_t max_bytes) noexcept { max_bytes_ = max_bytes; }

    static std::string sha256_hex(const void* data, size_t len) {
        return detail::Sha256::to_hex(detail::Sha256::digest(data, len));
    }

    // Deterministic 128-bit (32 hex chars) or 256-bit (64 hex chars) prefix hash from token IDs
    static std::string hash_tokens_hex(const int32_t* tokens, size_t count, size_t hex_chars = 32) {
        detail::Sha256 h;
        const uint64_t n = static_cast<uint64_t>(count);
        uint8_t nbuf[8];
        detail::put_u64_le(nbuf, n);
        h.update(nbuf, sizeof(nbuf));
        if (tokens && count > 0) {
            h.update(tokens, count * sizeof(int32_t));
        }
        std::string full = detail::Sha256::to_hex(h.final_bytes());
        if (hex_chars > 0 && hex_chars < full.size()) {
            full.resize(hex_chars);
        }
        return full;
    }

    static std::string hash_tokens_hex(const std::vector<int32_t>& tokens, size_t hex_chars = 32) {
        return hash_tokens_hex(tokens.data(), tokens.size(), hex_chars);
    }

    static std::string make_model_fingerprint(
        const std::string& model_id,
        const std::string& arch_family,
        uint64_t file_size_bytes
    ) {
        const std::string raw = model_id + "|" + arch_family + "|" + std::to_string(file_size_bytes);
        return sanitize_component(model_id, 40) + "_" + sha256_hex(raw.data(), raw.size()).substr(0, 16);
    }

    static std::string sanitize_component(const std::string& raw, size_t max_len = 80) {
        std::string out;
        out.reserve((std::min)(raw.size(), max_len));
        for (char c : raw) {
            const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                            (c >= '0' && c <= '9') || c == '-' || c == '_';
            out.push_back(ok ? c : '_');
            if (out.size() >= max_len) break;
        }
        if (out.empty()) out = "default";
        return out;
    }

    std::filesystem::path entry_path(const std::string& model_fingerprint, const std::string& prefix_hash_hex) const {
        return root_dir_ / sanitize_component(model_fingerprint) / (sanitize_component(prefix_hash_hex, 64) + ".kvcache");
    }

    // Atomically write a binary KV prefix snapshot (temp file -> flush -> atomic replace -> LRU quota check).
    DiskKvStatus put(
        const std::string& model_fingerprint,
        const std::string& prefix_hash_hex,
        const std::string& kv_mode,
        uint64_t token_count,
        const void* payload,
        size_t payload_bytes,
        uint32_t flags = 0,
        DiskKvEvictStats* out_evict = nullptr
    ) {
        if (root_dir_.empty() || model_fingerprint.empty() || prefix_hash_hex.empty() ||
            model_fingerprint.size() > kMaxMetaStrLen || kv_mode.size() > kMaxMetaStrLen ||
            (payload_bytes > 0 && payload == nullptr)) {
            return DiskKvStatus::kErrInvalidArg;
        }

        const std::filesystem::path dst = entry_path(model_fingerprint, prefix_hash_hex);
        std::error_code ec;
        std::filesystem::create_directories(dst.parent_path(), ec);
        if (ec) {
            return DiskKvStatus::kErrIo;
        }

        const auto payload_digest = detail::Sha256::digest(payload, payload_bytes);
        const uint64_t now_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());

        std::array<uint8_t, kHeaderBytes> hdr{};
        std::memcpy(hdr.data(), kMagic, 8);
        detail::put_u32_le(hdr.data() + 8,  kFormatVersion);
        detail::put_u32_le(hdr.data() + 12, kHeaderBytes);
        detail::put_u64_le(hdr.data() + 16, token_count);
        detail::put_u64_le(hdr.data() + 24, static_cast<uint64_t>(payload_bytes));
        detail::put_u64_le(hdr.data() + 32, now_ms);
        detail::put_u32_le(hdr.data() + 40, static_cast<uint32_t>(model_fingerprint.size()));
        detail::put_u32_le(hdr.data() + 44, static_cast<uint32_t>(kv_mode.size()));
        detail::put_u32_le(hdr.data() + 48, flags);
        std::memcpy(hdr.data() + 56, payload_digest.data(), 32);
        detail::put_u64_le(hdr.data() + 88, 0ULL);

        uint32_t hcrc = detail::Crc32c::update(0u, hdr.data(), 52);
        hcrc = detail::Crc32c::update(hcrc, hdr.data() + 56, 40);
        hcrc = detail::Crc32c::update(hcrc, model_fingerprint.data(), model_fingerprint.size());
        hcrc = detail::Crc32c::update(hcrc, kv_mode.data(), kv_mode.size());
        detail::put_u32_le(hdr.data() + 52, hcrc);

        const uint64_t pid = current_process_id();
        const uint64_t seq = temp_seq_.fetch_add(1, std::memory_order_relaxed);
        const std::filesystem::path tmp = dst.parent_path() /
            (dst.filename().string() + ".tmp." + std::to_string(pid) + "." + std::to_string(seq));

        if (!write_entry_file(tmp, hdr, model_fingerprint, kv_mode, payload, payload_bytes)) {
            std::filesystem::remove(tmp, ec);
            return DiskKvStatus::kErrIo;
        }

        if (!atomic_replace_file(tmp, dst)) {
            std::filesystem::remove(tmp, ec);
            return DiskKvStatus::kErrIo;
        }

        touch_monotonic_mtime(dst);

        const DiskKvEvictStats ev = enforce_quota(dst);
        if (out_evict) *out_evict = ev;
        return DiskKvStatus::kOk;
    }

    // Read & validate a cached prefix snapshot. Rejects missing, corrupt, or mismatched entries.
    // Uses sequential large-chunk OS I/O pipelined with L3-hot SHA-NI verification!
    // Touches entry mtime on hit for true LRU recency.
    DiskKvStatus get(
        const std::string& expected_model_fingerprint,
        const std::string& prefix_hash_hex,
        const std::string& expected_kv_mode,
        std::vector<uint8_t>& out_payload,
        uint64_t* out_token_count = nullptr,
        uint32_t* out_flags = nullptr
    ) {
        out_payload.clear();
        if (out_token_count) *out_token_count = 0;
        if (out_flags) *out_flags = 0;

        if (root_dir_.empty() || expected_model_fingerprint.empty() || prefix_hash_hex.empty()) {
            return DiskKvStatus::kErrInvalidArg;
        }

        const std::filesystem::path src = entry_path(expected_model_fingerprint, prefix_hash_hex);
        std::vector<uint8_t> buf;
        uint64_t token_count = 0;
        uint32_t flags = 0;
        const DiskKvStatus st = read_and_verify_entry_file(
            src, expected_model_fingerprint, expected_kv_mode, buf, token_count, flags);
        if (st != DiskKvStatus::kOk) {
            return st;
        }

        touch_monotonic_mtime(src);

        out_payload = std::move(buf);
        if (out_token_count) *out_token_count = token_count;
        if (out_flags) *out_flags = flags;
        return DiskKvStatus::kOk;
    }

    // Read only header metadata (fast scan for startup warming without reading full payloads).
    bool read_entry_meta(const std::filesystem::path& file_path, DiskKvEntryMeta& out_meta) const {
        out_meta = DiskKvEntryMeta{};
        std::error_code ec;
        const uint64_t fsz = std::filesystem::file_size(file_path, ec);
        if (ec || fsz < kHeaderBytes) return false;

        std::ifstream ifs(file_path, std::ios::binary);
        if (!ifs.is_open()) return false;
        std::array<uint8_t, kHeaderBytes> hdr{};
        ifs.read(reinterpret_cast<char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        if (ifs.gcount() != static_cast<std::streamsize>(kHeaderBytes)) return false;
        if (std::memcmp(hdr.data(), kMagic, 8) != 0) return false;
        if (detail::get_u32_le(hdr.data() + 8) != kFormatVersion) return false;
        if (detail::get_u32_le(hdr.data() + 12) != kHeaderBytes) return false;

        const uint32_t fp_len = detail::get_u32_le(hdr.data() + 40);
        const uint32_t kv_len = detail::get_u32_le(hdr.data() + 44);
        const uint64_t payload_bytes = detail::get_u64_le(hdr.data() + 24);
        if (fp_len > kMaxMetaStrLen || kv_len > kMaxMetaStrLen) return false;
        if (static_cast<uint64_t>(kHeaderBytes) + fp_len + kv_len + payload_bytes != fsz) return false;

        std::string fp(fp_len, '\0'), kv(kv_len, '\0');
        if (fp_len > 0) ifs.read(fp.data(), static_cast<std::streamsize>(fp_len));
        if (kv_len > 0) ifs.read(kv.data(), static_cast<std::streamsize>(kv_len));
        if (!ifs.good()) return false;

        uint32_t calc_hcrc = detail::Crc32c::update(0u, hdr.data(), 52);
        calc_hcrc = detail::Crc32c::update(calc_hcrc, hdr.data() + 56, 40);
        calc_hcrc = detail::Crc32c::update(calc_hcrc, fp.data(), fp.size());
        calc_hcrc = detail::Crc32c::update(calc_hcrc, kv.data(), kv.size());
        if (calc_hcrc != detail::get_u32_le(hdr.data() + 52)) return false;

        out_meta.model_fingerprint = std::move(fp);
        out_meta.prefix_hash_hex   = file_path.stem().string();
        out_meta.kv_mode           = std::move(kv);
        out_meta.token_count       = detail::get_u64_le(hdr.data() + 16);
        out_meta.payload_bytes     = payload_bytes;
        out_meta.file_bytes        = fsz;
        out_meta.created_unix_ms   = detail::get_u64_le(hdr.data() + 32);
        out_meta.path              = file_path;
        return true;
    }

    // List valid entries (optionally filtered to one model_fingerprint), ordered MRU-first!
    std::vector<DiskKvEntryMeta> list_entries(const std::string& model_fingerprint_filter = "") const {
        struct Item {
            std::filesystem::file_time_type mtime;
            DiskKvEntryMeta meta;
        };
        std::vector<Item> items;
        std::error_code ec;
        if (root_dir_.empty() || !std::filesystem::exists(root_dir_, ec)) return {};

        const std::filesystem::path scan_root = model_fingerprint_filter.empty()
            ? root_dir_
            : (root_dir_ / sanitize_component(model_fingerprint_filter));
        if (!std::filesystem::exists(scan_root, ec)) return {};

        for (const auto& de : std::filesystem::recursive_directory_iterator(scan_root, ec)) {
            if (ec) break;
            if (!de.is_regular_file(ec)) continue;
            if (de.path().extension() != ".kvcache") continue;
            DiskKvEntryMeta m;
            if (!read_entry_meta(de.path(), m)) continue;
            if (!model_fingerprint_filter.empty() && m.model_fingerprint != model_fingerprint_filter) continue;
            const auto mt = std::filesystem::last_write_time(de.path(), ec);
            items.push_back(Item{mt, std::move(m)});
        }

        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            if (a.mtime != b.mtime) return a.mtime > b.mtime; // MRU first
            return a.meta.prefix_hash_hex < b.meta.prefix_hash_hex;
        });

        std::vector<DiskKvEntryMeta> out;
        out.reserve(items.size());
        for (auto& it : items) out.push_back(std::move(it.meta));
        return out;
    }

    bool remove(const std::string& model_fingerprint, const std::string& prefix_hash_hex) const {
        std::error_code ec;
        return std::filesystem::remove(entry_path(model_fingerprint, prefix_hash_hex), ec);
    }

    uint64_t total_cached_bytes() const {
        uint64_t total = 0;
        std::error_code ec;
        if (root_dir_.empty() || !std::filesystem::exists(root_dir_, ec)) return 0;
        for (const auto& de : std::filesystem::recursive_directory_iterator(root_dir_, ec)) {
            if (ec) break;
            if (de.is_regular_file(ec) && de.path().extension() == ".kvcache") {
                const uint64_t sz = std::filesystem::file_size(de.path(), ec);
                if (!ec) total += sz;
            }
        }
        return total;
    }

    // Global LRU eviction across all model subdirectories under `root_dir_`.
    DiskKvEvictStats enforce_quota(const std::filesystem::path& protect_path = {}) {
        DiskKvEvictStats stats;
        if (root_dir_.empty() || max_bytes_ == 0) return stats;

        struct FileRec {
            std::filesystem::path path;
            uint64_t bytes = 0;
            std::filesystem::file_time_type mtime{};
            bool is_protected = false;
        };

        std::vector<FileRec> files;
        uint64_t total = 0;
        std::error_code ec;
        if (!std::filesystem::exists(root_dir_, ec)) return stats;

        const std::string protect_key = protect_path.empty() ? "" : protect_path.lexically_normal().generic_string();

        for (const auto& de : std::filesystem::recursive_directory_iterator(root_dir_, ec)) {
            if (ec) break;
            if (!de.is_regular_file(ec) || de.path().extension() != ".kvcache") continue;
            const uint64_t sz = std::filesystem::file_size(de.path(), ec);
            if (ec) continue;
            const auto mt = std::filesystem::last_write_time(de.path(), ec);
            if (ec) continue;
            const bool prot = (!protect_key.empty() && de.path().lexically_normal().generic_string() == protect_key);
            files.push_back(FileRec{de.path(), sz, mt, prot});
            total += sz;
        }

        if (total <= max_bytes_) {
            stats.remaining_bytes = total;
            return stats;
        }

        // Oldest mtime first (LRU victim first); tie-break deterministically by path
        std::sort(files.begin(), files.end(), [](const FileRec& a, const FileRec& b) {
            if (a.mtime != b.mtime) return a.mtime < b.mtime;
            return a.path.generic_string() < b.path.generic_string();
        });

        for (const auto& f : files) {
            if (total <= max_bytes_) break;
            if (f.is_protected) continue;
            std::error_code rm_ec;
            if (std::filesystem::remove(f.path, rm_ec) && !rm_ec) {
                total -= f.bytes;
                ++stats.files_evicted;
                stats.bytes_evicted += f.bytes;
            }
        }
        stats.remaining_bytes = total;
        return stats;
    }

private:
    static bool write_entry_file(
        const std::filesystem::path& tmp,
        const std::array<uint8_t, kHeaderBytes>& hdr,
        const std::string& model_fingerprint,
        const std::string& kv_mode,
        const void* payload,
        size_t payload_bytes
    ) noexcept {
#ifdef _WIN32
        const std::wstring wtmp = tmp.wstring();
        HANDLE h = CreateFileW(
            wtmp.c_str(),
            GENERIC_WRITE,
            0,
            nullptr,
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
            nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            return false;
        }
        auto write_all = [&](const void* src, size_t nbytes) -> bool {
            const auto* p = static_cast<const uint8_t*>(src);
            size_t rem = nbytes;
            constexpr size_t kMaxWriteChunk = 64ULL * 1024ULL * 1024ULL;
            while (rem > 0) {
                const DWORD to_write = static_cast<DWORD>((std::min)(rem, kMaxWriteChunk));
                DWORD written = 0;
                if (!WriteFile(h, p, to_write, &written, nullptr) || written == 0) {
                    return false;
                }
                p += written;
                rem -= written;
            }
            return true;
        };
        const bool ok =
            write_all(hdr.data(), hdr.size()) &&
            (model_fingerprint.empty() || write_all(model_fingerprint.data(), model_fingerprint.size())) &&
            (kv_mode.empty() || write_all(kv_mode.data(), kv_mode.size())) &&
            (payload_bytes == 0 || write_all(payload, payload_bytes));
        const BOOL closed = CloseHandle(h);
        return ok && (closed != 0);
#else
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        if (!model_fingerprint.empty()) {
            ofs.write(model_fingerprint.data(), static_cast<std::streamsize>(model_fingerprint.size()));
        }
        if (!kv_mode.empty()) {
            ofs.write(kv_mode.data(), static_cast<std::streamsize>(kv_mode.size()));
        }
        if (payload_bytes > 0) {
            ofs.write(static_cast<const char*>(payload), static_cast<std::streamsize>(payload_bytes));
        }
        ofs.flush();
        return ofs.good();
#endif
    }

    static DiskKvStatus read_and_verify_entry_file(
        const std::filesystem::path& src,
        const std::string& expected_model_fingerprint,
        const std::string& expected_kv_mode,
        std::vector<uint8_t>& out_buf,
        uint64_t& out_token_count,
        uint32_t& out_flags
    ) {
        std::array<uint8_t, kHeaderBytes> hdr{};
        uint64_t actual_file_size = 0;

#ifdef _WIN32
        const std::wstring wsrc = src.wstring();
        HANDLE h = CreateFileW(
            wsrc.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
            nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            const DWORD err = GetLastError();
            if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
                return DiskKvStatus::kNotFound;
            }
            return DiskKvStatus::kErrIo;
        }
        struct HandleGuard {
            HANDLE h;
            ~HandleGuard() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
        } guard{h};

        BY_HANDLE_FILE_INFORMATION fi{};
        if (!GetFileInformationByHandle(h, &fi)) {
            return DiskKvStatus::kErrIo;
        }
        if ((fi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
            return DiskKvStatus::kNotFound;
        }
        actual_file_size = (static_cast<uint64_t>(fi.nFileSizeHigh) << 32) |
                           static_cast<uint64_t>(fi.nFileSizeLow);
        if (actual_file_size < kHeaderBytes) {
            return DiskKvStatus::kErrCorruptHeader;
        }

        auto read_exact = [&](void* dst, size_t nbytes) -> bool {
            auto* p = static_cast<uint8_t*>(dst);
            size_t rem = nbytes;
            constexpr size_t kMaxReadChunk = 64ULL * 1024ULL * 1024ULL;
            while (rem > 0) {
                const DWORD to_read = static_cast<DWORD>((std::min)(rem, kMaxReadChunk));
                DWORD got = 0;
                if (!ReadFile(h, p, to_read, &got, nullptr) || got == 0) {
                    return false;
                }
                p += got;
                rem -= got;
            }
            return true;
        };

        if (!read_exact(hdr.data(), hdr.size())) {
            return DiskKvStatus::kErrIo;
        }
#else
        std::error_code ec;
        if (!std::filesystem::exists(src, ec) || !std::filesystem::is_regular_file(src, ec)) {
            return DiskKvStatus::kNotFound;
        }
        actual_file_size = std::filesystem::file_size(src, ec);
        if (ec) {
            return DiskKvStatus::kErrIo;
        }
        if (actual_file_size < kHeaderBytes) {
            return DiskKvStatus::kErrCorruptHeader;
        }
        std::ifstream ifs(src, std::ios::binary);
        if (!ifs.is_open()) {
            return DiskKvStatus::kErrIo;
        }
        ifs.read(reinterpret_cast<char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        if (ifs.gcount() != static_cast<std::streamsize>(kHeaderBytes)) {
            return DiskKvStatus::kErrIo;
        }
#endif

        if (std::memcmp(hdr.data(), kMagic, 8) != 0) {
            return DiskKvStatus::kErrBadMagic;
        }
        const uint32_t ver = detail::get_u32_le(hdr.data() + 8);
        if (ver != kFormatVersion) {
            return DiskKvStatus::kErrBadVersion;
        }
        const uint32_t hdr_bytes = detail::get_u32_le(hdr.data() + 12);
        if (hdr_bytes != kHeaderBytes) {
            return DiskKvStatus::kErrCorruptHeader;
        }

        const uint64_t token_count   = detail::get_u64_le(hdr.data() + 16);
        const uint64_t payload_bytes = detail::get_u64_le(hdr.data() + 24);
        const uint32_t fp_len        = detail::get_u32_le(hdr.data() + 40);
        const uint32_t kv_len        = detail::get_u32_le(hdr.data() + 44);
        const uint32_t flags         = detail::get_u32_le(hdr.data() + 48);
        const uint32_t stored_hcrc   = detail::get_u32_le(hdr.data() + 52);

        if (fp_len > kMaxMetaStrLen || kv_len > kMaxMetaStrLen) {
            return DiskKvStatus::kErrCorruptHeader;
        }
        const uint64_t expected_total = static_cast<uint64_t>(kHeaderBytes) +
                                        static_cast<uint64_t>(fp_len) +
                                        static_cast<uint64_t>(kv_len) +
                                        payload_bytes;
        if (expected_total != actual_file_size) {
            return DiskKvStatus::kErrCorruptHeader;
        }

        std::string stored_fp(fp_len, '\0');
        std::string stored_kv(kv_len, '\0');
#ifdef _WIN32
        if (fp_len > 0 && !read_exact(stored_fp.data(), fp_len)) return DiskKvStatus::kErrIo;
        if (kv_len > 0 && !read_exact(stored_kv.data(), kv_len)) return DiskKvStatus::kErrIo;
#else
        if (fp_len > 0) {
            ifs.read(stored_fp.data(), static_cast<std::streamsize>(fp_len));
            if (ifs.gcount() != static_cast<std::streamsize>(fp_len)) return DiskKvStatus::kErrIo;
        }
        if (kv_len > 0) {
            ifs.read(stored_kv.data(), static_cast<std::streamsize>(kv_len));
            if (ifs.gcount() != static_cast<std::streamsize>(kv_len)) return DiskKvStatus::kErrIo;
        }
#endif

        uint32_t calc_hcrc = detail::Crc32c::update(0u, hdr.data(), 52);
        calc_hcrc = detail::Crc32c::update(calc_hcrc, hdr.data() + 56, 40);
        calc_hcrc = detail::Crc32c::update(calc_hcrc, stored_fp.data(), stored_fp.size());
        calc_hcrc = detail::Crc32c::update(calc_hcrc, stored_kv.data(), stored_kv.size());
        if (calc_hcrc != stored_hcrc) {
            return DiskKvStatus::kErrCorruptHeader;
        }

        if (stored_fp != expected_model_fingerprint) {
            return DiskKvStatus::kErrModelMismatch;
        }
        if (stored_kv != expected_kv_mode) {
            return DiskKvStatus::kErrKvModeMismatch;
        }

        std::vector<uint8_t> buf(static_cast<size_t>(payload_bytes));
        detail::Sha256 sha;
        if (payload_bytes > 0) {
            // Pipelined 4 MiB sequential reads + L3-hot SHA-256 verification (avoids 2x DRAM pass!)
            constexpr size_t kHashChunkBytes = 4ULL * 1024ULL * 1024ULL;
            size_t off = 0;
            const size_t total = static_cast<size_t>(payload_bytes);
            while (off < total) {
                const size_t chunk = (std::min)(kHashChunkBytes, total - off);
#ifdef _WIN32
                if (!read_exact(buf.data() + off, chunk)) {
                    return DiskKvStatus::kErrIo;
                }
#else
                ifs.read(reinterpret_cast<char*>(buf.data() + off), static_cast<std::streamsize>(chunk));
                if (ifs.gcount() != static_cast<std::streamsize>(chunk)) {
                    return DiskKvStatus::kErrIo;
                }
#endif
                sha.update(buf.data() + off, chunk);
                off += chunk;
            }
        }

        const auto calc_sha = sha.final_bytes();
        if (std::memcmp(calc_sha.data(), hdr.data() + 56, 32) != 0) {
            return DiskKvStatus::kErrCorruptPayload;
        }

        out_buf = std::move(buf);
        out_token_count = token_count;
        out_flags = flags;
        return DiskKvStatus::kOk;
    }

    static uint64_t current_process_id() noexcept {
#ifdef _WIN32
        return static_cast<uint64_t>(GetCurrentProcessId());
#else
        return static_cast<uint64_t>(getpid());
#endif
    }

    static bool atomic_replace_file(const std::filesystem::path& tmp, const std::filesystem::path& dst) noexcept {
#ifdef _WIN32
        const std::wstring wtmp = tmp.wstring();
        const std::wstring wdst = dst.wstring();
        return MoveFileExW(wtmp.c_str(), wdst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
        return std::rename(tmp.c_str(), dst.c_str()) == 0;
#endif
    }

    // Advance file mtime monotonically (at least +1 ms over prior touch in this process) so LRU
    // recency ordering is strictly deterministic even across rapid sub-millisecond cache ops.
    void touch_monotonic_mtime(const std::filesystem::path& p) noexcept {
        std::error_code ec;
        auto now = std::filesystem::file_time_type::clock::now();
        if (has_last_mtime_ && now <= last_mtime_) {
            now = last_mtime_ + std::chrono::milliseconds(1);
        }
        last_mtime_ = now;
        has_last_mtime_ = true;
        std::filesystem::last_write_time(p, now, ec);
    }

    std::filesystem::path root_dir_;
    uint64_t max_bytes_ = kDefaultMaxGb * 1024ULL * 1024ULL * 1024ULL;
    std::filesystem::file_time_type last_mtime_{};
    bool has_last_mtime_ = false;
    std::atomic<uint64_t> temp_seq_{1};
};

} // namespace optc
