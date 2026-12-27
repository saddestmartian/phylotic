#pragma once
// Phylotic Cross-Model Persistent NVMe Disk KV Prefix Cache (`disk_kv_cache.hpp`)
// Pure C++20 header-only — ZERO CUDA headers, ZERO third-party dependencies!
//
// Layout:
//   <kv_cache_dir>/<sanitized_model_fingerprint>/<prefix_hash_hex>.kvcache
//
// Binary format (`DiskKvFileHeader`, 96 bytes fixed little-endian + variable strings + payload):
//   v1 (`PHYLKV01`):
//     [0..7]   magic            = "PHYLKV01"
//     [8..11]  format_version   = 1
//     [12..15] header_bytes     = 96
//     [16..23] token_count      (uint64_t)
//     [24..31] payload_bytes    (uint64_t)
//     [32..39] created_unix_ms  (uint64_t)
//     [40..43] model_fp_len     (uint32_t)
//     [44..47] kv_mode_len      (uint32_t)
//     [48..51] flags            (uint32_t)
//     [52..55] header_crc32c    (uint32_t — CRC32C of [0..52) + [56..96) + model_fp + kv_mode)
//     [56..87] payload_sha256   (32 bytes — FIPS 180-4 SHA-256 of payload)
//     [88..95] reserved         (uint64_t = 0)
//     [96..]   model_fingerprint (`model_fp_len`), kv_mode (`kv_mode_len`), payload (`payload_bytes`)
//
//   v2 (`PHYLKV02`, 100% backward-compatible with v1):
//     [0..7]   magic            = "PHYLKV02"
//     [8..11]  format_version   = 2
//     [12..15] header_bytes     = 96
//     [56..87] payload_sha256   (32 bytes — Merkle root = SHA-256 of trailing leaf table)
//     [88..91] merkle_chunk_bytes (uint32_t, 4 KiB-aligned, default 4 MiB)
//     [92..95] pad_bytes        (uint32_t, pads payload_offset to exact 4096 B alignment)
//     [96..]   model_fingerprint, kv_mode, pad_bytes zeros,
//              4096 B-aligned raw binary payload (`payload_bytes`),
//              trailing per-chunk SHA-256 leaf table (`N_chunks * 32` bytes)
//
// Guarantees:
//   - Atomic writes via same-directory temp file + atomic replace (`MoveFileExW` on Windows / `rename` on POSIX)
//   - Full SHA-256 / Merkle-root payload integrity + CRC32C header integrity + model_fingerprint & kv_mode strict matching
//   - Direct unbuffered Win32 IOCP + parallel SHA-NI leaf hashing (with automatic buffered & POSIX `pread` fallback)
//   - Global LRU eviction across all model subdirectories enforcing `--kv-cache-max-gb` / `max_bytes`

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <sys/stat.h>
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
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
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
    uint64_t    token_count        = 0;
    uint64_t    payload_bytes      = 0;
    uint64_t    file_bytes         = 0;
    uint64_t    created_unix_ms    = 0;
    uint32_t    flags              = 0;
    uint32_t    format_version     = 1;
    uint64_t    payload_offset     = 0;
    uint32_t    merkle_chunk_bytes = 0;
    bool        used_direct_iocp   = false;
    std::filesystem::path path;
};

struct StreamReadOptions {
    size_t        chunk_bytes           = 4ULL << 20; // 4 MiB default (4 KiB-aligned for direct IOCP)
    int           queue_depth           = 4;          // In-flight IOCP reads (1..16)
    int           hash_threads          = 4;          // Parallel SHA-NI leaf hashing threads for v2 (1..16)
    void* const*  external_aligned_bufs = nullptr;    // Optional caller-owned 4 KiB-aligned buffers (e.g. CUDA pinned ring)
    int           external_buf_count    = 0;          // Number of buffers in external_aligned_bufs (each >= chunk_bytes)
    bool          force_buffered        = false;      // Force buffered fallback (diagnostics / unaligned testing)
    // Optional callback invoked before recycling `buf_idx` for a subsequent read (e.g., cudaEventSynchronize).
    // Return false to abort streaming.
    std::function<bool(int buf_idx)> wait_slot_ready = nullptr;
};

// Invoked for each completed chunk during `get_streamed(...)`.
// Return true to continue streaming, false to abort early.
using StreamChunkCallback = std::function<bool(const uint8_t* buf, size_t len, uint64_t payload_off, int buf_idx)>;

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
    static constexpr uint32_t kFormatVersion           = 1;
    static constexpr uint32_t kFormatVersionV2         = 2;
    static constexpr uint32_t kHeaderBytes             = 96;
    static constexpr uint64_t kDefaultMaxGb            = 32;
    static constexpr uint32_t kMaxMetaStrLen           = 512;
    static constexpr size_t   kSectorAlign             = 4096;
    static constexpr size_t   kDefaultMerkleChunkBytes = 4ULL << 20; // 4 MiB per Merkle leaf
    static constexpr size_t   kMaxMerkleChunkBytes     = 64ULL << 20;
    static constexpr size_t   kAutoV2MinPayloadBytes   = 64ULL << 10; // put() auto-upgrades >=64 KiB to PHYLKV02
    static constexpr char     kMagic[8]                = {'P', 'H', 'Y', 'L', 'K', 'V', '0', '1'};
    static constexpr char     kMagicV2[8]              = {'P', 'H', 'Y', 'L', 'K', 'V', '0', '2'};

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
    // Automatically writes `PHYLKV02` (4 KiB-aligned payload + parallel Merkle SHA-256) for payloads >= 64 KiB
    // and compact `PHYLKV01` for small payloads (< 64 KiB) to preserve space efficiency & v1 compatibility.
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
        if (payload_bytes >= kAutoV2MinPayloadBytes) {
            return put_parallel_hash(
                model_fingerprint, prefix_hash_hex, kv_mode, token_count,
                payload, payload_bytes, flags, out_evict);
        }
        return put_v1(
            model_fingerprint, prefix_hash_hex, kv_mode, token_count,
            payload, payload_bytes, flags, out_evict);
    }

    // Explicitly write legacy `PHYLKV01` (v1) format.
    DiskKvStatus put_v1(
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
        const uint64_t now_ms = current_unix_ms();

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

        if (!write_entry_file(tmp, hdr, model_fingerprint, kv_mode, /*pad_bytes=*/0,
                              payload, payload_bytes, nullptr, 0)) {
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

    // Atomically write a `PHYLKV02` (v2) KV prefix snapshot:
    //   - 4096 B-aligned payload_offset (enables zero-copy direct unbuffered IOCP reads)
    //   - Multi-threaded SHA-NI per-4MiB-chunk leaf hashing + Merkle root stored in `hdr.payload_sha256`
    //   - Trailing `N_chunks * 32` byte leaf table + atomic MoveFileExW / POSIX rename
    DiskKvStatus put_parallel_hash(
        const std::string& model_fingerprint,
        const std::string& prefix_hash_hex,
        const std::string& kv_mode,
        uint64_t token_count,
        const void* payload,
        size_t payload_bytes,
        uint32_t flags = 0,
        DiskKvEvictStats* out_evict = nullptr,
        int hash_threads = 4,
        size_t merkle_chunk_bytes = kDefaultMerkleChunkBytes
    ) {
        if (root_dir_.empty() || model_fingerprint.empty() || prefix_hash_hex.empty() ||
            model_fingerprint.size() > kMaxMetaStrLen || kv_mode.size() > kMaxMetaStrLen ||
            (payload_bytes > 0 && payload == nullptr)) {
            return DiskKvStatus::kErrInvalidArg;
        }
        if (merkle_chunk_bytes < kSectorAlign || (merkle_chunk_bytes % kSectorAlign) != 0 ||
            merkle_chunk_bytes > kMaxMerkleChunkBytes) {
            return DiskKvStatus::kErrInvalidArg;
        }

        const std::filesystem::path dst = entry_path(model_fingerprint, prefix_hash_hex);
        std::error_code ec;
        std::filesystem::create_directories(dst.parent_path(), ec);
        if (ec) {
            return DiskKvStatus::kErrIo;
        }

        const size_t n_chunks = (payload_bytes == 0)
            ? 0
            : ((payload_bytes + merkle_chunk_bytes - 1) / merkle_chunk_bytes);
        std::vector<uint8_t> leaf_table(n_chunks * 32);

        if (n_chunks > 0) {
            const auto* p_bytes = static_cast<const uint8_t*>(payload);
            const int req_t = (std::max)(1, (std::min)(hash_threads, 16));
            const size_t n_threads = (std::min)(static_cast<size_t>(req_t), n_chunks);
            if (n_threads <= 1) {
                for (size_t i = 0; i < n_chunks; ++i) {
                    const size_t off = i * merkle_chunk_bytes;
                    const size_t len = (std::min)(merkle_chunk_bytes, payload_bytes - off);
                    const auto d = detail::Sha256::digest(p_bytes + off, len);
                    std::memcpy(leaf_table.data() + i * 32, d.data(), 32);
                }
            } else {
                std::atomic<size_t> next_i{0};
                std::vector<std::thread> workers;
                workers.reserve(n_threads);
                for (size_t t = 0; t < n_threads; ++t) {
                    workers.emplace_back([&]() {
                        for (;;) {
                            const size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                            if (i >= n_chunks) break;
                            const size_t off = i * merkle_chunk_bytes;
                            const size_t len = (std::min)(merkle_chunk_bytes, payload_bytes - off);
                            const auto d = detail::Sha256::digest(p_bytes + off, len);
                            std::memcpy(leaf_table.data() + i * 32, d.data(), 32);
                        }
                    });
                }
                for (auto& w : workers) w.join();
            }
        }

        const auto merkle_root = detail::Sha256::digest(leaf_table.data(), leaf_table.size());
        const uint64_t now_ms = current_unix_ms();

        const size_t raw_meta_end = static_cast<size_t>(kHeaderBytes) + model_fingerprint.size() + kv_mode.size();
        const size_t payload_offset = (raw_meta_end + (kSectorAlign - 1)) & ~(kSectorAlign - 1);
        const uint32_t pad_bytes = static_cast<uint32_t>(payload_offset - raw_meta_end);

        std::array<uint8_t, kHeaderBytes> hdr{};
        std::memcpy(hdr.data(), kMagicV2, 8);
        detail::put_u32_le(hdr.data() + 8,  kFormatVersionV2);
        detail::put_u32_le(hdr.data() + 12, kHeaderBytes);
        detail::put_u64_le(hdr.data() + 16, token_count);
        detail::put_u64_le(hdr.data() + 24, static_cast<uint64_t>(payload_bytes));
        detail::put_u64_le(hdr.data() + 32, now_ms);
        detail::put_u32_le(hdr.data() + 40, static_cast<uint32_t>(model_fingerprint.size()));
        detail::put_u32_le(hdr.data() + 44, static_cast<uint32_t>(kv_mode.size()));
        detail::put_u32_le(hdr.data() + 48, flags);
        std::memcpy(hdr.data() + 56, merkle_root.data(), 32);
        detail::put_u32_le(hdr.data() + 88, static_cast<uint32_t>(merkle_chunk_bytes));
        detail::put_u32_le(hdr.data() + 92, pad_bytes);

        uint32_t hcrc = detail::Crc32c::update(0u, hdr.data(), 52);
        hcrc = detail::Crc32c::update(hcrc, hdr.data() + 56, 40);
        hcrc = detail::Crc32c::update(hcrc, model_fingerprint.data(), model_fingerprint.size());
        hcrc = detail::Crc32c::update(hcrc, kv_mode.data(), kv_mode.size());
        detail::put_u32_le(hdr.data() + 52, hcrc);

        const uint64_t pid = current_process_id();
        const uint64_t seq = temp_seq_.fetch_add(1, std::memory_order_relaxed);
        const std::filesystem::path tmp = dst.parent_path() /
            (dst.filename().string() + ".tmp." + std::to_string(pid) + "." + std::to_string(seq));

        if (!write_entry_file(tmp, hdr, model_fingerprint, kv_mode, pad_bytes,
                              payload, payload_bytes, leaf_table.data(), leaf_table.size())) {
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

    // Stream-read & verify a cached prefix snapshot (supports both `PHYLKV02` direct IOCP + parallel
    // SHA-NI Merkle verification and `PHYLKV01` backward-compatible streaming).
    // Invokes `on_chunk(buf, len, payload_off, buf_idx)` as each chunk completes while `QD` reads stay in flight.
    // Returns `DiskKvStatus::kOk` ONLY after full cryptographic verification passes!
    DiskKvStatus get_streamed(
        const std::string& expected_model_fingerprint,
        const std::string& prefix_hash_hex,
        const std::string& expected_kv_mode,
        DiskKvEntryMeta& out_meta,
        const StreamReadOptions& opts,
        StreamChunkCallback on_chunk
    ) {
        out_meta = DiskKvEntryMeta{};
        if (root_dir_.empty() || expected_model_fingerprint.empty() || prefix_hash_hex.empty()) {
            return DiskKvStatus::kErrInvalidArg;
        }
        if (opts.chunk_bytes == 0 || opts.chunk_bytes > kMaxMerkleChunkBytes) {
            return DiskKvStatus::kErrInvalidArg;
        }
        if (opts.external_aligned_bufs != nullptr && opts.external_buf_count <= 0) {
            return DiskKvStatus::kErrInvalidArg;
        }

        const std::filesystem::path src = entry_path(expected_model_fingerprint, prefix_hash_hex);
        ParsedHeader parsed;
        std::vector<uint8_t> expected_leaves;
        const DiskKvStatus hst = read_and_validate_header_and_leaves(
            src, expected_model_fingerprint, expected_kv_mode, parsed, expected_leaves);
        if (hst != DiskKvStatus::kOk) {
            return hst;
        }

        out_meta.model_fingerprint  = parsed.model_fingerprint;
        out_meta.prefix_hash_hex    = prefix_hash_hex;
        out_meta.kv_mode            = parsed.kv_mode;
        out_meta.token_count        = parsed.token_count;
        out_meta.payload_bytes      = parsed.payload_bytes;
        out_meta.file_bytes         = parsed.actual_file_size;
        out_meta.created_unix_ms    = parsed.created_unix_ms;
        out_meta.flags              = parsed.flags;
        out_meta.format_version     = parsed.format_version;
        out_meta.payload_offset     = parsed.payload_offset;
        out_meta.merkle_chunk_bytes = parsed.merkle_chunk_bytes;
        out_meta.used_direct_iocp   = false;
        out_meta.path               = src;

        if (parsed.payload_bytes == 0) {
            // Digest of empty payload (v1) or empty leaf table (v2) was checked (for v2 already checked; check v1 here).
            if (parsed.format_version == kFormatVersion) {
                const auto empty_sha = detail::Sha256::digest(nullptr, 0);
                if (std::memcmp(empty_sha.data(), parsed.payload_sha256.data(), 32) != 0) {
                    return DiskKvStatus::kErrCorruptPayload;
                }
            }
            touch_monotonic_mtime(src);
            return DiskKvStatus::kOk;
        }

        const size_t chunk_bytes = opts.chunk_bytes;
        const int req_qd = (std::max)(1, (std::min)(opts.queue_depth, 16));
        const int req_hash_threads = (std::max)(1, (std::min)(opts.hash_threads, 16));

        const bool chunk_is_4k = (chunk_bytes >= kSectorAlign) && ((chunk_bytes & (kSectorAlign - 1)) == 0);
        const bool v2_whole_leaves = (parsed.format_version == kFormatVersionV2) &&
                                     (parsed.merkle_chunk_bytes > 0) &&
                                     (chunk_bytes >= parsed.merkle_chunk_bytes) &&
                                     ((chunk_bytes % parsed.merkle_chunk_bytes) == 0);

        bool ext_all_4k = true;
        if (opts.external_aligned_bufs != nullptr) {
            for (int i = 0; i < opts.external_buf_count; ++i) {
                const void* p = opts.external_aligned_bufs[i];
                if (p == nullptr) return DiskKvStatus::kErrInvalidArg;
                if ((reinterpret_cast<uintptr_t>(p) & (kSectorAlign - 1)) != 0u) {
                    ext_all_4k = false;
                }
            }
        }

        // Prepare staging buffers (either borrow caller's external buffers or allocate aligned ring).
        const size_t total_chunks_est = static_cast<size_t>(
            (parsed.payload_bytes + chunk_bytes - 1ULL) / chunk_bytes);
        const int internal_target = v2_whole_leaves
            ? (req_qd + (std::min)(req_hash_threads, 4))
            : (std::max)(2, req_qd);
        const int n_bufs = (opts.external_aligned_bufs != nullptr)
            ? opts.external_buf_count
            : static_cast<int>((std::min)(static_cast<size_t>(internal_target), (std::max)(static_cast<size_t>(1), total_chunks_est)));

        AlignedRing ring;
        if (opts.external_aligned_bufs != nullptr) {
            ring.borrow(opts.external_aligned_bufs, n_bufs);
        } else {
            const size_t alloc_chunk = chunk_is_4k ? chunk_bytes : ((chunk_bytes + kSectorAlign - 1) & ~(kSectorAlign - 1));
            if (!ring.allocate(n_bufs, alloc_chunk)) {
                return DiskKvStatus::kErrIo;
            }
        }

        DiskKvStatus st = DiskKvStatus::kErrIo;

#ifdef _WIN32
        const bool can_try_direct_iocp =
            !opts.force_buffered &&
            v2_whole_leaves &&
            chunk_is_4k &&
            ((parsed.payload_offset & (kSectorAlign - 1)) == 0ULL) &&
            ext_all_4k;

        if (can_try_direct_iocp) {
            bool fallback_to_buffered = false;
            st = stream_payload_win32_iocp(
                src, parsed, expected_leaves, ring, chunk_bytes, req_qd, req_hash_threads,
                opts, on_chunk, fallback_to_buffered);
            if (!fallback_to_buffered) {
                out_meta.used_direct_iocp = true;
                if (st == DiskKvStatus::kOk) {
                    touch_monotonic_mtime(src);
                }
                return st;
            }
        }
#endif

        st = stream_payload_buffered(
            src, parsed, expected_leaves, ring, chunk_bytes, req_hash_threads,
            v2_whole_leaves, opts, on_chunk);
        if (st == DiskKvStatus::kOk) {
            touch_monotonic_mtime(src);
        }
        return st;
    }

    // Read & validate a cached prefix snapshot. Rejects missing, corrupt, or mismatched entries.
    // Supports BOTH `PHYLKV02` (direct IOCP + parallel SHA-NI Merkle verification) and `PHYLKV01` (v1).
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
        ParsedHeader parsed;
        std::vector<uint8_t> expected_leaves;
        const DiskKvStatus hst = read_and_validate_header_and_leaves(
            src, expected_model_fingerprint, expected_kv_mode, parsed, expected_leaves);
        if (hst != DiskKvStatus::kOk) {
            return hst;
        }

        std::vector<uint8_t> buf(static_cast<size_t>(parsed.payload_bytes));
        if (parsed.payload_bytes > 0) {
            if (parsed.format_version == kFormatVersionV2) {
                DiskKvEntryMeta meta;
                StreamReadOptions sopt;
                sopt.chunk_bytes  = parsed.merkle_chunk_bytes;
                sopt.queue_depth  = 4;
                sopt.hash_threads = 4;
                const DiskKvStatus sst = get_streamed(
                    expected_model_fingerprint, prefix_hash_hex, expected_kv_mode, meta, sopt,
                    [&](const uint8_t* chunk, size_t len, uint64_t payload_off, int /*buf_idx*/) -> bool {
                        if (payload_off > buf.size() || len > buf.size() - payload_off) {
                            return false;
                        }
                        std::memcpy(buf.data() + payload_off, chunk, len);
                        return true;
                    });
                if (sst != DiskKvStatus::kOk) {
                    return sst;
                }
                if (meta.payload_bytes != buf.size()) {
                    return DiskKvStatus::kErrIo;
                }
                out_payload = std::move(buf);
                if (out_token_count) *out_token_count = meta.token_count;
                if (out_flags) *out_flags = meta.flags;
                return DiskKvStatus::kOk;
            }

            // v1 (`PHYLKV01`) pipelined sequential read + SHA-NI verification
            const DiskKvStatus vst = read_v1_payload_into_buffer(src, parsed, buf.data());
            if (vst != DiskKvStatus::kOk) {
                return vst;
            }
        } else if (parsed.format_version == kFormatVersion) {
            const auto empty_sha = detail::Sha256::digest(nullptr, 0);
            if (std::memcmp(empty_sha.data(), parsed.payload_sha256.data(), 32) != 0) {
                return DiskKvStatus::kErrCorruptPayload;
            }
        }

        touch_monotonic_mtime(src);

        out_payload = std::move(buf);
        if (out_token_count) *out_token_count = parsed.token_count;
        if (out_flags) *out_flags = parsed.flags;
        return DiskKvStatus::kOk;
    }

    // Read only header metadata (fast scan for startup warming without reading full payloads).
    // Supports BOTH `PHYLKV01` (v1) and `PHYLKV02` (v2).
    bool read_entry_meta(const std::filesystem::path& file_path, DiskKvEntryMeta& out_meta) const {
        out_meta = DiskKvEntryMeta{};
        ParsedHeader parsed;
        if (parse_entry_header_only(file_path, parsed) != DiskKvStatus::kOk) {
            return false;
        }
        out_meta.model_fingerprint  = std::move(parsed.model_fingerprint);
        out_meta.prefix_hash_hex    = file_path.stem().string();
        out_meta.kv_mode            = std::move(parsed.kv_mode);
        out_meta.token_count        = parsed.token_count;
        out_meta.payload_bytes      = parsed.payload_bytes;
        out_meta.file_bytes         = parsed.actual_file_size;
        out_meta.created_unix_ms    = parsed.created_unix_ms;
        out_meta.flags              = parsed.flags;
        out_meta.format_version     = parsed.format_version;
        out_meta.payload_offset     = parsed.payload_offset;
        out_meta.merkle_chunk_bytes = parsed.merkle_chunk_bytes;
        out_meta.path               = file_path;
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
    struct ParsedHeader {
        uint32_t format_version     = 0;
        uint64_t token_count        = 0;
        uint64_t payload_bytes      = 0;
        uint64_t created_unix_ms    = 0;
        uint32_t flags              = 0;
        uint32_t merkle_chunk_bytes = 0;
        uint32_t pad_bytes          = 0;
        uint64_t payload_offset     = 0;
        uint64_t leaf_table_offset  = 0;
        uint64_t leaf_table_bytes   = 0;
        size_t   n_leaves           = 0;
        uint64_t actual_file_size   = 0;
        std::array<uint8_t, 32> payload_sha256{};
        std::string model_fingerprint;
        std::string kv_mode;
    };

    struct AlignedRing {
        std::vector<uint8_t*> ptrs;
        bool owned = false;

        ~AlignedRing() { release(); }

        void borrow(void* const* ext, int count) {
            release();
            ptrs.resize(static_cast<size_t>(count));
            for (int i = 0; i < count; ++i) {
                ptrs[static_cast<size_t>(i)] = static_cast<uint8_t*>(ext[i]);
            }
            owned = false;
        }

        bool allocate(int count, size_t slot_bytes) {
            release();
            ptrs.reserve(static_cast<size_t>(count));
            owned = true;
            for (int i = 0; i < count; ++i) {
                void* p = nullptr;
#ifdef _WIN32
                p = _aligned_malloc(slot_bytes, kSectorAlign);
#else
                if (posix_memalign(&p, kSectorAlign, slot_bytes) != 0) p = nullptr;
#endif
                if (!p) {
                    release();
                    return false;
                }
                ptrs.push_back(static_cast<uint8_t*>(p));
            }
            return true;
        }

        void release() noexcept {
            if (owned) {
                for (uint8_t* p : ptrs) {
                    if (p) {
#ifdef _WIN32
                        _aligned_free(p);
#else
                        std::free(p);
#endif
                    }
                }
            }
            ptrs.clear();
            owned = false;
        }

        int count() const noexcept { return static_cast<int>(ptrs.size()); }
    };

    static uint64_t current_unix_ms() noexcept {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
    }

    static bool write_entry_file(
        const std::filesystem::path& tmp,
        const std::array<uint8_t, kHeaderBytes>& hdr,
        const std::string& model_fingerprint,
        const std::string& kv_mode,
        uint32_t pad_bytes,
        const void* payload,
        size_t payload_bytes,
        const uint8_t* leaf_table,
        size_t leaf_table_bytes
    ) noexcept {
        // Assemble header + metadata strings + zero alignment padding into one contiguous buffer
        std::vector<uint8_t> prefix(
            static_cast<size_t>(kHeaderBytes) + model_fingerprint.size() + kv_mode.size() + pad_bytes, 0u);
        size_t pos = 0;
        std::memcpy(prefix.data() + pos, hdr.data(), hdr.size());
        pos += hdr.size();
        if (!model_fingerprint.empty()) {
            std::memcpy(prefix.data() + pos, model_fingerprint.data(), model_fingerprint.size());
            pos += model_fingerprint.size();
        }
        if (!kv_mode.empty()) {
            std::memcpy(prefix.data() + pos, kv_mode.data(), kv_mode.size());
        }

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
            write_all(prefix.data(), prefix.size()) &&
            (payload_bytes == 0 || write_all(payload, payload_bytes)) &&
            (leaf_table_bytes == 0 || write_all(leaf_table, leaf_table_bytes));
        const BOOL closed = CloseHandle(h);
        return ok && (closed != 0);
#else
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(prefix.data()), static_cast<std::streamsize>(prefix.size()));
        if (payload_bytes > 0) {
            ofs.write(static_cast<const char*>(payload), static_cast<std::streamsize>(payload_bytes));
        }
        if (leaf_table_bytes > 0) {
            ofs.write(reinterpret_cast<const char*>(leaf_table), static_cast<std::streamsize>(leaf_table_bytes));
        }
        ofs.flush();
        return ofs.good();
#endif
    }

#ifndef _WIN32
    static bool pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset) noexcept {
        auto* p = static_cast<uint8_t*>(dst);
        size_t rem = nbytes;
        uint64_t off = offset;
        while (rem > 0) {
            const ssize_t got = ::pread(fd, p, rem, static_cast<off_t>(off));
            if (got < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (got == 0) return false;
            p += static_cast<size_t>(got);
            rem -= static_cast<size_t>(got);
            off += static_cast<uint64_t>(got);
        }
        return true;
    }
#endif

    static DiskKvStatus parse_header_bytes(
        const std::array<uint8_t, kHeaderBytes>& hdr,
        uint64_t actual_file_size,
        ParsedHeader& out
    ) noexcept {
        uint32_t expected_ver = 0;
        if (std::memcmp(hdr.data(), kMagic, 8) == 0) {
            expected_ver = kFormatVersion;
        } else if (std::memcmp(hdr.data(), kMagicV2, 8) == 0) {
            expected_ver = kFormatVersionV2;
        } else {
            return DiskKvStatus::kErrBadMagic;
        }

        const uint32_t ver = detail::get_u32_le(hdr.data() + 8);
        if (ver != expected_ver) {
            return DiskKvStatus::kErrBadVersion;
        }
        const uint32_t hdr_bytes = detail::get_u32_le(hdr.data() + 12);
        if (hdr_bytes != kHeaderBytes) {
            return DiskKvStatus::kErrCorruptHeader;
        }

        const uint64_t token_count   = detail::get_u64_le(hdr.data() + 16);
        const uint64_t payload_bytes = detail::get_u64_le(hdr.data() + 24);
        const uint64_t created_ms    = detail::get_u64_le(hdr.data() + 32);
        const uint32_t fp_len        = detail::get_u32_le(hdr.data() + 40);
        const uint32_t kv_len        = detail::get_u32_le(hdr.data() + 44);
        const uint32_t flags         = detail::get_u32_le(hdr.data() + 48);

        if (fp_len > kMaxMetaStrLen || kv_len > kMaxMetaStrLen) {
            return DiskKvStatus::kErrCorruptHeader;
        }

        uint64_t payload_offset = 0;
        uint32_t merkle_chunk_bytes = 0;
        uint32_t pad_bytes = 0;
        size_t n_leaves = 0;
        uint64_t leaf_table_bytes = 0;
        uint64_t leaf_table_offset = 0;

        if (ver == kFormatVersion) {
            payload_offset = static_cast<uint64_t>(kHeaderBytes) + fp_len + kv_len;
            if (payload_bytes > actual_file_size || payload_offset + payload_bytes != actual_file_size) {
                return DiskKvStatus::kErrCorruptHeader;
            }
        } else {
            merkle_chunk_bytes = detail::get_u32_le(hdr.data() + 88);
            pad_bytes          = detail::get_u32_le(hdr.data() + 92);
            if (merkle_chunk_bytes < kSectorAlign ||
                (merkle_chunk_bytes % kSectorAlign) != 0 ||
                merkle_chunk_bytes > kMaxMerkleChunkBytes ||
                pad_bytes >= kSectorAlign) {
                return DiskKvStatus::kErrCorruptHeader;
            }
            payload_offset = static_cast<uint64_t>(kHeaderBytes) + fp_len + kv_len + pad_bytes;
            if ((payload_offset & (kSectorAlign - 1)) != 0ULL) {
                return DiskKvStatus::kErrCorruptHeader;
            }
            const uint64_t n_leaves_u64 = (payload_bytes == 0)
                ? 0ULL
                : ((payload_bytes - 1ULL) / static_cast<uint64_t>(merkle_chunk_bytes) + 1ULL);
            if (n_leaves_u64 > (actual_file_size / 32ULL)) {
                return DiskKvStatus::kErrCorruptHeader;
            }
            n_leaves = static_cast<size_t>(n_leaves_u64);
            leaf_table_bytes = n_leaves_u64 * 32ULL;
            if (payload_offset > actual_file_size ||
                payload_bytes > (actual_file_size - payload_offset) ||
                leaf_table_bytes != (actual_file_size - payload_offset - payload_bytes)) {
                return DiskKvStatus::kErrCorruptHeader;
            }
            leaf_table_offset = payload_offset + payload_bytes;
        }

        out.format_version     = ver;
        out.token_count        = token_count;
        out.payload_bytes      = payload_bytes;
        out.created_unix_ms    = created_ms;
        out.flags              = flags;
        out.merkle_chunk_bytes = merkle_chunk_bytes;
        out.pad_bytes          = pad_bytes;
        out.payload_offset     = payload_offset;
        out.leaf_table_offset  = leaf_table_offset;
        out.leaf_table_bytes   = leaf_table_bytes;
        out.n_leaves           = n_leaves;
        out.actual_file_size   = actual_file_size;
        std::memcpy(out.payload_sha256.data(), hdr.data() + 56, 32);
        return DiskKvStatus::kOk;
    }

    static DiskKvStatus parse_entry_header_only(
        const std::filesystem::path& src,
        ParsedHeader& out
    ) {
        std::vector<uint8_t> unused_leaves;
        return read_header_and_optional_leaves(src, out, /*read_leaves=*/false, unused_leaves);
    }

    static DiskKvStatus read_header_and_optional_leaves(
        const std::filesystem::path& src,
        ParsedHeader& out,
        bool read_leaves,
        std::vector<uint8_t>& out_leaves
    ) {
        out = ParsedHeader{};
        out_leaves.clear();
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
        const DiskKvStatus pst = parse_header_bytes(hdr, actual_file_size, out);
        if (pst != DiskKvStatus::kOk) {
            return pst;
        }

        const uint32_t fp_len = detail::get_u32_le(hdr.data() + 40);
        const uint32_t kv_len = detail::get_u32_le(hdr.data() + 44);
        const uint32_t stored_hcrc = detail::get_u32_le(hdr.data() + 52);

        out.model_fingerprint.assign(fp_len, '\0');
        out.kv_mode.assign(kv_len, '\0');
        if (fp_len > 0 && !read_exact(out.model_fingerprint.data(), fp_len)) return DiskKvStatus::kErrIo;
        if (kv_len > 0 && !read_exact(out.kv_mode.data(), kv_len)) return DiskKvStatus::kErrIo;

        uint32_t calc_hcrc = detail::Crc32c::update(0u, hdr.data(), 52);
        calc_hcrc = detail::Crc32c::update(calc_hcrc, hdr.data() + 56, 40);
        calc_hcrc = detail::Crc32c::update(calc_hcrc, out.model_fingerprint.data(), out.model_fingerprint.size());
        calc_hcrc = detail::Crc32c::update(calc_hcrc, out.kv_mode.data(), out.kv_mode.size());
        if (calc_hcrc != stored_hcrc) {
            return DiskKvStatus::kErrCorruptHeader;
        }

        if (read_leaves && out.format_version == kFormatVersionV2 && out.leaf_table_bytes > 0) {
            LARGE_INTEGER seek_pos{};
            seek_pos.QuadPart = static_cast<LONGLONG>(out.leaf_table_offset);
            if (!SetFilePointerEx(h, seek_pos, nullptr, FILE_BEGIN)) {
                return DiskKvStatus::kErrIo;
            }
            out_leaves.resize(static_cast<size_t>(out.leaf_table_bytes));
            if (!read_exact(out_leaves.data(), out_leaves.size())) {
                return DiskKvStatus::kErrIo;
            }
        }
        return DiskKvStatus::kOk;
#else
        const int fd = ::open(src.c_str(), O_RDONLY);
        if (fd < 0) {
            if (errno == ENOENT || errno == ENOTDIR) return DiskKvStatus::kNotFound;
            return DiskKvStatus::kErrIo;
        }
        struct FdGuard {
            int fd;
            ~FdGuard() { if (fd >= 0) ::close(fd); }
        } guard{fd};

        struct stat st_buf{};
        if (::fstat(fd, &st_buf) != 0) {
            return DiskKvStatus::kErrIo;
        }
        if (S_ISDIR(st_buf.st_mode)) {
            return DiskKvStatus::kNotFound;
        }
        actual_file_size = static_cast<uint64_t>(st_buf.st_size);
        if (actual_file_size < kHeaderBytes) {
            return DiskKvStatus::kErrCorruptHeader;
        }
        if (!pread_exact(fd, hdr.data(), hdr.size(), 0)) {
            return DiskKvStatus::kErrIo;
        }
        const DiskKvStatus pst = parse_header_bytes(hdr, actual_file_size, out);
        if (pst != DiskKvStatus::kOk) {
            return pst;
        }

        const uint32_t fp_len = detail::get_u32_le(hdr.data() + 40);
        const uint32_t kv_len = detail::get_u32_le(hdr.data() + 44);
        const uint32_t stored_hcrc = detail::get_u32_le(hdr.data() + 52);

        out.model_fingerprint.assign(fp_len, '\0');
        out.kv_mode.assign(kv_len, '\0');
        if (fp_len > 0 && !pread_exact(fd, out.model_fingerprint.data(), fp_len, kHeaderBytes)) {
            return DiskKvStatus::kErrIo;
        }
        if (kv_len > 0 && !pread_exact(fd, out.kv_mode.data(), kv_len, kHeaderBytes + fp_len)) {
            return DiskKvStatus::kErrIo;
        }

        uint32_t calc_hcrc = detail::Crc32c::update(0u, hdr.data(), 52);
        calc_hcrc = detail::Crc32c::update(calc_hcrc, hdr.data() + 56, 40);
        calc_hcrc = detail::Crc32c::update(calc_hcrc, out.model_fingerprint.data(), out.model_fingerprint.size());
        calc_hcrc = detail::Crc32c::update(calc_hcrc, out.kv_mode.data(), out.kv_mode.size());
        if (calc_hcrc != stored_hcrc) {
            return DiskKvStatus::kErrCorruptHeader;
        }

        if (read_leaves && out.format_version == kFormatVersionV2 && out.leaf_table_bytes > 0) {
            out_leaves.resize(static_cast<size_t>(out.leaf_table_bytes));
            if (!pread_exact(fd, out_leaves.data(), out_leaves.size(), out.leaf_table_offset)) {
                return DiskKvStatus::kErrIo;
            }
        }
        return DiskKvStatus::kOk;
#endif
    }

    static DiskKvStatus read_and_validate_header_and_leaves(
        const std::filesystem::path& src,
        const std::string& expected_model_fingerprint,
        const std::string& expected_kv_mode,
        ParsedHeader& out,
        std::vector<uint8_t>& out_leaves
    ) {
        const DiskKvStatus st = read_header_and_optional_leaves(src, out, /*read_leaves=*/true, out_leaves);
        if (st != DiskKvStatus::kOk) {
            return st;
        }
        if (out.model_fingerprint != expected_model_fingerprint) {
            return DiskKvStatus::kErrModelMismatch;
        }
        if (out.kv_mode != expected_kv_mode) {
            return DiskKvStatus::kErrKvModeMismatch;
        }
        if (out.format_version == kFormatVersionV2) {
            // Verify trailing leaf table matches header Merkle root before streaming any payload bytes!
            const auto root_check = detail::Sha256::digest(out_leaves.data(), out_leaves.size());
            if (std::memcmp(root_check.data(), out.payload_sha256.data(), 32) != 0) {
                return DiskKvStatus::kErrCorruptPayload;
            }
        }
        return DiskKvStatus::kOk;
    }

    static bool hash_whole_leaves_in_chunk(
        const uint8_t* buf,
        size_t len,
        uint64_t payload_off,
        size_t merkle_chunk_bytes,
        const std::vector<uint8_t>& expected_leaves,
        std::vector<uint8_t>& computed_leaves
    ) noexcept {
        size_t local_off = 0;
        while (local_off < len) {
            const size_t leaf_idx = static_cast<size_t>((payload_off + local_off) / merkle_chunk_bytes);
            const size_t leaf_len = (std::min)(merkle_chunk_bytes, len - local_off);
            const auto d = detail::Sha256::digest(buf + local_off, leaf_len);
            std::memcpy(computed_leaves.data() + leaf_idx * 32, d.data(), 32);
            if (std::memcmp(d.data(), expected_leaves.data() + leaf_idx * 32, 32) != 0) {
                return false;
            }
            local_off += leaf_len;
        }
        return true;
    }

#ifdef _WIN32
    static DiskKvStatus stream_payload_win32_iocp(
        const std::filesystem::path& src,
        const ParsedHeader& parsed,
        const std::vector<uint8_t>& expected_leaves,
        AlignedRing& ring,
        size_t chunk_bytes,
        int req_qd,
        int req_hash_threads,
        const StreamReadOptions& opts,
        const StreamChunkCallback& on_chunk,
        bool& out_fallback_to_buffered
    ) {
        out_fallback_to_buffered = false;

        constexpr DWORD kDirectFlags =
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN;
        const std::wstring wsrc = src.wstring();
        HANDLE h = CreateFileW(
            wsrc.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            kDirectFlags,
            nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            // Filesystem / volume does not allow FILE_FLAG_NO_BUFFERING -> graceful buffered fallback!
            out_fallback_to_buffered = true;
            return DiskKvStatus::kErrIo;
        }
        {
            FILE_STORAGE_INFO storage_info{};
            if (GetFileInformationByHandleEx(h, FileStorageInfo, &storage_info, sizeof(storage_info)) &&
                storage_info.LogicalBytesPerSector > kSectorAlign) {
                CloseHandle(h);
                out_fallback_to_buffered = true;
                return DiskKvStatus::kErrIo;
            }
        }
        SetFileCompletionNotificationModes(h, FILE_SKIP_SET_EVENT_ON_HANDLE);

        static constexpr ULONG_PTR kIoReadKey   = 1;
        static constexpr ULONG_PTR kSlotFreeKey = 2;

        HANDLE iocp = CreateIoCompletionPort(h, nullptr, kIoReadKey, 0);
        if (!iocp) {
            CloseHandle(h);
            out_fallback_to_buffered = true;
            return DiskKvStatus::kErrIo;
        }

        const size_t n_bufs = static_cast<size_t>(ring.count());
        const size_t total_chunks = static_cast<size_t>(
            (parsed.payload_bytes + chunk_bytes - 1ULL) / chunk_bytes);
        const size_t effective_qd = (std::min)({static_cast<size_t>(req_qd), n_bufs, total_chunks});

        std::vector<uint8_t> computed_leaves(parsed.n_leaves * 32, 0u);
        std::atomic<bool> corrupt{false};
        std::atomic<size_t> chunks_hashed{0};

        // Optional parallel SHA-NI leaf hash thread pool (skipped for 1-chunk or 1-thread calls)
        struct HashJob {
            int      slot_idx    = 0;
            uint64_t payload_off = 0;
            size_t   len         = 0;
        };
        const size_t n_hash_threads = (total_chunks > 1 && req_hash_threads > 1)
            ? (std::min)({static_cast<size_t>(req_hash_threads), total_chunks, static_cast<size_t>(16)})
            : 0;

        std::mutex hash_mu;
        std::condition_variable hash_cv;
        std::deque<HashJob> hash_q;
        bool hash_stop = false;
        std::vector<std::thread> hash_workers;

        if (n_hash_threads > 0) {
            hash_workers.reserve(n_hash_threads);
            for (size_t t = 0; t < n_hash_threads; ++t) {
                hash_workers.emplace_back([&]() {
                    for (;;) {
                        HashJob job{};
                        {
                            std::unique_lock<std::mutex> lk(hash_mu);
                            hash_cv.wait(lk, [&]() { return hash_stop || !hash_q.empty(); });
                            if (hash_q.empty()) {
                                if (hash_stop) break;
                                continue;
                            }
                            job = hash_q.front();
                            hash_q.pop_front();
                        }
                        if (!corrupt.load(std::memory_order_acquire)) {
                            const bool ok = hash_whole_leaves_in_chunk(
                                ring.ptrs[static_cast<size_t>(job.slot_idx)],
                                job.len,
                                job.payload_off,
                                parsed.merkle_chunk_bytes,
                                expected_leaves,
                                computed_leaves);
                            if (!ok) {
                                corrupt.store(true, std::memory_order_release);
                            } else {
                                chunks_hashed.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                        PostQueuedCompletionStatus(
                            iocp, static_cast<DWORD>(job.slot_idx), kSlotFreeKey, nullptr);
                    }
                });
            }
        }

        struct IoSlot {
            OVERLAPPED ov{};
            uint64_t   payload_off = 0;
            size_t     need        = 0;
            bool       ever_used   = false;
        };
        std::vector<IoSlot> slots(n_bufs);
        std::vector<int> free_slots;
        free_slots.reserve(n_bufs);
        for (size_t s = 0; s < n_bufs; ++s) {
            free_slots.push_back(static_cast<int>(n_bufs - 1 - s)); // pop_back gives 0, 1, 2...
        }

        size_t next_chunk = 0;
        size_t in_flight = 0;
        size_t pending_hash = 0;
        bool had_io_err = false;
        bool aborted = false;
        bool cancelled = false;

        auto submit_one = [&](int s) -> bool {
            if (slots[static_cast<size_t>(s)].ever_used && opts.wait_slot_ready) {
                if (!opts.wait_slot_ready(s)) {
                    aborted = true;
                    return false;
                }
            }
            const uint64_t payload_off = static_cast<uint64_t>(next_chunk) * static_cast<uint64_t>(chunk_bytes);
            const size_t need = static_cast<size_t>((std::min)(
                static_cast<uint64_t>(chunk_bytes), parsed.payload_bytes - payload_off));
            const size_t read_len = (need + (kSectorAlign - 1)) & ~(kSectorAlign - 1);
            const uint64_t file_off = parsed.payload_offset + payload_off;

            IoSlot& sl = slots[static_cast<size_t>(s)];
            std::memset(&sl.ov, 0, sizeof(OVERLAPPED));
            sl.ov.Offset     = static_cast<DWORD>(file_off & 0xFFFFFFFFULL);
            sl.ov.OffsetHigh = static_cast<DWORD>(file_off >> 32);
            sl.payload_off   = payload_off;
            sl.need          = need;

            DWORD sync_got = 0;
            const BOOL ok = ReadFile(
                h, ring.ptrs[static_cast<size_t>(s)], static_cast<DWORD>(read_len), &sync_got, &sl.ov);
            if (!ok) {
                const DWORD err = GetLastError();
                if (err != ERROR_IO_PENDING) {
                    if (err == ERROR_INVALID_PARAMETER && next_chunk == 0 && in_flight == 0) {
                        out_fallback_to_buffered = true;
                    }
                    had_io_err = true;
                    return false;
                }
            }
            sl.ever_used = true;
            ++next_chunk;
            ++in_flight;
            return true;
        };

        auto refill_queue = [&]() {
            while (!free_slots.empty() && in_flight < effective_qd && next_chunk < total_chunks &&
                   !had_io_err && !aborted && !corrupt.load(std::memory_order_acquire)) {
                const int s = free_slots.back();
                free_slots.pop_back();
                if (!submit_one(s)) {
                    free_slots.push_back(s);
                    break;
                }
            }
        };

        refill_queue();

        constexpr ULONG kMaxBatch = 32;
        OVERLAPPED_ENTRY ents[kMaxBatch];
        while (in_flight > 0 || pending_hash > 0) {
            ULONG removed = 0;
            if (!GetQueuedCompletionStatusEx(iocp, ents, kMaxBatch, &removed, INFINITE, FALSE) || removed == 0) {
                had_io_err = true;
                if (!cancelled && in_flight > 0) {
                    CancelIoEx(h, nullptr);
                    cancelled = true;
                }
                while (in_flight > 0 || pending_hash > 0) {
                    ULONG drained = 0;
                    if (!GetQueuedCompletionStatusEx(iocp, ents, kMaxBatch, &drained, 5000, FALSE)) {
                        if (GetLastError() == WAIT_TIMEOUT) continue;
                        break;
                    }
                    if (drained == 0) continue;
                    for (ULONG d = 0; d < drained; ++d) {
                        if (ents[d].lpCompletionKey == kSlotFreeKey) {
                            if (pending_hash > 0) --pending_hash;
                        } else {
                            if (in_flight > 0) --in_flight;
                        }
                    }
                }
                break;
            }

            for (ULONG c = 0; c < removed; ++c) {
                if (ents[c].lpCompletionKey == kSlotFreeKey) {
                    const int s = static_cast<int>(ents[c].dwNumberOfBytesTransferred);
                    if (pending_hash > 0) --pending_hash;
                    free_slots.push_back(s);
                    continue;
                }

                auto* sl = reinterpret_cast<IoSlot*>(ents[c].lpOverlapped);
                const int s = static_cast<int>(sl - slots.data());
                if (in_flight > 0) --in_flight;

                const uint32_t ntstatus = static_cast<uint32_t>(ents[c].Internal);
                if (had_io_err || aborted || corrupt.load(std::memory_order_acquire)) {
                    free_slots.push_back(s);
                    continue;
                }
                // STATUS_SUCCESS (0) or STATUS_END_OF_FILE (0xC0000011) on sector-rounded tail read
                if ((ntstatus != 0u && ntstatus != 0xC0000011u) ||
                    ents[c].dwNumberOfBytesTransferred < sl->need) {
                    had_io_err = true;
                    free_slots.push_back(s);
                    continue;
                }

                if (on_chunk) {
                    if (!on_chunk(ring.ptrs[static_cast<size_t>(s)], sl->need, sl->payload_off, s)) {
                        aborted = true;
                        free_slots.push_back(s);
                        continue;
                    }
                }

                if (n_hash_threads > 0) {
                    {
                        std::lock_guard<std::mutex> lk(hash_mu);
                        hash_q.push_back(HashJob{s, sl->payload_off, sl->need});
                    }
                    ++pending_hash;
                    hash_cv.notify_one();
                } else {
                    const bool ok = hash_whole_leaves_in_chunk(
                        ring.ptrs[static_cast<size_t>(s)],
                        sl->need,
                        sl->payload_off,
                        parsed.merkle_chunk_bytes,
                        expected_leaves,
                        computed_leaves);
                    if (!ok) {
                        corrupt.store(true, std::memory_order_release);
                    } else {
                        chunks_hashed.fetch_add(1, std::memory_order_relaxed);
                    }
                    free_slots.push_back(s);
                }
            }

            if (had_io_err || aborted || corrupt.load(std::memory_order_acquire)) {
                if (!cancelled && in_flight > 0) {
                    CancelIoEx(h, nullptr);
                    cancelled = true;
                }
            } else {
                refill_queue();
            }
        }

        if (n_hash_threads > 0) {
            {
                std::lock_guard<std::mutex> lk(hash_mu);
                hash_stop = true;
            }
            hash_cv.notify_all();
            for (auto& w : hash_workers) w.join();
        }

        CloseHandle(iocp);
        CloseHandle(h);

        if (corrupt.load(std::memory_order_acquire)) {
            return DiskKvStatus::kErrCorruptPayload;
        }
        if (had_io_err || aborted) {
            return DiskKvStatus::kErrIo;
        }
        if (chunks_hashed.load(std::memory_order_relaxed) != total_chunks) {
            return DiskKvStatus::kErrCorruptPayload;
        }
        const auto computed_root = detail::Sha256::digest(computed_leaves.data(), computed_leaves.size());
        if (std::memcmp(computed_root.data(), parsed.payload_sha256.data(), 32) != 0) {
            return DiskKvStatus::kErrCorruptPayload;
        }
        return DiskKvStatus::kOk;
    }
#endif

    // Cross-platform buffered / unaligned fallback (Win32 sequential ReadFile; POSIX `pread`).
    // Supports BOTH `PHYLKV01` (linear SHA-256) and `PHYLKV02` (parallel Merkle SHA-NI when whole leaves,
    // or rolling leaf SHA-256 for arbitrary sub-leaf chunk sizes).
    static DiskKvStatus stream_payload_buffered(
        const std::filesystem::path& src,
        const ParsedHeader& parsed,
        const std::vector<uint8_t>& expected_leaves,
        AlignedRing& ring,
        size_t chunk_bytes,
        int req_hash_threads,
        bool v2_whole_leaves,
        const StreamReadOptions& opts,
        const StreamChunkCallback& on_chunk
    ) {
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
            return DiskKvStatus::kErrIo;
        }
        struct HandleGuard {
            HANDLE h;
            ~HandleGuard() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
        } guard{h};

        LARGE_INTEGER seek_pos{};
        seek_pos.QuadPart = static_cast<LONGLONG>(parsed.payload_offset);
        if (!SetFilePointerEx(h, seek_pos, nullptr, FILE_BEGIN)) {
            return DiskKvStatus::kErrIo;
        }
        auto read_chunk_at = [&](void* dst, size_t nbytes, uint64_t /*file_off*/) -> bool {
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
#else
        const int fd = ::open(src.c_str(), O_RDONLY);
        if (fd < 0) {
            return DiskKvStatus::kErrIo;
        }
        struct FdGuard {
            int fd;
            ~FdGuard() { if (fd >= 0) ::close(fd); }
        } guard{fd};

        auto read_chunk_at = [&](void* dst, size_t nbytes, uint64_t file_off) -> bool {
            return pread_exact(fd, dst, nbytes, file_off);
        };
#endif

        const size_t n_bufs = static_cast<size_t>(ring.count());
        const size_t total_chunks = static_cast<size_t>(
            (parsed.payload_bytes + chunk_bytes - 1ULL) / chunk_bytes);
        std::vector<bool> ever_used(n_bufs, false);

        // Parallel Merkle hashing over buffered / POSIX reads when v2 whole leaves & >=2 buffers & >=2 threads
        if (v2_whole_leaves && total_chunks > 1 && req_hash_threads > 1 && n_bufs >= 2) {
            std::vector<uint8_t> computed_leaves(parsed.n_leaves * 32, 0u);
            std::atomic<bool> corrupt{false};
            std::atomic<size_t> chunks_hashed{0};

            struct HashJob {
                int      slot_idx    = 0;
                uint64_t payload_off = 0;
                size_t   len         = 0;
            };
            const size_t n_hash_threads = (std::min)({
                static_cast<size_t>(req_hash_threads), total_chunks, static_cast<size_t>(16)
            });

            std::mutex mu;
            std::condition_variable cv_hash;
            std::condition_variable cv_slot;
            std::deque<HashJob> hash_q;
            std::vector<int> free_slots;
            free_slots.reserve(n_bufs);
            for (size_t s = 0; s < n_bufs; ++s) {
                free_slots.push_back(static_cast<int>(n_bufs - 1 - s));
            }
            size_t pending_hash = 0;
            bool stop = false;

            std::vector<std::thread> workers;
            workers.reserve(n_hash_threads);
            for (size_t t = 0; t < n_hash_threads; ++t) {
                workers.emplace_back([&]() {
                    for (;;) {
                        HashJob job{};
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_hash.wait(lk, [&]() { return stop || !hash_q.empty(); });
                            if (hash_q.empty()) {
                                if (stop) break;
                                continue;
                            }
                            job = hash_q.front();
                            hash_q.pop_front();
                        }
                        if (!corrupt.load(std::memory_order_acquire)) {
                            const bool ok = hash_whole_leaves_in_chunk(
                                ring.ptrs[static_cast<size_t>(job.slot_idx)],
                                job.len,
                                job.payload_off,
                                parsed.merkle_chunk_bytes,
                                expected_leaves,
                                computed_leaves);
                            if (!ok) {
                                corrupt.store(true, std::memory_order_release);
                            } else {
                                chunks_hashed.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            free_slots.push_back(job.slot_idx);
                            if (pending_hash > 0) --pending_hash;
                        }
                        cv_slot.notify_one();
                    }
                });
            }

            bool had_err = false;
            bool aborted = false;
            for (size_t c = 0; c < total_chunks; ++c) {
                if (corrupt.load(std::memory_order_acquire)) break;
                int s = -1;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_slot.wait(lk, [&]() { return !free_slots.empty(); });
                    s = free_slots.back();
                    free_slots.pop_back();
                }
                if (ever_used[static_cast<size_t>(s)] && opts.wait_slot_ready) {
                    if (!opts.wait_slot_ready(s)) {
                        aborted = true;
                        std::lock_guard<std::mutex> lk(mu);
                        free_slots.push_back(s);
                        break;
                    }
                }
                const uint64_t payload_off = static_cast<uint64_t>(c) * static_cast<uint64_t>(chunk_bytes);
                const size_t need = static_cast<size_t>((std::min)(
                    static_cast<uint64_t>(chunk_bytes), parsed.payload_bytes - payload_off));
                if (!read_chunk_at(ring.ptrs[static_cast<size_t>(s)], need, parsed.payload_offset + payload_off)) {
                    had_err = true;
                    std::lock_guard<std::mutex> lk(mu);
                    free_slots.push_back(s);
                    break;
                }
                ever_used[static_cast<size_t>(s)] = true;
                if (on_chunk) {
                    if (!on_chunk(ring.ptrs[static_cast<size_t>(s)], need, payload_off, s)) {
                        aborted = true;
                        std::lock_guard<std::mutex> lk(mu);
                        free_slots.push_back(s);
                        break;
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    hash_q.push_back(HashJob{s, payload_off, need});
                    ++pending_hash;
                }
                cv_hash.notify_one();
            }

            {
                std::unique_lock<std::mutex> lk(mu);
                cv_slot.wait(lk, [&]() { return pending_hash == 0; });
                stop = true;
            }
            cv_hash.notify_all();
            for (auto& w : workers) w.join();

            if (corrupt.load(std::memory_order_acquire)) return DiskKvStatus::kErrCorruptPayload;
            if (had_err || aborted) return DiskKvStatus::kErrIo;
            if (chunks_hashed.load(std::memory_order_relaxed) != total_chunks) return DiskKvStatus::kErrCorruptPayload;
            const auto computed_root = detail::Sha256::digest(computed_leaves.data(), computed_leaves.size());
            if (std::memcmp(computed_root.data(), parsed.payload_sha256.data(), 32) != 0) {
                return DiskKvStatus::kErrCorruptPayload;
            }
            return DiskKvStatus::kOk;
        }

        // Sequential streaming path (handles v1 linear SHA-256, v2 1-chunk/1-thread, and v2 sub-leaf chunk_bytes)
        detail::Sha256 linear_sha;
        detail::Sha256 leaf_sha;
        size_t leaf_pos = 0;
        size_t leaf_idx = 0;
        std::vector<uint8_t> computed_leaves;
        if (parsed.format_version == kFormatVersionV2) {
            computed_leaves.assign(parsed.n_leaves * 32, 0u);
        }

        for (size_t c = 0; c < total_chunks; ++c) {
            const int s = static_cast<int>(c % n_bufs);
            if (ever_used[static_cast<size_t>(s)] && opts.wait_slot_ready) {
                if (!opts.wait_slot_ready(s)) {
                    return DiskKvStatus::kErrIo;
                }
            }
            const uint64_t payload_off = static_cast<uint64_t>(c) * static_cast<uint64_t>(chunk_bytes);
            const size_t need = static_cast<size_t>((std::min)(
                static_cast<uint64_t>(chunk_bytes), parsed.payload_bytes - payload_off));
            uint8_t* dst = ring.ptrs[static_cast<size_t>(s)];
            if (!read_chunk_at(dst, need, parsed.payload_offset + payload_off)) {
                return DiskKvStatus::kErrIo;
            }
            ever_used[static_cast<size_t>(s)] = true;

            if (on_chunk) {
                if (!on_chunk(dst, need, payload_off, s)) {
                    return DiskKvStatus::kErrIo;
                }
            }

            if (parsed.format_version == kFormatVersion) {
                linear_sha.update(dst, need);
            } else if (v2_whole_leaves) {
                if (!hash_whole_leaves_in_chunk(
                        dst, need, payload_off, parsed.merkle_chunk_bytes, expected_leaves, computed_leaves)) {
                    return DiskKvStatus::kErrCorruptPayload;
                }
            } else {
                // Arbitrary chunk_bytes relative to merkle_chunk_bytes: feed rolling leaf_sha
                size_t p = 0;
                while (p < need) {
                    const size_t rem_leaf = static_cast<size_t>(parsed.merkle_chunk_bytes) - leaf_pos;
                    const size_t take = (std::min)(rem_leaf, need - p);
                    leaf_sha.update(dst + p, take);
                    leaf_pos += take;
                    p += take;
                    const bool is_eof = (payload_off + p == parsed.payload_bytes);
                    if (leaf_pos == parsed.merkle_chunk_bytes || is_eof) {
                        const auto d = leaf_sha.final_bytes();
                        if (leaf_idx >= parsed.n_leaves ||
                            std::memcmp(d.data(), expected_leaves.data() + leaf_idx * 32, 32) != 0) {
                            return DiskKvStatus::kErrCorruptPayload;
                        }
                        std::memcpy(computed_leaves.data() + leaf_idx * 32, d.data(), 32);
                        leaf_sha.reset();
                        leaf_pos = 0;
                        ++leaf_idx;
                    }
                }
            }
        }

        if (parsed.format_version == kFormatVersion) {
            const auto calc_sha = linear_sha.final_bytes();
            if (std::memcmp(calc_sha.data(), parsed.payload_sha256.data(), 32) != 0) {
                return DiskKvStatus::kErrCorruptPayload;
            }
        } else {
            if (!v2_whole_leaves && leaf_idx != parsed.n_leaves) {
                return DiskKvStatus::kErrCorruptPayload;
            }
            const auto computed_root = detail::Sha256::digest(computed_leaves.data(), computed_leaves.size());
            if (std::memcmp(computed_root.data(), parsed.payload_sha256.data(), 32) != 0) {
                return DiskKvStatus::kErrCorruptPayload;
            }
        }
        return DiskKvStatus::kOk;
    }

    static DiskKvStatus read_v1_payload_into_buffer(
        const std::filesystem::path& src,
        const ParsedHeader& parsed,
        uint8_t* dst_buf
    ) {
        detail::Sha256 sha;
        constexpr size_t kHashChunkBytes = 4ULL * 1024ULL * 1024ULL;
        const size_t total = static_cast<size_t>(parsed.payload_bytes);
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
            return DiskKvStatus::kErrIo;
        }
        struct HandleGuard {
            HANDLE h;
            ~HandleGuard() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
        } guard{h};

        LARGE_INTEGER seek_pos{};
        seek_pos.QuadPart = static_cast<LONGLONG>(parsed.payload_offset);
        if (!SetFilePointerEx(h, seek_pos, nullptr, FILE_BEGIN)) {
            return DiskKvStatus::kErrIo;
        }

        size_t off = 0;
        while (off < total) {
            const size_t chunk = (std::min)(kHashChunkBytes, total - off);
            size_t rem = chunk;
            uint8_t* p = dst_buf + off;
            while (rem > 0) {
                DWORD got = 0;
                if (!ReadFile(h, p, static_cast<DWORD>(rem), &got, nullptr) || got == 0) {
                    return DiskKvStatus::kErrIo;
                }
                p += got;
                rem -= got;
            }
            sha.update(dst_buf + off, chunk);
            off += chunk;
        }
#else
        const int fd = ::open(src.c_str(), O_RDONLY);
        if (fd < 0) return DiskKvStatus::kErrIo;
        struct FdGuard {
            int fd;
            ~FdGuard() { if (fd >= 0) ::close(fd); }
        } guard{fd};

        size_t off = 0;
        while (off < total) {
            const size_t chunk = (std::min)(kHashChunkBytes, total - off);
            if (!pread_exact(fd, dst_buf + off, chunk, parsed.payload_offset + off)) {
                return DiskKvStatus::kErrIo;
            }
            sha.update(dst_buf + off, chunk);
            off += chunk;
        }
#endif
        const auto calc_sha = sha.final_bytes();
        if (std::memcmp(calc_sha.data(), parsed.payload_sha256.data(), 32) != 0) {
            return DiskKvStatus::kErrCorruptPayload;
        }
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
        std::filesystem::file_time_type now;
        {
            std::lock_guard<std::mutex> lk(mtime_mu_);
            now = std::filesystem::file_time_type::clock::now();
            if (has_last_mtime_ && now <= last_mtime_) {
                now = last_mtime_ + std::chrono::milliseconds(1);
            }
            last_mtime_ = now;
            has_last_mtime_ = true;
        }
        std::filesystem::last_write_time(p, now, ec);
    }

    std::filesystem::path root_dir_;
    uint64_t max_bytes_ = kDefaultMaxGb * 1024ULL * 1024ULL * 1024ULL;
    mutable std::mutex mtime_mu_;
    std::filesystem::file_time_type last_mtime_{};
    bool has_last_mtime_ = false;
    std::atomic<uint64_t> temp_seq_{1};
};

} // namespace optc
