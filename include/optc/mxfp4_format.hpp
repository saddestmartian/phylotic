#pragma once
// Native OCP MXFP4 (`E2M1` group-32 `UE8M0`) Format, H2 Sensitivity Protection & Container Helpers
// (`include/optc/mxfp4_format.hpp`)
//
// Pure C++20 header — ZERO CUDA headers!
// Bit-exact with:
//   - Blackwell `sm_120a` `mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0`
//   - Blackwell `sm_120a` `cvt.rn.satfinite.e2m1x2.f32` and `cvt.rp.satfinite.ue8m0x2.f32`
//   - `tools/pack_mxfp4_jane.py` (`JANEv001`, 256-byte aligned, FNV-1a-64 verified)

#include "container.hpp"
#include "json_mini.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace optc {

// ============================================================================
// 1. Canonical MXFP4 (`E2M1` g32 `UE8M0`) Constants & QuantFormat ID
// ============================================================================
inline constexpr int32_t  kMxfp4BlockSize        = 32;
inline constexpr int32_t  kMxfp4PackedBlockBytes = 16;    // 32 x 4-bit E2M1 = 16 bytes (uint4)
inline constexpr int32_t  kMxfp4ScaleBlockBytes  = 1;     // 1 x 8-bit UE8M0 per 32 elements
inline constexpr uint64_t kMxfp4AlignBytes       = 256;   // Matches kOptcAlign
inline constexpr int32_t  kMxfp4Ue8m0Bias        = 127;
inline constexpr uint8_t  kMxfp4Ue8m0MinFinite   = 0x00u; // 2^-127
inline constexpr uint8_t  kMxfp4Ue8m0One         = 0x7Fu; // 2^0 = 1.0f
inline constexpr uint8_t  kMxfp4Ue8m0MaxFp32Safe = 0xFCu; // 2^+125 (6.0 * 2^125 < FLT_MAX, 100% finite FP32 deq)
inline constexpr uint8_t  kMxfp4Ue8m0MaxFinite   = 0xFEu; // 2^+127
inline constexpr uint8_t  kMxfp4Ue8m0Nan         = 0xFFu; // OCP MX UE8M0 NaN (never emitted for finite data)
inline constexpr float    kMxfp4E2M1MaxVal       = 6.0f;
inline constexpr double   kMxfp4BitsPerWeight    = 4.25;  // (16 + 1) * 8 / 32

// Next canonical QuantFormat enum slot after FP16 (11) in `include/optc/model_shape.hpp`.
inline constexpr uint8_t kQuantFormatMxfp4Ue8m0G32 = 12u;

inline constexpr QuantFormat mxfp4_quant_format() noexcept {
    return static_cast<QuantFormat>(kQuantFormatMxfp4Ue8m0G32);
}

inline constexpr bool is_mxfp4_format(QuantFormat fmt) noexcept {
    return static_cast<uint8_t>(fmt) == kQuantFormatMxfp4Ue8m0G32;
}

// Block-32 UE8M0 scale selection policy
enum class Mxfp4ScaleMode : uint8_t {
    // Non-clipping upward power-of-two scale: `2^ceil(log2(amax / 6.0))` (bit-exact with Blackwell
    // `cvt.rp.satfinite.ue8m0x2.f32(amax * (1.0f / 6.0f))`). Guarantees `|x| / scale <= 6.0`.
    CEIL_DIV6 = 0,
    // OCP MX Specification v1.0 Section 6.3 floor scale: `2^(floor(log2(amax)) - 2)`.
    OCP_FLOOR = 1,
};

inline const char* mxfp4_scale_mode_name(Mxfp4ScaleMode m) noexcept {
    switch (m) {
        case Mxfp4ScaleMode::CEIL_DIV6: return "ceil_div6";
        case Mxfp4ScaleMode::OCP_FLOOR: return "ocp_floor";
        default:                        return "ceil_div6";
    }
}

inline bool parse_mxfp4_scale_mode(const std::string& s, Mxfp4ScaleMode& out) noexcept {
    std::string low;
    low.reserve(s.size());
    for (char c : s) {
        if (c >= 'A' && c <= 'Z') low.push_back(static_cast<char>(c - 'A' + 'a'));
        else if (c == '-') low.push_back('_');
        else low.push_back(c);
    }
    if (low == "ceil_div6" || low == "ceil" || low == "rp") {
        out = Mxfp4ScaleMode::CEIL_DIV6;
        return true;
    }
    if (low == "ocp_floor" || low == "ocp" || low == "floor") {
        out = Mxfp4ScaleMode::OCP_FLOOR;
        return true;
    }
    return false;
}

// ============================================================================
// 2. Bit-Exact E2M1 (FP4) & UE8M0 (E8M0) Pure-CPU Codecs
// ============================================================================
inline constexpr std::array<float, 16> kMxfp4E2M1Lut = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline constexpr float e2m1_decode_nibble(uint8_t nib) noexcept {
    return kMxfp4E2M1Lut[nib & 0x0Fu];
}

// IEEE round-to-nearest-even FP32 -> E2M1 nibble (bit-exact with Blackwell `cvt.rn.satfinite.e2m1x2.f32`).
// NaN maps deterministically to +0.0 (0x0); +Inf/-Inf saturate to +6.0 (0x7) / -6.0 (0xF);
// -0.0 preserves sign bit (0x8).
inline uint8_t e2m1_encode_rne(float v) noexcept {
    if (std::isnan(v)) return 0x0u;
    const uint8_t sign = std::signbit(v) ? 0x8u : 0x0u;
    const float av = std::fabs(v);
    uint8_t mag = 0u;
    // Exact midpoints round to even LSB:
    //   0.25 -> 0 (0.0, even), 0.75 -> 2 (1.0, even), 1.25 -> 2 (1.0, even),
    //   1.75 -> 4 (2.0, even), 2.50 -> 4 (2.0, even), 3.50 -> 6 (4.0, even),
    //   5.00 -> 6 (4.0, even).
    if (av <= 0.25f)      mag = 0u;
    else if (av < 0.75f)  mag = 1u;
    else if (av <= 1.25f) mag = 2u;
    else if (av < 1.75f)  mag = 3u;
    else if (av <= 2.50f) mag = 4u;
    else if (av < 3.50f)  mag = 5u;
    else if (av <= 5.00f) mag = 6u;
    else                  mag = 7u;
    return static_cast<uint8_t>(sign | mag);
}

inline constexpr uint8_t e2m1_pack_pair(uint8_t lo_nib, uint8_t hi_nib) noexcept {
    return static_cast<uint8_t>((lo_nib & 0x0Fu) | ((hi_nib & 0x0Fu) << 4));
}

inline constexpr void e2m1_unpack_pair(uint8_t packed, uint8_t& out_lo, uint8_t& out_hi) noexcept {
    out_lo = static_cast<uint8_t>(packed & 0x0Fu);
    out_hi = static_cast<uint8_t>((packed >> 4) & 0x0Fu);
}

// Exact UE8M0 -> FP32 decoding across all 256 values:
//   0x00       -> 2^-127 (IEEE FP32 subnormal 0x00400000)
//   0x01..0xFE -> 2^(e - 127) (exact normal FP32 power-of-two)
//   0xFF       -> quiet NaN
inline float ue8m0_to_f32(uint8_t e) noexcept {
    if (e == kMxfp4Ue8m0Nan) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (e == 0u) {
        return std::bit_cast<float>(0x00400000u); // 2^-127
    }
    return std::bit_cast<float>(static_cast<uint32_t>(e) << 23);
}

// Exact UE8M0 inverse `2^(127 - e)` -> FP32 across all 256 values:
//   0x00       -> 2^+127 (0x7F000000)
//   0x01..0xFD -> 2^(127 - e) = ((254 - e) << 23)
//   0xFE       -> 2^-127 (subnormal 0x00400000)
//   0xFF       -> quiet NaN
inline float ue8m0_inv_to_f32(uint8_t e) noexcept {
    if (e == kMxfp4Ue8m0Nan) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (e == kMxfp4Ue8m0MaxFinite) {
        return std::bit_cast<float>(0x00400000u); // 2^-127
    }
    return std::bit_cast<float>(static_cast<uint32_t>(254u - static_cast<uint32_t>(e)) << 23);
}

// Upward power-of-two UE8M0 encoding `ceil(log2(v)) + 127` clamped strictly to [0x00, 0xFE] (ZERO NaN).
// Matches Blackwell `cvt.rp.satfinite.ue8m0x2.f32` for positive finite inputs, with safe handling for 0/NaN/Inf.
inline uint8_t ue8m0_from_f32_ceil(float v) noexcept {
    if (std::isnan(v)) return kMxfp4Ue8m0One;
    if (std::isinf(v)) return std::signbit(v) ? kMxfp4Ue8m0MinFinite : kMxfp4Ue8m0MaxFinite;
    if (v <= 0.0f)     return kMxfp4Ue8m0One;

    const uint32_t u = std::bit_cast<uint32_t>(v);
    const uint32_t exp_bits  = (u >> 23) & 0xFFu;
    const uint32_t mant_bits = u & 0x7FFFFFu;

    if (exp_bits == 0u) {
        // Subnormal: v = mant_bits * 2^-149; 2^-127 has mant_bits = 0x00400000
        return (mant_bits <= 0x00400000u) ? 0x00u : 0x01u;
    }
    uint32_t e = exp_bits + ((mant_bits != 0u) ? 1u : 0u);
    if (e > kMxfp4Ue8m0MaxFinite) e = kMxfp4Ue8m0MaxFinite;
    return static_cast<uint8_t>(e);
}

// OCP MX v1.0 Section 6.3 floor UE8M0 encoding for E2M1 (`emax_elem = 2`):
//   `e = clamp(floor(log2(amax)) - 2 + 127, 0, 254)`, with 0/NaN -> 0x7F (1.0f), +Inf -> 0xFE.
inline uint8_t ue8m0_from_amax_ocp_floor(float amax) noexcept {
    if (std::isnan(amax) || amax <= 0.0f) return kMxfp4Ue8m0One;
    if (std::isinf(amax))                 return kMxfp4Ue8m0MaxFinite;

    const uint32_t u = std::bit_cast<uint32_t>(amax);
    const uint32_t exp_bits  = (u >> 23) & 0xFFu;
    const uint32_t mant_bits = u & 0x7FFFFFu;

    int32_t unbiased_floor = 0;
    if (exp_bits == 0u) {
        // Subnormal: find highest set bit in 23-bit mantissa
        const int lz = std::countl_zero(mant_bits); // 9..31
        const int msb = 31 - lz;                    // 0..22
        unbiased_floor = msb - 149;
    } else {
        unbiased_floor = static_cast<int32_t>(exp_bits) - 127;
    }
    int32_t biased = unbiased_floor - 2 + kMxfp4Ue8m0Bias;
    if (biased < 0) biased = 0;
    if (biased > static_cast<int32_t>(kMxfp4Ue8m0MaxFinite)) {
        biased = static_cast<int32_t>(kMxfp4Ue8m0MaxFinite);
    }
    return static_cast<uint8_t>(biased);
}

inline uint8_t ue8m0_from_amax_e2m1(float amax, Mxfp4ScaleMode mode = Mxfp4ScaleMode::CEIL_DIV6) noexcept {
    if (std::isnan(amax) || amax <= 0.0f) return kMxfp4Ue8m0One;
    if (std::isinf(amax))                 return kMxfp4Ue8m0MaxFinite;
    if (mode == Mxfp4ScaleMode::OCP_FLOOR) {
        return ue8m0_from_amax_ocp_floor(amax);
    }
    // CEIL_DIV6: compute exact double amax / 6.0 to avoid subnormal flush on tiny values
    const double scaled = static_cast<double>(amax) / 6.0;
    if (scaled <= 0.0) return kMxfp4Ue8m0One;
    const int32_t exp_ceil = static_cast<int32_t>(std::ceil(std::log2(scaled)));
    int32_t biased = exp_ceil + kMxfp4Ue8m0Bias;
    if (biased < 0) biased = 0;
    if (biased > static_cast<int32_t>(kMxfp4Ue8m0MaxFinite)) {
        biased = static_cast<int32_t>(kMxfp4Ue8m0MaxFinite);
    }
    return static_cast<uint8_t>(biased);
}

// Pure-CPU BF16 <-> FP32 helpers (ZERO CUDA headers)
inline float mxfp4_bf16_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t mxfp4_f32_to_bf16_rne(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding) >> 16);
}

// ============================================================================
// 3. Block-32 & Matrix MXFP4 Quantization / Dequantization
// ============================================================================

// Quantizes 32 FP32 values into 16 packed E2M1 bytes + 1 finite UE8M0 scale byte (ZERO NaN).
// Non-finite inputs: NaN is sanitized to 0.0f; +/-Inf clamps to +/-6.0 * max_finite_scale.
inline void quantize_mxfp4_block32(
    const float* in32,
    uint8_t* out_q4_16,
    uint8_t& out_scale,
    Mxfp4ScaleMode mode = Mxfp4ScaleMode::CEIL_DIV6
) noexcept {
    float amax = 0.0f;
    bool has_inf = false;
    for (int i = 0; i < kMxfp4BlockSize; ++i) {
        const float v = in32[i];
        if (std::isnan(v)) continue;
        if (std::isinf(v)) {
            has_inf = true;
            continue;
        }
        const float av = std::fabs(v);
        if (av > amax) amax = av;
    }

    if (!has_inf && amax == 0.0f) {
        out_scale = kMxfp4Ue8m0One; // 1.0f (normal, zero subnormal penalty, zero 0xFF NaN)
        std::memset(out_q4_16, 0, kMxfp4PackedBlockBytes);
        return;
    }

    const uint8_t sc_u8 = has_inf ? kMxfp4Ue8m0MaxFp32Safe : ue8m0_from_amax_e2m1(amax, mode);
    out_scale = sc_u8;
    const double inv_sc = std::ldexp(1.0, kMxfp4Ue8m0Bias - static_cast<int>(sc_u8));

    for (int p = 0; p < kMxfp4PackedBlockBytes; ++p) {
        const float v0 = in32[p * 2];
        const float v1 = in32[p * 2 + 1];
        const float s0 = std::isnan(v0) ? 0.0f : (std::isinf(v0) ? (std::signbit(v0) ? -6.0f : 6.0f)
                                                                 : static_cast<float>(static_cast<double>(v0) * inv_sc));
        const float s1 = std::isnan(v1) ? 0.0f : (std::isinf(v1) ? (std::signbit(v1) ? -6.0f : 6.0f)
                                                                 : static_cast<float>(static_cast<double>(v1) * inv_sc));
        out_q4_16[p] = e2m1_pack_pair(e2m1_encode_rne(s0), e2m1_encode_rne(s1));
    }
}

inline void dequantize_mxfp4_block32(
    const uint8_t* in_q4_16,
    uint8_t scale_u8,
    float* out32
) noexcept {
    if (scale_u8 == kMxfp4Ue8m0Nan) {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (int i = 0; i < kMxfp4BlockSize; ++i) out32[i] = qnan;
        return;
    }
    const double sc = std::ldexp(1.0, static_cast<int>(scale_u8) - kMxfp4Ue8m0Bias);
    for (int p = 0; p < kMxfp4PackedBlockBytes; ++p) {
        uint8_t lo = 0, hi = 0;
        e2m1_unpack_pair(in_q4_16[p], lo, hi);
        out32[p * 2]     = static_cast<float>(static_cast<double>(e2m1_decode_nibble(lo)) * sc);
        out32[p * 2 + 1] = static_cast<float>(static_cast<double>(e2m1_decode_nibble(hi)) * sc);
    }
}

inline void quantize_mxfp4_matrix_f32(
    const float* src,
    size_t rows,
    size_t cols,
    uint8_t* dst_q4,
    uint8_t* dst_scales,
    Mxfp4ScaleMode mode = Mxfp4ScaleMode::CEIL_DIV6
) {
    if ((cols % static_cast<size_t>(kMxfp4BlockSize)) != 0) {
        throw std::invalid_argument("MXFP4 requires cols % 32 == 0, got " + std::to_string(cols));
    }
    const size_t n_blocks = cols / static_cast<size_t>(kMxfp4BlockSize);
    for (size_t r = 0; r < rows; ++r) {
        const float* row_in = src + r * cols;
        uint8_t* row_q4 = dst_q4 + r * (cols / 2);
        uint8_t* row_sc = dst_scales + r * n_blocks;
        for (size_t b = 0; b < n_blocks; ++b) {
            quantize_mxfp4_block32(
                row_in + b * kMxfp4BlockSize,
                row_q4 + b * kMxfp4PackedBlockBytes,
                row_sc[b],
                mode);
        }
    }
}

inline void dequantize_mxfp4_matrix_f32(
    const uint8_t* src_q4,
    const uint8_t* src_scales,
    size_t rows,
    size_t cols,
    float* dst
) {
    if ((cols % static_cast<size_t>(kMxfp4BlockSize)) != 0) {
        throw std::invalid_argument("MXFP4 requires cols % 32 == 0, got " + std::to_string(cols));
    }
    const size_t n_blocks = cols / static_cast<size_t>(kMxfp4BlockSize);
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* row_q4 = src_q4 + r * (cols / 2);
        const uint8_t* row_sc = src_scales + r * n_blocks;
        float* row_out = dst + r * cols;
        for (size_t b = 0; b < n_blocks; ++b) {
            dequantize_mxfp4_block32(
                row_q4 + b * kMxfp4PackedBlockBytes,
                row_sc[b],
                row_out + b * kMxfp4BlockSize);
        }
    }
}

// ============================================================================
// 4. Alignment & Byte-Size Helpers
// ============================================================================
inline constexpr uint64_t mxfp4_align_up(uint64_t bytes, uint64_t align = kMxfp4AlignBytes) noexcept {
    return (align == 0) ? bytes : ((bytes + align - 1ULL) & ~(align - 1ULL));
}

inline constexpr bool mxfp4_is_valid_k(size_t k) noexcept {
    return k > 0 && (k % static_cast<size_t>(kMxfp4BlockSize)) == 0;
}

inline constexpr bool mxfp4_is_tc_aligned_k(size_t k) noexcept {
    return k > 0 && (k % 128u) == 0;
}

inline constexpr uint64_t mxfp4_q4_row_bytes(size_t k) noexcept {
    return static_cast<uint64_t>(k / 2);
}

inline constexpr uint64_t mxfp4_scale_row_bytes(size_t k) noexcept {
    return static_cast<uint64_t>(k / static_cast<size_t>(kMxfp4BlockSize));
}

inline constexpr uint64_t mxfp4_q4_bytes(size_t rows, size_t k) noexcept {
    return static_cast<uint64_t>(rows) * mxfp4_q4_row_bytes(k);
}

inline constexpr uint64_t mxfp4_scale_bytes(size_t rows, size_t k) noexcept {
    return static_cast<uint64_t>(rows) * mxfp4_scale_row_bytes(k);
}

inline constexpr uint64_t mxfp4_total_tensor_bytes(size_t rows, size_t k, uint64_t align = kMxfp4AlignBytes) noexcept {
    return mxfp4_align_up(mxfp4_q4_bytes(rows, k), align) +
           mxfp4_align_up(mxfp4_scale_bytes(rows, k), align);
}

inline constexpr uint64_t mxfp4_moe_q4_bytes(size_t n_experts, size_t out_dim, size_t in_dim) noexcept {
    return static_cast<uint64_t>(n_experts) * mxfp4_q4_bytes(out_dim, in_dim);
}

inline constexpr uint64_t mxfp4_moe_scale_bytes(size_t n_experts, size_t out_dim, size_t in_dim) noexcept {
    return static_cast<uint64_t>(n_experts) * mxfp4_scale_bytes(out_dim, in_dim);
}

// ============================================================================
// 5. H2 Sensitivity-Layer Protection Metadata Struct
// ============================================================================
namespace mxfp4_detail {

inline std::string to_ascii_lower(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c >= 'A' && c <= 'Z') out.push_back(static_cast<char>(c - 'A' + 'a'));
        else out.push_back(c);
    }
    return out;
}

inline bool contains_ci(const std::string& haystack_lower, const char* needle_lower) noexcept {
    return haystack_lower.find(needle_lower) != std::string::npos;
}

inline int extract_layer_index(const std::string& name) noexcept {
    // Matches `(^|\.)(layers|blocks|h).<N>.` (aligned with tools/pack_mxfp4_jane.py)
    const char* prefixes[] = {"layers.", "blocks.", "h."};
    for (const char* pfx : prefixes) {
        const size_t pfx_len = std::strlen(pfx);
        size_t search_from = 0;
        while (search_from < name.size()) {
            const size_t pos = name.find(pfx, search_from);
            if (pos == std::string::npos) break;
            search_from = pos + 1;
            if (pos > 0 && name[pos - 1] != '.') continue;
            size_t i = pos + pfx_len;
            if (i >= name.size() || name[i] < '0' || name[i] > '9') continue;
            int val = 0;
            while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
                val = val * 10 + (name[i] - '0');
                if (val > 4096) return -1;
                ++i;
            }
            if (i < name.size() && name[i] == '.') return val;
        }
    }
    return -1;
}

inline const char* h2_fallback_dtype_name(QuantFormat fmt) noexcept {
    switch (fmt) {
        case QuantFormat::BF16:     return "bf16";
        case QuantFormat::FP8_E4M3: return "fp8_e4m3";
        case QuantFormat::FP16:     return "fp16";
        case QuantFormat::FP32:     return "fp32";
        default:                    return "bf16";
    }
}

inline bool parse_h2_fallback_dtype(const std::string& s, QuantFormat& out) noexcept {
    const std::string low = to_ascii_lower(s);
    if (low == "bf16" || low == "bfloat16") { out = QuantFormat::BF16; return true; }
    if (low == "fp8" || low == "fp8_e4m3" || low == "e4m3") { out = QuantFormat::FP8_E4M3; return true; }
    if (low == "fp16" || low == "float16") { out = QuantFormat::FP16; return true; }
    if (low == "fp32" || low == "float32") { out = QuantFormat::FP32; return true; }
    return false;
}

} // namespace mxfp4_detail

struct H2ProtectionConfig {
    static constexpr int32_t kMaxProtectedLayers = 128;

    bool        enabled = false;
    uint64_t    layer_mask_lo = 0ULL; // Bitmask for layers 0..63
    uint64_t    layer_mask_hi = 0ULL; // Bitmask for layers 64..127
    int32_t     first_k_layers = 0;
    int32_t     last_k_layers = 0;
    int32_t     total_layers = 0;
    bool        protect_embed = true;
    bool        protect_lm_head = true;
    bool        protect_router = true;
    bool        protect_shared_expert = false;
    bool        protect_attention_in_h2 = true;
    bool        protect_dense_ffn_in_h2 = true;
    bool        protect_moe_experts_in_h2 = false;
    QuantFormat fallback_dtype = QuantFormat::BF16;

    void clear_layers() noexcept {
        layer_mask_lo = 0ULL;
        layer_mask_hi = 0ULL;
    }

    void set_layer_protected(int32_t layer_idx, bool prot = true) {
        if (layer_idx < 0 || layer_idx >= kMaxProtectedLayers) {
            throw std::out_of_range("H2 layer_idx out of range [0, 128): " + std::to_string(layer_idx));
        }
        if (layer_idx < 64) {
            const uint64_t bit = 1ULL << static_cast<unsigned>(layer_idx);
            if (prot) layer_mask_lo |= bit;
            else      layer_mask_lo &= ~bit;
        } else {
            const uint64_t bit = 1ULL << static_cast<unsigned>(layer_idx - 64);
            if (prot) layer_mask_hi |= bit;
            else      layer_mask_hi &= ~bit;
        }
    }

    bool is_layer_protected(int32_t layer_idx) const noexcept {
        if (!enabled || layer_idx < 0 || layer_idx >= kMaxProtectedLayers) return false;
        if (layer_idx < 64) {
            return ((layer_mask_lo >> static_cast<unsigned>(layer_idx)) & 1ULL) != 0ULL;
        }
        return ((layer_mask_hi >> static_cast<unsigned>(layer_idx - 64)) & 1ULL) != 0ULL;
    }

    int32_t protected_layer_count() const noexcept {
        if (!enabled) return 0;
        return static_cast<int32_t>(std::popcount(layer_mask_lo) + std::popcount(layer_mask_hi));
    }

    void apply_edge_layers(int32_t n_layers, int32_t first_k, int32_t last_k) {
        if (n_layers < 0 || n_layers > kMaxProtectedLayers) {
            throw std::invalid_argument("H2 n_layers out of range: " + std::to_string(n_layers));
        }
        total_layers = n_layers;
        first_k_layers = (std::max)(0, (std::min)(first_k, n_layers));
        last_k_layers  = (std::max)(0, (std::min)(last_k, n_layers));
        for (int32_t i = 0; i < first_k_layers; ++i) set_layer_protected(i, true);
        for (int32_t i = 0; i < last_k_layers; ++i)  set_layer_protected(n_layers - 1 - i, true);
    }

    std::vector<int32_t> protected_layers_list() const {
        std::vector<int32_t> out;
        if (!enabled) return out;
        for (int32_t i = 0; i < kMaxProtectedLayers; ++i) {
            if (is_layer_protected(i)) out.push_back(i);
        }
        return out;
    }

    // Returns true if tensor `name` should be kept in higher precision (`fallback_dtype` / native)
    // instead of being quantized to 4-bit MXFP4.
    bool should_protect_tensor(const std::string& name, int32_t explicit_layer = -1) const noexcept {
        const std::string low = mxfp4_detail::to_ascii_lower(name);

        // Always keep non-linear / narrow / structural tensors unquantized regardless of H2 toggle.
        if (mxfp4_detail::contains_ci(low, "norm") ||
            mxfp4_detail::contains_ci(low, "conv1d") ||
            mxfp4_detail::contains_ci(low, "a_log") ||
            mxfp4_detail::contains_ci(low, "dt_bias") ||
            mxfp4_detail::contains_ci(low, "connection") ||
            mxfp4_detail::contains_ci(low, "wide_residual") ||
            mxfp4_detail::contains_ci(low, "router_bias") ||
            mxfp4_detail::contains_ci(low, "indexer_") ||
            mxfp4_detail::contains_ci(low, "beta_proj") ||
            mxfp4_detail::contains_ci(low, "decay_proj")) {
            return true;
        }
        if (mxfp4_detail::contains_ci(low, "embed_tokens") || mxfp4_detail::contains_ci(low, "tok_embeddings")) {
            return protect_embed;
        }
        if (mxfp4_detail::contains_ci(low, "lm_head") || low == "output.weight") {
            return enabled ? protect_lm_head : false;
        }
        if (mxfp4_detail::contains_ci(low, "ffn.gate.weight") ||
            mxfp4_detail::contains_ci(low, "mlp.gate.weight") ||
            mxfp4_detail::contains_ci(low, "router.weight") ||
            mxfp4_detail::contains_ci(low, "block_sparse_moe.gate")) {
            return protect_router;
        }

        if (!enabled) return false;

        if (protect_shared_expert &&
            (mxfp4_detail::contains_ci(low, "shared_expert") || mxfp4_detail::contains_ci(low, "shared_w"))) {
            return true;
        }

        const int32_t layer_idx = (explicit_layer >= 0) ? explicit_layer : mxfp4_detail::extract_layer_index(low);
        if (layer_idx < 0 || !is_layer_protected(layer_idx)) {
            return false;
        }

        // Inside an H2-protected layer: classify projection type
        const bool is_moe_expert =
            mxfp4_detail::contains_ci(low, "experts_w") ||
            mxfp4_detail::contains_ci(low, ".experts.");
        if (is_moe_expert) {
            return protect_moe_experts_in_h2;
        }

        const bool is_attn =
            mxfp4_detail::contains_ci(low, "attn") ||
            mxfp4_detail::contains_ci(low, "mixer.") ||
            mxfp4_detail::contains_ci(low, "q_proj") ||
            mxfp4_detail::contains_ci(low, "k_proj") ||
            mxfp4_detail::contains_ci(low, "v_proj") ||
            mxfp4_detail::contains_ci(low, "o_proj") ||
            mxfp4_detail::contains_ci(low, "o_gate_proj");
        if (is_attn) {
            return protect_attention_in_h2;
        }

        return protect_dense_ffn_in_h2;
    }

    std::string to_json() const {
        std::ostringstream oss;
        oss << "{\"enabled\":" << (enabled ? "true" : "false")
            << ",\"first_k_layers\":" << first_k_layers
            << ",\"last_k_layers\":" << last_k_layers
            << ",\"total_layers\":" << total_layers
            << ",\"layer_mask_lo\":" << layer_mask_lo
            << ",\"layer_mask_hi\":" << layer_mask_hi
            << ",\"protected_layers\":[";
        const auto layers = protected_layers_list();
        for (size_t i = 0; i < layers.size(); ++i) {
            if (i > 0) oss << ",";
            oss << layers[i];
        }
        oss << "],\"protect_embed\":" << (protect_embed ? "true" : "false")
            << ",\"protect_lm_head\":" << (protect_lm_head ? "true" : "false")
            << ",\"protect_router\":" << (protect_router ? "true" : "false")
            << ",\"protect_shared_expert\":" << (protect_shared_expert ? "true" : "false")
            << ",\"protect_attention_in_h2\":" << (protect_attention_in_h2 ? "true" : "false")
            << ",\"protect_dense_ffn_in_h2\":" << (protect_dense_ffn_in_h2 ? "true" : "false")
            << ",\"protect_moe_experts_in_h2\":" << (protect_moe_experts_in_h2 ? "true" : "false")
            << ",\"fallback_dtype\":\"" << mxfp4_detail::h2_fallback_dtype_name(fallback_dtype) << "\"}";
        return oss.str();
    }

    static bool from_json(const JsonVal& obj, H2ProtectionConfig& out, std::string& err) {
        if (obj.kind != JsonVal::JObj) {
            err = "h2_protection must be a JSON object";
            return false;
        }
        out = H2ProtectionConfig{};
        auto read_bool = [&](const char* k, bool& dst) -> bool {
            const JsonVal* v = obj.get(k);
            if (!v || v->kind == JsonVal::JNull) return true;
            if (v->kind != JsonVal::JBool) { err = std::string("h2_protection.") + k + " must be bool"; return false; }
            dst = v->b;
            return true;
        };
        auto read_i32 = [&](const char* k, int32_t& dst) -> bool {
            const JsonVal* v = obj.get(k);
            if (!v || v->kind == JsonVal::JNull) return true;
            if (v->kind != JsonVal::JNum || !std::isfinite(v->num) || std::trunc(v->num) != v->num) {
                err = std::string("h2_protection.") + k + " must be integer";
                return false;
            }
            dst = static_cast<int32_t>(v->num);
            return true;
        };

        if (!read_bool("enabled", out.enabled)) return false;
        if (!read_i32("first_k_layers", out.first_k_layers)) return false;
        if (!read_i32("last_k_layers", out.last_k_layers)) return false;
        if (!read_i32("total_layers", out.total_layers)) return false;
        if (!read_bool("protect_embed", out.protect_embed)) return false;
        if (!read_bool("protect_lm_head", out.protect_lm_head)) return false;
        if (!read_bool("protect_router", out.protect_router)) return false;
        if (!read_bool("protect_shared_expert", out.protect_shared_expert)) return false;
        if (!read_bool("protect_attention_in_h2", out.protect_attention_in_h2)) return false;
        if (!read_bool("protect_dense_ffn_in_h2", out.protect_dense_ffn_in_h2)) return false;
        if (!read_bool("protect_moe_experts_in_h2", out.protect_moe_experts_in_h2)) return false;

        if (const JsonVal* fd = obj.get("fallback_dtype"); fd && fd->kind != JsonVal::JNull) {
            if (fd->kind != JsonVal::JStr || !mxfp4_detail::parse_h2_fallback_dtype(fd->str, out.fallback_dtype)) {
                err = "h2_protection.fallback_dtype invalid";
                return false;
            }
        }
        if (const JsonVal* lo = obj.get("layer_mask_lo"); lo && lo->kind == JsonVal::JNum && lo->has_u64) {
            out.layer_mask_lo = lo->u64;
        }
        if (const JsonVal* hi = obj.get("layer_mask_hi"); hi && hi->kind == JsonVal::JNum && hi->has_u64) {
            out.layer_mask_hi = hi->u64;
        }
        if (const JsonVal* arr = obj.get("protected_layers"); arr && arr->kind != JsonVal::JNull) {
            if (arr->kind != JsonVal::JArr) {
                err = "h2_protection.protected_layers must be an array";
                return false;
            }
            for (const auto& el : arr->arr) {
                if (el.kind != JsonVal::JNum || !std::isfinite(el.num) || std::trunc(el.num) != el.num) {
                    err = "h2_protection.protected_layers element must be int";
                    return false;
                }
                const int32_t li = static_cast<int32_t>(el.num);
                if (li < 0 || li >= kMaxProtectedLayers) {
                    err = "h2_protection.protected_layers index out of range";
                    return false;
                }
                out.set_layer_protected(li, true);
            }
        }
        return true;
    }

    static H2ProtectionConfig mistral5_nano_default() {
        H2ProtectionConfig cfg;
        cfg.enabled = true;
        cfg.apply_edge_layers(40, 2, 2); // Protect L0, L1, L38, L39
        cfg.protect_embed = true;
        cfg.protect_lm_head = true;
        cfg.protect_router = true;
        cfg.protect_shared_expert = false;
        cfg.protect_attention_in_h2 = true;
        cfg.protect_dense_ffn_in_h2 = true;
        cfg.protect_moe_experts_in_h2 = false;
        cfg.fallback_dtype = QuantFormat::BF16;
        return cfg;
    }
};

// ============================================================================
// 6. Container Metadata Helpers for `.jane` MXFP4 Containers
// ============================================================================
struct Mxfp4ContainerMeta {
    int32_t            schema_version = 2;
    std::string        format_name = "mxfp4_ue8m0_g32";
    uint8_t            quant_format_id = kQuantFormatMxfp4Ue8m0G32;
    int32_t            block_size = kMxfp4BlockSize;
    Mxfp4ScaleMode     scale_mode = Mxfp4ScaleMode::CEIL_DIV6;
    std::string        model_name;
    std::string        arch_family;
    int32_t            n_layers = 0;
    int32_t            hidden_size = 0;
    int32_t            n_experts = 0;
    int32_t            moe_intermediate = 0;
    int32_t            moe_latent_dim = 0;
    H2ProtectionConfig h2{};
    uint64_t           total_mxfp4_tensors = 0;
    uint64_t           total_protected_tensors = 0;

    bool validate(std::string& err) const {
        if (schema_version < 2) {
            err = "mxfp4 metadata requires schema_version >= 2";
            return false;
        }
        if (quant_format_id != kQuantFormatMxfp4Ue8m0G32) {
            err = "mxfp4 quant_format_id must be 12";
            return false;
        }
        if (block_size != kMxfp4BlockSize) {
            err = "mxfp4 block_size must be 32";
            return false;
        }
        if (hidden_size < 0 || (hidden_size > 0 && (hidden_size % kMxfp4BlockSize) != 0)) {
            err = "mxfp4 hidden_size must be 0 or a multiple of 32";
            return false;
        }
        if (n_layers < 0 || n_layers > H2ProtectionConfig::kMaxProtectedLayers) {
            err = "mxfp4 n_layers out of range";
            return false;
        }
        if (n_experts < 0) {
            err = "mxfp4 n_experts must be >= 0";
            return false;
        }
        return true;
    }

    std::string to_json() const {
        std::ostringstream oss;
        oss << "{\"schema_version\":" << schema_version
            << ",\"format\":\"" << json_escape(format_name) << "\""
            << ",\"quant_format_id\":" << static_cast<int>(quant_format_id)
            << ",\"block_size\":" << block_size
            << ",\"scale_mode\":\"" << mxfp4_scale_mode_name(scale_mode) << "\""
            << ",\"model_name\":\"" << json_escape(model_name) << "\""
            << ",\"arch_family\":\"" << json_escape(arch_family) << "\""
            << ",\"n_layers\":" << n_layers
            << ",\"hidden_size\":" << hidden_size
            << ",\"n_experts\":" << n_experts
            << ",\"moe_intermediate\":" << moe_intermediate
            << ",\"moe_latent_dim\":" << moe_latent_dim
            << ",\"total_mxfp4_tensors\":" << total_mxfp4_tensors
            << ",\"total_protected_tensors\":" << total_protected_tensors
            << ",\"h2_protection\":" << h2.to_json()
            << "}";
        return oss.str();
    }

    static bool from_json_str(const std::string& json_str, Mxfp4ContainerMeta& out, std::string& err) {
        JsonVal root;
        if (!parse_json_root_public(json_str, root) || root.kind != JsonVal::JObj) {
            err = "failed to parse MXFP4 metadata JSON object";
            return false;
        }
        out = Mxfp4ContainerMeta{};
        const JsonVal* src = root.get("mxfp4") ? root.get("mxfp4") : &root;
        if (src->kind != JsonVal::JObj) {
            err = "mxfp4 metadata section must be an object";
            return false;
        }

        auto get_i32 = [&](const JsonVal& o, const char* k, int32_t& dst) -> bool {
            const JsonVal* v = o.get(k);
            if (!v || v->kind == JsonVal::JNull) return true;
            if (v->kind != JsonVal::JNum || !std::isfinite(v->num) || std::trunc(v->num) != v->num) {
                err = std::string("mxfp4.") + k + " must be int";
                return false;
            }
            dst = static_cast<int32_t>(v->num);
            return true;
        };
        auto get_u64 = [&](const JsonVal& o, const char* k, uint64_t& dst) -> bool {
            const JsonVal* v = o.get(k);
            if (!v || v->kind == JsonVal::JNull) return true;
            if (v->kind != JsonVal::JNum || !v->has_u64) {
                err = std::string("mxfp4.") + k + " must be uint64";
                return false;
            }
            dst = v->u64;
            return true;
        };
        auto get_str = [&](const JsonVal& o, const char* k, std::string& dst) -> bool {
            const JsonVal* v = o.get(k);
            if (!v || v->kind == JsonVal::JNull) return true;
            if (v->kind != JsonVal::JStr) {
                err = std::string("mxfp4.") + k + " must be string";
                return false;
            }
            dst = v->str;
            return true;
        };

        if (!get_i32(root, "schema_version", out.schema_version)) return false;
        if (!get_str(*src, "format", out.format_name)) return false;
        int32_t qid = static_cast<int32_t>(out.quant_format_id);
        if (!get_i32(*src, "quant_format_id", qid)) return false;
        out.quant_format_id = static_cast<uint8_t>(qid);
        if (!get_i32(*src, "block_size", out.block_size)) return false;
        if (const JsonVal* sm = src->get("scale_mode"); sm && sm->kind == JsonVal::JStr) {
            if (!parse_mxfp4_scale_mode(sm->str, out.scale_mode)) {
                err = "unknown mxfp4.scale_mode: " + sm->str;
                return false;
            }
        }
        if (!get_str(*src, "model_name", out.model_name)) return false;
        if (!get_str(*src, "arch_family", out.arch_family)) return false;
        if (!get_i32(*src, "n_layers", out.n_layers)) return false;
        if (!get_i32(*src, "hidden_size", out.hidden_size)) return false;
        if (!get_i32(*src, "n_experts", out.n_experts)) return false;
        if (!get_i32(*src, "moe_intermediate", out.moe_intermediate)) return false;
        if (!get_i32(*src, "moe_latent_dim", out.moe_latent_dim)) return false;
        if (!get_u64(*src, "total_mxfp4_tensors", out.total_mxfp4_tensors)) return false;
        if (!get_u64(*src, "total_protected_tensors", out.total_protected_tensors)) return false;

        const JsonVal* h2v = src->get("h2_protection");
        if (!h2v) h2v = root.get("h2_protection");
        if (h2v && h2v->kind != JsonVal::JNull) {
            if (!H2ProtectionConfig::from_json(*h2v, out.h2, err)) return false;
        }
        return out.validate(err);
    }
};

} // namespace optc
