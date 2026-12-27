#pragma once
// Track D4 — Pure C++20 Multimodal Image Preprocessor (`image_preprocess.hpp`)
// ZERO CUDA headers, ZERO third-party dependencies.
//
// Features:
//   - Strict RFC 4648 Base64 decoder with DoS caps (<= 32 MiB encoded, <= 16 images/req)
//   - Cross-platform pure-C++20 decoders:
//       * PPM / PGM (P2, P3, P5, P6; 8-bit & 16-bit)
//       * BMP (8-bit indexed/gray, 24-bit BGR, 32-bit BGRA/bitfields; top-down & bottom-up)
//       * PNG (RFC 1950 zlib + RFC 1951 inflate stored/fixed/dynamic Huffman +
//              all 5 scanline filters None/Sub/Up/Average/Paeth; Gray/RGB/Palette/GrayA/RGBA)
//   - Windows native WIC (`#ifdef _WIN32` wincodec.h + COM RAII) for JPEG, WebP, GIF,
//     16-bit/interlaced PNG, and BMP fallback with strict pre-decode <= 8192x8192 bomb guard
//   - Aspect-preserving smart resize (Qwen-VL 28x28 multiple, Pixtral patch_size multiple,
//     Muse Vision fixed square), align-corners-false bilinear resize, RGB normalization,
//     and CHW / merge-block patchification directly to BF16/FP16/FP32.

#if __has_include("vision_section.hpp")
#include "vision_section.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#if defined(_MSC_VER)
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "windowscodecs.lib")
#endif
#endif

namespace optc {

// ============================================================================
// Shared Contract Types (coordinated across D4 & E10 workers)
// ============================================================================

#ifndef OPTC_IMAGE_INPUT_DEFINED
#define OPTC_IMAGE_INPUT_DEFINED
struct ImageInput {
    std::string media_type;   // "image/png" | "image/jpeg" | "image/webp" | "image/bmp" | "image/ppm"
    std::string data_base64;  // raw base64 payload (data URI prefix already stripped)
    std::string detail;       // optional "auto" | "low" | "high"
    int32_t     msg_index = -1;
    int32_t     part_index = -1;
};
#endif

#ifndef OPTC_VISION_ARCH_DEFINED
#define OPTC_VISION_ARCH_DEFINED
enum class VisionArch : uint8_t {
    UNKNOWN     = 0,
    MUSE_VISION = 1, // SigLIP / Muse Vision ViT
    PIXTRAL     = 2, // Mistral / Pixtral 2D-RoPE ViT
    QWEN_VL     = 3, // Qwen-VL / Qwen3.8 / Qwen4 2D-RoPE + 2x2 spatial merger ViT
};

inline const char* vision_arch_name(VisionArch a) noexcept {
    switch (a) {
        case VisionArch::MUSE_VISION: return "muse_vision";
        case VisionArch::PIXTRAL:     return "pixtral";
        case VisionArch::QWEN_VL:     return "qwen_vl";
        default:                      return "unknown";
    }
}

inline bool parse_vision_arch(const std::string& s, VisionArch& out) noexcept {
    std::string lo;
    lo.reserve(s.size());
    for (char c : s) {
        lo.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
    }
    if (lo == "muse_vision" || lo == "siglip" || lo == "siglip_vision_model" || lo == "muse") {
        out = VisionArch::MUSE_VISION;
        return true;
    }
    if (lo == "pixtral" || lo == "pixtral_vision_model" || lo == "mistral_vision") {
        out = VisionArch::PIXTRAL;
        return true;
    }
    if (lo == "qwen_vl" || lo == "qwen2_vl" || lo == "qwen2_5_vl" || lo == "qwen3_vl" ||
        lo == "qwen3_5_vl" || lo == "qwen4_vl") {
        out = VisionArch::QWEN_VL;
        return true;
    }
    out = VisionArch::UNKNOWN;
    return false;
}
#endif

// ============================================================================
// Security / DoS Caps
// ============================================================================
inline constexpr int32_t  kVisionMaxImagesPerRequest = 16;
inline constexpr uint64_t kVisionMaxEncodedBytes     = 32ULL * 1024ULL * 1024ULL; // 32 MiB base64 payload
inline constexpr uint64_t kVisionMaxDecodedBytes     = 24ULL * 1024ULL * 1024ULL; // 24 MiB raw encoded image bytes
inline constexpr int32_t  kVisionMaxImageDim         = 8192;
inline constexpr uint64_t kVisionMaxPixels           = 8192ULL * 8192ULL;         // 67,108,864 pixels max
inline constexpr int64_t  kVisionMaxBatchPatches     = 262144;                    // total patches cap per batch
inline constexpr uint64_t kVisionMaxBatchPatchBytes  = 256ULL * 1024ULL * 1024ULL; // 256 MiB BF16 batch buffer cap

// ============================================================================
// Pure C++20 IEEE-754 Float <-> BF16 / FP16 Helpers (Zero CUDA Headers)
// ============================================================================
inline uint16_t float_to_bf16_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t exp = u & 0x7F800000u;
    const uint32_t man = u & 0x007FFFFFu;
    if (exp == 0x7F800000u) {
        // Inf or NaN (preserve quiet NaN)
        return static_cast<uint16_t>((u >> 16) | (man != 0u ? 0x0040u : 0u));
    }
    // Round to nearest even
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_bits_to_float(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t float_to_fp16_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((u >> 23) & 0xFFu) - 127;
    const uint32_t man  = u & 0x007FFFFFu;
    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp < -14) {
        if (exp < -24) return static_cast<uint16_t>(sign);
        const uint32_t sub = (man | 0x00800000u) >> static_cast<uint32_t>(-14 - exp + 13);
        return static_cast<uint16_t>(sign | sub);
    }
    const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
    const uint32_t h_man = (man + 0x00000FFFu + ((man >> 13) & 1u)) >> 13;
    return static_cast<uint16_t>(sign | (h_exp + h_man));
}

// ============================================================================
// Strict Base64 Decoder (Pure C++20)
// ============================================================================
inline bool base64_decode_strict(
    std::string_view input,
    std::vector<uint8_t>& out,
    std::string& err_out,
    uint64_t max_encoded_bytes = kVisionMaxEncodedBytes,
    uint64_t max_decoded_bytes = kVisionMaxDecodedBytes)
{
    out.clear();
    err_out.clear();
    if (input.empty()) {
        err_out = "Base64 payload is empty";
        return false;
    }
    if (input.size() > max_encoded_bytes) {
        err_out = "Base64 payload exceeds maximum allowed size (" +
                  std::to_string(max_encoded_bytes) + " bytes)";
        return false;
    }

    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-2,-2,-1,-1,-2,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-3,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };

    out.reserve(std::min<size_t>((input.size() / 4) * 3 + 3, static_cast<size_t>(max_decoded_bytes)));

    uint32_t quad[4] = {0, 0, 0, 0};
    int qlen = 0;
    int pad_count = 0;
    bool seen_pad = false;

    for (size_t i = 0; i < input.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(input[i]);
        const int8_t v = kDec[ch];
        if (v == -2) continue; // ASCII whitespace (\r, \n, \t, ' ')
        if (v == -1) {
            err_out = "Invalid character in Base64 payload at byte " + std::to_string(i);
            out.clear();
            return false;
        }
        if (v == -3) { // '=' padding
            if (qlen < 2) {
                err_out = "Invalid Base64 padding placement";
                out.clear();
                return false;
            }
            seen_pad = true;
            ++pad_count;
            quad[qlen++] = 0;
        } else {
            if (seen_pad) {
                err_out = "Unexpected data after Base64 '=' padding";
                out.clear();
                return false;
            }
            quad[qlen++] = static_cast<uint32_t>(v);
        }

        if (qlen == 4) {
            if (pad_count > 2) {
                err_out = "Excessive Base64 padding";
                out.clear();
                return false;
            }
            const size_t emit = static_cast<size_t>(3 - pad_count);
            if (out.size() + emit > max_decoded_bytes) {
                err_out = "Decoded image exceeds maximum allowed byte size (" +
                          std::to_string(max_decoded_bytes) + " bytes)";
                out.clear();
                return false;
            }
            const uint32_t triple = (quad[0] << 18) | (quad[1] << 12) | (quad[2] << 6) | quad[3];
            out.push_back(static_cast<uint8_t>((triple >> 16) & 0xFFu));
            if (pad_count < 2) out.push_back(static_cast<uint8_t>((triple >> 8) & 0xFFu));
            if (pad_count < 1) out.push_back(static_cast<uint8_t>(triple & 0xFFu));
            qlen = 0;
        }
    }

    if (qlen != 0) {
        err_out = "Truncated Base64 payload (non-multiple-of-4 quantum length)";
        out.clear();
        return false;
    }
    if (out.empty()) {
        err_out = "Decoded Base64 payload is empty";
        return false;
    }
    return true;
}

inline std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kEnc[65] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        const uint32_t a = data[i];
        const uint32_t b = (i + 1 < len) ? data[i + 1] : 0u;
        const uint32_t c = (i + 2 < len) ? data[i + 2] : 0u;
        const uint32_t t = (a << 16) | (b << 8) | c;
        out.push_back(kEnc[(t >> 18) & 0x3Fu]);
        out.push_back(kEnc[(t >> 12) & 0x3Fu]);
        out.push_back((i + 1 < len) ? kEnc[(t >> 6) & 0x3Fu] : '=');
        out.push_back((i + 2 < len) ? kEnc[t & 0x3Fu] : '=');
    }
    return out;
}

// ============================================================================
// Decoded RGB Image Container + Bomb Guard
// ============================================================================
struct DecodedImageRGB {
    int32_t width  = 0;
    int32_t height = 0;
    std::vector<uint8_t> rgb; // tightly packed [height, width, 3] RGB8
};

namespace vision_detail {

inline bool validate_image_dims(int64_t w, int64_t h, std::string& err_out) {
    if (w <= 0 || h <= 0) {
        err_out = "Image dimensions must be positive (got " + std::to_string(w) + "x" + std::to_string(h) + ")";
        return false;
    }
    if (w > kVisionMaxImageDim || h > kVisionMaxImageDim) {
        err_out = "Image dimension exceeds limit " + std::to_string(kVisionMaxImageDim) +
                  " (got " + std::to_string(w) + "x" + std::to_string(h) + ")";
        return false;
    }
    const uint64_t pixels = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    if (pixels > kVisionMaxPixels) {
        err_out = "Image pixel count exceeds bomb limit (" + std::to_string(pixels) +
                  " > " + std::to_string(kVisionMaxPixels) + ")";
        return false;
    }
    return true;
}

inline uint16_t read_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
inline uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
inline int32_t read_le32s(const uint8_t* p) noexcept {
    return static_cast<int32_t>(read_le32(p));
}
inline uint32_t read_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

// ============================================================================
// Pure-C++20 PPM / PGM Decoder (P2, P3, P5, P6)
// ============================================================================
inline bool decode_pnm_rgb(const uint8_t* data, size_t len, DecodedImageRGB& out, std::string& err_out) {
    if (len < 7 || data[0] != 'P') {
        err_out = "Not a valid PPM/PGM header";
        return false;
    }
    const char fmt = static_cast<char>(data[1]);
    if (fmt != '2' && fmt != '3' && fmt != '5' && fmt != '6') {
        err_out = "Unsupported PNM format (expected P2/P3/P5/P6)";
        return false;
    }
    size_t pos = 2;
    auto skip_ws_and_comments = [&]() {
        while (pos < len) {
            const uint8_t c = data[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos;
            } else if (c == '#') {
                while (pos < len && data[pos] != '\n') ++pos;
            } else {
                break;
            }
        }
    };
    auto read_uint = [&](int64_t& val) -> bool {
        skip_ws_and_comments();
        if (pos >= len || data[pos] < '0' || data[pos] > '9') return false;
        int64_t v = 0;
        while (pos < len && data[pos] >= '0' && data[pos] <= '9') {
            v = v * 10 + (data[pos++] - '0');
            if (v > 100000000LL) return false;
        }
        val = v;
        return true;
    };

    int64_t w = 0, h = 0, maxval = 0;
    if (!read_uint(w) || !read_uint(h) || !read_uint(maxval)) {
        err_out = "Malformed PNM header dimensions/maxval";
        return false;
    }
    if (!validate_image_dims(w, h, err_out)) return false;
    if (maxval <= 0 || maxval > 65535) {
        err_out = "Invalid PNM maxval";
        return false;
    }
    if (pos >= len || (data[pos] != ' ' && data[pos] != '\t' && data[pos] != '\r' && data[pos] != '\n')) {
        err_out = "Missing whitespace separator after PNM maxval";
        return false;
    }
    ++pos; // single whitespace byte before binary raster

    const bool is_color = (fmt == '3' || fmt == '6');
    const bool is_bin   = (fmt == '5' || fmt == '6');
    const size_t npix   = static_cast<size_t>(w) * static_cast<size_t>(h);
    const int comps     = is_color ? 3 : 1;
    const size_t rem    = len - pos;

    if (is_bin) {
        const size_t bps  = (maxval > 255) ? 2 : 1;
        const size_t need = npix * static_cast<size_t>(comps) * bps;
        if (rem < need) {
            err_out = "Truncated binary PNM pixel data";
            return false;
        }
    } else {
        // Each ASCII sample requires >= 1 digit and consecutive samples require >= 1 separator byte.
        const size_t n_samples = npix * static_cast<size_t>(comps);
        const size_t min_ascii_bytes = (n_samples > 0) ? (2 * n_samples - 1) : 0;
        if (rem < min_ascii_bytes) {
            err_out = "Truncated ASCII PNM pixel data";
            return false;
        }
    }

    out.width  = static_cast<int32_t>(w);
    out.height = static_cast<int32_t>(h);
    out.rgb.resize(npix * 3);

    auto scale_sample = [maxval](int64_t s) -> uint8_t {
        if (s < 0) s = 0;
        if (s > maxval) s = maxval;
        if (maxval == 255) return static_cast<uint8_t>(s);
        return static_cast<uint8_t>((s * 255 + maxval / 2) / maxval);
    };

    if (is_bin) {
        const size_t bps = (maxval > 255) ? 2 : 1;
        for (size_t i = 0; i < npix; ++i) {
            if (is_color) {
                for (int c = 0; c < 3; ++c) {
                    int64_t v = (bps == 1)
                        ? data[pos++]
                        : ((static_cast<int64_t>(data[pos]) << 8) | data[pos + 1]);
                    if (bps == 2) pos += 2;
                    out.rgb[i * 3 + c] = scale_sample(v);
                }
            } else {
                int64_t v = (bps == 1)
                    ? data[pos++]
                    : ((static_cast<int64_t>(data[pos]) << 8) | data[pos + 1]);
                if (bps == 2) pos += 2;
                const uint8_t g = scale_sample(v);
                out.rgb[i * 3 + 0] = g;
                out.rgb[i * 3 + 1] = g;
                out.rgb[i * 3 + 2] = g;
            }
        }
    } else {
        for (size_t i = 0; i < npix; ++i) {
            if (is_color) {
                for (int c = 0; c < 3; ++c) {
                    int64_t v = 0;
                    if (!read_uint(v)) {
                        err_out = "Truncated ASCII PPM pixel data";
                        out.width = 0;
                        out.height = 0;
                        out.rgb.clear();
                        return false;
                    }
                    out.rgb[i * 3 + c] = scale_sample(v);
                }
            } else {
                int64_t v = 0;
                if (!read_uint(v)) {
                    err_out = "Truncated ASCII PGM pixel data";
                    out.width = 0;
                    out.height = 0;
                    out.rgb.clear();
                    return false;
                }
                const uint8_t g = scale_sample(v);
                out.rgb[i * 3 + 0] = g;
                out.rgb[i * 3 + 1] = g;
                out.rgb[i * 3 + 2] = g;
            }
        }
    }
    return true;
}

// ============================================================================
// Pure-C++20 BMP Decoder (8/24/32-bit, BI_RGB & BI_BITFIELDS)
// ============================================================================
inline bool decode_bmp_rgb(
    const uint8_t* data, size_t len,
    DecodedImageRGB& out,
    bool& unsupported_variant,
    std::string& err_out)
{
    unsupported_variant = false;
    if (len < 54 || data[0] != 'B' || data[1] != 'M') {
        err_out = "Not a valid BMP file";
        return false;
    }
    const uint32_t pix_off  = read_le32(data + 10);
    const uint32_t dib_size = read_le32(data + 14);
    if (dib_size < 40 || static_cast<size_t>(dib_size) > len - 14 || static_cast<size_t>(pix_off) > len) {
        err_out = "Invalid BMP DIB header or pixel offset";
        return false;
    }
    const int32_t  raw_w       = read_le32s(data + 18);
    const int32_t  raw_h       = read_le32s(data + 22);
    const uint16_t planes      = read_le16(data + 26);
    const uint16_t bpp         = read_le16(data + 28);
    const uint32_t compression = read_le32(data + 30);
    const uint32_t clr_used    = read_le32(data + 46);

    const bool top_down = (raw_h < 0);
    const int64_t w = static_cast<int64_t>(raw_w);
    const int64_t h = (raw_h == INT32_MIN) ? (static_cast<int64_t>(INT32_MAX) + 1) : std::abs(static_cast<int64_t>(raw_h));
    if (!validate_image_dims(w, h, err_out)) return false;
    if (planes != 1) {
        err_out = "Unsupported BMP color planes";
        return false;
    }
    if (bpp != 8 && bpp != 24 && bpp != 32) {
        unsupported_variant = true;
        err_out = "Unsupported BMP bit depth (supported: 8, 24, 32)";
        return false;
    }
    if (compression != 0 && !(compression == 3 && bpp == 32)) {
        unsupported_variant = true;
        err_out = "Unsupported BMP compression";
        return false;
    }

    const uint64_t row_bytes = ((static_cast<uint64_t>(w) * bpp + 31ULL) / 32ULL) * 4ULL;
    const uint64_t img_bytes = row_bytes * static_cast<uint64_t>(h);
    if (img_bytes > static_cast<uint64_t>(len - static_cast<size_t>(pix_off))) {
        err_out = "Truncated BMP pixel data";
        return false;
    }

    // Optional 8-bit palette
    std::array<uint8_t, 256 * 3> pal{};
    if (bpp == 8) {
        const size_t pal_off = 14 + static_cast<size_t>(dib_size);
        const uint32_t n_pal = (clr_used > 0 && clr_used <= 256) ? clr_used : 256;
        if (pal_off > len || static_cast<size_t>(n_pal) * 4 > len - pal_off) {
            err_out = "Truncated BMP palette";
            return false;
        }
        for (uint32_t i = 0; i < n_pal; ++i) {
            pal[i * 3 + 0] = data[pal_off + i * 4 + 2]; // R
            pal[i * 3 + 1] = data[pal_off + i * 4 + 1]; // G
            pal[i * 3 + 2] = data[pal_off + i * 4 + 0]; // B
        }
    }

    // Optional 32-bit BI_BITFIELDS masks
    uint32_t r_mask = 0x00FF0000u, g_mask = 0x0000FF00u, b_mask = 0x000000FFu;
    int r_shift = 16, g_shift = 8, b_shift = 0;
    if (compression == 3 && bpp == 32) {
        const size_t mask_off = (dib_size >= 52) ? 54 : (14 + static_cast<size_t>(dib_size));
        if (mask_off > len || 12 > len - mask_off) {
            err_out = "Truncated BMP BI_BITFIELDS mask table";
            return false;
        }
        r_mask = read_le32(data + mask_off + 0);
        g_mask = read_le32(data + mask_off + 4);
        b_mask = read_le32(data + mask_off + 8);
        auto mask_shift = [](uint32_t m) -> int {
            if (m == 0) return 0;
            int s = 0;
            while (((m >> s) & 1u) == 0u && s < 31) ++s;
            return s;
        };
        r_shift = mask_shift(r_mask);
        g_shift = mask_shift(g_mask);
        b_shift = mask_shift(b_mask);
    }

    out.width  = static_cast<int32_t>(w);
    out.height = static_cast<int32_t>(h);
    out.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);

    for (int64_t y = 0; y < h; ++y) {
        const int64_t src_y = top_down ? y : (h - 1 - y);
        const uint8_t* src_row = data + pix_off + static_cast<size_t>(src_y) * static_cast<size_t>(row_bytes);
        uint8_t* dst_row = out.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 3;
        if (bpp == 24) {
            for (int64_t x = 0; x < w; ++x) {
                dst_row[x * 3 + 0] = src_row[x * 3 + 2];
                dst_row[x * 3 + 1] = src_row[x * 3 + 1];
                dst_row[x * 3 + 2] = src_row[x * 3 + 0];
            }
        } else if (bpp == 32) {
            for (int64_t x = 0; x < w; ++x) {
                const uint32_t px = read_le32(src_row + x * 4);
                dst_row[x * 3 + 0] = static_cast<uint8_t>((px & r_mask) >> r_shift);
                dst_row[x * 3 + 1] = static_cast<uint8_t>((px & g_mask) >> g_shift);
                dst_row[x * 3 + 2] = static_cast<uint8_t>((px & b_mask) >> b_shift);
            }
        } else {
            for (int64_t x = 0; x < w; ++x) {
                const uint8_t idx = src_row[x];
                dst_row[x * 3 + 0] = pal[idx * 3 + 0];
                dst_row[x * 3 + 1] = pal[idx * 3 + 1];
                dst_row[x * 3 + 2] = pal[idx * 3 + 2];
            }
        }
    }
    return true;
}

// ============================================================================
// Pure-C++20 RFC 1950 (zlib) + RFC 1951 (DEFLATE / Inflate) + PNG Decoder
// Supports stored, fixed-Huffman, and dynamic-Huffman blocks + all 5 PNG filters.
// Strictly bounds inflated output size to defeat decompression bombs!
// ============================================================================
struct InflateBitReader {
    const uint8_t* data = nullptr;
    size_t len = 0;
    size_t byte_pos = 0;
    uint32_t bit_buf = 0;
    int bit_cnt = 0;

    bool ensure_bits(int n) noexcept {
        while (bit_cnt < n) {
            if (byte_pos >= len) return false;
            bit_buf |= static_cast<uint32_t>(data[byte_pos++]) << bit_cnt;
            bit_cnt += 8;
        }
        return true;
    }

    bool read_bits(int n, uint32_t& out) noexcept {
        if (n == 0) { out = 0; return true; }
        if (!ensure_bits(n)) return false;
        out = bit_buf & ((1u << n) - 1u);
        bit_buf >>= n;
        bit_cnt -= n;
        return true;
    }

    void align_byte() noexcept {
        const int drop = bit_cnt & 7;
        bit_buf >>= drop;
        bit_cnt -= drop;
    }

    bool read_bytes_aligned(uint8_t* dst, size_t n) noexcept {
        align_byte();
        while (n > 0 && bit_cnt >= 8) {
            *dst++ = static_cast<uint8_t>(bit_buf & 0xFFu);
            bit_buf >>= 8;
            bit_cnt -= 8;
            --n;
        }
        if (n > len - byte_pos) return false;
        if (n > 0) {
            std::memcpy(dst, data + byte_pos, n);
            byte_pos += n;
        }
        return true;
    }
};

struct HuffTable {
    static constexpr int kMaxBits = 15;
    std::array<int, kMaxBits + 1> count{};
    std::array<int, kMaxBits + 1> first_code{};
    std::array<int, kMaxBits + 1> first_sym{};
    std::vector<uint16_t> symbols;

    bool build(const uint8_t* lengths, int num_syms) {
        count.fill(0);
        int max_len = 0;
        for (int i = 0; i < num_syms; ++i) {
            if (lengths[i] > kMaxBits) return false;
            if (lengths[i] > 0) {
                ++count[lengths[i]];
                if (lengths[i] > max_len) max_len = lengths[i];
            }
        }
        int total = 0;
        int code = 0;
        for (int bits = 1; bits <= kMaxBits; ++bits) {
            code = (code + count[bits - 1]) << 1;
            first_code[bits] = code;
            first_sym[bits] = total;
            total += count[bits];
            if (code + count[bits] > (1 << bits)) return false; // oversubscribed
        }
        symbols.assign(static_cast<size_t>(total), 0);
        std::array<int, kMaxBits + 1> offs = first_sym;
        for (int i = 0; i < num_syms; ++i) {
            const uint8_t l = lengths[i];
            if (l > 0) {
                symbols[static_cast<size_t>(offs[l]++)] = static_cast<uint16_t>(i);
            }
        }
        return true;
    }

    bool decode(InflateBitReader& br, uint16_t& sym_out) const noexcept {
        int code = 0;
        for (int bits = 1; bits <= kMaxBits; ++bits) {
            uint32_t b = 0;
            if (!br.read_bits(1, b)) return false;
            code = (code << 1) | static_cast<int>(b);
            const int cnt = count[bits];
            const int diff = code - first_code[bits];
            if (diff >= 0 && diff < cnt) {
                sym_out = symbols[static_cast<size_t>(first_sym[bits] + diff)];
                return true;
            }
        }
        return false;
    }
};

inline bool zlib_inflate_exact(
    const uint8_t* zdata, size_t zlen,
    size_t max_out_bytes,
    std::vector<uint8_t>& out,
    std::string& err_out)
{
    out.clear();
    if (zlen < 6) {
        err_out = "Truncated zlib stream";
        return false;
    }
    const uint8_t cmf = zdata[0];
    const uint8_t flg = zdata[1];
    if ((cmf & 0x0Fu) != 8u || ((static_cast<uint32_t>(cmf) << 8) + flg) % 31u != 0u) {
        err_out = "Invalid zlib header";
        return false;
    }
    size_t hdr_len = 2;
    if (flg & 0x20u) {
        err_out = "Preset zlib dictionary not supported in PNG";
        return false;
    }
    if (hdr_len + 4 > zlen) {
        err_out = "Truncated zlib payload";
        return false;
    }

    InflateBitReader br{zdata + hdr_len, zlen - hdr_len - 4, 0, 0, 0};
    out.reserve(std::min<size_t>(max_out_bytes, std::max<size_t>(zlen * 4, 4096)));

    static constexpr uint16_t kLenBase[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,
        35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static constexpr uint8_t kLenExtra[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,
        3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static constexpr uint16_t kDistBase[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,
        257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static constexpr uint8_t kDistExtra[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,
        7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };
    static constexpr uint8_t kCodeOrder[19] = {
        16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
    };

    uint32_t bfinal = 0;
    do {
        uint32_t btype = 0;
        if (!br.read_bits(1, bfinal) || !br.read_bits(2, btype)) {
            err_out = "Truncated DEFLATE block header";
            return false;
        }
        if (btype == 0) {
            uint8_t hdr4[4];
            if (!br.read_bytes_aligned(hdr4, 4)) {
                err_out = "Truncated stored DEFLATE block";
                return false;
            }
            const uint16_t blen  = read_le16(hdr4);
            const uint16_t nblen = read_le16(hdr4 + 2);
            if (static_cast<uint16_t>(~blen) != nblen) {
                err_out = "Corrupt stored DEFLATE block length";
                return false;
            }
            if (static_cast<size_t>(blen) > max_out_bytes - out.size()) {
                err_out = "PNG inflate output exceeds expected image byte size (decompression bomb guard)";
                return false;
            }
            const size_t old_sz = out.size();
            out.resize(old_sz + blen);
            if (!br.read_bytes_aligned(out.data() + old_sz, blen)) {
                err_out = "Truncated stored DEFLATE data";
                return false;
            }
        } else if (btype == 1 || btype == 2) {
            HuffTable litlen_tbl, dist_tbl;
            if (btype == 1) {
                uint8_t ll[288];
                for (int i = 0; i <= 143; ++i) ll[i] = 8;
                for (int i = 144; i <= 255; ++i) ll[i] = 9;
                for (int i = 256; i <= 279; ++i) ll[i] = 7;
                for (int i = 280; i <= 287; ++i) ll[i] = 8;
                uint8_t dl[32];
                for (int i = 0; i < 32; ++i) dl[i] = 5;
                if (!litlen_tbl.build(ll, 288) || !dist_tbl.build(dl, 32)) {
                    err_out = "Failed building fixed Huffman tables";
                    return false;
                }
            } else {
                uint32_t hlit = 0, hdist = 0, hclen = 0;
                if (!br.read_bits(5, hlit) || !br.read_bits(5, hdist) || !br.read_bits(4, hclen)) {
                    err_out = "Truncated dynamic Huffman header";
                    return false;
                }
                hlit += 257;
                hdist += 1;
                hclen += 4;
                if (hlit > 286 || hdist > 30) {
                    err_out = "Invalid dynamic Huffman counts";
                    return false;
                }
                uint8_t cl_lens[19] = {};
                for (uint32_t i = 0; i < hclen; ++i) {
                    uint32_t v = 0;
                    if (!br.read_bits(3, v)) {
                        err_out = "Truncated code-length table";
                        return false;
                    }
                    cl_lens[kCodeOrder[i]] = static_cast<uint8_t>(v);
                }
                HuffTable cl_tbl;
                if (!cl_tbl.build(cl_lens, 19)) {
                    err_out = "Invalid code-length Huffman tree";
                    return false;
                }
                std::vector<uint8_t> all_lens(hlit + hdist, 0);
                uint32_t idx = 0;
                while (idx < hlit + hdist) {
                    uint16_t sym = 0;
                    if (!cl_tbl.decode(br, sym)) {
                        err_out = "Invalid code-length symbol";
                        return false;
                    }
                    if (sym < 16) {
                        all_lens[idx++] = static_cast<uint8_t>(sym);
                    } else if (sym == 16) {
                        if (idx == 0) { err_out = "Invalid repeat-prev at start"; return false; }
                        uint32_t rep = 0;
                        if (!br.read_bits(2, rep)) { err_out = "Truncated repeat-prev"; return false; }
                        rep += 3;
                        const uint8_t prev = all_lens[idx - 1];
                        if (idx + rep > hlit + hdist) { err_out = "Code-length overflow"; return false; }
                        for (uint32_t r = 0; r < rep; ++r) all_lens[idx++] = prev;
                    } else if (sym == 17) {
                        uint32_t rep = 0;
                        if (!br.read_bits(3, rep)) { err_out = "Truncated repeat-zero"; return false; }
                        rep += 3;
                        if (idx + rep > hlit + hdist) { err_out = "Code-length zero overflow"; return false; }
                        for (uint32_t r = 0; r < rep; ++r) all_lens[idx++] = 0;
                    } else if (sym == 18) {
                        uint32_t rep = 0;
                        if (!br.read_bits(7, rep)) { err_out = "Truncated repeat-zero-long"; return false; }
                        rep += 11;
                        if (idx + rep > hlit + hdist) { err_out = "Code-length zero-long overflow"; return false; }
                        for (uint32_t r = 0; r < rep; ++r) all_lens[idx++] = 0;
                    } else {
                        err_out = "Unknown code-length symbol";
                        return false;
                    }
                }
                if (!litlen_tbl.build(all_lens.data(), static_cast<int>(hlit)) ||
                    !dist_tbl.build(all_lens.data() + hlit, static_cast<int>(hdist))) {
                    err_out = "Invalid dynamic Huffman tree";
                    return false;
                }
            }

            for (;;) {
                uint16_t sym = 0;
                if (!litlen_tbl.decode(br, sym)) {
                    err_out = "Invalid DEFLATE literal/length symbol";
                    return false;
                }
                if (sym < 256) {
                    if (out.size() >= max_out_bytes) {
                        err_out = "PNG inflate output exceeds expected image byte size (decompression bomb guard)";
                        return false;
                    }
                    out.push_back(static_cast<uint8_t>(sym));
                } else if (sym == 256) {
                    break;
                } else {
                    const int lidx = static_cast<int>(sym) - 257;
                    if (lidx < 0 || lidx >= 29) {
                        err_out = "Out-of-range DEFLATE length code";
                        return false;
                    }
                    uint32_t lextra = 0;
                    if (!br.read_bits(kLenExtra[lidx], lextra)) {
                        err_out = "Truncated DEFLATE length extra bits";
                        return false;
                    }
                    const size_t match_len = static_cast<size_t>(kLenBase[lidx]) + lextra;

                    uint16_t dsym = 0;
                    if (!dist_tbl.decode(br, dsym) || dsym >= 30) {
                        err_out = "Invalid DEFLATE distance code";
                        return false;
                    }
                    uint32_t dextra = 0;
                    if (!br.read_bits(kDistExtra[dsym], dextra)) {
                        err_out = "Truncated DEFLATE distance extra bits";
                        return false;
                    }
                    const size_t dist = static_cast<size_t>(kDistBase[dsym]) + dextra;
                    if (dist == 0 || dist > out.size()) {
                        err_out = "Invalid DEFLATE back-reference distance";
                        return false;
                    }
                    if (match_len > max_out_bytes - out.size()) {
                        err_out = "PNG inflate match exceeds expected image byte size (decompression bomb guard)";
                        return false;
                    }
                    for (size_t k = 0; k < match_len; ++k) {
                        const uint8_t b = out[out.size() - dist];
                        out.push_back(b);
                    }
                }
            }
        } else {
            err_out = "Reserved DEFLATE block type 3";
            return false;
        }
    } while (bfinal == 0);

    // Verify RFC 1950 Adler-32 trailer (big-endian 4 bytes at end of zlib stream)
    uint32_t s1 = 1u;
    uint32_t s2 = 0u;
    for (uint8_t b : out) {
        s1 += b;
        if (s1 >= 65521u) s1 -= 65521u;
        s2 += s1;
        if (s2 >= 65521u) s2 -= 65521u;
    }
    const uint32_t got_adler = (s2 << 16) | s1;
    const uint32_t exp_adler = read_be32(zdata + zlen - 4);
    if (got_adler != exp_adler) {
        err_out = "PNG zlib Adler-32 checksum mismatch";
        out.clear();
        return false;
    }

    return true;
}

inline uint8_t png_paeth_predictor(int a, int b, int c) noexcept {
    const int p  = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

// Returns true on success; sets `unsupported_variant = true` for valid PNGs needing WIC (e.g. 16-bit or interlaced).
inline bool decode_png_rgb_pure(
    const uint8_t* data, size_t len,
    DecodedImageRGB& out,
    bool& unsupported_variant,
    std::string& err_out)
{
    unsupported_variant = false;
    static constexpr uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (len < 33 || std::memcmp(data, kSig, 8) != 0) {
        err_out = "Not a valid PNG signature";
        return false;
    }

    size_t pos = 8;
    bool got_ihdr = false;
    bool got_iend = false;
    int64_t w = 0, h = 0;
    uint8_t bit_depth = 0, color_type = 0, compression = 0, filter_m = 0, interlace = 0;
    std::vector<uint8_t> palette;
    std::vector<uint8_t> idat;

    while (len - pos >= 12) {
        const uint32_t clen = read_be32(data + pos);
        const uint8_t* ctype = data + pos + 4;
        const size_t cdata_off = pos + 8;
        if (static_cast<size_t>(clen) > len - cdata_off || 4 > len - cdata_off - static_cast<size_t>(clen)) {
            err_out = "Truncated PNG chunk";
            return false;
        }
        const uint8_t* cdata = data + cdata_off;
        pos = cdata_off + static_cast<size_t>(clen) + 4; // skip 4-byte CRC

        if (std::memcmp(ctype, "IHDR", 4) == 0) {
            if (clen != 13 || got_ihdr) {
                err_out = "Invalid PNG IHDR chunk";
                return false;
            }
            w           = static_cast<int64_t>(read_be32(cdata + 0));
            h           = static_cast<int64_t>(read_be32(cdata + 4));
            bit_depth   = cdata[8];
            color_type  = cdata[9];
            compression = cdata[10];
            filter_m    = cdata[11];
            interlace   = cdata[12];
            if (!validate_image_dims(w, h, err_out)) return false;
            if (compression != 0 || filter_m != 0) {
                err_out = "Unsupported PNG compression/filter method";
                return false;
            }
            if (bit_depth != 8 || interlace != 0) {
                unsupported_variant = true;
                err_out = "PNG variant (bit_depth=" + std::to_string(bit_depth) +
                          ", interlace=" + std::to_string(interlace) + ") requires WIC fallback";
                return false;
            }
            if (color_type != 0 && color_type != 2 && color_type != 3 && color_type != 4 && color_type != 6) {
                err_out = "Invalid PNG color type";
                return false;
            }
            got_ihdr = true;
        } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
            if (clen == 0 || (clen % 3) != 0 || clen > 768) {
                err_out = "Invalid PNG PLTE chunk";
                return false;
            }
            palette.assign(cdata, cdata + clen);
        } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
            if (!got_ihdr) { err_out = "PNG IDAT before IHDR"; return false; }
            if (static_cast<size_t>(clen) > static_cast<size_t>(kVisionMaxDecodedBytes) - idat.size()) {
                err_out = "PNG IDAT stream exceeds max decoded cap";
                return false;
            }
            idat.insert(idat.end(), cdata, cdata + clen);
        } else if (std::memcmp(ctype, "IEND", 4) == 0) {
            got_iend = true;
            break;
        }
    }

    if (!got_ihdr || !got_iend || idat.empty()) {
        err_out = "Incomplete PNG stream (missing IHDR/IDAT/IEND)";
        return false;
    }

    int bpp = 0;
    switch (color_type) {
        case 0: bpp = 1; break; // Gray
        case 2: bpp = 3; break; // RGB
        case 3: bpp = 1; break; // Palette
        case 4: bpp = 2; break; // Gray+Alpha
        case 6: bpp = 4; break; // RGBA
        default: err_out = "Unsupported PNG color type"; return false;
    }
    if (color_type == 3 && palette.empty()) {
        err_out = "Indexed PNG missing PLTE chunk";
        return false;
    }

    const size_t stride = static_cast<size_t>(w) * static_cast<size_t>(bpp);
    const size_t expected_raw = static_cast<size_t>(h) * (1 + stride);
    std::vector<uint8_t> raw;
    if (!zlib_inflate_exact(idat.data(), idat.size(), expected_raw, raw, err_out)) {
        return false;
    }
    if (raw.size() != expected_raw) {
        err_out = "PNG inflated byte count mismatch (" + std::to_string(raw.size()) +
                  " != " + std::to_string(expected_raw) + ")";
        return false;
    }

    // Reconstruct scanline filters in-place per row
    std::vector<uint8_t> prev_row(stride, 0);
    std::vector<uint8_t> cur_row(stride, 0);

    out.width  = static_cast<int32_t>(w);
    out.height = static_cast<int32_t>(h);
    out.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);

    for (int64_t y = 0; y < h; ++y) {
        const uint8_t* src = raw.data() + static_cast<size_t>(y) * (1 + stride);
        const uint8_t ftype = src[0];
        const uint8_t* scan = src + 1;

        for (size_t x = 0; x < stride; ++x) {
            const uint8_t left   = (x >= static_cast<size_t>(bpp)) ? cur_row[x - bpp] : 0;
            const uint8_t up     = prev_row[x];
            const uint8_t upleft = (x >= static_cast<size_t>(bpp)) ? prev_row[x - bpp] : 0;
            uint8_t recon = 0;
            switch (ftype) {
                case 0: recon = scan[x]; break;
                case 1: recon = static_cast<uint8_t>(scan[x] + left); break;
                case 2: recon = static_cast<uint8_t>(scan[x] + up); break;
                case 3: recon = static_cast<uint8_t>(scan[x] + ((static_cast<int>(left) + static_cast<int>(up)) >> 1)); break;
                case 4: recon = static_cast<uint8_t>(scan[x] + png_paeth_predictor(left, up, upleft)); break;
                default:
                    err_out = "Invalid PNG scanline filter type " + std::to_string(ftype);
                    out.width = 0;
                    out.height = 0;
                    out.rgb.clear();
                    return false;
            }
            cur_row[x] = recon;
        }

        uint8_t* dst = out.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 3;
        if (color_type == 2) {
            std::memcpy(dst, cur_row.data(), stride);
        } else if (color_type == 6) {
            for (int64_t x = 0; x < w; ++x) {
                dst[x * 3 + 0] = cur_row[x * 4 + 0];
                dst[x * 3 + 1] = cur_row[x * 4 + 1];
                dst[x * 3 + 2] = cur_row[x * 4 + 2];
            }
        } else if (color_type == 0) {
            for (int64_t x = 0; x < w; ++x) {
                const uint8_t g = cur_row[x];
                dst[x * 3 + 0] = g;
                dst[x * 3 + 1] = g;
                dst[x * 3 + 2] = g;
            }
        } else if (color_type == 4) {
            for (int64_t x = 0; x < w; ++x) {
                const uint8_t g = cur_row[x * 2];
                dst[x * 3 + 0] = g;
                dst[x * 3 + 1] = g;
                dst[x * 3 + 2] = g;
            }
        } else if (color_type == 3) {
            const size_t n_entries = palette.size() / 3;
            for (int64_t x = 0; x < w; ++x) {
                const size_t idx = cur_row[x];
                if (idx >= n_entries) {
                    err_out = "PNG palette index out of range";
                    out.width = 0;
                    out.height = 0;
                    out.rgb.clear();
                    return false;
                }
                dst[x * 3 + 0] = palette[idx * 3 + 0];
                dst[x * 3 + 1] = palette[idx * 3 + 1];
                dst[x * 3 + 2] = palette[idx * 3 + 2];
            }
        }
        std::swap(prev_row, cur_row);
    }
    return true;
}

// ============================================================================
// Windows WIC Decoder (#ifdef _WIN32) — JPEG, WebP, GIF, 16-bit/Interlaced PNG
// Strict COM RAII + pre-decode dimension bomb cap (<= 8192x8192)
// ============================================================================
#ifdef _WIN32
template <typename T>
struct ComPtrGuard {
    T* ptr = nullptr;
    ComPtrGuard() = default;
    ~ComPtrGuard() { if (ptr) ptr->Release(); }
    ComPtrGuard(const ComPtrGuard&) = delete;
    ComPtrGuard& operator=(const ComPtrGuard&) = delete;
    T** put() noexcept { return &ptr; }
    T* get() const noexcept { return ptr; }
    T* operator->() const noexcept { return ptr; }
    explicit operator bool() const noexcept { return ptr != nullptr; }
};

struct ComInitGuard {
    bool should_uninit = false;
    bool ok = false;
    ComInitGuard() noexcept {
        const HRESULT hr = ::CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (SUCCEEDED(hr)) {
            should_uninit = true;
            ok = true;
        } else if (hr == RPC_E_CHANGED_MODE) {
            // Thread already initialized COM in STA mode; safe to use WIC without uninitializing.
            should_uninit = false;
            ok = true;
        }
    }
    ~ComInitGuard() noexcept {
        if (should_uninit) ::CoUninitialize();
    }
    ComInitGuard(const ComInitGuard&) = delete;
    ComInitGuard& operator=(const ComInitGuard&) = delete;
};

inline bool decode_wic_rgb(const uint8_t* data, size_t len, DecodedImageRGB& out, std::string& err_out) {
    if (len == 0 || len > kVisionMaxDecodedBytes || len > static_cast<size_t>(std::numeric_limits<DWORD>::max())) {
        err_out = "Invalid image byte length for WIC decoder";
        return false;
    }
    ComInitGuard com_guard;
    if (!com_guard.ok) {
        err_out = "WIC COM initialization failed";
        return false;
    }

    ComPtrGuard<IWICImagingFactory> factory;
    HRESULT hr = ::CoCreateInstance(
        CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
        IID_IWICImagingFactory, reinterpret_cast<void**>(factory.put()));
    if (FAILED(hr) || !factory) {
        err_out = "Failed to instantiate IWICImagingFactory";
        return false;
    }

    ComPtrGuard<IWICStream> stream;
    hr = factory->CreateStream(stream.put());
    if (FAILED(hr) || !stream) {
        err_out = "WIC CreateStream failed";
        return false;
    }
    hr = stream->InitializeFromMemory(const_cast<BYTE*>(reinterpret_cast<const BYTE*>(data)),
                                      static_cast<DWORD>(len));
    if (FAILED(hr)) {
        err_out = "WIC InitializeFromMemory failed";
        return false;
    }

    ComPtrGuard<IWICBitmapDecoder> decoder;
    hr = factory->CreateDecoderFromStream(
        stream.get(), nullptr, WICDecodeMetadataCacheOnDemand, decoder.put());
    if (FAILED(hr) || !decoder) {
        err_out = "WIC could not decode image stream (unsupported or corrupt format)";
        return false;
    }

    GUID container_fmt{};
    hr = decoder->GetContainerFormat(&container_fmt);
    if (FAILED(hr)) {
        err_out = "WIC GetContainerFormat failed";
        return false;
    }
    const bool fmt_allowed =
        ::IsEqualGUID(container_fmt, GUID_ContainerFormatPng) ||
        ::IsEqualGUID(container_fmt, GUID_ContainerFormatJpeg) ||
        ::IsEqualGUID(container_fmt, GUID_ContainerFormatWebp) ||
        ::IsEqualGUID(container_fmt, GUID_ContainerFormatBmp);
    if (!fmt_allowed) {
        err_out = "WIC container format not in allowlist (allowed: PNG, JPEG, WebP, BMP)";
        return false;
    }

    ComPtrGuard<IWICBitmapFrameDecode> frame;
    hr = decoder->GetFrame(0, frame.put());
    if (FAILED(hr) || !frame) {
        err_out = "WIC GetFrame(0) failed";
        return false;
    }

    UINT w = 0, h = 0;
    hr = frame->GetSize(&w, &h);
    if (FAILED(hr)) {
        err_out = "WIC GetSize failed";
        return false;
    }
    // Enforce strict decompression-bomb dimension cap BEFORE decoding pixels!
    if (!validate_image_dims(static_cast<int64_t>(w), static_cast<int64_t>(h), err_out)) {
        return false;
    }

    ComPtrGuard<IWICFormatConverter> converter;
    hr = factory->CreateFormatConverter(converter.put());
    if (FAILED(hr) || !converter) {
        err_out = "WIC CreateFormatConverter failed";
        return false;
    }
    hr = converter->Initialize(
        frame.get(), GUID_WICPixelFormat24bppRGB,
        WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom);
    if (FAILED(hr)) {
        err_out = "WIC FormatConverter Initialize(24bppRGB) failed";
        return false;
    }

    const UINT stride = w * 3u;
    const uint64_t total_bytes = static_cast<uint64_t>(stride) * static_cast<uint64_t>(h);
    if (total_bytes > static_cast<uint64_t>(std::numeric_limits<UINT>::max())) {
        err_out = "WIC output buffer size overflow";
        return false;
    }

    out.width  = static_cast<int32_t>(w);
    out.height = static_cast<int32_t>(h);
    out.rgb.resize(static_cast<size_t>(total_bytes));
    hr = converter->CopyPixels(nullptr, stride, static_cast<UINT>(total_bytes), out.rgb.data());
    if (FAILED(hr)) {
        err_out = "WIC CopyPixels failed";
        out.width = 0;
        out.height = 0;
        out.rgb.clear();
        return false;
    }
    return true;
}
#endif // _WIN32

inline std::string normalize_image_media_type(std::string_view raw) {
    size_t start = 0;
    while (start < raw.size() && (raw[start] == ' ' || raw[start] == '\t' || raw[start] == '\r' || raw[start] == '\n')) {
        ++start;
    }
    size_t end = raw.find(';', start);
    if (end == std::string_view::npos) end = raw.size();
    while (end > start && (raw[end - 1] == ' ' || raw[end - 1] == '\t' || raw[end - 1] == '\r' || raw[end - 1] == '\n')) {
        --end;
    }
    std::string lo;
    lo.reserve(end - start);
    for (size_t i = start; i < end; ++i) {
        const char c = raw[i];
        lo.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
    }
    if (lo == "image/png") return "image/png";
    if (lo == "image/jpeg" || lo == "image/jpg") return "image/jpeg";
    if (lo == "image/webp") return "image/webp";
    if (lo == "image/bmp" || lo == "image/x-ms-bmp" || lo == "image/x-bmp") return "image/bmp";
    if (lo == "image/ppm" || lo == "image/pgm" || lo == "image/pnm" ||
        lo == "image/x-portable-pixmap" || lo == "image/x-portable-graymap" || lo == "image/x-portable-anymap") {
        return "image/ppm";
    }
    return {};
}

inline std::string sniff_image_media_type(const uint8_t* data, size_t len) {
    if (!data || len < 2) return {};
    static constexpr uint8_t kPngSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (len >= 8 && std::memcmp(data, kPngSig, 8) == 0) return "image/png";
    if (len >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF) return "image/jpeg";
    if (len >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0) return "image/webp";
    if (data[0] == 'B' && data[1] == 'M') return "image/bmp";
    if (data[0] == 'P' && (data[1] == '2' || data[1] == '3' || data[1] == '5' || data[1] == '6')) return "image/ppm";
    return {};
}

} // namespace vision_detail

// ============================================================================
// Unified Image Byte Decoder (Pure-C++ PPM/BMP/PNG + Windows WIC JPEG/WebP/...)
// ============================================================================
inline bool decode_image_bytes_rgb(
    const uint8_t* data, size_t len,
    DecodedImageRGB& out,
    std::string& err_out)
{
    out.width = 0;
    out.height = 0;
    out.rgb.clear();
    err_out.clear();

    if (!data || len < 4) {
        err_out = "Image byte buffer too small";
        return false;
    }
    if (len > kVisionMaxDecodedBytes) {
        err_out = "Image byte buffer exceeds max decoded size";
        return false;
    }

    auto fail_clear = [&]() -> bool {
        out.width = 0;
        out.height = 0;
        out.rgb.clear();
        return false;
    };

    // 1. Pure-C++ PPM/PGM
    if (data[0] == 'P' && (data[1] == '2' || data[1] == '3' || data[1] == '5' || data[1] == '6')) {
        if (vision_detail::decode_pnm_rgb(data, len, out, err_out)) return true;
        return fail_clear();
    }

    // 2. Pure-C++ BMP
    if (data[0] == 'B' && data[1] == 'M') {
        bool unsupported_variant = false;
        if (vision_detail::decode_bmp_rgb(data, len, out, unsupported_variant, err_out)) return true;
#ifdef _WIN32
        // Only fall through to WIC for unsupported BMP variants (e.g. RLE), NEVER on dimension bombs or corrupt headers!
        if (unsupported_variant) {
            std::string wic_err;
            if (vision_detail::decode_wic_rgb(data, len, out, wic_err)) {
                err_out.clear();
                return true;
            }
            err_out = wic_err;
        }
#endif
        return fail_clear();
    }

    // 3. Pure-C++ PNG (8-bit non-interlaced Gray/RGB/Palette/GrayA/RGBA, all 5 filters)
    static constexpr uint8_t kPngSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (len >= 8 && std::memcmp(data, kPngSig, 8) == 0) {
        bool unsupported_variant = false;
        if (vision_detail::decode_png_rgb_pure(data, len, out, unsupported_variant, err_out)) {
            return true;
        }
#ifdef _WIN32
        if (unsupported_variant) {
            std::string wic_err;
            if (vision_detail::decode_wic_rgb(data, len, out, wic_err)) {
                err_out.clear();
                return true;
            }
            err_out = wic_err;
        }
#endif
        return fail_clear();
    }

    // 4. JPEG / WebP via Windows WIC on _WIN32 (strictly allowlisted container formats)
#ifdef _WIN32
    if (vision_detail::decode_wic_rgb(data, len, out, err_out)) return true;
    return fail_clear();
#else
    err_out = "Unsupported image format on non-Windows host (supported pure-C++: PNG, BMP, PPM/PGM)";
    return fail_clear();
#endif
}

inline bool decode_image_base64_rgb(
    const ImageInput& img,
    DecodedImageRGB& out,
    std::string& err_out)
{
    out.width = 0;
    out.height = 0;
    out.rgb.clear();
    std::vector<uint8_t> raw_bytes;
    if (!base64_decode_strict(img.data_base64, raw_bytes, err_out)) {
        return false;
    }
    if (!img.media_type.empty()) {
        const std::string declared = vision_detail::normalize_image_media_type(img.media_type);
        if (declared.empty()) {
            err_out = "Unsupported declared media_type: '" + img.media_type + "'";
            return false;
        }
        const std::string sniffed = vision_detail::sniff_image_media_type(raw_bytes.data(), raw_bytes.size());
        if (sniffed.empty() || sniffed != declared) {
            err_out = "Declared media_type '" + img.media_type + "' does not match image magic bytes ('" +
                      (sniffed.empty() ? "unknown" : sniffed) + "')";
            return false;
        }
    }
    return decode_image_bytes_rgb(raw_bytes.data(), raw_bytes.size(), out, err_out);
}

// ============================================================================
// Smart Resize + Bilinear Interpolation + Normalize + Patchify
// ============================================================================
struct ImagePreprocessConfig {
    VisionArch arch                = VisionArch::UNKNOWN;
    int32_t    patch_size          = 14;
    int32_t    image_size          = 384;         // fixed target for MUSE_VISION; max dim fallback for PIXTRAL
    int32_t    spatial_merge_size  = 1;           // 2 for QWEN_VL, 1 for MUSE_VISION/PIXTRAL
    int32_t    temporal_patch_size = 1;           // 1 or 2 (Qwen-VL Conv3d temporal patch = 2 duplicates frame)
    int32_t    in_channels         = 3;
    int32_t    min_pixels          = 56 * 56;     // Qwen-VL smart resize floor
    int32_t    max_pixels          = 1280 * 28 * 28; // Qwen-VL smart resize ceiling (~1M px)
    int32_t    max_image_size      = 1024;        // Pixtral longest-edge ceiling
    float      mean[3]             = {0.5f, 0.5f, 0.5f};
    float      std[3]              = {0.5f, 0.5f, 0.5f};
};

inline bool compute_smart_resize_dims(
    int32_t src_h, int32_t src_w,
    const ImagePreprocessConfig& cfg,
    int32_t& out_h, int32_t& out_w,
    std::string& err_out)
{
    err_out.clear();
    if (!vision_detail::validate_image_dims(src_w, src_h, err_out)) return false;
    if (cfg.patch_size <= 0) {
        err_out = "Invalid patch_size <= 0";
        return false;
    }

    if (cfg.max_image_size > kVisionMaxImageDim) {
        err_out = "max_image_size exceeds limit " + std::to_string(kVisionMaxImageDim);
        return false;
    }

    if (cfg.arch == VisionArch::MUSE_VISION) {
        const int32_t sz = (cfg.image_size > 0) ? cfg.image_size : 384;
        if (!vision_detail::validate_image_dims(sz, sz, err_out)) return false;
        if ((sz % cfg.patch_size) != 0) {
            err_out = "MUSE_VISION image_size must be divisible by patch_size";
            return false;
        }
        out_h = sz;
        out_w = sz;
        return true;
    }

    if (cfg.arch == VisionArch::PIXTRAL) {
        const int32_t merge = std::max<int32_t>(1, cfg.spatial_merge_size);
        const int32_t p = cfg.patch_size * merge;
        const int32_t max_edge = (cfg.max_image_size > 0)
            ? cfg.max_image_size
            : ((cfg.image_size > 0) ? cfg.image_size : 1024);
        if (max_edge > kVisionMaxImageDim) {
            err_out = "PIXTRAL max_image_size exceeds limit " + std::to_string(kVisionMaxImageDim);
            return false;
        }
        double ratio = std::max(static_cast<double>(src_h) / max_edge,
                                static_cast<double>(src_w) / max_edge);
        int32_t h = src_h;
        int32_t w = src_w;
        if (ratio > 1.0) {
            h = std::max<int32_t>(p, static_cast<int32_t>(std::floor(static_cast<double>(src_h) / ratio)));
            w = std::max<int32_t>(p, static_cast<int32_t>(std::floor(static_cast<double>(src_w) / ratio)));
        }
        // Round to positive multiple of patch_size * spatial_merge_size (clamped <= max_edge aligned down)
        const int32_t max_aligned = std::max<int32_t>(p, (max_edge / p) * p);
        h = std::clamp<int32_t>(static_cast<int32_t>(std::lround(static_cast<double>(h) / p)) * p, p, max_aligned);
        w = std::clamp<int32_t>(static_cast<int32_t>(std::lround(static_cast<double>(w) / p)) * p, p, max_aligned);
        if (!vision_detail::validate_image_dims(w, h, err_out)) return false;
        out_h = h;
        out_w = w;
        return true;
    }

    if (cfg.arch == VisionArch::QWEN_VL) {
        const int32_t merge  = std::max<int32_t>(1, cfg.spatial_merge_size);
        const int32_t factor = cfg.patch_size * merge; // typically 14*2 = 28 (or 16*2 = 32)
        const double aspect  = static_cast<double>(std::max(src_h, src_w)) /
                               static_cast<double>(std::min(src_h, src_w));
        if (aspect > 200.0) {
            err_out = "QWEN_VL image aspect ratio exceeds 200:1 limit";
            return false;
        }
        const int64_t min_px = std::max<int64_t>(static_cast<int64_t>(factor) * factor, cfg.min_pixels);
        const int64_t max_px = std::max<int64_t>(min_px, cfg.max_pixels);

        int64_t h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::llround(static_cast<double>(src_h) / factor)) * factor);
        int64_t w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::llround(static_cast<double>(src_w) / factor)) * factor);

        if (h_bar * w_bar > max_px) {
            const double beta = std::sqrt((static_cast<double>(src_h) * src_w) / static_cast<double>(max_px));
            h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(static_cast<double>(src_h) / beta / factor)) * factor);
            w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(static_cast<double>(src_w) / beta / factor)) * factor);
        } else if (h_bar * w_bar < min_px) {
            const double beta = std::sqrt(static_cast<double>(min_px) / (static_cast<double>(src_h) * src_w));
            h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::ceil(static_cast<double>(src_h) * beta / factor)) * factor);
            w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::ceil(static_cast<double>(src_w) * beta / factor)) * factor);
        }
        if (!vision_detail::validate_image_dims(w_bar, h_bar, err_out)) return false;
        out_h = static_cast<int32_t>(h_bar);
        out_w = static_cast<int32_t>(w_bar);
        return true;
    }

    err_out = "Unknown VisionArch in compute_smart_resize_dims";
    return false;
}

// Align-corners-false bilinear resize (PyTorch `F.interpolate(..., mode='bilinear', align_corners=False)`)
inline void resize_rgb_bilinear(
    const uint8_t* src_rgb, int32_t src_h, int32_t src_w,
    float* dst_rgb_f32, int32_t dst_h, int32_t dst_w)
{
    if (src_h == dst_h && src_w == dst_w) {
        const size_t n = static_cast<size_t>(src_h) * static_cast<size_t>(src_w) * 3;
        for (size_t i = 0; i < n; ++i) dst_rgb_f32[i] = static_cast<float>(src_rgb[i]);
        return;
    }
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);

    for (int32_t dy = 0; dy < dst_h; ++dy) {
        float sy = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
        sy = std::clamp(sy, 0.0f, static_cast<float>(src_h - 1));
        const int32_t y0 = static_cast<int32_t>(std::floor(sy));
        const int32_t y1 = std::min(y0 + 1, src_h - 1);
        const float wy1 = sy - static_cast<float>(y0);
        const float wy0 = 1.0f - wy1;

        const uint8_t* r0 = src_rgb + static_cast<size_t>(y0) * static_cast<size_t>(src_w) * 3;
        const uint8_t* r1 = src_rgb + static_cast<size_t>(y1) * static_cast<size_t>(src_w) * 3;
        float* drow = dst_rgb_f32 + static_cast<size_t>(dy) * static_cast<size_t>(dst_w) * 3;

        for (int32_t dx = 0; dx < dst_w; ++dx) {
            float sx = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
            sx = std::clamp(sx, 0.0f, static_cast<float>(src_w - 1));
            const int32_t x0 = static_cast<int32_t>(std::floor(sx));
            const int32_t x1 = std::min(x0 + 1, src_w - 1);
            const float wx1 = sx - static_cast<float>(x0);
            const float wx0 = 1.0f - wx1;

            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx1;
            const float w10 = wy1 * wx0;
            const float w11 = wy1 * wx1;

            for (int c = 0; c < 3; ++c) {
                const float v = w00 * static_cast<float>(r0[x0 * 3 + c]) +
                                w01 * static_cast<float>(r0[x1 * 3 + c]) +
                                w10 * static_cast<float>(r1[x0 * 3 + c]) +
                                w11 * static_cast<float>(r1[x1 * 3 + c]);
                drow[dx * 3 + c] = v;
            }
        }
    }
}

struct PreprocessedImage {
    int32_t orig_h         = 0;
    int32_t orig_w         = 0;
    int32_t resized_h      = 0;
    int32_t resized_w      = 0;
    int32_t grid_t         = 1;
    int32_t grid_h         = 0;
    int32_t grid_w         = 0;
    int32_t num_patches    = 0; // grid_h * grid_w
    int32_t num_vis_tokens = 0; // (grid_h / merge) * (grid_w / merge)
    int32_t patch_dim      = 0; // in_channels * temporal_patch_size * patch_size * patch_size
    std::vector<uint16_t> patches_bf16; // [num_patches * patch_dim]
    std::vector<int32_t>  pos_hw;       // [num_patches * 2] (row, col) per patch
};

inline bool preprocess_decoded_rgb(
    const DecodedImageRGB& img,
    const ImagePreprocessConfig& cfg,
    PreprocessedImage& out,
    std::string& err_out)
{
    err_out.clear();
    if (img.width <= 0 || img.height <= 0 ||
        img.rgb.size() != static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3) {
        err_out = "Invalid DecodedImageRGB buffer";
        return false;
    }
    if (cfg.in_channels != 3) {
        err_out = "Only in_channels=3 RGB is supported";
        return false;
    }
    for (int c = 0; c < 3; ++c) {
        if (!(cfg.std[c] > 0.0f) || !std::isfinite(cfg.std[c]) || !std::isfinite(cfg.mean[c])) {
            err_out = "Invalid normalization mean/std";
            return false;
        }
    }

    int32_t dst_h = 0, dst_w = 0;
    if (!compute_smart_resize_dims(img.height, img.width, cfg, dst_h, dst_w, err_out)) {
        return false;
    }

    std::vector<float> resized(static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w) * 3);
    resize_rgb_bilinear(img.rgb.data(), img.height, img.width, resized.data(), dst_h, dst_w);

    const float inv255 = 1.0f / 255.0f;
    const float inv_std[3] = {1.0f / cfg.std[0], 1.0f / cfg.std[1], 1.0f / cfg.std[2]};

    const int32_t p     = cfg.patch_size;
    const int32_t t_pat = std::max<int32_t>(1, cfg.temporal_patch_size);
    const int32_t gh    = dst_h / p;
    const int32_t gw    = dst_w / p;
    const int32_t merge = std::max<int32_t>(1, cfg.spatial_merge_size);
    if ((gh % merge) != 0 || (gw % merge) != 0) {
        err_out = "Resized patch grid not divisible by spatial_merge_size";
        return false;
    }

    const int32_t n_patches = gh * gw;
    const int32_t patch_dim = cfg.in_channels * t_pat * p * p;

    out.orig_h         = img.height;
    out.orig_w         = img.width;
    out.resized_h      = dst_h;
    out.resized_w      = dst_w;
    out.grid_t         = 1;
    out.grid_h         = gh;
    out.grid_w         = gw;
    out.num_patches    = n_patches;
    out.num_vis_tokens = (gh / merge) * (gw / merge);
    out.patch_dim      = patch_dim;
    out.patches_bf16.resize(static_cast<size_t>(n_patches) * static_cast<size_t>(patch_dim));
    out.pos_hw.resize(static_cast<size_t>(n_patches) * 2);

    auto write_patch = [&](int32_t patch_idx, int32_t py, int32_t px) {
        out.pos_hw[static_cast<size_t>(patch_idx) * 2 + 0] = py;
        out.pos_hw[static_cast<size_t>(patch_idx) * 2 + 1] = px;
        uint16_t* dst = out.patches_bf16.data() + static_cast<size_t>(patch_idx) * static_cast<size_t>(patch_dim);
        size_t k = 0;
        // Layout: [C, T_patch, P_h, P_w] matching Conv2d[H, C, P, P] (t_pat=1) & Conv3d[H, C, 2, P, P] (t_pat=2)
        for (int c = 0; c < 3; ++c) {
            const float m = cfg.mean[c];
            const float is = inv_std[c];
            for (int t = 0; t < t_pat; ++t) {
                for (int dy = 0; dy < p; ++dy) {
                    const int32_t y = py * p + dy;
                    const float* rptr = resized.data() + (static_cast<size_t>(y) * dst_w + px * p) * 3;
                    for (int dx = 0; dx < p; ++dx) {
                        const float norm_v = (rptr[dx * 3 + c] * inv255 - m) * is;
                        dst[k++] = float_to_bf16_bits(norm_v);
                    }
                }
            }
        }
    };

    if (merge > 1) {
        // Qwen-VL spatial-merge block order: (bh, bw, mh, mw) so every merge*merge contiguous tokens merge directly!
        int32_t idx = 0;
        for (int32_t bh = 0; bh < gh / merge; ++bh) {
            for (int32_t bw = 0; bw < gw / merge; ++bw) {
                for (int32_t mh = 0; mh < merge; ++mh) {
                    for (int32_t mw = 0; mw < merge; ++mw) {
                        write_patch(idx++, bh * merge + mh, bw * merge + mw);
                    }
                }
            }
        }
    } else {
        int32_t idx = 0;
        for (int32_t py = 0; py < gh; ++py) {
            for (int32_t px = 0; px < gw; ++px) {
                write_patch(idx++, py, px);
            }
        }
    }
    return true;
}

struct PreprocessedBatch {
    int32_t num_images       = 0;
    int32_t total_patches    = 0;
    int32_t total_vis_tokens = 0;
    int32_t patch_dim        = 0;
    std::vector<uint16_t> patches_bf16;     // [total_patches * patch_dim]
    std::vector<int32_t>  pos_hw;           // [total_patches * 2]
    std::vector<int32_t>  cu_seqlens;       // [num_images + 1]
    std::vector<int32_t>  grid_thw;         // [num_images * 3] (T, H, W)
    std::vector<int32_t>  tokens_per_image; // [num_images]
};

inline bool preprocess_image_inputs_batch(
    const std::vector<ImageInput>& images,
    const ImagePreprocessConfig& cfg,
    PreprocessedBatch& out,
    std::string& err_out,
    int32_t max_images = kVisionMaxImagesPerRequest)
{
    out = PreprocessedBatch{};
    err_out.clear();

    if (images.empty()) {
        err_out = "Image batch is empty";
        return false;
    }
    if (static_cast<int32_t>(images.size()) > max_images) {
        err_out = "Too many images in request (" + std::to_string(images.size()) +
                  " > max " + std::to_string(max_images) + ")";
        return false;
    }

    out.num_images = static_cast<int32_t>(images.size());
    out.cu_seqlens.push_back(0);
    out.grid_thw.reserve(images.size() * 3);
    out.tokens_per_image.reserve(images.size());

    int64_t  total_patches_64  = 0;
    int64_t  total_vis_64      = 0;
    uint64_t total_patch_bytes = 0;

    for (size_t i = 0; i < images.size(); ++i) {
        DecodedImageRGB decoded;
        std::string sub_err;
        if (!decode_image_base64_rgb(images[i], decoded, sub_err)) {
            out = PreprocessedBatch{};
            err_out = "Image[" + std::to_string(i) + "] decode failed: " + sub_err;
            return false;
        }
        PreprocessedImage prep;
        if (!preprocess_decoded_rgb(decoded, cfg, prep, sub_err)) {
            out = PreprocessedBatch{};
            err_out = "Image[" + std::to_string(i) + "] preprocess failed: " + sub_err;
            return false;
        }
        if (prep.num_patches <= 0 || prep.num_vis_tokens <= 0 || prep.patch_dim <= 0) {
            out = PreprocessedBatch{};
            err_out = "Image[" + std::to_string(i) + "] produced invalid patch dimensions";
            return false;
        }
        if (i == 0) {
            out.patch_dim = prep.patch_dim;
        } else if (prep.patch_dim != out.patch_dim) {
            out = PreprocessedBatch{};
            err_out = "Image[" + std::to_string(i) + "] patch_dim mismatch across batch";
            return false;
        }
        if (static_cast<int64_t>(prep.num_patches) > kVisionMaxBatchPatches - total_patches_64) {
            out = PreprocessedBatch{};
            err_out = "Batch total patches exceeds limit (" + std::to_string(kVisionMaxBatchPatches) + ")";
            return false;
        }
        const uint64_t img_patch_bytes = static_cast<uint64_t>(prep.patches_bf16.size()) * sizeof(uint16_t);
        if (img_patch_bytes > kVisionMaxBatchPatchBytes - total_patch_bytes) {
            out = PreprocessedBatch{};
            err_out = "Batch BF16 patch buffer exceeds limit (" + std::to_string(kVisionMaxBatchPatchBytes) + " bytes)";
            return false;
        }
        if (static_cast<int64_t>(prep.num_vis_tokens) >
            static_cast<int64_t>((std::numeric_limits<int32_t>::max)()) - total_vis_64) {
            out = PreprocessedBatch{};
            err_out = "Batch total visual token count overflow";
            return false;
        }
        total_patches_64  += static_cast<int64_t>(prep.num_patches);
        total_vis_64      += static_cast<int64_t>(prep.num_vis_tokens);
        total_patch_bytes += img_patch_bytes;

        out.patches_bf16.insert(out.patches_bf16.end(), prep.patches_bf16.begin(), prep.patches_bf16.end());
        out.pos_hw.insert(out.pos_hw.end(), prep.pos_hw.begin(), prep.pos_hw.end());
        out.total_patches    = static_cast<int32_t>(total_patches_64);
        out.total_vis_tokens = static_cast<int32_t>(total_vis_64);
        out.cu_seqlens.push_back(out.total_patches);
        out.grid_thw.push_back(prep.grid_t);
        out.grid_thw.push_back(prep.grid_h);
        out.grid_thw.push_back(prep.grid_w);
        out.tokens_per_image.push_back(prep.num_vis_tokens);
    }
    return true;
}

} // namespace optc
