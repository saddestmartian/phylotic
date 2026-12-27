// Track D4 — Blackwell sm_120a Vision Encoder + Image Preprocessor Verification Suite
// Tests:
//   1. Pure-C++20 Image Preprocessor: Base64, PPM/PGM, BMP, PNG (all 5 filters), Windows WIC JPEG,
//      smart-resize (muse_vision / pixtral / qwen_vl), and DoS/bomb rejections.
//   2. End-to-End GPU parity for ALL 3 ViT architectures (`muse_vision`, `pixtral`, `qwen_vl`)
//      loaded from real `JANEv001` containers via `create_cuda_vision_encoder(...)` vs CPU FP32 ref:
//        - cos > 0.999, 0 NaN/Inf
//        - Multi-image variable-resolution `cu_seqlens` block-diagonal isolation (0-bit solo vs batch)
//        - 0-bit deterministic replay (5x)
//        - Fail-closed `text_hidden_size` mismatch check
//   3. Direct `MAX_D=256` (head_dim=192) Flash-style varlen attention parity + PTXAS/SASS audit.

#include "optc/vision_encoder.hpp"
#include "optc/container.hpp"
#include "vision_vit_ops.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace optc;

static int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                                 \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " — " << (msg) << "\n";  \
            ++g_failures;                                                                     \
        }                                                                                     \
    } while (0)

// ============================================================================
// Synthetic Image Generators (PPM, BMP, PNG with filters, WIC JPEG on Windows)
// ============================================================================
static std::vector<uint8_t> make_pattern_rgb(int32_t w, int32_t h, uint32_t seed) {
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            const size_t i = (static_cast<size_t>(y) * w + x) * 3;
            rgb[i + 0] = static_cast<uint8_t>((x * 7 + y * 3 + seed * 19) & 0xFF);
            rgb[i + 1] = static_cast<uint8_t>((x * 5 + y * 11 + seed * 31) & 0xFF);
            rgb[i + 2] = static_cast<uint8_t>((x * 13 + y * 2 + seed * 47) & 0xFF);
        }
    }
    return rgb;
}

static std::vector<uint8_t> encode_ppm_p6(const uint8_t* rgb, int32_t w, int32_t h) {
    std::string hdr = "P6\n# synthetic test\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    std::vector<uint8_t> out(hdr.begin(), hdr.end());
    out.insert(out.end(), rgb, rgb + static_cast<size_t>(w) * h * 3);
    return out;
}

static std::vector<uint8_t> encode_bmp_24(const uint8_t* rgb, int32_t w, int32_t h, bool top_down = false) {
    const uint32_t row_bytes = ((static_cast<uint32_t>(w) * 3u + 3u) / 4u) * 4u;
    const uint32_t img_bytes = row_bytes * static_cast<uint32_t>(h);
    const uint32_t file_size = 54u + img_bytes;
    std::vector<uint8_t> out(file_size, 0);
    auto put16 = [&](size_t off, uint16_t v) { out[off] = v & 0xFF; out[off + 1] = (v >> 8) & 0xFF; };
    auto put32 = [&](size_t off, uint32_t v) {
        out[off] = v & 0xFF; out[off + 1] = (v >> 8) & 0xFF;
        out[off + 2] = (v >> 16) & 0xFF; out[off + 3] = (v >> 24) & 0xFF;
    };
    out[0] = 'B'; out[1] = 'M';
    put32(2, file_size);
    put32(10, 54);
    put32(14, 40);
    put32(18, static_cast<uint32_t>(w));
    put32(22, static_cast<uint32_t>(top_down ? -h : h));
    put16(26, 1);
    put16(28, 24);
    put32(34, img_bytes);
    for (int32_t y = 0; y < h; ++y) {
        const int32_t dst_y = top_down ? y : (h - 1 - y);
        uint8_t* row = out.data() + 54 + static_cast<size_t>(dst_y) * row_bytes;
        for (int32_t x = 0; x < w; ++x) {
            const size_t si = (static_cast<size_t>(y) * w + x) * 3;
            row[x * 3 + 0] = rgb[si + 2];
            row[x * 3 + 1] = rgb[si + 1];
            row[x * 3 + 2] = rgb[si + 0];
        }
    }
    return out;
}

static uint32_t crc32_png(const uint8_t* data, size_t len) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c ^= data[i];
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
    }
    return ~c;
}

static uint32_t adler32_zlib(const uint8_t* data, size_t len) {
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < len; ++i) {
        a = (a + data[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

// Encodes valid 8-bit RGB PNG cycling across all 5 PNG scanline filters (None/Sub/Up/Avg/Paeth)
static std::vector<uint8_t> encode_png_rgb_all_filters(const uint8_t* rgb, int32_t w, int32_t h) {
    const size_t stride = static_cast<size_t>(w) * 3;
    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(h) * (1 + stride));

    for (int32_t y = 0; y < h; ++y) {
        const uint8_t ftype = static_cast<uint8_t>(y % 5); // exercises all 5 filters!
        raw.push_back(ftype);
        const uint8_t* cur  = rgb + static_cast<size_t>(y) * stride;
        const uint8_t* prev = (y > 0) ? (rgb + static_cast<size_t>(y - 1) * stride) : nullptr;
        for (size_t x = 0; x < stride; ++x) {
            const uint8_t left   = (x >= 3) ? cur[x - 3] : 0;
            const uint8_t up     = prev ? prev[x] : 0;
            const uint8_t upleft = (prev && x >= 3) ? prev[x - 3] : 0;
            uint8_t pred = 0;
            switch (ftype) {
                case 0: pred = 0; break;
                case 1: pred = left; break;
                case 2: pred = up; break;
                case 3: pred = static_cast<uint8_t>((static_cast<int>(left) + static_cast<int>(up)) >> 1); break;
                case 4: pred = vision_detail::png_paeth_predictor(left, up, upleft); break;
            }
            raw.push_back(static_cast<uint8_t>(cur[x] - pred));
        }
    }

    // Wrap raw in zlib stored blocks (max 65535 B per block)
    std::vector<uint8_t> zstream;
    zstream.push_back(0x78);
    zstream.push_back(0x01);
    size_t pos = 0;
    while (pos < raw.size() || pos == 0) {
        const size_t chunk = std::min<size_t>(65535, raw.size() - pos);
        const bool last = (pos + chunk >= raw.size());
        zstream.push_back(last ? 0x01 : 0x00);
        const uint16_t len16 = static_cast<uint16_t>(chunk);
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);
        zstream.push_back(len16 & 0xFF);
        zstream.push_back((len16 >> 8) & 0xFF);
        zstream.push_back(nlen16 & 0xFF);
        zstream.push_back((nlen16 >> 8) & 0xFF);
        zstream.insert(zstream.end(), raw.begin() + pos, raw.begin() + pos + chunk);
        pos += chunk;
        if (last) break;
    }
    const uint32_t adl = adler32_zlib(raw.data(), raw.size());
    zstream.push_back((adl >> 24) & 0xFF);
    zstream.push_back((adl >> 16) & 0xFF);
    zstream.push_back((adl >> 8) & 0xFF);
    zstream.push_back(adl & 0xFF);

    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    auto append_chunk = [&](const char type[4], const uint8_t* payload, size_t plen) {
        const uint32_t l = static_cast<uint32_t>(plen);
        png.push_back((l >> 24) & 0xFF); png.push_back((l >> 16) & 0xFF);
        png.push_back((l >> 8) & 0xFF);  png.push_back(l & 0xFF);
        const size_t crc_start = png.size();
        png.insert(png.end(), type, type + 4);
        if (plen > 0) png.insert(png.end(), payload, payload + plen);
        const uint32_t crc = crc32_png(png.data() + crc_start, 4 + plen);
        png.push_back((crc >> 24) & 0xFF); png.push_back((crc >> 16) & 0xFF);
        png.push_back((crc >> 8) & 0xFF);  png.push_back(crc & 0xFF);
    };

    uint8_t ihdr[13] = {};
    ihdr[0] = (w >> 24) & 0xFF; ihdr[1] = (w >> 16) & 0xFF; ihdr[2] = (w >> 8) & 0xFF; ihdr[3] = w & 0xFF;
    ihdr[4] = (h >> 24) & 0xFF; ihdr[5] = (h >> 16) & 0xFF; ihdr[6] = (h >> 8) & 0xFF; ihdr[7] = h & 0xFF;
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // RGB
    append_chunk("IHDR", ihdr, 13);
    append_chunk("IDAT", zstream.data(), zstream.size());
    append_chunk("IEND", nullptr, 0);
    return png;
}

#ifdef _WIN32
// Uses Windows WIC encoder to produce a real JPEG bitstream in memory for WIC decode testing!
static bool encode_wic_jpeg_or_png(const uint8_t* rgb, int32_t w, int32_t h, const GUID& fmt_guid,
                                   std::vector<uint8_t>& out) {
    out.clear();
    vision_detail::ComInitGuard com;
    if (!com.ok) return false;
    vision_detail::ComPtrGuard<IWICImagingFactory> factory;
    if (FAILED(::CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_IWICImagingFactory, reinterpret_cast<void**>(factory.put()))))
        return false;
    vision_detail::ComPtrGuard<IStream> mem_stream;
    if (FAILED(::CreateStreamOnHGlobal(nullptr, TRUE, mem_stream.put()))) return false;
    vision_detail::ComPtrGuard<IWICBitmapEncoder> enc;
    if (FAILED(factory->CreateEncoder(fmt_guid, nullptr, enc.put()))) return false;
    if (FAILED(enc->Initialize(mem_stream.get(), WICBitmapEncoderNoCache))) return false;
    vision_detail::ComPtrGuard<IWICBitmapFrameEncode> frame;
    if (FAILED(enc->CreateNewFrame(frame.put(), nullptr))) return false;
    if (FAILED(frame->Initialize(nullptr))) return false;
    if (FAILED(frame->SetSize(static_cast<UINT>(w), static_cast<UINT>(h)))) return false;
    WICPixelFormatGUID pf = GUID_WICPixelFormat24bppBGR;
    if (FAILED(frame->SetPixelFormat(&pf))) return false;

    std::vector<uint8_t> bgr(static_cast<size_t>(w) * h * 3);
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        bgr[i * 3 + 0] = rgb[i * 3 + 2];
        bgr[i * 3 + 1] = rgb[i * 3 + 1];
        bgr[i * 3 + 2] = rgb[i * 3 + 0];
    }
    if (FAILED(frame->WritePixels(static_cast<UINT>(h), static_cast<UINT>(w * 3),
                                  static_cast<UINT>(bgr.size()), bgr.data())))
        return false;
    if (FAILED(frame->Commit())) return false;
    if (FAILED(enc->Commit())) return false;

    HGLOBAL hg = nullptr;
    if (FAILED(::GetHGlobalFromStream(mem_stream.get(), &hg)) || !hg) return false;
    const SIZE_T sz = ::GlobalSize(hg);
    const void* ptr = ::GlobalLock(hg);
    if (!ptr || sz == 0) return false;
    out.assign(static_cast<const uint8_t*>(ptr), static_cast<const uint8_t*>(ptr) + sz);
    ::GlobalUnlock(hg);
    return true;
}
#endif

// ============================================================================
// Suite 1: Pure-C++20 Image Preprocessor & Security Tests
// ============================================================================
static void test_image_preprocessor() {
    std::cout << "[Suite 1] Pure-C++20 Image Preprocessor & DoS Guards...\n";
    std::string err;

    // 1a. Strict Base64
    {
        const std::vector<uint8_t> orig = {0, 1, 2, 127, 128, 254, 255, 42};
        const std::string b64 = base64_encode(orig.data(), orig.size());
        std::vector<uint8_t> dec;
        CHECK_TRUE(base64_decode_strict(b64, dec, err) && dec == orig, "Base64 round-trip failed: " + err);
        CHECK_TRUE(!base64_decode_strict("abc!def=", dec, err), "Base64 must reject invalid char '!'");
        CHECK_TRUE(!base64_decode_strict("abc", dec, err), "Base64 must reject non-multiple-of-4");
        CHECK_TRUE(!base64_decode_strict("", dec, err), "Base64 must reject empty input");
        CHECK_TRUE(!base64_decode_strict("AA=A", dec, err), "Base64 must reject misplaced '='");
        // Oversize cap check (use small explicit cap to test fast without allocating 32 MiB)
        CHECK_TRUE(!base64_decode_strict(b64, dec, err, 4, 4), "Base64 must reject > max_encoded_bytes");
    }

    // 1b. PPM, BMP (bottom-up & top-down), PNG (all 5 scanline filters)
    const int32_t W = 23, H = 19;
    const auto rgb = make_pattern_rgb(W, H, 7);
    {
        DecodedImageRGB dec;
        auto ppm = encode_ppm_p6(rgb.data(), W, H);
        CHECK_TRUE(decode_image_bytes_rgb(ppm.data(), ppm.size(), dec, err), "PPM decode failed: " + err);
        CHECK_TRUE(dec.width == W && dec.height == H && dec.rgb == rgb, "PPM pixel mismatch");

        auto bmp_bu = encode_bmp_24(rgb.data(), W, H, false);
        CHECK_TRUE(decode_image_bytes_rgb(bmp_bu.data(), bmp_bu.size(), dec, err), "BMP bottom-up failed: " + err);
        CHECK_TRUE(dec.width == W && dec.height == H && dec.rgb == rgb, "BMP bottom-up pixel mismatch");

        auto bmp_td = encode_bmp_24(rgb.data(), W, H, true);
        CHECK_TRUE(decode_image_bytes_rgb(bmp_td.data(), bmp_td.size(), dec, err), "BMP top-down failed: " + err);
        CHECK_TRUE(dec.width == W && dec.height == H && dec.rgb == rgb, "BMP top-down pixel mismatch");

        auto png = encode_png_rgb_all_filters(rgb.data(), W, H);
        CHECK_TRUE(decode_image_bytes_rgb(png.data(), png.size(), dec, err), "Pure-C++ PNG decode failed: " + err);
        CHECK_TRUE(dec.width == W && dec.height == H && dec.rgb == rgb, "Pure-C++ PNG pixel mismatch");
    }

    // 1c. Windows WIC real JPEG & compressed dynamic-Huffman PNG round-trip
#ifdef _WIN32
    {
        std::vector<uint8_t> jpeg_bytes;
        CHECK_TRUE(encode_wic_jpeg_or_png(rgb.data(), W, H, GUID_ContainerFormatJpeg, jpeg_bytes),
                   "WIC JPEG encode failed");
        ImageInput inp;
        inp.media_type  = "image/jpeg";
        inp.data_base64 = base64_encode(jpeg_bytes.data(), jpeg_bytes.size());
        DecodedImageRGB dec;
        CHECK_TRUE(decode_image_base64_rgb(inp, dec, err), "WIC JPEG decode failed: " + err);
        CHECK_TRUE(dec.width == W && dec.height == H, "WIC JPEG dims mismatch");

        // Also encode a compressed PNG via WIC (uses dynamic/fixed Huffman!) and decode via our pure-C++ PNG decoder!
        std::vector<uint8_t> wic_png;
        CHECK_TRUE(encode_wic_jpeg_or_png(rgb.data(), W, H, GUID_ContainerFormatPng, wic_png),
                   "WIC PNG encode failed");
        DecodedImageRGB dec_png;
        bool unsup = false;
        CHECK_TRUE(vision_detail::decode_png_rgb_pure(wic_png.data(), wic_png.size(), dec_png, unsup, err),
                   "Pure-C++ PNG inflate failed on WIC-compressed PNG: " + err);
        CHECK_TRUE(dec_png.width == W && dec_png.height == H && dec_png.rgb == rgb,
                   "Pure-C++ PNG pixel mismatch on WIC-compressed PNG");
    }
#endif

    // 1d. Decompression-bomb & DoS rejections
    {
        // Forged 9000x9000 BMP header (must fail BEFORE allocation)
        auto bomb_bmp = encode_bmp_24(rgb.data(), 4, 4, false);
        const uint32_t big_dim = 9000;
        std::memcpy(bomb_bmp.data() + 18, &big_dim, 4);
        std::memcpy(bomb_bmp.data() + 22, &big_dim, 4);
        DecodedImageRGB dec;
        CHECK_TRUE(!decode_image_bytes_rgb(bomb_bmp.data(), bomb_bmp.size(), dec, err),
                   "9000x9000 BMP bomb must be rejected");

        // Forged 9000x9000 PNG IHDR
        auto bomb_png = encode_png_rgb_all_filters(rgb.data(), 4, 4);
        bomb_png[16] = (big_dim >> 24) & 0xFF; bomb_png[17] = (big_dim >> 16) & 0xFF;
        bomb_png[18] = (big_dim >> 8) & 0xFF;  bomb_png[19] = big_dim & 0xFF;
        bomb_png[20] = (big_dim >> 24) & 0xFF; bomb_png[21] = (big_dim >> 16) & 0xFF;
        bomb_png[22] = (big_dim >> 8) & 0xFF;  bomb_png[23] = big_dim & 0xFF;
        CHECK_TRUE(!decode_image_bytes_rgb(bomb_png.data(), bomb_png.size(), dec, err),
                   "9000x9000 PNG bomb must be rejected");

        // 1d-2. PNG bad Adler-32 trailer rejected & out.width/height reset to 0
        {
            auto bad_adl = encode_png_rgb_all_filters(rgb.data(), 8, 8);
            // IEND chunk is 12 bytes at end; IDAT CRC is 4 bytes before IEND; Adler-32 is 4 bytes before IDAT CRC
            bad_adl[bad_adl.size() - 12 - 4 - 1] ^= 0xFF;
            DecodedImageRGB d_adl;
            d_adl.width = 99;
            d_adl.height = 99;
            CHECK_TRUE(!decode_image_bytes_rgb(bad_adl.data(), bad_adl.size(), d_adl, err),
                       "PNG with corrupt Adler-32 must be rejected");
            CHECK_TRUE(d_adl.width == 0 && d_adl.height == 0 && d_adl.rgb.empty(),
                       "Failed decode must reset out.width/height to 0");
        }

        // 1d-3. PNG header-claim bomb (8192x8192 with tiny truncated zlib) rejected without 256 MiB OOM
        {
            auto tiny_png = encode_png_rgb_all_filters(rgb.data(), 4, 4);
            const uint32_t dim8k = 8192;
            tiny_png[16] = (dim8k >> 24) & 0xFF; tiny_png[17] = (dim8k >> 16) & 0xFF;
            tiny_png[18] = (dim8k >> 8) & 0xFF;  tiny_png[19] = dim8k & 0xFF;
            tiny_png[20] = (dim8k >> 24) & 0xFF; tiny_png[21] = (dim8k >> 16) & 0xFF;
            tiny_png[22] = (dim8k >> 8) & 0xFF;  tiny_png[23] = dim8k & 0xFF;
            DecodedImageRGB d_bomb;
            CHECK_TRUE(!decode_image_bytes_rgb(tiny_png.data(), tiny_png.size(), d_bomb, err),
                       "8192x8192 PNG with tiny zlib must be rejected cleanly");
            CHECK_TRUE(d_bomb.width == 0 && d_bomb.height == 0 && d_bomb.rgb.empty(),
                       "8192x8192 PNG bomb must not leave dims set");
        }

        // 1d-4. PNM P6 & P3 truncation bomb (8192x8192 with tiny payload) rejected BEFORE resize
        {
            const std::string p6_bomb = "P6\n8192 8192\n255\nABC";
            DecodedImageRGB d_p6;
            CHECK_TRUE(!decode_image_bytes_rgb(reinterpret_cast<const uint8_t*>(p6_bomb.data()), p6_bomb.size(), d_p6, err),
                       "8192x8192 truncated P6 bomb must be rejected before allocation");
            CHECK_TRUE(d_p6.width == 0 && d_p6.height == 0, "P6 bomb must reset dims");

            const std::string p3_bomb = "P3\n8192 8192\n255\n0 0 0\n";
            DecodedImageRGB d_p3;
            CHECK_TRUE(!decode_image_bytes_rgb(reinterpret_cast<const uint8_t*>(p3_bomb.data()), p3_bomb.size(), d_p3, err),
                       "8192x8192 truncated P3 bomb must be rejected before allocation");
            CHECK_TRUE(d_p3.width == 0 && d_p3.height == 0, "P3 bomb must reset dims");
        }

        // 1d-5. Declared media_type vs sniffed magic mismatch rejected
        {
            auto png_ok = encode_png_rgb_all_filters(rgb.data(), 8, 8);
            ImageInput mismatch_inp;
            mismatch_inp.media_type  = "image/jpeg";
            mismatch_inp.data_base64 = base64_encode(png_ok.data(), png_ok.size());
            DecodedImageRGB d_mm;
            CHECK_TRUE(!decode_image_base64_rgb(mismatch_inp, d_mm, err),
                       "PNG bytes declared as image/jpeg must be rejected");

            ImageInput match_inp;
            match_inp.media_type  = "image/png";
            match_inp.data_base64 = base64_encode(png_ok.data(), png_ok.size());
            CHECK_TRUE(decode_image_base64_rgb(match_inp, d_mm, err),
                       "PNG bytes declared as image/png must succeed: " + err);
        }

        // 1d-6. Truncated BMP BI_BITFIELDS mask table rejected
        {
            std::vector<uint8_t> bf_bmp(54 + 4, 0);
            bf_bmp[0] = 'B'; bf_bmp[1] = 'M';
            uint32_t pix_off = 54, dib_sz = 40, w1 = 1, h1 = 1, comp = 3;
            uint16_t planes = 1, bpp = 32;
            std::memcpy(bf_bmp.data() + 10, &pix_off, 4);
            std::memcpy(bf_bmp.data() + 14, &dib_sz, 4);
            std::memcpy(bf_bmp.data() + 18, &w1, 4);
            std::memcpy(bf_bmp.data() + 22, &h1, 4);
            std::memcpy(bf_bmp.data() + 26, &planes, 2);
            std::memcpy(bf_bmp.data() + 28, &bpp, 2);
            std::memcpy(bf_bmp.data() + 30, &comp, 4);
            DecodedImageRGB d_bf;
            CHECK_TRUE(!decode_image_bytes_rgb(bf_bmp.data(), bf_bmp.size(), d_bf, err),
                       "BMP with truncated BI_BITFIELDS mask table must be rejected");
        }

        // > 16 images/request rejected
        std::vector<ImageInput> too_many(17);
        ImagePreprocessConfig cfg;
        cfg.arch = VisionArch::MUSE_VISION;
        PreprocessedBatch batch;
        CHECK_TRUE(!preprocess_image_inputs_batch(too_many, cfg, batch, err),
                   ">16 images per request must be rejected");
    }

    // 1e. Smart Resize Checks
    {
        int32_t oh = 0, ow = 0;
        ImagePreprocessConfig qcfg;
        qcfg.arch = VisionArch::QWEN_VL;
        qcfg.patch_size = 14;
        qcfg.spatial_merge_size = 2;
        CHECK_TRUE(compute_smart_resize_dims(300, 500, qcfg, oh, ow, err), "Qwen smart_resize failed");
        CHECK_TRUE((oh % 28) == 0 && (ow % 28) == 0 && oh > 0 && ow > 0, "Qwen smart_resize not multiple of 28");
        CHECK_TRUE(!compute_smart_resize_dims(10, 5000, qcfg, oh, ow, err), "Qwen must reject >200:1 aspect");

        ImagePreprocessConfig pcfg;
        pcfg.arch = VisionArch::PIXTRAL;
        pcfg.patch_size = 16;
        pcfg.max_image_size = 512;
        CHECK_TRUE(compute_smart_resize_dims(600, 300, pcfg, oh, ow, err), "Pixtral smart_resize failed");
        CHECK_TRUE((oh % 16) == 0 && (ow % 16) == 0 && oh <= 512 && ow <= 512, "Pixtral smart_resize invalid");

        ImagePreprocessConfig mcfg;
        mcfg.arch = VisionArch::MUSE_VISION;
        mcfg.patch_size = 14;
        mcfg.image_size = 384 - 6; // 378 = 27 * 14
        CHECK_TRUE(compute_smart_resize_dims(100, 200, mcfg, oh, ow, err), "Muse smart_resize failed");
        CHECK_TRUE(oh == 378 && ow == 378, "Muse must resize to fixed image_size");

        // image_size / max_image_size > 8192 rejected
        mcfg.image_size = 14 * 600; // 8400 > 8192
        CHECK_TRUE(!compute_smart_resize_dims(100, 100, mcfg, oh, ow, err),
                   "Muse image_size > 8192 must be rejected");
        pcfg.max_image_size = 16384;
        CHECK_TRUE(!compute_smart_resize_dims(100, 100, pcfg, oh, ow, err),
                   "Pixtral max_image_size > 8192 must be rejected");
    }
    std::cout << "  -> Suite 1 passed checks.\n";
}

// ============================================================================
// Pure-CPU FP32 Reference ViT (Matches all 3 Architectures Exactly!)
// ============================================================================
struct CpuSyntheticVit {
    VisionArch  arch                = VisionArch::MUSE_VISION;
    int32_t     H_v                 = 192;
    int32_t     I_v                 = 512;
    int32_t     L                   = 2;
    int32_t     n_heads             = 3;
    int32_t     patch_size          = 8;
    int32_t     image_size          = 32;
    int32_t     spatial_merge_size  = 1;
    int32_t     P_mid               = 256;
    int32_t     H_text              = 256;
    int32_t     pos_grid_src        = 0;
    float       eps                 = 1e-5f;
    float       rope_theta          = 10000.0f;
    bool        use_rms_norm        = false;
    bool        use_swiglu          = false;
    bool        use_2d_rope         = false;
    bool        use_abs_pos_embed   = false;
    bool        use_pre_norm        = false;
    bool        use_post_norm       = false;
    bool        use_proj_norm       = false;
    bool        proj_norm_post_merge = false;
    bool        use_patch_merge     = false;
    QuantFormat weight_fmt          = QuantFormat::BF16;

    // Weights stored as FP32 (quantized through BF16/FP16 on pack so CPU ref sees identical weights)
    std::vector<float> patch_w, patch_b;
    std::vector<float> pos_embed_w;
    std::vector<float> pre_norm_w, pre_norm_b;
    struct Block {
        std::vector<float> n1_w, n1_b, qkv_w, qkv_b, proj_w, proj_b;
        std::vector<float> n2_w, n2_b;
        std::vector<float> fc1_w, fc1_b, fc2_w, fc2_b;
        std::vector<float> gu_w, gu_b, down_w, down_b;
    };
    std::vector<Block> blocks;
    std::vector<float> post_norm_w, post_norm_b;
    std::vector<float> proj_norm_w, proj_norm_b;
    std::vector<float> patch_merge_w;
    std::vector<float> proj_fc1_w, proj_fc1_b, proj_fc2_w, proj_fc2_b;

    static float quant_round(float v, QuantFormat fmt) {
        if (fmt == QuantFormat::FP16) {
            uint16_t h = float_to_fp16_bits(v);
            const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
            const uint32_t exp  = (h >> 10) & 0x1Fu;
            const uint32_t man  = h & 0x03FFu;
            if (exp == 0) {
                float f = static_cast<float>(man) * (1.0f / 16777216.0f);
                return (h & 0x8000u) ? -f : f;
            }
            uint32_t u = sign | ((exp + 112u) << 23) | (man << 13);
            float out = 0.0f;
            std::memcpy(&out, &u, sizeof(out));
            return out;
        }
        return bf16_bits_to_float(float_to_bf16_bits(v));
    }

    void init_random(uint32_t seed) {
        std::mt19937 rng(seed);
        auto rand_mat = [&](size_t n, float scale) {
            std::normal_distribution<float> dist(0.0f, scale);
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = quant_round(dist(rng), weight_fmt);
            return v;
        };
        auto rand_vec = [&](size_t n, float mean, float scale) {
            std::normal_distribution<float> dist(mean, scale);
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
            return v;
        };

        const int32_t pdim = 3 * patch_size * patch_size;
        patch_w = rand_mat(static_cast<size_t>(H_v) * pdim, 1.0f / std::sqrt(static_cast<float>(pdim)));
        patch_b = rand_vec(H_v, 0.0f, 0.05f);

        if (use_abs_pos_embed) {
            pos_embed_w = rand_mat(static_cast<size_t>(pos_grid_src * pos_grid_src) * H_v, 0.1f);
        }
        if (use_pre_norm) {
            pre_norm_w = rand_vec(H_v, 1.0f, 0.05f);
            if (!use_rms_norm) pre_norm_b = rand_vec(H_v, 0.0f, 0.02f);
        }

        blocks.resize(L);
        const float hs = 1.0f / std::sqrt(static_cast<float>(H_v));
        const float is = 1.0f / std::sqrt(static_cast<float>(I_v));
        for (int i = 0; i < L; ++i) {
            auto& b = blocks[i];
            b.n1_w = rand_vec(H_v, 1.0f, 0.05f);
            if (!use_rms_norm) b.n1_b = rand_vec(H_v, 0.0f, 0.02f);
            b.qkv_w  = rand_mat(static_cast<size_t>(3 * H_v) * H_v, hs);
            b.qkv_b  = rand_vec(3 * H_v, 0.0f, 0.02f);
            b.proj_w = rand_mat(static_cast<size_t>(H_v) * H_v, hs);
            b.proj_b = rand_vec(H_v, 0.0f, 0.02f);
            b.n2_w = rand_vec(H_v, 1.0f, 0.05f);
            if (!use_rms_norm) b.n2_b = rand_vec(H_v, 0.0f, 0.02f);
            if (use_swiglu) {
                b.gu_w   = rand_mat(static_cast<size_t>(2 * I_v) * H_v, hs);
                b.down_w = rand_mat(static_cast<size_t>(H_v) * I_v, is);
            } else {
                b.fc1_w = rand_mat(static_cast<size_t>(I_v) * H_v, hs);
                b.fc1_b = rand_vec(I_v, 0.0f, 0.02f);
                b.fc2_w = rand_mat(static_cast<size_t>(H_v) * I_v, is);
                b.fc2_b = rand_vec(H_v, 0.0f, 0.02f);
            }
        }
        if (use_post_norm) {
            post_norm_w = rand_vec(H_v, 1.0f, 0.05f);
            if (!use_rms_norm) post_norm_b = rand_vec(H_v, 0.0f, 0.02f);
        }

        const int32_t M_in = H_v * spatial_merge_size * spatial_merge_size;
        if (use_proj_norm) {
            const int32_t ndim = proj_norm_post_merge ? M_in : H_v;
            proj_norm_w = rand_vec(ndim, 1.0f, 0.05f);
            if (!use_rms_norm) proj_norm_b = rand_vec(ndim, 0.0f, 0.02f);
        }
        int32_t fc1_in = M_in;
        if (use_patch_merge) {
            patch_merge_w = rand_mat(static_cast<size_t>(H_v) * M_in, 1.0f / std::sqrt(static_cast<float>(M_in)));
            fc1_in = H_v;
        }
        proj_fc1_w = rand_mat(static_cast<size_t>(P_mid) * fc1_in, 1.0f / std::sqrt(static_cast<float>(fc1_in)));
        proj_fc1_b = rand_vec(P_mid, 0.0f, 0.02f);
        proj_fc2_w = rand_mat(static_cast<size_t>(H_text) * P_mid, 1.0f / std::sqrt(static_cast<float>(P_mid)));
        proj_fc2_b = rand_vec(H_text, 0.0f, 0.02f);
    }

    void write_jane(const std::string& path) const {
        OptcWriter w;
        std::vector<std::vector<uint16_t>> qbufs;
        auto add_2d = [&](const std::string& name, const std::vector<float>& f, int32_t r, int32_t c) {
            qbufs.emplace_back(f.size());
            auto& qb = qbufs.back();
            for (size_t i = 0; i < f.size(); ++i) {
                qb[i] = (weight_fmt == QuantFormat::FP16) ? float_to_fp16_bits(f[i]) : float_to_bf16_bits(f[i]);
            }
            w.add_tensor(name, weight_fmt, {static_cast<uint32_t>(r), static_cast<uint32_t>(c)},
                         qb.data(), qb.size() * 2);
        };
        auto add_1d = [&](const std::string& name, const std::vector<float>& f) {
            if (f.empty()) return;
            w.add_tensor(name, QuantFormat::FP32, {static_cast<uint32_t>(f.size())},
                         f.data(), f.size() * sizeof(float));
        };

        const int32_t pdim = 3 * patch_size * patch_size;
        add_2d("vision.patch_embed.weight", patch_w, H_v, pdim);
        add_1d("vision.patch_embed.bias", patch_b);
        if (use_abs_pos_embed) {
            add_2d("vision.pos_embed.weight", pos_embed_w, pos_grid_src * pos_grid_src, H_v);
        }
        if (use_pre_norm) {
            add_1d("vision.pre_norm.weight", pre_norm_w);
            add_1d("vision.pre_norm.bias", pre_norm_b);
        }
        for (int i = 0; i < L; ++i) {
            const std::string p = "vision.blocks." + std::to_string(i) + ".";
            const auto& b = blocks[i];
            add_1d(p + "norm1.weight", b.n1_w);
            add_1d(p + "norm1.bias", b.n1_b);
            add_2d(p + "attn.qkv.weight", b.qkv_w, 3 * H_v, H_v);
            add_1d(p + "attn.qkv.bias", b.qkv_b);
            add_2d(p + "attn.proj.weight", b.proj_w, H_v, H_v);
            add_1d(p + "attn.proj.bias", b.proj_b);
            add_1d(p + "norm2.weight", b.n2_w);
            add_1d(p + "norm2.bias", b.n2_b);
            if (use_swiglu) {
                add_2d(p + "mlp.gate_up.weight", b.gu_w, 2 * I_v, H_v);
                add_2d(p + "mlp.down.weight", b.down_w, H_v, I_v);
            } else {
                add_2d(p + "mlp.fc1.weight", b.fc1_w, I_v, H_v);
                add_1d(p + "mlp.fc1.bias", b.fc1_b);
                add_2d(p + "mlp.fc2.weight", b.fc2_w, H_v, I_v);
                add_1d(p + "mlp.fc2.bias", b.fc2_b);
            }
        }
        if (use_post_norm) {
            add_1d("vision.post_norm.weight", post_norm_w);
            add_1d("vision.post_norm.bias", post_norm_b);
        }
        const std::string pp = (arch == VisionArch::QWEN_VL) ? "vision.merger." : "vision.projector.";
        if (use_proj_norm) {
            add_1d(pp + "norm.weight", proj_norm_w);
            add_1d(pp + "norm.bias", proj_norm_b);
        }
        const int32_t M_in = H_v * spatial_merge_size * spatial_merge_size;
        int32_t fc1_in = M_in;
        if (use_patch_merge) {
            add_2d(pp + "patch_merge.weight", patch_merge_w, H_v, M_in);
            fc1_in = H_v;
        }
        add_2d(pp + "fc1.weight", proj_fc1_w, P_mid, fc1_in);
        add_1d(pp + "fc1.bias", proj_fc1_b);
        add_2d(pp + "fc2.weight", proj_fc2_w, H_text, P_mid);
        add_1d(pp + "fc2.bias", proj_fc2_b);

        std::ostringstream js;
        js << "{\"schema_version\":2,\"section\":\"vision\",\"vision_config\":{"
           << "\"arch\":\"" << vision_arch_name(arch) << "\","
           << "\"hidden_size\":" << H_v << ","
           << "\"intermediate_size\":" << I_v << ","
           << "\"num_hidden_layers\":" << L << ","
           << "\"num_attention_heads\":" << n_heads << ","
           << "\"patch_size\":" << patch_size << ","
           << "\"image_size\":" << image_size << ","
           << "\"in_channels\":3,"
           << "\"spatial_merge_size\":" << spatial_merge_size << ","
           << "\"temporal_patch_size\":1,"
           << "\"text_hidden_size\":" << H_text << ","
           << "\"layer_norm_eps\":" << eps << ","
           << "\"rope_theta\":" << rope_theta << ","
           << "\"use_rms_norm\":" << (use_rms_norm ? "true" : "false") << ","
           << "\"use_swiglu\":" << (use_swiglu ? "true" : "false") << ","
           << "\"use_2d_rope\":" << (use_2d_rope ? "true" : "false") << ","
           << "\"use_abs_pos_embed\":" << (use_abs_pos_embed ? "true" : "false") << ","
           << "\"mean\":[0.5,0.5,0.5],\"std\":[0.5,0.5,0.5],"
           << "\"weight_dtype\":\"" << (weight_fmt == QuantFormat::FP16 ? "fp16" : "bf16") << "\""
           << "}}";
        w.write(path, js.str());
    }

    static std::vector<float> cpu_linear(const std::vector<float>& X, const std::vector<float>& W,
                                         const std::vector<float>& b, int M, int N, int K) {
        std::vector<float> Y(static_cast<size_t>(M) * N, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = b.empty() ? 0.0 : b[n];
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(X[static_cast<size_t>(m) * K + k]) *
                           static_cast<double>(W[static_cast<size_t>(n) * K + k]);
                }
                Y[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
            }
        }
        return Y;
    }

    static std::vector<float> cpu_norm(const std::vector<float>& X, const std::vector<float>& w,
                                       const std::vector<float>& b, int M, int H, float eps, bool rms) {
        std::vector<float> Y(X.size());
        for (int m = 0; m < M; ++m) {
            const float* xr = X.data() + static_cast<size_t>(m) * H;
            float* yr = Y.data() + static_cast<size_t>(m) * H;
            if (rms) {
                double ss = 0.0;
                for (int i = 0; i < H; ++i) ss += static_cast<double>(xr[i]) * xr[i];
                const float inv = 1.0f / std::sqrt(static_cast<float>(ss / H) + eps);
                for (int i = 0; i < H; ++i) yr[i] = xr[i] * inv * w[i];
            } else {
                double sum = 0.0;
                for (int i = 0; i < H; ++i) sum += xr[i];
                const float mean = static_cast<float>(sum / H);
                double var = 0.0;
                for (int i = 0; i < H; ++i) { double d = xr[i] - mean; var += d * d; }
                const float inv = 1.0f / std::sqrt(static_cast<float>(var / H) + eps);
                for (int i = 0; i < H; ++i) {
                    yr[i] = (xr[i] - mean) * inv * w[i] + (b.empty() ? 0.0f : b[i]);
                }
            }
        }
        return Y;
    }

    static float gelu_tanh(float x) {
        return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    }
    static float gelu_exact(float x) {
        return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475f));
    }

    std::vector<float> forward_cpu_fp32(const PreprocessedBatch& batch) const {
        const int N_tok = batch.total_patches;
        const int N_vis = batch.total_vis_tokens;
        const int pdim  = batch.patch_dim;
        const int D     = H_v / n_heads;

        std::vector<float> x_in(batch.patches_bf16.size());
        for (size_t i = 0; i < x_in.size(); ++i) x_in[i] = bf16_bits_to_float(batch.patches_bf16[i]);

        std::vector<float> x = cpu_linear(x_in, patch_w, patch_b, N_tok, H_v, pdim);

        if (use_abs_pos_embed) {
            for (int img = 0; img < batch.num_images; ++img) {
                const int s0 = batch.cu_seqlens[img];
                const int s1 = batch.cu_seqlens[img + 1];
                const int gh = batch.grid_thw[img * 3 + 1];
                const int gw = batch.grid_thw[img * 3 + 2];
                for (int tok = s0; tok < s1; ++tok) {
                    const int py = batch.pos_hw[tok * 2 + 0];
                    const int px = batch.pos_hw[tok * 2 + 1];
                    float sy = (py + 0.5f) * (static_cast<float>(pos_grid_src) / gh) - 0.5f;
                    float sx = (px + 0.5f) * (static_cast<float>(pos_grid_src) / gw) - 0.5f;
                    sy = std::clamp(sy, 0.0f, static_cast<float>(pos_grid_src - 1));
                    sx = std::clamp(sx, 0.0f, static_cast<float>(pos_grid_src - 1));
                    const int y0 = static_cast<int>(std::floor(sy));
                    const int x0 = static_cast<int>(std::floor(sx));
                    const int y1 = std::min(y0 + 1, pos_grid_src - 1);
                    const int x1 = std::min(x0 + 1, pos_grid_src - 1);
                    const float wy1 = sy - y0, wx1 = sx - x0;
                    const float w00 = (1 - wy1) * (1 - wx1), w01 = (1 - wy1) * wx1;
                    const float w10 = wy1 * (1 - wx1),       w11 = wy1 * wx1;
                    for (int c = 0; c < H_v; ++c) {
                        const float pe = w00 * pos_embed_w[(y0 * pos_grid_src + x0) * H_v + c] +
                                         w01 * pos_embed_w[(y0 * pos_grid_src + x1) * H_v + c] +
                                         w10 * pos_embed_w[(y1 * pos_grid_src + x0) * H_v + c] +
                                         w11 * pos_embed_w[(y1 * pos_grid_src + x1) * H_v + c];
                        x[static_cast<size_t>(tok) * H_v + c] += pe;
                    }
                }
            }
        }
        if (use_pre_norm) x = cpu_norm(x, pre_norm_w, pre_norm_b, N_tok, H_v, eps, use_rms_norm);

        for (int li = 0; li < L; ++li) {
            const auto& blk = blocks[li];
            auto xn = cpu_norm(x, blk.n1_w, blk.n1_b, N_tok, H_v, eps, use_rms_norm);
            auto qkv = cpu_linear(xn, blk.qkv_w, blk.qkv_b, N_tok, 3 * H_v, H_v);

            if (use_2d_rope) {
                const int half_d = D / 2, quarter_d = D / 4;
                for (int tok = 0; tok < N_tok; ++tok) {
                    const float py = static_cast<float>(batch.pos_hw[tok * 2 + 0]);
                    const float px = static_cast<float>(batch.pos_hw[tok * 2 + 1]);
                    // Literal upstream HF `emb = cat([freqs_h, freqs_w, freqs_h, freqs_w])` + `rotate_half`
                    std::vector<float> emb(D, 0.0f);
                    for (int k = 0; k < quarter_d; ++k) {
                        float fh = 0.0f, fw = 0.0f;
                        if (arch == VisionArch::PIXTRAL) {
                            fh = py * std::pow(rope_theta, -static_cast<float>(2 * (2 * k)) / D);
                            fw = px * std::pow(rope_theta, -static_cast<float>(2 * (2 * k + 1)) / D);
                        } else {
                            const float inv_f = std::pow(rope_theta, -static_cast<float>(2 * k) / half_d);
                            fh = py * inv_f;
                            fw = px * inv_f;
                        }
                        emb[k]                  = fh;
                        emb[quarter_d + k]      = fw;
                        emb[half_d + k]         = fh;
                        emb[half_d + quarter_d + k] = fw;
                    }
                    for (int h = 0; h < n_heads; ++h) {
                        for (int qk = 0; qk < 2; ++qk) {
                            size_t base = static_cast<size_t>(tok) * 3 * H_v + qk * H_v + h * D;
                            std::vector<float> orig(qkv.begin() + base, qkv.begin() + base + D);
                            for (int d = 0; d < D; ++d) {
                                const float rot_half = (d < half_d) ? -orig[d + half_d] : orig[d - half_d];
                                qkv[base + d] = orig[d] * std::cos(emb[d]) + rot_half * std::sin(emb[d]);
                            }
                        }
                    }
                }
            }

            // Block-diagonal bidirectional attention
            std::vector<float> attn_o(static_cast<size_t>(N_tok) * H_v, 0.0f);
            const float scale = 1.0f / std::sqrt(static_cast<float>(D));
            for (int img = 0; img < batch.num_images; ++img) {
                const int s0 = batch.cu_seqlens[img];
                const int s1 = batch.cu_seqlens[img + 1];
                for (int h = 0; h < n_heads; ++h) {
                    for (int qt = s0; qt < s1; ++qt) {
                        std::vector<float> scores(s1 - s0);
                        float max_s = -1e30f;
                        for (int kt = s0; kt < s1; ++kt) {
                            double dot = 0.0;
                            for (int d = 0; d < D; ++d) {
                                dot += qkv[static_cast<size_t>(qt) * 3 * H_v + h * D + d] *
                                       qkv[static_cast<size_t>(kt) * 3 * H_v + H_v + h * D + d];
                            }
                            scores[kt - s0] = static_cast<float>(dot) * scale;
                            max_s = std::max(max_s, scores[kt - s0]);
                        }
                        double sum_e = 0.0;
                        for (float& s : scores) { s = std::exp(s - max_s); sum_e += s; }
                        for (int d = 0; d < D; ++d) {
                            double acc = 0.0;
                            for (int kt = s0; kt < s1; ++kt) {
                                acc += scores[kt - s0] * qkv[static_cast<size_t>(kt) * 3 * H_v + 2 * H_v + h * D + d];
                            }
                            attn_o[static_cast<size_t>(qt) * H_v + h * D + d] = static_cast<float>(acc / sum_e);
                        }
                    }
                }
            }

            auto po = cpu_linear(attn_o, blk.proj_w, blk.proj_b, N_tok, H_v, H_v);
            for (size_t i = 0; i < x.size(); ++i) x[i] += po[i];

            auto xn2 = cpu_norm(x, blk.n2_w, blk.n2_b, N_tok, H_v, eps, use_rms_norm);
            std::vector<float> mlp_o;
            if (use_swiglu) {
                auto gu = cpu_linear(xn2, blk.gu_w, blk.gu_b, N_tok, 2 * I_v, H_v);
                std::vector<float> act(static_cast<size_t>(N_tok) * I_v);
                for (int t = 0; t < N_tok; ++t) {
                    for (int j = 0; j < I_v; ++j) {
                        float g = gu[static_cast<size_t>(t) * 2 * I_v + j];
                        float u = gu[static_cast<size_t>(t) * 2 * I_v + I_v + j];
                        act[static_cast<size_t>(t) * I_v + j] = (g / (1.0f + std::exp(-g))) * u;
                    }
                }
                mlp_o = cpu_linear(act, blk.down_w, blk.down_b, N_tok, H_v, I_v);
            } else {
                auto h1 = cpu_linear(xn2, blk.fc1_w, blk.fc1_b, N_tok, I_v, H_v);
                for (float& v : h1) v = (arch == VisionArch::MUSE_VISION) ? gelu_tanh(v) : gelu_exact(v);
                mlp_o = cpu_linear(h1, blk.fc2_w, blk.fc2_b, N_tok, H_v, I_v);
            }
            for (size_t i = 0; i < x.size(); ++i) x[i] += mlp_o[i];
        }

        if (use_post_norm) x = cpu_norm(x, post_norm_w, post_norm_b, N_tok, H_v, eps, use_rms_norm);

        const int32_t M_in = H_v * spatial_merge_size * spatial_merge_size;
        std::vector<float> pin = x;
        if (use_proj_norm) {
            if (!proj_norm_post_merge) pin = cpu_norm(pin, proj_norm_w, proj_norm_b, N_tok, H_v, eps, use_rms_norm);
            else                       pin = cpu_norm(pin, proj_norm_w, proj_norm_b, N_vis, M_in, eps, use_rms_norm);
        }
        int32_t fc1_in = M_in;
        if (use_patch_merge) {
            pin = cpu_linear(pin, patch_merge_w, {}, N_vis, H_v, M_in);
            fc1_in = H_v;
        }
        auto pm = cpu_linear(pin, proj_fc1_w, proj_fc1_b, N_vis, P_mid, fc1_in);
        for (float& v : pm) v = (arch == VisionArch::MUSE_VISION) ? gelu_tanh(v) : gelu_exact(v);
        return cpu_linear(pm, proj_fc2_w, proj_fc2_b, N_vis, H_text, P_mid);
    }
};

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

static void run_arch_parity_suite(const char* label, const CpuSyntheticVit& vit,
                                  const std::vector<std::pair<int32_t, int32_t>>& img_sizes) {
    std::cout << "[Suite 2] GPU Parity (" << label << ", "
              << (vit.weight_fmt == QuantFormat::FP16 ? "FP16" : "BF16") << " weights, "
              << img_sizes.size() << " variable-res images)...\n";

    const auto tmp_dir = std::filesystem::temp_directory_path();
    const std::string jane_path = (tmp_dir / (std::string("test_vit_") + label + ".jane")).string();
    vit.write_jane(jane_path);

    // Fail-closed text_hidden_size mismatch check + expected_text_hidden_size <= 0 wildcard acceptance
    std::string err;
    auto bad_enc = create_cuda_vision_encoder(jane_path, vit.H_text + 64, err);
    CHECK_TRUE(bad_enc == nullptr && !err.empty(), std::string(label) + ": must fail closed on H_text mismatch");

    auto auto_enc = create_cuda_vision_encoder(jane_path, 0, err);
    CHECK_TRUE(auto_enc != nullptr && auto_enc->text_hidden_size() == vit.H_text,
               std::string(label) + ": create_cuda_vision_encoder(expected_text_hidden_size=0) failed: " + err);
    auto_enc.reset();

    auto enc = create_cuda_vision_encoder(jane_path, vit.H_text, err);
    CHECK_TRUE(enc != nullptr, std::string(label) + ": create_cuda_vision_encoder failed: " + err);
    if (!enc) {
        std::filesystem::remove(jane_path);
        return;
    }
    CHECK_TRUE(enc->arch() == vit.arch && enc->text_hidden_size() == vit.H_text,
               std::string(label) + ": encoder metadata mismatch");

    // Build multi-image variable-resolution Base64 batch (mix of PNG, BMP, PPM!)
    std::vector<ImageInput> inputs;
    for (size_t i = 0; i < img_sizes.size(); ++i) {
        const auto [w, h] = img_sizes[i];
        auto rgb = make_pattern_rgb(w, h, static_cast<uint32_t>(10 + i * 7));
        std::vector<uint8_t> bytes;
        ImageInput inp;
        if (i % 3 == 0) {
            bytes = encode_png_rgb_all_filters(rgb.data(), w, h);
            inp.media_type = "image/png";
        } else if (i % 3 == 1) {
            bytes = encode_bmp_24(rgb.data(), w, h, false);
            inp.media_type = "image/bmp";
        } else {
            bytes = encode_ppm_p6(rgb.data(), w, h);
            inp.media_type = "image/ppm";
        }
        inp.data_base64 = base64_encode(bytes.data(), bytes.size());
        inputs.push_back(std::move(inp));
    }

    // Preprocess on CPU to drive CPU FP32 reference
    ImagePreprocessConfig pcfg;
    pcfg.arch               = vit.arch;
    pcfg.patch_size         = vit.patch_size;
    pcfg.image_size         = vit.image_size;
    pcfg.spatial_merge_size = vit.spatial_merge_size;
    pcfg.max_image_size     = vit.image_size;
    PreprocessedBatch pbatch;
    CHECK_TRUE(preprocess_image_inputs_batch(inputs, pcfg, pbatch, err), "CPU ref preprocess failed: " + err);
    const std::vector<float> cpu_ref = vit.forward_cpu_fp32(pbatch);

    // Run GPU encoder
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    VisionEncodeOutput gpu_out;
    CHECK_TRUE(enc->encode_images(inputs, stream, gpu_out, err),
               std::string(label) + ": encode_images failed: " + err);
    cudaStreamSynchronize(stream);

    CHECK_TRUE(gpu_out.total_vis_tokens == pbatch.total_vis_tokens, "total_vis_tokens mismatch");
    CHECK_TRUE(gpu_out.text_hidden_size == vit.H_text, "text_hidden_size mismatch");
    CHECK_TRUE(gpu_out.tokens_per_image == pbatch.tokens_per_image, "tokens_per_image mismatch");
    CHECK_TRUE(gpu_out.grid_thw == pbatch.grid_thw, "grid_thw mismatch");

    const size_t total_elems = static_cast<size_t>(gpu_out.total_vis_tokens) * gpu_out.text_hidden_size;
    std::vector<uint16_t> gpu_bf16(total_elems);
    cudaMemcpy(gpu_bf16.data(), gpu_out.d_embeds, total_elems * 2, cudaMemcpyDeviceToHost);

    std::vector<float> gpu_f32(total_elems);
    int nan_inf = 0;
    for (size_t i = 0; i < total_elems; ++i) {
        gpu_f32[i] = bf16_bits_to_float(gpu_bf16[i]);
        if (!std::isfinite(gpu_f32[i])) ++nan_inf;
    }
    const double cos = cosine_sim(gpu_f32, cpu_ref);
    std::cout << "  -> " << label << ": tokens=" << gpu_out.total_vis_tokens
              << " H_text=" << gpu_out.text_hidden_size
              << " cos=" << cos << " nan_inf=" << nan_inf << "\n";
    CHECK_TRUE(nan_inf == 0, std::string(label) + ": NaN/Inf detected");
    CHECK_TRUE(cos > 0.999, std::string(label) + ": cosine parity <= 0.999");

    // 5x 0-bit deterministic replay check
    int det_mismatches = 0;
    for (int rep = 0; rep < 5; ++rep) {
        VisionEncodeOutput rep_out;
        CHECK_TRUE(enc->encode_images(inputs, stream, rep_out, err), "Replay encode_images failed");
        cudaStreamSynchronize(stream);
        std::vector<uint16_t> rep_bf16(total_elems);
        cudaMemcpy(rep_bf16.data(), rep_out.d_embeds, total_elems * 2, cudaMemcpyDeviceToHost);
        if (rep_bf16 != gpu_bf16) ++det_mismatches;
    }
    CHECK_TRUE(det_mismatches == 0, std::string(label) + ": non-deterministic GPU replay");

    // Cross-image block-diagonal cu_seqlens isolation check (solo img 0 == batch slice 0 to 0-bit!)
    if (inputs.size() > 1) {
        // Run solo on a SECOND stream to exercise done_ev_ cross-stream synchronization & realloc safety
        cudaStream_t stream2 = nullptr;
        cudaStreamCreate(&stream2);
        std::vector<ImageInput> solo_in = {inputs[0]};
        VisionEncodeOutput solo_out;
        CHECK_TRUE(enc->encode_images(solo_in, stream2, solo_out, err), "Solo encode_images failed");
        cudaStreamSynchronize(stream2);
        const size_t solo_elems = static_cast<size_t>(solo_out.total_vis_tokens) * solo_out.text_hidden_size;
        std::vector<uint16_t> solo_bf16(solo_elems);
        cudaMemcpy(solo_bf16.data(), solo_out.d_embeds, solo_elems * 2, cudaMemcpyDeviceToHost);
        bool bit_exact_iso = (solo_elems <= gpu_bf16.size()) &&
                             std::equal(solo_bf16.begin(), solo_bf16.end(), gpu_bf16.begin());
        CHECK_TRUE(bit_exact_iso, std::string(label) + ": cross-image attention leakage (solo != batch[0])");
        std::cout << "  -> " << label << ": 5x determinism=0-bit, cu_seqlens solo-vs-batch isolation="
                  << (bit_exact_iso ? "0-bit EXACT" : "MISMATCH") << "\n";
        cudaStreamDestroy(stream2);
    }

    cudaStreamDestroy(stream);
    std::filesystem::remove(jane_path);
}

// ============================================================================
// Suite 3b: Regression Tests (HF 2D RoPE, SwiGLU > 65535 tok, In-Place Norm, Checksum Reject)
// ============================================================================
static void test_pro_review_kernel_regressions() {
    std::cout << "[Suite 3b] Pro-Review Kernel Regressions (HF 2D RoPE, SwiGLU N_tok=70000, In-Place LN, Checksum)...\n";
    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    // 1. SwiGLU N_tok = 70000 (> 65535 gridDim.y limit)
    {
        const int32_t N_tok = 70000;
        const int32_t I = 64;
        std::vector<uint16_t> h_gu(static_cast<size_t>(N_tok) * 2 * I);
        for (size_t idx = 0; idx < h_gu.size(); ++idx) {
            h_gu[idx] = float_to_bf16_bits(dist(rng));
        }
        __nv_bfloat16 *d_gu = nullptr, *d_out = nullptr;
        cudaMalloc(&d_gu, h_gu.size() * 2);
        cudaMalloc(&d_out, static_cast<size_t>(N_tok) * I * 2);
        cudaMemcpy(d_gu, h_gu.data(), h_gu.size() * 2, cudaMemcpyHostToDevice);
        kernels::launch_vit_swiglu_gate_up(d_gu, d_out, N_tok, I, nullptr);
        const cudaError_t launch_st = cudaGetLastError();
        CHECK_TRUE(launch_st == cudaSuccess,
                   std::string("SwiGLU N_tok=70000 launch failed: ") + cudaGetErrorString(launch_st));
        cudaDeviceSynchronize();

        std::vector<uint16_t> h_out(static_cast<size_t>(N_tok) * I);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost);
        double max_err = 0.0;
        for (int32_t t : {0, 12345, 65535, 65536, 69999}) {
            for (int32_t c = 0; c < I; ++c) {
                const float g = bf16_bits_to_float(h_gu[static_cast<size_t>(t) * 2 * I + c]);
                const float u = bf16_bits_to_float(h_gu[static_cast<size_t>(t) * 2 * I + I + c]);
                const float ref = (g / (1.0f + std::exp(-g))) * u;
                const float got = bf16_bits_to_float(h_out[static_cast<size_t>(t) * I + c]);
                max_err = std::max(max_err, static_cast<double>(std::fabs(got - ref)));
            }
        }
        std::cout << "  -> SwiGLU N_tok=70000 (>65535) launch OK, max_abs_err=" << max_err << "\n";
        CHECK_TRUE(max_err < 0.05, "SwiGLU N_tok=70000 numerical mismatch");
        cudaFree(d_gu);
        cudaFree(d_out);
    }

    // 2. Direct literal HF rotate_half 2D RoPE check for BOTH Qwen-VL and Pixtral
    for (int mode = 0; mode <= 1; ++mode) {
        const int32_t N_tok = 16, n_heads = 3, D = 72, H = n_heads * D;
        const int32_t half_d = D / 2, quarter_d = D / 4;
        const float theta = 10000.0f;
        std::vector<uint16_t> h_qkv(static_cast<size_t>(N_tok) * 3 * H);
        std::vector<int32_t> h_pos(static_cast<size_t>(N_tok) * 2);
        for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = float_to_bf16_bits(dist(rng));
        for (int t = 0; t < N_tok; ++t) { h_pos[t * 2 + 0] = t / 4; h_pos[t * 2 + 1] = t % 4; }

        std::vector<float> ref(h_qkv.size());
        for (size_t i = 0; i < ref.size(); ++i) ref[i] = bf16_bits_to_float(h_qkv[i]);
        for (int t = 0; t < N_tok; ++t) {
            const float py = static_cast<float>(h_pos[t * 2 + 0]);
            const float px = static_cast<float>(h_pos[t * 2 + 1]);
            std::vector<float> emb(D, 0.0f);
            for (int k = 0; k < quarter_d; ++k) {
                float fh = (mode == 0)
                    ? py * std::pow(theta, -static_cast<float>(2 * k) / half_d)
                    : py * std::pow(theta, -static_cast<float>(2 * (2 * k)) / D);
                float fw = (mode == 0)
                    ? px * std::pow(theta, -static_cast<float>(2 * k) / half_d)
                    : px * std::pow(theta, -static_cast<float>(2 * (2 * k + 1)) / D);
                emb[k] = fh; emb[quarter_d + k] = fw;
                emb[half_d + k] = fh; emb[half_d + quarter_d + k] = fw;
            }
            for (int h = 0; h < n_heads; ++h) {
                for (int qk = 0; qk < 2; ++qk) {
                    size_t base = static_cast<size_t>(t) * 3 * H + qk * H + h * D;
                    std::vector<float> orig(ref.begin() + base, ref.begin() + base + D);
                    for (int d = 0; d < D; ++d) {
                        const float rh = (d < half_d) ? -orig[d + half_d] : orig[d - half_d];
                        ref[base + d] = orig[d] * std::cos(emb[d]) + rh * std::sin(emb[d]);
                    }
                }
            }
        }

        __nv_bfloat16* d_qkv = nullptr;
        int32_t* d_pos = nullptr;
        cudaMalloc(&d_qkv, h_qkv.size() * 2);
        cudaMalloc(&d_pos, h_pos.size() * 4);
        cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice);
        kernels::vit_apply_2d_rope_qkv_kernel<<<N_tok, 256>>>(d_qkv, d_pos, N_tok, n_heads, D, theta, mode);
        cudaDeviceSynchronize();
        std::vector<uint16_t> out_bf16(h_qkv.size());
        cudaMemcpy(out_bf16.data(), d_qkv, out_bf16.size() * 2, cudaMemcpyDeviceToHost);
        std::vector<float> got(out_bf16.size());
        for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_bits_to_float(out_bf16[i]);
        const double cos = cosine_sim(got, ref);
        std::cout << "  -> Direct HF 2D RoPE mode=" << mode << " (D=72) cos=" << cos << "\n";
        CHECK_TRUE(cos > 0.9999, "Direct HF 2D RoPE parity <= 0.9999");
        cudaFree(d_qkv);
        cudaFree(d_pos);
    }

    // 3. In-place vit_layernorm_bf16_kernel parity across 256 tokens (WAR race regression)
    {
        const int32_t N_tok = 256, H = 768;
        const float eps = 1e-6f;
        std::vector<uint16_t> h_x(static_cast<size_t>(N_tok) * H);
        std::vector<float> h_w(H), h_b(H), h_xf(static_cast<size_t>(N_tok) * H);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = float_to_bf16_bits(dist(rng) + 2.5f);
            h_xf[i] = bf16_bits_to_float(h_x[i]);
        }
        for (int i = 0; i < H; ++i) { h_w[i] = 1.0f + 0.1f * dist(rng); h_b[i] = 0.05f * dist(rng); }
        auto ref = CpuSyntheticVit::cpu_norm(h_xf, h_w, h_b, N_tok, H, eps, false);

        __nv_bfloat16* d_x = nullptr;
        float *d_w = nullptr, *d_b = nullptr;
        cudaMalloc(&d_x, h_x.size() * 2);
        cudaMalloc(&d_w, h_w.size() * 4);
        cudaMalloc(&d_b, h_b.size() * 4);
        cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, h_b.data(), h_b.size() * 4, cudaMemcpyHostToDevice);
        // In-place: X == Y
        kernels::vit_layernorm_bf16_kernel<<<N_tok, 256>>>(d_x, d_w, d_b, d_x, N_tok, H, eps);
        cudaDeviceSynchronize();
        std::vector<uint16_t> out_bf16(h_x.size());
        cudaMemcpy(out_bf16.data(), d_x, out_bf16.size() * 2, cudaMemcpyDeviceToHost);
        std::vector<float> got(out_bf16.size());
        for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_bits_to_float(out_bf16[i]);
        const double cos = cosine_sim(got, ref);
        std::cout << "  -> In-place vit_layernorm_bf16_kernel (256x768) cos=" << cos << "\n";
        CHECK_TRUE(cos > 0.9999, "In-place LayerNorm parity <= 0.9999");
        cudaFree(d_x); cudaFree(d_w); cudaFree(d_b);
    }

    // 4. Corrupt weight checksum rejected by create_cuda_vision_encoder
    {
        CpuSyntheticVit v;
        v.arch = VisionArch::MUSE_VISION;
        v.H_v = 64; v.I_v = 128; v.L = 1; v.n_heads = 2; v.patch_size = 8; v.image_size = 16;
        v.pos_grid_src = 2; v.P_mid = 64; v.H_text = 64; v.use_abs_pos_embed = true;
        v.init_random(777);
        const auto p = (std::filesystem::temp_directory_path() / "test_vit_corrupt_chk.jane").string();
        v.write_jane(p);
        uint64_t flip_off = 0;
        {
            OptcReader rd(p);
            flip_off = rd.entry("vision.patch_embed.weight").data_offset;
        }
        {
            std::fstream fs(p, std::ios::in | std::ios::out | std::ios::binary);
            fs.seekg(static_cast<std::streamoff>(flip_off));
            char c = 0;
            fs.read(&c, 1);
            c ^= 0x5A;
            fs.seekp(static_cast<std::streamoff>(flip_off));
            fs.write(&c, 1);
        }
        std::string err;
        auto enc = create_cuda_vision_encoder(p, 64, err);
        CHECK_TRUE(enc == nullptr && !err.empty(), "Corrupt weight checksum must fail create_cuda_vision_encoder");
        std::filesystem::remove(p);
    }
}

// ============================================================================
// Suite 3: Direct MAX_D=256 (head_dim=192) Flash Varlen Attention Parity Test
// ============================================================================
static void test_flash_attn_maxd256() {
    std::cout << "[Suite 3] Direct MAX_D=256 (head_dim=192) Varlen Attention Parity...\n";
    const int32_t n_heads = 2, head_dim = 192, H = n_heads * head_dim;
    const std::vector<int32_t> cu = {0, 11, 30}; // 2 variable-length images (11 & 19 tokens)
    const int32_t N_tok = cu.back();

    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<uint16_t> h_qkv_bf16(static_cast<size_t>(N_tok) * 3 * H);
    std::vector<float>    h_qkv_f32(h_qkv_bf16.size());
    for (size_t i = 0; i < h_qkv_bf16.size(); ++i) {
        h_qkv_bf16[i] = float_to_bf16_bits(dist(rng));
        h_qkv_f32[i]  = bf16_bits_to_float(h_qkv_bf16[i]);
    }

    // CPU reference
    std::vector<float> cpu_o(static_cast<size_t>(N_tok) * H, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (int img = 0; img < 2; ++img) {
        for (int h = 0; h < n_heads; ++h) {
            for (int qt = cu[img]; qt < cu[img + 1]; ++qt) {
                std::vector<float> sc(cu[img + 1] - cu[img]);
                float ms = -1e30f;
                for (int kt = cu[img]; kt < cu[img + 1]; ++kt) {
                    double d = 0.0;
                    for (int k = 0; k < head_dim; ++k) {
                        d += h_qkv_f32[static_cast<size_t>(qt) * 3 * H + h * head_dim + k] *
                             h_qkv_f32[static_cast<size_t>(kt) * 3 * H + H + h * head_dim + k];
                    }
                    sc[kt - cu[img]] = static_cast<float>(d) * scale;
                    ms = std::max(ms, sc[kt - cu[img]]);
                }
                double se = 0.0;
                for (float& s : sc) { s = std::exp(s - ms); se += s; }
                for (int k = 0; k < head_dim; ++k) {
                    double a = 0.0;
                    for (int kt = cu[img]; kt < cu[img + 1]; ++kt) {
                        a += sc[kt - cu[img]] * h_qkv_f32[static_cast<size_t>(kt) * 3 * H + 2 * H + h * head_dim + k];
                    }
                    cpu_o[static_cast<size_t>(qt) * H + h * head_dim + k] = static_cast<float>(a / se);
                }
            }
        }
    }

    __nv_bfloat16* d_qkv = nullptr;
    __nv_bfloat16* d_o   = nullptr;
    int32_t* d_cu        = nullptr;
    cudaMalloc(&d_qkv, h_qkv_bf16.size() * 2);
    cudaMalloc(&d_o, static_cast<size_t>(N_tok) * H * 2);
    cudaMalloc(&d_cu, cu.size() * sizeof(int32_t));
    cudaMemcpy(d_qkv, h_qkv_bf16.data(), h_qkv_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cu, cu.data(), cu.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    CHECK_TRUE(kernels::launch_vit_flash_attn_varlen(d_qkv, d_cu, d_o, n_heads, head_dim, 2, 19, nullptr),
               "launch_vit_flash_attn_varlen(head_dim=192) failed");
    cudaDeviceSynchronize();

    std::vector<uint16_t> h_o_bf16(static_cast<size_t>(N_tok) * H);
    cudaMemcpy(h_o_bf16.data(), d_o, h_o_bf16.size() * 2, cudaMemcpyDeviceToHost);
    std::vector<float> gpu_o(h_o_bf16.size());
    for (size_t i = 0; i < gpu_o.size(); ++i) gpu_o[i] = bf16_bits_to_float(h_o_bf16[i]);

    const double cos = cosine_sim(gpu_o, cpu_o);
    std::cout << "  -> MAX_D=256 (head_dim=192) varlen attn cos=" << cos << "\n";
    CHECK_TRUE(cos > 0.9999, "MAX_D=256 varlen attn parity <= 0.9999");

    cudaFree(d_qkv);
    cudaFree(d_o);
    cudaFree(d_cu);

    // Also directly verify 2D bilinear pos-embed interpolation (3x3 -> 5x4 non-square grid)
    {
        const int32_t G_src = 3, gh = 5, gw = 4, N_p = gh * gw, Hp = 64;
        std::vector<uint16_t> h_x(static_cast<size_t>(N_p) * Hp);
        std::vector<uint16_t> h_pe(static_cast<size_t>(G_src * G_src) * Hp);
        std::vector<int32_t>  h_cu = {0, N_p};
        std::vector<int32_t>  h_gthw = {1, gh, gw};
        std::vector<int32_t>  h_pos(static_cast<size_t>(N_p) * 2);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = float_to_bf16_bits(dist(rng));
        for (size_t i = 0; i < h_pe.size(); ++i) h_pe[i] = float_to_bf16_bits(dist(rng));
        for (int py = 0; py < gh; ++py) {
            for (int px = 0; px < gw; ++px) {
                h_pos[(py * gw + px) * 2 + 0] = py;
                h_pos[(py * gw + px) * 2 + 1] = px;
            }
        }
        std::vector<float> ref_x(h_x.size());
        for (int tok = 0; tok < N_p; ++tok) {
            const int py = h_pos[tok * 2 + 0], px = h_pos[tok * 2 + 1];
            float sy = std::clamp((py + 0.5f) * (static_cast<float>(G_src) / gh) - 0.5f, 0.0f, static_cast<float>(G_src - 1));
            float sx = std::clamp((px + 0.5f) * (static_cast<float>(G_src) / gw) - 0.5f, 0.0f, static_cast<float>(G_src - 1));
            const int y0 = static_cast<int>(std::floor(sy)), x0 = static_cast<int>(std::floor(sx));
            const int y1 = std::min(y0 + 1, G_src - 1), x1 = std::min(x0 + 1, G_src - 1);
            const float wy1 = sy - y0, wx1 = sx - x0;
            const float w00 = (1 - wy1) * (1 - wx1), w01 = (1 - wy1) * wx1;
            const float w10 = wy1 * (1 - wx1),       w11 = wy1 * wx1;
            for (int c = 0; c < Hp; ++c) {
                float pe = w00 * bf16_bits_to_float(h_pe[(y0 * G_src + x0) * Hp + c]) +
                           w01 * bf16_bits_to_float(h_pe[(y0 * G_src + x1) * Hp + c]) +
                           w10 * bf16_bits_to_float(h_pe[(y1 * G_src + x0) * Hp + c]) +
                           w11 * bf16_bits_to_float(h_pe[(y1 * G_src + x1) * Hp + c]);
                ref_x[tok * Hp + c] = bf16_bits_to_float(h_x[tok * Hp + c]) + pe;
            }
        }
        __nv_bfloat16 *dx = nullptr, *dpe = nullptr;
        int32_t *dcu = nullptr, *dg = nullptr, *dp = nullptr;
        cudaMalloc(&dx, h_x.size() * 2);
        cudaMalloc(&dpe, h_pe.size() * 2);
        cudaMalloc(&dcu, h_cu.size() * 4);
        cudaMalloc(&dg, h_gthw.size() * 4);
        cudaMalloc(&dp, h_pos.size() * 4);
        cudaMemcpy(dx, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dpe, h_pe.data(), h_pe.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dcu, h_cu.data(), h_cu.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dg, h_gthw.data(), h_gthw.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dp, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice);
        kernels::vit_add_2d_abs_pos_embed_kernel<__nv_bfloat16><<<dim3(N_p, 1), 256>>>(
            dx, dpe, dcu, dg, dp, G_src, Hp, 1);
        cudaDeviceSynchronize();
        std::vector<uint16_t> out_bf16(h_x.size());
        cudaMemcpy(out_bf16.data(), dx, out_bf16.size() * 2, cudaMemcpyDeviceToHost);
        std::vector<float> gpu_x(out_bf16.size());
        for (size_t i = 0; i < gpu_x.size(); ++i) gpu_x[i] = bf16_bits_to_float(out_bf16[i]);
        const double pe_cos = cosine_sim(gpu_x, ref_x);
        std::cout << "  -> 2D bilinear abs pos-embed (3x3 -> 5x4) cos=" << pe_cos << "\n";
        CHECK_TRUE(pe_cos > 0.9999, "2D bilinear pos-embed parity <= 0.9999");
        cudaFree(dx); cudaFree(dpe); cudaFree(dcu); cudaFree(dg); cudaFree(dp);
    }
}

int main() {
    test_image_preprocessor();

    // 1. Muse Vision (SigLIP): 2D abs pos-embed (4x4), LayerNorm, GELU_TANH, post_norm, BF16
    {
        CpuSyntheticVit muse;
        muse.arch              = VisionArch::MUSE_VISION;
        muse.H_v               = 192;
        muse.I_v               = 512;
        muse.L                 = 2;
        muse.n_heads           = 3; // head_dim = 64
        muse.patch_size        = 8;
        muse.image_size        = 32; // 4x4 patches
        muse.spatial_merge_size = 1;
        muse.P_mid             = 256;
        muse.H_text            = 256;
        muse.pos_grid_src      = 4; // matches (image_size / patch_size) = 4 (16 rows)
        muse.use_rms_norm      = false;
        muse.use_swiglu        = false;
        muse.use_2d_rope       = false;
        muse.use_abs_pos_embed = true;
        muse.use_post_norm     = true;
        muse.weight_fmt        = QuantFormat::BF16;
        muse.init_random(101);
        run_arch_parity_suite("muse_vision", muse, {{24, 24}, {40, 28}});
    }

    // 2. Pixtral (Mistral): 2D interleaved RoPE, pre_norm, RMSNorm, SwiGLU, patch_merge + projector, FP16 weights!
    {
        CpuSyntheticVit pix;
        pix.arch               = VisionArch::PIXTRAL;
        pix.H_v                = 256;
        pix.I_v                = 512;
        pix.L                  = 2;
        pix.n_heads            = 4; // head_dim = 64
        pix.patch_size         = 8;
        pix.image_size         = 64;
        pix.spatial_merge_size = 2; // 2x2 patch_merge -> 16px multiple
        pix.P_mid              = 256;
        pix.H_text             = 320;
        pix.use_rms_norm       = true;
        pix.use_swiglu         = true;
        pix.use_2d_rope        = true;
        pix.use_abs_pos_embed  = false;
        pix.use_pre_norm       = true;
        pix.use_proj_norm      = true;
        pix.proj_norm_post_merge = false;
        pix.use_patch_merge    = true;
        pix.weight_fmt         = QuantFormat::FP16;
        pix.init_random(202);
        run_arch_parity_suite("pixtral", pix, {{32, 32}, {48, 32}, {32, 64}});
    }

    // 3. Qwen-VL (Qwen3.8/Qwen4): 2D split RoPE, non-pow2 head_dim=72, LayerNorm, GELU_EXACT, 2x2 merger, BF16
    {
        CpuSyntheticVit qvl;
        qvl.arch               = VisionArch::QWEN_VL;
        qvl.H_v                = 288;
        qvl.I_v                = 576;
        qvl.L                  = 2;
        qvl.n_heads            = 4; // head_dim = 72 (non-pow2!)
        qvl.patch_size         = 8;
        qvl.image_size         = 64;
        qvl.spatial_merge_size = 2; // 16px factor
        qvl.P_mid              = 576;
        qvl.H_text             = 384;
        qvl.use_rms_norm       = false;
        qvl.use_swiglu         = false;
        qvl.use_2d_rope        = true;
        qvl.use_abs_pos_embed  = false;
        qvl.use_proj_norm      = true;
        qvl.proj_norm_post_merge = false;
        qvl.weight_fmt         = QuantFormat::BF16;
        qvl.init_random(303);
        run_arch_parity_suite("qwen_vl", qvl, {{64, 64}, {64, 48}, {48, 64}});
    }

    test_flash_attn_maxd256();
    test_pro_review_kernel_regressions();

    if (g_failures == 0) {
        std::cout << "\n[ALL PASS] D4 ViT Kernels + Pure-C++20 Image Preprocessor (all 3 architectures + WIC + DoS guards)\n";
        return 0;
    }
    std::cerr << "\n[FAILED] " << g_failures << " check(s) failed!\n";
    return 1;
}
