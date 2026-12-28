// Pure-CPU C++20 Unit Test for `include/optc/mxfp4_format.hpp` (ZERO CUDA headers!)
// Verifies bit-exact E2M1 + UE8M0 pack/unpack, block-32 rounding, H2 layer mask,
// zero-NaN edge cases, alignment/byte-size helpers, and `.jane` container round-trip.

#include "optc/mxfp4_format.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

static int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                                  \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " " << (msg) << "\n";      \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

#define EXPECT_EQ(a, b, msg)                                                                    \
    do {                                                                                        \
        const auto _a = (a);                                                                    \
        const auto _b = (b);                                                                    \
        if (_a != _b) {                                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " " << (msg)               \
                      << " (got " << static_cast<long long>(_a)                                 \
                      << ", expected " << static_cast<long long>(_b) << ")\n";                  \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

inline float rand_normal(uint32_t& s, float stddev = 1.0f) {
    const float u1 = (std::max)((static_cast<float>(xorshift32(s) & 0xFFFFFFu) + 0.5f) / 16777216.0f, 1e-7f);
    const float u2 = (static_cast<float>(xorshift32(s) & 0xFFFFFFu) + 0.5f) / 16777216.0f;
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2) * stddev;
}

void test_e2m1_codec() {
    // All 16 representable E2M1 nibbles round-trip bit-exact
    for (uint8_t nib = 0; nib < 16; ++nib) {
        const float v = optc::e2m1_decode_nibble(nib);
        const uint8_t re = optc::e2m1_encode_rne(v);
        EXPECT_EQ(re, nib, "E2M1 representable value round-trip");
    }

    // Exact IEEE round-to-nearest-even midpoint tie-breaking
    struct MidCase { float in; uint8_t exp; const char* lbl; };
    const MidCase mids[] = {
        { 0.00f,  0x0u, "+0.0"},
        {-0.00f,  0x8u, "-0.0"},
        { 0.25f,  0x0u, "+0.25 tie -> 0.0 (even)"},
        { 0.251f, 0x1u, "+0.251 -> 0.5"},
        { 0.75f,  0x2u, "+0.75 tie -> 1.0 (even)"},
        { 0.749f, 0x1u, "+0.749 -> 0.5"},
        { 1.25f,  0x2u, "+1.25 tie -> 1.0 (even)"},
        { 1.251f, 0x3u, "+1.251 -> 1.5"},
        { 1.75f,  0x4u, "+1.75 tie -> 2.0 (even)"},
        { 2.50f,  0x4u, "+2.50 tie -> 2.0 (even)"},
        { 2.501f, 0x5u, "+2.501 -> 3.0"},
        { 3.50f,  0x6u, "+3.50 tie -> 4.0 (even)"},
        { 5.00f,  0x6u, "+5.00 tie -> 4.0 (even)"},
        { 5.001f, 0x7u, "+5.001 -> 6.0"},
        { 99.0f,  0x7u, "+99 saturation -> +6.0"},
        {-0.25f,  0x8u, "-0.25 tie -> -0.0"},
        {-0.75f,  0xAu, "-0.75 tie -> -1.0"},
        {-1.75f,  0xCu, "-1.75 tie -> -2.0"},
        {-5.00f,  0xEu, "-5.00 tie -> -4.0"},
        {-99.0f,  0xFu, "-99 saturation -> -6.0"},
        { std::numeric_limits<float>::infinity(),  0x7u, "+Inf -> +6.0"},
        {-std::numeric_limits<float>::infinity(),  0xFu, "-Inf -> -6.0"},
        { std::numeric_limits<float>::quiet_NaN(), 0x0u, "NaN -> +0.0"},
    };
    for (const auto& c : mids) {
        EXPECT_EQ(optc::e2m1_encode_rne(c.in), c.exp, c.lbl);
    }

    // Pair pack / unpack exhaustive across all 256 byte patterns
    for (int lo = 0; lo < 16; ++lo) {
        for (int hi = 0; hi < 16; ++hi) {
            const uint8_t p = optc::e2m1_pack_pair(static_cast<uint8_t>(lo), static_cast<uint8_t>(hi));
            uint8_t u_lo = 0, u_hi = 0;
            optc::e2m1_unpack_pair(p, u_lo, u_hi);
            EXPECT_EQ(u_lo, static_cast<uint8_t>(lo), "pack/unpack lo");
            EXPECT_EQ(u_hi, static_cast<uint8_t>(hi), "pack/unpack hi");
        }
    }
}

void test_ue8m0_codec() {
    // Exhaustive all 256 UE8M0 byte values
    for (int e = 0; e < 256; ++e) {
        const uint8_t eb = static_cast<uint8_t>(e);
        const float sc = optc::ue8m0_to_f32(eb);
        const float inv = optc::ue8m0_inv_to_f32(eb);
        if (e == 255) {
            EXPECT_TRUE(std::isnan(sc), "UE8M0 0xFF must decode to NaN");
            EXPECT_TRUE(std::isnan(inv), "UE8M0 inv 0xFF must decode to NaN");
        } else {
            const float expected_sc = std::ldexp(1.0f, e - 127);
            const float expected_inv = std::ldexp(1.0f, 127 - e);
            EXPECT_TRUE(sc == expected_sc, "UE8M0 forward power-of-two exact match");
            EXPECT_TRUE(inv == expected_inv, "UE8M0 inverse power-of-two exact match");
            const double prod = static_cast<double>(sc) * static_cast<double>(inv);
            EXPECT_TRUE(prod == 1.0, "UE8M0 scale * inv_scale == 1.0");
        }
    }

    // Specific scale selection cases (both CEIL_DIV6 and OCP_FLOOR)
    EXPECT_EQ(optc::ue8m0_from_amax_e2m1(0.0f, optc::Mxfp4ScaleMode::CEIL_DIV6), 0x7Fu, "zero amax -> 1.0f");
    EXPECT_EQ(optc::ue8m0_from_amax_e2m1(6.0f, optc::Mxfp4ScaleMode::CEIL_DIV6), 0x7Fu, "amax=6.0 -> 2^0");
    EXPECT_EQ(optc::ue8m0_from_amax_e2m1(12.0f, optc::Mxfp4ScaleMode::CEIL_DIV6), 0x80u, "amax=12.0 -> 2^1");
    EXPECT_EQ(optc::ue8m0_from_amax_e2m1(6.1f, optc::Mxfp4ScaleMode::CEIL_DIV6), 0x80u, "amax=6.1 -> ceil 2^1");
    EXPECT_EQ(optc::ue8m0_from_amax_e2m1(3.0f, optc::Mxfp4ScaleMode::CEIL_DIV6), 0x7Eu, "amax=3.0 -> 2^-1");
    EXPECT_EQ(optc::ue8m0_from_amax_e2m1(6.0f, optc::Mxfp4ScaleMode::OCP_FLOOR), 0x7Fu, "OCP amax=6.0 -> 2^0");
    EXPECT_EQ(optc::ue8m0_from_amax_e2m1(7.9f, optc::Mxfp4ScaleMode::OCP_FLOOR), 0x7Fu, "OCP amax=7.9 -> 2^0");
    EXPECT_EQ(optc::ue8m0_from_amax_e2m1(8.0f, optc::Mxfp4ScaleMode::OCP_FLOOR), 0x80u, "OCP amax=8.0 -> 2^1");

    // NaN / +/-Inf / extreme overflow / extreme underflow must NEVER emit 0xFF
    EXPECT_EQ(optc::ue8m0_from_amax_e2m1(std::numeric_limits<float>::quiet_NaN()), 0x7Fu, "NaN amax -> 0x7F");
    EXPECT_EQ(optc::ue8m0_from_amax_e2m1(std::numeric_limits<float>::infinity()), 0xFEu, "+Inf amax -> 0xFE");
    EXPECT_EQ(optc::ue8m0_from_amax_e2m1(-5.0f), 0x7Fu, "negative amax -> 0x7F");
    EXPECT_EQ(optc::ue8m0_from_amax_e2m1(std::numeric_limits<float>::max()), 0xFDu, "FLT_MAX/6 -> 2^126 (0xFD, never 0xFF)");
    EXPECT_EQ(optc::ue8m0_from_amax_e2m1(std::numeric_limits<float>::denorm_min()), 0x00u, "denorm_min -> 0x00");

    // Direct ceil helper check
    EXPECT_EQ(optc::ue8m0_from_f32_ceil(1.0f), 0x7Fu, "ceil(1.0) == 127");
    EXPECT_EQ(optc::ue8m0_from_f32_ceil(1.0001f), 0x80u, "ceil(1.0001) == 128");
    EXPECT_EQ(optc::ue8m0_from_f32_ceil(std::ldexp(1.0f, -127)), 0x00u, "ceil(2^-127) == 0");
    EXPECT_EQ(optc::ue8m0_from_f32_ceil(std::ldexp(1.5f, -127)), 0x01u, "ceil(1.5*2^-127) == 1");
    EXPECT_EQ(optc::ue8m0_from_f32_ceil(std::numeric_limits<float>::quiet_NaN()), 0x7Fu, "ceil(NaN) == 0x7F");
}

void test_block32_and_zero_nan_edges() {
    // 1. Exact representable block scaled by 2^-5 -> 0.0 error
    float in_exact[32];
    for (int i = 0; i < 32; ++i) {
        in_exact[i] = optc::e2m1_decode_nibble(static_cast<uint8_t>(i & 15)) * std::ldexp(1.0f, -5);
    }
    uint8_t q4[16]{};
    uint8_t sc = 0;
    float out_exact[32]{};
    optc::quantize_mxfp4_block32(in_exact, q4, sc, optc::Mxfp4ScaleMode::CEIL_DIV6);
    EXPECT_EQ(sc, static_cast<uint8_t>(127 - 5), "exact block scale == 2^-5");
    optc::dequantize_mxfp4_block32(q4, sc, out_exact);
    for (int i = 0; i < 32; ++i) {
        EXPECT_TRUE(out_exact[i] == in_exact[i], "exact representable block must round-trip with 0 error");
    }

    // 2. All-zero block -> finite scale 0x7F, all zero nibbles, exact 0.0 output
    float in_zero[32]{};
    optc::quantize_mxfp4_block32(in_zero, q4, sc);
    EXPECT_EQ(sc, optc::kMxfp4Ue8m0One, "zero block scale == 0x7F");
    for (int i = 0; i < 16; ++i) EXPECT_EQ(q4[i], 0u, "zero block nibbles == 0");
    optc::dequantize_mxfp4_block32(q4, sc, out_exact);
    for (int i = 0; i < 32; ++i) EXPECT_TRUE(out_exact[i] == 0.0f && !std::isnan(out_exact[i]), "zero block deq == 0");

    // 3. All-NaN block -> finite scale 0x7F, zero NaN outputs!
    float in_nan[32];
    for (int i = 0; i < 32; ++i) in_nan[i] = std::numeric_limits<float>::quiet_NaN();
    optc::quantize_mxfp4_block32(in_nan, q4, sc);
    EXPECT_TRUE(sc != optc::kMxfp4Ue8m0Nan, "all-NaN block must not emit 0xFF scale");
    optc::dequantize_mxfp4_block32(q4, sc, out_exact);
    for (int i = 0; i < 32; ++i) EXPECT_TRUE(std::isfinite(out_exact[i]) && out_exact[i] == 0.0f, "all-NaN sanitized to 0");

    // 4. Mixed NaN / +Inf / -Inf / finite block -> finite scale 0xFE, zero NaN/Inf in deq output!
    float in_mix[32]{};
    in_mix[0] = std::numeric_limits<float>::quiet_NaN();
    in_mix[1] = std::numeric_limits<float>::infinity();
    in_mix[2] = -std::numeric_limits<float>::infinity();
    in_mix[3] = 2.0f;
    optc::quantize_mxfp4_block32(in_mix, q4, sc);
    EXPECT_EQ(sc, optc::kMxfp4Ue8m0MaxFp32Safe, "Inf-containing block saturates to FP32-safe 0xFC");
    optc::dequantize_mxfp4_block32(q4, sc, out_exact);
    for (int i = 0; i < 32; ++i) EXPECT_TRUE(std::isfinite(out_exact[i]), "mixed NaN/Inf block must deq finite");
    EXPECT_TRUE(out_exact[0] == 0.0f, "NaN element maps to 0.0");
    EXPECT_TRUE(out_exact[1] > 0.0f, "+Inf element saturates positive");
    EXPECT_TRUE(out_exact[2] < 0.0f, "-Inf element saturates negative");

    // 5. Extreme exponent blocks (2^-100 and 2^+100)
    float in_tiny[32], in_huge[32];
    for (int i = 0; i < 32; ++i) {
        in_tiny[i] = std::ldexp(1.5f, -100) * ((i & 1) ? -1.0f : 1.0f);
        in_huge[i] = std::ldexp(3.0f, +100) * ((i & 1) ? -1.0f : 1.0f);
    }
    optc::quantize_mxfp4_block32(in_tiny, q4, sc);
    EXPECT_TRUE(sc != optc::kMxfp4Ue8m0Nan, "tiny scale finite");
    optc::dequantize_mxfp4_block32(q4, sc, out_exact);
    for (int i = 0; i < 32; ++i) EXPECT_TRUE(out_exact[i] == in_tiny[i], "2^-100 exact round-trip");

    optc::quantize_mxfp4_block32(in_huge, q4, sc);
    EXPECT_TRUE(sc != optc::kMxfp4Ue8m0Nan, "huge scale finite");
    optc::dequantize_mxfp4_block32(q4, sc, out_exact);
    for (int i = 0; i < 32; ++i) EXPECT_TRUE(out_exact[i] == in_huge[i], "2^+100 exact round-trip");

    // 6. Random Gaussian matrix quantize/dequantize parity
    uint32_t rng = 0xDEADBEEFu;
    constexpr size_t R = 64, C = 256;
    std::vector<float> mat(R * C), deq(R * C);
    for (auto& v : mat) v = rand_normal(rng, 0.25f);
    std::vector<uint8_t> mq4(static_cast<size_t>(optc::mxfp4_q4_bytes(R, C)));
    std::vector<uint8_t> msc(static_cast<size_t>(optc::mxfp4_scale_bytes(R, C)));
    optc::quantize_mxfp4_matrix_f32(mat.data(), R, C, mq4.data(), msc.data(), optc::Mxfp4ScaleMode::CEIL_DIV6);
    for (uint8_t s : msc) EXPECT_TRUE(s != optc::kMxfp4Ue8m0Nan, "matrix has zero 0xFF scales");
    optc::dequantize_mxfp4_matrix_f32(mq4.data(), msc.data(), R, C, deq.data());

    double num = 0.0, den = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < mat.size(); ++i) {
        const double d = static_cast<double>(deq[i]) - static_cast<double>(mat[i]);
        num += d * d;
        den += static_cast<double>(mat[i]) * static_cast<double>(mat[i]);
        dot += static_cast<double>(deq[i]) * static_cast<double>(mat[i]);
        n1 += static_cast<double>(deq[i]) * static_cast<double>(deq[i]);
        n2 += static_cast<double>(mat[i]) * static_cast<double>(mat[i]);
    }
    const double rel_l2 = std::sqrt(num / den);
    const double cos = dot / (std::sqrt(n1) * std::sqrt(n2));
    EXPECT_TRUE(rel_l2 < 0.22 && cos > 0.97, "Gaussian matrix MXFP4 accuracy");
}

void test_alignment_and_size_helpers() {
    EXPECT_TRUE(optc::mxfp4_is_valid_k(32), "K=32 valid");
    EXPECT_TRUE(optc::mxfp4_is_valid_k(3072), "Mistral 5 Nano H=3072 valid");
    EXPECT_TRUE(optc::mxfp4_is_tc_aligned_k(3072), "H=3072 TC aligned (3072%128==0)");
    EXPECT_TRUE(optc::mxfp4_is_tc_aligned_k(768), "Mistral 5 Nano latent=768 TC aligned");
    EXPECT_TRUE(optc::mxfp4_is_tc_aligned_k(4096), "Mistral 5 Nano inter=4096 TC aligned");
    EXPECT_TRUE(!optc::mxfp4_is_valid_k(0), "K=0 invalid");
    EXPECT_TRUE(!optc::mxfp4_is_valid_k(48), "K=48 invalid");

    // Mistral 5 Nano 95B 512E w1: [512, 4096, 768]
    const uint64_t q4_b = optc::mxfp4_moe_q4_bytes(512, 4096, 768);
    const uint64_t sc_b = optc::mxfp4_moe_scale_bytes(512, 4096, 768);
    EXPECT_EQ(q4_b, 512ULL * 4096ULL * 384ULL, "512E w1 q4 bytes");
    EXPECT_EQ(sc_b, 512ULL * 4096ULL * 24ULL, "512E w1 scale bytes");
    EXPECT_EQ(optc::mxfp4_align_up(1), 256ULL, "align_up(1) == 256");
    EXPECT_EQ(optc::mxfp4_align_up(256), 256ULL, "align_up(256) == 256");
    EXPECT_EQ(optc::mxfp4_align_up(257), 512ULL, "align_up(257) == 512");
}

void test_h2_protection_and_metadata() {
    auto h2 = optc::H2ProtectionConfig::mistral5_nano_default();
    EXPECT_TRUE(h2.enabled, "Mistral 5 Nano H2 enabled");
    EXPECT_EQ(h2.protected_layer_count(), 4, "L0, L1, L38, L39 protected");
    EXPECT_TRUE(h2.is_layer_protected(0) && h2.is_layer_protected(1), "L0..L1 protected");
    EXPECT_TRUE(!h2.is_layer_protected(2) && !h2.is_layer_protected(37), "L2..L37 unprotected");
    EXPECT_TRUE(h2.is_layer_protected(38) && h2.is_layer_protected(39), "L38..L39 protected");

    // High-bitmask layer >= 64
    h2.set_layer_protected(77, true);
    EXPECT_TRUE(h2.is_layer_protected(77), "Layer 77 bitmask set");
    EXPECT_EQ(h2.protected_layer_count(), 5, "popcount across lo+hi == 5");
    h2.set_layer_protected(77, false);
    EXPECT_TRUE(!h2.is_layer_protected(77), "Layer 77 bitmask cleared");

    // Tensor protection routing
    EXPECT_TRUE(h2.should_protect_tensor("embed_tokens.weight"), "embed protected");
    EXPECT_TRUE(h2.should_protect_tensor("lm_head.weight"), "lm_head protected");
    EXPECT_TRUE(h2.should_protect_tensor("layers.10.ffn.gate.weight"), "router protected");
    EXPECT_TRUE(h2.should_protect_tensor("layers.10.attention_norm.weight"), "norm protected");
    EXPECT_TRUE(h2.should_protect_tensor("layers.0.mixer.q_proj.weight"), "L0 attn protected");
    EXPECT_TRUE(h2.should_protect_tensor("layers.39.ffn.w1.weight"), "L39 dense FFN protected");
    EXPECT_TRUE(!h2.should_protect_tensor("layers.10.mixer.q_proj.weight"), "L10 attn -> MXFP4");
    EXPECT_TRUE(!h2.should_protect_tensor("layers.1.ffn.experts_w1.weight"), "L1 MoE experts -> MXFP4 by default");

    // Full Mxfp4ContainerMeta JSON serialize -> parse round-trip
    optc::Mxfp4ContainerMeta meta;
    meta.model_name = "Mistral-5-Nano-95B-MXFP4";
    meta.arch_family = "nemochonk_latent_moe";
    meta.n_layers = 40;
    meta.hidden_size = 3072;
    meta.n_experts = 512;
    meta.moe_intermediate = 4096;
    meta.moe_latent_dim = 768;
    meta.h2 = h2;
    meta.total_mxfp4_tensors = 320;
    meta.total_protected_tensors = 96;

    const std::string js = meta.to_json();
    optc::Mxfp4ContainerMeta parsed;
    std::string err;
    EXPECT_TRUE(optc::Mxfp4ContainerMeta::from_json_str(js, parsed, err), "Mxfp4ContainerMeta JSON round-trip: " + err);
    EXPECT_EQ(parsed.hidden_size, 3072, "parsed hidden_size");
    EXPECT_EQ(parsed.n_experts, 512, "parsed n_experts");
    EXPECT_EQ(parsed.h2.protected_layer_count(), 4, "parsed H2 layer count");
    EXPECT_TRUE(parsed.h2.is_layer_protected(0) && parsed.h2.is_layer_protected(39), "parsed H2 edges");
    EXPECT_EQ(parsed.total_mxfp4_tensors, 320ULL, "parsed total_mxfp4_tensors");

    // Container write/read round-trip via OptcWriter / OptcReader
    const auto tmp_path = std::filesystem::temp_directory_path() / "test_mxfp4_ue8m0_cpu_roundtrip.jane";
    std::vector<float> w(64 * 128, 0.0f);
    for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<float>((static_cast<int>(i % 13) - 6)) * 0.25f;
    std::vector<uint8_t> q4(64 * 64), sc(64 * 4);
    optc::quantize_mxfp4_matrix_f32(w.data(), 64, 128, q4.data(), sc.data());

    optc::OptcWriter wr;
    wr.add_tensor("layers.2.mixer.q_proj.q4", optc::mxfp4_quant_format(), {64u, 64u}, q4.data(), q4.size());
    wr.add_tensor("layers.2.mixer.q_proj.scales", optc::mxfp4_quant_format(), {64u, 4u}, sc.data(), sc.size());
    wr.write(tmp_path.string(), js);

    {
        optc::OptcReader rd(tmp_path.string());
        EXPECT_TRUE(rd.has("layers.2.mixer.q_proj.q4"), "reader has q4");
        EXPECT_TRUE(rd.has("layers.2.mixer.q_proj.scales"), "reader has scales");
        EXPECT_TRUE(optc::is_mxfp4_format(static_cast<optc::QuantFormat>(rd.entry("layers.2.mixer.q_proj.q4").format)),
                    "entry format == MXFP4_UE8M0_G32 (12)");
        const auto got_q4 = rd.read_tensor("layers.2.mixer.q_proj.q4", true);
        const auto got_sc = rd.read_tensor("layers.2.mixer.q_proj.scales", true);
        EXPECT_TRUE(got_q4 == q4, "q4 bytes exact");
        EXPECT_TRUE(got_sc == sc, "scales bytes exact");
        optc::Mxfp4ContainerMeta meta_rd;
        std::string err2;
        EXPECT_TRUE(optc::Mxfp4ContainerMeta::from_json_str(rd.metadata_json(), meta_rd, err2), "reader metadata parse");
    }
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
}

int verify_external_jane(const std::string& path) {
    optc::OptcReader rd(path);
    optc::Mxfp4ContainerMeta meta;
    std::string err;
    if (!optc::Mxfp4ContainerMeta::from_json_str(rd.metadata_json(), meta, err)) {
        std::cerr << "[FAIL] Metadata parse failed for " << path << ": " << err << "\n";
        return 1;
    }
    int n_mxfp4 = 0;
    for (const auto& e : rd.entries()) {
        std::string name(e.name, ::strnlen(e.name, sizeof(e.name)));
        const auto buf = rd.read_tensor(name, /*verify_checksum=*/true);
        if (optc::is_mxfp4_format(static_cast<optc::QuantFormat>(e.format)) &&
            name.size() > 7 && name.compare(name.size() - 7, 7, ".scales") == 0) {
            ++n_mxfp4;
            for (uint8_t s : buf) {
                if (s == optc::kMxfp4Ue8m0Nan) {
                    std::cerr << "[FAIL] Found 0xFF NaN scale in " << name << "\n";
                    return 1;
                }
            }
        }
    }
    std::cout << "[PASS] C++ OptcReader verified " << path
              << " (" << rd.entries().size() << " tensors, " << n_mxfp4
              << " MXFP4 scale tensors, h2_enabled=" << (meta.h2.enabled ? "true" : "false")
              << ", protected_layers=" << meta.h2.protected_layer_count() << ", 0 NaN scales)\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--verify-jane") {
        return verify_external_jane(argv[2]);
    }
    test_e2m1_codec();
    test_ue8m0_codec();
    test_block32_and_zero_nan_edges();
    test_alignment_and_size_helpers();
    test_h2_protection_and_metadata();

    if (g_failures > 0) {
        std::cerr << "[FAIL] test_mxfp4_ue8m0_cpu: " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "[PASS] test_mxfp4_ue8m0_cpu: ALL checks passed "
              << "(E2M1 RNE + 256 UE8M0 + block32 zero/NaN/Inf/extreme + H2 128L mask + .jane round-trip)\n";
    return 0;
}
