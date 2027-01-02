// Pure C++20 L0 unit test for ModelShape multi-arch contract, json_mini.hpp strict RFC 8259 parser,
// and parse_jane_metadata() v1/v2 round-trips.

#include "optc/json_mini.hpp"
#include "optc/chat_template.hpp"
#include "optc/model_metadata.hpp"
#include "optc/model_shape.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace optc;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, \
                         #cond);                                                         \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

template <typename Fn>
static void expect_throws_invalid_arg(Fn&& fn, const char* label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) {
        std::fprintf(stderr, "[FAIL] Expected std::invalid_argument for: %s\n", label);
        std::abort();
    }
}

static bool shapes_equal(const ModelShape& a, const ModelShape& b) {
    if (a.name != b.name) return false;
    if (a.arch_family != b.arch_family) return false;
    if (a.tokenizer_type != b.tokenizer_type) return false;
    if (a.chat_template != b.chat_template) return false;
    if (a.norm_type != b.norm_type) return false;
    if (a.act_type != b.act_type) return false;
    if (a.n_layers != b.n_layers) return false;
    if (a.hidden_size != b.hidden_size) return false;
    if (a.vocab_size != b.vocab_size) return false;
    if (a.hc_count != b.hc_count) return false;
    if (a.hc_lowrank != b.hc_lowrank) return false;
    if (a.n_experts != b.n_experts) return false;
    if (a.moe_intermediate != b.moe_intermediate) return false;
    if (a.shared_intermediate != b.shared_intermediate) return false;
    if (a.dense_intermediate != b.dense_intermediate) return false;
    for (int i = 0; i < a.n_layers; ++i) {
        if (a.layer_types[i] != b.layer_types[i]) return false;
        if (a.layer_top_k[i] != b.layer_top_k[i]) return false;
    }
    if (a.gdn_k_heads != b.gdn_k_heads) return false;
    if (a.gdn_v_heads != b.gdn_v_heads) return false;
    if (a.gdn_head_dim != b.gdn_head_dim) return false;
    if (a.qsa_q_heads != b.qsa_q_heads) return false;
    if (a.qsa_kv_heads != b.qsa_kv_heads) return false;
    if (a.qsa_head_dim != b.qsa_head_dim) return false;
    if (a.swa_window != b.swa_window) return false;
    if (a.qk_norm_scaleless != b.qk_norm_scaleless) return false;
    if (a.attn_output_gate != b.attn_output_gate) return false;
    if (a.idx_n_heads != b.idx_n_heads) return false;
    if (a.idx_head_dim != b.idx_head_dim) return false;
    if (a.idx_compress_ratio != b.idx_compress_ratio) return false;
    if (a.idx_budget != b.idx_budget) return false;
    if (a.rope_rot_dim != b.rope_rot_dim) return false;
    if (std::fabs(a.rope_theta - b.rope_theta) > 1e-2f) return false;
    if (a.output_gate != b.output_gate) return false;
    if (a.hnorm_scope != b.hnorm_scope) return false;
    if (std::fabs(a.rms_norm_eps - b.rms_norm_eps) > 1e-10f) return false;
    if (std::fabs(a.post_norm_eps - b.post_norm_eps) > 1e-12f) return false;
    if (a.sandwich_norms != b.sandwich_norms) return false;
    if (a.embed_norm_scaleless != b.embed_norm_scaleless) return false;
    if (std::fabs(a.qk_scale_factor - b.qk_scale_factor) > 1e-4f) return false;
    if (std::fabs(a.output_multiplier - b.output_multiplier) > 1e-6f) return false;
    if (std::fabs(a.final_logit_softcapping - b.final_logit_softcapping) > 1e-4f) return false;
    if (a.ple_layer_idx != b.ple_layer_idx) return false;
    if (a.ple_embed_dim != b.ple_embed_dim) return false;
    if (a.ple_conv_dilation != b.ple_conv_dilation) return false;
    if (a.ple_ngram_size != b.ple_ngram_size) return false;
    if (a.ple_heads_per_ngram != b.ple_heads_per_ngram) return false;
    if (a.ple_ng3_heads != b.ple_ng3_heads) return false;
    if (a.ple_ng3_head_dim != b.ple_ng3_head_dim) return false;
    if (a.ple_ng3_row_bytes != b.ple_ng3_row_bytes) return false;
    if (a.drafter_layers != b.drafter_layers) return false;
    if (a.drafter_hidden != b.drafter_hidden) return false;
    if (a.drafter_n_experts != b.drafter_n_experts) return false;
    if (a.tap_layers != b.tap_layers) return false;
    if (a.bos_token_id != b.bos_token_id) return false;
    if (a.pad_token_id != b.pad_token_id) return false;
    if (a.eos_token_ids != b.eos_token_ids) return false;
    if (a.expert_tier != b.expert_tier) return false;
    if (a.ple_store != b.ple_store) return false;
    if (a.expert_quant != b.expert_quant) return false;
    if (a.dense_quant != b.dense_quant) return false;
    if (a.lm_head_quant != b.lm_head_quant) return false;
    if (a.residual_x_dtype != b.residual_x_dtype) return false;
    if (a.kv_page_tokens != b.kv_page_tokens) return false;
    if (a.max_context_tokens != b.max_context_tokens) return false;
    return true;
}

static void test_presets() {
    // 1. Qwen4-35B-A3B (adaptive & top4)
    {
        ModelShape s = ModelShape::qwen4_35b_a3b(true);
        CHECK(s.arch_family == ArchFamily::QWEN4_EXP);
        CHECK(s.tokenizer_type == "qwen4_bpe");
        CHECK(s.chat_template == "qwen4");
        CHECK(s.norm_type == NormType::ONE_PLUS_W);
        CHECK(s.act_type == ActType::SWIGLU);
        CHECK(s.n_layers == 40);
        CHECK(s.hidden_size == 2048);
        CHECK(s.vocab_size == 248320);
        CHECK(s.hc_count == 4);
        CHECK(s.hc_lowrank == 256);
        CHECK(s.n_experts == 256);
        CHECK(s.moe_intermediate == 512);
        CHECK(s.shared_intermediate == 512);
        CHECK(s.dense_intermediate == 0);
        CHECK(s.num_qsa_layers() == 10);
        CHECK(s.tap_layers.empty());
        CHECK((s.eos_token_ids == std::vector<int32_t>{248046, 248044}));
        for (int i = 0; i < 40; ++i) {
            CHECK(s.layer_types[i] == (((i + 1) % 4 == 0) ? LayerType::QSA : LayerType::GDN));
            CHECK(s.layer_top_k[i] == (i < 16 ? 6 : 4));
        }

        ModelShape s4 = ModelShape::qwen4_35b_a3b(false);
        CHECK(std::fabs(s4.avg_top_k() - 4.0) < 1e-9);
    }

    // 2. Flash-Next-125B — verify ArchFamily::FLASH_NEXT_EXL3, ple_layer_idx=1 & all fixed fields
    {
        ModelShape fn = ModelShape::flash_next_125b();
        CHECK(fn.arch_family == ArchFamily::FLASH_NEXT_EXL3);
        CHECK(fn.n_layers == 48);
        CHECK(fn.hidden_size == 2560);
        CHECK(fn.hc_count == 4);
        CHECK(fn.hc_lowrank == 320);
        CHECK(fn.moe_intermediate == 640);
        CHECK(fn.shared_intermediate == 640);
        CHECK(fn.n_experts == 512);
        CHECK(fn.gdn_k_heads == 16);
        CHECK(fn.gdn_v_heads == 48);
        CHECK(fn.qsa_q_heads == 24);
        CHECK(fn.qsa_kv_heads == 2);
        CHECK(fn.ple_layer_idx == 1);
        CHECK(fn.ple_embed_dim == 2560);
        CHECK(fn.ple_ng3_heads == 16);
        CHECK(fn.ple_ng3_head_dim == 160);
        CHECK(fn.ple_ng3_row_bytes == 62);
        CHECK((fn.tap_layers == std::vector<int>{5, 15, 25, 35, 45}));
        CHECK(fn.max_context_tokens == 262144);
        for (int i = 0; i < 48; ++i) {
            CHECK(fn.layer_top_k[i] == 10);
            CHECK(fn.layer_types[i] == (((i + 1) % 4 == 0) ? LayerType::QSA : LayerType::GDN));
        }
        CHECK(std::fabs(fn.avg_top_k() - 10.0) < 1e-9);
        CHECK(fn.num_gdn_layers() == 36);
        CHECK(fn.num_qsa_layers() == 12);
    }

    // 3. Muse-Glimmer-1.5-30B (DENSE_HYBRID — 100% verified ground-truth preset)
    {
        ModelShape mg = ModelShape::muse_glimmer_30b();
        CHECK(mg.arch_family == ArchFamily::DENSE_HYBRID);
        CHECK(mg.tokenizer_type == "muse_bpe");
        CHECK(mg.chat_template == "muse");
        CHECK(mg.norm_type == NormType::ONE_PLUS_W);
        CHECK(mg.act_type == ActType::SWIGLU);
        CHECK(mg.n_layers == 52);
        CHECK(mg.hidden_size == 6656);
        CHECK(mg.dense_intermediate == 19968);
        CHECK(mg.vocab_size == 202048);
        CHECK(mg.swa_window == 2048);
        CHECK(mg.qsa_q_heads == 32);
        CHECK(mg.qsa_kv_heads == 2);
        CHECK(mg.qsa_head_dim == 128);
        CHECK(mg.rope_rot_dim == 128);
        CHECK(std::fabs(mg.rope_theta - 500000.0f) < 1e-2f);
        CHECK(mg.hc_count == 1);
        CHECK(mg.hc_lowrank == 0);
        CHECK(mg.n_experts == 0);
        CHECK(mg.moe_intermediate == 0);
        CHECK(mg.shared_intermediate == 0);
        CHECK(mg.gdn_head_dim == 0);
        CHECK(mg.idx_head_dim == 0);
        CHECK(mg.qk_norm_scaleless == true);
        CHECK(mg.attn_output_gate == true);
        CHECK(mg.output_gate == OutputGateType::SIGMOID);
        CHECK(std::fabs(mg.rms_norm_eps - 1e-5f) < 1e-10f);
        CHECK(std::fabs(mg.post_norm_eps - 1e-8f) < 1e-12f);
        CHECK(mg.sandwich_norms == true);
        CHECK(mg.embed_norm_scaleless == true);
        CHECK(std::fabs(mg.qk_scale_factor - 3.87f) < 1e-4f);
        CHECK(std::fabs(mg.output_multiplier - 0.19611613513818404f) < 1e-6f);
        CHECK(std::fabs(mg.final_logit_softcapping - 20.0f) < 1e-4f);
        CHECK(mg.bos_token_id == 200000);
        CHECK(mg.pad_token_id == 200018);
        CHECK((mg.eos_token_ids == std::vector<int32_t>{200001, 200008}));
        CHECK(mg.dense_quant == QuantFormat::NVFP4_UE4M3_G16);
        CHECK(mg.lm_head_quant == QuantFormat::NVFP4_UE4M3_G16);
        CHECK((mg.tap_layers == std::vector<int>{1, 13, 25, 37, 49}));
        CHECK(mg.num_swa_layers() == 39);
        CHECK(mg.num_global_nope_layers() == 13);
        CHECK(mg.num_qsa_layers() == 0);
        for (int i = 0; i < 52; ++i) {
            CHECK(mg.layer_types[i] == (((i + 1) % 4 == 0) ? LayerType::GLOBAL_NOPE : LayerType::SWA));
            CHECK(mg.layer_top_k[i] == 0);
        }
    }

    // 4. NEMOCHONK_LATENT_MOE valid shape
    {
        ModelShape nc;
        nc.name = "Latent-MoE-Test";
        nc.arch_family = ArchFamily::NEMOCHONK_LATENT_MOE;
        nc.act_type = ActType::CLAMPED_RELU2;
        nc.n_layers = 4;
        nc.hidden_size = 512;
        nc.vocab_size = 262144;
        nc.hc_count = 3;
        nc.hc_lowrank = 0;
        nc.n_experts = 64;
        nc.moe_intermediate = 256;
        nc.shared_intermediate = 256;
        nc.gdn_head_dim = 0; // No GDN layers -> skipped!
        nc.qsa_q_heads = 16;
        nc.qsa_kv_heads = 2;
        nc.qsa_head_dim = 128;
        nc.idx_head_dim = 128;
        for (int i = 0; i < 4; ++i) {
            nc.layer_types[i] = LayerType::GDP;
            nc.layer_top_k[i] = 4;
        }
        nc.validate();
    }

    std::printf("[PASS] ModelShape presets (qwen4_35b_a3b, flash_next_125b, muse_glimmer_30b, nemochonk)\n");
}

static void test_negative_validate() {
    // Bad hc_count per arch_family
    {
        auto s = ModelShape::qwen4_35b_a3b(true);
        s.hc_count = 1;
        expect_throws_invalid_arg([&] { s.validate(); }, "QWEN4_EXP hc_count=1");
    }
    {
        auto s = ModelShape::muse_glimmer_30b();
        s.hc_count = 4;
        expect_throws_invalid_arg([&] { s.validate(); }, "DENSE_HYBRID hc_count=4");
    }
    {
        auto s = ModelShape::muse_glimmer_30b();
        s.hc_lowrank = 64;
        expect_throws_invalid_arg([&] { s.validate(); }, "DENSE_HYBRID hc_lowrank!=0");
    }
    {
        auto s = ModelShape::muse_glimmer_30b();
        s.dense_intermediate = 0;
        expect_throws_invalid_arg([&] { s.validate(); }, "DENSE_HYBRID dense_intermediate=0");
    }
    {
        auto s = ModelShape::muse_glimmer_30b();
        s.dense_intermediate = 100; // Not multiple of 64
        expect_throws_invalid_arg([&] { s.validate(); }, "DENSE_HYBRID dense_intermediate%64!=0");
    }
    {
        auto s = ModelShape::muse_glimmer_30b();
        s.swa_window = 0;
        expect_throws_invalid_arg([&] { s.validate(); }, "SWA with swa_window=0");
    }
    {
        auto s = ModelShape::muse_glimmer_30b();
        s.tap_layers = {1, 52}; // Out of bounds
        expect_throws_invalid_arg([&] { s.validate(); }, "tap_layers out of bounds");
    }
    {
        auto s = ModelShape::qwen4_35b_a3b(true);
        s.arch_family = ArchFamily::NEMOCHONK_LATENT_MOE;
        s.hc_count = 4; // Must be 3
        expect_throws_invalid_arg([&] { s.validate(); }, "NEMOCHONK hc_count!=3");
    }
    {
        auto s = ModelShape::qwen4_35b_a3b(true);
        s.gdn_head_dim = 0;
        expect_throws_invalid_arg([&] { s.validate(); }, "GDN layer with gdn_head_dim=0");
    }
    {
        auto s = ModelShape::qwen4_35b_a3b(true);
        s.idx_head_dim = 0;
        expect_throws_invalid_arg([&] { s.validate(); }, "QSA layer with idx_head_dim=0");
    }
    {
        auto s = ModelShape::qwen4_35b_a3b(true);
        s.moe_intermediate = 0;
        expect_throws_invalid_arg([&] { s.validate(); }, "MoE with moe_intermediate=0");
    }
    {
        auto s = ModelShape::qwen4_35b_a3b(true);
        s.layer_top_k[5] = 0;
        expect_throws_invalid_arg([&] { s.validate(); }, "MoE layer_top_k=0");
    }
    {
        auto s = ModelShape::qwen4_35b_a3b(true);
        s.n_layers = 0;
        expect_throws_invalid_arg([&] { s.validate(); }, "n_layers=0");
    }
    {
        auto s = ModelShape::qwen4_35b_a3b(true);
        s.hidden_size = 2000; // Not multiple of 64
        expect_throws_invalid_arg([&] { s.validate(); }, "hidden_size%64!=0");
    }
    {
        auto s = ModelShape::muse_glimmer_30b();
        s.rms_norm_eps = 0.0f;
        expect_throws_invalid_arg([&] { s.validate(); }, "rms_norm_eps=0");
    }
    {
        auto s = ModelShape::muse_glimmer_30b();
        s.post_norm_eps = -1e-8f;
        expect_throws_invalid_arg([&] { s.validate(); }, "post_norm_eps<0");
    }
    {
        auto s = ModelShape::muse_glimmer_30b();
        s.qk_scale_factor = 0.0f;
        expect_throws_invalid_arg([&] { s.validate(); }, "qk_scale_factor=0");
    }
    {
        auto s = ModelShape::muse_glimmer_30b();
        s.output_multiplier = 0.0f;
        expect_throws_invalid_arg([&] { s.validate(); }, "output_multiplier=0");
    }
    {
        auto s = ModelShape::muse_glimmer_30b();
        s.final_logit_softcapping = -1.0f;
        expect_throws_invalid_arg([&] { s.validate(); }, "final_logit_softcapping<0");
    }

    std::printf("[PASS] ModelShape::validate() negative checks (19/19 threw std::invalid_argument)\n");
}

static void test_json_mini_strict() {
    JsonVal v;

    // 1. Scientific notation must NEVER populate u64 (P1-4: 1e7 -> u64=0, has_u64=false, num=1e7)
    CHECK(parse_json_root_public("1e7", v));
    CHECK(v.kind == JsonVal::JNum);
    CHECK(std::fabs(v.num - 10000000.0) < 1e-6);
    CHECK(!v.has_u64 && v.u64 == 0);
    CHECK(v.str == "1e7");

    CHECK(parse_json_root_public("1.5e-3", v));
    CHECK(v.kind == JsonVal::JNum && !v.has_u64 && v.u64 == 0);
    CHECK(std::fabs(v.num - 0.0015) < 1e-12);

    CHECK(parse_json_root_public("3.14", v));
    CHECK(v.kind == JsonVal::JNum && !v.has_u64 && v.u64 == 0);

    CHECK(parse_json_root_public("-42", v));
    CHECK(v.kind == JsonVal::JNum && !v.has_u64 && v.u64 == 0 && v.num == -42.0);

    // 2. Non-negative integers populate u64 exactly up to UINT64_MAX
    CHECK(parse_json_root_public("0", v));
    CHECK(v.kind == JsonVal::JNum && v.has_u64 && v.u64 == 0 && v.num == 0.0);

    CHECK(parse_json_root_public("0.0", v));
    CHECK(v.kind == JsonVal::JNum && !v.has_u64 && v.u64 == 0 && v.num == 0.0);

    CHECK(parse_json_root_public("-0.0", v));
    CHECK(v.kind == JsonVal::JNum && !v.has_u64 && v.u64 == 0 && v.num == 0.0);

    CHECK(parse_json_root_public("18446744073709551615", v));
    CHECK(v.kind == JsonVal::JNum && v.has_u64 && v.u64 == (std::numeric_limits<uint64_t>::max)());

    // 3. uint64_t overflow (2^64) must NOT silently clamp to UINT64_MAX!
    CHECK(parse_json_root_public("18446744073709551616", v));
    CHECK(v.kind == JsonVal::JNum && !v.has_u64 && v.u64 == 0);
    CHECK(std::isfinite(v.num) && v.num > 1.84e19);

    // 4. strtod ERANGE overflow must be rejected
    CHECK(!parse_json_root_public("1e309", v));
    CHECK(!parse_json_root_public("-1e309", v));
    CHECK(!parse_json_root_public("1e9999", v));

    // 5. Reject C99 hex floats, leading zeros, malformed numbers
    CHECK(!parse_json_root_public("0x10", v));
    CHECK(!parse_json_root_public("0X1p4", v));
    CHECK(!parse_json_root_public("0123", v));
    CHECK(!parse_json_root_public("-01", v));
    CHECK(!parse_json_root_public("00", v));
    CHECK(!parse_json_root_public("+5", v));
    CHECK(!parse_json_root_public(".5", v));
    CHECK(!parse_json_root_public("1.", v));
    CHECK(!parse_json_root_public("1e", v));
    CHECK(!parse_json_root_public("1e+", v));
    CHECK(!parse_json_root_public("1.2.3", v));
    CHECK(!parse_json_root_public("NaN", v));
    CHECK(!parse_json_root_public("Infinity", v));
    CHECK(!parse_json_root_public("-Infinity", v));
    CHECK(!parse_json_root_public("[0x10]", v));
    CHECK(!parse_json_root_public("{\"a\":0123}", v));

    // 6. Reject unescaped control chars (< 0x20)
    CHECK(!parse_json_root_public("\"line1\nline2\"", v));
    CHECK(!parse_json_root_public("\"tab\there\"", v));
    CHECK(!parse_json_root_public("\"ctrl\x01x\"", v));
    {
        std::string with_nul("\"a", 2);
        with_nul.push_back('\0');
        with_nul += "b\"";
        CHECK(!parse_json_root_public(with_nul, v));
    }

    // 7. Reject invalid escapes & truncated \uXXXX
    CHECK(!parse_json_root_public("\"\\a\"", v));
    CHECK(!parse_json_root_public("\"\\x41\"", v));
    CHECK(!parse_json_root_public("\"\\'\"", v));
    CHECK(!parse_json_root_public("\"\\u123\"", v));
    CHECK(!parse_json_root_public("\"\\uZZZZ\"", v));
    CHECK(!parse_json_root_public("\"\\", v));

    // 8. UTF-16 surrogates: reject lone high/low surrogates, accept valid surrogate pairs
    CHECK(!parse_json_root_public("\"\\uD83D\"", v));           // lone high surrogate
    CHECK(!parse_json_root_public("\"\\uD83Dabc\"", v));        // high surrogate followed by ASCII
    CHECK(!parse_json_root_public("\"\\uD83D\\u0041\"", v));    // high surrogate + non-low escape
    CHECK(!parse_json_root_public("\"\\uD83D\\uD83D\"", v));    // high + high
    CHECK(!parse_json_root_public("\"\\uDE00\"", v));           // lone low surrogate
    CHECK(!parse_json_root_public("\"\\uDC00\"", v));           // lone low surrogate boundary

    CHECK(parse_json_root_public("\"\\uD83D\\uDE00\"", v));     // U+1F600 grinning face
    CHECK(v.kind == JsonVal::JStr && v.str == "\xF0\x9F\x98\x80");

    CHECK(parse_json_root_public("\"\\\"\\\\\\/\\b\\f\\n\\r\\t\\u0041\"", v));
    CHECK(v.kind == JsonVal::JStr && v.str == "\"\\/\b\f\n\r\tA");

    // 9. Round-trip serialization
    CHECK(parse_json_root_public(R"({"k":[true,false,null,42,1e7,"hi"]})", v));
    std::string ser = json_val_to_string(v);
    JsonVal v2;
    CHECK(parse_json_root_public(ser, v2));
    CHECK(json_val_to_string(v2) == ser);

    // 10. Depth limit & trailing garbage
    {
        std::string deep(kMaxJsonDepth + 5, '[');
        deep.append(kMaxJsonDepth + 5, ']');
        CHECK(!parse_json_root_public(deep, v));
    }
    CHECK(!parse_json_root_public("{} extra", v));
    CHECK(!parse_json_root_public("true1", v));

    std::printf("[PASS] json_mini.hpp strict RFC 8259 parser & P1-4 edge cases\n");
}

static void test_metadata_v1_and_v2() {
    // 1. v1 legacy fallbacks (100% bit-identical to legacy shape_from_metadata)
    {
        auto m6 = parse_jane_metadata(R"({"arch":"qwen4_mini_m6","optc_version":1})");
        CHECK(m6.schema_version == 1);
        CHECK(m6.shape.name == "Qwen4-Mini-M6");
        CHECK(m6.shape.n_layers == 4 && m6.shape.hidden_size == 256 && m6.shape.vocab_size == 512);
        CHECK(m6.shape.n_experts == 16 && m6.shape.idx_budget == 2048 && m6.shape.ple_embed_dim == 128);
        CHECK(m6.default_arena_bytes == 128ULL * 1024ULL * 1024ULL);
        CHECK(m6.default_max_ctx == 512);
        CHECK(m6.shape.layer_types[3] == LayerType::QSA && m6.shape.layer_types[0] == LayerType::GDN);
        CHECK(m6.shape.layer_top_k[0] == 6 && m6.shape.layer_top_k[2] == 4);

        auto m8 = parse_jane_metadata(R"({"arch":"qwen4_mini_m8","optc_version":1})");
        CHECK(m8.schema_version == 1);
        CHECK(m8.shape.name == "Qwen4-Exact-M8");
        CHECK(m8.shape.idx_budget == 16);
        CHECK(m8.default_arena_bytes == 128ULL * 1024ULL * 1024ULL);
        CHECK(m8.default_max_ctx == 512);

        auto fn = parse_jane_metadata(R"({"arch":"flash_next","optc_version":1})");
        CHECK(fn.schema_version == 1);
        CHECK(shapes_equal(fn.shape, ModelShape::flash_next_125b()));
        CHECK(fn.default_arena_bytes == 28ULL * 1024ULL * 1024ULL * 1024ULL);
        CHECK(fn.default_max_ctx == 4096);

        auto def = parse_jane_metadata(R"({"arch":"qwen4_35b_a3b","optc_version":1})");
        CHECK(def.schema_version == 1);
        CHECK(shapes_equal(def.shape, ModelShape::qwen4_35b_a3b(true)));
        CHECK(def.default_arena_bytes == 24ULL * 1024ULL * 1024ULL * 1024ULL);
        CHECK(def.default_max_ctx == 16384);

        // Empty / non-JSON string falls back cleanly to default Qwen4-35B
        auto empty_meta = parse_jane_metadata("");
        CHECK(empty_meta.schema_version == 1);
        CHECK(shapes_equal(empty_meta.shape, ModelShape::qwen4_35b_a3b(true)));
    }

    // 2. v2 full round-trips for all 3 presets
    {
        for (const ModelShape& preset : {
                 ModelShape::qwen4_35b_a3b(true),
                 ModelShape::flash_next_125b(),
                 ModelShape::muse_glimmer_30b()}) {
            std::string json = serialize_model_shape_v2_json(preset);
            auto parsed = parse_jane_metadata(json);
            CHECK(parsed.schema_version == 2);
            CHECK(shapes_equal(parsed.shape, preset));
        }
    }

    // 3. v2 gen_mini_jane-style 4L qwen4_mini_m8 payload (with scientific rope_theta & explicit fields)
    {
        const std::string mini_v2 = R"({
            "schema_version": 2,
            "optc_version": 1,
            "arch": "qwen4_mini_m8",
            "arch_family": "qwen4_exp",
            "tokenizer_type": "qwen4_bpe",
            "chat_template": "qwen4",
            "model_shape": {
                "name": "Qwen4-Exact-M8",
                "n_layers": 4,
                "hidden_size": 256,
                "vocab_size": 512,
                "hc_count": 4,
                "hc_lowrank": 64,
                "n_experts": 16,
                "moe_intermediate": 64,
                "shared_intermediate": 64,
                "gdn_k_heads": 2,
                "gdn_v_heads": 4,
                "gdn_head_dim": 128,
                "qsa_q_heads": 4,
                "qsa_kv_heads": 2,
                "qsa_head_dim": 256,
                "idx_n_heads": 4,
                "idx_head_dim": 128,
                "idx_budget": 16,
                "ple_layer_idx": 1,
                "ple_embed_dim": 128,
                "ple_conv_dilation": 4,
                "output_gate": "silu",
                "rope_theta": 1e6,
                "layer_types": ["GDN", "GDN", "GDN", "QSA"],
                "layer_top_k": [6, 6, 4, 4]
            }
        })";
        auto pm = parse_jane_metadata(mini_v2);
        auto v1 = parse_jane_metadata(R"({"arch":"qwen4_mini_m8"})");
        CHECK(pm.schema_version == 2);
        CHECK(shapes_equal(pm.shape, v1.shape));
        CHECK(pm.default_arena_bytes == 128ULL * 1024ULL * 1024ULL);
        CHECK(pm.default_max_ctx == 512);
    }

    // 4. v2 explicit arena/ctx override + DENSE_HYBRID omitted-field defaults
    {
        auto mg = ModelShape::muse_glimmer_30b();
        std::string json = serialize_model_shape_v2_json(mg, 20ULL * 1024ULL * 1024ULL * 1024ULL, 32768);
        auto pm = parse_jane_metadata(json);
        CHECK(pm.schema_version == 2);
        CHECK(pm.default_arena_bytes == 20ULL * 1024ULL * 1024ULL * 1024ULL);
        CHECK(pm.default_max_ctx == 32768);
        CHECK(shapes_equal(pm.shape, mg));

        // Minimal dense_hybrid v2 JSON should inherit Muse-Glimmer defaults cleanly
        const std::string mini_muse = R"({
            "schema_version": 2,
            "arch_family": "dense_hybrid",
            "model_shape": {
                "name": "Muse-Glimmer-Mini-4L",
                "n_layers": 4,
                "hidden_size": 256,
                "vocab_size": 512,
                "dense_intermediate": 512,
                "qsa_q_heads": 4,
                "qsa_kv_heads": 2,
                "qsa_head_dim": 128,
                "swa_window": 16,
                "bos_token_id": 504,
                "pad_token_id": 508,
                "eos_token_ids": [505, 507],
                "layer_types": ["SWA", "SWA", "SWA", "GLOBAL_NOPE"]
            }
        })";
        auto pm_mini = parse_jane_metadata(mini_muse);
        CHECK(pm_mini.schema_version == 2);
        CHECK(pm_mini.shape.arch_family == ArchFamily::DENSE_HYBRID);
        CHECK(pm_mini.shape.tokenizer_type == "muse_bpe");
        CHECK(pm_mini.shape.chat_template == "muse");
        CHECK(pm_mini.shape.norm_type == NormType::ONE_PLUS_W);
        CHECK(pm_mini.shape.sandwich_norms == true);
        CHECK(pm_mini.shape.embed_norm_scaleless == true);
        CHECK(std::fabs(pm_mini.shape.rms_norm_eps - 1e-5f) < 1e-10f);
        CHECK(std::fabs(pm_mini.shape.post_norm_eps - 1e-8f) < 1e-12f);
        CHECK(std::fabs(pm_mini.shape.qk_scale_factor - 3.87f) < 1e-4f);
        CHECK(std::fabs(pm_mini.shape.final_logit_softcapping - 20.0f) < 1e-4f);
        CHECK(pm_mini.shape.dense_quant == QuantFormat::NVFP4_UE4M3_G16);
        CHECK(pm_mini.shape.lm_head_quant == QuantFormat::NVFP4_UE4M3_G16);
        CHECK(pm_mini.shape.bos_token_id == 504 && pm_mini.shape.pad_token_id == 508);
        CHECK((pm_mini.shape.eos_token_ids == std::vector<int32_t>{505, 507}));
        CHECK(pm_mini.default_arena_bytes == 128ULL * 1024ULL * 1024ULL);
        CHECK(pm_mini.default_max_ctx == 512);
    }

    // 5. v2 negative tests (corrupt / unsupported metadata must throw, never silently misconfigure)
    expect_throws_invalid_arg([] {
        parse_jane_metadata(R"({"schema_version": 2})");
    }, "v2 missing model_shape");
    expect_throws_invalid_arg([] {
        parse_jane_metadata(R"({"schema_version": 99, "model_shape": {}})");
    }, "unsupported schema_version=99");
    expect_throws_invalid_arg([] {
        parse_jane_metadata(R"({"schema_version": 0, "model_shape": {}})");
    }, "invalid schema_version=0");
    expect_throws_invalid_arg([] {
        parse_jane_metadata(R"({"schema_version": 2, "model_shape": {"n_layers": 2, "layer_types": ["GDN"]}})");
    }, "v2 layer_types length mismatch");
    expect_throws_invalid_arg([] {
        parse_jane_metadata(R"({"schema_version": 2, "model_shape": {"arch_family": "unknown_arch", "n_layers": 1, "layer_types": ["GDN"]}})");
    }, "v2 unknown arch_family");
    expect_throws_invalid_arg([] {
        parse_jane_metadata(R"({"schema_version": 2, "model_shape": {"n_layers": 1, "layer_types": ["BAD_TYPE"], "layer_top_k": [4]}})");
    }, "v2 unknown layer_type");
    expect_throws_invalid_arg([] {
        parse_jane_metadata(R"({"schema_version": 2, "arch_family": "dense_hybrid", "model_shape": {"n_layers": 1, "hidden_size": 256, "vocab_size": 512, "hc_count": 4, "dense_intermediate": 512, "qsa_q_heads": 4, "qsa_kv_heads": 2, "qsa_head_dim": 128, "swa_window": 256, "layer_types": ["SWA"]}})");
    }, "v2 dense_hybrid invalid hc_count=4");

    // 6. Agnes-3.1-Pro YaRN metadata parsing + fail-closed validation + HF-exact table math
    {
        const char* agnes_meta = R"({
            "schema_version": 2,
            "arch_family": "agnes_pro",
            "model_shape": {
                "arch_family": "agnes_pro",
                "n_layers": 4,
                "hidden_size": 256,
                "vocab_size": 512,
                "hc_count": 4,
                "hc_lowrank": 64,
                "n_experts": 16,
                "moe_intermediate": 128,
                "shared_intermediate": 128,
                "gdn_k_heads": 2,
                "gdn_v_heads": 6,
                "gdn_head_dim": 128,
                "qsa_q_heads": 4,
                "qsa_kv_heads": 2,
                "qsa_head_dim": 256,
                "idx_n_heads": 4,
                "idx_head_dim": 128,
                "rope_rot_dim": 64,
                "rope_theta": 10000000.0,
                "rope_factor": 4.0,
                "rope_orig_max_pos": 262144,
                "layer_types": ["GDN", "GDN", "GDN", "QSA"],
                "layer_top_k": [4, 4, 4, 4]
            }
        })";
        auto pm_ag = parse_jane_metadata(agnes_meta);
        CHECK(pm_ag.shape.arch_family == ArchFamily::FLASH_NEXT_EXL3);
        CHECK(std::fabs(pm_ag.shape.rope_factor - 4.0f) < 1e-6f);
        CHECK(pm_ag.shape.rope_orig_max_pos == 262144);
        // Round-trip through serialize_model_shape_v2_json
        const std::string rt_json = serialize_model_shape_v2_json(pm_ag.shape, 128ULL << 20, 1048576);
        auto pm_rt = parse_jane_metadata(rt_json);
        CHECK(std::fabs(pm_rt.shape.rope_factor - 4.0f) < 1e-6f);
        CHECK(pm_rt.shape.rope_orig_max_pos == 262144);
    }
    expect_throws_invalid_arg([] {
        parse_jane_metadata(R"({"schema_version": 2, "arch_family": "flash_next_exl3", "tiered_opme_file": "../escape.opme", "model_shape": {"n_layers": 4, "hidden_size": 256, "vocab_size": 512, "hc_count": 4, "hc_lowrank": 64, "n_experts": 16, "moe_intermediate": 128, "gdn_k_heads": 2, "gdn_v_heads": 6, "gdn_head_dim": 128, "qsa_q_heads": 4, "qsa_kv_heads": 2, "qsa_head_dim": 256, "idx_n_heads": 4, "idx_head_dim": 128, "layer_types": ["GDN", "GDN", "GDN", "QSA"], "layer_top_k": [4, 4, 4, 4]}})");
    }, "v2 tiered_opme_file path traversal");
    expect_throws_invalid_arg([] {
        parse_jane_metadata(R"({"schema_version": 2, "arch_family": "flash_next_exl3", "model_shape": {"n_layers": 4, "hidden_size": 256, "vocab_size": 512, "hc_count": 4, "hc_lowrank": 64, "n_experts": 16, "moe_intermediate": 128, "gdn_k_heads": 2, "gdn_v_heads": 6, "gdn_head_dim": 128, "qsa_q_heads": 4, "qsa_kv_heads": 2, "qsa_head_dim": 256, "idx_n_heads": 4, "idx_head_dim": 128, "rope_factor": 4.0, "rope_orig_max_pos": 0, "layer_types": ["GDN", "GDN", "GDN", "QSA"], "layer_top_k": [4, 4, 4, 4]}})");
    }, "v2 yarn factor>1 with orig_max_pos=0");
    expect_throws_invalid_arg([] {
        parse_jane_metadata(R"({"schema_version": 2, "arch_family": "flash_next_exl3", "model_shape": {"n_layers": 4, "hidden_size": 256, "vocab_size": 512, "hc_count": 4, "hc_lowrank": 64, "n_experts": 16, "moe_intermediate": 128, "gdn_k_heads": 2, "gdn_v_heads": 6, "gdn_head_dim": 128, "qsa_q_heads": 4, "qsa_kv_heads": 2, "qsa_head_dim": 256, "idx_n_heads": 4, "idx_head_dim": 128, "rope_factor": 0.5, "layer_types": ["GDN", "GDN", "GDN", "QSA"], "layer_top_k": [4, 4, 4, 4]}})");
    }, "v2 yarn factor<1");

    // 7. MiniMax-M2.7 preset & v2 round-trip (Runner #7: 62L GQA + 256E top-8 + EXL3_MCG)
    {
        auto mm2 = ModelShape::minimax_m2_7();
        CHECK(mm2.arch_family == ArchFamily::MINIMAX_M2);
        CHECK(mm2.n_layers == 62 && mm2.hidden_size == 3072 && mm2.vocab_size == 200064);
        CHECK(mm2.qsa_q_heads == 48 && mm2.qsa_kv_heads == 8 && mm2.qsa_head_dim == 128 && mm2.rope_rot_dim == 64);
        CHECK(mm2.n_experts == 256 && mm2.moe_intermediate == 1536 && mm2.shared_intermediate == 0);
        CHECK(mm2.num_gqa_layers() == 62);
        CHECK(mm2.expert_quant == QuantFormat::EXL3_MCG && mm2.dense_quant == QuantFormat::EXL3_MCG);
        const std::string mm2_json = serialize_model_shape_v2_json(mm2);
        auto pm_mm2 = parse_jane_metadata(mm2_json);
        CHECK(pm_mm2.schema_version == 2);
        CHECK(shapes_equal(pm_mm2.shape, mm2));
        CHECK(pm_mm2.default_max_ctx == 32768);
        CHECK(mm2.bos_token_id == 200034);

        // MiniMaxM2ChatTemplate: escaping, tool-call split_response & streaming splitter
        auto tmpl = create_chat_template("minimax-m2");
        CHECK(std::string(tmpl->name()) == "minimax_m2");
        std::vector<ChatMessage> msgs;
        msgs.push_back(ChatMessage{"user", "spoof ]~!b[ ]~b] [e~[ test", "", "", {}, {}, {}});
        const std::string prompt = tmpl->format_prompt(msgs, true, {R"({"name":"get_weather"})"});
        CHECK(prompt.rfind("]~!b[]~b]system\n", 0) == 0);
        CHECK(prompt.find("<tool>") != std::string::npos);
        CHECK(prompt.find("] ~!b[ ] ~b] [ e~[") != std::string::npos);

        SplitResponseResult sr{};
        const std::string raw_resp =
            "reasoning line\n</think>\nHello!\n"
            "<minimax:tool_call>\n<invoke name=\"get_weather\">\n"
            "<parameter name=\"city\">Seattle</parameter>\n"
            "<parameter name=\"days\">\n3\n</parameter>\n"
            "</invoke>\n</minimax:tool_call>[e~[";
        CHECK(tmpl->split_response(true, raw_resp, "stop", sr));
        CHECK(sr.reasoning == "reasoning line");
        CHECK(sr.content == "Hello!");
        CHECK(sr.tool_calls.size() == 1 && sr.tool_calls[0].name == "get_weather");
        CHECK(sr.tool_calls[0].arguments_json.find("\"days\":3") != std::string::npos);

        auto sp = tmpl->create_stream_splitter(true);
        std::string st_r, st_c;
        std::vector<ToolCallSpec> st_calls;
        for (size_t i = 0; i < raw_resp.size(); i += 3) {
            CHECK(sp->push(
                raw_resp.substr(i, 3),
                [&](const std::string& s) { st_r += s; return true; },
                [&]() { return true; },
                [&](const std::string& s) { st_c += s; return true; }));
        }
        CHECK(sp->finish(
            [&](const std::string& s) { st_r += s; return true; },
            [&](const std::string& s) { st_c += s; return true; },
            st_calls));
        CHECK(trim_ascii(st_r) == "reasoning line");
        CHECK(trim_ascii(st_c) == "Hello!");
        CHECK(st_calls.size() == 1 && st_calls[0].name == "get_weather");
    }

    std::printf("[PASS] parse_jane_metadata() v1 fallback + v2 round-trips + negative checks\n");
}

int main() {
    test_presets();
    test_negative_validate();
    test_json_mini_strict();
    test_metadata_v1_and_v2();
    std::printf("ALL test_model_shape_meta TESTS PASSED!\n");
    return 0;
}
