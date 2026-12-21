// Phase 2A/2B L0 Pure C++20 Unit Test:
//   - ModelShape::nemochonk_nano_95b() & flash_next_125b() + QuantFormat::EXL3_MUL1(10)/FP16(11)
//   - model_metadata.hpp v2 JSON parse/serialize round-trips & 3-state LayerFfnType validation
//   - TekkenTokenizer (262,144-vocab BPE, RTL 3-digit grouping, special tokens, UTF-8 carry, optional HF ref parity)
//   - MistralChatTemplate (chat_template.jinja byte-exact parity, [TOOL_CALLS]...[ARGS]... parsing, SSE/JSON splitters)

#include "optc/chat_template.hpp"
#include "optc/http_server.hpp"
#include "optc/json_mini.hpp"
#include "optc/model_metadata.hpp"
#include "optc/model_shape.hpp"
#include "optc/tokenizer.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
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

static bool shapes_equal_full(const ModelShape& a, const ModelShape& b) {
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
    if (a.moe_latent_dim != b.moe_latent_dim) return false;
    if (std::fabs(a.moe_routed_scale - b.moe_routed_scale) > 1e-4f) return false;
    if (a.hybrid_layer_pattern != b.hybrid_layer_pattern) return false;
    for (int i = 0; i < a.n_layers; ++i) {
        if (a.layer_types[i] != b.layer_types[i]) return false;
        if (a.layer_top_k[i] != b.layer_top_k[i]) return false;
        if (a.layer_ffn_types[i] != b.layer_ffn_types[i]) return false;
        if (a.layer_ffn_is_moe[i] != b.layer_ffn_is_moe[i]) return false;
    }
    if (a.gdn_k_heads != b.gdn_k_heads) return false;
    if (a.gdn_v_heads != b.gdn_v_heads) return false;
    if (a.gdn_head_dim != b.gdn_head_dim) return false;
    if (a.gdp_num_householder != b.gdp_num_householder) return false;
    if (a.gdp_v_head_dim != b.gdp_v_head_dim) return false;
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
    if (std::fabs(a.wide_residual_max_forget - b.wide_residual_max_forget) > 1e-5f) return false;
    if (std::fabs(a.relu2_clamp_scale - b.relu2_clamp_scale) > 1e-4f) return false;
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
    if (a.drafter_mask_token_id != b.drafter_mask_token_id) return false;
    if (a.drafter_no_rope_layers != b.drafter_no_rope_layers) return false;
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

static void test_model_shape_and_metadata() {
    // 1. Enum values locked across all 4 streams
    CHECK(static_cast<int>(QuantFormat::EXL3_MUL1) == 10);
    CHECK(static_cast<int>(QuantFormat::FP16) == 11);
    CHECK(std::string(quant_format_name(QuantFormat::EXL3_MUL1)) == "exl3_mul1");
    CHECK(std::string(quant_format_name(QuantFormat::FP16)) == "fp16");

    // 2. NemoChonk-Nano-95B preset matches official config.json + DFlash-2 config 100%
    const ModelShape nc = ModelShape::nemochonk_nano_95b();
    CHECK(nc.arch_family == ArchFamily::NEMOCHONK_LATENT_MOE);
    CHECK(nc.tokenizer_type == "tekken");
    CHECK(nc.chat_template == "mistral_tekken");
    CHECK(nc.norm_type == NormType::STANDARD_W);
    CHECK(nc.act_type == ActType::CLAMPED_RELU2);
    CHECK(nc.n_layers == 40);
    CHECK(nc.hidden_size == 3072);
    CHECK(nc.vocab_size == 262144);
    CHECK(nc.hc_count == 3);
    CHECK(nc.hc_lowrank == 0);
    CHECK(nc.n_experts == 512);
    CHECK(nc.moe_intermediate == 4096);
    CHECK(nc.shared_intermediate == 4096);
    CHECK(nc.dense_intermediate == 12288);
    CHECK(nc.moe_latent_dim == 768);
    CHECK(std::fabs(nc.moe_routed_scale - 3.16f) < 1e-5f);
    CHECK(nc.gdn_k_heads == 24);
    CHECK(nc.gdn_v_heads == 24);
    CHECK(nc.gdn_head_dim == 128);
    CHECK(nc.gdp_num_householder == 3);
    CHECK(nc.gdp_v_head_dim == 64);
    CHECK(nc.qsa_q_heads == 16);
    CHECK(nc.qsa_kv_heads == 1);
    CHECK(nc.qsa_head_dim == 256);
    CHECK(nc.idx_n_heads == 4);
    CHECK(nc.idx_head_dim == 128);
    CHECK(nc.idx_budget == 2048);
    CHECK(nc.rope_rot_dim == 0);
    CHECK(std::fabs(nc.rms_norm_eps - 1e-5f) < 1e-10f);
    CHECK(std::fabs(nc.post_norm_eps - 1e-6f) < 1e-11f);
    CHECK(std::fabs(nc.wide_residual_max_forget - 0.1f) < 1e-6f);
    CHECK(std::fabs(nc.relu2_clamp_scale - 16.0f) < 1e-5f);
    CHECK(nc.ple_layer_idx == -1);
    CHECK(nc.ple_embed_dim == 0);
    CHECK(nc.drafter_layers == 5);
    CHECK(nc.drafter_hidden == 3072);
    CHECK(nc.drafter_mask_token_id == 999);
    CHECK((nc.tap_layers == std::vector<int>{0, 10, 19, 29, 39}));
    CHECK((nc.drafter_no_rope_layers == std::vector<int>{4}));
    CHECK(nc.bos_token_id == 1);
    CHECK(nc.pad_token_id == 11);
    CHECK((nc.eos_token_ids == std::vector<int32_t>{2}));
    CHECK(nc.expert_quant == QuantFormat::EXL3_MUL1);
    CHECK(nc.dense_quant == QuantFormat::EXL3_MUL1);
    CHECK(nc.lm_head_quant == QuantFormat::EXL3_MUL1);

    // Exact 32 GDP + 8 QSA, 28 MOE + 4 DENSE + 8 NONE layer topology
    CHECK(nc.num_gdp_layers() == 32);
    CHECK(nc.num_qsa_layers() == 8);
    CHECK(nc.num_moe_ffn_layers() == 28);
    CHECK(nc.num_dense_ffn_layers() == 4);
    CHECK(nc.num_none_ffn_layers() == 8);

    const std::vector<int> expected_qsa = {3, 7, 12, 17, 22, 27, 32, 36};
    const std::vector<int> expected_dense = {0, 1, 38, 39};
    const std::vector<int> expected_none = {2, 6, 11, 16, 21, 26, 31, 35};
    for (int idx : expected_qsa) CHECK(nc.layer_types[idx] == LayerType::QSA);
    for (int idx : expected_dense) {
        CHECK(nc.layer_ffn_types[idx] == LayerFfnType::DENSE);
        CHECK(nc.layer_ffn_is_moe[idx] == 0);
        CHECK(nc.layer_top_k[idx] == 0);
    }
    for (int idx : expected_none) {
        CHECK(nc.layer_ffn_types[idx] == LayerFfnType::NONE);
        CHECK(nc.layer_ffn_is_moe[idx] == 0);
        CHECK(nc.layer_top_k[idx] == 0);
    }
    for (int i = 0; i < nc.n_layers; ++i) {
        if (nc.layer_ffn_types[i] == LayerFfnType::MOE) {
            CHECK(nc.layer_ffn_is_moe[i] == 1);
            CHECK(nc.layer_top_k[i] == 10);
        }
    }

    // 3. Flash-Next-125B audit
    const ModelShape fn = ModelShape::flash_next_125b();
    CHECK(fn.arch_family == ArchFamily::FLASH_NEXT_EXL3);
    CHECK(fn.n_layers == 48);
    CHECK(fn.hidden_size == 2560);
    CHECK(fn.n_experts == 512);
    CHECK(fn.gdn_k_heads == 16);
    CHECK(fn.gdn_v_heads == 48);
    CHECK(fn.qsa_q_heads == 24);
    CHECK(fn.qsa_kv_heads == 2);
    CHECK(fn.ple_layer_idx == 1);
    CHECK(fn.ple_embed_dim == 2560);
    CHECK(fn.ple_ngram_size == 3);
    CHECK(fn.ple_ng3_heads == 16);
    CHECK(fn.ple_ng3_head_dim == 160);
    CHECK(fn.ple_ng3_row_bytes == 62);
    CHECK(fn.ple_store == PleStoreMode::DIRECT_NVME_CACHE);
    CHECK(fn.expert_tier == ExpertTierMode::VRAM_RESIDENT);
    CHECK(std::fabs(fn.avg_top_k() - 10.0) < 1e-9);

    // 4. Backward-compatible defaults on Qwen4 & Muse
    const ModelShape q4 = ModelShape::qwen4_35b_a3b(true);
    const ModelShape mg = ModelShape::muse_glimmer_30b();
    CHECK(q4.moe_latent_dim == 0 && q4.gdp_num_householder == 0 && q4.hybrid_layer_pattern.empty());
    CHECK(q4.drafter_mask_token_id == -1 && q4.drafter_no_rope_layers.empty());
    CHECK(mg.moe_latent_dim == 0 && mg.gdp_num_householder == 0 && mg.hybrid_layer_pattern.empty());
    CHECK(mg.drafter_mask_token_id == -1 && mg.drafter_no_rope_layers.empty());

    // 5. Full JSON v2 serialize/parse round-trip for ALL 4 presets
    for (const ModelShape& preset : {q4, fn, mg, nc}) {
        const std::string j = serialize_model_shape_v2_json(preset);
        if (preset.arch_family == ArchFamily::NEMOCHONK_LATENT_MOE) {
            CHECK(j.find("\"exl3_mul1\"") != std::string::npos);
        }
        const auto pm = parse_jane_metadata(j);
        CHECK(pm.schema_version == 2);
        CHECK(shapes_equal_full(pm.shape, preset));
    }

    // 6. JSON v2 parse with integer quant formats (10=EXL3_MUL1, 11=FP16) & pattern-only layer_types derivation
    {
        const std::string mini_nc = R"({
            "schema_version": 2,
            "arch_family": "nemochonk_latent_moe",
            "model_shape": {
                "name": "NemoChonk-Mini-4L",
                "hidden_size": 256,
                "vocab_size": 512,
                "n_experts": 16,
                "moe_intermediate": 256,
                "shared_intermediate": 256,
                "dense_intermediate": 512,
                "moe_latent_dim": 64,
                "gdn_k_heads": 4,
                "gdn_v_heads": 4,
                "gdn_head_dim": 64,
                "gdp_v_head_dim": 64,
                "gdp_num_householder": 3,
                "qsa_q_heads": 4,
                "qsa_kv_heads": 1,
                "qsa_head_dim": 64,
                "idx_n_heads": 4,
                "idx_head_dim": 64,
                "hybrid_layer_pattern": "M-M*EM",
                "layer_top_k": [0, 0, 4, 0],
                "expert_quant": 10,
                "dense_quant": "exl3_mul1",
                "lm_head_quant": "fp16",
                "residual_x_dtype": 11,
                "drafter_layers": 2,
                "drafter_hidden": 256,
                "drafter_mask_token_id": 999,
                "drafter_no_rope_layers": [1],
                "tap_layers": [0, 3],
                "bos_token_id": 1,
                "pad_token_id": 11,
                "eos_token_ids": [2]
            }
        })";
        const auto pm = parse_jane_metadata(mini_nc);
        CHECK(pm.schema_version == 2);
        CHECK(pm.shape.n_layers == 4);
        CHECK(pm.shape.layer_types[0] == LayerType::GDP && pm.shape.layer_ffn_types[0] == LayerFfnType::DENSE);
        CHECK(pm.shape.layer_types[1] == LayerType::GDP && pm.shape.layer_ffn_types[1] == LayerFfnType::NONE);
        CHECK(pm.shape.layer_types[2] == LayerType::QSA && pm.shape.layer_ffn_types[2] == LayerFfnType::MOE);
        CHECK(pm.shape.layer_types[3] == LayerType::GDP && pm.shape.layer_ffn_types[3] == LayerFfnType::NONE);
        CHECK(pm.shape.expert_quant == QuantFormat::EXL3_MUL1);
        CHECK(pm.shape.dense_quant == QuantFormat::EXL3_MUL1);
        CHECK(pm.shape.lm_head_quant == QuantFormat::FP16);
        CHECK(pm.shape.residual_x_dtype == QuantFormat::FP16);
        CHECK(pm.shape.tokenizer_type == "tekken");
        CHECK(pm.shape.chat_template == "mistral_tekken");
        CHECK(pm.default_arena_bytes == 128ULL * 1024ULL * 1024ULL);
        CHECK(pm.default_max_ctx == 512);
    }

    // 7. Negative validate() checks for NemoChonk invariants
    {
        auto bad = nc;
        bad.layer_top_k[3] = 0; // Layer 3 is MOE -> must fail
        expect_throws_invalid_arg([&] { bad.validate(); }, "MOE layer with layer_top_k=0");
    }
    {
        auto bad = nc;
        bad.layer_top_k[0] = 10; // Layer 0 is DENSE -> must fail
        expect_throws_invalid_arg([&] { bad.validate(); }, "DENSE layer with layer_top_k>0");
    }
    {
        auto bad = nc;
        bad.layer_top_k[2] = 10; // Layer 2 is NONE -> must fail
        expect_throws_invalid_arg([&] { bad.validate(); }, "NONE layer with layer_top_k>0");
    }
    {
        auto bad = nc;
        bad.moe_latent_dim = 100; // Not multiple of 64
        expect_throws_invalid_arg([&] { bad.validate(); }, "moe_latent_dim%64!=0");
    }
    {
        auto bad = nc;
        bad.wide_residual_max_forget = 1.5f;
        expect_throws_invalid_arg([&] { bad.validate(); }, "wide_residual_max_forget>1");
    }
    {
        auto bad = nc;
        bad.drafter_no_rope_layers = {5}; // >= drafter_layers (5)
        expect_throws_invalid_arg([&] { bad.validate(); }, "drafter_no_rope_layers out of range");
    }
    {
        auto bad = nc;
        bad.layer_types[3] = LayerType::GDP; // Disagrees with hybrid_layer_pattern ('*')
        expect_throws_invalid_arg([&] { bad.validate(); }, "layer_types disagrees with hybrid_layer_pattern");
    }

    std::printf("[PASS] ModelShape & metadata v2 checks (all 4 presets + EXL3_MUL1/FP16 + 3-state FFN)\n");
}

static std::string build_synthetic_tekken_json() {
    // Byte-to-unicode mapping (GPT-2 / Tekken exact table)
    bool direct[256] = {};
    for (int b = '!'; b <= '~'; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
    std::string b2u[256];
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra++;
        append_utf8_cp(cp, b2u[b]);
    }
    auto map_bytes = [&](std::string_view raw) {
        std::string out;
        for (unsigned char c : raw) out += b2u[c];
        return out;
    };

    // 1,000 special tokens matching real Tekken IDs 0..999
    const std::vector<std::pair<int, std::string>> named_specials = {
        {0, "<unk>"}, {1, "<s>"}, {2, "</s>"}, {3, "[INST]"}, {4, "[/INST]"},
        {5, "[AVAILABLE_TOOLS]"}, {6, "[/AVAILABLE_TOOLS]"},
        {7, "[TOOL_RESULTS]"}, {8, "[/TOOL_RESULTS]"}, {9, "[TOOL_CALLS]"},
        {10, "[IMG]"}, {11, "<pad>"}, {12, "[IMG_BREAK]"}, {13, "[IMG_END]"},
        {14, "[PREFIX]"}, {15, "[MIDDLE]"}, {16, "[SUFFIX]"},
        {17, "[SYSTEM_PROMPT]"}, {18, "[/SYSTEM_PROMPT]"}, {19, "[TOOL_CONTENT]"},
        {24, "[AUDIO]"}, {25, "[BEGIN_AUDIO]"},
        {32, "[ARGS]"}, {33, "[CALL_ID]"}, {34, "[THINK]"}, {35, "[/THINK]"},
        {36, "[MODEL_SETTINGS]"}, {37, "[/MODEL_SETTINGS]"},
    };
    std::vector<std::string> spec_names(1000);
    for (int i = 0; i < 1000; ++i) spec_names[i] = "<SPECIAL_" + std::to_string(i) + ">";
    for (const auto& [id, nm] : named_specials) spec_names[static_cast<size_t>(id)] = nm;

    // Synthetic merges exercising RTL 3-digit grouping, non-contractions, words, spaces
    const std::vector<std::pair<std::string, std::string>> raw_merges = {
        {"1", "2"}, {"12", "3"},
        {"2", "3"}, {"23", "4"},
        {"3", "4"}, {"34", "5"},
        {"4", "5"}, {"45", "6"},
        {"5", "6"}, {"56", "7"},
        {"6", "7"}, {"67", "8"},
        {"d", "o"}, {"do", "n"}, {"'", "t"},
        {"H", "e"}, {"He", "l"}, {"Hel", "l"}, {"Hell", "o"},
        {" ", "w"}, {" w", "o"}, {" wo", "r"}, {" wor", "l"}, {" worl", "d"},
        {" ", " "},
    };

    std::string j = "{\"version\":\"1.0\",\"added_tokens\":[";
    for (int i = 0; i < 1000; ++i) {
        if (i > 0) j += ",";
        j += "{\"id\":" + std::to_string(i) + ",\"content\":\"" + json_escape(spec_names[static_cast<size_t>(i)]) + "\",\"special\":true}";
    }
    j += "],\"model\":{\"type\":\"BPE\",\"vocab\":{";
    bool first = true;
    for (int i = 0; i < 1000; ++i) {
        if (!first) j += ",";
        first = false;
        j += "\"" + json_escape(spec_names[static_cast<size_t>(i)]) + "\":" + std::to_string(i);
    }
    for (int b = 0; b < 256; ++b) {
        j += ",\"" + json_escape(b2u[b]) + "\":" + std::to_string(1000 + b);
    }
    int next_id = 1256;
    for (const auto& [a, b] : raw_merges) {
        j += ",\"" + json_escape(map_bytes(a + b)) + "\":" + std::to_string(next_id++);
    }
    j += "},\"merges\":[";
    for (size_t i = 0; i < raw_merges.size(); ++i) {
        if (i > 0) j += ",";
        j += "[\"" + json_escape(map_bytes(raw_merges[i].first)) + "\",\"" + json_escape(map_bytes(raw_merges[i].second)) + "\"]";
    }
    j += "]}}";
    return j;
}

static void test_tekken_tokenizer_synthetic() {
    auto tok = create_tokenizer("tekken");
    CHECK(tok != nullptr);
    CHECK(std::string(tok->tokenizer_kind()) == "tekken");

    const std::string synth_json = build_synthetic_tekken_json();
    const auto tmp_p = std::filesystem::temp_directory_path() / "phylotic_test_tekken_synth.json";
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
    } cleanup{tmp_p};
    {
        std::ofstream wf(tmp_p, std::ios::binary | std::ios::trunc);
        CHECK(wf.good());
        wf.write(synth_json.data(), static_cast<std::streamsize>(synth_json.size()));
    }

    CHECK(tok->load_from_file(tmp_p.string()));
    CHECK(tok->bos_token_id() == 1);
    CHECK((tok->eos_token_ids() == std::vector<int32_t>{2}));
    CHECK(tok->token_to_id("<pad>") == 11);
    CHECK(tok->token_to_id("[INST]") == 3);
    CHECK(tok->token_to_id("[/INST]") == 4);
    CHECK(tok->token_to_id("[THINK]") == 34);
    CHECK(tok->token_to_id("[/THINK]") == 35);
    CHECK(tok->token_to_id("[MODEL_SETTINGS]") == 36);
    CHECK(tok->token_to_id("[/MODEL_SETTINGS]") == 37);
    CHECK(tok->token_to_id("[TOOL_CALLS]") == 9);
    CHECK(tok->token_to_id("[ARGS]") == 32);
    CHECK(tok->token_to_id("<SPECIAL_999>") == 999);
    CHECK(tok->is_special_token(999));

    // Right-to-left 3-digit grouping:
    //   "1234"     -> "1", "234"
    //   "12345"    -> "12", "345"
    //   "123456"   -> "123", "456"
    //   "1234567"  -> "1", "234", "567"
    //   "12345678" -> "12", "345", "678"
    const int32_t id_1   = tok->token_to_id("1");
    const int32_t id_12  = tok->token_to_id("12");
    const int32_t id_123 = tok->token_to_id("123");
    const int32_t id_234 = tok->token_to_id("234");
    const int32_t id_345 = tok->token_to_id("345");
    const int32_t id_456 = tok->token_to_id("456");
    const int32_t id_567 = tok->token_to_id("567");
    const int32_t id_678 = tok->token_to_id("678");
    CHECK((tok->encode("1234", false, true) == std::vector<int32_t>{id_1, id_234}));
    CHECK((tok->encode("12345", false, true) == std::vector<int32_t>{id_12, id_345}));
    CHECK((tok->encode("123456", false, true) == std::vector<int32_t>{id_123, id_456}));
    CHECK((tok->encode("1234567", false, true) == std::vector<int32_t>{id_1, id_234, id_567}));
    CHECK((tok->encode("12345678", false, true) == std::vector<int32_t>{id_12, id_345, id_678}));

    // Contractions split at apostrophe ("don't" -> "don", "'t")
    const int32_t id_don = tok->token_to_id("don");
    const int32_t id_apt = tok->token_to_id("'t");
    CHECK((tok->encode("don't", false, true) == std::vector<int32_t>{id_don, id_apt}));

    // add_bos, parse_special=false, skip_special=true
    const auto with_bos = tok->encode("Hello world", /*add_bos=*/true, /*parse_special=*/true);
    const auto no_bos = tok->encode("Hello world", /*add_bos=*/false, /*parse_special=*/true);
    CHECK(with_bos.size() == no_bos.size() + 1 && with_bos[0] == 1);
    CHECK(tok->decode(with_bos, /*skip_special=*/true) == "Hello world");

    const std::string sp_str = "<s>[INST]Hello[/INST][THINK]ok[/THINK]</s>";
    const auto sp_on = tok->encode(sp_str, false, true);
    CHECK(sp_on.front() == 1 && sp_on[1] == 3 && sp_on.back() == 2);
    CHECK(tok->decode(sp_on, false) == sp_str);
    CHECK(tok->decode(sp_on, true) == "Hellook");

    const auto sp_off = tok->encode(sp_str, false, false);
    for (int32_t id : sp_off) CHECK(!tok->is_special_token(id));
    CHECK(tok->decode(sp_off, false) == sp_str);

    // Streaming UTF-8 carry across 2/3/4-byte sequences (zero U+FFFD!)
    const std::string utf8_sample = "caf\xC3\xA9 \xE4\xBD\xA0\xE5\xA5\xBD \xF0\x9F\x9A\x80\xF0\x9F\x94\xA5";
    const auto u_ids = tok->encode(utf8_sample, false, true);
    std::string carry, streamed;
    for (int32_t id : u_ids) {
        const std::string piece = tok->decode_stream_piece(id, carry);
        CHECK(json_escape(piece).find("\xEF\xBF\xBD") == std::string::npos);
        streamed += piece;
    }
    CHECK(carry.empty() && streamed == utf8_sample);

    // O(1) angle-bracket lookup performance on C++ templates with 976 `<SPECIAL_*>` tokens
    std::string cpp_code;
    cpp_code.reserve(65536);
    for (int k = 0; k < 500; ++k) {
        cpp_code += "std::vector<std::pair<int, std::string>> v; if (a < b && c > d) return <SPECIAL_999>;\n";
    }
    auto t0 = std::chrono::steady_clock::now();
    const auto c_ids = tok->encode(cpp_code, false, true);
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    CHECK(!c_ids.empty());
    CHECK(tok->decode(c_ids, false) == cpp_code);
    CHECK(ms < 1000.0);

    std::printf("[PASS] TekkenTokenizer synthetic unit tests (RTL digits, specials, UTF-8 carry, 1000-special C++ bench %.2f ms)\n", ms);
}

static void test_tekken_hf_parity(const std::string& tok_path, const std::string& ref_path) {
    auto t0 = std::chrono::steady_clock::now();
    auto tok = create_tokenizer("tekken");
    CHECK(tok->load_from_file(tok_path));
    auto t1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    CHECK(tok->vocab_size() == 262144);
    CHECK(tok->bos_token_id() == 1);
    CHECK((tok->eos_token_ids() == std::vector<int32_t>{2}));
    CHECK(tok->token_to_id("<pad>") == 11);
    CHECK(tok->token_to_id("<SPECIAL_999>") == 999);

    std::ifstream rf(ref_path, std::ios::binary);
    CHECK(rf.good());
    const std::string ref_s((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
    JsonVal root;
    CHECK(parse_json_root_public(ref_s, root));
    CHECK(root.kind == JsonVal::JArr && !root.arr.empty());

    size_t idx = 0;
    for (const auto& entry : root.arr) {
        CHECK(entry.kind == JsonVal::JObj);
        const JsonVal* tv = entry.get("text");
        const JsonVal* iv = entry.get("ids");
        const JsonVal* ab = entry.get("add_bos");
        const JsonVal* ps = entry.get("parse_special");
        CHECK(tv && tv->kind == JsonVal::JStr);
        CHECK(iv && iv->kind == JsonVal::JArr);
        const bool add_bos = (ab && ab->kind == JsonVal::JBool) ? ab->b : false;
        const bool parse_special = (ps && ps->kind == JsonVal::JBool) ? ps->b : true;

        std::vector<int32_t> ref_ids;
        ref_ids.reserve(iv->arr.size());
        for (const auto& n : iv->arr) {
            CHECK(n.kind == JsonVal::JNum && n.has_u64);
            ref_ids.push_back(static_cast<int32_t>(n.u64));
        }

        const auto got = tok->encode(tv->str, add_bos, parse_special);
        if (got != ref_ids) {
            std::fprintf(stderr, "[FAIL] Tekken HF parity mismatch on prompt %zu: %s\n  REF:", idx, tv->str.c_str());
            for (int32_t x : ref_ids) std::fprintf(stderr, " %d", x);
            std::fprintf(stderr, "\n  GOT:");
            for (int32_t x : got) std::fprintf(stderr, " %d", x);
            std::fprintf(stderr, "\n");
            std::abort();
        }
        // Verify exact byte round-trip + streaming UTF-8 carry (zero U+FFFD!)
        if (!add_bos) {
            CHECK(tok->decode(got, false) == tv->str);
            std::string carry, streamed;
            for (int32_t id : got) {
                const std::string piece = tok->decode_stream_piece(id, carry);
                CHECK(json_escape(piece).find("\xEF\xBF\xBD") == std::string::npos);
                streamed += piece;
            }
            CHECK(carry.empty() && streamed == tv->str);
        }
        ++idx;
    }

    // Verify incremental prefix cache bit-exactness on real 262K vocab
    {
        const std::string t1_str =
            "<s>[SYSTEM_PROMPT]You are Mistral 5 Nano.[/SYSTEM_PROMPT]"
            "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
            "[INST]Explain Gated DeltaProduct with P=3 Householder updates and 1234567890.[/INST]";
        const std::string t2_str = t1_str +
            "[THINK]Let's work through P=3 Householder transforms.[/THINK]"
            "Each step applies I - beta_p * k_p * k_p^T.</s>[INST]Now show C++ code.[/INST]";
        auto fresh = create_tokenizer("tekken");
        CHECK(fresh->load_from_file(tok_path));
        const auto ids1 = tok->encode(t1_str, false, true);
        const auto ids2 = tok->encode(t2_str, false, true);
        CHECK(ids1 == fresh->encode(t1_str, false, true));
        CHECK(ids2 == fresh->encode(t2_str, false, true));
    }

    std::printf("[PASS] Real 262,144-vocab TekkenTokenizer HF parity: %zu/%zu 100%% EXACT (load=%.1f ms)\n",
                idx, idx, load_ms);
}

static std::string http_req_loopback(int port, const std::string& raw_req) {
    optc_sock_t cs = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(cs != INVALID_SOCKET);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    CHECK(connect(cs, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
    size_t sent = 0;
    while (sent < raw_req.size()) {
        int n = send(cs, raw_req.data() + sent, static_cast<int>(raw_req.size() - sent), 0);
        CHECK(n > 0);
        sent += static_cast<size_t>(n);
    }
    std::string resp;
    char buf[4096];
    int n;
    while ((n = recv(cs, buf, sizeof(buf), 0)) > 0) resp.append(buf, n);
    optc_close_sock(cs);
    return resp;
}

static std::string http_body_only(const std::string& resp) {
    const size_t p = resp.find("\r\n\r\n");
    CHECK(p != std::string::npos);
    return resp.substr(p + 4);
}

static void test_mistral_chat_template() {
    auto t1 = create_chat_template("mistral_tekken");
    auto t2 = create_chat_template("nemochonk");
    CHECK(t1 != nullptr && t2 != nullptr);
    CHECK(std::string(t1->name()) == "mistral_tekken");
    CHECK(std::string(t2->name()) == "mistral_tekken");
    CHECK(t1->tags().supports_thinking == true);
    CHECK(t1->tags().think_open == "[THINK]");
    CHECK(t1->tags().think_close == "[/THINK]");
    CHECK(t1->tags().tool_open == "[TOOL_CALLS]");
    CHECK(t1->tags().tool_close.empty());

    // 1. Byte-identical chat_template.jinja parity across 6 reference scenarios
    {
        const std::vector<ChatMessage> m_basic = {{"user", "Hello!", "", "", {}}};
        CHECK(t1->format_prompt(m_basic, /*enable_thinking=*/true, {}) ==
              R"(<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hello![/INST])");
        CHECK(t1->format_prompt(m_basic, /*enable_thinking=*/false, {}) ==
              R"(<s>[MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS][INST]Hello![/INST])");

        const std::vector<ChatMessage> m_sys = {
            {"system", "Be concise.", "", "", {}},
            {"user", "2+2?", "", "", {}},
        };
        CHECK(t1->format_prompt(m_sys, true, {}) ==
              R"(<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]2+2?[/INST])");

        const std::vector<ChatMessage> m_dev = {
            {"developer", "Be concise.", "", "", {}},
            {"user", "2+2?", "", "", {}},
        };
        CHECK(t1->format_prompt(m_dev, true, {}) == t1->format_prompt(m_sys, true, {}));

        const std::vector<std::string> tools = {
            R"({"type":"function","function":{"name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}})"
        };
        const std::vector<ChatMessage> m_multi = {
            {"system", "Use tools when needed.", "", "", {}},
            {"user", "Read README.md", "", "", {}},
            {"assistant", "", "Let me read the file.", "", {{"c1", "read_file", R"({"path": "README.md"})"}}},
            {"tool", "# Phylotic", "", "c1", {}},
            {"assistant", "The title is Phylotic.", "Got the content.", "", {}},
            {"user", "Thanks!", "", "", {}},
        };
        const std::string expected_multi =
            R"(<s>[SYSTEM_PROMPT]Use tools when needed.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "read_file", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Read README.md[/INST][THINK]Let me read the file.[/THINK][TOOL_CALLS]read_file[ARGS]{"path": "README.md"}</s>[TOOL_RESULTS]# Phylotic[/TOOL_RESULTS][THINK]Got the content.[/THINK]The title is Phylotic.</s>[INST]Thanks![/INST])";
        CHECK(t1->format_prompt(m_multi, true, tools) == expected_multi);

        const std::vector<ChatMessage> m_par = {
            {"user", "Check weather in Paris and Tokyo", "", "", {}},
            {"assistant", "", "", "", {
                {"", "weather", R"({"city": "Paris"})"},
                {"", "weather", R"({"city": "Tokyo"})"},
            }},
            {"tool", "20C", "", "", {}},
            {"tool", "25C", "", "", {}},
        };
        const std::string expected_par =
            R"(<s>[MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS][INST]Check weather in Paris and Tokyo[/INST][TOOL_CALLS]weather[ARGS]{"city": "Paris"}[TOOL_CALLS]weather[ARGS]{"city": "Tokyo"}</s>[TOOL_RESULTS]20C[/TOOL_RESULTS][TOOL_RESULTS]25C[/TOOL_RESULTS])";
        CHECK(t1->format_prompt(m_par, false, {}) == expected_par);

        // UTF-8 preserved unescaped in tools & system prompt (matches HF apply_chat_template tojson)
        const std::vector<ChatMessage> m_utf8 = {
            {"system", "Hi \xE4\xBD\xA0\xE5\xA5\xBD", "", "", {}},
            {"user", "Test", "", "", {}},
        };
        const std::vector<std::string> utf8_tools = {
            R"({"type":"function","function":{"name":"read_file","description":"Read caf)" "\xC3\xA9" R"(","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}})"
        };
        const std::string expected_utf8 =
            "<s>[SYSTEM_PROMPT]Hi \xE4\xBD\xA0\xE5\xA5\xBD[/SYSTEM_PROMPT]"
            "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"read_file\", \"description\": \"Read caf\xC3\xA9\", "
            "\"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\"}}, \"required\": [\"path\"]}}}][/AVAILABLE_TOOLS]"
            "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Test[/INST]";
        CHECK(t1->format_prompt(m_utf8, true, utf8_tools) == expected_utf8);
    }

    // 2. Tool-call formatting & parsing (single, parallel, nested JSON, literal [TOOL_CALLS] in string, optional [CALL_ID])
    {
        ToolCallSpec tc{"", "read_file", R"({"path":"README.md","nested":{"a":[1,2]}})"};
        CHECK(t1->format_tool_call(tc) == R"([TOOL_CALLS]read_file[ARGS]{"path":"README.md","nested":{"a":[1,2]}})");

        std::string clean;
        std::vector<ToolCallSpec> calls;
        const std::string raw =
            R"(Checking both. [TOOL_CALLS]echo[ARGS]{"text":"contains [TOOL_CALLS] inside"}[TOOL_CALLS]read[CALL_ID]call_99[ARGS]{"path":"a.txt"})";
        CHECK(t1->parse_tool_calls(raw, clean, calls));
        CHECK(clean == "Checking both.");
        CHECK(calls.size() == 2);
        CHECK(calls[0].name == "echo");
        CHECK(calls[0].arguments_json == R"({"text":"contains [TOOL_CALLS] inside"})");
        CHECK(calls[1].name == "read");
        CHECK(calls[1].id == "call_99");
        CHECK(calls[1].arguments_json == R"({"path":"a.txt"})");
    }

    // 3. Streaming vs non-streaming splitter parity (1-byte chunking stress!)
    {
        const std::vector<std::pair<bool, std::string>> samples = {
            {true, "[THINK]Step 1 + Step 2[/THINK]The answer is 42."},
            {true, "[THINK]Need tool.[/THINK][TOOL_CALLS]read[ARGS]{\"path\":\"a.txt\"}"},
            {true, "Direct answer without think tags."},
            {false, "Plain non-thinking answer."},
            {false, "Calling tools now.[TOOL_CALLS]f1[ARGS]{\"x\":1}[TOOL_CALLS]f2[ARGS]{\"y\":2}"},
        };
        for (const auto& [en_th, full] : samples) {
            SplitResponseResult non_stream;
            CHECK(t1->split_response(en_th, full, "stop", non_stream));

            auto sp = t1->create_stream_splitter(en_th);
            CHECK(sp != nullptr);
            std::string s_think, s_cont;
            std::vector<ToolCallSpec> s_calls;
            auto on_t = [&](const std::string& p) { s_think += p; return true; };
            auto on_e = [&]() { return true; };
            auto on_c = [&](const std::string& p) { s_cont += p; return true; };
            for (size_t i = 0; i < full.size(); ++i) {
                CHECK(sp->push(full.substr(i, 1), on_t, on_e, on_c));
            }
            (void)sp->finish(on_t, on_c, s_calls);

            CHECK(s_think == non_stream.reasoning);
            CHECK(s_cont == non_stream.content);
            CHECK(s_calls.size() == non_stream.tool_calls.size());
            for (size_t k = 0; k < s_calls.size(); ++k) {
                CHECK(s_calls[k].name == non_stream.tool_calls[k].name);
                CHECK(s_calls[k].arguments_json == non_stream.tool_calls[k].arguments_json);
            }
        }
    }

    // 4. Live loopback OptcHttpServer OpenAI & Anthropic SSE + JSON with MistralChatTemplate
    {
        OptcHttpServer srv(
            "NemoChonk-Nano-95B",
            [](const GenerateRequest&, TokenCallback cb) -> GenerateStats {
                const char* pieces[] = {
                    "[TH", "INK]Let me ", "check[/TH", "INK]Checking now.[TOOL_",
                    "CALLS]read[ARGS]{\"path\":\"README.md\"}"
                };
                for (const char* p : pieces) cb(p);
                GenerateStats st;
                st.prompt_tokens = 128;
                st.completion_tokens = 24;
                st.prefill_ms = 2.0;
                st.decode_ms = 10.0;
                st.finish_reason = "stop";
                return st;
            },
            "nemochonk_latent_moe",
            t1);
        CHECK(srv.bind_and_listen("127.0.0.1", 0));
        const int port = srv.bound_port();
        std::thread th([&]() { srv.serve_forever(); });

        // OpenAI SSE
        {
            const std::string b = R"({"model":"NemoChonk-Nano-95B","max_tokens":128,"stream":true,"enable_thinking":true,"messages":[{"role":"user","content":"read"}]})";
            const std::string resp = http_req_loopback(port,
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                std::to_string(b.size()) + "\r\n\r\n" + b);
            CHECK(resp.find("\"reasoning_content\":\"Let me \"") != std::string::npos);
            CHECK(resp.find("\"reasoning_content\":\"check\"") != std::string::npos);
            CHECK(resp.find("\"content\":\"Checking now.\"") != std::string::npos);
            CHECK(resp.find("\"name\":\"read\"") != std::string::npos);
            CHECK(resp.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
            CHECK(resp.find("[THINK]") == std::string::npos);
            CHECK(resp.find("[TOOL_CALLS]") == std::string::npos);
        }
        // Anthropic non-streaming JSON
        {
            const std::string b = R"({"model":"NemoChonk-Nano-95B","max_tokens":128,"stream":false,"thinking":{"type":"enabled"},"messages":[{"role":"user","content":"read"}]})";
            const std::string body = http_body_only(http_req_loopback(port,
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                std::to_string(b.size()) + "\r\n\r\n" + b));
            OptcHttpServer::JsonVal j;
            CHECK(OptcHttpServer::parse_json_root_public(body, j));
            CHECK(j.get("stop_reason")->str == "tool_use");
            const auto* c = j.get("content");
            CHECK(c && c->arr.size() == 3);
            CHECK(c->arr[0].get("type")->str == "thinking" && c->arr[0].get("thinking")->str == "Let me check");
            CHECK(c->arr[1].get("type")->str == "text" && c->arr[1].get("text")->str == "Checking now.");
            CHECK(c->arr[2].get("type")->str == "tool_use" && c->arr[2].get("name")->str == "read");
        }

        srv.stop();
        th.join();
    }

    std::printf("[PASS] MistralChatTemplate byte-exact Jinja parity + tool parsing + OpenAI/Anthropic SSE & JSON\n");
}

int main(int argc, char** argv) {
    std::string tekken_tok_path;
    std::string tekken_ref_path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--tekken-tokenizer" && i + 1 < argc) {
            tekken_tok_path = argv[++i];
        } else if (arg == "--tekken-ref" && i + 1 < argc) {
            tekken_ref_path = argv[++i];
        } else {
            std::fprintf(stderr, "Usage: %s [--tekken-tokenizer <path> --tekken-ref <path>]\n", argv[0]);
            return 2;
        }
    }

    test_model_shape_and_metadata();
    test_tekken_tokenizer_synthetic();
    test_mistral_chat_template();

    if (!tekken_tok_path.empty() && !tekken_ref_path.empty()) {
        test_tekken_hf_parity(tekken_tok_path, tekken_ref_path);
    }

    std::printf("ALL test_phase2_tekken_meta TESTS PASSED!\n");
    return 0;
}
