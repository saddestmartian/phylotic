// Pure C++20 L0 unit test for the Option C Modular Runner Seam (`test_runner_seam.cpp`):
//   - Zero CUDA headers or CUDA linkage (compile-time proves `container.hpp`, `model_runner.hpp`,
//     `runner_factory.hpp`, and `runner_factory.cpp` are 100% CUDA-free!)
//   - Verifies `TokenizerOnlyRunner` (info, generate, LiveTelemetryHooks, health/telemetry JSON, diagnostics)
//   - Verifies `RunnerWarmupGuard` RAII lifecycle (normal exit, explicit stop idempotence, exception unwind)
//   - Verifies `create_model_runner` ArchFamily dispatch (QWEN4_EXP overlap handoff, DENSE_HYBRID & NEMOCHONK errors)

#include "optc/chat_template.hpp"
#include "optc/container.hpp"
#include "optc/json_mini.hpp"
#include "optc/model_metadata.hpp"
#include "optc/model_runner.hpp"
#include "optc/runner_factory.hpp"
#include "optc/tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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

namespace {

int g_mock_qwen4_calls = 0;
int g_mock_dense_hybrid_calls = 0;
int g_mock_nemochonk_calls = 0;
int g_mock_flash_next_calls = 0;

class MockRunner final : public IModelRunner {
public:
    int start_calls = 0;
    int stop_calls  = 0;

    explicit MockRunner(std::string model_id, std::string arch)
        : model_id_(std::move(model_id)), arch_(std::move(arch)) {}

    RunnerInfo info() const override {
        RunnerInfo ri;
        ri.model_id      = model_id_;
        ri.arch_family   = arch_;
        ri.max_context   = 4096;
        ri.vocab_size    = 512;
        ri.is_gpu_engine = true;
        ri.gpu_label     = "Mock-CPU";
        ri.kv_label      = "Mock-KV";
        ri.drafter_label = "Mock-Draft";
        return ri;
    }

    GenerateStats generate(const GenerateRequest&, TokenCallback cb) override {
        GenerateStats st;
        st.prompt_tokens = 4;
        st.completion_tokens = 1;
        cb("ok");
        return st;
    }

    std::string telemetry_extra_json() const override { return "\"mock\":true"; }
    void clear_caches_and_reset_sampling() override {}
    RunnerDiagnostics diagnostics() override { return RunnerDiagnostics{}; }
    bool verify_graph_determinism(int, int, std::string&) override { return true; }
    void start_background_warmup() override { ++start_calls; }
    void stop_background_warmup() override { ++stop_calls; }

private:
    std::string model_id_;
    std::string arch_;
};

} // namespace

// Pure-CPU test stubs for CUDA runners so test_runner_seam links with ZERO CUDA!
namespace optc {
std::unique_ptr<IModelRunner> create_qwen4_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> /*tok*/,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> /*chat_tmpl*/,
    const ParsedModelMeta& parsed_meta)
{
    ++g_mock_qwen4_calls;
    if (finish_tok_load) finish_tok_load();
    const std::string id = cfg.model_id_override.empty() ? parsed_meta.shape.name : cfg.model_id_override;
    return std::make_unique<MockRunner>(id, "qwen4_exp");
}

std::unique_ptr<IModelRunner> create_dense_hybrid_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> /*tok*/,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> /*chat_tmpl*/,
    const ParsedModelMeta& parsed_meta)
{
    ++g_mock_dense_hybrid_calls;
    if (finish_tok_load) finish_tok_load();
    const std::string id = cfg.model_id_override.empty() ? parsed_meta.shape.name : cfg.model_id_override;
    return std::make_unique<MockRunner>(id, "dense_hybrid");
}

std::unique_ptr<IModelRunner> create_nemochonk_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> /*tok*/,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> /*chat_tmpl*/,
    const ParsedModelMeta& parsed_meta)
{
    ++g_mock_nemochonk_calls;
    if (finish_tok_load) finish_tok_load();
    const std::string id = cfg.model_id_override.empty() ? parsed_meta.shape.name : cfg.model_id_override;
    return std::make_unique<MockRunner>(id, "nemochonk_latent_moe");
}

std::unique_ptr<IModelRunner> create_flash_next_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> /*tok*/,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> /*chat_tmpl*/,
    const ParsedModelMeta& parsed_meta)
{
    ++g_mock_flash_next_calls;
    if (finish_tok_load) finish_tok_load();
    const std::string id = cfg.model_id_override.empty() ? parsed_meta.shape.name : cfg.model_id_override;
    return std::make_unique<MockRunner>(id, "flash_next_exl3");
}
} // namespace optc

static void test_warmup_guard_raii() {
    // 1. Normal scope exit
    {
        MockRunner r("m", "qwen4_exp");
        CHECK(r.start_calls == 0 && r.stop_calls == 0);
        {
            RunnerWarmupGuard guard(&r);
            CHECK(r.start_calls == 1 && r.stop_calls == 0);
        }
        CHECK(r.start_calls == 1 && r.stop_calls == 1);
    }

    // 2. Explicit stop() is idempotent across destructor
    {
        MockRunner r("m", "qwen4_exp");
        {
            RunnerWarmupGuard guard(&r);
            CHECK(r.start_calls == 1 && r.stop_calls == 0);
            guard.stop();
            CHECK(r.stop_calls == 1);
            guard.stop();
            CHECK(r.stop_calls == 1);
        }
        CHECK(r.stop_calls == 1);
    }

    // 3. Exception unwind still stops warmup cleanly
    {
        MockRunner r("m", "qwen4_exp");
        bool caught = false;
        try {
            RunnerWarmupGuard guard(&r);
            CHECK(r.start_calls == 1 && r.stop_calls == 0);
            throw std::runtime_error("simulated serve failure");
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CHECK(caught);
        CHECK(r.start_calls == 1 && r.stop_calls == 1);
    }

    std::printf("[PASS] RunnerWarmupGuard RAII lifecycle (normal, explicit stop, exception unwind)\n");
}

static void test_tokenizer_only_runner(const std::string& tok_path) {
    auto tok = std::shared_ptr<ITokenizer>(create_tokenizer("qwen4_bpe"));
    int finish_calls = 0;
    auto finish_cb = [&]() {
        ++finish_calls;
        CHECK(tok->load_from_file(tok_path));
    };

    ServerConfig cfg;
    cfg.model_id_override = "Test-TokenizerOnly-Model";
    cfg.max_ctx_override  = 2048;

    auto chat_tmpl = create_chat_template("qwen4");
    auto runner = create_model_runner(cfg, tok, finish_cb, chat_tmpl, nullptr);
    CHECK(runner != nullptr);
    CHECK(finish_calls == 1);

    const RunnerInfo ri = runner->info();
    CHECK(!ri.is_gpu_engine);
    CHECK(ri.model_id == "Test-TokenizerOnly-Model");
    CHECK(ri.arch_family == "tokenizer_only");
    CHECK(ri.max_context == 2048);
    CHECK(ri.vocab_size == 512);

    // Health and telemetry extra JSON must be valid JSON fragments
    JsonVal hj, tj;
    CHECK(parse_json_root_public("{" + runner->health_extra_json() + "}", hj));
    CHECK(hj.kind == JsonVal::JObj);
    CHECK(parse_json_root_public("{" + runner->telemetry_extra_json() + "}", tj));
    CHECK(tj.kind == JsonVal::JObj);
    const JsonVal* mc = tj.get("max_ctx");
    CHECK(mc && mc->kind == JsonVal::JNum && static_cast<int>(mc->num) == 2048);

    // Exercise generate() + LiveTelemetryHooks
    struct HookState {
        int prefill_calls = 0;
        int last_prompt_n = 0;
        int total_tokens  = 0;
    } hs;
    runner->set_live_telemetry_hooks(LiveTelemetryHooks{
        &hs,
        [](void* ctx, int prompt_n, int /*cache_n*/) {
            auto* s = static_cast<HookState*>(ctx);
            ++s->prefill_calls;
            s->last_prompt_n = prompt_n;
        },
        [](void* ctx, int n_tokens) {
            static_cast<HookState*>(ctx)->total_tokens += n_tokens;
        }
    });

    GenerateRequest req;
    req.max_tokens = 12;
    req.messages.push_back(ChatMessage{"user", "Hello modular runner!", "", "", {}});
    std::string out_text;
    const GenerateStats st = runner->generate(req, [&](const std::string& piece) -> bool {
        out_text += piece;
        return true;
    });
    CHECK(st.prompt_tokens > 0);
    CHECK(st.completion_tokens == 12);
    CHECK(st.finish_reason == "length");
    CHECK(!out_text.empty());
    CHECK(hs.prefill_calls == 1 && hs.last_prompt_n == st.prompt_tokens);
    CHECK(hs.total_tokens == 12);

    // Diagnostics, cache clear, determinism, warmup
    runner->clear_caches_and_reset_sampling();
    const RunnerDiagnostics diag = runner->diagnostics();
    CHECK(!diag.k8v8_or_k4v4_only && diag.leaked_bf16_snapshot_bytes == 0);
    std::string err;
    CHECK(runner->verify_graph_determinism(4, 2, err));
    RunnerWarmupGuard wg(runner.get());

    // Also verify PlainChatTemplate injection works identically
    auto plain_runner = create_model_runner(cfg, tok, nullptr, create_chat_template("plain"), nullptr);
    CHECK(plain_runner != nullptr);
    std::string plain_out;
    const GenerateStats pst = plain_runner->generate(req, [&](const std::string& piece) -> bool {
        plain_out += piece;
        return true;
    });
    CHECK(pst.completion_tokens == 12 && !plain_out.empty());

    std::printf("[PASS] TokenizerOnlyRunner (info, generate, hooks, JSON, PlainChatTemplate)\n");
}

static void test_arch_family_dispatch(const std::string& tok_path) {
    auto tok = std::shared_ptr<ITokenizer>(create_tokenizer("qwen4_bpe"));
    CHECK(tok->load_from_file(tok_path));
    auto tmpl = create_chat_template("qwen4");

    // 1. QWEN4_EXP -> dispatches to create_qwen4_runner and invokes finish_tok_load
    {
        ServerConfig cfg;
        cfg.model_path = "dummy_qwen4.jane";
        ParsedModelMeta pm;
        pm.shape = ModelShape::qwen4_35b_a3b(true);
        pm.default_arena_bytes = 24ULL << 30;
        pm.default_max_ctx = 16384;
        pm.schema_version = 2;

        int joined = 0;
        const int before = g_mock_qwen4_calls;
        auto runner = create_model_runner(cfg, tok, [&]() { ++joined; }, tmpl, &pm);
        CHECK(runner != nullptr);
        CHECK(g_mock_qwen4_calls == before + 1);
        CHECK(joined == 1);
        CHECK(runner->info().arch_family == "qwen4_exp");
    }

    // 2. DENSE_HYBRID (Muse-Glimmer-30B) -> dispatches to create_dense_hybrid_runner and invokes finish_tok_load
    {
        ServerConfig cfg;
        cfg.model_path = "dummy_muse.jane";
        ParsedModelMeta pm;
        pm.shape = ModelShape::muse_glimmer_30b();
        pm.default_arena_bytes = 24ULL << 30;
        pm.default_max_ctx = 16384;
        pm.schema_version = 2;

        int joined = 0;
        const int before = g_mock_dense_hybrid_calls;
        auto runner = create_model_runner(cfg, tok, [&]() { ++joined; }, tmpl, &pm);
        CHECK(runner != nullptr);
        CHECK(g_mock_dense_hybrid_calls == before + 1);
        CHECK(joined == 1);
        CHECK(runner->info().arch_family == "dense_hybrid");
    }

    // 3. NEMOCHONK_LATENT_MOE -> dispatches to create_nemochonk_runner and invokes finish_tok_load
    {
        ServerConfig cfg;
        cfg.model_path = "dummy_nc.jane";
        ParsedModelMeta pm;
        pm.shape = ModelShape::nemochonk_nano_95b();
        pm.default_arena_bytes = 30ULL << 30;
        pm.default_max_ctx = 65536;
        pm.schema_version = 2;

        int joined = 0;
        const int before = g_mock_nemochonk_calls;
        auto runner = create_model_runner(cfg, tok, [&]() { ++joined; }, tmpl, &pm);
        CHECK(runner != nullptr);
        CHECK(g_mock_nemochonk_calls == before + 1);
        CHECK(joined == 1);
        CHECK(runner->info().arch_family == "nemochonk_latent_moe");
    }

    // 4. FLASH_NEXT_EXL3 -> clear structured error when unregistered, clean dispatch when registered
    {
        ServerConfig cfg;
        cfg.model_path = "dummy_flash_next.jane";
        ParsedModelMeta pm;
        pm.shape = ModelShape::flash_next_125b();
        pm.default_arena_bytes = 28ULL << 30;
        pm.default_max_ctx = 65536;
        pm.schema_version = 2;

        // 4a. Unregistered -> clear std::runtime_error naming FLASH_NEXT_EXL3
        register_flash_next_runner_factory(nullptr);
        CHECK(get_flash_next_runner_factory() == nullptr);
        bool threw = false;
        try {
            (void)create_model_runner(cfg, tok, nullptr, tmpl, &pm);
        } catch (const std::runtime_error& e) {
            threw = (std::string(e.what()).find("FLASH_NEXT_EXL3") != std::string::npos);
        }
        CHECK(threw);

        // 4b. Registered via FlashNextRunnerRegistrar -> dispatches to create_flash_next_runner
        FlashNextRunnerRegistrar reg(&create_flash_next_runner);
        CHECK(get_flash_next_runner_factory() == &create_flash_next_runner);
        int joined = 0;
        const int before = g_mock_flash_next_calls;
        auto runner = create_model_runner(cfg, tok, [&]() { ++joined; }, tmpl, &pm);
        CHECK(runner != nullptr);
        CHECK(g_mock_flash_next_calls == before + 1);
        CHECK(joined == 1);
        CHECK(runner->info().arch_family == "flash_next_exl3");
        CHECK(runner->info().model_id == pm.shape.name);
        register_flash_next_runner_factory(nullptr);
    }

    // 5. model_path set without parsed_meta -> throws std::invalid_argument
    {
        ServerConfig cfg;
        cfg.model_path = "missing_meta.jane";
        bool threw = false;
        try {
            (void)create_model_runner(cfg, tok, nullptr, tmpl, nullptr);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }

    std::printf("[PASS] create_model_runner() ArchFamily dispatch (QWEN4_EXP, DENSE_HYBRID, NEMOCHONK, FLASH_NEXT_EXL3, missing meta)\n");
}

static void test_flash_next_schema_and_metadata() {
    // 1. Preset contract verification
    const ModelShape fn = ModelShape::flash_next_125b();
    CHECK(static_cast<int>(ArchFamily::FLASH_NEXT_EXL3) == 3);
    CHECK(std::string(arch_family_name(ArchFamily::FLASH_NEXT_EXL3)) == "flash_next_exl3");
    CHECK(fn.arch_family == ArchFamily::FLASH_NEXT_EXL3);
    CHECK(fn.tokenizer_type == "qwen4_bpe");
    CHECK(fn.chat_template == "qwen4");
    CHECK(fn.norm_type == NormType::ONE_PLUS_W);
    CHECK(fn.act_type == ActType::SWIGLU);
    CHECK(fn.n_layers == 48);
    CHECK(fn.num_gdn_layers() == 36);
    CHECK(fn.num_qsa_layers() == 12);
    CHECK(fn.hidden_size == 2560);
    CHECK(fn.vocab_size == 248320);
    CHECK(fn.max_context_tokens == 262144);
    CHECK(fn.hc_count == 4);
    CHECK(fn.hc_lowrank == 320);
    CHECK(fn.n_experts == 512);
    CHECK(fn.moe_intermediate == 640);
    CHECK(fn.shared_intermediate == 640);
    CHECK(fn.gdn_k_heads == 16);
    CHECK(fn.gdn_v_heads == 48);
    CHECK(fn.gdn_head_dim == 128);
    CHECK(fn.qsa_q_heads == 24);
    CHECK(fn.qsa_kv_heads == 2);
    CHECK(fn.qsa_head_dim == 256);
    CHECK(fn.rope_rot_dim == 64);
    CHECK(std::fabs(fn.rope_theta - 10000000.0f) < 1e-1f);
    CHECK(fn.idx_n_heads == 4);
    CHECK(fn.idx_head_dim == 128);
    CHECK(fn.idx_compress_ratio == 4);
    CHECK(fn.idx_budget == 2048);
    CHECK(fn.output_gate == OutputGateType::SIGMOID);
    CHECK(fn.hnorm_scope == HNormScope::PER_STREAM);
    CHECK(std::fabs(fn.rms_norm_eps - 1e-6f) < 1e-10f);
    // Critical bug fix verification: HF ple_layer_ids=[2] is 1-based -> 0-based Layer 1
    CHECK(fn.ple_layer_idx == 1);
    CHECK(fn.ple_embed_dim == 2560);
    CHECK(fn.ple_conv_dilation == 3);
    CHECK(fn.ple_ngram_size == 3);
    CHECK(fn.ple_heads_per_ngram == 8);
    CHECK(fn.ple_ng3_heads == 16);
    CHECK(fn.ple_ng3_head_dim == 160);
    CHECK(fn.ple_ng3_row_bytes == 62);
    CHECK(fn.drafter_layers == 5);
    CHECK(fn.drafter_hidden == 2560);
    CHECK(fn.drafter_n_experts == 0);
    CHECK((fn.tap_layers == std::vector<int>{5, 15, 25, 35, 45}));
    CHECK(fn.drafter_mask_token_id == 248077);
    CHECK((fn.eos_token_ids == std::vector<int32_t>{248046, 248044}));
    CHECK(fn.expert_tier == ExpertTierMode::VRAM_RESIDENT);
    CHECK(fn.ple_store == PleStoreMode::DIRECT_NVME_CACHE);
    CHECK(fn.expert_quant == QuantFormat::EXL3_MUL1);
    CHECK(fn.dense_quant == QuantFormat::EXL3_MUL1);
    CHECK(fn.lm_head_quant == QuantFormat::EXL3_MUL1);
    for (int i = 0; i < 48; ++i) {
        const LayerType expected_lt = (((i + 1) % 4) == 0) ? LayerType::QSA : LayerType::GDN;
        CHECK(fn.layer_types[i] == expected_lt);
        CHECK(fn.layer_top_k[i] == 10);
    }

    // 2. Full v2 JSON serialize -> parse_jane_metadata round-trip
    const std::string v2_json = serialize_model_shape_v2_json(fn);
    CHECK(v2_json.find("\"arch_family\":\"flash_next_exl3\"") != std::string::npos);
    CHECK(v2_json.find("\"ple_layer_idx\":1") != std::string::npos);
    CHECK(v2_json.find("\"ple_ng3_heads\":16") != std::string::npos);
    CHECK(v2_json.find("\"ple_ng3_head_dim\":160") != std::string::npos);
    CHECK(v2_json.find("\"ple_ng3_row_bytes\":62") != std::string::npos);
    const ParsedModelMeta rt = parse_jane_metadata(v2_json);
    CHECK(rt.schema_version == 2);
    CHECK(rt.shape.arch_family == ArchFamily::FLASH_NEXT_EXL3);
    CHECK(rt.shape.ple_layer_idx == 1);
    CHECK(rt.shape.ple_ng3_heads == 16);
    CHECK(rt.shape.ple_ng3_head_dim == 160);
    CHECK(rt.shape.ple_ng3_row_bytes == 62);
    CHECK((rt.shape.tap_layers == std::vector<int>{5, 15, 25, 35, 45}));
    CHECK(rt.shape.drafter_mask_token_id == 248077);
    CHECK(rt.shape.max_context_tokens == 262144);
    CHECK(rt.default_arena_bytes == (28ULL << 30));
    CHECK(rt.default_max_ctx == 65536);

    // 3. Minimal v2 JSON using integer arch_family=3 and arch defaults + aliases
    {
        std::string lt_str = "[";
        std::string tk_str = "[";
        for (int i = 0; i < 48; ++i) {
            if (i > 0) { lt_str += ","; tk_str += ","; }
            lt_str += (((i + 1) % 4 == 0) ? "\"QSA\"" : "\"GDN\"");
            tk_str += "10";
        }
        lt_str += "]";
        tk_str += "]";
        const std::string min_json =
            std::string(R"({"schema_version":2,"arch_family":3,"model_shape":{"name":"Flash-Next-Defaults","hc_streams":4,"hc_rank":320,"dflash2_taps":[5,15,25,35,45],"layer_types":)") +
            lt_str + R"(,"layer_top_k":)" + tk_str + "}}";
        const ParsedModelMeta pm = parse_jane_metadata(min_json);
        CHECK(pm.shape.arch_family == ArchFamily::FLASH_NEXT_EXL3);
        CHECK(pm.shape.n_layers == 48 && pm.shape.num_gdn_layers() == 36 && pm.shape.num_qsa_layers() == 12);
        CHECK(pm.shape.hidden_size == 2560 && pm.shape.vocab_size == 248320);
        CHECK(pm.shape.hc_count == 4 && pm.shape.hc_lowrank == 320);
        CHECK(pm.shape.n_experts == 512 && pm.shape.moe_intermediate == 640 && pm.shape.shared_intermediate == 640);
        CHECK(pm.shape.ple_layer_idx == 1 && pm.shape.ple_ng3_heads == 16 &&
              pm.shape.ple_ng3_head_dim == 160 && pm.shape.ple_ng3_row_bytes == 62);
        CHECK((pm.shape.tap_layers == std::vector<int>{5, 15, 25, 35, 45}));
        CHECK(pm.shape.expert_quant == QuantFormat::EXL3_MUL1);
        CHECK(pm.shape.dense_quant == QuantFormat::EXL3_MUL1);
        CHECK(pm.shape.lm_head_quant == QuantFormat::EXL3_MUL1);
        CHECK(pm.shape.max_context_tokens == 262144);
    }

    // 4. Synthetic 4L mini Flash-Next JSON (verifies non-48L tap_layers & ple_ng3 scaling don't false-fail)
    {
        const std::string mini_fn = R"({
            "schema_version": 2,
            "arch_family": "flash_next_exl3",
            "model_shape": {
                "name": "Flash-Next-Mini-4L",
                "n_layers": 4,
                "hidden_size": 256,
                "vocab_size": 512,
                "hc_lowrank": 64,
                "n_experts": 16,
                "moe_intermediate": 64,
                "shared_intermediate": 64,
                "gdn_k_heads": 2,
                "gdn_v_heads": 6,
                "qsa_q_heads": 4,
                "qsa_kv_heads": 2,
                "ple_layer_idx": 1,
                "ple_embed_dim": 256,
                "layer_types": ["GDN", "GDN", "GDN", "QSA"],
                "layer_top_k": [4, 4, 4, 4]
            }
        })";
        const ParsedModelMeta pm = parse_jane_metadata(mini_fn);
        CHECK(pm.shape.arch_family == ArchFamily::FLASH_NEXT_EXL3);
        CHECK(pm.shape.ple_layer_idx == 1);
        CHECK(pm.shape.ple_ng3_heads == 16 && pm.shape.ple_ng3_head_dim == 16);
        CHECK(pm.shape.tap_layers.empty());
        CHECK(pm.default_arena_bytes == (128ULL << 20));
        CHECK(pm.default_max_ctx == 512);
    }

    // 5. Negative check: mismatched ple_ng3_heads * ple_ng3_head_dim != ple_embed_dim throws
    {
        ModelShape bad = ModelShape::flash_next_125b();
        bad.ple_ng3_head_dim = 128; // 16 * 128 = 2048 != 2560
        bool threw = false;
        try {
            bad.validate();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }

    std::printf("[PASS] FLASH_NEXT_EXL3 ModelShape + parse_jane_metadata() v2 contract (ple_layer_idx=1, 48L, 512E, HC, ng3 PLE)\n");
}

static void test_qwen4_chat_template_reasoning_effort() {
    const std::string kXhighPrefix =
        "Reasoning effort is set to xhigh. Please think carefully through the task, "
        "validate key assumptions, consider plausible alternatives, and prioritize "
        "correctness, consistency, and clarity in the final answer.";
    const std::string kLowPrefix =
        "Reasoning effort is set to low. Keep your thinking brief and focused, "
        "moving directly to the conclusion without unnecessary elaboration.";

    const std::vector<ChatMessage> no_sys_msgs{
        {"user", "What is 2+2?", "", "", {}},
    };
    const std::vector<ChatMessage> with_sys_msgs{
        {"system", "You are concise.", "", "", {}},
        {"user", "What is 2+2?", "", "", {}},
    };
    const std::vector<std::string> tools{
        R"({"type":"function","function":{"name":"add","parameters":{"type":"object"}}})",
    };

    // 1. Default Qwen4ChatTemplate ("qwen4") is 100% byte-identical to legacy Qwen4-35B-A3B-MDD
    auto q4 = create_chat_template("qwen4");
    const std::string legacy_no_sys =
        "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n";
    const std::string legacy_with_sys =
        "<|im_start|>system\nYou are concise.<|im_end|>\n"
        "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n";
    const std::string legacy_no_think =
        "<|im_start|>system\nYou are concise.<|im_end|>\n"
        "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    CHECK(q4->format_prompt(no_sys_msgs, true, {}) == legacy_no_sys);
    CHECK(q4->format_prompt(with_sys_msgs, true, {}) == legacy_with_sys);
    CHECK(q4->format_prompt(with_sys_msgs, false, {}) == legacy_no_think);
    // "medium" produces empty reasoning_instructions -> 100% identical to unset
    CHECK(q4->format_prompt_with_effort(no_sys_msgs, true, {}, "medium") == legacy_no_sys);
    CHECK(q4->format_prompt_with_effort(with_sys_msgs, true, {}, "medium") == legacy_with_sys);
    CHECK(q4->format_prompt_with_effort(with_sys_msgs, true, tools, "medium") ==
          q4->format_prompt(with_sys_msgs, true, tools));

    // 2. "xhigh" & "low" without system message -> creates system block with instructions only
    CHECK(q4->format_prompt_with_effort(no_sys_msgs, true, {}, "xhigh") ==
          "<|im_start|>system\n" + kXhighPrefix + "<|im_end|>\n" + legacy_no_sys);
    CHECK(q4->format_prompt_with_effort(no_sys_msgs, true, {}, "low") ==
          "<|im_start|>system\n" + kLowPrefix + "<|im_end|>\n" + legacy_no_sys);

    // 3. "xhigh" & "low" with existing system message -> prepends instructions + "\n\n"
    CHECK(q4->format_prompt_with_effort(with_sys_msgs, true, {}, "xhigh") ==
          "<|im_start|>system\n" + kXhighPrefix + "\n\nYou are concise.<|im_end|>\n"
          "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n");
    CHECK(q4->format_prompt_with_effort(with_sys_msgs, true, {}, "low") ==
          "<|im_start|>system\n" + kLowPrefix + "\n\nYou are concise.<|im_end|>\n"
          "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n");

    // 4. "xhigh" with tools -> prepends instructions + "\n\n# Tools..."
    const std::string with_tools_xhigh = q4->format_prompt_with_effort(with_sys_msgs, true, tools, "xhigh");
    const std::string with_tools_base = q4->format_prompt(with_sys_msgs, true, tools);
    CHECK(with_tools_xhigh.find("<|im_start|>system\n" + kXhighPrefix + "\n\n# Tools\n") == 0);
    CHECK(with_tools_xhigh.substr(std::string("<|im_start|>system\n").size() + kXhighPrefix.size() + 2) ==
          with_tools_base.substr(std::string("<|im_start|>system\n").size()));

    // 5. enable_thinking=false suppresses reasoning_effort instructions completely
    CHECK(q4->format_prompt_with_effort(with_sys_msgs, false, {}, "xhigh") == legacy_no_think);
    CHECK(q4->format_prompt_with_effort(with_sys_msgs, false, {}, "low") == legacy_no_think);
    CHECK(q4->format_prompt_with_effort(no_sys_msgs, false, {}, "xhigh") ==
          "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");

    // 6. "qwen4_flash_next" factory defaults to "xhigh" and can still be overridden per-request
    auto q4_fn = create_chat_template("qwen4_flash_next");
    CHECK(std::string(q4_fn->name()) == "qwen4");
    CHECK(q4_fn->format_prompt(no_sys_msgs, true, {}) ==
          "<|im_start|>system\n" + kXhighPrefix + "<|im_end|>\n" + legacy_no_sys);
    CHECK(q4_fn->format_prompt_with_effort(no_sys_msgs, true, {}, "medium") == legacy_no_sys);
    CHECK(q4_fn->format_prompt_with_effort(no_sys_msgs, true, {}, "low") ==
          "<|im_start|>system\n" + kLowPrefix + "<|im_end|>\n" + legacy_no_sys);

    // 7. Invalid reasoning_effort throws std::invalid_argument
    bool threw_fmt = false;
    try {
        (void)q4->format_prompt_with_effort(no_sys_msgs, true, {}, "ultra");
    } catch (const std::invalid_argument&) {
        threw_fmt = true;
    }
    CHECK(threw_fmt);

    bool threw_ctor = false;
    try {
        Qwen4ChatTemplate bad_tmpl("bogus");
        (void)bad_tmpl;
    } catch (const std::invalid_argument&) {
        threw_ctor = true;
    }
    CHECK(threw_ctor);

    std::printf("[PASS] Qwen4ChatTemplate reasoning_effort parity (unset/medium/xhigh/low, tools, enable_thinking=false, validation)\n");
}

int main(int argc, char** argv) {
    std::string tok_path = "tests/fixtures/mini_tokenizer.json";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) {
            tok_path = argv[++i];
        } else {
            std::fprintf(stderr, "Usage: %s [--tokenizer <path>]\n", argv[0]);
            return 2;
        }
    }

    test_warmup_guard_raii();
    test_tokenizer_only_runner(tok_path);
    test_arch_family_dispatch(tok_path);
    test_flash_next_schema_and_metadata();
    test_qwen4_chat_template_reasoning_effort();

    std::printf("[PASS] ALL test_runner_seam checks passed (pure C++20, zero CUDA)!\n");
    return 0;
}
