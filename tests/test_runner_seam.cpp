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

    // 4. model_path set without parsed_meta -> throws std::invalid_argument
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

    std::printf("[PASS] create_model_runner() ArchFamily dispatch (QWEN4_EXP, DENSE_HYBRID, NEMOCHONK, missing meta)\n");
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

    std::printf("[PASS] ALL test_runner_seam checks passed (pure C++20, zero CUDA)!\n");
    return 0;
}
