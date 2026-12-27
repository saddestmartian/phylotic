// Pure C++20 Reusable E10 Runner SDK Conformance Suite (`tests/test_runner_sdk_conformance.cpp`)
// ZERO CUDA headers required!
//
// Compile & run (VS 18 x64):
//   cl /O2 /std:c++20 /EHsc /Iinclude tests/test_runner_sdk_conformance.cpp \
//      src/runners/runner_factory.cpp src/runners/template_runner_ref.cpp
//
// Verifies:
//   1. `RunnerRegistry` static-init self-registration (`PHYLOTIC_REGISTER_RUNNER`), case-insensitive
//      lookup, deterministic listing, KV mode tables & fail-closed validation, duplicate/override rules.
//   2. `create_model_runner` dispatch to `reference_modular_v1` (via `shape.name` & `--section runner`),
//      `TokenizerOnlyRunner` fallback, dynamic `ArchFamily` override, and built-in fallback.
//   3. `RunnerBase` KV validation, `RunnerInfo`, valid JSON fragments from `health_extra_json()` /
//      `telemetry_extra_json()`, `LiveTelemetryHooks`, `tokenize_for_batch`, `decode_token_piece`,
//      `is_eos_token_id`, and `verify_graph_determinism`.
//   4. `RadixPrefixPool` + `DiskKvCache` round-trip (`flush_prefix_cache_to_disk` -> clear ->
//      `warm_prefix_cache_from_disk` -> prefix hit) and strict `0 B` idle VRAM contract.
//   5. Mock `IVisionEncoder` attach, hidden-size mismatch fail-closed, `VisionArch::UNKNOWN` & null
//      rejections, `RunnerInfo::{supports_vision, vision_arch}` update, and `encode_images` invocation.
//   6. `logprobs` + `top_logprobs` exact normalization, callback parity, zero-overhead when off, and
//      reusable `run_e10_runner_conformance_suite(...)` entrypoint for Runner #5+.

#include "optc/json_mini.hpp"
#include "optc/model_metadata.hpp"
#include "optc/model_runner.hpp"
#include "optc/runner_factory.hpp"
#include "optc/runner_registry.hpp"
#include "optc/runner_sdk.hpp"
#include "optc/template_runner_ref.hpp"
#include "optc/tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace optc;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

// Link stubs for built-in GPU factories when compiling pure-CPU conformance tests standalone
// alongside `src/runners/runner_factory.cpp` (never compiled into `phylotic-server`).
namespace {
std::atomic<int> g_builtin_qwen4_calls{0};
std::atomic<int> g_builtin_muse_calls{0};
std::atomic<int> g_builtin_nano_calls{0};
} // namespace

namespace optc {

std::unique_ptr<IModelRunner> create_qwen4_runner(
    const ServerConfig&, std::shared_ptr<ITokenizer>, std::function<void()>,
    std::shared_ptr<const IChatTemplate>, const ParsedModelMeta&)
{
    g_builtin_qwen4_calls.fetch_add(1, std::memory_order_relaxed);
    throw std::runtime_error("stub_builtin_qwen4");
}

std::unique_ptr<IModelRunner> create_dense_hybrid_runner(
    const ServerConfig&, std::shared_ptr<ITokenizer>, std::function<void()>,
    std::shared_ptr<const IChatTemplate>, const ParsedModelMeta&)
{
    g_builtin_muse_calls.fetch_add(1, std::memory_order_relaxed);
    throw std::runtime_error("stub_builtin_muse");
}

std::unique_ptr<IModelRunner> create_nemochonk_runner(
    const ServerConfig&, std::shared_ptr<ITokenizer>, std::function<void()>,
    std::shared_ptr<const IChatTemplate>, const ParsedModelMeta&)
{
    g_builtin_nano_calls.fetch_add(1, std::memory_order_relaxed);
    throw std::runtime_error("stub_builtin_nano");
}

} // namespace optc

namespace {

// Lightweight deterministic byte-level mock tokenizer (256 byte tokens + BOS/EOS).
class ByteMockTokenizer final : public ITokenizer {
public:
    bool load_from_file(const std::string& /*path*/) override { return true; }

    std::vector<int32_t> encode(
        std::string_view text,
        bool add_bos = false,
        bool /*parse_special*/ = true) const override
    {
        std::vector<int32_t> out;
        out.reserve(text.size() + (add_bos ? 1u : 0u));
        if (add_bos) out.push_back(256);
        for (char c : text) {
            out.push_back(static_cast<int32_t>(static_cast<uint8_t>(c)));
        }
        return out;
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const override {
        std::string out;
        for (int32_t id : ids) {
            if (skip_special && is_special_token(id)) continue;
            out += decode_token(id);
        }
        return out;
    }

    std::string decode_token(int32_t id) const override {
        if (id >= 0 && id < 256) return std::string(1, static_cast<char>(id));
        if (id == 256) return "<bos>";
        if (id == 257) return "<eos>";
        return "";
    }

    std::string decode_stream_piece(int32_t id, std::string& utf8_carry) const override {
        const std::string raw = decode_token(id);
        return detail::flush_utf8_stream_carry(utf8_carry, raw);
    }

    size_t vocab_size() const override { return 258; }

    int32_t token_to_id(const std::string& tok) const override {
        if (tok == "<bos>") return 256;
        if (tok == "<eos>") return 257;
        if (tok.size() == 1) return static_cast<int32_t>(static_cast<uint8_t>(tok[0]));
        return -1;
    }

    bool is_special_token(int32_t id) const override { return id == 256 || id == 257; }
    int32_t bos_token_id() const override { return 256; }
    std::vector<int32_t> eos_token_ids() const override { return {257}; }
    const char* tokenizer_kind() const noexcept override { return "byte_mock"; }
};

class MockVisionEncoder final : public IVisionEncoder {
public:
    MockVisionEncoder(VisionArch arch, int32_t hidden_size, int32_t max_imgs = 4)
        : arch_(arch), hidden_size_(hidden_size), max_imgs_(max_imgs) {}

    VisionArch arch() const noexcept override { return arch_; }
    const char* arch_name() const noexcept override { return vision_arch_name(arch_); }
    int32_t text_hidden_size() const noexcept override { return hidden_size_; }
    int32_t max_images_per_request() const noexcept override { return max_imgs_; }

    bool encode_images(
        const std::vector<ImageInput>& images,
        void* /*cuda_stream*/,
        VisionEncodeOutput& out,
        std::string& err_out) override
    {
        err_out.clear();
        out = VisionEncodeOutput{};
        out.text_hidden_size = hidden_size_;
        for (const auto& img : images) {
            if (img.data_base64.empty()) {
                err_out = "Empty base64 image payload";
                return false;
            }
            out.tokens_per_image.push_back(16);
            out.total_vis_tokens += 16;
            out.grid_thw.push_back(1);
            out.grid_thw.push_back(4);
            out.grid_thw.push_back(4);
        }
        ++encode_calls;
        return true;
    }

    int encode_calls = 0;

private:
    VisionArch arch_        = VisionArch::QWEN_VL;
    int32_t    hidden_size_ = 256;
    int32_t    max_imgs_    = 4;
};

ParsedModelMeta make_ref_meta(int hidden_size = 256) {
    ParsedModelMeta meta;
    meta.schema_version = 2;
    meta.default_max_ctx = 4096;
    meta.shape.name = kReferenceModularArchKey;
    meta.shape.hidden_size = hidden_size;
    meta.shape.vocab_size = 258;
    meta.shape.chat_template = "plain";
    meta.shape.tokenizer_type = "byte_mock";
    meta.shape.eos_token_ids = {257};
    return meta;
}

JsonVal parse_json_fragment(const std::string& fragment) {
    JsonVal root;
    const std::string wrapped = "{" + fragment + "}";
    CHECK(parse_json_root_public(wrapped, root));
    CHECK(root.kind == JsonVal::JObj);
    return root;
}

// Reusable E10 Conformance Harness that ANY Runner #5+ implementation can run against itself!
struct ConformanceExpectations {
    std::string              expected_arch_family;
    std::vector<std::string> expected_kv_modes;
    bool                     expect_vision_attach = true;
    int32_t                  model_hidden_size    = 256;
};

void run_e10_runner_conformance_suite(
    IModelRunner& runner,
    const ConformanceExpectations& exp)
{
    // 1. RunnerInfo contract
    const RunnerInfo ri = runner.info();
    CHECK(!ri.model_id.empty());
    CHECK(ri.arch_family == exp.expected_arch_family);
    CHECK(ri.max_context > 0);
    CHECK(ri.vocab_size > 0);
    CHECK(!ri.kv_label.empty());
    CHECK(ri.supported_kv_modes == exp.expected_kv_modes);

    // 2. Health & telemetry JSON must be valid JSON object fragments.
    const JsonVal hj = parse_json_fragment(runner.health_extra_json());
    CHECK(hj.get("arch_family") != nullptr);
    const JsonVal tj = parse_json_fragment(runner.telemetry_extra_json());
    CHECK(tj.get("kv_mode") != nullptr);
    CHECK(tj.get("max_ctx") != nullptr);

    // 3. LiveTelemetryHooks + deterministic text generation.
    struct HookCounters {
        int prefill_calls = 0;
        int last_prompt_n = 0;
        int last_cache_n  = 0;
        int emitted_toks  = 0;
    } hc;
    LiveTelemetryHooks hooks;
    hooks.ctx = &hc;
    hooks.note_prefill = [](void* p, int prompt_n, int cache_n) {
        auto* c = static_cast<HookCounters*>(p);
        ++c->prefill_calls;
        c->last_prompt_n = prompt_n;
        c->last_cache_n  = cache_n;
    };
    hooks.add_tokens = [](void* p, int n) {
        static_cast<HookCounters*>(p)->emitted_toks += n;
    };
    runner.set_live_telemetry_hooks(hooks);

    GenerateRequest req;
    req.use_raw_prompt = true;
    req.raw_prompt = "Shared system prompt for E10 conformance check. Question 1?";
    req.max_tokens = 24;
    req.logprobs = false;

    std::string out_text;
    const GenerateStats st = runner.generate(req, [&](const std::string& piece) {
        out_text += piece;
        return true;
    });
    CHECK(st.prompt_tokens > 0);
    CHECK(st.completion_tokens > 0);
    CHECK(st.completion_tokens <= req.max_tokens);
    CHECK(!out_text.empty());
    CHECK(st.token_logprobs.empty());
    CHECK(hc.prefill_calls == 1);
    CHECK(hc.last_prompt_n == st.prompt_tokens);
    CHECK(hc.emitted_toks == st.completion_tokens);

    // 4. Batch tokenization & streaming token decode contracts.
    std::vector<int32_t> batch_toks;
    std::string tok_err;
    CHECK(runner.tokenize_for_batch(req, batch_toks, tok_err));
    CHECK(static_cast<int>(batch_toks.size()) == st.prompt_tokens);

    std::string carry;
    std::string piece;
    CHECK(runner.decode_token_piece(static_cast<int32_t>('A'), carry, piece));
    CHECK(piece == "A");

    // 5. Logprobs contract (enabled vs disabled).
    req.logprobs = true;
    req.top_logprobs = 5;
    int lp_cb_count = 0;
    req.on_token_logprob = [&](const TokenLogprobStep& step) {
        ++lp_cb_count;
        CHECK(std::isfinite(step.logprob));
        CHECK(step.logprob <= 1e-5f);
        CHECK(static_cast<int>(step.top_logprobs.size()) == 5);
        double prob_sum = 0.0;
        for (size_t i = 0; i < step.top_logprobs.size(); ++i) {
            CHECK(std::isfinite(step.top_logprobs[i].logprob));
            CHECK(step.top_logprobs[i].logprob <= 1e-5f);
            if (i > 0) {
                CHECK(step.top_logprobs[i - 1].logprob >= step.top_logprobs[i].logprob - 1e-6f);
            }
            prob_sum += std::exp(static_cast<double>(step.top_logprobs[i].logprob));
        }
        CHECK(prob_sum > 0.0 && prob_sum <= 1.0001);
    };
    const GenerateStats st_lp = runner.generate(req, [](const std::string&) { return true; });
    CHECK(st_lp.completion_tokens > 0);
    CHECK(lp_cb_count == st_lp.completion_tokens);
    CHECK(static_cast<int>(st_lp.token_logprobs.size()) == st_lp.completion_tokens);

    // 6. Diagnostics, determinism hook, and vision encoder attachment contract.
    std::string det_err;
    CHECK(runner.verify_graph_determinism(2, 2, det_err));
    (void)runner.diagnostics();

    if (exp.expect_vision_attach) {
        std::string verr;
        auto bad_hidden = std::make_shared<MockVisionEncoder>(VisionArch::QWEN_VL, exp.model_hidden_size + 64);
        CHECK(!runner.attach_vision_encoder(bad_hidden, verr));
        CHECK(verr.find("mismatch") != std::string::npos);
        CHECK(!runner.info().supports_vision);

        auto good_enc = std::make_shared<MockVisionEncoder>(VisionArch::PIXTRAL, exp.model_hidden_size);
        CHECK(runner.attach_vision_encoder(good_enc, verr));
        CHECK(verr.empty());
        CHECK(runner.info().supports_vision);
        CHECK(runner.info().vision_arch == "pixtral");
    }

    runner.set_live_telemetry_hooks(LiveTelemetryHooks{});
}

// =============================================================================
// Suite 1: RunnerRegistry self-registration, lookup, listing, KV validation
// =============================================================================
void test_suite_1_registry() {
    auto& reg = RunnerRegistry::instance();

    // Auto-registered by PHYLOTIC_REGISTER_RUNNER in src/runners/template_runner_ref.cpp!
    CHECK(reference_modular_runner_registered());
    CHECK(reg.contains(kReferenceModularArchKey));
    CHECK(reg.contains("  REFERENCE_MODULAR_V1 \t"));

    const auto desc = reg.find("Reference_Modular_V1");
    CHECK(desc.has_value());
    CHECK(desc->arch_key == kReferenceModularArchKey);
    CHECK(desc->supports_vision_section);
    CHECK(desc->factory != nullptr);
    CHECK(desc->supported_kv_modes == (std::vector<RequestedKvMode>{
        RequestedKvMode::Bf16, RequestedKvMode::K8v8, RequestedKvMode::K4v4}));

    // Supported KV mode lookups (registered + built-in fallback + unknown fail-closed).
    CHECK(supported_kv_mode_names_for_arch_key(kReferenceModularArchKey) ==
          (std::vector<std::string>{"bf16", "k8v8", "k4v4"}));
    CHECK(supported_kv_modes_for_arch_key("qwen4_exp") ==
          supported_kv_modes_for_arch(ArchFamily::QWEN4_EXP));
    CHECK(supported_kv_modes_for_arch_key("dense_hybrid") ==
          supported_kv_modes_for_arch(ArchFamily::DENSE_HYBRID));
    CHECK(supported_kv_modes_for_arch_key("nemochonk_latent_moe") ==
          supported_kv_modes_for_arch(ArchFamily::NEMOCHONK_LATENT_MOE));
    CHECK(supported_kv_modes_for_arch_key("flash_next_exl3") ==
          supported_kv_modes_for_arch(ArchFamily::FLASH_NEXT_EXL3));
    CHECK(supported_kv_modes_for_arch_key("does_not_exist").empty());

    std::string err;
    CHECK(validate_kv_mode_for_arch_key(kReferenceModularArchKey, RequestedKvMode::Auto, err));
    CHECK(err.empty());
    CHECK(validate_kv_mode_for_arch_key(kReferenceModularArchKey, RequestedKvMode::K8v8, err));
    CHECK(err.empty());
    CHECK(!validate_kv_mode_for_arch_key(kReferenceModularArchKey, RequestedKvMode::Defect, err));
    CHECK(err.find("defect") != std::string::npos);
    CHECK(err.find("bf16") != std::string::npos && err.find("k8v8") != std::string::npos && err.find("k4v4") != std::string::npos);
    CHECK(!validate_kv_mode_for_arch_key("unknown_runner_xyz", RequestedKvMode::Auto, err));
    CHECK(!err.empty());

    // Duplicate registration rejected unless allow_override == true; invalid inputs rejected.
    RunnerDescriptor bad_empty;
    bad_empty.factory = &create_reference_modular_runner;
    CHECK(!reg.register_runner(bad_empty));
    RunnerDescriptor bad_null;
    bad_null.arch_key = "null_factory_test";
    CHECK(!reg.register_runner(bad_null));

    RunnerDescriptor custom_desc;
    custom_desc.arch_key = "custom_test_runner_z";
    custom_desc.display_name = "Custom Test Runner Z";
    custom_desc.supported_kv_modes = {RequestedKvMode::Fp16};
    custom_desc.factory = &create_reference_modular_runner;
    CHECK(reg.register_runner(custom_desc, /*allow_override=*/false));
    CHECK(!reg.register_runner(custom_desc, /*allow_override=*/false));
    custom_desc.supported_kv_modes = {RequestedKvMode::Fp16, RequestedKvMode::K4v4};
    CHECK(reg.register_runner(custom_desc, /*allow_override=*/true));
    CHECK(reg.find("custom_test_runner_z")->supported_kv_modes.size() == 2);

    // Deterministic sorted listing.
    const auto list = reg.list_registered_runners();
    CHECK(list.size() >= 2);
    for (size_t i = 1; i < list.size(); ++i) {
        CHECK(list[i - 1].arch_key < list[i].arch_key);
    }

    CHECK(reg.unregister_runner("custom_test_runner_z"));
    CHECK(!reg.contains("custom_test_runner_z"));
    std::printf("  [PASS 1/7] RunnerRegistry self-registration, lookup, listing, KV validation, & override rules\n");
}

// =============================================================================
// Suite 2: create_model_runner dispatch (Runner #5+, --section runner, fallback)
// =============================================================================
void test_suite_2_factory_dispatch() {
    auto tok = std::make_shared<ByteMockTokenizer>();
    auto tmpl = create_chat_template("plain");

    // 2A. Dispatch to reference_modular_v1 via parsed_meta->shape.name.
    {
        ServerConfig cfg;
        cfg.model_path = "synthetic_ref.jane";
        const ParsedModelMeta meta = make_ref_meta(256);
        auto runner = create_model_runner(cfg, tok, nullptr, tmpl, &meta);
        CHECK(runner != nullptr);
        CHECK(runner->info().arch_family == kReferenceModularArchKey);
    }

    // 2B. Dispatch via explicit `--section runner=reference_modular_v1` (even without parsed_meta!).
    {
        ServerConfig cfg;
        cfg.sections["runner"] = "reference_modular_v1";
        auto runner = create_model_runner(cfg, tok, nullptr, tmpl, nullptr);
        CHECK(runner != nullptr);
        CHECK(runner->info().arch_family == kReferenceModularArchKey);
    }

    // 2C. Explicit unknown `--section runner=nonexistent` fails closed.
    {
        ServerConfig cfg;
        cfg.sections["runner"] = "nonexistent_runner_xyz";
        bool threw = false;
        try {
            (void)create_model_runner(cfg, tok, nullptr, tmpl, nullptr);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }

    // 2C-bis. Whitespace-only or empty `--section runner=   ` fails closed (A2-LOW-12).
    for (const char* bad_key : {"", "   ", "\t \r\n"}) {
        ServerConfig cfg;
        cfg.sections["runner"] = bad_key;
        bool threw = false;
        try {
            (void)create_model_runner(cfg, tok, nullptr, tmpl, nullptr);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);

        // Also fail closed when parsed_meta is present!
        cfg.model_path = "synthetic_ref.jane";
        const ParsedModelMeta meta = make_ref_meta(256);
        threw = false;
        try {
            (void)create_model_runner(cfg, tok, nullptr, tmpl, &meta);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }

    // 2D. Backward-compatible TokenizerOnlyRunner when model_path is empty & parsed_meta == nullptr.
    {
        ServerConfig cfg;
        auto runner = create_model_runner(cfg, tok, nullptr, tmpl, nullptr);
        CHECK(runner != nullptr);
        CHECK(runner->info().arch_family == "tokenizer_only");
        std::string verr;
        auto enc = std::make_shared<MockVisionEncoder>(VisionArch::QWEN_VL, 256);
        CHECK(!runner->attach_vision_encoder(enc, verr));
        CHECK(!verr.empty());
    }

    // 2E. Dynamic override of a built-in ArchFamily in RunnerRegistry, then clean fallback when removed.
    {
        auto& reg = RunnerRegistry::instance();
        RunnerDescriptor qwen_override;
        qwen_override.arch_key = "qwen4_exp";
        qwen_override.display_name = "Qwen4 Test Override";
        qwen_override.supported_kv_modes = {RequestedKvMode::Bf16};
        qwen_override.factory = &create_reference_modular_runner;
        CHECK(reg.register_runner(qwen_override, /*allow_override=*/true));

        ServerConfig cfg;
        cfg.model_path = "dummy_qwen4.jane";
        ParsedModelMeta meta;
        meta.shape = ModelShape::qwen4_35b_a3b(true);
        auto runner = create_model_runner(cfg, tok, nullptr, tmpl, &meta);
        CHECK(runner != nullptr);
        CHECK(runner->info().arch_family == kReferenceModularArchKey);

        CHECK(reg.unregister_runner("qwen4_exp"));
        const int before = g_builtin_qwen4_calls.load(std::memory_order_relaxed);
        bool fell_back = false;
        try {
            (void)create_model_runner(cfg, tok, nullptr, tmpl, &meta);
        } catch (const std::runtime_error& e) {
            fell_back = (std::string(e.what()) == "stub_builtin_qwen4");
        }
        CHECK(fell_back);
        CHECK(g_builtin_qwen4_calls.load(std::memory_order_relaxed) == before + 1);
    }

    std::printf("  [PASS 2/7] create_model_runner dispatch (reference_modular_v1, --section runner, override, built-in fallback)\n");
}

// =============================================================================
// Suite 3: RunnerBase KV mode validation, ServerConfig sections, & JSON hooks
// =============================================================================
void test_suite_3_runner_base_kv_and_json() {
    auto tok = std::make_shared<ByteMockTokenizer>();
    auto tmpl = create_chat_template("plain");
    const ParsedModelMeta meta = make_ref_meta(256);

    // Valid KV modes construct cleanly and advertise exact mode.
    for (RequestedKvMode m : {RequestedKvMode::Auto, RequestedKvMode::Bf16, RequestedKvMode::K8v8, RequestedKvMode::K4v4}) {
        ServerConfig cfg;
        apply_requested_kv_mode(cfg, m);
        cfg.vision_section_path = "dummy_vision.jane";
        cfg.sections["vision"] = "dummy_vision.jane";
        auto runner = create_reference_modular_runner(cfg, tok, nullptr, tmpl, meta);
        const RunnerInfo ri = runner->info();
        const std::string expected_kv = (m == RequestedKvMode::Auto) ? "bf16" : kv_mode_name(m);
        CHECK(ri.kv_label == expected_kv);
        CHECK(ri.supported_kv_modes == (std::vector<std::string>{"bf16", "k8v8", "k4v4"}));
        CHECK(runner->is_eos_token_id(257));
        CHECK(!runner->is_eos_token_id(65));

        const RunnerDiagnostics d = runner->diagnostics();
        const bool expect_quant = (m == RequestedKvMode::K8v8 || m == RequestedKvMode::K4v4);
        CHECK(d.k8v8_or_k4v4_only == expect_quant);
        CHECK(d.leaked_bf16_snapshot_bytes == 0);
    }

    // Unsupported KV modes MUST fail closed with clear diagnostic enumerating supported modes.
    for (RequestedKvMode bad : {RequestedKvMode::Fp16, RequestedKvMode::Nvfp4, RequestedKvMode::K6v4, RequestedKvMode::Defect}) {
        ServerConfig cfg;
        apply_requested_kv_mode(cfg, bad);
        bool threw = false;
        std::string msg;
        try {
            (void)create_reference_modular_runner(cfg, tok, nullptr, tmpl, meta);
        } catch (const std::invalid_argument& e) {
            threw = true;
            msg = e.what();
        }
        CHECK(threw);
        CHECK(msg.find(kv_mode_name(bad)) != std::string::npos);
        CHECK(msg.find("bf16") != std::string::npos && msg.find("k8v8") != std::string::npos && msg.find("k4v4") != std::string::npos);
    }

    std::printf("  [PASS 3/7] RunnerBase KV mode validation (fail-closed), ServerConfig sections, diagnostics, & EOS\n");
}

// =============================================================================
// Suite 4: RadixPrefixPool + DiskKvCache round-trip & 0 B idle VRAM contract
// =============================================================================
void test_suite_4_radix_and_disk_kv_roundtrip() {
    auto tok = std::make_shared<ByteMockTokenizer>();
    auto tmpl = create_chat_template("plain");
    const ParsedModelMeta meta = make_ref_meta(256);

    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path temp_dir =
        std::filesystem::temp_directory_path() / ("phylotic_e10_sdk_test_" + std::to_string(now_ns));
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);

    struct TempCleanup {
        std::filesystem::path dir;
        ~TempCleanup() {
            std::error_code e;
            std::filesystem::remove_all(dir, e);
        }
    } cleanup{temp_dir};

    ServerConfig cfg;
    cfg.kv_cache_dir = temp_dir.string();
    cfg.kv_cache_max_gb = 1;
    cfg.prefix_ram_mb = 16;

    auto runner = std::make_unique<ReferenceModularRunner>(cfg, tok, nullptr, tmpl, meta);
    CHECK(runner->prefix_kit().disk_enabled());
    CHECK(runner->prefix_kit().stats().total_vram_bytes == 0);

    // First prompt populates RadixPrefixPool (cache_n == 0).
    GenerateRequest r1;
    r1.use_raw_prompt = true;
    r1.raw_prompt = "You are a helpful modular assistant. Shared context block ABCDEF123456. Turn 1:";
    r1.max_tokens = 12;
    const GenerateStats s1 = runner->generate(r1, [](const std::string&) { return true; });
    CHECK(s1.cache_n == 0);
    CHECK(runner->prefix_kit().stats().node_count >= 1);
    CHECK(runner->prefix_kit().stats().total_ram_bytes > 0);
    CHECK(runner->prefix_kit().stats().total_vram_bytes == 0); // Strict 0 B idle VRAM!

    // Second prompt sharing the exact prefix gets a live RadixPrefixPool mid-edge prefix match
    // (splitting the shared prefix edge cleanly at the divergence point).
    GenerateRequest r2 = r1;
    r2.raw_prompt = "You are a helpful modular assistant. Shared context block ABCDEF123456. Turn 2: follow-up!";
    const GenerateStats s2 = runner->generate(r2, [](const std::string&) { return true; });
    CHECK(s2.cache_n >= 70);
    CHECK(runner->prefix_kit().stats().node_count >= 3); // shared internal split node + 2 leaves
    CHECK(runner->prefix_kit().stats().total_vram_bytes == 0);

    // Third prompt sharing the split internal prefix node increments `RadixPrefixPoolStats::hits`.
    GenerateRequest r2b = r1;
    r2b.raw_prompt = "You are a helpful modular assistant. Shared context block ABCDEF123456. Turn 3: another branch";
    const GenerateStats s2b = runner->generate(r2b, [](const std::string&) { return true; });
    CHECK(s2b.cache_n >= 70);
    CHECK(runner->prefix_kit().stats().hits >= 1);
    CHECK(runner->prefix_kit().stats().total_vram_bytes == 0);

    // Flush to DiskKvCache, wipe in-memory RadixPrefixPool, warm back from disk, and verify hit!
    const size_t flushed = runner->flush_prefix_cache_to_disk();
    CHECK(flushed >= 2);

    runner->clear_caches_and_reset_sampling();
    CHECK(runner->prefix_kit().stats().node_count == 0);
    CHECK(runner->prefix_kit().stats().total_ram_bytes == 0);
    CHECK(runner->prefix_kit().stats().total_vram_bytes == 0);

    const size_t warmed = runner->warm_prefix_cache_from_disk();
    CHECK(warmed == flushed);
    CHECK(runner->prefix_kit().stats().node_count >= 2);
    CHECK(runner->prefix_kit().stats().total_vram_bytes == 0);

    const GenerateStats s3 = runner->generate(r2, [](const std::string&) { return true; });
    CHECK(s3.cache_n == s2.prompt_tokens); // Exact warmed full-prompt hit!
    CHECK(runner->prefix_kit().stats().total_vram_bytes == 0);

    std::printf("  [PASS 4/7] RadixPrefixPool + DiskKvCache round-trip (flushed=%zu, warmed=%zu, 0 B idle VRAM)\n",
                flushed, warmed);
}

// =============================================================================
// Suite 5: Mock IVisionEncoder attach, mismatch fail-closed, & image encoding
// =============================================================================
void test_suite_5_vision_encoder_attach() {
    auto tok = std::make_shared<ByteMockTokenizer>();
    auto tmpl = create_chat_template("plain");
    const ParsedModelMeta meta = make_ref_meta(256);

    ServerConfig cfg;
    auto runner = std::make_unique<ReferenceModularRunner>(cfg, tok, nullptr, tmpl, meta);
    CHECK(!runner->info().supports_vision);
    CHECK(runner->info().vision_arch.empty());

    // Fail-closed on null encoder.
    std::string err;
    CHECK(!runner->attach_vision_encoder(nullptr, err));
    CHECK(!err.empty());

    // Fail-closed on VisionArch::UNKNOWN.
    auto unknown_enc = std::make_shared<MockVisionEncoder>(VisionArch::UNKNOWN, 256);
    CHECK(!runner->attach_vision_encoder(unknown_enc, err));
    CHECK(!err.empty());

    // Fail-closed on text_hidden_size mismatch (512 != 256).
    auto mismatch_enc = std::make_shared<MockVisionEncoder>(VisionArch::QWEN_VL, 512);
    CHECK(!runner->attach_vision_encoder(mismatch_enc, err));
    CHECK(err.find("512") != std::string::npos && err.find("256") != std::string::npos);
    CHECK(!runner->info().supports_vision);

    // Fail-closed encoding images before any encoder is attached.
    std::vector<ImageInput> imgs(1);
    imgs[0].media_type = "image/png";
    imgs[0].data_base64 = "iVBORw0KGgo=";
    VisionEncodeOutput vis_out;
    CHECK(!runner->encode_images(imgs, nullptr, vis_out, err));
    CHECK(!err.empty());

    // Valid encoder attaches cleanly and updates RunnerInfo + health/telemetry JSON.
    auto ok_enc = std::make_shared<MockVisionEncoder>(VisionArch::QWEN_VL, 256, /*max_imgs=*/2);
    CHECK(runner->attach_vision_encoder(ok_enc, err));
    CHECK(err.empty());
    CHECK(runner->has_vision_encoder());
    CHECK(runner->info().supports_vision);
    CHECK(runner->info().vision_arch == "qwen_vl");

    const JsonVal hj = parse_json_fragment(runner->health_extra_json());
    CHECK(hj.get("supports_vision") != nullptr && hj.get("supports_vision")->b == true);
    CHECK(hj.get("vision_arch") != nullptr && hj.get("vision_arch")->str == "qwen_vl");

    // Encode valid image batch & enforce max_images_per_request cap.
    CHECK(runner->encode_images(imgs, nullptr, vis_out, err));
    CHECK(err.empty());
    CHECK(vis_out.total_vis_tokens == 16);
    CHECK(vis_out.text_hidden_size == 256);
    CHECK(ok_enc->encode_calls == 1);

    std::vector<ImageInput> too_many(3, imgs[0]);
    CHECK(!runner->encode_images(too_many, nullptr, vis_out, err));
    CHECK(err.find("max_images_per_request") != std::string::npos);

    std::printf("  [PASS 5/7] Mock IVisionEncoder attach + hidden-size mismatch fail-closed + encode_images\n");
}

// =============================================================================
// Suite 6: Reusable E10 Conformance Harness on Reference Modular Runner #5
// =============================================================================
void test_suite_6_reusable_conformance_harness() {
    auto tok = std::make_shared<ByteMockTokenizer>();
    auto tmpl = create_chat_template("plain");
    const ParsedModelMeta meta = make_ref_meta(256);

    ServerConfig cfg;
    cfg.model_path = "conformance_ref.jane";
    auto runner = create_model_runner(cfg, tok, nullptr, tmpl, &meta);
    CHECK(runner != nullptr);

    ConformanceExpectations exp;
    exp.expected_arch_family = kReferenceModularArchKey;
    exp.expected_kv_modes = {"bf16", "k8v8", "k4v4"};
    exp.expect_vision_attach = true;
    exp.model_hidden_size = 256;

    run_e10_runner_conformance_suite(*runner, exp);
    std::printf("  [PASS 6/7] Reusable E10 Conformance Harness (logprobs, telemetry, JSON, vision, determinism)\n");
}

// =============================================================================
// Suite 7: Axis-2 Pro Review Regressions (HIGH-4, HIGH-5, HIGH-6, MED-10)
// =============================================================================
class ZeroHiddenTestRunner final : public RunnerBase {
public:
    ZeroHiddenTestRunner(
        const ServerConfig& cfg,
        std::shared_ptr<ITokenizer> tok,
        std::shared_ptr<const IChatTemplate> tmpl,
        const ParsedModelMeta& meta)
        : RunnerBase([&]() {
              RunnerInitParams p;
              p.cfg = cfg;
              p.tokenizer = std::move(tok);
              p.chat_template = std::move(tmpl);
              p.parsed_meta = meta;
              p.arch_key = "zero_hidden_test_runner";
              p.supported_kv_modes = {RequestedKvMode::Bf16};
              p.default_kv_mode = RequestedKvMode::Bf16;
              p.supports_vision_section = true;
              return p;
          }()) {}

    int idle_release_calls = 0;
    int node_release_calls = 0;
    int vision_changed_calls = 0;

protected:
    GenerateStats on_generate(const RunnerGenerateContext& ctx) override {
        // Insert a node with dummy VRAM handle to verify IdleVramGuard invokes virtual hooks!
        if (!ctx.prompt_tokens.empty()) {
            (void)prefix_kit_.store_prefix(
                ctx.prompt_tokens, std::vector<uint8_t>{1, 2, 3, 4}, 4, /*vram_bytes=*/64, /*kv_page_id=*/7);
        }
        GenerateStats st;
        st.prompt_tokens = static_cast<int>(ctx.prompt_tokens.size());
        return st;
    }

    void on_release_vram_node(const RadixPrefixPool<std::vector<uint8_t>>::Node& node) override {
        if (node.kv_page_id == 7) {
            ++node_release_calls;
        }
    }

    void on_idle_vram_release() override {
        ++idle_release_calls;
    }

    void on_vision_encoder_changed() override {
        ++vision_changed_calls;
    }
};

void test_suite_7_axis2_regressions() {
    auto tok = std::make_shared<ByteMockTokenizer>();
    auto tmpl = create_chat_template("plain");

    // 7A. Cross-image prefix cache isolation (A2-HIGH-4):
    // Same prompt text + different images MUST NOT trigger a false prefix cache hit or pollute prefix_kit_.
    {
        ServerConfig cfg;
        const ParsedModelMeta meta = make_ref_meta(256);
        auto runner = std::make_unique<ReferenceModularRunner>(cfg, tok, nullptr, tmpl, meta);
        auto enc = std::make_shared<MockVisionEncoder>(VisionArch::QWEN_VL, 256, /*max_imgs=*/4);
        std::string verr;
        CHECK(runner->attach_vision_encoder(enc, verr));
        CHECK(verr.empty());

        GenerateRequest text_seed;
        text_seed.use_raw_prompt = true;
        text_seed.raw_prompt = "Describe the image in detail.";
        text_seed.max_tokens = 16;
        (void)runner->generate(text_seed, [](const std::string&) { return true; });
        const size_t nodes_before_img = runner->prefix_kit().stats().node_count;
        CHECK(nodes_before_img >= 1);

        GenerateRequest req_a = text_seed;
        ImageInput img_a;
        img_a.media_type = "image/png";
        img_a.data_base64 = "AAAA_IMAGE_ONE";
        req_a.images.push_back(img_a);

        const GenerateStats sa = runner->generate(req_a, [](const std::string&) { return true; });
        CHECK(sa.cache_n == 0); // Must bypass text-only prefix cache when images are present!
        CHECK(runner->last_encoded_vision_tokens() == 16);
        CHECK(runner->prefix_kit().stats().node_count == nodes_before_img);

        GenerateRequest req_b = req_a;
        req_b.images[0].data_base64 = "BBBB_IMAGE_TWO";
        const GenerateStats sb = runner->generate(req_b, [](const std::string&) { return true; });
        CHECK(sb.cache_n == 0); // No false cache hit across distinct images!
        CHECK(runner->last_encoded_vision_tokens() == 16);
        CHECK(runner->prefix_kit().stats().node_count == nodes_before_img);
        CHECK(enc->encode_calls == 2);
    }

    // 7B. prefix_kit_ cleared on vision encoder swap & detach (A2-HIGH-4 / A2-HIGH-5).
    {
        ServerConfig cfg;
        const ParsedModelMeta meta = make_ref_meta(256);
        auto runner = std::make_unique<ReferenceModularRunner>(cfg, tok, nullptr, tmpl, meta);

        GenerateRequest text_req;
        text_req.use_raw_prompt = true;
        text_req.raw_prompt = "Cached text prompt before vision attach.";
        text_req.max_tokens = 8;
        (void)runner->generate(text_req, [](const std::string&) { return true; });
        CHECK(runner->prefix_kit().stats().node_count >= 1);

        auto enc1 = std::make_shared<MockVisionEncoder>(VisionArch::QWEN_VL, 256);
        std::string verr;
        CHECK(runner->attach_vision_encoder(enc1, verr));
        CHECK(runner->prefix_kit().stats().node_count == 0); // Cleared on attach!

        (void)runner->generate(text_req, [](const std::string&) { return true; });
        CHECK(runner->prefix_kit().stats().node_count >= 1);

        auto enc2 = std::make_shared<MockVisionEncoder>(VisionArch::PIXTRAL, 256);
        CHECK(runner->attach_vision_encoder(enc2, verr));
        CHECK(runner->prefix_kit().stats().node_count == 0); // Cleared on swap!
        CHECK(runner->info().vision_arch == "pixtral");

        (void)runner->generate(text_req, [](const std::string&) { return true; });
        CHECK(runner->prefix_kit().stats().node_count >= 1);

        runner->detach_vision_encoder();
        CHECK(runner->prefix_kit().stats().node_count == 0); // Cleared on detach!
        CHECK(!runner->has_vision_encoder());
        CHECK(!runner->info().supports_vision);
        CHECK(runner->info().vision_arch.empty());
    }

    // 7C. RunnerPrefixKit::store_prefix oversized ram_bytes > max_ram_bytes_ returns kInvalidNode (A2-MED-10).
    {
        RunnerPrefixKit<std::vector<uint8_t>> kit(/*chunk_tokens=*/1, /*max_ram_bytes=*/64);
        const std::vector<int32_t> t1 = {1, 2, 3, 4};
        const std::vector<int32_t> t2 = {5, 6, 7, 8};

        const auto id_ok = kit.store_prefix(t1, std::vector<uint8_t>(32, 0xAB), /*ram_bytes=*/32);
        CHECK(id_ok != RunnerPrefixKit<std::vector<uint8_t>>::Pool::kInvalidNode);
        CHECK(kit.stats().node_count == 1);

        const auto id_over = kit.store_prefix(t2, std::vector<uint8_t>(128, 0xCD), /*ram_bytes=*/128);
        CHECK(id_over == RunnerPrefixKit<std::vector<uint8_t>>::Pool::kInvalidNode);
        // Existing cached prefix must remain intact and unaffected!
        CHECK(kit.stats().node_count == 1);
        CHECK(kit.match_longest(t1).matched_tokens == t1.size());
    }

    // 7D. warm_from_disk_custom skips entries whose deserialized ram_bytes > max_ram_bytes_ (A2-MED-10).
    {
        const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        const std::filesystem::path temp_dir =
            std::filesystem::temp_directory_path() / ("phylotic_e10_warm_cap_" + std::to_string(now_ns));
        std::error_code ec;
        std::filesystem::remove_all(temp_dir, ec);
        struct Cleanup {
            std::filesystem::path d;
            ~Cleanup() { std::error_code e; std::filesystem::remove_all(d, e); }
        } cleanup{temp_dir};

        RunnerPrefixKit<std::vector<uint8_t>> kit(1, 256);
        kit.configure_disk(temp_dir.string(), 1, "fp_test", "bf16");
        const std::vector<int32_t> toks = {10, 20, 30, 40};
        CHECK(kit.store_prefix(toks, std::vector<uint8_t>(16, 1), 16) !=
              RunnerPrefixKit<std::vector<uint8_t>>::Pool::kInvalidNode);
        CHECK(kit.flush_to_disk() == 1);
        kit.clear();

        // Lower RAM budget to 64 bytes, while custom deserializer reports expanded ram_bytes = 512 > 64.
        kit.set_ram_budget_bytes(64);
        const size_t warmed = kit.warm_from_disk_custom(
            [](const std::vector<uint8_t>& raw, std::vector<uint8_t>& out, size_t& ram_bytes) {
                out = raw;
                ram_bytes = 512; // Exceeds max_ram_bytes_ (64)
                return true;
            });
        CHECK(warmed == 0);
        CHECK(kit.stats().node_count == 0);
    }

    // 7E. expected_text_hidden_size_ <= 0 fails closed on attach_vision_encoder (A2-HIGH-6),
    //     prefix_ram_mb overflow clamps cleanly, and IdleVramGuard invokes virtual release hooks (A2-MED-10).
    {
        ServerConfig cfg;
        cfg.prefix_ram_mb = (std::numeric_limits<size_t>::max)() / 2; // Would overflow * 1 MiB without clamping!
        ParsedModelMeta zero_meta;
        zero_meta.shape.hidden_size = 0; // Unset / invalid hidden size
        zero_meta.shape.vocab_size = 258;
        zero_meta.shape.chat_template = "plain";

        ZeroHiddenTestRunner zrunner(cfg, tok, tmpl, zero_meta);
        CHECK(zrunner.prefix_kit().max_ram_bytes() == (std::numeric_limits<size_t>::max)());

        auto enc = std::make_shared<MockVisionEncoder>(VisionArch::QWEN_VL, 256);
        std::string verr;
        CHECK(!zrunner.attach_vision_encoder(enc, verr));
        CHECK(!verr.empty());
        CHECK(!zrunner.has_vision_encoder());
        CHECK(!zrunner.info().supports_vision);
        CHECK(zrunner.vision_changed_calls == 0);

        GenerateRequest greq;
        greq.use_raw_prompt = true;
        greq.raw_prompt = "Trigger idle vram hook";
        (void)zrunner.generate(greq, [](const std::string&) { return true; });
        CHECK(zrunner.idle_release_calls == 1);
        CHECK(zrunner.node_release_calls == 1);
        CHECK(zrunner.prefix_kit().stats().total_vram_bytes == 0);
    }

    // 7F. ReferenceModularRunner without `--model` (hidden_size == 0) defaults to expected_text_hidden_size_ == 2048 (A2-HIGH-6).
    {
        ServerConfig cfg;
        cfg.sections["runner"] = "reference_modular_v1";
        auto runner = create_model_runner(cfg, tok, nullptr, tmpl, nullptr);
        CHECK(runner != nullptr);

        std::string verr;
        auto wrong_enc = std::make_shared<MockVisionEncoder>(VisionArch::QWEN_VL, 256);
        CHECK(!runner->attach_vision_encoder(wrong_enc, verr));
        CHECK(verr.find("2048") != std::string::npos);

        auto right_enc = std::make_shared<MockVisionEncoder>(VisionArch::QWEN_VL, 2048);
        CHECK(runner->attach_vision_encoder(right_enc, verr));
        CHECK(verr.empty());
        CHECK(runner->info().supports_vision);
    }

    std::printf("  [PASS 7/7] Axis-2 regressions (cross-image isolation, vision swap clear, oversized store/warm, hidden<=0 fail-closed, idle VRAM hooks)\n");
}

} // namespace

int main() {
    std::printf("[TEST] Track E10 Modular Runner SDK Conformance Suite (L0 CPU)\n");
    test_suite_1_registry();
    test_suite_2_factory_dispatch();
    test_suite_3_runner_base_kv_and_json();
    test_suite_4_radix_and_disk_kv_roundtrip();
    test_suite_5_vision_encoder_attach();
    test_suite_6_reusable_conformance_harness();
    test_suite_7_axis2_regressions();
    std::printf("[ALL PASS] test_runner_sdk_conformance: 7/7 suites passed!\n");
    return 0;
}
