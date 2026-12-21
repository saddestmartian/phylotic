// Pure C++20 Model Runner Factory & Tokenizer-Only Loopback Runner (`runner_factory.cpp`)
// ZERO CUDA headers or runtime calls!

#include "optc/runner_factory.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

namespace optc {
namespace {

class TokenizerOnlyRunner final : public IModelRunner {
public:
    TokenizerOnlyRunner(
        const ServerConfig& cfg,
        std::shared_ptr<ITokenizer> tok,
        std::function<void()> finish_tok_load,
        std::shared_ptr<const IChatTemplate> chat_tmpl)
        : cfg_(cfg),
          tok_(std::move(tok)),
          chat_tmpl_(std::move(chat_tmpl))
    {
        if (finish_tok_load) {
            finish_tok_load();
        }
        if (!tok_) {
            throw std::invalid_argument("TokenizerOnlyRunner requires a non-null ITokenizer");
        }
        if (!chat_tmpl_) {
            chat_tmpl_ = create_chat_template("qwen4");
        }
        info_.model_id      = cfg_.model_id_override.empty() ? "Qwen4-35B-A3B-MDD" : cfg_.model_id_override;
        info_.arch_family   = "tokenizer_only";
        info_.max_context   = (cfg_.max_ctx_override > 0) ? cfg_.max_ctx_override : 16384;
        info_.vocab_size    = static_cast<int>(tok_->vocab_size());
        info_.is_gpu_engine = false;
        info_.gpu_label     = "CPU (tokenizer-only)";
        info_.kv_label      = "None";
        info_.drafter_label = "OFF";
    }

    RunnerInfo info() const override { return info_; }

    void set_live_telemetry_hooks(LiveTelemetryHooks hooks) override {
        hooks_ = hooks;
    }

    GenerateStats generate(const GenerateRequest& raw_req, TokenCallback cb) override {
        GenerateRequest req = raw_req;
        if (!req.has_temperature) req.temperature = cfg_.default_temperature;
        if (!req.has_top_p)       req.top_p       = cfg_.default_top_p;
        if (!req.has_top_k)       req.top_k       = cfg_.default_top_k;

        GenerateStats st;
        const std::string prompt = chat_tmpl_->format_prompt(req.messages, req.enable_thinking, req.tools_json);
        const auto prompt_ids = tok_->encode(prompt);
        st.prompt_tokens = static_cast<int>(prompt_ids.size());
        hooks_.emit_prefill(st.prompt_tokens, 0);

        const std::string reply =
            "optc-engine online on " + info_.gpu_label +
            " (prompt_tokens=" + std::to_string(st.prompt_tokens) + ", tokenizer-only loopback ready).";
        const auto out_ids = tok_->encode(reply);
        const int limit = (req.max_tokens > 0 && req.max_tokens < static_cast<int>(out_ids.size()))
            ? req.max_tokens : static_cast<int>(out_ids.size());

        std::string utf8_carry;
        for (int i = 0; i < limit; ++i) {
            const std::string piece = tok_->decode_stream_piece(out_ids[static_cast<size_t>(i)], utf8_carry);
            ++st.completion_tokens;
            hooks_.emit_tokens(1);
            if (!piece.empty() && !cb(piece)) break;
        }
        if (!utf8_carry.empty()) {
            (void)cb(utf8_carry);
        }
        st.finish_reason = (limit < static_cast<int>(out_ids.size())) ? "length" : "stop";
        return st;
    }

    std::string health_extra_json() const override {
        return "\"solospec_lora\":false,\"solospec_mode\":\"off\",\"solospec_attn_mode\":0,"
               "\"solospec_attn_mode_name\":\"row0_only\",\"solospec_litetree\":false,\"solospec_min_ctx\":2048,"
               "\"solospec_supertree\":false,\"solospec_supertree_depth\":3,"
               "\"drafter_v3\":false,\"drafter_dmtp\":false,\"drafter_arch\":\"none\","
               "\"spec_tree_size\":16,\"sam_max_k\":0,"
               "\"prefill_skip_head\":false,\"prefill_idx_group\":2,\"hc_nvfp4_2t_mask\":\"0x0\",\"loop_depth\":1";
    }

    std::string telemetry_extra_json() const override {
        char tb[512];
        std::snprintf(tb, sizeof(tb),
            "\"gpu_name\":\"%s\",\"kv_mode\":\"%s\",\"drafter_mode\":\"%s\",\"max_ctx\":%d,"
            "\"vram_used_mib\":0.0,\"vram_total_mib\":0.0",
            json_escape(info_.gpu_label).c_str(),
            json_escape(info_.kv_label).c_str(),
            json_escape(info_.drafter_label).c_str(),
            info_.max_context);
        return std::string(tb);
    }

    void clear_caches_and_reset_sampling() override {}

    RunnerDiagnostics diagnostics() override {
        return RunnerDiagnostics{};
    }

    bool verify_graph_determinism(int /*steps*/, int /*replays*/, std::string& /*err_out*/) override {
        return true;
    }

    void start_background_warmup() override {}
    void stop_background_warmup() override {}

private:
    ServerConfig cfg_;
    std::shared_ptr<ITokenizer> tok_;
    std::shared_ptr<const IChatTemplate> chat_tmpl_;
    RunnerInfo info_;
    LiveTelemetryHooks hooks_;
};

RunnerCreateFn g_flash_next_runner_factory = nullptr;

} // namespace

void register_flash_next_runner_factory(RunnerCreateFn fn) noexcept {
    g_flash_next_runner_factory = fn;
}

RunnerCreateFn get_flash_next_runner_factory() noexcept {
    return g_flash_next_runner_factory;
}

std::unique_ptr<IModelRunner> create_model_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta* parsed_meta)
{
    if (cfg.model_path.empty() && parsed_meta == nullptr) {
        return std::make_unique<TokenizerOnlyRunner>(
            cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl));
    }
    if (parsed_meta == nullptr) {
        throw std::invalid_argument("create_model_runner: parsed_meta is required when --model is specified");
    }

    switch (parsed_meta->shape.arch_family) {
        case ArchFamily::QWEN4_EXP:
            return create_qwen4_runner(
                cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), *parsed_meta);
        case ArchFamily::DENSE_HYBRID:
            return create_dense_hybrid_runner(
                cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), *parsed_meta);
        case ArchFamily::NEMOCHONK_LATENT_MOE:
            return create_nemochonk_runner(
                cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), *parsed_meta);
        case ArchFamily::FLASH_NEXT_EXL3:
            if (g_flash_next_runner_factory != nullptr) {
                return g_flash_next_runner_factory(
                    cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), *parsed_meta);
            }
            throw std::runtime_error(
                "ArchFamily::FLASH_NEXT_EXL3 runner is not linked or registered "
                "(link src/runners/flash_next_runner.cu or call register_flash_next_runner_factory)");
        default:
            throw std::runtime_error(
                "Unsupported ArchFamily enum value: " +
                std::to_string(static_cast<int>(parsed_meta->shape.arch_family)));
    }
}

} // namespace optc
