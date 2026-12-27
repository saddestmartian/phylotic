// Phylotic Track E10 — Reference Modular Runner #5 (`src/runners/template_runner_ref.cpp`)
// Pure C++20 — ZERO CUDA headers!
// Self-registers via `PHYLOTIC_REGISTER_RUNNER` without modifying `runner_factory.cpp`.

#include "optc/template_runner_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace optc {
namespace {

RunnerInitParams make_reference_init_params(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta)
{
    RunnerInitParams p;
    p.cfg                     = cfg;
    p.tokenizer               = std::move(tok);
    p.finish_tok_load         = std::move(finish_tok_load);
    p.chat_template           = std::move(chat_tmpl);
    p.parsed_meta             = parsed_meta;
    if (p.parsed_meta.shape.hidden_size <= 0) {
        p.parsed_meta.shape.hidden_size = 2048;
    }
    p.arch_key                = kReferenceModularArchKey;
    p.supported_kv_modes      = {RequestedKvMode::Bf16, RequestedKvMode::K8v8, RequestedKvMode::K4v4};
    p.default_kv_mode         = RequestedKvMode::Bf16;
    p.supports_vision_section = true;
    p.is_gpu_engine           = false;
    p.gpu_label               = "CPU (reference_modular_v1)";
    p.drafter_label           = "OFF";
    p.prefix_chunk_tokens     = 1;
    p.default_prefix_ram_mb   = 64;
    return p;
}

std::vector<uint8_t> make_prefix_snapshot_bytes(const std::vector<int32_t>& prompt_tokens) {
    // Deterministic compact KV-state stand-in payload (8 bytes per token, zero VRAM).
    std::vector<uint8_t> buf(prompt_tokens.size() * 8u, 0);
    for (size_t i = 0; i < prompt_tokens.size(); ++i) {
        const uint64_t sig = static_cast<uint64_t>(static_cast<uint32_t>(prompt_tokens[i])) * 0x9E3779B97F4A7C15ULL;
        std::memcpy(buf.data() + i * 8u, &sig, sizeof(sig));
    }
    return buf;
}

} // namespace

ReferenceModularRunner::ReferenceModularRunner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta)
    : RunnerBase(make_reference_init_params(
          cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), parsed_meta))
{
}

GenerateStats ReferenceModularRunner::on_generate(const RunnerGenerateContext& ctx) {
    GenerateStats st;
    st.prompt_tokens = static_cast<int>(ctx.prompt_tokens.size());

    // 1. Optional multimodal vision encoding when request carries images.
    last_vis_tokens_ = 0;
    const auto req_images = RunnerServiceKit::request_images_view(ctx.request);
    const bool has_images = !req_images.empty();
    if (has_images) {
        std::vector<ImageInput> imgs(req_images.begin(), req_images.end());
        VisionEncodeOutput vis_out;
        std::string vis_err;
        if (!encode_images(ctx.vision_encoder, imgs, /*cuda_stream=*/nullptr, vis_out, vis_err)) {
            throw std::runtime_error("ReferenceModularRunner vision encode failed: " + vis_err);
        }
        last_vis_tokens_ = vis_out.total_vis_tokens;
    }

    // 2. Multi-branch RadixPrefixPool longest-prefix lookup + live prefill telemetry.
    // Bypass text-only prefix cache for multimodal requests so distinct images never collide.
    if (!has_images) {
        const auto match = prefix_kit_.match_longest(ctx.prompt_tokens);
        st.cache_n = static_cast<int>(match.matched_tokens);
        if (st.cache_n > 0) {
            ++total_prefix_hits_;
        }
    } else {
        st.cache_n = 0;
    }
    ctx.hooks.emit_prefill(st.prompt_tokens, st.cache_n);

    // 3. Persist prompt prefix snapshot into RadixPrefixPool (strict `0 B` idle VRAM).
    if (!has_images && !ctx.prompt_tokens.empty()) {
        std::vector<uint8_t> snap = make_prefix_snapshot_bytes(ctx.prompt_tokens);
        const size_t snap_bytes = snap.size();
        (void)prefix_kit_.store_prefix(ctx.prompt_tokens, std::move(snap), snap_bytes, /*vram_bytes=*/0);
    }

    // 4. Deterministic reference forward/decode loop with optional exact OpenAI logprobs.
    const std::string reply =
        "reference_modular_v1 ok (kv=" + info_.kv_label +
        ", prompt=" + std::to_string(st.prompt_tokens) +
        ", cache=" + std::to_string(st.cache_n) +
        ", vis_tokens=" + std::to_string(last_vis_tokens_) + ").";
    const std::vector<int32_t> out_ids = tok_->encode(reply);
    const int limit = (ctx.request.max_tokens > 0 && ctx.request.max_tokens < static_cast<int>(out_ids.size()))
        ? ctx.request.max_tokens
        : static_cast<int>(out_ids.size());

    const int vocab_n = (std::max)(1, info_.vocab_size);
    std::vector<float> logits;
    if (ctx.request.logprobs) {
        st.token_logprobs.reserve(static_cast<size_t>(limit));
        logits.assign(static_cast<size_t>(vocab_n), -8.0f);
    }

    std::string utf8_carry;
    for (int i = 0; i < limit; ++i) {
        const int32_t raw_tid = out_ids[static_cast<size_t>(i)];
        const int32_t tid     = (raw_tid >= 0 && raw_tid < vocab_n) ? raw_tid : 0;

        if (ctx.request.logprobs) {
            // Reset sparse candidate logits around `tid` and compute exact FP64-LSE logprobs.
            std::fill(logits.begin(), logits.end(), -12.0f);
            logits[static_cast<size_t>(tid)] = 4.5f;
            for (int alt = 1; alt <= 8 && alt < vocab_n; ++alt) {
                const size_t idx = static_cast<size_t>((tid + alt * 13 + i) % vocab_n);
                if (idx != static_cast<size_t>(tid)) {
                    logits[idx] = 4.5f - 0.9f * static_cast<float>(alt);
                }
            }
            RunnerServiceKit::record_token_logprob_from_logits(
                ctx.request, *tok_, logits.data(), vocab_n, tid, st);
        }

        const std::string piece = tok_->decode_stream_piece(raw_tid, utf8_carry);
        ++st.completion_tokens;
        ctx.hooks.emit_tokens(1);
        if (!piece.empty() && ctx.callback && !ctx.callback(piece)) {
            break;
        }
    }
    if (!utf8_carry.empty() && ctx.callback) {
        (void)ctx.callback(utf8_carry);
    }

    ++requests_served_;
    st.finish_reason = (limit < static_cast<int>(out_ids.size())) ? "length" : "stop";
    return st;
}

void ReferenceModularRunner::on_clear_caches() {
    last_vis_tokens_ = 0;
}

RunnerDiagnostics ReferenceModularRunner::on_diagnostics() {
    RunnerDiagnostics d;
    d.k8v8_or_k4v4_only = (active_kv_mode_ == RequestedKvMode::K8v8 ||
                           active_kv_mode_ == RequestedKvMode::K4v4);
    d.leaked_bf16_snapshot_bytes = 0;
    return d;
}

std::string ReferenceModularRunner::on_health_extra_json() const {
    return "\"reference_modular_v1\":true,\"requests_served\":" + std::to_string(requests_served_);
}

std::string ReferenceModularRunner::on_telemetry_extra_json() const {
    return "\"reference_requests_served\":" + std::to_string(requests_served_) +
           ",\"reference_prefix_hits\":" + std::to_string(total_prefix_hits_) +
           ",\"reference_last_vis_tokens\":" + std::to_string(last_vis_tokens_);
}

std::unique_ptr<IModelRunner> create_reference_modular_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta)
{
    return std::make_unique<ReferenceModularRunner>(
        cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), parsed_meta);
}

PHYLOTIC_REGISTER_RUNNER(g_reference_modular_runner_reg, RunnerDescriptor{
    kReferenceModularArchKey,
    "Reference Modular Runner #5 (SDK Example)",
    {RequestedKvMode::Bf16, RequestedKvMode::K8v8, RequestedKvMode::K4v4},
    "plain",
    "qwen4_bpe",
    /*supports_vision_section=*/true,
    &create_reference_modular_runner,
});

bool reference_modular_runner_registered() noexcept {
    return g_reference_modular_runner_reg.registered &&
           RunnerRegistry::instance().contains(kReferenceModularArchKey);
}

} // namespace optc
