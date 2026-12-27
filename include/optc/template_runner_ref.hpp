#pragma once
// Phylotic Track E10 — Reference Modular Runner #5 (`include/optc/template_runner_ref.hpp`)
// Pure C++20 — ZERO CUDA headers!
//
// Executable template demonstrating how a new frontier Runner #5+ composes `RunnerBase`,
// `RunnerPrefixKit` (`RadixPrefixPool` + `DiskKvCache`, `0 B` idle VRAM), `IVisionEncoder`,
// KV mode advertisement, `logprobs`, `LiveTelemetryHooks`, and `PHYLOTIC_REGISTER_RUNNER`.

#include "runner_sdk.hpp"

#include <functional>
#include <memory>

namespace optc {

inline constexpr const char* kReferenceModularArchKey = "reference_modular_v1";

class ReferenceModularRunner final : public RunnerBase {
public:
    ReferenceModularRunner(
        const ServerConfig& cfg,
        std::shared_ptr<ITokenizer> tok,
        std::function<void()> finish_tok_load,
        std::shared_ptr<const IChatTemplate> chat_tmpl,
        const ParsedModelMeta& parsed_meta);

    // Exposes last vision-encode token count for diagnostics and conformance testing.
    int32_t last_encoded_vision_tokens() const noexcept { return last_vis_tokens_; }

protected:
    GenerateStats on_generate(const RunnerGenerateContext& ctx) override;
    void on_clear_caches() override;
    RunnerDiagnostics on_diagnostics() override;
    std::string on_health_extra_json() const override;
    std::string on_telemetry_extra_json() const override;

private:
    int32_t  last_vis_tokens_   = 0;
    uint64_t requests_served_   = 0;
    uint64_t total_prefix_hits_ = 0;
};

std::unique_ptr<IModelRunner> create_reference_modular_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta);

// Optional explicit symbol anchor when linked from a static archive.
bool reference_modular_runner_registered() noexcept;

} // namespace optc
