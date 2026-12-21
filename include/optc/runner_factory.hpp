#pragma once
// Pure C++20 Runner Factory (`runner_factory.hpp`) — ZERO CUDA headers!
// Dispatches container metadata `ArchFamily` to the corresponding model runner implementation
// (or `TokenizerOnlyRunner` when launched without `--model`).

#include "chat_template.hpp"
#include "model_metadata.hpp"
#include "model_runner.hpp"
#include "tokenizer.hpp"

#include <functional>
#include <memory>

namespace optc {

std::unique_ptr<IModelRunner> create_model_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta* parsed_meta = nullptr);

// Qwen4-Exp CUDA runner entry point (implemented in `src/runners/qwen4_runner.cu`, sm_120a -rdc=false).
std::unique_ptr<IModelRunner> create_qwen4_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta);

// Dense-Hybrid CUDA runner entry point (implemented in `src/runners/dense_hybrid_runner.cu`, sm_120a -rdc=false).
std::unique_ptr<IModelRunner> create_dense_hybrid_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta);

// NemoChonk-Nano-95B-A7B EXL3 Latent-MoE CUDA runner entry point (`src/runners/nemochonk_runner.cu`, sm_120a -rdc=false).
std::unique_ptr<IModelRunner> create_nemochonk_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta);

// Flash-Next 125B EXL3 CUDA runner entry point (`src/runners/flash_next_runner.cu`, sm_120a -rdc=false).
std::unique_ptr<IModelRunner> create_flash_next_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta);

using RunnerCreateFn = std::unique_ptr<IModelRunner>(*)(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta);

// Registration hook for `ArchFamily::FLASH_NEXT_EXL3` so `src/runners/flash_next_runner.cu`
// can plug into `create_model_runner` without breaking builds where it is not yet linked.
void register_flash_next_runner_factory(RunnerCreateFn fn) noexcept;
RunnerCreateFn get_flash_next_runner_factory() noexcept;

struct FlashNextRunnerRegistrar {
    explicit FlashNextRunnerRegistrar(RunnerCreateFn fn) noexcept {
        register_flash_next_runner_factory(fn);
    }
};

} // namespace optc
