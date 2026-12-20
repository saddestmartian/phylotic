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

} // namespace optc
