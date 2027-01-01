#pragma once
// Phylotic Runner #5 — Inkling-2-Mini (Looped MoE) Runner Header (`include/optc/inkling2_runner.hpp`)
// Pure C++20 — ZERO CUDA headers!
//
// Self-registers via `PHYLOTIC_REGISTER_RUNNER` under arch key `"inkling2_loop"`.
// Supports native 3-pass middle-layer looping (core 6..18 x 3 = 48 effective layers),
// Block Attention Residuals (AttnRes), cross-pass MessageGate controllers, static + dynamic
// causal short convolutions, SWA-1024 + Full GQA attention with RelPosBias + sink logits,
// native Blackwell NVFP4 (L0..19) + MXFP8 (L20..23) SiTU-GLU MoE, and FP8-E4M3 dense projections.

#include "runner_sdk.hpp"

#include <functional>
#include <memory>

namespace optc {

inline constexpr const char* kInkling2ArchKey = "inkling2_loop";

std::unique_ptr<IModelRunner> create_inkling2_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta);

// Explicit symbol anchor against MSVC/linker dead-stripping of static registrar.
bool inkling2_runner_registered() noexcept;

} // namespace optc
