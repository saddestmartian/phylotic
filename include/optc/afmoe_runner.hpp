#pragma once
// Phylotic Runner #6 — Arcee AFMoE (`AfmoeForCausalLM`, e.g. Neo-Lite 206B-A4B / Trinity-Large)
// Pure C++20 Runner Header (`include/optc/afmoe_runner.hpp`) — ZERO CUDA headers!
//
// Self-registers via `PHYLOTIC_REGISTER_RUNNER` under arch key `"afmoe"`.
// Supports:
//   - Path A: M5 2-Tier VRAM Hot Pool + Pinned Host RAM Cold Stream (`EXL3_MUL1` slabs, 0 SSD paging)
//   - Path B: 100% All-VRAM resident (`slots_per_layer == E`, e.g. REAP-pruned EXL3 checkpoints)
//   - Path C: M5 3-Tier VRAM + Pinned Host RAM + Direct IOCP NVMe (`MXFP4_G32` or `EXL3_MUL1` `OPMEv001`)

#include "runner_sdk.hpp"

#include <functional>
#include <memory>

namespace optc {

inline constexpr const char* kAfmoeArchKey = "afmoe";

std::unique_ptr<IModelRunner> create_afmoe_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta);

// Explicit symbol anchor against MSVC/linker dead-stripping of static registrar.
bool afmoe_runner_registered() noexcept;

} // namespace optc
