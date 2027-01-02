#pragma once
// Phylotic Runner #7 — MiniMax-M2 (`MiniMaxM2ForCausalLM`, e.g. MiniMax-M2.7 228.7B-A10B)
// Pure C++20 Runner Header (`include/optc/minimax_m2_runner.hpp`) — ZERO CUDA headers!
//
// Self-registers via `PHYLOTIC_REGISTER_RUNNER` under arch key `"minimax_m2"`.
// Supports:
//   - Ready-made `EXL3_MCG` (`0xCBAC1FED`) 2.0 bpw checkpoints (`55.14 GiB` -> 100% 2-Tier Zero-SSD
//     on 1x RTX 5090 32 GB VRAM + 48 GB DDR5 RAM with `K8v8` FP8 KV cache!)
//   - Custom `EXL3_MUL1` (`0x83DCD12D`) checkpoints
//   - `FP8_E4M3` backbone + `MXFP4_G32` 3-Tier NVMe checkpoints (`OPMEv001 v1`)

#include "runner_sdk.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace optc {

inline constexpr const char* kMinimaxM2ArchKey = "minimax_m2";

std::unique_ptr<IModelRunner> create_minimax_m2_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta);

// Test/verification helper: runs `forward_verify_batch(tokens, K, pos_start)` on a `MinimaxM2Runner`
// instance and returns `[K, V]` FP32 logits (throws if `runner` is not a `MinimaxM2Runner`).
void minimax_m2_debug_forward_verify_logits(
    IModelRunner& runner,
    const int32_t* h_tokens,
    int K,
    int pos_start,
    std::vector<float>& out_logits);

// Explicit symbol anchor against MSVC/linker dead-stripping of static registrar.
bool minimax_m2_runner_registered() noexcept;

} // namespace optc
