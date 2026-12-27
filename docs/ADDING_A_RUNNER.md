# Adding a New Model Runner (Runner #5+ Onboarding Guide)

Phylotic separates HTTP serving, chat templating, tokenization, prefix caching, vision attachment, and KV-mode validation from model-specific forward execution via the **E10 Modular Runner SDK**.

New model architectures can be onboarded without modifying `src/runners/runner_factory.cpp`, `include/optc/model_shape.hpp`, or `include/optc/http_server.hpp`.

---

## Architecture Overview

| Layer | Header / File | Role |
|---|---|---|
| Runner Seam | `include/optc/model_runner.hpp` | Pure C++20 `IModelRunner`, `ServerConfig`, `RunnerInfo`, `RequestedKvMode`, `BatchCapabilities`, and `attach_vision_encoder(...)` hook. Zero CUDA headers. |
| Pluggable Registry | `include/optc/runner_registry.hpp` | Thread-safe `RunnerRegistry` singleton, `RunnerDescriptor`, string/enum lookup, KV mode queries, and `PHYLOTIC_REGISTER_RUNNER` macro. Zero CUDA headers. |
| Reusable SDK | `include/optc/runner_sdk.hpp` | `RunnerBase` and `RunnerServiceKit` (`RunnerPrefixKit` wrapping `RadixPrefixPool` + `DiskKvCache`, fail-closed KV validation, health/telemetry JSON, `logprobs` helpers, and `IVisionEncoder` validation). Zero CUDA headers. |
| Reference Example | `include/optc/template_runner_ref.hpp` + `src/runners/template_runner_ref.cpp` | Executable **Reference Modular Runner #5** (`reference_modular_v1`) demonstrating every SDK contract in ~150 lines of pure C++20. |
| Conformance Suite | `tests/test_runner_sdk_conformance.cpp` | Reusable L0 CPU conformance harness verifying registry wiring, KV validation, prefix/disk round-trip, `0 B` idle VRAM, vision attach, and `logprobs`. |

---

## Step-by-Step: Implementing Runner #5+

### 1. Keep Your Header Pure C++20 (Zero CUDA Headers)

Create `include/optc/<my_arch>_runner.hpp` declaring your runner class inheriting from `optc::RunnerBase` and a factory function matching `optc::RunnerCreateFn`:

```cpp
#pragma once
#include "optc/runner_sdk.hpp"

namespace optc {

class MyArchRunner final : public RunnerBase {
public:
    MyArchRunner(
        const ServerConfig& cfg,
        std::shared_ptr<ITokenizer> tok,
        std::function<void()> finish_tok_load,
        std::shared_ptr<const IChatTemplate> chat_tmpl,
        const ParsedModelMeta& parsed_meta);

protected:
    GenerateStats on_generate(const RunnerGenerateContext& ctx) override;
    void on_clear_caches() override;
    RunnerDiagnostics on_diagnostics() override;
};

std::unique_ptr<IModelRunner> create_my_arch_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta);

} // namespace optc
```

Keep CUDA runtime / kernel headers strictly inside your `.cu` translation unit(s) (with `-rdc=false` and the standard PTXAS `0 B` spill / `[R+UR]` SASS gates).

### 2. Initialize `RunnerBase` with Your Capabilities

In your constructor, populate `RunnerInitParams` and pass it to `RunnerBase(...)`:

```cpp
static RunnerInitParams make_params(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& meta)
{
    RunnerInitParams p;
    p.cfg                     = cfg;
    p.tokenizer               = std::move(tok);
    p.finish_tok_load         = std::move(finish_tok_load);
    p.chat_template           = std::move(chat_tmpl);
    p.parsed_meta             = meta;
    p.arch_key                = "my_arch_v1";
    p.supported_kv_modes      = {RequestedKvMode::Bf16, RequestedKvMode::K8v8, RequestedKvMode::K4v4};
    p.default_kv_mode         = RequestedKvMode::K8v8;
    p.supports_vision_section = true; // Set false for text-only runners
    p.is_gpu_engine           = true;
    p.gpu_label               = "Blackwell sm_120a";
    p.prefix_chunk_tokens     = 1;
    p.default_prefix_ram_mb   = 256;
    return p;
}
```

`RunnerBase` automatically handles:
- Finishing overlapped CPU tokenizer loading (`finish_tok_load`)
- Fail-closed KV mode validation (throws `std::invalid_argument` listing supported modes on mismatch)
- Populating `RunnerInfo` (`model_id`, `arch_family`, `max_context`, `vocab_size`, `supported_kv_modes`, `supports_vision`, `vision_arch`)
- Configuring `RunnerPrefixKit` (`RadixPrefixPool` RAM budget + optional `DiskKvCache` from `--kv-cache-dir`)
- Standard `tokenize_for_batch(...)`, `decode_token_piece(...)`, `is_eos_token_id(...)`
- Standard `health_extra_json()` and `telemetry_extra_json()` (extensible via `on_health_extra_json()` / `on_telemetry_extra_json()`)
- Strict `0 B` idle VRAM enforcement via RAII scope guard around `on_generate(...)`

### 3. Implement `on_generate(const RunnerGenerateContext& ctx)`

`RunnerBase::generate(...)` applies default sampling parameters, formats the chat prompt (or raw prompt), tokenizes `ctx.prompt_tokens`, and invokes `on_generate(ctx)`:

1. **Multimodal inputs (optional):** Inspect `RunnerServiceKit::request_images_view(ctx.request)` and call `encode_images(...)` when images are present. `RunnerBase::attach_vision_encoder(...)` already validates `enc->text_hidden_size() == parsed_meta_.shape.hidden_size` fail-closed.
2. **Prefix cache:** Query `prefix_kit_.match_longest(ctx.prompt_tokens)` before prefill, emit `ctx.hooks.emit_prefill(st.prompt_tokens, st.cache_n)`, and store snapshots back via `prefix_kit_.store_prefix(...)`.
3. **Decode + streaming + logprobs:** For each generated token, emit `ctx.hooks.emit_tokens(1)`, decode via `tok_->decode_stream_piece(tid, utf8_carry)`, invoke `ctx.callback(piece)`, and—only when `ctx.request.logprobs == true`—call `RunnerServiceKit::record_token_logprob_from_logits(...)`.

### 4. Self-Register via `PHYLOTIC_REGISTER_RUNNER`

At file scope in your `.cpp` / `.cu` implementation, register your descriptor:

```cpp
PHYLOTIC_REGISTER_RUNNER(g_my_arch_reg, optc::RunnerDescriptor{
    "my_arch_v1",
    "My Arch v1",
    {optc::RequestedKvMode::Bf16, optc::RequestedKvMode::K8v8, optc::RequestedKvMode::K4v4},
    "qwen4",       // default_chat_template
    "qwen4_bpe",   // default_tokenizer_type
    true,          // supports_vision_section
    &optc::create_my_arch_runner,
});
```

`create_model_runner(...)` resolves runners in the following deterministic order:
1. Explicit `--section runner=<arch_key>` override (`cfg.sections["runner"]`), failing closed if unknown.
2. String-keyed lookup of `parsed_meta->shape.name` in `RunnerRegistry` (case-insensitive).
3. `ArchFamily` canonical key lookup in `RunnerRegistry` (enabling dynamic overrides).
4. Built-in flagship runner fallback (`qwen4_exp`, `dense_hybrid`, `nemochonk_latent_moe`, `flash_next_exl3`).

### 5. Run the E10 Conformance Suite

Verify your runner passes all shared contracts using `tests/test_runner_sdk_conformance.cpp`:

```bat
cl /O2 /std:c++20 /EHsc /Iinclude ^
   tests/test_runner_sdk_conformance.cpp ^
   src/runners/runner_factory.cpp ^
   src/runners/template_runner_ref.cpp
test_runner_sdk_conformance.exe
```

You can also invoke `run_e10_runner_conformance_suite(my_runner, expectations)` directly in your own L0/L1 test binary to validate `RunnerInfo`, JSON telemetry/health fragments, `LiveTelemetryHooks`, `logprobs`, and fail-closed `IVisionEncoder` hidden-size checks.

### 6. Pre-Merge Checklist for Runner #5+

- [ ] Pure C++20 public headers (zero `<cuda*.h>` includes in `include/optc/`)
- [ ] Self-registered with `PHYLOTIC_REGISTER_RUNNER` (no edits to `runner_factory.cpp` required)
- [ ] Fail-closed KV mode validation with explicit `supported_kv_modes` advertisement
- [ ] `0 B` idle VRAM verified after generation and after `clear_caches_and_reset_sampling()`
- [ ] `flush_prefix_cache_to_disk()` / `warm_prefix_cache_from_disk()` round-trip verified
- [ ] If CUDA kernels are added: `-Xptxas=-v` reports `0 B` spills/stack and `scripts/check_ptxas_gate.py --check-sass` reports `0` `[R+UR]` traps
- [ ] `tests/test_runner_sdk_conformance.cpp` and `tests/test_kv_mode_validation.cpp` both pass
