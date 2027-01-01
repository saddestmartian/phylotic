<p align="center">
  <br />
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/phylotic_wordmark_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/phylotic_wordmark_light.svg" />
    <img src="docs/assets/phylotic_wordmark_dark.svg" alt="Phylotic — Blackwell sm_120a CUDA Inference Engine" width="380" />
  </picture>
</p>

<h3 align="center">Blackwell single-GPU inference, without compromise.</h3>

<p align="center">
  Run 30B to 125B uncensored models up to 2.09M context on one RTX 5090 &mdash; exact <code>TVD=0</code> speculation, continuous batching, and a live localhost cockpit in one static binary.
</p>

<p align="center">
  <a href="#models">Models</a> &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&middot;&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;&middot;&nbsp;
  <a href="#cockpit">Cockpit</a> &nbsp;&middot;&nbsp;
  <a href="#documentation">Docs</a>
</p>

<p align="center">
  <a href="#benchmarks"><img src="https://img.shields.io/badge/CUDA-13.0%2B_sm__120a-76b900?style=flat-square" alt="CUDA 13.0+ sm_120a" /></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Speculative-Exact_TVD%3D0-34d399?style=flat-square" alt="Exact TVD=0" /></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Context-Up_to_2.09M-a78bfa?style=flat-square" alt="Up to 2.09M Context" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-3b82f6?style=flat-square" alt="Apache 2.0" /></a>
</p>

<br />

<p align="center">
  <img src="docs/assets/cockpit_live.png" alt="Phylotic Live Localhost Telemetry Cockpit" width="880" />
  <br />
  <sub>Real-time localhost cockpit built into every server &mdash; live decode curves, one-click model &amp; KV switching, and instant benchmark verification.</sub>
</p>

<br />

### Why Phylotic

- **Exact `TVD=0` speed** — On-policy fine-tuned `5L` drafters, `SAM K=63`, and Grammar-Collapsed JSON speculation push up to **`1,462 t/s`** single-stream, **`2,600 t/s`** on code edits, and **`3.3×–11.0×`** on constrained `json_schema` output (`c=1..8`) with mathematically identical output distributions (exact Leviathan rejection sampling).
- **Extreme single-GPU context** — **`2.09M`** GPU-resident tokens on one `32 GB` RTX 5090 (`2-Bit Compact KV`, **`613 t/s`**), **`1M` in `21.2 GiB`** (`NVFP4` KV, fits `24 GB`), **`1M` Cold-KV** across all four flagship families, plus cross-layer `10×` KV sharing (`LastKV`).
- **Drop-in production server** — OpenAI & Anthropic APIs, multimodal vision (`Muse`, `Pixtral`, `Qwen-VL`), continuous batching up to `c=64` (**`4,991 t/s`** steady, **`5,178 t/s`** peak), `<80 ms` NVMe Disk KV, `51 ms` mid-context edit healing (`64K`), effort-gated Thinkingless steering (`-32%` reasoning tokens), 3-tier elastic loop & cross-pass KV collapse (`1M` looped context), zero-VRAM self-drafting, and elastic desktop VRAM yielding (`--auto-vram-yield`).
- **Zero-dependency binary** — One static C++20/CUDA executable (`WS2_32.dll + KERNEL32.dll` only on Windows), `1.5–5.5 s` cold boot via `.jane`, and a 1-command Hugging Face / EXL3 converter.

---

## Models

All four flagship packs ship **Uncensored** by default (with Stock variants preserved where applicable) and pass full single-stream needles (`1K → 2.09M`) plus max-context batched needles (`1K → 1M`). Click any model to inspect specs and launch commands.

<details>
<summary><img src="docs/assets/icons/icon_qwen4.svg" width="20" align="absmiddle" /> &nbsp;<strong>Qwen4-35B-A3B-MDD</strong> &nbsp;&mdash;&nbsp; <code>1,021 t/s</code> mean &middot; <code>68.7K pp/s</code> &middot; <code>2.09M</code> context &middot; <code>128/154</code> &nbsp;<code>UNCENSORED</code></summary>
<br />

- **Architecture:** `35B / A3B` `256E` MoE (`30 GDN / 10 QSA`), co-tuned `NVFP4 + FP8` + lossless `DFloat11` / Zipf-hot PLE (`2.76 GiB` host RAM), unified `5L DMTP B=16` drafter, persisting L2 recurrent-state window.
- **Highlights:** `1,461.9 t/s` peak (`c=1`), `2,088.7 t/s` code-edit `SAM`, **`4,990.5 t/s`** steady at `c=64` (`5,178 t/s` cold peak, `64/64` slots, `24.62 GiB`), **`2.09M`** GPU-resident context at **`612.7 t/s`** in `29.01 GiB`, `31.2 ms` 2-turn warm TTFT at `64K`, **`11.0×`** solo / **`2.15×`** `c=8` `TVD=0` JSON.
- **Vision & Modes:** Supports `Qwen-VL` vision (`--section vision=...`), `1M K8V8` Cold-KV (`+114–163%` prefill), opt-in `51 ms` `64K` mid-context edit healing (`--mid-edit-heal`), 3-tier elastic loop (`--loop-gate`, `+40–43%`), cross-pass KV collapse (`--loop-kv-collapse`, unlocks `1M` looped context at `-0.41%` better PPL), and zero-VRAM Pass-1 self-drafting (`--loop-self-draft`, `+29%`).
- **Repositories:** [`saddestmartian/Qwen4-35B-A3B-MDD`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD) &middot; [`Qwen4-35B-A3B-MDD-DMTP`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD-DMTP) &middot; [Model Card](huggingface/Qwen4-35B-A3B-MDD/README.md)

```bash
phylotic pull qwen4
phylotic run --model-preset qwen4 --open-ui                  # 512K K8V8 default
phylotic run --model-preset qwen4 --preset 2m --open-ui      # 2.09M 2-Bit Compact KV
```

</details>

<details>
<summary><img src="docs/assets/icons/icon_nano.svg" width="20" align="absmiddle" /> &nbsp;<strong>Mistral 5 Nano 95B</strong> &nbsp;&mdash;&nbsp; <code>678 t/s</code> mean &middot; <code>21.9K / 21.2K pp/s</code> &middot; <code>1M</code> context &middot; <code>135/154</code> (#1) &nbsp;<code>UNCENSORED</code></summary>
<br />

- **Architecture:** `95B / A7B` `512E` Latent-MoE (`32 GDP / 8 Sparse MQA`), native `EXL3 2.12 bpw` + on-policy `5L Tree-DFlash2` + `0-ULP` Tensor-Core Flash-MQA prefill + `c>=24` INT8-TC EXL3 decode.
- **Highlights:** **Highest quality on the ledger (`135/154`, `87.7%`, `11/12` LCB v6)**, `650.6 / 851.7 t/s` at `64K`, `1,525.0 t/s` `SAM`, **`2,966.2 t/s`** steady at `c=16` (`2,598 t/s` at `c=32`), **`10.5 ms`** (`16K`) / `19.6 ms` (`64K`) warm TTFT, `3.3×` solo / `1.45×` `c=4` JSON, `1M K4V4` VRAM (`30.17 GiB`, `395.3 t/s`).
- **Vision & Variants:** Supports `Pixtral` vision; optional higher-precision `-H2-Uncensored` trunk available.
- **Repositories:** [`Mistral-5-Nano-95B-EXL3-ENDER-Uncensored`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-Uncensored) &middot; [`-H2-Uncensored`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-H2-Uncensored)

```bash
phylotic pull mistral5-nano
phylotic run --model-preset mistral5-nano --open-ui
phylotic run --model-preset mistral5-nano --kv-retrieve-stride 2 --open-ui   # 512K StrideKV
```

</details>

<details>
<summary><img src="docs/assets/icons/icon_muse.svg" width="20" align="absmiddle" /> &nbsp;<strong>Muse-Glimmer-1.5-30B</strong> &nbsp;&mdash;&nbsp; <code>373 t/s</code> mean &middot; <code>2,600 t/s</code> SAM &middot; <code>1M</code> in <code>21.2 GiB</code> &middot; <code>126/154</code> &nbsp;<code>UNCENSORED</code></summary>
<br />

- **Architecture:** `30B` Dense Hybrid (`39 SWA / 13 Global NoPE`), native `NVFP4` (`14.60 GiB`) + on-policy `5L Tree-DFlash2` + single-pass `T=32` verify.
- **Highlights:** **Fits `1M` context on a `24 GB` GPU** (`21.19 GiB` via QAT-exact `NVFP4-g16` KV, `10/10` needles), **`2,599.5 t/s`** code-edit `SAM`, `1,097.6 / 2,371 t/s` agentic multi-turn at `1K`, **`3,025.5 t/s`** steady at `c=64` (`64K`, `18.22 GiB`), **`15.9–17.3 ms`** warm TTFT, `4.5×` solo / `2.39×` `c=4` JSON, and opt-in Thinkingless steering (`--thinkingless`, `-32.4%` `xhigh` / `-27.2%` `high` tokens at `+0.01%` step tax, `0.0 pp` quality delta).
- **Vision & Variants:** Supports `Muse Vision`; Stock (`128/154`) and Uncensored (`126/154`, `33/40` GPQA) packs available.
- **Repositories:** [`Muse-Glimmer-1.5-30B-NVFP4-VAL-Uncensored`](https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL-Uncensored) &middot; [`Stock`](https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL)

```bash
phylotic pull muse-glimmer
phylotic run --model-preset muse-glimmer --open-ui
phylotic run --model-preset muse-glimmer --kv-mode nvfp4 --max-ctx 1048576   # 1M in 21.2 GiB
```

</details>

<details>
<summary><img src="docs/assets/icons/icon_flash.svg" width="20" align="absmiddle" /> &nbsp;<strong>Qwen 3.8 Flash-Next 125B</strong> &nbsp;&mdash;&nbsp; <code>415 t/s</code> mean &middot; <code>13.2K pp/s</code> @ 1M &middot; <code>1.5 GiB</code> RAM &middot; <code>123/154</code> &nbsp;<code>UNCENSORED</code></summary>
<br />

- **Architecture:** `125B` `512E` MoE (`36 GDN / 12 QSA`), `EXL3 1.66 bpw` + streaming NVMe / Zipf-hot PLE (`1.5 GiB` host RAM) + `5L Tree-DFlash2` + `0-ULP` FP32 Tensor-Core QSA prefill (`+50–73%` on `K6V4`/`NVFP4`).
- **Highlights:** `414.5 t/s` mean (`433.7` code), **`13.8 ms`** `64K` warm TTFT, `1,068.8 t/s` `SAM`, **`2,158.7 t/s`** steady at `c=64` (`1,147.0` at `c=12`), `392.7 t/s` at `128K` / `369.9 t/s` at `256K` VRAM or **`1M` Cold-KV** at **`13.2K pp/s`** & `330.0 t/s` (`28.46 GiB` VRAM), `7.1×` solo / `2.22×` `c=4` JSON, plus opt-in GDN-gate Sparse-MoE prefill (`+19–20%`, `17.8K pp/s` @ `60K`).
- **Vision & Variants:** Supports `Qwen-VL` vision; Uncensored (`0/68` refusals, `30/40` GPQA, `+0.73%` PPL) default, Stock (`127/154`) via `--variant stock`.
- **Repositories:** [`Qwen3.8-Flash-Next-125B-EXL3-BEAN-Uncensored`](https://huggingface.co/saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN-Uncensored) &middot; [`Stock`](https://huggingface.co/saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN)

```bash
phylotic pull flash-next
phylotic run --model-preset flash-next --open-ui
phylotic run --model-preset flash-next --preset 1m --cold-kv-prefetch --open-ui   # 1M Cold-KV
```

</details>

<br />

> **Bring your own model:** `python tools/convert_auto.py --hf-dir /path/to/checkpoint --out model.jane --verify` converts Hugging Face `.safetensors` (`BF16`/`FP8`/`NVFP4`), EXL3 packs, and vision encoders into `.jane` in one command.

---

## Quick Start

**1. Build & install** *(CUDA 13.0+ &middot; RTX 5090 / RTX PRO 6000 Blackwell)*

```powershell
# Windows (PowerShell + Visual Studio 2022/18)
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
pip install -e ".[hf]"
```

<details>
<summary>Linux install command</summary>

```bash
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
bash scripts/install.sh
pip install -e ".[hf]"
```

</details>

**2. Pull a model & launch**

```bash
phylotic pull qwen4                                      # qwen4 | mistral5-nano | muse-glimmer | flash-next
phylotic run --model-preset qwen4 --open-ui              # Server + live cockpit at http://127.0.0.1:8099/
```

**3. Verify on your own GPU**

```bash
phylotic bench --tier 64k                                # 1K + 64K cold prefill, decode & needle check
phylotic bench --tier 2m                                 # Full 2.09M context & needle verification
phylotic bench --tier quick --concurrency 8              # c=8 continuous batching aggregate throughput
```

---

## Benchmarks

All numbers measured on **`1× NVIDIA RTX 5090 32 GB`** (`sm_120a`, Windows 11, CUDA 13.2) using out-of-the-box default **`TVD=0`** configs (`--moe-topp` OFF), with single-stream needles (`1K → 2.09M`) + max-context batched needles passing and `6/6` zero-spill PTXAS/SASS gates passing (`0 B` register spills, `0` `[R+UR]` SASS traps).

| Model (Default `TVD=0`) | Short `c=1` | Code Edit (`SAM`) | `64K` Prefill | Max Context | Peak Batch | `154`-Item |
|---|---:|---:|---:|---|---:|---:|
| **Qwen4-35B-A3B-MDD** | **`1,021 t/s`** | `2,089 t/s` | **`68.7K pp/s`** | **`2.09M`** *(2-Bit KV, `613 t/s`)* | **`4,991 t/s`** *(c=64; `5,178` pk)* | `128/154` |
| **Mistral 5 Nano 95B** | `678 t/s` | `1,525 t/s` | `21.2K pp/s` | **`1M`** *(K4V4 / Cold)* | `2,966 t/s` *(c=16)* | **`135/154`** |
| **Muse-Glimmer-1.5-30B** | `373 t/s` | **`2,600 t/s`** | `14.8K pp/s` | **`1M`** *(`21.2 GiB` NVFP4)* | `3,026 t/s` *(c=64)* | `126/154` |
| **Flash-Next 125B** | `415 t/s` | `1,069 t/s` | `14.9K pp/s` | **`1M`** *(Cold-KV `13.2K pp/s`)* | `2,159 t/s` *(c=64)* | `123/154` |

<br />

<p align="center">
  <img src="docs/assets/promo/promo_02_v3_longctx_prefill.jpg" alt="Phylotic v3.3 Long-Context Scaling (1K to 2.09M) and Cold Prefill on Single RTX 5090" width="100%" />
</p>

<details>
<summary><strong>Continuous Batching &amp; Full 154-Item Quality Ledger</strong></summary>
<br />

<p align="center">
  <img src="docs/assets/promo/promo_03_v3_batch_quality.jpg" alt="Phylotic v3.3 Continuous Batching (c=2..64) and Quality Ledger on Single RTX 5090" width="100%" />
</p>

| Model & KV Configuration | MMLU-Pro (`42`) | GPQA (`40`) | IFEval (`60`) | LCB v6 (`12`) | **114-Item** | **154-Item** | Decode `t/s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Mistral 5 Nano 95B** (`Uncensored, K8V8, T=0.6`) | `32/42` | **`34/40`** | **`58/60`** | **`11/12`** | **`101/114`** | **`135/154` (87.7%)** | `419.3` |
| **Qwen4-35B-A3B-MDD** (`Uncensored, K4V4 + Tail, T=1.0`) | `34/42` | `31/40` | `56/60` | `8/12` | `98/114` | **`129/154` (83.8%)** | `850.8` |
| **Qwen4-35B-A3B-MDD** (`Uncensored, K8V8, T=1.0`) | **`35/42`** | `31/40` | `54/60` | `8/12` | `97/114` | **`128/154` (83.1%)** | **`946.0`** |
| **Muse-Glimmer-1.5-30B** (`Stock, NVFP4-g16, T=0.6`) | `32/42` | `33/40` | `55/60` | `8/12` | `95/114` | **`128/154` (83.1%)** | `357.9` |
| **Muse-Glimmer-1.5-30B** (`Uncensored, NVFP4-g16, T=0.6`) | `33/42` | `33/40` | `52/60` | `8/12` | `93/114` | **`126/154` (81.8%)** | `357.4` |
| **Flash-Next 125B** (`Stock, K4V4 + Tail, T=0.6`) | **`35/42`** | `29/40` | `56/60` | `7/12` | `98/114` | **`127/154` (82.5%)** | `289.8` |
| **Flash-Next 125B** (`Uncensored, K4V4, T=1.0`) | `32/42` | `30/40` | `55/60` | `6/12` | `93/114` | **`123/154` (79.9%)** | `335.6` |

</details>

<details>
<summary><strong>Qwen4 Full <code>1K &rarr; 2.09M</code> Multi-Turn Depth Scaling Table</strong></summary>
<br />

| Depth | KV Mode | Cold Prefill | Warm MT TTFT | Decode Mean / Max | Round | Peak VRAM | Needle |
|---:|---|---:|---:|---:|---:|---:|:---:|
| **`1K`** | `K8V8` | `21.6K pp/s` | `70.9 ms` *(31.9 ms 2T)* | `906.6 / 1,039.8 t/s` | `4.84 ms` | `25.25 GiB` | PASS |
| **`8K`** | `K8V8` | `58.8K pp/s` | `45.3 ms` | `765.6 / 937.0 t/s` | `4.74 ms` | `25.25 GiB` | PASS |
| **`16K`** | `K8V8` | `66.1K pp/s` | `45.4 ms` | `774.8 / 811.4 t/s` | `4.72 ms` | `25.25 GiB` | PASS |
| **`32K`** | `K8V8` | `68.2K pp/s` | `70.2 ms` | `748.9 / 863.7 t/s` | `4.65 ms` | `25.25 GiB` | PASS |
| **`64K`** | `K8V8` | **`68.7K pp/s`** | `45.9 ms` *(31.2 ms 2T)* | `715.2 / 864.6 t/s` | `4.87 ms` | `25.25 GiB` | PASS |
| **`128K`** | `K8V8` | `68.1K pp/s` | `87.2 ms` | `742.7 / 854.0 t/s` | `4.86 ms` | `25.85 GiB` | PASS |
| **`256K`** | `K8V8` | `66.0K pp/s` | `86.8 ms` | `763.4 / 1,009.2 t/s` | `4.75 ms` | `27.10 GiB` | PASS |
| **`512K`** | `K8V8` | `62.4K pp/s` | `81.8 ms` | `720.5 / 878.9 t/s` | `4.69 ms` | `29.41 GiB` | PASS |
| **`1M`** | `K4V4 + Tail` | `50.2K pp/s` | `102.8 ms` | `664.1 / 780.0 t/s` | `5.03 ms` | `28.58 GiB` | PASS |
| **`1M`** | `2-Bit Compact KV` | `46.8K pp/s` | `95.2 ms` | `650.6 / 795.2 t/s` | `5.23 ms` | `26.59 GiB` | PASS |
| **`2.09M`** | `2-Bit Compact KV` | **`37.2K pp/s`** | **`111.5 ms`** | **`612.7 / 768.2 t/s`** | `5.59 ms` | **`29.01 GiB`** | PASS |

</details>

<details>
<summary><strong>Blackwell <code>sm_120a</code> Architecture Blueprint</strong></summary>
<br />

<p align="center">
  <img src="docs/assets/promo/promo_01_v3_architecture.jpg" alt="Phylotic v3.3 Blackwell sm_120a Architecture Blueprint on Single RTX 5090" width="100%" />
</p>

</details>

---

## Cockpit

Every `phylotic-server` embeds a zero-dependency real-time dashboard at `http://127.0.0.1:<port>/` (`GET /v1/telemetry`), polled concurrently on dedicated socket threads while GPU inference runs at full speed:

- **Live Model & KV Hot-Swap** (`/v1/admin/switch-model`) — Switch cataloged models, pluggable vision sections, or KV modes (`bf16`/`fp16`/`k8v8`/`nvfp4`/`k6v4`/`k4v4`/`defect`) right from the cockpit header with request draining, clean VRAM release, and `<80 ms` IOCP/DMA NVMe KV restore (`4.98 GB/s`, `0.0 MiB` leak).
- **One-Click Claims & Card Export** — Verify single-stream depth (`1K → 256K`), warm prefix TTFT (`2×`), `Batch Burst (4×)` continuous batching throughput, run the standardized ~10–15 s Fast Benchmark, and export a branded `1200×630` PNG performance card.
- **OpenAI & Anthropic Drop-In** — Native `/v1/chat/completions`, `/v1/completions`, `/v1/tokenize`, and `/v1/messages` with base64 vision blocks, `TVD=0` `json_schema` FSM, tool calling, and multi-token speculative `logprobs` (`0..20`) for Claude Code, OpenCode, Cursor, and Continue.

---

## Documentation

| Guide | What's Inside |
|---|---|
| [`docs/REFERENCE.md`](docs/REFERENCE.md) | Architecture deep dive, `24 GB / 32 GB / 96 GB` GPU scaling matrix, direct `phylotic-server` usage, full CLI flags & overrides, CMake Ninja presets & PTXAS/SASS gates |
| [`docs/CONVERTING_TO_JANE.md`](docs/CONVERTING_TO_JANE.md) | `.jane` container format, `tools/convert_auto.py`, quantization layouts (`NVFP4`, `FP8`, `DFloat11`), vision & drafter packing |
| [`docs/ADDING_A_RUNNER.md`](docs/ADDING_A_RUNNER.md) | Self-registering Modular Runner SDK (`PHYLOTIC_REGISTER_RUNNER`) and conformance suite |
| [`huggingface/Qwen4-35B-A3B-MDD/README.md`](huggingface/Qwen4-35B-A3B-MDD/README.md) | Qwen4 model card, presets, and provenance |

<details>
<summary><strong>Quick Reference: Hardware Tiers, Dev Builds &amp; Key CLI Flags</strong></summary>
<br />

- **GPUs:** `RTX 5090 32 GB` (primary, all 4 models verified up to `2.09M`), `RTX 5090 24 GB Laptop` (`--24gb`; Muse `1M` in `21.19 GiB`, Qwen4 `256K` in `22.99 GiB`), `RTX PRO 6000 96 GB` (same binary, full `1M+` lossless `K8V8`).
- **Dev Builds:** `powershell -ExecutionPolicy Bypass -File scripts\dev_build.ps1 -Preset ninja-release -InnerOnly -RunTests` (or `cmake --preset ninja-release && cmake --build --preset ninja-release && ctest --preset inner` on Linux). Build-time `scripts/check_ptxas_gate.py` enforces `0 B` register spills and `0` `[R+UR]` SASS traps across all runners.
- **Key Flags:** `--kv-mode <bf16|fp16|k8v8|nvfp4|k6v4|k4v4|defect>`, `--preset <32gb|1m|2m|24gb>`, `--section vision=<path>`, `--cold-kv-prefetch`, `--kv-retrieve-stride 2`, `--kv-cache-dir <dir>`, `--max-slots <1..64>`, `--thinkingless <adapter.safetensors>`, `--loop-gate`, `--loop-self-draft`, `--loop-kv-collapse <off|pass0|pass_last>`, `--mid-edit-heal`, `--auto-vram-yield`, `--sam` / `--no-sam`. See [`docs/REFERENCE.md`](docs/REFERENCE.md) for all flags and runtime overrides.

</details>

---

<p align="center">
  <sub>Licensed under the <a href="LICENSE">Apache License, Version 2.0</a> &middot; Model weights retain their respective upstream licenses.</sub>
</p>
