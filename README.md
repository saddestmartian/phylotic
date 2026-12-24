<p align="center">
  <img src="docs/assets/phylotic_hero.jpg" alt="Phylotic v2 — Blackwell sm_120a Multi-Model Single-GPU CUDA Inference Engine" width="100%" />
</p>

<h1 align="center">Phylotic</h1>

<p align="center">
  <strong>Blackwell <code>sm_120a</code> Multi-Model Single-GPU CUDA Inference Engine · <code>.jane</code> Zero-Repack Format</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-13.0%2B_sm__120a-76b900.svg" alt="CUDA 13.0+ sm_120a" /></a>
  <a href="#4-model-flagship-benchmarks"><img src="https://img.shields.io/badge/Speculative-Exact_TVD%3D0-34d399.svg" alt="Exact Speculative TVD=0" /></a>
  <a href="#4-model-flagship-benchmarks"><img src="https://img.shields.io/badge/Models-4_Flagship_Runners-a78bfa.svg" alt="4 Flagship Runners" /></a>
  <a href="#live-localhost-telemetry-cockpit"><img src="https://img.shields.io/badge/Live_UI-Localhost_Cockpit-38bdf8.svg" alt="Live Localhost Cockpit" /></a>
</p>

Phylotic is a zero-dependency C++20/CUDA inference engine engineered for single-GPU NVIDIA Blackwell (**`RTX 5090 24–32 GB`** and **`RTX PRO 6000 96 GB`**). One unified static binary (`WS2_32.dll + KERNEL32.dll` only on Windows) serves **four flagship model families** (`30B` dense hybrid through `125B` MoE) with exact `TVD=0` speculative decoding (`5L DMTP B=16`, `Tree-DFlash2`, and `SAM K=63`), **`1M`-token GPU-resident context** (including **`23.67 GiB` `1M` via QAT `NVFP4-g16` KV** — fitting on a `24 GB` GPU), lazy CUDA VMM KV backing, persistent SHA-NI NVMe prefix caching, and an embedded real-time localhost telemetry cockpit.

> [!IMPORTANT]
> **Exact Speculative Guarantee (`TVD=0`):** Every Phylotic speculative path — `5L DMTP B=16`, `Tree-DFlash2`, Online Bayesian speculation control, and `SAM K=63` Suffix Automaton — uses exact Leviathan rejection sampling. Output distributions are mathematically **`100%` identical (`TVD=0`)** to the loaded `.jane` target model.

---

## 4-Model Flagship Benchmarks

All measurements below are **verified on `1× NVIDIA RTX 5090 (32 GB, sm_120a, Windows 11, CUDA 13.2)`**, single-stream (`c=1`), with `0 B` register spills and `0` `[R+UR]` SASS traps across all four runners.

| Metric (`1× RTX 5090 32 GB`, `c=1`) | `Qwen4-35B-A3B-MDD` | `Muse-Glimmer-1.5-30B` | `Mistral 5 Nano 95B` | `Qwen 3.8 Flash-Next 125B` |
|---|---|---|---|---|
| **Architecture & Quant** | `35B / A3B` `256E` MoE (`30 GDN / 10 QSA`), `NVFP4 + FP8 + DF11 PLE` | `30B` Dense Hybrid (`39 SWA / 13 Global NoPE`), native `NVFP4` (`14.60 GiB`) | `95B / A7B` `512E` Latent-MoE (`32 GDP / 8 Sparse MQA`), `EXL3 2.12 bpw` | `125B` `512E` MoE (`36 GDN / 12 QSA`), `EXL3 1.66 bpw` + `ng3` NVMe PLE |
| **Uncached Spec Decode (`TVD=0`)** | **`1,058–1,213 t/s`** (`1,464` peak, `5L DMTP B=16`) | **`335–451 t/s`** (`840` peak, `Tree-DFlash2`) | **`550.1 t/s`** (`725.7` peak, `Tree-DFlash2 B=8`) | **`381.5 t/s`** prose (**`+8.8%`**) · **`407–529 t/s`** code (`Tree-DFlash2 B=8`) |
| **Code-Edit / Cached (`SAM K=63`)** | **`4,067 t/s`** | **`1,626–2,513 t/s`** | **`1,994–2,565 t/s`** | **`1,873–2,047 t/s`** |
| **Plain `T=1` Decode** | **`416.6 t/s`** (`1K`) · `392.7` (`64K`) | **`99.7 t/s`** short · `93.6` (`64K`) | **`424.6 t/s`** short · `363–378` (`64K`) | **`209.2 t/s`** (RAM PLE) · `202.2` (`2 GiB` NVMe) |
| **Cold Prefill (`pp/s`)** | **`65.7K`** (`64K`) · **`53.5K`** (`1M`) | **`15.68K`** (`4K`, **`+64%`** 2D TMA) · **`12.23K`** (`64K`, **`+52%`**) | **`17.2K`** (`4K`) · **`16.2K`** (`64K`) · `4.0K` (`1M`) | **`14.1K`** (`16K`) · **`14.3K`** (`64K`) |
| **Short Cold TTFT (`<128` tok)** | **`20.7–23.9 ms`** | **`54.7 ms`** (`pn=148` chat header) | **`11.1 ms`** | **`20.5 ms`** (`pn=40`) |
| **Warm Prefix TTFT** | **`2.7 ms`** Plain · **`4.35 ms`** DMTP (`64K`) | **`18.0 ms`** RAM · **`49.4 ms`** `nvfp4` · **`473.5 ms`** NVMe (`13.8×`) | **`4.6–9.6 ms`** (`16K`) · **`11.05 ms`** (`934K`) | **`0.46 ms`** short · **`15.9 ms`** (`16K`) |
| **Max GPU Context & Needles** | **`1M` `K4V4 + Rolling FP16 Tail`** (`3/3` needles) · `512K K8V8` | **`1M NVFP4-g16`** (**`23.67 GiB` — fits 24 GB!**, `3/3` needles) | **`512K K8V8`** & **`1M K4V4`** (`3/3` needles) | **`256K` `K4V4 + Rolling FP16 Tail`** (`1.5 GiB` RAM / opt-in RAM PLE) |
| **CUDA VMM Lazy KV Idle Savings** | **`-2.47 GiB`** (`256K`) | **`-7.41 GiB`** (`1M k8v8`) / **`-3.69 GiB`** (`1M nvfp4`) | **`-271 MiB`** (`64K`) | **`-1.62 GiB`** (`256K`) |
| **Local `154`-Item Quality** | **`131/154`** `K8V8` (`85.1%`) · **`129/154`** `K4V4+Tail` (`83.8%`) | **`128/154`** Stock (`83.1%`, GPQA `33/40`) · **`126/154`** Abliterated v2 (`81.8%`) | **`135/154`** (**`87.7%`**, LCB `11/12`, `0` cap) | **`127/154`** (`82.5%`, MMLU `35/42`) |
| **Cold Boot (`0 → /health`)** | **`3.61 s`** Plain · `4.12 s` DMTP | **`1.53 s`** | **`4.42 s`** | **`4.77 s`** |

> [!NOTE]
> **Precision & Provenance:** `Qwen4-35B-A3B-MDD` packages `NVFP4 + FP8` weights from `Qwen4-35B-A3B-Abliterated-v3` (Apache-2.0) alongside bit-exact lossless `DFloat11` Layer-1 PLE (`16.05 GiB` host RAM + `512 MiB` VRAM Zipf cache) and custom on-policy `5L DMTP B=16` drafters ([`saddestmartian/Qwen4-35B-A3B-MDD`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD) & [`saddestmartian/Qwen4-35B-A3B-MDD-DMTP`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD-DMTP)). `Muse-Glimmer-1.5-30B` ([`Muse-Glimmer-1.5-30B-NVFP4-VAL`](https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL) & [`-Uncensored`](https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL-Uncensored)) uses native `NVFP4` weights with `Tree-DFlash2` and QAT-exact block-16 `NVFP4` global KV (`cos = 0.999999` vs FP32). `Mistral 5 Nano 95B` ([`Mistral-5-Nano-95B-EXL3-ENDER`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER) & [`-Uncensored`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-Uncensored)) and `Qwen 3.8 Flash-Next 125B` ([`Qwen3.8-Flash-Next-125B-EXL3-BEAN`](https://huggingface.co/saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN)) run native `EXL3` kernels with `Tree-DFlash2` and `SAM K=63`.

---

## Local `154`-Item Quality Ledger

End-to-end local accuracy across **`154` items** (`MMLU-Pro 42 + GPQA 40 + IFEval 60 + LiveCodeBench v6 12`) on `1× RTX 5090 32 GB`, `c=1`:

| Model & KV Configuration | MMLU-Pro (`42`) | GPQA (`40`) | IFEval (`60`) | LCB v6 (`12`) | **114-Item** | **154-Item** | Eff / Decode `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B-MDD` (`K8V8`, Default Lossless, `T=1.0`)** | **`36/42`** (85.7%) | **`33/40`** (82.5%) | **`55/60`** (91.7%) | **`7/12`** (58.3%) | **`98/114` (86.0%)** | **`131/154` (85.1%)** | `643.0 t/s` |
| **`Qwen4-35B-A3B-MDD` (`K4V4 + Rolling FP16 Tail`, `T=1.0`)** | **`34/42`** (81.0%) | **`31/40`** (77.5%) | **`56/60`** (93.3%) | **`8/12`** (66.7%) | **`98/114` (86.0%)** | **`129/154` (83.8%)** | **`843.8` / `850.8 t/s`** |
| **`Muse-Glimmer-1.5-30B` (`Stock, NVFP4-g16`, `T=0.6`)** | **`32/42`** (76.2%) | **`33/40`** (82.5%) | **`55/60`** (91.7%) | **`8/12`** (66.7%) | **`95/114` (83.3%)** | **`128/154` (83.1%)** | `355.4` / `357.9 t/s` |
| **`Muse-Glimmer-1.5-30B` (`Abliterated v2, NVFP4-g16`, `T=0.6`)** | **`33/42`** (78.6%) | **`33/40`** (82.5%) | **`52/60`** (86.7%) | **`8/12`** (66.7%) | **`93/114` (81.6%)** | **`126/154` (81.8%)** | `355.0` / `357.4 t/s` |
| **`Mistral 5 Nano 95B` (`EXL3 2.12 bpw, K8V8`, `T=0.6`)** | **`32/42`** (76.2%) | **`34/40`** (85.0%) | **`58/60`** (96.7%) | **`11/12`** (91.7%) | **`101/114` (88.6%)** | **`135/154` (87.7%)** | `417.8` / `419.3 t/s` |
| **`Qwen 3.8 Flash-Next 125B` (`EXL3 1.66 bpw, K4V4 + Tail`, `T=0.6`)** | **`35/42`** (83.3%) | **`29/40`** (72.5%) | **`56/60`** (93.3%) | **`7/12`** (58.3%) | **`98/114` (86.0%)** | **`127/154` (82.5%)** | `288.6` / `289.8 t/s` |

> [!TIP]
> **KV & Abliteration Takeaways:** Retaining the newest tokens in a **Rolling FP16 KV Tail** lifts `Qwen4-35B-A3B-MDD` `K4V4` by **`+6` items** (`123/154 → 129/154`, exact `98/114` tie with `K8V8`) at **`850.8 t/s`**. On `Muse-Glimmer-1.5-30B`, Oblique Ridge-LDA v2 (`NVFP4-g16`) tracks Stock within **`-2/154` (`-1.3 pp`)** with exact ties on GPQA (`33/40`) and LCB v6 (`8/12`) at identical throughput (`357.4` vs `357.9 t/s`), while `Mistral 5 Nano 95B` leads the ledger at **`135/154` (`87.7%`, `11/12` LCB v6, `0` capped)**.

---

## Quick Start

### 1. Install (1 Command)

**Windows (PowerShell — Visual Studio 2022/18 + CUDA 13.0+):**
```powershell
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
pip install -e ".[hf]"
```

**Linux (Bash — CMake 3.24+ + CUDA 13.0+):**
```bash
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
bash scripts/install.sh
pip install -e ".[hf]"
```

### 2. Pull Weights & Launch Any Preset

```bash
# Pull any flagship model pack (.jane + drafter + PLE + tokenizer)
phylotic pull qwen4            # default; also: muse-glimmer | mistral5-nano | flash-next

# Launch server + live localhost cockpit at http://127.0.0.1:8099/
phylotic run --model-preset qwen4 --open-ui
phylotic run --model-preset muse-glimmer --open-ui
phylotic run --model-preset mistral5-nano --open-ui
phylotic run --model-preset flash-next --open-ui

# 24 GB GPU / Laptop preset (auto-configures 4-bit KV + 4096 prefill chunk + 256K ctx)
phylotic run --model-preset muse-glimmer --24gb --open-ui

# Direct binary flags for QAT NVFP4-g16 1M KV (23.67 GiB peak) & persistent NVMe Disk KV Cache
phylotic-server --model-preset muse-glimmer --kv-mode nvfp4 --max-ctx 1048576 --kv-cache-dir ./kv-cache

# Reproduce headline claims in 1 command (watch the cockpit animate live)
phylotic bench --tier quick    # 1K T=0/T=1 decode + Warm Prefix TTFT
phylotic bench --tier 64k      # + 64K cold prefill, decode & needle check
phylotic bench --tier full     # Full 1K -> 64K -> 256K -> 512K -> 1M suite
```

---

## Live Localhost Telemetry Cockpit

Every `phylotic-server` instance serves a **zero-dependency embedded real-time dashboard** at `http://127.0.0.1:<port>/` (raw JSON at `GET /v1/telemetry`), polled concurrently on dedicated socket threads while GPU inference runs at full speed.

### 81.5K Cold Prefill (`54.7K pp/s`) → `1,691 tok/s` Live Decode (`1x Real-Time`, Single RTX 5090)
<p align="center">
  <img src="docs/assets/promo/phylotic_81k_rocket.gif" alt="Phylotic 1x Real-Time 81.5K Cold Prefill and 1,691 tok/s Live Decode on RTX 5090" width="94%" />
</p>

### Live Multi-Turn Agentic Coding at `70K–75K` Active Context (`910 tok/s` Burst · `99%` Prefix Hits · `0` Fallbacks)
<p align="center">
  <img src="docs/assets/promo/phylotic_agentic_splitscreen.gif" alt="Phylotic driving live autonomous coding harness at 70K-75K context on RTX 5090" width="100%" />
</p>

- **Live Model Switcher (`/v1/admin/switch-model`):** Hot-swap between cataloged models directly from the cockpit header with request draining, clean VRAM release, and automatic `--kv-cache-dir` flush/restore (`475.5 ms` `Muse → Qwen4 → Muse` `64K` restore at `99.97%` hit rate, `0.0 MiB` per-switch leak).
- **Clear CTA (`/v1/telemetry/reset`), Run Fast Benchmark & Share Perf:** Reset rolling medians and sparklines in one click without unloading GPU weights, run the built-in ~10–15 s standardized benchmark (`Cold PP`, `Warm TTFT`, `T=0/T=1 Decode`, `SAM`), and export a branded **`1200×630` PNG performance card** directly from the browser.
- **Drop-In Agentic API Server:** Full native OpenAI (`/v1/chat/completions`, supporting both `max_tokens` and `max_completion_tokens`) and Anthropic (`/v1/messages`) streaming SSE + tool-calling (`tools` / `tool_calls` / `tool_use` / `tool_result`) compatibility for Claude Code, OpenCode, Cursor, Continue, and custom harnesses.

*(More 1x real-time captures & annotated visuals in [`docs/assets/promo/`](docs/assets/promo): [`phylotic_40k_sam_burst.gif`](docs/assets/promo/phylotic_40k_sam_burst.gif), [`promo_01_telemetry_blueprint.png`](docs/assets/promo/promo_01_telemetry_blueprint.png), [`promo_02_social_launch_1953.png`](docs/assets/promo/promo_02_social_launch_1953.png), and [`promo_03_agentic_split_70k.png`](docs/assets/promo/promo_03_agentic_split_70k.png).)*

---

## Deep-Dive Reference

<details>
<summary><strong>1. Architecture & Blackwell Engineering Highlights</strong></summary>

- **`.jane` Zero-Repack Container (`include/optc/container.hpp`):** 256-byte aligned single-mmap binary layout (`JANEv001`, backward-compatible with `OPTCv001`) with per-tensor 64-bit FNV-1a checksums and `1.53–4.77 s` cold NVMe boot.
- **2D TMA 1-Term `W4A4` MLP Prefill:** Fused Blackwell `sm_120a` 2D TMA 1-term `NVFP4` MLP prefill + `pf_chunk=4096` delivers **`1,730.7 TFLOPS`** cold-L2 MLP (`2.36×` vs 2-term) and lifts `Muse-Glimmer-1.5-30B` live prefill to **`15.68K pp/s` (`+63.7%`)** at `4K` and **`12.23K pp/s` (`+51.9%`)** at `64K`.
- **QAT-Exact Unit-Scale Block-16 `NVFP4` KV (`--kv-mode nvfp4` / `--nvfp4-kv`):** `72 B/head` (`3,744 B/tok`), zero Hadamard rotation, `cos = 0.999999` vs FP32 reference, enabling **`1M`-token `3/3` needle recall in `23.67 GiB` peak VRAM** on `Muse-Glimmer-1.5-30B` (fits a `24 GB` GPU!).
- **Rolling FP16 KV Tail:** Keeps the hot decode tail in FP16 before flushing committed blocks into `K4V4`, closing the `114`-item quality gap (`98/114` exact tie with `K8V8`, `129/154` total) at `850.8 t/s` on `Qwen4-35B-A3B-MDD` and enabling `256K` on `Qwen 3.8 Flash-Next 125B`.
- **Exact Speculation Stack (`TVD=0`):**
  - `5L DMTP B=16` (`Qwen4`) & `Tree-DFlash2` (`Muse-Glimmer`, `Mistral 5 Nano`, `Flash-Next`) CUDA-graph drafters with `Commit || Draft` overlap.
  - **Online Bayesian Speculation Controller (`OPTC_SPEC_BAYESIAN=1`):** Unlocks multi-round `SPEC_WHILE` chunks and lifts `Flash-Next` prose decode **`+8.8%`** (`350 → 381.5 t/s`, `-6.8% ms/r`) while preserving `SAM K=63` burst speed.
  - **`SAM K=63` Suffix Automaton (`session_sam.hpp`):** Wired across all 4 models for **`1,626–4,067 t/s`** exact code-edit and structured repetition acceleration.
- **CUDA VMM Lazy KV Backing (`OPTC_VMM_KV=1`):** Dynamic `cudaGetDriverEntryPointByVersion` virtual-address reservation with on-demand physical page backing (zero static `nvcuda.dll` import), saving up to **`-7.41 GiB`** idle VRAM on `1M` `Muse` `k8v8`, **`-3.69 GiB`** on `1M` `Muse` `nvfp4`, **`-2.47 GiB`** on `256K` `Qwen4`, and **`-1.62 GiB`** on `256K` `Flash-Next`.
- **Persistent SHA-NI NVMe Disk KV Cache (`--kv-cache-dir`):** Runtime-CPUID **SHA-NI (`2,640 MB/s`, `6.5×` vs scalar)** checksummed disk snapshots with post-stream write-through restore `64K` (`385.55 MB`) prefixes in **`473.5 ms` (`13.8×` faster than cold)** across process restarts and live cockpit model hot-swaps (`99.97%` cache hit).
- **Bit-Exact `PRMT` `E2M1`/`E4M3FN` Codecs (`kernels/nvfp4_codec.cuh`):** Verified **`0` bit mismatches** across all `256` `E2M1x2`, `65,536` `E4M3FNx2`, and `524,288` `E2M1x8` words on both Blackwell (`sm_120a`) and live Ampere (`RTX 3080 Ti`, `sm_86`), laying the portable codec foundation for `sm_86` / `sm_89` / `sm_121a`.
- **Blackwell `sm_120a` Core Kernel Suite (`kernels/*.cuh`, `0 B` Spills):** `865 TOPS` FP8-E4M3 Prefill TC, `1,620 GB/s` 1-kernel pipelined `NVFP4` MoE, `1,630+ GB/s` persistent `BK=256 LDG.256` H64-INT6 LM-Head, Zero-KV-SMEM `K8V8`/`K4V4` Sparse Flash Attention, and unified 8-lane `LDG.256` GDN Spec-RO kernels.

</details>

<details>
<summary><strong>2. Hardware & VRAM Scaling Matrix (24 GB / 32 GB / 96 GB & Architecture Notes)</strong></summary>

### GPU Tier Scaling

| GPU Tier | VRAM | Recommended Preset / Flags | Verified Context & Highlights | Status |
|---|---:|---|---|---|
| **RTX 5090 (`32 GB` Desktop)** | `32 GB` | `--preset 32gb` or `--preset 1m` | All 4 models verified: `1M` `Qwen4`/`Muse`/`Nano`, `256K` `Flash-Next` (`65.7K pp/s`, `1,464` peak, `4,067` SAM) | **Primary — Fully Verified** |
| **RTX 5090 (`24 GB` Laptop)** | `24 GB` | `--24gb` or `--kv-mode nvfp4` | **`Muse-Glimmer 1M` in `23.67 GiB`** (`NVFP4-g16`, `3/3` needles) · **`Qwen4 256K` in `22.99 GiB`** (`K4V4`) | **VRAM Budget Verified** |
| **RTX PRO 6000 Blackwell** | `96 GB` | `--max-ctx 1064960` (`K8V8` lossless) | Full `1M+` lossless `K8V8` across all models + optional VRAM-resident PLE | **Supported (`sm_120a`)** — same binary |
| **Blackwell GB10 (`sm_121a`)** | Unified | Portable `PRMT` NVFP4/FP8 codec path | Bit-exact `nvfp4_codec.cuh` ready | **Codec Ready** |
| **Ada (`sm_89`) / Ampere (`sm_86`)** | `12–24 GB` | Portable `PRMT` codec verified on `RTX 3080 Ti` (`sm_86`) | `0` bit mismatches across all `E2M1`/`E4M3FN` words; full `sm_86`/`sm_89` GEMM/attention runner port on roadmap | **Codec Verified · Runner Roadmap** |

**Recommended host RAM:** `32 GB` minimum for `Qwen4-35B-A3B-MDD` (`16.05 GiB` mmap'd lossless `DFloat11` PLE); `Qwen 3.8 Flash-Next 125B` streams `ng3` PLE directly from NVMe in **`1.5 GiB` RAM** (with opt-in RAM PLE for `209.2 t/s` plain decode).

### `Qwen4-35B-A3B-MDD` Full `1K → 1M` Depth Scaling (`1× RTX 5090 32 GB`, `Loop-1`)

| Context Depth | KV Mode | Cold Prefill (`pp/s`) | Cold TTFT | Warm TTFT | Decode (`tok/s`) | Round Time | Needles |
|---:|---|---:|---:|---:|---:|---:|:---:|
| **Short (`<128`t)** | `K8V8` | — | **`20.7–27.3 ms`** | **`4.34–4.47 ms`** | **`954–988` mean / `1,464.4` peak** | **`4.38–4.46 ms/r`** | — |
| **`1K`** (`1,018`t) | `K8V8` | **`25,183`** | **`40.4 ms`** | **`4.44 ms`** | **`1,057.9` cold / `1,212.6` warm** | **`4.65 ms/r`** | **PASS** |
| **`64K`** (`64,900`t) | `K8V8` | **`63,621–65,700`** | **`1.020 s`** | **`4.35 ms`** | **`816.4` cold / `813.6` warm** | **`4.75 ms/r`** | **PASS** |
| **`256K`** (`260,449`t) | `K8V8` | **`61,833`** | **`4.212 s`** | **`5.07 ms`** | **`917.5` cold / `747.7` warm** | **`4.98 ms/r`** | **PASS** |
| **`512K`** (`509,714`t) | `K8V8` | **`58,639`** | **`8.693 s`** | **`5.93 ms`** | **`674.2`** (`v1prefix`) / **`659.9`** (`joint`) | **`4.75–4.85 ms/r`** | **3 / 3 PASS** |
| **`1M`** (`1,020,229`t) | **`K4V4 + Tail`** | **`53,165–53,504`** | **`19.07–19.19 s`** | **`6.70–7.29 ms`** | **`733.3` cold / `751.2` warm** | **`4.76–4.99 ms/r`** | **3 / 3 PASS** |

</details>

<details>
<summary><strong>3. Building from Source, Devloop Presets & Verification Gates</strong></summary>

Phylotic ships first-class `CMakePresets.json` Ninja + `sccache` presets with split C++20 host / CUDA kernel TUs (`cmake/runner_sources.cmake`) so single-line host edits rebuild and relink in **`5.2–7.9 s`**, and scoped runner inner-loop builds + tests complete in **`~24 s`**.

```powershell
# Windows: full Ninja release build + single-pass PTXAS/SASS gate + inner CTest suite
powershell -ExecutionPolicy Bypass -File scripts\dev_build.ps1 -Preset ninja-release -InnerOnly -RunTests

# Scoped single-runner inner loop (ninja-muse | ninja-qwen4 | ninja-nano | ninja-flash-next | ninja-core)
powershell -ExecutionPolicy Bypass -File scripts\dev_build.ps1 -Preset ninja-muse -InnerOnly -RunTests
```

```bash
# Linux / Cross-Platform CMake Presets
cmake --preset ninja-release
cmake --build --preset ninja-release
ctest --preset inner    # Fast inner-loop contracts + PTXAS/SASS gates
ctest --preset outer    # Full 64/64 CTest suite including GPU smoke tests
```

### Paired Benchmarking & Hard Engineering Gates
- **Paired Reproducibility (`scripts/bench_paired_v2.py`):** Stdlib Python harness enforcing file-redirected server logs, single-GPU isolation, process-tree cleanup, canonical 2-turn warm TTFT, and paired **`CTL1 → CAND → CTL2`** (`<= 0.5%` drift gate).
- **Single-Pass PTXAS & SASS Verification (`scripts/check_ptxas_gate.py`):** Fail-closed build-time enforcement across all 4 runners:
  - **`0 B`** register spills, stack frame, or local memory (`lmem`)
  - **`0`** `(LDG|STG|LDGSTS) [R+UR]` Blackwell SASS address-mode traps
  - Dynamic shared-memory audit within `sm_120a` limits
- **Zero-Dependency Windows Static Binary:** Built with `/MT`; `dumpbin /dependents` verified **`WS2_32.dll` + `KERNEL32.dll` ONLY** (zero `nvcuda.dll`, `ADVAPI32.dll`, or MSVC runtime DLLs).
- **Test Suite:** **`64/64` CTest PASS** across core CPU contracts, KV/codec unit tests, Phase E CLI/cockpit tests, PTXAS/SASS gates, and live mini-GPU smokes.

</details>

<details>
<summary><strong>4. Model-Specific Notes, Converting to <code>.jane</code> & CLI Reference</strong></summary>

### Direct Standalone Binary Usage (`phylotic-server`, No Python Required)

```bash
# Auto-discover model + drafter + PLE + tokenizer by preset
phylotic-server --model-preset qwen4 --models-dir /path/to/models --preset 32gb --port 8099
phylotic-server --model-preset muse-glimmer --models-dir /path/to/models --kv-mode nvfp4 --max-ctx 1048576 --kv-cache-dir ./kv-cache
phylotic-server --model-preset mistral5-nano --models-dir /path/to/models --port 8099
phylotic-server --model-preset flash-next --models-dir /path/to/models --port 8099

# Explicit paths (Qwen4 1M K4V4 + Rolling FP16 Tail)
phylotic-server \
  --model qwen4-35b-a3b-mdd.jane \
  --ple-df11 qwen4-35b-a3b-mdd-ple-df11.bin \
  --drafter qwen4-35b-a3b-mdd-dmtp-b16-v1prefix.jane \
  --loop-depth 1 --k4v4-only-kv --max-ctx 1064960 --port 8099
```

### Model-Specific Notes & Hugging Face Repositories
- **`Qwen4-35B-A3B-MDD`** ([`saddestmartian/Qwen4-35B-A3B-MDD`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD) + [`-DMTP`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD-DMTP)): Supports `--preset 32gb` (`512K K8V8`), `--preset 1m` (`1M K4V4 + Rolling FP16 Tail`), `--24gb` (`256K` in `22.99 GiB`), optional `--loop-depth 2|3 --loop-dir <adapter_dir>`, and opt-in `--defect-kidx-codebook <file.bin>` (`2.0 BPE`, `-254 MiB` VRAM @ `1M`). See [`huggingface/Qwen4-35B-A3B-MDD/README.md`](huggingface/Qwen4-35B-A3B-MDD/README.md).
- **`Muse-Glimmer-1.5-30B`** ([`saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL`](https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL) / [`-Uncensored`](https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL-Uncensored)): Native `NVFP4` weights (`14.60 GiB`); supports `--kv-mode bf16|k8v8|k4v4|nvfp4` (`--nvfp4-kv` fits `1M` in `23.67 GiB`), `2D TMA` 1-term W4A4 prefill, `Tree-DFlash2`, `SAM K=63`, `--kv-cache-dir` NVMe persistence, and `default` / `uncensored` CLI variants.
- **`Mistral 5 Nano 95B`** ([`saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER) / [`-Uncensored`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-Uncensored)): `EXL3 mul1 2.12 bpw` Latent-MoE (`default`) and H2-trunk (`uncensored` / `h2-uncensored`) with `Tree-DFlash2 B=8`, `SAM K=63`, and `512K K8V8` & `1M K4V4` (`3/3` needles).
- **`Qwen 3.8 Flash-Next 125B`** ([`saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN`](https://huggingface.co/saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN)): `EXL3 mul1 1.66 bpw` with streaming `ng3` NVMe PLE (`--ple-file`, `1.5 GiB` RAM footprint; opt-in RAM PLE for max plain decode), `Tree-DFlash2 B=8`, `SAM K=63`, and `256K K4V4 + Rolling FP16 Tail`.

### Key CLI Flags & Sampling Defaults
- **Provider Sampling Defaults (overridable per request or CLI):** `T=0.70`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`, `frequency_penalty=0.0`, `repetition_penalty=1.0`, `max_tokens`/`max_completion_tokens=8192`.
- **KV & Speculation Controls:** `--kv-mode <bf16|k8v8|k4v4|defect|nvfp4>`, `--preset <32gb|1m|2m|24gb>`, `--defect-kv`, `--defect-kv-codebook <path>`, `--nvfp4-kv`, `--k8v8-only-kv`, `--k4v4-only-kv`, `--cold-kv`, `--vocab-block`, `--lsa-indexer`, `--ple-low-ram`, `--ple-cache-mb <MiB>`, `--kv-cache-dir <dir>`, `--kv-cache-max-gb <GB>`, `--sam` / `--no-sam`, `--sam-max-k <K>`, `OPTC_VMM_KV=1|0`, `OPTC_SPEC_BAYESIAN=1|0`.

### Converting Models to `.jane` Format
```bash
phylotic convert --hf-dir /path/to/Qwen4-35B-A3B-hf --out my-model.jane
python tools/pack_ple_df11.py --input model-fp8-mtp-ple.safetensors --output my-ple-df11.bin --optc my-model.jane
```
See **[`docs/CONVERTING_TO_JANE.md`](docs/CONVERTING_TO_JANE.md)** for complete quantization layouts (`NVFP4`, `FP8-E4M3`, `H64-INT6`, `DFloat11`), drafter packing, and new-architecture porting instructions.

</details>

---

## Acknowledgements & License

- **Algorithms:** Lossless DFloat11 entropy compression for per-layer embeddings, exact Leviathan et al. (`TVD=0`) speculative rejection sampling, and Suffix Automaton (`SAM`) pattern speculation.
- **Model Checkpoints:** Model weights retain their respective upstream licenses (e.g. Apache-2.0 / Qwen / Mistral / Muse terms).
- **License:** Phylotic engine source code, kernels, CLI, and tooling are licensed under the **[Apache License, Version 2.0](LICENSE)**.
