<p align="center">
  <img src="docs/assets/phylotic_hero.jpg" alt="Phylotic v3 — Blackwell sm_120a Multi-Model Single-GPU CUDA Inference Engine" width="100%" />
</p>

<h1 align="center">Phylotic</h1>

<p align="center">
  <strong>Blackwell <code>sm_120a</code> Multi-Model Single-GPU CUDA Inference Engine · <code>.jane</code> Zero-Repack Format</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-13.0%2B_sm__120a-76b900.svg" alt="CUDA 13.0+ sm_120a" /></a>
  <a href="#4-model-flagship-benchmarks"><img src="https://img.shields.io/badge/Speculative-Exact_TVD%3D0-34d399.svg" alt="Exact Speculative TVD=0" /></a>
  <a href="#4-model-flagship-benchmarks"><img src="https://img.shields.io/badge/Context-Up_to_2.09M_GPU--Resident-a78bfa.svg" alt="Up to 2.09M Context" /></a>
  <a href="#live-localhost-telemetry-cockpit"><img src="https://img.shields.io/badge/Live_UI-Localhost_Cockpit-38bdf8.svg" alt="Live Localhost Cockpit" /></a>
</p>

Phylotic is a zero-dependency C++20/CUDA inference engine engineered for single-GPU NVIDIA Blackwell (**`RTX 5090 24–32 GB`** and **`RTX PRO 6000 96 GB`**). One unified static binary (`WS2_32.dll + KERNEL32.dll` only on Windows) serves **four flagship model families** (`30B` dense hybrid through `125B` MoE) plus a **self-registering Modular Runner #5+ SDK** ([`docs/ADDING_A_RUNNER.md`](docs/ADDING_A_RUNNER.md)), with exact `TVD=0` speculative decoding (`5L DMTP B=16`, `Tree-DFlash2`, and `SAM K=63`), continuous batching up to **`c=64`** with graphed batched speculation (`c=2..8`) and batched Cold-KV, **pluggable multimodal vision** (`--section vision=...` for **Muse Vision**, **Pixtral**, and **Qwen-VL** via `0 B`-spill Blackwell ViT kernels), **`TVD=0` `json_schema` FSM** & multi-token spec `logprobs`/`top_logprobs`, **`2.09M`-token GPU-resident context** via `DEFECT` Track 2 KV (and **`22.57 GiB` `1M` via QAT `NVFP4-g16` KV** — fitting on a `24 GB` GPU), unified **4/4 cross-model `--kv-mode` parity** (`bf16`/`fp16`/`k8v8`/`nvfp4`/`k6v4`/`k4v4`/`defect`), CUDA-Graphed `DeepSelect v2` Cold-KV + `StrideKV (s=2)` (`1M` context across all four families), **`<80 ms` IOCP/DMA NVMe Disk KV** (`4.98 GB/s`) + multi-branch `RadixPrefixPool`, universal auto-detecting `.jane` conversion (`tools/convert_auto.py`), and an embedded real-time localhost telemetry cockpit.

> [!IMPORTANT]
> **Exact Speculative Guarantee (`TVD=0`):** Every Phylotic speculative path — `5L DMTP B=16`, `Tree-DFlash2`, Online Bayesian speculation control, batched speculation (`c=2..8`), and `SAM K=63` Suffix Automaton — uses exact Leviathan rejection sampling. Output distributions are mathematically **`100%` identical (`TVD=0`)** to the loaded `.jane` target model.

---

## 4-Model Flagship Benchmarks

All measurements below are **verified on `1× NVIDIA RTX 5090 (32 GB, sm_120a, Windows 11, CUDA 13.2)`** with **`5/5` PTXAS/SASS gates passing** (`0 B` register spills and `0` `[R+UR]` Blackwell SASS traps across all four LLM runners + Vision ViT).

| Metric (`1× RTX 5090 32 GB`) | `Qwen4-35B-A3B-MDD` | `Muse-Glimmer-1.5-30B` | `Mistral 5 Nano 95B` | `Qwen 3.8 Flash-Next 125B` |
|---|---|---|---|---|
| **Architecture & Quant** | `35B / A3B` `256E` MoE (`30 GDN / 10 QSA`), `NVFP4 + FP8 + DF11 PLE` | `30B` Dense Hybrid (`39 SWA / 13 Global NoPE`), native `NVFP4` (`14.60 GiB`) | `95B / A7B` `512E` Latent-MoE (`32 GDP / 8 Sparse MQA`), `EXL3 2.12 bpw` | `125B` `512E` MoE (`36 GDN / 12 QSA`), `EXL3 1.66 bpw` + `ng3` NVMe PLE |
| **Uncached Spec Decode (`c=1`, `TVD=0`)** | **`1,058–1,213 t/s`** (`1,464` peak); `644–851` agentic `1K–512K` (**`1,129`** max @ `512K`); **`652–824` @ `2.09M`**; `319.6` @ `1M K8V8` Cold-KV | **`431–543 t/s`** (`1,332` peak @ `1K`, **`475 t/s` @ `64K NVFP4`**); **`221–262` @ `1M`** | **`550.1 t/s`** (`725.7` peak); Wave N6 **`65K B=8 +7.05%` (`471.1`)** & `1K +3.31%` (`498.2`); `StrideKV (s=2)`: **`445.8`** (`256K K8V8`, `+6.3%`) / **`416.2`** (`512K K4V4`, `+8.9%`); **`383–493` @ `1M`** | **`381.5 t/s`** prose · **`407–529 t/s`** code; Wave F3 `1K +3.24%` & **`42K 381.2`** (`-392 µs/r`); **`404.7 t/s`** @ `64K` Cold-KV |
| **Code-Edit / Cached (`SAM K=63`)** | **`4,067 t/s`** | **`1,626–2,513 t/s`** | **`1,994–2,565 t/s`** (Wave N6 `+5.24%`) | **`1,873–2,047 t/s`** (Wave F3 `+3.48%`, `-70.5%` D2D) |
| **Plain `T=1` / Dynamic Loop-2** | **`416.6 t/s`** (`1K`) · Dynamic Loop-2 **`410.1`** (`843.4` DMTP) | **`99.7 t/s`** short · `93.6` (`64K`) | **`424.6 t/s`** short (Wave N6 `+2.1–5.6%`) · `363–378` (`64K`) | **`209.2 t/s`** (RAM PLE) · `202.2` (`2 GiB` NVMe, Wave F3 `+5.6–8.6%`) |
| **Cold Prefill (`pp/s`)** | **`66.1K`** (`64K` & `128K`) · **`64.1K`** (`256K`) · **`61.0K`** (`512K`) · **`49.4–53.5K`** (`1M`) · **`36.1K`** (`2.09M`) | **`16.7K`** (`8K`, 2-term 2D TMA) · **`13.4K`** (`64K K8V8`) / **`12.1K`** (`NVFP4`) · `2.1K` (`1M`) | **`17.2K`** (`4K`) · **`16.06K`** (`65K`, Wave N6 **`+5.88%`**) · **`12.1K`** (`256K`) · **`5.4K`** (`1M`) | **`14.0–14.1K`** (`16K`) · **`14.0–14.3K`** (`64K`) · **`13.2K`** (`256K K4V4`) *(VRAM-res; `1M` Cold-KV UVA-bound)* |
| **Warm Prefix & DMA Disk KV TTFT** | **`2.7–4.4 ms`** 2-turn · **`46.8–58.9 ms`** MT (`1K–128K`) · **`66.1 ms`** (`512K`) · **`156.4 ms`** (`2.09M`) · **`<80 ms` DMA NVMe** (`4.98 GB/s`) | **`18.0 ms`** RAM · **`98.8 ms`** MT (`64K`) · **`<80 ms` DMA NVMe** (`PHYLKV02`) | **`4.6–9.6 ms`** (`16K`) · **`101.6 ms`** (`256K`) · **`134.3 ms`** (`512K`) · **`210.9 ms`** (`1M` O(1)!) · **`<80 ms` DMA NVMe** | **`0.46 ms`** short · **`64.9 ms`** MT (`64K`) · **`96.6 ms`** (`256K`, `100%` hit) · **`<80 ms` DMA NVMe** |
| **Max GPU Context, KV Parity & Vision** | **`2.09M` `DEFECT`** (`30.41 GiB`, **`11/11` PASS**) · **`1M` `K8V8` Cold-KV** (`29.83 GiB`) · Full 4/4 `--kv-mode` parity · **`Qwen-VL`** Vision | **`1M NVFP4-g16`** (**`22.57 GiB` — fits 24 GB!**, **`9/9` PASS**) · Full `--kv-mode` parity · **`Muse Vision`** | **`1M` `K8V8` Cold-KV** (`28.8–29.7 GiB`) · **`1M K4V4`** (`31.84 GiB`, **`9/9` PASS**) · Full `--kv-mode` parity · **`Pixtral`** Vision | **`1M` `DeepSelect v2` Cold-KV** (`28.55–29.32 GiB`, **`4×`** jump, PASS) · **`256K`** VRAM (`7/7` PASS) · Full `--kv-mode` parity · **`Qwen-VL`** Vision |
| **Peak Concurrency (`c=2..64`)** | **`3,439 E2E / 3,573 Steady`** (`c=64`, `25.65 GiB`; `c=2 733.5`, `c=8 1,889`; **Batched Cold-KV `c=4 730.9 t/s`**, `0 B` extra hot VRAM) | **`6,253 Steady`** short / **`2,857`** `64K` (`c=64`, `19.60 GiB`; `c=8 891`) | **`2,808 E2E / 3,036 Steady`** (`c=16`, `29.39 GiB` 100% VRAM) | **`942.1 t/s`** (`c=8` **Graphed Batch-Spec default ON**: **`+38.3%@c=2 / +15.7%@c=4 / +15.8%@c=8`**!) · `882 E2E` (`c=64`, `29.25 GiB`) |
| **Local `154`-Item Quality** | **`131/154`** `K8V8` (`85.1%`) · **`129/154`** `K4V4+Tail` (`83.8%`) | **`128/154`** Stock (`83.1%`, GPQA `33/40`) · **`126/154`** Abliterated v2 (`81.8%`) | **`135/154`** (**`87.7%`**, LCB `11/12`, `0` cap) | **`127/154`** (`82.5%`, MMLU `35/42`) |
| **Cold Boot (`0 → /health`)** | **`3.55–4.06 s`** | **`1.53–1.56 s`** | **`4.42–5.04 s`** (`5.04 s` `1M K8V8` Cold-KV) | **`4.77–5.57 s`** (`5.57 s` `1M` Cold-KV) |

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

# 2M GPU-resident DEFECT context on 1x RTX 5090 (30.41 GiB peak, 652-824 tok/s!)
phylotic run --model-preset qwen4 --preset 2m --open-ui

# 24 GB GPU / Laptop preset (auto-configures 4-bit KV + 4096 prefill chunk + 256K ctx)
phylotic run --model-preset muse-glimmer --24gb --open-ui

# 1M QAT NVFP4-g16 KV (22.57 GiB peak, fits 24 GB!) + persistent NVMe Disk KV Cache
phylotic run --model-preset muse-glimmer --kv-mode nvfp4 --max-ctx 1048576 --kv-cache-dir ./kv-cache

# DeepSelect v2 Cold-KV: 1M context on 1x RTX 5090 32 GB
phylotic run --model-preset flash-next --preset 1m --cold-kv-prefetch --open-ui
phylotic run --model-preset mistral5-nano --cold-kv-prefetch --kv-mode k8v8 --cold-kv-blocks 16384 --open-ui

# Standalone VRAM StrideKV (s=2): +6.3% @ 256K K8V8 / +8.9% @ 512K K4V4 decode on Mistral 5 Nano
phylotic run --model-preset mistral5-nano --kv-retrieve-stride 2 --open-ui

# Pluggable Multimodal Vision (.jane vision section: Muse Vision, Pixtral, or Qwen-VL)
phylotic-server --model-preset qwen4 --section vision=./vision-qwen-vl.jane --port 8099

# Universal Auto-Detecting .jane Converter (LLM + Vision + Drafter)
python tools/convert_auto.py --hf-dir /path/to/hf-checkpoint --out model.jane --verify
python tools/convert_auto.py --hf-dir /path/to/vlm-checkpoint --family vision --out vision.jane --verify

# Reproduce headline claims in 1 command (watch the cockpit animate live)
phylotic bench --tier quick                 # 1K T=0/T=1 decode + Warm Prefix TTFT
phylotic bench --tier 64k                   # + 64K cold prefill, decode & needle check
phylotic bench --tier full                  # Full 1K -> 64K -> 256K -> 512K -> 1M suite
phylotic bench --tier 2m                    # + 2.09M DEFECT context & needle verification
phylotic bench --tier quick --concurrency 8 # + c=8 continuous batching aggregate throughput check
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

- **Live Model & KV-Mode Switcher (`/v1/admin/switch-model`):** Hot-swap between cataloged models, optional pluggable vision sections, and unified 4/4 KV storage modes (`auto`, `bf16`, `fp16`, `k8v8`, `nvfp4`, `k6v4`, `k4v4`, `defect`) directly from the cockpit header with request draining, clean VRAM release, and automatic `<80 ms` IOCP/DMA `--kv-cache-dir` flush/restore (`400 MiB` NVMe→GPU in `78.39 ms` / `4.98 GB/s`, `0.0 MiB` per-switch leak).
- **One-Click Claims, Batch Burst (`4×`), Fast Benchmark & Share Perf:** Reset rolling medians without unloading weights, test single-stream depth (`1K → 256K`), warm prefix TTFT (`2×`), `Batch Burst (4×)` continuous batching aggregate throughput, run the standardized ~10–15 s Fast Benchmark, and export a branded **`1200×630` PNG performance card**.
- **Drop-In Multimodal & Agentic API Server:** Full native OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/tokenize`, `image_url` base64 data URIs, `response_format` `TVD=0` `json_schema`/`json_object` FSM, `max_tokens`/`max_completion_tokens`, and fast multi-token speculative `logprobs`/`top_logprobs` `0..20` in both streaming SSE and non-streaming modes) and Anthropic (`/v1/messages`, `image` base64 content blocks, streaming SSE + `tools`/`tool_calls`/`tool_use`/`tool_result`) compatibility with `P5` streaming tokenization overlap for Claude Code, OpenCode, Cursor, Continue, and custom harnesses.

*(More 1x real-time captures & annotated visuals in [`docs/assets/promo/`](docs/assets/promo): [`phylotic_40k_sam_burst.gif`](docs/assets/promo/phylotic_40k_sam_burst.gif), [`promo_01_telemetry_blueprint.png`](docs/assets/promo/promo_01_telemetry_blueprint.png), [`promo_02_social_launch_1953.png`](docs/assets/promo/promo_02_social_launch_1953.png), and [`promo_03_agentic_split_70k.png`](docs/assets/promo/promo_03_agentic_split_70k.png).)*

---

## Deep-Dive Reference

<details>
<summary><strong>1. Architecture & Blackwell Engineering Highlights</strong></summary>

- **`.jane` Zero-Repack Container (`include/optc/container.hpp`):** 256-byte aligned single-mmap binary layout (`JANEv001`, backward-compatible with `OPTCv001`) with per-tensor 64-bit FNV-1a checksums and `1.53–5.55 s` cold NVMe boot.
- **Continuous Batching (`c=2..64`), Elastic VRAM Pooling, Batched Cold-KV & Graphed Batched Speculation (`c=2..8`):** Dual-mode `BatchScheduler` (`0.0%` `c=1` regression, `0 MiB` idle batch VRAM, `0` leaked KV pages) with dynamic batched prefill budgeting, Flash-Next 2-segment CUDA-Graphed batched speculation (`+38.3%@c=2 / +15.7%@c=4 / +15.8%@c=8` default ON), Qwen4 Batched Cold-KV (`c=4 730.9 t/s`, `0 B` extra hot VRAM), and shared `dflash2_batch_drafter.cuh` delivers **`6,253 t/s`** (`Muse c=64`), **`3,573 t/s`** (`Qwen4 c=64`, `c=2 = 733.5`, `c=8 = 1,889`), **`3,036 t/s`** (`Nano c=16`), and **`942 t/s`** (`Flash-Next c=8` graphed spec).
- **Pluggable Multimodal Vision (`--section vision=...`, `0 B` Spill Blackwell ViT):** Zero-dependency C++20 image preprocessor (`Base64`/`PPM`/`BMP`/`PNG` + Adler-32 + Windows WIC container-format allowlist & decompression-bomb guards), standalone `JANEv001` `"section":"vision"` packer (`tools/pack_vision_jane.py`, `333/333` real HF Qwen4/Qwen3-VL keys mapped), and `sm_120a` `0 B` spill ViT CUDA kernels (`kernels/vision_vit_ops.cuh`, `ptxas_vision_spill_smem_gate` PASS) supporting **Muse Vision**, **Pixtral**, and **Qwen-VL** (exact HF `rotate_half` 2D RoPE + variable-resolution multi-image `cu_seqlens` bidirectional attention, `0 B` idle scratch VRAM).
- **Self-Registering Modular Runner #5+ SDK (`include/optc/runner_registry.hpp`, `runner_sdk.hpp`):** Onboard new model architectures with `PHYLOTIC_REGISTER_RUNNER(...)`, shared `RunnerBase`/`RunnerServiceKit`/`RunnerPrefixKit` (`RadixPrefixPool` + `DiskKvCache` + `IdleVramGuard` + vision attachment), executable `reference_modular_v1` runner, reusable E10 Conformance Suite (`test_runner_sdk_conformance`), and step-by-step guide in [`docs/ADDING_A_RUNNER.md`](docs/ADDING_A_RUNNER.md).
- **`<80 ms` IOCP/DMA Disk KV (`PHYLKV02`), Multi-Branch `RadixPrefixPool` & 4/4 `--kv-mode` Parity:** Asynchronous Windows IOCP/DMA pinned staging ring restores `400 MiB` NVMe KV to GPU in **`78.39 ms` (`4.98 GB/s`, `6.0×`)** across all 4 runners alongside `RadixPrefixPool` multi-branch prefix sharing and fail-closed 4/4 fleet KV parity (`bf16`/`fp16`/`k8v8`/`nvfp4`/`k6v4`/`k4v4`/`defect`).
- **`DEFECT` Track 2 Main QSA KV (`--preset 2m --kv-mode defect`, `544 B/blk`, `2.13 BPE`):** Unlocks **`2,089,689`-token (`2.09M`) GPU-resident context** on `1× RTX 5090 32 GB` (`30.41 GiB` peak VRAM, **`36,097 pp/s`** cold prefill, **`156.4 ms`** warm TTFT, **`651.5 mean / 824.1 max tok/s`**, needle PASS), paired with K4V4/DEFECT tree verification (`0 MiB` Tree-WY GDN).
- **2D TMA `W4A4` & Native `mxf8f6f4` Prefill + FP8 HC & GDN Warp-Spec Fusion:** Fused Blackwell `sm_120a` 2D TMA prefill (`cuTensorMapEncodeTiled`), mixed `TM=16/32/64` `mxf8f6f4` MoE prefill + auto `16K` chunking, FP8 Hyper-Connections cross-kernel fusion (`hc_a4_fused.cuh`), and GDN Stage-2 warp specialization (`gdn_stage2_ws_a5.cuh`) lift `Qwen4` Cold PP to **`66.1K pp/s`** (`64K–128K`) / **`61.0K pp/s`** (`512K`) and `Muse` to **`16.7K pp/s`** (`8K`) / **`13.4K pp/s`** (`64K K8V8`).
- **QAT-Exact Unit-Scale Block-16 `NVFP4` KV (`--kv-mode nvfp4`) + Overflow-Free `489.5 TF` FP16-TC Global NoPE:** `72 B/head` (`3,744 B/tok`), `cos = 0.999999` vs FP32, enabling **`1M`-token `9/9` needle recall in `22.57 GiB` peak VRAM** on `Muse-Glimmer-1.5-30B` (`475 t/s` @ `64K`, `221–262 t/s` @ `1M`, fits `24 GB` GPUs!).
- **O(1) In-Place VRAM Prefix Checkpointing, `DeepSelect v2` Cold-KV (`--cold-kv-prefetch`) & `StrideKV (s=2)` (`--kv-retrieve-stride 2`):**
  - On `Mistral 5 Nano 95B`, O(1) in-place VRAM GDP-only prefix checkpoints slash multi-turn warm TTFT at `256K` (`101.6 ms`, **`201×`**), `512K` (`134.3 ms`, **`386×`**), and `1M` (`210.9 ms`, **`821×`**); standalone VRAM `StrideKV (s=2)` (`--kv-retrieve-stride 2`) boosts `256K` `K8V8` decode **`419.6 → 445.8 tok/s` (`+6.3%`)** and `512K` `K4V4` decode **`382.3 → 416.2 tok/s` (`+8.9%`)** (needle PASS, `0` prefill regression); and `DeepSelect v2` Cold-KV (`--cold-kv-prefetch --kv-mode k8v8 --cold-kv-blocks 16384`) unlocks **`1M` Lossless `K8V8` in `28.8–29.7 GiB` VRAM** (`5.04 s` boot, off the `31.84 GiB` WDDM cliff).
  - On `Qwen 3.8 Flash-Next 125B`, `DeepSelect v2` Cold-KV (`--preset 1m --cold-kv-prefetch`) unlocks **`1M` (`1,048,576`) context on 1× 32 GB RTX 5090** (`4×` jump over `256K` VRAM-resident) in **`28.55–29.32 GiB` VRAM** (`5.57 s` boot, **`404.7 tok/s`** decode @ `64K`, needle PASS). VRAM-resident prefill remains **`13.2K–14.3K pp/s`**; `1M` Cold-KV prefill is currently UVA-bound pending Row-Major `layer_prefill` port.
  - On `Qwen4-35B-A3B-MDD`, `DeepSelect v2` Cold-KV + `StrideKV (s=2)` (`kernels/cold_kv_deepselect.cuh`) unlocks **`1M` Lossless `K8V8` (`974K` tok) in `29.83 GiB` flat VRAM** (**`319.6 tok/s`** decode, `1M` needle PASS, **`160 MiB`** total Hot-LRU across all 10 QSA layers) via a 100% CUDA-Graph-capturable GPU CLOCK hot-cache over pinned UVA host RAM.
- **Exact Speculation & Dynamic Depth Stack (`TVD=0`):**
  - `5L DMTP B=16` (`Qwen4`) with **`O(1)` QSA-Guided Layer-4 Attention** (`43.1–43.8 µs` dead-flat `4K → 256K`, **`20.20×`** faster @ `256K`), `0 MiB` Tree-WY GDN, and `Tree-DFlash2` (`Muse`, `Nano`, `Flash-Next`).
  - **Dynamic Per-Token Entropy/Routing Loop-2 Gate (`--loop-gate`):** Delivers Loop-2 refinement at **`91%` of Loop-1 speed** (`410.1 t/s` plain, `843.4 t/s` DMTP).
  - **Online Bayesian Speculation Controller (`OPTC_SPEC_BAYESIAN=1`) & `SAM K=63` Suffix Automaton:** Wired across all 4 models for **`1,626–4,067 t/s`** exact code-edit acceleration.
  - **Track B Research & Training Infrastructure:** `Hydra-EAGLE` (`Arch C`) 8×-batched LM-head kernels (`hydra_eagle_archc.cuh`), `32K` H64-INT6 + `R=512` `DynamicCopyHead` (`drafter_v3_ar.hpp`), dynamic `nvcuda.dll` CUDA 13.2 Green-Context SM partitioning (`green_context.hpp`), and Tier C Sticky-Router telemetry (`tier_c_codesign.hpp`).
- **Lossless `vocab-block-v1` (`--vocab-block`), CUDA VMM Lazy KV (`OPTC_VMM_KV=1`) & SHA-NI NVMe Disk KV (`--kv-cache-dir`):** `~31%` lossless `embed_tokens` VRAM reduction (`0`-bit diff), up to **`-7.41 GiB`** VMM idle savings, and **`2,640 MB/s`** SHA-NI verified NVMe snapshots (`473.5 ms` `64K` cold-restart restore).

</details>

<details>
<summary><strong>2. Hardware & VRAM Scaling Matrix (24 GB / 32 GB / 96 GB & Full 1K → 2.09M Depth Table)</strong></summary>

### GPU Tier Scaling

| GPU Tier | VRAM | Recommended Preset / Flags | Verified Context & Highlights | Status |
|---|---:|---|---|---|
| **RTX 5090 (`32 GB` Desktop)** | `32 GB` | `--preset 32gb`, `--preset 1m`, or `--preset 2m` | All 4 models verified: **`2.09M` `Qwen4`**, `1M` `Muse` / `Nano` / `Flash-Next` (`DeepSelect v2` Cold-KV) (`66.1K pp/s`, `1,464` peak, `4,067` SAM, `c=64` batching) | **Primary — Fully Verified** |
| **RTX 5090 (`24 GB` Laptop)** | `24 GB` | `--24gb` or `--kv-mode nvfp4` | **`Muse-Glimmer 1M` in `22.57 GiB`** (`NVFP4-g16`, `9/9` needles) · **`Qwen4 256K` in `22.99 GiB`** (`K4V4`) | **VRAM Budget Verified** |
| **RTX PRO 6000 Blackwell** | `96 GB` | `--max-ctx 1064960` (`K8V8` lossless) | Full `1M+` lossless `K8V8` across all models + optional VRAM-resident PLE | **Supported (`sm_120a`)** — same binary |
| **Blackwell GB10 (`sm_121a`)** | Unified | Portable `PRMT` NVFP4/FP8 codec path | Bit-exact `nvfp4_codec.cuh` ready | **Codec Ready** |
| **Ada (`sm_89`) / Ampere (`sm_86`)** | `12–24 GB` | Portable `PRMT` codec verified on `RTX 3080 Ti` (`sm_86`) | `0` bit mismatches across all `E2M1`/`E4M3FN` words; full `sm_86`/`sm_89` runner port on roadmap | **Codec Verified · Runner Roadmap** |

**Recommended host RAM:** `32 GB` minimum for `Qwen4-35B-A3B-MDD` (`16.05 GiB` mmap'd lossless `DFloat11` PLE, or `<128 MB` with `--ple-low-ram`); `Qwen 3.8 Flash-Next 125B` streams `ng3` PLE directly from NVMe in **`1.5 GiB` RAM**.

### `Qwen4-35B-A3B-MDD` Full `1K → 2.09M` Multi-Turn Agentic Depth Scaling (`1× RTX 5090 32 GB`, `c=1`)

| Context Depth | KV Mode | Cold Prefill (`pp/s`) | Cold TTFT | Warm Multi-Turn TTFT | Decode Mean / Max (`tok/s`) | Round Time | Needle | Peak VRAM |
|---:|---|---:|---:|---:|---:|---:|:---:|---:|
| **`1K`** (`1,043`t) | `K8V8` | `21,291` | `50.3 ms` | **`58.9 ms`** | **`817.3 / 845.9`** (`1,464` peak burst) | `4.74 ms/r` | **PASS** | `25.73 GiB` |
| **`8K`** (`8,440`t) | `K8V8` | `50,035` | `169.9 ms` | **`46.8 ms`** | `716.8 / 896.1` | `4.74 ms/r` | **PASS** | `24.73 GiB` |
| **`16K`** (`16,795`t) | `K8V8` | `60,193` | `301.7 ms` | **`48.2 ms`** | `693.0 / 835.4` | `4.75 ms/r` | **PASS** | `24.81 GiB` |
| **`32K`** (`33,716`t) | `K8V8` | `64,701` | `541.1 ms` | **`51.1 ms`** | **`831.9 / 1,038.0`** | `4.87 ms/r` | **PASS** | `24.97 GiB` |
| **`64K`** (`67,622`t) | `K8V8` | **`66,139`** | `1.046 s` | **`47.7 ms`** (`4.35 ms` 2-turn) | `768.7 / 931.3` | `4.76 ms/r` | **PASS** | `25.30 GiB` |
| **`128K`** (`136,168`t) | `K8V8` | **`66,146`** | `2.064 s` | **`50.1 ms`** | `734.6 / 939.7` | `4.88 ms/r` | **PASS** | `25.96 GiB` |
| **`256K`** (`273,402`t) | `K8V8` | **`64,075`** | `4.281 s` | **`53.7 ms`** | `643.5 / 764.2` | `4.91 ms/r` | **PASS** | `27.29 GiB` |
| **`512K`** (`498,761`t) | `K8V8` | **`61,041`** | `8.216 s` | **`66.1 ms`** | **`851.0 / 1,128.9`** | `4.93 ms/r` | **PASS** | `30.54 GiB` |
| **`1M`** (`1,001,923`t) | `K4V4 + Tail` | **`49,389`** | `20.317 s` | **`96.7 ms`** | `600.8 / 758.9` | `5.10 ms/r` | **PASS** | `29.72 GiB` |
| **`1M`** (`1,075,923`t) | `DEFECT` | `45,530` | `23.665 s` | **`86.7 ms`** | `569.4 / 766.2` | `5.52 ms/r` | **PASS** | `27.84 GiB` |
| **`2.09M`** (`2,089,689`t) | **`DEFECT`** | **`36,097`** | `57.955 s` | **`156.4 ms`** | **`651.5 / 824.1`** | `5.81 ms/r` | **PASS** | **`30.41 GiB`** |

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
ctest --preset inner    # Fast inner-loop contracts + PTXAS/SASS gates (66/66 PASS)
ctest --preset outer    # Full CTest suite including GPU smoke & parity tests
```

### Paired Benchmarking & Hard Engineering Gates
- **Paired Reproducibility (`scripts/bench_paired_v2.py`):** Stdlib Python harness enforcing file-redirected server logs, single-GPU isolation, process-tree cleanup, canonical 2-turn warm TTFT, and paired **`CTL1 → CAND → CTL2`** (`<= 0.5%` drift gate).
- **Single-Pass PTXAS & SASS Verification (`scripts/check_ptxas_gate.py`):** Fail-closed build-time enforcement across all 4 LLM runners + Vision ViT (`5/5` gates):
  - **`0 B`** register spills, stack frame, or local memory (`lmem`)
  - **`0`** `(LDG|STG|LDGSTS) [R+UR]` Blackwell SASS address-mode traps
  - Dynamic shared-memory audit within `sm_120a` limits
- **Zero-Dependency Windows Static Binary:** Built with `/MT`; `dumpbin /dependents` verified **`WS2_32.dll` + `KERNEL32.dll` ONLY** (zero `nvcuda.dll`, `ADVAPI32.dll`, or MSVC runtime DLLs).
- **Test Suite:** Full CTest suite across core CPU contracts, Track A & Track B CUDA unit/parity tests, multimodal Vision & E10 Runner SDK conformance suites, Phase E CLI/cockpit tests, **`5/5` PTXAS/SASS gates**, and live GPU smokes + permanent Step 5b determinism gates.

</details>

<details>
<summary><strong>4. Model-Specific Notes, Converting to <code>.jane</code> & CLI Reference</strong></summary>

### Direct Standalone Binary Usage (`phylotic-server`, No Python Required)

```bash
# Auto-discover model + drafter + PLE + tokenizer by preset
phylotic-server --model-preset qwen4 --models-dir /path/to/models --preset 32gb --port 8099
phylotic-server --model-preset qwen4 --models-dir /path/to/models --preset 2m --port 8099
phylotic-server --model-preset muse-glimmer --models-dir /path/to/models --kv-mode nvfp4 --max-ctx 1048576 --kv-cache-dir ./kv-cache
phylotic-server --model-preset mistral5-nano --models-dir /path/to/models --kv-retrieve-stride 2 --port 8099
phylotic-server --model-preset flash-next --models-dir /path/to/models --preset 1m --cold-kv-prefetch --port 8099

# Explicit paths (Qwen4 2.09M DEFECT Track 2 KV)
phylotic-server \
  --model qwen4-35b-a3b-mdd.jane \
  --ple-df11 qwen4-35b-a3b-mdd-ple-df11.bin \
  --drafter qwen4-35b-a3b-mdd-dmtp-b16-v1prefix.jane \
  --preset 2m --kv-mode defect --port 8099
```

### Model-Specific Notes & Hugging Face Repositories
- **`Qwen4-35B-A3B-MDD`** ([`saddestmartian/Qwen4-35B-A3B-MDD`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD) + [`-DMTP`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD-DMTP)): Supports `--preset 32gb` (`512K K8V8`), `--preset 1m` (`1M K4V4 + Rolling FP16 Tail`), **`--preset 2m`** (`2.09M DEFECT` in `30.41 GiB`), `--24gb` (`256K` in `22.99 GiB`), `--cold-kv-prefetch` + `--kv-retrieve-stride 2` (`DeepSelect v2` Cold-KV: **`1M` Lossless `K8V8`** / `974K` tok in `29.83 GiB` flat VRAM, `319.6 tok/s`, `160 MiB` total Hot-LRU across all 10 QSA layers, needle PASS), `--vocab-block`, `--lsa-indexer`, and `--loop-depth 2 --loop-dir <dir> --loop-gate`. See [`huggingface/Qwen4-35B-A3B-MDD/README.md`](huggingface/Qwen4-35B-A3B-MDD/README.md).
- **`Muse-Glimmer-1.5-30B`** ([`saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL`](https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL) / [`-Uncensored`](https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL-Uncensored)): Native `NVFP4` weights (`14.60 GiB`); supports `--kv-mode bf16|k8v8|k4v4|nvfp4` (`--nvfp4-kv` fits `1M` in `22.57 GiB`), 2-term `2D TMA` prefill, overflow-free `489.5 TF` FP16-TC global NoPE, `Tree-DFlash2`, `SAM K=63`, `c=64` batching (`6,253 t/s`), and `--kv-cache-dir` NVMe persistence.
- **`Mistral 5 Nano 95B`** ([`saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER) / [`-Uncensored`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-Uncensored)): `EXL3 mul1 2.12 bpw` Latent-MoE (`default`) and H2-trunk (`uncensored` / `h2-uncensored`) with `Tree-DFlash2 B=8`, `SAM K=63`, O(1) in-place `256K–1M` prefix checkpoints (`101.6–210.9 ms`), `c=16` `3,036 t/s` Steady concurrency, standalone VRAM `StrideKV (s=2)` (`--kv-retrieve-stride 2`: `419.6 → 445.8 tok/s` `+6.3%` @ `256K K8V8`, `382.3 → 416.2 tok/s` `+8.9%` @ `512K K4V4`, needle PASS, `0` prefill regression), `512K K8V8` / `1M K4V4` (`9/9` needles), and `DeepSelect v2` Cold-KV (`--cold-kv-prefetch --kv-mode k8v8 --cold-kv-blocks 16384`: **`1M` Lossless `K8V8` in `28.8–29.7 GiB` VRAM**, `5.04 s` boot).
- **`Qwen 3.8 Flash-Next 125B`** ([`saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN`](https://huggingface.co/saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN)): `EXL3 mul1 1.66 bpw` with streaming `ng3` NVMe PLE (`--ple-file`, `1.5 GiB` RAM footprint; opt-in RAM PLE for max plain decode), `Tree-DFlash2 B=8`, `SAM K=63`, `c=8` `898 t/s` Steady concurrency, **`256K` VRAM-resident `K4V4 + Rolling FP16 Tail`** (`13.2K–14.3K pp/s` prefill, `7/7` needles), and **`1M` (`1,048,576`) `DeepSelect v2` Cold-KV** (`--preset 1m --cold-kv-prefetch`: `28.55–29.32 GiB` VRAM, `5.57 s` boot, `404.7 tok/s` decode @ `64K`, needle PASS; `1M` Cold-KV prefill currently UVA-bound pending Row-Major `layer_prefill` port).

### Key CLI Flags & Sampling Defaults
- **Provider Sampling Defaults (overridable per request or CLI):** `T=0.70`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`, `frequency_penalty=0.0`, `repetition_penalty=1.0`, `max_tokens`/`max_completion_tokens=8192`.
- **KV, Vision, Runner, Batching & Speculation Controls:** `--kv-mode <bf16|fp16|k8v8|nvfp4|k6v4|k4v4|defect>`, `--section <name>=<path>` (e.g. `--section vision=vision.jane`, `--section runner=reference_modular_v1`), `--vision-section <path>`, `--preset <32gb|1m|2m|24gb>`, `--max-slots <1..64>`, `--defect-kv`, `--defect-kv-codebook <path>`, `--nvfp4-kv`, `--k8v8-only-kv`, `--k4v4-only-kv`, `--cold-kv`, `--cold-kv-prefetch`, `--cold-kv-blocks <N>`, `--kv-retrieve-stride <S>`, `--vocab-block`, `--lsa-indexer`, `--loop-gate`, `--ple-low-ram`, `--ple-cache-mb <MiB>`, `--kv-cache-dir <dir>`, `--kv-cache-max-gb <GB>`, `--sam` / `--no-sam`, `--sam-max-k <K>`, `OPTC_VMM_KV=1|0`, `OPTC_SPEC_BAYESIAN=1|0`.

### Converting Models to `.jane` Format & Adding New Runners
```bash
# Universal auto-detecting converter (LLM checkpoints, vision encoders, drafters)
python tools/convert_auto.py --hf-dir /path/to/Qwen4-35B-A3B-hf --out my-model.jane --verify
python tools/convert_auto.py --hf-dir /path/to/vlm-checkpoint --family vision --out my-vision.jane --verify
python tools/pack_ple_df11.py --input model-fp8-mtp-ple.safetensors --output my-ple-df11.bin --optc my-model.jane
```
See **[`docs/CONVERTING_TO_JANE.md`](docs/CONVERTING_TO_JANE.md)** for complete quantization layouts (`NVFP4`, `FP8-E4M3`, `H64-INT6`, `DFloat11`), vision/drafter packing, and **[`docs/ADDING_A_RUNNER.md`](docs/ADDING_A_RUNNER.md)** for onboarding Runner #5+ via the E10 Modular Runner SDK.

</details>

---

## Acknowledgements & License

- **Algorithms:** Lossless DFloat11 entropy compression for per-layer embeddings, exact Leviathan et al. (`TVD=0`) speculative rejection sampling, and Suffix Automaton (`SAM`) pattern speculation.
- **Model Checkpoints:** Model weights retain their respective upstream licenses (e.g. Apache-2.0 / Qwen / Mistral / Muse terms).
- **License:** Phylotic engine source code, kernels, CLI, and tooling are licensed under the **[Apache License, Version 2.0](LICENSE)**.
