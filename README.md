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

Phylotic is a zero-dependency C++20/CUDA inference engine engineered for single-GPU NVIDIA Blackwell (**`RTX 5090 24–32 GB`** and **`RTX PRO 6000 96 GB`**). One unified static binary (`WS2_32.dll + KERNEL32.dll` only on Windows) serves **four flagship model families** (`30B` dense hybrid through `125B` MoE) plus a **self-registering Modular Runner SDK** ([`docs/ADDING_A_RUNNER.md`](docs/ADDING_A_RUNNER.md)), with exact `TVD=0` speculative decoding powered by **on-policy fine-tuned `5L` drafters** (`5L DMTP`, `5L Tree-DFlash2`) and `SAM K=63` (**`2,478.3 t/s`** on Muse, **`2,075.0 t/s`** on Qwen4), custom Blackwell `sm_120a` 2D TMA & L2-hot MoE kernels (**`68.3K pp/s`** on Qwen4, **`20.1K pp/s`** on Nano, **`13.0K pp/s`** on 125B Flash-Next `1M` Cold-KV; `0 B` register spills and `0` `[R+UR]` SASS traps), **continuous batching up to `c=64`** with a **Shared Dynamic KV Pool** (Copy-on-Write prefix sharing, `0 B` idle batch overhead) and default-ON **batch-isolated FP16 recurrent state** (**`4,148.1 t/s` Steady / `3,972.8 E2E`** on Qwen4 `c=64`, **`2,975.6 Steady`** on Muse `c=64`, **`2,846.6 Steady`** on Nano `c=16`, **`1,117.8 Steady`** on 125B Flash-Next `c=12`), **pluggable multimodal vision** (`--section vision=...` for **Muse Vision**, **Pixtral**, and **Qwen-VL** via `0 B`-spill Blackwell ViT kernels), **`TVD=0` `json_schema` FSM** & multi-token speculative `logprobs`/`top_logprobs`, **`2.09M`-token GPU-resident context** via **2-Bit Compact KV** (`29.63 GiB`) and **`1M` in `21.81 GiB` via `NVFP4-g16` KV** (fitting on a `24 GB` GPU), unified **4/4 cross-model `--kv-mode` parity** (`bf16`/`fp16`/`k8v8`/`nvfp4`/`k6v4`/`k4v4`/`defect`), CUDA-Graphed `DeepSelect v2` Cold-KV with Row-Major `layer_prefill` + `StrideKV (s=2)` (`1M` context across all four families), **`<80 ms` IOCP/DMA NVMe Disk KV** (`4.98 GB/s`) + multi-branch `RadixPrefixPool`, universal 1-command `.jane` conversion (`tools/convert_auto.py` for HF `.safetensors`, EXL3, and vision encoders), and an embedded real-time localhost telemetry cockpit.

> [!IMPORTANT]
> **Exact Speculative Guarantee (`TVD=0`):** Every Phylotic speculative path — `5L DMTP B=16`, `Tree-DFlash2`, Online Bayesian speculation control, batched speculation (`c=2..32`), and `SAM K=63` Suffix Automaton — uses exact Leviathan rejection sampling. Output distributions are mathematically **`100%` identical (`TVD=0`)** to the loaded `.jane` target model.

---

## 4-Model Flagship Benchmarks

All measurements below are **verified on `1× NVIDIA RTX 5090 (32 GB, sm_120a, Windows 11, CUDA 13.2)`** using **out-of-the-box default `TVD=0` launch configurations** (`--moe-topp` OFF) with on-policy fine-tuned `5L` drafters, **`50/50` single-stream needles (`1K → 2.09M`) + full max-context batched needles (`1K → 1M`) passing**, and **`5/5` PTXAS/SASS gates passing** (`0 B` register spills and `0` `[R+UR]` Blackwell SASS traps across all four LLM runners + Vision ViT).

| Metric (Default `TVD=0`, `1× RTX 5090 32 GB`) | `Qwen4-35B-A3B-MDD` (`5L DMTP`) | `Muse-Glimmer-1.5-30B` (`5L DFlash-2`) | `Mistral 5 Nano 95B` (`5L DFlash-2`) | `Qwen 3.8 Flash-Next 125B` (`5L DFlash-2`) |
|---|---|---|---|---|
| **Architecture & Quant** | `35B / A3B` `256E` MoE (`30 GDN / 10 QSA`), `NVFP4 + FP8 + DF11 PLE` | `30B` Dense Hybrid (`39 SWA / 13 Global NoPE`), native `NVFP4` (`14.60 GiB`) | `95B / A7B` `512E` Latent-MoE (`32 GDP / 8 Sparse MQA`), `EXL3 2.12 bpw` | `125B` `512E` MoE (`36 GDN / 12 QSA`), `EXL3 1.66 bpw` + `ng3` NVMe PLE |
| **Short Spec `c=1` (`TVD=0`)** | **`1,010.0 t/s` mean** (**`787.6`** conv / **`884.7`** prose / **`1,445.6`** peak) | **`378.4 t/s` mean** (`321.1` conv / `421.8` prose / `267.5` code / **`503.3`** peak) | **`667.0 t/s` mean** (**`680.0`** conv / `571.1` prose / **`671.9`** code / **`745.1`** peak) | **`412.7 t/s` mean** (`346.9` conv / **`423.4`** prose / **`436.8`** code / **`443.5`** peak) |
| **Agentic Multi-Turn Spec (`1K → Max`, `TVD=0`)** | **`825.3 / 1,002`** (`1K`) · **`851.7 / 1,195`** (`8K`) · **`834.0`** (`16K`) · **`776.4 / 885.4`** (`64K`) · **`726.6 / 888.9`** (`256K`) · **`687.2 / 908.1`** (`512K`) · **`659.7 / 802.0`** (`1M K4V4`) · **`652.8 / 856.6`** (`1M 2-Bit KV`) · **`533.6 / 683.7`** (`2.09M 2-Bit KV`) · **`515.3`** (`1M` Cold-KV `64K`) | **`1,072.8 / 2,311`** (`1K K8V8`) · **`944.6 / 2,028`** (`8K K8V8`) · `564.3` (`16K K8V8`) / `458.5` (`NVFP4`) · `413.6` (`64K K8V8`) / `387.3` (`NVFP4`) · **`360.2`** (`256K`) · **`217.7 / 253.5`** (`1M NVFP4`) | **`588.0`** (`1K`) · `531.0` (`16K`) · **`640.9 / 840.7`** (`64K`) · **`495.5`** (`256K StrideKV s=2`) · **`474.1 / 540.5`** (`512K K4V4 s=2`) · **`390.8 / 417.8`** (`1M K4V4`) | **`394.2`** (`1K`) · `370.7` (`16K`) · **`393.9 / 472.3`** (`64K`) · **`357.4 / 434.1`** (`128K`) · **`339.1 / 392.1`** (`256K K4V4`) · `293.3 / 349.5` (`1M` Cold-KV `64K`) |
| **Code-Edit (`SAM K=63`, `4/4` 2-Edit / Long Copy)** | **`2,075.0 t/s`** (`4/4` 2-edit, `e/r=12.46`; up to **`4,067 t/s`** long verbatim copy) | **`2,478.3 t/s`** (`4/4` 2-edit, `e/r=46.45`; up to `2,513 t/s` long verbatim copy) | **`1,532.3 t/s`** (`4/4` 2-edit, `e/r=8.23`; up to `2,565 t/s` long verbatim copy) | **`1,060.4 t/s`** (`4/4` 2-edit, `e/r=14.19`; up to `2,047 t/s` long verbatim copy) |
| **Plain `T=1` / Dynamic Loop-2** | **`436.2 t/s`** (`1K`) · **`440.1 t/s`** (`64K`) · Dynamic Loop-2 **`522.2`** sampled / **`2,667.9`** SAM | **`99.1–100.5 t/s`** (`1K`) · **`94.6–95.7 t/s`** (`64K`) | **`444.6–450.0 t/s`** (`1K`) · **`441.4–443.3 t/s`** (`64K`) | **`219.4–222.1 t/s`** (`1K`, NVMe PLE) · **`213.4–219.4 t/s`** (`16K`) |
| **Cold Prefill (`16K / 64K / 256K` & Max)** | **`65.3K`** (`16K`) · **`68.3K`** (`64K`) · **`65.6K`** (`256K`) · **`62.0K`** (`512K`) · **`49.9K`** (`1M K4V4`) · **`36.9K`** (`2.09M 2-Bit KV`) | **`17.9K`** (`16K NVFP4`) / **`18.3K`** (`K8V8`) · **`14.4K`** (`64K NVFP4`) / **`14.6K`** (`K8V8`) · **`7.81K`** (`256K`) · **`2.85K`** (`1M`) | **`20.1K`** (`16K`) · **`19.7K`** (`64K`) · **`14.8K`** (`256K`) · **`10.5K`** (`512K`) · **`5.43K`** (`1M`) | **`14.8K`** (`16K`) · **`14.7K`** (`64K`) · **`13.9K`** (`256K K4V4`) · **`13.0K`** (`1M` Cold-KV Row-Major, **`23.2×`**!) |
| **Warm Prefix & DMA Disk KV TTFT** | **`31.04 ms`** 2-turn (`64K`) · **`45.8–52.5 ms`** MT (`1K–256K`) · **`62.2 ms`** (`512K`) · **`88.2 ms`** (`1M`) · **`121.0 ms`** (`2.09M`) · **`<80 ms` DMA NVMe** (`4.98 GB/s`) | **`22.61–23.14 ms`** 2-turn (`K8V8`) / **`24.37 ms`** (`64K NVFP4`) · **`46.4–75.5 ms`** MT (`1K–64K`) · `226.6 ms` (`256K`) · `697.1 ms` (`1M`) · **`<80 ms` DMA NVMe** | **`13.76–23.53 ms`** 2-turn (`4K–64K`) · **`55.4–79.4 ms`** MT (`1K–256K`) · **`163.7 ms`** (`512K`) · **`228.5 ms`** (`1M` O(1)) · **`<80 ms` DMA NVMe** | **`12.79–15.73 ms`** 2-turn (`1K` & `64K`) · **`57.7–69.0 ms`** MT (`1K–128K`) · **`104.7 ms`** (`256K`) · **`<80 ms` DMA NVMe** |
| **Max GPU Context, KV Parity & Vision** | **`2.09M` 2-Bit Compact KV** (`29.63 GiB`, **`13/13` PASS**) · **`1M` `K8V8` Cold-KV** (`29.41 GiB`) · Full 4/4 `--kv-mode` parity · **`Qwen-VL`** Vision | **`1M NVFP4-g16`** (**`21.81 GiB` — fits 24 GB!**, **`10/10` PASS**) · Full `--kv-mode` parity · **`Muse Vision`** | **`1M` `K8V8` Cold-KV** (`28.8–29.7 GiB`) · **`1M K4V4`** (`30.96 GiB`, **`8/8` PASS**) · Full `--kv-mode` parity · **`Pixtral`** Vision | **`1M` `DeepSelect v2` Cold-KV** (`29.13 GiB`, **`13.0K pp/s`** Row-Major) · **`256K`** VRAM (**`6/6` PASS**) · Full `--kv-mode` parity · **`Qwen-VL`** Vision |
| **Peak Concurrency (`c=2..64`, Default FP16 State)** | **`3,972.8 E2E / 4,148.1 Steady`** (`c=64`, `64/64` slots, `25.36 GiB`, `174.3 ms` TTFT) · `c=32` **`2,949.2 Steady`** · `c=16` **`2,561.8 Steady`** · `c=4` **`1,351.5`** | **`2,502.0 E2E / 2,975.6 Steady`** (`c=64` @ `64K`, `18.85 GiB`) · short-prompt peak **`6,253.2`** · `c=8 884.7` | **`2,620.7 E2E / 2,846.6 Steady`** (`c=16`, `24/64` resident slots, `29.00 GiB`) · `c=32` **`2,530.7 E2E`** (`146.2 ms` TTFT) | **`1,080.7 E2E / 1,117.8 Steady`** (`c=12`, `14/64` resident slots, `94.4 ms` TTFT) · `c=8` **`1,081.1 Steady`** · `c=24` **`1,095.8 E2E`** (`155.7 ms` TTFT) · `c=64` **`1,321.0 Steady`** |
| **Local `154`-Item Quality** | **`128/154`** Uncensored (`83.1%`, LCB `8/12`, `946 t/s`; `K4V4+Tail`: `129/154`) | **`128/154`** Stock (`83.1%`) · **`126/154`** Uncensored (`81.8%`, GPQA `33/40`) | **`135/154`** Uncensored (**`87.7%`**, LCB `11/12`, `0` cap) | **`127/154`** Stock (`82.5%`) · **`123/154`** Uncensored (`79.9%`, GPQA `30/40`, `0/68` ref, `+0.73%` PPL) |
| **Cold Boot (`0 → /health`)** | **`3.80 s`** (`7.28 s` `1M` Cold-KV) | **`1.53–2.26 s`** *(warm OS cache)* | **`5.03 s`** (`5.55 s` `s=2`) | **`5.02–5.53 s`** (`6.80 s` `1M` Cold-KV) |

> [!NOTE]
> **Precision, Uncensored Packs & Provenance:** All four flagship `.jane` packs ship **Uncensored** variants (with Stock variants preserved where applicable). `Qwen4-35B-A3B-MDD` packages co-tuned `NVFP4 + FP8` weights derived from `Qwen4-35B-A3B-Abliterated-v3` (Apache-2.0) alongside bit-exact lossless `DFloat11` Layer-1 PLE (`16.05 GiB` host RAM + `512 MiB` VRAM Zipf cache) and our unified `1K → 2.09M` on-policy `5L DMTP B=16` drafter ([`saddestmartian/Qwen4-35B-A3B-MDD`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD) & [`saddestmartian/Qwen4-35B-A3B-MDD-DMTP`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD-DMTP)). `Muse-Glimmer-1.5-30B` ([`Muse-Glimmer-1.5-30B-NVFP4-VAL`](https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL) & [`-Uncensored`](https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL-Uncensored)) uses native `NVFP4` weights with on-policy fine-tuned `Tree-DFlash2` and QAT-exact block-16 `NVFP4` global KV (`cos = 0.999999` vs FP32). `Mistral 5 Nano 95B` ([`Mistral-5-Nano-95B-EXL3-ENDER-Uncensored`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-Uncensored) `2.12 bpw` default & [`-H2-Uncensored`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-H2-Uncensored)) and `Qwen 3.8 Flash-Next 125B` ([`Qwen3.8-Flash-Next-125B-EXL3-BEAN-Uncensored`](https://huggingface.co/saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN-Uncensored) default & Stock [`-BEAN`](https://huggingface.co/saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN)) run native `EXL3` kernels with on-policy fine-tuned `Tree-DFlash2` and `SAM K=63`.

---

## Local `154`-Item Quality Ledger

End-to-end local accuracy across **`154` items** (`MMLU-Pro 42 + GPQA 40 + IFEval 60 + LiveCodeBench v6 12`) on `1× RTX 5090 32 GB`, `c=1`:

| Model & KV Configuration | MMLU-Pro (`42`) | GPQA (`40`) | IFEval (`60`) | LCB v6 (`12`) | **114-Item** | **154-Item** | Eff / Decode `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Mistral 5 Nano 95B` (`EXL3 2.12 bpw Uncensored, K8V8`, `T=0.6`)** | **`32/42`** (76.2%) | **`34/40`** (85.0%) | **`58/60`** (96.7%) | **`11/12`** (91.7%) | **`101/114` (88.6%)** | **`135/154` (87.7%)** | `417.8` / `419.3 t/s` |
| **`Qwen4-35B-A3B-MDD` (`Uncensored NVFP4 + FP8, K8V8`, `T=1.0`)** | **`35/42`** (83.3%) | **`31/40`** (77.5%) | **`54/60`** (90.0%) | **`8/12`** (66.7%) | **`97/114` (85.1%)** | **`128/154` (83.1%)** | **`946.0 t/s`** |
| **`Qwen4-35B-A3B-MDD` (`Uncensored, K4V4 + Rolling FP16 Tail`, `T=1.0`)** | **`34/42`** (81.0%) | **`31/40`** (77.5%) | **`56/60`** (93.3%) | **`8/12`** (66.7%) | **`98/114` (86.0%)** | **`129/154` (83.8%)** | `843.8` / `850.8 t/s` |
| **`Muse-Glimmer-1.5-30B` (`Stock, NVFP4-g16`, `T=0.6`)** | **`32/42`** (76.2%) | **`33/40`** (82.5%) | **`55/60`** (91.7%) | **`8/12`** (66.7%) | **`95/114` (83.3%)** | **`128/154` (83.1%)** | `355.4` / `357.9 t/s` |
| **`Muse-Glimmer-1.5-30B` (`Uncensored, NVFP4-g16`, `T=0.6`)** | **`33/42`** (78.6%) | **`33/40`** (82.5%) | **`52/60`** (86.7%) | **`8/12`** (66.7%) | **`93/114` (81.6%)** | **`126/154` (81.8%)** | `355.0` / `357.4 t/s` |
| **`Qwen 3.8 Flash-Next 125B` (`Stock, EXL3 1.66 bpw, K4V4 + Tail`, `T=0.6`)** | **`35/42`** (83.3%) | **`29/40`** (72.5%) | **`56/60`** (93.3%) | **`7/12`** (58.3%) | **`98/114` (86.0%)** | **`127/154` (82.5%)** | `288.6` / `289.8 t/s` |
| **`Qwen 3.8 Flash-Next 125B` (`Uncensored, EXL3 1.66 bpw, K4V4`, `T=1.0`)** | **`32/42`** (76.2%) | **`30/40`** (75.0%) | **`55/60`** (91.7%) | **`6/12`** (50.0%) | **`93/114` (81.6%)** | **`123/154` (79.9%)** | **`335.6 t/s`** |

> [!TIP]
> **KV & Abliteration Takeaways:** Retaining the newest tokens in a **Rolling FP16 KV Tail** preserves `Qwen4-35B-A3B-MDD` `K4V4` accuracy (`129/154`, `98/114`) at `850.8 t/s`. On `Muse-Glimmer-1.5-30B`, Oblique Ridge-LDA v2 (`NVFP4-g16`) tracks Stock within `-2/154` with exact ties on GPQA (`33/40`) and LCB v6 (`8/12`) at identical speed (`357.4 t/s`). On `Qwen 3.8 Flash-Next 125B`, our in-place Two-Stage Oblique Ridge-LDA + Lossless FP16 MoE Router abliteration leaves all `512` routed `1.66 bpw` experts 100% untouched — eliminating refusals (`16/16 → 0/16` hard, `10/32 → 0/32` held-out) at **`+0.73%`** full-vocab (`V=248,320`) clean perplexity delta, **`+1` GPQA (`30/40`)**, and full **`256K` VRAM & `1M` Cold-KV needle PASS** — while `Mistral 5 Nano 95B` leads the ledger at **`135/154` (`87.7%`, `11/12` LCB v6, `0` capped)**.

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

# 2.09M GPU-resident 2-Bit Compact KV context on 1x RTX 5090 (29.63 GiB peak, 534-684 tok/s!)
phylotic run --model-preset qwen4 --preset 2m --open-ui

# 24 GB GPU / Laptop preset (auto-configures 4-bit KV + 4096 prefill chunk + 256K ctx)
phylotic run --model-preset muse-glimmer --24gb --open-ui

# 1M QAT NVFP4-g16 KV (21.81 GiB peak, fits 24 GB!) + persistent NVMe Disk KV Cache
phylotic run --model-preset muse-glimmer --kv-mode nvfp4 --max-ctx 1048576 --kv-cache-dir ./kv-cache

# DeepSelect v2 Cold-KV: 1M context on 1x RTX 5090 32 GB (13.0K pp/s Row-Major prefill on Flash-Next!)
phylotic run --model-preset flash-next --preset 1m --cold-kv-prefetch --open-ui
phylotic run --model-preset mistral5-nano --cold-kv-prefetch --kv-mode k8v8 --cold-kv-blocks 16384 --open-ui

# Standalone VRAM StrideKV (s=2): 495.5 @ 256K K8V8 / 474.1 (540.5 max) @ 512K K4V4 on Mistral 5 Nano
phylotic run --model-preset mistral5-nano --kv-retrieve-stride 2 --open-ui

# Pluggable Multimodal Vision (.jane vision section: Muse Vision, Pixtral, or Qwen-VL)
phylotic-server --model-preset qwen4 --section vision=./vision-qwen-vl.jane --port 8099

# Universal Auto-Detecting .jane Converter (HF .safetensors BF16/FP8/NVFP4, EXL3 & Vision Encoders)
python tools/convert_auto.py --hf-dir /path/to/hf-checkpoint --out model.jane --verify
python tools/convert_auto.py --hf-dir /path/to/vlm-checkpoint --family vision --out vision.jane --verify

# Reproduce headline claims in 1 command (watch the cockpit animate live)
phylotic bench --tier quick                 # 1K T=0/T=1 decode + Warm Prefix TTFT
phylotic bench --tier 64k                   # + 64K cold prefill, decode & needle check
phylotic bench --tier full                  # Full 1K -> 64K -> 256K -> 512K -> 1M suite
phylotic bench --tier 2m                    # + 2.09M 2-Bit Compact KV context & needle verification
phylotic bench --tier quick --concurrency 8 # + c=8 continuous batching aggregate throughput check
```

---

## Live Localhost Telemetry Cockpit

Every `phylotic-server` instance serves a **zero-dependency embedded real-time dashboard** at `http://127.0.0.1:<port>/` (raw JSON at `GET /v1/telemetry`), polled concurrently on dedicated socket threads while GPU inference runs at full speed.

### v3.3 Architecture, Long-Context Scaling & Batching Showcase
<p align="center">
  <img src="docs/assets/promo/promo_01_v3_architecture.jpg" alt="Phylotic v3.3 Blackwell sm_120a Architecture Blueprint on Single RTX 5090" width="96%" />
</p>

<p align="center">
  <img src="docs/assets/promo/promo_02_v3_longctx_prefill.jpg" alt="Phylotic v3.3 Long-Context Scaling (1K to 2.09M) and Cold Prefill on Single RTX 5090" width="48%" />
  &nbsp;
  <img src="docs/assets/promo/promo_03_v3_batch_quality.jpg" alt="Phylotic v3.3 Continuous Batching (c=2..64) and Quality Ledger on Single RTX 5090" width="48%" />
</p>

- **Live Model & KV-Mode Switcher (`/v1/admin/switch-model`):** Hot-swap between cataloged models, optional pluggable vision sections, and unified 4/4 KV storage modes (`auto`, `bf16`, `fp16`, `k8v8`, `nvfp4`, `k6v4`, `k4v4`, `defect`) directly from the cockpit header with request draining, clean VRAM release, and automatic `<80 ms` IOCP/DMA `--kv-cache-dir` flush/restore (`400 MiB` NVMe→GPU in `78.39 ms` / `4.98 GB/s`, `0.0 MiB` per-switch leak).
- **One-Click Claims, Batch Burst (`4×`), Fast Benchmark & Share Perf:** Reset rolling medians without unloading weights, test single-stream depth (`1K → 256K`), warm prefix TTFT (`2×`), `Batch Burst (4×)` continuous batching aggregate throughput, run the standardized ~10–15 s Fast Benchmark, and export a branded **`1200×630` PNG performance card**.
- **Drop-In Multimodal & Agentic API Server:** Full native OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/tokenize`, `image_url` base64 data URIs, `response_format` `TVD=0` `json_schema`/`json_object` FSM, `max_tokens`/`max_completion_tokens`, and fast multi-token speculative `logprobs`/`top_logprobs` `0..20` in both streaming SSE and non-streaming modes) and Anthropic (`/v1/messages`, `image` base64 content blocks, streaming SSE + `tools`/`tool_calls`/`tool_use`/`tool_result`) compatibility with streaming tokenization overlap for Claude Code, OpenCode, Cursor, Continue, and custom harnesses.

*(High-resolution architecture & benchmark visuals live in [`docs/assets/promo/`](docs/assets/promo): [`promo_01_v3_architecture.jpg`](docs/assets/promo/promo_01_v3_architecture.jpg), [`promo_02_v3_longctx_prefill.jpg`](docs/assets/promo/promo_02_v3_longctx_prefill.jpg), and [`promo_03_v3_batch_quality.jpg`](docs/assets/promo/promo_03_v3_batch_quality.jpg).)*

---

## Deep-Dive Reference

<details>
<summary><strong>1. Architecture & Blackwell Engineering Highlights</strong></summary>

- **`.jane` Zero-Repack Container:** 256-byte aligned single-mmap binary layout (`JANEv001`) with per-tensor 64-bit FNV-1a checksums and `1.53–5.53 s` cold NVMe boot. `tools/convert_auto.py` converts Hugging Face `.safetensors` (BF16/FP8/NVFP4), EXL3 checkpoints, and vision encoders into `.jane` in 1 command.
- **Continuous Batching (`c=2..64`), Shared Dynamic KV Pool (CoW Prefix Sharing) & Batch-Isolated FP16 Recurrent State:** Dual-mode `BatchScheduler` (`0.0%` `c=1` regression, `0 MiB` idle batch VRAM, `0` leaked KV pages) with reference-counted Copy-on-Write (`CoW`) prefix page sharing across concurrent slots, dynamic batched prefill budgeting, and default-ON **batch-isolated FP16 (`__half2`, 100% FP32 in-register recurrence) recurrent state `S`** (halving recurrent state VRAM/bandwidth on Qwen4, Nano, and Flash-Next while keeping solo `c=1` 100% untouched FP32 — verified across `1K → 1M` batched needles) delivers **`4,148.1 t/s` Steady / `3,972.8 E2E`** (`Qwen4 c=64`, `64/64` slots, `25.36 GiB`, `174.3 ms` TTFT), **`2,975.6 t/s` Steady** (`Muse c=64` @ `64K`; `6,253.2` short-prompt peak), **`2,846.6 t/s` Steady** (`Nano c=16`, `24/64` resident slots, `146.2 ms` `c=32` TTFT), and **`1,117.8 t/s` Steady** (`Flash-Next c=12`, `14/64` resident slots, `1,321.0` @ `c=64`).
- **Pluggable Multimodal Vision (`--section vision=...`, `0 B` Spill Blackwell ViT):** Zero-dependency C++20 image preprocessor (`Base64`/`PPM`/`BMP`/`PNG` + Adler-32 + Windows WIC container-format allowlist & decompression-bomb guards), standalone `JANEv001` `"section":"vision"` packer (`tools/pack_vision_jane.py`), and `sm_120a` `0 B` spill ViT CUDA kernels supporting **Muse Vision**, **Pixtral**, and **Qwen-VL** (exact HF `rotate_half` 2D RoPE + variable-resolution multi-image `cu_seqlens` bidirectional attention, `0 B` idle scratch VRAM).
- **Self-Registering Modular Runner SDK:** Onboard new model architectures with `PHYLOTIC_REGISTER_RUNNER(...)`, shared `RunnerBase`/`RunnerServiceKit`/`RunnerPrefixKit` (`RadixPrefixPool` + `DiskKvCache` + `IdleVramGuard` + vision attachment), executable `reference_modular_v1` runner, reusable conformance suite (`test_runner_sdk_conformance`), and step-by-step guide in [`docs/ADDING_A_RUNNER.md`](docs/ADDING_A_RUNNER.md).
- **`<80 ms` IOCP/DMA Disk KV, Multi-Branch `RadixPrefixPool` & 4/4 `--kv-mode` Parity:** Asynchronous Windows IOCP/DMA pinned staging ring restores `400 MiB` NVMe KV to GPU in **`78.39 ms` (`4.98 GB/s`, `6.0×`)** across all 4 runners alongside `RadixPrefixPool` multi-branch prefix sharing and fail-closed 4/4 fleet KV parity (`bf16`/`fp16`/`k8v8`/`nvfp4`/`k6v4`/`k4v4`/`defect`).
- **2-Bit Compact KV (`--preset 2m --kv-mode defect`, `544 B/blk`, `2.13 BPE`):** Unlocks **`2.09M`-token GPU-resident context** on `1× RTX 5090 32 GB` (`29.63 GiB` peak VRAM, **`36,900 pp/s`** cold prefill, **`121.0 ms`** warm MT TTFT, **`533.6 mean / 683.7 max tok/s`**, needle PASS), paired with 4-bit/2-bit tree verification (`0 MiB` Tree-WY GDN).
- **2D TMA `W4A4` & Native `mxf8f6f4` Prefill + FP8 HC & GDN Warp-Spec Fusion:** Fused Blackwell `sm_120a` 2D TMA prefill (`cuTensorMapEncodeTiled`), L2-hot MoE stripes, mixed `TM=16/32/64` `mxf8f6f4` MoE prefill + auto `16K` chunking, FP8 Hyper-Connections cross-kernel fusion, and GDN Stage-2 warp specialization lift `Qwen4` Cold PP to **`68.3K pp/s`** (`64K`) / **`62.0K pp/s`** (`512K`), `Nano` to **`20.1K pp/s`** (`16K`) / **`19.7K pp/s`** (`64K`), and `Muse` to **`18.3K pp/s`** (`16K K8V8`) / **`14.6K pp/s`** (`64K K8V8`) / **`14.4K pp/s`** (`64K NVFP4`).
- **QAT-Exact Unit-Scale Block-16 `NVFP4` KV (`--kv-mode nvfp4`) + Overflow-Free `489.5 TF` FP16-TC Global NoPE:** `72 B/head` (`3,744 B/tok`), `cos = 0.999999` vs FP32, enabling **`1M`-token `10/10` needle recall in `21.81 GiB` peak VRAM** on `Muse-Glimmer-1.5-30B` (`2.85K pp/s` @ `1M`, `217.7 / 253.5 t/s` @ `1M`, fits `24 GB` GPUs!).
- **O(1) In-Place VRAM Prefix Checkpointing, `DeepSelect v2` Cold-KV (`--cold-kv-prefetch`), Row-Major `layer_prefill` & `StrideKV (s=2)` (`--kv-retrieve-stride 2`):**
  - On `Mistral 5 Nano 95B`, O(1) in-place VRAM GDP-only prefix checkpoints keep multi-turn warm TTFT at **`79.4 ms`** (`256K`), **`163.7 ms`** (`512K`), and **`228.5 ms`** (`1M`); standalone VRAM `StrideKV (s=2)` delivers **`495.5 tok/s`** (`256K K8V8`) and **`474.1 / 540.5 tok/s`** (`512K K4V4`); and `DeepSelect v2` Cold-KV unlocks **`1M` Lossless `K8V8` in `28.8–29.7 GiB` VRAM**.
  - On `Qwen 3.8 Flash-Next 125B`, `DeepSelect v2` Cold-KV (`--preset 1m --cold-kv-prefetch`) unlocks **`1M` (`1,048,576`) context on 1× 32 GB RTX 5090** in **`29.13 GiB` VRAM** (`6.80 s` boot, `293.3 / 349.5 tok/s` @ `64K`, needle PASS) — paired with Row-Major `layer_prefill` delivering **`13.0K pp/s` (`23.2×` faster!)**.
  - On `Qwen4-35B-A3B-MDD`, `DeepSelect v2` Cold-KV + `StrideKV (s=2)` unlocks **`1M` Lossless `K8V8` in `29.41 GiB` flat VRAM** (`515.3 / 688.9 t/s` @ `64K`, `160 MiB` total Hot-LRU across all 10 QSA layers, needle PASS).
- **Exact Speculation, MoE Verify Coalescing & Dynamic Depth Stack (`TVD=0`):**
  - **On-Policy Fine-Tuned `5L` Drafters:** Unified `5L DMTP` (`Qwen4`) with **`O(1)` QSA-Guided Layer-4 Attention** (`43.1–43.8 µs` dead-flat `4K → 256K`), `0 MiB` Tree-WY GDN, and `5L Tree-DFlash2` (`Muse`, `Nano`, `Flash-Next`).
  - **MoE Verify Coalescing & Tree Controls:** Default-ON MoE verify coalescing + strict `TVD=0` in-graph `dE/dC` tree pruning (`default ON` on Nano and non-greedy Flash-Next; opt-in non-`TVD=0` `--moe-topp` remains **default OFF**).
  - **Dynamic Per-Token Entropy/Routing Loop-2 Gate (`--loop-gate`):** Delivers Loop-2 refinement only on high-entropy tokens (`522.2 t/s` sampled, `2,667.9 t/s` SAM on co-tuned Qwen4).
  - **Online Bayesian Speculation Controller & `SAM K=63` Suffix Automaton:** Wired across all 4 models for **`1,060.4–2,478.3 t/s`** on canonical `4/4`-marker 2-edit refactors (up to **`4,067 t/s`** on long verbatim rewrites).
- **Lossless `vocab-block-v1` (`--vocab-block`), CUDA VMM Lazy KV & SHA-NI NVMe Disk KV (`--kv-cache-dir`):** `~31%` lossless `embed_tokens` VRAM reduction (`0`-bit diff), up to **`-7.41 GiB`** VMM idle savings, and **`2,640 MB/s`** SHA-NI verified NVMe snapshots.

</details>

<details>
<summary><strong>2. Hardware & VRAM Scaling Matrix (24 GB / 32 GB / 96 GB & Full 1K → 2.09M Depth Table)</strong></summary>

### GPU Tier Scaling

| GPU Tier | VRAM | Recommended Preset / Flags | Verified Context & Highlights | Status |
|---|---:|---|---|---|
| **RTX 5090 (`32 GB` Desktop)** | `32 GB` | `--preset 32gb`, `--preset 1m`, or `--preset 2m` | All 4 models verified: **`2.09M` `Qwen4`**, `1M` `Muse` / `Nano` / `Flash-Next` (`DeepSelect v2` Cold-KV, **`13.0K pp/s`** Row-Major), `68.3K pp/s`, `20.1K` Nano `16K`, `1,446` Qwen4 peak, **`2,478` Muse** / `2,075` Qwen4 SAM, **`4,148 t/s`** `c=64` batching | **Primary — Fully Verified** |
| **RTX 5090 (`24 GB` Laptop)** | `24 GB` | `--24gb` or `--kv-mode nvfp4` | **`Muse-Glimmer 1M` in `21.81 GiB`** (`NVFP4-g16`, `10/10` needles) · **`Qwen4 256K` in `22.99 GiB`** (`K4V4`) | **VRAM Budget Verified** |
| **RTX PRO 6000 Blackwell** | `96 GB` | `--max-ctx 1064960` (`K8V8` lossless) | Full `1M+` lossless `K8V8` across all models + optional VRAM-resident PLE | **Supported (`sm_120a`)** — same binary |
| **Blackwell GB10 (`sm_121a`)** | Unified | Portable `PRMT` NVFP4/FP8 codec path | Bit-exact `nvfp4_codec.cuh` ready | **Codec Ready** |
| **Ada (`sm_89`) / Ampere (`sm_86`)** | `12–24 GB` | Portable `PRMT` codec verified on `RTX 3080 Ti` (`sm_86`) | `0` bit mismatches across all `E2M1`/`E4M3FN` words; full `sm_86`/`sm_89` runner port on roadmap | **Codec Verified · Runner Roadmap** |

**Recommended host RAM:** `32 GB` minimum for `Qwen4-35B-A3B-MDD` (`16.05 GiB` mmap'd lossless `DFloat11` PLE, or `<128 MB` with `--ple-low-ram`); `Qwen 3.8 Flash-Next 125B` streams `ng3` PLE directly from NVMe in **`1.5 GiB` RAM**.

### `Qwen4-35B-A3B-MDD` Full `1K → 2.09M` Multi-Turn Agentic Depth Scaling (`1× RTX 5090 32 GB`, Default `TVD=0`, `c=1`)

| Context Depth | KV Mode | Cold Prefill (`pp/s`) | Warm Multi-Turn TTFT | Decode Mean / Max (`tok/s`) | Round Time | Needle | Peak VRAM |
|---:|---|---:|---:|---:|---:|:---:|---:|
| **`1K`** (`1,042`t) | `K8V8` | **`20,346`** | `47.9 ms` | **`825.3 / 1,002.1`** | `4.72 ms/r` | **PASS** | `25.84 GiB` |
| **`8K`** (`7,023`t) | `K8V8` | **`57,754`** | **`47.3 ms`** | **`851.7 / 1,194.5`** | `4.76 ms/r` | **PASS** | `25.84 GiB` |
| **`16K`** (`14,772`t) | `K8V8` | **`65,251`** | **`45.8 ms`** | **`834.0 / 953.2`** | `4.94 ms/r` | **PASS** | `25.84 GiB` |
| **`32K`** (`30,620`t) | `K8V8` | **`67,531`** | **`46.9 ms`** | **`801.5 / 942.9`** | `4.96 ms/r` | **PASS** | `25.85 GiB` |
| **`64K`** (`62,244`t) | `K8V8` | **`68,300`** | **`47.0 ms`** (`31.04 ms` 2-turn) | **`776.4 / 885.4`** | `4.81 ms/r` | **PASS** | `25.84 GiB` |
| **`128K`** (`126,064`t) | `K8V8` | **`67,571`** | `71.0 ms` | **`729.5 / 924.1`** | `4.87 ms/r` | **PASS** | `26.44 GiB` |
| **`256K`** (`254,153`t) | `K8V8` | **`65,612`** | **`52.5 ms`** | **`726.6 / 888.9`** | `4.99 ms/r` | **PASS** | `27.69 GiB` |
| **`512K`** (`492,399`t) | `K8V8` | **`61,980`** | **`62.2 ms`** | **`687.2 / 908.1`** | **`4.82 ms/r`** | **PASS** | `30.00 GiB` |
| **`1M`** (`982,807`t) | `K4V4 + Tail` | **`49,945`** | **`88.2 ms`** | **`659.7 / 802.0`** | **`5.09 ms/r`** | **PASS** | `29.17 GiB` |
| **`1M`** (`1,008,312`t) | `2-Bit Compact KV` | **`46,383`** | `99.8 ms` | **`652.8 / 856.6`** | **`5.57 ms/r`** | **PASS** | `27.52 GiB` |
| **`2.09M`** (`1,958,670`t) | **`2-Bit Compact KV`** | **`36,900`** | **`121.0 ms`** | **`533.6 / 683.7`** | **`5.75 ms/r`** | **PASS** | **`29.63 GiB`** |

*(Plus `1M K8V8 Cold-KV` (`s=2`, `29.41 GiB` flat VRAM): **`515.3 / 688.9 t/s`** @ `64K` — **`13/13` needles PASS**.)*

</details>

<details>
<summary><strong>3. Building from Source, Devloop Presets & Verification Gates</strong></summary>

Phylotic ships first-class `CMakePresets.json` Ninja + `sccache` presets with split C++20 host / CUDA kernel TUs (`cmake/runner_sources.cmake`) so single-line host edits rebuild and relink in **`3.8–7.9 s`**, and scoped runner inner-loop builds + tests complete in **`~24 s`**.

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
ctest --preset outer    # Full CTest suite including GPU smoke & parity tests
```

### Paired Benchmarking & Hard Engineering Gates
- **Paired Reproducibility (`scripts/bench_paired_v2.py`):** Stdlib Python harness enforcing file-redirected server logs, single-GPU isolation, process-tree cleanup, canonical 2-turn warm TTFT, and paired **`CTL1 → CAND → CTL2`** (`<= 0.5%` drift gate).
- **Single-Pass PTXAS & SASS Verification (`scripts/check_ptxas_gate.py`):** Fail-closed build-time enforcement across all 4 LLM runners + Vision ViT (`5/5` gates):
  - **`0 B`** register spills, stack frame, or local memory (`lmem`)
  - **`0`** `(LDG|STG|LDGSTS) [R+UR]` Blackwell SASS address-mode traps
  - Dynamic shared-memory audit within `sm_120a` limits
- **Zero-Dependency Windows Static Binary:** Built with `/MT`; `dumpbin /dependents` verified **`WS2_32.dll` + `KERNEL32.dll` ONLY** (zero `nvcuda.dll`, `ADVAPI32.dll`, or MSVC runtime DLLs).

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

# Explicit paths (Qwen4 2.09M 2-Bit Compact KV)
phylotic-server \
  --model qwen4-35b-a3b-mdd.jane \
  --ple-df11 qwen4-35b-a3b-mdd-ple-df11.bin \
  --drafter qwen4-35b-a3b-mdd-dmtp-b16.jane \
  --preset 2m --kv-mode defect --port 8099
```

### Model-Specific Notes & Hugging Face Repositories
- **`Qwen4-35B-A3B-MDD`** ([`saddestmartian/Qwen4-35B-A3B-MDD`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD) + [`-DMTP`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD-DMTP)): Unified `1K → 2.09M` default pack supporting `--preset 32gb` (`512K K8V8`), `--preset 1m` (`1M K4V4 + Rolling FP16 Tail`), **`--preset 2m`** (`2.09M` 2-Bit Compact KV in `29.63 GiB`), `--24gb` (`256K` in `22.99 GiB`), `--cold-kv-prefetch` + `--kv-retrieve-stride 2` (`1M` Lossless `K8V8` in `29.41 GiB`), **`4,148.1 t/s` Steady @ `c=64`**, `--vocab-block`, `--lsa-indexer`, and `--loop-depth 2 --loop-dir <dir> --loop-gate`. See [`huggingface/Qwen4-35B-A3B-MDD/README.md`](huggingface/Qwen4-35B-A3B-MDD/README.md).
- **`Muse-Glimmer-1.5-30B`** ([`saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL`](https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL) / [`-Uncensored`](https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL-Uncensored)): Native `NVFP4` weights (`14.60 GiB`); supports `--kv-mode bf16|k8v8|k4v4|nvfp4` (`--nvfp4-kv` fits `1M` in **`21.81 GiB`**, `10/10` needles), `17.9K` (`16K`) / `14.4K` (`64K`) / `7.81K` (`256K`) / `2.85K` (`1M`) prefill, `22.61–24.37 ms` warm TTFT, `5L Tree-DFlash2`, `SAM K=63` (**`2,478.3 t/s`**), `c=64` batching (`2,975.6` Steady @ `64K`; `6,253.2` short-prompt peak), and `--kv-cache-dir` NVMe persistence.
- **`Mistral 5 Nano 95B`** ([`saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-Uncensored`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-Uncensored) `2.12 bpw` default / [`-H2-Uncensored`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-H2-Uncensored) higher-precision H2-trunk): `EXL3 mul1` Latent-MoE with `20.1K` (`16K`) / `19.7K` (`64K`) / `14.8K` (`256K`) prefill, `640.9 / 840.7 t/s` @ `64K`, `1,532.3 t/s` `SAM K=63`, O(1) in-place `256K–1M` prefix checkpoints (`79.4–228.5 ms`), `24/64` resident slots (`c=16` `2,846.6 t/s` Steady / `2,620.7 E2E`, `c=32` `146.2 ms` TTFT), standalone VRAM `StrideKV (s=2)` (`495.5 t/s` @ `256K`, `474.1 / 540.5 t/s` @ `512K`), `512K K8V8` / `1M K4V4` (`390.8 t/s`), and `DeepSelect v2` Cold-KV (`1M` Lossless `K8V8` in `28.8–29.7 GiB`).
- **`Qwen 3.8 Flash-Next 125B`** ([`saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN-Uncensored`](https://huggingface.co/saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN-Uncensored) default / Stock [`-BEAN`](https://huggingface.co/saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN) via `--variant stock`): `EXL3 mul1 1.66 bpw` with streaming `ng3` NVMe PLE (`--ple-file`, `1.5 GiB` RAM footprint; `219.4–222.1 t/s` plain `T=1`), on-policy fine-tuned `5L Tree-DFlash2 B=8`, `SAM K=63` (`1,060.4 t/s`), `14/64` resident slots (**`c=12` `1,117.8 t/s` Steady / `1,080.7 E2E`**, `94.4 ms` TTFT; **`c=64` `1,321.0` Steady**), **`256K` VRAM-resident `K4V4 + Rolling FP16 Tail`** (`--max-ctx 262144 --kv-mode k4v4` — note: do **not** pass `--preset 1m` for `256K` VRAM-resident; `13.9K–14.8K pp/s`, `6/6` Stock + `256K` Uncensored PASS), and **`1M` (`1,048,576`) `DeepSelect v2` Cold-KV** with Row-Major `layer_prefill` (`--preset 1m --cold-kv-prefetch`: `29.13–29.24 GiB`, **`13.0K pp/s` (`23.2×` faster!)**, `1M` Uncensored PASS).

### Key CLI Flags & Overrides
- **Provider Sampling Defaults (overridable per request or CLI):** `T=0.70`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`, `frequency_penalty=0.0`, `repetition_penalty=1.0`, `max_tokens`/`max_completion_tokens=8192`.
- **KV, Vision, Runner, Batching & Speculation Controls:** `--kv-mode <bf16|fp16|k8v8|nvfp4|k6v4|k4v4|defect>` (`defect` selects 2-Bit Compact KV), `--section <name>=<path>` (e.g. `--section vision=vision.jane`, `--section runner=reference_modular_v1`), `--vision-section <path>`, `--preset <32gb|1m|2m|24gb>`, `--max-slots <1..64>`, `--defect-kv`, `--defect-kv-codebook <path>`, `--nvfp4-kv`, `--k8v8-only-kv`, `--k4v4-only-kv`, `--cold-kv`, `--cold-kv-prefetch`, `--cold-kv-blocks <N>`, `--kv-retrieve-stride <S>`, `--vocab-block`, `--lsa-indexer`, `--loop-gate`, `--ple-low-ram`, `--ple-cache-mb <MiB>`, `--kv-cache-dir <dir>`, `--kv-cache-max-gb <GB>`, `--sam` / `--no-sam`, `--sam-max-k <K>`.
- **Opt-In MoE Pruning & Diagnostic Overrides (`default OFF` — never enabled in default `TVD=0` benchmarks):**
  - `--moe-topp <float>` *(opt-in non-`TVD=0` MoE Dynamic Top-P nucleus threshold in `(0, 1]`; `default: 1.0 = OFF`)*
  - `--moe-min-rel-w <float>` *(opt-in MoE relative tail-expert weight floor in `[0, 1)`; `default: 0.0 = OFF`)*
  - `--moe-min-k <int>` *(minimum kept experts per token when MoE pruning is active; `0 = auto K/2`)*
  - `--moe-prune-min-t <int>` *(minimum batch `T` to apply MoE pruning; `default: 2`)*
- **Runtime Override Switches (`default ON` — set `=0` only to force FP32 fallback or diagnostics):**
  - Batch-isolated FP16 recurrent state (`c >= 2`, zero solo impact): `OPTC_QWEN4_BATCH_STATE_FP16=1|0`, `OPTC_NEMO_BATCH_STATE_FP16=1|0`, `OPTC_FLASH_NEXT_BATCH_STATE_FP16=1|0`
  - Strict `TVD=0` DFlash-2 tree pruning: `OPTC_DFLASH_TREE_DEDC=1|0` (`default: 1` on Nano and non-greedy Flash-Next; greedy-guarded via `OPTC_DFLASH_TREE_DEDC_GREEDY=0`)
  - CUDA VMM Lazy KV & Online Bayesian speculation: `OPTC_VMM_KV=1|0`, `OPTC_SPEC_BAYESIAN=1|0`

### Converting Models to `.jane` Format & Adding New Runners
```bash
# Universal auto-detecting converter (HF .safetensors BF16/FP8/NVFP4, EXL3 & vision encoders)
python tools/convert_auto.py --hf-dir /path/to/Qwen4-35B-A3B-hf --out my-model.jane --verify
python tools/convert_auto.py --hf-dir /path/to/vlm-checkpoint --family vision --out my-vision.jane --verify
python tools/pack_ple_df11.py --input model-fp8-mtp-ple.safetensors --output my-ple-df11.bin --optc my-model.jane
```
See **[`docs/CONVERTING_TO_JANE.md`](docs/CONVERTING_TO_JANE.md)** for complete quantization layouts (`NVFP4`, `FP8-E4M3`, `H64-INT6`, `DFloat11`), vision/drafter packing, and **[`docs/ADDING_A_RUNNER.md`](docs/ADDING_A_RUNNER.md)** for onboarding new model architectures via the Modular Runner SDK.

</details>

---

## Acknowledgements & License

- **Algorithms:** Lossless DFloat11 entropy compression for per-layer embeddings, exact Leviathan et al. (`TVD=0`) speculative rejection sampling, and Suffix Automaton (`SAM`) pattern speculation.
- **Model Checkpoints:** Model weights retain their respective upstream licenses (e.g. Apache-2.0 / Qwen / Mistral / Muse terms).
- **License:** Phylotic engine source code, kernels, CLI, and tooling are licensed under the **[Apache License, Version 2.0](LICENSE)**.
