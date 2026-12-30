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

Phylotic is a zero-dependency C++20/CUDA inference engine engineered for single-GPU NVIDIA Blackwell (**`RTX 5090 24–32 GB`** and **`RTX PRO 6000 96 GB`**). One unified static binary (`WS2_32.dll + KERNEL32.dll` only on Windows) serves **four flagship model families** (`30B` dense hybrid through `125B` MoE) plus a **self-registering Modular Runner #5+ SDK** ([`docs/ADDING_A_RUNNER.md`](docs/ADDING_A_RUNNER.md)), with exact `TVD=0` speculative decoding powered by **Stage 3 on-policy fine-tuned `5L` drafters** (`5L DMTP`, `5L DFlash-2`) and `SAM K=63`, **`B8-0` MoE verify coalescing** (including default-ON Nano `OPTC_DFLASH_TREE_DEDC` `TVD=0` tree-pruning, plus opt-in `--moe-topp` and `OPTC_STICKY_ROUTER_TELEMETRY`), **Wave M8 `ATTN_1T` prefill** (`18.5K` / `18.4K` / `14.9K pp/s` on Muse), continuous batching up to **`c=64`** with graphed batched speculation (**`c=8` `1,111.7 t/s` Steady / `1,060.1 E2E`** on 125B Flash-Next) and batched Cold-KV, **pluggable multimodal vision** (`--section vision=...` for **Muse Vision**, **Pixtral**, and **Qwen-VL** via `0 B`-spill Blackwell ViT kernels), **`TVD=0` `json_schema` FSM** & multi-token spec `logprobs`/`top_logprobs`, **`2.09M`-token GPU-resident context** via `DEFECT` Track 2 KV (`30.24 GiB` peak) and **`22.39 GiB` `1M` via QAT `NVFP4-g16` KV** (fitting on a `24 GB` GPU), unified **4/4 cross-model `--kv-mode` parity** (`bf16`/`fp16`/`k8v8`/`nvfp4`/`k6v4`/`k4v4`/`defect`), CUDA-Graphed `DeepSelect v2` Cold-KV with shipped **Row-Major `layer_prefill` (`12.5K pp/s`, `22.4×` faster on 125B Flash-Next `1M` Cold-KV)** + `StrideKV (s=2)` (`1M` context across all four families), **`<80 ms` IOCP/DMA NVMe Disk KV** (`4.98 GB/s`) + multi-branch `RadixPrefixPool`, universal auto-detecting `.jane` conversion (`tools/convert_auto.py`), and an embedded real-time localhost telemetry cockpit.

> [!IMPORTANT]
> **Exact Speculative Guarantee (`TVD=0`):** Every Phylotic speculative path — `5L DMTP B=16`, `Tree-DFlash2`, Online Bayesian speculation control, batched speculation (`c=2..8`), and `SAM K=63` Suffix Automaton — uses exact Leviathan rejection sampling. Output distributions are mathematically **`100%` identical (`TVD=0`)** to the loaded `.jane` target model.

---

## 4-Model Flagship Benchmarks

All measurements below are **verified on `1× NVIDIA RTX 5090 (32 GB, sm_120a, Windows 11, CUDA 13.2)`** on **`main @ 6e4ace6`** using **out-of-the-box default `TVD=0` flags** (`--moe-topp` OFF; Nano `OPTC_DFLASH_TREE_DEDC` subsequently promoted default ON for an additional `+6.2%` short / `+13.7%@64K` `TVD=0` lift) with Stage 3 on-policy fine-tuned `5L` drafters and **`5/5` PTXAS/SASS gates passing** (`0 B` register spills and `0` `[R+UR]` Blackwell SASS traps across all four LLM runners + Vision ViT).

| Metric (Default `TVD=0`, `1× RTX 5090 32 GB`) | `Qwen4-35B-A3B-MDD` (`5L DMTP FT`) | `Muse-Glimmer-1.5-30B` (`5L DFlash-2 FT`) | `Mistral 5 Nano 95B` (`5L DFlash-2 FT`) | `Qwen 3.8 Flash-Next 125B` (`5L DFlash-2 FT`) |
|---|---|---|---|---|
| **Architecture & Quant** | `35B / A3B` `256E` MoE (`30 GDN / 10 QSA`), `NVFP4 + FP8 + DF11 PLE` | `30B` Dense Hybrid (`39 SWA / 13 Global NoPE`), native `NVFP4` (`14.60 GiB`) | `95B / A7B` `512E` Latent-MoE (`32 GDP / 8 Sparse MQA`), `EXL3 2.12 bpw` | `125B` `512E` MoE (`36 GDN / 12 QSA`), `EXL3 1.66 bpw` + `ng3` NVMe PLE |
| **Short Spec `c=1` (`TVD=0`)** | **`935.6 t/s` mean** (`693.2` conv / `786.7` prose / **`962.1`** code / **`1,300.4`** peak) | **`384.8 t/s` mean** (`326.6` conv / `428.3` prose / `271.2` code / **`513.0`** peak) | **`620.0 t/s` mean** (`586.7` conv / `553.9` prose / **`651.9`** code / **`687.6`** peak) | **`412.9 t/s` mean** (`357.0` conv / **`415.4`** prose / **`424.9`** code / **`454.1`** peak) |
| **Agentic Multi-Turn Spec (`1K → Max`, `TVD=0`)** | **`918.4`** (`1K`, `1,175` max) · **`1,028.5`** (`16K`, **`1,245`** max) · `699.6` (`64K`) · `673.3 / 800.2` (`512K`) · **`605.9 / 738.3`** (`1M K4V4`) · **`613.2 / 730.2`** (`1M DEFECT`) · **`577.3 / 642.4`** (`2.09M DEFECT`); `319.6` @ `1M K8V8` Cold-KV | **`847.1`** (`1K NVFP4`, **`1,541`** max) · `495.1` (`8K`) · `455.3` (`16K`) · `417.8` (`64K K8V8`) / `392.9` (`NVFP4`) · `343.9` (`256K`) · **`204.8 / 264.4`** (`1M NVFP4`) | **`545.3`** (`1K`) · **`589.0 / 777.4`** (`8K`) · **`574.3`** (`16K`) · `455.2` (`64K`) · `433.7` (`256K`) / `436.4` (`StrideKV s=2`) · **`444.4 / 529.4`** (`512K K4V4 s=2`) · **`361.8 / 432.9`** (`1M K4V4`) | **`404.5`** (`1K`) · **`383.3 / 475.7`** (`16K`) · `355.1` (`64K`) · `331.7` (`128K`) · **`333.4 / 412.7`** (`256K K4V4`) · `295.8 / 356.3` (`1M` Cold-KV `64K`) |
| **Code-Edit (`SAM K=63`, `4/4` 2-Edit / Long Copy)** | **`1,860.8 t/s`** (`4/4` 2-edit, `e/r=11.61`; up to `4,067 t/s` long verbatim copy) | **`2,358.6 t/s`** (`4/4` 2-edit, `e/r=46.45`; up to `2,513 t/s` long verbatim copy) | **`1,364.0 t/s`** (`4/4` 2-edit, `e/r=8.67`; up to `2,565 t/s` long verbatim copy) | **`1,001.5 t/s`** (`4/4` 2-edit, `e/r=13.45`; up to `2,047 t/s` long verbatim copy) |
| **Plain `T=1` / Dynamic Loop-2** | **`435.5 t/s`** (`1K`) · **`437.1 t/s`** (`64K`) · Dynamic Loop-2 **`410.1`** (`843.4` DMTP) | **`100.5 t/s`** (`1K`, breaks `100 t/s`) · **`95.7 t/s`** (`64K`) | **`450.0 t/s`** (`1K`) · **`443.3 t/s`** (`64K`) | **`222.1 t/s`** (`1K`, NVMe PLE) · **`219.4 t/s`** (`16K`) |
| **Cold Prefill (`pp/s`)** | **`66.8K`** (`64K` plain) / **`66.6K`** (`64K` spec) · **`66.0K`** (`128K`) · **`64.7K`** (`256K`) · **`61.2K`** (`512K`) · **`49.1K`** (`1M K4V4`) · **`36.6K`** (`2.09M DEFECT`) | **`18.5K`** (`8K K8V8`) / **`18.2K`** (`8K NVFP4`) · **`18.4K`** (`16K K8V8`) / **`17.6K`** (`16K NVFP4`) · **`14.9K`** (`64K K8V8`) / **`13.1K`** (`NVFP4`) · **`6.25K`** (`256K`) · **`2.09K`** (`1M`) | **`16.7K`** (`4K`) · **`16.1K`** (`8K` & `16K`) · **`15.9K`** (`64K`) · **`12.7K`** (`256K`) · **`9.69K`** (`512K`) · **`5.66K`** (`1M`) | **`14.4K`** (`16K` plain) / **`14.0K`** (`16K` spec) · **`14.1K`** (`64K`) · **`13.8K`** (`128K`) · **`13.2K`** (`256K K4V4`) · **`12.5K`** (`1M` Cold-KV `64K`, **`22.4×`** Row-Major!) |
| **Warm Prefix & DMA Disk KV TTFT** | **`35.9–37.3 ms`** 2-turn (`1K–64K`) · **`48.5–59.4 ms`** MT (`1K–256K`) · **`88.1 ms`** (`512K`) · **`94.5–99.1 ms`** (`1M`) · **`138.5 ms`** (`2.09M`) · **`<80 ms` DMA NVMe** (`4.98 GB/s`) | **`27.9–28.8 ms`** 2-turn (`1K–64K`) · **`73.8–106.4 ms`** MT (`1K–64K`) · `245.3 ms` (`256K`) · `757.6 ms` (`1M`) · **`<80 ms` DMA NVMe** (`PHYLKV02`) | **`13.8–23.6 ms`** 2-turn (`4K–64K`) · **`54.0–93.0 ms`** MT (`1K–64K`) · **`88.1 ms`** (`256K`) · **`147.0 ms`** (`512K`) · **`247.4 ms`** (`1M` O(1)) · **`<80 ms` DMA NVMe** | **`13.6–15.0 ms`** 2-turn (`1K–64K`) · **`56.3–86.3 ms`** MT (`1K–128K`) · **`84.0 ms`** (`256K`, `100%` hit) · **`<80 ms` DMA NVMe** |
| **Max GPU Context, KV Parity & Vision** | **`2.09M` `DEFECT`** (`30.24 GiB`, **`13/13` PASS**) · **`1M` `K8V8` Cold-KV** (`29.84 GiB`) · Full 4/4 `--kv-mode` parity · **`Qwen-VL`** Vision | **`1M NVFP4-g16`** (**`22.39 GiB` — fits 24 GB!**, **`10/10` PASS**) · Full `--kv-mode` parity · **`Muse Vision`** | **`1M` `K8V8` Cold-KV** (`28.8–29.7 GiB`) · **`1M K4V4`** (`31.83 GiB`, **`12/12` PASS**) · Full `--kv-mode` parity · **`Pixtral`** Vision | **`1M` `DeepSelect v2` Cold-KV** (`29.51 GiB`, **`4×`** jump, **`12.5K pp/s`** Row-Major) · **`256K`** VRAM (**`6/6` PASS**) · Full `--kv-mode` parity · **`Qwen-VL`** Vision |
| **Peak Concurrency (`c=2..64`)** | **`3,339.0 E2E / 3,476.5 Steady`** (`c=64`, `25.59 GiB`; `c=4 1,135.3 / 1,223.2`, `c=8 1,494 / 1,576`; **Batched Cold-KV `c=4 730.9 t/s`**, `0 B` extra hot VRAM) | **`2,285.7 E2E / 2,666.0 Steady`** (`c=64` @ `64K`) / **`2,762.1 Steady`** (`c=64` @ `4K`, `19.42 GiB`; short-prompt peak `6,253.2`; `c=8 772.0 / 870.8`) | **`2,449.4 E2E / 2,624.0 Steady`** (`c=16`, `29.39 GiB` 100% VRAM; `c=8 1,830.7 / 1,982.6`) | **`1,060.1 E2E / 1,111.7 Steady`** (`c=8` **Graphed Batch-Spec default ON — `+23.9%`!**) · `c=4 604.5` · `c=2 407.7` · `826.6 E2E` (`c=64`, `29.47 GiB`) |
| **Local `154`-Item Quality** | **`131/154`** `K8V8` (`85.1%`) · **`129/154`** `K4V4+Tail` (`83.8%`) | **`128/154`** Stock (`83.1%`, GPQA `33/40`) · **`126/154`** Abliterated v2 (`81.8%`) | **`135/154`** (**`87.7%`**, LCB `11/12`, `0` cap) | **`127/154`** (`82.5%`, MMLU `35/42`) |
| **Cold Boot (`0 → /health`)** | **`3.79–4.53 s`** (`7.28 s` `1M` Cold-KV) | **`2.76–3.29 s`** *(warm OS cache)* | **`5.02–5.04 s`** (`5.55 s` `s=2`) | **`5.07–6.06 s`** (`6.80 s` `1M` Cold-KV) |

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

# 2M GPU-resident DEFECT context on 1x RTX 5090 (30.24 GiB peak, 577-642 tok/s!)
phylotic run --model-preset qwen4 --preset 2m --open-ui

# 24 GB GPU / Laptop preset (auto-configures 4-bit KV + 4096 prefill chunk + 256K ctx)
phylotic run --model-preset muse-glimmer --24gb --open-ui

# 1M QAT NVFP4-g16 KV (22.39 GiB peak, fits 24 GB!) + persistent NVMe Disk KV Cache
phylotic run --model-preset muse-glimmer --kv-mode nvfp4 --max-ctx 1048576 --kv-cache-dir ./kv-cache

# DeepSelect v2 Cold-KV: 1M context on 1x RTX 5090 32 GB (12.5K pp/s Row-Major prefill on Flash-Next!)
phylotic run --model-preset flash-next --preset 1m --cold-kv-prefetch --open-ui
phylotic run --model-preset mistral5-nano --cold-kv-prefetch --kv-mode k8v8 --cold-kv-blocks 16384 --open-ui

# Standalone VRAM StrideKV (s=2): 436.4 @ 256K K8V8 / 444.4 (529.4 max) @ 512K K4V4 on Mistral 5 Nano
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

### v3 Architecture, Long-Context Scaling & Batching Showcase
<p align="center">
  <img src="docs/assets/promo/promo_01_v3_architecture.jpg" alt="Phylotic v3 Blackwell sm_120a Architecture Blueprint on Single RTX 5090" width="96%" />
</p>

<p align="center">
  <img src="docs/assets/promo/promo_02_v3_longctx_prefill.jpg" alt="Phylotic v3 Long-Context Scaling (1K to 2.09M) and Cold Prefill on Single RTX 5090" width="48%" />
  &nbsp;
  <img src="docs/assets/promo/promo_03_v3_batch_quality.jpg" alt="Phylotic v3 Continuous Batching (c=2..64) and 154-Item Quality Ledger on Single RTX 5090" width="48%" />
</p>

- **Live Model & KV-Mode Switcher (`/v1/admin/switch-model`):** Hot-swap between cataloged models, optional pluggable vision sections, and unified 4/4 KV storage modes (`auto`, `bf16`, `fp16`, `k8v8`, `nvfp4`, `k6v4`, `k4v4`, `defect`) directly from the cockpit header with request draining, clean VRAM release, and automatic `<80 ms` IOCP/DMA `--kv-cache-dir` flush/restore (`400 MiB` NVMe→GPU in `78.39 ms` / `4.98 GB/s`, `0.0 MiB` per-switch leak).
- **One-Click Claims, Batch Burst (`4×`), Fast Benchmark & Share Perf:** Reset rolling medians without unloading weights, test single-stream depth (`1K → 256K`), warm prefix TTFT (`2×`), `Batch Burst (4×)` continuous batching aggregate throughput, run the standardized ~10–15 s Fast Benchmark, and export a branded **`1200×630` PNG performance card**.
- **Drop-In Multimodal & Agentic API Server:** Full native OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/tokenize`, `image_url` base64 data URIs, `response_format` `TVD=0` `json_schema`/`json_object` FSM, `max_tokens`/`max_completion_tokens`, and fast multi-token speculative `logprobs`/`top_logprobs` `0..20` in both streaming SSE and non-streaming modes) and Anthropic (`/v1/messages`, `image` base64 content blocks, streaming SSE + `tools`/`tool_calls`/`tool_use`/`tool_result`) compatibility with `P5` streaming tokenization overlap for Claude Code, OpenCode, Cursor, Continue, and custom harnesses.

*(High-resolution v3 architecture & benchmark visuals live in [`docs/assets/promo/`](docs/assets/promo): [`promo_01_v3_architecture.jpg`](docs/assets/promo/promo_01_v3_architecture.jpg), [`promo_02_v3_longctx_prefill.jpg`](docs/assets/promo/promo_02_v3_longctx_prefill.jpg), and [`promo_03_v3_batch_quality.jpg`](docs/assets/promo/promo_03_v3_batch_quality.jpg).)*

---

## Deep-Dive Reference

<details>
<summary><strong>1. Architecture & Blackwell Engineering Highlights</strong></summary>

- **`.jane` Zero-Repack Container (`include/optc/container.hpp`):** 256-byte aligned single-mmap binary layout (`JANEv001`, backward-compatible with `OPTCv001`) with per-tensor 64-bit FNV-1a checksums and `2.76–6.06 s` cold NVMe boot.
- **Continuous Batching (`c=2..64`), Elastic VRAM Pooling, Batched Cold-KV & Graphed Batched Speculation (`c=2..8`):** Dual-mode `BatchScheduler` (`0.0%` `c=1` regression, `0 MiB` idle batch VRAM, `0` leaked KV pages) with dynamic batched prefill budgeting, Flash-Next 2-segment CUDA-Graphed batched speculation (**`c=8` `1,111.7 t/s` Steady / `1,060.1 E2E`** default ON, **`+23.9%`**!), Qwen4 Batched Cold-KV (`c=4 730.9 t/s`, `0 B` extra hot VRAM), and shared `dflash2_batch_drafter.cuh` delivers **`3,476.5 t/s` Steady** (`3,339.0 E2E`, `Qwen4 c=64`, `c=4 1,135.3 / 1,223.2`), **`2,762.1 t/s` Steady** (`Muse c=64` unique coding prompts @ `4K`; `2,666.0` @ `64K`; `6,253.2` short-prompt peak), **`2,624.0 t/s` Steady** (`2,449.4 E2E`, `Nano c=16`), and **`1,111.7 t/s` Steady** (`Flash-Next c=8` graphed spec).
- **Pluggable Multimodal Vision (`--section vision=...`, `0 B` Spill Blackwell ViT):** Zero-dependency C++20 image preprocessor (`Base64`/`PPM`/`BMP`/`PNG` + Adler-32 + Windows WIC container-format allowlist & decompression-bomb guards), standalone `JANEv001` `"section":"vision"` packer (`tools/pack_vision_jane.py`, `333/333` real HF Qwen4/Qwen3-VL keys mapped), and `sm_120a` `0 B` spill ViT CUDA kernels (`kernels/vision_vit_ops.cuh`, `ptxas_vision_spill_smem_gate` PASS) supporting **Muse Vision**, **Pixtral**, and **Qwen-VL** (exact HF `rotate_half` 2D RoPE + variable-resolution multi-image `cu_seqlens` bidirectional attention, `0 B` idle scratch VRAM).
- **Self-Registering Modular Runner #5+ SDK (`include/optc/runner_registry.hpp`, `runner_sdk.hpp`):** Onboard new model architectures with `PHYLOTIC_REGISTER_RUNNER(...)`, shared `RunnerBase`/`RunnerServiceKit`/`RunnerPrefixKit` (`RadixPrefixPool` + `DiskKvCache` + `IdleVramGuard` + vision attachment), executable `reference_modular_v1` runner, reusable E10 Conformance Suite (`test_runner_sdk_conformance`), and step-by-step guide in [`docs/ADDING_A_RUNNER.md`](docs/ADDING_A_RUNNER.md).
- **`<80 ms` IOCP/DMA Disk KV (`PHYLKV02`), Multi-Branch `RadixPrefixPool` & 4/4 `--kv-mode` Parity:** Asynchronous Windows IOCP/DMA pinned staging ring restores `400 MiB` NVMe KV to GPU in **`78.39 ms` (`4.98 GB/s`, `6.0×`)** across all 4 runners alongside `RadixPrefixPool` multi-branch prefix sharing and fail-closed 4/4 fleet KV parity (`bf16`/`fp16`/`k8v8`/`nvfp4`/`k6v4`/`k4v4`/`defect`).
- **`DEFECT` Track 2 Main QSA KV (`--preset 2m --kv-mode defect`, `544 B/blk`, `2.13 BPE`):** Unlocks **`2.09M`-token GPU-resident context** on `1× RTX 5090 32 GB` (`30.24 GiB` peak VRAM, **`36,639 pp/s`** cold prefill, **`138.5 ms`** warm MT TTFT, **`577.3 mean / 642.4 max tok/s`** @ `5.88 ms/r`, needle PASS), paired with K4V4/DEFECT tree verification (`0 MiB` Tree-WY GDN).
- **2D TMA `W4A4`, Wave M8 `ATTN_1T` & Native `mxf8f6f4` Prefill + FP8 HC & GDN Warp-Spec Fusion:** Fused Blackwell `sm_120a` 2D TMA prefill (`cuTensorMapEncodeTiled`), **Wave M8 `ATTN_1T` attention prefill**, mixed `TM=16/32/64` `mxf8f6f4` MoE prefill + auto `16K` chunking, FP8 Hyper-Connections cross-kernel fusion (`hc_a4_fused.cuh`), and GDN Stage-2 warp specialization (`gdn_stage2_ws_a5.cuh`) lift `Qwen4` Cold PP to **`66.8K pp/s`** (`64K`) / **`61.2K pp/s`** (`512K`) and `Muse` to **`18.5K pp/s`** (`8K K8V8`) / **`18.4K pp/s`** (`16K K8V8`) / **`14.9K pp/s`** (`64K K8V8`, `+11.4%`) / **`13.1K pp/s`** (`64K NVFP4`, `+8.8%`).
- **QAT-Exact Unit-Scale Block-16 `NVFP4` KV (`--kv-mode nvfp4`) + Overflow-Free `489.5 TF` FP16-TC Global NoPE:** `72 B/head` (`3,744 B/tok`), `cos = 0.999999` vs FP32, enabling **`1M`-token `10/10` needle recall in `22.39 GiB` peak VRAM (`21.56 GiB` smi)** on `Muse-Glimmer-1.5-30B` (`392.9 t/s` @ `64K NVFP4`, `204.8 / 264.4 t/s` @ `1M`, fits `24 GB` GPUs!).
- **O(1) In-Place VRAM Prefix Checkpointing, `DeepSelect v2` Cold-KV (`--cold-kv-prefetch`), Shipped Row-Major `layer_prefill` & `StrideKV (s=2)` (`--kv-retrieve-stride 2`):**
  - On `Mistral 5 Nano 95B`, O(1) in-place VRAM GDP-only prefix checkpoints keep multi-turn warm TTFT at **`88.1 ms`** (`256K`), **`147.0 ms`** (`512K`), and **`247.4 ms`** (`1M`); standalone VRAM `StrideKV (s=2)` (`--kv-retrieve-stride 2`) delivers **`436.4 tok/s`** (`256K K8V8`) and **`444.4 mean / 529.4 max tok/s`** (`512K K4V4`, `12/12` needles PASS); and `DeepSelect v2` Cold-KV (`--cold-kv-prefetch --kv-mode k8v8 --cold-kv-blocks 16384`) unlocks **`1M` Lossless `K8V8` in `28.8–29.7 GiB` VRAM** (`5.04 s` boot, off the `31.83 GiB` WDDM cliff).
  - On `Qwen 3.8 Flash-Next 125B`, `DeepSelect v2` Cold-KV (`--preset 1m --cold-kv-prefetch`) unlocks **`1M` (`1,048,576`) context on 1× 32 GB RTX 5090** (`4×` jump over `256K` VRAM-resident) in **`29.51 GiB` VRAM** (`6.80 s` boot, `295.8 / 356.3 tok/s` decode @ `64K`, needle PASS) — now paired with the **shipped Row-Major `layer_prefill` kernel delivering `12.5K pp/s` (`12,513 pp/s`, `22.4×` faster!)** alongside `13.2K–14.4K pp/s` VRAM-resident prefill.
  - On `Qwen4-35B-A3B-MDD`, `DeepSelect v2` Cold-KV + `StrideKV (s=2)` (`kernels/cold_kv_deepselect.cuh`) unlocks **`1M` Lossless `K8V8` in `29.84 GiB` flat VRAM** (`412.1 t/s` @ `64K`, `317.7 t/s` @ `256K`, `319.6 t/s` @ `974K`, needle PASS, **`160 MiB`** total Hot-LRU across all 10 QSA layers) via a 100% CUDA-Graph-capturable GPU CLOCK hot-cache over pinned UVA host RAM.
- **Exact Speculation, `B8-0` MoE Verify Coalescing & Dynamic Depth Stack (`TVD=0`):**
  - **Stage 3 On-Policy Fine-Tuned `5L` Drafters:** `5L DMTP` (`Qwen4`) with **`O(1)` QSA-Guided Layer-4 Attention** (`43.1–43.8 µs` dead-flat `4K → 256K`, **`20.20×`** faster @ `256K`), `0 MiB` Tree-WY GDN, and `5L Tree-DFlash2` (`Muse`, `Nano`, `Flash-Next`).
  - **`B8-0` MoE Verify Coalescing & Tree/Routing Controls:** Default-ON `B8-0` MoE verify coalescing accelerates exact `TVD=0` speculative verification across all MoE runners; strict `TVD=0` in-graph `dE/dC` tree pruning (`OPTC_DFLASH_TREE_DEDC`) is **default ON on Mistral 5 Nano 95B** (`8/8` `1K→1M` needles PASS, `TF-KLD = 0.000047`, `100%` `TF-Top1`) and **default ON for non-greedy Flash-Next** (greedy-guarded via `OPTC_DFLASH_TREE_DEDC_GREEDY=0`, opt-out `=0`); opt-in non-`TVD=0` Dynamic Top-P MoE routing (`--moe-topp`) and diagnostic sticky-router telemetry (`OPTC_STICKY_ROUTER_TELEMETRY=1`) remain **default OFF**.
  - **Dynamic Per-Token Entropy/Routing Loop-2 Gate (`--loop-gate`):** Delivers Loop-2 refinement at **`91%` of Loop-1 speed** (`410.1 t/s` plain, `843.4 t/s` DMTP).
  - **Online Bayesian Speculation Controller (`OPTC_SPEC_BAYESIAN=1`) & `SAM K=63` Suffix Automaton:** Wired across all 4 models for **`1,001.5–2,358.6 t/s`** on canonical `4/4`-marker 2-edit refactors (and up to **`4,067 t/s`** on long verbatim rewrites).
  - **Track B Research & Training Infrastructure:** `Hydra-EAGLE` (`Arch C`) 8×-batched LM-head kernels (`hydra_eagle_archc.cuh`), `32K` H64-INT6 + `R=512` `DynamicCopyHead` (`drafter_v3_ar.hpp`), dynamic `nvcuda.dll` CUDA 13.2 Green-Context SM partitioning (`green_context.hpp`), and Tier C Sticky-Router telemetry (`tier_c_codesign.hpp`).
- **Lossless `vocab-block-v1` (`--vocab-block`), CUDA VMM Lazy KV (`OPTC_VMM_KV=1`) & SHA-NI NVMe Disk KV (`--kv-cache-dir`):** `~31%` lossless `embed_tokens` VRAM reduction (`0`-bit diff), up to **`-7.41 GiB`** VMM idle savings, and **`2,640 MB/s`** SHA-NI verified NVMe snapshots (`473.5 ms` `64K` cold-restart restore).

</details>

<details>
<summary><strong>2. Hardware & VRAM Scaling Matrix (24 GB / 32 GB / 96 GB & Full 1K → 2.09M Depth Table)</strong></summary>

### GPU Tier Scaling

| GPU Tier | VRAM | Recommended Preset / Flags | Verified Context & Highlights | Status |
|---|---:|---|---|---|
| **RTX 5090 (`32 GB` Desktop)** | `32 GB` | `--preset 32gb`, `--preset 1m`, or `--preset 2m` | All 4 models verified on `main @ 6e4ace6`: **`2.09M` `Qwen4`**, `1M` `Muse` / `Nano` / `Flash-Next` (`DeepSelect v2` Cold-KV, **`12.5K pp/s`** Row-Major) (`66.8K pp/s`, `1,300.4` short peak / `1,245` @ `16K`, `1,860.8` 2-edit SAM / `4,067` long copy, `c=64` batching) | **Primary — Fully Verified** |
| **RTX 5090 (`24 GB` Laptop)** | `24 GB` | `--24gb` or `--kv-mode nvfp4` | **`Muse-Glimmer 1M` in `22.39 GiB`** (`21.56 GiB` smi, `NVFP4-g16`, `10/10` needles) · **`Qwen4 256K` in `22.99 GiB`** (`K4V4`) | **VRAM Budget Verified** |
| **RTX PRO 6000 Blackwell** | `96 GB` | `--max-ctx 1064960` (`K8V8` lossless) | Full `1M+` lossless `K8V8` across all models + optional VRAM-resident PLE | **Supported (`sm_120a`)** — same binary |
| **Blackwell GB10 (`sm_121a`)** | Unified | Portable `PRMT` NVFP4/FP8 codec path | Bit-exact `nvfp4_codec.cuh` ready | **Codec Ready** |
| **Ada (`sm_89`) / Ampere (`sm_86`)** | `12–24 GB` | Portable `PRMT` codec verified on `RTX 3080 Ti` (`sm_86`) | `0` bit mismatches across all `E2M1`/`E4M3FN` words; full `sm_86`/`sm_89` runner port on roadmap | **Codec Verified · Runner Roadmap** |

**Recommended host RAM:** `32 GB` minimum for `Qwen4-35B-A3B-MDD` (`16.05 GiB` mmap'd lossless `DFloat11` PLE, or `<128 MB` with `--ple-low-ram`); `Qwen 3.8 Flash-Next 125B` streams `ng3` PLE directly from NVMe in **`1.5 GiB` RAM**.

### `Qwen4-35B-A3B-MDD` Full `1K → 2.09M` Multi-Turn Agentic Depth Scaling (`1× RTX 5090 32 GB`, Default `TVD=0`, `main @ 6e4ace6`, `c=1`)

| Context Depth | KV Mode | Cold Prefill (`pp/s`) | Cold TTFT | Warm Multi-Turn TTFT | Decode Mean / Max (`tok/s`) | Round Time | Needle | Peak VRAM (`tel / smi`) |
|---:|---|---:|---:|---:|---:|---:|:---:|---:|
| **`1K`** (`1,042`t) | `K8V8` | `18,582` | `78.3 ms` | `53.0 ms` | **`918.4 / 1,175.1`** | `4.61 ms/r` | **PASS** | `26.32 / 25.49 GiB` |
| **`8K`** (`7,023`t) | `K8V8` | `47,691` | `172.4 ms` | **`48.5 ms`** | `725.4 / 775.7` | `5.08 ms/r` | **PASS** | `26.32 / 25.49 GiB` |
| **`16K`** (`14,772`t) | `K8V8` | `55,695` | `267.9 ms` | **`49.3 ms`** | **`1,028.5 / 1,245.0`** | `5.17 ms/r` | **PASS** | `26.32 / 25.49 GiB` |
| **`32K`** (`30,620`t) | `K8V8` | `62,434` | `493.5 ms` | **`48.5 ms`** | `749.6 / 911.5` | `4.81 ms/r` | **PASS** | `26.32 / 25.49 GiB` |
| **`64K`** (`62,244`t) | `K8V8` | **`65,584`** (`66.8K` plain) | `953.0 ms` | **`50.2 ms`** (`35.9 ms` 2-turn) | `699.6 / 826.7` | `4.83 ms/r` | **PASS** | `26.32 / 25.49 GiB` |
| **`128K`** (`126,064`t) | `K8V8` | **`65,971`** | `1.918 s` | `70.6 ms` | `692.9 / 824.9` | `4.97 ms/r` | **PASS** | `26.92 / 26.09 GiB` |
| **`256K`** (`255,102`t) | `K8V8` | **`64,669`** | `3.954 s` | **`59.4 ms`** | `653.1 / 767.0` | **`4.89 ms/r`** | **PASS** | `28.33 / 27.76 GiB` |
| **`512K`** (`494,346`t) | `K8V8` | **`61,174`** | `8.113 s` | **`88.1 ms`** | `673.3 / 800.2` | **`4.91 ms/r`** | **PASS** | `30.50 / 30.08 GiB` |
| **`1M`** (`996,142`t) | `K4V4 + Tail` | **`49,081`** | `20.343 s` | **`99.1 ms`** | **`605.9 / 738.3`** | **`5.19 ms/r`** | **PASS** | `29.75 / 29.29 GiB` |
| **`1M`** (`1,017,181`t) | `DEFECT` | **`45,916`** | `22.177 s` | **`94.5 ms`** | **`613.2 / 730.2`** | **`5.51 ms/r`** | **PASS** | `27.83 / 27.28 GiB` |
| **`2.09M`** (`1,976,718`t) | **`DEFECT`** | **`36,639`** | `53.997 s` | **`138.5 ms`** | **`577.3 / 642.4`** | **`5.88 ms/r`** | **PASS** | **`30.24 / 29.71 GiB`** |

*(Plus `1M K8V8 Cold-KV` (`s=2`, `29.84 / 29.01 GiB` flat VRAM): `412.1 / 462.2 t/s` @ `64K`, `317.7 / 408.1 t/s` @ `256K`, and `319.6 t/s` @ `974K` — `13/13` needles PASS.)*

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
- **`Qwen4-35B-A3B-MDD`** ([`saddestmartian/Qwen4-35B-A3B-MDD`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD) + [`-DMTP`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD-DMTP)): Supports `--preset 32gb` (`512K K8V8`), `--preset 1m` (`1M K4V4 + Rolling FP16 Tail`), **`--preset 2m`** (`2.09M DEFECT` in `30.24 GiB`), `--24gb` (`256K` in `22.99 GiB`), `--cold-kv-prefetch` + `--kv-retrieve-stride 2` (`DeepSelect v2` Cold-KV: **`1M` Lossless `K8V8`** in `29.84 GiB` flat VRAM — `412.1 t/s` @ `64K`, `317.7 t/s` @ `256K`, `319.6 t/s` @ `974K`, `160 MiB` total Hot-LRU across all 10 QSA layers, needle PASS), `--vocab-block`, `--lsa-indexer`, and `--loop-depth 2 --loop-dir <dir> --loop-gate`. See [`huggingface/Qwen4-35B-A3B-MDD/README.md`](huggingface/Qwen4-35B-A3B-MDD/README.md).
- **`Muse-Glimmer-1.5-30B`** ([`saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL`](https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL) / [`-Uncensored`](https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL-Uncensored)): Native `NVFP4` weights (`14.60 GiB`); supports `--kv-mode bf16|k8v8|k4v4|nvfp4` (`--nvfp4-kv` fits `1M` in **`22.39 GiB`**, `10/10` needles), 2-term `2D TMA` + **Wave M8 `ATTN_1T` prefill** (`18.5K` @ `8K` / `18.4K` @ `16K` / `14.9K` @ `64K K8V8`), overflow-free `489.5 TF` FP16-TC global NoPE, `5L Tree-DFlash2`, `SAM K=63`, `c=64` batching (`2,762.1` unique coding @ `4K` / `2,666.0` @ `64K`; `6,253.2` short-prompt peak), and `--kv-cache-dir` NVMe persistence.
- **`Mistral 5 Nano 95B`** ([`saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER) / [`-Uncensored`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-Uncensored)): `EXL3 mul1 2.12 bpw` Latent-MoE (`default`) and H2-trunk (`uncensored` / `h2-uncensored`) with `5L Tree-DFlash2 B=8`, `SAM K=63`, O(1) in-place `256K–1M` prefix checkpoints (`88.1–247.4 ms`), `c=16` `2,624.0 t/s` Steady (`2,449.4 E2E`) concurrency, standalone VRAM `StrideKV (s=2)` (`--kv-retrieve-stride 2`: `436.4 tok/s` @ `256K K8V8`, **`444.4 / 529.4 tok/s`** @ `512K K4V4`, `12/12` needles PASS), `512K K8V8` / `1M K4V4`, and `DeepSelect v2` Cold-KV (`--cold-kv-prefetch --kv-mode k8v8 --cold-kv-blocks 16384`: **`1M` Lossless `K8V8` in `28.8–29.7 GiB` VRAM**, `5.04 s` boot).
- **`Qwen 3.8 Flash-Next 125B`** ([`saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN`](https://huggingface.co/saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN)): `EXL3 mul1 1.66 bpw` with streaming `ng3` NVMe PLE (`--ple-file`, `1.5 GiB` RAM footprint; `222.1 t/s` plain `T=1`), `5L Tree-DFlash2 B=8`, `SAM K=63`, **`c=8` `1,111.7 t/s` Steady (`1,060.1 E2E`)** graphed batch-spec concurrency, **`256K` VRAM-resident `K4V4 + Rolling FP16 Tail`** (`13.2K–14.4K pp/s` prefill, `6/6` needles), and **`1M` (`1,048,576`) `DeepSelect v2` Cold-KV** with **shipped Row-Major `layer_prefill`** (`--preset 1m --cold-kv-prefetch`: `29.51 GiB` VRAM, `6.80 s` boot, **`12.5K pp/s` (`22.4×` faster!)** cold prefill & `295.8 / 356.3 tok/s` decode @ `64K`, needle PASS).

### Key CLI Flags & Sampling Defaults
- **Provider Sampling Defaults (overridable per request or CLI):** `T=0.70`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`, `frequency_penalty=0.0`, `repetition_penalty=1.0`, `max_tokens`/`max_completion_tokens=8192`.
- **KV, Vision, Runner, Batching & Speculation Controls:** `--kv-mode <bf16|fp16|k8v8|nvfp4|k6v4|k4v4|defect>`, `--section <name>=<path>` (e.g. `--section vision=vision.jane`, `--section runner=reference_modular_v1`), `--vision-section <path>`, `--preset <32gb|1m|2m|24gb>`, `--max-slots <1..64>`, `--defect-kv`, `--defect-kv-codebook <path>`, `--nvfp4-kv`, `--k8v8-only-kv`, `--k4v4-only-kv`, `--cold-kv`, `--cold-kv-prefetch`, `--cold-kv-blocks <N>`, `--kv-retrieve-stride <S>`, `--vocab-block`, `--lsa-indexer`, `--loop-gate`, `--ple-low-ram`, `--ple-cache-mb <MiB>`, `--kv-cache-dir <dir>`, `--kv-cache-max-gb <GB>`, `--sam` / `--no-sam`, `--sam-max-k <K>`, `OPTC_VMM_KV=1|0`, `OPTC_SPEC_BAYESIAN=1|0`.
- **Opt-In MoE Pruning, Tree Pruning & Diagnostic Telemetry (`default OFF` — never enabled in default `TVD=0` benchmarks):**
  - `--moe-topp <float>` *(opt-in non-`TVD=0` MoE Dynamic Top-P nucleus threshold in `(0, 1]`; `default: 1.0 = OFF`; env `OPTC_MOE_TOPP`)*
  - `--moe-min-rel-w <float>` *(opt-in MoE relative tail-expert weight floor in `[0, 1)`; `default: 0.0 = OFF`; env `OPTC_MOE_MIN_REL_W`)*
  - `--moe-min-k <int>` *(minimum kept experts per token when MoE pruning is active; `0 = auto K/2`; env `OPTC_MOE_MIN_K`)*
  - `--moe-prune-min-t <int>` *(minimum batch `T` to apply MoE pruning; `default: 2`; env `OPTC_MOE_PRUNE_MIN_T`)*
  - `OPTC_DFLASH_TREE_DEDC=1|0` *(strict `TVD=0` in-graph `dE/dC` DFlash-2 tree pruning; `default: 1 = ON` on Nano and non-greedy Flash-Next — greedy-guarded via `OPTC_DFLASH_TREE_DEDC_GREEDY=0`, opt-out `=0`)*
  - `OPTC_STICKY_ROUTER_TELEMETRY=1|0` *(diagnostic live expert-sprawl & sticky-router telemetry; `default: 0 = OFF`)*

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
