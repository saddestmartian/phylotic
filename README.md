<p align="center">
  <img src="docs/assets/phylotic_hero.jpg" alt="Phylotic — Blackwell sm_120a Single-GPU CUDA Inference Engine" width="100%" />
</p>

<h1 align="center">Phylotic</h1>

<p align="center">
  <strong>Blackwell <code>sm_120a</code> Single-GPU Phylotic Web Engine · Flagship <code>Qwen4-35B-A3B-MDD</code> (<code>.jane</code> Format)</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <a href="#install-1-command"><img src="https://img.shields.io/badge/CUDA-13.0%2B_sm__120a-76b900.svg" alt="CUDA 13.0+ sm_120a" /></a>
  <a href="#verified-benchmarks"><img src="https://img.shields.io/badge/Speculative-Exact_TVD%3D0-34d399.svg" alt="Exact Speculative TVD=0" /></a>
  <a href="#live-localhost-telemetry-cockpit"><img src="https://img.shields.io/badge/Live_UI-Localhost_Cockpit-38bdf8.svg" alt="Live Localhost Cockpit" /></a>
</p>

> *Instantaneous phylotic links — **`1,058–1,213 tok/s`** uncached exact speculative decode (**`1,464` peak**, **`3,229 tok/s`** code-edit), **`63.6K tok/s`** cold prefill (`53.5K` @ `1M`), **`4.38 ms/r`** round time (`4.76 ms/r` @ `1M`), **`4.3–7.3 ms`** warm TTFT (`20.7 ms` short cold), **`1M`** GPU-resident context, and an embedded real-time localhost telemetry cockpit — all in a single zero-dependency C++20/CUDA binary for **RTX 5090 (`24 GB – 32 GB`)**.*

---

## Install (1 Command)

### Windows (PowerShell — Visual Studio 2022/18 + CUDA 13.0+)
```powershell
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
pip install -e ".[hf]"
```

### Linux (Bash — CMake 3.24+ + CUDA 13.0+)
```bash
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
bash scripts/install.sh
pip install -e ".[hf]"
```

### Pull Weights, Launch & Verify Claims Live
```bash
# 1. Pull flagship Qwen4-35B-A3B-MDD (.jane + lossless DF11 PLE + 5L DMTP B=16 drafters)
phylotic pull

# 2. Launch server + open live real-time cockpit at http://127.0.0.1:8099/
phylotic run --preset 32gb --open-ui

# 3. Reproduce our headline claims in 1 command (watch the cockpit animate live!)
phylotic bench --tier quick      # 1K T=0/T=1 decode + Warm Prefix TTFT
phylotic bench --tier 64k        # + 64K cold prefill, decode & needle check
phylotic bench --tier full       # Full 1K -> 64K -> 256K -> 512K -> 1M suite
```

Built-in presets, loop control & provider defaults:
- `--preset 32gb` — **Flagship 32 GB Desktop (`~30.0 GiB` VRAM):** `512K K8V8` (default lossless), `5L DMTP B=16` (`joint_longctx`)
- `--preset 1m` — **768K–1M Context GPU-Resident (32 GB):** `--k4v4-only-kv` (`768K–1M`, default `1,064,960` max context), `53.2–53.5K pp/s` (`19.1–19.2 s` cold), `4.76–4.99 ms/r`, `3/3` needles PASS
- `--preset 24gb` — **24 GB Laptop (`256K` GPU-Resident):** `22.99 GiB` total VRAM (`--k4v4-only-kv --prefill-chunk 4096`)
- `--loop-depth 1 | 2 | 3` — **Forward Pass / LoopAdapter Control:** `1` = standard single-pass flagship default (`1,053 tok/s`, `131/154` K8V8); `2` / `3` = optional multi-pass recurrent LoopAdapter refinement (requires `--loop-dir <adapter_dir>`)
- **Provider Default Sampling (Overridable per request or CLI):** `T=0.70`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`, `frequency_penalty=0.0`, `repetition_penalty=1.0`, `max_tokens`/`max_completion_tokens=8192` (`--temperature`, `--top-p`, `--top-k`, `--presence-penalty`, `--frequency-penalty`, `--repetition-penalty`)

---

## Live Localhost Telemetry Cockpit (1x Real-Time Capture)

Every running `phylotic-server` instance serves a **zero-dependency embedded real-time dashboard** at `http://127.0.0.1:<port>/` (with raw JSON at `GET /v1/telemetry`), polled concurrently on dedicated socket threads while GPU inference runs at full speed.

### 81.5K Cold Prefill (`54.7K pp/s`) → `1,691 tok/s` Live Decode (`1x Real-Time`, Single RTX 5090)
<p align="center">
  <img src="docs/assets/promo/phylotic_81k_rocket.gif" alt="Phylotic 1x Real-Time 81.5K Cold Prefill and 1,691 tok/s Live Decode on RTX 5090" width="94%" />
</p>

### Live Multi-Turn Agentic Coding at `70K–75K` Active Context (`910 tok/s` Burst · `99%` Prefix Cache Hits · `0` Fallbacks)
<p align="center">
  <img src="docs/assets/promo/phylotic_agentic_splitscreen.gif" alt="Phylotic driving live autonomous coding harness at 70K-75K context on RTX 5090 (workspace privacy blurred)" width="100%" />
</p>

*(More 1x real-time captures & annotated visuals in [`docs/assets/promo/`](docs/assets/promo): [`phylotic_40k_sam_burst.gif`](docs/assets/promo/phylotic_40k_sam_burst.gif) (`1,953 tok/s` live burst), [`promo_01_telemetry_blueprint.png`](docs/assets/promo/promo_01_telemetry_blueprint.png), [`promo_02_social_launch_1953.png`](docs/assets/promo/promo_02_social_launch_1953.png), and [`promo_03_agentic_split_70k.png`](docs/assets/promo/promo_03_agentic_split_70k.png).)*

- **Real-Time Speedometers & Dual Sparkline:** Full-session **Median Decode** (`tok/s`, flips to **Live Decode** while streaming) and **Median Prefill** (`pp/s`, uncached cold throughput + best warm prefix TTFT in `ms`), plotted together across recent requests.
- **Per-Round Hardware Telemetry & DMTP/SAM Ribbon:** Live `ms/r`, speculative `emit/r`, live DMTP vs. SAM vs. `T=1` round-share ribbon (`5L DMTP B=16`, `SAM K=63`, `Plain T=1`), `K8V8` / `K4V4` KV mode, loop depth (`L1`/`L2`), and live `cudaMemGetInfo` VRAM allocation.
- **One-Click Showcase Presets & Claims Verifier:** Test `Math Recurrence`, `GPQA Physics`, `Code Refactor (SAM)`, and `Needle Haystack` across `1K / 8K / 32K / 64K` target context pills with `Stream (T=0)`, `Stream (T=0.7)`, `Stream (T=1.0)`, or `Verify Warm TTFT (2x)` directly in your browser.
- **Drop-In Agentic API Server:** Full native OpenAI (`/v1/chat/completions`, supporting both `max_tokens` and `max_completion_tokens`) and Claude Code / Anthropic (`/v1/messages`) streaming SSE + tool-calling (`tools` / `tool_calls` / `tool_use` / `tool_result`) compatibility for Claude Code, OMP, OpenCode, Cursor, Continue, and custom scripts.

---

## Verified Benchmarks

All Phylotic measurements below were verified on **`1× NVIDIA RTX 5090 (32 GB, sm_120a, Windows 11, CUDA 13.2)`**, single-stream (`c=1`), **`Qwen4-35B-A3B-MDD`** (*Molecular Detachment Device* — a nod to the Enderverse M.D. Device; `19.56 GiB` NVFP4+FP8 `.jane` + `16.05 GiB` lossless DF11 FP8 PLE in RAM with `512 MiB` VRAM Zipf cache, packed from `Qwen4-35B-A3B-Abliterated-v3`), and `--loop-depth 1` (single-pass default).

> **Precision & Provenance Transparency:**
> - **Speculative Verification (`TVD=0`):** `5L DMTP B=16` and `SAM K=63` use exact Leviathan rejection sampling — mathematically **`100%` lossless (`TVD=0`) relative to the loaded `.jane` target model** (zero distribution drift from drafting).
> - **PLE Storage (`DFloat11`):** Bit-exact lossless entropy compression of the FP8 per-layer embedding table.
> - **Base Checkpoint Lineage:** **`Qwen4-35B-A3B-MDD`** packages target weights in `NVFP4+FP8` from **`Qwen4-35B-A3B-Abliterated-v3`** (Apache-2.0) together with our custom on-policy `5L DMTP B=16` drafters and `K8V8`/`K4V4` KV stack (optional 2-pass `Loop-2` recurrent refinement is supported when a compatible LoopAdapter checkpoint is passed via `--loop-dir`). Peer comparisons below share the same `Abliterated-v3` base; full standard benchmark runs (`AIME 24/25`, full `GPQA Diamond 198`, full `LiveCodeBench v6`) vs stock `Qwen4-35B-A3B` reports are next on our near-term backlog.
> - **Hugging Face Weights:** [`saddestmartian/Qwen4-35B-A3B-MDD`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD) (base `.jane` + DF11 PLE) and [`saddestmartian/Qwen4-35B-A3B-MDD-DMTP`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD-DMTP) (on-policy `5L DMTP B=16` drafters).

### 1. Head-to-Head Comparison (`1× RTX 5090 32 GB`, `c=1`)

| Metric (`c=1`, `1× RTX 5090 32 GB`) | Basalt `v0.7.2` | **Phylotic** |
|---|---:|---:|
| **Uncached Speculative Decode (`1K`, Headline)** | `508 / 601 t/s` | **`1,057.9 cold / 1,212.6 warm`** (**`1,464.4`** peak, **`4.38 ms/r`** `T=0` / `4.46 ms/r` `T=1.0`, `5L DMTP B=16`) |
| **Code-Edit / Cached Decode Peak** | `~1,100 t/s` | **`3,228.7 t/s`** (`SAM K=63`, **`2.9×`**) |
| **Plain `T=1` Decode (No Drafter)** | — | **`417.6–420.1 t/s`** (`2.40 ms/tok`) |
| **Short Cold TTFT (`<128` tok)** | — | **`20.7 ms`** (`T=1.0`) · **`27.3 ms`** (`T=0`) · **`4.3–4.5 ms`** warm |
| **Peak Cold Prefill (`64K`) / Round Time** | `36.0K t/s` (`1.82 s`) | **`63,621 t/s`** (`1.02 s`, **`1.77×`**) / **`4.75 ms/r`** |
| **`256K` Cold Prefill / Decode** | `33.4K t/s` | **`61.8K t/s`** (`4.21 s`) / **`748–918 t/s`** (`4.98 ms/r`, `K8V8`, `1/1` needle) |
| **`512K` Cold Prefill / Round Time** | `31.4K t/s` | **`58.6K t/s`** (`8.69 s`) / **`4.75 ms/r`** (`674.2 t/s`, `3/3` needles) |
| **`1M` (`1,020K`) Cold PP / Decode (`K4V4`)** | `24.2K` / `335 t/s` | **`53,165–53,504 t/s`** (`19.07–19.19 s`, **`2.21×`**) / **`655–751 t/s`** (**`4.76–4.99 ms/r`**, `3/3` needles) |
| **Warm Prefix TTFT (`1K → 1M`)** | `3.8–6.2 ms` | **`4.4 – 7.3 ms`** (`6.70 ms` @ `1M` w/ opt-in DEFECT-`K_idx` `2.0 BPE`, `-254 MiB` VRAM) |
| **Model Load Time** | — | **`~2.4 s`** warm RAM / **`4.2–4.6 s`** cold Gen4 NVMe |
| **154-Item Quality (`MMLU+GPQA+IFEval+LCB`)** | `92/114` (`80.7%`) | **`131/154 (85.1%)`** `K8V8` (`98/114`) · **`123/154 (79.9%)`** `K4V4` (`94/114`) |
| **RTX 5090 (`24 GB`) Budget (`256K` GPU-Resident)** | — | **`22.99 GiB`** total VRAM (`--k4v4-only-kv --prefill-chunk 4096`) |

### 2. Full `1K → 1M` Context Depth Scaling (`K8V8` vs `K4V4` vs `--cold-kv`)

#### `Loop-1` (`--loop-depth 1`, Flagship Speed + Quality, `0` `t1_tail` Fallbacks)

| Context Depth | KV Mode | Cold Prefill (`pp/s`) | Cold TTFT | Warm TTFT | Decode (`tok/s`) | Round Time (`ms/r`) | Needles |
|---:|---|---:|---:|---:|---:|---:|:---:|
| **Short (`<128`t)** | `K8V8` (default) | — | **`20.7–27.3 ms`** | **`4.34–4.47 ms`** | **`954–988` 6-prompt mean / `1,464.4` peak** | **`4.38–4.46 ms/r`** | — |
| **`1K`** (`1,018`t) | `K8V8` (default) | **`25,183`** | **`40.4 ms`** | **`4.44 ms`** | **`1,057.9` cold / `1,212.6` warm** | **`4.65 ms/r`** | **PASS** |
| **`32K`** (`32,116`t) | `K8V8` (default) | **`62,381`** | **`0.515 s`** | **`4.59 ms`** | **`690.0` cold / `673.1` warm** | **`4.53 ms/r`** | **PASS** |
| **`64K`** (`64,900`t) | `K8V8` (default) | **`63,621`** | **`1.020 s`** | `5.75 ms` | **`816.4` cold / `813.6` warm** | **`4.75 ms/r`** | **PASS** |
| **`128K`** (`130,575`t) | `K8V8` (default) | **`63,491`** | **`2.057 s`** | **`4.72 ms`** | **`623.2` cold / `848.1` warm** | **`4.56 ms/r`** | **PASS** |
| **`256K`** (`260,449`t) | `K8V8` (default) | **`61,833`** | **`4.212 s`** | **`5.07 ms`** | **`917.5` cold / `747.7` warm** | **`4.98 ms/r`** | **PASS** |
| **`512K`** (`509,714`t) | `K8V8` (default) | **`58,639`** | **`8.693 s`** | **`5.93 ms`** | **`674.2`** (`v1prefix`) / **`659.9`** (`joint`) | **`4.75–4.85 ms/r`** | **3 / 3 PASS** |
| **`1M`** (`1,020,229`t) | **`K4V4` (`--k4v4-only-kv`)** | **`53,165`** | **`19.190 s`** | **`7.29 ms`** | **`733.3` cold / `751.2` warm** | **`4.99 ms/r`** | **3 / 3 PASS** |
| **`1M`** (`1,020,229`t) | **`K4V4` + DEFECT `2.0 BPE`** *(opt-in)* | **`53,504`** | **`19.068 s`** | **`6.70 ms`** | **`654.7` cold / `655.5` warm** (`-254 MiB`) | **`4.76–4.89 ms/r`** | **3 / 3 PASS** |
| **`1M`** (`1,032K`) | `K8V8` Host (`--cold-kv`) | `4,075` | `253.2 s` | — | `118.1` | `22.01 ms/r` | — |

#### `Loop-2` (`--loop-depth 2 --loop-dir <adapter_dir> --k4v4-only-kv`, Optional 2-Pass Recurrent Refinement)

| Context Depth | Cold Prefill (`pp/s`) | Cold TTFT | Warm TTFT | Decode (`tok/s`, med / max) | Round Time (`ms/r`) |
|---:|---:|---:|---:|---:|---:|
| **`1K`** | `6,820` | `146 ms` | `6.51 ms` | `568.0 / 589.0` | `6.29 ms/r` |
| **`64K`** | `40,611` | `1.61 s` | `6.33 ms` | `404.4 / 411.5` | `6.49 ms/r` |
| **`256K`** | `38,851` | `6.75 s` | `6.70 ms` | `373.3 / 393.8` | `7.06 ms/r` |
| **`512K`** | `35,753` | `14.66 s` | `7.17 ms` | `321.3 / 326.1` | `7.64 ms/r` |

### 3. `K8V8` vs `K4V4` Quality & VRAM Tradeoff (`154`-Item Ledger)

Evaluated end-to-end at `T=1.0`, `top_p=0.95`, `top_k=20`, Thinking ON, `--loop-depth 1`:

| KV Cache Mode | MMLU-Pro (`42`) | GPQA (`40`) | IFEval (`60`) | LCB v6 (`12`) | **114-Item** | **154-Item** | Wall-Time | Eff `tok/s` | Max GPU Context (32 GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`--k8v8-only-kv` (Default)** | **`36/42`** (86%) | **`33/40`** (82%) | **`55/60`** (92%) | **`7/12`** (58%) | **`98/114` (86.0%)** | **`131/154` (85.1%)** | `15.9 min` | `643.0 t/s` | **`512K` (`K8V8` default lossless)** |
| **`--k4v4-only-kv` (Opt-In)** | `34/42` (81%) | `29/40` (72%) | `54/60` (90%) | `6/12` (50%) | **`94/114` (82.5%)** | **`123/154` (79.9%)** | **`14.5 min`** | **`737.7 t/s`** | **`768K – 1M` (`1,064,960`)** |

- **Transparent guidance:** Paired McNemar across all `154` shared items is `p = 0.115` (`+6 / -14`), and `K4V4`'s `94/114` still clears Basalt (`92/114`), though very long `10K–21K`-token GPQA chains show slight 4-bit KV drift (`~+0.008` KLD). Phylotic therefore keeps **`512K K8V8` (default lossless)** on 32 GB desktop cards and exposes **`--k4v4-only-kv`** cleanly as an opt-in preset for **`768K–1M`** desktop and **`24 GB`** laptop deployments.

---

## Hardware Support Matrix

Phylotic targets **NVIDIA Blackwell (`sm_120a`)** native instructions (`NVFP4` `m16n8k64` TC, `FP8-E4M3` U3 TC, `LDG.256`, INT8+FP16 FlashDecode):

| GPU Tier | VRAM | Recommended Preset | Verified / Expected Context | Status |
|---|---:|---|---|---|
| **RTX 5090 (`32 GB` Desktop)** | `32 GB` | `--preset 32gb` (`K8V8`) or `--preset 1m` (`K4V4`) | `512K` `K8V8` (default lossless) / **`768K–1M` `K4V4`** | **Primary — Fully Verified** (`63.6K pp/s`, `4.38 ms/r`, `131/154`) |
| **RTX 5090 (`24 GB` Laptop)** | `24 GB` | `--preset 24gb` (`--k4v4-only-kv --prefill-chunk 4096`) | **`256K` GPU-resident** (`22.99 GiB` total) | **VRAM Budget Verified** (`22.99 GiB` peak on `sm_120a`) |
| **RTX PRO 6000 Blackwell** | `96 GB` | `--max-ctx 1064960` (`K8V8`, full `1M` lossless) | **`1M+` `K8V8` Lossless** (+ optional VRAM-resident PLE) | **Supported (`sm_120a`)** — same binary |
| **Ada (`sm_89`) / Ampere (`sm_86`)** | `24 GB` | *Not currently supported* | — | Requires native Blackwell `sm_120a` `NVFP4`/`FP8` PTX |

**Suggested minimum system RAM:** `32 GB` (to mmap the `16.05 GiB` lossless DFloat11 PLE table alongside the `512 MiB` VRAM Zipf hot-token cache).

---

## Direct Server Binary Usage (Standalone C++/CUDA, No Python Required)

If you don't want to install the Python CLI wrapper (`phylotic`), you can launch the compiled native `phylotic-server` binary directly:

```bash
# Flagship 32 GB RTX 5090 (512K K8V8 default lossless; add --loop-depth 2 --loop-dir <dir> for optional LoopAdapter)
phylotic-server \
  --model qwen4-35b-a3b-mdd.jane \
  --ple-df11 qwen4-35b-a3b-mdd-ple-df11.bin \
  --drafter qwen4-35b-a3b-mdd-dmtp-b16-joint-longctx.jane \
  --loop-depth 1 --max-ctx 524288 --port 8099

# 768K-1M Context 100% GPU-Resident (32 GB RTX 5090, K4V4; add --defect-kidx-codebook <file.bin> for opt-in 2.0 BPE DEFECT indexer, -254 MiB VRAM & 4.76 ms/r)
phylotic-server \
  --model qwen4-35b-a3b-mdd.jane \
  --ple-df11 qwen4-35b-a3b-mdd-ple-df11.bin \
  --drafter qwen4-35b-a3b-mdd-dmtp-b16-v1prefix.jane \
  --loop-depth 1 --k4v4-only-kv --max-ctx 1064960 --port 8099

# 24 GB Laptop (256K GPU-Resident, 22.99 GiB total VRAM)
phylotic-server \
  --model qwen4-35b-a3b-mdd.jane \
  --ple-df11 qwen4-35b-a3b-mdd-ple-df11.bin \
  --drafter qwen4-35b-a3b-mdd-dmtp-b16-joint-longctx.jane \
  --loop-depth 1 --k4v4-only-kv --prefill-chunk 4096 --max-ctx 262144 --port 8099

# High-burst speculative tuning preset (4.38 ms/r, 1,058–1,213 t/s @ 1K / 1,464 peak)
OPTC_DMTP_SPEC_CONF_TAU=0.35 OPTC_DMTP_ADAPTIVE_B=0 phylotic-server ...
```

*(Tokenizer `tokenizer.json` is automatically discovered next to `--model` or in the current directory; override anytime with `--tokenizer <path>`.)*

---

## Converting Models to `.jane` Format

Want to pack your own `Qwen4-35B-A3B` fine-tune, abliteration, LoRA merge, DF11 PLE, or custom DMTP drafter into `.jane`?

```bash
# One-command CLI conversion (HF safetensors -> .jane)
phylotic convert --hf-dir /path/to/Qwen4-35B-A3B-hf --out my-model.jane

# Compress Layer-1 FP8 PLE -> lossless DFloat11 (.bin)
python tools/pack_ple_df11.py --input model-fp8-mtp-ple.safetensors --output my-ple-df11.bin --optc my-model.jane
```

See the complete step-by-step guide, quantization layouts (`NVFP4`, `FP8-E4M3`, `H64-INT6`, `DFloat11`), drafter packing, and new-architecture porting checklist in **[`docs/CONVERTING_TO_JANE.md`](docs/CONVERTING_TO_JANE.md)**.

---

## Architecture Under the Hood

- **`.jane` Zero-Repack Container (`include/optc/container.hpp`):** 256-byte aligned single-mmap binary layout (`JANEv001`, backward-compatible with `OPTCv001`) with per-tensor 64-bit FNV-1a checksums and `~2.4 s` warm / `4.2–4.6 s` cold NVMe load.
- **Blackwell `sm_120a` Custom Kernel Suite (`kernels/*.cuh`, `0B` Register Spills):**
  - `865 TOPS` zero-overflow FP8-E4M3 Prefill TC (`fp8_prefill_u3.cuh`)
  - `1,620 GB/s` 1-kernel pipelined `NVFP4` MoE + Register-Direct `SK=4` TC Router (`moe_nvfp4_bf16tc_decode.cuh`, `router_topk_sort.cuh`)
  - `1,630+ GB/s` (`99.2%` roof) persistent `BK=256 LDG.256` balanced-grid H64-INT6 LM-Head (`lm_head_int6_g32.cuh`)
  - Zero-KV-SMEM `LDG.256` `K8V8` & `K4V4` Sparse Flash Prefill/Decode + `9+7`-bit `LDG.256` `ATOMS.POPC` QSA Top-K (`2.76–3.12×` @ `1M`) + opt-in `2.0 BPE` Uniform-4b DEFECT-`K_idx` (`qsa_flash_decode.cuh`, `qsa_k4v4.cuh`, `qsa_rows_int8.cuh`, `qwen4_exact_ops.cuh`)
  - Unified 8-lane `LDG.256` GDN Spec-RO + `S1||S2` Prefill Overlap + `2.1×` Multi-CTA `170`-SM GDN Conv1D (`gdn_step_fused.cuh`, `ple_embed_conv.cuh`)
  - `864 us` CUDA-Graph `5L DMTP B=16` Drafter + `Commit||Draft` Overlap + Async Pinned Prefix Checkpoint (`20.7 ms` short cold TTFT) + `SAM K=63` Suffix Automaton (`drafter_dmtp.hpp`, `session_sam.hpp`)

---

## Near-Term Backlog & Roadmap Toward `2,000+ tok/s`

With our core 40-layer target verify pass now operating at `4.38 ms/r` (`1K`) and `4.76–4.99 ms/r` (`1M`), our active near-term backlog focuses on benchmark depth, model coverage, community governance, and pushing lossless throughput even further:

1. **Full Standard Quality Benchmarks:** Run and publish full `AIME 2024 + 2025`, full `GPQA Diamond (198)`, and full `LiveCodeBench v6` scorecards on `Qwen4-35B-A3B-MDD` (`K8V8`) directly in this README.
2. **Public Contributions & Maintainer Governance:** Define PR/issue expectations, review gates, and `CONTRIBUTING.md` guidelines for external contributors.
3. **Qwen 3.8 Flash Next Engine Port:** Bring a first-class `.jane` packer, Blackwell kernel path, and speculative drafter pipeline for **Qwen 3.8 Flash Next** into Phylotic.
4. **Moonshot Speedups & VSM Waves (`2,000+ tok/s` Uncached Target):** Next-gen `50M–200M` on-policy `MTP-T1` + `1L` Hydra/CopyHead drafters (`7.5–9.5+ emit/r`), Early-Tap Layer-20 draft overlap (`-150–250 us/r`), and continuous multi-stream batching (`c=1..64`) with a strict zero-regression invariant on `c=1`.
5. **Broader GPU Architecture Exploration:** Evaluate porting Phylotic's `.jane` / DMTP pipeline to **Ada (`RTX 40-series`, `sm_89`)** and **Ampere (`RTX 30-series`, `sm_86`)** GPUs.

---

## Acknowledgements & License

- **Base Checkpoint:** Built and validated with `Qwen4-35B-A3B-Abliterated-v3` (Apache-2.0 / Qwen license terms apply to model weights).
- **Algorithms:** Lossless DFloat11 entropy compression for per-layer embeddings and exact Leviathan et al. (`TVD=0`) speculative rejection sampling.
- **License:** Phylotic engine source code, kernels, CLI, and tooling are licensed under the **[Apache License, Version 2.0](LICENSE)**.
