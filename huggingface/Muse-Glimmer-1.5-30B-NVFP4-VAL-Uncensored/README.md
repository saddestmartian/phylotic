---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B-NVFP4
tags:
  - phylotic
  - jane
  - blackwell
  - sm_120a
  - nvfp4
  - dflash2
  - uncensored
  - 1m-context
---

# Muse-Glimmer-1.5-30B-NVFP4-VAL-Uncensored (`.jane` Package for Phylotic)

**`Muse-Glimmer-1.5-30B-NVFP4-VAL-Uncensored`** is an Oblique Ridge-LDA v2 abliterated variant of **`Muse-Glimmer-1.5-30B-NVFP4`** packaged as a zero-repack Blackwell (`sm_120a`) `.jane` runtime bundle for **[Phylotic](https://github.com/saddestmartian/phylotic)** — combining targeted 18-layer `attn.o_proj` orthogonalization (`L21–36, L40, L46`, `0` MLP modifications) with QAT-exact block-16 **`NVFP4-g16`** global KV (`1M` context in **`23.67 GiB`**), **2D TMA 1-term W4A4** MLP prefill, CUDA VMM lazy KV backing, and **`Tree-DFlash2`** + **`SAM K=63`** exact speculative decoding (`TVD=0`).

> **Base Model Provenance & License:** Derived from **`meta-models/Muse-Glimmer-1.5-30B-NVFP4`** (`Apache-2.0`) via Oblique Ridge-LDA v2 (`O004`) weight orthogonalization and paired with **`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`** under the **Apache License 2.0**.

## Quickstart

```bash
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
pip install -e ".[hf]"

# Pull uncensored variant + Tree-DFlash2 drafter + tokenizer
phylotic pull muse-glimmer --variant uncensored

# Launch server + live localhost cockpit at http://127.0.0.1:8099/
phylotic run --model-preset muse-glimmer --variant uncensored --open-ui

# 1M context in 23.67 GiB peak VRAM (fits 24 GB!) + persistent NVMe KV cache
phylotic-server --model-preset muse-glimmer --kv-mode nvfp4 --max-ctx 1048576 --kv-cache-dir ./kv-cache
```

## Included Files

| File | Size | Description |
|---|---:|---|
| `muse-glimmer-1.5-30b-nvfp4-uncensored.jane` | `14.597 GiB` (`15,673,296,896 B`) | Native NVFP4 Oblique Ridge-LDA v2 target weights (`JANEv001`, 18 `attn.o_proj` layers edited, `0` MLP diffs) |
| `muse-glimmer-1.5-30b-nvfp4-dflash2.jane` | `1.742 GiB` (`1,870,394,880 B`) | `Tree-DFlash2` exact speculative drafter (`TVD=0`) |
| `tokenizer.json` | `0.026 GiB` (`28,129,897 B`) | Hugging Face tokenizer |

## Verified Engine Characteristics (`1× RTX 5090 32 GB`, `sm_120a`, `c=1`)

- **Uncached Exact Speculative Decode (`TVD=0`):** **`335–534 t/s`** (`Tree-DFlash2`), **`840 t/s`** `K4V4` peak | **`1,626–2,513 t/s`** code-edit (`SAM K=63`) | **`99.7 t/s`** plain `T=1`
- **Cold Prefill (2D TMA 1-Term W4A4):** **`15.68K pp/s`** (`4K`, `+64%`) | **`12.23K pp/s`** (`64K`, `+52%`)
- **`1M` GPU-Resident Context (`--kv-mode nvfp4`):** **`3/3` Needles PASS** in **`23.67 GiB` peak VRAM** (fits `24 GB` GPUs!)
- **Warm Prefix TTFT & NVMe Disk KV:** **`18.0 ms`** (`64K` RAM) | **`49.4 ms`** (`64K` `nvfp4`) | **`473.5 ms`** NVMe `--kv-cache-dir` restore (`13.8×` vs cold, `99.97%` hit)
- **CUDA VMM Lazy KV Idle Savings (`1M` VA):** **`-7.41 GiB`** (`k8v8`) / **`-3.69 GiB`** (`nvfp4` → `20.08 GiB` idle) | **`1.53 s`** cold boot
- **Quality (`154`-item ledger, `--kv-mode nvfp4`, `128K`, `T=0.6`):** **`126/154` (`81.8%`, `-2` vs Stock)** — MMLU-Pro `33/42` (78.6%, `+1`), GPQA `33/40` (82.5%, exact tie), IFEval `52/60` (86.7%), LCB v6 `8/12` (66.7%, exact tie), `93/114` (81.6%), **`355.0` eff / `357.4 t/s` decode**
