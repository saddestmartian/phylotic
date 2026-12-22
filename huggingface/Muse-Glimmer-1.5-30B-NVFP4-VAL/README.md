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
  - 1m-context
---

# Muse-Glimmer-1.5-30B-NVFP4-VAL (`.jane` Package for Phylotic)

**`Muse-Glimmer-1.5-30B-NVFP4-VAL`** is a zero-repack Blackwell (`sm_120a`) single-GPU `.jane` runtime bundle for **[Phylotic](https://github.com/saddestmartian/phylotic)** — pairing native **NVFP4** `30B` dense hybrid weights (`39 SWA / 13 Global NoPE`), QAT-exact block-16 **`NVFP4-g16`** global KV (`1M` context in **`23.67 GiB`** peak VRAM — fits `24 GB` GPUs!), **2D TMA 1-term W4A4** MLP prefill, CUDA VMM lazy KV backing, persistent SHA-NI NVMe prefix caching, and the companion **`Tree-DFlash2`** + **`SAM K=63`** exact speculative drafter (`TVD=0`).

> **Base Model Provenance & License:** Packed losslessly into `.jane` format from **`meta-models/Muse-Glimmer-1.5-30B-NVFP4`** (derived from `meta-models/Muse-Glimmer-1.5-30B`) with the companion **`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`** drafter under the **Apache License 2.0**.

## Quickstart

```bash
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
pip install -e ".[hf]"

# Pull model + Tree-DFlash2 drafter + tokenizer
phylotic pull muse-glimmer

# Launch server + live localhost cockpit at http://127.0.0.1:8099/
phylotic run --model-preset muse-glimmer --open-ui

# 1M context in 23.67 GiB peak VRAM (fits 24 GB!) + persistent NVMe KV cache
phylotic-server --model-preset muse-glimmer --kv-mode nvfp4 --max-ctx 1048576 --kv-cache-dir ./kv-cache
```

## Included Files

| File | Size | Description |
|---|---:|---|
| `muse-glimmer-1.5-30b-nvfp4.jane` | `14.597 GiB` (`15,673,296,896 B`) | Native NVFP4 target weights (`JANEv001`, 256-byte aligned) |
| `muse-glimmer-1.5-30b-nvfp4-dflash2.jane` | `1.742 GiB` (`1,870,394,880 B`) | `Tree-DFlash2` exact speculative drafter (`TVD=0`) |
| `tokenizer.json` | `0.026 GiB` (`28,129,897 B`) | Hugging Face tokenizer |

## Verified Results (`1× RTX 5090 32 GB`, `sm_120a`, `c=1`)

- **Uncached Exact Speculative Decode (`TVD=0`):** **`335–451 t/s`** (`K8V8`, `Tree-DFlash2`), **`840 t/s`** peak (`K4V4`) | **`1,626–2,513 t/s`** code-edit (`SAM K=63`) | **`99.7 t/s`** plain `T=1`
- **Cold Prefill (2D TMA 1-Term W4A4):** **`15.68K pp/s`** (`4K`, `+64%`) | **`12.23K pp/s`** (`64K`, `+52%`)
- **`1M` GPU-Resident Context (`--kv-mode nvfp4`):** **`3/3` Needles PASS** (`10/50/90%`) at **`204.06 t/s`** in **`23.67 GiB` peak VRAM** (`cos = 0.999999` vs FP32 KV ref)
- **Warm Prefix TTFT & NVMe Disk KV:** **`18.0 ms`** (`64K` RAM) | **`49.4 ms`** (`64K` `nvfp4`) | **`473.5 ms`** cold-restart NVMe `--kv-cache-dir` restore (`13.8×` vs cold, `99.97%` hit)
- **CUDA VMM Lazy KV Idle Savings (`1M` VA):** **`-7.41 GiB`** (`k8v8`) / **`-3.69 GiB`** (`nvfp4` → `20.08 GiB` idle) | **`1.53 s`** cold boot
- **Quality (`154`-item ledger, `--kv-mode nvfp4`, `128K`, `T=0.6`):** **`128/154` (`83.1%`)** — MMLU-Pro `32/42` (76.2%), GPQA `33/40` (82.5%), IFEval `55/60` (91.7%), LCB v6 `8/12` (66.7%), `95/114` (83.3%), **`355.4` eff / `357.9 t/s` decode**
