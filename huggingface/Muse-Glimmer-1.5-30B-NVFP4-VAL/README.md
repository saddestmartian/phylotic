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

**`Muse-Glimmer-1.5-30B-NVFP4-VAL`** is a zero-repack Blackwell (`sm_120a`) single-GPU `.jane` runtime bundle for **[Phylotic](https://github.com/saddestmartian/phylotic)** — pairing native **NVFP4** `30B` dense hybrid weights (`39 SWA / 13 Global NoPE`), QAT-exact block-16 **`NVFP4-g16`** global KV (`1M` context in **`21.81 GiB`** peak VRAM — fits `24 GB` GPUs!), **2-term 2D TMA** MLP prefill, overflow-free **`489.5 TF` FP16-TC Global NoPE**, continuous batching up to **`c=64` (`2,975.6 Steady @ 64K`, `6,253` short peak)**, CUDA VMM lazy KV backing, persistent SHA-NI NVMe prefix caching, and our on-policy fine-tuned **`5L Tree-DFlash2`** + **`SAM K=63`** exact speculative drafter (`TVD=0`).

> **Base Model Provenance & License:** Packed losslessly into `.jane` format from **`meta-models/Muse-Glimmer-1.5-30B-NVFP4`** (derived from `meta-models/Muse-Glimmer-1.5-30B`) with our on-policy fine-tuned `5L Tree-DFlash2` drafter (derived from `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`) under the **Apache License 2.0**.

## Quickstart

```bash
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
pip install -e ".[hf]"

# Pull model + fine-tuned Tree-DFlash2 drafter + tokenizer
phylotic pull muse-glimmer

# Launch server + live localhost cockpit at http://127.0.0.1:8099/
phylotic run --model-preset muse-glimmer --open-ui

# 1M context in 21.81 GiB peak VRAM (fits 24 GB!) + persistent NVMe KV cache
phylotic run --model-preset muse-glimmer --preset 1m --kv-cache-dir ./kv-cache --open-ui
```

## Included Files

| File | Size | SHA-256 / Description |
|---|---:|---|
| `muse-glimmer-1.5-30b-nvfp4.jane` | `14.597 GiB` (`15,673,296,896 B`) | Native NVFP4 target weights (`JANEv001`, 256-byte aligned) |
| `muse-glimmer-1.5-30b-nvfp4-dflash2.jane` | `1.742 GiB` (`1,870,394,880 B`) | On-policy fine-tuned `5L Tree-DFlash2` exact drafter (`TVD=0`, `sha256: 30b7db8effadc86f63036f95e5364be51794f335dabb43b3478518d529c6066f`) |
| `tokenizer.json` | `0.026 GiB` (`28,129,897 B`) | Hugging Face tokenizer |

## Verified Results (`1× RTX 5090 32 GB`, `sm_120a`, Phylotic v3.3)

- **Uncached Exact Speculative Decode (`c=1`, `TVD=0`):** **`378.4 t/s` mean / `503.3` peak** (short) | Agentic `1K–1M`: **`1,072.8 / 2,311`** (`1K K8V8`), **`413.6 t/s`** (`64K K8V8`) / **`387.3 t/s`** (`64K NVFP4`), **`360.2 t/s`** (`256K`), **`217.7 / 253.5 t/s`** (`1M NVFP4`) | **`2,478.3 t/s`** (`SAM K=63`) | **`99.1–100.5 t/s`** plain `T=1`
- **Cold Prefill (`16K / 64K / 256K / 1M`):** **`17.9K pp/s`** (`16K NVFP4`) / **`18.3K`** (`K8V8`) | **`14.4K pp/s`** (`64K NVFP4`) / **`14.6K`** (`K8V8`) | **`7.81K pp/s`** (`256K`) | **`2.85K pp/s`** (`1M`)
- **`1M` GPU-Resident Context (`--kv-mode nvfp4`):** **`10/10` Needles PASS (`1K → 1M`)** in **`21.81 GiB` peak VRAM** (fits `24 GB` GPUs!, `cos = 0.999999` vs FP32 KV ref)
- **Warm Prefix TTFT & NVMe Disk KV:** **`22.61–24.37 ms`** (`64K` 2-turn RAM) | **`<80 ms`** IOCP/DMA NVMe `--kv-cache-dir` restore (`4.98 GB/s`)
- **Continuous Batching (`c=2..64`):** `c=8` **`884.7 Steady`** | `c=64` **`2,502.0 E2E / 2,975.6 Steady`** (`64K`, `18.85 GiB`) / **`6,253.2` short-prompt peak**
- **Quality (`154`-item ledger, `--kv-mode nvfp4`, `128K`, `T=0.6`):** **`128/154` (`83.1%`)** — MMLU-Pro `32/42` (76.2%), GPQA `33/40` (82.5%), IFEval `55/60` (91.7%), LCB v6 `8/12` (66.7%), `95/114` (83.3%)
