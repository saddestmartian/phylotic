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

**`Muse-Glimmer-1.5-30B-NVFP4-VAL-Uncensored`** is an Oblique Ridge-LDA v2 abliterated variant of **`Muse-Glimmer-1.5-30B-NVFP4`** packaged as a zero-repack Blackwell (`sm_120a`) `.jane` runtime bundle for **[Phylotic](https://github.com/saddestmartian/phylotic)** — combining targeted 18-layer `attn.o_proj` orthogonalization (`0` MLP changes, **100% identical speed to Stock**) with QAT-exact block-16 **`NVFP4-g16`** global KV (`1M` context in **`21.81 GiB`**), **2-term 2D TMA** MLP prefill, overflow-free `489.5 TF` FP16-TC Global NoPE, continuous batching up to **`c=64`**, CUDA VMM lazy KV backing, and our on-policy fine-tuned **`5L Tree-DFlash2`** + **`SAM K=63`** exact speculative drafter (`TVD=0`).

> **Base Model Provenance & License:** Derived from **`meta-models/Muse-Glimmer-1.5-30B-NVFP4`** (`Apache-2.0`) via Oblique Ridge-LDA v2 weight orthogonalization and paired with our on-policy fine-tuned `5L Tree-DFlash2` drafter under the **Apache License 2.0**.

## Quickstart

```bash
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
pip install -e ".[hf]"

# Pull uncensored variant + fine-tuned Tree-DFlash2 drafter + tokenizer
phylotic pull muse-glimmer --variant uncensored

# Launch server + live localhost cockpit at http://127.0.0.1:8099/
phylotic run --model-preset muse-glimmer --variant uncensored --open-ui

# 1M context in 21.81 GiB peak VRAM (fits 24 GB!) + persistent NVMe KV cache
phylotic run --model-preset muse-glimmer --variant uncensored --preset 1m --kv-cache-dir ./kv-cache --open-ui
```

## Included Files

| File | Size | SHA-256 / Description |
|---|---:|---|
| `muse-glimmer-1.5-30b-nvfp4-uncensored.jane` | `14.597 GiB` (`15,673,296,896 B`) | Native NVFP4 Oblique Ridge-LDA v2 target weights (`JANEv001`, 18 `attn.o_proj` layers edited, `0` MLP diffs) |
| `muse-glimmer-1.5-30b-nvfp4-dflash2.jane` | `1.742 GiB` (`1,870,394,880 B`) | On-policy fine-tuned `5L Tree-DFlash2` exact drafter (`TVD=0`, `sha256: 30b7db8effadc86f63036f95e5364be51794f335dabb43b3478518d529c6066f`) |
| `tokenizer.json` | `0.026 GiB` (`28,129,897 B`) | Hugging Face tokenizer |

## Verified Engine Characteristics (`1× RTX 5090 32 GB`, `sm_120a`, Phylotic v3.3)

- **Uncached Exact Speculative Decode (`c=1`, `TVD=0`):** Identical throughput to Stock (`378.4` short mean / `503.3` peak; `413.6` @ `64K K8V8`; `217.7–253.5` @ `1M NVFP4`; **`2,478.3 t/s`** `SAM K=63`)
- **Cold Prefill (`16K / 64K / 256K / 1M`):** **`17.9K pp/s`** (`16K`) | **`14.4K pp/s`** (`64K`) | **`7.81K pp/s`** (`256K`) | **`2.85K pp/s`** (`1M`)
- **`1M` GPU-Resident Context (`--kv-mode nvfp4`):** **`10/10` Needles PASS (`1K → 1M`)** in **`21.81 GiB` peak VRAM** (fits `24 GB` GPUs!)
- **Warm Prefix TTFT & Continuous Batching:** **`23.1 ms`** (`64K` RAM) | **`<80 ms`** IOCP/DMA NVMe restore | **`c=64 = 2,975.6 Steady`** (`64K`) / **`6,253.2` short peak**
- **Quality (`154`-item ledger, `--kv-mode nvfp4`, `128K`, `T=0.6`):** **`126/154` (`81.8%`, `-2` vs Stock)** — MMLU-Pro `33/42` (78.6%, `+1`), GPQA `33/40` (82.5%, exact tie), IFEval `52/60` (86.7%), LCB v6 `8/12` (66.7%, exact tie), `93/114` (81.6%)
