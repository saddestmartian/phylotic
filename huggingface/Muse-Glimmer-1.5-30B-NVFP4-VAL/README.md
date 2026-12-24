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

**`Muse-Glimmer-1.5-30B-NVFP4-VAL`** is a zero-repack Blackwell (`sm_120a`) single-GPU `.jane` runtime bundle for **[Phylotic](https://github.com/saddestmartian/phylotic)** — pairing native **NVFP4** `30B` dense hybrid weights (`39 SWA / 13 Global NoPE`), QAT-exact block-16 **`NVFP4-g16`** global KV (`1M` context in **`22.57 GiB`** peak VRAM — fits `24 GB` GPUs!), **2-term 2D TMA** MLP prefill, overflow-free **`489.5 TF` FP16-TC Global NoPE**, continuous batching up to **`c=64` (`6,253 t/s`)**, CUDA VMM lazy KV backing, persistent SHA-NI NVMe prefix caching, and the companion **`Tree-DFlash2`** + **`SAM K=63`** exact speculative drafter (`TVD=0`).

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

# 1M context in 22.57 GiB peak VRAM (fits 24 GB!) + persistent NVMe KV cache
phylotic run --model-preset muse-glimmer --preset 1m --kv-cache-dir ./kv-cache --open-ui
```

## Included Files

| File | Size | Description |
|---|---:|---|
| `muse-glimmer-1.5-30b-nvfp4.jane` | `14.597 GiB` (`15,673,296,896 B`) | Native NVFP4 target weights (`JANEv001`, 256-byte aligned) |
| `muse-glimmer-1.5-30b-nvfp4-dflash2.jane` | `1.742 GiB` (`1,870,394,880 B`) | `Tree-DFlash2` exact speculative drafter (`TVD=0`) |
| `tokenizer.json` | `0.026 GiB` (`28,129,897 B`) | Hugging Face tokenizer |

## Verified Results (`1× RTX 5090 32 GB`, `sm_120a`, Phylotic v3)

- **Uncached Exact Speculative Decode (`c=1`, `TVD=0`):** **`543.1 t/s`** (`1K K8V8`, `1,332` peak) | **`475.1 t/s`** (`64K NVFP4-g16`, `14.43 ms/r`) | **`332.5 t/s`** (`256K`) | **`220.7 mean / 261.6 max t/s`** (`1M NVFP4-g16`) | **`1,626–2,513 t/s`** (`SAM K=63`) | **`99.7 t/s`** plain `T=1`
- **Cold Prefill (2-Term 2D TMA):** **`16.7K pp/s`** (`8K`) | **`13.35K pp/s`** (`64K K8V8`) | **`12.06–12.56K pp/s`** (`64K NVFP4`) | **`6.0K pp/s`** (`256K`) | **`2.06K pp/s`** (`1M`)
- **`1M` GPU-Resident Context (`--kv-mode nvfp4`):** **`9/9` Needles PASS (`1K → 1M`)** in **`22.57 GiB` peak VRAM** (fits `24 GB` GPUs!, `cos = 0.999999` vs FP32 KV ref)
- **Warm Prefix TTFT & NVMe Disk KV:** **`15.7–18.0 ms`** (`64K` 2-turn RAM) | **`77–99 ms`** (`8K–64K` multi-turn) | **`473.5 ms`** cold-restart NVMe `--kv-cache-dir` restore (`13.8×`, `99.97%` hit)
- **Continuous Batching (`c=2..64`):** `c=8` **`825.7 E2E / 890.9 Steady`** (batched spec!) | `c=64` **`6,253.2 Steady`** (short) / **`2,442.3 E2E / 2,857.0 Steady`** (`64K`, `19.60 GiB`)
- **CUDA VMM Lazy KV Idle Savings & Boot:** **`-7.41 GiB`** (`1M k8v8`) / **`-3.69 GiB`** (`1M nvfp4`) | **`1.53–1.56 s`** NVMe boot
- **Quality (`154`-item ledger, `--kv-mode nvfp4`, `128K`, `T=0.6`):** **`128/154` (`83.1%`)** — MMLU-Pro `32/42` (76.2%), GPQA `33/40` (82.5%), IFEval `55/60` (91.7%), LCB v6 `8/12` (66.7%), `95/114` (83.3%), **`355.4` eff / `357.9 t/s` decode**
