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

**`Muse-Glimmer-1.5-30B-NVFP4-VAL-Uncensored`** is an Oblique Ridge-LDA v2 abliterated variant of **`Muse-Glimmer-1.5-30B-NVFP4`** packaged as a zero-repack Blackwell (`sm_120a`) `.jane` runtime bundle for **[Phylotic](https://github.com/saddestmartian/phylotic)** — combining targeted 18-layer `attn.o_proj` orthogonalization (`L21–36, L40, L46`, `0` MLP modifications) with QAT-exact block-16 **`NVFP4-g16`** global KV (`1M` context in **`22.57 GiB`**), **2-term 2D TMA** MLP prefill, overflow-free `489.5 TF` FP16-TC Global NoPE, continuous batching up to **`c=64`**, CUDA VMM lazy KV backing, and **`Tree-DFlash2`** + **`SAM K=63`** exact speculative decoding (`TVD=0`).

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

# 1M context in 22.57 GiB peak VRAM (fits 24 GB!) + persistent NVMe KV cache
phylotic run --model-preset muse-glimmer --variant uncensored --preset 1m --kv-cache-dir ./kv-cache --open-ui
```

## Included Files

| File | Size | Description |
|---|---:|---|
| `muse-glimmer-1.5-30b-nvfp4-uncensored.jane` | `14.597 GiB` (`15,673,296,896 B`) | Native NVFP4 Oblique Ridge-LDA v2 target weights (`JANEv001`, 18 `attn.o_proj` layers edited, `0` MLP diffs) |
| `muse-glimmer-1.5-30b-nvfp4-dflash2.jane` | `1.742 GiB` (`1,870,394,880 B`) | `Tree-DFlash2` exact speculative drafter (`TVD=0`) |
| `tokenizer.json` | `0.026 GiB` (`28,129,897 B`) | Hugging Face tokenizer |

## Verified Engine Characteristics (`1× RTX 5090 32 GB`, `sm_120a`, Phylotic v3)

- **Uncached Exact Speculative Decode (`c=1`, `TVD=0`):** **`431–543 t/s`** (`1,332` peak, **`475 t/s` @ `64K NVFP4`**, **`221–262 t/s` @ `1M`**) | **`1,626–2,513 t/s`** code-edit (`SAM K=63`) | **`99.7 t/s`** plain `T=1`
- **Cold Prefill (2-Term 2D TMA):** **`16.7K pp/s`** (`8K`) | **`13.35K pp/s`** (`64K K8V8`) | **`12.1K pp/s`** (`64K NVFP4`)
- **`1M` GPU-Resident Context (`--kv-mode nvfp4`):** **`9/9` Needles PASS (`1K → 1M`)** in **`22.57 GiB` peak VRAM** (fits `24 GB` GPUs!)
- **Warm Prefix TTFT & Continuous Batching:** **`18.0 ms`** (`64K` RAM) | **`473.5 ms`** NVMe `--kv-cache-dir` restore (`13.8×`) | **`c=8 = 890.9 Steady`** | **`c=64 = 6,253.2 Steady`** (short) / **`2,857.0`** (`64K`)
- **CUDA VMM Lazy KV Idle Savings & Boot:** **`-7.41 GiB`** (`k8v8`) / **`-3.69 GiB`** (`nvfp4`) | **`1.53–1.56 s`** NVMe boot
- **Quality (`154`-item ledger, `--kv-mode nvfp4`, `128K`, `T=0.6`):** **`126/154` (`81.8%`, `-2` vs Stock)** — MMLU-Pro `33/42` (78.6%, `+1`), GPQA `33/40` (82.5%, exact tie), IFEval `52/60` (86.7%), LCB v6 `8/12` (66.7%, exact tie), `93/114` (81.6%), **`355.0` eff / `357.4 t/s` decode**
