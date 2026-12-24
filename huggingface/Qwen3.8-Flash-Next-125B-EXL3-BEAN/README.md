---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
tags:
  - phylotic
  - jane
  - blackwell
  - sm_120a
  - exl3
  - dflash2
  - moe
---

# Qwen3.8-Flash-Next-125B-EXL3-BEAN (`.jane` Package for Phylotic)

**`Qwen3.8-Flash-Next-125B-EXL3-BEAN`** is a zero-repack Blackwell (`sm_120a`) single-GPU `.jane` runtime bundle for **[Phylotic](https://github.com/saddestmartian/phylotic)** — packing `125B` `512E` MoE (`36 GDN / 12 QSA`) **EXL3 `mul1` `1.66 bpw`** weights (`25.81 GiB`), streaming NVMe **`ng3` PLE** (`1.5 GiB` host RAM footprint with opt-in RAM PLE), **`256K K4V4 + Rolling FP16 Tail`** KV management, continuous batching (`c=8` **`897.6 t/s`** Steady), Online Bayesian **`Tree-DFlash2 B=8`** speculation, and **`SAM K=63`** exact code-edit drafting (`TVD=0`).

> **License & Attribution (`Copyright (c) 2026 Qwen`):** Distributed under the **Qwen Community License 1.0** (see verbatim [`LICENSE`](LICENSE) included in this repository). Derived from **`Qwen/Qwen3.8-Flash-Next`** with EXL3 `1.66bpw_h4_ng3` quantization (`turboderp/Qwen3.8-Flash-Next-exl3`) and companion `5L` DFlash2 drafter (`incoai/Qwen3.8-Flash-Next-DFlash2`, Apache-2.0). Use is subject to Qwen Community License 1.0 terms including commercial service and MAU/revenue display clauses.

## Quickstart

```bash
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
pip install -e ".[hf]"

# Pull EXL3 1.66 bpw pack + ng3 NVMe PLE + Tree-DFlash2 drafter + tokenizer
phylotic pull flash-next

# Launch server + live localhost cockpit at http://127.0.0.1:8099/
phylotic run --model-preset flash-next --open-ui

# 256K GPU-resident context (K4V4 + Rolling FP16 Tail, 30.78 GiB VRAM, 1.5 GiB Host RAM)
phylotic run --model-preset flash-next --preset 1m --open-ui
```

## Included Files

| File | Size | Description |
|---|---:|---|
| `flash-next-125b-exl3.jane` | `25.813 GiB` (`27,716,050,944 B`) | `EXL3 mul1 1.66 bpw` `125B` MoE target weights (`JANEv001`, 256-byte aligned) |
| `flash-next-125b-ng3.ple` | `18.478 GiB` (`19,840,106,496 B`) | Direct NVMe streaming `ng3` per-layer embedding table (`1.5 GiB` host RAM footprint) |
| `flash-next-125b-dflash2.jane` | `0.575 GiB` (`617,741,056 B`) | `5L` NVFP4 `Tree-DFlash2 B=8` exact speculative drafter (`TVD=0`) |
| `tokenizer.json` | `0.012 GiB` (`12,809,320 B`) | Hugging Face tokenizer |
| `LICENSE` | `3.2 KB` | Verbatim Qwen Community License 1.0 (`Copyright (c) 2026 Qwen`) |

## Verified Results (`1× RTX 5090 32 GB`, `sm_120a`, Phylotic v3)

- **Uncached Exact Speculative Decode (`c=1`, `TVD=0`):** **`381.5 t/s`** prose · **`407–529 t/s`** code (`Tree-DFlash2 B=8`) | Agentic `1K–256K`: **`326–370` mean / `466.7` max** (`9.38–11.52 ms/r`) | **`1,873–2,047 t/s`** (`SAM K=63`) | **`209.2 t/s`** plain `T=1` (RAM PLE) / **`202.2 t/s`** (`2 GiB` NVMe PLE)
- **Cold Prefill:** **`14.0–14.1K pp/s`** (`16K`) | **`14.0–14.3K pp/s`** (`64K`) | **`13.7K pp/s`** (`128K`) | **`13.2K pp/s`** (`256K K4V4`)
- **TTFT (`100%` Multi-Turn Prefix Hits `1K → 256K`):** **`20.5 ms`** short cold (`pn=40`) | **`0.46 ms`** short warm | **`64.9 ms`** (`64K` MT) | **`70.8 ms`** (`128K` MT) | **`96.6 ms`** (`256K` MT)
- **Context, Concurrency & Boot:** **`256K` `K4V4 + Rolling FP16 Tail`** (`30.78 GiB`, **`7/7` needles PASS `1K → 256K`**, `1.5 GiB` Host RAM) | **`c=8 = 861.4 E2E / 897.6 Steady`** | **`c=64 = 881.6 E2E`** (`29.25 GiB`) | **`4.77–5.55 s`** cold boot
- **Quality (`154`-item ledger, `EXL3 1.66 bpw`, `K4V4 + Tail`, `64K`, `T=0.6`):** **`127/154` (`82.5%`)** — MMLU-Pro `35/42` (83.3%), GPQA `29/40` (72.5%), IFEval `56/60` (93.3%), LCB v6 `7/12` (58.3%), `98/114` (86.0%), **`288.6` eff / `289.8 t/s` decode**
