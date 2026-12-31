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

**`Qwen3.8-Flash-Next-125B-EXL3-BEAN`** is a zero-repack Blackwell (`sm_120a`) single-GPU `.jane` runtime bundle for **[Phylotic](https://github.com/saddestmartian/phylotic)** — packing `125B` `512E` MoE (`36 GDN / 12 QSA`) **EXL3 `mul1` `1.66 bpw`** weights (`25.81 GiB`), streaming NVMe **`ng3` PLE** (`1.5 GiB` host RAM footprint), **`256K K4V4 + Rolling FP16 Tail`** VRAM-resident context and **`1M` `DeepSelect v2` Cold-KV** with Row-Major `layer_prefill` (**`13.0K pp/s`**, `23.2×` faster), continuous batching with default-ON batch-isolated FP16 recurrent state (**`14/64` resident slots, `1,117.8 t/s` Steady @ `c=12`, `1,321.0 t/s` Steady @ `c=64`**), Online Bayesian on-policy fine-tuned **`5L Tree-DFlash2 B=8`** speculation, and **`SAM K=63`** exact code-edit drafting (`TVD=0`).

For our default **Uncensored** release (`0/68` refusals, `+0.73%` full-vocab PPL, `256K` & `1M` needles PASS), see [`saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN-Uncensored`](https://huggingface.co/saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN-Uncensored) (`phylotic pull flash-next`).

> **License & Attribution (`Copyright (c) 2026 Qwen`):** Distributed under the **Qwen Community License 1.0** (see verbatim [`LICENSE`](LICENSE) included in this repository). Derived from **`Qwen/Qwen3.8-Flash-Next`** with EXL3 `1.66bpw_h4_ng3` quantization (`turboderp/Qwen3.8-Flash-Next-exl3`) and our on-policy fine-tuned `5L` DFlash2 drafter (derived from `incoai/Qwen3.8-Flash-Next-DFlash2`, Apache-2.0). Use is subject to Qwen Community License 1.0 terms including commercial service and MAU/revenue display clauses.

## Quickstart

```bash
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
pip install -e ".[hf]"

# Pull Stock EXL3 1.66 bpw pack + ng3 NVMe PLE + fine-tuned Tree-DFlash2 drafter + tokenizer
phylotic pull flash-next --variant stock

# Launch server + live localhost cockpit at http://127.0.0.1:8099/
phylotic run --model-preset flash-next --variant stock --open-ui

# 256K GPU-resident context (K4V4 + Rolling FP16 Tail, 1.5 GiB Host RAM)
phylotic run --model-preset flash-next --variant stock --max-ctx 262144 --kv-mode k4v4 --open-ui

# 1M DeepSelect v2 Cold-KV context on 1x RTX 5090 32 GB (13.0K pp/s Row-Major prefill!)
phylotic run --model-preset flash-next --variant stock --preset 1m --cold-kv-prefetch --open-ui
```

## Included Files

| File | Size | SHA-256 / Description |
|---|---:|---|
| `flash-next-125b-exl3.jane` | `25.813 GiB` (`27,716,050,944 B`) | `EXL3 mul1 1.66 bpw` `125B` MoE target weights (`JANEv001`, 256-byte aligned) |
| `flash-next-125b-ng3.ple` | `18.478 GiB` (`19,840,106,496 B`) | Direct NVMe streaming `ng3` per-layer embedding table (`1.5 GiB` host RAM footprint) |
| `flash-next-125b-dflash2.jane` | `0.575 GiB` (`617,741,056 B`) | On-policy fine-tuned `5L` NVFP4 `Tree-DFlash2 B=8` exact drafter (`TVD=0`, `sha256: e3306286da27224459614686ce54935a4b0bca65c2cc51de8c27ccd0fe0acdc5`) |
| `tokenizer.json` | `0.012 GiB` (`12,809,320 B`) | Hugging Face tokenizer |
| `LICENSE` | `3.2 KB` | Verbatim Qwen Community License 1.0 (`Copyright (c) 2026 Qwen`) |

## Verified Results (`1× RTX 5090 32 GB`, `sm_120a`, Phylotic v3.3)

- **Uncached Exact Speculative Decode (`c=1`, `TVD=0`):** **`412.7 t/s` mean / `443.5 t/s` peak** (`Tree-DFlash2 B=8`) | Agentic `1K–256K`: **`393.9 / 472.3 t/s`** (`64K`), **`357.4 / 434.1 t/s`** (`128K`), **`339.1 / 392.1 t/s`** (`256K K4V4`), `293.3 / 349.5` (`1M` Cold-KV `64K`) | **`1,060.4 t/s`** 2-edit / up to `2,047 t/s` (`SAM K=63`) | **`219.4–222.1 t/s`** plain `T=1` (NVMe PLE)
- **Cold Prefill (`16K / 64K / 256K / 1M`):** **`14.8K pp/s`** (`16K`) | **`14.7K pp/s`** (`64K`) | **`13.9K pp/s`** (`256K K4V4`) | **`13.0K pp/s`** (`1M` Cold-KV Row-Major, **`23.2×`**!)
- **TTFT (`100%` Multi-Turn Prefix Hits `1K → 256K`):** **`12.79–15.73 ms`** (`1K` & `64K` 2-turn) | **`57.7–69.0 ms`** (`1K–128K` MT) | **`104.7 ms`** (`256K` MT)
- **Context, Concurrency (Default FP16 State) & Boot:** **`256K` VRAM** (`6/6` needles PASS) + **`1M` Cold-KV** (`29.13 GiB`, `1M` batched needle PASS) | **`14/64` resident slots**: **`c=8 = 1,081.1 Steady`**, **`c=12 = 1,080.7 E2E / 1,117.8 Steady`** (`94.4 ms` TTFT), **`c=24 = 1,095.8 E2E`** (`155.7 ms` TTFT), **`c=64 = 1,321.0 Steady`** | **`5.02–5.53 s`** cold boot
- **Quality (`154`-item ledger, `EXL3 1.66 bpw`, `K4V4 + Tail`, `64K`, `T=0.6`):** **`127/154` (`82.5%`)** — MMLU-Pro `35/42` (83.3%), GPQA `29/40` (72.5%), IFEval `56/60` (93.3%), LCB v6 `7/12` (58.3%), `98/114` (86.0%)
