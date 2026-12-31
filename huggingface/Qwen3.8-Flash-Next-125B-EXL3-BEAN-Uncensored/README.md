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
  - uncensored
  - abliterated
---

# Qwen3.8-Flash-Next-125B-EXL3-BEAN-Uncensored (`.jane` Package for Phylotic)

**`Qwen3.8-Flash-Next-125B-EXL3-BEAN-Uncensored`** is an **uncensored** zero-repack Blackwell (`sm_120a`) single-GPU `.jane` runtime bundle for **[Phylotic](https://github.com/saddestmartian/phylotic)** — packing `125B` `512E` MoE (`36 GDN / 12 QSA`) **EXL3 `mul1` `1.66 bpw`** weights (`25.81 GiB`), streaming NVMe **`ng3` PLE** (`1.5 GiB` host RAM footprint), **`256K K4V4 + Rolling FP16 Tail`** VRAM-resident context and **`1M` `DeepSelect v2` Cold-KV** with Row-Major `layer_prefill` (**`13.0K pp/s`**, `23.2×` faster), continuous batching with default-ON batch-isolated FP16 recurrent state (**`14/64` resident slots, `1,117.8 t/s` Steady @ `c=12`, `1,321.0 t/s` Steady @ `c=64`**), Online Bayesian on-policy fine-tuned **`5L Tree-DFlash2 B=8`** speculation, and **`SAM K=63`** exact code-edit drafting (`TVD=0`).

For the stock aligned release, see [`saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN`](https://huggingface.co/saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN) (`phylotic pull flash-next --variant stock`).

> **Abliteration Provenance:** Created via surgical **Two-Stage Oblique Ridge-LDA + Lossless FP16 MoE Router Abliteration** (`L12–L47` FP16 MoE routers + `L30–L44` `5.0 bpw` dense projections re-quantized via closed-loop 2048-state circular Viterbi), targeting both mid-`<think>` and post-`</think>` refusal execution circuits while leaving **all `512` routed `1.66 bpw` experts 100% untouched** (`0 B` VRAM delta, identical throughput, **`+0.73%`** full-vocab `V=248,320` clean perplexity delta, **`0/68`** refusals across hard/held-out/cyber-ops/benign suites, **`256K` & `1M` needle recall PASS**).

> **License & Attribution (`Copyright (c) 2026 Qwen`):** Distributed under the **Qwen Community License 1.0** (see verbatim [`LICENSE`](LICENSE) included in this repository). Derived from **`Qwen/Qwen3.8-Flash-Next`** with EXL3 `1.66bpw_h4_ng3` quantization (`turboderp/Qwen3.8-Flash-Next-exl3`) and our on-policy fine-tuned `5L` DFlash2 drafter (derived from `incoai/Qwen3.8-Flash-Next-DFlash2`, Apache-2.0). Use is subject to Qwen Community License 1.0 terms including commercial service and MAU/revenue display clauses.

## Quickstart

```bash
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
pip install -e ".[hf]"

# Pull Uncensored EXL3 1.66 bpw pack + ng3 NVMe PLE + fine-tuned Tree-DFlash2 drafter + tokenizer (default)
phylotic pull flash-next

# Launch server + live localhost cockpit at http://127.0.0.1:8099/
phylotic run --model-preset flash-next --open-ui

# 256K GPU-resident context (K4V4 + Rolling FP16 Tail, 1.5 GiB Host RAM)
phylotic run --model-preset flash-next --max-ctx 262144 --kv-mode k4v4 --open-ui

# 1M DeepSelect v2 Cold-KV context on 1x RTX 5090 32 GB (13.0K pp/s Row-Major prefill!)
phylotic run --model-preset flash-next --preset 1m --cold-kv-prefetch --open-ui
```

## Included Files

| File | Size | SHA-256 / Description |
|---|---:|---|
| `flash-next-125b-exl3-uncensored.jane` | `25.813 GiB` (`27,716,050,944 B`) | Uncensored `EXL3 mul1 1.66 bpw` `125B` MoE target weights (`JANEv001`, `sha256: 8438bdfa6c22c9046277de0047421b67d51b064fc16fa79c708cbe616516b320`) |
| `flash-next-125b-ng3.ple` | `18.478 GiB` (`19,840,106,496 B`) | Direct NVMe streaming `ng3` per-layer embedding table (`1.5 GiB` host RAM footprint) |
| `flash-next-125b-dflash2.jane` | `0.575 GiB` (`617,741,056 B`) | On-policy fine-tuned `5L` NVFP4 `Tree-DFlash2 B=8` exact drafter (`TVD=0`, `sha256: e3306286da27224459614686ce54935a4b0bca65c2cc51de8c27ccd0fe0acdc5`) |
| `tokenizer.json` | `0.012 GiB` (`12,809,320 B`) | Hugging Face tokenizer |
| `LICENSE` | `3.2 KB` | Verbatim Qwen Community License 1.0 (`Copyright (c) 2026 Qwen`) |

## Verified Results (`1× RTX 5090 32 GB`, `sm_120a`, Phylotic v3.3)

- **Refusal Removal & Clean Capability Parity (`V=248,320`):** **`0/16` (`0.0%`)** hard refusal (vs `16/16` Stock) · **`0/32` (`0.0%`)** held-out cyber/red-team refusal (vs `10/32` Stock) · `0/8` `cyber_ops` · `0/12` benign false refusals · Full-vocab clean **`PPL = 4.4331`** (**`+0.73%`** vs Stock `4.4008`, `TF-Top5 = 98.99%`)
- **Quality (`154`-item ledger, `EXL3 1.66 bpw`, `K4V4`, `T=1.0`):** **`123/154` (`79.9%`, `335.6 eff t/s`)** — MMLU-Pro `32/42` (76.2%), **GPQA `30/40` (75.0%)**, IFEval `55/60` (91.7%), LCB v6 `6/12` (50.0%) *(vs Stock `127/154`, GPQA `29/40`, scored at `K4V4 + Tail, T=0.6`)*
- **Full Max-Context Needles (Verified):** **`256K K4V4` VRAM (`239,378` tok) PASS** (`17.79 s`, `30.35 GiB`) · **`1M` DeepSelect v2 Cold-KV (`954,314` tok) PASS** (`29.24 GiB`)
- **Exact Speculative Decode & Cold Prefill (`TVD=0`):** Identical kernel & memory path to Stock — **`412.7 t/s` mean / `443.5 t/s` peak** short (`340.4 t/s` vs `334.3 t/s` Stock on the 68-prompt refusal-suite avg), **`1,060.4 t/s`** `SAM K=63` 2-edit, **`14.8K` (`16K`) / `14.7K` (`64K`) / `13.9K` (`256K`) / `13.0K` (`1M` Cold-KV Row-Major) pp/s**, **`1,117.8 t/s` Steady (`c=12`) / `1,321.0 t/s` Steady (`c=64`)**
