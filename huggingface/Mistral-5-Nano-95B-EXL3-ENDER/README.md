---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
tags:
  - phylotic
  - jane
  - blackwell
  - sm_120a
  - exl3
  - dflash2
  - 1m-context
---

# Mistral-5-Nano-95B-EXL3-ENDER (`.jane` Package for Phylotic)

**`Mistral-5-Nano-95B-EXL3-ENDER`** is a zero-repack Blackwell (`sm_120a`) single-GPU `.jane` runtime bundle for **[Phylotic](https://github.com/saddestmartian/phylotic)** — packing `95B / A7B` `512E` Latent-MoE (`32 GDP / 8 Sparse MQA`) **EXL3 `mul1` `2.12 bpw`** weights (`25.26 GiB`, 100% VRAM-resident) alongside a `5L` NVFP4 **`Tree-DFlash2 B=8`** exact speculative drafter (`TVD=0`), **`SAM K=63`** code-edit acceleration, **O(1) in-place VRAM prefix checkpoints (`256K–1M`)**, continuous batching (**`3,036 t/s`** Steady @ `c=16`), and **`512K K8V8` / `1M K4V4`** GPU-resident context.

> **License & Attribution (`2026 - Mistral`):** Distributed under the **Mistral 5 Ecosystem Open-Weight License** (see verbatim [`LICENSE.md`](LICENSE.md) included in this repository). Derived from **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** via `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` and `Honkware/NemoChonk-Nano-95B-A7B-Uncensored-exl3-2.12bpw` (EXL3 `mul1`). Use is subject to the license terms including Model-as-a-Service and commercial revenue clauses.

## Quickstart

```bash
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
pip install -e ".[hf]"

# Pull EXL3 2.12 bpw pack + Tree-DFlash2 drafter + tokenizer
phylotic pull mistral5-nano

# Launch server + live localhost cockpit at http://127.0.0.1:8099/
phylotic run --model-preset mistral5-nano --open-ui

# 1M GPU-resident context (K4V4, 31.84 GiB VRAM, 9/9 needles PASS, 210.9 ms O(1) warm TTFT!)
phylotic run --model-preset mistral5-nano --preset 1m --open-ui
```

## Included Files

| File | Size | Description |
|---|---:|---|
| `mistral5-nano-95b-exl3.jane` | `25.259 GiB` (`27,121,318,400 B`) | `EXL3 mul1 2.12 bpw` Latent-MoE target weights (`JANEv001`, 256-byte aligned) |
| `mistral5-nano-95b-dflash2.jane` | `0.807 GiB` (`866,007,808 B`) | `5L` NVFP4 `Tree-DFlash2 B=8` exact speculative drafter (`TVD=0`) |
| `tokenizer.json` | `0.021 GiB` (`22,176,222 B`) | Hugging Face tokenizer |
| `LICENSE.md` | `3.0 KB` | Verbatim Mistral 5 Ecosystem Open-Weight License (`2026 - Mistral`) |

## Verified Results (`1× RTX 5090 32 GB`, `sm_120a`, Phylotic v3)

- **Uncached Exact Speculative Decode (`c=1`, `TVD=0`):** **`550.1 t/s`** mean, **`725.7 t/s`** peak (`Tree-DFlash2 B=8`) | Agentic `1K–512K`: **`404–539` mean / `704.9` max** (`5.31–6.28 ms/r`) | **`1M K4V4`: `383.3 mean / 493.1 max t/s`** (`7.91 ms/r`) | **`1,994–2,565 t/s`** (`SAM K=63`) | **`424.6 t/s`** plain `T=1`
- **Cold Prefill:** **`17.2K pp/s`** (`4K`) | **`15.3K pp/s`** (`8K`) | **`14.7–16.2K pp/s`** (`64K`) | **`12.1K pp/s`** (`256K`) | **`9.15K pp/s`** (`512K`) | **`5.45K pp/s`** (`1M`)
- **O(1) In-Place Warm Prefix TTFT:** **`11.1 ms`** short cold | Multi-turn warm: **`51.9–74.2 ms`** (`1K–64K`), **`101.6 ms`** (`256K`, `201×`!), **`134.3 ms`** (`512K`, `386×`!), **`210.9 ms`** (`1M`, `821×`!)
- **Context, Concurrency & Boot:** **`512K K8V8`** & **`1M K4V4`** (**`9/9` needles PASS `1K → 1M`**) | **`c=16 = 2,808.2 E2E / 3,036.3 Steady`** (`29.39 GiB` 100% VRAM) | **`4.42–5.02 s`** cold boot
- **Quality (`154`-item ledger, `EXL3 2.12 bpw`, `K8V8`, `68K`, `T=0.6`):** **`135/154` (`87.7%`, `0` capped)** — MMLU-Pro `32/42` (76.2%), GPQA `34/40` (85.0%), IFEval `58/60` (96.7%), LCB v6 `11/12` (91.7%), `101/114` (88.6%), **`417.8` eff / `419.3 t/s` decode**
