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
  - uncensored
  - 1m-context
---

# Mistral-5-Nano-95B-EXL3-ENDER-Uncensored (`.jane` Package for Phylotic)

**`Mistral-5-Nano-95B-EXL3-ENDER-Uncensored`** is the default `2.12 bpw` zero-repack Blackwell (`sm_120a`) single-GPU `.jane` runtime bundle for **[Phylotic](https://github.com/saddestmartian/phylotic)** — packing `95B / A7B` `512E` Latent-MoE (`32 GDP / 8 Sparse MQA`) **EXL3 `mul1` `2.12 bpw`** weights (`25.26 GiB`, 100% VRAM-resident) alongside our on-policy fine-tuned `5L` NVFP4 **`Tree-DFlash2 B=8`** exact speculative drafter (`TVD=0`), **`SAM K=63`** code-edit acceleration, **O(1) in-place VRAM prefix checkpoints (`256K–1M`)**, continuous batching with default-ON batch-isolated FP16 recurrent state (**`24/64` resident slots, `2,846.6 t/s` Steady @ `c=16`, `146.2 ms` TTFT @ `c=32`**), and **`512K K8V8` / `1M K4V4`** GPU-resident context.

> **License & Attribution (`2026 - Mistral`):** Distributed under the **Mistral 5 Ecosystem Open-Weight License** (see verbatim [`LICENSE.md`](LICENSE.md) included in this repository). Derived from **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** via `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` and `Honkware/NemoChonk-Nano-95B-A7B-Uncensored-exl3-2.12bpw` (EXL3 `mul1`). Use is subject to the license terms including Model-as-a-Service and commercial revenue clauses.

## Quickstart

```bash
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
pip install -e ".[hf]"

# Pull default EXL3 2.12 bpw uncensored pack + fine-tuned Tree-DFlash2 drafter + tokenizer
phylotic pull mistral5-nano

# Launch server + live localhost cockpit at http://127.0.0.1:8099/
phylotic run --model-preset mistral5-nano --open-ui

# 1M GPU-resident context (K4V4, 30.96 GiB VRAM, 8/8 needles PASS, 228.5 ms O(1) warm TTFT!)
phylotic run --model-preset mistral5-nano --preset 1m --open-ui
```

## Included Files

| File | Size | SHA-256 / Description |
|---|---:|---|
| `mistral5-nano-95b-exl3.jane` | `25.259 GiB` (`27,121,318,400 B`) | `EXL3 mul1 2.12 bpw` Latent-MoE uncensored target weights (`JANEv001`, 256-byte aligned) |
| `mistral5-nano-95b-dflash2.jane` | `0.807 GiB` (`866,007,808 B`) | On-policy fine-tuned `5L` NVFP4 `Tree-DFlash2 B=8` exact drafter (`TVD=0`, `sha256: 09402d49f8800b4e0cd16d7890e8bd7eb7f01496dd274b48514f428f9d61eca5`) |
| `tokenizer.json` | `0.021 GiB` (`22,176,222 B`) | Hugging Face tokenizer |
| `LICENSE.md` | `3.0 KB` | Verbatim Mistral 5 Ecosystem Open-Weight License (`2026 - Mistral`) |

## Verified Results (`1× RTX 5090 32 GB`, `sm_120a`, Phylotic v3.3)

- **Uncached Exact Speculative Decode (`c=1`, `TVD=0`):** **`667.0 t/s` mean / `745.1 t/s` peak** (`Tree-DFlash2 B=8`) | Agentic `1K–1M`: **`640.9 / 840.7 t/s`** (`64K K8V8`), **`495.5 t/s`** (`256K StrideKV s=2`), **`474.1 / 540.5 t/s`** (`512K K4V4 s=2`), **`390.8 / 417.8 t/s`** (`1M K4V4`) | **`1,532.3 t/s`** 2-edit / up to `2,565 t/s` (`SAM K=63`) | **`444.6–450.0 t/s`** plain `T=1`
- **Cold Prefill (`16K / 64K / 256K / 512K / 1M`):** **`20.1K pp/s`** (`16K`) | **`19.7K pp/s`** (`64K`) | **`14.8K pp/s`** (`256K`) | **`10.5K pp/s`** (`512K`) | **`5.43K pp/s`** (`1M`)
- **O(1) In-Place Warm Prefix TTFT:** **`13.76–23.53 ms`** (`4K–64K` 2-turn) | Multi-turn warm: **`55.4–79.4 ms`** (`1K–256K`), **`163.7 ms`** (`512K`), **`228.5 ms`** (`1M`)
- **Context, Concurrency (Default FP16 State) & Boot:** **`512K K8V8`** & **`1M K4V4`** (**`8/8` needles PASS** + `1K → 1M` batched needles PASS) | **`24/64` resident slots**: **`c=16 = 2,620.7 E2E / 2,846.6 Steady`** (`29.00 GiB`), **`c=32 = 2,530.7 E2E` (`146.2 ms` TTFT)** | **`5.03 s`** cold boot
- **Quality (`154`-item ledger, `EXL3 2.12 bpw`, `K8V8`, `68K`, `T=0.6`):** **`135/154` (`87.7%`, `0` capped)** — MMLU-Pro `32/42` (76.2%), GPQA `34/40` (85.0%), IFEval `58/60` (96.7%), LCB v6 `11/12` (91.7%), `101/114` (88.6%)
