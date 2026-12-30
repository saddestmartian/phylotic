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

# Mistral-5-Nano-95B-EXL3-ENDER-H2-Uncensored (`.jane` Package for Phylotic)

**`Mistral-5-Nano-95B-EXL3-ENDER-H2-Uncensored`** is the higher-precision **H2-trunk** (`5.0/6.0 bpw` dense/attention trunk + `2.0/2.5 bpw` routed experts) zero-repack Blackwell (`sm_120a`) `.jane` runtime bundle for **[Phylotic](https://github.com/saddestmartian/phylotic)** — paired with our on-policy fine-tuned `5L` NVFP4 **`Tree-DFlash2 B=8`** exact speculative drafter (`TVD=0`), **`SAM K=63`** code-edit acceleration, **O(1) in-place VRAM prefix checkpoints (`256K–1M`)**, continuous batching (`c=2..64`), and **`512K K8V8` / `1M K4V4`** GPU-resident context.

> **Variant Note:** For maximum speed (`~10%` faster decode, `25.26 GiB`, `135/154 = 87.7%`), see the default `2.12 bpw` uncensored package **[`Mistral-5-Nano-95B-EXL3-ENDER-Uncensored`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-Uncensored)**.
>
> **License & Attribution (`2026 - Mistral`):** Distributed under the **Mistral 5 Ecosystem Open-Weight License** (see verbatim [`LICENSE.md`](LICENSE.md) included in this repository). Derived from **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** via `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` with EXL3 `mul1` H2-trunk quantization. Use is subject to the license terms including Model-as-a-Service and commercial revenue clauses.

## Quickstart

```bash
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
pip install -e ".[hf]"

# Pull H2-trunk uncensored EXL3 pack + fine-tuned Tree-DFlash2 drafter + tokenizer
phylotic pull mistral5-nano --variant h2-uncensored

# Launch server + live localhost cockpit at http://127.0.0.1:8099/
phylotic run --model-preset mistral5-nano --variant h2-uncensored --open-ui
```

## Included Files

| File | Size | SHA-256 / Description |
|---|---:|---|
| `mistral5-nano-95b-h2-uncensored-exl3.jane` | `26.405 GiB` (`28,352,477,952 B`) | Higher-precision H2-trunk (`5/6 bpw` dense + `2/2.5 bpw` experts) `EXL3 mul1` weights (`JANEv001`) |
| `mistral5-nano-95b-dflash2.jane` | `0.807 GiB` (`866,007,808 B`) | On-policy fine-tuned `5L` NVFP4 `Tree-DFlash2 B=8` exact drafter (`TVD=0`, `sha256: 09402d49f8800b4e0cd16d7890e8bd7eb7f01496dd274b48514f428f9d61eca5`) |
| `tokenizer.json` | `0.021 GiB` (`22,176,222 B`) | Hugging Face tokenizer |
| `LICENSE.md` | `3.0 KB` | Verbatim Mistral 5 Ecosystem Open-Weight License (`2026 - Mistral`) |

## Verified Engine Characteristics (`1× RTX 5090 32 GB`, `sm_120a`, Phylotic v3.3)

- **Throughput Trade-Off:** Streams `+1.15 GiB` denser attention/trunk weights per step (`~10%` slower than the `2.12 bpw` default `667 t/s` pack) while keeping full `512K K8V8` / `1M K4V4` GPU-resident context and `24`-slot FP16 recurrent batching.
- **Reference Quality (`154`-item ledger):** The sibling default `2.12 bpw` uncensored pack ([`Mistral-5-Nano-95B-EXL3-ENDER-Uncensored`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-Uncensored), `K8V8`, `68K`, `T=0.6`) scored **`135/154` (`87.7%`, `0` capped)** — MMLU-Pro `32/42`, GPQA `34/40`, IFEval `58/60`, LCB v6 `11/12` (`101/114`); a dedicated `154`-item run on this higher-precision H2-trunk variant is tracked separately.
