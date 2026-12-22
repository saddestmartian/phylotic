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

**`Mistral-5-Nano-95B-EXL3-ENDER-Uncensored`** is the higher-precision **H2-trunk** (`5.0/6.0 bpw` dense/attention trunk + `2.0/2.5 bpw` routed experts) zero-repack Blackwell (`sm_120a`) `.jane` runtime bundle for **[Phylotic](https://github.com/saddestmartian/phylotic)** — paired with the `5L` NVFP4 **`Tree-DFlash2 B=8`** exact speculative drafter (`TVD=0`), **`SAM K=63`** code-edit acceleration, and **`512K K8V8` / `1M K4V4`** GPU-resident context.

> **License & Attribution (`2026 - Mistral`):** Distributed under the **Mistral 5 Ecosystem Open-Weight License** (see verbatim [`LICENSE.md`](LICENSE.md) included in this repository). Derived from **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** via `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` with EXL3 `mul1` H2-trunk quantization. Use is subject to the license terms including Model-as-a-Service and commercial revenue clauses.

## Quickstart

```bash
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
pip install -e ".[hf]"

# Pull H2-Uncensored EXL3 pack + Tree-DFlash2 drafter + tokenizer
phylotic pull mistral5-nano --variant uncensored
# (alias: --variant h2-uncensored)

# Launch server + live localhost cockpit at http://127.0.0.1:8099/
phylotic run --model-preset mistral5-nano --variant uncensored --open-ui
```

## Included Files

| File | Size | Description |
|---|---:|---|
| `mistral5-nano-95b-h2-uncensored-exl3.jane` | `26.405 GiB` (`28,352,477,952 B`) | Higher-precision H2-trunk (`5/6 bpw` dense + `2/2.5 bpw` experts) `EXL3 mul1` weights (`JANEv001`) |
| `mistral5-nano-95b-dflash2.jane` | `0.807 GiB` (`866,007,808 B`) | `5L` NVFP4 `Tree-DFlash2 B=8` exact speculative drafter (`TVD=0`) |
| `tokenizer.json` | `0.021 GiB` (`22,176,222 B`) | Hugging Face tokenizer |
| `LICENSE.md` | `3.0 KB` | Verbatim Mistral 5 Ecosystem Open-Weight License (`2026 - Mistral`) |

## Verified Engine Characteristics (`1× RTX 5090 32 GB`, `sm_120a`, `c=1`)

- **Uncached Exact Speculative Decode (`TVD=0`):** **`550.1 t/s`** mean, **`725.7 t/s`** peak (`Tree-DFlash2 B=8`) | **`1,994–2,565 t/s`** code-edit (`SAM K=63`) | **`424.6 t/s`** plain `T=1`
- **Cold Prefill:** **`17.2K pp/s`** (`4K`) | **`16.9K pp/s`** (`16K`) | **`16.2K pp/s`** (`64K`) | **`4.0K pp/s`** (`1M`)
- **TTFT:** **`11.1 ms`** short cold (`<128` tok) | **`4.6–9.6 ms`** warm (`16K`) | **`11.05 ms`** warm (`934K` 2-turn)
- **Context, Needles & Boot:** **`512K K8V8`** & **`1M K4V4`** (`3/3` needles PASS) | CUDA VMM `-271 MiB` (`64K` idle) | **`4.42 s`** cold boot
- **Reference Quality (`154`-item ledger):** The sibling `2.12 bpw` pack ([`Mistral-5-Nano-95B-EXL3-ENDER`](https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER), `K8V8`, `68K`, `T=0.6`) scored **`135/154` (`87.7%`, `0` capped)** — MMLU-Pro `32/42`, GPQA `34/40`, IFEval `58/60`, LCB v6 `11/12` (`101/114`, `419.3 t/s` decode); a dedicated `154`-item run on this higher-precision H2-trunk variant is tracked separately.
