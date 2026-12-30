---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
tags:
  - phylotic
  - jane
  - mdd
  - blackwell
  - sm_120a
  - nvfp4
  - fp8
  - dfloat11
  - 2m-context
---

# Qwen4-35B-A3B-MDD (`.jane` Package for Phylotic)

**`Qwen4-35B-A3B-MDD`** (for **[Phylotic](https://github.com/saddestmartian/phylotic)**) is a Blackwell (`sm_120a`) single-GPU runtime bundle — combining co-tuned mixed-precision **NVFP4 + FP8** weights, bit-exact lossless **DFloat11** per-layer embeddings, **`512K K8V8` (default lossless) / `1M K4V4 + Rolling FP16 Tail` / `2.09M` 2-Bit Compact KV** management, continuous batching up to **`c=64`** (**`4,148.1 t/s` Steady** via batch-isolated FP16 recurrent state), dynamic per-token Loop-2 gating (`--loop-gate`), and our unified `1K → 2.09M` on-policy **[`5L DMTP B=16`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD-DMTP)** exact speculative drafter (`TVD=0`).

> **Base Model Provenance:** Target transformer weights are co-tuned and packed in `NVFP4 + FP8` from **`Qwen4-35B-A3B-Abliterated-v3`** (Apache-2.0, derived from `Qwen/Qwen4-35B-A3B`); the `.jane` zero-repack container, lossless `DF11` PLE table, and unified on-policy `5L DMTP B=16` speculative drafter are original Phylotic release artifacts.

## Quickstart

```bash
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
pip install -e ".[hf]"
phylotic pull

# 512K lossless K8V8 (default 32 GB preset) + live cockpit
phylotic run --preset 32gb --open-ui

# 1M K4V4 + Rolling FP16 Tail
phylotic run --preset 1m --open-ui

# 2.09M GPU-resident 2-Bit Compact KV context on 1x RTX 5090 (29.63 GiB peak!)
phylotic run --preset 2m --open-ui
```

## Verified Files & SHA-256 Checksums

| File | Size | SHA-256 |
|---|---:|---|
| `qwen4-35b-a3b-mdd.jane` | `19.559 GiB` | `a77863c38da573803d7b0b9f5cdf24c984c1a38ce422627be99caa454ba082bb` |
| `qwen4-35b-a3b-mdd-ple-df11.bin` | `16.048 GiB` | `5acfd3a44635df16d2ac34aa5c22907b07b5cfdcad5946815934360ad638f525` |
| `tokenizer.json` | `0.012 GiB` | `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e` |

## Verified Results (`1× RTX 5090 32 GB`, Phylotic v3.3)
- **Uncached Exact Speculative Decode (`TVD=0`):** **`1,010.0 t/s` mean / `1,445.6 t/s` peak** (`5L DMTP B=16`) | **`2,075.0 t/s`** 2-edit / up to **`4,067 t/s`** code-edit (`SAM K=63`) | `436.2–440.1 t/s` plain `T=1` | Dynamic Loop-2 Gate: **`522.2 t/s`** sampled / **`2,667.9 t/s`** SAM
- **Deep Context Decode & Needles (`13/13 PASS` `1K → 2.09M`):** `64K K8V8`: **`776.4 / 885.4 t/s`** | `512K K8V8`: **`687.2 / 908.1 t/s`** (`4.82 ms/r`) | `1M K4V4`: **`659.7 / 802.0 t/s`** (`5.09 ms/r`) | **`2.09M` 2-Bit Compact KV (`29.63 GiB`): `533.6 mean / 683.7 max t/s` (`5.75 ms/r`)**
- **Cold Prefill:** **`65.3K pp/s`** (`16K`) | **`68.3K pp/s`** (`64K`) | **`65.6K`** (`256K`) | **`62.0K`** (`512K`) | **`49.9K`** (`1M K4V4`) | **`36.9K`** (`2.09M` 2-Bit Compact KV)
- **Warm Prefix TTFT:** **`31.04 ms`** (2-turn `64K`) | Multi-turn agentic: **`45.8–52.5 ms`** (`1K–256K`) | **`62.2 ms`** (`512K`) | **`88.2 ms`** (`1M`) | **`121.0 ms`** (`2.09M`)
- **Continuous Batching (`c=2..64`, Default FP16 Recurrent State):** `c=4 = 1,351.5` | `c=16 = 2,561.8 Steady` | `c=32 = 2,949.2 Steady` | **`c=64 = 3,972.8 E2E / 4,148.1 Steady`** (`25.36 GiB`, `174.3 ms` TTFT, `1K → 1M` batched needles PASS)
- **Quality (`154`-item ledger):** **`128/154 (83.1%)`** `K8V8` (`LCB v6 8/12`, `946 t/s`) | **`129/154 (83.8%)`** `K4V4 + Rolling FP16 Tail` (`98/114`, `850.8 t/s`)
