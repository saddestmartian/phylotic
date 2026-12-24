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

**`Qwen4-35B-A3B-MDD`** (for **[Phylotic](https://github.com/saddestmartian/phylotic)**) is a Blackwell (`sm_120a`) single-GPU runtime bundle — combining mixed-precision **NVFP4 + FP8** weights, bit-exact lossless **DFloat11** per-layer embeddings, **`512K K8V8` (default lossless) / `1M K4V4 + Rolling FP16 Tail` / `2.09M DEFECT` Track 2** KV management, continuous batching up to **`c=64`**, dynamic per-token Loop-2 gating (`--loop-gate`), and our custom on-policy **[`5L DMTP B=16`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD-DMTP)** exact speculative drafter (`TVD=0`).

> **Base Model Provenance:** Target transformer weights are packed in `NVFP4 + FP8` from **`Qwen4-35B-A3B-Abliterated-v3`** (Apache-2.0, derived from `Qwen/Qwen4-35B-A3B`); the `.jane` zero-repack container, lossless `DF11` PLE table, and on-policy `5L DMTP B=16` speculative drafters are original Phylotic release artifacts.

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

# 2.09M GPU-resident DEFECT Track 2 context on 1x RTX 5090 (30.41 GiB peak!)
phylotic run --preset 2m --open-ui
```

## Verified Files & SHA-256 Checksums

| File | Size | SHA-256 |
|---|---:|---|
| `qwen4-35b-a3b-mdd.jane` | `19.559 GiB` | `137d293e3df71a973a1bea5bd1dfbe2c7e468ce0fe7618e64a06a4fbea9a78e8` |
| `qwen4-35b-a3b-mdd-ple-df11.bin` | `16.048 GiB` | `5acfd3a44635df16d2ac34aa5c22907b07b5cfdcad5946815934360ad638f525` |
| `tokenizer.json` | `0.012 GiB` | `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e` |

## Verified Results (`1× RTX 5090 32 GB`, Phylotic v3)
- **Uncached Exact Speculative Decode (`TVD=0`):** **`1,058–1,213 t/s`** (`1,464` peak, `5L DMTP B=16`) | `4,067 t/s` code-edit (`SAM K=63`) | `416.6 t/s` plain `T=1` | Dynamic Loop-2 Gate: **`410.1 t/s`** plain / **`843.4 t/s`** DMTP
- **Deep Context Decode & Needles (`11/11 PASS` `1K → 2.09M`):** `512K K8V8`: **`851.0 mean / 1,128.9 max t/s`** (`4.93 ms/r`) | `1M K4V4`: **`600.8–758.9 t/s`** (`5.10 ms/r`) | **`2.09M DEFECT` (`2,089,689` tok, `30.41 GiB`): `651.5 mean / 824.1 max t/s` (`5.81 ms/r`)**
- **Cold Prefill:** **`66.1K pp/s`** (`64K` & `128K`) | **`64.1K`** (`256K`) | **`61.0K`** (`512K`, auto `16K` chunk) | **`49.4–53.5K`** (`1M K4V4`) | **`36.1K`** (`2.09M DEFECT`)
- **Warm Prefix TTFT:** **`2.7–4.4 ms`** (2-turn) | Multi-turn agentic: **`46.8–58.9 ms`** (`1K–128K`) | **`66.1 ms`** (`512K`) | **`86.7–96.7 ms`** (`1M`) | **`156.4 ms`** (`2.09M`)
- **Continuous Batching (`c=2..64`):** `c=2 = 733.5 E2E` | `c=8 = 1,888.9 Steady` | **`c=64 = 3,439.1 E2E / 3,572.8 Steady`** (`25.65 GiB`)
- **Quality (`154`-item ledger):** **`131/154 (85.1%)`** `K8V8` (`98/114`) | **`129/154 (83.8%)`** `K4V4 + Rolling FP16 Tail` (`98/114`, `850.8 t/s`)
