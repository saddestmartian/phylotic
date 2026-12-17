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
  - 1m-context
---

# Qwen4-35B-A3B-MDD (`.jane` Package for Phylotic)

**`Qwen4-35B-A3B-MDD`** (*Molecular Detachment Device* — a nod to the Enderverse M.D. Device, pairing with **[Phylotic](https://github.com/saddestmartian/phylotic)**'s ansible-web engine) is a Blackwell (`sm_120a`) single-GPU runtime bundle — combining mixed-precision **NVFP4 + FP8** weights, bit-exact lossless **DFloat11** per-layer embeddings, **`512K K8V8` (default lossless) / `768K–1M` & `24 GB` `K4V4`** KV management, and our custom on-policy **[`5L DMTP B=16`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD-DMTP)** exact speculative drafter (`TVD=0`).

> **Base Model Provenance:** Target transformer weights are packed in `NVFP4 + FP8` from **`Qwen4-35B-A3B-Abliterated-v3`** (Apache-2.0, derived from `Qwen/Qwen4-35B-A3B`); the `.jane` zero-repack container, lossless `DF11` PLE table, and on-policy `5L DMTP B=16` speculative drafters are original Phylotic release artifacts.

## Quickstart

```bash
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
pip install -e ".[hf]"
phylotic pull
phylotic run --preset 32gb --open-ui
```

## Verified Files & SHA-256 Checksums

| File | Size | SHA-256 |
|---|---:|---|
| `qwen4-35b-a3b-mdd.jane` | `19.559 GiB` | `137d293e3df71a973a1bea5bd1dfbe2c7e468ce0fe7618e64a06a4fbea9a78e8` |
| `qwen4-35b-a3b-mdd-ple-df11.bin` | `16.048 GiB` | `5acfd3a44635df16d2ac34aa5c22907b07b5cfdcad5946815934360ad638f525` |
| `tokenizer.json` | `0.012 GiB` | `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e` |

## Verified Results (`1× RTX 5090`, `--loop-depth 1`, `c=1`)
- **Uncached Exact Speculative Decode (`TVD=0`):** **`1,053.4 mean / 1,048.6 med`** (`1,439.5` peak, `4.64 ms/r` w/ `5L DMTP B=16`) | `3,228.7` code-edit (`SAM K=63`) | `420.1` plain `T=1` | `458–483 @ 1M K4V4` (`3/3` needles PASS)
- **Cold Prefill:** **`61,244 pp/s @ 64K`** | `56.9K @ 256K` | `53.0K @ 512K` | `47,177 @ 1M K4V4` (`21.8 s`)
- **Warm Prefix TTFT:** **`4.5 – 7.8 ms`** (`1K → 1M`, `100%` cached)
- **Quality (`154`-item ledger):** **`131/154 (85.1%)`** `K8V8` (`98/114`) | `123/154 (79.9%)` `K4V4` (`94/114`)
