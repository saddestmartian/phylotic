---
license: apache-2.0
base_model: saddestmartian/Qwen4-35B-A3B-MDD
tags:
  - phylotic
  - jane
  - mdd
  - speculative-decoding
  - dmtp
  - blackwell
  - exact-speculative
---

# Qwen4-35B-A3B-MDD On-Policy `5L DMTP B=16` Drafters (`.jane`)

On-policy `MTP-T1 + 5-Layer Block-Diffusion DMTP (B=16)` drafters trained for **[`Qwen4-35B-A3B-MDD`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD)** (`Qwen4-35B-A3B-Abliterated-v3` base) in **[Phylotic](https://github.com/saddestmartian/phylotic)** using mathematically exact Leviathan rejection sampling (`TVD=0` vs the loaded `.jane` target model). In Phylotic v3, both drafters automatically gain **`O(1)` QSA-guided Layer-4 attention** (`43.1–43.8 µs` dead-flat `4K → 256K`), **`0 MiB` Tree-WY GDN**, and **K4V4/DEFECT tree verification** up to `2.09M` context with zero weight repacking required.

## Verified Drafter Variants & SHA-256 Checksums

| File | Size | SHA-256 | Role |
|---|---:|---|---|
| `qwen4-35b-a3b-mdd-dmtp-b16-joint-longctx.jane` | `0.887 GiB` | `4fb0114b409ea9f120c1cfbb6574a66c849238ebafd52f7b36b1e92c0186b53a` | **Recommended Default (`1K–512K K8V8`):** `1,058–1,213 t/s` (`4.74 ms/r`), `851.0 mean / 1,128.9 max t/s @ 512K`, `c=2 733.5` / `c=8 1,889` |
| `qwen4-35b-a3b-mdd-dmtp-b16-v1prefix.jane` | `0.887 GiB` | `f71749f0400a441a1f79c023f2fefc60f3fb20370200429fddcd34afb405480e` | **Peak Burst, `1M K4V4` & `2.09M DEFECT` Turbo:** `1,464` peak, `601–759 t/s @ 1M K4V4`, **`651.5 mean / 824.1 max t/s @ 2.09M DEFECT`** |
