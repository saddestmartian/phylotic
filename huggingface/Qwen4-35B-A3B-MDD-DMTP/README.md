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

# Qwen4-35B-A3B-MDD Unified `5L DMTP B=16` Drafter (`.jane`)

Unified `1K → 2.09M` on-policy `MTP-T1 + 5-Layer Block-Diffusion DMTP (B=16)` speculative drafter co-tuned for **[`Qwen4-35B-A3B-MDD`](https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD)** in **[Phylotic](https://github.com/saddestmartian/phylotic)** using mathematically exact Leviathan rejection sampling (`TVD=0` vs. the loaded `.jane` target model). Automatically unlocks **`O(1)` QSA-guided Layer-4 attention** (`43.1–43.8 µs` dead-flat `4K → 256K`), **`0 MiB` Tree-WY GDN**, and **K4V4 / 2-Bit Compact KV tree verification** all the way from `1K` to `2.09M` context in one file.

## Verified Drafter File & SHA-256 Checksum

| File | Size | SHA-256 | Role |
|---|---:|---|---|
| `qwen4-35b-a3b-mdd-dmtp-b16.jane` | `0.887 GiB` | `f4ef0c380a1b29cff78de26feee6190075a36bb563299d058c6458f76d80d78f` | **Unified Default (`1K → 2.09M`):** `1,010.0 t/s` short mean (`1,445.6` peak), `776.4 t/s @ 64K`, `687.2 / 908.1 t/s @ 512K`, `659.7 / 802.0 t/s @ 1M K4V4`, **`533.6 / 683.7 t/s @ 2.09M` 2-Bit Compact KV**, `2,075.0 t/s` SAM |
