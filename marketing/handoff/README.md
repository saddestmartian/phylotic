# Phylotic Marketing Data Handoff (`marketing/handoff/`)

**Repo Commit:** `735eca2` (`main`, post-PR #38 — Phylotic v2 `c=1` + Phylotic v3 Continuous Batching `c=2..64`)  
**Hardware Baseline:** `1x NVIDIA RTX 5090 (32 GB, sm_120a, Windows 11, CUDA 13.2)`

---

## What Is Included (100% Sourced & Verified)

1. **[`claims.json`](claims.json)**
   - Every flagship benchmark number from `README.md:30-42`, Qwen4 `1K -> 1M` depth scaling (`README.md:170-179`), and `154`-item quality ledger (`README.md:53-60`).
   - **Phylotic v3 Continuous Batching (`c=2..64`) & Elastic VRAM Pool metrics** verified live on the RTX 5090 across PRs #32–#38 (`735eca2`):
     - `Muse-Glimmer-1.5-30B`: **`6,253.2 tok/s`** steady decode at `c=64` (`24.41 GiB`), **`1,862.7 tok/s`** at `64 x 6.2K` (`~400K` concurrent tok, `24.70 GiB`), `256K` elastic pool (`1.65M` pool tok, `1,987.1 tok/s` E2E at `c=64`), `4 x 26K` batched prefill **`8,438.8 tok/s`**.
     - `Qwen4-35B-A3B-MDD`: **`3,669.2 tok/s`** steady decode at `c=64` (`3,266.1` E2E, `28.19 GiB`), `512K` elastic pool (`-2.28 GiB` reclaim, `506.9K` pool tok, `3,371.0 tok/s` E2E at `c=64`), `6 x 64K` batched prefill **`20,301.5 tok/s`** (`2.75x` vs prior `main`, `6/6` needles), active-decode `dec==1` ITL **`47.2 ms` med / `64.3 ms` max**, bit-exact greedy repeatability for identical batch composition.
     - `Mistral 5 Nano 95B`: **`2,334.3 tok/s`** aggregate at `c=64` (`1,952.3` at `c=8`, `29.83 GiB`, `0.0%` `c=1` regression).
     - `Qwen 3.8 Flash-Next 125B`: **`801.9 tok/s`** at `c=8` / **`797.5 tok/s`** at `c=64` (`30.10 GiB` with coalesced Direct-NVMe PLE, `0.0%` `c=1` regression).
   - **All 7 conflict rulings (`1a`–`1g`)** explicitly settled with exact file/line/commit citations.
2. **[`code/`](code/)** (3 verbatim C++/CUDA excerpts, 12–18 lines, `<= 80` columns, extracted directly from `735eca2` + [`code/MANIFEST.json`](code/MANIFEST.json)):
   - [`code/spec_verify.cu`](code/spec_verify.cu) — Exact speculative verification & acceptance (`kernels/sampler.cuh:108-121`)
   - [`code/sam_propose.hpp`](code/sam_propose.hpp) — `SAM K=63` Suffix Automaton tail proposer (`include/optc/session_sam.hpp:238-255`)
   - [`code/sm120a_nvfp4_e2m1x8.cuh`](code/sm120a_nvfp4_e2m1x8.cuh) — Blackwell `sm_120a` native `cvt.rn.f16x2.e2m1x2` 8-weight NVFP4 decoder (`kernels/nvfp4_codec.cuh:260-272`)
3. **[`brand.md`](brand.md)**
   - Exact model display names, cockpit color tokens, system font stack & open-font guidance, zero-dependency binary scope clarification, verified README CTA commands, and `IAUA` public-visibility note.

---

## Explicitly `UNSOURCED` Items (Do Not Fabricate)

- **`"Baseline Engine"` (`148 tok/s`, `1.82 s` TTFT, `30.1 GiB`):** No source exists in the repository (invented concept placeholder). **Must be removed**; use Phylotic's own verified `64K` Plain `T=1` decode (`392.7 tok/s`) vs `5L DMTP B=16` (`816.4 tok/s`) (`2.08x` speedup) unless a real third-party race trace is run.
- **`SAM 4,067 tok/s` exact prompt, context length, output length, temperature, and peak-vs-sustained:** `4,067 t/s` is verified in `README.md:34,147`, but the exact prompt metadata is not stored in the repo.
- **`1,464.4 tok/s` peak exact prompt & window length:** Sourced in `README.md:174` (`Short <128t`, `K8V8`, `5L DMTP B=16`), exact prompt text / window length is not stored in the repo.
- **`1,620 GB/s` standalone microbenchmark log:** Sourced in `README.md:151` as 1-kernel pipelined `NVFP4` MoE bandwidth; raw microbenchmark log is not committed in the repo.
- **SVG wordmark & custom bundled fonts:** Neither exists in the repository.
- **`IAUA` public usage/meaning:** Not present in the public repo; requires explicit owner confirmation before printing publicly.

---

## Intentionally Omitted (Per User Scope — No Unnecessary GPU Re-Runs)

Per repo owner direction (*provide real sourced metrics/KPIs without re-running everything and dumping raw logs*), the following optional capture/log items were **not** generated in this pass:
- **`race/phylotic.json`, `race/baseline.json`, `race/phylotic_telemetry.jsonl`, `prompt.txt`** (Item 2 — 3x live 64K cold SSE race traces)
- **`captures/*.mp4` + `captures/*.json`** (Item 3 — 5x 1080p60 desktop cockpit screen recordings)
- **Raw `scripts/check_ptxas_gate.py` console dumps & raw Muse `1.53 s` cold-boot log** (Item 4 raw logs — note all 4 PTXAS/SASS gates passed `0 B` spills / `<= 48 KiB` static SMEM / `0` `[R+UR]` SASS in `43/43` `ctest -L inner` at `735eca2`)

If the rendering pipeline later specifically requires live SSE race traces (Item 2) or specific 1080p60 cockpit screen captures (e.g. 3a/3b), those can be recorded on the RTX 5090 in a focused follow-up pass.
