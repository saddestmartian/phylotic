# Phylotic Brand & Copy Rulings

**Commit:** `735eca2` (`main`)

## 1. Logo / Wordmark SVG & Fonts
- **SVG Logo / Wordmark:** **None exists in the repository.** `docs/assets/` contains only raster images (`phylotic_hero.jpg`, `cockpit_live.png`, and promo PNGs/GIFs).
- **UI Fonts (`include/optc/dashboard_html.hpp:33`):** The embedded localhost cockpit uses zero external font files and relies strictly on the OS system sans-serif stack:
  ```css
  font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  ```
  - **Licences:** OS-provided system fonts (`Segoe UI` / San Francisco / `Roboto`, Apache-2.0 for Roboto). For rendered stills/videos in a cloud container, use open-licensed geometric sans + crisp tabular monospace (e.g., **Inter** SIL OFL 1.1 + **JetBrains Mono** SIL OFL 1.1) — note these are rendering choices, not bundled in the Phylotic repo.
- **Verified Cockpit Color Tokens (`include/optc/dashboard_html.hpp:17-30`):**
  - Void background: `#070a10` · Deep navy: `#080d1a` · Panels: `#0e1420` / `#121a2a` · Border: `#1e2a42`
  - Primary text: `#e6eefc` · Muted text: `#8a9bb8`
  - Accents: `#38bdf8` (cyan) · `#34d399` (emerald) · `#a78bfa` (violet) · `#fbbf24` (amber) · `#fb7185` (rose)

## 2. `IAUA` — Meaning & Public Visibility Ruling
- **`IAUA` does NOT appear anywhere in the public `phylotic` repository** (verified: 0 occurrences across all source, headers, docs, and READMEs).
- **Important policy note:** In the v2 release scrub (`planning/phylotic_v2_release_roadmap.md:64`, PR #31 `78b647e`), the repo explicitly stripped Enderverse / `MDD` lore expansions from public technical docs.
- **Ruling for public marketing assets:** **PENDING OWNER CONFIRMATION.** Before placing the acronym `IAUA` visibly in public launch videos or stills, confirm with the repo owner whether `IAUA` should be:
  - (a) used purely as an abstract visual/thematic cue without expanding or printing the acronym, or
  - (b) displayed publicly (and if so, with what approved expansion/meaning).
  *(Do NOT invent an expansion for `IAUA`.)*

## 3. Exact Display Names for the 4 Flagship Models (`README.md:30,45,235-239`)
1. **`Qwen4-35B-A3B-MDD`** (CLI preset: `qwen4`)
2. **`Muse-Glimmer-1.5-30B`** (CLI preset: `muse-glimmer`)
3. **`Mistral 5 Nano 95B`** (CLI preset: `mistral5-nano`)
4. **`Qwen 3.8 Flash-Next 125B`** (CLI preset: `flash-next`)

## 4. Final CTA Command (`README.md:72-97`)
Two-step clean-install + launch flow from `README.md`:

**Install (Windows PowerShell — VS 2022/18 + CUDA 13.0+):**
```powershell
git clone https://github.com/saddestmartian/phylotic.git
cd phylotic
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
pip install -e ".[hf]"
```
*(Linux: `bash scripts/install.sh` instead of `install.ps1`.)*

**Pull & Run (Hero CTA):**
```bash
phylotic pull qwen4
phylotic run --model-preset qwen4 --open-ui
```
*(Verification note: clean-room fresh-machine execution of `scripts/install.ps1` + `pip install -e ".[hf]"` was NOT re-run during this handoff; commands are verbatim from `README.md:72-97`.)*

## 5. Scope of "Zero-Dependency" (`README.md:19,115,210,218`)
- **"Zero-dependency" applies strictly to the compiled `phylotic-server` binary (and its embedded localhost cockpit):**
  - Built as a single static `/MT` C++20/CUDA executable whose Windows import table (`dumpbin /dependents`) is strictly **`WS2_32.dll` + `KERNEL32.dll` ONLY** (zero `nvcuda.dll`, zero `ADVAPI32.dll`, zero MSVC runtime DLLs, zero Python runtime required to run `phylotic-server --model-preset ...` directly — see `README.md:218-233`).
  - The embedded localhost dashboard (`GET /`) is self-contained inline HTML/CSS/JS with zero CDN or external font/JS dependencies.
- **Python CLI (`pip install -e ".[hf]"`):** Optional convenience wrapper (`phylotic pull`, `phylotic run`, `phylotic bench`, `phylotic convert`) for Hugging Face model downloads and `.jane` conversion. Never claim the `phylotic` Python CLI itself is zero-dependency; phrase accurately as **"Zero-dependency C++20/CUDA server binary (`WS2_32.dll + KERNEL32.dll` only)"**.
