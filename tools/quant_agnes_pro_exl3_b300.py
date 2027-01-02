#!/usr/bin/env python3
"""Turnkey 1x B300 ExLlamaV3 `mul1` Quantization & Phylotic Packing Pipeline for `Agnes-3.1-Pro` (198B).

Produces the complete 4-file Phylotic M5 2-Tier VRAM+RAM + `ng3` Direct-NVMe PLE + `DFlash-2` bundle:
  1. `<name>.jane`           — Backbone (56L GDN+QSA+YaRN, K=4 embed, INT8_ROW HC, shared experts, lm_head)
  2. `<name>.opme`           — `OPMEv001 v2` (`EXL3_MUL1`) 56x512 routed MoE slabs (33–41 GiB @ 2.0–2.5 bpw)
  3. `<name>-ng3.ple`        — `OPNG3v01` 4 KiB-aligned `K=3` ring-trellis PLE (~18.48 GiB on NVMe)
  4. `<name>-dflash2.jane`   — `Dyluhn/Agnes-3.1-Pro-DFlash2` (`5L`, `taps=[5,15,33,43,53]`, Top-48K NVFP4 head)

Default target checkpoint: `Blackfrost-Research/Agnes-3.1-Pro-DERISKED` (uncensored BF16, 369 GiB).
Stock alternative:         `Agnes-AI/Agnes-3.1-Pro`.

2-Tier Zero-SSD Memory Envelope on 1x RTX 5090 (31.84 GiB VRAM) + 48 GB DDR5 RAM:
  - `2.0 bpw` (`bits_x2=4`): Backbone ~5.75 GiB + Routed `.opme` 33.36 GiB = ~39.11 GiB active
      -> ~21.5 GiB Hot Experts in VRAM (~64.4%!) + ~11.86 GiB Warm Experts in Pinned RAM (0 NVMe paging!)
  - `2.5 bpw` (`bits_x2=5`): Backbone ~5.75 GiB + Routed `.opme` 41.56 GiB = ~47.31 GiB active
      -> ~21.5 GiB Hot Experts in VRAM (~51.7%!) + ~20.06 GiB Warm Experts in Pinned RAM (0 NVMe paging!)

Usage (dry-run locally to inspect exact plan & commands):
  python tools/quant_agnes_pro_exl3_b300.py --dry-run --work-dir /workspace/agnes_pro --bpw 2.5

Usage (on 1x B300 288 GB VRAM droplet):
  python tools/quant_agnes_pro_exl3_b300.py \\
      --repo Blackfrost-Research/Agnes-3.1-Pro-DERISKED \\
      --dflash2-repo Dyluhn/Agnes-3.1-Pro-DFlash2 \\
      --work-dir /workspace/agnes_pro \\
      --bpw 2.5 \\
      --dense-bpw 4.5 \\
      --lm-head-bpw 4.0
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
DEFAULT_REPO = "Blackfrost-Research/Agnes-3.1-Pro-DERISKED"
DEFAULT_DFLASH2_REPO = "Dyluhn/Agnes-3.1-Pro-DFlash2"

# Exact Agnes-3.1-Pro geometry (verified from config.json)
AGNES_L = 56
AGNES_E = 512
AGNES_H = 2560
AGNES_I_MOE = 640
AGNES_SUPPORTED_BPW = {2.0: 4, 2.5: 5, 3.0: 6}


def _estimate_bundle_sizes(bpw: float) -> dict[str, float]:
    bits_x2 = AGNES_SUPPORTED_BPW[bpw]
    # Exact OPMEv001 v2 slab size for H=2560, I=640, EXL3_MUL1
    t_hi = (AGNES_H // 16) * (AGNES_I_MOE // 16) * (8 * bits_x2) * 2
    cur = 0
    for sz in (
        t_hi, AGNES_H * 2, AGNES_I_MOE * 2,  # gate
        t_hi, AGNES_H * 2, AGNES_I_MOE * 2,  # up
        t_hi, AGNES_I_MOE * 2, AGNES_H * 2,  # down
    ):
        cur = (cur + sz + 255) & ~255
    slab_bytes = (cur + 4095) & ~4095
    opme_gib = (4096 + AGNES_L * AGNES_E * slab_bytes) / (1024.0 ** 3)
    backbone_gib = 5.75  # K=4 embed + 56L GDN/QSA/shared @ 4.5 bpw + lm_head @ 4.0 bpw + INT8_ROW HC
    ple_gib = 18.48      # 320M x 62 B OPNG3v01 K=3 ring trellis
    dflash2_gib = 0.72   # 5L NVFP4 DFlash-2 + Top-48K NVFP4 draft_head
    vram_hot_budget_gib = 21.5
    ram_warm_gib = max(0.0, opme_gib - vram_hot_budget_gib)
    return {
        "bits_x2": float(bits_x2),
        "slab_bytes": float(slab_bytes),
        "backbone_jane_gib": round(backbone_gib, 2),
        "routed_opme_gib": round(opme_gib, 2),
        "ple_ng3_gib": ple_gib,
        "dflash2_jane_gib": dflash2_gib,
        "total_active_vram_plus_ram_gib": round(backbone_gib + opme_gib, 2),
        "est_vram_hot_pct": round(min(100.0, 100.0 * vram_hot_budget_gib / opme_gib), 1),
        "est_pinned_ram_gib": round(ram_warm_gib, 2),
        "nvme_expert_paging_gib": round(max(0.0, ram_warm_gib - 28.0), 2),
    }


def build_pipeline_plan(args: argparse.Namespace) -> dict[str, Any]:
    work = args.work_dir.resolve()
    bf16_dir = work / "hf_bf16"
    exl3_dir = work / "exl3_mul1"
    dflash2_dir = work / "hf_dflash2"
    out_dir = work / "packed"
    cal_path = work / "ud35_agentic_calibration.json"

    bpw_tag = f"{args.bpw:.1f}bpw"
    stem = args.name or f"agnes-3.1-pro-derisked-exl3-{bpw_tag}"
    out_jane = out_dir / f"{stem}.jane"
    out_opme = out_dir / f"{stem}.opme"
    out_ple = out_dir / f"{stem}-ng3.ple"
    out_dflash2 = out_dir / f"{stem}-dflash2.jane"

    exl3_repo = args.exl3_repo.resolve() if args.exl3_repo else (work / "exllamav3")
    convert_py = exl3_repo / "convert.py"

    steps: list[dict[str, Any]] = [
        {
            "id": "1_export_ud35_calibration",
            "desc": "Export deterministic UD3.5 agentic calibration mix (coding+reasoning+json+multilingual)",
            "cmd": [
                sys.executable,
                str((TOOLS_DIR / "convert_auto.py").resolve()),
                "--export-calibration",
                str(cal_path),
                "--calibration-mix",
                "agentic",
            ],
        },
        {
            "id": "2_download_target_bf16",
            "desc": f"Download {args.repo} (excluding vision shards if skipped) via huggingface-cli",
            "cmd": [
                "huggingface-cli",
                "download",
                args.repo,
                "--local-dir",
                str(bf16_dir),
            ],
        },
        {
            "id": "3_download_dflash2",
            "desc": f"Download {args.dflash2_repo} DFlash-2 drafter weights",
            "cmd": [
                "huggingface-cli",
                "download",
                args.dflash2_repo,
                "--local-dir",
                str(dflash2_dir),
            ],
        },
        {
            "id": "4_quantize_exl3_mul1",
            "desc": (
                f"Quantize 56L Agnes-3.1-Pro with ExLlamaV3 mul1 (had=128): "
                f"uniform routed MoE @ {args.bpw:.1f} bpw (bits_x2={AGNES_SUPPORTED_BPW[args.bpw]}), "
                f"dense/attn/shared @ {args.dense_bpw:.1f} bpw, lm_head @ {args.lm_head_bpw:.1f} bpw, "
                f"K=4 embed_tokens ring trellis, K=3 ng3 PLE ngram_embedding.safetensors"
            ),
            "cmd": [
                sys.executable,
                str(convert_py),
                "-i",
                str(bf16_dir),
                "-o",
                str(exl3_dir),
                "-w",
                str(work / "exl3_work"),
                "-b",
                f"{args.bpw:.2f}",
                "-hb",
                f"{args.lm_head_bpw:.2f}",
                "--codebook",
                "mul1",
            ],
            "notes": (
                "Ensure ExLlamaV3 is configured for uniform routed MoE bitrate (`bits_x2` identical across L0..55 "
                "for OPMEv001 v2), dense/attn/shared override at --dense-bpw, K=4 embed_tokens trellis, and "
                "K=3 ng3 ngram_embedding.safetensors export (same codec as Flash-Next-125B)."
            ),
        },
        {
            "id": "5_pack_jane_opme_ple",
            "desc": "Pack .jane v2 backbone + OPMEv001 v2 M5 .opme + OPNG3v01 .ple (zero re-quant, 4 KiB-aligned)",
            "cmd": [
                sys.executable,
                str((TOOLS_DIR / "pack_flash_next_exl3_jane.py").resolve()),
                "--input",
                str(exl3_dir),
                "--output",
                str(out_jane),
                "--tiered-opme",
                str(out_opme),
                "--ple-out",
                str(out_ple),
                "--name",
                stem,
                "--hc-dtype",
                "int8",
            ],
        },
        {
            "id": "6_pack_dflash2",
            "desc": "Pack 5L DFlash-2 drafter + synthesize Top-48K NVFP4 draft_head from packed target lm_head",
            "cmd": [
                sys.executable,
                str((TOOLS_DIR / "pack_flash_next_dflash2.py").resolve()),
                "--input",
                str(dflash2_dir),
                "--output",
                str(out_dflash2),
                "--target-exl3-ckpt",
                str(out_jane),
                "--quant",
                "nvfp4",
                "--name",
                f"{stem}-DFlash2",
            ],
        },
        {
            "id": "7a_verify_backbone_and_opme",
            "desc": "Verify JANEv001 backbone + companion OPMEv001 v2 and emit SHA-256 manifest",
            "cmd": [
                sys.executable,
                str((TOOLS_DIR / "convert_auto.py").resolve()),
                "--verify",
                str(out_jane),
                "--emit-sha256",
            ],
        },
        {
            "id": "7b_verify_ple_ng3",
            "desc": "Verify OPNG3v01 ng3 PLE binary and emit SHA-256 manifest",
            "cmd": [
                sys.executable,
                str((TOOLS_DIR / "convert_auto.py").resolve()),
                "--verify",
                str(out_ple),
                "--emit-sha256",
            ],
        },
        {
            "id": "7c_verify_dflash2",
            "desc": "Verify DFlash-2 drafter JANEv001 and emit SHA-256 manifest",
            "cmd": [
                sys.executable,
                str((TOOLS_DIR / "convert_auto.py").resolve()),
                "--verify",
                str(out_dflash2),
                "--emit-sha256",
            ],
        },
    ]

    return {
        "target_repo": args.repo,
        "dflash2_repo": args.dflash2_repo,
        "bpw": args.bpw,
        "dense_bpw": args.dense_bpw,
        "lm_head_bpw": args.lm_head_bpw,
        "estimates": _estimate_bundle_sizes(args.bpw),
        "outputs": {
            "backbone_jane": str(out_jane),
            "routed_opme": str(out_opme),
            "ple_ng3": str(out_ple),
            "dflash2_jane": str(out_dflash2),
        },
        "steps": steps,
    }


def _run_cmd(cmd: list[str], step_id: str) -> None:
    print(f"\n[AGNES_B300] >>> Running {step_id}: {shlex.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Step {step_id} failed with exit code {proc.returncode}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Turnkey 1x B300 ExLlamaV3 mul1 quantization & Phylotic M5 packing pipeline for Agnes-3.1-Pro (198B)"
    )
    ap.add_argument("--repo", type=str, default=DEFAULT_REPO, help=f"HF target BF16 repo (default: {DEFAULT_REPO})")
    ap.add_argument("--dflash2-repo", type=str, default=DEFAULT_DFLASH2_REPO, help=f"HF DFlash-2 repo (default: {DEFAULT_DFLASH2_REPO})")
    ap.add_argument("--work-dir", type=Path, default=Path("/workspace/agnes_pro"), help="Working directory on B300 NVMe")
    ap.add_argument("--exl3-repo", type=Path, default=None, help="Path to local ExLlamaV3 checkout (default: <work-dir>/exllamav3)")
    ap.add_argument("--name", type=str, default=None, help="Output artifact stem/display name")
    ap.add_argument("--bpw", type=float, choices=sorted(AGNES_SUPPORTED_BPW.keys()), default=2.5, help="Uniform routed MoE EXL3 bpw (2.0 or 2.5 recommended for 0-SSD 2-Tier)")
    ap.add_argument("--dense-bpw", type=float, default=4.5, help="Dense attention/GDN/shared EXL3 bpw (default: 4.5)")
    ap.add_argument("--lm-head-bpw", type=float, default=4.0, help="LM head EXL3 bpw (default: 4.0)")
    ap.add_argument("--skip-download", action="store_true", help="Skip Hugging Face download steps (use existing local dirs)")
    ap.add_argument("--pack-only", action="store_true", help="Skip download + ExLlamaV3 quant; run Steps 5-7 only")
    ap.add_argument("--dry-run", action="store_true", help="Print exact resolved plan, size estimates & commands without executing")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Emit dry-run plan as JSON")
    args = ap.parse_args(argv)

    plan = build_pipeline_plan(args)
    if args.dry_run:
        if args.as_json:
            print(json.dumps(plan, indent=2))
        else:
            est = plan["estimates"]
            print(f"[AGNES_B300 DRY-RUN] Target={plan['target_repo']} | DFlash2={plan['dflash2_repo']}")
            print(
                f"  Sizes @ {args.bpw:.1f} bpw (bits_x2={int(est['bits_x2'])}, slab={int(est['slab_bytes'])} B): "
                f"backbone={est['backbone_jane_gib']} GiB + opme={est['routed_opme_gib']} GiB = "
                f"{est['total_active_vram_plus_ram_gib']} GiB active | "
                f"VRAM hot~{est['est_vram_hot_pct']}% + Pinned RAM~{est['est_pinned_ram_gib']} GiB | "
                f"NVMe expert paging={est['nvme_expert_paging_gib']} GiB | "
                f"PLE={est['ple_ng3_gib']} GiB | DFlash2={est['dflash2_jane_gib']} GiB"
            )
            for s in plan["steps"]:
                print(f"  [{s['id']}] {s['desc']}")
                print(f"    $ {shlex.join(s['cmd'])}")
        return 0

    args.work_dir.mkdir(parents=True, exist_ok=True)
    for s in plan["steps"]:
        sid = s["id"]
        if args.pack_only and sid.startswith(("1_", "2_", "3_", "4_")):
            continue
        if args.skip_download and sid.startswith(("2_", "3_")):
            continue
        if sid.startswith(("2_", "3_")) and shutil.which("huggingface-cli") is None:
            raise RuntimeError("huggingface-cli not found in PATH; install huggingface_hub[cli] or pass --skip-download")
        _run_cmd(s["cmd"], sid)

    print("\n[AGNES_B300] DONE! Launch on RTX 5090 with:", flush=True)
    outs = plan["outputs"]
    print(
        f"  phylotic-server.exe --model {outs['backbone_jane']} "
        f"--ple-file {outs['ple_ng3']} --drafter {outs['dflash2_jane']} "
        f"--section moe_pack={outs['routed_opme']} --port 8081",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
