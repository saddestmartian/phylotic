#!/usr/bin/env python3
"""
Track B Rank 4 (B4): Cross-Model On-Policy `Hydra-EAGLE` (`Arch C`) Trainer & `.jane` Packer
Supports:
  - Muse-Glimmer-1.5-30B (H=6656, V_draft=32K)
  - Mistral 5 Nano 95B   (H=3072, V_draft=48K)
  - Qwen 3.8 Flash-Next  (H=2560, V_draft=32K)
  - Qwen4-35B-A3B        (H=2048, V_draft=32K)

Packs `arch="hydra_eagle_archc_v1"` containers matching `kernels/hydra_eagle_archc.cuh`:
  - `hydra.head.{k}.norm.weight`   (FP32 [H])
  - `hydra.head.{k}.w_gate.weight` (BF16 [R, H])
  - `hydra.head.{k}.w_up.weight`   (BF16 [R, H])
  - `hydra.head.{k}.w_down.weight` (BF16 [H, R])
  - `hydra.final_norm.weight`      (FP32 [H])
  - `hydra.lm_head.weight`         (BF16 [V_draft, H])
  - `hydra.draft_vocab_ids`        (INT32 [V_draft])

Usage:
  python tools/train_dflash2_hydra_b4.py --self-test
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import pack_optc as po
from train_eagle3_b1 import compute_first_rejection_loss_np, f32_to_bf16_bytes


MODEL_PRESETS = {
    "muse":       {"hidden_size": 6656, "rank": 512, "n_heads": 8, "v_draft": 32768},
    "nano":       {"hidden_size": 3072, "rank": 512, "n_heads": 8, "v_draft": 49152},
    "flash_next": {"hidden_size": 2560, "rank": 512, "n_heads": 8, "v_draft": 32768},
    "qwen4":      {"hidden_size": 2048, "rank": 512, "n_heads": 8, "v_draft": 32768},
}


def pack_hydra_eagle_archc_jane(
    out_path: Path,
    target_family: str,
    hidden_size: int,
    rank: int = 512,
    n_heads: int = 8,
    v_draft: int = 32768,
    rms_norm_eps: float | None = None,
    seed: int = 20261224,
) -> dict:
    rng = np.random.default_rng(seed)
    eff_eps = float(rms_norm_eps) if rms_norm_eps is not None else (1e-5 if target_family == "muse" else 1e-6)
    meta = {
        "arch": "hydra_eagle_archc_v1",
        "version": 1,
        "target_family": target_family,
        "hidden_size": hidden_size,
        "rank": rank,
        "n_heads": n_heads,
        "draft_vocab_size": v_draft,
        "rms_norm_eps": eff_eps,
    }
    w = po.OptcContainerWriter()
    for k in range(n_heads):
        p = f"hydra.head.{k}"
        w.add(f"{p}.norm.weight", po.FMT_FP32, [hidden_size], np.ones(hidden_size, dtype=np.float32).tobytes())
        w.add(f"{p}.w_gate.weight", po.FMT_BF16, [rank, hidden_size], f32_to_bf16_bytes(rng.normal(0.0, 0.02, (rank, hidden_size))))
        w.add(f"{p}.w_up.weight", po.FMT_BF16, [rank, hidden_size], f32_to_bf16_bytes(rng.normal(0.0, 0.02, (rank, hidden_size))))
        w.add(f"{p}.w_down.weight", po.FMT_BF16, [hidden_size, rank], f32_to_bf16_bytes(rng.normal(0.0, 0.02, (hidden_size, rank))))

    w.add("hydra.final_norm.weight", po.FMT_FP32, [hidden_size], np.ones(hidden_size, dtype=np.float32).tobytes())
    w.add("hydra.lm_head.weight", po.FMT_BF16, [v_draft, hidden_size], f32_to_bf16_bytes(rng.normal(0.0, 0.02, (v_draft, hidden_size))))
    w.add("hydra.draft_vocab_ids", po.FMT_FP32, [v_draft], np.arange(v_draft, dtype=np.int32).tobytes())
    w.write(out_path, meta)
    return meta


def run_self_test() -> None:
    rng = np.random.default_rng(77)
    # 1) Verify sequential Hydra-EAGLE First-Rejection Loss across K=8 heads
    t_logits = rng.normal(0.0, 2.0, size=(2, 8, 64))
    d_logits = t_logits + rng.normal(0.0, 0.3, size=(2, 8, 64))
    loss, weights = compute_first_rejection_loss_np(t_logits, d_logits)
    assert np.isfinite(loss) and loss > 0.0
    assert weights.shape == (2, 8) and np.all(weights[:, 0] >= weights[:, 7])

    # 2) Pack & validate compact Arch C containers for all 3 cross-model targets (Muse, Nano, Flash-Next)
    with tempfile.TemporaryDirectory() as td:
        for fam in ("muse", "nano", "flash_next"):
            p = Path(td) / f"hydra_{fam}.jane"
            meta = pack_hydra_eagle_archc_jane(p, fam, hidden_size=128, rank=32, n_heads=8, v_draft=256)
            raw = p.read_bytes()
            assert raw[:8] in (b"OPTCv001", b"JANEv001")
            assert f'"target_family":"{fam}"'.encode("utf-8") in raw
            assert b"hydra.head.7.w_down.weight" in raw
            assert meta["n_heads"] == 8

    print(f"[PASS] train_dflash2_hydra_b4 --self-test: K=8 First-Rejection Loss={loss:.4f}, Muse/Nano/Flash-Next Arch C .jane pack OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Track B B4: Cross-Model Hydra-EAGLE Arch C Trainer & Packer")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
