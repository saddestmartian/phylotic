#!/usr/bin/env python3
"""Deterministic pure-NumPy 2-layer `muse_mini_dflash2.jane` synthetic DFlash-2 fixture generator.

Generates a ~1.2 MiB `.jane` v2 drafter container (`JANEv001`, `schema_version=2`, `arch_family="muse_dflash2"`)
matching `muse_mini.jane` (`H=256, I=512, V=512, 4Q/2KV, D=128, swa_window=16, block_size=16, mask_token_id=505,
target_layer_ids=[0,1,2,3], conv_kernel_size=2, conv_group_size=16, selector_rank=32, selector_top_k=16`) —
with ZERO PyTorch dependency!

Designed to be invoked on demand into a temporary/build path (never committed as a binary) for L2 GPU
Lossless Speculation Parity Gate (`muse_mini.jane` plain `T=1` greedy == `muse_mini.jane + --drafter muse_mini_dflash2.jane`).
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import pack_muse_jane as pm
import pack_optc as po


def _fit_dflash2_alignment(
    e_mask: np.ndarray,
    head_w: np.ndarray,
    align_transitions: Path,
    V: int,
    R: int,
    top_k: int,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes `(final_norm, hidden_projection, pred_cb, succ_cb)` so DFlash-2 proposes calibrated
    multi-token transitions (`0 < accepted < drafted`) against a target mini checkpoint."""
    data = json.loads(align_transitions.read_text(encoding="utf-8"))
    raw_pairs = data.get("transitions", [])
    keep_frac = float(data.get("keep_fraction", 0.55))
    counts_by_prev: dict[int, dict[int, int]] = {}
    for pair in raw_pairs:
        if len(pair) != 2:
            continue
        p, n = int(pair[0]), int(pair[1])
        if 0 <= p < V and 0 <= n < V:
            d = counts_by_prev.setdefault(p, {})
            d[n] = d.get(n, 0) + 1
    best: list[tuple[int, int, int]] = []
    for p, d in counts_by_prev.items():
        nxt, cnt = max(d.items(), key=lambda kv: (kv[1], -kv[0]))
        best.append((cnt, p, nxt))
    best.sort(key=lambda x: (-x[0], x[1]))
    n_keep = max(1, min(len(best), int(round(len(best) * keep_frac))))
    kept = [(p, n) for _, p, n in best[:n_keep]]

    tcnt: dict[int, int] = {}
    for _, n in kept:
        tcnt[n] = tcnt.get(n, 0) + 1
    max_s = min(top_k - 2, R, 14)
    s_toks = [tok for tok, _ in sorted(tcnt.items(), key=lambda kv: (-kv[1], kv[0]))[:max_s]]
    s_map = {tok: k for k, tok in enumerate(s_toks)}

    H = int(e_mask.shape[0])
    e_rms = (e_mask / np.sqrt(float(np.mean(e_mask * e_mask)) + eps)).astype(np.float32)
    v_dir = np.linalg.lstsq(head_w[s_toks].astype(np.float32), np.ones((len(s_toks),), dtype=np.float32), rcond=None)[0].astype(np.float32)
    safe_e = np.where(np.abs(e_rms) > 0.2, e_rms, np.where(e_rms >= 0.0, 0.2, -0.2)).astype(np.float32)
    final_norm = np.clip(v_dir / safe_e, -8.0, 8.0).astype(np.float32)

    z_vec = (v_dir / (float(np.dot(v_dir, v_dir)) + 1e-6)).astype(np.float32)
    h_proj = np.zeros((R, H), dtype=np.float32)
    for k in range(len(s_toks)):
        h_proj[k, :] = z_vec
    pred_cb = np.zeros((V, R), dtype=np.float32)
    succ_cb = np.zeros((V, R), dtype=np.float32)
    for tok, k in s_map.items():
        succ_cb[tok, k] = 4.0
    for p, n in kept:
        if n in s_map:
            pred_cb[p, s_map[n]] = 4.0
    return final_norm, h_proj, pred_cb, succ_cb


def generate_mini_muse_dflash2(
    out_path: Path,
    *,
    seed: int = 20261220,
    magic: bytes = po.JANE_MAGIC,
    mask_token_id: int = 505,
    verify: bool = False,
    target_jane: Path | None = None,
    align_transitions: Path | None = None,
) -> dict[str, Any]:
    """Generates deterministic 2-layer `muse_mini_dflash2.jane` matching `muse_mini.jane`."""
    assert magic in po.VALID_MAGICS, f"Unsupported magic: {magic!r}"

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    n_layers = 2
    H = 256
    I = 512
    V = 512
    Hq = 4
    Hkv = 2
    D = 128
    swa_window = 16
    rope_theta = 500000.0
    rms_norm_eps = 1e-5
    block_size = 16
    target_layer_ids = [0, 1, 2, 3]
    conv_kernel_size = 2
    conv_group_size = 16
    selector_rank = 32
    selector_top_k = 16

    Cq = Hq * D
    Ckv = Hkv * D
    n_taps = len(target_layer_ids)
    kp_rows = 4 * (H // conv_group_size)  # 64

    wr = po.OptcContainerWriter()
    counts = {"nvfp4": 0, "bf16": 0, "fp32_norm": 0}

    def randn(shape: tuple[int, ...], std: float) -> np.ndarray:
        return (rng.standard_normal(shape).astype(np.float32)) * np.float32(std)

    def add_fp32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        wr.add(name, po.FMT_FP32, list(a.shape), a.tobytes())
        counts["fp32_norm"] += 1

    def add_bf16(name: str, arr: np.ndarray) -> None:
        wr.add(name, po.FMT_BF16, list(arr.shape), pm._f32_to_bf16_bytes(arr))
        counts["bf16"] += 1

    def add_nvfp4(name: str, arr: np.ndarray) -> None:
        assert arr.ndim == 2 and arr.shape[1] % 16 == 0
        out_n, in_k = int(arr.shape[0]), int(arr.shape[1])
        q4, s1, s2 = pm.pack_nvfp4_2d_numpy(arr)
        wr.add(f"{name}.q4", po.FMT_NVFP4, [out_n, in_k // 16], q4)
        wr.add(f"{name}.s1", po.FMT_NVFP4, [out_n, in_k // 16], s1)
        wr.add(f"{name}.s2", po.FMT_FP32, [1], s2)
        counts["nvfp4"] += 1

    align_tuple = None
    if target_jane is not None and align_transitions is not None:
        _, tgt_tens = pm._read_jane_tensors(target_jane)
        emb_w = pm.dequant_nvfp4_2d_numpy(
            tgt_tens["embed_tokens.q4"][2], tgt_tens["embed_tokens.s1"][2], tgt_tens["embed_tokens.s2"][2], V, H
        )
        lm_w = pm.dequant_nvfp4_2d_numpy(
            tgt_tens["lm_head.q4"][2], tgt_tens["lm_head.s1"][2], tgt_tens["lm_head.s2"][2], V, H
        )
        align_tuple = _fit_dflash2_alignment(
            emb_w[mask_token_id], lm_w, align_transitions, V, selector_rank, selector_top_k, eps=rms_norm_eps
        )

    # 1) Tap fusion + standard-w FP32 top-level norms (NO +1.0!)
    add_nvfp4("fc", randn((H, n_taps * H), 0.04))
    add_fp32("hidden_norm.weight", (np.float32(1.0) + randn((H,), 0.05)).astype(np.float32))
    if align_tuple is not None:
        add_fp32("final_norm.weight", align_tuple[0])
    else:
        add_fp32("final_norm.weight", (np.float32(1.0) + randn((H,), 0.05)).astype(np.float32))

    # 2) 2 Non-Causal SWA-16 Draft Layers
    out_std = 0.001 if align_tuple is not None else 0.05
    kp_std = 0.001 if align_tuple is not None else 0.02
    for li in range(n_layers):
        op = f"layers.{li}"
        add_fp32(f"{op}.input_layernorm.weight", (np.float32(1.0) + randn((H,), 0.05)).astype(np.float32))
        add_fp32(f"{op}.post_attention_layernorm.weight", (np.float32(1.0) + randn((H,), 0.05)).astype(np.float32))
        add_fp32(f"{op}.self_attn.q_norm.weight", (np.float32(1.0) + randn((D,), 0.05)).astype(np.float32))
        add_fp32(f"{op}.self_attn.k_norm.weight", (np.float32(1.0) + randn((D,), 0.05)).astype(np.float32))

        add_nvfp4(f"{op}.self_attn.qkv", randn((Cq + 2 * Ckv, H), 0.05))
        add_nvfp4(f"{op}.self_attn.o_proj", randn((H, Cq), out_std))
        add_nvfp4(f"{op}.mlp.gate_up", randn((2 * I, H), 0.05))
        add_nvfp4(f"{op}.mlp.down_proj", randn((H, I), out_std))

        # 2-tap grouped dynamic convs: identity-like current tap (tap=0 ~1.0), small prev tap (tap=1)
        for conv_nm in ("attention_conv", "mlp_conv"):
            if align_tuple is not None:
                bk = np.zeros((2, 2, H), dtype=np.float32)
                bk[:, 0, :] = 1.0
            else:
                bk = randn((2, 2, H), 0.05)
                bk[:, 0, :] += np.float32(1.0)
            add_bf16(f"{op}.{conv_nm}.base_kernel", bk)
            add_bf16(f"{op}.{conv_nm}.kernel_projection", randn((kp_rows, H), kp_std))

    # 3) Bilinear CandidateSelector (BF16)
    if align_tuple is not None:
        add_bf16("candidate_selector.hidden_projection", align_tuple[1])
        add_bf16("candidate_selector.predecessor_codebook", align_tuple[2])
        add_bf16("candidate_selector.successor_codebook", align_tuple[3])
    else:
        add_bf16("candidate_selector.hidden_projection", randn((selector_rank, H), 0.04))
        add_bf16("candidate_selector.predecessor_codebook", randn((V, selector_rank), 0.04))
        add_bf16("candidate_selector.successor_codebook", randn((V, selector_rank), 0.04))

    meta = {
        "name": "Muse-Glimmer-Mini-DFlash2-2L",
        "arch": "muse_dflash2",
        "optc_version": 1,
        "schema_version": 2,
        "arch_family": "muse_dflash2",
        "dense_fmt": "nvfp4",
        "dense_quant": po.FMT_NVFP4,
        "n_layers": n_layers,
        "hidden_size": H,
        "intermediate_size": I,
        "vocab_size": V,
        "q_heads": Hq,
        "kv_heads": Hkv,
        "head_dim": D,
        "swa_window": swa_window,
        "rope_theta": rope_theta,
        "rms_norm_eps": rms_norm_eps,
        "block_size": block_size,
        "mask_token_id": int(mask_token_id),
        "target_layer_ids": target_layer_ids,
        "conv_kernel_size": conv_kernel_size,
        "conv_group_size": conv_group_size,
        "selector_rank": selector_rank,
        "selector_top_k": selector_top_k,
        "counts": counts,
    }

    wr.write(out_path, meta, magic=magic)
    size_bytes = out_path.stat().st_size
    elapsed = time.perf_counter() - t0

    if verify:
        verify_mini_muse_dflash2_file(out_path, expected_mask_id=mask_token_id)

    print(
        f"[GEN_MINI_DFLASH2] Generated {out_path} ({size_bytes / (1024 * 1024):.2f} MiB, "
        f"{len(wr.items)} tensors, schema_version=2, magic={magic.decode('ascii')}) in {elapsed:.2f}s",
        flush=True,
    )
    return {"path": str(out_path), "size_bytes": size_bytes, "n_tensors": len(wr.items), "meta": meta}


def verify_mini_muse_dflash2_file(path: Path, expected_mask_id: int = 505) -> None:
    """Reads back `muse_mini_dflash2.jane` and verifies header, checksums, v2 metadata, and tensor shapes."""
    meta, tens = pm._read_jane_tensors(path)
    assert meta["schema_version"] == 2
    assert meta["arch_family"] == "muse_dflash2"
    assert meta["n_layers"] == 2 and meta["hidden_size"] == 256 and meta["intermediate_size"] == 512
    assert meta["vocab_size"] == 512 and meta["q_heads"] == 4 and meta["kv_heads"] == 2 and meta["head_dim"] == 128
    assert meta["swa_window"] == 16 and abs(meta["rope_theta"] - 500000.0) < 1e-3
    assert abs(meta["rms_norm_eps"] - 1e-5) < 1e-9
    assert meta["block_size"] == 16 and meta["mask_token_id"] == expected_mask_id
    assert meta["target_layer_ids"] == [0, 1, 2, 3]
    assert meta["conv_kernel_size"] == 2 and meta["conv_group_size"] == 16
    assert meta["selector_rank"] == 32 and meta["selector_top_k"] == 16
    assert len(tens) == 8 + 20 * 2, f"Expected 48 tensors, got {len(tens)}"

    expected_shapes = {
        "fc.q4": (po.FMT_NVFP4, [256, 64]),
        "fc.s1": (po.FMT_NVFP4, [256, 64]),
        "fc.s2": (po.FMT_FP32, [1]),
        "hidden_norm.weight": (po.FMT_FP32, [256]),
        "final_norm.weight": (po.FMT_FP32, [256]),
        "layers.0.input_layernorm.weight": (po.FMT_FP32, [256]),
        "layers.0.post_attention_layernorm.weight": (po.FMT_FP32, [256]),
        "layers.0.self_attn.q_norm.weight": (po.FMT_FP32, [128]),
        "layers.0.self_attn.k_norm.weight": (po.FMT_FP32, [128]),
        "layers.0.self_attn.qkv.q4": (po.FMT_NVFP4, [1024, 16]),
        "layers.0.self_attn.o_proj.q4": (po.FMT_NVFP4, [256, 32]),
        "layers.0.mlp.gate_up.q4": (po.FMT_NVFP4, [1024, 16]),
        "layers.0.mlp.down_proj.q4": (po.FMT_NVFP4, [256, 32]),
        "layers.0.attention_conv.base_kernel": (po.FMT_BF16, [2, 2, 256]),
        "layers.0.attention_conv.kernel_projection": (po.FMT_BF16, [64, 256]),
        "layers.1.mlp_conv.base_kernel": (po.FMT_BF16, [2, 2, 256]),
        "layers.1.mlp_conv.kernel_projection": (po.FMT_BF16, [64, 256]),
        "candidate_selector.hidden_projection": (po.FMT_BF16, [32, 256]),
        "candidate_selector.predecessor_codebook": (po.FMT_BF16, [512, 32]),
        "candidate_selector.successor_codebook": (po.FMT_BF16, [512, 32]),
    }
    for name, (exp_fmt, exp_sh) in expected_shapes.items():
        assert name in tens, f"Missing required tensor: {name}"
        fmt, sh, payload = tens[name]
        assert fmt == exp_fmt and sh == exp_sh, f"{name}: got (fmt={fmt}, sh={sh}) != ({exp_fmt}, {exp_sh})"
        assert len(payload) > 0

    fc_deq = pm.dequant_nvfp4_2d_numpy(tens["fc.q4"][2], tens["fc.s1"][2], tens["fc.s2"][2], 256, 1024)
    assert np.all(np.isfinite(fc_deq)) and float(np.std(fc_deq)) > 0.01

    print(f"[PASS] Verified {path} ({len(tens)} tensors, all DFlash-2 checksums/shapes/v2-meta OK)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate deterministic 2L muse_mini_dflash2.jane fixture (pure NumPy)")
    ap.add_argument("--output", type=Path, default=None, help="Output .jane path (e.g. build/test_tmp/muse_mini_dflash2.jane)")
    ap.add_argument("--seed", type=int, default=20261220, help="Deterministic PRNG seed")
    ap.add_argument("--magic", choices=["JANEv001", "OPTCv001"], default="JANEv001", help="Container magic header")
    ap.add_argument("--mask-token-id", type=int, default=505, help="Mask token ID in mini vocab")
    ap.add_argument("--target-jane", type=Path, default=None, help="Optional target mini .jane for transition alignment")
    ap.add_argument("--align-transitions", type=Path, default=None, help="Optional JSON transitions [[prev, next], ...]")
    ap.add_argument("--verify", action="store_true", help="Read back and verify generated container")
    ap.add_argument("--self-test", action="store_true", help="Generate in temp dir and run full verification")
    args = ap.parse_args()

    if args.self_test:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "muse_mini_dflash2.jane"
            generate_mini_muse_dflash2(
                p, seed=args.seed, magic=args.magic.encode("ascii"), mask_token_id=args.mask_token_id, verify=True
            )
        return 0
    if args.output is None:
        ap.print_help()
        return 2
    generate_mini_muse_dflash2(
        args.output,
        seed=args.seed,
        magic=args.magic.encode("ascii"),
        mask_token_id=args.mask_token_id,
        verify=args.verify,
        target_jane=args.target_jane,
        align_transitions=args.align_transitions,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
