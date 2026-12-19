#!/usr/bin/env python3
"""Deterministic pure-NumPy 4-layer `muse_mini.jane` synthetic fixture generator.

Generates a ~2.3 MiB `.jane` v2 container (`JANEv001`, `schema_version=2`, `arch_family="dense_hybrid"`)
with exact canonical `Muse-Glimmer` kernel layouts consumed by `DenseHybridRunner` — ZERO PyTorch dependency!
Designed to be invoked on demand into a temporary/build path (never committed as a binary) for L2 GPU
`--smoke-self-test --model ... --tokenizer tests/fixtures/mini_muse_tokenizer.json`.

Design properties ensuring reliable L2 smoke self-tests (Checks 1–11 including Check 8 seed sensitivity,
Check 10 presence/frequency penalty sensitivity, and Check 11 10x CUDA Graph determinism):
  - Deterministic PRNG (`np.random.default_rng(seed)`).
  - Exact 4-layer `[SWA, SWA, SWA, GLOBAL_NOPE]` (`H=256, I=512, V=512, 4Q/2KV, D=128, swa_window=16`).
  - Exact canonical NVFP4 + pre-folded FP32 sandwich norms contract (`#142/#143/#144`).
  - `lm_head` populates printable ASCII (`32..126`) and ASCII BPE merge rows (`256..503`) with
    well-spread `N(0, 0.35^2)` weights (so post-`output_multiplier` & `20*tanh(x/20)` logits have
    healthy top-20 spread ~`[-3.5, +3.5]`) while zeroing control/non-ASCII byte rows (`0..31`,
    `127..255`) and Muse special-token rows (`504..511`), guaranteeing valid UTF-8 and zero premature EOS.
"""
from __future__ import annotations

import argparse
import json
import math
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


def generate_mini_muse_jane(
    out_path: Path,
    *,
    seed: int = 20261219,
    magic: bytes = po.JANE_MAGIC,
    verify: bool = False,
) -> dict[str, Any]:
    """Generates deterministic 4-layer `muse_mini.jane` with v2 metadata and returns summary info."""
    assert magic in po.VALID_MAGICS, f"Unsupported magic: {magic!r}"

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Exact `muse_mini` geometry matching Phase 1A contract
    n_layers = 4
    H = 256
    I = 512
    V = 512
    Hq = 4
    Hkv = 2
    D = 128
    swa_window = 16
    Cq = Hq * D   # 512
    Ckv = Hkv * D # 256
    layer_types = ["SWA", "SWA", "SWA", "GLOBAL_NOPE"]
    output_multiplier = 0.19611613513818404
    softcap = 20.0

    wr = po.OptcContainerWriter()
    counts = {"nvfp4": 0, "fp32_norm": 0}

    def randn(shape: tuple[int, ...], std: float) -> np.ndarray:
        return (rng.standard_normal(shape).astype(np.float32)) * np.float32(std)

    def add_fp32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        wr.add(name, po.FMT_FP32, list(a.shape), a.tobytes())
        counts["fp32_norm"] += 1

    def add_nvfp4(name: str, arr: np.ndarray) -> None:
        assert arr.ndim == 2 and arr.shape[1] % 16 == 0
        out_n, in_k = int(arr.shape[0]), int(arr.shape[1])
        q4, s1, s2 = pm.pack_nvfp4_2d_numpy(arr)
        wr.add(f"{name}.q4", po.FMT_NVFP4, [out_n, in_k // 16], q4)
        wr.add(f"{name}.s1", po.FMT_NVFP4, [out_n, in_k // 16], s1)
        wr.add(f"{name}.s2", po.FMT_FP32, [1], s2)
        counts["nvfp4"] += 1

    # 1) Top-level RAW un-normed NVFP4 embeddings, standard-w FP32 final norm, and NVFP4 LM head
    add_nvfp4("embed_tokens", randn((V, H), 0.18))
    add_fp32("final_norm.weight", np.ones((H,), dtype=np.float32))

    # LM Head: printable ASCII (32..126) + ASCII BPE merges (256..503) populated;
    # control/non-ASCII bytes (0..31, 127..255) and Muse special tokens (504..511) exact zero!
    lm_w = np.zeros((V, H), dtype=np.float32)
    lm_w[32:127, :] = randn((95, H), 0.35)
    lm_w[256:504, :] = randn((248, H), 0.35)
    add_nvfp4("lm_head", lm_w)

    # 2) 4 Layers: L0..2 = SWA-16 (RoPE theta=500000), L3 = GLOBAL_NOPE
    for li in range(n_layers):
        op = f"layers.{li}"
        # Lock #2: Pre-folded FP32 (1.0f + small_w) for all 4 sandwich norms
        for nm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            add_fp32(f"{op}.{nm}.weight", (np.float32(1.0) + randn((H,), 0.03)).astype(np.float32))

        # Lock #1: Fused `[Q, K, V, Gate]` + `o_proj`, fused `[Gate, Up]` + `down_proj`
        add_nvfp4(f"{op}.attn.qkv_gate", randn((2 * Cq + 2 * Ckv, H), 0.05))
        add_nvfp4(f"{op}.attn.o_proj", randn((H, Cq), 0.05))
        add_nvfp4(f"{op}.mlp.gate_up", randn((2 * I, H), 0.05))
        add_nvfp4(f"{op}.mlp.down_proj", randn((H, I), 0.05))

    model_shape_v2 = pm.build_muse_v2_model_shape_meta(
        name="Muse-Glimmer-Mini-4L",
        n_layers=n_layers,
        hidden_size=H,
        dense_intermediate=I,
        vocab_size=V,
        qsa_q_heads=Hq,
        qsa_kv_heads=Hkv,
        qsa_head_dim=D,
        swa_window=swa_window,
        layer_types=layer_types,
        rope_rot_dim=D,
        rope_theta=500000.0,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        sandwich_norms=True,
        embed_norm_scaleless=True,
        qk_scale_factor=3.87,
        output_multiplier=output_multiplier,
        final_logit_softcapping=softcap,
        bos_token_id=504,
        pad_token_id=508,
        eos_token_ids=[505, 507],
        tap_layers=[0, 1, 2, 3],
        dense_quant=po.FMT_NVFP4,
        lm_head_quant=po.FMT_NVFP4,
    )

    meta = {
        "arch": "muse_glimmer_mini",
        "optc_version": 1,
        "schema_version": 2,
        "arch_family": "dense_hybrid",
        "tokenizer_type": "muse_bpe",
        "chat_template": "muse",
        "n_layers": n_layers,
        "hidden_size": H,
        "vocab_size": V,
        "dense_fmt": "nvfp4",
        "dense_quant": po.FMT_NVFP4,
        "lm_head_quant": po.FMT_NVFP4,
        "embed_quant": po.FMT_NVFP4,
        "default_arena_bytes": 128 * 1024 * 1024,
        "default_max_ctx": 512,
        "counts": counts,
        "model_shape": model_shape_v2,
    }

    wr.write(out_path, meta, magic=magic)
    size_bytes = out_path.stat().st_size
    elapsed = time.perf_counter() - t0

    if verify:
        verify_mini_muse_jane_file(out_path)

    print(
        f"[GEN_MINI_MUSE] Generated {out_path} ({size_bytes / (1024 * 1024):.2f} MiB, "
        f"{len(wr.items)} tensors, schema_version=2, magic={magic.decode('ascii')}) in {elapsed:.2f}s",
        flush=True,
    )
    return {"path": str(out_path), "size_bytes": size_bytes, "n_tensors": len(wr.items), "meta": meta}


def verify_mini_muse_jane_file(path: Path) -> None:
    """Reads back `muse_mini.jane` and verifies header, alignment, checksums, v2 meta, and softcapped logits."""
    raw = path.read_bytes()
    hdr_fmt = "<8sIIQQQQQ"
    ent_fmt = "<128sBBH4IQQQ"
    hdr_sz = struct.calcsize(hdr_fmt)
    ent_sz = struct.calcsize(ent_fmt)

    magic, ver, n_tens, dir_off, data_off, meta_off, meta_bytes, total_bytes = struct.unpack(hdr_fmt, raw[:hdr_sz])
    assert magic in po.VALID_MAGICS, f"Bad magic: {magic!r}"
    assert ver == 1 and total_bytes == len(raw)
    assert meta_off % po.ALIGN == 0 and dir_off % po.ALIGN == 0 and data_off % po.ALIGN == 0

    meta = json.loads(raw[meta_off : meta_off + meta_bytes].decode("utf-8"))
    assert meta["schema_version"] == 2
    assert meta["arch_family"] == "dense_hybrid"
    assert meta["tokenizer_type"] == "muse_bpe"
    assert meta["chat_template"] == "muse"
    ms = meta["model_shape"]
    assert ms["n_layers"] == 4 and ms["hidden_size"] == 256 and ms["dense_intermediate"] == 512 and ms["vocab_size"] == 512
    assert ms["layer_types"] == ["SWA", "SWA", "SWA", "GLOBAL_NOPE"]
    assert ms["qsa_q_heads"] == 4 and ms["qsa_kv_heads"] == 2 and ms["qsa_head_dim"] == 128
    assert ms["swa_window"] == 16 and ms["sandwich_norms"] is True and ms["embed_norm_scaleless"] is True
    assert abs(ms["rms_norm_eps"] - 1e-5) < 1e-9 and abs(ms["post_norm_eps"] - 1e-8) < 1e-12
    assert abs(ms["qk_scale_factor"] - 3.87) < 1e-4
    assert abs(ms["final_logit_softcapping"] - 20.0) < 1e-4
    assert ms["bos_token_id"] == 504 and ms["pad_token_id"] == 508 and ms["eos_token_ids"] == [505, 507]

    names: dict[str, tuple[int, list[int], bytes]] = {}
    for i in range(n_tens):
        nb, fmt, ndim, _, s0, s1, s2, s3, off, nbytes, chk = struct.unpack(
            ent_fmt, raw[dir_off + i * ent_sz : dir_off + (i + 1) * ent_sz]
        )
        name = nb.split(b"\x00", 1)[0].decode("utf-8")
        assert off % po.ALIGN == 0
        payload = raw[off : off + nbytes]
        if chk != 0:
            assert po.fnv1a_64(payload) == chk, f"FNV-1a mismatch for {name}"
        names[name] = (fmt, [s0, s1, s2, s3][:ndim], payload)

    required = [
        "embed_tokens.q4", "embed_tokens.s1", "embed_tokens.s2",
        "final_norm.weight",
        "lm_head.q4", "lm_head.s1", "lm_head.s2",
        "layers.0.input_layernorm.weight",
        "layers.0.post_attention_layernorm.weight",
        "layers.0.pre_feedforward_layernorm.weight",
        "layers.0.post_feedforward_layernorm.weight",
        "layers.0.attn.qkv_gate.q4",
        "layers.0.attn.o_proj.q4",
        "layers.0.mlp.gate_up.q4",
        "layers.3.mlp.down_proj.q4",
    ]
    for rk in required:
        assert rk in names, f"Missing required tensor: {rk}"

    # Verify dequantized NVFP4 lm_head + Muse output_multiplier + tanh softcap logit spread!
    lm_deq = pm.dequant_nvfp4_2d_numpy(names["lm_head.q4"][2], names["lm_head.s1"][2], names["lm_head.s2"][2], 512, 256)
    assert np.all(np.isfinite(lm_deq)), "Non-finite dequantized lm_head weights"
    assert np.all(lm_deq[504:512] == 0.0), "Muse special token rows (504..511) must dequantize to exact 0.0"

    rng_chk = np.random.default_rng(777)
    x = rng_chk.standard_normal(256).astype(np.float32)
    x = x / np.sqrt(np.mean(x * x))
    raw_logits = lm_deq @ x
    logits = 20.0 * np.tanh((raw_logits * ms["output_multiplier"]) / 20.0)
    top20 = np.argsort(-logits)[:20]
    assert all((32 <= t < 127) or (256 <= t < 504) for t in top20), f"Non-printable token in top-20: {top20}"
    assert float(logits[top20[0]]) > 1.0, f"Degenerate max logit: {logits[top20[0]]}"
    assert float(np.std(logits[top20])) > 0.08, f"Collapsed top-20 spread: {np.std(logits[top20])}"
    assert np.all(logits[504:512] == 0.0), "Special token logits must be 0.0"

    print(
        f"[PASS] Verified {path} ({n_tens} tensors, max_logit={float(logits[top20[0]]):.2f}, "
        f"top20_std={float(np.std(logits[top20])):.3f}, all checksums/alignment/v2-meta OK)",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate deterministic 4L muse_mini.jane fixture (pure NumPy)")
    ap.add_argument("--output", type=Path, default=None, help="Output .jane path (e.g. build/test_tmp/muse_mini.jane)")
    ap.add_argument("--seed", type=int, default=20261219, help="Deterministic PRNG seed")
    ap.add_argument("--magic", choices=["JANEv001", "OPTCv001"], default="JANEv001", help="Container magic header")
    ap.add_argument("--verify", action="store_true", help="Read back and verify generated container")
    ap.add_argument("--self-test", action="store_true", help="Generate in temp dir and run full verification")
    args = ap.parse_args()

    if args.self_test:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "muse_mini.jane"
            generate_mini_muse_jane(p, seed=args.seed, magic=args.magic.encode("ascii"), verify=True)
        return 0
    if args.output is None:
        ap.print_help()
        return 2
    generate_mini_muse_jane(args.output, seed=args.seed, magic=args.magic.encode("ascii"), verify=args.verify)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
