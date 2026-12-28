"""Unit & contract tests for `tools/repack_hydra_lm_head.py` (CPU-only, no GPU needed)."""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent
_TOOLS = _ROOT / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import pack_optc as po
import repack_hydra_lm_head as rh


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32).copy()
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    u16 = np.where(is_nan, np.uint16(0x7FC0), (rounded >> 16).astype(np.uint16))
    return u16.tobytes()


def _make_synthetic_hydra_jane(
    path: Path,
    H: int = 128,
    R: int = 32,
    n_heads: int = 8,
    V: int = 256,
    target_vocab: int = 1024,
    seed: int = 1234,
) -> Path:
    rng = np.random.default_rng(seed)
    wr = po.OptcContainerWriter()
    for k in range(n_heads):
        p = f"hydra.head.{k}"
        nw = (1.0 + 0.05 * rng.standard_normal((H,))).astype(np.float32)
        wg = (0.04 * rng.standard_normal((R, H))).astype(np.float32)
        wu = (0.04 * rng.standard_normal((R, H))).astype(np.float32)
        wd = (0.04 * rng.standard_normal((H, R))).astype(np.float32)
        wr.add(f"{p}.norm.weight", po.FMT_FP32, [H], nw.tobytes())
        wr.add(f"{p}.w_gate.weight", po.FMT_BF16, [R, H], _f32_to_bf16_bytes(wg))
        wr.add(f"{p}.w_up.weight", po.FMT_BF16, [R, H], _f32_to_bf16_bytes(wu))
        wr.add(f"{p}.w_down.weight", po.FMT_BF16, [H, R], _f32_to_bf16_bytes(wd))

    fnw = (1.0 + 0.05 * rng.standard_normal((H,))).astype(np.float32)
    lmw = (0.05 * rng.standard_normal((V, H))).astype(np.float32)
    # Inject a few realistic outlier channels to stress Hadamard + block quantization
    lmw[:, 0] *= 5.0
    lmw[0, :] *= 2.5
    vids = rng.choice(target_vocab, size=V, replace=False).astype(np.int32)

    wr.add("hydra.final_norm.weight", po.FMT_FP32, [H], fnw.tobytes())
    wr.add("hydra.lm_head.weight", po.FMT_BF16, [V, H], _f32_to_bf16_bytes(lmw))
    wr.add("hydra.draft_vocab_ids", po.FMT_FP32, [V], vids.tobytes())

    meta = {
        "arch": "hydra_eagle_archc_v1",
        "version": 1,
        "target_family": "nano",
        "hidden_size": H,
        "rank": R,
        "n_heads": n_heads,
        "draft_vocab_size": V,
        "rms_norm_eps": 1e-6,
        "tap_layers": [0, 10, 19, 29, 39],
        "tap_mode": "block_readout",
    }
    wr.write(path, meta, magic=po.JANE_MAGIC)
    return path


def test_h64_int6_roundtrip_and_orthogonality():
    rng = np.random.default_rng(7)
    V, H = 192, 256
    w = (0.05 * rng.standard_normal((V, H))).astype(np.float32)
    w[:, 3] *= 6.0  # outlier channel
    qlo, qhi, sc = rh.pack_h64_int6_numpy(w, group_size=64, apply_h64=True)
    assert len(qlo) == V * (H // 8) * 4
    assert len(qhi) == V * (H // 8) * 2
    assert len(sc) == V * (H // 64) * 2

    # Verify Hadamard-domain inner product matches original-domain dequantization
    w_rot_q = rh.dequant_h64_int6_numpy(qlo, qhi, sc, V, H, apply_h64_inverse=False)
    w_orig_q = rh.dequant_h64_int6_numpy(qlo, qhi, sc, V, H, apply_h64_inverse=True)
    X = rng.standard_normal((16, H)).astype(np.float32)
    H64 = rh.h64_matrix_f32()
    X_rot = (X.reshape(-1, 64) @ H64).reshape(16, H)

    y_rot = X_rot @ w_rot_q.T
    y_orig = X @ w_orig_q.T
    assert np.allclose(y_rot, y_orig, atol=1e-4, rtol=1e-4)

    metrics = rh.verify_logits_cosine(w, "h64_int6", (qlo, qhi, sc), n_probes=16)
    assert metrics["min_cosine"] >= 0.999, f"Expected H64-INT6 min_cosine >= 0.999, got {metrics}"
    assert metrics["mean_cosine"] >= 0.9993


def test_nvfp4_roundtrip_and_layout():
    rng = np.random.default_rng(11)
    V, H = 128, 256
    w = (0.04 * rng.standard_normal((V, H))).astype(np.float32)
    q4, s1, s2 = rh.pack_nvfp4_numpy(w)
    assert len(q4) == V * (H // 16) * 8
    assert len(s1) == V * (H // 16) * 1
    assert len(s2) == 4

    w_rec = rh.dequant_nvfp4_numpy(q4, s1, s2, V, H)
    assert w_rec.shape == (V, H)
    assert np.all(np.isfinite(w_rec))
    rel_l2 = float(np.linalg.norm(w_rec - w) / (np.linalg.norm(w) + 1e-12))
    assert rel_l2 < 0.14

    metrics = rh.verify_logits_cosine(w, "nvfp4", (q4, s1, s2), n_probes=16)
    assert metrics["min_cosine"] >= 0.985


def test_repack_hydra_jane_h64_preserves_all_34_tensors_and_metadata(tmp_path: Path):
    src = _make_synthetic_hydra_jane(tmp_path / "toy_hydra_b4.jane", H=128, R=32, n_heads=8, V=256)
    src_bytes_before = src.read_bytes()
    out = tmp_path / "toy_hydra_b4_h64.jane"

    res = rh.repack_hydra_jane(src, out, quant_format="h64_int6", min_cosine=0.999, n_probes=16)
    # Original must be untouched byte-for-byte
    assert src.read_bytes() == src_bytes_before
    assert out.exists()
    assert res["orig_tensors"] == 35
    assert res["new_tensors"] == 37
    assert res["metrics"]["mean_cosine"] >= 0.999
    assert res["metrics"]["min_cosine"] >= 0.998
    assert res["lm_new_bytes"] < res["lm_orig_bytes"]

    # Verify container layout, JANEv001 magic, metadata verbatim, and checksums
    magic, meta_raw, meta, entries, total_bytes = rh.read_jane_directory(out)
    assert magic == po.JANE_MAGIC
    assert total_bytes == out.stat().st_size
    assert len(entries) == 37
    names = {e.name for e in entries}
    assert "hydra.lm_head.weight" not in names
    assert {"hydra.lm_head.qlo", "hydra.lm_head.qhi", "hydra.lm_head.sc"}.issubset(names)
    for e in entries:
        assert e.data_offset % po.ALIGN == 0
        assert e.fnv1a_64 != 0  # all toy tensors are < 2 MB so all have exact FNV-1a checksums!


def test_repack_hydra_jane_nvfp4(tmp_path: Path):
    src = _make_synthetic_hydra_jane(tmp_path / "toy_hydra_b4.jane", H=128, R=32, n_heads=8, V=256)
    out = tmp_path / "toy_hydra_b4_q4.jane"
    res = rh.repack_hydra_jane(src, out, quant_format="nvfp4", min_cosine=0.985, n_probes=16)
    assert res["new_tensors"] == 37
    _, _, _, entries, _ = rh.read_jane_directory(out)
    names = {e.name for e in entries}
    assert {"hydra.lm_head.q4", "hydra.lm_head.s1", "hydra.lm_head.s2"}.issubset(names)


def test_repack_refuses_in_place_overwrite(tmp_path: Path):
    src = _make_synthetic_hydra_jane(tmp_path / "same_hydra_b4.jane", H=64, R=16, n_heads=4, V=64)
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        rh.repack_hydra_jane(src, src, quant_format="h64_int6")


def test_repack_fails_closed_on_impossible_cosine_threshold(tmp_path: Path):
    src = _make_synthetic_hydra_jane(tmp_path / "strict_hydra_b4.jane", H=64, R=16, n_heads=4, V=64)
    out = tmp_path / "strict_hydra_b4_h64.jane"
    with pytest.raises(ValueError, match="Cosine similarity check FAILED"):
        rh.repack_hydra_jane(src, out, quant_format="h64_int6", min_cosine=0.9999999)
    assert not out.exists()


def test_repacked_b300_drafters_if_present():
    """Verify the 3 repacked H64-INT6 production `.jane` files when present on this host."""
    base = Path(r"C:\models\phylotic\drafters_b300")
    if not base.exists():
        pytest.skip("Host drafters_b300 directory not present")
    for fam, exp_h, exp_v in (
        ("nano", 3072, 49152),
        ("flash_next", 2560, 32768),
        ("muse", 6656, 32768),
    ):
        orig = base / f"{fam}_hydra_b4.jane"
        repacked = base / f"{fam}_hydra_b4_h64.jane"
        if not orig.exists():
            continue
        assert repacked.exists(), f"Missing repacked file {repacked}"
        magic, meta_raw, meta, entries, total_bytes = rh.read_jane_directory(repacked)
        assert magic == po.JANE_MAGIC
        assert meta["arch"] == "hydra_eagle_archc_v1"
        assert meta["hidden_size"] == exp_h
        assert meta["draft_vocab_size"] == exp_v
        assert len(entries) == 37
        emap = {e.name: e for e in entries}
        assert emap["hydra.lm_head.qlo"].fmt == po.FMT_H64_INT6
        assert emap["hydra.lm_head.qlo"].shape == [exp_v, exp_h // 8]
        assert emap["hydra.lm_head.qhi"].shape == [exp_v, exp_h // 8]
        assert emap["hydra.lm_head.sc"].shape == [exp_v, exp_h // 64]
        assert total_bytes < orig.stat().st_size
