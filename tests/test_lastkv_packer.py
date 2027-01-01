"""Pytest suite for `tools/pack_lastkv_jane.py` (4-Model Streaming LastKV Packer & Validator)."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import pack_lastkv_jane as plk  # noqa: E402


def _write_mini_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Minimal zero-dependency safetensors writer for tests (F32)."""
    hdr: dict[str, dict] = {}
    blobs: list[bytes] = []
    cursor = 0
    for k, arr in tensors.items():
        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        hdr[k] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [cursor, cursor + len(raw)]}
        blobs.append(raw)
        cursor += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


def test_builtin_self_test() -> None:
    plk.run_self_test()


@pytest.mark.parametrize(
    "preset,donors,xhdual,use_dyn,rank,mode,chunk,sink",
    [
        ("qwen4", [27], True, True, 128, "sliding_1c", 2048, 1024),
        ("qwen4", [3], False, False, 0, "sliding_1c", 0, 0),
        ("flash_next", [35], True, True, 128, "sliding_1c", 2048, 1024),  # Tests >2MB DynQ/O FNV-1a-64!
        ("flash_next", [15, 31, 47], True, False, 0, "blend", 1024, 512),
        ("muse", [35], True, True, 64, "sliding_1c", 2048, 1024),         # Muse GLOBAL_NOPE <128, 0> xhdual+DynQ/O!
        ("muse", [19, 39], False, False, 0, "sliding_1c", 2048, 1024),    # Muse GLOBAL_NOPE <128, 0> per-head!
        ("nano", [27], False, False, 0, "sliding_1c", 2048, 1024),
        ("nano", [3, 22], False, False, 0, "sliding_1c_blend_1c", 1024, 512),
    ],
)
def test_4model_sidecar_and_safetensors_roundtrip(
    tmp_path: Path,
    preset: str,
    donors: list[int],
    xhdual: bool,
    use_dyn: bool,
    rank: int,
    mode: str,
    chunk: int,
    sink: int,
) -> None:
    ms = plk.flagship_model_preset(preset)
    attn_layers = [i for i, lt in enumerate(ms["layer_types"]) if lt in plk.LASTKV_ATTN_LAYER_TYPES]
    c2d = {str(li): next((d for d in donors if d >= li), donors[-1]) for li in attn_layers if li not in donors}
    lkv = {
        "enabled": True,
        "chunk_size": chunk,
        "sink_tokens": sink,
        "prev_chunk_mode": mode,
        "keep_own_indexer": (int(ms.get("idx_n_heads", 0)) > 0),
        "use_cross_head_dual_donor": xhdual,
        "use_dyn_adapter": use_dyn,
        "dyn_rank": rank,
        "donor_layers": sorted(donors),
        "consumer_to_donor": c2d,
    }
    alphas, ak, av = plk._make_synthetic_alphas(ms, lkv, seed=42)
    sf_path = tmp_path / f"{preset}_alphas.safetensors"
    _write_mini_safetensors(sf_path, alphas)
    loaded = plk.load_alphas_streaming(sf_path)
    assert set(loaded.keys()) == set(alphas.keys())

    out_jane = tmp_path / f"{preset}_sidecar.jane"
    rep = plk.write_sidecar_lastkv_jane(out_jane, ms, lkv, loaded, ak, av)
    ver = plk.verify_lastkv_jane(out_jane, verify_checksums=True)
    assert ver["verified_lastkv_tensors"] == rep["lastkv_tensors_added"]
    assert ver["head_dim"] == int(ms["qsa_head_dim"])
    expected_eff_rope = 0 if preset in ("muse", "nano") else 64
    assert ver["eff_rope_rot_dim"] == expected_eff_rope

    # Verify Nano preset emits valid layer_top_k (10 on MOE layers, 0 on DENSE/NONE layers)
    if preset == "nano":
        assert ms["layer_ffn_types"].count("MOE") == sum(1 for k in ms["layer_top_k"] if k == 10)
        assert all(k == (10 if ft == "MOE" else 0) for k, ft in zip(ms["layer_top_k"], ms["layer_ffn_types"]))


def test_hf_config_extraction_qwen4_preview() -> None:
    hf_cfg = {
        "text_config": {
            "lastkv_donor_layers": [27],
            "lastkv_consumer_to_donor": {"3": 27, "7": 27, "11": 27, "31": 27},
            "lastkv_chunk_size": 2048,
            "lastkv_sink_tokens": 1024,
            "lastkv_prev_chunk_mode": "sliding_1c",
            "lastkv_keep_own_indexer": True,
            "lastkv_use_cross_head_dual_donor": True,
            "lastkv_use_dyn_adapter": True,
            "lastkv_dyn_rank": 128,
        }
    }
    lkv = plk.extract_lastkv_config(hf_cfg)
    ms = plk.flagship_model_preset("qwen4")
    plk.validate_lastkv_config(ms, lkv)
    assert lkv["donor_layers"] == [27]
    assert lkv["dyn_rank"] == 128


def test_per_layer_export_and_idempotent_retrofit_and_inplace_guard(tmp_path: Path) -> None:
    ms = plk.flagship_model_preset("nano")
    lkv = {
        "enabled": True,
        "chunk_size": 2048,
        "sink_tokens": 1024,
        "prev_chunk_mode": "sliding_1c",
        "keep_own_indexer": True,
        "use_cross_head_dual_donor": False,
        "use_dyn_adapter": False,
        "dyn_rank": 0,
        "donor_layers": [27],
        "consumer_to_donor": {"3": 27, "7": 27, "36": 27},
    }
    rng = np.random.default_rng(7)
    per_layer_alphas = {}
    for c in (3, 7, 36):
        per_layer_alphas[f"layers.{c}.qsa.lastkv.mk_nope"] = rng.standard_normal((1, 256, 256)).astype(np.float32) * 0.05
        per_layer_alphas[f"layers.{c}.qsa.lastkv.mv"] = rng.standard_normal((1, 256, 256)).astype(np.float32) * 0.05

    side1 = tmp_path / "nano_v1.jane"
    side2 = tmp_path / "nano_v2.jane"
    plk.write_sidecar_lastkv_jane(side1, ms, lkv, per_layer_alphas)

    # In-place overwrite must fail closed!
    with pytest.raises(ValueError, match="same file"):
        plk.stream_retrofit_lastkv_jane(side1, side1, lkv, per_layer_alphas)

    # chunk_bytes <= 0 must fail closed!
    with pytest.raises(ValueError, match="chunk_bytes"):
        plk.stream_retrofit_lastkv_jane(side1, side2, lkv, per_layer_alphas, chunk_bytes=0)

    # Re-retrofitting replaces old .qsa.lastkv.* cleanly without duplicating entries
    rep = plk.stream_retrofit_lastkv_jane(side1, side2, lkv, per_layer_alphas, chunk_bytes=1024)
    assert rep["base_tensors_streamed"] == 0
    assert rep["lastkv_tensors_added"] == 6
    ver = plk.verify_lastkv_jane(side2, verify_checksums=True)
    assert ver["verified_lastkv_tensors"] == 6


def test_fail_closed_validation_errors(tmp_path: Path) -> None:
    # 1. Full-RoPE <128,128> QSA with use_dyn_adapter=True (nope_dim == 0) must fail
    q4_r128 = dict(plk.flagship_model_preset("qwen4"))
    q4_r128["qsa_head_dim"] = 128
    q4_r128["rope_rot_dim"] = 128
    bad_r128 = {
        "enabled": True,
        "chunk_size": 2048,
        "sink_tokens": 1024,
        "prev_chunk_mode": "sliding_1c",
        "keep_own_indexer": True,
        "use_cross_head_dual_donor": True,
        "use_dyn_adapter": True,
        "dyn_rank": 64,
        "donor_layers": [27],
        "consumer_to_donor": {"3": 27},
    }
    with pytest.raises(ValueError, match="nope_dim"):
        plk.validate_lastkv_config(q4_r128, bad_r128)

    # 2. Nano Hkv=1 with use_cross_head_dual_donor=True must fail
    nano = plk.flagship_model_preset("nano")
    bad_nano = {
        "enabled": True,
        "chunk_size": 2048,
        "sink_tokens": 1024,
        "prev_chunk_mode": "sliding_1c",
        "keep_own_indexer": True,
        "use_cross_head_dual_donor": True,
        "use_dyn_adapter": False,
        "dyn_rank": 0,
        "donor_layers": [27],
        "consumer_to_donor": {"3": 27},
    }
    with pytest.raises(ValueError, match="qsa_kv_heads == 2"):
        plk.validate_lastkv_config(nano, bad_nano)

    # 3. NaN weight must fail closed
    q4 = plk.flagship_model_preset("qwen4")
    lkv_q4 = {
        "enabled": True,
        "chunk_size": 2048,
        "sink_tokens": 1024,
        "prev_chunk_mode": "sliding_1c",
        "keep_own_indexer": True,
        "use_cross_head_dual_donor": False,
        "use_dyn_adapter": False,
        "dyn_rank": 0,
        "donor_layers": [27],
        "consumer_to_donor": {"3": 27},
    }
    alphas, ak, av = plk._make_synthetic_alphas(q4, lkv_q4)
    alphas["blend_params.mv"][0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        plk.build_packed_lastkv_tensors(q4, lkv_q4, alphas, ak, av)

    # 4. Unknown blend_params key must fail closed
    alphas_unk, ak, av = plk._make_synthetic_alphas(q4, lkv_q4)
    alphas_unk["blend_params.typo_extra"] = np.zeros((1, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="Unrecognized LastKV"):
        plk.build_packed_lastkv_tensors(q4, lkv_q4, alphas_unk, ak, av)

    # 5. Unsupported (head_dim, rope_rot) tuple must fail
    bad_ms = dict(q4)
    bad_ms["qsa_head_dim"] = 128
    bad_ms["rope_rot_dim"] = 64
    with pytest.raises(ValueError, match="Unsupported LastKV"):
        plk.validate_lastkv_config(bad_ms, lkv_q4)

    # 6. Corrupted directory offset in .jane must fail closed in read_jane_index
    bad_jane = tmp_path / "corrupt.jane"
    bad_jane.write_bytes(struct.pack(plk.HDR_FMT, plk.MAGIC_JANE, 1, 1, 999999, 999999, 256, 2, plk.HDR_SIZE))
    with pytest.raises(ValueError, match="Invalid metadata range|Invalid directory range"):
        plk.read_jane_index(bad_jane)


def test_bmm_permutation_exactness() -> None:
    """Verify NumPy pre-permutation matches exact algebraic dual projections."""
    rng = np.random.default_rng(99)
    for h_kv, nope_d, d in ((2, 192, 256), (2, 128, 128)):
        q_nope = rng.standard_normal((h_kv, nope_d)).astype(np.float32)
        mk_raw = rng.standard_normal((h_kv * nope_d, h_kv * nope_d)).astype(np.float32)
        mk_bmm = plk.permute_xhdual_mk_nope_numpy(mk_raw, h_kv, nope_d)
        for o_kv in range(h_kv):
            got = q_nope[o_kv] @ mk_bmm[o_kv]
            ref = q_nope[o_kv] @ mk_raw[:, o_kv * nope_d:(o_kv + 1) * nope_d].T
            np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

        oh = rng.standard_normal((h_kv * d,)).astype(np.float32)
        mv_raw = rng.standard_normal((h_kv * d, h_kv * d)).astype(np.float32)
        mv_bmm = plk.permute_xhdual_mv_numpy(mv_raw, h_kv, d)
        for o_kv in range(h_kv):
            got = oh @ mv_bmm[o_kv]
            ref = oh @ mv_raw[:, o_kv * d:(o_kv + 1) * d]
            np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
