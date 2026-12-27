#!/usr/bin/env python3
"""Unit & end-to-end tests for `tools/pack_vision_jane.py` (all 3 ViT families + C++ round-trip)."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import pack_vision_jane as pvj


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write a valid safetensors file from `{name: (dtype_str, np_array_or_f32)}`."""
    header: dict[str, dict[str, object]] = {}
    chunks: list[bytes] = []
    cursor = 0
    for name in sorted(tensors.keys()):
        dt, arr = tensors[name]
        dt_u = dt.upper()
        if dt_u == "F32":
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        elif dt_u == "F16":
            raw = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
        elif dt_u == "BF16":
            raw = pvj.f32_to_bf16_bytes(arr)
        else:
            raise ValueError(f"Unsupported test dtype {dt}")
        header[name] = {
            "dtype": dt_u,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [cursor, cursor + len(raw)],
        }
        chunks.append(raw)
        cursor += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def _read_jane_tensors(path: Path) -> tuple[dict, dict[str, tuple[int, list[int], bytes]]]:
    raw = path.read_bytes()
    magic, ver, n_tens, dir_off, _, meta_off, meta_bytes, total_bytes = struct.unpack(
        pvj.HDR_FMT, raw[:pvj.HDR_SIZE]
    )
    assert magic == pvj.JANE_MAGIC and ver == 1 and total_bytes == len(raw)
    meta = json.loads(raw[meta_off:meta_off + meta_bytes].decode("utf-8"))
    out: dict[str, tuple[int, list[int], bytes]] = {}
    for i in range(n_tens):
        eoff = dir_off + i * pvj.ENT_SIZE
        nb, fmt, ndim, _, s0, s1, s2, s3, toff, nbytes, chk = struct.unpack(
            pvj.ENT_FMT, raw[eoff:eoff + pvj.ENT_SIZE]
        )
        name = nb.split(b"\x00", 1)[0].decode("utf-8")
        assert (toff % pvj.ALIGN) == 0
        payload = raw[toff:toff + nbytes]
        assert pvj.fnv1a_64(payload) == chk
        out[name] = (fmt, [s0, s1, s2, s3][:ndim], payload)
    return meta, out


def _make_muse_ckpt(ckpt_dir: Path, rng: np.random.Generator) -> dict[str, np.ndarray]:
    H, I, L, P, C, IMG, H_txt = 32, 64, 2, 4, 3, 16, 128
    n_pos = (IMG // P) ** 2
    cfg = {
        "model_type": "muse_vlm",
        "architectures": ["MuseForConditionalGeneration"],
        "image_token_id": 200010,
        "text_config": {"hidden_size": H_txt},
        "vision_config": {
            "model_type": "siglip_vision_model",
            "hidden_size": H,
            "intermediate_size": I,
            "num_hidden_layers": L,
            "num_attention_heads": 4,
            "patch_size": P,
            "image_size": IMG,
            "num_channels": C,
            "layer_norm_eps": 1e-6,
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    t: dict[str, tuple[str, np.ndarray]] = {}
    ref: dict[str, np.ndarray] = {}

    pe_w = rng.standard_normal((H, C, P, P)).astype(np.float32) * 0.1
    t["model.vision_tower.vision_model.embeddings.patch_embedding.weight"] = ("BF16", pe_w)
    t["model.vision_tower.vision_model.embeddings.patch_embedding.bias"] = ("F32", rng.standard_normal((H,)).astype(np.float32))
    t["model.vision_tower.vision_model.embeddings.position_embedding.weight"] = ("BF16", rng.standard_normal((n_pos, H)).astype(np.float32))
    for i in range(L):
        pfx = f"model.vision_tower.vision_model.encoder.layers.{i}."
        t[pfx + "layer_norm1.weight"] = ("F32", np.ones((H,), dtype=np.float32))
        t[pfx + "layer_norm1.bias"] = ("F32", np.zeros((H,), dtype=np.float32))
        q = rng.standard_normal((H, H)).astype(np.float32) * 0.1
        k = rng.standard_normal((H, H)).astype(np.float32) * 0.1
        v = rng.standard_normal((H, H)).astype(np.float32) * 0.1
        if i == 0:
            ref["qkv0"] = np.concatenate([q, k, v], axis=0)
        t[pfx + "self_attn.q_proj.weight"] = ("F32", q)
        t[pfx + "self_attn.k_proj.weight"] = ("F32", k)
        t[pfx + "self_attn.v_proj.weight"] = ("F32", v)
        t[pfx + "self_attn.q_proj.bias"] = ("F32", np.zeros((H,), dtype=np.float32))
        t[pfx + "self_attn.k_proj.bias"] = ("F32", np.zeros((H,), dtype=np.float32))
        t[pfx + "self_attn.v_proj.bias"] = ("F32", np.zeros((H,), dtype=np.float32))
        t[pfx + "self_attn.out_proj.weight"] = ("BF16", rng.standard_normal((H, H)).astype(np.float32) * 0.1)
        t[pfx + "self_attn.out_proj.bias"] = ("F32", np.zeros((H,), dtype=np.float32))
        t[pfx + "layer_norm2.weight"] = ("F32", np.ones((H,), dtype=np.float32))
        t[pfx + "layer_norm2.bias"] = ("F32", np.zeros((H,), dtype=np.float32))
        t[pfx + "mlp.fc1.weight"] = ("BF16", rng.standard_normal((I, H)).astype(np.float32) * 0.1)
        t[pfx + "mlp.fc1.bias"] = ("F32", np.zeros((I,), dtype=np.float32))
        t[pfx + "mlp.fc2.weight"] = ("BF16", rng.standard_normal((H, I)).astype(np.float32) * 0.1)
        t[pfx + "mlp.fc2.bias"] = ("F32", np.zeros((H,), dtype=np.float32))
    t["model.vision_tower.vision_model.post_layernorm.weight"] = ("F32", np.ones((H,), dtype=np.float32))
    t["model.vision_tower.vision_model.post_layernorm.bias"] = ("F32", np.zeros((H,), dtype=np.float32))
    t["model.vision_adapter.linear_1.weight"] = ("BF16", rng.standard_normal((H_txt, H)).astype(np.float32) * 0.1)
    t["model.vision_adapter.linear_1.bias"] = ("F32", np.zeros((H_txt,), dtype=np.float32))
    t["model.vision_adapter.linear_2.weight"] = ("BF16", rng.standard_normal((H_txt, H_txt)).astype(np.float32) * 0.1)
    t["model.vision_adapter.linear_2.bias"] = ("F32", np.zeros((H_txt,), dtype=np.float32))
    # Non-vision text tensor that must be cleanly skipped
    t["model.language_model.embed_tokens.weight"] = ("BF16", np.zeros((16, H_txt), dtype=np.float32))

    _write_safetensors(ckpt_dir / "model.safetensors", t)
    return ref


def _make_pixtral_ckpt(ckpt_dir: Path, rng: np.random.Generator) -> dict[str, np.ndarray]:
    H, I, L, P, C, IMG, H_txt = 32, 64, 2, 4, 3, 32, 96
    cfg = {
        "model_type": "mistral3",
        "architectures": ["Mistral3ForConditionalGeneration"],
        "image_token_index": 10,
        "spatial_merge_size": 2,
        "text_config": {"hidden_size": H_txt},
        "vision_config": {
            "model_type": "pixtral",
            "hidden_size": H,
            "intermediate_size": I,
            "num_hidden_layers": L,
            "num_attention_heads": 4,
            "patch_size": P,
            "image_size": IMG,
            "num_channels": C,
            "rope_theta": 10000.0,
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    t: dict[str, tuple[str, np.ndarray]] = {}
    ref: dict[str, np.ndarray] = {}

    t["model.vision_tower.patch_conv.weight"] = ("BF16", rng.standard_normal((H, C, P, P)).astype(np.float32) * 0.1)
    t["model.vision_tower.ln_pre.weight"] = ("F32", np.ones((H,), dtype=np.float32))
    for i in range(L):
        pfx = f"model.vision_tower.transformer.layers.{i}."
        t[pfx + "attention_norm.weight"] = ("F32", np.ones((H,), dtype=np.float32))
        t[pfx + "attention.q_proj.weight"] = ("BF16", rng.standard_normal((H, H)).astype(np.float32) * 0.1)
        t[pfx + "attention.k_proj.weight"] = ("BF16", rng.standard_normal((H, H)).astype(np.float32) * 0.1)
        t[pfx + "attention.v_proj.weight"] = ("BF16", rng.standard_normal((H, H)).astype(np.float32) * 0.1)
        t[pfx + "attention.o_proj.weight"] = ("BF16", rng.standard_normal((H, H)).astype(np.float32) * 0.1)
        t[pfx + "ffn_norm.weight"] = ("F32", np.ones((H,), dtype=np.float32))
        w1 = rng.standard_normal((I, H)).astype(np.float32) * 0.1
        w3 = rng.standard_normal((I, H)).astype(np.float32) * 0.1
        if i == 0:
            ref["gate_up0"] = np.concatenate([w1, w3], axis=0)
        t[pfx + "feed_forward.gate_proj.weight"] = ("F32", w1)
        t[pfx + "feed_forward.up_proj.weight"] = ("F32", w3)
        t[pfx + "feed_forward.down_proj.weight"] = ("BF16", rng.standard_normal((H, I)).astype(np.float32) * 0.1)

    t["model.multi_modal_projector.norm.weight"] = ("F32", np.ones((H,), dtype=np.float32))
    t["model.multi_modal_projector.patch_merger.merging_layer.weight"] = (
        "BF16",
        rng.standard_normal((H, H * 4)).astype(np.float32) * 0.1,
    )
    t["model.multi_modal_projector.linear_1.weight"] = ("BF16", rng.standard_normal((H_txt, H)).astype(np.float32) * 0.1)
    t["model.multi_modal_projector.linear_2.weight"] = ("BF16", rng.standard_normal((H_txt, H_txt)).astype(np.float32) * 0.1)

    _write_safetensors(ckpt_dir / "model-00001-of-00001.safetensors", t)
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in t}}),
        encoding="utf-8",
    )
    return ref


def _make_qwen_vl_ckpt(ckpt_dir: Path, rng: np.random.Generator) -> dict[str, np.ndarray]:
    H, I, L, P, C, Tp, S, H_txt = 32, 64, 2, 4, 3, 2, 2, 64
    M = H * S * S
    cfg = {
        "model_type": "qwen3_vl",
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "image_token_id": 151655,
        "text_config": {"hidden_size": H_txt},
        "vision_config": {
            "model_type": "qwen3_vl",
            "depth": L,
            "hidden_size": H,
            "intermediate_size": I,
            "num_heads": 4,
            "patch_size": P,
            "in_channels": C,
            "spatial_merge_size": S,
            "temporal_patch_size": Tp,
            "out_hidden_size": H_txt,
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (ckpt_dir / "preprocessor_config.json").write_text(
        json.dumps({"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "patch_size": P, "merge_size": S}),
        encoding="utf-8",
    )
    t: dict[str, tuple[str, np.ndarray]] = {}
    ref: dict[str, np.ndarray] = {}

    # 5D Conv3d [H, C, Tp, P, P] — verify exact temporal sum folding!
    pe5 = rng.standard_normal((H, C, Tp, P, P)).astype(np.float32) * 0.1
    ref["patch_embed_2d"] = pe5.sum(axis=2).reshape(H, C * P * P)
    t["model.visual.patch_embed.proj.weight"] = ("F32", pe5)
    t["model.visual.patch_embed.proj.bias"] = ("F32", rng.standard_normal((H,)).astype(np.float32))
    t["model.visual.pos_embed.weight"] = ("BF16", rng.standard_normal((16, H)).astype(np.float32) * 0.1)

    for i in range(L):
        pfx = f"model.visual.blocks.{i}."
        t[pfx + "norm1.weight"] = ("F32", np.ones((H,), dtype=np.float32))
        t[pfx + "norm1.bias"] = ("F32", np.zeros((H,), dtype=np.float32))
        t[pfx + "attn.qkv.weight"] = ("BF16", rng.standard_normal((3 * H, H)).astype(np.float32) * 0.1)
        t[pfx + "attn.qkv.bias"] = ("F32", np.zeros((3 * H,), dtype=np.float32))
        t[pfx + "attn.proj.weight"] = ("BF16", rng.standard_normal((H, H)).astype(np.float32) * 0.1)
        t[pfx + "attn.proj.bias"] = ("F32", np.zeros((H,), dtype=np.float32))
        t[pfx + "norm2.weight"] = ("F32", np.ones((H,), dtype=np.float32))
        t[pfx + "norm2.bias"] = ("F32", np.zeros((H,), dtype=np.float32))
        t[pfx + "mlp.linear_fc1.weight"] = ("BF16", rng.standard_normal((I, H)).astype(np.float32) * 0.1)
        t[pfx + "mlp.linear_fc1.bias"] = ("F32", np.zeros((I,), dtype=np.float32))
        t[pfx + "mlp.linear_fc2.weight"] = ("BF16", rng.standard_normal((H, I)).astype(np.float32) * 0.1)
        t[pfx + "mlp.linear_fc2.bias"] = ("F32", np.zeros((H,), dtype=np.float32))

    t["model.visual.merger.norm.weight"] = ("F32", np.ones((H,), dtype=np.float32))
    t["model.visual.merger.norm.bias"] = ("F32", np.zeros((H,), dtype=np.float32))
    t["model.visual.merger.linear_fc1.weight"] = ("BF16", rng.standard_normal((M, M)).astype(np.float32) * 0.1)
    t["model.visual.merger.linear_fc1.bias"] = ("F32", np.zeros((M,), dtype=np.float32))
    t["model.visual.merger.linear_fc2.weight"] = ("BF16", rng.standard_normal((H_txt, M)).astype(np.float32) * 0.1)
    t["model.visual.merger.linear_fc2.bias"] = ("F32", np.zeros((H_txt,), dtype=np.float32))
    # Deepstack auxiliary keys must be cleanly skipped
    t["model.visual.deepstack_merger_list.0.norm.weight"] = ("F32", np.ones((H,), dtype=np.float32))

    _write_safetensors(ckpt_dir / "model.safetensors", t)
    return ref


class TestPackVisionJane(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.rng = np.random.default_rng(20261227)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _maybe_run_cpp_verifier(self, jane_path: Path, arch: str, text_hidden: int) -> None:
        cpp_bin = os.environ.get("OPTC_TEST_VISION_SECTION_BIN", "").strip()
        if not cpp_bin:
            return
        proc = subprocess.run(
            [cpp_bin, "--verify-file", str(jane_path), arch, str(text_hidden)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"C++ VisionSectionReader verification failed for {arch}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_muse_vision_pack_dry_run_verify_and_qkv_fusion(self) -> None:
        ckpt = self.tmp_dir / "muse_ckpt"
        ckpt.mkdir()
        ref = _make_muse_ckpt(ckpt, self.rng)

        dr = pvj.pack_vision_jane(ckpt, arch="auto", dtype="bf16", dry_run=True)
        self.assertTrue(dr["dry_run"])
        self.assertEqual(dr["arch"], "muse_vision")
        self.assertEqual(dr["skipped_non_vision_count"], 1)

        out = self.tmp_dir / "muse_vision.jane"
        res = pvj.pack_vision_jane(ckpt, out_path=out, arch="auto", dtype="bf16", verify=True)
        self.assertTrue(res["verified"])
        self.assertEqual(res["arch"], "muse_vision")

        meta, tens = _read_jane_tensors(out)
        self.assertEqual(meta["section"], "vision")
        self.assertEqual(meta["vision_config"]["image_placeholder_token"], "<|image|>")
        fmt, shp, payload = tens["vision.blocks.0.attn.qkv.weight"]
        self.assertEqual(fmt, pvj.FMT_BF16)
        self.assertEqual(shp, [96, 32])
        got = pvj.bf16_bytes_to_f32(payload, (96, 32))
        self.assertLess(float(np.max(np.abs(got - ref["qkv0"]))), 5e-3)

        self._maybe_run_cpp_verifier(out, "muse_vision", 128)

    def test_pixtral_pack_fp16_verify_and_gate_up_fusion(self) -> None:
        ckpt = self.tmp_dir / "pixtral_ckpt"
        ckpt.mkdir()
        ref = _make_pixtral_ckpt(ckpt, self.rng)

        out = self.tmp_dir / "pixtral_vision.jane"
        res = pvj.pack_vision_jane(ckpt, out_path=out, arch="auto", dtype="fp16", verify=True)
        self.assertTrue(res["verified"])
        self.assertEqual(res["arch"], "pixtral")

        meta, tens = _read_jane_tensors(out)
        vc = meta["vision_config"]
        self.assertTrue(vc["use_rms_norm"])
        self.assertTrue(vc["use_swiglu"])
        self.assertTrue(vc["use_2d_rope"])
        self.assertFalse(vc["use_abs_pos_embed"])
        self.assertEqual(vc["image_placeholder_token"], "[IMG]")
        self.assertEqual(vc["weight_dtype"], "fp16")

        fmt, shp, payload = tens["vision.blocks.0.mlp.gate_up.weight"]
        self.assertEqual(fmt, pvj.FMT_FP16)
        self.assertEqual(shp, [128, 32])
        got = np.frombuffer(payload, dtype=np.float16).astype(np.float32).reshape(128, 32)
        self.assertLess(float(np.max(np.abs(got - ref["gate_up0"]))), 1e-3)
        self.assertIn("vision.projector.patch_merge.weight", tens)

        self._maybe_run_cpp_verifier(out, "pixtral", 96)

    def test_qwen_vl_pack_verify_and_conv3d_temporal_fold(self) -> None:
        ckpt = self.tmp_dir / "qwen_vl_ckpt"
        ckpt.mkdir()
        ref = _make_qwen_vl_ckpt(ckpt, self.rng)

        out = self.tmp_dir / "qwen_vl_vision.jane"
        res = pvj.pack_vision_jane(ckpt, out_path=out, arch="auto", dtype="bf16", verify=True)
        self.assertTrue(res["verified"])
        self.assertEqual(res["arch"], "qwen_vl")
        self.assertEqual(res["skipped_non_vision_count"], 1)  # deepstack skipped

        meta, tens = _read_jane_tensors(out)
        vc = meta["vision_config"]
        self.assertEqual(vc["spatial_merge_size"], 2)
        self.assertEqual(vc["temporal_patch_size"], 2)
        self.assertTrue(vc["use_2d_rope"])
        self.assertTrue(vc["use_abs_pos_embed"])
        self.assertEqual(vc["image_placeholder_token"], "<|image_pad|>")

        fmt, shp, payload = tens["vision.patch_embed.weight"]
        self.assertEqual(fmt, pvj.FMT_BF16)
        self.assertEqual(shp, [32, 48])
        got = pvj.bf16_bytes_to_f32(payload, (32, 48))
        self.assertLess(float(np.max(np.abs(got - ref["patch_embed_2d"]))), 5e-3)

        self._maybe_run_cpp_verifier(out, "qwen_vl", 64)

    def test_corrupt_checksum_fails_closed(self) -> None:
        ckpt = self.tmp_dir / "corrupt_ckpt"
        ckpt.mkdir()
        _make_qwen_vl_ckpt(ckpt, self.rng)
        out = self.tmp_dir / "corrupt_vision.jane"
        pvj.pack_vision_jane(ckpt, out_path=out, arch="qwen_vl", dtype="bf16", verify=True)

        data = bytearray(out.read_bytes())
        data[-16] ^= 0xFF
        out.write_bytes(bytes(data))
        with self.assertRaisesRegex(ValueError, "FNV-1a-64 mismatch"):
            pvj.verify_vision_jane(out)

    def test_unmapped_vision_key_fails_closed(self) -> None:
        ckpt = self.tmp_dir / "bad_key_ckpt"
        ckpt.mkdir()
        _make_muse_ckpt(ckpt, self.rng)
        _write_safetensors(
            ckpt / "extra.safetensors",
            {"model.vision_tower.mystery_layer.weight": ("F32", np.zeros((4, 4), dtype=np.float32))},
        )
        with self.assertRaisesRegex(ValueError, "Unmapped vision tensors"):
            pvj.pack_vision_jane(ckpt, arch="muse_vision", dry_run=True)

    def test_cli_entrypoint_dry_run_and_verify(self) -> None:
        ckpt = self.tmp_dir / "cli_ckpt"
        ckpt.mkdir()
        _make_qwen_vl_ckpt(ckpt, self.rng)
        out = self.tmp_dir / "cli_out.jane"

        rc_dr = pvj.main(["--ckpt-dir", str(ckpt), "--arch", "auto", "--dry-run"])
        self.assertEqual(rc_dr, 0)
        self.assertFalse(out.exists())

        rc_pk = pvj.main(["--ckpt-dir", str(ckpt), "--out", str(out), "--arch", "auto", "--dtype", "bf16", "--verify"])
        self.assertEqual(rc_pk, 0)
        self.assertTrue(out.is_file())

        rc_vf = pvj.main(["--verify", "--out", str(out)])
        self.assertEqual(rc_vf, 0)

    def test_shard_index_path_traversal_and_extension_rejected(self) -> None:
        outside = self.tmp_dir / "escape.safetensors"
        _write_safetensors(outside, {"x": ("F32", np.zeros((2,), dtype=np.float32))})

        # Relative traversal
        ckpt = self.tmp_dir / "trav_ckpt"
        ckpt.mkdir()
        (ckpt / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"x": "../escape.safetensors"}}),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "Path traversal"):
            pvj.SafetensorsIndex(ckpt)

        # Absolute path
        (ckpt / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"x": str(outside.resolve())}}),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "absolute"):
            pvj.SafetensorsIndex(ckpt)

        # Bad suffix
        (ckpt / "secret.txt").write_text("hi", encoding="utf-8")
        (ckpt / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"x": "secret.txt"}}),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "extension"):
            pvj.SafetensorsIndex(ckpt)

    def test_safetensors_header_bounds_and_config_finiteness_rejected(self) -> None:
        # Huge safetensors header length rejected
        ckpt = self.tmp_dir / "bad_st_hdr"
        ckpt.mkdir()
        (ckpt / "model.safetensors").write_bytes(struct.pack("<Q", 512 * 1024 * 1024) + b"{}")
        with self.assertRaisesRegex(ValueError, "Invalid safetensors header length"):
            pvj.SafetensorsIndex(ckpt)

        # Non-finite / non-positive config fields rejected
        base_vc = {
            "arch": "muse_vision",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "patch_size": 4,
            "image_size": 16,
            "in_channels": 3,
            "spatial_merge_size": 1,
            "temporal_patch_size": 1,
            "text_hidden_size": 64,
            "layer_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        }
        pvj._validate_vision_config_dict(base_vc)
        for field, bad_val in (
            ("layer_norm_eps", float("nan")),
            ("layer_norm_eps", 0.0),
            ("rope_theta", float("inf")),
            ("rope_theta", -1.0),
            ("mean", [float("nan"), 0.5, 0.5]),
            ("std", [0.5, float("inf"), 0.5]),
            ("image_size", 16384),
        ):
            bad_vc = dict(base_vc)
            bad_vc[field] = bad_val
            with self.assertRaises(ValueError, msg=f"{field}={bad_val!r} should fail"):
                pvj._validate_vision_config_dict(bad_vc)

    def test_verify_vision_jane_rejects_bad_ndim_predata_and_duplicate_names(self) -> None:
        ckpt = self.tmp_dir / "vf_ckpt"
        ckpt.mkdir()
        _make_muse_ckpt(ckpt, self.rng)
        out = self.tmp_dir / "vf_valid.jane"
        pvj.pack_vision_jane(ckpt, out_path=out, arch="muse_vision", dtype="bf16", verify=True)

        orig = out.read_bytes()
        magic, ver, nt, dir_off, data_off, meta_off, meta_b, total_b = struct.unpack(
            pvj.HDR_FMT, orig[:pvj.HDR_SIZE]
        )

        # 1) ndim == 0 rejected
        bad_ndim = bytearray(orig)
        nb, fmt, ndim, res, s0, s1, s2, s3, toff, nbytes, chk = struct.unpack(
            pvj.ENT_FMT, bad_ndim[dir_off:dir_off + pvj.ENT_SIZE]
        )
        bad_ndim[dir_off:dir_off + pvj.ENT_SIZE] = struct.pack(
            pvj.ENT_FMT, nb, fmt, 0, res, s0, s1, s2, s3, toff, nbytes, chk
        )
        p1 = self.tmp_dir / "bad_ndim.jane"
        p1.write_bytes(bytes(bad_ndim))
        with self.assertRaisesRegex(ValueError, "invalid ndim"):
            pvj.verify_vision_jane(p1)

        # 2) toff < data_off rejected
        bad_off = bytearray(orig)
        bad_off[dir_off:dir_off + pvj.ENT_SIZE] = struct.pack(
            pvj.ENT_FMT, nb, fmt, ndim, res, s0, s1, s2, s3, 0, nbytes, chk
        )
        p2 = self.tmp_dir / "bad_off.jane"
        p2.write_bytes(bytes(bad_off))
        with self.assertRaisesRegex(ValueError, "precedes data_offset"):
            pvj.verify_vision_jane(p2)

        # 3) duplicate tensor name rejected
        bad_dup = bytearray(orig)
        bad_dup[dir_off + pvj.ENT_SIZE:dir_off + 2 * pvj.ENT_SIZE] = bad_dup[dir_off:dir_off + pvj.ENT_SIZE]
        p3 = self.tmp_dir / "bad_dup.jane"
        p3.write_bytes(bytes(bad_dup))
        with self.assertRaisesRegex(ValueError, "Duplicate tensor name"):
            pvj.verify_vision_jane(p3)


if __name__ == "__main__":
    unittest.main()
