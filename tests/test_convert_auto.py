#!/usr/bin/env python3
"""Comprehensive pure-CPU unit, dry-run, real-CLI-flag, and verification tests for `tools/convert_auto.py`."""
from __future__ import annotations

import hashlib
import io
import json
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import convert_auto as ca


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> None:
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    cursor = 0
    payloads: list[bytes] = []
    for key, (dtype, shape, raw) in tensors.items():
        header[key] = {"dtype": dtype, "shape": list(shape), "data_offsets": [cursor, cursor + len(raw)]}
        payloads.append(raw)
        cursor += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for p in payloads:
            fh.write(p)


def _write_mock_jane(
    path: Path,
    *,
    magic: bytes = ca.JANE_MAGIC,
    metadata: dict[str, Any] | None = None,
    tensors: list[tuple[str, int, list[int], bytes]] | None = None,
) -> None:
    meta_obj = metadata if metadata is not None else {"arch": "mock_arch", "arch_family": "dense_hybrid", "schema_version": 2}
    meta_bytes = json.dumps(meta_obj, separators=(",", ":")).encode("utf-8")
    tlist = tensors if tensors is not None else [("layers.0.norm.weight", 1, [4], b"\x00" * 16)]

    meta_off = ca.align_up(ca.JANE_HDR_SIZE, 256)
    dir_off = ca.align_up(meta_off + len(meta_bytes), 256)
    data_off = ca.align_up(dir_off + len(tlist) * ca.JANE_ENT_SIZE, 256)

    offsets: list[int] = []
    cursor = data_off
    for _, _, _, raw in tlist:
        offsets.append(cursor)
        cursor = ca.align_up(cursor + len(raw), 256)
    total_bytes = cursor

    buf = bytearray(total_bytes)
    hdr = struct.pack(
        ca.JANE_HDR_FMT,
        magic,
        1,
        len(tlist),
        dir_off,
        data_off,
        meta_off,
        len(meta_bytes),
        total_bytes,
    )
    buf[0 : len(hdr)] = hdr
    buf[meta_off : meta_off + len(meta_bytes)] = meta_bytes
    for idx, ((name, fmt, shape, raw), off) in enumerate(zip(tlist, offsets)):
        sh4 = (shape + [0, 0, 0, 0])[:4]
        ent = struct.pack(
            ca.JANE_ENT_FMT,
            name.encode("utf-8").ljust(128, b"\x00"),
            fmt,
            len(shape),
            0,
            sh4[0],
            sh4[1],
            sh4[2],
            sh4[3],
            off,
            len(raw),
            ca.fnv1a_64(raw),
        )
        e_start = dir_off + idx * ca.JANE_ENT_SIZE
        buf[e_start : e_start + ca.JANE_ENT_SIZE] = ent
        buf[off : off + len(raw)] = raw

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def _write_mock_opdf11(path: Path) -> None:
    total_rows = 16
    sm_off = 4096
    sm_bytes = total_rows * 64
    sb_off = 8192
    sb_bytes = 8
    rl_off = 12288
    rl_bytes = total_rows
    exp_off = 16384
    exp_bytes = 32
    exp_pad_bytes = exp_bytes + 16
    pre_crc = struct.pack(
        "<8sIIIIQQQif3q16q16q16BQQQQQQQQQ",
        ca.OPDF11_MAGIC,
        1,
        0,
        128,
        1,
        total_rows,
        total_rows,
        1,
        248044,
        1.0,
        1, 2, 3,
        *([1] * 16),
        *([0] * 16),
        *([4] * 16),
        sm_off,
        sm_bytes,
        sb_off,
        sb_bytes,
        rl_off,
        rl_bytes,
        exp_off,
        exp_bytes,
        exp_pad_bytes,
    )
    crc = ca.fnv1a_64(pre_crc)
    hdr = pre_crc + struct.pack("<Q80s", crc, b"\x00" * 80)
    assert len(hdr) == ca.OPDF11_HDR_SIZE
    total_sz = exp_off + exp_pad_bytes
    buf = bytearray(total_sz)
    buf[: len(hdr)] = hdr
    path.write_bytes(bytes(buf))


def _write_mock_opng3(path: Path) -> None:
    total_rows = 16
    row_bytes = 62
    data_off = 8192
    data_bytes = total_rows * row_bytes
    hb_off = 512
    hb_bytes = 16 * 160 * 2
    pre_crc = struct.pack(
        "<8s8I2i6Q3q16q16q",
        ca.OPNG3_MAGIC,
        1,
        0,
        3,
        160,
        row_bytes,
        16,
        1,
        ca.MUL1_CODEBOOK_MAGIC,
        248044,
        3,
        total_rows,
        total_rows,
        data_off,
        data_bytes,
        hb_off,
        hb_bytes,
        1, 2, 3,
        *([1] * 16),
        *([0] * 16),
    )
    crc = ca.fnv1a_64(pre_crc)
    hdr = pre_crc + struct.pack("<Q128s", crc, b"\x00" * 128)
    assert len(hdr) == ca.OPNG3_HDR_SIZE
    total_sz = ca.align_up(data_off + data_bytes, ca.SECTOR_ALIGN)
    buf = bytearray(total_sz)
    buf[: len(hdr)] = hdr
    path.write_bytes(bytes(buf))


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        rc = ca.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _extract_packer_help_flags(packer_name: str) -> set[str]:
    packer_path = TOOLS_DIR / packer_name
    proc = subprocess.run(
        [sys.executable, str(packer_path), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    combined = proc.stdout + "\n" + proc.stderr
    return set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", combined))


def _extract_argv_flags(argv: list[str]) -> list[str]:
    # Skip [python, script_path]
    return [tok.split("=", 1)[0] for tok in argv[2:] if tok.startswith("--")]


class TestConvertAutoDetection(unittest.TestCase):
    def test_all_four_target_families_and_quant_formats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1a) Qwen4-35B-A3B BF16 -> qwen4_mdd / pack_jane.py
            q4_bf16 = root / "qwen4_bf16"
            q4_bf16.mkdir()
            (q4_bf16 / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Qwen4ExpForConditionalGeneration"],
                        "model_type": "qwen4_exp",
                        "torch_dtype": "bfloat16",
                        "text_config": {
                            "num_hidden_layers": 40,
                            "hidden_size": 2048,
                            "num_experts": 256,
                            "hc_count": 4,
                            "linear_num_key_heads": 16,
                        },
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(
                q4_bf16 / "model.safetensors",
                {"model.language_model.embed_tokens.weight": ("BF16", [16, 64], b"\x00" * (16 * 64 * 2))},
            )
            plan_q4 = ca.build_conversion_plan(
                input_path=q4_bf16, out_path=root / "q4.jane", fmt="fp8_e4m3", device="cpu"
            )
            self.assertEqual(plan_q4["family"], "qwen4_mdd")
            self.assertEqual(plan_q4["role"], "target")
            self.assertEqual(plan_q4["source_format"], "bf16")
            self.assertEqual(plan_q4["packer"], "pack_jane.py")
            self.assertIn("--ckpt-dir", plan_q4["argv"])
            self.assertIn("--dense-fmt", plan_q4["argv"])
            self.assertIn("fp8_e4m3", plan_q4["argv"])

            # 1b) Qwen4 ModelOpt NVFP4 (via safetensors weight_scale + weight_scale_2) -> qwen4_mdd
            q4_nv = root / "qwen4_nvfp4"
            q4_nv.mkdir()
            (q4_nv / "config.json").write_text((q4_bf16 / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
            _write_safetensors(
                q4_nv / "model.safetensors",
                {
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": ("U8", [16, 32], b"\x00" * 512),
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale": ("F8_E4M3", [16, 4], b"\x00" * 64),
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2": ("F32", [1], b"\x00" * 4),
                },
            )
            plan_q4_nv = ca.build_conversion_plan(input_path=q4_nv, out_path=root / "q4_nv.jane")
            self.assertEqual(plan_q4_nv["family"], "qwen4_mdd")
            self.assertEqual(plan_q4_nv["source_format"], "modelopt_nvfp4")

            # 1c) Existing Qwen4 `.jane` container -> qwen4_mdd optimize-optc mode
            q4_existing = root / "existing_q4.jane"
            _write_mock_jane(q4_existing, magic=ca.OPTC_MAGIC, metadata={"arch": "qwen4_35b_a3b", "arch_family": "qwen4_exp"})
            plan_q4_opt = ca.build_conversion_plan(input_path=q4_existing, out_path=root / "q4_opt.jane")
            self.assertEqual(plan_q4_opt["family"], "qwen4_mdd")
            self.assertTrue(plan_q4_opt["detection"]["optimize_optc"])
            self.assertIn("--optimize-optc", plan_q4_opt["argv"])

            # 2a) Muse-Glimmer ModelOpt NVFP4 -> dense_hybrid / pack_muse_jane.py
            muse_nv = root / "muse_nvfp4"
            muse_nv.mkdir()
            (muse_nv / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "muse_glimmer",
                        "architectures": ["MuseGlimmerForConditionalGeneration"],
                        "quantization_config": {"quant_algo": "NVFP4"},
                        "text_config": {
                            "model_type": "muse_glimmer_text",
                            "num_hidden_layers": 52,
                            "hidden_size": 6656,
                            "sliding_window": 2048,
                            "qk_scale_factor": 3.87,
                            "final_logit_softcapping": 20.0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            plan_muse = ca.build_conversion_plan(
                input_path=muse_nv, out_path=root / "muse.jane", fmt="nvfp4", device="cpu"
            )
            self.assertEqual(plan_muse["family"], "dense_hybrid")
            self.assertEqual(plan_muse["role"], "target")
            self.assertEqual(plan_muse["source_format"], "modelopt_nvfp4")
            self.assertEqual(plan_muse["packer"], "pack_muse_jane.py")
            self.assertIn("--lm-head-quant", plan_muse["argv"])

            # 2b) Muse-Glimmer BF16 -> dense_hybrid / pack_muse_jane.py
            muse_bf = root / "muse_bf16"
            muse_bf.mkdir()
            (muse_bf / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "muse_glimmer",
                        "architectures": ["MuseGlimmerForConditionalGeneration"],
                        "torch_dtype": "bfloat16",
                        "text_config": {"num_hidden_layers": 52, "hidden_size": 6656},
                    }
                ),
                encoding="utf-8",
            )
            plan_muse_bf = ca.build_conversion_plan(input_path=muse_bf, out_path=root / "muse_bf.jane")
            self.assertEqual(plan_muse_bf["family"], "dense_hybrid")
            self.assertEqual(plan_muse_bf["source_format"], "bf16")

            # 3) Mistral 5 Nano EXL3 -> nemochonk_latent_moe / pack_nemochonk_exl3_jane.py
            nano_exl3 = root / "nano_exl3"
            nano_exl3.mkdir()
            (nano_exl3 / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["NemoChonkForConditionalGeneration"],
                        "quantization_config": {"quant_method": "exl3", "codebook": "mul1", "bits": 2.12},
                        "text_config": {
                            "num_hidden_layers": 4,
                            "hybrid_layer_pattern": "M-M*EME",
                            "hidden_size": 3072,
                            "moe_expert_latent_dim": 768,
                            "wide_residual_num_streams": 3,
                        },
                    }
                ),
                encoding="utf-8",
            )
            plan_nano = ca.build_conversion_plan(input_path=nano_exl3, out_path=root / "nano.jane")
            self.assertEqual(plan_nano["family"], "nemochonk_latent_moe")
            self.assertEqual(plan_nano["role"], "target")
            self.assertEqual(plan_nano["source_format"], "exl3_mul1")
            self.assertEqual(plan_nano["packer"], "pack_nemochonk_exl3_jane.py")
            self.assertIn("--ckpt-dir", plan_nano["argv"])
            self.assertIn("--out", plan_nano["argv"])

            # 4a) Qwen 3.8 Flash-Next EXL3 (via quantization_config) -> flash_next_exl3
            fn_qc = root / "flash_next_qc"
            fn_qc.mkdir()
            (fn_qc / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Qwen4ExpForConditionalGeneration"],
                        "model_type": "qwen4_exp",
                        "quantization_config": {"quant_method": "exl3", "codebook": "mul1"},
                        "text_config": {
                            "num_hidden_layers": 48,
                            "hidden_size": 2560,
                            "num_experts": 512,
                            "hc_count": 4,
                            "linear_num_key_heads": 16,
                        },
                    }
                ),
                encoding="utf-8",
            )
            plan_fn = ca.build_conversion_plan(
                input_path=fn_qc, out_path=root / "fn.jane", ple_out=root / "fn.ple"
            )
            self.assertEqual(plan_fn["family"], "flash_next_exl3")
            self.assertEqual(plan_fn["role"], "target")
            self.assertEqual(plan_fn["source_format"], "exl3_mul1")
            self.assertEqual(plan_fn["packer"], "pack_flash_next_exl3_jane.py")
            self.assertIn("--input", plan_fn["argv"])
            self.assertIn("--output", plan_fn["argv"])
            self.assertIn("--ple-out", plan_fn["argv"])
            self.assertEqual(len(plan_fn["outputs"]), 2)

            # 4b) Flash-Next EXL3 detected strictly via safetensors `.trellis`/`.suh`/`.mul1` keys (no quantization_config!)
            fn_st = root / "flash_next_st"
            fn_st.mkdir()
            (fn_st / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Qwen4ExpForConditionalGeneration"],
                        "model_type": "qwen4_exp",
                        "text_config": {"num_hidden_layers": 4, "hidden_size": 256, "num_experts": 8},
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(
                fn_st / "model-00001-of-00001.safetensors",
                {
                    "lm_head.trellis": ("I16", [16, 32, 64], b"\x00" * (16 * 32 * 64 * 2)),
                    "lm_head.suh": ("F16", [256], b"\x00" * 512),
                    "lm_head.svh": ("F16", [512], b"\x00" * 1024),
                    "lm_head.mul1": ("I32", [], struct.pack("<I", ca.MUL1_CODEBOOK_MAGIC)),
                },
            )
            plan_fn_st = ca.build_conversion_plan(input_path=fn_st, out_path=root / "fn_st.jane")
            self.assertEqual(plan_fn_st["family"], "flash_next_exl3")
            self.assertEqual(plan_fn_st["source_format"], "exl3_mul1")

    def test_all_four_drafters_auto_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1) Qwen4 DMTP (with auto-discovered sibling MTP-T1 safetensors)
            dmtp_dir = root / "dmtp_ckpt"
            dmtp_dir.mkdir()
            mtp_file = root / "qwen4-mtp-t1.safetensors"
            _write_safetensors(mtp_file, {"mtp.fc_embedding.weight": ("BF16", [16, 16], b"\x00" * 512)})
            (dmtp_dir / "config.json").write_text(
                json.dumps(
                    {
                        "hidden_size": 2048,
                        "num_hidden_layers": 5,
                        "dflash_config": {
                            "block_size": 16,
                            "known_prefix_tokens": 2,
                            "scored_query_slots": list(range(1, 15)),
                            "mask_token_id": 248280,
                            "target_layer_ids": [0, 10, 20, 30, 39],
                            "feature_source": "post_next_hc_mix",
                            "full_attention_layer_ids": [4],
                        },
                    }
                ),
                encoding="utf-8",
            )
            plan_dmtp = ca.build_conversion_plan(input_path=dmtp_dir, out_path=root / "dmtp.jane", fmt="mxf4_1t")
            self.assertEqual(plan_dmtp["family"], "dmtp")
            self.assertEqual(plan_dmtp["role"], "drafter")
            self.assertEqual(plan_dmtp["packer"], "pack_drafter_dmtp.py")
            self.assertTrue(plan_dmtp["input_validation"]["ok"])
            self.assertIn("--mtp-path", plan_dmtp["argv"])
            self.assertIn(str(mtp_file), plan_dmtp["argv"])
            self.assertIn("--dmtp-dir", plan_dmtp["argv"])

            # 1b) DMTP without MTP file fails closed on execution (not dry-run)
            mtp_file.unlink()
            plan_dmtp_missing = ca.build_conversion_plan(input_path=dmtp_dir, out_path=root / "dmtp2.jane")
            self.assertEqual(plan_dmtp_missing["family"], "dmtp")
            self.assertFalse(plan_dmtp_missing["input_validation"]["ok"])
            self.assertIn("--mtp-path", plan_dmtp_missing["input_validation"]["missing_required"])
            rc, _out, err = _run_cli(["--auto", str(dmtp_dir), "--out", str(root / "dmtp2.jane")])
            self.assertEqual(rc, 2)
            self.assertIn("--mtp-path", err)

            # 2) Muse DFlash-2
            muse_df = root / "muse_dflash2"
            muse_df.mkdir()
            (muse_df / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["DFlash2DraftModel"],
                        "model_type": "qwen3",
                        "hidden_size": 6656,
                        "vocab_size": 202048,
                        "rope_parameters": {"rope_theta": 500000.0},
                        "dflash_config": {
                            "block_size": 16,
                            "mask_token_id": 201818,
                            "target_layer_ids": [1, 13, 25, 37, 49],
                            "conv_kernel_size": 2,
                            "selector_top_k": 16,
                        },
                    }
                ),
                encoding="utf-8",
            )
            plan_mdf = ca.build_conversion_plan(input_path=muse_df, out_path=root / "muse_df.jane")
            self.assertEqual(plan_mdf["family"], "muse_dflash2")
            self.assertEqual(plan_mdf["role"], "drafter")
            self.assertEqual(plan_mdf["packer"], "pack_muse_dflash2.py")

            # 3) Mistral 5 Nano DFlash-2
            nano_df = root / "nano_dflash2"
            nano_df.mkdir()
            (nano_df / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["DFlash2DraftModel"],
                        "model_type": "qwen3",
                        "hidden_size": 3072,
                        "vocab_size": 262144,
                        "sliding_window": 4096,
                        "no_rope_layers": [4],
                        "dflash_config": {
                            "block_size": 16,
                            "mask_token_id": 999,
                            "tap_mode": "block_readout",
                            "target_layer_ids": [0, 10, 19, 29, 39],
                            "conv_kernel_size": 4,
                            "selector_top_k": 32,
                        },
                    }
                ),
                encoding="utf-8",
            )
            plan_ndf = ca.build_conversion_plan(input_path=nano_df, out_path=root / "nano_df.jane", fmt="bf16")
            self.assertEqual(plan_ndf["family"], "nemochonk_dflash2")
            self.assertEqual(plan_ndf["role"], "drafter")
            self.assertEqual(plan_ndf["packer"], "pack_nemochonk_dflash2.py")
            self.assertIn("--quant", plan_ndf["argv"])
            self.assertIn("bf16", plan_ndf["argv"])

            # 4) Flash-Next DFlash-2
            fn_df = root / "flash_next_dflash2"
            fn_df.mkdir()
            (fn_df / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["DFlash2DraftModel"],
                        "model_type": "qwen3",
                        "hidden_size": 2560,
                        "vocab_size": 248320,
                        "sliding_window": 2048,
                        "dflash_config": {
                            "block_size": 8,
                            "mask_token_id": 248077,
                            "tap_mode": "hc_mean",
                            "target_layer_ids": [5, 15, 25, 35, 45],
                            "conv_kernel_size": 2,
                            "selector_top_k": 16,
                        },
                    }
                ),
                encoding="utf-8",
            )
            plan_fndf = ca.build_conversion_plan(input_path=fn_df, out_path=root / "fn_df.jane", fmt="nvfp4")
            self.assertEqual(plan_fndf["family"], "flash_next_dflash2")
            self.assertEqual(plan_fndf["role"], "drafter")
            self.assertEqual(plan_fndf["packer"], "pack_flash_next_dflash2.py")
            self.assertIn("--input", plan_fndf["argv"])
            self.assertIn("--output", plan_fndf["argv"])
            self.assertIn("--quant", plan_fndf["argv"])

    def test_auxiliary_ple_df11_and_vocab_block_v1_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # PLE DF11 standalone safetensors
            ple_st = root / "model-fp8-mtp-ple.safetensors"
            _write_safetensors(
                ple_st,
                {
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": (
                        "F8_E4M3",
                        [32, 128],
                        b"\x00" * (32 * 128),
                    ),
                },
            )
            plan_ple = ca.build_conversion_plan(input_path=ple_st, out_path=root / "ple.bin")
            self.assertEqual(plan_ple["family"], "ple_df11")
            self.assertEqual(plan_ple["role"], "ple")
            self.assertEqual(plan_ple["source_format"], "fp8_e4m3")
            self.assertEqual(plan_ple["packer"], "pack_ple_df11.py")
            self.assertEqual(plan_ple["expected_magic_group"], "ple")

            # PLE DF11 directory containing single PLE safetensors
            ple_dir = root / "ple_dir"
            ple_dir.mkdir()
            (ple_dir / "ple.safetensors").write_bytes(ple_st.read_bytes())
            plan_ple_dir = ca.build_conversion_plan(input_path=ple_dir, out_path=root / "ple2.bin")
            self.assertEqual(plan_ple_dir["family"], "ple_df11")
            self.assertEqual(plan_ple_dir["effective_input"], str(ple_dir / "ple.safetensors"))

            # vocab_block_v1 standalone BF16 embed_tokens safetensors
            emb_st = root / "embed_tokens.safetensors"
            _write_safetensors(
                emb_st,
                {"model.language_model.embed_tokens.weight": ("BF16", [16, 128], b"\x00" * (16 * 128 * 2))},
            )
            plan_vb = ca.build_conversion_plan(input_path=emb_st, out_path=root / "embed.vblk")
            self.assertEqual(plan_vb["family"], "vocab_block_v1")
            self.assertEqual(plan_vb["role"], "vocab_block")
            self.assertEqual(plan_vb["packer"], "pack_vocab_block_v1.py")
            self.assertEqual(plan_vb["dispatch_mode"], "library")
            self.assertEqual(plan_vb["expected_magic_group"], "vblk")


class TestFailClosedAndOverrides(unittest.TestCase):
    def test_unknown_and_ambiguous_configs_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1) Unknown model (LlamaForCausalLM)
            llama_dir = root / "llama"
            llama_dir.mkdir()
            (llama_dir / "config.json").write_text(
                json.dumps({"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 4096}),
                encoding="utf-8",
            )
            rc, _out, err = _run_cli(["--auto", str(llama_dir), "--out", str(root / "x.jane"), "--dry-run"])
            self.assertEqual(rc, 2)
            self.assertIn("failed closed", err.lower())
            self.assertIn("LlamaForCausalLM", err)
            self.assertIn("--family", err)

            # 2) Empty config.json
            empty_dir = root / "empty_cfg"
            empty_dir.mkdir()
            (empty_dir / "config.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ca.AutoDetectError):
                ca.build_conversion_plan(input_path=empty_dir, out_path=root / "x.jane")

            # 3) Unsupported quant method (AWQ)
            awq_dir = root / "awq_qwen4"
            awq_dir.mkdir()
            (awq_dir / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Qwen4ExpForConditionalGeneration"],
                        "model_type": "qwen4_exp",
                        "quantization_config": {"quant_method": "awq"},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ca.AutoDetectError) as ctx_awq:
                ca.build_conversion_plan(input_path=awq_dir, out_path=root / "x.jane")
            self.assertIn("awq", str(ctx_awq.exception).lower())

            # 4) Conflicting target families (both NemoChonk hybrid_layer_pattern AND MuseGlimmer)
            conflict_target = root / "conflict_target"
            conflict_target.mkdir()
            (conflict_target / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["MuseGlimmerForConditionalGeneration"],
                        "text_config": {"hybrid_layer_pattern": "M-M*E"},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ca.AutoDetectError) as ctx_ct:
                ca.build_conversion_plan(input_path=conflict_target, out_path=root / "x.jane")
            self.assertIn("ambiguous", str(ctx_ct.exception).lower())

            # 5) Ambiguous DFlash-2 with zero distinguishing target-family signals
            ambig_df = root / "ambig_df"
            ambig_df.mkdir()
            (ambig_df / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["DFlash2DraftModel"],
                        "hidden_size": 1024,
                        "dflash_config": {"block_size": 16, "conv_kernel_size": 2},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ca.AutoDetectError):
                ca.build_conversion_plan(input_path=ambig_df, out_path=root / "x.jane")

            # 6) Conflicting DFlash-2 signals (Nano mask=999 vs Flash-Next tap_mode=hc_mean)
            conflict_df = root / "conflict_df"
            conflict_df.mkdir()
            (conflict_df / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["DFlash2DraftModel"],
                        "dflash_config": {"mask_token_id": 999, "tap_mode": "hc_mean"},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ca.AutoDetectError):
                ca.build_conversion_plan(input_path=conflict_df, out_path=root / "x.jane")

            # 7) Incompatible checkpoint quant (BF16 safetensors for Nano EXL3)
            nano_bf16 = root / "nano_bf16"
            nano_bf16.mkdir()
            (nano_bf16 / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["NemoChonkForConditionalGeneration"],
                        "text_config": {"hybrid_layer_pattern": "M-E"},
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(
                nano_bf16 / "model.safetensors",
                {"model.language_model.layers.0.mixer.q_proj.weight": ("BF16", [16, 16], b"\x00" * 512)},
            )
            with self.assertRaises(ca.AutoDetectError) as ctx_nbf:
                ca.build_conversion_plan(input_path=nano_bf16, out_path=root / "x.jane")
            self.assertIn("exl3", str(ctx_nbf.exception).lower())

            # 8) Explicit `--family` override resolves ambiguous/unknown dir cleanly!
            plan_ov = ca.build_conversion_plan(
                input_path=ambig_df, out_path=root / "forced.jane", family_override="muse-dflash2"
            )
            self.assertEqual(plan_ov["family"], "muse_dflash2")
            self.assertTrue(plan_ov["detection"]["overridden"])

            # 9) Invalid `--family` or invalid `--format` fails closed
            with self.assertRaises(ca.AutoDetectError):
                ca.build_conversion_plan(input_path=ambig_df, out_path=root / "x.jane", family_override="nonexistent")
            with self.assertRaises(ca.AutoDetectError):
                ca.build_conversion_plan(
                    input_path=ambig_df, out_path=root / "x.jane", family_override="muse_dflash2", fmt="exl3_mul1"
                )

            # 10) Malformed standalone `.safetensors` fails closed cleanly
            corrupt_st = root / "corrupt.safetensors"
            corrupt_st.write_bytes(b"not-a-valid-safetensors-file")
            rc_cs, _out_cs, err_cs = _run_cli(["--auto", str(corrupt_st), "--out", str(root / "x.bin"), "--dry-run"])
            self.assertEqual(rc_cs, 2)
            self.assertIn("failed closed", err_cs.lower())


class TestDryRunJsonAndRealPackerCliFlags(unittest.TestCase):
    def test_dry_run_json_argv_matches_real_packer_help_flags(self) -> None:
        """Verifies EVERY generated --flag across ALL 9 subprocess packers against real `--help` output."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dummy_dir = root / "dummy_in"
            dummy_dir.mkdir()
            dummy_st = root / "dummy_ple.safetensors"
            _write_safetensors(
                dummy_st,
                {
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": (
                        "F8_E4M3",
                        [4, 128],
                        b"\x00" * (4 * 128),
                    ),
                },
            )
            dummy_mtp = root / "dummy_mtp.safetensors"
            _write_safetensors(dummy_mtp, {"mtp.fc_embedding.weight": ("BF16", [16, 16], b"\x00" * 512)})

            cases: list[tuple[str, Path, list[str]]] = [
                ("qwen4_mdd", dummy_dir, ["--format", "fp8_e4m3", "--device", "cpu"]),
                ("dense_hybrid", dummy_dir, ["--format", "int6_g32", "--device", "cpu", "--name", "Muse-Test"]),
                ("nemochonk_latent_moe", dummy_dir, ["--name", "Nano-Test"]),
                ("flash_next_exl3", dummy_dir, ["--ple-out", str(root / "fn.ple"), "--name", "FN-Test"]),
                ("dmtp", dummy_dir, ["--mtp-path", str(dummy_mtp), "--format", "mxf4_1t", "--device", "cpu"]),
                ("muse_dflash2", dummy_dir, ["--name", "Muse-DF2", "--device", "cpu"]),
                ("nemochonk_dflash2", dummy_dir, ["--format", "bf16", "--name", "Nano-DF2", "--device", "cpu"]),
                ("flash_next_dflash2", dummy_dir, ["--format", "nvfp4", "--name", "FN-DF2", "--device", "cpu"]),
                ("ple_df11", dummy_st, []),
                ("vision_section", dummy_dir, ["--format", "bf16"]),
                ("mxfp4_ue8m0", dummy_dir, []),
            ]

            for fam, inp, extra_cli in cases:
                out_p = root / f"{fam}.out"
                # Exercise BOTH direct CLI and `convert --auto ...` subcommand form
                argv = ["convert", "--auto", str(inp), "--out", str(out_p), "--family", fam, "--dry-run", "--json"] + extra_cli
                rc, stdout, stderr = _run_cli(argv)
                self.assertEqual(rc, 0, msg=f"{fam} dry-run failed: {stderr}")
                plan = json.loads(stdout)
                self.assertEqual(plan["family"], fam)
                self.assertEqual(plan["dispatch_mode"], "subprocess")
                self.assertTrue(plan["input_validation"]["ok"], msg=f"{fam}: {plan['input_validation']}")

                # Verify EVERY emitted flag exists in the real packer's `--help`!
                real_flags = _extract_packer_help_flags(plan["packer"])
                emitted_flags = _extract_argv_flags(plan["argv"])
                self.assertTrue(len(emitted_flags) >= 2, msg=f"{fam}: unexpectedly few flags {emitted_flags}")
                for flg in emitted_flags:
                    self.assertIn(
                        flg,
                        real_flags,
                        msg=f"Flag {flg!r} emitted for {fam} not found in real `{plan['packer']} --help` ({sorted(real_flags)})",
                    )

    def test_passthrough_extra_args_and_list_families(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d = root / "fn_dir"
            d.mkdir()
            rc, out, err = _run_cli([
                "--auto", str(d), "--out", str(root / "fn.jane"),
                "--family", "flash_next_exl3", "--dry-run", "--json",
                "--", "--hc-dtype", "bf16", "--skip-mul1-check",
            ])
            self.assertEqual(rc, 0, msg=err)
            plan = json.loads(out)
            self.assertEqual(plan["argv"][-3:], ["--hc-dtype", "bf16", "--skip-mul1-check"])
            real_flags = _extract_packer_help_flags("pack_flash_next_exl3_jane.py")
            for flg in ("--hc-dtype", "--skip-mul1-check"):
                self.assertIn(flg, real_flags)

            # Dry-run assertion for `--family mxfp4` alias -> `mxfp4_ue8m0` / `pack_mxfp4_jane.py`
            rc_mx, out_mx, err_mx = _run_cli([
                "--auto", str(d), "--out", str(root / "nano_mxfp4.jane"),
                "--family", "mxfp4", "--dry-run", "--json",
                "--", "--h2-protect", "--h2-dtype", "bf16",
            ])
            self.assertEqual(rc_mx, 0, msg=err_mx)
            plan_mx = json.loads(out_mx)
            self.assertEqual(plan_mx["family"], "mxfp4_ue8m0")
            self.assertEqual(plan_mx["packer"], "pack_mxfp4_jane.py")
            self.assertIn("--verify", plan_mx["argv"])
            self.assertIn("--h2-protect", plan_mx["argv"])
            mx_real_flags = _extract_packer_help_flags("pack_mxfp4_jane.py")
            for flg in _extract_argv_flags(plan_mx["argv"]):
                self.assertIn(flg, mx_real_flags)

        rc_lf, out_lf, err_lf = _run_cli(["--list-families", "--json"])
        self.assertEqual(rc_lf, 0, msg=err_lf)
        fams = {r["family"] for r in json.loads(out_lf)["families"]}
        self.assertEqual(
            fams,
            {
                "qwen4_mdd",
                "dense_hybrid",
                "nemochonk_latent_moe",
                "flash_next_exl3",
                "inkling2_loop",
                "afmoe",
                "minimax_m2",
                "dmtp",
                "muse_dflash2",
                "nemochonk_dflash2",
                "flash_next_dflash2",
                "inkling2_dspark",
                "ple_df11",
                "vocab_block_v1",
                "vision_section",
                "mxfp4_ue8m0",
            },
        )

    def test_afmoe_detection_and_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d = root / "neo_lite"
            d.mkdir()
            (d / "config.json").write_text(json.dumps({
                "architectures": ["AfmoeForCausalLM"],
                "model_type": "afmoe",
                "num_hidden_layers": 40,
                "num_dense_layers": 4,
                "hidden_size": 1920,
                "num_experts": 512,
                "num_experts_per_tok": 4,
            }), encoding="utf-8")
            for fmt in ("exl3", "mxfp4", "auto"):
                rc, out, err = _run_cli([
                    "--auto", str(d), "--out", str(root / f"neo_lite_{fmt}.jane"),
                    "--format", fmt, "--dry-run", "--json",
                ])
                self.assertEqual(rc, 0, msg=err)
                plan = json.loads(out)
                self.assertEqual(plan["family"], "afmoe")
                self.assertEqual(plan["packer"], "pack_afmoe_jane.py")
                if fmt != "auto":
                    self.assertIn("--expert-format", plan["argv"])
                    self.assertIn(fmt, plan["argv"])
                real_flags = _extract_packer_help_flags("pack_afmoe_jane.py")
                for flg in _extract_argv_flags(plan["argv"]):
                    self.assertIn(flg, real_flags)

    def test_verify_afmoe_companion_opme(self) -> None:
        import pack_afmoe_jane as paf

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jane_p = root / "mini_afmoe.jane"
            opme_p = root / "mini_afmoe.opme"
            _write_mock_jane(
                jane_p,
                magic=ca.JANE_MAGIC,
                metadata={"arch": "afmoe", "n_layers": 4, "num_dense_layers": 1, "schema_version": 2},
            )
            # 1) Missing companion .opme must fail verification
            rc, _out, err = _run_cli(["--verify", "--out", str(jane_p)])
            self.assertNotEqual(rc, 0)
            self.assertIn("missing companion AFMoE expert pack", err)

            # 2) Valid OPMEv001 v2 companion pack passes verification
            layout = paf.compute_opme_layout(256, 256, paf.SLAB_QUANT_EXL3, 4)
            hdr = paf.build_opme_header_page(3, 8, 256, 256, layout["slab_bytes"], paf.SLAB_QUANT_EXL3, 4)
            with opme_p.open("wb") as fh:
                fh.write(hdr)
                fh.write(b"\x00" * (3 * 8 * layout["slab_bytes"]))
            rc, out, err = _run_cli(["--verify", "--out", str(jane_p), "--json"])
            self.assertEqual(rc, 0, msg=err)
            ver = json.loads(out)
            self.assertTrue(ver["verified"])
            self.assertEqual(ver["companion_opme"]["version"], 2)
            self.assertEqual(ver["companion_opme"]["quant_kind"], 1)
            self.assertEqual(ver["companion_opme"]["exl3_bits_x2"], 4)

            # 3) Corrupted OPMEv001 v2 ext CRC must fail verification
            raw = bytearray(opme_p.read_bytes())
            raw[68] ^= 0x01
            opme_p.write_bytes(bytes(raw))
            rc, _out, err = _run_cli(["--verify", "--out", str(jane_p)])
            self.assertNotEqual(rc, 0)
            self.assertIn("CRC mismatch", err)


class TestVerificationAndSha256Manifest(unittest.TestCase):
    def test_verify_valid_artifacts_and_emit_hygiene_clean_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1) Valid JANEv001 + standalone --verify --emit-sha256
            jane_p = root / "model_valid.jane"
            _write_mock_jane(jane_p, magic=ca.JANE_MAGIC, metadata={"arch": "muse_glimmer_mini", "arch_family": "dense_hybrid", "schema_version": 2})
            rc, out, err = _run_cli(["--verify", "--emit-sha256", "--out", str(jane_p), "--json"])
            self.assertEqual(rc, 0, msg=err)
            ver = json.loads(out)
            expected_sha = hashlib.sha256(jane_p.read_bytes()).hexdigest()
            self.assertTrue(ver["verified"])
            self.assertEqual(ver["magic"], "JANEv001")
            self.assertEqual(ver["format_kind"], "jane")
            self.assertEqual(ver["sha256"], expected_sha)

            sha_file = Path(f"{jane_p}.sha256")
            man_file = Path(f"{jane_p}.manifest.json")
            self.assertTrue(sha_file.is_file() and man_file.is_file())
            sha_text = sha_file.read_text(encoding="utf-8")
            self.assertEqual(sha_text, f"{expected_sha}  model_valid.jane\n")
            man_text = man_file.read_text(encoding="utf-8")
            man_obj = json.loads(man_text)
            self.assertEqual(man_obj["artifact"], "model_valid.jane")
            self.assertEqual(man_obj["sha256"], expected_sha)
            # Public-hygiene check: NO temp dir path, drive letter, or path separator anywhere in .sha256 or .manifest.json!
            self.assertNotIn(str(root), sha_text)
            self.assertNotIn(str(root), man_text)
            self.assertNotIn("\\", man_text)
            self.assertNotIn("/", man_obj["artifact"])

            # 1b) Standalone `--verify <path>` shorthand (without `--out`)
            rc_short, out_short, err_short = _run_cli(["--verify", str(jane_p), "--json"])
            self.assertEqual(rc_short, 0, msg=err_short)
            self.assertEqual(json.loads(out_short)["sha256"], expected_sha)

            # 2) Valid OPTCv001
            optc_p = root / "qwen4_valid.jane"
            _write_mock_jane(optc_p, magic=ca.OPTC_MAGIC, metadata={"arch": "qwen4_35b_a3b", "arch_family": "qwen4_exp"})
            v_optc = ca.verify_artifact(optc_p, expected_magic_group="jane")
            self.assertEqual(v_optc["magic"], "OPTCv001")

            # 3) Valid OPDF11v1
            df11_p = root / "qwen4_ple.bin"
            _write_mock_opdf11(df11_p)
            v_df11 = ca.verify_artifact(df11_p, expected_magic_group="ple")
            self.assertEqual(v_df11["magic"], "OPDF11v1")
            self.assertEqual(v_df11["format_kind"], "ple_df11")

            # 4) Valid OPNG3v01
            ng3_p = root / "flash_next.ple"
            _write_mock_opng3(ng3_p)
            v_ng3 = ca.verify_artifact(ng3_p, expected_magic_group="ple")
            self.assertEqual(v_ng3["magic"], "OPNG3v01")
            self.assertEqual(v_ng3["format_kind"], "ple_ng3")

    def test_corrupted_artifacts_fail_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # Missing file
            with self.assertRaises(ca.VerificationError):
                ca.verify_artifact(root / "missing.jane")

            # Empty 0-byte file
            empty_p = root / "empty.jane"
            empty_p.write_bytes(b"")
            with self.assertRaises(ca.VerificationError):
                ca.verify_artifact(empty_p)

            # Bad magic
            bad_magic = root / "bad_magic.jane"
            bad_magic.write_bytes(b"BADMAGIC" + b"\x00" * 128)
            rc, _out, err = _run_cli(["--verify", "--out", str(bad_magic)])
            self.assertEqual(rc, 1)
            self.assertIn("VERIFY FAIL", err)

            # Truncated .jane (total_bytes != file_size)
            trunc_p = root / "trunc.jane"
            _write_mock_jane(trunc_p)
            raw = trunc_p.read_bytes()
            trunc_p.write_bytes(raw[:-16])
            with self.assertRaises(ca.VerificationError):
                ca.verify_artifact(trunc_p)

            # Corrupted .jane metadata JSON
            bad_meta_p = root / "bad_meta.jane"
            _write_mock_jane(bad_meta_p)
            raw_m = bytearray(bad_meta_p.read_bytes())
            _, _, _, _, _, meta_off, meta_bytes, _ = struct.unpack(ca.JANE_HDR_FMT, raw_m[: ca.JANE_HDR_SIZE])
            raw_m[meta_off : meta_off + meta_bytes] = b"{" * meta_bytes
            bad_meta_p.write_bytes(bytes(raw_m))
            with self.assertRaises(ca.VerificationError):
                ca.verify_artifact(bad_meta_p)

            # Corrupted OPDF11v1 CRC
            bad_df11 = root / "bad_df11.bin"
            _write_mock_opdf11(bad_df11)
            raw_d = bytearray(bad_df11.read_bytes())
            raw_d[16] ^= 0xFF
            bad_df11.write_bytes(bytes(raw_d))
            with self.assertRaises(ca.VerificationError):
                ca.verify_artifact(bad_df11)

            # Corrupted OPNG3v01 CRC
            bad_ng3 = root / "bad_ng3.ple"
            _write_mock_opng3(bad_ng3)
            raw_n = bytearray(bad_ng3.read_bytes())
            raw_n[20] ^= 0xFF
            bad_ng3.write_bytes(bytes(raw_n))
            with self.assertRaises(ca.VerificationError):
                ca.verify_artifact(bad_ng3)

            # Wrong expected magic group
            good_ple = root / "good.ple"
            _write_mock_opng3(good_ple)
            with self.assertRaises(ca.VerificationError):
                ca.verify_artifact(good_ple, expected_magic_group="jane")

    def test_end_to_end_vocab_block_v1_pack_verify_and_corrupt_crc(self) -> None:
        rng = np.random.default_rng(2026)
        v_dim, h_dim = 16, 128
        f32 = rng.normal(0.0, 0.02, size=(v_dim, h_dim)).astype(np.float32)
        bf16_u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            emb_st = root / "embed_tokens.safetensors"
            _write_safetensors(
                emb_st,
                {"embed_tokens.weight": ("BF16", [v_dim, h_dim], bf16_u16.tobytes())},
            )
            out_vblk = root / "embed.vblk"
            rc, out, err = _run_cli([
                "--auto", str(emb_st),
                "--out", str(out_vblk),
                "--verify",
                "--emit-sha256",
                "--json",
            ])
            self.assertEqual(rc, 0, msg=err)
            res = json.loads(out)
            self.assertEqual(res["plan"]["family"], "vocab_block_v1")
            self.assertEqual(len(res["verifications"]), 1)
            v0 = res["verifications"][0]
            self.assertEqual(v0["magic"], "VBLKv001")
            self.assertEqual(v0["header"]["vocab_size"], v_dim)
            self.assertEqual(v0["header"]["hidden_size"], h_dim)
            self.assertTrue(Path(f"{out_vblk}.sha256").is_file())
            self.assertTrue(Path(f"{out_vblk}.manifest.json").is_file())

            # Corrupt VBLKv001 header CRC and confirm verify fails
            corrupted = bytearray(out_vblk.read_bytes())
            corrupted[12] ^= 0x01
            out_vblk.write_bytes(bytes(corrupted))
            with self.assertRaises(ca.VerificationError):
                ca.verify_artifact(out_vblk, expected_magic_group="vblk")

    def test_end_to_end_subprocess_muse_bf16_pack_verify_emit(self) -> None:
        """Real subprocess delegation test: synthetic 1L Muse-Glimmer BF16 -> pack_muse_jane.py -> verified JANEv001."""
        import pack_muse_jane as pm

        rng = np.random.default_rng(77)
        L, H, I, V = 1, 128, 256, 128
        Hq, Hkv, D = 2, 1, 64
        Cq, Ckv = Hq * D, Hkv * D

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ck = root / "muse_tiny_bf16"
            ck.mkdir()
            (ck / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "muse_glimmer",
                        "architectures": ["MuseGlimmerForConditionalGeneration"],
                        "torch_dtype": "bfloat16",
                        "text_config": {
                            "model_type": "muse_glimmer_text",
                            "hidden_size": H,
                            "intermediate_size": I,
                            "num_hidden_layers": L,
                            "num_attention_heads": Hq,
                            "num_key_value_heads": Hkv,
                            "head_dim": D,
                            "vocab_size": V,
                            "sliding_window": 16,
                            "layer_types": ["full_attention"],
                        },
                    }
                ),
                encoding="utf-8",
            )
            bf = lambda sh: ("BF16", list(sh), pm._f32_to_bf16_bytes(rng.standard_normal(sh).astype(np.float32) * 0.04))
            st: dict[str, tuple[str, list[int], bytes]] = {
                "model.language_model.embed_tokens.weight": bf((V, H)),
                "lm_head.weight": bf((V, H)),
                "model.language_model.norm.weight": bf((H,)),
                "model.language_model.layers.0.input_layernorm.weight": bf((H,)),
                "model.language_model.layers.0.post_attention_layernorm.weight": bf((H,)),
                "model.language_model.layers.0.pre_feedforward_layernorm.weight": bf((H,)),
                "model.language_model.layers.0.post_feedforward_layernorm.weight": bf((H,)),
                "model.language_model.layers.0.self_attn.q_proj.weight": bf((Cq, H)),
                "model.language_model.layers.0.self_attn.k_proj.weight": bf((Ckv, H)),
                "model.language_model.layers.0.self_attn.v_proj.weight": bf((Ckv, H)),
                "model.language_model.layers.0.self_attn.gate_proj.weight": bf((Cq, H)),
                "model.language_model.layers.0.self_attn.o_proj.weight": bf((H, Cq)),
                "model.language_model.layers.0.mlp.gate_proj.weight": bf((I, H)),
                "model.language_model.layers.0.mlp.up_proj.weight": bf((I, H)),
                "model.language_model.layers.0.mlp.down_proj.weight": bf((H, I)),
            }
            _write_safetensors(ck / "model.safetensors", st)

            out_jane = root / "muse_tiny.jane"
            rc, out, err = _run_cli([
                "convert",
                "--auto", str(ck),
                "--out", str(out_jane),
                "--device", "cpu",
                "--verify",
                "--emit-sha256",
                "--json",
            ])
            self.assertEqual(rc, 0, msg=err)
            res = json.loads(out)
            self.assertEqual(res["plan"]["family"], "dense_hybrid")
            self.assertEqual(res["plan"]["packer"], "pack_muse_jane.py")
            v0 = res["verifications"][0]
            self.assertEqual(v0["magic"], "JANEv001")
            self.assertEqual(v0["header"]["arch_family"], "dense_hybrid")
            man = json.loads(Path(f"{out_jane}.manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["artifact"], "muse_tiny.jane")
            self.assertEqual(man["family"], "dense_hybrid")
            self.assertEqual(man["packer"], "pack_muse_jane.py")
            self.assertEqual(man["sha256"], hashlib.sha256(out_jane.read_bytes()).hexdigest())

    def test_end_to_end_subprocess_vision_section_pack_verify(self) -> None:
        """Real subprocess delegation test: --family vision -> pack_vision_jane.py -> verified JANEv001."""
        import pack_vision_jane as pvj

        rng = np.random.default_rng(123)
        H, I, L, P, C, IMG, H_txt = 32, 64, 1, 4, 3, 16, 128
        n_pos = (IMG // P) ** 2

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ck = root / "muse_vis_tiny"
            ck.mkdir()
            (ck / "config.json").write_text(
                json.dumps(
                    {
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
                ),
                encoding="utf-8",
            )
            bf = lambda sh: ("BF16", list(sh), pvj.f32_to_bf16_bytes(rng.standard_normal(sh).astype(np.float32) * 0.05))
            f32 = lambda arr: ("F32", list(arr.shape), np.ascontiguousarray(arr, dtype=np.float32).tobytes())
            st: dict[str, tuple[str, list[int], bytes]] = {
                "model.vision_tower.vision_model.embeddings.patch_embedding.weight": bf((H, C, P, P)),
                "model.vision_tower.vision_model.embeddings.patch_embedding.bias": f32(np.zeros((H,), dtype=np.float32)),
                "model.vision_tower.vision_model.embeddings.position_embedding.weight": bf((n_pos, H)),
                "model.vision_tower.vision_model.encoder.layers.0.layer_norm1.weight": f32(np.ones((H,), dtype=np.float32)),
                "model.vision_tower.vision_model.encoder.layers.0.layer_norm1.bias": f32(np.zeros((H,), dtype=np.float32)),
                "model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight": bf((H, H)),
                "model.vision_tower.vision_model.encoder.layers.0.self_attn.k_proj.weight": bf((H, H)),
                "model.vision_tower.vision_model.encoder.layers.0.self_attn.v_proj.weight": bf((H, H)),
                "model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.bias": f32(np.zeros((H,), dtype=np.float32)),
                "model.vision_tower.vision_model.encoder.layers.0.self_attn.k_proj.bias": f32(np.zeros((H,), dtype=np.float32)),
                "model.vision_tower.vision_model.encoder.layers.0.self_attn.v_proj.bias": f32(np.zeros((H,), dtype=np.float32)),
                "model.vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.weight": bf((H, H)),
                "model.vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.bias": f32(np.zeros((H,), dtype=np.float32)),
                "model.vision_tower.vision_model.encoder.layers.0.layer_norm2.weight": f32(np.ones((H,), dtype=np.float32)),
                "model.vision_tower.vision_model.encoder.layers.0.layer_norm2.bias": f32(np.zeros((H,), dtype=np.float32)),
                "model.vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight": bf((I, H)),
                "model.vision_tower.vision_model.encoder.layers.0.mlp.fc1.bias": f32(np.zeros((I,), dtype=np.float32)),
                "model.vision_tower.vision_model.encoder.layers.0.mlp.fc2.weight": bf((H, I)),
                "model.vision_tower.vision_model.encoder.layers.0.mlp.fc2.bias": f32(np.zeros((H,), dtype=np.float32)),
                "model.vision_tower.vision_model.post_layernorm.weight": f32(np.ones((H,), dtype=np.float32)),
                "model.vision_tower.vision_model.post_layernorm.bias": f32(np.zeros((H,), dtype=np.float32)),
                "model.multi_modal_projector.linear_1.weight": bf((H_txt, H)),
                "model.multi_modal_projector.linear_1.bias": f32(np.zeros((H_txt,), dtype=np.float32)),
                "model.multi_modal_projector.linear_2.weight": bf((H_txt, H_txt)),
                "model.multi_modal_projector.linear_2.bias": f32(np.zeros((H_txt,), dtype=np.float32)),
            }
            _write_safetensors(ck / "model.safetensors", st)

            out_jane = root / "muse_vis_tiny.jane"
            rc, out, err = _run_cli([
                "--auto", str(ck),
                "--family", "vision",
                "--format", "bf16",
                "--out", str(out_jane),
                "--verify",
                "--emit-sha256",
                "--json",
            ])
            self.assertEqual(rc, 0, msg=err)
            res = json.loads(out)
            self.assertEqual(res["plan"]["family"], "vision_section")
            self.assertEqual(res["plan"]["role"], "vision")
            self.assertEqual(res["plan"]["packer"], "pack_vision_jane.py")
            v0 = res["verifications"][0]
            self.assertEqual(v0["magic"], "JANEv001")
            self.assertTrue(v0["verified"])
            self.assertEqual(v0["header"].get("section"), "vision")
            self.assertEqual(v0["header"].get("vision_arch"), "muse_vision")

            # Deep vision verification regression: 1-byte bit-flip inside vision payload MUST fail convert_auto --verify!
            corrupted = bytearray(out_jane.read_bytes())
            corrupted[-16] ^= 0xFF
            out_jane.write_bytes(bytes(corrupted))
            with self.assertRaises(ca.VerificationError):
                ca.verify_artifact(out_jane, expected_magic_group="jane")

    def test_agnes_48l_and_bf16_sharded_ple_df11(self) -> None:
        import pack_ple_df11 as ple_mod

        # 0) Strict np.errstate(all="raise") edge cases for BF16 -> OCP FP8 E4M3FN
        with np.errstate(all="raise"):
            edge_u16 = np.array(
                [
                    0x0000,  # +0.0 -> 0x00
                    0x8000,  # -0.0 -> 0x80
                    0x3F80,  # +1.0 -> 0x38
                    0xBF80,  # -1.0 -> 0xB8
                    0x43E0,  # +448.0 -> 0x7E
                    0x4400,  # +512.0 -> 0x7E (clip)
                    0xC400,  # -512.0 -> 0xFE (clip)
                    0x7F80,  # +Inf -> 0x7E (saturated clip)
                    0xFF80,  # -Inf -> 0xFE
                    0x7FC0,  # +NaN -> 0x7F
                    0xFFC0,  # -NaN -> 0xFF
                    0x3C80,  # 1/64 (2^-6) -> 0x08
                    0x3B00,  # 1/512 (2^-9) -> 0x01
                    0x3A80,  # 1/1024 (tie-to-even -> 0) -> 0x00
                ],
                dtype=np.uint16,
            )
            got_fp8 = ple_mod.bf16_u16_to_fp8_e4m3fn_u8(edge_u16, 1.0)
            exp_fp8 = np.array([0x00, 0x80, 0x38, 0xB8, 0x7E, 0x7E, 0xFE, 0x7E, 0xFE, 0x7F, 0xFF, 0x08, 0x01, 0x00], dtype=np.uint8)
            self.assertEqual(got_fp8.tolist(), exp_fp8.tolist())
            # Non-1.0 scaling check
            scaled = ple_mod.bf16_u16_to_fp8_e4m3fn_u8(np.array([0x4000], dtype=np.uint16), 224.0)  # 2.0 * 224 = 448
            self.assertEqual(int(scaled[0]), 0x7E)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1) Agnes-3.1-Flash (48L, 256E, H=2048, model_type=agnes_moe) MUST route to qwen4_mdd, NOT flash_next_exl3
            ag = root / "agnes_3_1_flash"
            ag.mkdir()
            (ag / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["AgnesMoeForConditionalGeneration"],
                        "model_type": "agnes_moe",
                        "text_config": {
                            "model_type": "agnes_moe_text",
                            "dtype": "bfloat16",
                            "num_hidden_layers": 48,
                            "hidden_size": 2048,
                            "num_experts": 256,
                            "num_experts_per_tok": 8,
                            "hc_count": 4,
                            "linear_num_key_heads": 16,
                        },
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(ag / "model-00001-of-00001.safetensors", {"embed_tokens.weight": ("BF16", [16, 16], b"\x00" * 512)})
            plan_ag = ca.build_conversion_plan(input_path=ag, out_path=root / "agnes.jane", fmt="fp8_e4m3")
            self.assertEqual(plan_ag["family"], "qwen4_mdd")
            self.assertEqual(plan_ag["source_format"], "bf16")
            self.assertEqual(plan_ag["packer"], "pack_jane.py")

            # 2) Sharded BF16 PLE directory -> bit-exact lossless FP8 OPDF11v1 roundtrip (workers=2)
            ple_dir = root / "bf16_ple_shards"
            ple_dir.mkdir()
            rng = np.random.default_rng(2027)
            n_shards, rows_per_shard = 2, 128
            f32_shards = [rng.normal(0.0, 0.35, size=(rows_per_shard, 128)).astype(np.float32) for _ in range(n_shards)]
            f32_shards[0][0, 0] = np.float32(2.0)  # deterministic max_abs = 2.0 -> weight_scale = 2.0 / 448.0
            u16_shards = [(a.view(np.uint32) >> 16).astype(np.uint16) for a in f32_shards]
            weight_map = {}
            for s in range(n_shards):
                fn = f"model-0000{s+1}-of-00002.safetensors"
                key = f"{ple_mod.PLE_KEY_PREFIX}shard_{s}.weight"
                _write_safetensors(ple_dir / fn, {key: ("BF16", [rows_per_shard, 128], u16_shards[s].tobytes())})
                weight_map[key] = fn
            (ple_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
            )
            plan_ple_dir = ca.build_conversion_plan(input_path=ple_dir, out_path=root / "out_bf16.ple-df11", family_override="ple_df11")
            self.assertEqual(plan_ple_dir["family"], "ple_df11")
            self.assertTrue(plan_ple_dir["input_validation"]["ok"])

            out_ple = root / "out_bf16.ple-df11"
            res = ple_mod.encode_safetensors_to_df11(ple_dir, out_ple, workers=2)
            self.assertGreater(res["total_payload_bytes"], 0)
            v_ple = ca.verify_artifact(out_ple, expected_magic_group="ple")
            self.assertTrue(v_ple["verified"])
            self.assertEqual(v_ple["magic"], "OPDF11v1")

            # Bit-exact decode check across EVERY row of both shards!
            blob = out_ple.read_bytes()
            hdr = struct.unpack(ple_mod.HDR_FMT, blob[: ple_mod.HDR_SIZE])
            ws_got = hdr[9]
            self.assertAlmostEqual(ws_got, 2.0 / 448.0, places=6)
            huff_lens = list(hdr[45:61])
            sm_off, sm_b, sb_off, sb_b, rl_off, rl_b, exp_off, exp_b = hdr[61:69]
            _, _, lut_sym, lut_len = ple_mod.build_canonical_tables(huff_lens)
            sb_arr = np.frombuffer(blob[sb_off : sb_off + sb_b], dtype=np.uint64)
            rl_arr = np.frombuffer(blob[rl_off : rl_off + rl_b], dtype=np.uint8)
            all_ids = list(range(n_shards * rows_per_shard))
            decoded = ple_mod.decode_df11_rows_py(
                blob[sm_off : sm_off + sm_b],
                blob[exp_off : exp_off + exp_b + ple_mod.EXP_TAIL_PAD],
                sb_arr,
                rl_arr,
                lut_sym,
                lut_len,
                all_ids,
            )
            expected_fp8 = ple_mod.bf16_u16_to_fp8_e4m3fn_u8(np.vstack(u16_shards), 1.0 / ws_got)
            self.assertEqual(int(np.count_nonzero(decoded != expected_fp8)), 0)

            # 3) Monolithic single-file BF16 PLE shard (Agent-Venus layout) auto-detection & encode
            mono_p = root / "mono_bf16_ple.safetensors"
            _write_safetensors(
                mono_p,
                {
                    f"{ple_mod.PLE_KEY_PREFIX}shard_0.weight": ("BF16", [rows_per_shard, 128], u16_shards[0].tobytes()),
                    f"{ple_mod.PLE_KEY_PREFIX}shard_1.weight": ("BF16", [rows_per_shard, 128], u16_shards[1].tobytes()),
                },
            )
            plan_mono = ca.build_conversion_plan(input_path=mono_p, out_path=root / "mono.ple-df11")
            self.assertEqual(plan_mono["family"], "ple_df11")
            ple_mod.encode_safetensors_to_df11(mono_p, root / "mono.ple-df11", workers=1)
            self.assertTrue(ca.verify_artifact(root / "mono.ple-df11", expected_magic_group="ple")["verified"])

            # 4) Fail-closed safety: NaN in BF16 PLE rejected, path traversal rejected, missing file does NOT mkdir
            nan_p = root / "nan_bf16_ple.safetensors"
            bad_u16 = u16_shards[0].copy()
            bad_u16[3, 5] = np.uint16(0x7FC0)  # NaN
            _write_safetensors(nan_p, {f"{ple_mod.PLE_KEY_PREFIX}shard_0.weight": ("BF16", [rows_per_shard, 128], bad_u16.tobytes())})
            with self.assertRaises(ValueError):
                ple_mod.encode_safetensors_to_df11(nan_p, root / "nan_out.ple-df11", workers=1)
            self.assertFalse((root / "nan_out.ple-df11").exists())

            trav_dir = root / "trav_ple"
            trav_dir.mkdir()
            (trav_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {f"{ple_mod.PLE_KEY_PREFIX}shard_0.weight": "../escape.safetensors"}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                ple_mod.read_ple_source_meta(trav_dir)

            missing_file = root / "does_not_exist.safetensors"
            with self.assertRaises(FileNotFoundError):
                ple_mod.read_ple_source_meta(missing_file)
            self.assertFalse(missing_file.exists())

            # 5) Backward-compatible 5-tuple `read_safetensors_ple_meta` for single-file FP8
            fp8_p = root / "compat_fp8_ple.safetensors"
            fp8_rows = ple_mod.bf16_u16_to_fp8_e4m3fn_u8(u16_shards[0], 1.0)
            _write_safetensors(fp8_p, {f"{ple_mod.PLE_KEY_PREFIX}shard_0.weight": ("F8_E4M3", [rows_per_shard, 128], fp8_rows.tobytes())})
            db, ws_c, ns_c, sr_c, locs_c = ple_mod.read_safetensors_ple_meta(fp8_p)
            self.assertEqual((ns_c, sr_c, len(locs_c)), (1, rows_per_shard, 1))
            self.assertAlmostEqual(ws_c, 1.0)
            self.assertGreater(db, 8)

    def test_inkling2_loop_and_dspark_detection_and_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ink_dir = root / "inkling2_hf"
            ink_dir.mkdir()
            (ink_dir / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Inkling2LoopForConditionalGeneration"],
                        "model_type": "inkling2_loop",
                        "text_config": {
                            "model_type": "inkling2_loop_text",
                            "num_hidden_layers": 24,
                            "hidden_size": 2304,
                            "vocab_size": 201024,
                            "unpadded_vocab_size": 200058,
                            "d_rel": 16,
                            "n_layers_per_attn_res_block": 6,
                            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64},
                        },
                        "mtp_config": {
                            "num_hidden_layers": 3,
                            "hidden_size": 2304,
                            "block_size": 8,
                            "markov_rank": 256,
                        },
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(
                ink_dir / "mtp.safetensors",
                {
                    "fuse_weight": ("F32", [4, 4], b"\x00" * 64),
                    "markov_head.rnn_proj.weight": ("BF16", [768, 2560], b"\x00" * (768 * 2560 * 2)),
                },
            )
            plan_tgt = ca.build_conversion_plan(
                input_path=ink_dir, out_path=root / "inkling2.jane", name="Inkling-2-Mini-Uncensored", device="cpu"
            )
            self.assertEqual(plan_tgt["family"], "inkling2_loop")
            self.assertEqual(plan_tgt["role"], "target")
            self.assertEqual(plan_tgt["packer"], "pack_inkling2_jane.py")
            self.assertTrue(plan_tgt["input_validation"]["ok"])
            help_tgt = _extract_packer_help_flags("pack_inkling2_jane.py")
            for fl in _extract_argv_flags(plan_tgt["argv"]):
                self.assertIn(fl, help_tgt)

            plan_ds = ca.build_conversion_plan(
                input_path=ink_dir / "mtp.safetensors", out_path=root / "inkling2-dspark.jane", device="cpu"
            )
            self.assertEqual(plan_ds["family"], "inkling2_dspark")
            self.assertEqual(plan_ds["role"], "drafter")
            self.assertEqual(plan_ds["packer"], "pack_inkling2_dspark.py")
            self.assertTrue(plan_ds["input_validation"]["ok"])
            self.assertEqual(Path(plan_ds["effective_input"]), ink_dir)
            help_ds = _extract_packer_help_flags("pack_inkling2_dspark.py")
            for fl in _extract_argv_flags(plan_ds["argv"]):
                self.assertIn(fl, help_ds)

            plan_ds_ov = ca.build_conversion_plan(
                input_path=ink_dir, out_path=root / "inkling2-dspark2.jane", family_override="dspark", device="cpu"
            )
            self.assertEqual(plan_ds_ov["family"], "inkling2_dspark")
            self.assertTrue(plan_ds_ov["input_validation"]["ok"])

    def test_agnes_pro_56l_exl3_dflash2_and_tiered_opme_verify(self) -> None:
        import pack_afmoe_jane as paf

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Agnes-3.1-Pro EXL3 -> flash_next_exl3
            ag_exl3 = root / "agnes_pro_exl3"
            ag_exl3.mkdir()
            (ag_exl3 / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["AgnesProForConditionalGeneration"],
                        "model_type": "agnes_pro",
                        "quantization_config": {"quant_method": "exl3", "codebook": "mul1"},
                        "text_config": {
                            "model_type": "agnes_pro_text",
                            "num_hidden_layers": 56,
                            "hidden_size": 2560,
                            "num_experts": 512,
                            "num_experts_per_tok": 10,
                            "hc_count": 4,
                            "linear_num_key_heads": 16,
                            "rope_parameters": {
                                "rope_type": "yarn",
                                "factor": 4.0,
                                "original_max_position_embeddings": 262144,
                                "partial_rotary_factor": 0.25,
                                "rope_theta": 10000000.0,
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            plan_ag = ca.build_conversion_plan(
                input_path=ag_exl3,
                out_path=root / "agnes-pro.jane",
                ple_out=root / "agnes-pro-ng3.ple",
                extra_packer_args=["--tiered-opme", str(root / "agnes-pro.opme")],
            )
            self.assertEqual(plan_ag["family"], "flash_next_exl3")
            self.assertEqual(plan_ag["packer"], "pack_flash_next_exl3_jane.py")
            help_fn = _extract_packer_help_flags("pack_flash_next_exl3_jane.py")
            for fl in _extract_argv_flags(plan_ag["argv"]):
                self.assertIn(fl, help_fn)

            # 2) Agnes-3.1-Pro BF16 (non-EXL3) fails closed on source_format (does NOT silently route to 35B qwen4_mdd)
            ag_bf16 = root / "agnes_pro_bf16"
            ag_bf16.mkdir()
            (ag_bf16 / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["AgnesProForConditionalGeneration"],
                        "model_type": "agnes_pro",
                        "text_config": {
                            "model_type": "agnes_pro_text",
                            "dtype": "bfloat16",
                            "num_hidden_layers": 56,
                            "hidden_size": 2560,
                            "num_experts": 512,
                            "hc_count": 4,
                            "linear_num_key_heads": 16,
                        },
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(ag_bf16 / "model.safetensors", {"embed_tokens.weight": ("BF16", [16, 16], b"\x00" * 512)})
            with self.assertRaises(ca.AutoDetectError):
                ca.build_conversion_plan(input_path=ag_bf16, out_path=root / "bad.jane")

            # 3) Dyluhn/Agnes-3.1-Pro-DFlash2 auto-detection -> flash_next_dflash2
            ag_df = root / "agnes_pro_dflash2"
            ag_df.mkdir()
            (ag_df / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["DFlashDraftModel"],
                        "hidden_size": 2560,
                        "vocab_size": 248320,
                        "dflash_config": {
                            "block_size": 8,
                            "mask_token_id": 248077,
                            "target_layer_ids": [5, 15, 33, 43, 53],
                            "conv_kernel_size": 2,
                            "selector_top_k": 16,
                        },
                    }
                ),
                encoding="utf-8",
            )
            plan_df = ca.build_conversion_plan(input_path=ag_df, out_path=root / "agnes-dflash2.jane")
            self.assertEqual(plan_df["family"], "flash_next_dflash2")
            self.assertEqual(plan_df["packer"], "pack_flash_next_dflash2.py")

            # 4) Tiered Flash-Next `.jane` verifies companion `.opme` and fails closed if missing
            t_jane = root / "tiered_fn.jane"
            t_opme = root / "tiered_fn.opme"
            _write_mock_jane(
                t_jane,
                metadata={
                    "arch": "flash_next_exl3",
                    "arch_family": "flash_next_exl3",
                    "schema_version": 2,
                    "expert_tier": "pinned_ram_rotation",
                    "tiered_opme_file": t_opme.name,
                },
            )
            with self.assertRaises(ca.VerificationError):
                ca.verify_artifact(t_jane, expected_magic_group="jane")
            layout = paf.compute_opme_layout(256, 128, paf.SLAB_QUANT_EXL3, exl3_bits_x2=4, act_kind=0)
            hdr = paf.build_opme_header_page(4, 2, 256, 128, layout["slab_bytes"], paf.SLAB_QUANT_EXL3, exl3_bits_x2=4)
            t_opme.write_bytes(hdr + bytes(4 * 2 * layout["slab_bytes"]))
            v_ok = ca.verify_artifact(t_jane, expected_magic_group="jane")
            self.assertTrue(v_ok["verified"])
            self.assertIn("companion_opme", v_ok)
            self.assertEqual(v_ok["companion_opme"]["exl3_bits_x2"], 4)

            # 5) Path-traversal & header-mismatch fail-closed checks on companion tiered_opme_file
            bad_trav = root / "bad_trav.jane"
            _write_mock_jane(
                bad_trav,
                metadata={
                    "arch": "flash_next_exl3",
                    "arch_family": "flash_next_exl3",
                    "schema_version": 2,
                    "expert_tier": "pinned_ram_rotation",
                    "tiered_opme_file": "../escape.opme",
                },
            )
            with self.assertRaises(ca.VerificationError):
                ca.verify_artifact(bad_trav, expected_magic_group="jane")

            bad_bits = root / "bad_bits.jane"
            _write_mock_jane(
                bad_bits,
                metadata={
                    "arch": "flash_next_exl3",
                    "arch_family": "flash_next_exl3",
                    "schema_version": 2,
                    "expert_tier": "pinned_ram_rotation",
                    "tiered_opme_file": t_opme.name,
                    "tiered_opme_bits_x2": 5,  # mismatch vs t_opme bits_x2=4!
                },
            )
            with self.assertRaises(ca.VerificationError):
                ca.verify_artifact(bad_bits, expected_magic_group="jane")

            # 6) quant_agnes_pro_exl3_b300.py plan flags validated against real in-repo tool --help flags
            import argparse
            import quant_agnes_pro_exl3_b300 as qap

            plan_b300 = qap.build_pipeline_plan(
                argparse.Namespace(
                    repo=qap.DEFAULT_REPO,
                    dflash2_repo=qap.DEFAULT_DFLASH2_REPO,
                    work_dir=root / "b300_work",
                    exl3_repo=None,
                    name=None,
                    bpw=2.5,
                    dense_bpw=4.5,
                    lm_head_bpw=4.0,
                )
            )
            in_repo_packers = {
                "convert_auto.py": _extract_packer_help_flags("convert_auto.py"),
                "pack_flash_next_exl3_jane.py": _extract_packer_help_flags("pack_flash_next_exl3_jane.py"),
                "pack_flash_next_dflash2.py": _extract_packer_help_flags("pack_flash_next_dflash2.py"),
            }
            checked_steps = 0
            for step in plan_b300["steps"]:
                cmd = step["cmd"]
                if len(cmd) >= 2 and Path(cmd[1]).name in in_repo_packers:
                    help_fl = in_repo_packers[Path(cmd[1]).name]
                    for fl in _extract_argv_flags(cmd):
                        self.assertIn(fl, help_fl, f"Step {step['id']} passed unknown flag {fl} to {Path(cmd[1]).name}")
                    checked_steps += 1
            self.assertEqual(checked_steps, 6)  # steps 1, 5, 6, 7a, 7b, 7c

    def test_minimax_m2_autodetect_exl3_mcg_and_verify_opme(self) -> None:
        """Auto-detect MiniMax-M2.7 EXL3 mcg, dry-run plan, and verify generated .jane + OPMEv001 v2 quant_kind=2."""
        import gen_mini_minimax_m2_jane as gmm
        import pack_minimax_m2_jane as pmm

        self.assertEqual(pmm.self_test(), 0)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ck = root / "minimax_m27_mcg"
            ck.mkdir()
            (ck / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["MiniMaxM2ForCausalLM"],
                        "model_type": "minimax_m2",
                        "num_hidden_layers": 62,
                        "hidden_size": 3072,
                        "intermediate_size": 1536,
                        "num_attention_heads": 48,
                        "num_key_value_heads": 8,
                        "head_dim": 128,
                        "rotary_dim": 64,
                        "num_local_experts": 256,
                        "num_experts_per_tok": 8,
                        "vocab_size": 200064,
                        "quantization_config": {"quant_method": "exl3", "codebook": "mcg", "bits": 2.0},
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(
                ck / "model-00001.safetensors",
                {
                    "model.layers.0.self_attn.q_proj.trellis": ("I16", [16, 16, 32], b"\x00" * (16 * 16 * 32 * 2)),
                    "model.layers.0.self_attn.q_proj.mcg": ("I32", [], struct.pack("<I", 0xCBAC1FED)),
                    "model.layers.0.self_attn.q_proj.suh": ("F16", [256], b"\x00" * 512),
                    "model.layers.0.self_attn.q_proj.svh": ("F16", [256], b"\x00" * 512),
                },
            )
            out_jane = root / "minimax_m27.jane"
            rc, out, err = _run_cli(["convert", "--auto", str(ck), "--out", str(out_jane), "--dry-run", "--json"])
            self.assertEqual(rc, 0, msg=err)
            plan = json.loads(out)
            self.assertEqual(plan["family"], "minimax_m2")
            self.assertEqual(plan["packer"], "pack_minimax_m2_jane.py")
            self.assertEqual(plan["source_format"], "exl3_mcg")

            # Generate real mini MiniMax-M2 EXL3_MCG .jane + .opme and verify via convert_auto.verify_artifact
            gen_dir = root / "mini_mm2"
            res = gmm.generate_mini_minimax_m2(gen_dir, expert_format="exl3_mcg", bits_x2=4)
            v_ok = ca.verify_artifact(Path(res["jane_path"]), expected_magic_group="jane")
            self.assertTrue(v_ok["verified"])
            self.assertEqual(v_ok["companion_opme"]["version"], 2)
            self.assertEqual(v_ok["companion_opme"]["quant_kind"], 2)
            self.assertEqual(v_ok["companion_opme"]["exl3_bits_x2"], 4)

            # Reject unsafe path traversal in tiered_opme_file
            bad_trav = root / "bad_mm2_trav.jane"
            _write_mock_jane(
                bad_trav,
                metadata={
                    "arch": "minimax_m2",
                    "arch_family": "minimax_m2",
                    "schema_version": 2,
                    "tiered_opme_file": "../escape.opme",
                },
            )
            with self.assertRaises(ca.VerificationError):
                ca.verify_artifact(bad_trav, expected_magic_group="jane")


if __name__ == "__main__":
    unittest.main(verbosity=2)
