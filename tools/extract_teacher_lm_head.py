#!/usr/bin/env python3
"""
Extract Exact Frozen Teacher `lm_head[draft_vocab_ids]` Rows as BF16 `.npz` Directly from `.jane`/`.optc`.

Directly consumes our local Phylotic `.jane` (`JANEv001` / `OPTCv001`) flagship teacher containers
without loading the full multi-GB file into RAM (streaming seek-only directory & tensor reads):
  - Qwen4-35B-A3B (`lm_head.{qlo,qhi,sc}`, `FMT_INT6_G32 = 4`, g=32, no H64)
  - Muse-Glimmer-1.5-30B (`lm_head.{q4,s1,s2}`, `FMT_NVFP4 = 2`, E2M1 + UE4M3 g16 + FP32 s2)
  - Mistral 5 Nano 95B (`lm_head.{trellis,suh,svh}`, `FMT_EXL3_MUL1 = 10`, mul1 `0x83DCD12D`, had_128)
  - Qwen 3.8 Flash-Next 125B (`lm_head.{trellis,suh,svh}`, `FMT_EXL3_MUL1 = 10`, mul1 `0x83DCD12D`, had_128)
  - Plus dense `BF16` (`FMT_BF16 = 0`), `FP32` (`FMT_FP32 = 1`), `FP16` (`FMT_FP16 = 11`),
    `H64-INT6` (`FMT_H64_INT6 = 3`, g=64 + H64), `INT8_ROW` (`FMT_INT8_ROW = 8`), and
    `FP8_E4M3` (`FMT_FP8_E4M3 = 9`).

Resolves `draft_vocab_ids` from ANY of:
  - `--drafter-jane <drafter.jane>` (`drafter.draft_vocab_ids`, `hydra.draft_vocab_ids`, or `draft_head.vocab_ids`)
  - `--tap-cache <dir|tap_cache_manifest.json>` (`vocab.draft_vocab_ids`)
  - `--traces <shards...> --draft-vocab-size <V> [--tokenizer <tokenizer.json>]` (builds exact `VocabTable`)
  - `--vocab-ids <file.npy|.npz|.json>`
  - `--all-rows` (extracts full `[V_teacher, H]`)

Writes a zero-pickle `lm_head_bf16.npz` containing:
  - `lm_head_bf16`: `uint16[V_draft, H]` (IEEE-754 RNE BF16)
  - `draft_vocab_ids`: `int32[V_draft]`
Directly consumable by:
  `tools/train_drafter_colab.py --init-lm-head <lm_head_bf16.npz> [--freeze-lm-head]`

Usage:
  python tools/extract_teacher_lm_head.py --teacher-jane model.jane --inspect
  python tools/extract_teacher_lm_head.py --teacher-jane model.jane --drafter-jane drafter.jane --out lm_head_bf16.npz
  python tools/extract_teacher_lm_head.py --teacher-jane model.jane --traces pkg/manifest.json --draft-vocab-size 32768 --tokenizer tokenizer.json --out lm_head_bf16.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO, Sequence

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import pack_optc as po

HDR_FMT = "<8sIIQQQQQ"
ENT_FMT = "<128sBBH4IQQQ"
HDR_SIZE = struct.calcsize(HDR_FMT)
ENT_SIZE = struct.calcsize(ENT_FMT)

FMT_BF16 = po.FMT_BF16           # 0
FMT_FP32 = po.FMT_FP32           # 1
FMT_NVFP4 = po.FMT_NVFP4         # 2
FMT_H64_INT6 = po.FMT_H64_INT6   # 3
FMT_INT6_G32 = po.FMT_INT6_G32   # 4
FMT_H64_INT8 = po.FMT_H64_INT8   # 7
FMT_INT8_ROW = po.FMT_INT8_ROW   # 8
FMT_FP8_E4M3 = po.FMT_FP8_E4M3   # 9
FMT_EXL3_MUL1 = 10
FMT_FP16 = 11

MUL1_CODEBOOK_MAGIC = 0x83DCD12D
VALID_EXL3_BITS_X2 = frozenset({2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16})

_LM_HEAD_CANDIDATE_STEMS: tuple[str, ...] = (
    "lm_head",
    "model.lm_head",
    "model.language_model.lm_head",
    "drafter.draft_lm_head",
    "hydra.lm_head",
)

_EMBED_FALLBACK_STEMS: tuple[str, ...] = (
    "embed_tokens",
    "model.embed_tokens",
    "model.language_model.embed_tokens",
)

_E2M1_LUT_F32 = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)

_H64_MAT_F32: np.ndarray | None = None
_HAD128_MAT_F32: np.ndarray | None = None
_MUL1_CODEBOOK_F32: np.ndarray | None = None
_EXL3_LANE_ROWS: np.ndarray | None = None
_EXL3_LANE_COLS: np.ndarray | None = None


@dataclass
class LmHeadSpec:
    stem: str
    kind: str  # bf16 | fp32 | fp16 | nvfp4 | h64_int6 | int6_g32 | exl3_mul1 | fp8_e4m3 | int8_row
    vocab_size: int
    hidden_size: int
    tensor_names: list[str]
    group_size: int = 0
    apply_h64: bool = False
    bits_x2: int = 0
    total_nbytes: int = 0


# ============================================================================
# Low-Level Math Helpers (BF16, H64, Hadamard-128, EXL3 mul1 Codebook)
# ============================================================================

def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 round-to-nearest-even FP32 -> BF16 stored as contiguous uint16."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32).copy()
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return np.where(is_nan, np.uint16(0x7FC0), (rounded >> np.uint32(16)).astype(np.uint16))


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Bit-exact BF16 (`uint16`) -> FP32 `float32` array."""
    u = np.ascontiguousarray(u16, dtype=np.uint16)
    return (u.astype(np.uint32) << np.uint32(16)).view(np.float32)


def bf16_u16_nonfinite_count(u16: np.ndarray) -> int:
    """Count NaN/Inf elements in a BF16 uint16 array (`exponent == 0xFF`)."""
    return int(np.count_nonzero((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_h64_matrix_f32() -> np.ndarray:
    global _H64_MAT_F32
    if _H64_MAT_F32 is None:
        h = np.array([[1.0]], dtype=np.float64)
        while h.shape[0] < 64:
            h = np.block([[h, h], [h, -h]])
        _H64_MAT_F32 = (h / 8.0).astype(np.float32)
    return _H64_MAT_F32


def _get_had128_matrix_f32() -> np.ndarray:
    global _HAD128_MAT_F32
    if _HAD128_MAT_F32 is None:
        h = np.array([[1.0]], dtype=np.float64)
        while h.shape[0] < 128:
            h = np.block([[h, h], [h, -h]])
        _HAD128_MAT_F32 = (h / math.sqrt(128.0)).astype(np.float32)
    return _HAD128_MAT_F32


def _get_mul1_codebook_f32() -> np.ndarray:
    """Exact 65,536-entry EXL3 `mul1` (`0x83DCD12D`) FP16 codebook matching `kernels/exl3_mul1_gemm.cuh`."""
    global _MUL1_CODEBOOK_F32
    if _MUL1_CODEBOOK_F32 is None:
        s = np.arange(65536, dtype=np.uint64)
        prod = (s * np.uint64(MUL1_CODEBOOK_MAGIC)) & np.uint64(0xFFFFFFFF)
        bsum = (
            (prod & np.uint64(0xFF))
            + ((prod >> np.uint64(8)) & np.uint64(0xFF))
            + ((prod >> np.uint64(16)) & np.uint64(0xFF))
            + ((prod >> np.uint64(24)) & np.uint64(0xFF))
        )
        h = (np.uint64(1024) + bsum).astype(np.float32)
        k_inv = float(np.frombuffer(struct.pack("<H", 0x1EEE), dtype=np.float16)[0])
        k_bias = float(np.frombuffer(struct.pack("<H", 0xC931), dtype=np.float16)[0])
        fp16_vals = (h * np.float32(k_inv) + np.float32(k_bias)).astype(np.float16)
        _MUL1_CODEBOOK_F32 = fp16_vals.astype(np.float32)
    return _MUL1_CODEBOOK_F32


def _get_exl3_tile_lane_coords() -> tuple[np.ndarray, np.ndarray]:
    """Exact 256-element `(row, col)` mapping inside a 16x16 EXL3 tile."""
    global _EXL3_LANE_ROWS, _EXL3_LANE_COLS
    if _EXL3_LANE_ROWS is None or _EXL3_LANE_COLS is None:
        rows = np.empty(256, dtype=np.int32)
        cols = np.empty(256, dtype=np.int32)
        for lane in range(32):
            r0 = (lane & 3) * 2
            c0 = lane >> 2
            r_list = (r0, r0 + 1, r0 + 8, r0 + 9, r0, r0 + 1, r0 + 8, r0 + 9)
            c_list = (c0, c0, c0, c0, c0 + 8, c0 + 8, c0 + 8, c0 + 8)
            for j in range(8):
                rows[lane * 8 + j] = r_list[j]
                cols[lane * 8 + j] = c_list[j]
        _EXL3_LANE_ROWS = rows
        _EXL3_LANE_COLS = cols
    return _EXL3_LANE_ROWS, _EXL3_LANE_COLS


# ============================================================================
# Streaming Seek-Only `.jane` / `.optc` Directory Reader
# ============================================================================

def read_jane_directory(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Parse `.jane` / `.optc` header, metadata JSON, and tensor directory WITHOUT reading tensor payloads."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Container not found: {p}")
    file_size = p.stat().st_size
    if file_size < HDR_SIZE:
        raise ValueError(f"Container too small ({file_size} bytes): {p}")

    with p.open("rb") as fh:
        magic, ver, n_tensors, dir_off, data_off, meta_off, meta_bytes, total_bytes = struct.unpack(
            HDR_FMT, fh.read(HDR_SIZE)
        )
        if magic not in po.VALID_MAGICS:
            raise ValueError(f"Invalid container magic {magic!r} in {p}")
        if ver != 1:
            raise ValueError(f"Unsupported container version {ver} in {p}")
        if total_bytes != file_size:
            raise ValueError(f"File size mismatch in {p}: header={total_bytes}, actual={file_size}")
        for lbl, off in (("meta_off", meta_off), ("dir_off", dir_off), ("data_off", data_off)):
            if off % po.ALIGN != 0:
                raise ValueError(f"{lbl}={off} not {po.ALIGN}-byte aligned in {p}")

        fh.seek(meta_off)
        meta_raw = fh.read(meta_bytes)
        meta = json.loads(meta_raw.decode("utf-8")) if meta_bytes > 0 else {}

        fh.seek(dir_off)
        dir_raw = fh.read(n_tensors * ENT_SIZE)
        if len(dir_raw) != n_tensors * ENT_SIZE:
            raise ValueError(f"Truncated tensor directory in {p}")

    entries: dict[str, dict[str, Any]] = {}
    for i in range(n_tensors):
        o = i * ENT_SIZE
        nb, fmt, ndim, _pad, s0, s1, s2, s3, off, nbytes, chk = struct.unpack_from(ENT_FMT, dir_raw, o)
        name = nb.split(b"\x00", 1)[0].decode("utf-8")
        shape = [int(x) for x in (s0, s1, s2, s3)[:ndim]]
        if off % po.ALIGN != 0:
            raise ValueError(f"Tensor {name} offset {off} not {po.ALIGN}-byte aligned in {p}")
        if off + nbytes > file_size:
            raise ValueError(f"Tensor {name} payload [{off}, {off + nbytes}) exceeds file size {file_size} in {p}")
        entries[name] = {
            "fmt": int(fmt),
            "shape": shape,
            "offset": int(off),
            "nbytes": int(nbytes),
            "checksum": int(chk),
        }
    return meta, entries


def _read_entry_full(fh: BinaryIO, entry: dict[str, Any], name: str, verify_checksum: bool = False) -> bytes:
    fh.seek(entry["offset"])
    raw = fh.read(entry["nbytes"])
    if len(raw) != entry["nbytes"]:
        raise ValueError(f"Short read for tensor {name}: expected {entry['nbytes']}, got {len(raw)}")
    if verify_checksum and entry["checksum"] != 0:
        actual = po.fnv1a_64(raw)
        if actual != entry["checksum"]:
            raise ValueError(f"FNV-1a checksum mismatch for {name}: expected {entry['checksum']}, got {actual}")
    return raw


def _read_entry_slice(fh: BinaryIO, entry: dict[str, Any], byte_off: int, byte_len: int, name: str) -> bytes:
    if byte_off < 0 or byte_len < 0 or byte_off + byte_len > entry["nbytes"]:
        raise ValueError(
            f"Slice [{byte_off}, {byte_off + byte_len}) out of bounds for {name} (nbytes={entry['nbytes']})"
        )
    fh.seek(entry["offset"] + byte_off)
    raw = fh.read(byte_len)
    if len(raw) != byte_len:
        raise ValueError(f"Short slice read for {name}: expected {byte_len}, got {len(raw)}")
    return raw


def detect_lm_head_spec(
    entries: dict[str, dict[str, Any]],
    *,
    stem_override: str = "",
    allow_embed_fallback: bool = True,
) -> LmHeadSpec:
    """Detect the `lm_head` tensor family, quantization format, and `(V, H)` shape from a container directory."""
    candidates: list[str] = []
    if stem_override.strip():
        candidates.append(stem_override.strip())
    else:
        candidates.extend(_LM_HEAD_CANDIDATE_STEMS)
        if allow_embed_fallback:
            candidates.extend(_EMBED_FALLBACK_STEMS)

    for stem in candidates:
        # 1) EXL3 mul1 triplet: <stem>.trellis (+ optional .suh, .svh)
        tr_name = f"{stem}.trellis"
        if tr_name in entries:
            te = entries[tr_name]
            if te["fmt"] != FMT_EXL3_MUL1:
                raise ValueError(f"Expected FMT_EXL3_MUL1 ({FMT_EXL3_MUL1}) for {tr_name}, got fmt={te['fmt']}")
            sh = te["shape"]
            if len(sh) != 3 or sh[2] % 8 != 0:
                raise ValueError(f"Invalid EXL3 trellis shape for {tr_name}: {sh}")
            bits_x2 = sh[2] // 8
            if bits_x2 not in VALID_EXL3_BITS_X2:
                raise ValueError(f"Unsupported EXL3 bits_x2={bits_x2} for {tr_name}")
            exp_tr_bytes = int(sh[0]) * int(sh[1]) * int(sh[2]) * 2
            if te["nbytes"] != exp_tr_bytes:
                raise ValueError(f"EXL3 trellis nbytes mismatch for {tr_name}: {te['nbytes']} != {exp_tr_bytes}")
            H = sh[0] * 16
            V = sh[1] * 16
            if H % 128 != 0 or V % 128 != 0:
                raise ValueError(f"EXL3 had_128 requires H,V % 128 == 0, got H={H}, V={V} for {tr_name}")
            tnames = [tr_name]
            tot_b = te["nbytes"]
            for suf, exp_dim in ((".suh", H), (".svh", V)):
                sn = f"{stem}{suf}"
                if sn in entries:
                    se = entries[sn]
                    if se["fmt"] != FMT_FP16:
                        raise ValueError(f"Expected FMT_FP16 ({FMT_FP16}) for {sn}, got fmt={se['fmt']}")
                    if se["nbytes"] != exp_dim * 2 or (se["shape"] and int(np.prod(se["shape"])) != exp_dim):
                        raise ValueError(
                            f"EXL3 scale {sn} shape/nbytes mismatch: shape={se['shape']}, nbytes={se['nbytes']} != {exp_dim * 2}"
                        )
                    tnames.append(sn)
                    tot_b += se["nbytes"]
            return LmHeadSpec(
                stem=stem,
                kind="exl3_mul1",
                vocab_size=V,
                hidden_size=H,
                tensor_names=tnames,
                bits_x2=bits_x2,
                total_nbytes=tot_b,
            )

        # 2) NVFP4 triplet: <stem>.q4, <stem>.s1, <stem>.s2
        q4_name, s1_name, s2_name = f"{stem}.q4", f"{stem}.s1", f"{stem}.s2"
        if q4_name in entries and s1_name in entries and s2_name in entries:
            e_q4, e_s1, e_s2 = entries[q4_name], entries[s1_name], entries[s2_name]
            if e_q4["fmt"] != FMT_NVFP4 or e_s1["fmt"] != FMT_NVFP4 or e_s2["fmt"] != FMT_FP32:
                raise ValueError(
                    f"Unexpected NVFP4 format tags for {stem}: "
                    f"q4={e_q4['fmt']}, s1={e_s1['fmt']}, s2={e_s2['fmt']}"
                )
            if len(e_s1["shape"]) != 2 or len(e_q4["shape"]) != 2:
                raise ValueError(f"Expected 2D NVFP4 shapes for {stem}, got q4={e_q4['shape']}, s1={e_s1['shape']}")
            V, ng = e_s1["shape"][0], e_s1["shape"][1]
            if e_q4["shape"][0] != V or e_q4["shape"][1] != ng:
                raise ValueError(f"NVFP4 q4/s1 shape mismatch for {stem}: q4={e_q4['shape']} vs s1={e_s1['shape']}")
            H = ng * 16
            if e_q4["nbytes"] != V * ng * 8:
                raise ValueError(f"NVFP4 q4 nbytes mismatch for {q4_name}: {e_q4['nbytes']} != {V * ng * 8}")
            if e_s1["nbytes"] != V * ng:
                raise ValueError(f"NVFP4 s1 nbytes mismatch for {s1_name}: {e_s1['nbytes']} != {V * ng}")
            if e_s2["nbytes"] != 4:
                raise ValueError(f"NVFP4 s2 nbytes mismatch for {s2_name}: {e_s2['nbytes']} != 4")
            return LmHeadSpec(
                stem=stem,
                kind="nvfp4",
                vocab_size=V,
                hidden_size=H,
                tensor_names=[q4_name, s1_name, s2_name],
                group_size=16,
                total_nbytes=e_q4["nbytes"] + e_s1["nbytes"] + e_s2["nbytes"],
            )

        # 3) Split-plane INT6 triplet: <stem>.qlo, <stem>.qhi, <stem>.sc (FMT_INT6_G32 or FMT_H64_INT6)
        qlo_name, qhi_name, sc_name = f"{stem}.qlo", f"{stem}.qhi", f"{stem}.sc"
        if qlo_name in entries and qhi_name in entries and sc_name in entries:
            e_lo, e_hi, e_sc = entries[qlo_name], entries[qhi_name], entries[sc_name]
            if len(e_lo["shape"]) != 2 or len(e_hi["shape"]) != 2 or len(e_sc["shape"]) != 2:
                raise ValueError(
                    f"Expected 2D split-INT6 shapes for {stem}: qlo={e_lo['shape']}, qhi={e_hi['shape']}, sc={e_sc['shape']}"
                )
            V = e_lo["shape"][0]
            H = e_lo["shape"][1] * 8
            if e_hi["shape"] != e_lo["shape"] or e_sc["shape"][0] != V:
                raise ValueError(
                    f"Split-INT6 shape mismatch for {stem}: qlo={e_lo['shape']}, qhi={e_hi['shape']}, sc={e_sc['shape']}"
                )
            sc_cols = e_sc["shape"][1]
            if sc_cols <= 0 or H % sc_cols != 0:
                raise ValueError(f"Invalid split-INT6 sc shape {e_sc['shape']} for H={H}")
            group_size = H // sc_cols
            fmt = e_lo["fmt"]
            if e_hi["fmt"] != fmt or e_sc["fmt"] != fmt:
                raise ValueError(
                    f"Split-INT6 fmt mismatch for {stem}: qlo={fmt}, qhi={e_hi['fmt']}, sc={e_sc['fmt']}"
                )
            if fmt == FMT_H64_INT6:
                kind = "h64_int6"
                apply_h64 = True
                if H % 64 != 0:
                    raise ValueError(f"H64-INT6 requires H % 64 == 0, got H={H}")
            elif fmt == FMT_INT6_G32:
                kind = "int6_g32"
                apply_h64 = False
            else:
                raise ValueError(f"Unexpected split-INT6 format tag fmt={fmt} for {qlo_name}")
            if e_lo["nbytes"] != V * (H // 8) * 4:
                raise ValueError(f"Split-INT6 qlo nbytes mismatch for {qlo_name}: {e_lo['nbytes']}")
            if e_hi["nbytes"] != V * (H // 8) * 2:
                raise ValueError(f"Split-INT6 qhi nbytes mismatch for {qhi_name}: {e_hi['nbytes']}")
            if e_sc["nbytes"] != V * sc_cols * 2:
                raise ValueError(f"Split-INT6 sc nbytes mismatch for {sc_name}: {e_sc['nbytes']}")
            return LmHeadSpec(
                stem=stem,
                kind=kind,
                vocab_size=V,
                hidden_size=H,
                tensor_names=[qlo_name, qhi_name, sc_name],
                group_size=group_size,
                apply_h64=apply_h64,
                total_nbytes=e_lo["nbytes"] + e_hi["nbytes"] + e_sc["nbytes"],
            )

        # 4) FP8-E4M3 per-row: <stem>.fp8, <stem>.sc
        fp8_name = f"{stem}.fp8"
        if fp8_name in entries and sc_name in entries:
            e_fp8, e_sc = entries[fp8_name], entries[sc_name]
            if e_fp8["fmt"] != FMT_FP8_E4M3 or e_sc["fmt"] != FMT_FP32:
                raise ValueError(
                    f"Unexpected FP8-E4M3 format tags for {stem}: fp8={e_fp8['fmt']}, sc={e_sc['fmt']}"
                )
            if len(e_fp8["shape"]) != 2:
                raise ValueError(f"Expected 2D shape for {fp8_name}, got {e_fp8['shape']}")
            V, H = e_fp8["shape"][0], e_fp8["shape"][1]
            if e_fp8["nbytes"] != V * H:
                raise ValueError(f"FP8-E4M3 nbytes mismatch for {fp8_name}: {e_fp8['nbytes']} != {V * H}")
            if e_sc["nbytes"] != V * 4:
                raise ValueError(f"FP8-E4M3 per-row sc nbytes mismatch for {sc_name}: {e_sc['nbytes']} != {V * 4}")
            return LmHeadSpec(
                stem=stem,
                kind="fp8_e4m3",
                vocab_size=V,
                hidden_size=H,
                tensor_names=[fp8_name, sc_name],
                total_nbytes=e_fp8["nbytes"] + e_sc["nbytes"],
            )

        # 5) INT8 per-row: <stem>.q8, <stem>.sc
        q8_name = f"{stem}.q8"
        if q8_name in entries and sc_name in entries and entries[q8_name]["fmt"] == FMT_INT8_ROW:
            e_q8, e_sc = entries[q8_name], entries[sc_name]
            if e_sc["fmt"] != FMT_FP32:
                raise ValueError(f"Expected FMT_FP32 per-row scale for {sc_name}, got fmt={e_sc['fmt']}")
            if len(e_q8["shape"]) != 2:
                raise ValueError(f"Expected 2D shape for {q8_name}, got {e_q8['shape']}")
            V, H = e_q8["shape"][0], e_q8["shape"][1]
            if e_q8["nbytes"] != V * H:
                raise ValueError(f"INT8-row nbytes mismatch for {q8_name}: {e_q8['nbytes']} != {V * H}")
            if e_sc["nbytes"] != V * 4:
                raise ValueError(f"INT8-row per-row sc nbytes mismatch for {sc_name}: {e_sc['nbytes']} != {V * 4}")
            return LmHeadSpec(
                stem=stem,
                kind="int8_row",
                vocab_size=V,
                hidden_size=H,
                tensor_names=[q8_name, sc_name],
                total_nbytes=e_q8["nbytes"] + e_sc["nbytes"],
            )

        # 6) Dense BF16 / FP32 / FP16: <stem>.weight or <stem>
        for dname in (f"{stem}.weight", stem):
            if dname in entries:
                e = entries[dname]
                if len(e["shape"]) != 2:
                    continue
                V, H = e["shape"][0], e["shape"][1]
                fmt = e["fmt"]
                if fmt == FMT_BF16:
                    kind = "bf16"
                    exp_b = V * H * 2
                elif fmt == FMT_FP32:
                    kind = "fp32"
                    exp_b = V * H * 4
                elif fmt == FMT_FP16:
                    kind = "fp16"
                    exp_b = V * H * 2
                else:
                    raise ValueError(f"Unsupported dense format fmt={fmt} for {dname}")
                if e["nbytes"] != exp_b:
                    raise ValueError(f"Dense {kind} nbytes mismatch for {dname}: {e['nbytes']} != {exp_b}")
                return LmHeadSpec(
                    stem=stem,
                    kind=kind,
                    vocab_size=V,
                    hidden_size=H,
                    tensor_names=[dname],
                    total_nbytes=e["nbytes"],
                )

    sample_keys = sorted(k for k in entries.keys() if "lm_head" in k or "embed" in k)[:12]
    raise ValueError(
        f"No supported lm_head tensor found (tried stems={candidates}; matching keys={sample_keys})"
    )


# ============================================================================
# Draft Vocab ID Resolution (Drafter .jane / Tap Cache / Traces / File / All)
# ============================================================================

def load_draft_vocab_ids_from_jane(drafter_jane: Path) -> np.ndarray:
    """Extract `int32` `draft_vocab_ids` from an existing EAGLE-3, Hydra, or DFlash-2 `.jane` container."""
    _, entries = read_jane_directory(drafter_jane)
    cand_names = ("drafter.draft_vocab_ids", "hydra.draft_vocab_ids", "draft_head.vocab_ids")
    hit = next((nm for nm in cand_names if nm in entries), None)
    if hit is None:
        raise ValueError(
            f"Drafter container {drafter_jane} contains none of {cand_names} "
            f"(available keys sample: {sorted(entries.keys())[:10]})"
        )
    e = entries[hit]
    with Path(drafter_jane).open("rb") as fh:
        raw = _read_entry_full(fh, e, hit, verify_checksum=False)
    vids = np.frombuffer(raw, dtype=np.int32).copy()
    if vids.size == 0:
        raise ValueError(f"Empty {hit} in {drafter_jane}")
    return vids


def load_draft_vocab_ids_from_tap_cache(tap_cache: Path) -> np.ndarray:
    """Extract `int32` `draft_vocab_ids` from a Stage-1 `tap_cache_manifest.json`."""
    mp = Path(tap_cache)
    if mp.is_dir():
        mp = mp / "tap_cache_manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"Tap cache manifest not found: {mp}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    vocab_obj = manifest.get("vocab")
    if not isinstance(vocab_obj, dict) or not vocab_obj.get("draft_vocab_ids"):
        raise ValueError(f"Tap cache manifest {mp} missing vocab.draft_vocab_ids")
    return np.asarray([int(x) for x in vocab_obj["draft_vocab_ids"]], dtype=np.int32)


def load_draft_vocab_ids_from_file(vocab_file: Path) -> np.ndarray:
    """Load `int32` `draft_vocab_ids` from `.npy`, `.npz`, or `.json`."""
    p = Path(vocab_file)
    if not p.is_file():
        raise FileNotFoundError(f"Vocab IDs file not found: {p}")
    suf = p.suffix.lower()
    if suf == ".npy":
        return np.asarray(np.load(p, allow_pickle=False), dtype=np.int32).reshape(-1)
    if suf == ".npz":
        with np.load(p, allow_pickle=False) as npz:
            for k in ("draft_vocab_ids", "vocab_ids", "ids"):
                if k in npz:
                    return np.asarray(npz[k], dtype=np.int32).reshape(-1)
            raise ValueError(f"Vocab .npz {p} missing draft_vocab_ids/vocab_ids (keys={list(npz.keys())})")
    if suf == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            return np.asarray([int(x) for x in obj], dtype=np.int32)
        if isinstance(obj, dict):
            if isinstance(obj.get("draft_vocab_ids"), list):
                return np.asarray([int(x) for x in obj["draft_vocab_ids"]], dtype=np.int32)
            if isinstance(obj.get("vocab"), dict) and isinstance(obj["vocab"].get("draft_vocab_ids"), list):
                return np.asarray([int(x) for x in obj["vocab"]["draft_vocab_ids"]], dtype=np.int32)
        raise ValueError(f"JSON file {p} must be a list of ints or contain 'draft_vocab_ids'")
    raise ValueError(f"Unsupported --vocab-ids format: {p}")


def load_draft_vocab_ids_from_traces(
    trace_inputs: Sequence[str | Path],
    draft_vocab_size: int,
    *,
    tokenizer_path: Path | None = None,
    max_records: int = 0,
) -> np.ndarray:
    """Build exact `VocabTable` from trace corpus and return `int32[draft_vocab_size]` `draft_vocab_ids`."""
    import train_drafter_colab as tr

    if draft_vocab_size <= 0:
        raise ValueError("--draft-vocab-size must be > 0 when resolving vocab from --traces")
    records = tr.load_trace_records(trace_inputs, max_records=max_records)
    vocab = tr.VocabTable.from_traces(
        records,
        draft_vocab_size=int(draft_vocab_size),
        tokenizer_path=tokenizer_path,
    )
    return np.ascontiguousarray(vocab.draft_vocab_ids, dtype=np.int32)


# ============================================================================
# Bounded-RAM Format-Specific Row Extractors & Sanity Verification
# ============================================================================

class _StreamingRowStats:
    """Computes exact row-norm statistics, BF16 round-trip cosine fidelity, and finiteness chunk-by-chunk."""

    def __init__(self, n_rows: int) -> None:
        self.row_norms = np.zeros((n_rows,), dtype=np.float64)
        self.cos_vals = np.ones((n_rows,), dtype=np.float64)
        self.non_zero_mask = np.zeros((n_rows,), dtype=bool)
        self.non_finite_f32 = 0
        self.non_finite_bf16 = 0
        self.sq_err_sum = 0.0
        self.sq_ref_sum = 0.0

    def update(self, dst_indices: np.ndarray, f32_rows: np.ndarray, bf16_u16_rows: np.ndarray) -> None:
        nf_f32 = int(np.count_nonzero(~np.isfinite(f32_rows)))
        nf_bf16 = bf16_u16_nonfinite_count(bf16_u16_rows)
        self.non_finite_f32 += nf_f32
        self.non_finite_bf16 += nf_bf16
        if nf_f32 > 0 or nf_bf16 > 0:
            raise ValueError(
                f"Detected non-finite values during lm_head extraction "
                f"(non_finite_f32={nf_f32}, non_finite_bf16={nf_bf16})"
            )

        rec_f32 = bf16_u16_to_f32(bf16_u16_rows).astype(np.float64, copy=False)
        ref_f64 = f32_rows.astype(np.float64, copy=False)
        ref_norm_sq = np.sum(ref_f64 * ref_f64, axis=-1)
        rec_norm_sq = np.sum(rec_f32 * rec_f32, axis=-1)
        ref_norm = np.sqrt(ref_norm_sq)
        rec_norm = np.sqrt(rec_norm_sq)
        dot = np.sum(ref_f64 * rec_f32, axis=-1)

        nz = (ref_norm > 1e-12) & (rec_norm > 1e-12)
        cos = np.ones_like(ref_norm)
        if np.any(nz):
            cos[nz] = np.clip(dot[nz] / (ref_norm[nz] * rec_norm[nz]), -1.0, 1.0)

        diff = rec_f32 - ref_f64
        self.sq_err_sum += float(np.sum(diff * diff))
        self.sq_ref_sum += float(np.sum(ref_norm_sq))
        self.row_norms[dst_indices] = rec_norm
        self.cos_vals[dst_indices] = cos
        self.non_zero_mask[dst_indices] = nz

    def finalize(self, out_u16: np.ndarray) -> dict[str, Any]:
        norms = self.row_norms
        n_total = int(norms.size)
        nz_idx = np.nonzero(self.non_zero_mask)[0]
        n_nz = int(nz_idx.size)
        zero_rows = n_total - n_nz
        if n_nz == 0:
            raise ValueError("Extracted lm_head matrix is all zeros (0 non-zero rows)")

        cos_nz = self.cos_vals[nz_idx]
        cos_mean = float(np.mean(cos_nz))
        cos_min = float(np.min(cos_nz))
        rel_l2 = math.sqrt(self.sq_err_sum / max(self.sq_ref_sum, 1e-30))
        if cos_mean < 0.999:
            raise ValueError(
                f"BF16 round-trip cosine fidelity check failed: mean_cos={cos_mean:.6f} < 0.999 "
                f"(min_cos={cos_min:.6f}, rel_l2={rel_l2:.6f})"
            )

        # Pairwise cosine diversity check on up to 128 deterministically strided non-zero rows
        sample_n = min(128, n_nz)
        sample_rows = nz_idx[np.linspace(0, n_nz - 1, sample_n, dtype=np.int64)]
        mat = bf16_u16_to_f32(out_u16[sample_rows]).astype(np.float64)
        mat_n = mat / np.maximum(np.linalg.norm(mat, axis=-1, keepdims=True), 1e-12)
        if sample_n >= 2:
            gram = mat_n @ mat_n.T
            off_mask = ~np.eye(sample_n, dtype=bool)
            off_vals = gram[off_mask]
            pair_cos_mean = float(np.mean(off_vals))
            pair_cos_abs_mean = float(np.mean(np.abs(off_vals)))
            pair_cos_max = float(np.max(off_vals))
        else:
            pair_cos_mean = 0.0
            pair_cos_abs_mean = 0.0
            pair_cos_max = 0.0

        return {
            "non_finite_f32_count": self.non_finite_f32,
            "non_finite_bf16_count": self.non_finite_bf16,
            "zero_norm_rows": zero_rows,
            "nonzero_rows": n_nz,
            "row_norm_min": round(float(np.min(norms)), 6),
            "row_norm_p5": round(float(np.percentile(norms, 5)), 6),
            "row_norm_median": round(float(np.median(norms)), 6),
            "row_norm_mean": round(float(np.mean(norms)), 6),
            "row_norm_p95": round(float(np.percentile(norms, 95)), 6),
            "row_norm_max": round(float(np.max(norms)), 6),
            "bf16_roundtrip_cos_mean": round(cos_mean, 7),
            "bf16_roundtrip_cos_min": round(cos_min, 7),
            "bf16_roundtrip_rel_l2": round(rel_l2, 7),
            "sample_pairwise_cos_mean": round(pair_cos_mean, 6),
            "sample_pairwise_abs_cos_mean": round(pair_cos_abs_mean, 6),
            "sample_pairwise_cos_max": round(pair_cos_max, 6),
        }


def _group_rows_by_chunk(row_ids: np.ndarray, chunk_rows: int) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Group `(dst_idx, src_row)` pairs by source row chunk `c = src_row // chunk_rows` in ascending disk order."""
    by_chunk: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for dst_i, src_r in enumerate(row_ids.tolist()):
        by_chunk[src_r // chunk_rows].append((dst_i, src_r))
    out: list[tuple[int, np.ndarray, np.ndarray]] = []
    for c in sorted(by_chunk.keys()):
        pairs = by_chunk[c]
        dst_arr = np.asarray([p[0] for p in pairs], dtype=np.int64)
        src_arr = np.asarray([p[1] for p in pairs], dtype=np.int64)
        out.append((c, dst_arr, src_arr))
    return out


def _extract_rows_exl3_mul1(
    fh: BinaryIO,
    entries: dict[str, dict[str, Any]],
    spec: LmHeadSpec,
    row_ids: np.ndarray,
    out_u16: np.ndarray,
    stats: _StreamingRowStats,
    verify_checksum: bool = False,
) -> None:
    """Bit-exact vectorized EXL3 `mul1` (`0x83DCD12D`, `had_128`) extraction over ONLY needed 128-row N-blocks."""
    stem = spec.stem
    H = spec.hidden_size
    V = spec.vocab_size
    bits_x2 = spec.bits_x2
    k_tiles = H // 16
    n_tiles = V // 16
    tile_u16 = 8 * bits_x2

    tr_name = f"{stem}.trellis"
    tr_raw = _read_entry_full(fh, entries[tr_name], tr_name, verify_checksum=verify_checksum)
    tr = np.frombuffer(tr_raw, dtype=np.uint16).reshape(k_tiles, n_tiles, tile_u16)

    suh_name = f"{stem}.suh"
    if suh_name in entries:
        suh_raw = _read_entry_full(fh, entries[suh_name], suh_name, verify_checksum=verify_checksum)
        suh_f32 = np.frombuffer(suh_raw, dtype=np.float16).reshape(H).astype(np.float32)
    else:
        suh_f32 = np.ones((H,), dtype=np.float32)

    svh_name = f"{stem}.svh"
    if svh_name in entries:
        svh_raw = _read_entry_full(fh, entries[svh_name], svh_name, verify_checksum=verify_checksum)
        svh_f32 = np.frombuffer(svh_raw, dtype=np.float16).reshape(V).astype(np.float32)
    else:
        svh_f32 = np.ones((V,), dtype=np.float32)

    total_words = 4 * bits_x2
    total_bits = total_words * 32
    pos = np.arange(256, dtype=np.int64)
    if (bits_x2 & 1) == 0:
        k_bits = bits_x2 >> 1
        end_bit = (pos + 1) * k_bits + total_bits
    else:
        ka = bits_x2 >> 1
        end_bit = (pos >> 1) * bits_x2 + np.where((pos & 1) != 0, bits_x2, ka) + total_bits
    start_bit = end_bit - 16
    w_lo_idx = (start_bit >> 5) % total_words
    w_hi_idx = ((end_bit - 1) >> 5) % total_words
    shifts = ((-end_bit) & 31).astype(np.uint64)

    cb = _get_mul1_codebook_f32()
    H128 = _get_had128_matrix_f32()
    lane_r, lane_c = _get_exl3_tile_lane_coords()
    k_blocks = H // 128

    # Group requested rows by 128-wide N-block so each block takes only 128 * H * 4B (~1.5 MB) working RAM!
    groups = _group_rows_by_chunk(row_ids, chunk_rows=128)
    w_hat = np.empty((k_tiles, 8, 16, 16), dtype=np.float32)

    for nb, dst_arr, src_arr in groups:
        local_offs = src_arr - (nb * 128)
        sub_u16 = np.ascontiguousarray(tr[:, nb * 8 : (nb + 1) * 8, :])
        sub_u32 = sub_u16.view(np.uint32)  # [k_tiles, 8, total_words]
        lo = sub_u32[:, :, w_lo_idx].astype(np.uint64)
        hi = sub_u32[:, :, w_hi_idx].astype(np.uint64)
        states = (((lo << np.uint64(32)) | hi) >> shifts) & np.uint64(0xFFFF)  # [k_tiles, 8, 256]
        vals = cb[states.astype(np.int32)]

        w_hat[:, :, lane_r, lane_c] = vals
        w_hat_2d = w_hat.transpose(0, 2, 1, 3).reshape(H, 128)

        # W_eff = diag(suh) @ (H_128 @ W_hat @ H_128) @ diag(svh) -> W_lm = W_eff.T [128, H]
        w_k = np.matmul(H128, w_hat_2d.reshape(k_blocks, 128, 128)).reshape(H, 128)
        w_k *= suh_f32[:, None]
        w_kn = np.matmul(w_k, H128)
        w_kn *= svh_f32[nb * 128 : (nb + 1) * 128][None, :]
        w_block_nk = np.ascontiguousarray(w_kn.T, dtype=np.float32)  # [128, H]

        f32_sel = np.ascontiguousarray(w_block_nk[local_offs], dtype=np.float32)
        u16_sel = f32_to_bf16_u16(f32_sel)
        out_u16[dst_arr] = u16_sel
        stats.update(dst_arr, f32_sel, u16_sel)


def extract_teacher_lm_head(
    teacher_jane: Path,
    draft_vocab_ids: np.ndarray,
    out_npz: Path,
    *,
    stem_override: str = "",
    allow_embed_fallback: bool = True,
    verify_checksum: bool = False,
    chunk_rows: int = 4096,
    vocab_source: str = "explicit",
) -> dict[str, Any]:
    """Extract frozen teacher `lm_head[draft_vocab_ids]` -> zero-pickle BF16 `.npz` with sanity verification."""
    t0 = time.perf_counter()
    teacher_path = Path(teacher_jane)
    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta, entries = read_jane_directory(teacher_path)
    spec = detect_lm_head_spec(
        entries,
        stem_override=stem_override,
        allow_embed_fallback=allow_embed_fallback,
    )

    row_ids = np.ascontiguousarray(draft_vocab_ids, dtype=np.int32).reshape(-1)
    if row_ids.size == 0:
        raise ValueError("draft_vocab_ids must be non-empty")
    min_id = int(row_ids.min())
    max_id = int(row_ids.max())
    if min_id < 0 or max_id >= spec.vocab_size:
        raise ValueError(
            f"draft_vocab_ids out of range [{min_id}, {max_id}] for teacher {spec.stem} vocab_size={spec.vocab_size}"
        )

    V_out = int(row_ids.size)
    H = spec.hidden_size
    out_u16 = np.empty((V_out, H), dtype=np.uint16)
    stats = _StreamingRowStats(V_out)
    eff_chunk = max(128, int(chunk_rows))

    with teacher_path.open("rb") as fh:
        # Optional full-tensor FNV-1a verification when requested
        if verify_checksum and spec.kind != "exl3_mul1":
            for tn in spec.tensor_names:
                _read_entry_full(fh, entries[tn], tn, verify_checksum=True)

        if spec.kind == "exl3_mul1":
            _extract_rows_exl3_mul1(
                fh, entries, spec, row_ids, out_u16, stats, verify_checksum=verify_checksum
            )

        elif spec.kind == "bf16":
            tname = spec.tensor_names[0]
            ent = entries[tname]
            row_bytes = H * 2
            for c, dst_arr, src_arr in _group_rows_by_chunk(row_ids, eff_chunk):
                r0 = c * eff_chunk
                r1 = min(spec.vocab_size, r0 + eff_chunk)
                raw = _read_entry_slice(fh, ent, r0 * row_bytes, (r1 - r0) * row_bytes, tname)
                chunk_u16 = np.frombuffer(raw, dtype=np.uint16).reshape(r1 - r0, H)
                u16_sel = np.ascontiguousarray(chunk_u16[src_arr - r0], dtype=np.uint16)
                out_u16[dst_arr] = u16_sel
                stats.update(dst_arr, bf16_u16_to_f32(u16_sel), u16_sel)

        elif spec.kind == "fp32":
            tname = spec.tensor_names[0]
            ent = entries[tname]
            row_bytes = H * 4
            for c, dst_arr, src_arr in _group_rows_by_chunk(row_ids, eff_chunk):
                r0 = c * eff_chunk
                r1 = min(spec.vocab_size, r0 + eff_chunk)
                raw = _read_entry_slice(fh, ent, r0 * row_bytes, (r1 - r0) * row_bytes, tname)
                chunk_f32 = np.frombuffer(raw, dtype=np.float32).reshape(r1 - r0, H)
                f32_sel = np.ascontiguousarray(chunk_f32[src_arr - r0], dtype=np.float32)
                u16_sel = f32_to_bf16_u16(f32_sel)
                out_u16[dst_arr] = u16_sel
                stats.update(dst_arr, f32_sel, u16_sel)

        elif spec.kind == "fp16":
            tname = spec.tensor_names[0]
            ent = entries[tname]
            row_bytes = H * 2
            for c, dst_arr, src_arr in _group_rows_by_chunk(row_ids, eff_chunk):
                r0 = c * eff_chunk
                r1 = min(spec.vocab_size, r0 + eff_chunk)
                raw = _read_entry_slice(fh, ent, r0 * row_bytes, (r1 - r0) * row_bytes, tname)
                chunk_f16 = np.frombuffer(raw, dtype=np.float16).reshape(r1 - r0, H)
                f32_sel = np.ascontiguousarray(chunk_f16[src_arr - r0], dtype=np.float32)
                u16_sel = f32_to_bf16_u16(f32_sel)
                out_u16[dst_arr] = u16_sel
                stats.update(dst_arr, f32_sel, u16_sel)

        elif spec.kind == "nvfp4":
            q4_name, s1_name, s2_name = spec.tensor_names
            e_q4, e_s1, e_s2 = entries[q4_name], entries[s1_name], entries[s2_name]
            s2_raw = _read_entry_full(fh, e_s2, s2_name, verify_checksum=False)
            s2 = np.float32(np.frombuffer(s2_raw, dtype=np.float32).reshape(-1)[0])
            ng = H // 16
            q4_row_b = H // 2
            s1_row_b = ng
            for c, dst_arr, src_arr in _group_rows_by_chunk(row_ids, eff_chunk):
                r0 = c * eff_chunk
                r1 = min(spec.vocab_size, r0 + eff_chunk)
                n_r = r1 - r0
                local_offs = src_arr - r0
                q4_raw = _read_entry_slice(fh, e_q4, r0 * q4_row_b, n_r * q4_row_b, q4_name)
                s1_raw = _read_entry_slice(fh, e_s1, r0 * s1_row_b, n_r * s1_row_b, s1_name)
                q4_sel = np.frombuffer(q4_raw, dtype=np.uint8).reshape(n_r, q4_row_b)[local_offs]
                s1_sel = np.frombuffer(s1_raw, dtype=np.uint8).reshape(n_r, s1_row_b)[local_offs]
                m = int(local_offs.size)
                vals = np.empty((m, H), dtype=np.float32)
                vals[:, 0::2] = _E2M1_LUT_F32[q4_sel & 0x0F]
                vals[:, 1::2] = _E2M1_LUT_F32[(q4_sel >> 4) & 0x0F]
                sc = po._fp8_e4m3fn_to_f32_numpy(s1_sel) * s2
                f32_sel = np.ascontiguousarray((vals.reshape(m, ng, 16) * sc[..., None]).reshape(m, H), dtype=np.float32)
                u16_sel = f32_to_bf16_u16(f32_sel)
                out_u16[dst_arr] = u16_sel
                stats.update(dst_arr, f32_sel, u16_sel)

        elif spec.kind in ("int6_g32", "h64_int6"):
            qlo_name, qhi_name, sc_name = spec.tensor_names
            e_lo, e_hi, e_sc = entries[qlo_name], entries[qhi_name], entries[sc_name]
            g_sz = spec.group_size
            qlo_cols = H // 8
            sc_cols = H // g_sz
            qlo_row_b = qlo_cols * 4
            qhi_row_b = qlo_cols * 2
            sc_row_b = sc_cols * 2
            h64_mat = _get_h64_matrix_f32() if spec.apply_h64 else None
            for c, dst_arr, src_arr in _group_rows_by_chunk(row_ids, eff_chunk):
                r0 = c * eff_chunk
                r1 = min(spec.vocab_size, r0 + eff_chunk)
                n_r = r1 - r0
                local_offs = src_arr - r0
                lo_raw = _read_entry_slice(fh, e_lo, r0 * qlo_row_b, n_r * qlo_row_b, qlo_name)
                hi_raw = _read_entry_slice(fh, e_hi, r0 * qhi_row_b, n_r * qhi_row_b, qhi_name)
                sc_raw = _read_entry_slice(fh, e_sc, r0 * sc_row_b, n_r * sc_row_b, sc_name)
                lo_sel = np.frombuffer(lo_raw, dtype=np.uint32).reshape(n_r, qlo_cols)[local_offs]
                hi_sel = np.frombuffer(hi_raw, dtype=np.uint16).reshape(n_r, qlo_cols)[local_offs]
                sc_sel = np.frombuffer(sc_raw, dtype=np.float16).reshape(n_r, sc_cols)[local_offs].astype(np.float32)
                m = int(local_offs.size)
                q = np.empty((m, qlo_cols, 8), dtype=np.float32)
                for i in range(8):
                    lo_i = ((lo_sel >> np.uint32(i * 4)) & np.uint32(0xF)).astype(np.int32)
                    hi_i = ((hi_sel >> np.uint16(i * 2)) & np.uint16(0x3)).astype(np.int32)
                    q[..., i] = ((lo_i | (hi_i << 4)) - 31).astype(np.float32)
                f32_sel = (q.reshape(m, sc_cols, g_sz) * sc_sel[..., None]).reshape(m, H)
                if h64_mat is not None:
                    f32_sel = (f32_sel.reshape(-1, 64) @ h64_mat).reshape(m, H)
                f32_sel = np.ascontiguousarray(f32_sel, dtype=np.float32)
                u16_sel = f32_to_bf16_u16(f32_sel)
                out_u16[dst_arr] = u16_sel
                stats.update(dst_arr, f32_sel, u16_sel)

        elif spec.kind in ("fp8_e4m3", "int8_row"):
            q_name, sc_name = spec.tensor_names
            e_q, e_sc = entries[q_name], entries[sc_name]
            q_dtype = np.uint8 if spec.kind == "fp8_e4m3" else np.int8
            for c, dst_arr, src_arr in _group_rows_by_chunk(row_ids, eff_chunk):
                r0 = c * eff_chunk
                r1 = min(spec.vocab_size, r0 + eff_chunk)
                n_r = r1 - r0
                local_offs = src_arr - r0
                q_raw = _read_entry_slice(fh, e_q, r0 * H, n_r * H, q_name)
                sc_raw = _read_entry_slice(fh, e_sc, r0 * 4, n_r * 4, sc_name)
                q_sel = np.frombuffer(q_raw, dtype=q_dtype).reshape(n_r, H)[local_offs]
                sc_sel = np.frombuffer(sc_raw, dtype=np.float32).reshape(n_r)[local_offs]
                q_f32 = po._fp8_e4m3fn_to_f32_numpy(q_sel) if spec.kind == "fp8_e4m3" else q_sel.astype(np.float32)
                f32_sel = np.ascontiguousarray(q_f32 * sc_sel[:, None], dtype=np.float32)
                u16_sel = f32_to_bf16_u16(f32_sel)
                out_u16[dst_arr] = u16_sel
                stats.update(dst_arr, f32_sel, u16_sel)

        else:
            raise ValueError(f"Unsupported lm_head format kind: {spec.kind!r}")

    sanity = stats.finalize(out_u16)

    # Write zero-pickle .npz directly via open binary file handle (never silently appends extra .npz)
    with out_path.open("wb") as out_fh:
        np.savez(
            out_fh,
            lm_head_bf16=np.ascontiguousarray(out_u16, dtype=np.uint16),
            draft_vocab_ids=np.ascontiguousarray(row_ids, dtype=np.int32),
        )

    # Read-back verification (`allow_pickle=False`, exact shapes/dtypes/finiteness)
    with np.load(out_path, allow_pickle=False) as check_npz:
        chk_w = check_npz["lm_head_bf16"]
        chk_v = check_npz["draft_vocab_ids"]
        if chk_w.dtype != np.uint16 or chk_w.shape != (V_out, H):
            raise RuntimeError(f"Read-back lm_head_bf16 mismatch: {chk_w.dtype} {chk_w.shape} != uint16 ({V_out}, {H})")
        if chk_v.dtype != np.int32 or chk_v.shape != (V_out,):
            raise RuntimeError(f"Read-back draft_vocab_ids mismatch: {chk_v.dtype} {chk_v.shape} != int32 ({V_out},)")
        if bf16_u16_nonfinite_count(chk_w) != 0:
            raise RuntimeError("Read-back lm_head_bf16 contains non-finite values")

    ids_list = row_ids.tolist()
    report = {
        "teacher_jane": str(teacher_path),
        "teacher_arch": str(meta.get("arch", meta.get("arch_family", "unknown"))),
        "lm_head_spec": asdict(spec),
        "vocab_source": str(vocab_source),
        "draft_vocab_size": V_out,
        "hidden_size": H,
        "vocab_ids_min": min_id,
        "vocab_ids_max": max_id,
        "vocab_ids_unique": len(set(ids_list)) == V_out,
        "vocab_ids_strictly_sorted": all(ids_list[i] < ids_list[i + 1] for i in range(V_out - 1)),
        "sanity": sanity,
        "output_path": str(out_path),
        "output_bytes": int(out_path.stat().st_size),
        "output_sha256": sha256_file(out_path),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return report


def inspect_teacher_jane(teacher_jane: Path, stem_override: str = "") -> dict[str, Any]:
    """Inspect `.jane` container metadata and `lm_head` tensor layout/format in milliseconds."""
    meta, entries = read_jane_directory(teacher_jane)
    spec = detect_lm_head_spec(entries, stem_override=stem_override, allow_embed_fallback=True)
    return {
        "teacher_jane": str(teacher_jane),
        "arch": meta.get("arch"),
        "arch_family": meta.get("arch_family"),
        "n_tensors": len(entries),
        "lm_head": asdict(spec),
        "lm_head_entries": {nm: entries[nm] for nm in spec.tensor_names},
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Extract exact frozen teacher lm_head[draft_vocab_ids] rows as BF16 .npz from .jane containers"
    )
    ap.add_argument("--teacher-jane", required=True, help="Path to teacher .jane/.optc container")
    ap.add_argument("--out", default="", help="Output BF16 .npz path (e.g. lm_head_bf16.npz)")
    ap.add_argument("--inspect", action="store_true", help="Inspect teacher .jane lm_head tensor names/format and exit")
    ap.add_argument("--stem", default="", help="Optional explicit lm_head tensor stem override (default: auto-detect)")
    ap.add_argument("--no-embed-fallback", action="store_true", help="Fail if no explicit lm_head exists (do not fall back to embed_tokens)")
    # Draft vocab ID sources
    ap.add_argument("--drafter-jane", default="", help="Existing drafter .jane container supplying draft_vocab_ids")
    ap.add_argument("--tap-cache", default="", help="Tap cache directory or tap_cache_manifest.json supplying vocab.draft_vocab_ids")
    ap.add_argument("--traces", nargs="+", default=[], help="Trace JSONL(.gz/.zst) / manifest.json to construct VocabTable")
    ap.add_argument("--draft-vocab-size", type=int, default=0, help="Draft vocab size (required when using --traces)")
    ap.add_argument("--tokenizer", default="", help="Optional HF tokenizer.json (used with --traces)")
    ap.add_argument("--max-records", type=int, default=0, help="Optional record cap when building VocabTable from --traces")
    ap.add_argument("--vocab-ids", default="", help="Optional .npy / .npz / .json file containing draft_vocab_ids")
    ap.add_argument("--all-rows", action="store_true", help="Extract all teacher lm_head rows [0..V_teacher-1]")
    # Extraction options
    ap.add_argument("--chunk-rows", type=int, default=4096, help="Source row chunk size for bounded-RAM streaming reads")
    ap.add_argument("--verify-checksum", action="store_true", help="Verify FNV-1a checksums on lm_head tensors")
    ap.add_argument("--report-json", default="", help="Optional path to write full extraction sanity report JSON")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    teacher_path = Path(args.teacher_jane)
    if args.inspect:
        info = inspect_teacher_jane(teacher_path, stem_override=args.stem)
        print(json.dumps(info, indent=2))
        return

    if not args.out:
        ap.error("--out <lm_head_bf16.npz> is required unless --inspect is set")

    sources_set = sum(
        bool(x)
        for x in (args.drafter_jane, args.tap_cache, args.traces, args.vocab_ids, args.all_rows)
    )
    if sources_set != 1:
        ap.error(
            "Specify exactly ONE draft_vocab_ids source: "
            "--drafter-jane, --tap-cache, --traces (+ --draft-vocab-size), --vocab-ids, or --all-rows"
        )

    if args.drafter_jane:
        vids = load_draft_vocab_ids_from_jane(Path(args.drafter_jane))
        v_src = f"drafter_jane:{args.drafter_jane}"
    elif args.tap_cache:
        vids = load_draft_vocab_ids_from_tap_cache(Path(args.tap_cache))
        v_src = f"tap_cache:{args.tap_cache}"
    elif args.traces:
        vids = load_draft_vocab_ids_from_traces(
            args.traces,
            draft_vocab_size=args.draft_vocab_size,
            tokenizer_path=Path(args.tokenizer) if args.tokenizer else None,
            max_records=args.max_records,
        )
        v_src = f"traces:{args.traces[0]}"
    elif args.vocab_ids:
        vids = load_draft_vocab_ids_from_file(Path(args.vocab_ids))
        v_src = f"vocab_ids:{args.vocab_ids}"
    else:
        _, entries = read_jane_directory(teacher_path)
        spec = detect_lm_head_spec(
            entries,
            stem_override=args.stem,
            allow_embed_fallback=not args.no_embed_fallback,
        )
        vids = np.arange(spec.vocab_size, dtype=np.int32)
        v_src = "all_rows"

    report = extract_teacher_lm_head(
        teacher_path,
        vids,
        Path(args.out),
        stem_override=args.stem,
        allow_embed_fallback=not args.no_embed_fallback,
        verify_checksum=args.verify_checksum,
        chunk_rows=args.chunk_rows,
        vocab_source=v_src,
    )
    if args.report_json:
        rp = Path(args.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    s = report["sanity"]
    sp = report["lm_head_spec"]
    print(
        f"[OK] Extracted {sp['stem']} ({sp['kind']}) [{report['draft_vocab_size']}x{report['hidden_size']}] "
        f"-> {report['output_path']} ({report['output_bytes']/1e6:.2f} MB) in {report['elapsed_s']:.2f}s | "
        f"norm(med={s['row_norm_median']:.4f}, min={s['row_norm_min']:.4f}, max={s['row_norm_max']:.4f}, zero={s['zero_norm_rows']}) | "
        f"bf16_cos(mean={s['bf16_roundtrip_cos_mean']:.6f}, min={s['bf16_roundtrip_cos_min']:.6f}) | "
        f"pair_cos(abs_mean={s['sample_pairwise_abs_cos_mean']:.4f}) | non_finite=0"
    )


if __name__ == "__main__":
    main()
