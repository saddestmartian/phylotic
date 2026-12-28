#!/usr/bin/env python3
"""Offline Quantized `hydra.lm_head` Repacker for `hydra_eagle_archc_v1` `.jane` containers.

Reads an existing BF16 `hydra_eagle_archc_v1` `.jane` container (`JANEv001`), quantizes
`hydra.lm_head.weight` (`[V_draft, H]`) to:
  - `h64_int6` (default, `FMT_H64_INT6 = 3`, 6.25 bpw):
      * `hydra.lm_head.qlo` [V_draft, H // 8]  uint32 (4-bit low nibbles)
      * `hydra.lm_head.qhi` [V_draft, H // 8]  uint16 (2-bit high bits)
      * `hydra.lm_head.sc`  [V_draft, H // 64] fp16   (per-64 group scales)
  - `nvfp4` (optional, `FMT_NVFP4 = 2`, 4.50 bpw):
      * `hydra.lm_head.q4`  [V_draft, H // 16] uint64 (16x E2M1 nibbles)
      * `hydra.lm_head.s1`  [V_draft, H // 16] uint8  (UE4M3 block-16 scales)
      * `hydra.lm_head.s2`  [1]                fp32   (global tensor scale)

Preserves all other 34 tensors and metadata JSON verbatim (`JANEv001` magic, 256-byte alignment,
and FNV-1a 64-bit checksums), verifies logit cosine similarity >= 0.999 against BF16 `lm_head`,
and leaves the original `.jane` untouched.

Usage:
  python tools/repack_hydra_lm_head.py --input C:\\models\\phylotic\\drafters_b300\\nano_hydra_b4.jane
  python tools/repack_hydra_lm_head.py --dir C:\\models\\phylotic\\drafters_b300
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import pack_optc as po

HDR_FMT = "<8sIIQQQQQ"
HDR_SIZE = struct.calcsize(HDR_FMT)
ENT_FMT = "<128sBBH4IQQQ"
ENT_SIZE = struct.calcsize(ENT_FMT)

FNV1A_OFFSET_BASIS = 14695981039346656037
FNV1A_PRIME = 1099511628211
FNV1A_MAX_AUTO_BYTES = 2_000_000  # Matches pack_optc.OptcContainerWriter


def fnv1a_64_fast(data: bytes | memoryview) -> int:
    """Exact FNV-1a 64-bit hash matching C++ `optc::fnv1a_64` and `pack_optc.fnv1a_64`."""
    return po.fnv1a_64(data)


def bf16_bytes_to_f32(raw: bytes | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    """Bit-exact BF16 (uint16 payload) -> float32 ndarray."""
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def h64_matrix_f32() -> np.ndarray:
    """Normalized 64x64 Walsh-Hadamard matrix matching `pack_optc._h64_matrix` and `h64_int6_gemv.cuh`."""
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < 64:
        H = np.block([[H, H], [H, -H]])
    return (H / np.float32(math.sqrt(64.0))).astype(np.float32)


def pack_h64_int6_numpy(
    w_f32: np.ndarray,
    group_size: int = 64,
    apply_h64: bool = True,
    chunk_rows: int = 4096,
) -> tuple[bytes, bytes, bytes]:
    """Pure-NumPy bit-exact equivalent of `pack_optc.pack_split_int6_tensor` (H64-INT6, g=64).

    Returns `(qlo_u32_bytes, qhi_u16_bytes, sc_fp16_bytes)`.
    """
    assert w_f32.ndim == 2, f"Expected 2D [N, K], got {w_f32.shape}"
    N, K = int(w_f32.shape[0]), int(w_f32.shape[1])
    if K % group_size != 0 or K % 64 != 0:
        raise ValueError(f"H64-INT6 requires K divisible by 64 and {group_size}, got shape {(N, K)}")

    H64 = h64_matrix_f32() if apply_h64 else None
    ng = K // group_size
    k8 = K // 8
    qlo_all = np.empty((N, k8), dtype=np.uint32)
    qhi_all = np.empty((N, k8), dtype=np.uint16)
    sc_all = np.empty((N, ng), dtype=np.float16)

    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        C = r1 - r0
        wf = np.ascontiguousarray(w_f32[r0:r1], dtype=np.float32)
        if H64 is not None:
            wf = (wf.reshape(-1, 64) @ H64).reshape(C, K)
        wg = wf.reshape(C, ng, group_size)
        sc = np.maximum(np.abs(wg).max(axis=-1) / np.float32(31.0), np.float32(1e-8)).astype(np.float16)
        q = np.clip(np.rint(wg / sc.astype(np.float32)[..., None]), -31.0, 31.0).astype(np.int32) + 31
        q8 = q.reshape(C, k8, 8)
        lo8 = np.zeros((C, k8), dtype=np.uint32)
        hi8 = np.zeros((C, k8), dtype=np.uint16)
        for i in range(8):
            qi = q8[..., i]
            lo8 |= (qi & 0xF).astype(np.uint32) << np.uint32(i * 4)
            hi8 |= ((qi >> 4) & 0x3).astype(np.uint16) << np.uint16(i * 2)
        qlo_all[r0:r1] = lo8
        qhi_all[r0:r1] = hi8
        sc_all[r0:r1] = sc

    return qlo_all.tobytes(), qhi_all.tobytes(), sc_all.tobytes()


def dequant_h64_int6_numpy(
    qlo_bytes: bytes | memoryview,
    qhi_bytes: bytes | memoryview,
    sc_bytes: bytes | memoryview,
    N: int,
    K: int,
    group_size: int = 64,
    apply_h64_inverse: bool = False,
    chunk_rows: int = 4096,
) -> np.ndarray:
    """Dequantize split-plane H64-INT6 into rotated domain (or original domain if `apply_h64_inverse=True`)."""
    k8 = K // 8
    ng = K // group_size
    qlo = np.frombuffer(qlo_bytes, dtype=np.uint32).reshape(N, k8)
    qhi = np.frombuffer(qhi_bytes, dtype=np.uint16).reshape(N, k8)
    sc = np.frombuffer(sc_bytes, dtype=np.float16).reshape(N, ng)
    H64 = h64_matrix_f32() if apply_h64_inverse else None
    out = np.empty((N, K), dtype=np.float32)

    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        C = r1 - r0
        lo = qlo[r0:r1]
        hi = qhi[r0:r1]
        q8 = np.empty((C, k8, 8), dtype=np.int32)
        for i in range(8):
            q8[..., i] = ((lo >> np.uint32(i * 4)) & np.uint32(0xF)).astype(np.int32) | (
                (((hi >> np.uint16(i * 2)) & np.uint16(0x3)).astype(np.int32)) << 4
            )
        qf = (q8.reshape(C, ng, group_size) - 31).astype(np.float32)
        rec = (qf * sc[r0:r1].astype(np.float32)[..., None]).reshape(C, K)
        if H64 is not None:
            rec = (rec.reshape(-1, 64) @ H64).reshape(C, K)
        out[r0:r1] = rec
    return out


_E2M1_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def pack_nvfp4_numpy(w_f32: np.ndarray, chunk_rows: int = 4096) -> tuple[bytes, bytes, bytes]:
    """Pure-NumPy bit-exact equivalent of `pack_optc.pack_nvfp4_tensor` for 2D [Out, In].

    Returns `(q4_uint64_bytes, s1_ue4m3_bytes, s2_fp32_bytes)`.
    """
    assert w_f32.ndim == 2, f"NVFP4 packer expects 2D [Out, In], got {w_f32.shape}"
    Out, In = int(w_f32.shape[0]), int(w_f32.shape[1])
    if In % 16 != 0:
        raise ValueError(f"NVFP4 requires K%16==0, got shape {(Out, In)}")
    ng = In // 16

    amax = float(np.abs(w_f32).max()) if w_f32.size > 0 else 0.0
    amax = max(amax, 1e-12)
    s2 = np.float32(amax / (6.0 * 448.0))

    q4_all = np.empty((Out, ng), dtype=np.uint64)
    s1_all = np.empty((Out, ng), dtype=np.uint8)

    for r0 in range(0, Out, chunk_rows):
        r1 = min(Out, r0 + chunk_rows)
        C = r1 - r0
        wf = np.ascontiguousarray(w_f32[r0:r1], dtype=np.float32).reshape(C, ng, 16)
        bmax = np.abs(wf).max(axis=-1)
        s1_u8 = po._f32_to_fp8_e4m3fn_numpy(np.clip(bmax / (np.float32(6.0) * s2), np.float32(2.0 ** -9), np.float32(448.0)))
        s1_f = po._fp8_e4m3fn_to_f32_numpy(s1_u8)
        sc = np.maximum(s1_f * s2, np.float32(1e-12))[..., None]
        xs = wf / sc
        sign = (xs < 0).astype(np.uint8) * np.uint8(8)
        ax = np.minimum(np.abs(xs), np.float32(6.0))
        mag = np.where(
            ax < 0.25, 0,
            np.where(ax < 0.75, 1,
            np.where(ax < 1.25, 2,
            np.where(ax < 1.75, 3,
            np.where(ax < 2.50, 4,
            np.where(ax < 3.50, 5,
            np.where(ax < 5.00, 6, 7))))))
        ).astype(np.uint8)
        nib = (sign | mag).astype(np.uint64)
        packed = np.zeros((C, ng), dtype=np.uint64)
        for i in range(16):
            packed |= nib[..., i] << np.uint64(i * 4)
        q4_all[r0:r1] = packed
        s1_all[r0:r1] = s1_u8

    s2_arr = np.array([s2], dtype=np.float32)
    return q4_all.tobytes(), s1_all.tobytes(), s2_arr.tobytes()


def dequant_nvfp4_numpy(
    q4_bytes: bytes | memoryview,
    s1_bytes: bytes | memoryview,
    s2_bytes: bytes | memoryview,
    Out: int,
    In: int,
    chunk_rows: int = 4096,
) -> np.ndarray:
    """Exact CPU dequantizer for 2D NVFP4 (E2M1 + UE4M3 g16 + FP32 s2)."""
    ng = In // 16
    q4 = np.frombuffer(q4_bytes, dtype=np.uint64).reshape(Out, ng)
    s1 = np.frombuffer(s1_bytes, dtype=np.uint8).reshape(Out, ng)
    s2 = float(np.frombuffer(s2_bytes, dtype=np.float32)[0])
    out = np.empty((Out, In), dtype=np.float32)

    for r0 in range(0, Out, chunk_rows):
        r1 = min(Out, r0 + chunk_rows)
        C = r1 - r0
        p = q4[r0:r1]
        sc = (po._fp8_e4m3fn_to_f32_numpy(s1[r0:r1]) * np.float32(s2))[..., None]
        vals = np.empty((C, ng, 16), dtype=np.float32)
        for i in range(16):
            nib = ((p >> np.uint64(i * 4)) & np.uint64(0xF)).astype(np.uint8)
            sign = np.where((nib & 0x8) != 0, -1.0, 1.0).astype(np.float32)
            vals[..., i] = sign * _E2M1_LUT[nib & 0x7]
        out[r0:r1] = (vals * sc).reshape(C, In)
    return out


@dataclass
class JaneEntry:
    name: str
    fmt: int
    ndim: int
    shape: list[int]
    data_offset: int
    nbytes: int
    fnv1a_64: int


def read_jane_directory(path: Path) -> tuple[bytes, bytes, dict[str, Any], list[JaneEntry], int]:
    """Read header, raw metadata bytes, parsed metadata dict, and tensor directory from a `.jane`/`.optc` file."""
    file_size = path.stat().st_size
    if file_size < HDR_SIZE:
        raise ValueError(f"Truncated container: {path} ({file_size} bytes)")
    with path.open("rb") as f:
        magic, ver, cnt, dir_off, data_off, meta_off, meta_bytes, total_bytes = struct.unpack(
            HDR_FMT, f.read(HDR_SIZE)
        )
        if magic not in po.VALID_MAGICS or ver != 1:
            raise ValueError(f"Invalid magic/version in {path}: magic={magic!r}, ver={ver}")
        if total_bytes != file_size:
            raise ValueError(f"Header total_file_bytes={total_bytes} != actual {file_size} in {path}")
        f.seek(meta_off)
        meta_raw = f.read(meta_bytes)
        meta = json.loads(meta_raw.decode("utf-8"))
        f.seek(dir_off)
        entries: list[JaneEntry] = []
        for _ in range(cnt):
            nb, fmt, ndim, _res, s0, s1, s2, s3, off, nbytes, chk = struct.unpack(ENT_FMT, f.read(ENT_SIZE))
            name = nb.split(b"\x00", 1)[0].decode("utf-8")
            if off % po.ALIGN != 0:
                raise ValueError(f"Unaligned tensor offset {off} for {name} in {path}")
            if off + nbytes > file_size:
                raise ValueError(f"Out-of-bounds tensor {name} in {path}")
            entries.append(JaneEntry(name, fmt, ndim, [s0, s1, s2, s3][:ndim], off, nbytes, chk))
    return magic, meta_raw, meta, entries, total_bytes


def verify_logits_cosine(
    w_bf16_f32: np.ndarray,
    quant_format: str,
    quant_blobs: tuple[bytes, bytes, bytes],
    n_probes: int = 24,
    seed: int = 20261228,
    chunk_rows: int = 4096,
) -> dict[str, float]:
    """Compute exact BF16 vs quantized LM-head logit cosine similarity, top-1 match, and top-4 recall."""
    V, H = int(w_bf16_f32.shape[0]), int(w_bf16_f32.shape[1])
    rng = np.random.default_rng(seed)
    # Mix standard Gaussian probes + spiked-channel probes (matching post-RMSNorm hidden states)
    X = rng.standard_normal((n_probes, H)).astype(np.float32)
    X /= (np.linalg.norm(X, axis=-1, keepdims=True) / math.sqrt(float(H)) + 1e-12)
    half = n_probes // 2
    if half > 0:
        spike_cols = rng.integers(0, H, size=(half, min(8, H)))
        for i in range(half):
            X[i, spike_cols[i]] *= 4.0

    y_ref = np.empty((n_probes, V), dtype=np.float32)
    y_q = np.empty((n_probes, V), dtype=np.float32)

    if quant_format == "h64_int6":
        H64 = h64_matrix_f32()
        X_rot = (X.reshape(-1, 64) @ H64).reshape(n_probes, H).astype(np.float16).astype(np.float32)
        qlo_b, qhi_b, sc_b = quant_blobs
        k8 = H // 8
        ng = H // 64
        qlo = np.frombuffer(qlo_b, dtype=np.uint32).reshape(V, k8)
        qhi = np.frombuffer(qhi_b, dtype=np.uint16).reshape(V, k8)
        sc = np.frombuffer(sc_b, dtype=np.float16).reshape(V, ng)
        for r0 in range(0, V, chunk_rows):
            r1 = min(V, r0 + chunk_rows)
            C = r1 - r0
            y_ref[:, r0:r1] = X @ w_bf16_f32[r0:r1].T
            lo = qlo[r0:r1]
            hi = qhi[r0:r1]
            q8 = np.empty((C, k8, 8), dtype=np.int32)
            for i in range(8):
                q8[..., i] = ((lo >> np.uint32(i * 4)) & np.uint32(0xF)).astype(np.int32) | (
                    (((hi >> np.uint16(i * 2)) & np.uint16(0x3)).astype(np.int32)) << 4
                )
            w_rot_q = ((q8.reshape(C, ng, 64) - 31).astype(np.float32) * sc[r0:r1].astype(np.float32)[..., None]).reshape(C, H)
            y_q[:, r0:r1] = X_rot @ w_rot_q.T
    elif quant_format == "nvfp4":
        X_f16 = X.astype(np.float16).astype(np.float32)
        q4_b, s1_b, s2_b = quant_blobs
        ng = H // 16
        q4 = np.frombuffer(q4_b, dtype=np.uint64).reshape(V, ng)
        s1 = np.frombuffer(s1_b, dtype=np.uint8).reshape(V, ng)
        s2 = np.float32(np.frombuffer(s2_b, dtype=np.float32)[0])
        for r0 in range(0, V, chunk_rows):
            r1 = min(V, r0 + chunk_rows)
            C = r1 - r0
            y_ref[:, r0:r1] = X @ w_bf16_f32[r0:r1].T
            p = q4[r0:r1]
            sc = (po._fp8_e4m3fn_to_f32_numpy(s1[r0:r1]) * s2)[..., None]
            vals = np.empty((C, ng, 16), dtype=np.float32)
            for i in range(16):
                nib = ((p >> np.uint64(i * 4)) & np.uint64(0xF)).astype(np.uint8)
                sign = np.where((nib & 0x8) != 0, -1.0, 1.0).astype(np.float32)
                vals[..., i] = sign * _E2M1_LUT[nib & 0x7]
            w_q = (vals * sc).reshape(C, H)
            y_q[:, r0:r1] = X_f16 @ w_q.T
    else:
        raise ValueError(f"Unsupported quant_format: {quant_format}")

    dots = np.sum(y_ref * y_q, axis=-1, dtype=np.float64)
    n_ref = np.linalg.norm(y_ref.astype(np.float64), axis=-1)
    n_q = np.linalg.norm(y_q.astype(np.float64), axis=-1)
    cos = dots / np.maximum(n_ref * n_q, 1e-12)
    rel_l2 = np.linalg.norm((y_ref - y_q).astype(np.float64), axis=-1) / np.maximum(n_ref, 1e-12)

    top1_ref = np.argmax(y_ref, axis=-1)
    top1_q = np.argmax(y_q, axis=-1)
    top1_match = float(np.mean(top1_ref == top1_q))

    k4 = min(4, V)
    top4_ref = np.argpartition(y_ref, -k4, axis=-1)[:, -k4:]
    top4_q = np.argpartition(y_q, -k4, axis=-1)[:, -k4:]
    recalls = []
    for i in range(n_probes):
        s_ref = set(int(x) for x in top4_ref[i])
        s_q = set(int(x) for x in top4_q[i])
        recalls.append(len(s_ref & s_q) / float(k4))

    return {
        "mean_cosine": float(np.mean(cos)),
        "min_cosine": float(np.min(cos)),
        "max_cosine": float(np.max(cos)),
        "mean_rel_l2": float(np.mean(rel_l2)),
        "top1_match": top1_match,
        "top4_recall": float(np.mean(recalls)),
    }


def default_output_path(in_path: Path, quant_format: str) -> Path:
    suffix_tag = "_h64" if quant_format == "h64_int6" else "_q4"
    stem = in_path.stem
    if stem.endswith(suffix_tag):
        return in_path.with_name(f"{stem}_repacked{in_path.suffix}")
    return in_path.with_name(f"{stem}{suffix_tag}{in_path.suffix}")


def repack_hydra_jane(
    in_path: Path,
    out_path: Path | None = None,
    quant_format: str = "h64_int6",
    min_cosine: float = 0.999,
    n_probes: int = 24,
    verify_output: bool = True,
) -> dict[str, Any]:
    """Repack a BF16 `hydra_eagle_archc_v1` `.jane` container with quantized `hydra.lm_head`."""
    t0 = time.time()
    in_path = Path(in_path)
    if out_path is None:
        out_path = default_output_path(in_path, quant_format)
    else:
        out_path = Path(out_path)

    if out_path.resolve() == in_path.resolve():
        raise ValueError(f"Refusing to overwrite input .jane in place: {in_path}")
    if quant_format not in ("h64_int6", "nvfp4"):
        raise ValueError(f"Unsupported quant_format={quant_format!r}; expected 'h64_int6' or 'nvfp4'")

    magic, meta_raw, meta, entries, orig_bytes = read_jane_directory(in_path)
    if magic != po.JANE_MAGIC:
        raise ValueError(f"Expected JANEv001 magic in {in_path}, got {magic!r}")
    if meta.get("arch") != "hydra_eagle_archc_v1":
        raise ValueError(f"Expected arch='hydra_eagle_archc_v1', got {meta.get('arch')!r}")

    lm_entry = None
    for e in entries:
        if e.name == "hydra.lm_head.weight":
            lm_entry = e
            break
    if lm_entry is None:
        raise ValueError(f"{in_path} does not contain BF16 'hydra.lm_head.weight' (already quantized?)")
    if lm_entry.fmt != po.FMT_BF16 or len(lm_entry.shape) != 2:
        raise ValueError(f"Expected BF16 2D hydra.lm_head.weight, got fmt={lm_entry.fmt} shape={lm_entry.shape}")

    V, H = int(lm_entry.shape[0]), int(lm_entry.shape[1])
    if quant_format == "h64_int6" and (H % 64 != 0):
        raise ValueError(f"H={H} must be divisible by 64 for H64-INT6")
    if quant_format == "nvfp4" and (H % 16 != 0):
        raise ValueError(f"H={H} must be divisible by 16 for NVFP4")

    # Read BF16 lm_head payload & quantize
    with in_path.open("rb") as f:
        f.seek(lm_entry.data_offset)
        lm_raw = f.read(lm_entry.nbytes)
        if lm_entry.fnv1a_64 != 0 and fnv1a_64_fast(lm_raw) != lm_entry.fnv1a_64:
            raise ValueError(f"Source FNV-1a mismatch on hydra.lm_head.weight in {in_path}")

    w_f32 = bf16_bytes_to_f32(lm_raw, (V, H))
    if quant_format == "h64_int6":
        qlo_b, qhi_b, sc_b = pack_h64_int6_numpy(w_f32, group_size=64, apply_h64=True)
        quant_blobs = (qlo_b, qhi_b, sc_b)
        new_lm_items = [
            ("hydra.lm_head.qlo", po.FMT_H64_INT6, [V, H // 8], qlo_b),
            ("hydra.lm_head.qhi", po.FMT_H64_INT6, [V, H // 8], qhi_b),
            ("hydra.lm_head.sc",  po.FMT_H64_INT6, [V, H // 64], sc_b),
        ]
    else:
        q4_b, s1_b, s2_b = pack_nvfp4_numpy(w_f32)
        quant_blobs = (q4_b, s1_b, s2_b)
        new_lm_items = [
            ("hydra.lm_head.q4", po.FMT_NVFP4, [V, H // 16], q4_b),
            ("hydra.lm_head.s1", po.FMT_NVFP4, [V, H // 16], s1_b),
            ("hydra.lm_head.s2", po.FMT_FP32,  [1],          s2_b),
        ]

    # Verify cosine parity BEFORE writing output container!
    metrics = verify_logits_cosine(w_f32, quant_format, quant_blobs, n_probes=n_probes)
    min_probe_floor = max(0.0, min_cosine - 0.001)
    if metrics["mean_cosine"] < min_cosine or metrics["min_cosine"] < min_probe_floor:
        raise ValueError(
            f"Cosine similarity check FAILED for {in_path.name} ({quant_format}): "
            f"mean_cosine={metrics['mean_cosine']:.6f} (req >= {min_cosine:.6f}), "
            f"min_cosine={metrics['min_cosine']:.6f} (req >= {min_probe_floor:.6f})"
        )
    del w_f32, lm_raw

    # Build output tensor directory, preserving all other 34 tensors verbatim (order, bytes, checksums)
    out_specs: list[tuple[str, int, list[int], int, int, bytes | None, int | None]] = []
    # tuple: (name, fmt, shape, nbytes, fnv1a_64, direct_bytes_or_None, src_offset_or_None)
    with in_path.open("rb") as src_f:
        for e in entries:
            if e.name == "hydra.lm_head.weight":
                for qname, qfmt, qshape, qraw in new_lm_items:
                    qchk = fnv1a_64_fast(qraw) if len(qraw) <= FNV1A_MAX_AUTO_BYTES else 0
                    out_specs.append((qname, qfmt, qshape, len(qraw), qchk, qraw, None))
            else:
                # Verify source checksum if present
                chk = e.fnv1a_64
                if chk != 0 or e.nbytes <= FNV1A_MAX_AUTO_BYTES:
                    src_f.seek(e.data_offset)
                    buf = src_f.read(e.nbytes)
                    calc = fnv1a_64_fast(buf)
                    if chk != 0 and calc != chk:
                        raise ValueError(f"Source FNV-1a mismatch on {e.name} in {in_path}")
                    chk = calc
                    out_specs.append((e.name, e.fmt, list(e.shape), e.nbytes, chk, buf, None))
                else:
                    out_specs.append((e.name, e.fmt, list(e.shape), e.nbytes, chk, None, e.data_offset))

    # Compute exact 256-byte aligned container layout
    meta_off = po.align_up(HDR_SIZE)
    dir_off = po.align_up(meta_off + len(meta_raw))
    data_off = po.align_up(dir_off + ENT_SIZE * len(out_specs))

    offsets: list[int] = []
    cursor = data_off
    for _, _, _, nbytes, _, _, _ in out_specs:
        offsets.append(cursor)
        cursor = po.align_up(cursor + nbytes)
    total_bytes = cursor

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with in_path.open("rb") as src_f, tmp_path.open("wb") as dst_f:
            dst_f.write(struct.pack(
                HDR_FMT, po.JANE_MAGIC, 1, len(out_specs), dir_off, data_off, meta_off, len(meta_raw), total_bytes
            ))
            dst_f.write(b"\x00" * (meta_off - dst_f.tell()))
            dst_f.write(meta_raw)
            dst_f.write(b"\x00" * (dir_off - dst_f.tell()))
            for (name, fmt, shape, nbytes, chk, _, _), off in zip(out_specs, offsets):
                name_b = name.encode("utf-8").ljust(128, b"\x00")
                sh4 = (shape + [0, 0, 0, 0])[:4]
                dst_f.write(struct.pack(
                    ENT_FMT, name_b, fmt, len(shape), 0, sh4[0], sh4[1], sh4[2], sh4[3], off, nbytes, chk
                ))
            dst_f.write(b"\x00" * (data_off - dst_f.tell()))
            for (_, _, _, nbytes, _, direct_b, src_off), off in zip(out_specs, offsets):
                if off > dst_f.tell():
                    dst_f.write(b"\x00" * (off - dst_f.tell()))
                if direct_b is not None:
                    dst_f.write(direct_b)
                else:
                    assert src_off is not None
                    src_f.seek(src_off)
                    rem = nbytes
                    while rem > 0:
                        chunk = src_f.read(min(rem, 16 * 1024 * 1024))
                        if not chunk:
                            raise IOError(f"Unexpected EOF reading {in_path}")
                        dst_f.write(chunk)
                        rem -= len(chunk)
            if total_bytes > dst_f.tell():
                dst_f.write(b"\x00" * (total_bytes - dst_f.tell()))
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    if verify_output:
        verify_repacked_jane(in_path, out_path, quant_format)

    elapsed_s = time.time() - t0
    lm_orig_bytes = lm_entry.nbytes
    lm_new_bytes = sum(len(x[3]) for x in new_lm_items)
    summary = {
        "input": str(in_path),
        "output": str(out_path),
        "quant_format": quant_format,
        "target_family": meta.get("target_family", ""),
        "hidden_size": H,
        "draft_vocab_size": V,
        "orig_tensors": len(entries),
        "new_tensors": len(out_specs),
        "orig_bytes": orig_bytes,
        "new_bytes": total_bytes,
        "lm_orig_bytes": lm_orig_bytes,
        "lm_new_bytes": lm_new_bytes,
        "lm_compression_ratio": round(lm_orig_bytes / max(lm_new_bytes, 1), 3),
        "file_savings_mb": round((orig_bytes - total_bytes) / 1e6, 2),
        "metrics": metrics,
        "elapsed_s": round(elapsed_s, 3),
    }
    return summary


def verify_repacked_jane(orig_path: Path, repacked_path: Path, quant_format: str) -> None:
    """Strictly verify repacked `.jane` magic, metadata verbatim match, all 34 untouched tensors, and FNV-1a checksums."""
    o_magic, o_meta_raw, o_meta, o_entries, _ = read_jane_directory(orig_path)
    r_magic, r_meta_raw, r_meta, r_entries, _ = read_jane_directory(repacked_path)
    if r_magic != po.JANE_MAGIC:
        raise ValueError(f"Repacked magic mismatch: {r_magic!r}")
    if r_meta_raw != o_meta_raw or r_meta != o_meta:
        raise ValueError("Repacked metadata JSON does not match original verbatim")

    o_map = {e.name: e for e in o_entries}
    r_map = {e.name: e for e in r_entries}
    if "hydra.lm_head.weight" in r_map:
        raise ValueError("Repacked container still contains BF16 hydra.lm_head.weight")

    V, H = int(o_map["hydra.lm_head.weight"].shape[0]), int(o_map["hydra.lm_head.weight"].shape[1])
    if quant_format == "h64_int6":
        expected_q = {
            "hydra.lm_head.qlo": (po.FMT_H64_INT6, [V, H // 8], V * (H // 8) * 4),
            "hydra.lm_head.qhi": (po.FMT_H64_INT6, [V, H // 8], V * (H // 8) * 2),
            "hydra.lm_head.sc":  (po.FMT_H64_INT6, [V, H // 64], V * (H // 64) * 2),
        }
    else:
        expected_q = {
            "hydra.lm_head.q4": (po.FMT_NVFP4, [V, H // 16], V * (H // 16) * 8),
            "hydra.lm_head.s1": (po.FMT_NVFP4, [V, H // 16], V * (H // 16) * 1),
            "hydra.lm_head.s2": (po.FMT_FP32,  [1],          4),
        }

    for qn, (qfmt, qsh, qnb) in expected_q.items():
        if qn not in r_map:
            raise ValueError(f"Missing quantized tensor {qn} in {repacked_path}")
        re = r_map[qn]
        if re.fmt != qfmt or re.shape != qsh or re.nbytes != qnb:
            raise ValueError(f"Quantized tensor {qn} contract mismatch: {re}")

    if len(r_entries) != len(o_entries) - 1 + len(expected_q):
        raise ValueError(f"Unexpected tensor count {len(r_entries)} vs expected {len(o_entries) - 1 + len(expected_q)}")

    with orig_path.open("rb") as of, repacked_path.open("rb") as rf:
        for oe in o_entries:
            if oe.name == "hydra.lm_head.weight":
                continue
            if oe.name not in r_map:
                raise ValueError(f"Missing preserved tensor {oe.name} in {repacked_path}")
            re = r_map[oe.name]
            if re.fmt != oe.fmt or re.shape != oe.shape or re.nbytes != oe.nbytes:
                raise ValueError(f"Preserved tensor {oe.name} metadata mismatch")
            of.seek(oe.data_offset)
            rf.seek(re.data_offset)
            o_bytes = of.read(oe.nbytes)
            r_bytes = rf.read(re.nbytes)
            if o_bytes != r_bytes:
                raise ValueError(f"Preserved tensor {oe.name} payload differs from original")
            if re.fnv1a_64 != 0 and fnv1a_64_fast(r_bytes) != re.fnv1a_64:
                raise ValueError(f"FNV-1a checksum mismatch on preserved tensor {oe.name}")
        for qn in expected_q:
            re = r_map[qn]
            if re.fnv1a_64 != 0:
                rf.seek(re.data_offset)
                q_bytes = rf.read(re.nbytes)
                if fnv1a_64_fast(q_bytes) != re.fnv1a_64:
                    raise ValueError(f"FNV-1a checksum mismatch on quantized tensor {qn}")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Offline quantizer for hydra_eagle_archc_v1 hydra.lm_head")
    ap.add_argument("--input", type=str, nargs="*", default=[], help="Input BF16 *_hydra_b4.jane file(s)")
    ap.add_argument("--output", type=str, default="", help="Optional output path (only valid for single --input)")
    ap.add_argument("--dir", type=str, default="", help="Directory to scan for *_hydra_b4.jane files")
    ap.add_argument("--format", choices=("h64_int6", "nvfp4"), default="h64_int6", help="Quantization format (default: h64_int6)")
    ap.add_argument("--min-cosine", type=float, default=0.999, help="Minimum required logit cosine similarity (default: 0.999)")
    ap.add_argument("--probes", type=int, default=24, help="Number of random probes for cosine verification")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    inputs: list[Path] = [Path(p) for p in args.input]
    if args.dir:
        d = Path(args.dir)
        for p in sorted(d.glob("*_hydra_b4.jane")):
            inputs.append(p)
    if not inputs:
        ap.print_help()
        sys.exit(2)
    if args.output and len(inputs) != 1:
        raise ValueError("--output can only be specified with a single --input file")

    results = []
    for inp in inputs:
        out = Path(args.output) if args.output else default_output_path(inp, args.format)
        res = repack_hydra_jane(
            in_path=inp,
            out_path=out,
            quant_format=args.format,
            min_cosine=args.min_cosine,
            n_probes=args.probes,
            verify_output=True,
        )
        m = res["metrics"]
        print(
            f"[REPACK OK] {inp.name} -> {out.name} | fmt={res['quant_format']} | "
            f"H={res['hidden_size']} V={res['draft_vocab_size']} | "
            f"size {res['orig_bytes']/1e6:.2f} -> {res['new_bytes']/1e6:.2f} MB "
            f"(lm_head {res['lm_orig_bytes']/1e6:.2f} -> {res['lm_new_bytes']/1e6:.2f} MB, "
            f"{res['lm_compression_ratio']:.2f}x) | "
            f"cos mean={m['mean_cosine']:.6f} min={m['min_cosine']:.6f} | "
            f"top1={m['top1_match']:.3f} top4={m['top4_recall']:.3f} | "
            f"{res['elapsed_s']:.2f}s",
            flush=True,
        )
        results.append(res)


if __name__ == "__main__":
    main()
