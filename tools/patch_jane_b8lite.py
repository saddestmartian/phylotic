#!/usr/bin/env python3
"""
B8-Lite Zero-Relayout `.jane` Router & Shared-Expert Patcher (`tools/patch_jane_b8lite.py`).

Applies a compact B8-Lite delta checkpoint (`.safetensors` or `.npz`) containing updated
MoE routers and/or shared-expert projections onto an existing `.jane` (`OPTCv001`/`JANEv001`)
container via copy-on-write (`--out`, recommended) or explicit `--in-place` patching:
  - Patches ONLY matching tensor payload slices in-place at their exact existing 256-byte aligned
    offsets (ZERO container relayout, ZERO change to frozen routed experts / attention / embeddings!).
  - Supports:
      * Qwen4 (`qwen4_35b_a3b`):
          - `layers.{l}.mlp.gate.weight`               (BF16 `[256, 2048]`)
          - `layers.{l}.mlp.shared_gate_up.{fp8,sc}`   (FP8_E4M3 `[1024, 2048]` + FP32 `[1024]`, or H64_INT6 `.{qlo,qhi,sc}` / H64_INT8 `.{q8,sc}`)
          - `layers.{l}.mlp.shared_down.{fp8,sc}`      (FP8_E4M3 `[2048, 512]` + FP32 `[2048]`, or H64_INT6 `.{qlo,qhi,sc}` / H64_INT8 `.{q8,sc}`)
          - `layers.{l}.mlp.shared_expert_gate.weight` (BF16 `[2048]`)
      * Nano (`nemochonk_nano_95b`) / Flash-Next (`flash_next_125b`):
          - `layers.{l}.ffn.gate.weight` / `layers.{l}.mlp.gate.weight` (FP16 / BF16)
          - `layers.{l}.ffn.router_biases` (FP32)
  - Recomputes exact FNV-1a-64 checksums in the `.jane` tensor directory for every modified entry
    (preserving `fnv1a_64 = 0` sentinel if the original entry omitted checksum for >2 MB tensors,
    or computing exact FNV-1a-64 whenever non-zero!).
  - Fails closed on any shape, byte-length, NaN/Inf, or missing-key mismatch.

Usage:
  python patch_jane_b8lite.py --self-test
  python patch_jane_b8lite.py --base qwen4-35b-a3b-mdd.jane --delta b8_lite_delta.safetensors --out qwen4-b8lite.jane
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_TOOLS = Path(__file__).resolve().parent
if str(REPO_TOOLS) not in sys.path:
    sys.path.insert(0, str(REPO_TOOLS))
import pack_optc as po  # noqa: E402

HDR_FMT = "<8sIIQQQQQ"
ENT_FMT = "<128sBBH4IQQQ"
HDR_SIZE = struct.calcsize(HDR_FMT)
ENT_SIZE = struct.calcsize(ENT_FMT)
VALID_MAGICS = (b"OPTCv001", b"JANEv001")

FMT_BF16 = 0
FMT_FP32 = 1
FMT_H64_INT6 = 3
FMT_H64_INT8 = 7
FMT_FP8_E4M3 = 9
FMT_FP16 = 11

_H64_CACHE: Optional[np.ndarray] = None


def _h64_matrix_numpy() -> np.ndarray:
    global _H64_CACHE
    if _H64_CACHE is None:
        H = np.array([[1.0]], dtype=np.float32)
        while H.shape[0] < 64:
            H = np.block([[H, H], [H, -H]])
        _H64_CACHE = (H / np.float32(8.0)).astype(np.float32)
    return _H64_CACHE


def pack_h64_int6_numpy(arr_f32: np.ndarray, group_size: int = 64, apply_h64: bool = True) -> Tuple[bytes, bytes, bytes]:
    """Pure-NumPy bit-exact equivalent of `pack_optc.pack_split_int6_tensor` (`FMT_H64_INT6 = 3`, g=64, H64=True)."""
    wf = np.asarray(arr_f32, dtype=np.float32)
    if wf.ndim != 2 or wf.shape[1] % group_size != 0 or wf.shape[1] % 64 != 0:
        raise ValueError(f"Invalid H64_INT6 shape {wf.shape} for group={group_size}")
    N, K = wf.shape
    if apply_h64:
        wf = (wf.reshape(-1, 64) @ _h64_matrix_numpy()).reshape(N, K)
    ng = K // group_size
    wg = wf.reshape(N, ng, group_size)
    sc = np.maximum(np.abs(wg).max(axis=-1) / np.float32(31.0), np.float32(1e-8)).astype(np.float16)
    sc_f32 = sc.astype(np.float32)[..., None]
    scaled = np.where(sc_f32 > np.float32(0.0), wg / np.where(sc_f32 > np.float32(0.0), sc_f32, np.float32(1.0)), np.float32(0.0))
    q = np.clip(np.rint(scaled), -31.0, 31.0).astype(np.int32) + 31
    q8 = q.reshape(N, K // 8, 8)
    lo8 = np.zeros((N, K // 8), dtype=np.uint32)
    hi8 = np.zeros((N, K // 8), dtype=np.uint16)
    for i in range(8):
        qi = q8[..., i]
        lo8 |= ((qi & 0xF).astype(np.uint32) << np.uint32(i * 4))
        hi8 |= (((qi >> 4) & 0x3).astype(np.uint16) << np.uint16(i * 2))
    return np.ascontiguousarray(lo8).tobytes(), np.ascontiguousarray(hi8).tobytes(), np.ascontiguousarray(sc).tobytes()


def pack_h64_int8_numpy(arr_f32: np.ndarray, group_size: int = 64, apply_h64: bool = True) -> Tuple[bytes, bytes]:
    """Pure-NumPy bit-exact equivalent of `pack_optc.pack_h64_int8_tensor` (`FMT_H64_INT8 = 7`, g=64, H64=True)."""
    wf = np.asarray(arr_f32, dtype=np.float32)
    if wf.ndim != 2 or wf.shape[1] % group_size != 0 or wf.shape[1] % 64 != 0:
        raise ValueError(f"Invalid H64_INT8 shape {wf.shape} for group={group_size}")
    N, K = wf.shape
    if apply_h64:
        wf = (wf.reshape(-1, 64) @ _h64_matrix_numpy()).reshape(N, K)
    ng = K // group_size
    wg = wf.reshape(N, ng, group_size)
    sc = np.maximum(np.abs(wg).max(axis=-1) / np.float32(127.0), np.float32(1e-8)).astype(np.float16)
    sc_f32 = sc.astype(np.float32)[..., None]
    scaled = np.where(sc_f32 > np.float32(0.0), wg / np.where(sc_f32 > np.float32(0.0), sc_f32, np.float32(1.0)), np.float32(0.0))
    q8 = np.clip(np.rint(scaled), -127.0, 127.0).astype(np.int8).reshape(N, K)
    return np.ascontiguousarray(q8).tobytes(), np.ascontiguousarray(sc).tobytes()


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u = f32.view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    bf16 = np.where(
        is_nan,
        (u >> np.uint32(16)) | np.uint32(0x0040),
        (u + rounding) >> np.uint32(16),
    ).astype(np.uint16)
    return bf16.tobytes()


def fnv1a_64_fast(data: bytes) -> int:
    """Bit-exact FNV-1a-64 matching C++ `optc::fnv1a_64`."""
    h = 14695981039346656037
    mask = 0xFFFFFFFFFFFFFFFF
    for b in data:
        h ^= b
        h = (h * 1099511628211) & mask
    return h


def load_delta_tensors_with_meta(path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Load FP32 tensors + optional metadata from `.safetensors` (pure Python+NumPy) or `.npz`."""
    if path.suffix.lower() == ".npz":
        z = np.load(str(path), allow_pickle=False)
        return {k: np.asarray(z[k], dtype=np.float32) for k in z.files}, {}
    if path.suffix.lower() == ".safetensors":
        file_size = path.stat().st_size
        if file_size < 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        with path.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len == 0 or hdr_len > min(64 * 1024 * 1024, file_size - 8):
                raise ValueError(f"Invalid safetensors header length {hdr_len} in {path}")
            hdr_raw = f.read(hdr_len)
            if len(hdr_raw) != hdr_len:
                raise ValueError(f"Truncated safetensors header in {path}")
            hdr = json.loads(hdr_raw.decode("utf-8"))
            data_base = 8 + hdr_len
            meta: Dict[str, str] = {}
            out: Dict[str, np.ndarray] = {}
            for k, info in hdr.items():
                if k == "__metadata__":
                    if isinstance(info, dict):
                        meta = {str(mk): str(mv) for mk, mv in info.items()}
                    continue
                dt = str(info["dtype"]).upper()
                shp = tuple(int(d) for d in info["shape"])
                off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                if off0 < 0 or off1 < off0 or data_base + off1 > file_size:
                    raise ValueError(f"Invalid data_offsets [{off0}, {off1}] for {k} in {path}")
                f.seek(data_base + off0)
                raw = f.read(off1 - off0)
                if len(raw) != (off1 - off0):
                    raise ValueError(f"Truncated tensor payload for {k} in {path}")
                if dt == "F32":
                    arr = np.frombuffer(raw, dtype=np.float32).reshape(shp).copy()
                elif dt == "F16":
                    arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shp)
                elif dt == "BF16":
                    u16 = np.frombuffer(raw, dtype=np.uint16)
                    arr = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shp).copy()
                else:
                    raise ValueError(f"Unsupported delta dtype {dt} for {k}")
                out[k] = arr
            return out, meta
    raise ValueError(f"Unsupported delta format: {path}")


def load_delta_tensors(path: Path) -> Dict[str, np.ndarray]:
    """Load FP32 tensors from `.safetensors` or `.npz`."""
    tensors, _ = load_delta_tensors_with_meta(path)
    return tensors


def normalize_delta_key(k: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in ("model.", "language_model."):
            if k.startswith(prefix):
                k = k[len(prefix):]
                changed = True
                break
    if k.endswith(".mlp.gate.gate.weight"):
        k = k[: -len(".gate.weight")] + ".weight"
    return k


def read_jane_directory(fp) -> Tuple[Tuple[Any, ...], List[Dict[str, Any]]]:
    fp.seek(0, os.SEEK_END)
    file_size = fp.tell()
    if file_size < HDR_SIZE:
        raise ValueError(f"Truncated .jane file ({file_size} B < {HDR_SIZE} B)")
    fp.seek(0)
    hdr = struct.unpack(HDR_FMT, fp.read(HDR_SIZE))
    if hdr[0] not in VALID_MAGICS:
        raise ValueError(f"Invalid .jane magic: {hdr[0]!r}")
    tensor_count = int(hdr[2])
    dir_offset = int(hdr[3])
    if dir_offset + tensor_count * ENT_SIZE > file_size:
        raise ValueError(f"Corrupt .jane directory bounds (dir_offset={dir_offset}, count={tensor_count}, size={file_size})")
    fp.seek(dir_offset)
    entries: List[Dict[str, Any]] = []
    for idx in range(tensor_count):
        raw_ent = fp.read(ENT_SIZE)
        if len(raw_ent) != ENT_SIZE:
            raise ValueError(f"Truncated .jane directory entry {idx}")
        e = struct.unpack(ENT_FMT, raw_ent)
        name = e[0].split(b"\x00", 1)[0].decode("utf-8")
        ndim = int(e[2])
        if ndim < 1 or ndim > 4:
            raise ValueError(f"Invalid ndim={ndim} for .jane entry {name}")
        data_off = int(e[8])
        nbytes = int(e[9])
        if data_off + nbytes > file_size:
            raise ValueError(f"Out-of-bounds payload for .jane entry {name} ({data_off}+{nbytes} > {file_size})")
        entries.append({
            "index": idx,
            "entry_offset": dir_offset + idx * ENT_SIZE,
            "name": name,
            "format": int(e[1]),
            "ndim": ndim,
            "reserved": int(e[3]),
            "shape": tuple(int(e[4 + i]) for i in range(ndim)),
            "shape4": tuple(int(e[4 + i]) for i in range(4)),
            "data_offset": data_off,
            "nbytes": nbytes,
            "fnv1a_64": int(e[10]),
        })
    return hdr, entries


def read_jane_metadata(fp, hdr: Tuple[Any, ...]) -> Dict[str, Any]:
    meta_off = int(hdr[5])
    meta_len = int(hdr[6])
    if meta_len == 0:
        return {}
    fp.seek(0, os.SEEK_END)
    file_size = fp.tell()
    if meta_off + meta_len > file_size:
        raise ValueError(f"Out-of-bounds .jane metadata ({meta_off}+{meta_len} > {file_size})")
    fp.seek(meta_off)
    raw = fp.read(meta_len)
    if len(raw) != meta_len:
        raise ValueError("Truncated .jane metadata")
    obj = json.loads(raw.decode("utf-8"))
    return obj if isinstance(obj, dict) else {}


def _is_router_weight_key(name: str) -> bool:
    return (
        name.endswith(".mlp.gate.weight")
        or name.endswith(".block_sparse_moe.gate.weight")
        or name.endswith(".ffn.gate.weight")
        or name.endswith(".ffn.router_biases")
    )


def _layer_id_from_key(name: str) -> Optional[int]:
    parts = name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def encode_payload_for_entry(arr_f32: np.ndarray, entry: Dict[str, Any]) -> bytes:
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError(f"Non-finite values in delta tensor for {entry['name']}")
    # Allow safe (1, H) -> (H,) squeeze for HF nn.Linear(H, 1) shared_expert_gate.weight
    if (
        entry["name"].endswith(".shared_expert_gate.weight")
        and entry["ndim"] == 1
        and arr_f32.ndim == 2
        and arr_f32.shape == (1, entry["shape"][0])
    ):
        arr_f32 = arr_f32.reshape(entry["shape"])
    if tuple(arr_f32.shape) != entry["shape"]:
        raise ValueError(
            f"Shape mismatch for {entry['name']}: delta={tuple(arr_f32.shape)} vs jane={entry['shape']}"
        )
    fmt = entry["format"]
    if fmt == FMT_BF16:
        raw = f32_to_bf16_bytes(arr_f32)
    elif fmt == FMT_FP32:
        raw = np.ascontiguousarray(arr_f32, dtype=np.float32).tobytes()
    elif fmt == FMT_FP16:
        raw = np.ascontiguousarray(arr_f32, dtype=np.float16).tobytes()
    else:
        raise ValueError(f"Unsupported direct format {fmt} for {entry['name']}")
    if len(raw) != entry["nbytes"]:
        raise ValueError(f"Byte-length mismatch for {entry['name']}: {len(raw)} vs {entry['nbytes']}")
    return raw


def patch_jane_b8lite(
    base_jane: Path,
    delta_path: Path,
    out_jane: Path,
    *,
    in_place: bool = False,
    verify: bool = True,
    max_kld: Optional[float] = 0.005,
    expert_perm_path: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    deltas_raw, delta_meta = load_delta_tensors_with_meta(delta_path)
    deltas = {normalize_delta_key(k): v for k, v in deltas_raw.items()}
    if not deltas:
        raise ValueError(f"Empty delta checkpoint: {delta_path}")

    # Enforce KLD gate when delta metadata carries val_kld (fail closed!)
    if max_kld is not None and "val_kld" in delta_meta:
        val_kld = float(delta_meta["val_kld"])
        if not np.isfinite(val_kld) or val_kld > max_kld:
            raise ValueError(
                f"Delta failed KLD gate: val_kld={val_kld:.6f} > max_kld={max_kld:.6f} "
                f"(pass --allow-unverified-kld to override)"
            )

    # Handle fused Qwen4 shared_gate + shared_up if delta provides separate HF keys
    for l_idx in range(256):
        gk = f"layers.{l_idx}.mlp.shared_expert.gate_proj.weight"
        uk = f"layers.{l_idx}.mlp.shared_expert.up_proj.weight"
        fk = f"layers.{l_idx}.mlp.shared_gate_up.weight"
        if gk in deltas and uk in deltas and fk not in deltas:
            deltas[fk] = np.concatenate([deltas.pop(gk), deltas.pop(uk)], axis=0)
        dk_hf = f"layers.{l_idx}.mlp.shared_expert.down_proj.weight"
        dk_j = f"layers.{l_idx}.mlp.shared_down.weight"
        if dk_hf in deltas and dk_j not in deltas:
            deltas[dk_j] = deltas.pop(dk_hf)

    # Phase 1: Read base directory + metadata and validate/encode ALL payloads BEFORE mutating any file!
    with base_jane.open("rb") as f_ro:
        hdr, entries = read_jane_directory(f_ro)
        jane_meta = read_jane_metadata(f_ro, hdr)
    by_name = {e["name"]: e for e in entries}

    # Fail closed on expert-permuted .jane containers unless explicit --expert-perm is supplied!
    perm_by_layer: Optional[Dict[int, np.ndarray]] = None
    if jane_meta.get("expert_permuted"):
        if expert_perm_path is None:
            raise ValueError(
                f"{base_jane} has expert_permuted=true in metadata; refusing to patch unpermuted "
                f"router weights without --expert-perm <json>."
            )
        perm_obj = json.loads(expert_perm_path.read_text(encoding="utf-8"))
        perm_by_layer = {int(k): np.asarray(v, dtype=np.int64) for k, v in perm_obj.items()}

    staged_writes: List[Tuple[Dict[str, Any], bytes]] = []
    for k, arr in sorted(deltas.items()):
        if perm_by_layer is not None and _is_router_weight_key(k):
            lid = _layer_id_from_key(k)
            if lid is None or lid not in perm_by_layer:
                raise KeyError(f"Missing expert permutation for router key `{k}` (layer={lid})")
            perm = perm_by_layer[lid]
            if len(perm) != arr.shape[0]:
                raise ValueError(f"Permutation length {len(perm)} != expert dim {arr.shape[0]} for `{k}`")
            arr = arr[perm]

        stem = k[:-7] if k.endswith(".weight") else k
        if k in by_name:
            ent = by_name[k]
            raw = encode_payload_for_entry(arr, ent)
            staged_writes.append((ent, raw))
        elif f"{stem}.fp8" in by_name and f"{stem}.sc" in by_name:
            ent_q = by_name[f"{stem}.fp8"]
            ent_s = by_name[f"{stem}.sc"]
            if ent_q["format"] != FMT_FP8_E4M3 or ent_s["format"] != FMT_FP32:
                raise ValueError(
                    f"Unexpected formats for {stem}: q={ent_q['format']} (expect {FMT_FP8_E4M3}), "
                    f"sc={ent_s['format']} (expect {FMT_FP32})"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values in FP8 delta {k}")
            if tuple(arr.shape) != ent_q["shape"]:
                raise ValueError(f"FP8 shape mismatch for {stem}: {arr.shape} vs {ent_q['shape']}")
            q8_b, sc_b = po.pack_fp8_e4m3_row_numpy(arr, is_bf16=False)
            if len(q8_b) != ent_q["nbytes"] or len(sc_b) != ent_s["nbytes"]:
                raise ValueError(f"FP8 payload byte-length mismatch for {stem}")
            staged_writes.append((ent_q, q8_b))
            staged_writes.append((ent_s, sc_b))
        elif f"{stem}.qlo" in by_name and f"{stem}.qhi" in by_name and f"{stem}.sc" in by_name:
            ent_lo = by_name[f"{stem}.qlo"]
            ent_hi = by_name[f"{stem}.qhi"]
            ent_sc = by_name[f"{stem}.sc"]
            if ent_lo["format"] != FMT_H64_INT6 or ent_hi["format"] != FMT_H64_INT6 or ent_sc["format"] != FMT_H64_INT6:
                raise ValueError(
                    f"Unexpected formats for {stem} H64_INT6: "
                    f"qlo={ent_lo['format']} qhi={ent_hi['format']} sc={ent_sc['format']} (expect {FMT_H64_INT6})"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values in H64_INT6 delta {k}")
            if (
                arr.ndim != 2
                or (arr.shape[0], arr.shape[1] // 8) != ent_lo["shape"]
                or (arr.shape[0], arr.shape[1] // 8) != ent_hi["shape"]
                or (arr.shape[0], arr.shape[1] // 64) != ent_sc["shape"]
            ):
                raise ValueError(
                    f"H64_INT6 shape mismatch for {stem}: delta={arr.shape} vs "
                    f"qlo={ent_lo['shape']} qhi={ent_hi['shape']} sc={ent_sc['shape']}"
                )
            qlo_b, qhi_b, sc_b = pack_h64_int6_numpy(arr, group_size=64, apply_h64=True)
            if len(qlo_b) != ent_lo["nbytes"] or len(qhi_b) != ent_hi["nbytes"] or len(sc_b) != ent_sc["nbytes"]:
                raise ValueError(f"H64_INT6 payload byte-length mismatch for {stem}")
            staged_writes.append((ent_lo, qlo_b))
            staged_writes.append((ent_hi, qhi_b))
            staged_writes.append((ent_sc, sc_b))
        elif f"{stem}.q8" in by_name and f"{stem}.sc" in by_name:
            ent_q8 = by_name[f"{stem}.q8"]
            ent_sc = by_name[f"{stem}.sc"]
            if ent_q8["format"] != FMT_H64_INT8 or ent_sc["format"] != FMT_H64_INT8:
                raise ValueError(
                    f"Unexpected formats for {stem} H64_INT8: "
                    f"q8={ent_q8['format']} sc={ent_sc['format']} (expect {FMT_H64_INT8})"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values in H64_INT8 delta {k}")
            if arr.ndim != 2 or tuple(arr.shape) != ent_q8["shape"] or (arr.shape[0], arr.shape[1] // 64) != ent_sc["shape"]:
                raise ValueError(f"H64_INT8 shape mismatch for {stem}: delta={arr.shape} vs q8={ent_q8['shape']} sc={ent_sc['shape']}")
            q8_b, sc_b = pack_h64_int8_numpy(arr, group_size=64, apply_h64=True)
            if len(q8_b) != ent_q8["nbytes"] or len(sc_b) != ent_sc["nbytes"]:
                raise ValueError(f"H64_INT8 payload byte-length mismatch for {stem}")
            staged_writes.append((ent_q8, q8_b))
            staged_writes.append((ent_sc, sc_b))
        else:
            raise KeyError(
                f"Delta key `{k}` does not match any tensor (or `.fp8`/`.q8`/`.qlo+.qhi` quant group) in {base_jane}"
            )

    # Phase 2: Atomic copy/stage and write all validated payloads
    tmp_target: Optional[Path] = None
    if not in_place:
        if base_jane.resolve() == out_jane.resolve():
            raise ValueError("Refusing to overwrite --base without --in-place")
        out_jane.parent.mkdir(parents=True, exist_ok=True)
        tmp_target = out_jane.with_name(out_jane.name + f".tmp.{os.getpid()}")
        shutil.copy2(base_jane, tmp_target)
        target = tmp_target
    else:
        target = base_jane

    patched: List[Dict[str, Any]] = []
    try:
        with target.open("r+b") as f:
            for ent, raw in staged_writes:
                f.seek(ent["data_offset"])
                f.write(raw)
                new_hash = fnv1a_64_fast(raw) if ent["fnv1a_64"] != 0 else 0
                name_b = ent["name"].encode("utf-8")[:127].ljust(128, b"\x00")
                new_ent = struct.pack(
                    ENT_FMT,
                    name_b,
                    ent["format"],
                    ent["ndim"],
                    ent["reserved"],
                    *ent["shape4"],
                    ent["data_offset"],
                    ent["nbytes"],
                    new_hash,
                )
                f.seek(ent["entry_offset"])
                f.write(new_ent)
                patched.append({"name": ent["name"], "format": ent["format"], "nbytes": len(raw)})

            f.flush()
            os.fsync(f.fileno())

            if verify:
                _, v_ents = read_jane_directory(f)
                v_by_name = {e["name"]: e for e in v_ents}
                for item in patched:
                    ve = v_by_name[item["name"]]
                    if ve["fnv1a_64"] != 0:
                        f.seek(ve["data_offset"])
                        got_h = fnv1a_64_fast(f.read(ve["nbytes"]))
                        if got_h != ve["fnv1a_64"]:
                            raise RuntimeError(f"Checksum verify FAILED for {ve['name']}")

        if tmp_target is not None:
            os.replace(tmp_target, out_jane)
            target = out_jane
            tmp_target = None
    finally:
        if tmp_target is not None and tmp_target.exists():
            tmp_target.unlink()

    return {
        "base": str(base_jane),
        "delta": str(delta_path),
        "out": str(target),
        "patched_count": len(patched),
        "patched_bytes": sum(p["nbytes"] for p in patched),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "verified": verify,
    }


def run_self_test() -> None:
    rng = np.random.default_rng(20261229)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        base_p = td_p / "mini_qwen4.jane"
        out_p = td_p / "mini_qwen4_b8lite.jane"
        delta_p = td_p / "delta.npz"

        # Build minimal synthetic OPTCv001 container with router BF16 + shared_gate_up FP8/sc +
        # shared_down H64_INT6 + aux_down H64_INT8 + shared_expert_gate BF16
        w_rtr = rng.normal(0.0, 0.2, size=(16, 64)).astype(np.float32)
        w_gu = rng.normal(0.0, 0.2, size=(32, 64)).astype(np.float32)
        w_dn6 = rng.normal(0.0, 0.2, size=(64, 64)).astype(np.float32)
        w_dn8 = rng.normal(0.0, 0.2, size=(64, 64)).astype(np.float32)
        w_shg = rng.normal(0.0, 0.2, size=(64,)).astype(np.float32)
        q8_0, sc_0 = po.pack_fp8_e4m3_row_numpy(w_gu, is_bf16=False)
        qlo_0, qhi_0, sc6_0 = pack_h64_int6_numpy(w_dn6)
        qi8_0, sc8_0 = pack_h64_int8_numpy(w_dn8)
        tensors = [
            ("layers.0.mlp.gate.weight", FMT_BF16, (16, 64), f32_to_bf16_bytes(w_rtr)),
            ("layers.0.mlp.shared_gate_up.fp8", FMT_FP8_E4M3, (32, 64), q8_0),
            ("layers.0.mlp.shared_gate_up.sc", FMT_FP32, (32,), sc_0),
            ("layers.0.mlp.shared_down.qlo", FMT_H64_INT6, (64, 8), qlo_0),
            ("layers.0.mlp.shared_down.qhi", FMT_H64_INT6, (64, 8), qhi_0),
            ("layers.0.mlp.shared_down.sc", FMT_H64_INT6, (64, 1), sc6_0),
            ("layers.1.mlp.shared_down.q8", FMT_H64_INT8, (64, 64), qi8_0),
            ("layers.1.mlp.shared_down.sc", FMT_H64_INT8, (64, 1), sc8_0),
            ("layers.0.mlp.shared_expert_gate.weight", FMT_BF16, (64,), f32_to_bf16_bytes(w_shg)),
        ]
        dir_off = 256
        data_off = po.align_up(dir_off + len(tensors) * ENT_SIZE)
        cur = data_off
        ents = []
        payloads = []
        for name, fmt, shp, raw in tensors:
            h = fnv1a_64_fast(raw)
            shp4 = tuple(list(shp) + [0] * (4 - len(shp)))
            ents.append(struct.pack(ENT_FMT, name.encode().ljust(128, b"\x00"), fmt, len(shp), 0, *shp4, cur, len(raw), h))
            payloads.append((cur, raw))
            cur = po.align_up(cur + len(raw))
        meta_b = json.dumps({"arch": "qwen4_35b_a3b", "n_layers": 2}).encode()
        meta_off = cur
        tot = po.align_up(meta_off + len(meta_b))
        hdr = struct.pack(HDR_FMT, b"OPTCv001", 1, len(tensors), dir_off, data_off, meta_off, len(meta_b), tot)
        buf = bytearray(tot)
        buf[0:HDR_SIZE] = hdr
        for i, eb in enumerate(ents):
            buf[dir_off + i * ENT_SIZE: dir_off + (i + 1) * ENT_SIZE] = eb
        for off, raw in payloads:
            buf[off: off + len(raw)] = raw
        buf[meta_off: meta_off + len(meta_b)] = meta_b
        base_p.write_bytes(bytes(buf))

        # Patch with multimodal `model.language_model.model.*` / `.mlp.gate.gate.weight` / separate HF gate+up fusion
        # + FP8 + H64_INT6 (with zero-row safety check) + H64_INT8 + (1, 64) squeeze!
        w_rtr2 = rng.normal(0.0, 0.3, size=(16, 64)).astype(np.float32)
        w_g2 = rng.normal(0.0, 0.3, size=(16, 64)).astype(np.float32)
        w_u2 = rng.normal(0.0, 0.3, size=(16, 64)).astype(np.float32)
        w_dn6_2 = rng.normal(0.0, 0.3, size=(64, 64)).astype(np.float32)
        w_dn6_2[0, :] = 0.0  # Verify all-zero 64-elem group has zero NaN/UB!
        w_dn8_2 = rng.normal(0.0, 0.3, size=(64, 64)).astype(np.float32)
        w_dn8_2[0, :] = 0.0
        w_shg2 = rng.normal(0.0, 0.3, size=(1, 64)).astype(np.float32)
        np.savez(
            delta_p,
            **{
                "model.language_model.model.layers.0.mlp.gate.gate.weight": w_rtr2,
                "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": w_g2,
                "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": w_u2,
                "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": w_dn6_2,
                "language_model.model.layers.1.mlp.shared_down.weight": w_dn8_2,
                "model.language_model.layers.0.mlp.shared_expert_gate.weight": w_shg2,
            },
        )
        res = patch_jane_b8lite(base_p, delta_p, out_p, verify=True)
        assert res["patched_count"] == 9 and res["verified"]
        assert out_p.stat().st_size == base_p.stat().st_size

        # Cross-check pure-NumPy H64 packers against pack_optc torch packers when torch is installed
        if getattr(po, "torch", None) is not None:
            nz = rng.normal(0.0, 0.3, size=(16, 64)).astype(np.float32)
            assert pack_h64_int6_numpy(nz) == po.pack_split_int6_tensor(po.torch.from_numpy(nz))
            assert pack_h64_int8_numpy(nz) == po.pack_h64_int8_tensor(po.torch.from_numpy(nz))

        # Verify patched router + H64_INT6 + H64_INT8 match bit-for-bit
        exp_qlo, exp_qhi, exp_sc6 = pack_h64_int6_numpy(w_dn6_2)
        exp_q8, exp_sc8 = pack_h64_int8_numpy(w_dn8_2)
        with out_p.open("rb") as f:
            _, v_ents = read_jane_directory(f)
            v_map = {e["name"]: e for e in v_ents}
            for nm, exp_raw in [
                ("layers.0.mlp.gate.weight", f32_to_bf16_bytes(w_rtr2)),
                ("layers.0.mlp.shared_down.qlo", exp_qlo),
                ("layers.0.mlp.shared_down.qhi", exp_qhi),
                ("layers.0.mlp.shared_down.sc", exp_sc6),
                ("layers.1.mlp.shared_down.q8", exp_q8),
                ("layers.1.mlp.shared_down.sc", exp_sc8),
            ]:
                e = v_map[nm]
                f.seek(e["data_offset"])
                assert f.read(e["nbytes"]) == exp_raw, f"Bit-exact mismatch for {nm}"

        # Verify fail-closed on expert_permuted=true without --expert-perm
        perm_jane = td_p / "mini_qwen4_perm.jane"
        meta_perm = json.dumps({"arch": "qwen4_35b_a3b", "n_layers": 1, "expert_permuted": True}).encode()
        tot_p = po.align_up(meta_off + len(meta_perm))
        buf_p = bytearray(tot_p)
        buf_p[:meta_off] = buf[:meta_off]
        buf_p[0:HDR_SIZE] = struct.pack(HDR_FMT, b"OPTCv001", 1, len(tensors), dir_off, data_off, meta_off, len(meta_perm), tot_p)
        buf_p[meta_off: meta_off + len(meta_perm)] = meta_perm
        perm_jane.write_bytes(bytes(buf_p))
        try:
            patch_jane_b8lite(perm_jane, delta_p, td_p / "should_fail.jane")
            raise AssertionError("Expected expert_permuted fail-closed ValueError")
        except ValueError:
            pass
    print(f"[PASS] patch_jane_b8lite --self-test OK ({res['patched_count']} entries, 0-relayout, FNV-1a-64 + perm guard verified)")


def main() -> int:
    ap = argparse.ArgumentParser(description="B8-Lite zero-relayout .jane router & shared-expert patcher")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--base", type=Path, help="Base .jane container path")
    ap.add_argument("--delta", type=Path, help="B8-Lite delta checkpoint (.safetensors or .npz)")
    ap.add_argument("--out", type=Path, help="Output patched .jane path")
    ap.add_argument("--in-place", action="store_true", help="Patch --base in place (dangerous)")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--max-kld", type=float, default=0.005, help="Max allowed val_kld in delta metadata (default 0.005)")
    ap.add_argument("--allow-unverified-kld", action="store_true", help="Bypass delta val_kld gate")
    ap.add_argument("--expert-perm", type=Path, default=None, help="JSON per-layer expert permutation map (required if expert_permuted=true)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if not args.base or not args.delta or (not args.out and not args.in_place):
        ap.error("Provide --base, --delta, and --out (or --in-place)")
    res = patch_jane_b8lite(
        args.base,
        args.delta,
        args.out or args.base,
        in_place=args.in_place,
        verify=not args.no_verify,
        max_kld=None if args.allow_unverified_kld else args.max_kld,
        expert_perm_path=args.expert_perm,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
