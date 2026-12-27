#!/usr/bin/env python3
"""Phylotic `.jane` Pluggable Vision Section Packer (`JANEv001`, 256-byte aligned).

Packs HuggingFace vision encoders from all 3 flagship multimodal families into standalone
`--section vision=<path>` `.jane` containers with normalized `vision.*` tensor names and
per-tensor FNV-1a-64 integrity checksums:

  1. `muse_vision` : SigLIP / Muse Vision ViT (abs pos_embed, LayerNorm, GELU MLP, 2-layer projector)
  2. `pixtral`     : Mistral / Pixtral 2D-RoPE ViT (RMSNorm, SwiGLU MLP, 2-layer projector + optional patch_merger)
  3. `qwen_vl`     : Qwen-VL / Qwen3.8 / Qwen4 2D-RoPE + 2x2 spatial merger ViT (5D Conv3d folded along
                     temporal_patch_size for exact static-image 2D linear patch projection)

Canonical normalized tensor schema (2D weights in BF16/FP16 per `--dtype`; 1D norms/biases in FP32):
  - `vision.patch_embed.weight`               [H_v, in_channels * patch_size * patch_size]
  - `vision.patch_embed.bias`                 [H_v] (optional)
  - `vision.pos_embed.weight`                 [N_pos, H_v] (required when use_abs_pos_embed=true)
  - `vision.pre_norm.{weight,bias}`           [H_v] (optional, e.g. Pixtral ln_pre)
  - `vision.blocks.{i}.norm1.{weight,bias?}`  [H_v]
  - `vision.blocks.{i}.attn.qkv.{weight,bias?}`  [3 * H_v, H_v] / [3 * H_v] (fused [Q; K; V])
  - `vision.blocks.{i}.attn.proj.{weight,bias?}` [H_v, H_v] / [H_v]
  - `vision.blocks.{i}.norm2.{weight,bias?}`  [H_v]
  - GELU blocks (`!use_swiglu`):
      `vision.blocks.{i}.mlp.fc1.{weight,bias?}`     [I_v, H_v] / [I_v]
      `vision.blocks.{i}.mlp.fc2.{weight,bias?}`     [H_v, I_v] / [H_v]
  - SwiGLU blocks (`use_swiglu`):
      `vision.blocks.{i}.mlp.gate_up.{weight,bias?}` [2 * I_v, H_v] / [2 * I_v] (fused [gate; up])
      `vision.blocks.{i}.mlp.down.{weight,bias?}`    [H_v, I_v] / [H_v]
  - `vision.post_norm.{weight,bias}`          [H_v] (optional, e.g. Muse post_layernorm)
  - `qwen_vl` merger:
      `vision.merger.norm.{weight,bias?}`     [H_v] or [H_v * s^2]
      `vision.merger.fc1.{weight,bias?}`      [P_mid, H_v * s^2] / [P_mid]
      `vision.merger.fc2.{weight,bias?}`      [H_text, P_mid] / [H_text]
  - `muse_vision` / `pixtral` projector:
      `vision.projector.norm.{weight,bias?}`       [H_v] or [H_v * s^2] (optional)
      `vision.projector.patch_merge.weight`        [H_v, H_v * s^2] (optional)
      `vision.projector.fc1.{weight,bias?}`        [P_mid, fc1_in] / [P_mid]
      `vision.projector.fc2.{weight,bias?}`        [H_text, P_mid] / [H_text]

Pure Python + NumPy (zero PyTorch requirement).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

JANE_MAGIC = b"JANEv001"
OPTC_MAGIC = b"OPTCv001"
VALID_MAGICS = (JANE_MAGIC, OPTC_MAGIC)
ALIGN = 256

FMT_BF16 = 0
FMT_FP32 = 1
FMT_FP16 = 11

HDR_FMT = "<8sIIQQQQQ"
ENT_FMT = "<128sBBH4IQQQ"
HDR_SIZE = struct.calcsize(HDR_FMT)
ENT_SIZE = struct.calcsize(ENT_FMT)

ARCH_MUSE_VISION = "muse_vision"
ARCH_PIXTRAL = "pixtral"
ARCH_QWEN_VL = "qwen_vl"
VALID_ARCHES = (ARCH_MUSE_VISION, ARCH_PIXTRAL, ARCH_QWEN_VL)

_CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
_CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
_HALF_MEAN = [0.5, 0.5, 0.5]
_HALF_STD = [0.5, 0.5, 0.5]


def align_up(v: int, a: int = ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def fnv1a_64_update(h: int, data: bytes | memoryview) -> int:
    mask = 0xFFFFFFFFFFFFFFFF
    for b in data:
        h ^= b
        h = (h * 1099511628211) & mask
    return h


def fnv1a_64(data: bytes | memoryview) -> int:
    return fnv1a_64_update(14695981039346656037, data)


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


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape).copy()


def decode_safetensor_to_f32(raw: bytes, dtype: str, shape: list[int]) -> np.ndarray:
    shp = tuple(int(d) for d in shape)
    dt = dtype.upper()
    if dt == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shp).copy()
    if dt == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shp)
    if dt == "BF16":
        return bf16_bytes_to_f32(raw, shp)
    if dt == "F64":
        return np.frombuffer(raw, dtype=np.float64).astype(np.float32).reshape(shp)
    raise ValueError(f"Unsupported safetensors dtype for vision weights: {dtype}")


def encode_f32_to_fmt(arr: np.ndarray, fmt: int) -> bytes:
    if fmt == FMT_FP32:
        return np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    if fmt == FMT_BF16:
        return f32_to_bf16_bytes(arr)
    if fmt == FMT_FP16:
        return np.ascontiguousarray(arr, dtype=np.float16).tobytes()
    raise ValueError(f"Unsupported vision container QuantFormat: {fmt}")


def elem_bytes_for_fmt(fmt: int) -> int:
    if fmt in (FMT_BF16, FMT_FP16):
        return 2
    if fmt == FMT_FP32:
        return 4
    raise ValueError(f"Unsupported vision container QuantFormat: {fmt}")


_MAX_ST_HEADER_BYTES = 256 * 1024 * 1024  # 256 MiB
_MAX_JANE_META_BYTES = 64 * 1024 * 1024   # 64 MiB
_MAX_JANE_TENSORS = 262144
_ST_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


class SafetensorsIndex:
    """Lightweight pure-Python multi-shard safetensors reader (header-only until tensor read)."""

    def __init__(self, ckpt_dir: Path):
        self.ckpt_dir = Path(ckpt_dir)
        self._entries: dict[str, tuple[Path, str, list[int], int, int]] = {}
        self._load_index()

    def _load_index(self) -> None:
        base = self.ckpt_dir.resolve()
        shard_files: list[Path] = []
        for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
            idx_path = self.ckpt_dir / idx_name
            if idx_path.is_file():
                idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
                wm = idx_obj.get("weight_map", {})
                if not isinstance(wm, dict):
                    raise ValueError(f"Invalid weight_map in {idx_path}")
                seen: set[Path] = set()
                for fname in wm.values():
                    if not isinstance(fname, str) or not fname.strip():
                        raise ValueError(f"Invalid shard filename in {idx_name}: {fname!r}")
                    p_rel = Path(fname)
                    if p_rel.is_absolute():
                        raise ValueError(f"Unsafe absolute shard path in {idx_name}: {fname!r}")
                    sp = (base / p_rel).resolve()
                    if not sp.is_relative_to(base):
                        raise ValueError(f"Path traversal detected in {idx_name}: {fname!r}")
                    if sp.suffix != ".safetensors":
                        raise ValueError(f"Invalid shard extension in {idx_name} (expected .safetensors): {fname!r}")
                    if sp not in seen:
                        seen.add(sp)
                        if sp.is_file():
                            shard_files.append(sp)
                break
        if not shard_files:
            for cand in sorted(self.ckpt_dir.glob("*.safetensors")):
                sp = cand.resolve()
                if not sp.is_relative_to(base):
                    raise ValueError(f"Symlink path traversal detected for shard: {cand.name!r}")
                if sp.is_file():
                    shard_files.append(sp)
        if not shard_files:
            raise FileNotFoundError(f"No .safetensors files found in {self.ckpt_dir}")

        for sp in shard_files:
            file_size = sp.stat().st_size
            with sp.open("rb") as f:
                hlen_raw = f.read(8)
                if len(hlen_raw) != 8:
                    raise ValueError(f"Truncated safetensors header in {sp}")
                hlen = struct.unpack("<Q", hlen_raw)[0]
                if hlen == 0 or hlen > _MAX_ST_HEADER_BYTES or 8 + hlen > file_size:
                    raise ValueError(f"Invalid safetensors header length {hlen} in {sp} (file_size={file_size})")
                hdr_bytes = f.read(hlen)
                if len(hdr_bytes) != hlen:
                    raise ValueError(f"Truncated safetensors JSON header in {sp}")
                hdr = json.loads(hdr_bytes.decode("utf-8"))
                if not isinstance(hdr, dict):
                    raise ValueError(f"Safetensors header must be a JSON object in {sp}")
                data_base = 8 + hlen
                for k, info in hdr.items():
                    if k == "__metadata__":
                        continue
                    if not isinstance(info, dict):
                        raise ValueError(f"Malformed tensor metadata for '{k}' in {sp}")
                    offsets = info.get("data_offsets")
                    if not isinstance(offsets, list) or len(offsets) != 2:
                        raise ValueError(f"Malformed data_offsets for '{k}' in {sp}")
                    off0, off1 = int(offsets[0]), int(offsets[1])
                    if off0 < 0 or off1 < off0 or data_base + off1 > file_size:
                        raise ValueError(
                            f"Tensor '{k}' data_offsets [{off0}, {off1}) out of bounds in {sp} (file_size={file_size})"
                        )
                    raw_shape = info.get("shape")
                    if not isinstance(raw_shape, list):
                        raise ValueError(f"Malformed shape for '{k}' in {sp}")
                    shp = [int(d) for d in raw_shape]
                    if any(d < 0 for d in shp):
                        raise ValueError(f"Negative dimension in shape {shp} for '{k}' in {sp}")
                    dt = str(info["dtype"])
                    nbytes = off1 - off0
                    dt_bytes = _ST_DTYPE_BYTES.get(dt.upper())
                    if dt_bytes is not None:
                        elems = 1
                        for d in shp:
                            elems *= d
                        if nbytes != elems * dt_bytes:
                            raise ValueError(
                                f"Tensor '{k}' byte count mismatch in {sp}: offsets span {nbytes} B != "
                                f"shape {shp} * {dt} ({elems * dt_bytes} B)"
                            )
                    self._entries[k] = (
                        sp,
                        dt,
                        shp,
                        data_base + off0,
                        nbytes,
                    )

    def keys(self) -> list[str]:
        return list(self._entries.keys())

    def has(self, key: str) -> bool:
        return key in self._entries

    def meta(self, key: str) -> tuple[str, list[int]]:
        _, dt, shp, _, _ = self._entries[key]
        return dt, list(shp)

    def read_raw(self, key: str) -> tuple[str, list[int], bytes]:
        sp, dt, shp, off, nbytes = self._entries[key]
        with sp.open("rb") as f:
            f.seek(off)
            raw = f.read(nbytes)
        if len(raw) != nbytes:
            raise IOError(f"Short read on tensor {key} in {sp}")
        return dt, list(shp), raw

    def read_f32(self, key: str) -> np.ndarray:
        dt, shp, raw = self.read_raw(key)
        return decode_safetensor_to_f32(raw, dt, shp)


class JaneVisionWriter:
    """Writes canonical `JANEv001` 256-byte-aligned vision section containers with FNV-1a-64."""

    def __init__(self) -> None:
        self._items: list[tuple[str, int, list[int], bytes, int]] = []
        self._names: set[str] = set()

    def add(self, name: str, fmt: int, shape: list[int], raw: bytes) -> None:
        nb = name.encode("utf-8")
        if len(nb) >= 128:
            raise ValueError(f"Tensor name exceeds 127 bytes: {name}")
        if name in self._names:
            raise ValueError(f"Duplicate canonical vision tensor: {name}")
        if not (1 <= len(shape) <= 4):
            raise ValueError(f"Tensor '{name}' invalid ndim={len(shape)}")
        expected_elems = 1
        for d in shape:
            if d <= 0:
                raise ValueError(f"Tensor '{name}' has non-positive dim in shape {shape}")
            expected_elems *= int(d)
        expected_bytes = expected_elems * elem_bytes_for_fmt(fmt)
        if len(raw) != expected_bytes:
            raise ValueError(
                f"Tensor '{name}' nbytes={len(raw)} != expected {expected_bytes} for shape={shape} fmt={fmt}"
            )
        chk = fnv1a_64(raw)
        self._names.add(name)
        self._items.append((name, fmt, [int(d) for d in shape], raw, chk))

    def write(self, path: Path, metadata: dict[str, Any]) -> int:
        meta_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
        meta_off = align_up(HDR_SIZE)
        dir_off = align_up(meta_off + len(meta_bytes))
        data_off = align_up(dir_off + ENT_SIZE * len(self._items))

        offsets: list[int] = []
        cursor = data_off
        for _, _, _, raw, _ in self._items:
            offsets.append(cursor)
            cursor = align_up(cursor + len(raw))
        total_bytes = cursor

        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("wb") as f:
            f.write(
                struct.pack(
                    HDR_FMT,
                    JANE_MAGIC,
                    1,
                    len(self._items),
                    dir_off,
                    data_off,
                    meta_off,
                    len(meta_bytes),
                    total_bytes,
                )
            )
            f.write(b"\x00" * (meta_off - f.tell()))
            f.write(meta_bytes)
            f.write(b"\x00" * (dir_off - f.tell()))
            for (name, fmt, shape, raw, chk), off in zip(self._items, offsets):
                nb = name.encode("utf-8")
                padded_name = nb + b"\x00" * (128 - len(nb))
                s4 = [shape[i] if i < len(shape) else 0 for i in range(4)]
                f.write(
                    struct.pack(
                        ENT_FMT,
                        padded_name,
                        fmt,
                        len(shape),
                        0,
                        s4[0],
                        s4[1],
                        s4[2],
                        s4[3],
                        off,
                        len(raw),
                        chk,
                    )
                )
            for (_, _, _, raw, _), off in zip(self._items, offsets):
                if off > f.tell():
                    f.write(b"\x00" * (off - f.tell()))
                f.write(raw)
            if total_bytes > f.tell():
                f.write(b"\x00" * (total_bytes - f.tell()))
        return total_bytes


# ---------------------------------------------------------------------------
# HF Checkpoint Key Normalization & Architecture Detection
# ---------------------------------------------------------------------------

_TOWER_PREFIXES = (
    "model.visual.",
    "visual.",
    "model.vision_tower.vision_model.",
    "vision_tower.vision_model.",
    "model.vision_tower.",
    "vision_tower.",
    "model.vision_encoder.vision_model.",
    "vision_encoder.vision_model.",
    "model.vision_encoder.",
    "vision_encoder.",
    "vision_model.",
)

_PROJ_PREFIXES = (
    "model.multi_modal_projector.",
    "multi_modal_projector.",
    "model.mm_projector.",
    "mm_projector.",
    "model.vision_adapter.",
    "vision_adapter.",
    "model.vision_projection.",
    "vision_projection.",
    "projector.",
)

_BLOCK_RE = re.compile(r"^(?:blocks|transformer\.layers|encoder\.layers|layers)\.(\d+)\.(.+)$")


def _strip_prefix(key: str, prefixes: tuple[str, ...]) -> str | None:
    for pfx in prefixes:
        if key.startswith(pfx):
            return key[len(pfx):]
    return None


def _detect_arch_from_config(cfg: dict[str, Any], vc: dict[str, Any], st_keys: list[str]) -> tuple[str, str]:
    candidates = [
        str(vc.get("model_type", "")),
        str(cfg.get("model_type", "")),
        " ".join(str(a) for a in cfg.get("architectures", []) if isinstance(a, str)),
    ]
    joined = " ".join(candidates).lower()
    raw_label = str(vc.get("model_type") or cfg.get("model_type") or "")

    if any(tok in joined for tok in ("qwen_vl", "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_5_vl", "qwen3_8_vl", "qwen4", "qwen3vl", "qwen2vl")):
        return ARCH_QWEN_VL, raw_label or ARCH_QWEN_VL
    if any(tok in joined for tok in ("pixtral", "mistral", "nemochonk")):
        return ARCH_PIXTRAL, raw_label or ARCH_PIXTRAL
    if any(tok in joined for tok in ("muse", "siglip", "gemma")):
        return ARCH_MUSE_VISION, raw_label or ARCH_MUSE_VISION

    # Fallback: inspect safetensors key patterns
    if any("visual.merger." in k or k.startswith("visual.merger.") for k in st_keys):
        return ARCH_QWEN_VL, raw_label or ARCH_QWEN_VL
    if any("patch_conv." in k or "transformer.layers." in k or ".attention_norm." in k for k in st_keys):
        return ARCH_PIXTRAL, raw_label or ARCH_PIXTRAL
    if any("embeddings.patch_embedding." in k or "vision_tower." in k or "vision_adapter." in k for k in st_keys):
        return ARCH_MUSE_VISION, raw_label or ARCH_MUSE_VISION

    raise ValueError(
        f"Cannot auto-detect vision architecture from config (model_type={raw_label!r}) or checkpoint keys; "
        f"pass --arch muse_vision|pixtral|qwen_vl explicitly"
    )


def _normalize_arch_arg(arch_arg: str) -> str:
    low = arch_arg.strip().lower().replace("-", "_")
    if low == "auto":
        return "auto"
    if low in ("muse_vision", "muse", "siglip", "siglip_vision_model"):
        return ARCH_MUSE_VISION
    if low in ("pixtral", "pixtral_vision", "mistral_vision"):
        return ARCH_PIXTRAL
    if low in ("qwen_vl", "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen4_vl"):
        return ARCH_QWEN_VL
    raise ValueError(f"Unsupported --arch value: {arch_arg!r}")


def _map_checkpoint_keys(st: SafetensorsIndex, arch: str) -> dict[str, Any]:
    """Map HF safetensors keys into canonical `vision.*` roles and fusion groups.

    Returns a plan dict:
      - `direct`: {canonical_name: (hf_key, kind)} where kind in ("patch_embed", "2d", "1d")
      - `fuse_qkv`: {layer_idx: {"w": [qk, kk, vk], "b": [qkb, kkb, vkb] or None}}
      - `fuse_gate_up`: {layer_idx: {"w": [gk, uk], "b": [gkb, ukb] or None}}
      - `skipped`: list of non-vision or auxiliary keys (e.g. text model / deepstack)
      - `unmapped_vision`: list of unrecognized vision keys (fails closed!)
    """
    direct: dict[str, tuple[str, str]] = {}
    qkv_parts: dict[int, dict[str, dict[str, str]]] = {}
    mlp_parts: dict[int, dict[str, dict[str, str]]] = {}
    skipped: list[str] = []
    unmapped_vision: list[str] = []

    def add_direct(canon: str, hf_key: str, kind: str) -> None:
        if canon in direct:
            raise ValueError(f"Duplicate mapping for canonical tensor '{canon}': {direct[canon][0]} vs {hf_key}")
        direct[canon] = (hf_key, kind)

    for key in sorted(st.keys()):
        # 1) Projector prefixes (Pixtral / Muse / LLaVA)
        proj_rel = _strip_prefix(key, _PROJ_PREFIXES)
        if proj_rel is not None:
            if proj_rel in ("norm.weight", "ln.weight", "layernorm.weight"):
                add_direct("vision.projector.norm.weight", key, "1d")
            elif proj_rel in ("norm.bias", "ln.bias", "layernorm.bias"):
                add_direct("vision.projector.norm.bias", key, "1d")
            elif proj_rel == "patch_merger.merging_layer.weight":
                add_direct("vision.projector.patch_merge.weight", key, "2d")
            elif proj_rel in ("linear_1.weight", "fc1.weight", "w_in.weight", "0.weight", "mlp.0.weight"):
                add_direct("vision.projector.fc1.weight", key, "2d")
            elif proj_rel in ("linear_1.bias", "fc1.bias", "w_in.bias", "0.bias", "mlp.0.bias"):
                add_direct("vision.projector.fc1.bias", key, "1d")
            elif proj_rel in ("linear_2.weight", "fc2.weight", "w_out.weight", "2.weight", "mlp.2.weight"):
                add_direct("vision.projector.fc2.weight", key, "2d")
            elif proj_rel in ("linear_2.bias", "fc2.bias", "w_out.bias", "2.bias", "mlp.2.bias"):
                add_direct("vision.projector.fc2.bias", key, "1d")
            else:
                unmapped_vision.append(key)
            continue

        # 2) Vision tower prefixes
        rel = _strip_prefix(key, _TOWER_PREFIXES)
        if rel is None:
            skipped.append(key)
            continue

        # Patch embedding
        if rel in ("patch_embed.proj.weight", "patch_embed.weight", "patch_conv.weight", "embeddings.patch_embedding.weight"):
            add_direct("vision.patch_embed.weight", key, "patch_embed")
            continue
        if rel in ("patch_embed.proj.bias", "patch_embed.bias", "patch_conv.bias", "embeddings.patch_embedding.bias"):
            add_direct("vision.patch_embed.bias", key, "1d")
            continue

        # Position embedding
        if rel in ("pos_embed.weight", "embeddings.position_embedding.weight", "position_embedding.weight"):
            add_direct("vision.pos_embed.weight", key, "2d")
            continue

        # Pre / Post norm
        if rel in ("ln_pre.weight", "pre_layrnorm.weight", "pre_layernorm.weight", "pre_norm.weight"):
            add_direct("vision.pre_norm.weight", key, "1d")
            continue
        if rel in ("ln_pre.bias", "pre_layrnorm.bias", "pre_layernorm.bias", "pre_norm.bias"):
            add_direct("vision.pre_norm.bias", key, "1d")
            continue
        if rel in ("post_layernorm.weight", "post_norm.weight", "ln_post.weight"):
            add_direct("vision.post_norm.weight", key, "1d")
            continue
        if rel in ("post_layernorm.bias", "post_norm.bias", "ln_post.bias"):
            add_direct("vision.post_norm.bias", key, "1d")
            continue

        # Qwen-VL spatial merger
        if rel.startswith("merger."):
            mrel = rel[len("merger."):]
            if mrel in ("norm.weight", "ln_q.weight"):
                add_direct("vision.merger.norm.weight", key, "1d")
            elif mrel in ("norm.bias", "ln_q.bias"):
                add_direct("vision.merger.norm.bias", key, "1d")
            elif mrel in ("linear_fc1.weight", "mlp.0.weight", "fc1.weight"):
                add_direct("vision.merger.fc1.weight", key, "2d")
            elif mrel in ("linear_fc1.bias", "mlp.0.bias", "fc1.bias"):
                add_direct("vision.merger.fc1.bias", key, "1d")
            elif mrel in ("linear_fc2.weight", "mlp.2.weight", "fc2.weight"):
                add_direct("vision.merger.fc2.weight", key, "2d")
            elif mrel in ("linear_fc2.bias", "mlp.2.bias", "fc2.bias"):
                add_direct("vision.merger.fc2.bias", key, "1d")
            else:
                unmapped_vision.append(key)
            continue

        # Optional deepstack auxiliary mergers (Qwen3-VL) / head pools — cleanly skipped
        if rel.startswith(("deepstack_merger_list.", "head.", "embeddings.position_ids")):
            skipped.append(key)
            continue

        # Transformer blocks
        bm = _BLOCK_RE.match(rel)
        if bm is not None:
            li = int(bm.group(1))
            sub = bm.group(2)
            pfx = f"vision.blocks.{li}."

            # Norms
            if sub in ("norm1.weight", "layer_norm1.weight", "attention_norm.weight", "input_layernorm.weight"):
                add_direct(pfx + "norm1.weight", key, "1d")
                continue
            if sub in ("norm1.bias", "layer_norm1.bias", "attention_norm.bias", "input_layernorm.bias"):
                add_direct(pfx + "norm1.bias", key, "1d")
                continue
            if sub in ("norm2.weight", "layer_norm2.weight", "ffn_norm.weight", "post_attention_layernorm.weight"):
                add_direct(pfx + "norm2.weight", key, "1d")
                continue
            if sub in ("norm2.bias", "layer_norm2.bias", "ffn_norm.bias", "post_attention_layernorm.bias"):
                add_direct(pfx + "norm2.bias", key, "1d")
                continue

            # Attention (fused QKV or separate Q/K/V)
            if sub in ("attn.qkv.weight", "self_attn.qkv.weight", "attention.qkv.weight"):
                add_direct(pfx + "attn.qkv.weight", key, "2d")
                continue
            if sub in ("attn.qkv.bias", "self_attn.qkv.bias", "attention.qkv.bias"):
                add_direct(pfx + "attn.qkv.bias", key, "1d")
                continue
            if sub in ("attn.proj.weight", "self_attn.out_proj.weight", "self_attn.o_proj.weight", "attention.o_proj.weight", "attention.wo.weight"):
                add_direct(pfx + "attn.proj.weight", key, "2d")
                continue
            if sub in ("attn.proj.bias", "self_attn.out_proj.bias", "self_attn.o_proj.bias", "attention.o_proj.bias", "attention.wo.bias"):
                add_direct(pfx + "attn.proj.bias", key, "1d")
                continue

            qkv_m = re.match(r"^(?:attn|self_attn|attention)\.(q_proj|k_proj|v_proj|wq|wk|wv)\.(weight|bias)$", sub)
            if qkv_m is not None:
                role = qkv_m.group(1)[0] if qkv_m.group(1).endswith("_proj") else qkv_m.group(1)[1]
                wb = qkv_m.group(2)
                qkv_parts.setdefault(li, {}).setdefault(wb, {})[role] = key
                continue

            # MLP: GELU (fc1/fc2)
            if sub in ("mlp.linear_fc1.weight", "mlp.fc1.weight", "feed_forward.fc1.weight"):
                add_direct(pfx + "mlp.fc1.weight", key, "2d")
                continue
            if sub in ("mlp.linear_fc1.bias", "mlp.fc1.bias", "feed_forward.fc1.bias"):
                add_direct(pfx + "mlp.fc1.bias", key, "1d")
                continue
            if sub in ("mlp.linear_fc2.weight", "mlp.fc2.weight", "feed_forward.fc2.weight"):
                add_direct(pfx + "mlp.fc2.weight", key, "2d")
                continue
            if sub in ("mlp.linear_fc2.bias", "mlp.fc2.bias", "feed_forward.fc2.bias"):
                add_direct(pfx + "mlp.fc2.bias", key, "1d")
                continue

            # MLP: SwiGLU (fused gate_up or separate gate/up + down)
            if sub in ("mlp.gate_up.weight", "mlp.gate_up_proj.weight", "feed_forward.gate_up.weight"):
                add_direct(pfx + "mlp.gate_up.weight", key, "2d")
                continue
            if sub in ("mlp.gate_up.bias", "mlp.gate_up_proj.bias", "feed_forward.gate_up.bias"):
                add_direct(pfx + "mlp.gate_up.bias", key, "1d")
                continue
            if sub in ("mlp.down_proj.weight", "mlp.down.weight", "feed_forward.down_proj.weight", "feed_forward.w2.weight"):
                add_direct(pfx + "mlp.down.weight", key, "2d")
                continue
            if sub in ("mlp.down_proj.bias", "mlp.down.bias", "feed_forward.down_proj.bias", "feed_forward.w2.bias"):
                add_direct(pfx + "mlp.down.bias", key, "1d")
                continue

            gu_m = re.match(r"^(?:mlp|feed_forward)\.(gate_proj|up_proj|w1|w3)\.(weight|bias)$", sub)
            if gu_m is not None:
                role = "gate" if gu_m.group(1) in ("gate_proj", "w1") else "up"
                wb = gu_m.group(2)
                mlp_parts.setdefault(li, {}).setdefault(wb, {})[role] = key
                continue

        unmapped_vision.append(key)

    # Finalize fusion groups
    fuse_qkv: dict[int, dict[str, list[str]]] = {}
    for li, d in sorted(qkv_parts.items()):
        fuse_qkv[li] = {}
        for wb, parts in d.items():
            if set(parts.keys()) != {"q", "k", "v"}:
                raise ValueError(f"Block {li} incomplete Q/K/V {wb} tensors: {sorted(parts.keys())}")
            fuse_qkv[li][wb] = [parts["q"], parts["k"], parts["v"]]

    fuse_gate_up: dict[int, dict[str, list[str]]] = {}
    for li, d in sorted(mlp_parts.items()):
        fuse_gate_up[li] = {}
        for wb, parts in d.items():
            if set(parts.keys()) != {"gate", "up"}:
                raise ValueError(f"Block {li} incomplete SwiGLU gate/up {wb} tensors: {sorted(parts.keys())}")
            fuse_gate_up[li][wb] = [parts["gate"], parts["up"]]

    return {
        "direct": direct,
        "fuse_qkv": fuse_qkv,
        "fuse_gate_up": fuse_gate_up,
        "skipped": skipped,
        "unmapped_vision": unmapped_vision,
    }


def extract_vision_config(
    ckpt_dir: Path,
    st: SafetensorsIndex,
    plan: dict[str, Any],
    arch_override: str,
    dtype_str: str,
) -> dict[str, Any]:
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {ckpt_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    vc = cfg.get("vision_config") or cfg.get("vision_encoder") or cfg
    if not isinstance(vc, dict):
        raise ValueError("config.json vision_config must be an object")

    pp: dict[str, Any] = {}
    pp_path = ckpt_dir / "preprocessor_config.json"
    if pp_path.is_file():
        pp = json.loads(pp_path.read_text(encoding="utf-8"))

    arch_norm = _normalize_arch_arg(arch_override)
    if arch_norm == "auto":
        arch, arch_raw = _detect_arch_from_config(cfg, vc, st.keys())
    else:
        arch = arch_norm
        arch_raw = str(vc.get("model_type") or cfg.get("model_type") or arch)

    direct = plan["direct"]
    fuse_gate_up = plan["fuse_gate_up"]

    hidden_size = int(vc.get("hidden_size") or vc.get("embed_dim") or 0)
    intermediate_size = int(vc.get("intermediate_size") or vc.get("mlp_dim") or vc.get("ffn_dim") or 0)
    num_hidden_layers = int(vc.get("num_hidden_layers") or vc.get("depth") or vc.get("num_layers") or 0)
    num_attention_heads = int(vc.get("num_attention_heads") or vc.get("num_heads") or 0)
    patch_size = int(vc.get("patch_size") or pp.get("patch_size") or 0)
    image_size = int(vc.get("image_size") or 0)
    in_channels = int(vc.get("in_channels") or vc.get("num_channels") or 3)

    default_merge = 2 if arch == ARCH_QWEN_VL else 1
    spatial_merge_size = int(
        vc.get("spatial_merge_size")
        or cfg.get("spatial_merge_size")
        or pp.get("merge_size")
        or default_merge
    )
    default_tpatch = 2 if arch == ARCH_QWEN_VL else 1
    temporal_patch_size = int(
        vc.get("temporal_patch_size")
        or pp.get("temporal_patch_size")
        or default_tpatch
    )

    # Resolve text_hidden_size from config or final output projection tensor shape
    text_hidden_size = int(
        vc.get("out_hidden_size")
        or vc.get("text_hidden_size")
        or (cfg.get("text_config") or {}).get("hidden_size", 0)
        or (cfg.get("hidden_size", 0) if vc is not cfg else 0)
    )
    out_proj_key = "vision.merger.fc2.weight" if arch == ARCH_QWEN_VL else "vision.projector.fc2.weight"
    if text_hidden_size <= 0 and out_proj_key in direct:
        _, shp = st.meta(direct[out_proj_key][0])
        if len(shp) == 2:
            text_hidden_size = int(shp[0])

    # Detect actual norm/MLP/pos-embed structure from checkpoint tensors so variants (e.g. Qwen2.5-VL RMSNorm/SwiGLU) match 1:1
    has_norm1_bias = "vision.blocks.0.norm1.bias" in direct
    has_swiglu_tensors = (
        "vision.blocks.0.mlp.gate_up.weight" in direct
        or 0 in fuse_gate_up
        or "vision.blocks.0.mlp.down.weight" in direct
    )
    has_pos_embed = "vision.pos_embed.weight" in direct

    use_rms_norm = bool(vc.get("use_rms_norm", not has_norm1_bias))
    use_swiglu = bool(vc.get("use_swiglu", has_swiglu_tensors))
    use_2d_rope = bool(vc.get("use_2d_rope", arch in (ARCH_PIXTRAL, ARCH_QWEN_VL)))
    use_abs_pos_embed = bool(vc.get("use_abs_pos_embed", has_pos_embed))

    default_eps = 1e-5 if arch == ARCH_PIXTRAL else 1e-6
    layer_norm_eps = float(vc.get("layer_norm_eps", vc.get("rms_norm_eps", default_eps)))
    rope_theta = float(vc.get("rope_theta", 10000.0))

    default_mean = _CLIP_MEAN if arch == ARCH_PIXTRAL else _HALF_MEAN
    default_std = _CLIP_STD if arch == ARCH_PIXTRAL else _HALF_STD
    mean = [float(x) for x in (pp.get("image_mean") or vc.get("mean") or vc.get("image_mean") or default_mean)]
    std = [float(x) for x in (pp.get("image_std") or vc.get("std") or vc.get("image_std") or default_std)]

    placeholder_map = {
        ARCH_MUSE_VISION: "<|image|>",
        ARCH_PIXTRAL: "[IMG]",
        ARCH_QWEN_VL: "<|image_pad|>",
    }
    image_placeholder_token = str(vc.get("image_placeholder_token") or placeholder_map[arch])
    image_token_id = int(cfg.get("image_token_id", cfg.get("image_token_index", vc.get("image_token_id", -1))))

    vcfg = {
        "arch": arch,
        "arch_raw": arch_raw,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "patch_size": patch_size,
        "image_size": image_size,
        "in_channels": in_channels,
        "spatial_merge_size": spatial_merge_size,
        "temporal_patch_size": temporal_patch_size,
        "text_hidden_size": text_hidden_size,
        "layer_norm_eps": layer_norm_eps,
        "rope_theta": rope_theta,
        "use_rms_norm": use_rms_norm,
        "use_swiglu": use_swiglu,
        "use_2d_rope": use_2d_rope,
        "use_abs_pos_embed": use_abs_pos_embed,
        "mean": mean,
        "std": std,
        "image_placeholder_token": image_placeholder_token,
        "image_token_id": image_token_id,
        "weight_dtype": dtype_str,
    }
    _validate_vision_config_dict(vcfg)
    return vcfg


def _validate_vision_config_dict(vc: dict[str, Any]) -> None:
    if vc["arch"] not in VALID_ARCHES:
        raise ValueError(f"Unsupported vision arch: {vc['arch']!r}")
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "patch_size", "text_hidden_size"):
        if int(vc[key]) <= 0:
            raise ValueError(f"vision_config.{key} must be > 0, got {vc[key]}")
    if vc["hidden_size"] % vc["num_attention_heads"] != 0:
        raise ValueError("vision_config.hidden_size must be divisible by num_attention_heads")
    img_sz = int(vc.get("image_size", 0))
    if img_sz < 0 or img_sz > 8192:
        raise ValueError(f"vision_config.image_size out of range (0..8192): {img_sz}")
    if not (1 <= int(vc["in_channels"]) <= 4):
        raise ValueError(f"vision_config.in_channels out of range: {vc['in_channels']}")
    if not (1 <= int(vc["spatial_merge_size"]) <= 8):
        raise ValueError(f"vision_config.spatial_merge_size out of range: {vc['spatial_merge_size']}")
    if not (1 <= int(vc.get("temporal_patch_size", 1)) <= 8):
        raise ValueError(f"vision_config.temporal_patch_size out of range: {vc.get('temporal_patch_size')}")
    eps = float(vc.get("layer_norm_eps", 1e-6))
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"vision_config.layer_norm_eps must be finite and > 0, got {eps!r}")
    rope_theta = float(vc.get("rope_theta", 10000.0))
    if not math.isfinite(rope_theta) or rope_theta <= 0.0:
        raise ValueError(f"vision_config.rope_theta must be finite and > 0, got {rope_theta!r}")
    mean = vc.get("mean")
    std = vc.get("std")
    if (
        not isinstance(mean, list)
        or not isinstance(std, list)
        or len(mean) != 3
        or len(std) != 3
        or any(not math.isfinite(float(x)) for x in mean)
        or any(not math.isfinite(float(x)) or float(x) <= 0.0 for x in std)
    ):
        raise ValueError("vision_config.mean/std must be 3-element finite arrays with std > 0")


def _compute_planned_shapes(st: SafetensorsIndex, plan: dict[str, Any], vc: dict[str, Any]) -> dict[str, list[int]]:
    planned: dict[str, list[int]] = {}
    for canon, (hf_key, kind) in plan["direct"].items():
        _, shp = st.meta(hf_key)
        if kind == "patch_embed":
            if len(shp) == 5:
                # Qwen-VL Conv3d [H_v, C, T_p, P, P] -> summed over T_p -> [H_v, C * P * P]
                planned[canon] = [shp[0], shp[1] * shp[3] * shp[4]]
            elif len(shp) == 4:
                # Conv2d [H_v, C, P, P] -> [H_v, C * P * P]
                planned[canon] = [shp[0], shp[1] * shp[2] * shp[3]]
            elif len(shp) == 2:
                planned[canon] = list(shp)
            else:
                raise ValueError(f"Unexpected patch_embed ndim={len(shp)} shape={shp} on {hf_key}")
        else:
            planned[canon] = list(shp)

    for li, d in plan["fuse_qkv"].items():
        for wb, keys in d.items():
            shps = [st.meta(k)[1] for k in keys]
            if wb == "weight":
                planned[f"vision.blocks.{li}.attn.qkv.weight"] = [sum(s[0] for s in shps), shps[0][1]]
            else:
                planned[f"vision.blocks.{li}.attn.qkv.bias"] = [sum(s[0] for s in shps)]

    for li, d in plan["fuse_gate_up"].items():
        for wb, keys in d.items():
            shps = [st.meta(k)[1] for k in keys]
            if wb == "weight":
                planned[f"vision.blocks.{li}.mlp.gate_up.weight"] = [sum(s[0] for s in shps), shps[0][1]]
            else:
                planned[f"vision.blocks.{li}.mlp.gate_up.bias"] = [sum(s[0] for s in shps)]

    _validate_planned_tensor_shapes(planned, vc)
    return planned


def _validate_planned_tensor_shapes(shapes: dict[str, list[int]], vc: dict[str, Any]) -> None:
    h_v = int(vc["hidden_size"])
    i_v = int(vc["intermediate_size"])
    p_dim = int(vc["in_channels"]) * int(vc["patch_size"]) * int(vc["patch_size"])
    m_in = h_v * int(vc["spatial_merge_size"]) * int(vc["spatial_merge_size"])
    h_text = int(vc["text_hidden_size"])
    n_layers = int(vc["num_hidden_layers"])
    use_rms = bool(vc["use_rms_norm"])
    use_swiglu = bool(vc["use_swiglu"])
    use_abs_pos = bool(vc["use_abs_pos_embed"])
    arch = str(vc["arch"])

    def req(name: str, expect: list[int]) -> None:
        if name not in shapes:
            raise ValueError(f"Missing required canonical vision tensor: {name}")
        got = shapes[name]
        if len(got) != len(expect) or any(e != 0 and g != e for g, e in zip(got, expect)):
            raise ValueError(f"Shape mismatch for '{name}': expected {expect}, got {got}")

    def opt(name: str, expect: list[int]) -> None:
        if name in shapes:
            req(name, expect)

    req("vision.patch_embed.weight", [h_v, p_dim])
    opt("vision.patch_embed.bias", [h_v])
    if use_abs_pos:
        req("vision.pos_embed.weight", [0, h_v])
    else:
        opt("vision.pos_embed.weight", [0, h_v])
    opt("vision.pre_norm.weight", [h_v])
    opt("vision.pre_norm.bias", [h_v])

    for i in range(n_layers):
        pfx = f"vision.blocks.{i}."
        req(pfx + "norm1.weight", [h_v])
        if not use_rms:
            req(pfx + "norm1.bias", [h_v])
        else:
            opt(pfx + "norm1.bias", [h_v])
        req(pfx + "attn.qkv.weight", [3 * h_v, h_v])
        opt(pfx + "attn.qkv.bias", [3 * h_v])
        req(pfx + "attn.proj.weight", [h_v, h_v])
        opt(pfx + "attn.proj.bias", [h_v])
        req(pfx + "norm2.weight", [h_v])
        if not use_rms:
            req(pfx + "norm2.bias", [h_v])
        else:
            opt(pfx + "norm2.bias", [h_v])

        if use_swiglu:
            req(pfx + "mlp.gate_up.weight", [2 * i_v, h_v])
            opt(pfx + "mlp.gate_up.bias", [2 * i_v])
            req(pfx + "mlp.down.weight", [h_v, i_v])
            opt(pfx + "mlp.down.bias", [h_v])
        else:
            req(pfx + "mlp.fc1.weight", [i_v, h_v])
            opt(pfx + "mlp.fc1.bias", [i_v])
            req(pfx + "mlp.fc2.weight", [h_v, i_v])
            opt(pfx + "mlp.fc2.bias", [h_v])

    opt("vision.post_norm.weight", [h_v])
    opt("vision.post_norm.bias", [h_v])

    if arch == ARCH_QWEN_VL:
        req("vision.merger.norm.weight", [0])
        mn = shapes["vision.merger.norm.weight"][0]
        if mn not in (h_v, m_in):
            raise ValueError(f"vision.merger.norm.weight dim {mn} not in ({h_v}, {m_in})")
        opt("vision.merger.norm.bias", [mn])
        req("vision.merger.fc1.weight", [0, m_in])
        p_mid = shapes["vision.merger.fc1.weight"][0]
        opt("vision.merger.fc1.bias", [p_mid])
        req("vision.merger.fc2.weight", [h_text, p_mid])
        opt("vision.merger.fc2.bias", [h_text])
    else:
        if "vision.projector.norm.weight" in shapes:
            req("vision.projector.norm.weight", [0])
            pn = shapes["vision.projector.norm.weight"][0]
            if pn not in (h_v, m_in):
                raise ValueError(f"vision.projector.norm.weight dim {pn} not in ({h_v}, {m_in})")
            opt("vision.projector.norm.bias", [pn])
        fc1_in = m_in
        if "vision.projector.patch_merge.weight" in shapes:
            req("vision.projector.patch_merge.weight", [h_v, m_in])
            fc1_in = h_v
        req("vision.projector.fc1.weight", [0, fc1_in])
        p_mid = shapes["vision.projector.fc1.weight"][0]
        opt("vision.projector.fc1.bias", [p_mid])
        req("vision.projector.fc2.weight", [h_text, p_mid])
        opt("vision.projector.fc2.bias", [h_text])


def verify_vision_jane(path: str | Path) -> dict[str, Any]:
    """Stream-verify a `.jane` vision section container (header, non-overlap, alignment, metadata, shapes, FNV-1a-64)."""
    p = Path(path)
    file_size = p.stat().st_size
    if file_size < HDR_SIZE:
        raise ValueError(f"File too small for JANEv001 header: {file_size} bytes")

    with p.open("rb") as f:
        hdr_raw = f.read(HDR_SIZE)
        if len(hdr_raw) != HDR_SIZE:
            raise ValueError(f"Short read on JANEv001 header: {len(hdr_raw)} bytes")
        magic, version, tensor_count, dir_off, data_off, meta_off, meta_bytes, total_bytes = struct.unpack(
            HDR_FMT, hdr_raw
        )
        if magic != JANE_MAGIC:
            raise ValueError(f"Expected JANEv001 magic, got {magic!r}")
        if version != 1:
            raise ValueError(f"Unsupported container version: {version}")
        if total_bytes != file_size:
            raise ValueError(f"Header total_file_bytes={total_bytes} != actual file size {file_size}")
        if (meta_off % ALIGN) != 0 or (dir_off % ALIGN) != 0 or (data_off % ALIGN) != 0:
            raise ValueError("Unaligned header section offsets (must be 256-byte aligned)")
        if meta_bytes == 0 or meta_bytes > _MAX_JANE_META_BYTES:
            raise ValueError(f"Metadata JSON size out of range: {meta_bytes}")
        if tensor_count > _MAX_JANE_TENSORS:
            raise ValueError(f"tensor_count exceeds limit ({tensor_count} > {_MAX_JANE_TENSORS})")
        dir_bytes = tensor_count * ENT_SIZE
        if meta_off < HDR_SIZE or meta_off > total_bytes or meta_bytes > total_bytes - meta_off:
            raise ValueError("Metadata JSON range exceeds file bounds")
        if dir_off < HDR_SIZE or dir_off > total_bytes or dir_bytes > total_bytes - dir_off:
            raise ValueError("Tensor directory range exceeds file bounds")
        if data_off < HDR_SIZE or data_off > total_bytes:
            raise ValueError("Data section offset exceeds file bounds")

        # Verify sections [header, metadata, directory, data] do not overlap
        sections = [
            ("header", 0, HDR_SIZE),
            ("metadata", meta_off, meta_off + meta_bytes),
            ("directory", dir_off, dir_off + dir_bytes),
            ("data", data_off, total_bytes),
        ]
        sections_sorted = sorted(sections, key=lambda x: (x[1], x[2]))
        for (n1, s1, e1), (n2, s2, e2) in zip(sections_sorted, sections_sorted[1:]):
            if e1 > s2:
                raise ValueError(f"Overlapping container sections: {n1}[{s1},{e1}) overlaps {n2}[{s2},{e2})")

        f.seek(meta_off)
        meta_raw = f.read(meta_bytes)
        if len(meta_raw) != meta_bytes:
            raise ValueError("Truncated metadata JSON payload")
        meta = json.loads(meta_raw.decode("utf-8"))
        if not isinstance(meta, dict) or meta.get("section") != "vision":
            raise ValueError(f"Expected metadata section=='vision', got {meta.get('section') if isinstance(meta, dict) else type(meta)!r}")
        vc = meta.get("vision_config")
        if not isinstance(vc, dict):
            raise ValueError("Missing vision_config object in metadata")
        _validate_vision_config_dict(vc)

        f.seek(dir_off)
        dir_raw = f.read(dir_bytes)
        if len(dir_raw) != dir_bytes:
            raise ValueError("Truncated tensor directory")

        shapes: dict[str, list[int]] = {}
        tensor_spans: list[tuple[int, int, str, int, int]] = []
        for i in range(tensor_count):
            eoff = i * ENT_SIZE
            nb, fmt, ndim, _, s0, s1, s2, s3, toff, nbytes, chk = struct.unpack(
                ENT_FMT, dir_raw[eoff:eoff + ENT_SIZE]
            )
            name = nb.split(b"\x00", 1)[0].decode("utf-8")
            if not name:
                raise ValueError(f"Empty tensor name at directory entry #{i}")
            if name in shapes:
                raise ValueError(f"Duplicate tensor name '{name}' in vision container")
            if not (1 <= ndim <= 4):
                raise ValueError(f"Tensor '{name}' invalid ndim={ndim} (expected 1..4)")
            if toff < data_off:
                raise ValueError(f"Tensor '{name}' offset {toff} precedes data_offset {data_off}")
            if (toff % ALIGN) != 0:
                raise ValueError(f"Tensor '{name}' offset {toff} is not 256-byte aligned")
            if toff > total_bytes or nbytes > total_bytes - toff:
                raise ValueError(f"Tensor '{name}' exceeds file bounds")
            shp = [s0, s1, s2, s3][:ndim]
            if any(d <= 0 for d in shp):
                raise ValueError(f"Tensor '{name}' has non-positive dim in shape {shp}")
            elems = 1
            for d in shp:
                elems *= d
            eb = elem_bytes_for_fmt(fmt)
            if nbytes != elems * eb:
                raise ValueError(f"Tensor '{name}' nbytes={nbytes} != expected {elems * eb}")
            if chk == 0 and nbytes > 0:
                raise ValueError(f"Tensor '{name}' missing FNV-1a-64 checksum")
            shapes[name] = shp
            tensor_spans.append((toff, toff + nbytes, name, nbytes, chk))

        # Check non-overlapping tensor payloads & stream-verify FNV-1a-64 in offset order
        tensor_spans.sort(key=lambda x: (x[0], x[1]))
        prev_end = data_off
        prev_name = "<data_start>"
        chunk_sz = 4 * 1024 * 1024  # 4 MiB streaming buffer
        for toff, tend, name, nbytes, chk in tensor_spans:
            if toff < prev_end:
                raise ValueError(
                    f"Overlapping tensor payloads: '{prev_name}' ends at {prev_end} > '{name}' start {toff}"
                )
            prev_end = tend
            prev_name = name
            if nbytes == 0:
                continue
            f.seek(toff)
            h = 14695981039346656037
            rem = nbytes
            while rem > 0:
                buf = f.read(min(chunk_sz, rem))
                if not buf:
                    raise ValueError(f"Short read while verifying tensor '{name}'")
                h = fnv1a_64_update(h, buf)
                rem -= len(buf)
            if h != chk:
                raise ValueError(f"FNV-1a-64 mismatch on '{name}': expected {chk:#x}, got {h:#x}")

    _validate_planned_tensor_shapes(shapes, vc)
    return {
        "verified": True,
        "path": str(p),
        "arch": vc["arch"],
        "tensor_count": tensor_count,
        "total_bytes": total_bytes,
        "text_hidden_size": vc["text_hidden_size"],
    }


def pack_vision_jane(
    ckpt_dir: str | Path,
    out_path: str | Path | None = None,
    arch: str = "auto",
    dtype: str = "bf16",
    dry_run: bool = False,
    verify: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    dtype_low = dtype.strip().lower()
    if dtype_low == "bf16":
        w_fmt = FMT_BF16
    elif dtype_low == "fp16":
        w_fmt = FMT_FP16
    else:
        raise ValueError(f"Unsupported --dtype {dtype!r}; expected bf16 or fp16")

    ckpt_p = Path(ckpt_dir)
    st = SafetensorsIndex(ckpt_p)

    # First-pass key map (arch-agnostic prefix mapping)
    plan = _map_checkpoint_keys(st, arch)
    if plan["unmapped_vision"]:
        raise ValueError(f"Unmapped vision tensors in checkpoint (fail closed): {plan['unmapped_vision'][:10]}")

    vc = extract_vision_config(ckpt_p, st, plan, arch, dtype_low)
    planned_shapes = _compute_planned_shapes(st, plan, vc)

    summary: dict[str, Any] = {
        "dry_run": dry_run,
        "arch": vc["arch"],
        "arch_raw": vc["arch_raw"],
        "dtype": dtype_low,
        "tensor_count": len(planned_shapes),
        "skipped_non_vision_count": len(plan["skipped"]),
        "vision_config": vc,
        "tensors": planned_shapes,
    }

    if dry_run:
        summary["elapsed_s"] = round(time.perf_counter() - t0, 4)
        return summary

    if out_path is None:
        raise ValueError("--out is required unless --dry-run is set")

    writer = JaneVisionWriter()
    canonical_order = sorted(planned_shapes.keys())
    direct = plan["direct"]
    fuse_qkv = plan["fuse_qkv"]
    fuse_gate_up = plan["fuse_gate_up"]

    for canon in canonical_order:
        if canon in direct:
            hf_key, kind = direct[canon]
            if kind == "patch_embed":
                dt, shp, raw = st.read_raw(hf_key)
                if len(shp) == 5:
                    arr = decode_safetensor_to_f32(raw, dt, shp)
                    # Sum over temporal_patch_size axis (axis=2) for exact static-image equivalence
                    arr2d = arr.sum(axis=2, dtype=np.float32).reshape(shp[0], shp[1] * shp[3] * shp[4])
                    writer.add(canon, w_fmt, list(arr2d.shape), encode_f32_to_fmt(arr2d, w_fmt))
                elif len(shp) == 4:
                    out_shp = [shp[0], shp[1] * shp[2] * shp[3]]
                    if (dt.upper() == "BF16" and w_fmt == FMT_BF16) or (dt.upper() == "F16" and w_fmt == FMT_FP16):
                        writer.add(canon, w_fmt, out_shp, raw)
                    else:
                        arr = decode_safetensor_to_f32(raw, dt, shp).reshape(out_shp)
                        writer.add(canon, w_fmt, out_shp, encode_f32_to_fmt(arr, w_fmt))
                else:
                    if (dt.upper() == "BF16" and w_fmt == FMT_BF16) or (dt.upper() == "F16" and w_fmt == FMT_FP16):
                        writer.add(canon, w_fmt, shp, raw)
                    else:
                        arr = decode_safetensor_to_f32(raw, dt, shp)
                        writer.add(canon, w_fmt, shp, encode_f32_to_fmt(arr, w_fmt))
            elif kind == "2d":
                dt, shp, raw = st.read_raw(hf_key)
                if (dt.upper() == "BF16" and w_fmt == FMT_BF16) or (dt.upper() == "F16" and w_fmt == FMT_FP16):
                    writer.add(canon, w_fmt, shp, raw)
                else:
                    arr = decode_safetensor_to_f32(raw, dt, shp)
                    writer.add(canon, w_fmt, shp, encode_f32_to_fmt(arr, w_fmt))
            else:
                # 1D norms & biases stored in FP32
                dt, shp, raw = st.read_raw(hf_key)
                if dt.upper() == "F32":
                    writer.add(canon, FMT_FP32, shp, raw)
                else:
                    arr = decode_safetensor_to_f32(raw, dt, shp)
                    writer.add(canon, FMT_FP32, shp, encode_f32_to_fmt(arr, FMT_FP32))
            continue

        # Fused QKV or SwiGLU gate_up
        m_qkv = re.match(r"^vision\.blocks\.(\d+)\.attn\.qkv\.(weight|bias)$", canon)
        if m_qkv is not None:
            li, wb = int(m_qkv.group(1)), m_qkv.group(2)
            parts = [st.read_f32(k) for k in fuse_qkv[li][wb]]
            fused = np.concatenate(parts, axis=0)
            fmt = w_fmt if wb == "weight" else FMT_FP32
            writer.add(canon, fmt, list(fused.shape), encode_f32_to_fmt(fused, fmt))
            continue

        m_gu = re.match(r"^vision\.blocks\.(\d+)\.mlp\.gate_up\.(weight|bias)$", canon)
        if m_gu is not None:
            li, wb = int(m_gu.group(1)), m_gu.group(2)
            parts = [st.read_f32(k) for k in fuse_gate_up[li][wb]]
            fused = np.concatenate(parts, axis=0)
            fmt = w_fmt if wb == "weight" else FMT_FP32
            writer.add(canon, fmt, list(fused.shape), encode_f32_to_fmt(fused, fmt))
            continue

        raise RuntimeError(f"Internal error: planned tensor '{canon}' had no producer")

    metadata = {
        "schema_version": 2,
        "section": "vision",
        "vision_config": vc,
    }
    total_bytes = writer.write(Path(out_path), metadata)
    summary["out_path"] = str(out_path)
    summary["total_bytes"] = total_bytes

    if verify:
        vinfo = verify_vision_jane(out_path)
        summary["verified"] = vinfo["verified"]

    summary["elapsed_s"] = round(time.perf_counter() - t0, 4)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Pack HF vision encoder weights into a pluggable JANEv001 `.jane` vision section."
    )
    ap.add_argument("--ckpt-dir", type=str, default=None, help="HF checkpoint directory with config.json & *.safetensors")
    ap.add_argument("--out", type=str, default=None, help="Output .jane vision section path")
    ap.add_argument("--arch", type=str, default="auto", choices=["auto", "muse_vision", "pixtral", "qwen_vl"],
                    help="Vision encoder family (default: auto)")
    ap.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16"],
                    help="Target 2D weight storage dtype (default: bf16)")
    ap.add_argument("--dry-run", action="store_true", help="Inspect & validate mapping without writing output file")
    ap.add_argument("--verify", action="store_true", help="Verify output .jane alignment, shapes & FNV-1a-64 checksums")
    args = ap.parse_args(argv)

    if args.ckpt_dir is None:
        if args.verify and args.out:
            res = verify_vision_jane(args.out)
            print(json.dumps(res, indent=2), flush=True)
            return 0
        ap.error("--ckpt-dir is required (or pass --verify --out <vision.jane> to verify an existing file)")

    res = pack_vision_jane(
        ckpt_dir=args.ckpt_dir,
        out_path=args.out,
        arch=args.arch,
        dtype=args.dtype,
        dry_run=args.dry_run,
        verify=args.verify,
    )
    print(
        f"[pack_vision_jane] arch={res['arch']} dtype={res['dtype']} tensors={res['tensor_count']} "
        f"dry_run={res['dry_run']} verified={res.get('verified', False)} "
        f"bytes={res.get('total_bytes', 0)} elapsed={res['elapsed_s']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
