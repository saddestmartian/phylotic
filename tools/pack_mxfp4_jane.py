#!/usr/bin/env python3
"""Phylotic Native MXFP4 (`E2M1` g32 `UE8M0`) `.jane` Container Packer (`JANEv001`, 256-byte aligned).

Converts Hugging Face safetensors checkpoints (including Mistral 5 Nano 95B `H=3072`, `512E`
and general dense/MoE LLMs) into native Blackwell `sm_120a` MXFP4 `.jane` containers:
  - MXFP4 tensors (`FMT_MXFP4_UE8M0_G32 = 12`, 4.25 bpw):
      * `<base>.q4`:     `[Out, In // 2]` (2D) or `[E, Out, In // 2]` (3D) uint8 packed E2M1 nibbles
                         (even element in low nibble `[3:0]`, odd element in high nibble `[7:4]`)
      * `<base>.scales`: `[Out, In // 32]` (2D) or `[E, Out, In // 32]` (3D) uint8 UE8M0 scales
                         (`2^(e - 127)`, strictly clamped to `[0x00, 0xFE]`, ZERO `0xFF` NaN scales)
  - H2 Sensitivity-Layer Protection (`--h2-protect`):
      * Keeps sensitive edge layers (`--h2-first-layers`, `--h2-last-layers`, `--h2-layers`),
        embeddings, routers, norms, conv1d, and optional `lm_head`/shared/attention projections in
        higher precision (`BF16` or per-row `FP8_E4M3`), recording the exact `h2_protection`
        metadata schema consumed by `include/optc/mxfp4_format.hpp`.
  - Per-tensor 256-byte alignment and FNV-1a-64 integrity checksums (`JANEv001`).

Pure Python + NumPy (zero PyTorch dependency).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import tempfile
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
FMT_FP8_E4M3 = 9
FMT_FP16 = 11
FMT_MXFP4_UE8M0_G32 = 12

HDR_FMT = "<8sIIQQQQQ"
ENT_FMT = "<128sBBH4IQQQ"
HDR_SIZE = struct.calcsize(HDR_FMT)
ENT_SIZE = struct.calcsize(ENT_FMT)

MXFP4_BLOCK_SIZE = 32
UE8M0_BIAS = 127
UE8M0_ONE = 0x7F
UE8M0_MAX_FP32_SAFE = 0xFC  # 2^+125: 6.0 * 2^125 < FLT_MAX (100% finite FP32 deq)
UE8M0_MAX_FINITE = 0xFE
UE8M0_NAN = 0xFF

_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

_MAX_ST_HEADER_BYTES = 256 * 1024 * 1024
_ST_DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}

_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*?layers\.(?P<layer>\d+)\.(?:ffn|mlp|block_sparse_moe)\.)"
    r"experts\.(?P<exp>\d+)\.(?P<proj>[A-Za-z0-9_]+)\.weight$"
)
_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)\.")
FNV1A_MAX_BYTES = 2_000_000  # Match pack_optc.py: avoid O(N) pure-Python byte loop on >2 MB tensors

_ALWAYS_KEEP_HIGH_PREC_TOKENS = (
    "norm", "conv1d", "a_log", "dt_bias", "connection",
    "wide_residual", "router_bias", "indexer_", "beta_proj", "decay_proj",
)


def align_up(v: int, a: int = ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def fnv1a_64(data: bytes | memoryview) -> int:
    h = 14695981039346656037
    mask = 0xFFFFFFFFFFFFFFFF
    for b in data:
        h ^= b
        h = (h * 1099511628211) & mask
    return h


# ============================================================================
# Bit-Exact NumPy BF16 / FP8-E4M3 / MXFP4 (`E2M1` g32 `UE8M0`) Codecs
# ============================================================================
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
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


def _f32_to_fp8_e4m3fn_numpy(x: np.ndarray) -> np.ndarray:
    xf = np.clip(np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=448.0, neginf=-448.0), -448.0, 448.0)
    u = xf.view(np.uint32)
    sign = ((u >> 24) & 0x80).astype(np.uint8)
    abs_u = u & 0x7FFFFFFF
    ax = abs_u.view(np.float32)

    mant = abs_u & 0x7FFFFF
    round_bias = np.uint32(0x7FFFF) + ((mant >> 20) & np.uint32(1))
    rounded = abs_u + round_bias
    e_norm = ((rounded >> 23) & np.uint32(0xFF)).astype(np.int32) - 120
    m_norm = (rounded >> 20) & np.uint32(0x7)
    mag_norm = np.minimum(((e_norm << 3) | m_norm.astype(np.int32)), 0x7E).astype(np.uint8)
    mag_sub = np.rint(ax * np.float32(512.0)).astype(np.uint8)
    mag = np.where(ax < np.float32(1.0 / 64.0), mag_sub, mag_norm)
    return (sign | mag).astype(np.uint8)


def pack_fp8_e4m3_row_numpy(w_f32: np.ndarray) -> tuple[bytes, bytes]:
    wf = np.ascontiguousarray(w_f32, dtype=np.float32)
    assert wf.ndim == 2, f"FP8-E4M3 per-row requires 2D [N, K], got {wf.shape}"
    wf_clean = np.nan_to_num(wf, nan=0.0, posinf=448.0, neginf=-448.0)
    sc = np.maximum(np.abs(wf_clean).max(axis=-1) / np.float32(448.0), np.float32(1e-12)).astype(np.float32)
    q8 = _f32_to_fp8_e4m3fn_numpy(wf_clean / sc[:, None])
    return np.ascontiguousarray(q8).tobytes(), np.ascontiguousarray(sc).tobytes()


def ue8m0_to_f32_numpy(scales_u8: np.ndarray) -> np.ndarray:
    """Exact UE8M0 -> FP32 across all 256 byte values (`0x00` = 2^-127, `0x01..0xFE` = 2^(e-127), `0xFF` = NaN)."""
    e = np.asarray(scales_u8, dtype=np.uint8)
    u32 = np.where(
        e == UE8M0_NAN,
        np.uint32(0x7FC00000),
        np.where(e == 0, np.uint32(0x00400000), e.astype(np.uint32) << np.uint32(23)),
    )
    return u32.view(np.float32)


def e2m1_encode_rne_numpy(x: np.ndarray) -> np.ndarray:
    """IEEE round-to-nearest-even FP32 -> E2M1 nibbles (bit-exact with C++ `e2m1_encode_rne` & sm_120a HW)."""
    xf = np.asarray(x, dtype=np.float32)
    is_nan = np.isnan(xf)
    sign = np.where(is_nan, np.uint8(0), np.signbit(xf).astype(np.uint8) * np.uint8(8))
    av = np.where(is_nan, np.float32(0.0), np.abs(xf))
    mag = np.where(
        av <= 0.25, 0,
        np.where(av < 0.75, 1,
        np.where(av <= 1.25, 2,
        np.where(av < 1.75, 3,
        np.where(av <= 2.50, 4,
        np.where(av < 3.50, 5,
        np.where(av <= 5.00, 6, 7)))))),
    ).astype(np.uint8)
    return (sign | mag).astype(np.uint8)


def quantize_mxfp4_ue8m0_numpy(
    w_f32: np.ndarray,
    scale_mode: str = "ceil_div6",
) -> tuple[np.ndarray, np.ndarray]:
    """Quantizes 2D `[Out, In]` or 3D `[E, Out, In]` FP32 array to native MXFP4 (`E2M1` g32 `UE8M0`).

    Bit-exact with `include/optc/mxfp4_format.hpp::quantize_mxfp4_block32`.
    Returns:
      - `q4_u8`:     `[..., In // 2]` uint8 packed E2M1 nibbles
      - `scales_u8`: `[..., In // 32]` uint8 UE8M0 scales (strictly in `[0x00, 0xFE]`, ZERO `0xFF`)
    """
    wf = np.asarray(w_f32, dtype=np.float32)
    if wf.ndim not in (2, 3):
        raise ValueError(f"MXFP4 quantizer expects 2D or 3D array, got shape {wf.shape}")
    in_dim = wf.shape[-1]
    if in_dim <= 0 or (in_dim % MXFP4_BLOCK_SIZE) != 0:
        raise ValueError(f"MXFP4 requires last dim % 32 == 0, got {wf.shape}")

    lead_shape = wf.shape[:-1]
    n_blocks = in_dim // MXFP4_BLOCK_SIZE
    blk = wf.reshape(*lead_shape, n_blocks, MXFP4_BLOCK_SIZE)

    is_nan = np.isnan(blk)
    is_inf = np.isinf(blk)
    has_inf = is_inf.any(axis=-1)
    finite_abs = np.where(is_nan | is_inf, np.float32(0.0), np.abs(blk))
    amax = finite_abs.max(axis=-1)  # [*lead_shape, n_blocks]

    is_zero_blk = (~has_inf) & (amax == 0.0)
    safe_amax = np.where(amax > 0.0, amax.astype(np.float64), 1.0)

    if scale_mode == "ocp_floor":
        biased = np.floor(np.log2(safe_amax)).astype(np.int32) - 2 + UE8M0_BIAS
    elif scale_mode == "ceil_div6":
        biased = np.ceil(np.log2(safe_amax / 6.0)).astype(np.int32) + UE8M0_BIAS
    else:
        raise ValueError(f"Unknown MXFP4 scale_mode: {scale_mode!r}")

    biased = np.clip(biased, 0, UE8M0_MAX_FINITE)
    scales_u8 = np.where(has_inf, UE8M0_MAX_FP32_SAFE, np.where(is_zero_blk, UE8M0_ONE, biased)).astype(np.uint8)

    # Exact power-of-two inverse scale in FP64 (matches C++ `std::ldexp(1.0, 127 - sc_u8)`)
    inv_sc = np.ldexp(np.ones(scales_u8.shape, dtype=np.float64), UE8M0_BIAS - scales_u8.astype(np.int32))
    scaled = (blk.astype(np.float64) * inv_sc[..., None]).astype(np.float32)
    scaled = np.where(
        is_nan,
        np.float32(0.0),
        np.where(is_inf, np.where(np.signbit(blk), np.float32(-6.0), np.float32(6.0)), scaled),
    )
    scaled = np.where(is_zero_blk[..., None], np.float32(0.0), scaled)

    nib = e2m1_encode_rne_numpy(scaled)
    nib = np.where(is_zero_blk[..., None], np.uint8(0), nib)
    q4_u8 = (nib[..., 0::2] | (nib[..., 1::2] << np.uint8(4))).reshape(*lead_shape, in_dim // 2).astype(np.uint8)
    return np.ascontiguousarray(q4_u8), np.ascontiguousarray(scales_u8)


def dequantize_mxfp4_ue8m0_numpy(q4_u8: np.ndarray, scales_u8: np.ndarray) -> np.ndarray:
    """Dequantizes native MXFP4 (`q4_u8 [..., K//2]`, `scales_u8 [..., K//32]`) to FP32 `[..., K]`."""
    q4 = np.asarray(q4_u8, dtype=np.uint8)
    sc = np.asarray(scales_u8, dtype=np.uint8)
    lead_shape = q4.shape[:-1]
    in_dim = q4.shape[-1] * 2
    n_blocks = in_dim // MXFP4_BLOCK_SIZE
    assert sc.shape == (*lead_shape, n_blocks), f"Scale shape {sc.shape} != expected {(*lead_shape, n_blocks)}"

    lo = q4 & np.uint8(0x0F)
    hi = (q4 >> np.uint8(4)) & np.uint8(0x0F)
    nib = np.empty((*lead_shape, in_dim), dtype=np.uint8)
    nib[..., 0::2] = lo
    nib[..., 1::2] = hi

    vals = _E2M1_LUT[nib].reshape(*lead_shape, n_blocks, MXFP4_BLOCK_SIZE).astype(np.float64)
    sc_f64 = np.where(
        sc == UE8M0_NAN,
        np.nan,
        np.ldexp(np.ones(sc.shape, dtype=np.float64), sc.astype(np.int32) - UE8M0_BIAS),
    )
    out = (vals * sc_f64[..., None]).reshape(*lead_shape, in_dim).astype(np.float32)
    return out


# ============================================================================
# H2 Sensitivity-Layer Protection Policy (matches `include/optc/mxfp4_format.hpp`)
# ============================================================================
class H2ProtectionPolicy:
    def __init__(
        self,
        *,
        enabled: bool = False,
        total_layers: int = 0,
        first_k_layers: int = 2,
        last_k_layers: int = 2,
        explicit_layers: list[int] | None = None,
        fallback_dtype: str = "bf16",
        protect_embed: bool = True,
        protect_lm_head: bool = True,
        protect_router: bool = True,
        protect_shared_expert: bool = False,
        protect_attention_in_h2: bool = True,
        protect_dense_ffn_in_h2: bool = True,
        protect_moe_experts_in_h2: bool = False,
    ) -> None:
        self.enabled = bool(enabled)
        self.total_layers = int(total_layers)
        self.first_k_layers = max(0, min(int(first_k_layers), self.total_layers)) if self.enabled else 0
        self.last_k_layers = max(0, min(int(last_k_layers), self.total_layers)) if self.enabled else 0
        self.fallback_dtype = fallback_dtype.lower().strip()
        if self.fallback_dtype not in ("bf16", "fp8_e4m3"):
            raise ValueError(f"Unsupported --h2-dtype {fallback_dtype!r} (expected bf16 or fp8_e4m3)")
        self.protect_embed = bool(protect_embed)
        self.protect_lm_head = bool(protect_lm_head)
        self.protect_router = bool(protect_router)
        self.protect_shared_expert = bool(protect_shared_expert)
        self.protect_attention_in_h2 = bool(protect_attention_in_h2)
        self.protect_dense_ffn_in_h2 = bool(protect_dense_ffn_in_h2)
        self.protect_moe_experts_in_h2 = bool(protect_moe_experts_in_h2)

        self.protected_layers: set[int] = set()
        if self.enabled:
            for i in range(self.first_k_layers):
                self.protected_layers.add(i)
            for i in range(self.last_k_layers):
                self.protected_layers.add(self.total_layers - 1 - i)
            if explicit_layers:
                for li in explicit_layers:
                    if 0 <= li < 128:
                        self.protected_layers.add(int(li))

    def layer_masks(self) -> tuple[int, int]:
        lo = 0
        hi = 0
        if self.enabled:
            for li in self.protected_layers:
                if 0 <= li < 64:
                    lo |= 1 << li
                elif 64 <= li < 128:
                    hi |= 1 << (li - 64)
        return lo, hi

    def must_keep_unquantized(self, name: str) -> bool:
        """Return True for structural/sensitive tensors that MUST NEVER be quantized (neither MXFP4 nor FP8)."""
        low = name.lower()
        for tok in _ALWAYS_KEEP_HIGH_PREC_TOKENS:
            if tok in low:
                return True
        if "embed_tokens" in low or "tok_embeddings" in low:
            return self.protect_embed
        if (
            "ffn.gate.weight" in low
            or "mlp.gate.weight" in low
            or "router.weight" in low
            or "block_sparse_moe.gate" in low
        ):
            return self.protect_router
        return False

    def should_protect_tensor(self, name: str, explicit_layer: int | None = None) -> bool:
        if self.must_keep_unquantized(name):
            return True
        low = name.lower()
        if "lm_head" in low or low == "output.weight":
            return self.protect_lm_head if self.enabled else False

        if not self.enabled:
            return False

        if self.protect_shared_expert and ("shared_expert" in low or "shared_w" in low):
            return True

        layer_idx = explicit_layer
        if layer_idx is None:
            m = _LAYER_IDX_RE.search(low)
            layer_idx = int(m.group(1)) if m else -1
        if layer_idx < 0 or layer_idx not in self.protected_layers:
            return False

        if "experts_w" in low or ".experts." in low:
            return self.protect_moe_experts_in_h2
        if any(t in low for t in ("attn", "mixer.", "q_proj", "k_proj", "v_proj", "o_proj", "o_gate_proj")):
            return self.protect_attention_in_h2
        return self.protect_dense_ffn_in_h2

    def to_metadata_dict(self) -> dict[str, Any]:
        lo, hi = self.layer_masks()
        return {
            "enabled": self.enabled,
            "first_k_layers": self.first_k_layers,
            "last_k_layers": self.last_k_layers,
            "total_layers": self.total_layers,
            "layer_mask_lo": lo,
            "layer_mask_hi": hi,
            "protected_layers": sorted(self.protected_layers),
            "protect_embed": self.protect_embed,
            "protect_lm_head": self.protect_lm_head,
            "protect_router": self.protect_router,
            "protect_shared_expert": self.protect_shared_expert,
            "protect_attention_in_h2": self.protect_attention_in_h2,
            "protect_dense_ffn_in_h2": self.protect_dense_ffn_in_h2,
            "protect_moe_experts_in_h2": self.protect_moe_experts_in_h2,
            "fallback_dtype": self.fallback_dtype,
        }


# ============================================================================
# Safe Multi-Shard Safetensors Reader & `JANEv001` Container Writer / Verifier
# ============================================================================
class SafetensorsIndex:
    def __init__(self, ckpt_dir: Path) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self._entries: dict[str, tuple[Path, str, list[int], int, int]] = {}
        self._load_index()

    def _load_index(self) -> None:
        base = self.ckpt_dir.resolve()
        shard_files: list[Path] = []
        if self.ckpt_dir.is_file() and self.ckpt_dir.suffix == ".safetensors":
            shard_files = [self.ckpt_dir.resolve()]
        else:
            for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
                idx_path = self.ckpt_dir / idx_name
                if idx_path.is_file():
                    idx_resolved = idx_path.resolve()
                    if not idx_resolved.is_relative_to(base):
                        raise ValueError(f"Index symlink traversal detected: {idx_name!r}")
                    wm = json.loads(idx_resolved.read_text(encoding="utf-8")).get("weight_map", {})
                    if not isinstance(wm, dict) or not wm:
                        raise ValueError(f"Invalid or empty weight_map in {idx_name}")
                    seen: set[Path] = set()
                    for fname in wm.values():
                        if not isinstance(fname, str) or not fname.strip():
                            raise ValueError(f"Invalid shard filename in {idx_name}: {fname!r}")
                        p_rel = Path(fname)
                        if p_rel.is_absolute() or ".." in p_rel.parts:
                            raise ValueError(f"Unsafe shard path in {idx_name}: {fname!r}")
                        sp = (base / p_rel).resolve()
                        if not sp.is_relative_to(base):
                            raise ValueError(f"Path traversal detected in {idx_name}: {fname!r}")
                        if not sp.is_file():
                            raise FileNotFoundError(f"Missing safetensors shard referenced by {idx_name}: {fname!r}")
                        if sp not in seen:
                            seen.add(sp)
                            shard_files.append(sp)
                    break
            if not shard_files:
                for cand in sorted(self.ckpt_dir.glob("*.safetensors")):
                    sp = cand.resolve()
                    if not sp.is_relative_to(base):
                        raise ValueError(f"Symlink traversal detected: {cand.name!r}")
                    if sp.is_file():
                        shard_files.append(sp)
        if not shard_files:
            raise FileNotFoundError(f"No .safetensors files found in {self.ckpt_dir}")

        for sp in shard_files:
            fsize = sp.stat().st_size
            with sp.open("rb") as f:
                hlen_raw = f.read(8)
                if len(hlen_raw) != 8:
                    raise ValueError(f"Truncated safetensors header in {sp}")
                hlen = struct.unpack("<Q", hlen_raw)[0]
                if hlen == 0 or hlen > _MAX_ST_HEADER_BYTES or 8 + hlen > fsize:
                    raise ValueError(f"Invalid safetensors header length {hlen} in {sp}")
                hdr = json.loads(f.read(hlen).decode("utf-8"))
                data_base = 8 + hlen
                for k, info in hdr.items():
                    if k == "__metadata__" or not isinstance(info, dict):
                        continue
                    off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                    if off0 < 0 or off1 < off0 or data_base + off1 > fsize:
                        raise ValueError(f"Tensor '{k}' offsets out of bounds in {sp}")
                    shp = [int(d) for d in info["shape"]]
                    dt = str(info["dtype"])
                    nbytes = off1 - off0
                    dtb = _ST_DTYPE_BYTES.get(dt.upper())
                    if dtb is not None:
                        elems = 1
                        for d in shp:
                            elems *= d
                        if nbytes != elems * dtb:
                            raise ValueError(f"Tensor '{k}' byte count mismatch in {sp}")
                    self._entries[k] = (sp, dt, shp, data_base + off0, nbytes)

    def keys(self) -> list[str]:
        return list(self._entries.keys())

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


class JaneMxfp4Writer:
    """Writes canonical `JANEv001` 256-byte-aligned containers with per-tensor FNV-1a-64 checksums."""

    def __init__(self) -> None:
        self._items: list[tuple[str, int, list[int], bytes, int]] = []
        self._names: set[str] = set()

    def add(self, name: str, fmt: int, shape: list[int], raw: bytes) -> None:
        if len(name.encode("utf-8")) >= 128:
            raise ValueError(f"Tensor name too long (>=128 B): {name!r}")
        if not (1 <= len(shape) <= 4):
            raise ValueError(f"Invalid tensor ndim {len(shape)} for {name!r}")
        if name in self._names:
            raise ValueError(f"Duplicate tensor name: {name!r}")
        self._names.add(name)
        chk = fnv1a_64(raw) if len(raw) <= FNV1A_MAX_BYTES else 0
        self._items.append((name, int(fmt), [int(d) for d in shape], raw, chk))

    def write(self, out_path: Path, metadata: dict[str, Any]) -> dict[str, Any]:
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

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            f.write(struct.pack(
                HDR_FMT, JANE_MAGIC, 1, len(self._items),
                dir_off, data_off, meta_off, len(meta_bytes), total_bytes,
            ))
            f.write(b"\x00" * (meta_off - f.tell()))
            f.write(meta_bytes)
            f.write(b"\x00" * (dir_off - f.tell()))
            for (name, fmt, shape, raw, chk), off in zip(self._items, offsets):
                name_b = name.encode("utf-8").ljust(128, b"\x00")
                s4 = (shape + [0, 0, 0, 0])[:4]
                f.write(struct.pack(ENT_FMT, name_b, fmt, len(shape), 0, s4[0], s4[1], s4[2], s4[3], off, len(raw), chk))
            for (_, _, _, raw, _), off in zip(self._items, offsets):
                pad = off - f.tell()
                if pad > 0:
                    f.write(b"\x00" * pad)
                f.write(raw)
            tail = total_bytes - f.tell()
            if tail > 0:
                f.write(b"\x00" * tail)
        return {
            "path": str(out_path),
            "tensor_count": len(self._items),
            "total_bytes": total_bytes,
        }


def verify_mxfp4_jane(path: Path, verify_checksums: bool = True) -> dict[str, Any]:
    """Verifies a `.jane` MXFP4 container: magic, alignment, FNV-1a-64 checksums, 0 NaN UE8M0 scales."""
    path = Path(path)
    fsize = path.stat().st_size
    if fsize < HDR_SIZE:
        raise ValueError(f"Truncated .jane file: {path}")

    with path.open("rb") as f:
        magic, ver, tcount, dir_off, data_off, meta_off, meta_bytes, total_bytes = struct.unpack(
            HDR_FMT, f.read(HDR_SIZE)
        )
        if magic not in VALID_MAGICS or ver != 1:
            raise ValueError(f"Invalid .jane magic/version: {magic!r} v{ver}")
        if total_bytes != fsize:
            raise ValueError(f"Header total_file_bytes={total_bytes} != actual {fsize}")
        if meta_off < HDR_SIZE or (meta_off % ALIGN) != 0 or meta_off + meta_bytes > fsize:
            raise ValueError(f"Invalid metadata region: meta_off={meta_off}, meta_bytes={meta_bytes}, fsize={fsize}")
        if dir_off < HDR_SIZE or (dir_off % ALIGN) != 0 or dir_off + tcount * ENT_SIZE > fsize:
            raise ValueError(f"Invalid directory region: dir_off={dir_off}, tcount={tcount}, fsize={fsize}")
        if data_off < HDR_SIZE or (data_off % ALIGN) != 0 or data_off > fsize:
            raise ValueError(f"Invalid data_off={data_off} for fsize={fsize}")
        f.seek(meta_off)
        meta = json.loads(f.read(meta_bytes).decode("utf-8"))

        f.seek(dir_off)
        entries: dict[str, dict[str, Any]] = {}
        n_mxfp4_q4 = 0
        n_mxfp4_sc = 0
        n_nan_scales = 0
        for _ in range(tcount):
            name_b, fmt, ndim, _res, s0, s1, s2, s3, off, nbytes, chk = struct.unpack(ENT_FMT, f.read(ENT_SIZE))
            if not (1 <= ndim <= 4):
                raise ValueError(f"Invalid tensor ndim {ndim}")
            if (off % ALIGN) != 0:
                raise ValueError(f"Unaligned tensor offset {off}")
            if off < data_off or off + nbytes > fsize:
                raise ValueError(f"Tensor payload out of bounds: off={off} (data_off={data_off}), nbytes={nbytes}, fsize={fsize}")
            tname = name_b.split(b"\x00", 1)[0].decode("utf-8")
            shape = [s0, s1, s2, s3][:ndim]
            entries[tname] = {"fmt": fmt, "shape": shape, "offset": off, "nbytes": nbytes, "fnv1a_64": chk}

        for tname, info in entries.items():
            f.seek(info["offset"])
            raw = f.read(info["nbytes"])
            if verify_checksums and info["fnv1a_64"] != 0:
                got_chk = fnv1a_64(raw)
                if got_chk != info["fnv1a_64"]:
                    raise ValueError(f"FNV-1a-64 mismatch for '{tname}': got {got_chk:#x} != {info['fnv1a_64']:#x}")
            if info["fmt"] == FMT_MXFP4_UE8M0_G32:
                if tname.endswith(".q4"):
                    n_mxfp4_q4 += 1
                elif tname.endswith(".scales"):
                    n_mxfp4_sc += 1
                    sc_arr = np.frombuffer(raw, dtype=np.uint8)
                    n_nan_scales += int(np.count_nonzero(sc_arr == UE8M0_NAN))

    if n_mxfp4_q4 != n_mxfp4_sc:
        raise ValueError(f"Mismatched MXFP4 pairs: {n_mxfp4_q4} .q4 vs {n_mxfp4_sc} .scales")
    if n_nan_scales > 0:
        raise ValueError(f"Found {n_nan_scales} forbidden 0xFF NaN UE8M0 scales in {path}")
    return {
        "path": str(path),
        "tensor_count": tcount,
        "total_bytes": fsize,
        "mxfp4_pairs": n_mxfp4_q4,
        "nan_scales": n_nan_scales,
        "metadata": meta,
        "entries": entries,
    }


# ============================================================================
# High-Level HF Safetensors -> MXFP4 `.jane` Packer
# ============================================================================
def _normalize_key(key: str) -> str:
    for pfx in ("model.language_model.", "model."):
        if key.startswith(pfx):
            return key[len(pfx):]
    return key


def _infer_model_info(ckpt_dir: Path, st_keys: list[str]) -> dict[str, Any]:
    cfg_path = ckpt_dir / "config.json" if ckpt_dir.is_dir() else ckpt_dir.parent / "config.json"
    cfg: dict[str, Any] = {}
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)

    max_layer = -1
    for k in st_keys:
        m = _LAYER_IDX_RE.search(k)
        if m:
            max_layer = max(max_layer, int(m.group(1)))

    n_layers = int(tc.get("num_hidden_layers", max_layer + 1 if max_layer >= 0 else 0))
    hidden_size = int(tc.get("hidden_size", 0))
    n_experts = int(tc.get("moe_num_experts", tc.get("num_local_experts", tc.get("num_experts", 0))))
    moe_inter = int(tc.get("moe_expert_hidden_dim", tc.get("moe_intermediate_size", tc.get("intermediate_size", 0))))
    moe_latent = int(tc.get("moe_expert_latent_dim", 0))
    arch_raw = ""
    if tc.get("hybrid_layer_pattern") or moe_latent > 0:
        arch_raw = "nemochonk_latent_moe"
    elif isinstance(cfg.get("architectures"), list) and cfg["architectures"]:
        arch_raw = str(cfg["architectures"][0]).lower()
    else:
        arch_raw = str(tc.get("model_type", "generic_mxfp4"))

    return {
        "model_name": str(cfg.get("_name_or_path", ckpt_dir.name)),
        "arch_family": arch_raw,
        "n_layers": n_layers,
        "hidden_size": hidden_size,
        "n_experts": n_experts,
        "moe_intermediate": moe_inter,
        "moe_latent_dim": moe_latent,
    }


def pack_mxfp4_jane(
    input_path: Path,
    out_path: Path,
    *,
    scale_mode: str = "ceil_div6",
    h2_protect: bool = False,
    h2_first_layers: int = 2,
    h2_last_layers: int = 2,
    h2_layers: list[int] | None = None,
    h2_dtype: str = "bf16",
    h2_protect_lm_head: bool = True,
    h2_protect_shared: bool = False,
    h2_protect_attn: bool = True,
    h2_protect_moe_experts: bool = False,
    verify: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    idx = SafetensorsIndex(input_path)
    raw_keys = sorted(idx.keys())
    info = _infer_model_info(input_path, raw_keys)

    policy = H2ProtectionPolicy(
        enabled=h2_protect,
        total_layers=info["n_layers"],
        first_k_layers=h2_first_layers,
        last_k_layers=h2_last_layers,
        explicit_layers=h2_layers,
        fallback_dtype=h2_dtype,
        protect_embed=True,
        protect_lm_head=h2_protect_lm_head,
        protect_router=True,
        protect_shared_expert=h2_protect_shared,
        protect_attention_in_h2=h2_protect_attn,
        protect_dense_ffn_in_h2=True,
        protect_moe_experts_in_h2=h2_protect_moe_experts,
    )

    # Group per-expert weights into contiguous 3D MoE banks
    expert_groups: dict[tuple[str, int, str], dict[int, str]] = {}
    non_expert_keys: list[str] = []
    for k in raw_keys:
        if k.startswith(("vision_tower.", "model.vision_tower.", "multi_modal_projector.", "model.multi_modal_projector.")):
            continue
        nk = _normalize_key(k)
        m = _EXPERT_KEY_RE.match(nk)
        if m:
            grp_key = (m.group("prefix"), int(m.group("layer")), m.group("proj"))
            expert_groups.setdefault(grp_key, {})[int(m.group("exp"))] = k
        else:
            non_expert_keys.append(k)

    writer = JaneMxfp4Writer()
    total_mxfp4 = 0
    total_protected = 0

    def emit_protected(base_name: str, w_f32: np.ndarray, orig_dt: str) -> None:
        nonlocal total_protected
        total_protected += 1
        if w_f32.ndim == 2 and policy.fallback_dtype == "fp8_e4m3" and not policy.must_keep_unquantized(base_name):
            q8_b, sc_b = pack_fp8_e4m3_row_numpy(w_f32)
            stem = base_name[:-7] if base_name.endswith(".weight") else base_name
            writer.add(f"{stem}.fp8", FMT_FP8_E4M3, list(w_f32.shape), q8_b)
            writer.add(f"{stem}.scale", FMT_FP32, [w_f32.shape[0]], sc_b)
        elif w_f32.ndim == 1 or orig_dt.upper() == "F32":
            writer.add(base_name, FMT_FP32, list(w_f32.shape), np.ascontiguousarray(w_f32, dtype=np.float32).tobytes())
        else:
            writer.add(base_name, FMT_BF16, list(w_f32.shape), f32_to_bf16_bytes(w_f32))

    # 1. Pack non-expert tensors (dense projections, norms, embeddings, routers, stacked 3D experts)
    for k in non_expert_keys:
        nk = _normalize_key(k)
        dt, shp = idx.meta(k)
        w_f32 = idx.read_f32(k)
        can_mxfp4 = (w_f32.ndim in (2, 3)) and (w_f32.shape[-1] >= MXFP4_BLOCK_SIZE) and ((w_f32.shape[-1] % MXFP4_BLOCK_SIZE) == 0)
        if can_mxfp4 and not policy.should_protect_tensor(nk):
            q4, sc = quantize_mxfp4_ue8m0_numpy(w_f32, scale_mode=scale_mode)
            stem = nk[:-7] if nk.endswith(".weight") else nk
            writer.add(f"{stem}.q4", FMT_MXFP4_UE8M0_G32, list(q4.shape), q4.tobytes())
            writer.add(f"{stem}.scales", FMT_MXFP4_UE8M0_G32, list(sc.shape), sc.tobytes())
            total_mxfp4 += 1
        else:
            emit_protected(nk, w_f32, dt)

    # 2. Stack and pack per-expert MoE banks
    for (prefix, layer_idx, proj), exp_map in sorted(expert_groups.items()):
        e_indices = sorted(exp_map.keys())
        n_exp = len(e_indices)
        if e_indices != list(range(n_exp)):
            raise ValueError(f"Non-contiguous expert indices for {prefix}experts.*.{proj}: {e_indices[:8]}...")
        bank_name = f"{prefix}experts_{proj}"
        first_w = idx.read_f32(exp_map[0])
        stacked = np.empty((n_exp, *first_w.shape), dtype=np.float32)
        stacked[0] = first_w
        for e in range(1, n_exp):
            stacked[e] = idx.read_f32(exp_map[e])

        can_mxfp4 = (stacked.ndim == 3) and ((stacked.shape[-1] % MXFP4_BLOCK_SIZE) == 0)
        if can_mxfp4 and not policy.should_protect_tensor(f"{bank_name}.weight", explicit_layer=layer_idx):
            q4, sc = quantize_mxfp4_ue8m0_numpy(stacked, scale_mode=scale_mode)
            writer.add(f"{bank_name}.q4", FMT_MXFP4_UE8M0_G32, list(q4.shape), q4.tobytes())
            writer.add(f"{bank_name}.scales", FMT_MXFP4_UE8M0_G32, list(sc.shape), sc.tobytes())
            total_mxfp4 += 1
        else:
            writer.add(f"{bank_name}.weight", FMT_BF16, list(stacked.shape), f32_to_bf16_bytes(stacked))
            total_protected += 1

    meta: dict[str, Any] = {
        "schema_version": 2,
        "format": "mxfp4_ue8m0_g32",
        "quant_format_id": FMT_MXFP4_UE8M0_G32,
        "block_size": MXFP4_BLOCK_SIZE,
        "scale_mode": scale_mode,
        "model_name": info["model_name"],
        "arch_family": info["arch_family"],
        "n_layers": info["n_layers"],
        "hidden_size": info["hidden_size"],
        "n_experts": info["n_experts"],
        "moe_intermediate": info["moe_intermediate"],
        "moe_latent_dim": info["moe_latent_dim"],
        "total_mxfp4_tensors": total_mxfp4,
        "total_protected_tensors": total_protected,
        "h2_protection": policy.to_metadata_dict(),
    }

    res = writer.write(out_path, meta)
    if verify:
        vres = verify_mxfp4_jane(out_path, verify_checksums=True)
        res["verified"] = True
        res["mxfp4_pairs"] = vres["mxfp4_pairs"]
        res["nan_scales"] = vres["nan_scales"]
    res["elapsed_s"] = round(time.perf_counter() - t0, 4)
    res["total_mxfp4_tensors"] = total_mxfp4
    res["total_protected_tensors"] = total_protected
    return res


# ============================================================================
# Self-Test (100% Pure-CPU, Synthetic Safetensors -> `.jane` Round-Trip)
# ============================================================================
def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr: dict[str, Any] = {}
    offset = 0
    payloads: list[bytes] = []
    for k, (dt, shp, raw) in tensors.items():
        hdr[k] = {"dtype": dt, "shape": shp, "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        payloads.append(raw)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for p in payloads:
            f.write(p)


def run_self_test() -> None:
    # 1. Bit-exact E2M1 RNE midpoints, negative zero, NaN, Inf
    test_vals = np.array(
        [0.0, -0.0, 0.25, 0.2501, 0.75, 1.25, 1.75, 2.50, 3.50, 5.00, 5.01, -0.75, -1.75, -6.5, np.inf, -np.inf, np.nan],
        dtype=np.float32,
    )
    expected_nibs = np.array([0, 8, 0, 1, 2, 2, 4, 4, 6, 6, 7, 10, 12, 15, 7, 15, 0], dtype=np.uint8)
    got_nibs = e2m1_encode_rne_numpy(test_vals)
    assert np.array_equal(got_nibs, expected_nibs), f"E2M1 RNE mismatch: got {got_nibs} != {expected_nibs}"

    # 2. All 256 UE8M0 values
    all_e = np.arange(256, dtype=np.uint8)
    decoded_e = ue8m0_to_f32_numpy(all_e)
    assert decoded_e[0] == np.float32(math.ldexp(1.0, -127)), f"UE8M0 0x00 mismatch: {decoded_e[0]}"
    assert decoded_e[127] == np.float32(1.0)
    assert decoded_e[254] == np.float32(math.ldexp(1.0, 127))
    assert np.isnan(decoded_e[255]), "UE8M0 0xFF must decode to NaN"

    # 3. Block-32 exactness + edge cases (all-zero, NaN/Inf sanitization, extreme scales)
    rng = np.random.default_rng(12345)
    w_rand = rng.standard_normal((16, 128)).astype(np.float32) * 0.5
    for mode in ("ceil_div6", "ocp_floor"):
        q4, sc = quantize_mxfp4_ue8m0_numpy(w_rand, scale_mode=mode)
        assert q4.shape == (16, 64) and sc.shape == (16, 4)
        assert not np.any(sc == UE8M0_NAN), f"Forbidden 0xFF scale in {mode}"
        w_deq = dequantize_mxfp4_ue8m0_numpy(q4, sc)
        rel_l2 = float(np.linalg.norm(w_deq - w_rand) / np.linalg.norm(w_rand))
        cos = float(np.dot(w_deq.ravel(), w_rand.ravel()) / (np.linalg.norm(w_deq) * np.linalg.norm(w_rand)))
        assert rel_l2 < 0.25 and cos > 0.96, f"{mode} quality failed: rel_l2={rel_l2:.4f}, cos={cos:.4f}"

    edge_blk = np.zeros((3, 32), dtype=np.float32)
    edge_blk[1, 0] = np.nan
    edge_blk[1, 1] = np.inf
    edge_blk[1, 2] = -np.inf
    edge_blk[1, 3] = 1.5
    edge_blk[2, :] = np.float32(math.ldexp(3.0, -80))
    q4_e, sc_e = quantize_mxfp4_ue8m0_numpy(edge_blk)
    assert sc_e[0, 0] == UE8M0_ONE and np.all(q4_e[0] == 0), "Zero block must emit scale 0x7F and zero nibbles"
    assert not np.any(sc_e == UE8M0_NAN), "Edge blocks must never emit 0xFF scale"
    deq_e = dequantize_mxfp4_ue8m0_numpy(q4_e, sc_e)
    assert np.all(np.isfinite(deq_e)), "Sanitized edge blocks must dequantize to 100% finite values"
    assert np.allclose(deq_e[2], edge_blk[2], rtol=1e-6), "Exact representable 2^-80 block must be lossless"

    # 4. End-to-end synthetic mini Mistral-5-Nano-like sharded safetensors -> `.jane` (with & without --h2-protect)
    with tempfile.TemporaryDirectory() as td:
        ckpt_dir = Path(td) / "mini_nano"
        ckpt_dir.mkdir(parents=True)
        H, L, E, LAT, INTER, V = 128, 4, 8, 64, 128, 256
        cfg = {
            "architectures": ["Mistral5NanoForCausalLM"],
            "text_config": {
                "hidden_size": H,
                "num_hidden_layers": L,
                "vocab_size": V,
                "hybrid_layer_pattern": "M-M*EM-M",
                "moe_num_experts": E,
                "moe_expert_hidden_dim": INTER,
                "moe_expert_latent_dim": LAT,
                "intermediate_size": INTER,
            },
        }
        (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        shard0: dict[str, tuple[str, list[int], bytes]] = {}
        shard1: dict[str, tuple[str, list[int], bytes]] = {}
        wmap: dict[str, str] = {}

        def add_t(dst: dict, sname: str, k: str, arr: np.ndarray, dtype: str = "BF16") -> None:
            raw = f32_to_bf16_bytes(arr) if dtype == "BF16" else np.ascontiguousarray(arr, dtype=np.float32).tobytes()
            dst[k] = (dtype, list(arr.shape), raw)
            wmap[k] = sname

        add_t(shard0, "model-00001-of-00002.safetensors", "model.language_model.embed_tokens.weight", rng.standard_normal((V, H)).astype(np.float32))
        add_t(shard0, "model-00001-of-00002.safetensors", "model.language_model.tok_embeddings.weight", rng.standard_normal((V, H)).astype(np.float32))
        add_t(shard0, "model-00001-of-00002.safetensors", "model.language_model.final_norm.weight", np.ones((H,), dtype=np.float32), "F32")
        add_t(shard0, "model-00001-of-00002.safetensors", "model.language_model.lm_head.weight", rng.standard_normal((V, H)).astype(np.float32))
        add_t(shard0, "model-00001-of-00002.safetensors", "model.language_model.layers.0.mixer.beta_proj.weight", rng.standard_normal((32, H)).astype(np.float32))
        add_t(shard0, "model-00001-of-00002.safetensors", "model.language_model.layers.0.mixer.decay_proj.weight", rng.standard_normal((32, H)).astype(np.float32))
        add_t(shard0, "model-00001-of-00002.safetensors", "model.language_model.layers.0.indexer_k.weight", rng.standard_normal((32, H)).astype(np.float32))

        for l in range(L):
            dst = shard0 if l < 2 else shard1
            sn = "model-00001-of-00002.safetensors" if l < 2 else "model-00002-of-00002.safetensors"
            pfx = f"model.language_model.layers.{l}."
            add_t(dst, sn, pfx + "attention_norm.weight", np.ones((H,), dtype=np.float32), "F32")
            add_t(dst, sn, pfx + "mixer.q_proj.weight", rng.standard_normal((H, H)).astype(np.float32))
            add_t(dst, sn, pfx + "mixer.o_proj.weight", rng.standard_normal((H, H)).astype(np.float32))
            if l == 1:
                add_t(dst, sn, pfx + "ffn.gate.weight", rng.standard_normal((E, H)).astype(np.float32))
                for e in range(E):
                    add_t(dst, sn, pfx + f"ffn.experts.{e}.w1.weight", rng.standard_normal((INTER, LAT)).astype(np.float32))
                    add_t(dst, sn, pfx + f"ffn.experts.{e}.w2.weight", rng.standard_normal((LAT, INTER)).astype(np.float32))
            else:
                add_t(dst, sn, pfx + "ffn.w1.weight", rng.standard_normal((INTER, H)).astype(np.float32))
                add_t(dst, sn, pfx + "ffn.w2.weight", rng.standard_normal((H, INTER)).astype(np.float32))

        _write_safetensors(ckpt_dir / "model-00001-of-00002.safetensors", shard0)
        _write_safetensors(ckpt_dir / "model-00002-of-00002.safetensors", shard1)
        (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")

        # Mode A: Plain MXFP4 (no --h2-protect)
        out_plain = Path(td) / "mini_plain.jane"
        r_plain = pack_mxfp4_jane(ckpt_dir, out_plain, h2_protect=False, verify=True)
        v_plain = verify_mxfp4_jane(out_plain, verify_checksums=True)
        assert "lm_head.q4" in v_plain["entries"], "Without --h2-protect, lm_head should be MXFP4"
        assert "layers.1.ffn.experts_w1.q4" in v_plain["entries"], "Stacked MoE experts_w1.q4 missing"
        assert v_plain["entries"]["layers.1.ffn.experts_w1.q4"]["shape"] == [E, INTER, LAT // 2]
        assert v_plain["entries"]["layers.1.ffn.experts_w1.scales"]["shape"] == [E, INTER, LAT // 32]
        assert "layers.1.ffn.gate.weight" in v_plain["entries"], "MoE router must remain protected"

        # Mode B: H2-protected BF16 (protects L0 and L3 edge layers + lm_head, keeps L1/L2 MXFP4)
        out_h2 = Path(td) / "mini_h2_bf16.jane"
        r_h2 = pack_mxfp4_jane(
            ckpt_dir, out_h2, h2_protect=True, h2_first_layers=1, h2_last_layers=1, h2_dtype="bf16", verify=True
        )
        v_h2 = verify_mxfp4_jane(out_h2, verify_checksums=True)
        assert v_h2["metadata"]["h2_protection"]["enabled"] is True
        assert v_h2["metadata"]["h2_protection"]["protected_layers"] == [0, 3]
        assert "lm_head.weight" in v_h2["entries"] and v_h2["entries"]["lm_head.weight"]["fmt"] == FMT_BF16
        assert "layers.0.mixer.q_proj.weight" in v_h2["entries"], "L0 attention must be H2-protected"
        assert "layers.3.ffn.w1.weight" in v_h2["entries"], "L3 dense FFN must be H2-protected"
        assert "layers.2.mixer.q_proj.q4" in v_h2["entries"], "L2 attention must be MXFP4"
        assert "layers.1.ffn.experts_w1.q4" in v_h2["entries"], "L1 MoE experts must be MXFP4"

        # Mode C: H2-protected FP8-E4M3 fallback
        out_fp8 = Path(td) / "mini_h2_fp8.jane"
        pack_mxfp4_jane(
            ckpt_dir, out_fp8, h2_protect=True, h2_first_layers=1, h2_last_layers=1, h2_dtype="fp8_e4m3", verify=True
        )
        v_fp8 = verify_mxfp4_jane(out_fp8, verify_checksums=True)
        assert "layers.0.mixer.q_proj.fp8" in v_fp8["entries"]
        assert v_fp8["entries"]["layers.0.mixer.q_proj.fp8"]["fmt"] == FMT_FP8_E4M3
        assert "layers.0.mixer.q_proj.scale" in v_fp8["entries"]
        # Always-keep structural tensors MUST remain BF16 (never silently quantized to FP8!)
        for must_keep_key in (
            "tok_embeddings.weight",
            "layers.0.mixer.beta_proj.weight",
            "layers.0.mixer.decay_proj.weight",
            "layers.0.indexer_k.weight",
        ):
            assert must_keep_key in v_fp8["entries"], f"Expected {must_keep_key} to remain unquantized under fp8_e4m3"
            assert v_fp8["entries"][must_keep_key]["fmt"] == FMT_BF16, f"{must_keep_key} must stay BF16"

        # Layer prefix alignment check: h.0. matches L0, branch.0. does NOT match L0
        pol_align = H2ProtectionPolicy(enabled=True, total_layers=4, first_k_layers=1, last_k_layers=0)
        assert pol_align.should_protect_tensor("h.0.attn.weight") is True
        assert pol_align.should_protect_tensor("transformer.h.0.attn.weight") is True
        assert pol_align.should_protect_tensor("branch.0.attn.weight") is False

        # Fail-closed check: missing shard referenced by weight_map must raise FileNotFoundError
        bad_dir = Path(td) / "missing_shard_dir"
        bad_dir.mkdir()
        (bad_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": "missing-00001.safetensors"}}), encoding="utf-8"
        )
        try:
            SafetensorsIndex(bad_dir)
            raise AssertionError("Expected SafetensorsIndex to fail closed on missing shard")
        except FileNotFoundError:
            pass

        # Header bounds check: corrupted meta_off > fsize must fail verify_mxfp4_jane
        bad_jane = Path(td) / "bad_hdr.jane"
        raw_ok = bytearray(out_plain.read_bytes())
        hdr_vals = list(struct.unpack(HDR_FMT, raw_ok[:HDR_SIZE]))
        hdr_vals[5] = len(raw_ok) + 256  # meta_off > fsize
        raw_ok[:HDR_SIZE] = struct.pack(HDR_FMT, *hdr_vals)
        bad_jane.write_bytes(bytes(raw_ok))
        try:
            verify_mxfp4_jane(bad_jane, verify_checksums=False)
            raise AssertionError("Expected verify_mxfp4_jane to reject out-of-bounds meta_off")
        except ValueError:
            pass

        print(
            f"[PASS] pack_mxfp4_jane.py --self-test OK "
            f"(E2M1 RNE + 256 UE8M0 + block32 edges + plain={r_plain['mxfp4_pairs']} pairs, "
            f"h2_bf16={r_h2['mxfp4_pairs']} pairs / {r_h2['total_protected_tensors']} protected, "
            f"h2_fp8 verified, 0 NaN scales, 100% FNV-1a-64 verified)"
        )


def _parse_csv_ints(s: str | None) -> list[int]:
    if not s:
        return []
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack HF safetensors checkpoint -> native MXFP4 (E2M1 g32 UE8M0) .jane")
    ap.add_argument("--input", type=Path, default=None, help="Input HF checkpoint directory or .safetensors file")
    ap.add_argument("--out", type=Path, default=None, help="Output .jane container path")
    ap.add_argument("--scale-mode", choices=("ceil_div6", "ocp_floor"), default="ceil_div6")
    ap.add_argument("--h2-protect", action="store_true", help="Enable H2 sensitivity-layer protection")
    ap.add_argument("--h2-first-layers", type=int, default=2, help="Number of leading layers to H2-protect")
    ap.add_argument("--h2-last-layers", type=int, default=2, help="Number of trailing layers to H2-protect")
    ap.add_argument("--h2-layers", type=str, default=None, help="Comma-separated explicit layer indices to H2-protect")
    ap.add_argument("--h2-dtype", choices=("bf16", "fp8_e4m3"), default="bf16", help="Fallback precision for H2 layers")
    ap.add_argument("--h2-no-protect-lm-head", action="store_true", help="Allow quantizing lm_head under --h2-protect")
    ap.add_argument("--h2-protect-shared", action="store_true", help="Keep shared experts in fallback dtype")
    ap.add_argument("--h2-no-protect-attn", action="store_true", help="Allow quantizing attention in H2 layers")
    ap.add_argument("--h2-protect-moe-experts", action="store_true", help="Keep MoE experts in H2 layers unquantized")
    ap.add_argument("--verify", action="store_true", help="Verify output .jane (or standalone --out file)")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU unit and round-trip tests")
    args = ap.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    if args.verify and args.input is None:
        if args.out is None:
            ap.error("--out is required with standalone --verify")
        vres = verify_mxfp4_jane(args.out, verify_checksums=True)
        print(
            f"[PASS] Verified {vres['path']}: {vres['tensor_count']} tensors, "
            f"{vres['mxfp4_pairs']} MXFP4 pairs, 0 NaN scales, {vres['total_bytes']} B"
        )
        return 0

    if args.input is None or args.out is None:
        ap.error("--input and --out are required (or pass --self-test)")

    res = pack_mxfp4_jane(
        args.input,
        args.out,
        scale_mode=args.scale_mode,
        h2_protect=args.h2_protect,
        h2_first_layers=args.h2_first_layers,
        h2_last_layers=args.h2_last_layers,
        h2_layers=_parse_csv_ints(args.h2_layers),
        h2_dtype=args.h2_dtype,
        h2_protect_lm_head=not args.h2_no_protect_lm_head,
        h2_protect_shared=args.h2_protect_shared,
        h2_protect_attn=not args.h2_no_protect_attn,
        h2_protect_moe_experts=args.h2_protect_moe_experts,
        verify=True,
    )
    print(
        f"[OK] Packed {res['path']} ({res['tensor_count']} tensors | "
        f"{res['total_mxfp4_tensors']} MXFP4, {res['total_protected_tensors']} protected | "
        f"{res['total_bytes'] / (1024.0 * 1024.0):.2f} MiB in {res['elapsed_s']:.2f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
