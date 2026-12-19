#!/usr/bin/env python3
"""Phylotic `.jane` v2 Container Packer for `Muse-Glimmer-1.5-30B` (`ArchFamily::DENSE_HYBRID`).

Supports BOTH source checkpoint formats with zero edits to `pack_optc.py`:
  1. ModelOpt NVFP4 (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`):
     - 100% lossless zero-repack passthrough of `weight` (U8 E2M1x2), `weight_scale` (F8_E4M3),
       and `weight_scale_2` (FP32 `amax / 2688.0` numerator) into exact `nvfp4_dense_gemm.cuh` arrays.
     - Fuses `[q_proj, k_proj, v_proj, gate_proj] -> attn.qkv_gate` and `[mlp.gate_proj, mlp.up_proj] -> mlp.gate_up`
       while asserting bit-identical `weight_scale_2` across each fused group (fails loud if violated).
  2. BF16 (`meta-models/Muse-Glimmer-1.5-30B` / `OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`):
     - Quantizes fused `[Q, K, V, Gate]`, `o_proj`, fused `[Gate, Up]`, `down_proj`, RAW un-normed
       `embed_tokens`, and `lm_head` directly to canonical `NVFP4_UE4M3_G16` (or optional `INT6_G32`/`BF16` lm_head).
     - Optional `--abliteration-edit <abliteration_edit.safetensors>` applies rank-1 directional ablation
       to the per-layer `o_proj` and `down_proj` writers on either BF16 or NVFP4 checkpoints.

Canonical `.jane` v2 Tensor & Norm Contract:
  - `final_norm.weight`                     : FP32 `[H]` = `float(w)` (STANDARD `w`, NO `+1.0`!)
  - `layers.{i}.{input,post_attention,pre_feedforward,post_feedforward}_layernorm.weight`
                                            : FP32 `[H]` = `1.0f + float(w)` (pre-folded in FP32, 0 ULP loss!)
  - `embed_tokens.{q4,s1,s2}` (or `.weight`): RAW un-normed embeddings (NEVER fold `embed_norm` so DFlash-2 can share!)
  - `lm_head.{q4,s1,s2}` (or `.qlo/.qhi/.sc` or `.weight`)
  - `layers.{i}.attn.qkv_gate.{q4,s1,s2}`   : `[2*Hq*D + 2*Hkv*D, H//16]` (contiguous `[Q, K, V, Gate]`)
  - `layers.{i}.attn.o_proj.{q4,s1,s2}`     : `[H, Hq*D//16]`
  - `layers.{i}.mlp.gate_up.{q4,s1,s2}`     : `[2*I, H//16]` (contiguous `[Gate, Up]`)
  - `layers.{i}.mlp.down_proj.{q4,s1,s2}`   : `[H, I//16]`
  - Vision tower tensors (`model.vision_tower.*`, `model.vision_adapter.*`, `model.vision_projection.*`,
    `model.visual.*`) and static `*.input_scale` tensors are cleanly skipped.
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

import pack_optc as po

try:
    import torch
except ImportError:
    torch = None


# E2M1 FP4 decode lookup table (low 4 bits: bit3=sign, bits2..0=magnitude)
_FP4_E2M1_LUT = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)

_SKIP_PREFIXES = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "model.visual.",
    "vision_tower.",
    "vision_adapter.",
    "vision_projection.",
    "multi_modal_projector.",
)


def _should_skip_key(key: str) -> bool:
    if any(key.startswith(pfx) for pfx in _SKIP_PREFIXES):
        return True
    if key.endswith(".input_scale"):
        return True
    return False


def _bf16_bytes_to_f32(raw: bytes, shape: list[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).copy()


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    u16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    return np.ascontiguousarray(u16).tobytes()


def pack_nvfp4_2d_numpy(w: np.ndarray) -> tuple[bytes, bytes, bytes]:
    """Pure-NumPy bit-exact 2D `[Out, In]` -> NVFP4 (`E2M1 + UE4M3 g16 + FP32 s2`) packer."""
    wf = np.asarray(w, dtype=np.float32)
    assert wf.ndim == 2, f"Expected 2D [Out, In], got {wf.shape}"
    Out, In = wf.shape
    assert In % 16 == 0, f"NVFP4 requires In%16==0, got {wf.shape}"
    ng = In // 16
    w4 = wf.reshape(Out, ng, 16)

    amax = np.float32(max(float(np.abs(w4).max()), 1e-12))
    s2 = np.array([amax / np.float32(6.0 * 448.0)], dtype=np.float32)
    bmax = np.abs(w4).max(axis=-1)  # [Out, ng]
    s1_raw = np.clip(bmax / (np.float32(6.0) * s2[0]), np.float32(2.0**-9), np.float32(448.0))
    s1_u8 = po._f32_to_fp8_e4m3fn_numpy(s1_raw)
    s1_f32 = po._fp8_e4m3fn_to_f32_numpy(s1_u8)

    sc = np.maximum(s1_f32 * s2[0], np.float32(1e-12))[..., None]
    xs = w4 / sc
    sign = (xs < 0.0).astype(np.uint8) * np.uint8(8)
    ax = np.minimum(np.abs(xs), np.float32(6.0))
    mag = np.where(
        ax < 0.25, 0,
        np.where(ax < 0.75, 1,
        np.where(ax < 1.25, 2,
        np.where(ax < 1.75, 3,
        np.where(ax < 2.50, 4,
        np.where(ax < 3.50, 5,
        np.where(ax < 5.00, 6, 7)))))),
    ).astype(np.uint8)
    nib = sign | mag  # [Out, ng, 16] uint8
    # Pack pairs (even -> low nibble, odd -> high nibble) -> uint8 [Out, In // 2]
    # Bit-identical to little-endian uint64 [Out, In // 16] with nibble i at bits 4*i..4*i+3!
    even = nib[..., 0::2]
    odd = nib[..., 1::2]
    packed_u8 = (even | (odd << np.uint8(4))).reshape(Out, In // 2)
    return (
        np.ascontiguousarray(packed_u8).tobytes(),
        np.ascontiguousarray(s1_u8).tobytes(),
        np.ascontiguousarray(s2, dtype=np.float32).tobytes(),
    )


def pack_nvfp4_2d(w: np.ndarray, device_str: str = "cpu") -> tuple[bytes, bytes, bytes]:
    """Packs 2D `[Out, In]` FP32/BF16 array to NVFP4 using PyTorch CUDA if requested & available, else pure NumPy."""
    if torch is not None and device_str.startswith("cuda") and torch.cuda.is_available():
        t = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).to(torch.device(device_str))
        return po.pack_nvfp4_tensor(t)
    return pack_nvfp4_2d_numpy(w)


def dequant_nvfp4_2d_numpy(q4_bytes: bytes, s1_bytes: bytes, s2_bytes: bytes, out_dim: int, in_dim: int) -> np.ndarray:
    """Exact CPU reference NVFP4 dequantizer: `w_deq = fp4_e2m1(nibble) * fp8_e4m3fn(s1) * s2`."""
    assert in_dim % 16 == 0
    ng = in_dim // 16
    u8 = np.frombuffer(q4_bytes, dtype=np.uint8).reshape(out_dim, in_dim // 2)
    even = _FP4_E2M1_LUT[u8 & 0x0F]
    odd = _FP4_E2M1_LUT[(u8 >> 4) & 0x0F]
    vals = np.empty((out_dim, in_dim), dtype=np.float32)
    vals[:, 0::2] = even
    vals[:, 1::2] = odd
    s1 = po._fp8_e4m3fn_to_f32_numpy(np.frombuffer(s1_bytes, dtype=np.uint8).reshape(out_dim, ng))
    s2 = float(np.frombuffer(s2_bytes, dtype=np.float32).reshape(-1)[0])
    return (vals.reshape(out_dim, ng, 16) * (s1 * np.float32(s2))[..., None]).reshape(out_dim, in_dim)


def pack_split_int6_g32_numpy(w: np.ndarray) -> tuple[bytes, bytes, bytes]:
    """Pure-NumPy INT6-g32 split-plane packer (`lm_head_int6_g32.cuh`, H64=False)."""
    wf = np.asarray(w, dtype=np.float32)
    N, K = wf.shape
    assert K % 64 == 0, f"INT6-g32 requires K%64==0, got {wf.shape}"
    ng = K // 32
    wg = wf.reshape(N, ng, 32)
    sc_f16 = np.maximum(np.abs(wg).max(axis=-1) / np.float32(31.0), np.float32(1e-4)).astype(np.float16)
    sc_f32 = sc_f16.astype(np.float32)[..., None]
    q = np.clip(np.rint(wg / sc_f32), -31.0, 31.0).astype(np.int32) + 31
    q8 = q.reshape(N, K // 8, 8)
    lo8 = np.zeros((N, K // 8), dtype=np.uint32)
    hi8 = np.zeros((N, K // 8), dtype=np.uint16)
    for i in range(8):
        qi = q8[..., i]
        lo8 |= (qi & 0xF).astype(np.uint32) << np.uint32(i * 4)
        hi8 |= ((qi >> 4) & 0x3).astype(np.uint16) << np.uint16(i * 2)
    return (
        np.ascontiguousarray(lo8).tobytes(),
        np.ascontiguousarray(hi8).tobytes(),
        np.ascontiguousarray(sc_f16).tobytes(),
    )


class RawSafetensorsShard:
    """Zero-dependency streaming `.safetensors` reader supporting U8, F8_E4M3, BF16, F16, F32."""

    def __init__(self, path: Path):
        self.path = path
        self._fh = path.open("rb")
        hdr_len = struct.unpack("<Q", self._fh.read(8))[0]
        raw_hdr = json.loads(self._fh.read(hdr_len).decode("utf-8"))
        self.data_base = 8 + hdr_len
        self.meta: dict[str, dict[str, Any]] = {
            k: v for k, v in raw_hdr.items() if k != "__metadata__"
        }

    def keys(self) -> list[str]:
        return list(self.meta.keys())

    def info(self, key: str) -> tuple[str, list[int], int]:
        m = self.meta[key]
        s, e = m["data_offsets"]
        return str(m["dtype"]), [int(x) for x in m["shape"]], int(e - s)

    def read_raw(self, key: str) -> tuple[str, list[int], bytes]:
        m = self.meta[key]
        s, e = m["data_offsets"]
        self._fh.seek(self.data_base + s)
        return str(m["dtype"]), [int(x) for x in m["shape"]], self._fh.read(e - s)

    def read_f32(self, key: str) -> np.ndarray:
        dtype, shape, raw = self.read_raw(key)
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dtype == "BF16":
            return _bf16_bytes_to_f32(raw, shape)
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        raise ValueError(f"Unsupported float dtype '{dtype}' for key '{key}'")

    def read_u8(self, key: str) -> tuple[str, list[int], np.ndarray]:
        dtype, shape, raw = self.read_raw(key)
        if dtype not in ("U8", "F8_E4M3"):
            raise ValueError(f"Expected U8 or F8_E4M3 for '{key}', got '{dtype}'")
        return dtype, shape, np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def write_raw_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    """Writes a valid `.safetensors` file supporting arbitrary dtypes (`U8`, `F8_E4M3`, `BF16`, `F32`)."""
    header: dict[str, Any] = {}
    cursor = 0
    ordered_payloads: list[bytes] = []
    for k, (dtype, shape, raw) in tensors.items():
        nbytes = len(raw)
        header[k] = {"dtype": dtype, "shape": list(shape), "data_offsets": [cursor, cursor + nbytes]}
        ordered_payloads.append(raw)
        cursor += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for p in ordered_payloads:
            f.write(p)


class CheckpointReader:
    """Lazy sharded checkpoint reader for Muse-Glimmer HF directories."""

    def __init__(self, ckpt_dir: Path):
        self.ckpt_dir = ckpt_dir
        self.weight_map: dict[str, str] = {}
        idx_file = ckpt_dir / "model.safetensors.index.json"
        if idx_file.exists():
            raw_wm = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
            self.weight_map.update(raw_wm)
        for p in sorted(ckpt_dir.glob("*.safetensors")):
            if p.name == "abliteration_edit.safetensors":
                continue
            if p.name not in set(self.weight_map.values()):
                sh = RawSafetensorsShard(p)
                try:
                    for k in sh.keys():
                        if k not in self.weight_map:
                            self.weight_map[k] = p.name
                finally:
                    sh.close()
        self._shards: dict[str, RawSafetensorsShard] = {}
        self.consumed: set[str] = set()

    def _shard(self, fn: str) -> RawSafetensorsShard:
        if fn not in self._shards:
            self._shards[fn] = RawSafetensorsShard(self.ckpt_dir / fn)
        return self._shards[fn]

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def info(self, key: str) -> tuple[str, list[int], int]:
        return self._shard(self.weight_map[key]).info(key)

    def read_f32(self, key: str) -> np.ndarray:
        self.consumed.add(key)
        return self._shard(self.weight_map[key]).read_f32(key)

    def read_u8(self, key: str) -> tuple[str, list[int], np.ndarray]:
        self.consumed.add(key)
        return self._shard(self.weight_map[key]).read_u8(key)

    def read_raw(self, key: str) -> tuple[str, list[int], bytes]:
        self.consumed.add(key)
        return self._shard(self.weight_map[key]).read_raw(key)

    def close(self) -> None:
        for sh in self._shards.values():
            sh.close()
        self._shards.clear()


def _assert_identical_s2(s2_list: list[np.ndarray], names: list[str], context: str) -> np.ndarray:
    """Lock #1: Assert bit-identical FP32 `weight_scale_2` across all slices in a fused ModelOpt group."""
    assert len(s2_list) > 0
    ref = np.asarray(s2_list[0], dtype=np.float32).reshape(1)
    ref_bits = int(ref.view(np.uint32)[0])
    if not np.isfinite(float(ref[0])) or float(ref[0]) <= 0.0:
        raise ValueError(f"{context}: invalid weight_scale_2={float(ref[0])} on {names[0]}")
    for arr, nm in zip(s2_list[1:], names[1:]):
        cur = np.asarray(arr, dtype=np.float32).reshape(1)
        cur_bits = int(cur.view(np.uint32)[0])
        if cur_bits != ref_bits:
            raise ValueError(
                f"{context}: non-identical weight_scale_2 across fused ModelOpt NVFP4 group! "
                f"{names[0]}={float(ref[0]):.9g} (0x{ref_bits:08x}) vs {nm}={float(cur[0]):.9g} (0x{cur_bits:08x}). "
                f"Refusing lossy concatenation."
            )
    return ref


def _apply_directional_ablation(w_f32: np.ndarray, v_unit: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Applies rank-1 directional ablation `W' = W - strength * v @ (v^T @ W)` in FP32."""
    v = np.asarray(v_unit, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-12:
        return w_f32
    v = v / np.float32(norm)
    assert w_f32.shape[0] == v.shape[0], f"Ablation dim mismatch: W={w_f32.shape} vs v={v.shape}"
    proj = v @ w_f32  # [In]
    return (w_f32 - np.float32(strength) * np.outer(v, proj)).astype(np.float32)


def _load_abliteration_vectors(edit_path: Path, n_layers: int) -> dict[tuple[int, str], np.ndarray]:
    """Reads `abliteration_edit.safetensors` (`V.layers.{i}.{attn|mlp}.V` or fallback global `direction`)."""
    sh = RawSafetensorsShard(edit_path)
    out: dict[tuple[int, str], np.ndarray] = {}
    try:
        keys = set(sh.keys())
        global_dir = sh.read_f32("direction") if "direction" in keys else None
        for li in range(n_layers):
            for sub in ("attn", "mlp"):
                k_v = f"V.layers.{li}.{sub}.V"
                if k_v in keys:
                    out[(li, sub)] = sh.read_f32(k_v).reshape(-1)
                elif global_dir is not None:
                    out[(li, sub)] = global_dir.reshape(-1)
    finally:
        sh.close()
    return out


def build_muse_v2_model_shape_meta(
    *,
    name: str,
    n_layers: int,
    hidden_size: int,
    dense_intermediate: int,
    vocab_size: int,
    qsa_q_heads: int,
    qsa_kv_heads: int,
    qsa_head_dim: int,
    swa_window: int,
    layer_types: list[str],
    rope_rot_dim: int = 128,
    rope_theta: float = 500000.0,
    rms_norm_eps: float = 1e-5,
    post_norm_eps: float = 1e-8,
    sandwich_norms: bool = True,
    embed_norm_scaleless: bool = True,
    qk_scale_factor: float = 3.87,
    output_multiplier: float = 0.19611613513818404,
    final_logit_softcapping: float = 20.0,
    bos_token_id: int = 200000,
    pad_token_id: int = 200018,
    eos_token_ids: list[int] | None = None,
    tap_layers: list[int] | None = None,
    dense_quant: int = po.FMT_NVFP4,
    lm_head_quant: int = po.FMT_NVFP4,
) -> dict[str, Any]:
    if eos_token_ids is None:
        eos_token_ids = [200001, 200008]
    if tap_layers is None:
        tap_layers = [1, 13, 25, 37, 49] if n_layers >= 50 else list(range(n_layers))
    return {
        "name": name,
        "arch_family": "dense_hybrid",
        "tokenizer_type": "muse_bpe",
        "chat_template": "muse",
        "norm_type": "one_plus_w",
        "act_type": "swiglu",
        "n_layers": int(n_layers),
        "hidden_size": int(hidden_size),
        "vocab_size": int(vocab_size),
        "hc_count": 1,
        "hc_lowrank": 0,
        "n_experts": 0,
        "moe_intermediate": 0,
        "shared_intermediate": 0,
        "dense_intermediate": int(dense_intermediate),
        "gdn_k_heads": 0,
        "gdn_v_heads": 0,
        "gdn_head_dim": 0,
        "qsa_q_heads": int(qsa_q_heads),
        "qsa_kv_heads": int(qsa_kv_heads),
        "qsa_head_dim": int(qsa_head_dim),
        "swa_window": int(swa_window),
        "qk_norm_scaleless": True,
        "attn_output_gate": True,
        "idx_n_heads": 0,
        "idx_head_dim": 0,
        "idx_compress_ratio": 0,
        "idx_budget": 0,
        "rope_rot_dim": int(rope_rot_dim),
        "rope_theta": float(rope_theta),
        "output_gate": "sigmoid",
        "rms_norm_eps": float(rms_norm_eps),
        "post_norm_eps": float(post_norm_eps),
        "sandwich_norms": bool(sandwich_norms),
        "embed_norm_scaleless": bool(embed_norm_scaleless),
        "qk_scale_factor": float(qk_scale_factor),
        "output_multiplier": float(output_multiplier),
        "final_logit_softcapping": float(final_logit_softcapping),
        "ple_layer_idx": -1,
        "ple_embed_dim": 0,
        "dense_quant": int(dense_quant),
        "lm_head_quant": int(lm_head_quant),
        "layer_types": list(layer_types),
        "layer_top_k": [0] * int(n_layers),
        "tap_layers": [int(t) for t in tap_layers],
        "bos_token_id": int(bos_token_id),
        "pad_token_id": int(pad_token_id),
        "eos_token_ids": [int(e) for e in eos_token_ids],
    }


def _parse_muse_config(ckpt_dir: Path, n_layers_detected: int, h_dim: int, i_dim: int, v_dim: int) -> dict[str, Any]:
    """Reads HF `config.json` (+ optional `generation_config.json`) into canonical Muse parameters."""
    cfg_path = ckpt_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    tc = cfg.get("text_config", cfg)

    n_layers = int(tc.get("num_hidden_layers", n_layers_detected))
    hidden_size = int(tc.get("hidden_size", h_dim))
    inter_size = int(tc.get("intermediate_size", i_dim))
    vocab_size = int(tc.get("vocab_size", v_dim))
    q_heads = int(tc.get("num_attention_heads", 32))
    kv_heads = int(tc.get("num_key_value_heads", 2))
    head_dim = int(tc.get("head_dim", 128))
    swa_window = int(tc.get("sliding_window", 2048))

    rope_params = tc.get("rope_parameters", {})
    if isinstance(rope_params, dict) and "rope_theta" in rope_params:
        rope_theta = float(rope_params["rope_theta"])
    else:
        rope_theta = float(tc.get("rope_theta", 500000.0))
    partial_rot = float(tc.get("partial_rotary_factor", 1.0))
    rope_rot_dim = int(round(head_dim * partial_rot))

    raw_ltypes = tc.get("layer_types")
    if isinstance(raw_ltypes, list) and len(raw_ltypes) == n_layers:
        layer_types = [
            "GLOBAL_NOPE" if ("full" in str(lt).lower() or "global" in str(lt).lower()) else "SWA"
            for lt in raw_ltypes
        ]
    else:
        layer_types = ["GLOBAL_NOPE" if ((i + 1) % 4 == 0) else "SWA" for i in range(n_layers)]

    rms_norm_eps = float(tc.get("rms_norm_eps", 1e-5))
    post_norm_eps = float(tc.get("post_norm_eps", 1e-8))
    qk_scale_factor = float(tc.get("qk_scale_factor", 3.87))
    output_multiplier = float(tc.get("output_multiplier", 1.0 / math.sqrt(max(hidden_size / 256.0, 1.0))))
    final_logit_softcapping = float(tc.get("final_logit_softcapping", 20.0))

    bos_id = int(tc.get("bos_token_id", cfg.get("bos_token_id", 200000)))
    pad_id = int(tc.get("pad_token_id", cfg.get("pad_token_id", 200018)))

    eos_ids: list[int] = []
    gen_cfg_path = ckpt_dir / "generation_config.json"
    if gen_cfg_path.exists():
        gcfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
        ge = gcfg.get("eos_token_id")
        if isinstance(ge, list):
            eos_ids = [int(x) for x in ge]
        elif isinstance(ge, int):
            eos_ids = [int(ge)]
    if not eos_ids:
        ce = tc.get("eos_token_id", cfg.get("eos_token_id"))
        if isinstance(ce, list):
            eos_ids = [int(x) for x in ce]
        elif isinstance(ce, int):
            eos_ids = [int(ce)]
        else:
            eos_ids = [200001, 200008]

    return {
        "n_layers": n_layers,
        "hidden_size": hidden_size,
        "dense_intermediate": inter_size,
        "vocab_size": vocab_size,
        "qsa_q_heads": q_heads,
        "qsa_kv_heads": kv_heads,
        "qsa_head_dim": head_dim,
        "swa_window": swa_window,
        "rope_rot_dim": rope_rot_dim,
        "rope_theta": rope_theta,
        "layer_types": layer_types,
        "rms_norm_eps": rms_norm_eps,
        "post_norm_eps": post_norm_eps,
        "qk_scale_factor": qk_scale_factor,
        "output_multiplier": output_multiplier,
        "final_logit_softcapping": final_logit_softcapping,
        "bos_token_id": bos_id,
        "pad_token_id": pad_id,
        "eos_token_ids": eos_ids,
    }


def pack_muse_checkpoint(
    ckpt_dir: Path,
    out_path: Path,
    *,
    model_name: str = "Muse-Glimmer-1.5-30B",
    lm_head_quant: str = "nvfp4",
    embed_quant: str = "nvfp4",
    device_str: str = "cpu",
    abliteration_edit_path: Path | None = None,
    abliteration_strength: float = 1.0,
    magic: bytes = po.JANE_MAGIC,
) -> dict[str, Any]:
    """Converts a Muse-Glimmer-1.5-30B HF checkpoint (ModelOpt NVFP4 OR BF16) to canonical `.jane` v2."""
    assert lm_head_quant in ("nvfp4", "int6_g32", "bf16"), f"Unsupported lm_head_quant: {lm_head_quant}"
    assert embed_quant in ("nvfp4", "bf16"), f"Unsupported embed_quant: {embed_quant}"
    assert magic in po.VALID_MAGICS

    t0 = time.perf_counter()
    rd = CheckpointReader(ckpt_dir)
    try:
        pfx = "model.language_model." if rd.has("model.language_model.embed_tokens.weight") else "model."
        n_layers = 0
        while rd.has(f"{pfx}layers.{n_layers}.input_layernorm.weight"):
            n_layers += 1
        if n_layers == 0:
            raise ValueError(f"No Muse-Glimmer decoder layers found in {ckpt_dir} under prefix '{pfx}'")

        is_modelopt_nvfp4 = rd.has(f"{pfx}layers.0.self_attn.q_proj.weight_scale")

        # Probe dimensions directly from tensor headers
        _, norm_sh, _ = rd.info(f"{pfx}layers.0.input_layernorm.weight")
        h_dim = int(norm_sh[0])
        _, up_sh, _ = rd.info(f"{pfx}layers.0.mlp.up_proj.weight")
        i_dim = int(up_sh[0])
        _, emb_sh, _ = rd.info(f"{pfx}embed_tokens.weight")
        v_dim = int(emb_sh[0])

        cfg = _parse_muse_config(ckpt_dir, n_layers, h_dim, i_dim, v_dim)
        if cfg["n_layers"] != n_layers:
            raise ValueError(f"config.json n_layers={cfg['n_layers']} != checkpoint layers={n_layers}")
        if cfg["hidden_size"] != h_dim or cfg["dense_intermediate"] != i_dim or cfg["vocab_size"] != v_dim:
            raise ValueError(
                f"Config vs tensor shape mismatch: cfg=({cfg['hidden_size']},{cfg['dense_intermediate']},{cfg['vocab_size']}) "
                f"vs ckpt=({h_dim},{i_dim},{v_dim})"
            )

        ablit_vecs: dict[tuple[int, str], np.ndarray] = {}
        if abliteration_edit_path is not None:
            ablit_vecs = _load_abliteration_vectors(abliteration_edit_path, n_layers)

        wr = po.OptcContainerWriter(stream_dir=out_path.parent if n_layers >= 8 else None)
        counts = {
            "nvfp4_passthrough": 0,
            "nvfp4_quantized": 0,
            "int6_g32": 0,
            "bf16": 0,
            "fp32_norm": 0,
            "abliterated_writers": 0,
            "skipped_vision_or_aux": 0,
        }

        def add_nvfp4_raw(name: str, q4_b: bytes, s1_b: bytes, s2_b: bytes, out_n: int, in_k: int, passthrough: bool) -> None:
            assert in_k % 16 == 0, f"{name}: K={in_k} must be multiple of 16"
            ng = in_k // 16
            assert len(q4_b) == out_n * (in_k // 2), f"{name}.q4 byte size mismatch"
            assert len(s1_b) == out_n * ng, f"{name}.s1 byte size mismatch"
            assert len(s2_b) == 4, f"{name}.s2 byte size mismatch"
            wr.add(f"{name}.q4", po.FMT_NVFP4, [out_n, ng], q4_b)
            wr.add(f"{name}.s1", po.FMT_NVFP4, [out_n, ng], s1_b)
            wr.add(f"{name}.s2", po.FMT_FP32, [1], s2_b)
            counts["nvfp4_passthrough" if passthrough else "nvfp4_quantized"] += 1

        def add_fp32_norm(name: str, arr_f32: np.ndarray) -> None:
            a = np.ascontiguousarray(arr_f32, dtype=np.float32)
            wr.add(name, po.FMT_FP32, list(a.shape), a.tobytes())
            counts["fp32_norm"] += 1

        def read_linear_f32(key_base: str) -> np.ndarray:
            if rd.has(f"{key_base}.weight_scale"):
                _, w_sh, w_u8 = rd.read_u8(f"{key_base}.weight")
                _, s1_sh, s1_u8 = rd.read_u8(f"{key_base}.weight_scale")
                s2_f32 = rd.read_f32(f"{key_base}.weight_scale_2").reshape(1)
                out_n, in_half = int(w_sh[0]), int(w_sh[1])
                assert s1_sh == [out_n, in_half // 8]
                return dequant_nvfp4_2d_numpy(w_u8.tobytes(), s1_u8.tobytes(), s2_f32.tobytes(), out_n, in_half * 2)
            return rd.read_f32(f"{key_base}.weight")

        def pack_single_linear(dst_name: str, src_base: str, ablit_vec: np.ndarray | None = None) -> None:
            if ablit_vec is not None:
                wf = read_linear_f32(src_base)
                wf = _apply_directional_ablation(wf, ablit_vec, strength=abliteration_strength)
                q4_b, s1_b, s2_b = pack_nvfp4_2d(wf, device_str=device_str)
                add_nvfp4_raw(dst_name, q4_b, s1_b, s2_b, int(wf.shape[0]), int(wf.shape[1]), passthrough=False)
                counts["abliterated_writers"] += 1
                return
            if rd.has(f"{src_base}.weight_scale"):
                _, w_sh, w_u8 = rd.read_u8(f"{src_base}.weight")
                _, s1_sh, s1_u8 = rd.read_u8(f"{src_base}.weight_scale")
                s2_f32 = rd.read_f32(f"{src_base}.weight_scale_2").reshape(1)
                out_n, in_half = int(w_sh[0]), int(w_sh[1])
                assert s1_sh == [out_n, in_half // 8], f"{src_base}: s1 shape {s1_sh} != {[out_n, in_half // 8]}"
                s2_val = float(s2_f32[0])
                if not np.isfinite(s2_val) or s2_val <= 0.0:
                    raise ValueError(f"{src_base}: invalid weight_scale_2={s2_val}")
                add_nvfp4_raw(
                    dst_name,
                    np.ascontiguousarray(w_u8).tobytes(),
                    np.ascontiguousarray(s1_u8).tobytes(),
                    np.ascontiguousarray(s2_f32, dtype=np.float32).tobytes(),
                    out_n,
                    in_half * 2,
                    passthrough=True,
                )
            else:
                wf = rd.read_f32(f"{src_base}.weight")
                q4_b, s1_b, s2_b = pack_nvfp4_2d(wf, device_str=device_str)
                add_nvfp4_raw(dst_name, q4_b, s1_b, s2_b, int(wf.shape[0]), int(wf.shape[1]), passthrough=False)

        def pack_fused_group(dst_name: str, src_bases: list[str], context: str) -> None:
            has_scales = [rd.has(f"{b}.weight_scale") for b in src_bases]
            if all(has_scales):
                w_parts: list[np.ndarray] = []
                s1_parts: list[np.ndarray] = []
                s2_parts: list[np.ndarray] = []
                in_half_ref: int | None = None
                for b in src_bases:
                    _, w_sh, w_u8 = rd.read_u8(f"{b}.weight")
                    _, s1_sh, s1_u8 = rd.read_u8(f"{b}.weight_scale")
                    s2_f32 = rd.read_f32(f"{b}.weight_scale_2").reshape(1)
                    out_n, in_half = int(w_sh[0]), int(w_sh[1])
                    if in_half_ref is None:
                        in_half_ref = in_half
                    elif in_half != in_half_ref:
                        raise ValueError(f"{context}: mismatched K/2 on {b}: {in_half} != {in_half_ref}")
                    assert s1_sh == [out_n, in_half // 8], f"{b}: s1 shape {s1_sh}"
                    w_parts.append(w_u8)
                    s1_parts.append(s1_u8)
                    s2_parts.append(s2_f32)
                s2_shared = _assert_identical_s2(s2_parts, src_bases, context)
                w_cat = np.ascontiguousarray(np.concatenate(w_parts, axis=0))
                s1_cat = np.ascontiguousarray(np.concatenate(s1_parts, axis=0))
                assert in_half_ref is not None
                add_nvfp4_raw(
                    dst_name,
                    w_cat.tobytes(),
                    s1_cat.tobytes(),
                    np.ascontiguousarray(s2_shared, dtype=np.float32).tobytes(),
                    int(w_cat.shape[0]),
                    in_half_ref * 2,
                    passthrough=True,
                )
            elif not any(has_scales):
                wf_cat = np.ascontiguousarray(np.concatenate([rd.read_f32(f"{b}.weight") for b in src_bases], axis=0))
                q4_b, s1_b, s2_b = pack_nvfp4_2d(wf_cat, device_str=device_str)
                add_nvfp4_raw(dst_name, q4_b, s1_b, s2_b, int(wf_cat.shape[0]), int(wf_cat.shape[1]), passthrough=False)
            else:
                raise ValueError(f"{context}: mixed quantized/unquantized tensors in fused group {src_bases}")

        # 1) RAW un-normed `embed_tokens` (NEVER fold `embed_norm` so Phase 1B DFlash-2 can share!)
        emb_base = f"{pfx}embed_tokens"
        if embed_quant == "nvfp4":
            pack_single_linear("embed_tokens", emb_base)
        else:
            emb_f32 = read_linear_f32(emb_base)
            wr.add("embed_tokens.weight", po.FMT_BF16, list(emb_f32.shape), _f32_to_bf16_bytes(emb_f32))
            counts["bf16"] += 1

        # 2) Final RMSNorm: STANDARD `w` (NO `+1.0`!) stored in FP32
        add_fp32_norm("final_norm.weight", rd.read_f32(f"{pfx}norm.weight"))

        # 3) Untied `lm_head`
        lm_base = "lm_head" if rd.has("lm_head.weight") else f"{pfx}lm_head"
        if lm_head_quant == "nvfp4":
            pack_single_linear("lm_head", lm_base)
            lm_quant_fmt = po.FMT_NVFP4
        elif lm_head_quant == "int6_g32":
            lm_f32 = read_linear_f32(lm_base)
            hlo, hhi, hsc = pack_split_int6_g32_numpy(lm_f32)
            V_lm, H_lm = int(lm_f32.shape[0]), int(lm_f32.shape[1])
            wr.add("lm_head.qlo", po.FMT_INT6_G32, [V_lm, H_lm // 8], hlo)
            wr.add("lm_head.qhi", po.FMT_INT6_G32, [V_lm, H_lm // 8], hhi)
            wr.add("lm_head.sc", po.FMT_INT6_G32, [V_lm, H_lm // 32], hsc)
            counts["int6_g32"] += 1
            lm_quant_fmt = po.FMT_INT6_G32
        else:
            lm_f32 = read_linear_f32(lm_base)
            wr.add("lm_head.weight", po.FMT_BF16, list(lm_f32.shape), _f32_to_bf16_bytes(lm_f32))
            counts["bf16"] += 1
            lm_quant_fmt = po.FMT_BF16

        # 4) 52 (or N) Dense-Hybrid Layers
        for li in range(n_layers):
            lp = f"{pfx}layers.{li}"
            op = f"layers.{li}"

            # Lock #2: Pre-fold `(1.0f + float(w))` in FP32 for all 4 per-layer sandwich norms (0 ULP loss!)
            for norm_name in (
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ):
                w_norm = rd.read_f32(f"{lp}.{norm_name}.weight")
                add_fp32_norm(f"{op}.{norm_name}.weight", (np.float32(1.0) + w_norm).astype(np.float32))

            # Lock #1: Fused `qkv_gate` (`[Q, K, V, Gate]`) + `o_proj`
            pack_fused_group(
                f"{op}.attn.qkv_gate",
                [
                    f"{lp}.self_attn.q_proj",
                    f"{lp}.self_attn.k_proj",
                    f"{lp}.self_attn.v_proj",
                    f"{lp}.self_attn.gate_proj",
                ],
                context=f"L{li}.attn.qkv_gate",
            )
            pack_single_linear(f"{op}.attn.o_proj", f"{lp}.self_attn.o_proj", ablit_vec=ablit_vecs.get((li, "attn")))

            # Lock #1: Fused `mlp.gate_up` (`[Gate, Up]`) + `mlp.down_proj`
            pack_fused_group(
                f"{op}.mlp.gate_up",
                [f"{lp}.mlp.gate_proj", f"{lp}.mlp.up_proj"],
                context=f"L{li}.mlp.gate_up",
            )
            pack_single_linear(f"{op}.mlp.down_proj", f"{lp}.mlp.down_proj", ablit_vec=ablit_vecs.get((li, "mlp")))

            if n_layers >= 16 and ((li + 1) % 10 == 0 or li == 0 or li + 1 == n_layers):
                print(f"[PACK_MUSE] Packed layer {li + 1}/{n_layers} ({time.perf_counter() - t0:.1f}s)", flush=True)

        # Audit skipped vs unexpected unconsumed keys
        unexpected: list[str] = []
        for k in rd.weight_map:
            if k in rd.consumed:
                continue
            if _should_skip_key(k):
                counts["skipped_vision_or_aux"] += 1
            else:
                unexpected.append(k)
        if unexpected:
            raise ValueError(f"Unexpected unconsumed checkpoint keys ({len(unexpected)}): {unexpected[:10]}")

        model_shape_v2 = build_muse_v2_model_shape_meta(
            name=model_name,
            n_layers=cfg["n_layers"],
            hidden_size=cfg["hidden_size"],
            dense_intermediate=cfg["dense_intermediate"],
            vocab_size=cfg["vocab_size"],
            qsa_q_heads=cfg["qsa_q_heads"],
            qsa_kv_heads=cfg["qsa_kv_heads"],
            qsa_head_dim=cfg["qsa_head_dim"],
            swa_window=cfg["swa_window"],
            layer_types=cfg["layer_types"],
            rope_rot_dim=cfg["rope_rot_dim"],
            rope_theta=cfg["rope_theta"],
            rms_norm_eps=cfg["rms_norm_eps"],
            post_norm_eps=cfg["post_norm_eps"],
            sandwich_norms=True,
            embed_norm_scaleless=True,
            qk_scale_factor=cfg["qk_scale_factor"],
            output_multiplier=cfg["output_multiplier"],
            final_logit_softcapping=cfg["final_logit_softcapping"],
            bos_token_id=cfg["bos_token_id"],
            pad_token_id=cfg["pad_token_id"],
            eos_token_ids=cfg["eos_token_ids"],
            dense_quant=po.FMT_NVFP4,
            lm_head_quant=lm_quant_fmt,
        )

        is_mini = n_layers <= 4 and h_dim <= 512
        meta = {
            "arch": "muse_glimmer_mini" if is_mini else "muse_glimmer_30b",
            "optc_version": 1,
            "schema_version": 2,
            "arch_family": "dense_hybrid",
            "tokenizer_type": "muse_bpe",
            "chat_template": "muse",
            "source_format": "modelopt_nvfp4" if is_modelopt_nvfp4 else "bf16",
            "abliterated": bool(ablit_vecs),
            "n_layers": n_layers,
            "hidden_size": h_dim,
            "vocab_size": v_dim,
            "dense_fmt": "nvfp4",
            "dense_quant": po.FMT_NVFP4,
            "lm_head_quant": lm_quant_fmt,
            "embed_quant": po.FMT_NVFP4 if embed_quant == "nvfp4" else po.FMT_BF16,
            "default_arena_bytes": (128 * 1024 * 1024) if is_mini else (24 * 1024 * 1024 * 1024),
            "default_max_ctx": 512 if is_mini else 65536,
            "counts": counts,
            "model_shape": model_shape_v2,
        }
        wr.write(out_path, meta, magic=magic)
        elapsed = time.perf_counter() - t0
        print(
            f"[PACK_MUSE] Packed {model_name} ({n_layers}L, src={meta['source_format']}, "
            f"lm_head={lm_head_quant}) -> {out_path} in {elapsed:.2f}s | {counts}",
            flush=True,
        )
        return {"path": str(out_path), "meta": meta, "counts": counts}
    finally:
        rd.close()


def _read_jane_tensors(path: Path) -> tuple[dict[str, Any], dict[str, tuple[int, list[int], bytes]]]:
    raw = path.read_bytes()
    hdr_fmt = "<8sIIQQQQQ"
    ent_fmt = "<128sBBH4IQQQ"
    hdr_sz = struct.calcsize(hdr_fmt)
    ent_sz = struct.calcsize(ent_fmt)
    magic, ver, n_tens, dir_off, data_off, meta_off, meta_bytes, total_bytes = struct.unpack(hdr_fmt, raw[:hdr_sz])
    assert magic == po.JANE_MAGIC, f"Expected JANEv001 magic, got {magic!r}"
    assert ver == 1 and total_bytes == len(raw)
    assert meta_off % po.ALIGN == 0 and dir_off % po.ALIGN == 0 and data_off % po.ALIGN == 0
    meta = json.loads(raw[meta_off : meta_off + meta_bytes].decode("utf-8"))
    tensors: dict[str, tuple[int, list[int], bytes]] = {}
    for i in range(n_tens):
        nb, fmt, ndim, _, s0, s1, s2, s3, off, nbytes, chk = struct.unpack(
            ent_fmt, raw[dir_off + i * ent_sz : dir_off + (i + 1) * ent_sz]
        )
        assert off % po.ALIGN == 0
        payload = raw[off : off + nbytes]
        if chk != 0:
            assert po.fnv1a_64(payload) == chk
        name = nb.split(b"\x00", 1)[0].decode("utf-8")
        tensors[name] = (fmt, [s0, s1, s2, s3][:ndim], payload)
    return meta, tensors


def run_self_test() -> None:
    """Pure-CPU self-test covering ModelOpt NVFP4 lossless passthrough, BF16->NVFP4, vision skip,
    norm folding polarity, mismatched-s2 fail-loud (Lock #1), and directional ablation.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261219)
    L, H, I, V = 4, 256, 512, 512
    Hq, Hkv, D = 4, 2, 128
    Cq, Ckv = Hq * D, Hkv * D  # 512, 256

    base_cfg = {
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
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
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "bos_token_id": 504,
            "pad_token_id": 508,
            "eos_token_id": 505,
        },
    }
    gen_cfg = {"eos_token_id": [505, 507]}

    def mk_nvfp4_group(mats: list[np.ndarray]) -> list[tuple[bytes, bytes, bytes]]:
        """Pack multiple matrices sharing ONE exact `weight_scale_2` (mirroring Meta ModelOpt QAD!)."""
        cat = np.concatenate(mats, axis=0)
        q4_all, s1_all, s2_all = pack_nvfp4_2d_numpy(cat)
        out_tot, in_k = cat.shape
        q4_u8 = np.frombuffer(q4_all, dtype=np.uint8).reshape(out_tot, in_k // 2)
        s1_u8 = np.frombuffer(s1_all, dtype=np.uint8).reshape(out_tot, in_k // 16)
        res = []
        r = 0
        for m in mats:
            nr = m.shape[0]
            res.append((
                np.ascontiguousarray(q4_u8[r : r + nr]).tobytes(),
                np.ascontiguousarray(s1_u8[r : r + nr]).tobytes(),
                s2_all,
            ))
            r += nr
        return res

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # ---- Test 1: ModelOpt NVFP4 sharded checkpoint -> lossless passthrough `.jane` v2 ----
        nv_dir = td_p / "muse_nvfp4_mock"
        nv_dir.mkdir()
        (nv_dir / "config.json").write_text(json.dumps(base_cfg), encoding="utf-8")
        (nv_dir / "generation_config.json").write_text(json.dumps(gen_cfg), encoding="utf-8")

        s0: dict[str, tuple[str, list[int], bytes]] = {}
        s1: dict[str, tuple[str, list[int], bytes]] = {}

        emb_f32 = (rng.standard_normal((V, H)).astype(np.float32)) * 0.08
        lm_f32 = (rng.standard_normal((V, H)).astype(np.float32)) * 0.08
        fnorm_f32 = np.array([-2.3125 + 0.01 * i for i in range(H)], dtype=np.float32)

        eq4, es1, es2 = pack_nvfp4_2d_numpy(emb_f32)
        lq4, ls1, ls2 = pack_nvfp4_2d_numpy(lm_f32)
        s0["model.language_model.embed_tokens.weight"] = ("U8", [V, H // 2], eq4)
        s0["model.language_model.embed_tokens.weight_scale"] = ("F8_E4M3", [V, H // 16], es1)
        s0["model.language_model.embed_tokens.weight_scale_2"] = ("F32", [1], es2)
        s0["lm_head.weight"] = ("U8", [V, H // 2], lq4)
        s0["lm_head.weight_scale"] = ("F8_E4M3", [V, H // 16], ls1)
        s0["lm_head.weight_scale_2"] = ("F32", [1], ls2)
        s0["model.language_model.norm.weight"] = ("BF16", [H], _f32_to_bf16_bytes(fnorm_f32))
        # Vision tower tensors that MUST be skipped cleanly
        s0["model.vision_tower.blocks.0.attn.qkv.weight"] = ("BF16", [16, 16], _f32_to_bf16_bytes(np.zeros((16, 16), np.float32)))
        s0["model.vision_adapter.proj.weight"] = ("BF16", [16, 16], _f32_to_bf16_bytes(np.zeros((16, 16), np.float32)))
        s0["model.vision_projection.weight"] = ("BF16", [16, 16], _f32_to_bf16_bytes(np.zeros((16, 16), np.float32)))

        ref_l0_qkvg_deq = None
        ref_l0_in_norm_bf16_f32 = None
        ref_fnorm_bf16_f32 = _bf16_bytes_to_f32(_f32_to_bf16_bytes(fnorm_f32), [H])

        for li in range(L):
            dst = s0 if li < 2 else s1
            lp = f"model.language_model.layers.{li}"
            for nm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
                # Include tiny sub-ULP-at-1.0 values like -0.0009 to test Lock #2 FP32 precision preservation!
                wn = (rng.standard_normal(H).astype(np.float32)) * 0.05
                wn[0] = np.float32(-0.0009)
                raw_bf16 = _f32_to_bf16_bytes(wn)
                dst[f"{lp}.{nm}.weight"] = ("BF16", [H], raw_bf16)
                if li == 0 and nm == "input_layernorm":
                    ref_l0_in_norm_bf16_f32 = _bf16_bytes_to_f32(raw_bf16, [H])

            wq = rng.standard_normal((Cq, H)).astype(np.float32) * 0.04
            wk = rng.standard_normal((Ckv, H)).astype(np.float32) * 0.04
            wv = rng.standard_normal((Ckv, H)).astype(np.float32) * 0.04
            wg = rng.standard_normal((Cq, H)).astype(np.float32) * 0.04
            wo = rng.standard_normal((H, Cq)).astype(np.float32) * 0.04
            packed_qkvg = mk_nvfp4_group([wq, wk, wv, wg])
            for proj, (pq4, ps1, ps2), nr in zip(("q_proj", "k_proj", "v_proj", "gate_proj"), packed_qkvg, (Cq, Ckv, Ckv, Cq)):
                dst[f"{lp}.self_attn.{proj}.weight"] = ("U8", [nr, H // 2], pq4)
                dst[f"{lp}.self_attn.{proj}.weight_scale"] = ("F8_E4M3", [nr, H // 16], ps1)
                dst[f"{lp}.self_attn.{proj}.weight_scale_2"] = ("F32", [1], ps2)
            if li == 0:
                ref_l0_qkvg_deq = np.concatenate(
                    [dequant_nvfp4_2d_numpy(pq4, ps1, ps2, nr, H) for (pq4, ps1, ps2), nr in zip(packed_qkvg, (Cq, Ckv, Ckv, Cq))],
                    axis=0,
                )

            oq4, os1, os2 = pack_nvfp4_2d_numpy(wo)
            dst[f"{lp}.self_attn.o_proj.weight"] = ("U8", [H, Cq // 2], oq4)
            dst[f"{lp}.self_attn.o_proj.weight_scale"] = ("F8_E4M3", [H, Cq // 16], os1)
            dst[f"{lp}.self_attn.o_proj.weight_scale_2"] = ("F32", [1], os2)

            mg = rng.standard_normal((I, H)).astype(np.float32) * 0.04
            mu = rng.standard_normal((I, H)).astype(np.float32) * 0.04
            md = rng.standard_normal((H, I)).astype(np.float32) * 0.04
            packed_gu = mk_nvfp4_group([mg, mu])
            for proj, (pq4, ps1, ps2) in zip(("gate_proj", "up_proj"), packed_gu):
                dst[f"{lp}.mlp.{proj}.weight"] = ("U8", [I, H // 2], pq4)
                dst[f"{lp}.mlp.{proj}.weight_scale"] = ("F8_E4M3", [I, H // 16], ps1)
                dst[f"{lp}.mlp.{proj}.weight_scale_2"] = ("F32", [], ps2)
                dst[f"{lp}.mlp.{proj}.input_scale"] = ("F32", [], np.array([0.125], dtype=np.float32).tobytes())
            dq4, ds1, ds2 = pack_nvfp4_2d_numpy(md)
            dst[f"{lp}.mlp.down_proj.weight"] = ("U8", [H, I // 2], dq4)
            dst[f"{lp}.mlp.down_proj.weight_scale"] = ("F8_E4M3", [H, I // 16], ds1)
            dst[f"{lp}.mlp.down_proj.weight_scale_2"] = ("F32", [], ds2)
            dst[f"{lp}.mlp.down_proj.input_scale"] = ("F32", [], np.array([0.125], dtype=np.float32).tobytes())

        write_raw_safetensors(nv_dir / "model-00001-of-00002.safetensors", s0)
        write_raw_safetensors(nv_dir / "model-00002-of-00002.safetensors", s1)
        wmap = {k: "model-00001-of-00002.safetensors" for k in s0}
        wmap.update({k: "model-00002-of-00002.safetensors" for k in s1})
        (nv_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")

        out_nv = td_p / "muse_nvfp4.jane"
        pack_muse_checkpoint(nv_dir, out_nv, model_name="Muse-Mini-NVFP4")
        meta, tens = _read_jane_tensors(out_nv)
        assert meta["schema_version"] == 2 and meta["arch_family"] == "dense_hybrid"
        assert meta["tokenizer_type"] == "muse_bpe" and meta["chat_template"] == "muse"
        assert meta["source_format"] == "modelopt_nvfp4"
        assert meta["counts"]["skipped_vision_or_aux"] == 3 + L * 3  # 3 vision + 3*L input_scale
        assert not any("vision" in k for k in tens)
        # Bit-exact dequant parity on fused qkv_gate (0.000000 max abs diff!)
        qkvg_deq = dequant_nvfp4_2d_numpy(
            tens["layers.0.attn.qkv_gate.q4"][2],
            tens["layers.0.attn.qkv_gate.s1"][2],
            tens["layers.0.attn.qkv_gate.s2"][2],
            2 * Cq + 2 * Ckv,
            H,
        )
        assert np.array_equal(qkvg_deq, ref_l0_qkvg_deq), "ModelOpt NVFP4 fused passthrough was NOT bit-exact!"
        # Lock #2 exact FP32 norm verification: per-layer = 1.0f + w, final_norm = standard w (NO +1.0!)
        got_in_norm = np.frombuffer(tens["layers.0.input_layernorm.weight"][2], dtype=np.float32)
        assert np.array_equal(got_in_norm, np.float32(1.0) + ref_l0_in_norm_bf16_f32), "Per-layer norm +1 FP32 mismatch!"
        assert abs(float(got_in_norm[0]) - (1.0 + float(ref_l0_in_norm_bf16_f32[0]))) == 0.0
        got_fnorm = np.frombuffer(tens["final_norm.weight"][2], dtype=np.float32)
        assert np.array_equal(got_fnorm, ref_fnorm_bf16_f32), "final_norm.weight must be STANDARD w (NO +1.0)!"

        # ---- Test 2: Lock #1 negative check — mismatched `weight_scale_2` MUST fail loud! ----
        s0_bad = dict(s0)
        bad_s2 = np.frombuffer(s0["model.language_model.layers.0.self_attn.k_proj.weight_scale_2"][2], dtype=np.float32).copy()
        bad_s2[0] = np.float32(float(bad_s2[0]) * 1.001)
        s0_bad["model.language_model.layers.0.self_attn.k_proj.weight_scale_2"] = ("F32", [1], bad_s2.tobytes())
        write_raw_safetensors(nv_dir / "model-00001-of-00002.safetensors", s0_bad)
        threw = False
        try:
            pack_muse_checkpoint(nv_dir, td_p / "must_fail.jane")
        except ValueError as e:
            threw = "non-identical weight_scale_2" in str(e)
        assert threw, "Mismatched weight_scale_2 in fused group did NOT fail loud!"

        # ---- Test 3: BF16 checkpoint + directional ablation + INT6-g32 lm_head option ----
        bf_dir = td_p / "muse_bf16_mock"
        bf_dir.mkdir()
        (bf_dir / "config.json").write_text(json.dumps(base_cfg), encoding="utf-8")
        (bf_dir / "generation_config.json").write_text(json.dumps(gen_cfg), encoding="utf-8")
        bf_t: dict[str, tuple[str, list[int], bytes]] = {
            "model.language_model.embed_tokens.weight": ("BF16", [V, H], _f32_to_bf16_bytes(emb_f32)),
            "lm_head.weight": ("BF16", [V, H], _f32_to_bf16_bytes(lm_f32)),
            "model.language_model.norm.weight": ("BF16", [H], _f32_to_bf16_bytes(fnorm_f32)),
            "model.vision_tower.patch_embed.weight": ("BF16", [8, 8], _f32_to_bf16_bytes(np.zeros((8, 8), np.float32))),
        }
        for li in range(L):
            lp = f"model.language_model.layers.{li}"
            for nm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
                bf_t[f"{lp}.{nm}.weight"] = ("BF16", [H], _f32_to_bf16_bytes(np.zeros(H, dtype=np.float32)))
            for proj, nr, nc in (
                ("self_attn.q_proj", Cq, H),
                ("self_attn.k_proj", Ckv, H),
                ("self_attn.v_proj", Ckv, H),
                ("self_attn.gate_proj", Cq, H),
                ("self_attn.o_proj", H, Cq),
                ("mlp.gate_proj", I, H),
                ("mlp.up_proj", I, H),
                ("mlp.down_proj", H, I),
            ):
                bf_t[f"{lp}.{proj}.weight"] = ("BF16", [nr, nc], _f32_to_bf16_bytes(rng.standard_normal((nr, nc)).astype(np.float32) * 0.04))
        write_raw_safetensors(bf_dir / "model.safetensors", bf_t)

        # Build mock abliteration_edit.safetensors
        ab_dir_v = rng.standard_normal(H).astype(np.float32)
        ab_dir_v /= np.linalg.norm(ab_dir_v)
        ab_path = td_p / "abliteration_edit.safetensors"
        write_raw_safetensors(ab_path, {"direction": ("F32", [H], ab_dir_v.tobytes())})

        out_bf = td_p / "muse_bf16_ablit.jane"
        pack_muse_checkpoint(bf_dir, out_bf, lm_head_quant="int6_g32", abliteration_edit_path=ab_path)
        meta_bf, tens_bf = _read_jane_tensors(out_bf)
        assert meta_bf["source_format"] == "bf16" and meta_bf["abliterated"] is True
        assert meta_bf["counts"]["abliterated_writers"] == 2 * L
        assert "lm_head.qlo" in tens_bf and "lm_head.qhi" in tens_bf and "lm_head.sc" in tens_bf
        # Verify L0 o_proj is nearly orthogonal to ablation vector `ab_dir_v` after NVFP4 quantization!
        o0_deq = dequant_nvfp4_2d_numpy(
            tens_bf["layers.0.attn.o_proj.q4"][2],
            tens_bf["layers.0.attn.o_proj.s1"][2],
            tens_bf["layers.0.attn.o_proj.s2"][2],
            H,
            Cq,
        )
        proj_norm = float(np.linalg.norm(ab_dir_v @ o0_deq) / (np.linalg.norm(o0_deq) + 1e-12))
        assert proj_norm < 0.05, f"Abliterated o_proj still has strong component along v: {proj_norm}"

    print(
        f"[PASS] pack_muse_jane.py self-test OK in {time.perf_counter() - t0:.2f}s "
        f"(ModelOpt NVFP4 0-loss passthrough + Lock #1 fail-loud + Lock #2 FP32 norms + BF16/abliteration + vision skip)",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack Muse-Glimmer-1.5-30B (ModelOpt NVFP4 or BF16) to canonical .jane v2")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU ModelOpt NVFP4 + BF16 roundtrip self-test")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Input HF checkpoint directory")
    ap.add_argument("--out", type=Path, default=None, help="Output .jane container path")
    ap.add_argument("--name", default="Muse-Glimmer-1.5-30B", help="ModelShape display name in v2 metadata")
    ap.add_argument("--lm-head-quant", choices=["nvfp4", "int6_g32", "bf16"], default="nvfp4")
    ap.add_argument("--embed-quant", choices=["nvfp4", "bf16"], default="nvfp4")
    ap.add_argument("--abliteration-edit", type=Path, default=None, help="Optional abliteration_edit.safetensors")
    ap.add_argument("--abliteration-strength", type=float, default=1.0)
    ap.add_argument("--device", default="cpu", help="Quantization device for BF16 checkpoints (cpu or cuda)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if args.ckpt_dir is None or args.out is None:
        ap.print_help()
        return 2
    pack_muse_checkpoint(
        args.ckpt_dir,
        args.out,
        model_name=args.name,
        lm_head_quant=args.lm_head_quant,
        embed_quant=args.embed_quant,
        device_str=args.device,
        abliteration_edit_path=args.abliteration_edit,
        abliteration_strength=args.abliteration_strength,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
