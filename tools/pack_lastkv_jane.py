#!/usr/bin/env python3
"""4-Model Streaming Cross-Layer KV Sharing (LastKV) `.jane` Packer & Validator
(`tools/pack_lastkv_jane.py`).

Zero-RAM-blowup streaming packer supporting ALL 4 Phylotic flagship architectures:
  - Qwen4 35B         (`<256,  64>`, Hq=16, Hkv=2, QSA layers, 10 -> 1 donor [e.g. L27])
  - Flash-Next 125B   (`<256,  64>`, Hq=24, Hkv=2, QSA layers, 12 -> 1..N donors)
  - Muse 30B          (`<128,   0>`, Hq=32, Hkv=2, 13 GLOBAL_NOPE layers, pure NoPE, nope_dim=128)
  - Mistral 5 Nano 95B(`<256,   0>`, Hq=16, Hkv=1, 8 QSA MQA layers, pure NoPE, per-head)

Ready for BOTH:
  1. Packing `ZefanCai/LastKV-Qwen4-Preview` adapters onto an existing quantized Qwen4 `.jane`.
  2. Packing offline KL/OPD LastKV retrofit batches across all 4 flagship models.

Pure Python + NumPy (zero torch requirement; streams multi-GB `.jane` containers in 4 MiB chunks
with O(1) peak host RAM, atomic temp-file replacement, pre-permutes `mk_nope_hi`/`mv_hi` into
exact zero-repack GPU layouts, and validates every shape, dtype, NaN/Inf bound, and full FNV-1a-64
checksum fail-closed).

Usage:
  python tools/pack_lastkv_jane.py --self-test
  python tools/pack_lastkv_jane.py --base-jane base.jane --alphas lastkv_alphas.safetensors \
      --config config.json --out model_lastkv.jane --verify
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MAGIC_OPTC = b"OPTCv001"
MAGIC_JANE = b"JANEv001"
VALID_MAGICS = (MAGIC_OPTC, MAGIC_JANE)
ALIGN = 256
STREAM_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB bounded streaming buffer
MAX_JANE_TENSORS = 1_000_000

HDR_FMT = "<8sIIQQQQQ"
ENT_FMT = "<128sBBH4IQQQ"
HDR_SIZE = struct.calcsize(HDR_FMT)
ENT_SIZE = struct.calcsize(ENT_FMT)

FMT_BF16 = 0
FMT_FP32 = 1

SUPPORTED_GEOMETRIES: Tuple[Tuple[int, int], ...] = (
    (256, 64),   # Qwen4 35B & Flash-Next 125B (Partial IMRoPE)
    (128, 0),    # Muse 30B (13 GLOBAL_NOPE layers, pure NoPE, nope_dim=128)
    (128, 128),  # Optional full-RoPE D=128 variant
    (256, 0),    # Mistral 5 Nano 95B (Sparse MQA, pure NoPE)
)

VALID_PREV_CHUNK_MODES = ("blend", "sliding_1c", "sliding_1c_blend_1c")
LASTKV_ATTN_LAYER_TYPES = ("QSA", "GLOBAL_NOPE")

KNOWN_BLEND_PARAM_KEYS = frozenset({
    "blend_params.mk_rope_a_hi",
    "blend_params.mk_rope_b_hi",
    "blend_params.mk_rope_a",
    "blend_params.mk_rope_b",
    "blend_params.mk_nope_hi",
    "blend_params.mk_nope",
    "blend_params.mv_hi",
    "blend_params.mv",
    "blend_params.dynq_w1",
    "blend_params.dynq_w3",
    "blend_params.dynq_w2",
    "blend_params.dyno_w1",
    "blend_params.dyno_wq",
    "blend_params.dyno_w2",
    "blend_params.alpha_k",
    "blend_params.alpha_v",
})


def align_up(v: int, a: int = ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def fnv1a_64(data: bytes) -> int:
    """Bit-exact FNV-1a-64 matching C++ `optc::fnv1a_64`."""
    h = 14695981039346656037
    mask = 0xFFFFFFFFFFFFFFFF
    for b in data:
        h ^= b
        h = (h * 1099511628211) & mask
    return h


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even FP32 -> BF16 raw bytes (pure NumPy, bit-exact with PyTorch)."""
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


def bf16_bytes_to_f32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shape).copy()


def permute_xhdual_mk_nope_numpy(arr: np.ndarray, h_kv: int, nope_d: int) -> np.ndarray:
    """Pre-permutes `[H_in*nope_d, H_out*nope_d]` -> `[H_out, nope_d, H_in*nope_d]` for zero-repack LastKV."""
    a = np.asarray(arr, dtype=np.float32)
    exp = (h_kv * nope_d, h_kv * nope_d)
    if a.shape != exp:
        raise ValueError(f"mk_nope_hi shape {a.shape} != expected {exp}")
    return np.ascontiguousarray(
        a.reshape(h_kv, nope_d, h_kv, nope_d)
        .transpose(2, 3, 0, 1)
        .reshape(h_kv, nope_d, h_kv * nope_d)
    )


def permute_xhdual_mv_numpy(arr: np.ndarray, h_kv: int, d_head: int) -> np.ndarray:
    """Pre-permutes `[H_in*D, H_out*D]` -> `[H_out, H_in*D, D]` for zero-repack LastKV."""
    a = np.asarray(arr, dtype=np.float32)
    exp = (h_kv * d_head, h_kv * d_head)
    if a.shape != exp:
        raise ValueError(f"mv_hi shape {a.shape} != expected {exp}")
    return np.ascontiguousarray(
        a.reshape(h_kv, d_head, h_kv, d_head)
        .transpose(2, 0, 1, 3)
        .reshape(h_kv, h_kv * d_head, d_head)
    )


def _parse_hybrid_pattern_layers(pattern: str, moe_top_k: int) -> Tuple[List[str], List[str], List[int]]:
    """Parses NemoChonk hybrid_layer_pattern matching `ModelShape::apply_hybrid_layer_pattern`."""
    layer_types: List[str] = []
    ffn_types: List[str] = []
    top_k: List[int] = []
    for ch in pattern:
        if ch in ("M", "*"):
            layer_types.append("QSA" if ch == "*" else "GDP")
            ffn_types.append("NONE")
            top_k.append(0)
        elif ch == "-":
            if not ffn_types or ffn_types[-1] != "NONE":
                raise ValueError("Invalid hybrid_layer_pattern FFN placement")
            ffn_types[-1] = "DENSE"
            top_k[-1] = 0
        elif ch == "E":
            if not ffn_types or ffn_types[-1] != "NONE":
                raise ValueError("Invalid hybrid_layer_pattern FFN placement")
            ffn_types[-1] = "MOE"
            top_k[-1] = int(moe_top_k)
        else:
            raise ValueError(f"Unknown character '{ch}' in hybrid_layer_pattern")
    return layer_types, ffn_types, top_k


def flagship_model_preset(preset: str) -> Dict[str, Any]:
    """Canonical ModelShape presets matching `include/optc/model_shape.hpp`."""
    key = preset.strip().lower()
    if key in ("qwen4", "qwen4_35b", "qwen4_35b_a3b"):
        return {
            "name": "Qwen4-35B-A3B-LastKV",
            "arch_family": "qwen4_exp",
            "tokenizer_type": "qwen4_bpe",
            "chat_template": "qwen4",
            "n_layers": 40,
            "hidden_size": 2048,
            "vocab_size": 248320,
            "hc_count": 4,
            "hc_lowrank": 256,
            "n_experts": 256,
            "moe_intermediate": 512,
            "shared_intermediate": 512,
            "gdn_k_heads": 16,
            "gdn_v_heads": 32,
            "gdn_head_dim": 128,
            "qsa_q_heads": 16,
            "qsa_kv_heads": 2,
            "qsa_head_dim": 256,
            "idx_n_heads": 4,
            "idx_head_dim": 128,
            "idx_compress_ratio": 4,
            "idx_budget": 2048,
            "rope_rot_dim": 64,
            "rope_theta": 10000000.0,
            "output_gate": "sigmoid",
            "layer_types": ["QSA" if ((i + 1) % 4 == 0) else "GDN" for i in range(40)],
            "layer_top_k": [6 if i < 16 else 4 for i in range(40)],
        }
    if key in ("flash_next", "flash-next", "flash_next_125b"):
        return {
            "name": "Qwen3.8-Flash-Next-125B-LastKV",
            "arch_family": "flash_next_exl3",
            "tokenizer_type": "qwen4_bpe",
            "chat_template": "qwen4",
            "n_layers": 48,
            "hidden_size": 2560,
            "vocab_size": 248320,
            "hc_count": 4,
            "hc_lowrank": 320,
            "n_experts": 512,
            "moe_intermediate": 640,
            "shared_intermediate": 640,
            "gdn_k_heads": 16,
            "gdn_v_heads": 48,
            "gdn_head_dim": 128,
            "qsa_q_heads": 24,
            "qsa_kv_heads": 2,
            "qsa_head_dim": 256,
            "idx_n_heads": 4,
            "idx_head_dim": 128,
            "idx_compress_ratio": 4,
            "idx_budget": 2048,
            "rope_rot_dim": 64,
            "rope_theta": 10000000.0,
            "output_gate": "sigmoid",
            "layer_types": ["QSA" if ((i + 1) % 4 == 0) else "GDN" for i in range(48)],
            "layer_top_k": [10] * 48,
        }
    if key in ("muse", "muse_30b", "muse_glimmer_30b"):
        return {
            "name": "Muse-Glimmer-1.5-30B-LastKV",
            "arch_family": "dense_hybrid",
            "tokenizer_type": "muse_bpe",
            "chat_template": "muse",
            "n_layers": 52,
            "hidden_size": 6656,
            "vocab_size": 202048,
            "hc_count": 1,
            "hc_lowrank": 0,
            "n_experts": 0,
            "dense_intermediate": 19968,
            "qsa_q_heads": 32,
            "qsa_kv_heads": 2,
            "qsa_head_dim": 128,
            "swa_window": 2048,
            "idx_n_heads": 0,
            "idx_head_dim": 0,
            "idx_compress_ratio": 0,
            "idx_budget": 0,
            "rope_rot_dim": 128,  # SWA RoPE; GLOBAL_NOPE LastKV effective rope_rot == 0!
            "rope_theta": 500000.0,
            "output_gate": "sigmoid",
            "qk_norm_scaleless": True,
            "qk_scale_factor": 3.87,
            "layer_types": ["GLOBAL_NOPE" if ((i + 1) % 4 == 0) else "SWA" for i in range(52)],
            "layer_top_k": [0] * 52,
        }
    if key in ("nano", "nemochonk", "nemochonk_nano_95b"):
        pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        layer_types, ffn_types, top_k = _parse_hybrid_pattern_layers(pattern, moe_top_k=10)
        return {
            "name": "NemoChonk-Nano-95B-A7B-LastKV",
            "arch_family": "nemochonk_latent_moe",
            "tokenizer_type": "tekken",
            "chat_template": "mistral_tekken",
            "n_layers": len(layer_types),
            "hidden_size": 3072,
            "vocab_size": 262144,
            "hc_count": 3,
            "hc_lowrank": 0,
            "n_experts": 512,
            "moe_intermediate": 4096,
            "shared_intermediate": 4096,
            "dense_intermediate": 12288,
            "moe_latent_dim": 768,
            "qsa_q_heads": 16,
            "qsa_kv_heads": 1,
            "qsa_head_dim": 256,
            "idx_n_heads": 4,
            "idx_head_dim": 128,
            "idx_compress_ratio": 1,
            "idx_budget": 2048,
            "rope_rot_dim": 0,
            "rope_theta": 10000.0,
            "hybrid_layer_pattern": pattern,
            "layer_types": layer_types,
            "layer_ffn_types": ffn_types,
            "layer_top_k": top_k,
        }
    raise ValueError(f"Unknown flagship preset '{preset}' (expected: qwen4, flash_next, muse, nano)")


def effective_lastkv_rope_dim(model_shape: Dict[str, Any], lastkv: Dict[str, Any]) -> int:
    """Matches `ModelShape::lastkv_effective_rope_rot_dim()`:
    GLOBAL_NOPE donor/consumer layers (Muse 30B) use rope_rot == 0 even when SWA uses rope_rot_dim == 128."""
    layer_types = list(model_shape.get("layer_types", []))
    donors = [int(d) for d in lastkv.get("donor_layers", [])]
    if donors and 0 <= donors[0] < len(layer_types) and layer_types[donors[0]] == "GLOBAL_NOPE":
        return 0
    return int(model_shape.get("rope_rot_dim", 64))


def extract_lastkv_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Extracts & normalizes canonical `.jane` v2 `lastkv` dict from HF `config.json` or standalone JSON."""
    if not isinstance(cfg, dict):
        raise ValueError("LastKV config must be a JSON object")
    if "lastkv" in cfg and isinstance(cfg["lastkv"], dict):
        lk = cfg["lastkv"]
        donors = lk.get("donor_layers")
        c2d = lk.get("consumer_to_donor")
        if not donors or not isinstance(c2d, dict) or len(c2d) == 0:
            raise ValueError("lastkv block must specify non-empty donor_layers and consumer_to_donor")
        return {
            "enabled": True,
            "chunk_size": int(lk.get("chunk_size", 0) or 0),
            "sink_tokens": int(lk.get("sink_tokens", 0) or 0),
            "prev_chunk_mode": str(lk.get("prev_chunk_mode", "sliding_1c") or "sliding_1c"),
            "keep_own_indexer": bool(lk.get("keep_own_indexer", True)),
            "use_cross_head_dual_donor": bool(lk.get("use_cross_head_dual_donor", False)),
            "use_dyn_adapter": bool(lk.get("use_dyn_adapter", False)),
            "dyn_rank": int(lk.get("dyn_rank", 0) or 0),
            "donor_layers": sorted(int(x) for x in donors),
            "consumer_to_donor": {str(int(k)): int(v) for k, v in sorted(c2d.items(), key=lambda kv: int(kv[0]))},
        }
    tc = cfg.get("text_config", cfg)
    if not isinstance(tc, dict):
        raise ValueError("HF config text_config must be an object")
    donors = tc.get("lastkv_donor_layers")
    c2d = tc.get("lastkv_consumer_to_donor")
    if not donors or not isinstance(c2d, dict) or len(c2d) == 0:
        raise ValueError("Config missing lastkv_donor_layers / lastkv_consumer_to_donor")
    return {
        "enabled": True,
        "chunk_size": int(tc.get("lastkv_chunk_size", 0) or 0),
        "sink_tokens": int(tc.get("lastkv_sink_tokens", 0) or 0),
        "prev_chunk_mode": str(tc.get("lastkv_prev_chunk_mode", "sliding_1c") or "sliding_1c"),
        "keep_own_indexer": bool(tc.get("lastkv_keep_own_indexer", True)),
        "use_cross_head_dual_donor": bool(tc.get("lastkv_use_cross_head_dual_donor", False)),
        "use_dyn_adapter": bool(tc.get("lastkv_use_dyn_adapter", False)),
        "dyn_rank": int(tc.get("lastkv_dyn_rank", 0) or 0),
        "donor_layers": sorted(int(x) for x in donors),
        "consumer_to_donor": {str(int(k)): int(v) for k, v in sorted(c2d.items(), key=lambda kv: int(kv[0]))},
    }


def validate_lastkv_config(model_shape: Dict[str, Any], lastkv: Dict[str, Any]) -> None:
    """Fail-closed validation matching `include/optc/model_shape.hpp` & `include/optc/lastkv_adapter.hpp`."""
    if not lastkv.get("enabled", False):
        raise ValueError("lastkv.enabled must be True")
    n_layers = int(model_shape["n_layers"])
    d_head = int(model_shape["qsa_head_dim"])
    h_q = int(model_shape["qsa_q_heads"])
    h_kv = int(model_shape["qsa_kv_heads"])
    idx_heads = int(model_shape.get("idx_n_heads", 0))
    layer_types = list(model_shape.get("layer_types", []))
    if len(layer_types) != n_layers:
        raise ValueError(f"model_shape.layer_types length {len(layer_types)} != n_layers {n_layers}")

    donors = [int(d) for d in lastkv.get("donor_layers", [])]
    if not donors:
        raise ValueError("donor_layers must not be empty")
    if len(set(donors)) != len(donors):
        raise ValueError(f"donor_layers contains duplicate entries: {donors}")
    donor_set = set(donors)
    donor_types = set()
    for d in donors:
        if d < 0 or d >= n_layers or layer_types[d] not in LASTKV_ATTN_LAYER_TYPES:
            raise ValueError(f"Donor layer {d} must be a valid QSA or GLOBAL_NOPE layer")
        donor_types.add(layer_types[d])
    if len(donor_types) > 1:
        raise ValueError(f"donor_layers cannot mix QSA and GLOBAL_NOPE layer types: {donor_types}")

    rope_d = effective_lastkv_rope_dim(model_shape, lastkv)
    if (d_head, rope_d) not in SUPPORTED_GEOMETRIES:
        raise ValueError(
            f"Unsupported LastKV (qsa_head_dim, eff_rope_rot)=({d_head}, {rope_d}); "
            f"expected one of {SUPPORTED_GEOMETRIES}"
        )
    if h_q <= 0 or h_kv <= 0 or (h_q % h_kv) != 0:
        raise ValueError(f"qsa_q_heads ({h_q}) must be divisible by qsa_kv_heads ({h_kv})")

    chunk_size = int(lastkv.get("chunk_size", 0))
    sink_tokens = int(lastkv.get("sink_tokens", 0))
    mode = str(lastkv.get("prev_chunk_mode", "sliding_1c"))
    keep_idx = bool(lastkv.get("keep_own_indexer", True))
    xhdual = bool(lastkv.get("use_cross_head_dual_donor", False))
    use_dyn = bool(lastkv.get("use_dyn_adapter", False))
    dyn_rank = int(lastkv.get("dyn_rank", 0))
    nope_d = d_head - rope_d

    if chunk_size < 0 or sink_tokens < 0:
        raise ValueError("chunk_size and sink_tokens must be >= 0")
    if chunk_size == 0 and sink_tokens > 0:
        raise ValueError("sink_tokens > 0 requires chunk_size > 0")
    if mode not in VALID_PREV_CHUNK_MODES:
        raise ValueError(f"Invalid prev_chunk_mode '{mode}'; expected one of {VALID_PREV_CHUNK_MODES}")
    if idx_heads > 0 and not keep_idx:
        raise ValueError("keep_own_indexer must be True when model has an indexer (idx_n_heads > 0)")
    if dyn_rank < 0 or dyn_rank > 256:
        raise ValueError(f"dyn_rank ({dyn_rank}) must be in [0, 256]")
    if use_dyn and dyn_rank <= 0:
        raise ValueError("use_dyn_adapter requires dyn_rank > 0")
    if use_dyn and not xhdual:
        raise ValueError("use_dyn_adapter requires use_cross_head_dual_donor == True")
    if use_dyn and nope_d <= 0:
        raise ValueError("use_dyn_adapter requires nope_dim = qsa_head_dim - eff_rope_rot > 0")
    if xhdual and h_kv != 2:
        raise ValueError(f"use_cross_head_dual_donor requires qsa_kv_heads == 2, got {h_kv}")

    c2d_raw = lastkv.get("consumer_to_donor", {})
    if not isinstance(c2d_raw, dict) or not c2d_raw:
        raise ValueError("consumer_to_donor must be a non-empty mapping")
    pure_donor = (chunk_size == 0 and sink_tokens == 0)
    seen_c: set[int] = set()
    for ck, dv in c2d_raw.items():
        c = int(ck)
        d = int(dv)
        if c in seen_c:
            raise ValueError(f"Duplicate consumer layer {c}")
        seen_c.add(c)
        if c < 0 or c >= n_layers or layer_types[c] not in LASTKV_ATTN_LAYER_TYPES:
            raise ValueError(f"Consumer layer {c} must be a valid QSA or GLOBAL_NOPE layer")
        if c in donor_set:
            raise ValueError(f"Layer {c} cannot be both donor and consumer")
        if d not in donor_set:
            raise ValueError(f"Consumer layer {c} references non-donor layer {d}")
        if layer_types[c] != layer_types[d]:
            raise ValueError(f"Consumer layer {c} ({layer_types[c]}) and donor {d} ({layer_types[d]}) must match type")
        if pure_donor and d > c:
            raise ValueError(f"Pure-donor consumer layer {c} cannot precede its donor layer {d}")


def expected_consumer_tensor_specs(
    model_shape: Dict[str, Any], lastkv: Dict[str, Any], layer_idx: int
) -> List[Tuple[str, int, Tuple[int, ...], bool]]:
    """Returns `(tensor_name, fmt, shape, required)` matching `include/optc/lastkv_adapter.hpp`."""
    d_head = int(model_shape["qsa_head_dim"])
    rope_d = effective_lastkv_rope_dim(model_shape, lastkv)
    nope_d = d_head - rope_d
    h_q = int(model_shape["qsa_q_heads"])
    h_kv = int(model_shape["qsa_kv_heads"])
    xhdual = bool(lastkv.get("use_cross_head_dual_donor", False))
    use_dyn = bool(lastkv.get("use_dyn_adapter", False))
    r_dyn = int(lastkv.get("dyn_rank", 0))
    mode = str(lastkv.get("prev_chunk_mode", "sliding_1c"))
    lkp = f"layers.{layer_idx}.qsa.lastkv."

    specs: List[Tuple[str, int, Tuple[int, ...], bool]] = []
    if xhdual:
        if rope_d > 0:
            specs.append((lkp + "mk_rope_a", FMT_FP32, (h_kv, h_kv, rope_d // 2), True))
            specs.append((lkp + "mk_rope_b", FMT_FP32, (h_kv, h_kv, rope_d // 2), True))
        if nope_d > 0:
            specs.append((lkp + "mk_nope", FMT_BF16, (h_kv, nope_d, h_kv * nope_d), True))
        specs.append((lkp + "mv", FMT_BF16, (h_kv, h_kv * d_head, d_head), True))
        if use_dyn:
            specs.append((lkp + "dynq_w1", FMT_BF16, (h_q, nope_d, r_dyn), True))
            specs.append((lkp + "dynq_w3", FMT_BF16, (h_q, nope_d, r_dyn), True))
            specs.append((lkp + "dynq_w2", FMT_BF16, (h_q, r_dyn, h_kv * nope_d), True))
            specs.append((lkp + "dyno_w1", FMT_BF16, (h_q, h_kv * d_head, r_dyn), True))
            specs.append((lkp + "dyno_wq", FMT_BF16, (h_q, nope_d, r_dyn), True))
            specs.append((lkp + "dyno_w2", FMT_BF16, (h_q, r_dyn, d_head), True))
    else:
        specs.append((lkp + "mk_nope", FMT_BF16, (h_kv, d_head, d_head), True))
        specs.append((lkp + "mv", FMT_BF16, (h_kv, d_head, d_head), True))

    need_alphas = (mode != "sliding_1c")
    specs.append((lkp + "alpha_k", FMT_FP32, (h_kv,), need_alphas))
    specs.append((lkp + "alpha_v", FMT_FP32, (h_kv,), need_alphas))
    return specs


def _check_finite(name: str, arr: np.ndarray) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"LastKV tensor '{name}' contains NaN or Inf")


def load_alphas_streaming(path: Path) -> Dict[str, np.ndarray]:
    """Reads LastKV adapter tensors from `.safetensors` (pure Python+NumPy streaming) or `.npz`."""
    suf = path.suffix.lower()
    if suf == ".npz":
        z = np.load(str(path), allow_pickle=False)
        return {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
    if suf == ".safetensors":
        file_size = path.stat().st_size
        if file_size < 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        with path.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len == 0 or hdr_len > min(64 * 1024 * 1024, file_size - 8):
                raise ValueError(f"Invalid safetensors header length {hdr_len} in {path}")
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len
            out: Dict[str, np.ndarray] = {}
            for k, info in hdr.items():
                if k == "__metadata__":
                    continue
                dt = str(info["dtype"]).upper()
                shp = tuple(int(d) for d in info["shape"])
                off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                if off0 < 0 or off1 < off0 or data_base + off1 > file_size:
                    raise ValueError(f"Invalid data_offsets [{off0}, {off1}] for '{k}'")
                f.seek(data_base + off0)
                raw = f.read(off1 - off0)
                if len(raw) != (off1 - off0):
                    raise ValueError(f"Truncated payload for '{k}'")
                if dt == "F32":
                    arr = np.frombuffer(raw, dtype=np.float32).reshape(shp).copy()
                elif dt == "F16":
                    arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shp)
                elif dt == "BF16":
                    arr = bf16_bytes_to_f32(raw, shp)
                else:
                    raise ValueError(f"Unsupported dtype '{dt}' for '{k}'")
                out[k] = arr
            return out
    raise ValueError(f"Unsupported alphas file format '{path.suffix}' (expected .safetensors or .npz)")


def build_packed_lastkv_tensors(
    model_shape: Dict[str, Any],
    lastkv: Dict[str, Any],
    alphas: Dict[str, np.ndarray],
    alpha_k_cfg: Optional[Dict[str, Sequence[float]]] = None,
    alpha_v_cfg: Optional[Dict[str, Sequence[float]]] = None,
) -> List[Tuple[str, int, List[int], bytes]]:
    """Validates and packs all consumer-layer LastKV tensors into zero-repack GPU layouts.

    Supports BOTH:
      - Stacked `blend_params.*` format (`[n_consumers, ...]`, matching `ZefanCai/LastKV-Qwen4-Preview`)
      - Per-layer `layers.{c}.qsa.lastkv.*` format (direct per-layer export from offline KL/OPD runs)
    """
    validate_lastkv_config(model_shape, lastkv)

    # Reject unknown blend_params.* keys fail-closed
    for k in alphas.keys():
        if k.startswith("blend_params.") and k not in KNOWN_BLEND_PARAM_KEYS:
            raise ValueError(f"Unrecognized LastKV blend_params tensor key: '{k}'")

    d_head = int(model_shape["qsa_head_dim"])
    rope_d = effective_lastkv_rope_dim(model_shape, lastkv)
    nope_d = d_head - rope_d
    h_q = int(model_shape["qsa_q_heads"])
    h_kv = int(model_shape["qsa_kv_heads"])
    xhdual = bool(lastkv.get("use_cross_head_dual_donor", False))
    use_dyn = bool(lastkv.get("use_dyn_adapter", False))
    r_dyn = int(lastkv.get("dyn_rank", 0))
    mode = str(lastkv.get("prev_chunk_mode", "sliding_1c"))

    sorted_c = sorted(int(k) for k in lastkv["consumer_to_donor"].keys())
    n_cons = len(sorted_c)
    ak_map = {str(int(k)): v for k, v in (alpha_k_cfg or {}).items()}
    av_map = {str(int(k)): v for k, v in (alpha_v_cfg or {}).items()}

    def _get_tensor(li: int, ci: int, stacked_key: str, per_layer_suffix: str, exp_slice_shape: Tuple[int, ...]) -> np.ndarray:
        pl_key = f"layers.{li}.qsa.lastkv.{per_layer_suffix}"
        if pl_key in alphas:
            t = np.asarray(alphas[pl_key], dtype=np.float32)
            if t.shape != exp_slice_shape:
                raise ValueError(f"LastKV L{li}: '{pl_key}' shape {t.shape} != expected {exp_slice_shape}")
            _check_finite(pl_key, t)
            return t
        if stacked_key in alphas:
            t = np.asarray(alphas[stacked_key], dtype=np.float32)
            exp_full = (n_cons,) + exp_slice_shape
            if t.shape != exp_full:
                raise ValueError(f"LastKV L{li}: '{stacked_key}' shape {t.shape} != expected {exp_full}")
            sl = t[ci]
            _check_finite(f"{stacked_key}[{ci}]", sl)
            return sl
        raise ValueError(f"LastKV L{li}: missing required tensor '{stacked_key}' or '{pl_key}'")

    packed: List[Tuple[str, int, List[int], bytes]] = []
    for ci, li in enumerate(sorted_c):
        lkp = f"layers.{li}.qsa.lastkv."
        if xhdual:
            if rope_d > 0:
                ra = _get_tensor(li, ci, "blend_params.mk_rope_a_hi", "mk_rope_a", (h_kv, h_kv, rope_d // 2))
                rb = _get_tensor(li, ci, "blend_params.mk_rope_b_hi", "mk_rope_b", (h_kv, h_kv, rope_d // 2))
                packed.append((lkp + "mk_rope_a", FMT_FP32, list(ra.shape), np.ascontiguousarray(ra, dtype=np.float32).tobytes()))
                packed.append((lkp + "mk_rope_b", FMT_FP32, list(rb.shape), np.ascontiguousarray(rb, dtype=np.float32).tobytes()))
            else:
                if ("blend_params.mk_rope_a_hi" in alphas or f"{lkp}mk_rope_a" in alphas or
                        "blend_params.mk_rope_b_hi" in alphas or f"{lkp}mk_rope_b" in alphas):
                    raise ValueError(f"LastKV NoPE L{li}: mk_rope_a/mk_rope_b must not be provided when eff_rope_rot == 0")

            if nope_d > 0:
                pl_pre = f"{lkp}mk_nope"
                if pl_pre in alphas and tuple(alphas[pl_pre].shape) == (h_kv, nope_d, h_kv * nope_d):
                    mkn = np.asarray(alphas[pl_pre], dtype=np.float32)
                    _check_finite(pl_pre, mkn)
                else:
                    raw_mkn = _get_tensor(li, ci, "blend_params.mk_nope_hi", "mk_nope_hi", (h_kv * nope_d, h_kv * nope_d))
                    mkn = permute_xhdual_mk_nope_numpy(raw_mkn, h_kv=h_kv, nope_d=nope_d)
                packed.append((lkp + "mk_nope", FMT_BF16, list(mkn.shape), f32_to_bf16_bytes(mkn)))

            pl_mv = f"{lkp}mv"
            if pl_mv in alphas and tuple(alphas[pl_mv].shape) == (h_kv, h_kv * d_head, d_head):
                mv = np.asarray(alphas[pl_mv], dtype=np.float32)
                _check_finite(pl_mv, mv)
            else:
                raw_mv = _get_tensor(li, ci, "blend_params.mv_hi", "mv_hi", (h_kv * d_head, h_kv * d_head))
                mv = permute_xhdual_mv_numpy(raw_mv, h_kv=h_kv, d_head=d_head)
            packed.append((lkp + "mv", FMT_BF16, list(mv.shape), f32_to_bf16_bytes(mv)))

            if use_dyn:
                dyn_specs = (
                    ("dynq_w1", (h_q, nope_d, r_dyn)),
                    ("dynq_w3", (h_q, nope_d, r_dyn)),
                    ("dynq_w2", (h_q, r_dyn, h_kv * nope_d)),
                    ("dyno_w1", (h_q, h_kv * d_head, r_dyn)),
                    ("dyno_wq", (h_q, nope_d, r_dyn)),
                    ("dyno_w2", (h_q, r_dyn, d_head)),
                )
                for dn, dshape in dyn_specs:
                    dt = _get_tensor(li, ci, f"blend_params.{dn}", dn, dshape)
                    packed.append((lkp + dn, FMT_BF16, list(dt.shape), f32_to_bf16_bytes(dt)))
        else:
            if ("blend_params.mk_rope_a" in alphas or "blend_params.mk_rope_b" in alphas or
                    f"{lkp}mk_rope_a" in alphas or f"{lkp}mk_rope_b" in alphas):
                raise ValueError(f"LastKV per-head L{li}: mk_rope_a/mk_rope_b unsupported when use_cross_head_dual_donor=False")
            mkn = _get_tensor(li, ci, "blend_params.mk_nope", "mk_nope", (h_kv, d_head, d_head))
            mv = _get_tensor(li, ci, "blend_params.mv", "mv", (h_kv, d_head, d_head))
            packed.append((lkp + "mk_nope", FMT_BF16, list(mkn.shape), f32_to_bf16_bytes(mkn)))
            packed.append((lkp + "mv", FMT_BF16, list(mv.shape), f32_to_bf16_bytes(mv)))

        for aname, amap in (("alpha_k", ak_map), ("alpha_v", av_map)):
            pl_a = f"{lkp}{aname}"
            arr_a: Optional[np.ndarray] = None
            if pl_a in alphas:
                arr_a = np.asarray(alphas[pl_a], dtype=np.float32)
            elif f"blend_params.{aname}" in alphas:
                st_a = np.asarray(alphas[f"blend_params.{aname}"], dtype=np.float32)
                if st_a.shape != (n_cons, h_kv):
                    raise ValueError(f"LastKV L{li}: blend_params.{aname} shape {st_a.shape} != {(n_cons, h_kv)}")
                arr_a = st_a[ci]
            elif str(li) in amap:
                arr_a = np.asarray(amap[str(li)], dtype=np.float32)
            if arr_a is None:
                if mode != "sliding_1c":
                    raise ValueError(f"LastKV L{li}: missing required {aname} for prev_chunk_mode='{mode}'")
            else:
                if arr_a.shape != (h_kv,):
                    raise ValueError(f"LastKV L{li}: {aname} shape {arr_a.shape} != ({h_kv},)")
                _check_finite(f"{lkp}{aname}", arr_a)
                packed.append((lkp + aname, FMT_FP32, [h_kv], np.ascontiguousarray(arr_a, dtype=np.float32).tobytes()))

    return packed


def read_jane_index(path: Path) -> Tuple[bytes, Dict[str, Any], List[Dict[str, Any]]]:
    """Reads ONLY header, metadata JSON, and directory entries from a `.jane`/`.optc` container (O(1) RAM)."""
    file_size = path.stat().st_size
    if file_size < HDR_SIZE:
        raise ValueError(f"Container too small ({file_size} B): {path}")
    with path.open("rb") as f:
        magic, ver, n_tens, dir_off, data_off, meta_off, meta_bytes, total_bytes = struct.unpack(
            HDR_FMT, f.read(HDR_SIZE)
        )
        if magic not in VALID_MAGICS or ver != 1:
            raise ValueError(f"Invalid container magic={magic!r} ver={ver} in {path}")
        if total_bytes != file_size:
            raise ValueError(f"Container size mismatch: header={total_bytes}, actual={file_size}")
        if n_tens > MAX_JANE_TENSORS:
            raise ValueError(f"Excessive tensor count {n_tens} in {path}")
        if meta_bytes == 0 or meta_off < HDR_SIZE or meta_off + meta_bytes > file_size:
            raise ValueError(f"Invalid metadata range [{meta_off}, {meta_off + meta_bytes}) in {path}")
        if dir_off < HDR_SIZE or dir_off + n_tens * ENT_SIZE > file_size:
            raise ValueError(f"Invalid directory range [{dir_off}, {dir_off + n_tens * ENT_SIZE}) in {path}")
        if data_off > file_size:
            raise ValueError(f"Invalid data_off {data_off} > {file_size} in {path}")

        f.seek(meta_off)
        meta = json.loads(f.read(meta_bytes).decode("utf-8"))
        f.seek(dir_off)
        entries: List[Dict[str, Any]] = []
        seen_names: set[str] = set()
        for idx in range(n_tens):
            raw_ent = f.read(ENT_SIZE)
            if len(raw_ent) != ENT_SIZE:
                raise ValueError(f"Truncated directory entry #{idx} in {path}")
            name_b, fmt, ndim, _rsv, s0, s1, s2, s3, off, nbytes, chk = struct.unpack(ENT_FMT, raw_ent)
            if ndim < 1 or ndim > 4:
                raise ValueError(f"Invalid ndim={ndim} at entry #{idx} in {path}")
            if off + nbytes > file_size:
                raise ValueError(f"Entry #{idx} range [{off}, {off + nbytes}) exceeds file_size {file_size}")
            name = name_b.split(b"\x00", 1)[0].decode("utf-8")
            if not name or name in seen_names:
                raise ValueError(f"Empty or duplicate tensor name '{name}' at entry #{idx} in {path}")
            seen_names.add(name)
            shape = [s0, s1, s2, s3][:ndim]
            entries.append({
                "name": name,
                "fmt": int(fmt),
                "shape": shape,
                "offset": int(off),
                "nbytes": int(nbytes),
                "checksum": int(chk),
            })
        return magic, meta, entries


def stream_retrofit_lastkv_jane(
    base_jane: Path,
    out_jane: Path,
    lastkv_cfg: Dict[str, Any],
    alphas: Dict[str, np.ndarray],
    alpha_k_cfg: Optional[Dict[str, Sequence[float]]] = None,
    alpha_v_cfg: Optional[Dict[str, Sequence[float]]] = None,
    preset_override: Optional[str] = None,
    chunk_bytes: int = STREAM_CHUNK_BYTES,
) -> Dict[str, Any]:
    """Streams an existing `.jane` container verbatim in `chunk_bytes` slices (ZERO RAM blowup!),
    appends pre-permuted LastKV adapter tensors with full FNV-1a-64 checksums, updates v2
    `model_shape.lastkv` metadata, and commits atomically via temp-file + `os.replace`."""
    if chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be > 0, got {chunk_bytes}")
    if base_jane.resolve() == out_jane.resolve():
        raise ValueError("out_jane must not point to the same file as base_jane (refusing destructive in-place overwrite)")

    magic, meta, base_entries = read_jane_index(base_jane)
    if "model_shape" in meta and isinstance(meta["model_shape"], dict):
        ms = dict(meta["model_shape"])
    elif preset_override:
        ms = flagship_model_preset(preset_override)
    else:
        raise ValueError("Base .jane missing v2 model_shape metadata; pass --preset")

    # Strip any prior LastKV adapter tensors so re-retrofitting is idempotent
    kept_entries = [e for e in base_entries if ".qsa.lastkv." not in e["name"]]
    new_tensors = build_packed_lastkv_tensors(ms, lastkv_cfg, alphas, alpha_k_cfg, alpha_v_cfg)

    new_ms = dict(ms)
    new_ms["lastkv"] = dict(lastkv_cfg)
    new_meta = dict(meta)
    new_meta["schema_version"] = max(2, int(new_meta.get("schema_version", 2)))
    new_meta["model_shape"] = new_ms
    meta_bytes = json.dumps(new_meta, separators=(",", ":")).encode("utf-8")

    total_items = len(kept_entries) + len(new_tensors)
    meta_off = align_up(HDR_SIZE)
    dir_off = align_up(meta_off + len(meta_bytes))
    data_off = align_up(dir_off + ENT_SIZE * total_items)

    out_entries: List[Tuple[str, int, List[int], int, int, int]] = []
    cursor = data_off
    for e in kept_entries:
        off = cursor
        cursor = align_up(cursor + e["nbytes"])
        out_entries.append((e["name"], e["fmt"], e["shape"], off, e["nbytes"], e["checksum"]))

    new_offsets: List[int] = []
    for name, fmt, shape, raw in new_tensors:
        off = cursor
        nbytes = len(raw)
        # ALWAYS compute full FNV-1a-64 checksum on packed LastKV adapter tensors (incl. >2 MB Flash-Next DynQ/O!)
        chk = fnv1a_64(raw)
        cursor = align_up(cursor + nbytes)
        new_offsets.append(off)
        out_entries.append((name, fmt, shape, off, nbytes, chk))
    total_bytes = cursor

    out_jane.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_jane.with_name(f"{out_jane.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with base_jane.open("rb") as src_f, tmp_path.open("wb") as dst_f:
            dst_f.write(struct.pack(HDR_FMT, magic, 1, total_items, dir_off, data_off, meta_off, len(meta_bytes), total_bytes))
            dst_f.write(b"\x00" * (meta_off - dst_f.tell()))
            dst_f.write(meta_bytes)
            dst_f.write(b"\x00" * (dir_off - dst_f.tell()))
            for name, fmt, shape, off, nbytes, chk in out_entries:
                name_b = name.encode("utf-8")
                if len(name_b) >= 128:
                    raise ValueError(f"Tensor name exceeds 127 bytes: {name}")
                sh4 = (list(shape) + [0, 0, 0, 0])[:4]
                dst_f.write(struct.pack(ENT_FMT, name_b.ljust(128, b"\x00"), fmt, len(shape), 0, sh4[0], sh4[1], sh4[2], sh4[3], off, nbytes, chk))
            dst_f.write(b"\x00" * (data_off - dst_f.tell()))

            for e, (_, _, _, dst_off, _, _) in zip(kept_entries, out_entries[:len(kept_entries)]):
                if dst_f.tell() < dst_off:
                    dst_f.write(b"\x00" * (dst_off - dst_f.tell()))
                src_f.seek(e["offset"])
                rem = e["nbytes"]
                while rem > 0:
                    blk = src_f.read(min(chunk_bytes, rem))
                    if not blk:
                        raise IOError(f"Unexpected EOF streaming tensor '{e['name']}' from {base_jane}")
                    dst_f.write(blk)
                    rem -= len(blk)

            for (_, _, _, raw), dst_off in zip(new_tensors, new_offsets):
                if dst_f.tell() < dst_off:
                    dst_f.write(b"\x00" * (dst_off - dst_f.tell()))
                dst_f.write(raw)

            if dst_f.tell() < total_bytes:
                dst_f.write(b"\x00" * (total_bytes - dst_f.tell()))
        os.replace(tmp_path, out_jane)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise

    return {
        "out_jane": str(out_jane),
        "total_bytes": total_bytes,
        "base_tensors_streamed": len(kept_entries),
        "lastkv_tensors_added": len(new_tensors),
        "donors": list(lastkv_cfg["donor_layers"]),
        "consumers": len(lastkv_cfg["consumer_to_donor"]),
    }


def write_sidecar_lastkv_jane(
    out_jane: Path,
    model_shape: Dict[str, Any],
    lastkv_cfg: Dict[str, Any],
    alphas: Dict[str, np.ndarray],
    alpha_k_cfg: Optional[Dict[str, Sequence[float]]] = None,
    alpha_v_cfg: Optional[Dict[str, Sequence[float]]] = None,
    magic: bytes = MAGIC_JANE,
) -> Dict[str, Any]:
    """Writes a standalone compact `.jane` containing only LastKV adapters + v2 `model_shape.lastkv`."""
    new_tensors = build_packed_lastkv_tensors(model_shape, lastkv_cfg, alphas, alpha_k_cfg, alpha_v_cfg)
    new_ms = dict(model_shape)
    new_ms["lastkv"] = dict(lastkv_cfg)
    meta = {
        "arch": str(model_shape.get("arch_family", "qwen4_exp")),
        "optc_version": 1,
        "schema_version": 2,
        "arch_family": str(model_shape.get("arch_family", "qwen4_exp")),
        "tokenizer_type": str(model_shape.get("tokenizer_type", "qwen4_bpe")),
        "chat_template": str(model_shape.get("chat_template", "qwen4")),
        "n_layers": int(model_shape["n_layers"]),
        "hidden_size": int(model_shape["hidden_size"]),
        "vocab_size": int(model_shape["vocab_size"]),
        "model_shape": new_ms,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    meta_off = align_up(HDR_SIZE)
    dir_off = align_up(meta_off + len(meta_bytes))
    data_off = align_up(dir_off + ENT_SIZE * len(new_tensors))

    cursor = data_off
    entries: List[Tuple[str, int, List[int], int, int, int, bytes]] = []
    for name, fmt, shape, raw in new_tensors:
        name_b = name.encode("utf-8")
        if len(name_b) >= 128:
            raise ValueError(f"Tensor name exceeds 127 bytes: {name}")
        off = cursor
        nbytes = len(raw)
        chk = fnv1a_64(raw)
        cursor = align_up(cursor + nbytes)
        entries.append((name, fmt, shape, off, nbytes, chk, raw))
    total_bytes = cursor

    out_jane.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_jane.with_name(f"{out_jane.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with tmp_path.open("wb") as f:
            f.write(struct.pack(HDR_FMT, magic, 1, len(entries), dir_off, data_off, meta_off, len(meta_bytes), total_bytes))
            f.write(b"\x00" * (meta_off - f.tell()))
            f.write(meta_bytes)
            f.write(b"\x00" * (dir_off - f.tell()))
            for name, fmt, shape, off, nbytes, chk, _ in entries:
                sh4 = (list(shape) + [0, 0, 0, 0])[:4]
                f.write(struct.pack(ENT_FMT, name.encode("utf-8").ljust(128, b"\x00"), fmt, len(shape), 0, sh4[0], sh4[1], sh4[2], sh4[3], off, nbytes, chk))
            f.write(b"\x00" * (data_off - f.tell()))
            for _, _, _, off, _, _, raw in entries:
                if f.tell() < off:
                    f.write(b"\x00" * (off - f.tell()))
                f.write(raw)
            if f.tell() < total_bytes:
                f.write(b"\x00" * (total_bytes - f.tell()))
        os.replace(tmp_path, out_jane)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return {
        "out_jane": str(out_jane),
        "total_bytes": total_bytes,
        "lastkv_tensors_added": len(entries),
    }


def verify_lastkv_jane(path: Path, verify_checksums: bool = True) -> Dict[str, Any]:
    """Fail-closed verifier checking `.jane` v2 `lastkv` metadata, all consumer tensors, shapes, and FNV-1a-64."""
    magic, meta, entries = read_jane_index(path)
    ms = meta.get("model_shape")
    if not isinstance(ms, dict) or not isinstance(ms.get("lastkv"), dict):
        raise ValueError(f"{path}: missing v2 model_shape.lastkv metadata")
    lkv = ms["lastkv"]
    validate_lastkv_config(ms, lkv)

    by_name = {e["name"]: e for e in entries}
    checked = 0
    with path.open("rb") as f:
        for ck in sorted(int(k) for k in lkv["consumer_to_donor"].keys()):
            specs = expected_consumer_tensor_specs(ms, lkv, ck)
            for name, fmt, shp, req in specs:
                if name not in by_name:
                    if req:
                        raise ValueError(f"{path}: missing required LastKV tensor '{name}'")
                    continue
                ent = by_name[name]
                if ent["fmt"] != fmt:
                    raise ValueError(f"{path}: tensor '{name}' fmt={ent['fmt']} != expected {fmt}")
                if tuple(ent["shape"]) != shp:
                    raise ValueError(f"{path}: tensor '{name}' shape={tuple(ent['shape'])} != expected {shp}")
                elem_b = 4 if fmt == FMT_FP32 else 2
                exp_b = int(math.prod(shp)) * elem_b
                if ent["nbytes"] != exp_b:
                    raise ValueError(f"{path}: tensor '{name}' nbytes={ent['nbytes']} != expected {exp_b}")
                if verify_checksums:
                    if ent["checksum"] == 0:
                        raise ValueError(f"{path}: LastKV tensor '{name}' missing mandatory FNV-1a-64 checksum")
                    f.seek(ent["offset"])
                    raw = f.read(ent["nbytes"])
                    got_chk = fnv1a_64(raw)
                    if got_chk != ent["checksum"]:
                        raise ValueError(f"{path}: FNV-1a-64 mismatch on '{name}' (0x{got_chk:x} != 0x{ent['checksum']:x})")
                checked += 1
    return {
        "magic": magic.decode("ascii"),
        "name": ms.get("name", ""),
        "head_dim": int(ms["qsa_head_dim"]),
        "eff_rope_rot_dim": effective_lastkv_rope_dim(ms, lkv),
        "donors": list(lkv["donor_layers"]),
        "consumers": len(lkv["consumer_to_donor"]),
        "verified_lastkv_tensors": checked,
    }


def _make_synthetic_alphas(
    ms: Dict[str, Any], lkv: Dict[str, Any], seed: int = 1234
) -> Tuple[Dict[str, np.ndarray], Dict[str, List[float]], Dict[str, List[float]]]:
    rng = np.random.default_rng(seed)
    d = int(ms["qsa_head_dim"])
    rope_d = effective_lastkv_rope_dim(ms, lkv)
    nope_d = d - rope_d
    h_q = int(ms["qsa_q_heads"])
    h_kv = int(ms["qsa_kv_heads"])
    n_cons = len(lkv["consumer_to_donor"])
    alphas: Dict[str, np.ndarray] = {}
    if lkv["use_cross_head_dual_donor"]:
        if rope_d > 0:
            alphas["blend_params.mk_rope_a_hi"] = rng.standard_normal((n_cons, h_kv, h_kv, rope_d // 2)).astype(np.float32) * 0.1
            alphas["blend_params.mk_rope_b_hi"] = rng.standard_normal((n_cons, h_kv, h_kv, rope_d // 2)).astype(np.float32) * 0.1
        if nope_d > 0:
            alphas["blend_params.mk_nope_hi"] = rng.standard_normal((n_cons, h_kv * nope_d, h_kv * nope_d)).astype(np.float32) * 0.05
        alphas["blend_params.mv_hi"] = rng.standard_normal((n_cons, h_kv * d, h_kv * d)).astype(np.float32) * 0.05
        if lkv["use_dyn_adapter"]:
            r = int(lkv["dyn_rank"])
            alphas["blend_params.dynq_w1"] = rng.standard_normal((n_cons, h_q, nope_d, r)).astype(np.float32) * 0.05
            alphas["blend_params.dynq_w3"] = rng.standard_normal((n_cons, h_q, nope_d, r)).astype(np.float32) * 0.05
            alphas["blend_params.dynq_w2"] = rng.standard_normal((n_cons, h_q, r, h_kv * nope_d)).astype(np.float32) * 0.05
            alphas["blend_params.dyno_w1"] = rng.standard_normal((n_cons, h_q, h_kv * d, r)).astype(np.float32) * 0.05
            alphas["blend_params.dyno_wq"] = rng.standard_normal((n_cons, h_q, nope_d, r)).astype(np.float32) * 0.05
            alphas["blend_params.dyno_w2"] = rng.standard_normal((n_cons, h_q, r, d)).astype(np.float32) * 0.05
    else:
        alphas["blend_params.mk_nope"] = rng.standard_normal((n_cons, h_kv, d, d)).astype(np.float32) * 0.05
        alphas["blend_params.mv"] = rng.standard_normal((n_cons, h_kv, d, d)).astype(np.float32) * 0.05
    ak: Dict[str, List[float]] = {}
    av: Dict[str, List[float]] = {}
    if lkv["prev_chunk_mode"] != "sliding_1c":
        for ck in lkv["consumer_to_donor"].keys():
            ak[str(ck)] = [0.5] * h_kv
            av[str(ck)] = [0.5] * h_kv
    return alphas, ak, av


def run_self_test() -> None:
    """Comprehensive pure-CPU self-test covering ALL 4 flagship geometries + streaming retrofit."""
    t0 = time.time()
    cases = [
        # 1. Qwen4 35B (<256, 64>, 10 QSA -> 1 donor [L27], xhdual + DynQ/DynO R=128)
        ("qwen4", [27], True, True, 128, "sliding_1c", 2048, 1024),
        # 2. Flash-Next 125B (<256, 64>, 12 QSA -> 2 donors [L23, L47], xhdual + DynQ/DynO R=64)
        ("flash_next", [23, 47], True, True, 64, "sliding_1c", 2048, 1024),
        # 3. Muse 30B (<128, 0>, 13 GLOBAL_NOPE -> 2 donors [L23, L47], pure NoPE xhdual + DynQ/DynO R=64!)
        ("muse", [23, 47], True, True, 64, "sliding_1c", 2048, 1024),
        # 4. Mistral 5 Nano 95B (<256, 0>, 8 QSA -> 1 donor [L27], MQA Hkv=1, pure NoPE per-head)
        ("nano", [27], False, False, 0, "sliding_1c_blend_1c", 2048, 1024),
    ]
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for idx, (preset, donors, xhdual, use_dyn, rank, mode, chunk, sink) in enumerate(cases):
            ms = flagship_model_preset(preset)
            attn_layers = [i for i, lt in enumerate(ms["layer_types"]) if lt in LASTKV_ATTN_LAYER_TYPES]
            c2d: Dict[str, int] = {}
            for li in attn_layers:
                if li in donors:
                    continue
                d_choice = next((d for d in donors if d >= li), donors[-1])
                c2d[str(li)] = d_choice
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
            alphas, ak, av = _make_synthetic_alphas(ms, lkv, seed=100 + idx)

            base_p = tdp / f"base_{preset}.jane"
            out_p = tdp / f"out_{preset}.jane"
            dummy_w = np.arange(4096, dtype=np.float32).tobytes()
            base_meta = {
                "arch": ms["arch_family"],
                "optc_version": 1,
                "schema_version": 2,
                "arch_family": ms["arch_family"],
                "model_shape": ms,
            }
            mb = json.dumps(base_meta, separators=(",", ":")).encode("utf-8")
            m_off = align_up(HDR_SIZE)
            d_off = align_up(m_off + len(mb))
            da_off = align_up(d_off + ENT_SIZE)
            tot_b = align_up(da_off + len(dummy_w))
            with base_p.open("wb") as bf:
                bf.write(struct.pack(HDR_FMT, MAGIC_JANE, 1, 1, d_off, da_off, m_off, len(mb), tot_b))
                bf.write(b"\x00" * (m_off - bf.tell()))
                bf.write(mb)
                bf.write(b"\x00" * (d_off - bf.tell()))
                bf.write(struct.pack(ENT_FMT, b"model.embed_tokens.weight".ljust(128, b"\x00"), FMT_FP32, 1, 0, 4096, 0, 0, 0, da_off, len(dummy_w), fnv1a_64(dummy_w)))
                bf.write(b"\x00" * (da_off - bf.tell()))
                bf.write(dummy_w)
                bf.write(b"\x00" * (tot_b - bf.tell()))

            rep = stream_retrofit_lastkv_jane(base_p, out_p, lkv, alphas, ak, av, chunk_bytes=4096)
            assert rep["base_tensors_streamed"] == 1
            ver = verify_lastkv_jane(out_p, verify_checksums=True)
            assert ver["verified_lastkv_tensors"] == rep["lastkv_tensors_added"]
            assert ver["donors"] == sorted(donors)
            assert ver["consumers"] == len(c2d)
            _, _, ents = read_jane_index(out_p)
            emb = next(e for e in ents if e["name"] == "model.embed_tokens.weight")
            with out_p.open("rb") as of:
                of.seek(emb["offset"])
                assert of.read(emb["nbytes"]) == dummy_w

    print(f"[PASS] pack_lastkv_jane.py 4-model streaming self-test OK in {time.time() - t0:.2f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="4-Model Streaming LastKV `.jane` Packer & Verifier")
    ap.add_argument("--self-test", action="store_true", help="Run built-in 4-model streaming self-test")
    ap.add_argument("--base-jane", type=Path, default=None, help="Existing base `.jane` to retrofit via streaming")
    ap.add_argument("--alphas", type=Path, default=None, help="LastKV adapter checkpoint (.safetensors or .npz)")
    ap.add_argument("--config", type=Path, default=None, help="HF config.json or standalone LastKV JSON")
    ap.add_argument("--preset", type=str, default=None, help="ModelShape preset (qwen4, flash_next, muse, nano)")
    ap.add_argument("--out", type=Path, default=None, help="Output `.jane` path")
    ap.add_argument("--pack-sidecar", action="store_true", help="Pack standalone adapter-only `.jane` (requires --preset)")
    ap.add_argument("--verify", action="store_true", help="Verify output (or --verify-only <path>)")
    ap.add_argument("--verify-only", type=Path, default=None, help="Verify an existing LastKV `.jane` and exit")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if args.verify_only is not None:
        rep = verify_lastkv_jane(args.verify_only, verify_checksums=True)
        print(json.dumps(rep, indent=2))
        return 0
    if args.alphas is None or args.config is None or args.out is None:
        ap.error("--alphas, --config, and --out are required (or use --self-test / --verify-only)")

    cfg_raw = json.loads(args.config.read_text(encoding="utf-8"))
    lkv_cfg = extract_lastkv_config(cfg_raw)
    tc = cfg_raw.get("text_config", cfg_raw) if isinstance(cfg_raw, dict) else {}
    ak_cfg = tc.get("lastkv_alpha_k", {}) if isinstance(tc, dict) else {}
    av_cfg = tc.get("lastkv_alpha_v", {}) if isinstance(tc, dict) else {}
    alphas = load_alphas_streaming(args.alphas)

    if args.pack_sidecar:
        if not args.preset:
            ap.error("--pack-sidecar requires --preset")
        ms = flagship_model_preset(args.preset)
        rep = write_sidecar_lastkv_jane(args.out, ms, lkv_cfg, alphas, ak_cfg, av_cfg)
    else:
        if args.base_jane is None:
            ap.error("--base-jane is required unless --pack-sidecar is set")
        rep = stream_retrofit_lastkv_jane(
            args.base_jane, args.out, lkv_cfg, alphas, ak_cfg, av_cfg, preset_override=args.preset
        )
    print(json.dumps(rep, indent=2))
    if args.verify:
        vrep = verify_lastkv_jane(args.out, verify_checksums=True)
        print("[VERIFY OK]", json.dumps(vrep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
