#!/usr/bin/env python3
"""Phylotic `.jane` v2 Zero-Re-Quant Passthrough Packer for `Mistral 5 Nano` (`NemoChonk-Nano-95B-A7B` EXL3).

Converts ExLlamaV3 `mul1` safetensors checkpoints (e.g., `Honkware/NemoChonk-Nano-95B-A7B-Uncensored-exl3-2.12bpw`)
into canonical Phylotic `.jane` v2 containers (`JANEv001`, `schema_version=2`, `arch_family="nemochonk_latent_moe"`)
with ZERO re-quantization and ZERO PyTorch dependency (pure Python + NumPy).

Canonical NemoChonk `.jane` v2 Tensor & Format Contract:
  - `FMT_BF16 = 0`, `FMT_FP32 = 1`, `FMT_EXL3_MUL1 = 10`, `FMT_FP16 = 11`.
  - Text-only: skips `model.vision_tower.*`, `model.multi_modal_projector.*`, and `mtp.*`.
  - Verifies every EXL3 `*.mul1` scalar == `0x83DCD12D` (omitted from `.jane` since `FMT_EXL3_MUL1` implies `mul1`).
  - EXL3 linear triplet `<base>`:
      * `<base>.trellis`: `FMT_EXL3_MUL1 (10)`, verbatim `I16`/`U16` `[K/16, N/16, 8 * bits_x2]`
      * `<base>.suh`:     `FMT_FP16 (11)`,      verbatim `F16` `[K]`
      * `<base>.svh`:     `FMT_FP16 (11)`,      verbatim `F16` `[N]`
  - Contiguous stacked MoE expert banks (cuts ~116K safetensors keys -> ~980 `.jane` entries; single GPU pointer/layer):
      * `layers.{l}.ffn.experts_w1.{trellis,suh,svh}`: `[E, latent/16, inter/16, 8*bits_x2]`, `[E, latent]`, `[E, inter]`
      * `layers.{l}.ffn.experts_w2.{trellis,suh,svh}`: `[E, inter/16, latent/16, 8*bits_x2]`, `[E, inter]`, `[E, latent]`
  - Top-level text weights (stripping `model.language_model.` prefix):
      * `embed_tokens.weight`:               `FMT_BF16 (0)` `[V, H]` (RAW un-normed, shared with DFlash-2!)
      * `wide_residual_readout.read_logit`:  `FMT_FP32 (1)` `[3]`
      * `final_norm.weight`:                 `FMT_FP32 (1)` `[H]` (standard `w`, NO `+1.0`!)
      * `lm_head.{trellis,suh,svh}`:         EXL3 triplet
  - Per-layer (`layers.{l}.*`, `l = 0..L-1`):
      * Always: `attention_norm.weight` (`FP32 [H]`), `attention_connection.{reader.read_logit,writer.retention_logit,writer.write_logit}` (`FP32 [3]`).
      * `gdp`: `mixer.{q_proj,k_proj,v_proj,o_gate_proj,o_proj}.{trellis,suh,svh}`,
               `mixer.{beta_proj,decay_proj}.weight` (`FP16`), `mixer.conv1d.weight` (`BF16 [C, 1, k]`),
               `mixer.{A_log,dt_bias,o_norm.weight}` (`FP32`).
      * `sparse_mqa`: `mixer.{q_proj,k_proj,v_proj,o_proj}.{trellis,suh,svh}`,
               `mixer.{indexer_wq_b,indexer_wk,indexer_weights_proj}.weight` (`FP16`),
               `mixer.{indexer_q_input_norm,indexer_k_norm}.{weight,bias}` (`FP32`).
      * `dense` FFN (`-`): `ffn_norm.weight` (`FP32`), `ffn_connection.*` (`FP32 [3]`), `ffn.{w1,w2}.{trellis,suh,svh}`.
      * `moe` FFN (`E`): `ffn_norm.weight`, `ffn_connection.*`, `ffn.shortcut_moe_reader.read_logit`,
               `ffn.shortcut_moe_pre_norm.weight`, `ffn.routed_expert_norm.weight`, `ffn.router_biases` (`FP32`),
               `ffn.gate.weight` (`FP16 [E, H]`),
               `ffn.{shared_w1,shared_w2,routed_expert_down_proj,routed_expert_up_proj,experts_w1,experts_w2}.{trellis,suh,svh}`.
      * `none` FFN: no `ffn*` tensors!

Optional EXL3 Overlay Splicing (zero re-quantization):
  - `--overlay-trunk <safetensors|dir>`:
      Replaces matching trunk projections (`q/k/v/o_gate/o_proj`, dense `w1/w2`, MoE `shared_w1/shared_w2`,
      `routed_expert_down_proj/up_proj`, plus `lm_head` unless `--overlay-lm-head` overrides it) with
      higher-bitrate EXL3 `mul1` triplets. Accepts both canonical HF naming (`layers.{block}.*`) and
      Mistral native sub-layer naming (`layers.{sub_idx}.attention.*`, `layers.{sub_idx}.ffn.ffn.*`,
      `layers.{sub_idx}.shared_experts.*`, `output.*`).
  - `--overlay-lm-head <safetensors|dir>`:
      Replaces `lm_head.{trellis,suh,svh}` (takes precedence over any `lm_head`/`output` in `--overlay-trunk`).
  - `--overlay-experts <dir|safetensors>` + `--overlay-expert-layers <csv>`:
      Selectively upgrades `experts_w1` / `experts_w2` on named MoE HF block indices (e.g. `3,4,5,7,10,12,32,33`).
      Accepts stacked per-layer expert packs (`pack.json` / `up`/`dn` shards), canonical stacked banks,
      or standard sharded ExLlamaV3 HF checkpoint directories.
  - Base-model lineage guard:
      Inspects `config.json`, `bq_meta.json`, `quant_report.json`, `pack.json`, `quantization_config`,
      safetensors `__metadata__`, and path lineage tokens; refuses loudly to splice stock overlays onto
      abliterated/uncensored checkpoints (or vice versa) unless `--allow-base-mismatch` is passed.
"""
from __future__ import annotations

import argparse
import json
import re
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

import pack_muse_jane as pm
import pack_optc as po

FMT_EXL3_MUL1 = 10
FMT_FP16 = 11
MUL1_CODEBOOK_MAGIC = 0x83DCD12D
VALID_BITS_X2 = frozenset({2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16})

_SKIP_PREFIXES = (
    "model.vision_tower.",
    "model.multi_modal_projector.",
    "vision_tower.",
    "multi_modal_projector.",
    "mtp.",
)


def parse_hybrid_layer_pattern(pattern: str) -> list[dict[str, Any]]:
    """Parses Mistral 5 / NemoChonk `hybrid_layer_pattern` into decoder block specs.

    Characters:
      - 'M': Gated DeltaProduct (GDP) linear attention mixer (`LayerType::GDP`)
      - '*': NoPE Sparse MQA + DSA Lightning Indexer mixer (`LayerType::QSA`)
      - '-': Dense Clamped ReLU^2 FFN (`LayerFfnType::DENSE`, attaches to preceding mixer)
      - 'E': Shortcut Latent-MoE FFN (`LayerFfnType::MOE`, attaches to preceding mixer)
      - (omitted after mixer): No FFN (`LayerFfnType::NONE`)
    """
    blocks: list[dict[str, Any]] = []
    for sub_idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            blocks.append({
                "block_idx": len(blocks),
                "mixer_sub_idx": sub_idx,
                "ffn_sub_idx": None,
                "mixer_type": "gdp" if ch == "M" else "sparse_mqa",
                "layer_type": "GDP" if ch == "M" else "QSA",
                "ffn_type": "none",
            })
        elif ch in ("-", "E"):
            if not blocks:
                raise ValueError(f"FFN {ch!r} at index {sub_idx} has no preceding mixer in pattern {pattern!r}")
            if blocks[-1]["ffn_type"] != "none":
                raise ValueError(f"Back-to-back FFNs at index {sub_idx} in pattern {pattern!r}")
            blocks[-1]["ffn_type"] = "dense" if ch == "-" else "moe"
            blocks[-1]["ffn_sub_idx"] = sub_idx
        else:
            raise ValueError(f"Unknown character {ch!r} in hybrid_layer_pattern {pattern!r}")
    if not blocks:
        raise ValueError(f"Empty hybrid_layer_pattern {pattern!r}")
    return blocks


def _should_skip_key(key: str) -> bool:
    return any(key.startswith(pfx) for pfx in _SKIP_PREFIXES)


def build_nemochonk_v2_model_shape_meta(
    *,
    name: str,
    hybrid_layer_pattern: str,
    hidden_size: int = 3072,
    vocab_size: int = 262144,
    hc_count: int = 3,
    n_experts: int = 512,
    moe_top_k: int = 10,
    moe_intermediate: int = 4096,
    shared_intermediate: int = 4096,
    dense_intermediate: int = 12288,
    moe_latent_dim: int = 768,
    moe_routed_scale: float = 3.16,
    gdp_qk_heads: int = 24,
    gdp_v_heads: int = 24,
    gdp_qk_head_dim: int = 128,
    gdp_v_head_dim: int = 64,
    gdp_num_householder: int = 3,
    qsa_q_heads: int = 16,
    qsa_kv_heads: int = 1,
    qsa_head_dim: int = 256,
    idx_n_heads: int = 4,
    idx_head_dim: int = 128,
    idx_budget: int = 2048,
    rms_norm_eps: float = 1e-5,
    post_norm_eps: float = 1e-6,
    wide_residual_max_forget: float = 0.1,
    relu2_clamp_scale: float = 16.0,
    bos_token_id: int = 1,
    pad_token_id: int = 11,
    eos_token_ids: list[int] | None = None,
    tap_layers: list[int] | None = None,
    drafter_layers: int = 5,
    drafter_hidden: int | None = None,
    drafter_mask_token_id: int = 999,
    drafter_no_rope_layers: list[int] | None = None,
) -> dict[str, Any]:
    """Builds exact `ModelShape` JSON v2 dict matching `include/optc/model_shape.hpp` & `model_metadata.hpp`."""
    blocks = parse_hybrid_layer_pattern(hybrid_layer_pattern)
    n_layers = len(blocks)
    layer_types = [b["layer_type"] for b in blocks]
    layer_ffn_types = [b["ffn_type"] for b in blocks]
    layer_ffn_is_moe = [b["ffn_type"] == "moe" for b in blocks]
    layer_top_k = [int(moe_top_k) if b["ffn_type"] == "moe" else 0 for b in blocks]

    if eos_token_ids is None:
        eos_token_ids = [2]
    if tap_layers is None:
        tap_layers = [0, 10, 19, 29, 39] if n_layers == 40 else list(range(n_layers))
    if drafter_hidden is None:
        drafter_hidden = hidden_size
    if drafter_no_rope_layers is None:
        drafter_no_rope_layers = [drafter_layers - 1] if drafter_layers > 0 else []

    return {
        "name": name,
        "arch_family": "nemochonk_latent_moe",
        "tokenizer_type": "tekken",
        "chat_template": "mistral_tekken",
        "norm_type": "standard_w",
        "act_type": "clamped_relu2",
        "n_layers": int(n_layers),
        "hidden_size": int(hidden_size),
        "vocab_size": int(vocab_size),
        "hc_count": int(hc_count),
        "hc_lowrank": 0,
        "n_experts": int(n_experts),
        "moe_intermediate": int(moe_intermediate),
        "shared_intermediate": int(shared_intermediate),
        "dense_intermediate": int(dense_intermediate),
        "moe_latent_dim": int(moe_latent_dim),
        "moe_routed_scale": float(moe_routed_scale),
        "gdn_k_heads": int(gdp_qk_heads),
        "gdn_v_heads": int(gdp_v_heads),
        "gdn_head_dim": int(gdp_qk_head_dim),
        "gdp_v_head_dim": int(gdp_v_head_dim),
        "gdp_num_householder": int(gdp_num_householder),
        "qsa_q_heads": int(qsa_q_heads),
        "qsa_kv_heads": int(qsa_kv_heads),
        "qsa_head_dim": int(qsa_head_dim),
        "swa_window": 0,
        "qk_norm_scaleless": False,
        "attn_output_gate": False,
        "idx_n_heads": int(idx_n_heads),
        "idx_head_dim": int(idx_head_dim),
        "idx_compress_ratio": 1,
        "idx_budget": int(idx_budget),
        "rope_rot_dim": 0,
        "rope_theta": 10000.0,
        "output_gate": "silu",
        "rms_norm_eps": float(rms_norm_eps),
        "post_norm_eps": float(post_norm_eps),
        "wide_residual_max_forget": float(wide_residual_max_forget),
        "relu2_clamp_scale": float(relu2_clamp_scale),
        "ple_layer_idx": -1,
        "ple_embed_dim": 0,
        "expert_quant": "exl3_mul1",
        "dense_quant": "exl3_mul1",
        "lm_head_quant": "exl3_mul1",
        "hybrid_layer_pattern": str(hybrid_layer_pattern),
        "layer_types": layer_types,
        "layer_ffn_types": layer_ffn_types,
        "layer_ffn_is_moe": layer_ffn_is_moe,
        "layer_top_k": layer_top_k,
        "tap_layers": [int(t) for t in tap_layers],
        "drafter_layers": int(drafter_layers),
        "drafter_hidden": int(drafter_hidden),
        "drafter_mask_token_id": int(drafter_mask_token_id),
        "drafter_no_rope_layers": [int(x) for x in drafter_no_rope_layers],
        "bos_token_id": int(bos_token_id),
        "pad_token_id": int(pad_token_id),
        "eos_token_ids": [int(e) for e in eos_token_ids],
    }


def _parse_nemochonk_config(ckpt_dir: Path) -> dict[str, Any]:
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {ckpt_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)

    pattern = str(tc["hybrid_layer_pattern"])
    blocks = parse_hybrid_layer_pattern(pattern)
    n_layers = int(tc.get("num_hidden_layers", len(blocks)))
    if n_layers != len(blocks):
        raise ValueError(f"num_hidden_layers={n_layers} != len(hybrid_layer_pattern blocks)={len(blocks)}")

    eos_raw = tc.get("eos_token_id", cfg.get("eos_token_id", 2))
    if isinstance(eos_raw, list):
        eos_ids = [int(x) for x in eos_raw]
    else:
        eos_ids = [int(eos_raw)]

    n_shared = int(tc.get("moe_num_shared_experts", 1))
    moe_inter = int(tc.get("moe_expert_hidden_dim", 4096))
    return {
        "hybrid_layer_pattern": pattern,
        "blocks": blocks,
        "n_layers": n_layers,
        "hidden_size": int(tc["hidden_size"]),
        "vocab_size": int(tc.get("vocab_size", cfg.get("vocab_size", 262144))),
        "hc_count": int(tc.get("wide_residual_num_streams", 3)),
        "wide_residual_max_forget": float(tc.get("wide_residual_max_forget", 0.1)),
        "n_experts": int(tc.get("moe_num_experts", 512)),
        "moe_top_k": int(tc.get("moe_num_experts_per_tok", 10)),
        "moe_intermediate": moe_inter,
        "shared_intermediate": moe_inter * n_shared,
        "dense_intermediate": int(tc.get("intermediate_size", 12288)),
        "moe_latent_dim": int(tc.get("moe_expert_latent_dim", 768)),
        "moe_routed_scale": float(tc.get("moe_routed_scale", 3.16)),
        "gdp_qk_heads": int(tc.get("gdp_n_qk_heads", 24)),
        "gdp_v_heads": int(tc.get("gdp_n_v_heads", 24)),
        "gdp_qk_head_dim": int(tc.get("gdp_qk_head_dim", 128)),
        "gdp_v_head_dim": int(tc.get("gdp_v_head_dim", 64)),
        "gdp_num_householder": int(tc.get("gdp_num_householder", 3)),
        "gdp_conv_kernel_size": int(tc.get("gdp_conv_kernel_size", 4)),
        "qsa_q_heads": int(tc.get("num_attention_heads", 16)),
        "qsa_kv_heads": int(tc.get("num_key_value_heads", 1)),
        "qsa_head_dim": int(tc.get("head_dim", 256)),
        "idx_n_heads": int(tc.get("dsa_n_heads", 4)),
        "idx_head_dim": int(tc.get("dsa_head_dim", 128)),
        "idx_budget": int(tc.get("dsa_topk", 2048)),
        "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-5)),
        "post_norm_eps": float(tc.get("dsa_norm_eps", 1e-6)),
        "relu2_clamp_scale": float(tc.get("squared_relu_tanh_clamp_scale", 16.0)),
        "bos_token_id": int(tc.get("bos_token_id", cfg.get("bos_token_id", 1))),
        "pad_token_id": int(tc.get("pad_token_id", cfg.get("pad_token_id", 11))),
        "eos_token_ids": eos_ids,
        "quant_config": cfg.get("quantization_config", {}),
    }


def _validate_trellis_shape(key: str, dt: str, sh: list[int], k_dim: int, n_dim: int) -> int:
    if dt not in ("I16", "U16"):
        raise ValueError(f"{key}: expected I16/U16 trellis dtype, got {dt}")
    if len(sh) != 3:
        raise ValueError(f"{key}: expected 3D trellis [K/16, N/16, 8*bits_x2], got {sh}")
    if k_dim % 16 != 0 or n_dim % 16 != 0:
        raise ValueError(f"{key}: K={k_dim}, N={n_dim} must be divisible by 16")
    if sh[0] != k_dim // 16 or sh[1] != n_dim // 16:
        raise ValueError(
            f"{key}: trellis shape {sh} inconsistent with suh[K={k_dim}]/svh[N={n_dim}] "
            f"(expected [{k_dim // 16}, {n_dim // 16}, 8*bits_x2])"
        )
    last = sh[2]
    if last % 8 != 0 or (last // 8) not in VALID_BITS_X2:
        raise ValueError(f"{key}: unsupported trellis last dim {last} (bits_x2={last / 8.0})")
    return last // 8


def _shard_offset(rd: pm.CheckpointReader, key: str) -> tuple[str, int]:
    fn = rd.weight_map[key]
    sh = rd._shard(fn)
    return fn, int(sh.meta[key]["data_offsets"][0])


_ABLITERATED_LINEAGE_TOKENS = (
    "uncensored",
    "abliterat",
    "derisk",
    "obliterat",
    "heretic",
    "lorablated",
    "openuncensored",
    "honkware",
    "blackfrost",
)

_STOCK_LINEAGE_TOKENS = (
    "mistralai/",
    "nemochonk-nano-95b-a7b-preview",
    "turboderp/",
)

_NATIVE_ATTN_MAP = {
    "q_proj": "wq",
    "k_proj": "wk",
    "v_proj": "wv",
    "o_gate_proj": "wo_gate",
    "o_proj": "wo",
}

_EXPERT_SHARD_LAYER_RE = re.compile(r"experts_L(\d+)(?:_|\.|$)", re.IGNORECASE)


def parse_expert_layers_csv(spec: str | None) -> list[int] | None:
    """Parses comma-separated MoE HF block indices (e.g. '3,4,5,7,10,12,32,33') into sorted unique ints."""
    if spec is None:
        return None
    parts = [p.strip() for p in spec.split(",") if p.strip() != ""]
    if not parts:
        raise ValueError(f"Empty --overlay-expert-layers specification: {spec!r}")
    layers: set[int] = set()
    for p in parts:
        try:
            idx = int(p)
        except ValueError as exc:
            raise ValueError(f"Invalid integer {p!r} in --overlay-expert-layers={spec!r}") from exc
        if idx < 0:
            raise ValueError(f"Negative layer index {idx} in --overlay-expert-layers={spec!r}")
        layers.add(idx)
    return sorted(layers)


def _read_safetensors_header_metadata(path: Path) -> dict[str, str]:
    """Reads only the JSON header `__metadata__` dict from a `.safetensors` file."""
    with path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        raw_hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    md = raw_hdr.get("__metadata__")
    if isinstance(md, dict):
        return {str(k): str(v) for k, v in md.items()}
    return {}


def _write_raw_safetensors_with_metadata(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Writes a `.safetensors` file with optional `__metadata__` (used by self-tests)."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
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


def _extract_model_id_from_json(obj: dict[str, Any]) -> str | None:
    if not isinstance(obj, dict):
        return None
    for key in ("base_model", "base_model_name_or_path", "base_repo", "source_model", "model", "_name_or_path"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    qc = obj.get("quantization_config")
    if isinstance(qc, dict):
        for key in ("base_model", "base_repo", "source_model", "model"):
            val = qc.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _classify_lineage_text(text: str) -> str:
    low = text.lower()
    if any(tok in low for tok in _ABLITERATED_LINEAGE_TOKENS):
        return "abliterated"
    if any(tok in low for tok in _STOCK_LINEAGE_TOKENS):
        return "stock"
    return "unknown"


def _inspect_lineage(target: Path, *, exclude_parent_dir: Path | None = None) -> dict[str, Any]:
    """Inspects config/metadata/safetensors headers/path to determine base-model identity & lineage."""
    base_models: list[str] = []
    quant_configs: list[dict[str, Any]] = []
    st_meta: dict[str, str] = {}
    sources: list[str] = []

    def _scan_json_dir(d: Path) -> None:
        if exclude_parent_dir is not None and d.resolve() == exclude_parent_dir.resolve():
            return
        for fn in ("bq_meta.json", "config.json", "quant_report.json", "pack.json"):
            jp = d / fn
            if not jp.is_file():
                continue
            try:
                obj = json.loads(jp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(obj, dict):
                continue
            mid = _extract_model_id_from_json(obj)
            if mid and mid not in base_models:
                base_models.append(mid)
                sources.append(f"{fn}:{mid}")
            qc = obj.get("quantization_config")
            if isinstance(qc, dict):
                quant_configs.append(qc)

    if target.is_file():
        if target.suffix == ".safetensors":
            try:
                st_meta = _read_safetensors_header_metadata(target)
            except (OSError, ValueError, struct.error, json.JSONDecodeError):
                st_meta = {}
            mid = _extract_model_id_from_json(st_meta)
            if mid and mid not in base_models:
                base_models.append(mid)
                sources.append(f"__metadata__:{mid}")
        _scan_json_dir(target.parent)
    elif target.is_dir():
        _scan_json_dir(target)
        if not base_models and target.parent != target:
            _scan_json_dir(target.parent)
        if not base_models:
            for sp in sorted(target.glob("*.safetensors"))[:2]:
                try:
                    md = _read_safetensors_header_metadata(sp)
                except (OSError, ValueError, struct.error, json.JSONDecodeError):
                    continue
                st_meta.update(md)
                mid = _extract_model_id_from_json(md)
                if mid and mid not in base_models:
                    base_models.append(mid)
                    sources.append(f"{sp.name}:__metadata__:{mid}")
                    break

    lineage = "unknown"
    for mid in base_models:
        c = _classify_lineage_text(mid)
        if c != "unknown":
            lineage = c
            break
    if lineage == "unknown":
        variant = st_meta.get("variant", "")
        if variant:
            lineage = _classify_lineage_text(variant)
    if lineage == "unknown":
        # Secondary hint from target name (+ immediate parent dir only if it is not the base checkpoint dir)
        exclude_parent = (
            exclude_parent_dir is not None
            and target.parent.resolve() == exclude_parent_dir.resolve()
        )
        tail = target.name if (target.is_dir() or exclude_parent) else f"{target.parent.name}/{target.name}"
        lineage = _classify_lineage_text(tail)

    return {
        "base_model": base_models[0] if base_models else None,
        "all_base_models": base_models,
        "lineage": lineage,
        "quant_configs": quant_configs,
        "st_metadata": st_meta,
        "sources": sources,
    }


def _verify_overlay_base_compatibility(
    base_dir: Path,
    overlay_path: Path,
    role: str,
    allow_base_mismatch: bool,
) -> dict[str, Any]:
    """Safety guard: refuses to splice overlays from a mismatched base checkpoint unless overridden."""
    base_info = _inspect_lineage(base_dir)
    ov_info = _inspect_lineage(overlay_path, exclude_parent_dir=base_dir)

    # Validate quantization_config on overlay if present
    for qc in ov_info["quant_configs"]:
        qm = qc.get("quant_method")
        if isinstance(qm, str) and qm.lower() != "exl3":
            raise ValueError(
                f"{role} overlay '{overlay_path}' declares unsupported quant_method={qm!r} (expected 'exl3')"
            )
        cb = qc.get("codebook")
        if isinstance(cb, str) and cb.lower() != "mul1":
            raise ValueError(
                f"{role} overlay '{overlay_path}' declares unsupported codebook={cb!r} (expected 'mul1')"
            )

    mismatch_reason: str | None = None
    bm_base = base_info["base_model"]
    bm_ov = ov_info["base_model"]
    lin_base = base_info["lineage"]
    lin_ov = ov_info["lineage"]

    if bm_base and bm_ov and bm_base.lower() != bm_ov.lower():
        mismatch_reason = f"explicit base_model mismatch (base={bm_base!r} vs {role} overlay={bm_ov!r})"
    elif lin_base != "unknown" and lin_ov != "unknown" and lin_base != lin_ov:
        mismatch_reason = (
            f"base lineage mismatch (base={lin_base!r} [{bm_base or base_dir.name}] vs "
            f"{role} overlay={lin_ov!r} [{bm_ov or overlay_path.name}])"
        )
    elif lin_base == "abliterated" and lin_ov == "unknown":
        mismatch_reason = (
            f"refusing to splice unverified/unknown-lineage {role} overlay '{overlay_path.name}' onto "
            f"abliterated/uncensored base checkpoint ({bm_base or base_dir.name}); overlay lacks matching base_model metadata"
        )

    if mismatch_reason is not None:
        if not allow_base_mismatch:
            raise ValueError(
                f"Base-model safety guard rejected {role} overlay '{overlay_path}': {mismatch_reason}. "
                f"Splicing stock and abliterated/uncensored weights causes silent subspace corruption. "
                f"Pass --allow-base-mismatch to explicitly override."
            )
        print(
            f"[WARN] --allow-base-mismatch overriding safety guard for {role} overlay '{overlay_path}': "
            f"{mismatch_reason}",
            flush=True,
        )

    return {
        "base_model": bm_base,
        "overlay_base_model": bm_ov,
        "base_lineage": lin_base,
        "overlay_lineage": lin_ov,
        "mismatch_overridden": mismatch_reason is not None,
    }


def _validate_mul1_value(label: str, dt: str, sh: list[int], raw: bytes | None, nbytes: int, must_read: bool) -> None:
    if sh != []:
        raise ValueError(f"{label}: expected scalar mul1 marker [], got shape {sh}")
    if dt in ("I32", "U32"):
        expected_nb, unpack_fmt = 4, "<I"
    elif dt in ("I64", "U64"):
        expected_nb, unpack_fmt = 8, "<Q"
    else:
        raise ValueError(f"{label}: unexpected mul1 marker dtype={dt} shape={sh} nbytes={nbytes}")
    if nbytes != expected_nb:
        raise ValueError(f"{label}: unexpected mul1 marker nbytes={nbytes} (expected {expected_nb})")
    if must_read:
        assert raw is not None and len(raw) == expected_nb
        val = struct.unpack(unpack_fmt, raw)[0]
        if val != MUL1_CODEBOOK_MAGIC:
            raise ValueError(
                f"{label}: unsupported mul1 codebook value 0x{val:08X} != 0x{MUL1_CODEBOOK_MAGIC:08X}"
            )


class _OverlayTensorReader:
    """Unified zero-dependency reader over either a single `.safetensors` file or a sharded directory."""

    def __init__(self, path: Path):
        self.path = path
        if not path.exists():
            raise FileNotFoundError(f"Overlay path does not exist: {path}")
        self._shard: pm.RawSafetensorsShard | None = None
        self._ckpt: pm.CheckpointReader | None = None
        self.metadata: dict[str, str] = {}
        if path.is_file():
            self._shard = pm.RawSafetensorsShard(path)
            self.metadata = _read_safetensors_header_metadata(path)
        elif path.is_dir():
            self._ckpt = pm.CheckpointReader(path)
        else:
            raise ValueError(f"Unsupported overlay path: {path}")

    def keys(self) -> list[str]:
        if self._shard is not None:
            return self._shard.keys()
        assert self._ckpt is not None
        return list(self._ckpt.weight_map.keys())

    def has(self, key: str) -> bool:
        if self._shard is not None:
            return key in self._shard.meta
        assert self._ckpt is not None
        return self._ckpt.has(key)

    def info(self, key: str) -> tuple[str, list[int], int]:
        if self._shard is not None:
            return self._shard.info(key)
        assert self._ckpt is not None
        return self._ckpt.info(key)

    def read_raw(self, key: str) -> tuple[str, list[int], bytes]:
        if self._shard is not None:
            return self._shard.read_raw(key)
        assert self._ckpt is not None
        return self._ckpt.read_raw(key)

    def shard_offset(self, key: str) -> tuple[str, int]:
        if self._shard is not None:
            return self.path.name, int(self._shard.meta[key]["data_offsets"][0])
        assert self._ckpt is not None
        return _shard_offset(self._ckpt, key)

    def close(self) -> None:
        if self._shard is not None:
            self._shard.close()
            self._shard = None
        if self._ckpt is not None:
            self._ckpt.close()
            self._ckpt = None


def _candidate_linear_overlay_bases(dst_base: str, blk: dict[str, Any] | None) -> list[str]:
    """Returns ordered candidate source bases for a canonical `.jane` linear projection in an overlay."""
    if dst_base == "lm_head":
        return ["lm_head", "model.language_model.lm_head", "model.lm_head", "output"]

    cands = [dst_base, f"model.language_model.{dst_base}", f"model.{dst_base}"]
    if blk is None:
        return cands

    ms = blk["mixer_sub_idx"]
    fs = blk["ffn_sub_idx"]
    parts = dst_base.split(".")
    if len(parts) == 4 and parts[0] == "layers":
        group, proj = parts[2], parts[3]
        if group == "mixer" and proj in _NATIVE_ATTN_MAP:
            cands.append(f"layers.{ms}.attention.{_NATIVE_ATTN_MAP[proj]}")
        elif group == "ffn":
            if blk["ffn_type"] == "dense" and proj in ("w1", "w2") and fs is not None:
                cands.append(f"layers.{fs}.ffn.ffn.{proj}")
                cands.append(f"layers.{fs}.feed_forward.{proj}")
            elif blk["ffn_type"] == "moe":
                if proj == "shared_w1":
                    cands.append(f"layers.{ms}.shared_experts.w1")
                elif proj == "shared_w2":
                    cands.append(f"layers.{ms}.shared_experts.w2")
                elif proj in ("routed_expert_down_proj", "routed_expert_up_proj"):
                    cands.append(f"layers.{ms}.{proj}")
    return cands


def _resolve_linear_overlay_base(
    ov_rd: _OverlayTensorReader,
    dst_base: str,
    blk: dict[str, Any] | None,
) -> str | None:
    for cand in _candidate_linear_overlay_bases(dst_base, blk):
        if ov_rd.has(f"{cand}.trellis"):
            return cand
    return None


class _ExpertOverlaySource:
    """Loads selective per-layer EXL3 MoE expert banks from stacked packs, canonical banks, or HF dirs."""

    def __init__(self, path: Path, moe_block_indices: set[int]):
        self.path = path
        if not path.exists():
            raise FileNotFoundError(f"Expert overlay path does not exist: {path}")
        self._packed_layer_files: dict[int, Path] = {}
        self._reader: _OverlayTensorReader | None = None
        self._canonical_layers: dict[int, str] = {}
        self._hf_layers: dict[int, str] = {}

        if path.is_file():
            md = _read_safetensors_header_metadata(path)
            rd = _OverlayTensorReader(path)
            if rd.has("up.trellis") and rd.has("dn.trellis"):
                li = self._infer_packed_layer_idx(path, md)
                rd.close()
                if li is None:
                    raise ValueError(
                        f"Stacked single-layer expert overlay '{path}' lacks __metadata__['block_idx'] "
                        f"or 'experts_L<idx>' filename"
                    )
                self._packed_layer_files[li] = path
            else:
                self._reader = rd
                self._index_reader_layers(rd, moe_block_indices)
        elif path.is_dir():
            pack_json = path / "pack.json"
            if pack_json.is_file():
                pj = json.loads(pack_json.read_text(encoding="utf-8"))
                layers_map = pj.get("layers", {})
                if isinstance(layers_map, dict):
                    for k, entry in layers_map.items():
                        rel = entry["file"] if isinstance(entry, dict) else str(entry)
                        fp = (path / rel).resolve()
                        if not fp.is_file():
                            raise FileNotFoundError(f"pack.json references missing expert shard: {fp}")
                        self._packed_layer_files[int(k)] = fp
            if not self._packed_layer_files:
                # Check for stacked per-layer shards (`up.trellis` / `dn.trellis`) in dir or subdirs
                st_files = sorted(path.glob("*.safetensors"))
                if not st_files:
                    st_files = sorted(path.rglob("*.safetensors"))
                for fp in st_files:
                    md = _read_safetensors_header_metadata(fp)
                    sh = pm.RawSafetensorsShard(fp)
                    try:
                        is_packed = ("up.trellis" in sh.meta and "dn.trellis" in sh.meta)
                    finally:
                        sh.close()
                    if is_packed:
                        li = self._infer_packed_layer_idx(fp, md)
                        if li is not None:
                            self._packed_layer_files[li] = fp
            if not self._packed_layer_files:
                rd = _OverlayTensorReader(path)
                self._reader = rd
                self._index_reader_layers(rd, moe_block_indices)
        else:
            raise ValueError(f"Unsupported expert overlay path: {path}")

    @staticmethod
    def _infer_packed_layer_idx(fp: Path, md: dict[str, str]) -> int | None:
        if "block_idx" in md:
            return int(md["block_idx"])
        m = _EXPERT_SHARD_LAYER_RE.search(fp.name)
        if m:
            return int(m.group(1))
        return None

    def _index_reader_layers(self, rd: _OverlayTensorReader, moe_block_indices: set[int]) -> None:
        for li in sorted(moe_block_indices):
            for pfx in ("", "model.language_model.", "model."):
                if rd.has(f"{pfx}layers.{li}.ffn.experts_w1.trellis") and rd.has(f"{pfx}layers.{li}.ffn.experts_w2.trellis"):
                    self._canonical_layers[li] = f"{pfx}layers.{li}.ffn"
                    break
                if rd.has(f"{pfx}layers.{li}.ffn.experts.0.w1.trellis") and rd.has(f"{pfx}layers.{li}.ffn.experts.0.w2.trellis"):
                    self._hf_layers[li] = f"{pfx}layers.{li}.ffn"
                    break

    def available_layers(self) -> set[int]:
        return set(self._packed_layer_files.keys()) | set(self._canonical_layers.keys()) | set(self._hf_layers.keys())

    def has_layer(self, li: int) -> bool:
        return li in self._packed_layer_files or li in self._canonical_layers or li in self._hf_layers

    def load_bank(
        self,
        li: int,
        proj_name: str,
        *,
        n_experts: int,
        expected_k: int,
        expected_n: int,
        dry_run: bool,
        verify_all_mul1: bool,
    ) -> tuple[list[int], int, bytes | None, list[int], int, bytes | None, list[int], int, bytes | None, int, int]:
        """Returns `(t_sh, t_nb, t_raw, u_sh, u_nb, u_raw, v_sh, v_nb, v_raw, bits_x2, mul1_count)`."""
        assert proj_name in ("w1", "w2")
        if li in self._packed_layer_files:
            fp = self._packed_layer_files[li]
            sub = "up" if proj_name == "w1" else "dn"
            sh = pm.RawSafetensorsShard(fp)
            try:
                if "mul1" not in sh.meta:
                    raise ValueError(f"Missing EXL3 mul1 marker in stacked expert overlay '{fp}'")
                m_dt, m_sh, m_nb = sh.info("mul1")
                if not dry_run or verify_all_mul1:
                    _, _, m_raw = sh.read_raw("mul1")
                    _validate_mul1_value(f"{fp.name}:mul1", m_dt, m_sh, m_raw, m_nb, must_read=True)
                else:
                    _validate_mul1_value(f"{fp.name}:mul1", m_dt, m_sh, None, m_nb, must_read=False)

                tk, uk, vk = f"{sub}.trellis", f"{sub}.suh", f"{sub}.svh"
                t_dt, t_sh, t_nb = sh.info(tk)
                u_dt, u_sh, u_nb = sh.info(uk)
                v_dt, v_sh, v_nb = sh.info(vk)
                if u_dt != "F16" or u_sh != [n_experts, expected_k]:
                    raise ValueError(f"{fp.name}:{uk}: expected F16 [{n_experts}, {expected_k}], got {u_dt} {u_sh}")
                if v_dt != "F16" or v_sh != [n_experts, expected_n]:
                    raise ValueError(f"{fp.name}:{vk}: expected F16 [{n_experts}, {expected_n}], got {v_dt} {v_sh}")
                if len(t_sh) != 4 or t_sh[0] != n_experts:
                    raise ValueError(f"{fp.name}:{tk}: expected 4D trellis [{n_experts}, K/16, N/16, 8*bits_x2], got {t_sh}")
                bits_x2 = _validate_trellis_shape(f"{fp.name}:{tk}", t_dt, t_sh[1:], expected_k, expected_n)
                if dry_run:
                    return t_sh, t_nb, None, u_sh, u_nb, None, v_sh, v_nb, None, bits_x2, 1
                _, _, t_raw = sh.read_raw(tk)
                _, _, u_raw = sh.read_raw(uk)
                _, _, v_raw = sh.read_raw(vk)
                return t_sh, len(t_raw), t_raw, u_sh, len(u_raw), u_raw, v_sh, len(v_raw), v_raw, bits_x2, 1
            finally:
                sh.close()

        assert self._reader is not None
        rd = self._reader
        if li in self._canonical_layers:
            base = f"{self._canonical_layers[li]}.experts_{proj_name}"
            mk = f"{base}.mul1" if rd.has(f"{base}.mul1") else ("mul1" if rd.has("mul1") else None)
            if mk is None:
                raise ValueError(f"Missing EXL3 mul1 marker for canonical stacked expert overlay '{base}'")
            m_dt, m_sh, m_nb = rd.info(mk)
            if not dry_run and verify_all_mul1:
                _, _, m_raw = rd.read_raw(mk)
                _validate_mul1_value(mk, m_dt, m_sh, m_raw, m_nb, must_read=True)
            else:
                _validate_mul1_value(mk, m_dt, m_sh, None, m_nb, must_read=False)

            tk, uk, vk = f"{base}.trellis", f"{base}.suh", f"{base}.svh"
            t_dt, t_sh, t_nb = rd.info(tk)
            u_dt, u_sh, u_nb = rd.info(uk)
            v_dt, v_sh, v_nb = rd.info(vk)
            if u_dt != "F16" or u_sh != [n_experts, expected_k]:
                raise ValueError(f"{uk}: expected F16 [{n_experts}, {expected_k}], got {u_dt} {u_sh}")
            if v_dt != "F16" or v_sh != [n_experts, expected_n]:
                raise ValueError(f"{vk}: expected F16 [{n_experts}, {expected_n}], got {v_dt} {v_sh}")
            if len(t_sh) != 4 or t_sh[0] != n_experts:
                raise ValueError(f"{tk}: expected 4D trellis [{n_experts}, K/16, N/16, 8*bits_x2], got {t_sh}")
            bits_x2 = _validate_trellis_shape(tk, t_dt, t_sh[1:], expected_k, expected_n)
            if dry_run:
                return t_sh, t_nb, None, u_sh, u_nb, None, v_sh, v_nb, None, bits_x2, 1
            _, _, t_raw = rd.read_raw(tk)
            _, _, u_raw = rd.read_raw(uk)
            _, _, v_raw = rd.read_raw(vk)
            return t_sh, len(t_raw), t_raw, u_sh, len(u_raw), u_raw, v_sh, len(v_raw), v_raw, bits_x2, 1

        if li in self._hf_layers:
            layer_ffn_src = self._hf_layers[li]
            e0_base = f"{layer_ffn_src}.experts.0.{proj_name}"
            t_dt0, t_sh0, t_nb0 = rd.info(f"{e0_base}.trellis")
            u_dt0, u_sh0, u_nb0 = rd.info(f"{e0_base}.suh")
            v_dt0, v_sh0, v_nb0 = rd.info(f"{e0_base}.svh")
            if u_dt0 != "F16" or u_sh0 != [expected_k] or v_dt0 != "F16" or v_sh0 != [expected_n]:
                raise ValueError(
                    f"{e0_base}: expected F16 suh[{expected_k}]/svh[{expected_n}], got {u_dt0}{u_sh0}/{v_dt0}{v_sh0}"
                )
            bits_x2 = _validate_trellis_shape(f"{e0_base}.trellis", t_dt0, t_sh0, expected_k, expected_n)
            k_tiles, n_tiles, last_dim = t_sh0
            mul1_cnt = 0
            for e in range(n_experts):
                eb = f"{layer_ffn_src}.experts.{e}.{proj_name}"
                t_dt, t_sh, _ = rd.info(f"{eb}.trellis")
                u_dt, u_sh, _ = rd.info(f"{eb}.suh")
                v_dt, v_sh, _ = rd.info(f"{eb}.svh")
                if (t_dt, t_sh) != (t_dt0, t_sh0) or (u_dt, u_sh) != (u_dt0, u_sh0) or (v_dt, v_sh) != (v_dt0, v_sh0):
                    raise ValueError(
                        f"Non-uniform overlay expert shape/bitrate in {layer_ffn_src}.{proj_name} at e={e}: "
                        f"got {(t_dt, t_sh)} vs e=0 {(t_dt0, t_sh0)}"
                    )
                if dry_run:
                    mk = f"{eb}.mul1"
                    if not rd.has(mk):
                        raise ValueError(f"Missing EXL3 mul1 marker '{mk}'")
                    m_dt, m_sh, m_nb = rd.info(mk)
                    if e == 0:
                        _, _, m_raw = rd.read_raw(mk)
                        _validate_mul1_value(mk, m_dt, m_sh, m_raw, m_nb, must_read=True)
                    else:
                        _validate_mul1_value(mk, m_dt, m_sh, None, m_nb, must_read=False)
                    mul1_cnt += 1
            out_t_sh = [n_experts, k_tiles, n_tiles, last_dim]
            out_u_sh = [n_experts, expected_k]
            out_v_sh = [n_experts, expected_n]
            if dry_run:
                return (
                    out_t_sh, n_experts * t_nb0, None,
                    out_u_sh, n_experts * u_nb0, None,
                    out_v_sh, n_experts * v_nb0, None,
                    bits_x2, mul1_cnt,
                )
            t_buf = bytearray(n_experts * t_nb0)
            u_buf = bytearray(n_experts * u_nb0)
            v_buf = bytearray(n_experts * v_nb0)
            t_mv, u_mv, v_mv = memoryview(t_buf), memoryview(u_buf), memoryview(v_buf)
            order = sorted(range(n_experts), key=lambda e: rd.shard_offset(f"{layer_ffn_src}.experts.{e}.{proj_name}.trellis"))
            for e in order:
                eb = f"{layer_ffn_src}.experts.{e}.{proj_name}"
                mk = f"{eb}.mul1"
                if not rd.has(mk):
                    raise ValueError(f"Missing EXL3 mul1 marker '{mk}'")
                m_dt, m_sh, m_nb = rd.info(mk)
                if verify_all_mul1:
                    _, _, m_raw = rd.read_raw(mk)
                    _validate_mul1_value(mk, m_dt, m_sh, m_raw, m_nb, must_read=True)
                else:
                    _validate_mul1_value(mk, m_dt, m_sh, None, m_nb, must_read=False)
                mul1_cnt += 1
                _, _, t_raw = rd.read_raw(f"{eb}.trellis")
                _, _, u_raw = rd.read_raw(f"{eb}.suh")
                _, _, v_raw = rd.read_raw(f"{eb}.svh")
                t_mv[e * t_nb0 : (e + 1) * t_nb0] = t_raw
                u_mv[e * u_nb0 : (e + 1) * u_nb0] = u_raw
                v_mv[e * v_nb0 : (e + 1) * v_nb0] = v_raw
            return (
                out_t_sh, len(t_buf), bytes(t_buf),
                out_u_sh, len(u_buf), bytes(u_buf),
                out_v_sh, len(v_buf), bytes(v_buf),
                bits_x2, mul1_cnt,
            )

        raise KeyError(f"Expert overlay '{self.path}' does not contain MoE layer {li}")

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()
            self._reader = None


def pack_nemochonk_exl3_checkpoint(
    ckpt_dir: Path,
    out_path: Path | None,
    *,
    model_name: str = "NemoChonk-Nano-95B-A7B-EXL3",
    magic: bytes = po.JANE_MAGIC,
    dry_run: bool = False,
    verify_all_mul1: bool = True,
    overlay_trunk: Path | None = None,
    overlay_lm_head: Path | None = None,
    overlay_experts: Path | None = None,
    overlay_expert_layers: list[int] | set[int] | None = None,
    allow_base_mismatch: bool = False,
) -> dict[str, Any]:
    """Zero-re-quant EXL3 passthrough packer from ExLlamaV3 safetensors -> Phylotic `.jane` v2."""
    assert magic in po.VALID_MAGICS
    if not dry_run and out_path is None:
        raise ValueError("out_path is required unless dry_run=True")
    if overlay_expert_layers is not None and overlay_experts is None:
        raise ValueError("--overlay-expert-layers requires --overlay-experts")

    t0 = time.perf_counter()
    cfg = _parse_nemochonk_config(ckpt_dir)
    blocks = cfg["blocks"]
    blocks_by_idx = {b["block_idx"]: b for b in blocks}
    moe_block_indices = {b["block_idx"] for b in blocks if b["ffn_type"] == "moe"}
    n_layers = cfg["n_layers"]
    n_experts = cfg["n_experts"]
    H = cfg["hidden_size"]
    V = cfg["vocab_size"]

    has_any_overlay = any(x is not None for x in (overlay_trunk, overlay_lm_head, overlay_experts))
    guard_reports: dict[str, Any] = {}
    if overlay_trunk is not None:
        guard_reports["trunk"] = _verify_overlay_base_compatibility(
            ckpt_dir, overlay_trunk, "trunk", allow_base_mismatch
        )
    if overlay_lm_head is not None:
        guard_reports["lm_head"] = _verify_overlay_base_compatibility(
            ckpt_dir, overlay_lm_head, "lm_head", allow_base_mismatch
        )
    if overlay_experts is not None:
        guard_reports["experts"] = _verify_overlay_base_compatibility(
            ckpt_dir, overlay_experts, "experts", allow_base_mismatch
        )

    trunk_ov_rd: _OverlayTensorReader | None = None
    lm_head_ov_rd: _OverlayTensorReader | None = None
    experts_ov_src: _ExpertOverlaySource | None = None
    target_expert_layers: set[int] = set()

    rd = pm.CheckpointReader(ckpt_dir)
    try:
        if overlay_trunk is not None:
            trunk_ov_rd = _OverlayTensorReader(overlay_trunk)
        if overlay_lm_head is not None:
            lm_head_ov_rd = _OverlayTensorReader(overlay_lm_head)
        if overlay_experts is not None:
            experts_ov_src = _ExpertOverlaySource(overlay_experts, moe_block_indices)
            avail_exp_layers = experts_ov_src.available_layers()
            if overlay_expert_layers is not None:
                req_layers = sorted(set(int(x) for x in overlay_expert_layers))
                non_moe = [li for li in req_layers if li not in moe_block_indices]
                if non_moe:
                    raise ValueError(
                        f"--overlay-expert-layers contains non-MoE or out-of-range block indices: {non_moe} "
                        f"(valid MoE blocks: {sorted(moe_block_indices)})"
                    )
                missing = [li for li in req_layers if li not in avail_exp_layers]
                if missing:
                    raise ValueError(
                        f"--overlay-experts '{overlay_experts}' is missing requested MoE layers {missing} "
                        f"(available: {sorted(avail_exp_layers)})"
                    )
                target_expert_layers = set(req_layers)
            else:
                target_expert_layers = avail_exp_layers & moe_block_indices
                if not target_expert_layers:
                    raise ValueError(
                        f"--overlay-experts '{overlay_experts}' matched 0 MoE layers "
                        f"(expected layers in {sorted(moe_block_indices)})"
                    )

        pfx = "model.language_model." if rd.has("model.language_model.embed_tokens.weight") else "model."
        if not rd.has(f"{pfx}embed_tokens.weight"):
            raise ValueError(f"Missing '{pfx}embed_tokens.weight' in {ckpt_dir}")

        wr = None if dry_run else po.OptcContainerWriter(
            stream_dir=out_path.parent if (out_path is not None and n_layers >= 8) else None
        )
        counts: dict[str, Any] = {
            "exl3_dense_linears": 0,
            "exl3_moe_banks": 0,
            "fp16_weights": 0,
            "bf16_weights": 0,
            "fp32_params": 0,
            "verified_mul1_markers": 0,
            "skipped_vision_or_mtp": 0,
            "total_payload_bytes": 0,
            "total_jane_tensors": 0,
        }
        bitrate_hist: dict[str, int] = {}
        spliced_trunk_projs: list[str] = []
        spliced_lm_head_bpw: str | None = None
        spliced_expert_layer_bpw: dict[str, str] = {}

        def record_tensor(name: str, fmt: int, shape: list[int], raw: bytes | None, nbytes: int) -> None:
            assert len(name.encode("utf-8")) < 128, f"Tensor name >= 128 bytes: {name}"
            assert 1 <= len(shape) <= 4, f"Tensor ndim not in 1..4: {name} {shape}"
            counts["total_payload_bytes"] += nbytes
            counts["total_jane_tensors"] += 1
            if wr is not None:
                assert raw is not None and len(raw) == nbytes
                wr.add(name, fmt, shape, raw)

        def check_mul1(src_base: str, must_read: bool) -> None:
            mk = f"{src_base}.mul1"
            if not rd.has(mk):
                raise ValueError(f"Missing EXL3 mul1 marker '{mk}' (only mul1 codebook 0x83DCD12D is supported)")
            if dry_run and not must_read:
                dt, sh, nb = rd.info(mk)
                _validate_mul1_value(mk, dt, sh, None, nb, must_read=False)
                rd.consumed.add(mk)
                counts["verified_mul1_markers"] += 1
                return
            dt, sh, raw = rd.read_raw(mk)
            _validate_mul1_value(mk, dt, sh, raw, len(raw), must_read=True)
            counts["verified_mul1_markers"] += 1

        def check_overlay_mul1(ov_rd: _OverlayTensorReader, ov_base: str, must_read: bool) -> None:
            mk = f"{ov_base}.mul1"
            if not ov_rd.has(mk):
                raise ValueError(
                    f"Missing EXL3 mul1 marker '{mk}' in overlay '{ov_rd.path}' "
                    f"(only mul1 codebook 0x83DCD12D is supported)"
                )
            if dry_run and not must_read:
                dt, sh, nb = ov_rd.info(mk)
                _validate_mul1_value(mk, dt, sh, None, nb, must_read=False)
                counts["verified_mul1_markers"] += 1
                return
            dt, sh, raw = ov_rd.read_raw(mk)
            _validate_mul1_value(mk, dt, sh, raw, len(raw), must_read=True)
            counts["verified_mul1_markers"] += 1

        def add_fp32(dst_name: str, src_key: str) -> None:
            if dry_run:
                _, sh, _ = rd.info(src_key)
                rd.consumed.add(src_key)
                nbytes = int(np.prod(sh)) * 4
                record_tensor(dst_name, po.FMT_FP32, sh, None, nbytes)
            else:
                arr = np.ascontiguousarray(rd.read_f32(src_key), dtype=np.float32)
                raw = arr.tobytes()
                record_tensor(dst_name, po.FMT_FP32, list(arr.shape), raw, len(raw))
            counts["fp32_params"] += 1

        def add_fp16_exact(dst_name: str, src_key: str) -> None:
            if dry_run:
                dt, sh, nb = rd.info(src_key)
                rd.consumed.add(src_key)
                nbytes = nb if dt == "F16" else int(np.prod(sh)) * 2
                record_tensor(dst_name, FMT_FP16, sh, None, nbytes)
            else:
                dt, sh, raw = rd.read_raw(src_key)
                if dt == "F16":
                    record_tensor(dst_name, FMT_FP16, sh, raw, len(raw))
                else:
                    arr = np.ascontiguousarray(rd.read_f32(src_key), dtype=np.float16)
                    b = arr.tobytes()
                    record_tensor(dst_name, FMT_FP16, list(arr.shape), b, len(b))
            counts["fp16_weights"] += 1

        def add_bf16_exact(dst_name: str, src_key: str) -> None:
            if dry_run:
                dt, sh, nb = rd.info(src_key)
                rd.consumed.add(src_key)
                nbytes = nb if dt == "BF16" else int(np.prod(sh)) * 2
                record_tensor(dst_name, po.FMT_BF16, sh, None, nbytes)
            else:
                dt, sh, raw = rd.read_raw(src_key)
                if dt == "BF16":
                    record_tensor(dst_name, po.FMT_BF16, sh, raw, len(raw))
                else:
                    arr = rd.read_f32(src_key)
                    b = pm._f32_to_bf16_bytes(arr)
                    record_tensor(dst_name, po.FMT_BF16, list(arr.shape), b, len(b))
            counts["bf16_weights"] += 1

        def pack_exl3_linear(dst_base: str, src_base: str, *, blk: dict[str, Any] | None = None) -> None:
            tk = f"{src_base}.trellis"
            uk = f"{src_base}.suh"
            vk = f"{src_base}.svh"

            ov_rd: _OverlayTensorReader | None = None
            ov_base: str | None = None
            ov_role: str | None = None
            if dst_base == "lm_head":
                if lm_head_ov_rd is not None:
                    ov_base = _resolve_linear_overlay_base(lm_head_ov_rd, dst_base, None)
                    if ov_base is None:
                        raise ValueError(
                            f"--overlay-lm-head '{overlay_lm_head}' contains no matching lm_head/output EXL3 triplet"
                        )
                    ov_rd = lm_head_ov_rd
                    ov_role = "lm_head"
                elif trunk_ov_rd is not None:
                    ov_base = _resolve_linear_overlay_base(trunk_ov_rd, dst_base, None)
                    if ov_base is not None:
                        ov_rd = trunk_ov_rd
                        ov_role = "lm_head"
            elif trunk_ov_rd is not None:
                ov_base = _resolve_linear_overlay_base(trunk_ov_rd, dst_base, blk)
                if ov_base is not None:
                    ov_rd = trunk_ov_rd
                    ov_role = "trunk"

            if ov_rd is not None and ov_base is not None:
                # Validate base dims (header-only) and mark base keys consumed without disk seeks
                _, bu_sh, _ = rd.info(uk)
                _, bv_sh, _ = rd.info(vk)
                base_k, base_n = bu_sh[0], bv_sh[0]
                rd.consumed.update((tk, uk, vk))
                if rd.has(f"{src_base}.mul1"):
                    rd.consumed.add(f"{src_base}.mul1")

                check_overlay_mul1(ov_rd, ov_base, must_read=(not dry_run and verify_all_mul1))
                ov_tk, ov_uk, ov_vk = f"{ov_base}.trellis", f"{ov_base}.suh", f"{ov_base}.svh"
                t_dt, t_sh, t_nb = ov_rd.info(ov_tk)
                u_dt, u_sh, u_nb = ov_rd.info(ov_uk)
                v_dt, v_sh, v_nb = ov_rd.info(ov_vk)
                if u_dt != "F16" or u_sh != [base_k]:
                    raise ValueError(
                        f"Overlay {ov_uk}: expected 1D F16 suh[{base_k}] matching base '{dst_base}', got {u_dt} {u_sh}"
                    )
                if v_dt != "F16" or v_sh != [base_n]:
                    raise ValueError(
                        f"Overlay {ov_vk}: expected 1D F16 svh[{base_n}] matching base '{dst_base}', got {v_dt} {v_sh}"
                    )
                bits_x2 = _validate_trellis_shape(ov_tk, t_dt, t_sh, base_k, base_n)
                bpw_key = f"{bits_x2 / 2.0:.1f}"
                bitrate_hist[bpw_key] = bitrate_hist.get(bpw_key, 0) + 1

                if dry_run:
                    record_tensor(f"{dst_base}.trellis", FMT_EXL3_MUL1, t_sh, None, t_nb)
                    record_tensor(f"{dst_base}.suh", FMT_FP16, u_sh, None, u_nb)
                    record_tensor(f"{dst_base}.svh", FMT_FP16, v_sh, None, v_nb)
                else:
                    _, _, t_raw = ov_rd.read_raw(ov_tk)
                    _, _, u_raw = ov_rd.read_raw(ov_uk)
                    _, _, v_raw = ov_rd.read_raw(ov_vk)
                    record_tensor(f"{dst_base}.trellis", FMT_EXL3_MUL1, t_sh, t_raw, len(t_raw))
                    record_tensor(f"{dst_base}.suh", FMT_FP16, u_sh, u_raw, len(u_raw))
                    record_tensor(f"{dst_base}.svh", FMT_FP16, v_sh, v_raw, len(v_raw))
                if ov_role == "lm_head":
                    nonlocal spliced_lm_head_bpw
                    spliced_lm_head_bpw = bpw_key
                else:
                    spliced_trunk_projs.append(dst_base)
                counts["exl3_dense_linears"] += 1
                return

            check_mul1(src_base, must_read=(not dry_run and verify_all_mul1))

            t_dt, t_sh, t_nb = rd.info(tk)
            u_dt, u_sh, u_nb = rd.info(uk)
            v_dt, v_sh, v_nb = rd.info(vk)
            if u_dt != "F16" or len(u_sh) != 1:
                raise ValueError(f"{uk}: expected 1D F16 suh, got {u_dt} {u_sh}")
            if v_dt != "F16" or len(v_sh) != 1:
                raise ValueError(f"{vk}: expected 1D F16 svh, got {v_dt} {v_sh}")
            bits_x2 = _validate_trellis_shape(tk, t_dt, t_sh, u_sh[0], v_sh[0])
            bpw_key = f"{bits_x2 / 2.0:.1f}"
            bitrate_hist[bpw_key] = bitrate_hist.get(bpw_key, 0) + 1

            if dry_run:
                rd.consumed.update((tk, uk, vk))
                record_tensor(f"{dst_base}.trellis", FMT_EXL3_MUL1, t_sh, None, t_nb)
                record_tensor(f"{dst_base}.suh", FMT_FP16, u_sh, None, u_nb)
                record_tensor(f"{dst_base}.svh", FMT_FP16, v_sh, None, v_nb)
            else:
                _, _, t_raw = rd.read_raw(tk)
                _, _, u_raw = rd.read_raw(uk)
                _, _, v_raw = rd.read_raw(vk)
                record_tensor(f"{dst_base}.trellis", FMT_EXL3_MUL1, t_sh, t_raw, len(t_raw))
                record_tensor(f"{dst_base}.suh", FMT_FP16, u_sh, u_raw, len(u_raw))
                record_tensor(f"{dst_base}.svh", FMT_FP16, v_sh, v_raw, len(v_raw))
            counts["exl3_dense_linears"] += 1

        def pack_exl3_expert_bank(dst_base: str, layer_ffn_src: str, proj_name: str, *, block_idx: int) -> None:
            if experts_ov_src is not None and block_idx in target_expert_layers:
                e0_base = f"{layer_ffn_src}.experts.0.{proj_name}"
                u_dt0, u_sh0, _ = rd.info(f"{e0_base}.suh")
                v_dt0, v_sh0, _ = rd.info(f"{e0_base}.svh")
                if u_dt0 != "F16" or len(u_sh0) != 1 or v_dt0 != "F16" or len(v_sh0) != 1:
                    raise ValueError(f"{e0_base}: bad suh/svh dtype/shape: {u_dt0}{u_sh0}, {v_dt0}{v_sh0}")
                expected_k, expected_n = u_sh0[0], v_sh0[0]
                for e in range(n_experts):
                    eb = f"{layer_ffn_src}.experts.{e}.{proj_name}"
                    rd.consumed.update((f"{eb}.trellis", f"{eb}.suh", f"{eb}.svh"))
                    if rd.has(f"{eb}.mul1"):
                        rd.consumed.add(f"{eb}.mul1")

                t_sh, t_nb, t_raw, u_sh, u_nb, u_raw, v_sh, v_nb, v_raw, bits_x2, mul1_cnt = experts_ov_src.load_bank(
                    block_idx,
                    proj_name,
                    n_experts=n_experts,
                    expected_k=expected_k,
                    expected_n=expected_n,
                    dry_run=dry_run,
                    verify_all_mul1=verify_all_mul1,
                )
                bpw_key = f"{bits_x2 / 2.0:.1f}"
                bitrate_hist[bpw_key] = bitrate_hist.get(bpw_key, 0) + n_experts
                counts["verified_mul1_markers"] += mul1_cnt
                record_tensor(f"{dst_base}.trellis", FMT_EXL3_MUL1, t_sh, t_raw, t_nb)
                record_tensor(f"{dst_base}.suh", FMT_FP16, u_sh, u_raw, u_nb)
                record_tensor(f"{dst_base}.svh", FMT_FP16, v_sh, v_raw, v_nb)
                spliced_expert_layer_bpw[str(block_idx)] = bpw_key
                counts["exl3_moe_banks"] += 1
                return

            # Verify uniform shape & dtype across all E experts first (header-only, zero disk seeks!)
            e0_base = f"{layer_ffn_src}.experts.0.{proj_name}"
            t_dt0, t_sh0, t_nb0 = rd.info(f"{e0_base}.trellis")
            u_dt0, u_sh0, u_nb0 = rd.info(f"{e0_base}.suh")
            v_dt0, v_sh0, v_nb0 = rd.info(f"{e0_base}.svh")
            if u_dt0 != "F16" or len(u_sh0) != 1 or v_dt0 != "F16" or len(v_sh0) != 1:
                raise ValueError(f"{e0_base}: bad suh/svh dtype/shape: {u_dt0}{u_sh0}, {v_dt0}{v_sh0}")
            bits_x2 = _validate_trellis_shape(f"{e0_base}.trellis", t_dt0, t_sh0, u_sh0[0], v_sh0[0])
            bpw_key = f"{bits_x2 / 2.0:.1f}"
            bitrate_hist[bpw_key] = bitrate_hist.get(bpw_key, 0) + n_experts

            k_tiles, n_tiles, last_dim = t_sh0
            k_dim, n_dim = u_sh0[0], v_sh0[0]

            for e in range(n_experts):
                eb = f"{layer_ffn_src}.experts.{e}.{proj_name}"
                t_dt, t_sh, _ = rd.info(f"{eb}.trellis")
                u_dt, u_sh, _ = rd.info(f"{eb}.suh")
                v_dt, v_sh, _ = rd.info(f"{eb}.svh")
                if (t_dt, t_sh) != (t_dt0, t_sh0) or (u_dt, u_sh) != (u_dt0, u_sh0) or (v_dt, v_sh) != (v_dt0, v_sh0):
                    raise ValueError(
                        f"Non-uniform expert shape/bitrate in {layer_ffn_src}.{proj_name} at e={e}: "
                        f"got {(t_dt, t_sh)} vs e=0 {(t_dt0, t_sh0)}"
                    )
                if dry_run:
                    check_mul1(eb, must_read=(e == 0))
                    rd.consumed.update((f"{eb}.trellis", f"{eb}.suh", f"{eb}.svh"))

            if dry_run:
                record_tensor(f"{dst_base}.trellis", FMT_EXL3_MUL1, [n_experts, k_tiles, n_tiles, last_dim], None, n_experts * t_nb0)
                record_tensor(f"{dst_base}.suh", FMT_FP16, [n_experts, k_dim], None, n_experts * u_nb0)
                record_tensor(f"{dst_base}.svh", FMT_FP16, [n_experts, n_dim], None, n_experts * v_nb0)
                counts["exl3_moe_banks"] += 1
                return

            # Full pack: read experts in physical (shard, offset) order for sequential HDD speed!
            t_buf = bytearray(n_experts * t_nb0)
            u_buf = bytearray(n_experts * u_nb0)
            v_buf = bytearray(n_experts * v_nb0)
            t_mv = memoryview(t_buf)
            u_mv = memoryview(u_buf)
            v_mv = memoryview(v_buf)

            order = sorted(
                range(n_experts),
                key=lambda e: _shard_offset(rd, f"{layer_ffn_src}.experts.{e}.{proj_name}.trellis"),
            )
            for e in order:
                eb = f"{layer_ffn_src}.experts.{e}.{proj_name}"
                check_mul1(eb, must_read=verify_all_mul1)
                _, _, t_raw = rd.read_raw(f"{eb}.trellis")
                _, _, u_raw = rd.read_raw(f"{eb}.suh")
                _, _, v_raw = rd.read_raw(f"{eb}.svh")
                t_mv[e * t_nb0 : (e + 1) * t_nb0] = t_raw
                u_mv[e * u_nb0 : (e + 1) * u_nb0] = u_raw
                v_mv[e * v_nb0 : (e + 1) * v_nb0] = v_raw

            record_tensor(f"{dst_base}.trellis", FMT_EXL3_MUL1, [n_experts, k_tiles, n_tiles, last_dim], bytes(t_buf), len(t_buf))
            record_tensor(f"{dst_base}.suh", FMT_FP16, [n_experts, k_dim], bytes(u_buf), len(u_buf))
            record_tensor(f"{dst_base}.svh", FMT_FP16, [n_experts, n_dim], bytes(v_buf), len(v_buf))
            counts["exl3_moe_banks"] += 1

        # 1) Top-level text weights
        _, emb_sh, _ = rd.info(f"{pfx}embed_tokens.weight")
        if emb_sh != [V, H]:
            raise ValueError(f"embed_tokens shape {emb_sh} != [{V}, {H}]")
        add_bf16_exact("embed_tokens.weight", f"{pfx}embed_tokens.weight")
        add_fp32("wide_residual_readout.read_logit", f"{pfx}wide_residual_readout.read_logit")
        add_fp32("final_norm.weight", f"{pfx}norm.weight")

        lm_base = "lm_head" if rd.has("lm_head.trellis") else f"{pfx}lm_head"
        pack_exl3_linear("lm_head", lm_base)

        # 2) All L decoder blocks in exact `hybrid_layer_pattern` order
        for blk in blocks:
            li = blk["block_idx"]
            mixer_type = blk["mixer_type"]
            ffn_type = blk["ffn_type"]
            lp = f"{pfx}layers.{li}"
            op = f"layers.{li}"

            # Attention norm & 3-stream WideResidual connection
            add_fp32(f"{op}.attention_norm.weight", f"{lp}.attention_norm.weight")
            add_fp32(f"{op}.attention_connection.reader.read_logit", f"{lp}.attention_connection.reader.read_logit")
            add_fp32(f"{op}.attention_connection.writer.retention_logit", f"{lp}.attention_connection.writer.retention_logit")
            add_fp32(f"{op}.attention_connection.writer.write_logit", f"{lp}.attention_connection.writer.write_logit")

            # Mixer
            if mixer_type == "gdp":
                for proj in ("q_proj", "k_proj", "v_proj", "o_gate_proj", "o_proj"):
                    pack_exl3_linear(f"{op}.mixer.{proj}", f"{lp}.mixer.{proj}", blk=blk)
                add_fp16_exact(f"{op}.mixer.beta_proj.weight", f"{lp}.mixer.beta_proj.weight")
                add_fp16_exact(f"{op}.mixer.decay_proj.weight", f"{lp}.mixer.decay_proj.weight")
                add_bf16_exact(f"{op}.mixer.conv1d.weight", f"{lp}.mixer.conv1d.weight")
                add_fp32(f"{op}.mixer.A_log", f"{lp}.mixer.A_log")
                add_fp32(f"{op}.mixer.dt_bias", f"{lp}.mixer.dt_bias")
                add_fp32(f"{op}.mixer.o_norm.weight", f"{lp}.mixer.o_norm.weight")
            elif mixer_type == "sparse_mqa":
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    pack_exl3_linear(f"{op}.mixer.{proj}", f"{lp}.mixer.{proj}", blk=blk)
                for idx_w in ("indexer_wq_b", "indexer_wk", "indexer_weights_proj"):
                    add_fp16_exact(f"{op}.mixer.{idx_w}.weight", f"{lp}.mixer.{idx_w}.weight")
                for idx_n in ("indexer_q_input_norm", "indexer_k_norm"):
                    add_fp32(f"{op}.mixer.{idx_n}.weight", f"{lp}.mixer.{idx_n}.weight")
                    add_fp32(f"{op}.mixer.{idx_n}.bias", f"{lp}.mixer.{idx_n}.bias")
            else:
                raise ValueError(f"Unsupported mixer_type: {mixer_type}")

            # FFN (dense | moe | none)
            if ffn_type == "dense":
                add_fp32(f"{op}.ffn_norm.weight", f"{lp}.ffn_norm.weight")
                add_fp32(f"{op}.ffn_connection.reader.read_logit", f"{lp}.ffn_connection.reader.read_logit")
                add_fp32(f"{op}.ffn_connection.writer.retention_logit", f"{lp}.ffn_connection.writer.retention_logit")
                add_fp32(f"{op}.ffn_connection.writer.write_logit", f"{lp}.ffn_connection.writer.write_logit")
                pack_exl3_linear(f"{op}.ffn.w1", f"{lp}.ffn.w1", blk=blk)
                pack_exl3_linear(f"{op}.ffn.w2", f"{lp}.ffn.w2", blk=blk)
            elif ffn_type == "moe":
                add_fp32(f"{op}.ffn_norm.weight", f"{lp}.ffn_norm.weight")
                add_fp32(f"{op}.ffn_connection.reader.read_logit", f"{lp}.ffn_connection.reader.read_logit")
                add_fp32(f"{op}.ffn_connection.writer.retention_logit", f"{lp}.ffn_connection.writer.retention_logit")
                add_fp32(f"{op}.ffn_connection.writer.write_logit", f"{lp}.ffn_connection.writer.write_logit")
                add_fp32(f"{op}.ffn.shortcut_moe_reader.read_logit", f"{lp}.ffn.shortcut_moe_reader.read_logit")
                add_fp32(f"{op}.ffn.shortcut_moe_pre_norm.weight", f"{lp}.ffn.shortcut_moe_pre_norm.weight")
                add_fp32(f"{op}.ffn.routed_expert_norm.weight", f"{lp}.ffn.routed_expert_norm.weight")
                add_fp32(f"{op}.ffn.router_biases", f"{lp}.ffn.router_biases")
                add_fp16_exact(f"{op}.ffn.gate.weight", f"{lp}.ffn.gate.weight")
                for proj in ("shared_w1", "shared_w2", "routed_expert_down_proj", "routed_expert_up_proj"):
                    pack_exl3_linear(f"{op}.ffn.{proj}", f"{lp}.ffn.{proj}", blk=blk)
                pack_exl3_expert_bank(f"{op}.ffn.experts_w1", f"{lp}.ffn", "w1", block_idx=li)
                pack_exl3_expert_bank(f"{op}.ffn.experts_w2", f"{lp}.ffn", "w2", block_idx=li)
            elif ffn_type == "none":
                pass
            else:
                raise ValueError(f"Unsupported ffn_type: {ffn_type}")

            if not dry_run and n_layers >= 16 and ((li + 1) % 8 == 0 or li == 0 or li + 1 == n_layers):
                gb = counts["total_payload_bytes"] / (1024.0 ** 3)
                print(
                    f"[PACK_NEMOCHONK] Layer {li + 1}/{n_layers} ({mixer_type}/{ffn_type}) "
                    f"| {gb:.2f} GiB staged ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

        if trunk_ov_rd is not None and not spliced_trunk_projs and (lm_head_ov_rd is not None or spliced_lm_head_bpw is None):
            raise ValueError(f"--overlay-trunk '{overlay_trunk}' matched 0 trunk projections")

        # 3) Strict unconsumed key audit
        unexpected: list[str] = []
        for k in rd.weight_map:
            if k in rd.consumed:
                continue
            if _should_skip_key(k):
                counts["skipped_vision_or_mtp"] += 1
            else:
                unexpected.append(k)
        if unexpected:
            raise ValueError(f"Unexpected unconsumed checkpoint keys ({len(unexpected)}): {unexpected[:10]}")

        is_mini = n_layers <= 4 and H <= 512
        model_shape_v2 = build_nemochonk_v2_model_shape_meta(
            name=model_name,
            hybrid_layer_pattern=cfg["hybrid_layer_pattern"],
            hidden_size=H,
            vocab_size=V,
            hc_count=cfg["hc_count"],
            n_experts=n_experts,
            moe_top_k=cfg["moe_top_k"],
            moe_intermediate=cfg["moe_intermediate"],
            shared_intermediate=cfg["shared_intermediate"],
            dense_intermediate=cfg["dense_intermediate"],
            moe_latent_dim=cfg["moe_latent_dim"],
            moe_routed_scale=cfg["moe_routed_scale"],
            gdp_qk_heads=cfg["gdp_qk_heads"],
            gdp_v_heads=cfg["gdp_v_heads"],
            gdp_qk_head_dim=cfg["gdp_qk_head_dim"],
            gdp_v_head_dim=cfg["gdp_v_head_dim"],
            gdp_num_householder=cfg["gdp_num_householder"],
            qsa_q_heads=cfg["qsa_q_heads"],
            qsa_kv_heads=cfg["qsa_kv_heads"],
            qsa_head_dim=cfg["qsa_head_dim"],
            idx_n_heads=cfg["idx_n_heads"],
            idx_head_dim=cfg["idx_head_dim"],
            idx_budget=cfg["idx_budget"],
            rms_norm_eps=cfg["rms_norm_eps"],
            post_norm_eps=cfg["post_norm_eps"],
            wide_residual_max_forget=cfg["wide_residual_max_forget"],
            relu2_clamp_scale=cfg["relu2_clamp_scale"],
            bos_token_id=cfg["bos_token_id"],
            pad_token_id=cfg["pad_token_id"],
            eos_token_ids=cfg["eos_token_ids"],
        )

        meta: dict[str, Any] = {
            "arch": "nemochonk_nano_mini" if is_mini else "nemochonk_nano_95b",
            "optc_version": 1,
            "schema_version": 2,
            "arch_family": "nemochonk_latent_moe",
            "tokenizer_type": "tekken",
            "chat_template": "mistral_tekken",
            "source_format": "exl3_mul1",
            "exl3_codebook": "mul1",
            "exl3_mul1_magic": f"0x{MUL1_CODEBOOK_MAGIC:08X}",
            "n_layers": n_layers,
            "hidden_size": H,
            "vocab_size": V,
            "dense_quant": "exl3_mul1",
            "expert_quant": "exl3_mul1",
            "lm_head_quant": "exl3_mul1",
            "embed_quant": "bf16",
            "default_arena_bytes": (128 * 1024 * 1024) if is_mini else (28 * 1024 * 1024 * 1024),
            "default_max_ctx": 512 if is_mini else 65536,
            "bitrate_hist": bitrate_hist,
            "counts": counts,
            "model_shape": model_shape_v2,
        }
        if (ckpt_dir / "tokenizer.json").exists():
            meta["tokenizer_file"] = "tokenizer.json"
        if has_any_overlay:
            ov_meta: dict[str, Any] = {
                "allow_base_mismatch": bool(allow_base_mismatch),
                "guard": guard_reports,
            }
            if overlay_trunk is not None:
                ov_meta["trunk"] = {
                    "source": overlay_trunk.name,
                    "spliced_projections": len(spliced_trunk_projs),
                }
            if overlay_lm_head is not None or spliced_lm_head_bpw is not None:
                ov_meta["lm_head"] = {
                    "source": overlay_lm_head.name if overlay_lm_head is not None else overlay_trunk.name,
                    "bpw": spliced_lm_head_bpw,
                }
            if overlay_experts is not None:
                ov_meta["experts"] = {
                    "source": overlay_experts.name,
                    "layers": sorted(target_expert_layers),
                    "layer_bpw": spliced_expert_layer_bpw,
                }
            meta["overlays"] = ov_meta

        elapsed = time.perf_counter() - t0
        ov_summary = ""
        if has_any_overlay:
            ov_summary = (
                f", overlays=(trunk={len(spliced_trunk_projs)}, lm_head={spliced_lm_head_bpw or 'base'}, "
                f"expert_layers={sorted(target_expert_layers)})"
            )
        if dry_run:
            print(
                f"[DRY_RUN_NEMOCHONK] Verified {model_name} ({n_layers}L, {counts['total_jane_tensors']} .jane tensors, "
                f"{counts['total_payload_bytes'] / (1024.0 ** 3):.3f} GiB payload, "
                f"skipped={counts['skipped_vision_or_mtp']}, bitrates={bitrate_hist}{ov_summary}) in {elapsed:.2f}s",
                flush=True,
            )
            return {"dry_run": True, "meta": meta, "counts": counts}

        assert wr is not None and out_path is not None
        wr.write(out_path, meta, magic=magic)
        total_elapsed = time.perf_counter() - t0
        print(
            f"[PACK_NEMOCHONK] Packed {model_name} ({n_layers}L, {counts['total_jane_tensors']} tensors, "
            f"{out_path.stat().st_size / (1024.0 ** 3):.3f} GiB{ov_summary}) -> {out_path} in {total_elapsed:.2f}s",
            flush=True,
        )
        return {"path": str(out_path), "meta": meta, "counts": counts}
    finally:
        if trunk_ov_rd is not None:
            trunk_ov_rd.close()
        if lm_head_ov_rd is not None:
            lm_head_ov_rd.close()
        if experts_ov_src is not None:
            experts_ov_src.close()
        rd.close()


def _read_jane_container(path: Path) -> tuple[dict[str, Any], dict[str, tuple[int, list[int], bytes]]]:
    raw = path.read_bytes()
    hdr_fmt = "<8sIIQQQQQ"
    ent_fmt = "<128sBBH4IQQQ"
    hdr_sz = struct.calcsize(hdr_fmt)
    ent_sz = struct.calcsize(ent_fmt)
    magic, ver, n_tens, dir_off, data_off, meta_off, meta_bytes, total_bytes = struct.unpack(hdr_fmt, raw[:hdr_sz])
    assert magic in po.VALID_MAGICS and ver == 1 and total_bytes == len(raw)
    assert meta_off % po.ALIGN == 0 and dir_off % po.ALIGN == 0 and data_off % po.ALIGN == 0
    meta = json.loads(raw[meta_off : meta_off + meta_bytes].decode("utf-8"))
    tens: dict[str, tuple[int, list[int], bytes]] = {}
    for i in range(n_tens):
        nb, fmt, ndim, _, s0, s1, s2, s3, off, nbytes, chk = struct.unpack(
            ent_fmt, raw[dir_off + i * ent_sz : dir_off + (i + 1) * ent_sz]
        )
        name = nb.split(b"\x00", 1)[0].decode("utf-8")
        assert off % po.ALIGN == 0
        payload = raw[off : off + nbytes]
        if chk != 0:
            assert po.fnv1a_64(payload) == chk, f"FNV-1a mismatch for {name}"
        tens[name] = (fmt, [s0, s1, s2, s3][:ndim], payload)
    return meta, tens


def run_self_test() -> None:
    """Pure-CPU self-test covering all 4 NemoChonk layer combos (GDP+Dense, GDP+None, QSA+MoE, GDP+MoE),
    EXL3 trellis/suh/svh bit-exact zero-copy passthrough, stacked expert banks, vision/MTP skip,
    bad-mul1 fail-loud, unexpected-key fail-loud, and dry-run parity.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261221)

    H, V = 256, 512
    D_dense = 512
    E, top_k = 8, 2
    L_dim, I_moe = 128, 256
    gdp_h, gdp_dk, gdp_dv, gdp_p = 4, 64, 32, 3
    qsa_hq, qsa_hkv, qsa_d = 4, 1, 64
    idx_h, idx_d = 4, 64
    # Covers ALL 4 combos: L0=(gdp,dense), L1=(gdp,none), L2=(sparse_mqa,moe), L3=(gdp,moe)
    pattern = "M-M*EME"

    cfg_obj = {
        "architectures": ["NemoChonkForConditionalGeneration"],
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 11,
        "hidden_size": H,
        "vocab_size": V,
        "text_config": {
            "hidden_size": H,
            "intermediate_size": D_dense,
            "vocab_size": V,
            "num_hidden_layers": 4,
            "hybrid_layer_pattern": pattern,
            "wide_residual_num_streams": 3,
            "wide_residual_max_forget": 0.1,
            "rms_norm_eps": 1e-5,
            "squared_relu_tanh_clamp_scale": 16.0,
            "gdp_n_qk_heads": gdp_h,
            "gdp_n_v_heads": gdp_h,
            "gdp_qk_head_dim": gdp_dk,
            "gdp_v_head_dim": gdp_dv,
            "gdp_num_householder": gdp_p,
            "gdp_conv_kernel_size": 4,
            "num_attention_heads": qsa_hq,
            "num_key_value_heads": qsa_hkv,
            "head_dim": qsa_d,
            "dsa_n_heads": idx_h,
            "dsa_head_dim": idx_d,
            "dsa_topk": 64,
            "dsa_norm_eps": 1e-6,
            "moe_num_experts": E,
            "moe_num_experts_per_tok": top_k,
            "moe_num_shared_experts": 1,
            "moe_expert_hidden_dim": I_moe,
            "moe_expert_latent_dim": L_dim,
            "moe_routed_scale": 3.16,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 11,
        },
        "quantization_config": {"quant_method": "exl3", "codebook": "mul1", "bits": 2.12},
    }

    mul1_raw = struct.pack("<I", MUL1_CODEBOOK_MAGIC)

    def add_exl3(st: dict, base: str, k_dim: int, n_dim: int, bits_x2: int) -> tuple[bytes, bytes, bytes]:
        tr = rng.integers(-32768, 32768, size=(k_dim // 16, n_dim // 16, 8 * bits_x2), dtype=np.int16)
        suh = rng.standard_normal((k_dim,)).astype(np.float16)
        svh = rng.standard_normal((n_dim,)).astype(np.float16)
        tr_b, su_b, sv_b = tr.tobytes(), suh.tobytes(), svh.tobytes()
        st[f"{base}.trellis"] = ("I16", list(tr.shape), tr_b)
        st[f"{base}.suh"] = ("F16", [k_dim], su_b)
        st[f"{base}.svh"] = ("F16", [n_dim], sv_b)
        st[f"{base}.mul1"] = ("I32", [], mul1_raw)
        return tr_b, su_b, sv_b

    def bf16_rand(shape: tuple[int, ...]) -> tuple[str, list[int], bytes]:
        return ("BF16", list(shape), pm._f32_to_bf16_bytes(rng.standard_normal(shape).astype(np.float32) * 0.1))

    def f16_rand(shape: tuple[int, ...]) -> tuple[str, list[int], bytes]:
        return ("F16", list(shape), (rng.standard_normal(shape) * 0.1).astype(np.float16).tobytes())

    def f32_rand(shape: tuple[int, ...]) -> tuple[str, list[int], bytes]:
        return ("F32", list(shape), (rng.standard_normal(shape) * 0.1).astype(np.float32).tobytes())

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ck = td_p / "mock_nano_exl3"
        ck.mkdir()
        (ck / "config.json").write_text(json.dumps(cfg_obj), encoding="utf-8")

        st: dict[str, tuple[str, list[int], bytes]] = {}
        pfx = "model.language_model."
        st[f"{pfx}embed_tokens.weight"] = bf16_rand((V, H))
        st[f"{pfx}norm.weight"] = bf16_rand((H,))
        st[f"{pfx}wide_residual_readout.read_logit"] = bf16_rand((3,))
        lm_tr_ref, lm_su_ref, lm_sv_ref = add_exl3(st, "lm_head", H, V, 6)  # 3.0 bpw

        # Vision + MTP tensors that MUST be cleanly skipped
        st["model.vision_tower.ln_pre.weight"] = bf16_rand((128,))
        st["model.multi_modal_projector.w_in.weight"] = bf16_rand((128, 128))
        st["mtp.norm.weight"] = bf16_rand((H,))

        q_dim_gdp = gdp_h * gdp_dk           # 256
        k_dim_gdp = gdp_h * gdp_dk * gdp_p   # 768
        v_dim_gdp = gdp_h * gdp_dv * gdp_p   # 384
        o_dim_gdp = gdp_h * gdp_dv           # 128
        conv_c = q_dim_gdp + k_dim_gdp + v_dim_gdp  # 1408

        exp_l2_w1_refs: list[bytes] = []
        blocks = parse_hybrid_layer_pattern(pattern)
        for blk in blocks:
            li = blk["block_idx"]
            lp = f"{pfx}layers.{li}"
            st[f"{lp}.attention_norm.weight"] = bf16_rand((H,))
            st[f"{lp}.attention_connection.reader.read_logit"] = bf16_rand((3,))
            st[f"{lp}.attention_connection.writer.retention_logit"] = bf16_rand((3,))
            st[f"{lp}.attention_connection.writer.write_logit"] = bf16_rand((3,))

            if blk["mixer_type"] == "gdp":
                add_exl3(st, f"{lp}.mixer.q_proj", H, q_dim_gdp, 6)
                add_exl3(st, f"{lp}.mixer.k_proj", H, k_dim_gdp, 6)
                add_exl3(st, f"{lp}.mixer.v_proj", H, v_dim_gdp, 6)
                add_exl3(st, f"{lp}.mixer.o_gate_proj", H, o_dim_gdp, 6)
                add_exl3(st, f"{lp}.mixer.o_proj", o_dim_gdp, H, 6)
                st[f"{lp}.mixer.beta_proj.weight"] = f16_rand((gdp_h * gdp_p, H))
                st[f"{lp}.mixer.decay_proj.weight"] = f16_rand((gdp_h, H))
                st[f"{lp}.mixer.conv1d.weight"] = bf16_rand((conv_c, 1, 4))
                st[f"{lp}.mixer.A_log"] = bf16_rand((gdp_h,))
                st[f"{lp}.mixer.dt_bias"] = bf16_rand((gdp_h,))
                st[f"{lp}.mixer.o_norm.weight"] = bf16_rand((o_dim_gdp,))
            else:
                add_exl3(st, f"{lp}.mixer.q_proj", H, qsa_hq * qsa_d, 6)
                add_exl3(st, f"{lp}.mixer.k_proj", H, qsa_hkv * qsa_d, 6)
                add_exl3(st, f"{lp}.mixer.v_proj", H, qsa_hkv * qsa_d, 6)
                add_exl3(st, f"{lp}.mixer.o_proj", qsa_hq * qsa_d, H, 6)
                st[f"{lp}.mixer.indexer_wq_b.weight"] = f16_rand((idx_h * idx_d, H))
                st[f"{lp}.mixer.indexer_wk.weight"] = f16_rand((idx_d, H))
                st[f"{lp}.mixer.indexer_weights_proj.weight"] = f16_rand((idx_h, H))
                st[f"{lp}.mixer.indexer_q_input_norm.weight"] = f16_rand((H,))
                st[f"{lp}.mixer.indexer_q_input_norm.bias"] = f16_rand((H,))
                st[f"{lp}.mixer.indexer_k_norm.weight"] = f16_rand((idx_d,))
                st[f"{lp}.mixer.indexer_k_norm.bias"] = f16_rand((idx_d,))

            if blk["ffn_type"] == "dense":
                st[f"{lp}.ffn_norm.weight"] = bf16_rand((H,))
                st[f"{lp}.ffn_connection.reader.read_logit"] = bf16_rand((3,))
                st[f"{lp}.ffn_connection.writer.retention_logit"] = bf16_rand((3,))
                st[f"{lp}.ffn_connection.writer.write_logit"] = bf16_rand((3,))
                add_exl3(st, f"{lp}.ffn.w1", H, D_dense, 6)
                add_exl3(st, f"{lp}.ffn.w2", D_dense, H, 6)
            elif blk["ffn_type"] == "moe":
                st[f"{lp}.ffn_norm.weight"] = bf16_rand((H,))
                st[f"{lp}.ffn_connection.reader.read_logit"] = bf16_rand((3,))
                st[f"{lp}.ffn_connection.writer.retention_logit"] = bf16_rand((3,))
                st[f"{lp}.ffn_connection.writer.write_logit"] = bf16_rand((3,))
                st[f"{lp}.ffn.shortcut_moe_reader.read_logit"] = bf16_rand((3,))
                st[f"{lp}.ffn.shortcut_moe_pre_norm.weight"] = bf16_rand((H,))
                st[f"{lp}.ffn.routed_expert_norm.weight"] = bf16_rand((L_dim,))
                st[f"{lp}.ffn.router_biases"] = f32_rand((E,))
                st[f"{lp}.ffn.gate.weight"] = f16_rand((E, H))
                add_exl3(st, f"{lp}.ffn.shared_w1", H, I_moe, 6)
                add_exl3(st, f"{lp}.ffn.shared_w2", I_moe, H, 6)
                add_exl3(st, f"{lp}.ffn.routed_expert_down_proj", H, L_dim, 5)  # 2.5 bpw
                add_exl3(st, f"{lp}.ffn.routed_expert_up_proj", L_dim, H, 5)
                b_x2 = 5 if li == 2 else 4  # L2=2.5 bpw, L3=2.0 bpw
                for e in range(E):
                    tr_b, _, _ = add_exl3(st, f"{lp}.ffn.experts.{e}.w1", L_dim, I_moe, b_x2)
                    add_exl3(st, f"{lp}.ffn.experts.{e}.w2", I_moe, L_dim, b_x2)
                    if li == 2:
                        exp_l2_w1_refs.append(tr_b)

        pm.write_raw_safetensors(ck / "model.safetensors", st)

        # 1) Dry-run verification
        dr = pack_nemochonk_exl3_checkpoint(ck, None, model_name="Mock-NemoChonk-4L", dry_run=True)
        assert dr["counts"]["skipped_vision_or_mtp"] == 3
        assert dr["meta"]["model_shape"]["layer_types"] == ["GDP", "GDP", "QSA", "GDP"]
        assert dr["meta"]["model_shape"]["layer_ffn_types"] == ["dense", "none", "moe", "moe"]
        assert dr["meta"]["model_shape"]["layer_top_k"] == [0, 0, top_k, top_k]

        # 2) Full pack & bit-exact roundtrip
        out_jane = td_p / "mock_nano.jane"
        res = pack_nemochonk_exl3_checkpoint(ck, out_jane, model_name="Mock-NemoChonk-4L")
        assert res["counts"]["total_jane_tensors"] == dr["counts"]["total_jane_tensors"]
        assert res["counts"]["total_payload_bytes"] == dr["counts"]["total_payload_bytes"]

        meta, tens = _read_jane_container(out_jane)
        assert meta["schema_version"] == 2 and meta["arch_family"] == "nemochonk_latent_moe"
        assert tens["lm_head.trellis"][0] == FMT_EXL3_MUL1
        assert tens["lm_head.trellis"][1] == [H // 16, V // 16, 48]
        assert tens["lm_head.trellis"][2] == lm_tr_ref
        assert tens["lm_head.suh"][0] == FMT_FP16 and tens["lm_head.suh"][2] == lm_su_ref
        assert tens["lm_head.svh"][0] == FMT_FP16 and tens["lm_head.svh"][2] == lm_sv_ref
        assert tens["layers.2.ffn.experts_w1.trellis"][1] == [E, L_dim // 16, I_moe // 16, 40]
        assert tens["layers.2.ffn.experts_w1.trellis"][2] == b"".join(exp_l2_w1_refs)
        assert tens["layers.3.ffn.experts_w1.trellis"][1] == [E, L_dim // 16, I_moe // 16, 32]
        assert not any(k.startswith("layers.1.ffn") for k in tens), "Layer 1 (none) must have zero ffn tensors!"

        # 3) Fail-loud on bad mul1 marker
        st_bad_mul1 = dict(st)
        st_bad_mul1["lm_head.mul1"] = ("I32", [], struct.pack("<I", 0xDEADBEEF))
        pm.write_raw_safetensors(ck / "model.safetensors", st_bad_mul1)
        threw = False
        try:
            pack_nemochonk_exl3_checkpoint(ck, td_p / "bad1.jane")
        except ValueError as e:
            threw = "unsupported mul1 codebook" in str(e)
        assert threw, "Bad mul1 marker did NOT fail loud!"

        # 4) Fail-loud on unexpected unconsumed key
        st_bad_key = dict(st)
        st_bad_key["model.language_model.mystery_weight"] = bf16_rand((16,))
        pm.write_raw_safetensors(ck / "model.safetensors", st_bad_key)
        threw = False
        try:
            pack_nemochonk_exl3_checkpoint(ck, td_p / "bad2.jane", dry_run=True)
        except ValueError as e:
            threw = "Unexpected unconsumed" in str(e)
        assert threw, "Unexpected unconsumed key did NOT fail loud!"

        # Restore clean base checkpoint for overlay & safety-guard tests
        pm.write_raw_safetensors(ck / "model.safetensors", st)
        assert "overlays" not in meta, "Default pack must not emit overlay metadata!"

        # 5) --overlay-trunk (Mistral native H2 4b/6b naming + output@6b) + --overlay-lm-head (5b precedence)
        ov_dir = td_p / "h2_overlay_pack"
        ov_dir.mkdir()
        trunk_st: dict[str, tuple[str, list[int], bytes]] = {}
        trunk_refs: dict[str, tuple[int, bytes, bytes, bytes]] = {}  # dst_base -> (bits_x2, tr, su, sv)
        for blk in blocks:
            li = blk["block_idx"]
            ms = blk["mixer_sub_idx"]
            fs = blk["ffn_sub_idx"]
            if blk["mixer_type"] == "gdp":
                # H2 recipe: gdp.wk @ 6b (bits_x2=12), gdp.{wq,wv,wo_gate,wo} @ 4b (bits_x2=8)
                for c_proj, n_proj, k_d, n_d, bx2 in (
                    ("q_proj", "wq", H, q_dim_gdp, 8),
                    ("k_proj", "wk", H, k_dim_gdp, 12),
                    ("v_proj", "wv", H, v_dim_gdp, 8),
                    ("o_gate_proj", "wo_gate", H, o_dim_gdp, 8),
                    ("o_proj", "wo", o_dim_gdp, H, 8),
                ):
                    tr_b, su_b, sv_b = add_exl3(trunk_st, f"layers.{ms}.attention.{n_proj}", k_d, n_d, bx2)
                    trunk_refs[f"layers.{li}.mixer.{c_proj}"] = (bx2, tr_b, su_b, sv_b)
            else:
                # H2 recipe: smqa.{wq,wk,wv,wo} @ 6b (bits_x2=12)
                for c_proj, n_proj, k_d, n_d in (
                    ("q_proj", "wq", H, qsa_hq * qsa_d),
                    ("k_proj", "wk", H, qsa_hkv * qsa_d),
                    ("v_proj", "wv", H, qsa_hkv * qsa_d),
                    ("o_proj", "wo", qsa_hq * qsa_d, H),
                ):
                    tr_b, su_b, sv_b = add_exl3(trunk_st, f"layers.{ms}.attention.{n_proj}", k_d, n_d, 12)
                    trunk_refs[f"layers.{li}.mixer.{c_proj}"] = (12, tr_b, su_b, sv_b)
            if blk["ffn_type"] == "dense":
                # H2 recipe: dense.{w1,w2} @ 6b (bits_x2=12)
                tr1, su1, sv1 = add_exl3(trunk_st, f"layers.{fs}.ffn.ffn.w1", H, D_dense, 12)
                tr2, su2, sv2 = add_exl3(trunk_st, f"layers.{fs}.ffn.ffn.w2", D_dense, H, 12)
                trunk_refs[f"layers.{li}.ffn.w1"] = (12, tr1, su1, sv1)
                trunk_refs[f"layers.{li}.ffn.w2"] = (12, tr2, su2, sv2)
            elif blk["ffn_type"] == "moe":
                # H2 recipe: shared.{w1,w2} & routed_expert_{down,up}_proj @ 4b (bits_x2=8)
                for c_proj, n_base, k_d, n_d in (
                    ("shared_w1", f"layers.{ms}.shared_experts.w1", H, I_moe),
                    ("shared_w2", f"layers.{ms}.shared_experts.w2", I_moe, H),
                    ("routed_expert_down_proj", f"layers.{ms}.routed_expert_down_proj", H, L_dim),
                    ("routed_expert_up_proj", f"layers.{ms}.routed_expert_up_proj", L_dim, H),
                ):
                    tr_b, su_b, sv_b = add_exl3(trunk_st, n_base, k_d, n_d, 8)
                    trunk_refs[f"layers.{li}.ffn.{c_proj}"] = (8, tr_b, su_b, sv_b)
        # Also include output @ 6b inside trunk overlay to verify --overlay-lm-head overrides it!
        add_exl3(trunk_st, "output", H, V, 12)
        trunk_ov_path = ov_dir / "exl3_h2_full.safetensors"
        _write_raw_safetensors_with_metadata(trunk_ov_path, trunk_st, {"pack": "h2_mock"})

        lm5_st: dict[str, tuple[str, list[int], bytes]] = {}
        lm5_tr_ref, lm5_su_ref, lm5_sv_ref = add_exl3(lm5_st, "output", H, V, 10)  # 5.0 bpw (bits_x2=10, last=80)
        lm5_ov_path = ov_dir / "lm_head_5b.safetensors"
        _write_raw_safetensors_with_metadata(lm5_ov_path, lm5_st, {"bits": "5"})

        dr_ov = pack_nemochonk_exl3_checkpoint(
            ck,
            None,
            model_name="Mock-NemoChonk-4L-H2",
            dry_run=True,
            overlay_trunk=trunk_ov_path,
            overlay_lm_head=lm5_ov_path,
        )
        out_h2 = td_p / "mock_nano_h2.jane"
        res_ov = pack_nemochonk_exl3_checkpoint(
            ck,
            out_h2,
            model_name="Mock-NemoChonk-4L-H2",
            overlay_trunk=trunk_ov_path,
            overlay_lm_head=lm5_ov_path,
        )
        assert res_ov["counts"]["total_jane_tensors"] == dr_ov["counts"]["total_jane_tensors"]
        assert res_ov["counts"]["total_payload_bytes"] == dr_ov["counts"]["total_payload_bytes"]
        assert res_ov["counts"]["total_payload_bytes"] > res["counts"]["total_payload_bytes"]

        meta_h2, tens_h2 = _read_jane_container(out_h2)
        assert meta_h2["overlays"]["trunk"]["spliced_projections"] == len(trunk_refs)
        assert meta_h2["overlays"]["lm_head"]["bpw"] == "5.0"
        # Verify lm_head upgraded to 5.0b (bits_x2=10 -> last_dim=80), overriding trunk's 6.0b output!
        assert tens_h2["lm_head.trellis"][1] == [H // 16, V // 16, 80]
        assert tens_h2["lm_head.trellis"][2] == lm5_tr_ref
        assert po.fnv1a_64(tens_h2["lm_head.trellis"][2]) == po.fnv1a_64(lm5_tr_ref)
        assert tens_h2["lm_head.suh"][2] == lm5_su_ref
        assert tens_h2["lm_head.svh"][2] == lm5_sv_ref
        # Verify every trunk projection upgraded to exact bits_x2 shape + checksum
        for dst_base, (bx2, tr_ref, su_ref, sv_ref) in trunk_refs.items():
            assert tens_h2[f"{dst_base}.trellis"][1][-1] == 8 * bx2, f"Wrong bits_x2 for {dst_base}"
            assert tens_h2[f"{dst_base}.trellis"][2] == tr_ref
            assert po.fnv1a_64(tens_h2[f"{dst_base}.trellis"][2]) == po.fnv1a_64(tr_ref)
            assert tens_h2[f"{dst_base}.suh"][2] == su_ref
            assert tens_h2[f"{dst_base}.svh"][2] == sv_ref
        # Verify non-overlaid base tensors remain bit-identical
        assert tens_h2["embed_tokens.weight"][2] == tens["embed_tokens.weight"][2]
        assert tens_h2["layers.2.ffn.experts_w1.trellis"][2] == tens["layers.2.ffn.experts_w1.trellis"][2]
        assert tens_h2["layers.3.ffn.experts_w1.trellis"][2] == tens["layers.3.ffn.experts_w1.trellis"][2]

        # 6) --overlay-experts + --overlay-expert-layers selective per-layer expert bitrate upgrade
        # 6a) Stacked per-layer pack.json + up/dn + I64 mul1 format (upgrading ONLY L3 from 2.0b -> 3.5b)
        exp_pack_dir = td_p / "experts_pack"
        (exp_pack_dir / "shards_35").mkdir(parents=True)
        l3_up_tr = rng.integers(-32768, 32768, size=(E, L_dim // 16, I_moe // 16, 8 * 7), dtype=np.int16).tobytes()
        l3_up_su = rng.standard_normal((E, L_dim)).astype(np.float16).tobytes()
        l3_up_sv = rng.standard_normal((E, I_moe)).astype(np.float16).tobytes()
        l3_dn_tr = rng.integers(-32768, 32768, size=(E, I_moe // 16, L_dim // 16, 8 * 7), dtype=np.int16).tobytes()
        l3_dn_su = rng.standard_normal((E, I_moe)).astype(np.float16).tobytes()
        l3_dn_sv = rng.standard_normal((E, L_dim)).astype(np.float16).tobytes()
        l3_shard = exp_pack_dir / "shards_35" / "experts_L03_b35.safetensors"
        _write_raw_safetensors_with_metadata(
            l3_shard,
            {
                "mul1": ("I64", [], struct.pack("<Q", MUL1_CODEBOOK_MAGIC)),
                "up.trellis": ("I16", [E, L_dim // 16, I_moe // 16, 56], l3_up_tr),
                "up.suh": ("F16", [E, L_dim], l3_up_su),
                "up.svh": ("F16", [E, I_moe], l3_up_sv),
                "dn.trellis": ("I16", [E, I_moe // 16, L_dim // 16, 56], l3_dn_tr),
                "dn.suh": ("F16", [E, I_moe], l3_dn_su),
                "dn.svh": ("F16", [E, L_dim], l3_dn_sv),
            },
            {"block_idx": "3", "rate": "3.5", "mul1": f"0x{MUL1_CODEBOOK_MAGIC:08x}"},
        )
        # Also create L2 shard in the pack to prove --overlay-expert-layers 3 leaves L2 untouched!
        l2_shard = exp_pack_dir / "shards_35" / "experts_L02_b35.safetensors"
        _write_raw_safetensors_with_metadata(
            l2_shard,
            {
                "mul1": ("I64", [], struct.pack("<Q", MUL1_CODEBOOK_MAGIC)),
                "up.trellis": ("I16", [E, L_dim // 16, I_moe // 16, 56], l3_up_tr),
                "up.suh": ("F16", [E, L_dim], l3_up_su),
                "up.svh": ("F16", [E, I_moe], l3_up_sv),
                "dn.trellis": ("I16", [E, I_moe // 16, L_dim // 16, 56], l3_dn_tr),
                "dn.suh": ("F16", [E, I_moe], l3_dn_su),
                "dn.svh": ("F16", [E, L_dim], l3_dn_sv),
            },
            {"block_idx": "2", "rate": "3.5", "mul1": f"0x{MUL1_CODEBOOK_MAGIC:08x}"},
        )
        (exp_pack_dir / "pack.json").write_text(
            json.dumps({
                "layers": {
                    "2": {"file": "shards_35/experts_L02_b35.safetensors", "rate": 3.5},
                    "3": {"file": "shards_35/experts_L03_b35.safetensors", "rate": 3.5},
                }
            }),
            encoding="utf-8",
        )

        out_exp_sel = td_p / "mock_nano_exp_l3.jane"
        res_exp = pack_nemochonk_exl3_checkpoint(
            ck,
            out_exp_sel,
            model_name="Mock-NemoChonk-4L-ExpL3",
            overlay_experts=exp_pack_dir,
            overlay_expert_layers=[3],
        )
        meta_exp, tens_exp = _read_jane_container(out_exp_sel)
        assert meta_exp["overlays"]["experts"]["layers"] == [3]
        assert meta_exp["overlays"]["experts"]["layer_bpw"] == {"3": "3.5"}
        # L3 upgraded 2.0b (32) -> 3.5b (56); L2 untouched at base 2.5b (40)
        assert tens_exp["layers.3.ffn.experts_w1.trellis"][1] == [E, L_dim // 16, I_moe // 16, 56]
        assert tens_exp["layers.3.ffn.experts_w1.trellis"][2] == l3_up_tr
        assert po.fnv1a_64(tens_exp["layers.3.ffn.experts_w1.trellis"][2]) == po.fnv1a_64(l3_up_tr)
        assert tens_exp["layers.3.ffn.experts_w2.trellis"][1] == [E, I_moe // 16, L_dim // 16, 56]
        assert tens_exp["layers.3.ffn.experts_w2.trellis"][2] == l3_dn_tr
        assert tens_exp["layers.2.ffn.experts_w1.trellis"][1] == [E, L_dim // 16, I_moe // 16, 40]
        assert tens_exp["layers.2.ffn.experts_w1.trellis"][2] == tens["layers.2.ffn.experts_w1.trellis"][2]

        # 6b) HF per-expert directory overlay (upgrading L3 from 2.0b -> 2.5b)
        hf_exp_dir = td_p / "hf_exp_25"
        hf_exp_dir.mkdir()
        hf_exp_st: dict[str, tuple[str, list[int], bytes]] = {}
        l3_hf_w1_refs: list[bytes] = []
        for e in range(E):
            tr_b, _, _ = add_exl3(hf_exp_st, f"{pfx}layers.3.ffn.experts.{e}.w1", L_dim, I_moe, 5)
            add_exl3(hf_exp_st, f"{pfx}layers.3.ffn.experts.{e}.w2", I_moe, L_dim, 5)
            l3_hf_w1_refs.append(tr_b)
        pm.write_raw_safetensors(hf_exp_dir / "model.safetensors", hf_exp_st)
        out_exp_hf = td_p / "mock_nano_exp_hf.jane"
        pack_nemochonk_exl3_checkpoint(
            ck,
            out_exp_hf,
            model_name="Mock-NemoChonk-4L-ExpHF",
            overlay_experts=hf_exp_dir,
            overlay_expert_layers=[3],
        )
        _, tens_exp_hf = _read_jane_container(out_exp_hf)
        assert tens_exp_hf["layers.3.ffn.experts_w1.trellis"][1] == [E, L_dim // 16, I_moe // 16, 40]
        assert tens_exp_hf["layers.3.ffn.experts_w1.trellis"][2] == b"".join(l3_hf_w1_refs)
        assert tens_exp_hf["layers.2.ffn.experts_w1.trellis"][2] == tens["layers.2.ffn.experts_w1.trellis"][2]

        # 6c) Fail-loud on non-MoE layer in --overlay-expert-layers
        threw = False
        try:
            pack_nemochonk_exl3_checkpoint(
                ck, None, dry_run=True, overlay_experts=exp_pack_dir, overlay_expert_layers=[0]
            )
        except ValueError as e:
            threw = "non-MoE" in str(e)
        assert threw, "Non-MoE layer in --overlay-expert-layers did NOT fail loud!"

        # 7) Base-model mismatch safety guard rejection + --allow-base-mismatch override
        (ck / "bq_meta.json").write_text(
            json.dumps({"base_repo": "OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored"}),
            encoding="utf-8",
        )
        (ov_dir / "config.json").write_text(
            json.dumps({"base_model": "mistralai/NemoChonk-Nano-95B-A7B-Preview"}),
            encoding="utf-8",
        )

        # 7a) Stock trunk overlay onto uncensored base -> MUST REFUSE LOUDLY!
        threw = False
        try:
            pack_nemochonk_exl3_checkpoint(
                ck,
                td_p / "blocked.jane",
                overlay_trunk=trunk_ov_path,
                overlay_lm_head=lm5_ov_path,
            )
        except ValueError as e:
            threw = "Base-model safety guard rejected" in str(e) and "allow-base-mismatch" in str(e)
        assert threw, "Base-model mismatch guard did NOT reject stock overlay on uncensored base!"

        # 7b) Unverified/unknown-lineage overlay onto uncensored base -> MUST REFUSE CLOSED!
        unk_dir = td_p / "unknown_ov"
        unk_dir.mkdir()
        unk_lm_path = unk_dir / "lm_head_5b.safetensors"
        _write_raw_safetensors_with_metadata(unk_lm_path, lm5_st, {"bits": "5"})
        threw = False
        try:
            pack_nemochonk_exl3_checkpoint(ck, None, dry_run=True, overlay_lm_head=unk_lm_path)
        except ValueError as e:
            threw = "Base-model safety guard rejected" in str(e)
        assert threw, "Base-model guard did NOT fail closed for unknown-lineage overlay on uncensored base!"

        # 7c) Explicit --allow-base-mismatch override -> MUST SUCCEED and record flag in metadata!
        out_override = td_p / "mock_nano_override.jane"
        res_override = pack_nemochonk_exl3_checkpoint(
            ck,
            out_override,
            model_name="Mock-NemoChonk-4L-Override",
            overlay_trunk=trunk_ov_path,
            overlay_lm_head=lm5_ov_path,
            allow_base_mismatch=True,
        )
        meta_ovr, _ = _read_jane_container(out_override)
        assert meta_ovr["overlays"]["allow_base_mismatch"] is True
        assert meta_ovr["overlays"]["guard"]["trunk"]["mismatch_overridden"] is True
        assert res_override["counts"]["total_payload_bytes"] == res_ov["counts"]["total_payload_bytes"]

        # 7d) Matching uncensored overlay onto uncensored base -> MUST SUCCEED without override!
        match_dir = td_p / "uncensored_ov"
        match_dir.mkdir()
        match_lm_path = match_dir / "lm_head_5b.safetensors"
        _write_raw_safetensors_with_metadata(
            match_lm_path,
            lm5_st,
            {"bits": "5", "base_model": "OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored"},
        )
        res_match = pack_nemochonk_exl3_checkpoint(
            ck,
            None,
            dry_run=True,
            overlay_lm_head=match_lm_path,
            allow_base_mismatch=False,
        )
        assert res_match["meta"]["overlays"]["guard"]["lm_head"]["mismatch_overridden"] is False
        assert res_match["meta"]["overlays"]["lm_head"]["bpw"] == "5.0"

        # 7d-bis) Regression: unannotated overlay dropped directly inside an abliterated-named base_dir
        # MUST NOT inherit base_dir's parent name as overlay lineage!
        ablit_named_ck = td_p / "honkware_2.12bpw"
        ablit_named_ck.mkdir()
        (ablit_named_ck / "config.json").write_text(json.dumps(cfg_obj), encoding="utf-8")
        pm.write_raw_safetensors(ablit_named_ck / "model.safetensors", st)
        colocated_ov = ablit_named_ck / "exl3_h2_full.safetensors"
        _write_raw_safetensors_with_metadata(colocated_ov, trunk_st, {"pack": "exl3_h2_full.safetensors"})
        threw = False
        try:
            pack_nemochonk_exl3_checkpoint(
                ablit_named_ck,
                None,
                dry_run=True,
                overlay_trunk=colocated_ov,
            )
        except ValueError as e:
            threw = "Base-model safety guard rejected" in str(e)
        assert threw, "Unannotated overlay co-located inside abliterated-named base_dir bypassed safety guard!"

        # 7e) Canonical HF trunk overlay naming + bad overlay mul1 / shape mismatch fail-loud + CSV parser
        assert parse_expert_layers_csv("3, 4, 5, 7, 10, 12, 32, 33") == [3, 4, 5, 7, 10, 12, 32, 33]
        hf_trunk_st: dict[str, tuple[str, list[int], bytes]] = {}
        hf_w1_tr, hf_w1_su, hf_w1_sv = add_exl3(hf_trunk_st, f"{pfx}layers.0.ffn.w1", H, D_dense, 12)
        hf_trunk_path = match_dir / "hf_trunk_partial.safetensors"
        _write_raw_safetensors_with_metadata(
            hf_trunk_path,
            hf_trunk_st,
            {"base_model": "OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored"},
        )
        out_hf_trunk = td_p / "mock_nano_hf_trunk.jane"
        pack_nemochonk_exl3_checkpoint(ck, out_hf_trunk, overlay_trunk=hf_trunk_path)
        meta_hft, tens_hft = _read_jane_container(out_hf_trunk)
        assert meta_hft["overlays"]["trunk"]["spliced_projections"] == 1
        assert tens_hft["layers.0.ffn.w1.trellis"][1] == [H // 16, D_dense // 16, 96]
        assert tens_hft["layers.0.ffn.w1.trellis"][2] == hf_w1_tr
        assert tens_hft["layers.0.ffn.w1.suh"][2] == hf_w1_su
        assert tens_hft["layers.0.ffn.w1.svh"][2] == hf_w1_sv

        # Bad mul1 inside overlay MUST fail loud
        bad_ov_st = dict(hf_trunk_st)
        bad_ov_st[f"{pfx}layers.0.ffn.w1.mul1"] = ("I32", [], struct.pack("<I", 0xBAD0C0DE))
        bad_ov_path = match_dir / "bad_mul1_ov.safetensors"
        _write_raw_safetensors_with_metadata(
            bad_ov_path,
            bad_ov_st,
            {"base_model": "OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored"},
        )
        threw = False
        try:
            pack_nemochonk_exl3_checkpoint(ck, td_p / "bad_ov1.jane", overlay_trunk=bad_ov_path)
        except ValueError as e:
            threw = "unsupported mul1 codebook" in str(e)
        assert threw, "Bad mul1 inside trunk overlay did NOT fail loud!"

        # Shape mismatch inside overlay MUST fail loud
        bad_sh_st: dict[str, tuple[str, list[int], bytes]] = {}
        add_exl3(bad_sh_st, "output", H, V // 2, 10)
        bad_sh_path = match_dir / "bad_shape_lm.safetensors"
        _write_raw_safetensors_with_metadata(
            bad_sh_path,
            bad_sh_st,
            {"base_model": "OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored"},
        )
        threw = False
        try:
            pack_nemochonk_exl3_checkpoint(ck, None, dry_run=True, overlay_lm_head=bad_sh_path)
        except ValueError as e:
            threw = "matching base 'lm_head'" in str(e)
        assert threw, "Shape mismatch inside lm_head overlay did NOT fail loud!"

    print(
        f"[PASS] pack_nemochonk_exl3_jane.py self-test OK in {time.perf_counter() - t0:.2f}s "
        f"(default pack, H2 trunk+lm_head overlay splice [native+HF], selective expert layers [stacked+HF], "
        f"base-model mismatch guard + override + fail-loud gates)",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-re-quant EXL3 passthrough packer for Mistral 5 Nano -> .jane v2")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU EXL3 passthrough & overlay self-test")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Input HF EXL3 checkpoint directory")
    ap.add_argument("--out", type=Path, default=None, help="Output .jane container path")
    ap.add_argument("--name", default="NemoChonk-Nano-95B-A7B-EXL3", help="Display name in v2 metadata")
    ap.add_argument("--dry-run", action="store_true", help="Validate all headers/shapes/bitrates without writing .jane")
    ap.add_argument("--magic", choices=["JANEv001", "OPTCv001"], default="JANEv001", help="Container magic header")
    ap.add_argument(
        "--overlay-trunk",
        type=Path,
        default=None,
        help="Optional EXL3 mul1 safetensors file or dir replacing matching trunk projections (4b/6b H2, etc.)",
    )
    ap.add_argument(
        "--overlay-lm-head",
        type=Path,
        default=None,
        help="Optional EXL3 mul1 safetensors file or dir replacing lm_head (overrides any lm_head in --overlay-trunk)",
    )
    ap.add_argument(
        "--overlay-experts",
        type=Path,
        default=None,
        help="Optional EXL3 mul1 expert overlay dir/safetensors (stacked pack.json/up+dn or HF checkpoint)",
    )
    ap.add_argument(
        "--overlay-expert-layers",
        type=str,
        default=None,
        help="Comma-separated MoE HF block indices to splice from --overlay-experts (e.g. 3,4,5,7,10,12,32,33)",
    )
    ap.add_argument(
        "--allow-base-mismatch",
        action="store_true",
        help="Explicitly override base-model lineage safety guard when splicing overlays from a different base checkpoint",
    )
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if args.ckpt_dir is None or (not args.dry_run and args.out is None):
        ap.print_help()
        return 2
    expert_layers = parse_expert_layers_csv(args.overlay_expert_layers)
    pack_nemochonk_exl3_checkpoint(
        args.ckpt_dir,
        args.out,
        model_name=args.name,
        magic=args.magic.encode("ascii"),
        dry_run=args.dry_run,
        overlay_trunk=args.overlay_trunk,
        overlay_lm_head=args.overlay_lm_head,
        overlay_experts=args.overlay_experts,
        overlay_expert_layers=expert_layers,
        allow_base_mismatch=args.allow_base_mismatch,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
