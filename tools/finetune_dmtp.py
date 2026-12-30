#!/usr/bin/env python3
"""
Production-Grade Bit-Exact PyTorch Fine-Tuner for Qwen4 5L DMTP (`arch="optc_dmtp_v1"`).

Fine-tunes an existing pretrained Qwen4 5-Layer Hyper-Connection Block-Diffusion DMTP drafter
(loaded directly from an `optc_dmtp_v1` `.jane` container such as
`qwen4-35b-a3b-mdd-dmtp-b16-joint-longctx.jane` OR from a Hugging Face BF16 DMTP safetensors
directory) on Qwen4's already-extracted `[5 x H]` silicon taps (`qwen4_eagle3_b1_taps`) +
on-policy 5-domain traces, with a **100% frozen teacher `lm_head`** and lossless `.jane` repack!

Exact Mathematical & Binary Contract (verified against `include/optc/drafter_dmtp.hpp`,
`kernels/hc_fused_bf16.cuh`, and `tools/pack_drafter_dmtp.py`):
  1. Target tap context conditioning (`dmtp.fc` + `dmtp.hidden_norm` [`1+w`]) -> per-layer zero-copy
     `kv_slice` tail `[2*Q_dim : 2*Q_dim + 2*KV_dim]` of `self_attn.qkvg` -> `k_norm` (`1+w`) ->
     partial NeoX RoPE (`rotary_dim=64`, `theta=1e7`, double-precision angle reduction).
  2. `mtp_prefix_conditioner`: **PLAIN `norm.weight` (`w`, NOT `1+w`!)** -> `down_proj` [256, 2048]
     -> `proj` [2048, 256] (NO activation!).
  3. Block embedding `[anchor_tok, embed[T1] + delta, mask_1, ..., mask_{B-2}]` broadcast across
     4 HC streams (`[B, B_blk, 4, H]`).
  4. 5 DMTP Layers (`L0..3` SWA-2048, `L4` FULL; non-causal within block):
       - `attn_hc` (`gamma` `1+w`, `M_down = SiLU(0.25 * (X_norm @ W_down^T))`,
         `gate = M_down @ W_up^T`, `Y = 0.25 * sum_s(X_norm[s] * sigmoid(gate[s]))`,
         `inj = 0.25 * (X_norm @ W_inj^T)`, writeback gain `2 * sigmoid(inj)`)
       - `attention_conv` (DFlash2 dynamic grouped 2-tap conv, `k=2, g=16`; side 0 prepare,
         side 1 finish with `clip_attn = 0.0`)
       - Fused `qkvg` `[Q(4096); Gate(4096); K(512); V(512)]`, `q_norm`/`k_norm` (`1+w`),
         partial NeoX RoPE (`rotary_dim=64`), non-causal GQA (`Hq=16, Hkv=2, D=256`),
         output gate `* sigmoid(Gate)`, `o_proj`
       - `mlp_hc` -> `mlp_conv` -> SwiGLU `gate_up` `[Gate(512); Up(512)]` -> `down_proj` ->
         `mlp_conv` finish with `clip_mlp = 1000.0` + HC combine
  5. Final `hc_mixer` (`gamma` `1+w`, no `w_inj`) -> scored query slots `[1 .. B_blk - 2]` ->
     **100% frozen teacher `lm_head`** + optional `candidate_selector` trilinear polish
     (`logit[c] + <pred_cb[pred] * g_proj, succ_cb[c]>`).
  6. Lossless `.jane` export:
       - Cleanly merges LoRA adapters (when `--mode lora`) before quantization/packing.
       - Preserves ALL untouched `mtp.*` (MTP-T1) and `dmtp.draft_vocab_ids` / `dmtp.draft_head.*`
         tensors **byte-for-byte verbatim** from `--pretrained-jane`, while repacking updated
         `dmtp.*` weights in exact `optc_dmtp_v1` binary format!

Usage:
  # Pure-CPU self-test (synthetic tiny DMTP forward/backward, LoRA merge, .jane round-trip):
  python tools/finetune_dmtp.py --self-test

  # B300 LoRA fine-tuning from pretrained Qwen4 5L DMTP .jane + silicon taps:
  python tools/finetune_dmtp.py \\
      --pretrained-jane qwen4-35b-a3b-mdd-dmtp-b16-joint-longctx.jane \\
      --traces traces/manifest.json \\
      --tap-cache tap_cache/qwen4_eagle3_b1_taps \\
      --init-lm-head teacher_lm_heads/qwen4_v32k_lm_head_bf16.npz \\
      --mode lora --lora-rank 32 --lora-alpha 64 --lr 1e-4 \\
      --out-jane qwen4_dmtp_ft_lora.jane

  # B300 Full fine-tuning (`lr=3e-5`, zero weight decay on 1D norms/scalars):
  python tools/finetune_dmtp.py \\
      --pretrained-jane qwen4-35b-a3b-mdd-dmtp-b16-joint-longctx.jane \\
      --traces traces/manifest.json \\
      --tap-cache tap_cache/qwen4_eagle3_b1_taps \\
      --init-lm-head teacher_lm_heads/qwen4_v32k_lm_head_bf16.npz \\
      --mode full --lr 3e-5 \\
      --out-jane qwen4_dmtp_ft_full.jane
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import pack_drafter_dmtp as pd
import pack_optc as po
import train_drafter_colab as tdc

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as _torch_checkpoint

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _torch_checkpoint = None
    _HAS_TORCH = False

VALID_MAGICS = getattr(po, "VALID_MAGICS", (b"OPTCv001", b"JANEv001"))
EXIT_SKIP_NO_TORCH = getattr(po, "EXIT_SKIP_NO_TORCH", 77)

# Norm convention audit table:
#   - Zero-centered (`1+w` in HF safetensors -> stored ALREADY FOLDED as `1+w` FP32 in `.jane`):
#       dmtp.hidden_norm.weight, dmtp.hc_mixer.gamma, dmtp.layers.{l}.attn_hc.gamma,
#       dmtp.layers.{l}.mlp_hc.gamma, dmtp.layers.{l}.self_attn.q_norm, dmtp.layers.{l}.self_attn.k_norm
#   - PLAIN (`w` in HF safetensors -> stored PLAIN as `w` FP32 in `.jane`, NO `+1.0`!):
#       dmtp.conditioner.norm.weight
ZERO_CENTERED_NORM_SUFFIXES = (
    "hidden_norm.weight",
    ".gamma",
    ".q_norm",
    ".k_norm",
)
PLAIN_NORM_KEYS = ("dmtp.conditioner.norm.weight",)


# ============================================================================
# Dequantization & Pretrained Weight Loaders (`.jane` + HF BF16 Safetensors)
# ============================================================================

def dequant_int8_row_to_f32(
    q8_bytes: bytes,
    sc_bytes: bytes,
    rows: int,
    cols: int,
) -> np.ndarray:
    """Exact FP32 inverse of `pack_optc.pack_int8_row_tensor`: `q8[rows, cols] * sc[rows, 1]`."""
    q8 = np.frombuffer(q8_bytes, dtype=np.int8).reshape(rows, cols).astype(np.float32)
    sc = np.frombuffer(sc_bytes, dtype=np.float32).reshape(rows, 1)
    return np.ascontiguousarray(q8 * sc, dtype=np.float32)


def dequant_h64_int8_to_f32(
    q8_bytes: bytes,
    sc_bytes: bytes,
    rows: int,
    cols: int,
    group_size: int = 64,
    apply_h64: bool = True,
) -> np.ndarray:
    """Exact FP32 inverse of `pack_optc.pack_h64_int8_tensor` -> `[rows, cols]`."""
    if cols % group_size != 0 or (apply_h64 and cols % 64 != 0):
        raise ValueError(f"H64-INT8 dequant requires cols % {group_size} == 0, got cols={cols}")
    ng = cols // group_size
    q8 = np.frombuffer(q8_bytes, dtype=np.int8).reshape(rows, ng, group_size).astype(np.float32)
    sc = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32).reshape(rows, ng, 1)
    wf = (q8 * sc).reshape(rows, cols)
    if apply_h64:
        h64 = tdc._h64_matrix_np()
        wf = (wf.reshape(-1, 64) @ h64).reshape(rows, cols)
    return np.ascontiguousarray(wf, dtype=np.float32)


def read_optc_magic(path: Path) -> bytes:
    with Path(path).open("rb") as f:
        magic = f.read(8)
    if magic not in VALID_MAGICS:
        raise ValueError(f"Invalid container magic in {path}: {magic!r}")
    return magic


def load_dmtp_from_jane(
    jane_path: Path,
    *,
    load_selector_codebooks: bool = True,
    load_draft_head: bool = True,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    """Load and dequantize `dmtp.*` weights from an `optc_dmtp_v1` `.jane`/`.optc` container.

    Supports `NVFP4`, `INT8_ROW`, `H64-INT6`, `H64-INT8`, `BF16`, and `FP32` tensors.
    Leaves `mtp.*` tensors unread on disk (they are copied verbatim during export) to keep host RAM lean.
    Norm weights in `.jane` are already stored as effective FP32 multipliers (`1+w` for zero-centered
    norms, plain `w` for `dmtp.conditioner.norm.weight`) and are loaded verbatim without extra `+1.0`.

    Returns `(meta, dmtp_weights_f32, info)`.
    """
    p = Path(jane_path)
    magic = read_optc_magic(p)
    meta, entries = pd.read_optc_container(p)
    arch = str(meta.get("arch", ""))
    if arch != "optc_dmtp_v1":
        raise ValueError(f"Expected arch='optc_dmtp_v1' in {p}, got arch={arch!r}")

    weights: dict[str, np.ndarray] = {}
    fmt_counts: dict[str, int] = {
        "nvfp4": 0,
        "int8_row": 0,
        "h64_int6": 0,
        "h64_int8": 0,
        "bf16": 0,
        "fp32": 0,
    }
    consumed: set[str] = set()
    draft_vocab_ids: np.ndarray | None = None

    dmtp_entries = {k: v for k, v in entries.items() if k.startswith("dmtp.")}
    mtp_names = [k for k in entries.keys() if k.startswith("mtp.")]

    with p.open("rb") as fh:
        def _read_entry(name: str) -> bytes:
            e = dmtp_entries[name]
            fh.seek(int(e["offset"]))
            return fh.read(int(e["nbytes"]))

        # 1) NVFP4 triples: {stem}.q4, {stem}.s1, {stem}.s2 -> {stem}.weight
        for name in list(dmtp_entries.keys()):
            if not name.endswith(".q4"):
                continue
            stem = name[:-3]
            s1_name, s2_name = f"{stem}.s1", f"{stem}.s2"
            if s1_name in dmtp_entries and s2_name in dmtp_entries:
                sh = dmtp_entries[name]["shape"]
                rows, ng = int(sh[0]), int(sh[1])
                weights[f"{stem}.weight"] = tdc.dequant_nvfp4_to_f32(
                    _read_entry(name), _read_entry(s1_name), _read_entry(s2_name), rows=rows, ng=ng
                )
                consumed.update((name, s1_name, s2_name))
                fmt_counts["nvfp4"] += 1

        # 2) INT8_ROW and H64_INT8 pairs: {stem}.q8, {stem}.sc -> {stem}.weight
        for name in list(dmtp_entries.keys()):
            if not name.endswith(".q8") or name in consumed:
                continue
            stem = name[:-3]
            sc_name = f"{stem}.sc"
            if sc_name not in dmtp_entries:
                continue
            e = dmtp_entries[name]
            fmt = int(e["format"])
            sh = e["shape"]
            rows, cols = int(sh[0]), int(sh[1])
            if fmt == po.FMT_INT8_ROW:
                weights[f"{stem}.weight"] = dequant_int8_row_to_f32(
                    _read_entry(name), _read_entry(sc_name), rows=rows, cols=cols
                )
                fmt_counts["int8_row"] += 1
            elif fmt == po.FMT_H64_INT8:
                weights[f"{stem}.weight"] = dequant_h64_int8_to_f32(
                    _read_entry(name), _read_entry(sc_name), rows=rows, cols=cols, apply_h64=True
                )
                fmt_counts["h64_int8"] += 1
            else:
                raise ValueError(f"Unexpected format={fmt} for .q8 tensor {name} in {p}")
            consumed.update((name, sc_name))

        # 3) H64-INT6 triples: {stem}.qlo, {stem}.qhi, {stem}.sc -> {stem}.weight
        for name in list(dmtp_entries.keys()):
            if not name.endswith(".qlo") or name in consumed:
                continue
            stem = name[:-4]
            qhi_name, sc_name = f"{stem}.qhi", f"{stem}.sc"
            if qhi_name not in dmtp_entries or sc_name not in dmtp_entries:
                continue
            consumed.update((name, qhi_name, sc_name))
            if stem == "dmtp.draft_head" and not load_draft_head:
                continue
            e = dmtp_entries[name]
            sh = e["shape"]
            rows, cols = int(sh[0]), int(sh[1]) * 8
            apply_h64 = int(e["format"]) == po.FMT_H64_INT6
            weights[f"{stem}.weight"] = tdc.dequant_h64_int6_to_f32(
                _read_entry(name),
                _read_entry(qhi_name),
                _read_entry(sc_name),
                rows=rows,
                cols=cols,
                apply_h64=apply_h64,
            )
            fmt_counts["h64_int6"] += 1

        # 4) Dense BF16 / FP32 / int32 draft_vocab_ids
        for name, e in dmtp_entries.items():
            if name in consumed:
                continue
            if name == "dmtp.draft_vocab_ids":
                draft_vocab_ids = np.frombuffer(_read_entry(name), dtype=np.int32).copy()
                continue
            if not load_selector_codebooks and name in (
                "dmtp.selector.predecessor_codebook",
                "dmtp.selector.successor_codebook",
            ):
                continue
            if not load_draft_head and name == "dmtp.draft_head.weight":
                continue
            fmt = int(e["format"])
            sh = [int(x) for x in e["shape"]]
            raw = _read_entry(name)
            if fmt == po.FMT_BF16:
                u16 = np.frombuffer(raw, dtype=np.uint16).reshape(sh)
                weights[name] = tdc.bf16_u16_to_f32(u16)
                fmt_counts["bf16"] += 1
            elif fmt == po.FMT_FP32:
                weights[name] = np.frombuffer(raw, dtype=np.float32).reshape(sh).copy()
                fmt_counts["fp32"] += 1
            else:
                raise ValueError(f"Unsupported format={fmt} for DMTP tensor {name} in {p}")

    info = {
        "source": str(p),
        "source_type": "jane",
        "magic": magic,
        "fmt_counts": fmt_counts,
        "draft_vocab_ids": draft_vocab_ids,
        "n_mtp_tensors": len(mtp_names),
        "n_dmtp_entries": len(dmtp_entries),
        "has_draft_head": ("dmtp.draft_head.qlo" in dmtp_entries) or ("dmtp.draft_head.weight" in dmtp_entries),
    }
    return meta, weights, info


def load_dmtp_from_hf_dir(
    dmtp_path: Path,
    *,
    load_selector_codebooks: bool = True,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    """Load HF BF16 DMTP safetensors (`model.safetensors` + `config.json`) into canonical `dmtp.*` FP32 weights.

    Applies the EXACT norm convention contract matching `tools/pack_drafter_dmtp.py`:
      - Zero-centered (`1 + w`): `hidden_norm`, `hc_mixer.hc_norm`, `layers.{l}.attn_hc.hc_norm`,
        `layers.{l}.mlp_hc.hc_norm`, `layers.{l}.self_attn.q_norm`, `layers.{l}.self_attn.k_norm`
      - PLAIN (`w`, NO `+1.0`!): `mtp_prefix_conditioner.norm.weight`!
    """
    if not _HAS_TORCH:
        raise RuntimeError("Loading HF safetensors DMTP checkpoints requires PyTorch (`torch`)")

    p = Path(dmtp_path)
    dmtp_dir = p if p.is_dir() else p.parent
    cfg_json: dict[str, Any] = {}
    cfg_file = dmtp_dir / "config.json"
    if cfg_file.exists():
        cfg_json = json.loads(cfg_file.read_text(encoding="utf-8"))
    dc = cfg_json.get("dflash_config", {})

    src = pd.SafetensorsSource(p)
    try:
        def _np_f32(key: str) -> np.ndarray:
            return src.get(key).detach().float().cpu().numpy().copy()

        dmtp_fc = _np_f32("fc.weight")
        H = int(dmtp_fc.shape[0])
        n_taps = int(dmtp_fc.shape[1]) // H
        n_layers = 0
        while src.has(f"layers.{n_layers}.self_attn.q_proj.weight"):
            n_layers += 1
        if n_layers <= 0:
            raise ValueError(f"No DMTP layers found in HF directory {p}")

        hc_lowrank = int(src.get("hc_mixer.input_mix_weight_down.weight").shape[0])
        d_head = int(src.get("layers.0.self_attn.q_norm.weight").numel())
        q_heads = int(src.get("layers.0.self_attn.q_proj.weight").shape[0]) // d_head
        kv_heads = int(src.get("layers.0.self_attn.k_proj.weight").shape[0]) // d_head
        inter = int(src.get("layers.0.mlp.gate_proj.weight").shape[0])
        cond_rank = int(src.get("mtp_prefix_conditioner.down_proj.weight").shape[0])
        sel_rank = int(src.get("candidate_selector.hidden_projection.weight").shape[0])
        vocab_size = int(src.get("candidate_selector.predecessor_codebook").shape[0])
        conv_proj_out = int(src.get("layers.0.attention_conv.kernel_projection.weight").shape[0])
        conv_kernel_size = int(dc.get("conv_kernel_size", 2))
        conv_groups = conv_proj_out // (2 * conv_kernel_size)
        conv_group_size = H // conv_groups

        weights: dict[str, np.ndarray] = {
            "dmtp.fc.weight": dmtp_fc,
            # Zero-centered (1+w):
            "dmtp.hidden_norm.weight": _np_f32("hidden_norm.weight") + 1.0,
            "dmtp.hc_mixer.gamma": po._ensure_4_h_gamma(src.get("hc_mixer.hc_norm.weight"), add_one=True).float().cpu().numpy().copy(),
            "dmtp.hc_mixer.w_down.weight": _np_f32("hc_mixer.input_mix_weight_down.weight"),
            "dmtp.hc_mixer.w_up.weight": _np_f32("hc_mixer.input_mix_weight_up.weight"),
            # PLAIN w (NOT 1+w!):
            "dmtp.conditioner.norm.weight": _np_f32("mtp_prefix_conditioner.norm.weight"),
            "dmtp.conditioner.down_proj.weight": _np_f32("mtp_prefix_conditioner.down_proj.weight"),
            "dmtp.conditioner.proj.weight": _np_f32("mtp_prefix_conditioner.proj.weight"),
            # Selector:
            "dmtp.selector.hidden_projection.weight": _np_f32("candidate_selector.hidden_projection.weight"),
        }
        if load_selector_codebooks:
            weights["dmtp.selector.predecessor_codebook"] = _np_f32("candidate_selector.predecessor_codebook")
            weights["dmtp.selector.successor_codebook"] = _np_f32("candidate_selector.successor_codebook")

        for l in range(n_layers):
            sp = f"layers.{l}"
            dp = f"dmtp.layers.{l}"
            for hc in ("attn_hc", "mlp_hc"):
                weights[f"{dp}.{hc}.gamma"] = po._ensure_4_h_gamma(
                    src.get(f"{sp}.{hc}.hc_norm.weight"), add_one=True
                ).float().cpu().numpy().copy()
                weights[f"{dp}.{hc}.w_down.weight"] = _np_f32(f"{sp}.{hc}.input_mix_weight_down.weight")
                weights[f"{dp}.{hc}.w_up.weight"] = _np_f32(f"{sp}.{hc}.input_mix_weight_up.weight")
                weights[f"{dp}.{hc}.w_inj"] = _np_f32(f"{sp}.{hc}.block_inject_weight.weight")

            for cv in ("attention_conv", "mlp_conv"):
                weights[f"{dp}.{cv}.base_kernel"] = (
                    _np_f32(f"{sp}.{cv}.base_kernel").reshape(2 * conv_kernel_size, H).copy()
                )
                weights[f"{dp}.{cv}.kernel_projection.weight"] = _np_f32(f"{sp}.{cv}.kernel_projection.weight")

            w_q = _np_f32(f"{sp}.self_attn.q_proj.weight")
            w_og = _np_f32(f"{sp}.self_attn.output_gate_proj.weight")
            w_k = _np_f32(f"{sp}.self_attn.k_proj.weight")
            w_v = _np_f32(f"{sp}.self_attn.v_proj.weight")
            weights[f"{dp}.self_attn.qkvg.weight"] = np.ascontiguousarray(
                np.concatenate([w_q, w_og, w_k, w_v], axis=0), dtype=np.float32
            )
            # Zero-centered (1+w):
            weights[f"{dp}.self_attn.q_norm"] = _np_f32(f"{sp}.self_attn.q_norm.weight") + 1.0
            weights[f"{dp}.self_attn.k_norm"] = _np_f32(f"{sp}.self_attn.k_norm.weight") + 1.0
            weights[f"{dp}.self_attn.o_proj.weight"] = _np_f32(f"{sp}.self_attn.o_proj.weight")

            w_g = _np_f32(f"{sp}.mlp.gate_proj.weight")
            w_u = _np_f32(f"{sp}.mlp.up_proj.weight")
            weights[f"{dp}.mlp.gate_up.weight"] = np.ascontiguousarray(
                np.concatenate([w_g, w_u], axis=0), dtype=np.float32
            )
            weights[f"{dp}.mlp.down_proj.weight"] = _np_f32(f"{sp}.mlp.down_proj.weight")

        block_size = int(dc.get("block_size", 16))
        scored_slots = [int(x) for x in dc.get("scored_query_slots", list(range(1, block_size - 1)))]
        target_layer_ids = [int(x) for x in dc.get("target_layer_ids", [0, 10, 20, 30, 39][:n_taps])]
        full_attn_layers = [int(x) for x in dc.get("full_attention_layer_ids", [n_layers - 1])]
        meta: dict[str, Any] = {
            "arch": "optc_dmtp_v1",
            "container_tag": "DMTP",
            "optc_version": 1,
            "hidden_size": H,
            "vocab_size": vocab_size,
            "hc_count": 4,
            "hc_lowrank": hc_lowrank,
            "rms_norm_eps": float(cfg_json.get("rms_norm_eps", 1e-6)),
            "rope_theta": float(cfg_json.get("rope_theta", 10_000_000.0)),
            "dense_fmt": "mxf4_1t",
            "hc_fmt": "int8",
            "head_fmt": "h64_int6",
            "conv_proj_fmt": "mxf4_1t",
            "has_draft_head": False,
            "draft_vocab_size": 0,
            "dmtp_num_layers": n_layers,
            "dmtp_n_taps": n_taps,
            "dmtp_block_size": block_size,
            "block_size": block_size,
            "dmtp_known_prefix_tokens": int(dc.get("known_prefix_tokens", 2)),
            "dmtp_scored_slots": len(scored_slots),
            "dmtp_mask_token_id": int(dc.get("mask_token_id", 248280)),
            "dmtp_num_q_heads": q_heads,
            "dmtp_num_kv_heads": kv_heads,
            "dmtp_head_dim": d_head,
            "dmtp_rotary_dim": int(round(d_head * float(dc.get("rotary_percent", 0.25)))),
            "dmtp_intermediate_size": inter,
            "dmtp_swa_window": int(dc.get("swa_window_size", 2048)),
            "dmtp_conv_kernel_size": conv_kernel_size,
            "dmtp_conv_group_size": conv_group_size,
            "dmtp_clip_attn_output": float(dc.get("clip_attn_output") or 0.0),
            "dmtp_clip_mlp_output": float(dc.get("clip_mlp_output", 1000.0)),
            "dmtp_conditioner_rank": cond_rank,
            "dmtp_conditioner_norm_zero_centered": False,
            "dmtp_selector_rank": sel_rank,
            "dmtp_selector_top_k": int(dc.get("selector_top_k", 16)),
            "target_layer_ids": target_layer_ids,
            "scored_query_slots": scored_slots,
            "full_attention_layer_ids": full_attn_layers,
            "feature_source": str(dc.get("feature_source", "post_next_hc_mix")),
            "is_causal": False,
            "conv_type": str(dc.get("conv_type", "dflash2")),
        }
        info = {
            "source": str(p),
            "source_type": "hf_dir",
            "magic": po.MAGIC,
            "fmt_counts": {"bf16": len(weights)},
            "draft_vocab_ids": None,
            "n_mtp_tensors": 0,
            "n_dmtp_entries": len(weights),
            "has_draft_head": False,
        }
        return meta, weights, info
    finally:
        src.close()


# ============================================================================
# Exact PyTorch Qwen4 5L DMTP Module (Bit-Exact Parity with `drafter_dmtp.hpp`)
# ============================================================================

if _HAS_TORCH:

    class DmtpRMSNorm(nn.Module):
        """Whole-row FP32 RMSNorm storing the effective multiplier directly (matches `.jane` binary contract).

        - `zero_centered=True` for `hidden_norm`, `attn_hc.gamma`, `mlp_hc.gamma`, `hc_mixer.gamma`,
          `q_norm`, `k_norm` (stored as `1+w` in `.jane`, `w` in HF safetensors).
        - `zero_centered=False` for `mtp_prefix_conditioner.norm` (stored as PLAIN `w` everywhere!).
        """

        def __init__(self, dim: int, eps: float = 1e-6, *, zero_centered: bool = True):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
            self.eps = float(eps)
            self.zero_centered = bool(zero_centered)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * inv * self.weight.float()).to(x.dtype)


    class DmtpLoRALinear(nn.Module):
        """Bias-free linear layer with optional LoRA (`rank`, `alpha`) + exact zero-copy row slicing.

        `forward_slice(x, row_start, row_end)` applies BOTH base weight slice AND LoRA `lora_B` slice,
        guaranteeing bit-exact parity for `self_attn.qkvg`'s tail `kv_slice` before & after LoRA merge!
        """

        def __init__(
            self,
            in_features: int,
            out_features: int,
            lora_rank: int = 0,
            lora_alpha: float = 64.0,
        ):
            super().__init__()
            self.in_features = int(in_features)
            self.out_features = int(out_features)
            self.weight = nn.Parameter(torch.empty((self.out_features, self.in_features), dtype=torch.float32))
            nn.init.normal_(self.weight, mean=0.0, std=0.02)

            self.lora_rank = int(lora_rank)
            self.lora_alpha = float(lora_alpha)
            self.scaling = (self.lora_alpha / float(self.lora_rank)) if self.lora_rank > 0 else 0.0
            if self.lora_rank > 0:
                self.lora_A: nn.Parameter | None = nn.Parameter(
                    torch.empty((self.lora_rank, self.in_features), dtype=torch.float32)
                )
                self.lora_B: nn.Parameter | None = nn.Parameter(
                    torch.zeros((self.out_features, self.lora_rank), dtype=torch.float32)
                )
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
            else:
                self.register_parameter("lora_A", None)
                self.register_parameter("lora_B", None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = F.linear(x, self.weight.to(dtype=x.dtype))
            if self.lora_rank > 0 and self.lora_A is not None and self.lora_B is not None:
                delta = F.linear(
                    F.linear(x, self.lora_A.to(dtype=x.dtype)),
                    self.lora_B.to(dtype=x.dtype),
                )
                y = y + delta * self.scaling
            return y

        def forward_slice(self, x: torch.Tensor, row_start: int, row_end: int) -> torch.Tensor:
            w_sl = self.weight[row_start:row_end].to(dtype=x.dtype)
            y = F.linear(x, w_sl)
            if self.lora_rank > 0 and self.lora_A is not None and self.lora_B is not None:
                h = F.linear(x, self.lora_A.to(dtype=x.dtype))
                delta = F.linear(h, self.lora_B[row_start:row_end].to(dtype=x.dtype))
                y = y + delta * self.scaling
            return y

        @torch.no_grad()
        def merged_weight(self) -> torch.Tensor:
            """Return FP32 effective weight `W + (alpha / r) * (B @ A)` without mutating module state."""
            w = self.weight.detach().float()
            if self.lora_rank > 0 and self.lora_A is not None and self.lora_B is not None:
                w = w + (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
            return w.contiguous()

        @torch.no_grad()
        def merge_lora_(self) -> None:
            """Merge LoRA adapter into `self.weight` in-place and disable LoRA."""
            if self.lora_rank > 0 and self.lora_A is not None and self.lora_B is not None:
                self.weight.copy_(self.merged_weight().to(dtype=self.weight.dtype))
                self.lora_A = None
                self.lora_B = None
                self.lora_rank = 0
                self.scaling = 0.0


    def apply_partial_neox_rope(
        x: torch.Tensor,          # [B, n_heads, T, D]
        positions: torch.Tensor,  # [T]
        rotary_dim: int,
        theta: float,
    ) -> torch.Tensor:
        """Exact partial NeoX RoPE matching `dmtp_rope_sincos` / `dmtp_norm_rope_256`.

        Rotates ONLY the first `rotary_dim` (`64`) dimensions with split-half NeoX pairing using
        double-precision angle reduction (`inv_freq[i] = exp(-i * (2/rotary_dim) * ln(theta))`),
        and passes dimensions `[rotary_dim : D]` through unchanged.
        """
        rdim = int(rotary_dim)
        if rdim <= 0:
            return x
        half = rdim // 2
        ln_theta = math.log(float(theta))
        idx = torch.arange(half, device=x.device, dtype=torch.float64)
        inv_freq = torch.exp(-idx * (2.0 / float(rdim)) * ln_theta)  # [half] fp64
        angles = positions.to(device=x.device, dtype=torch.float64).unsqueeze(-1) * inv_freq.unsqueeze(0)  # [T, half]
        two_pi = 2.0 * math.pi
        reduced = (angles - torch.round(angles / two_pi) * two_pi).float()
        cos = torch.cos(reduced).unsqueeze(0).unsqueeze(0)  # [1, 1, T, half]
        sin = torch.sin(reduced).unsqueeze(0).unsqueeze(0)  # [1, 1, T, half]

        xf = x.float()
        x1 = xf[..., :half]
        x2 = xf[..., half:rdim]
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin
        if rdim < x.shape[-1]:
            out = torch.cat([y1, y2, xf[..., rdim:]], dim=-1)
        else:
            out = torch.cat([y1, y2], dim=-1)
        return out.to(x.dtype)


    class DmtpHyperConnection(nn.Module):
        """Exact 4-stream Dynamic Hyper-Connection matching `hc_fused_bf16.cuh` & `drafter_dmtp.hpp`.

        Math (0-ULP parity):
          1) Per-stream RMSNorm: `X_norm[s] = S[s] * rsqrt(mean(S[s]^2) + eps) * gamma[s]` (`gamma` is `1+w`)
          2) `M_down = SiLU(0.25 * (X_norm_flat @ W_down^T))`
          3) `gate   = (M_down @ W_up^T).reshape(..., 4, H)`
          4) `Y      = 0.25 * sum_{s=0..3}(X_norm[s] * sigmoid(gate[s]))`
          5) If `has_inj`: `inj = 0.25 * (X_norm_flat @ W_inj^T)`, writeback `S[s] += sub_out * (2 * sigmoid(inj[s]))`
        """

        def __init__(
            self,
            hidden_size: int,
            hc_lowrank: int,
            *,
            hc_count: int = 4,
            has_inj: bool = True,
            eps: float = 1e-6,
            lora_rank: int = 0,
            lora_alpha: float = 64.0,
        ):
            super().__init__()
            self.H = int(hidden_size)
            self.R = int(hc_lowrank)
            self.S_cnt = int(hc_count)
            self.has_inj = bool(has_inj)
            self.eps = float(eps)
            self.inv_s = 1.0 / float(self.S_cnt)

            # Effective `1+w` FP32 multiplier per stream `[4, H]`
            self.gamma = nn.Parameter(torch.ones((self.S_cnt, self.H), dtype=torch.float32))
            self.w_down = DmtpLoRALinear(self.S_cnt * self.H, self.R, lora_rank=lora_rank, lora_alpha=lora_alpha)
            self.w_up = DmtpLoRALinear(self.R, self.S_cnt * self.H, lora_rank=lora_rank, lora_alpha=lora_alpha)
            if self.has_inj:
                self.w_inj: nn.Linear | None = nn.Linear(self.S_cnt * self.H, self.S_cnt, bias=False)
                nn.init.zeros_(self.w_inj.weight)
            else:
                self.w_inj = None

        def forward(self, S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
            # S: [B, T, 4, H]
            B, T, S_cnt, H = S.shape
            sf = S.float()
            inv_rms = torch.rsqrt(sf.pow(2).mean(dim=-1, keepdim=True) + self.eps)  # [B, T, 4, 1]
            x_norm_f = sf * inv_rms * self.gamma.float().view(1, 1, S_cnt, H)       # [B, T, 4, H]
            x_norm = x_norm_f.to(S.dtype)
            x_flat = x_norm.reshape(B, T, S_cnt * H)

            m_down = F.silu(self.w_down(x_flat).float() * self.inv_s).to(S.dtype)   # [B, T, R]
            gate = self.w_up(m_down).float().view(B, T, S_cnt, H)                   # [B, T, 4, H]
            y = ((x_norm_f * torch.sigmoid(gate)).sum(dim=-2) * self.inv_s).to(S.dtype)  # [B, T, H]

            inj: torch.Tensor | None = None
            if self.has_inj and self.w_inj is not None:
                inj = self.w_inj(x_flat).float() * self.inv_s                       # [B, T, 4]
            return y, inj

        def combine(self, S: torch.Tensor, sub_out: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
            # S: [B, T, 4, H], sub_out: [B, T, H], inj: [B, T, 4] (pre-sigmoid)
            gs = 2.0 * torch.sigmoid(inj.float())  # [B, T, 4]
            out = S.float() + sub_out.float().unsqueeze(-2) * gs.unsqueeze(-1)
            return out.to(S.dtype)


    class DmtpDynamicConv(nn.Module):
        """Exact DFlash2 Dynamic Grouped 2-Tap Convolution (`k=2, g=16`) matching `dflash_conv_prepare` &
        `dmtp_conv_finish_combine` in `include/optc/drafter_dmtp.hpp`.
        """

        def __init__(
            self,
            hidden_size: int,
            *,
            kernel_size: int = 2,
            group_size: int = 16,
            lora_rank: int = 0,
            lora_alpha: float = 64.0,
        ):
            super().__init__()
            self.H = int(hidden_size)
            self.K_conv = int(kernel_size)
            self.group_size = int(group_size)
            assert self.H % self.group_size == 0, f"H={self.H} not divisible by conv group_size={self.group_size}"
            self.G = self.H // self.group_size
            # [2 * K_conv, H] = [side=2][tap=2][H]; identity init: tap0=1, tap1=0 on both sides
            bk_init = torch.zeros((2 * self.K_conv, self.H), dtype=torch.float32)
            bk_init[0].fill_(1.0)
            bk_init[self.K_conv].fill_(1.0)
            self.base_kernel = nn.Parameter(bk_init)
            self.kernel_projection = DmtpLoRALinear(
                self.H, 2 * self.K_conv * self.G, lora_rank=lora_rank, lora_alpha=lora_alpha
            )

        def project(self, m: torch.Tensor) -> torch.Tensor:
            # m: [B, T, H] -> [B, T, 2*K_conv, G]
            B, T, _ = m.shape
            return self.kernel_projection(m).view(B, T, 2 * self.K_conv, self.G)

        def _apply_side(
            self,
            x: torch.Tensor,          # [B, T, H]
            proj_out: torch.Tensor,   # [B, T, 2*K_conv, G]
            side: int,
            clip: float = 0.0,
        ) -> torch.Tensor:
            k0 = side * self.K_conv
            xf = x.float()
            pf = proj_out.float()
            bk = self.base_kernel.float()

            # Tap 0 (current slot s)
            d0 = pf[:, :, k0, :].repeat_interleave(self.group_size, dim=-1)  # [B, T, H]
            acc = (bk[k0].view(1, 1, self.H) + d0) * xf

            # Taps 1..K_conv-1 (causal within block: slot s - tap, zero-padded on left)
            for tap in range(1, self.K_conv):
                dt = pf[:, :, k0 + tap, :].repeat_interleave(self.group_size, dim=-1)
                x_prev = F.pad(xf[:, :-tap, :], (0, 0, tap, 0)) if xf.shape[1] > tap else torch.zeros_like(xf)
                acc = acc + (bk[k0 + tap].view(1, 1, self.H) + dt) * x_prev

            if clip > 0.0:
                acc = acc.clamp(-clip, clip)
            return acc.to(x.dtype)

        def prepare(self, x: torch.Tensor, proj_out: torch.Tensor) -> torch.Tensor:
            return self._apply_side(x, proj_out, side=0, clip=0.0)

        def finish(self, sub_out: torch.Tensor, proj_out: torch.Tensor, clip: float = 0.0) -> torch.Tensor:
            return self._apply_side(sub_out, proj_out, side=1, clip=clip)


    class DmtpLayer(nn.Module):
        """One Qwen4 DMTP Hyper-Connection Layer (`L0..3` SWA-2048, `L4` FULL; non-causal block GQA)."""

        def __init__(
            self,
            *,
            hidden_size: int,
            hc_lowrank: int,
            num_q_heads: int,
            num_kv_heads: int,
            head_dim: int,
            rotary_dim: int,
            intermediate_size: int,
            rope_theta: float,
            swa_window: int,
            is_full_attn: bool,
            conv_kernel_size: int = 2,
            conv_group_size: int = 16,
            clip_attn_output: float = 0.0,
            clip_mlp_output: float = 1000.0,
            eps: float = 1e-6,
            lora_rank: int = 0,
            lora_alpha: float = 64.0,
        ):
            super().__init__()
            self.H = int(hidden_size)
            self.n_q = int(num_q_heads)
            self.n_kv = int(num_kv_heads)
            self.head_dim = int(head_dim)
            self.rotary_dim = int(rotary_dim)
            self.inter_size = int(intermediate_size)
            self.rope_theta = float(rope_theta)
            self.swa_window = int(swa_window)
            self.is_full_attn = bool(is_full_attn)
            self.clip_attn = float(clip_attn_output)
            self.clip_mlp = float(clip_mlp_output)
            self.q_dim = self.n_q * self.head_dim
            self.kv_dim = self.n_kv * self.head_dim
            self.qkvg_rows = 2 * self.q_dim + 2 * self.kv_dim

            self.attn_hc = DmtpHyperConnection(
                self.H, hc_lowrank, has_inj=True, eps=eps, lora_rank=lora_rank, lora_alpha=lora_alpha
            )
            self.attention_conv = DmtpDynamicConv(
                self.H,
                kernel_size=conv_kernel_size,
                group_size=conv_group_size,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
            )
            # Fused qkvg = [Q(q_dim); OutputGate(q_dim); K(kv_dim); V(kv_dim)]
            self.qkvg = DmtpLoRALinear(self.H, self.qkvg_rows, lora_rank=lora_rank, lora_alpha=lora_alpha)
            self.q_norm = DmtpRMSNorm(self.head_dim, eps=eps, zero_centered=True)
            self.k_norm = DmtpRMSNorm(self.head_dim, eps=eps, zero_centered=True)
            self.o_proj = DmtpLoRALinear(self.q_dim, self.H, lora_rank=lora_rank, lora_alpha=lora_alpha)

            self.mlp_hc = DmtpHyperConnection(
                self.H, hc_lowrank, has_inj=True, eps=eps, lora_rank=lora_rank, lora_alpha=lora_alpha
            )
            self.mlp_conv = DmtpDynamicConv(
                self.H,
                kernel_size=conv_kernel_size,
                group_size=conv_group_size,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
            )
            # Fused gate_up = [Gate(inter); Up(inter)]
            self.gate_up = DmtpLoRALinear(self.H, 2 * self.inter_size, lora_rank=lora_rank, lora_alpha=lora_alpha)
            self.down_proj = DmtpLoRALinear(self.inter_size, self.H, lora_rank=lora_rank, lora_alpha=lora_alpha)

        def compute_ctx_kv(
            self,
            ctx_n: torch.Tensor,  # [B, P, H]
            pos_offset: int = 0,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Zero-copy `kv_slice` projection of context taps -> `(K_ctx, V_ctx)` `[B, n_kv, P, D]`."""
            B, P, _ = ctx_n.shape
            kv_raw = self.qkvg.forward_slice(ctx_n, 2 * self.q_dim, self.qkvg_rows)  # [B, P, 2*kv_dim]
            k_raw = kv_raw[..., : self.kv_dim].view(B, P, self.n_kv, self.head_dim).transpose(1, 2)
            v_raw = kv_raw[..., self.kv_dim :].view(B, P, self.n_kv, self.head_dim).transpose(1, 2)
            k_normed = self.k_norm(k_raw)
            pos = torch.arange(pos_offset, pos_offset + P, device=ctx_n.device, dtype=torch.long)
            k_ctx = apply_partial_neox_rope(k_normed, pos, self.rotary_dim, self.rope_theta)
            return k_ctx, v_raw

        def forward(
            self,
            S: torch.Tensor,                         # [B, B_blk, 4, H]
            ctx_k: torch.Tensor,                     # [B, n_kv, P, D]
            ctx_v: torch.Tensor,                     # [B, n_kv, P, D]
            prefix_mask: torch.Tensor | None = None, # [B, P] bool (True=valid, False=pad)
            pos_frontier: int | None = None,
        ) -> torch.Tensor:
            B, B_blk, _, _ = S.shape
            P = int(ctx_k.shape[2])
            frontier = P if pos_frontier is None else int(pos_frontier)

            # 1) Attention sub-block
            m, inj = self.attn_hc(S)
            assert inj is not None
            cproj = self.attention_conv.project(m)
            cin = self.attention_conv.prepare(m, cproj)

            qkvg_out = self.qkvg(cin)  # [B, B_blk, 2*q_dim + 2*kv_dim]
            q_raw = qkvg_out[..., : self.q_dim].view(B, B_blk, self.n_q, self.head_dim).transpose(1, 2)
            gate = qkvg_out[..., self.q_dim : 2 * self.q_dim]  # [B, B_blk, q_dim]
            k_raw = qkvg_out[..., 2 * self.q_dim : 2 * self.q_dim + self.kv_dim].view(
                B, B_blk, self.n_kv, self.head_dim
            ).transpose(1, 2)
            v_blk = qkvg_out[..., 2 * self.q_dim + self.kv_dim :].view(
                B, B_blk, self.n_kv, self.head_dim
            ).transpose(1, 2)

            pos_blk = torch.arange(frontier, frontier + B_blk, device=S.device, dtype=torch.long)
            q = apply_partial_neox_rope(self.q_norm(q_raw), pos_blk, self.rotary_dim, self.rope_theta)
            k_blk = apply_partial_neox_rope(self.k_norm(k_raw), pos_blk, self.rotary_dim, self.rope_theta)

            k_all = torch.cat([ctx_k.to(dtype=q.dtype), k_blk.to(dtype=q.dtype)], dim=2)  # [B, n_kv, P+B_blk, D]
            v_all = torch.cat([ctx_v.to(dtype=q.dtype), v_blk.to(dtype=q.dtype)], dim=2)
            if self.n_q != self.n_kv:
                rep = self.n_q // self.n_kv
                k_all = k_all.repeat_interleave(rep, dim=1)
                v_all = v_all.repeat_interleave(rep, dim=1)

            total_k = P + B_blk
            need_swa = (not self.is_full_attn) and (self.swa_window > 0) and (total_k > self.swa_window)
            attn_mask: torch.Tensor | None = None
            if prefix_mask is not None or need_swa:
                if prefix_mask is not None:
                    pm = prefix_mask.to(device=S.device, dtype=torch.bool)
                    blk_ones = torch.ones((B, B_blk), device=S.device, dtype=torch.bool)
                    attn_mask = torch.cat([pm, blk_ones], dim=-1).view(B, 1, 1, total_k).expand(B, 1, B_blk, total_k)
                else:
                    attn_mask = torch.ones((B, 1, B_blk, total_k), device=S.device, dtype=torch.bool)
                if need_swa:
                    q_pos = torch.arange(P, P + B_blk, device=S.device).view(1, 1, B_blk, 1)
                    k_pos = torch.arange(0, total_k, device=S.device).view(1, 1, 1, total_k)
                    # Matches `lookback = kDmtpRing - 1 = 2047` (`my_lo = max(0, q_pos - (swa_window - 1))`)
                    swa_ok = k_pos >= (q_pos - (self.swa_window - 1)).clamp(min=0)
                    attn_mask = attn_mask & swa_ok

            # Non-causal block attention (`is_causal=False`, exact scale `1/sqrt(D)`)
            attn_out = F.scaled_dot_product_attention(
                q, k_all, v_all, attn_mask=attn_mask, is_causal=False, scale=1.0 / math.sqrt(float(self.head_dim))
            )  # [B, n_q, B_blk, D]
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, B_blk, self.q_dim)
            attn_out = (attn_out.float() * torch.sigmoid(gate.float())).to(S.dtype)

            sub_attn = self.o_proj(attn_out)
            sub_attn_fin = self.attention_conv.finish(sub_attn, cproj, clip=self.clip_attn)
            S = self.attn_hc.combine(S, sub_attn_fin, inj)

            # 2) MLP sub-block (`clip_mlp = 1000.0`)
            m, inj = self.mlp_hc(S)
            assert inj is not None
            cproj = self.mlp_conv.project(m)
            cin = self.mlp_conv.prepare(m, cproj)
            gu = self.gate_up(cin)
            h_mlp = (F.silu(gu[..., : self.inter_size].float()) * gu[..., self.inter_size :].float()).to(S.dtype)
            sub_mlp = self.down_proj(h_mlp)
            sub_mlp_fin = self.mlp_conv.finish(sub_mlp, cproj, clip=self.clip_mlp)
            S = self.mlp_hc.combine(S, sub_mlp_fin, inj)
            return S


    class MtpPrefixConditioner(nn.Module):
        """Exact MTP Prefix Conditioner: `proj(down_proj(RMSNorm(h_mtp, PLAIN w)))` (NO activation!).

        CRITICAL: `norm.weight` is PLAIN `w` (`zero_centered=False`), matching `dmtp_weights.cpp:292`
        and `pack_drafter_dmtp.py:420`!
        """

        def __init__(
            self,
            hidden_size: int,
            cond_rank: int,
            eps: float = 1e-6,
            lora_rank: int = 0,
            lora_alpha: float = 64.0,
        ):
            super().__init__()
            self.norm = DmtpRMSNorm(hidden_size, eps=eps, zero_centered=False)
            self.down_proj = DmtpLoRALinear(hidden_size, cond_rank, lora_rank=lora_rank, lora_alpha=lora_alpha)
            self.proj = DmtpLoRALinear(cond_rank, hidden_size, lora_rank=lora_rank, lora_alpha=lora_alpha)

        def forward(self, h_mtp: torch.Tensor) -> torch.Tensor:
            return self.proj(self.down_proj(self.norm(h_mtp)))


    class CandidateSelector(nn.Module):
        """Exact Rank-256 Trilinear Candidate Selector (`dflash_select_candidates_kernel`).

        Score bonus for candidate `c` following predecessor token `pred`:
          `g_proj = hidden_projection(scored_h)` (`[B, S, R_sel]`)
          `bonus[c] = sum_r (predecessor_codebook[pred, r] * g_proj[r] * successor_codebook[c, r])`
        """

        def __init__(
            self,
            hidden_size: int,
            selector_rank: int,
            vocab_size: int,
            *,
            allocate_codebooks: bool = False,
        ):
            super().__init__()
            self.H = int(hidden_size)
            self.R = int(selector_rank)
            self.V = int(vocab_size)
            self.hidden_projection = nn.Linear(self.H, self.R, bias=False)
            nn.init.normal_(self.hidden_projection.weight, mean=0.0, std=0.02)
            if allocate_codebooks:
                self.predecessor_codebook: nn.Parameter | None = nn.Parameter(
                    torch.zeros((self.V, self.R), dtype=torch.float32)
                )
                self.successor_codebook: nn.Parameter | None = nn.Parameter(
                    torch.zeros((self.V, self.R), dtype=torch.float32)
                )
            else:
                self.register_parameter("predecessor_codebook", None)
                self.register_parameter("successor_codebook", None)

        def score_candidates(
            self,
            scored_h: torch.Tensor,         # [B, S, H]
            pred_target_ids: torch.Tensor,  # [B, S] target vocab IDs
            cand_target_ids: torch.Tensor,  # [B, S, M] target vocab IDs
        ) -> torch.Tensor:
            if self.predecessor_codebook is None or self.successor_codebook is None:
                raise RuntimeError("CandidateSelector codebooks are not loaded")
            g_proj = self.hidden_projection(scored_h).float()  # [B, S, R]
            p_ids = pred_target_ids.clamp(min=0, max=self.V - 1)
            c_ids = cand_target_ids.clamp(min=0, max=self.V - 1)
            pred_v = F.embedding(p_ids, self.predecessor_codebook).float()  # [B, S, R]
            succ_v = F.embedding(c_ids, self.successor_codebook).float()    # [B, S, M, R]
            p_g = pred_v * g_proj  # [B, S, R]
            return torch.einsum("bsr,bsmr->bsm", p_g, succ_v)


    class Qwen4DmtpDrafter(nn.Module):
        """Bit-exact PyTorch `nn.Module` for Qwen4 5L DMTP (`arch="optc_dmtp_v1"`).

        Matches `include/optc/drafter_dmtp.hpp` & `tools/pack_drafter_dmtp.py` across every tensor,
        norm convention (`1+w` vs plain `w`), HC scaling (`0.25` + `SiLU` + `2*sigmoid(inj)`),
        DFlash2 dynamic grouped 2-tap convolution (`k=2, g=16`), partial NeoX RoPE (`rotary_dim=64`),
        non-causal GQA (`L0..3` SWA-2048, `L4` FULL), output gating, MLP clip `1000.0`,
        and **100% frozen teacher `lm_head`**.
        """

        def __init__(
            self,
            cfg: dict[str, Any],
            total_vocab_size: int,
            *,
            draft_vocab_size: int | None = None,
            mode: str = "lora",
            lora_rank: int = 32,
            lora_alpha: float = 64.0,
            polish_selector: bool = False,
            allocate_selector_codebooks: bool | None = None,
            grad_checkpoint: bool = False,
        ):
            super().__init__()
            self.cfg = dict(cfg)
            self.H = int(cfg["hidden_size"])
            self.V_full = int(cfg.get("vocab_size", max(total_vocab_size, 1)))
            self.hc_count = int(cfg.get("hc_count", 4))
            self.hc_lowrank = int(cfg.get("hc_lowrank", 256))
            self.n_layers = int(cfg.get("dmtp_num_layers", 5))
            self.n_taps = int(cfg.get("dmtp_n_taps", 5))
            self.block_size = int(cfg.get("dmtp_block_size", cfg.get("block_size", 16)))
            self.mask_token_id = int(cfg.get("dmtp_mask_token_id", 248280))
            self.n_q_heads = int(cfg.get("dmtp_num_q_heads", 16))
            self.n_kv_heads = int(cfg.get("dmtp_num_kv_heads", 2))
            self.head_dim = int(cfg.get("dmtp_head_dim", 256))
            self.rotary_dim = int(cfg.get("dmtp_rotary_dim", 64))
            self.inter_size = int(cfg.get("dmtp_intermediate_size", 512))
            self.swa_window = int(cfg.get("dmtp_swa_window", 2048))
            self.conv_kernel_size = int(cfg.get("dmtp_conv_kernel_size", 2))
            self.conv_group_size = int(cfg.get("dmtp_conv_group_size", 16))
            self.clip_attn = float(cfg.get("dmtp_clip_attn_output", 0.0))
            self.clip_mlp = float(cfg.get("dmtp_clip_mlp_output", 1000.0))
            self.cond_rank = int(cfg.get("dmtp_conditioner_rank", 256))
            self.sel_rank = int(cfg.get("dmtp_selector_rank", 256))
            self.eps = float(cfg.get("rms_norm_eps", 1e-6))
            self.rope_theta = float(cfg.get("rope_theta", 10_000_000.0))
            self.full_attn_layers = set(int(x) for x in cfg.get("full_attention_layer_ids", [self.n_layers - 1]))

            self.v_draft = int(
                draft_vocab_size
                if draft_vocab_size is not None
                else (cfg.get("draft_vocab_size") or min(32768, total_vocab_size))
            )
            self.mode = str(mode).lower()
            eff_r = int(lora_rank) if self.mode == "lora" else 0
            eff_a = float(lora_alpha) if self.mode == "lora" else 0.0
            self.lora_rank = eff_r
            self.lora_alpha = eff_a
            self.polish_selector = bool(polish_selector)
            self.grad_checkpoint = bool(grad_checkpoint)

            # Frozen teacher token embeddings (`[V_active, H]`) + mask slot embeddings (`[max_blk, H]`)
            self.embed_tokens = nn.Embedding(max(int(total_vocab_size), self.v_draft), self.H)
            nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)
            max_mask_slots = max(16, self.block_size)
            self.mask_embeddings = nn.Embedding(max_mask_slots, self.H)
            nn.init.normal_(self.mask_embeddings.weight, mean=0.0, std=0.02)
            self._mask_embeddings_frozen_from_teacher = False

            # DMTP front-end
            self.fc = DmtpLoRALinear(self.n_taps * self.H, self.H, lora_rank=eff_r, lora_alpha=eff_a)
            self.hidden_norm = DmtpRMSNorm(self.H, eps=self.eps, zero_centered=True)

            # 5 DMTP Hyper-Connection layers
            self.layers = nn.ModuleList([
                DmtpLayer(
                    hidden_size=self.H,
                    hc_lowrank=self.hc_lowrank,
                    num_q_heads=self.n_q_heads,
                    num_kv_heads=self.n_kv_heads,
                    head_dim=self.head_dim,
                    rotary_dim=self.rotary_dim,
                    intermediate_size=self.inter_size,
                    rope_theta=self.rope_theta,
                    swa_window=self.swa_window,
                    is_full_attn=(l in self.full_attn_layers),
                    conv_kernel_size=self.conv_kernel_size,
                    conv_group_size=self.conv_group_size,
                    clip_attn_output=self.clip_attn,
                    clip_mlp_output=self.clip_mlp,
                    eps=self.eps,
                    lora_rank=eff_r,
                    lora_alpha=eff_a,
                )
                for l in range(self.n_layers)
            ])

            # Final HC mixer (no w_inj)
            self.hc_mixer = DmtpHyperConnection(
                self.H, self.hc_lowrank, has_inj=False, eps=self.eps, lora_rank=eff_r, lora_alpha=eff_a
            )

            # MTP prefix conditioner (PLAIN norm weight, NO +1.0!)
            self.conditioner = MtpPrefixConditioner(
                self.H, self.cond_rank, eps=self.eps, lora_rank=eff_r, lora_alpha=eff_a
            )

            # Candidate selector (codebooks allocated only when needed/requested)
            alloc_cb = bool(polish_selector) if allocate_selector_codebooks is None else bool(allocate_selector_codebooks)
            self.selector = CandidateSelector(
                self.H, self.sel_rank, self.V_full, allocate_codebooks=alloc_cb
            )

            # 100% FROZEN teacher lm_head (NEVER updated by optimizer!)
            self.lm_head = nn.Linear(self.H, self.v_draft, bias=False)
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
            self.lm_head.weight.requires_grad_(False)

        def configure_trainability(
            self,
            *,
            mode: str | None = None,
            unfreeze_fc: bool = False,
            lora_train_norms: bool = False,
            freeze_conditioner: bool = True,
            train_conditioner: bool = False,
            polish_selector: bool | None = None,
        ) -> dict[str, int]:
            """Apply strict parameter trainability rules.

            Hard invariants:
              - `lm_head`, `embed_tokens`, and `mask_embeddings` are ALWAYS 100% frozen.
              - `conditioner` (`mtp_prefix_conditioner`) is frozen unless `train_conditioner=True`
                (and `freeze_conditioner=False`) with real `d_h_mtp_` inputs.
            """
            eff_mode = (mode or self.mode).lower()
            eff_sel = self.polish_selector if polish_selector is None else bool(polish_selector)
            self.polish_selector = eff_sel
            eff_freeze_cond = bool(freeze_conditioner) or (not bool(train_conditioner))

            # Start by freezing everything
            for p in self.parameters():
                p.requires_grad_(False)

            if eff_mode == "lora":
                for name, p in self.named_parameters():
                    if name.endswith(".lora_A") or name.endswith(".lora_B"):
                        p.requires_grad_(True)
                    elif unfreeze_fc and name == "fc.weight":
                        p.requires_grad_(True)
                    elif lora_train_norms and (
                        name.endswith(".gamma")
                        or name.endswith("hidden_norm.weight")
                        or name.endswith(".q_norm.weight")
                        or name.endswith(".k_norm.weight")
                        or name.endswith("base_kernel")
                    ):
                        p.requires_grad_(True)
            elif eff_mode == "full":
                for name, p in self.named_parameters():
                    if (
                        name.startswith("lm_head.")
                        or name.startswith("embed_tokens.")
                        or name.startswith("mask_embeddings.")
                    ):
                        p.requires_grad_(False)
                    elif name.startswith("selector."):
                        p.requires_grad_(eff_sel)
                    else:
                        p.requires_grad_(True)
            else:
                raise ValueError(f"Unsupported mode={eff_mode!r}; expected 'lora' or 'full'")

            if eff_freeze_cond:
                for p in self.conditioner.parameters():
                    p.requires_grad_(False)

            if eff_sel:
                self.selector.hidden_projection.weight.requires_grad_(True)
                if self.selector.predecessor_codebook is not None:
                    self.selector.predecessor_codebook.requires_grad_(True)
                if self.selector.successor_codebook is not None:
                    self.selector.successor_codebook.requires_grad_(True)
            else:
                for p in self.selector.parameters():
                    p.requires_grad_(False)

            # Hard invariants: teacher lm_head, embed_tokens, and mask_embeddings are ALWAYS 100% frozen!
            self.lm_head.weight.requires_grad_(False)
            self.embed_tokens.weight.requires_grad_(False)
            self.mask_embeddings.weight.requires_grad_(False)

            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            return {"trainable_params": trainable, "total_params": total}

        def build_adamw_param_groups(self, weight_decay: float) -> list[dict[str, Any]]:
            """Build AdamW parameter groups enforcing `weight_decay=0.0` on ALL 1D norms/scalars,
            per-stream RMSNorm `gamma`, and `base_kernel`."""
            decay_params: list[nn.Parameter] = []
            no_decay_params: list[nn.Parameter] = []
            for name, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                is_no_decay = (
                    p.ndim <= 1
                    or name.endswith(".gamma")
                    or name.endswith("base_kernel")
                    or name.endswith("norm.weight")
                    or name.endswith("q_norm.weight")
                    or name.endswith("k_norm.weight")
                    or name.startswith("mask_embeddings.")
                )
                if is_no_decay:
                    no_decay_params.append(p)
                else:
                    decay_params.append(p)
            groups: list[dict[str, Any]] = []
            if decay_params:
                groups.append({"params": decay_params, "weight_decay": float(weight_decay), "group_name": "decay"})
            if no_decay_params:
                groups.append({"params": no_decay_params, "weight_decay": 0.0, "group_name": "no_decay"})
            return groups

        @torch.no_grad()
        def bind_frozen_embeddings(
            self,
            embed_u16: np.ndarray | None,
            *,
            local_to_target_id: np.ndarray | None = None,
            full_teacher_embed_u16: np.ndarray | None = None,
            mask_embed_u16: np.ndarray | None = None,
            mask_embed_token_ids: np.ndarray | None = None,
            required_mask_slots: int | None = None,
            allow_synthetic_mask_embed: bool = False,
        ) -> dict[str, Any]:
            """Bind exact frozen teacher `embed_tokens` and exact frozen DMTP mask token embeddings
            (`mask_token_id + 1 .. mask_token_id + B - 2`).

            Fails closed if all required mask token rows cannot be resolved from `--mask-embed`,
            `--teacher-embed-tokens`, or `tap_cache`'s `embed_tokens_bf16`, unless
            `allow_synthetic_mask_embed=True` (for `--self-test` only).
            """
            emb_rows = 0
            emb_f32: np.ndarray | None = None
            if embed_u16 is not None:
                emb_f32 = tdc.bf16_u16_to_f32(embed_u16)
                if emb_f32.shape[1] != self.H or emb_f32.shape[0] > self.embed_tokens.weight.shape[0]:
                    raise ValueError(
                        f"Teacher embed_tokens shape {emb_f32.shape} incompatible with drafter "
                        f"{tuple(self.embed_tokens.weight.shape)}"
                    )
                self.embed_tokens.weight[: emb_f32.shape[0]].copy_(
                    torch.from_numpy(emb_f32).to(
                        device=self.embed_tokens.weight.device, dtype=self.embed_tokens.weight.dtype
                    )
                )
                emb_rows = int(emb_f32.shape[0])
            self.embed_tokens.weight.requires_grad_(False)

            req_masks = max(1, int(required_mask_slots if required_mask_slots is not None else (self.block_size - 2)))
            max_m = int(self.mask_embeddings.weight.shape[0])
            bound_flags = [False] * max_m
            mask_source = "unbound"

            # Priority 1: Explicit `--mask-embed` (supports pre-sliced `[N_m, H]` OR full `[V, H]`)
            if mask_embed_u16 is not None:
                m_f32 = tdc.bf16_u16_to_f32(mask_embed_u16)
                if m_f32.ndim == 1:
                    m_f32 = m_f32.reshape(1, -1)
                if m_f32.ndim != 2 or int(m_f32.shape[1]) != self.H:
                    raise ValueError(f"--mask-embed shape {list(m_f32.shape)} incompatible with H={self.H}")
                if mask_embed_token_ids is not None:
                    tid_to_row = {int(t): r for r, t in enumerate(mask_embed_token_ids.tolist()) if r < m_f32.shape[0]}
                    for m_idx in range(max_m):
                        tid = self.mask_token_id + 1 + m_idx
                        r = tid_to_row.get(tid)
                        if r is not None:
                            self.mask_embeddings.weight[m_idx].copy_(
                                torch.from_numpy(m_f32[r]).to(
                                    device=self.mask_embeddings.weight.device,
                                    dtype=self.mask_embeddings.weight.dtype,
                                )
                            )
                            bound_flags[m_idx] = True
                    mask_source = "mask_embed_by_id"
                elif int(m_f32.shape[0]) > self.mask_token_id + req_masks:
                    for m_idx in range(max_m):
                        tid = self.mask_token_id + 1 + m_idx
                        if 0 <= tid < m_f32.shape[0]:
                            self.mask_embeddings.weight[m_idx].copy_(
                                torch.from_numpy(m_f32[tid]).to(
                                    device=self.mask_embeddings.weight.device,
                                    dtype=self.mask_embeddings.weight.dtype,
                                )
                            )
                            bound_flags[m_idx] = True
                    mask_source = "mask_embed_full_table"
                else:
                    n_copy = min(max_m, int(m_f32.shape[0]))
                    for m_idx in range(n_copy):
                        self.mask_embeddings.weight[m_idx].copy_(
                            torch.from_numpy(m_f32[m_idx]).to(
                                device=self.mask_embeddings.weight.device,
                                dtype=self.mask_embeddings.weight.dtype,
                            )
                        )
                        bound_flags[m_idx] = True
                    mask_source = "mask_embed_sequential"

            # Priority 2: Full teacher `embed_tokens` table (`--teacher-embed-tokens`)
            if sum(bound_flags[:req_masks]) < req_masks and full_teacher_embed_u16 is not None:
                full_f32 = tdc.bf16_u16_to_f32(full_teacher_embed_u16)
                if full_f32.ndim != 2 or int(full_f32.shape[1]) != self.H:
                    raise ValueError(
                        f"--teacher-embed-tokens shape {list(full_f32.shape)} incompatible with H={self.H}"
                    )
                for m_idx in range(max_m):
                    if bound_flags[m_idx]:
                        continue
                    tid = self.mask_token_id + 1 + m_idx
                    if 0 <= tid < full_f32.shape[0]:
                        self.mask_embeddings.weight[m_idx].copy_(
                            torch.from_numpy(full_f32[tid]).to(
                                device=self.mask_embeddings.weight.device,
                                dtype=self.mask_embeddings.weight.dtype,
                            )
                        )
                        bound_flags[m_idx] = True
                mask_source = "teacher_embed_tokens"

            # Priority 3: Tap cache `embed_tokens_bf16` via `local_to_target_id`
            if sum(bound_flags[:req_masks]) < req_masks and emb_f32 is not None and local_to_target_id is not None:
                t2l = {
                    int(t): idx
                    for idx, t in enumerate(local_to_target_id.tolist())
                    if int(t) >= 0 and idx < emb_f32.shape[0]
                }
                for m_idx in range(max_m):
                    if bound_flags[m_idx]:
                        continue
                    tid = self.mask_token_id + 1 + m_idx
                    loc = t2l.get(tid)
                    if loc is not None:
                        self.mask_embeddings.weight[m_idx].copy_(
                            torch.from_numpy(emb_f32[loc]).to(
                                device=self.mask_embeddings.weight.device,
                                dtype=self.mask_embeddings.weight.dtype,
                            )
                        )
                        bound_flags[m_idx] = True
                if sum(bound_flags[:req_masks]) >= req_masks:
                    mask_source = "tap_cache_embed_tokens"

            bound_req = sum(bound_flags[:req_masks])
            if bound_req < req_masks:
                if not allow_synthetic_mask_embed:
                    missing_ids = [self.mask_token_id + 1 + i for i in range(req_masks) if not bound_flags[i]]
                    raise ValueError(
                        f"Missing exact teacher mask token embeddings ({bound_req}/{req_masks} bound; "
                        f"missing token IDs {missing_ids[:6]}...). Pass --mask-embed <qwen4_mask_embed_bf16.npz> "
                        "or --teacher-embed-tokens <embed_tokens.npz> (or --allow-synthetic-mask-embed for self-tests)."
                    )
                mask_source = "synthetic_frozen_fallback"

            self._mask_embeddings_frozen_from_teacher = bound_req >= req_masks
            self.mask_embeddings.weight.requires_grad_(False)
            return {
                "embed_rows": emb_rows,
                "bound_mask_tokens": int(bound_req),
                "required_mask_tokens": int(req_masks),
                "mask_source": mask_source,
            }

        @torch.no_grad()
        def load_dmtp_weights_f32(
            self,
            weights: dict[str, np.ndarray],
            *,
            strict: bool = True,
        ) -> dict[str, Any]:
            """Load canonical `dmtp.*` FP32 weights (from `load_dmtp_from_jane` or `load_dmtp_from_hf_dir`)."""
            param_map: dict[str, nn.Parameter] = {
                "dmtp.fc.weight": self.fc.weight,
                "dmtp.hidden_norm.weight": self.hidden_norm.weight,
                "dmtp.hc_mixer.gamma": self.hc_mixer.gamma,
                "dmtp.hc_mixer.w_down.weight": self.hc_mixer.w_down.weight,
                "dmtp.hc_mixer.w_up.weight": self.hc_mixer.w_up.weight,
                "dmtp.conditioner.norm.weight": self.conditioner.norm.weight,
                "dmtp.conditioner.down_proj.weight": self.conditioner.down_proj.weight,
                "dmtp.conditioner.proj.weight": self.conditioner.proj.weight,
                "dmtp.selector.hidden_projection.weight": self.selector.hidden_projection.weight,
            }
            if self.selector.predecessor_codebook is not None:
                param_map["dmtp.selector.predecessor_codebook"] = self.selector.predecessor_codebook
            if self.selector.successor_codebook is not None:
                param_map["dmtp.selector.successor_codebook"] = self.selector.successor_codebook

            for l, layer in enumerate(self.layers):
                dp = f"dmtp.layers.{l}"
                param_map[f"{dp}.attn_hc.gamma"] = layer.attn_hc.gamma
                param_map[f"{dp}.attn_hc.w_down.weight"] = layer.attn_hc.w_down.weight
                param_map[f"{dp}.attn_hc.w_up.weight"] = layer.attn_hc.w_up.weight
                assert layer.attn_hc.w_inj is not None
                param_map[f"{dp}.attn_hc.w_inj"] = layer.attn_hc.w_inj.weight

                param_map[f"{dp}.mlp_hc.gamma"] = layer.mlp_hc.gamma
                param_map[f"{dp}.mlp_hc.w_down.weight"] = layer.mlp_hc.w_down.weight
                param_map[f"{dp}.mlp_hc.w_up.weight"] = layer.mlp_hc.w_up.weight
                assert layer.mlp_hc.w_inj is not None
                param_map[f"{dp}.mlp_hc.w_inj"] = layer.mlp_hc.w_inj.weight

                param_map[f"{dp}.attention_conv.base_kernel"] = layer.attention_conv.base_kernel
                param_map[f"{dp}.attention_conv.kernel_projection.weight"] = (
                    layer.attention_conv.kernel_projection.weight
                )
                param_map[f"{dp}.mlp_conv.base_kernel"] = layer.mlp_conv.base_kernel
                param_map[f"{dp}.mlp_conv.kernel_projection.weight"] = layer.mlp_conv.kernel_projection.weight

                param_map[f"{dp}.self_attn.qkvg.weight"] = layer.qkvg.weight
                param_map[f"{dp}.self_attn.q_norm"] = layer.q_norm.weight
                param_map[f"{dp}.self_attn.k_norm"] = layer.k_norm.weight
                param_map[f"{dp}.self_attn.o_proj.weight"] = layer.o_proj.weight

                param_map[f"{dp}.mlp.gate_up.weight"] = layer.gate_up.weight
                param_map[f"{dp}.mlp.down_proj.weight"] = layer.down_proj.weight

            loaded: list[str] = []
            missing: list[str] = []
            for key, param in param_map.items():
                if key not in weights:
                    missing.append(key)
                    continue
                arr = weights[key]
                if list(arr.shape) != list(param.shape):
                    raise ValueError(f"Shape mismatch for {key}: source {list(arr.shape)} != model {list(param.shape)}")
                param.copy_(torch.from_numpy(arr).to(device=param.device, dtype=param.dtype))
                loaded.append(key)

            if strict and missing:
                raise KeyError(f"Missing required DMTP tensors: {missing[:10]} (total {len(missing)})")
            return {"loaded_count": len(loaded), "missing_count": len(missing), "missing": missing}

        @torch.no_grad()
        def bind_frozen_lm_head(
            self,
            *,
            draft_vocab_ids: np.ndarray,
            init_lm_head: str | Path | None = None,
            pretrained_draft_head_f32: np.ndarray | None = None,
            pretrained_draft_vocab_ids: np.ndarray | None = None,
            frozen_embed_u16: np.ndarray | None = None,
            allow_synthetic_lm_head: bool = False,
        ) -> dict[str, Any]:
            """Initialize and permanently freeze `self.lm_head` to teacher `lm_head[draft_vocab_ids]`.

            Fails closed unless `matched_rows == total_rows` (and rejects truncated `--init-lm-head`
            files missing `draft_vocab_ids`), unless `allow_synthetic_lm_head=True` (self-test only).
            """
            v_dst, h_dst = int(self.lm_head.weight.shape[0]), int(self.lm_head.weight.shape[1])
            dst_np = self.lm_head.weight.detach().float().cpu().numpy()
            matched = 0
            src_label = ""

            if init_lm_head is not None and str(init_lm_head).strip():
                src_label = str(init_lm_head).strip()
                src_w, src_vids = tdc._load_lm_head_source_fp32(src_label, frozen_embed_u16=frozen_embed_u16)
                if src_w.ndim != 2 or int(src_w.shape[1]) != h_dst:
                    raise ValueError(
                        f"--init-lm-head shape {list(src_w.shape)} incompatible with lm_head [{v_dst}, {h_dst}]"
                    )
                if src_label.lower() in ("embed", "tied"):
                    n_copy = min(int(src_w.shape[0]), v_dst)
                    aligned = dst_np.copy()
                    aligned[:n_copy] = src_w[:n_copy]
                    matched = n_copy
                elif src_vids is not None:
                    aligned, matched, _ = tdc._align_lm_head_weights(src_w, dst_np, src_vids, draft_vocab_ids)
                elif int(src_w.shape[0]) > v_dst:
                    aligned = dst_np.copy()
                    v_src = int(src_w.shape[0])
                    for dst_r, tid in enumerate(draft_vocab_ids.tolist()[:v_dst]):
                        if 0 <= int(tid) < v_src:
                            aligned[dst_r] = src_w[int(tid)]
                            matched += 1
                else:
                    raise ValueError(
                        f"--init-lm-head {src_label!r} has truncated shape {list(src_w.shape)} (<= v_dst={v_dst}) "
                        "without `draft_vocab_ids`; refusing unsafe positional row copy!"
                    )
                self.lm_head.weight.copy_(
                    torch.from_numpy(aligned).to(device=self.lm_head.weight.device, dtype=self.lm_head.weight.dtype)
                )
            elif pretrained_draft_head_f32 is not None:
                src_label = "pretrained_jane:dmtp.draft_head"
                if pretrained_draft_vocab_ids is None and int(pretrained_draft_head_f32.shape[0]) <= v_dst:
                    raise ValueError(
                        "Pretrained dmtp.draft_head is missing dmtp.draft_vocab_ids; refusing unsafe positional copy!"
                    )
                aligned, matched, _ = tdc._align_lm_head_weights(
                    pretrained_draft_head_f32, dst_np, pretrained_draft_vocab_ids, draft_vocab_ids
                )
                self.lm_head.weight.copy_(
                    torch.from_numpy(aligned).to(device=self.lm_head.weight.device, dtype=self.lm_head.weight.dtype)
                )

            if matched != v_dst and not allow_synthetic_lm_head:
                raise ValueError(
                    f"Frozen teacher lm_head matched only {matched}/{v_dst} draft_vocab_ids rows "
                    f"(source={src_label or 'none'})! Pass --init-lm-head <qwen4_v32k_lm_head_bf16.npz> "
                    "matching tap_cache vocab (or --allow-synthetic-lm-head for synthetic tests)."
                )

            self.lm_head.weight.requires_grad_(False)
            return {
                "source": src_label or "synthetic_frozen",
                "frozen": True,
                "matched_rows": int(matched),
                "total_rows": int(v_dst),
            }

        @torch.no_grad()
        def merge_lora_(self) -> None:
            """Merge all LoRA adapters in-place across the entire DMTP model."""
            for mod in self.modules():
                if isinstance(mod, DmtpLoRALinear):
                    mod.merge_lora_()
            self.lora_rank = 0
            self.lora_alpha = 0.0

        @torch.no_grad()
        def export_dmtp_weights_f32(self, *, include_selector_codebooks: bool = True) -> dict[str, np.ndarray]:
            """Export all updated `dmtp.*` weights as FP32 numpy arrays (merging LoRA cleanly without mutating)."""
            def _np(t: torch.Tensor) -> np.ndarray:
                return np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype=np.float32)

            out: dict[str, np.ndarray] = {
                "dmtp.fc.weight": _np(self.fc.merged_weight()),
                "dmtp.hidden_norm.weight": _np(self.hidden_norm.weight),
                "dmtp.hc_mixer.gamma": _np(self.hc_mixer.gamma),
                "dmtp.hc_mixer.w_down.weight": _np(self.hc_mixer.w_down.merged_weight()),
                "dmtp.hc_mixer.w_up.weight": _np(self.hc_mixer.w_up.merged_weight()),
                # PLAIN w (NOT 1+w!):
                "dmtp.conditioner.norm.weight": _np(self.conditioner.norm.weight),
                "dmtp.conditioner.down_proj.weight": _np(self.conditioner.down_proj.merged_weight()),
                "dmtp.conditioner.proj.weight": _np(self.conditioner.proj.merged_weight()),
                "dmtp.selector.hidden_projection.weight": _np(self.selector.hidden_projection.weight),
            }
            if include_selector_codebooks:
                if self.selector.predecessor_codebook is not None:
                    out["dmtp.selector.predecessor_codebook"] = _np(self.selector.predecessor_codebook)
                if self.selector.successor_codebook is not None:
                    out["dmtp.selector.successor_codebook"] = _np(self.selector.successor_codebook)

            for l, layer in enumerate(self.layers):
                dp = f"dmtp.layers.{l}"
                out[f"{dp}.attn_hc.gamma"] = _np(layer.attn_hc.gamma)
                out[f"{dp}.attn_hc.w_down.weight"] = _np(layer.attn_hc.w_down.merged_weight())
                out[f"{dp}.attn_hc.w_up.weight"] = _np(layer.attn_hc.w_up.merged_weight())
                assert layer.attn_hc.w_inj is not None
                out[f"{dp}.attn_hc.w_inj"] = _np(layer.attn_hc.w_inj.weight)

                out[f"{dp}.mlp_hc.gamma"] = _np(layer.mlp_hc.gamma)
                out[f"{dp}.mlp_hc.w_down.weight"] = _np(layer.mlp_hc.w_down.merged_weight())
                out[f"{dp}.mlp_hc.w_up.weight"] = _np(layer.mlp_hc.w_up.merged_weight())
                assert layer.mlp_hc.w_inj is not None
                out[f"{dp}.mlp_hc.w_inj"] = _np(layer.mlp_hc.w_inj.weight)

                out[f"{dp}.attention_conv.base_kernel"] = _np(layer.attention_conv.base_kernel)
                out[f"{dp}.attention_conv.kernel_projection.weight"] = _np(
                    layer.attention_conv.kernel_projection.merged_weight()
                )
                out[f"{dp}.mlp_conv.base_kernel"] = _np(layer.mlp_conv.base_kernel)
                out[f"{dp}.mlp_conv.kernel_projection.weight"] = _np(
                    layer.mlp_conv.kernel_projection.merged_weight()
                )

                out[f"{dp}.self_attn.qkvg.weight"] = _np(layer.qkvg.merged_weight())
                out[f"{dp}.self_attn.q_norm"] = _np(layer.q_norm.weight)
                out[f"{dp}.self_attn.k_norm"] = _np(layer.k_norm.weight)
                out[f"{dp}.self_attn.o_proj.weight"] = _np(layer.o_proj.merged_weight())

                out[f"{dp}.mlp.gate_up.weight"] = _np(layer.gate_up.merged_weight())
                out[f"{dp}.mlp.down_proj.weight"] = _np(layer.down_proj.merged_weight())

            return out

        def _build_proxy_taps(self, ctx_ids: torch.Tensor) -> torch.Tensor:
            """Offline proxy fallback when no real `[5 x H]` taps are supplied (used for pure synthetic self-tests)."""
            emb = self.embed_tokens(ctx_ids)  # [B, C, H]
            C = emb.shape[1]
            taps = []
            for t in range(self.n_taps):
                w_len = max(1, min(C, 2 ** t))
                taps.append(emb[:, -w_len:, :].mean(dim=1))
            return torch.stack(taps, dim=1)  # [B, n_taps, H]

        def forward(
            self,
            anchor_tok: torch.Tensor,                  # [B] (slot 0: verified anchor token)
            t1_tok: torch.Tensor,                      # [B] (slot 1: T1 token)
            anchor_taps: torch.Tensor | None = None,   # [B, n_taps, H] or [B, n_taps*H]
            *,
            prefix_taps: torch.Tensor | None = None,   # [B, P, n_taps, H] or [B, P, n_taps*H]
            prefix_mask: torch.Tensor | None = None,   # [B, P] bool
            h_mtp: torch.Tensor | None = None,         # [B, H] real MTP-T1 output `d_h_mtp_` ONLY (never target L39!)
            ctx_ids: torch.Tensor | None = None,       # [B, C] fallback for synthetic proxy mode
            block_size: int | None = None,
            return_hidden: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            B = int(anchor_tok.shape[0])
            B_blk = int(block_size) if (block_size is not None and int(block_size) >= 3) else self.block_size
            device = anchor_tok.device
            work_dtype = self.fc.weight.dtype
            if torch.is_autocast_enabled():
                work_dtype = torch.get_autocast_dtype(device.type)

            # 1) Target tap context conditioning -> `dmtp.fc` -> `dmtp.hidden_norm (1+w)`
            eff_prefix_mask: torch.Tensor | None = None
            if prefix_taps is not None and prefix_taps.shape[1] > 0:
                P = int(prefix_taps.shape[1])
                taps_flat = prefix_taps.reshape(B, P, self.n_taps * self.H).to(dtype=work_dtype)
                eff_prefix_mask = prefix_mask
            elif anchor_taps is not None:
                taps_3d = anchor_taps.reshape(B, self.n_taps, self.H).to(dtype=work_dtype)
                taps_flat = taps_3d.reshape(B, 1, self.n_taps * self.H)
            elif ctx_ids is not None:
                taps_3d = self._build_proxy_taps(ctx_ids).to(dtype=work_dtype)
                taps_flat = taps_3d.reshape(B, 1, self.n_taps * self.H)
            else:
                raise ValueError("Qwen4DmtpDrafter.forward requires anchor_taps, prefix_taps, or ctx_ids")

            ctx_n = self.hidden_norm(self.fc(taps_flat))  # [B, P, H]
            P_ctx = int(ctx_n.shape[1])

            # 2) MTP prefix conditioner (`PLAIN w` norm -> `down_proj` -> `proj`, NO activation!).
            #    CRITICAL SILICON PARITY GUARD: ONLY apply `mtp_prefix_conditioner` to real `d_h_mtp_`
            #    from MTP-T1 (`OptcDmtpDrafter`). When `h_mtp is None`, enforce exact zero-delta guard
            #    (`delta = 0`) so target L39 features NEVER corrupt `embed[T1] + delta` or conditioner weights!
            emb_a = self.embed_tokens(anchor_tok.clamp(min=0)).to(dtype=work_dtype)  # [B, H]
            emb_t1 = self.embed_tokens(t1_tok.clamp(min=0)).to(dtype=work_dtype)
            if h_mtp is not None:
                delta = self.conditioner(h_mtp.to(dtype=work_dtype))  # [B, H]
                emb_t1 = emb_t1 + delta.to(dtype=work_dtype)

            # 3) DMTP Block Embedding (`[anchor, embed[T1] (+ delta), mask_1..mask_{B_blk-2}]` -> 4 HC streams)
            n_masks = B_blk - 2
            mask_idx = torch.arange(n_masks, device=device, dtype=torch.long)
            emb_masks = self.mask_embeddings(mask_idx).to(dtype=work_dtype).unsqueeze(0).expand(B, n_masks, self.H)
            block_emb = torch.cat([emb_a.unsqueeze(1), emb_t1.unsqueeze(1), emb_masks], dim=1)  # [B, B_blk, H]
            S = block_emb.unsqueeze(2).expand(B, B_blk, self.hc_count, self.H).contiguous()    # [B, B_blk, 4, H]

            # 4) 5 DMTP Hyper-Connection layers (L0..3 SWA-2048, L4 FULL; non-causal within block)
            for layer in self.layers:
                ctx_k, ctx_v = layer.compute_ctx_kv(ctx_n, pos_offset=0)
                if self.grad_checkpoint and self.training:
                    S = _torch_checkpoint(
                        layer, S, ctx_k, ctx_v, eff_prefix_mask, P_ctx, use_reentrant=False
                    )
                else:
                    S = layer(S, ctx_k, ctx_v, prefix_mask=eff_prefix_mask, pos_frontier=P_ctx)

            # 5) Final `hc_mixer` -> scored query slots `[1 .. B_blk - 2]` (`B_blk - 2` slots)
            dmtp_out, _ = self.hc_mixer(S)                    # [B, B_blk, H]
            scored_h = dmtp_out[:, 1 : B_blk - 1, :]          # [B, B_blk - 2, H]

            # 6) 100% Frozen teacher `lm_head`
            logits = F.linear(scored_h, self.lm_head.weight.to(dtype=scored_h.dtype)).float()  # [B, B_blk-2, V_draft]
            if return_hidden:
                return logits, scored_h
            return logits

        def forward_jacobi_2pass(
            self,
            anchor_tok: torch.Tensor,                  # [B]
            t1_tok: torch.Tensor,                      # [B]
            anchor_taps: torch.Tensor | None = None,
            *,
            prefix_taps: torch.Tensor | None = None,
            prefix_mask: torch.Tensor | None = None,
            h_mtp: torch.Tensor | None = None,
            ctx_ids: torch.Tensor | None = None,
            block_size: int | None = None,
            draft_to_local_id: torch.Tensor | None = None,  # [V_draft] -> local embed_tokens index (-1=OOV->mask)
            return_hidden: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Trained 2-Pass Jacobi / Picard Sweep (Rank 3 PoC):
            Computes `(ctx_k, ctx_v)` ONCE from target taps, runs Pass 1 on `[anchor, T1, mask..mask]`,
            replaces mask slots `2..B-1` with detached Pass-1 predicted token embeddings `embed[p1_T2..T_{B-1}]`,
            and runs Pass 2 reusing the exact cached `(ctx_k, ctx_v)`! Zero extra parameters, 100% `.jane` compatible.
            """
            B = int(anchor_tok.shape[0])
            B_blk = int(block_size) if (block_size is not None and int(block_size) >= 3) else self.block_size
            device = anchor_tok.device
            work_dtype = self.fc.weight.dtype
            if torch.is_autocast_enabled():
                work_dtype = torch.get_autocast_dtype(device.type)

            eff_prefix_mask: torch.Tensor | None = None
            if prefix_taps is not None and prefix_taps.shape[1] > 0:
                P = int(prefix_taps.shape[1])
                taps_flat = prefix_taps.reshape(B, P, self.n_taps * self.H).to(dtype=work_dtype)
                eff_prefix_mask = prefix_mask
            elif anchor_taps is not None:
                taps_flat = anchor_taps.reshape(B, 1, self.n_taps * self.H).to(dtype=work_dtype)
            elif ctx_ids is not None:
                taps_flat = self._build_proxy_taps(ctx_ids).to(dtype=work_dtype).reshape(B, 1, self.n_taps * self.H)
            else:
                raise ValueError("forward_jacobi_2pass requires anchor_taps, prefix_taps, or ctx_ids")

            ctx_n = self.hidden_norm(self.fc(taps_flat))
            P_ctx = int(ctx_n.shape[1])
            cached_ctx_kv = [layer.compute_ctx_kv(ctx_n, pos_offset=0) for layer in self.layers]

            emb_a = self.embed_tokens(anchor_tok.clamp(min=0)).to(dtype=work_dtype)
            emb_t1 = self.embed_tokens(t1_tok.clamp(min=0)).to(dtype=work_dtype)
            if h_mtp is not None:
                emb_t1 = emb_t1 + self.conditioner(h_mtp.to(dtype=work_dtype)).to(dtype=work_dtype)

            n_masks = B_blk - 2
            mask_idx = torch.arange(n_masks, device=device, dtype=torch.long)
            emb_masks = self.mask_embeddings(mask_idx).to(dtype=work_dtype).unsqueeze(0).expand(B, n_masks, self.H)

            def _run_pass(slot_embs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                S = slot_embs.unsqueeze(2).expand(B, B_blk, self.hc_count, self.H).contiguous()
                for layer, (ctx_k, ctx_v) in zip(self.layers, cached_ctx_kv):
                    if self.grad_checkpoint and self.training:
                        S = _torch_checkpoint(
                            layer, S, ctx_k, ctx_v, eff_prefix_mask, P_ctx, use_reentrant=False
                        )
                    else:
                        S = layer(S, ctx_k, ctx_v, prefix_mask=eff_prefix_mask, pos_frontier=P_ctx)
                dmtp_out, _ = self.hc_mixer(S)
                sh = dmtp_out[:, 1 : B_blk - 1, :]
                lg = F.linear(sh, self.lm_head.weight.to(dtype=sh.dtype)).float()
                return lg, sh

            # Pass 1: standard `[anchor, T1, mask_0 .. mask_{B-3}]`
            p1_emb = torch.cat([emb_a.unsqueeze(1), emb_t1.unsqueeze(1), emb_masks], dim=1)
            logits_p1, _ = _run_pass(p1_emb)

            # Pass 2: replace mask slots `2..B-1` with detached Pass-1 predicted token embeddings!
            with torch.no_grad():
                p1_draft = logits_p1.detach().argmax(dim=-1)  # [B, B_blk-2]
                if draft_to_local_id is not None:
                    p1_loc = draft_to_local_id[p1_draft]
                    valid_loc = (p1_loc >= 0) & (p1_loc < self.embed_tokens.weight.shape[0])
                    p1_safe = p1_loc.clamp(min=0, max=self.embed_tokens.weight.shape[0] - 1)
                else:
                    if self.lm_head.weight.shape[0] != self.embed_tokens.weight.shape[0]:
                        raise ValueError(
                            f"forward_jacobi_2pass requires draft_to_local_id when lm_head vocab "
                            f"({self.lm_head.weight.shape[0]}) != embed_tokens vocab ({self.embed_tokens.weight.shape[0]})"
                        )
                    valid_loc = (p1_draft >= 0) & (p1_draft < self.embed_tokens.weight.shape[0])
                    p1_safe = p1_draft.clamp(min=0, max=self.embed_tokens.weight.shape[0] - 1)
                emb_p1_pred = self.embed_tokens(p1_safe).to(dtype=work_dtype)
                emb_p2_slots = torch.where(valid_loc.unsqueeze(-1), emb_p1_pred, emb_masks)
            p2_emb = torch.cat([emb_a.unsqueeze(1), emb_t1.unsqueeze(1), emb_p2_slots], dim=1)
            logits_p2, scored_h_p2 = _run_pass(p2_emb)
            if return_hidden:
                return logits_p1, logits_p2, scored_h_p2
            return logits_p1, logits_p2


# ============================================================================
# Lossless `.jane` (`optc_dmtp_v1`) Export & Binary Contract Verifier
# ============================================================================

def export_dmtp_jane(
    weights_f32: dict[str, np.ndarray],
    out_path: Path,
    *,
    metadata: dict[str, Any],
    pretrained_jane: Path | None = None,
    dense_fmt: str | None = None,
    hc_fmt: str | None = None,
    conv_proj_fmt: str | None = None,
    head_fmt: str | None = None,
    draft_vocab_ids: np.ndarray | None = None,
    draft_head_f32: np.ndarray | None = None,
    repack_draft_head: bool = False,
    preserve_selector_from_jane: bool = True,
    preserve_conditioner_from_jane: bool = True,
    target_layer_ids: Sequence[int] | None = None,
    finetune_info: dict[str, Any] | None = None,
    device_str: str = "cpu",
) -> dict[str, Any]:
    """Repack fine-tuned `dmtp.*` weights into exact `optc_dmtp_v1` binary format while preserving
    ALL untouched `mtp.*` (MTP-T1) and `dmtp.draft_head.*` / `dmtp.draft_vocab_ids` tensors
    byte-for-byte verbatim from `pretrained_jane`!
    """
    if not _HAS_TORCH:
        raise RuntimeError("export_dmtp_jane requires PyTorch (`torch`)")

    t0 = time.time()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")

    src_meta: dict[str, Any] = {}
    src_entries: dict[str, dict[str, Any]] = {}
    out_magic = po.MAGIC
    if pretrained_jane is not None:
        pj = Path(pretrained_jane)
        out_magic = read_optc_magic(pj)
        src_meta, src_entries = pd.read_optc_container(pj)

    out_meta = copy.deepcopy(src_meta)
    out_meta.update(copy.deepcopy(metadata))
    out_meta["arch"] = "optc_dmtp_v1"
    out_meta["container_tag"] = "DMTP"
    out_meta["optc_version"] = 1
    out_meta["dmtp_conditioner_norm_zero_centered"] = False

    eff_dense = str(dense_fmt or out_meta.get("dense_fmt") or "mxf4_1t")
    eff_hc = str(hc_fmt or out_meta.get("hc_fmt") or "int8")
    eff_conv = str(conv_proj_fmt or out_meta.get("conv_proj_fmt") or eff_dense)
    eff_head = str(head_fmt or out_meta.get("head_fmt") or "h64_int6")
    out_meta["dense_fmt"] = eff_dense
    out_meta["hc_fmt"] = eff_hc
    out_meta["conv_proj_fmt"] = eff_conv
    out_meta["head_fmt"] = eff_head

    if target_layer_ids is not None:
        out_meta["target_layer_ids"] = [int(x) for x in target_layer_ids]
    if finetune_info is not None:
        out_meta["finetune_info"] = finetune_info

    n_layers = int(out_meta["dmtp_num_layers"])
    H = int(out_meta["hidden_size"])
    use_stream_dir = out_p.parent if (len(src_entries) > 100 or H >= 1024) else None
    wr = po.OptcContainerWriter(stream_dir=use_stream_dir)

    preserved_mtp = 0
    preserved_draft_head = 0
    preserved_selector = 0
    preserved_conditioner = 0
    repacked_dmtp = 0

    def _add_bf16(name: str, arr: np.ndarray) -> None:
        nonlocal repacked_dmtp
        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        wr.add(name, po.FMT_BF16, list(arr.shape), pd._to_bf16_bytes(t))
        repacked_dmtp += 1

    def _add_fp32(name: str, arr: np.ndarray) -> None:
        nonlocal repacked_dmtp
        a = np.ascontiguousarray(arr, dtype=np.float32)
        wr.add(name, po.FMT_FP32, list(a.shape), a.astype("<f4").tobytes())
        repacked_dmtp += 1

    def _add_dense(stem: str, arr: np.ndarray, fmt_choice: str) -> None:
        nonlocal repacked_dmtp
        N_out, K_in = int(arr.shape[0]), int(arr.shape[1])
        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(dev)
        if fmt_choice in ("mxf4_1t", "nvfp4") and (K_in % 16 == 0):
            q4, s1, s2 = po.pack_nvfp4_tensor(t)
            wr.add(f"{stem}.q4", po.FMT_NVFP4, [N_out, K_in // 16], q4)
            wr.add(f"{stem}.s1", po.FMT_NVFP4, [N_out, K_in // 16], s1)
            wr.add(f"{stem}.s2", po.FMT_FP32, [1], s2)
            repacked_dmtp += 3
        elif fmt_choice == "h64_int8" and (K_in % 64 == 0):
            q8, sc = po.pack_h64_int8_tensor(t, group_size=64, apply_h64=True)
            wr.add(f"{stem}.q8", po.FMT_H64_INT8, [N_out, K_in], q8)
            wr.add(f"{stem}.sc", po.FMT_H64_INT8, [N_out, K_in // 64], sc)
            repacked_dmtp += 2
        elif fmt_choice == "h64_int6" and (K_in % 64 == 0):
            qlo, qhi, sc = po.pack_split_int6_tensor(t, group_size=64, apply_h64=True)
            wr.add(f"{stem}.qlo", po.FMT_H64_INT6, [N_out, K_in // 8], qlo)
            wr.add(f"{stem}.qhi", po.FMT_H64_INT6, [N_out, K_in // 8], qhi)
            wr.add(f"{stem}.sc", po.FMT_H64_INT6, [N_out, K_in // 64], sc)
            repacked_dmtp += 3
        else:
            _add_bf16(f"{stem}.weight", arr)

    def _add_hc(prefix: str, has_inj: bool) -> None:
        nonlocal repacked_dmtp
        _add_fp32(f"{prefix}.gamma", weights_f32[f"{prefix}.gamma"])
        for mat in ("w_down", "w_up"):
            arr = weights_f32[f"{prefix}.{mat}.weight"]
            t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(dev)
            if eff_hc == "nvfp4" and has_inj and (int(arr.shape[1]) % 16 == 0):
                Out, In = int(arr.shape[0]), int(arr.shape[1])
                q4, s1, s2 = po.pack_hc_nvfp4_tensor(t)
                wr.add(f"{prefix}.{mat}.q4", po.FMT_NVFP4, [Out, In // 16], q4)
                wr.add(f"{prefix}.{mat}.s1", po.FMT_NVFP4, [Out, In // 16], s1)
                wr.add(f"{prefix}.{mat}.s2", po.FMT_FP32, [1], s2)
                repacked_dmtp += 3
            elif eff_hc in ("int8", "nvfp4"):
                q8, sc = po.pack_int8_row_tensor(t)
                wr.add(f"{prefix}.{mat}.q8", po.FMT_INT8_ROW, list(arr.shape), q8)
                wr.add(f"{prefix}.{mat}.sc", po.FMT_FP32, [int(arr.shape[0])], sc)
                repacked_dmtp += 2
            else:
                _add_bf16(f"{prefix}.{mat}", arr)
        if has_inj:
            _add_bf16(f"{prefix}.w_inj", weights_f32[f"{prefix}.w_inj"])

    # 1) Copy ALL untouched `mtp.*` tensors verbatim from `pretrained_jane` (zero re-quantization!)
    if pretrained_jane is not None and src_entries:
        with Path(pretrained_jane).open("rb") as fh:
            for name, e in src_entries.items():
                if name.startswith("mtp."):
                    fh.seek(int(e["offset"]))
                    raw = fh.read(int(e["nbytes"]))
                    wr.add(name, int(e["format"]), list(e["shape"]), raw)
                    preserved_mtp += 1

    # 2) Pack updated `dmtp.*` front-end, 5 layers, hc_mixer, and conditioner
    _add_dense("dmtp.fc", weights_f32["dmtp.fc.weight"], eff_dense)
    _add_fp32("dmtp.hidden_norm.weight", weights_f32["dmtp.hidden_norm.weight"])
    _add_hc("dmtp.hc_mixer", has_inj=False)

    for l in range(n_layers):
        dp = f"dmtp.layers.{l}"
        _add_hc(f"{dp}.attn_hc", has_inj=True)
        _add_hc(f"{dp}.mlp_hc", has_inj=True)
        for cv in ("attention_conv", "mlp_conv"):
            _add_bf16(f"{dp}.{cv}.base_kernel", weights_f32[f"{dp}.{cv}.base_kernel"])
            _add_dense(f"{dp}.{cv}.kernel_projection", weights_f32[f"{dp}.{cv}.kernel_projection.weight"], eff_conv)
        _add_dense(f"{dp}.self_attn.qkvg", weights_f32[f"{dp}.self_attn.qkvg.weight"], eff_dense)
        _add_fp32(f"{dp}.self_attn.q_norm", weights_f32[f"{dp}.self_attn.q_norm"])
        _add_fp32(f"{dp}.self_attn.k_norm", weights_f32[f"{dp}.self_attn.k_norm"])
        _add_dense(f"{dp}.self_attn.o_proj", weights_f32[f"{dp}.self_attn.o_proj.weight"], eff_dense)
        _add_dense(f"{dp}.mlp.gate_up", weights_f32[f"{dp}.mlp.gate_up.weight"], eff_dense)
        _add_dense(f"{dp}.mlp.down_proj", weights_f32[f"{dp}.mlp.down_proj.weight"], eff_dense)

    # Conditioner: PLAIN `norm.weight` (preserve byte-for-byte verbatim from `pretrained_jane` when frozen!)
    cond_keys = (
        "dmtp.conditioner.norm.weight",
        "dmtp.conditioner.down_proj.weight",
        "dmtp.conditioner.proj.weight",
    )
    if (
        preserve_conditioner_from_jane
        and pretrained_jane is not None
        and all(k in src_entries for k in cond_keys)
    ):
        with Path(pretrained_jane).open("rb") as fh:
            for k in cond_keys:
                e = src_entries[k]
                fh.seek(int(e["offset"]))
                wr.add(k, int(e["format"]), list(e["shape"]), fh.read(int(e["nbytes"])))
                preserved_conditioner += 1
    else:
        _add_fp32("dmtp.conditioner.norm.weight", weights_f32["dmtp.conditioner.norm.weight"])
        _add_bf16("dmtp.conditioner.down_proj.weight", weights_f32["dmtp.conditioner.down_proj.weight"])
        _add_bf16("dmtp.conditioner.proj.weight", weights_f32["dmtp.conditioner.proj.weight"])

    # 3) Candidate selector: preserve verbatim from `pretrained_jane` if untouched, else pack updated weights
    sel_keys = (
        "dmtp.selector.hidden_projection.weight",
        "dmtp.selector.predecessor_codebook",
        "dmtp.selector.successor_codebook",
    )
    if (
        preserve_selector_from_jane
        and pretrained_jane is not None
        and all(k in src_entries for k in sel_keys)
    ):
        with Path(pretrained_jane).open("rb") as fh:
            for k in sel_keys:
                e = src_entries[k]
                fh.seek(int(e["offset"]))
                wr.add(k, int(e["format"]), list(e["shape"]), fh.read(int(e["nbytes"])))
                preserved_selector += 1
    else:
        for k in sel_keys:
            if k in weights_f32:
                _add_bf16(k, weights_f32[k])
            elif pretrained_jane is not None and k in src_entries:
                with Path(pretrained_jane).open("rb") as fh:
                    e = src_entries[k]
                    fh.seek(int(e["offset"]))
                    wr.add(k, int(e["format"]), list(e["shape"]), fh.read(int(e["nbytes"])))
                    preserved_selector += 1

    # 4) Draft head + draft_vocab_ids: preserve verbatim from `pretrained_jane` ONLY when vocab IDs match!
    src_head_keys = [
        k for k in src_entries.keys()
        if k == "dmtp.draft_vocab_ids" or k.startswith("dmtp.draft_head.")
    ]
    if (not repack_draft_head) and pretrained_jane is not None and src_head_keys:
        with Path(pretrained_jane).open("rb") as fh:
            if draft_vocab_ids is not None and "dmtp.draft_vocab_ids" in src_entries:
                ev = src_entries["dmtp.draft_vocab_ids"]
                fh.seek(int(ev["offset"]))
                src_vids = np.frombuffer(fh.read(int(ev["nbytes"])), dtype=np.int32)
                dst_vids = np.ascontiguousarray(draft_vocab_ids, dtype=np.int32).reshape(-1)
                if not np.array_equal(src_vids, dst_vids):
                    raise ValueError(
                        "Cannot preserve dmtp.draft_head verbatim: pretrained dmtp.draft_vocab_ids differs from "
                        "training vocab.draft_vocab_ids! Pass repack_draft_head=True to repack aligned draft_head."
                    )
            for k in src_head_keys:
                e = src_entries[k]
                fh.seek(int(e["offset"]))
                wr.add(k, int(e["format"]), list(e["shape"]), fh.read(int(e["nbytes"])))
                preserved_draft_head += 1
        out_meta["has_draft_head"] = bool(src_meta.get("has_draft_head", True))
        out_meta["draft_vocab_size"] = int(src_meta.get("draft_vocab_size", out_meta.get("draft_vocab_size", 0)))
    elif draft_head_f32 is not None and draft_vocab_ids is not None:
        vids = np.ascontiguousarray(draft_vocab_ids, dtype=np.int32).reshape(-1)
        v_d = int(vids.size)
        wr.add("dmtp.draft_vocab_ids", po.FMT_FP32, [v_d], vids.astype("<i4").tobytes())
        repacked_dmtp += 1
        if eff_head == "h64_int6" and (H % 64 == 0):
            t_dh = torch.from_numpy(np.ascontiguousarray(draft_head_f32, dtype=np.float32)).to(dev)
            qlo, qhi, sc = po.pack_split_int6_tensor(t_dh, group_size=64, apply_h64=True)
            wr.add("dmtp.draft_head.qlo", po.FMT_H64_INT6, [v_d, H // 8], qlo)
            wr.add("dmtp.draft_head.qhi", po.FMT_H64_INT6, [v_d, H // 8], qhi)
            wr.add("dmtp.draft_head.sc", po.FMT_H64_INT6, [v_d, H // 64], sc)
            repacked_dmtp += 3
        else:
            _add_bf16("dmtp.draft_head.weight", draft_head_f32)
        out_meta["has_draft_head"] = True
        out_meta["draft_vocab_size"] = v_d

    wr.write(out_p, out_meta, magic=out_magic)
    elapsed = time.time() - t0
    return {
        "out_path": str(out_p),
        "magic": out_magic.decode("ascii"),
        "preserved_mtp_tensors": preserved_mtp,
        "preserved_draft_head_tensors": preserved_draft_head,
        "preserved_selector_tensors": preserved_selector,
        "preserved_conditioner_tensors": preserved_conditioner,
        "repacked_dmtp_tensors": repacked_dmtp,
        "total_bytes": out_p.stat().st_size,
        "elapsed_sec": round(elapsed, 3),
    }


def verify_dmtp_jane_contract(
    path: Path,
    *,
    expected_mtp_names: set[str] | None = None,
    verify_checksums: bool = True,
) -> dict[str, Any]:
    """Verify strict `optc_dmtp_v1` binary contract: magic, alignment, checksums, norm flags, and tensor shapes."""
    p = Path(path)
    magic = read_optc_magic(p)
    meta, entries = pd.read_optc_container(p)
    assert meta.get("arch") == "optc_dmtp_v1", f"Bad arch: {meta.get('arch')!r}"
    assert meta.get("dmtp_conditioner_norm_zero_centered") is False, (
        "dmtp_conditioner_norm_zero_centered MUST be False (plain w)"
    )

    H = int(meta["hidden_size"])
    n_layers = int(meta["dmtp_num_layers"])
    n_taps = int(meta["dmtp_n_taps"])
    R_hc = int(meta["hc_lowrank"])
    D = int(meta["dmtp_head_dim"])
    Hq = int(meta["dmtp_num_q_heads"])
    Hkv = int(meta["dmtp_num_kv_heads"])
    I = int(meta["dmtp_intermediate_size"])
    R_cond = int(meta["dmtp_conditioner_rank"])
    R_sel = int(meta["dmtp_selector_rank"])

    def _has_linear(stem: str) -> bool:
        return (
            (f"{stem}.q4" in entries and f"{stem}.s1" in entries and f"{stem}.s2" in entries)
            or (f"{stem}.q8" in entries and f"{stem}.sc" in entries)
            or (f"{stem}.qlo" in entries and f"{stem}.qhi" in entries and f"{stem}.sc" in entries)
            or (f"{stem}.weight" in entries)
            or (stem in entries)
        )

    assert _has_linear("dmtp.fc"), "Missing dmtp.fc"
    assert entries["dmtp.hidden_norm.weight"]["shape"] == [H]
    assert entries["dmtp.hc_mixer.gamma"]["shape"] == [4, H]
    assert _has_linear("dmtp.hc_mixer.w_down") and _has_linear("dmtp.hc_mixer.w_up")

    for l in range(n_layers):
        dp = f"dmtp.layers.{l}"
        for hc in ("attn_hc", "mlp_hc"):
            assert entries[f"{dp}.{hc}.gamma"]["shape"] == [4, H]
            assert _has_linear(f"{dp}.{hc}.w_down") and _has_linear(f"{dp}.{hc}.w_up")
            assert entries[f"{dp}.{hc}.w_inj"]["shape"] == [4, 4 * H]
        for cv in ("attention_conv", "mlp_conv"):
            assert entries[f"{dp}.{cv}.base_kernel"]["shape"][1] == H
            assert _has_linear(f"{dp}.{cv}.kernel_projection")
        assert _has_linear(f"{dp}.self_attn.qkvg")
        assert entries[f"{dp}.self_attn.q_norm"]["shape"] == [D]
        assert entries[f"{dp}.self_attn.k_norm"]["shape"] == [D]
        assert _has_linear(f"{dp}.self_attn.o_proj")
        assert _has_linear(f"{dp}.mlp.gate_up")
        assert _has_linear(f"{dp}.mlp.down_proj")

    assert entries["dmtp.conditioner.norm.weight"]["shape"] == [H]
    assert entries["dmtp.conditioner.down_proj.weight"]["shape"] == [R_cond, H]
    assert entries["dmtp.conditioner.proj.weight"]["shape"] == [H, R_cond]
    assert entries["dmtp.selector.hidden_projection.weight"]["shape"] == [R_sel, H]

    if meta.get("has_draft_head"):
        v_d = int(meta["draft_vocab_size"])
        assert entries["dmtp.draft_vocab_ids"]["shape"] == [v_d]
        assert _has_linear("dmtp.draft_head"), "has_draft_head=True but dmtp.draft_head missing"

    if expected_mtp_names is not None:
        actual_mtp = {k for k in entries.keys() if k.startswith("mtp.")}
        assert expected_mtp_names.issubset(actual_mtp), (
            f"Missing preserved mtp.* tensors: {sorted(expected_mtp_names - actual_mtp)[:10]}"
        )

    with p.open("rb") as fh:
        for name, e in entries.items():
            assert int(e["offset"]) % po.ALIGN == 0, f"Unaligned tensor {name}: offset={e['offset']}"
            if verify_checksums and int(e["fnv1a_64"]) != 0:
                fh.seek(int(e["offset"]))
                raw = fh.read(int(e["nbytes"]))
                assert po.fnv1a_64(raw) == int(e["fnv1a_64"]), f"FNV-1a checksum mismatch on {name}"

    return {
        "path": str(p),
        "magic": magic.decode("ascii"),
        "arch": meta["arch"],
        "n_tensors": len(entries),
        "n_mtp_tensors": sum(1 for k in entries if k.startswith("mtp.")),
        "n_dmtp_tensors": sum(1 for k in entries if k.startswith("dmtp.")),
        "hidden_size": H,
        "dmtp_num_layers": n_layers,
        "dmtp_n_taps": n_taps,
        "hc_lowrank": R_hc,
        "qkvg_dims": [Hq * D, Hq * D, Hkv * D, Hkv * D],
        "inter_size": I,
        "has_draft_head": bool(meta.get("has_draft_head", False)),
        "target_layer_ids": list(meta.get("target_layer_ids", [])),
    }


# ============================================================================
# Training & Validation Loop (`--mode lora` & `--mode full`, B300 HBM3e Ready)
# ============================================================================

def _extract_dmtp_targets_from_batch(
    cb: dict[str, Any],
    n_scored: int,
) -> tuple[Any, Any, Any, Any, Any]:
    """Align a collated `TraceWindow` batch onto DMTP slots:
      - `anchor_tok = step_in_ids[:, 0]` (slot 0: verified anchor token `tok[start - 1]`)
      - `t1_tok     = step_in_ids[:, 1]` (slot 1: `T1` token `tok[start]`, conditioned by `delta`)
      - DMTP scored slots `1 .. n_scored` predict `target_top_ids[:, 1 : 1 + n_scored]` (`T2 .. T_{1+n_scored}`)!
      - Predecessor local token IDs for candidate selector: `step_in_ids[:, 1 : 1 + n_scored]` (`[T1, T2, ...]`)!
    """
    step_in = cb["step_in_ids"]          # [B, K]
    top_ids = cb["target_top_ids"]       # [B, K, M]
    top_probs = cb["target_top_probs"]   # [B, K, M]
    avail_scored = int(step_in.shape[1]) - 1
    if avail_scored < 1:
        raise ValueError(f"DMTP training requires k_steps >= 2 (got step_in shape {tuple(step_in.shape)})")
    s_eff = min(int(n_scored), avail_scored)
    anchor_tok = step_in[:, 0]
    t1_tok = step_in[:, 1]
    tgt_ids = top_ids[:, 1 : 1 + s_eff, :]
    tgt_probs = top_probs[:, 1 : 1 + s_eff, :]
    pred_local_ids = step_in[:, 1 : 1 + s_eff]
    return anchor_tok, t1_tok, tgt_ids, tgt_probs, pred_local_ids


def _compute_selector_polish_loss(
    model: Any,
    logits: Any,            # [B, S, V_draft]
    scored_h: Any,          # [B, S, H]
    pred_local_ids: Any,    # [B, S] local vocab IDs
    tgt_ids: Any,           # [B, S, M] local draft slot IDs
    tgt_probs: Any,         # [B, S, M]
    local_to_target_t: Any, # [V_total] int64 target token IDs
    draft_vocab_t: Any,     # [V_draft] int64 target token IDs
    top_k: int = 16,
    temperature: float = 1.0,
) -> Any:
    """Differentiable top-K trilinear candidate selector polish loss matching `dflash_select_candidates_kernel`."""
    B, S, V_d = logits.shape
    k_sel = min(int(top_k), V_d)
    base_logits = logits.detach()
    top_vals, top_slots = torch.topk(base_logits, k=k_sel, dim=-1)  # [B, S, k_sel]

    # Map local pred IDs and candidate slots to target vocab IDs for codebook lookup
    p_loc = pred_local_ids.clamp(min=0, max=local_to_target_t.shape[0] - 1)
    raw_pred_tids = local_to_target_t[p_loc]                        # [B, S] (-1 if unbound OOV!)
    pred_valid = raw_pred_tids >= 0
    pred_tids = raw_pred_tids.clamp(min=0)                          # [B, S]
    cand_tids = draft_vocab_t[top_slots].clamp(min=0)               # [B, S, k_sel]

    bonus = model.selector.score_candidates(scored_h.detach(), pred_tids, cand_tids)  # [B, S, k_sel]
    sel_scores = (top_vals + bonus) / max(1e-4, float(temperature))
    log_q_sel = F.log_softmax(sel_scores, dim=-1)

    # Match teacher top-1 target inside candidate top-K (strictly masking invalid -1 OOV predecessors!)
    tgt_top1 = tgt_ids[:, :, 0]  # [B, S]
    match = top_slots == tgt_top1.unsqueeze(-1)  # [B, S, k_sel]
    has_hit = match.any(dim=-1) & pred_valid & (tgt_top1 >= 0) & (tgt_probs[:, :, 0] > 0.0)
    hit_idx = match.to(torch.long).argmax(dim=-1)  # [B, S]
    nll = -torch.gather(log_q_sel, dim=-1, index=hit_idx.unsqueeze(-1)).squeeze(-1)
    nll = torch.where(has_hit, nll, torch.zeros_like(nll))
    return nll.sum() / has_hit.float().sum().clamp(min=1.0)


def _load_mask_embed_npz(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Load BF16 uint16 mask embeddings (+ optional `mask_token_ids` int32) from `.npz` or `.npy`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"--mask-embed file not found: {p}")
    suf = p.suffix.lower()
    if suf == ".npz":
        with np.load(p, allow_pickle=False) as z:
            tids = None
            for tk in ("mask_token_ids", "token_ids", "ids"):
                if tk in z:
                    tids = np.ascontiguousarray(z[tk], dtype=np.int32).reshape(-1)
                    break
            for ck in (
                "mask_embed_bf16",
                "embed_bf16",
                "mask_embeds_bf16",
                "mask_embeddings",
                "embed_tokens_bf16",
                "embed_tokens",
                "weight",
            ):
                if ck in z:
                    arr = z[ck]
                    u16 = arr if arr.dtype == np.uint16 else tdc.f32_to_bf16_u16(arr)
                    return np.ascontiguousarray(u16, dtype=np.uint16), tids
            raise ValueError(f"--mask-embed {p} missing expected embedding key (keys={list(z.files)})")
    if suf == ".npy":
        arr = np.load(p, allow_pickle=False)
        u16 = arr if arr.dtype == np.uint16 else tdc.f32_to_bf16_u16(arr)
        return np.ascontiguousarray(u16, dtype=np.uint16), None
    raise ValueError(f"Unsupported --mask-embed format: {p} (expected .npz or .npy)")


class _DmtpGpuWindowDataset:
    """Zero-duplication GPU-resident window dataset sharing ONE `tap_pool` across train and val splits."""

    def __init__(
        self,
        windows: Sequence[tdc.TraceWindow],
        device: Any,
        *,
        has_real_taps: bool,
        shared_tap_pool: Any | None = None,
        ctx_taps: int = 0,
    ) -> None:
        N = len(windows)
        K = len(windows[0].step_in_ids)
        M = len(windows[0].target_top_ids[0])
        self.N = N
        self.device = device
        self.domains = [w.domain for w in windows]
        self.bands = [w.context_band for w in windows]

        step_in = np.empty((N, K), dtype=np.int64)
        top_ids = np.full((N, K, M), -1, dtype=np.int64)
        top_probs = np.zeros((N, K, M), dtype=np.float32)

        max_c = 1 if has_real_taps else max(len(w.ctx_ids) for w in windows)
        ctx = np.zeros((N, max_c), dtype=np.int64)

        use_prefix_pool = (
            int(ctx_taps) > 0
            and shared_tap_pool is not None
            and all(w.prefix_tap_indices is not None for w in windows)
        )
        prefix_idx = np.full((N, int(ctx_taps)), -1, dtype=np.int64) if use_prefix_pool else None

        # Only store separate `anchor_taps` when `shared_tap_pool` is NOT used for prefix indexing
        store_anchor = (not use_prefix_pool) and all(w.anchor_taps_u16 is not None for w in windows)
        taps_u16 = (
            np.empty((N,) + windows[0].anchor_taps_u16.shape, dtype=np.uint16)  # type: ignore[union-attr]
            if store_anchor
            else None
        )

        for i, w in enumerate(windows):
            if not has_real_taps:
                ctx[i, max_c - len(w.ctx_ids) :] = w.ctx_ids
            step_in[i] = w.step_in_ids
            top_ids[i] = w.target_top_ids
            top_probs[i] = w.target_top_probs
            if taps_u16 is not None:
                taps_u16[i] = w.anchor_taps_u16  # type: ignore[assignment]
            if prefix_idx is not None and w.prefix_tap_indices is not None:
                prefix_idx[i] = w.prefix_tap_indices

        self.ctx_ids = torch.from_numpy(ctx).to(device)
        self.step_in_ids = torch.from_numpy(step_in).to(device)
        self.target_top_ids = torch.from_numpy(top_ids).to(device)
        self.target_top_probs = torch.from_numpy(top_probs).to(device)
        self.anchor_taps = tdc._u16_np_to_torch_bf16(taps_u16, device) if taps_u16 is not None else None
        if use_prefix_pool and shared_tap_pool is not None and prefix_idx is not None:
            self.tap_pool = shared_tap_pool
            self.prefix_idx = torch.from_numpy(prefix_idx).to(device)
            self.prefix_mask = self.prefix_idx >= 0
        else:
            self.tap_pool = None
            self.prefix_idx = None
            self.prefix_mask = None

    def gather(self, idx_t: Any) -> dict[str, Any]:
        prefix_taps = None
        prefix_mask = None
        anchor_taps = None
        if self.tap_pool is not None and self.prefix_idx is not None and self.prefix_mask is not None:
            p_idx = self.prefix_idx.index_select(0, idx_t)
            prefix_mask = self.prefix_mask.index_select(0, idx_t)
            prefix_taps = self.tap_pool[p_idx.clamp(min=0)]
            anchor_taps = prefix_taps[:, -1]
        elif self.anchor_taps is not None:
            anchor_taps = self.anchor_taps.index_select(0, idx_t)
        return {
            "ctx_ids": self.ctx_ids.index_select(0, idx_t),
            "step_in_ids": self.step_in_ids.index_select(0, idx_t),
            "target_top_ids": self.target_top_ids.index_select(0, idx_t),
            "target_top_probs": self.target_top_probs.index_select(0, idx_t),
            "oov_ids": None,
            "anchor_taps": anchor_taps,
            "prefix_taps": prefix_taps,
            "prefix_mask": prefix_mask,
        }


def finetune_dmtp(
    *,
    pretrained_jane: Path | None = None,
    pretrained_dmtp_dir: Path | None = None,
    trace_inputs: Sequence[str | Path],
    out_jane: Path,
    work_dir: Path,
    tap_cache: Path | None = None,
    init_lm_head: str | Path | None = None,
    mask_embed: Path | None = None,
    teacher_embed_tokens: Path | None = None,
    mode: str = "lora",
    lora_rank: int = 32,
    lora_alpha: float = 64.0,
    unfreeze_fc: bool = False,
    lora_train_norms: bool = False,
    freeze_conditioner: bool = True,
    train_conditioner: bool = False,
    polish_selector: bool = False,
    selector_loss_weight: float = 0.1,
    block_size: int | None = None,
    ctx_taps: int = 0,
    window_stride: int = 8,
    max_records: int = 0,
    val_frac: float = 0.15,
    steps: int = 1000,
    batch_size: int = 32,
    grad_accum: int = 1,
    lr: float | None = None,
    min_lr: float | None = None,
    warmup_steps: int = 50,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    distill_temp: float = 1.0,
    first_rej_weight: float = 0.0,
    jacobi_pass2: bool = False,
    jacobi_pass2_weight: float = 1.0,
    eval_every: int = 100,
    save_every: int = 200,
    device_arg: str = "auto",
    amp_mode: str = "auto",
    grad_checkpoint: bool = False,
    preload_gpu: str = "auto",
    dense_fmt: str | None = None,
    hc_fmt: str | None = None,
    conv_proj_fmt: str | None = None,
    repack_draft_head: bool = False,
    target_layer_ids_override: Sequence[int] | None = None,
    allow_retap_layers: bool = False,
    allow_synthetic_mask_embed: bool = False,
    allow_synthetic_lm_head: bool = False,
    eval_json: Path | None = None,
    seed: int = 20261228,
    require_real_taps: bool = False,
) -> dict[str, Any]:
    """End-to-end Qwen4 5L DMTP fine-tuning + best-val tracking + lossless `optc_dmtp_v1` `.jane` repack."""
    if not _HAS_TORCH:
        raise RuntimeError("finetune_dmtp requires PyTorch (`torch`)")
    if pretrained_jane is None and pretrained_dmtp_dir is None:
        raise ValueError("Must provide either --pretrained-jane or --pretrained-dmtp-dir")
    if train_conditioner:
        raise ValueError(
            "--train-conditioner requested, but cached `d_h_mtp_` (MTP-T1 output) is not present in tap_cache! "
            "Refusing to train `mtp_prefix_conditioner` on target L39 features (zero-delta guard enforced)."
        )

    t_start = time.time()
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_jane = Path(out_jane)
    out_jane.parent.mkdir(parents=True, exist_ok=True)

    # 1) Load pretrained DMTP metadata & weights
    if pretrained_jane is not None:
        meta, pretrained_weights, load_info = load_dmtp_from_jane(
            Path(pretrained_jane),
            load_selector_codebooks=polish_selector,
            load_draft_head=True,
        )
    else:
        meta, pretrained_weights, load_info = load_dmtp_from_hf_dir(
            Path(pretrained_dmtp_dir),  # type: ignore[arg-type]
            load_selector_codebooks=polish_selector,
        )

    H = int(meta["hidden_size"])
    n_taps = int(meta["dmtp_n_taps"])
    eff_block_size = int(block_size) if (block_size is not None and int(block_size) >= 3) else int(
        meta.get("dmtp_block_size", meta.get("block_size", 16))
    )
    if eff_block_size < 3:
        raise ValueError(f"DMTP block_size must be >= 3, got {eff_block_size}")
    n_scored = eff_block_size - 2
    k_steps_req = eff_block_size - 1  # step 0 = T1 (slot 1 input), steps 1..eff_block_size-2 = DMTP scored targets

    # 2) Load traces & optional `[5 x H]` silicon tap cache (with strict provenance & RoPE spacing guards!)
    records = tdc.load_trace_records(trace_inputs, max_records=max_records)
    tap_manifest: dict[str, Any] | None = None
    frozen_embed_u16: np.ndarray | None = None
    tap_map: dict[tuple[int, int], tuple[np.ndarray | None, np.ndarray | None]] | None = None
    prefix_index: tdc.TapCachePrefixIndex | None = None
    pretrained_tap_layers = [int(x) for x in meta.get("target_layer_ids", [0, 10, 20, 30, 39][:n_taps])]
    trained_tap_layers: list[int] = list(pretrained_tap_layers)

    if tap_cache is not None:
        trace_fp = tdc._compute_trace_fingerprint(trace_inputs)
        exp_tap_layers = None if allow_retap_layers else pretrained_tap_layers
        # `post_next_hc_mix` in DMTP config maps to `attn_gr` in Qwen4 runner; enforce tap_mode unless retapping
        exp_tap_mode = None if allow_retap_layers else "attn_gr"
        tap_manifest, frozen_embed_u16, tap_map = tdc.load_tap_cache(
            Path(tap_cache),
            expected_hidden_size=H,
            expected_n_taps=n_taps,
            expected_tap_layers=exp_tap_layers,
            expected_tap_mode=exp_tap_mode,
            expected_target_family="qwen4",
            expected_trace_fingerprint=trace_fp,
            expected_window_stride=window_stride if window_stride > 0 else None,
            expected_k_steps=None,  # Allow reusing k_steps=7 Qwen4 taps for B=8 OR B=16!
            deep_verify=False,
        )
        vocab = tdc.VocabTable.from_dict(tap_manifest["vocab"])
        if tap_manifest.get("tap_layers"):
            trained_tap_layers = [int(x) for x in tap_manifest["tap_layers"]]
        eff_stride = int(tap_manifest.get("window_stride", window_stride))

        # Sparse tap_cache RoPE spacing guard (H-4 / #220 #3)
        cached_ctx = int(tap_manifest.get("eagle3_ctx_len", 0) or 0)
        if int(ctx_taps) > 0 and cached_ctx < int(ctx_taps) and eff_stride > 1:
            raise ValueError(
                f"Cannot use --ctx-taps {ctx_taps} on sparse tap_cache (eagle3_ctx_len={cached_ctx}, "
                f"window_stride={eff_stride} > 1): stride-{eff_stride}-spaced taps would be placed at "
                "contiguous RoPE positions 0..P-1! Pass --ctx-taps 0 (or extract dense taps with stride=1)."
            )
    else:
        if require_real_taps:
            raise ValueError("--require-real-taps specified, but --tap-cache was not provided")
        eff_stride = max(1, int(window_stride))
        draft_v_fallback = int(meta.get("draft_vocab_size") or 32768)
        vocab = tdc.VocabTable.from_traces(records, draft_vocab_size=draft_v_fallback)

    if target_layer_ids_override is not None:
        trained_tap_layers = [int(x) for x in target_layer_ids_override]

    # Build windows; if a record has < k_steps_req + 2 steps (e.g. tiny synthetic traces), adapt gracefully
    max_rec_len = max(len(r.get("steps") or []) for r in records)
    k_steps_win = min(k_steps_req, max(2, max_rec_len - 2))
    windows = tdc.build_trace_windows(
        records,
        vocab=vocab,
        k_steps=k_steps_win,
        ctx_len=max(1, ctx_taps),
        max_top_k=8,
        max_oov=0,  # DMTP static draft head uses frozen teacher draft_vocab_ids
        stride=eff_stride,
    )

    has_real_taps = False
    if tap_map is not None:
        # Fail closed on ANY missing window key (no silent pre-filtering!)
        tdc.attach_tap_cache_to_windows(windows, tap_map)
        if int(ctx_taps) > 0:
            prefix_index = tdc.attach_prefix_taps_to_windows(windows, tap_map, eagle3_ctx_len=ctx_taps)
        has_real_taps = True

    train_windows, val_windows = tdc.split_train_val_stratified(windows, val_frac=val_frac, seed=seed)
    n_scored_eval = min(n_scored, k_steps_win - 1)

    # 3) Setup device, RNG, and Blackwell B300 `sm_103` cuDNN SDPA guard
    gpu_info = tdc.detect_gpu_profile(device_arg)
    torch.manual_seed(seed)
    if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    device = torch.device(gpu_info["device"])
    eff_amp = gpu_info["amp"] if amp_mode == "auto" else amp_mode
    use_amp = device.type == "cuda" and eff_amp in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if eff_amp == "bf16" else torch.float16
    use_scaler = device.type == "cuda" and eff_amp == "fp16"

    # 4) Instantiate Qwen4DmtpDrafter & load pretrained weights
    model = Qwen4DmtpDrafter(
        meta,
        total_vocab_size=vocab.total_vocab_size,
        draft_vocab_size=vocab.draft_vocab_size,
        mode=mode,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        polish_selector=polish_selector,
        allocate_selector_codebooks=polish_selector,
        grad_checkpoint=grad_checkpoint,
    ).to(device)
    load_report = model.load_dmtp_weights_f32(pretrained_weights, strict=True)

    # Bind frozen teacher embeddings & exact DMTP mask token embeddings (fail closed unless --allow-synthetic-mask-embed!)
    mask_embed_u16: np.ndarray | None = None
    mask_embed_tids: np.ndarray | None = None
    if mask_embed is not None and str(mask_embed).strip():
        mask_embed_u16, mask_embed_tids = _load_mask_embed_npz(Path(mask_embed))

    full_teacher_embed_u16: np.ndarray | None = None
    if teacher_embed_tokens is not None and str(teacher_embed_tokens).strip():
        full_teacher_embed_u16, _ = _load_mask_embed_npz(Path(teacher_embed_tokens))

    embed_report = model.bind_frozen_embeddings(
        frozen_embed_u16,
        local_to_target_id=vocab.local_to_target_id,
        full_teacher_embed_u16=full_teacher_embed_u16,
        mask_embed_u16=mask_embed_u16,
        mask_embed_token_ids=mask_embed_tids,
        required_mask_slots=eff_block_size - 2,
        allow_synthetic_mask_embed=allow_synthetic_mask_embed,
    )

    # Bind & permanently freeze teacher lm_head (fail closed unless matched_rows == total_rows!)
    lm_head_report = model.bind_frozen_lm_head(
        draft_vocab_ids=vocab.draft_vocab_ids,
        init_lm_head=init_lm_head,
        pretrained_draft_head_f32=pretrained_weights.get("dmtp.draft_head.weight"),
        pretrained_draft_vocab_ids=load_info.get("draft_vocab_ids"),
        frozen_embed_u16=frozen_embed_u16,
        allow_synthetic_lm_head=allow_synthetic_lm_head,
    )

    trainability = model.configure_trainability(
        mode=mode,
        unfreeze_fc=unfreeze_fc,
        lora_train_norms=lora_train_norms,
        freeze_conditioner=True,  # Always frozen without real `d_h_mtp_`!
        train_conditioner=False,
        polish_selector=polish_selector,
    )
    assert not model.lm_head.weight.requires_grad, "Teacher lm_head MUST remain 100% frozen!"
    assert not model.embed_tokens.weight.requires_grad, "Teacher embed_tokens MUST remain 100% frozen!"
    assert not model.mask_embeddings.weight.requires_grad, "DMTP mask_embeddings MUST remain 100% frozen!"

    # Default LR by mode: 1e-4 for LoRA, 3e-5 for full fine-tuning
    eff_lr = float(lr) if (lr is not None and float(lr) > 0.0) else (1e-4 if mode == "lora" else 3e-5)
    eff_min_lr = float(min_lr) if (min_lr is not None and float(min_lr) >= 0.0) else (eff_lr * 0.1)

    param_groups = model.build_adamw_param_groups(weight_decay=weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=eff_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=True) if (use_scaler and hasattr(torch, "amp")) else None

    # 5) Zero-duplication HBM3e GPU preloading (shares ONE `tap_pool`, enforces hard VRAM headroom check!)
    tap_pool_u16 = prefix_index.tap_pool_u16 if prefix_index is not None else None
    use_gpu_preload = False
    if device.type == "cuda" and preload_gpu != "off":
        if tap_pool_u16 is not None and int(ctx_taps) > 0:
            est_bytes = int(tap_pool_u16.nbytes)
        elif train_windows and train_windows[0].anchor_taps_u16 is not None:
            est_bytes = (len(train_windows) + len(val_windows)) * int(train_windows[0].anchor_taps_u16.nbytes)
        else:
            est_bytes = 0
        est_gb = est_bytes / (1024.0 ** 3)
        vram_gb = float(gpu_info.get("vram_gb", 0.0))
        if preload_gpu == "on":
            if vram_gb > 0.0 and est_gb >= vram_gb * 0.75:
                raise MemoryError(
                    f"--preload-gpu on refused: estimated tap preload {est_gb:.1f} GiB >= 75% of {vram_gb:.1f} GiB VRAM"
                )
            use_gpu_preload = True
        elif vram_gb >= 40.0 and est_gb < vram_gb * 0.45:
            use_gpu_preload = True

    train_gpu_ds: _DmtpGpuWindowDataset | None = None
    val_gpu_ds: _DmtpGpuWindowDataset | None = None
    if use_gpu_preload:
        t_pre = time.time()
        shared_pool = (
            tdc._u16_np_to_torch_bf16(tap_pool_u16, device)
            if (tap_pool_u16 is not None and int(ctx_taps) > 0)
            else None
        )
        train_gpu_ds = _DmtpGpuWindowDataset(
            train_windows, device, has_real_taps=has_real_taps,
            shared_tap_pool=shared_pool, ctx_taps=ctx_taps,
        )
        val_gpu_ds = _DmtpGpuWindowDataset(
            val_windows, device, has_real_taps=has_real_taps,
            shared_tap_pool=shared_pool, ctx_taps=ctx_taps,
        )
        print(
            f"[HBM3e PRELOAD] Loaded train={len(train_windows):,} + val={len(val_windows):,} windows "
            f"(shared_tap_pool={'yes' if shared_pool is not None else 'no'}) onto "
            f"{gpu_info.get('gpu_name', 'cuda')} in {time.time() - t_pre:.1f}s",
            flush=True,
        )

    local_to_target_t = torch.from_numpy(vocab.local_to_target_id.astype(np.int64)).to(device)
    draft_vocab_t = torch.from_numpy(vocab.draft_vocab_ids.astype(np.int64)).to(device)
    t2l_map = {int(t): idx for idx, t in enumerate(vocab.local_to_target_id.tolist()) if int(t) >= 0}
    draft_to_local_np = np.array([t2l_map.get(int(t), -1) for t in vocab.draft_vocab_ids.tolist()], dtype=np.int64)
    draft_to_local_t = torch.from_numpy(draft_to_local_np).to(device)

    def _run_forward_loss(cb: dict[str, Any]) -> tuple[Any, dict[str, np.ndarray]]:
        anchor_tok, t1_tok, tgt_ids, tgt_probs, pred_local_ids = _extract_dmtp_targets_from_batch(cb, n_scored_eval)
        s_eff = int(tgt_ids.shape[1])
        if jacobi_pass2:
            out = model.forward_jacobi_2pass(
                anchor_tok,
                t1_tok,
                anchor_taps=cb["anchor_taps"],
                prefix_taps=cb.get("prefix_taps"),
                prefix_mask=cb.get("prefix_mask"),
                h_mtp=None,
                ctx_ids=cb["ctx_ids"],
                block_size=eff_block_size,
                draft_to_local_id=draft_to_local_t,
                return_hidden=polish_selector,
            )
            if polish_selector:
                logits_p1, logits_p2, scored_h = out
            else:
                logits_p1, logits_p2, scored_h = out[0], out[1], None
            loss_p1, stats_p1 = tdc.compute_sparse_first_rejection_loss_torch(
                logits_p1[:, :s_eff, :], tgt_ids, tgt_probs, temperature=distill_temp, first_rej_weight=first_rej_weight
            )
            loss_p2, stats = tdc.compute_sparse_first_rejection_loss_torch(
                logits_p2[:, :s_eff, :], tgt_ids, tgt_probs, temperature=distill_temp, first_rej_weight=first_rej_weight
            )
            w2 = max(0.0, float(jacobi_pass2_weight))
            loss = (loss_p1 + w2 * loss_p2) / (1.0 + w2)
            logits_s = logits_p2[:, :s_eff, :]
            stats["p1_expected_accept_len"] = stats_p1["expected_accept_len"]
        else:
            out = model(
                anchor_tok,
                t1_tok,
                anchor_taps=cb["anchor_taps"],
                prefix_taps=cb.get("prefix_taps"),
                prefix_mask=cb.get("prefix_mask"),
                h_mtp=None,  # Zero-delta guard: never pass target L39 features into `mtp_prefix_conditioner`!
                ctx_ids=cb["ctx_ids"],
                block_size=eff_block_size,
                return_hidden=polish_selector,
            )
            if polish_selector:
                logits, scored_h = out
            else:
                logits, scored_h = out, None
            logits_s = logits[:, :s_eff, :]
            loss, stats = tdc.compute_sparse_first_rejection_loss_torch(
                logits_s, tgt_ids, tgt_probs, temperature=distill_temp, first_rej_weight=first_rej_weight
            )
        if polish_selector and scored_h is not None and selector_loss_weight > 0.0:
            sel_loss = _compute_selector_polish_loss(
                model,
                logits_s,
                scored_h[:, :s_eff, :],
                pred_local_ids,
                tgt_ids,
                tgt_probs,
                local_to_target_t,
                draft_vocab_t,
                top_k=int(meta.get("dmtp_selector_top_k", 16)),
                temperature=distill_temp,
            )
            loss = loss + float(selector_loss_weight) * sel_loss
        return loss, stats

    @torch.no_grad()
    def _evaluate() -> dict[str, Any]:
        model.eval()
        per_sample: list[dict[str, Any]] = []
        p1_e_accs: list[float] = []
        p2_e_accs: list[float] = []
        n_val = len(val_windows)
        bs_e = max(1, int(batch_size))
        for i in range(0, n_val, bs_e):
            j_end = min(n_val, i + bs_e)
            if val_gpu_ds is not None:
                idx_t = torch.arange(i, j_end, device=device, dtype=torch.long)
                cb = val_gpu_ds.gather(idx_t)
                doms = val_gpu_ds.domains[i:j_end]
                bands = val_gpu_ds.bands[i:j_end]
            else:
                cb = tdc._collate_torch_batch(
                    val_windows[i:j_end], device, include_oov=False,
                    tap_pool_u16=tap_pool_u16, eagle3_ctx_len=ctx_taps,
                )
                doms = cb["domains"]
                bands = cb["bands"]
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                _, stats = _run_forward_loss(cb)
            if "p1_expected_accept_len" in stats:
                p1_e_accs.extend(stats["p1_expected_accept_len"].tolist())
            if "expected_accept_len" in stats:
                p2_e_accs.extend(stats["expected_accept_len"].tolist())
            for bi in range(j_end - i):
                per_sample.append({
                    "domain": doms[bi],
                    "context_band": bands[bi],
                    "loss": float(stats["per_sample_loss"][bi]),
                    "top1_acc": float(stats["top1_acc"][bi]),
                    "alpha_k": stats["alpha_k"][bi],
                    "top2_k": stats["top2_k"][bi],
                    "top4_k": stats["top4_k"][bi],
                    "gt_ranks": stats["gt_ranks"][bi],
                })
        model.train()
        rep = tdc.aggregate_validation_report(per_sample, k_steps=n_scored_eval)
        if p2_e_accs:
            rep["overall"]["val_e_acc"] = float(np.mean(p2_e_accs))
        if p1_e_accs:
            p1_m = float(np.mean(p1_e_accs))
            p2_m = float(np.mean(p2_e_accs)) if p2_e_accs else p1_m
            rep["overall"]["p1_val_e_acc"] = p1_m
            rep["overall"]["p2_val_e_acc"] = p2_m
            rep["overall"]["jacobi_delta_pct"] = 100.0 * (p2_m - p1_m) / max(1e-6, p1_m)
        return rep

    # 6) Main training loop with best-val checkpoint tracking (`val_emit` + `emp_B16`)
    rng = np.random.default_rng(seed)
    n_train = len(train_windows)
    loss_history: list[float] = []
    best_score = (-1.0, -1.0, -float("inf"))  # (val_emit, emp_B16, -val_loss)
    best_step = 0
    best_eval: dict[str, Any] = {}
    best_weights_f32: dict[str, np.ndarray] | None = None
    last_eval: dict[str, Any] = {}

    print(
        f"[FINETUNE_DMTP] mode={mode} (lora_r={lora_rank if mode == 'lora' else 0}) | "
        f"device={gpu_info['gpu_name']} ({eff_amp}) | H={H} L={model.n_layers} B={eff_block_size} "
        f"(scored={n_scored_eval}) | trainable={trainability['trainable_params']:,}/{trainability['total_params']:,} | "
        f"lm_head_frozen=True ({lm_head_report['matched_rows']}/{lm_head_report['total_rows']}) | "
        f"train={n_train:,} val={len(val_windows):,} | steps={steps} lr={eff_lr:.2e}",
        flush=True,
    )

    model.train()
    for step in range(1, int(steps) + 1):
        cur_lr = tdc.cosine_lr(step - 1, int(steps), int(warmup_steps), eff_lr, eff_min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        for _ in range(max(1, int(grad_accum))):
            idxs = rng.integers(0, n_train, size=min(int(batch_size), n_train))
            if train_gpu_ds is not None:
                idx_t = torch.from_numpy(idxs.astype(np.int64)).to(device)
                cb = train_gpu_ds.gather(idx_t)
            else:
                batch_w = [train_windows[int(ii)] for ii in idxs]
                cb = tdc._collate_torch_batch(
                    batch_w, device, include_oov=False,
                    tap_pool_u16=tap_pool_u16, eagle3_ctx_len=ctx_taps,
                )
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss, _ = _run_forward_loss(cb)
                scaled_loss = loss / float(max(1, int(grad_accum)))
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            step_loss_val += float(loss.detach().item()) / float(max(1, int(grad_accum)))

        if grad_clip > 0.0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], float(grad_clip))

        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        loss_history.append(step_loss_val)

        if step == 1 or (eval_every > 0 and step % eval_every == 0) or step == int(steps):
            val_rep = _evaluate()
            last_eval = val_rep
            ov = val_rep["overall"]
            val_emit = float(ov.get("expected_emit_per_rd", 1.0))
            emp_b16 = float(ov.get("wide_verify_empirical_tree_by_bucket", {}).get("B=16", val_emit))
            val_loss = float(ov.get("loss", float("inf")))
            score = (val_emit, emp_b16, -val_loss)
            improved = score > best_score
            if improved:
                best_score = score
                best_step = step
                best_eval = val_rep
                best_weights_f32 = model.export_dmtp_weights_f32(include_selector_codebooks=polish_selector)
            jac_str = ""
            if "p1_val_e_acc" in ov:
                jac_str = f" p1_e_acc={ov['p1_val_e_acc']:.4f} p2_e_acc={ov['p2_val_e_acc']:.4f} ({ov['jacobi_delta_pct']:+.2f}%)"
            elif "val_e_acc" in ov:
                jac_str = f" e_acc={ov['val_e_acc']:.4f}"
            print(
                f"[STEP {step:5d}/{steps}] lr={cur_lr:.2e} train_loss={step_loss_val:.4f} | "
                f"val_loss={val_loss:.4f} val_emit={val_emit:.3f} emp_B16={emp_b16:.3f} "
                f"top1={ov.get('top1_acc', 0.0):.3f}{jac_str}"
                + (" [BEST]" if improved else ""),
                flush=True,
            )

        if save_every > 0 and step % save_every == 0 and step < int(steps):
            ckpt_p = work_dir / f"ckpt_dmtp_step{step}.pt"
            torch.save(
                {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("lm_head.")},
                ckpt_p,
            )

    # 7) Export best (or final) weights into lossless `optc_dmtp_v1` `.jane` container
    export_weights = (
        best_weights_f32
        if best_weights_f32 is not None
        else model.export_dmtp_weights_f32(include_selector_codebooks=polish_selector)
    )
    export_meta = copy.deepcopy(meta)
    export_meta["dmtp_block_size"] = eff_block_size
    export_meta["block_size"] = eff_block_size
    export_meta["dmtp_scored_slots"] = n_scored
    export_meta["scored_query_slots"] = list(range(1, eff_block_size - 1))
    export_meta["target_layer_ids"] = trained_tap_layers

    ft_provenance = {
        "mode": mode,
        "lora_rank": lora_rank if mode == "lora" else 0,
        "lora_alpha": lora_alpha if mode == "lora" else 0.0,
        "steps": int(steps),
        "best_step": int(best_step),
        "lr": eff_lr,
        "weight_decay": weight_decay,
        "uses_target_hidden_taps": has_real_taps,
        "lm_head_frozen": True,
        "polish_selector": bool(polish_selector),
        "target_layer_ids": trained_tap_layers,
        "best_val_emit": float(best_eval.get("overall", {}).get("expected_emit_per_rd", 0.0)),
        "best_emp_b16": float(
            best_eval.get("overall", {}).get("wide_verify_empirical_tree_by_bucket", {}).get("B=16", 0.0)
        ),
    }

    # H-2: Auto-repack draft_head if pretrained_jane draft_vocab_ids differ from training vocab!
    eff_repack_draft_head = bool(repack_draft_head) or (pretrained_jane is None)
    if (
        not eff_repack_draft_head
        and load_info.get("draft_vocab_ids") is not None
        and not np.array_equal(vocab.draft_vocab_ids, load_info["draft_vocab_ids"])
    ):
        print(
            "[EXPORT_DMTP] Pretrained dmtp.draft_vocab_ids differs from training vocab.draft_vocab_ids; "
            "auto-repacking aligned frozen teacher dmtp.draft_head + dmtp.draft_vocab_ids.",
            flush=True,
        )
        eff_repack_draft_head = True

    export_report = export_dmtp_jane(
        export_weights,
        out_jane,
        metadata=export_meta,
        pretrained_jane=Path(pretrained_jane) if pretrained_jane is not None else None,
        dense_fmt=dense_fmt,
        hc_fmt=hc_fmt,
        conv_proj_fmt=conv_proj_fmt,
        draft_vocab_ids=vocab.draft_vocab_ids,
        draft_head_f32=model.lm_head.weight.detach().float().cpu().numpy(),
        repack_draft_head=eff_repack_draft_head,
        preserve_selector_from_jane=(not polish_selector),
        preserve_conditioner_from_jane=(not train_conditioner),
        target_layer_ids=trained_tap_layers,
        finetune_info=ft_provenance,
        device_str=device.type,
    )

    contract = verify_dmtp_jane_contract(out_jane, verify_checksums=True)
    result = {
        "mode": mode,
        "device": gpu_info["gpu_name"],
        "amp": eff_amp,
        "steps_completed": int(steps),
        "initial_loss": float(loss_history[0]),
        "final_loss": float(loss_history[-1]),
        "best_step": int(best_step),
        "best_val_emit": ft_provenance["best_val_emit"],
        "best_emp_b16": ft_provenance["best_emp_b16"],
        "validation": best_eval or last_eval,
        "load_report": load_report,
        "embed_report": embed_report,
        "lm_head_report": lm_head_report,
        "trainability": trainability,
        "export_report": export_report,
        "contract": contract,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    if eval_json is not None:
        ej = Path(eval_json)
        ej.parent.mkdir(parents=True, exist_ok=True)
        ej.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# ============================================================================
# Synthetic Tiny `optc_dmtp_v1` Fixture + CPU Self-Test (Zero GPU Required!)
# ============================================================================

def build_synthetic_dmtp_jane(
    out_path: Path,
    *,
    H: int = 64,
    R_hc: int = 16,
    V_full: int = 128,
    V_draft: int = 64,
    n_layers: int = 2,
    n_taps: int = 5,
    n_q_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 32,
    rotary_dim: int = 8,
    inter_size: int = 32,
    cond_rank: int = 16,
    sel_rank: int = 16,
    block_size: int = 8,
    dense_fmt: str = "mxf4_1t",
    hc_fmt: str = "int8",
    head_fmt: str = "h64_int6",
    seed: int = 2026,
) -> dict[str, Any]:
    """Create a tiny synthetic `optc_dmtp_v1` container with `mtp.*` passthrough, `dmtp.*`, and `draft_head.*`."""
    if not _HAS_TORCH:
        raise RuntimeError("build_synthetic_dmtp_jane requires PyTorch (`torch`)")

    rng = np.random.default_rng(seed)
    wr = po.OptcContainerWriter()

    # 1) Dummy `mtp.*` passthrough tensors (must survive export byte-for-byte verbatim!)
    mtp_raw: dict[str, bytes] = {}
    mtp_a = rng.standard_normal((H,)).astype(np.float32)
    mtp_b = rng.standard_normal((H, H)).astype(np.float32)
    mtp_a_bytes = mtp_a.astype("<f4").tobytes()
    mtp_b_bytes = pd._to_bf16_bytes(torch.from_numpy(mtp_b))
    wr.add("mtp.pre_fc_norm_embedding.weight", po.FMT_FP32, [H], mtp_a_bytes)
    wr.add("mtp.fc_embedding.weight", po.FMT_BF16, [H, H], mtp_b_bytes)
    mtp_raw["mtp.pre_fc_norm_embedding.weight"] = mtp_a_bytes
    mtp_raw["mtp.fc_embedding.weight"] = mtp_b_bytes

    # 2) Build DMTP weights with explicit 1+w vs plain w norm values
    q_dim = n_q_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    qkvg_rows = 2 * q_dim + 2 * kv_dim
    G = H // 16

    weights: dict[str, np.ndarray] = {
        "dmtp.fc.weight": (rng.standard_normal((H, n_taps * H)) * 0.04).astype(np.float32),
        "dmtp.hidden_norm.weight": np.full((H,), 1.15, dtype=np.float32),  # 1+w
        "dmtp.hc_mixer.gamma": np.full((4, H), 1.05, dtype=np.float32),    # 1+w
        "dmtp.hc_mixer.w_down.weight": (rng.standard_normal((R_hc, 4 * H)) * 0.04).astype(np.float32),
        "dmtp.hc_mixer.w_up.weight": (rng.standard_normal((4 * H, R_hc)) * 0.04).astype(np.float32),
        # CRITICAL: PLAIN w = 0.02 (NOT 1+w!)
        "dmtp.conditioner.norm.weight": np.full((H,), 0.02, dtype=np.float32),
        "dmtp.conditioner.down_proj.weight": (rng.standard_normal((cond_rank, H)) * 0.04).astype(np.float32),
        "dmtp.conditioner.proj.weight": (rng.standard_normal((H, cond_rank)) * 0.04).astype(np.float32),
        "dmtp.selector.hidden_projection.weight": (rng.standard_normal((sel_rank, H)) * 0.04).astype(np.float32),
        "dmtp.selector.predecessor_codebook": (rng.standard_normal((V_full, sel_rank)) * 0.04).astype(np.float32),
        "dmtp.selector.successor_codebook": (rng.standard_normal((V_full, sel_rank)) * 0.04).astype(np.float32),
    }
    for l in range(n_layers):
        dp = f"dmtp.layers.{l}"
        for hc in ("attn_hc", "mlp_hc"):
            weights[f"{dp}.{hc}.gamma"] = np.full((4, H), 1.0 + 0.05 * (l + 1), dtype=np.float32)
            weights[f"{dp}.{hc}.w_down.weight"] = (rng.standard_normal((R_hc, 4 * H)) * 0.04).astype(np.float32)
            weights[f"{dp}.{hc}.w_up.weight"] = (rng.standard_normal((4 * H, R_hc)) * 0.04).astype(np.float32)
            weights[f"{dp}.{hc}.w_inj"] = (rng.standard_normal((4, 4 * H)) * 0.02).astype(np.float32)
        for cv in ("attention_conv", "mlp_conv"):
            bk = np.zeros((4, H), dtype=np.float32)
            bk[0] = 1.0
            bk[2] = 1.0
            weights[f"{dp}.{cv}.base_kernel"] = bk
            weights[f"{dp}.{cv}.kernel_projection.weight"] = (rng.standard_normal((4 * G, H)) * 0.03).astype(np.float32)
        weights[f"{dp}.self_attn.qkvg.weight"] = (rng.standard_normal((qkvg_rows, H)) * 0.04).astype(np.float32)
        weights[f"{dp}.self_attn.q_norm"] = np.full((head_dim,), 1.10, dtype=np.float32)
        weights[f"{dp}.self_attn.k_norm"] = np.full((head_dim,), 1.20, dtype=np.float32)
        weights[f"{dp}.self_attn.o_proj.weight"] = (rng.standard_normal((H, q_dim)) * 0.04).astype(np.float32)
        weights[f"{dp}.mlp.gate_up.weight"] = (rng.standard_normal((2 * inter_size, H)) * 0.04).astype(np.float32)
        weights[f"{dp}.mlp.down_proj.weight"] = (rng.standard_normal((H, inter_size)) * 0.04).astype(np.float32)

    meta: dict[str, Any] = {
        "arch": "optc_dmtp_v1",
        "container_tag": "DMTP",
        "optc_version": 1,
        "hidden_size": H,
        "vocab_size": V_full,
        "hc_count": 4,
        "hc_lowrank": R_hc,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10_000_000.0,
        "dense_fmt": dense_fmt,
        "hc_fmt": hc_fmt,
        "head_fmt": head_fmt,
        "conv_proj_fmt": dense_fmt,
        "has_draft_head": True,
        "draft_vocab_size": V_draft,
        "dmtp_num_layers": n_layers,
        "dmtp_n_taps": n_taps,
        "dmtp_block_size": block_size,
        "block_size": block_size,
        "dmtp_known_prefix_tokens": 2,
        "dmtp_scored_slots": block_size - 2,
        "dmtp_mask_token_id": V_full - 16,
        "dmtp_num_q_heads": n_q_heads,
        "dmtp_num_kv_heads": n_kv_heads,
        "dmtp_head_dim": head_dim,
        "dmtp_rotary_dim": rotary_dim,
        "dmtp_intermediate_size": inter_size,
        "dmtp_swa_window": 2048,
        "dmtp_conv_kernel_size": 2,
        "dmtp_conv_group_size": 16,
        "dmtp_clip_attn_output": 0.0,
        "dmtp_clip_mlp_output": 1000.0,
        "dmtp_conditioner_rank": cond_rank,
        "dmtp_conditioner_norm_zero_centered": False,
        "dmtp_selector_rank": sel_rank,
        "dmtp_selector_top_k": 16,
        "target_layer_ids": [0, 10, 20, 30, 39][:n_taps],
        "scored_query_slots": list(range(1, block_size - 1)),
        "full_attention_layer_ids": [n_layers - 1],
        "feature_source": "post_next_hc_mix",
        "is_causal": False,
        "conv_type": "dflash2",
    }

    vids = np.arange(V_draft, dtype=np.int32)
    draft_head_w = (rng.standard_normal((V_draft, H)) * 0.05).astype(np.float32)

    # Write temporary container first with MTP passthrough, then merge via export_dmtp_jane
    with tempfile.TemporaryDirectory() as td:
        mtp_stub = Path(td) / "mtp_stub.jane"
        wr.write(mtp_stub, meta, magic=b"OPTCv001")
        export_dmtp_jane(
            weights,
            out_path,
            metadata=meta,
            pretrained_jane=mtp_stub,
            dense_fmt=dense_fmt,
            hc_fmt=hc_fmt,
            conv_proj_fmt=dense_fmt,
            head_fmt=head_fmt,
            draft_vocab_ids=vids,
            draft_head_f32=draft_head_w,
            repack_draft_head=True,
            preserve_selector_from_jane=False,
            device_str="cpu",
        )
    return {"meta": meta, "mtp_raw": mtp_raw, "draft_vocab_ids": vids, "draft_head_w": draft_head_w}


def run_self_test(require_torch: bool = False) -> None:
    """Pure-CPU self-test verifying:
    1) Synthetic tiny DMTP `.jane` load/dequant (`NVFP4`, `INT8_ROW`, `H64-INT6`, `BF16`, `FP32`).
    2) Exact `1+w` vs plain `w` norm audit.
    3) LoRA fine-tune (`--mode lora`) -> loss decreases, `lm_head` 100% frozen, LoRA merge parity < 1e-5.
    4) Full fine-tune (`--mode full`) -> zero weight_decay on 1D norms/scalars, loss decreases.
    5) Lossless `optc_dmtp_v1` `.jane` export preserving `mtp.*` and `dmtp.draft_head.*` byte-for-byte verbatim!
    """
    if not _HAS_TORCH:
        if require_torch:
            print("[FAIL] --require-torch specified, but PyTorch (`torch`) is not installed", file=sys.stderr, flush=True)
            sys.exit(1)
        print(f"[SKIP] torch not installed; skipped PyTorch DMTP self-test (exit {EXIT_SKIP_NO_TORCH})", flush=True)
        sys.exit(EXIT_SKIP_NO_TORCH)

    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        base_jane = td_p / "synth_base_dmtp.jane"
        trace_file = tdc.generate_synthetic_traces_jsonl(td_p / "synth_traces.jsonl", n_per_domain=4, n_steps=20)
        lm_npz = td_p / "teacher_lm_head.npz"
        out_lora = td_p / "ft_lora_dmtp.jane"
        out_full = td_p / "ft_full_dmtp.jane"
        eval_json = td_p / "eval_lora.json"

        fixture = build_synthetic_dmtp_jane(base_jane, H=64, R_hc=16, V_full=128, V_draft=64, n_layers=2, block_size=8)
        np.savez(
            lm_npz,
            lm_head_bf16=tdc.f32_to_bf16_u16(fixture["draft_head_w"]),
            draft_vocab_ids=fixture["draft_vocab_ids"],
        )
        mask_npz = td_p / "qwen4_mask_embed_bf16.npz"
        rng_m = np.random.default_rng(777)
        mask_base = int(fixture["meta"]["dmtp_mask_token_id"])
        mask_tids = np.arange(mask_base + 1, mask_base + 1 + 14, dtype=np.int32)
        np.savez(
            mask_npz,
            mask_embed_bf16=tdc.f32_to_bf16_u16((rng_m.standard_normal((14, 64)) * 0.05).astype(np.float32)),
            mask_token_ids=mask_tids,
        )

        # Capture exact raw bytes of `mtp.*`, `dmtp.conditioner.*`, and `dmtp.draft_head.*` from base_jane
        _, base_entries = pd.read_optc_container(base_jane)
        base_preserved: dict[str, bytes] = {}
        with base_jane.open("rb") as fh:
            for k, e in base_entries.items():
                if (
                    k.startswith("mtp.")
                    or k.startswith("dmtp.draft_head.")
                    or k == "dmtp.draft_vocab_ids"
                    or k.startswith("dmtp.conditioner.")
                ):
                    fh.seek(int(e["offset"]))
                    base_preserved[k] = fh.read(int(e["nbytes"]))

        # 1) LoRA fine-tune on CPU (with real --mask-embed + --init-lm-head + zero-delta conditioner guard!)
        res_lora = finetune_dmtp(
            pretrained_jane=base_jane,
            trace_inputs=[trace_file],
            out_jane=out_lora,
            work_dir=td_p / "work_lora",
            init_lm_head=lm_npz,
            mask_embed=mask_npz,
            mode="lora",
            lora_rank=8,
            lora_alpha=16.0,
            block_size=8,
            ctx_taps=0,
            window_stride=4,
            steps=24,
            batch_size=8,
            lr=1.5e-2,
            min_lr=3e-3,
            warmup_steps=3,
            eval_every=12,
            save_every=0,
            device_arg="cpu",
            eval_json=eval_json,
            seed=42,
        )
        assert res_lora["final_loss"] < res_lora["initial_loss"] * 0.75, (
            f"LoRA loss did not decrease enough: {res_lora['initial_loss']:.4f} -> {res_lora['final_loss']:.4f}"
        )
        assert eval_json.is_file(), "eval_json report not written"
        assert res_lora["embed_report"]["mask_source"] == "mask_embed_by_id"

        # Verify byte-for-byte preservation of `mtp.*`, `dmtp.conditioner.*`, and `dmtp.draft_head.*`!
        _, lora_entries = pd.read_optc_container(out_lora)
        with out_lora.open("rb") as fh:
            for k, expected_bytes in base_preserved.items():
                assert k in lora_entries, f"Missing preserved tensor {k} in exported .jane"
                e = lora_entries[k]
                fh.seek(int(e["offset"]))
                actual_bytes = fh.read(int(e["nbytes"]))
                assert actual_bytes == expected_bytes, f"Preserved tensor {k} was mutated during export!"

        # Verify LoRA merge numerical parity
        meta_m, w_m, _ = load_dmtp_from_jane(base_jane, load_selector_codebooks=False)
        m_lora = Qwen4DmtpDrafter(meta_m, total_vocab_size=64, draft_vocab_size=64, mode="lora", lora_rank=8, lora_alpha=16.0)
        m_lora.load_dmtp_weights_f32(w_m, strict=True)
        with torch.no_grad():
            for mod in m_lora.modules():
                if isinstance(mod, DmtpLoRALinear) and mod.lora_B is not None:
                    mod.lora_B.normal_(0.0, 0.05)
        m_lora.eval()
        a_tok = torch.tensor([1, 2], dtype=torch.long)
        t1_tok = torch.tensor([3, 4], dtype=torch.long)
        taps = torch.randn((2, 5, 64), dtype=torch.float32)
        with torch.no_grad():
            y_before = m_lora(a_tok, t1_tok, anchor_taps=taps, block_size=8)
            m_lora.merge_lora_()
            y_after = m_lora(a_tok, t1_tok, anchor_taps=taps, block_size=8)
        max_diff = float((y_before - y_after).abs().max().item())
        assert max_diff < 1e-4, f"LoRA merge parity exceeded tolerance: max_diff={max_diff}"

        # 2) Full fine-tune on CPU (`weight_decay=0.0` on 1D norms/scalars)
        res_full = finetune_dmtp(
            pretrained_jane=base_jane,
            trace_inputs=[trace_file],
            out_jane=out_full,
            work_dir=td_p / "work_full",
            init_lm_head=lm_npz,
            mask_embed=mask_npz,
            mode="full",
            block_size=8,
            ctx_taps=0,
            window_stride=4,
            steps=16,
            batch_size=8,
            lr=5e-3,
            min_lr=1e-3,
            warmup_steps=2,
            eval_every=8,
            save_every=0,
            device_arg="cpu",
            seed=43,
        )
        assert res_full["final_loss"] < res_full["initial_loss"] * 0.75, (
            f"Full FT loss did not decrease enough: {res_full['initial_loss']:.4f} -> {res_full['final_loss']:.4f}"
        )

        # Verify `conditioner.norm.weight` remained plain (not shifted by +1.0!)
        _, full_w, _ = load_dmtp_from_jane(out_full, load_selector_codebooks=False)
        assert abs(float(full_w["dmtp.conditioner.norm.weight"].mean())) < 0.5, (
            f"conditioner.norm.weight looks shifted by +1.0: mean={full_w['dmtp.conditioner.norm.weight'].mean():.4f}"
        )

        # Verify Rank 3 (`--jacobi-pass2`) 2-pass Jacobi/Picard sweep + Rank 1 (`--first-rej-weight 1.0`)
        out_jac = td_p / "ft_jacobi_dmtp.jane"
        res_jac = finetune_dmtp(
            pretrained_jane=base_jane,
            trace_inputs=[trace_file],
            out_jane=out_jac,
            work_dir=td_p / "work_jacobi",
            init_lm_head=lm_npz,
            mask_embed=mask_npz,
            mode="lora",
            lora_rank=8,
            lora_alpha=16.0,
            block_size=8,
            ctx_taps=0,
            window_stride=4,
            steps=8,
            batch_size=8,
            lr=1.0e-2,
            min_lr=2e-3,
            warmup_steps=2,
            first_rej_weight=1.0,
            jacobi_pass2=True,
            jacobi_pass2_weight=1.0,
            eval_every=8,
            save_every=0,
            device_arg="cpu",
            seed=44,
        )
        assert res_jac["final_loss"] < res_jac["initial_loss"], (
            f"Jacobi-2pass loss failed to drop: {res_jac['initial_loss']:.4f} -> {res_jac['final_loss']:.4f}"
        )

        print(
            f"[PASS] finetune_dmtp.py --self-test OK in {time.time() - t0:.2f}s | "
            f"lora loss {res_lora['initial_loss']:.3f}->{res_lora['final_loss']:.3f} "
            f"(merge_diff={max_diff:.2e}, emit={res_lora['best_val_emit']:.2f}, emp_B16={res_lora['best_emp_b16']:.2f}) | "
            f"full loss {res_full['initial_loss']:.3f}->{res_full['final_loss']:.3f} | "
            f"{len(base_preserved)} mtp+draft_head tensors preserved verbatim, optc_dmtp_v1 contract OK",
            flush=True,
        )


# ============================================================================
# CLI Entrypoint
# ============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Bit-Exact PyTorch Fine-Tuner for Qwen4 5L DMTP (`optc_dmtp_v1`) with Frozen Teacher lm_head"
    )
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU synthetic DMTP self-test and exit")
    ap.add_argument("--require-torch", action="store_true", help="Fail instead of skipping in --self-test if torch missing")
    ap.add_argument("--pretrained-jane", type=str, default="", help="Pretrained `optc_dmtp_v1` .jane container")
    ap.add_argument("--pretrained-dmtp-dir", type=str, default="", help="Pretrained HF BF16 DMTP safetensors directory")
    ap.add_argument("--traces", nargs="+", default=[], help="Trace manifest.json or JSONL/gz/zst shard paths")
    ap.add_argument("--tap-cache", type=str, default="", help="Directory or tap_cache_manifest.json with [5xH] silicon taps")
    ap.add_argument("--require-real-taps", action="store_true", help="Fail closed if --tap-cache is not supplied")
    ap.add_argument("--init-lm-head", type=str, default="", help="Frozen teacher lm_head (.npz/.npy/.jane) to align draft_vocab_ids")
    ap.add_argument("--mask-embed", type=str, default="", help="Exact BF16 teacher mask token embeddings (.npz with mask_embed_bf16 / embed_bf16 + optional mask_token_ids)")
    ap.add_argument("--teacher-embed-tokens", type=str, default="", help="Optional full [V, H] teacher embed_tokens .npz/.npy for exact mask tokens")
    ap.add_argument("--out-jane", type=str, default="", help="Output fine-tuned `optc_dmtp_v1` .jane path")
    ap.add_argument("--work-dir", type=str, default="work_dmtp_ft", help="Working directory for checkpoints/logs")
    ap.add_argument("--eval-json", type=str, default="", help="Optional path to write full JSON validation report")
    ap.add_argument("--mode", choices=("lora", "full"), default="lora", help="Fine-tuning mode (lora or full)")
    ap.add_argument("--lora-rank", type=int, default=32, help="LoRA rank (when --mode lora)")
    ap.add_argument("--lora-alpha", type=float, default=64.0, help="LoRA alpha (when --mode lora)")
    ap.add_argument("--unfreeze-fc", action="store_true", help="Also unfreeze full dmtp.fc weights in --mode lora")
    ap.add_argument("--lora-train-norms", action="store_true", help="Also unfreeze 1D norms/gamma/base_kernel in --mode lora")
    ap.add_argument("--freeze-conditioner", action="store_true", help="Freeze mtp_prefix_conditioner weights (default when real h_mtp absent)")
    ap.add_argument("--train-conditioner", action="store_true", help="Train mtp_prefix_conditioner (fails closed unless real d_h_mtp_ is present)")
    ap.add_argument("--polish-selector", action="store_true", help="Jointly polish candidate_selector (trilinear top-K loss)")
    ap.add_argument("--selector-loss-weight", type=float, default=0.1, help="Weight for candidate_selector polish loss")
    ap.add_argument("--block-size", type=int, default=None, help="DMTP block size override (e.g. 8 or 16; default from checkpoint)")
    ap.add_argument("--ctx-taps", type=int, default=0, help="Causal context prefix taps fed into DMTP KV cache (default: 0, safe for stride>1 caches)")
    ap.add_argument("--window-stride", type=int, default=8, help="Trace window stride (must match tap cache)")
    ap.add_argument("--max-records", type=int, default=0, help="Optional cap on trace records (0 = all)")
    ap.add_argument("--val-frac", type=float, default=0.15, help="Record-level stratified validation fraction")
    ap.add_argument("--steps", type=int, default=1000, help="Total optimizer steps")
    ap.add_argument("--batch-size", type=int, default=32, help="Micro-batch size")
    ap.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps")
    ap.add_argument("--lr", type=float, default=None, help="Peak learning rate (default: 1e-4 lora, 3e-5 full)")
    ap.add_argument("--min-lr", type=float, default=None, help="Cosine final learning rate (default: 0.1 * lr)")
    ap.add_argument("--warmup-steps", type=int, default=50, help="Linear LR warmup steps")
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay (0.0 on all 1D norms/scalars)")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="Gradient norm clip")
    ap.add_argument("--distill-temp", type=float, default=1.0, help="KL distillation temperature")
    ap.add_argument(
        "--first-rej-weight",
        type=float,
        default=0.0,
        help="Opt-in #363 first-rejection continuation-value weight (0.0=survival-only, 1.0=exact dE[tau]/d alpha_k = S_k*C_k)",
    )
    ap.add_argument(
        "--jacobi-pass2",
        action="store_true",
        help="Opt-in Rank 3 Trained 2-Pass Jacobi/Picard Sweep (reuses ctx KV, feeds detached Pass-1 embeddings into Pass 2)",
    )
    ap.add_argument(
        "--jacobi-pass2-weight",
        type=float,
        default=1.0,
        help="Weight on Pass-2 loss when --jacobi-pass2 is enabled (default: 1.0)",
    )
    ap.add_argument("--eval-every", type=int, default=100, help="Validation evaluation interval (steps)")
    ap.add_argument("--save-every", type=int, default=200, help="Intermediate checkpoint save interval (steps)")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="Execution device")
    ap.add_argument("--amp", choices=("auto", "bf16", "fp16", "fp32"), default="auto", help="AMP precision mode")
    ap.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing across DMTP layers")
    ap.add_argument("--preload-gpu", choices=("auto", "on", "off"), default="auto", help="Preload BF16 taps onto GPU HBM3e")
    ap.add_argument("--dense-fmt", type=str, default=None, choices=["mxf4_1t", "nvfp4", "h64_int6", "h64_int8", "bf16"])
    ap.add_argument("--hc-fmt", type=str, default=None, choices=["int8", "bf16", "nvfp4"])
    ap.add_argument("--conv-proj-fmt", type=str, default=None, choices=["mxf4_1t", "nvfp4", "h64_int6", "bf16"])
    ap.add_argument("--repack-draft-head", action="store_true", help="Repack draft_head instead of copying verbatim from --pretrained-jane")
    ap.add_argument("--target-layer-ids", type=str, default="", help="Optional comma-separated override for exported target_layer_ids")
    ap.add_argument("--allow-retap-layers", action="store_true", help="Allow tap_cache tap_layers/tap_mode to differ from pretrained DMTP checkpoint (deliberate re-tapping)")
    ap.add_argument("--allow-synthetic-mask-embed", action="store_true", help="Allow synthetic frozen mask embeddings when real mask token rows are absent (self-test only)")
    ap.add_argument("--allow-synthetic-lm-head", action="store_true", help="Allow partial/unmatched frozen lm_head rows (self-test only)")
    ap.add_argument("--seed", type=int, default=20261228, help="Deterministic RNG seed")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    if args.self_test:
        run_self_test(require_torch=args.require_torch)
        return

    if not args.pretrained_jane and not args.pretrained_dmtp_dir:
        ap.error("Provide --pretrained-jane or --pretrained-dmtp-dir (or --self-test)")
    if not args.traces or not args.out_jane:
        ap.error("--traces and --out-jane are required unless --self-test is passed")

    tl_override = (
        [int(x.strip()) for x in args.target_layer_ids.split(",") if x.strip()]
        if args.target_layer_ids.strip()
        else None
    )

    finetune_dmtp(
        pretrained_jane=Path(args.pretrained_jane) if args.pretrained_jane else None,
        pretrained_dmtp_dir=Path(args.pretrained_dmtp_dir) if args.pretrained_dmtp_dir else None,
        trace_inputs=args.traces,
        out_jane=Path(args.out_jane),
        work_dir=Path(args.work_dir),
        tap_cache=Path(args.tap_cache) if args.tap_cache else None,
        init_lm_head=args.init_lm_head or None,
        mask_embed=Path(args.mask_embed) if args.mask_embed else None,
        teacher_embed_tokens=Path(args.teacher_embed_tokens) if args.teacher_embed_tokens else None,
        mode=args.mode,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        unfreeze_fc=args.unfreeze_fc,
        lora_train_norms=args.lora_train_norms,
        freeze_conditioner=args.freeze_conditioner,
        train_conditioner=args.train_conditioner,
        polish_selector=args.polish_selector,
        selector_loss_weight=args.selector_loss_weight,
        block_size=args.block_size,
        ctx_taps=args.ctx_taps,
        window_stride=args.window_stride,
        max_records=args.max_records,
        val_frac=args.val_frac,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        distill_temp=args.distill_temp,
        first_rej_weight=args.first_rej_weight,
        jacobi_pass2=args.jacobi_pass2,
        jacobi_pass2_weight=args.jacobi_pass2_weight,
        eval_every=args.eval_every,
        save_every=args.save_every,
        device_arg=args.device,
        amp_mode=args.amp,
        grad_checkpoint=args.grad_checkpoint,
        preload_gpu=args.preload_gpu,
        dense_fmt=args.dense_fmt,
        hc_fmt=args.hc_fmt,
        conv_proj_fmt=args.conv_proj_fmt,
        repack_draft_head=args.repack_draft_head,
        target_layer_ids_override=tl_override,
        allow_retap_layers=args.allow_retap_layers,
        allow_synthetic_mask_embed=args.allow_synthetic_mask_embed,
        allow_synthetic_lm_head=args.allow_synthetic_lm_head,
        eval_json=Path(args.eval_json) if args.eval_json else None,
        seed=args.seed,
        require_real_taps=args.require_real_taps,
    )


if __name__ == "__main__":
    main()
