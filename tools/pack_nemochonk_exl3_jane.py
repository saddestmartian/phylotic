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
"""
from __future__ import annotations

import argparse
import json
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


def pack_nemochonk_exl3_checkpoint(
    ckpt_dir: Path,
    out_path: Path | None,
    *,
    model_name: str = "NemoChonk-Nano-95B-A7B-EXL3",
    magic: bytes = po.JANE_MAGIC,
    dry_run: bool = False,
    verify_all_mul1: bool = True,
) -> dict[str, Any]:
    """Zero-re-quant EXL3 passthrough packer from ExLlamaV3 safetensors -> Phylotic `.jane` v2."""
    assert magic in po.VALID_MAGICS
    if not dry_run and out_path is None:
        raise ValueError("out_path is required unless dry_run=True")

    t0 = time.perf_counter()
    cfg = _parse_nemochonk_config(ckpt_dir)
    blocks = cfg["blocks"]
    n_layers = cfg["n_layers"]
    n_experts = cfg["n_experts"]
    H = cfg["hidden_size"]
    V = cfg["vocab_size"]

    rd = pm.CheckpointReader(ckpt_dir)
    try:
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
                if dt not in ("I32", "U32") or nb != 4:
                    raise ValueError(f"{mk}: unexpected mul1 marker dtype={dt} shape={sh} nbytes={nb}")
                rd.consumed.add(mk)
                counts["verified_mul1_markers"] += 1
                return
            dt, sh, raw = rd.read_raw(mk)
            if dt not in ("I32", "U32") or len(raw) != 4:
                raise ValueError(f"{mk}: unexpected mul1 marker dtype={dt} shape={sh}")
            val = struct.unpack("<I", raw)[0]
            if val != MUL1_CODEBOOK_MAGIC:
                raise ValueError(
                    f"{mk}: unsupported mul1 codebook value 0x{val:08X} != 0x{MUL1_CODEBOOK_MAGIC:08X}"
                )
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

        def pack_exl3_linear(dst_base: str, src_base: str) -> None:
            tk = f"{src_base}.trellis"
            uk = f"{src_base}.suh"
            vk = f"{src_base}.svh"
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

        def pack_exl3_expert_bank(dst_base: str, layer_ffn_src: str, proj_name: str) -> None:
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
                    pack_exl3_linear(f"{op}.mixer.{proj}", f"{lp}.mixer.{proj}")
                add_fp16_exact(f"{op}.mixer.beta_proj.weight", f"{lp}.mixer.beta_proj.weight")
                add_fp16_exact(f"{op}.mixer.decay_proj.weight", f"{lp}.mixer.decay_proj.weight")
                add_bf16_exact(f"{op}.mixer.conv1d.weight", f"{lp}.mixer.conv1d.weight")
                add_fp32(f"{op}.mixer.A_log", f"{lp}.mixer.A_log")
                add_fp32(f"{op}.mixer.dt_bias", f"{lp}.mixer.dt_bias")
                add_fp32(f"{op}.mixer.o_norm.weight", f"{lp}.mixer.o_norm.weight")
            elif mixer_type == "sparse_mqa":
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    pack_exl3_linear(f"{op}.mixer.{proj}", f"{lp}.mixer.{proj}")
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
                pack_exl3_linear(f"{op}.ffn.w1", f"{lp}.ffn.w1")
                pack_exl3_linear(f"{op}.ffn.w2", f"{lp}.ffn.w2")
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
                    pack_exl3_linear(f"{op}.ffn.{proj}", f"{lp}.ffn.{proj}")
                pack_exl3_expert_bank(f"{op}.ffn.experts_w1", f"{lp}.ffn", "w1")
                pack_exl3_expert_bank(f"{op}.ffn.experts_w2", f"{lp}.ffn", "w2")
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

        elapsed = time.perf_counter() - t0
        if dry_run:
            print(
                f"[DRY_RUN_NEMOCHONK] Verified {model_name} ({n_layers}L, {counts['total_jane_tensors']} .jane tensors, "
                f"{counts['total_payload_bytes'] / (1024.0 ** 3):.3f} GiB payload, "
                f"skipped={counts['skipped_vision_or_mtp']}, bitrates={bitrate_hist}) in {elapsed:.2f}s",
                flush=True,
            )
            return {"dry_run": True, "meta": meta, "counts": counts}

        assert wr is not None and out_path is not None
        wr.write(out_path, meta, magic=magic)
        total_elapsed = time.perf_counter() - t0
        print(
            f"[PACK_NEMOCHONK] Packed {model_name} ({n_layers}L, {counts['total_jane_tensors']} tensors, "
            f"{out_path.stat().st_size / (1024.0 ** 3):.3f} GiB) -> {out_path} in {total_elapsed:.2f}s",
            flush=True,
        )
        return {"path": str(out_path), "meta": meta, "counts": counts}
    finally:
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

    print(
        f"[PASS] pack_nemochonk_exl3_jane.py self-test OK in {time.perf_counter() - t0:.2f}s "
        f"(4 layer combos, bit-exact EXL3 trellis/suh/svh + stacked MoE banks + fail-loud gates)",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-re-quant EXL3 passthrough packer for Mistral 5 Nano -> .jane v2")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU EXL3 passthrough roundtrip self-test")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Input HF EXL3 checkpoint directory")
    ap.add_argument("--out", type=Path, default=None, help="Output .jane container path")
    ap.add_argument("--name", default="NemoChonk-Nano-95B-A7B-EXL3", help="Display name in v2 metadata")
    ap.add_argument("--dry-run", action="store_true", help="Validate all headers/shapes/bitrates without writing .jane")
    ap.add_argument("--magic", choices=["JANEv001", "OPTCv001"], default="JANEv001", help="Container magic header")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if args.ckpt_dir is None or (not args.dry_run and args.out is None):
        ap.print_help()
        return 2
    pack_nemochonk_exl3_checkpoint(
        args.ckpt_dir,
        args.out,
        model_name=args.name,
        magic=args.magic.encode("ascii"),
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
