#!/usr/bin/env python3
"""Phylotic `.jane` v2 Container Packer for `Mistral 5 Nano` DFlash-2 (`NemoChonk-Nano-95B-A7B-DFlash2`).

Supports BF16 (`NemoChonk-Nano-95B-A7B-DFlash2`, 5L, H=3072, I=12288, 24Q/8KV HD=128, V=262144,
B=16, conv_kernel_size=4, selector_rank=256, selector_top_k=32, tap=[0,10,19,29,39], mask=999,
layer_types=[SWA x4, FULL], no_rope_layers=[4]) as well as ModelOpt NVFP4 drafter checkpoints.

Output linear precision (`--quant`):
  - `nvfp4` (default): Quantizes `fc`, fused `[Q,K,V] -> self_attn.qkv`, `o_proj`, fused `[Gate,Up] -> mlp.gate_up`,
    and `down_proj` to canonical `NVFP4_UE4M3_G16` (~0.60 GiB total `.jane`, ~3x faster draft pass on Blackwell).
  - `bf16`: 100% lossless BF16 passthrough (~1.84 GiB) for exact A/B acceptance parity checks.

Canonical Nano DFlash-2 `.jane` v2 Contract (`schema_version=2`, `arch_family="nemochonk_dflash2"`, `JANEv001`):
  - ALL RMSNorms are STANDARD `w` FP32 (NO `+1.0`!):
    `hidden_norm.weight`, `final_norm.weight`, `layers.{l}.{input_layernorm,post_attention_layernorm}.weight`,
    `layers.{l}.self_attn.{q_norm,k_norm}.weight`.
  - Linears (NVFP4 `.q4/.s1/.s2` or BF16 `.weight`): `fc`, `layers.{l}.self_attn.qkv`, `layers.{l}.self_attn.o_proj`,
    `layers.{l}.mlp.gate_up`, `layers.{l}.mlp.down_proj`.
  - Dynamic convs (BF16 exact): `layers.{l}.{attention_conv,mlp_conv}.base_kernel` (`[2, K_conv, H]`),
    `layers.{l}.{attention_conv,mlp_conv}.kernel_projection` (`[2 * K_conv * (H / conv_group_size), H]`).
  - Bilinear `CandidateSelector` (BF16 exact): `candidate_selector.hidden_projection` (`[R, H]`),
    `candidate_selector.predecessor_codebook` (`[V, R]`), `candidate_selector.successor_codebook` (`[V, R]`).
  - Optional Top-K Truncated NVFP4 Draft Head (`--draft-head-48k` or `--target-lm-head` + `--draft-vocab-ids`):
    `draft_head.q4` (`FMT_NVFP4`, `[V_draft, H/16]`), `draft_head.s1` (`FMT_NVFP4`, `[V_draft, H/16]`),
    `draft_head.s2` (`FMT_FP32`, `[1]`), `draft_head.vocab_ids` (`FMT_FP32` raw int32 bytes, `[V_draft]`).
"""
from __future__ import annotations

import argparse
import json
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
import pack_nemochonk_exl3_jane as pne
import pack_optc as po


def _normalize_dflash_layer_types(raw: Any, n_layers: int) -> list[str]:
    if isinstance(raw, list) and len(raw) == n_layers:
        out: list[str] = []
        for lt in raw:
            s = str(lt).lower()
            if "full" in s or "global" in s:
                out.append("FULL")
            else:
                out.append("SWA")
        return out
    return ["FULL" if (i == n_layers - 1) else "SWA" for i in range(n_layers)]


def _parse_nemochonk_dflash2_config(
    ckpt_dir: Path,
    n_layers_det: int,
    h_dim: int,
    i_dim: int,
    v_dim: int,
    q_heads_det: int,
    kv_heads_det: int,
    head_dim_det: int,
    n_taps_det: int,
    conv_k_det: int,
    conv_groups_det: int,
    sel_rank_det: int,
) -> dict[str, Any]:
    cfg_path = ckpt_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    dc = cfg.get("dflash_config", {}) if isinstance(cfg.get("dflash_config"), dict) else {}

    n_layers = int(cfg.get("num_hidden_layers", n_layers_det))
    hidden_size = int(cfg.get("hidden_size", h_dim))
    inter_size = int(cfg.get("intermediate_size", i_dim))
    vocab_size = int(cfg.get("vocab_size", v_dim))
    q_heads = int(cfg.get("num_attention_heads", q_heads_det))
    kv_heads = int(cfg.get("num_key_value_heads", kv_heads_det))
    head_dim = int(cfg.get("head_dim", head_dim_det))
    swa_window = int(cfg.get("sliding_window", 4096))
    rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-6))

    rp = cfg.get("rope_parameters", {})
    if isinstance(rp, dict) and "rope_theta" in rp:
        rope_theta = float(rp["rope_theta"])
    else:
        rope_theta = float(cfg.get("rope_theta", 10000.0))

    block_size = int(dc.get("block_size", 16))
    mask_token_id = int(dc.get("mask_token_id", 999))
    tap_mode = str(dc.get("tap_mode", "next_reader"))
    raw_taps = dc.get("target_layer_ids")
    if isinstance(raw_taps, list) and len(raw_taps) > 0:
        target_layer_ids = [int(x) for x in raw_taps]
    else:
        target_layer_ids = [0, 10, 19, 29, 39] if n_taps_det == 5 else list(range(n_taps_det))

    conv_kernel_size = int(dc.get("conv_kernel_size", conv_k_det))
    conv_group_size = int(dc.get("conv_group_size", hidden_size // max(conv_groups_det, 1)))
    selector_rank = int(dc.get("selector_rank", sel_rank_det))
    selector_top_k = int(dc.get("selector_top_k", 32))

    raw_no_rope = cfg.get("no_rope_layers", dc.get("no_rope_layers", []))
    no_rope_layers = [int(x) for x in raw_no_rope] if isinstance(raw_no_rope, list) else []
    layer_types = _normalize_dflash_layer_types(cfg.get("layer_types"), n_layers)

    return {
        "n_layers": n_layers,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "vocab_size": vocab_size,
        "q_heads": q_heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "swa_window": swa_window,
        "rope_theta": rope_theta,
        "rms_norm_eps": rms_norm_eps,
        "block_size": block_size,
        "mask_token_id": mask_token_id,
        "tap_mode": tap_mode,
        "target_layer_ids": target_layer_ids,
        "conv_kernel_size": conv_kernel_size,
        "conv_group_size": conv_group_size,
        "selector_rank": selector_rank,
        "selector_top_k": selector_top_k,
        "layer_types": layer_types,
        "no_rope_layers": no_rope_layers,
    }


_VOCAB_ID_KEYS = (
    "draft_head.index",
    "draft_head.vocab_ids",
    "vocab_ids",
    "hids",
    "index",
)


def _validate_vocab_ids(arr: np.ndarray, vocab_size: int, src_desc: str) -> np.ndarray:
    ids = np.ascontiguousarray(arr, dtype=np.int64).reshape(-1)
    if ids.size == 0:
        raise ValueError(f"{src_desc}: empty vocab_ids")
    lo, hi = int(ids.min()), int(ids.max())
    if lo < 0 or hi >= vocab_size:
        raise ValueError(f"{src_desc}: vocab_ids out of range [{lo}, {hi}] for vocab_size={vocab_size}")
    if int(np.unique(ids).size) != int(ids.size):
        raise ValueError(f"{src_desc}: vocab_ids contains duplicate token IDs")
    return np.ascontiguousarray(ids, dtype=np.int32)


def _load_vocab_ids_from_path(path: Path, vocab_size: int) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Draft vocab_ids file not found: {path}")
    suf = path.suffix.lower()
    if suf == ".safetensors":
        sh = pm.RawSafetensorsShard(path)
        try:
            key = next((k for k in _VOCAB_ID_KEYS if k in sh.meta), None)
            if key is None:
                raise ValueError(f"{path}: missing vocab_ids key (tried {_VOCAB_ID_KEYS}; found {sh.keys()})")
            dtype, shape, raw = sh.read_raw(key)
            if dtype == "I32":
                arr = np.frombuffer(raw, dtype=np.int32).reshape(shape).copy()
            elif dtype == "I64":
                arr = np.frombuffer(raw, dtype=np.int64).reshape(shape).copy()
            elif dtype == "U32":
                arr = np.frombuffer(raw, dtype=np.uint32).reshape(shape).astype(np.int64)
            else:
                raise ValueError(f"{path}: unsupported vocab_ids dtype '{dtype}' on key '{key}'")
            return _validate_vocab_ids(arr, vocab_size, f"{path}:{key}")
        finally:
            sh.close()
    if suf == ".npy":
        return _validate_vocab_ids(np.load(path, allow_pickle=False), vocab_size, str(path))
    if suf == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            for k in ("vocab_ids", "index", "hids", "ids"):
                if k in obj and isinstance(obj[k], list):
                    obj = obj[k]
                    break
        if not isinstance(obj, list):
            raise ValueError(f"{path}: expected JSON list of token IDs")
        return _validate_vocab_ids(np.asarray(obj, dtype=np.int64), vocab_size, str(path))
    raise ValueError(f"Unsupported vocab_ids file extension '{suf}' on {path} (expected .safetensors, .npy, or .json)")


def _load_draft_head_nvfp4_safetensors(
    path: Path, h_dim: int, vocab_size: int
) -> tuple[bytes, bytes, bytes, np.ndarray]:
    """Zero-repack loader for pre-quantized NVFP4 truncated draft head `.safetensors`."""
    if not path.exists():
        raise FileNotFoundError(f"Draft head file not found: {path}")
    sh = pm.RawSafetensorsShard(path)
    try:
        w_key = next((k for k in ("draft_head.weight", "weight") if k in sh.meta), None)
        s1_key = next((k for k in ("draft_head.weight_scale", "weight_scale") if k in sh.meta), None)
        s2_key = next((k for k in ("draft_head.weight_scale_2", "weight_scale_2") if k in sh.meta), None)
        idx_key = next((k for k in _VOCAB_ID_KEYS if k in sh.meta), None)
        if not (w_key and s1_key and s2_key and idx_key):
            raise ValueError(
                f"{path}: missing required NVFP4 draft head keys (found {sh.keys()}; need weight, weight_scale, "
                f"weight_scale_2, and index/vocab_ids)"
            )

        _, w_sh, w_u8 = sh.read_u8(w_key)
        _, s1_sh, s1_u8 = sh.read_u8(s1_key)
        s2_f32 = sh.read_f32(s2_key).reshape(1)
        idx_dt, idx_sh, idx_raw = sh.read_raw(idx_key)
        if idx_dt == "I32":
            ids_raw = np.frombuffer(idx_raw, dtype=np.int32).reshape(idx_sh).copy()
        elif idx_dt == "I64":
            ids_raw = np.frombuffer(idx_raw, dtype=np.int64).reshape(idx_sh).copy()
        else:
            raise ValueError(f"{path}: unsupported index dtype '{idx_dt}'")
        vocab_ids = _validate_vocab_ids(ids_raw, vocab_size, f"{path}:{idx_key}")

        v_draft = int(vocab_ids.size)
        if w_sh != [v_draft, h_dim // 2]:
            raise ValueError(f"{path}: {w_key} shape {w_sh} != expected [{v_draft}, {h_dim // 2}]")
        if s1_sh != [v_draft, h_dim // 16]:
            raise ValueError(f"{path}: {s1_key} shape {s1_sh} != expected [{v_draft}, {h_dim // 16}]")
        if int(np.sum((s1_u8 & 0x7F) == 0x7F)) != 0:
            raise ValueError(f"{path}: {s1_key} contains FP8_E4M3FN NaN scales")
        if int(np.sum((s1_u8 & 0x80) != 0)) != 0:
            raise ValueError(f"{path}: {s1_key} contains negative UE4M3 scales")
        s2_val = float(s2_f32[0])
        if not np.isfinite(s2_val) or s2_val <= 0.0:
            raise ValueError(f"{path}: invalid {s2_key}={s2_val}")

        return (
            np.ascontiguousarray(w_u8).tobytes(),
            np.ascontiguousarray(s1_u8).tobytes(),
            np.ascontiguousarray(s2_f32, dtype=np.float32).tobytes(),
            vocab_ids,
        )
    finally:
        sh.close()


def _quantize_draft_head_from_target_lm_head(
    lm_head_path: Path,
    vocab_ids_path: Path,
    h_dim: int,
    vocab_size: int,
    device_str: str,
) -> tuple[bytes, bytes, bytes, np.ndarray]:
    """Slices exact `vocab_ids` rows from a target `lm_head.weight` checkpoint and quantizes to NVFP4."""
    vocab_ids = _load_vocab_ids_from_path(vocab_ids_path, vocab_size)
    if not lm_head_path.exists():
        raise FileNotFoundError(f"Target lm_head path not found: {lm_head_path}")

    lm_keys = ("lm_head.weight", "model.lm_head.weight", "output.weight")
    if lm_head_path.is_dir():
        trd = pm.CheckpointReader(lm_head_path)
        try:
            key = next((k for k in lm_keys if trd.has(k)), None)
            if key is None:
                raise ValueError(f"{lm_head_path}: could not find any of {lm_keys}")
            w_full = trd.read_f32(key)
        finally:
            trd.close()
    elif lm_head_path.suffix.lower() == ".safetensors":
        sh = pm.RawSafetensorsShard(lm_head_path)
        try:
            key = next((k for k in lm_keys if k in sh.meta), None)
            if key is None:
                raise ValueError(f"{lm_head_path}: could not find any of {lm_keys} (found {sh.keys()[:10]})")
            w_full = sh.read_f32(key)
        finally:
            sh.close()
    else:
        raise ValueError(f"Unsupported --target-lm-head path: {lm_head_path} (expected HF dir or .safetensors)")

    if w_full.ndim != 2 or int(w_full.shape[1]) != h_dim or int(w_full.shape[0]) < int(vocab_ids.max()) + 1:
        raise ValueError(
            f"Target lm_head shape {list(w_full.shape)} incompatible with H={h_dim}, "
            f"max(vocab_ids)={int(vocab_ids.max())}"
        )
    w_sub = np.ascontiguousarray(w_full[vocab_ids], dtype=np.float32)
    q4_b, s1_b, s2_b = pm.pack_nvfp4_2d(w_sub, device_str=device_str)
    return q4_b, s1_b, s2_b, vocab_ids


def pack_nemochonk_dflash2_checkpoint(
    ckpt_dir: Path,
    out_path: Path,
    *,
    model_name: str = "NemoChonk-Nano-95B-DFlash2",
    quant: str = "nvfp4",
    device_str: str = "cpu",
    magic: bytes = po.JANE_MAGIC,
    draft_head_48k: Path | None = None,
    target_lm_head: Path | None = None,
    draft_vocab_ids: Path | None = None,
) -> dict[str, Any]:
    """Converts `NemoChonk-Nano-95B-A7B-DFlash2` (BF16 or ModelOpt NVFP4) to `.jane` v2."""
    assert quant in ("nvfp4", "bf16"), f"Unsupported quant mode: {quant}"
    assert magic in po.VALID_MAGICS
    if draft_head_48k is not None and (target_lm_head is not None or draft_vocab_ids is not None):
        raise ValueError("Specify either --draft-head-48k OR (--target-lm-head + --draft-vocab-ids), not both")
    if (target_lm_head is None) != (draft_vocab_ids is None):
        raise ValueError("--target-lm-head and --draft-vocab-ids must be specified together")

    t0 = time.perf_counter()
    rd = pm.CheckpointReader(ckpt_dir)
    try:
        pfx = "model." if rd.has("model.fc.weight") else ""
        if not rd.has(f"{pfx}fc.weight"):
            raise ValueError(f"Missing DFlash-2 'fc.weight' in {ckpt_dir}")

        n_layers = 0
        while rd.has(f"{pfx}layers.{n_layers}.input_layernorm.weight"):
            n_layers += 1
        if n_layers == 0:
            raise ValueError(f"No DFlash-2 layers found in {ckpt_dir} under prefix '{pfx}'")

        is_modelopt_nvfp4 = rd.has(f"{pfx}fc.weight_scale")
        if is_modelopt_nvfp4 and quant == "bf16":
            raise ValueError("Cannot emit bf16 passthrough from a ModelOpt NVFP4 checkpoint; use --quant nvfp4")

        # Probe geometry directly from tensor headers
        _, hnorm_sh, _ = rd.info(f"{pfx}hidden_norm.weight")
        h_dim = int(hnorm_sh[0])
        _, up_sh, _ = rd.info(f"{pfx}layers.0.mlp.up_proj.weight")
        i_dim = int(up_sh[0])
        _, qn_sh, _ = rd.info(f"{pfx}layers.0.self_attn.q_norm.weight")
        head_dim = int(qn_sh[0])
        _, q_sh, _ = rd.info(f"{pfx}layers.0.self_attn.q_proj.weight")
        _, k_sh, _ = rd.info(f"{pfx}layers.0.self_attn.k_proj.weight")
        q_heads = int(q_sh[0]) // head_dim
        kv_heads = int(k_sh[0]) // head_dim

        _, fc_sh, _ = rd.info(f"{pfx}fc.weight")
        fc_in = int(fc_sh[1]) * (2 if is_modelopt_nvfp4 else 1)
        assert fc_in % h_dim == 0, f"fc input dim {fc_in} not divisible by hidden_size {h_dim}"
        n_taps = fc_in // h_dim

        _, bk_sh, _ = rd.info(f"{pfx}layers.0.attention_conv.base_kernel")
        assert len(bk_sh) == 3 and bk_sh[0] == 2 and bk_sh[2] == h_dim, f"Unexpected base_kernel shape {bk_sh}"
        conv_k_det = int(bk_sh[1])

        _, kp_sh, _ = rd.info(f"{pfx}layers.0.attention_conv.kernel_projection.weight")
        assert int(kp_sh[0]) % (2 * conv_k_det) == 0, (
            f"conv kernel_projection rows {kp_sh[0]} not divisible by 2*conv_kernel_size={2 * conv_k_det}"
        )
        conv_groups = int(kp_sh[0]) // (2 * conv_k_det)

        _, cb_sh, _ = rd.info(f"{pfx}candidate_selector.predecessor_codebook")
        v_dim, sel_rank = int(cb_sh[0]), int(cb_sh[1])

        cfg = _parse_nemochonk_dflash2_config(
            ckpt_dir,
            n_layers_det=n_layers,
            h_dim=h_dim,
            i_dim=i_dim,
            v_dim=v_dim,
            q_heads_det=q_heads,
            kv_heads_det=kv_heads,
            head_dim_det=head_dim,
            n_taps_det=n_taps,
            conv_k_det=conv_k_det,
            conv_groups_det=conv_groups,
            sel_rank_det=sel_rank,
        )
        if cfg["n_layers"] != n_layers or cfg["hidden_size"] != h_dim or cfg["intermediate_size"] != i_dim:
            raise ValueError(f"DFlash-2 config vs tensor shape mismatch: cfg={cfg} vs det=({n_layers},{h_dim},{i_dim})")
        if len(cfg["target_layer_ids"]) != n_taps:
            raise ValueError(f"len(target_layer_ids)={len(cfg['target_layer_ids'])} != fc tap count {n_taps}")
        if cfg["conv_kernel_size"] != conv_k_det:
            raise ValueError(f"conv_kernel_size={cfg['conv_kernel_size']} != base_kernel dim1={conv_k_det}")
        if h_dim // cfg["conv_group_size"] != conv_groups:
            raise ValueError(
                f"conv_group_size={cfg['conv_group_size']} implies {h_dim // cfg['conv_group_size']} groups, "
                f"but kernel_projection has {conv_groups}"
            )
        for nl in cfg["no_rope_layers"]:
            if nl < 0 or nl >= n_layers:
                raise ValueError(f"no_rope_layers index out of range: {nl}")

        wr = po.OptcContainerWriter(stream_dir=out_path.parent if n_layers >= 4 else None)
        counts = {
            "nvfp4_passthrough": 0,
            "nvfp4_quantized": 0,
            "bf16_linear": 0,
            "bf16_aux": 0,
            "fp32_norm": 0,
            "skipped_aux": 0,
        }

        def add_fp32_norm(dst_name: str, src_key: str) -> None:
            # ALL DFlash-2 RMSNorms are STANDARD `w` (NO `+1.0`!)
            arr = np.ascontiguousarray(rd.read_f32(src_key), dtype=np.float32)
            wr.add(dst_name, po.FMT_FP32, list(arr.shape), arr.tobytes())
            counts["fp32_norm"] += 1

        def add_bf16_exact(dst_name: str, src_key: str, *, is_linear: bool = False) -> None:
            dtype, shape, raw = rd.read_raw(src_key)
            if dtype == "BF16":
                wr.add(dst_name, po.FMT_BF16, shape, raw)
            else:
                arr = rd.read_f32(src_key)
                wr.add(dst_name, po.FMT_BF16, list(arr.shape), pm._f32_to_bf16_bytes(arr))
            counts["bf16_linear" if is_linear else "bf16_aux"] += 1

        def add_nvfp4_raw(name: str, q4_b: bytes, s1_b: bytes, s2_b: bytes, out_n: int, in_k: int, passthrough: bool) -> None:
            assert in_k % 16 == 0, f"{name}: K={in_k} must be multiple of 16"
            ng = in_k // 16
            assert len(q4_b) == out_n * (in_k // 2)
            assert len(s1_b) == out_n * ng
            assert len(s2_b) == 4
            wr.add(f"{name}.q4", po.FMT_NVFP4, [out_n, ng], q4_b)
            wr.add(f"{name}.s1", po.FMT_NVFP4, [out_n, ng], s1_b)
            wr.add(f"{name}.s2", po.FMT_FP32, [1], s2_b)
            counts["nvfp4_passthrough" if passthrough else "nvfp4_quantized"] += 1

        def pack_single_linear(dst_name: str, src_base: str) -> None:
            if quant == "bf16":
                add_bf16_exact(f"{dst_name}.weight", f"{src_base}.weight", is_linear=True)
                return
            if rd.has(f"{src_base}.weight_scale"):
                _, w_sh, w_u8 = rd.read_u8(f"{src_base}.weight")
                _, s1_sh, s1_u8 = rd.read_u8(f"{src_base}.weight_scale")
                s2_f32 = rd.read_f32(f"{src_base}.weight_scale_2").reshape(1)
                out_n, in_half = int(w_sh[0]), int(w_sh[1])
                assert s1_sh == [out_n, in_half // 8], f"{src_base}: s1 shape {s1_sh}"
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
                q4_b, s1_b, s2_b = pm.pack_nvfp4_2d(wf, device_str=device_str)
                add_nvfp4_raw(dst_name, q4_b, s1_b, s2_b, int(wf.shape[0]), int(wf.shape[1]), passthrough=False)

        def pack_fused_linear(dst_name: str, src_bases: list[str], context: str) -> None:
            if quant == "bf16":
                parts_raw: list[bytes] = []
                out_tot = 0
                in_ref: int | None = None
                all_bf16 = True
                for b in src_bases:
                    dt, sh, raw = rd.read_raw(f"{b}.weight")
                    if dt != "BF16":
                        all_bf16 = False
                        raw = pm._f32_to_bf16_bytes(rd.read_f32(f"{b}.weight"))
                    out_tot += int(sh[0])
                    if in_ref is None:
                        in_ref = int(sh[1])
                    elif int(sh[1]) != in_ref:
                        raise ValueError(f"{context}: mismatched K on {b}: {sh[1]} != {in_ref}")
                    parts_raw.append(raw)
                assert in_ref is not None
                wr.add(f"{dst_name}.weight", po.FMT_BF16, [out_tot, in_ref], b"".join(parts_raw))
                counts["bf16_linear"] += 1
                return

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
                    assert s1_sh == [out_n, in_half // 8]
                    w_parts.append(w_u8)
                    s1_parts.append(s1_u8)
                    s2_parts.append(s2_f32)
                s2_shared = pm._assert_identical_s2(s2_parts, src_bases, context)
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
                q4_b, s1_b, s2_b = pm.pack_nvfp4_2d(wf_cat, device_str=device_str)
                add_nvfp4_raw(dst_name, q4_b, s1_b, s2_b, int(wf_cat.shape[0]), int(wf_cat.shape[1]), passthrough=False)
            else:
                raise ValueError(f"{context}: mixed quantized/unquantized tensors in fused group {src_bases}")

        # 1) Tap fusion + top-level standard-w FP32 norms
        pack_single_linear("fc", f"{pfx}fc")
        add_fp32_norm("hidden_norm.weight", f"{pfx}hidden_norm.weight")
        add_fp32_norm("final_norm.weight", f"{pfx}norm.weight")

        # 2) Draft decoder layers (0..L-1)
        for li in range(n_layers):
            lp = f"{pfx}layers.{li}"
            op = f"layers.{li}"

            add_fp32_norm(f"{op}.input_layernorm.weight", f"{lp}.input_layernorm.weight")
            add_fp32_norm(f"{op}.post_attention_layernorm.weight", f"{lp}.post_attention_layernorm.weight")
            add_fp32_norm(f"{op}.self_attn.q_norm.weight", f"{lp}.self_attn.q_norm.weight")
            add_fp32_norm(f"{op}.self_attn.k_norm.weight", f"{lp}.self_attn.k_norm.weight")

            pack_fused_linear(
                f"{op}.self_attn.qkv",
                [f"{lp}.self_attn.q_proj", f"{lp}.self_attn.k_proj", f"{lp}.self_attn.v_proj"],
                context=f"NanoDFlash2.L{li}.self_attn.qkv",
            )
            pack_single_linear(f"{op}.self_attn.o_proj", f"{lp}.self_attn.o_proj")

            pack_fused_linear(
                f"{op}.mlp.gate_up",
                [f"{lp}.mlp.gate_proj", f"{lp}.mlp.up_proj"],
                context=f"NanoDFlash2.L{li}.mlp.gate_up",
            )
            pack_single_linear(f"{op}.mlp.down_proj", f"{lp}.mlp.down_proj")

            add_bf16_exact(f"{op}.attention_conv.base_kernel", f"{lp}.attention_conv.base_kernel")
            add_bf16_exact(f"{op}.attention_conv.kernel_projection", f"{lp}.attention_conv.kernel_projection.weight")
            add_bf16_exact(f"{op}.mlp_conv.base_kernel", f"{lp}.mlp_conv.base_kernel")
            add_bf16_exact(f"{op}.mlp_conv.kernel_projection", f"{lp}.mlp_conv.kernel_projection.weight")

        # 3) Bilinear CandidateSelector (BF16 exact)
        add_bf16_exact("candidate_selector.hidden_projection", f"{pfx}candidate_selector.hidden_projection.weight")
        add_bf16_exact("candidate_selector.predecessor_codebook", f"{pfx}candidate_selector.predecessor_codebook")
        add_bf16_exact("candidate_selector.successor_codebook", f"{pfx}candidate_selector.successor_codebook")

        # 4) Optional Top-K Truncated NVFP4 Draft Head (`draft_head.{q4,s1,s2,vocab_ids}`)
        has_draft_head = False
        draft_head_vocab_size = 0
        if draft_head_48k is not None:
            q4_b, s1_b, s2_b, vocab_ids = _load_draft_head_nvfp4_safetensors(
                draft_head_48k, h_dim=h_dim, vocab_size=cfg["vocab_size"]
            )
            draft_head_vocab_size = int(vocab_ids.size)
            add_nvfp4_raw("draft_head", q4_b, s1_b, s2_b, draft_head_vocab_size, h_dim, passthrough=True)
            wr.add("draft_head.vocab_ids", po.FMT_FP32, [draft_head_vocab_size], vocab_ids.tobytes())
            has_draft_head = True
            counts["draft_head_vocab"] = draft_head_vocab_size
        elif target_lm_head is not None and draft_vocab_ids is not None:
            q4_b, s1_b, s2_b, vocab_ids = _quantize_draft_head_from_target_lm_head(
                target_lm_head, draft_vocab_ids, h_dim=h_dim, vocab_size=cfg["vocab_size"], device_str=device_str
            )
            draft_head_vocab_size = int(vocab_ids.size)
            add_nvfp4_raw("draft_head", q4_b, s1_b, s2_b, draft_head_vocab_size, h_dim, passthrough=False)
            wr.add("draft_head.vocab_ids", po.FMT_FP32, [draft_head_vocab_size], vocab_ids.tobytes())
            has_draft_head = True
            counts["draft_head_vocab"] = draft_head_vocab_size

        # Audit unconsumed keys
        unexpected: list[str] = []
        for k in rd.weight_map:
            if k in rd.consumed:
                continue
            if k.endswith(".input_scale"):
                counts["skipped_aux"] += 1
            else:
                unexpected.append(k)
        if unexpected:
            raise ValueError(f"Unexpected unconsumed Nano DFlash-2 keys ({len(unexpected)}): {unexpected[:10]}")

        meta = {
            "name": model_name,
            "arch": "nemochonk_dflash2",
            "optc_version": 1,
            "schema_version": 2,
            "arch_family": "nemochonk_dflash2",
            "source_format": "modelopt_nvfp4" if is_modelopt_nvfp4 else "bf16",
            "dense_fmt": quant,
            "dense_quant": po.FMT_NVFP4 if quant == "nvfp4" else po.FMT_BF16,
            "n_layers": cfg["n_layers"],
            "hidden_size": cfg["hidden_size"],
            "intermediate_size": cfg["intermediate_size"],
            "vocab_size": cfg["vocab_size"],
            "q_heads": cfg["q_heads"],
            "kv_heads": cfg["kv_heads"],
            "head_dim": cfg["head_dim"],
            "swa_window": cfg["swa_window"],
            "rope_theta": cfg["rope_theta"],
            "rms_norm_eps": cfg["rms_norm_eps"],
            "block_size": cfg["block_size"],
            "mask_token_id": cfg["mask_token_id"],
            "tap_mode": cfg["tap_mode"],
            "target_layer_ids": cfg["target_layer_ids"],
            "conv_kernel_size": cfg["conv_kernel_size"],
            "conv_group_size": cfg["conv_group_size"],
            "selector_rank": cfg["selector_rank"],
            "selector_top_k": cfg["selector_top_k"],
            "layer_types": cfg["layer_types"],
            "no_rope_layers": cfg["no_rope_layers"],
            "has_draft_head": has_draft_head,
            "draft_head_vocab_size": draft_head_vocab_size,
            "counts": counts,
        }
        if has_draft_head:
            meta["draft_head_format"] = "nvfp4"
            meta["draft_head_vocab_ids_dtype"] = "int32"
        wr.write(out_path, meta, magic=magic)
        elapsed = time.perf_counter() - t0
        size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
        print(
            f"[PACK_NANO_DFLASH2] Packed {model_name} ({n_layers}L, quant={quant}, "
            f"B={cfg['block_size']}, K_conv={cfg['conv_kernel_size']}, top_k={cfg['selector_top_k']}, "
            f"taps={cfg['target_layer_ids']}, no_rope={cfg['no_rope_layers']}, {size_mb:.1f} MiB) "
            f"-> {out_path} in {elapsed:.2f}s | {counts}",
            flush=True,
        )
        return {"path": str(out_path), "meta": meta, "counts": counts}
    finally:
        rd.close()


def run_self_test() -> None:
    """Pure-CPU self-test covering Nano DFlash-2 (conv_kernel_size=4, selector_top_k=32, no_rope_layers=[1],
    layer_types=[SWA, FULL], mask_token_id=999) in BOTH NVFP4 and BF16 modes + standard-w norm parity.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261222)
    L, H, I, V = 2, 256, 512, 512
    Hq, Hkv, D = 6, 2, 128
    Cq, Ckv = Hq * D, Hkv * D
    taps = [0, 1, 2, 3]
    n_taps = len(taps)
    conv_k = 4
    conv_g = 16
    kp_rows = 2 * conv_k * (H // conv_g)  # 128
    sel_r = 32

    cfg_obj = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": L,
        "num_attention_heads": Hq,
        "num_key_value_heads": Hkv,
        "head_dim": D,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "vocab_size": V,
        "sliding_window": 4096,
        "layer_types": ["sliding_attention", "full_attention"],
        "no_rope_layers": [1],
        "is_causal": False,
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 999,
            "tap_mode": "block_readout",
            "target_layer_ids": taps,
            "conv_kernel_size": conv_k,
            "conv_group_size": conv_g,
            "selector_rank": sel_r,
            "selector_top_k": 32,
        },
    }

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ck = td_p / "nano_dflash2_bf16_mock"
        ck.mkdir()
        (ck / "config.json").write_text(json.dumps(cfg_obj), encoding="utf-8")

        fc_w = rng.standard_normal((H, n_taps * H)).astype(np.float32) * 0.04
        hnorm_raw = pm._f32_to_bf16_bytes(rng.uniform(0.1, 0.8, size=(H,)).astype(np.float32))
        fnorm_raw = pm._f32_to_bf16_bytes(rng.uniform(0.2, 0.9, size=(H,)).astype(np.float32))
        ref_hnorm = pm._bf16_bytes_to_f32(hnorm_raw, [H])
        ref_fnorm = pm._bf16_bytes_to_f32(fnorm_raw, [H])

        st: dict[str, tuple[str, list[int], bytes]] = {
            "fc.weight": ("BF16", [H, n_taps * H], pm._f32_to_bf16_bytes(fc_w)),
            "hidden_norm.weight": ("BF16", [H], hnorm_raw),
            "norm.weight": ("BF16", [H], fnorm_raw),
            "candidate_selector.hidden_projection.weight": ("BF16", [sel_r, H], pm._f32_to_bf16_bytes(rng.standard_normal((sel_r, H)).astype(np.float32) * 0.04)),
            "candidate_selector.predecessor_codebook": ("BF16", [V, sel_r], pm._f32_to_bf16_bytes(rng.standard_normal((V, sel_r)).astype(np.float32) * 0.04)),
            "candidate_selector.successor_codebook": ("BF16", [V, sel_r], pm._f32_to_bf16_bytes(rng.standard_normal((V, sel_r)).astype(np.float32) * 0.04)),
        }
        for li in range(L):
            lp = f"layers.{li}"
            st[f"{lp}.input_layernorm.weight"] = ("BF16", [H], pm._f32_to_bf16_bytes(rng.uniform(0.1, 0.6, size=(H,)).astype(np.float32)))
            st[f"{lp}.post_attention_layernorm.weight"] = ("BF16", [H], pm._f32_to_bf16_bytes(rng.uniform(0.1, 0.6, size=(H,)).astype(np.float32)))
            st[f"{lp}.self_attn.q_norm.weight"] = ("BF16", [D], pm._f32_to_bf16_bytes(rng.uniform(0.8, 1.4, size=(D,)).astype(np.float32)))
            st[f"{lp}.self_attn.k_norm.weight"] = ("BF16", [D], pm._f32_to_bf16_bytes(rng.uniform(0.8, 1.4, size=(D,)).astype(np.float32)))
            for proj, nr, nc in (
                ("self_attn.q_proj", Cq, H),
                ("self_attn.k_proj", Ckv, H),
                ("self_attn.v_proj", Ckv, H),
                ("self_attn.o_proj", H, Cq),
                ("mlp.gate_proj", I, H),
                ("mlp.up_proj", I, H),
                ("mlp.down_proj", H, I),
            ):
                st[f"{lp}.{proj}.weight"] = ("BF16", [nr, nc], pm._f32_to_bf16_bytes(rng.standard_normal((nr, nc)).astype(np.float32) * 0.04))
            for conv_nm in ("attention_conv", "mlp_conv"):
                st[f"{lp}.{conv_nm}.base_kernel"] = ("BF16", [2, conv_k, H], pm._f32_to_bf16_bytes(rng.standard_normal((2, conv_k, H)).astype(np.float32) * 0.1))
                st[f"{lp}.{conv_nm}.kernel_projection.weight"] = ("BF16", [kp_rows, H], pm._f32_to_bf16_bytes(rng.standard_normal((kp_rows, H)).astype(np.float32) * 0.04))
        pm.write_raw_safetensors(ck / "model.safetensors", st)

        # 1) NVFP4 pack
        out_nv = td_p / "nano_dflash2_nvfp4.jane"
        pack_nemochonk_dflash2_checkpoint(ck, out_nv, quant="nvfp4")
        meta_nv, tens_nv = pne._read_jane_container(out_nv)
        assert meta_nv["arch_family"] == "nemochonk_dflash2" and meta_nv["dense_fmt"] == "nvfp4"
        assert meta_nv["conv_kernel_size"] == 4 and meta_nv["selector_top_k"] == 32
        assert meta_nv["layer_types"] == ["SWA", "FULL"] and meta_nv["no_rope_layers"] == [1]
        assert meta_nv["mask_token_id"] == 999 and meta_nv["rope_theta"] == 10000.0
        assert len(tens_nv) == 8 + 20 * L
        assert np.array_equal(np.frombuffer(tens_nv["hidden_norm.weight"][2], dtype=np.float32), ref_hnorm)
        assert np.array_equal(np.frombuffer(tens_nv["final_norm.weight"][2], dtype=np.float32), ref_fnorm)
        fc_deq = pm.dequant_nvfp4_2d_numpy(tens_nv["fc.q4"][2], tens_nv["fc.s1"][2], tens_nv["fc.s2"][2], H, n_taps * H)
        cos = float(np.dot(fc_deq.ravel(), fc_w.ravel()) / (np.linalg.norm(fc_deq) * np.linalg.norm(fc_w) + 1e-12))
        assert cos > 0.99, f"NVFP4 fc cosine too low: {cos}"

        # 2) BF16 lossless pack (no draft head -> 100% backward-compatible)
        out_bf = td_p / "nano_dflash2_bf16.jane"
        pack_nemochonk_dflash2_checkpoint(ck, out_bf, quant="bf16")
        meta_bf, tens_bf = pne._read_jane_container(out_bf)
        assert meta_bf["dense_fmt"] == "bf16" and meta_bf["dense_quant"] == po.FMT_BF16
        assert meta_bf["has_draft_head"] is False and meta_bf["draft_head_vocab_size"] == 0
        assert len(tens_bf) == 6 + 12 * L
        assert tens_bf["fc.weight"][2] == st["fc.weight"][2]
        assert tens_bf["layers.0.attention_conv.base_kernel"][1] == [2, 4, H]

        # 3) Optional Top-K NVFP4 draft head passthrough (`--draft-head-48k`)
        v_draft = 128
        draft_ids = np.sort(rng.choice(V, size=v_draft, replace=False).astype(np.int32))
        lm_w = rng.standard_normal((V, H)).astype(np.float32) * 0.04
        dh_w_sub = np.ascontiguousarray(lm_w[draft_ids], dtype=np.float32)
        dh_q4, dh_s1, dh_s2 = pm.pack_nvfp4_2d_numpy(dh_w_sub)
        dh_st_path = td_p / "mock_draft_head.safetensors"
        pm.write_raw_safetensors(
            dh_st_path,
            {
                "draft_head.weight": ("U8", [v_draft, H // 2], dh_q4),
                "draft_head.weight_scale": ("F8_E4M3", [v_draft, H // 16], dh_s1),
                "draft_head.weight_scale_2": ("F32", [], dh_s2),
                "draft_head.index": ("I32", [v_draft], draft_ids.tobytes()),
            },
        )
        out_dh = td_p / "nano_dflash2_with_dh.jane"
        pack_nemochonk_dflash2_checkpoint(ck, out_dh, quant="nvfp4", draft_head_48k=dh_st_path)
        meta_dh, tens_dh = pne._read_jane_container(out_dh)
        assert meta_dh["has_draft_head"] is True and meta_dh["draft_head_vocab_size"] == v_draft
        assert meta_dh["draft_head_format"] == "nvfp4" and meta_dh["draft_head_vocab_ids_dtype"] == "int32"
        assert len(tens_dh) == 8 + 20 * L + 4
        assert tens_dh["draft_head.q4"][2] == dh_q4
        assert tens_dh["draft_head.s1"][2] == dh_s1
        assert tens_dh["draft_head.s2"][2] == dh_s2
        got_ids = np.frombuffer(tens_dh["draft_head.vocab_ids"][2], dtype=np.int32)
        assert np.array_equal(got_ids, draft_ids)

        # 4) Quantize draft head directly from target `lm_head.weight` + `--draft-vocab-ids`
        tgt_lm_path = td_p / "mock_target_lm_head.safetensors"
        pm.write_raw_safetensors(tgt_lm_path, {"lm_head.weight": ("BF16", [V, H], pm._f32_to_bf16_bytes(lm_w))})
        out_dh_q = td_p / "nano_dflash2_with_dh_quant.jane"
        pack_nemochonk_dflash2_checkpoint(
            ck, out_dh_q, quant="nvfp4", target_lm_head=tgt_lm_path, draft_vocab_ids=dh_st_path
        )
        meta_dhq, tens_dhq = pne._read_jane_container(out_dh_q)
        assert meta_dhq["has_draft_head"] is True and meta_dhq["draft_head_vocab_size"] == v_draft
        dh_deq = pm.dequant_nvfp4_2d_numpy(
            tens_dhq["draft_head.q4"][2], tens_dhq["draft_head.s1"][2], tens_dhq["draft_head.s2"][2], v_draft, H
        )
        dh_cos = float(
            np.dot(dh_deq.ravel(), dh_w_sub.ravel()) / (np.linalg.norm(dh_deq) * np.linalg.norm(dh_w_sub) + 1e-12)
        )
        assert dh_cos > 0.99, f"Quantized draft_head cosine too low: {dh_cos}"
        assert np.array_equal(np.frombuffer(tens_dhq["draft_head.vocab_ids"][2], dtype=np.int32), draft_ids)

    print(
        f"[PASS] pack_nemochonk_dflash2.py self-test OK in {time.perf_counter() - t0:.2f}s "
        f"(K_conv=4, top_k=32, no_rope=[1], NVFP4 cos={cos:.5f}, draft_head cos={dh_cos:.5f}, BF16 bit-exact)",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack Mistral 5 Nano DFlash-2 drafter (BF16/NVFP4) to .jane v2")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU NVFP4 + BF16 roundtrip self-test")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Input HF DFlash-2 checkpoint directory")
    ap.add_argument("--out", type=Path, default=None, help="Output .jane container path")
    ap.add_argument("--name", default="NemoChonk-Nano-95B-DFlash2", help="Display name in v2 metadata")
    ap.add_argument("--quant", choices=["nvfp4", "bf16"], default="nvfp4", help="Output linear quant format")
    ap.add_argument("--device", default="cpu", help="Quantization device (cpu or cuda)")
    ap.add_argument("--magic", choices=["JANEv001", "OPTCv001"], default="JANEv001", help="Container magic header")
    ap.add_argument(
        "--draft-head-48k",
        type=Path,
        default=None,
        help="Optional pre-quantized NVFP4 truncated draft head .safetensors (passthrough)",
    )
    ap.add_argument(
        "--target-lm-head",
        type=Path,
        default=None,
        help="Optional target HF checkpoint dir or .safetensors containing lm_head.weight to quantize",
    )
    ap.add_argument(
        "--draft-vocab-ids",
        type=Path,
        default=None,
        help="Vocab ID table (.safetensors/.npy/.json) for slicing --target-lm-head",
    )
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if args.ckpt_dir is None or args.out is None:
        ap.print_help()
        return 2
    pack_nemochonk_dflash2_checkpoint(
        args.ckpt_dir,
        args.out,
        model_name=args.name,
        quant=args.quant,
        device_str=args.device,
        magic=args.magic.encode("ascii"),
        draft_head_48k=args.draft_head_48k,
        target_lm_head=args.target_lm_head,
        draft_vocab_ids=args.draft_vocab_ids,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
