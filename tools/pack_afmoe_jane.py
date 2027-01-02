#!/usr/bin/env python3
"""Phylotic Runner #6 — Arcee AFMoE (`AfmoeForCausalLM`) Backbone `.jane` + Tiered `.opme` Packer.

Supports `arcee-ai/Neo-Lite-Base`, future `Neo-Lite-Instruct`, `arcee-ai/Trinity-Large-*`, and
ExLlamaV3 `mul1` EXL3 checkpoints:
  - Writes `<out>.jane` (v2 backbone: BF16 embed, FP32 norms/router/expert_bias, native Blackwell
    per-row FP8-E4M3 dense attention / dense MLP / shared experts / LM head).
  - Writes companion `<out>.opme` (`OPMEv001` 4 KiB-aligned per-expert slabs for M5 Tiered-MoE):
      * `--expert-format exl3`  -> `OPMEv001 v2` (`EXL3_MUL1` zero-copy passthrough for Path A 2-Tier
        VRAM+RAM & Path B All-VRAM REAP checkpoints).
      * `--expert-format mxfp4` -> `OPMEv001 v1` (`MXFP4_G32` streaming BF16->MXFP4 quant for Path C
        3-Tier VRAM+RAM+NVMe).

Memory-safe streaming: processes one layer at a time and releases safetensors handles between layers
so even a 413 GB `Neo-Lite` BF16 checkpoint packs cleanly on consumer workstations.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import pack_optc as po
import pack_mxfp4_jane as pmx

OPME_MAGIC = b"OPMEv001"
OPME_SUB_ALIGN = 256
OPME_SLAB_ALIGN = 4096
SLAB_QUANT_MXFP4 = 0
SLAB_QUANT_EXL3 = 1
SUPPORTED_EXL3_BITS_X2 = {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}


def align_up(v: int, a: int) -> int:
    return (v + (a - 1)) & ~(a - 1)


def compute_opme_layout(
    hidden_dim: int,
    inter_dim: int,
    quant_kind: int,
    exl3_bits_x2: int = 0,
    act_kind: int = 0,
) -> dict[str, int]:
    """Exact Python mirror of `optc::tiered_moe::ExpertSlotLayout::compute`."""
    cur = 0
    out: dict[str, int] = {"quant_kind": quant_kind, "exl3_bits_x2": exl3_bits_x2}
    if quant_kind == SLAB_QUANT_MXFP4:
        assert hidden_dim % 32 == 0 and inter_dim % 32 == 0
        if act_kind == 0:  # SWIGLU
            out["gate_q4_off"] = cur
            out["gate_q4_bytes"] = inter_dim * (hidden_dim // 2)
            cur = align_up(cur + out["gate_q4_bytes"], OPME_SUB_ALIGN)
            out["gate_sc_off"] = cur
            out["gate_sc_bytes"] = inter_dim * (hidden_dim // 32)
            cur = align_up(cur + out["gate_sc_bytes"], OPME_SUB_ALIGN)
        out["up_q4_off"] = cur
        out["up_q4_bytes"] = inter_dim * (hidden_dim // 2)
        cur = align_up(cur + out["up_q4_bytes"], OPME_SUB_ALIGN)
        out["up_sc_off"] = cur
        out["up_sc_bytes"] = inter_dim * (hidden_dim // 32)
        cur = align_up(cur + out["up_sc_bytes"], OPME_SUB_ALIGN)
        out["down_q4_off"] = cur
        out["down_q4_bytes"] = hidden_dim * (inter_dim // 2)
        cur = align_up(cur + out["down_q4_bytes"], OPME_SUB_ALIGN)
        out["down_sc_off"] = cur
        out["down_sc_bytes"] = hidden_dim * (inter_dim // 32)
        cur = align_up(cur + out["down_sc_bytes"], OPME_SUB_ALIGN)
    elif quant_kind == SLAB_QUANT_EXL3:
        assert hidden_dim % 128 == 0 and inter_dim % 128 == 0
        assert exl3_bits_x2 in SUPPORTED_EXL3_BITS_X2, f"Unsupported exl3_bits_x2={exl3_bits_x2}"
        h_f16 = hidden_dim * 2
        i_f16 = inter_dim * 2
        t_hi = (hidden_dim // 16) * (inter_dim // 16) * (8 * exl3_bits_x2) * 2
        t_ih = (inter_dim // 16) * (hidden_dim // 16) * (8 * exl3_bits_x2) * 2
        if act_kind == 0:
            out["gate_trellis_off"] = cur
            out["gate_trellis_bytes"] = t_hi
            cur = align_up(cur + t_hi, OPME_SUB_ALIGN)
            out["gate_suh_off"] = cur
            cur = align_up(cur + h_f16, OPME_SUB_ALIGN)
            out["gate_svh_off"] = cur
            cur = align_up(cur + i_f16, OPME_SUB_ALIGN)
        out["up_trellis_off"] = cur
        out["up_trellis_bytes"] = t_hi
        cur = align_up(cur + t_hi, OPME_SUB_ALIGN)
        out["up_suh_off"] = cur
        cur = align_up(cur + h_f16, OPME_SUB_ALIGN)
        out["up_svh_off"] = cur
        cur = align_up(cur + i_f16, OPME_SUB_ALIGN)
        out["down_trellis_off"] = cur
        out["down_trellis_bytes"] = t_ih
        cur = align_up(cur + t_ih, OPME_SUB_ALIGN)
        out["down_suh_off"] = cur
        cur = align_up(cur + i_f16, OPME_SUB_ALIGN)
        out["down_svh_off"] = cur
        cur = align_up(cur + h_f16, OPME_SUB_ALIGN)
    else:
        raise ValueError(f"Unknown quant_kind={quant_kind}")
    out["slab_bytes"] = align_up(cur, OPME_SLAB_ALIGN)
    return out


def build_opme_header_page(
    num_layers: int,
    num_experts: int,
    hidden_dim: int,
    inter_dim: int,
    slab_bytes: int,
    quant_kind: int,
    exl3_bits_x2: int = 0,
    act_kind: int = 0,
) -> bytes:
    """Builds a 4096-byte `OPMEv001` v1 (MXFP4) or v2 (EXL3) header page matching C++ `OpMePackHeader`."""
    is_v2 = quant_kind != SLAB_QUANT_MXFP4
    version = 2 if is_v2 else 1
    total_slabs = num_layers * num_experts
    data_offset = 4096
    prefix = struct.pack(
        "<8sIIIIIIQQQ",
        OPME_MAGIC,
        version,
        act_kind,
        num_layers,
        num_experts,
        hidden_dim,
        inter_dim,
        slab_bytes,
        data_offset,
        total_slabs,
    )
    assert len(prefix) == 56
    hdr_crc = po.fnv1a_64(prefix)
    if is_v2:
        ext_body = struct.pack("<II", quant_kind, exl3_bits_x2)
        ext_crc = po.fnv1a_64(ext_body)
        hdr = prefix + struct.pack("<Q", hdr_crc) + ext_body + struct.pack("<Q", ext_crc) + bytes(432)
    else:
        hdr = prefix + struct.pack("<Q", hdr_crc) + bytes(448)
    assert len(hdr) == 512
    return hdr + bytes(4096 - 512)


def build_afmoe_metadata(
    cfg: dict[str, Any],
    *,
    name: str,
    expert_format: str,
    exl3_bits_x2: int,
) -> dict[str, Any]:
    n_layers = int(cfg["num_hidden_layers"])
    n_dense = int(cfg.get("num_dense_layers", 4))
    H = int(cfg["hidden_size"])
    V = int(cfg["vocab_size"])
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    D = int(cfg.get("head_dim", H // n_q))
    dense_I = int(cfg["intermediate_size"])
    moe_I = int(cfg["moe_intermediate_size"])
    n_shared = int(cfg.get("num_shared_experts", 1))
    n_exp = int(cfg["num_experts"])
    top_k = int(cfg["num_experts_per_tok"])
    swa_win = int(cfg.get("sliding_window", 128))
    global_every = int(cfg.get("global_attn_every_n_layers", 8))
    mup_enabled = bool(cfg.get("mup_enabled", False))
    route_norm = bool(cfg.get("route_norm", True))
    route_scale = float(cfg.get("route_scale", 2.448))
    if bool(cfg.get("attention_bias", False)):
        raise ValueError("AfmoeRunner does not support attention_bias=True")
    hidden_act = str(cfg.get("hidden_act", "silu")).lower()
    if hidden_act != "silu":
        raise ValueError(f"AfmoeRunner requires hidden_act='silu', got {hidden_act!r}")
    rope_params = cfg.get("rope_parameters") or {}
    rope_type = str(rope_params.get("rope_type", "default")).lower()
    if rope_type not in ("default", ""):
        raise ValueError(f"AfmoeRunner currently supports rope_type='default' only, got {rope_type!r}")
    rope_theta = float(rope_params.get("rope_theta", cfg.get("rope_theta", 10000.0)))
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    max_pos = int(cfg.get("max_position_embeddings", 524288))
    raw_eos = cfg.get("eos_token_id", [200003])
    eos_ids = [int(x) for x in raw_eos] if isinstance(raw_eos, list) else [int(raw_eos)]

    raw_lt = cfg.get("layer_types")
    if isinstance(raw_lt, list):
        if len(raw_lt) != n_layers:
            raise ValueError(f"layer_types length {len(raw_lt)} != num_hidden_layers {n_layers}")
        layer_types = []
        for idx, lt in enumerate(raw_lt):
            if lt == "sliding_attention":
                layer_types.append("SWA")
            elif lt == "full_attention":
                layer_types.append("GLOBAL_NOPE")
            else:
                raise ValueError(f"Unsupported layer_types[{idx}]={lt!r} (expected 'sliding_attention' or 'full_attention')")
    else:
        layer_types = ["GLOBAL_NOPE" if ((i + 1) % global_every == 0) else "SWA" for i in range(n_layers)]

    layer_ffn_types = ["DENSE" if i < n_dense else "MOE" for i in range(n_layers)]
    layer_top_k = [0 if i < n_dense else top_k for i in range(n_layers)]

    return {
        "schema_version": 2,
        "arch": "afmoe",
        "name": name or "Afmoe-206B-A4B",
        "n_layers": n_layers,
        "num_dense_layers": n_dense,
        "hidden_size": H,
        "vocab_size": V,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": D,
        "intermediate_size": dense_I,
        "moe_intermediate_size": moe_I,
        "num_shared_experts": n_shared,
        "num_experts": n_exp,
        "num_experts_per_tok": top_k,
        "sliding_window": swa_win,
        "global_attn_every_n_layers": global_every,
        "mup_enabled": mup_enabled,
        "route_norm": route_norm,
        "route_scale": route_scale,
        "rope_theta": rope_theta,
        "rms_norm_eps": eps,
        "expert_format": expert_format,
        "exl3_bits_x2": exl3_bits_x2,
        "default_max_ctx": min(131072, max_pos),
        "model_shape": {
            "name": name or "Afmoe-206B-A4B",
            "arch_family": "afmoe",
            "tokenizer_type": "qwen4_bpe",
            "chat_template": "qwen4",
            "norm_type": "standard_w",
            "act_type": "swiglu",
            "n_layers": n_layers,
            "hidden_size": H,
            "vocab_size": V,
            "hc_count": 1,
            "hc_lowrank": 0,
            "n_experts": n_exp,
            "moe_intermediate": moe_I,
            "shared_intermediate": moe_I * n_shared,
            "dense_intermediate": dense_I,
            "moe_routed_scale": route_scale,
            "qsa_q_heads": n_q,
            "qsa_kv_heads": n_kv,
            "qsa_head_dim": D,
            "swa_window": swa_win,
            "rope_rot_dim": D,
            "rope_theta": rope_theta,
            "rms_norm_eps": eps,
            "final_logit_softcapping": 0.0,
            "eos_token_ids": eos_ids,
            "layer_types": layer_types,
            "layer_ffn_types": layer_ffn_types,
            "layer_top_k": layer_top_k,
            "expert_tier": "pinned_ram_rotation",
            "expert_quant": "exl3_mul1" if expert_format == "exl3" else "mxfp4_ue8m0_g32",
            "dense_quant": "fp8_e4m3",
            "lm_head_quant": "fp8_e4m3",
            "max_context_tokens": max_pos,
        },
    }


def pack_afmoe_checkpoint(
    ckpt_dir: Path,
    out_jane: Path,
    out_opme: Path | None = None,
    *,
    expert_format: str = "auto",
    device_str: str = "cuda",
    name: str = "",
) -> dict[str, Any]:
    import torch
    from safetensors import safe_open

    t0 = time.perf_counter()
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    mt = str(cfg.get("model_type", "")).lower()
    archs = [str(a).lower() for a in (cfg.get("architectures") or [])]
    if mt != "afmoe" and not any("afmoe" in a for a in archs):
        raise ValueError(f"Expected AfmoeForCausalLM (model_type='afmoe'), got model_type={mt!r}, architectures={archs}")

    n_layers = int(cfg["num_hidden_layers"])
    n_dense = int(cfg.get("num_dense_layers", 4))
    n_moe = n_layers - n_dense
    H = int(cfg["hidden_size"])
    moe_I = int(cfg["moe_intermediate_size"])
    n_exp = int(cfg["num_experts"])
    n_shared = int(cfg.get("num_shared_experts", 1))

    idx_p = ckpt_dir / "model.safetensors.index.json"
    if idx_p.exists():
        wm: dict[str, str] = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
    else:
        wm = {}
        for sf_p in sorted(ckpt_dir.glob("*.safetensors")):
            with safe_open(str(sf_p), framework="pt", device="cpu") as f:
                for k in f.keys():
                    wm[k] = sf_p.name

    # Auto-detect EXL3 vs BF16 routed experts
    has_exl3_exp = any(".experts." in k and k.endswith(".trellis") for k in wm)
    if expert_format == "auto":
        expert_format = "exl3" if has_exl3_exp else "mxfp4"
    if expert_format not in ("exl3", "mxfp4"):
        raise ValueError(f"Unsupported expert_format={expert_format!r} (expected auto|exl3|mxfp4)")
    if expert_format == "exl3" and not has_exl3_exp:
        raise ValueError(
            "Requested --expert-format exl3 but checkpoint does not contain EXL3 `.trellis` expert tensors; "
            "use an ExLlamaV3 checkpoint or pass --expert-format mxfp4."
        )

    exl3_bits_x2 = 0
    if expert_format == "exl3":
        # Infer bits_x2 from first expert gate_proj.trellis shape `[K/16, N/16, 8*bits_x2]`
        sample_k = next(k for k in wm if ".experts." in k and "gate_proj.trellis" in k)
        with safe_open(str(ckpt_dir / wm[sample_k]), framework="pt", device="cpu") as f:
            shp = f.get_slice(sample_k).get_shape()
        last_dim = int(shp[-1])
        if last_dim % 8 != 0 or (last_dim // 8) not in SUPPORTED_EXL3_BITS_X2:
            raise ValueError(f"Cannot infer supported EXL3 bits_x2 from {sample_k} shape={shp}")
        exl3_bits_x2 = last_dim // 8

    if out_opme is None:
        out_opme = out_jane.with_suffix(".opme")
    out_jane.parent.mkdir(parents=True, exist_ok=True)
    out_opme.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    handles: dict[str, Any] = {}

    def get_t(key: str) -> torch.Tensor:
        if key not in wm:
            if f"{key.removesuffix('.weight')}.trellis" in wm:
                raise ValueError(
                    f"Backbone tensor '{key}' is EXL3-quantized ('.trellis' present). "
                    "AFMoE Path A/B packs dense/attention/shared projections in FP8 from BF16/FP16 weights "
                    "(only routed MoE experts use EXL3); keep non-routed projections in BF16/FP16."
                )
            raise KeyError(f"Missing required tensor '{key}' in checkpoint")
        fn = wm[key]
        if fn not in handles:
            handles[fn] = safe_open(str(ckpt_dir / fn), framework="pt", device="cpu")
        return handles[fn].get_tensor(key)

    def put_slab_slice(slab_buf: bytearray, off: int, blob: bytes, expected_len: int, label: str) -> None:
        if len(blob) != expected_len:
            raise ValueError(
                f"Slab slice size mismatch for {label}: got {len(blob)} B, expected {expected_len} B"
            )
        if off < 0 or off + expected_len > len(slab_buf):
            raise ValueError(f"Slab slice out of bounds for {label}: [{off}, {off + expected_len}) > {len(slab_buf)}")
        slab_buf[off : off + expected_len] = blob

    def clear_handles() -> None:
        handles.clear()

    wr = po.OptcContainerWriter(stream_dir=out_jane.parent)

    def add_bf16(k: str, t: torch.Tensor) -> None:
        tb = t.to(torch.bfloat16).contiguous()
        wr.add(k, po.FMT_BF16, list(tb.shape), tb.view(torch.uint16).cpu().numpy().tobytes())

    def add_fp32(k: str, t: torch.Tensor) -> None:
        tf = t.to(torch.float32).contiguous()
        wr.add(k, po.FMT_FP32, list(tf.shape), tf.cpu().numpy().tobytes())

    def add_fp8(k: str, t: torch.Tensor) -> None:
        fp8_b, sc_b = po.pack_fp8_e4m3_row_tensor(t.to(device))
        wr.add(f"{k}.fp8", po.FMT_FP8_E4M3, list(t.shape), fp8_b)
        wr.add(f"{k}.sc", po.FMT_FP32, [t.shape[0]], sc_b)

    # 1) Top-level backbone tensors
    add_bf16("embed.weight", get_t("model.embed_tokens.weight"))
    add_fp32("norm.weight", get_t("model.norm.weight"))
    lm_key = "lm_head.weight" if "lm_head.weight" in wm else "model.embed_tokens.weight"
    add_fp8("lm_head", get_t(lm_key))
    clear_handles()

    # 2) Prepare OPMEv001 expert file (streamed layer-by-layer)
    qkind = SLAB_QUANT_EXL3 if expert_format == "exl3" else SLAB_QUANT_MXFP4
    layout = compute_opme_layout(H, moe_I, qkind, exl3_bits_x2, act_kind=0) if n_moe > 0 else {}
    opme_f = open(out_opme, "wb") if n_moe > 0 else None
    try:
        if opme_f is not None:
            opme_f.write(build_opme_header_page(n_moe, n_exp, H, moe_I, layout["slab_bytes"], qkind, exl3_bits_x2))

        for li in range(n_layers):
            hp = f"model.layers.{li}"
            op = f"layers.{li}"

            add_fp32(f"{op}.input_norm", get_t(f"{hp}.input_layernorm.weight"))
            add_fp32(f"{op}.post_attn_norm", get_t(f"{hp}.post_attention_layernorm.weight"))
            add_fp32(f"{op}.pre_mlp_norm", get_t(f"{hp}.pre_mlp_layernorm.weight"))
            add_fp32(f"{op}.post_mlp_norm", get_t(f"{hp}.post_mlp_layernorm.weight"))
            add_fp32(f"{op}.attn.q_norm", get_t(f"{hp}.self_attn.q_norm.weight"))
            add_fp32(f"{op}.attn.k_norm", get_t(f"{hp}.self_attn.k_norm.weight"))

            add_fp8(f"{op}.attn.wq", get_t(f"{hp}.self_attn.q_proj.weight"))
            add_fp8(f"{op}.attn.wk", get_t(f"{hp}.self_attn.k_proj.weight"))
            add_fp8(f"{op}.attn.wv", get_t(f"{hp}.self_attn.v_proj.weight"))
            add_fp8(f"{op}.attn.wo", get_t(f"{hp}.self_attn.o_proj.weight"))
            add_fp8(f"{op}.attn.gate", get_t(f"{hp}.self_attn.gate_proj.weight"))

            if li < n_dense:
                add_fp8(f"{op}.mlp.gate", get_t(f"{hp}.mlp.gate_proj.weight"))
                add_fp8(f"{op}.mlp.up", get_t(f"{hp}.mlp.up_proj.weight"))
                add_fp8(f"{op}.mlp.down", get_t(f"{hp}.mlp.down_proj.weight"))
            else:
                if n_shared > 0:
                    add_fp8(f"{op}.mlp.shared.gate", get_t(f"{hp}.mlp.shared_experts.gate_proj.weight"))
                    add_fp8(f"{op}.mlp.shared.up", get_t(f"{hp}.mlp.shared_experts.up_proj.weight"))
                    add_fp8(f"{op}.mlp.shared.down", get_t(f"{hp}.mlp.shared_experts.down_proj.weight"))
                add_fp32(f"{op}.mlp.router_w", get_t(f"{hp}.mlp.router.gate.weight"))
                add_fp32(f"{op}.mlp.expert_bias", get_t(f"{hp}.mlp.expert_bias"))

                # Stream routed experts directly into `.opme`
                assert opme_f is not None
                slab = bytearray(layout["slab_bytes"])
                if expert_format == "exl3":
                    mul1_magic = 0x83DCD12D
                    for e in range(n_exp):
                        slab[:] = b"\x00" * layout["slab_bytes"]
                        for proj, k_dim, n_dim, t_off, u_off, v_off in [
                            ("gate_proj", H, moe_I, layout["gate_trellis_off"], layout["gate_suh_off"], layout["gate_svh_off"]),
                            ("up_proj", H, moe_I, layout["up_trellis_off"], layout["up_suh_off"], layout["up_svh_off"]),
                            ("down_proj", moe_I, H, layout["down_trellis_off"], layout["down_suh_off"], layout["down_svh_off"]),
                        ]:
                            ep = f"{hp}.mlp.experts.{e}.{proj}"
                            if f"{ep}.mul1" in wm:
                                mv = int(get_t(f"{ep}.mul1").item()) & 0xFFFFFFFF
                                if mv != mul1_magic:
                                    raise ValueError(
                                        f"Unsupported EXL3 codebook magic 0x{mv:08X} for {ep}.mul1 "
                                        f"(expected mul1 0x{mul1_magic:08X})"
                                    )
                            tr_t = get_t(f"{ep}.trellis")
                            exp_tr_shape = (k_dim // 16, n_dim // 16, 8 * exl3_bits_x2)
                            if tuple(tr_t.shape) != exp_tr_shape:
                                raise ValueError(
                                    f"Mixed-bitrate or shape mismatch at {ep}.trellis: got {tuple(tr_t.shape)}, "
                                    f"expected uniform {exp_tr_shape} (bits_x2={exl3_bits_x2})"
                                )
                            tb = tr_t.contiguous().view(torch.uint16).cpu().numpy().tobytes()
                            ub = get_t(f"{ep}.suh").to(torch.float16).contiguous().cpu().numpy().tobytes()
                            vb = get_t(f"{ep}.svh").to(torch.float16).contiguous().cpu().numpy().tobytes()
                            put_slab_slice(slab, t_off, tb, (k_dim // 16) * (n_dim // 16) * 8 * exl3_bits_x2 * 2, f"{ep}.trellis")
                            put_slab_slice(slab, u_off, ub, k_dim * 2, f"{ep}.suh")
                            put_slab_slice(slab, v_off, vb, n_dim * 2, f"{ep}.svh")
                        assert len(slab) == layout["slab_bytes"]
                        opme_f.write(slab)
                else:
                    # MXFP4: supports fused 3D `experts.gate_up_proj` + `experts.down_proj` OR per-expert tensors
                    q4_gi_b = moe_I * (H // 2)
                    sc_gi_b = moe_I * (H // 32)
                    q4_dn_b = H * (moe_I // 2)
                    sc_dn_b = H * (moe_I // 32)
                    fused_gu_k = f"{hp}.mlp.experts.gate_up_proj"
                    fused_dn_k = f"{hp}.mlp.experts.down_proj"
                    if fused_gu_k in wm and fused_dn_k in wm:
                        gu_all = get_t(fused_gu_k)
                        dn_all = get_t(fused_dn_k)
                        if tuple(gu_all.shape) != (n_exp, 2 * moe_I, H):
                            raise ValueError(f"{fused_gu_k}: expected shape {(n_exp, 2 * moe_I, H)}, got {tuple(gu_all.shape)}")
                        if tuple(dn_all.shape) != (n_exp, H, moe_I):
                            raise ValueError(f"{fused_dn_k}: expected shape {(n_exp, H, moe_I)}, got {tuple(dn_all.shape)}")
                        for e in range(n_exp):
                            slab[:] = b"\x00" * layout["slab_bytes"]
                            gu_e = gu_all[e].to(torch.float32).cpu().numpy()
                            dn_e = dn_all[e].to(torch.float32).cpu().numpy()
                            g_q, g_s = pmx.quantize_mxfp4_ue8m0_numpy(gu_e[:moe_I, :])
                            u_q, u_s = pmx.quantize_mxfp4_ue8m0_numpy(gu_e[moe_I:, :])
                            d_q, d_s = pmx.quantize_mxfp4_ue8m0_numpy(dn_e)
                            put_slab_slice(slab, layout["gate_q4_off"], g_q.tobytes(), q4_gi_b, f"{hp}.e{e}.gate_q4")
                            put_slab_slice(slab, layout["gate_sc_off"], g_s.tobytes(), sc_gi_b, f"{hp}.e{e}.gate_sc")
                            put_slab_slice(slab, layout["up_q4_off"], u_q.tobytes(), q4_gi_b, f"{hp}.e{e}.up_q4")
                            put_slab_slice(slab, layout["up_sc_off"], u_s.tobytes(), sc_gi_b, f"{hp}.e{e}.up_sc")
                            put_slab_slice(slab, layout["down_q4_off"], d_q.tobytes(), q4_dn_b, f"{hp}.e{e}.down_q4")
                            put_slab_slice(slab, layout["down_sc_off"], d_s.tobytes(), sc_dn_b, f"{hp}.e{e}.down_sc")
                            assert len(slab) == layout["slab_bytes"]
                            opme_f.write(slab)
                    else:
                        for e in range(n_exp):
                            slab[:] = b"\x00" * layout["slab_bytes"]
                            g_t = get_t(f"{hp}.mlp.experts.{e}.gate_proj.weight")
                            u_t = get_t(f"{hp}.mlp.experts.{e}.up_proj.weight")
                            d_t = get_t(f"{hp}.mlp.experts.{e}.down_proj.weight")
                            if tuple(g_t.shape) != (moe_I, H) or tuple(u_t.shape) != (moe_I, H) or tuple(d_t.shape) != (H, moe_I):
                                raise ValueError(
                                    f"Expert {hp}.e{e} shape mismatch: gate={tuple(g_t.shape)}, "
                                    f"up={tuple(u_t.shape)}, down={tuple(d_t.shape)}"
                                )
                            g_q, g_s = pmx.quantize_mxfp4_ue8m0_numpy(g_t.to(torch.float32).cpu().numpy())
                            u_q, u_s = pmx.quantize_mxfp4_ue8m0_numpy(u_t.to(torch.float32).cpu().numpy())
                            d_q, d_s = pmx.quantize_mxfp4_ue8m0_numpy(d_t.to(torch.float32).cpu().numpy())
                            put_slab_slice(slab, layout["gate_q4_off"], g_q.tobytes(), q4_gi_b, f"{hp}.e{e}.gate_q4")
                            put_slab_slice(slab, layout["gate_sc_off"], g_s.tobytes(), sc_gi_b, f"{hp}.e{e}.gate_sc")
                            put_slab_slice(slab, layout["up_q4_off"], u_q.tobytes(), q4_gi_b, f"{hp}.e{e}.up_q4")
                            put_slab_slice(slab, layout["up_sc_off"], u_s.tobytes(), sc_gi_b, f"{hp}.e{e}.up_sc")
                            put_slab_slice(slab, layout["down_q4_off"], d_q.tobytes(), q4_dn_b, f"{hp}.e{e}.down_q4")
                            put_slab_slice(slab, layout["down_sc_off"], d_s.tobytes(), sc_dn_b, f"{hp}.e{e}.down_sc")
                            assert len(slab) == layout["slab_bytes"]
                            opme_f.write(slab)
            clear_handles()
    finally:
        if opme_f is not None:
            opme_f.close()

    meta = build_afmoe_metadata(
        cfg,
        name=name or ckpt_dir.name,
        expert_format=expert_format,
        exl3_bits_x2=exl3_bits_x2,
    )
    wr.write(str(out_jane), meta, magic=po.JANE_MAGIC)
    elapsed = time.perf_counter() - t0
    return {
        "jane_path": str(out_jane),
        "opme_path": str(out_opme) if n_moe > 0 else "",
        "expert_format": expert_format,
        "exl3_bits_x2": exl3_bits_x2,
        "elapsed_s": elapsed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack Arcee AFMoE checkpoint into .jane backbone + .opme tiered expert pack.")
    ap.add_argument("--ckpt-dir", required=True, type=Path, help="HF checkpoint directory containing config.json")
    ap.add_argument("--out", required=True, type=Path, help="Output backbone .jane path")
    ap.add_argument("--opme-out", type=Path, default=None, help="Output .opme path (default: <out>.opme)")
    ap.add_argument("--expert-format", choices=("auto", "exl3", "mxfp4"), default="auto")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    res = pack_afmoe_checkpoint(
        args.ckpt_dir,
        args.out,
        args.opme_out,
        expert_format=args.expert_format,
        device_str=args.device,
        name=args.name,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
