#!/usr/bin/env python3
"""Phylotic `.jane` v2 Container Packer for `Muse-Glimmer-1.5-30B-assistant` (`DFlash-2`, `B=16`).

Supports BOTH official HuggingFace drafter checkpoints with zero PyTorch requirement (optional CUDA torch):
  1. ModelOpt NVFP4 (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, 153 tensors, `1.742 GiB`):
     - 100% lossless zero-repack passthrough of `weight` (U8 E2M1x2), `weight_scale` (F8_E4M3),
       and `weight_scale_2` (FP32 `amax / 2688.0` numerator) into exact `dflash2_drafter.cuh` layouts.
     - Fuses `[q_proj, k_proj, v_proj] -> self_attn.qkv` and `[mlp.gate_proj, mlp.up_proj] -> mlp.gate_up`
       while asserting bit-identical `weight_scale_2` across each fused group (fails loud if violated!).
  2. BF16 (`meta-models/Muse-Glimmer-1.5-30B-assistant`, 81 tensors, `5.164 GiB`):
     - Quantizes `fc`, fused `[Q, K, V]`, `o_proj`, fused `[Gate, Up]`, and `down_proj` to canonical `NVFP4_UE4M3_G16`.

Canonical DFlash-2 `.jane` v2 Contract (`schema_version=2`, `arch_family="muse_dflash2"`, `JANEv001`):
  - ALL RMSNorms in DFlash-2 are **STANDARD `w` FP32 (NO `+1.0`!)**:
    `hidden_norm.weight`, `final_norm.weight` (from HF `norm.weight`),
    `layers.{l}.{input_layernorm,post_attention_layernorm}.weight`,
    `layers.{l}.self_attn.{q_norm,k_norm}.weight` (weighted QK-Norm `[D]`).
  - NVFP4 linears: `fc.{q4,s1,s2}`, `layers.{l}.self_attn.qkv.{q4,s1,s2}`, `layers.{l}.self_attn.o_proj.{q4,s1,s2}`,
    `layers.{l}.mlp.gate_up.{q4,s1,s2}`, `layers.{l}.mlp.down_proj.{q4,s1,s2}`.
  - BF16 dynamic convs: `layers.{l}.{attention_conv,mlp_conv}.base_kernel` (`[2, 2, H]`),
    `layers.{l}.{attention_conv,mlp_conv}.kernel_projection` (`[4*(H/conv_group_size), H]`).
  - BF16 bilinear `CandidateSelector`: `candidate_selector.hidden_projection` (`[R, H]`),
    `candidate_selector.predecessor_codebook` (`[V, R]`), `candidate_selector.successor_codebook` (`[V, R]`).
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


def _parse_dflash2_config(
    ckpt_dir: Path,
    n_layers_det: int,
    h_dim: int,
    i_dim: int,
    v_dim: int,
    q_heads_det: int,
    kv_heads_det: int,
    head_dim_det: int,
    n_taps_det: int,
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
    swa_window = int(cfg.get("sliding_window", 2048))
    rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-5))

    rp = cfg.get("rope_parameters", {})
    if isinstance(rp, dict) and "rope_theta" in rp:
        rope_theta = float(rp["rope_theta"])
    else:
        rope_theta = float(cfg.get("rope_theta", 500000.0))

    block_size = int(dc.get("block_size", 16))
    mask_token_id = int(dc.get("mask_token_id", 201818))
    raw_taps = dc.get("target_layer_ids")
    if isinstance(raw_taps, list) and len(raw_taps) > 0:
        target_layer_ids = [int(x) for x in raw_taps]
    else:
        target_layer_ids = [1, 13, 25, 37, 49] if n_taps_det == 5 else list(range(n_taps_det))

    conv_kernel_size = int(dc.get("conv_kernel_size", 2))
    conv_group_size = int(dc.get("conv_group_size", hidden_size // max(conv_groups_det, 1)))
    selector_rank = int(dc.get("selector_rank", sel_rank_det))
    selector_top_k = int(dc.get("selector_top_k", 16))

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
        "target_layer_ids": target_layer_ids,
        "conv_kernel_size": conv_kernel_size,
        "conv_group_size": conv_group_size,
        "selector_rank": selector_rank,
        "selector_top_k": selector_top_k,
    }


def pack_muse_dflash2_checkpoint(
    ckpt_dir: Path,
    out_path: Path,
    *,
    model_name: str = "Muse-Glimmer-1.5-30B-DFlash2",
    device_str: str = "cpu",
    magic: bytes = po.JANE_MAGIC,
) -> dict[str, Any]:
    """Converts `Muse-Glimmer-1.5-30B-NVFP4-assistant` (or BF16 `-assistant`) to canonical DFlash-2 `.jane` v2."""
    assert magic in po.VALID_MAGICS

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

        _, kp_sh, _ = rd.info(f"{pfx}layers.0.attention_conv.kernel_projection.weight")
        assert int(kp_sh[0]) % 4 == 0, f"conv kernel_projection rows {kp_sh[0]} not divisible by 4"
        conv_groups = int(kp_sh[0]) // 4

        _, cb_sh, _ = rd.info(f"{pfx}candidate_selector.predecessor_codebook")
        v_dim, sel_rank = int(cb_sh[0]), int(cb_sh[1])

        cfg = _parse_dflash2_config(
            ckpt_dir,
            n_layers_det=n_layers,
            h_dim=h_dim,
            i_dim=i_dim,
            v_dim=v_dim,
            q_heads_det=q_heads,
            kv_heads_det=kv_heads,
            head_dim_det=head_dim,
            n_taps_det=n_taps,
            conv_groups_det=conv_groups,
            sel_rank_det=sel_rank,
        )
        if cfg["n_layers"] != n_layers or cfg["hidden_size"] != h_dim or cfg["intermediate_size"] != i_dim:
            raise ValueError(f"DFlash-2 config vs tensor shape mismatch: cfg={cfg} vs det=({n_layers},{h_dim},{i_dim})")
        if len(cfg["target_layer_ids"]) != n_taps:
            raise ValueError(
                f"len(target_layer_ids)={len(cfg['target_layer_ids'])} != fc tap count {n_taps}"
            )
        if cfg["conv_kernel_size"] != 2:
            raise ValueError(f"Expected conv_kernel_size=2, got {cfg['conv_kernel_size']}")
        if h_dim // cfg["conv_group_size"] != conv_groups:
            raise ValueError(
                f"conv_group_size={cfg['conv_group_size']} implies {h_dim // cfg['conv_group_size']} groups, "
                f"but kernel_projection has {conv_groups}"
            )

        wr = po.OptcContainerWriter(stream_dir=out_path.parent if n_layers >= 4 else None)
        counts = {
            "nvfp4_passthrough": 0,
            "nvfp4_quantized": 0,
            "bf16": 0,
            "fp32_norm": 0,
            "skipped_aux": 0,
        }

        def add_fp32_norm(dst_name: str, src_key: str) -> None:
            # ALL DFlash-2 RMSNorms are STANDARD `w` (NO `+1.0`!)
            arr = np.ascontiguousarray(rd.read_f32(src_key), dtype=np.float32)
            wr.add(dst_name, po.FMT_FP32, list(arr.shape), arr.tobytes())
            counts["fp32_norm"] += 1

        def add_bf16_exact(dst_name: str, src_key: str) -> None:
            dtype, shape, raw = rd.read_raw(src_key)
            if dtype == "BF16":
                wr.add(dst_name, po.FMT_BF16, shape, raw)
            else:
                arr = rd.read_f32(src_key)
                wr.add(dst_name, po.FMT_BF16, list(arr.shape), pm._f32_to_bf16_bytes(arr))
            counts["bf16"] += 1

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

        def pack_single_nvfp4(dst_name: str, src_base: str) -> None:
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

        def pack_fused_nvfp4(dst_name: str, src_bases: list[str], context: str) -> None:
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
        pack_single_nvfp4("fc", f"{pfx}fc")
        add_fp32_norm("hidden_norm.weight", f"{pfx}hidden_norm.weight")
        add_fp32_norm("final_norm.weight", f"{pfx}norm.weight")

        # 2) Draft decoder layers (0..L-1)
        for li in range(n_layers):
            lp = f"{pfx}layers.{li}"
            op = f"layers.{li}"

            # Standard-w FP32 norms (NO +1.0!) + weighted QK-Norm
            add_fp32_norm(f"{op}.input_layernorm.weight", f"{lp}.input_layernorm.weight")
            add_fp32_norm(f"{op}.post_attention_layernorm.weight", f"{lp}.post_attention_layernorm.weight")
            add_fp32_norm(f"{op}.self_attn.q_norm.weight", f"{lp}.self_attn.q_norm.weight")
            add_fp32_norm(f"{op}.self_attn.k_norm.weight", f"{lp}.self_attn.k_norm.weight")

            # Fused `[Q, K, V]` + `o_proj` (NVFP4)
            pack_fused_nvfp4(
                f"{op}.self_attn.qkv",
                [f"{lp}.self_attn.q_proj", f"{lp}.self_attn.k_proj", f"{lp}.self_attn.v_proj"],
                context=f"DFlash2.L{li}.self_attn.qkv",
            )
            pack_single_nvfp4(f"{op}.self_attn.o_proj", f"{lp}.self_attn.o_proj")

            # Fused `[Gate, Up]` + `down_proj` (NVFP4)
            pack_fused_nvfp4(
                f"{op}.mlp.gate_up",
                [f"{lp}.mlp.gate_proj", f"{lp}.mlp.up_proj"],
                context=f"DFlash2.L{li}.mlp.gate_up",
            )
            pack_single_nvfp4(f"{op}.mlp.down_proj", f"{lp}.mlp.down_proj")

            # 2-tap grouped dynamic convolutions (BF16 exact)
            add_bf16_exact(f"{op}.attention_conv.base_kernel", f"{lp}.attention_conv.base_kernel")
            add_bf16_exact(f"{op}.attention_conv.kernel_projection", f"{lp}.attention_conv.kernel_projection.weight")
            add_bf16_exact(f"{op}.mlp_conv.base_kernel", f"{lp}.mlp_conv.base_kernel")
            add_bf16_exact(f"{op}.mlp_conv.kernel_projection", f"{lp}.mlp_conv.kernel_projection.weight")

        # 3) Bilinear CandidateSelector (BF16 exact)
        add_bf16_exact("candidate_selector.hidden_projection", f"{pfx}candidate_selector.hidden_projection.weight")
        add_bf16_exact("candidate_selector.predecessor_codebook", f"{pfx}candidate_selector.predecessor_codebook")
        add_bf16_exact("candidate_selector.successor_codebook", f"{pfx}candidate_selector.successor_codebook")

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
            raise ValueError(f"Unexpected unconsumed DFlash-2 keys ({len(unexpected)}): {unexpected[:10]}")

        meta = {
            "name": model_name,
            "arch": "muse_dflash2",
            "optc_version": 1,
            "schema_version": 2,
            "arch_family": "muse_dflash2",
            "source_format": "modelopt_nvfp4" if is_modelopt_nvfp4 else "bf16",
            "dense_fmt": "nvfp4",
            "dense_quant": po.FMT_NVFP4,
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
            "target_layer_ids": cfg["target_layer_ids"],
            "conv_kernel_size": cfg["conv_kernel_size"],
            "conv_group_size": cfg["conv_group_size"],
            "selector_rank": cfg["selector_rank"],
            "selector_top_k": cfg["selector_top_k"],
            "counts": counts,
        }
        wr.write(out_path, meta, magic=magic)
        elapsed = time.perf_counter() - t0
        print(
            f"[PACK_DFLASH2] Packed {model_name} ({n_layers}L, src={meta['source_format']}, "
            f"B={cfg['block_size']}, taps={cfg['target_layer_ids']}) -> {out_path} in {elapsed:.2f}s | {counts}",
            flush=True,
        )
        return {"path": str(out_path), "meta": meta, "counts": counts}
    finally:
        rd.close()


def run_self_test() -> None:
    """Pure-CPU self-test covering ModelOpt NVFP4 passthrough, Lock #1 s2 mismatch fail-loud,
    standard-w FP32 norm polarity (NO +1.0!), BF16->NVFP4 quantization, and .jane v2 roundtrip.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261220)
    L, H, I, V = 2, 256, 512, 512
    Hq, Hkv, D = 4, 2, 128
    Cq, Ckv = Hq * D, Hkv * D
    taps = [0, 1, 2, 3]
    n_taps = len(taps)
    conv_g = 16
    kp_rows = 4 * (H // conv_g)  # 64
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
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "vocab_size": V,
        "sliding_window": 16,
        "is_causal": False,
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 505,
            "target_layer_ids": taps,
            "conv_kernel_size": 2,
            "conv_group_size": conv_g,
            "selector_rank": sel_r,
            "selector_top_k": 16,
        },
    }

    def mk_nvfp4_group(mats: list[np.ndarray]) -> list[tuple[bytes, bytes, bytes]]:
        cat = np.concatenate(mats, axis=0)
        q4_all, s1_all, s2_all = pm.pack_nvfp4_2d_numpy(cat)
        out_tot, in_k = cat.shape
        q4_u8 = np.frombuffer(q4_all, dtype=np.uint8).reshape(out_tot, in_k // 2)
        s1_u8 = np.frombuffer(s1_all, dtype=np.uint8).reshape(out_tot, in_k // 16)
        out = []
        r = 0
        for m in mats:
            nr = m.shape[0]
            out.append((
                np.ascontiguousarray(q4_u8[r : r + nr]).tobytes(),
                np.ascontiguousarray(s1_u8[r : r + nr]).tobytes(),
                s2_all,
            ))
            r += nr
        return out

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # ---- Test 1: ModelOpt NVFP4-assistant lossless passthrough ----
        nv_dir = td_p / "dflash2_nvfp4_mock"
        nv_dir.mkdir()
        (nv_dir / "config.json").write_text(json.dumps(cfg_obj), encoding="utf-8")

        st_nv: dict[str, tuple[str, list[int], bytes]] = {}
        fc_w = rng.standard_normal((H, n_taps * H)).astype(np.float32) * 0.04
        fc_q4, fc_s1, fc_s2 = pm.pack_nvfp4_2d_numpy(fc_w)
        st_nv["fc.weight"] = ("U8", [H, (n_taps * H) // 2], fc_q4)
        st_nv["fc.weight_scale"] = ("F8_E4M3", [H, (n_taps * H) // 16], fc_s1)
        st_nv["fc.weight_scale_2"] = ("F32", [], fc_s2)

        hnorm_raw = pm._f32_to_bf16_bytes(rng.uniform(0.1, 0.8, size=(H,)).astype(np.float32))
        fnorm_raw = pm._f32_to_bf16_bytes(rng.uniform(0.2, 0.9, size=(H,)).astype(np.float32))
        ref_hnorm_f32 = pm._bf16_bytes_to_f32(hnorm_raw, [H])
        ref_fnorm_f32 = pm._bf16_bytes_to_f32(fnorm_raw, [H])
        st_nv["hidden_norm.weight"] = ("BF16", [H], hnorm_raw)
        st_nv["norm.weight"] = ("BF16", [H], fnorm_raw)

        st_nv["candidate_selector.hidden_projection.weight"] = ("BF16", [sel_r, H], pm._f32_to_bf16_bytes(rng.standard_normal((sel_r, H)).astype(np.float32) * 0.04))
        st_nv["candidate_selector.predecessor_codebook"] = ("BF16", [V, sel_r], pm._f32_to_bf16_bytes(rng.standard_normal((V, sel_r)).astype(np.float32) * 0.04))
        st_nv["candidate_selector.successor_codebook"] = ("BF16", [V, sel_r], pm._f32_to_bf16_bytes(rng.standard_normal((V, sel_r)).astype(np.float32) * 0.04))

        ref_l0_qkv_deq = None
        ref_l0_qnorm_f32 = None
        for li in range(L):
            lp = f"layers.{li}"
            st_nv[f"{lp}.input_layernorm.weight"] = ("BF16", [H], pm._f32_to_bf16_bytes(rng.uniform(0.02, 0.5, size=(H,)).astype(np.float32)))
            st_nv[f"{lp}.post_attention_layernorm.weight"] = ("BF16", [H], pm._f32_to_bf16_bytes(rng.uniform(0.2, 0.6, size=(H,)).astype(np.float32)))
            qn_raw = pm._f32_to_bf16_bytes(rng.uniform(0.8, 1.5, size=(D,)).astype(np.float32))
            if li == 0:
                ref_l0_qnorm_f32 = pm._bf16_bytes_to_f32(qn_raw, [D])
            st_nv[f"{lp}.self_attn.q_norm.weight"] = ("BF16", [D], qn_raw)
            st_nv[f"{lp}.self_attn.k_norm.weight"] = ("BF16", [D], pm._f32_to_bf16_bytes(rng.uniform(0.8, 1.5, size=(D,)).astype(np.float32)))

            wq = rng.standard_normal((Cq, H)).astype(np.float32) * 0.04
            wk = rng.standard_normal((Ckv, H)).astype(np.float32) * 0.04
            wv = rng.standard_normal((Ckv, H)).astype(np.float32) * 0.04
            wo = rng.standard_normal((H, Cq)).astype(np.float32) * 0.04
            pqkv = mk_nvfp4_group([wq, wk, wv])
            for proj, (pq4, ps1, ps2), nr in zip(("q_proj", "k_proj", "v_proj"), pqkv, (Cq, Ckv, Ckv)):
                st_nv[f"{lp}.self_attn.{proj}.weight"] = ("U8", [nr, H // 2], pq4)
                st_nv[f"{lp}.self_attn.{proj}.weight_scale"] = ("F8_E4M3", [nr, H // 16], ps1)
                st_nv[f"{lp}.self_attn.{proj}.weight_scale_2"] = ("F32", [], ps2)
            if li == 0:
                ref_l0_qkv_deq = np.concatenate(
                    [pm.dequant_nvfp4_2d_numpy(pq4, ps1, ps2, nr, H) for (pq4, ps1, ps2), nr in zip(pqkv, (Cq, Ckv, Ckv))],
                    axis=0,
                )
            oq4, os1, os2 = pm.pack_nvfp4_2d_numpy(wo)
            st_nv[f"{lp}.self_attn.o_proj.weight"] = ("U8", [H, Cq // 2], oq4)
            st_nv[f"{lp}.self_attn.o_proj.weight_scale"] = ("F8_E4M3", [H, Cq // 16], os1)
            st_nv[f"{lp}.self_attn.o_proj.weight_scale_2"] = ("F32", [], os2)

            mg = rng.standard_normal((I, H)).astype(np.float32) * 0.04
            mu = rng.standard_normal((I, H)).astype(np.float32) * 0.04
            md = rng.standard_normal((H, I)).astype(np.float32) * 0.04
            pgu = mk_nvfp4_group([mg, mu])
            for proj, (pq4, ps1, ps2) in zip(("gate_proj", "up_proj"), pgu):
                st_nv[f"{lp}.mlp.{proj}.weight"] = ("U8", [I, H // 2], pq4)
                st_nv[f"{lp}.mlp.{proj}.weight_scale"] = ("F8_E4M3", [I, H // 16], ps1)
                st_nv[f"{lp}.mlp.{proj}.weight_scale_2"] = ("F32", [], ps2)
            dq4, ds1, ds2 = pm.pack_nvfp4_2d_numpy(md)
            st_nv[f"{lp}.mlp.down_proj.weight"] = ("U8", [H, I // 2], dq4)
            st_nv[f"{lp}.mlp.down_proj.weight_scale"] = ("F8_E4M3", [H, I // 16], ds1)
            st_nv[f"{lp}.mlp.down_proj.weight_scale_2"] = ("F32", [], ds2)

            for conv_nm in ("attention_conv", "mlp_conv"):
                st_nv[f"{lp}.{conv_nm}.base_kernel"] = ("BF16", [2, 2, H], pm._f32_to_bf16_bytes(rng.standard_normal((2, 2, H)).astype(np.float32) * 0.1))
                st_nv[f"{lp}.{conv_nm}.kernel_projection.weight"] = ("BF16", [kp_rows, H], pm._f32_to_bf16_bytes(rng.standard_normal((kp_rows, H)).astype(np.float32) * 0.04))

        pm.write_raw_safetensors(nv_dir / "model.safetensors", st_nv)
        out_nv = td_p / "dflash2_nvfp4.jane"
        pack_muse_dflash2_checkpoint(nv_dir, out_nv)
        meta, tens = pm._read_jane_tensors(out_nv)
        assert meta["schema_version"] == 2 and meta["arch_family"] == "muse_dflash2"
        assert meta["source_format"] == "modelopt_nvfp4"
        assert meta["n_layers"] == L and meta["block_size"] == 16 and meta["mask_token_id"] == 505
        assert meta["target_layer_ids"] == taps and meta["conv_kernel_size"] == 2 and meta["conv_group_size"] == conv_g
        assert meta["selector_rank"] == sel_r and meta["selector_top_k"] == 16
        assert len(tens) == 8 + 20 * L

        # Verify 0.000000 bit-exact passthrough dequant parity on fused qkv
        got_qkv_deq = pm.dequant_nvfp4_2d_numpy(
            tens["layers.0.self_attn.qkv.q4"][2],
            tens["layers.0.self_attn.qkv.s1"][2],
            tens["layers.0.self_attn.qkv.s2"][2],
            Cq + 2 * Ckv,
            H,
        )
        assert np.array_equal(got_qkv_deq, ref_l0_qkv_deq), "ModelOpt NVFP4 qkv passthrough NOT bit-exact!"

        # Verify ALL DFlash-2 norms are STANDARD w (NO +1.0!)
        assert np.array_equal(np.frombuffer(tens["hidden_norm.weight"][2], dtype=np.float32), ref_hnorm_f32)
        assert np.array_equal(np.frombuffer(tens["final_norm.weight"][2], dtype=np.float32), ref_fnorm_f32)
        assert np.array_equal(np.frombuffer(tens["layers.0.self_attn.q_norm.weight"][2], dtype=np.float32), ref_l0_qnorm_f32)

        # ---- Test 2: Lock #1 fail-loud on mismatched s2 across [q,k,v] AND across [gate,up] ----
        for bad_key in ("layers.0.self_attn.k_proj.weight_scale_2", "layers.0.mlp.up_proj.weight_scale_2"):
            st_bad = dict(st_nv)
            bad_s2 = np.frombuffer(st_nv[bad_key][2], dtype=np.float32).copy()
            bad_s2[0] = np.float32(float(bad_s2[0]) * 1.002)
            st_bad[bad_key] = ("F32", [], bad_s2.tobytes())
            pm.write_raw_safetensors(nv_dir / "model.safetensors", st_bad)
            threw = False
            try:
                pack_muse_dflash2_checkpoint(nv_dir, td_p / "must_fail.jane")
            except ValueError as e:
                threw = "non-identical weight_scale_2" in str(e)
            assert threw, f"Mismatched weight_scale_2 on {bad_key} did NOT fail loud!"

        # ---- Test 3: BF16-assistant -> NVFP4 .jane v2 ----
        bf_dir = td_p / "dflash2_bf16_mock"
        bf_dir.mkdir()
        (bf_dir / "config.json").write_text(json.dumps(cfg_obj), encoding="utf-8")
        st_bf: dict[str, tuple[str, list[int], bytes]] = {
            "fc.weight": ("BF16", [H, n_taps * H], pm._f32_to_bf16_bytes(fc_w)),
            "hidden_norm.weight": ("BF16", [H], hnorm_raw),
            "norm.weight": ("BF16", [H], fnorm_raw),
            "candidate_selector.hidden_projection.weight": st_nv["candidate_selector.hidden_projection.weight"],
            "candidate_selector.predecessor_codebook": st_nv["candidate_selector.predecessor_codebook"],
            "candidate_selector.successor_codebook": st_nv["candidate_selector.successor_codebook"],
        }
        for li in range(L):
            lp = f"layers.{li}"
            for k_copy in (
                f"{lp}.input_layernorm.weight",
                f"{lp}.post_attention_layernorm.weight",
                f"{lp}.self_attn.q_norm.weight",
                f"{lp}.self_attn.k_norm.weight",
                f"{lp}.attention_conv.base_kernel",
                f"{lp}.attention_conv.kernel_projection.weight",
                f"{lp}.mlp_conv.base_kernel",
                f"{lp}.mlp_conv.kernel_projection.weight",
            ):
                st_bf[k_copy] = st_nv[k_copy]
            for proj, nr, nc in (
                ("self_attn.q_proj", Cq, H),
                ("self_attn.k_proj", Ckv, H),
                ("self_attn.v_proj", Ckv, H),
                ("self_attn.o_proj", H, Cq),
                ("mlp.gate_proj", I, H),
                ("mlp.up_proj", I, H),
                ("mlp.down_proj", H, I),
            ):
                st_bf[f"{lp}.{proj}.weight"] = ("BF16", [nr, nc], pm._f32_to_bf16_bytes(rng.standard_normal((nr, nc)).astype(np.float32) * 0.04))
        pm.write_raw_safetensors(bf_dir / "model.safetensors", st_bf)

        out_bf = td_p / "dflash2_bf16.jane"
        pack_muse_dflash2_checkpoint(bf_dir, out_bf)
        meta_bf, tens_bf = pm._read_jane_tensors(out_bf)
        assert meta_bf["source_format"] == "bf16" and len(tens_bf) == 8 + 20 * L
        fc_deq = pm.dequant_nvfp4_2d_numpy(tens_bf["fc.q4"][2], tens_bf["fc.s1"][2], tens_bf["fc.s2"][2], H, n_taps * H)
        cos = float(np.dot(fc_deq.ravel(), fc_w.ravel()) / (np.linalg.norm(fc_deq) * np.linalg.norm(fc_w) + 1e-12))
        assert cos > 0.99, f"BF16->NVFP4 fc cosine too low: {cos}"

    print(
        f"[PASS] pack_muse_dflash2.py self-test OK in {time.perf_counter() - t0:.2f}s "
        f"(ModelOpt NVFP4 0-loss passthrough + Lock #1 fail-loud + standard-w FP32 norms + BF16->NVFP4 cos={cos:.5f})",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack Muse-Glimmer DFlash-2 assistant (ModelOpt NVFP4 or BF16) to .jane v2")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU ModelOpt NVFP4 + BF16 roundtrip self-test")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Input HF assistant checkpoint directory")
    ap.add_argument("--out", type=Path, default=None, help="Output .jane container path")
    ap.add_argument("--name", default="Muse-Glimmer-1.5-30B-DFlash2", help="Display name in v2 metadata")
    ap.add_argument("--device", default="cpu", help="Quantization device for BF16 checkpoints (cpu or cuda)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if args.ckpt_dir is None or args.out is None:
        ap.print_help()
        return 2
    pack_muse_dflash2_checkpoint(args.ckpt_dir, args.out, model_name=args.name, device_str=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
