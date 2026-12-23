#!/usr/bin/env python3
"""Deterministic pure-NumPy 4-layer `nemochonk_mini.jane` + `nemochonk_mini_dflash2.jane` generator.

Generates lightweight `.jane` v2 containers (`JANEv001`, `schema_version=2`) with ZERO PyTorch dependency
for L2 CI / GPU smoke tests of `NemoChonkRunner` + `DFlash-2` `SPEC_WHILE`:
  1. Target (`arch_family="nemochonk_latent_moe"`, `hybrid_layer_pattern="M-*EM-*E"`):
     - 4 layers: `2` GDP (`P=3`, `2Q/2V`, `dk=128, dv=64, conv_k=4`) + `2` Sparse MQA (`2Q/1KV, HD=256`, DSA `4H, HD=128, topk=16`)
     - FFN mix: `2` Dense (`512`, clamped ReLU^2) + `2` Shortcut Latent-MoE (`E=16, top-4, latent=128, inter=256`)
     - `H=256`, `V=512`, `hc_count=3`, `EXL3_MUL1 (10)` + `FP16 (11)` + `BF16 (0)` + `FP32 (1)`
     - Exercises 2.0, 2.5, and 3.0 bpw EXL3 bitrates with every K & N divisible by 128 (`had_128`-aligned).
     - `lm_head.svh` zeros control/non-ASCII/special token rows (`0..31`, `127..255`, `504..511`) so synthetic
       generation produces valid UTF-8 with zero premature EOS and healthy logit spread.
  2. Companion Mini DFlash-2 Drafter (`arch_family="nemochonk_dflash2"`):
     - 2 layers (`L0=SWA-16` with RoPE `theta=10000`, `L1=FULL` with `no_rope_layers=[1]`),
       `H=256, I=512, V=512, 4Q/2KV HD=128, B=16, K_conv=4, G_sz=16, R=32, top_k=32, taps=[0,1,2,3], mask=505`.
"""
from __future__ import annotations

import argparse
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


def _make_exl3_triplet(
    rng: np.random.Generator,
    k_dim: int,
    n_dim: int,
    bits_x2: int,
    scale: float,
    svh_row_mask: np.ndarray | None = None,
) -> tuple[bytes, bytes, bytes]:
    """Generates a well-conditioned synthetic EXL3 `mul1` triplet `(trellis, suh, svh)`."""
    assert k_dim % 128 == 0 and n_dim % 128 == 0, f"EXL3 had_128 requires K,N%128==0, got ({k_dim},{n_dim})"
    tr = rng.integers(-32768, 32768, size=(k_dim // 16, n_dim // 16, 8 * bits_x2), dtype=np.int16)
    su_signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(k_dim,))
    sv_signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n_dim,))
    # Magnitude scaled so Hadamard-decoded W = diag(svh) H_N Q H_K diag(suh) has std ~ scale / sqrt(K)
    suh = (su_signs * np.float32(1.0 / np.sqrt(float(k_dim)))).astype(np.float16)
    svh_f32 = sv_signs * np.float32(scale) * rng.uniform(0.75, 1.25, size=(n_dim,)).astype(np.float32)
    if svh_row_mask is not None:
        svh_f32 = svh_f32 * svh_row_mask.astype(np.float32)
    svh = svh_f32.astype(np.float16)
    return tr.tobytes(), suh.tobytes(), svh.tobytes()


def generate_mini_nemochonk_jane(
    out_path: Path,
    *,
    seed: int = 20261223,
    magic: bytes = po.JANE_MAGIC,
    verify: bool = False,
) -> dict[str, Any]:
    """Generates deterministic 4-layer EXL3 `nemochonk_mini.jane` container."""
    assert magic in po.VALID_MAGICS
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    pattern = "M-*EM-*E"
    blocks = pne.parse_hybrid_layer_pattern(pattern)
    n_layers = len(blocks)  # 4
    H = 256
    V = 512
    D_dense = 512
    E = 16
    top_k = 4
    L_dim = 128
    I_moe = 256
    gdp_h, gdp_dk, gdp_dv, gdp_p = 2, 128, 64, 3
    qsa_hq, qsa_hkv, qsa_d = 2, 1, 256
    idx_h, idx_d, idx_budget = 4, 128, 16
    hc_count = 3
    mask_token_id = 505

    wr = po.OptcContainerWriter()
    counts = {"exl3_dense": 0, "exl3_moe_bank": 0, "fp16": 0, "bf16": 0, "fp32": 0}

    def add_fp32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        wr.add(name, po.FMT_FP32, list(a.shape), a.tobytes())
        counts["fp32"] += 1

    def add_fp16(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float16)
        wr.add(name, pne.FMT_FP16, list(a.shape), a.tobytes())
        counts["fp16"] += 1

    def add_bf16(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        wr.add(name, po.FMT_BF16, list(a.shape), pm._f32_to_bf16_bytes(a))
        counts["bf16"] += 1

    def add_exl3(base: str, k_dim: int, n_dim: int, bits_x2: int, scale: float = 0.08,
                 svh_mask: np.ndarray | None = None) -> None:
        tr_b, su_b, sv_b = _make_exl3_triplet(rng, k_dim, n_dim, bits_x2, scale, svh_mask)
        wr.add(f"{base}.trellis", pne.FMT_EXL3_MUL1, [k_dim // 16, n_dim // 16, 8 * bits_x2], tr_b)
        wr.add(f"{base}.suh", pne.FMT_FP16, [k_dim], su_b)
        wr.add(f"{base}.svh", pne.FMT_FP16, [n_dim], sv_b)
        counts["exl3_dense"] += 1

    def add_exl3_bank(base: str, k_dim: int, n_dim: int, bits_x2: int, scale: float = 0.06) -> None:
        t_parts: list[bytes] = []
        u_parts: list[bytes] = []
        v_parts: list[bytes] = []
        for _ in range(E):
            tb, ub, vb = _make_exl3_triplet(rng, k_dim, n_dim, bits_x2, scale)
            t_parts.append(tb)
            u_parts.append(ub)
            v_parts.append(vb)
        wr.add(f"{base}.trellis", pne.FMT_EXL3_MUL1, [E, k_dim // 16, n_dim // 16, 8 * bits_x2], b"".join(t_parts))
        wr.add(f"{base}.suh", pne.FMT_FP16, [E, k_dim], b"".join(u_parts))
        wr.add(f"{base}.svh", pne.FMT_FP16, [E, n_dim], b"".join(v_parts))
        counts["exl3_moe_bank"] += 1

    # 1) Top-level text weights
    add_bf16("embed_tokens.weight", rng.standard_normal((V, H)).astype(np.float32) * 0.18)
    add_fp32("wide_residual_readout.read_logit", np.array([0.0, 0.0, 0.0], dtype=np.float32))
    add_fp32("final_norm.weight", np.ones((H,), dtype=np.float32))

    # Active printable ASCII (32..126) + ASCII merges (256..503); zero control/non-ASCII/specials
    lm_mask = np.zeros((V,), dtype=np.float32)
    lm_mask[32:127] = 1.0
    lm_mask[256:504] = 1.0
    add_exl3("lm_head", H, V, bits_x2=6, scale=0.45, svh_mask=lm_mask)

    q_dim_gdp = gdp_h * gdp_dk           # 256
    k_dim_gdp = gdp_h * gdp_dk * gdp_p   # 768
    v_dim_gdp = gdp_h * gdp_dv * gdp_p   # 384
    o_dim_gdp = gdp_h * gdp_dv           # 128
    conv_c = q_dim_gdp + k_dim_gdp + v_dim_gdp  # 1408

    # 2) 4 Hybrid Decoder Blocks
    for blk in blocks:
        li = blk["block_idx"]
        op = f"layers.{li}"

        add_fp32(f"{op}.attention_norm.weight", np.ones((H,), dtype=np.float32) + rng.standard_normal((H,)).astype(np.float32) * 0.02)
        add_fp32(f"{op}.attention_connection.reader.read_logit", rng.standard_normal((hc_count,)).astype(np.float32) * 0.1)
        add_fp32(f"{op}.attention_connection.writer.retention_logit", rng.standard_normal((hc_count,)).astype(np.float32) * 0.1)
        add_fp32(f"{op}.attention_connection.writer.write_logit", rng.standard_normal((hc_count,)).astype(np.float32) * 0.1)

        if blk["mixer_type"] == "gdp":
            add_exl3(f"{op}.mixer.q_proj", H, q_dim_gdp, bits_x2=6, scale=0.06)
            add_exl3(f"{op}.mixer.k_proj", H, k_dim_gdp, bits_x2=6, scale=0.06)
            add_exl3(f"{op}.mixer.v_proj", H, v_dim_gdp, bits_x2=6, scale=0.06)
            add_exl3(f"{op}.mixer.o_gate_proj", H, o_dim_gdp, bits_x2=6, scale=0.06)
            add_exl3(f"{op}.mixer.o_proj", o_dim_gdp, H, bits_x2=6, scale=0.06)
            add_fp16(f"{op}.mixer.beta_proj.weight", rng.standard_normal((gdp_h * gdp_p, H)).astype(np.float32) * 0.04)
            add_fp16(f"{op}.mixer.decay_proj.weight", rng.standard_normal((gdp_h, H)).astype(np.float32) * 0.04)
            conv_w = np.zeros((conv_c, 1, 4), dtype=np.float32)
            conv_w[:, 0, 3] = 0.85
            conv_w += rng.standard_normal((conv_c, 1, 4)).astype(np.float32) * 0.05
            add_bf16(f"{op}.mixer.conv1d.weight", conv_w)
            add_fp32(f"{op}.mixer.A_log", rng.uniform(-1.5, 0.5, size=(gdp_h,)).astype(np.float32))
            add_fp32(f"{op}.mixer.dt_bias", rng.uniform(-0.5, 0.5, size=(gdp_h,)).astype(np.float32))
            add_fp32(f"{op}.mixer.o_norm.weight", np.ones((o_dim_gdp,), dtype=np.float32))
        else:
            add_exl3(f"{op}.mixer.q_proj", H, qsa_hq * qsa_d, bits_x2=6, scale=0.06)
            add_exl3(f"{op}.mixer.k_proj", H, qsa_hkv * qsa_d, bits_x2=6, scale=0.06)
            add_exl3(f"{op}.mixer.v_proj", H, qsa_hkv * qsa_d, bits_x2=6, scale=0.06)
            add_exl3(f"{op}.mixer.o_proj", qsa_hq * qsa_d, H, bits_x2=6, scale=0.06)
            add_fp16(f"{op}.mixer.indexer_wq_b.weight", rng.standard_normal((idx_h * idx_d, H)).astype(np.float32) * 0.04)
            add_fp16(f"{op}.mixer.indexer_wk.weight", rng.standard_normal((idx_d, H)).astype(np.float32) * 0.04)
            add_fp16(f"{op}.mixer.indexer_weights_proj.weight", rng.standard_normal((idx_h, H)).astype(np.float32) * 0.04)
            add_fp32(f"{op}.mixer.indexer_q_input_norm.weight", np.ones((H,), dtype=np.float32))
            add_fp32(f"{op}.mixer.indexer_q_input_norm.bias", np.zeros((H,), dtype=np.float32))
            add_fp32(f"{op}.mixer.indexer_k_norm.weight", np.ones((idx_d,), dtype=np.float32))
            add_fp32(f"{op}.mixer.indexer_k_norm.bias", np.zeros((idx_d,), dtype=np.float32))

        if blk["ffn_type"] == "dense":
            add_fp32(f"{op}.ffn_norm.weight", np.ones((H,), dtype=np.float32))
            add_fp32(f"{op}.ffn_connection.reader.read_logit", rng.standard_normal((hc_count,)).astype(np.float32) * 0.1)
            add_fp32(f"{op}.ffn_connection.writer.retention_logit", rng.standard_normal((hc_count,)).astype(np.float32) * 0.1)
            add_fp32(f"{op}.ffn_connection.writer.write_logit", rng.standard_normal((hc_count,)).astype(np.float32) * 0.1)
            add_exl3(f"{op}.ffn.w1", H, D_dense, bits_x2=6, scale=0.06)
            add_exl3(f"{op}.ffn.w2", D_dense, H, bits_x2=6, scale=0.06)
        elif blk["ffn_type"] == "moe":
            add_fp32(f"{op}.ffn_norm.weight", np.ones((H,), dtype=np.float32))
            add_fp32(f"{op}.ffn_connection.reader.read_logit", rng.standard_normal((hc_count,)).astype(np.float32) * 0.1)
            add_fp32(f"{op}.ffn_connection.writer.retention_logit", rng.standard_normal((hc_count,)).astype(np.float32) * 0.1)
            add_fp32(f"{op}.ffn_connection.writer.write_logit", rng.standard_normal((hc_count,)).astype(np.float32) * 0.1)
            add_fp32(f"{op}.ffn.shortcut_moe_reader.read_logit", rng.standard_normal((hc_count,)).astype(np.float32) * 0.1)
            add_fp32(f"{op}.ffn.shortcut_moe_pre_norm.weight", np.ones((H,), dtype=np.float32))
            add_fp32(f"{op}.ffn.routed_expert_norm.weight", np.ones((L_dim,), dtype=np.float32))
            add_fp32(f"{op}.ffn.router_biases", rng.standard_normal((E,)).astype(np.float32) * 0.05)
            add_fp16(f"{op}.ffn.gate.weight", rng.standard_normal((E, H)).astype(np.float32) * 0.05)
            add_exl3(f"{op}.ffn.shared_w1", H, I_moe, bits_x2=6, scale=0.06)
            add_exl3(f"{op}.ffn.shared_w2", I_moe, H, bits_x2=6, scale=0.06)
            add_exl3(f"{op}.ffn.routed_expert_down_proj", H, L_dim, bits_x2=5, scale=0.06)
            add_exl3(f"{op}.ffn.routed_expert_up_proj", L_dim, H, bits_x2=5, scale=0.06)
            exp_bits_x2 = 5 if li == 1 else 4  # L1=2.5 bpw, L3=2.0 bpw
            add_exl3_bank(f"{op}.ffn.experts_w1", L_dim, I_moe, bits_x2=exp_bits_x2, scale=0.05)
            add_exl3_bank(f"{op}.ffn.experts_w2", I_moe, L_dim, bits_x2=exp_bits_x2, scale=0.05)

    model_shape_v2 = pne.build_nemochonk_v2_model_shape_meta(
        name="NemoChonk-Nano-Mini-4L",
        hybrid_layer_pattern=pattern,
        hidden_size=H,
        vocab_size=V,
        hc_count=hc_count,
        n_experts=E,
        moe_top_k=top_k,
        moe_intermediate=I_moe,
        shared_intermediate=I_moe,
        dense_intermediate=D_dense,
        moe_latent_dim=L_dim,
        moe_routed_scale=3.16,
        gdp_qk_heads=gdp_h,
        gdp_v_heads=gdp_h,
        gdp_qk_head_dim=gdp_dk,
        gdp_v_head_dim=gdp_dv,
        gdp_num_householder=gdp_p,
        qsa_q_heads=qsa_hq,
        qsa_kv_heads=qsa_hkv,
        qsa_head_dim=qsa_d,
        idx_n_heads=idx_h,
        idx_head_dim=idx_d,
        idx_budget=idx_budget,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-6,
        wide_residual_max_forget=0.1,
        relu2_clamp_scale=16.0,
        bos_token_id=1,
        pad_token_id=11,
        eos_token_ids=[2],
        tap_layers=[0, 1, 2, 3],
        drafter_layers=2,
        drafter_hidden=H,
        drafter_mask_token_id=mask_token_id,
        drafter_no_rope_layers=[1],
    )

    meta = {
        "arch": "nemochonk_nano_mini",
        "optc_version": 1,
        "schema_version": 2,
        "arch_family": "nemochonk_latent_moe",
        "tokenizer_type": "tekken",
        "chat_template": "mistral_tekken",
        "source_format": "exl3_mul1",
        "exl3_codebook": "mul1",
        "exl3_mul1_magic": f"0x{pne.MUL1_CODEBOOK_MAGIC:08X}",
        "n_layers": n_layers,
        "hidden_size": H,
        "vocab_size": V,
        "dense_quant": "exl3_mul1",
        "expert_quant": "exl3_mul1",
        "lm_head_quant": "exl3_mul1",
        "embed_quant": "bf16",
        "default_arena_bytes": 128 * 1024 * 1024,
        "default_max_ctx": 512,
        "counts": counts,
        "model_shape": model_shape_v2,
    }

    wr.write(out_path, meta, magic=magic)
    size_bytes = out_path.stat().st_size
    if verify:
        verify_mini_nemochonk_jane(out_path)
    print(
        f"[GEN_MINI_NEMOCHONK] Generated {out_path} ({size_bytes / (1024 * 1024):.2f} MiB, "
        f"{len(wr.items)} tensors, pattern={pattern}) in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return {"path": str(out_path), "size_bytes": size_bytes, "n_tensors": len(wr.items), "meta": meta}


def _fit_nano_dflash2_alignment(
    target_jane: Path,
    align_transitions: Path,
    mask_token_id: int,
    V: int,
    H: int,
    R: int,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import json
    import pack_flash_next_dflash2 as pfnd

    _, tens = pne._read_jane_container(target_jane)
    emb_u16 = np.frombuffer(tens["embed_tokens.weight"][2], dtype=np.uint16).reshape(V, H)
    emb_w = (emb_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    e_mask = emb_w[mask_token_id]
    _, tr_sh, tr_raw = tens["lm_head.trellis"]
    _, su_sh, su_raw = tens["lm_head.suh"]
    _, sv_sh, sv_raw = tens["lm_head.svh"]
    lm_tr = np.frombuffer(tr_raw, dtype=np.int16).reshape(tr_sh)
    lm_suh = np.frombuffer(su_raw, dtype=np.float16).reshape(su_sh)
    lm_svh = np.frombuffer(sv_raw, dtype=np.float16).reshape(sv_sh)
    lm_w = pfnd.dequant_exl3_mul1_blocks_f32(lm_tr, lm_suh, lm_svh)

    data = json.loads(align_transitions.read_text(encoding="utf-8"))
    raw_pairs = data.get("transitions", [])
    keep_frac = float(data.get("keep_fraction", 0.55))
    counts_by_prev: dict[int, dict[int, int]] = {}
    for pair in raw_pairs:
        if len(pair) != 2:
            continue
        p, n = int(pair[0]), int(pair[1])
        if 0 <= p < V and 0 <= n < V:
            d = counts_by_prev.setdefault(p, {})
            d[n] = d.get(n, 0) + 1
    best: list[tuple[int, int, int]] = []
    for p, d in counts_by_prev.items():
        nxt, cnt = max(d.items(), key=lambda kv: (kv[1], -kv[0]))
        best.append((cnt, p, nxt))
    best.sort(key=lambda x: (-x[0], x[1]))
    n_keep = max(1, min(len(best), int(round(len(best) * keep_frac))))
    kept = [(p, n) for _, p, n in best[:n_keep]]

    tcnt: dict[int, int] = {}
    for _, n in kept:
        tcnt[n] = tcnt.get(n, 0) + 1
    max_s = min(top_k - 2, R, 16)
    s_toks = [tok for tok, _ in sorted(tcnt.items(), key=lambda kv: (-kv[1], kv[0]))[:max_s]]
    s_map = {tok: k for k, tok in enumerate(s_toks)}

    e_rms = (e_mask / np.sqrt(float(np.mean(e_mask * e_mask)) + 1e-6)).astype(np.float32)
    v_dir = np.linalg.lstsq(lm_w[s_toks].astype(np.float32), np.ones((len(s_toks),), dtype=np.float32), rcond=None)[0].astype(np.float32)
    safe_e = np.where(np.abs(e_rms) > 0.2, e_rms, np.where(e_rms >= 0.0, 0.2, -0.2)).astype(np.float32)
    final_norm = np.clip(v_dir / safe_e, -8.0, 8.0).astype(np.float32)

    z_vec = (v_dir / (float(np.dot(v_dir, v_dir)) + 1e-6)).astype(np.float32)
    h_proj = np.zeros((R, H), dtype=np.float32)
    for k in range(len(s_toks)):
        h_proj[k, :] = z_vec
    pred_cb = np.zeros((V, R), dtype=np.float32)
    succ_cb = np.zeros((V, R), dtype=np.float32)
    for tok, k in s_map.items():
        succ_cb[tok, k] = 4.0
    for p, n in kept:
        if n in s_map:
            pred_cb[p, s_map[n]] = 4.0
    return final_norm, h_proj, pred_cb, succ_cb


def generate_mini_nemochonk_dflash2_jane(
    out_path: Path,
    *,
    seed: int = 20261224,
    quant: str = "nvfp4",
    magic: bytes = po.JANE_MAGIC,
    verify: bool = False,
    target_jane: Path | None = None,
    align_transitions: Path | None = None,
) -> dict[str, Any]:
    """Generates deterministic 2-layer companion Nano DFlash-2 `.jane` (K_conv=4, top_k=32, no_rope=[1])."""
    assert quant in ("nvfp4", "bf16")
    assert magic in po.VALID_MAGICS
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    L = 2
    H = 256
    I = 512
    V = 512
    Hq, Hkv, D = 4, 2, 128
    Cq, Ckv = Hq * D, Hkv * D
    taps = [0, 1, 2, 3]
    n_taps = len(taps)
    conv_k = 4
    conv_g = 16
    kp_rows = 2 * conv_k * (H // conv_g)  # 128
    sel_r = 32
    sel_top_k = 32
    mask_token_id = 505

    wr = po.OptcContainerWriter()

    def add_fp32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        wr.add(name, po.FMT_FP32, list(a.shape), a.tobytes())

    def add_bf16(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        wr.add(name, po.FMT_BF16, list(a.shape), pm._f32_to_bf16_bytes(a))

    def add_linear(name: str, arr: np.ndarray) -> None:
        if quant == "bf16":
            add_bf16(f"{name}.weight", arr)
        else:
            out_n, in_k = int(arr.shape[0]), int(arr.shape[1])
            q4, s1, s2 = pm.pack_nvfp4_2d_numpy(arr)
            wr.add(f"{name}.q4", po.FMT_NVFP4, [out_n, in_k // 16], q4)
            wr.add(f"{name}.s1", po.FMT_NVFP4, [out_n, in_k // 16], s1)
            wr.add(f"{name}.s2", po.FMT_FP32, [1], s2)

    align_tuple = None
    if target_jane is not None and align_transitions is not None:
        align_tuple = _fit_nano_dflash2_alignment(
            target_jane, align_transitions, mask_token_id, V, H, sel_r, sel_top_k
        )

    add_linear("fc", rng.standard_normal((H, n_taps * H)).astype(np.float32) * 0.04)
    add_fp32("hidden_norm.weight", np.ones((H,), dtype=np.float32))
    add_fp32("final_norm.weight", align_tuple[0] if align_tuple is not None else np.ones((H,), dtype=np.float32))

    out_std = 0.001 if align_tuple is not None else 0.04
    kp_std = 0.001 if align_tuple is not None else 0.03
    for li in range(L):
        op = f"layers.{li}"
        add_fp32(f"{op}.input_layernorm.weight", np.ones((H,), dtype=np.float32))
        add_fp32(f"{op}.post_attention_layernorm.weight", np.ones((H,), dtype=np.float32))
        add_fp32(f"{op}.self_attn.q_norm.weight", np.ones((D,), dtype=np.float32))
        add_fp32(f"{op}.self_attn.k_norm.weight", np.ones((D,), dtype=np.float32))
        add_linear(f"{op}.self_attn.qkv", rng.standard_normal((Cq + 2 * Ckv, H)).astype(np.float32) * 0.04)
        add_linear(f"{op}.self_attn.o_proj", rng.standard_normal((H, Cq)).astype(np.float32) * out_std)
        add_linear(f"{op}.mlp.gate_up", rng.standard_normal((2 * I, H)).astype(np.float32) * 0.04)
        add_linear(f"{op}.mlp.down_proj", rng.standard_normal((H, I)).astype(np.float32) * out_std)

        for conv_nm in ("attention_conv", "mlp_conv"):
            bk = np.zeros((2, conv_k, H), dtype=np.float32)
            bk[:, 0, :] = 1.0  # Identity-like tap 0 (current token)
            if align_tuple is None:
                bk += rng.standard_normal((2, conv_k, H)).astype(np.float32) * 0.02
            add_bf16(f"{op}.{conv_nm}.base_kernel", bk)
            add_bf16(f"{op}.{conv_nm}.kernel_projection", rng.standard_normal((kp_rows, H)).astype(np.float32) * kp_std)

    if align_tuple is not None:
        add_bf16("candidate_selector.hidden_projection", align_tuple[1])
        add_bf16("candidate_selector.predecessor_codebook", align_tuple[2])
        add_bf16("candidate_selector.successor_codebook", align_tuple[3])
    else:
        add_bf16("candidate_selector.hidden_projection", rng.standard_normal((sel_r, H)).astype(np.float32) * 0.04)
        add_bf16("candidate_selector.predecessor_codebook", rng.standard_normal((V, sel_r)).astype(np.float32) * 0.04)
        add_bf16("candidate_selector.successor_codebook", rng.standard_normal((V, sel_r)).astype(np.float32) * 0.04)

    meta = {
        "name": "NemoChonk-Nano-Mini-DFlash2",
        "arch": "nemochonk_dflash2",
        "optc_version": 1,
        "schema_version": 2,
        "arch_family": "nemochonk_dflash2",
        "source_format": "synthetic",
        "dense_fmt": quant,
        "dense_quant": po.FMT_NVFP4 if quant == "nvfp4" else po.FMT_BF16,
        "n_layers": L,
        "hidden_size": H,
        "intermediate_size": I,
        "vocab_size": V,
        "q_heads": Hq,
        "kv_heads": Hkv,
        "head_dim": D,
        "swa_window": 16,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "block_size": 16,
        "mask_token_id": mask_token_id,
        "tap_mode": "block_readout",
        "target_layer_ids": taps,
        "conv_kernel_size": conv_k,
        "conv_group_size": conv_g,
        "selector_rank": sel_r,
        "selector_top_k": sel_top_k,
        "layer_types": ["SWA", "FULL"],
        "no_rope_layers": [1],
    }

    wr.write(out_path, meta, magic=magic)
    size_bytes = out_path.stat().st_size
    if verify:
        verify_mini_nemochonk_dflash2_jane(out_path)
    print(
        f"[GEN_MINI_NEMOCHONK_DFLASH2] Generated {out_path} ({size_bytes / (1024 * 1024):.2f} MiB, "
        f"{len(wr.items)} tensors, quant={quant}, K_conv={conv_k}, top_k={sel_top_k}) in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return {"path": str(out_path), "size_bytes": size_bytes, "n_tensors": len(wr.items), "meta": meta}


def verify_mini_nemochonk_jane(path: Path) -> None:
    meta, tens = pne._read_jane_container(path)
    assert meta["schema_version"] == 2 and meta["arch_family"] == "nemochonk_latent_moe"
    ms = meta["model_shape"]
    assert ms["n_layers"] == 4 and ms["hidden_size"] == 256 and ms["vocab_size"] == 512
    assert ms["hc_count"] == 3 and ms["n_experts"] == 16 and ms["moe_latent_dim"] == 128
    assert ms["layer_types"] == ["GDP", "QSA", "GDP", "QSA"]
    assert ms["layer_ffn_types"] == ["dense", "moe", "dense", "moe"]
    assert ms["layer_top_k"] == [0, 4, 0, 4]
    assert ms["expert_quant"] == "exl3_mul1" and ms["dense_quant"] == "exl3_mul1" and ms["lm_head_quant"] == "exl3_mul1"

    required = [
        "embed_tokens.weight",
        "wide_residual_readout.read_logit",
        "final_norm.weight",
        "lm_head.trellis", "lm_head.suh", "lm_head.svh",
        "layers.0.mixer.q_proj.trellis", "layers.0.mixer.conv1d.weight", "layers.0.ffn.w1.trellis",
        "layers.1.mixer.indexer_wq_b.weight", "layers.1.ffn.experts_w1.trellis", "layers.1.ffn.router_biases",
        "layers.2.mixer.o_gate_proj.trellis", "layers.2.ffn.w2.trellis",
        "layers.3.ffn.experts_w2.trellis", "layers.3.ffn.routed_expert_norm.weight",
    ]
    for rk in required:
        assert rk in tens, f"Missing required tensor: {rk}"
    assert tens["layers.1.ffn.experts_w1.trellis"][1] == [16, 8, 16, 40]  # 2.5 bpw
    assert tens["layers.3.ffn.experts_w1.trellis"][1] == [16, 8, 16, 32]  # 2.0 bpw
    svh_lm = np.frombuffer(tens["lm_head.svh"][2], dtype=np.float16)
    assert np.all(svh_lm[504:512] == 0.0), "Special token rows must have zero lm_head.svh"
    assert np.all(svh_lm[32:127] != 0.0), "Printable ASCII rows must have non-zero lm_head.svh"
    print(f"[PASS] Verified {path} ({len(tens)} tensors, EXL3 2.0/2.5/3.0 bpw + v2 meta OK)", flush=True)


def verify_mini_nemochonk_dflash2_jane(path: Path) -> None:
    meta, tens = pne._read_jane_container(path)
    assert meta["schema_version"] == 2 and meta["arch_family"] == "nemochonk_dflash2"
    assert meta["n_layers"] == 2 and meta["conv_kernel_size"] == 4 and meta["selector_top_k"] == 32
    assert meta["layer_types"] == ["SWA", "FULL"] and meta["no_rope_layers"] == [1]
    assert tens["layers.0.attention_conv.base_kernel"][1] == [2, 4, 256]
    assert tens["layers.1.mlp_conv.kernel_projection"][1] == [128, 256]
    assert tens["candidate_selector.predecessor_codebook"][1] == [512, 32]
    print(f"[PASS] Verified {path} ({len(tens)} tensors, K_conv=4, top_k=32, no_rope=[1] OK)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate deterministic 4L nemochonk_mini.jane + mini DFlash-2 fixtures")
    ap.add_argument("--output", type=Path, default=None, help="Output target .jane path")
    ap.add_argument("--dflash2-out", type=Path, default=None, help="Optional output companion mini DFlash-2 .jane path")
    ap.add_argument("--dflash2-quant", choices=["nvfp4", "bf16"], default="nvfp4", help="Mini DFlash-2 linear quant")
    ap.add_argument("--target-jane", type=Path, default=None, help="Optional existing target mini .jane for DFlash-2 alignment")
    ap.add_argument("--align-transitions", type=Path, default=None, help="Optional JSON transitions [[prev, next], ...] for DFlash-2")
    ap.add_argument("--seed", type=int, default=20261223, help="Deterministic PRNG seed")
    ap.add_argument("--magic", choices=["JANEv001", "OPTCv001"], default="JANEv001", help="Container magic header")
    ap.add_argument("--verify", action="store_true", help="Read back and verify generated containers")
    ap.add_argument("--self-test", action="store_true", help="Generate both fixtures in temp dir and verify")
    args = ap.parse_args()

    if args.self_test:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            generate_mini_nemochonk_jane(td_p / "nemochonk_mini.jane", seed=args.seed, magic=args.magic.encode("ascii"), verify=True)
            generate_mini_nemochonk_dflash2_jane(td_p / "nemochonk_mini_dflash2.jane", seed=args.seed + 1, quant="nvfp4", magic=args.magic.encode("ascii"), verify=True)
            generate_mini_nemochonk_dflash2_jane(td_p / "nemochonk_mini_dflash2_bf16.jane", seed=args.seed + 1, quant="bf16", magic=args.magic.encode("ascii"), verify=True)
        return 0
    if args.output is None and args.dflash2_out is None:
        ap.print_help()
        return 2
    if args.output is not None:
        generate_mini_nemochonk_jane(args.output, seed=args.seed, magic=args.magic.encode("ascii"), verify=args.verify)
    if args.dflash2_out is not None:
        generate_mini_nemochonk_dflash2_jane(
            args.dflash2_out,
            seed=args.seed + 1,
            quant=args.dflash2_quant,
            magic=args.magic.encode("ascii"),
            verify=args.verify,
            target_jane=args.target_jane or args.output,
            align_transitions=args.align_transitions,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
