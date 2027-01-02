#!/usr/bin/env python3
"""Deterministic pure-NumPy 4-layer `flash_next_mini.jane` + `flash_next_mini_ng3.ple` +
`flash_next_mini_dflash2.jane` + golden reference logits/tokens generator.

Generates lightweight `.jane` v2 + `OPNG3v01` `.ple` fixtures (ZERO PyTorch / GPU dependency)
for fast L2 CTest / GPU smoke testing of `Qwen 3.8 Flash-Next`:
  1. Target (`arch_family="flash_next_exl3"`):
     - 4 layers: `3` GDN (`L0, L1, L2`, `Hk=2, Hv=6 [Hv/Hk=3], D=128, conv_k=4, sigmoid gate`) +
       `1` QSA (`L3`, `Hq=4, Hkv=2, D=256, interleaved Q-gate, partial RoPE n_rot=64 theta=1e7`,
       Indexer `4Q/1KV HD=128 cr=4 budget=16`).
     - Layer `1` (`ple_layer_idx=1`) has exact `ng3` PLE (`16` heads x `160` dim = `2560`, `62 B/row`,
       `dilation=3, k=4` causal depthwise conv1d) matching the real 125B kernel geometry identically!
     - `H=256, V=512, hc_count=4, hc_lowrank=64, E=16 top-4 + 1 shared, I=128`.
     - `embed_tokens` in native EXL3 `K=4` ring trellis (`I16 [512, 65]` + `signs F16 [1, 256]`).
     - `GatedResidual` HC in `INT8_ROW` (default) or `BF16`/`FP16`.
     - MoE experts exercise BOTH `2.0 bpw` (`bits_x2=4` on L0, L3) and `1.5 bpw` (`bits_x2=3` on L1, L2).
     - `lm_head.svh` zeros control/non-ASCII/special rows (`0..31`, `127..255`, `504..511`) so synthetic
       generation produces clean printable UTF-8 with healthy logit spread.
  2. `OPNG3v01` `.ple` sidecar (`flash_next_mini_ng3.ple`):
     - `16` heads x `160` dim (`row_bytes=62`), `128` shards x `64` rows = `8,192` rows (`~512 KiB`),
       exact 512 B `OpNg3Header` + `head_bias` + 4 KiB-aligned payload (`data_offset=8192`).
  3. Companion Mini DFlash-2 Drafter (`arch_family="flash_next_dflash2"`):
     - `2L` all-SWA (`W=16`), `H=256, I=512, V=512, 4Q/2KV HD=128, B=8, K_conv=2, G_sz=16, R=32, top_k=16,
       taps=[0,1,2,3], tap_mode="hc_mean", mask=505`, + Top-256 NVFP4 `draft_head` synthesized directly from
       target `lm_head` EXL3!
  4. Golden Reference JSON (`--golden-out`):
     - Exact pure-NumPy FP64/FP32 forward pass of the 4L target (incl. `K=4` embed WHT, `INT8_ROW` HC,
       Layer-1 `ng3` PLE hash + `K=3` decode + dilated-3 conv1d, GDN, QSA partial RoPE, MoE, `final_hc`,
       EXL3 `lm_head`) producing exact reference logits and greedy tokens for a fixed prompt.

Usage:
  python tools/gen_mini_flash_next.py --self-test
  python tools/gen_mini_flash_next.py \\
      --output /path/to/flash_next_mini.jane \\
      --ple-out /path/to/flash_next_mini_ng3.ple \\
      --dflash2-out /path/to/flash_next_mini_dflash2.jane \\
      --golden-out /path/to/flash_next_mini_golden.json \\
      --verify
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

import pack_afmoe_jane as paf
import pack_flash_next_dflash2 as pfnd
import pack_flash_next_exl3_jane as pfn
import pack_muse_jane as pm
import pack_optc as po

# 16 distinct primes summing to 7,760 <= 8,192 (128 shards * 64 rows)
MINI_NG3_HEAD_SIZES = [
    449, 457, 461, 463, 467, 479, 487, 491,
    499, 503, 509, 521, 523, 541, 547, 557,
]
MINI_NG3_MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071]
MINI_EOS_TOKEN_ID = 504
MINI_MASK_TOKEN_ID = 505


def _make_exl3_triplet(
    rng: np.random.Generator,
    k_dim: int,
    n_dim: int,
    bits_x2: int,
    scale: float,
    svh_row_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generates a well-conditioned synthetic EXL3 `mul1` triplet `(trellis_i16, suh_f16, svh_f16)`."""
    assert k_dim % 128 == 0 and n_dim % 128 == 0
    tr = rng.integers(-32768, 32768, size=(k_dim // 16, n_dim // 16, 8 * bits_x2), dtype=np.int16)
    su_signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(k_dim,))
    sv_signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n_dim,))
    suh = (su_signs * np.float32(1.0 / np.sqrt(float(k_dim)))).astype(np.float16)
    svh_f32 = sv_signs * np.float32(scale) * rng.uniform(0.75, 1.25, size=(n_dim,)).astype(np.float32)
    if svh_row_mask is not None:
        svh_f32 = svh_f32 * svh_row_mask.astype(np.float32)
    svh = svh_f32.astype(np.float16)
    return tr, suh, svh


def _make_ring_trellis(rng: np.random.Generator, n_rows: int, dim: int, k_bits: int, scale: float) -> np.ndarray:
    """Generates synthetic `exl3_ngram_trellis` / `embed_tokens` ring rows `[n_rows, 1 + dim*K/16]` int16."""
    words_stream = (dim * k_bits) // 16
    out = np.empty((n_rows, 1 + words_stream), dtype=np.int16)
    scales_f16 = (rng.uniform(0.7, 1.3, size=(n_rows,)).astype(np.float32) * np.float32(scale)).astype(np.float16)
    out[:, 0] = scales_f16.view(np.int16)
    out[:, 1:] = rng.integers(-32768, 32768, size=(n_rows, words_stream), dtype=np.int16)
    return out


def _hadamard_rotate_np(x: np.ndarray) -> np.ndarray:
    """Exact orthonormal Walsh-Hadamard transform along last dim (power of 2), matching `ngram_codec.py`."""
    orig_shape = x.shape
    n = orig_shape[-1]
    y = x.astype(np.float64).reshape(-1, n).copy()
    h = 1
    while h < n:
        y = y.reshape(-1, n // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = np.stack((a + b, a - b), axis=2)
        h *= 2
    return (y.reshape(orig_shape) * (n ** -0.5)).astype(np.float32)


def decode_ring_trellis_np(
    packed_i16: np.ndarray,
    k_bits: int,
    *,
    signs_f16: np.ndarray | None = None,
    bias_f16: np.ndarray | None = None,
) -> np.ndarray:
    """Exact pure-NumPy decoder for `K=4` embed rings (256-pt WHT + signs) and `K=3` ng3 PLE rings (+ bias)."""
    cb = pfnd.get_mul1_codebook_f32()
    words = packed_i16.shape[1] - 1
    dim = (words * 16) // k_bits
    scales = packed_i16[:, 0].view(np.float16).astype(np.float32)
    stream = packed_i16[:, 1:].view(np.uint16).astype(np.uint64)
    bit = np.arange(dim, dtype=np.int64) * k_bits
    w0 = stream[:, bit >> 4]
    w1 = stream[:, ((bit >> 4) + 1) % words]
    window = w0 | (w1 << np.uint64(16))
    sym = (window >> (bit & 15).astype(np.uint64)) & np.uint64((1 << k_bits) - 1)
    states = np.zeros_like(sym)
    for j in range((15 + k_bits) // k_bits):
        states |= np.roll(sym, j, axis=1) << np.uint64(j * k_bits)
    states = (states & np.uint64(0xFFFF)).astype(np.int32)
    out = cb[states] * scales[:, None]
    if signs_f16 is not None:
        out = _hadamard_rotate_np(out) * signs_f16.astype(np.float32)
    if bias_f16 is not None:
        out = out + bias_f16.astype(np.float32)
    return out.astype(np.float32)


def _euclid_mod_i64(a: int, m: int) -> int:
    """Exact signed 64-bit Euclidean mod matching `torch.remainder` & `ngram.cu`."""
    # Simulate int64 wraparound before Euclidean remainder
    mask64 = (1 << 64) - 1
    v = a & mask64
    if v >= (1 << 63):
        v -= (1 << 64)
    r = v % m
    if r < 0:
        r += m
    return r


def _mul_i64(a: int, b: int) -> int:
    mask64 = (1 << 64) - 1
    v = (a * b) & mask64
    if v >= (1 << 63):
        v -= (1 << 64)
    return v


def _ple_row_ids_for_token(tok: int, prev1: int, prev2: int, eos: int, mults: list[int],
                           head_sizes: list[int], head_offsets: list[int]) -> list[int]:
    h1 = prev1
    h2 = eos if (prev1 == eos) else prev2
    mixed2 = _mul_i64(tok, mults[0]) ^ _mul_i64(h1, mults[1])
    mixed3 = mixed2 ^ _mul_i64(h2, mults[2])
    out: list[int] = []
    for h in range(16):
        mx = mixed2 if h < 8 else mixed3
        out.append(_euclid_mod_i64(mx, head_sizes[h]) + head_offsets[h])
    return out


def _rms_norm(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xf = x.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv * gamma.astype(np.float64)).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xf = np.clip(x.astype(np.float64), -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-xf))).astype(np.float32)


def _silu(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.float64) * _sigmoid(x).astype(np.float64)).astype(np.float32)


def _softplus(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float64)
    return np.where(xf > 20.0, xf, np.log1p(np.exp(np.clip(xf, -60.0, 20.0)))).astype(np.float32)


def _dequant_hc_w(tens: dict[str, tuple[int, list[int], bytes]], base: str) -> np.ndarray:
    if f"{base}.q8" in tens:
        _, sh, q_raw = tens[f"{base}.q8"]
        _, _, s_raw = tens[f"{base}.sc"]
        q8 = np.frombuffer(q_raw, dtype=np.int8).reshape(sh).astype(np.float32)
        sc = np.frombuffer(s_raw, dtype=np.float32).reshape(sh[0], 1)
        return q8 * sc
    fmt, sh, raw = tens[base]
    if fmt == pfn.FMT_FP16:
        return np.frombuffer(raw, dtype=np.float16).reshape(sh).astype(np.float32)
    return pm._bf16_bytes_to_f32(raw, sh)


def _exl3_mat(tens: dict[str, tuple[int, list[int], bytes]], base: str) -> np.ndarray:
    _, t_sh, t_raw = tens[f"{base}.trellis"]
    _, u_sh, u_raw = tens[f"{base}.suh"]
    _, v_sh, v_raw = tens[f"{base}.svh"]
    tr = np.frombuffer(t_raw, dtype=np.uint16).reshape(t_sh)
    suh = np.frombuffer(u_raw, dtype=np.float16).reshape(u_sh)
    svh = np.frombuffer(v_raw, dtype=np.float16).reshape(v_sh)
    return pfnd.dequant_exl3_mul1_blocks_f32(tr, suh, svh)


def _exl3_bank_expert(tens: dict[str, tuple[int, list[int], bytes]], base: str, e: int) -> np.ndarray:
    _, t_sh, t_raw = tens[f"{base}.trellis"]
    _, u_sh, u_raw = tens[f"{base}.suh"]
    _, v_sh, v_raw = tens[f"{base}.svh"]
    tr_all = np.frombuffer(t_raw, dtype=np.uint16).reshape(t_sh)
    suh_all = np.frombuffer(u_raw, dtype=np.float16).reshape(u_sh)
    svh_all = np.frombuffer(v_raw, dtype=np.float16).reshape(v_sh)
    return pfnd.dequant_exl3_mul1_blocks_f32(tr_all[e], suh_all[e], svh_all[e])


def run_mini_flash_next_reference(
    jane_path: Path,
    ple_path: Path,
    prompt_tokens: list[int],
    gen_steps: int = 4,
) -> dict[str, Any]:
    """Exact pure-NumPy FP64/FP32 reference forward pass over `flash_next_mini.jane` + `flash_next_mini_ng3.ple`."""
    meta, tens = pfn._read_jane_container(jane_path)
    ple_info = pfn.verify_opng3_file(ple_path)
    ms = meta["model_shape"]
    L = int(ms["n_layers"])
    H = int(ms["hidden_size"])
    V = int(ms["vocab_size"])
    hc = int(ms["hc_count"])
    Hk, Hv, Dg = int(ms["gdn_k_heads"]), int(ms["gdn_v_heads"]), int(ms["gdn_head_dim"])
    Hq, Hkv, Dq = int(ms["qsa_q_heads"]), int(ms["qsa_kv_heads"]), int(ms["qsa_head_dim"])
    n_rot = int(ms["rope_rot_dim"])
    rope_theta = float(ms["rope_theta"])
    rope_factor = float(ms.get("rope_factor", 1.0))
    rope_orig_max = int(ms.get("rope_orig_max_pos", 0))
    eps = float(ms["rms_norm_eps"])
    top_k = int(ms["layer_top_k"][0])
    E = int(ms["n_experts"])
    ple_layer_idx = int(ms["ple_layer_idx"])

    # Load packed embed_tokens and ng3 PLE rows
    _, et_sh, et_raw = tens["embed_tokens.trellis"]
    _, es_sh, es_raw = tens["embed_tokens.signs"]
    emb_tr = np.frombuffer(et_raw, dtype=np.int16).reshape(et_sh)
    emb_sg = np.frombuffer(es_raw, dtype=np.float16).reshape(es_sh)
    ple_raw = ple_path.read_bytes()
    ng3_rows = np.frombuffer(
        ple_raw[ple_info["data_offset"] : ple_info["data_offset"] + ple_info["data_bytes"]],
        dtype=np.int16,
    ).reshape(ple_info["total_rows"], 31)
    ple_hb = np.frombuffer(tens["ple.head_bias"][2], dtype=np.float16).reshape(16, 160)

    # Pre-dequantize all tiny synthetic matrices once for fast exact reference execution
    lm_w = _exl3_mat(tens, "lm_head")
    fhc_gamma = np.frombuffer(tens["final_hc.gamma"][2], dtype=np.float32).reshape(hc, H)
    fhc_dn = _dequant_hc_w(tens, "final_hc.w_down")
    fhc_up = _dequant_hc_w(tens, "final_hc.w_up")

    ple_kp = np.frombuffer(tens["ple.key_proj.weight"][2], dtype=np.float16).reshape(hc * H, 2560).astype(np.float32)
    ple_vp = np.frombuffer(tens["ple.value_proj.weight"][2], dtype=np.float16).reshape(H, 2560).astype(np.float32)
    ple_nk = np.frombuffer(tens["ple.norm_key.weight"][2], dtype=np.float32).reshape(hc, H)
    ple_nq = np.frombuffer(tens["ple.norm_query.weight"][2], dtype=np.float32).reshape(hc, H)
    ple_nc = np.frombuffer(tens["ple.norm_conv.weight"][2], dtype=np.float32).reshape(hc, H)
    ple_cw = np.frombuffer(tens["ple.conv_w"][2], dtype=np.float16).reshape(hc * H, 4).astype(np.float32)

    layer_w: list[dict[str, Any]] = []
    for li in range(L):
        op = f"layers.{li}"
        lw: dict[str, Any] = {"type": ms["layer_types"][li]}
        for sub in ("attn_hc", "mlp_hc"):
            lw[sub] = (
                np.frombuffer(tens[f"{op}.{sub}.gamma"][2], dtype=np.float32).reshape(hc, H),
                _dequant_hc_w(tens, f"{op}.{sub}.w_down"),
                _dequant_hc_w(tens, f"{op}.{sub}.w_up"),
                _dequant_hc_w(tens, f"{op}.{sub}.w_inj"),
            )
        if lw["type"] == "GDN":
            lw["qkv"] = _exl3_mat(tens, f"{op}.gdn.in_proj_qkv")
            lw["z"] = _exl3_mat(tens, f"{op}.gdn.in_proj_z")
            lw["o"] = _exl3_mat(tens, f"{op}.gdn.out_proj")
            lw["a"] = np.frombuffer(tens[f"{op}.gdn.in_proj_a.weight"][2], dtype=np.float16).reshape(Hv, H).astype(np.float32)
            lw["b"] = np.frombuffer(tens[f"{op}.gdn.in_proj_b.weight"][2], dtype=np.float16).reshape(Hv, H).astype(np.float32)
            lw["conv_w"] = pm._bf16_bytes_to_f32(tens[f"{op}.gdn.conv_w"][2], tens[f"{op}.gdn.conv_w"][1])
            lw["A_log"] = np.frombuffer(tens[f"{op}.gdn.A_log"][2], dtype=np.float32).copy()
            lw["dt_bias"] = np.frombuffer(tens[f"{op}.gdn.dt_bias"][2], dtype=np.float32).copy()
            lw["norm_w"] = np.frombuffer(tens[f"{op}.gdn.norm_w"][2], dtype=np.float32).copy()
        else:
            lw["q"] = _exl3_mat(tens, f"{op}.qsa.q_proj")
            lw["k"] = _exl3_mat(tens, f"{op}.qsa.k_proj")
            lw["v"] = _exl3_mat(tens, f"{op}.qsa.v_proj")
            lw["o"] = _exl3_mat(tens, f"{op}.qsa.o_proj")
            lw["qn"] = np.frombuffer(tens[f"{op}.qsa.q_norm"][2], dtype=np.float32).copy()
            lw["kn"] = np.frombuffer(tens[f"{op}.qsa.k_norm"][2], dtype=np.float32).copy()
        lw["router"] = np.frombuffer(tens[f"{op}.mlp.gate.weight"][2], dtype=np.float16).reshape(E, H).astype(np.float32)
        lw["sh_g"] = _exl3_mat(tens, f"{op}.mlp.shared_expert.gate_proj")
        lw["sh_u"] = _exl3_mat(tens, f"{op}.mlp.shared_expert.up_proj")
        lw["sh_d"] = _exl3_mat(tens, f"{op}.mlp.shared_expert.down_proj")
        lw["sh_gate"] = np.frombuffer(tens[f"{op}.mlp.shared_expert_gate.weight"][2], dtype=np.float16).reshape(H).astype(np.float32)
        lw["eg"] = [_exl3_bank_expert(tens, f"{op}.mlp.experts_gate", e) for e in range(E)]
        lw["eu"] = [_exl3_bank_expert(tens, f"{op}.mlp.experts_up", e) for e in range(E)]
        lw["ed"] = [_exl3_bank_expert(tens, f"{op}.mlp.experts_down", e) for e in range(E)]
        layer_w.append(lw)

    # Recurrent states for step-by-step exact autoregressive reference
    c_qkv = (2 * Hk + Hv) * Dg
    gdn_S = {li: np.zeros((Hv, Dg, Dg), dtype=np.float64) for li in range(L) if ms["layer_types"][li] == "GDN"}
    gdn_conv = {li: np.zeros((c_qkv, 3), dtype=np.float32) for li in range(L) if ms["layer_types"][li] == "GDN"}
    ple_conv_st = np.zeros((hc * H, 9), dtype=np.float32)
    qsa_k_cache: dict[int, list[np.ndarray]] = {li: [] for li in range(L) if ms["layer_types"][li] == "QSA"}
    qsa_v_cache: dict[int, list[np.ndarray]] = {li: [] for li in range(L) if ms["layer_types"][li] == "QSA"}
    eos_id = int(ple_info["eos_token_id"])
    prev1, prev2 = eos_id, eos_id

    inv_freq = 1.0 / (rope_theta ** (np.arange(0, n_rot, 2, dtype=np.float64) / float(n_rot)))
    attn_scaling = 1.0
    if rope_factor > 1.0 and rope_orig_max > 0:
        def _find_corr_dim(num_rot: float) -> float:
            return (n_rot * math.log(rope_orig_max / (num_rot * 2.0 * math.pi))) / (2.0 * math.log(rope_theta))
        low = max(int(math.floor(_find_corr_dim(32.0))), 0)
        high = min(int(math.ceil(_find_corr_dim(1.0))), n_rot - 1)
        if low == high:
            high += 0.001
        ramp = np.clip((np.arange(n_rot // 2, dtype=np.float64) - low) / (high - low), 0.0, 1.0)
        extrap_factor = 1.0 - ramp
        inv_freq = (inv_freq / rope_factor) * (1.0 - extrap_factor) + inv_freq * extrap_factor
        attn_scaling = 0.1 * math.log(rope_factor) + 1.0

    def apply_partial_rope(x_h: np.ndarray, pos: int) -> np.ndarray:
        out = x_h.astype(np.float64).copy()
        ang = float(pos) * inv_freq
        c = np.cos(ang) * attn_scaling
        s = np.sin(ang) * attn_scaling
        half = n_rot // 2
        x0 = out[..., :half]
        x1 = out[..., half:n_rot]
        out[..., :half] = x0 * c - x1 * s
        out[..., half:n_rot] = x1 * c + x0 * s
        return out.astype(np.float32)

    def hc_read(X4: np.ndarray, gamma: np.ndarray, w_dn: np.ndarray, w_up: np.ndarray, w_inj: np.ndarray | None):
        normed = _rms_norm(X4, gamma, eps=eps)  # [4, H]
        flat = normed.reshape(-1)               # [4*H]
        z = _silu((flat @ w_dn.T) * 0.25)
        g = _sigmoid(z @ w_up.T).reshape(hc, H)
        y_in = np.mean(g * normed, axis=0).astype(np.float32)
        post = None
        if w_inj is not None:
            post = 2.0 * _sigmoid((flat @ w_inj.T) * 0.25)  # [4]
        return y_in, post

    def step_token(tok: int, pos: int) -> np.ndarray:
        nonlocal prev1, prev2, ple_conv_st
        # Embed K=4 trellis decode (1 group of 256)
        emb = decode_ring_trellis_np(emb_tr[tok : tok + 1], 4, signs_f16=emb_sg[0])[0]  # [H]
        X4 = np.broadcast_to(emb[None, :], (hc, H)).copy()

        # Precompute ng3 PLE embedding for this token
        rids = _ple_row_ids_for_token(
            tok, prev1, prev2, eos_id, ple_info["multipliers"], ple_info["head_sizes"], ple_info["head_offsets"]
        )
        prev2 = prev1
        prev1 = tok
        ple_emb = decode_ring_trellis_np(ng3_rows[rids], 3, bias_f16=ple_hb).reshape(-1)  # [2560]

        for li in range(L):
            if li == ple_layer_idx:
                K_ple = _rms_norm((ple_emb @ ple_kp.T).reshape(hc, H), ple_nk, eps=eps)
                Q_ple = _rms_norm(X4, ple_nq, eps=eps)
                V_ple = ple_emb @ ple_vp.T  # [H]
                dots = np.sum(Q_ple * K_ple, axis=-1) / math.sqrt(float(H))
                ss = np.sign(dots) * np.sqrt(np.maximum(np.abs(dots), 1e-6))
                ss = np.where(dots == 0.0, 0.0, ss)
                gated = (_sigmoid(ss)[:, None] * V_ple[None, :]).astype(np.float32)
                normed_g = _rms_norm(gated, ple_nc, eps=eps).reshape(-1)  # [4*H]
                # Causal dilated conv1d (dilation=3, k=4): taps at t-9, t-6, t-3, t
                c_out = (
                    ple_cw[:, 0] * ple_conv_st[:, 0]
                    + ple_cw[:, 1] * ple_conv_st[:, 3]
                    + ple_cw[:, 2] * ple_conv_st[:, 6]
                    + ple_cw[:, 3] * normed_g
                )
                ple_conv_st[:, :-1] = ple_conv_st[:, 1:]
                ple_conv_st[:, -1] = normed_g
                X4 = X4 + gated + _silu(c_out).reshape(hc, H)

            lw = layer_w[li]
            # 1) Attention / GDN sublayer
            y_in, post = hc_read(X4, *lw["attn_hc"])
            if lw["type"] == "GDN":
                qkv_raw = y_in @ lw["qkv"].T
                z_raw = (y_in @ lw["z"].T).reshape(Hv, Dg)
                conv_in = np.concatenate([gdn_conv[li], qkv_raw[:, None]], axis=1)  # [C, 4]
                qkv_c = _silu(np.sum(conv_in * lw["conv_w"], axis=1))
                gdn_conv[li][:, :-1] = gdn_conv[li][:, 1:]
                gdn_conv[li][:, -1] = qkv_raw
                q = qkv_c[: Hk * Dg].reshape(Hk, Dg)
                k = qkv_c[Hk * Dg : 2 * Hk * Dg].reshape(Hk, Dg)
                v = qkv_c[2 * Hk * Dg :].reshape(Hv, Dg)
                q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-6)
                k = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
                a_v = y_in @ lw["a"].T
                b_v = y_in @ lw["b"].T
                decay = np.exp(-np.exp(lw["A_log"].astype(np.float64)) * _softplus(a_v + lw["dt_bias"]).astype(np.float64))
                beta = _sigmoid(b_v).astype(np.float64)
                S = gdn_S[li]
                o_heads = np.empty((Hv, Dg), dtype=np.float32)
                ratio = Hv // Hk
                for hv in range(Hv):
                    hk = hv // ratio
                    S[hv] *= decay[hv]
                    kv_mem = S[hv].T @ k[hk].astype(np.float64)
                    delta = (v[hv].astype(np.float64) - kv_mem) * beta[hv]
                    S[hv] += np.outer(k[hk].astype(np.float64), delta)
                    raw_o = (S[hv].T @ q[hk].astype(np.float64)).astype(np.float32)
                    o_heads[hv] = _rms_norm(raw_o, lw["norm_w"], eps=eps) * _sigmoid(z_raw[hv])
                y_attn = o_heads.reshape(-1) @ lw["o"].T
            else:
                qg = (y_in @ lw["q"].T).reshape(Hq, 2, Dq)
                q = apply_partial_rope(_rms_norm(qg[:, 0, :], lw["qn"], eps=eps), pos)
                gate = _sigmoid(qg[:, 1, :])
                k = apply_partial_rope(_rms_norm((y_in @ lw["k"].T).reshape(Hkv, Dq), lw["kn"], eps=eps), pos)
                v = (y_in @ lw["v"].T).reshape(Hkv, Dq)
                qsa_k_cache[li].append(k)
                qsa_v_cache[li].append(v)
                K_all = np.stack(qsa_k_cache[li], axis=1)  # [Hkv, S, Dq]
                V_all = np.stack(qsa_v_cache[li], axis=1)
                gqa = Hq // Hkv
                o_heads = np.empty((Hq, Dq), dtype=np.float32)
                inv_sd = 1.0 / math.sqrt(float(Dq))
                for hq in range(Hq):
                    hkv = hq // gqa
                    scores = (K_all[hkv] @ q[hq]) * inv_sd
                    scores = scores - scores.max()
                    p = np.exp(scores)
                    p = p / p.sum()
                    o_heads[hq] = (p @ V_all[hkv]) * gate[hq]
                y_attn = o_heads.reshape(-1) @ lw["o"].T

            X4 = X4 + post[:, None] * y_attn[None, :]

            # 2) MoE sublayer (FP32 router softmax top-k + shared expert)
            y_in, post = hc_read(X4, *lw["mlp_hc"])
            r_logits = y_in.astype(np.float64) @ lw["router"].astype(np.float64).T
            r_logits -= r_logits.max()
            r_probs = np.exp(r_logits)
            r_probs /= r_probs.sum()
            top_idx = np.argsort(-r_probs, kind="mergesort")[:top_k]
            top_w = r_probs[top_idx]
            top_w /= top_w.sum()

            y_moe = np.zeros((H,), dtype=np.float64)
            for w_e, e in zip(top_w, top_idx):
                h_e = _silu(y_in @ lw["eg"][e].T) * (y_in @ lw["eu"][e].T)
                y_moe += float(w_e) * (h_e @ lw["ed"][e].T).astype(np.float64)
            sh_h = _silu(y_in @ lw["sh_g"].T) * (y_in @ lw["sh_u"].T)
            sh_gate = float(_sigmoid(np.array([float(np.dot(y_in, lw["sh_gate"]))], dtype=np.float32))[0])
            y_moe += sh_gate * (sh_h @ lw["sh_d"].T).astype(np.float64)
            X4 = X4 + post[:, None] * y_moe.astype(np.float32)[None, :]

        y_final, _ = hc_read(X4, fhc_gamma, fhc_dn, fhc_up, None)
        return (y_final.astype(np.float64) @ lm_w.astype(np.float64).T).astype(np.float32)

    pos = 0
    logits = np.zeros((V,), dtype=np.float32)
    for tok in prompt_tokens:
        logits = step_token(int(tok), pos)
        pos += 1

    gen_tokens: list[int] = []
    step_top8: list[list[list[float]]] = []
    for _ in range(gen_steps):
        top8_ids = np.argsort(-logits, kind="mergesort")[:8]
        step_top8.append([[int(i), round(float(logits[i]), 6)] for i in top8_ids])
        nxt = int(top8_ids[0])
        gen_tokens.append(nxt)
        logits = step_token(nxt, pos)
        pos += 1

    return {
        "prompt_tokens": [int(t) for t in prompt_tokens],
        "greedy_tokens": gen_tokens,
        "step_top8_id_logit": step_top8,
    }


def generate_mini_flash_next(
    out_jane: Path,
    out_ple: Path,
    *,
    out_tiered_opme: Path | None = None,
    out_dflash2: Path | None = None,
    out_golden: Path | None = None,
    n_layers: int = 4,
    uniform_expert_bits_x2: int | None = None,
    yarn_factor: float = 1.0,
    yarn_orig_max: int = 0,
    hc_dtype: str = "int8",
    dflash2_quant: str = "nvfp4",
    seed: int = 20261225,
    magic: bytes = po.JANE_MAGIC,
    verify: bool = False,
) -> dict[str, Any]:
    """Generates deterministic 4L/8L Flash-Next/Agnes-Pro `.jane` + `.ple` (+ optional M5 `.opme`, DFlash-2 & golden)."""
    assert hc_dtype in ("int8", "bf16", "fp16")
    assert dflash2_quant in ("nvfp4", "bf16")
    assert n_layers >= 4 and (n_layers % 4) == 0, f"n_layers must be a multiple of 4, got {n_layers}"
    if out_tiered_opme is not None and uniform_expert_bits_x2 is None:
        uniform_expert_bits_x2 = 4
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    L = int(n_layers)
    H, R, V = 256, 64, 512
    hc_count = 4
    E, top_k, I_moe = 16, 4, 128
    Hk, Hv, Dg = 2, 6, 128
    Hq, Hkv, Dq = 4, 2, 256
    idx_h, idx_d, idx_budget = 4, 128, 16
    ple_layer_idx = 1
    ple_heads, ple_hdim, ple_shards, ple_srows = 16, 160, 128, 64
    ple_edim = ple_heads * ple_hdim  # 2560 (matches real 125B ng3 kernel!)
    ple_total_rows = ple_shards * ple_srows  # 8192
    head_sizes = list(MINI_NG3_HEAD_SIZES)
    head_offsets = np.cumsum([0] + head_sizes[:-1]).astype(np.int64).tolist()
    assert head_offsets[-1] + head_sizes[-1] <= ple_total_rows

    # 1) Generate OPNG3v01 `.ple` binary
    ple_hb = (rng.standard_normal((ple_heads, ple_hdim)).astype(np.float32) * 0.04).astype(np.float16)
    ng3_table = _make_ring_trellis(rng, ple_total_rows, ple_hdim, 3, scale=0.05)
    ple_hdr = pfn.pack_opng3_header(
        trellis_k=3,
        head_dim=ple_hdim,
        row_bytes=62,
        num_heads=ple_heads,
        n_shards=ple_shards,
        eos_token_id=MINI_EOS_TOKEN_ID,
        ngram_size=3,
        shard_rows=ple_srows,
        total_rows=ple_total_rows,
        multipliers=MINI_NG3_MULTIPLIERS,
        head_sizes=head_sizes,
        head_offsets=head_offsets,
        head_bias_bytes=ple_hb.nbytes,
    )
    out_ple.parent.mkdir(parents=True, exist_ok=True)
    with out_ple.open("wb") as f:
        f.write(ple_hdr)
        f.write(ple_hb.tobytes())
        f.write(b"\x00" * (pfn.OPNG3_DATA_OFFSET - f.tell()))
        payload = ng3_table.tobytes()
        f.write(payload)
        pad_eof = pfn._align_up(f.tell(), pfn.SECTOR_ALIGN) - f.tell()
        if pad_eof:
            f.write(b"\x00" * pad_eof)

    # 2) Generate 4L Flash-Next `.jane` container (4 KiB-aligned payload!)
    items: list[tuple[str, int, list[int], bytes]] = []

    def add_raw(name: str, fmt: int, shape: list[int], raw: bytes) -> None:
        items.append((name, fmt, shape, raw))

    def add_fp32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        add_raw(name, po.FMT_FP32, list(a.shape), a.tobytes())

    def add_fp16(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float16)
        add_raw(name, pfn.FMT_FP16, list(a.shape), a.tobytes())

    def add_bf16(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        add_raw(name, po.FMT_BF16, list(a.shape), pm._f32_to_bf16_bytes(a))

    def add_hc_mat(name: str, arr: np.ndarray) -> None:
        if hc_dtype == "int8":
            q8, sc = pfn._pack_int8_row_f32(arr)
            add_raw(f"{name}.q8", po.FMT_INT8_ROW, list(arr.shape), q8)
            add_raw(f"{name}.sc", po.FMT_FP32, [int(arr.shape[0])], sc)
        elif hc_dtype == "bf16":
            add_bf16(name, arr)
        else:
            add_fp16(name, arr)

    def add_exl3(base: str, k_dim: int, n_dim: int, bits_x2: int, scale: float = 0.06,
                 svh_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tr, suh, svh = _make_exl3_triplet(rng, k_dim, n_dim, bits_x2, scale, svh_mask)
        add_raw(f"{base}.trellis", pfn.FMT_EXL3_MUL1, [k_dim // 16, n_dim // 16, 8 * bits_x2], tr.tobytes())
        add_raw(f"{base}.suh", pfn.FMT_FP16, [k_dim], suh.tobytes())
        add_raw(f"{base}.svh", pfn.FMT_FP16, [n_dim], svh.tobytes())
        return tr, suh, svh

    def add_exl3_bank(base: str, k_dim: int, n_dim: int, bits_x2: int, scale: float = 0.05) -> list[tuple[bytes, bytes, bytes]]:
        triplets: list[tuple[bytes, bytes, bytes]] = []
        t_parts, u_parts, v_parts = [], [], []
        for _ in range(E):
            tr, suh, svh = _make_exl3_triplet(rng, k_dim, n_dim, bits_x2, scale)
            tb, ub, vb = tr.tobytes(), suh.tobytes(), svh.tobytes()
            triplets.append((tb, ub, vb))
            t_parts.append(tb)
            u_parts.append(ub)
            v_parts.append(vb)
        if out_tiered_opme is None:
            add_raw(f"{base}.trellis", pfn.FMT_EXL3_MUL1, [E, k_dim // 16, n_dim // 16, 8 * bits_x2], b"".join(t_parts))
            add_raw(f"{base}.suh", pfn.FMT_FP16, [E, k_dim], b"".join(u_parts))
            add_raw(f"{base}.svh", pfn.FMT_FP16, [E, n_dim], b"".join(v_parts))
        return triplets

    # Top-level
    emb_tr = _make_ring_trellis(rng, V, 256, 4, scale=0.18)  # [512, 65] I16
    emb_sg = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(1, 256))
    add_raw("embed_tokens.trellis", pfn.FMT_EXL3_MUL1, [V, 65], emb_tr.tobytes())
    add_raw("embed_tokens.signs", pfn.FMT_FP16, [1, 256], emb_sg.tobytes())

    add_fp32("final_hc.gamma", np.ones((hc_count, H), dtype=np.float32) + rng.standard_normal((hc_count, H)).astype(np.float32) * 0.02)
    add_hc_mat("final_hc.w_down", rng.standard_normal((R, hc_count * H)).astype(np.float32) * 0.04)
    add_hc_mat("final_hc.w_up", rng.standard_normal((hc_count * H, R)).astype(np.float32) * 0.04)

    lm_mask = np.zeros((V,), dtype=np.float32)
    lm_mask[32:127] = 1.0
    lm_mask[256:504] = 1.0
    lm_tr, lm_suh, lm_svh = add_exl3("lm_head", H, V, bits_x2=8, scale=0.45, svh_mask=lm_mask)

    # Layer-1 PLE ops
    add_raw("ple.head_bias", pfn.FMT_FP16, [ple_heads, ple_hdim], ple_hb.tobytes())
    add_fp16("ple.key_proj.weight", rng.standard_normal((hc_count * H, ple_edim)).astype(np.float32) * 0.03)
    add_fp16("ple.value_proj.weight", rng.standard_normal((H, ple_edim)).astype(np.float32) * 0.03)
    add_fp32("ple.norm_key.weight", np.ones((hc_count, H), dtype=np.float32))
    add_fp32("ple.norm_query.weight", np.ones((hc_count, H), dtype=np.float32))
    add_fp32("ple.norm_conv.weight", np.ones((hc_count, H), dtype=np.float32))
    ple_cw = np.zeros((hc_count * H, 4), dtype=np.float32)
    ple_cw[:, 3] = 0.75
    ple_cw += rng.standard_normal((hc_count * H, 4)).astype(np.float32) * 0.04
    add_fp16("ple.conv_w", ple_cw)

    # Decoder layers (3 GDN + 1 QSA repeating every 4 layers)
    layer_types = ["QSA" if ((i + 1) % 4 == 0) else "GDN" for i in range(L)]
    c_qkv = (2 * Hk + Hv) * Dg  # 1280
    c_z = Hv * Dg               # 768
    opme_layers_data: list[tuple[list[tuple[bytes, bytes, bytes]], list[tuple[bytes, bytes, bytes]], list[tuple[bytes, bytes, bytes]]]] = []

    for li in range(L):
        op = f"layers.{li}"
        for sub in ("attn_hc", "mlp_hc"):
            add_fp32(f"{op}.{sub}.gamma", np.ones((hc_count, H), dtype=np.float32) + rng.standard_normal((hc_count, H)).astype(np.float32) * 0.02)
            add_hc_mat(f"{op}.{sub}.w_down", rng.standard_normal((R, hc_count * H)).astype(np.float32) * 0.04)
            add_hc_mat(f"{op}.{sub}.w_up", rng.standard_normal((hc_count * H, R)).astype(np.float32) * 0.04)
            add_hc_mat(f"{op}.{sub}.w_inj", rng.standard_normal((hc_count, hc_count * H)).astype(np.float32) * 0.04)

        if layer_types[li] == "GDN":
            add_exl3(f"{op}.gdn.in_proj_qkv", H, c_qkv, bits_x2=10, scale=0.06)
            add_exl3(f"{op}.gdn.in_proj_z", H, c_z, bits_x2=10, scale=0.06)
            add_exl3(f"{op}.gdn.out_proj", c_z, H, bits_x2=10, scale=0.06)
            add_fp16(f"{op}.gdn.in_proj_a.weight", rng.standard_normal((Hv, H)).astype(np.float32) * 0.04)
            add_fp16(f"{op}.gdn.in_proj_b.weight", rng.standard_normal((Hv, H)).astype(np.float32) * 0.04)
            cw = np.zeros((c_qkv, 4), dtype=np.float32)
            cw[:, 3] = 0.85
            cw += rng.standard_normal((c_qkv, 4)).astype(np.float32) * 0.05
            add_bf16(f"{op}.gdn.conv_w", cw)
            add_fp32(f"{op}.gdn.A_log", rng.uniform(-1.5, 0.2, size=(Hv,)).astype(np.float32))
            add_fp32(f"{op}.gdn.dt_bias", rng.uniform(-0.5, 0.5, size=(Hv,)).astype(np.float32))
            add_fp32(f"{op}.gdn.norm_w", np.ones((Dg,), dtype=np.float32))
        else:
            add_exl3(f"{op}.qsa.q_proj", H, 2 * Hq * Dq, bits_x2=10, scale=0.06)
            add_exl3(f"{op}.qsa.k_proj", H, Hkv * Dq, bits_x2=10, scale=0.06)
            add_exl3(f"{op}.qsa.v_proj", H, Hkv * Dq, bits_x2=10, scale=0.06)
            add_exl3(f"{op}.qsa.o_proj", Hq * Dq, H, bits_x2=10, scale=0.06)
            add_fp32(f"{op}.qsa.q_norm", np.ones((Dq,), dtype=np.float32))
            add_fp32(f"{op}.qsa.k_norm", np.ones((Dq,), dtype=np.float32))
            add_exl3(f"{op}.qsa.indexer.index_qk_proj", H, (idx_h + 1) * idx_d, bits_x2=10, scale=0.06)
            add_fp32(f"{op}.qsa.indexer.q_layernorm.weight", np.ones((idx_d,), dtype=np.float32))
            add_fp32(f"{op}.qsa.indexer.k_layernorm.weight", np.ones((idx_d,), dtype=np.float32))

        add_fp16(f"{op}.mlp.gate.weight", rng.standard_normal((E, H)).astype(np.float32) * 0.08)
        add_fp16(f"{op}.mlp.shared_expert_gate.weight", rng.standard_normal((H,)).astype(np.float32) * 0.05)
        add_exl3(f"{op}.mlp.shared_expert.gate_proj", H, I_moe, bits_x2=10, scale=0.06)
        add_exl3(f"{op}.mlp.shared_expert.up_proj", H, I_moe, bits_x2=10, scale=0.06)
        add_exl3(f"{op}.mlp.shared_expert.down_proj", I_moe, H, bits_x2=10, scale=0.06)

        if uniform_expert_bits_x2 is not None:
            exp_bx2 = int(uniform_expert_bits_x2)
        else:
            exp_bx2 = 4 if li in (0, L - 1) else 3  # 2.0 bpw on endpoints; 1.5 bpw on middle
        g_trip = add_exl3_bank(f"{op}.mlp.experts_gate", H, I_moe, bits_x2=exp_bx2, scale=0.05)
        u_trip = add_exl3_bank(f"{op}.mlp.experts_up", H, I_moe, bits_x2=exp_bx2, scale=0.05)
        d_trip = add_exl3_bank(f"{op}.mlp.experts_down", I_moe, H, bits_x2=exp_bx2, scale=0.05)
        if out_tiered_opme is not None:
            opme_layers_data.append((g_trip, u_trip, d_trip))

    tap_layers = [0, 1, 2, 3] if L == 4 else [0, 2, 5, L - 1]
    opme_layout: dict[str, int] | None = None
    if out_tiered_opme is not None:
        assert uniform_expert_bits_x2 is not None
        opme_layout = paf.compute_opme_layout(
            H, I_moe, paf.SLAB_QUANT_EXL3, exl3_bits_x2=int(uniform_expert_bits_x2), act_kind=0
        )

    model_shape_v2 = pfn.build_flash_next_v2_model_shape_meta(
        name=f"Qwen3.8-Flash-Next-Mini-{L}L" if yarn_factor <= 1.0 else f"Agnes-3.1-Pro-Mini-{L}L",
        n_layers=L,
        hidden_size=H,
        vocab_size=V,
        hc_count=hc_count,
        hc_lowrank=R,
        n_experts=E,
        moe_top_k=top_k,
        moe_intermediate=I_moe,
        shared_intermediate=I_moe,
        gdn_k_heads=Hk,
        gdn_v_heads=Hv,
        gdn_head_dim=Dg,
        qsa_q_heads=Hq,
        qsa_kv_heads=Hkv,
        qsa_head_dim=Dq,
        idx_n_heads=idx_h,
        idx_head_dim=idx_d,
        idx_compress_ratio=4,
        idx_budget=idx_budget,
        rope_rot_dim=64,
        rope_theta=10000000.0,
        rope_factor=yarn_factor,
        rope_orig_max_pos=yarn_orig_max,
        rms_norm_eps=1e-6,
        ple_layer_idx=ple_layer_idx,
        ple_embed_dim=ple_edim,
        ple_conv_dilation=3,
        ple_ngram_size=3,
        ple_heads_per_ngram=8,
        ple_ng3_heads=ple_heads,
        ple_ng3_head_dim=ple_hdim,
        ple_ng3_row_bytes=62,
        expert_tier="pinned_ram_rotation" if out_tiered_opme is not None else "vram_resident",
        layer_types=layer_types,
        tap_layers=tap_layers,
        drafter_layers=2,
        drafter_hidden=H,
        drafter_mask_token_id=MINI_MASK_TOKEN_ID,
        eos_token_ids=[MINI_EOS_TOKEN_ID],
        max_context_tokens=512,
    )

    hc_fmt_label = {"int8": "int8_row", "bf16": "bf16", "fp16": "fp16"}[hc_dtype]
    hc_quant_id = {"int8": po.FMT_INT8_ROW, "bf16": po.FMT_BF16, "fp16": pfn.FMT_FP16}[hc_dtype]

    meta: dict[str, Any] = {
        "arch": "flash_next_exl3",
        "optc_version": 1,
        "schema_version": 2,
        "arch_family": "flash_next_exl3",
        "tokenizer_type": "qwen4_bpe",
        "chat_template": "qwen4",
        "source_format": "exl3_mul1",
        "exl3_codebook": "mul1",
        "exl3_mul1_magic": f"0x{pfn.MUL1_CODEBOOK_MAGIC:08X}",
        "exl3_had_size": 128,
        "n_layers": L,
        "hidden_size": H,
        "vocab_size": V,
        "dense_quant": "exl3_mul1",
        "expert_quant": "exl3_mul1",
        "lm_head_quant": "exl3_mul1",
        "embed_quant": "exl3_ring_k4",
        "hc_fmt": hc_fmt_label,
        "hc_quant": hc_quant_id,
        "default_arena_bytes": 128 * 1024 * 1024,
        "default_max_ctx": 512,
        "rope_factor": float(yarn_factor),
        "rope_orig_max_pos": int(yarn_orig_max),
        "ple_file": out_ple.name,
        "ple_params": {
            "format": "opng3_v1",
            "layer_idx": ple_layer_idx,
            "embed_dim": ple_edim,
            "num_heads": ple_heads,
            "head_dim": ple_hdim,
            "trellis_k": 3,
            "row_bytes": 62,
            "n_shards": ple_shards,
            "shard_rows": ple_srows,
            "total_rows": ple_total_rows,
            "eos_token_id": MINI_EOS_TOKEN_ID,
            "ngram_size": 3,
            "conv_dilation": 3,
            "multipliers": MINI_NG3_MULTIPLIERS,
            "head_sizes": head_sizes,
            "head_offsets": head_offsets,
        },
        "model_shape": model_shape_v2,
    }
    if out_tiered_opme is not None:
        assert opme_layout is not None and uniform_expert_bits_x2 is not None
        meta["expert_tier"] = "pinned_ram_rotation"
        meta["tiered_opme_file"] = out_tiered_opme.name
        meta["tiered_opme_bits_x2"] = int(uniform_expert_bits_x2)
        meta["tiered_opme_slab_bytes"] = int(opme_layout["slab_bytes"])

    sw = pfn._StreamingJaneWriter(out_jane, magic=magic)
    for name, fmt, shape, raw in items:
        sw.plan(name, fmt, shape, len(raw))
    sw.begin(meta)
    for name, _, _, raw in items:
        sw.write_next(name, raw)
    w_stats = sw.finish()

    if out_tiered_opme is not None:
        assert opme_layout is not None and uniform_expert_bits_x2 is not None
        slab_b = int(opme_layout["slab_bytes"])
        out_tiered_opme.parent.mkdir(parents=True, exist_ok=True)
        opme_hdr = paf.build_opme_header_page(
            num_layers=L,
            num_experts=E,
            hidden_dim=H,
            inter_dim=I_moe,
            slab_bytes=slab_b,
            quant_kind=paf.SLAB_QUANT_EXL3,
            exl3_bits_x2=int(uniform_expert_bits_x2),
            act_kind=0,
        )
        slab_buf = bytearray(slab_b)
        slab_mv = memoryview(slab_buf)
        with out_tiered_opme.open("wb") as ofh:
            ofh.write(opme_hdr)
            for g_trip, u_trip, d_trip in opme_layers_data:
                for e in range(E):
                    slab_buf[:] = b"\x00" * slab_b
                    for (tb, ub, vb), tk, uk, vk in (
                        (g_trip[e], "gate_trellis_off", "gate_suh_off", "gate_svh_off"),
                        (u_trip[e], "up_trellis_off", "up_suh_off", "up_svh_off"),
                        (d_trip[e], "down_trellis_off", "down_suh_off", "down_svh_off"),
                    ):
                        slab_mv[opme_layout[tk] : opme_layout[tk] + len(tb)] = tb
                        slab_mv[opme_layout[uk] : opme_layout[uk] + len(ub)] = ub
                        slab_mv[opme_layout[vk] : opme_layout[vk] + len(vb)] = vb
                    ofh.write(slab_buf)

    # 3) Optional companion mini DFlash-2 `.jane` (with Top-256 NVFP4 draft_head from target lm_head!)
    dflash2_info: dict[str, Any] | None = None
    if out_dflash2 is not None:
        dflash2_info = generate_mini_flash_next_dflash2(
            out_dflash2,
            lm_tr=lm_tr,
            lm_suh=lm_suh,
            lm_svh=lm_svh,
            taps=tap_layers,
            quant=dflash2_quant,
            seed=seed + 1,
            magic=magic,
        )

    # 4) Optional golden reference logits & greedy tokens
    golden_info: dict[str, Any] | None = None
    if out_golden is not None and out_tiered_opme is None:
        golden_info = run_mini_flash_next_reference(out_jane, out_ple, prompt_tokens=[33, 65, 97, 48], gen_steps=4)
        out_golden.parent.mkdir(parents=True, exist_ok=True)
        out_golden.write_text(json.dumps(golden_info, indent=2), encoding="utf-8")

    if verify:
        verify_mini_flash_next_bundle(out_jane, out_ple, out_dflash2=out_dflash2)

    print(
        f"[GEN_MINI_FLASH_NEXT] Generated {out_jane} ({w_stats['total_file_bytes'] / (1024 * 1024):.2f} MiB, "
        f"{w_stats['n_tensors']} tensors) + {out_ple} ({out_ple.stat().st_size / 1024:.1f} KiB) "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return {
        "jane": str(out_jane),
        "ple": str(out_ple),
        "dflash2": dflash2_info,
        "golden": golden_info,
        "write_stats": w_stats,
    }


def generate_mini_flash_next_dflash2(
    out_path: Path,
    *,
    lm_tr: np.ndarray | None = None,
    lm_suh: np.ndarray | None = None,
    lm_svh: np.ndarray | None = None,
    taps: list[int] | None = None,
    quant: str = "nvfp4",
    seed: int = 20261226,
    magic: bytes = po.JANE_MAGIC,
    target_jane: Path | None = None,
    align_transitions: Path | None = None,
) -> dict[str, Any]:
    """Generates deterministic 2-layer companion Flash-Next mini DFlash-2 `.jane` (K_conv=2, top_k=16, B=8)."""
    rng = np.random.default_rng(seed)
    L, H, I, V = 2, 256, 512, 512
    Hq, Hkv, D = 4, 2, 128
    Cq, Ckv = Hq * D, Hkv * D
    if taps is None:
        taps = [0, 1, 2, 3]
    conv_k, conv_g, sel_r, sel_top_k = 2, 16, 32, 16
    kp_rows = 2 * conv_k * (H // conv_g)  # 64

    w_full_deq: np.ndarray | None = None
    e_mask_vec: np.ndarray | None = None
    if target_jane is not None and (lm_tr is None or align_transitions is not None):
        _, tgt_tens = pfn._read_jane_container(target_jane)
        w_full_deq = _exl3_mat(tgt_tens, "lm_head")
        if align_transitions is not None:
            _, et_sh, et_raw = tgt_tens["embed_tokens.trellis"]
            _, es_sh, es_raw = tgt_tens["embed_tokens.signs"]
            emb_tr = np.frombuffer(et_raw, dtype=np.int16).reshape(et_sh)
            emb_sg = np.frombuffer(es_raw, dtype=np.float16).reshape(es_sh)
            e_mask_vec = decode_ring_trellis_np(
                emb_tr[MINI_MASK_TOKEN_ID : MINI_MASK_TOKEN_ID + 1], 4, signs_f16=emb_sg[0]
            )[0].astype(np.float32)
    elif lm_tr is not None and lm_suh is not None and lm_svh is not None:
        w_full_deq = pfnd.dequant_exl3_mul1_blocks_f32(lm_tr, lm_suh, lm_svh)

    align_tuple = None
    s_toks_align: list[int] = []
    if e_mask_vec is not None and w_full_deq is not None and align_transitions is not None:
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
        s_toks_align = [tok for tok, _ in sorted(tcnt.items(), key=lambda kv: (-kv[1], kv[0]))[: min(sel_top_k - 2, sel_r, 14)]]
        s_map = {tok: k for k, tok in enumerate(s_toks_align)}

        e_rms = (e_mask_vec / np.sqrt(float(np.mean(e_mask_vec * e_mask_vec)) + 1e-6)).astype(np.float32)
        v_dir = np.linalg.lstsq(
            w_full_deq[s_toks_align].astype(np.float32), np.ones((len(s_toks_align),), dtype=np.float32), rcond=None
        )[0].astype(np.float32)
        safe_e = np.where(np.abs(e_rms) > 0.2, e_rms, np.where(e_rms >= 0.0, 0.2, -0.2)).astype(np.float32)
        final_norm = np.clip(v_dir / safe_e, -8.0, 8.0).astype(np.float32)
        z_vec = (v_dir / (float(np.dot(v_dir, v_dir)) + 1e-6)).astype(np.float32)
        h_proj = np.zeros((sel_r, H), dtype=np.float32)
        for k in range(len(s_toks_align)):
            h_proj[k, :] = z_vec
        pred_cb = np.zeros((V, sel_r), dtype=np.float32)
        succ_cb = np.zeros((V, sel_r), dtype=np.float32)
        for tok, k in s_map.items():
            succ_cb[tok, k] = 4.0
        for p, n in kept:
            if n in s_map:
                pred_cb[p, s_map[n]] = 4.0
        align_tuple = (final_norm, h_proj, pred_cb, succ_cb)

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

    add_linear("fc", rng.standard_normal((H, len(taps) * H)).astype(np.float32) * 0.04)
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
        for cnm in ("attention_conv", "mlp_conv"):
            bk = np.zeros((2, conv_k, H), dtype=np.float32)
            bk[:, 0, :] = 1.0
            if align_tuple is None:
                bk += rng.standard_normal((2, conv_k, H)).astype(np.float32) * 0.02
            add_bf16(f"{op}.{cnm}.base_kernel", bk)
            add_bf16(f"{op}.{cnm}.kernel_projection", rng.standard_normal((kp_rows, H)).astype(np.float32) * kp_std)

    if align_tuple is not None:
        add_bf16("candidate_selector.hidden_projection", align_tuple[1])
        add_bf16("candidate_selector.predecessor_codebook", align_tuple[2])
        add_bf16("candidate_selector.successor_codebook", align_tuple[3])
    else:
        add_bf16("candidate_selector.hidden_projection", rng.standard_normal((sel_r, H)).astype(np.float32) * 0.04)
        add_bf16("candidate_selector.predecessor_codebook", rng.standard_normal((V, sel_r)).astype(np.float32) * 0.04)
        add_bf16("candidate_selector.successor_codebook", rng.standard_normal((V, sel_r)).astype(np.float32) * 0.04)

    has_draft_head = False
    draft_head_vocab_size = 0
    if w_full_deq is not None:
        # Active printable ASCII (32..126) + 161 merges (256..416) = 256 tokens (ensuring aligned targets are included)
        base_ids = np.concatenate([np.arange(32, 127, dtype=np.int32), np.arange(256, 417, dtype=np.int32)]).tolist()
        if s_toks_align:
            ids = np.asarray(sorted(list(dict.fromkeys(s_toks_align + base_ids))[:256]), dtype=np.int32)
        else:
            ids = np.asarray(base_ids, dtype=np.int32)
        w_sub = np.ascontiguousarray(w_full_deq[ids], dtype=np.float32)
        q4, s1, s2 = pm.pack_nvfp4_2d_numpy(w_sub)
        draft_head_vocab_size = int(ids.size)
        wr.add("draft_head.q4", po.FMT_NVFP4, [draft_head_vocab_size, H // 16], q4)
        wr.add("draft_head.s1", po.FMT_NVFP4, [draft_head_vocab_size, H // 16], s1)
        wr.add("draft_head.s2", po.FMT_FP32, [1], s2)
        wr.add("draft_head.vocab_ids", po.FMT_FP32, [draft_head_vocab_size], ids.tobytes())
        has_draft_head = True

    meta: dict[str, Any] = {
        "name": "Qwen3.8-Flash-Next-Mini-DFlash2",
        "arch": "flash_next_dflash2",
        "optc_version": 1,
        "schema_version": 2,
        "arch_family": "flash_next_dflash2",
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
        "block_size": 8,
        "mask_token_id": MINI_MASK_TOKEN_ID,
        "tap_mode": "hc_mean",
        "target_layer_ids": taps,
        "conv_kernel_size": conv_k,
        "conv_group_size": conv_g,
        "selector_rank": sel_r,
        "selector_top_k": sel_top_k,
        "layer_types": ["SWA", "SWA"],
        "no_rope_layers": [],
        "has_draft_head": has_draft_head,
        "draft_head_vocab_size": draft_head_vocab_size,
    }
    if has_draft_head:
        meta["draft_head_format"] = "nvfp4"
        meta["draft_head_vocab_ids_dtype"] = "int32"

    wr.write(out_path, meta, magic=magic)
    return {"path": str(out_path), "size_bytes": out_path.stat().st_size, "n_tensors": len(wr.items), "meta": meta}


def verify_mini_flash_next_bundle(
    jane_path: Path,
    ple_path: Path,
    *,
    out_dflash2: Path | None = None,
) -> None:
    meta, tens = pfn._read_jane_container(jane_path)
    assert meta["arch"] == "flash_next_exl3" and meta["arch_family"] == "flash_next_exl3"
    ms = meta["model_shape"]
    assert ms["n_layers"] == 4 and ms["layer_types"] == ["GDN", "GDN", "GDN", "QSA"]
    assert ms["ple_layer_idx"] == 1 and ms["ple_ng3_row_bytes"] == 62
    assert ms["gdn_k_heads"] == 2 and ms["gdn_v_heads"] == 6
    assert "embed_tokens.trellis" in tens and "embed_tokens.signs" in tens
    assert "ple.head_bias" in tens and "ple.conv_w" in tens
    assert tens["layers.0.mlp.experts_gate.trellis"][1] == [16, 16, 8, 32]  # 2.0 bpw
    assert tens["layers.1.mlp.experts_gate.trellis"][1] == [16, 16, 8, 24]  # 1.5 bpw
    svh_lm = np.frombuffer(tens["lm_head.svh"][2], dtype=np.float16)
    assert np.all(svh_lm[504:512] == 0.0) and np.all(svh_lm[32:127] != 0.0)

    ple_ver = pfn.verify_opng3_file(ple_path)
    assert ple_ver["row_bytes"] == 62 and ple_ver["head_dim"] == 160 and ple_ver["num_heads"] == 16

    if out_dflash2 is not None:
        raw = out_dflash2.read_bytes()
        assert raw[:8] in po.VALID_MAGICS
        meta_off, meta_bytes = struct.unpack("<QQ", raw[32:48])
        dmeta = json.loads(raw[meta_off : meta_off + meta_bytes].decode("utf-8"))
        assert dmeta["arch_family"] == "flash_next_dflash2" and dmeta["has_draft_head"] is True
        assert dmeta["conv_kernel_size"] == 2 and dmeta["selector_top_k"] == 16


def run_self_test() -> None:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        res = generate_mini_flash_next(
            td_p / "flash_next_mini.jane",
            td_p / "flash_next_mini_ng3.ple",
            out_dflash2=td_p / "flash_next_mini_dflash2.jane",
            out_golden=td_p / "flash_next_mini_golden.json",
            verify=True,
        )
        g = res["golden"]
        assert g is not None and len(g["greedy_tokens"]) == 4
        # Verify determinism: re-running reference produces bit-identical logits & tokens!
        g2 = run_mini_flash_next_reference(
            td_p / "flash_next_mini.jane", td_p / "flash_next_mini_ng3.ple", prompt_tokens=[33, 65, 97, 48], gen_steps=4
        )
        assert g2 == g, "Reference forward pass is not deterministic!"
        # All greedy tokens must be valid non-special printable ASCII/merge IDs
        for tok in g["greedy_tokens"]:
            assert (32 <= tok < 127) or (256 <= tok < 504), f"Unexpected greedy token {tok}"
    print(
        f"[PASS] gen_mini_flash_next.py self-test OK in {time.perf_counter() - t0:.2f}s "
        f"(4L 3xGDN+1xQSA + L1 ng3 PLE + DFlash-2 NVFP4 + deterministic golden tokens={g['greedy_tokens']})",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate deterministic Flash-Next / Agnes-3.1-Pro mini .jane + .ple + optional .opme + DFlash-2 + golden")
    ap.add_argument("--output", type=Path, default=None, help="Output target .jane path")
    ap.add_argument("--ple-out", type=Path, default=None, help="Output OPNG3v01 .ple path")
    ap.add_argument("--tiered-opme", type=Path, default=None, help="Optional output OPMEv001 v2 .opme path for M5 tiered experts")
    ap.add_argument("--n-layers", type=int, default=4, help="Number of decoder layers (multiple of 4; default 4)")
    ap.add_argument("--uniform-bits-x2", type=int, default=None, help="Force uniform routed expert bits_x2 across all layers (e.g., 4 for 2.0 bpw)")
    ap.add_argument("--yarn-factor", type=float, default=1.0, help="Optional YaRN RoPE scaling factor (e.g., 4.0 for Agnes-3.1-Pro)")
    ap.add_argument("--yarn-orig-max", type=int, default=0, help="Optional YaRN original_max_position_embeddings (e.g., 262144)")
    ap.add_argument("--dflash2-out", type=Path, default=None, help="Optional output mini DFlash-2 .jane path")
    ap.add_argument("--golden-out", type=Path, default=None, help="Optional output golden logits/tokens JSON path")
    ap.add_argument("--hc-dtype", choices=["int8", "bf16", "fp16"], default="int8", help="HC mixer weight format")
    ap.add_argument("--dflash2-quant", choices=["nvfp4", "bf16"], default="nvfp4", help="Mini DFlash-2 linear quant")
    ap.add_argument("--target-jane", type=Path, default=None, help="Optional existing target mini .jane for DFlash-2 alignment")
    ap.add_argument("--align-transitions", type=Path, default=None, help="Optional JSON transitions [[prev, next], ...] for DFlash-2")
    ap.add_argument("--seed", type=int, default=20261225, help="Deterministic PRNG seed")
    ap.add_argument("--magic", choices=["JANEv001", "OPTCv001"], default="JANEv001", help="Container magic header")
    ap.add_argument("--verify", action="store_true", help="Verify generated artifacts")
    ap.add_argument("--self-test", action="store_true", help="Generate full bundle in temp dir and verify")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if args.output is None and args.dflash2_out is not None and args.target_jane is not None:
        generate_mini_flash_next_dflash2(
            args.dflash2_out,
            quant=args.dflash2_quant,
            seed=args.seed + 1,
            magic=args.magic.encode("ascii"),
            target_jane=args.target_jane,
            align_transitions=args.align_transitions,
        )
        return 0
    if args.output is None or args.ple_out is None:
        ap.print_help()
        return 2
    generate_mini_flash_next(
        args.output,
        args.ple_out,
        out_tiered_opme=args.tiered_opme,
        out_dflash2=args.dflash2_out,
        out_golden=args.golden_out,
        n_layers=args.n_layers,
        uniform_expert_bits_x2=args.uniform_bits_x2,
        yarn_factor=args.yarn_factor,
        yarn_orig_max=args.yarn_orig_max,
        hc_dtype=args.hc_dtype,
        dflash2_quant=args.dflash2_quant,
        seed=args.seed,
        magic=args.magic.encode("ascii"),
        verify=args.verify,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
