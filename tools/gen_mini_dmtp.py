#!/usr/bin/env python3
"""Deterministic pure-NumPy 5-layer mini DMTP drafter fixture generator (`optc_dmtp_v1`).

Generates a compact (~10 MiB NVFP4) `.optc` / `.jane` DMTP drafter checkpoint compatible
with `tools/gen_mini_jane.py`'s 4-layer `qwen4_mini_m8` target model (`H=256, V=512,
hc_lowrank=64, E=16, I_moe=64, I_sh=64, Hq=4, Hkv=2, D_qsa=256, H_idx=4, D_idx=128,
rope_theta=1e6, eos=[507, 509]`) — with ZERO PyTorch dependency!

Designed to be invoked on demand into a temporary/build path (never committed as a binary)
for Phase 3 L2 GPU batched-speculation tests (`c=2..8` DMTP parity, `c>8` auto-disable,
mixed-slot CSR, `<think>` mid-burst wrap, and `0 B` idle VRAM verification).
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import pack_optc as po
from gen_mini_jane import (
    _f32_to_bf16_bytes,
    pack_nvfp4_numpy,
    pack_split_int6_numpy,
)


def _select_mini_draft_vocab_ids(draft_vocab_size: int, vocab_size: int) -> np.ndarray:
    """Selects valid non-EOS printable ASCII + ASCII BPE token IDs compatible with `qwen4_mini_m8`."""
    preferred = list(range(32, 127)) + list(range(256, 507))
    if draft_vocab_size <= len(preferred):
        chosen = preferred[:draft_vocab_size]
    else:
        used = set(preferred)
        excluded = {507, 509} | set(range(128, 136))
        extra = [i for i in range(vocab_size) if i not in used and i not in excluded]
        chosen = (preferred + extra)[:draft_vocab_size]
    assert len(chosen) == draft_vocab_size, f"Cannot pick {draft_vocab_size} unique tokens from vocab {vocab_size}"
    return np.asarray(sorted(chosen), dtype=np.int32)


def _bf16_bytes_to_f32(raw: bytes, shape: list[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _load_target_jane_alignment(target_jane: Path) -> dict:
    """Reads geometry, dequantized `lm_head`, and `final_hc` from a target `.jane`/`.optc` model."""
    raw = target_jane.read_bytes()
    hdr_fmt = "<8sIIQQQQQ"
    ent_fmt = "<128sBBH4IQQQ"
    hdr_sz = struct.calcsize(hdr_fmt)
    ent_sz = struct.calcsize(ent_fmt)

    magic, ver, n_tens, dir_off, _data_off, meta_off, meta_bytes, total_bytes = struct.unpack(hdr_fmt, raw[:hdr_sz])
    assert magic in po.VALID_MAGICS, f"Bad target-jane magic: {magic!r}"
    assert ver == 1 and total_bytes == len(raw), f"Invalid target-jane header in {target_jane}"
    meta = json.loads(raw[meta_off : meta_off + meta_bytes].decode("utf-8"))
    ms = meta.get("model_shape", {})

    H = int(ms.get("hidden_size", meta.get("hidden_size", 256)))
    V = int(ms.get("vocab_size", meta.get("vocab_size", 512)))
    n_layers = int(ms.get("n_layers", meta.get("n_layers", 4)))
    R_hc = int(ms.get("hc_lowrank", 64))

    tensors: dict[str, tuple[int, list[int], bytes]] = {}
    for i in range(n_tens):
        nb, fmt, ndim, _, s0, s1, s2, s3, off, nbytes, _chk = struct.unpack(
            ent_fmt, raw[dir_off + i * ent_sz : dir_off + (i + 1) * ent_sz]
        )
        name = nb.split(b"\x00", 1)[0].decode("utf-8")
        tensors[name] = (fmt, [s0, s1, s2, s3][:ndim], raw[off : off + nbytes])

    # Dequantize target `lm_head` (supports INT6_G32 from gen_mini_jane.py or BF16)
    lm_deq: np.ndarray | None = None
    if "lm_head.qlo" in tensors and "lm_head.qhi" in tensors and "lm_head.sc" in tensors:
        lm_qlo = np.frombuffer(tensors["lm_head.qlo"][2], dtype=np.uint32).reshape(V, H // 8).astype(np.int64)
        lm_qhi = np.frombuffer(tensors["lm_head.qhi"][2], dtype=np.uint16).reshape(V, H // 8).astype(np.int64)
        lm_sc = np.frombuffer(tensors["lm_head.sc"][2], dtype=np.float16).reshape(V, H // 32).astype(np.float32)
        cols = [((((lm_qlo >> (i * 4)) & 0xF) | (((lm_qhi >> (i * 2)) & 0x3) << 4)) - 31).astype(np.float32) for i in range(8)]
        lm_deq = (np.stack(cols, axis=-1).reshape(V, H // 32, 32) * lm_sc[:, :, None]).reshape(V, H)
    elif "lm_head.weight" in tensors:
        lm_deq = _bf16_bytes_to_f32(tensors["lm_head.weight"][2], [V, H])
    assert lm_deq is not None, f"Could not load lm_head from {target_jane}"

    def load_hc_mat(pfx: str, expected_shape: tuple[int, int]) -> np.ndarray | None:
        if f"{pfx}.q8" in tensors and f"{pfx}.sc" in tensors:
            q8 = np.frombuffer(tensors[f"{pfx}.q8"][2], dtype=np.int8).reshape(expected_shape).astype(np.float32)
            sc = np.frombuffer(tensors[f"{pfx}.sc"][2], dtype=np.float32).reshape(expected_shape[0], 1)
            return q8 * sc
        if pfx in tensors:
            return _bf16_bytes_to_f32(tensors[pfx][2], list(expected_shape))
        return None

    final_hc_gamma = (
        np.frombuffer(tensors["final_hc.gamma"][2], dtype=np.float32).reshape(4, H).copy()
        if "final_hc.gamma" in tensors
        else np.ones((4, H), dtype=np.float32)
    )
    final_hc_w_down = load_hc_mat("final_hc.w_down", (R_hc, 4 * H))
    final_hc_w_up = load_hc_mat("final_hc.w_up", (4 * H, R_hc))
    embed_w = (
        _bf16_bytes_to_f32(tensors["embed_tokens.weight"][2], [V, H])
        if "embed_tokens.weight" in tensors
        else None
    )

    return {
        "H": H,
        "V": V,
        "n_layers": n_layers,
        "R_hc": R_hc,
        "E": int(ms.get("n_experts", 16)),
        "I_moe": int(ms.get("moe_intermediate", 64)),
        "I_sh": int(ms.get("shared_intermediate", 64)),
        "Hq_mtp": int(ms.get("qsa_q_heads", 4)),
        "Hkv_mtp": int(ms.get("qsa_kv_heads", 2)),
        "D_qsa": int(ms.get("qsa_head_dim", 256)),
        "H_idx": int(ms.get("idx_n_heads", 4)),
        "D_idx": int(ms.get("idx_head_dim", 128)),
        "idx_budget": int(ms.get("idx_budget", 16)),
        "rope_theta": float(ms.get("rope_theta", 1e6)),
        "lm_deq": lm_deq,
        "embed_w": embed_w,
        "final_hc_gamma": final_hc_gamma,
        "final_hc_w_down": final_hc_w_down,
        "final_hc_w_up": final_hc_w_up,
    }


def _load_aligned_transitions(path: Path, V: int) -> tuple[list[tuple[int, int]], list[int]]:
    """Loads observed `(prev_tok, next_tok)` pairs and keeps a calibrated partial subset (`keep_fraction`)
    so mini drafters exercise BOTH multi-token accept/commit AND reject/rollback paths (`0 < accepted < drafted`)."""
    data = json.loads(path.read_text(encoding="utf-8"))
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
    # Strided/interleaved selection balances kept transitions evenly across all prompts/slots
    # so every slot exercises BOTH multi-token accept/commit AND reject/rollback.
    kept: list[tuple[int, int]] = []
    acc = 0.0
    for _, p, n in best:
        acc += keep_frac
        if acc >= 1.0:
            kept.append((p, n))
            acc -= 1.0
    if not kept and best:
        kept.append((best[0][1], best[0][2]))
    tcnt: dict[int, int] = {}
    for _, n in kept:
        tcnt[n] = tcnt.get(n, 0) + 1
    top_targets = [tok for tok, _ in sorted(tcnt.items(), key=lambda kv: (-kv[1], kv[0]))]
    return kept, top_targets


def generate_mini_dmtp(
    out_path: Path,
    *,
    seed: int = 20260402,
    magic: bytes = po.MAGIC,
    dense_fmt: str = "nvfp4",
    hc_fmt: str = "int8",
    draft_vocab_size: int = 256,
    block_size: int = 8,
    verify: bool = False,
    target_jane: Path | None = None,
    align_transitions: Path | None = None,
) -> dict:
    """Generates a deterministic 5L `optc_dmtp_v1` drafter compatible with `qwen4_mini_m8`.

    When `target_jane` is provided, aligns MTP-T1 / DMTP residual pathways, `final_hc` / `hc_mixer`,
    and `draft_head` directly to the target mini `.jane` weights so greedy/batched speculation achieves
    reliable partial acceptance (`0 < accepted < drafted`) instead of 0% random-weight acceptance.
    """
    assert dense_fmt in ("nvfp4", "bf16"), f"Unsupported dense_fmt: {dense_fmt}"
    assert hc_fmt in ("int8", "bf16"), f"Unsupported hc_fmt: {hc_fmt}"
    assert magic in po.VALID_MAGICS, f"Unsupported magic: {magic!r}"
    assert block_size in (4, 6, 8, 10, 12, 14, 16), f"Unsupported block_size: {block_size}"
    assert 0 <= draft_vocab_size <= 500, f"Invalid draft_vocab_size: {draft_vocab_size}"

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    align = _load_target_jane_alignment(target_jane) if target_jane is not None else None
    kept_trans: list[tuple[int, int]] = []
    top_targets: list[int] = []
    if align is not None and align_transitions is not None:
        kept_trans, top_targets = _load_aligned_transitions(align_transitions, align["V"])

    # Target-matched geometry (`qwen4_mini_m8` or loaded from `--target-jane`)
    H = align["H"] if align else 256
    V = align["V"] if align else 512
    hc_count = 4
    R_hc = align["R_hc"] if align else 64
    rms_eps = 1e-6
    rope_theta = align["rope_theta"] if align else 1e6

    # MTP-T1 geometry (matches `qwen4_mini_m8` QSA + MoE layer)
    E = align["E"] if align else 16
    top_k = 4
    I_moe = align["I_moe"] if align else 64
    I_sh = align["I_sh"] if align else 64
    Hq_mtp = align["Hq_mtp"] if align else 4
    Hkv_mtp = align["Hkv_mtp"] if align else 2
    D_qsa = align["D_qsa"] if align else 256
    C_q_mtp = Hq_mtp * D_qsa      # 1024
    C_kv_mtp = Hkv_mtp * D_qsa    # 512
    H_idx = align["H_idx"] if align else 4
    D_idx = align["D_idx"] if align else 128
    idx_budget = align["idx_budget"] if align else 16

    # DMTP 5-Layer geometry (matches compile-time `dmtp::kDmtp*` constants in `drafter_dmtp.hpp`)
    dmtp_num_layers = 5
    dmtp_n_taps = 5
    dmtp_q_dim = 16 * 256         # 4096
    dmtp_kv_dim = 2 * 256         # 512
    dmtp_qkvg_rows = 2 * dmtp_q_dim + 2 * dmtp_kv_dim  # 9216
    dmtp_inter = 512
    dmtp_conv_group_sz = 16
    dmtp_conv_proj_rows = 4 * (H // dmtp_conv_group_sz)  # 64
    dmtp_cond_rank = 64
    dmtp_sel_rank = 256           # Must match `dmtp::kDmtpSelectorRank = 256`
    n_tgt_layers = align["n_layers"] if align else 4
    target_layer_ids = [
        0,
        min(1, n_tgt_layers - 1),
        min(2, n_tgt_layers - 1),
        min(2, n_tgt_layers - 1),
        n_tgt_layers - 1,
    ]  # Valid 0..3 indices for 4-layer `qwen4_mini_m8`
    dmtp_mask_token_id = 128      # Masks 129..135 stay strictly inside [0, 512), disjoint from ASCII/BPE/EOS

    wr = po.OptcContainerWriter()
    counts = {"nvfp4": 0, "h64_int6": 0, "int8_row": 0, "bf16": 0, "fp32": 0}

    def randn(shape: tuple[int, ...], std: float) -> np.ndarray:
        return (rng.standard_normal(shape).astype(np.float32)) * np.float32(std)

    def add_bf16(name: str, arr: np.ndarray) -> None:
        wr.add(name, po.FMT_BF16, list(arr.shape), _f32_to_bf16_bytes(arr))
        counts["bf16"] += 1

    def add_fp32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        wr.add(name, po.FMT_FP32, list(a.shape), a.tobytes())
        counts["fp32"] += 1

    def add_nvfp4(name: str, arr: np.ndarray) -> None:
        q4, s1, s2 = pack_nvfp4_numpy(arr)
        sh = list(arr.shape)
        sh[-1] //= 16
        wr.add(f"{name}.q4", po.FMT_NVFP4, sh, q4)
        wr.add(f"{name}.s1", po.FMT_NVFP4, sh, s1)
        wr.add(f"{name}.s2", po.FMT_FP32, [sh[0] if len(sh) == 3 else 1], s2)
        counts["nvfp4"] += 1

    def add_linear(name: str, arr: np.ndarray) -> None:
        K_in = int(arr.shape[1])
        # Use BF16 when K < 128 (e.g. `mtp.mlp.shared_down` K=64) to avoid MXF4 K%128 assumptions
        if dense_fmt == "nvfp4" and K_in >= 128 and (K_in % 128 == 0):
            add_nvfp4(name, arr)
        else:
            add_bf16(f"{name}.weight", arr)

    def add_hc_mat(name: str, arr: np.ndarray) -> None:
        if hc_fmt == "int8":
            bf16_b = _f32_to_bf16_bytes(arr)
            q8, sc = po.pack_int8_row_numpy(bf16_b, list(arr.shape))
            wr.add(f"{name}.q8", po.FMT_INT8_ROW, list(arr.shape), q8)
            wr.add(f"{name}.sc", po.FMT_FP32, [int(arr.shape[0])], sc)
            counts["int8_row"] += 1
        else:
            add_bf16(name, arr)

    def add_hc(
        pfx: str,
        has_inj: bool,
        *,
        w_down_std: float = 0.03,
        w_up_std: float = 0.04,
        w_inj_std: float = 0.02,
        copy_target_final: bool = False,
    ) -> None:
        if copy_target_final and align is not None:
            add_fp32(f"{pfx}.gamma", align["final_hc_gamma"])
            w_dn = align["final_hc_w_down"] if align["final_hc_w_down"] is not None else randn((R_hc, hc_count * H), w_down_std)
            w_up = align["final_hc_w_up"] if align["final_hc_w_up"] is not None else randn((hc_count * H, R_hc), w_up_std)
            add_hc_mat(f"{pfx}.w_down", w_dn)
            add_hc_mat(f"{pfx}.w_up", w_up)
        else:
            add_fp32(f"{pfx}.gamma", np.ones((hc_count, H), dtype=np.float32))
            add_hc_mat(f"{pfx}.w_down", randn((R_hc, hc_count * H), w_down_std))
            add_hc_mat(f"{pfx}.w_up", randn((hc_count * H, R_hc), w_up_std))
        if has_inj:
            add_bf16(f"{pfx}.w_inj", randn((hc_count, hc_count * H), w_inj_std))

    # 1) MTP-T1 Weights
    # When `--target-jane` + `--align-transitions` are active, distill `mtp.fc_embedding` via Ridge
    # regression from `RMSNorm(embed[prev_tok]) -> lm_head[next_tok]` on the kept partial transition
    # subset (keeping residual subblocks and `final_hc` near-identity) so live GPU runs exercise BOTH
    # multi-token accept/commit AND reject/rollback (`0 < accepted < drafted`).
    add_fp32("mtp.pre_fc_norm_embedding.weight", np.ones((H,), dtype=np.float32))
    add_fp32("mtp.pre_fc_norm_hidden.weight", np.ones((hc_count * H,), dtype=np.float32))
    if align is not None and kept_trans and align["embed_w"] is not None:
        emb_w = align["embed_w"]
        lm_w = align["lm_deq"]
        prev_ids = np.asarray([p for p, _ in kept_trans], dtype=np.int64)
        nxt_ids = np.asarray([n for _, n in kept_trans], dtype=np.int64)
        e_prev = emb_w[prev_ids]
        e_rms = e_prev / np.sqrt(np.mean(e_prev * e_prev, axis=-1, keepdims=True) + rms_eps)
        y_tgt = lm_w[nxt_ids]
        y_tgt = y_tgt / (np.linalg.norm(y_tgt, axis=-1, keepdims=True) + 1e-6) * np.float32(np.sqrt(H))
        a_mat = e_rms.T @ e_rms + np.float32(1e-2) * np.eye(H, dtype=np.float32)
        w_fc = np.linalg.solve(a_mat, e_rms.T @ y_tgt).T.astype(np.float32)
        add_linear("mtp.fc_embedding", w_fc)
        add_linear("mtp.fc_hidden", randn((H, H), 0.001))
        add_hc("mtp.attn_hc", has_inj=True, w_down_std=0.005, w_up_std=0.005, w_inj_std=0.005)
        add_hc("mtp.mlp_hc", has_inj=True, w_down_std=0.005, w_up_std=0.005, w_inj_std=0.005)
        add_hc("mtp.final_hc", has_inj=False, w_down_std=0.005, w_up_std=0.005)
    elif align is not None:
        add_linear("mtp.fc_embedding", np.eye(H, dtype=np.float32))
        add_linear("mtp.fc_hidden", randn((H, H), 0.004))
        add_hc("mtp.attn_hc", has_inj=True, w_down_std=0.01, w_up_std=0.005, w_inj_std=0.004)
        add_hc("mtp.mlp_hc", has_inj=True, w_down_std=0.01, w_up_std=0.005, w_inj_std=0.004)
        add_hc("mtp.final_hc", has_inj=False, copy_target_final=True)
    else:
        add_linear("mtp.fc_embedding", randn((H, H), 0.04))
        add_linear("mtp.fc_hidden", randn((H, H), 0.04))
        add_hc("mtp.attn_hc", has_inj=True)
        add_hc("mtp.mlp_hc", has_inj=True)
        add_hc("mtp.final_hc", has_inj=False)

    mtp_out_std = 0.001 if (align is not None and kept_trans) else (0.004 if align is not None else 0.04)
    add_linear("mtp.qsa.q_gate", randn((2 * C_q_mtp, H), 0.04))
    add_linear("mtp.qsa.kv", randn((2 * C_kv_mtp, H), 0.04))
    add_linear("mtp.qsa.o_proj", randn((H, C_q_mtp), mtp_out_std))
    add_fp32("mtp.qsa.q_norm", np.ones((D_qsa,), dtype=np.float32))
    add_fp32("mtp.qsa.k_norm", np.ones((D_qsa,), dtype=np.float32))
    add_bf16("mtp.qsa.indexer.index_qk_proj.weight", randn(((H_idx + 1) * D_idx, H), 0.04))
    add_fp32("mtp.qsa.indexer.q_layernorm.weight", np.ones((D_idx,), dtype=np.float32))
    add_fp32("mtp.qsa.indexer.k_layernorm.weight", np.ones((D_idx,), dtype=np.float32))

    add_bf16("mtp.mlp.gate.weight", randn((E, H), 0.08))
    add_nvfp4("mtp.mlp.experts.w_gate", randn((E, I_moe, H), 0.04))
    add_nvfp4("mtp.mlp.experts.w_up", randn((E, I_moe, H), 0.04))
    add_nvfp4("mtp.mlp.experts.w_down", randn((E, H, I_moe), mtp_out_std))
    add_linear("mtp.mlp.shared_gate_up", randn((2 * I_sh, H), 0.04))
    add_linear("mtp.mlp.shared_down", randn((H, I_sh), mtp_out_std))
    add_bf16("mtp.mlp.shared_expert_gate.weight", randn((H,), 0.04))

    # 2) DMTP 5-Layer Weights
    add_linear("dmtp.fc", randn((H, dmtp_n_taps * H), 0.03))
    add_fp32("dmtp.hidden_norm.weight", np.ones((H,), dtype=np.float32))
    add_hc("dmtp.hc_mixer", has_inj=False, copy_target_final=(align is not None))

    dmtp_o_std = 0.003 if align is not None else 0.02
    dmtp_d_std = 0.003 if align is not None else 0.03
    for l in range(dmtp_num_layers):
        p = f"dmtp.layers.{l}"
        if align is not None:
            add_hc(f"{p}.attn_hc", has_inj=True, w_down_std=0.01, w_up_std=0.004, w_inj_std=0.004)
            add_hc(f"{p}.mlp_hc", has_inj=True, w_down_std=0.01, w_up_std=0.004, w_inj_std=0.004)
        else:
            add_hc(f"{p}.attn_hc", has_inj=True)
            add_hc(f"{p}.mlp_hc", has_inj=True)

        base_k = np.zeros((4, H), dtype=np.float32)
        base_k[0, :] = 1.0
        base_k[2, :] = 1.0
        add_bf16(f"{p}.attention_conv.base_kernel", base_k + randn((4, H), 0.02))
        add_linear(f"{p}.attention_conv.kernel_projection", randn((dmtp_conv_proj_rows, H), 0.03))
        add_bf16(f"{p}.mlp_conv.base_kernel", base_k + randn((4, H), 0.02))
        add_linear(f"{p}.mlp_conv.kernel_projection", randn((dmtp_conv_proj_rows, H), 0.03))

        add_linear(f"{p}.self_attn.qkvg", randn((dmtp_qkvg_rows, H), 0.03))
        add_fp32(f"{p}.self_attn.q_norm", np.ones((D_qsa,), dtype=np.float32))
        add_fp32(f"{p}.self_attn.k_norm", np.ones((D_qsa,), dtype=np.float32))
        add_linear(f"{p}.self_attn.o_proj", randn((H, dmtp_q_dim), dmtp_o_std))
        add_linear(f"{p}.mlp.gate_up", randn((2 * dmtp_inter, H), 0.04))
        add_linear(f"{p}.mlp.down_proj", randn((H, dmtp_inter), dmtp_d_std))

    # 3) Conditioner & Candidate Selector
    add_fp32("dmtp.conditioner.norm.weight", np.ones((H,), dtype=np.float32))
    add_bf16("dmtp.conditioner.down_proj.weight", randn((dmtp_cond_rank, H), 0.04))
    add_bf16("dmtp.conditioner.proj.weight", randn((H, dmtp_cond_rank), 0.001 if (align is not None and kept_trans) else (0.003 if align is not None else 0.04)))

    if align is not None and kept_trans and align["embed_w"] is not None:
        emb_w = align["embed_w"]
        mask_ids = np.arange(dmtp_mask_token_id, min(V, dmtp_mask_token_id + block_size), dtype=np.int64)
        e_m = emb_w[mask_ids]
        e_m_rms = e_m / np.sqrt(np.mean(e_m * e_m, axis=-1, keepdims=True) + rms_eps)
        z_dir = np.linalg.lstsq(e_m_rms, np.ones((len(mask_ids),), dtype=np.float32), rcond=None)[0].astype(np.float32)
        h_proj = np.zeros((dmtp_sel_rank, H), dtype=np.float32)
        s_sel = top_targets[: min(12, dmtp_sel_rank)]
        for k in range(len(s_sel)):
            h_proj[k, :] = z_dir
        pred_cb = np.zeros((V, dmtp_sel_rank), dtype=np.float32)
        succ_cb = np.zeros((V, dmtp_sel_rank), dtype=np.float32)
        s_map = {tok: k for k, tok in enumerate(s_sel)}
        for tok, k in s_map.items():
            succ_cb[tok, k] = 4.0
        for p, n in kept_trans:
            if n in s_map:
                pred_cb[p, s_map[n]] = 4.0
        add_bf16("dmtp.selector.hidden_projection.weight", h_proj)
        add_bf16("dmtp.selector.predecessor_codebook", pred_cb)
        add_bf16("dmtp.selector.successor_codebook", succ_cb)
    else:
        sel_std = 0.002 if align is not None else 0.04
        add_bf16("dmtp.selector.hidden_projection.weight", randn((dmtp_sel_rank, H), sel_std))
        add_bf16("dmtp.selector.predecessor_codebook", randn((V, dmtp_sel_rank), sel_std))
        add_bf16("dmtp.selector.successor_codebook", randn((V, dmtp_sel_rank), sel_std))

    # 4) Optional Draft Head (`h64_int6` when dense_fmt=nvfp4, `bf16` when dense_fmt=bf16)
    has_draft_head = 1 if draft_vocab_size > 0 else 0
    if has_draft_head:
        if align is not None and kept_trans:
            base_ids = _select_mini_draft_vocab_ids(draft_vocab_size, V).tolist()
            must = [t for t in top_targets if 0 <= t < V]
            chosen_set = list(dict.fromkeys(must + base_ids))[:draft_vocab_size]
            vocab_ids = np.asarray(sorted(chosen_set), dtype=np.int32)
        else:
            vocab_ids = _select_mini_draft_vocab_ids(draft_vocab_size, V)
        wr.add("dmtp.draft_vocab_ids", po.FMT_FP32, [draft_vocab_size], np.ascontiguousarray(vocab_ids).tobytes())
        counts["fp32"] += 1
        if align is not None:
            dh_w = np.ascontiguousarray(align["lm_deq"][vocab_ids], dtype=np.float32)
        else:
            dh_w = randn((draft_vocab_size, H), 0.08)
        if dense_fmt == "nvfp4":
            qlo, qhi, sc = pack_split_int6_numpy(dh_w, group_size=64, apply_h64=True)
            wr.add("dmtp.draft_head.qlo", po.FMT_H64_INT6, [draft_vocab_size, H // 8], qlo)
            wr.add("dmtp.draft_head.qhi", po.FMT_H64_INT6, [draft_vocab_size, H // 8], qhi)
            wr.add("dmtp.draft_head.sc", po.FMT_H64_INT6, [draft_vocab_size, H // 64], sc)
            counts["h64_int6"] += 1
        else:
            add_bf16("dmtp.draft_head.weight", dh_w)

    meta = {
        "arch": "optc_dmtp_v1",
        "optc_version": 1,
        "hidden_size": H,
        "vocab_size": V,
        "hc_lowrank": R_hc,
        "rms_norm_eps": rms_eps,
        "rope_theta": rope_theta,
        "mtp_n_experts": E,
        "mtp_top_k": top_k,
        "mtp_moe_intermediate": I_moe,
        "mtp_shared_intermediate": I_sh,
        "mtp_qsa_q_heads": Hq_mtp,
        "mtp_qsa_kv_heads": Hkv_mtp,
        "mtp_qsa_head_dim": D_qsa,
        "mtp_idx_n_heads": H_idx,
        "mtp_idx_head_dim": D_idx,
        "mtp_idx_budget": idx_budget,
        "dmtp_num_layers": dmtp_num_layers,
        "dmtp_n_taps": dmtp_n_taps,
        "dmtp_block_size": block_size,
        "target_layer_ids": target_layer_ids,
        "dmtp_mask_token_id": dmtp_mask_token_id,
        "dmtp_conditioner_rank": dmtp_cond_rank,
        "dmtp_selector_rank": dmtp_sel_rank,
        "dmtp_clip_attn_output": 0.0,
        "dmtp_clip_mlp_output": 8.0,
        "has_draft_head": has_draft_head,
        "draft_vocab_size": draft_vocab_size,
        "dense_fmt": dense_fmt,
        "hc_fmt": hc_fmt,
        "counts": counts,
    }

    wr.write(out_path, meta, magic=magic)
    size_bytes = out_path.stat().st_size
    elapsed = time.perf_counter() - t0

    if verify:
        verify_mini_dmtp_file(out_path)

    print(
        f"[GEN_MINI_DMTP] Generated {out_path} ({size_bytes / (1024*1024):.2f} MiB, "
        f"{len(wr.items)} tensors, arch=optc_dmtp_v1, draft_vocab={draft_vocab_size}, "
        f"dense_fmt={dense_fmt}, magic={magic.decode('ascii')}) in {elapsed:.2f}s",
        flush=True,
    )
    return {"path": str(out_path), "size_bytes": size_bytes, "n_tensors": len(wr.items), "meta": meta}


def verify_mini_dmtp_file(path: Path) -> None:
    """Reads back the container and verifies header, alignment, FNV-1a checksums, metadata, and required tensors."""
    raw = path.read_bytes()
    hdr_fmt = "<8sIIQQQQQ"
    ent_fmt = "<128sBBH4IQQQ"
    hdr_sz = struct.calcsize(hdr_fmt)
    ent_sz = struct.calcsize(ent_fmt)

    magic, ver, n_tens, dir_off, data_off, meta_off, meta_bytes, total_bytes = struct.unpack(hdr_fmt, raw[:hdr_sz])
    assert magic in po.VALID_MAGICS, f"Bad magic: {magic!r}"
    assert ver == 1, f"Expected binary header version=1, got {ver}"
    assert total_bytes == len(raw), f"File size mismatch: hdr={total_bytes} actual={len(raw)}"
    assert meta_off % po.ALIGN == 0 and dir_off % po.ALIGN == 0 and data_off % po.ALIGN == 0

    meta = json.loads(raw[meta_off : meta_off + meta_bytes].decode("utf-8"))
    assert meta["arch"] == "optc_dmtp_v1"
    assert meta["hidden_size"] == 256 and meta["vocab_size"] == 512
    assert meta["dmtp_num_layers"] == 5 and meta["dmtp_n_taps"] == 5
    assert meta["dmtp_selector_rank"] == 256
    assert meta["target_layer_ids"] == [0, 1, 2, 2, 3]
    assert meta["mtp_n_experts"] == 16 and meta["mtp_top_k"] == 4
    assert meta["mtp_qsa_q_heads"] == 4 and meta["mtp_qsa_kv_heads"] == 2 and meta["mtp_qsa_head_dim"] == 256

    names: dict[str, tuple[list[int], bytes]] = {}
    for i in range(n_tens):
        nb, fmt, ndim, _, s0, s1, s2, s3, off, nbytes, chk = struct.unpack(
            ent_fmt, raw[dir_off + i * ent_sz : dir_off + (i + 1) * ent_sz]
        )
        name = nb.split(b"\x00", 1)[0].decode("utf-8")
        assert off % po.ALIGN == 0, f"Unaligned tensor {name}: offset={off}"
        payload = raw[off : off + nbytes]
        assert len(payload) == nbytes
        if chk != 0:
            assert po.fnv1a_64(payload) == chk, f"FNV-1a checksum mismatch for {name}"
        names[name] = ([s0, s1, s2, s3][:ndim], payload)

    required_keys = [
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.attn_hc.gamma",
        "mtp.mlp_hc.gamma",
        "mtp.final_hc.gamma",
        "mtp.qsa.q_norm",
        "mtp.qsa.k_norm",
        "mtp.qsa.indexer.index_qk_proj.weight",
        "mtp.mlp.gate.weight",
        "mtp.mlp.experts.w_gate.q4",
        "mtp.mlp.experts.w_up.q4",
        "mtp.mlp.experts.w_down.q4",
        "mtp.mlp.shared_expert_gate.weight",
        "dmtp.hidden_norm.weight",
        "dmtp.hc_mixer.gamma",
        "dmtp.layers.0.attention_conv.base_kernel",
        "dmtp.layers.0.self_attn.q_norm",
        "dmtp.layers.4.mlp_conv.base_kernel",
        "dmtp.layers.4.self_attn.k_norm",
        "dmtp.conditioner.norm.weight",
        "dmtp.conditioner.down_proj.weight",
        "dmtp.conditioner.proj.weight",
        "dmtp.selector.hidden_projection.weight",
        "dmtp.selector.predecessor_codebook",
        "dmtp.selector.successor_codebook",
    ]
    for rk in required_keys:
        assert rk in names, f"Missing required tensor: {rk}"

    if meta["has_draft_head"]:
        assert "dmtp.draft_vocab_ids" in names
        vids = np.frombuffer(names["dmtp.draft_vocab_ids"][1], dtype=np.int32)
        assert vids.shape == (meta["draft_vocab_size"],)
        assert np.all((vids >= 0) & (vids < meta["vocab_size"]))
        assert len(np.unique(vids)) == len(vids)
        assert ("dmtp.draft_head.qlo" in names) or ("dmtp.draft_head.weight" in names)

    print(
        f"[VERIFY OK] {path.name}: {n_tens} tensors, all 256B-aligned, FNV-1a verified, "
        f"arch=optc_dmtp_v1 (has_draft_head={meta['has_draft_head']}, draft_vocab={meta['draft_vocab_size']})",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Deterministic pure-NumPy 5-layer mini DMTP drafter generator (compatible with gen_mini_jane.py)"
    )
    ap.add_argument("--output", type=Path, required=True, help="Output .optc / .jane file path")
    ap.add_argument("--seed", type=int, default=20260402, help="Deterministic NumPy PRNG seed (default: 20260402)")
    ap.add_argument("--magic", choices=("OPTCv001", "JANEv001"), default="OPTCv001", help="Container magic header")
    ap.add_argument("--dense-fmt", choices=("nvfp4", "bf16"), default="nvfp4", help="Dense linear quantization format")
    ap.add_argument("--hc-fmt", choices=("int8", "bf16"), default="int8", help="Hyper-Connection matrix format")
    ap.add_argument(
        "--draft-vocab-size",
        type=int,
        default=256,
        help="Draft-head vocabulary size (0 disables draft_head to test lm_head fallback; default: 256)",
    )
    ap.add_argument("--block-size", type=int, default=8, help="DMTP block size (default: 8)")
    ap.add_argument(
        "--target-jane",
        type=Path,
        default=None,
        help="Optional target mini .jane/.optc model path to align draft_head & residual pathways for non-trivial L2 acceptance",
    )
    ap.add_argument(
        "--align-transitions",
        type=Path,
        default=None,
        help="Optional JSON with observed target transitions [[prev, next], ...] to distill partial-acceptance MTP/DMTP weights",
    )
    ap.add_argument("--verify", action="store_true", help="Read back & verify checksums, shapes, and metadata")
    args = ap.parse_args(argv)

    generate_mini_dmtp(
        args.output,
        seed=args.seed,
        magic=args.magic.encode("ascii"),
        dense_fmt=args.dense_fmt,
        hc_fmt=args.hc_fmt,
        draft_vocab_size=args.draft_vocab_size,
        block_size=args.block_size,
        verify=args.verify,
        target_jane=args.target_jane,
        align_transitions=args.align_transitions,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
