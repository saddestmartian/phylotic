#!/usr/bin/env python3
"""Phylotic `.jane` v2 Container Packer for `Qwen 3.8 Flash-Next` DFlash-2 (`incoai/Qwen3.8-Flash-Next-DFlash2`).

Packs the Apache-2.0 `incoai/Qwen3.8-Flash-Next-DFlash2` drafter (`5L` all-SWA `W=2048`, `H=2560`, `I=7680`,
`32Q/8KV HD=128`, `B=8`, `K_conv=2`, `G_sz=16`, `CandidateSelector R=256 top_k=16`, `mask=248077`,
`tap=[5,15,25,35,45]` via arithmetic mean of the 4 HC streams) into canonical Phylotic `.jane` v2 format
matching `kernels/dflash2_drafter.cuh` 100%.

Features:
  - Pure Python + NumPy (ZERO PyTorch / GPU required by default; optional `--device cuda` when PyTorch is present).
  - Built-in `--download-repo incoai/Qwen3.8-Flash-Next-DFlash2` helper via `huggingface_hub`.
  - Built-in Top-K NVFP4 Draft Head synthesis directly from target EXL3 `mul1` `lm_head` (`--target-exl3-ckpt`
    or `--target-jane`): bit-exact pure-NumPy EXL3 `mul1` tile dequantization (`0x83DCD12D`, `had_128`) on ONLY
    the needed 128-wide vocab blocks -> NVFP4 (`draft_head.{q4,s1,s2,vocab_ids}`), matching
    `kernels/dflash2_drafter.cuh::launch_dflash2_nvfp4_draft_head_logits` + global-ID `CandidateSelector` remap!

Canonical Flash-Next DFlash-2 `.jane` v2 Contract (`schema_version=2`, `arch_family="flash_next_dflash2"`, `JANEv001`):
  - ALL RMSNorms are STANDARD `w` FP32 (NO `+1.0`!):
    `hidden_norm.weight`, `final_norm.weight`, `layers.{l}.{input_layernorm,post_attention_layernorm}.weight`,
    `layers.{l}.self_attn.{q_norm,k_norm}.weight`.
  - Linears (NVFP4 `.q4/.s1/.s2` default, or BF16 `.weight`):
    `fc`, `layers.{l}.self_attn.qkv`, `layers.{l}.self_attn.o_proj`,
    `layers.{l}.mlp.gate_up`, `layers.{l}.mlp.down_proj`.
  - Dynamic convs (BF16 exact):
    `layers.{l}.{attention_conv,mlp_conv}.base_kernel` (`[2, K_conv, H]`),
    `layers.{l}.{attention_conv,mlp_conv}.kernel_projection` (`[2 * K_conv * (H / conv_group_size), H]`).
  - Bilinear `CandidateSelector` (BF16 exact, full vocab for global-ID lookup):
    `candidate_selector.hidden_projection` (`[R, H]`),
    `candidate_selector.predecessor_codebook` (`[V, R]`),
    `candidate_selector.successor_codebook` (`[V, R]`).
  - Optional Top-K Truncated NVFP4 Draft Head (`draft_head.{q4,s1,s2,vocab_ids}`):
    `draft_head.q4` (`FMT_NVFP4`, `[V_draft, H/16]`), `draft_head.s1` (`FMT_NVFP4`, `[V_draft, H/16]`),
    `draft_head.s2` (`FMT_FP32`, `[1]`), `draft_head.vocab_ids` (`FMT_FP32` raw int32 bytes, `[V_draft]`).

Usage:
  # Pure-CPU self-test (incl. bit-exact EXL3 lm_head -> NVFP4 draft_head round-trip):
  python tools/pack_flash_next_dflash2.py --self-test

  # Pack from local HF dir + synthesize Top-48K (49,152) NVFP4 draft head from target EXL3 checkpoint:
  python tools/pack_flash_next_dflash2.py \\
      --input /path/to/dflash2-hf \\
      --output /path/to/flash-next-125b-dflash2.jane \\
      --target-exl3-ckpt /path/to/flash-next-exl3 \\
      --draft-head-top-k 49152
"""
from __future__ import annotations

import argparse
import hashlib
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

import pack_flash_next_exl3_jane as pfn
import pack_muse_jane as pm
import pack_optc as po

DEFAULT_HF_REPO = "incoai/Qwen3.8-Flash-Next-DFlash2"

# Exact `mul1` 65,536-entry FP16 codebook LUT matching `kernels/exl3_mul1_gemm.cuh::decode_mul1_pair_u32`
_MUL1_CODEBOOK_F32: np.ndarray | None = None
_HAD128_MAT_F32: np.ndarray | None = None
_TILE_LANE_ROWS: np.ndarray | None = None
_TILE_LANE_COLS: np.ndarray | None = None


def get_mul1_codebook_f32() -> np.ndarray:
    """Builds exact 65536-entry `mul1` (`0x83DCD12D`) FP16 codebook (returned as FP32 for matmul)."""
    global _MUL1_CODEBOOK_F32
    if _MUL1_CODEBOOK_F32 is None:
        s = np.arange(65536, dtype=np.uint64)
        prod = (s * np.uint64(pfn.MUL1_CODEBOOK_MAGIC)) & np.uint64(0xFFFFFFFF)
        bsum = (
            (prod & np.uint64(0xFF))
            + ((prod >> np.uint64(8)) & np.uint64(0xFF))
            + ((prod >> np.uint64(16)) & np.uint64(0xFF))
            + ((prod >> np.uint64(24)) & np.uint64(0xFF))
        )
        h = (np.uint64(1024) + bsum).astype(np.float32)
        k_inv = float(np.frombuffer(struct.pack("<H", 0x1EEE), dtype=np.float16)[0])
        k_bias = float(np.frombuffer(struct.pack("<H", 0xC931), dtype=np.float16)[0])
        fp16_vals = (h * np.float32(k_inv) + np.float32(k_bias)).astype(np.float16)
        _MUL1_CODEBOOK_F32 = fp16_vals.astype(np.float32)
    return _MUL1_CODEBOOK_F32


def get_had128_matrix_f32() -> np.ndarray:
    """Returns exact 128x128 orthonormal Sylvester Walsh-Hadamard matrix (symmetric, H @ H = I)."""
    global _HAD128_MAT_F32
    if _HAD128_MAT_F32 is None:
        h = np.array([[1.0]], dtype=np.float64)
        while h.shape[0] < 128:
            h = np.block([[h, h], [h, -h]])
        _HAD128_MAT_F32 = (h / np.sqrt(128.0)).astype(np.float32)
    return _HAD128_MAT_F32


def _get_tile_lane_coords() -> tuple[np.ndarray, np.ndarray]:
    """Exact 256-element `(row, col)` mapping matching `tests/test_phase2_exl3_mul1.cu::cpu_reconstruct_trellis`."""
    global _TILE_LANE_ROWS, _TILE_LANE_COLS
    if _TILE_LANE_ROWS is None or _TILE_LANE_COLS is None:
        rows = np.empty(256, dtype=np.int32)
        cols = np.empty(256, dtype=np.int32)
        for lane in range(32):
            r0 = (lane & 3) * 2
            c0 = lane >> 2
            r_list = (r0, r0 + 1, r0 + 8, r0 + 9, r0, r0 + 1, r0 + 8, r0 + 9)
            c_list = (c0, c0, c0, c0, c0 + 8, c0 + 8, c0 + 8, c0 + 8)
            for j in range(8):
                rows[lane * 8 + j] = r_list[j]
                cols[lane * 8 + j] = c_list[j]
        _TILE_LANE_ROWS = rows
        _TILE_LANE_COLS = cols
    return _TILE_LANE_ROWS, _TILE_LANE_COLS


def dequant_exl3_mul1_blocks_f32(
    trellis_u16: np.ndarray,
    suh_f16: np.ndarray,
    svh_f16: np.ndarray,
    n_block_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Bit-exact vectorized pure-NumPy EXL3 `mul1` dequantizer for selected 128-wide output blocks.

    Args:
      trellis_u16: `[K/16, N/16, 8*bits_x2]` uint16 (or int16 view)
      suh_f16:     `[K]` float16
      svh_f16:     `[N]` float16
      n_block_indices: optional 1D array of 128-wide N-block indices `nb in [0 .. N/128 - 1]`.
                       When None, dequantizes all `N/128` blocks.
    Returns:
      `W_dense` float32 of shape `[len(n_block_indices) * 128, K]` such that `Y = X @ W_dense.T`
      matches `had_128(had_128(X * suh) @ W_hat) * svh` on the selected output rows.
    """
    tr = trellis_u16.view(np.uint16)
    k_tiles, n_tiles, tile_u16 = tr.shape
    assert tile_u16 % 8 == 0
    bits_x2 = tile_u16 // 8
    K = k_tiles * 16
    N = n_tiles * 16
    assert K % 128 == 0 and N % 128 == 0
    assert suh_f16.shape == (K,) and svh_f16.shape == (N,)

    if n_block_indices is None:
        n_blocks = np.arange(N // 128, dtype=np.int64)
    else:
        n_blocks = np.asarray(n_block_indices, dtype=np.int64).reshape(-1)

    total_words = 4 * bits_x2  # uint32 words per 16x16 tile
    total_bits = total_words * 32

    # Precompute bit extraction indices for all 256 positions inside a 16x16 tile
    pos = np.arange(256, dtype=np.int64)
    if (bits_x2 & 1) == 0:
        k_bits = bits_x2 >> 1
        end_bit = (pos + 1) * k_bits + total_bits
    else:
        ka = bits_x2 >> 1
        end_bit = (pos >> 1) * bits_x2 + np.where((pos & 1) != 0, bits_x2, ka) + total_bits
    start_bit = end_bit - 16
    w_lo_idx = (start_bit >> 5) % total_words
    w_hi_idx = ((end_bit - 1) >> 5) % total_words
    shifts = ((-end_bit) & 31).astype(np.uint64)

    cb = get_mul1_codebook_f32()
    H128 = get_had128_matrix_f32()
    lane_r, lane_c = _get_tile_lane_coords()
    suh_f32 = suh_f16.astype(np.float32)
    svh_f32 = svh_f16.astype(np.float32)

    out = np.empty((int(n_blocks.size) * 128, K), dtype=np.float32)
    k_blocks = K // 128

    for out_bi, nb in enumerate(n_blocks):
        # Slice `[K/16, 8, tile_u16]` -> `[K/16, 8, total_words]` uint32
        sub_u16 = np.ascontiguousarray(tr[:, nb * 8 : (nb + 1) * 8, :])
        sub_u32 = sub_u16.view(np.uint32)  # [k_tiles, 8, total_words]
        lo = sub_u32[:, :, w_lo_idx].astype(np.uint64)
        hi = sub_u32[:, :, w_hi_idx].astype(np.uint64)
        states = (((lo << np.uint64(32)) | hi) >> shifts) & np.uint64(0xFFFF)  # [k_tiles, 8, 256]
        vals = cb[states.astype(np.int32)]  # [k_tiles, 8, 256] float32

        # Scatter into `[k_tiles, 8, 16, 16]` -> `[K, 128]`
        w_hat = np.empty((k_tiles, 8, 16, 16), dtype=np.float32)
        w_hat[:, :, lane_r, lane_c] = vals
        w_hat_2d = w_hat.transpose(0, 2, 1, 3).reshape(K, 128)

        # Apply H_128 along K (each 128-row block) then diag(suh), then H_128 along N then diag(svh)
        w_k = np.matmul(H128, w_hat_2d.reshape(k_blocks, 128, 128)).reshape(K, 128)
        w_k *= suh_f32[:, None]
        w_kn = np.matmul(w_k, H128)
        w_kn *= svh_f32[nb * 128 : (nb + 1) * 128][None, :]
        out[out_bi * 128 : (out_bi + 1) * 128, :] = w_kn.T

    return out


def build_default_qwen_draft_vocab_ids(vocab_size: int, top_k: int = 49152) -> np.ndarray:
    """Builds canonical Top-K BPE + special token IDs for Qwen 3.8 Flash-Next (exact multiple of 128).

    In Qwen2/Qwen4 ByteLevel BPE, lower token IDs `0..N-1` are the highest-frequency merges.
    Includes all 33 special tokens (`248044..248076` when `vocab_size >= 248077`) so EOS, chat tags,
    `<think>`/`</think>`, and `<tool_call>`/`</tool_call>` are always draftable!
    """
    if top_k <= 0 or top_k > vocab_size:
        raise ValueError(f"top_k={top_k} out of range for vocab_size={vocab_size}")
    specials: list[int] = []
    if vocab_size >= 248077:
        specials = list(range(248044, 248077))  # 33 added special tokens
    n_base = top_k - len(specials)
    if n_base < 0:
        raise ValueError(f"top_k={top_k} too small to include {len(specials)} special tokens")
    ids = np.concatenate([np.arange(n_base, dtype=np.int32), np.array(specials, dtype=np.int32)])
    ids = np.unique(ids).astype(np.int32)
    assert ids.size == top_k, f"Expected {top_k} unique IDs, got {ids.size}"
    return np.ascontiguousarray(ids, dtype=np.int32)


def synthesize_nvfp4_draft_head_from_exl3_lm_head(
    source_path: Path,
    vocab_ids: np.ndarray,
    h_dim: int,
    vocab_size: int,
    device_str: str = "cpu",
) -> tuple[bytes, bytes, bytes, np.ndarray]:
    """Dequantizes exact `vocab_ids` rows from EXL3 `mul1` `lm_head` (checkpoint dir or `.jane`) and packs to NVFP4."""
    t0 = time.perf_counter()
    ids = np.ascontiguousarray(vocab_ids, dtype=np.int32).reshape(-1)
    if ids.size == 0 or int(ids.min()) < 0 or int(ids.max()) >= vocab_size:
        raise ValueError(f"Invalid vocab_ids range for vocab_size={vocab_size}")

    if source_path.is_dir():
        rd = pm.CheckpointReader(source_path)
        try:
            base = "lm_head" if rd.has("lm_head.trellis") else "model.language_model.lm_head"
            if not rd.has(f"{base}.trellis"):
                raise ValueError(f"Missing EXL3 lm_head.trellis in {source_path}")
            _, t_sh, t_raw = rd.read_raw(f"{base}.trellis")
            _, u_sh, u_raw = rd.read_raw(f"{base}.suh")
            _, v_sh, v_raw = rd.read_raw(f"{base}.svh")
            tr = np.frombuffer(t_raw, dtype=np.uint16).reshape(t_sh)
            suh = np.frombuffer(u_raw, dtype=np.float16).reshape(u_sh)
            svh = np.frombuffer(v_raw, dtype=np.float16).reshape(v_sh)
        finally:
            rd.close()
    elif source_path.is_file() and source_path.suffix.lower() in (".jane", ".optc"):
        # Read ONLY the 3 lm_head tensors by seeking directly via directory (zero full-file read!)
        hdr_fmt = "<8sIIQQQQQ"
        ent_fmt = "<128sBBH4IQQQ"
        hdr_sz = struct.calcsize(hdr_fmt)
        ent_sz = struct.calcsize(ent_fmt)
        with source_path.open("rb") as f:
            magic, ver, n_tens, dir_off, _, _, _, _ = struct.unpack(hdr_fmt, f.read(hdr_sz))
            assert magic in po.VALID_MAGICS and ver == 1
            f.seek(dir_off)
            entries: dict[str, tuple[list[int], int, int]] = {}
            for _ in range(n_tens):
                nb, _, ndim, _, s0, s1, s2, s3, off, nbytes, _ = struct.unpack(ent_fmt, f.read(ent_sz))
                nm = nb.split(b"\x00", 1)[0].decode("utf-8")
                if nm in ("lm_head.trellis", "lm_head.suh", "lm_head.svh"):
                    entries[nm] = ([s0, s1, s2, s3][:ndim], off, nbytes)
            if len(entries) != 3:
                raise ValueError(f"{source_path}: missing EXL3 lm_head.{{trellis,suh,svh}}")

            def _read_e(nm: str) -> tuple[list[int], bytes]:
                sh, off, nb = entries[nm]
                f.seek(off)
                return sh, f.read(nb)

            t_sh, t_raw = _read_e("lm_head.trellis")
            u_sh, u_raw = _read_e("lm_head.suh")
            v_sh, v_raw = _read_e("lm_head.svh")
            tr = np.frombuffer(t_raw, dtype=np.uint16).reshape(t_sh)
            suh = np.frombuffer(u_raw, dtype=np.float16).reshape(u_sh)
            svh = np.frombuffer(v_raw, dtype=np.float16).reshape(v_sh)
    else:
        raise ValueError(f"Unsupported --target-exl3-ckpt/--target-jane path: {source_path}")

    if int(suh.shape[0]) != h_dim or int(svh.shape[0]) != vocab_size:
        raise ValueError(f"Target EXL3 lm_head dims K={suh.shape[0]}, N={svh.shape[0]} != H={h_dim}, V={vocab_size}")

    needed_blocks = np.unique(ids // 128)
    block_to_pos = {int(b): i for i, b in enumerate(needed_blocks.tolist())}
    w_blocks = dequant_exl3_mul1_blocks_f32(tr, suh, svh, n_block_indices=needed_blocks)
    local_rows = np.array([block_to_pos[int(tid // 128)] * 128 + int(tid % 128) for tid in ids.tolist()], dtype=np.int64)
    w_sub = np.ascontiguousarray(w_blocks[local_rows], dtype=np.float32)

    q4_b, s1_b, s2_b = pm.pack_nvfp4_2d(w_sub, device_str=device_str)
    print(
        f"[PACK_FLASH_NEXT_DFLASH2] Synthesized Top-{ids.size} NVFP4 draft_head from EXL3 lm_head "
        f"({needed_blocks.size}/{vocab_size // 128} N-blocks) in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return q4_b, s1_b, s2_b, ids


def _parse_flash_next_dflash2_config(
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
    swa_window = int(cfg.get("sliding_window", 2048))
    rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-6))

    rp = cfg.get("rope_parameters", {})
    rope_theta = float(rp.get("rope_theta", cfg.get("rope_theta", 10000.0))) if isinstance(rp, dict) else float(cfg.get("rope_theta", 10000.0))

    block_size = int(dc.get("block_size", 8))
    mask_token_id = int(dc.get("mask_token_id", 248077))
    tap_mode = str(dc.get("tap_mode", "hc_mean"))
    raw_taps = dc.get("target_layer_ids")
    if isinstance(raw_taps, list) and len(raw_taps) > 0:
        target_layer_ids = [int(x) for x in raw_taps]
    else:
        target_layer_ids = [5, 15, 25, 35, 45] if n_taps_det == 5 else list(range(n_taps_det))

    conv_kernel_size = int(dc.get("conv_kernel_size", conv_k_det))
    conv_group_size = int(dc.get("conv_group_size", hidden_size // max(conv_groups_det, 1)))
    selector_rank = int(dc.get("selector_rank", sel_rank_det))
    selector_top_k = int(dc.get("selector_top_k", 16))

    raw_no_rope = cfg.get("no_rope_layers", dc.get("no_rope_layers", []))
    no_rope_layers = [int(x) for x in raw_no_rope] if isinstance(raw_no_rope, list) else []

    raw_lt = cfg.get("layer_types")
    if isinstance(raw_lt, list) and len(raw_lt) == n_layers:
        layer_types = ["FULL" if ("full" in str(x).lower() or "global" in str(x).lower()) else "SWA" for x in raw_lt]
    else:
        layer_types = ["SWA"] * n_layers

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


def download_flash_next_dflash2(repo_id: str, local_dir: Path) -> Path:
    """Downloads Apache-2.0 `incoai/Qwen3.8-Flash-Next-DFlash2` via `huggingface_hub`."""
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    out = Path(snapshot_download(repo_id=repo_id, local_dir=str(local_dir)))
    return out


def pack_flash_next_dflash2_checkpoint(
    ckpt_dir: Path,
    out_path: Path,
    *,
    model_name: str = "Qwen3.8-Flash-Next-125B-DFlash2",
    quant: str = "nvfp4",
    device_str: str = "cpu",
    magic: bytes = po.JANE_MAGIC,
    target_exl3_lm_head: Path | None = None,
    draft_head_top_k: int = 49152,
    draft_vocab_ids_path: Path | None = None,
) -> dict[str, Any]:
    """Converts `incoai/Qwen3.8-Flash-Next-DFlash2` to `.jane` v2 (+ optional Top-48K NVFP4 draft head)."""
    assert quant in ("nvfp4", "bf16"), f"Unsupported quant mode: {quant}"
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
            raise ValueError(f"No DFlash-2 layers found in {ckpt_dir}")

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
        fc_in = int(fc_sh[1])
        assert fc_in % h_dim == 0, f"fc input dim {fc_in} not divisible by hidden_size {h_dim}"
        n_taps = fc_in // h_dim

        _, bk_sh, _ = rd.info(f"{pfx}layers.0.attention_conv.base_kernel")
        assert len(bk_sh) == 3 and bk_sh[0] == 2 and bk_sh[2] == h_dim
        conv_k_det = int(bk_sh[1])

        _, kp_sh, _ = rd.info(f"{pfx}layers.0.attention_conv.kernel_projection.weight")
        assert int(kp_sh[0]) % (2 * conv_k_det) == 0
        conv_groups = int(kp_sh[0]) // (2 * conv_k_det)

        _, cb_sh, _ = rd.info(f"{pfx}candidate_selector.predecessor_codebook")
        v_dim, sel_rank = int(cb_sh[0]), int(cb_sh[1])

        cfg = _parse_flash_next_dflash2_config(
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
            raise ValueError(f"DFlash-2 config mismatch: {cfg}")
        if len(cfg["target_layer_ids"]) != n_taps:
            raise ValueError(f"len(target_layer_ids)={len(cfg['target_layer_ids'])} != n_taps={n_taps}")
        if cfg["conv_kernel_size"] != conv_k_det or h_dim // cfg["conv_group_size"] != conv_groups:
            raise ValueError("Dynamic conv shape mismatch vs config.json")

        wr = po.OptcContainerWriter()
        counts = {
            "nvfp4_quantized": 0,
            "bf16_linear": 0,
            "bf16_aux": 0,
            "fp32_norm": 0,
        }

        def add_fp32_norm(dst_name: str, src_key: str) -> None:
            arr = np.ascontiguousarray(rd.read_f32(src_key), dtype=np.float32)
            wr.add(dst_name, po.FMT_FP32, list(arr.shape), arr.tobytes())
            counts["fp32_norm"] += 1

        def add_bf16_exact(dst_name: str, src_key: str, *, is_linear: bool = False) -> None:
            dt, sh, raw = rd.read_raw(src_key)
            if dt == "BF16":
                wr.add(dst_name, po.FMT_BF16, sh, raw)
            else:
                arr = rd.read_f32(src_key)
                wr.add(dst_name, po.FMT_BF16, list(arr.shape), pm._f32_to_bf16_bytes(arr))
            counts["bf16_linear" if is_linear else "bf16_aux"] += 1

        def add_nvfp4_raw(name: str, q4_b: bytes, s1_b: bytes, s2_b: bytes, out_n: int, in_k: int) -> None:
            assert in_k % 16 == 0
            ng = in_k // 16
            wr.add(f"{name}.q4", po.FMT_NVFP4, [out_n, ng], q4_b)
            wr.add(f"{name}.s1", po.FMT_NVFP4, [out_n, ng], s1_b)
            wr.add(f"{name}.s2", po.FMT_FP32, [1], s2_b)
            counts["nvfp4_quantized"] += 1

        def pack_single_linear(dst_name: str, src_base: str) -> None:
            if quant == "bf16":
                add_bf16_exact(f"{dst_name}.weight", f"{src_base}.weight", is_linear=True)
                return
            wf = rd.read_f32(f"{src_base}.weight")
            q4_b, s1_b, s2_b = pm.pack_nvfp4_2d(wf, device_str=device_str)
            add_nvfp4_raw(dst_name, q4_b, s1_b, s2_b, int(wf.shape[0]), int(wf.shape[1]))

        def pack_fused_linear(dst_name: str, src_bases: list[str]) -> None:
            if quant == "bf16":
                parts: list[bytes] = []
                out_tot = 0
                in_ref: int | None = None
                for b in src_bases:
                    dt, sh, raw = rd.read_raw(f"{b}.weight")
                    if dt != "BF16":
                        raw = pm._f32_to_bf16_bytes(rd.read_f32(f"{b}.weight"))
                    out_tot += int(sh[0])
                    in_ref = int(sh[1]) if in_ref is None else in_ref
                    assert int(sh[1]) == in_ref
                    parts.append(raw)
                assert in_ref is not None
                wr.add(f"{dst_name}.weight", po.FMT_BF16, [out_tot, in_ref], b"".join(parts))
                counts["bf16_linear"] += 1
                return
            wf_cat = np.ascontiguousarray(np.concatenate([rd.read_f32(f"{b}.weight") for b in src_bases], axis=0))
            q4_b, s1_b, s2_b = pm.pack_nvfp4_2d(wf_cat, device_str=device_str)
            add_nvfp4_raw(dst_name, q4_b, s1_b, s2_b, int(wf_cat.shape[0]), int(wf_cat.shape[1]))

        # 1) Tap fusion + standard-w FP32 norms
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

            pack_fused_linear(f"{op}.self_attn.qkv", [f"{lp}.self_attn.q_proj", f"{lp}.self_attn.k_proj", f"{lp}.self_attn.v_proj"])
            pack_single_linear(f"{op}.self_attn.o_proj", f"{lp}.self_attn.o_proj")
            pack_fused_linear(f"{op}.mlp.gate_up", [f"{lp}.mlp.gate_proj", f"{lp}.mlp.up_proj"])
            pack_single_linear(f"{op}.mlp.down_proj", f"{lp}.mlp.down_proj")

            add_bf16_exact(f"{op}.attention_conv.base_kernel", f"{lp}.attention_conv.base_kernel")
            add_bf16_exact(f"{op}.attention_conv.kernel_projection", f"{lp}.attention_conv.kernel_projection.weight")
            add_bf16_exact(f"{op}.mlp_conv.base_kernel", f"{lp}.mlp_conv.base_kernel")
            add_bf16_exact(f"{op}.mlp_conv.kernel_projection", f"{lp}.mlp_conv.kernel_projection.weight")

        # 3) Bilinear CandidateSelector (BF16 exact, full vocab)
        add_bf16_exact("candidate_selector.hidden_projection", f"{pfx}candidate_selector.hidden_projection.weight")
        add_bf16_exact("candidate_selector.predecessor_codebook", f"{pfx}candidate_selector.predecessor_codebook")
        add_bf16_exact("candidate_selector.successor_codebook", f"{pfx}candidate_selector.successor_codebook")

        # 4) Optional Top-K Truncated NVFP4 Draft Head synthesized from target EXL3 lm_head
        has_draft_head = False
        draft_head_vocab_size = 0
        if target_exl3_lm_head is not None:
            if draft_vocab_ids_path is not None:
                raw_ids = json.loads(draft_vocab_ids_path.read_text(encoding="utf-8"))
                vocab_ids = np.unique(np.asarray(raw_ids, dtype=np.int32))
            else:
                vocab_ids = build_default_qwen_draft_vocab_ids(cfg["vocab_size"], top_k=draft_head_top_k)
            q4_b, s1_b, s2_b, ids = synthesize_nvfp4_draft_head_from_exl3_lm_head(
                target_exl3_lm_head, vocab_ids, h_dim=h_dim, vocab_size=cfg["vocab_size"], device_str=device_str
            )
            draft_head_vocab_size = int(ids.size)
            add_nvfp4_raw("draft_head", q4_b, s1_b, s2_b, draft_head_vocab_size, h_dim)
            wr.add("draft_head.vocab_ids", po.FMT_FP32, [draft_head_vocab_size], ids.tobytes())
            has_draft_head = True
            counts["draft_head_vocab"] = draft_head_vocab_size

        unexpected = [k for k in rd.weight_map if k not in rd.consumed and not k.endswith(".input_scale")]
        if unexpected:
            raise ValueError(f"Unexpected unconsumed Flash-Next DFlash-2 keys ({len(unexpected)}): {unexpected[:10]}")

        meta: dict[str, Any] = {
            "name": model_name,
            "arch": "flash_next_dflash2",
            "optc_version": 1,
            "schema_version": 2,
            "arch_family": "flash_next_dflash2",
            "source_format": "bf16",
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
        sha256_hex = hashlib.sha256(out_path.read_bytes()).hexdigest()
        print(
            f"[PACK_FLASH_NEXT_DFLASH2] Packed {model_name} ({n_layers}L, quant={quant}, "
            f"B={cfg['block_size']}, K_conv={cfg['conv_kernel_size']}, top_k={cfg['selector_top_k']}, "
            f"taps={cfg['target_layer_ids']}, draft_head={draft_head_vocab_size}, {size_mb:.2f} MiB) "
            f"-> {out_path} in {elapsed:.2f}s | sha256={sha256_hex[:16]}...",
            flush=True,
        )
        return {"path": str(out_path), "meta": meta, "counts": counts, "size_bytes": out_path.stat().st_size, "sha256": sha256_hex}
    finally:
        rd.close()


def run_self_test() -> None:
    """Pure-CPU self-test covering Flash-Next DFlash-2 (K_conv=2, top_k=16, B=8, tap_mode=hc_mean)
    in NVFP4 + BF16 modes AND bit-exact EXL3 mul1 lm_head -> NVFP4 draft_head synthesis!
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261221)
    L, H, I, V = 2, 256, 512, 512
    Hq, Hkv, D = 4, 2, 128
    Cq, Ckv = Hq * D, Hkv * D
    taps = [0, 1, 2, 3]
    conv_k, conv_g, sel_r = 2, 16, 32
    kp_rows = 2 * conv_k * (H // conv_g)  # 64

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
        "rope_parameters": {"rope_theta": 10000.0},
        "vocab_size": V,
        "sliding_window": 2048,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "dflash_config": {
            "block_size": 8,
            "mask_token_id": 505,
            "target_layer_ids": taps,
            "conv_kernel_size": conv_k,
            "conv_group_size": conv_g,
            "selector_rank": sel_r,
            "selector_top_k": 16,
        },
    }

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ck = td_p / "mock_dflash2"
        ck.mkdir()
        (ck / "config.json").write_text(json.dumps(cfg_obj), encoding="utf-8")

        fc_w = rng.standard_normal((H, len(taps) * H)).astype(np.float32) * 0.04
        st: dict[str, tuple[str, list[int], bytes]] = {
            "fc.weight": ("BF16", [H, len(taps) * H], pm._f32_to_bf16_bytes(fc_w)),
            "hidden_norm.weight": ("BF16", [H], pm._f32_to_bf16_bytes(rng.uniform(0.5, 1.2, size=(H,)).astype(np.float32))),
            "norm.weight": ("BF16", [H], pm._f32_to_bf16_bytes(rng.uniform(0.5, 1.2, size=(H,)).astype(np.float32))),
            "candidate_selector.hidden_projection.weight": ("BF16", [sel_r, H], pm._f32_to_bf16_bytes(rng.standard_normal((sel_r, H)).astype(np.float32) * 0.04)),
            "candidate_selector.predecessor_codebook": ("BF16", [V, sel_r], pm._f32_to_bf16_bytes(rng.standard_normal((V, sel_r)).astype(np.float32) * 0.04)),
            "candidate_selector.successor_codebook": ("BF16", [V, sel_r], pm._f32_to_bf16_bytes(rng.standard_normal((V, sel_r)).astype(np.float32) * 0.04)),
        }
        for li in range(L):
            lp = f"layers.{li}"
            st[f"{lp}.input_layernorm.weight"] = ("BF16", [H], pm._f32_to_bf16_bytes(np.ones((H,), dtype=np.float32)))
            st[f"{lp}.post_attention_layernorm.weight"] = ("BF16", [H], pm._f32_to_bf16_bytes(np.ones((H,), dtype=np.float32)))
            st[f"{lp}.self_attn.q_norm.weight"] = ("BF16", [D], pm._f32_to_bf16_bytes(np.ones((D,), dtype=np.float32)))
            st[f"{lp}.self_attn.k_norm.weight"] = ("BF16", [D], pm._f32_to_bf16_bytes(np.ones((D,), dtype=np.float32)))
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
            for cnm in ("attention_conv", "mlp_conv"):
                st[f"{lp}.{cnm}.base_kernel"] = ("BF16", [2, conv_k, H], pm._f32_to_bf16_bytes(rng.standard_normal((2, conv_k, H)).astype(np.float32) * 0.05))
                st[f"{lp}.{cnm}.kernel_projection.weight"] = ("BF16", [kp_rows, H], pm._f32_to_bf16_bytes(rng.standard_normal((kp_rows, H)).astype(np.float32) * 0.04))
        pm.write_raw_safetensors(ck / "model.safetensors", st)

        # Mock EXL3 lm_head checkpoint dir (bits_x2=8, 4.0 bpw)
        lm_dir = td_p / "mock_exl3_lm"
        lm_dir.mkdir()
        tr_lm = rng.integers(-32768, 32768, size=(H // 16, V // 16, 64), dtype=np.int16)
        suh_lm = rng.standard_normal((H,)).astype(np.float16) * np.float16(0.1)
        svh_lm = rng.standard_normal((V,)).astype(np.float16) * np.float16(0.1)
        pm.write_raw_safetensors(
            lm_dir / "model.safetensors",
            {
                "lm_head.trellis": ("I16", [H // 16, V // 16, 64], tr_lm.tobytes()),
                "lm_head.suh": ("F16", [H], suh_lm.tobytes()),
                "lm_head.svh": ("F16", [V], svh_lm.tobytes()),
                "lm_head.mul1": ("I32", [], struct.pack("<I", pfn.MUL1_CODEBOOK_MAGIC)),
            },
        )

        # Verify EXL3 dequantizer parity: full-block vs subset-block
        w_full = dequant_exl3_mul1_blocks_f32(tr_lm, suh_lm, svh_lm)
        w_b02 = dequant_exl3_mul1_blocks_f32(tr_lm, suh_lm, svh_lm, n_block_indices=np.array([0, 2]))
        assert np.allclose(w_b02[:128], w_full[:128], atol=1e-6)
        assert np.allclose(w_b02[128:], w_full[256:384], atol=1e-6)

        # Pack with Top-256 NVFP4 draft head from EXL3 lm_head
        out_nv = td_p / "flash_next_dflash2_nvfp4.jane"
        pack_flash_next_dflash2_checkpoint(ck, out_nv, quant="nvfp4", target_exl3_lm_head=lm_dir, draft_head_top_k=256)
        # Read back with OptcContainerReader layout check
        raw = out_nv.read_bytes()
        hdr_fmt = "<8sIIQQQQQ"
        ent_fmt = "<128sBBH4IQQQ"
        magic, ver, n_tens, dir_off, _, meta_off, meta_bytes, total_bytes = struct.unpack(hdr_fmt, raw[:struct.calcsize(hdr_fmt)])
        assert magic == po.JANE_MAGIC and ver == 1 and total_bytes == len(raw)
        meta_nv = json.loads(raw[meta_off : meta_off + meta_bytes].decode("utf-8"))
        assert meta_nv["arch_family"] == "flash_next_dflash2" and meta_nv["tap_mode"] == "hc_mean"
        assert meta_nv["has_draft_head"] is True and meta_nv["draft_head_vocab_size"] == 256
        tens: dict[str, tuple[int, list[int], bytes]] = {}
        ent_sz = struct.calcsize(ent_fmt)
        for i in range(n_tens):
            nb, fmt, ndim, _, s0, s1, s2, s3, off, nbytes, chk = struct.unpack(ent_fmt, raw[dir_off + i * ent_sz : dir_off + (i + 1) * ent_sz])
            nm = nb.split(b"\x00", 1)[0].decode("utf-8")
            pl = raw[off : off + nbytes]
            if chk != 0:
                assert po.fnv1a_64(pl) == chk
            tens[nm] = (fmt, [s0, s1, s2, s3][:ndim], pl)
        dh_deq = pm.dequant_nvfp4_2d_numpy(tens["draft_head.q4"][2], tens["draft_head.s1"][2], tens["draft_head.s2"][2], 256, H)
        cos = float(np.dot(dh_deq.ravel(), w_full[:256].ravel()) / (np.linalg.norm(dh_deq) * np.linalg.norm(w_full[:256]) + 1e-12))
        assert cos > 0.99, f"NVFP4 draft_head cosine vs EXL3 lm_head too low: {cos}"

    print(
        f"[PASS] pack_flash_next_dflash2.py self-test OK in {time.perf_counter() - t0:.2f}s "
        f"(B=8, K_conv=2, top_k=16, EXL3->NVFP4 draft_head cos={cos:.5f})",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack Qwen 3.8 Flash-Next DFlash-2 drafter into .jane v2")
    ap.add_argument("--input", type=Path, default=None, help="Local HF directory for DFlash-2 checkpoint")
    ap.add_argument("--download-repo", type=str, default=None, help=f"Optional HF repo to download (e.g. {DEFAULT_HF_REPO})")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Local directory when using --download-repo")
    ap.add_argument("--output", type=Path, default=None, help="Output DFlash-2 .jane path")
    ap.add_argument("--name", type=str, default="Qwen3.8-Flash-Next-125B-DFlash2", help="Model display name")
    ap.add_argument("--quant", choices=["nvfp4", "bf16"], default="nvfp4", help="Linear projection quant format")
    ap.add_argument("--device", type=str, default="cpu", help="Quantization device ('cpu' pure-NumPy or 'cuda')")
    ap.add_argument("--target-exl3-ckpt", type=Path, default=None, help="Target EXL3 checkpoint dir or .jane to synthesize Top-K NVFP4 draft_head")
    ap.add_argument("--draft-head-top-k", type=int, default=49152, help="Top-K vocab size for NVFP4 draft_head (default 49152)")
    ap.add_argument("--draft-vocab-ids", type=Path, default=None, help="Optional JSON list of custom draft_head vocab IDs")
    ap.add_argument("--magic", choices=["JANEv001", "OPTCv001"], default="JANEv001", help="Container magic header")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU self-test")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    in_dir = args.input
    if args.download_repo is not None:
        if args.cache_dir is None:
            raise ValueError("--cache-dir is required with --download-repo")
        in_dir = download_flash_next_dflash2(args.download_repo, args.cache_dir)
    if in_dir is None or args.output is None:
        ap.print_help()
        return 2

    pack_flash_next_dflash2_checkpoint(
        in_dir,
        args.output,
        model_name=args.name,
        quant=args.quant,
        device_str=args.device,
        magic=args.magic.encode("ascii"),
        target_exl3_lm_head=args.target_exl3_ckpt,
        draft_head_top_k=args.draft_head_top_k,
        draft_vocab_ids_path=args.draft_vocab_ids,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
