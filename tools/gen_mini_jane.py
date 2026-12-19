#!/usr/bin/env python3
"""Deterministic pure-NumPy 4-layer `qwen4_mini_m8.jane` synthetic fixture generator.

Generates a ~4 MiB `.jane` container with exact `qwen4_mini_m8` v2 metadata (`schema_version=2`)
and valid sm_120a kernel layouts consumed directly by `optc::OptcEngine::load_optc()` — with ZERO
PyTorch dependency! Designed to be invoked on demand into a temporary/build path (never committed
as a binary) for L2 GPU `--smoke-self-test --model ... --tokenizer tests/fixtures/mini_tokenizer.json`.

Design properties ensuring reliable L2 Checks 1–11 (including Check 8 seed sensitivity,
Check 10 presence/frequency penalty + `<think>` answer_room wrap-up, and Check 11 10x graph determinism):
  - Deterministic PRNG (`np.random.default_rng(seed)`).
  - Non-degenerate, well-conditioned weights across all 4 layers (3 GDN + 1 QSA + Layer-1 GPU PLE +
    16-expert NVFP4 MoE + Dynamic INT8 HC).
  - `lm_head` populates printable ASCII (`32..126`) and multi-byte ASCII BPE merge rows (`256..506`)
    with well-spread `N(0, 0.08^2)` weights while zeroing raw control/non-ASCII byte rows (`0..31`,
    `127..255`) and special-token rows (`507..511`), guaranteeing non-degenerate top-20 entropy,
    valid UTF-8 outputs, and zero premature `</think>` / EOS emissions during Check 10 wrap-up.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import pack_optc as po


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """IEEE round-to-nearest-even FP32 -> BF16 (uint16) in pure NumPy."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(_f32_to_bf16_u16(arr)).tobytes()


def _h64_matrix_numpy() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < 64:
        h = np.block([[h, h], [h, -h]]).astype(np.float32)
    return h / np.float32(math.sqrt(64.0))


_H64_NP = _h64_matrix_numpy()


def pack_nvfp4_numpy(w: np.ndarray) -> tuple[bytes, bytes, bytes]:
    """Pure-NumPy bit-exact mirror of `pack_optc.pack_nvfp4_tensor()` for 2D/3D arrays."""
    wf = np.asarray(w, dtype=np.float32)
    assert wf.shape[-1] % 16 == 0, f"NVFP4 requires K%16==0, got {wf.shape}"
    w3 = wf if wf.ndim == 3 else wf[None, :, :]
    E, Out, In = w3.shape
    ng = In // 16
    w4 = w3.reshape(E, Out, ng, 16)

    amax_e = np.maximum(np.abs(w4).max(axis=(1, 2, 3)), np.float32(1e-12)).astype(np.float32)
    s2 = (amax_e / np.float32(6.0 * 448.0)).astype(np.float32)  # [E]
    bmax = np.abs(w4).max(axis=-1)  # [E, Out, ng]
    s1_raw = np.clip(bmax / (np.float32(6.0) * s2[:, None, None]), np.float32(2.0**-9), np.float32(448.0))
    s1_u8 = po._f32_to_fp8_e4m3fn_numpy(s1_raw)
    s1_f32 = po._fp8_e4m3fn_to_f32_numpy(s1_u8)

    sc = np.maximum(s1_f32 * s2[:, None, None], np.float32(1e-12))[..., None]
    xs = w4 / sc
    sign = (xs < 0.0).astype(np.uint8) * np.uint8(8)
    ax = np.minimum(np.abs(xs), np.float32(6.0))
    mag = np.where(
        ax < 0.25, 0,
        np.where(ax < 0.75, 1,
        np.where(ax < 1.25, 2,
        np.where(ax < 1.75, 3,
        np.where(ax < 2.50, 4,
        np.where(ax < 3.50, 5,
        np.where(ax < 5.00, 6, 7)))))),
    ).astype(np.uint8)
    nib = (sign | mag).astype(np.uint64)
    packed_u64 = np.zeros((E, Out, ng), dtype=np.uint64)
    for i in range(16):
        packed_u64 |= nib[..., i] << np.uint64(i * 4)

    return (
        np.ascontiguousarray(packed_u64).tobytes(),
        np.ascontiguousarray(s1_u8).tobytes(),
        np.ascontiguousarray(s2, dtype=np.float32).tobytes(),
    )


def pack_split_int6_numpy(w: np.ndarray, group_size: int = 64, apply_h64: bool = True) -> tuple[bytes, bytes, bytes]:
    """Pure-NumPy bit-exact mirror of `pack_optc.pack_split_int6_tensor()` -> (qlo_u32, qhi_u16, sc_fp16)."""
    wf = np.asarray(w, dtype=np.float32)
    N, K = wf.shape
    assert K % group_size == 0 and K % 64 == 0, f"Invalid shape {wf.shape} for group={group_size}"
    if apply_h64:
        wf = (wf.reshape(-1, 64) @ _H64_NP).reshape(N, K)
    ng = K // group_size
    wg = wf.reshape(N, ng, group_size)
    # FP16 min normal is 2^-14 (~6.1e-5); clamping at 1e-4 prevents FP16 underflow to 0.0 on zero rows
    sc_f16 = np.maximum(np.abs(wg).max(axis=-1) / np.float32(31.0), np.float32(1e-4)).astype(np.float16)
    sc_f32 = sc_f16.astype(np.float32)[..., None]
    q = np.clip(np.rint(wg / sc_f32), -31.0, 31.0).astype(np.int32) + 31  # [0..62]
    q8 = q.reshape(N, K // 8, 8)
    lo8 = np.zeros((N, K // 8), dtype=np.uint32)
    hi8 = np.zeros((N, K // 8), dtype=np.uint16)
    for i in range(8):
        qi = q8[..., i]
        lo8 |= (qi & 0xF).astype(np.uint32) << np.uint32(i * 4)
        hi8 |= ((qi >> 4) & 0x3).astype(np.uint16) << np.uint16(i * 2)
    return (
        np.ascontiguousarray(lo8).tobytes(),
        np.ascontiguousarray(hi8).tobytes(),
        np.ascontiguousarray(sc_f16).tobytes(),
    )


def generate_mini_m8_jane(
    out_path: Path,
    *,
    seed: int = 20260401,
    magic: bytes = po.MAGIC,
    dense_fmt: str = "h64_int6",
    hc_fmt: str = "int8",
    verify: bool = False,
) -> dict:
    """Generates deterministic 4-layer `qwen4_mini_m8.jane` with v2 metadata and returns summary info."""
    assert dense_fmt in ("h64_int6", "fp8_e4m3"), f"Unsupported dense_fmt: {dense_fmt}"
    assert hc_fmt in ("int8", "bf16"), f"Unsupported hc_fmt: {hc_fmt}"
    assert magic in po.VALID_MAGICS, f"Unsupported magic: {magic!r}"

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Exact `qwen4_mini_m8` geometry
    n_layers = 4
    H = 256
    V = 512
    hc_count = 4
    R = 64
    E = 16
    I_moe = 64
    I_sh = 64
    Hk, Hv, D_gdn = 2, 4, 128
    C_qkv = 2 * Hk * D_gdn + Hv * D_gdn  # 1024
    C_z = Hv * D_gdn                     # 512
    Hq, Hkv, D_qsa = 4, 2, 256
    H_idx, D_idx = 4, 128
    D_ple = 128
    layer_types = ["GDN", "GDN", "GDN", "QSA"]
    layer_top_k = [6, 6, 4, 4]

    wr = po.OptcContainerWriter()
    counts = {"nvfp4": 0, "h64_int6": 0, "fp8_e4m3_dense": 0, "int6_g32": 0, "int8_row": 0, "bf16": 0, "fp32": 0}

    def randn(shape: tuple[int, ...], std: float) -> np.ndarray:
        return (rng.standard_normal(shape).astype(np.float32)) * np.float32(std)

    def add_bf16(name: str, arr: np.ndarray) -> None:
        wr.add(name, po.FMT_BF16, list(arr.shape), _f32_to_bf16_bytes(arr))
        counts["bf16"] += 1

    def add_fp32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        wr.add(name, po.FMT_FP32, list(a.shape), a.tobytes())
        counts["fp32"] += 1

    def add_hc_mat(name: str, arr: np.ndarray) -> None:
        if hc_fmt == "int8":
            bf16_b = _f32_to_bf16_bytes(arr)
            q8, sc = po.pack_int8_row_numpy(bf16_b, list(arr.shape))
            wr.add(f"{name}.q8", po.FMT_INT8_ROW, list(arr.shape), q8)
            wr.add(f"{name}.sc", po.FMT_FP32, [int(arr.shape[0])], sc)
            counts["int8_row"] += 1
        else:
            add_bf16(name, arr)

    def add_dense(name: str, arr: np.ndarray) -> None:
        N_out, K_in = int(arr.shape[0]), int(arr.shape[1])
        if dense_fmt == "fp8_e4m3":
            fp8_b, sc_b = po.pack_fp8_e4m3_row_numpy(arr)
            wr.add(f"{name}.fp8", po.FMT_FP8_E4M3, [N_out, K_in], fp8_b)
            wr.add(f"{name}.sc", po.FMT_FP32, [N_out], sc_b)
            counts["fp8_e4m3_dense"] += 1
        else:
            qlo, qhi, sc = pack_split_int6_numpy(arr, group_size=64, apply_h64=True)
            wr.add(f"{name}.qlo", po.FMT_H64_INT6, [N_out, K_in // 8], qlo)
            wr.add(f"{name}.qhi", po.FMT_H64_INT6, [N_out, K_in // 8], qhi)
            wr.add(f"{name}.sc", po.FMT_H64_INT6, [N_out, K_in // 64], sc)
            counts["h64_int6"] += 1

    def add_nvfp4(name: str, arr: np.ndarray) -> None:
        q4, s1, s2 = pack_nvfp4_numpy(arr)
        sh = list(arr.shape)
        sh[-1] //= 16
        wr.add(f"{name}.q4", po.FMT_NVFP4, sh, q4)
        wr.add(f"{name}.s1", po.FMT_NVFP4, sh, s1)
        wr.add(f"{name}.s2", po.FMT_FP32, [sh[0] if len(sh) == 3 else 1], s2)
        counts["nvfp4"] += 1

    # 1) Top-level embeddings, final HC mixer, Layer-1 GPU PLE, and non-degenerate LM head
    add_bf16("embed_tokens.weight", randn((V, H), 0.15))

    add_fp32("final_hc.gamma", np.ones((hc_count, H), dtype=np.float32))
    add_hc_mat("final_hc.w_down", randn((R, hc_count * H), 0.03))
    add_hc_mat("final_hc.w_up", randn((hc_count * H, R), 0.04))

    # Layer-1 PLE (GPU-resident embed_table so L2 runs self-contained without 16 GiB DF11)
    add_bf16("ple.key_proj.weight", randn((hc_count * H, D_ple), 0.04))
    add_bf16("ple.value_proj.weight", randn((H, D_ple), 0.04))
    add_fp32("ple.norm_key.weight", np.ones((hc_count, H), dtype=np.float32))
    add_fp32("ple.norm_query.weight", np.ones((hc_count, H), dtype=np.float32))
    add_fp32("ple.norm_conv.weight", np.ones((hc_count, H), dtype=np.float32))
    add_bf16("ple.conv_w", randn((hc_count * H, 4), 0.10))
    add_bf16("ple.embed_table", randn((V, D_ple), 0.08))

    # LM Head: printable ASCII (32..126) + ASCII BPE merges (256..506) have N(0, 0.08^2) so
    # logits span ~[-3, +3] (healthy top-20 entropy for Check 8 seed sensitivity & Check 10 penalty!).
    # Raw control/non-ASCII byte rows (0..31, 127..255) and special token rows (507..511) are zeroed
    # so greedy & top-20 sampling never emit invalid UTF-8, NUL, EOS, or premature </think>.
    lm_w = np.zeros((V, H), dtype=np.float32)
    lm_w[32:127, :] = randn((95, H), 0.08)
    lm_w[256:507, :] = randn((251, H), 0.08)
    hlo, hhi, hsc = pack_split_int6_numpy(lm_w, group_size=32, apply_h64=False)
    wr.add("lm_head.qlo", po.FMT_INT6_G32, [V, H // 8], hlo)
    wr.add("lm_head.qhi", po.FMT_INT6_G32, [V, H // 8], hhi)
    wr.add("lm_head.sc", po.FMT_INT6_G32, [V, H // 32], hsc)
    counts["int6_g32"] += 1

    # 2) 4 Layers: L0..2 = GDN, L3 = QSA + Sparse Indexer
    for li in range(n_layers):
        op = f"layers.{li}"
        for sub in ("attn_hc", "mlp_hc"):
            add_fp32(f"{op}.{sub}.gamma", np.ones((hc_count, H), dtype=np.float32))
            add_hc_mat(f"{op}.{sub}.w_down", randn((R, hc_count * H), 0.03))
            add_hc_mat(f"{op}.{sub}.w_up", randn((hc_count * H, R), 0.04))
            add_bf16(f"{op}.{sub}.w_inj", randn((hc_count, hc_count * H), 0.02))

        if layer_types[li] == "GDN":
            add_dense(f"{op}.gdn.in_proj_qkvz", randn((C_qkv + C_z, H), 0.04))
            add_dense(f"{op}.gdn.out_proj", randn((H, C_z), 0.04))
            add_bf16(f"{op}.gdn.conv_w", randn((C_qkv, 4), 0.15))
            add_bf16(f"{op}.gdn.in_proj_a", randn((Hv, H), 0.04))
            add_bf16(f"{op}.gdn.in_proj_b", randn((Hv, H), 0.04))
            add_fp32(f"{op}.gdn.A_log", np.full((Hv,), -1.5, dtype=np.float32))
            add_fp32(f"{op}.gdn.dt_bias", np.zeros((Hv,), dtype=np.float32))
            add_fp32(f"{op}.gdn.norm_w", np.ones((D_gdn,), dtype=np.float32))
        else:
            add_dense(f"{op}.qsa.q_gate", randn((2 * Hq * D_qsa, H), 0.04))
            add_dense(f"{op}.qsa.kv", randn((2 * Hkv * D_qsa, H), 0.04))
            add_dense(f"{op}.qsa.o_proj", randn((H, Hq * D_qsa), 0.04))
            add_fp32(f"{op}.qsa.q_norm", np.ones((D_qsa,), dtype=np.float32))
            add_fp32(f"{op}.qsa.k_norm", np.ones((D_qsa,), dtype=np.float32))
            add_bf16(f"{op}.qsa.indexer.index_qk_proj.weight", randn(((H_idx + 1) * D_idx, H), 0.04))
            add_fp32(f"{op}.qsa.indexer.q_layernorm.weight", np.ones((D_idx,), dtype=np.float32))
            add_fp32(f"{op}.qsa.indexer.k_layernorm.weight", np.ones((D_idx,), dtype=np.float32))

        # Routed MoE (NVFP4) + Shared Expert + shared_expert_gate
        add_bf16(f"{op}.mlp.gate.weight", randn((E, H), 0.08))
        add_nvfp4(f"{op}.mlp.experts.w_gate", randn((E, I_moe, H), 0.04))
        add_nvfp4(f"{op}.mlp.experts.w_up", randn((E, I_moe, H), 0.04))
        add_nvfp4(f"{op}.mlp.experts.w_down", randn((E, H, I_moe), 0.04))
        add_dense(f"{op}.mlp.shared_gate_up", randn((2 * I_sh, H), 0.04))
        add_dense(f"{op}.mlp.shared_down", randn((H, I_sh), 0.04))
        add_bf16(f"{op}.mlp.shared_expert_gate.weight", randn((H,), 0.04))

    model_shape_v2 = po.build_v2_model_shape_meta(
        name="Qwen4-Exact-M8",
        n_layers=n_layers,
        hidden_size=H,
        vocab_size=V,
        hc_count=hc_count,
        hc_lowrank=R,
        n_experts=E,
        moe_intermediate=I_moe,
        shared_intermediate=I_sh,
        gdn_k_heads=Hk,
        gdn_v_heads=Hv,
        gdn_head_dim=D_gdn,
        qsa_q_heads=Hq,
        qsa_kv_heads=Hkv,
        qsa_head_dim=D_qsa,
        idx_n_heads=H_idx,
        idx_head_dim=D_idx,
        idx_compress_ratio=4,
        idx_budget=16,
        rope_rot_dim=64,
        rope_theta=1e6,
        output_gate="silu",
        ple_layer_idx=1,
        ple_embed_dim=D_ple,
        ple_conv_dilation=4,
        layer_types=layer_types,
        layer_top_k=layer_top_k,
        eos_token_ids=[507, 509],
        arch_family="qwen4_exp",
        tokenizer_type="qwen4_bpe",
        chat_template="qwen4",
    )

    dense_quant_map = {"h64_int6": po.FMT_H64_INT6, "fp8_e4m3": po.FMT_FP8_E4M3}
    meta = {
        "arch": "qwen4_mini_m8",
        "optc_version": 1,
        "schema_version": 2,
        "arch_family": "qwen4_exp",
        "tokenizer_type": "qwen4_bpe",
        "chat_template": "qwen4",
        "n_layers": n_layers,
        "hidden_size": H,
        "vocab_size": V,
        "layer_top_k": layer_top_k,
        "dense_fmt": dense_fmt,
        "dense_quant": dense_quant_map[dense_fmt],
        "hc_fmt": hc_fmt,
        "static_hc": False,
        "expert_permuted": False,
        "counts": counts,
        "model_shape": model_shape_v2,
    }

    wr.write(out_path, meta, magic=magic)
    size_bytes = out_path.stat().st_size
    elapsed = time.perf_counter() - t0

    if verify:
        verify_mini_jane_file(out_path, lm_w)

    print(
        f"[GEN_MINI_JANE] Generated {out_path} ({size_bytes / (1024*1024):.2f} MiB, "
        f"{len(wr.items)} tensors, schema_version=2, magic={magic.decode('ascii')}) in {elapsed:.2f}s",
        flush=True,
    )
    return {"path": str(out_path), "size_bytes": size_bytes, "n_tensors": len(wr.items), "meta": meta}


def verify_mini_jane_file(path: Path, lm_w_ref: np.ndarray | None = None) -> None:
    """Reads back the container and verifies header, alignment, FNV-1a checksums, v2 metadata, and logits."""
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
    assert meta["arch"] == "qwen4_mini_m8"
    assert meta["optc_version"] == 1
    assert meta["schema_version"] == 2
    assert meta["arch_family"] == "qwen4_exp"
    assert meta["tokenizer_type"] == "qwen4_bpe"
    assert meta["chat_template"] == "qwen4"
    ms = meta["model_shape"]
    assert ms["n_layers"] == 4 and ms["hidden_size"] == 256 and ms["vocab_size"] == 512
    assert ms["layer_types"] == ["GDN", "GDN", "GDN", "QSA"]
    assert ms["layer_top_k"] == [6, 6, 4, 4]
    assert ms["idx_budget"] == 16 and ms["ple_embed_dim"] == 128 and ms["ple_conv_dilation"] == 4
    assert ms["output_gate"] == "silu" and abs(ms["rope_theta"] - 1e6) < 1e-3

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
        "embed_tokens.weight",
        "final_hc.gamma",
        "ple.key_proj.weight",
        "ple.value_proj.weight",
        "ple.embed_table",
        "lm_head.qlo",
        "lm_head.qhi",
        "lm_head.sc",
        "layers.0.gdn.conv_w",
        "layers.3.qsa.q_norm",
        "layers.3.qsa.indexer.index_qk_proj.weight",
        "layers.3.mlp.experts.w_gate.q4",
    ]
    for rk in required_keys:
        assert rk in names, f"Missing required tensor {rk}"

    # Dequantize packed lm_head INT6-g32 directly from file bytes and verify zero NaNs & exact-0 special rows!
    lm_qlo = np.frombuffer(names["lm_head.qlo"][1], dtype=np.uint32).reshape(512, 32).astype(np.int64)
    lm_qhi = np.frombuffer(names["lm_head.qhi"][1], dtype=np.uint16).reshape(512, 32).astype(np.int64)
    lm_sc = np.frombuffer(names["lm_head.sc"][1], dtype=np.float16).reshape(512, 8).astype(np.float32)
    assert np.all(np.isfinite(lm_sc)) and np.all(lm_sc > 0.0), "Non-finite or zero scale in packed lm_head.sc"
    cols = [((((lm_qlo >> (i * 4)) & 0xF) | (((lm_qhi >> (i * 2)) & 0x3) << 4)) - 31).astype(np.float32) for i in range(8)]
    lm_deq = (np.stack(cols, axis=-1).reshape(512, 8, 32) * lm_sc[:, :, None]).reshape(512, 256)
    assert np.all(np.isfinite(lm_deq)), "Non-finite dequantized lm_head weights"
    assert np.all(lm_deq[507:512] == 0.0), "Packed special-token lm_head rows must dequantize to exact 0.0"

    if lm_w_ref is not None:
        # Verify non-degenerate logit spread on a unit-RMS hidden vector using dequantized packed weights!
        rng_chk = np.random.default_rng(999)
        x = rng_chk.standard_normal(256).astype(np.float32)
        x = x / np.sqrt(np.mean(x * x))
        logits = lm_deq @ x
        top20 = np.argsort(-logits)[:20]
        assert all((32 <= t < 127) or (256 <= t < 507) for t in top20), f"Non-printable token in top-20: {top20}"
        assert float(logits[top20[0]]) > 1.0, f"Degenerate max logit: {logits[top20[0]]}"
        assert float(np.std(logits[top20])) > 0.1, f"Collapsed top-20 spread: {np.std(logits[top20])}"
        assert np.all(logits[507:512] == 0.0), "Special token logits must be 0.0"

    print(f"[PASS] Verified {path} ({n_tens} tensors, all checksums/alignment/v2-meta/logits OK)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate deterministic 4L qwen4_mini_m8.jane fixture (pure NumPy)")
    ap.add_argument("--output", required=True, type=Path, help="Output .jane path (e.g. build/test_tmp/qwen4_mini_m8.jane)")
    ap.add_argument("--seed", type=int, default=20260401, help="Deterministic PRNG seed")
    ap.add_argument("--magic", choices=["OPTCv001", "JANEv001"], default="OPTCv001", help="Container magic header")
    ap.add_argument("--dense-fmt", choices=["h64_int6", "fp8_e4m3"], default="h64_int6", help="Dense linear quantization format")
    ap.add_argument("--hc-fmt", choices=["int8", "bf16"], default="int8", help="Dynamic HC matrix format")
    ap.add_argument("--verify", action="store_true", help="Read back and verify generated container")
    args = ap.parse_args()

    generate_mini_m8_jane(
        args.output,
        seed=args.seed,
        magic=args.magic.encode("ascii"),
        dense_fmt=args.dense_fmt,
        hc_fmt=args.hc_fmt,
        verify=args.verify,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
