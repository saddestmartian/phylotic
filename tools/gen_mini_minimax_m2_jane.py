#!/usr/bin/env python3
"""Synthetic Mini-MiniMax-M2 (`MiniMaxM2ForCausalLM`) `.jane` + `.opme` Generator & Reference Oracle.

Generates a deterministic 4-layer `MiniMaxM2ForCausalLM` (`H=256`, `I_moe=128`, `E=16 top-4`,
`4Q/2KV D=128`, `rotary_dim=64`, `rope_theta=5e6`, `eps=1e-6`, `V=512`, full-projection QK-Norm,
`e_score_correction_bias`) in `exl3_mcg` (`0xCBAC1FED`), `exl3_mul1` (`0x83DCD12D`), or `mxfp4`
formats, plus a minimal byte-level BPE `tokenizer.json`!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import pack_optc as po
import pack_mxfp4_jane as pmx
import pack_minimax_m2_jane as pmm


def _make_exl3_triplet(
    rng: np.random.Generator, k_dim: int, n_dim: int, bits_x2: int, scale: float
) -> tuple[bytes, bytes, bytes]:
    assert k_dim % 128 == 0 and n_dim % 128 == 0
    tr = rng.integers(-32768, 32768, size=(k_dim // 16, n_dim // 16, 8 * bits_x2), dtype=np.int16)
    su = (rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(k_dim,)) * np.float32(1.0 / math.sqrt(k_dim))).astype(np.float16)
    sv = (rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n_dim,)) * np.float32(scale)).astype(np.float16)
    return tr.tobytes(), su.tobytes(), sv.tobytes()


def _write_mini_tokenizer(tok_path: Path, vocab_size: int = 512) -> None:
    vocab: dict[str, int] = {}
    for i in range(256):
        if 33 <= i <= 126:
            vocab[chr(i)] = i
        elif i == 32:
            vocab["\u0120"] = i
        else:
            vocab[f"<byte_{i:02x}>"] = i
    for i in range(256, vocab_size - 2):
        vocab[f"t{i}"] = i
    vocab["]~!b["] = vocab_size - 2
    vocab["[e~["] = vocab_size - 1
    obj = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": vocab_size - 2, "content": "]~!b[", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": vocab_size - 1, "content": "[e~[", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": None,
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    tok_path.write_text(json.dumps(obj), encoding="utf-8")


def generate_mini_minimax_m2(
    out_dir: Path,
    *,
    expert_format: str = "exl3_mcg",
    bits_x2: int = 4,
    seed: int = 20270102,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    n_layers = 4
    H = 256
    V = 512
    n_q = 4
    n_kv = 2
    D = 128
    moe_I = 128
    n_exp = 16
    top_k = 4
    rotary_dim = 64
    rope_theta = 5000000.0
    eps = 1e-6

    cfg = {
        "architectures": ["MiniMaxM2ForCausalLM"],
        "model_type": "minimax_m2",
        "num_hidden_layers": n_layers,
        "hidden_size": H,
        "vocab_size": V,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": D,
        "intermediate_size": moe_I,
        "num_local_experts": n_exp,
        "num_experts_per_tok": top_k,
        "rotary_dim": rotary_dim,
        "rope_theta": rope_theta,
        "rms_norm_eps": eps,
        "hidden_act": "silu",
        "qk_norm_type": "per_layer",
        "max_position_embeddings": 1024,
        "bos_token_id": V - 2,
        "eos_token_id": [V - 1],
    }

    stem = f"mini_minimax_m2_{expert_format}"
    out_jane = out_dir / f"{stem}.jane"
    out_opme = out_dir / f"{stem}.opme"
    out_tok = out_dir / "tokenizer.json"
    _write_mini_tokenizer(out_tok, V)

    wr = po.OptcContainerWriter(stream_dir=out_dir)

    def to_bf16_bytes(arr_f32: np.ndarray) -> bytes:
        u32 = arr_f32.astype(np.float32).view(np.uint32)
        u16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)
        return u16.tobytes()

    def add_bf16(k: str, arr: np.ndarray) -> None:
        wr.add(k, po.FMT_BF16, list(arr.shape), to_bf16_bytes(arr))

    def add_fp32(k: str, arr: np.ndarray) -> None:
        wr.add(k, po.FMT_FP32, list(arr.shape), arr.astype(np.float32).tobytes())

    def add_dense(k: str, k_dim: int, n_dim: int, scale: float = 0.05, lm_head_bias: bool = False) -> None:
        if expert_format in ("exl3_mcg", "exl3_mul1"):
            fmt_id = po.FMT_EXL3_MCG if expert_format == "exl3_mcg" else po.FMT_EXL3_MUL1
            bx2 = 12 if lm_head_bias else bits_x2
            tb, ub, vb = _make_exl3_triplet(rng, k_dim, n_dim, bx2, scale)
            if lm_head_bias:
                # Boost printable ASCII token rows in svh so smoke generation yields readable ASCII
                sv = np.frombuffer(vb, dtype=np.float16).copy()
                sv[65:91] = (sv[65:91].astype(np.float32) * 3.0).astype(np.float16)
                sv[97:123] = (sv[97:123].astype(np.float32) * 3.0).astype(np.float16)
                sv[V - 1] = np.float16(0.01)
                vb = sv.tobytes()
            wr.add(f"{k}.trellis", fmt_id, [k_dim // 16, n_dim // 16, 8 * bx2], tb)
            wr.add(f"{k}.suh", po.FMT_FP16, [k_dim], ub)
            wr.add(f"{k}.svh", po.FMT_FP16, [n_dim], vb)
        else:
            w = rng.standard_normal((n_dim, k_dim)).astype(np.float32) * scale
            if lm_head_bias:
                w[65:91] *= 3.0
                w[97:123] *= 3.0
                w[V - 1] *= 0.05
            fp8_b, sc_b = pmx.pack_fp8_e4m3_row_numpy(w)
            wr.add(f"{k}.fp8", po.FMT_FP8_E4M3, [n_dim, k_dim], fp8_b)
            wr.add(f"{k}.sc", po.FMT_FP32, [n_dim], sc_b)

    add_bf16("embed.weight", rng.standard_normal((V, H)).astype(np.float32) * 0.05)
    add_fp32("norm.weight", np.ones((H,), dtype=np.float32))
    add_dense("lm_head", H, V, scale=0.05, lm_head_bias=True)

    qkind = (
        pmm.SLAB_QUANT_EXL3_MCG
        if expert_format == "exl3_mcg"
        else (pmm.SLAB_QUANT_EXL3_MUL1 if expert_format == "exl3_mul1" else pmm.SLAB_QUANT_MXFP4)
    )
    bx2_moe = bits_x2 if qkind != pmm.SLAB_QUANT_MXFP4 else 0
    layout = pmm.compute_opme_layout(H, moe_I, qkind, bx2_moe)

    with open(out_opme, "wb") as opme_f:
        opme_f.write(pmm.build_opme_header_page(n_layers, n_exp, H, moe_I, layout["slab_bytes"], qkind, bx2_moe))
        slab = bytearray(layout["slab_bytes"])

        for li in range(n_layers):
            op = f"layers.{li}"
            add_fp32(f"{op}.input_norm", np.ones((H,), dtype=np.float32) + rng.standard_normal((H,)).astype(np.float32) * 0.02)
            add_fp32(f"{op}.post_attn_norm", np.ones((H,), dtype=np.float32) + rng.standard_normal((H,)).astype(np.float32) * 0.02)
            # Full-projection per-layer QK-Norm!
            add_fp32(f"{op}.attn.q_norm", np.ones((n_q * D,), dtype=np.float32) + rng.standard_normal((n_q * D,)).astype(np.float32) * 0.02)
            add_fp32(f"{op}.attn.k_norm", np.ones((n_kv * D,), dtype=np.float32) + rng.standard_normal((n_kv * D,)).astype(np.float32) * 0.02)

            add_dense(f"{op}.attn.wq", H, n_q * D)
            add_dense(f"{op}.attn.wk", H, n_kv * D)
            add_dense(f"{op}.attn.wv", H, n_kv * D)
            add_dense(f"{op}.attn.wo", n_q * D, H)

            add_fp32(f"{op}.mlp.router_w", rng.standard_normal((n_exp, H)).astype(np.float32) * 0.1)
            add_fp32(f"{op}.mlp.expert_bias", 8.0 + rng.standard_normal((n_exp,)).astype(np.float32) * 0.2)

            for _e in range(n_exp):
                slab[:] = b"\x00" * layout["slab_bytes"]
                if qkind != pmm.SLAB_QUANT_MXFP4:
                    for k_dim, n_dim, t_off, u_off, v_off in [
                        (H, moe_I, layout["gate_trellis_off"], layout["gate_suh_off"], layout["gate_svh_off"]),
                        (H, moe_I, layout["up_trellis_off"], layout["up_suh_off"], layout["up_svh_off"]),
                        (moe_I, H, layout["down_trellis_off"], layout["down_suh_off"], layout["down_svh_off"]),
                    ]:
                        tb, ub, vb = _make_exl3_triplet(rng, k_dim, n_dim, bits_x2, 0.05)
                        slab[t_off : t_off + len(tb)] = tb
                        slab[u_off : u_off + len(ub)] = ub
                        slab[v_off : v_off + len(vb)] = vb
                else:
                    for (r, c), q_off, s_off in [
                        ((moe_I, H), layout["gate_q4_off"], layout["gate_sc_off"]),
                        ((moe_I, H), layout["up_q4_off"], layout["up_sc_off"]),
                        ((H, moe_I), layout["down_q4_off"], layout["down_sc_off"]),
                    ]:
                        q4, sc_u8 = pmx.quantize_mxfp4_ue8m0_numpy(rng.standard_normal((r, c)).astype(np.float32) * 0.05)
                        q4_b, sc_b = q4.tobytes(), sc_u8.tobytes()
                        slab[q_off : q_off + len(q4_b)] = q4_b
                        slab[s_off : s_off + len(sc_b)] = sc_b
                opme_f.write(slab)

    dense_fmt = expert_format if expert_format in ("exl3_mcg", "exl3_mul1") else "fp8_e4m3"
    meta = pmm.build_minimax_m2_metadata(
        cfg,
        name=f"Mini-MiniMax-M2-{expert_format.upper()}",
        expert_format=expert_format,
        dense_format=dense_fmt,
        lm_head_format=dense_fmt,
        exl3_bits_x2=bx2_moe,
        opme_filename=out_opme.name,
        slab_bytes=layout["slab_bytes"],
    )
    wr.write(str(out_jane), meta, magic=po.JANE_MAGIC)
    return {
        "jane_path": str(out_jane),
        "opme_path": str(out_opme),
        "tokenizer_path": str(out_tok),
        "slab_bytes": layout["slab_bytes"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate synthetic mini MiniMax-M2 .jane + .opme for local E2E testing.")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--expert-format", choices=("exl3_mcg", "exl3_mul1", "mxfp4"), default="exl3_mcg")
    ap.add_argument("--bits-x2", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20270102)
    args = ap.parse_args()
    res = generate_mini_minimax_m2(args.out_dir, expert_format=args.expert_format, bits_x2=args.bits_x2, seed=args.seed)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
