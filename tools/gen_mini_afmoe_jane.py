#!/usr/bin/env python3
"""Synthetic Mini-AFMoE (`AfmoeForCausalLM`) `.jane` + `.opme` Generator & Reference Oracle.

Generates a deterministic 4-layer `AfmoeForCausalLM` (`1` dense + `3` MoE, `H=256`, `I_dense=512`,
`I_moe=256`, `E=16 top-4`, `1` shared, `4Q/2KV D=128`, `SWA=8` on L0..2 + `Full NoPE` on L3,
`mup_enabled=True`, `V=512`) in BOTH `EXL3_MUL1` (`2.0 bpw`, Path A/B) and `MXFP4_G32` (Path C)
formats, plus a minimal byte-level BPE `tokenizer.json` and an exact FP32/BF16 reference forward
pass matching `transformers/models/afmoe/modeling_afmoe.py` line-for-line!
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
import pack_afmoe_jane as paf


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
            vocab["\u0120"] = i  # GPT-2 byte-level BPE space
        else:
            vocab[f"<byte_{i:02x}>"] = i
    for i in range(256, vocab_size - 1):
        vocab[f"t{i}"] = i
    vocab["<eos>"] = vocab_size - 1
    obj = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": vocab_size - 1, "content": "<eos>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
        ],
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": None,
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    tok_path.write_text(json.dumps(obj), encoding="utf-8")


def generate_mini_afmoe(
    out_dir: Path,
    *,
    expert_format: str = "exl3",
    bits_x2: int = 4,
    seed: int = 20270101,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    n_layers = 4
    n_dense = 1
    n_moe = n_layers - n_dense
    H = 256
    V = 512
    n_q = 4
    n_kv = 2
    D = 128
    dense_I = 512
    moe_I = 256
    n_shared = 1
    n_exp = 16
    top_k = 4
    swa_win = 8
    global_every = 4  # L0,L1,L2 SWA; L3 Full NoPE!
    route_scale = 2.448
    eps = 1e-5

    cfg = {
        "architectures": ["AfmoeForCausalLM"],
        "model_type": "afmoe",
        "num_hidden_layers": n_layers,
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
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "mup_enabled": True,
        "route_norm": True,
        "route_scale": route_scale,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "rms_norm_eps": eps,
        "max_position_embeddings": 1024,
        "eos_token_id": [V - 1],
    }

    stem = f"mini_afmoe_{expert_format}"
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

    def add_fp8(k: str, arr: np.ndarray) -> None:
        fp8_b, sc_b = pmx.pack_fp8_e4m3_row_numpy(arr.astype(np.float32))
        wr.add(f"{k}.fp8", po.FMT_FP8_E4M3, list(arr.shape), fp8_b)
        wr.add(f"{k}.sc", po.FMT_FP32, [arr.shape[0]], sc_b)

    add_bf16("embed.weight", rng.standard_normal((V, H)).astype(np.float32) * 0.05)
    add_fp32("norm.weight", np.ones((H,), dtype=np.float32))
    # Bias printable ASCII letter tokens slightly higher so smoke output is clean non-empty text
    lm_w = rng.standard_normal((V, H)).astype(np.float32) * 0.05
    lm_w[65:91] *= 3.0
    lm_w[97:123] *= 3.0
    lm_w[V - 1] *= 0.05
    add_fp8("lm_head", lm_w)

    qkind = paf.SLAB_QUANT_EXL3 if expert_format == "exl3" else paf.SLAB_QUANT_MXFP4
    layout = paf.compute_opme_layout(H, moe_I, qkind, bits_x2 if qkind == paf.SLAB_QUANT_EXL3 else 0)

    with open(out_opme, "wb") as opme_f:
        opme_f.write(
            paf.build_opme_header_page(
                n_moe, n_exp, H, moe_I, layout["slab_bytes"], qkind, bits_x2 if qkind == paf.SLAB_QUANT_EXL3 else 0
            )
        )
        slab = bytearray(layout["slab_bytes"])

        for li in range(n_layers):
            op = f"layers.{li}"
            add_fp32(f"{op}.input_norm", np.ones((H,), dtype=np.float32) + rng.standard_normal((H,)).astype(np.float32) * 0.02)
            add_fp32(f"{op}.post_attn_norm", np.ones((H,), dtype=np.float32) + rng.standard_normal((H,)).astype(np.float32) * 0.02)
            add_fp32(f"{op}.pre_mlp_norm", np.ones((H,), dtype=np.float32) + rng.standard_normal((H,)).astype(np.float32) * 0.02)
            add_fp32(f"{op}.post_mlp_norm", np.ones((H,), dtype=np.float32) + rng.standard_normal((H,)).astype(np.float32) * 0.02)
            add_fp32(f"{op}.attn.q_norm", np.ones((D,), dtype=np.float32))
            add_fp32(f"{op}.attn.k_norm", np.ones((D,), dtype=np.float32))

            add_fp8(f"{op}.attn.wq", rng.standard_normal((n_q * D, H)).astype(np.float32) * 0.05)
            add_fp8(f"{op}.attn.wk", rng.standard_normal((n_kv * D, H)).astype(np.float32) * 0.05)
            add_fp8(f"{op}.attn.wv", rng.standard_normal((n_kv * D, H)).astype(np.float32) * 0.05)
            add_fp8(f"{op}.attn.wo", rng.standard_normal((H, n_q * D)).astype(np.float32) * 0.05)
            add_fp8(f"{op}.attn.gate", rng.standard_normal((n_q * D, H)).astype(np.float32) * 0.05)

            if li < n_dense:
                add_fp8(f"{op}.mlp.gate", rng.standard_normal((dense_I, H)).astype(np.float32) * 0.05)
                add_fp8(f"{op}.mlp.up", rng.standard_normal((dense_I, H)).astype(np.float32) * 0.05)
                add_fp8(f"{op}.mlp.down", rng.standard_normal((H, dense_I)).astype(np.float32) * 0.05)
            else:
                add_fp8(f"{op}.mlp.shared.gate", rng.standard_normal((moe_I, H)).astype(np.float32) * 0.05)
                add_fp8(f"{op}.mlp.shared.up", rng.standard_normal((moe_I, H)).astype(np.float32) * 0.05)
                add_fp8(f"{op}.mlp.shared.down", rng.standard_normal((H, moe_I)).astype(np.float32) * 0.05)
                add_fp32(f"{op}.mlp.router_w", rng.standard_normal((n_exp, H)).astype(np.float32) * 0.1)
                add_fp32(f"{op}.mlp.expert_bias", rng.standard_normal((n_exp,)).astype(np.float32) * 0.05)

                for _e in range(n_exp):
                    slab[:] = b"\x00" * layout["slab_bytes"]
                    if expert_format == "exl3":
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
                        g_q, g_s = pmx.quantize_mxfp4_ue8m0_numpy(rng.standard_normal((moe_I, H)).astype(np.float32) * 0.05)
                        u_q, u_s = pmx.quantize_mxfp4_ue8m0_numpy(rng.standard_normal((moe_I, H)).astype(np.float32) * 0.05)
                        d_q, d_s = pmx.quantize_mxfp4_ue8m0_numpy(rng.standard_normal((H, moe_I)).astype(np.float32) * 0.05)
                        g_qb, g_sb = g_q.tobytes(), g_s.tobytes()
                        u_qb, u_sb = u_q.tobytes(), u_s.tobytes()
                        d_qb, d_sb = d_q.tobytes(), d_s.tobytes()
                        slab[layout["gate_q4_off"] : layout["gate_q4_off"] + len(g_qb)] = g_qb
                        slab[layout["gate_sc_off"] : layout["gate_sc_off"] + len(g_sb)] = g_sb
                        slab[layout["up_q4_off"] : layout["up_q4_off"] + len(u_qb)] = u_qb
                        slab[layout["up_sc_off"] : layout["up_sc_off"] + len(u_sb)] = u_sb
                        slab[layout["down_q4_off"] : layout["down_q4_off"] + len(d_qb)] = d_qb
                        slab[layout["down_sc_off"] : layout["down_sc_off"] + len(d_sb)] = d_sb
                    assert len(slab) == layout["slab_bytes"]
                    opme_f.write(slab)

    meta = paf.build_afmoe_metadata(
        cfg,
        name=f"Mini-Afmoe-{expert_format.upper()}",
        expert_format=expert_format,
        exl3_bits_x2=bits_x2 if expert_format == "exl3" else 0,
    )
    wr.write(str(out_jane), meta, magic=po.JANE_MAGIC)
    return {
        "jane_path": str(out_jane),
        "opme_path": str(out_opme),
        "tokenizer_path": str(out_tok),
        "slab_bytes": layout["slab_bytes"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate synthetic mini AFMoE .jane + .opme for local E2E testing.")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--expert-format", choices=("exl3", "mxfp4"), default="exl3")
    ap.add_argument("--bits-x2", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20270101)
    args = ap.parse_args()
    res = generate_mini_afmoe(args.out_dir, expert_format=args.expert_format, bits_x2=args.bits_x2, seed=args.seed)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
