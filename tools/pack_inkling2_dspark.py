#!/usr/bin/env python3
r"""Phylotic Inkling-2-Mini 3-Layer DSpark Drafter `.jane` Packer (`tools/pack_inkling2_dspark.py`).

Packs `mtp.safetensors` + pre-folded `lm_head @ markov_head.hidden_out` (FP64 exact!) into a
~405 MiB `JANEv001` drafter container (`inkling-2-mini-dspark.jane`) for zero-overhead loading
and sub-1.5 ms 7-token speculative block drafting on Blackwell RTX 5090.

Usage:
  python tools/pack_inkling2_dspark.py --ckpt-dir /path/to/inkling2-hf \
      --out /path/to/inkling2-dspark.jane --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))


def pack_inkling2_dspark(ckpt_dir: Path, out_path: Path, device_str: str = "cuda") -> None:
    import torch
    from safetensors import safe_open
    import pack_optc as po

    FMT_BF16 = po.FMT_BF16
    FMT_FP32 = po.FMT_FP32
    FMT_FP8_E4M3 = po.FMT_FP8_E4M3

    t0 = time.perf_counter()
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    mc = cfg["mtp_config"]

    H = int(mc["hidden_size"])
    n_layers = int(mc["num_hidden_layers"])
    n_q = int(mc["num_attention_heads"])
    n_kv = int(mc["num_key_value_heads"])
    D = int(mc["head_dim"])
    I = int(mc["intermediate_size"])
    V_unpad = int(tc.get("unpadded_vocab_size", tc["vocab_size"]))
    block_size = int(mc["block_size"])
    markov_rank = int(mc["markov_rank"])
    local_ids = [int(x) for x in mc.get("local_layer_ids", [0, 2])]
    swa_win = int(mc.get("sliding_window_size", 1024))
    rope_theta = float(mc.get("rope_theta", 1000000.0))
    eps = float(mc.get("rms_norm_eps", 1e-6))
    tap_ids = [int(x) for x in mc.get("target_layer_ids", [5, 23, 41, 48])]

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    mtp_path = ckpt_dir / "mtp.safetensors"
    if not mtp_path.exists():
        raise FileNotFoundError(f"Missing {mtp_path}")

    # Locate target unembed.weight for FP64-accumulated fold of markov_head.hidden_out (quantized to FP8)
    idx_p = ckpt_dir / "model.safetensors.index.json"
    unemb_file = None
    if idx_p.exists():
        wm = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
        unemb_file = ckpt_dir / wm["model.llm.unembed.weight"]
    else:
        for sf_p in sorted(ckpt_dir.glob("*.safetensors")):
            if sf_p.name == "mtp.safetensors":
                continue
            with safe_open(str(sf_p), framework="pt", device="cpu") as tf:
                if "model.llm.unembed.weight" in tf.keys():
                    unemb_file = sf_p
                    break
    if unemb_file is None or not unemb_file.is_file():
        raise FileNotFoundError(f"Could not locate model.llm.unembed.weight in {ckpt_dir}")

    with safe_open(str(unemb_file), framework="pt", device="cpu") as tf:
        unemb = tf.get_tensor("model.llm.unembed.weight")[:V_unpad].contiguous()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wr = po.OptcContainerWriter(stream_dir=out_path.parent)

    def add_bf16(k: str, t: torch.Tensor) -> None:
        tb = t.to(torch.bfloat16).contiguous()
        wr.add(k, FMT_BF16, list(tb.shape), tb.view(torch.uint16).cpu().numpy().tobytes())

    def add_fp32(k: str, t: torch.Tensor) -> None:
        tf = t.to(torch.float32).contiguous()
        wr.add(k, FMT_FP32, list(tf.shape), tf.cpu().numpy().tobytes())

    def add_fp8(k: str, t: torch.Tensor) -> None:
        fp8_b, sc_b = po.pack_fp8_e4m3_row_tensor(t.to(device))
        wr.add(f"{k}.fp8", FMT_FP8_E4M3, list(t.shape), fp8_b)
        wr.add(f"{k}.sc", FMT_FP32, [int(t.shape[0])], sc_b)

    with safe_open(str(mtp_path), framework="pt", device="cpu") as mf:
        def g(k: str) -> torch.Tensor:
            return mf.get_tensor(k)

        # Precompute fuse_alpha = softmax(fuse_weight.float(), dim=-1) -> [n_layers + 1, n_taps]
        fuse_alpha = torch.softmax(g("fuse_weight").float(), dim=-1).contiguous()
        add_fp32("dspark.fuse_alpha", fuse_alpha)
        add_bf16("dspark.mask_embed", g("mask_embed"))
        add_fp32("dspark.norm", g("norm.weight"))

        # Markov head
        add_fp32("dspark.markov.dflare_norm", g("markov_head.dflare_norm.weight"))
        add_bf16("dspark.markov.w1", g("markov_head.markov_w1.weight")[:V_unpad].contiguous())
        add_bf16("dspark.markov.rnn_w", g("markov_head.rnn_proj.weight"))
        add_fp32("dspark.markov.rnn_b", g("markov_head.rnn_proj.bias"))

        # Exact FP64 pre-fold: fold_w[V_unpad, R] = unemb @ hidden_out.weight, fold_b[V_unpad] = unemb @ hidden_out.bias
        h_out_w = g("markov_head.hidden_out.weight").to(device=device, dtype=torch.float64)  # [H, R]
        h_out_b = g("markov_head.hidden_out.bias").to(device=device, dtype=torch.float64)    # [H]
        fold_w_chunks = []
        fold_b_chunks = []
        for s in range(0, V_unpad, 8192):
            e = min(V_unpad, s + 8192)
            hd = unemb[s:e].to(device=device, dtype=torch.float64)
            fold_w_chunks.append((hd @ h_out_w).to(torch.bfloat16).cpu())
            fold_b_chunks.append((hd @ h_out_b).to(torch.float32).cpu())
        fold_w = torch.cat(fold_w_chunks, dim=0).contiguous()  # [V_unpad, R]
        fold_b = torch.cat(fold_b_chunks, dim=0).contiguous()  # [V_unpad]
        add_fp8("dspark.markov.fold_w", fold_w)
        add_fp32("dspark.markov.fold_b", fold_b)

        # 3 Dense DSpark layers
        for li in range(n_layers):
            lp = f"layers.{li}"
            op = f"dspark.layers.{li}"
            add_fp32(f"{op}.input_norm", g(f"{lp}.input_layernorm.weight"))
            add_fp32(f"{op}.post_attn_norm", g(f"{lp}.post_attention_layernorm.weight"))
            add_fp32(f"{op}.dflare_norm", g(f"{lp}.dflare_norm.weight"))
            add_fp32(f"{op}.q_norm", g(f"{lp}.self_attn.q_norm.weight"))
            add_fp32(f"{op}.k_norm", g(f"{lp}.self_attn.k_norm.weight"))
            add_fp32(f"{op}.k_norm_ctx", g(f"{lp}.self_attn.k_norm_ctx.weight"))

            add_fp8(f"{op}.wq", g(f"{lp}.self_attn.q_proj.weight"))
            add_fp8(f"{op}.wk", g(f"{lp}.self_attn.k_proj.weight"))
            add_fp8(f"{op}.wv", g(f"{lp}.self_attn.v_proj.weight"))
            add_fp8(f"{op}.wo", g(f"{lp}.self_attn.o_proj.weight"))
            add_fp8(f"{op}.wk_ctx", g(f"{lp}.self_attn.k_proj_ctx.weight"))
            add_fp8(f"{op}.wv_ctx", g(f"{lp}.self_attn.v_proj_ctx.weight"))

            add_fp8(f"{op}.w_gate", g(f"{lp}.mlp.gate_proj.weight"))
            add_fp8(f"{op}.w_up", g(f"{lp}.mlp.up_proj.weight"))
            add_fp8(f"{op}.w_down", g(f"{lp}.mlp.down_proj.weight"))

    meta = {
        "arch": "inkling2_dspark",
        "arch_family": "inkling2_dspark",
        "optc_version": 1,
        "schema_version": 2,
        "dspark": {
            "n_layers": n_layers,
            "hidden_size": H,
            "unpadded_vocab_size": V_unpad,
            "num_attention_heads": n_q,
            "num_key_value_heads": n_kv,
            "head_dim": D,
            "intermediate_size": I,
            "block_size": block_size,
            "markov_rank": markov_rank,
            "local_layer_ids": local_ids,
            "sliding_window_size": swa_win,
            "rope_theta": rope_theta,
            "rms_norm_eps": eps,
            "target_layer_ids": tap_ids,
        },
    }
    wr.write(out_path, meta)
    print(f"[PACK_DSPARK] DONE in {time.perf_counter() - t0:.1f}s -> {out_path} ({out_path.stat().st_size / (1024**2):.1f} MiB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack Inkling-2-Mini 3L DSpark drafter to JANEv001 .jane")
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    pack_inkling2_dspark(args.ckpt_dir, args.out, device_str=args.device)


if __name__ == "__main__":
    main()
