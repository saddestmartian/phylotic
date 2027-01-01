#!/usr/bin/env python3
"""Phylotic Inkling-2-Mini (Looped MoE) `.jane` Container Packer (`tools/pack_inkling2_jane.py`).

Packs Thinking Machines / community `inkling2_loop` checkpoints (e.g., `OpenUncensored/Inkling-2-Mini-Uncensored`
or `thinkingmachines/Inkling-2-Mini`) into a single self-contained `JANEv001` v2 `.jane` file:
  - Routed experts L0..19:  BIT-EXACT native ModelOpt `NVFP4_UE4M3_G16` passthrough (deinterleaved `w13` -> `[gate, up]`,
                            `s2 = amax / outer_scale_denominator`), ZERO re-quantization loss!
  - Routed experts L20..23: BIT-EXACT native `MXFP8` (`F8_E4M3` + `UE8M0` g32) passthrough (deinterleaved `w13`), ZERO loss!
  - Dense attention projections (`wq_du`, `wk_dv`, `wv_dv`, `wr_du`, `gate_attn`, `wo_ud`) & unpadded `lm_head` (200,058 rows):
                            Native Blackwell per-row `FP8_E4M3` (8.0 bpw, zero WHT, ~0.0005 KLD).
  - Embeddings (`BF16`), Norms / AttnRes / Cross-Pass Message Queries / Router / Short-Convs (`FP32` / `BF16` exact).

Usage:
  python tools/pack_inkling2_jane.py --ckpt-dir /path/to/inkling2-hf --out /path/to/inkling2.jane --device cuda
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

FMT_MXFP8_U8 = 13  # MXFP8 E4M3 weights (uint8) + UE8M0 g32 scales (uint8)


def _deinterleave_dim1(t):
    """Checkpoint stores w13_weight / w13_weight_scale interleaved `[g0, u0, g1, u1, ...]` along dim 1.
    Deinterleave to contiguous `[g0..g_{I-1}, u0..u_{I-1}]` at pack time (0 runtime cost!).
    """
    e, n2, *rest = t.shape
    if (n2 % 2) != 0:
        raise ValueError(f"Expected even dim1 for deinterleave, got {t.shape}")
    return t.reshape(e, n2 // 2, 2, *rest).transpose(1, 2).reshape(e, n2, *rest).contiguous()


def pack_inkling2_checkpoint(ckpt_dir: Path, out_path: Path, device_str: str = "cuda", name: str = "") -> None:
    import torch
    from safetensors import safe_open
    import pack_optc as po

    FMT_BF16 = po.FMT_BF16
    FMT_FP32 = po.FMT_FP32
    FMT_NVFP4 = po.FMT_NVFP4
    FMT_FP8_E4M3 = po.FMT_FP8_E4M3

    t0 = time.perf_counter()
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    if tc.get("model_type") != "inkling2_loop_text" and cfg.get("model_type") != "inkling2_loop":
        raise ValueError(f"Expected inkling2_loop config, got {cfg.get('model_type')}")

    n_layers = int(tc["num_hidden_layers"])
    H = int(tc["hidden_size"])
    V = int(tc["vocab_size"])
    V_unpad = int(tc.get("unpadded_vocab_size", V))
    n_q = int(tc["num_attention_heads"])
    n_kv = int(tc["num_key_value_heads"])
    D = int(tc["head_dim"])
    d_rel = int(tc["d_rel"])
    rel_extent = int(tc["rel_extent"])
    swa_win = int(tc["sliding_window_size"])
    n_blk_layers = int(tc["n_layers_per_attn_res_block"])
    n_exp = int(tc["n_routed_experts"])
    top_k = int(tc["num_experts_per_tok"])
    moe_I = int(tc["intermediate_size"])
    lc = tc.get("loop_config", {})
    loop_start = int(lc.get("core_start", 6))
    loop_end = int(lc.get("core_end", 18))
    loop_passes = int(lc.get("num_passes", 3))
    loop_rank = int(lc.get("gate_rank", 64))
    local_ids = set(int(x) for x in tc.get("local_layer_ids", []))

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    # Open safetensors map
    idx_p = ckpt_dir / "model.safetensors.index.json"
    if idx_p.exists():
        wm = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
    else:
        wm = {}
        for sf_p in sorted(ckpt_dir.glob("*.safetensors")):
            if sf_p.name == "mtp.safetensors":
                continue
            with safe_open(str(sf_p), framework="pt", device="cpu") as f:
                for k in f.keys():
                    wm[k] = sf_p.name

    handles: dict[str, object] = {}

    def get_t(key: str) -> torch.Tensor:
        fn = wm[key]
        if fn not in handles:
            handles[fn] = safe_open(str(ckpt_dir / fn), framework="pt", device="cpu")
        return handles[fn].get_tensor(key)

    def has_t(key: str) -> bool:
        return key in wm

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wr = po.OptcContainerWriter(stream_dir=out_path.parent)
    counts = {"nvfp4_pass": 0, "mxfp8_pass": 0, "fp8_dense": 0, "bf16": 0, "fp32": 0}

    def add_bf16(k: str, t: torch.Tensor) -> None:
        tb = t.to(torch.bfloat16).contiguous()
        wr.add(k, FMT_BF16, list(tb.shape), tb.view(torch.uint16).cpu().numpy().tobytes())
        counts["bf16"] += 1

    def add_fp32(k: str, t: torch.Tensor) -> None:
        tf = t.to(torch.float32).contiguous()
        wr.add(k, FMT_FP32, list(tf.shape), tf.cpu().numpy().tobytes())
        counts["fp32"] += 1

    def add_fp8_dense(k: str, t: torch.Tensor) -> None:
        fp8_b, sc_b = po.pack_fp8_e4m3_row_tensor(t.to(device))
        wr.add(f"{k}.fp8", FMT_FP8_E4M3, list(t.shape), fp8_b)
        wr.add(f"{k}.sc", FMT_FP32, [int(t.shape[0])], sc_b)
        counts["fp8_dense"] += 1

    # 1) Top-level embed, norms, attn_res, cross-pass message queries, unpadded lm_head
    add_bf16("embed.weight", get_t("model.llm.embed.weight"))
    add_fp32("embed_norm.weight", get_t("model.llm.embed_norm.weight"))
    add_fp32("norm.weight", get_t("model.llm.norm.weight"))
    add_fp32("attn_res.output_query", get_t("model.llm.attn_res.output_query"))

    # Merge middle_cycle_cross_pass_queries [2*L_loop, H] + kv_queries [2*L_loop, H] -> [L_loop, 4, H] (q, k, v, mlp)
    n_loop = loop_end - loop_start
    cp_q = get_t("model.llm.middle_cycle_cross_pass_queries").float().reshape(n_loop, 2, H)
    cp_kv = get_t("model.llm.middle_cycle_cross_pass_kv_queries").float().reshape(n_loop, 2, H)
    msg_q = torch.stack([cp_q[:, 0], cp_kv[:, 0], cp_kv[:, 1], cp_q[:, 1]], dim=1).contiguous()
    add_fp32("message_input.query", msg_q)

    # Unpadded lm_head [V_unpad, H] packed as FP8_E4M3 per-row (440 MB, ~0.25 ms decode, zero padding waste)
    unemb = get_t("model.llm.unembed.weight")[:V_unpad].contiguous()
    add_fp8_dense("lm_head", unemb)

    # 2) Per-layer packing (L0..23)
    layer_types: list[str] = []
    expert_formats: list[str] = []
    for li in range(n_layers):
        lp = f"model.llm.layers.{li}"
        op = f"layers.{li}"
        is_full = (li not in local_ids) if local_ids else ((li + 1) % 6 == 0)
        is_loop = (loop_start <= li < loop_end)
        layer_types.append("FULL" if is_full else "SWA")

        # AttnRes queries (note: attn_queries.{li-1} for li >= 1)
        if li > 0:
            add_fp32(f"{op}.attn_res_q", get_t(f"model.llm.attn_res.attn_queries.{li - 1}"))
        add_fp32(f"{op}.mlp_res_q", get_t(f"model.llm.attn_res.mlp_queries.{li}"))

        # Norms
        if is_full:
            add_fp32(f"{op}.q_input_norm", get_t(f"{lp}.q_input_norm.weight"))
            add_fp32(f"{op}.k_input_norm", get_t(f"{lp}.k_input_norm.weight"))
            add_fp32(f"{op}.v_input_norm", get_t(f"{lp}.v_input_norm.weight"))
        else:
            add_fp32(f"{op}.attn_norm", get_t(f"{lp}.attn_norm.weight"))
        add_fp32(f"{op}.mlp_norm", get_t(f"{lp}.mlp_norm.weight"))

        # Loop controllers (4 message gates: attn(q), k, v, mlp)
        if is_loop:
            for src_c, dst_c in (("attn", "q_gate"), ("k", "k_gate"), ("v", "v_gate"), ("mlp", "mlp_gate")):
                add_bf16(f"{op}.ctrl.{dst_c}.down", get_t(f"{lp}.controllers.{src_c}.down_weight"))
                add_fp32(f"{op}.ctrl.{dst_c}.forget", get_t(f"{lp}.controllers.{src_c}.forget_weight"))
                add_fp32(f"{op}.ctrl.{dst_c}.gain", get_t(f"{lp}.controllers.{src_c}.gain_weight"))

        # Attention projections (FP8_E4M3 per-row)
        # Fuse [wq_du(3072); gate_attn(3072); wr_du(384)] for single-GEMV Q+Gate+Rel decode?
        # Keep clean individual + fused q_gate_r where convenient; store individual cleanly for zero-bug parity first!
        add_fp8_dense(f"{op}.attn.wq", get_t(f"{lp}.attn.wq_du.weight"))
        add_fp8_dense(f"{op}.attn.wk", get_t(f"{lp}.attn.wk_dv.weight"))
        add_fp8_dense(f"{op}.attn.wv", get_t(f"{lp}.attn.wv_dv.weight"))
        add_fp8_dense(f"{op}.attn.wr", get_t(f"{lp}.attn.wr_du.weight"))
        add_fp8_dense(f"{op}.attn.gate", get_t(f"{lp}.attn.gate_attn.weight"))
        add_fp8_dense(f"{op}.attn.wo", get_t(f"{lp}.attn.wo_ud.weight"))

        add_fp32(f"{op}.attn.q_scale", get_t(f"{lp}.attn.q_l2_clip.scale"))
        add_fp32(f"{op}.attn.rel_scale", get_t(f"{lp}.attn.rel_l2_clip.scale"))
        add_bf16(f"{op}.attn.rel_proj", get_t(f"{lp}.attn.rel_logits_proj.proj"))
        add_fp32(f"{op}.attn.sink_proj", get_t(f"{lp}.attn.attn_sink_proj.weight"))

        # Short convolutions
        if is_full:
            add_fp32(f"{op}.attn.k_sconv.static_w", get_t(f"{lp}.attn.k_sconv.static_w"))
            add_fp32(f"{op}.attn.k_sconv.weight_proj", get_t(f"{lp}.attn.k_sconv.weight_proj"))
            add_fp32(f"{op}.attn.v_sconv.static_w", get_t(f"{lp}.attn.v_sconv.static_w"))
            add_fp32(f"{op}.attn.v_sconv.weight_proj", get_t(f"{lp}.attn.v_sconv.weight_proj"))
        else:
            add_fp32(f"{op}.attn.k_sconv", get_t(f"{lp}.attn.k_sconv.weight").squeeze(1))
            add_fp32(f"{op}.attn.v_sconv", get_t(f"{lp}.attn.v_sconv.weight").squeeze(1))
        add_fp32(f"{op}.attn_sconv", get_t(f"{lp}.attn_sconv.weight").squeeze(1))
        add_fp32(f"{op}.mlp_sconv", get_t(f"{lp}.mlp_sconv.weight").squeeze(1))

        # Router (exact FP32!)
        add_fp32(f"{op}.mlp.router_w", get_t(f"{lp}.mlp.gate.weight"))
        add_fp32(f"{op}.mlp.router_b", get_t(f"{lp}.mlp.gate.bias"))

        # Routed Experts: Native NVFP4 passthrough (L0..19) vs Native MXFP8 passthrough (L20..23)
        if has_t(f"{lp}.mlp.experts.w13_weight_amax"):
            expert_formats.append("nvfp4")
            w13_q4 = _deinterleave_dim1(get_t(f"{lp}.mlp.experts.w13_weight"))  # U8 [E, 2I, H/2]
            w13_s1 = _deinterleave_dim1(get_t(f"{lp}.mlp.experts.w13_weight_scale").view(torch.uint8))  # U8 [E, 2I, H/16]
            w13_s2 = (get_t(f"{lp}.mlp.experts.w13_weight_amax").float() / get_t(f"{lp}.mlp.experts.w13_weight_outer_scale_denominator").float()).contiguous()
            wr.add(f"{op}.mlp.w13.q4", FMT_NVFP4, list(w13_q4.shape), w13_q4.cpu().numpy().tobytes())
            wr.add(f"{op}.mlp.w13.s1", FMT_NVFP4, list(w13_s1.shape), w13_s1.cpu().numpy().tobytes())
            wr.add(f"{op}.mlp.w13.s2", FMT_FP32, [n_exp], w13_s2.cpu().numpy().tobytes())

            w2_q4 = get_t(f"{lp}.mlp.experts.w2_weight").contiguous()  # U8 [E, H, I/2]
            w2_s1 = get_t(f"{lp}.mlp.experts.w2_weight_scale").view(torch.uint8).contiguous()  # U8 [E, H, I/16]
            w2_s2 = (get_t(f"{lp}.mlp.experts.w2_weight_amax").float() / get_t(f"{lp}.mlp.experts.w2_weight_outer_scale_denominator").float()).contiguous()
            wr.add(f"{op}.mlp.w2.q4", FMT_NVFP4, list(w2_q4.shape), w2_q4.cpu().numpy().tobytes())
            wr.add(f"{op}.mlp.w2.s1", FMT_NVFP4, list(w2_s1.shape), w2_s1.cpu().numpy().tobytes())
            wr.add(f"{op}.mlp.w2.s2", FMT_FP32, [n_exp], w2_s2.cpu().numpy().tobytes())
            counts["nvfp4_pass"] += 2
        elif has_t(f"{lp}.mlp.experts.w13_weight_scale"):
            w13_raw = get_t(f"{lp}.mlp.experts.w13_weight")
            w13_sc_raw = get_t(f"{lp}.mlp.experts.w13_weight_scale")
            if w13_raw.element_size() != 1 or w13_sc_raw.element_size() != 1:
                raise ValueError(
                    f"Layer {li}: expected 1-byte MXFP8 weights & UE8M0 scales, got "
                    f"{w13_raw.dtype} / {w13_sc_raw.dtype}"
                )
            expert_formats.append("mxfp8")
            w13_fp8 = _deinterleave_dim1(w13_raw.view(torch.uint8))  # U8 [E, 2I, H]
            w13_sc = _deinterleave_dim1(w13_sc_raw.view(torch.uint8))  # U8 [E, 2I, H/32]
            wr.add(f"{op}.mlp.w13.mx8", FMT_MXFP8_U8, list(w13_fp8.shape), w13_fp8.cpu().numpy().tobytes())
            wr.add(f"{op}.mlp.w13.mx8_sc", FMT_MXFP8_U8, list(w13_sc.shape), w13_sc.cpu().numpy().tobytes())

            w2_raw = get_t(f"{lp}.mlp.experts.w2_weight")
            w2_sc_raw = get_t(f"{lp}.mlp.experts.w2_weight_scale")
            if w2_raw.element_size() != 1 or w2_sc_raw.element_size() != 1:
                raise ValueError(
                    f"Layer {li}: expected 1-byte MXFP8 w2 & UE8M0 scales, got "
                    f"{w2_raw.dtype} / {w2_sc_raw.dtype}"
                )
            w2_fp8 = w2_raw.view(torch.uint8).contiguous()  # U8 [E, H, I]
            w2_sc = w2_sc_raw.view(torch.uint8).contiguous()  # U8 [E, H, I/32]
            wr.add(f"{op}.mlp.w2.mx8", FMT_MXFP8_U8, list(w2_fp8.shape), w2_fp8.cpu().numpy().tobytes())
            wr.add(f"{op}.mlp.w2.mx8_sc", FMT_MXFP8_U8, list(w2_sc.shape), w2_sc.cpu().numpy().tobytes())
            counts["mxfp8_pass"] += 2
        else:
            raise ValueError(
                f"Layer {li}: unsupported expert quantization (expected NVFP4 weight_amax or MXFP8 weight_scale)"
            )

        if (li + 1) % 6 == 0 or li == 0:
            print(f"[PACK_INKLING2] Packed layer {li + 1}/{n_layers} ({expert_formats[-1]}, {layer_types[-1]}) in {time.perf_counter() - t0:.1f}s", flush=True)

    model_name = name or ckpt_dir.name or "Inkling-2-Mini"
    meta = {
        "arch": "inkling2_loop",
        "optc_version": 1,
        "schema_version": 2,
        "arch_family": "inkling2_loop",
        "tokenizer_type": "qwen4_bpe",
        "chat_template": "inkling2",
        "n_layers": n_layers,
        "hidden_size": H,
        "vocab_size": V,
        "unpadded_vocab_size": V_unpad,
        "dense_fmt": "fp8_e4m3",
        "counts": counts,
        "inkling2": {
            "n_layers": n_layers,
            "hidden_size": H,
            "vocab_size": V,
            "unpadded_vocab_size": V_unpad,
            "num_attention_heads": n_q,
            "num_key_value_heads": n_kv,
            "head_dim": D,
            "d_rel": d_rel,
            "rel_extent": rel_extent,
            "sliding_window_size": swa_win,
            "sconv_kernel_size": int(tc.get("sconv_kernel_size", 4)),
            "n_layers_per_attn_res_block": n_blk_layers,
            "n_routed_experts": n_exp,
            "num_experts_per_tok": top_k,
            "moe_intermediate_size": moe_I,
            "mlp_gate_softcap": float(tc.get("mlp_gate_softcap", 4.0)),
            "mlp_up_softcap": float(tc.get("mlp_up_softcap", 25.0)),
            "route_scale": float(tc.get("route_scale", 8.0)),
            "final_logit_softcapping": float(tc.get("final_logit_softcapping", 30.0)),
            "qk_l2_clip_threshold": float(tc.get("qk_l2_clip_threshold", 22.627416997969522)),
            "rel_l2_clip_threshold": float(tc.get("rel_l2_clip_threshold", 8.0)),
            "log_scaling_n_floor": float(tc.get("log_scaling_n_floor", 8192.0)),
            "log_scaling_alpha": float(tc.get("log_scaling_alpha", 0.1)),
            "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-6)),
            "loop_core_start": loop_start,
            "loop_core_end": loop_end,
            "loop_num_passes": loop_passes,
            "loop_gate_rank": loop_rank,
            "layer_types": layer_types,
            "expert_formats": expert_formats,
            "eos_token_ids": [int(cfg.get("eos_token_id", 200006)), 200010, 199999],
        },
        "model_shape": {
            "name": model_name,
            "arch_family": "inkling2_loop",
            "tokenizer_type": "qwen4_bpe",
            "chat_template": "inkling2",
            "n_layers": n_layers,
            "hidden_size": H,
            "vocab_size": V,
            "n_experts": n_exp,
            "moe_intermediate": moe_I,
            "qsa_q_heads": n_q,
            "qsa_kv_heads": n_kv,
            "qsa_head_dim": D,
            "swa_window": swa_win,
            "layer_types": ["global_nope" if t == "FULL" else "swa" for t in layer_types],
            "layer_top_k": [top_k] * n_layers,
            "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-6)),
            "final_logit_softcapping": float(tc.get("final_logit_softcapping", 30.0)),
            "eos_token_ids": [int(cfg.get("eos_token_id", 200006)), 200010, 199999],
        },
    }
    wr.write(out_path, meta)
    sz_gib = out_path.stat().st_size / (1024**3)
    print(f"[PACK_INKLING2] DONE in {time.perf_counter() - t0:.1f}s -> {out_path} ({sz_gib:.2f} GiB) | {counts}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack Inkling-2-Mini (inkling2_loop) checkpoint to JANEv001 .jane")
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--name", default="Inkling-2-Mini-Uncensored")
    args = ap.parse_args()
    pack_inkling2_checkpoint(args.ckpt_dir, args.out, device_str=args.device, name=args.name)


if __name__ == "__main__":
    main()
