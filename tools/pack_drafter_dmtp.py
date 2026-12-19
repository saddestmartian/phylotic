"""Option C DMTP + MTP-T1 Unified Binary Packer (`arch="optc_dmtp_v1"` in `OPTCv001` `.optc` container).

Packs BOTH:
  1) Native MTP-T1 safetensors (`Qwen4-35B-A3B-v3-mtp-t1-unfrozen-big.safetensors`, OR any HF checkpoint
     containing `mtp.*` tensors):
       - Front-end: `pre_fc_norm_embedding` (`1+w` FP32 [2048]), FLAT `pre_fc_norm_hidden` (`1+w` FP32 [8192]),
         `fc_embedding` [2048, 2048], `fc_hidden` [2048, 2048]
       - 1-Layer QSA + 4-head Indexer + MoE (256 routed experts -> `NVFP4_UE4M3_G16`, shared expert -> dense,
         dynamic HC -> `INT8_ROW`, final `hyper_connection_mixer` -> `INT8_ROW`)
       - Auto-detects routed expert source layout: fused BF16 `gate_up_proj`/`down_proj`, per-expert BF16,
         per-expert FP8-E4M3 block-128 (`weight` + `weight_scale_inv`), OR ModelOpt NVFP4 passthrough!
  2) DMTP 5-Layer `B=8` Hyper-Connection Block Diffusion (`Qwen4-35B-A3B-v3-dmtp-big/model.safetensors`):
       - `fc` [2048, 10240], `hidden_norm` (`1+w` FP32 [2048]), `hc_mixer` (`1+w` FP32 + `INT8_ROW`)
       - 5 layers (`L0..3` SWA-2048, `L4` full context; `D=256`, `rotary_dim=64`, `is_causal=false`):
         * `attn_hc` & `mlp_hc` (`1+w` FP32 + `INT8_ROW` + BF16 `w_inj`)
         * `attention_conv` & `mlp_conv` (`base_kernel` BF16 [4, 2048], `kernel_projection` [512, 2048])
         * Fused `qkvg` [9216, 2048] = `[Q(4096); OutputGate(4096); K(512); V(512)]` (zero-copy `kv` tail slice!)
         * `q_norm` & `k_norm` (`1+w` FP32 [256]), `o_proj` [2048, 4096]
         * Fused `gate_up` [1024, 2048] = `[Gate(512); Up(512)]`, `down_proj` [2048, 512]
       - `mtp_prefix_conditioner`: PLAIN `norm.weight` (FP32 `w`, NOT `1+w`!), `down_proj` BF16 [256, 2048],
         `proj` BF16 [2048, 256]
       - `candidate_selector`: `hidden_projection` BF16 [256, 2048], `predecessor_codebook` BF16 [V, 256],
         `successor_codebook` BF16 [V, 256]
  3) Optional 32K `H64-INT6` `draft_head` sliced from target `lm_head` (HF safetensors OR target `.optc` `INT6-g32`)
     via `draft_vocab_32k.bin` (or `.json`/`.npy`/`.pt`, or contiguous frequency prefix fallback).

Usage:
  # Pack real MTP-T1 + DMTP + 32K draft_head:
  python tools/pack_drafter_dmtp.py \\
      --mtp-path /path/to/mtp-t1.safetensors \\
      --dmtp-dir /path/to/dmtp-checkpoint \\
      --target-lm-head /path/to/qwen4-35b-a3b-mdd.jane \\
      --vocab-bin /path/to/draft_vocab_32k.bin \\
      --out /path/to/drafter_dmtp_v1.jane

  # CPU self-test (synthetic tiny MTP+DMTP container roundtrip check):
  python tools/pack_drafter_dmtp.py --self-test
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

try:
    import torch
    _no_grad = torch.no_grad
except ImportError:
    torch = None
    def _no_grad():
        return lambda fn: fn

_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

import pack_optc as po

VALID_MAGICS = getattr(po, "VALID_MAGICS", (b"OPTCv001", b"JANEv001"))
EXIT_SKIP_NO_TORCH = getattr(po, "EXIT_SKIP_NO_TORCH", 77)


# ============================================================================
# Helpers: Safetensors Source Abstraction + Target `.optc` LM-Head Slicer
# ============================================================================
class SafetensorsSource:
    """Lazy reader over either a single `.safetensors` file or a sharded directory."""

    def __init__(self, path: Path):
        from safetensors import safe_open

        self.root = path
        self._safe_open = safe_open
        self.weight_map: dict[str, Path] = {}
        self._handles: dict[Path, Any] = {}

        if path.is_file():
            with safe_open(str(path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    self.weight_map[k] = path
        elif path.is_dir():
            idx = path / "model.safetensors.index.json"
            if idx.exists():
                wm = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
                for k, fn in wm.items():
                    self.weight_map[k] = path / fn
            for sf in sorted(path.glob("*.safetensors")):
                if sf not in set(self.weight_map.values()):
                    with safe_open(str(sf), framework="pt", device="cpu") as f:
                        for k in f.keys():
                            if k not in self.weight_map:
                                self.weight_map[k] = sf
        else:
            raise FileNotFoundError(f"Safetensors path does not exist: {path}")

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def keys(self) -> list[str]:
        return list(self.weight_map.keys())

    def get(self, key: str) -> torch.Tensor:
        p = self.weight_map[key]
        if p not in self._handles:
            self._handles[p] = self._safe_open(str(p), framework="pt", device="cpu")
        return self._handles[p].get_tensor(key)

    def close(self) -> None:
        self._handles.clear()


def _to_bf16_bytes(t: torch.Tensor) -> bytes:
    tb = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return tb.view(torch.uint16).numpy().tobytes()


def _to_fp32_bytes(t: torch.Tensor) -> bytes:
    tf = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return tf.numpy().astype("<f4").tobytes()


def _to_i32_bytes(t: torch.Tensor) -> bytes:
    ti = t.detach().to(device="cpu", dtype=torch.int32).contiguous()
    return ti.numpy().astype("<i4").tobytes()


def _dequant_fp8_block128(w_fp8: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """Dequantizes FP8-E4M3 [Out, In] with block-128 FP32 `weight_scale_inv` [Out//128, In//128]."""
    Out, In = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    wf = w_fp8.float()
    sc = scale_inv.float()
    br = Out // int(sc.shape[0])
    bc = In // int(sc.shape[1])
    sc_full = sc.repeat_interleave(br, dim=0).repeat_interleave(bc, dim=1)
    return (wf * sc_full[:Out, :In]).contiguous()


def load_vocab_ids_any(vocab_path: Path, expected_size: int | None = None) -> torch.Tensor:
    """Loads strictly ascending int32 draft_vocab_ids from .bin, .npy, .pt, or .json."""
    suf = vocab_path.suffix.lower()
    if suf == ".bin":
        arr = np.fromfile(str(vocab_path), dtype=np.int32)
        vids = torch.from_numpy(arr.copy())
    elif suf == ".npy":
        arr = np.load(str(vocab_path)).astype(np.int32).reshape(-1)
        vids = torch.from_numpy(arr.copy())
    elif suf == ".json":
        obj = json.loads(vocab_path.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            obj = obj.get("draft_vocab_ids", obj.get("ids", obj.get("vocab_ids")))
        vids = torch.tensor([int(x) for x in obj], dtype=torch.int32)
    else:
        obj = torch.load(str(vocab_path), map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            for key in ("draft_vocab_ids", "vocab_ids", "ids"):
                if key in obj:
                    obj = obj[key]
                    break
        vids = torch.as_tensor(obj, dtype=torch.int32).reshape(-1)
    if expected_size is not None and vids.numel() != expected_size:
        raise ValueError(f"Expected {expected_size} vocab IDs in {vocab_path}, got {vids.numel()}")
    if vids.numel() > 1 and not bool((vids[1:] > vids[:-1]).all().item()):
        raise ValueError(f"draft_vocab_ids in {vocab_path} must be strictly ascending")
    return vids.contiguous()


def read_optc_container(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Reads an `OPTCv001` or `JANEv001` header, metadata JSON, and tensor directory (CPU verification helper)."""
    with path.open("rb") as f:
        hdr_fmt = "<8sIIQQQQQ"
        hdr_sz = struct.calcsize(hdr_fmt)
        magic, ver, tcount, dir_off, data_off, meta_off, meta_bytes, total_bytes = struct.unpack(
            hdr_fmt, f.read(hdr_sz)
        )
        if magic not in VALID_MAGICS or ver != 1:
            raise ValueError(f"Invalid container header in {path}: magic={magic!r}, ver={ver}")
        f.seek(meta_off)
        meta = json.loads(f.read(meta_bytes).decode("utf-8"))
        f.seek(dir_off)
        ent_fmt = "<128sBBH4IQQQ"
        ent_sz = struct.calcsize(ent_fmt)
        entries: dict[str, dict[str, Any]] = {}
        for _ in range(tcount):
            raw_name, fmt, ndim, _res, s0, s1, s2, s3, off, nb, chk = struct.unpack(ent_fmt, f.read(ent_sz))
            name = raw_name.split(b"\x00", 1)[0].decode("utf-8")
            entries[name] = {
                "format": fmt,
                "shape": [s0, s1, s2, s3][:ndim],
                "offset": off,
                "nbytes": nb,
                "fnv1a_64": chk,
            }
    return meta, entries


def slice_lm_head_rows(target_path: Path, vocab_ids: torch.Tensor) -> torch.Tensor:
    """Extracts FP32 rows `vocab_ids` from a target `lm_head` (supports `.optc`/`.jane` INT6-g32 OR safetensors)."""
    vids_np = vocab_ids.cpu().numpy().astype(np.int64)
    is_container = False
    if target_path.is_file():
        if target_path.suffix.lower() in (".optc", ".jane"):
            is_container = True
        else:
            with target_path.open("rb") as f_peek:
                is_container = f_peek.read(8) in VALID_MAGICS
    if is_container:
        _, entries = read_optc_container(target_path)
        if "lm_head.qlo" in entries and "lm_head.qhi" in entries and "lm_head.sc" in entries:
            e_lo = entries["lm_head.qlo"]
            e_hi = entries["lm_head.qhi"]
            e_sc = entries["lm_head.sc"]
            V, H_div8 = int(e_lo["shape"][0]), int(e_lo["shape"][1])
            H = H_div8 * 8
            ng = H // 32
            with target_path.open("rb") as f:
                f.seek(e_lo["offset"])
                qlo = np.frombuffer(f.read(e_lo["nbytes"]), dtype=np.uint32).reshape(V, H_div8)[vids_np]
                f.seek(e_hi["offset"])
                qhi = np.frombuffer(f.read(e_hi["nbytes"]), dtype=np.uint16).reshape(V, H_div8)[vids_np]
                f.seek(e_sc["offset"])
                sc = np.frombuffer(f.read(e_sc["nbytes"]), dtype=np.float16).reshape(V, ng)[vids_np].astype(np.float32)
            V_sub = len(vids_np)
            qlo_i = qlo.astype(np.int64)
            qhi_i = qhi.astype(np.int64)
            cols = []
            for i in range(8):
                qi = ((qlo_i >> (i * 4)) & 0xF) | (((qhi_i >> (i * 2)) & 0x3) << 4)
                cols.append((qi - 31).astype(np.float32))
            w_int = np.stack(cols, axis=-1).reshape(V_sub, ng, 32)
            w_f32 = (w_int * sc[:, :, None]).reshape(V_sub, H)
            return torch.from_numpy(np.ascontiguousarray(w_f32))
        raise ValueError(f"Target .optc {target_path} missing lm_head.qlo/qhi/sc")

    src = SafetensorsSource(target_path)
    try:
        key = None
        for cand in ("lm_head.weight", "model.language_model.embed_tokens.weight", "model.embed_tokens.weight"):
            if src.has(cand):
                key = cand
                break
        if key is None:
            raise KeyError(f"Could not find lm_head.weight in {target_path}")
        w_full = src.get(key)
        return w_full.index_select(0, vocab_ids.long()).float().contiguous()
    finally:
        src.close()


# ============================================================================
# Core Packer: MTP-T1 + DMTP 5-Layer + 32K H64-INT6 Draft Head -> OPTCv001
# ============================================================================
@_no_grad()
def pack_dmtp_to_optc(
    mtp_path: Path,
    dmtp_path: Path,
    out_path: Path,
    *,
    target_lm_head_path: Path | None = None,
    vocab_bin_path: Path | None = None,
    draft_vocab_size: int = 32768,
    dense_fmt: str = "mxf4_1t",
    hc_fmt: str = "int8",
    head_fmt: str = "h64_int6",
    conv_proj_fmt: str = "mxf4_1t",
    mtp_top_k: int = 8,
    block_size: int | None = None,
    target_layer_ids: list[int] | None = None,
    device_str: str = "cpu",
) -> dict[str, Any]:
    """Packs MTP-T1 + DMTP 5L + optional 32K draft_head into ONE canonical `OPTCv001` container."""
    assert dense_fmt in ("mxf4_1t", "nvfp4", "h64_int6", "h64_int8", "bf16"), f"Unsupported dense_fmt: {dense_fmt}"
    assert hc_fmt in ("int8", "bf16", "nvfp4"), f"Unsupported hc_fmt: {hc_fmt}"
    assert head_fmt in ("h64_int6", "bf16"), f"Unsupported head_fmt: {head_fmt}"
    assert conv_proj_fmt in ("mxf4_1t", "nvfp4", "h64_int6", "bf16"), f"Unsupported conv_proj_fmt: {conv_proj_fmt}"

    t0 = time.time()
    dev = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")

    mtp_src = SafetensorsSource(mtp_path)
    dmtp_src = SafetensorsSource(dmtp_path)
    try:
        # Auto-detect MTP key prefix (`mtp.` vs bare ``)
        if mtp_src.has("mtp.fc_embedding.weight"):
            mp = "mtp."
        elif mtp_src.has("fc_embedding.weight"):
            mp = ""
        else:
            raise KeyError(f"Cannot locate fc_embedding.weight in MTP source {mtp_path}")

        # Auto-detect DMTP config.json if directory contains one
        dmtp_cfg_json: dict[str, Any] = {}
        dmtp_dir = dmtp_path if dmtp_path.is_dir() else dmtp_path.parent
        cfg_file = dmtp_dir / "config.json"
        if cfg_file.exists():
            dmtp_cfg_json = json.loads(cfg_file.read_text(encoding="utf-8"))
        dc = dmtp_cfg_json.get("dflash_config", {})

        # Infer exact dimensions from tensors
        H = int(mtp_src.get(f"{mp}pre_fc_norm_embedding.weight").numel())
        hc_count = int(mtp_src.get(f"{mp}pre_fc_norm_hidden.weight").numel()) // H
        assert hc_count == 4, f"Expected 4 HC streams, got {hc_count}"
        hc_lowrank = int(mtp_src.get(f"{mp}layers.0.attn_hyper_connection.input_mix_weight_down.weight").shape[0])

        # MTP QSA & MoE dims
        mtp_q_norm = mtp_src.get(f"{mp}layers.0.self_attn.q_norm.weight")
        mtp_d_qsa = int(mtp_q_norm.numel())
        mtp_q_raw = mtp_src.get(f"{mp}layers.0.self_attn.q_proj.weight")
        mtp_q_heads = int(mtp_q_raw.shape[0]) // (2 * mtp_d_qsa)
        mtp_kv_heads = int(mtp_src.get(f"{mp}layers.0.self_attn.k_proj.weight").shape[0]) // mtp_d_qsa
        has_mtp_idx = mtp_src.has(f"{mp}layers.0.self_attn.indexer.index_qk_proj.weight")
        mtp_idx_d = int(mtp_src.get(f"{mp}layers.0.self_attn.indexer.q_layernorm.weight").numel()) if has_mtp_idx else 128
        mtp_idx_h = (
            (int(mtp_src.get(f"{mp}layers.0.self_attn.indexer.index_qk_proj.weight").shape[0]) // mtp_idx_d) - 1
            if has_mtp_idx
            else 0
        )

        mtp_router = mtp_src.get(f"{mp}layers.0.mlp.gate.weight")
        mtp_n_experts = int(mtp_router.shape[0])
        mtp_shared_inter = int(mtp_src.get(f"{mp}layers.0.mlp.shared_expert.gate_proj.weight").shape[0])

        # DMTP dims
        dmtp_fc = dmtp_src.get("fc.weight")
        n_taps = int(dmtp_fc.shape[1]) // H
        n_dmtp_layers = 0
        while dmtp_src.has(f"layers.{n_dmtp_layers}.self_attn.q_proj.weight"):
            n_dmtp_layers += 1
        assert n_dmtp_layers > 0, f"No DMTP layers found in {dmtp_path}"

        dmtp_d_head = int(dmtp_src.get("layers.0.self_attn.q_norm.weight").numel())
        dmtp_q_heads = int(dmtp_src.get("layers.0.self_attn.q_proj.weight").shape[0]) // dmtp_d_head
        dmtp_kv_heads = int(dmtp_src.get("layers.0.self_attn.k_proj.weight").shape[0]) // dmtp_d_head
        dmtp_inter = int(dmtp_src.get("layers.0.mlp.gate_proj.weight").shape[0])
        dmtp_cond_rank = int(dmtp_src.get("mtp_prefix_conditioner.down_proj.weight").shape[0])
        dmtp_sel_rank = int(dmtp_src.get("candidate_selector.hidden_projection.weight").shape[0])
        vocab_size = int(dmtp_src.get("candidate_selector.predecessor_codebook").shape[0])
        dmtp_conv_proj_out = int(dmtp_src.get("layers.0.attention_conv.kernel_projection.weight").shape[0])
        conv_kernel_size = int(dc.get("conv_kernel_size", 2))
        conv_groups = dmtp_conv_proj_out // (2 * conv_kernel_size)
        conv_group_size = H // conv_groups

        # Stream large payloads to disk if full-size (> 32 experts) to keep peak RAM low
        wr = po.OptcContainerWriter(stream_dir=out_path.parent if mtp_n_experts >= 64 else None)
        byte_stats = {
            "mtp_experts_nvfp4": 0,
            "mtp_dense": 0,
            "mtp_hc": 0,
            "dmtp_dense": 0,
            "dmtp_hc": 0,
            "dmtp_codebooks": 0,
            "draft_head": 0,
            "aux_other": 0,
        }

        def add_raw(name: str, fmt: int, shape: list[int], raw: bytes, bucket: str) -> None:
            wr.add(name, fmt, shape, raw)
            byte_stats[bucket] += len(raw)

        def add_bf16(name: str, t: torch.Tensor, bucket: str) -> None:
            add_raw(name, po.FMT_BF16, list(t.shape), _to_bf16_bytes(t), bucket)

        def add_fp32(name: str, t: torch.Tensor, bucket: str) -> None:
            add_raw(name, po.FMT_FP32, list(t.shape), _to_fp32_bytes(t), bucket)

        def add_dense(name: str, w: torch.Tensor, fmt_choice: str, bucket: str) -> None:
            N_out, K_in = int(w.shape[0]), int(w.shape[1])
            if fmt_choice in ("mxf4_1t", "nvfp4") and (K_in % 16 == 0):
                q4, s1, s2 = po.pack_nvfp4_tensor(w.to(dev))
                add_raw(f"{name}.q4", po.FMT_NVFP4, [N_out, K_in // 16], q4, bucket)
                add_raw(f"{name}.s1", po.FMT_NVFP4, [N_out, K_in // 16], s1, bucket)
                add_raw(f"{name}.s2", po.FMT_FP32, [1], s2, bucket)
            elif fmt_choice == "h64_int8" and (K_in % 64 == 0):
                q8, sc = po.pack_h64_int8_tensor(w.to(dev), group_size=64, apply_h64=True)
                add_raw(f"{name}.q8", po.FMT_H64_INT8, [N_out, K_in], q8, bucket)
                add_raw(f"{name}.sc", po.FMT_H64_INT8, [N_out, K_in // 64], sc, bucket)
            elif fmt_choice == "h64_int6" and (K_in % 64 == 0):
                qlo, qhi, sc = po.pack_split_int6_tensor(w.to(dev), group_size=64, apply_h64=True)
                add_raw(f"{name}.qlo", po.FMT_H64_INT6, [N_out, K_in // 8], qlo, bucket)
                add_raw(f"{name}.qhi", po.FMT_H64_INT6, [N_out, K_in // 8], qhi, bucket)
                add_raw(f"{name}.sc", po.FMT_H64_INT6, [N_out, K_in // 64], sc, bucket)
            else:
                add_bf16(f"{name}.weight", w, bucket)

        def add_hc_block(
            src: SafetensorsSource, src_pfx: str, dst_pfx: str, has_inj: bool, bucket: str
        ) -> None:
            gamma = po._ensure_4_h_gamma(src.get(f"{src_pfx}.hc_norm.weight"), add_one=True)
            add_fp32(f"{dst_pfx}.gamma", gamma, bucket)
            for mat_src, mat_dst in (("input_mix_weight_down.weight", "w_down"), ("input_mix_weight_up.weight", "w_up")):
                w = src.get(f"{src_pfx}.{mat_src}")
                if hc_fmt == "nvfp4" and has_inj and (int(w.shape[1]) % 16 == 0):
                    Out, In = int(w.shape[0]), int(w.shape[1])
                    q4, s1, s2 = po.pack_hc_nvfp4_tensor(w.to(dev))
                    add_raw(f"{dst_pfx}.{mat_dst}.q4", po.FMT_NVFP4, [Out, In // 16], q4, bucket)
                    add_raw(f"{dst_pfx}.{mat_dst}.s1", po.FMT_NVFP4, [Out, In // 16], s1, bucket)
                    add_raw(f"{dst_pfx}.{mat_dst}.s2", po.FMT_FP32, [1], s2, bucket)
                elif hc_fmt in ("int8", "nvfp4"):
                    q8, sc = po.pack_int8_row_tensor(w.to(dev))
                    add_raw(f"{dst_pfx}.{mat_dst}.q8", po.FMT_INT8_ROW, list(w.shape), q8, bucket)
                    add_raw(f"{dst_pfx}.{mat_dst}.sc", po.FMT_FP32, [int(w.shape[0])], sc, bucket)
                else:
                    add_bf16(f"{dst_pfx}.{mat_dst}", w, bucket)
            if has_inj:
                add_bf16(f"{dst_pfx}.w_inj", src.get(f"{src_pfx}.block_inject_weight.weight"), bucket)

        # ====================================================================
        # PART 1: MTP-T1 (Front-end + 1-Layer QSA + 256-Expert NVFP4 MoE + Mixer)
        # ====================================================================
        # Front-end norms: BOTH `pre_fc_norm_embedding` [H] AND FLAT `pre_fc_norm_hidden` [4*H] are 1+w!
        add_fp32("mtp.pre_fc_norm_embedding.weight", mtp_src.get(f"{mp}pre_fc_norm_embedding.weight").float() + 1.0, "aux_other")
        add_fp32("mtp.pre_fc_norm_hidden.weight", mtp_src.get(f"{mp}pre_fc_norm_hidden.weight").float().reshape(-1) + 1.0, "aux_other")
        add_dense("mtp.fc_embedding", mtp_src.get(f"{mp}fc_embedding.weight"), dense_fmt, "mtp_dense")
        add_dense("mtp.fc_hidden", mtp_src.get(f"{mp}fc_hidden.weight"), dense_fmt, "mtp_dense")

        # Layer 0 HC + Final HC Mixer
        add_hc_block(mtp_src, f"{mp}layers.0.attn_hyper_connection", "mtp.attn_hc", True, "mtp_hc")
        add_hc_block(mtp_src, f"{mp}layers.0.mlp_hyper_connection", "mtp.mlp_hc", True, "mtp_hc")
        add_hc_block(mtp_src, f"{mp}hyper_connection_mixer", "mtp.final_hc", False, "mtp_hc")

        # Layer 0 QSA Attention (deinterleave q_proj -> [Q; Gate], concat [K; V], 1+w q/k/indexer norms)
        add_dense("mtp.qsa.q_gate", po._deinterleave_q_gate(mtp_q_raw, head_dim=mtp_d_qsa), dense_fmt, "mtp_dense")
        mtp_kv = torch.cat(
            [mtp_src.get(f"{mp}layers.0.self_attn.k_proj.weight"), mtp_src.get(f"{mp}layers.0.self_attn.v_proj.weight")],
            dim=0,
        ).contiguous()
        add_dense("mtp.qsa.kv", mtp_kv, dense_fmt, "mtp_dense")
        add_dense("mtp.qsa.o_proj", mtp_src.get(f"{mp}layers.0.self_attn.o_proj.weight"), dense_fmt, "mtp_dense")
        add_fp32("mtp.qsa.q_norm", mtp_q_norm.float() + 1.0, "aux_other")
        add_fp32("mtp.qsa.k_norm", mtp_src.get(f"{mp}layers.0.self_attn.k_norm.weight").float() + 1.0, "aux_other")
        if has_mtp_idx:
            add_bf16("mtp.qsa.indexer.index_qk_proj.weight", mtp_src.get(f"{mp}layers.0.self_attn.indexer.index_qk_proj.weight"), "aux_other")
            add_fp32("mtp.qsa.indexer.q_layernorm.weight", mtp_src.get(f"{mp}layers.0.self_attn.indexer.q_layernorm.weight").float() + 1.0, "aux_other")
            add_fp32("mtp.qsa.indexer.k_layernorm.weight", mtp_src.get(f"{mp}layers.0.self_attn.indexer.k_layernorm.weight").float() + 1.0, "aux_other")

        # Layer 0 MoE (Router + 256 Routed Experts NVFP4 + Shared Expert)
        add_bf16("mtp.mlp.gate.weight", mtp_router, "aux_other")
        exp_pfx = f"{mp}layers.0.mlp.experts"
        if mtp_src.has(f"{exp_pfx}.0.gate_proj.weight_scale"):
            # ModelOpt NVFP4 passthrough
            for proj, dst_name in (("gate_proj", "w_gate"), ("up_proj", "w_up"), ("down_proj", "w_down")):
                ws_u8 = [mtp_src.get(f"{exp_pfx}.{e}.{proj}.weight") for e in range(mtp_n_experts)]
                s1_f8 = [mtp_src.get(f"{exp_pfx}.{e}.{proj}.weight_scale") for e in range(mtp_n_experts)]
                s2_f32 = [mtp_src.get(f"{exp_pfx}.{e}.{proj}.weight_scale_2") for e in range(mtp_n_experts)]
                q4, s1, s2, sh = po.pack_modelopt_nvfp4_passthrough(ws_u8, s1_f8, s2_f32)
                add_raw(f"mtp.mlp.experts.{dst_name}.q4", po.FMT_NVFP4, sh, q4, "mtp_experts_nvfp4")
                add_raw(f"mtp.mlp.experts.{dst_name}.s1", po.FMT_NVFP4, sh, s1, "mtp_experts_nvfp4")
                add_raw(f"mtp.mlp.experts.{dst_name}.s2", po.FMT_FP32, [sh[0]], s2, "mtp_experts_nvfp4")
            mtp_moe_inter = int(mtp_src.get(f"{exp_pfx}.0.gate_proj.weight").shape[0])
        elif mtp_src.has(f"{exp_pfx}.gate_up_proj"):
            # Fused BF16 [E, 2*I, H] + [E, H, I] (standard Qwen4 unfrozen MTP checkpoint!)
            gu = mtp_src.get(f"{exp_pfx}.gate_up_proj")
            dn = mtp_src.get(f"{exp_pfx}.down_proj")
            half_i = int(gu.shape[1]) // 2
            mtp_moe_inter = half_i
            for dst_name, tensor in (("w_gate", gu[:, :half_i, :].contiguous()), ("w_up", gu[:, half_i:, :].contiguous()), ("w_down", dn)):
                q4, s1, s2 = po.pack_nvfp4_tensor(tensor.to(dev))
                sh = [int(tensor.shape[0]), int(tensor.shape[1]), int(tensor.shape[2]) // 16]
                add_raw(f"mtp.mlp.experts.{dst_name}.q4", po.FMT_NVFP4, sh, q4, "mtp_experts_nvfp4")
                add_raw(f"mtp.mlp.experts.{dst_name}.s1", po.FMT_NVFP4, sh, s1, "mtp_experts_nvfp4")
                add_raw(f"mtp.mlp.experts.{dst_name}.s2", po.FMT_FP32, [sh[0]], s2, "mtp_experts_nvfp4")
        elif mtp_src.has(f"{exp_pfx}.0.gate_proj.weight_scale_inv"):
            # Per-expert FP8-E4M3 block-128 (`model-fp8-mtp-ple.safetensors`)
            for proj, dst_name in (("gate_proj", "w_gate"), ("up_proj", "w_up"), ("down_proj", "w_down")):
                stacked = torch.stack(
                    [
                        _dequant_fp8_block128(
                            mtp_src.get(f"{exp_pfx}.{e}.{proj}.weight"),
                            mtp_src.get(f"{exp_pfx}.{e}.{proj}.weight_scale_inv"),
                        )
                        for e in range(mtp_n_experts)
                    ],
                    dim=0,
                )
                q4, s1, s2 = po.pack_nvfp4_tensor(stacked.to(dev))
                sh = [int(stacked.shape[0]), int(stacked.shape[1]), int(stacked.shape[2]) // 16]
                add_raw(f"mtp.mlp.experts.{dst_name}.q4", po.FMT_NVFP4, sh, q4, "mtp_experts_nvfp4")
                add_raw(f"mtp.mlp.experts.{dst_name}.s1", po.FMT_NVFP4, sh, s1, "mtp_experts_nvfp4")
                add_raw(f"mtp.mlp.experts.{dst_name}.s2", po.FMT_FP32, [sh[0]], s2, "mtp_experts_nvfp4")
            mtp_moe_inter = int(mtp_src.get(f"{exp_pfx}.0.gate_proj.weight").shape[0])
        else:
            # Per-expert BF16
            for proj, dst_name in (("gate_proj", "w_gate"), ("up_proj", "w_up"), ("down_proj", "w_down")):
                stacked = torch.stack([mtp_src.get(f"{exp_pfx}.{e}.{proj}.weight") for e in range(mtp_n_experts)], dim=0)
                q4, s1, s2 = po.pack_nvfp4_tensor(stacked.to(dev))
                sh = [int(stacked.shape[0]), int(stacked.shape[1]), int(stacked.shape[2]) // 16]
                add_raw(f"mtp.mlp.experts.{dst_name}.q4", po.FMT_NVFP4, sh, q4, "mtp_experts_nvfp4")
                add_raw(f"mtp.mlp.experts.{dst_name}.s1", po.FMT_NVFP4, sh, s1, "mtp_experts_nvfp4")
                add_raw(f"mtp.mlp.experts.{dst_name}.s2", po.FMT_FP32, [sh[0]], s2, "mtp_experts_nvfp4")
            mtp_moe_inter = int(mtp_src.get(f"{exp_pfx}.0.gate_proj.weight").shape[0])

        sh_gu = torch.cat(
            [
                mtp_src.get(f"{mp}layers.0.mlp.shared_expert.gate_proj.weight"),
                mtp_src.get(f"{mp}layers.0.mlp.shared_expert.up_proj.weight"),
            ],
            dim=0,
        ).contiguous()
        add_dense("mtp.mlp.shared_gate_up", sh_gu, dense_fmt, "mtp_dense")
        add_dense("mtp.mlp.shared_down", mtp_src.get(f"{mp}layers.0.mlp.shared_expert.down_proj.weight"), dense_fmt, "mtp_dense")
        if mtp_src.has(f"{mp}layers.0.mlp.shared_expert_gate.weight"):
            add_bf16("mtp.mlp.shared_expert_gate.weight", mtp_src.get(f"{mp}layers.0.mlp.shared_expert_gate.weight").reshape(-1), "aux_other")

        # ====================================================================
        # PART 2: DMTP 5-Layer B=8 Block Diffusion + Conditioner + Selector
        # ====================================================================
        add_dense("dmtp.fc", dmtp_fc, dense_fmt, "dmtp_dense")
        # hidden_norm is ZERO-CENTERED (`1+w`)!
        add_fp32("dmtp.hidden_norm.weight", dmtp_src.get("hidden_norm.weight").float() + 1.0, "aux_other")
        add_hc_block(dmtp_src, "hc_mixer", "dmtp.hc_mixer", False, "dmtp_hc")

        for l in range(n_dmtp_layers):
            sp = f"layers.{l}"
            dp = f"dmtp.layers.{l}"
            add_hc_block(dmtp_src, f"{sp}.attn_hc", f"{dp}.attn_hc", True, "dmtp_hc")
            add_hc_block(dmtp_src, f"{sp}.mlp_hc", f"{dp}.mlp_hc", True, "dmtp_hc")

            for conv_name in ("attention_conv", "mlp_conv"):
                bk = dmtp_src.get(f"{sp}.{conv_name}.base_kernel").reshape(2 * conv_kernel_size, H).contiguous()
                add_bf16(f"{dp}.{conv_name}.base_kernel", bk, "aux_other")
                kp = dmtp_src.get(f"{sp}.{conv_name}.kernel_projection.weight")
                add_dense(f"{dp}.{conv_name}.kernel_projection", kp, conv_proj_fmt, "dmtp_dense")

            # Fused qkvg = [Q(4096); OutputGate(4096); K(512); V(512)]
            w_q = dmtp_src.get(f"{sp}.self_attn.q_proj.weight")
            w_og = dmtp_src.get(f"{sp}.self_attn.output_gate_proj.weight")
            w_k = dmtp_src.get(f"{sp}.self_attn.k_proj.weight")
            w_v = dmtp_src.get(f"{sp}.self_attn.v_proj.weight")
            w_qkvg = torch.cat([w_q, w_og, w_k, w_v], dim=0).contiguous()
            add_dense(f"{dp}.self_attn.qkvg", w_qkvg, dense_fmt, "dmtp_dense")
            add_fp32(f"{dp}.self_attn.q_norm", dmtp_src.get(f"{sp}.self_attn.q_norm.weight").float() + 1.0, "aux_other")
            add_fp32(f"{dp}.self_attn.k_norm", dmtp_src.get(f"{sp}.self_attn.k_norm.weight").float() + 1.0, "aux_other")
            add_dense(f"{dp}.self_attn.o_proj", dmtp_src.get(f"{sp}.self_attn.o_proj.weight"), dense_fmt, "dmtp_dense")

            w_gu = torch.cat(
                [dmtp_src.get(f"{sp}.mlp.gate_proj.weight"), dmtp_src.get(f"{sp}.mlp.up_proj.weight")],
                dim=0,
            ).contiguous()
            add_dense(f"{dp}.mlp.gate_up", w_gu, dense_fmt, "dmtp_dense")
            add_dense(f"{dp}.mlp.down_proj", dmtp_src.get(f"{sp}.mlp.down_proj.weight"), dense_fmt, "dmtp_dense")

        # mtp_prefix_conditioner: CRITICAL — PLAIN `norm.weight` (NO +1.0!), matches dmtp_weights.cpp:292!
        add_fp32("dmtp.conditioner.norm.weight", dmtp_src.get("mtp_prefix_conditioner.norm.weight").float(), "aux_other")
        add_bf16("dmtp.conditioner.down_proj.weight", dmtp_src.get("mtp_prefix_conditioner.down_proj.weight"), "aux_other")
        add_bf16("dmtp.conditioner.proj.weight", dmtp_src.get("mtp_prefix_conditioner.proj.weight"), "aux_other")

        # candidate_selector: hidden_projection [256, H] + predecessor/successor codebooks [V, 256] BF16
        add_bf16("dmtp.selector.hidden_projection.weight", dmtp_src.get("candidate_selector.hidden_projection.weight"), "aux_other")
        add_bf16("dmtp.selector.predecessor_codebook", dmtp_src.get("candidate_selector.predecessor_codebook"), "dmtp_codebooks")
        add_bf16("dmtp.selector.successor_codebook", dmtp_src.get("candidate_selector.successor_codebook"), "dmtp_codebooks")

        # ====================================================================
        # PART 3: Optional 32K H64-INT6 Draft Head sliced from target `lm_head`
        # ====================================================================
        has_draft_head = False
        actual_draft_vocab = 0
        if target_lm_head_path is not None:
            if vocab_bin_path is not None:
                vids = load_vocab_ids_any(vocab_bin_path)
            else:
                vids = torch.arange(min(draft_vocab_size, vocab_size), dtype=torch.int32)
            actual_draft_vocab = int(vids.numel())
            add_raw("dmtp.draft_vocab_ids", po.FMT_FP32, [actual_draft_vocab], _to_i32_bytes(vids), "aux_other")
            w_sub = slice_lm_head_rows(target_lm_head_path, vids)
            assert w_sub.shape == (actual_draft_vocab, H), f"Sliced draft_head shape mismatch: {w_sub.shape}"
            if head_fmt == "h64_int6" and (H % 64 == 0):
                qlo, qhi, sc = po.pack_split_int6_tensor(w_sub.to(dev), group_size=64, apply_h64=True)
                add_raw("dmtp.draft_head.qlo", po.FMT_H64_INT6, [actual_draft_vocab, H // 8], qlo, "draft_head")
                add_raw("dmtp.draft_head.qhi", po.FMT_H64_INT6, [actual_draft_vocab, H // 8], qhi, "draft_head")
                add_raw("dmtp.draft_head.sc", po.FMT_H64_INT6, [actual_draft_vocab, H // 64], sc, "draft_head")
            else:
                add_bf16("dmtp.draft_head.weight", w_sub, "draft_head")
            has_draft_head = True

        # Assemble canonical metadata JSON
        resolved_block_size = (
            int(block_size) if (block_size is not None and int(block_size) > 0) else int(dc.get("block_size", 8))
        )
        if resolved_block_size < 3:
            raise ValueError(f"DMTP block_size must be >= 3, got {resolved_block_size}")
        default_scored_slots = list(range(1, resolved_block_size - 1))
        if block_size is not None and int(block_size) > 0:
            scored_slots = default_scored_slots
        else:
            scored_slots = [int(x) for x in dc.get("scored_query_slots", default_scored_slots)]
        resolved_target_layer_ids = [
            int(x)
            for x in (
                target_layer_ids
                if target_layer_ids is not None
                else dc.get("target_layer_ids", [0, 10, 20, 30, 39][:n_taps])
            )
        ]
        if len(resolved_target_layer_ids) != n_taps:
            raise ValueError(
                f"target_layer_ids length ({len(resolved_target_layer_ids)}) != n_taps ({n_taps}): "
                f"{resolved_target_layer_ids}"
            )
        full_attn_layers = [int(x) for x in dc.get("full_attention_layer_ids", [n_dmtp_layers - 1])]
        metadata: dict[str, Any] = {
            "arch": "optc_dmtp_v1",
            "container_tag": "DMTP",
            "optc_version": 1,
            "hidden_size": H,
            "vocab_size": vocab_size,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "rms_norm_eps": float(dmtp_cfg_json.get("rms_norm_eps", 1e-6)),
            "rope_theta": float(dmtp_cfg_json.get("rope_theta", 10_000_000.0)),
            "dense_fmt": dense_fmt,
            "hc_fmt": hc_fmt,
            "head_fmt": head_fmt,
            "conv_proj_fmt": conv_proj_fmt,
            "has_draft_head": has_draft_head,
            "draft_vocab_size": actual_draft_vocab,
            # Flat top-level convenience keys for lightweight C++ JSON parser
            "mtp_n_experts": mtp_n_experts,
            "mtp_top_k": int(mtp_top_k),
            "mtp_moe_intermediate": mtp_moe_inter,
            "mtp_shared_intermediate": mtp_shared_inter,
            "mtp_qsa_q_heads": mtp_q_heads,
            "mtp_qsa_kv_heads": mtp_kv_heads,
            "mtp_qsa_head_dim": mtp_d_qsa,
            "mtp_idx_n_heads": mtp_idx_h,
            "mtp_idx_head_dim": mtp_idx_d,
            "mtp_idx_compress_ratio": 4,
            "mtp_idx_budget": 2048,
            "mtp_rope_rot_dim": 64,
            "dmtp_num_layers": n_dmtp_layers,
            "dmtp_n_taps": n_taps,
            "dmtp_block_size": resolved_block_size,
            "block_size": resolved_block_size,
            "dmtp_known_prefix_tokens": int(dc.get("known_prefix_tokens", 2)),
            "dmtp_scored_slots": len(scored_slots),
            "dmtp_mask_token_id": int(dc.get("mask_token_id", 248280)),
            "dmtp_num_q_heads": dmtp_q_heads,
            "dmtp_num_kv_heads": dmtp_kv_heads,
            "dmtp_head_dim": dmtp_d_head,
            "dmtp_rotary_dim": int(round(dmtp_d_head * float(dc.get("rotary_percent", 0.25)))),
            "dmtp_intermediate_size": dmtp_inter,
            "dmtp_swa_window": int(dc.get("swa_window_size", 2048)),
            "dmtp_conv_kernel_size": conv_kernel_size,
            "dmtp_conv_group_size": conv_group_size,
            "dmtp_clip_attn_output": float(dc.get("clip_attn_output") or 0.0),
            "dmtp_clip_mlp_output": float(dc.get("clip_mlp_output", 1000.0)),
            "dmtp_conditioner_rank": dmtp_cond_rank,
            "dmtp_conditioner_norm_zero_centered": False,
            "dmtp_selector_rank": dmtp_sel_rank,
            "dmtp_selector_top_k": int(dc.get("selector_top_k", 16)),
            # Structured nested views for documentation & Python tooling
            "target_layer_ids": resolved_target_layer_ids,
            "scored_query_slots": scored_slots,
            "full_attention_layer_ids": full_attn_layers,
            "feature_source": str(dc.get("feature_source", "post_next_hc_mix")),
            "is_causal": False,
            "conv_type": str(dc.get("conv_type", "dflash2")),
        }

        wr.write(out_path, metadata)
        elapsed = time.time() - t0
        tot_mb = sum(byte_stats.values()) / (1024.0 * 1024.0)
        print(
            f"[PACK_DMTP] Packed optc_dmtp_v1 (B={resolved_block_size}, scored={len(scored_slots)}, "
            f"taps={resolved_target_layer_ids}) in {elapsed:.2f}s -> {out_path} ({tot_mb:.1f} MiB payload) | "
            f"mtp_exp={byte_stats['mtp_experts_nvfp4']/1048576:.1f}M "
            f"mtp_dense+hc={(byte_stats['mtp_dense']+byte_stats['mtp_hc'])/1048576:.1f}M "
            f"dmtp_dense+hc={(byte_stats['dmtp_dense']+byte_stats['dmtp_hc'])/1048576:.1f}M "
            f"cb={byte_stats['dmtp_codebooks']/1048576:.1f}M "
            f"head={byte_stats['draft_head']/1048576:.1f}M",
            flush=True,
        )
        return {"metadata": metadata, "byte_stats": byte_stats, "elapsed_sec": elapsed}
    finally:
        mtp_src.close()
        dmtp_src.close()


# ============================================================================
# CPU Self-Test (Zero GPU Required!)
# ============================================================================
def run_magic_container_cpu_self_test() -> None:
    """Pure-CPU check that read_optc_container accepts BOTH OPTCv001 and JANEv001 magics."""
    with tempfile.TemporaryDirectory() as td:
        for mgc in VALID_MAGICS:
            p = Path(td) / f"dmtp_{mgc.decode('ascii')}.jane"
            wr = po.OptcContainerWriter()
            wr.add("dmtp.test", po.FMT_FP32, [4], np.zeros(4, dtype=np.float32).tobytes())
            wr.write(p, {"arch": "optc_dmtp_v1", "optc_version": 1}, magic=mgc)
            meta, entries = read_optc_container(p)
            assert meta["arch"] == "optc_dmtp_v1" and "dmtp.test" in entries
        p_bad = Path(td) / "bad.jane"
        p_bad.write_bytes(struct.pack("<8sIIQQQQQ", b"BADMAGIC", 1, 0, 256, 256, 256, 2, 258))
        rejected = False
        try:
            read_optc_container(p_bad)
        except ValueError:
            rejected = True
        assert rejected, "Invalid magic not rejected by read_optc_container"
    print("[PASS] pack_drafter_dmtp.py dual-magic (OPTCv001 + JANEv001) reader check OK", flush=True)


@_no_grad()
def run_self_test(require_torch: bool = False) -> None:
    """Creates a tiny synthetic MTP-T1 + DMTP + target lm_head on CPU, packs to OPTCv001, and checks roundtrip."""
    run_magic_container_cpu_self_test()
    if torch is None:
        if require_torch:
            print("[FAIL] --require-torch specified, but PyTorch (`torch`) is not installed", file=sys.stderr, flush=True)
            sys.exit(1)
        print(f"[SKIP] torch not installed; skipped torch-only DMTP packer self-test (exit {EXIT_SKIP_NO_TORCH})", flush=True)
        sys.exit(EXIT_SKIP_NO_TORCH)
    from safetensors.torch import save_file

    t0 = time.time()
    torch.manual_seed(2026)

    H = 256
    R = 64
    V = 512
    V_draft = 128
    E = 8
    I_moe = 64
    I_sh = 64
    Hq = 4
    Hkv = 2
    D_head = 64
    D_idx = 64
    H_idx = 4
    L_dmtp = 5
    N_taps = 5
    I_dmtp = 64
    R_cond = 64
    R_sel = 64
    G_conv = H // 16  # 16

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        mtp_file = td_p / "synth_mtp.safetensors"
        dmtp_dir = td_p / "synth_dmtp"
        dmtp_dir.mkdir(parents=True, exist_ok=True)
        lm_file = td_p / "synth_target_lm_head.safetensors"
        vocab_file = td_p / "draft_vocab.bin"
        out_file = td_p / "synth_dmtp_v1.optc"

        # 1) Build synthetic MTP-T1 safetensors
        mtp_sd: dict[str, torch.Tensor] = {
            "mtp.pre_fc_norm_embedding.weight": torch.full((H,), 0.1, dtype=torch.bfloat16),
            "mtp.pre_fc_norm_hidden.weight": torch.full((4 * H,), 0.2, dtype=torch.bfloat16),
            "mtp.fc_embedding.weight": (torch.randn(H, H) * 0.04).bfloat16(),
            "mtp.fc_hidden.weight": (torch.randn(H, H) * 0.04).bfloat16(),
            "mtp.hyper_connection_mixer.hc_norm.weight": torch.zeros(4 * H, dtype=torch.bfloat16),
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight": (torch.randn(R, 4 * H) * 0.03).bfloat16(),
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight": (torch.randn(4 * H, R) * 0.03).bfloat16(),
            "mtp.layers.0.attn_hyper_connection.hc_norm.weight": torch.zeros(4 * H, dtype=torch.bfloat16),
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": (torch.randn(R, 4 * H) * 0.03).bfloat16(),
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": (torch.randn(4 * H, R) * 0.03).bfloat16(),
            "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": (torch.randn(4, 4 * H) * 0.02).bfloat16(),
            "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": torch.zeros(4 * H, dtype=torch.bfloat16),
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": (torch.randn(R, 4 * H) * 0.03).bfloat16(),
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": (torch.randn(4 * H, R) * 0.03).bfloat16(),
            "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": (torch.randn(4, 4 * H) * 0.02).bfloat16(),
            "mtp.layers.0.self_attn.q_proj.weight": (torch.randn(2 * Hq * D_head, H) * 0.04).bfloat16(),
            "mtp.layers.0.self_attn.k_proj.weight": (torch.randn(Hkv * D_head, H) * 0.04).bfloat16(),
            "mtp.layers.0.self_attn.v_proj.weight": (torch.randn(Hkv * D_head, H) * 0.04).bfloat16(),
            "mtp.layers.0.self_attn.o_proj.weight": (torch.randn(H, Hq * D_head) * 0.04).bfloat16(),
            "mtp.layers.0.self_attn.q_norm.weight": torch.full((D_head,), 0.05, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.k_norm.weight": torch.full((D_head,), -0.05, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": (torch.randn((H_idx + 1) * D_idx, H) * 0.04).bfloat16(),
            "mtp.layers.0.self_attn.indexer.q_layernorm.weight": torch.zeros(D_idx, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.indexer.k_layernorm.weight": torch.zeros(D_idx, dtype=torch.bfloat16),
            "mtp.layers.0.mlp.gate.weight": (torch.randn(E, H) * 0.05).bfloat16(),
            "mtp.layers.0.mlp.experts.gate_up_proj": (torch.randn(E, 2 * I_moe, H) * 0.04).bfloat16(),
            "mtp.layers.0.mlp.experts.down_proj": (torch.randn(E, H, I_moe) * 0.04).bfloat16(),
            "mtp.layers.0.mlp.shared_expert.gate_proj.weight": (torch.randn(I_sh, H) * 0.04).bfloat16(),
            "mtp.layers.0.mlp.shared_expert.up_proj.weight": (torch.randn(I_sh, H) * 0.04).bfloat16(),
            "mtp.layers.0.mlp.shared_expert.down_proj.weight": (torch.randn(H, I_sh) * 0.04).bfloat16(),
            "mtp.layers.0.mlp.shared_expert_gate.weight": (torch.randn(1, H) * 0.04).bfloat16(),
        }
        save_file(mtp_sd, str(mtp_file))

        # 2) Build synthetic DMTP 5L safetensors + config.json
        dmtp_sd: dict[str, torch.Tensor] = {
            "fc.weight": (torch.randn(H, N_taps * H) * 0.03).bfloat16(),
            "hidden_norm.weight": torch.full((H,), 0.25, dtype=torch.bfloat16),
            "hc_mixer.hc_norm.weight": torch.zeros(4 * H, dtype=torch.bfloat16),
            "hc_mixer.input_mix_weight_down.weight": (torch.randn(R, 4 * H) * 0.03).bfloat16(),
            "hc_mixer.input_mix_weight_up.weight": (torch.randn(4 * H, R) * 0.03).bfloat16(),
            "mtp_prefix_conditioner.norm.weight": torch.full((H,), 0.75, dtype=torch.bfloat16),  # PLAIN w!
            "mtp_prefix_conditioner.down_proj.weight": (torch.randn(R_cond, H) * 0.04).bfloat16(),
            "mtp_prefix_conditioner.proj.weight": (torch.randn(H, R_cond) * 0.04).bfloat16(),
            "candidate_selector.hidden_projection.weight": (torch.randn(R_sel, H) * 0.04).bfloat16(),
            "candidate_selector.predecessor_codebook": (torch.randn(V, R_sel) * 0.05).bfloat16(),
            "candidate_selector.successor_codebook": (torch.randn(V, R_sel) * 0.05).bfloat16(),
        }
        for l in range(L_dmtp):
            p = f"layers.{l}"
            for hc in ("attn_hc", "mlp_hc"):
                dmtp_sd[f"{p}.{hc}.hc_norm.weight"] = torch.zeros(4 * H, dtype=torch.bfloat16)
                dmtp_sd[f"{p}.{hc}.input_mix_weight_down.weight"] = (torch.randn(R, 4 * H) * 0.03).bfloat16()
                dmtp_sd[f"{p}.{hc}.input_mix_weight_up.weight"] = (torch.randn(4 * H, R) * 0.03).bfloat16()
                dmtp_sd[f"{p}.{hc}.block_inject_weight.weight"] = (torch.randn(4, 4 * H) * 0.02).bfloat16()
            for cv in ("attention_conv", "mlp_conv"):
                dmtp_sd[f"{p}.{cv}.base_kernel"] = (torch.randn(2, 2, H) * 0.1).bfloat16()
                dmtp_sd[f"{p}.{cv}.kernel_projection.weight"] = (torch.randn(4 * G_conv, H) * 0.04).bfloat16()
            dmtp_sd[f"{p}.self_attn.q_proj.weight"] = (torch.randn(Hq * D_head, H) * 0.04).bfloat16()
            dmtp_sd[f"{p}.self_attn.output_gate_proj.weight"] = (torch.randn(Hq * D_head, H) * 0.04).bfloat16()
            dmtp_sd[f"{p}.self_attn.k_proj.weight"] = (torch.randn(Hkv * D_head, H) * 0.04).bfloat16()
            dmtp_sd[f"{p}.self_attn.v_proj.weight"] = (torch.randn(Hkv * D_head, H) * 0.04).bfloat16()
            dmtp_sd[f"{p}.self_attn.q_norm.weight"] = torch.full((D_head,), 0.1, dtype=torch.bfloat16)
            dmtp_sd[f"{p}.self_attn.k_norm.weight"] = torch.full((D_head,), 0.1, dtype=torch.bfloat16)
            dmtp_sd[f"{p}.self_attn.o_proj.weight"] = (torch.randn(H, Hq * D_head) * 0.04).bfloat16()
            dmtp_sd[f"{p}.mlp.gate_proj.weight"] = (torch.randn(I_dmtp, H) * 0.04).bfloat16()
            dmtp_sd[f"{p}.mlp.up_proj.weight"] = (torch.randn(I_dmtp, H) * 0.04).bfloat16()
            dmtp_sd[f"{p}.mlp.down_proj.weight"] = (torch.randn(H, I_dmtp) * 0.04).bfloat16()
        save_file(dmtp_sd, str(dmtp_dir / "model.safetensors"))
        (dmtp_dir / "config.json").write_text(
            json.dumps(
                {
                    "hidden_size": H,
                    "num_hidden_layers": L_dmtp,
                    "intermediate_size": I_dmtp,
                    "num_attention_heads": Hq,
                    "num_key_value_heads": Hkv,
                    "head_dim": D_head,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 1e7,
                    "dflash_config": {
                        "block_size": 8,
                        "known_prefix_tokens": 2,
                        "scored_query_slots": [1, 2, 3, 4, 5, 6],
                        "mask_token_id": 248280,
                        "target_layer_ids": [0, 10, 20, 30, 39],
                        "feature_source": "post_next_hc_mix",
                        "conv_type": "dflash2",
                        "conv_kernel_size": 2,
                        "conv_group_size": 16,
                        "clip_mlp_output": 1000.0,
                        "rotary_percent": 0.25,
                        "swa_window_size": 2048,
                        "full_attention_layer_ids": [4],
                        "selector_rank": R_sel,
                        "selector_top_k": 16,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # 3) Build synthetic target lm_head + draft_vocab.bin
        save_file({"lm_head.weight": (torch.randn(V, H) * 0.05).bfloat16()}, str(lm_file))
        vids_np = np.arange(0, V_draft * 2, 2, dtype=np.int32)
        vids_np.tofile(str(vocab_file))

        # 4) Pack & verify roundtrip!
        pack_dmtp_to_optc(
            mtp_file,
            dmtp_dir,
            out_file,
            target_lm_head_path=lm_file,
            vocab_bin_path=vocab_file,
            dense_fmt="mxf4_1t",
            hc_fmt="int8",
            head_fmt="h64_int6",
            device_str="cpu",
        )

        meta, entries = read_optc_container(out_file)
        assert meta["arch"] == "optc_dmtp_v1", f"Bad arch: {meta['arch']}"
        assert meta["hidden_size"] == H
        assert meta["vocab_size"] == V
        assert meta["dmtp_num_layers"] == L_dmtp
        assert meta["dmtp_block_size"] == 8
        assert meta["block_size"] == 8
        assert meta["dmtp_known_prefix_tokens"] == 2
        assert meta["dmtp_scored_slots"] == 6
        assert meta["scored_query_slots"] == [1, 2, 3, 4, 5, 6]
        assert meta["target_layer_ids"] == [0, 10, 20, 30, 39]
        assert meta["dmtp_conditioner_norm_zero_centered"] is False
        assert meta["dmtp_clip_mlp_output"] == 1000.0
        assert meta["has_draft_head"] is True
        assert meta["draft_vocab_size"] == V_draft

        # Verify norm folding conventions directly on binary payload!
        with out_file.open("rb") as f:
            def _read_f32(name: str) -> np.ndarray:
                e = entries[name]
                assert e["offset"] % po.ALIGN == 0
                f.seek(e["offset"])
                raw = f.read(e["nbytes"])
                if e["fnv1a_64"] != 0:
                    assert po.fnv1a_64(raw) == e["fnv1a_64"], f"Checksum mismatch on {name}"
                return np.frombuffer(raw, dtype=np.float32)

            # Zero-centered (1+w) norms:
            assert np.allclose(_read_f32("mtp.pre_fc_norm_embedding.weight"), 1.1, atol=1e-2)
            assert np.allclose(_read_f32("mtp.pre_fc_norm_hidden.weight"), 1.2, atol=1e-2)
            assert np.allclose(_read_f32("dmtp.hidden_norm.weight"), 1.25, atol=1e-2)
            assert np.allclose(_read_f32("dmtp.layers.0.self_attn.q_norm"), 1.1, atol=1e-2)
            # PLAIN (NOT 1+w!) conditioner norm:
            cond_w = _read_f32("dmtp.conditioner.norm.weight")
            assert np.allclose(cond_w, 0.75, atol=1e-2), f"Conditioner norm must be PLAIN w=0.75, got {cond_w[0]}"

        # Verify key shapes
        assert entries["mtp.mlp.experts.w_gate.q4"]["shape"] == [E, I_moe, H // 16]
        assert entries["mtp.mlp.experts.w_down.q4"]["shape"] == [E, H, I_moe // 16]
        assert entries["dmtp.layers.0.self_attn.qkvg.q4"]["shape"] == [2 * Hq * D_head + 2 * Hkv * D_head, H // 16]
        assert entries["dmtp.layers.4.mlp.gate_up.q4"]["shape"] == [2 * I_dmtp, H // 16]
        assert entries["dmtp.selector.predecessor_codebook"]["shape"] == [V, R_sel]
        assert entries["dmtp.draft_head.qlo"]["shape"] == [V_draft, H // 8]
        assert entries["dmtp.draft_vocab_ids"]["shape"] == [V_draft]

        # 5) Verify B=16 override (`--block-size 16`) emits scored_query_slots=[1..14] & target_layer_ids=[0,10,20,30,39]
        out_file_b16 = td_p / "synth_dmtp_b16_v1.optc"
        pack_dmtp_to_optc(
            mtp_file,
            dmtp_dir,
            out_file_b16,
            target_lm_head_path=lm_file,
            vocab_bin_path=vocab_file,
            dense_fmt="mxf4_1t",
            hc_fmt="int8",
            head_fmt="h64_int6",
            block_size=16,
            device_str="cpu",
        )
        meta16, entries16 = read_optc_container(out_file_b16)
        assert meta16["dmtp_block_size"] == 16
        assert meta16["block_size"] == 16
        assert meta16["dmtp_scored_slots"] == 14
        assert meta16["scored_query_slots"] == list(range(1, 15))
        assert meta16["target_layer_ids"] == [0, 10, 20, 30, 39]
        assert len(entries16) == len(entries)

        # 6) Verify config.json with block_size=16 and NO scored_query_slots defaults to [1..14]
        cfg_obj = json.loads((dmtp_dir / "config.json").read_text(encoding="utf-8"))
        cfg_obj["dflash_config"]["block_size"] = 16
        cfg_obj["dflash_config"].pop("scored_query_slots", None)
        (dmtp_dir / "config.json").write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")
        out_file_b16_cfg = td_p / "synth_dmtp_b16_cfg.optc"
        pack_dmtp_to_optc(mtp_file, dmtp_dir, out_file_b16_cfg, device_str="cpu")
        meta16_cfg, _ = read_optc_container(out_file_b16_cfg)
        assert meta16_cfg["dmtp_block_size"] == 16
        assert meta16_cfg["scored_query_slots"] == list(range(1, 15))
        assert meta16_cfg["dmtp_scored_slots"] == 14

        print(
            f"[PASS] pack_drafter_dmtp.py --self-test OK in {time.time() - t0:.2f}s | "
            f"{len(entries)} tensors verified (B=8 & B=16, 1+w vs plain norm, NVFP4 MoE, INT8 HC, H64-INT6 draft_head, OPTCv001)",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack MTP-T1 + DMTP 5L into canonical OPTCv001 (`optc_dmtp_v1`) container")
    ap.add_argument("--self-test", action="store_true", help="Run CPU synthetic roundtrip verification and exit")
    ap.add_argument("--require-torch", action="store_true", help="Fail (exit 1) instead of skipping (exit 77) in --self-test when torch is missing")
    ap.add_argument("--mtp-path", type=str, default="", help="Path to MTP-T1 .safetensors file or HF checkpoint dir")
    ap.add_argument("--dmtp-dir", type=str, default="", help="Path to DMTP dir (with model.safetensors + config.json) or .safetensors file")
    ap.add_argument("--out", type=str, default="", help="Output .optc path")
    ap.add_argument("--target-lm-head", type=str, default="", help="Optional target .optc or HF checkpoint dir to slice 32K draft_head")
    ap.add_argument("--vocab-bin", type=str, default="", help="Optional draft_vocab_32k.bin/.json/.npy/.pt")
    ap.add_argument("--draft-vocab-size", type=int, default=32768, help="Fallback draft vocab size if --vocab-bin omitted")
    ap.add_argument("--dense-fmt", type=str, default="mxf4_1t", choices=["mxf4_1t", "nvfp4", "h64_int6", "h64_int8", "bf16"])
    ap.add_argument("--hc-fmt", type=str, default="int8", choices=["int8", "bf16", "nvfp4"])
    ap.add_argument("--head-fmt", type=str, default="h64_int6", choices=["h64_int6", "bf16"])
    ap.add_argument("--conv-proj-fmt", type=str, default="mxf4_1t", choices=["mxf4_1t", "nvfp4", "h64_int6", "bf16"])
    ap.add_argument("--mtp-top-k", type=int, default=8, help="MTP MoE router top-k (Qwen4 native = 8)")
    ap.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="Optional DMTP block_size override (e.g. 16 for B=16/K=15; emits scored_query_slots=1..block_size-2)",
    )
    ap.add_argument(
        "--target-layer-ids",
        type=str,
        default="",
        help="Optional comma-separated target tap layer IDs override (default: config.json or 0,10,20,30,39)",
    )
    ap.add_argument("--device", type=str, default="cpu", help="Quantization device (cpu or cuda)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(require_torch=args.require_torch)
        return

    if torch is None:
        raise RuntimeError("pack_drafter_dmtp.py requires PyTorch (`torch`) for packing checkpoints")

    if not args.mtp_path or not args.dmtp_dir or not args.out:
        ap.error("--mtp-path, --dmtp-dir, and --out are required unless --self-test is passed")

    target_layers_override = (
        [int(x.strip()) for x in args.target_layer_ids.split(",") if x.strip()]
        if args.target_layer_ids.strip()
        else None
    )

    pack_dmtp_to_optc(
        Path(args.mtp_path),
        Path(args.dmtp_dir),
        Path(args.out),
        target_lm_head_path=Path(args.target_lm_head) if args.target_lm_head else None,
        vocab_bin_path=Path(args.vocab_bin) if args.vocab_bin else None,
        draft_vocab_size=args.draft_vocab_size,
        dense_fmt=args.dense_fmt,
        hc_fmt=args.hc_fmt,
        head_fmt=args.head_fmt,
        conv_proj_fmt=args.conv_proj_fmt,
        mtp_top_k=args.mtp_top_k,
        block_size=args.block_size,
        target_layer_ids=target_layers_override,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
