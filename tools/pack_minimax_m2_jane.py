#!/usr/bin/env python3
"""Phylotic Runner #7 — MiniMax-M2 (`MiniMaxM2ForCausalLM`, e.g. MiniMax-M2.7 228.7B-A10B) Packer.

Packs MiniMax-M2 checkpoints into `<out>.jane` (v2 backbone) + companion `<out>.opme` (`OPMEv001` 4 KiB-aligned
per-expert slabs for M5 Tiered-MoE):
  - Zero-re-quant EXL3 `mcg` (`0xCBAC1FED`) passthrough (`NeuroSenko/MiniMax-M2.7-exl3@2.0bpw` -> `55.14 GiB`
    fits 100% 2-Tier Zero-SSD on RTX 5090 32 GB VRAM + 48 GB DDR5 RAM with `K8v8` KV cache!)
      * `.jane` dense attention (`q/k/v/o_proj`) & `lm_head` stored as `FMT_EXL3_MCG = 14`
      * `.opme` routed experts stored as `OPMEv001 v2` (`quant_kind = 2`, `EXL3_MCG`)
  - Zero-re-quant EXL3 `mul1` (`0x83DCD12D`) passthrough (`FMT_EXL3_MUL1 = 10`, `quant_kind = 1`)
  - BF16 / FP8 streaming quantization (`--expert-format mxfp4`, `FMT_FP8_E4M3 = 9` dense + `OPMEv001 v1` `MXFP4_G32`)

CRITICAL `e_score_correction_bias` restoration:
  Official `MiniMaxAI/MiniMax-M2.7` has non-zero per-layer `e_score_correction_bias` (`F32[256]`, 62 KiB total).
  Some community EXL3 exports (including `NeuroSenko/MiniMax-M2.7-exl3@2.0bpw`) drop these 62 tiny buffers.
  Pass `--bias-from-hf MiniMaxAI/MiniMax-M2.7` (or `--bias-ckpt-dir <path>`) to fetch ONLY those 62 x 1 KiB
  buffers via HTTP Range requests (~2 seconds, zero 214 GiB download!) and embed them losslessly in `.jane`!
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import re
import socket
import struct
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import pack_optc as po
import pack_mxfp4_jane as pmx

OPME_MAGIC = b"OPMEv001"
OPME_SUB_ALIGN = 256
OPME_SLAB_ALIGN = 4096
SLAB_QUANT_MXFP4 = 0
SLAB_QUANT_EXL3_MUL1 = 1
SLAB_QUANT_EXL3_MCG = 2
SUPPORTED_EXL3_BITS_X2 = {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}


def align_up(v: int, a: int) -> int:
    return (v + (a - 1)) & ~(a - 1)


def compute_opme_layout(
    hidden_dim: int,
    inter_dim: int,
    quant_kind: int,
    exl3_bits_x2: int = 0,
    act_kind: int = 0,
) -> dict[str, int]:
    """Exact Python mirror of `optc::tiered_moe::ExpertSlotLayout::compute`."""
    cur = 0
    out: dict[str, int] = {"quant_kind": quant_kind, "exl3_bits_x2": exl3_bits_x2}
    if quant_kind == SLAB_QUANT_MXFP4:
        assert hidden_dim % 32 == 0 and inter_dim % 32 == 0
        if act_kind == 0:
            out["gate_q4_off"] = cur
            out["gate_q4_bytes"] = inter_dim * (hidden_dim // 2)
            cur = align_up(cur + out["gate_q4_bytes"], OPME_SUB_ALIGN)
            out["gate_sc_off"] = cur
            out["gate_sc_bytes"] = inter_dim * (hidden_dim // 32)
            cur = align_up(cur + out["gate_sc_bytes"], OPME_SUB_ALIGN)
        out["up_q4_off"] = cur
        out["up_q4_bytes"] = inter_dim * (hidden_dim // 2)
        cur = align_up(cur + out["up_q4_bytes"], OPME_SUB_ALIGN)
        out["up_sc_off"] = cur
        out["up_sc_bytes"] = inter_dim * (hidden_dim // 32)
        cur = align_up(cur + out["up_sc_bytes"], OPME_SUB_ALIGN)
        out["down_q4_off"] = cur
        out["down_q4_bytes"] = hidden_dim * (inter_dim // 2)
        cur = align_up(cur + out["down_q4_bytes"], OPME_SUB_ALIGN)
        out["down_sc_off"] = cur
        out["down_sc_bytes"] = hidden_dim * (inter_dim // 32)
        cur = align_up(cur + out["down_sc_bytes"], OPME_SUB_ALIGN)
    elif quant_kind in (SLAB_QUANT_EXL3_MUL1, SLAB_QUANT_EXL3_MCG):
        assert hidden_dim % 128 == 0 and inter_dim % 128 == 0
        assert exl3_bits_x2 in SUPPORTED_EXL3_BITS_X2, f"Unsupported exl3_bits_x2={exl3_bits_x2}"
        h_f16 = hidden_dim * 2
        i_f16 = inter_dim * 2
        t_hi = (hidden_dim // 16) * (inter_dim // 16) * (8 * exl3_bits_x2) * 2
        t_ih = (inter_dim // 16) * (hidden_dim // 16) * (8 * exl3_bits_x2) * 2
        if act_kind == 0:
            out["gate_trellis_off"] = cur
            out["gate_trellis_bytes"] = t_hi
            cur = align_up(cur + t_hi, OPME_SUB_ALIGN)
            out["gate_suh_off"] = cur
            cur = align_up(cur + h_f16, OPME_SUB_ALIGN)
            out["gate_svh_off"] = cur
            cur = align_up(cur + i_f16, OPME_SUB_ALIGN)
        out["up_trellis_off"] = cur
        out["up_trellis_bytes"] = t_hi
        cur = align_up(cur + t_hi, OPME_SUB_ALIGN)
        out["up_suh_off"] = cur
        cur = align_up(cur + h_f16, OPME_SUB_ALIGN)
        out["up_svh_off"] = cur
        cur = align_up(cur + i_f16, OPME_SUB_ALIGN)
        out["down_trellis_off"] = cur
        out["down_trellis_bytes"] = t_ih
        cur = align_up(cur + t_ih, OPME_SUB_ALIGN)
        out["down_suh_off"] = cur
        cur = align_up(cur + i_f16, OPME_SUB_ALIGN)
        out["down_svh_off"] = cur
        cur = align_up(cur + h_f16, OPME_SUB_ALIGN)
    else:
        raise ValueError(f"Unknown quant_kind={quant_kind}")
    out["slab_bytes"] = align_up(cur, OPME_SLAB_ALIGN)
    return out


def build_opme_header_page(
    num_layers: int,
    num_experts: int,
    hidden_dim: int,
    inter_dim: int,
    slab_bytes: int,
    quant_kind: int,
    exl3_bits_x2: int = 0,
    act_kind: int = 0,
) -> bytes:
    """Builds a 4096-byte `OPMEv001` v1 (MXFP4) or v2 (EXL3_MUL1 / EXL3_MCG) header page."""
    is_v2 = quant_kind != SLAB_QUANT_MXFP4
    version = 2 if is_v2 else 1
    total_slabs = num_layers * num_experts
    data_offset = 4096
    prefix = struct.pack(
        "<8sIIIIIIQQQ",
        OPME_MAGIC,
        version,
        act_kind,
        num_layers,
        num_experts,
        hidden_dim,
        inter_dim,
        slab_bytes,
        data_offset,
        total_slabs,
    )
    assert len(prefix) == 56
    hdr_crc = po.fnv1a_64(prefix)
    if is_v2:
        ext_body = struct.pack("<II", quant_kind, exl3_bits_x2)
        ext_crc = po.fnv1a_64(ext_body)
        hdr = prefix + struct.pack("<Q", hdr_crc) + ext_body + struct.pack("<Q", ext_crc) + bytes(432)
    else:
        hdr = prefix + struct.pack("<Q", hdr_crc) + bytes(448)
    assert len(hdr) == 512
    return hdr + bytes(4096 - 512)


def build_minimax_m2_metadata(
    cfg: dict[str, Any],
    *,
    name: str,
    expert_format: str,
    dense_format: str,
    lm_head_format: str,
    exl3_bits_x2: int,
    opme_filename: str,
    slab_bytes: int,
) -> dict[str, Any]:
    n_layers = int(cfg["num_hidden_layers"])
    H = int(cfg["hidden_size"])
    V = int(cfg["vocab_size"])
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    D = int(cfg.get("head_dim", 128))
    moe_I = int(cfg["intermediate_size"])
    n_exp = int(cfg["num_local_experts"])
    top_k = int(cfg["num_experts_per_tok"])
    rotary_dim = int(cfg.get("rotary_dim", 64))
    rope_theta = float(cfg.get("rope_theta", 5000000.0))
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    max_pos = int(cfg.get("max_position_embeddings", 204800))
    raw_bos = cfg.get("bos_token_id")
    bos_id = 200034 if raw_bos is None else int(raw_bos)
    raw_eos = cfg.get("eos_token_id")
    if raw_eos is None:
        eos_ids = [200020]
    elif isinstance(raw_eos, list):
        eos_ids = [int(x) for x in raw_eos if x is not None] or [200020]
    else:
        eos_ids = [int(raw_eos)]

    if str(cfg.get("hidden_act", "silu")).lower() != "silu":
        raise ValueError(f"MinimaxM2Runner requires hidden_act='silu', got {cfg.get('hidden_act')!r}")
    if cfg.get("use_qk_norm", True) is False:
        raise ValueError("MinimaxM2Runner requires use_qk_norm=True")
    if str(cfg.get("qk_norm_type", "per_layer")).lower() != "per_layer":
        raise ValueError(f"MinimaxM2Runner requires qk_norm_type='per_layer', got {cfg.get('qk_norm_type')!r}")

    qname_map = {
        "exl3_mcg": "exl3_mcg",
        "exl3_mul1": "exl3_mul1",
        "mxfp4": "mxfp4_ue8m0_g32",
        "fp8_e4m3": "fp8_e4m3",
    }

    return {
        "schema_version": 2,
        "arch": "minimax_m2",
        "arch_family": "minimax_m2",
        "name": name or "MiniMax-M2.7",
        "n_layers": n_layers,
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
        "expert_format": expert_format,
        "exl3_bits_x2": exl3_bits_x2,
        "tiered_opme_file": Path(opme_filename).name,
        "tiered_opme_bits_x2": exl3_bits_x2,
        "tiered_opme_slab_bytes": slab_bytes,
        "default_max_ctx": min(32768, max_pos),
        "model_shape": {
            "name": name or "MiniMax-M2.7",
            "arch_family": "minimax_m2",
            "tokenizer_type": "qwen4_bpe",
            "chat_template": "minimax_m2",
            "norm_type": "standard_w",
            "act_type": "swiglu",
            "n_layers": n_layers,
            "hidden_size": H,
            "vocab_size": V,
            "hc_count": 1,
            "hc_lowrank": 0,
            "n_experts": n_exp,
            "moe_intermediate": moe_I,
            "shared_intermediate": 0,
            "dense_intermediate": 0,
            "moe_routed_scale": 1.0,
            "qsa_q_heads": n_q,
            "qsa_kv_heads": n_kv,
            "qsa_head_dim": D,
            "swa_window": 0,
            "rope_rot_dim": rotary_dim,
            "rope_theta": rope_theta,
            "rms_norm_eps": eps,
            "final_logit_softcapping": 0.0,
            "bos_token_id": bos_id,
            "eos_token_ids": eos_ids,
            "layer_types": ["GQA"] * n_layers,
            "layer_ffn_types": ["MOE"] * n_layers,
            "layer_ffn_is_moe": [1] * n_layers,
            "layer_top_k": [top_k] * n_layers,
            "expert_tier": "pinned_ram_rotation",
            "expert_quant": qname_map[expert_format],
            "dense_quant": qname_map[dense_format],
            "lm_head_quant": qname_map[lm_head_format],
            "max_context_tokens": max_pos,
        },
    }


_HF_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_HF_REV_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_HF_SHARD_RE = re.compile(r"^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.safetensors$")


def _assert_public_https_url(url: str) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(f"Refusing non-HTTPS or empty-host URL: {url!r}")
    infos = socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
    if not infos:
        raise ValueError(f"Could not resolve host {parsed.hostname!r}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError(f"Refusing SSRF redirect/connection to non-public IP {ip} ({parsed.hostname})")


class _SafeHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        _assert_public_https_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _http_get_bytes(
    url: str,
    byte_range: tuple[int, int] | None = None,
    *,
    max_bytes: int = 16 * 1024 * 1024,
    timeout: int = 30,
) -> bytes:
    _assert_public_https_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": "phylotic-packer/1.0"})
    expected_len: int | None = None
    if byte_range is not None:
        s_b, e_b = byte_range
        if s_b < 0 or e_b < s_b:
            raise ValueError(f"Invalid byte_range={byte_range}")
        expected_len = e_b - s_b + 1
        if expected_len > max_bytes:
            raise ValueError(f"Range length {expected_len} exceeds cap {max_bytes}")
        req.add_header("Range", f"bytes={s_b}-{e_b}")
    opener = urllib.request.build_opener(_SafeHttpsRedirectHandler())
    with opener.open(req, timeout=timeout) as resp:
        status = int(getattr(resp, "status", resp.getcode()))
        if byte_range is not None and status != 206:
            raise RuntimeError(f"Expected HTTP 206 Partial Content for range request, got HTTP {status} ({url})")
        data = resp.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise RuntimeError(f"Response exceeded {max_bytes} B safety cap ({url})")
        if expected_len is not None and len(data) != expected_len:
            raise RuntimeError(f"Short range read: got {len(data)} B, expected {expected_len} B ({url})")
        return data


def fetch_e_score_bias_from_hf(repo_id: str, n_layers: int, n_exp: int, revision: str = "main") -> dict[int, np.ndarray]:
    """Fetches ONLY the 62 x 1 KiB `e_score_correction_bias` FP32 tensors from HF via HTTP Range (~62 KiB total!)."""
    if not _HF_REPO_RE.match(repo_id) or ".." in repo_id:
        raise ValueError(f"Invalid Hugging Face repo_id: {repo_id!r}")
    if not _HF_REV_RE.match(revision) or ".." in revision:
        raise ValueError(f"Invalid Hugging Face revision: {revision!r}")
    enc_repo = "/".join(urllib.parse.quote(p, safe="") for p in repo_id.split("/"))
    enc_rev = urllib.parse.quote(revision, safe="")
    idx_url = f"https://huggingface.co/{enc_repo}/resolve/{enc_rev}/model.safetensors.index.json"
    idx = json.loads(_http_get_bytes(idx_url, max_bytes=16 * 1024 * 1024).decode("utf-8"))
    wm: dict[str, str] = idx["weight_map"]

    shard_keys: dict[str, list[tuple[int, str]]] = {}
    for li in range(n_layers):
        k = f"model.layers.{li}.block_sparse_moe.e_score_correction_bias"
        if k not in wm:
            raise KeyError(f"HF repo {repo_id!r} index missing {k!r}")
        sname = str(wm[k])
        if not _HF_SHARD_RE.match(sname) or ".." in sname.split("/"):
            raise ValueError(f"Unsafe shard filename in HF index: {sname!r}")
        shard_keys.setdefault(sname, []).append((li, k))

    out: dict[int, np.ndarray] = {}
    for shard_name, items in shard_keys.items():
        enc_shard = "/".join(urllib.parse.quote(p, safe="") for p in shard_name.split("/"))
        shard_url = f"https://huggingface.co/{enc_repo}/resolve/{enc_rev}/{enc_shard}"
        hdr_len_b = _http_get_bytes(shard_url, (0, 7), max_bytes=64)
        hdr_len = struct.unpack("<Q", hdr_len_b)[0]
        if hdr_len == 0 or hdr_len > 64 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {shard_name}")
        hdr_raw = _http_get_bytes(shard_url, (8, 8 + hdr_len - 1), max_bytes=64 * 1024 * 1024)
        hdr = json.loads(hdr_raw.decode("utf-8"))
        data_base = 8 + hdr_len
        for li, k in items:
            info = hdr[k]
            s_off, e_off = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            if s_off < 0 or e_off <= s_off or (e_off - s_off) > 1024 * 1024:
                raise ValueError(f"Invalid data_offsets [{s_off}, {e_off}) for {k}")
            raw = _http_get_bytes(shard_url, (data_base + s_off, data_base + e_off - 1), max_bytes=1024 * 1024)
            dt = str(info["dtype"]).upper()
            if dt == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).copy()
            elif dt == "BF16":
                u32 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                arr = u32.view(np.float32).copy()
            elif dt == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            else:
                raise ValueError(f"Unsupported bias dtype {dt} for {k}")
            if arr.shape != (n_exp,):
                raise ValueError(f"{k}: expected shape ({n_exp},), got {arr.shape}")
            out[li] = arr
    return out


class _ShardLoader:
    """Memory-safe streaming safetensors loader (keeps at most 1 open file handle at a time)."""

    def __init__(self, ckpt_dir: Path) -> None:
        self.ckpt_dir = ckpt_dir
        self.weight_map: dict[str, str] = {}
        idx_path = ckpt_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            self.weight_map = dict(json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {}))
        else:
            from safetensors import safe_open
            for sp in sorted(ckpt_dir.glob("*.safetensors")):
                with safe_open(str(sp), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        self.weight_map[k] = sp.name
        self._cur_shard: str | None = None
        self._cur_handle: Any = None

    def close(self) -> None:
        if self._cur_handle is not None:
            self._cur_handle.__exit__(None, None, None)
            self._cur_handle = None
            self._cur_shard = None

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get_tensor(self, key: str) -> Any:
        from safetensors import safe_open
        shard = self.weight_map[key]
        if shard != self._cur_shard:
            self.close()
            h = safe_open(str(self.ckpt_dir / shard), framework="pt", device="cpu")
            h.__enter__()
            self._cur_handle = h
            self._cur_shard = shard
        return self._cur_handle.get_tensor(key)


def _tensor_to_f32_np(t: Any) -> np.ndarray:
    return t.detach().cpu().float().numpy()


def _tensor_to_bf16_bytes(t: Any) -> bytes:
    import torch
    return t.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()


def _tensor_to_f16_bytes(t: Any) -> bytes:
    import torch
    return t.detach().cpu().to(torch.float16).contiguous().numpy().tobytes()


def _tensor_to_u16_bytes(t: Any) -> bytes:
    import torch
    return t.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes()


def pack_minimax_m2_checkpoint(
    ckpt_dir: Path,
    out_jane: Path,
    out_opme: Path | None = None,
    *,
    expert_format: str = "auto",
    bias_from_hf: str = "",
    bias_ckpt_dir: Path | None = None,
    device_str: str = "cuda",
    name: str = "",
) -> dict[str, Any]:
    import torch

    t0 = time.perf_counter()
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    mt = str(cfg.get("model_type", "")).lower()
    archs = [str(a).lower() for a in (cfg.get("architectures") or [])]
    if mt != "minimax_m2" and not any("minimaxm2" in a for a in archs):
        raise ValueError(f"Expected MiniMaxM2ForCausalLM (model_type='minimax_m2'), got model_type={mt!r}, architectures={archs}")

    n_layers = int(cfg["num_hidden_layers"])
    H = int(cfg["hidden_size"])
    V = int(cfg["vocab_size"])
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    D = int(cfg.get("head_dim", 128))
    moe_I = int(cfg["intermediate_size"])
    n_exp = int(cfg["num_local_experts"])

    out_jane.parent.mkdir(parents=True, exist_ok=True)
    if out_opme is None:
        out_opme = out_jane.with_suffix(".opme")
    out_opme.parent.mkdir(parents=True, exist_ok=True)
    if out_opme.parent.resolve() != out_jane.parent.resolve():
        raise ValueError(
            f"--out-opme ({out_opme}) must reside in the same directory as --out ({out_jane}) "
            "because tiered_opme_file stores a bare sibling filename"
        )

    loader = _ShardLoader(ckpt_dir)
    try:
        # Detect expert naming (`w1/w3/w2` vs `gate_proj/up_proj/down_proj`) and format (`exl3_mcg`, `exl3_mul1`, `mxfp4`)
        probe_e0_w1 = "model.layers.0.block_sparse_moe.experts.0.w1"
        probe_e0_gp = "model.layers.0.block_sparse_moe.experts.0.gate_proj"
        if loader.has(f"{probe_e0_w1}.trellis") or loader.has(f"{probe_e0_w1}.weight"):
            exp_names = ("w1", "w3", "w2")
        elif loader.has(f"{probe_e0_gp}.trellis") or loader.has(f"{probe_e0_gp}.weight"):
            exp_names = ("gate_proj", "up_proj", "down_proj")
        else:
            raise KeyError("Cannot locate layer 0 expert 0 weights (tried w1/w3/w2 and gate_proj/up_proj/down_proj)")

        p0 = f"model.layers.0.block_sparse_moe.experts.0.{exp_names[0]}"
        has_exl3_exp = loader.has(f"{p0}.trellis")
        if expert_format == "auto":
            if has_exl3_exp:
                if loader.has(f"{p0}.mcg"):
                    expert_format = "exl3_mcg"
                elif loader.has(f"{p0}.mul1"):
                    expert_format = "exl3_mul1"
                else:
                    raise ValueError(f"{p0}.trellis present without .mcg or .mul1 codebook marker")
            else:
                expert_format = "mxfp4"

        if expert_format in ("exl3_mcg", "exl3_mul1"):
            if not has_exl3_exp:
                raise ValueError(f"--expert-format {expert_format} requested, but {p0}.trellis not found")
            tr0 = loader.get_tensor(f"{p0}.trellis")
            # Shape [K/16, N/16, 8*bits_x2] or flat; derive bits_x2 directly from byte size
            unit = (H // 16) * (moe_I // 16) * 16
            tr0_bytes = int(tr0.numel()) * int(tr0.element_size())
            if tr0_bytes % unit != 0:
                raise ValueError(f"Unexpected EXL3 trellis size {tr0_bytes} B for ({H}, {moe_I})")
            exl3_bits_x2 = tr0_bytes // unit
            if exl3_bits_x2 not in SUPPORTED_EXL3_BITS_X2:
                raise ValueError(f"Unsupported exl3_bits_x2={exl3_bits_x2}")
            qkind = SLAB_QUANT_EXL3_MCG if expert_format == "exl3_mcg" else SLAB_QUANT_EXL3_MUL1
        else:
            exl3_bits_x2 = 0
            qkind = SLAB_QUANT_MXFP4

        # Check e_score_correction_bias availability
        has_local_bias = loader.has("model.layers.0.block_sparse_moe.e_score_correction_bias")
        ext_biases: dict[int, np.ndarray] = {}
        if not has_local_bias:
            if bias_ckpt_dir is not None:
                b_loader = _ShardLoader(bias_ckpt_dir)
                try:
                    for li in range(n_layers):
                        ext_biases[li] = _tensor_to_f32_np(
                            b_loader.get_tensor(f"model.layers.{li}.block_sparse_moe.e_score_correction_bias")
                        )
                finally:
                    b_loader.close()
                print(f"[minimax-pack] Loaded {n_layers} e_score_correction_bias tensors from {bias_ckpt_dir}")
            elif bias_from_hf:
                print(f"[minimax-pack] Fetching {n_layers} e_score_correction_bias tensors via HTTP Range from {bias_from_hf}...")
                ext_biases = fetch_e_score_bias_from_hf(bias_from_hf, n_layers, n_exp)
                print(f"[minimax-pack] Restored {len(ext_biases)} e_score_correction_bias tensors (~62 KiB)!")
            else:
                print(
                    "[minimax-pack] WARNING: e_score_correction_bias missing in checkpoint and neither "
                    "--bias-from-hf nor --bias-ckpt-dir was passed! Zero-filling router biases (may degrade quality).",
                    file=sys.stderr,
                )

        # Detect dense & lm_head format
        def _verify_codebook(prefix: str, fmt: str) -> None:
            if fmt == "exl3_mcg":
                if not loader.has(f"{prefix}.mcg"):
                    raise ValueError(f"{prefix}: expected .mcg codebook marker")
                val = int(loader.get_tensor(f"{prefix}.mcg").item()) & 0xFFFFFFFF
                if val != 0xCBAC1FED:
                    raise ValueError(f"{prefix}.mcg=0x{val:08X} != expected 0xCBAC1FED")
            elif fmt == "exl3_mul1":
                if not loader.has(f"{prefix}.mul1"):
                    raise ValueError(f"{prefix}: expected .mul1 codebook marker")
                val = int(loader.get_tensor(f"{prefix}.mul1").item()) & 0xFFFFFFFF
                if val != 0x83DCD12D:
                    raise ValueError(f"{prefix}.mul1=0x{val:08X} != expected 0x83DCD12D")

        def _detect_linear_fmt(prefix: str) -> str:
            if loader.has(f"{prefix}.trellis"):
                if loader.has(f"{prefix}.mcg"):
                    return "exl3_mcg"
                if loader.has(f"{prefix}.mul1"):
                    return "exl3_mul1"
                raise ValueError(f"{prefix}.trellis missing .mcg/.mul1 marker")
            return "fp8_e4m3"

        dense_fmt = _detect_linear_fmt("model.layers.0.self_attn.q_proj")
        lm_fmt = _detect_linear_fmt("lm_head")

        wr = po.OptcContainerWriter(stream_dir=out_jane.parent)

        def add_dense_linear(src_prefix: str, dst_prefix: str, k_dim: int, n_dim: int) -> None:
            fmt = _detect_linear_fmt(src_prefix)
            if fmt in ("exl3_mcg", "exl3_mul1"):
                _verify_codebook(src_prefix, fmt)
                tr = loader.get_tensor(f"{src_prefix}.trellis")
                su = loader.get_tensor(f"{src_prefix}.suh")
                sv = loader.get_tensor(f"{src_prefix}.svh")
                tb = _tensor_to_u16_bytes(tr)
                ub = _tensor_to_f16_bytes(su)
                vb = _tensor_to_f16_bytes(sv)
                unit = (k_dim // 16) * (n_dim // 16) * 16
                if unit == 0 or (len(tb) % unit) != 0 or (len(tb) // unit) not in SUPPORTED_EXL3_BITS_X2:
                    raise ValueError(f"{src_prefix}.trellis invalid byte size {len(tb)} for ({k_dim}, {n_dim})")
                if len(ub) != k_dim * 2 or len(vb) != n_dim * 2:
                    raise ValueError(f"{src_prefix}: suh/svh size mismatch ({len(ub)}/{len(vb)} vs {k_dim*2}/{n_dim*2})")
                fmt_id = po.FMT_EXL3_MCG if fmt == "exl3_mcg" else po.FMT_EXL3_MUL1
                wr.add(f"{dst_prefix}.trellis", fmt_id, list(tr.shape), tb)
                wr.add(f"{dst_prefix}.suh", po.FMT_FP16, [k_dim], ub)
                wr.add(f"{dst_prefix}.svh", po.FMT_FP16, [n_dim], vb)
            else:
                w = _tensor_to_f32_np(loader.get_tensor(f"{src_prefix}.weight"))
                if w.shape != (n_dim, k_dim):
                    raise ValueError(f"{src_prefix}.weight shape {w.shape} != ({n_dim}, {k_dim})")
                if loader.has(f"{src_prefix}.weight_scale_inv"):
                    sc = _tensor_to_f32_np(loader.get_tensor(f"{src_prefix}.weight_scale_inv"))
                    if (w.shape[0] % sc.shape[0]) != 0 or (w.shape[1] % sc.shape[1]) != 0:
                        raise ValueError(f"{src_prefix}: weight shape {w.shape} not divisible by scale {sc.shape}")
                    bs0 = w.shape[0] // sc.shape[0]
                    bs1 = w.shape[1] // sc.shape[1]
                    w = w * np.repeat(np.repeat(sc, bs0, axis=0), bs1, axis=1)
                fp8_b, sc_b = pmx.pack_fp8_e4m3_row_numpy(w.astype(np.float32))
                wr.add(f"{dst_prefix}.fp8", po.FMT_FP8_E4M3, [n_dim, k_dim], fp8_b)
                wr.add(f"{dst_prefix}.sc", po.FMT_FP32, [n_dim], sc_b)

        # Top-level backbone tensors
        emb_t = loader.get_tensor("model.embed_tokens.weight")
        wr.add("embed.weight", po.FMT_BF16, [V, H], _tensor_to_bf16_bytes(emb_t))
        norm_t = _tensor_to_f32_np(loader.get_tensor("model.norm.weight"))
        wr.add("norm.weight", po.FMT_FP32, [H], norm_t.astype(np.float32).tobytes())
        add_dense_linear("lm_head", "lm_head", H, V)

        layout = compute_opme_layout(H, moe_I, qkind, exl3_bits_x2)
        slab = bytearray(layout["slab_bytes"])

        with open(out_opme, "wb") as opme_f:
            opme_f.write(
                build_opme_header_page(n_layers, n_exp, H, moe_I, layout["slab_bytes"], qkind, exl3_bits_x2)
            )
            for li in range(n_layers):
                sp = f"model.layers.{li}"
                dp = f"layers.{li}"
                wr.add(f"{dp}.input_norm", po.FMT_FP32, [H], _tensor_to_f32_np(loader.get_tensor(f"{sp}.input_layernorm.weight")).astype(np.float32).tobytes())
                wr.add(f"{dp}.post_attn_norm", po.FMT_FP32, [H], _tensor_to_f32_np(loader.get_tensor(f"{sp}.post_attention_layernorm.weight")).astype(np.float32).tobytes())
                wr.add(f"{dp}.attn.q_norm", po.FMT_FP32, [n_q * D], _tensor_to_f32_np(loader.get_tensor(f"{sp}.self_attn.q_norm.weight")).astype(np.float32).tobytes())
                wr.add(f"{dp}.attn.k_norm", po.FMT_FP32, [n_kv * D], _tensor_to_f32_np(loader.get_tensor(f"{sp}.self_attn.k_norm.weight")).astype(np.float32).tobytes())

                add_dense_linear(f"{sp}.self_attn.q_proj", f"{dp}.attn.wq", H, n_q * D)
                add_dense_linear(f"{sp}.self_attn.k_proj", f"{dp}.attn.wk", H, n_kv * D)
                add_dense_linear(f"{sp}.self_attn.v_proj", f"{dp}.attn.wv", H, n_kv * D)
                add_dense_linear(f"{sp}.self_attn.o_proj", f"{dp}.attn.wo", n_q * D, H)

                wr.add(f"{dp}.mlp.router_w", po.FMT_FP32, [n_exp, H], _tensor_to_f32_np(loader.get_tensor(f"{sp}.block_sparse_moe.gate.weight")).astype(np.float32).tobytes())
                if has_local_bias:
                    bias_arr = _tensor_to_f32_np(loader.get_tensor(f"{sp}.block_sparse_moe.e_score_correction_bias"))
                elif li in ext_biases:
                    bias_arr = ext_biases[li]
                else:
                    bias_arr = np.zeros((n_exp,), dtype=np.float32)
                wr.add(f"{dp}.mlp.expert_bias", po.FMT_FP32, [n_exp], bias_arr.astype(np.float32).tobytes())

                for e in range(n_exp):
                    slab[:] = b"\x00" * layout["slab_bytes"]
                    ep = f"{sp}.block_sparse_moe.experts.{e}"
                    if qkind in (SLAB_QUANT_EXL3_MUL1, SLAB_QUANT_EXL3_MCG):
                        for mname, k_dim, n_dim, t_off, t_exp, u_off, v_off in [
                            (exp_names[0], H, moe_I, layout["gate_trellis_off"], layout["gate_trellis_bytes"], layout["gate_suh_off"], layout["gate_svh_off"]),
                            (exp_names[1], H, moe_I, layout["up_trellis_off"], layout["up_trellis_bytes"], layout["up_suh_off"], layout["up_svh_off"]),
                            (exp_names[2], moe_I, H, layout["down_trellis_off"], layout["down_trellis_bytes"], layout["down_suh_off"], layout["down_svh_off"]),
                        ]:
                            _verify_codebook(f"{ep}.{mname}", expert_format)
                            tb = _tensor_to_u16_bytes(loader.get_tensor(f"{ep}.{mname}.trellis"))
                            ub = _tensor_to_f16_bytes(loader.get_tensor(f"{ep}.{mname}.suh"))
                            vb = _tensor_to_f16_bytes(loader.get_tensor(f"{ep}.{mname}.svh"))
                            if len(tb) != t_exp or len(ub) != k_dim * 2 or len(vb) != n_dim * 2:
                                raise ValueError(
                                    f"{ep}.{mname}: size mismatch (trellis={len(tb)} vs {t_exp}, "
                                    f"suh={len(ub)} vs {k_dim*2}, svh={len(vb)} vs {n_dim*2})"
                                )
                            slab[t_off : t_off + t_exp] = tb
                            slab[u_off : u_off + k_dim * 2] = ub
                            slab[v_off : v_off + n_dim * 2] = vb
                    else:
                        for mname, r_exp, c_exp, q_off, q_exp, s_off, s_exp in [
                            (exp_names[0], moe_I, H, layout["gate_q4_off"], layout["gate_q4_bytes"], layout["gate_sc_off"], layout["gate_sc_bytes"]),
                            (exp_names[1], moe_I, H, layout["up_q4_off"], layout["up_q4_bytes"], layout["up_sc_off"], layout["up_sc_bytes"]),
                            (exp_names[2], H, moe_I, layout["down_q4_off"], layout["down_q4_bytes"], layout["down_sc_off"], layout["down_sc_bytes"]),
                        ]:
                            w = _tensor_to_f32_np(loader.get_tensor(f"{ep}.{mname}.weight"))
                            if w.shape != (r_exp, c_exp):
                                raise ValueError(f"{ep}.{mname}.weight shape {w.shape} != ({r_exp}, {c_exp})")
                            if loader.has(f"{ep}.{mname}.weight_scale_inv"):
                                sc = _tensor_to_f32_np(loader.get_tensor(f"{ep}.{mname}.weight_scale_inv"))
                                if (w.shape[0] % sc.shape[0]) != 0 or (w.shape[1] % sc.shape[1]) != 0:
                                    raise ValueError(f"{ep}.{mname}: weight {w.shape} not divisible by scale {sc.shape}")
                                w = w * np.repeat(np.repeat(sc, w.shape[0] // sc.shape[0], axis=0), w.shape[1] // sc.shape[1], axis=1)
                            q4, sc_u8 = pmx.quantize_mxfp4_ue8m0_numpy(w.astype(np.float32))
                            q4_b, sc_b = q4.tobytes(), sc_u8.tobytes()
                            if len(q4_b) != q_exp or len(sc_b) != s_exp:
                                raise ValueError(f"{ep}.{mname}: MXFP4 byte size mismatch")
                            slab[q_off : q_off + q_exp] = q4_b
                            slab[s_off : s_off + s_exp] = sc_b
                    assert len(slab) == layout["slab_bytes"], "OPME slab size invariant violated"
                    opme_f.write(slab)
                loader.close()
                if (li + 1) % 8 == 0 or li + 1 == n_layers:
                    print(f"[minimax-pack] Packed layer {li + 1}/{n_layers} ({time.perf_counter() - t0:.1f}s)")

        meta = build_minimax_m2_metadata(
            cfg,
            name=name or ckpt_dir.name,
            expert_format=expert_format,
            dense_format=dense_fmt,
            lm_head_format=lm_fmt,
            exl3_bits_x2=exl3_bits_x2,
            opme_filename=out_opme.name,
            slab_bytes=layout["slab_bytes"],
        )
        wr.write(str(out_jane), meta, magic=po.JANE_MAGIC)
        return {
            "jane_path": str(out_jane),
            "opme_path": str(out_opme),
            "expert_format": expert_format,
            "dense_format": dense_fmt,
            "lm_head_format": lm_fmt,
            "exl3_bits_x2": exl3_bits_x2,
            "slab_bytes": layout["slab_bytes"],
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        loader.close()


def self_test() -> int:
    # Verify exact MiniMax-M2.7 EXL3_MCG (2.0 bpw) slab layout & OPMEv001 v2 header CRC
    lay = compute_opme_layout(3072, 1536, SLAB_QUANT_EXL3_MCG, 4)
    assert lay["slab_bytes"] % 4096 == 0
    total_gib = (lay["slab_bytes"] * 62 * 256) / (1024.0 ** 3)
    assert 50.0 < total_gib < 56.0, f"Unexpected M2.7 EXL3_MCG size: {total_gib:.2f} GiB"
    hdr = build_opme_header_page(62, 256, 3072, 1536, lay["slab_bytes"], SLAB_QUANT_EXL3_MCG, 4)
    assert len(hdr) == 4096 and hdr[:8] == OPME_MAGIC
    qkind, bx2, ext_crc = struct.unpack("<IIQ", hdr[64:80])
    assert qkind == SLAB_QUANT_EXL3_MCG and bx2 == 4
    assert ext_crc == po.fnv1a_64(hdr[64:72])
    print(f"[PASS] pack_minimax_m2_jane self-test (m2.7_slab={lay['slab_bytes']} B, total={total_gib:.2f} GiB)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack MiniMax-M2 (MiniMaxM2ForCausalLM) checkpoint to .jane + .opme")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU layout & header CRC self-test")
    ap.add_argument("--ckpt-dir", type=Path, help="Hugging Face MiniMax-M2 checkpoint directory")
    ap.add_argument("--out", type=Path, help="Output .jane path (companion .opme written alongside)")
    ap.add_argument("--out-opme", type=Path, default=None, help="Optional explicit companion .opme output path")
    ap.add_argument("--expert-format", choices=("auto", "exl3_mcg", "exl3_mul1", "mxfp4"), default="auto")
    ap.add_argument("--bias-from-hf", type=str, default="", help="Optional HF repo ID (e.g. MiniMaxAI/MiniMax-M2.7) to fetch 62 KiB e_score_correction_bias via HTTP Range")
    ap.add_argument("--bias-ckpt-dir", type=Path, default=None, help="Optional local official MiniMax-M2 dir for e_score_correction_bias")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--name", type=str, default="")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.ckpt_dir or not args.out:
        ap.error("--ckpt-dir and --out are required unless --self-test is set")
    res = pack_minimax_m2_checkpoint(
        args.ckpt_dir,
        args.out,
        args.out_opme,
        expert_format=args.expert_format,
        bias_from_hf=args.bias_from_hf,
        bias_ckpt_dir=args.bias_ckpt_dir,
        device_str=args.device,
        name=args.name,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
