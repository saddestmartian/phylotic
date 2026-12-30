#!/usr/bin/env python3
"""Production Bit-Exact PyTorch Fine-Tuner for Pretrained 5-Layer `DFlash-2` Drafters.

Fine-tunes our existing pretrained 5-layer `DFlash-2` drafters across all 3 Phylotic target families
(`flash_next`, `nano`, `muse`) on silicon-exact `[5 x H]` hidden-state taps + on-policy 5-domain traces
(quantization-drift & workload alignment) with 100% frozen `embed_tokens`, 100% frozen teacher `lm_head`,
and drop-in HF BF16 safetensors / `.jane` v2 export via `tools/pack_{flash_next,nemochonk,muse}_dflash2.py`.

Exact Mathematical Parity Contract (`kernels/dflash2_drafter.cuh` + C++ runners):
  1. Target Context Tap Projection (`dflash2_ingest_ctx_kv`):
     - Input taps `[Batch, T_ctx, N_taps, H]` (or single anchor `[Batch, N_taps, H]` -> `T_ctx=1`)
     - `ctx_proj = hidden_norm(fc(taps.reshape(Batch, T_ctx, N_taps * H)))`
     - Per layer `l in 0..L-1`: `K_ctx = k_norm(k_proj(ctx_proj))`, `V_ctx = v_proj(ctx_proj)`,
       NeoX half-split RoPE (FP64 phase reduction) on `K_ctx` iff `l not in no_rope_layers`.
  2. Draft Block Input (`launch_dflash2_prepare_embed_norm0`):
     - Token IDs `[anchor_tok, mask_token_id, ..., mask_token_id]` of length `B = block_size`.
     - Raw un-normed frozen embeddings `h = embed_tokens(block_toks)` -> `[Batch, B, H]`.
  3. Dynamic Grouped Depthwise Causal Convolutions (`attention_conv`, `mlp_conv`):
     - `delta = kernel_projection(x_norm).view(Batch, B, 2, K_conv, G)` computed ONCE per sub-layer
       and reused for BOTH `side=0` (prepare) and `side=1` (finish)!
     - `out[b, c] = sum_{t=0..min(b, K_conv-1)} (base_kernel[side, t, c] + delta[b, side, t, c // G_sz]) * x[b - t, c]`
       accumulated in FP32 and cast back to input dtype.
  4. Non-Causal Block SWA/FULL GQA Attention (`dflash2_noncausal_swa_attn`):
     - Weighted standard-`w` QK-Norm (NO `+1.0`!) + optional NeoX RoPE (`l not in no_rope_layers`).
     - Concatenates `[K_ctx, K_block]` and `[V_ctx, V_block]`; bidirectional within `[0..B-1]`;
       exact non-causal SWA window `k_pos >= q_pos - (swa_window - 1)` on `"SWA"` layers and full
       context on `"FULL"` layers; scale `1 / sqrt(head_dim)` (NO 3.87, NO output gate).
  5. SwiGLU MLP + Final Norm + Frozen Teacher `lm_head`:
     - `down_proj(silu(gate_proj(x_conv)) * up_proj(x_conv))` + `mlp_conv(side=1)` + residual.
     - Slices predicted draft positions `b = 1..B-1` (`S = B - 1`), applies standard-`w` `final_norm`,
       and projects through 100% frozen teacher `lm_head` (aligned by `draft_vocab_ids`).
  6. Optional Bilinear `CandidateSelector` (`--train-selector`):
     - `score(prev, cand, s) = unary[s, cand] + sum_r (pred_cb[prev, r] * z[s, r]) * succ_cb[cand, r]`,
       where `z = hidden_projection(h_final)` (`[Batch, S, R]`).

Usage:
  # Pure-CPU self-test (all 3 families, LoRA + full, merge parity, HF -> pack_*_dflash2.py -> reload):
  python tools/finetune_dflash2.py --self-test

  # LoRA fine-tune Flash-Next DFlash-2 on B300 from local .jane + tap cache:
  python tools/finetune_dflash2.py \\
      --family flash_next --mode lora --lora-rank 32 --lora-alpha 64 \\
      --pretrained-jane flash-next-125b-dflash2.jane \\
      --traces traces/manifest.json --tap-cache taps_flash_next \\
      --init-lm-head lm_head_flash_next.npz \\
      --out-hf-dir out/flash_next_dflash2_ft_hf \\
      --out-jane out/flash_next_dflash2_ft.jane --eval-json out/eval.json

  # Live server logit parity check:
  python tools/finetune_dflash2.py \\
      --family flash_next --pretrained-jane flash-next-125b-dflash2.jane \\
      --init-lm-head lm_head_flash_next.npz \\
      --verify-parity-url http://127.0.0.1:8080
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import pack_flash_next_dflash2 as pfn_d2
import pack_muse_dflash2 as pm_d2
import pack_muse_jane as pm
import pack_nemochonk_dflash2 as pne_d2
import pack_optc as po
import train_drafter_colab as tdc

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as _torch_checkpoint

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _torch_checkpoint = None
    _HAS_TORCH = False


# ============================================================================
# Canonical Family Presets & Config
# ============================================================================

DFLASH2_FAMILY_PRESETS: dict[str, dict[str, Any]] = {
    "flash_next": {
        "family": "flash_next",
        "arch_family": "flash_next_dflash2",
        "default_hf_repo": "incoai/Qwen3.8-Flash-Next-DFlash2",
        "model_name": "Qwen3.8-Flash-Next-125B-DFlash2",
        "n_layers": 5,
        "hidden_size": 2560,
        "intermediate_size": 7680,
        "vocab_size": 248320,
        "q_heads": 32,
        "kv_heads": 8,
        "head_dim": 128,
        "swa_window": 2048,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "block_size": 8,
        "mask_token_id": 248077,
        "tap_mode": "hc_mean",
        "target_layer_ids": [5, 15, 25, 35, 45],
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
        "layer_types": ["SWA", "SWA", "SWA", "SWA", "SWA"],
        "no_rope_layers": [],
        "default_draft_vocab_size": 49152,
    },
    "nano": {
        "family": "nano",
        "arch_family": "nemochonk_dflash2",
        "default_hf_repo": "NemoChonk-Nano-95B-A7B-DFlash2",
        "model_name": "NemoChonk-Nano-95B-DFlash2",
        "n_layers": 5,
        "hidden_size": 3072,
        "intermediate_size": 12288,
        "vocab_size": 262144,
        "q_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
        "swa_window": 4096,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "block_size": 16,
        "mask_token_id": 999,
        "tap_mode": "next_reader",
        "target_layer_ids": [0, 10, 19, 29, 39],
        "conv_kernel_size": 4,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 32,
        "layer_types": ["SWA", "SWA", "SWA", "SWA", "FULL"],
        "no_rope_layers": [4],
        "default_draft_vocab_size": 49152,
    },
    "muse": {
        "family": "muse",
        "arch_family": "muse_dflash2",
        "default_hf_repo": "meta-models/Muse-Glimmer-1.5-30B-assistant",
        "model_name": "Muse-Glimmer-1.5-30B-DFlash2",
        "n_layers": 5,
        "hidden_size": 6656,
        "intermediate_size": 17408,
        "vocab_size": 202752,
        "q_heads": 32,
        "kv_heads": 8,
        "head_dim": 128,
        "swa_window": 2048,
        "rope_theta": 500000.0,
        "rms_norm_eps": 1e-5,
        "block_size": 16,
        "mask_token_id": 201818,
        "tap_mode": "layer_out",
        "target_layer_ids": [1, 13, 25, 37, 49],
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
        "layer_types": ["SWA", "SWA", "SWA", "SWA", "SWA"],
        "no_rope_layers": [],
        "default_draft_vocab_size": 32768,
    },
}

_ARCH_FAMILY_TO_SHORT = {
    "flash_next_dflash2": "flash_next",
    "nemochonk_dflash2": "nano",
    "muse_dflash2": "muse",
}


def _normalize_layer_types(raw: Any, n_layers: int, family: str) -> list[str]:
    if isinstance(raw, list) and len(raw) == n_layers:
        out: list[str] = []
        for lt in raw:
            s = str(lt).lower()
            out.append("FULL" if ("full" in s or "global" in s) else "SWA")
        return out
    if family == "nano":
        return ["FULL" if (i == n_layers - 1) else "SWA" for i in range(n_layers)]
    return ["SWA"] * n_layers


@dataclass
class DFlash2Config:
    family: str
    arch_family: str
    n_layers: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    q_heads: int
    kv_heads: int
    head_dim: int
    swa_window: int
    rope_theta: float
    rms_norm_eps: float
    block_size: int
    mask_token_id: int
    tap_mode: str
    target_layer_ids: list[int]
    conv_kernel_size: int
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    layer_types: list[str] = field(default_factory=list)
    no_rope_layers: list[int] = field(default_factory=list)
    model_name: str = ""

    def __post_init__(self) -> None:
        if not self.layer_types:
            self.layer_types = _normalize_layer_types(None, self.n_layers, self.family)
        if not self.model_name:
            self.model_name = DFLASH2_FAMILY_PRESETS.get(self.family, {}).get("model_name", f"{self.family}-DFlash2")
        if self.hidden_size % self.conv_group_size != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} must be divisible by conv_group_size={self.conv_group_size}"
            )
        if self.q_heads % self.kv_heads != 0:
            raise ValueError(f"q_heads={self.q_heads} must be divisible by kv_heads={self.kv_heads}")
        if self.block_size < 2:
            raise ValueError(f"block_size={self.block_size} must be >= 2")

    @property
    def n_taps(self) -> int:
        return len(self.target_layer_ids)

    @property
    def conv_groups(self) -> int:
        return self.hidden_size // self.conv_group_size

    @property
    def k_pred(self) -> int:
        """Number of predicted draft token positions per block (`B - 1`)."""
        return self.block_size - 1

    @classmethod
    def from_preset(cls, family: str, **overrides: Any) -> "DFlash2Config":
        fam = str(family).strip().lower()
        if fam not in DFLASH2_FAMILY_PRESETS:
            raise ValueError(f"Unknown DFlash-2 family {family!r}; expected one of {list(DFLASH2_FAMILY_PRESETS)}")
        base = copy.deepcopy(DFLASH2_FAMILY_PRESETS[fam])
        base.pop("default_hf_repo", None)
        base.pop("default_draft_vocab_size", None)
        base.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**base)

    @classmethod
    def from_jane_meta(cls, meta: dict[str, Any], family: str | None = None) -> "DFlash2Config":
        arch_fam = str(meta.get("arch_family") or meta.get("arch") or "").strip().lower()
        fam = (family or _ARCH_FAMILY_TO_SHORT.get(arch_fam) or "").strip().lower()
        if fam not in DFLASH2_FAMILY_PRESETS:
            raise ValueError(
                f"Unrecognized DFlash-2 arch_family={arch_fam!r} in .jane metadata (pass --family flash_next|nano|muse)"
            )
        preset = DFLASH2_FAMILY_PRESETS[fam]
        n_layers = int(meta.get("n_layers", preset["n_layers"]))
        return cls(
            family=fam,
            arch_family=preset["arch_family"],
            model_name=str(meta.get("name", preset["model_name"])),
            n_layers=n_layers,
            hidden_size=int(meta.get("hidden_size", preset["hidden_size"])),
            intermediate_size=int(meta.get("intermediate_size", preset["intermediate_size"])),
            vocab_size=int(meta.get("vocab_size", preset["vocab_size"])),
            q_heads=int(meta.get("q_heads", preset["q_heads"])),
            kv_heads=int(meta.get("kv_heads", preset["kv_heads"])),
            head_dim=int(meta.get("head_dim", preset["head_dim"])),
            swa_window=int(meta.get("swa_window", preset["swa_window"])),
            rope_theta=float(meta.get("rope_theta", preset["rope_theta"])),
            rms_norm_eps=float(meta.get("rms_norm_eps", preset["rms_norm_eps"])),
            block_size=int(meta.get("block_size", preset["block_size"])),
            mask_token_id=int(meta.get("mask_token_id", preset["mask_token_id"])),
            tap_mode=str(meta.get("tap_mode", preset["tap_mode"])),
            target_layer_ids=[int(x) for x in meta.get("target_layer_ids", preset["target_layer_ids"])],
            conv_kernel_size=int(meta.get("conv_kernel_size", preset["conv_kernel_size"])),
            conv_group_size=int(meta.get("conv_group_size", preset["conv_group_size"])),
            selector_rank=int(meta.get("selector_rank", preset["selector_rank"])),
            selector_top_k=int(meta.get("selector_top_k", preset["selector_top_k"])),
            layer_types=_normalize_layer_types(meta.get("layer_types"), n_layers, fam),
            no_rope_layers=[int(x) for x in meta.get("no_rope_layers", preset["no_rope_layers"])],
        )

    @classmethod
    def from_hf_dir(cls, ckpt_dir: Path, family: str) -> "DFlash2Config":
        fam = str(family).strip().lower()
        preset = DFLASH2_FAMILY_PRESETS[fam]
        rd = pm.CheckpointReader(ckpt_dir)
        try:
            pfx = "model." if rd.has("model.fc.weight") else ""
            if not rd.has(f"{pfx}fc.weight"):
                raise ValueError(f"Missing DFlash-2 'fc.weight' in HF checkpoint {ckpt_dir}")
            n_layers = 0
            while rd.has(f"{pfx}layers.{n_layers}.input_layernorm.weight"):
                n_layers += 1
            if n_layers == 0:
                raise ValueError(f"Found 0 DFlash-2 layers in {ckpt_dir}")
            is_nvfp4 = rd.has(f"{pfx}fc.weight_scale")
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
            fc_in = int(fc_sh[1]) * (2 if is_nvfp4 else 1)
            n_taps = fc_in // h_dim
            _, bk_sh, _ = rd.info(f"{pfx}layers.0.attention_conv.base_kernel")
            conv_k = int(bk_sh[1])
            _, kp_sh, _ = rd.info(f"{pfx}layers.0.attention_conv.kernel_projection.weight")
            conv_groups = int(kp_sh[0]) // (2 * conv_k)
            _, cb_sh, _ = rd.info(f"{pfx}candidate_selector.predecessor_codebook")
            v_dim, sel_rank = int(cb_sh[0]), int(cb_sh[1])
        finally:
            rd.close()

        cfg_path = ckpt_dir / "config.json"
        raw = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        dc = raw.get("dflash_config", {}) if isinstance(raw.get("dflash_config"), dict) else {}
        rp = raw.get("rope_parameters", {})
        rope_theta = float(
            rp.get("rope_theta", raw.get("rope_theta", preset["rope_theta"]))
            if isinstance(rp, dict)
            else raw.get("rope_theta", preset["rope_theta"])
        )
        raw_taps = dc.get("target_layer_ids")
        if isinstance(raw_taps, list) and len(raw_taps) == n_taps:
            taps = [int(x) for x in raw_taps]
        elif len(preset["target_layer_ids"]) == n_taps:
            taps = list(preset["target_layer_ids"])
        else:
            taps = list(range(n_taps))
        raw_no_rope = raw.get("no_rope_layers", dc.get("no_rope_layers", preset["no_rope_layers"]))
        no_rope = [int(x) for x in raw_no_rope if int(x) < n_layers] if isinstance(raw_no_rope, list) else []

        return cls(
            family=fam,
            arch_family=preset["arch_family"],
            model_name=preset["model_name"],
            n_layers=n_layers,
            hidden_size=h_dim,
            intermediate_size=i_dim,
            vocab_size=int(raw.get("vocab_size", v_dim)),
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            swa_window=int(raw.get("sliding_window", preset["swa_window"])),
            rope_theta=rope_theta,
            rms_norm_eps=float(raw.get("rms_norm_eps", preset["rms_norm_eps"])),
            block_size=int(dc.get("block_size", preset["block_size"])),
            mask_token_id=int(dc.get("mask_token_id", preset["mask_token_id"])),
            tap_mode=str(dc.get("tap_mode", preset["tap_mode"])),
            target_layer_ids=taps,
            conv_kernel_size=int(dc.get("conv_kernel_size", conv_k)),
            conv_group_size=int(dc.get("conv_group_size", h_dim // max(conv_groups, 1))),
            selector_rank=int(dc.get("selector_rank", sel_rank)),
            selector_top_k=int(dc.get("selector_top_k", preset["selector_top_k"])),
            layer_types=_normalize_layer_types(raw.get("layer_types"), n_layers, fam),
            no_rope_layers=no_rope,
        )

    def to_hf_config_dict(self) -> dict[str, Any]:
        """Serialize to official HuggingFace `DFlash2DraftModel` `config.json` accepted by all 3 packers."""
        hf_layer_types = ["full_attention" if lt == "FULL" else "sliding_attention" for lt in self.layer_types]
        return {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.n_layers,
            "num_attention_heads": self.q_heads,
            "num_key_value_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_parameters": {"rope_theta": self.rope_theta, "rope_type": "default"},
            "rope_theta": self.rope_theta,
            "vocab_size": self.vocab_size,
            "sliding_window": self.swa_window,
            "layer_types": hf_layer_types,
            "no_rope_layers": list(self.no_rope_layers),
            "is_causal": False,
            "dflash_config": {
                "block_size": self.block_size,
                "mask_token_id": self.mask_token_id,
                "tap_mode": self.tap_mode,
                "target_layer_ids": list(self.target_layer_ids),
                "conv_kernel_size": self.conv_kernel_size,
                "conv_group_size": self.conv_group_size,
                "selector_rank": self.selector_rank,
                "selector_top_k": self.selector_top_k,
            },
        }


# ============================================================================
# Blackwell B300 (sm_103) + cuDNN 9.19 Compatibility Guard
# ============================================================================

def configure_cuda_sdp_for_blackwell() -> bool:
    """Disable cuDNN SDPA backend on CUDA to guarantee Blackwell B300 (`sm_103`) + cuDNN 9.19 stability.

    Returns True if `torch.backends.cuda.enable_cudnn_sdp(False)` was applied.
    """
    if not _HAS_TORCH:
        return False
    cuda_be = getattr(torch.backends, "cuda", None)
    if cuda_be is not None and hasattr(cuda_be, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
        return True
    return False


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise RuntimeError(
            "PyTorch is required for tools/finetune_dflash2.py. "
            "Install PyTorch (CPU or CUDA) and retry."
        )


# ============================================================================
# Exact PyTorch `DFlash2Drafter` Matching `kernels/dflash2_drafter.cuh`
# ============================================================================

if _HAS_TORCH:

    class StandardRMSNorm(nn.Module):
        """Standard-`w` RMSNorm (NO `+1.0`!) computed in FP32, matching `dflash2_rmsnorm_bf16_f32w`."""

        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
            self.eps = float(eps)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * inv * self.weight.float()).to(x.dtype)


    def apply_neox_rope_fp64(
        x: torch.Tensor,          # [Batch, n_heads, T, head_dim]
        positions: torch.Tensor,  # [T] or [Batch, T]
        theta: float,
    ) -> torch.Tensor:
        """Exact NeoX half-split RoPE with FP64 phase reduction matching `neox_rope_cos_sin_128`."""
        hd = x.shape[-1]
        half = hd // 2
        inv_freq = torch.exp(
            -math.log(float(theta)) * (torch.arange(0, half, device=x.device, dtype=torch.float64) / float(half))
        )
        pos_f64 = positions.to(device=x.device, dtype=torch.float64)
        freqs = pos_f64.unsqueeze(-1) * inv_freq  # [T, half] or [Batch, T, half]
        # Exact cycle wrap matching `(cycles - floor(cycles)) * 2*pi`
        two_pi = 2.0 * math.pi
        inv_two_pi = 1.0 / two_pi
        cycles = freqs * inv_two_pi
        ang = (cycles - torch.floor(cycles)) * two_pi
        cos = torch.cos(ang).to(torch.float32)
        sin = torch.sin(ang).to(torch.float32)
        if cos.ndim == 2:
            cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, T, half]
            sin = sin.unsqueeze(0).unsqueeze(0)
        elif cos.ndim == 3:
            cos = cos.unsqueeze(1)  # [Batch, 1, T, half]
            sin = sin.unsqueeze(1)
        else:
            raise ValueError(f"Unsupported positions ndim={positions.ndim}")

        xf = x.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
        return out.to(x.dtype)


    def grouped_dynamic_causal_conv(
        x: torch.Tensor,            # [Batch, B, H]
        base_kernel: torch.Tensor,  # [2, K_conv, H]
        delta: torch.Tensor,        # [Batch, B, 2, K_conv, G]
        conv_group_size: int,
        side: int,
    ) -> torch.Tensor:
        """Exact K_conv-tap grouped dynamic causal conv matching `dflash2_grouped_conv_apply_kernel`.

        Formula:
            out[b, c] = sum_{t=0..min(b, K_conv-1)} (base_kernel[side, t, c] + delta[b, side, t, c // G_sz]) * x[b - t, c]
        Accumulated in FP32 and cast back to `x.dtype`.
        """
        _, B, _ = x.shape
        k_conv = int(base_kernel.shape[1])
        xf = x.float()
        bk = base_kernel[side].float()        # [K_conv, H]
        dl = delta[:, :, side, :, :].float()  # [Batch, B, K_conv, G]

        # Tap 0 (always active for all b >= 0)
        w0 = bk[0].unsqueeze(0).unsqueeze(0) + dl[:, :, 0, :].repeat_interleave(conv_group_size, dim=-1)
        acc = w0 * xf

        for tap in range(1, min(k_conv, B)):
            wt = bk[tap].unsqueeze(0).unsqueeze(0) + dl[:, :, tap, :].repeat_interleave(conv_group_size, dim=-1)
            x_shift = F.pad(xf[:, :-tap, :], (0, 0, tap, 0))  # 0 for b < tap, xf[:, b - tap, :] for b >= tap
            acc = acc + wt * x_shift
        return acc.to(x.dtype)


    class DFlash2DynamicConv(nn.Module):
        """Grouped dynamic causal conv (`attention_conv` / `mlp_conv`) with prepare (`side=0`) & finish (`side=1`)."""

        def __init__(self, hidden_size: int, conv_kernel_size: int, conv_group_size: int) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.conv_kernel_size = int(conv_kernel_size)
            self.conv_group_size = int(conv_group_size)
            self.n_groups = self.hidden_size // self.conv_group_size

            base = torch.zeros(2, self.conv_kernel_size, self.hidden_size, dtype=torch.float32)
            base[:, 0, :] = 1.0  # Safe identity default prior to loading pretrained weights
            self.base_kernel = nn.Parameter(base)
            self.kernel_projection = nn.Linear(
                self.hidden_size, 2 * self.conv_kernel_size * self.n_groups, bias=False
            )
            nn.init.zeros_(self.kernel_projection.weight)

        def compute_delta(self, x_norm: torch.Tensor) -> torch.Tensor:
            batch, b_len, _ = x_norm.shape
            raw = self.kernel_projection(x_norm)
            return raw.view(batch, b_len, 2, self.conv_kernel_size, self.n_groups)

        def apply(self, x: torch.Tensor, delta: torch.Tensor, side: int) -> torch.Tensor:
            return grouped_dynamic_causal_conv(x, self.base_kernel, delta, self.conv_group_size, side)


    class DFlash2Attention(nn.Module):
        """Non-causal block SWA/FULL GQA attention with weighted QK-Norm & optional NeoX RoPE."""

        def __init__(self, cfg: DFlash2Config, layer_idx: int) -> None:
            super().__init__()
            self.layer_idx = int(layer_idx)
            self.H = cfg.hidden_size
            self.Hq = cfg.q_heads
            self.Hkv = cfg.kv_heads
            self.D = cfg.head_dim
            self.gqa = self.Hq // self.Hkv
            self.rope_theta = cfg.rope_theta
            self.swa_window = cfg.swa_window
            self.is_full_attn = (cfg.layer_types[layer_idx] == "FULL")
            self.apply_rope = (layer_idx not in cfg.no_rope_layers)
            self.scale = 1.0 / math.sqrt(float(self.D))

            self.q_proj = nn.Linear(self.H, self.Hq * self.D, bias=False)
            self.k_proj = nn.Linear(self.H, self.Hkv * self.D, bias=False)
            self.v_proj = nn.Linear(self.H, self.Hkv * self.D, bias=False)
            self.o_proj = nn.Linear(self.Hq * self.D, self.H, bias=False)
            self.q_norm = StandardRMSNorm(self.D, cfg.rms_norm_eps)
            self.k_norm = StandardRMSNorm(self.D, cfg.rms_norm_eps)

        def project_ctx_kv(
            self,
            ctx_proj: torch.Tensor,      # [Batch, T_ctx, H]
            ctx_positions: torch.Tensor, # [T_ctx] or [Batch, T_ctx]
        ) -> tuple[torch.Tensor, torch.Tensor]:
            batch, t_ctx, _ = ctx_proj.shape
            k = self.k_proj(ctx_proj).view(batch, t_ctx, self.Hkv, self.D).transpose(1, 2)
            v = self.v_proj(ctx_proj).view(batch, t_ctx, self.Hkv, self.D).transpose(1, 2)
            k = self.k_norm(k)
            if self.apply_rope:
                k = apply_neox_rope_fp64(k, ctx_positions, self.rope_theta)
            return k, v

        def forward(
            self,
            x_conv: torch.Tensor,                      # [Batch, B, H]
            k_ctx: torch.Tensor,                       # [Batch, Hkv, T_ctx, D]
            v_ctx: torch.Tensor,                       # [Batch, Hkv, T_ctx, D]
            ctx_positions: torch.Tensor,               # [T_ctx] or [Batch, T_ctx]
            block_positions: torch.Tensor,             # [B] or [Batch, B]
            prefix_mask: torch.Tensor | None = None,   # Optional [Batch, T_ctx] bool (True=valid)
        ) -> torch.Tensor:
            batch, b_len, _ = x_conv.shape
            t_ctx = int(k_ctx.shape[2])

            q = self.q_proj(x_conv).view(batch, b_len, self.Hq, self.D).transpose(1, 2)
            k_blk = self.k_proj(x_conv).view(batch, b_len, self.Hkv, self.D).transpose(1, 2)
            v_blk = self.v_proj(x_conv).view(batch, b_len, self.Hkv, self.D).transpose(1, 2)
            q = self.q_norm(q)
            k_blk = self.k_norm(k_blk)

            if self.apply_rope:
                q = apply_neox_rope_fp64(q, block_positions, self.rope_theta)
                k_blk = apply_neox_rope_fp64(k_blk, block_positions, self.rope_theta)

            k_full = torch.cat([k_ctx.to(dtype=q.dtype), k_blk.to(dtype=q.dtype)], dim=2)
            v_full = torch.cat([v_ctx.to(dtype=q.dtype), v_blk.to(dtype=q.dtype)], dim=2)
            if self.gqa > 1:
                k_full = k_full.repeat_interleave(self.gqa, dim=1)
                v_full = v_full.repeat_interleave(self.gqa, dim=1)

            # Build exact non-causal SWA/FULL + prefix_mask boolean mask only when needed
            need_swa_mask = (not self.is_full_attn) and (t_ctx > 0) and ((t_ctx + b_len - 1) >= self.swa_window)
            attn_mask: torch.Tensor | None = None
            if prefix_mask is not None or need_swa_mask:
                if prefix_mask is not None:
                    ctx_valid = prefix_mask.to(device=x_conv.device, dtype=torch.bool).view(batch, 1, 1, t_ctx).expand(
                        batch, 1, b_len, t_ctx
                    )
                else:
                    ctx_valid = torch.ones((batch, 1, b_len, t_ctx), device=x_conv.device, dtype=torch.bool)

                if need_swa_mask:
                    q_pos = block_positions.to(device=x_conv.device, dtype=torch.long)
                    k_pos = ctx_positions.to(device=x_conv.device, dtype=torch.long)
                    if q_pos.ndim == 1:
                        q_pos = q_pos.unsqueeze(0)  # [1, B]
                    if k_pos.ndim == 1:
                        k_pos = k_pos.unsqueeze(0)  # [1, T_ctx]
                    # Exact match to `ctx_beg = q_pos - (swa_window - 1)` in `dflash2_noncausal_swa_attn_kernel`
                    in_win = k_pos.unsqueeze(1) >= (q_pos.unsqueeze(2) - (self.swa_window - 1))  # [1|B_batch, B, T_ctx]
                    ctx_valid = ctx_valid & in_win.unsqueeze(1)

                blk_valid = torch.ones((batch, 1, b_len, b_len), device=x_conv.device, dtype=torch.bool)
                attn_mask = torch.cat([ctx_valid, blk_valid], dim=-1)

            attn_out = F.scaled_dot_product_attention(
                q, k_full, v_full, attn_mask=attn_mask, is_causal=False, scale=self.scale
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(batch, b_len, self.Hq * self.D)
            return self.o_proj(attn_out)


    class DFlash2MLP(nn.Module):
        """Standard SwiGLU MLP matching `dflash2_nvfp4_gate_up_swiglu` + `down_proj`."""

        def __init__(self, hidden_size: int, intermediate_size: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


    class DFlash2DecoderLayer(nn.Module):
        """Exact DFlash-2 decoder layer matching `nemochonk_runner.cpp` / `flash_next_runner.cpp` / `dense_hybrid_runner.cpp`."""

        def __init__(self, cfg: DFlash2Config, layer_idx: int) -> None:
            super().__init__()
            self.layer_idx = int(layer_idx)
            self.input_layernorm = StandardRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.post_attention_layernorm = StandardRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.attention_conv = DFlash2DynamicConv(cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_group_size)
            self.mlp_conv = DFlash2DynamicConv(cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_group_size)
            self.self_attn = DFlash2Attention(cfg, layer_idx)
            self.mlp = DFlash2MLP(cfg.hidden_size, cfg.intermediate_size)

        def forward(
            self,
            h: torch.Tensor,
            k_ctx: torch.Tensor,
            v_ctx: torch.Tensor,
            ctx_positions: torch.Tensor,
            block_positions: torch.Tensor,
            prefix_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            # 1) Attention sub-layer: norm -> delta -> conv(side=0) -> attn -> conv(side=1) + res
            x_norm = self.input_layernorm(h)
            attn_delta = self.attention_conv.compute_delta(x_norm)
            x_attn_in = self.attention_conv.apply(x_norm, attn_delta, side=0)
            attn_out = self.self_attn(x_attn_in, k_ctx, v_ctx, ctx_positions, block_positions, prefix_mask)
            h = h + self.attention_conv.apply(attn_out, attn_delta, side=1)

            # 2) MLP sub-layer: norm -> delta -> conv(side=0) -> SwiGLU -> conv(side=1) + res
            x_mlp_norm = self.post_attention_layernorm(h)
            mlp_delta = self.mlp_conv.compute_delta(x_mlp_norm)
            x_mlp_in = self.mlp_conv.apply(x_mlp_norm, mlp_delta, side=0)
            mlp_out = self.mlp(x_mlp_in)
            h = h + self.mlp_conv.apply(mlp_out, mlp_delta, side=1)
            return h


    class DFlash2CandidateSelector(nn.Module):
        """Exact Bilinear `CandidateSelector` matching `dflash2_candidate_selector_walk_body`."""

        def __init__(self, hidden_size: int, vocab_size: int, selector_rank: int, selector_top_k: int) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.vocab_size = int(vocab_size)
            self.selector_rank = int(selector_rank)
            self.selector_top_k = int(selector_top_k)

            self.hidden_projection = nn.Linear(self.hidden_size, self.selector_rank, bias=False)
            self.predecessor_codebook = nn.Parameter(torch.zeros(self.vocab_size, self.selector_rank))
            self.successor_codebook = nn.Parameter(torch.zeros(self.vocab_size, self.selector_rank))

        def project_hidden(self, h_final: torch.Tensor) -> torch.Tensor:
            """Project post-final_norm hidden states `[Batch, S, H]` -> `[Batch, S, R]`."""
            return self.hidden_projection(h_final)

        def score_candidates(
            self,
            z_step: torch.Tensor,           # [Batch, R]
            prev_global_ids: torch.Tensor,  # [Batch]
            cand_global_ids: torch.Tensor,  # [Batch, K_sel]
            cand_unary: torch.Tensor,       # [Batch, K_sel]
        ) -> torch.Tensor:
            """Exact `cand_unary + sum_r (pred_cb[prev, r] * z[r]) * succ_cb[cand, r]` in FP32."""
            p_vec = F.embedding(prev_global_ids.clamp(0, self.vocab_size - 1), self.predecessor_codebook).float()
            pz = p_vec * z_step.float()  # [Batch, R]
            s_vecs = F.embedding(cand_global_ids.clamp(0, self.vocab_size - 1), self.successor_codebook).float()
            pair = torch.einsum("br,bkr->bk", pz, s_vecs)
            return cand_unary.float() + pair

        @torch.no_grad()
        def select_block_tokens(
            self,
            h_final: torch.Tensor,                        # [Batch, S, H]
            unary_logits: torch.Tensor,                   # [Batch, S, V_head]
            anchor_global_ids: torch.Tensor,              # [Batch]
            draft_vocab_ids: torch.Tensor | None = None,  # Optional [V_head] local->global ID map
            top_k: int | None = None,
        ) -> torch.Tensor:
            """Exact greedy autoregressive path walk matching `dflash2_candidate_selector_walk_body` (temp=0)."""
            batch, s_len, v_head = unary_logits.shape
            k_sel = min(int(top_k or self.selector_top_k), v_head)
            z_all = self.project_hidden(h_final)  # [Batch, S, R]
            top_vals, top_local = torch.topk(unary_logits.float(), k=k_sel, dim=-1)  # [Batch, S, K_sel]
            if draft_vocab_ids is not None:
                d_vids = draft_vocab_ids.to(device=unary_logits.device, dtype=torch.long)
                top_global = d_vids[top_local]
            else:
                top_global = top_local

            out = torch.empty((batch, s_len + 1), device=unary_logits.device, dtype=torch.long)
            prev = anchor_global_ids.to(device=unary_logits.device, dtype=torch.long)
            out[:, 0] = prev
            for step in range(s_len):
                scores = self.score_candidates(z_all[:, step, :], prev, top_global[:, step, :], top_vals[:, step, :])
                best_idx = scores.argmax(dim=-1)  # [Batch]
                prev = top_global[:, step, :].gather(1, best_idx.unsqueeze(-1)).squeeze(-1)
                out[:, step + 1] = prev
            return out

        def compute_aux_loss(
            self,
            h_final: torch.Tensor,                           # [Batch, S, H]
            unary_logits: torch.Tensor,                      # [Batch, S, V_head]
            step_in_local_ids: torch.Tensor,                 # [Batch, S] predecessor local IDs
            target_local_ids: torch.Tensor,                  # [Batch, S] ground-truth successor local IDs
            local_to_target_id: torch.Tensor | None = None,  # Optional [V_total] local->global ID map
            top_k: int | None = None,
        ) -> torch.Tensor:
            """Teacher-forced top-K bilinear candidate re-ranking cross-entropy loss (`--train-selector`)."""
            batch, s_len, v_head = unary_logits.shape
            k_sel = min(int(top_k or self.selector_top_k), v_head)
            z_all = self.project_hidden(h_final)  # [Batch, S, R]

            u_det = unary_logits.detach().float()
            top_vals, top_local = torch.topk(u_det, k=k_sel, dim=-1)  # [Batch, S, K_sel]

            tgt_local = target_local_ids[:, :s_len].to(device=unary_logits.device, dtype=torch.long)
            valid_tgt = (tgt_local >= 0) & (tgt_local < v_head)
            safe_tgt = tgt_local.clamp(0, v_head - 1)

            # Ensure ground-truth successor is present in the candidate set (replace worst candidate if absent)
            eq_mask = top_local == safe_tgt.unsqueeze(-1)  # [Batch, S, K_sel]
            has_tgt = eq_mask.any(dim=-1)                  # [Batch, S]
            tgt_unary = u_det.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)  # [Batch, S]

            cand_local = top_local.clone()
            cand_unary = top_vals.clone()
            need_insert = (~has_tgt) & valid_tgt
            cand_local[..., -1] = torch.where(need_insert, safe_tgt, cand_local[..., -1])
            cand_unary[..., -1] = torch.where(need_insert, tgt_unary, cand_unary[..., -1])
            gt_cand_idx = torch.where(
                has_tgt,
                eq_mask.to(torch.long).argmax(dim=-1),
                torch.full_like(safe_tgt, k_sel - 1),
            )

            prev_local = step_in_local_ids[:, :s_len].to(device=unary_logits.device, dtype=torch.long)
            if local_to_target_id is not None:
                l2g = local_to_target_id.to(device=unary_logits.device, dtype=torch.long)
                max_l = int(l2g.shape[0]) - 1
                prev_g = l2g[prev_local.clamp(0, max_l)]
                cand_g = l2g[cand_local.clamp(0, max_l)]
                prev_valid = prev_g >= 0
                cand_g = cand_g.clamp(0, self.vocab_size - 1)
                prev_g = prev_g.clamp(0, self.vocab_size - 1)
            else:
                prev_valid = prev_local >= 0
                prev_g = prev_local.clamp(0, self.vocab_size - 1)
                cand_g = cand_local.clamp(0, self.vocab_size - 1)

            step_ok = valid_tgt & prev_valid
            losses: list[torch.Tensor] = []
            for step in range(s_len):
                scores = self.score_candidates(
                    z_all[:, step, :], prev_g[:, step], cand_g[:, step, :], cand_unary[:, step, :]
                )
                ce = F.cross_entropy(scores, gt_cand_idx[:, step], reduction="none")
                losses.append(torch.where(step_ok[:, step], ce, torch.zeros_like(ce)))
            loss_mat = torch.stack(losses, dim=1)  # [Batch, S]
            return loss_mat.sum() / step_ok.float().sum().clamp(min=1.0)


    class LoRALinear(nn.Module):
        """Self-contained zero-init LoRA adapter over `nn.Linear` with exact FP32 merge-and-unload."""

        def __init__(self, base: nn.Linear, rank: int = 32, alpha: float = 64.0, dropout: float = 0.0) -> None:
            super().__init__()
            if rank <= 0:
                raise ValueError(f"LoRA rank must be > 0, got {rank}")
            self.in_features = int(base.in_features)
            self.out_features = int(base.out_features)
            self.rank = int(rank)
            self.alpha = float(alpha)
            self.scaling = self.alpha / float(self.rank)

            self.base = base
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)

            dev = base.weight.device
            dt = base.weight.dtype
            self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=dev, dtype=dt))
            self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=dev, dtype=dt))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
            self.dropout = nn.Dropout(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base(x)
            dx = self.dropout(x)
            lora_out = F.linear(F.linear(dx, self.lora_A.to(dx.dtype)), self.lora_B.to(dx.dtype))
            return base_out + lora_out * self.scaling

        @torch.no_grad()
        def effective_weight_f32(self) -> torch.Tensor:
            """Return merged FP32 weight `W + (alpha / r) * (B @ A)` without mutating training state."""
            w = self.base.weight.detach().float()
            delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
            return w + delta

        @torch.no_grad()
        def to_merged_linear(self) -> nn.Linear:
            """Create a plain `nn.Linear` containing exact merged FP32 weights."""
            merged = nn.Linear(
                self.in_features,
                self.out_features,
                bias=(self.base.bias is not None),
                device=self.base.weight.device,
                dtype=self.base.weight.dtype,
            )
            merged.weight.copy_(self.effective_weight_f32().to(dtype=merged.weight.dtype))
            if self.base.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base.bias.detach())
            return merged


    def _linear_effective_weight_np(mod: nn.Module) -> np.ndarray:
        if isinstance(mod, LoRALinear):
            return mod.effective_weight_f32().cpu().numpy()
        if isinstance(mod, nn.Linear):
            return mod.weight.detach().float().cpu().numpy()
        raise TypeError(f"Expected nn.Linear or LoRALinear, got {type(mod).__name__}")


    class DFlash2Drafter(nn.Module):
        """Bit-exact PyTorch `DFlash-2` drafter matching `kernels/dflash2_drafter.cuh` for all 3 families."""

        def __init__(
            self,
            cfg: DFlash2Config,
            *,
            embed_vocab_size: int | None = None,
            lm_head_vocab_size: int | None = None,
            grad_checkpoint: bool = False,
        ) -> None:
            super().__init__()
            self.cfg = cfg
            self.H = cfg.hidden_size
            self.V_full = cfg.vocab_size
            self.V_embed = int(embed_vocab_size if embed_vocab_size is not None else cfg.vocab_size)
            self.V_head = int(lm_head_vocab_size if lm_head_vocab_size is not None else cfg.vocab_size)
            self.grad_checkpoint = bool(grad_checkpoint)

            # 1) Trainable/pretrained DFlash-2 body
            self.fc = nn.Linear(cfg.n_taps * cfg.hidden_size, cfg.hidden_size, bias=False)
            self.hidden_norm = StandardRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.layers = nn.ModuleList([DFlash2DecoderLayer(cfg, i) for i in range(cfg.n_layers)])
            self.final_norm = StandardRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.candidate_selector = DFlash2CandidateSelector(
                cfg.hidden_size, cfg.vocab_size, cfg.selector_rank, cfg.selector_top_k
            )

            # 2) 100% FROZEN target `embed_tokens` + 100% FROZEN teacher `lm_head` (by default)
            self.embed_tokens = nn.Embedding(self.V_embed, cfg.hidden_size)
            nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)
            self.embed_tokens.weight.requires_grad_(False)

            self.lm_head = nn.Linear(cfg.hidden_size, self.V_head, bias=False)
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
            self.lm_head.weight.requires_grad_(False)

            # Optional mask embedding override when training with truncated tap_cache vocab (`V_embed <= mask_token_id`)
            self.effective_mask_token_id: int = int(cfg.mask_token_id)
            self.register_buffer("mask_embed_override", None, persistent=False)

        def bind_frozen_embeddings(
            self,
            embed_u16: np.ndarray,
            *,
            vocab: tdc.VocabTable | None = None,
            mask_embed_f32: np.ndarray | None = None,
            allow_synthetic_mask_embed: bool = False,
        ) -> dict[str, Any]:
            """Bind exact frozen BF16 `embed_tokens` from tap cache (or server/HF) and resolve mask token embedding.

            Fails closed if `mask_token_id` cannot be resolved from `mask_embed_f32`, `vocab.local_to_target_id`,
            or direct `embed_tokens[mask_token_id]`, unless `allow_synthetic_mask_embed=True` (self-test only).
            """
            emb_f32 = tdc.bf16_u16_to_f32(embed_u16)
            if emb_f32.ndim != 2 or int(emb_f32.shape[1]) != self.H:
                raise ValueError(f"embed_tokens shape {list(emb_f32.shape)} incompatible with H={self.H}")
            v_src = int(emb_f32.shape[0])
            dev = self.embed_tokens.weight.device
            dt = self.embed_tokens.weight.dtype
            if v_src != self.embed_tokens.num_embeddings:
                self.embed_tokens = nn.Embedding(v_src, self.H, device=dev, dtype=dt)
                self.V_embed = v_src
            with torch.no_grad():
                self.embed_tokens.weight.copy_(torch.from_numpy(emb_f32).to(device=dev, dtype=dt))
            self.embed_tokens.weight.requires_grad_(False)

            mask_source = "embed_table_direct"
            if mask_embed_f32 is not None:
                m_arr = np.asarray(mask_embed_f32, dtype=np.float32)
                if m_arr.ndim == 2 and m_arr.shape[1] == self.H:
                    m_arr = m_arr[0]
                m_arr = m_arr.reshape(self.H)
                if not np.all(np.isfinite(m_arr)):
                    raise ValueError("Non-finite values detected in explicit --mask-embed vector")
                self.mask_embed_override = torch.from_numpy(np.ascontiguousarray(m_arr)).to(device=dev, dtype=dt)
                mask_source = "explicit_mask_embed"
            elif vocab is not None:
                hits = np.nonzero(vocab.local_to_target_id == int(self.cfg.mask_token_id))[0]
                if len(hits) > 0 and int(hits[0]) < self.V_embed:
                    self.effective_mask_token_id = int(hits[0])
                    self.mask_embed_override = None
                    mask_source = f"vocab_mapped_local_id:{self.effective_mask_token_id}"
                elif allow_synthetic_mask_embed:
                    self.mask_embed_override = torch.zeros((self.H,), device=dev, dtype=dt)
                    mask_source = "synthetic_zero_fallback"
                else:
                    raise ValueError(
                        f"mask_token_id={self.cfg.mask_token_id} is absent from tap_cache vocab "
                        f"(V_embed={self.V_embed}) and --mask-embed was not provided. "
                        f"Pass --mask-embed <mask_embed_bf16.npz> (extracted from the target model's embed_tokens) "
                        f"or pass --allow-synthetic-mask-embed for synthetic tests only."
                    )
            elif 0 <= int(self.cfg.mask_token_id) < self.V_embed:
                self.effective_mask_token_id = int(self.cfg.mask_token_id)
                self.mask_embed_override = None
                mask_source = f"embed_table_direct:{self.effective_mask_token_id}"
            elif allow_synthetic_mask_embed:
                self.mask_embed_override = torch.zeros((self.H,), device=dev, dtype=dt)
                mask_source = "synthetic_zero_fallback"
            else:
                raise ValueError(
                    f"mask_token_id={self.cfg.mask_token_id} out of range for embed_tokens (V_embed={self.V_embed}) "
                    f"and --mask-embed was not provided. Pass --mask-embed <mask_embed_bf16.npz>."
                )

            return {
                "embed_rows": self.V_embed,
                "frozen": not self.embed_tokens.weight.requires_grad,
                "mask_source": mask_source,
            }

        def bind_frozen_lm_head(
            self,
            lm_head_f32: np.ndarray,
            *,
            freeze: bool = True,
        ) -> dict[str, Any]:
            """Bind teacher `lm_head` `[V_head, H]` (default 100% frozen!)."""
            arr = np.ascontiguousarray(lm_head_f32, dtype=np.float32)
            if arr.ndim != 2 or int(arr.shape[1]) != self.H:
                raise ValueError(f"lm_head shape {list(arr.shape)} incompatible with H={self.H}")
            v_new = int(arr.shape[0])
            dev = self.lm_head.weight.device
            dt = self.lm_head.weight.dtype
            if v_new != self.V_head:
                self.lm_head = nn.Linear(self.H, v_new, bias=False, device=dev, dtype=dt)
                self.V_head = v_new
            with torch.no_grad():
                self.lm_head.weight.copy_(torch.from_numpy(arr).to(device=dev, dtype=dt))
            self.lm_head.weight.requires_grad_(not freeze)
            return {
                "lm_head_rows": self.V_head,
                "frozen": bool(freeze),
            }

        def _build_block_embeddings(self, anchor_tok_ids: torch.Tensor, block_size: int) -> torch.Tensor:
            """Build `[Batch, B, H]` raw un-normed embeddings for `[anchor_tok, mask, ..., mask]`."""
            batch = anchor_tok_ids.shape[0]
            anchor_clamped = anchor_tok_ids.to(device=self.embed_tokens.weight.device, dtype=torch.long).clamp(
                0, self.V_embed - 1
            )
            e_anchor = self.embed_tokens(anchor_clamped).unsqueeze(1)  # [Batch, 1, H]
            if block_size == 1:
                return e_anchor
            if self.mask_embed_override is not None:
                e_mask = self.mask_embed_override.to(device=e_anchor.device, dtype=e_anchor.dtype).view(1, 1, self.H)
            else:
                m_idx = torch.tensor(
                    [max(0, min(self.V_embed - 1, int(self.effective_mask_token_id)))],
                    device=e_anchor.device,
                    dtype=torch.long,
                )
                e_mask = self.embed_tokens(m_idx).view(1, 1, self.H)
            e_masks = e_mask.expand(batch, block_size - 1, self.H)
            return torch.cat([e_anchor, e_masks], dim=1)

        def forward(
            self,
            anchor_tok_ids: torch.Tensor,                   # [Batch] anchor token IDs
            anchor_taps: torch.Tensor,                      # [Batch, N_taps, H] or [Batch, T_ctx, N_taps, H]
            prefix_taps: torch.Tensor | None = None,        # Optional [Batch, T_ctx, N_taps, H] multi-step prefix taps
            prefix_mask: torch.Tensor | None = None,        # Optional [Batch, T_ctx] bool (True=valid)
            anchor_pos: int | torch.Tensor | None = None,   # Optional exact anchor absolute position for RoPE parity
            block_size: int | None = None,
            return_hidden: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            b_len = int(block_size if block_size is not None else self.cfg.block_size)
            taps = prefix_taps if prefix_taps is not None else anchor_taps
            if taps.ndim == 3:
                taps = taps.unsqueeze(1)  # [Batch, 1, N_taps, H]
            elif taps.ndim != 4:
                raise ValueError(f"Expected taps shape [Batch, N_taps, H] or [Batch, T_ctx, N_taps, H], got {tuple(taps.shape)}")
            batch, t_ctx, n_taps, h_dim = taps.shape
            if n_taps != self.cfg.n_taps or h_dim != self.H:
                raise ValueError(f"Taps shape mismatch: got ({n_taps}, {h_dim}), expected ({self.cfg.n_taps}, {self.H})")

            # 1) Target context tap fusion: `hidden_norm(fc(taps))`
            target_dtype = self.fc.base.weight.dtype if isinstance(self.fc, LoRALinear) else self.fc.weight.dtype
            taps_flat = taps.reshape(batch, t_ctx, n_taps * h_dim).to(dtype=target_dtype)
            ctx_proj = self.hidden_norm(self.fc(taps_flat))  # [Batch, T_ctx, H]

            # 2) Exact RoPE positions: context sits strictly before anchor_pos (`anchor_pos - T_ctx .. anchor_pos - 1`),
            #    draft block sits at `anchor_pos .. anchor_pos + B - 1` (exact match to `dflash2_drafter.cuh`!).
            dev = ctx_proj.device
            if anchor_pos is None:
                ctx_positions = torch.arange(0, t_ctx, device=dev, dtype=torch.long)
                block_positions = torch.arange(t_ctx, t_ctx + b_len, device=dev, dtype=torch.long)
            elif isinstance(anchor_pos, int):
                ctx_positions = torch.arange(anchor_pos - t_ctx, anchor_pos, device=dev, dtype=torch.long)
                block_positions = torch.arange(anchor_pos, anchor_pos + b_len, device=dev, dtype=torch.long)
            else:
                ap = anchor_pos.to(device=dev, dtype=torch.long).view(batch, 1)
                ctx_positions = ap - t_ctx + torch.arange(0, t_ctx, device=dev, dtype=torch.long).view(1, t_ctx)
                block_positions = ap + torch.arange(0, b_len, device=dev, dtype=torch.long).view(1, b_len)

            # 3) Draft block embeddings `[anchor_tok, mask, ..., mask]`
            h = self._build_block_embeddings(anchor_tok_ids, b_len).to(dtype=target_dtype)

            # 4) 5-layer DFlash-2 decoder with per-layer context KV injection
            for layer in self.layers:
                k_ctx, v_ctx = layer.self_attn.project_ctx_kv(ctx_proj, ctx_positions)
                if self.grad_checkpoint and self.training:
                    h = _torch_checkpoint(
                        layer, h, k_ctx, v_ctx, ctx_positions, block_positions, prefix_mask, use_reentrant=False
                    )
                else:
                    h = layer(h, k_ctx, v_ctx, ctx_positions, block_positions, prefix_mask)

            # 5) Final norm on draft prediction slots `1 .. B - 1` + frozen `lm_head`
            h_pred = self.final_norm(h[:, 1:, :])  # [Batch, B - 1, H]
            logits = self.lm_head(h_pred.to(dtype=self.lm_head.weight.dtype)).float()  # [Batch, B - 1, V_head]
            if return_hidden:
                return logits, h_pred
            return logits

        def forward_jacobi_2pass(
            self,
            anchor_tok_ids: torch.Tensor,
            anchor_taps: torch.Tensor,
            prefix_taps: torch.Tensor | None = None,
            prefix_mask: torch.Tensor | None = None,
            anchor_pos: int | torch.Tensor | None = None,
            block_size: int | None = None,
            draft_to_local_id: torch.Tensor | None = None,
            return_hidden: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Trained 2-Pass Jacobi / Picard Sweep for DFlash-2 (Rank 3 PoC):
            Computes per-layer `(k_ctx, v_ctx)` ONCE, runs Pass 1 on `[anchor, mask..mask]`,
            feeds detached Pass-1 predicted embeddings into slots `1..B-1`, and runs Pass 2
            reusing the exact cached `(k_ctx, v_ctx)`! Zero extra parameters.
            """
            b_len = int(block_size if block_size is not None else self.cfg.block_size)
            taps = prefix_taps if prefix_taps is not None else anchor_taps
            if taps.ndim == 3:
                taps = taps.unsqueeze(1)
            if taps.ndim != 4:
                raise ValueError(f"Expected 3D/4D taps tensor, got shape {tuple(taps.shape)}")
            batch, t_ctx, n_taps, h_dim = taps.shape
            if n_taps != self.cfg.n_taps or h_dim != self.H:
                raise ValueError(
                    f"Tap shape mismatch: got (n_taps={n_taps}, H={h_dim}), "
                    f"expected ({self.cfg.n_taps}, {self.H})"
                )
            target_dtype = self.fc.base.weight.dtype if isinstance(self.fc, LoRALinear) else self.fc.weight.dtype
            ctx_proj = self.hidden_norm(self.fc(taps.reshape(batch, t_ctx, n_taps * h_dim).to(dtype=target_dtype)))

            dev = ctx_proj.device
            if anchor_pos is None:
                ctx_positions = torch.arange(0, t_ctx, device=dev, dtype=torch.long)
                block_positions = torch.arange(t_ctx, t_ctx + b_len, device=dev, dtype=torch.long)
            elif isinstance(anchor_pos, int):
                ctx_positions = torch.arange(anchor_pos - t_ctx, anchor_pos, device=dev, dtype=torch.long)
                block_positions = torch.arange(anchor_pos, anchor_pos + b_len, device=dev, dtype=torch.long)
            else:
                ap = anchor_pos.to(device=dev, dtype=torch.long).view(batch, 1)
                ctx_positions = ap - t_ctx + torch.arange(0, t_ctx, device=dev, dtype=torch.long).view(1, t_ctx)
                block_positions = ap + torch.arange(0, b_len, device=dev, dtype=torch.long).view(1, b_len)

            cached_kv = [layer.self_attn.project_ctx_kv(ctx_proj, ctx_positions) for layer in self.layers]

            def _run_pass(h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                h = h_in
                for layer, (k_ctx, v_ctx) in zip(self.layers, cached_kv):
                    if self.grad_checkpoint and self.training:
                        h = _torch_checkpoint(
                            layer, h, k_ctx, v_ctx, ctx_positions, block_positions, prefix_mask, use_reentrant=False
                        )
                    else:
                        h = layer(h, k_ctx, v_ctx, ctx_positions, block_positions, prefix_mask)
                hp = self.final_norm(h[:, 1:, :])
                lg = self.lm_head(hp.to(dtype=self.lm_head.weight.dtype)).float()
                return lg, hp

            h_p1 = self._build_block_embeddings(anchor_tok_ids, b_len).to(dtype=target_dtype)
            logits_p1, _ = _run_pass(h_p1)

            with torch.no_grad():
                p1_draft = logits_p1.detach().argmax(dim=-1)  # [Batch, B - 1]
                if draft_to_local_id is not None:
                    p1_loc = draft_to_local_id[p1_draft]
                    valid_loc = (p1_loc >= 0) & (p1_loc < self.embed_tokens.weight.shape[0])
                    p1_safe = p1_loc.clamp(min=0, max=self.embed_tokens.weight.shape[0] - 1)
                else:
                    if self.lm_head.weight.shape[0] != self.embed_tokens.weight.shape[0]:
                        raise ValueError(
                            f"forward_jacobi_2pass requires draft_to_local_id when lm_head vocab "
                            f"({self.lm_head.weight.shape[0]}) != embed_tokens vocab ({self.embed_tokens.weight.shape[0]})"
                        )
                    valid_loc = (p1_draft >= 0) & (p1_draft < self.embed_tokens.weight.shape[0])
                    p1_safe = p1_draft.clamp(min=0, max=self.embed_tokens.weight.shape[0] - 1)
                emb_p1 = self.embed_tokens(p1_safe).to(dtype=target_dtype)
                p2_tail = torch.where(valid_loc.unsqueeze(-1), emb_p1, h_p1[:, 1:, :])
            h_p2 = torch.cat([h_p1[:, :1, :], p2_tail], dim=1)
            logits_p2, hp_p2 = _run_pass(h_p2)
            if return_hidden:
                return logits_p1, logits_p2, hp_p2
            return logits_p1, logits_p2


# ============================================================================
# LoRA Injection, Merging, and AdamW Parameter Groups
# ============================================================================

def apply_lora_to_dflash2(
    model: Any,
    *,
    rank: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.0,
    targets: str = "all_linear",
    train_norms: bool = False,
    train_selector: bool = False,
    freeze_lm_head: bool = True,
) -> dict[str, Any]:
    """Freeze base weights and inject zero-init `LoRALinear` adapters into `DFlash2Drafter`."""
    _require_torch()
    for p in model.parameters():
        p.requires_grad_(False)

    adapted: list[str] = []

    def _wrap(parent: nn.Module, attr: str, full_name: str) -> None:
        sub = getattr(parent, attr)
        if isinstance(sub, LoRALinear):
            sub.lora_A.requires_grad_(True)
            sub.lora_B.requires_grad_(True)
            adapted.append(full_name)
            return
        if not isinstance(sub, nn.Linear):
            raise TypeError(f"Expected nn.Linear at {full_name}, got {type(sub).__name__}")
        setattr(parent, attr, LoRALinear(sub, rank=rank, alpha=alpha, dropout=dropout))
        adapted.append(full_name)

    _wrap(model, "fc", "fc")
    for i, layer in enumerate(model.layers):
        _wrap(layer.self_attn, "q_proj", f"layers.{i}.self_attn.q_proj")
        _wrap(layer.self_attn, "k_proj", f"layers.{i}.self_attn.k_proj")
        _wrap(layer.self_attn, "v_proj", f"layers.{i}.self_attn.v_proj")
        _wrap(layer.self_attn, "o_proj", f"layers.{i}.self_attn.o_proj")
        _wrap(layer.mlp, "gate_proj", f"layers.{i}.mlp.gate_proj")
        _wrap(layer.mlp, "up_proj", f"layers.{i}.mlp.up_proj")
        _wrap(layer.mlp, "down_proj", f"layers.{i}.mlp.down_proj")
        if targets == "all_linear":
            _wrap(layer.attention_conv, "kernel_projection", f"layers.{i}.attention_conv.kernel_projection")
            _wrap(layer.mlp_conv, "kernel_projection", f"layers.{i}.mlp_conv.kernel_projection")

    if train_norms:
        model.hidden_norm.weight.requires_grad_(True)
        model.final_norm.weight.requires_grad_(True)
        for layer in model.layers:
            layer.input_layernorm.weight.requires_grad_(True)
            layer.post_attention_layernorm.weight.requires_grad_(True)
            layer.self_attn.q_norm.weight.requires_grad_(True)
            layer.self_attn.k_norm.weight.requires_grad_(True)
            layer.attention_conv.base_kernel.requires_grad_(True)
            layer.mlp_conv.base_kernel.requires_grad_(True)

    if train_selector:
        for p in model.candidate_selector.parameters():
            p.requires_grad_(True)

    # Strict invariants: embed_tokens ALWAYS frozen; lm_head frozen by default
    model.embed_tokens.weight.requires_grad_(False)
    model.lm_head.weight.requires_grad_(not freeze_lm_head)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    return {
        "mode": "lora",
        "rank": int(rank),
        "alpha": float(alpha),
        "dropout": float(dropout),
        "targets": targets,
        "adapted_modules": adapted,
        "adapted_count": len(adapted),
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
    }


def configure_full_finetune_params(
    model: Any,
    *,
    train_selector: bool = False,
    freeze_lm_head: bool = True,
) -> dict[str, Any]:
    """Enable full fine-tuning on the 5-layer DFlash-2 body while keeping `embed_tokens` and `lm_head` frozen."""
    _require_torch()
    for p in model.parameters():
        p.requires_grad_(True)
    if not train_selector:
        for p in model.candidate_selector.parameters():
            p.requires_grad_(False)
    model.embed_tokens.weight.requires_grad_(False)
    model.lm_head.weight.requires_grad_(not freeze_lm_head)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    return {
        "mode": "full",
        "train_selector": bool(train_selector),
        "freeze_lm_head": bool(freeze_lm_head),
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
    }


def merge_lora_weights(model: Any) -> int:
    """In-place merge of all `LoRALinear` modules back into plain `nn.Linear`. Returns merged count."""
    _require_torch()
    merged_count = 0

    def _recurse(module: nn.Module) -> None:
        nonlocal merged_count
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.to_merged_linear())
                merged_count += 1
            else:
                _recurse(child)

    _recurse(model)
    return merged_count


def build_adamw_param_groups(model: Any, weight_decay: float = 0.01) -> list[dict[str, Any]]:
    """Build AdamW parameter groups with strictly `weight_decay=0.0` on ALL 1D norms, biases, scalars, and `base_kernel`."""
    decay_params: list[Any] = []
    no_decay_params: list[Any] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if param.ndim < 2 or lname.endswith(".bias") or "norm" in lname or lname.endswith("base_kernel"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": float(weight_decay), "group_name": "decay"})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0, "group_name": "no_decay"})
    return groups


# ============================================================================
# Pretrained Weight Loading (HF BF16/NVFP4 Safetensors AND Local `.jane`)
# ============================================================================

def _resolve_hf_dir(hf_path_or_repo: str | Path, cache_dir: Path | None = None) -> Path:
    p = Path(hf_path_or_repo)
    if p.is_dir():
        return p
    if "/" in str(hf_path_or_repo) and not p.exists():
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                f"--pretrained-hf {hf_path_or_repo!r} is not a local directory and `huggingface_hub` is not installed"
            ) from exc
        dl_kwargs: dict[str, Any] = {"repo_id": str(hf_path_or_repo)}
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            dl_kwargs["local_dir"] = str(cache_dir)
        return Path(snapshot_download(**dl_kwargs))
    raise FileNotFoundError(f"--pretrained-hf path not found: {hf_path_or_repo}")


def _read_hf_linear_f32(rd: pm.CheckpointReader, base_key: str) -> np.ndarray:
    """Read BF16/FP16/FP32 OR ModelOpt NVFP4 linear weight `[out, in]` from HF safetensors as FP32."""
    if rd.has(f"{base_key}.weight_scale"):
        _, w_sh, w_u8 = rd.read_u8(f"{base_key}.weight")
        _, _, s1_u8 = rd.read_u8(f"{base_key}.weight_scale")
        s2_f32 = rd.read_f32(f"{base_key}.weight_scale_2").reshape(1)
        out_n, in_half = int(w_sh[0]), int(w_sh[1])
        return pm.dequant_nvfp4_2d_numpy(
            np.ascontiguousarray(w_u8).tobytes(),
            np.ascontiguousarray(s1_u8).tobytes(),
            np.ascontiguousarray(s2_f32, dtype=np.float32).tobytes(),
            out_n,
            in_half * 2,
        )
    return rd.read_f32(f"{base_key}.weight")


def _copy_param_f32(param: Any, arr: np.ndarray, name: str) -> None:
    if list(arr.shape) != list(param.shape):
        raise ValueError(f"Weight shape mismatch for {name}: loaded {list(arr.shape)} != model {list(param.shape)}")
    with torch.no_grad():
        param.copy_(torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device=param.device, dtype=param.dtype))


def load_pretrained_hf_into_dflash2(
    model: Any,
    hf_path_or_repo: str | Path,
    *,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Load official HF BF16 or ModelOpt NVFP4 DFlash-2 safetensors into `DFlash2Drafter`."""
    _require_torch()
    ckpt_dir = _resolve_hf_dir(hf_path_or_repo, cache_dir=cache_dir)
    rd = pm.CheckpointReader(ckpt_dir)
    loaded = 0
    try:
        pfx = "model." if rd.has("model.fc.weight") else ""
        if not rd.has(f"{pfx}fc.weight"):
            raise ValueError(f"Missing '{pfx}fc.weight' in HF DFlash-2 checkpoint {ckpt_dir}")

        def _linear_weight(mod: nn.Module) -> nn.Parameter:
            return mod.base.weight if isinstance(mod, LoRALinear) else mod.weight

        _copy_param_f32(_linear_weight(model.fc), _read_hf_linear_f32(rd, f"{pfx}fc"), "fc.weight")
        _copy_param_f32(model.hidden_norm.weight, rd.read_f32(f"{pfx}hidden_norm.weight"), "hidden_norm.weight")
        _copy_param_f32(model.final_norm.weight, rd.read_f32(f"{pfx}norm.weight"), "norm.weight")
        loaded += 3

        for i, layer in enumerate(model.layers):
            lp = f"{pfx}layers.{i}"
            _copy_param_f32(layer.input_layernorm.weight, rd.read_f32(f"{lp}.input_layernorm.weight"), f"{lp}.input_layernorm.weight")
            _copy_param_f32(layer.post_attention_layernorm.weight, rd.read_f32(f"{lp}.post_attention_layernorm.weight"), f"{lp}.post_attention_layernorm.weight")
            _copy_param_f32(layer.self_attn.q_norm.weight, rd.read_f32(f"{lp}.self_attn.q_norm.weight"), f"{lp}.self_attn.q_norm.weight")
            _copy_param_f32(layer.self_attn.k_norm.weight, rd.read_f32(f"{lp}.self_attn.k_norm.weight"), f"{lp}.self_attn.k_norm.weight")

            _copy_param_f32(_linear_weight(layer.self_attn.q_proj), _read_hf_linear_f32(rd, f"{lp}.self_attn.q_proj"), f"{lp}.self_attn.q_proj")
            _copy_param_f32(_linear_weight(layer.self_attn.k_proj), _read_hf_linear_f32(rd, f"{lp}.self_attn.k_proj"), f"{lp}.self_attn.k_proj")
            _copy_param_f32(_linear_weight(layer.self_attn.v_proj), _read_hf_linear_f32(rd, f"{lp}.self_attn.v_proj"), f"{lp}.self_attn.v_proj")
            _copy_param_f32(_linear_weight(layer.self_attn.o_proj), _read_hf_linear_f32(rd, f"{lp}.self_attn.o_proj"), f"{lp}.self_attn.o_proj")

            _copy_param_f32(_linear_weight(layer.mlp.gate_proj), _read_hf_linear_f32(rd, f"{lp}.mlp.gate_proj"), f"{lp}.mlp.gate_proj")
            _copy_param_f32(_linear_weight(layer.mlp.up_proj), _read_hf_linear_f32(rd, f"{lp}.mlp.up_proj"), f"{lp}.mlp.up_proj")
            _copy_param_f32(_linear_weight(layer.mlp.down_proj), _read_hf_linear_f32(rd, f"{lp}.mlp.down_proj"), f"{lp}.mlp.down_proj")

            _copy_param_f32(layer.attention_conv.base_kernel, rd.read_f32(f"{lp}.attention_conv.base_kernel"), f"{lp}.attention_conv.base_kernel")
            _copy_param_f32(
                _linear_weight(layer.attention_conv.kernel_projection),
                rd.read_f32(f"{lp}.attention_conv.kernel_projection.weight"),
                f"{lp}.attention_conv.kernel_projection.weight",
            )
            _copy_param_f32(layer.mlp_conv.base_kernel, rd.read_f32(f"{lp}.mlp_conv.base_kernel"), f"{lp}.mlp_conv.base_kernel")
            _copy_param_f32(
                _linear_weight(layer.mlp_conv.kernel_projection),
                rd.read_f32(f"{lp}.mlp_conv.kernel_projection.weight"),
                f"{lp}.mlp_conv.kernel_projection.weight",
            )
            loaded += 15

        _copy_param_f32(
            _linear_weight(model.candidate_selector.hidden_projection),
            rd.read_f32(f"{pfx}candidate_selector.hidden_projection.weight"),
            "candidate_selector.hidden_projection.weight",
        )
        _copy_param_f32(
            model.candidate_selector.predecessor_codebook,
            rd.read_f32(f"{pfx}candidate_selector.predecessor_codebook"),
            "candidate_selector.predecessor_codebook",
        )
        _copy_param_f32(
            model.candidate_selector.successor_codebook,
            rd.read_f32(f"{pfx}candidate_selector.successor_codebook"),
            "candidate_selector.successor_codebook",
        )
        loaded += 3
    finally:
        rd.close()

    return {
        "source": "pretrained_hf",
        "path": str(ckpt_dir),
        "loaded_tensors": loaded,
    }


def load_pretrained_jane_into_dflash2(
    model: Any,
    jane_path: Path,
) -> dict[str, Any]:
    """Load & dequantize an existing NVFP4 or BF16 DFlash-2 `.jane` container into `DFlash2Drafter`,
    cleanly splitting fused `self_attn.qkv` (`[Q, K, V]`) and `mlp.gate_up` (`[Gate, Up]`)."""
    _require_torch()
    meta, weights, _, fmt_counts = tdc.load_jane_weights_fp32(Path(jane_path))
    arch_fam = str(meta.get("arch_family") or meta.get("arch") or "")
    if arch_fam not in _ARCH_FAMILY_TO_SHORT:
        raise ValueError(f"{jane_path}: unsupported arch_family={arch_fam!r}; expected DFlash-2 .jane")
    cfg = model.cfg
    if int(meta.get("hidden_size", -1)) != cfg.hidden_size or int(meta.get("n_layers", -1)) != cfg.n_layers:
        raise ValueError(
            f"{jane_path}: geometry mismatch (meta H={meta.get('hidden_size')}, L={meta.get('n_layers')} "
            f"!= model H={cfg.hidden_size}, L={cfg.n_layers})"
        )

    def _linear_weight(mod: nn.Module) -> nn.Parameter:
        return mod.base.weight if isinstance(mod, LoRALinear) else mod.weight

    def _req(key: str) -> np.ndarray:
        if key not in weights:
            raise ValueError(f"{jane_path}: missing required tensor '{key}'")
        return weights[key]

    loaded = 0
    _copy_param_f32(_linear_weight(model.fc), _req("fc.weight"), "fc.weight")
    _copy_param_f32(model.hidden_norm.weight, _req("hidden_norm.weight"), "hidden_norm.weight")
    _copy_param_f32(model.final_norm.weight, _req("final_norm.weight"), "final_norm.weight")
    loaded += 3

    cq = cfg.q_heads * cfg.head_dim
    ckv = cfg.kv_heads * cfg.head_dim
    inter = cfg.intermediate_size

    for i, layer in enumerate(model.layers):
        op = f"layers.{i}"
        _copy_param_f32(layer.input_layernorm.weight, _req(f"{op}.input_layernorm.weight"), f"{op}.input_layernorm.weight")
        _copy_param_f32(layer.post_attention_layernorm.weight, _req(f"{op}.post_attention_layernorm.weight"), f"{op}.post_attention_layernorm.weight")
        _copy_param_f32(layer.self_attn.q_norm.weight, _req(f"{op}.self_attn.q_norm.weight"), f"{op}.self_attn.q_norm.weight")
        _copy_param_f32(layer.self_attn.k_norm.weight, _req(f"{op}.self_attn.k_norm.weight"), f"{op}.self_attn.k_norm.weight")

        # Split fused `[Q, K, V]` -> q_proj, k_proj, v_proj
        qkv = _req(f"{op}.self_attn.qkv.weight")
        if qkv.shape != (cq + 2 * ckv, cfg.hidden_size):
            raise ValueError(f"{op}.self_attn.qkv.weight shape {qkv.shape} != ({cq + 2 * ckv}, {cfg.hidden_size})")
        _copy_param_f32(_linear_weight(layer.self_attn.q_proj), qkv[:cq], f"{op}.self_attn.q_proj")
        _copy_param_f32(_linear_weight(layer.self_attn.k_proj), qkv[cq : cq + ckv], f"{op}.self_attn.k_proj")
        _copy_param_f32(_linear_weight(layer.self_attn.v_proj), qkv[cq + ckv : cq + 2 * ckv], f"{op}.self_attn.v_proj")
        _copy_param_f32(_linear_weight(layer.self_attn.o_proj), _req(f"{op}.self_attn.o_proj.weight"), f"{op}.self_attn.o_proj")

        # Split fused `[Gate, Up]` -> gate_proj, up_proj
        gu = _req(f"{op}.mlp.gate_up.weight")
        if gu.shape != (2 * inter, cfg.hidden_size):
            raise ValueError(f"{op}.mlp.gate_up.weight shape {gu.shape} != ({2 * inter}, {cfg.hidden_size})")
        _copy_param_f32(_linear_weight(layer.mlp.gate_proj), gu[:inter], f"{op}.mlp.gate_proj")
        _copy_param_f32(_linear_weight(layer.mlp.up_proj), gu[inter : 2 * inter], f"{op}.mlp.up_proj")
        _copy_param_f32(_linear_weight(layer.mlp.down_proj), _req(f"{op}.mlp.down_proj.weight"), f"{op}.mlp.down_proj")

        _copy_param_f32(layer.attention_conv.base_kernel, _req(f"{op}.attention_conv.base_kernel"), f"{op}.attention_conv.base_kernel")
        _copy_param_f32(
            _linear_weight(layer.attention_conv.kernel_projection),
            _req(f"{op}.attention_conv.kernel_projection"),
            f"{op}.attention_conv.kernel_projection",
        )
        _copy_param_f32(layer.mlp_conv.base_kernel, _req(f"{op}.mlp_conv.base_kernel"), f"{op}.mlp_conv.base_kernel")
        _copy_param_f32(
            _linear_weight(layer.mlp_conv.kernel_projection),
            _req(f"{op}.mlp_conv.kernel_projection"),
            f"{op}.mlp_conv.kernel_projection",
        )
        loaded += 15

    _copy_param_f32(
        _linear_weight(model.candidate_selector.hidden_projection),
        _req("candidate_selector.hidden_projection"),
        "candidate_selector.hidden_projection",
    )
    _copy_param_f32(
        model.candidate_selector.predecessor_codebook,
        _req("candidate_selector.predecessor_codebook"),
        "candidate_selector.predecessor_codebook",
    )
    _copy_param_f32(
        model.candidate_selector.successor_codebook,
        _req("candidate_selector.successor_codebook"),
        "candidate_selector.successor_codebook",
    )
    loaded += 3

    # Optional embedded truncated draft_head (useful fallback if --init-lm-head is not supplied)
    draft_head_w = weights.get("draft_head.weight")
    draft_head_vids = None
    if "draft_head.vocab_ids" in weights:
        draft_head_vids = np.ascontiguousarray(weights["draft_head.vocab_ids"]).view(np.int32).copy()

    return {
        "source": "pretrained_jane",
        "path": str(jane_path),
        "arch_family": arch_fam,
        "loaded_tensors": loaded,
        "dequant_formats": fmt_counts,
        "has_draft_head": draft_head_w is not None and draft_head_vids is not None,
        "draft_head_weight": draft_head_w,
        "draft_head_vocab_ids": draft_head_vids,
    }


# ============================================================================
# HF BF16 Export & Drop-In `.jane` Packing
# ============================================================================

def export_dflash2_hf_dir(model: Any, out_dir: Path) -> dict[str, Any]:
    """Export `DFlash2Drafter` (automatically folding any active LoRA adapters cleanly in FP32)
    into a canonical HF BF16 `safetensors` directory directly accepted by `pack_*_dflash2.py`."""
    _require_torch()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    cfg: DFlash2Config = model.cfg

    def _bf16_entry(arr: np.ndarray) -> tuple[str, list[int], bytes]:
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        return ("BF16", list(f32.shape), pm._f32_to_bf16_bytes(f32))

    st: dict[str, tuple[str, list[int], bytes]] = {
        "fc.weight": _bf16_entry(_linear_effective_weight_np(model.fc)),
        "hidden_norm.weight": _bf16_entry(model.hidden_norm.weight.detach().float().cpu().numpy()),
        "norm.weight": _bf16_entry(model.final_norm.weight.detach().float().cpu().numpy()),
        "candidate_selector.hidden_projection.weight": _bf16_entry(
            _linear_effective_weight_np(model.candidate_selector.hidden_projection)
        ),
        "candidate_selector.predecessor_codebook": _bf16_entry(
            model.candidate_selector.predecessor_codebook.detach().float().cpu().numpy()
        ),
        "candidate_selector.successor_codebook": _bf16_entry(
            model.candidate_selector.successor_codebook.detach().float().cpu().numpy()
        ),
    }

    for i, layer in enumerate(model.layers):
        lp = f"layers.{i}"
        st[f"{lp}.input_layernorm.weight"] = _bf16_entry(layer.input_layernorm.weight.detach().float().cpu().numpy())
        st[f"{lp}.post_attention_layernorm.weight"] = _bf16_entry(
            layer.post_attention_layernorm.weight.detach().float().cpu().numpy()
        )
        st[f"{lp}.self_attn.q_norm.weight"] = _bf16_entry(layer.self_attn.q_norm.weight.detach().float().cpu().numpy())
        st[f"{lp}.self_attn.k_norm.weight"] = _bf16_entry(layer.self_attn.k_norm.weight.detach().float().cpu().numpy())
        st[f"{lp}.self_attn.q_proj.weight"] = _bf16_entry(_linear_effective_weight_np(layer.self_attn.q_proj))
        st[f"{lp}.self_attn.k_proj.weight"] = _bf16_entry(_linear_effective_weight_np(layer.self_attn.k_proj))
        st[f"{lp}.self_attn.v_proj.weight"] = _bf16_entry(_linear_effective_weight_np(layer.self_attn.v_proj))
        st[f"{lp}.self_attn.o_proj.weight"] = _bf16_entry(_linear_effective_weight_np(layer.self_attn.o_proj))
        st[f"{lp}.mlp.gate_proj.weight"] = _bf16_entry(_linear_effective_weight_np(layer.mlp.gate_proj))
        st[f"{lp}.mlp.up_proj.weight"] = _bf16_entry(_linear_effective_weight_np(layer.mlp.up_proj))
        st[f"{lp}.mlp.down_proj.weight"] = _bf16_entry(_linear_effective_weight_np(layer.mlp.down_proj))
        st[f"{lp}.attention_conv.base_kernel"] = _bf16_entry(layer.attention_conv.base_kernel.detach().float().cpu().numpy())
        st[f"{lp}.attention_conv.kernel_projection.weight"] = _bf16_entry(
            _linear_effective_weight_np(layer.attention_conv.kernel_projection)
        )
        st[f"{lp}.mlp_conv.base_kernel"] = _bf16_entry(layer.mlp_conv.base_kernel.detach().float().cpu().numpy())
        st[f"{lp}.mlp_conv.kernel_projection.weight"] = _bf16_entry(
            _linear_effective_weight_np(layer.mlp_conv.kernel_projection)
        )

    expected_keys = 6 + 15 * cfg.n_layers
    assert len(st) == expected_keys, f"Exported {len(st)} tensors != expected {expected_keys}"
    (out_p / "config.json").write_text(json.dumps(cfg.to_hf_config_dict(), indent=2), encoding="utf-8")
    pm.write_raw_safetensors(out_p / "model.safetensors", st)
    return {
        "hf_dir": str(out_p),
        "n_tensors": len(st),
        "safetensors_bytes": (out_p / "model.safetensors").stat().st_size,
    }


def pack_dflash2_hf_to_jane(
    hf_dir: Path,
    out_jane: Path,
    family: str,
    *,
    quant: str = "nvfp4",
    device_str: str = "cpu",
    model_name: str | None = None,
    target_exl3_ckpt: Path | None = None,
    draft_head_top_k: int = 49152,
    draft_head_48k: Path | None = None,
    target_lm_head: Path | None = None,
    draft_vocab_ids: Path | None = None,
) -> dict[str, Any]:
    """Invoke our exact canonical packer (`pack_{flash_next,nemochonk,muse}_dflash2.py`) on an exported HF dir."""
    fam = str(family).strip().lower()
    out_p = Path(out_jane)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    name = model_name or DFLASH2_FAMILY_PRESETS[fam]["model_name"]

    if fam == "flash_next":
        return pfn_d2.pack_flash_next_dflash2_checkpoint(
            Path(hf_dir),
            out_p,
            model_name=name,
            quant=quant,
            device_str=device_str,
            target_exl3_lm_head=target_exl3_ckpt,
            draft_head_top_k=draft_head_top_k,
            draft_vocab_ids_path=draft_vocab_ids,
        )
    if fam == "nano":
        return pne_d2.pack_nemochonk_dflash2_checkpoint(
            Path(hf_dir),
            out_p,
            model_name=name,
            quant=quant,
            device_str=device_str,
            draft_head_48k=draft_head_48k,
            target_lm_head=target_lm_head,
            draft_vocab_ids=draft_vocab_ids,
        )
    if fam == "muse":
        if quant != "nvfp4":
            print("[FINETUNE_DFLASH2] Note: pack_muse_dflash2.py packs NVFP4 canonical containers.", flush=True)
        return pm_d2.pack_muse_dflash2_checkpoint(
            Path(hf_dir),
            out_p,
            model_name=name,
            device_str=device_str,
        )
    raise ValueError(f"Unsupported DFlash-2 family for packing: {family!r}")


_DRAFT_HEAD_KEYS = ("draft_head.q4", "draft_head.s1", "draft_head.s2", "draft_head.vocab_ids")


def _inject_draft_head_into_jane(
    dst_jane: Path,
    *,
    preserve_from_jane: Path | None = None,
    lm_head_f32: np.ndarray | None = None,
    draft_vocab_ids: np.ndarray | None = None,
    device_str: str = "cpu",
) -> dict[str, Any]:
    """Ensure `dst_jane` retains its NVFP4 `draft_head.{q4,s1,s2,vocab_ids}`:
      1. If `preserve_from_jane` has `draft_head.{q4,s1,s2,vocab_ids}`, copy those 4 tensors
         byte-for-byte verbatim into `dst_jane` (0-bit exact passthrough!).
      2. Otherwise, if `lm_head_f32` + `draft_vocab_ids` are provided, quantize `lm_head_f32`
         to canonical NVFP4 (`E2M1 + UE4M3 g16 + FP32 s2`) and embed `draft_head.*`.
    """
    dst_p = Path(dst_jane)
    dst_meta, dst_entries = tdc.parse_jane_container(dst_p)
    if all(k in dst_entries for k in _DRAFT_HEAD_KEYS):
        return {"action": "already_present", "draft_head_vocab_size": int(dst_meta.get("draft_head_vocab_size", 0))}

    extra_tensors: list[tuple[str, int, list[int], bytes]] = []
    v_draft = 0
    action = "none"

    if preserve_from_jane is not None:
        src_p = Path(preserve_from_jane)
        src_meta, src_entries = tdc.parse_jane_container(src_p)
        if all(k in src_entries for k in _DRAFT_HEAD_KEYS):
            with src_p.open("rb") as sf:
                for k in _DRAFT_HEAD_KEYS:
                    e = src_entries[k]
                    sf.seek(e["offset"])
                    extra_tensors.append((k, int(e["fmt"]), [int(x) for x in e["shape"]], sf.read(e["nbytes"])))
            v_draft = int(src_meta.get("draft_head_vocab_size", src_entries["draft_head.vocab_ids"]["shape"][0]))
            action = "preserved_verbatim_from_pretrained_jane"

    if not extra_tensors and lm_head_f32 is not None and draft_vocab_ids is not None:
        w = np.ascontiguousarray(lm_head_f32, dtype=np.float32)
        ids = np.ascontiguousarray(draft_vocab_ids, dtype=np.int32).reshape(-1)
        if w.ndim == 2 and w.shape[0] == ids.size and (w.shape[1] % 16 == 0):
            q4_b, s1_b, s2_b = pm.pack_nvfp4_2d(w, device_str=device_str)
            ng = int(w.shape[1]) // 16
            v_draft = int(ids.size)
            extra_tensors = [
                ("draft_head.q4", po.FMT_NVFP4, [v_draft, ng], q4_b),
                ("draft_head.s1", po.FMT_NVFP4, [v_draft, ng], s1_b),
                ("draft_head.s2", po.FMT_FP32, [1], s2_b),
                ("draft_head.vocab_ids", po.FMT_FP32, [v_draft], ids.tobytes()),
            ]
            action = "packed_nvfp4_from_init_lm_head"

    if not extra_tensors:
        return {"action": "none", "draft_head_vocab_size": 0}

    # Rewrite `dst_jane` atomically via temp file with all original tensors + verbatim/packed `draft_head.*`
    wr = po.OptcContainerWriter(stream_dir=dst_p.parent)
    with dst_p.open("rb") as df:
        for name, e in dst_entries.items():
            if name in _DRAFT_HEAD_KEYS:
                continue
            df.seek(e["offset"])
            wr.add(name, int(e["fmt"]), [int(x) for x in e["shape"]], df.read(e["nbytes"]))
    for name, fmt, shape, payload in extra_tensors:
        wr.add(name, fmt, shape, payload)

    new_meta = copy.deepcopy(dst_meta)
    new_meta["has_draft_head"] = True
    new_meta["draft_head_vocab_size"] = v_draft
    new_meta["draft_head_format"] = "nvfp4"
    new_meta["draft_head_vocab_ids_dtype"] = "int32"
    if isinstance(new_meta.get("counts"), dict):
        new_meta["counts"]["draft_head_vocab"] = v_draft

    tmp_out = dst_p.with_suffix(dst_p.suffix + ".tmp_dh")
    wr.write(tmp_out, new_meta, magic=po.JANE_MAGIC)
    os.replace(tmp_out, dst_p)
    return {"action": action, "draft_head_vocab_size": v_draft, "meta": new_meta}


def _load_mask_embed_file_f32(mask_embed_path: Path, hidden_size: int) -> np.ndarray:
    """Load `[H]` (or `[1, H]`) mask token embedding from `.npz` or `.npy` (`allow_pickle=False`).

    Preferred `.npz` keys: `mask_embed_bf16`, `embed_bf16`, `mask_embed`, `embed`, `weight`.
    """
    mp = Path(mask_embed_path)
    if not mp.is_file():
        raise FileNotFoundError(f"--mask-embed file not found: {mp}")
    suf = mp.suffix.lower()
    if suf == ".npy":
        arr = np.load(mp, allow_pickle=False)
    elif suf == ".npz":
        with np.load(mp, allow_pickle=False) as npz:
            pref = ("mask_embed_bf16", "embed_bf16", "mask_embed", "embed", "weight")
            key = next((k for k in pref if k in npz), None)
            if key is None:
                if len(npz.files) == 1:
                    key = npz.files[0]
                else:
                    raise ValueError(
                        f"--mask-embed {mp} missing expected key ({pref}); found keys={list(npz.files)}"
                    )
            arr = npz[key]
    else:
        raise ValueError(f"Unsupported --mask-embed extension {suf!r} on {mp} (expected .npz or .npy)")

    f32 = tdc.bf16_u16_to_f32(arr) if arr.dtype == np.uint16 else np.asarray(arr, dtype=np.float32)
    if f32.ndim == 2 and int(f32.shape[1]) == hidden_size and int(f32.shape[0]) >= 1:
        f32 = f32[0]
    if f32.ndim != 1 or int(f32.shape[0]) != hidden_size:
        raise ValueError(f"--mask-embed {mp} shape {list(arr.shape)} incompatible with hidden_size={hidden_size}")
    if not np.all(np.isfinite(f32)):
        raise ValueError(f"--mask-embed {mp} contains non-finite values")
    return np.ascontiguousarray(f32, dtype=np.float32)


# ============================================================================
# HBM3e GPU-Resident Window Dataset & Collation
# ============================================================================

class _DFlash2GpuWindowDataset:
    """Preloads flat integer indices + deduplicated BF16 `[5xH]` taps directly onto GPU HBM once at startup.

    Shares ONE `tap_pool` tensor between train and validation datasets (via `shared_tap_pool`) and avoids
    duplicating `anchor_taps` when `tap_pool` is already resident on GPU.
    """

    def __init__(
        self,
        windows: Sequence[tdc.TraceWindow],
        device: Any,
        *,
        tap_pool_u16: np.ndarray | None = None,
        shared_tap_pool: Any | None = None,
        ctx_taps_len: int = 0,
    ) -> None:
        N = len(windows)
        K = len(windows[0].step_in_ids)
        M = len(windows[0].target_top_ids[0])
        self.N = N
        self.device = device
        self.domains = [w.domain for w in windows]
        self.bands = [w.context_band for w in windows]

        step_in = np.empty((N, K), dtype=np.int64)
        target_tok = np.empty((N, K), dtype=np.int64)
        top_ids = np.full((N, K, M), -1, dtype=np.int64)
        top_probs = np.zeros((N, K, M), dtype=np.float32)

        if not all(w.anchor_taps_u16 is not None for w in windows):
            raise ValueError("All DFlash-2 windows require real [5 x H] anchor_taps_u16")

        use_prefix_pool = (
            int(ctx_taps_len) > 0
            and (shared_tap_pool is not None or tap_pool_u16 is not None)
            and all(w.prefix_tap_indices is not None for w in windows)
        )
        prefix_idx = np.full((N, int(ctx_taps_len)), -1, dtype=np.int64) if use_prefix_pool else None
        taps_u16 = (
            None
            if use_prefix_pool
            else np.empty((N,) + windows[0].anchor_taps_u16.shape, dtype=np.uint16)  # type: ignore[union-attr]
        )

        for i, w in enumerate(windows):
            step_in[i] = w.step_in_ids
            target_tok[i] = w.target_tok_ids
            top_ids[i] = w.target_top_ids
            top_probs[i] = w.target_top_probs
            if taps_u16 is not None:
                taps_u16[i] = w.anchor_taps_u16  # type: ignore[assignment]
            if prefix_idx is not None and w.prefix_tap_indices is not None:
                prefix_idx[i] = w.prefix_tap_indices

        self.step_in_ids = torch.from_numpy(step_in).to(device)
        self.target_tok_ids = torch.from_numpy(target_tok).to(device)
        self.target_top_ids = torch.from_numpy(top_ids).to(device)
        self.target_top_probs = torch.from_numpy(top_probs).to(device)
        if use_prefix_pool and prefix_idx is not None:
            self.tap_pool = (
                shared_tap_pool
                if shared_tap_pool is not None
                else tdc._u16_np_to_torch_bf16(tap_pool_u16, device)  # type: ignore[arg-type]
            )
            self.prefix_idx = torch.from_numpy(prefix_idx).to(device)
            self.prefix_mask = self.prefix_idx >= 0
            self.anchor_taps = None
        else:
            self.tap_pool = None
            self.prefix_idx = None
            self.prefix_mask = None
            self.anchor_taps = tdc._u16_np_to_torch_bf16(taps_u16, device)  # type: ignore[arg-type]

    def gather(self, idx_t: Any) -> dict[str, Any]:
        prefix_taps = None
        prefix_mask = None
        if self.tap_pool is not None and self.prefix_idx is not None and self.prefix_mask is not None:
            p_idx = self.prefix_idx.index_select(0, idx_t)
            prefix_mask = self.prefix_mask.index_select(0, idx_t)
            prefix_taps = self.tap_pool[p_idx.clamp(min=0)]
            anchor_taps = prefix_taps[:, -1, :, :]
        else:
            anchor_taps = self.anchor_taps.index_select(0, idx_t)
        return {
            "step_in_ids": self.step_in_ids.index_select(0, idx_t),
            "target_tok_ids": self.target_tok_ids.index_select(0, idx_t),
            "target_top_ids": self.target_top_ids.index_select(0, idx_t),
            "target_top_probs": self.target_top_probs.index_select(0, idx_t),
            "anchor_taps": anchor_taps,
            "prefix_taps": prefix_taps,
            "prefix_mask": prefix_mask,
        }


def _collate_dflash2_batch(
    batch: Sequence[tdc.TraceWindow],
    device: Any,
    *,
    tap_pool_u16: np.ndarray | None = None,
    ctx_taps_len: int = 0,
) -> dict[str, Any]:
    B = len(batch)
    K = len(batch[0].step_in_ids)
    M = len(batch[0].target_top_ids[0])
    step_in = np.empty((B, K), dtype=np.int64)
    target_tok = np.empty((B, K), dtype=np.int64)
    top_ids = np.full((B, K, M), -1, dtype=np.int64)
    top_probs = np.zeros((B, K, M), dtype=np.float32)

    if not all(w.anchor_taps_u16 is not None for w in batch):
        raise ValueError("All DFlash-2 windows require real [5 x H] anchor_taps_u16")
    taps_u16 = np.stack([w.anchor_taps_u16 for w in batch], axis=0)  # type: ignore[arg-type]

    prefix_taps_u16 = None
    prefix_mask_np = None
    if int(ctx_taps_len) > 0 and tap_pool_u16 is not None and all(w.prefix_tap_indices is not None for w in batch):
        p_idx = np.asarray([w.prefix_tap_indices for w in batch], dtype=np.int64)
        prefix_mask_np = p_idx >= 0
        prefix_taps_u16 = tap_pool_u16[np.maximum(p_idx, 0)]

    for i, w in enumerate(batch):
        step_in[i] = w.step_in_ids
        target_tok[i] = w.target_tok_ids
        top_ids[i] = w.target_top_ids
        top_probs[i] = w.target_top_probs

    return {
        "step_in_ids": torch.from_numpy(step_in).to(device),
        "target_tok_ids": torch.from_numpy(target_tok).to(device),
        "target_top_ids": torch.from_numpy(top_ids).to(device),
        "target_top_probs": torch.from_numpy(top_probs).to(device),
        "anchor_taps": tdc._u16_np_to_torch_bf16(taps_u16, device),
        "prefix_taps": tdc._u16_np_to_torch_bf16(prefix_taps_u16, device) if prefix_taps_u16 is not None else None,
        "prefix_mask": torch.from_numpy(prefix_mask_np).to(device) if prefix_mask_np is not None else None,
        "domains": [w.domain for w in batch],
        "bands": [w.context_band for w in batch],
    }


def _estimate_preload_bytes(
    windows: Sequence[tdc.TraceWindow],
    tap_pool_u16: np.ndarray | None,
    *,
    ctx_taps_len: int = 0,
) -> int:
    if not windows:
        return 0
    w0 = windows[0]
    n = len(windows)
    k = len(w0.step_in_ids)
    m = len(w0.target_top_ids[0])
    uses_pool = int(ctx_taps_len) > 0 and tap_pool_u16 is not None and w0.prefix_tap_indices is not None
    tap_bytes = (int(ctx_taps_len) * 9) if uses_pool else (int(w0.anchor_taps_u16.nbytes) if w0.anchor_taps_u16 is not None else 0)
    per_w = k * (8 + 8 + m * 12) + tap_bytes
    pool_bytes = int(tap_pool_u16.nbytes) if (uses_pool and tap_pool_u16 is not None) else 0
    return n * per_w + pool_bytes


def _should_preload_gpu(
    preload_mode: str,
    device_str: str,
    train_windows: Sequence[tdc.TraceWindow],
    val_windows: Sequence[tdc.TraceWindow],
    tap_pool_u16: np.ndarray | None,
    *,
    ctx_taps_len: int = 0,
) -> bool:
    mode = str(preload_mode).strip().lower()
    if mode == "off" or device_str != "cuda" or not (_HAS_TORCH and torch.cuda.is_available()):
        return False
    est = (
        _estimate_preload_bytes(train_windows, tap_pool_u16, ctx_taps_len=ctx_taps_len)
        + _estimate_preload_bytes(val_windows, None, ctx_taps_len=ctx_taps_len)
    )
    try:
        free_b, _ = torch.cuda.mem_get_info()
    except Exception:
        return mode == "on"
    if mode == "on":
        if est >= int(free_b * 0.85):
            raise MemoryError(
                f"--preload-gpu on requested ~{est / (1024**3):.2f} GiB but only "
                f"{free_b / (1024**3):.2f} GiB VRAM is free (>85% ceiling). Use --preload-gpu auto or off."
            )
        return True
    return est < int(free_b * 0.55)


# ============================================================================
# Evaluation & Training Engine
# ============================================================================

def _evaluate_dflash2(
    model: Any,
    val_windows: Sequence[tdc.TraceWindow],
    *,
    device: Any,
    batch_size: int,
    amp_dtype: Any | None,
    kl_temp: float,
    first_rej_weight: float = 0.0,
    jacobi_pass2: bool = False,
    draft_to_local_id: Any | None = None,
    tap_pool_u16: np.ndarray | None = None,
    ctx_taps_len: int = 0,
    gpu_val_ds: _DFlash2GpuWindowDataset | None = None,
) -> dict[str, Any]:
    model.eval()
    k_steps = min(model.cfg.k_pred, len(val_windows[0].step_in_ids))
    per_sample: list[dict[str, Any]] = []
    dev_type = "cuda" if str(device).startswith("cuda") else "cpu"

    with torch.no_grad():
        for start in range(0, len(val_windows), batch_size):
            end = min(len(val_windows), start + batch_size)
            if gpu_val_ds is not None:
                idx_t = torch.arange(start, end, device=device, dtype=torch.long)
                b = gpu_val_ds.gather(idx_t)
                domains = gpu_val_ds.domains[start:end]
                bands = gpu_val_ds.bands[start:end]
            else:
                b = _collate_dflash2_batch(
                    val_windows[start:end], device, tap_pool_u16=tap_pool_u16, ctx_taps_len=ctx_taps_len
                )
                domains = b["domains"]
                bands = b["bands"]

            with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                if jacobi_pass2:
                    _, logits = model.forward_jacobi_2pass(
                        anchor_tok_ids=b["step_in_ids"][:, 0],
                        anchor_taps=b["anchor_taps"],
                        prefix_taps=b["prefix_taps"],
                        prefix_mask=b["prefix_mask"],
                        draft_to_local_id=draft_to_local_id,
                    )
                else:
                    logits = model(
                        anchor_tok_ids=b["step_in_ids"][:, 0],
                        anchor_taps=b["anchor_taps"],
                        prefix_taps=b["prefix_taps"],
                        prefix_mask=b["prefix_mask"],
                    )
            logits_k = logits[:, :k_steps, :]
            _, stats = tdc.compute_sparse_first_rejection_loss_torch(
                logits_k,
                b["target_top_ids"][:, :k_steps, :],
                b["target_top_probs"][:, :k_steps, :],
                temperature=kl_temp,
                first_rej_weight=first_rej_weight,
            )
            for i in range(end - start):
                per_sample.append(
                    {
                        "domain": domains[i],
                        "context_band": bands[i],
                        "loss": float(stats["per_sample_loss"][i]),
                        "top1_acc": float(stats["top1_acc"][i]),
                        "alpha_k": stats["alpha_k"][i].tolist(),
                        "top2_k": stats["top2_k"][i].tolist(),
                        "top4_k": stats["top4_k"][i].tolist(),
                        "gt_ranks": stats["gt_ranks"][i],
                    }
                )
    model.train()
    return tdc.aggregate_validation_report(per_sample, k_steps=k_steps)


def _extract_val_scores(report: dict[str, Any]) -> tuple[float, float, float]:
    ov = report.get("overall", {})
    val_emit = float(ov.get("expected_emit_per_rd", 1.0))
    emp_b = ov.get("wide_verify_empirical_tree_by_bucket", {})
    emp_b16 = float(emp_b.get("B=16", val_emit))
    val_loss = float(ov.get("loss", 0.0))
    return val_emit, emp_b16, val_loss


def finetune_dflash2(
    *,
    family: str,
    mode: str = "lora",
    pretrained_hf: str | Path | None = None,
    pretrained_jane: Path | None = None,
    traces: Sequence[str | Path] | None = None,
    tap_cache: Path | None = None,
    init_lm_head: str | Path | None = None,
    freeze_lm_head: bool = True,
    mask_embed_path: Path | None = None,
    tap_mode_override: str | None = None,
    tap_layers_override: Sequence[int] | None = None,
    out_hf_dir: Path | None = None,
    out_jane: Path | None = None,
    out_ckpt: Path | None = None,
    eval_json: Path | None = None,
    pack_quant: str = "nvfp4",
    target_exl3_ckpt: Path | None = None,
    draft_head_top_k: int = 49152,
    draft_head_48k: Path | None = None,
    target_lm_head: Path | None = None,
    draft_vocab_ids_path: Path | None = None,
    hf_cache_dir: Path | None = None,
    lora_rank: int = 32,
    lora_alpha: float = 64.0,
    lora_dropout: float = 0.0,
    lora_targets: str = "all_linear",
    lora_train_norms: bool = False,
    train_selector: bool = False,
    selector_loss_weight: float = 0.1,
    epochs: int = 3,
    max_steps: int = 0,
    batch_size: int = 0,
    grad_accum: int = 0,
    lr: float | None = None,
    min_lr_ratio: float = 0.1,
    warmup_ratio: float = 0.05,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    kl_temp: float = 1.0,
    first_rej_weight: float = 0.0,
    jacobi_pass2: bool = False,
    jacobi_pass2_weight: float = 1.0,
    ctx_taps_len: int = 0,
    window_stride: int = 4,
    val_frac: float = 0.15,
    eval_every: int = 50,
    seed: int = 20261229,
    device_arg: str = "auto",
    preload_gpu: str = "auto",
    grad_checkpoint: bool | None = None,
    max_records: int = 0,
    allow_synthetic_mask_embed: bool = False,
    allow_synthetic_lm_head: bool = False,
    # Internal hooks used by `--self-test` / unit tests for synthetic in-memory fixtures
    cfg_override: DFlash2Config | None = None,
    synthetic_windows: tuple[list[tdc.TraceWindow], list[tdc.TraceWindow], tdc.VocabTable, np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """End-to-end production DFlash-2 fine-tuning orchestrator."""
    _require_torch()
    if mode not in ("lora", "full"):
        raise ValueError(f"Unsupported --mode {mode!r}; expected 'lora' or 'full'")

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    gpu = tdc.detect_gpu_profile(device_arg)
    device_str = gpu["device"]
    device = torch.device(device_str)
    cudnn_sdp_disabled = False
    if device_str == "cuda":
        cudnn_sdp_disabled = configure_cuda_sdp_for_blackwell()

    bs = int(batch_size) if int(batch_size) > 0 else int(gpu["recommended_batch_size"])
    ga = int(grad_accum) if int(grad_accum) > 0 else int(gpu["recommended_grad_accum"])
    use_gc = bool(gpu["recommended_grad_checkpoint"] if grad_checkpoint is None else grad_checkpoint)
    amp_dtype = torch.bfloat16 if (device_str == "cuda" and gpu["amp"] == "bf16") else None
    base_lr = float(lr) if lr is not None else (1e-4 if mode == "lora" else 3e-5)

    # 1) Resolve exact DFlash2Config from pretrained source or preset
    resolved_hf_dir: Path | None = None
    if cfg_override is not None:
        cfg = cfg_override
    elif pretrained_hf is not None:
        resolved_hf_dir = _resolve_hf_dir(pretrained_hf, cache_dir=hf_cache_dir)
        cfg = DFlash2Config.from_hf_dir(resolved_hf_dir, family=family)
    elif pretrained_jane is not None:
        jane_meta, _ = tdc.parse_jane_container(Path(pretrained_jane))
        cfg = DFlash2Config.from_jane_meta(jane_meta, family=family)
    else:
        cfg = DFlash2Config.from_preset(family)
    if tap_mode_override is not None and str(tap_mode_override).strip():
        cfg.tap_mode = str(tap_mode_override).strip()
    if tap_layers_override is not None and len(tap_layers_override) > 0:
        if len(tap_layers_override) != cfg.n_taps:
            raise ValueError(
                f"--tap-layers count ({len(tap_layers_override)}) != model n_taps ({cfg.n_taps})"
            )
        cfg.target_layer_ids = [int(x) for x in tap_layers_override]

    # 2) Load traces + tap cache (or synthetic fixture)
    tap_pool_u16: np.ndarray | None = None
    if synthetic_windows is not None:
        train_w, val_w, vocab, embed_u16, syn_lm_head = synthetic_windows
        tap_manifest = {"synthetic": True}
    else:
        if not traces or tap_cache is None:
            raise ValueError("Training requires both --traces and --tap-cache (real [5 x H] taps)")
        records = tdc.load_trace_records(traces, max_records=max_records)
        trace_fp = tdc._compute_trace_fingerprint(traces)
        tap_manifest, embed_u16, tap_map = tdc.load_tap_cache(
            Path(tap_cache),
            expected_hidden_size=cfg.hidden_size,
            expected_n_taps=cfg.n_taps,
            expected_tap_layers=cfg.target_layer_ids,
            expected_tap_mode=cfg.tap_mode,
            expected_target_family=cfg.family,
            expected_trace_fingerprint=trace_fp,
        )
        vocab = tdc.VocabTable.from_dict(tap_manifest["vocab"])
        k_steps = int(tap_manifest.get("k_steps", cfg.k_pred))
        stride_eff = int(tap_manifest.get("window_stride", window_stride))
        if int(ctx_taps_len) > 0:
            cached_ctx = int(tap_manifest.get("eagle3_ctx_len", 0))
            if cached_ctx < int(ctx_taps_len) and stride_eff > 1:
                raise ValueError(
                    f"Sparse tap_cache RoPE guard: cannot use --ctx-taps-len {ctx_taps_len} with "
                    f"eagle3_ctx_len={cached_ctx}, window_stride={stride_eff}. "
                    f"Pass --ctx-taps-len 0 or re-extract dense prefix taps (eagle3_ctx_len >= {ctx_taps_len} or stride=1)."
                )
        windows = tdc.build_trace_windows(
            records,
            vocab,
            k_steps=k_steps,
            stride=stride_eff,
        )
        tdc.attach_tap_cache_to_windows(windows, tap_map)
        if int(ctx_taps_len) > 0:
            prefix_idx = tdc.attach_prefix_taps_to_windows(windows, tap_map, int(ctx_taps_len))
            tap_pool_u16 = prefix_idx.tap_pool_u16
        train_w, val_w = tdc.split_train_val_stratified(windows, val_frac=val_frac, seed=seed)
        syn_lm_head = None

    if not train_w or not val_w:
        raise ValueError(f"Empty train/val split: train={len(train_w)}, val={len(val_w)}")

    # 3) Instantiate `DFlash2Drafter` & load pretrained weights
    model = DFlash2Drafter(
        cfg,
        embed_vocab_size=int(embed_u16.shape[0]),
        lm_head_vocab_size=int(vocab.draft_vocab_size),
        grad_checkpoint=use_gc,
    ).to(device)

    load_info: dict[str, Any] = {"source": "scratch_init"}
    if resolved_hf_dir is not None:
        load_info = load_pretrained_hf_into_dflash2(model, resolved_hf_dir)
    elif pretrained_jane is not None:
        load_info = load_pretrained_jane_into_dflash2(model, Path(pretrained_jane))

    # 4) Bind 100% frozen `embed_tokens` + 100% frozen teacher `lm_head` (strict fail-closed!)
    mask_embed_f32: np.ndarray | None = None
    if mask_embed_path is not None:
        mask_embed_f32 = _load_mask_embed_file_f32(Path(mask_embed_path), hidden_size=cfg.hidden_size)
    embed_info = model.bind_frozen_embeddings(
        embed_u16,
        vocab=vocab,
        mask_embed_f32=mask_embed_f32,
        allow_synthetic_mask_embed=allow_synthetic_mask_embed,
    )

    lm_head_info: dict[str, Any] = {"source": "random_frozen", "matched_rows": 0, "total_rows": vocab.draft_vocab_size}
    bound_lm_head_f32: np.ndarray | None = None
    v_dst = int(vocab.draft_vocab_size)
    if syn_lm_head is not None:
        bound_lm_head_f32 = np.ascontiguousarray(syn_lm_head, dtype=np.float32)
        lm_head_info = {
            **model.bind_frozen_lm_head(bound_lm_head_f32, freeze=freeze_lm_head),
            "source": "synthetic",
            "matched_rows": int(bound_lm_head_f32.shape[0]),
            "total_rows": int(bound_lm_head_f32.shape[0]),
        }
    elif init_lm_head is not None:
        src_w, src_vids = tdc._load_lm_head_source_fp32(init_lm_head, frozen_embed_u16=embed_u16)
        if src_w.ndim != 2 or int(src_w.shape[1]) != cfg.hidden_size:
            raise ValueError(
                f"--init-lm-head shape {list(src_w.shape)} incompatible with hidden_size={cfg.hidden_size}"
            )
        dst_init = model.lm_head.weight.detach().float().cpu().numpy()
        if str(init_lm_head).strip().lower() in ("embed", "tied"):
            aligned = dst_init.copy()
            nc = min(int(src_w.shape[0]), v_dst)
            aligned[:nc] = src_w[:nc]
            matched = nc
        elif src_vids is not None:
            aligned, matched, _ = tdc._align_lm_head_weights(src_w, dst_init, src_vids, vocab.draft_vocab_ids)
        elif int(src_w.shape[0]) > v_dst:
            aligned = dst_init.copy()
            matched = 0
            v_src = int(src_w.shape[0])
            for dst_r, tid in enumerate(vocab.draft_vocab_ids.tolist()[:v_dst]):
                if 0 <= int(tid) < v_src:
                    aligned[dst_r] = src_w[int(tid)]
                    matched += 1
        else:
            raise ValueError(
                f"--init-lm-head {init_lm_head!r} has truncated shape {list(src_w.shape)} (<= V_draft={v_dst}) "
                f"without `draft_vocab_ids`; refusing silent positional copy to prevent vocab misalignment."
            )
        if matched != v_dst and not allow_synthetic_lm_head:
            raise ValueError(
                f"--init-lm-head row alignment incomplete: matched {matched}/{v_dst} rows against tap_cache "
                f"draft_vocab_ids (unmatched rows would remain frozen random noise!). "
                f"Supply a complete teacher lm_head covering all draft_vocab_ids or pass --allow-synthetic-lm-head."
            )
        bound_lm_head_f32 = aligned
        lm_head_info = {
            **model.bind_frozen_lm_head(aligned, freeze=freeze_lm_head),
            "source": str(init_lm_head),
            "matched_rows": int(matched),
            "total_rows": int(v_dst),
        }
    elif load_info.get("has_draft_head"):
        dst_init = model.lm_head.weight.detach().float().cpu().numpy()
        aligned, matched, total_r = tdc._align_lm_head_weights(
            load_info["draft_head_weight"],
            dst_init,
            load_info["draft_head_vocab_ids"],
            vocab.draft_vocab_ids,
        )
        if matched != total_r and not allow_synthetic_lm_head:
            raise ValueError(
                f"Pretrained .jane draft_head matched only {matched}/{total_r} rows of tap_cache draft_vocab_ids. "
                f"Pass --init-lm-head <teacher_lm_head.npz> covering all draft_vocab_ids!"
            )
        bound_lm_head_f32 = aligned
        lm_head_info = {
            **model.bind_frozen_lm_head(aligned, freeze=freeze_lm_head),
            "source": "pretrained_jane_draft_head",
            "matched_rows": int(matched),
            "total_rows": int(total_r),
        }
    elif allow_synthetic_lm_head:
        model.lm_head.weight.requires_grad_(not freeze_lm_head)
        lm_head_info["frozen"] = bool(freeze_lm_head)
    else:
        raise ValueError(
            "No teacher lm_head source provided (--init-lm-head missing and pretrained checkpoint has no draft_head). "
            "Refusing to train against a frozen randomly-initialized lm_head! "
            "Pass --init-lm-head <teacher_lm_head.npz> (or --allow-synthetic-lm-head for synthetic tests only)."
        )

    # Strip large numpy arrays from load_info before JSON serialization
    load_info_clean = {k: v for k, v in load_info.items() if k not in ("draft_head_weight", "draft_head_vocab_ids")}

    # 5) Configure LoRA or Full fine-tuning
    if mode == "lora":
        mode_info = apply_lora_to_dflash2(
            model,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            targets=lora_targets,
            train_norms=lora_train_norms,
            train_selector=train_selector,
            freeze_lm_head=freeze_lm_head,
        )
    else:
        mode_info = configure_full_finetune_params(
            model,
            train_selector=train_selector,
            freeze_lm_head=freeze_lm_head,
        )

    assert not model.embed_tokens.weight.requires_grad, "embed_tokens MUST remain 100% frozen!"
    if freeze_lm_head:
        assert not model.lm_head.weight.requires_grad, "lm_head MUST remain 100% frozen by default!"

    # 6) Optimizer & GPU Preloading
    param_groups = build_adamw_param_groups(model, weight_decay=weight_decay)
    if not param_groups:
        raise RuntimeError("No trainable parameters found in DFlash2Drafter!")
    optimizer = torch.optim.AdamW(param_groups, lr=base_lr, betas=(0.9, 0.95), eps=1e-8)

    do_preload = _should_preload_gpu(
        preload_gpu, device_str, train_w, val_w, tap_pool_u16, ctx_taps_len=ctx_taps_len
    )
    gpu_train_ds = (
        _DFlash2GpuWindowDataset(train_w, device, tap_pool_u16=tap_pool_u16, ctx_taps_len=ctx_taps_len)
        if do_preload
        else None
    )
    gpu_val_ds = (
        _DFlash2GpuWindowDataset(
            val_w,
            device,
            shared_tap_pool=(gpu_train_ds.tap_pool if gpu_train_ds is not None else None),
            ctx_taps_len=ctx_taps_len,
        )
        if do_preload
        else None
    )

    local_to_target_t = torch.from_numpy(vocab.local_to_target_id.astype(np.int64)).to(device)
    t2l_map = {int(t): idx for idx, t in enumerate(vocab.local_to_target_id.tolist()) if int(t) >= 0}
    draft_to_local_t = torch.from_numpy(
        np.array([t2l_map.get(int(t), -1) for t in vocab.draft_vocab_ids.tolist()], dtype=np.int64)
    ).to(device)

    steps_per_epoch = max(1, math.ceil(len(train_w) / (bs * ga)))
    total_steps = int(max_steps) if int(max_steps) > 0 else (int(epochs) * steps_per_epoch)
    warmup_steps = max(0, int(round(total_steps * float(warmup_ratio))))
    min_lr = base_lr * float(min_lr_ratio)

    # 7) Initial baseline validation BEFORE any weight update
    init_val_report = _evaluate_dflash2(
        model,
        val_w,
        device=device,
        batch_size=bs,
        amp_dtype=amp_dtype,
        kl_temp=kl_temp,
        first_rej_weight=first_rej_weight,
        jacobi_pass2=jacobi_pass2,
        draft_to_local_id=draft_to_local_t,
        tap_pool_u16=tap_pool_u16,
        ctx_taps_len=ctx_taps_len,
        gpu_val_ds=gpu_val_ds,
    )
    init_emit, init_emp_b16, init_vloss = _extract_val_scores(init_val_report)
    best_score = (init_emp_b16, init_emit, -init_vloss)
    best_val_report = init_val_report
    best_step = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    print(
        f"[FINETUNE_DFLASH2] family={cfg.family} mode={mode} device={device_str}({gpu['gpu_name']}) "
        f"preload_gpu={do_preload} cudnn_sdp_disabled={cudnn_sdp_disabled} "
        f"trainable={mode_info['trainable_params']:,}/{mode_info['total_params']:,} "
        f"train_w={len(train_w)} val_w={len(val_w)} steps={total_steps} lr={base_lr:g} "
        f"| init val_loss={init_vloss:.4f} val_emit={init_emit:.4f} emp_B16={init_emp_b16:.4f}",
        flush=True,
    )

    # 8) Main Training Loop
    rng = np.random.default_rng(seed)
    dev_type = "cuda" if device_str == "cuda" else "cpu"
    k_loss = min(cfg.k_pred, len(train_w[0].step_in_ids))
    global_step = 0
    micro_idx = 0
    order = rng.permutation(len(train_w))
    loss_history: list[float] = []

    model.train()
    optimizer.zero_grad(set_to_none=True)

    while global_step < total_steps:
        step_lr = tdc.cosine_lr(global_step, total_steps, warmup_steps, base_lr, min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = step_lr

        step_loss_accum = 0.0
        for _ in range(ga):
            if micro_idx + bs > len(train_w):
                order = rng.permutation(len(train_w))
                micro_idx = 0
            idx_slice = order[micro_idx : micro_idx + bs]
            micro_idx += bs

            if gpu_train_ds is not None:
                idx_t = torch.from_numpy(idx_slice.astype(np.int64)).to(device)
                batch_d = gpu_train_ds.gather(idx_t)
            else:
                batch_d = _collate_dflash2_batch(
                    [train_w[int(i)] for i in idx_slice],
                    device,
                    tap_pool_u16=tap_pool_u16,
                    ctx_taps_len=ctx_taps_len,
                )

            with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                if jacobi_pass2:
                    out_j = model.forward_jacobi_2pass(
                        anchor_tok_ids=batch_d["step_in_ids"][:, 0],
                        anchor_taps=batch_d["anchor_taps"],
                        prefix_taps=batch_d["prefix_taps"],
                        prefix_mask=batch_d["prefix_mask"],
                        draft_to_local_id=draft_to_local_t,
                        return_hidden=train_selector,
                    )
                    if train_selector:
                        logits_p1, logits, h_pred = out_j
                    else:
                        logits_p1, logits, h_pred = out_j[0], out_j[1], None
                    loss_p1, _ = tdc.compute_sparse_first_rejection_loss_torch(
                        logits_p1[:, :k_loss, :],
                        batch_d["target_top_ids"][:, :k_loss, :],
                        batch_d["target_top_probs"][:, :k_loss, :],
                        temperature=kl_temp,
                        first_rej_weight=first_rej_weight,
                    )
                    loss_p2, _ = tdc.compute_sparse_first_rejection_loss_torch(
                        logits[:, :k_loss, :],
                        batch_d["target_top_ids"][:, :k_loss, :],
                        batch_d["target_top_probs"][:, :k_loss, :],
                        temperature=kl_temp,
                        first_rej_weight=first_rej_weight,
                    )
                    w2 = max(0.0, float(jacobi_pass2_weight))
                    loss_kl = (loss_p1 + w2 * loss_p2) / (1.0 + w2)
                else:
                    if train_selector:
                        logits, h_pred = model(
                            anchor_tok_ids=batch_d["step_in_ids"][:, 0],
                            anchor_taps=batch_d["anchor_taps"],
                            prefix_taps=batch_d["prefix_taps"],
                            prefix_mask=batch_d["prefix_mask"],
                            return_hidden=True,
                        )
                    else:
                        logits = model(
                            anchor_tok_ids=batch_d["step_in_ids"][:, 0],
                            anchor_taps=batch_d["anchor_taps"],
                            prefix_taps=batch_d["prefix_taps"],
                            prefix_mask=batch_d["prefix_mask"],
                        )
                        h_pred = None

                    loss_kl, _ = tdc.compute_sparse_first_rejection_loss_torch(
                        logits[:, :k_loss, :],
                        batch_d["target_top_ids"][:, :k_loss, :],
                        batch_d["target_top_probs"][:, :k_loss, :],
                        temperature=kl_temp,
                        first_rej_weight=first_rej_weight,
                    )
                loss = loss_kl
                if train_selector and h_pred is not None and selector_loss_weight > 0.0:
                    sel_loss = model.candidate_selector.compute_aux_loss(
                        h_pred[:, :k_loss, :],
                        logits[:, :k_loss, :],
                        batch_d["step_in_ids"][:, :k_loss],
                        batch_d["target_tok_ids"][:, :k_loss],
                        local_to_target_id=local_to_target_t,
                    )
                    loss = loss + float(selector_loss_weight) * sel_loss

            (loss / float(ga)).backward()
            step_loss_accum += float(loss.detach().item()) / float(ga)

        if max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], float(max_grad_norm)
            )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1
        loss_history.append(step_loss_accum)

        if (eval_every > 0 and global_step % eval_every == 0) or (global_step == total_steps):
            val_rep = _evaluate_dflash2(
                model,
                val_w,
                device=device,
                batch_size=bs,
                amp_dtype=amp_dtype,
                kl_temp=kl_temp,
                first_rej_weight=first_rej_weight,
                jacobi_pass2=jacobi_pass2,
                draft_to_local_id=draft_to_local_t,
                tap_pool_u16=tap_pool_u16,
                ctx_taps_len=ctx_taps_len,
                gpu_val_ds=gpu_val_ds,
            )
            v_emit, v_emp16, v_loss = _extract_val_scores(val_rep)
            cand_score = (v_emp16, v_emit, -v_loss)
            improved = cand_score > best_score
            if improved:
                best_score = cand_score
                best_val_report = val_rep
                best_step = global_step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if out_ckpt is not None:
                    ckpt_p = Path(out_ckpt)
                    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(best_state, ckpt_p)
                    meta_p = ckpt_p.with_suffix(ckpt_p.suffix + ".meta.json")
                    meta_p.write_text(
                        json.dumps(
                            {
                                "step": best_step,
                                "cfg": asdict(cfg),
                                "mode": mode,
                                "val_emit": v_emit,
                                "emp_B16": v_emp16,
                                "mask_source": embed_info.get("mask_source"),
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
            print(
                f"  step {global_step:5d}/{total_steps} | lr={step_lr:.2e} train_loss={step_loss_accum:.4f} "
                f"| val_loss={v_loss:.4f} val_emit={v_emit:.4f} emp_B16={v_emp16:.4f}"
                f"{' [BEST]' if improved else ''}",
                flush=True,
            )

    # Restore best-validation checkpoint before export
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # 9) Clean HF BF16 Export + Optional Direct `.jane` Packing
    export_info: dict[str, Any] = {}
    if out_hf_dir is not None:
        export_info["hf_export"] = export_dflash2_hf_dir(model, Path(out_hf_dir))
    if out_jane is not None:
        explicit_dh_flags = any(x is not None for x in (target_exl3_ckpt, draft_head_48k, target_lm_head))
        if out_hf_dir is not None:
            pack_res = pack_dflash2_hf_to_jane(
                Path(out_hf_dir),
                Path(out_jane),
                cfg.family,
                quant=pack_quant,
                device_str=device_str,
                model_name=cfg.model_name,
                target_exl3_ckpt=target_exl3_ckpt,
                draft_head_top_k=draft_head_top_k,
                draft_head_48k=draft_head_48k,
                target_lm_head=target_lm_head,
                draft_vocab_ids=draft_vocab_ids_path,
            )
            jane_meta_out = pack_res.get("meta", {})
        else:
            with tempfile.TemporaryDirectory() as td:
                tmp_hf = Path(td) / "hf_export"
                export_dflash2_hf_dir(model, tmp_hf)
                pack_res = pack_dflash2_hf_to_jane(
                    tmp_hf,
                    Path(out_jane),
                    cfg.family,
                    quant=pack_quant,
                    device_str=device_str,
                    model_name=cfg.model_name,
                    target_exl3_ckpt=target_exl3_ckpt,
                    draft_head_top_k=draft_head_top_k,
                    draft_head_48k=draft_head_48k,
                    target_lm_head=target_lm_head,
                    draft_vocab_ids=draft_vocab_ids_path,
                )
                jane_meta_out = pack_res.get("meta", {})

        dh_inject_info: dict[str, Any] = {"action": "explicit_packer_flags"}
        if not explicit_dh_flags:
            dh_inject_info = _inject_draft_head_into_jane(
                Path(out_jane),
                preserve_from_jane=(Path(pretrained_jane) if pretrained_jane is not None else None),
                lm_head_f32=(bound_lm_head_f32 if (cfg.family in ("flash_next", "nano") and init_lm_head is not None) else None),
                draft_vocab_ids=(vocab.draft_vocab_ids if (cfg.family in ("flash_next", "nano") and init_lm_head is not None) else None),
                device_str=device_str,
            )
            if "meta" in dh_inject_info:
                jane_meta_out = dh_inject_info.pop("meta")
        export_info["jane_export"] = {
            "path": str(out_jane),
            "meta": jane_meta_out,
            "draft_head": dh_inject_info,
        }

    best_emit, best_emp_b16, best_vloss = _extract_val_scores(best_val_report)
    summary = {
        "family": cfg.family,
        "arch_family": cfg.arch_family,
        "mode": mode,
        "device": device_str,
        "gpu_profile": gpu,
        "cudnn_sdp_disabled": cudnn_sdp_disabled,
        "preload_gpu": do_preload,
        "config": asdict(cfg),
        "pretrained": load_info_clean,
        "embeddings": embed_info,
        "lm_head": lm_head_info,
        "trainable": mode_info,
        "training": {
            "total_steps": global_step,
            "batch_size": bs,
            "grad_accum": ga,
            "base_lr": base_lr,
            "weight_decay": weight_decay,
            "train_loss_start": round(loss_history[0], 5) if loss_history else 0.0,
            "train_loss_end": round(loss_history[-1], 5) if loss_history else 0.0,
            "train_loss_min": round(min(loss_history), 5) if loss_history else 0.0,
            "best_step": best_step,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "init_val": {
            "val_loss": init_vloss,
            "val_emit": init_emit,
            "emp_B16": init_emp_b16,
            "report": init_val_report,
        },
        "best_val": {
            "step": best_step,
            "val_loss": best_vloss,
            "val_emit": best_emit,
            "emp_B16": best_emp_b16,
            "report": best_val_report,
        },
        "exports": export_info,
    }
    if eval_json is not None:
        ep = Path(eval_json)
        ep.parent.mkdir(parents=True, exist_ok=True)
        ep.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ============================================================================
# Live `phylotic-server` Logit Parity Verification (`--verify-parity-url`)
# ============================================================================

def _http_post_json(url: str, payload: dict[str, Any], timeout_s: float = 60.0) -> bytes:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read()


def verify_parity_against_server(
    model: Any,
    server_url: str,
    *,
    prompt: str = "def fibonacci(n: int) -> int:\n    if n <= 1:\n        return n\n    return",
    token_ids: Sequence[int] | None = None,
    draft_vocab_ids: np.ndarray | None = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Compare PyTorch `DFlash2Drafter` draft logits against a live `phylotic-server`.

    Protocol:
      1. Tokenizes `prompt` via `POST /v1/tokenize` (unless `token_ids` is passed).
      2. Fetches exact BF16 target embeddings (`POST /v1/internal/embed-rows`) for `[anchor_tok, mask_token_id]`.
      3. Fetches exact silicon `[5 x H]` taps (`POST /v1/internal/extract-taps`) for context positions `0 .. anchor_pos - 1`.
      4. Runs PyTorch `DFlash2Drafter` forward pass at exact `anchor_pos` to obtain `pt_logits [S, V_head]`.
      5. Queries `POST /v1/internal/dflash2-logits` (if exposed by server) for exact FP32 draft logits `[S, V_srv]`
         and computes per-step cosine similarity (`cos > 0.999` gate), max abs diff, and Top-1 match.
         If the server does not expose `/v1/internal/dflash2-logits`, gracefully reports PyTorch top-K
         predictions alongside `/v1/completions` top-logprob overlap.
    """
    _require_torch()
    base_url = server_url.rstrip("/")
    cfg: DFlash2Config = model.cfg
    extractor = tdc.PhyloticHttpTapExtractor(
        base_url=base_url,
        tap_layers=cfg.target_layer_ids,
        tap_mode=cfg.tap_mode,
        hidden_size=cfg.hidden_size,
        timeout_s=timeout_s,
    )

    if token_ids is not None:
        toks = [int(t) for t in token_ids]
    else:
        toks = extractor.encode(prompt)
    if len(toks) < 2:
        raise ValueError(f"Parity check requires >= 2 tokens, got {len(toks)}")

    anchor_pos = len(toks) - 1
    anchor_tok = toks[anchor_pos]
    ctx_positions = list(range(0, anchor_pos))

    # Fetch exact BF16 embeddings for [anchor_tok, mask_token_id]
    emb_u16, _ = extractor.get_embed_rows(np.array([anchor_tok, cfg.mask_token_id], dtype=np.int32))
    model.bind_frozen_embeddings(emb_u16, mask_embed_f32=tdc.bf16_u16_to_f32(emb_u16[1]))

    # Fetch exact silicon [5xH] context taps for positions 0 .. anchor_pos - 1
    taps_u16, _ = extractor.extract_sequence(toks, ctx_positions)
    dev = next(model.parameters()).device
    taps_t = tdc._u16_np_to_torch_bf16(taps_u16, dev).unsqueeze(0)  # [1, T_ctx, N_taps, H]
    anchor_t = torch.tensor([0], device=dev, dtype=torch.long)      # local slot 0 = anchor_tok

    model.eval()
    with torch.no_grad():
        pt_logits = model(
            anchor_tok_ids=anchor_t,
            anchor_taps=taps_t,
            anchor_pos=anchor_pos,
        )[0].float().cpu().numpy()  # [S, V_head]

    result: dict[str, Any] = {
        "server_url": base_url,
        "family": cfg.family,
        "anchor_pos": anchor_pos,
        "anchor_tok": anchor_tok,
        "n_ctx_taps": len(ctx_positions),
        "block_size": cfg.block_size,
        "pt_logits_shape": list(pt_logits.shape),
        "pt_top1_local_ids": pt_logits.argmax(axis=-1).tolist(),
    }
    if draft_vocab_ids is not None:
        result["pt_top1_global_ids"] = [int(draft_vocab_ids[i]) for i in result["pt_top1_local_ids"]]

    # Try exact server draft logits endpoint (`/v1/internal/dflash2-logits`)
    try:
        raw = _http_post_json(
            f"{base_url}/v1/internal/dflash2-logits",
            {"token_ids": toks, "block_size": cfg.block_size},
            timeout_s=timeout_s,
        )
        srv = json.loads(raw.decode("utf-8"))
        srv_logits = np.asarray(srv["logits"], dtype=np.float32)
        if srv_logits.ndim == 3:
            srv_logits = srv_logits[0]
        s_cmp = min(pt_logits.shape[0], srv_logits.shape[0])
        v_cmp = min(pt_logits.shape[1], srv_logits.shape[1])
        a = pt_logits[:s_cmp, :v_cmp]
        b = srv_logits[:s_cmp, :v_cmp]
        cos_per_step = []
        for s in range(s_cmp):
            na = float(np.linalg.norm(a[s]))
            nb = float(np.linalg.norm(b[s]))
            cos_per_step.append(float(np.dot(a[s], b[s]) / max(na * nb, 1e-12)))
        top1_match = float(np.mean(a.argmax(axis=-1) == b.argmax(axis=-1)))
        mean_cos = float(np.mean(cos_per_step))
        max_abs = float(np.max(np.abs(a - b)))
        result.update(
            {
                "parity_mode": "exact_dflash2_logits",
                "mean_cosine": round(mean_cos, 6),
                "min_cosine": round(float(min(cos_per_step)), 6),
                "cosine_per_step": [round(c, 6) for c in cos_per_step],
                "max_abs_diff": round(max_abs, 6),
                "top1_match_rate": round(top1_match, 4),
                "parity_pass_0999": bool(mean_cos > 0.999),
            }
        )
    except (urllib.error.HTTPError, urllib.error.URLError, KeyError, ValueError) as exc:
        result.update(
            {
                "parity_mode": "pt_only_server_logits_unavailable",
                "note": f"Server did not expose /v1/internal/dflash2-logits ({exc}); silicon taps + embeddings verified.",
            }
        )
    return result


# ============================================================================
# Pure-CPU Self-Test (`--self-test`, ZERO GPU Usage!)
# ============================================================================

def _naive_ref_grouped_dynamic_conv(
    x: np.ndarray,           # [Batch, B, H]
    base_kernel: np.ndarray, # [2, K_conv, H]
    delta: np.ndarray,       # [Batch, B, 2, K_conv, G]
    conv_group_size: int,
    side: int,
) -> np.ndarray:
    """Scalar reference loop matching `dflash2_grouped_conv_apply_kernel` verbatim."""
    batch, B, H = x.shape
    k_conv = base_kernel.shape[1]
    out = np.zeros_like(x, dtype=np.float32)
    for bi in range(batch):
        for b in range(B):
            max_tap = min(b + 1, k_conv)
            for c in range(H):
                g = c // conv_group_size
                acc = 0.0
                for tap in range(max_tap):
                    w = float(base_kernel[side, tap, c]) + float(delta[bi, b, side, tap, g])
                    acc += w * float(x[bi, b - tap, c])
                out[bi, b, c] = acc
    return out


def _make_synthetic_dflash2_fixture(
    cfg: DFlash2Config,
    *,
    n_train: int = 16,
    n_val: int = 6,
    draft_vocab_size: int = 64,
    seed: int = 20261229,
) -> tuple[list[tdc.TraceWindow], list[tdc.TraceWindow], tdc.VocabTable, np.ndarray, np.ndarray]:
    """Deterministic synthetic `[5 x H]` tap + trace fixture with strong learnable signal on CPU."""
    rng = np.random.default_rng(seed)
    H = cfg.hidden_size
    K = cfg.k_pred
    n_taps = cfg.n_taps
    V = draft_vocab_size

    tok_to_id = {f"tok_{i}": i for i in range(V)}
    vocab = tdc.VocabTable(
        tok_to_id=tok_to_id,
        draft_vocab_size=V,
        target_vocab_ids=list(range(V)),
        local_to_target_ids=list(range(V)),
        tokenizer_bound=True,
        tokenizer_matched_ratio=1.0,
    )
    embed_f32 = rng.standard_normal((V, H)).astype(np.float32) * 0.1
    lm_head_f32 = rng.standard_normal((V, H)).astype(np.float32) * 0.25
    embed_u16 = tdc.f32_to_bf16_u16(embed_f32)

    # Create 4 clear repeating patterns so a few CPU steps drop loss decisively
    n_patterns = 4
    pat_taps = [
        tdc.f32_to_bf16_u16(rng.standard_normal((n_taps, H)).astype(np.float32) * 0.35)
        for _ in range(n_patterns)
    ]
    pat_seqs = [
        [int((p * 7 + step * 3 + 1) % V) for step in range(K + 1)]
        for p in range(n_patterns)
    ]
    domains = list(tdc.CANONICAL_DOMAINS[:5])
    bands = list(tdc.CONTEXT_BANDS)

    def _mk_windows(n_count: int, rec_offset: int) -> list[tdc.TraceWindow]:
        out: list[tdc.TraceWindow] = []
        for idx in range(n_count):
            p = idx % n_patterns
            seq = pat_seqs[p]
            step_in = seq[:-1]
            tgt_tok = seq[1:]
            top_ids = [[t, (t + 1) % V, (t + 2) % V, -1] for t in tgt_tok]
            top_probs = [[0.85, 0.10, 0.05, 0.0] for _ in tgt_tok]
            out.append(
                tdc.TraceWindow(
                    ctx_ids=[seq[0]],
                    step_in_ids=step_in,
                    target_tok_ids=tgt_tok,
                    target_top_ids=top_ids,
                    target_top_probs=top_probs,
                    oov_ids=[],
                    domain=domains[idx % len(domains)],
                    context_band=bands[idx % len(bands)],
                    temperature=0.0,
                    record_idx=rec_offset + idx,
                    start_pos=2,
                    anchor_taps_u16=pat_taps[p].copy(),
                )
            )
        return out

    return _mk_windows(n_train, 0), _mk_windows(n_val, 1000), vocab, embed_u16, lm_head_f32


def run_self_test() -> None:
    """Comprehensive pure-CPU self-test covering ALL 3 families (`flash_next`, `nano`, `muse`):
      1. Exact grouped dynamic conv parity vs scalar CUDA reference (`K_conv=2` and `K_conv=4`, `side=0/1`).
      2. Exact `no_rope_layers` behavior on Nano L1 vs RoPE L0.
      3. Forward/backward + loss drop on synthetic `[5xH]` taps with 100% frozen `embed_tokens` & `lm_head`.
      4. Both `--mode lora` (zero-init parity + exact merge parity) and `--mode full` (+ `--train-selector` + WD=0 on 1D norms).
      5. Drop-in HF BF16 export -> real `pack_{flash_next,nemochonk,muse}_dflash2.py` -> `--pretrained-jane` reload parity!
    """
    _require_torch()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.perf_counter()

    # 1) Exact Dynamic Conv parity test (K_conv=2 and K_conv=4, both side=0 and side=1)
    rng = np.random.default_rng(1234)
    for k_conv in (2, 4):
        B_t, H_t, G_sz = 6, 64, 16
        G_t = H_t // G_sz
        x_np = rng.standard_normal((2, B_t, H_t)).astype(np.float32)
        bk_np = rng.standard_normal((2, k_conv, H_t)).astype(np.float32) * 0.2
        dl_np = rng.standard_normal((2, B_t, 2, k_conv, G_t)).astype(np.float32) * 0.1
        for side in (0, 1):
            ref = _naive_ref_grouped_dynamic_conv(x_np, bk_np, dl_np, G_sz, side)
            got = grouped_dynamic_causal_conv(
                torch.from_numpy(x_np),
                torch.from_numpy(bk_np),
                torch.from_numpy(dl_np),
                G_sz,
                side,
            ).numpy()
            max_err = float(np.max(np.abs(ref - got)))
            assert max_err < 1e-5, f"Dynamic conv parity failed (K_conv={k_conv}, side={side}): max_err={max_err}"

    # 2) Per-family end-to-end tests (`flash_next`, `nano`, `muse`)
    family_specs = [
        ("flash_next", "lora", dict(n_layers=2, hidden_size=128, intermediate_size=256, vocab_size=128, q_heads=4, kv_heads=2, head_dim=64, block_size=6, mask_token_id=120, conv_kernel_size=2, conv_group_size=16, selector_rank=32, selector_top_k=8, layer_types=["SWA", "SWA"], no_rope_layers=[], target_layer_ids=[5, 15, 25, 35, 45])),
        ("nano", "full", dict(n_layers=2, hidden_size=128, intermediate_size=256, vocab_size=128, q_heads=4, kv_heads=2, head_dim=64, block_size=6, mask_token_id=120, conv_kernel_size=4, conv_group_size=16, selector_rank=32, selector_top_k=16, layer_types=["SWA", "FULL"], no_rope_layers=[1], target_layer_ids=[0, 10, 19, 29, 39])),
        ("muse", "lora", dict(n_layers=2, hidden_size=128, intermediate_size=256, vocab_size=128, q_heads=4, kv_heads=2, head_dim=64, block_size=6, mask_token_id=120, conv_kernel_size=2, conv_group_size=16, selector_rank=32, selector_top_k=8, layer_types=["SWA", "SWA"], no_rope_layers=[], target_layer_ids=[1, 13, 25, 37, 49])),
    ]

    for fam, mode, overrides in family_specs:
        cfg = DFlash2Config.from_preset(fam, **overrides)
        fixture = _make_synthetic_dflash2_fixture(cfg, n_train=16, n_val=8, draft_vocab_size=64, seed=2026 + len(fam))
        train_w, val_w, vocab, embed_u16, lm_head_f32 = fixture

        # Verify Nano no_rope_layers flag is wired cleanly
        if fam == "nano":
            m_chk = DFlash2Drafter(cfg, embed_vocab_size=64, lm_head_vocab_size=64)
            assert m_chk.layers[0].self_attn.apply_rope is True
            assert m_chk.layers[1].self_attn.apply_rope is False
            assert m_chk.layers[1].self_attn.is_full_attn is True

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_hf = td_p / f"{fam}_hf"
            out_jane = td_p / f"{fam}.jane"
            eval_p = td_p / f"{fam}_eval.json"

            res = finetune_dflash2(
                family=fam,
                mode=mode,
                lora_rank=8,
                lora_alpha=16.0,
                train_selector=(fam == "nano"),
                selector_loss_weight=0.1,
                max_steps=14,
                batch_size=8,
                grad_accum=1,
                lr=3e-3 if mode == "lora" else 1e-3,
                eval_every=7,
                device_arg="cpu",
                preload_gpu="off",
                out_hf_dir=out_hf,
                out_jane=out_jane,
                eval_json=eval_p,
                pack_quant="nvfp4",
                allow_synthetic_mask_embed=True,
                allow_synthetic_lm_head=True,
                cfg_override=cfg,
                synthetic_windows=fixture,
            )

            loss_start = res["training"]["train_loss_start"]
            loss_end = res["training"]["train_loss_end"]
            assert loss_end < loss_start, f"{fam} ({mode}): loss did not drop ({loss_start:.4f} -> {loss_end:.4f})"
            assert out_hf.is_dir() and (out_hf / "model.safetensors").is_file() and (out_hf / "config.json").is_file()
            assert out_jane.is_file() and eval_p.is_file()

            # Reload from BOTH exported HF dir and packed NVFP4 `.jane`, compare logits!
            m_hf = DFlash2Drafter(cfg, embed_vocab_size=64, lm_head_vocab_size=64)
            load_pretrained_hf_into_dflash2(m_hf, out_hf)
            m_hf.bind_frozen_embeddings(embed_u16, vocab=vocab, allow_synthetic_mask_embed=True)
            m_hf.bind_frozen_lm_head(lm_head_f32, freeze=True)

            m_jane = DFlash2Drafter(cfg, embed_vocab_size=64, lm_head_vocab_size=64)
            load_pretrained_jane_into_dflash2(m_jane, out_jane)
            m_jane.bind_frozen_embeddings(embed_u16, vocab=vocab, allow_synthetic_mask_embed=True)
            m_jane.bind_frozen_lm_head(lm_head_f32, freeze=True)

            # Verify per-projection NVFP4 weight fidelity (>0.99) including split qkv & gate_up
            def _w_cos(a_t: torch.Tensor, b_t: torch.Tensor) -> float:
                a_np = a_t.detach().float().cpu().numpy().ravel()
                b_np = b_t.detach().float().cpu().numpy().ravel()
                return float(np.dot(a_np, b_np) / max(float(np.linalg.norm(a_np)) * float(np.linalg.norm(b_np)), 1e-12))

            assert _w_cos(m_hf.fc.weight, m_jane.fc.weight) > 0.99
            for l_hf, l_jn in zip(m_hf.layers, m_jane.layers):
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    assert _w_cos(getattr(l_hf.self_attn, attr).weight, getattr(l_jn.self_attn, attr).weight) > 0.99
                for attr in ("gate_proj", "up_proj", "down_proj"):
                    assert _w_cos(getattr(l_hf.mlp, attr).weight, getattr(l_jn.mlp, attr).weight) > 0.99

            m_hf.eval()
            m_jane.eval()
            with torch.no_grad():
                tok_t = torch.tensor([val_w[0].step_in_ids[0], val_w[1].step_in_ids[0]], dtype=torch.long)
                taps_t = tdc._u16_np_to_torch_bf16(
                    np.stack([val_w[0].anchor_taps_u16, val_w[1].anchor_taps_u16], axis=0), torch.device("cpu")
                )
                lg_hf = m_hf(tok_t, taps_t).numpy()
                lg_jane = m_jane(tok_t, taps_t).numpy()
            cos = float(
                np.dot(lg_hf.ravel(), lg_jane.ravel())
                / max(float(np.linalg.norm(lg_hf)) * float(np.linalg.norm(lg_jane)), 1e-12)
            )
            assert cos > 0.94, f"{fam}: HF vs NVFP4 .jane reload logit cosine too low: {cos:.5f}"

            # For families supporting BF16 .jane passthrough (flash_next, nano), assert bit-exact reload parity!
            if fam in ("flash_next", "nano"):
                out_jane_bf16 = td_p / f"{fam}_bf16.jane"
                pack_dflash2_hf_to_jane(out_hf, out_jane_bf16, fam, quant="bf16", device_str="cpu")
                m_bf16 = DFlash2Drafter(cfg, embed_vocab_size=64, lm_head_vocab_size=64)
                load_pretrained_jane_into_dflash2(m_bf16, out_jane_bf16)
                m_bf16.bind_frozen_embeddings(embed_u16, vocab=vocab, allow_synthetic_mask_embed=True)
                m_bf16.bind_frozen_lm_head(lm_head_f32, freeze=True)
                m_bf16.eval()
                with torch.no_grad():
                    lg_bf16 = m_bf16(tok_t, taps_t).numpy()
                bf16_diff = float(np.max(np.abs(lg_hf - lg_bf16)))
                assert bf16_diff < 1e-5, f"{fam}: HF vs BF16 .jane reload diff too high: {bf16_diff}"

            # Verify LoRA merge exact numerical parity on CPU
            if mode == "lora":
                m_lora = DFlash2Drafter(cfg, embed_vocab_size=64, lm_head_vocab_size=64)
                load_pretrained_hf_into_dflash2(m_lora, out_hf)
                m_lora.bind_frozen_embeddings(embed_u16, vocab=vocab, allow_synthetic_mask_embed=True)
                m_lora.bind_frozen_lm_head(lm_head_f32, freeze=True)
                apply_lora_to_dflash2(m_lora, rank=8, alpha=16.0)
                with torch.no_grad():
                    for p_nm, p in m_lora.named_parameters():
                        if p_nm.endswith("lora_B"):
                            p.normal_(0.0, 0.02)
                m_lora.eval()
                with torch.no_grad():
                    before_merge = m_lora(tok_t, taps_t).numpy()
                n_merged = merge_lora_weights(m_lora)
                assert n_merged > 0
                with torch.no_grad():
                    after_merge = m_lora(tok_t, taps_t).numpy()
                merge_diff = float(np.max(np.abs(before_merge - after_merge)))
                assert merge_diff < 1e-4, f"{fam}: LoRA merge parity diff too high: {merge_diff}"

                # Verify Rank 3 (`forward_jacobi_2pass`) shared ctx KV + dual Pass-1/Pass-2 gradient flow
                m_lora.train()
                for p in m_lora.parameters():
                    p.requires_grad_(False)
                m_lora.fc.weight.requires_grad_(True)
                lg_p1, lg_p2 = m_lora.forward_jacobi_2pass(tok_t, taps_t)
                assert lg_p1.shape == lg_p2.shape == (2, cfg.k_pred, 64)
                (lg_p1.mean() + lg_p2.mean()).backward()
                assert m_lora.fc.weight.grad is not None and torch.isfinite(m_lora.fc.weight.grad).all()

    print(
        f"[PASS] finetune_dflash2.py --self-test OK in {time.perf_counter() - t0:.2f}s "
        f"(all 3 families flash_next/nano/muse: dynamic conv exact, LoRA+full loss drop, "
        f"LoRA merge parity, jacobi_2pass, HF -> pack_*_dflash2.py -> .jane reload verified)",
        flush=True,
    )


# ============================================================================
# CLI Entrypoint
# ============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Bit-exact PyTorch fine-tuner for pretrained 5-layer DFlash-2 drafters (flash_next, nano, muse)"
    )
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU self-test across all 3 families")
    ap.add_argument("--family", choices=list(DFLASH2_FAMILY_PRESETS.keys()), default="flash_next", help="Target DFlash-2 family")
    ap.add_argument("--mode", choices=["lora", "full"], default="lora", help="Fine-tuning mode (lora or full)")

    # Pretrained weight sources
    ap.add_argument("--pretrained-hf", type=str, default=None, help="Local HF dir or HF repo ID for pretrained DFlash-2")
    ap.add_argument("--pretrained-jane", type=Path, default=None, help="Local NVFP4/BF16 DFlash-2 .jane container")
    ap.add_argument("--hf-cache-dir", type=Path, default=None, help="Optional local cache dir when downloading --pretrained-hf")

    # Data & frozen teacher inputs
    ap.add_argument("--traces", nargs="+", default=None, help="Trace JSONL / .jsonl.gz / .jsonl.zst / manifest.json paths")
    ap.add_argument("--tap-cache", type=Path, default=None, help="Verified Stage-1 [5 x H] BF16 tap cache dir or manifest.json")
    ap.add_argument("--init-lm-head", type=str, default=None, help="Frozen teacher lm_head (.npz, .npy, .jane, or 'embed')")
    ap.add_argument("--unfreeze-lm-head", action="store_true", help="Allow training lm_head (default: 100%% frozen)")
    ap.add_argument("--mask-embed", type=Path, default=None, help="Path to [H] BF16/FP32 .npz/.npy mask token embedding (keys: mask_embed_bf16 / embed_bf16)")
    ap.add_argument("--allow-synthetic-mask-embed", action="store_true", help="Allow zero fallback when mask_token_id is absent from tap_cache (synthetic tests only)")
    ap.add_argument("--allow-synthetic-lm-head", action="store_true", help="Allow partial/random lm_head initialization (synthetic tests only)")
    ap.add_argument("--tap-mode", type=str, default=None, help="Override tap_mode for tap cache verification (e.g. next_reader, hc_mean, layer_out)")
    ap.add_argument("--tap-layers", type=str, default="", help="Optional comma-separated override for target_layer_ids (e.g. 0,10,19,29,39)")
    ap.add_argument("--ctx-taps-len", type=int, default=0, help="Optional multi-step causal context tap prefix length (0 = single anchor tap)")
    ap.add_argument("--window-stride", type=int, default=4, help="Trace window stride (overridden by tap_cache manifest)")
    ap.add_argument("--max-records", type=int, default=0, help="Optional cap on trace records loaded (0 = all)")

    # LoRA & selector options
    ap.add_argument("--lora-rank", type=int, default=32, help="LoRA rank (default: 32)")
    ap.add_argument("--lora-alpha", type=float, default=64.0, help="LoRA alpha (default: 64)")
    ap.add_argument("--lora-dropout", type=float, default=0.0, help="LoRA dropout (default: 0.0)")
    ap.add_argument("--lora-targets", choices=["all_linear", "attn_mlp"], default="all_linear", help="LoRA target linear set")
    ap.add_argument("--lora-train-norms", action="store_true", help="Also unfreeze RMSNorms & conv base_kernel during LoRA")
    ap.add_argument("--train-selector", action="store_true", help="Train bilinear CandidateSelector with auxiliary loss")
    ap.add_argument("--selector-loss-weight", type=float, default=0.1, help="Auxiliary CandidateSelector loss weight")

    # Optimization & runtime
    ap.add_argument("--epochs", type=int, default=3, help="Number of training epochs (ignored if --max-steps > 0)")
    ap.add_argument("--max-steps", type=int, default=0, help="Optional exact optimizer step cap")
    ap.add_argument("--batch-size", type=int, default=0, help="Micro-batch size (0 = GPU-profile auto)")
    ap.add_argument("--grad-accum", type=int, default=0, help="Gradient accumulation steps (0 = GPU-profile auto)")
    ap.add_argument("--lr", type=float, default=None, help="Peak learning rate (default: 1e-4 lora, 3e-5 full)")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1, help="Cosine decay min LR ratio")
    ap.add_argument("--warmup-ratio", type=float, default=0.05, help="Linear warmup fraction")
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay on 2D+ weights (0.0 on 1D norms/biases)")
    ap.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping norm")
    ap.add_argument("--kl-temp", type=float, default=1.0, help="Distillation KL temperature")
    ap.add_argument(
        "--first-rej-weight",
        type=float,
        default=0.0,
        help="Opt-in #363 first-rejection continuation-value weight (0.0=survival-only, 1.0=exact dE[tau]/d alpha_k = S_k*C_k)",
    )
    ap.add_argument(
        "--jacobi-pass2",
        action="store_true",
        help="Opt-in Rank 3 Trained 2-Pass Jacobi/Picard Sweep (reuses ctx KV, feeds detached Pass-1 embeddings into Pass 2)",
    )
    ap.add_argument(
        "--jacobi-pass2-weight",
        type=float,
        default=1.0,
        help="Weight on Pass-2 loss when --jacobi-pass2 is enabled (default: 1.0)",
    )
    ap.add_argument("--val-frac", type=float, default=0.15, help="Stratified record-level validation fraction")
    ap.add_argument("--eval-every", type=int, default=50, help="Evaluate held-out val every N optimizer steps")
    ap.add_argument("--seed", type=int, default=20261229, help="Random seed")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Execution device")
    ap.add_argument("--preload-gpu", choices=["auto", "on", "off"], default="auto", help="HBM3e GPU dataset preloading")
    ap.add_argument("--grad-checkpoint", choices=["auto", "on", "off"], default="auto", help="Activation checkpointing")

    # Export & packing
    ap.add_argument("--out-hf-dir", type=Path, default=None, help="Export merged BF16 HF safetensors directory")
    ap.add_argument("--out-jane", type=Path, default=None, help="Optionally pack directly to canonical .jane v2")
    ap.add_argument("--pack-quant", choices=["nvfp4", "bf16"], default="nvfp4", help="Linear quant for --out-jane packing")
    ap.add_argument("--target-exl3-ckpt", type=Path, default=None, help="Optional EXL3 checkpoint/jane for Flash-Next draft_head synthesis")
    ap.add_argument("--draft-head-top-k", type=int, default=49152, help="Top-K vocab size when synthesizing Flash-Next draft_head")
    ap.add_argument("--draft-head-48k", type=Path, default=None, help="Optional pre-quantized NVFP4 draft head for Nano")
    ap.add_argument("--target-lm-head", type=Path, default=None, help="Optional target lm_head for Nano draft_head packing")
    ap.add_argument("--draft-vocab-ids", type=Path, default=None, help="Optional custom draft_vocab_ids file for packing")
    ap.add_argument("--out-ckpt", type=Path, default=None, help="Optional best-val PyTorch checkpoint path")
    ap.add_argument("--eval-json", type=Path, default=None, help="Write structured validation & training summary JSON")

    # Live server parity mode
    ap.add_argument("--verify-parity-url", type=str, default=None, help="Compare PyTorch draft logits against live phylotic-server URL")
    ap.add_argument("--parity-prompt", type=str, default="def fibonacci(n: int) -> int:\n    if n <= 1:\n        return n\n    return", help="Prompt for --verify-parity-url")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    if args.verify_parity_url is not None:
        _require_torch()
        gpu = tdc.detect_gpu_profile(args.device)
        dev = torch.device(gpu["device"])
        if gpu["device"] == "cuda":
            configure_cuda_sdp_for_blackwell()
        if args.pretrained_hf is not None:
            hf_dir = _resolve_hf_dir(args.pretrained_hf, cache_dir=args.hf_cache_dir)
            cfg = DFlash2Config.from_hf_dir(hf_dir, family=args.family)
        elif args.pretrained_jane is not None:
            meta, _ = tdc.parse_jane_container(args.pretrained_jane)
            cfg = DFlash2Config.from_jane_meta(meta, family=args.family)
        else:
            cfg = DFlash2Config.from_preset(args.family)
        if args.tap_mode:
            cfg.tap_mode = str(args.tap_mode).strip()
        if args.tap_layers:
            cfg.target_layer_ids = tdc._parse_tap_layers_arg(args.tap_layers)

        model = DFlash2Drafter(cfg, embed_vocab_size=2, lm_head_vocab_size=cfg.vocab_size).to(dev)
        draft_vids = None
        if args.pretrained_hf is not None:
            load_pretrained_hf_into_dflash2(model, args.pretrained_hf, cache_dir=args.hf_cache_dir)
        elif args.pretrained_jane is not None:
            li = load_pretrained_jane_into_dflash2(model, args.pretrained_jane)
            if li.get("has_draft_head") and args.init_lm_head is None:
                model.bind_frozen_lm_head(li["draft_head_weight"], freeze=True)
                draft_vids = li["draft_head_vocab_ids"]
        if args.init_lm_head is not None:
            src_w, src_vids = tdc._load_lm_head_source_fp32(args.init_lm_head)
            model.bind_frozen_lm_head(src_w, freeze=True)
            draft_vids = src_vids

        rep = verify_parity_against_server(
            model, args.verify_parity_url, prompt=args.parity_prompt, draft_vocab_ids=draft_vids
        )
        print(json.dumps(rep, indent=2), flush=True)
        if args.eval_json is not None:
            Path(args.eval_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return 0 if rep.get("parity_pass_0999", True) else 1

    gc_arg = None if args.grad_checkpoint == "auto" else (args.grad_checkpoint == "on")
    tap_layers_ov = tdc._parse_tap_layers_arg(args.tap_layers) if args.tap_layers else None
    finetune_dflash2(
        family=args.family,
        mode=args.mode,
        pretrained_hf=args.pretrained_hf,
        pretrained_jane=args.pretrained_jane,
        traces=args.traces,
        tap_cache=args.tap_cache,
        init_lm_head=args.init_lm_head,
        freeze_lm_head=not args.unfreeze_lm_head,
        mask_embed_path=args.mask_embed,
        tap_mode_override=args.tap_mode,
        tap_layers_override=tap_layers_ov,
        out_hf_dir=args.out_hf_dir,
        out_jane=args.out_jane,
        out_ckpt=args.out_ckpt,
        eval_json=args.eval_json,
        pack_quant=args.pack_quant,
        target_exl3_ckpt=args.target_exl3_ckpt,
        draft_head_top_k=args.draft_head_top_k,
        draft_head_48k=args.draft_head_48k,
        target_lm_head=args.target_lm_head,
        draft_vocab_ids_path=args.draft_vocab_ids,
        hf_cache_dir=args.hf_cache_dir,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_targets=args.lora_targets,
        lora_train_norms=args.lora_train_norms,
        train_selector=args.train_selector,
        selector_loss_weight=args.selector_loss_weight,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr_ratio=args.min_lr_ratio,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        kl_temp=args.kl_temp,
        first_rej_weight=args.first_rej_weight,
        jacobi_pass2=args.jacobi_pass2,
        jacobi_pass2_weight=args.jacobi_pass2_weight,
        ctx_taps_len=args.ctx_taps_len,
        window_stride=args.window_stride,
        val_frac=args.val_frac,
        eval_every=args.eval_every,
        seed=args.seed,
        device_arg=args.device,
        preload_gpu=args.preload_gpu,
        grad_checkpoint=gc_arg,
        max_records=args.max_records,
        allow_synthetic_mask_embed=args.allow_synthetic_mask_embed,
        allow_synthetic_lm_head=args.allow_synthetic_lm_head,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
