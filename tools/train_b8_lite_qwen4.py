#!/usr/bin/env python3
"""
B8-Lite: 1x B300 Router + Shared-Expert KL-Distillation & Draftable-Target Trainer (`tools/train_b8_lite_qwen4.py`)

Breaks the 256E/512E MoE T=16 verify HBM wall without touching routed expert weights
(99.58% of model frozen; only 40 routers + 40 shared experts = 146.9M params trained on
1x B300 288 GB HBM3e via single-model weight-swapping teacher/student):

  Loss = KL(P_teacher || P_student)
       + kld_barrier(KL)
       + beta_t * (L_jsd_block + w_union * L_expected_U16)
       + gamma  * L_load_balance
       + w_marg * KL(p_bar_teacher || p_bar_student)
       + w_draft * L_draft(frozen_5L_DMTP)

Outputs:
  - Compact `.safetensors` delta (`b8_lite_qwen4_best_delta.safetensors` + Pareto tiers)
    containing ONLY updated router + shared-expert tensors (normalized to `layers.{l}.mlp.*`),
    ready for zero-relayout patching into `qwen4-35b-a3b-mdd.jane` via `tools/patch_jane_b8lite.py`.
  - Structured JSON metrics (`val_kld`, `val_top1`, `delta_nll`, `mean_U16`, `late_U16`,
    `jaccard`, `cv2`, `val_marg_kl`, `val_draft_e_acc`, `gate_passed`).

Usage:
  # Self-test (synthetic 2L MoE + .safetensors export + patch_jane_b8lite round-trip):
  python train_b8_lite_qwen4.py --self-test

  # 1x B300 Qwen4-35B-A3B zero-starvation long-context run:
  python train_b8_lite_qwen4.py \\
      --model-dir <MODEL_DIR> \\
      --traces <TRACES_JSONL> \\
      --out-dir <OUT_DIR> \\
      --steps 900 --seq-len 2048 --batch-size 2 --grad-accum 4 \\
      --lr 1e-4 --sticky-beta 0.28 --union-weight 0.25 --marg-kl-weight 1.5 \\
      --protect-early-layers 16 --early-layer-scale 0.15 --train-shared-expert
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


def disable_b300_cudnn_sdp() -> bool:
    """Blackwell B300 (sm_103) + cuDNN 9.19 SDPA stability guard (matches finetune_dmtp.py)."""
    if not _HAS_TORCH or not torch.cuda.is_available():
        return False
    be = getattr(torch.backends, "cuda", None)
    if be is not None and hasattr(be, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
        return True
    return False


def save_safetensors_numpy(tensors: Dict[str, np.ndarray], path: Path, metadata: Optional[Dict[str, str]] = None) -> None:
    """Pure-NumPy safetensors writer (zero safetensors wheel dependency, 8-byte aligned)."""
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: List[bytes] = []
    offset = 0
    for k in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[k], dtype=np.float32)
        raw = arr.tobytes()
        header[k] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def compute_b8_router_losses(
    router_logits_list: Sequence["torch.Tensor"],
    top_k: int = 8,
    block_T: int = 16,
    union_weight: float = 0.05,
    lb_gamma: float = 0.01,
    batch_shape: Optional[Tuple[int, int]] = None,
    teacher_router_logits_list: Optional[Sequence["torch.Tensor"]] = None,
    marg_kl_weight: float = 0.0,
    protect_early_layers: int = 0,
    early_layer_scale: float = 0.15,
) -> Tuple["torch.Tensor", "torch.Tensor", Dict[str, float]]:
    """
    Computes exact differentiable B8-Lite sticky-router + expected-|U_T| + load-balance +
    teacher-marginal expert-frequency preservation (`KL(p_bar_teacher || p_bar_student)`) losses
    across all MoE layers, with optional depth-weighted protection of early layers (`0..N-1`).

    Each element of `router_logits_list` has shape `[B, S, E]` or `[B*S, E]`.
    Returns `(l_sticky_total, l_reg_total, metrics_dict)` where `l_reg_total = lb_gamma*l_lb + marg_kl_weight*l_marg`.
    """
    if not router_logits_list:
        z = torch.tensor(0.0)
        return z, z, {"mean_U16": 0.0, "late_U16": 0.0, "jaccard": 0.0, "cv2": 0.0, "sticky_l2": 0.0, "marg_kl": 0.0}

    dev = router_logits_list[0].device
    l_sticky_acc = torch.zeros((), device=dev, dtype=torch.float32)
    l_union_acc = torch.zeros((), device=dev, dtype=torch.float32)
    l_lb_acc = torch.zeros((), device=dev, dtype=torch.float32)
    l_marg_acc = torch.zeros((), device=dev, dtype=torch.float32)

    u16_vals: List[float] = []
    late_u16_vals: List[float] = []
    jacc_vals: List[float] = []
    cv2_vals: List[float] = []
    n_layers = len(router_logits_list)
    has_teacher = (
        teacher_router_logits_list is not None
        and len(teacher_router_logits_list) == n_layers
    )
    sticky_w_sum = 0.0

    for li, logits in enumerate(router_logits_list):
        if logits.ndim == 2:
            if batch_shape is not None and logits.shape[0] == batch_shape[0] * batch_shape[1]:
                logits = logits.reshape(batch_shape[0], batch_shape[1], logits.shape[-1])
            else:
                logits = logits.unsqueeze(0)
        B, S, E = logits.shape
        logits_f = logits.float()
        probs = F.softmax(logits_f, dim=-1)  # [B, S, E]
        layer_w = float(early_layer_scale) if (protect_early_layers > 0 and li < protect_early_layers) else 1.0
        sticky_w_sum += layer_w

        # 1) Block-T Jensen-Shannon divergence on sharpened top-k router probs (tau=0.15 matching Qwen4 std~0.61):
        #    JSD_block = H(mean_t p_t) - mean_t H(p_t) >= 0; equals 0 iff all T tokens share identical routing,
        #    never collapses single-token top-k into top-1, and focuses gradient on active top-k experts.
        n_blk = S // block_T
        if n_blk > 0:
            l_blk = logits_f[:, : n_blk * block_T, :].reshape(B * n_blk, block_T, E)
            p_sharp = F.softmax(l_blk / 0.15, dim=-1)
            p_bar = p_sharp.mean(dim=1)  # [N_blk, E]
            h_bar = -(p_bar * torch.log(p_bar.clamp(min=1e-8))).sum(dim=-1)
            h_tok = -(p_sharp * torch.log(p_sharp.clamp(min=1e-8))).sum(dim=-1).mean(dim=-1)
            l_sticky_acc = l_sticky_acc + layer_w * (h_bar - h_tok).clamp(min=0.0).mean()

            # 2) Exact shift-invariant smooth top-k block-union |U_T| surrogate (tau=0.10):
            #    Centering per token (`l_blk_c`) guarantees shift invariance (no global logit drift).
            k_eff = min(top_k, E)
            if k_eff < E:
                l_blk_c = l_blk - l_blk.mean(dim=-1, keepdim=True)
                top_vals = torch.topk(l_blk_c, k=k_eff + 1, dim=-1).values
                thresh = (0.5 * (top_vals[..., k_eff - 1 : k_eff] + top_vals[..., k_eff : k_eff + 1])).detach()
                s_inc = torch.sigmoid((l_blk_c - thresh) / 0.10)  # [N_blk, T, E]
                expected_u = s_inc.max(dim=1).values.sum(dim=-1).mean()
            else:
                expected_u = torch.tensor(float(E), device=dev, dtype=torch.float32)
            l_union_acc = l_union_acc + layer_w * (expected_u / float(top_k * block_T))

            # Exact discrete telemetry (no grad)
            with torch.no_grad():
                top_idx = torch.topk(l_blk, k=k_eff, dim=-1).indices  # [N_blk, T, K]
                one_hot = F.one_hot(top_idx, num_classes=E).any(dim=-2)  # [N_blk, T, E] bool
                u_cnt = one_hot.any(dim=1).float().sum(dim=-1).mean().item()
                u16_vals.append(u_cnt)
                if li >= protect_early_layers:
                    late_u16_vals.append(u_cnt)
                inter = (one_hot[:, 1:, :] & one_hot[:, :-1, :]).float().sum(dim=-1)
                union = (one_hot[:, 1:, :] | one_hot[:, :-1, :]).float().sum(dim=-1).clamp(min=1.0)
                jacc_vals.append((inter / union).mean().item())
        elif S > 1:
            p_sharp = F.softmax(logits_f / 0.5, dim=-1)
            diff = p_sharp[:, 1:, :] - p_sharp[:, :-1, :]
            l_sticky_acc = l_sticky_acc + layer_w * (diff * diff).sum(dim=-1).mean()

        # 3) Switch/DeepSeek auxiliary load-balance loss: E * sum_e (f_e * mean_p_e)
        p_flat = probs.reshape(-1, E)
        mean_p = p_flat.mean(dim=0)  # [E]
        with torch.no_grad():
            top_flat = torch.topk(p_flat, k=min(top_k, E), dim=-1).indices
            counts = torch.bincount(top_flat.reshape(-1), minlength=E).float()
            f_e = counts / max(1.0, float(top_flat.numel()))
            mean_c = counts.mean().clamp(min=1e-9)
            cv2_vals.append((((counts - mean_c) ** 2).mean() / (mean_c * mean_c)).item())
        l_lb_acc = l_lb_acc + float(E) * (f_e * mean_p).sum()

        # 4) Teacher-Marginal Expert-Frequency Preservation: KL(p_bar_teacher || p_bar_student)
        #    Computed in log-space (logsumexp) so starved experts keep live gradients (no clamp zeroing).
        if has_teacher:
            t_raw = teacher_router_logits_list[li].detach().float()  # type: ignore[index]
            t_flat = t_raw.reshape(-1, E)
            s_flat = logits_f.reshape(-1, E)
            log_n_s = math.log(max(1, s_flat.shape[0]))
            log_s_bar = torch.logsumexp(F.log_softmax(s_flat, dim=-1), dim=0) - log_n_s
            log_s_bar_sh = torch.logsumexp(F.log_softmax(s_flat / 0.15, dim=-1), dim=0) - log_n_s
            with torch.no_grad():
                t_bar = F.softmax(t_flat, dim=-1).mean(dim=0)
                t_bar_sh = F.softmax(t_flat / 0.15, dim=-1).mean(dim=0)
            kl_m_std = torch.where(t_bar > 0, t_bar * (t_bar.clamp(min=1e-30).log() - log_s_bar), torch.zeros_like(t_bar)).sum()
            kl_m_sh = torch.where(t_bar_sh > 0, t_bar_sh * (t_bar_sh.clamp(min=1e-30).log() - log_s_bar_sh), torch.zeros_like(t_bar_sh)).sum()
            l_marg_acc = l_marg_acc + (kl_m_std + kl_m_sh).clamp(min=0.0)

    sticky_denom = max(1e-6, sticky_w_sum)
    l_sticky = l_sticky_acc / sticky_denom
    l_union = l_union_acc / sticky_denom
    l_lb = l_lb_acc / n_layers
    l_marg = l_marg_acc / n_layers
    metrics = {
        "sticky_l2": float(l_sticky.detach().item()),
        "expected_u_norm": float(l_union.detach().item()),
        "mean_U16": float(np.mean(u16_vals)) if u16_vals else 0.0,
        "late_U16": float(np.mean(late_u16_vals)) if late_u16_vals else (float(np.mean(u16_vals)) if u16_vals else 0.0),
        "jaccard": float(np.mean(jacc_vals)) if jacc_vals else 0.0,
        "cv2": float(np.mean(cv2_vals)) if cv2_vals else 0.0,
        "lb_loss": float(l_lb.detach().item()),
        "marg_kl": float(l_marg.detach().item()),
    }
    return l_sticky + union_weight * l_union, lb_gamma * l_lb + marg_kl_weight * l_marg, metrics


def forward_kl_loss(student_logits: "torch.Tensor", teacher_logits: "torch.Tensor") -> Tuple["torch.Tensor", float]:
    """Exact FP32 forward KL(P_teacher || P_student) in nats/token + top-1 agreement."""
    s_logp = F.log_softmax(student_logits.float(), dim=-1)
    t_logp = F.log_softmax(teacher_logits.float(), dim=-1)
    t_prob = t_logp.exp()
    kl = (t_prob * (t_logp - s_logp)).sum(dim=-1).mean()
    with torch.no_grad():
        top1 = (student_logits.argmax(dim=-1) == teacher_logits.argmax(dim=-1)).float().mean().item()
    return kl, float(top1)


def next_token_nll(logits: "torch.Tensor", input_ids: "torch.Tensor") -> float:
    """Mean FP32 next-token cross-entropy (nats/token) on ground-truth continuation."""
    if logits.shape[1] < 2:
        return 0.0
    shift_logits = logits[:, :-1, :].float().reshape(-1, logits.shape[-1])
    shift_labels = input_ids[:, 1:].reshape(-1)
    return float(F.cross_entropy(shift_logits, shift_labels).item())


def normalize_b8lite_key(name: str) -> str:
    """Normalize HF Qwen4 multimodal / causal parameter names to canonical `.jane` keys (`layers.{l}.mlp.*`)."""
    changed = True
    while changed:
        changed = False
        for prefix in ("model.", "language_model."):
            if name.startswith(prefix):
                name = name[len(prefix):]
                changed = True
                break
    # Collapse wrapper router nn.Linear child (e.g. `Qwen4MoeTopKRouter.gate.weight` -> `.mlp.gate.weight`)
    if name.endswith(".mlp.gate.gate.weight"):
        name = name[: -len(".gate.weight")] + ".weight"
    return name


_NON_TEXT_PREFIX_PARTS = frozenset({"visual", "vision_tower", "vision_model", "mtp"})


def _is_non_text_path(name: str) -> bool:
    return any(part in _NON_TEXT_PREFIX_PARTS for part in name.split("."))


def _extract_router_logits(out: Any, num_experts: int) -> "torch.Tensor":
    """Extract raw floating-point `[..., E]` router logits from a bare Tensor or any tuple ordering."""
    if isinstance(out, torch.Tensor):
        if out.ndim >= 2 and int(out.shape[-1]) == num_experts and out.is_floating_point():
            return out
        raise RuntimeError(f"Router output tensor has shape {tuple(out.shape)} dtype={out.dtype}, expected last dim E={num_experts}")
    if isinstance(out, (tuple, list)):
        for item in out:
            if isinstance(item, torch.Tensor) and item.ndim >= 2 and int(item.shape[-1]) == num_experts and item.is_floating_point():
                return item
        shapes = [tuple(x.shape) if isinstance(x, torch.Tensor) else type(x).__name__ for x in out]
        raise RuntimeError(f"Could not find floating-point router_logits (last dim E={num_experts}) in tuple {shapes}")
    raise RuntimeError(f"Unexpected router hook output type: {type(out).__name__}")


def select_b8lite_parameters(
    model: "nn.Module",
    *,
    train_shared_expert: bool = True,
) -> Tuple[List[Tuple[str, "nn.Parameter"]], List[Tuple[str, "nn.Module", int]]]:
    """Freeze all weights except MoE routers (and optionally shared experts).
    Returns `(trainable_params, router_modules)` where each router entry is `(name, module_to_hook, num_experts)`."""
    for p in model.parameters():
        p.requires_grad_(False)

    trainable: List[Tuple[str, nn.Parameter]] = []
    router_modules: List[Tuple[str, nn.Module, int]] = []

    for mod_name, mod in model.named_modules():
        if _is_non_text_path(mod_name):
            continue
        if mod_name.endswith(".mlp.gate") or mod_name.endswith(".block_sparse_moe.gate") or mod_name.endswith(".ffn.gate"):
            inner_gate = getattr(mod, "gate", None)
            if isinstance(inner_gate, nn.Module) and hasattr(inner_gate, "weight") and isinstance(inner_gate.weight, nn.Parameter):
                router_modules.append((f"{mod_name}.gate", inner_gate, int(inner_gate.weight.shape[0])))
            elif hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
                router_modules.append((mod_name, mod, int(mod.weight.shape[0])))

    for name, p in model.named_parameters():
        if _is_non_text_path(name):
            continue
        is_router = (
            name.endswith(".mlp.gate.weight")
            or name.endswith(".mlp.gate.gate.weight")
            or name.endswith(".block_sparse_moe.gate.weight")
            or name.endswith(".ffn.gate.weight")
            or name.endswith(".ffn.router_biases")
        )
        is_shared = train_shared_expert and (
            ".mlp.shared_expert." in name
            or ".mlp.shared_expert_gate." in name
            or ".mlp.shared_gate_up." in name
            or ".mlp.shared_down." in name
        )
        if is_router or is_shared:
            p.requires_grad_(True)
            trainable.append((name, p))

    if not trainable:
        raise RuntimeError("No B8-Lite router/shared-expert parameters matched in model!")
    if not router_modules:
        raise RuntimeError("No MoE router modules matched for B8-Lite forward hooks!")
    return trainable, router_modules


class TeacherSwapContext:
    """Single-model weight-swapping context: temporarily swaps frozen teacher params in for zero-extra-VRAM teacher pass."""

    def __init__(self, trainable: List[Tuple[str, "nn.Parameter"]]):
        self.trainable = trainable
        self.teacher_cpu = {n: p.detach().to("cpu", copy=True) for n, p in trainable}
        self._saved_student: Dict[str, "torch.Tensor"] = {}

    def __enter__(self):
        with torch.no_grad():
            try:
                for n, p in self.trainable:
                    self._saved_student[n] = p.data.clone()
                    p.data.copy_(self.teacher_cpu[n].to(p.device, dtype=p.dtype))
            except BaseException:
                for n, p in self.trainable:
                    if n in self._saved_student:
                        p.data.copy_(self._saved_student[n])
                self._saved_student.clear()
                raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        with torch.no_grad():
            for n, p in self.trainable:
                p.data.copy_(self._saved_student[n])
            self._saved_student.clear()


def load_token_sequences(traces_path: Path, tokenizer: Any, seq_len: int, max_seqs: int = 4096) -> List[List[int]]:
    """Load token sequences from JSONL (`token_ids`, `steps` token logs, or `text`/`prompt`+`response`) or plain text."""
    seqs: List[List[int]] = []
    files = [traces_path] if traces_path.is_file() else sorted(traces_path.rglob("*.jsonl"))
    for fp in files:
        with fp.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                toks: List[int] = []
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        if "token_ids" in obj and isinstance(obj["token_ids"], list):
                            toks = [int(x) for x in obj["token_ids"]]
                        else:
                            steps_txt = ""
                            if isinstance(obj.get("steps"), list) and obj["steps"]:
                                steps_txt = "".join(
                                    s["token"] for s in obj["steps"]
                                    if isinstance(s, dict) and isinstance(s.get("token"), str)
                                )
                            body = ""
                            for field in ("completion", "response", "text"):
                                val = obj.get(field)
                                if isinstance(val, str) and val:
                                    body = val
                                    break
                            if len(steps_txt) > len(body):
                                body = steps_txt
                            raw_prompt = obj.get("prompt")
                            prompt = raw_prompt if isinstance(raw_prompt, str) else ""
                            txt = (prompt + body) if (prompt and not body.startswith(prompt[:64])) else (body or prompt)
                            if txt and tokenizer is not None:
                                toks = tokenizer.encode(txt, add_special_tokens=False)
                except json.JSONDecodeError:
                    if tokenizer is not None:
                        toks = tokenizer.encode(line, add_special_tokens=False)
                for off in range(0, len(toks) - seq_len + 1, seq_len):
                    seqs.append(toks[off : off + seq_len])
                    if len(seqs) >= max_seqs:
                        return seqs
    return seqs


def export_b8lite_delta(trainable: List[Tuple[str, "nn.Parameter"]], out_path: Path, meta: Dict[str, Any]) -> None:
    tensors: Dict[str, np.ndarray] = {}
    for name, p in trainable:
        nk = normalize_b8lite_key(name)
        arr = p.detach().float().cpu().numpy()
        # Canonical Qwen4 .jane packs nn.Linear(H, 1) shared_expert_gate.weight as 1D (H,)
        if nk.endswith(".shared_expert_gate.weight") and arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr.reshape(arr.shape[1])
        tensors[nk] = arr
    save_safetensors_numpy(tensors, out_path, metadata={k: str(v) for k, v in meta.items()})


# ============================================================================
# Synthetic 2-Layer MoE Model for Pure-CPU/GPU `--self-test`
# ============================================================================
if _HAS_TORCH:
    class _MiniMoeLayer(nn.Module):
        def __init__(self, H: int = 64, E: int = 16, I: int = 32, top_k: int = 4):
            super().__init__()
            self.E = E
            self.top_k = top_k
            self.gate = nn.Linear(H, E, bias=False)
            self.experts_w1 = nn.Parameter(torch.randn(E, I, H) * 0.15)
            self.experts_w2 = nn.Parameter(torch.randn(E, H, I) * 0.15)
            self.shared_gate_up = nn.Linear(H, 2 * I, bias=False)
            self.shared_down = nn.Linear(I, H, bias=False)
            self.shared_expert_gate = nn.Linear(H, 1, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, S, H = x.shape
            logits = self.gate(x)  # hooked by router telemetry!
            probs = F.softmax(logits.float(), dim=-1)
            top_w, top_i = torch.topk(probs, k=self.top_k, dim=-1)
            top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)).to(x.dtype)
            # Differentiable sparse-routed output
            y_moe = torch.zeros_like(x)
            for k in range(self.top_k):
                ek = top_i[:, :, k]  # [B, S]
                wk = top_w[:, :, k].unsqueeze(-1)
                w1 = self.experts_w1[ek]  # [B, S, I, H]
                w2 = self.experts_w2[ek]  # [B, S, H, I]
                h1 = F.silu(torch.einsum("bsh,bsih->bsi", x, w1))
                h2 = torch.einsum("bsi,bshi->bsh", h1, w2)
                y_moe = y_moe + wk * h2
            # Shared expert
            gu = self.shared_gate_up(x)
            g, u = gu.chunk(2, dim=-1)
            sh_y = self.shared_down(F.silu(g) * u)
            sh_gate = torch.sigmoid(self.shared_expert_gate(x))
            return x + y_moe + sh_gate * sh_y

    class _MiniQwen4Block(nn.Module):
        def __init__(self, H: int, E: int, I: int, top_k: int):
            super().__init__()
            self.mlp = _MiniMoeLayer(H, E, I, top_k)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mlp(x)

    class _MiniQwen4Model(nn.Module):
        def __init__(self, V: int = 128, H: int = 64, E: int = 16, I: int = 32, top_k: int = 4, n_layers: int = 2):
            super().__init__()
            self.embed = nn.Embedding(V, H)
            self.layers = nn.ModuleList([_MiniQwen4Block(H, E, I, top_k) for _ in range(n_layers)])
            self.lm_head = nn.Linear(H, V, bias=False)

        def forward(self, input_ids: torch.Tensor) -> Any:
            h = self.embed(input_ids)
            for lyr in self.layers:
                h = lyr(h)
            return type("Out", (), {"logits": self.lm_head(h)})()


def _run_numpy_self_test() -> None:
    """Pure-NumPy self-test fallback when PyTorch is unavailable locally: verifies sticky-router
    |U_16| / Jaccard / KL math, safetensors delta export, and patch_jane_b8lite round-trip."""
    rng = np.random.default_rng(20261229)
    B, S, E, K, block_T = 4, 32, 16, 4, 16
    # Teacher router logits (i.i.d.) vs temporally smoothed sticky student logits
    t_logits = rng.standard_normal((B, S, E)).astype(np.float32) * 1.5
    s_logits = t_logits.copy()
    for t in range(1, S):
        s_logits[:, t, :] = 0.65 * s_logits[:, t - 1, :] + 0.35 * t_logits[:, t, :]

    def _u16_jaccard(logits: np.ndarray) -> Tuple[float, float]:
        top_idx = np.argpartition(-logits, K - 1, axis=-1)[..., :K]
        u_counts: List[float] = []
        j_vals: List[float] = []
        for b in range(B):
            for st in range(0, S, block_T):
                blk = top_idx[b, st : st + block_T, :]
                u_counts.append(float(len(np.unique(blk))))
            for t in range(S - 1):
                a = set(int(x) for x in top_idx[b, t])
                c = set(int(x) for x in top_idx[b, t + 1])
                j_vals.append(len(a & c) / max(1, len(a | c)))
        return float(np.mean(u_counts)), float(np.mean(j_vals))

    u_base, j_base = _u16_jaccard(t_logits)
    u_sticky, j_sticky = _u16_jaccard(s_logits)
    assert u_sticky < u_base, f"|U_16| failed to drop: {u_base:.2f} -> {u_sticky:.2f}"
    assert j_sticky > j_base, f"Jaccard failed to rise: {j_base:.3f} -> {j_sticky:.3f}"

    # Verify multimodal key normalization (including nested language_model.model.*) + steps trace loading
    assert normalize_b8lite_key("model.language_model.layers.0.mlp.gate.weight") == "layers.0.mlp.gate.weight"
    assert normalize_b8lite_key("model.language_model.model.layers.2.mlp.gate.weight") == "layers.2.mlp.gate.weight"
    assert normalize_b8lite_key("language_model.model.layers.3.mlp.gate.gate.weight") == "layers.3.mlp.gate.weight"
    assert normalize_b8lite_key("language_model.layers.1.mlp.shared_expert.down_proj.weight") == "layers.1.mlp.shared_expert.down_proj.weight"
    assert _is_non_text_path("model.visual.blocks.0.mlp.gate") and _is_non_text_path("mtp.layers.0.mlp.gate")
    assert not _is_non_text_path("model.language_model.layers.0.mlp.gate")

    # Verify safetensors export + patch_jane_b8lite load round-trip + steps JSONL loader
    delta = {
        "layers.0.mlp.gate.weight": rng.standard_normal((E, 64)).astype(np.float32),
        "layers.0.mlp.shared_gate_up.weight": rng.standard_normal((64, 64)).astype(np.float32),
        "layers.0.mlp.shared_down.weight": rng.standard_normal((64, 32)).astype(np.float32),
        "layers.0.mlp.shared_expert_gate.weight": rng.standard_normal((64,)).astype(np.float32),
    }
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        dp = td_p / "b8_lite_delta.safetensors"
        save_safetensors_numpy(delta, dp, {"val_kld": "0.0020", "mean_U16": f"{u_sticky:.2f}"})
        assert dp.is_file() and dp.stat().st_size > 1024
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import patch_jane_b8lite as pj
        loaded = pj.load_delta_tensors(dp)
        for k, arr in delta.items():
            assert k in loaded and loaded[k].shape == arr.shape
            assert np.allclose(loaded[k], arr, atol=1e-6)
        tr_p = td_p / "steps.jsonl"
        tr_p.write_text(json.dumps({"steps": [{"token": f"t{i} "} for i in range(40)]}) + "\n", encoding="utf-8")
        dummy_tok = type("DummyTok", (), {"encode": lambda _self, s, add_special_tokens=False: list(range(len(s.split())))})()
        seqs_st = load_token_sequences(tr_p, dummy_tok, seq_len=16, max_seqs=4)
        assert len(seqs_st) == 2 and len(seqs_st[0]) == 16
        # Verify oblique ablation overlay parser (valid + fail-closed mismatch)
        ov_p = td_p / "oblique.safetensors"
        u_np = rng.standard_normal((16, 1)).astype(np.float32)
        v_np = rng.standard_normal((32, 1)).astype(np.float32)
        save_safetensors_numpy({"L24_attn_out_U": u_np, "L24_attn_out_V": v_np}, ov_p, {"name": "ULR_test"})
        ov_t, _ = pj.load_delta_tensors_with_meta(ov_p)
        pairs = _parse_oblique_pairs(ov_t)
        assert len(pairs) == 1 and pairs[0][0] == 24 and (pairs[0][1] @ pairs[0][2].T).shape == (16, 32)
        try:
            _parse_oblique_pairs({"L24_attn_out_U": u_np})
            raise AssertionError("Expected ValueError for unmatched U/V pair")
        except ValueError:
            pass

    print(
        f"[PASS] train_b8_lite_qwen4 --self-test (numpy fallback, torch not installed) OK: "
        f"|U_16| {u_base:.2f} -> {u_sticky:.2f}, jaccard {j_base:.3f} -> {j_sticky:.3f}, "
        f"safetensors+patcher+steps+multimodal-keys+oblique-graft ({len(delta)} tensors) OK"
    )


def _resolve_target_decoder_and_layers(model: "nn.Module") -> Tuple["nn.Module", "nn.ModuleList"]:
    """Locate `(text_model, layers)` across Qwen4 / multimodal / CausalLM wrappers."""
    for parent_path, attr in (
        (("model",), "layers"),
        (("language_model", "model"), "layers"),
        (("model", "language_model"), "layers"),
        ((), "layers"),
    ):
        cur: Any = model
        ok = True
        for part in parent_path:
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                ok = False
                break
        if ok and hasattr(cur, attr):
            layers = getattr(cur, attr)
            if isinstance(layers, (nn.ModuleList, list, tuple)) and len(layers) > 0:
                return cur, layers  # type: ignore[return-value]
    raise RuntimeError("Could not locate text decoder layers ModuleList on target model for Draftable Target taps")


class FrozenDmtpDraftHelper:
    """Moonshot #2 (`Draftable Target L_draft`): loads a frozen 5L DMTP drafter, hooks the target's
    exact `target_layer_ids`, and computes differentiable `KL(p_student || q_frozen_drafter)` at
    0.000 ms inference cost so B8-Lite jointly optimizes target router stickiness AND draftability!
    """

    def __init__(
        self,
        drafter_module: "nn.Module",
        target_layer_ids: Sequence[int],
        block_size: int,
        draft_vocab_ids: Optional["torch.Tensor"],
        device: "torch.device",
    ):
        self.drafter = drafter_module.to(device)
        self.drafter.eval()
        for p in self.drafter.parameters():
            p.requires_grad_(False)
        self.target_layer_ids = [int(x) for x in target_layer_ids]
        self.block_size = int(block_size)
        self.draft_vocab_ids = draft_vocab_ids.to(device) if draft_vocab_ids is not None else None
        self.device = device
        self.captured_taps: Dict[int, "torch.Tensor"] = {}
        self._hooks: List[Any] = []
        self._active = False

    @classmethod
    def from_checkpoint(
        cls,
        drafter_path: str,
        target_model: "nn.Module",
        device: "torch.device",
    ) -> "FrozenDmtpDraftHelper":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import finetune_dmtp as fd

        p = Path(drafter_path)
        if p.is_file():
            meta, weights_f32, extra = fd.load_dmtp_from_jane(
                p, load_draft_head=False, load_selector_codebooks=False
            )
        elif p.is_dir():
            meta, weights_f32, extra = fd.load_dmtp_from_hf_dir(p)
        else:
            raise FileNotFoundError(f"--draftable-drafter path not found: {drafter_path}")

        emb_w = target_model.get_input_embeddings().weight.detach()
        lm_w = target_model.get_output_embeddings().weight.detach()
        V_full, H_tgt = int(emb_w.shape[0]), int(emb_w.shape[1])
        H_dr = int(meta["hidden_size"])
        if H_dr != H_tgt:
            raise ValueError(f"Drafter hidden_size={H_dr} != target hidden_size={H_tgt}")

        dv_np = extra.get("draft_vocab_ids")
        if dv_np is not None:
            dv_arr = np.asarray(dv_np, dtype=np.int64).reshape(-1)
            v_draft = int(dv_arr.shape[0])
            dv_t = torch.from_numpy(dv_arr).to(device=device, dtype=torch.long)
        else:
            v_draft = V_full
            dv_t = None

        drafter = fd.Qwen4DmtpDrafter(
            meta,
            total_vocab_size=V_full,
            draft_vocab_size=v_draft,
            mode="full",
            lora_rank=0,
            lora_alpha=0.0,
            polish_selector=False,
            allocate_selector_codebooks=False,
            grad_checkpoint=False,
        )
        drafter.load_dmtp_weights_f32(weights_f32, strict=False)

        # Bind exact frozen teacher embeddings, mask token rows, and lm_head slice from loaded target!
        with torch.no_grad():
            drafter.embed_tokens.weight[:V_full].copy_(emb_w.to(dtype=drafter.embed_tokens.weight.dtype, device="cpu"))
            m0 = int(drafter.mask_token_id)
            n_m = int(drafter.mask_embeddings.weight.shape[0])
            for mi in range(n_m):
                tid = m0 + 1 + mi
                if 0 <= tid < V_full:
                    drafter.mask_embeddings.weight[mi].copy_(
                        emb_w[tid].to(dtype=drafter.mask_embeddings.weight.dtype, device="cpu")
                    )
            if dv_t is not None:
                if int(dv_t.min().item()) < 0 or int(dv_t.max().item()) >= int(lm_w.shape[0]):
                    raise IndexError(f"draft_vocab_ids out of range for target lm_head ({lm_w.shape[0]})")
                drafter.lm_head.weight.copy_(
                    lm_w[dv_t.to(lm_w.device)].to(dtype=drafter.lm_head.weight.dtype, device="cpu")
                )
            else:
                drafter.lm_head.weight[:V_full].copy_(lm_w.to(dtype=drafter.lm_head.weight.dtype, device="cpu"))

        if device.type == "cuda":
            drafter = drafter.to(dtype=torch.bfloat16)
        tl_ids = [int(x) for x in meta.get("target_layer_ids", [0, 10, 20, 30, 39][: drafter.n_taps])]
        print(
            f"[Draftable Target] Loaded frozen 5L DMTP drafter from {drafter_path} | "
            f"taps={tl_ids} B={drafter.block_size} V_draft={v_draft}",
            flush=True,
        )
        return cls(drafter, tl_ids, drafter.block_size, dv_t, device)

    def attach(self, target_model: "nn.Module") -> None:
        text_model, layers = _resolve_target_decoder_and_layers(target_model)
        n_l = len(layers)
        is_hc_attn_gr = hasattr(layers[0], "attn_hyper_connection") and hasattr(text_model, "hyper_connection_mixer")
        for lid in self.target_layer_ids:
            if lid < 0 or lid >= n_l:
                raise IndexError(f"Drafter target_layer_id={lid} out of range for target model with {n_l} layers")

            def _make_tap_hook(layer_id: int):
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    if not self._active:
                        return
                    h = out[0] if isinstance(out, (tuple, list)) else out
                    self.captured_taps[layer_id] = h
                return _hook

            if is_hc_attn_gr:
                # Exact Qwen4-MDD `attn_gr` (`post_next_hc_mix`) silicon parity matching `include/optc/engine.hpp:12441,14355`:
                # - lid < n_l - 1 -> `layers[lid + 1].attn_hyper_connection` output[0] (`dY_in[B, S, H]`)
                # - lid == n_l - 1 -> `text_model.hyper_connection_mixer` output (`dY[B, S, H]`)
                mod_to_hook = (
                    layers[lid + 1].attn_hyper_connection
                    if lid + 1 < n_l
                    else text_model.hyper_connection_mixer
                )
            else:
                mod_to_hook = layers[lid]
            self._hooks.append(mod_to_hook.register_forward_hook(_make_tap_hook(lid)))
        if is_hc_attn_gr:
            print(
                f"[Draftable Target] Attached exact Qwen4-MDD `attn_gr` HC hooks for taps={self.target_layer_ids}",
                flush=True,
            )

    def begin_capture(self) -> None:
        self.captured_taps.clear()
        self._active = True

    def end_capture(self) -> None:
        self._active = False

    def detach(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self.captured_taps.clear()

    def compute_loss(
        self,
        s_logits: "torch.Tensor",   # [B, S, V_full]
        input_ids: "torch.Tensor",  # [B, S]
        *,
        n_anchors: int = 8,
        ctx_taps: int = 64,
        temperature: float = 1.0,
    ) -> Tuple["torch.Tensor", Dict[str, float]]:
        if len(self.captured_taps) != len(self.target_layer_ids):
            raise RuntimeError(
                f"Draftable tap capture mismatch: got {sorted(self.captured_taps)}, expected {self.target_layer_ids}"
            )
        B, S, _ = s_logits.shape
        B_blk = self.block_size
        n_scored = B_blk - 2
        p_ctx = max(1, min(int(ctx_taps), max(1, S - B_blk)))
        min_anchor = p_ctx - 1
        max_anchor = S - B_blk
        if max_anchor < min_anchor or n_scored < 1:
            raise ValueError(f"Sequence len S={S} too short for drafter block_size={B_blk}, ctx_taps={p_ctx}")

        # Stack differentiable tapped hidden states [B, S, n_taps, H]
        taps_seq = torch.stack([self.captured_taps[lid] for lid in self.target_layer_ids], dim=2)
        n_anc = max(1, min(int(n_anchors), max_anchor - min_anchor + 1))
        if n_anc == 1:
            anc_pos = torch.tensor([(min_anchor + max_anchor) // 2], device=s_logits.device, dtype=torch.long)
        else:
            anc_pos = torch.linspace(min_anchor, max_anchor, steps=n_anc, device=s_logits.device).round().long().unique()
        n_anc = int(anc_pos.numel())

        # Exact DMTP alignment: anchor=t, t1=t+1, scored slots 0..B_blk-3 predict next tokens at t+1..t+B_blk-2!
        anc_tok = input_ids[:, anc_pos].reshape(B * n_anc)
        t1_tok = input_ids[:, anc_pos + 1].reshape(B * n_anc)
        if p_ctx > 1:
            p_offs = torch.arange(-p_ctx + 1, 1, device=s_logits.device, dtype=torch.long)
            p_idx = anc_pos.unsqueeze(1) + p_offs.unsqueeze(0)  # [N_anc, p_ctx]
            pref_taps = taps_seq[:, p_idx, :, :].reshape(B * n_anc, p_ctx, len(self.target_layer_ids), -1)
            d_logits = self.drafter(anc_tok, t1_tok, prefix_taps=pref_taps, block_size=B_blk)
        else:
            anc_taps = taps_seq[:, anc_pos, :, :].reshape(B * n_anc, len(self.target_layer_ids), -1)
            d_logits = self.drafter(anc_tok, t1_tok, anchor_taps=anc_taps, block_size=B_blk)
        d_logits = d_logits[:, :n_scored, :].float()

        # Gather exact matching student target logits at positions [t+1 .. t+n_scored]
        slot_offsets = torch.arange(1, 1 + n_scored, device=s_logits.device, dtype=torch.long)
        fut_pos = anc_pos.unsqueeze(1) + slot_offsets.unsqueeze(0)  # [N_anc, n_scored]
        s_fut = s_logits[:, fut_pos, :]  # [B, N_anc, n_scored, V_full]
        if self.draft_vocab_ids is not None:
            s_fut = s_fut.index_select(-1, self.draft_vocab_ids)
        s_fut = s_fut.reshape(B * n_anc, n_scored, -1).float()

        inv_t = 1.0 / max(1e-4, float(temperature))
        log_p_s = F.log_softmax(s_fut * inv_t, dim=-1)
        p_s = log_p_s.exp()
        log_q_d = F.log_softmax(d_logits * inv_t, dim=-1)
        kl_per_slot = (p_s * (log_p_s - log_q_d)).sum(dim=-1)  # [B*N, n_scored]

        # Focus L_draft strictly on the real speculative acceptance frontier via detached S_k * C_k weights!
        with torch.no_grad():
            q_d = log_q_d.exp()
            p_match = torch.minimum(p_s, q_d).sum(dim=-1)  # [B*N, n_scored]
            alpha = p_match.clamp(min=0.05, max=1.0)
            s_list = [torch.ones((alpha.shape[0],), device=alpha.device, dtype=torch.float32)]
            for k in range(1, n_scored):
                s_list.append(s_list[-1] * alpha[:, k - 1])
            s_surv = torch.stack(s_list, dim=1)
            c_list = [torch.ones((alpha.shape[0],), device=alpha.device, dtype=torch.float32)]
            for k in range(n_scored - 2, -1, -1):
                c_list.append(1.0 + alpha[:, k + 1] * c_list[-1])
            c_val = torch.stack(list(reversed(c_list)), dim=1)
            w_slot = s_surv * c_val
            w_slot = w_slot / w_slot.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            top1_all = (d_logits.argmax(dim=-1) == s_fut.argmax(dim=-1)).float()
            top1 = float(top1_all[:, : min(4, n_scored)].mean().item())
            e_acc = float(torch.cumprod(p_match, dim=-1).sum(dim=-1).mean().item())

        l_draft = (w_slot * kl_per_slot).sum(dim=-1).mean()
        return l_draft, {"draft_kl": float(l_draft.detach().item()), "draft_top1": top1, "draft_e_acc": e_acc}


def run_self_test() -> None:
    if not _HAS_TORCH:
        _run_numpy_self_test()
        return
    assert normalize_b8lite_key("model.language_model.layers.0.mlp.gate.weight") == "layers.0.mlp.gate.weight"
    assert normalize_b8lite_key("model.language_model.model.layers.2.mlp.gate.weight") == "layers.2.mlp.gate.weight"
    assert normalize_b8lite_key("model.language_model.layers.3.mlp.gate.gate.weight") == "layers.3.mlp.gate.weight"
    assert _is_non_text_path("model.visual.blocks.0.mlp.gate") and _is_non_text_path("mtp.layers.0.mlp.gate")
    # Verify tuple-returning router extraction picks the [..., E] float tensor regardless of tuple position
    dummy_tup = (torch.zeros(8, 4), torch.zeros(8, 4, dtype=torch.long), torch.randn(8, 16))
    got_rl = _extract_router_logits(dummy_tup, 16)
    assert got_rl.shape == (8, 16)
    # Verify steps-based JSONL trace reconstruction in PyTorch self-test too
    with tempfile.TemporaryDirectory() as td_tr:
        tr_p = Path(td_tr) / "steps.jsonl"
        tr_p.write_text(json.dumps({"steps": [{"token": f"t{i} "} for i in range(40)]}) + "\n", encoding="utf-8")
        dummy_tok = type("DummyTok", (), {"encode": lambda _self, s, add_special_tokens=False: list(range(len(s.split())))})()
        seqs_st = load_token_sequences(tr_p, dummy_tok, seq_len=16, max_seqs=4)
        assert len(seqs_st) == 2 and len(seqs_st[0]) == 16

    torch.manual_seed(20261229)
    model = _MiniQwen4Model(V=128, H=64, E=16, I=32, top_k=4, n_layers=2)
    trainable, router_mods = select_b8lite_parameters(model, train_shared_expert=True)
    teacher_swap = TeacherSwapContext(trainable)

    captured: List[torch.Tensor] = []
    hooks = [
        m.register_forward_hook(lambda _m, _inp, out, _e=e: captured.append(_extract_router_logits(out, _e)))
        for _, m, e in router_mods
    ]
    opt = torch.optim.AdamW([p for _, p in trainable], lr=3e-2, weight_decay=0.01)

    batch = torch.randint(0, 128, (4, 32))
    # Baseline teacher metrics
    captured.clear()
    with torch.no_grad(), teacher_swap:
        t_logits = model(input_ids=batch).logits.detach()
    t_captured = [t.detach() for t in captured]
    _, _, base_m = compute_b8_router_losses(
        captured, top_k=4, block_T=16, teacher_router_logits_list=t_captured,
        protect_early_layers=1, early_layer_scale=0.15,
    )
    assert base_m["marg_kl"] < 1e-6, f"Expected ~0 baseline marg_kl, got {base_m['marg_kl']}"

    for step in range(40):
        opt.zero_grad(set_to_none=True)
        captured.clear()
        s_logits = model(input_ids=batch).logits
        kl, top1 = forward_kl_loss(s_logits, t_logits)
        l_st, l_reg, m = compute_b8_router_losses(
            captured, top_k=4, block_T=16, union_weight=0.25, lb_gamma=0.0,
            teacher_router_logits_list=t_captured, marg_kl_weight=0.5,
            protect_early_layers=1, early_layer_scale=0.15,
        )
        loss = kl + 0.35 * l_st + l_reg
        loss.backward()
        opt.step()

    captured.clear()
    with torch.no_grad():
        s_logits = model(input_ids=batch).logits
        final_kl, final_top1 = forward_kl_loss(s_logits, t_logits)
        _, _, final_m = compute_b8_router_losses(
            captured, top_k=4, block_T=16, teacher_router_logits_list=t_captured,
            protect_early_layers=1, early_layer_scale=0.15,
        )
    for h in hooks:
        h.remove()

    assert final_m["mean_U16"] < base_m["mean_U16"], f"|U_16| failed to drop: {base_m['mean_U16']:.2f} -> {final_m['mean_U16']:.2f}"
    assert final_m["marg_kl"] >= 0.0 and math.isfinite(final_m["marg_kl"])

    # Verify safetensors export + round-trip loading + oblique ablation graft math
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        dp = td_p / "b8_lite_delta.safetensors"
        export_b8lite_delta(trainable, dp, {"val_kld": round(float(final_kl.item()), 6), "mean_U16": round(final_m["mean_U16"], 2)})
        assert dp.is_file() and dp.stat().st_size > 1024
        # Load via patch_jane_b8lite's pure-NumPy safetensors reader
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import patch_jane_b8lite as pj
        loaded = pj.load_delta_tensors(dp)
        assert "layers.0.mlp.gate.weight" in loaded
        assert "layers.0.mlp.shared_gate_up.weight" in loaded

        # Verify exact rank-1 oblique abliteration graft (W' = W - U @ V^T) + fail-closed check
        class _DummyGdn(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([nn.Module()])
                self.layers[0].linear_attn = nn.Module()
                self.layers[0].linear_attn.out_proj = nn.Linear(32, 16, bias=False)
        gm = _DummyGdn()
        w0 = gm.layers[0].linear_attn.out_proj.weight.detach().clone()
        u_np = np.ones((16, 1), dtype=np.float32) * 0.25
        v_np = np.ones((32, 1), dtype=np.float32) * 0.5
        ov_p = td_p / "oblique_test.safetensors"
        save_safetensors_numpy({"L0_attn_out_U": u_np, "L0_attn_out_V": v_np}, ov_p)
        ov_res = apply_oblique_ablation_overlay(gm, str(ov_p))
        assert ov_res["layers"] == [0]
        assert torch.allclose(gm.layers[0].linear_attn.out_proj.weight, w0 - 0.125, atol=1e-6)

    # Verify Moonshot #2 Draftable Target (`FrozenDmtpDraftHelper`) slot alignment & dual gradient flow
    class _MiniFrozenDrafter(nn.Module):
        def __init__(self, H: int, V: int, n_taps: int = 2, block_size: int = 6):
            super().__init__()
            self.fc = nn.Linear(n_taps * H, H, bias=False)
            self.head = nn.Linear(H, V, bias=False)
            self.block_size = block_size

        def forward(self, anchor_tok, t1_tok, anchor_taps=None, prefix_taps=None, block_size=None):
            B_eff = anchor_tok.shape[0]
            B_b = int(block_size or self.block_size)
            t_in = prefix_taps[:, -1] if prefix_taps is not None else anchor_taps
            ctx = self.fc(t_in.reshape(B_eff, -1))
            return self.head(ctx).unsqueeze(1).expand(B_eff, B_b - 2, -1).contiguous()

    dr_m = _MiniFrozenDrafter(H=64, V=128, n_taps=2, block_size=6)
    dh = FrozenDmtpDraftHelper(dr_m, target_layer_ids=[0, 1], block_size=6, draft_vocab_ids=None, device=torch.device("cpu"))
    dh.attach(model)
    opt.zero_grad(set_to_none=True)
    dh.begin_capture()
    s_log_dr = model(input_ids=batch).logits
    dh.end_capture()
    l_dr, m_dr = dh.compute_loss(s_log_dr, batch, n_anchors=4, ctx_taps=4, temperature=1.0)
    l_dr.backward()
    dh.detach()
    assert math.isfinite(m_dr["draft_kl"]) and m_dr["draft_kl"] >= 0.0
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for _, p in trainable), "L_draft grad did not reach target!"
    assert all(p.grad is None for p in dr_m.parameters()), "Frozen drafter received non-None grad!"

    print(
        f"[PASS] train_b8_lite_qwen4 --self-test OK: "
        f"|U_16| {base_m['mean_U16']:.2f} -> {final_m['mean_U16']:.2f} "
        f"({100.0*(1.0 - final_m['mean_U16']/max(1e-6, base_m['mean_U16'])):.1f}% drop), "
        f"jaccard {base_m['jaccard']:.3f} -> {final_m['jaccard']:.3f}, "
        f"KLD={final_kl.item():.5f}, top1={final_top1*100:.1f}%, draft_kl={m_dr['draft_kl']:.4f}, delta={len(loaded)} tensors OK"
    )


def _parse_oblique_pairs(tensors: Dict[str, np.ndarray]) -> List[Tuple[int, np.ndarray, np.ndarray]]:
    """Parse `L{li}_attn_out_U` / `L{li}_attn_out_V` rank-k oblique abliteration factors (fail-closed)."""
    u_map: Dict[int, np.ndarray] = {}
    v_map: Dict[int, np.ndarray] = {}
    for k, arr in tensors.items():
        if k.startswith("L") and k.endswith("_attn_out_U"):
            lid = int(k[1 : -len("_attn_out_U")])
            u_map[lid] = arr
        elif k.startswith("L") and k.endswith("_attn_out_V"):
            lid = int(k[1 : -len("_attn_out_V")])
            v_map[lid] = arr
        else:
            raise ValueError(f"Unexpected tensor key `{k}` in oblique ablation overlay")
    if not u_map or set(u_map.keys()) != set(v_map.keys()):
        raise ValueError(f"Mismatched U/V layer keys in oblique overlay: U={sorted(u_map)} V={sorted(v_map)}")
    pairs: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for lid in sorted(u_map.keys()):
        u, v = u_map[lid], v_map[lid]
        if u.ndim != 2 or v.ndim != 2 or u.shape[1] != v.shape[1]:
            raise ValueError(f"Invalid oblique factor shapes at L{lid}: U={u.shape}, V={v.shape}")
        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v))):
            raise ValueError(f"Non-finite values in oblique overlay at L{lid}")
        pairs.append((lid, u, v))
    return pairs


def resolve_oblique_ablation_path(spec: str) -> Path:
    """Resolve local `.safetensors` path or `hf_org/repo:filename` spec via `huggingface_hub`."""
    p = Path(spec)
    if p.is_file():
        return p
    is_win_drive = len(spec) >= 2 and spec[1] == ":" and spec[0].isalpha()
    if ":" in spec and not is_win_drive:
        repo_id, filename = spec.split(":", 1)
        from huggingface_hub import hf_hub_download
        local_p = Path(hf_hub_download(repo_id=repo_id, filename=filename))
        return local_p
    raise FileNotFoundError(f"Oblique ablation overlay not found: {spec}")


def apply_oblique_ablation_overlay(model: "nn.Module", overlay_spec: str) -> Dict[str, Any]:
    """Apply exact rank-k oblique abliteration (`W <- W - U @ V^T`) to `layers.{l}.linear_attn.out_proj.weight`."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import patch_jane_b8lite as pj

    ov_path = resolve_oblique_ablation_path(overlay_spec)
    tensors, meta = pj.load_delta_tensors_with_meta(ov_path)
    pairs = _parse_oblique_pairs(tensors)

    param_by_norm: Dict[str, Tuple[str, nn.Parameter]] = {}
    for pname, param in model.named_parameters():
        if _is_non_text_path(pname):
            continue
        param_by_norm[normalize_b8lite_key(pname)] = (pname, param)

    # Phase 1: Validate all target keys & shapes before mutating any weight (fail-closed)
    targets: List[Tuple[int, str, nn.Parameter, np.ndarray, np.ndarray]] = []
    for lid, u_arr, v_arr in pairs:
        norm_k = f"layers.{lid}.linear_attn.out_proj.weight"
        if norm_k not in param_by_norm:
            raise KeyError(f"Oblique overlay target `{norm_k}` not found in model parameters")
        raw_name, param = param_by_norm[norm_k]
        exp_shape = (int(u_arr.shape[0]), int(v_arr.shape[0]))
        if tuple(param.shape) != exp_shape:
            raise ValueError(f"Shape mismatch for `{raw_name}`: model={tuple(param.shape)} vs UV^T={exp_shape}")
        targets.append((lid, raw_name, param, u_arr, v_arr))

    # Phase 2: Exact FP32 rank-k update -> cast back to param dtype
    max_delta = 0.0
    applied_layers: List[int] = []
    with torch.no_grad():
        for lid, _raw_name, param, u_arr, v_arr in targets:
            u_t = torch.from_numpy(u_arr).to(device=param.device, dtype=torch.float32)
            v_t = torch.from_numpy(v_arr).to(device=param.device, dtype=torch.float32)
            delta = u_t @ v_t.T
            max_delta = max(max_delta, float(delta.abs().max().item()))
            param.data.copy_((param.data.float() - delta).to(dtype=param.dtype))
            applied_layers.append(lid)

    return {
        "overlay": str(overlay_spec),
        "resolved_path": str(ov_path),
        "layers": applied_layers,
        "max_abs_delta": round(max_delta, 6),
        "metadata": meta,
    }


def _install_b300_sm103_triton_grouped_mm() -> str:
    """
    Blackwell Ultra B300 (sm_103) + PyTorch cu128 `torch._grouped_mm` lacks sm_103a CUTLASS
    TMEM/TMA PTX (`cudaErrorLaunchFailure`), while `batched_mm` materializes `[S, H, I]` weight
    copies (96 GiB/layer at B=4, S=512 -> OOM in training).

    Patch `transformers.integrations.moe._grouped_mm` on sm_103 to:
      1. Force `_can_use_grouped_mm -> False` (never invoke broken cu128 `torch._grouped_mm`).
      2. Dispatch frozen-weight grouped GEMMs through an exact Triton BF16 grouped-GEMM kernel
         (~0.37 ms/call, 0.0000 max_diff vs cuBLAS loop, zero extra weight copies, skips unused
         `grad_weight` in backward). Falls back cleanly to `grouped_mm_fallback` if Triton is
         unavailable or if `weight.requires_grad`.
    """
    import transformers.integrations.moe as moe_mod

    moe_mod._can_use_grouped_mm = lambda *_a, **_kw: False
    orig_grouped_mm = moe_mod._grouped_mm

    try:
        import triton
        import triton.language as tl
    except ImportError:
        return "grouped_mm_fallback(cuBLAS-loop)"

    @triton.jit
    def _sm103_grouped_mm_kernel(
        A_ptr, B_ptr, C_ptr, offs_ptr,
        stride_am, stride_ak,
        stride_be, stride_bk, stride_bn,
        stride_cm, stride_cn,
        K, N,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_m = tl.program_id(2)

        start = tl.load(offs_ptr + pid_e - 1, mask=pid_e > 0, other=0)
        end = tl.load(offs_ptr + pid_e)
        m_len = end - start
        m_off = pid_m * BLOCK_M
        if m_off >= m_len:
            return

        offs_m = (start + m_off + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        mask_m = (m_off + tl.arange(0, BLOCK_M)) < m_len
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        b_base = B_ptr + pid_e.to(tl.int64) * stride_be
        for k in range(0, K, BLOCK_K):
            k_idx = k + offs_k
            mask_k = k_idx < K
            a = tl.load(
                A_ptr + offs_m[:, None] * stride_am + k_idx[None, :] * stride_ak,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            b = tl.load(
                b_base + k_idx[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc)

        c = acc.to(C_ptr.dtype.element_ty)
        tl.store(
            C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            c,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    def _run_triton_grouped_mm(inp: "torch.Tensor", weight: "torch.Tensor", offs: "torch.Tensor") -> "torch.Tensor":
        S, K = inp.shape
        E, Kw, N = weight.shape
        if K != Kw:
            raise ValueError(f"Triton grouped_mm K mismatch: inp={inp.shape}, weight={weight.shape}")
        out = torch.zeros((S, N), device=inp.device, dtype=inp.dtype)
        if S == 0 or E == 0:
            return out
        offs_i32 = offs.to(dtype=torch.int32).contiguous()
        counts = torch.empty_like(offs_i32)
        counts[0] = offs_i32[0]
        if E > 1:
            counts[1:] = offs_i32[1:] - offs_i32[:-1]
        max_m = int(counts.max().item())
        if max_m <= 0:
            return out
        BM, BN, BK = 64, 128, 64
        grid = (E, triton.cdiv(N, BN), triton.cdiv(max_m, BM))
        _sm103_grouped_mm_kernel[grid](
            inp, weight, out, offs_i32,
            inp.stride(0), inp.stride(1),
            weight.stride(0), weight.stride(1), weight.stride(2),
            out.stride(0), out.stride(1),
            K, N, BM, BN, BK,
        )
        return out

    class _FrozenTritonGroupedMM(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inp: "torch.Tensor", weight: "torch.Tensor", offs: "torch.Tensor") -> "torch.Tensor":
            ctx.save_for_backward(weight, offs)
            return _run_triton_grouped_mm(inp, weight, offs)

        @staticmethod
        def backward(ctx, grad_out: "torch.Tensor"):
            weight, offs = ctx.saved_tensors
            grad_in = _run_triton_grouped_mm(grad_out.to(weight.dtype), weight.transpose(-2, -1), offs)
            return grad_in.to(grad_out.dtype), None, None

    def _patched_grouped_mm(inp: "torch.Tensor", weight: "torch.Tensor", offs: Optional["torch.Tensor"] = None, *args: Any, **kwargs: Any) -> "torch.Tensor":
        if not args and not kwargs and offs is not None and inp.is_cuda and weight.is_cuda and not weight.requires_grad:
            return _FrozenTritonGroupedMM.apply(inp.to(weight.dtype), weight, offs)
        return orig_grouped_mm(inp, weight, offs, *args, **kwargs)

    moe_mod._grouped_mm = _patched_grouped_mm
    return "triton_frozen_grouped_mm"


def load_hf_model_and_tokenizer(model_dir: str, device: "torch.device", experts_impl: str = "auto") -> Tuple["nn.Module", Any]:
    """Load Qwen4 text-only (`Qwen4MoeForCausalLM`, auto-ignoring vision/MTP) or multimodal/CausalLM in BF16."""
    import transformers
    from transformers import AutoConfig, AutoTokenizer

    # Blackwell Ultra B300 (sm_103) + PyTorch cu128 `torch._grouped_mm` lacks sm_103a CUTLASS TMEM/TMA PTX
    # and triggers `cudaErrorLaunchFailure`, while `batched_mm` OOMs during training (96 GiB/layer weight copies).
    # Patch `grouped_mm` with our exact zero-copy Triton frozen grouped-GEMM kernel on sm_103!
    if experts_impl in ("auto", "grouped_mm") and device.type == "cuda" and torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(device)
        if cap == (10, 3):
            backend = _install_b300_sm103_triton_grouped_mm()
            experts_impl = "grouped_mm"
            print(
                f"[B8-Lite] B300 sm_103 guard: experts_implementation='{experts_impl}' via {backend} "
                f"(avoiding cu128 _grouped_mm TMEM trap & batched_mm OOM)",
                flush=True,
            )

    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    archs = list(getattr(cfg, "architectures", None) or [])
    model_type = str(getattr(cfg, "model_type", "") or "").lower()
    is_qwen4 = (model_type == "qwen4_moe") or any("Qwen4Moe" in a for a in archs)
    is_mm = hasattr(cfg, "text_config") or any(
        ("ConditionalGeneration" in a or "Multimodal" in a or "VL" in a) for a in archs
    )
    if is_qwen4:
        cls_names = ["Qwen4MoeForCausalLM", "AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM"]
    elif is_mm:
        cls_names = ["AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM"]
    else:
        cls_names = ["AutoModelForCausalLM", "AutoModelForMultimodalLM", "AutoModelForImageTextToText"]
    last_err: Optional[Exception] = None
    model = None
    for cname in cls_names:
        auto_cls = getattr(transformers, cname, None)
        if auto_cls is None:
            continue
        try:
            print(f"[B8-Lite] Trying {cname}.from_pretrained({model_dir}) (archs={archs})...", flush=True)
            load_kw: Dict[str, Any] = {
                "torch_dtype": torch.bfloat16,
                "low_cpu_mem_usage": True,
                "trust_remote_code": True,
            }
            if experts_impl and experts_impl != "auto":
                load_kw["experts_implementation"] = experts_impl
            try:
                model = auto_cls.from_pretrained(model_dir, **load_kw)
            except TypeError:
                load_kw.pop("experts_implementation", None)
                model = auto_cls.from_pretrained(model_dir, **load_kw)
            break
        except Exception as exc:
            last_err = exc
            print(f"[B8-Lite] {cname} skipped: {exc}", flush=True)
    if model is None:
        raise RuntimeError(f"Failed to load {model_dir} via {cls_names}: {last_err}")
    if experts_impl and experts_impl != "auto":
        if hasattr(model, "set_experts_implementation"):
            model.set_experts_implementation(experts_impl)
        else:
            setattr(model.config, "_experts_implementation", experts_impl)
            if hasattr(model.config, "text_config") and model.config.text_config is not None:
                setattr(model.config.text_config, "_experts_implementation", experts_impl)
    model = model.to(device)

    try:
        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    except Exception:
        from transformers import AutoProcessor
        tok = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True).tokenizer
    return model, tok


def run_b300_training(args: argparse.Namespace) -> int:
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for B8-Lite training")

    disable_b300_cudnn_sdp()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    t0 = time.perf_counter()
    print(f"[B8-Lite] Loading {args.model_dir} (BF16) on {device}...", flush=True)
    model, tok = load_hf_model_and_tokenizer(args.model_dir, device, experts_impl=args.experts_impl)
    oblique_info: Optional[Dict[str, Any]] = None
    if args.oblique_ablation:
        oblique_info = apply_oblique_ablation_overlay(model, args.oblique_ablation)
        print(
            f"[B8-Lite] Grafted oblique ablation overlay ({args.oblique_ablation}) -> "
            f"layers={oblique_info['layers']} max_abs_delta={oblique_info['max_abs_delta']}",
            flush=True,
        )
    model.config.use_cache = False
    if hasattr(model.config, "text_config") and model.config.text_config is not None:
        model.config.text_config.use_cache = False
    # 1x B300 (288 GB HBM3e) fits 35B BF16 (~70 GB) + activations without checkpointing.
    # Default OFF because reentrant checkpointing breaks autograd on frozen embed_tokens and detaches router hooks!
    if args.grad_checkpoint and hasattr(model, "gradient_checkpointing_enable"):
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable, router_mods = select_b8lite_parameters(model, train_shared_expert=args.train_shared_expert)
    # Keep only the small trainable subset (146.9M = ~0.58 GiB) in FP32 so AdamW has sub-ULP precision
    # (BF16 AdamW hits a ~0.06-0.07 KL quantization floor), while the frozen 55B trunk stays BF16 under autocast.
    with torch.no_grad():
        for _n, p in trainable:
            if p.dtype != torch.float32:
                p.data = p.data.float()
    n_train = sum(p.numel() for _, p in trainable)
    n_tot = sum(p.numel() for p in model.parameters())
    print(
        f"[B8-Lite] Ready in {time.perf_counter()-t0:.1f}s | routers={len(router_mods)} "
        f"(E={router_mods[0][2]}) | trainable={n_train/1e6:.2f}M (fp32) / {n_tot/1e9:.2f}B ({100.0*n_train/n_tot:.3f}%)",
        flush=True,
    )

    seqs = load_token_sequences(Path(args.traces), tok, args.seq_len, max_seqs=args.max_seqs)
    if len(seqs) < 16:
        raise RuntimeError(f"Insufficient training sequences ({len(seqs)}) from {args.traces}")
    random.shuffle(seqs)
    n_val = max(8, min(64, len(seqs) // 10))
    val_seqs = seqs[:n_val]
    train_seqs = seqs[n_val:]
    print(f"[B8-Lite] Loaded {len(train_seqs)} train / {len(val_seqs)} val seqs (seq_len={args.seq_len})", flush=True)

    teacher_swap = TeacherSwapContext(trainable)
    captured: List[torch.Tensor] = []
    capture_active = [False]

    def _make_router_hook(num_experts: int):
        def _router_hook(_m: Any, _inp: Any, out: Any) -> None:
            if capture_active[0]:
                captured.append(_extract_router_logits(out, num_experts))
        return _router_hook

    hooks = [m.register_forward_hook(_make_router_hook(e)) for _, m, e in router_mods]
    draft_helper: Optional[FrozenDmtpDraftHelper] = None
    if getattr(args, "draftable_drafter", ""):
        if float(getattr(args, "draft_kl_weight", 0.0)) > 0.0:
            draft_helper = FrozenDmtpDraftHelper.from_checkpoint(args.draftable_drafter, model, device)
            draft_helper.attach(model)
        else:
            print("[B8-Lite] Warning: --draftable-drafter set with --draft-kl-weight <= 0; draft loss disabled.", flush=True)

    router_params = [
        p for n, p in trainable
        if n.endswith(".mlp.gate.weight")
        or n.endswith(".mlp.gate.gate.weight")
        or n.endswith(".block_sparse_moe.gate.weight")
        or n.endswith(".ffn.gate.weight")
        or n.endswith(".ffn.router_biases")
    ]
    router_ids = {id(p) for p in router_params}
    shared_params = [p for _, p in trainable if id(p) not in router_ids]
    param_groups = [{"params": router_params, "lr": args.lr, "lr_mult": 1.0}]
    if shared_params:
        param_groups.append({"params": shared_params, "lr": args.lr * args.shared_lr_mult, "lr_mult": args.shared_lr_mult})
    opt = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _amp_ctx():
        if device.type == "cuda":
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def evaluate(split: List[List[int]]) -> Dict[str, float]:
        model.eval()
        klds, top1s, u16s, late_u16s, jaccs, cv2s, s_nlls, t_nlls, mkls = [], [], [], [], [], [], [], [], []
        dkls, dt1s, deaccs = [], [], []
        for i in range(0, len(split), args.batch_size):
            ids = torch.tensor(split[i : i + args.batch_size], dtype=torch.long, device=device)
            b_shape = (int(ids.shape[0]), int(ids.shape[1]))
            with torch.no_grad():
                captured.clear()
                capture_active[0] = True
                with teacher_swap, _amp_ctx():
                    t_log = model(input_ids=ids).logits.detach()
                capture_active[0] = False
                t_captured = [t.detach() for t in captured]
                captured.clear()
                capture_active[0] = True
                if draft_helper is not None:
                    draft_helper.begin_capture()
                with _amp_ctx():
                    s_log = model(input_ids=ids).logits
                capture_active[0] = False
                if draft_helper is not None:
                    draft_helper.end_capture()
                if len(captured) != len(router_mods):
                    raise RuntimeError(f"Router hook capture mismatch: got {len(captured)}, expected {len(router_mods)}")
                kl, t1 = forward_kl_loss(s_log, t_log)
                t_nll = next_token_nll(t_log, ids)
                s_nll = next_token_nll(s_log, ids)
                _, _, m = compute_b8_router_losses(
                    captured, top_k=args.top_k, block_T=args.block_T, batch_shape=b_shape,
                    teacher_router_logits_list=t_captured,
                    protect_early_layers=args.protect_early_layers,
                    early_layer_scale=args.early_layer_scale,
                )
                if draft_helper is not None:
                    with _amp_ctx():
                        _, dm = draft_helper.compute_loss(
                            s_log, ids, n_anchors=args.draft_anchors, ctx_taps=args.draft_ctx_taps, temperature=args.draft_temp
                        )
                    dkls.append(dm["draft_kl"])
                    dt1s.append(dm["draft_top1"])
                    deaccs.append(dm["draft_e_acc"])
                klds.append(float(kl.item()))
                top1s.append(t1)
                u16s.append(m["mean_U16"])
                late_u16s.append(m["late_U16"])
                jaccs.append(m["jaccard"])
                cv2s.append(m["cv2"])
                mkls.append(m["marg_kl"])
                s_nlls.append(s_nll)
                t_nlls.append(t_nll)
        model.train()
        s_nll_mean = float(np.mean(s_nlls))
        t_nll_mean = float(np.mean(t_nlls))
        out_ev = {
            "val_kld": round(float(np.mean(klds)), 6),
            "val_top1": round(float(np.mean(top1s)), 4),
            "val_nll": round(s_nll_mean, 6),
            "teacher_nll": round(t_nll_mean, 6),
            "delta_nll": round(s_nll_mean - t_nll_mean, 6),
            "mean_U16": round(float(np.mean(u16s)), 2),
            "jaccard": round(float(np.mean(jaccs)), 4),
            "cv2": round(float(np.mean(cv2s)), 4),
            "val_marg_kl": round(float(np.mean(mkls)), 6),
        }
        if args.protect_early_layers > 0:
            out_ev["late_U16"] = round(float(np.mean(late_u16s)), 2)
        if dkls:
            out_ev["val_draft_kl"] = round(float(np.mean(dkls)), 6)
            out_ev["val_draft_top1"] = round(float(np.mean(dt1s)), 4)
            out_ev["val_draft_e_acc"] = round(float(np.mean(deaccs)), 4)
        return out_ev

    base_eval = evaluate(val_seqs)
    print(f"[B8-Lite STEP 0 BASELINE] {json.dumps(base_eval)}", flush=True)
    # 3-tier Pareto frontier checkpoints (lowest mean_U16 passing each KLD + delta_nll tier):
    pareto_specs = [
        ("tight", 0.035, 0.005, "b8_lite_qwen4_tight_delta.safetensors"),
        ("best", float(args.kld_gate), float(args.delta_nll_gate), "b8_lite_qwen4_best_delta.safetensors"),
        ("aggr", 0.080, 0.025, "b8_lite_qwen4_aggr_delta.safetensors"),
    ]
    pareto_best: Dict[str, Dict[str, Any]] = {tier: dict(base_eval, step=0) for tier, _, _, _ in pareto_specs}
    best_metrics = pareto_best["best"]
    history: List[Dict[str, Any]] = [{"step": 0, **base_eval}]

    idx_ptr = 0
    t_train_start = time.perf_counter()
    lr_warm = max(0, int(args.lr_warmup_steps))
    for step in range(1, args.steps + 1):
        t_step = time.perf_counter()
        # Linear LR warmup -> cosine decay to 10%; linear sticky-beta warmup
        if lr_warm > 0 and step <= lr_warm:
            lr_now = args.lr * (float(step) / float(lr_warm))
        else:
            decay_steps = max(1, args.steps - lr_warm)
            prog = min(1.0, float(step - lr_warm) / float(decay_steps))
            lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now * float(pg.get("lr_mult", 1.0))
        beta_now = args.sticky_beta * min(1.0, float(step) / float(max(1, args.warmup_steps)))

        opt.zero_grad(set_to_none=True)
        kl_acc, lst_acc, lun_acc, mkl_acc, dkl_acc, u16_acc, jacc_acc, cv2_acc = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for _ in range(args.grad_accum):
            if idx_ptr + args.batch_size > len(train_seqs):
                random.shuffle(train_seqs)
                idx_ptr = 0
            ids = torch.tensor(train_seqs[idx_ptr : idx_ptr + args.batch_size], dtype=torch.long, device=device)
            b_shape = (int(ids.shape[0]), int(ids.shape[1]))
            idx_ptr += args.batch_size

            with torch.no_grad(), teacher_swap, _amp_ctx():
                captured.clear()
                capture_active[0] = True
                t_logits = model(input_ids=ids).logits.detach()
                capture_active[0] = False
                t_captured = [t.detach() for t in captured]

            captured.clear()
            capture_active[0] = True
            if draft_helper is not None:
                draft_helper.begin_capture()
            with _amp_ctx():
                s_logits = model(input_ids=ids).logits
            capture_active[0] = False  # Prevent recomputation hooks during backward()!
            if draft_helper is not None:
                draft_helper.end_capture()
            if step == 1 and (
                len(captured) != len(router_mods)
                or not all(t.requires_grad for t in captured)
                or not s_logits.requires_grad
            ):
                raise RuntimeError(
                    f"Step-1 router autograd check FAILED: captured={len(captured)}/{len(router_mods)}, "
                    f"routers_grad={all(t.requires_grad for t in captured) if captured else False}, "
                    f"logits_grad={s_logits.requires_grad}"
                )
            kl, _ = forward_kl_loss(s_logits, t_logits)
            l_st, l_reg, m = compute_b8_router_losses(
                captured, top_k=args.top_k, block_T=args.block_T,
                union_weight=args.union_weight, lb_gamma=args.lb_gamma,
                batch_shape=b_shape,
                teacher_router_logits_list=t_captured,
                marg_kl_weight=args.marg_kl_weight,
                protect_early_layers=args.protect_early_layers,
                early_layer_scale=args.early_layer_scale,
            )
            l_draft_term: Any = 0.0
            if draft_helper is not None:
                with _amp_ctx():
                    l_dr, dm = draft_helper.compute_loss(
                        s_logits, ids, n_anchors=args.draft_anchors, ctx_taps=args.draft_ctx_taps, temperature=args.draft_temp
                    )
                l_draft_term = float(args.draft_kl_weight) * l_dr
                dkl_acc += dm["draft_kl"] / args.grad_accum
            kld_barrier = (
                args.kld_barrier_weight * (F.relu(kl - args.kld_barrier_target) ** 2)
                if args.kld_barrier_weight > 0.0
                else 0.0
            )
            loss = (args.kl_scale * kl + kld_barrier + beta_now * l_st + l_reg + l_draft_term) / float(args.grad_accum)
            loss.backward()
            captured.clear()
            t_captured.clear()
            if draft_helper is not None:
                draft_helper.captured_taps.clear()
            kl_acc += float(kl.item()) / args.grad_accum
            lst_acc += m["sticky_l2"] / args.grad_accum
            lun_acc += m["expected_u_norm"] / args.grad_accum
            mkl_acc += m["marg_kl"] / args.grad_accum
            u16_acc += m["mean_U16"] / args.grad_accum
            jacc_acc += m["jaccard"] / args.grad_accum
            cv2_acc += m["cv2"] / args.grad_accum

        torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
        opt.step()

        step_dt = time.perf_counter() - t_step
        elapsed_train = time.perf_counter() - t_train_start
        if step % args.log_every == 0 or step in (1, 5, 10):
            dr_str = f" draft_kl={dkl_acc:.4f}" if draft_helper is not None else ""
            print(
                f"  [step {step:4d}/{args.steps}] lr={lr_now:.2e} beta={beta_now:.3f} "
                f"kl={kl_acc:.5f} l_st={lst_acc:.4f} l_un={lun_acc:.4f} marg_kl={mkl_acc:.5f}{dr_str} "
                f"U16={u16_acc:.2f} jacc={jacc_acc:.4f} cv2={cv2_acc:.2f} "
                f"dt={step_dt:.2f}s elapsed={elapsed_train:.0f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(val_seqs)
            ev["step"] = step
            history.append(ev)
            saved_tiers: List[str] = []
            for tier, kld_cap, dnll_cap, fname in pareto_specs:
                if ev["val_kld"] <= kld_cap and ev["delta_nll"] <= dnll_cap and ev["mean_U16"] < pareto_best[tier]["mean_U16"]:
                    pareto_best[tier] = dict(ev)
                    export_b8lite_delta(trainable, out_dir / fname, pareto_best[tier])
                    saved_tiers.append(tier)
            best_metrics = pareto_best["best"]
            gate_ok = ev["val_kld"] <= args.kld_gate and ev["delta_nll"] <= args.delta_nll_gate
            tier_tag = f" saved={saved_tiers}" if saved_tiers else ""
            print(
                f"[EVAL step={step}] {json.dumps(ev)} | "
                f"gate(KLD<={args.kld_gate},dNLL<={args.delta_nll_gate})={'PASS' if gate_ok else 'FAIL'}{tier_tag}",
                flush=True,
            )

    export_b8lite_delta(trainable, out_dir / "b8_lite_qwen4_final_delta.safetensors", history[-1])
    for h in hooks:
        h.remove()
    if draft_helper is not None:
        draft_helper.detach()
    best_metrics = pareto_best["best"]
    gate_passed = bool(
        best_metrics["val_kld"] <= args.kld_gate
        and best_metrics["delta_nll"] <= args.delta_nll_gate
        and best_metrics["mean_U16"] < base_eval["mean_U16"]
    )
    summary = {
        "baseline": base_eval,
        "best_gated": best_metrics,
        "pareto": pareto_best,
        "kld_gate": args.kld_gate,
        "delta_nll_gate": args.delta_nll_gate,
        "gate_passed": gate_passed,
        "oblique_ablation": oblique_info,
        "history": history,
    }
    (out_dir / "b8_lite_eval.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[B8-Lite DONE] gate_passed={gate_passed} pareto={json.dumps(pareto_best)}", flush=True)
    return 0 if gate_passed else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="B8-Lite 1x B300 Router + Shared-Expert KL-Distillation Trainer")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model-dir", type=str, default="")
    ap.add_argument(
        "--oblique-ablation",
        type=str,
        default="",
        help="Optional rank-1 oblique abliteration `.safetensors` path or `hf_org/repo:filename` "
        "(e.g. satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated:oblique-ablation.safetensors)",
    )
    ap.add_argument("--experts-impl", type=str, default="auto",
                    help="MoE experts forward implementation (auto|grouped_mm|batched_mm|eager; sm_103 auto-selects Triton grouped_mm)")
    ap.add_argument("--traces", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="b8_lite_out")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--warmup-steps", type=int, default=60)
    ap.add_argument("--lr-warmup-steps", type=int, default=30)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seqs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--shared-lr-mult", type=float, default=0.25)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--block-T", type=int, default=16)
    ap.add_argument("--kl-scale", type=float, default=1.0)
    ap.add_argument("--sticky-beta", type=float, default=0.50)
    ap.add_argument("--union-weight", type=float, default=1.0)
    ap.add_argument("--lb-gamma", type=float, default=0.0)
    ap.add_argument("--marg-kl-weight", type=float, default=0.0,
                    help="Teacher-marginal expert-frequency KL weight KL(p_bar_teacher || p_bar_student) to lock cv2 & prevent niche-expert starvation")
    ap.add_argument("--protect-early-layers", type=int, default=0,
                    help="Number of early MoE layers (0..N-1) whose sticky/union penalty is scaled by --early-layer-scale")
    ap.add_argument("--early-layer-scale", type=float, default=0.15,
                    help="Sticky/union loss multiplier on protected early layers 0..N-1 (default 0.15)")
    ap.add_argument("--kld-barrier-target", type=float, default=0.032)
    ap.add_argument("--kld-barrier-weight", type=float, default=100.0)
    ap.add_argument("--kld-gate", type=float, default=0.050)
    ap.add_argument("--delta-nll-gate", type=float, default=0.015)
    ap.add_argument("--draftable-drafter", type=str, default="",
                    help="Opt-in Moonshot #2 frozen 5L DMTP drafter (.jane or HF dir) for Draftable Target L_draft")
    ap.add_argument("--draft-kl-weight", type=float, default=0.0,
                    help="Weight for Draftable Target KL(p_student || q_frozen_drafter) (default 0.0 = OFF)")
    ap.add_argument("--draft-anchors", type=int, default=8,
                    help="Number of anchor positions per sequence sampled for L_draft (default 8)")
    ap.add_argument("--draft-ctx-taps", type=int, default=64,
                    help="Causal prefix tap window length for DMTP drafter (default 64 matching p64 drafters)")
    ap.add_argument("--draft-temp", type=float, default=1.0,
                    help="Temperature for Draftable Target KL (default 1.0)")
    ap.add_argument("--train-shared-expert", action="store_true", default=True)
    ap.add_argument("--routers-only", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true", default=False,
                    help="Opt-in non-reentrant gradient checkpointing (OFF by default on 288 GB B300)")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()
    if args.routers_only:
        args.train_shared_expert = False

    if args.self_test:
        run_self_test()
        return 0
    if not args.model_dir or not args.traces:
        ap.error("Provide --model-dir and --traces (or --self-test)")
    return run_b300_training(args)


if __name__ == "__main__":
    sys.exit(main())
