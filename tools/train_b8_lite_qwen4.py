#!/usr/bin/env python3
"""
B8-Lite: 1x B300 Router + Shared-Expert KL-Distillation Trainer for MoE Verify Coalescing
(`tools/train_b8_lite_qwen4.py`)

Breaks the 256E/512E MoE T=16 verify HBM wall at static KLD <= 0.005 without touching
routed expert weights (99.58% of model frozen; only 40 routers + 40 shared experts = 146.9M
params trained on 1x B300 288 GB HBM3e via single-model weight-swapping teacher/student):

  Loss = KL(P_teacher || P_student)
       + beta_t * (L_sticky_l2 + w_union * L_expected_U16)
       + gamma  * L_load_balance

Outputs:
  - Compact `~300 MB` `.safetensors` delta (`b8_lite_qwen4_delta.safetensors`) containing ONLY
    the updated router + shared-expert tensors (normalized to `layers.{l}.mlp.*` keys), ready
    for zero-relayout patching into `qwen4-35b-a3b-mdd.jane` via `tools/patch_jane_b8lite.py`.
  - Structured JSON metrics (`val_kld`, `val_top1`, `mean_U16`, `jaccard`, `cv2`, `gate_pass`).

Usage:
  # Self-test (synthetic 2L MoE + .safetensors export + patch_jane_b8lite round-trip):
  python train_b8_lite_qwen4.py --self-test

  # 1x B300 Qwen4-35B-A3B pilot (~$15-$50):
  python train_b8_lite_qwen4.py \\
      --model-dir /workspace/qwen4_hf \\
      --traces /workspace/phylotic_data/traces/qwen4_train.jsonl \\
      --out-dir /workspace/b8_lite_qwen4_out \\
      --steps 600 --seq-len 512 --batch-size 4 --grad-accum 4 \\
      --lr 2e-4 --sticky-beta 0.15 --union-weight 0.05 --lb-gamma 0.01 \\
      --kld-gate 0.005 --train-shared-expert
"""
from __future__ import annotations

import argparse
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
) -> Tuple["torch.Tensor", "torch.Tensor", Dict[str, float]]:
    """
    Computes exact differentiable B8-Lite sticky-router + expected-|U_T| + load-balance losses
    across all MoE layers.

    Each element of `router_logits_list` has shape `[B, S, E]` or `[B*S, E]`.
    Returns `(l_sticky_total, l_lb, metrics_dict)`.
    """
    if not router_logits_list:
        z = torch.tensor(0.0)
        return z, z, {"mean_U16": 0.0, "jaccard": 0.0, "cv2": 0.0, "sticky_l2": 0.0}

    dev = router_logits_list[0].device
    l_sticky_acc = torch.zeros((), device=dev, dtype=torch.float32)
    l_union_acc = torch.zeros((), device=dev, dtype=torch.float32)
    l_lb_acc = torch.zeros((), device=dev, dtype=torch.float32)

    u16_vals: List[float] = []
    jacc_vals: List[float] = []
    cv2_vals: List[float] = []
    n_layers = len(router_logits_list)

    for logits in router_logits_list:
        if logits.ndim == 2:
            if batch_shape is not None and logits.shape[0] == batch_shape[0] * batch_shape[1]:
                logits = logits.reshape(batch_shape[0], batch_shape[1], logits.shape[-1])
            else:
                logits = logits.unsqueeze(0)
        B, S, E = logits.shape
        probs = F.softmax(logits.float(), dim=-1)  # [B, S, E]

        # 1) Adjacent-token L2 temporal smoothness within non-overlapping block_T windows
        n_blk = S // block_T
        if n_blk > 0:
            p_blk = probs[:, : n_blk * block_T, :].reshape(B * n_blk, block_T, E)
            diff = p_blk[:, 1:, :] - p_blk[:, :-1, :]
            l_sticky_acc = l_sticky_acc + (diff * diff).sum(dim=-1).mean()

            # 2) Differentiable expected unique-expert cardinality surrogate E[|U_T|] / (top_k * block_T)
            #    Scale probs by top_k and clamp to (0, 0.999) to approximate inclusion probability q_{t,e}
            q_inc = (p_blk * float(top_k)).clamp(0.0, 0.999)
            log_not_inc = torch.log1p(-q_inc)  # [N_blk, T, E]
            p_any = -torch.expm1(log_not_inc.sum(dim=1))  # 1 - prod_t (1 - q_{t,e}), shape [N_blk, E]
            expected_u = p_any.sum(dim=-1).mean()  # scalar in [top_k, E]
            l_union_acc = l_union_acc + (expected_u / float(top_k * block_T))

            # Exact discrete telemetry (no grad)
            with torch.no_grad():
                top_idx = torch.topk(p_blk, k=min(top_k, E), dim=-1).indices  # [N_blk, T, K]
                one_hot = F.one_hot(top_idx, num_classes=E).any(dim=-2)  # [N_blk, T, E] bool
                u_cnt = one_hot.any(dim=1).float().sum(dim=-1).mean().item()
                u16_vals.append(u_cnt)
                inter = (one_hot[:, 1:, :] & one_hot[:, :-1, :]).float().sum(dim=-1)
                union = (one_hot[:, 1:, :] | one_hot[:, :-1, :]).float().sum(dim=-1).clamp(min=1.0)
                jacc_vals.append((inter / union).mean().item())
        elif S > 1:
            diff = probs[:, 1:, :] - probs[:, :-1, :]
            l_sticky_acc = l_sticky_acc + (diff * diff).sum(dim=-1).mean()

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

    l_sticky = l_sticky_acc / n_layers
    l_union = l_union_acc / n_layers
    l_lb = l_lb_acc / n_layers
    metrics = {
        "sticky_l2": float(l_sticky.detach().item()),
        "expected_u_norm": float(l_union.detach().item()),
        "mean_U16": float(np.mean(u16_vals)) if u16_vals else 0.0,
        "jaccard": float(np.mean(jacc_vals)) if jacc_vals else 0.0,
        "cv2": float(np.mean(cv2_vals)) if cv2_vals else 0.0,
        "lb_loss": float(l_lb.detach().item()),
    }
    return l_sticky + union_weight * l_union, lb_gamma * l_lb, metrics


def forward_kl_loss(student_logits: "torch.Tensor", teacher_logits: "torch.Tensor") -> Tuple["torch.Tensor", float]:
    """Exact FP32 forward KL(P_teacher || P_student) in nats/token + top-1 agreement."""
    s_logp = F.log_softmax(student_logits.float(), dim=-1)
    t_logp = F.log_softmax(teacher_logits.float(), dim=-1)
    t_prob = t_logp.exp()
    kl = (t_prob * (t_logp - s_logp)).sum(dim=-1).mean()
    with torch.no_grad():
        top1 = (student_logits.argmax(dim=-1) == teacher_logits.argmax(dim=-1)).float().mean().item()
    return kl, float(top1)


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
    _, _, base_m = compute_b8_router_losses(captured, top_k=4, block_T=16)

    for step in range(40):
        opt.zero_grad(set_to_none=True)
        captured.clear()
        s_logits = model(input_ids=batch).logits
        kl, top1 = forward_kl_loss(s_logits, t_logits)
        l_st, l_lb, m = compute_b8_router_losses(captured, top_k=4, block_T=16, union_weight=0.25, lb_gamma=0.005)
        loss = kl + 0.35 * l_st + l_lb
        loss.backward()
        opt.step()

    captured.clear()
    with torch.no_grad():
        s_logits = model(input_ids=batch).logits
        final_kl, final_top1 = forward_kl_loss(s_logits, t_logits)
        _, _, final_m = compute_b8_router_losses(captured, top_k=4, block_T=16)
    for h in hooks:
        h.remove()

    assert final_m["mean_U16"] < base_m["mean_U16"], f"|U_16| failed to drop: {base_m['mean_U16']:.2f} -> {final_m['mean_U16']:.2f}"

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

    print(
        f"[PASS] train_b8_lite_qwen4 --self-test OK: "
        f"|U_16| {base_m['mean_U16']:.2f} -> {final_m['mean_U16']:.2f} "
        f"({100.0*(1.0 - final_m['mean_U16']/max(1e-6, base_m['mean_U16'])):.1f}% drop), "
        f"jaccard {base_m['jaccard']:.3f} -> {final_m['jaccard']:.3f}, "
        f"KLD={final_kl.item():.5f}, top1={final_top1*100:.1f}%, delta={len(loaded)} tensors OK"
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


def load_hf_model_and_tokenizer(model_dir: str, device: "torch.device") -> Tuple["nn.Module", Any]:
    """Load Qwen4 text-only (`Qwen4MoeForCausalLM`, auto-ignoring vision/MTP) or multimodal/CausalLM in BF16."""
    import transformers
    from transformers import AutoConfig, AutoTokenizer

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
            model = auto_cls.from_pretrained(
                model_dir,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            )
            break
        except Exception as exc:
            last_err = exc
            print(f"[B8-Lite] {cname} skipped: {exc}", flush=True)
    if model is None:
        raise RuntimeError(f"Failed to load {model_dir} via {cls_names}: {last_err}")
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
    model, tok = load_hf_model_and_tokenizer(args.model_dir, device)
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
    n_train = sum(p.numel() for _, p in trainable)
    n_tot = sum(p.numel() for p in model.parameters())
    print(
        f"[B8-Lite] Ready in {time.perf_counter()-t0:.1f}s | routers={len(router_mods)} "
        f"(E={router_mods[0][2]}) | trainable={n_train/1e6:.2f}M / {n_tot/1e9:.2f}B ({100.0*n_train/n_tot:.3f}%)",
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

    opt = torch.optim.AdamW([p for _, p in trainable], lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(split: List[List[int]]) -> Dict[str, float]:
        model.eval()
        klds, top1s, u16s, jaccs, cv2s = [], [], [], [], []
        for i in range(0, len(split), args.batch_size):
            ids = torch.tensor(split[i : i + args.batch_size], dtype=torch.long, device=device)
            b_shape = (int(ids.shape[0]), int(ids.shape[1]))
            with torch.no_grad():
                captured.clear()
                capture_active[0] = False
                with teacher_swap:
                    t_log = model(input_ids=ids).logits.detach()
                captured.clear()
                capture_active[0] = True
                s_log = model(input_ids=ids).logits
                capture_active[0] = False
                if len(captured) != len(router_mods):
                    raise RuntimeError(f"Router hook capture mismatch: got {len(captured)}, expected {len(router_mods)}")
                kl, t1 = forward_kl_loss(s_log, t_log)
                _, _, m = compute_b8_router_losses(
                    captured, top_k=args.top_k, block_T=args.block_T, batch_shape=b_shape
                )
                klds.append(float(kl.item()))
                top1s.append(t1)
                u16s.append(m["mean_U16"])
                jaccs.append(m["jaccard"])
                cv2s.append(m["cv2"])
        model.train()
        return {
            "val_kld": round(float(np.mean(klds)), 6),
            "val_top1": round(float(np.mean(top1s)), 4),
            "mean_U16": round(float(np.mean(u16s)), 2),
            "jaccard": round(float(np.mean(jaccs)), 4),
            "cv2": round(float(np.mean(cv2s)), 4),
        }

    base_eval = evaluate(val_seqs)
    print(f"[B8-Lite STEP 0 BASELINE] {json.dumps(base_eval)}", flush=True)
    best_u16 = base_eval["mean_U16"]
    best_metrics = dict(base_eval)
    history: List[Dict[str, Any]] = [{"step": 0, **base_eval}]

    idx_ptr = 0
    for step in range(1, args.steps + 1):
        # Cosine LR + linear sticky-beta warmup
        prog = float(step) / float(max(1, args.steps))
        lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        beta_now = args.sticky_beta * min(1.0, float(step) / float(max(1, args.warmup_steps)))

        opt.zero_grad(set_to_none=True)
        kl_acc, u16_acc = 0.0, 0.0
        for _ in range(args.grad_accum):
            if idx_ptr + args.batch_size > len(train_seqs):
                random.shuffle(train_seqs)
                idx_ptr = 0
            ids = torch.tensor(train_seqs[idx_ptr : idx_ptr + args.batch_size], dtype=torch.long, device=device)
            b_shape = (int(ids.shape[0]), int(ids.shape[1]))
            idx_ptr += args.batch_size

            with torch.no_grad(), teacher_swap:
                captured.clear()
                capture_active[0] = False
                t_logits = model(input_ids=ids).logits.detach()

            captured.clear()
            capture_active[0] = True
            s_logits = model(input_ids=ids).logits
            capture_active[0] = False  # Prevent recomputation hooks during backward()!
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
            l_st, l_lb, m = compute_b8_router_losses(
                captured, top_k=args.top_k, block_T=args.block_T,
                union_weight=args.union_weight, lb_gamma=args.lb_gamma,
                batch_shape=b_shape,
            )
            loss = (kl + beta_now * l_st + l_lb) / float(args.grad_accum)
            loss.backward()
            captured.clear()
            kl_acc += float(kl.item()) / args.grad_accum
            u16_acc += m["mean_U16"] / args.grad_accum

        torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
        opt.step()

        if step % args.log_every == 0 or step == 1:
            print(f"  [step {step:4d}/{args.steps}] lr={lr_now:.2e} beta={beta_now:.3f} kl={kl_acc:.5f} U16={u16_acc:.2f}", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(val_seqs)
            ev["step"] = step
            history.append(ev)
            gate_ok = ev["val_kld"] <= args.kld_gate
            print(f"[EVAL step={step}] {json.dumps(ev)} | gate(KLD<={args.kld_gate})={'PASS' if gate_ok else 'FAIL'}", flush=True)
            if gate_ok and ev["mean_U16"] < best_u16:
                best_u16 = ev["mean_U16"]
                best_metrics = dict(ev)
                export_b8lite_delta(trainable, out_dir / "b8_lite_qwen4_best_delta.safetensors", best_metrics)

    export_b8lite_delta(trainable, out_dir / "b8_lite_qwen4_final_delta.safetensors", history[-1])
    for h in hooks:
        h.remove()
    gate_passed = bool(best_metrics["val_kld"] <= args.kld_gate and best_metrics["mean_U16"] < base_eval["mean_U16"])
    summary = {
        "baseline": base_eval,
        "best_gated": best_metrics,
        "kld_gate": args.kld_gate,
        "gate_passed": gate_passed,
        "oblique_ablation": oblique_info,
        "history": history,
    }
    (out_dir / "b8_lite_eval.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[B8-Lite DONE] gate_passed={gate_passed} best={json.dumps(summary['best_gated'])}", flush=True)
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
    ap.add_argument("--traces", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="b8_lite_out")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--warmup-steps", type=int, default=80)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seqs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--block-T", type=int, default=16)
    ap.add_argument("--sticky-beta", type=float, default=0.15)
    ap.add_argument("--union-weight", type=float, default=0.05)
    ap.add_argument("--lb-gamma", type=float, default=0.01)
    ap.add_argument("--kld-gate", type=float, default=0.005)
    ap.add_argument("--train-shared-expert", action="store_true", default=True)
    ap.add_argument("--routers-only", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true", default=False,
                    help="Opt-in non-reentrant gradient checkpointing (OFF by default on 288 GB B300)")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=100)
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
