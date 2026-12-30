#!/usr/bin/env python3
"""
B8-Lite: 1x B300 Router + Router-Bias KL-Distillation Trainer for Mistral 5 Nano 95B (`NemoChonk`)
(`tools/train_b8_lite_nano.py`)

Self-contained exact PyTorch forward + Triton `sm_103` MXFP4 frozen-weight grouped-GEMM trainer
for `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` (40 blocks: 32 GDP P=3, 8 NoPE MQA+DSA,
28 Shortcut Latent-MoE blocks `layers.{3..30}` with E=512/K=10 DS3_SIGMOID_SCORE_BIAS, 4 dense FFNs,
3-stream wide residual).

Keeps all 14,336 routed experts in native packed MXFP4 (`47.8 GB`) + BF16 dense trunk (`~8.5 GB`)
= `~56.3 GB` total model weights on 1x B300 288 GB HBM3e, training ONLY the 56 exact FP16/FP32
router tensors (`44.05M` params = `0.046%` of 95.2B):
  - `layers.{3..30}.ffn.gate.weight`   (`[512, 3072]`, patched as exact FP16 into `.jane`)
  - `layers.{3..30}.ffn.router_biases` (`[512]`,       patched as exact FP32 into `.jane`)
  -> ZERO EXL3 re-quantization required in `tools/patch_jane_b8lite.py`!
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import json
import math
import random
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
    _AutogradFunctionBase: Any = torch.autograd.Function
    _NNModuleBase: Any = nn.Module
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False
    _AutogradFunctionBase = object
    _NNModuleBase = object

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = _HAS_TORCH
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def disable_b300_cudnn_sdp() -> bool:
    if not _HAS_TORCH or not torch.cuda.is_available():
        return False
    be = getattr(torch.backends, "cuda", None)
    if be is not None and hasattr(be, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
        return True
    return False


def save_safetensors_numpy(tensors: Dict[str, np.ndarray], path: Path, metadata: Optional[Dict[str, str]] = None) -> None:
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


# ============================================================================
# Tekken Tokenizer Loader (`tekken.json` + `tiktoken`)
# ============================================================================
class TekkenTokenizerLite:
    def __init__(self, tekken_path: Path):
        import tiktoken

        data = json.loads(tekken_path.read_text(encoding="utf-8"))
        cfg = data["config"]
        self.num_special = int(cfg.get("default_num_special_tokens", 1000))
        self.vocab_size = int(cfg.get("default_vocab_size", 262144))
        pattern = cfg["pattern"]
        n_bpe = self.vocab_size - self.num_special
        mergeable_ranks: Dict[bytes, int] = {}
        for item in data["vocab"][:n_bpe]:
            rank = int(item["rank"])
            tok_bytes = base64.b64decode(item["token_bytes"])
            mergeable_ranks[tok_bytes] = rank
        self.special_to_id: Dict[str, int] = {}
        self.id_to_special: Dict[int, str] = {}
        for sp in data.get("special_tokens", []):
            r = int(sp["rank"])
            s = str(sp["token_str"])
            self.special_to_id[s] = r
            self.id_to_special[r] = s
        self.bos_token_id = self.special_to_id.get("<s>", 1)
        self.eos_token_id = self.special_to_id.get("</s>", 2)
        self._enc = tiktoken.Encoding(
            name="tekken_v15",
            pat_str=pattern,
            mergeable_ranks=mergeable_ranks,
            special_tokens={},
        )

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        raw = self._enc.encode(text, disallowed_special=())
        ids = [r + self.num_special for r in raw]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        parts: List[str] = []
        bpe_buf: List[int] = []

        def _flush():
            if bpe_buf:
                parts.append(self._enc.decode(bpe_buf))
                bpe_buf.clear()

        for tid in ids:
            tid = int(tid)
            if tid < self.num_special:
                _flush()
                parts.append(self.id_to_special.get(tid, f"<sp:{tid}>"))
            else:
                bpe_buf.append(tid - self.num_special)
        _flush()
        return "".join(parts)


# ============================================================================
# Exact MXFP4 Dequant (PyTorch ref + Triton `sm_103` Frozen-Weight Grouped GEMM)
# ============================================================================
_E2M1_TABLE = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def dequant_mxfp4_torch(q4_u8: torch.Tensor, sc_u8: torch.Tensor, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Reference PyTorch MXFP4 (`E2M1` g32 `UE8M0`) dequant: `[..., Out, In//2]` -> `[..., Out, In]`."""
    if dtype is None:
        dtype = torch.float32
    lut = torch.tensor(_E2M1_TABLE, device=q4_u8.device, dtype=torch.float32)
    lo = lut[(q4_u8 & 0x0F).to(torch.long)]
    hi = lut[((q4_u8 >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack([lo, hi], dim=-1).reshape(*q4_u8.shape[:-1], q4_u8.shape[-1] * 2)
    sc_i32 = sc_u8.to(torch.int32)
    sc_f32 = torch.where(
        sc_i32 > 0,
        (sc_i32 << 23).view(torch.float32),
        torch.full_like(sc_i32, 2.0 ** -127, dtype=torch.float32),
    )
    vals = vals.reshape(*q4_u8.shape[:-1], -1, 32) * sc_f32.unsqueeze(-1)
    return vals.reshape(*q4_u8.shape[:-1], q4_u8.shape[-1] * 2).to(dtype)


if _HAS_TRITON:
    @triton.jit
    def _e2m1_decode(nib):
        # nib: uint8 in 0..15 -> float32 exact E2M1 value
        sign = tl.where((nib & 8) != 0, -1.0, 1.0)
        exp = (nib >> 1) & 3
        man = (nib & 1).to(tl.float32)
        mag = tl.where(
            exp == 0,
            man * 0.5,
            tl.where(
                exp == 1,
                1.0 + man * 0.5,
                tl.where(exp == 2, 2.0 + man * 1.0, 4.0 + man * 2.0),
            ),
        )
        return sign * mag

    @triton.jit
    def _ue8m0_to_f32(sc_u8):
        sc_i32 = sc_u8.to(tl.int32)
        bits = tl.where(sc_i32 > 0, sc_i32 << 23, 0x00400000)  # 0 -> 2^-127 approx subnormal, >0 exact 2^(e-127)
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _mxfp4_grouped_mm_fwd_kernel(
        A_ptr, Wq_ptr, Ws_ptr, C_ptr, offs_ptr,
        stride_am, stride_ak,
        stride_qe, stride_qn, stride_qk,
        stride_se, stride_sn, stride_sk,
        stride_cm, stride_cn,
        K, N,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K_HALF: tl.constexpr,
    ):
        # Computes C[start:end, :] = A[start:end, :] @ dequant(W[e, :, :]).T
        # BLOCK_K = 2 * BLOCK_K_HALF (must be multiple of 32, e.g. BLOCK_K_HALF=32 -> BLOCK_K=64 = 2 g32 blocks)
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
        offs_kh = tl.arange(0, BLOCK_K_HALF).to(tl.int64)
        mask_m = (m_off + tl.arange(0, BLOCK_M)) < m_len
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        wq_base = Wq_ptr + pid_e.to(tl.int64) * stride_qe
        ws_base = Ws_ptr + pid_e.to(tl.int64) * stride_se
        K_half = K // 2

        for kh0 in range(0, K_half, BLOCK_K_HALF):
            kh = kh0 + offs_kh
            mask_kh = kh < K_half
            # Load packed bytes [BLOCK_N, BLOCK_K_HALF]
            qb = tl.load(
                wq_base + offs_n[:, None] * stride_qn + kh[None, :] * stride_qk,
                mask=mask_n[:, None] & mask_kh[None, :],
                other=0,
            )
            # Scale index per byte: each g32 block covers 16 bytes -> kh // 16
            ks = kh >> 4
            sc_u8 = tl.load(
                ws_base + offs_n[:, None] * stride_sn + ks[None, :] * stride_sk,
                mask=mask_n[:, None] & mask_kh[None, :],
                other=127,
            )
            sc = _ue8m0_to_f32(sc_u8)
            b_lo = (_e2m1_decode(qb & 0x0F) * sc).to(tl.bfloat16)       # [BLOCK_N, BLOCK_K_HALF]
            b_hi = (_e2m1_decode((qb >> 4) & 0x0F) * sc).to(tl.bfloat16)

            k_even = kh * 2
            k_odd = k_even + 1
            a_even = tl.load(
                A_ptr + offs_m[:, None] * stride_am + k_even[None, :] * stride_ak,
                mask=mask_m[:, None] & mask_kh[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            a_odd = tl.load(
                A_ptr + offs_m[:, None] * stride_am + k_odd[None, :] * stride_ak,
                mask=mask_m[:, None] & mask_kh[None, :],
                other=0.0,
            ).to(tl.bfloat16)

            acc = tl.dot(a_even, tl.trans(b_lo), acc)
            acc = tl.dot(a_odd, tl.trans(b_hi), acc)

        c = acc.to(C_ptr.dtype.element_ty)
        tl.store(
            C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            c,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _mxfp4_grouped_mm_bwd_kernel(
        G_ptr, Wq_ptr, Ws_ptr, DX_ptr, offs_ptr,
        stride_gm, stride_gk,
        stride_qe, stride_qk, stride_qn,
        stride_se, stride_sk, stride_sn,
        stride_xm, stride_xn,
        K_out, N_in,
        BLOCK_M: tl.constexpr, BLOCK_N_HALF: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        # Computes DX[start:end, 0:N_in] = G[start:end, 0:K_out] @ dequant(W[e, 0:K_out, 0:N_in])
        # BLOCK_N_HALF=32 -> covers 64 input cols (32 even + 32 odd, 2 g32 blocks)
        pid_e = tl.program_id(0)
        pid_nh = tl.program_id(1)
        pid_m = tl.program_id(2)

        start = tl.load(offs_ptr + pid_e - 1, mask=pid_e > 0, other=0)
        end = tl.load(offs_ptr + pid_e)
        m_len = end - start
        m_off = pid_m * BLOCK_M
        if m_off >= m_len:
            return

        N_half = N_in // 2
        offs_m = (start + m_off + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_nh = (pid_nh * BLOCK_N_HALF + tl.arange(0, BLOCK_N_HALF)).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        mask_m = (m_off + tl.arange(0, BLOCK_M)) < m_len
        mask_nh = offs_nh < N_half
        offs_ns = offs_nh >> 4

        acc_even = tl.zeros((BLOCK_M, BLOCK_N_HALF), dtype=tl.float32)
        acc_odd = tl.zeros((BLOCK_M, BLOCK_N_HALF), dtype=tl.float32)
        wq_base = Wq_ptr + pid_e.to(tl.int64) * stride_qe
        ws_base = Ws_ptr + pid_e.to(tl.int64) * stride_se

        for k0 in range(0, K_out, BLOCK_K):
            kk = k0 + offs_k
            mask_k = kk < K_out
            g_tile = tl.load(
                G_ptr + offs_m[:, None] * stride_gm + kk[None, :] * stride_gk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            qb = tl.load(
                wq_base + kk[:, None] * stride_qk + offs_nh[None, :] * stride_qn,
                mask=mask_k[:, None] & mask_nh[None, :],
                other=0,
            )
            sc_u8 = tl.load(
                ws_base + kk[:, None] * stride_sk + offs_ns[None, :] * stride_sn,
                mask=mask_k[:, None] & mask_nh[None, :],
                other=127,
            )
            sc = _ue8m0_to_f32(sc_u8)
            b_lo = (_e2m1_decode(qb & 0x0F) * sc).to(tl.bfloat16)
            b_hi = (_e2m1_decode((qb >> 4) & 0x0F) * sc).to(tl.bfloat16)
            acc_even = tl.dot(g_tile, b_lo, acc_even)
            acc_odd = tl.dot(g_tile, b_hi, acc_odd)

        n_even = offs_nh * 2
        n_odd = n_even + 1
        tl.store(
            DX_ptr + offs_m[:, None] * stride_xm + n_even[None, :] * stride_xn,
            acc_even.to(DX_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_nh[None, :],
        )
        tl.store(
            DX_ptr + offs_m[:, None] * stride_xm + n_odd[None, :] * stride_xn,
            acc_odd.to(DX_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_nh[None, :],
        )


def _run_mxfp4_grouped_mm_fwd(inp: torch.Tensor, w_q4: torch.Tensor, w_sc: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    S, K = inp.shape
    E, N, K_half = w_q4.shape
    assert K == K_half * 2
    out = torch.zeros((S, N), device=inp.device, dtype=inp.dtype)
    if S == 0 or E == 0:
        return out
    offs_i32 = offs.to(torch.int32).contiguous()
    if inp.is_cuda and _HAS_TRITON:
        counts = torch.empty_like(offs_i32)
        counts[0] = offs_i32[0]
        if E > 1:
            counts[1:] = offs_i32[1:] - offs_i32[:-1]
        max_m = int(counts.max().item())
        if max_m <= 0:
            return out
        BM, BN, BKH = 64, 64, 32
        grid = (E, triton.cdiv(N, BN), triton.cdiv(max_m, BM))
        _mxfp4_grouped_mm_fwd_kernel[grid](
            inp, w_q4, w_sc, out, offs_i32,
            inp.stride(0), inp.stride(1),
            w_q4.stride(0), w_q4.stride(1), w_q4.stride(2),
            w_sc.stride(0), w_sc.stride(1), w_sc.stride(2),
            out.stride(0), out.stride(1),
            K, N, BM, BN, BKH,
        )
        return out
    # CPU / fallback
    s = 0
    for i, e in enumerate(offs_i32.tolist()):
        if s != e:
            wi = dequant_mxfp4_torch(w_q4[i], w_sc[i], dtype=inp.dtype)
            out[s:e] = inp[s:e] @ wi.T
            s = e
    return out


def _run_mxfp4_grouped_mm_bwd(grad_out: torch.Tensor, w_q4: torch.Tensor, w_sc: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    S, K_out = grad_out.shape
    E, Ko, N_half = w_q4.shape
    assert K_out == Ko
    N_in = N_half * 2
    dx = torch.zeros((S, N_in), device=grad_out.device, dtype=grad_out.dtype)
    if S == 0 or E == 0:
        return dx
    offs_i32 = offs.to(torch.int32).contiguous()
    if grad_out.is_cuda and _HAS_TRITON:
        counts = torch.empty_like(offs_i32)
        counts[0] = offs_i32[0]
        if E > 1:
            counts[1:] = offs_i32[1:] - offs_i32[:-1]
        max_m = int(counts.max().item())
        if max_m <= 0:
            return dx
        BM, BNH, BK = 64, 32, 64
        grid = (E, triton.cdiv(N_half, BNH), triton.cdiv(max_m, BM))
        _mxfp4_grouped_mm_bwd_kernel[grid](
            grad_out, w_q4, w_sc, dx, offs_i32,
            grad_out.stride(0), grad_out.stride(1),
            w_q4.stride(0), w_q4.stride(1), w_q4.stride(2),
            w_sc.stride(0), w_sc.stride(1), w_sc.stride(2),
            dx.stride(0), dx.stride(1),
            K_out, N_in, BM, BNH, BK,
        )
        return dx
    s = 0
    for i, e in enumerate(offs_i32.tolist()):
        if s != e:
            wi = dequant_mxfp4_torch(w_q4[i], w_sc[i], dtype=grad_out.dtype)
            dx[s:e] = grad_out[s:e] @ wi
            s = e
    return dx


class _FrozenMXFP4GroupedMM(_AutogradFunctionBase):
    @staticmethod
    def forward(ctx, inp: torch.Tensor, w_q4: torch.Tensor, w_sc: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(w_q4, w_sc, offs)
        return _run_mxfp4_grouped_mm_fwd(inp, w_q4, w_sc, offs)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w_q4, w_sc, offs = ctx.saved_tensors
        dx = _run_mxfp4_grouped_mm_bwd(grad_out.contiguous(), w_q4, w_sc, offs)
        return dx, None, None, None


# ============================================================================
# Exact NemoChonk Building Blocks (WideResidual, GDP P=3 Chunked WY, NoPE MQA,
# Clamped ReLU^2, Shortcut Latent-MoE with DS3_SIGMOID_SCORE_BIAS)
# ============================================================================
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def clamped_relu2(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    xf = x.float()
    y = F.relu(clamp_scale * torch.tanh(xf / clamp_scale))
    return (y * y).to(x.dtype)


def wide_read(streams: torch.Tensor, read_logit: torch.Tensor, norm_w: Optional[torch.Tensor] = None, eps: float = 1e-5) -> torch.Tensor:
    a = torch.sigmoid(read_logit.float()).view(1, 1, 3, 1)
    y = (streams * a).sum(dim=2)  # [B, T, H] FP32
    if norm_w is not None:
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + eps) * norm_w.float()
    return y


def wide_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float = 0.1,
) -> torch.Tensor:
    w = (2.0 * torch.sigmoid(write_logit.float())).view(1, 1, 3, 1)
    g = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).view(1, 1, 3, 1)
    return streams * g + update.float().unsqueeze(2) * w


def causal_conv1d_silu_k4(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Depthwise causal conv1d (K=4, left-pad=3) + SiLU matching `gdp_causal_conv1d_silu_k4_kernel`."""
    # x: [B, T, C], weight: [C, 4]
    xt = x.transpose(1, 2)  # [B, C, T]
    xp = F.pad(xt, (3, 0))
    y = F.conv1d(xp, weight.to(xt.dtype).unsqueeze(1), groups=weight.shape[0])
    return F.silu(y.transpose(1, 2))


def gdp_chunked_wy_p3(
    q: torch.Tensor,       # [B, T, H, Dk] FP32 (already L2-normed & scaled by Dk^-0.5)
    k: torch.Tensor,       # [B, T, H, P, Dk] FP32 (already L2-normed)
    v: torch.Tensor,       # [B, T, H, P, Dv] FP32
    beta: torch.Tensor,    # [B, T, H, P] FP32 (already sigmoid)
    log_g: torch.Tensor,   # [B, T, H] FP32 (negative log-decay per token)
    chunk_size: int = 16,
) -> torch.Tensor:
    """
    Exact Chunked WY Gated DeltaProduct (P=3 Householder updates per token) in FP32.
    Returns `o` of shape `[B, T, H, Dv]` FP32, bit-accurate to sequential Householder recurrence.
    """
    B, T, H, Dk = q.shape
    P = k.shape[3]
    Dv = v.shape[-1]
    pad_t = (chunk_size - (T % chunk_size)) % chunk_size
    if pad_t > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, pad_t))
        k = F.pad(k, (0, 0, 0, 0, 0, 0, 0, pad_t))
        v = F.pad(v, (0, 0, 0, 0, 0, 0, 0, pad_t))
        beta = F.pad(beta, (0, 0, 0, 0, 0, pad_t))
        log_g = F.pad(log_g, (0, 0, 0, pad_t))
    Tp = q.shape[1]
    N_chk = Tp // chunk_size
    M = chunk_size * P  # 48 steps per chunk

    # Reshape to [B, H, N_chk, C, ...]
    qc = q.permute(0, 2, 1, 3).reshape(B, H, N_chk, chunk_size, Dk)
    kc = k.permute(0, 2, 1, 3, 4).reshape(B, H, N_chk, M, Dk)
    vc = v.permute(0, 2, 1, 3, 4).reshape(B, H, N_chk, M, Dv)
    bc = beta.permute(0, 2, 1, 3).reshape(B, H, N_chk, M)
    gc_tok = log_g.permute(0, 2, 1).reshape(B, H, N_chk, chunk_size).cumsum(dim=-1)  # [B, H, N_chk, C]
    gc_step = gc_tok.unsqueeze(-1).expand(B, H, N_chk, chunk_size, P).reshape(B, H, N_chk, M)

    # Strictly lower-triangular 48x48 WY system (all chunks solved in parallel!):
    # A[m, j] = exp(gc_step[m] - gc_step[j]) * beta[m] * (k[m] . k[j]) for j < m
    alpha = kc * bc.unsqueeze(-1)   # [B, H, N_chk, M, Dk]
    u_rhs = vc * bc.unsqueeze(-1)   # [B, H, N_chk, M, Dv]
    diff_g = (gc_step.unsqueeze(-1) - gc_step.unsqueeze(-2)).clamp(max=0.0)  # [B, H, N_chk, M, M]
    tril_strict = torch.tril(torch.ones((M, M), device=q.device, dtype=torch.bool), diagonal=-1)
    A = torch.matmul(alpha, kc.transpose(-2, -1)) * torch.exp(diff_g)
    A = A.masked_fill(~tril_strict, 0.0)
    eye_M = torch.eye(M, device=q.device, dtype=torch.float32)
    L_mat = eye_M + A  # unit lower-triangular [B, H, N_chk, M, M]

    # Solve L W = alpha * exp(gc_step), L U = u_rhs in ONE batched TRSM!
    rhs_w = alpha * torch.exp(gc_step).unsqueeze(-1)
    rhs_cat = torch.cat([rhs_w, u_rhs], dim=-1)  # [B, H, N_chk, M, Dk + Dv]
    sol = torch.linalg.solve_triangular(L_mat, rhs_cat, upper=False, unitriangular=True)
    W_all = sol[..., :Dk]  # [B, H, N_chk, M, Dk]
    U_all = sol[..., Dk:]  # [B, H, N_chk, M, Dv]

    # Precompute intra-chunk causal QK mask [C, M]: token c attends to steps j <= c*P + (P-1)
    tok_idx = torch.arange(chunk_size, device=q.device)
    step_tok = torch.arange(M, device=q.device) // P
    qk_mask = step_tok.unsqueeze(0) <= tok_idx.unsqueeze(1)  # [C, M]
    qk_diff = (gc_tok.unsqueeze(-1) - gc_step.unsqueeze(-2)).clamp(max=0.0)  # [B, H, N_chk, C, M]
    QK_all = (torch.matmul(qc, kc.transpose(-2, -1)) * torch.exp(qk_diff)).masked_fill(~qk_mask, 0.0)
    q_decay_all = qc * torch.exp(gc_tok).unsqueeze(-1)  # [B, H, N_chk, C, Dk]
    end_g = gc_tok[..., -1]  # [B, H, N_chk]
    k_end_decay_all = kc * torch.exp((end_g.unsqueeze(-1) - gc_step).clamp(max=0.0)).unsqueeze(-1)  # [B, H, N_chk, M, Dk]
    chunk_decay_all = torch.exp(end_g).unsqueeze(-1).unsqueeze(-1)  # [B, H, N_chk, 1, 1]

    # Inter-chunk sequential scan (only N_chk = T/16 steps!)
    S = torch.zeros((B, H, Dk, Dv), device=q.device, dtype=torch.float32)
    outs = []
    for ci in range(N_chk):
        v_new = U_all[:, :, ci] - torch.matmul(W_all[:, :, ci], S)  # [B, H, M, Dv]
        o_c = torch.matmul(q_decay_all[:, :, ci], S) + torch.matmul(QK_all[:, :, ci], v_new)  # [B, H, C, Dv]
        outs.append(o_c)
        S = S * chunk_decay_all[:, :, ci] + torch.matmul(k_end_decay_all[:, :, ci].transpose(-2, -1), v_new)

    out = torch.cat(outs, dim=2)  # [B, H, Tp, Dv]
    return out[:, :, :T, :].permute(0, 2, 1, 3).contiguous()


def parse_hybrid_layer_pattern(pattern: str) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    for sub_idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            blocks.append({
                "block_idx": len(blocks),
                "mixer_sub_idx": sub_idx,
                "ffn_sub_idx": None,
                "mixer_type": "gdp" if ch == "M" else "sparse_mqa",
                "ffn_type": "none",
            })
        elif ch in ("-", "E"):
            blocks[-1]["ffn_type"] = "dense" if ch == "-" else "moe"
            blocks[-1]["ffn_sub_idx"] = sub_idx
        else:
            raise ValueError(f"Unknown pattern char {ch!r}")
    return blocks


class NemoChonkBlock(_NNModuleBase):
    def __init__(self, spec: Dict[str, Any], params: Dict[str, Any]):
        super().__init__()
        self.block_idx = int(spec["block_idx"])
        self.mixer_sub_idx = int(spec["mixer_sub_idx"])
        self.ffn_sub_idx = spec["ffn_sub_idx"]
        self.mixer_type = str(spec["mixer_type"])
        self.ffn_type = str(spec["ffn_type"])
        self.H = int(params["dim"])
        self.eps = float(params.get("norm_eps", 1e-5))
        self.max_forget = float(params["residual"]["wide_residual"]["retention"]["max_forget"])
        self.clamp_scale = float(params.get("squared_relu_tanh_clamp_scale", 16.0))

        # Wide residual + mixer weights (populated directly from safetensors)
        self.attn_norm_w: nn.Parameter
        self.attn_read_logit: nn.Parameter
        self.attn_write_logit: nn.Parameter
        self.attn_ret_logit: nn.Parameter

        if self.mixer_type == "gdp":
            gcfg = params["gdp"]
            self.gdp_h = int(gcfg["n_qk_heads"])
            self.gdp_dk = int(gcfg["qk_head_dim"])
            self.gdp_dv = int(gcfg["v_head_dim"])
            self.gdp_p = int(gcfg["num_householder"])
        else:
            self.n_heads = int(params["n_heads"])
            self.n_kv_heads = int(params["n_kv_heads"])
            self.head_dim = int(params["head_dim"])

        if self.ffn_type == "moe":
            mcfg = params["moe"]
            self.E = int(mcfg["num_experts"])
            self.top_k = int(mcfg["num_experts_per_tok"])
            self.routed_scale = float(mcfg["routed_scale"])
            self.latent_dim = int(mcfg["expert_latent_dim"])
            self.moe_inter = int(mcfg["expert_hidden_dim"])
            # Trainable router tensors (populated as FP32 nn.Parameter)
            self.gate_weight: Optional[nn.Parameter] = None
            self.router_biases: Optional[nn.Parameter] = None

    def _run_gdp(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, Dk, Dv, P = self.gdp_h, self.gdp_dk, self.gdp_dv, self.gdp_p
        q = causal_conv1d_silu_k4(F.linear(x, self.wq), self.q_conv1d).view(B, T, H, Dk).float()
        k = causal_conv1d_silu_k4(F.linear(x, self.wk), self.k_conv1d).view(B, T, H, P, Dk).float()
        v = causal_conv1d_silu_k4(F.linear(x, self.wv), self.v_conv1d).view(B, T, H, P, Dv).float()
        q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * (Dk ** -0.5)
        k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(F.linear(x, self.w_beta).float()).view(B, T, H, P)
        neg_exp_a = -torch.exp(self.A_log.float()).view(1, 1, H)
        log_g = neg_exp_a * F.softplus(F.linear(x, self.w_decay).float() + self.dt_bias.float().view(1, 1, H))
        if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
            o = torch.utils.checkpoint.checkpoint(
                gdp_chunked_wy_p3, q, k, v, beta, log_g, 32, use_reentrant=False
            )  # [B, T, H, Dv] FP32
        else:
            o = gdp_chunked_wy_p3(q, k, v, beta, log_g, chunk_size=32)  # [B, T, H, Dv] FP32
        z = F.linear(x, self.wo_gate).float().view(B, T, H, Dv)
        o = o * F.silu(z)
        # Gate-first per-head RMSNorm across Dv=64
        o = o * torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.o_norm_w.float().view(1, 1, H, Dv)
        return F.linear(o.reshape(B, T, H * Dv).to(x.dtype), self.wo)

    def _run_sparse_mqa(self, x: torch.Tensor) -> torch.Tensor:
        # At seq_len <= 2048, DSA topk=2048 covers 100% of causal positions -> exact causal NoPE MQA!
        B, T, _ = x.shape
        q = F.linear(x, self.wq).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = F.linear(x, self.wk).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = F.linear(x, self.wv).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.n_kv_heads != self.n_heads:
            k = k.expand(B, self.n_heads, T, self.head_dim)
            v = v.expand(B, self.n_heads, T, self.head_dim)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.head_dim ** -0.5)
        return F.linear(o.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim), self.wo)

    def _run_routed_moe(self, x_alt: torch.Tensor, capture_list: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None) -> torch.Tensor:
        B, T, _ = x_alt.shape
        x_flat = x_alt.reshape(B * T, self.H)
        # Router (FP32 logits + DS3_SIGMOID_SCORE_BIAS)
        r_logits = F.linear(x_flat.float(), self.gate_weight.float())  # [BT, E] FP32
        r_biases = self.router_biases.float()
        if capture_list is not None:
            capture_list.append((r_logits.view(B, T, self.E), r_biases))

        scores = torch.sigmoid(r_logits)  # [BT, E]
        sel_scores = scores + r_biases.unsqueeze(0)
        top_idx = torch.topk(sel_scores, k=self.top_k, dim=-1).indices  # [BT, K]
        w_raw = scores.gather(-1, top_idx)
        top_w = (w_raw / w_raw.sum(dim=-1, keepdim=True).clamp(min=1e-20)) * self.routed_scale  # [BT, K] FP32

        # Latent down projection
        lat_in = F.linear(x_flat, self.routed_down_w)  # [BT, L]

        # Sort by expert for Triton MXFP4 grouped GEMM
        S_tok = B * T
        K = self.top_k
        eids = top_idx.reshape(-1)
        eids_g, perm = torch.sort(eids)
        lat_g = lat_in[perm // K]
        counts = torch.bincount(eids_g, minlength=self.E).to(torch.int32)
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)

        h1 = _FrozenMXFP4GroupedMM.apply(lat_g.to(torch.bfloat16), self.exp_w1_q4, self.exp_w1_sc, offs)
        h1 = clamped_relu2(h1, self.clamp_scale)
        h2 = _FrozenMXFP4GroupedMM.apply(h1.to(torch.bfloat16), self.exp_w2_q4, self.exp_w2_sc, offs)

        # Unsort & weighted sum (FP32 accumulation)
        if torch.is_grad_enabled() and h2.requires_grad:
            h2_u = torch.empty_like(h2).index_copy_(0, perm, h2)
        else:
            inv_p = torch.empty_like(perm)
            inv_p[perm] = torch.arange(perm.size(0), device=perm.device)
            h2_u = h2[inv_p]
        y_lat = (h2_u.view(S_tok, K, self.latent_dim).float() * top_w.unsqueeze(-1)).sum(dim=1)
        y_lat = rms_norm(y_lat, self.routed_norm_w, self.eps).to(x_flat.dtype)
        return F.linear(y_lat, self.routed_up_w).view(B, T, self.H)

    def forward(
        self,
        streams: torch.Tensor,
        capture_list: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        x_attn = wide_read(streams, self.attn_read_logit, self.attn_norm_w, self.eps).to(torch.bfloat16)
        x_alt = None
        if self.ffn_type == "moe":
            x_alt = wide_read(streams, self.shortcut_read_logit, self.shortcut_pre_norm_w, self.eps).to(torch.bfloat16)

        attn_out = self._run_gdp(x_attn) if self.mixer_type == "gdp" else self._run_sparse_mqa(x_attn)
        streams = wide_write(streams, attn_out, self.attn_write_logit, self.attn_ret_logit, self.max_forget)

        if self.ffn_type == "dense":
            x_ffn = wide_read(streams, self.ffn_read_logit, self.ffn_norm_w, self.eps).to(torch.bfloat16)
            ffn_out = F.linear(clamped_relu2(F.linear(x_ffn, self.ffn_w1), self.clamp_scale), self.ffn_w2)
            streams = wide_write(streams, ffn_out, self.ffn_write_logit, self.ffn_ret_logit, self.max_forget)
        elif self.ffn_type == "moe":
            x_ffn = wide_read(streams, self.ffn_read_logit, self.ffn_norm_w, self.eps).to(torch.bfloat16)
            shared_out = F.linear(clamped_relu2(F.linear(x_ffn, self.shared_w1), self.clamp_scale), self.shared_w2)
            routed_out = self._run_routed_moe(x_alt, capture_list=capture_list)  # type: ignore[arg-type]
            streams = wide_write(streams, routed_out + shared_out, self.ffn_write_logit, self.ffn_ret_logit, self.max_forget)

        return streams


class NemoChonkModel(_NNModuleBase):
    def __init__(self, model_dir: Path, device: torch.device):
        super().__init__()
        from safetensors import safe_open

        self.model_dir = model_dir
        self.params = json.loads((model_dir / "params.json").read_text(encoding="utf-8"))
        self.H = int(self.params["dim"])
        self.eps = float(self.params.get("norm_eps", 1e-5))
        self.specs = parse_hybrid_layer_pattern(self.params["hybrid_layer_pattern"])
        self.blocks = nn.ModuleList([NemoChonkBlock(sp, self.params) for sp in self.specs])

        idx = json.loads((model_dir / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        # Open each shard ONCE for blazing-fast loading
        shards: Dict[str, Any] = {}
        for sf_name in sorted(set(idx.values())):
            shards[sf_name] = safe_open(str(model_dir / sf_name), framework="pt", device="cpu")

        def get_t(key: str, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
            t = shards[idx[key]].get_tensor(key)
            if dtype is not None:
                t = t.to(dtype)
            return t.to(device)

        def reg_buf(mod: nn.Module, name: str, key: str, dtype: torch.dtype = torch.bfloat16) -> None:
            mod.register_buffer(name, get_t(key, dtype), persistent=False)

        # Top-level text weights
        reg_buf(self, "tok_embeddings", "tok_embeddings.weight", torch.bfloat16)
        reg_buf(self, "final_norm_w", "norm.weight", torch.float32)
        reg_buf(self, "readout_logit", "wide_residual_readout.read_logit", torch.float32)
        reg_buf(self, "output_w", "output.weight", torch.bfloat16)

        self.trainable_list: List[Tuple[str, nn.Parameter]] = []
        self.moe_blocks: List[NemoChonkBlock] = []

        for blk in self.blocks:
            ms = blk.mixer_sub_idx
            reg_buf(blk, "attn_norm_w", f"layers.{ms}.attention_norm.weight", torch.float32)
            reg_buf(blk, "attn_read_logit", f"layers.{ms}.attention_connection.reader.read_logit", torch.float32)
            reg_buf(blk, "attn_write_logit", f"layers.{ms}.attention_connection.writer.write_logit", torch.float32)
            reg_buf(blk, "attn_ret_logit", f"layers.{ms}.attention_connection.writer.discount.retention_logit", torch.float32)
            reg_buf(blk, "wq", f"layers.{ms}.attention.wq.weight", torch.bfloat16)
            reg_buf(blk, "wk", f"layers.{ms}.attention.wk.weight", torch.bfloat16)
            reg_buf(blk, "wv", f"layers.{ms}.attention.wv.weight", torch.bfloat16)
            reg_buf(blk, "wo", f"layers.{ms}.attention.wo.weight", torch.bfloat16)
            if blk.mixer_type == "gdp":
                reg_buf(blk, "q_conv1d", f"layers.{ms}.attention.q_conv1d.weight", torch.bfloat16)
                reg_buf(blk, "k_conv1d", f"layers.{ms}.attention.k_conv1d.weight", torch.bfloat16)
                reg_buf(blk, "v_conv1d", f"layers.{ms}.attention.v_conv1d.weight", torch.bfloat16)
                reg_buf(blk, "w_beta", f"layers.{ms}.attention.w_beta.weight", torch.bfloat16)
                reg_buf(blk, "w_decay", f"layers.{ms}.attention.w_decay.weight", torch.bfloat16)
                reg_buf(blk, "wo_gate", f"layers.{ms}.attention.wo_gate.weight", torch.bfloat16)
                reg_buf(blk, "A_log", f"layers.{ms}.attention.decay.A_log", torch.float32)
                reg_buf(blk, "dt_bias", f"layers.{ms}.attention.decay.dt_bias", torch.float32)
                reg_buf(blk, "o_norm_w", f"layers.{ms}.attention.o_norm.weight", torch.float32)

            if blk.ffn_type == "dense":
                fs = int(blk.ffn_sub_idx)
                reg_buf(blk, "ffn_norm_w", f"layers.{fs}.ffn_norm.weight", torch.float32)
                reg_buf(blk, "ffn_read_logit", f"layers.{fs}.ffn_connection.reader.read_logit", torch.float32)
                reg_buf(blk, "ffn_write_logit", f"layers.{fs}.ffn_connection.writer.write_logit", torch.float32)
                reg_buf(blk, "ffn_ret_logit", f"layers.{fs}.ffn_connection.writer.discount.retention_logit", torch.float32)
                reg_buf(blk, "ffn_w1", f"layers.{fs}.ffn.ffn.w1.weight", torch.bfloat16)
                reg_buf(blk, "ffn_w2", f"layers.{fs}.ffn.ffn.w2.weight", torch.bfloat16)
            elif blk.ffn_type == "moe":
                # MoE weights live at mixer_sub_idx `ms` in Mistral consolidated checkpoints!
                reg_buf(blk, "ffn_norm_w", f"layers.{ms}.ffn_norm.weight", torch.float32)
                reg_buf(blk, "ffn_read_logit", f"layers.{ms}.ffn_connection.reader.read_logit", torch.float32)
                reg_buf(blk, "ffn_write_logit", f"layers.{ms}.ffn_connection.writer.write_logit", torch.float32)
                reg_buf(blk, "ffn_ret_logit", f"layers.{ms}.ffn_connection.writer.discount.retention_logit", torch.float32)
                reg_buf(blk, "shortcut_read_logit", f"layers.{ms}.shortcut_moe_reader.read_logit", torch.float32)
                reg_buf(blk, "shortcut_pre_norm_w", f"layers.{ms}.shortcut_moe_pre_norm.weight", torch.float32)
                reg_buf(blk, "routed_down_w", f"layers.{ms}.routed_expert_down_proj.weight", torch.bfloat16)
                reg_buf(blk, "routed_norm_w", f"layers.{ms}.routed_expert_norm.weight", torch.float32)
                reg_buf(blk, "routed_up_w", f"layers.{ms}.routed_expert_up_proj.weight", torch.bfloat16)
                reg_buf(blk, "shared_w1", f"layers.{ms}.shared_experts.w1.weight", torch.bfloat16)
                reg_buf(blk, "shared_w2", f"layers.{ms}.shared_experts.w2.weight", torch.bfloat16)

                # Trainable router tensors (FP32 master params; exported directly as canonical `.jane` keys!)
                blk.gate_weight = nn.Parameter(get_t(f"layers.{ms}.gate.weight", torch.float32), requires_grad=True)
                blk.router_biases = nn.Parameter(get_t(f"layers.{ms}.router_biases", torch.float32), requires_grad=True)
                self.trainable_list.append((f"layers.{blk.block_idx}.ffn.gate.weight", blk.gate_weight))
                self.trainable_list.append((f"layers.{blk.block_idx}.ffn.router_biases", blk.router_biases))

                # Stack 512 MXFP4 experts contiguously on GPU (`47.8 GB` total across 28 MoE layers!)
                E = blk.E
                w1_q4 = torch.empty((E, blk.moe_inter, blk.latent_dim // 2), dtype=torch.uint8, device=device)
                w1_sc = torch.empty((E, blk.moe_inter, blk.latent_dim // 32), dtype=torch.uint8, device=device)
                w2_q4 = torch.empty((E, blk.latent_dim, blk.moe_inter // 2), dtype=torch.uint8, device=device)
                w2_sc = torch.empty((E, blk.latent_dim, blk.moe_inter // 32), dtype=torch.uint8, device=device)
                for e in range(E):
                    w1_q4[e].copy_(shards[idx[f"layers.{ms}.experts.{e}.w1.weight"]].get_tensor(f"layers.{ms}.experts.{e}.w1.weight"))
                    w1_sc[e].copy_(shards[idx[f"layers.{ms}.experts.{e}.w1.weight_scale"]].get_tensor(f"layers.{ms}.experts.{e}.w1.weight_scale"))
                    w2_q4[e].copy_(shards[idx[f"layers.{ms}.experts.{e}.w2.weight"]].get_tensor(f"layers.{ms}.experts.{e}.w2.weight"))
                    w2_sc[e].copy_(shards[idx[f"layers.{ms}.experts.{e}.w2.weight_scale"]].get_tensor(f"layers.{ms}.experts.{e}.w2.weight_scale"))
                blk.register_buffer("exp_w1_q4", w1_q4, persistent=False)
                blk.register_buffer("exp_w1_sc", w1_sc, persistent=False)
                blk.register_buffer("exp_w2_q4", w2_q4, persistent=False)
                blk.register_buffer("exp_w2_sc", w2_sc, persistent=False)
                self.moe_blocks.append(blk)

    def forward(
        self,
        input_ids: torch.Tensor,
        capture_list: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        x = F.embedding(input_ids, self.tok_embeddings)  # [B, T, H] BF16
        streams = x.float().unsqueeze(2).expand(-1, -1, 3, -1).contiguous()  # [B, T, 3, H] FP32
        for blk in self.blocks:
            streams = blk(streams, capture_list=capture_list)
        h_final = wide_read(streams, self.readout_logit, self.final_norm_w, self.eps).to(torch.bfloat16)
        return F.linear(h_final, self.output_w)


# ============================================================================
# DS3_SIGMOID_SCORE_BIAS B8-Lite Router Losses (JSD + Smooth Top-K |U_16| + Teacher-Marginal KL)
# ============================================================================
def compute_nano_router_losses(
    router_pairs: Sequence[Tuple[torch.Tensor, torch.Tensor]],  # [(logits [B,S,E], biases [E])]
    top_k: int = 10,
    block_T: int = 16,
    union_weight: float = 0.25,
    marg_kl_weight: float = 1.5,
    teacher_pairs: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
    protect_early_moe: int = 11,  # first 11 of 28 MoE layers (blocks 3..13) protected!
    early_layer_scale: float = 0.15,
    tau_jsd: float = 0.015,
    tau_u16: float = 0.008,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    dev = router_pairs[0][0].device
    l_sticky_acc = torch.zeros((), device=dev, dtype=torch.float32)
    l_union_acc = torch.zeros((), device=dev, dtype=torch.float32)
    l_marg_acc = torch.zeros((), device=dev, dtype=torch.float32)
    u16_vals, late_u16_vals, jacc_vals, cv2_vals = [], [], [], []
    n_layers = len(router_pairs)
    has_teacher = teacher_pairs is not None and len(teacher_pairs) == n_layers
    sticky_w_sum = 0.0

    for li, (logits, biases) in enumerate(router_pairs):
        B, S, E = logits.shape
        scores = torch.sigmoid(logits.float())
        sel = scores + biases.float().view(1, 1, E)  # DS3 selection score!
        layer_w = float(early_layer_scale) if (protect_early_moe > 0 and li < protect_early_moe) else 1.0
        sticky_w_sum += layer_w

        n_blk = S // block_T
        if n_blk > 0:
            s_blk = sel[:, : n_blk * block_T, :].reshape(B * n_blk, block_T, E)
            p_sharp = F.softmax(s_blk / tau_jsd, dim=-1)
            p_bar = p_sharp.mean(dim=1)
            h_bar = -(p_bar * torch.log(p_bar.clamp(min=1e-8))).sum(dim=-1)
            h_tok = -(p_sharp * torch.log(p_sharp.clamp(min=1e-8))).sum(dim=-1).mean(dim=-1)
            l_sticky_acc = l_sticky_acc + layer_w * (h_bar - h_tok).clamp(min=0.0).mean()

            k_eff = min(top_k, E)
            if k_eff < E:
                s_blk_c = s_blk - s_blk.mean(dim=-1, keepdim=True)
                top_vals = torch.topk(s_blk_c, k=k_eff + 1, dim=-1).values
                thresh = (0.5 * (top_vals[..., k_eff - 1 : k_eff] + top_vals[..., k_eff : k_eff + 1])).detach()
                s_inc = torch.sigmoid((s_blk_c - thresh) / tau_u16)
                expected_u = s_inc.max(dim=1).values.sum(dim=-1).mean()
            else:
                expected_u = torch.tensor(float(E), device=dev, dtype=torch.float32)
            l_union_acc = l_union_acc + layer_w * (expected_u / float(top_k * block_T))

            with torch.no_grad():
                top_idx = torch.topk(s_blk, k=k_eff, dim=-1).indices
                one_hot = F.one_hot(top_idx, num_classes=E).any(dim=-2)
                u_cnt = one_hot.any(dim=1).float().sum(dim=-1).mean().item()
                u16_vals.append(u_cnt)
                if li >= protect_early_moe:
                    late_u16_vals.append(u_cnt)
                inter = (one_hot[:, 1:, :] & one_hot[:, :-1, :]).float().sum(dim=-1)
                union = (one_hot[:, 1:, :] | one_hot[:, :-1, :]).float().sum(dim=-1).clamp(min=1.0)
                jacc_vals.append((inter / union).mean().item())

        with torch.no_grad():
            top_flat = torch.topk(sel.reshape(-1, E), k=min(top_k, E), dim=-1).indices
            counts = torch.bincount(top_flat.reshape(-1), minlength=E).float()
            mean_c = counts.mean().clamp(min=1e-9)
            cv2_vals.append((((counts - mean_c) ** 2).mean() / (mean_c * mean_c)).item())

        # Teacher-Marginal Expert-Frequency Preservation (log-space so starved experts keep live grad!)
        if has_teacher:
            t_log, t_b = teacher_pairs[li]  # type: ignore[index]
            s_flat = sel.reshape(-1, E)
            log_n_s = math.log(max(1, s_flat.shape[0]))
            log_s_sh = torch.logsumexp(F.log_softmax(s_flat / tau_jsd, dim=-1), dim=0) - log_n_s
            log_s_std = torch.logsumexp(F.log_softmax(s_flat / 0.05, dim=-1), dim=0) - log_n_s
            with torch.no_grad():
                t_sel = torch.sigmoid(t_log.detach().float()) + t_b.detach().float().view(1, 1, E)
                t_bar_sh = F.softmax(t_sel.reshape(-1, E) / tau_jsd, dim=-1).mean(dim=0)
                t_bar_std = F.softmax(t_sel.reshape(-1, E) / 0.05, dim=-1).mean(dim=0)
            kl_sh = torch.where(t_bar_sh > 0, t_bar_sh * (t_bar_sh.clamp(min=1e-30).log() - log_s_sh), torch.zeros_like(t_bar_sh)).sum()
            kl_std = torch.where(t_bar_std > 0, t_bar_std * (t_bar_std.clamp(min=1e-30).log() - log_s_std), torch.zeros_like(t_bar_std)).sum()
            l_marg_acc = l_marg_acc + (kl_sh + kl_std).clamp(min=0.0)

    denom = max(1e-6, sticky_w_sum)
    l_st = l_sticky_acc / denom
    l_un = l_union_acc / denom
    l_mg = l_marg_acc / n_layers
    return l_st + union_weight * l_un, marg_kl_weight * l_mg, {
        "sticky_l2": float(l_st.detach().item()),
        "expected_u_norm": float(l_un.detach().item()),
        "mean_U16": float(np.mean(u16_vals)) if u16_vals else 0.0,
        "late_U16": float(np.mean(late_u16_vals)) if late_u16_vals else (float(np.mean(u16_vals)) if u16_vals else 0.0),
        "jaccard": float(np.mean(jacc_vals)) if jacc_vals else 0.0,
        "cv2": float(np.mean(cv2_vals)) if cv2_vals else 0.0,
        "marg_kl": float(l_mg.detach().item()),
    }


def forward_kl_loss(s_logits: torch.Tensor, t_logits: torch.Tensor) -> Tuple[torch.Tensor, float]:
    s_lp = F.log_softmax(s_logits.float(), dim=-1)
    t_lp = F.log_softmax(t_logits.float(), dim=-1)
    kl = (t_lp.exp() * (t_lp - s_lp)).sum(dim=-1).mean()
    with torch.no_grad():
        top1 = (s_logits.argmax(dim=-1) == t_logits.argmax(dim=-1)).float().mean().item()
    return kl, float(top1)


def next_token_nll(logits: torch.Tensor, input_ids: torch.Tensor) -> float:
    if logits.shape[1] < 2:
        return 0.0
    return float(F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.shape[-1]), input_ids[:, 1:].reshape(-1)).item())


class TeacherSwapContext:
    def __init__(self, trainable: List[Tuple[str, nn.Parameter]]):
        self.trainable = trainable
        self.teacher_cpu = {n: p.detach().to("cpu", copy=True) for n, p in trainable}
        self._saved: Dict[str, torch.Tensor] = {}

    def __enter__(self):
        try:
            with torch.no_grad():
                for n, p in self.trainable:
                    self._saved[n] = p.data.clone()
                    p.data.copy_(self.teacher_cpu[n].to(p.device, dtype=p.dtype))
        except BaseException:
            with torch.no_grad():
                for n, p in self.trainable:
                    if n in self._saved:
                        p.data.copy_(self._saved[n])
                self._saved.clear()
            raise
        return self

    def __exit__(self, *_exc):
        with torch.no_grad():
            for n, p in self.trainable:
                p.data.copy_(self._saved[n])
            self._saved.clear()


def export_nano_delta(trainable: List[Tuple[str, nn.Parameter]], out_path: Path, meta: Dict[str, Any]) -> None:
    tensors = {n: p.detach().float().cpu().numpy() for n, p in trainable}
    save_safetensors_numpy(tensors, out_path, metadata={k: str(v) for k, v in meta.items()})


def load_pretokenized_seqs(path: Path, seq_len: int, max_seqs: int) -> List[List[int]]:
    seqs: List[List[int]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ids = obj.get("token_ids")
            if isinstance(ids, list) and len(ids) >= seq_len:
                for off in range(0, len(ids) - seq_len + 1, seq_len):
                    seqs.append([int(x) for x in ids[off : off + seq_len]])
                    if len(seqs) >= max_seqs:
                        return seqs
    return seqs


# ============================================================================
# Self-Test (GDP Chunked WY vs Exact Sequential + Triton MXFP4 Fwd/Bwd Parity)
# ============================================================================
def run_self_test() -> int:
    if not _HAS_TORCH:
        print("[SKIP] torch not installed; skipped PyTorch Nano B8-Lite self-test (exit 77)", flush=True)
        return 77
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    # 1) Exact GDP P=3 Chunked WY vs Token-by-Token Sequential Recurrence
    B, T, H, Dk, Dv, P = 2, 48, 4, 32, 16, 3
    q = F.normalize(torch.randn(B, T, H, Dk, device=dev), dim=-1) * (Dk ** -0.5)
    k = F.normalize(torch.randn(B, T, H, P, Dk, device=dev), dim=-1)
    v = torch.randn(B, T, H, P, Dv, device=dev)
    beta = torch.sigmoid(torch.randn(B, T, H, P, device=dev))
    log_g = -0.1 * F.softplus(torch.randn(B, T, H, device=dev))

    o_wy = gdp_chunked_wy_p3(q, k, v, beta, log_g, chunk_size=32)
    S = torch.zeros(B, H, Dk, Dv, device=dev)
    o_ref = []
    for t in range(T):
        S = S * torch.exp(log_g[:, t]).unsqueeze(-1).unsqueeze(-1)
        for p in range(P):
            kp = k[:, t, :, p, :]  # [B, H, Dk]
            vp = v[:, t, :, p, :]  # [B, H, Dv]
            bp = beta[:, t, :, p].unsqueeze(-1)  # [B, H, 1]
            pred = torch.einsum("bhkd,bhk->bhd", S, kp)
            delta = (vp - pred) * bp
            S = S + torch.einsum("bhk,bhd->bhkd", kp, delta)
        o_ref.append(torch.einsum("bhkd,bhk->bhd", S, q[:, t]))
    o_ref_t = torch.stack(o_ref, dim=1)
    wy_diff = (o_wy - o_ref_t).abs().max().item()
    assert wy_diff < 1e-4, f"GDP Chunked WY mismatch: max_diff={wy_diff}"

    # 2) MXFP4 Triton Fwd & Bwd Parity vs Reference Dequant
    E, In, Out, S_tok = 8, 128, 256, 320
    w_q4 = torch.randint(0, 256, (E, Out, In // 2), dtype=torch.uint8, device=dev)
    w_sc = torch.randint(120, 132, (E, Out, In // 32), dtype=torch.uint8, device=dev)
    x = torch.randn(S_tok, In, device=dev, dtype=torch.bfloat16, requires_grad=True)
    eids = torch.randint(0, E, (S_tok,), device=dev).sort().values
    counts = torch.bincount(eids, minlength=E).to(torch.int32)
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
    gy = torch.randn(S_tok, Out, device=dev, dtype=torch.bfloat16)

    y_tr = _FrozenMXFP4GroupedMM.apply(x, w_q4, w_sc, offs)
    (y_tr * gy).sum().backward()
    dx_tr = x.grad.detach().clone()

    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = torch.zeros_like(y_tr)
    s = 0
    for i, e in enumerate(offs.tolist()):
        if s != e:
            wi = dequant_mxfp4_torch(w_q4[i], w_sc[i], dtype=torch.bfloat16)
            y_ref[s:e] = x_ref[s:e] @ wi.T
            s = e
    (y_ref * gy).sum().backward()
    y_rel = ((y_tr - y_ref).float().norm() / y_ref.float().norm().clamp(min=1e-6)).item()
    dx_rel = ((dx_tr - x_ref.grad).float().norm() / x_ref.grad.float().norm().clamp(min=1e-6)).item()
    assert y_rel < 0.01 and dx_rel < 0.01, f"MXFP4 parity failed: y_rel={y_rel}, dx_rel={dx_rel}"

    print(
        f"[PASS] train_b8_lite_nano --self-test OK ({dev}): "
        f"GDP_P3_WY max_diff={wy_diff:.2e} | MXFP4_grouped_mm y_rel={y_rel:.5f} dx_rel={dx_rel:.5f}"
    )
    return 0


def run_training(args: argparse.Namespace) -> int:
    disable_b300_cudnn_sdp()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    model_dir = Path(args.model_dir)
    t0 = time.perf_counter()
    print(f"[B8-Lite Nano] Loading {model_dir} (BF16 trunk + MXFP4 14,336 experts) on {device}...", flush=True)
    tok = TekkenTokenizerLite(model_dir / "tekken.json")
    model = NemoChonkModel(model_dir, device)
    trainable = model.trainable_list
    n_train = sum(p.numel() for _, p in trainable)
    alloc_gb = torch.cuda.memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    print(
        f"[B8-Lite Nano] Ready in {time.perf_counter()-t0:.1f}s | moe_layers={len(model.moe_blocks)} "
        f"(blocks {[b.block_idx for b in model.moe_blocks][:3]}..{[b.block_idx for b in model.moe_blocks][-1]}) | "
        f"trainable={len(trainable)} tensors ({n_train/1e6:.2f}M fp32) | HBM={alloc_gb:.1f} GiB",
        flush=True,
    )

    # MANDATORY FAIL-CLOSED PARITY GATE BEFORE TRAINING!
    model.eval()
    prompt = "The capital of France is"
    p_ids = torch.tensor([tok.encode(prompt, add_special_tokens=True)], dtype=torch.long, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext():
        p_caps: List[Tuple[torch.Tensor, torch.Tensor]] = []
        p_logits = model(p_ids, capture_list=p_caps)
    top5 = torch.topk(p_logits[0, -1].float(), 5)
    top5_str = [(tok.decode([int(i)]), round(float(v), 2)) for i, v in zip(top5.indices.tolist(), top5.values.tolist())]
    # Inspect DS3 router selection score spread & gap10_11
    rl0, rb0 = p_caps[0]
    sel0 = torch.sigmoid(rl0.float()) + rb0.float()
    t11 = torch.topk(sel0, 11, dim=-1).values
    gap10_11 = float((t11[..., 9] - t11[..., 10]).mean().item())
    sel_std = float(sel0.std().item())
    print(f"[PARITY GATE] prompt={prompt!r} -> top5={top5_str}", flush=True)
    print(f"[PARITY GATE] MoE0 DS3 sel_score std={sel_std:.4f}, gap10_11={gap10_11:.5f}", flush=True)
    top1_tok = top5_str[0][0].strip().lower()
    if "paris" not in top1_tok:
        raise RuntimeError(f"PARITY GATE FAILED: expected 'Paris' as top-1 for {prompt!r}, got {top5_str}!")
    if args.parity_only:
        print("[PARITY GATE] --parity-only PASSED!", flush=True)
        return 0

    seqs = load_pretokenized_seqs(Path(args.traces), args.seq_len, max_seqs=args.max_seqs)
    if len(seqs) < 16:
        raise RuntimeError(f"Insufficient pre-tokenized sequences ({len(seqs)}) from {args.traces}")
    random.shuffle(seqs)
    n_val = max(8, min(64, len(seqs) // 10))
    val_seqs = seqs[:n_val]
    train_seqs = seqs[n_val:]
    print(f"[B8-Lite Nano] Loaded {len(train_seqs)} train / {len(val_seqs)} val seqs (seq_len={args.seq_len})", flush=True)

    teacher_swap = TeacherSwapContext(trainable)
    gate_params = [p for n, p in trainable if n.endswith(".gate.weight")]
    bias_params = [p for n, p in trainable if n.endswith(".router_biases")]
    param_groups: List[Dict[str, Any]] = [{"params": gate_params, "lr": args.lr, "lr_mult": 1.0}]
    if args.bias_lr_mult > 0.0:
        param_groups.append({"params": bias_params, "lr": args.lr * args.bias_lr_mult, "lr_mult": args.bias_lr_mult})
    else:
        for p in bias_params:
            p.requires_grad_(False)
    active_params = [p for _, p in trainable if p.requires_grad]
    opt = torch.optim.AdamW(
        param_groups,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _amp():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()

    def evaluate(split: List[List[int]]) -> Dict[str, float]:
        model.eval()
        klds, top1s, u16s, late_u16s, jaccs, cv2s, s_nlls, t_nlls, mkls = [], [], [], [], [], [], [], [], []
        for i in range(0, len(split), args.batch_size):
            ids = torch.tensor(split[i : i + args.batch_size], dtype=torch.long, device=device)
            with torch.no_grad():
                t_caps: List[Tuple[torch.Tensor, torch.Tensor]] = []
                with teacher_swap, _amp():
                    t_log = model(ids, capture_list=t_caps).detach()
                t_caps_d = [(a.detach(), b.detach()) for a, b in t_caps]
                s_caps: List[Tuple[torch.Tensor, torch.Tensor]] = []
                with _amp():
                    s_log = model(ids, capture_list=s_caps)
                kl, t1 = forward_kl_loss(s_log, t_log)
                t_nll = next_token_nll(t_log, ids)
                s_nll = next_token_nll(s_log, ids)
                _, _, m = compute_nano_router_losses(
                    s_caps, top_k=10, block_T=16,
                    teacher_pairs=t_caps_d,
                    protect_early_moe=args.protect_early_layers,
                    early_layer_scale=args.early_layer_scale,
                    tau_jsd=args.tau_jsd, tau_u16=args.tau_u16,
                )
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
        s_m, t_m = float(np.mean(s_nlls)), float(np.mean(t_nlls))
        return {
            "val_kld": round(float(np.mean(klds)), 6),
            "val_top1": round(float(np.mean(top1s)), 4),
            "val_nll": round(s_m, 6),
            "teacher_nll": round(t_m, 6),
            "delta_nll": round(s_m - t_m, 6),
            "mean_U16": round(float(np.mean(u16s)), 2),
            "late_U16": round(float(np.mean(late_u16s)), 2),
            "jaccard": round(float(np.mean(jaccs)), 4),
            "cv2": round(float(np.mean(cv2s)), 4),
            "val_marg_kl": round(float(np.mean(mkls)), 6),
        }

    base_eval = evaluate(val_seqs)
    print(f"[B8-Lite Nano STEP 0 BASELINE] {json.dumps(base_eval)}", flush=True)
    if not (0.5 <= base_eval["val_nll"] <= 3.0):
        raise RuntimeError(f"PARITY GATE FAILED: abnormal Step-0 val_nll={base_eval['val_nll']} (expected ~1.2-2.2)!")

    pareto_specs = [
        ("tight", 0.035, 0.005, "b8_lite_nano_tight_delta.safetensors"),
        ("best", float(args.kld_gate), float(args.delta_nll_gate), "b8_lite_nano_best_delta.safetensors"),
        ("aggr", 0.080, 0.025, "b8_lite_nano_aggr_delta.safetensors"),
    ]
    pareto_best: Dict[str, Dict[str, Any]] = {tier: dict(base_eval, step=0) for tier, _, _, _ in pareto_specs}
    history: List[Dict[str, Any]] = [{"step": 0, **base_eval}]

    idx_ptr = 0
    t_train = time.perf_counter()
    lr_warm = max(0, int(args.lr_warmup_steps))
    for step in range(1, args.steps + 1):
        t_st = time.perf_counter()
        if lr_warm > 0 and step <= lr_warm:
            lr_now = args.lr * (float(step) / float(lr_warm))
        else:
            prog = min(1.0, float(step - lr_warm) / float(max(1, args.steps - lr_warm)))
            lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now * float(pg.get("lr_mult", 1.0))
        beta_now = args.sticky_beta * min(1.0, float(step) / float(max(1, args.warmup_steps)))

        opt.zero_grad(set_to_none=True)
        kl_acc = lst_acc = lun_acc = mkl_acc = u16_acc = lu16_acc = jacc_acc = cv2_acc = 0.0
        for _ in range(args.grad_accum):
            if idx_ptr + args.batch_size > len(train_seqs):
                random.shuffle(train_seqs)
                idx_ptr = 0
            ids = torch.tensor(train_seqs[idx_ptr : idx_ptr + args.batch_size], dtype=torch.long, device=device)
            idx_ptr += args.batch_size

            with torch.no_grad(), teacher_swap, _amp():
                t_caps: List[Tuple[torch.Tensor, torch.Tensor]] = []
                t_logits = model(ids, capture_list=t_caps).detach()
                t_caps_d = [(a.detach(), b.detach()) for a, b in t_caps]

            s_caps: List[Tuple[torch.Tensor, torch.Tensor]] = []
            with _amp():
                s_logits = model(ids, capture_list=s_caps)
            kl, _ = forward_kl_loss(s_logits, t_logits)
            l_st, l_reg, m = compute_nano_router_losses(
                s_caps, top_k=10, block_T=16,
                union_weight=args.union_weight,
                marg_kl_weight=args.marg_kl_weight,
                teacher_pairs=t_caps_d,
                protect_early_moe=args.protect_early_layers,
                early_layer_scale=args.early_layer_scale,
                tau_jsd=args.tau_jsd, tau_u16=args.tau_u16,
            )
            kld_barrier = (
                args.kld_barrier_weight * (F.relu(kl - args.kld_barrier_target) ** 2)
                if args.kld_barrier_weight > 0.0
                else 0.0
            )
            loss = (args.kl_scale * kl + kld_barrier + beta_now * l_st + l_reg) / float(args.grad_accum)
            loss.backward()
            kl_acc += float(kl.item()) / args.grad_accum
            lst_acc += m["sticky_l2"] / args.grad_accum
            lun_acc += m["expected_u_norm"] / args.grad_accum
            mkl_acc += m["marg_kl"] / args.grad_accum
            u16_acc += m["mean_U16"] / args.grad_accum
            lu16_acc += m["late_U16"] / args.grad_accum
            jacc_acc += m["jaccard"] / args.grad_accum
            cv2_acc += m["cv2"] / args.grad_accum

        torch.nn.utils.clip_grad_norm_(active_params, 1.0)
        opt.step()

        dt = time.perf_counter() - t_st
        el = time.perf_counter() - t_train
        if step % args.log_every == 0 or step in (1, 5, 10):
            print(
                f"  [step {step:4d}/{args.steps}] lr={lr_now:.2e} beta={beta_now:.3f} "
                f"kl={kl_acc:.5f} l_st={lst_acc:.4f} l_un={lun_acc:.4f} marg_kl={mkl_acc:.5f} "
                f"U16={u16_acc:.2f} late_U16={lu16_acc:.2f} jacc={jacc_acc:.4f} cv2={cv2_acc:.2f} "
                f"dt={dt:.2f}s elapsed={el:.0f}s",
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
                    export_nano_delta(trainable, out_dir / fname, pareto_best[tier])
                    saved_tiers.append(tier)
            gate_ok = ev["val_kld"] <= args.kld_gate and ev["delta_nll"] <= args.delta_nll_gate
            tag = f" saved={saved_tiers}" if saved_tiers else ""
            print(
                f"[EVAL step={step}] {json.dumps(ev)} | "
                f"gate(KLD<={args.kld_gate},dNLL<={args.delta_nll_gate})={'PASS' if gate_ok else 'FAIL'}{tag}",
                flush=True,
            )

    export_nano_delta(trainable, out_dir / "b8_lite_nano_final_delta.safetensors", history[-1])
    best_m = pareto_best["best"]
    gate_passed = bool(
        best_m["val_kld"] <= args.kld_gate
        and best_m["delta_nll"] <= args.delta_nll_gate
        and best_m["mean_U16"] < base_eval["mean_U16"]
    )
    summary = {
        "baseline": base_eval,
        "best_gated": best_m,
        "pareto": pareto_best,
        "kld_gate": args.kld_gate,
        "delta_nll_gate": args.delta_nll_gate,
        "gate_passed": gate_passed,
        "history": history,
    }
    (out_dir / "b8_lite_eval.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[B8-Lite Nano DONE] gate_passed={gate_passed} pareto={json.dumps(pareto_best)}", flush=True)
    return 0 if gate_passed else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="B8-Lite 1x B300 Router+Bias KL-Distillation Trainer for Mistral 5 Nano 95B")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--parity-only", action="store_true")
    ap.add_argument("--model-dir", type=str, default="")
    ap.add_argument("--traces", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="b8_lite_nano_out")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--warmup-steps", type=int, default=80)
    ap.add_argument("--lr-warmup-steps", type=int, default=40)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seqs", type=int, default=10000)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--bias-lr-mult", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--kl-scale", type=float, default=1.0)
    ap.add_argument("--sticky-beta", type=float, default=0.35)
    ap.add_argument("--union-weight", type=float, default=0.25)
    ap.add_argument("--marg-kl-weight", type=float, default=1.5)
    ap.add_argument("--protect-early-layers", type=int, default=11)
    ap.add_argument("--early-layer-scale", type=float, default=0.15)
    ap.add_argument("--tau-jsd", type=float, default=0.015)
    ap.add_argument("--tau-u16", type=float, default=0.008)
    ap.add_argument("--kld-barrier-target", type=float, default=0.032)
    ap.add_argument("--kld-barrier-weight", type=float, default=120.0)
    ap.add_argument("--kld-gate", type=float, default=0.050)
    ap.add_argument("--delta-nll-gate", type=float, default=0.015)
    ap.add_argument("--log-every", type=int, default=15)
    ap.add_argument("--eval-every", type=int, default=75)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if not _HAS_TORCH:
        ap.error("PyTorch is required to run training")
    if args.seq_len > 2048:
        ap.error(f"--seq-len={args.seq_len} exceeds DSA topk=2048 dense-equivalence limit (use <= 2048)")
    if not args.model_dir:
        ap.error("Provide --model-dir (or --self-test)")
    if not args.parity_only and not args.traces:
        ap.error("Provide --traces (or --parity-only)")
    return run_training(args)


if __name__ == "__main__":
    sys.exit(main())
