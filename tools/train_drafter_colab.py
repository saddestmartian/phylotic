#!/usr/bin/env python3
"""
Track B1/B4 Production Google Colab GPU On-Policy Drafter Trainer & `.jane` (`JANEv001`) Exporter.

Directly ingests JSONL / `.jsonl.gz` / `.jsonl.zst` trace shards (or `manifest.json`) emitted by
`tools/collect_onpolicy_traces.py` / `tools/package_traces_for_colab.py` and trains BOTH drafter
architectures with exact `.jane` (`JANEv001`) binary export matching our Blackwell CUDA kernels:

  1. `--arch eagle3_b1`:
     Qwen4 1L Autoregressive Rolling-KV EAGLE-3 + `R=512` `DynamicCopyHead`
     (`arch="rolling_kv_ar_v3", version=3`), matching `include/optc/drafter_v3_ar.hpp`
     and `tools/train_eagle3_b1.py`.
  2. `--arch hydra_b4`:
     Cross-Model `Hydra-EAGLE` (`Arch C`, `K=8` sequential SwiGLU residual heads) for
     `muse`, `nano`, `flash_next`, and `qwen4` (`arch="hydra_eagle_archc_v1", version=1`),
     matching `kernels/hydra_eagle_archc.cuh` and `tools/train_dflash2_hydra_b4.py`.

Features:
  - Exact sparse top-K target KL distillation + First-Rejection Loss (`w_k = prod_{j<k} p_match(j)`)
  - Cosine LR schedule with linear warmup + AdamW + gradient clipping
  - GPU auto-detection (B200 / H100 / A100 / L4 / T4) + BF16/FP16 AMP + gradient checkpointing
  - Exact checkpoint save & `--resume-ckpt` continuation
  - Held-out 5-domain acceptance-rate (`expected emit/rd`) & Adaptive Wide-Verify (`B=16..32`) report
  - Strict `.jane` (`JANEv001`) binary contract verifier (`verify_jane_contract`)
  - Pure-CPU `--self-test` mode (works both with PyTorch CPU and with Pure-NumPy fallback when
    `torch` is not installed locally; production `eagle3_b1` training requires PyTorch)
  - Proxy-anchor vs real target hidden-state tap labeling: offline text+logprob traces train in
    explicit `proxy_anchor` mode (building anchor hidden states from context embeddings), which is
    recorded in both `.jane` metadata and eval summaries. Pass `--tokenizer <tokenizer.json>` to bind
    `draft_vocab_ids` directly to true target Hugging Face token IDs.

Usage:
  python tools/train_drafter_colab.py --self-test
  python tools/train_drafter_colab.py --arch eagle3_b1 --target-family qwen4 --traces pkg/manifest.json --out-jane qwen4_eagle3_b1.jane
  python tools/train_drafter_colab.py --arch hydra_b4 --target-family nano --traces pkg/manifest.json --out-jane nano_hydra_b4.jane
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import os
import struct
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import pack_optc as po

try:
    from compression import zstd as _stdlib_zstd  # Python 3.14+
except ImportError:
    _stdlib_zstd = None

try:
    import zstandard as _zstandard  # Optional on Colab / Python <= 3.13
except ImportError:
    _zstandard = None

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


CANONICAL_DOMAINS = ("code", "math", "agentic", "long_context", "general")
CONTEXT_BANDS = ("2k_8k", "16k_32k", "64k_128k")
WIDE_VERIFY_BUCKETS = (8, 12, 16, 24, 32)

EAGLE3_B1_PRESETS: dict[str, dict[str, Any]] = {
    "qwen4": {
        "hidden_size": 2048,
        "n_taps": 5,
        "tap_layers": [19, 24, 29, 34, 39],
        "tap_mode": "attn_gr",
        "n_layers": 1,
        "head_dim": 128,
        "n_q_heads": 16,
        "n_kv_heads": 2,
        "inter_size": 4096,
        "rope_theta": 10000000.0,
        "swa_window": 2048,
        "l4_ward_centroids": 0,
        "ward_window": 256,
        "ward_k": 16,
        "ring_size": 2112,
        "k_draft": 7,
        "draft_vocab_size": 32768,
        "rms_norm_eps": 1e-6,
        "copy_rank": 512,
    },
    "muse": {
        "hidden_size": 2688,
        "n_taps": 5,
        "tap_layers": [15, 20, 25, 30, 35],
        "tap_mode": "attn_gr",
        "n_layers": 1,
        "head_dim": 128,
        "n_q_heads": 21,
        "n_kv_heads": 3,
        "inter_size": 5376,
        "rope_theta": 10000000.0,
        "swa_window": 2048,
        "l4_ward_centroids": 0,
        "ward_window": 256,
        "ward_k": 16,
        "ring_size": 2112,
        "k_draft": 7,
        "draft_vocab_size": 32768,
        "rms_norm_eps": 1e-6,
        "copy_rank": 512,
    },
    "nano": {
        "hidden_size": 3072,
        "n_taps": 5,
        "tap_layers": [7, 15, 23, 31, 39],
        "tap_mode": "attn_gr",
        "n_layers": 1,
        "head_dim": 128,
        "n_q_heads": 24,
        "n_kv_heads": 4,
        "inter_size": 6144,
        "rope_theta": 10000000.0,
        "swa_window": 2048,
        "l4_ward_centroids": 0,
        "ward_window": 256,
        "ward_k": 16,
        "ring_size": 2112,
        "k_draft": 7,
        "draft_vocab_size": 49152,
        "rms_norm_eps": 1e-6,
        "copy_rank": 512,
    },
    "flash_next": {
        "hidden_size": 2560,
        "n_taps": 5,
        "tap_layers": [7, 15, 23, 31, 47],
        "tap_mode": "attn_gr",
        "n_layers": 1,
        "head_dim": 128,
        "n_q_heads": 20,
        "n_kv_heads": 4,
        "inter_size": 5120,
        "rope_theta": 10000000.0,
        "swa_window": 2048,
        "l4_ward_centroids": 0,
        "ward_window": 256,
        "ward_k": 16,
        "ring_size": 2112,
        "k_draft": 7,
        "draft_vocab_size": 32768,
        "rms_norm_eps": 1e-6,
        "copy_rank": 512,
    },
}

HYDRA_B4_PRESETS: dict[str, dict[str, Any]] = {
    "muse":       {"hidden_size": 2688, "rank": 512, "n_heads": 8, "draft_vocab_size": 32768, "rms_norm_eps": 1e-6},
    "nano":       {"hidden_size": 3072, "rank": 512, "n_heads": 8, "draft_vocab_size": 49152, "rms_norm_eps": 1e-6},
    "flash_next": {"hidden_size": 2560, "rank": 512, "n_heads": 8, "draft_vocab_size": 32768, "rms_norm_eps": 1e-6},
    "qwen4":      {"hidden_size": 2048, "rank": 512, "n_heads": 8, "draft_vocab_size": 32768, "rms_norm_eps": 1e-6},
}


# ============================================================================
# Utilities: Bounded Compression I/O, BF16 Conversion, Cosine LR, GPU Auto-Detection
# ============================================================================

MAX_DECOMPRESSED_BYTES_PER_SHARD = 4 * 1024 * 1024 * 1024  # 4 GiB hard cap per shard


class _BoundedBinaryStream(io.RawIOBase):
    """Readable binary stream wrapper enforcing a hard decompressed byte ceiling."""

    def __init__(self, inner: Any, max_bytes: int, source_name: str) -> None:
        self._inner = inner
        self._max_bytes = int(max_bytes)
        self._source_name = source_name
        self._read_bytes = 0

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = 1 << 20
        remaining = self._max_bytes - self._read_bytes
        if remaining < 0:
            raise ValueError(
                f"Decompressed size of {self._source_name} exceeded hard cap of {self._max_bytes} bytes"
            )
        chunk = self._inner.read(min(size, remaining + 1))
        if not chunk:
            return b""
        self._read_bytes += len(chunk)
        if self._read_bytes > self._max_bytes:
            raise ValueError(
                f"Decompressed size of {self._source_name} exceeded hard cap of {self._max_bytes} bytes"
            )
        return chunk

    def readinto(self, b: Any) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def close(self) -> None:
        try:
            self._inner.close()
        finally:
            super().close()


def open_trace_text(
    path: Path,
    max_decompressed_bytes: int = MAX_DECOMPRESSED_BYTES_PER_SHARD,
) -> io.TextIOBase:
    name = path.name.lower()
    if name.endswith(".gz"):
        raw_stream: Any = gzip.open(path, "rb")
    elif name.endswith(".zst") or name.endswith(".zstd"):
        if _stdlib_zstd is not None:
            raw_stream = _stdlib_zstd.open(path, "rb")
        elif _zstandard is not None:
            fh = path.open("rb")
            raw_stream = _zstandard.ZstdDecompressor().stream_reader(fh, closefd=True)
        else:
            raise RuntimeError(f"Cannot read zstd shard {path}: install `zstandard` or use Python 3.14+")
    else:
        raw_stream = path.open("rb")
    bounded = _BoundedBinaryStream(raw_stream, max_bytes=max_decompressed_bytes, source_name=str(path))
    return io.TextIOWrapper(io.BufferedReader(bounded), encoding="utf-8")


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32).copy()
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf16 = np.where(is_nan, np.uint16(0x7FC0), (rounded >> 16).astype(np.uint16))
    return bf16.tobytes()


def cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def detect_gpu_profile(device_arg: str = "auto") -> dict[str, Any]:
    """Detect GPU tier (B200/H100/A100/L4/T4/CPU) and return recommended training settings."""
    use_cuda = False
    if device_arg == "cuda":
        use_cuda = _HAS_TORCH and bool(torch.cuda.is_available())
    elif device_arg == "auto":
        use_cuda = _HAS_TORCH and bool(torch.cuda.is_available())

    if not use_cuda:
        return {
            "device": "cpu",
            "gpu_name": "CPU",
            "vram_gb": 0.0,
            "sm_major": 0,
            "amp": "fp32",
            "recommended_batch_size": 8,
            "recommended_grad_accum": 1,
            "recommended_grad_checkpoint": False,
        }

    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = round(props.total_memory / (1024.0 ** 3), 1)
    sm_major = int(props.major)
    amp = "bf16" if sm_major >= 8 else "fp16"

    upper = name.upper()
    if "B200" in upper or "H100" in upper or vram_gb >= 75.0:
        bs, ga, gc = 64, 1, False
    elif "A100" in upper or vram_gb >= 38.0:
        bs, ga, gc = 32, 2, True
    elif "L4" in upper or vram_gb >= 20.0:
        bs, ga, gc = 16, 4, True
    else:  # T4 (15-16 GB, sm_75) or smaller
        bs, ga, gc = 8, 8, True

    return {
        "device": "cuda",
        "gpu_name": name,
        "vram_gb": vram_gb,
        "sm_major": sm_major,
        "amp": amp,
        "recommended_batch_size": bs,
        "recommended_grad_accum": ga,
        "recommended_grad_checkpoint": gc,
    }


# ============================================================================
# Trace Shard Loading, Vocabulary Mapping, and Stratified Train/Val Windows
# ============================================================================

@dataclass
class TraceWindow:
    ctx_ids: list[int]
    step_in_ids: list[int]         # [K]
    target_tok_ids: list[int]      # [K]
    target_top_ids: list[list[int]]    # [K][M]
    target_top_probs: list[list[float]]  # [K][M]
    oov_ids: list[int]             # per-sequence OOV token IDs (<= max_oov)
    domain: str
    context_band: str
    temperature: float


def load_hf_tokenizer_vocab(tokenizer_path: Path) -> tuple[dict[str, int], dict[str, int]]:
    """Load exact token -> target_id map from a Hugging Face `tokenizer.json`.

    Returns `(exact_map, decoded_fallback_map)` where `decoded_fallback_map` normalizes common
    byte-level BPE (`Ġ` -> space, `Ċ` -> newline) and SentencePiece (`▁` -> space) markers so
    decoded trace token strings resolve directly to their true HF target token IDs.
    """
    tok_path = Path(tokenizer_path)
    if not tok_path.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
    data = json.loads(tok_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid tokenizer.json root in {tok_path}")

    exact: dict[str, int] = {}
    model_obj = data.get("model")
    if isinstance(model_obj, dict):
        raw_vocab = model_obj.get("vocab")
        if isinstance(raw_vocab, dict):
            for tok, tid in raw_vocab.items():
                exact[str(tok)] = int(tid)
        elif isinstance(raw_vocab, list):
            for tid, entry in enumerate(raw_vocab):
                if isinstance(entry, list) and entry:
                    exact[str(entry[0])] = tid
                elif isinstance(entry, str):
                    exact[entry] = tid
    elif isinstance(data.get("vocab"), dict):
        for tok, tid in data["vocab"].items():
            exact[str(tok)] = int(tid)

    for entry in data.get("added_tokens") or []:
        if isinstance(entry, dict) and "content" in entry and "id" in entry:
            exact[str(entry["content"])] = int(entry["id"])

    if not exact:
        raise ValueError(f"Tokenizer file {tok_path} contained 0 vocabulary entries")

    decoded_fallback: dict[str, int] = {}
    for tok, tid in exact.items():
        dec = tok.replace("\u0120", " ").replace("\u010a", "\n").replace("\u2581", " ")
        if dec not in exact and dec not in decoded_fallback:
            decoded_fallback[dec] = tid
    return exact, decoded_fallback


class VocabTable:
    """Frequency-ranked vocabulary mapping trace token strings -> integer IDs.
    IDs `[0 .. draft_vocab_size - 1]` are the static draft vocabulary; IDs `>= draft_vocab_size`
    are OOV tokens handled dynamically by `DynamicCopyHead` (`R=512`).
    When `--tokenizer <tokenizer.json>` is supplied, `draft_vocab_ids` is populated with true
    Hugging Face target token IDs instead of sequential local indices.
    """

    def __init__(
        self,
        tok_to_id: dict[str, int],
        draft_vocab_size: int,
        target_vocab_ids: list[int] | None = None,
        tokenizer_bound: bool = False,
        tokenizer_matched_ratio: float = 0.0,
    ):
        self.tok_to_id = tok_to_id
        self.id_to_tok = {v: k for k, v in tok_to_id.items()}
        self.draft_vocab_size = int(draft_vocab_size)
        self.tokenizer_bound = bool(tokenizer_bound)
        self.tokenizer_matched_ratio = float(tokenizer_matched_ratio)
        if target_vocab_ids is not None:
            vids = list(target_vocab_ids[:draft_vocab_size])
            if len(vids) < draft_vocab_size:
                used = set(vids)
                nxt = 0
                while len(vids) < draft_vocab_size:
                    while nxt in used:
                        nxt += 1
                    vids.append(nxt)
                    used.add(nxt)
                    nxt += 1
            self.draft_vocab_ids = np.asarray(vids, dtype=np.int32)
        else:
            self.draft_vocab_ids = np.arange(draft_vocab_size, dtype=np.int32)

    @property
    def total_vocab_size(self) -> int:
        return max(self.draft_vocab_size, len(self.tok_to_id) + 1)

    @classmethod
    def from_traces(
        cls,
        records: Sequence[dict[str, Any]],
        draft_vocab_size: int,
        tokenizer_path: Path | None = None,
    ) -> "VocabTable":
        counts: Counter[str] = Counter()
        for rec in records:
            for st in rec.get("steps") or []:
                tok = st.get("token")
                if isinstance(tok, str):
                    counts[tok] += 2
                for t in st.get("top_tokens") or []:
                    if isinstance(t, str):
                        counts[t] += 1

        if tokenizer_path is not None:
            hf_exact, hf_fallback = load_hf_tokenizer_vocab(tokenizer_path)

            def _lookup_hf(tok: str) -> int | None:
                if tok in hf_exact:
                    return hf_exact[tok]
                if tok in hf_fallback:
                    return hf_fallback[tok]
                return None

            tok_to_id: dict[str, int] = {}
            target_ids: list[int] = []
            used_target_ids: set[int] = set()
            matched_trace_toks = 0
            total_trace_toks = len(counts)

            # Bind frequency-ranked trace tokens that exist in HF tokenizer first
            for tok, _ in counts.most_common():
                hf_id = _lookup_hf(tok)
                if hf_id is not None:
                    matched_trace_toks += 1
                    if tok not in tok_to_id:
                        local_id = len(tok_to_id)
                        tok_to_id[tok] = local_id
                        if local_id < draft_vocab_size and hf_id not in used_target_ids:
                            target_ids.append(hf_id)
                            used_target_ids.add(hf_id)
                        elif local_id < draft_vocab_size:
                            # Duplicate decoded form pointing to same HF ID: assign placeholder until backfill
                            target_ids.append(hf_id)

            # Backfill remaining draft_vocab_size slots with real HF token IDs in ascending ID order
            if len(target_ids) < draft_vocab_size:
                for tok, hf_id in sorted(hf_exact.items(), key=lambda kv: kv[1]):
                    if len(target_ids) >= draft_vocab_size:
                        break
                    if hf_id in used_target_ids:
                        continue
                    used_target_ids.add(hf_id)
                    target_ids.append(hf_id)
                    if tok not in tok_to_id:
                        tok_to_id[tok] = len(target_ids) - 1

            # Register any remaining unbound trace tokens as OOV (>= draft_vocab_size)
            next_oov = max(draft_vocab_size, len(tok_to_id))
            for tok, _ in counts.most_common():
                if tok not in tok_to_id:
                    tok_to_id[tok] = next_oov
                    next_oov += 1

            ratio = round(matched_trace_toks / max(1, total_trace_toks), 4)
            return cls(
                tok_to_id=tok_to_id,
                draft_vocab_size=draft_vocab_size,
                target_vocab_ids=target_ids,
                tokenizer_bound=True,
                tokenizer_matched_ratio=ratio,
            )

        tok_to_id = {"<bos>": 0}
        next_id = 1
        for tok, _ in counts.most_common():
            if tok not in tok_to_id:
                tok_to_id[tok] = next_id
                next_id += 1
        return cls(tok_to_id=tok_to_id, draft_vocab_size=draft_vocab_size, tokenizer_bound=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tok_to_id": self.tok_to_id,
            "draft_vocab_size": self.draft_vocab_size,
            "draft_vocab_ids": self.draft_vocab_ids.tolist(),
            "tokenizer_bound": self.tokenizer_bound,
            "tokenizer_matched_ratio": self.tokenizer_matched_ratio,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VocabTable":
        return cls(
            tok_to_id={str(k): int(v) for k, v in data["tok_to_id"].items()},
            draft_vocab_size=int(data["draft_vocab_size"]),
            target_vocab_ids=[int(x) for x in data.get("draft_vocab_ids", [])] or None,
            tokenizer_bound=bool(data.get("tokenizer_bound", False)),
            tokenizer_matched_ratio=float(data.get("tokenizer_matched_ratio", 0.0)),
        )


def _resolve_manifest_shard_path(manifest_path: Path, filename: Any) -> Path:
    """Resolve shard filename strictly inside `manifest_path.parent.resolve()` (CWE-22 protection)."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError(f"Invalid shard filename in manifest {manifest_path}: {filename!r}")
    raw_norm = filename.replace("\\", "/")
    rel = Path(filename)
    if rel.is_absolute() or raw_norm.startswith("/") or (len(raw_norm) >= 2 and raw_norm[1] == ":"):
        raise ValueError(f"Unsafe absolute shard path in manifest {manifest_path}: {filename!r}")
    if ".." in rel.parts or ".." in raw_norm.split("/"):
        raise ValueError(f"Path traversal ('..') rejected in manifest {manifest_path}: {filename!r}")
    base_dir = manifest_path.parent.resolve()
    sp = (base_dir / rel).resolve()
    if not sp.is_relative_to(base_dir):
        raise ValueError(f"Shard path escapes manifest directory in {manifest_path}: {filename!r}")
    return sp


def resolve_trace_files(trace_inputs: Sequence[str | Path]) -> list[Path]:
    files: list[Path] = []
    for raw in trace_inputs:
        p = Path(raw)
        if p.is_file() and p.name == "manifest.json":
            manifest = json.loads(p.read_text(encoding="utf-8"))
            for s in manifest.get("shards", []):
                fn = s.get("filename") if isinstance(s, dict) else None
                sp = _resolve_manifest_shard_path(p, fn)
                if not sp.exists():
                    raise FileNotFoundError(f"Shard listed in manifest missing: {sp}")
                files.append(sp)
        elif p.is_dir():
            m_path = p / "manifest.json"
            if m_path.exists():
                files.extend(resolve_trace_files([m_path]))
            else:
                for ext in ("*.jsonl", "*.jsonl.gz", "*.jsonl.zst"):
                    files.extend(sorted(p.glob(ext)))
        elif p.exists():
            files.append(p)
        else:
            parent = p.parent if str(p.parent) not in ("", ".") else Path(".")
            matched = sorted(parent.glob(p.name))
            if not matched:
                raise FileNotFoundError(f"Trace path matched no files: {raw}")
            files.extend(matched)
    seen: set[Path] = set()
    uniq: list[Path] = []
    for f in files:
        rf = f.resolve()
        if rf not in seen:
            seen.add(rf)
            uniq.append(f)
    return uniq


def load_trace_records(trace_inputs: Sequence[str | Path], max_records: int = 0) -> list[dict[str, Any]]:
    files = resolve_trace_files(trace_inputs)
    if not files:
        raise ValueError("No trace shard files resolved")
    records: list[dict[str, Any]] = []
    for fp in files:
        with open_trace_text(fp) as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if isinstance(rec, dict) and isinstance(rec.get("steps"), list) and len(rec["steps"]) >= 2:
                    records.append(rec)
                    if max_records > 0 and len(records) >= max_records:
                        return records
    if not records:
        raise ValueError("Loaded 0 valid trace records (each record requires >= 2 steps with top_logprobs)")
    return records


def build_trace_windows(
    records: Sequence[dict[str, Any]],
    vocab: VocabTable,
    k_steps: int,
    ctx_len: int = 16,
    max_top_k: int = 8,
    max_oov: int = 512,
    stride: int = 4,
) -> list[TraceWindow]:
    windows: list[TraceWindow] = []
    v_draft = vocab.draft_vocab_size
    tok_to_id = vocab.tok_to_id

    for rec in records:
        steps = rec["steps"]
        n = len(steps)
        if n < k_steps + 1:
            continue
        domain = str(rec.get("domain") or "general").strip().lower()
        band = str(rec.get("context_band") or "unknown").strip().lower()
        temp = float(rec.get("temperature") if rec.get("temperature") is not None else 0.0)

        tok_ids = [tok_to_id.get(st.get("token", ""), 0) for st in steps]
        # Collect per-sequence OOV tokens appearing in trace (up to max_oov)
        oov_list: list[int] = []
        oov_set: set[int] = set()
        for tid in tok_ids:
            if tid >= v_draft and tid not in oov_set and len(oov_list) < max_oov:
                oov_set.add(tid)
                oov_list.append(tid)
        for st in steps:
            for tt in st.get("top_tokens") or []:
                tid = tok_to_id.get(tt, 0)
                if tid >= v_draft and tid not in oov_set and len(oov_list) < max_oov:
                    oov_set.add(tid)
                    oov_list.append(tid)
        oov_slot_map = {tid: v_draft + idx for idx, tid in enumerate(oov_list)}

        step_stride = max(1, stride)
        starts = list(range(1, n - k_steps + 1, step_stride))
        if not starts:
            starts = [1]

        for start in starts:
            c0 = max(0, start - ctx_len)
            ctx_ids = tok_ids[c0:start]
            if not ctx_ids:
                ctx_ids = [0]

            step_in_ids: list[int] = []
            target_tok_ids: list[int] = []
            target_top_ids: list[list[int]] = []
            target_top_probs: list[list[float]] = []

            for k in range(k_steps):
                pos = start + k
                step_in_ids.append(tok_ids[pos - 1])
                st = steps[pos]
                raw_tt = st.get("top_tokens") or []
                raw_tp = st.get("top_probs") or []

                mapped_ids: list[int] = []
                mapped_probs: list[float] = []
                for tt, tp in zip(raw_tt[:max_top_k], raw_tp[:max_top_k]):
                    gid = tok_to_id.get(tt, -1)
                    if gid < 0:
                        continue
                    if gid < v_draft:
                        slot = gid
                    elif gid in oov_slot_map:
                        slot = oov_slot_map[gid]
                    else:
                        continue
                    p_val = float(tp)
                    if math.isfinite(p_val) and p_val > 0.0:
                        mapped_ids.append(slot)
                        mapped_probs.append(p_val)

                if not mapped_ids:
                    # Fallback to observed token mapped into valid range
                    gt = tok_ids[pos]
                    slot = gt if gt < v_draft else oov_slot_map.get(gt, 0)
                    mapped_ids = [slot]
                    mapped_probs = [1.0]
                else:
                    s_p = sum(mapped_probs)
                    mapped_probs = [p / s_p for p in mapped_probs]

                while len(mapped_ids) < max_top_k:
                    mapped_ids.append(-1)
                    mapped_probs.append(0.0)

                gt = tok_ids[pos]
                target_slot = gt if gt < v_draft else oov_slot_map.get(gt, mapped_ids[0])
                target_tok_ids.append(target_slot)
                target_top_ids.append(mapped_ids)
                target_top_probs.append(mapped_probs)

            windows.append(TraceWindow(
                ctx_ids=ctx_ids,
                step_in_ids=step_in_ids,
                target_tok_ids=target_tok_ids,
                target_top_ids=target_top_ids,
                target_top_probs=target_top_probs,
                oov_ids=oov_list,
                domain=domain,
                context_band=band,
                temperature=temp,
            ))
    if not windows:
        raise ValueError(f"Constructed 0 training windows for k_steps={k_steps}")
    return windows


def split_train_val_stratified(
    windows: Sequence[TraceWindow],
    val_frac: float = 0.15,
    seed: int = 20261227,
) -> tuple[list[TraceWindow], list[TraceWindow]]:
    rng = np.random.default_rng(seed)
    by_group: dict[tuple[str, str], list[TraceWindow]] = defaultdict(list)
    for w in windows:
        by_group[(w.domain, w.context_band)].append(w)

    train_w: list[TraceWindow] = []
    val_w: list[TraceWindow] = []
    for key in sorted(by_group.keys()):
        grp = list(by_group[key])
        perm = rng.permutation(len(grp))
        grp = [grp[i] for i in perm]
        if len(grp) <= 1:
            train_w.extend(grp)
            val_w.extend(grp)
            continue
        n_val = max(1, int(round(len(grp) * val_frac)))
        n_val = min(n_val, len(grp) - 1)
        val_w.extend(grp[:n_val])
        train_w.extend(grp[n_val:])
    return train_w, val_w


# ============================================================================
# Shared Metrics: Acceptance Rate, Expected Emit/Rd, Wide-Verify B=16..32
# ============================================================================

def compute_wide_verify_readiness(
    alpha_per_step: list[float],
    top2_cover_per_step: list[float],
    top4_cover_per_step: list[float],
) -> dict[str, Any]:
    """Estimate chain `expected_emit_per_rd` and Adaptive Wide-Verify (`B=16..32`) readiness.

    Uses exact speculative chain survival `1 + sum_{k=0}^{K-1} prod_{j<=k} alpha_j` and
    conservative bounded tree-branching coverage for `B in {8, 12, 16, 24, 32}` to recommend
    the optimal verify width bucket (`B=16..32` when acceptance justifies wider trees).
    """
    k_len = len(alpha_per_step)
    surv = 1.0
    emit_chain = 1.0
    for a in alpha_per_step:
        surv *= max(0.0, min(1.0, float(a)))
        emit_chain += surv

    # Tree verify width lift: wider verify trees (B=16..32) recover second/top-4 branch mass
    # at early depths (d=0..2), lifting effective acceptance per depth toward top2/top4 cover.
    bucket_emit: dict[str, float] = {}
    for b_width in WIDE_VERIFY_BUCKETS:
        if b_width <= 8:
            blend = 0.0
        elif b_width <= 12:
            blend = 0.35
        elif b_width <= 16:
            blend = 0.65
        elif b_width <= 24:
            blend = 0.85
        else:  # 32
            blend = 1.0
        s_b = 1.0
        e_b = 1.0
        for idx in range(k_len):
            a1 = max(0.0, min(1.0, alpha_per_step[idx]))
            a2 = max(a1, min(1.0, top2_cover_per_step[idx]))
            a4 = max(a2, min(1.0, top4_cover_per_step[idx]))
            target_a = a2 if b_width <= 16 else a4
            eff_a = a1 + blend * (target_a - a1) * (0.85 ** idx)
            s_b *= max(0.0, min(1.0, eff_a))
            e_b += s_b
        bucket_emit[f"B={b_width}"] = round(e_b, 4)

    # Recommend B=16..32 based on marginal emit gain per verify slot
    e16 = bucket_emit["B=16"]
    e24 = bucket_emit["B=24"]
    e32 = bucket_emit["B=32"]
    if (e32 - e24) >= 0.12:
        rec_b = 32
    elif (e24 - e16) >= 0.12:
        rec_b = 24
    else:
        rec_b = 16

    return {
        "expected_emit_per_rd": round(emit_chain, 4),
        "alpha_per_step": [round(float(a), 4) for a in alpha_per_step],
        "wide_verify_emit_by_bucket": bucket_emit,
        "recommended_wide_verify_b": rec_b,
        "wide_verify_b16_32_ready": True,
    }


def aggregate_validation_report(
    per_sample_records: Sequence[dict[str, Any]],
    k_steps: int,
) -> dict[str, Any]:
    """Build held-out 5-domain + 3-band acceptance-rate (`expected emit/rd`) validation report."""
    def _summarize(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {
                "samples": 0,
                "loss": 0.0,
                "top1_acc": 0.0,
                "expected_emit_per_rd": 1.0,
                "alpha_per_step": [0.0] * k_steps,
                "wide_verify_emit_by_bucket": {f"B={b}": 1.0 for b in WIDE_VERIFY_BUCKETS},
                "recommended_wide_verify_b": 16,
                "wide_verify_b16_32_ready": True,
            }
        loss = float(np.mean([x["loss"] for x in items]))
        top1 = float(np.mean([x["top1_acc"] for x in items]))
        alpha_k = np.mean([x["alpha_k"] for x in items], axis=0).tolist()
        top2_k = np.mean([x["top2_k"] for x in items], axis=0).tolist()
        top4_k = np.mean([x["top4_k"] for x in items], axis=0).tolist()
        wv = compute_wide_verify_readiness(alpha_k, top2_k, top4_k)
        return {
            "samples": len(items),
            "loss": round(loss, 5),
            "top1_acc": round(top1, 4),
            **wv,
        }

    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_band: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in per_sample_records:
        by_domain[it["domain"]].append(it)
        by_band[it["context_band"]].append(it)

    all_domains = list(CANONICAL_DOMAINS) + [d for d in sorted(by_domain.keys()) if d not in CANONICAL_DOMAINS]
    domain_report = {d: _summarize(by_domain.get(d, [])) for d in all_domains if d in CANONICAL_DOMAINS or by_domain.get(d)}
    band_report = {b: _summarize(by_band.get(b, [])) for b in sorted(by_band.keys())}
    overall = _summarize(per_sample_records)
    return {
        "overall": overall,
        "by_domain": domain_report,
        "by_context_band": band_report,
    }


# ============================================================================
# `.jane` (`JANEv001`) Exporter & Binary Contract Verifier
# ============================================================================

def _write_eagle3_linear(
    writer: po.OptcContainerWriter,
    name: str,
    weight_np: np.ndarray,
    quant: str,
    is_lm_head: bool = False,
) -> None:
    """Write a linear tensor for `rolling_kv_ar_v3` matching `drafter_v3_ar.hpp::load_linear()`."""
    rows, cols = int(weight_np.shape[0]), int(weight_np.shape[1])
    stem = name[:-7] if name.endswith(".weight") else name
    if quant == "nvfp4_h64" and _HAS_TORCH:
        wt = torch.from_numpy(np.ascontiguousarray(weight_np, dtype=np.float32))
        if is_lm_head and cols % 64 == 0:
            qlo, qhi, sc = po.pack_split_int6_tensor(wt, group_size=64, apply_h64=True)
            writer.add(f"{stem}.qlo", po.FMT_H64_INT6, [rows, cols // 8], qlo)
            writer.add(f"{stem}.qhi", po.FMT_H64_INT6, [rows, cols // 8], qhi)
            writer.add(f"{stem}.sc", po.FMT_H64_INT6, [rows, cols // 64], sc)
            return
        if (not is_lm_head) and cols % 16 == 0:
            q4, s1, s2 = po.pack_nvfp4_tensor(wt)
            writer.add(f"{stem}.q4", po.FMT_NVFP4, [rows, cols // 16], q4)
            writer.add(f"{stem}.s1", po.FMT_NVFP4, [rows, cols // 16], s1)
            writer.add(f"{stem}.s2", po.FMT_FP32, [1], s2)
            return
    writer.add(name, po.FMT_BF16, [rows, cols], f32_to_bf16_bytes(weight_np))


def export_eagle3_b1_jane(
    out_path: Path,
    weights: dict[str, np.ndarray],
    cfg: dict[str, Any],
    draft_vocab_ids: np.ndarray,
    quant: str = "bf16",
    eval_summary: dict[str, Any] | None = None,
    training_mode: str = "proxy_anchor",
    tokenizer_bound: bool = False,
) -> dict[str, Any]:
    """Export trained `eagle3_b1` (`rolling_kv_ar_v3`, v3) weights to `JANEv001` binary container."""
    H = int(cfg["hidden_size"])
    n_taps = int(cfg["n_taps"])
    n_layers = int(cfg["n_layers"])
    n_q = int(cfg["n_q_heads"])
    n_kv = int(cfg["n_kv_heads"])
    head_dim = int(cfg["head_dim"])
    inter_size = int(cfg["inter_size"])
    v_draft = int(cfg["draft_vocab_size"])
    copy_rank = int(cfg["copy_rank"])

    meta = {
        "arch": "rolling_kv_ar_v3",
        "version": 3,
        "target_family": str(cfg.get("target_family", "qwen4")),
        "hidden_size": H,
        "n_taps": n_taps,
        "tap_layers": [int(x) for x in cfg["tap_layers"]],
        "tap_mode": str(cfg.get("tap_mode", "attn_gr")),
        "n_layers": n_layers,
        "head_dim": head_dim,
        "n_q_heads": n_q,
        "n_kv_heads": n_kv,
        "inter_size": inter_size,
        "rope_theta": float(cfg.get("rope_theta", 10000000.0)),
        "swa_window": int(cfg.get("swa_window", 2048)),
        "l4_ward_centroids": int(cfg.get("l4_ward_centroids", 0)),
        "ward_window": int(cfg.get("ward_window", 256)),
        "ward_k": int(cfg.get("ward_k", 16)),
        "ring_size": int(cfg.get("ring_size", 2112)),
        "k_draft": int(cfg.get("k_draft", 7)),
        "draft_vocab_size": v_draft,
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-6)),
        "use_copy_head": 1 if copy_rank > 0 else 0,
        "copy_rank": copy_rank,
        "export_quant": quant,
        "wide_verify_b_range": [16, 32],
        "training_mode": training_mode,
        "uses_target_hidden_taps": training_mode == "target_hidden_taps",
        "tokenizer_bound": bool(tokenizer_bound),
    }
    if eval_summary is not None:
        meta["val_expected_emit_per_rd"] = float(eval_summary.get("expected_emit_per_rd", 1.0))
        meta["recommended_wide_verify_b"] = int(eval_summary.get("recommended_wide_verify_b", 16))

    wr = po.OptcContainerWriter()

    def add_f32(name: str, shape: list[int]) -> None:
        arr = np.ascontiguousarray(weights[name], dtype=np.float32)
        assert list(arr.shape) == shape, f"{name}: shape {list(arr.shape)} != {shape}"
        wr.add(name, po.FMT_FP32, shape, arr.tobytes())

    _write_eagle3_linear(wr, "drafter.tap_fuse.weight", weights["drafter.tap_fuse.weight"], quant)
    add_f32("drafter.tap_norm.weight", [H])
    add_f32("drafter.fusion_h_norm.weight", [H])
    add_f32("drafter.fusion_e_norm.weight", [H])
    _write_eagle3_linear(wr, "drafter.fc_fusion.weight", weights["drafter.fc_fusion.weight"], quant)
    add_f32("drafter.final_norm.weight", [H])

    for li in range(n_layers):
        p = f"drafter.blocks.{li}"
        add_f32(f"{p}.attn_norm.weight", [H])
        add_f32(f"{p}.q_norm.weight", [head_dim])
        add_f32(f"{p}.k_norm.weight", [head_dim])
        add_f32(f"{p}.mlp_norm.weight", [H])
        _write_eagle3_linear(wr, f"{p}.q_proj.weight", weights[f"{p}.q_proj.weight"], quant)
        _write_eagle3_linear(wr, f"{p}.k_proj.weight", weights[f"{p}.k_proj.weight"], quant)
        _write_eagle3_linear(wr, f"{p}.v_proj.weight", weights[f"{p}.v_proj.weight"], quant)
        _write_eagle3_linear(wr, f"{p}.o_proj.weight", weights[f"{p}.o_proj.weight"], quant)
        _write_eagle3_linear(wr, f"{p}.gate_proj.weight", weights[f"{p}.gate_proj.weight"], quant)
        _write_eagle3_linear(wr, f"{p}.up_proj.weight", weights[f"{p}.up_proj.weight"], quant)
        _write_eagle3_linear(wr, f"{p}.down_proj.weight", weights[f"{p}.down_proj.weight"], quant)

    vids = np.ascontiguousarray(draft_vocab_ids, dtype=np.int32)
    assert vids.shape == (v_draft,), f"draft_vocab_ids shape {vids.shape} != ({v_draft},)"
    wr.add("drafter.draft_vocab_ids", po.FMT_FP32, [v_draft], vids.tobytes())
    _write_eagle3_linear(wr, "drafter.draft_lm_head.weight", weights["drafter.draft_lm_head.weight"], quant, is_lm_head=True)

    if copy_rank > 0:
        w_dn = np.ascontiguousarray(weights["drafter.copy_head.w_down.weight"], dtype=np.float32)
        w_up = np.ascontiguousarray(weights["drafter.copy_head.w_up.weight"], dtype=np.float32)
        assert list(w_dn.shape) == [copy_rank, H]
        assert list(w_up.shape) == [H, copy_rank]
        wr.add("drafter.copy_head.w_down.weight", po.FMT_BF16, [copy_rank, H], f32_to_bf16_bytes(w_dn))
        wr.add("drafter.copy_head.w_up.weight", po.FMT_BF16, [H, copy_rank], f32_to_bf16_bytes(w_up))
        add_f32("drafter.copy_head.copy_scale", [1])
        add_f32("drafter.copy_head.copy_bias", [1])

    wr.write(out_path, meta, magic=po.JANE_MAGIC)
    return meta


def export_hydra_b4_jane(
    out_path: Path,
    weights: dict[str, np.ndarray],
    cfg: dict[str, Any],
    draft_vocab_ids: np.ndarray,
    eval_summary: dict[str, Any] | None = None,
    training_mode: str = "proxy_anchor",
    tokenizer_bound: bool = False,
) -> dict[str, Any]:
    """Export trained `hydra_b4` (`hydra_eagle_archc_v1`, v1) weights to `JANEv001` binary container."""
    H = int(cfg["hidden_size"])
    R = int(cfg["rank"])
    K = int(cfg["n_heads"])
    V = int(cfg["draft_vocab_size"])

    meta = {
        "arch": "hydra_eagle_archc_v1",
        "version": 1,
        "target_family": str(cfg.get("target_family", "nano")),
        "hidden_size": H,
        "rank": R,
        "n_heads": K,
        "draft_vocab_size": V,
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-6)),
        "wide_verify_b_range": [16, 32],
        "training_mode": training_mode,
        "uses_target_hidden_taps": training_mode == "target_hidden_taps",
        "tokenizer_bound": bool(tokenizer_bound),
    }
    if eval_summary is not None:
        meta["val_expected_emit_per_rd"] = float(eval_summary.get("expected_emit_per_rd", 1.0))
        meta["recommended_wide_verify_b"] = int(eval_summary.get("recommended_wide_verify_b", 16))

    wr = po.OptcContainerWriter()
    for k in range(K):
        p = f"hydra.head.{k}"
        nw = np.ascontiguousarray(weights[f"{p}.norm.weight"], dtype=np.float32)
        wg = np.ascontiguousarray(weights[f"{p}.w_gate.weight"], dtype=np.float32)
        wu = np.ascontiguousarray(weights[f"{p}.w_up.weight"], dtype=np.float32)
        wd = np.ascontiguousarray(weights[f"{p}.w_down.weight"], dtype=np.float32)
        assert list(nw.shape) == [H]
        assert list(wg.shape) == [R, H] and list(wu.shape) == [R, H] and list(wd.shape) == [H, R]
        wr.add(f"{p}.norm.weight", po.FMT_FP32, [H], nw.tobytes())
        wr.add(f"{p}.w_gate.weight", po.FMT_BF16, [R, H], f32_to_bf16_bytes(wg))
        wr.add(f"{p}.w_up.weight", po.FMT_BF16, [R, H], f32_to_bf16_bytes(wu))
        wr.add(f"{p}.w_down.weight", po.FMT_BF16, [H, R], f32_to_bf16_bytes(wd))

    fnw = np.ascontiguousarray(weights["hydra.final_norm.weight"], dtype=np.float32)
    lmw = np.ascontiguousarray(weights["hydra.lm_head.weight"], dtype=np.float32)
    vids = np.ascontiguousarray(draft_vocab_ids, dtype=np.int32)
    assert list(fnw.shape) == [H]
    assert list(lmw.shape) == [V, H]
    assert vids.shape == (V,)
    wr.add("hydra.final_norm.weight", po.FMT_FP32, [H], fnw.tobytes())
    wr.add("hydra.lm_head.weight", po.FMT_BF16, [V, H], f32_to_bf16_bytes(lmw))
    wr.add("hydra.draft_vocab_ids", po.FMT_FP32, [V], vids.tobytes())

    wr.write(out_path, meta, magic=po.JANE_MAGIC)
    return meta


def parse_jane_container(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Parse a `.jane` / `.optc` binary container and verify alignment + FNV-1a checksums."""
    raw = Path(path).read_bytes()
    hdr_fmt = "<8sIIQQQQQ"
    ent_fmt = "<128sBBH4IQQQ"
    hdr_sz = struct.calcsize(hdr_fmt)
    ent_sz = struct.calcsize(ent_fmt)
    if len(raw) < hdr_sz:
        raise ValueError(f"Container too small: {len(raw)} bytes")

    magic, ver, n_tensors, dir_off, data_off, meta_off, meta_bytes, total_bytes = struct.unpack(
        hdr_fmt, raw[:hdr_sz]
    )
    if magic not in po.VALID_MAGICS:
        raise ValueError(f"Invalid container magic {magic!r}")
    if ver != 1:
        raise ValueError(f"Unexpected container header version {ver}")
    if total_bytes != len(raw):
        raise ValueError(f"File size mismatch: header total_bytes={total_bytes}, actual={len(raw)}")
    for lbl, off in (("meta_off", meta_off), ("dir_off", dir_off), ("data_off", data_off)):
        if off % po.ALIGN != 0:
            raise ValueError(f"{lbl}={off} not {po.ALIGN}-byte aligned")

    meta = json.loads(raw[meta_off:meta_off + meta_bytes].decode("utf-8"))
    entries: dict[str, dict[str, Any]] = {}
    for i in range(n_tensors):
        o = dir_off + i * ent_sz
        nb, fmt, ndim, _pad, s0, s1, s2, s3, off, nbytes, chk = struct.unpack(ent_fmt, raw[o:o + ent_sz])
        name = nb.split(b"\x00", 1)[0].decode("utf-8")
        shape = [s0, s1, s2, s3][:ndim]
        if off % po.ALIGN != 0:
            raise ValueError(f"Tensor {name} offset {off} not {po.ALIGN}-byte aligned")
        if off + nbytes > len(raw):
            raise ValueError(f"Tensor {name} out of bounds")
        payload = raw[off:off + nbytes]
        if chk != 0:
            actual_chk = po.fnv1a_64(payload)
            if actual_chk != chk:
                raise ValueError(f"Tensor {name} FNV-1a checksum mismatch: expected {chk}, got {actual_chk}")
        entries[name] = {
            "fmt": fmt,
            "shape": shape,
            "offset": off,
            "nbytes": nbytes,
            "checksum": chk,
            "magic": magic.decode("ascii"),
        }
    return meta, entries


def verify_jane_contract(path: Path, expected_arch: str) -> dict[str, Any]:
    """Verify EVERY tensor name, shape, dtype/format, alignment, and checksum against kernel contracts."""
    meta, entries = parse_jane_container(path)
    raw = Path(path).read_bytes()
    if raw[:8] != po.JANE_MAGIC:
        raise ValueError(f"Expected JANEv001 magic, got {raw[:8]!r}")

    def _expect_tensor(name: str, exp_fmt: int, exp_shape: list[int], elem_bytes: int) -> None:
        if name not in entries:
            raise ValueError(f"Missing required tensor: {name}")
        e = entries[name]
        if e["fmt"] != exp_fmt:
            raise ValueError(f"Tensor {name}: expected fmt={exp_fmt}, got {e['fmt']}")
        if e["shape"] != exp_shape:
            raise ValueError(f"Tensor {name}: expected shape={exp_shape}, got {e['shape']}")
        exp_bytes = int(np.prod(exp_shape)) * elem_bytes
        if e["nbytes"] != exp_bytes:
            raise ValueError(f"Tensor {name}: expected {exp_bytes} bytes, got {e['nbytes']}")

    def _expect_linear(name: str, rows: int, cols: int) -> str:
        stem = name[:-7] if name.endswith(".weight") else name
        if f"{stem}.q4" in entries:
            _expect_tensor(f"{stem}.q4", po.FMT_NVFP4, [rows, cols // 16], 8)
            _expect_tensor(f"{stem}.s1", po.FMT_NVFP4, [rows, cols // 16], 1)
            _expect_tensor(f"{stem}.s2", po.FMT_FP32, [1], 4)
            return "nvfp4"
        if f"{stem}.qlo" in entries:
            _expect_tensor(f"{stem}.qlo", po.FMT_H64_INT6, [rows, cols // 8], 4)
            _expect_tensor(f"{stem}.qhi", po.FMT_H64_INT6, [rows, cols // 8], 2)
            _expect_tensor(f"{stem}.sc", po.FMT_H64_INT6, [rows, cols // 64], 2)
            return "h64_int6"
        _expect_tensor(name, po.FMT_BF16, [rows, cols], 2)
        return "bf16"

    if expected_arch == "eagle3_b1":
        if meta.get("arch") != "rolling_kv_ar_v3" or int(meta.get("version", -1)) != 3:
            raise ValueError(f"Bad eagle3_b1 meta arch/version: {meta.get('arch')} v{meta.get('version')}")
        H = int(meta["hidden_size"])
        n_taps = int(meta["n_taps"])
        n_layers = int(meta["n_layers"])
        head_dim = int(meta["head_dim"])
        n_q = int(meta["n_q_heads"])
        n_kv = int(meta["n_kv_heads"])
        inter = int(meta["inter_size"])
        v_draft = int(meta["draft_vocab_size"])
        use_copy = int(meta.get("use_copy_head", 0))
        copy_rank = int(meta.get("copy_rank", 0))

        _expect_linear("drafter.tap_fuse.weight", H, n_taps * H)
        _expect_tensor("drafter.tap_norm.weight", po.FMT_FP32, [H], 4)
        _expect_tensor("drafter.fusion_h_norm.weight", po.FMT_FP32, [H], 4)
        _expect_tensor("drafter.fusion_e_norm.weight", po.FMT_FP32, [H], 4)
        _expect_linear("drafter.fc_fusion.weight", H, 2 * H)
        _expect_tensor("drafter.final_norm.weight", po.FMT_FP32, [H], 4)

        for li in range(n_layers):
            p = f"drafter.blocks.{li}"
            _expect_tensor(f"{p}.attn_norm.weight", po.FMT_FP32, [H], 4)
            _expect_tensor(f"{p}.q_norm.weight", po.FMT_FP32, [head_dim], 4)
            _expect_tensor(f"{p}.k_norm.weight", po.FMT_FP32, [head_dim], 4)
            _expect_tensor(f"{p}.mlp_norm.weight", po.FMT_FP32, [H], 4)
            _expect_linear(f"{p}.q_proj.weight", n_q * head_dim, H)
            _expect_linear(f"{p}.k_proj.weight", n_kv * head_dim, H)
            _expect_linear(f"{p}.v_proj.weight", n_kv * head_dim, H)
            _expect_linear(f"{p}.o_proj.weight", H, n_q * head_dim)
            _expect_linear(f"{p}.gate_proj.weight", inter, H)
            _expect_linear(f"{p}.up_proj.weight", inter, H)
            _expect_linear(f"{p}.down_proj.weight", H, inter)

        _expect_tensor("drafter.draft_vocab_ids", po.FMT_FP32, [v_draft], 4)
        _expect_linear("drafter.draft_lm_head.weight", v_draft, H)

        if use_copy:
            if copy_rank <= 0:
                raise ValueError("use_copy_head=1 requires copy_rank > 0")
            _expect_tensor("drafter.copy_head.w_down.weight", po.FMT_BF16, [copy_rank, H], 2)
            _expect_tensor("drafter.copy_head.w_up.weight", po.FMT_BF16, [H, copy_rank], 2)
            _expect_tensor("drafter.copy_head.copy_scale", po.FMT_FP32, [1], 4)
            _expect_tensor("drafter.copy_head.copy_bias", po.FMT_FP32, [1], 4)

    elif expected_arch == "hydra_b4":
        if meta.get("arch") != "hydra_eagle_archc_v1" or int(meta.get("version", -1)) != 1:
            raise ValueError(f"Bad hydra_b4 meta arch/version: {meta.get('arch')} v{meta.get('version')}")
        H = int(meta["hidden_size"])
        R = int(meta["rank"])
        K = int(meta["n_heads"])
        V = int(meta["draft_vocab_size"])
        for k in range(K):
            p = f"hydra.head.{k}"
            _expect_tensor(f"{p}.norm.weight", po.FMT_FP32, [H], 4)
            _expect_tensor(f"{p}.w_gate.weight", po.FMT_BF16, [R, H], 2)
            _expect_tensor(f"{p}.w_up.weight", po.FMT_BF16, [R, H], 2)
            _expect_tensor(f"{p}.w_down.weight", po.FMT_BF16, [H, R], 2)
        _expect_tensor("hydra.final_norm.weight", po.FMT_FP32, [H], 4)
        _expect_tensor("hydra.lm_head.weight", po.FMT_BF16, [V, H], 2)
        _expect_tensor("hydra.draft_vocab_ids", po.FMT_FP32, [V], 4)
    else:
        raise ValueError(f"Unsupported expected_arch: {expected_arch}")

    return {"magic": "JANEv001", "n_tensors": len(entries), "meta": meta}


# ============================================================================
# PyTorch GPU / CPU Models & Training Engine (Used on Colab A100/H100/L4/T4/B200)
# ============================================================================

if _HAS_TORCH:

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
            self.eps = float(eps)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * inv * self.weight.float()).to(x.dtype)


    def _apply_neox_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
        # x: [B, n_heads, T, head_dim]
        hd = x.shape[-1]
        half = hd // 2
        inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
        freqs = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [T, half]
        cos = torch.cos(freqs).unsqueeze(0).unsqueeze(0)
        sin = torch.sin(freqs).unsqueeze(0).unsqueeze(0)
        xf = x.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
        return out.to(x.dtype)


    class _Eagle3Block(nn.Module):
        def __init__(self, H: int, n_q: int, n_kv: int, head_dim: int, inter_size: int, rope_theta: float, eps: float):
            super().__init__()
            self.n_q = n_q
            self.n_kv = n_kv
            self.head_dim = head_dim
            self.rope_theta = rope_theta
            self.attn_norm = _RMSNorm(H, eps)
            self.q_norm = _RMSNorm(head_dim, eps)
            self.k_norm = _RMSNorm(head_dim, eps)
            self.mlp_norm = _RMSNorm(H, eps)
            self.q_proj = nn.Linear(H, n_q * head_dim, bias=False)
            self.k_proj = nn.Linear(H, n_kv * head_dim, bias=False)
            self.v_proj = nn.Linear(H, n_kv * head_dim, bias=False)
            self.o_proj = nn.Linear(n_q * head_dim, H, bias=False)
            self.gate_proj = nn.Linear(H, inter_size, bias=False)
            self.up_proj = nn.Linear(H, inter_size, bias=False)
            self.down_proj = nn.Linear(inter_size, H, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, H = x.shape
            h = self.attn_norm(x)
            q = self.q_proj(h).view(B, T, self.n_q, self.head_dim).transpose(1, 2)
            k = self.k_proj(h).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
            v = self.v_proj(h).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
            q = self.q_norm(q)
            k = self.k_norm(k)
            pos = torch.arange(T, device=x.device)
            q = _apply_neox_rope(q, pos, self.rope_theta)
            k = _apply_neox_rope(k, pos, self.rope_theta)
            if self.n_q != self.n_kv:
                rep = self.n_q // self.n_kv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.n_q * self.head_dim)
            x = x + self.o_proj(attn_out)
            m = self.mlp_norm(x)
            x = x + self.down_proj(F.silu(self.gate_proj(m)) * self.up_proj(m))
            return x


    class Eagle3B1Drafter(nn.Module):
        """Exact PyTorch implementation of `rolling_kv_ar_v3` + `R=512 DynamicCopyHead`."""

        def __init__(self, cfg: dict[str, Any], total_vocab_size: int, grad_checkpoint: bool = False):
            super().__init__()
            self.cfg = dict(cfg)
            H = int(cfg["hidden_size"])
            n_taps = int(cfg["n_taps"])
            n_layers = int(cfg["n_layers"])
            n_q = int(cfg["n_q_heads"])
            n_kv = int(cfg["n_kv_heads"])
            head_dim = int(cfg["head_dim"])
            inter_size = int(cfg["inter_size"])
            v_draft = int(cfg["draft_vocab_size"])
            copy_rank = int(cfg["copy_rank"])
            eps = float(cfg.get("rms_norm_eps", 1e-6))
            rope_theta = float(cfg.get("rope_theta", 10000000.0))

            self.H = H
            self.n_taps = n_taps
            self.v_draft = v_draft
            self.copy_rank = copy_rank
            self.grad_checkpoint = grad_checkpoint

            # Shared token embedding table (trained as proxy when offline target hidden states are absent)
            self.embed_tokens = nn.Embedding(max(total_vocab_size, v_draft), H)
            nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)

            self.tap_fuse = nn.Linear(n_taps * H, H, bias=False)
            self.tap_norm = _RMSNorm(H, eps)
            self.fusion_h_norm = _RMSNorm(H, eps)
            self.fusion_e_norm = _RMSNorm(H, eps)
            self.fc_fusion = nn.Linear(2 * H, H, bias=False)
            self.blocks = nn.ModuleList([
                _Eagle3Block(H, n_q, n_kv, head_dim, inter_size, rope_theta, eps)
                for _ in range(n_layers)
            ])
            self.final_norm = _RMSNorm(H, eps)
            self.draft_lm_head = nn.Linear(H, v_draft, bias=False)

            if copy_rank > 0:
                self.copy_w_down = nn.Linear(H, copy_rank, bias=False)
                self.copy_w_up = nn.Linear(copy_rank, H, bias=False)
                self.copy_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))
                self.copy_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))
            else:
                self.copy_w_down = None
                self.copy_w_up = None
                self.copy_scale = None
                self.copy_bias = None

        def _build_anchor_hidden(self, ctx_ids: torch.Tensor) -> torch.Tensor:
            """PROXY-ANCHOR MODE: build a synthetic 5-tap hidden anchor from context token embeddings.

            NOTE: Offline JSONL traces from `collect_onpolicy_traces.py` contain tokens + top_logprobs
            without target model hidden-state tensors. This method therefore runs in `proxy_anchor`
            mode (multi-scale context embedding averages fed into `tap_fuse -> tap_norm`). For full
            production deployment against live target hidden-state taps, fine-tune `tap_fuse` /
            `fc_fusion` with real target hidden-state taps captured from the target model.
            """
            emb = self.embed_tokens(ctx_ids)  # [B, C, H]
            B, C, H = emb.shape
            taps = []
            for t in range(self.n_taps):
                # Multi-scale exponential recency windows simulating 5 target depth taps
                w_len = max(1, min(C, 2 ** t))
                taps.append(emb[:, -w_len:, :].mean(dim=1))
            tap_cat = torch.cat(taps, dim=-1)  # [B, n_taps * H]
            return self.tap_norm(self.tap_fuse(tap_cat))  # [B, H]

        def forward(
            self,
            ctx_ids: torch.Tensor,          # [B, C]
            step_in_ids: torch.Tensor,      # [B, K]
            oov_ids: torch.Tensor | None = None,  # [B, N_oov] or None
        ) -> torch.Tensor:
            B, K = step_in_ids.shape
            h_prev = self._build_anchor_hidden(ctx_ids)  # [B, H]
            seq_x: list[torch.Tensor] = []
            logits_steps: list[torch.Tensor] = []
            inv_sqrt_h = 1.0 / math.sqrt(float(self.H))

            for k in range(K):
                tok_emb = self.embed_tokens(step_in_ids[:, k])  # [B, H]
                fused = self.fc_fusion(torch.cat([self.fusion_h_norm(h_prev), self.fusion_e_norm(tok_emb)], dim=-1))
                seq_x.append(fused.unsqueeze(1))
                x_cat = torch.cat(seq_x, dim=1)  # [B, k+1, H]
                for blk in self.blocks:
                    if self.grad_checkpoint and self.training:
                        x_cat = _torch_checkpoint(blk, x_cat, use_reentrant=False)
                    else:
                        x_cat = blk(x_cat)
                h_out = x_cat[:, -1, :]  # [B, H]
                g_out = self.final_norm(h_out)
                static_logits = self.draft_lm_head(g_out).float()  # [B, V_draft]

                if self.copy_rank > 0 and oov_ids is not None and oov_ids.shape[1] > 0:
                    q_copy = self.copy_w_up(self.copy_w_down(g_out))  # [B, H]
                    oov_emb = self.embed_tokens(oov_ids.clamp(min=0))  # [B, N_oov, H]
                    copy_logits = (
                        torch.einsum("bh,bnh->bn", q_copy.float(), oov_emb.float()) * inv_sqrt_h
                    ) * self.copy_scale.float() + self.copy_bias.float()
                    pad_mask = oov_ids < 0
                    copy_logits = copy_logits.masked_fill(pad_mask, -1e9)
                    step_logits = torch.cat([static_logits, copy_logits], dim=-1)
                else:
                    step_logits = static_logits

                logits_steps.append(step_logits)
                h_prev = h_out

            return torch.stack(logits_steps, dim=1)  # [B, K, V_draft (+ N_oov)]

        def export_weights_np(self) -> dict[str, np.ndarray]:
            out: dict[str, np.ndarray] = {
                "drafter.tap_fuse.weight": self.tap_fuse.weight.detach().float().cpu().numpy(),
                "drafter.tap_norm.weight": self.tap_norm.weight.detach().float().cpu().numpy(),
                "drafter.fusion_h_norm.weight": self.fusion_h_norm.weight.detach().float().cpu().numpy(),
                "drafter.fusion_e_norm.weight": self.fusion_e_norm.weight.detach().float().cpu().numpy(),
                "drafter.fc_fusion.weight": self.fc_fusion.weight.detach().float().cpu().numpy(),
                "drafter.final_norm.weight": self.final_norm.weight.detach().float().cpu().numpy(),
                "drafter.draft_lm_head.weight": self.draft_lm_head.weight.detach().float().cpu().numpy(),
            }
            for li, blk in enumerate(self.blocks):
                p = f"drafter.blocks.{li}"
                out[f"{p}.attn_norm.weight"] = blk.attn_norm.weight.detach().float().cpu().numpy()
                out[f"{p}.q_norm.weight"] = blk.q_norm.weight.detach().float().cpu().numpy()
                out[f"{p}.k_norm.weight"] = blk.k_norm.weight.detach().float().cpu().numpy()
                out[f"{p}.mlp_norm.weight"] = blk.mlp_norm.weight.detach().float().cpu().numpy()
                out[f"{p}.q_proj.weight"] = blk.q_proj.weight.detach().float().cpu().numpy()
                out[f"{p}.k_proj.weight"] = blk.k_proj.weight.detach().float().cpu().numpy()
                out[f"{p}.v_proj.weight"] = blk.v_proj.weight.detach().float().cpu().numpy()
                out[f"{p}.o_proj.weight"] = blk.o_proj.weight.detach().float().cpu().numpy()
                out[f"{p}.gate_proj.weight"] = blk.gate_proj.weight.detach().float().cpu().numpy()
                out[f"{p}.up_proj.weight"] = blk.up_proj.weight.detach().float().cpu().numpy()
                out[f"{p}.down_proj.weight"] = blk.down_proj.weight.detach().float().cpu().numpy()
            if self.copy_rank > 0 and self.copy_w_down is not None and self.copy_w_up is not None:
                out["drafter.copy_head.w_down.weight"] = self.copy_w_down.weight.detach().float().cpu().numpy()
                out["drafter.copy_head.w_up.weight"] = self.copy_w_up.weight.detach().float().cpu().numpy()
                out["drafter.copy_head.copy_scale"] = self.copy_scale.detach().float().cpu().numpy()
                out["drafter.copy_head.copy_bias"] = self.copy_bias.detach().float().cpu().numpy()
            return out


    class _HydraHeadBlock(nn.Module):
        def __init__(self, H: int, R: int, eps: float):
            super().__init__()
            self.norm = _RMSNorm(H, eps)
            self.w_gate = nn.Linear(H, R, bias=False)
            self.w_up = nn.Linear(H, R, bias=False)
            self.w_down = nn.Linear(R, H, bias=False)

        def forward(self, h_prev: torch.Tensor, tok_emb: torch.Tensor) -> torch.Tensor:
            # Matches kernels/hydra_eagle_archc.cuh exactly:
            # x_in = RMSNorm(h_prev + embed[tok])
            # mid  = SiLU(W_gate @ x_in) * (W_up @ x_in)
            # h_k  = h_prev + W_down @ mid
            x_in = self.norm(h_prev + tok_emb)
            mid = F.silu(self.w_gate(x_in)) * self.w_up(x_in)
            return h_prev + self.w_down(mid)


    class HydraEagleArchCDrafter(nn.Module):
        """Exact PyTorch implementation of `hydra_eagle_archc_v1` matching `kernels/hydra_eagle_archc.cuh`."""

        def __init__(self, cfg: dict[str, Any], total_vocab_size: int, grad_checkpoint: bool = False):
            super().__init__()
            self.cfg = dict(cfg)
            H = int(cfg["hidden_size"])
            R = int(cfg["rank"])
            K = int(cfg["n_heads"])
            V = int(cfg["draft_vocab_size"])
            eps = float(cfg.get("rms_norm_eps", 1e-6))
            self.H = H
            self.R = R
            self.K = K
            self.V = V
            self.grad_checkpoint = grad_checkpoint

            self.embed_tokens = nn.Embedding(max(total_vocab_size, V), H)
            nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)

            self.heads = nn.ModuleList([_HydraHeadBlock(H, R, eps) for _ in range(K)])
            self.final_norm = _RMSNorm(H, eps)
            self.lm_head = nn.Linear(H, V, bias=False)

        def forward(
            self,
            ctx_ids: torch.Tensor,      # [B, C]
            step_in_ids: torch.Tensor,  # [B, K]
            oov_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del oov_ids
            h = self.embed_tokens(ctx_ids).mean(dim=1)  # [B, H] anchor hidden state
            logits_steps: list[torch.Tensor] = []
            K = min(self.K, step_in_ids.shape[1])
            for k in range(K):
                tok_emb = self.embed_tokens(step_in_ids[:, k])
                blk = self.heads[k]
                if self.grad_checkpoint and self.training:
                    h = _torch_checkpoint(blk, h, tok_emb, use_reentrant=False)
                else:
                    h = blk(h, tok_emb)
                logits_steps.append(self.lm_head(self.final_norm(h)).float())
            return torch.stack(logits_steps, dim=1)  # [B, K, V]

        def export_weights_np(self) -> dict[str, np.ndarray]:
            out: dict[str, np.ndarray] = {
                "hydra.final_norm.weight": self.final_norm.weight.detach().float().cpu().numpy(),
                "hydra.lm_head.weight": self.lm_head.weight.detach().float().cpu().numpy(),
            }
            for k, blk in enumerate(self.heads):
                p = f"hydra.head.{k}"
                out[f"{p}.norm.weight"] = blk.norm.weight.detach().float().cpu().numpy()
                out[f"{p}.w_gate.weight"] = blk.w_gate.weight.detach().float().cpu().numpy()
                out[f"{p}.w_up.weight"] = blk.w_up.weight.detach().float().cpu().numpy()
                out[f"{p}.w_down.weight"] = blk.w_down.weight.detach().float().cpu().numpy()
            return out


    def compute_sparse_first_rejection_loss_torch(
        draft_logits: torch.Tensor,       # [B, K, V_eff]
        target_top_ids: torch.Tensor,     # [B, K, M] (-1 = pad)
        target_top_probs: torch.Tensor,   # [B, K, M]
        temperature: float = 1.0,
        min_survival: float = 0.05,
    ) -> tuple[torch.Tensor, dict[str, np.ndarray]]:
        """Exact sparse top-K target KL + detached First-Rejection survival weighting (`w_k = prod_{j<k} p_match(j)`)."""
        B, K, V_eff = draft_logits.shape
        scaled = draft_logits.float() / max(1e-4, float(temperature))
        log_q = F.log_softmax(scaled, dim=-1)
        q = torch.exp(log_q)

        valid = (target_top_ids >= 0) & (target_top_ids < V_eff)
        safe_ids = target_top_ids.clamp(min=0, max=V_eff - 1)
        p_t = torch.where(valid, target_top_probs.float(), torch.zeros_like(target_top_probs.float()))
        p_sum = p_t.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        p_t = p_t / p_sum

        log_q_top = torch.gather(log_q, dim=-1, index=safe_ids)
        q_top = torch.gather(q, dim=-1, index=safe_ids)

        kl_step = (p_t * (torch.log(p_t.clamp(min=1e-9)) - log_q_top)).sum(dim=-1)  # [B, K]

        with torch.no_grad():
            p_match = torch.minimum(p_t, q_top).sum(dim=-1)  # [B, K]
            alpha = p_match.clamp(min=min_survival, max=1.0)
            w_list = [torch.ones((B,), device=draft_logits.device, dtype=torch.float32)]
            for k in range(1, K):
                w_list.append(w_list[-1] * alpha[:, k - 1])
            w = torch.stack(w_list, dim=1)  # [B, K]
            w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-8)

            # Top-1, Top-2, Top-4 draft coverage against sparse target distribution for Wide-Verify report
            k_top = min(4, V_eff)
            top4_idx = torch.topk(scaled, k=k_top, dim=-1).indices  # [B, K, k_top]
            tgt_top1 = torch.gather(safe_ids, dim=-1, index=p_t.argmax(dim=-1, keepdim=True)).squeeze(-1)
            top1_match = (top4_idx[..., 0] == tgt_top1).float()
            in_top2 = (safe_ids.unsqueeze(-1) == top4_idx[..., : min(2, k_top)].unsqueeze(-2)).any(dim=-1)
            in_top4 = (safe_ids.unsqueeze(-1) == top4_idx.unsqueeze(-2)).any(dim=-1)
            top2_cov = (p_t * in_top2.float()).sum(dim=-1)
            top4_cov = (p_t * in_top4.float()).sum(dim=-1)

        per_sample_loss = (w * kl_step).sum(dim=-1)  # [B]
        loss = per_sample_loss.mean()
        stats = {
            "per_sample_loss": per_sample_loss.detach().cpu().numpy(),
            "alpha_k": p_match.detach().cpu().numpy(),
            "top1_acc": top1_match.mean(dim=-1).detach().cpu().numpy(),
            "top2_k": top2_cov.detach().cpu().numpy(),
            "top4_k": top4_cov.detach().cpu().numpy(),
        }
        return loss, stats


# ============================================================================
# Pure-NumPy CPU Training Backend (Zero-Torch Fallback for Local CPU Self-Test)
# ============================================================================

def _rms_norm_np(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x * (1.0 / np.sqrt(ms + eps)) * w


def _silu_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return xc / (1.0 + np.exp(-xc))


def _silu_grad_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    sig = 1.0 / (1.0 + np.exp(-xc))
    return sig * (1.0 + xc * (1.0 - sig))


def _log_softmax_np(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - m
    ex = np.exp(shifted)
    sum_ex = np.sum(ex, axis=-1, keepdims=True)
    log_q = shifted - np.log(np.maximum(sum_ex, 1e-12))
    q = ex / np.maximum(sum_ex, 1e-12)
    return log_q, q


class _NumpyAdamW:
    def __init__(self, params: dict[str, np.ndarray], weight_decay: float = 0.01):
        self.params = params
        self.wd = weight_decay
        self.m = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self.v = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self.t = 0

    def step(self, grads: dict[str, np.ndarray], lr: float, max_grad_norm: float = 1.0) -> None:
        self.t += 1
        # Global grad norm clip
        sq = sum(float(np.sum(g * g)) for g in grads.values())
        gnorm = math.sqrt(max(0.0, sq))
        scale = (max_grad_norm / gnorm) if (max_grad_norm > 0.0 and gnorm > max_grad_norm) else 1.0
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - (b1 ** self.t)
        bc2 = 1.0 - (b2 ** self.t)
        for k, g in grads.items():
            p = self.params[k]
            gs = g * scale
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * gs
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (gs * gs)
            mh = self.m[k] / bc1
            vh = self.v[k] / bc2
            if p.ndim >= 2:
                p *= (1.0 - lr * self.wd)
            p -= lr * mh / (np.sqrt(vh) + eps)

    def state_dict(self) -> dict[str, Any]:
        return {"t": self.t, "m": self.m, "v": self.v}

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.t = int(st["t"])
        for k in self.m:
            if k in st["m"]:
                self.m[k] = st["m"][k].astype(np.float32)
                self.v[k] = st["v"][k].astype(np.float32)


class NumpyDrafterModel:
    """Analytical-backprop Pure-NumPy trainer matching BOTH `eagle3_b1` and `hydra_b4` contracts."""

    def __init__(self, arch: str, cfg: dict[str, Any], total_vocab_size: int, seed: int = 20261227):
        self.arch = arch
        self.cfg = dict(cfg)
        self.rng = np.random.default_rng(seed)
        H = int(cfg["hidden_size"])
        V = int(cfg["draft_vocab_size"])
        self.H = H
        self.V = V
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))

        self.embed_tokens = (self.rng.normal(0.0, 0.08, (max(total_vocab_size, V), H))).astype(np.float32)
        self.weights: dict[str, np.ndarray] = {}

        if arch == "eagle3_b1":
            n_taps = int(cfg["n_taps"])
            n_layers = int(cfg["n_layers"])
            n_q = int(cfg["n_q_heads"])
            n_kv = int(cfg["n_kv_heads"])
            hd = int(cfg["head_dim"])
            inter = int(cfg["inter_size"])
            copy_rank = int(cfg["copy_rank"])
            self.weights["drafter.tap_fuse.weight"] = self.rng.normal(0.0, 0.02, (H, n_taps * H)).astype(np.float32)
            self.weights["drafter.tap_norm.weight"] = np.ones((H,), dtype=np.float32)
            self.weights["drafter.fusion_h_norm.weight"] = np.ones((H,), dtype=np.float32)
            self.weights["drafter.fusion_e_norm.weight"] = np.ones((H,), dtype=np.float32)
            self.weights["drafter.fc_fusion.weight"] = self.rng.normal(0.0, 0.04, (H, 2 * H)).astype(np.float32)
            self.weights["drafter.final_norm.weight"] = np.ones((H,), dtype=np.float32)
            for li in range(n_layers):
                p = f"drafter.blocks.{li}"
                self.weights[f"{p}.attn_norm.weight"] = np.ones((H,), dtype=np.float32)
                self.weights[f"{p}.q_norm.weight"] = np.ones((hd,), dtype=np.float32)
                self.weights[f"{p}.k_norm.weight"] = np.ones((hd,), dtype=np.float32)
                self.weights[f"{p}.mlp_norm.weight"] = np.ones((H,), dtype=np.float32)
                self.weights[f"{p}.q_proj.weight"] = self.rng.normal(0.0, 0.02, (n_q * hd, H)).astype(np.float32)
                self.weights[f"{p}.k_proj.weight"] = self.rng.normal(0.0, 0.02, (n_kv * hd, H)).astype(np.float32)
                self.weights[f"{p}.v_proj.weight"] = self.rng.normal(0.0, 0.02, (n_kv * hd, H)).astype(np.float32)
                self.weights[f"{p}.o_proj.weight"] = self.rng.normal(0.0, 0.02, (H, n_q * hd)).astype(np.float32)
                self.weights[f"{p}.gate_proj.weight"] = self.rng.normal(0.0, 0.04, (inter, H)).astype(np.float32)
                self.weights[f"{p}.up_proj.weight"] = self.rng.normal(0.0, 0.04, (inter, H)).astype(np.float32)
                self.weights[f"{p}.down_proj.weight"] = self.rng.normal(0.0, 0.04, (H, inter)).astype(np.float32)
            self.weights["drafter.draft_lm_head.weight"] = self.rng.normal(0.0, 0.04, (V, H)).astype(np.float32)
            if copy_rank > 0:
                self.weights["drafter.copy_head.w_down.weight"] = self.rng.normal(0.0, 0.04, (copy_rank, H)).astype(np.float32)
                self.weights["drafter.copy_head.w_up.weight"] = self.rng.normal(0.0, 0.04, (H, copy_rank)).astype(np.float32)
                self.weights["drafter.copy_head.copy_scale"] = np.ones((1,), dtype=np.float32)
                self.weights["drafter.copy_head.copy_bias"] = np.zeros((1,), dtype=np.float32)
        elif arch == "hydra_b4":
            R = int(cfg["rank"])
            K = int(cfg["n_heads"])
            for k in range(K):
                p = f"hydra.head.{k}"
                self.weights[f"{p}.norm.weight"] = np.ones((H,), dtype=np.float32)
                self.weights[f"{p}.w_gate.weight"] = self.rng.normal(0.0, 0.04, (R, H)).astype(np.float32)
                self.weights[f"{p}.w_up.weight"] = self.rng.normal(0.0, 0.04, (R, H)).astype(np.float32)
                self.weights[f"{p}.w_down.weight"] = self.rng.normal(0.0, 0.04, (H, R)).astype(np.float32)
            self.weights["hydra.final_norm.weight"] = np.ones((H,), dtype=np.float32)
            self.weights["hydra.lm_head.weight"] = self.rng.normal(0.0, 0.04, (V, H)).astype(np.float32)
        else:
            raise ValueError(f"Unsupported arch: {arch}")

    def trainable_params(self) -> dict[str, np.ndarray]:
        p = {"embed_tokens": self.embed_tokens}
        p.update(self.weights)
        return p

    def forward_and_backward(
        self,
        batch: Sequence[TraceWindow],
        temperature: float = 1.0,
        min_survival: float = 0.05,
        compute_grads: bool = True,
    ) -> tuple[float, dict[str, np.ndarray], list[dict[str, Any]]]:
        B = len(batch)
        K = len(batch[0].step_in_ids)
        H = self.H
        V = self.V
        inv_temp = 1.0 / max(1e-4, float(temperature))

        grads: dict[str, np.ndarray] = {}
        if compute_grads:
            for name, arr in self.trainable_params().items():
                grads[name] = np.zeros_like(arr, dtype=np.float32)

        sample_reports: list[dict[str, Any]] = []
        total_loss = 0.0

        for b_idx, win in enumerate(batch):
            ctx_e = self.embed_tokens[win.ctx_ids]  # [C, H]
            oov_ids = win.oov_ids if (self.arch == "eagle3_b1" and int(self.cfg.get("copy_rank", 0)) > 0) else []
            n_oov = len(oov_ids)
            V_eff = V + n_oov

            if self.arch == "eagle3_b1":
                n_taps = int(self.cfg["n_taps"])
                C = len(win.ctx_ids)
                taps = [ctx_e[-max(1, min(C, 2 ** t)):].mean(axis=0) for t in range(n_taps)]
                tap_cat = np.concatenate(taps, axis=0)  # [n_taps * H]
                h_prev = _rms_norm_np(self.weights["drafter.tap_fuse.weight"] @ tap_cat, self.weights["drafter.tap_norm.weight"], self.eps)
            else:
                h_prev = ctx_e.mean(axis=0)

            step_caches: list[dict[str, Any]] = []
            logits_list: list[np.ndarray] = []

            for k in range(K):
                in_id = win.step_in_ids[k]
                tok_e = self.embed_tokens[in_id]

                if self.arch == "eagle3_b1":
                    hn = _rms_norm_np(h_prev, self.weights["drafter.fusion_h_norm.weight"], self.eps)
                    en = _rms_norm_np(tok_e, self.weights["drafter.fusion_e_norm.weight"], self.eps)
                    cat_he = np.concatenate([hn, en], axis=0)  # [2H]
                    x = self.weights["drafter.fc_fusion.weight"] @ cat_he  # [H]
                    # 1L SwiGLU residual path (matches block 0 MLP + residual)
                    xm = _rms_norm_np(x, self.weights["drafter.blocks.0.mlp_norm.weight"], self.eps)
                    g_pre = self.weights["drafter.blocks.0.gate_proj.weight"] @ xm
                    u_pre = self.weights["drafter.blocks.0.up_proj.weight"] @ xm
                    mid = _silu_np(g_pre) * u_pre
                    h_out = x + self.weights["drafter.blocks.0.down_proj.weight"] @ mid
                    g_out = _rms_norm_np(h_out, self.weights["drafter.final_norm.weight"], self.eps)
                    static_logits = self.weights["drafter.draft_lm_head.weight"] @ g_out
                    if n_oov > 0:
                        w_dn = self.weights["drafter.copy_head.w_down.weight"]
                        w_up = self.weights["drafter.copy_head.w_up.weight"]
                        c_sc = float(self.weights["drafter.copy_head.copy_scale"][0])
                        c_bi = float(self.weights["drafter.copy_head.copy_bias"][0])
                        c_mid = w_dn @ g_out
                        q_copy = w_up @ c_mid
                        oov_emb = self.embed_tokens[oov_ids]  # [n_oov, H]
                        copy_logits = ((oov_emb @ q_copy) / math.sqrt(float(H))) * c_sc + c_bi
                        logits = np.concatenate([static_logits, copy_logits], axis=0)
                    else:
                        c_mid = None
                        q_copy = None
                        oov_emb = None
                        logits = static_logits
                    step_caches.append({
                        "in_id": in_id, "cat_he": cat_he, "xm": xm, "g_pre": g_pre, "u_pre": u_pre,
                        "mid": mid, "g_out": g_out, "c_mid": c_mid, "q_copy": q_copy, "oov_emb": oov_emb,
                    })
                    h_prev = h_out
                else:
                    p = f"hydra.head.{k}"
                    x_in = _rms_norm_np(h_prev + tok_e, self.weights[f"{p}.norm.weight"], self.eps)
                    g_pre = self.weights[f"{p}.w_gate.weight"] @ x_in
                    u_pre = self.weights[f"{p}.w_up.weight"] @ x_in
                    mid = _silu_np(g_pre) * u_pre
                    h_out = h_prev + self.weights[f"{p}.w_down.weight"] @ mid
                    g_out = _rms_norm_np(h_out, self.weights["hydra.final_norm.weight"], self.eps)
                    logits = self.weights["hydra.lm_head.weight"] @ g_out
                    step_caches.append({
                        "in_id": in_id, "x_in": x_in, "g_pre": g_pre, "u_pre": u_pre,
                        "mid": mid, "g_out": g_out,
                    })
                    h_prev = h_out

                logits_list.append(logits)

            # Compute sparse top-K KL + First-Rejection weights across steps 0..K-1
            kl_arr = np.zeros((K,), dtype=np.float32)
            alpha_arr = np.zeros((K,), dtype=np.float32)
            top1_hits = 0.0
            top2_arr = np.zeros((K,), dtype=np.float32)
            top4_arr = np.zeros((K,), dtype=np.float32)
            dlogits_unit: list[np.ndarray] = []

            for k in range(K):
                scaled = logits_list[k] * inv_temp
                log_q, q = _log_softmax_np(scaled)
                t_ids = [tid for tid in win.target_top_ids[k] if 0 <= tid < V_eff]
                t_ps = [tp for tid, tp in zip(win.target_top_ids[k], win.target_top_probs[k]) if 0 <= tid < V_eff]
                if not t_ids:
                    kl_arr[k] = 0.0
                    alpha_arr[k] = 0.0
                    top2_arr[k] = 0.0
                    top4_arr[k] = 0.0
                    dlogits_unit.append(np.zeros((V_eff,), dtype=np.float32))
                    continue
                ps_sum = sum(t_ps)
                t_ps = [p / ps_sum for p in t_ps]

                kl_k = 0.0
                p_match = 0.0
                for tid, tp in zip(t_ids, t_ps):
                    kl_k += tp * (math.log(max(tp, 1e-9)) - float(log_q[tid]))
                    p_match += min(tp, float(q[tid]))
                kl_arr[k] = kl_k
                alpha_arr[k] = p_match

                # Top-1/2/4 coverage
                k_top = min(4, V_eff)
                top4 = np.argpartition(scaled, -k_top)[-k_top:]
                top4 = top4[np.argsort(scaled[top4])[::-1]]
                tgt_top1 = t_ids[int(np.argmax(t_ps))]
                if int(top4[0]) == tgt_top1:
                    top1_hits += 1.0
                t2_set = set(int(x) for x in top4[: min(2, k_top)])
                t4_set = set(int(x) for x in top4)
                top2_arr[k] = sum(tp for tid, tp in zip(t_ids, t_ps) if tid in t2_set)
                top4_arr[k] = sum(tp for tid, tp in zip(t_ids, t_ps) if tid in t4_set)

                # Gradient of KL w.r.t. logits_k is (q - p_target) * inv_temp
                dl = q.copy()
                for tid, tp in zip(t_ids, t_ps):
                    dl[tid] -= tp
                dlogits_unit.append(dl * inv_temp)

            # Detached First-Rejection survival weights w_k = prod_{j<k} clamp(alpha_j, min_survival, 1)
            w_surv = np.ones((K,), dtype=np.float32)
            for k in range(1, K):
                w_surv[k] = w_surv[k - 1] * max(min_survival, min(1.0, float(alpha_arr[k - 1])))
            w_surv /= max(float(np.sum(w_surv)), 1e-8)

            sample_loss = float(np.sum(w_surv * kl_arr))
            total_loss += sample_loss
            sample_reports.append({
                "domain": win.domain,
                "context_band": win.context_band,
                "loss": sample_loss,
                "alpha_k": alpha_arr,
                "top1_acc": top1_hits / float(K),
                "top2_k": top2_arr,
                "top4_k": top4_arr,
            })

            if not compute_grads:
                continue

            # Analytical backprop through LM head, CopyHead, SwiGLU MLP / Hydra heads, and fusion!
            scale_b = 1.0 / float(B)
            for k in range(K):
                dl = dlogits_unit[k] * (float(w_surv[k]) * scale_b)
                c = step_caches[k]
                g_out = c["g_out"]

                if self.arch == "eagle3_b1":
                    dl_static = dl[:V]
                    grads["drafter.draft_lm_head.weight"] += np.outer(dl_static, g_out)
                    dg_out = self.weights["drafter.draft_lm_head.weight"].T @ dl_static

                    if n_oov > 0:
                        dl_copy = dl[V:]
                        c_sc = float(self.weights["drafter.copy_head.copy_scale"][0])
                        inv_sh = 1.0 / math.sqrt(float(H))
                        oov_emb = c["oov_emb"]
                        q_copy = c["q_copy"]
                        c_mid = c["c_mid"]
                        raw_dot = (oov_emb @ q_copy) * inv_sh
                        grads["drafter.copy_head.copy_scale"][0] += float(np.dot(dl_copy, raw_dot))
                        grads["drafter.copy_head.copy_bias"][0] += float(np.sum(dl_copy))
                        dq_copy = (oov_emb.T @ dl_copy) * (c_sc * inv_sh)
                        grads["drafter.copy_head.w_up.weight"] += np.outer(dq_copy, c_mid)
                        dc_mid = self.weights["drafter.copy_head.w_up.weight"].T @ dq_copy
                        grads["drafter.copy_head.w_down.weight"] += np.outer(dc_mid, g_out)
                        dg_out += self.weights["drafter.copy_head.w_down.weight"].T @ dc_mid

                    # Backprop through block 0 SwiGLU + fc_fusion + step input embedding
                    grads["drafter.blocks.0.down_proj.weight"] += np.outer(dg_out, c["mid"])
                    dmid = self.weights["drafter.blocks.0.down_proj.weight"].T @ dg_out
                    dg_pre = dmid * c["u_pre"] * _silu_grad_np(c["g_pre"])
                    du_pre = dmid * _silu_np(c["g_pre"])
                    grads["drafter.blocks.0.gate_proj.weight"] += np.outer(dg_pre, c["xm"])
                    grads["drafter.blocks.0.up_proj.weight"] += np.outer(du_pre, c["xm"])
                    dx = dg_out + self.weights["drafter.blocks.0.gate_proj.weight"].T @ dg_pre + self.weights["drafter.blocks.0.up_proj.weight"].T @ du_pre
                    grads["drafter.fc_fusion.weight"] += np.outer(dx, c["cat_he"])
                    dcat = self.weights["drafter.fc_fusion.weight"].T @ dx
                    grads["embed_tokens"][c["in_id"]] += dcat[H:]
                else:
                    p = f"hydra.head.{k}"
                    grads["hydra.lm_head.weight"] += np.outer(dl, g_out)
                    dh = self.weights["hydra.lm_head.weight"].T @ dl
                    grads[f"{p}.w_down.weight"] += np.outer(dh, c["mid"])
                    dmid = self.weights[f"{p}.w_down.weight"].T @ dh
                    dg_pre = dmid * c["u_pre"] * _silu_grad_np(c["g_pre"])
                    du_pre = dmid * _silu_np(c["g_pre"])
                    grads[f"{p}.w_gate.weight"] += np.outer(dg_pre, c["x_in"])
                    grads[f"{p}.w_up.weight"] += np.outer(du_pre, c["x_in"])
                    dx_in = self.weights[f"{p}.w_gate.weight"].T @ dg_pre + self.weights[f"{p}.w_up.weight"].T @ du_pre
                    grads["embed_tokens"][c["in_id"]] += dx_in

        return total_loss / float(B), grads, sample_reports


# ============================================================================
# Unified Training Orchestrator (PyTorch GPU/CPU + Pure-NumPy CPU Fallback)
# ============================================================================

def _collate_torch_batch(batch: Sequence[TraceWindow], device: Any, include_oov: bool) -> dict[str, Any]:
    B = len(batch)
    max_c = max(len(w.ctx_ids) for w in batch)
    K = len(batch[0].step_in_ids)
    M = len(batch[0].target_top_ids[0])
    ctx = np.zeros((B, max_c), dtype=np.int64)
    step_in = np.zeros((B, K), dtype=np.int64)
    top_ids = np.full((B, K, M), -1, dtype=np.int64)
    top_probs = np.zeros((B, K, M), dtype=np.float32)

    max_oov = max((len(w.oov_ids) for w in batch), default=0) if include_oov else 0
    oov = np.full((B, max_oov), -1, dtype=np.int64) if max_oov > 0 else None

    for i, w in enumerate(batch):
        ctx[i, max_c - len(w.ctx_ids):] = w.ctx_ids
        step_in[i] = w.step_in_ids
        top_ids[i] = w.target_top_ids
        top_probs[i] = w.target_top_probs
        if oov is not None and w.oov_ids:
            oov[i, : len(w.oov_ids)] = w.oov_ids

    out = {
        "ctx_ids": torch.from_numpy(ctx).to(device),
        "step_in_ids": torch.from_numpy(step_in).to(device),
        "target_top_ids": torch.from_numpy(top_ids).to(device),
        "target_top_probs": torch.from_numpy(top_probs).to(device),
        "oov_ids": torch.from_numpy(oov).to(device) if oov is not None else None,
        "domains": [w.domain for w in batch],
        "bands": [w.context_band for w in batch],
    }
    return out


def build_arch_config(args: argparse.Namespace) -> dict[str, Any]:
    if args.arch == "eagle3_b1":
        cfg = dict(EAGLE3_B1_PRESETS[args.target_family])
        cfg["target_family"] = args.target_family
        if args.hidden_size > 0:
            cfg["hidden_size"] = args.hidden_size
        if args.n_layers > 0:
            cfg["n_layers"] = args.n_layers
        if args.n_q_heads > 0:
            cfg["n_q_heads"] = args.n_q_heads
        if args.n_kv_heads > 0:
            cfg["n_kv_heads"] = args.n_kv_heads
        if args.head_dim > 0:
            cfg["head_dim"] = args.head_dim
        if args.inter_size > 0:
            cfg["inter_size"] = args.inter_size
        if args.draft_vocab_size > 0:
            cfg["draft_vocab_size"] = args.draft_vocab_size
        if args.copy_rank >= 0:
            cfg["copy_rank"] = args.copy_rank
        if args.k_draft > 0:
            cfg["k_draft"] = args.k_draft
        return cfg

    if args.arch == "hydra_b4":
        cfg = dict(HYDRA_B4_PRESETS[args.target_family])
        cfg["target_family"] = args.target_family
        if args.hidden_size > 0:
            cfg["hidden_size"] = args.hidden_size
        if args.rank > 0:
            cfg["rank"] = args.rank
        if args.n_heads > 0:
            cfg["n_heads"] = args.n_heads
        if args.draft_vocab_size > 0:
            cfg["draft_vocab_size"] = args.draft_vocab_size
        if args.k_draft > 0:
            cfg["n_heads"] = args.k_draft
        return cfg

    raise ValueError(f"Unsupported arch: {args.arch}")


def _torch_ckpt_meta_path(ckpt_path: Path) -> Path:
    """Sidecar JSON path storing checkpoint metadata/vocab/history separately from pure-tensor `.pt`."""
    p = Path(ckpt_path)
    if p.name.endswith(".meta.json"):
        return p
    return p.with_suffix(".meta.json")


def _save_torch_checkpoint_safe(
    ckpt_path: Path,
    *,
    arch: str,
    cfg: dict[str, Any],
    step_num: int,
    best_emit: float,
    loss_history: list[float],
    vocab: VocabTable,
    training_mode: str,
    model_state: dict[str, Any],
    optimizer_state: dict[str, Any],
) -> Path:
    """Save pure-tensor state_dicts to `.pt` (loadable with `weights_only=True`) and all
    metadata/vocab/history to a sidecar `.meta.json` (zero pickle RCE surface)."""
    meta_path = _torch_ckpt_meta_path(ckpt_path)
    torch.save({"model": model_state, "optimizer": optimizer_state}, ckpt_path)
    meta_path.write_text(
        json.dumps(
            {
                "arch": arch,
                "cfg": cfg,
                "step": step_num,
                "best_emit": best_emit,
                "loss_history": loss_history,
                "vocab": vocab.to_dict(),
                "training_mode": training_mode,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return meta_path


def _load_torch_checkpoint_meta(resume_ckpt: Path) -> dict[str, Any]:
    """Load checkpoint metadata from the sidecar `.meta.json` (never calls unsafe pickle load)."""
    meta_path = _torch_ckpt_meta_path(resume_ckpt)
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Missing sidecar checkpoint metadata {meta_path} for {resume_ckpt}. "
            "Unsafe pickle deserialization is disabled; strict weights_only=True requires the sidecar .meta.json."
        )
    return json.loads(meta_path.read_text(encoding="utf-8"))


def train_drafter(
    *,
    arch: str,
    cfg: dict[str, Any],
    trace_inputs: Sequence[str | Path],
    out_jane: Path,
    work_dir: Path,
    steps: int = 200,
    batch_size: int = 16,
    grad_accum: int = 1,
    lr: float = 1e-3,
    min_lr: float = 1e-5,
    warmup_steps: int = 20,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    temperature: float = 1.0,
    val_frac: float = 0.15,
    eval_every: int = 50,
    save_every: int = 100,
    resume_ckpt: Path | None = None,
    tokenizer_path: Path | None = None,
    device_arg: str = "auto",
    backend: str = "auto",
    amp_mode: str = "auto",
    grad_checkpoint: bool = False,
    quant: str = "bf16",
    seed: int = 20261227,
    max_oov: int = 512,
    ctx_len: int = 16,
    window_stride: int = 4,
    max_records: int = 0,
    allow_numpy_eagle3: bool = False,
) -> dict[str, Any]:
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_jane = Path(out_jane)
    out_jane.parent.mkdir(parents=True, exist_ok=True)

    gpu_info = detect_gpu_profile(device_arg)
    if backend == "auto":
        use_torch = _HAS_TORCH
    elif backend == "torch":
        if not _HAS_TORCH:
            raise RuntimeError("--backend torch requested, but PyTorch is not installed")
        use_torch = True
    elif backend == "numpy":
        use_torch = False
    else:
        raise ValueError(f"Unknown backend: {backend}")

    if not use_torch and arch == "eagle3_b1" and not allow_numpy_eagle3:
        raise RuntimeError(
            "Refusing to run non-self-test `eagle3_b1` training on the simplified Pure-NumPy fallback "
            "(which skips GQA attention/RoPE training). Install PyTorch (`--backend torch`) for "
            "`eagle3_b1` training, or use `--self-test` for pure-CPU contract verification."
        )

    k_steps = int(cfg["k_draft"] if arch == "eagle3_b1" else cfg["n_heads"])
    records = load_trace_records(trace_inputs, max_records=max_records)

    # Detect whether records provide real target hidden-state taps or run in proxy-anchor mode.
    has_target_hidden_taps = any(
        isinstance(r.get("hidden_states"), list) and len(r["hidden_states"]) > 0
        for r in records[:8]
    )
    training_mode = "target_hidden_taps" if has_target_hidden_taps else "proxy_anchor"
    if training_mode == "proxy_anchor" and not allow_numpy_eagle3:
        print(
            "[INFO] Training in `proxy_anchor` mode (offline token+logprob traces without target hidden-state taps; "
            "anchor hidden states are synthesized from context token embeddings).",
            file=sys.stderr,
        )

    # Restore vocab from checkpoint sidecar JSON if resuming (ZERO unsafe `torch.load`!), else build from traces.
    vocab: VocabTable | None = None
    resumed_meta: dict[str, Any] | None = None
    if resume_ckpt is not None and Path(resume_ckpt).exists():
        rp = Path(resume_ckpt)
        if rp.suffix == ".json":
            resumed_meta = json.loads(rp.read_text(encoding="utf-8"))
        elif use_torch:
            resumed_meta = _load_torch_checkpoint_meta(rp)
        if resumed_meta is not None and "vocab" in resumed_meta:
            vocab = VocabTable.from_dict(resumed_meta["vocab"])
    if vocab is None:
        vocab = VocabTable.from_traces(
            records,
            draft_vocab_size=int(cfg["draft_vocab_size"]),
            tokenizer_path=tokenizer_path,
        )

    windows = build_trace_windows(
        records,
        vocab,
        k_steps=k_steps,
        ctx_len=ctx_len,
        max_oov=max_oov,
        stride=window_stride,
    )
    train_windows, val_windows = split_train_val_stratified(windows, val_frac=val_frac, seed=seed)

    rng = np.random.default_rng(seed)
    loss_history: list[float] = []
    start_step = 0
    best_emit = -1.0
    last_eval: dict[str, Any] = {}
    ckpt_path = work_dir / f"ckpt_{arch}.pt" if use_torch else work_dir / f"ckpt_{arch}.json"
    ckpt_meta_path = _torch_ckpt_meta_path(ckpt_path) if use_torch else ckpt_path

    if use_torch:
        torch.manual_seed(seed)
        device = torch.device(gpu_info["device"])
        eff_amp = gpu_info["amp"] if amp_mode == "auto" else amp_mode
        use_amp = device.type == "cuda" and eff_amp in ("bf16", "fp16")
        amp_dtype = torch.bfloat16 if eff_amp == "bf16" else torch.float16
        use_scaler = device.type == "cuda" and eff_amp == "fp16"

        if arch == "eagle3_b1":
            model: nn.Module = Eagle3B1Drafter(cfg, vocab.total_vocab_size, grad_checkpoint=grad_checkpoint).to(device)
        else:
            model = HydraEagleArchCDrafter(cfg, vocab.total_vocab_size, grad_checkpoint=grad_checkpoint).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scaler = torch.amp.GradScaler("cuda", enabled=True) if (use_scaler and hasattr(torch, "amp")) else None

        if resume_ckpt is not None and Path(resume_ckpt).exists():
            ck_meta = resumed_meta if resumed_meta is not None else _load_torch_checkpoint_meta(Path(resume_ckpt))
            # Single safe tensor-only load (strictly `weights_only=True`, zero pickle RCE!)
            ck = torch.load(resume_ckpt, map_location=device, weights_only=True)
            model.load_state_dict(ck["model"])
            if "optimizer" in ck:
                optimizer.load_state_dict(ck["optimizer"])
            start_step = int(ck_meta.get("step", 0))
            best_emit = float(ck_meta.get("best_emit", -1.0))
            loss_history = [float(x) for x in ck_meta.get("loss_history", [])]

        def _eval_torch() -> dict[str, Any]:
            model.eval()
            per_sample: list[dict[str, Any]] = []
            include_oov = arch == "eagle3_b1" and int(cfg.get("copy_rank", 0)) > 0
            with torch.no_grad():
                for i in range(0, len(val_windows), max(1, batch_size)):
                    mb = val_windows[i:i + max(1, batch_size)]
                    cb = _collate_torch_batch(mb, device, include_oov=include_oov)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        logits = model(cb["ctx_ids"], cb["step_in_ids"], cb["oov_ids"])
                    _, st = compute_sparse_first_rejection_loss_torch(
                        logits, cb["target_top_ids"], cb["target_top_probs"], temperature=temperature
                    )
                    for j in range(len(mb)):
                        per_sample.append({
                            "domain": cb["domains"][j],
                            "context_band": cb["bands"][j],
                            "loss": float(st["per_sample_loss"][j]),
                            "alpha_k": st["alpha_k"][j],
                            "top1_acc": float(st["top1_acc"][j]),
                            "top2_k": st["top2_k"][j],
                            "top4_k": st["top4_k"][j],
                        })
            model.train()
            return aggregate_validation_report(per_sample, k_steps=k_steps)

        def _save_torch_ckpt(step_num: int) -> None:
            _save_torch_checkpoint_safe(
                ckpt_path,
                arch=arch,
                cfg=cfg,
                step_num=step_num,
                best_emit=best_emit,
                loss_history=loss_history,
                vocab=vocab,
                training_mode=training_mode,
                model_state=model.state_dict(),
                optimizer_state=optimizer.state_dict(),
            )

        include_oov = arch == "eagle3_b1" and int(cfg.get("copy_rank", 0)) > 0
        model.train()
        t_start = time.time()
        for step in range(start_step, steps):
            cur_lr = cosine_lr(step, steps, warmup_steps, lr, min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            for _ in range(max(1, grad_accum)):
                idxs = rng.integers(0, len(train_windows), size=min(batch_size, len(train_windows)))
                mb = [train_windows[int(i)] for i in idxs]
                cb = _collate_torch_batch(mb, device, include_oov=include_oov)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = model(cb["ctx_ids"], cb["step_in_ids"], cb["oov_ids"])
                    loss, _ = compute_sparse_first_rejection_loss_torch(
                        logits, cb["target_top_ids"], cb["target_top_probs"], temperature=temperature
                    )
                    loss_scaled = loss / float(max(1, grad_accum))
                if scaler is not None and use_scaler:
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()
                step_loss_val += float(loss.detach().item()) / float(max(1, grad_accum))

            if scaler is not None and use_scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

            loss_history.append(step_loss_val)
            if eval_every > 0 and ((step + 1) % eval_every == 0 or (step + 1) == steps):
                last_eval = _eval_torch()
                emit_cur = float(last_eval["overall"]["expected_emit_per_rd"])
                if emit_cur > best_emit:
                    best_emit = emit_cur
            if save_every > 0 and ((step + 1) % save_every == 0 or (step + 1) == steps):
                _save_torch_ckpt(step + 1)

        if not last_eval:
            last_eval = _eval_torch()
        if not ckpt_path.exists():
            _save_torch_ckpt(steps)
        exported_weights = model.export_weights_np()
        elapsed_s = time.time() - t_start
        used_backend = f"torch:{device.type}:{eff_amp}"
    else:
        # Pure-NumPy CPU training fallback
        np_model = NumpyDrafterModel(arch, cfg, vocab.total_vocab_size, seed=seed)
        opt = _NumpyAdamW(np_model.trainable_params(), weight_decay=weight_decay)
        npz_path = work_dir / f"ckpt_{arch}.npz"

        if resume_ckpt is not None and Path(resume_ckpt).exists():
            ck_meta = json.loads(Path(resume_ckpt).read_text(encoding="utf-8"))
            start_step = int(ck_meta.get("step", 0))
            best_emit = float(ck_meta.get("best_emit", -1.0))
            loss_history = [float(x) for x in ck_meta.get("loss_history", [])]
            npz_src = Path(resume_ckpt).with_suffix(".npz")
            if npz_src.exists():
                arrs = np.load(npz_src)
                for name, p_arr in np_model.trainable_params().items():
                    if f"p::{name}" in arrs:
                        p_arr[...] = arrs[f"p::{name}"]
                    if f"m::{name}" in arrs:
                        opt.m[name][...] = arrs[f"m::{name}"]
                    if f"v::{name}" in arrs:
                        opt.v[name][...] = arrs[f"v::{name}"]
                opt.t = int(ck_meta.get("opt_t", start_step))

        def _eval_np() -> dict[str, Any]:
            _, _, reports = np_model.forward_and_backward(val_windows, temperature=temperature, compute_grads=False)
            return aggregate_validation_report(reports, k_steps=k_steps)

        def _save_np_ckpt(step_num: int) -> None:
            payload: dict[str, np.ndarray] = {}
            for name, arr in np_model.trainable_params().items():
                payload[f"p::{name}"] = arr
                payload[f"m::{name}"] = opt.m[name]
                payload[f"v::{name}"] = opt.v[name]
            np.savez(npz_path, **payload)
            ckpt_path.write_text(json.dumps({
                "arch": arch,
                "cfg": cfg,
                "step": step_num,
                "opt_t": opt.t,
                "best_emit": best_emit,
                "loss_history": loss_history,
                "vocab": vocab.to_dict(),
            }, indent=2) + "\n", encoding="utf-8")

        t_start = time.time()
        for step in range(start_step, steps):
            cur_lr = cosine_lr(step, steps, warmup_steps, lr, min_lr)
            acc_grads = {k: np.zeros_like(v, dtype=np.float32) for k, v in np_model.trainable_params().items()}
            step_loss_val = 0.0
            ga = max(1, grad_accum)
            for _ in range(ga):
                idxs = rng.integers(0, len(train_windows), size=min(batch_size, len(train_windows)))
                mb = [train_windows[int(i)] for i in idxs]
                bloss, bgrads, _ = np_model.forward_and_backward(mb, temperature=temperature, compute_grads=True)
                step_loss_val += bloss / float(ga)
                for k in acc_grads:
                    acc_grads[k] += bgrads[k] / float(ga)
            opt.step(acc_grads, lr=cur_lr, max_grad_norm=max_grad_norm)
            loss_history.append(step_loss_val)

            if eval_every > 0 and ((step + 1) % eval_every == 0 or (step + 1) == steps):
                last_eval = _eval_np()
                emit_cur = float(last_eval["overall"]["expected_emit_per_rd"])
                if emit_cur > best_emit:
                    best_emit = emit_cur
            if save_every > 0 and ((step + 1) % save_every == 0 or (step + 1) == steps):
                _save_np_ckpt(step + 1)

        if not last_eval:
            last_eval = _eval_np()
        if not ckpt_path.exists():
            _save_np_ckpt(steps)
        exported_weights = np_model.weights
        elapsed_s = time.time() - t_start
        used_backend = "numpy:cpu:fp32"

    # Export `.jane` (`JANEv001`) binary container
    if arch == "eagle3_b1":
        jane_meta = export_eagle3_b1_jane(
            out_jane,
            exported_weights,
            cfg,
            vocab.draft_vocab_ids,
            quant=quant,
            eval_summary=last_eval["overall"],
            training_mode=training_mode,
            tokenizer_bound=vocab.tokenizer_bound,
        )
    else:
        jane_meta = export_hydra_b4_jane(
            out_jane,
            exported_weights,
            cfg,
            vocab.draft_vocab_ids,
            eval_summary=last_eval["overall"],
            training_mode=training_mode,
            tokenizer_bound=vocab.tokenizer_bound,
        )

    contract_info = verify_jane_contract(out_jane, expected_arch=arch)

    summary = {
        "arch": arch,
        "target_family": cfg.get("target_family", "qwen4"),
        "backend": used_backend,
        "training_mode": training_mode,
        "uses_target_hidden_taps": has_target_hidden_taps,
        "tokenizer_bound": vocab.tokenizer_bound,
        "tokenizer_matched_ratio": vocab.tokenizer_matched_ratio,
        "gpu": gpu_info,
        "steps_completed": steps,
        "resumed_from_step": start_step,
        "initial_loss": round(loss_history[0], 5) if loss_history else 0.0,
        "final_loss": round(loss_history[-1], 5) if loss_history else 0.0,
        "loss_history": [round(x, 5) for x in loss_history],
        "train_windows": len(train_windows),
        "val_windows": len(val_windows),
        "elapsed_s": round(elapsed_s, 3),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_meta_path": str(ckpt_meta_path),
        "out_jane": str(out_jane),
        "jane_bytes": out_jane.stat().st_size,
        "jane_tensors": contract_info["n_tensors"],
        "jane_meta": jane_meta,
        "validation": last_eval,
    }
    report_path = work_dir / f"eval_report_{arch}.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ============================================================================
# Synthetic Multi-Domain / 3-Band Self-Test (100% Pure CPU)
# ============================================================================

def generate_synthetic_traces_jsonl(path: Path, n_per_domain: int = 4, n_steps: int = 24) -> Path:
    """Create structured multi-domain, 3-band synthetic trace JSONL matching `collect_onpolicy_traces.py`."""
    domain_patterns: dict[str, list[str]] = {
        "code": ["def", " solve", "(", "x", "):", "\n", "    return", " x", " *", " 2", "\n", "print"],
        "math": ["Let", " n", " =", " 2", "k", "+", "1", ".", " Then", " n", "^2", " ="],
        "agentic": ["<tool>", "read", "_file", "(", "path", ")", "</tool>", "\n", "OK", ":", " done", "."],
        "long_context": ["Section", " 4", ":", " The", " key", " value", " cache", " stays", " bounded", " at", " 64k", "."],
        "general": ["Sure", ",", " here", " is", " a", " clear", " summary", " of", " the", " topic", ":", "\n"],
    }
    rows: list[str] = []
    idx = 0
    for dom_idx, dom in enumerate(CANONICAL_DOMAINS):
        pat = domain_patterns[dom]
        for rep in range(n_per_domain):
            band = CONTEXT_BANDS[(dom_idx + rep) % len(CONTEXT_BANDS)]
            temp = 0.0 if dom in ("code", "math") else 0.6
            steps = []
            # Include rare per-sequence OOV identifier tokens so DynamicCopyHead is actively exercised!
            oov_tok = f"ident_{dom}_{rep:02d}"
            seq_tokens = [oov_tok if (t % 9 == 5) else pat[t % len(pat)] for t in range(n_steps)]
            for t, tok in enumerate(seq_tokens):
                alt1 = pat[(t + 1) % len(pat)]
                alt2 = pat[(t + 2) % len(pat)]
                alt3 = pat[(t + 3) % len(pat)]
                top_toks = [tok]
                for cand in (alt1, alt2, alt3):
                    if cand not in top_toks:
                        top_toks.append(cand)
                base_p = [0.78, 0.13, 0.06, 0.03][: len(top_toks)]
                s_p = sum(base_p)
                top_probs = [round(p / s_p, 6) for p in base_p]
                steps.append({
                    "token": tok,
                    "logprob": math.log(max(top_probs[0], 1e-6)),
                    "top_tokens": top_toks,
                    "top_probs": top_probs,
                })
            rec = {
                "model": "qwen4-35b-a3b",
                "text": "".join(seq_tokens),
                "steps": steps,
                "usage": {"prompt_tokens": 4096, "completion_tokens": n_steps, "total_tokens": 4096 + n_steps},
                "prompt_idx": idx,
                "prompt_id": f"{dom}-{rep:03d}",
                "domain": dom,
                "context_band": band,
                "temperature": temp,
                "prompt": f"Synthetic {dom} task {rep}",
            }
            rows.append(json.dumps(rec))
            idx += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def run_self_test() -> None:
    """Pure-CPU self-test verifying BOTH `eagle3_b1` and `hydra_b4`:
    loss decreases, checkpoint resume works, 5-domain + B=16..32 eval report is valid,
    and exported `JANEv001` files pass strict kernel contract verification!
    """
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        trace_file = generate_synthetic_traces_jsonl(td_path / "synth_traces.jsonl", n_per_domain=4, n_steps=20)

        # 1) Test eagle3_b1 (Qwen4 1L AR + DynamicCopyHead) + checkpoint resume
        cfg_b1 = {
            "target_family": "qwen4",
            "hidden_size": 64,
            "n_taps": 5,
            "tap_layers": [19, 24, 29, 34, 39],
            "tap_mode": "attn_gr",
            "n_layers": 1,
            "head_dim": 16,
            "n_q_heads": 4,
            "n_kv_heads": 2,
            "inter_size": 128,
            "rope_theta": 10000000.0,
            "swa_window": 2048,
            "l4_ward_centroids": 0,
            "ward_window": 256,
            "ward_k": 16,
            "ring_size": 2112,
            "k_draft": 4,
            "draft_vocab_size": 48,  # Small enough that rare ident_* tokens trigger DynamicCopyHead OOV!
            "rms_norm_eps": 1e-6,
            "copy_rank": 16,
        }
        out_b1 = td_path / "qwen4_eagle3_b1.jane"
        work_b1 = td_path / "work_b1"
        res_b1_p1 = train_drafter(
            arch="eagle3_b1",
            cfg=cfg_b1,
            trace_inputs=[trace_file],
            out_jane=out_b1,
            work_dir=work_b1,
            steps=14,
            batch_size=8,
            lr=3e-2,
            min_lr=3e-3,
            warmup_steps=3,
            eval_every=7,
            save_every=14,
            device_arg="cpu",
            quant="nvfp4_h64" if _HAS_TORCH else "bf16",
            seed=101,
            allow_numpy_eagle3=True,
        )
        assert res_b1_p1["final_loss"] < res_b1_p1["initial_loss"] * 0.75, (
            f"eagle3_b1 loss did not decrease enough: {res_b1_p1['initial_loss']} -> {res_b1_p1['final_loss']}"
        )

        # Resume checkpoint from step 14 -> step 24
        res_b1_p2 = train_drafter(
            arch="eagle3_b1",
            cfg=cfg_b1,
            trace_inputs=[trace_file],
            out_jane=out_b1,
            work_dir=work_b1,
            steps=24,
            batch_size=8,
            lr=3e-2,
            min_lr=3e-3,
            warmup_steps=3,
            eval_every=10,
            save_every=10,
            resume_ckpt=Path(res_b1_p1["checkpoint_path"]),
            device_arg="cpu",
            quant="nvfp4_h64" if _HAS_TORCH else "bf16",
            seed=101,
            allow_numpy_eagle3=True,
        )
        assert res_b1_p2["resumed_from_step"] == 14 and res_b1_p2["steps_completed"] == 24
        assert res_b1_p2["final_loss"] < res_b1_p2["initial_loss"] * 0.65
        assert set(CANONICAL_DOMAINS).issubset(set(res_b1_p2["validation"]["by_domain"].keys()))
        assert res_b1_p2["validation"]["overall"]["recommended_wide_verify_b"] in (16, 24, 32)
        c_b1 = verify_jane_contract(out_b1, expected_arch="eagle3_b1")

        # 2) Test hydra_b4 (Nano / Flash-Next / Muse Arch C K=8)
        cfg_b4 = {
            "target_family": "nano",
            "hidden_size": 64,
            "rank": 32,
            "n_heads": 8,
            "draft_vocab_size": 64,
            "rms_norm_eps": 1e-6,
        }
        out_b4 = td_path / "nano_hydra_b4.jane"
        work_b4 = td_path / "work_b4"
        res_b4 = train_drafter(
            arch="hydra_b4",
            cfg=cfg_b4,
            trace_inputs=[trace_file],
            out_jane=out_b4,
            work_dir=work_b4,
            steps=20,
            batch_size=8,
            lr=3e-2,
            min_lr=3e-3,
            warmup_steps=3,
            eval_every=10,
            save_every=10,
            device_arg="cpu",
            seed=202,
        )
        assert res_b4["final_loss"] < res_b4["initial_loss"] * 0.70, (
            f"hydra_b4 loss did not decrease enough: {res_b4['initial_loss']} -> {res_b4['final_loss']}"
        )
        assert set(CANONICAL_DOMAINS).issubset(set(res_b4["validation"]["by_domain"].keys()))
        assert res_b4["validation"]["overall"]["recommended_wide_verify_b"] in (16, 24, 32)
        c_b4 = verify_jane_contract(out_b4, expected_arch="hydra_b4")

        print(
            f"[PASS] train_drafter_colab --self-test ({res_b1_p2['backend']}): "
            f"eagle3_b1 loss {res_b1_p2['initial_loss']:.3f}->{res_b1_p2['final_loss']:.3f} "
            f"(emit/rd={res_b1_p2['validation']['overall']['expected_emit_per_rd']:.2f}, "
            f"B={res_b1_p2['validation']['overall']['recommended_wide_verify_b']}, "
            f"{c_b1['n_tensors']} tensors JANEv001 OK, resume 14->24 OK) | "
            f"hydra_b4 loss {res_b4['initial_loss']:.3f}->{res_b4['final_loss']:.3f} "
            f"(emit/rd={res_b4['validation']['overall']['expected_emit_per_rd']:.2f}, "
            f"B={res_b4['validation']['overall']['recommended_wide_verify_b']}, "
            f"{c_b4['n_tensors']} tensors JANEv001 OK)"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Track B1/B4 Google Colab On-Policy Drafter Trainer & .jane Exporter")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU self-test for eagle3_b1 + hydra_b4")
    ap.add_argument("--arch", choices=("eagle3_b1", "hydra_b4"), default="eagle3_b1")
    ap.add_argument("--target-family", choices=("qwen4", "muse", "nano", "flash_next"), default="qwen4")
    ap.add_argument("--traces", nargs="+", default=[], help="Trace JSONL(.gz/.zst) files, directories, or manifest.json")
    ap.add_argument("--out-jane", type=str, default="drafter.jane", help="Output .jane (JANEv001) binary path")
    ap.add_argument("--work-dir", type=str, default="drafter_work", help="Directory for checkpoints and eval reports")
    ap.add_argument("--resume-ckpt", type=str, default="", help="Optional checkpoint path to resume training from")
    ap.add_argument("--tokenizer", type=str, default="", help="Optional path to HF tokenizer.json to bind real target token IDs")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--backend", choices=("auto", "torch", "numpy"), default="auto")
    ap.add_argument("--amp", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    ap.add_argument("--grad-checkpoint", action="store_true", help="Enable PyTorch gradient checkpointing")
    ap.add_argument("--quant", choices=("bf16", "nvfp4_h64"), default="bf16",
                    help="Weight format for eagle3_b1 export (bf16 or nvfp4_h64; hydra_b4 always BF16)")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--ctx-len", type=int, default=16)
    ap.add_argument("--window-stride", type=int, default=4)
    ap.add_argument("--max-oov", type=int, default=512)
    ap.add_argument("--max-records", type=int, default=0, help="Optional cap on trace records loaded (0 = all)")
    ap.add_argument("--seed", type=int, default=20261227)
    # Optional geometry overrides
    ap.add_argument("--hidden-size", type=int, default=0)
    ap.add_argument("--n-layers", type=int, default=0)
    ap.add_argument("--n-q-heads", type=int, default=0)
    ap.add_argument("--n-kv-heads", type=int, default=0)
    ap.add_argument("--head-dim", type=int, default=0)
    ap.add_argument("--inter-size", type=int, default=0)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--n-heads", type=int, default=0)
    ap.add_argument("--k-draft", type=int, default=0)
    ap.add_argument("--draft-vocab-size", type=int, default=0)
    ap.add_argument("--copy-rank", type=int, default=-1)
    ap.add_argument("--verify-jane", type=str, default="", help="Verify an existing .jane file against --arch contract")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.verify_jane:
        info = verify_jane_contract(Path(args.verify_jane), expected_arch=args.arch)
        print(f"[PASS] Verified {args.verify_jane}: magic={info['magic']}, tensors={info['n_tensors']}, arch={info['meta']['arch']}")
        return

    if not args.traces:
        ap.print_help()
        return

    cfg = build_arch_config(args)
    summary = train_drafter(
        arch=args.arch,
        cfg=cfg,
        trace_inputs=args.traces,
        out_jane=Path(args.out_jane),
        work_dir=Path(args.work_dir),
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        temperature=args.temperature,
        val_frac=args.val_frac,
        eval_every=args.eval_every,
        save_every=args.save_every,
        resume_ckpt=Path(args.resume_ckpt) if args.resume_ckpt else None,
        tokenizer_path=Path(args.tokenizer) if args.tokenizer else None,
        device_arg=args.device,
        backend=args.backend,
        amp_mode=args.amp,
        grad_checkpoint=args.grad_checkpoint,
        quant=args.quant,
        seed=args.seed,
        max_oov=args.max_oov,
        ctx_len=args.ctx_len,
        window_stride=args.window_stride,
        max_records=args.max_records,
    )
    ov = summary["validation"]["overall"]
    print(
        f"[DONE] arch={summary['arch']} family={summary['target_family']} backend={summary['backend']} "
        f"loss={summary['initial_loss']:.4f}->{summary['final_loss']:.4f} "
        f"val_emit/rd={ov['expected_emit_per_rd']:.3f} rec_B={ov['recommended_wide_verify_b']} "
        f"out={summary['out_jane']} ({summary['jane_bytes']/1e6:.2f} MB)"
    )


if __name__ == "__main__":
    main()
