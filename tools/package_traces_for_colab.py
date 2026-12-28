#!/usr/bin/env python3
"""
Track B1/B4 Trace Shard Packager & Manifest Verifier for Google Colab GPU Training.

Validates JSONL trace shards emitted by `tools/collect_onpolicy_traces.py` across all
3 context bands (`2k_8k`, `16k_32k`, `64k_128k`) for:
  1. 100% valid `top_logprobs` distributions (non-empty `top_tokens`/`top_probs`, finite
     values, normalized probabilities, no silent text-only records).
  2. Zero PII, private local paths, private/CGNAT IPs, or secret credentials.
  3. Exact token counts (prompt + completion steps), 5-domain stratification, context-band
     coverage, and temperature stratification.
  4. Upload-ready `.jsonl.gz` (or `.jsonl.zst`) shards + SHA-256 `manifest.json` ready
     for Google Drive or private Hugging Face Hub datasets.

Usage:
  python tools/package_traces_for_colab.py --self-test
  python tools/package_traces_for_colab.py --inputs traces/*.jsonl --out-dir colab_traces_pkg --require-all-bands
  python tools/package_traces_for_colab.py --verify-manifest colab_traces_pkg/manifest.json
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Sequence

try:
    from compression import zstd as _stdlib_zstd  # Python 3.14+
except ImportError:
    _stdlib_zstd = None

try:
    import zstandard as _zstandard  # Optional on Python <= 3.13 / Colab
except ImportError:
    _zstandard = None


REQUIRED_CONTEXT_BANDS = ("2k_8k", "16k_32k", "64k_128k")
CANONICAL_DOMAINS = ("code", "math", "agentic", "long_context", "general")

_BAND_ALIASES: dict[str, str] = {
    "2k_8k": "2k_8k",
    "2k-8k": "2k_8k",
    "2k": "2k_8k",
    "4k": "2k_8k",
    "8k": "2k_8k",
    "short": "2k_8k",
    "16k_32k": "16k_32k",
    "16k-32k": "16k_32k",
    "16k": "16k_32k",
    "32k": "16k_32k",
    "medium": "16k_32k",
    "64k_128k": "64k_128k",
    "64k-128k": "64k_128k",
    "64k": "64k_128k",
    "128k": "64k_128k",
    "long": "64k_128k",
}

_DOMAIN_ALIASES: dict[str, str] = {
    "code": "code",
    "coding": "code",
    "programming": "code",
    "math": "math",
    "reasoning": "math",
    "agent": "agentic",
    "agentic": "agentic",
    "tool": "agentic",
    "tool_use": "agentic",
    "long": "long_context",
    "long_context": "long_context",
    "long-context": "long_context",
    "rag": "long_context",
    "general": "general",
    "chat": "general",
    "instruction": "general",
}

# Built dynamically without embedding literal sensitive tokens in source.
_PII_AND_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("secret-github-token", re.compile(r"\b(?:gh" + r"p_[A-Za-z0-9]{20,}|github_" + r"pat_[A-Za-z0-9_]{20,})\b")),
    ("secret-hf-token", re.compile(r"\bh" + r"f_[A-Za-z0-9]{20,}\b")),
    ("secret-aws-key", re.compile(r"\bAK" + r"IA[0-9A-Z]{16}\b")),
    ("secret-openai-key", re.compile(r"\bs" + r"k-(?:proj-)?[A-Za-z0-9_-]{24,}\b")),
    ("secret-private-key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRI" + r"VATE KEY-----")),
    ("private-win-user-path", re.compile(r"(?:[A-Za-z]:[\\/]|\\\\)Users[\\/][A-Za-z0-9._-]+", re.I)),
    ("private-unix-home-path", re.compile(r"(?:^|[\s'\"(\[=:,`])(?:(?:/home|/Users)/[A-Za-z0-9._-]+/|/root/)")),
    ("private-wsl-unc-path", re.compile(r"\\\\wsl(?:\.localhost)?\\", re.I)),
    ("private-cgnat-ip", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    ("private-rfc1918-ip", re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b")),
    ("pii-email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
)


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


class _HashingFileWriter:
    """Binary sink that streams compressed bytes to disk while computing SHA-256 and byte count."""

    def __init__(self, fh: BinaryIO) -> None:
        self._fh = fh
        self._hasher = hashlib.sha256()
        self.bytes_written = 0

    def write(self, data: bytes | bytearray | memoryview) -> int:
        mv = memoryview(data)
        self._hasher.update(mv)
        n = self._fh.write(mv)
        self.bytes_written += len(mv)
        return n if isinstance(n, int) else len(mv)

    def flush(self) -> None:
        self._fh.flush()

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()


class _StreamingShardWriter:
    """Streams JSONL records directly into a gzip or zstd shard on disk with O(1) RAM."""

    def __init__(self, shard_path: Path, codec: str, level: int) -> None:
        self.shard_path = shard_path
        self.codec = codec
        self._raw_fh: BinaryIO = shard_path.open("wb")
        self._hashing_fh = _HashingFileWriter(self._raw_fh)
        self._comp_fh: Any = None
        self.raw_bytes = 0
        self.records = 0
        self.completion_tokens = 0
        self.context_bands: Counter[str] = Counter()
        self.domains: Counter[str] = Counter()
        self._closed = False
        try:
            if codec == "gzip":
                self._comp_fh = gzip.GzipFile(
                    filename="",
                    mode="wb",
                    fileobj=self._hashing_fh,  # type: ignore[arg-type]
                    compresslevel=max(1, min(9, level)),
                    mtime=0,
                )
            elif codec == "zstd":
                if _stdlib_zstd is not None:
                    self._comp_fh = _stdlib_zstd.ZstdFile(
                        self._hashing_fh, mode="wb", level=level  # type: ignore[arg-type]
                    )
                elif _zstandard is not None:
                    cctx = _zstandard.ZstdCompressor(level=level)
                    self._comp_fh = cctx.stream_writer(self._hashing_fh, closefd=False)
                else:
                    raise RuntimeError(
                        "zstd codec requested, but neither stdlib compression.zstd nor zstandard is installed"
                    )
            else:
                raise ValueError(f"Unsupported codec: {codec!r} (expected 'gzip' or 'zstd')")
        except Exception:
            self._raw_fh.close()
            raise

    def write_record(self, encoded: bytes, completion_tokens: int, band: str, domain: str) -> None:
        self._comp_fh.write(encoded)
        self.raw_bytes += len(encoded)
        self.records += 1
        self.completion_tokens += completion_tokens
        self.context_bands[band] += 1
        self.domains[domain] += 1

    def close(self) -> dict[str, Any]:
        if not self._closed:
            self._closed = True
            try:
                if self._comp_fh is not None:
                    self._comp_fh.close()
            finally:
                self._raw_fh.close()
        comp_bytes = self._hashing_fh.bytes_written
        return {
            "filename": self.shard_path.name,
            "codec": self.codec,
            "records": self.records,
            "completion_tokens": self.completion_tokens,
            "raw_bytes": self.raw_bytes,
            "compressed_bytes": comp_bytes,
            "compression_ratio": round(self.raw_bytes / max(1, comp_bytes), 3),
            "sha256": self._hashing_fh.hexdigest(),
            "context_bands": dict(sorted(self.context_bands.items())),
            "domains": dict(sorted(self.domains.items())),
        }

    def abort(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                if self._comp_fh is not None:
                    self._comp_fh.close()
            except Exception:
                pass
            try:
                self._raw_fh.close()
            except Exception:
                pass
        try:
            self.shard_path.unlink(missing_ok=True)
        except OSError:
            pass


def has_zstd_support() -> bool:
    return _stdlib_zstd is not None or _zstandard is not None


def open_text_read(
    path: Path,
    max_decompressed_bytes: int = MAX_DECOMPRESSED_BYTES_PER_SHARD,
) -> io.TextIOBase:
    """Open plain `.jsonl`, `.jsonl.gz`, or `.jsonl.zst` for UTF-8 line iteration with hard byte cap."""
    name = path.name.lower()
    if name.endswith(".gz"):
        raw_stream: Any = gzip.open(path, "rb")
    elif name.endswith(".zst") or name.endswith(".zstd"):
        if _stdlib_zstd is not None:
            raw_stream = _stdlib_zstd.open(path, "rb")
        elif _zstandard is not None:
            fh = path.open("rb")
            dctx = _zstandard.ZstdDecompressor()
            raw_stream = dctx.stream_reader(fh, closefd=True)
        else:
            raise RuntimeError(f"Cannot read zstd archive {path}: install `zstandard` or use Python 3.14+")
    else:
        raw_stream = path.open("rb")
    bounded = _BoundedBinaryStream(raw_stream, max_bytes=max_decompressed_bytes, source_name=str(path))
    return io.TextIOWrapper(io.BufferedReader(bounded), encoding="utf-8")


def compress_bytes(raw: bytes, codec: str, level: int = 6) -> bytes:
    if codec == "gzip":
        return gzip.compress(raw, compresslevel=max(1, min(9, level)), mtime=0)
    if codec == "zstd":
        if _stdlib_zstd is not None:
            return _stdlib_zstd.compress(raw, level=level)
        if _zstandard is not None:
            cctx = _zstandard.ZstdCompressor(level=level)
            return cctx.compress(raw)
        raise RuntimeError("zstd codec requested, but neither stdlib compression.zstd nor zstandard is installed")
    raise ValueError(f"Unsupported codec: {codec!r} (expected 'gzip' or 'zstd')")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def normalize_context_band(raw_band: Any, prompt_tokens: int = 0) -> str:
    if raw_band is not None:
        key = str(raw_band).strip().lower()
        if key in _BAND_ALIASES:
            return _BAND_ALIASES[key]
    if prompt_tokens > 0:
        if prompt_tokens <= 12288:
            return "2k_8k"
        if prompt_tokens <= 49152:
            return "16k_32k"
        return "64k_128k"
    return "unknown"


def normalize_domain(raw_domain: Any) -> str:
    if raw_domain is None or str(raw_domain).strip() == "":
        return "general"
    key = str(raw_domain).strip().lower()
    return _DOMAIN_ALIASES.get(key, key)


def temp_bucket(raw_temp: Any) -> str:
    if raw_temp is None:
        return "unknown"
    try:
        t = float(raw_temp)
    except (TypeError, ValueError):
        return "unknown"
    if not math.isfinite(t):
        return "unknown"
    return f"{round(t, 2):.2f}"


def scan_text_for_pii(text: str) -> list[tuple[str, str]]:
    """Return list of `(rule_label, matched_snippet)` for any PII/secret/private path found."""
    if not text:
        return []
    hits: list[tuple[str, str]] = []
    for label, pat in _PII_AND_SECRET_RULES:
        m = pat.search(text)
        if m:
            hits.append((label, m.group(0)[:64]))
    return hits


def _iter_string_values(obj: Any, prefix: str = "") -> Iterator[tuple[str, str]]:
    """Yield `(field_path, text)` for EVERY string value nested anywhere inside `obj`."""
    stack: list[tuple[str, Any]] = [(prefix, obj)]
    while stack:
        cur_path, cur = stack.pop()
        if isinstance(cur, str):
            if cur:
                yield (cur_path or "<root>", cur)
        elif isinstance(cur, dict):
            for k, v in reversed(list(cur.items())):
                k_str = str(k)
                next_path = f"{cur_path}.{k_str}" if cur_path else k_str
                stack.append((next_path, v))
                if isinstance(k, str) and k:
                    stack.append((f"{next_path}<key>", k))
        elif isinstance(cur, list):
            for idx in range(len(cur) - 1, -1, -1):
                next_path = f"{cur_path}[{idx}]" if cur_path else f"[{idx}]"
                stack.append((next_path, cur[idx]))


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


def validate_trace_record(
    rec: Any,
    source_desc: str,
    prob_sum_tol: float = 0.05,
    min_top_k: int = 1,
) -> tuple[dict[str, Any], list[str]]:
    """Validate a single on-policy trace record and return `(stats_dict, errors)`."""
    errors: list[str] = []
    if not isinstance(rec, dict):
        return {}, [f"{source_desc}: JSON line is not an object"]

    # 1) Recursive PII / private path / secret check across EVERY string value in `rec`
    #    (including `steps[*].token`, `steps[*].top_tokens[*]`, and all nested dicts/lists).
    for field_name, val in _iter_string_values(rec):
        for rule_label, snippet in scan_text_for_pii(val):
            errors.append(f"{source_desc}: PII/secret [{rule_label}] in '{field_name}' (matched {snippet!r})")
            if len(errors) >= 16:
                break
        if len(errors) >= 16:
            break

    # 2) Validate steps & top_logprobs
    steps = rec.get("steps")
    if not isinstance(steps, list) or len(steps) == 0:
        errors.append(f"{source_desc}: missing or empty 'steps' list (100% valid top_logprobs required)")
        return {}, errors

    # Also scan concatenated step tokens so PII/secrets split across subword tokens are caught.
    if len(errors) < 16:
        joined_step_toks = "".join(
            s["token"] for s in steps if isinstance(s, dict) and isinstance(s.get("token"), str)
        )
        if joined_step_toks and joined_step_toks != rec.get("text"):
            for rule_label, snippet in scan_text_for_pii(joined_step_toks):
                errors.append(f"{source_desc}: PII/secret [{rule_label}] in 'steps.joined_tokens' (matched {snippet!r})")
                if len(errors) >= 16:
                    break

    top_k_sum = 0
    for s_idx, step in enumerate(steps):
        if not isinstance(step, dict):
            errors.append(f"{source_desc}: step[{s_idx}] is not a dict")
            break
        tok = step.get("token")
        if not isinstance(tok, str):
            errors.append(f"{source_desc}: step[{s_idx}] missing string 'token'")
            break
        lp = step.get("logprob")
        if not isinstance(lp, (int, float)) or isinstance(lp, bool) or not math.isfinite(float(lp)):
            errors.append(f"{source_desc}: step[{s_idx}] invalid non-finite 'logprob'")
            break
        top_tokens = step.get("top_tokens")
        top_probs = step.get("top_probs")
        if not isinstance(top_tokens, list) or not isinstance(top_probs, list):
            errors.append(f"{source_desc}: step[{s_idx}] missing 'top_tokens'/'top_probs' lists")
            break
        if len(top_tokens) < min_top_k or len(top_tokens) != len(top_probs):
            errors.append(
                f"{source_desc}: step[{s_idx}] invalid top_k lengths "
                f"(top_tokens={len(top_tokens)}, top_probs={len(top_probs)}, min_top_k={min_top_k})"
            )
            break
        p_sum = 0.0
        bad_prob = False
        for p in top_probs:
            if not isinstance(p, (int, float)) or isinstance(p, bool) or not math.isfinite(float(p)) or float(p) < -1e-6 or float(p) > 1.0 + 1e-6:
                bad_prob = True
                break
            p_sum += float(p)
        if bad_prob:
            errors.append(f"{source_desc}: step[{s_idx}] contains out-of-range or non-finite top_probs")
            break
        if abs(p_sum - 1.0) > prob_sum_tol:
            errors.append(f"{source_desc}: step[{s_idx}] top_probs sum={p_sum:.4f} deviates from 1.0 by > {prob_sum_tol}")
            break
        top_k_sum += len(top_tokens)

    # 3) Safely parse `usage` fields (append validation error instead of raising ValueError/TypeError)
    prompt_tokens = 0
    raw_usage = rec.get("usage")
    if raw_usage is not None:
        if not isinstance(raw_usage, dict):
            errors.append(f"{source_desc}: malformed 'usage' (expected dict, got {type(raw_usage).__name__})")
        else:
            for u_field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                raw_u = raw_usage.get(u_field)
                if raw_u is None:
                    continue
                if isinstance(raw_u, bool):
                    errors.append(f"{source_desc}: malformed 'usage.{u_field}' (bool not allowed)")
                    continue
                try:
                    if isinstance(raw_u, float) and not math.isfinite(raw_u):
                        raise ValueError("non-finite float")
                    val_int = int(raw_u)
                    if val_int < 0:
                        errors.append(f"{source_desc}: malformed 'usage.{u_field}' ({val_int} < 0)")
                        continue
                    if u_field == "prompt_tokens":
                        prompt_tokens = val_int
                except (ValueError, TypeError) as exc:
                    errors.append(f"{source_desc}: malformed 'usage.{u_field}' ({exc})")

    completion_tokens = len(steps)
    band = normalize_context_band(rec.get("context_band"), prompt_tokens=prompt_tokens)
    domain = normalize_domain(rec.get("domain"))
    tb = temp_bucket(rec.get("temperature"))

    stats = {
        "model": str(rec.get("model", "unknown")),
        "domain": domain,
        "context_band": band,
        "temp_bucket": tb,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "top_k_sum": top_k_sum,
    }
    return stats, errors


def iter_input_paths(inputs: Sequence[str | Path]) -> list[Path]:
    paths: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            for ext in ("*.jsonl", "*.jsonl.gz", "*.jsonl.zst"):
                paths.extend(sorted(p.glob(ext)))
        elif p.exists():
            paths.append(p)
        else:
            # Support glob patterns on Windows/Linux
            parent = p.parent if str(p.parent) not in ("", ".") else Path(".")
            matched = sorted(parent.glob(p.name))
            if not matched:
                raise FileNotFoundError(f"Input path/pattern matched no files: {raw}")
            paths.extend(matched)
    # Deduplicate preserving order
    seen: set[Path] = set()
    uniq: list[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            uniq.append(p)
    return uniq


def package_traces(
    input_paths: Sequence[str | Path],
    out_dir: Path,
    codec: str = "gzip",
    compression_level: int = 6,
    max_shard_mb: float = 128.0,
    require_all_bands: bool = False,
    min_top_k: int = 1,
    prob_sum_tol: float = 0.05,
    dataset_name: str = "phylotic_onpolicy_traces",
    skip_pii_flagged: bool = False,
) -> dict[str, Any]:
    """Validate, stratify, compress, and write upload-ready shards + SHA-256 `manifest.json`."""
    if codec not in ("gzip", "zstd"):
        raise ValueError(f"Unsupported codec {codec!r}; expected 'gzip' or 'zstd'")
    if codec == "zstd" and not has_zstd_support():
        raise RuntimeError("codec='zstd' requires Python 3.14+ stdlib compression.zstd or `pip install zstandard`")
    if max_shard_mb <= 0.0:
        raise ValueError(f"max_shard_mb must be positive, got {max_shard_mb}")

    resolved_inputs = iter_input_paths(input_paths)
    if not resolved_inputs:
        raise ValueError("No input trace files provided")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ext = ".jsonl.gz" if codec == "gzip" else ".jsonl.zst"
    max_raw_bytes = int(max_shard_mb * 1024 * 1024)

    total_records = 0
    skipped_pii_records = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_top_k_sum = 0
    models_counter: Counter[str] = Counter()
    band_records: Counter[str] = Counter()
    band_tokens: Counter[str] = Counter()
    domain_records: Counter[str] = Counter()
    domain_tokens: Counter[str] = Counter()
    temp_records: Counter[str] = Counter()
    temp_tokens: Counter[str] = Counter()

    shards_meta: list[dict[str, Any]] = []
    written_shard_paths: list[Path] = []
    active_writer: _StreamingShardWriter | None = None
    all_errors: list[str] = []

    def _open_next_shard() -> _StreamingShardWriter:
        shard_idx = len(shards_meta)
        shard_name = f"shard_{shard_idx:04d}{ext}"
        shard_path = out_dir / shard_name
        written_shard_paths.append(shard_path)
        return _StreamingShardWriter(shard_path, codec=codec, level=compression_level)

    def _flush_shard() -> None:
        nonlocal active_writer
        if active_writer is None:
            return
        if active_writer.records > 0:
            shards_meta.append(active_writer.close())
        else:
            active_writer.abort()
        active_writer = None

    def _cleanup_partial() -> None:
        nonlocal active_writer
        if active_writer is not None:
            active_writer.abort()
            active_writer = None
        for sp in written_shard_paths:
            try:
                sp.unlink(missing_ok=True)
            except OSError:
                pass

    try:
        for src_path in resolved_inputs:
            with open_text_read(src_path) as fh:
                for line_no, raw_line in enumerate(fh, 1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    src_desc = f"{src_path.name}:{line_no}"
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError as exc:
                        all_errors.append(f"{src_desc}: corrupt JSON ({exc})")
                        if len(all_errors) >= 32:
                            break
                        continue

                    stats, errs = validate_trace_record(
                        rec, src_desc, prob_sum_tol=prob_sum_tol, min_top_k=min_top_k
                    )
                    if errs:
                        if skip_pii_flagged and all("PII/secret" in e for e in errs):
                            skipped_pii_records += 1
                            continue
                        all_errors.extend(errs)
                        if len(all_errors) >= 32:
                            break
                        continue

                    # Normalize band & domain on emitted record for downstream Colab trainer
                    rec["context_band"] = stats["context_band"]
                    rec["domain"] = stats["domain"]
                    encoded = (json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")

                    if active_writer is not None and active_writer.records > 0 and (active_writer.raw_bytes + len(encoded) > max_raw_bytes):
                        _flush_shard()
                    if active_writer is None:
                        active_writer = _open_next_shard()

                    active_writer.write_record(
                        encoded,
                        completion_tokens=stats["completion_tokens"],
                        band=stats["context_band"],
                        domain=stats["domain"],
                    )

                    total_records += 1
                    total_prompt_tokens += stats["prompt_tokens"]
                    total_completion_tokens += stats["completion_tokens"]
                    total_top_k_sum += stats["top_k_sum"]
                    models_counter[stats["model"]] += 1
                    band_records[stats["context_band"]] += 1
                    band_tokens[stats["context_band"]] += stats["completion_tokens"]
                    domain_records[stats["domain"]] += 1
                    domain_tokens[stats["domain"]] += stats["completion_tokens"]
                    temp_records[stats["temp_bucket"]] += 1
                    temp_tokens[stats["temp_bucket"]] += stats["completion_tokens"]
            if len(all_errors) >= 32:
                break

        if all_errors:
            preview = "\n  - ".join(all_errors[:16])
            raise ValueError(f"Trace validation FAILED ({len(all_errors)} errors):\n  - {preview}")

        if total_records == 0:
            raise ValueError("No valid trace records found across inputs")

        missing_bands = [b for b in REQUIRED_CONTEXT_BANDS if band_records.get(b, 0) == 0]
        if require_all_bands and missing_bands:
            raise ValueError(
                f"Missing required context bands: {missing_bands} "
                f"(present: {dict(sorted(band_records.items()))})"
            )

        _flush_shard()
    except Exception:
        _cleanup_partial()
        raise

    total_raw = sum(s["raw_bytes"] for s in shards_meta)
    total_comp = sum(s["compressed_bytes"] for s in shards_meta)
    manifest = {
        "schema_version": 1,
        "dataset_name": dataset_name,
        "created_unix": int(time.time()),
        "codec": codec,
        "validation": {
            "top_logprobs_valid_pct": 100.0,
            "pii_violations": 0,
            "skipped_pii_records": skipped_pii_records,
            "required_bands": list(REQUIRED_CONTEXT_BANDS),
            "present_bands": sorted(band_records.keys()),
            "all_required_bands_present": len(missing_bands) == 0,
            "missing_bands": missing_bands,
            "avg_top_k": round(total_top_k_sum / max(1, total_completion_tokens), 3),
        },
        "totals": {
            "shards": len(shards_meta),
            "records": total_records,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
            "raw_bytes": total_raw,
            "compressed_bytes": total_comp,
            "compression_ratio": round(total_raw / max(1, total_comp), 3),
        },
        "stratification": {
            "models": dict(sorted(models_counter.items())),
            "context_bands": {
                b: {
                    "records": band_records[b],
                    "completion_tokens": band_tokens[b],
                    "token_share": round(band_tokens[b] / max(1, total_completion_tokens), 4),
                }
                for b in sorted(band_records.keys())
            },
            "domains": {
                d: {
                    "records": domain_records[d],
                    "completion_tokens": domain_tokens[d],
                    "token_share": round(domain_tokens[d] / max(1, total_completion_tokens), 4),
                }
                for d in sorted(domain_records.keys())
            },
            "temperatures": {
                t: {
                    "records": temp_records[t],
                    "completion_tokens": temp_tokens[t],
                    "token_share": round(temp_tokens[t] / max(1, total_completion_tokens), 4),
                }
                for t in sorted(temp_records.keys())
            },
        },
        "shards": shards_meta,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_manifest(manifest_path: Path, deep_check: bool = False) -> dict[str, Any]:
    """Verify every shard listed in `manifest.json` exists, matches byte size & SHA-256,
    and optionally re-validates all compressed trace records."""
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError(f"Manifest {manifest_path} contains no shards")

    checked_records = 0
    checked_tokens = 0
    for s in shards:
        fn = s.get("filename") if isinstance(s, dict) else None
        sp = _resolve_manifest_shard_path(manifest_path, fn)
        if not sp.exists():
            raise FileNotFoundError(f"Missing shard referenced by manifest: {sp}")
        actual_size = sp.stat().st_size
        if actual_size != int(s["compressed_bytes"]):
            raise ValueError(f"Shard {fn} size mismatch: expected {s['compressed_bytes']}, got {actual_size}")
        actual_sha = sha256_file(sp)
        if actual_sha != s["sha256"]:
            raise ValueError(f"Shard {fn} SHA-256 mismatch: expected {s['sha256']}, got {actual_sha}")
        if deep_check:
            shard_rec = 0
            shard_tok = 0
            with open_text_read(sp) as fh:
                for line_no, raw_line in enumerate(fh, 1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    stats, errs = validate_trace_record(rec, f"{fn}:{line_no}")
                    if errs:
                        raise ValueError(f"Deep verify failed on {fn}:{line_no}: {errs[0]}")
                    shard_rec += 1
                    shard_tok += stats["completion_tokens"]
            if shard_rec != int(s["records"]) or shard_tok != int(s["completion_tokens"]):
                raise ValueError(
                    f"Shard {fn} count mismatch: expected ({s['records']} recs, {s['completion_tokens']} toks), "
                    f"got ({shard_rec}, {shard_tok})"
                )
            checked_records += shard_rec
            checked_tokens += shard_tok
        else:
            checked_records += int(s["records"])
            checked_tokens += int(s["completion_tokens"])

    exp_tot = manifest["totals"]
    if checked_records != int(exp_tot["records"]) or checked_tokens != int(exp_tot["completion_tokens"]):
        raise ValueError("Manifest total counts inconsistent with shard entries")
    return manifest


def _make_synthetic_trace(
    prompt_id: str,
    domain: str,
    band: str,
    temp: float,
    n_steps: int = 12,
    model: str = "qwen4-35b-a3b",
) -> dict[str, Any]:
    vocab = ["def", " return", " x", " +", " 1", "\n", "for", " i", " in", " range", "(", ")"]
    steps = []
    for i in range(n_steps):
        t0 = vocab[i % len(vocab)]
        t1 = vocab[(i + 1) % len(vocab)]
        t2 = vocab[(i + 2) % len(vocab)]
        steps.append({
            "token": t0,
            "logprob": -0.22,
            "top_tokens": [t0, t1, t2],
            "top_probs": [0.80, 0.14, 0.06],
        })
    prompt_toks = {"2k_8k": 4096, "16k_32k": 24576, "64k_128k": 81920}.get(band, 4096)
    return {
        "model": model,
        "text": "".join(s["token"] for s in steps),
        "steps": steps,
        "usage": {
            "prompt_tokens": prompt_toks,
            "completion_tokens": n_steps,
            "total_tokens": prompt_toks + n_steps,
        },
        "prompt_idx": abs(hash(prompt_id)) % 10000,
        "prompt_id": prompt_id,
        "domain": domain,
        "context_band": band,
        "temperature": temp,
        "prompt": f"Synthetic benchmark task {prompt_id} in domain {domain}.",
    }


def run_self_test() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        raw_path = td_path / "pilot_traces.jsonl"
        rows = []
        idx = 0
        for band in REQUIRED_CONTEXT_BANDS:
            for dom in CANONICAL_DOMAINS:
                temp = 0.0 if dom in ("code", "math") else 0.6
                rows.append(_make_synthetic_trace(f"p-{idx:03d}", dom, band, temp, n_steps=10))
                idx += 1
        raw_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        # 1) Package with gzip + --require-all-bands + deep SHA-256 verification
        out_gz = td_path / "pkg_gz"
        m_gz = package_traces(
            [raw_path],
            out_gz,
            codec="gzip",
            max_shard_mb=0.01,  # Force multi-shard split
            require_all_bands=True,
        )
        assert m_gz["totals"]["records"] == len(rows)
        assert m_gz["totals"]["completion_tokens"] == len(rows) * 10
        assert m_gz["totals"]["shards"] >= 2
        assert m_gz["validation"]["all_required_bands_present"] is True
        assert m_gz["validation"]["pii_violations"] == 0
        assert set(m_gz["stratification"]["context_bands"].keys()) == set(REQUIRED_CONTEXT_BANDS)
        assert set(m_gz["stratification"]["domains"].keys()) == set(CANONICAL_DOMAINS)
        verify_manifest(out_gz / "manifest.json", deep_check=True)

        # 2) Optional zstd roundtrip if available
        if has_zstd_support():
            out_zst = td_path / "pkg_zst"
            m_zst = package_traces([raw_path], out_zst, codec="zstd", require_all_bands=True)
            assert m_zst["codec"] == "zstd"
            verify_manifest(out_zst / "manifest.json", deep_check=True)

        # 3) Fail-closed: tampered shard must fail verify_manifest
        first_shard = out_gz / m_gz["shards"][0]["filename"]
        first_shard.write_bytes(first_shard.read_bytes() + b"\x00")
        try:
            verify_manifest(out_gz / "manifest.json", deep_check=False)
            raise AssertionError("Expected verify_manifest to reject tampered shard")
        except ValueError:
            pass

        # 4) Fail-closed: missing top_probs must be rejected
        bad_lp = td_path / "bad_lp.jsonl"
        bad_rec = _make_synthetic_trace("bad-001", "code", "2k_8k", 0.0, n_steps=4)
        bad_rec["steps"][1]["top_probs"] = []
        bad_lp.write_text(json.dumps(bad_rec) + "\n", encoding="utf-8")
        try:
            package_traces([bad_lp], td_path / "out_bad_lp", codec="gzip")
            raise AssertionError("Expected package_traces to reject missing top_probs")
        except ValueError:
            pass

        # 5) Fail-closed: PII / local path / secret injection must be rejected
        bad_pii = td_path / "bad_pii.jsonl"
        pii_rec = _make_synthetic_trace("pii-001", "code", "2k_8k", 0.0, n_steps=4)
        # Construct test path & token dynamically so zero literal secrets exist in source
        pii_rec["prompt"] = "Read file C:\\" + "Users\\alice\\secret.txt with token " + "gh" + "p_" + "Z" * 24
        bad_pii.write_text(json.dumps(pii_rec) + "\n", encoding="utf-8")
        try:
            package_traces([bad_pii], td_path / "out_bad_pii", codec="gzip")
            raise AssertionError("Expected package_traces to reject PII/secret record")
        except ValueError as exc:
            assert "PII/secret" in str(exc)

        # 6) Fail-closed: missing required band with require_all_bands=True
        one_band = td_path / "one_band.jsonl"
        one_band.write_text(json.dumps(_make_synthetic_trace("b-001", "code", "2k_8k", 0.0)) + "\n", encoding="utf-8")
        try:
            package_traces([one_band], td_path / "out_one_band", codec="gzip", require_all_bands=True)
            raise AssertionError("Expected require_all_bands=True to reject missing bands")
        except ValueError as exc:
            assert "Missing required context bands" in str(exc)

    print(
        f"[PASS] package_traces_for_colab --self-test: 3-band ({','.join(REQUIRED_CONTEXT_BANDS)}) "
        f"5-domain stratification, gzip{'+zstd' if has_zstd_support() else ''} sharding, SHA-256 manifest verify, "
        f"and fail-closed top_logprobs/PII/band guards OK"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Track B1/B4 Trace Shard Packager & Manifest Verifier for Google Colab")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU self-test")
    ap.add_argument("--inputs", nargs="+", default=[], help="Input trace JSONL(.gz/.zst) files, globs, or directories")
    ap.add_argument("--out-dir", type=str, default="", help="Output directory for compressed shards + manifest.json")
    ap.add_argument("--codec", choices=("gzip", "zstd"), default="gzip", help="Shard compression codec (default: gzip)")
    ap.add_argument("--level", type=int, default=6, help="Compression level (default: 6)")
    ap.add_argument("--max-shard-mb", type=float, default=128.0, help="Max uncompressed MiB per shard (default: 128)")
    ap.add_argument("--require-all-bands", action="store_true", help="Fail unless all 3 bands (2k_8k, 16k_32k, 64k_128k) are present")
    ap.add_argument("--min-top-k", type=int, default=1, help="Minimum top_logprobs entries required per step (default: 1)")
    ap.add_argument("--dataset-name", type=str, default="phylotic_onpolicy_traces")
    ap.add_argument("--skip-pii-flagged", action="store_true",
                    help="Quarantine/skip individual records matching PII/CIDR regexes (e.g. SSRF unit-test fixtures) instead of aborting")
    ap.add_argument("--verify-manifest", type=str, default="", help="Verify an existing manifest.json + shard SHA-256s")
    ap.add_argument("--deep-verify", action="store_true", help="With --verify-manifest, re-validate every JSONL record")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.verify_manifest:
        m = verify_manifest(Path(args.verify_manifest), deep_check=args.deep_verify)
        t = m["totals"]
        print(
            f"[PASS] Verified manifest {args.verify_manifest}: {t['shards']} shards, "
            f"{t['records']} traces, {t['completion_tokens']} completion tokens "
            f"({t['compressed_bytes']/1e6:.2f} MB compressed, {t['compression_ratio']}x)"
        )
        return

    if not args.inputs or not args.out_dir:
        ap.print_help()
        return

    manifest = package_traces(
        input_paths=args.inputs,
        out_dir=Path(args.out_dir),
        codec=args.codec,
        compression_level=args.level,
        max_shard_mb=args.max_shard_mb,
        require_all_bands=args.require_all_bands,
        min_top_k=args.min_top_k,
        dataset_name=args.dataset_name,
        skip_pii_flagged=args.skip_pii_flagged,
    )
    t = manifest["totals"]
    v = manifest["validation"]
    print(
        f"[OK] Packaged {t['records']} traces ({t['completion_tokens']} completion tokens, "
        f"bands={v['present_bands']}, avg_top_k={v['avg_top_k']}) -> {args.out_dir} "
        f"({t['shards']} {args.codec} shards, {t['compressed_bytes']/1e6:.2f} MB, {t['compression_ratio']}x)"
    )


if __name__ == "__main__":
    main()
