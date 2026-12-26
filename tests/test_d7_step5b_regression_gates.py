#!/usr/bin/env python3
"""Track D D7 — Permanent Step 5b Determinism & Parity Regression Gates.

Self-contained deterministic CLI + E2E regression gate suite for `phylotic-server`
covering all 4 permanent Step 5b invariants:

  Gate 1 — `cold == warm` Greedy Prefix Parity (`T=0.0`):
    Multi-paragraph cold prompt (`cached_tokens == 0`) vs immediate warm replay
    (`cached_tokens > 0`, 100% bit-identical output text & `completion_tokens`),
    plus an extended 2-turn follow-up verifying warm prefix reuse.

  Gate 2 — Seeded Sampled Invariance (`T=0.7, top_p=0.95, seed=1337`):
    Repeated sampled generation with fixed seed asserts 100% bit-identical output
    text and `completion_tokens`.

  Gate 3 — Per-Request `SAM K=63` Isolation (Zero Cross-Request Bleed):
    Baseline Request B (`B_ref`) -> SAM-heavy Request A (repeated distinctive
    identifier block `alpha_beta_gamma_delta_0123456789` x 20) -> immediate
    Request B (`B_after`) asserts `B_after == B_ref` (100% exact text & token count).

  Gate 4 — `2x` Hot-Swap `0.0 MiB` VRAM Leak Gate (`/v1/admin/switch-model`):
    Stages temporary `--models-dir` with paired mini Muse + Qwen4 models and
    tokenizers, executes 2 full round-trips (`Muse -> Qwen4 -> Muse -> Qwen4 -> Muse`)
    with verified generation after every swap, and asserts steady-state VRAM drift
    between post-first-swap Muse and final Muse is `<= 4.0 MiB`.

Modes:
  - Fixture E2E mode (default with `--server <path>`): auto-generates fresh mini
    `.jane` fixtures in a `TemporaryDirectory` across `qwen4,muse,nano,flash-next`.
  - Live URL mode (`--url http://127.0.0.1:<port>`): runs Gates 1-3 (and optional
    Gate 4 when `--hot-swap-targets A,B` is provided) against an already-running
    full-model `phylotic-server`.
  - Pure-CPU self-test mode (`--self-test`): exercises all 4 gates and negative
    failure-detection paths against an in-process mock HTTP server in < 0.5 s.
"""
from __future__ import annotations

import argparse
import dataclasses
import http.client
import http.server
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"

MINI_QWEN4_TOKENIZER = FIXTURES_DIR / "mini_tokenizer.json"
MINI_MUSE_TOKENIZER = FIXTURES_DIR / "mini_muse_tokenizer.json"

CANONICAL_FAMILIES = ("qwen4", "muse", "nano", "flash-next")
FAMILY_ALIASES = {
    "qwen4": "qwen4",
    "qwen4_exp": "qwen4",
    "muse": "muse",
    "muse-glimmer": "muse",
    "dense_hybrid": "muse",
    "nano": "nano",
    "nemochonk": "nano",
    "mistral5-nano": "nano",
    "flash-next": "flash-next",
    "flash_next": "flash-next",
}

DEFAULT_MAX_TOKENS = 24
DEFAULT_SEED = 1337
DEFAULT_VRAM_DRIFT_LIMIT_MB = 4.0
SAM_BLEED_SENTINEL = "alpha_beta_gamma_delta_0123456789"


# ---------------------------------------------------------------------------
# Data Structures & Helpers
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class GateResult:
    gate: str
    passed: bool
    summary: str
    details: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class ChatResult:
    status: int
    text: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    prompt_ms: float
    raw: dict[str, Any]


def normalize_families(raw: str) -> list[str]:
    """Parses and normalizes a comma-separated family list while preserving order."""
    out: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        tok = part.strip().lower()
        if not tok:
            continue
        if tok not in FAMILY_ALIASES:
            valid = ", ".join(CANONICAL_FAMILIES)
            raise ValueError(f"Unknown model family {part!r}; expected one of: {valid}")
        canon = FAMILY_ALIASES[tok]
        if canon not in seen:
            seen.add(canon)
            out.append(canon)
    if not out:
        raise ValueError("At least one model family must be specified.")
    return out


def first_diff_index(a: str, b: str) -> int:
    lim = min(len(a), len(b))
    for i in range(lim):
        if a[i] != b[i]:
            return i
    return lim if len(a) != len(b) else -1


def parse_base_url(base_url: str) -> tuple[str, int]:
    parsed = urllib.parse.urlparse(base_url if "://" in base_url else f"http://{base_url}")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return host, int(port)


def extract_usage_and_timings(data: dict[str, Any]) -> tuple[int, int, int, float]:
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    ptoks = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    ctoks = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    details = usage.get("prompt_tokens_details") or {}
    cached_raw = details.get("cached_tokens")
    if cached_raw is None:
        cached_raw = timings.get("cache_n", 0)
    cached = int(cached_raw or 0)
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    return ptoks, ctoks, cached, prompt_ms


def extract_vram_used_mb(telemetry: dict[str, Any]) -> tuple[float, str]:
    """Extracts GPU VRAM usage in MiB from `/v1/telemetry` (prefers live CUDA `vram_used_mib`)."""
    for key in ("vram_used_mib", "vram_used_mb"):
        val = telemetry.get(key)
        if val is not None:
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if fval >= 0.0:
                return fval, key
    raise RuntimeError(
        f"Telemetry response missing 'vram_used_mib' / 'vram_used_mb': {sorted(telemetry.keys())}"
    )


def extract_live_cuda_vram_mib(telemetry: dict[str, Any]) -> float | None:
    """Returns live CUDA `vram_used_mib` when present in `/v1/telemetry`."""
    val = telemetry.get("vram_used_mib")
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def http_json(
    host: str,
    port: int,
    method: str,
    path: str,
    body_obj: dict[str, Any] | None = None,
    *,
    timeout_s: float = 120.0,
) -> tuple[int, dict[str, Any]]:
    payload = json.dumps(body_obj).encode("utf-8") if body_obj is not None else b""
    headers = {"Host": f"{host}:{port}"}
    if body_obj is not None:
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(payload))
    elif method.upper() == "POST":
        headers["Content-Length"] = "0"

    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        conn.request(method.upper(), path, body=payload if body_obj is not None else None, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw) if raw.strip() else {}
        return int(resp.status), data if isinstance(data, dict) else {"value": data}
    finally:
        conn.close()


def chat_completion(
    host: str,
    port: int,
    messages: list[dict[str, str]],
    *,
    model: str = "phylotic",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int | None = None,
    enable_thinking: bool = False,
    timeout_s: float = 120.0,
) -> ChatResult:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
        "enable_thinking": bool(enable_thinking),
    }
    if top_k is not None:
        body["top_k"] = int(top_k)
    if top_p is not None:
        body["top_p"] = float(top_p)
    if seed is not None:
        body["seed"] = int(seed)

    status, data = http_json(host, port, "POST", "/v1/chat/completions", body, timeout_s=timeout_s)
    text = ""
    if status == 200 and data.get("choices"):
        msg = data["choices"][0].get("message") or {}
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        text = reasoning + content
    ptoks, ctoks, cached, prompt_ms = extract_usage_and_timings(data)
    return ChatResult(
        status=status,
        text=text,
        prompt_tokens=ptoks,
        completion_tokens=ctoks,
        cached_tokens=cached,
        prompt_ms=prompt_ms,
        raw=data,
    )


def wait_for_idle_telemetry(host: str, port: int, timeout_s: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        code, tel = http_json(host, port, "GET", "/v1/telemetry", timeout_s=5.0)
        if code == 200:
            last = tel
            active_slots = tel.get("active_slots", 0)
            queued = tel.get("queued_requests", 0)
            switching = tel.get("switching", False)
            if active_slots == 0 and queued == 0 and not switching:
                return tel
        time.sleep(0.05)
    return last


# ---------------------------------------------------------------------------
# Deterministic Gate Prompt Builders
# ---------------------------------------------------------------------------


def build_gate1_prompt(tag: str) -> str:
    """Multi-paragraph deterministic prompt exercising prefix caching and greedy parity."""
    return (
        f"Gate 1 Deterministic Prefix Parity Specification ({tag}).\n\n"
        "Paragraph 1: The telemetry scheduler validates each stage boundary with deterministic "
        "quantization scales, pinned host buffers, and paged attention block tables. Every token "
        "in the shared prefix establishes identical recurrent state and attention projections across "
        "cold prefill and warm prefix restore paths without numerical drift.\n\n"
        "Paragraph 2: When an identical prompt or multi-turn continuation reuses the cached prefix, "
        "the server restores the boundary snapshot and computes only the uncached suffix tokens. "
        "Greedy decoding at temperature 0.0 must emit bit-identical text and identical completion "
        "token counts across both cold and warm execution paths.\n\n"
        "Paragraph 3: Summarize the verification invariant and list the three determinism guarantees "
        "for prefix reuse, recurrent state alignment, and zero-drift greedy token selection."
    )


def build_gate2_prompt(tag: str) -> str:
    """Fresh deterministic prompt for seeded sampled invariance (`T=0.7, top_p=0.95, seed=1337`)."""
    return (
        f"Gate 2 Seeded Sampling Determinism Check ({tag}).\n\n"
        "Describe a concise three-step checklist for validating deterministic pseudo-random "
        "token sampling under fixed Philox seeds, top-p nucleus filtering, and reproducible "
        "temperature scaling across repeated inference requests."
    )


def build_gate3_prompts(tag: str) -> tuple[str, str]:
    """Returns `(prompt_b_baseline, prompt_a_sam_heavy)` for Gate 3 SAM K=63 isolation."""
    prompt_b = (
        f"Gate 3 Isolation Probe ({tag}): Explain in plain prose how an immutable ring buffer "
        "tracks read and write offsets without cross-session state leakage."
    )
    repeated_block = "\n".join(
        f"id_{i:02d} = {SAM_BLEED_SENTINEL};" for i in range(20)
    )
    prompt_a = (
        f"Gate 3 SAM Saturation ({tag}): Echo this repeated identifier table:\n"
        f"{repeated_block}\n"
        f"Repeat {SAM_BLEED_SENTINEL}."
    )
    return prompt_b, prompt_a


# ---------------------------------------------------------------------------
# The 4 Permanent Step 5b Gates
# ---------------------------------------------------------------------------


def run_gate1_cold_warm_parity(
    host: str,
    port: int,
    *,
    tag: str,
    model: str = "phylotic",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout_s: float = 120.0,
) -> GateResult:
    """Gate 1: `cold == warm` greedy prefix parity (`T=0.0`) + extended turn warm prefix hit."""
    prompt = build_gate1_prompt(tag)
    msgs_base = [{"role": "user", "content": prompt}]

    cold = chat_completion(
        host,
        port,
        msgs_base,
        model=model,
        max_tokens=max_tokens,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        timeout_s=timeout_s,
    )
    if cold.status != 200 or not cold.text or cold.completion_tokens <= 0:
        return GateResult(
            gate="gate1_cold_warm_parity",
            passed=False,
            summary=f"Cold request failed (HTTP {cold.status}, ctoks={cold.completion_tokens})",
            details={"cold_status": cold.status, "cold_raw": cold.raw},
        )
    if cold.cached_tokens != 0:
        return GateResult(
            gate="gate1_cold_warm_parity",
            passed=False,
            summary=f"Cold prompt unexpectedly hit cache (cached_tokens={cold.cached_tokens} != 0)",
            details={"cold_cached_tokens": cold.cached_tokens, "prompt_tokens": cold.prompt_tokens},
        )

    warm = chat_completion(
        host,
        port,
        msgs_base,
        model=model,
        max_tokens=max_tokens,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        timeout_s=timeout_s,
    )
    if warm.status != 200 or not warm.text or warm.completion_tokens <= 0:
        return GateResult(
            gate="gate1_cold_warm_parity",
            passed=False,
            summary=f"Warm replay failed (HTTP {warm.status}, ctoks={warm.completion_tokens})",
            details={"warm_status": warm.status, "warm_raw": warm.raw},
        )

    # Also exercise an extended multi-turn continuation sharing the exact prefix.
    msgs_ext = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": cold.text},
        {"role": "user", "content": "Confirm the prefix parity check in one short line."},
    ]
    ext = chat_completion(
        host,
        port,
        msgs_ext,
        model=model,
        max_tokens=min(16, max_tokens),
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        timeout_s=timeout_s,
    )
    if ext.status != 200 or not ext.text or ext.completion_tokens <= 0:
        return GateResult(
            gate="gate1_cold_warm_parity",
            passed=False,
            summary=f"Extended warm turn failed (HTTP {ext.status}, ctoks={ext.completion_tokens})",
            details={"ext_status": ext.status, "ext_raw": ext.raw},
        )

    details = {
        "prompt_tokens": cold.prompt_tokens,
        "cold_cached_tokens": cold.cached_tokens,
        "warm_cached_tokens": warm.cached_tokens,
        "ext_cached_tokens": ext.cached_tokens,
        "cold_completion_tokens": cold.completion_tokens,
        "warm_completion_tokens": warm.completion_tokens,
        "cold_prompt_ms": round(cold.prompt_ms, 3),
        "warm_prompt_ms": round(warm.prompt_ms, 3),
        "text_exact": cold.text == warm.text,
        "tokens_exact": cold.completion_tokens == warm.completion_tokens,
    }

    if warm.cached_tokens <= 0:
        return GateResult(
            gate="gate1_cold_warm_parity",
            passed=False,
            summary=f"Warm replay missed prefix cache (warm_cached_tokens={warm.cached_tokens}, expected > 0)",
            details=details,
        )
    if ext.cached_tokens <= 0:
        return GateResult(
            gate="gate1_cold_warm_parity",
            passed=False,
            summary=f"Extended turn missed prefix cache (ext_cached_tokens={ext.cached_tokens}, expected > 0)",
            details=details,
        )
    if cold.text != warm.text or cold.completion_tokens != warm.completion_tokens:
        diff_pos = first_diff_index(cold.text, warm.text)
        details["first_diff_char"] = diff_pos
        details["cold_snippet"] = cold.text[max(0, diff_pos - 16) : diff_pos + 32]
        details["warm_snippet"] = warm.text[max(0, diff_pos - 16) : diff_pos + 32]
        return GateResult(
            gate="gate1_cold_warm_parity",
            passed=False,
            summary=(
                f"cold != warm parity mismatch at char {diff_pos} "
                f"(cold_ctoks={cold.completion_tokens}, warm_ctoks={warm.completion_tokens})"
            ),
            details=details,
        )

    return GateResult(
        gate="gate1_cold_warm_parity",
        passed=True,
        summary=(
            f"cold==warm exact ({cold.completion_tokens} tok, "
            f"warm_cached={warm.cached_tokens}/{cold.prompt_tokens}, ext_cached={ext.cached_tokens})"
        ),
        details=details,
    )


def run_gate2_seeded_sampling_invariance(
    host: str,
    port: int,
    *,
    tag: str,
    model: str = "phylotic",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    seed: int = DEFAULT_SEED,
    timeout_s: float = 120.0,
) -> GateResult:
    """Gate 2: Seeded sampled invariance (`T=0.7, top_p=0.95, seed=1337`)."""
    prompt = build_gate2_prompt(tag)
    msgs = [{"role": "user", "content": prompt}]

    r1 = chat_completion(
        host,
        port,
        msgs,
        model=model,
        max_tokens=max_tokens,
        temperature=0.7,
        top_p=0.95,
        seed=seed,
        timeout_s=timeout_s,
    )
    if r1.status != 200 or not r1.text or r1.completion_tokens <= 0:
        return GateResult(
            gate="gate2_seeded_sampling_invariance",
            passed=False,
            summary=f"Seeded run 1 failed (HTTP {r1.status}, ctoks={r1.completion_tokens})",
            details={"r1_status": r1.status, "r1_raw": r1.raw},
        )

    r2 = chat_completion(
        host,
        port,
        msgs,
        model=model,
        max_tokens=max_tokens,
        temperature=0.7,
        top_p=0.95,
        seed=seed,
        timeout_s=timeout_s,
    )
    if r2.status != 200 or not r2.text or r2.completion_tokens <= 0:
        return GateResult(
            gate="gate2_seeded_sampling_invariance",
            passed=False,
            summary=f"Seeded run 2 failed (HTTP {r2.status}, ctoks={r2.completion_tokens})",
            details={"r2_status": r2.status, "r2_raw": r2.raw},
        )

    details = {
        "seed": seed,
        "temperature": 0.7,
        "top_p": 0.95,
        "run1_completion_tokens": r1.completion_tokens,
        "run2_completion_tokens": r2.completion_tokens,
        "run1_cached_tokens": r1.cached_tokens,
        "run2_cached_tokens": r2.cached_tokens,
        "text_exact": r1.text == r2.text,
        "tokens_exact": r1.completion_tokens == r2.completion_tokens,
    }
    if r1.text != r2.text or r1.completion_tokens != r2.completion_tokens:
        diff_pos = first_diff_index(r1.text, r2.text)
        details["first_diff_char"] = diff_pos
        details["run1_snippet"] = r1.text[max(0, diff_pos - 16) : diff_pos + 32]
        details["run2_snippet"] = r2.text[max(0, diff_pos - 16) : diff_pos + 32]
        return GateResult(
            gate="gate2_seeded_sampling_invariance",
            passed=False,
            summary=(
                f"Seeded invariance mismatch at char {diff_pos} "
                f"(r1_ctoks={r1.completion_tokens}, r2_ctoks={r2.completion_tokens})"
            ),
            details=details,
        )

    return GateResult(
        gate="gate2_seeded_sampling_invariance",
        passed=True,
        summary=f"seed={seed} T=0.7 top_p=0.95 exact ({r1.completion_tokens} tok, run1==run2)",
        details=details,
    )


def run_gate3_sam_isolation(
    host: str,
    port: int,
    *,
    tag: str,
    model: str = "phylotic",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout_s: float = 120.0,
) -> GateResult:
    """Gate 3: Per-request SAM K=63 isolation (zero cross-request bleed)."""
    prompt_b, prompt_a = build_gate3_prompts(tag)

    b_ref = chat_completion(
        host,
        port,
        [{"role": "user", "content": prompt_b}],
        model=model,
        max_tokens=max_tokens,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        timeout_s=timeout_s,
    )
    if b_ref.status != 200 or not b_ref.text or b_ref.completion_tokens <= 0:
        return GateResult(
            gate="gate3_sam_isolation",
            passed=False,
            summary=f"Baseline Request B failed (HTTP {b_ref.status}, ctoks={b_ref.completion_tokens})",
            details={"b_ref_status": b_ref.status, "b_ref_raw": b_ref.raw},
        )

    a_sam = chat_completion(
        host,
        port,
        [{"role": "user", "content": prompt_a}],
        model=model,
        max_tokens=max(32, max_tokens),
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        timeout_s=timeout_s,
    )
    if a_sam.status != 200 or not a_sam.text or a_sam.completion_tokens <= 0:
        return GateResult(
            gate="gate3_sam_isolation",
            passed=False,
            summary=f"SAM-heavy Request A failed (HTTP {a_sam.status}, ctoks={a_sam.completion_tokens})",
            details={"a_sam_status": a_sam.status, "a_sam_raw": a_sam.raw},
        )

    b_after = chat_completion(
        host,
        port,
        [{"role": "user", "content": prompt_b}],
        model=model,
        max_tokens=max_tokens,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        timeout_s=timeout_s,
    )
    if b_after.status != 200 or not b_after.text or b_after.completion_tokens <= 0:
        return GateResult(
            gate="gate3_sam_isolation",
            passed=False,
            summary=f"Post-SAM Request B failed (HTTP {b_after.status}, ctoks={b_after.completion_tokens})",
            details={"b_after_status": b_after.status, "b_after_raw": b_after.raw},
        )

    sentinel_leaked = (SAM_BLEED_SENTINEL in b_after.text) and (SAM_BLEED_SENTINEL not in b_ref.text)
    details = {
        "b_ref_completion_tokens": b_ref.completion_tokens,
        "a_sam_prompt_tokens": a_sam.prompt_tokens,
        "a_sam_completion_tokens": a_sam.completion_tokens,
        "b_after_completion_tokens": b_after.completion_tokens,
        "exact_match": b_after.text == b_ref.text and b_after.completion_tokens == b_ref.completion_tokens,
        "sentinel_leaked": sentinel_leaked,
    }
    if b_after.text != b_ref.text or b_after.completion_tokens != b_ref.completion_tokens:
        diff_pos = first_diff_index(b_ref.text, b_after.text)
        details["first_diff_char"] = diff_pos
        details["b_ref_snippet"] = b_ref.text[max(0, diff_pos - 16) : diff_pos + 32]
        details["b_after_snippet"] = b_after.text[max(0, diff_pos - 16) : diff_pos + 32]
        return GateResult(
            gate="gate3_sam_isolation",
            passed=False,
            summary=(
                f"SAM cross-request bleed detected: B_after != B_ref at char {diff_pos} "
                f"(sentinel_leaked={sentinel_leaked})"
            ),
            details=details,
        )

    return GateResult(
        gate="gate3_sam_isolation",
        passed=True,
        summary=(
            f"B_after==B_ref exact ({b_ref.completion_tokens} tok, "
            f"A_sam_ptoks={a_sam.prompt_tokens}, 0 bleed)"
        ),
        details=details,
    )


def _perform_hot_swap(
    host: str,
    port: int,
    target_catalog_key: str,
    *,
    swap_timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Triggers `POST /v1/admin/switch-model` and polls `GET /v1/admin/switch-status` until ready."""
    code, resp = http_json(
        host,
        port,
        "POST",
        "/v1/admin/switch-model",
        {"catalog_key": target_catalog_key},
        timeout_s=30.0,
    )
    if code not in (200, 202):
        raise RuntimeError(
            f"POST /v1/admin/switch-model ({target_catalog_key!r}) failed HTTP {code}: {resp}"
        )

    expected_seq: int | None = None
    if resp.get("switch_seq") is not None:
        try:
            expected_seq = int(resp["switch_seq"])
        except (TypeError, ValueError):
            expected_seq = None
    expected_target_id = str(resp.get("target_model_id") or "")

    deadline = time.monotonic() + swap_timeout_s
    last_status: dict[str, Any] = resp
    while time.monotonic() < deadline:
        st_code, st_data = http_json(host, port, "GET", "/v1/admin/switch-status", timeout_s=10.0)
        if st_code == 200:
            last_status = st_data
            state = str(st_data.get("state", "")).lower()
            cur_seq = st_data.get("switch_seq")
            seq_ok = True
            if expected_seq is not None and cur_seq is not None:
                try:
                    seq_ok = int(cur_seq) >= expected_seq
                except (TypeError, ValueError):
                    seq_ok = False
            if state == "error" and seq_ok:
                raise RuntimeError(
                    f"Model switch to {target_catalog_key!r} entered error state: {st_data}"
                )
            if state == "ready" and seq_ok:
                active_id = str(st_data.get("active_model_id") or "")
                if expected_target_id and active_id and active_id != expected_target_id:
                    time.sleep(0.05)
                    continue
                return st_data
        time.sleep(0.05)

    raise TimeoutError(
        f"Timed out after {swap_timeout_s:.1f}s waiting for switch to {target_catalog_key!r} "
        f"(last_status={last_status})"
    )


def run_gate4_hotswap_vram_leak(
    host: str,
    port: int,
    *,
    model_a_key: str,
    model_b_key: str,
    vram_drift_limit_mb: float = DEFAULT_VRAM_DRIFT_LIMIT_MB,
    max_tokens: int = 12,
    timeout_s: float = 120.0,
) -> GateResult:
    """Gate 4: 2x round-trip hot-swap (`A -> B -> A -> B -> A`) VRAM leak gate (`<= 4.0 MiB`)."""
    if not model_a_key or not model_b_key or model_a_key == model_b_key:
        return GateResult(
            gate="gate4_hotswap_vram_leak",
            passed=False,
            summary=(
                f"Hot-swap targets must be two distinct models "
                f"(got model_a_key={model_a_key!r}, model_b_key={model_b_key!r})"
            ),
            details={"model_a_key": model_a_key, "model_b_key": model_b_key},
        )
    # 1. Verify initial model A generation & record baseline VRAM.
    init_res = chat_completion(
        host,
        port,
        [{"role": "user", "content": "Hot-swap gate step 0 baseline verification prompt."}],
        max_tokens=max_tokens,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        timeout_s=timeout_s,
    )
    if init_res.status != 200 or not init_res.text:
        return GateResult(
            gate="gate4_hotswap_vram_leak",
            passed=False,
            summary=f"Initial model generation failed (HTTP {init_res.status})",
            details={"init_raw": init_res.raw},
        )
    tel_init = wait_for_idle_telemetry(host, port, timeout_s=10.0)
    vram_init, vram_key = extract_vram_used_mb(tel_init)
    cuda_vram_init = extract_live_cuda_vram_mib(tel_init)

    sequence = [
        ("swap1_a_to_b", model_b_key),
        ("swap2_b_to_a", model_a_key),
        ("swap3_a_to_b", model_b_key),
        ("swap4_b_to_a", model_a_key),
    ]
    trace: list[dict[str, Any]] = [
        {
            "step": "init_a",
            "target": model_a_key,
            "model_id": tel_init.get("model_id"),
            "vram_used_mb": round(vram_init, 2),
            "vram_field": vram_key,
            "cuda_vram_used_mib": round(cuda_vram_init, 2) if cuda_vram_init is not None else None,
            "completion_tokens": init_res.completion_tokens,
        }
    ]

    for step_name, target_key in sequence:
        try:
            sw_status = _perform_hot_swap(host, port, target_key, swap_timeout_s=timeout_s)
        except Exception as exc:
            return GateResult(
                gate="gate4_hotswap_vram_leak",
                passed=False,
                summary=f"{step_name} ({target_key}) failed: {exc}",
                details={"trace": trace},
            )

        gen = chat_completion(
            host,
            port,
            [{"role": "user", "content": f"Hot-swap verified generation after {step_name}."}],
            max_tokens=max_tokens,
            temperature=0.0,
            top_k=1,
            top_p=1.0,
            timeout_s=timeout_s,
        )
        if gen.status != 200 or not gen.text or gen.completion_tokens <= 0:
            return GateResult(
                gate="gate4_hotswap_vram_leak",
                passed=False,
                summary=f"Post-{step_name} generation failed (HTTP {gen.status}, ctoks={gen.completion_tokens})",
                details={"trace": trace, "gen_raw": gen.raw},
            )

        tel = wait_for_idle_telemetry(host, port, timeout_s=10.0)
        vram_mb, vkey = extract_vram_used_mb(tel)
        cuda_mib = extract_live_cuda_vram_mib(tel)
        trace.append(
            {
                "step": step_name,
                "target": target_key,
                "model_id": tel.get("model_id") or sw_status.get("active_model_id"),
                "vram_used_mb": round(vram_mb, 2),
                "vram_field": vkey,
                "cuda_vram_used_mib": round(cuda_mib, 2) if cuda_mib is not None else None,
                "completion_tokens": gen.completion_tokens,
                "elapsed_ms": sw_status.get("elapsed_ms"),
            }
        )

    # Verify active model_id actually alternated on every swap (non-vacuous hot-swap proof).
    observed_ids = [str(e.get("model_id") or "") for e in trace]
    for idx in range(1, len(observed_ids)):
        if observed_ids[idx] and observed_ids[idx - 1] and observed_ids[idx] == observed_ids[idx - 1]:
            return GateResult(
                gate="gate4_hotswap_vram_leak",
                passed=False,
                summary=(
                    f"Hot-swap step {trace[idx]['step']} did not change active model_id "
                    f"(remained {observed_ids[idx]!r})"
                ),
                details={"trace": trace, "observed_model_ids": observed_ids},
            )

    # Compare final Model A (swap4) vs post-first-swap Model A (swap2) to exclude one-time CUDA context init.
    rt1_entry = trace[2]  # swap2_b_to_a
    rt2_entry = trace[4]  # swap4_b_to_a
    vram_rt1 = float(rt1_entry["vram_used_mb"])
    vram_rt2 = float(rt2_entry["vram_used_mb"])
    drift_mb = round(vram_rt2 - vram_rt1, 2)

    cuda_rt1 = rt1_entry.get("cuda_vram_used_mib")
    cuda_rt2 = rt2_entry.get("cuda_vram_used_mib")
    cuda_drift_mib: float | None = None
    if cuda_rt1 is not None and cuda_rt2 is not None:
        cuda_drift_mib = round(float(cuda_rt2) - float(cuda_rt1), 2)

    details = {
        "model_a_key": model_a_key,
        "model_b_key": model_b_key,
        "vram_field": rt2_entry["vram_field"],
        "vram_init_mb": round(vram_init, 2),
        "vram_after_rt1_mb": vram_rt1,
        "vram_after_rt2_mb": vram_rt2,
        "drift_mb": drift_mb,
        "cuda_vram_after_rt1_mib": cuda_rt1,
        "cuda_vram_after_rt2_mib": cuda_rt2,
        "cuda_drift_mib": cuda_drift_mib,
        "limit_mb": vram_drift_limit_mb,
        "trace": trace,
    }

    if abs(drift_mb) > vram_drift_limit_mb:
        return GateResult(
            gate="gate4_hotswap_vram_leak",
            passed=False,
            summary=(
                f"2x hot-swap VRAM drift {drift_mb:+.2f} MiB exceeds limit "
                f"<= {vram_drift_limit_mb:.1f} MiB (rt1={vram_rt1:.1f}, rt2={vram_rt2:.1f})"
            ),
            details=details,
        )

    cuda_note = ""
    if cuda_drift_mib is not None and rt2_entry["vram_field"] != "vram_used_mib":
        cuda_note = f", cuda_live_drift={cuda_drift_mib:+.2f} MiB"
    return GateResult(
        gate="gate4_hotswap_vram_leak",
        passed=True,
        summary=(
            f"2x round-trip ({model_a_key} <-> {model_b_key}) OK: "
            f"rt1={vram_rt1:.1f} MiB -> rt2={vram_rt2:.1f} MiB "
            f"(drift={drift_mb:+.2f} MiB <= {vram_drift_limit_mb:.1f} MiB{cuda_note})"
        ),
        details=details,
    )


def run_gates_against_url(
    base_url: str,
    *,
    tag: str = "live",
    model: str = "phylotic",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    seed: int = DEFAULT_SEED,
    hot_swap_targets: tuple[str, str] | None = None,
    vram_drift_limit_mb: float = DEFAULT_VRAM_DRIFT_LIMIT_MB,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Runs Step 5b Gates 1-3 (and optional Gate 4) against a live server base URL."""
    host, port = parse_base_url(base_url)
    results: list[GateResult] = [
        run_gate1_cold_warm_parity(host, port, tag=tag, model=model, max_tokens=max_tokens, timeout_s=timeout_s),
        run_gate2_seeded_sampling_invariance(
            host, port, tag=tag, model=model, max_tokens=max_tokens, seed=seed, timeout_s=timeout_s
        ),
        run_gate3_sam_isolation(host, port, tag=tag, model=model, max_tokens=max_tokens, timeout_s=timeout_s),
    ]
    if hot_swap_targets is not None:
        results.append(
            run_gate4_hotswap_vram_leak(
                host,
                port,
                model_a_key=hot_swap_targets[0],
                model_b_key=hot_swap_targets[1],
                vram_drift_limit_mb=vram_drift_limit_mb,
                timeout_s=timeout_s,
            )
        )
    all_passed = all(r.passed for r in results)
    return {
        "passed": all_passed,
        "target_url": base_url,
        "tag": tag,
        "gates": [dataclasses.asdict(r) for r in results],
    }


# ---------------------------------------------------------------------------
# Process Management (File-Redirected Logs Only, Ephemeral Port `--port 0`)
# ---------------------------------------------------------------------------


def kill_process_tree(proc: subprocess.Popen[Any] | None, grace_timeout_s: float = 5.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10.0,
                check=False,
            )
            proc.wait(timeout=grace_timeout_s)
            if proc.poll() is not None:
                return
        except Exception:
            pass
    try:
        proc.terminate()
        proc.wait(timeout=grace_timeout_s)
    except Exception:
        pass
    if proc.poll() is None:
        try:
            proc.kill()
            proc.wait(timeout=5.0)
        except Exception:
            pass


class ManagedPhyloticServer:
    """Context manager launching `phylotic-server` on an ephemeral port with file-redirected logs."""

    LISTEN_RE = re.compile(r"Listening on http://127\.0\.0\.1:(\d+)")

    def __init__(
        self,
        cmd: list[str],
        log_path: Path,
        *,
        boot_timeout_s: float = 60.0,
        label: str = "phylotic-server",
    ) -> None:
        self.cmd = list(cmd)
        self.log_path = Path(log_path)
        self.boot_timeout_s = float(boot_timeout_s)
        self.label = label
        self.proc: subprocess.Popen[Any] | None = None
        self._log_fh: Any | None = None
        self.host = "127.0.0.1"
        self.port = 0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def tail_log(self, max_lines: int = 60) -> str:
        if not self.log_path.is_file():
            return "<no server log>"
        lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])

    def __enter__(self) -> ManagedPhyloticServer:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = self.log_path.open("w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            cwd=str(REPO_ROOT),
        )
        deadline = time.monotonic() + self.boot_timeout_s
        try:
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(
                        f"[{self.label}] server exited early (rc={self.proc.returncode}). Log tail:\n"
                        + self.tail_log()
                    )
                if self.port == 0 and self.log_path.is_file():
                    txt = self.log_path.read_text(encoding="utf-8", errors="replace")
                    m = self.LISTEN_RE.search(txt)
                    if m:
                        self.port = int(m.group(1))
                if self.port > 0:
                    try:
                        code, health = http_json(self.host, self.port, "GET", "/health", timeout_s=2.0)
                        if code == 200 and health.get("status") == "ok":
                            return self
                    except OSError:
                        pass
                time.sleep(0.05)
            raise TimeoutError(
                f"[{self.label}] server failed to become healthy within {self.boot_timeout_s:.1f}s. Log tail:\n"
                + self.tail_log()
            )
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        kill_process_tree(self.proc)
        self.proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None


# ---------------------------------------------------------------------------
# Mini `.jane` Fixture Generators (All 4 Model Families)
# ---------------------------------------------------------------------------


def _ensure_tools_on_path() -> None:
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))


def generate_family_fixture(family: str, out_dir: Path) -> dict[str, Path | None]:
    """Generates a deterministic temporary mini `.jane` (+ optional `.ple`) fixture for `family`."""
    _ensure_tools_on_path()
    out_dir.mkdir(parents=True, exist_ok=True)
    if family == "qwen4":
        import gen_mini_jane as gen_qwen4

        model_path = out_dir / "qwen4_mini_m8.jane"
        gen_qwen4.generate_mini_m8_jane(model_path, seed=20260401, verify=True)
        return {"model": model_path, "ple_file": None, "tokenizer": MINI_QWEN4_TOKENIZER}

    if family == "muse":
        import gen_mini_muse_jane as gen_muse

        model_path = out_dir / "muse_mini.jane"
        gen_muse.generate_mini_muse_jane(model_path, seed=20261219, verify=True)
        return {"model": model_path, "ple_file": None, "tokenizer": MINI_MUSE_TOKENIZER}

    if family == "nano":
        import gen_mini_nemochonk_jane as gen_nano

        model_path = out_dir / "nemochonk_mini.jane"
        gen_nano.generate_mini_nemochonk_jane(model_path, seed=20261223, verify=True)
        return {"model": model_path, "ple_file": None, "tokenizer": MINI_MUSE_TOKENIZER}

    if family == "flash-next":
        import gen_mini_flash_next as gen_fn

        model_path = out_dir / "flash_next_mini.jane"
        ple_path = out_dir / "flash_next_mini_ng3.ple"
        gen_fn.generate_mini_flash_next(model_path, ple_path, seed=20261225, verify=True)
        return {"model": model_path, "ple_file": ple_path, "tokenizer": MINI_QWEN4_TOKENIZER}

    raise ValueError(f"Unsupported family: {family}")


def build_fixture_server_cmd(
    server_exe: Path,
    *,
    model_path: Path,
    tokenizer_path: Path | None = None,
    ple_file: Path | None = None,
    models_dir: Path | None = None,
    max_ctx: int = 2048,
) -> list[str]:
    cmd = [
        str(server_exe),
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--model",
        str(model_path),
        "--max-ctx",
        str(max_ctx),
        "--sam",
        "--sam-max-k",
        "63",
    ]
    if tokenizer_path is not None:
        cmd.extend(["--tokenizer", str(tokenizer_path)])
    if ple_file is not None:
        cmd.extend(["--ple-file", str(ple_file)])
    if models_dir is not None:
        cmd.extend(["--models-dir", str(models_dir)])
    return cmd


def run_fixture_e2e_suite(
    server_exe: Path,
    *,
    families: list[str],
    run_hot_swap: bool = True,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    seed: int = DEFAULT_SEED,
    vram_drift_limit_mb: float = DEFAULT_VRAM_DRIFT_LIMIT_MB,
) -> dict[str, Any]:
    """Runs all 4 Step 5b regression gates across the requested families using temp mini fixtures."""
    t_suite_start = time.perf_counter()
    family_reports: dict[str, Any] = {}
    generated_fixtures: dict[str, dict[str, Path | None]] = {}
    all_passed = True

    with tempfile.TemporaryDirectory(prefix="phylotic_d7_step5b_gates_") as td:
        tmp_root = Path(td)

        # Gates 1, 2, 3 per model family
        for fam in families:
            fam_dir = tmp_root / "fixtures" / fam
            fix = generate_family_fixture(fam, fam_dir)
            generated_fixtures[fam] = fix
            cmd = build_fixture_server_cmd(
                server_exe,
                model_path=fix["model"],  # type: ignore[arg-type]
                tokenizer_path=fix["tokenizer"],
                ple_file=fix["ple_file"],
            )
            log_path = tmp_root / "logs" / f"{fam}.log"
            t_fam = time.perf_counter()
            with ManagedPhyloticServer(cmd, log_path, boot_timeout_s=60.0, label=fam) as srv:
                g1 = run_gate1_cold_warm_parity(
                    srv.host, srv.port, tag=fam, model=fam, max_tokens=max_tokens
                )
                g2 = run_gate2_seeded_sampling_invariance(
                    srv.host, srv.port, tag=fam, model=fam, max_tokens=max_tokens, seed=seed
                )
                g3 = run_gate3_sam_isolation(
                    srv.host, srv.port, tag=fam, model=fam, max_tokens=max_tokens
                )
            gates = [g1, g2, g3]
            fam_ok = all(g.passed for g in gates)
            all_passed = all_passed and fam_ok
            elapsed_fam = round(time.perf_counter() - t_fam, 2)
            family_reports[fam] = {
                "passed": fam_ok,
                "elapsed_s": elapsed_fam,
                "gates": [dataclasses.asdict(g) for g in gates],
            }
            for g in gates:
                status_tag = "PASS" if g.passed else "FAIL"
                print(f"  [{status_tag}] [{fam}] {g.gate}: {g.summary}", flush=True)

        # Gate 4: 2x Hot-Swap VRAM Leak Gate (Muse <-> Qwen4)
        hotswap_report: dict[str, Any] | None = None
        if run_hot_swap:
            models_dir = tmp_root / "hotswap_models"
            muse_dir = models_dir / "muse"
            qwen_dir = models_dir / "qwen4"
            muse_dir.mkdir(parents=True, exist_ok=True)
            qwen_dir.mkdir(parents=True, exist_ok=True)

            # Reuse already-generated mini fixtures when available so runtime stays minimal.
            if "muse" in generated_fixtures:
                muse_src = generated_fixtures["muse"]["model"]
                assert muse_src is not None
                shutil.copy2(muse_src, muse_dir / "muse_mini.jane")
            else:
                generate_family_fixture("muse", muse_dir)

            if "qwen4" in generated_fixtures:
                qwen_src = generated_fixtures["qwen4"]["model"]
                assert qwen_src is not None
                shutil.copy2(qwen_src, qwen_dir / "qwen4_mini_m8.jane")
            else:
                generate_family_fixture("qwen4", qwen_dir)

            shutil.copy2(MINI_MUSE_TOKENIZER, muse_dir / "tokenizer.json")
            shutil.copy2(MINI_QWEN4_TOKENIZER, qwen_dir / "tokenizer.json")

            cmd_hs = build_fixture_server_cmd(
                server_exe,
                model_path=muse_dir / "muse_mini.jane",
                tokenizer_path=muse_dir / "tokenizer.json",
                models_dir=models_dir,
            )
            hs_log = tmp_root / "logs" / "hotswap_gate4.log"
            t_hs = time.perf_counter()
            with ManagedPhyloticServer(cmd_hs, hs_log, boot_timeout_s=60.0, label="hotswap") as srv:
                cat_code, cat_data = http_json(srv.host, srv.port, "GET", "/v1/models/catalog", timeout_s=10.0)
                if cat_code != 200:
                    g4 = GateResult(
                        gate="gate4_hotswap_vram_leak",
                        passed=False,
                        summary=f"GET /v1/models/catalog failed HTTP {cat_code}",
                        details={"catalog": cat_data},
                    )
                else:
                    g4 = run_gate4_hotswap_vram_leak(
                        srv.host,
                        srv.port,
                        model_a_key="muse/muse_mini.jane",
                        model_b_key="qwen4/qwen4_mini_m8.jane",
                        vram_drift_limit_mb=vram_drift_limit_mb,
                    )
            all_passed = all_passed and g4.passed
            hotswap_report = {
                "passed": g4.passed,
                "elapsed_s": round(time.perf_counter() - t_hs, 2),
                "gate": dataclasses.asdict(g4),
            }
            status_tag = "PASS" if g4.passed else "FAIL"
            print(f"  [{status_tag}] [hotswap] {g4.gate}: {g4.summary}", flush=True)

    total_elapsed = round(time.perf_counter() - t_suite_start, 2)
    return {
        "passed": all_passed,
        "mode": "fixture_e2e",
        "server": str(server_exe),
        "families": families,
        "elapsed_s": total_elapsed,
        "family_reports": family_reports,
        "hotswap_report": hotswap_report,
    }


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test Mode (Mock HTTP Server Validating Pass + Fault Injection)
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _MockStep5bServer:
    """In-process deterministic mock server for fast CPU self-tests & fault injection."""

    def __init__(
        self,
        *,
        break_warm_parity: bool = False,
        disable_prefix_cache: bool = False,
        break_seed_determinism: bool = False,
        inject_sam_bleed: bool = False,
        vram_leak_per_swap_mb: float = 0.0,
    ) -> None:
        self.break_warm_parity = break_warm_parity
        self.disable_prefix_cache = disable_prefix_cache
        self.break_seed_determinism = break_seed_determinism
        self.inject_sam_bleed = inject_sam_bleed
        self.vram_leak_per_swap_mb = vram_leak_per_swap_mb

        self.seen_prompts: list[str] = []
        self.seed_calls: int = 0
        self.sam_polluted: bool = False
        self.active_model: str = "muse/muse_mini.jane"
        self.swap_count: int = 0
        self.switch_seq: int = 0

        self.port = _free_port()
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path.startswith("/health"):
                    self._send_json(200, {"status": "ok", "model_id": parent.active_model})
                    return
                if self.path.startswith("/v1/models/catalog"):
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "models": [
                                {"id": "muse_mini", "catalog_key": "muse/muse_mini.jane", "active": parent.active_model == "muse/muse_mini.jane"},
                                {"id": "qwen4_mini_m8", "catalog_key": "qwen4/qwen4_mini_m8.jane", "active": parent.active_model == "qwen4/qwen4_mini_m8.jane"},
                            ],
                        },
                    )
                    return
                if self.path.startswith("/v1/admin/switch-status"):
                    self._send_json(
                        200,
                        {
                            "state": "ready",
                            "progress": 100,
                            "active_model_id": parent.active_model,
                            "elapsed_ms": 1.5,
                            "switch_seq": parent.switch_seq,
                        },
                    )
                    return
                if self.path.startswith("/v1/telemetry"):
                    base_mb = 256.0 if "muse" in parent.active_model else 312.0
                    # Simulate one-time +12 MiB context init on swap 1, plus optional leak per swap
                    ctx_init = 12.0 if parent.swap_count >= 1 else 0.0
                    leak = parent.swap_count * parent.vram_leak_per_swap_mb
                    vram = base_mb + ctx_init + leak
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "model_id": parent.active_model,
                            "vram_used_mb": round(vram, 2),
                            "vram_used_mib": round(vram + 100.0, 2),
                            "active_slots": 0,
                            "queued_requests": 0,
                            "switching": False,
                        },
                    )
                    return
                self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                cl = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(cl) if cl > 0 else b"{}"
                body = json.loads(raw.decode("utf-8")) if raw else {}

                if self.path.startswith("/v1/admin/switch-model"):
                    key = str(body.get("catalog_key") or body.get("model_id") or "")
                    if not key:
                        self._send_json(400, {"error": "missing catalog_key"})
                        return
                    parent.active_model = key
                    parent.swap_count += 1
                    parent.switch_seq += 1
                    self._send_json(202, {"state": "draining", "switch_seq": parent.switch_seq})
                    return

                if self.path.startswith("/v1/chat/completions"):
                    msgs = body.get("messages") or []
                    joined = "\n".join(str(m.get("content", "")) for m in msgs)
                    prompt_n = max(8, len(joined.split()))
                    temp = float(body.get("temperature", 0.0))
                    seed = body.get("seed")
                    max_toks = int(body.get("max_tokens", 24))

                    cached_n = 0
                    if not parent.disable_prefix_cache:
                        for prev in parent.seen_prompts:
                            if joined.startswith(prev):
                                cached_n = max(cached_n, min(prompt_n, len(prev.split())))
                    parent.seen_prompts.append(joined)

                    if SAM_BLEED_SENTINEL in joined:
                        parent.sam_polluted = True

                    if temp > 0.0:
                        parent.seed_calls += 1
                        drift = f" drift_{parent.seed_calls}" if parent.break_seed_determinism else ""
                        reply = f"Sampled deterministic output for seed {seed}{drift}."
                    else:
                        reply = f"Deterministic greedy output for {parent.active_model}."
                        if cached_n > 0 and parent.break_warm_parity and len(msgs) == 1:
                            reply += " WARM_MISMATCH"
                        if parent.inject_sam_bleed and parent.sam_polluted and "Gate 3 Isolation Probe" in joined:
                            reply += f" {SAM_BLEED_SENTINEL}"

                    ctoks = min(max_toks, max(4, len(reply.split())))
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-mock-d7",
                            "object": "chat.completion",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": reply},
                                    "finish_reason": "length",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": prompt_n,
                                "completion_tokens": ctoks,
                                "prompt_tokens_details": {"cached_tokens": cached_n},
                            },
                            "timings": {
                                "prompt_n": prompt_n,
                                "cache_n": cached_n,
                                "predicted_n": ctoks,
                                "prompt_ms": 1.2 if cached_n > 0 else 14.5,
                            },
                        },
                    )
                    return

                self._send_json(404, {"error": "not_found"})

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> _MockStep5bServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)


def run_self_test() -> int:
    """Runs pure-CPU self-tests covering all 4 gates, fault detection, and CLI parsing."""
    t0 = time.perf_counter()

    # 1. Family normalization & CLI parsing
    assert normalize_families("qwen4,muse,nano,flash-next") == ["qwen4", "muse", "nano", "flash-next"]
    assert normalize_families("muse-glimmer,nemochonk,flash_next,qwen4") == ["muse", "nano", "flash-next", "qwen4"]
    try:
        normalize_families("unknown_model")
        raise AssertionError("Expected ValueError for unknown family")
    except ValueError:
        pass

    ap = build_arg_parser()
    parsed = ap.parse_args(["--self-test", "--families", "qwen4,muse", "--max-tokens", "16", "--seed", "99"])
    assert parsed.self_test is True
    assert normalize_families(parsed.families) == ["qwen4", "muse"]
    assert parsed.max_tokens == 16
    assert parsed.seed == 99

    # 2. Happy path: all 4 gates PASS on clean mock server
    with _MockStep5bServer() as srv:
        rep = run_gates_against_url(
            srv.base_url,
            tag="self-test-clean",
            hot_swap_targets=("muse/muse_mini.jane", "qwen4/qwen4_mini_m8.jane"),
        )
        assert rep["passed"] is True, f"Clean mock self-test failed: {rep}"
        assert len(rep["gates"]) == 4

    # 3. Negative Gate 1a: warm parity break detected
    with _MockStep5bServer(break_warm_parity=True) as srv:
        g1 = run_gate1_cold_warm_parity("127.0.0.1", srv.port, tag="neg-g1-diff")
        assert g1.passed is False and "parity mismatch" in g1.summary, f"Expected Gate 1 diff failure: {g1}"

    # 4. Negative Gate 1b: missing warm prefix cache hit detected
    with _MockStep5bServer(disable_prefix_cache=True) as srv:
        g1 = run_gate1_cold_warm_parity("127.0.0.1", srv.port, tag="neg-g1-nocache")
        assert g1.passed is False and "missed prefix cache" in g1.summary, f"Expected Gate 1 cache failure: {g1}"

    # 5. Negative Gate 2: non-deterministic seeded sampling detected
    with _MockStep5bServer(break_seed_determinism=True) as srv:
        g2 = run_gate2_seeded_sampling_invariance("127.0.0.1", srv.port, tag="neg-g2-seed")
        assert g2.passed is False and "Seeded invariance mismatch" in g2.summary, f"Expected Gate 2 failure: {g2}"

    # 6. Negative Gate 3: cross-request SAM bleed detected
    with _MockStep5bServer(inject_sam_bleed=True) as srv:
        g3 = run_gate3_sam_isolation("127.0.0.1", srv.port, tag="neg-g3-bleed")
        assert g3.passed is False and g3.details.get("sentinel_leaked") is True, f"Expected Gate 3 failure: {g3}"

    # 7. Negative Gate 4: steady-state hot-swap VRAM leak detected (> 4.0 MiB)
    with _MockStep5bServer(vram_leak_per_swap_mb=3.5) as srv:
        g4 = run_gate4_hotswap_vram_leak(
            "127.0.0.1",
            srv.port,
            model_a_key="muse/muse_mini.jane",
            model_b_key="qwen4/qwen4_mini_m8.jane",
            vram_drift_limit_mb=4.0,
        )
        assert g4.passed is False and g4.details.get("drift_mb", 0.0) > 4.0, f"Expected Gate 4 leak failure: {g4}"

    elapsed = time.perf_counter() - t0
    print(
        f"[PASS] test_d7_step5b_regression_gates.py --self-test: "
        f"all 4 gates + 5 fault-injection checks + CLI parser verified in {elapsed:.3f}s",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Track D D7 Permanent Step 5b Determinism & Parity Regression Gates"
    )
    ap.add_argument(
        "--server",
        type=Path,
        default=None,
        help="Path to phylotic-server executable for mini-fixture E2E mode",
    )
    ap.add_argument(
        "--url",
        default="",
        help="Attach directly to an already-running phylotic-server URL (runs Gates 1-3 + optional Gate 4)",
    )
    ap.add_argument(
        "--families",
        default=",".join(CANONICAL_FAMILIES),
        help="Comma-separated model families for fixture mode (default: qwen4,muse,nano,flash-next)",
    )
    ap.add_argument(
        "--skip-hot-swap",
        action="store_true",
        help="Skip Gate 4 (2x hot-swap VRAM leak check) in fixture mode",
    )
    ap.add_argument(
        "--hot-swap-targets",
        default="",
        help="Optional 'modelA,modelB' catalog keys to also execute Gate 4 in --url mode",
    )
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Max completion tokens per gate probe (default: {DEFAULT_MAX_TOKENS})",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed for Gate 2 sampled invariance (default: {DEFAULT_SEED})",
    )
    ap.add_argument(
        "--vram-drift-limit-mb",
        type=float,
        default=DEFAULT_VRAM_DRIFT_LIMIT_MB,
        help=f"Max allowed steady-state VRAM drift in MiB across 2x hot-swap (default: {DEFAULT_VRAM_DRIFT_LIMIT_MB})",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to write JSON gate report",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run fast pure-CPU unit self-test with mock HTTP server (pass + fault injection)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.url:
        hs_targets: tuple[str, str] | None = None
        if args.hot_swap_targets.strip():
            parts = [p.strip() for p in args.hot_swap_targets.split(",") if p.strip()]
            if len(parts) != 2:
                ap.error("--hot-swap-targets expects exactly two comma-separated catalog keys: modelA,modelB")
            hs_targets = (parts[0], parts[1])
        run_nonce = f"{int(time.time() * 1000) & 0xFFFFFF:06x}"
        report = run_gates_against_url(
            args.url,
            tag=f"live-url-{run_nonce}",
            max_tokens=args.max_tokens,
            seed=args.seed,
            hot_swap_targets=hs_targets,
            vram_drift_limit_mb=args.vram_drift_limit_mb,
        )
        for g in report["gates"]:
            tag_s = "PASS" if g["passed"] else "FAIL"
            print(f"  [{tag_s}] {g['gate']}: {g['summary']}", flush=True)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if report["passed"]:
            print("[ALL STEP 5B GATES PASSED] live URL verification 100% GREEN!", flush=True)
            return 0
        print("[FAIL] One or more Step 5b gates failed against live URL.", file=sys.stderr, flush=True)
        return 1

    if args.server is None:
        ap.error("Provide --server <phylotic-server>, --url <http://...>, or --self-test")
    if not args.server.is_file():
        print(f"[FAIL] Server executable not found: {args.server}", file=sys.stderr, flush=True)
        return 2

    families = normalize_families(args.families)
    report = run_fixture_e2e_suite(
        args.server,
        families=families,
        run_hot_swap=not args.skip_hot_swap,
        max_tokens=args.max_tokens,
        seed=args.seed,
        vram_drift_limit_mb=args.vram_drift_limit_mb,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if report["passed"]:
        print(
            f"[ALL STEP 5B GATES PASSED] D7 regression suite 100% GREEN "
            f"(families={','.join(families)}, elapsed={report['elapsed_s']:.2f}s)!",
            flush=True,
        )
        return 0

    print("[FAIL] One or more D7 Step 5b regression gates failed.", file=sys.stderr, flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
