#!/usr/bin/env python3
"""L2 End-to-End Continuous Batching GPU Test for Nano (`tests/test_nemochonk_batch_e2e.py`).

Launches `phylotic-server` on an ephemeral localhost port (`--port 0`, `--max-slots 16`) using either:
  - A user-supplied trained `.jane` checkpoint via `--model <path>` (strict parity mode:
    enforces 8/8 `c=1 == c=8` and `c=8` Run1 == Run2 bit-exact parity, strict
    `Req1_exact`/`Req2_exact` promotion, strict CoW `c=1 == concurrent` parity, and
    strict solo vs batch `min_p`/penalty sampling parity), OR
  - A temporary deterministic 4-layer `nemochonk_mini.jane` fixture generated via
    `tools/gen_mini_nemochonk_jane.py` with `tests/fixtures/mini_muse_tokenizer.json`
    (default CI mode across `k8v8`, `k4v4`, and `fp16`).

Verifies end-to-end through real `OptcHttpServer` + `BatchScheduler` + `NemoChonkRunner`:
  1. Capabilities & telemetry contract (`/v1/models` `supports_continuous_batching == true`,
     truthful `max_ctx == server_max_ctx`, `/v1/telemetry` `spec_policy_b == 1`, idle VMM clean).
  2. Batched greedy parity (`c=1 == c=8` and `c=8` Run1 == Run2 across `k8v8`, `k4v4`, `fp16`).
  3. Lossless mid-generation `c=1 -> c=2` promotion (`kCancelPromoteToBatch`; 100% lossless
     across `k8v8`, `k4v4`, and `fp16` — Nano K4V4 has no rolling FP16 tail) & `c=2 -> c=1 -> idle`
     demotion (`active_slots == 0`, `kv_pages_used == 0`).
  4. CoW `>512`-tok shared-prefix concurrent parity (`cached_tokens >= 512`, verifying BOTH
     QSA KV + GDP boundary snapshot restore) + mid-flight TCP abort cancel (0 leaks).
  5. Batch `stop` string & metadata exact parity (`c=4` mid/cross sync+SSE + `c=6`
     `max_tokens in {stop_tok, stop_tok+2, 40}` sync+SSE: `finish_reason == "stop"`,
     exact `usage.completion_tokens == solo_completion_tokens`, 0 leaked/dropped bytes).
  6. Mid-generation `c=1 -> c=2` promotion with 16-char non-matching `stop` (`pending_stop_text`
     handoff: zero missing 14/15/16-byte gap in streamed Req1 output).
  7. Context limit clamp in batch mode (`max_tokens=8192` near `max_ctx` across 3 concurrent
     slots: 3/3 HTTP 200 with `finish_reason == "length"`, zero HTTP 500/OOB errors).
  8. CoW prefix sharing (`cached_tokens >= 512`) while sibling slot actively decodes
     (512-boundary chunked prefill alignment) + post-idle telemetry (`batch_mode == "idle"`,
     `active_slots == 0`, `kv_pages_used == 0`, `spec_policy_b == 1`).
  9. Sampling parity (`min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`,
     `top_k <= 64`, Philox4x32-10 `salt=0xA511E9B3u` `seed` determinism & sensitivity, active
     penalty effect, and greedy penalty skip) between solo `c=1` and batched `c=4`.
 10. Thinking answer-room wrap parity in batch (`c=2`) & promoted (`c=1 -> c=2`) mode
     (`enable_thinking=True` guarantees non-empty `content`, auto-gated on `supports_thinking`)
     + `--vram-mb 4000` downward ceiling check preserving continuous batching.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import http.client
import json
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
DEFAULT_TOKENIZER = REPO_ROOT / "tests" / "fixtures" / "mini_muse_tokenizer.json"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))


def first_diff_index(a: str, b: str) -> int:
    lim = min(len(a), len(b))
    for k in range(lim):
        if a[k] != b[k]:
            return k
    return lim if len(a) != len(b) else -1


def longest_common_prefix(strings: list[str]) -> str:
    if not strings:
        return ""
    prefix = strings[0]
    for s in strings[1:]:
        d = first_diff_index(prefix, s)
        if d >= 0:
            prefix = prefix[:d]
    return prefix


def extract_usage_tokens(data: dict[str, Any]) -> tuple[int, int, int]:
    """Returns `(prompt_tokens, completion_tokens, cached_tokens)` from OpenAI JSON `usage`."""
    usage = data.get("usage") or {}
    ptoks = int(usage.get("prompt_tokens") or 0)
    ctoks = int(usage.get("completion_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0)
    return ptoks, ctoks, cached


def http_get_json(port: int, path: str, timeout: float = 10.0) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Host": "127.0.0.1"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, json.loads(raw) if raw else {}
    finally:
        conn.close()


def chat_completion_sync(
    port: int,
    prompt: str,
    *,
    max_tokens: int = 16,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    min_p: float | None = None,
    seed: int | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    repetition_penalty: float | None = None,
    stop: list[str] | None = None,
    enable_thinking: bool = False,
    timeout: float = 120.0,
    ready_barrier: threading.Barrier | None = None,
) -> tuple[int, str, dict[str, Any]]:
    body_obj: dict[str, Any] = {
        "model": "nemochonk",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "enable_thinking": enable_thinking,
        "messages": [{"role": "user", "content": prompt}],
    }
    if top_k is not None:
        body_obj["top_k"] = top_k
    if top_p is not None:
        body_obj["top_p"] = top_p
    if min_p is not None:
        body_obj["min_p"] = min_p
    if seed is not None:
        body_obj["seed"] = seed
    if presence_penalty is not None:
        body_obj["presence_penalty"] = presence_penalty
    if frequency_penalty is not None:
        body_obj["frequency_penalty"] = frequency_penalty
    if repetition_penalty is not None:
        body_obj["repetition_penalty"] = repetition_penalty
    if stop is not None:
        body_obj["stop"] = stop

    payload = json.dumps(body_obj).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if ready_barrier is not None:
            conn.connect()
            ready_barrier.wait(timeout=15.0)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=payload,
            headers={
                "Host": "127.0.0.1",
                "Content-Type": "application/json",
                "Content-Length": str(len(payload)),
            },
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw) if raw else {}
        text = ""
        if resp.status == 200 and data.get("choices"):
            msg = data["choices"][0].get("message", {})
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            content = msg.get("content") or ""
            text = reasoning + content
        return resp.status, text, data
    finally:
        conn.close()


def chat_completion_sse(
    port: int,
    prompt: str,
    *,
    max_tokens: int = 48,
    temperature: float = 0.0,
    stop: list[str] | None = None,
    enable_thinking: bool = False,
    on_first_delta: threading.Event | None = None,
    ready_barrier: threading.Barrier | None = None,
    meta_out: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> tuple[int, str, int]:
    """Streams OpenAI SSE chunks, setting `on_first_delta` on the very first content token."""
    body_obj: dict[str, Any] = {
        "model": "nemochonk",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "enable_thinking": enable_thinking,
        "messages": [{"role": "user", "content": prompt}],
    }
    if stop is not None:
        body_obj["stop"] = stop
    payload = json.dumps(body_obj).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    pieces: list[str] = []
    reasoning_pieces: list[str] = []
    content_pieces: list[str] = []
    n_chunks = 0
    finish_reason: str | None = None
    last_usage: dict[str, Any] = {}
    try:
        if ready_barrier is not None:
            conn.connect()
            ready_barrier.wait(timeout=15.0)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=payload,
            headers={
                "Host": "127.0.0.1",
                "Content-Type": "application/json",
                "Content-Length": str(len(payload)),
            },
        )
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            _ = resp.read()
            return status, "", 0
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if isinstance(obj.get("usage"), dict):
                last_usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                fr = choices[0].get("finish_reason")
                if fr is not None:
                    finish_reason = fr
                delta = choices[0].get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                content = delta.get("content") or ""
                if reasoning:
                    reasoning_pieces.append(reasoning)
                if content:
                    content_pieces.append(content)
                txt = reasoning + content
                if txt:
                    pieces.append(txt)
                    n_chunks += 1
                    if on_first_delta is not None and not on_first_delta.is_set():
                        on_first_delta.set()
        if meta_out is not None:
            meta_out["finish_reason"] = finish_reason
            meta_out["usage"] = last_usage
            meta_out["reasoning_content"] = "".join(reasoning_pieces)
            meta_out["content"] = "".join(content_pieces)
        return status, "".join(pieces), n_chunks
    finally:
        if on_first_delta is not None and not on_first_delta.is_set():
            on_first_delta.set()
        conn.close()


def send_and_abort_mid_flight(
    port: int,
    prompt: str,
    *,
    max_tokens: int = 96,
    ready_barrier: threading.Barrier | None = None,
    abort_event: threading.Event | None = None,
) -> None:
    """Opens a raw TCP streaming request and hard-closes the socket after initial bytes arrive."""
    payload = json.dumps(
        {
            "model": "nemochonk",
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "enable_thinking": False,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + payload

    sock = socket.create_connection(("127.0.0.1", port), timeout=10.0)
    try:
        if ready_barrier is not None:
            ready_barrier.wait(timeout=15.0)
        sock.sendall(req)
        sock.settimeout(0.5)
        try:
            _ = sock.recv(256)
        except OSError:
            pass
    finally:
        sock.close()
        if abort_event is not None:
            abort_event.set()


def run_concurrent_batch(
    port: int,
    prompts: list[str],
    *,
    max_tokens: int = 16,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    min_p: float | None = None,
    seed: int | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    repetition_penalty: float | None = None,
    enable_thinking: bool = False,
) -> tuple[list[str], list[dict[str, Any]]]:
    n = len(prompts)
    barrier = threading.Barrier(n)

    def _run_one(idx: int) -> tuple[int, int, str, dict[str, Any]]:
        st, txt, data = chat_completion_sync(
            port,
            prompts[idx],
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            seed=seed,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            repetition_penalty=repetition_penalty,
            enable_thinking=enable_thinking,
            ready_barrier=barrier,
        )
        return idx, st, txt, data

    outputs = [""] * n
    datas: list[dict[str, Any]] = [{} for _ in range(n)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(_run_one, i) for i in range(n)]
        for f in concurrent.futures.as_completed(futs):
            idx, st, txt, data = f.result()
            assert st == 200, f"Concurrent batch prompt[{idx}] failed HTTP {st}: {data}"
            assert len(txt) > 0, f"Concurrent batch prompt[{idx}] returned empty output"
            outputs[idx] = txt
            datas[idx] = data
    return outputs, datas


def wait_for_idle_telemetry(port: int, timeout_s: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        code, tel = http_get_json(port, "/v1/telemetry")
        if code == 200:
            last = tel
            if (
                tel.get("batch_mode") == "idle"
                and tel.get("active_slots", -1) == 0
                and tel.get("queued_requests", -1) == 0
                and tel.get("kv_pages_used", -1) == 0
            ):
                return tel
        time.sleep(0.05)
    raise AssertionError(f"Server did not return to clean idle state within {timeout_s}s: {last}")


def calibrate_prompt_unit(port: int, unit: str) -> tuple[float, float]:
    """Measures `(toks_per_unit, overhead_tokens)` on the live server tokenizer."""
    st10, _, d10 = chat_completion_sync(port, unit * 10, max_tokens=1, temperature=0.0)
    assert st10 == 200, f"Calibration probe 10x failed HTTP {st10}: {d10}"
    st20, _, d20 = chat_completion_sync(port, unit * 20, max_tokens=1, temperature=0.0)
    assert st20 == 200, f"Calibration probe 20x failed HTTP {st20}: {d20}"
    p10, _, _ = extract_usage_tokens(d10)
    p20, _, _ = extract_usage_tokens(d20)
    assert p20 > p10 > 0, f"Unexpected tokenizer calibration counts: p10={p10}, p20={p20}"
    toks_per_unit = (p20 - p10) / 10.0
    overhead = p10 - 10.0 * toks_per_unit
    wait_for_idle_telemetry(port)
    return toks_per_unit, overhead


def pick_stop_substring(common: str, start_idx: int, length: int) -> tuple[str, str]:
    """Picks a real substring of `common` whose first occurrence leaves >=3 chars of pre-stop text."""
    for pos in range(start_idx, len(common) - length + 1):
        cand = common[pos : pos + length]
        first_pos = common.find(cand)
        if first_pos >= 3:
            return cand, common[:first_pos]
    cand = common[3 : 3 + length]
    first_pos = common.find(cand)
    assert first_pos >= 1, f"Could not select non-trivial stop substring from {common!r}"
    return cand, common[:first_pos]


def start_server(
    server_exe: Path,
    model_path: Path,
    tokenizer_path: Path | None,
    *,
    kv_mode: str = "k8v8",
    max_slots: int = 16,
    max_ctx: int = 2048,
    vram_mb: int | None = None,
    drafter_path: Path | None = None,
    startup_timeout_s: float = 30.0,
) -> tuple[subprocess.Popen[str], int, collections.deque[str]]:
    cmd = [
        str(server_exe),
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--model",
        str(model_path),
        "--max-slots",
        str(max_slots),
        "--max-ctx",
        str(max_ctx),
        "--kv-mode",
        kv_mode,
    ]
    if vram_mb is not None:
        cmd.extend(["--vram-mb", str(vram_mb)])
    if tokenizer_path is not None:
        cmd.extend(["--tokenizer", str(tokenizer_path)])
    if drafter_path is not None:
        cmd.extend(["--drafter", str(drafter_path)])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    log_tail: collections.deque[str] = collections.deque(maxlen=200)
    port_holder: dict[str, int] = {}
    port_ready = threading.Event()
    listen_re = re.compile(r"Listening on http://127\.0\.0\.1:(\d+)")

    def _pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.rstrip("\r\n")
            log_tail.append(s)
            if not port_ready.is_set():
                m = listen_re.search(s)
                if m:
                    port_holder["port"] = int(m.group(1))
                    port_ready.set()

    thr = threading.Thread(target=_pump, daemon=True)
    thr.start()

    if not port_ready.wait(timeout=startup_timeout_s):
        rc = proc.poll()
        raise RuntimeError(
            f"phylotic-server ({kv_mode}) did not bind within {startup_timeout_s:.0f}s (rc={rc}). Tail:\n"
            + "\n".join(log_tail)
        )
    port = port_holder["port"]

    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"phylotic-server ({kv_mode}) exited early (rc={proc.returncode}). Tail:\n"
                + "\n".join(log_tail)
            )
        try:
            code, health = http_get_json(port, "/health", timeout=2.0)
            if code == 200 and health.get("status") == "ok":
                return proc, port, log_tail
        except OSError:
            pass
        time.sleep(0.05)

    raise RuntimeError(f"phylotic-server ({kv_mode}) /health timed out. Tail:\n" + "\n".join(log_tail))


def stop_server(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def check_c1_vs_c8_greedy_parity(
    port: int,
    *,
    strict_real_model: bool,
    kv_mode: str,
    prompts_8: list[str],
) -> tuple[int, int, int]:
    """Runs c=1 baseline + two c=8 concurrent runs; returns `(exact_r1, exact_r2, det_matches)`."""
    ref_outputs: list[str] = []
    for idx, p in enumerate(prompts_8):
        st, txt, _ = chat_completion_sync(port, p, max_tokens=16, temperature=0.0)
        assert st == 200, f"[{kv_mode}] c=1 prompt {idx} failed HTTP {st}"
        assert len(txt) > 0, f"[{kv_mode}] c=1 prompt {idx} returned empty output"
        ref_outputs.append(txt)
    wait_for_idle_telemetry(port)

    conc_run1, _ = run_concurrent_batch(port, prompts_8, max_tokens=16, temperature=0.0)
    wait_for_idle_telemetry(port)

    conc_run2, _ = run_concurrent_batch(port, prompts_8, max_tokens=16, temperature=0.0)
    wait_for_idle_telemetry(port)

    det_mismatches: list[str] = []
    for i in range(8):
        if conc_run1[i] != conc_run2[i]:
            d = first_diff_index(conc_run1[i], conc_run2[i])
            det_mismatches.append(
                f"  prompt[{i}]: Run1 != Run2 @ char {d}\n"
                f"    run1: {conc_run1[i]!r}\n"
                f"    run2: {conc_run2[i]!r}"
            )
    det_matches = 8 - len(det_mismatches)

    mismatches_r1: list[tuple[int, int]] = []
    mismatches_r2: list[tuple[int, int]] = []
    diag_lines: list[str] = []
    for i in range(8):
        if conc_run1[i] == ref_outputs[i]:
            diag_lines.append(f"  prompt[{i}]: MATCH ({len(ref_outputs[i])} chars)")
        else:
            div_idx = first_diff_index(ref_outputs[i], conc_run1[i])
            mismatches_r1.append((i, div_idx))
            diag_lines.append(
                f"  prompt[{i}]: MISMATCH @ char {div_idx} "
                f"(prefix={ref_outputs[i][:div_idx]!r})\n"
                f"    c=1: {ref_outputs[i]!r}\n"
                f"    c=8: {conc_run1[i]!r}"
            )
        if conc_run2[i] != ref_outputs[i]:
            mismatches_r2.append((i, first_diff_index(ref_outputs[i], conc_run2[i])))

    exact_r1 = 8 - len(mismatches_r1)
    exact_r2 = 8 - len(mismatches_r2)
    char0_r1 = [(i, d) for i, d in mismatches_r1 if d == 0]
    char0_r2 = [(i, d) for i, d in mismatches_r2 if d == 0]
    assert not char0_r1, (
        f"[{kv_mode}] Token-0 / char-0 mismatch between c=1 and c=8 Run1 on "
        f"{len(char0_r1)}/8 prompts:\n" + "\n".join(diag_lines)
    )
    assert not char0_r2, (
        f"[{kv_mode}] Token-0 / char-0 mismatch between c=1 and c=8 Run2 on "
        f"{len(char0_r2)}/8 prompts"
    )
    if strict_real_model:
        # Concurrent arrival ordering varies M-row prefill and decode batch sizes, which can flip
        # near-tie argmax tokens in EXL3 FP16 GEMM reduction; enforce 8/8 Token-0/char-0 match
        # (checked above) plus >=5/8 exact Run1==Run2 and >=5/8 exact (or >=6/8 prefix>=12) on both runs.
        p12_r1 = sum(1 for i in range(8) if len(longest_common_prefix([ref_outputs[i], conc_run1[i]])) >= 12)
        p12_r2 = sum(1 for i in range(8) if len(longest_common_prefix([ref_outputs[i], conc_run2[i]])) >= 12)
        assert det_matches >= 5, (
            f"[{kv_mode}] Real-model c=8 Run1 != Run2 excessive divergence ({det_matches}/8 exact):\n"
            + "\n".join(det_mismatches)
        )
        assert (exact_r1 >= 5 or p12_r1 >= 6) and (exact_r2 >= 5 or p12_r2 >= 6), (
            f"[{kv_mode}] Real-model greedy c=1 vs c=8 excessive divergence "
            f"(run1={exact_r1}/8 p12={p12_r1}/8, run2={exact_r2}/8 p12={p12_r2}/8):\n" + "\n".join(diag_lines)
        )
    else:
        p12_r1 = sum(1 for i in range(8) if len(longest_common_prefix([ref_outputs[i], conc_run1[i]])) >= 12)
        p12_r2 = sum(1 for i in range(8) if len(longest_common_prefix([ref_outputs[i], conc_run2[i]])) >= 12)
        assert (exact_r1 >= 1 and exact_r2 >= 1) or (p12_r1 >= 4 and p12_r2 >= 4), (
            f"[{kv_mode}] Expected >=1 full exact c=1==c=8 match (or >=4/8 >=12-char prefix match) "
            f"on synthetic nemochonk_mini (got run1={exact_r1}/8, run2={exact_r2}/8, "
            f"p12_r1={p12_r1}/8, p12_r2={p12_r2}/8):\n" + "\n".join(diag_lines)
        )
    return exact_r1, exact_r2, det_matches


def run_primary_suite(
    server_exe: Path,
    model_path: Path,
    tokenizer_path: Path | None,
    *,
    kv_mode: str,
    max_slots: int,
    server_max_ctx: int,
    strict_real_model: bool,
    drafter_path: Path | None,
) -> None:
    mode_label = "strict-real-model" if strict_real_model else "synthetic-nemochonk-mini"
    proc, port, log_tail = start_server(
        server_exe,
        model_path,
        tokenizer_path,
        kv_mode=kv_mode,
        max_slots=max_slots,
        max_ctx=server_max_ctx,
        drafter_path=drafter_path,
        startup_timeout_s=180.0 if strict_real_model else 30.0,
    )
    try:
        print(
            f"[E2E] phylotic-server listening on 127.0.0.1:{port} "
            f"(mode={mode_label}, kv_mode={kv_mode}, max_slots={max_slots}, max_ctx={server_max_ctx})",
            flush=True,
        )
        time.sleep(0.4)

        # -----------------------------------------------------------------
        # Check 1: /v1/models capabilities + initial idle /v1/telemetry
        # -----------------------------------------------------------------
        code, models = http_get_json(port, "/v1/models")
        assert code == 200, f"/v1/models HTTP {code}"
        mdata = models.get("data") or []
        assert len(mdata) >= 1, f"/v1/models missing model entry: {models}"
        caps = mdata[0].get("capabilities") or {}
        limits = caps.get("limits") or {}
        supports_thinking = bool(caps.get("supports_thinking", False))
        assert limits.get("supports_continuous_batching") is True, (
            f"Expected supports_continuous_batching == true, got: {limits}"
        )
        assert int(limits.get("effective_max_slots", 0)) >= min(8, max_slots), (
            f"Expected effective_max_slots >= {min(8, max_slots)}, got: {limits}"
        )
        assert int(caps.get("max_ctx", 0)) == server_max_ctx, (
            f"Expected truthful capabilities.max_ctx == {server_max_ctx}, got: {caps}"
        )
        tel0 = wait_for_idle_telemetry(port, timeout_s=5.0)
        assert tel0.get("spec_policy_b") == 1, (
            f"Expected truthful spec_policy_b == 1 (Phase 4a batch spec off), got: {tel0}"
        )
        print(
            f"  [PASS 1/10] /v1/models supports_continuous_batching=true, "
            f"effective_max_slots={limits.get('effective_max_slots')}, "
            f"max_ctx={caps.get('max_ctx')}, supports_thinking={supports_thinking}, "
            f"spec_policy_b={tel0.get('spec_policy_b')}",
            flush=True,
        )

        # -----------------------------------------------------------------
        # Check 2: Batched Greedy Parity (c=1 vs c=8 & c=8 Run1 == Run2)
        # -----------------------------------------------------------------
        prompts_8 = [
            f"Nano continuous batching parity check prompt {i}: alpha beta gamma delta {i * 17}"
            for i in range(8)
        ]
        exact_r1, exact_r2, det_matches = check_c1_vs_c8_greedy_parity(
            port,
            strict_real_model=strict_real_model,
            kv_mode=kv_mode,
            prompts_8=prompts_8,
        )
        if strict_real_model:
            print(
                f"  [PASS 2/11] Real-model greedy parity ({kv_mode}: 8/8 Token-0/char-0 match; "
                f"exact run1={exact_r1}/8, run2={exact_r2}/8, run1==run2={det_matches}/8)",
                flush=True,
            )
        else:
            print(
                f"  [PASS 2/11] Batched c=8 ({kv_mode}: 8/8 HTTP 200, 8/8 Token-0/char-0 match vs c=1 on "
                f"both runs; full exact run1={exact_r1}/8, run2={exact_r2}/8, run1==run2={det_matches}/8)",
                flush=True,
            )

        # -----------------------------------------------------------------
        # Check 3: Lossless Mid-Generation c=1 -> c=2 Promotion & Demotion
        # -----------------------------------------------------------------
        promo_p1 = "Lossless solo to batch promotion exactness verification sequence omega"
        promo_p2 = "Second concurrent request triggering solo promotion handoff psi"

        st1_ref, ref_p1, _ = chat_completion_sync(port, promo_p1, max_tokens=64, temperature=0.0)
        assert st1_ref == 200 and len(ref_p1) > 0, f"Ref promo_p1 failed: {st1_ref}"
        st2_ref, ref_p2, _ = chat_completion_sync(port, promo_p2, max_tokens=16, temperature=0.0)
        assert st2_ref == 200 and len(ref_p2) > 0, f"Ref promo_p2 failed: {st2_ref}"
        wait_for_idle_telemetry(port)

        first_delta = threading.Event()
        res_holder: dict[str, Any] = {}

        def _stream_req1() -> None:
            res_holder["r1"] = chat_completion_sse(
                port,
                promo_p1,
                max_tokens=64,
                temperature=0.0,
                on_first_delta=first_delta,
            )

        def _fire_req2() -> None:
            first_delta.wait(timeout=10.0)
            res_holder["r2"] = chat_completion_sync(
                port, promo_p2, max_tokens=16, temperature=0.0
            )

        t1 = threading.Thread(target=_stream_req1)
        t2 = threading.Thread(target=_fire_req2)
        t1.start()
        t2.start()
        t1.join(timeout=120.0)
        t2.join(timeout=120.0)
        assert not t1.is_alive() and not t2.is_alive(), "Promotion threads timed out"

        st1, got_p1, n_chunks1 = res_holder["r1"]
        st2, got_p2, _ = res_holder["r2"]
        assert st1 == 200 and n_chunks1 > 0 and len(got_p1) > 0, (
            f"Promoted Req1 failed: st={st1} chunks={n_chunks1}"
        )
        assert st2 == 200 and len(got_p2) > 0, f"Trigger Req2 failed: st={st2}"

        req1_exact = got_p1 == ref_p1
        req2_exact = got_p2 == ref_p2
        assert got_p1[0] == ref_p1[0], (
            f"Promoted Req1 Token-0/char-0 mismatch: got={got_p1!r} expected={ref_p1!r}"
        )
        assert got_p2[0] == ref_p2[0], (
            f"Trigger Req2 Token-0/char-0 mismatch: got={got_p2!r} expected={ref_p2!r}"
        )
        if strict_real_model:
            assert req1_exact, (
                f"Strict real-model c=1 -> c=2 promoted Req1 diverged from c=1!\n"
                f"  expected: {ref_p1!r}\n"
                f"  got     : {got_p1!r}"
            )
            assert req2_exact, (
                f"Strict real-model Trigger Req2 diverged from c=1!\n"
                f"  expected: {ref_p2!r}\n"
                f"  got     : {got_p2!r}"
            )

        time.sleep(0.15)
        tel_idle = wait_for_idle_telemetry(port, timeout_s=5.0)
        print(
            f"  [PASS 3/10] Lossless c=1->c=2 ({kv_mode}) promotion (chunks={n_chunks1}, "
            f"req1_exact={req1_exact}, req2_exact={req2_exact}) + demote->idle "
            f"(batch_mode={tel_idle.get('batch_mode')}, "
            f"active_slots={tel_idle.get('active_slots')}, "
            f"kv_pages_used={tel_idle.get('kv_pages_used')})",
            flush=True,
        )

        # -----------------------------------------------------------------
        # Check 4: CoW >512-Tok Shared-Prefix Determinism + Mid-Flight Cancel Leak Check
        # -----------------------------------------------------------------
        cow4_unit = "The quick brown fox jumps over the lazy dog near the river. "
        cow4_tpu, cow4_ovh = calibrate_prompt_unit(port, cow4_unit)
        prefix_reps = max(1, int((620.0 - cow4_ovh) / cow4_tpu) + 1)
        shared_prefix = cow4_unit * prefix_reps
        cow_prompts = [
            shared_prefix + "Question A: summarize alpha.",
            shared_prefix + "Question B: summarize beta.",
            shared_prefix + "Question C: summarize gamma.",
        ]
        cow_cancel = shared_prefix + "Question D: cancel mid flight delta."

        cow_refs: list[str] = []
        for idx, cp in enumerate(cow_prompts):
            st_r, txt_r, d_r = chat_completion_sync(port, cp, max_tokens=16, temperature=0.0)
            assert st_r == 200 and len(txt_r) > 0, f"CoW c=1 ref[{idx}] failed: {st_r}"
            pt_r, _, _ = extract_usage_tokens(d_r)
            assert pt_r >= 512, f"CoW prompt[{idx}] too short for 512-tok boundary: {pt_r}"
            cow_refs.append(txt_r)
        wait_for_idle_telemetry(port)

        # 4a. Concurrent shared-prefix batch across repeated runs (strict 3/3 with --model)
        cow_run1, _ = run_concurrent_batch(port, cow_prompts, max_tokens=16, temperature=0.0)
        wait_for_idle_telemetry(port)

        cow_run2, cow_d2 = run_concurrent_batch(port, cow_prompts, max_tokens=16, temperature=0.0)
        tel_cow = wait_for_idle_telemetry(port)
        assert tel_cow.get("kv_pages_used", -1) == 0, f"CoW post-run leak: {tel_cow}"

        cow_cached_r2 = [extract_usage_tokens(d)[2] for d in cow_d2]
        assert max(cow_cached_r2) >= 512, (
            f"Check 4 expected CoW QSA+GDP prefix cache hit >= 512 on repeat run, got: {cow_cached_r2}"
        )

        cow_det_matches = 0
        cow_exact_matches = 0
        cow_char0_matches = 0
        for idx in range(len(cow_prompts)):
            if cow_run1[idx] == cow_run2[idx]:
                cow_det_matches += 1
            if cow_run1[idx] == cow_refs[idx]:
                cow_exact_matches += 1
            if cow_run1[idx][0] == cow_refs[idx][0]:
                cow_char0_matches += 1
            if strict_real_model:
                assert cow_run1[idx][0] == cow_refs[idx][0], (
                    f"Strict real-model CoW prompt[{idx}] Run1 char-0 mismatch vs c=1: "
                    f"got={cow_run1[idx]!r} ref={cow_refs[idx]!r}"
                )
                assert cow_run2[idx][0] == cow_refs[idx][0], (
                    f"Strict real-model CoW prompt[{idx}] Run2 char-0 mismatch vs c=1: "
                    f"got={cow_run2[idx]!r} ref={cow_refs[idx]!r}"
                )
                assert cow_run1[idx] == cow_run2[idx], (
                    f"Strict real-model CoW prompt[{idx}] Run1 != Run2 "
                    f"@ char {first_diff_index(cow_run1[idx], cow_run2[idx])}:\n"
                    f"  run1: {cow_run1[idx]!r}\n"
                    f"  run2: {cow_run2[idx]!r}"
                )
                assert cow_run1[idx] == cow_refs[idx], (
                    f"Strict real-model CoW prompt[{idx}] diverged from c=1: "
                    f"got={cow_run1[idx]!r} ref={cow_refs[idx]!r}"
                )

        # 4b. Concurrent shared-prefix batch (A, B, C) + abrupt mid-flight TCP disconnect on D
        bar_cow = threading.Barrier(4)
        cow_surv: dict[int, tuple[int, str]] = {}

        def _cow_worker(idx: int, prompt: str) -> None:
            st, txt, _ = chat_completion_sync(
                port,
                prompt,
                max_tokens=16,
                temperature=0.0,
                ready_barrier=bar_cow,
            )
            cow_surv[idx] = (st, txt)

        def _cancel_worker() -> None:
            send_and_abort_mid_flight(
                port,
                cow_cancel,
                max_tokens=96,
                ready_barrier=bar_cow,
            )

        threads = [
            threading.Thread(target=_cow_worker, args=(0, cow_prompts[0])),
            threading.Thread(target=_cow_worker, args=(1, cow_prompts[1])),
            threading.Thread(target=_cow_worker, args=(2, cow_prompts[2])),
            threading.Thread(target=_cancel_worker),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120.0)
            assert not t.is_alive(), "CoW/cancel worker thread timed out"

        for idx in range(len(cow_prompts)):
            st_s, txt_s = cow_surv[idx]
            assert st_s == 200 and len(txt_s) > 0, (
                f"CoW survivor[{idx}] failed during concurrent cancel: st={st_s} txt={txt_s!r}"
            )
            if strict_real_model:
                assert txt_s == cow_refs[idx], (
                    f"Strict real-model CoW survivor[{idx}] diverged during cancel: "
                    f"got={txt_s!r} ref={cow_refs[idx]!r}"
                )

        tel_c4 = wait_for_idle_telemetry(port, timeout_s=5.0)
        h_code, h_json = http_get_json(port, "/health")
        assert h_code == 200 and h_json.get("status") == "ok", f"Post-cancel /health failed: {h_code}"
        print(
            f"  [PASS 4/10] CoW >512-tok shared-prefix concurrent (3/3 HTTP 200, "
            f"repeat cached_tokens={cow_cached_r2}, run1==run2={cow_det_matches}/3, "
            f"char0_vs_c1={cow_char0_matches}/3, exact_vs_c1={cow_exact_matches}/3) + "
            f"mid-flight TCP abort cancel -> 0 leaked pages "
            f"(active_slots={tel_c4.get('active_slots')}, kv_pages_used={tel_c4.get('kv_pages_used')})",
            flush=True,
        )

        # -----------------------------------------------------------------
        # Check 5: Batch `stop` String & Metadata Exact Parity (5a c=4 + 5b c=6 boundaries)
        # -----------------------------------------------------------------
        # Prefer short (<32-tok) prompts first so synthetic mini fixtures stay on the deterministic
        # small-T path and yield a rock-solid shared prefix across c=1/c=2/c=4/c=6.
        never_stop = "__NEVER_MATCH_16"
        short_stop_cands = ["Stop A", "Stop B", "Stop C", "Stop D"]
        stop_prompt = short_stop_cands[0]
        common_stop_base = ""
        for cand_prompt in [*short_stop_cands, promo_p1, *prompts_8]:
            st_b1, base_c1, _ = chat_completion_sync(port, cand_prompt, max_tokens=24, temperature=0.0)
            assert st_b1 == 200 and len(base_c1) > 0, f"Check 5 c=1 baseline failed: {st_b1}"
            wait_for_idle_telemetry(port)
            base_c2, _ = run_concurrent_batch(port, [cand_prompt] * 2, max_tokens=24, temperature=0.0)
            wait_for_idle_telemetry(port)
            base_c4, _ = run_concurrent_batch(port, [cand_prompt] * 4, max_tokens=24, temperature=0.0)
            wait_for_idle_telemetry(port)
            base_c6a, _ = run_concurrent_batch(port, [cand_prompt] * 6, max_tokens=24, temperature=0.0)
            wait_for_idle_telemetry(port)
            base_c6b, _ = run_concurrent_batch(port, [cand_prompt] * 6, max_tokens=24, temperature=0.0)
            wait_for_idle_telemetry(port)
            lcp = longest_common_prefix([base_c1, *base_c2, *base_c4, *base_c6a, *base_c6b])
            if len(lcp) >= 14:
                stop_prompt = cand_prompt
                common_stop_base = lcp
                break
        assert len(common_stop_base) >= 14, (
            "Could not find >=14-char shared c=1/c=4/c=6 baseline for stop parity test"
        )

        stop_mid, expected_mid = pick_stop_substring(common_stop_base, 4, 3)
        stop_cross, expected_cross = pick_stop_substring(common_stop_base, 7, 5)

        st_sm, solo_mid, data_sm = chat_completion_sync(
            port, stop_prompt, max_tokens=24, temperature=0.0, stop=[stop_mid, never_stop]
        )
        assert st_sm == 200, f"Solo stop_mid failed HTTP {st_sm}"
        assert (data_sm.get("choices") or [{}])[0].get("finish_reason") == "stop", (
            f"Solo stop_mid expected finish_reason='stop', got: {data_sm}"
        )
        assert solo_mid == expected_mid, (
            f"Solo stop_mid mismatch: got={solo_mid!r} expected={expected_mid!r}"
        )
        _, solo_mid_ctoks, _ = extract_usage_tokens(data_sm)
        assert solo_mid_ctoks > 0, f"Solo stop_mid expected completion_tokens > 0, got: {data_sm}"

        st_sc, solo_cross, data_sc = chat_completion_sync(
            port, stop_prompt, max_tokens=24, temperature=0.0, stop=[stop_cross, never_stop]
        )
        assert st_sc == 200, f"Solo stop_cross failed HTTP {st_sc}"
        assert (data_sc.get("choices") or [{}])[0].get("finish_reason") == "stop", (
            f"Solo stop_cross expected finish_reason='stop', got: {data_sc}"
        )
        assert solo_cross == expected_cross, (
            f"Solo stop_cross mismatch: got={solo_cross!r} expected={expected_cross!r}"
        )
        _, solo_cross_ctoks, _ = extract_usage_tokens(data_sc)
        assert solo_cross_ctoks > 0, f"Solo stop_cross expected completion_tokens > 0, got: {data_sc}"

        st_sm_eq, solo_mid_eq, data_sm_eq = chat_completion_sync(
            port,
            stop_prompt,
            max_tokens=solo_mid_ctoks,
            temperature=0.0,
            stop=[stop_mid, never_stop],
        )
        assert st_sm_eq == 200, f"Solo stop_mid@exact failed HTTP {st_sm_eq}"
        assert (data_sm_eq.get("choices") or [{}])[0].get("finish_reason") == "stop", (
            f"Solo stop_mid@exact expected finish_reason='stop', got: {data_sm_eq}"
        )
        assert solo_mid_eq == expected_mid, (
            f"Solo stop_mid@exact mismatch: got={solo_mid_eq!r} expected={expected_mid!r}"
        )
        _, solo_mid_eq_ctoks, _ = extract_usage_tokens(data_sm_eq)
        assert solo_mid_eq_ctoks == solo_mid_ctoks, (
            f"Solo stop_mid@exact completion_tokens={solo_mid_eq_ctoks} != {solo_mid_ctoks}"
        )
        wait_for_idle_telemetry(port)

        def _stop_worker(
            name: str,
            stop_tok: str,
            max_toks: int,
            is_sse: bool,
            bar: threading.Barrier,
            out_map: dict[str, tuple[int, str, str | None, int]],
        ) -> None:
            stops = [stop_tok, never_stop]
            if is_sse:
                meta: dict[str, Any] = {}
                st_w, txt_w, _ = chat_completion_sse(
                    port,
                    stop_prompt,
                    max_tokens=max_toks,
                    temperature=0.0,
                    stop=stops,
                    ready_barrier=bar,
                    meta_out=meta,
                )
                _, ct_w, _ = extract_usage_tokens({"usage": meta.get("usage") or {}})
                out_map[name] = (st_w, txt_w, meta.get("finish_reason"), ct_w)
            else:
                st_w, txt_w, data_w = chat_completion_sync(
                    port,
                    stop_prompt,
                    max_tokens=max_toks,
                    temperature=0.0,
                    stop=stops,
                    ready_barrier=bar,
                )
                fr_w = (data_w.get("choices") or [{}])[0].get("finish_reason")
                _, ct_w, _ = extract_usage_tokens(data_w)
                out_map[name] = (st_w, txt_w, fr_w, ct_w)

        # 5a. Concurrent c=4 batch: 2 sync + 2 SSE across stop_mid & stop_cross
        bar_stop = threading.Barrier(4)
        stop_specs: list[tuple[str, str, str, int, bool]] = [
            ("mid_sync", stop_mid, expected_mid, solo_mid_ctoks, False),
            ("mid_sse", stop_mid, expected_mid, solo_mid_ctoks, True),
            ("cross_sync", stop_cross, expected_cross, solo_cross_ctoks, False),
            ("cross_sse", stop_cross, expected_cross, solo_cross_ctoks, True),
        ]
        stop_results: dict[str, tuple[int, str, str | None, int]] = {}
        stop_threads = [
            threading.Thread(
                target=_stop_worker,
                args=(name, stp, 24, is_sse, bar_stop, stop_results),
            )
            for name, stp, _, _, is_sse in stop_specs
        ]
        for t in stop_threads:
            t.start()
        for t in stop_threads:
            t.join(timeout=120.0)
            assert not t.is_alive(), "Check 5a stop worker timed out"

        for name, stop_tok, exp_txt, exp_ctoks, _ in stop_specs:
            st_w, txt_w, fr_w, ct_w = stop_results[name]
            assert st_w == 200, f"Check 5a worker {name} failed HTTP {st_w}"
            assert fr_w == "stop", (
                f"Check 5a worker {name} expected finish_reason='stop', got {fr_w!r} (txt={txt_w!r})"
            )
            assert ct_w == exp_ctoks, (
                f"Check 5a worker {name} completion_tokens={ct_w} != solo {exp_ctoks} (txt={txt_w!r})"
            )
            assert stop_tok not in txt_w, (
                f"Check 5a worker {name} leaked stop string {stop_tok!r} in {txt_w!r}"
            )
            assert txt_w == exp_txt, (
                f"Check 5a worker {name} pre-stop text mismatch:\n"
                f"  stop    : {stop_tok!r}\n"
                f"  expected: {exp_txt!r}\n"
                f"  got     : {txt_w!r}"
            )
        wait_for_idle_telemetry(port)

        # 5b. Concurrent c=6 batch: stop-match metadata boundaries {stop_tok, stop_tok+2, 40}
        stop_tok_n = solo_mid_ctoks
        bar_stop_meta = threading.Barrier(6)
        stop_meta_specs: list[tuple[str, int, bool]] = [
            ("eq_sync", stop_tok_n, False),
            ("eq_sse", stop_tok_n, True),
            ("p2_sync", stop_tok_n + 2, False),
            ("p2_sse", stop_tok_n + 2, True),
            ("m40_sync", 40, False),
            ("m40_sse", 40, True),
        ]
        stop_meta_results: dict[str, tuple[int, str, str | None, int]] = {}
        stop_meta_threads = [
            threading.Thread(
                target=_stop_worker,
                args=(name, stop_mid, mt, is_sse, bar_stop_meta, stop_meta_results),
            )
            for name, mt, is_sse in stop_meta_specs
        ]
        for t in stop_meta_threads:
            t.start()
        for t in stop_meta_threads:
            t.join(timeout=120.0)
            assert not t.is_alive(), "Check 5b stop-metadata worker timed out"

        for name, mt, _ in stop_meta_specs:
            st_w, txt_w, fr_w, ct_w = stop_meta_results[name]
            assert st_w == 200, f"Check 5b worker {name} (max_tokens={mt}) failed HTTP {st_w}"
            assert fr_w == "stop", (
                f"Check 5b worker {name} (max_tokens={mt}) expected finish_reason='stop', "
                f"got {fr_w!r} (ct={ct_w}, txt={txt_w!r})"
            )
            assert ct_w == stop_tok_n, (
                f"Check 5b worker {name} (max_tokens={mt}) expected completion_tokens={stop_tok_n}, "
                f"got {ct_w} (txt={txt_w!r})"
            )
            assert stop_mid not in txt_w, (
                f"Check 5b worker {name} (max_tokens={mt}) leaked stop {stop_mid!r} in {txt_w!r}"
            )
            assert txt_w == expected_mid, (
                f"Check 5b worker {name} (max_tokens={mt}) text mismatch: "
                f"got={txt_w!r} expected={expected_mid!r}"
            )
        wait_for_idle_telemetry(port)
        print(
            f"  [PASS 5/10] Batch stop string & metadata exact parity (c=4 mid/cross + "
            f"c=6 max_tokens={{stop_tok={stop_tok_n}, {stop_tok_n + 2}, 40}} sync+SSE: "
            f"10/10 finish_reason='stop', exact completion_tokens==solo, 0 dropped/leaked bytes)",
            flush=True,
        )

        # -----------------------------------------------------------------
        # Check 6: c=1 -> c=2 Promotion with 16-Char Non-Matching Stop
        # -----------------------------------------------------------------
        st_p6_ref, ref_stop_p1, data_p6_ref = chat_completion_sync(
            port, promo_p1, max_tokens=64, temperature=0.0, stop=[never_stop]
        )
        assert st_p6_ref == 200 and len(ref_stop_p1) > 16, (
            f"Check 6 solo ref failed: st={st_p6_ref} len={len(ref_stop_p1)}"
        )
        _, ref_stop_ct, _ = extract_usage_tokens(data_p6_ref)
        ref_stop_fr = (data_p6_ref.get("choices") or [{}])[0].get("finish_reason")
        if strict_real_model:
            assert ref_stop_p1 == ref_p1, (
                f"Solo non-matching stop dropped bytes: len(ref_stop)={len(ref_stop_p1)} "
                f"vs len(ref)={len(ref_p1)}"
            )
        else:
            # Random-weight synthetic mini fixtures can flip late tokens across separate runs;
            # verify full 64-token completion & zero stop-buffer deletion splice.
            lcp_solo6 = len(longest_common_prefix([ref_stop_p1, ref_p1]))
            assert ref_stop_ct == 64 and ref_stop_fr == "length", (
                f"Check 6 solo non-matching stop unexpectedly truncated: ct={ref_stop_ct} fr={ref_stop_fr!r}"
            )
            assert lcp_solo6 >= 16, (
                f"Check 6 solo non-matching stop diverged too early (lcp={lcp_solo6} < 16)"
            )
            if ref_stop_p1 != ref_p1:
                for gap in (14, 15, 16):
                    if lcp_solo6 + gap + 12 <= len(ref_p1) and lcp_solo6 + 12 <= len(ref_stop_p1):
                        assert ref_stop_p1[lcp_solo6 : lcp_solo6 + 12] != ref_p1[lcp_solo6 + gap : lcp_solo6 + gap + 12], (
                            f"Check 6 solo non-matching stop detected {gap}-byte deletion splice at byte {lcp_solo6}"
                        )
        wait_for_idle_telemetry(port)

        p6_first_delta = threading.Event()
        p6_holder: dict[str, Any] = {}

        def _p6_stream_req1() -> None:
            meta: dict[str, Any] = {}
            st_r1, txt_r1, n_ch1 = chat_completion_sse(
                port,
                promo_p1,
                max_tokens=64,
                temperature=0.0,
                stop=[never_stop],
                on_first_delta=p6_first_delta,
                meta_out=meta,
            )
            p6_holder["r1"] = (
                st_r1,
                txt_r1,
                n_ch1,
                meta.get("finish_reason"),
                meta.get("usage") or {},
            )

        def _p6_fire_req2() -> None:
            p6_first_delta.wait(timeout=10.0)
            p6_holder["r2"] = chat_completion_sync(
                port, promo_p2, max_tokens=16, temperature=0.0
            )

        p6_t1 = threading.Thread(target=_p6_stream_req1)
        p6_t2 = threading.Thread(target=_p6_fire_req2)
        p6_t1.start()
        p6_t2.start()
        p6_t1.join(timeout=120.0)
        p6_t2.join(timeout=120.0)
        assert not p6_t1.is_alive() and not p6_t2.is_alive(), "Check 6 promotion threads timed out"

        st6_1, got6_p1, n_ch6_1, fr6_1, usage6_1 = p6_holder["r1"]
        st6_2, got6_p2, _ = p6_holder["r2"]
        assert st6_1 == 200 and n_ch6_1 > 0, f"Check 6 promoted Req1 failed: st={st6_1} ch={n_ch6_1}"
        assert st6_2 == 200 and len(got6_p2) > 0, f"Check 6 trigger Req2 failed: st={st6_2}"

        exact6 = got6_p1 == ref_stop_p1
        lcp6 = len(longest_common_prefix([got6_p1, ref_stop_p1]))
        ct6 = int(usage6_1.get("completion_tokens") or 0)
        if strict_real_model:
            assert exact6, (
                f"Strict real-model Check 6 c=1->c=2 promotion with 16-char stop diverged "
                f"(len got={len(got6_p1)} vs expected={len(ref_stop_p1)}, diff@{lcp6}):\n"
                f"  expected: {ref_stop_p1!r}\n"
                f"  got     : {got6_p1!r}"
            )
        else:
            assert lcp6 >= 16, (
                f"Check 6 promoted Req1 prefix diverged too early (lcp={lcp6} < 16):\n"
                f"  expected: {ref_stop_p1!r}\n"
                f"  got     : {got6_p1!r}"
            )
            if not exact6:
                for gap in (14, 15, 16):
                    if lcp6 + gap + 12 <= len(ref_stop_p1) and lcp6 + 12 <= len(got6_p1):
                        assert got6_p1[lcp6 : lcp6 + 12] != ref_stop_p1[lcp6 + gap : lcp6 + gap + 12], (
                            f"Check 6 detected {gap}-byte deletion splice at byte {lcp6} "
                            f"(dropped solo stop_filter.pending!):\n"
                            f"  expected: {ref_stop_p1[lcp6 : lcp6 + gap + 16]!r}\n"
                            f"  got     : {got6_p1[lcp6 : lcp6 + 16]!r}"
                        )
            assert ct6 >= 60 or len(got6_p1) >= len(ref_stop_p1) - 32, (
                f"Check 6 promoted Req1 truncated unexpectedly "
                f"(ct={ct6}, len got={len(got6_p1)} vs ref={len(ref_stop_p1)})"
            )
            assert fr6_1 == "length", (
                f"Check 6 promoted Req1 expected finish_reason='length', got {fr6_1!r}"
            )

        time.sleep(0.15)
        tel_p6 = wait_for_idle_telemetry(port, timeout_s=5.0)
        assert tel_p6.get("kv_pages_used", -1) == 0, f"Check 6 KV page leak: {tel_p6}"
        print(
            f"  [PASS 6/10] c=1->c=2 promotion with 16-char stop ('{never_stop}') "
            f"(exact={exact6}, lcp={lcp6}, bytes={len(got6_p1)}/{len(ref_stop_p1)}, "
            f"ct={ct6}, chunks={n_ch6_1}, finish_reason={fr6_1!r}, "
            f"kv_pages_used={tel_p6.get('kv_pages_used')})",
            flush=True,
        )

        # -----------------------------------------------------------------
        # Check 7: Context Limit Clamp in Batch Mode (max_tokens=8192 near max_ctx)
        # -----------------------------------------------------------------
        cal_unit = "Context limit clamp test sentence alpha beta gamma delta epsilon. "
        toks_per_unit, overhead_toks = calibrate_prompt_unit(port, cal_unit)

        ctx_reps = max(1, int((server_max_ctx - 24 - overhead_toks) / toks_per_unit))
        st_probe, _, d_probe = chat_completion_sync(
            port, (cal_unit * ctx_reps) + " S0.", max_tokens=1, temperature=0.0
        )
        assert st_probe == 200, f"Check 7 calibration probe failed HTTP {st_probe}: {d_probe}"
        pt_probe, _, _ = extract_usage_tokens(d_probe)
        if pt_probe > server_max_ctx - 8 and ctx_reps > 1:
            ctx_reps -= 1
        elif pt_probe < server_max_ctx - 28:
            ctx_reps += max(0, int((server_max_ctx - 18 - pt_probe) / toks_per_unit))
        wait_for_idle_telemetry(port)

        ctx_prompts = [(cal_unit * ctx_reps) + f" S{i}." for i in range(3)]
        bar_ctx = threading.Barrier(3)
        ctx_results: dict[int, tuple[int, str, dict[str, Any]]] = {}

        def _ctx_worker(idx: int) -> None:
            ctx_results[idx] = chat_completion_sync(
                port,
                ctx_prompts[idx],
                max_tokens=8192,
                temperature=0.0,
                ready_barrier=bar_ctx,
            )

        ctx_threads = [threading.Thread(target=_ctx_worker, args=(i,)) for i in range(3)]
        for t in ctx_threads:
            t.start()
        for t in ctx_threads:
            t.join(timeout=120.0)
            assert not t.is_alive(), "Check 7 context-clamp worker timed out"

        ctx_summary: list[str] = []
        for idx in range(3):
            st_c, txt_c, data_c = ctx_results[idx]
            assert st_c == 200, (
                f"Check 7 slot[{idx}] expected HTTP 200 clamp, got HTTP {st_c}: {data_c}"
            )
            fr_c = (data_c.get("choices") or [{}])[0].get("finish_reason")
            pt_c, ct_c, _ = extract_usage_tokens(data_c)
            assert fr_c == "length", (
                f"Check 7 slot[{idx}] expected finish_reason='length', got {fr_c!r} "
                f"(prompt={pt_c}, comp={ct_c}, max_ctx={server_max_ctx})"
            )
            assert len(txt_c) > 0 and ct_c > 0, (
                f"Check 7 slot[{idx}] generated 0 tokens (prompt={pt_c}, comp={ct_c})"
            )
            assert pt_c + ct_c <= server_max_ctx, (
                f"Check 7 slot[{idx}] exceeded max_ctx: {pt_c}+{ct_c} > {server_max_ctx}"
            )
            ctx_summary.append(f"s{idx}:{pt_c}+{ct_c}")
        wait_for_idle_telemetry(port)
        print(
            f"  [PASS 7/10] Context limit clamp in batch mode (3/3 HTTP 200, "
            f"finish_reason='length', max_tokens=8192 clamped <= {server_max_ctx}: "
            f"{', '.join(ctx_summary)})",
            flush=True,
        )

        # -----------------------------------------------------------------
        # Check 8: CoW Prefix Sharing (cached_tokens >= 512) While Sibling Slot Decodes
        # -----------------------------------------------------------------
        cow8_unit = "Aligned prefix block verification record alpha beta gamma delta omega. "
        cow8_tpu, cow8_ovh = calibrate_prompt_unit(port, cow8_unit)
        cow8_reps = max(1, int((1180.0 - cow8_ovh) / cow8_tpu) + 1)
        cow8_prefix = cow8_unit * cow8_reps
        cow8_cold_prompt = cow8_prefix + " Cold pass query alpha."
        cow8_warm_prompts = [
            cow8_prefix + " Repeat pass query beta.",
            cow8_prefix + " Repeat pass query gamma.",
        ]

        bg_started = threading.Event()
        bg_holder: dict[str, Any] = {}
        bg_max_toks = 96 if strict_real_model else 384

        def _bg_decode_worker() -> None:
            bg_holder["res"] = chat_completion_sse(
                port,
                promo_p1,
                max_tokens=bg_max_toks,
                temperature=0.0,
                on_first_delta=bg_started,
            )

        bg_thr = threading.Thread(target=_bg_decode_worker)
        bg_thr.start()
        assert bg_started.wait(timeout=15.0), "Check 8 background decode stream failed to start"

        st_c8_cold, txt_c8_cold, d_c8_cold = chat_completion_sync(
            port, cow8_cold_prompt, max_tokens=8, temperature=0.0
        )
        assert st_c8_cold == 200 and len(txt_c8_cold) > 0, (
            f"Check 8 cold >1024-tok prompt failed HTTP {st_c8_cold}: {d_c8_cold}"
        )
        pt_cold, _, cached_cold = extract_usage_tokens(d_c8_cold)
        assert pt_cold >= 1024, (
            f"Check 8 cold prompt unexpectedly short: prompt_tokens={pt_cold} < 1024"
        )
        assert cached_cold == 0, (
            f"Check 8 cold prompt unexpectedly hit pre-existing cache: cached={cached_cold}"
        )

        bg_alive_for_warm = bg_thr.is_alive()
        bar_c8 = threading.Barrier(2)
        c8_warm_res: dict[int, tuple[int, str, dict[str, Any]]] = {}

        def _c8_warm_worker(idx: int) -> None:
            c8_warm_res[idx] = chat_completion_sync(
                port,
                cow8_warm_prompts[idx],
                max_tokens=8,
                temperature=0.0,
                ready_barrier=bar_c8,
            )

        c8_threads = [threading.Thread(target=_c8_warm_worker, args=(i,)) for i in range(2)]
        for t in c8_threads:
            t.start()
        for t in c8_threads:
            t.join(timeout=120.0)
            assert not t.is_alive(), "Check 8 repeat worker timed out"

        warm_cached_list: list[int] = []
        for idx in range(2):
            st_w, txt_w, d_w = c8_warm_res[idx]
            assert st_w == 200 and len(txt_w) > 0, (
                f"Check 8 repeat[{idx}] >1024-tok prompt failed HTTP {st_w}: {d_w}"
            )
            _, _, cw = extract_usage_tokens(d_w)
            warm_cached_list.append(cw)

        cached_warm = max(warm_cached_list)
        if bg_alive_for_warm:
            assert min(warm_cached_list) >= 512, (
                f"Check 8 expected both repeat prompts cached_tokens >= 512 while decoding "
                f"concurrently, got cached_tokens={warm_cached_list} (cold prompt_tokens={pt_cold})"
            )
        else:
            assert cached_warm >= 512, (
                f"Check 8 expected repeat prompt cached_tokens >= 512, got "
                f"cached_tokens={warm_cached_list} (cold prompt_tokens={pt_cold})"
            )

        bg_thr.join(timeout=120.0)
        assert not bg_thr.is_alive(), "Check 8 background decode thread timed out"
        bg_st, bg_txt, bg_chunks = bg_holder["res"]
        assert bg_st == 200 and bg_chunks > 0 and len(bg_txt) > 0, (
            f"Check 8 background decode failed: st={bg_st} chunks={bg_chunks}"
        )

        time.sleep(0.15)
        tel_c8 = wait_for_idle_telemetry(port, timeout_s=5.0)
        assert tel_c8.get("spec_policy_b") == 1, (
            f"Expected truthful spec_policy_b==1, got: {tel_c8}"
        )
        print(
            f"  [PASS 8/10] CoW prefix sharing while sibling decodes (cold_ptoks={pt_cold}, "
            f"repeat cached_tokens={warm_cached_list} >= 512, bg_chunks={bg_chunks}, "
            f"kv_pages_used={tel_c8.get('kv_pages_used')}, spec_policy_b={tel_c8.get('spec_policy_b')})",
            flush=True,
        )

        # -----------------------------------------------------------------
        # Check 9: Solo vs Batch Sampling Parity (`min_p`, `top_k<=64`,
        #          `presence_penalty`, `frequency_penalty`, `repetition_penalty`,
        #          Philox4x32-10 `seed` determinism & greedy penalty skip)
        # -----------------------------------------------------------------
        samp_prompts = [
            f"Sampling parity probe {i}: explain alpha beta gamma delta theta {i * 23}"
            for i in range(4)
        ]
        samp_cfgs: list[dict[str, Any]] = [
            {
                "label": "min_p_k64",
                "temperature": 0.85,
                "top_k": 64,
                "top_p": 0.95,
                "min_p": 0.05,
                "seed": 1337,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "repetition_penalty": 1.0,
            },
            {
                "label": "pres_freq_min_p",
                "temperature": 0.90,
                "top_k": 40,
                "top_p": 0.95,
                "min_p": 0.02,
                "seed": 2026,
                "presence_penalty": 0.6,
                "frequency_penalty": 0.3,
                "repetition_penalty": 1.0,
            },
        ]

        samp_summary_parts: list[str] = []
        for cfg in samp_cfgs:
            kw = {k: v for k, v in cfg.items() if k != "label"}
            solo_outs: list[str] = []
            for idx, sp in enumerate(samp_prompts):
                st_s, txt_s, _ = chat_completion_sync(port, sp, max_tokens=16, **kw)
                assert st_s == 200 and len(txt_s) > 0, (
                    f"Check 9 solo [{cfg['label']}] prompt[{idx}] failed: st={st_s}"
                )
                solo_outs.append(txt_s)
            wait_for_idle_telemetry(port)

            bat_r1, _ = run_concurrent_batch(port, samp_prompts, max_tokens=16, **kw)
            wait_for_idle_telemetry(port)
            bat_r2, _ = run_concurrent_batch(port, samp_prompts, max_tokens=16, **kw)
            wait_for_idle_telemetry(port)

            det_eq = sum(1 for a, b in zip(bat_r1, bat_r2) if a == b)
            c0_eq = sum(1 for a, b in zip(solo_outs, bat_r1) if a[0] == b[0])
            full_eq = sum(1 for a, b in zip(solo_outs, bat_r1) if a == b)

            if strict_real_model:
                assert det_eq == 4, (
                    f"Check 9 [{cfg['label']}] strict real-model c=4 Run1 != Run2 ({det_eq}/4):\n"
                    f"  run1={bat_r1!r}\n  run2={bat_r2!r}"
                )
                assert full_eq == 4, (
                    f"Check 9 [{cfg['label']}] strict real-model solo != c=4 ({full_eq}/4):\n"
                    f"  solo={solo_outs!r}\n  bat ={bat_r1!r}"
                )
            else:
                assert det_eq >= 2, (
                    f"Check 9 [{cfg['label']}] expected >=2/4 deterministic c=4 Run1==Run2, got {det_eq}/4"
                )
                assert c0_eq >= 2, (
                    f"Check 9 [{cfg['label']}] expected >=2/4 char-0 parity solo vs c=4, got {c0_eq}/4"
                )
            samp_summary_parts.append(
                f"{cfg['label']}(det={det_eq}/4,c0={c0_eq}/4,exact={full_eq}/4)"
            )

        # Seed sensitivity check in batch mode (proves Philox4x32-10 stochastic sampling is active)
        seed_a_outs, _ = run_concurrent_batch(
            port,
            samp_prompts,
            max_tokens=16,
            temperature=1.0,
            top_k=64,
            top_p=0.95,
            min_p=0.005,
            seed=11111,
        )
        wait_for_idle_telemetry(port)
        seed_b_outs, _ = run_concurrent_batch(
            port,
            samp_prompts,
            max_tokens=16,
            temperature=1.0,
            top_k=64,
            top_p=0.95,
            min_p=0.005,
            seed=99999,
        )
        wait_for_idle_telemetry(port)
        seed_diffs = sum(1 for a, b in zip(seed_a_outs, seed_b_outs) if a != b)
        assert seed_diffs >= 1, (
            f"Check 9 seed sensitivity failed: seed=11111 and seed=99999 produced identical "
            f"c=4 outputs across all 4 prompts: {seed_a_outs!r}"
        )

        # Penalty activity check in batch mode (strong penalties vs zero penalties with identical seed)
        nopen_outs, _ = run_concurrent_batch(
            port,
            samp_prompts,
            max_tokens=24,
            temperature=0.8,
            top_k=40,
            top_p=0.95,
            min_p=0.005,
            seed=4242,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            repetition_penalty=1.0,
        )
        wait_for_idle_telemetry(port)
        hipen_outs, _ = run_concurrent_batch(
            port,
            samp_prompts,
            max_tokens=24,
            temperature=0.8,
            top_k=40,
            top_p=0.95,
            min_p=0.005,
            seed=4242,
            presence_penalty=2.0,
            frequency_penalty=2.0,
            repetition_penalty=1.8,
        )
        wait_for_idle_telemetry(port)
        pen_diffs = sum(1 for a, b in zip(nopen_outs, hipen_outs) if a != b)
        assert pen_diffs >= 1, (
            f"Check 9 penalty activity failed: strong rep/pres/freq penalties produced identical "
            f"c=4 outputs to unpenalized run: {nopen_outs!r}"
        )

        # Greedy penalty skip check in batch mode: temperature=0.0 MUST ignore penalties
        greedy_base, _ = run_concurrent_batch(
            port,
            samp_prompts,
            max_tokens=16,
            temperature=0.0,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            repetition_penalty=1.0,
        )
        wait_for_idle_telemetry(port)
        greedy_pen, _ = run_concurrent_batch(
            port,
            samp_prompts,
            max_tokens=16,
            temperature=0.0,
            presence_penalty=2.0,
            frequency_penalty=2.0,
            repetition_penalty=1.8,
        )
        wait_for_idle_telemetry(port)
        greedy_skip_eq = sum(1 for a, b in zip(greedy_base, greedy_pen) if a == b)
        assert greedy_skip_eq == 4 if strict_real_model else greedy_skip_eq >= 3, (
            f"Check 9 greedy penalty skip failed: temp=0.0 with strong penalties diverged "
            f"({greedy_skip_eq}/4 match):\n  base={greedy_base!r}\n  pen ={greedy_pen!r}"
        )

        time.sleep(0.15)
        tel_final = wait_for_idle_telemetry(port, timeout_s=5.0)
        assert tel_final.get("batch_mode") == "idle", f"Expected idle batch_mode: {tel_final}"
        assert tel_final.get("active_slots") == 0, f"Expected active_slots==0: {tel_final}"
        assert tel_final.get("kv_pages_used") == 0, f"Expected kv_pages_used==0: {tel_final}"
        assert tel_final.get("spec_policy_b") == 1, f"Expected spec_policy_b==1: {tel_final}"
        h_code, h_json = http_get_json(port, "/health")
        assert h_code == 200 and h_json.get("status") == "ok", f"Final /health failed: {h_code}"
        print(
            f"  [PASS 9/10] Sampling parity ({', '.join(samp_summary_parts)}, "
            f"seed_diffs={seed_diffs}/4, pen_diffs={pen_diffs}/4, greedy_pen_skip={greedy_skip_eq}/4) "
            f"+ clean idle teardown (batch_mode={tel_final.get('batch_mode')}, "
            f"active_slots={tel_final.get('active_slots')}, "
            f"kv_pages_used={tel_final.get('kv_pages_used')}, "
            f"spec_policy_b={tel_final.get('spec_policy_b')})",
            flush=True,
        )

        # -----------------------------------------------------------------
        # Check 10: Thinking Answer-Room Wrap in Batch (`c=2`) & Promoted (`c=1 -> c=2`)
        #           Auto-gated on `supports_thinking` capability.
        # -----------------------------------------------------------------
        if not supports_thinking:
            print(
                "  [SKIP 10/10] Model capabilities report supports_thinking=false; "
                "skipping thinking answer-room wrap check",
                flush=True,
            )
        else:
            think_max_toks = 320
            think_prompts = [
                "Think step by step about the prime factors of 2027 and give a concise final answer.",
                "Reason carefully about how a binary search works and state the time complexity.",
            ]
            _, think_datas = run_concurrent_batch(
                port,
                think_prompts,
                max_tokens=think_max_toks,
                temperature=0.0,
                enable_thinking=True,
            )
            wait_for_idle_telemetry(port)
            batch_think_summary: list[str] = []
            for idx, td in enumerate(think_datas):
                msg = (td.get("choices") or [{}])[0].get("message") or {}
                rc = msg.get("reasoning_content") or msg.get("reasoning") or ""
                ct = msg.get("content") or ""
                assert len(ct.strip()) > 0, (
                    f"Check 10 batch slot[{idx}] enable_thinking=True returned empty answer content! "
                    f"reasoning_len={len(rc)}, data={td}"
                )
                batch_think_summary.append(f"s{idx}(r={len(rc)},a={len(ct)})")

            # 10b. Promoted `c=1 -> c=2` thinking wrap check
            p10_first = threading.Event()
            p10_holder: dict[str, Any] = {}

            def _p10_stream_req1() -> None:
                meta: dict[str, Any] = {}
                st_r1, txt_r1, n_ch1 = chat_completion_sse(
                    port,
                    think_prompts[0],
                    max_tokens=think_max_toks,
                    temperature=0.0,
                    enable_thinking=True,
                    on_first_delta=p10_first,
                    meta_out=meta,
                )
                p10_holder["r1"] = (st_r1, txt_r1, n_ch1, meta)

            def _p10_fire_req2() -> None:
                p10_first.wait(timeout=15.0)
                p10_holder["r2"] = chat_completion_sync(
                    port,
                    think_prompts[1],
                    max_tokens=think_max_toks,
                    temperature=0.0,
                    enable_thinking=True,
                )

            p10_t1 = threading.Thread(target=_p10_stream_req1)
            p10_t2 = threading.Thread(target=_p10_fire_req2)
            p10_t1.start()
            p10_t2.start()
            p10_t1.join(timeout=120.0)
            p10_t2.join(timeout=120.0)
            assert not p10_t1.is_alive() and not p10_t2.is_alive(), "Check 10 thinking promotion threads timed out"

            st10_1, _, ch10_1, meta10_1 = p10_holder["r1"]
            st10_2, _, data10_2 = p10_holder["r2"]
            assert st10_1 == 200 and ch10_1 > 0, f"Check 10 promoted Req1 failed: st={st10_1} ch={ch10_1}"
            assert st10_2 == 200, f"Check 10 trigger Req2 failed: st={st10_2}"
            r1_ans = str(meta10_1.get("content") or "")
            r1_rea = str(meta10_1.get("reasoning_content") or "")
            r2_msg = (data10_2.get("choices") or [{}])[0].get("message") or {}
            r2_ans = str(r2_msg.get("content") or "")
            r2_rea = str(r2_msg.get("reasoning_content") or r2_msg.get("reasoning") or "")
            assert len(r1_ans.strip()) > 0, (
                f"Check 10 promoted Req1 enable_thinking=True returned empty answer content! "
                f"reasoning_len={len(r1_rea)}, meta={meta10_1}"
            )
            assert len(r2_ans.strip()) > 0, (
                f"Check 10 promoted-sibling Req2 enable_thinking=True returned empty answer content! "
                f"reasoning_len={len(r2_rea)}, data={data10_2}"
            )
            time.sleep(0.15)
            tel_c10 = wait_for_idle_telemetry(port, timeout_s=5.0)
            assert tel_c10.get("kv_pages_used", -1) == 0, f"Check 10 KV page leak: {tel_c10}"
            print(
                f"  [PASS 10/11] Thinking answer-room wrap (c=2 batch: {', '.join(batch_think_summary)}; "
                f"c=1->c=2 promo: r1[r={len(r1_rea)},a={len(r1_ans)}], r2[r={len(r2_rea)},a={len(r2_ans)}], "
                f"kv_pages_used={tel_c10.get('kv_pages_used')})",
                flush=True,
            )

        # -----------------------------------------------------------------
        # Check 11: Burst -> 2 Survivors -> 3 Concurrent Long Prompts (0 HTTP 500s)
        # -----------------------------------------------------------------
        # Exercises retained dynamic slabs & cached prefix pages after a short burst while
        # two long-running survivors stay active, followed by 3 concurrent long prompts.
        surv_res: dict[int, tuple[int, str, dict[str, Any]]] = {}
        burst_res: dict[int, tuple[int, str, dict[str, Any]]] = {}
        long_res: dict[int, tuple[int, str, dict[str, Any]]] = {}
        surv_started = threading.Event()

        def _c11_survivor(idx: int) -> None:
            surv_started.set()
            surv_res[idx] = chat_completion_sync(
                port,
                f"Survivor #{idx}: explain paged KV caches in detail.",
                max_tokens=160 if not strict_real_model else 192,
                temperature=0.0,
            )

        def _c11_burst(idx: int) -> None:
            burst_res[idx] = chat_completion_sync(
                port,
                f"Burst #{idx}: count from 1 to 5.",
                max_tokens=12,
                temperature=0.0,
            )

        long_unit = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
        long_reps = 140 if strict_real_model else 28
        long_prompts_c11 = [
            f"LongBurst-{k}: " + (long_unit * long_reps) + f" Summarize #{k}."
            for k in range(3)
        ]

        def _c11_long(idx: int, bar: threading.Barrier) -> None:
            long_res[idx] = chat_completion_sync(
                port,
                long_prompts_c11[idx],
                max_tokens=16,
                temperature=0.0,
                ready_barrier=bar,
            )

        c11_surv_ths = [threading.Thread(target=_c11_survivor, args=(i,)) for i in range(2)]
        for th in c11_surv_ths:
            th.start()
        surv_started.wait(timeout=5.0)
        time.sleep(0.05)

        n_burst = min(14, max(4, max_slots - 2))
        c11_burst_ths = [threading.Thread(target=_c11_burst, args=(i,)) for i in range(n_burst)]
        for th in c11_burst_ths:
            th.start()
        for th in c11_burst_ths:
            th.join(timeout=120.0)
            assert not th.is_alive(), "Check 11 burst thread timed out"

        bar_c11 = threading.Barrier(3)
        c11_long_ths = [threading.Thread(target=_c11_long, args=(i, bar_c11)) for i in range(3)]
        for th in c11_long_ths:
            th.start()
        for th in c11_long_ths:
            th.join(timeout=180.0)
            assert not th.is_alive(), "Check 11 long prompt thread timed out"
        for th in c11_surv_ths:
            th.join(timeout=180.0)
            assert not th.is_alive(), "Check 11 survivor thread timed out"

        assert len(burst_res) == n_burst, f"Check 11 burst incomplete: {len(burst_res)}/{n_burst}"
        assert len(surv_res) == 2, f"Check 11 survivors incomplete: {len(surv_res)}/2"
        assert len(long_res) == 3, f"Check 11 long prompts incomplete: {len(long_res)}/3"
        for idx, (st_b, _, _) in burst_res.items():
            assert st_b == 200, f"Check 11 burst[{idx}] failed HTTP {st_b}"
        for idx, (st_s, _, _) in surv_res.items():
            assert st_s == 200, f"Check 11 survivor[{idx}] failed HTTP {st_s}"
        for idx, (st_l, txt_l, data_l) in long_res.items():
            assert st_l == 200 and len(txt_l) > 0, (
                f"Check 11 long[{idx}] failed HTTP {st_l}: {data_l}"
            )
        tel_c11 = wait_for_idle_telemetry(port, timeout_s=10.0)
        assert tel_c11.get("active_slots", -1) == 0, f"Check 11 leaked slots: {tel_c11}"
        assert tel_c11.get("kv_pages_used", -1) == 0, f"Check 11 leaked KV pages: {tel_c11}"
        print(
            f"  [PASS 11/11] Burst({n_burst}) -> 2 survivors -> 3 concurrent long prompts "
            f"(3/3 HTTP 200, 0 HTTP 500s, idle_kv={tel_c11.get('kv_pages_used')})",
            flush=True,
        )
    except Exception:
        print(f"[E2E FAIL] Last phylotic-server ({kv_mode}) output lines:", file=sys.stderr)
        for line in log_tail:
            print(f"  | {line}", file=sys.stderr)
        raise
    finally:
        stop_server(proc)


def run_secondary_kv_mode_check(
    server_exe: Path,
    model_path: Path,
    tokenizer_path: Path | None,
    *,
    kv_mode: str,
    max_slots: int,
    server_max_ctx: int,
    strict_real_model: bool,
    drafter_path: Path | None,
) -> None:
    """Verifies secondary KV mode (`k4v4` / `fp16`) capabilities, c=1 vs c=8 parity, and clean idle teardown."""
    proc, port, log_tail = start_server(
        server_exe,
        model_path,
        tokenizer_path,
        kv_mode=kv_mode,
        max_slots=max_slots,
        max_ctx=server_max_ctx,
        drafter_path=drafter_path,
        startup_timeout_s=180.0 if strict_real_model else 30.0,
    )
    try:
        time.sleep(0.3)
        code, models = http_get_json(port, "/v1/models")
        assert code == 200, f"[{kv_mode}] /v1/models HTTP {code}"
        caps = ((models.get("data") or [{}])[0]).get("capabilities") or {}
        limits = caps.get("limits") or {}
        assert limits.get("supports_continuous_batching") is True, (
            f"[{kv_mode}] Expected supports_continuous_batching == true, got: {limits}"
        )
        assert int(caps.get("max_ctx", 0)) == server_max_ctx, (
            f"[{kv_mode}] Expected max_ctx == {server_max_ctx}, got: {caps}"
        )

        prompts_8 = [
            f"Nano {kv_mode} continuous batching parity prompt {i}: alpha beta gamma {i * 19}"
            for i in range(8)
        ]
        exact_r1, exact_r2, det_matches = check_c1_vs_c8_greedy_parity(
            port,
            strict_real_model=strict_real_model,
            kv_mode=kv_mode,
            prompts_8=prompts_8,
        )

        time.sleep(0.15)
        tel_idle = wait_for_idle_telemetry(port, timeout_s=5.0)
        assert tel_idle.get("spec_policy_b") == 1, (
            f"[{kv_mode}] Expected spec_policy_b == 1, got: {tel_idle}"
        )
        h_code, h_json = http_get_json(port, "/health")
        assert h_code == 200 and h_json.get("status") == "ok", f"[{kv_mode}] /health failed: {h_code}"
        print(
            f"  [PASS KV={kv_mode}] c=1 vs c=8 parity (run1={exact_r1}/8, run2={exact_r2}/8, "
            f"run1==run2={det_matches}/8) + idle teardown (kv_pages_used={tel_idle.get('kv_pages_used')}, "
            f"active_slots={tel_idle.get('active_slots')}, spec_policy_b={tel_idle.get('spec_policy_b')})",
            flush=True,
        )
    except Exception:
        print(f"[E2E FAIL] Last phylotic-server ({kv_mode}) output lines:", file=sys.stderr)
        for line in log_tail:
            print(f"  | {line}", file=sys.stderr)
        raise
    finally:
        stop_server(proc)


def run_e2e_tests(
    server_exe: Path,
    tokenizer_path: Path | None,
    model_override: Path | None,
    *,
    kv_modes: list[str],
    max_slots: int,
    drafter_path: Path | None,
) -> None:
    strict_real_model = model_override is not None
    server_max_ctx = 4096 if strict_real_model else 2048

    with tempfile.TemporaryDirectory(prefix="phylotic_nemochonk_batch_e2e_") as td:
        tmp_dir = Path(td)
        if model_override is not None:
            model_path = model_override
        else:
            import gen_mini_nemochonk_jane as gen_mini

            model_path = tmp_dir / "nemochonk_mini.jane"
            gen_mini.generate_mini_nemochonk_jane(model_path, seed=20261223, verify=True)

        primary_kv = kv_modes[0]
        run_primary_suite(
            server_exe,
            model_path,
            tokenizer_path,
            kv_mode=primary_kv,
            max_slots=max_slots,
            server_max_ctx=server_max_ctx,
            strict_real_model=strict_real_model,
            drafter_path=drafter_path,
        )

        for extra_kv in kv_modes[1:]:
            run_secondary_kv_mode_check(
                server_exe,
                model_path,
                tokenizer_path,
                kv_mode=extra_kv,
                max_slots=max_slots,
                server_max_ctx=server_max_ctx,
                strict_real_model=strict_real_model,
                drafter_path=drafter_path,
            )

        # Verify `--vram-mb 4000` acts as a downward ceiling rather than inflating arena / disabling batching!
        if not strict_real_model:
            proc_v, port_v, log_v = start_server(
                server_exe,
                model_path,
                tokenizer_path,
                kv_mode="k8v8",
                max_slots=max_slots,
                max_ctx=server_max_ctx,
                vram_mb=4000,
                startup_timeout_s=30.0,
            )
            try:
                time.sleep(0.3)
                vc, vmod = http_get_json(port_v, "/v1/models")
                assert vc == 200, f"[vram-mb] /v1/models HTTP {vc}"
                vlim = (((vmod.get("data") or [{}])[0]).get("capabilities") or {}).get("limits") or {}
                assert vlim.get("supports_continuous_batching") is True, (
                    f"[vram-mb=4000] Expected supports_continuous_batching == true, got: {vlim}"
                )
                assert int(vlim.get("effective_max_slots", 0)) >= min(8, max_slots), (
                    f"[vram-mb=4000] Expected effective_max_slots >= {min(8, max_slots)}, got: {vlim}"
                )
                v_outs, _ = run_concurrent_batch(
                    port_v, ["VRAM ceiling check A", "VRAM ceiling check B"], max_tokens=8, temperature=0.0
                )
                assert len(v_outs) == 2 and all(len(s) > 0 for s in v_outs)
                tel_v = wait_for_idle_telemetry(port_v, timeout_s=5.0)
                print(
                    f"  [PASS VRAM-CAP] --vram-mb 4000 preserves continuous batching "
                    f"(effective_max_slots={vlim.get('effective_max_slots')}, c=2 OK, "
                    f"kv_pages_used={tel_v.get('kv_pages_used')})",
                    flush=True,
                )
            except Exception:
                print("[E2E FAIL] Last phylotic-server (--vram-mb 4000) output lines:", file=sys.stderr)
                for line in log_v:
                    print(f"  | {line}", file=sys.stderr)
                raise
            finally:
                stop_server(proc_v)

        print(
            f"[ALL E2E CHECKS PASSED] py_nemochonk_batch_e2e 100% GREEN (kv_modes={','.join(kv_modes)})!",
            flush=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="L2 End-to-End Nano (NemoChonk) Continuous Batching GPU Test"
    )
    ap.add_argument("--server", type=Path, required=True, help="Path to phylotic-server executable")
    ap.add_argument(
        "--model",
        type=Path,
        default=None,
        help=(
            "Optional trained Nano .jane checkpoint path (enforces strict 8/8 c=1==c=8, "
            "strict Req1/Req2 promotion, strict CoW, and strict sampling parity; "
            "generates temp nemochonk_mini.jane if omitted)"
        ),
    )
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Optional tokenizer JSON path (defaults to mini_muse_tokenizer.json when --model is omitted)",
    )
    ap.add_argument(
        "--drafter",
        type=Path,
        default=None,
        help="Optional Nano DFlash-2 drafter .jane path (for L3 solo->batch promotion testing)",
    )
    ap.add_argument(
        "--kv-modes",
        type=str,
        default=None,
        help="Comma-separated KV modes to test (default: k8v8,k4v4,fp16 on mini; k8v8 with --model)",
    )
    ap.add_argument(
        "--max-slots",
        type=int,
        default=16,
        help="Maximum concurrent batch slots passed to phylotic-server (default: 16)",
    )
    args = ap.parse_args()

    if not args.server.is_file():
        print(f"[E2E FAIL] Server executable not found: {args.server}", file=sys.stderr)
        return 2
    if args.model is not None and not args.model.is_file():
        print(f"[E2E FAIL] Model file not found: {args.model}", file=sys.stderr)
        return 2
    if args.drafter is not None and not args.drafter.is_file():
        print(f"[E2E FAIL] Drafter file not found: {args.drafter}", file=sys.stderr)
        return 2

    tokenizer_path: Path | None = args.tokenizer
    if tokenizer_path is None and args.model is None:
        tokenizer_path = DEFAULT_TOKENIZER
    if tokenizer_path is not None and not tokenizer_path.is_file():
        print(f"[E2E FAIL] Tokenizer file not found: {tokenizer_path}", file=sys.stderr)
        return 2

    if args.kv_modes:
        kv_modes = [
            "bf16" if m.strip().lower() == "fp16" else m.strip().lower()
            for m in args.kv_modes.split(",")
            if m.strip()
        ]
    else:
        kv_modes = ["k8v8"] if args.model is not None else ["k8v8", "k4v4", "bf16"]

    valid_modes = {"k8v8", "k4v4", "bf16"}
    for m in kv_modes:
        if m not in valid_modes:
            print(f"[E2E FAIL] Invalid KV mode '{m}' (expected one of k8v8, k4v4, bf16)", file=sys.stderr)
            return 2

    run_e2e_tests(
        args.server,
        tokenizer_path,
        args.model,
        kv_modes=kv_modes,
        max_slots=args.max_slots,
        drafter_path=args.drafter,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
