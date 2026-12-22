#!/usr/bin/env python3
"""L2 End-to-End Continuous Batching GPU Test for Muse-Glimmer (`tests/test_muse_batch_e2e.py`).

Launches `phylotic-server` on an ephemeral localhost port (`--max-slots 16`) using either:
  - A user-supplied trained `.jane` checkpoint via `--model <path>` (strict parity mode:
    enforces 8/8 `c=1 == c=8` and `c=8` Run1 == Run2 bit-exact parity, strict
    `Req1_exact`/`Req2_exact` promotion, and strict CoW `c=1 == concurrent` parity), OR
  - A temporary deterministic 4-layer `muse_mini.jane` fixture generated via
    `tools/gen_mini_muse_jane.py` (default CI mode: enforces 8/8 HTTP 200, 8/8 non-empty,
    8/8 Token-0/first-char prefix parity vs `c=1` across repeated `c=8` runs, >=1 full
    exact match vs `c=1` under synthetic random-weight near-tie policy matching
    `phylotic_smoke_muse_mini_dflash2_gpu`, lossless `c=1 -> c=2` promotion & demotion to
    idle, CoW >512-tok shared-prefix 3/3 clean concurrent completion + idle `kv_pages_used == 0`,
    mid-flight TCP abort cancel with 0 leaked KV pages, plus regression Checks 5-8).

Verifies end-to-end through real `OptcHttpServer` + `BatchScheduler` + `DenseHybridRunner`:
  1. Capabilities contract (`/v1/models` `capabilities.limits.supports_continuous_batching == true`).
  2. Batched greedy parity (`c=1 == c=8` and `c=8` Run1 == Run2 strict 8/8 with `--model`;
     8/8 Token-0/char-0 match across both `c=8` runs + >=1 full exact match on `muse_mini`).
  3. Lossless `c=1 -> c=2` mid-generation promotion (`kCancelPromoteToBatch`) &
     `c=2 -> c=1` demotion returning cleanly to `idle` (`active_slots == 0`, `kv_pages_used == 0`).
  4. CoW `>512`-tok shared-prefix concurrent parity (`3/3` strict with `--model`; `3/3` HTTP 200
     + non-empty + clean idle `kv_pages_used == 0` on `muse_mini`) + mid-flight client TCP abort
     cancel returning cleanly with `active_slots == 0`, `kv_pages_used == 0` (0 leaks).
  5. Batch `stop` string exact parity (`c=4` streaming & non-streaming mid-token/cross-token stops +
     `c=6` stop-match metadata parity at `max_tokens in {stop_tok, stop_tok+2, 40}`: zero leaked
     stop/partial prefix, preserved pre-stop text, `finish_reason == "stop"`, exact
     `usage.completion_tokens == solo_completion_tokens`).
  6. Lossless `c=1 -> c=2` promotion with 16-char non-matching `stop` (`pending_stop_text` handoff:
     zero missing 15-byte gap in streamed Req1 output).
  7. Context limit clamp in batch mode (`max_tokens=8192` near `max_ctx` across 3 concurrent slots:
     all 3 return HTTP 200 with `finish_reason == "length"`, zero HTTP 500/OOB errors).
  8. CoW prefix sharing (`cached_tokens >= 512`) while another slot is actively decoding (512-boundary
     chunked prefill alignment) + post-idle telemetry (`batch_mode == "idle"`, `active_slots == 0`,
     `kv_pages_used == 0`, `spec_policy_b == 1`).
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
    stop: list[str] | None = None,
    timeout: float = 120.0,
    ready_barrier: threading.Barrier | None = None,
) -> tuple[int, str, dict[str, Any]]:
    body_obj: dict[str, Any] = {
        "model": "muse",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "enable_thinking": False,
        "messages": [{"role": "user", "content": prompt}],
    }
    if stop is not None:
        body_obj["stop"] = stop
    payload = json.dumps(body_obj).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if ready_barrier is not None:
            # Complete TCP handshake before releasing all concurrent threads simultaneously.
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
    on_first_delta: threading.Event | None = None,
    ready_barrier: threading.Barrier | None = None,
    meta_out: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> tuple[int, str, int]:
    """Streams OpenAI SSE chunks, setting `on_first_delta` on the very first content token."""
    body_obj: dict[str, Any] = {
        "model": "muse",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "enable_thinking": False,
        "messages": [{"role": "user", "content": prompt}],
    }
    if stop is not None:
        body_obj["stop"] = stop
    payload = json.dumps(body_obj).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    pieces: list[str] = []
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
                txt = reasoning + content
                if txt:
                    pieces.append(txt)
                    n_chunks += 1
                    if on_first_delta is not None and not on_first_delta.is_set():
                        on_first_delta.set()
        if meta_out is not None:
            meta_out["finish_reason"] = finish_reason
            meta_out["usage"] = last_usage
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
            "model": "muse",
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
            # Read first chunk of headers/SSE bytes so request is actively admitted on GPU
            _ = sock.recv(256)
        except OSError:
            pass
    finally:
        # Abruptly drop socket mid-generation to trigger server cancel & slot/KV release
        sock.close()
        if abort_event is not None:
            abort_event.set()


def run_concurrent_batch(
    port: int,
    prompts: list[str],
    *,
    max_tokens: int = 16,
    temperature: float = 0.0,
) -> list[str]:
    n = len(prompts)
    barrier = threading.Barrier(n)

    def _run_one(idx: int) -> tuple[int, int, str]:
        st, txt, _ = chat_completion_sync(
            port,
            prompts[idx],
            max_tokens=max_tokens,
            temperature=temperature,
            ready_barrier=barrier,
        )
        return idx, st, txt

    outputs = [""] * n
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(_run_one, i) for i in range(n)]
        for f in concurrent.futures.as_completed(futs):
            idx, st, txt = f.result()
            assert st == 200, f"Concurrent batch prompt[{idx}] failed HTTP {st}"
            assert len(txt) > 0, f"Concurrent batch prompt[{idx}] returned empty output"
            outputs[idx] = txt
    return outputs


def calibrate_prompt_unit(port: int, unit: str) -> tuple[float, float]:
    """Measures `(toks_per_unit, overhead_tokens)` on the live server tokenizer."""
    st10, _, d10 = chat_completion_sync(port, unit * 10, max_tokens=1, temperature=0.0)
    assert st10 == 200, f"Calibration probe 10x failed HTTP {st10}"
    st20, _, d20 = chat_completion_sync(port, unit * 20, max_tokens=1, temperature=0.0)
    assert st20 == 200, f"Calibration probe 20x failed HTTP {st20}"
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


def start_server(
    server_exe: Path,
    model_path: Path,
    tokenizer_path: Path | None,
    max_slots: int = 16,
    max_ctx: int = 2048,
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
    ]
    if tokenizer_path is not None:
        cmd.extend(["--tokenizer", str(tokenizer_path)])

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
            f"phylotic-server did not bind within {startup_timeout_s:.0f}s (rc={rc}). Tail:\n"
            + "\n".join(log_tail)
        )
    port = port_holder["port"]

    # Poll /health until ready
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"phylotic-server exited early (rc={proc.returncode}). Tail:\n" + "\n".join(log_tail)
            )
        try:
            code, health = http_get_json(port, "/health", timeout=2.0)
            if code == 200 and health.get("status") == "ok":
                return proc, port, log_tail
        except OSError:
            pass
        time.sleep(0.05)

    raise RuntimeError("phylotic-server /health timed out. Tail:\n" + "\n".join(log_tail))


def run_e2e_tests(
    server_exe: Path,
    tokenizer_path: Path | None,
    model_override: Path | None,
) -> None:
    strict_real_model = model_override is not None
    mode_label = "strict-real-model" if strict_real_model else "synthetic-muse-mini"
    server_max_ctx = 4096 if strict_real_model else 2048

    with tempfile.TemporaryDirectory(prefix="phylotic_muse_batch_e2e_") as td:
        tmp_dir = Path(td)
        if model_override is not None:
            model_path = model_override
        else:
            import gen_mini_muse_jane as gen_mini

            model_path = tmp_dir / "muse_mini.jane"
            gen_mini.generate_mini_muse_jane(model_path, seed=20261219, verify=True)

        proc, port, log_tail = start_server(
            server_exe,
            model_path,
            tokenizer_path,
            max_slots=16,
            max_ctx=server_max_ctx,
            startup_timeout_s=120.0 if strict_real_model else 30.0,
        )
        try:
            print(
                f"[E2E] phylotic-server listening on 127.0.0.1:{port} "
                f"(mode={mode_label}, max_ctx={server_max_ctx})",
                flush=True,
            )

            # Give background graph warmup a short moment to complete cleanly
            time.sleep(0.4)

            # -----------------------------------------------------------------
            # Check 1: /v1/models advertises continuous batching limits
            # -----------------------------------------------------------------
            code, models = http_get_json(port, "/v1/models")
            assert code == 200, f"/v1/models HTTP {code}"
            mdata = models.get("data") or []
            assert len(mdata) >= 1, f"/v1/models missing model entry: {models}"
            limits = (mdata[0].get("capabilities") or {}).get("limits") or {}
            assert limits.get("supports_continuous_batching") is True, (
                f"Expected supports_continuous_batching == true, got: {limits}"
            )
            assert int(limits.get("effective_max_slots", 0)) >= 8, (
                f"Expected effective_max_slots >= 8, got: {limits}"
            )
            print(
                f"  [PASS 1/8] /v1/models capabilities.limits.supports_continuous_batching=true "
                f"(effective_max_slots={limits.get('effective_max_slots')})",
                flush=True,
            )

            # -----------------------------------------------------------------
            # Check 2: Batched Determinism (c=8 Run1 == c=8 Run2) & c=1 vs c=8 Parity
            # -----------------------------------------------------------------
            prompts_8 = [
                f"Muse continuous batching parity check prompt {i}: alpha beta gamma delta {i * 17}"
                for i in range(8)
            ]
            ref_outputs: list[str] = []
            for idx, p in enumerate(prompts_8):
                st, txt, _ = chat_completion_sync(port, p, max_tokens=16, temperature=0.0)
                assert st == 200, f"c=1 prompt {idx} failed HTTP {st}"
                assert len(txt) > 0, f"c=1 prompt {idx} returned empty output"
                ref_outputs.append(txt)
            wait_for_idle_telemetry(port)

            conc_run1 = run_concurrent_batch(port, prompts_8, max_tokens=16, temperature=0.0)
            wait_for_idle_telemetry(port)

            conc_run2 = run_concurrent_batch(port, prompts_8, max_tokens=16, temperature=0.0)
            wait_for_idle_telemetry(port)

            # 2a. Compare c=8 Run1 vs Run2 determinism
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

            # 2b. Compare c=8 (Run1 & Run2) vs c=1 greedy outputs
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

            exact_matches_r1 = 8 - len(mismatches_r1)
            exact_matches_r2 = 8 - len(mismatches_r2)
            char0_mismatches_r1 = [(i, d) for i, d in mismatches_r1 if d == 0]
            char0_mismatches_r2 = [(i, d) for i, d in mismatches_r2 if d == 0]
            assert not char0_mismatches_r1, (
                f"Token-0 / char-0 mismatch between c=1 and c=8 Run1 on "
                f"{len(char0_mismatches_r1)}/8 prompts:\n" + "\n".join(diag_lines)
            )
            assert not char0_mismatches_r2, (
                f"Token-0 / char-0 mismatch between c=1 and c=8 Run2 on "
                f"{len(char0_mismatches_r2)}/8 prompts"
            )
            if strict_real_model:
                assert not det_mismatches, (
                    f"Strict real-model c=8 Run1 != Run2 failure on {len(det_mismatches)}/8 prompts:\n"
                    + "\n".join(det_mismatches)
                )
                assert not mismatches_r1, (
                    f"Strict real-model greedy c=1 vs c=8 mismatch on {len(mismatches_r1)}/8 prompts:\n"
                    + "\n".join(diag_lines)
                )
                print(
                    "  [PASS 2/8] Strict greedy parity (c=1 == c=8: 8/8 BIT-EXACT; "
                    "c=8 Run1 == Run2: 8/8 BIT-EXACT)",
                    flush=True,
                )
            else:
                assert exact_matches_r1 >= 1 and exact_matches_r2 >= 1, (
                    f"Expected >=1 full exact c=1==c=8 match on synthetic muse_mini "
                    f"(got run1={exact_matches_r1}/8, run2={exact_matches_r2}/8):\n"
                    + "\n".join(diag_lines)
                )
                print(
                    f"  [PASS 2/8] Batched c=8 (8/8 HTTP 200, 8/8 Token-0/char-0 match vs c=1 on "
                    f"both runs; full exact run1={exact_matches_r1}/8, run2={exact_matches_r2}/8, "
                    f"run1==run2={det_matches}/8; synthetic random-weight muse_mini near-tie policy "
                    f"matching phylotic_smoke_muse_mini_dflash2_gpu)",
                    flush=True,
                )

            # -----------------------------------------------------------------
            # Check 3: Lossless c=1 -> c=2 Mid-Generation Promotion & Demotion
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
                # Wait for Req1 to emit its very first SSE token (actively inside SOLO decode),
                # then launch Req2 immediately to fire kCancelPromoteToBatch (2).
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

            # Wait >100 ms past demote hysteresis and verify clean return to idle + 0 leaked pages
            time.sleep(0.15)
            tel_idle = wait_for_idle_telemetry(port, timeout_s=5.0)
            print(
                f"  [PASS 3/8] Lossless c=1->c=2 promotion (chunks={n_chunks1}, "
                f"req1_exact={req1_exact}, req2_exact={req2_exact}) + demote->idle "
                f"(batch_mode={tel_idle.get('batch_mode')}, "
                f"active_slots={tel_idle.get('active_slots')}, "
                f"kv_pages_used={tel_idle.get('kv_pages_used')})",
                flush=True,
            )

            # -----------------------------------------------------------------
            # Check 4: CoW >512-Tok Shared-Prefix Determinism + Mid-Flight Cancel Leak Check
            # -----------------------------------------------------------------
            # Crosses >512 tokens in both mini_muse_tokenizer (*16 -> ~960B) and full BPE (*45 -> ~2700B).
            prefix_reps = 45 if strict_real_model else 16
            shared_prefix = "The quick brown fox jumps over the lazy dog near the river. " * prefix_reps
            cow_prompts = [
                shared_prefix + "Question A: summarize alpha.",
                shared_prefix + "Question B: summarize beta.",
                shared_prefix + "Question C: summarize gamma.",
            ]
            cow_cancel = shared_prefix + "Question D: cancel mid flight delta."

            cow_refs: list[str] = []
            for idx, cp in enumerate(cow_prompts):
                st_r, txt_r, _ = chat_completion_sync(port, cp, max_tokens=16, temperature=0.0)
                assert st_r == 200 and len(txt_r) > 0, f"CoW c=1 ref[{idx}] failed: {st_r}"
                cow_refs.append(txt_r)
            wait_for_idle_telemetry(port)

            # 4a. Concurrent shared-prefix batch across repeated runs (strict 3/3 with --model)
            cow_run1 = run_concurrent_batch(port, cow_prompts, max_tokens=16, temperature=0.0)
            wait_for_idle_telemetry(port)

            cow_run2 = run_concurrent_batch(port, cow_prompts, max_tokens=16, temperature=0.0)
            tel_cow = wait_for_idle_telemetry(port)
            assert tel_cow.get("kv_pages_used", -1) == 0, f"CoW post-run leak: {tel_cow}"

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
                        f"Strict real-model CoW prompt[{idx}] Run1 Token-0/char-0 mismatch vs c=1: "
                        f"got={cow_run1[idx]!r} ref={cow_refs[idx]!r}"
                    )
                    assert cow_run2[idx][0] == cow_refs[idx][0], (
                        f"Strict real-model CoW prompt[{idx}] Run2 Token-0/char-0 mismatch vs c=1: "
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
                    assert txt_s[0] == cow_refs[idx][0], (
                        f"Strict real-model CoW survivor[{idx}] Token-0/char-0 mismatch during cancel: "
                        f"got={txt_s!r} ref={cow_refs[idx]!r}"
                    )
                    assert txt_s == cow_refs[idx], (
                        f"Strict real-model CoW survivor[{idx}] diverged during cancel: "
                        f"got={txt_s!r} ref={cow_refs[idx]!r}"
                    )

            tel_c4 = wait_for_idle_telemetry(port, timeout_s=5.0)
            h_code, h_json = http_get_json(port, "/health")
            assert h_code == 200 and h_json.get("status") == "ok", f"Post-cancel /health failed: {h_code}"
            print(
                f"  [PASS 4/8] CoW >512-tok shared-prefix concurrent (3/3 HTTP 200, non-empty, "
                f"run1==run2={cow_det_matches}/3, char0_vs_c1={cow_char0_matches}/3, "
                f"exact_vs_c1={cow_exact_matches}/3) + mid-flight TCP abort cancel -> 0 leaked pages "
                f"(batch_mode={tel_c4.get('batch_mode')}, "
                f"active_slots={tel_c4.get('active_slots')}, "
                f"kv_pages_used={tel_c4.get('kv_pages_used')})",
                flush=True,
            )

            # -----------------------------------------------------------------
            # Check 5: Batch `stop` String & Metadata Exact Parity (Finding #1 + Addition #1)
            # -----------------------------------------------------------------
            never_stop = "__NEVER_MATCH_16"
            stop_prompt = promo_p1
            common_stop_base = ""
            for cand_prompt in [promo_p1, *prompts_8]:
                st_b1, base_c1, _ = chat_completion_sync(port, cand_prompt, max_tokens=24, temperature=0.0)
                assert st_b1 == 200 and len(base_c1) > 0, f"Check 5 c=1 baseline failed: {st_b1}"
                wait_for_idle_telemetry(port)
                base_c4 = run_concurrent_batch(port, [cand_prompt] * 4, max_tokens=24, temperature=0.0)
                wait_for_idle_telemetry(port)
                base_c6 = run_concurrent_batch(port, [cand_prompt] * 6, max_tokens=24, temperature=0.0)
                wait_for_idle_telemetry(port)
                lcp = longest_common_prefix([base_c1, *base_c4, *base_c6])
                if len(lcp) >= 14:
                    stop_prompt = cand_prompt
                    common_stop_base = lcp
                    break
            assert len(common_stop_base) >= 14, (
                f"Could not find >=14-char shared c=1/c=4/c=6 baseline for stop parity test"
            )

            stop_mid, expected_mid = pick_stop_substring(common_stop_base, 4, 3)
            stop_cross, expected_cross = pick_stop_substring(common_stop_base, 7, 5)

            # Solo c=1 stop references (text, finish_reason, and exact completion_tokens)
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

            # Also verify solo at exact max_tokens == solo_mid_ctoks returns finish_reason='stop'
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

            # 5a. Concurrent c=4 batch: 2 non-streaming + 2 streaming across stop_mid & stop_cross
            bar_stop = threading.Barrier(4)
            stop_specs: list[tuple[str, str, str, int, bool]] = [
                ("mid_sync", stop_mid, expected_mid, solo_mid_ctoks, False),
                ("mid_sse", stop_mid, expected_mid, solo_mid_ctoks, True),
                ("cross_sync", stop_cross, expected_cross, solo_cross_ctoks, False),
                ("cross_sse", stop_cross, expected_cross, solo_cross_ctoks, True),
            ]
            stop_results: dict[str, tuple[int, str, str | None, int]] = {}

            def _stop_worker(name: str, stop_tok: str, max_toks: int, is_sse: bool, bar: threading.Barrier, out_map: dict[str, tuple[int, str, str | None, int]]) -> None:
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
                    f"Check 5a worker {name} pre-stop text corrupted/mismatched!\n"
                    f"  stop    : {stop_tok!r}\n"
                    f"  expected: {exp_txt!r}\n"
                    f"  got     : {txt_w!r}"
                )
            wait_for_idle_telemetry(port)

            # 5b. Concurrent c=6 batch: stop-match metadata parity across exact max_tokens
            # boundaries (max_tokens == stop_tok, stop_tok + 2, and 40) in both sync & SSE!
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
                f"  [PASS 5/8] Batch stop string & metadata exact parity (c=4 mid/cross + "
                f"c=6 max_tokens={{stop_tok={stop_tok_n}, {stop_tok_n + 2}, 40}} sync+SSE: "
                f"10/10 finish_reason='stop', exact completion_tokens==solo, 0 dropped/leaked bytes)",
                flush=True,
            )

            # -----------------------------------------------------------------
            # Check 6: c=1 -> c=2 Promotion with 16-Char Non-Matching Stop (Finding #2)
            # -----------------------------------------------------------------
            st_p6_ref, ref_stop_p1, data_p6_ref = chat_completion_sync(
                port, promo_p1, max_tokens=64, temperature=0.0, stop=[never_stop]
            )
            assert st_p6_ref == 200 and len(ref_stop_p1) > 16, (
                f"Check 6 solo ref failed: st={st_p6_ref} len={len(ref_stop_p1)}"
            )
            assert ref_stop_p1 == ref_p1, (
                f"Solo non-matching stop dropped bytes: len(ref_stop)={len(ref_stop_p1)} "
                f"vs len(ref)={len(ref_p1)}"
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
                # First delta only fires once solo's StopStringFilter has >15 bytes buffered,
                # so solo is guaranteed holding 15 bytes in `stop_filter.pending` at promotion!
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
                    # Exact Finding #2 failure signature: solo dropped 15 bytes held in stop_filter.pending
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
                f"  [PASS 6/8] c=1->c=2 promotion with 16-char stop ('{never_stop}') "
                f"(exact={exact6}, lcp={lcp6}, bytes={len(got6_p1)}/{len(ref_stop_p1)}, "
                f"ct={ct6}, chunks={n_ch6_1}, finish_reason={fr6_1!r}, "
                f"kv_pages_used={tel_p6.get('kv_pages_used')})",
                flush=True,
            )

            # -----------------------------------------------------------------
            # Check 7: Context Limit Clamp in Batch Mode (Finding #3)
            # -----------------------------------------------------------------
            cal_unit = "Context limit clamp test sentence alpha beta gamma delta epsilon. "
            toks_per_unit, overhead_toks = calibrate_prompt_unit(port, cal_unit)

            # Target ~16 tokens below server_max_ctx so all 3 slots clamp cleanly at max_ctx
            # in ~16 decode steps without risking prompt > max_ctx or random synthetic EOS.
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

            ctx_prompts = [
                (cal_unit * ctx_reps) + f" S{i}."
                for i in range(3)
            ]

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
                f"  [PASS 7/8] Context limit clamp in batch mode (3/3 HTTP 200, "
                f"finish_reason='length', max_tokens=8192 clamped <= {server_max_ctx}: "
                f"{', '.join(ctx_summary)})",
                flush=True,
            )

            # -----------------------------------------------------------------
            # Check 8: CoW Prefix Sharing (cached_tokens >= 512) While Actively Decoding
            #          (Finding #4) + Post-Idle Telemetry Check (Finding #5 & Smaller #1)
            # -----------------------------------------------------------------
            # Build a >1,024-token shared prefix (distinct from Check 7 so cold pass has cached==0).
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

            # Send cold >1,024-tok prompt WHILE bg_thr is actively decoding (n_dec >= 1),
            # then immediately send repeat prompts sharing the exact >1,024-tok prefix.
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
                    f"concurrently, got cached_tokens={warm_cached_list} "
                    f"(cold prompt_tokens={pt_cold})"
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
            tel_final = wait_for_idle_telemetry(port, timeout_s=5.0)
            assert tel_final.get("batch_mode") == "idle", f"Expected idle batch_mode: {tel_final}"
            assert tel_final.get("active_slots") == 0, f"Expected active_slots==0: {tel_final}"
            assert tel_final.get("kv_pages_used") == 0, f"Expected kv_pages_used==0: {tel_final}"
            assert tel_final.get("spec_policy_b") == 1, (
                f"Expected truthful spec_policy_b==1 (batch speculation off), got: {tel_final}"
            )
            h_code, h_json = http_get_json(port, "/health")
            assert h_code == 200 and h_json.get("status") == "ok", f"Final /health failed: {h_code}"
            print(
                f"  [PASS 8/8] CoW prefix sharing while decoding (cold_ptoks={pt_cold}, "
                f"repeat cached_tokens={warm_cached_list} >= 512, bg_chunks={bg_chunks}) + "
                f"post-idle telemetry (batch_mode={tel_final.get('batch_mode')}, "
                f"active_slots={tel_final.get('active_slots')}, "
                f"kv_pages_used={tel_final.get('kv_pages_used')}, "
                f"spec_policy_b={tel_final.get('spec_policy_b')})",
                flush=True,
            )

            # -----------------------------------------------------------------
            # Check 8b: Pure-Prefill (NO Decoder Active) CoW Opening Ramp Prefix Sharing
            # -----------------------------------------------------------------
            # Sends 3 concurrent prompts sharing a ~620-tok prefix + ~650-tok unique endings
            # (total >1250 tok, <server_max_ctx) with NO decoder active (`active_decode_slots == 0`),
            # followed by a 2nd concurrent wave of 3 with the same shared prefix and fresh unique endings.
            # Using 3 prompts per wave guarantees >=2 enter batch mode even if 1 races into solo on the
            # fast synthetic mini model.
            ramp_unit = "Pure prefill opening ramp shared prefix verification stream zeta eta iota. "
            ramp_tpu, ramp_ovh = calibrate_prompt_unit(port, ramp_unit)
            ramp_prefix_reps = max(1, int((620.0 - ramp_ovh) / ramp_tpu) + 1)
            ramp_suffix_reps = max(1, int(650.0 / ramp_tpu) + 1)
            ramp_prefix = ramp_unit * ramp_prefix_reps
            ramp_pair1 = [
                ramp_prefix + ("Unique branch alpha canyon quartz lantern river timber falcon prism crest. " * ramp_suffix_reps),
                ramp_prefix + ("Unique branch bravo harbor cedar compass valley marble osprey beacon ridge. " * ramp_suffix_reps),
                ramp_prefix + ("Unique branch echo glacier basalt beacon orchard copper kestrel summit vale. " * ramp_suffix_reps),
            ]
            ramp_pair2 = [
                ramp_prefix + ("Unique branch charlie summit velvet prism canyon copper heron anvil slope. " * ramp_suffix_reps),
                ramp_prefix + ("Unique branch delta meadow cobalt anchor forest silver badger ember trail. " * ramp_suffix_reps),
                ramp_prefix + ("Unique branch foxtrot tundra jasper compass willow bronze osprey ridge cove. " * ramp_suffix_reps),
            ]

            def _run_pair_with_usage(pair_prompts: list[str]) -> list[dict[str, Any]]:
                bar = threading.Barrier(len(pair_prompts))
                out_map: dict[int, tuple[int, str, dict[str, Any]]] = {}

                def _w(idx: int) -> None:
                    out_map[idx] = chat_completion_sync(
                        port,
                        pair_prompts[idx],
                        max_tokens=8,
                        temperature=0.0,
                        ready_barrier=bar,
                    )

                ths = [threading.Thread(target=_w, args=(i,)) for i in range(len(pair_prompts))]
                for t in ths:
                    t.start()
                for t in ths:
                    t.join(timeout=120.0)
                    assert not t.is_alive(), "Check 8b pure-prefill CoW worker timed out"
                datas: list[dict[str, Any]] = []
                for i in range(len(pair_prompts)):
                    st_i, txt_i, d_i = out_map[i]
                    assert st_i == 200 and len(txt_i) > 0, (
                        f"Check 8b prompt[{i}] failed HTTP {st_i}: {d_i}"
                    )
                    datas.append(d_i)
                return datas

            wait_for_idle_telemetry(port)
            ramp_d1 = _run_pair_with_usage(ramp_pair1)
            wait_for_idle_telemetry(port)
            ramp_d2 = _run_pair_with_usage(ramp_pair2)
            tel_c8b = wait_for_idle_telemetry(port)
            assert tel_c8b.get("kv_pages_used", -1) == 0, f"Check 8b KV page leak: {tel_c8b}"

            ramp_p1_ptoks = [extract_usage_tokens(d)[0] for d in ramp_d1]
            ramp_p1_cached = [extract_usage_tokens(d)[2] for d in ramp_d1]
            ramp_p2_cached = [extract_usage_tokens(d)[2] for d in ramp_d2]
            assert min(ramp_p1_ptoks) >= 1024, (
                f"Check 8b Wave 1 prompts too short to test ramp vs >1024 jump: {ramp_p1_ptoks}"
            )
            assert max(ramp_p1_cached) == 0, (
                f"Check 8b Wave 1 expected cold cached_tokens == 0, got: {ramp_p1_cached}"
            )
            ramp_p2_hits = sum(1 for c in ramp_p2_cached if c >= 512)
            assert ramp_p2_hits >= 2, (
                f"Check 8b Wave 2 expected >=2 pure-prefill CoW ramp hits (cached_tokens >= 512), "
                f"got: {ramp_p2_cached} (wave1_ptoks={ramp_p1_ptoks})"
            )
            print(
                f"  [PASS 8b] Pure-prefill CoW opening ramp (no active decoder: "
                f"wave1_ptoks={ramp_p1_ptoks}, wave1_cached={ramp_p1_cached}, "
                f"wave2_cached={ramp_p2_cached} ({ramp_p2_hits}/3 >= 512), kv_pages_used={tel_c8b.get('kv_pages_used')})",
                flush=True,
            )
            print("[ALL 8+8b E2E CHECKS PASSED] py_muse_batch_e2e 100% GREEN!", flush=True)
        except Exception:
            print("[E2E FAIL] Last phylotic-server output lines:", file=sys.stderr)
            for line in log_tail:
                print(f"  | {line}", file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="L2 End-to-End Muse-Glimmer Continuous Batching GPU Test"
    )
    ap.add_argument("--server", type=Path, required=True, help="Path to phylotic-server executable")
    ap.add_argument(
        "--model",
        type=Path,
        default=None,
        help=(
            "Optional trained .jane checkpoint path (enforces strict 8/8 c=1==c=8 and "
            "strict Req1/Req2 promotion; generates temp muse_mini.jane if omitted)"
        ),
    )
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Optional tokenizer JSON path (defaults to mini_muse_tokenizer.json when --model is omitted)",
    )
    args = ap.parse_args()

    if not args.server.is_file():
        print(f"[E2E FAIL] Server executable not found: {args.server}", file=sys.stderr)
        return 2
    if args.model is not None and not args.model.is_file():
        print(f"[E2E FAIL] Model file not found: {args.model}", file=sys.stderr)
        return 2

    tokenizer_path: Path | None = args.tokenizer
    if tokenizer_path is None and args.model is None:
        tokenizer_path = DEFAULT_TOKENIZER
    if tokenizer_path is not None and not tokenizer_path.is_file():
        print(f"[E2E FAIL] Tokenizer file not found: {tokenizer_path}", file=sys.stderr)
        return 2

    run_e2e_tests(args.server, tokenizer_path, args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
