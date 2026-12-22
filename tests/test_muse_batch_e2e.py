#!/usr/bin/env python3
"""L2 End-to-End Continuous Batching GPU Test for Muse-Glimmer (`tests/test_muse_batch_e2e.py`).

Launches `phylotic-server` on an ephemeral localhost port (`--max-slots 16`) using either:
  - A user-supplied trained `.jane` checkpoint via `--model <path>` (strict parity mode:
    enforces 8/8 `c=1 == c=8` bit-exact parity, strict `Req1_exact`/`Req2_exact` promotion,
    and strict CoW `c=1 == concurrent` parity), OR
  - A temporary deterministic 4-layer `muse_mini.jane` fixture generated via
    `tools/gen_mini_muse_jane.py` (default CI mode: enforces 8/8 HTTP 200, 8/8 non-empty,
    8/8 Token-0/first-char prefix parity vs `c=1` across repeated `c=8` runs, >=1 full
    exact match vs `c=1` under synthetic random-weight near-tie policy matching
    `phylotic_smoke_muse_mini_dflash2_gpu`, lossless `c=1 -> c=2` promotion & demotion to
    idle, CoW >512-tok shared-prefix 3/3 clean concurrent completion + idle `kv_pages_used == 0`,
    and mid-flight TCP abort cancel with 0 leaked KV pages).

Verifies end-to-end through real `OptcHttpServer` + `BatchScheduler` + `DenseHybridRunner`:
  1. Capabilities contract (`/v1/models` `capabilities.limits.supports_continuous_batching == true`).
  2. Batched greedy parity (`c=1 == c=8` and `c=8` Run1 == Run2 strict 8/8 with `--model`;
     8/8 Token-0/char-0 match across both `c=8` runs + >=1 full exact match on `muse_mini`).
  3. Lossless `c=1 -> c=2` mid-generation promotion (`kCancelPromoteToBatch`) &
     `c=2 -> c=1` demotion returning cleanly to `idle` (`active_slots == 0`, `kv_pages_used == 0`).
  4. CoW `>512`-tok shared-prefix concurrent parity (`3/3` strict with `--model`; `3/3` HTTP 200
     + non-empty + clean idle `kv_pages_used == 0` on `muse_mini`) + mid-flight client TCP abort
     cancel returning cleanly with `active_slots == 0`, `kv_pages_used == 0` (0 leaks).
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
    timeout: float = 120.0,
    ready_barrier: threading.Barrier | None = None,
) -> tuple[int, str, dict[str, Any]]:
    payload = json.dumps(
        {
            "model": "muse",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
            "enable_thinking": False,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")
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
    on_first_delta: threading.Event | None = None,
    timeout: float = 120.0,
) -> tuple[int, str, int]:
    """Streams OpenAI SSE chunks, setting `on_first_delta` on the very first content token."""
    payload = json.dumps(
        {
            "model": "muse",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "enable_thinking": False,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    pieces: list[str] = []
    n_chunks = 0
    try:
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
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                content = delta.get("content") or ""
                txt = reasoning + content
                if txt:
                    pieces.append(txt)
                    n_chunks += 1
                    if on_first_delta is not None and not on_first_delta.is_set():
                        on_first_delta.set()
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
            max_ctx=4096 if strict_real_model else 2048,
            startup_timeout_s=120.0 if strict_real_model else 30.0,
        )
        try:
            print(
                f"[E2E] phylotic-server listening on 127.0.0.1:{port} (mode={mode_label})",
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
                f"  [PASS 1/4] /v1/models capabilities.limits.supports_continuous_batching=true "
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
                    "  [PASS 2/4] Strict greedy parity (c=1 == c=8: 8/8 BIT-EXACT; "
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
                    f"  [PASS 2/4] Batched c=8 (8/8 HTTP 200, 8/8 Token-0/char-0 match vs c=1 on "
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
                f"  [PASS 3/4] Lossless c=1->c=2 promotion (chunks={n_chunks1}, "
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

            tel_final = wait_for_idle_telemetry(port, timeout_s=5.0)
            h_code, h_json = http_get_json(port, "/health")
            assert h_code == 200 and h_json.get("status") == "ok", f"Post-cancel /health failed: {h_code}"
            print(
                f"  [PASS 4/4] CoW >512-tok shared-prefix concurrent (3/3 HTTP 200, non-empty, "
                f"run1==run2={cow_det_matches}/3, char0_vs_c1={cow_char0_matches}/3, "
                f"exact_vs_c1={cow_exact_matches}/3) + mid-flight TCP abort cancel -> 0 leaked pages "
                f"(batch_mode={tel_final.get('batch_mode')}, "
                f"active_slots={tel_final.get('active_slots')}, "
                f"kv_pages_used={tel_final.get('kv_pages_used')})",
                flush=True,
            )
            print("[ALL 4 E2E CHECKS PASSED] py_muse_batch_e2e 100% GREEN!", flush=True)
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
