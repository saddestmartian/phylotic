#!/usr/bin/env python3
"""Canonical Phylotic Paired Benchmark & Verifier Harness (`bench_paired_v2.py`).

Implements Devloop Shift-Left & `/inference-loop` benchmark invariants for `phylotic-server`:
  - **File-redirected server logs ONLY:** Opens log files on disk (`stdout=logf, stderr=logf`),
    never `subprocess.PIPE` on server processes (eliminates pipe-buffer deadlocks on Windows).
  - **Strict timeouts & clean teardown:** Boot (`/health`) timeout, per-request HTTP timeout,
    per-stage wall-clock timeout, and guaranteed process-tree teardown on exit/timeout
    (graceful terminate -> Windows `taskkill /PID ... /T /F` / POSIX `killpg` -> `kill`).
  - **Single-GPU pre-flight guard:** Verifies no `llama-swap` lane holds the GPU
    (`http://127.0.0.1:8090/running` empty or unreachable) and no competing `phylotic-server`
    process is running before launching benchmarks.
  - **SHA-256 binary reuse (`--expect-sha256` / `--print-sha256`):** Computes and logs the exact
    SHA-256 digest of the target `phylotic-server` binary before every run, optionally asserting
    an author-provided hash so independent verifiers can reuse a verified binary without a
    redundant clean compile.
  - **Subcommands:**
      * `paired`      — Canonical `CTL1 -> CAND -> CTL2` paired A/B harness with `CTL1 == CTL2`
                        drift gate (`<= 0.5%` default) and separated `t/s`, `ms/r`, `emit/r`.
      * `warm-ttft`   — Short Cold TTFT (`<128` tok) + 2-turn warm prefix TTFT (Turn 1 cold
                        prefill -> Turn 2 warm prefix hit + delta).
      * `depth-panel` — Cold prefill (`pp/s`), warm TTFT (`ms`), and decode (`t/s`, `ms/r`,
                        `emit/r`) across configurable context depths with optional needle checks.
      * `sam`         — Code-edit `SAM K=63` throughput + exactness check (repeatability and
                        optional `--verify-no-sam` exact parity).
      * `step5b-gates` (or `--step5b-gates`) — Permanent Track D D7 Step 5b regression gates
                        (`cold==warm`, seeded sampling invariance, `SAM K=63` isolation, and
                        optional `2x` hot-swap VRAM leak gate) against live servers.

Pure Python standard library (zero third-party dependencies).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import importlib.util
import io
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 2
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8192
DEFAULT_SWAP_URL = "http://127.0.0.1:8090/running"
DEFAULT_BOOT_TIMEOUT_S = 180.0
DEFAULT_REQUEST_TIMEOUT_S = 300.0
DEFAULT_STAGE_TIMEOUT_S = 1800.0
DEFAULT_DRIFT_THRESHOLD_PCT = 0.5


# ---------------------------------------------------------------------------
# SHA-256 Binary Verification & Reuse
# ---------------------------------------------------------------------------


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Computes lowercase hex SHA-256 digest of a file using streaming reads."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Binary not found: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def normalize_sha256(raw: str) -> str:
    """Normalizes a user-supplied SHA-256 string (strips whitespace and optional 'sha256:' prefix)."""
    s = raw.strip().lower()
    if s.startswith("sha256:"):
        s = s[len("sha256:") :].strip()
    if not re.fullmatch(r"[0-9a-f]{64}", s):
        raise ValueError(f"Invalid SHA-256 digest (expected 64 hex chars): {raw!r}")
    return s


@dataclass
class BinaryIdentity:
    path: str
    name: str
    sha256: str
    size_bytes: int
    expected_sha256: str | None = None
    verified: bool = True


def verify_binary_sha256(
    path: Path,
    expect_sha256: str | None = None,
    label: str = "binary",
) -> BinaryIdentity:
    """Computes binary SHA-256 and optionally asserts it matches `expect_sha256`."""
    p = Path(path)
    actual = compute_file_sha256(p)
    size_bytes = p.stat().st_size
    expected_norm: str | None = None
    if expect_sha256:
        expected_norm = normalize_sha256(expect_sha256)
        if actual != expected_norm:
            raise ValueError(
                f"SHA-256 mismatch for {label} ({p}):\n"
                f"  expected: {expected_norm}\n"
                f"  actual:   {actual}"
            )
    return BinaryIdentity(
        path=str(p.resolve()),
        name=p.name,
        sha256=actual,
        size_bytes=size_bytes,
        expected_sha256=expected_norm,
        verified=True,
    )


# ---------------------------------------------------------------------------
# Single-GPU Pre-Flight Guard
# ---------------------------------------------------------------------------


def check_swap_idle(url: str = DEFAULT_SWAP_URL, timeout_s: float = 2.0) -> dict[str, Any]:
    """Verifies no llama-swap lane holds the GPU (`running` empty or daemon unreachable)."""
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
    except (urllib.error.URLError, ConnectionRefusedError, TimeoutError, OSError):
        return {"url": url, "status": "unreachable_ok", "running": []}

    if not raw:
        return {"url": url, "status": "empty_ok", "running": []}

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {"url": url, "status": "non_json_ok", "running": []}

    running = data.get("running", data) if isinstance(data, dict) else data
    if isinstance(running, list) and len(running) == 0:
        return {"url": url, "status": "idle_ok", "running": []}
    if running:
        raise RuntimeError(
            f"GPU pre-flight guard FAILED: active model(s) reported by {url}: {running}. "
            f"Unload active swap lane(s) first or pass --skip-gpu-guard."
        )
    return {"url": url, "status": "idle_ok", "running": []}


def find_competing_server_processes(
    process_names: tuple[str, ...] = ("phylotic-server.exe", "phylotic-server"),
) -> list[dict[str, Any]]:
    """Detects any already-running `phylotic-server` processes on Windows or POSIX."""
    found: list[dict[str, Any]] = []
    my_pid = os.getpid()

    if os.name == "nt":
        for name in process_names:
            if not name.lower().endswith(".exe"):
                continue
            try:
                res = subprocess.run(
                    ["tasklist", "/FI", f"IMAGENAME eq {name}", "/FO", "CSV", "/NH"],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                continue
            out = (res.stdout or "").strip()
            if not out or out.upper().startswith("INFO:"):
                continue
            reader = csv.reader(io.StringIO(out))
            for row in reader:
                if len(row) >= 2 and row[0].strip().lower() == name.lower():
                    try:
                        pid = int(row[1].strip())
                    except ValueError:
                        pid = -1
                    if pid != my_pid:
                        found.append({"name": row[0].strip(), "pid": pid})
    else:
        for name in process_names:
            if name.lower().endswith(".exe"):
                continue
            try:
                res = subprocess.run(
                    ["pgrep", "-x", name],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                continue
            for line in (res.stdout or "").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    pid = int(line)
                except ValueError:
                    continue
                if pid != my_pid:
                    found.append({"name": name, "pid": pid})
    return found


def run_gpu_preflight_guard(
    *,
    swap_url: str = DEFAULT_SWAP_URL,
    skip_gpu_guard: bool = False,
    check_processes: bool = True,
) -> dict[str, Any]:
    """Runs single-GPU pre-flight checks: swap daemon idle + zero competing phylotic-server."""
    if skip_gpu_guard:
        return {"skipped": True, "swap": {"status": "skipped"}, "competing_servers": []}

    swap_info = check_swap_idle(url=swap_url)
    competing: list[dict[str, Any]] = []
    if check_processes:
        competing = find_competing_server_processes()
        if competing:
            desc = ", ".join(f"{p['name']}(pid={p['pid']})" for p in competing)
            raise RuntimeError(
                f"GPU pre-flight guard FAILED: competing phylotic-server process(es) detected: {desc}. "
                f"Stop existing server(s) first or pass --skip-gpu-guard."
            )
    return {"skipped": False, "swap": swap_info, "competing_servers": competing}


# ---------------------------------------------------------------------------
# Process-Tree Teardown & File-Redirected Server Process Manager
# ---------------------------------------------------------------------------


def kill_process_tree(proc: subprocess.Popen[Any], grace_timeout_s: float = 5.0) -> None:
    """Cleanly terminates a subprocess and its entire process tree with OS-native fallback."""
    if proc is None:
        return
    if proc.poll() is not None:
        return

    pid = proc.pid
    if os.name == "nt":
        # On Windows, Popen.terminate() only kills the top-level PID (leaving child
        # processes orphaned). Use `taskkill /PID <pid> /T /F` to reap the whole tree
        # cleanly, with terminate()/kill() fallback if taskkill is unavailable.
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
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
            if proc.poll() is not None:
                return
        except Exception:
            pass
    else:
        try:
            proc.terminate()
            proc.wait(timeout=grace_timeout_s)
            if proc.poll() is not None:
                return
        except Exception:
            pass
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except Exception:
            pass

    if proc.poll() is None:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=5.0)
    except Exception:
        pass


def _extract_response_socket(resp: Any) -> Any | None:
    """Extracts the underlying socket from a urllib/http.client response wrapper if present."""
    cur = resp
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if hasattr(cur, "settimeout") and callable(cur.settimeout):
            return cur
        sock = getattr(cur, "_sock", None)
        if sock is not None and hasattr(sock, "settimeout") and callable(sock.settimeout):
            return sock
        nxt = getattr(cur, "raw", None)
        if nxt is not None and id(nxt) not in seen:
            cur = nxt
            continue
        nxt = getattr(cur, "fp", None)
        if nxt is not None and id(nxt) not in seen:
            cur = nxt
            continue
        break
    return None


def _read_response_bytes_with_deadline(
    resp: Any,
    deadline: float,
    *,
    context: str = "HTTP response",
    chunk_size: int = 4096,
) -> bytes:
    """Reads a full HTTP response body in bounded chunks while enforcing a wall-clock deadline."""
    sock = _extract_response_socket(resp)
    read_fn = getattr(resp, "read1", None) or resp.read
    chunks: list[bytes] = []
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError(f"{context} exceeded wall-clock deadline.")
        if sock is not None:
            try:
                sock.settimeout(max(1e-6, remaining))
            except OSError:
                pass
        try:
            chunk = read_fn(chunk_size)
        except TimeoutError as exc:
            raise TimeoutError(f"{context} timed out while reading response body.") from exc
        if not chunk:
            break
        chunks.append(chunk)
        if time.monotonic() > deadline:
            raise TimeoutError(f"{context} exceeded wall-clock deadline.")
    return b"".join(chunks)


def _iter_sse_lines_with_deadline(
    resp: Any,
    deadline: float,
    *,
    context: str = "SSE response",
    chunk_size: int = 4096,
) -> Iterator[str]:
    """Yields decoded SSE lines using bounded chunk reads and dynamic wall-clock socket deadlines."""
    sock = _extract_response_socket(resp)
    read_fn = getattr(resp, "read1", None) or resp.read
    buf = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError(f"{context} exceeded wall-clock deadline.")
        if sock is not None:
            try:
                sock.settimeout(max(1e-6, remaining))
            except OSError:
                pass
        try:
            chunk = read_fn(chunk_size)
        except TimeoutError as exc:
            raise TimeoutError(f"{context} timed out while reading stream.") from exc
        if not chunk:
            if buf:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{context} exceeded wall-clock deadline.")
                yield buf.decode("utf-8", errors="replace").strip()
            break
        buf.extend(chunk)
        if time.monotonic() > deadline:
            raise TimeoutError(f"{context} exceeded wall-clock deadline.")
        while True:
            nl = buf.find(b"\n")
            if nl < 0:
                break
            raw_line = bytes(buf[:nl])
            del buf[: nl + 1]
            if time.monotonic() > deadline:
                raise TimeoutError(f"{context} exceeded wall-clock deadline.")
            yield raw_line.decode("utf-8", errors="replace").strip()


def http_get_json(url: str, timeout_s: float = 5.0) -> dict[str, Any]:
    """Issues an HTTP GET request and decodes JSON response."""
    deadline = time.monotonic() + float(timeout_s)
    initial_timeout = deadline - time.monotonic()
    if initial_timeout <= 0.0:
        raise TimeoutError(f"GET {url} exceeded wall-clock deadline.")
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=max(1e-6, initial_timeout)) as resp:
            raw = _read_response_bytes_with_deadline(resp, deadline, context=f"GET {url}").decode("utf-8")
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise TimeoutError(f"GET {url} timed out after {timeout_s:.1f}s") from exc
        raise
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object from {url}, got {type(obj).__name__}")
    return obj


def http_post_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Issues an HTTP POST with JSON body and decodes JSON response."""
    deadline = time.monotonic() + float(timeout_s)
    initial_timeout = deadline - time.monotonic()
    if initial_timeout <= 0.0:
        raise TimeoutError(f"POST {url} exceeded wall-clock deadline.")
    body = json.dumps(payload if payload is not None else {}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=max(1e-6, initial_timeout)) as resp:
            raw = _read_response_bytes_with_deadline(resp, deadline, context=f"POST {url}").decode("utf-8")
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise TimeoutError(f"POST {url} timed out after {timeout_s:.1f}s") from exc
        raise
    obj = json.loads(raw) if raw.strip() else {}
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object from {url}, got {type(obj).__name__}")
    return obj


class ServerProcess:
    """Context manager for `phylotic-server` with strict file-redirected logs and clean teardown.

    NEVER uses `subprocess.PIPE` — opens `log_path` on disk and passes `stdout=logf, stderr=logf`.
    """

    def __init__(
        self,
        cmd: list[str],
        host: str,
        port: int,
        log_path: Path,
        boot_timeout_s: float = DEFAULT_BOOT_TIMEOUT_S,
        extra_env: dict[str, str] | None = None,
        health_poll_interval_s: float = 0.25,
    ):
        self.cmd = list(cmd)
        self.host = host
        self.port = int(port)
        self.log_path = Path(log_path)
        self.boot_timeout_s = float(boot_timeout_s)
        self.extra_env = dict(extra_env or {})
        self.health_poll_interval_s = float(health_poll_interval_s)
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None
        self.health_info: dict[str, Any] = {}
        self.boot_ms: float = 0.0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def tail_log(self, max_lines: int = 40) -> str:
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[-max_lines:])
        except OSError:
            return "<log unavailable>"

    def __enter__(self) -> "ServerProcess":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # File-redirected server logs ONLY — never subprocess.PIPE!
        self._log_fh = self.log_path.open("wb")
        env = os.environ.copy()
        env.update(self.extra_env)

        popen_kwargs: dict[str, Any] = {
            "stdout": self._log_fh,
            "stderr": self._log_fh,
            "env": env,
        }
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            if creationflags:
                popen_kwargs["creationflags"] = creationflags
        else:
            popen_kwargs["start_new_session"] = True

        t0 = time.perf_counter()
        try:
            self._proc = subprocess.Popen(self.cmd, **popen_kwargs)

            deadline = time.monotonic() + self.boot_timeout_s
            health_url = f"{self.base_url}/health"
            while time.monotonic() < deadline:
                rc = self._proc.poll()
                if rc is not None:
                    self._cleanup()
                    raise RuntimeError(
                        f"Server exited early (exit_code={rc}) before /health became ready.\n"
                        f"Command: {' '.join(self.cmd)}\n"
                        f"--- Last log lines ({self.log_path}) ---\n{self.tail_log()}"
                    )
                remaining = max(0.2, min(2.0, deadline - time.monotonic()))
                try:
                    health = http_get_json(health_url, timeout_s=remaining)
                    if health.get("status") == "ok":
                        self.health_info = health
                        self.boot_ms = (time.perf_counter() - t0) * 1000.0
                        return self
                except Exception:
                    pass
                sleep_s = min(self.health_poll_interval_s, max(0.0, deadline - time.monotonic()))
                if sleep_s > 0:
                    time.sleep(sleep_s)

            self._cleanup()
            raise TimeoutError(
                f"Server did not pass /health on {self.base_url} within {self.boot_timeout_s:.1f}s.\n"
                f"--- Last log lines ({self.log_path}) ---\n{self.tail_log()}"
            )
        except BaseException:
            self._cleanup()
            raise

    def _cleanup(self) -> None:
        if self._proc is not None:
            kill_process_tree(self._proc)
            self._proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.flush()
            except Exception:
                pass
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._cleanup()


# ---------------------------------------------------------------------------
# Stage Deadline Budget & HTTP Inference Client
# ---------------------------------------------------------------------------


class StageBudget:
    """Tracks a strict wall-clock timeout for an entire benchmark stage."""

    def __init__(self, stage_name: str, timeout_s: float):
        self.stage_name = stage_name
        self.timeout_s = float(timeout_s)
        self._deadline = time.monotonic() + self.timeout_s

    @property
    def deadline(self) -> float:
        return self._deadline

    def remaining_s(self) -> float:
        rem = self._deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError(
                f"Stage '{self.stage_name}' exceeded total stage timeout of {self.timeout_s:.1f}s."
            )
        return rem

    def effective_request_timeout(self, request_timeout_s: float) -> float:
        return min(float(request_timeout_s), self.remaining_s())


@dataclass
class ChatSample:
    text: str
    content: str
    reasoning: str
    wall_ms: float
    client_ttft_ms: float
    prompt_n: int
    cache_n: int
    uncached_n: int
    predicted_n: int
    prompt_ms: float
    decode_ms: float
    prompt_per_second: float
    predicted_per_second: float
    ms_per_round: float
    spec_emit_per_round: float
    spec_rounds: int
    spec_accepted: int
    dmtp_rounds: int
    sam_rounds: int
    t1_tail_rounds: int
    raw_timings: dict[str, Any] = field(default_factory=dict)


def extract_metrics_from_timings(
    timings: dict[str, Any],
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalizes Phylotic `/v1/chat/completions` & `/v1/telemetry` timings fields.

    Explicitly separates `predicted_per_second` (`t/s`), `ms_per_round` (`ms/r`), and
    `spec_emit_per_round` (`emit/r`) with clean fallbacks when only raw counters are present.
    """
    usage = usage or {}
    prompt_details = usage.get("prompt_tokens_details") or {}

    prompt_n = int(timings.get("prompt_n", usage.get("prompt_tokens", 0)) or 0)
    cache_n = int(timings.get("cache_n", prompt_details.get("cached_tokens", 0)) or 0)
    uncached_n = max(0, prompt_n - cache_n)
    predicted_n = int(timings.get("predicted_n", usage.get("completion_tokens", 0)) or 0)

    prompt_ms = float(timings.get("prompt_ms", 0.0) or 0.0)
    decode_ms = float(timings.get("decode_ms", timings.get("predicted_ms", 0.0)) or 0.0)

    prompt_per_second = float(timings.get("prompt_per_second", 0.0) or 0.0)
    if prompt_per_second <= 0.0 and prompt_ms > 0.0 and uncached_n > 0:
        prompt_per_second = 1000.0 * uncached_n / prompt_ms

    predicted_per_second = float(timings.get("predicted_per_second", 0.0) or 0.0)
    if predicted_per_second <= 0.0 and decode_ms > 0.0 and predicted_n > 0:
        predicted_per_second = 1000.0 * predicted_n / decode_ms

    spec_rounds = int(timings.get("spec_rounds", timings.get("draft_rounds", 0)) or 0)
    spec_accepted = int(timings.get("spec_accepted", timings.get("draft_n_accepted", 0)) or 0)
    dmtp_rounds = int(timings.get("dmtp_rounds", 0) or 0)
    sam_rounds = int(timings.get("sam_rounds", 0) or 0)
    t1_tail_rounds = int(timings.get("t1_tail_rounds", 0) or 0)

    ms_per_round = float(timings.get("ms_per_round", 0.0) or 0.0)
    if ms_per_round <= 0.0 and spec_rounds > 0 and decode_ms > 0.0:
        ms_per_round = decode_ms / spec_rounds

    spec_emit_per_round = float(timings.get("spec_emit_per_round", 0.0) or 0.0)
    if spec_emit_per_round <= 0.0 and spec_rounds > 0:
        if predicted_n > 0 and spec_accepted == 0:
            spec_emit_per_round = predicted_n / spec_rounds
        else:
            spec_emit_per_round = (spec_accepted + spec_rounds) / spec_rounds

    return {
        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "uncached_n": uncached_n,
        "predicted_n": predicted_n,
        "prompt_ms": prompt_ms,
        "decode_ms": decode_ms,
        "prompt_per_second": prompt_per_second,
        "predicted_per_second": predicted_per_second,
        "ms_per_round": ms_per_round,
        "spec_emit_per_round": spec_emit_per_round,
        "spec_rounds": spec_rounds,
        "spec_accepted": spec_accepted,
        "dmtp_rounds": dmtp_rounds,
        "sam_rounds": sam_rounds,
        "t1_tail_rounds": t1_tail_rounds,
    }


def reset_server_telemetry(base_url: str, timeout_s: float = 10.0) -> bool:
    """Calls `POST /v1/telemetry/reset` on a running Phylotic server."""
    try:
        resp = http_post_json(f"{base_url.rstrip('/')}/v1/telemetry/reset", {}, timeout_s=timeout_s)
        return bool(resp.get("reset", resp.get("status") == "ok"))
    except Exception:
        return False


def fetch_server_telemetry(base_url: str, timeout_s: float = 10.0) -> dict[str, Any]:
    """Fetches `GET /v1/telemetry` JSON snapshot."""
    try:
        return http_get_json(f"{base_url.rstrip('/')}/v1/telemetry", timeout_s=timeout_s)
    except Exception:
        return {}


def post_chat_completion(
    base_url: str,
    payload: dict[str, Any],
    timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
    *,
    stage_budget: StageBudget | None = None,
) -> ChatSample:
    """Sends `POST /v1/chat/completions` (non-streaming or SSE) with strict deadline enforcement."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    req_deadline = time.monotonic() + float(timeout_s)
    deadline = min(req_deadline, stage_budget.deadline) if stage_budget is not None else req_deadline
    initial_timeout = deadline - time.monotonic()
    if initial_timeout <= 0.0:
        raise TimeoutError(f"Chat completion request to {url} exceeded deadline before sending.")
    is_stream = bool(payload.get("stream", False))

    if is_stream:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        timings: dict[str, Any] = {}
        usage: dict[str, Any] = {}
        first_tok_ms = 0.0
        try:
            with urllib.request.urlopen(req, timeout=max(1e-6, initial_timeout)) as resp:
                for line in _iter_sse_lines_with_deadline(
                    resp,
                    deadline,
                    context=f"SSE chat completion ({url})",
                ):
                    if not line.startswith("data:"):
                        continue
                    data_s = line[5:].strip()
                    if data_s == "[DONE]":
                        break
                    try:
                        ev = json.loads(data_s)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(ev, dict):
                        continue
                    if ev.get("error"):
                        raise RuntimeError(f"Server error event: {ev['error']}")
                    if isinstance(ev.get("timings"), dict):
                        timings = ev["timings"]
                    if isinstance(ev.get("usage"), dict):
                        usage = ev["usage"]
                    choices = ev.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        rc = delta.get("reasoning_content")
                        ct = delta.get("content")
                        if isinstance(rc, str) and rc:
                            if first_tok_ms == 0.0:
                                first_tok_ms = (time.perf_counter() - t0) * 1000.0
                            reasoning_parts.append(rc)
                        if isinstance(ct, str) and ct:
                            if first_tok_ms == 0.0:
                                first_tok_ms = (time.perf_counter() - t0) * 1000.0
                            content_parts.append(ct)
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise TimeoutError(f"SSE request to {url} timed out after {timeout_s:.1f}s") from exc
            raise
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if time.monotonic() > deadline:
            raise TimeoutError(f"SSE chat completion exceeded {timeout_s:.1f}s timeout.")
        if not timings:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError(f"SSE chat completion exceeded {timeout_s:.1f}s timeout.")
            tel = fetch_server_telemetry(base_url, timeout_s=min(5.0, rem))
            if isinstance(tel.get("last_timings"), dict):
                timings = tel["last_timings"]
        reasoning = "".join(reasoning_parts)
        content = "".join(content_parts)
        text = (reasoning + content) if reasoning else content
        norm = extract_metrics_from_timings(timings, usage)
        client_ttft_ms = first_tok_ms if first_tok_ms > 0.0 else norm["prompt_ms"]
        return ChatSample(
            text=text,
            content=content,
            reasoning=reasoning,
            wall_ms=wall_ms,
            client_ttft_ms=client_ttft_ms,
            raw_timings=timings,
            **norm,
        )

    try:
        with urllib.request.urlopen(req, timeout=max(1e-6, initial_timeout)) as resp:
            raw = _read_response_bytes_with_deadline(
                resp,
                deadline,
                context=f"HTTP chat completion ({url})",
            ).decode("utf-8")
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise TimeoutError(f"HTTP request to {url} timed out after {timeout_s:.1f}s") from exc
        raise
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if time.monotonic() > deadline:
        raise TimeoutError(f"Chat completion exceeded {timeout_s:.1f}s timeout.")
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object from {url}, got {type(obj).__name__}")
    if obj.get("error"):
        raise RuntimeError(f"Server error response: {obj['error']}")
    choices = obj.get("choices") or []
    reasoning = ""
    content = ""
    if choices:
        msg = choices[0].get("message") or {}
        reasoning = str(msg.get("reasoning_content") or "")
        content = str(msg.get("content") or "")
    text = (reasoning + content) if reasoning else content
    timings = obj.get("timings") if isinstance(obj.get("timings"), dict) else {}
    usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
    if not timings:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError(f"Chat completion exceeded {timeout_s:.1f}s timeout.")
        tel = fetch_server_telemetry(base_url, timeout_s=min(5.0, rem))
        if isinstance(tel.get("last_timings"), dict):
            timings = tel["last_timings"]
    norm = extract_metrics_from_timings(timings, usage)
    return ChatSample(
        text=text,
        content=content,
        reasoning=reasoning,
        wall_ms=wall_ms,
        client_ttft_ms=norm["prompt_ms"] if norm["prompt_ms"] > 0.0 else wall_ms,
        raw_timings=timings,
        **norm,
    )


# ---------------------------------------------------------------------------
# Prompt Builders, Depth Parsing & Exactness Utilities
# ---------------------------------------------------------------------------


def parse_depth_token(spec: str) -> int:
    """Parses depth spec such as '1k', '64K', '1m', or '88800' into an integer token count."""
    s = spec.strip().lower().replace("_", "").replace(",", "")
    if not s:
        raise ValueError("Empty depth specification")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([km]?)", s)
    if not m:
        raise ValueError(f"Invalid depth token spec: {spec!r}")
    val = float(m.group(1))
    unit = m.group(2)
    if unit == "k":
        return max(1, int(round(val * 1024)))
    if unit == "m":
        return max(1, int(round(val * 1024 * 1024)))
    return max(1, int(round(val)))


def format_depth_label(tokens: int) -> str:
    if tokens >= 1024 * 1024 and tokens % (1024 * 1024) == 0:
        return f"{tokens // (1024 * 1024)}M"
    if tokens >= 1024 and tokens % 1024 == 0:
        return f"{tokens // 1024}K"
    if tokens >= 1000:
        return f"{tokens / 1000.0:.1f}K"
    return str(tokens)


def first_token_divergence(a: str, b: str) -> tuple[int, int, str, str]:
    """Returns `(first_div_tok_idx, common_prefix_chars, snippet_a, snippet_b)`."""
    toks_a = a.split()
    toks_b = b.split()
    div_tok = min(len(toks_a), len(toks_b))
    for i, (ta, tb) in enumerate(zip(toks_a, toks_b)):
        if ta != tb:
            div_tok = i
            break
    common_chars = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        common_chars += 1
    lo = max(0, common_chars - 24)
    return div_tok, common_chars, a[lo : common_chars + 48], b[lo : common_chars + 48]


def build_depth_prompt(
    target_tokens: int,
    *,
    nonce: str = "",
    needles: list[dict[str, Any]] | None = None,
    question: str = "Summarize the key telemetry status in two concise sentences.",
) -> str:
    """Constructs a deterministic filler prompt of approximately `target_tokens` tokens."""
    # ~26 tokens per line of structured telemetry log filler.
    unit = (
        "Telemetry record: compute tile active, thermal margin nominal, "
        "memory bus checksum verified, ring cursor advancing cleanly.\n"
    )
    prefix = f"[run-nonce:{nonce}]\n" if nonce else ""
    n_lines = max(4, int(round(target_tokens / 26.0)))
    lines = [f"[{i:06d}] {unit}" for i in range(n_lines)]
    for nd in needles or []:
        frac = float(nd.get("position_frac", 0.5))
        idx = max(0, min(n_lines - 1, int(round(frac * (n_lines - 1)))))
        lines[idx] = f"[{idx:06d}] IMPORTANT RECORD: {nd['fact']}\n"
    return prefix + "".join(lines) + "\nQuestion: " + question


def default_needles_for_depth(target_tokens: int) -> tuple[list[dict[str, Any]], str]:
    """Returns deterministic needle specs matching Phylotic depth-panel conventions."""
    tag = format_depth_label(target_tokens).replace(".", "P")
    if target_tokens >= 512 * 1024:
        needles = [
            {
                "position_frac": 0.15,
                "fact": f"The Station Alpha verification code is PHYLOTIC-{tag}-1589.",
                "expected": f"PHYLOTIC-{tag}-1589",
            },
            {
                "position_frac": 0.50,
                "fact": f"The Sector Meridian calibration key is PHYLOTIC-{tag}-4721.",
                "expected": f"PHYLOTIC-{tag}-4721",
            },
            {
                "position_frac": 0.85,
                "fact": f"The Trench Horizon relay token is PHYLOTIC-{tag}-9034.",
                "expected": f"PHYLOTIC-{tag}-9034",
            },
        ]
        question = (
            "List the exact Station Alpha verification code, Sector Meridian calibration key, "
            "and Trench Horizon relay token mentioned above, then give a 2-sentence summary."
        )
        return needles, question

    code = f"PHYLOTIC-{tag}-7913"
    needles = [
        {
            "position_frac": 0.52,
            "fact": f"The archive verification passcode is {code}.",
            "expected": code,
        }
    ]
    question = (
        "State the exact archive verification passcode mentioned above first, "
        "then write a concise 2-sentence technical summary."
    )
    return needles, question


DEFAULT_PAIRED_PROMPT = (
    "Write a detailed technical explanation of paged KV caches, speculative decoding "
    "verification trees, and warp-level matrix multiply-accumulate scheduling on modern GPUs."
)


DEFAULT_SAM_SOURCE_SNIPPET = """\
#include <cstdint>
#include <cstddef>
#include <vector>
#include <algorithm>

namespace phylotic {

constexpr uint32_t kDefaultRingCapacity = 1024;
constexpr uint32_t kDefaultMaxRetries = 4;

struct TelemetryPacket {
    uint64_t sequence_id = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t emitted_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
};

class RingRecorder {
public:
    explicit RingRecorder(size_t capacity = kDefaultRingCapacity)
        : buf_(std::max<size_t>(16, capacity)), head_(0), count_(0) {}

    void push(const TelemetryPacket& pkt) {
        buf_[head_] = pkt;
        head_ = (head_ + 1) % buf_.size();
        if (count_ < buf_.size()) {
            ++count_;
        }
    }

    size_t size() const noexcept { return count_; }
    size_t capacity() const noexcept { return buf_.size(); }

    double mean_decode_tps() const noexcept {
        if (count_ == 0) return 0.0;
        double sum_toks = 0.0;
        double sum_ms = 0.0;
        for (size_t i = 0; i < count_; ++i) {
            sum_toks += static_cast<double>(buf_[i].emitted_tokens);
            sum_ms += buf_[i].decode_ms;
        }
        return (sum_ms > 0.0) ? (1000.0 * sum_toks / sum_ms) : 0.0;
    }

    void clear() noexcept {
        head_ = 0;
        count_ = 0;
    }

private:
    std::vector<TelemetryPacket> buf_;
    size_t head_;
    size_t count_;
};

} // namespace phylotic
"""


def build_sam_code_edit_prompt() -> tuple[str, list[str]]:
    """Returns `(prompt, expected_substrings)` for deterministic SAM K=63 code-edit benchmark."""
    prompt = (
        "Output the complete C++ file below verbatim inside a single ```cpp code block, "
        "applying ONLY these two exact edits:\n"
        "1. Change `kDefaultRingCapacity = 1024;` to `kDefaultRingCapacity = 2048;`\n"
        "2. Change `kDefaultMaxRetries = 4;` to `kDefaultMaxRetries = 8;`\n"
        "Do not omit any lines or add commentary.\n\n"
        f"```cpp\n{DEFAULT_SAM_SOURCE_SNIPPET}```\n"
    )
    expected = [
        "kDefaultRingCapacity = 2048;",
        "kDefaultMaxRetries = 8;",
        "class RingRecorder",
        "mean_decode_tps",
    ]
    return prompt, expected


# ---------------------------------------------------------------------------
# Paired Math, Drift Gate & Aggregation
# ---------------------------------------------------------------------------


def rel_drift_pct(v1: float, v2: float) -> float:
    """Computes symmetric relative drift percentage: |v2 - v1| / mean(v1, v2) * 100."""
    mean = 0.5 * (v1 + v2)
    if mean <= 0.0:
        return 0.0 if (v1 == 0.0 and v2 == 0.0) else 100.0
    return abs(v2 - v1) / mean * 100.0


def pct_delta(cand: float, ref: float) -> float:
    """Computes signed percentage delta: (cand - ref) / ref * 100."""
    if ref <= 0.0:
        return 0.0
    return (cand - ref) / ref * 100.0


@dataclass
class PassAggregate:
    label: str
    median_tps: float
    mean_tps: float
    median_ms_per_round: float
    mean_ms_per_round: float
    median_emit_per_round: float
    mean_emit_per_round: float
    median_prompt_ms: float
    median_pp_s: float
    samples_tps: list[float]
    samples_ms_per_round: list[float]
    samples_emit_per_round: list[float]
    total_spec_rounds: int
    total_dmtp_rounds: int
    total_sam_rounds: int
    total_t1_tail_rounds: int
    peak_vram_mib: float
    boot_ms: float
    first_output_sha256: str
    first_output_text: str = ""


def aggregate_samples(
    label: str,
    samples: list[ChatSample],
    *,
    peak_vram_mib: float = 0.0,
    boot_ms: float = 0.0,
) -> PassAggregate:
    tps_vals = [s.predicted_per_second for s in samples if s.predicted_per_second > 0.0]
    msr_vals = [s.ms_per_round for s in samples if s.ms_per_round > 0.0]
    emit_vals = [s.spec_emit_per_round for s in samples if s.spec_emit_per_round > 0.0]
    pms_vals = [s.prompt_ms for s in samples if s.prompt_ms > 0.0]
    pps_vals = [s.prompt_per_second for s in samples if s.prompt_per_second > 0.0]

    first_txt = samples[0].text if samples else ""
    first_sha = hashlib.sha256(first_txt.encode("utf-8")).hexdigest() if samples else ""

    return PassAggregate(
        label=label,
        median_tps=statistics.median(tps_vals) if tps_vals else 0.0,
        mean_tps=statistics.mean(tps_vals) if tps_vals else 0.0,
        median_ms_per_round=statistics.median(msr_vals) if msr_vals else 0.0,
        mean_ms_per_round=statistics.mean(msr_vals) if msr_vals else 0.0,
        median_emit_per_round=statistics.median(emit_vals) if emit_vals else 0.0,
        mean_emit_per_round=statistics.mean(emit_vals) if emit_vals else 0.0,
        median_prompt_ms=statistics.median(pms_vals) if pms_vals else 0.0,
        median_pp_s=statistics.median(pps_vals) if pps_vals else 0.0,
        samples_tps=tps_vals,
        samples_ms_per_round=msr_vals,
        samples_emit_per_round=emit_vals,
        total_spec_rounds=sum(s.spec_rounds for s in samples),
        total_dmtp_rounds=sum(s.dmtp_rounds for s in samples),
        total_sam_rounds=sum(s.sam_rounds for s in samples),
        total_t1_tail_rounds=sum(s.t1_tail_rounds for s in samples),
        peak_vram_mib=peak_vram_mib,
        boot_ms=boot_ms,
        first_output_sha256=first_sha,
        first_output_text=first_txt,
    )


def evaluate_paired_comparison(
    ctl1: PassAggregate,
    cand: PassAggregate,
    ctl2: PassAggregate,
    *,
    drift_threshold_pct: float = DEFAULT_DRIFT_THRESHOLD_PCT,
    drift_metric: str = "auto",
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Evaluates `CTL1 -> CAND -> CTL2` paired deltas and `CTL1 == CTL2` drift gate."""
    ctl_mean_tps = 0.5 * (ctl1.median_tps + ctl2.median_tps)
    ctl_mean_msr = 0.5 * (ctl1.median_ms_per_round + ctl2.median_ms_per_round)
    ctl_mean_emit = 0.5 * (ctl1.median_emit_per_round + ctl2.median_emit_per_round)

    tps_drift_pct = rel_drift_pct(ctl1.median_tps, ctl2.median_tps)
    has_msr = ctl1.median_ms_per_round > 0.0 and ctl2.median_ms_per_round > 0.0
    has_emit = ctl1.median_emit_per_round > 0.0 and ctl2.median_emit_per_round > 0.0
    msr_drift_pct = rel_drift_pct(ctl1.median_ms_per_round, ctl2.median_ms_per_round) if has_msr else 0.0
    emit_drift_pct = rel_drift_pct(ctl1.median_emit_per_round, ctl2.median_emit_per_round) if has_emit else 0.0

    if drift_metric == "tps":
        checked_drift_pct = tps_drift_pct
        checked_label = "t/s"
    elif drift_metric == "ms_per_round":
        checked_drift_pct = msr_drift_pct if has_msr else tps_drift_pct
        checked_label = "ms/r" if has_msr else "t/s"
    elif drift_metric == "both":
        checked_drift_pct = max(tps_drift_pct, msr_drift_pct) if has_msr else tps_drift_pct
        checked_label = "max(t/s, ms/r)" if has_msr else "t/s"
    else:
        # "auto": At T=0.0 check both t/s and ms/r (if present); at T>0.0 gate on hardware ms/r if present.
        if temperature > 0.0 and has_msr:
            checked_drift_pct = msr_drift_pct
            checked_label = "ms/r"
        elif has_msr:
            checked_drift_pct = max(tps_drift_pct, msr_drift_pct)
            checked_label = "max(t/s, ms/r)"
        else:
            checked_drift_pct = tps_drift_pct
            checked_label = "t/s"

    drift_pass = (ctl_mean_tps > 0.0) and (cand.median_tps > 0.0) and (checked_drift_pct <= drift_threshold_pct)

    tps_delta_pct = pct_delta(cand.median_tps, ctl_mean_tps)
    msr_delta_pct = pct_delta(cand.median_ms_per_round, ctl_mean_msr) if (has_msr and cand.median_ms_per_round > 0.0) else 0.0
    emit_delta_pct = pct_delta(cand.median_emit_per_round, ctl_mean_emit) if (has_emit and cand.median_emit_per_round > 0.0) else 0.0

    # Greedy exactness observation (informational; CTL1==CTL2 anti-flake)
    ctl_parity_eq = bool(ctl1.first_output_sha256) and (ctl1.first_output_sha256 == ctl2.first_output_sha256)
    cand_parity_eq = bool(cand.first_output_sha256) and (cand.first_output_sha256 == ctl1.first_output_sha256)
    parity_status = "N/A"
    if temperature == 0.0 and ctl1.first_output_sha256:
        if ctl_parity_eq and cand_parity_eq:
            parity_status = "EXACT"
        elif not ctl_parity_eq:
            parity_status = "CTL_DRIFT_WARN"
        else:
            parity_status = "CAND_DIFF"

    return {
        "drift_gate": {
            "status": "PASS" if drift_pass else "FAIL",
            "passed": drift_pass,
            "threshold_pct": drift_threshold_pct,
            "metric": checked_label,
            "checked_drift_pct": round(checked_drift_pct, 4),
            "tps_drift_pct": round(tps_drift_pct, 4),
            "ms_per_round_drift_pct": round(msr_drift_pct, 4),
            "emit_per_round_drift_pct": round(emit_drift_pct, 4),
        },
        "ctl_mean": {
            "tps": round(ctl_mean_tps, 3),
            "ms_per_round": round(ctl_mean_msr, 4),
            "emit_per_round": round(ctl_mean_emit, 4),
        },
        "cand": {
            "tps": round(cand.median_tps, 3),
            "ms_per_round": round(cand.median_ms_per_round, 4),
            "emit_per_round": round(cand.median_emit_per_round, 4),
        },
        "deltas_pct": {
            "tps": round(tps_delta_pct, 3),
            "ms_per_round": round(msr_delta_pct, 3),
            "emit_per_round": round(emit_delta_pct, 3),
        },
        "parity": {
            "status": parity_status,
            "ctl1_eq_ctl2": ctl_parity_eq,
            "cand_eq_ctl1": cand_parity_eq,
            "ctl1_sha256": ctl1.first_output_sha256,
            "cand_sha256": cand.first_output_sha256,
            "ctl2_sha256": ctl2.first_output_sha256,
        },
    }


# ---------------------------------------------------------------------------
# Markdown Scorecard Formatters
# ---------------------------------------------------------------------------


def format_paired_markdown(report: dict[str, Any]) -> str:
    res = report["results"]
    comp = res["comparison"]
    dg = comp["drift_gate"]
    ctl1 = res["ctl1"]
    cand = res["cand"]
    ctl2 = res["ctl2"]
    cm = comp["ctl_mean"]
    deltas = comp["deltas_pct"]

    lines = [
        "### Phylotic Paired A/B Scorecard (`CTL1 -> CAND -> CTL2`)",
        "",
        f"- **Drift Gate (`CTL1 == CTL2 <= {dg['threshold_pct']:.2f}%` on `{dg['metric']}`):** "
        f"**{dg['status']}** (`{dg['checked_drift_pct']:.3f}%`; `t/s` drift `{dg['tps_drift_pct']:.3f}%`, `ms/r` drift `{dg['ms_per_round_drift_pct']:.3f}%`)",
        f"- **Parity (`T={report['config']['temperature']}`):** `{comp['parity']['status']}`",
    ]
    if report.get("candidate_binary"):
        cb = report["candidate_binary"]
        lines.append(f"- **Candidate Binary:** `{cb['name']}` (`sha256:{cb['sha256'][:16]}...`)")
    if report.get("control_binary"):
        kb = report["control_binary"]
        lines.append(f"- **Control Binary:** `{kb['name']}` (`sha256:{kb['sha256'][:16]}...`)")
    lines.extend(
        [
            "",
            "| Metric | CTL1 | CAND | CTL2 | CTL Mean | CAND vs CTL | CTL Drift |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| **Decode (`t/s`)** | {ctl1['median_tps']:.2f} | **{cand['median_tps']:.2f}** | {ctl2['median_tps']:.2f} | {cm['tps']:.2f} | **{deltas['tps']:+.2f}%** | {dg['tps_drift_pct']:.3f}% |",
            f"| **Round Time (`ms/r`)** | {ctl1['median_ms_per_round']:.3f} | **{cand['median_ms_per_round']:.3f}** | {ctl2['median_ms_per_round']:.3f} | {cm['ms_per_round']:.3f} | **{deltas['ms_per_round']:+.2f}%** | {dg['ms_per_round_drift_pct']:.3f}% |",
            f"| **Spec Emit (`emit/r`)** | {ctl1['median_emit_per_round']:.3f} | **{cand['median_emit_per_round']:.3f}** | {ctl2['median_emit_per_round']:.3f} | {cm['emit_per_round']:.3f} | **{deltas['emit_per_round']:+.2f}%** | {dg['emit_per_round_drift_pct']:.3f}% |",
        ]
    )
    return "\n".join(lines)


def format_warm_ttft_markdown(report: dict[str, Any]) -> str:
    res = report["results"]
    sc = res["short_cold"]
    lines = [
        "### Phylotic Warm Prefix & Short Cold TTFT Scorecard",
        "",
    ]
    if report.get("binary"):
        b = report["binary"]
        lines.append(f"- **Binary:** `{b['name']}` (`sha256:{b['sha256'][:16]}...`)")
    lines.extend(
        [
            f"- **Short Cold TTFT (`{sc['prompt_n']}` tok < 128):** **`{sc['median_cold_ttft_ms']:.2f} ms`** "
            f"(warm repeat: `{sc['median_warm_ttft_ms']:.2f} ms`, `cache_n={sc['warm_cache_n']}`)",
            "",
            "| Depth | Turn 1 Tok | Cold TTFT (ms) | Cold PP (pp/s) | Turn 2 Tok | Cache Hit | Uncached Delta | Warm TTFT (ms) | Speedup |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in res["turns"]:
        lines.append(
            f"| **{row['depth_label']}** | {row['turn1_prompt_n']:,} | {row['turn1_cold_ttft_ms']:.2f} | "
            f"{row['turn1_cold_pp_s']:,.1f} | {row['turn2_prompt_n']:,} | {row['turn2_cache_n']:,} ({row['turn2_cache_hit_pct']:.1f}%) | "
            f"{row['turn2_uncached_n']:,} | **{row['turn2_warm_ttft_ms']:.2f}** | {row['ttft_speedup_x']:.1f}x |"
        )
    return "\n".join(lines)


def format_depth_panel_markdown(report: dict[str, Any]) -> str:
    res = report["results"]
    lines = [
        "### Phylotic Context Depth Scaling Scorecard",
        "",
    ]
    if report.get("binary"):
        b = report["binary"]
        lines.append(f"- **Binary:** `{b['name']}` (`sha256:{b['sha256'][:16]}...`)")
    lines.extend(
        [
            "",
            "| Depth | Prompt Tok | Cold PP (pp/s) | Cold TTFT (ms) | Warm TTFT (ms) | Cache Hit | Decode (t/s) | ms/r | emit/r | Needles |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for row in res["depths"]:
        warm_s = f"{row['warm_ttft_ms']:.2f}" if row["warm_ttft_ms"] is not None else "—"
        hit_s = f"{row['warm_cache_hit_pct']:.1f}%" if row["warm_cache_hit_pct"] is not None else "—"
        ndl_s = f"{row['needles_passed']}/{row['needles_total']}" if row["needles_total"] > 0 else "—"
        lines.append(
            f"| **{row['depth_label']}** | {row['prompt_n']:,} | {row['cold_pp_s']:,.1f} | "
            f"{row['cold_ttft_ms']:.2f} | {warm_s} | {hit_s} | {row['decode_tps']:.1f} | "
            f"{row['ms_per_round']:.3f} | {row['emit_per_round']:.3f} | {ndl_s} |"
        )
    return "\n".join(lines)


def format_sam_markdown(report: dict[str, Any]) -> str:
    res = report["results"]
    ex = res["exactness"]
    lines = [
        "### Phylotic SAM K=63 Code-Edit Scorecard",
        "",
    ]
    if report.get("binary"):
        b = report["binary"]
        lines.append(f"- **Binary:** `{b['name']}` (`sha256:{b['sha256'][:16]}...`)")
    lines.extend(
        [
            f"- **Exactness Gate:** **{'PASS' if ex['passed'] else 'FAIL'}** "
            f"(markers `{ex['markers_matched']}/{ex['markers_total']}`, "
            f"repeat_det=`{ex['repeat_deterministic']}`, "
            f"no_sam_parity=`{ex['no_sam_parity']}`)",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| **SAM Max K** | `{res['sam_max_k']}` |",
            f"| **Median Decode (`t/s`)** | **{res['median_tps']:.1f}** |",
            f"| **Peak Decode (`t/s`)** | {res['peak_tps']:.1f} |",
            f"| **Median Round Time (`ms/r`)** | {res['median_ms_per_round']:.3f} |",
            f"| **Median Spec Emit (`emit/r`)** | {res['median_emit_per_round']:.3f} |",
            f"| **SAM Round Share** | {res['sam_round_share_pct']:.1f}% ({res['total_sam_rounds']}/{res['total_spec_rounds']}) |",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Server Command Builder
# ---------------------------------------------------------------------------


def parse_env_overrides(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Invalid --env entry (expected KEY=VAL): {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Empty env var name in {item!r}")
        out[k] = v
    return out


def build_phylotic_server_cmd(
    binary: Path,
    args: argparse.Namespace,
    *,
    extra_args: list[str] | None = None,
    force_sam_max_k: int | None = None,
    force_no_sam: bool = False,
) -> list[str]:
    """Builds a `phylotic-server` CLI command matching `src/phylotic_server.cpp`."""
    cmd: list[str] = [str(binary)]
    if getattr(args, "model", None):
        cmd += ["--model", str(args.model)]
    if getattr(args, "model_preset", None):
        cmd += ["--model-preset", str(args.model_preset)]
    if getattr(args, "models_dir", None):
        cmd += ["--models-dir", str(args.models_dir)]
    if getattr(args, "preset", None):
        cmd += ["--preset", str(args.preset)]
    if getattr(args, "preset_24gb", False):
        cmd += ["--24gb"]
    if getattr(args, "drafter", None):
        cmd += ["--drafter", str(args.drafter)]
    if getattr(args, "ple_df11", None):
        cmd += ["--ple-df11", str(args.ple_df11)]
    if getattr(args, "ple_file", None):
        cmd += ["--ple-file", str(args.ple_file)]
    if getattr(args, "tokenizer", None):
        cmd += ["--tokenizer", str(args.tokenizer)]
    if getattr(args, "max_ctx", None):
        cmd += ["--max-ctx", str(args.max_ctx)]
    if getattr(args, "prefill_chunk", None):
        cmd += ["--prefill-chunk", str(args.prefill_chunk)]
    if getattr(args, "k8v8_only_kv", False):
        cmd += ["--k8v8-only-kv"]
    if getattr(args, "k4v4_only_kv", False):
        cmd += ["--k4v4-only-kv"]
    if getattr(args, "loop_depth", None):
        cmd += ["--loop-depth", str(args.loop_depth)]
    if getattr(args, "loop_dir", None):
        cmd += ["--loop-dir", str(args.loop_dir)]

    if force_no_sam:
        cmd += ["--no-sam"]
    elif force_sam_max_k is not None:
        cmd += ["--sam-max-k", str(force_sam_max_k)]
    elif getattr(args, "no_sam", False):
        cmd += ["--no-sam"]
    elif getattr(args, "sam_max_k", None):
        cmd += ["--sam-max-k", str(args.sam_max_k)]
    elif getattr(args, "sam", False):
        cmd += ["--sam"]

    cmd += ["--host", str(args.host), "--port", str(args.port)]
    for a in getattr(args, "server_arg", None) or []:
        cmd.append(str(a))
    for a in extra_args or []:
        cmd.append(str(a))
    return cmd


# ---------------------------------------------------------------------------
# Subcommand Implementations
# ---------------------------------------------------------------------------


def _run_paired_pass(
    *,
    label: str,
    binary: Path,
    args: argparse.Namespace,
    log_dir: Path,
    prompt_text: str,
    extra_args: list[str],
    extra_env: dict[str, str],
) -> tuple[PassAggregate, dict[str, Any]]:
    budget = StageBudget(label, args.stage_timeout)
    cmd = build_phylotic_server_cmd(binary, args, extra_args=extra_args)
    log_path = log_dir / f"{label}.log"

    with ServerProcess(
        cmd=cmd,
        host=args.host,
        port=args.port,
        log_path=log_path,
        boot_timeout_s=min(args.boot_timeout, budget.remaining_s()),
        extra_env=extra_env,
    ) as srv:
        model_id = args.model_id or srv.health_info.get("model_id") or "phylotic"
        samples: list[ChatSample] = []

        for rep in range(args.warmup_reps + args.timed_reps):
            if rep == args.warmup_reps:
                reset_server_telemetry(srv.base_url, timeout_s=min(10.0, budget.remaining_s()))
            req_timeout = budget.effective_request_timeout(args.request_timeout)
            payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": int(args.max_tokens),
                "temperature": float(args.temperature),
                "top_k": int(args.top_k),
                "top_p": float(args.top_p),
                "seed": int(args.seed) + (rep if args.temperature > 0.0 else 0),
                "enable_thinking": bool(args.enable_thinking),
                "stream": bool(args.stream),
            }
            sample = post_chat_completion(
                srv.base_url, payload, timeout_s=req_timeout, stage_budget=budget
            )
            if rep >= args.warmup_reps:
                samples.append(sample)

        tel = fetch_server_telemetry(srv.base_url, timeout_s=min(10.0, budget.remaining_s()))
        peak_vram_mib = float(tel.get("vram_used_mib", 0.0) or 0.0)
        agg = aggregate_samples(label, samples, peak_vram_mib=peak_vram_mib, boot_ms=srv.boot_ms)
        return agg, {"health": srv.health_info, "telemetry_summary": {
            "model_id": tel.get("model_id", model_id),
            "arch": tel.get("arch", srv.health_info.get("arch", "")),
            "kv_mode": tel.get("kv_mode", ""),
            "drafter_mode": tel.get("drafter_mode", ""),
            "vram_used_mib": peak_vram_mib,
        }}


def _write_outputs(report: dict[str, Any], md: str, args: argparse.Namespace) -> None:
    print(md, flush=True)
    if getattr(args, "out_md", None):
        p_md = Path(args.out_md)
        p_md.parent.mkdir(parents=True, exist_ok=True)
        p_md.write_text(md + "\n", encoding="utf-8")
    if getattr(args, "out_json", None):
        p_js = Path(args.out_json)
        p_js.parent.mkdir(parents=True, exist_ok=True)
        p_js.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def cmd_paired(args: argparse.Namespace) -> int:
    ctl_path = args.control or args.binary or args.candidate
    cand_path = args.candidate or args.binary or args.control
    if cand_path is None or ctl_path is None:
        raise ValueError("`paired` requires --candidate, --control, or --binary.")

    cand_id = verify_binary_sha256(cand_path, expect_sha256=args.expect_sha256, label="candidate")
    ctl_id = verify_binary_sha256(ctl_path, expect_sha256=args.expect_control_sha256, label="control")
    print(f"[SHA256] control   {ctl_id.name}: {ctl_id.sha256}", flush=True)
    print(f"[SHA256] candidate {cand_id.name}: {cand_id.sha256}", flush=True)
    if args.print_sha256:
        return 0

    preflight = run_gpu_preflight_guard(swap_url=args.swap_url, skip_gpu_guard=args.skip_gpu_guard)
    shared_env = parse_env_overrides(args.env)
    ctl_env = {**shared_env, **parse_env_overrides(args.control_env)}
    cand_env = {**shared_env, **parse_env_overrides(args.candidate_env)}

    if args.prompt:
        prompt_text = args.prompt
    elif args.prompt_tokens and args.prompt_tokens > 0:
        prompt_text = build_depth_prompt(args.prompt_tokens, question=DEFAULT_PAIRED_PROMPT)
    else:
        prompt_text = DEFAULT_PAIRED_PROMPT

    tmp_ctx = tempfile.TemporaryDirectory(prefix="phylotic_paired_v2_") if args.log_dir is None else None
    try:
        log_dir = Path(args.log_dir) if args.log_dir is not None else Path(tmp_ctx.name)
        log_dir.mkdir(parents=True, exist_ok=True)

        print(f"[PAIRED] 1/3 CTL1 ({ctl_id.name}) on {args.host}:{args.port} ...", flush=True)
        ctl1, ctl1_meta = _run_paired_pass(
            label="ctl1", binary=ctl_path, args=args, log_dir=log_dir,
            prompt_text=prompt_text, extra_args=list(args.control_arg or []), extra_env=ctl_env,
        )
        print(f"[PAIRED] 2/3 CAND ({cand_id.name}) on {args.host}:{args.port} ...", flush=True)
        cand, cand_meta = _run_paired_pass(
            label="cand", binary=cand_path, args=args, log_dir=log_dir,
            prompt_text=prompt_text, extra_args=list(args.candidate_arg or []), extra_env=cand_env,
        )
        print(f"[PAIRED] 3/3 CTL2 ({ctl_id.name}) on {args.host}:{args.port} ...", flush=True)
        ctl2, _ = _run_paired_pass(
            label="ctl2", binary=ctl_path, args=args, log_dir=log_dir,
            prompt_text=prompt_text, extra_args=list(args.control_arg or []), extra_env=ctl_env,
        )

        comp = evaluate_paired_comparison(
            ctl1,
            cand,
            ctl2,
            drift_threshold_pct=args.drift_threshold_pct,
            drift_metric=args.drift_metric,
            temperature=args.temperature,
        )
        passed = bool(comp["drift_gate"]["passed"])
        report = {
            "schema_version": SCHEMA_VERSION,
            "command": "paired",
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "passed": passed,
            "preflight": preflight,
            "control_binary": asdict(ctl_id),
            "candidate_binary": asdict(cand_id),
            "server_info": {"control": ctl1_meta, "candidate": cand_meta},
            "config": {
                "warmup_reps": args.warmup_reps,
                "timed_reps": args.timed_reps,
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "seed": args.seed,
                "stream": args.stream,
                "drift_threshold_pct": args.drift_threshold_pct,
                "drift_metric": args.drift_metric,
            },
            "results": {
                "ctl1": {k: v for k, v in asdict(ctl1).items() if k != "first_output_text"},
                "cand": {k: v for k, v in asdict(cand).items() if k != "first_output_text"},
                "ctl2": {k: v for k, v in asdict(ctl2).items() if k != "first_output_text"},
                "comparison": comp,
            },
        }
        md = format_paired_markdown(report)
        report["markdown"] = md
        _write_outputs(report, md, args)
        if not passed and not args.no_fail_on_drift:
            return 2
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _execute_warm_ttft_against_url(
    base_url: str,
    health_info: dict[str, Any],
    args: argparse.Namespace,
    budget: StageBudget,
) -> dict[str, Any]:
    model_id = args.model_id or health_info.get("model_id") or "phylotic"
    depths = [parse_depth_token(d) for d in args.depths.split(",") if d.strip()]
    if not depths:
        raise ValueError("--depths must contain at least one depth")

    # Warmup call (populates CUDA graphs/allocators)
    if args.warmup_reps > 0:
        for wi in range(args.warmup_reps):
            post_chat_completion(
                base_url,
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": f"Warmup ping {wi}. Reply OK."}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "top_k": 1,
                    "top_p": 1.0,
                    "seed": args.seed,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout_s=budget.effective_request_timeout(args.request_timeout),
                stage_budget=budget,
            )
    reset_server_telemetry(base_url, timeout_s=min(10.0, budget.remaining_s()))

    # 1) Short Cold TTFT (<128 tok) + Short Warm repeat
    short_cold_ms: list[float] = []
    short_warm_ms: list[float] = []
    short_prompt_n = 0
    short_warm_cache_n = 0
    for rep in range(args.reps):
        short_prompt = (
            f"[short-cold-{rep}-{int(time.time() * 1000) % 1000000}] "
            "Compute 17 * 23 and answer with just the integer."
        )
        req_payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": short_prompt}],
            "max_tokens": int(args.short_max_tokens),
            "temperature": float(args.temperature),
            "top_k": int(args.top_k),
            "top_p": float(args.top_p),
            "seed": int(args.seed),
            "enable_thinking": bool(args.enable_thinking),
            "stream": bool(args.stream),
        }
        s_cold = post_chat_completion(
            base_url,
            req_payload,
            timeout_s=budget.effective_request_timeout(args.request_timeout),
            stage_budget=budget,
        )
        s_warm = post_chat_completion(
            base_url,
            req_payload,
            timeout_s=budget.effective_request_timeout(args.request_timeout),
            stage_budget=budget,
        )
        short_prompt_n = s_cold.prompt_n
        short_warm_cache_n = s_warm.cache_n
        short_cold_ms.append(s_cold.prompt_ms if s_cold.prompt_ms > 0.0 else s_cold.client_ttft_ms)
        short_warm_ms.append(s_warm.prompt_ms if s_warm.prompt_ms > 0.0 else s_warm.client_ttft_ms)

    short_cold_res = {
        "prompt_n": short_prompt_n,
        "under_128_tok": short_prompt_n < 128,
        "median_cold_ttft_ms": round(statistics.median(short_cold_ms), 3),
        "median_warm_ttft_ms": round(statistics.median(short_warm_ms), 3),
        "warm_cache_n": short_warm_cache_n,
        "samples_cold_ms": [round(x, 3) for x in short_cold_ms],
        "samples_warm_ms": [round(x, 3) for x in short_warm_ms],
    }

    # 2) Canonical 2-turn Warm Prefix TTFT at each requested depth
    turn_rows: list[dict[str, Any]] = []
    for depth in depths:
        t1_ttft: list[float] = []
        t1_pps: list[float] = []
        t2_ttft: list[float] = []
        t2_cache_pcts: list[float] = []
        t1_pn = 0
        t2_pn = 0
        t2_cn = 0
        t2_un = 0
        t2_dec_tps: list[float] = []
        t2_msr: list[float] = []
        t2_emit: list[float] = []

        for rep in range(args.reps):
            nonce = f"wttft-{depth}-{rep}-{int(time.time() * 1000) % 1000000}"
            p1 = build_depth_prompt(
                depth,
                nonce=nonce,
                question="Acknowledge receipt of the telemetry log in one short sentence.",
            )
            msg1 = [{"role": "user", "content": p1}]
            s1 = post_chat_completion(
                base_url,
                {
                    "model": model_id,
                    "messages": msg1,
                    "max_tokens": int(args.turn1_max_tokens),
                    "temperature": float(args.temperature),
                    "top_k": int(args.top_k),
                    "top_p": float(args.top_p),
                    "seed": int(args.seed),
                    "enable_thinking": bool(args.enable_thinking),
                    "stream": bool(args.stream),
                },
                timeout_s=budget.effective_request_timeout(args.request_timeout),
                stage_budget=budget,
            )
            delta_user = (
                "Follow-up delta check: confirm the bus checksum status and state two "
                "concise operational observations from the log above."
            )
            if args.exact_replay:
                msg2 = msg1
            else:
                assistant_reply = s1.content or s1.text or "Acknowledged."
                msg2 = [
                    {"role": "user", "content": p1},
                    {"role": "assistant", "content": assistant_reply},
                    {"role": "user", "content": delta_user},
                ]
            s2 = post_chat_completion(
                base_url,
                {
                    "model": model_id,
                    "messages": msg2,
                    "max_tokens": int(args.turn2_max_tokens),
                    "temperature": float(args.temperature),
                    "top_k": int(args.top_k),
                    "top_p": float(args.top_p),
                    "seed": int(args.seed),
                    "enable_thinking": bool(args.enable_thinking),
                    "stream": bool(args.stream),
                },
                timeout_s=budget.effective_request_timeout(args.request_timeout),
                stage_budget=budget,
            )
            t1_pn = s1.prompt_n
            t2_pn = s2.prompt_n
            t2_cn = s2.cache_n
            t2_un = s2.uncached_n
            t1_ttft.append(s1.prompt_ms if s1.prompt_ms > 0.0 else s1.client_ttft_ms)
            t1_pps.append(s1.prompt_per_second)
            t2_ttft.append(s2.prompt_ms if s2.prompt_ms > 0.0 else s2.client_ttft_ms)
            hit_pct = (100.0 * s2.cache_n / s2.prompt_n) if s2.prompt_n > 0 else 0.0
            t2_cache_pcts.append(min(100.0, hit_pct))
            if s2.predicted_per_second > 0.0:
                t2_dec_tps.append(s2.predicted_per_second)
            if s2.ms_per_round > 0.0:
                t2_msr.append(s2.ms_per_round)
            if s2.spec_emit_per_round > 0.0:
                t2_emit.append(s2.spec_emit_per_round)

        med_cold = statistics.median(t1_ttft)
        med_warm = statistics.median(t2_ttft)
        speedup = (med_cold / med_warm) if med_warm > 0.0 else 0.0
        turn_rows.append(
            {
                "target_depth": depth,
                "depth_label": format_depth_label(depth),
                "turn1_prompt_n": t1_pn,
                "turn1_cold_ttft_ms": round(med_cold, 3),
                "turn1_cold_pp_s": round(statistics.median(t1_pps), 1),
                "turn2_prompt_n": t2_pn,
                "turn2_cache_n": t2_cn,
                "turn2_uncached_n": t2_un,
                "turn2_cache_hit_pct": round(statistics.median(t2_cache_pcts), 2),
                "turn2_warm_ttft_ms": round(med_warm, 3),
                "ttft_speedup_x": round(speedup, 2),
                "turn2_decode_tps": round(statistics.median(t2_dec_tps), 2) if t2_dec_tps else 0.0,
                "turn2_ms_per_round": round(statistics.median(t2_msr), 3) if t2_msr else 0.0,
                "turn2_emit_per_round": round(statistics.median(t2_emit), 3) if t2_emit else 0.0,
            }
        )

    return {"short_cold": short_cold_res, "turns": turn_rows}


def cmd_warm_ttft(args: argparse.Namespace) -> int:
    bin_id: BinaryIdentity | None = None
    if args.binary is not None:
        bin_id = verify_binary_sha256(args.binary, expect_sha256=args.expect_sha256, label="binary")
        print(f"[SHA256] binary {bin_id.name}: {bin_id.sha256}", flush=True)
        if args.print_sha256:
            return 0
    elif args.print_sha256:
        raise ValueError("--print-sha256 requires --binary")
    elif not args.url:
        raise ValueError("`warm-ttft` requires either --binary or --url")

    budget = StageBudget("warm-ttft", args.stage_timeout)
    if args.url:
        preflight = {"skipped": True, "mode": "attach_url"}
        health = http_get_json(f"{args.url.rstrip('/')}/health", timeout_s=min(10.0, budget.remaining_s()))
        results = _execute_warm_ttft_against_url(args.url, health, args, budget)
        tel = fetch_server_telemetry(args.url, timeout_s=5.0)
    else:
        preflight = run_gpu_preflight_guard(swap_url=args.swap_url, skip_gpu_guard=args.skip_gpu_guard)
        extra_env = parse_env_overrides(args.env)
        cmd = build_phylotic_server_cmd(args.binary, args)
        tmp_ctx = tempfile.TemporaryDirectory(prefix="phylotic_warm_ttft_") if args.log_dir is None else None
        try:
            log_dir = Path(args.log_dir) if args.log_dir is not None else Path(tmp_ctx.name)
            with ServerProcess(
                cmd=cmd,
                host=args.host,
                port=args.port,
                log_path=log_dir / "warm_ttft.log",
                boot_timeout_s=min(args.boot_timeout, budget.remaining_s()),
                extra_env=extra_env,
            ) as srv:
                health = srv.health_info
                results = _execute_warm_ttft_against_url(srv.base_url, health, args, budget)
                tel = fetch_server_telemetry(srv.base_url, timeout_s=5.0)
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    passed = all(r["turn2_cache_n"] > 0 for r in results["turns"]) and results["short_cold"]["median_cold_ttft_ms"] > 0.0
    report = {
        "schema_version": SCHEMA_VERSION,
        "command": "warm-ttft",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "passed": passed,
        "preflight": preflight,
        "binary": asdict(bin_id) if bin_id else None,
        "server_info": {"health": health, "vram_used_mib": float(tel.get("vram_used_mib", 0.0) or 0.0)},
        "config": {
            "depths": args.depths,
            "reps": args.reps,
            "exact_replay": args.exact_replay,
            "stream": args.stream,
        },
        "results": results,
    }
    md = format_warm_ttft_markdown(report)
    report["markdown"] = md
    _write_outputs(report, md, args)
    return 0 if passed else 2


def _execute_depth_panel_against_url(
    base_url: str,
    health_info: dict[str, Any],
    args: argparse.Namespace,
    budget: StageBudget,
) -> dict[str, Any]:
    model_id = args.model_id or health_info.get("model_id") or "phylotic"
    depths = [parse_depth_token(d) for d in args.depths.split(",") if d.strip()]
    if not depths:
        raise ValueError("--depths must contain at least one depth")

    if args.warmup_reps > 0:
        for wi in range(args.warmup_reps):
            post_chat_completion(
                base_url,
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": f"Depth panel warmup {wi}."}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "top_k": 1,
                    "top_p": 1.0,
                    "seed": args.seed,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout_s=budget.effective_request_timeout(args.request_timeout),
                stage_budget=budget,
            )
    reset_server_telemetry(base_url, timeout_s=min(10.0, budget.remaining_s()))

    rows: list[dict[str, Any]] = []
    for depth in depths:
        if args.with_needles:
            needles, question = default_needles_for_depth(depth)
        else:
            needles, question = [], "Summarize the telemetry log concisely in two sentences."
        nonce = f"dpanel-{depth}-{int(time.time() * 1000) % 1000000}"
        prompt = build_depth_prompt(depth, nonce=nonce, needles=needles, question=question)
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(args.max_tokens),
            "temperature": float(args.temperature),
            "top_k": int(args.top_k),
            "top_p": float(args.top_p),
            "seed": int(args.seed),
            "enable_thinking": bool(args.enable_thinking),
            "stream": bool(args.stream),
        }
        s_cold = post_chat_completion(
            base_url,
            payload,
            timeout_s=budget.effective_request_timeout(args.request_timeout),
            stage_budget=budget,
        )
        needles_passed = sum(1 for nd in needles if nd["expected"] in s_cold.text)

        warm_ttft_ms: float | None = None
        warm_cache_n: int | None = None
        warm_cache_hit_pct: float | None = None
        warm_decode_tps: float | None = None
        if not args.cold_only:
            msg2 = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": s_cold.content or s_cold.text or "Summary complete."},
                {"role": "user", "content": "Confirm the telemetry status in one brief sentence."},
            ]
            s_warm = post_chat_completion(
                base_url,
                {
                    **payload,
                    "messages": msg2,
                    "max_tokens": min(64, int(args.max_tokens)),
                },
                timeout_s=budget.effective_request_timeout(args.request_timeout),
                stage_budget=budget,
            )
            warm_ttft_ms = round(s_warm.prompt_ms if s_warm.prompt_ms > 0.0 else s_warm.client_ttft_ms, 3)
            warm_cache_n = s_warm.cache_n
            warm_cache_hit_pct = round(
                min(100.0, (100.0 * s_warm.cache_n / s_warm.prompt_n) if s_warm.prompt_n > 0 else 0.0), 2
            )
            warm_decode_tps = round(s_warm.predicted_per_second, 2)

        tel = fetch_server_telemetry(base_url, timeout_s=min(5.0, budget.remaining_s()))
        rows.append(
            {
                "target_depth": depth,
                "depth_label": format_depth_label(depth),
                "prompt_n": s_cold.prompt_n,
                "cold_pp_s": round(s_cold.prompt_per_second, 1),
                "cold_ttft_ms": round(s_cold.prompt_ms if s_cold.prompt_ms > 0.0 else s_cold.client_ttft_ms, 3),
                "warm_ttft_ms": warm_ttft_ms,
                "warm_cache_n": warm_cache_n,
                "warm_cache_hit_pct": warm_cache_hit_pct,
                "decode_tps": round(s_cold.predicted_per_second, 2),
                "warm_decode_tps": warm_decode_tps,
                "ms_per_round": round(s_cold.ms_per_round, 3),
                "emit_per_round": round(s_cold.spec_emit_per_round, 3),
                "needles_passed": needles_passed,
                "needles_total": len(needles),
                "vram_used_mib": float(tel.get("vram_used_mib", 0.0) or 0.0),
            }
        )
    return {"depths": rows}


def cmd_depth_panel(args: argparse.Namespace) -> int:
    bin_id: BinaryIdentity | None = None
    if args.binary is not None:
        bin_id = verify_binary_sha256(args.binary, expect_sha256=args.expect_sha256, label="binary")
        print(f"[SHA256] binary {bin_id.name}: {bin_id.sha256}", flush=True)
        if args.print_sha256:
            return 0
    elif args.print_sha256:
        raise ValueError("--print-sha256 requires --binary")
    elif not args.url:
        raise ValueError("`depth-panel` requires either --binary or --url")

    budget = StageBudget("depth-panel", args.stage_timeout)
    if args.url:
        preflight = {"skipped": True, "mode": "attach_url"}
        health = http_get_json(f"{args.url.rstrip('/')}/health", timeout_s=min(10.0, budget.remaining_s()))
        results = _execute_depth_panel_against_url(args.url, health, args, budget)
    else:
        preflight = run_gpu_preflight_guard(swap_url=args.swap_url, skip_gpu_guard=args.skip_gpu_guard)
        extra_env = parse_env_overrides(args.env)
        cmd = build_phylotic_server_cmd(args.binary, args)
        tmp_ctx = tempfile.TemporaryDirectory(prefix="phylotic_depth_panel_") if args.log_dir is None else None
        try:
            log_dir = Path(args.log_dir) if args.log_dir is not None else Path(tmp_ctx.name)
            with ServerProcess(
                cmd=cmd,
                host=args.host,
                port=args.port,
                log_path=log_dir / "depth_panel.log",
                boot_timeout_s=min(args.boot_timeout, budget.remaining_s()),
                extra_env=extra_env,
            ) as srv:
                health = srv.health_info
                results = _execute_depth_panel_against_url(srv.base_url, health, args, budget)
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    all_needles_ok = all(r["needles_passed"] == r["needles_total"] for r in results["depths"])
    report = {
        "schema_version": SCHEMA_VERSION,
        "command": "depth-panel",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "passed": all_needles_ok,
        "preflight": preflight,
        "binary": asdict(bin_id) if bin_id else None,
        "server_info": {"health": health},
        "config": {
            "depths": args.depths,
            "max_tokens": args.max_tokens,
            "with_needles": args.with_needles,
            "cold_only": args.cold_only,
        },
        "results": results,
    }
    md = format_depth_panel_markdown(report)
    report["markdown"] = md
    _write_outputs(report, md, args)
    return 0 if all_needles_ok else 2


def _run_sam_samples_against_url(
    base_url: str,
    health_info: dict[str, Any],
    prompt: str,
    args: argparse.Namespace,
    budget: StageBudget,
    reps: int,
) -> list[ChatSample]:
    model_id = args.model_id or health_info.get("model_id") or "phylotic"
    if args.warmup_reps > 0:
        for wi in range(args.warmup_reps):
            post_chat_completion(
                base_url,
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": f"SAM warmup {wi}."}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "top_k": 1,
                    "top_p": 1.0,
                    "seed": args.seed,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout_s=budget.effective_request_timeout(args.request_timeout),
                stage_budget=budget,
            )
    reset_server_telemetry(base_url, timeout_s=min(10.0, budget.remaining_s()))
    samples: list[ChatSample] = []
    for _ in range(reps):
        s = post_chat_completion(
            base_url,
            {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": int(args.max_tokens),
                "temperature": 0.0,
                "top_k": 1,
                "top_p": 1.0,
                "seed": int(args.seed),
                "enable_thinking": bool(args.enable_thinking),
                "stream": bool(args.stream),
            },
            timeout_s=budget.effective_request_timeout(args.request_timeout),
            stage_budget=budget,
        )
        samples.append(s)
    return samples


def cmd_sam(args: argparse.Namespace) -> int:
    bin_id: BinaryIdentity | None = None
    if args.binary is not None:
        bin_id = verify_binary_sha256(args.binary, expect_sha256=args.expect_sha256, label="binary")
        print(f"[SHA256] binary {bin_id.name}: {bin_id.sha256}", flush=True)
        if args.print_sha256:
            return 0
    elif args.print_sha256:
        raise ValueError("--print-sha256 requires --binary")
    elif not args.url:
        raise ValueError("`sam` requires either --binary or --url")

    sam_k = int(args.sam_k)
    prompt, expected_markers = build_sam_code_edit_prompt()
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
        expected_markers = list(args.expect_substring or [])
    elif args.expect_substring:
        expected_markers = list(args.expect_substring)

    budget = StageBudget("sam", args.stage_timeout)
    nosam_text: str | None = None
    if args.url:
        if args.verify_no_sam:
            raise ValueError("--verify-no-sam requires --binary (cannot restart external --url with --no-sam)")
        preflight = {"skipped": True, "mode": "attach_url"}
        health = http_get_json(f"{args.url.rstrip('/')}/health", timeout_s=min(10.0, budget.remaining_s()))
        samples = _run_sam_samples_against_url(args.url, health, prompt, args, budget, args.reps)
    else:
        preflight = run_gpu_preflight_guard(swap_url=args.swap_url, skip_gpu_guard=args.skip_gpu_guard)
        extra_env = parse_env_overrides(args.env)
        tmp_ctx = tempfile.TemporaryDirectory(prefix="phylotic_sam_") if args.log_dir is None else None
        try:
            log_dir = Path(args.log_dir) if args.log_dir is not None else Path(tmp_ctx.name)
            cmd_sam_srv = build_phylotic_server_cmd(args.binary, args, force_sam_max_k=sam_k)
            with ServerProcess(
                cmd=cmd_sam_srv,
                host=args.host,
                port=args.port,
                log_path=log_dir / "sam_k63.log",
                boot_timeout_s=min(args.boot_timeout, budget.remaining_s()),
                extra_env=extra_env,
            ) as srv:
                health = srv.health_info
                samples = _run_sam_samples_against_url(srv.base_url, health, prompt, args, budget, args.reps)

            if args.verify_no_sam:
                cmd_nosam = build_phylotic_server_cmd(args.binary, args, force_no_sam=True)
                with ServerProcess(
                    cmd=cmd_nosam,
                    host=args.host,
                    port=args.port,
                    log_path=log_dir / "sam_nosam_ref.log",
                    boot_timeout_s=min(args.boot_timeout, budget.remaining_s()),
                    extra_env=extra_env,
                ) as srv_ref:
                    ref_samples = _run_sam_samples_against_url(
                        srv_ref.base_url, srv_ref.health_info, prompt, args, budget, 1
                    )
                    nosam_text = ref_samples[0].text
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    tps_vals = [s.predicted_per_second for s in samples if s.predicted_per_second > 0.0]
    msr_vals = [s.ms_per_round for s in samples if s.ms_per_round > 0.0]
    emit_vals = [s.spec_emit_per_round for s in samples if s.spec_emit_per_round > 0.0]
    tot_spec = sum(s.spec_rounds for s in samples)
    tot_sam = sum(s.sam_rounds for s in samples)
    sam_share = (100.0 * tot_sam / tot_spec) if tot_spec > 0 else 0.0

    first_txt = samples[0].text if samples else ""
    markers_matched = sum(1 for m in expected_markers if m in first_txt)
    markers_ok = markers_matched == len(expected_markers)
    repeat_det = all(s.text == first_txt for s in samples[1:]) if len(samples) > 1 else True

    no_sam_parity = "SKIPPED"
    divergence_detail: dict[str, Any] | None = None
    no_sam_ok = True
    if nosam_text is not None:
        if first_txt == nosam_text:
            no_sam_parity = "EXACT_TVD0"
        else:
            no_sam_parity = "MISMATCH"
            no_sam_ok = False
            div_i, pref_c, sa, sb = first_token_divergence(nosam_text, first_txt)
            divergence_detail = {
                "first_div_tok_idx": div_i,
                "common_prefix_chars": pref_c,
                "no_sam_snippet": sa,
                "sam_snippet": sb,
            }

    exactness_passed = markers_ok and repeat_det and no_sam_ok
    results = {
        "sam_max_k": sam_k,
        "median_tps": round(statistics.median(tps_vals), 2) if tps_vals else 0.0,
        "peak_tps": round(max(tps_vals), 2) if tps_vals else 0.0,
        "median_ms_per_round": round(statistics.median(msr_vals), 3) if msr_vals else 0.0,
        "median_emit_per_round": round(statistics.median(emit_vals), 3) if emit_vals else 0.0,
        "total_spec_rounds": tot_spec,
        "total_sam_rounds": tot_sam,
        "sam_round_share_pct": round(sam_share, 2),
        "output_sha256": hashlib.sha256(first_txt.encode("utf-8")).hexdigest(),
        "exactness": {
            "passed": exactness_passed,
            "markers_matched": markers_matched,
            "markers_total": len(expected_markers),
            "repeat_deterministic": repeat_det,
            "no_sam_parity": no_sam_parity,
            "divergence": divergence_detail,
        },
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "command": "sam",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "passed": exactness_passed,
        "preflight": preflight,
        "binary": asdict(bin_id) if bin_id else None,
        "server_info": {"health": health},
        "config": {
            "sam_k": sam_k,
            "reps": args.reps,
            "max_tokens": args.max_tokens,
            "verify_no_sam": args.verify_no_sam,
        },
        "results": results,
    }
    md = format_sam_markdown(report)
    report["markdown"] = md
    _write_outputs(report, md, args)
    return 0 if exactness_passed else 2


def _load_step5b_gates_module() -> Any:
    """Lazily loads `tests/test_d7_step5b_regression_gates.py` as a reusable module."""
    mod_name = "_phylotic_d7_step5b_regression_gates"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    gates_path = Path(__file__).resolve().parent.parent / "tests" / "test_d7_step5b_regression_gates.py"
    if not gates_path.is_file():
        raise FileNotFoundError(f"Step 5b regression gates module not found: {gates_path}")
    spec = importlib.util.spec_from_file_location(mod_name, str(gates_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to construct module spec for {gates_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def format_step5b_gates_markdown(report: dict[str, Any]) -> str:
    res = report.get("results") or {}
    gates = res.get("gates") or []
    verdict = "PASS" if report.get("passed") else "FAIL"
    lines = [
        f"## Step 5b Determinism & Parity Regression Gates — **{verdict}**",
        "",
        "| Gate | Status | Summary |",
        "|------|--------|---------|",
    ]
    for g in gates:
        st = "PASS" if g.get("passed") else "FAIL"
        lines.append(f"| `{g.get('gate', '')}` | **{st}** | {g.get('summary', '')} |")
    return "\n".join(lines)


def cmd_step5b_gates(args: argparse.Namespace) -> int:
    bin_id: BinaryIdentity | None = None
    if args.binary is not None:
        bin_id = verify_binary_sha256(args.binary, expect_sha256=args.expect_sha256, label="binary")
        print(f"[SHA256] binary {bin_id.name}: {bin_id.sha256}", flush=True)
        if args.print_sha256:
            return 0
    elif args.print_sha256:
        raise ValueError("--print-sha256 requires --binary")
    elif not args.url:
        raise ValueError("`step5b-gates` requires either --binary or --url")

    hs_targets: tuple[str, str] | None = None
    raw_hs = (args.hot_swap_targets or "").strip()
    if raw_hs:
        parts = [p.strip() for p in raw_hs.split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError("--hot-swap-targets expects two comma-separated catalog keys: modelA,modelB")
        hs_targets = (parts[0], parts[1])

    gates_mod = _load_step5b_gates_module()
    budget = StageBudget("step5b-gates", args.stage_timeout)

    if args.url:
        preflight = {"skipped": True, "mode": "attach_url"}
        health = http_get_json(f"{args.url.rstrip('/')}/health", timeout_s=min(10.0, budget.remaining_s()))
        model_id = args.model_id or health.get("model_id") or "phylotic"
        run_nonce = f"{int(time.time() * 1000) & 0xFFFFFF:06x}"
        results = gates_mod.run_gates_against_url(
            args.url,
            tag=f"{model_id}-{run_nonce}",
            model=model_id,
            max_tokens=int(args.max_tokens),
            seed=int(args.seed),
            hot_swap_targets=hs_targets,
            vram_drift_limit_mb=float(args.vram_drift_limit_mb),
            timeout_s=budget.effective_request_timeout(args.request_timeout),
        )
    else:
        preflight = run_gpu_preflight_guard(swap_url=args.swap_url, skip_gpu_guard=args.skip_gpu_guard)
        extra_env = parse_env_overrides(args.env)
        cmd = build_phylotic_server_cmd(args.binary, args)
        tmp_ctx = tempfile.TemporaryDirectory(prefix="phylotic_step5b_gates_") if args.log_dir is None else None
        try:
            log_dir = Path(args.log_dir) if args.log_dir is not None else Path(tmp_ctx.name)
            with ServerProcess(
                cmd=cmd,
                host=args.host,
                port=args.port,
                log_path=log_dir / "step5b_gates.log",
                boot_timeout_s=min(args.boot_timeout, budget.remaining_s()),
                extra_env=extra_env,
            ) as srv:
                health = srv.health_info
                model_id = args.model_id or health.get("model_id") or "phylotic"
                results = gates_mod.run_gates_against_url(
                    srv.base_url,
                    tag=model_id,
                    model=model_id,
                    max_tokens=int(args.max_tokens),
                    seed=int(args.seed),
                    hot_swap_targets=hs_targets,
                    vram_drift_limit_mb=float(args.vram_drift_limit_mb),
                    timeout_s=budget.effective_request_timeout(args.request_timeout),
                )
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    passed = bool(results.get("passed"))
    report = {
        "schema_version": SCHEMA_VERSION,
        "command": "step5b-gates",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "passed": passed,
        "preflight": preflight,
        "binary": asdict(bin_id) if bin_id else None,
        "server_info": {"health": health},
        "config": {
            "max_tokens": int(args.max_tokens),
            "seed": int(args.seed),
            "hot_swap_targets": list(hs_targets) if hs_targets else None,
            "vram_drift_limit_mb": float(args.vram_drift_limit_mb),
        },
        "results": results,
    }
    md = format_step5b_gates_markdown(report)
    report["markdown"] = md
    _write_outputs(report, md, args)
    return 0 if passed else 2


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------


def _build_common_parent() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    # Binary & SHA-256 reuse
    p.add_argument("--binary", type=Path, default=None, help="Path to phylotic-server binary")
    p.add_argument(
        "--expect-sha256",
        default=None,
        help="Assert target/candidate binary SHA-256 matches this 64-hex digest before running",
    )
    p.add_argument(
        "--print-sha256",
        action="store_true",
        help="Compute and print binary SHA-256 digest(s) and exit 0 without running benchmarks",
    )
    # Server flags (matched to src/phylotic_server.cpp)
    p.add_argument("--model", type=Path, default=None, help="Path to target .jane / .optc model file")
    p.add_argument("--model-preset", default=None, help="Phylotic --model-preset (qwen4|muse-glimmer|mistral5-nano|flash-next)")
    p.add_argument("--models-dir", type=Path, default=None, help="Phylotic --models-dir directory")
    p.add_argument("--preset", choices=["32gb", "1m", "24gb"], default=None, help="Memory tier preset (--preset)")
    p.add_argument("--24gb", dest="preset_24gb", action="store_true", help="Enable Phylotic --24gb preset")
    p.add_argument("--drafter", type=Path, default=None, help="Path to speculative drafter .jane file")
    p.add_argument("--ple-df11", type=Path, default=None, help="Path to Layer-1 DF11 PLE .bin file")
    p.add_argument("--ple-file", type=Path, default=None, help="Path to NVMe PLE .ple file")
    p.add_argument("--tokenizer", type=Path, default=None, help="Path to tokenizer.json or tekken.json")
    p.add_argument("--max-ctx", type=int, default=None, help="Server --max-ctx override")
    p.add_argument("--prefill-chunk", type=int, default=None, help="Server --prefill-chunk override")
    p.add_argument("--k8v8-only-kv", action="store_true", help="Pass --k8v8-only-kv to server")
    p.add_argument("--k4v4-only-kv", action="store_true", help="Pass --k4v4-only-kv to server")
    p.add_argument("--sam", action="store_true", help="Pass --sam to server")
    p.add_argument("--no-sam", action="store_true", help="Pass --no-sam to server")
    p.add_argument("--sam-max-k", type=int, default=None, help="Pass --sam-max-k <K> to server")
    p.add_argument("--loop-depth", type=int, choices=[1, 2, 3], default=None, help="Server --loop-depth")
    p.add_argument("--loop-dir", type=Path, default=None, help="Server --loop-dir adapter directory")
    p.add_argument("--server-arg", action="append", default=[], help="Extra verbatim argument passed to server (repeatable)")
    p.add_argument("--env", action="append", default=[], help="Shared KEY=VAL env override for server (repeatable)")
    # Connection, timeouts, logs & guards
    p.add_argument("--host", default=DEFAULT_HOST, help=f"Loopback host (default: {DEFAULT_HOST})")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Loopback port (default: {DEFAULT_PORT})")
    p.add_argument("--model-id", default="", help="Optional model ID override for /v1/chat/completions payload")
    p.add_argument("--boot-timeout", type=float, default=DEFAULT_BOOT_TIMEOUT_S, help=f"/health boot timeout in seconds (default: {DEFAULT_BOOT_TIMEOUT_S})")
    p.add_argument("--request-timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT_S, help=f"Per-request HTTP timeout in seconds (default: {DEFAULT_REQUEST_TIMEOUT_S})")
    p.add_argument("--stage-timeout", type=float, default=DEFAULT_STAGE_TIMEOUT_S, help=f"Total stage timeout in seconds (default: {DEFAULT_STAGE_TIMEOUT_S})")
    p.add_argument("--swap-url", default=DEFAULT_SWAP_URL, help=f"Swap occupancy URL (default: {DEFAULT_SWAP_URL})")
    p.add_argument("--skip-gpu-guard", action="store_true", help="Bypass single-GPU pre-flight guard (swap + competing process check)")
    p.add_argument("--log-dir", type=Path, default=None, help="Directory for file-redirected server logs (default: temp dir)")
    # Output artifacts
    p.add_argument("--out-json", type=Path, default=None, help="Write machine-readable JSON scorecard to this path")
    p.add_argument("--out-md", type=Path, default=None, help="Write Markdown summary table to this path")
    return p


def build_arg_parser() -> argparse.ArgumentParser:
    common = _build_common_parent()
    ap = argparse.ArgumentParser(
        prog="bench_paired_v2.py",
        description="Canonical Phylotic Paired A/B, Warm-TTFT, Depth-Panel & SAM K=63 Benchmark Harness",
    )
    ap.add_argument("--binary", type=Path, default=None, help="Binary path for top-level --print-sha256 / --expect-sha256 check")
    ap.add_argument("--expect-sha256", default=None, help="Expected 64-hex SHA-256 digest for top-level binary check")
    ap.add_argument("--print-sha256", action="store_true", help="Print SHA-256 of --binary and exit 0")
    ap.add_argument(
        "--step5b-gates",
        action="store_true",
        help="Shorthand to invoke the `step5b-gates` subcommand against --url or --binary",
    )

    sub = ap.add_subparsers(dest="command", required=False)

    # 1) paired
    p_paired = sub.add_parser(
        "paired",
        parents=[common],
        help="Canonical CTL1 -> CAND -> CTL2 paired A/B harness with <=0.5%% drift gate and t/s, ms/r, emit/r breakdown",
    )
    p_paired.add_argument("--control", type=Path, default=None, help="Control phylotic-server binary (defaults to --binary/--candidate for env/arg A/B)")
    p_paired.add_argument("--candidate", type=Path, default=None, help="Candidate phylotic-server binary (defaults to --binary)")
    p_paired.add_argument("--expect-control-sha256", default=None, help="Expected SHA-256 digest for --control binary")
    p_paired.add_argument("--control-arg", action="append", default=[], help="Extra server CLI arg for CTL1/CTL2 only (repeatable)")
    p_paired.add_argument("--candidate-arg", action="append", default=[], help="Extra server CLI arg for CAND only (repeatable)")
    p_paired.add_argument("--control-env", action="append", default=[], help="KEY=VAL env override for CTL1/CTL2 only (repeatable)")
    p_paired.add_argument("--candidate-env", action="append", default=[], help="KEY=VAL env override for CAND only (repeatable)")
    p_paired.add_argument("--warmup-reps", type=int, default=1, help="Warmup repetitions per pass (default: 1)")
    p_paired.add_argument("--timed-reps", type=int, default=3, help="Timed repetitions per pass (default: 3)")
    p_paired.add_argument("--max-tokens", type=int, default=256, help="Max completion tokens per request (default: 256)")
    p_paired.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    p_paired.add_argument("--top-p", type=float, default=0.95, help="Sampling top_p (default: 0.95)")
    p_paired.add_argument("--top-k", type=int, default=20, help="Sampling top_k (default: 20)")
    p_paired.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    p_paired.add_argument("--enable-thinking", action="store_true", help="Enable <think> reasoning tokens")
    p_paired.add_argument("--stream", action="store_true", help="Use SSE streaming requests")
    p_paired.add_argument("--prompt", default="", help="Custom user prompt text")
    p_paired.add_argument("--prompt-tokens", type=int, default=0, help="Optional synthetic prompt depth in tokens")
    p_paired.add_argument("--drift-threshold-pct", type=float, default=DEFAULT_DRIFT_THRESHOLD_PCT, help=f"CTL1==CTL2 max drift %% (default: {DEFAULT_DRIFT_THRESHOLD_PCT})")
    p_paired.add_argument("--drift-metric", choices=["auto", "tps", "ms_per_round", "both"], default="auto", help="Metric gated by CTL1==CTL2 drift check (default: auto)")
    p_paired.add_argument("--no-fail-on-drift", action="store_true", help="Return exit code 0 even if CTL1==CTL2 drift gate fails")
    p_paired.set_defaults(func=cmd_paired)

    # 2) warm-ttft
    p_warm = sub.add_parser(
        "warm-ttft",
        parents=[common],
        help="Short Cold TTFT (<128 tok) + canonical 2-turn warm prefix TTFT (Turn 1 cold -> Turn 2 warm + delta)",
    )
    p_warm.add_argument("--url", default="", help="Attach to an already-running server URL instead of launching --binary")
    p_warm.add_argument("--depths", default="4k", help="Comma-separated prompt depths for 2-turn warm TTFT (e.g. '1k,32k,64k'; default: 4k)")
    p_warm.add_argument("--reps", type=int, default=2, help="Measured repetitions per depth (default: 2)")
    p_warm.add_argument("--warmup-reps", type=int, default=1, help="Warmup requests before timing (default: 1)")
    p_warm.add_argument("--short-max-tokens", type=int, default=16, help="Max tokens for short cold TTFT request (default: 16)")
    p_warm.add_argument("--turn1-max-tokens", type=int, default=32, help="Max tokens for Turn 1 cold prefill reply (default: 32)")
    p_warm.add_argument("--turn2-max-tokens", type=int, default=32, help="Max tokens for Turn 2 warm delta reply (default: 32)")
    p_warm.add_argument("--exact-replay", action="store_true", help="Replay identical Turn 1 message on Turn 2 instead of appending delta turn")
    p_warm.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    p_warm.add_argument("--top-p", type=float, default=0.95, help="Sampling top_p (default: 0.95)")
    p_warm.add_argument("--top-k", type=int, default=20, help="Sampling top_k (default: 20)")
    p_warm.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    p_warm.add_argument("--enable-thinking", action="store_true", help="Enable <think> reasoning tokens")
    p_warm.add_argument("--stream", action="store_true", help="Use SSE streaming requests")
    p_warm.set_defaults(func=cmd_warm_ttft)

    # 3) depth-panel
    p_depth = sub.add_parser(
        "depth-panel",
        parents=[common],
        help="Cold prefill (pp/s), warm TTFT (ms), and decode (t/s, ms/r, emit/r) across configurable depths",
    )
    p_depth.add_argument("--url", default="", help="Attach to an already-running server URL instead of launching --binary")
    p_depth.add_argument("--depths", default="1k,32k,64k", help="Comma-separated context depths (e.g. '1k,32k,64k,256k,512k,1m')")
    p_depth.add_argument("--warmup-reps", type=int, default=1, help="Warmup requests before timing (default: 1)")
    p_depth.add_argument("--max-tokens", type=int, default=128, help="Max completion tokens per cold depth request (default: 128)")
    p_depth.add_argument("--with-needles", action="store_true", default=True, help="Embed & verify passcodes in each depth prompt (default: True)")
    p_depth.add_argument("--no-needles", dest="with_needles", action="store_false", help="Disable embedded needle verification")
    p_depth.add_argument("--cold-only", action="store_true", help="Skip Turn 2 warm TTFT probe at each depth")
    p_depth.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    p_depth.add_argument("--top-p", type=float, default=0.95, help="Sampling top_p (default: 0.95)")
    p_depth.add_argument("--top-k", type=int, default=20, help="Sampling top_k (default: 20)")
    p_depth.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    p_depth.add_argument("--enable-thinking", action="store_true", help="Enable <think> reasoning tokens")
    p_depth.add_argument("--stream", action="store_true", help="Use SSE streaming requests")
    p_depth.set_defaults(func=cmd_depth_panel)

    # 4) sam
    p_sam = sub.add_parser(
        "sam",
        parents=[common],
        help="Code-edit SAM K=63 throughput + deterministic exactness verification",
    )
    p_sam.add_argument("--url", default="", help="Attach to an already-running server URL instead of launching --binary")
    p_sam.add_argument("--sam-k", type=int, default=63, help="SAM K-limit passed via --sam-max-k (default: 63)")
    p_sam.add_argument("--reps", type=int, default=2, help="Measured code-edit repetitions (default: 2)")
    p_sam.add_argument("--warmup-reps", type=int, default=1, help="Warmup requests before timing (default: 1)")
    p_sam.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens (default: 512)")
    p_sam.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    p_sam.add_argument("--enable-thinking", action="store_true", help="Enable <think> reasoning tokens")
    p_sam.add_argument("--stream", action="store_true", help="Use SSE streaming requests")
    p_sam.add_argument("--prompt-file", type=Path, default=None, help="Optional custom code-edit prompt file")
    p_sam.add_argument("--expect-substring", action="append", default=[], help="Expected substring in output for exactness check (repeatable)")
    p_sam.add_argument("--verify-no-sam", action="store_true", help="Also run --no-sam reference pass and assert byte-exact TVD=0 parity")
    p_sam.set_defaults(func=cmd_sam)

    # 5) step5b-gates
    p_s5b = sub.add_parser(
        "step5b-gates",
        parents=[common],
        help="Run Track D D7 Step 5b regression gates (cold==warm, seed=1337, SAM isolation, optional 2x hot-swap)",
    )
    p_s5b.add_argument("--url", default="", help="Attach to an already-running server URL instead of launching --binary")
    p_s5b.add_argument("--max-tokens", type=int, default=24, help="Max completion tokens per gate probe (default: 24)")
    p_s5b.add_argument("--seed", type=int, default=1337, help="Seed for Gate 2 sampled invariance (default: 1337)")
    p_s5b.add_argument(
        "--hot-swap-targets",
        default="",
        help="Optional 'modelA,modelB' catalog keys to also execute Gate 4 (2x hot-swap VRAM leak check)",
    )
    p_s5b.add_argument(
        "--vram-drift-limit-mb",
        type=float,
        default=4.0,
        help="Max allowed steady-state VRAM drift in MiB across 2x hot-swap (default: 4.0)",
    )
    p_s5b.set_defaults(func=cmd_step5b_gates)

    return ap


def _normalize_argv(argv: list[str] | None) -> list[str]:
    raw = list(sys.argv[1:] if argv is None else argv)
    known_cmds = {"paired", "warm-ttft", "depth-panel", "sam", "step5b-gates"}
    if "--step5b-gates" in raw:
        # Check only whether the first positional command token (skipping known global flag values) is a subcommand.
        first_pos: str | None = None
        i = 0
        while i < len(raw):
            tok = raw[i]
            if tok == "--step5b-gates":
                i += 1
                continue
            if tok in ("--binary", "--expect-sha256"):
                i += 2
                continue
            if tok.startswith("-"):
                i += 1
                continue
            first_pos = tok
            break
        if first_pos not in known_cmds:
            rest = [tok for tok in raw if tok != "--step5b-gates"]
            return ["step5b-gates", *rest]
    return raw


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(_normalize_argv(argv))

    if args.command is None:
        if args.print_sha256 or args.expect_sha256:
            if args.binary is None:
                ap.error("--binary is required with --print-sha256 / --expect-sha256 when no subcommand is given")
            try:
                bid = verify_binary_sha256(args.binary, expect_sha256=args.expect_sha256, label="binary")
            except (FileNotFoundError, ValueError) as exc:
                print(f"[FAIL] {exc}", file=sys.stderr, flush=True)
                return 1
            print(f"{bid.sha256}  {bid.path} ({bid.size_bytes} bytes)", flush=True)
            return 0
        ap.print_help()
        return 0

    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, RuntimeError, TimeoutError, urllib.error.URLError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
