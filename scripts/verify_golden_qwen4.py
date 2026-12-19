#!/usr/bin/env python3
"""Portable paired L3/L4 Golden Regression & Parity Harness for Phylotic Qwen4-35B-A3B-MDD.

Runs paired `CTL1 -> CAND -> CTL2` (or single-candidate mode when `--control` is omitted) against
locked golden protocol & acceptance ceilings in `tests/golden/qwen4_35b_golden.json`.

Key reliability & safety properties:
  - Single-GPU conflict guard via `http://127.0.0.1:8090/running` (gracefully handles
    `ConnectionRefusedError` / `URLError` when no local swap daemon is running; `--skip-swap-check`
    to bypass explicitly).
  - Server stdout/stderr redirected strictly to log files (prevents Windows 4 KB pipe deadlocks).
  - `/health` readiness polling with configurable timeout + guaranteed subprocess termination in
    `finally:` (graceful terminate -> kill fallback).
  - Anti-flake parity protocol (P1-6): asserts `CTL1 == CTL2` per canonical prompt first.
    Prompts that drift across identical-binary restarts are downgraded to `WARN` rather than
    causing flaky false-fails; restart-deterministic prompts (`CTL1 == CTL2`) hard-fail on any
    `CAND != CTL1` or committed digest mismatch, printing the exact first-divergence token index
    and prefix match length. Also verifies same-server/same-KV parity (cold vs warm prefix hit).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_GOLDEN_PATH = Path(__file__).resolve().parent.parent / "tests" / "golden" / "qwen4_35b_golden.json"


def check_swap_running(url: str = "http://127.0.0.1:8090/running", timeout_s: float = 2.0) -> None:
    """Checks that no competing GPU model is active on the local swap daemon."""
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
    except (urllib.error.URLError, ConnectionRefusedError, TimeoutError, OSError):
        # Swap daemon not running — safe to proceed.
        return
    if not raw:
        return
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return
    running = data.get("running", data) if isinstance(data, dict) else data
    if running:
        raise RuntimeError(
            f"Refusing to run GPU benchmark while competing model(s) are active at {url}: {running}. "
            f"Unload active models first or pass --skip-swap-check."
        )


def first_token_divergence(a: str, b: str) -> tuple[int, int, str, str]:
    """Returns (first_div_tok_idx, common_prefix_chars, snippet_a, snippet_b)."""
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
    snip_a = a[lo : common_chars + 48]
    snip_b = b[lo : common_chars + 48]
    return div_tok, common_chars, snip_a, snip_b


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def http_get_json(url: str, timeout_s: float = 5.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_chat(
    port: int,
    payload: dict[str, Any],
    timeout_s: float = 300.0,
) -> tuple[str, dict[str, Any], float]:
    """Sends POST /v1/chat/completions (streaming or non-streaming).

    Returns (combined_output_text, timings_dict, wall_ms).
    """
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    if payload.get("stream", False):
        pieces: list[str] = []
        timings: dict[str, Any] = {}
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if data_s == "[DONE]":
                    break
                try:
                    ev = json.loads(data_s)
                except json.JSONDecodeError:
                    continue
                if isinstance(ev.get("timings"), dict):
                    timings = ev["timings"]
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if isinstance(delta.get("reasoning_content"), str):
                        pieces.append(delta["reasoning_content"])
                    if isinstance(delta.get("content"), str):
                        pieces.append(delta["content"])
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if not timings:
            try:
                st = http_get_json(f"http://127.0.0.1:{port}/v1/status", timeout_s=5.0)
                if isinstance(st.get("last_timings"), dict):
                    timings = st["last_timings"]
            except Exception:
                pass
        return "".join(pieces), timings, wall_ms

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    choices = obj.get("choices") or []
    text = ""
    if choices:
        msg = choices[0].get("message") or {}
        rc = msg.get("reasoning_content") or ""
        ct = msg.get("content") or ""
        text = (rc + ct) if rc else ct
    timings = obj.get("timings") if isinstance(obj.get("timings"), dict) else {}
    return text, timings, wall_ms


class PhyloticServerProc:
    """Manages a phylotic-server subprocess with file-backed logs and guaranteed `finally:` cleanup."""

    def __init__(
        self,
        binary: Path,
        args: list[str],
        port: int,
        log_path: Path,
        health_timeout_s: float = 180.0,
        extra_env: dict[str, str] | None = None,
    ):
        self.binary = binary
        self.args = args
        self.port = port
        self.log_path = log_path
        self.health_timeout_s = health_timeout_s
        self.extra_env = extra_env or {}
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_fh = None

    def _tail_log(self, max_lines: int = 40) -> str:
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[-max_lines:])
        except OSError:
            return "<log unavailable>"

    def __enter__(self) -> "PhyloticServerProc":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = self.log_path.open("wb")
        env = os.environ.copy()
        env.update(self.extra_env)
        cmd = [str(self.binary), *self.args]
        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            env=env,
        )
        deadline = time.monotonic() + self.health_timeout_s
        health_url = f"http://127.0.0.1:{self.port}/health"
        while time.monotonic() < deadline:
            rc = self._proc.poll()
            if rc is not None:
                self._cleanup()
                raise RuntimeError(
                    f"Server {self.binary.name} exited early (code={rc}) before /health ready.\n"
                    f"--- Last log lines ({self.log_path}) ---\n{self._tail_log()}"
                )
            try:
                h = http_get_json(health_url, timeout_s=2.0)
                if h.get("status") == "ok":
                    return self
            except Exception:
                pass
            time.sleep(0.5)
        self._cleanup()
        raise TimeoutError(
            f"Server {self.binary.name} did not become healthy on port {self.port} within {self.health_timeout_s}s.\n"
            f"--- Last log lines ({self.log_path}) ---\n{self._tail_log()}"
        )

    def _cleanup(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=5.0)
                except Exception:
                    try:
                        self._proc.kill()
                        self._proc.wait(timeout=5.0)
                    except Exception:
                        pass
            self._proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def __exit__(self, exc_type, exc, tb) -> None:
        self._cleanup()


def build_filler_prompt(target_tokens: int, needles: list[dict[str, Any]], question: str) -> str:
    """Constructs a deterministic long-context needle-in-a-haystack prompt (~target_tokens)."""
    # ~30 Qwen4 BPE tokens per line of neutral telemetry log filler
    unit = "Telemetry log entry: subsystem nominal, thermal margin steady, bus checksum verified, cycle counter advancing cleanly.\n"
    n_lines = max(32, int(target_tokens // 30))
    lines = [f"[{i:06d}] {unit}" for i in range(n_lines)]
    for nd in needles:
        idx = max(0, min(n_lines - 1, int(round(float(nd["position_frac"]) * n_lines))))
        lines[idx] = f"[{idx:06d}] IMPORTANT RECORD: {nd['fact']}\n"
    return "".join(lines) + "\nQuestion: " + question


@dataclass
class RunResult:
    label: str
    parity: dict[str, dict[str, Any]] = field(default_factory=dict)
    same_server_parity_ok: bool = True
    plain_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    dmtp_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    prefill_metrics: dict[str, Any] = field(default_factory=dict)
    peak_vram_gib: float = 0.0


def build_server_args(
    *,
    model: Path,
    tokenizer: Path,
    port: int,
    suite_mode: str,
    golden: dict[str, Any],
    ple_df11: Path | None = None,
    drafter: Path | None = None,
) -> list[str]:
    base_flags = list(golden["protocol"]["server_flags"].get(suite_mode, ["--max-ctx", "16384"]))
    args = [
        "--model", str(model),
        "--tokenizer", str(tokenizer),
        "--host", "127.0.0.1",
        "--port", str(port),
        *base_flags,
    ]
    if ple_df11 is not None:
        args.extend(["--ple-df11", str(ple_df11)])
    if drafter is not None and suite_mode == "dmtp":
        args.extend(["--drafter", str(drafter)])
    return args


def query_vram_gib(port: int) -> float:
    try:
        tel = http_get_json(f"http://127.0.0.1:{port}/v1/telemetry", timeout_s=5.0)
        used_mib = float(tel.get("vram_used_mib", 0.0))
        return used_mib / 1024.0
    except Exception:
        return 0.0


def execute_suite_on_binary(
    *,
    label: str,
    binary: Path,
    model: Path,
    tokenizer: Path,
    port: int,
    suite: str,
    golden: dict[str, Any],
    log_dir: Path,
    ple_df11: Path | None = None,
    drafter: Path | None = None,
    check_same_server_parity: bool = False,
) -> RunResult:
    res = RunResult(label=label)
    model_id = golden.get("model_id", "Qwen4-35B-A3B-MDD")
    proto = golden["protocol"]
    warmup_reps = int(proto.get("warmup_reps", 1))
    timed_reps = int(proto.get("timed_reps", 3))
    health_to = float(proto.get("health_timeout_s", 180))
    req_to = float(proto.get("request_timeout_s", 300))

    run_plain = suite in ("plain", "all")
    run_dmtp = suite in ("dmtp", "all")
    run_prefill = suite in ("prefill", "all")

    if run_plain:
        args = build_server_args(
            model=model, tokenizer=tokenizer, port=port, suite_mode="plain",
            golden=golden, ple_df11=ple_df11, drafter=None,
        )
        with PhyloticServerProc(binary, args, port, log_dir / f"{label}_plain.log", health_timeout_s=health_to):
            # 1) Canonical greedy parity prompts
            for p_spec in golden.get("parity_prompts", []):
                pid = p_spec["id"]
                payload = {
                    "model": model_id,
                    "messages": p_spec["messages"],
                    "max_tokens": int(p_spec["max_tokens"]),
                    "temperature": float(p_spec.get("temperature", 0.0)),
                    "top_k": int(p_spec.get("top_k", 1)),
                    "top_p": float(p_spec.get("top_p", 1.0)),
                    "seed": int(p_spec.get("seed", 42)),
                    "enable_thinking": bool(p_spec.get("enable_thinking", False)),
                    "stream": False,
                }
                text, timings, _ = http_post_chat(port, payload, timeout_s=req_to)
                res.parity[pid] = {
                    "text": text,
                    "sha256": sha256_text(text),
                    "predicted_n": int(timings.get("predicted_n", 0)),
                }
                if check_same_server_parity and pid == "count":
                    # Same-server / same-KV warm prefix-cache hit parity check
                    text2, _, _ = http_post_chat(port, payload, timeout_s=req_to)
                    if text2 != text:
                        res.same_server_parity_ok = False

            # 2) Plain T=1 throughput reps (warmup + timed median)
            for case in golden["perf_cases"]["plain_t1"]:
                cid = case["id"]
                us_list: list[float] = []
                tps_list: list[float] = []
                for rep in range(warmup_reps + timed_reps):
                    # Keep prompt stable across reps so warmup rep 0 populates prefix cache and timed reps measure
                    # steady-state T=1 decode without background prefix-snapshot D2H archive overhead.
                    payload = {
                        "model": model_id,
                        "messages": [{"role": "user", "content": case["prompt"]}],
                        "max_tokens": int(case["max_tokens"]),
                        "temperature": float(case["temperature"]),
                        "top_k": int(case["top_k"]),
                        "top_p": float(case["top_p"]),
                        "seed": int(case["seed"]) + rep,
                        "enable_thinking": bool(case.get("enable_thinking", True)),
                        "stream": bool(case.get("stream", False)),
                    }
                    _, timings, _ = http_post_chat(port, payload, timeout_s=req_to)
                    tps = float(timings.get("predicted_per_second", 0.0))
                    if rep >= warmup_reps and tps > 0.0:
                        tps_list.append(tps)
                        us_list.append(1e6 / tps)
                res.plain_metrics[cid] = {
                    "median_us_per_tok": statistics.median(us_list) if us_list else 0.0,
                    "median_tok_per_s": statistics.median(tps_list) if tps_list else 0.0,
                    "samples_tok_per_s": tps_list,
                }
            res.peak_vram_gib = max(res.peak_vram_gib, query_vram_gib(port))

    if run_dmtp:
        if drafter is None:
            raise ValueError("--drafter is required when running --suite dmtp or --suite all")
        args = build_server_args(
            model=model, tokenizer=tokenizer, port=port, suite_mode="dmtp",
            golden=golden, ple_df11=ple_df11, drafter=drafter,
        )
        with PhyloticServerProc(binary, args, port, log_dir / f"{label}_dmtp.log", health_timeout_s=health_to):
            for case in golden["perf_cases"]["dmtp"]:
                cid = case["id"]
                ms_rd_list: list[float] = []
                tps_list = []
                prompt_text = build_filler_prompt(int(case.get("target_prompt_tokens", 1024)), [], case["prompt_seed_text"])
                for rep in range(warmup_reps + timed_reps):
                    payload = {
                        "model": model_id,
                        "messages": [{"role": "user", "content": f"[dmtp-rep-{rep}] " + prompt_text}],
                        "max_tokens": int(case["max_tokens"]),
                        "temperature": float(case["temperature"]),
                        "top_k": int(case["top_k"]),
                        "top_p": float(case["top_p"]),
                        "seed": int(case["seed"]),
                        "enable_thinking": bool(case.get("enable_thinking", False)),
                        "stream": False,
                    }
                    _, timings, _ = http_post_chat(port, payload, timeout_s=req_to)
                    ms_rd = float(timings.get("ms_per_round", 0.0))
                    tps = float(timings.get("predicted_per_second", 0.0))
                    if rep >= warmup_reps:
                        if ms_rd > 0.0:
                            ms_rd_list.append(ms_rd)
                        if tps > 0.0:
                            tps_list.append(tps)
                res.dmtp_metrics[cid] = {
                    "median_ms_per_round": statistics.median(ms_rd_list) if ms_rd_list else 0.0,
                    "median_tok_per_s": statistics.median(tps_list) if tps_list else 0.0,
                }
            res.peak_vram_gib = max(res.peak_vram_gib, query_vram_gib(port))

    if run_prefill:
        pf = golden["perf_cases"]["prefill_88k"]
        args = build_server_args(
            model=model, tokenizer=tokenizer, port=port, suite_mode="prefill",
            golden=golden, ple_df11=ple_df11, drafter=None,
        )
        with PhyloticServerProc(binary, args, port, log_dir / f"{label}_prefill.log", health_timeout_s=health_to):
            prompt = build_filler_prompt(int(pf["target_prompt_tokens"]), pf["needles"], pf["question"])
            payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": int(pf["max_tokens"]),
                "temperature": float(pf["temperature"]),
                "top_k": int(pf["top_k"]),
                "top_p": float(pf["top_p"]),
                "seed": int(pf["seed"]),
                "enable_thinking": bool(pf.get("enable_thinking", False)),
                "stream": False,
            }
            text, timings, _ = http_post_chat(port, payload, timeout_s=req_to)
            passed_needles = sum(1 for nd in pf["needles"] if nd["expected"] in text)
            res.prefill_metrics = {
                "prompt_n": int(timings.get("prompt_n", 0)),
                "prompt_per_second": float(timings.get("prompt_per_second", 0.0)),
                "needles_passed": passed_needles,
                "total_needles": len(pf["needles"]),
            }
            res.peak_vram_gib = max(res.peak_vram_gib, query_vram_gib(port))

    return res


def evaluate_scorecard(
    golden: dict[str, Any],
    cand: RunResult,
    ctl1: RunResult | None,
    ctl2: RunResult | None,
    suite: str,
) -> tuple[bool, list[str], list[str]]:
    """Evaluates parity (P1-6 anti-flake) and performance ceilings. Returns (ok, failures, warnings)."""
    failures: list[str] = []
    warnings: list[str] = []
    thr = golden["thresholds"]

    # 1) Same-server / same-KV parity check
    if not cand.same_server_parity_ok:
        failures.append("CAND failed same-server/same-KV warm prefix-cache parity on prompt 'count'")

    # 2) Anti-flake CTL1 == CTL2 parity protocol (P1-6)
    for p_spec in golden.get("parity_prompts", []):
        pid = p_spec["id"]
        if pid not in cand.parity:
            continue
        c_txt = cand.parity[pid]["text"]
        c_sha = cand.parity[pid]["sha256"]
        committed_sha = p_spec.get("expected_sha256")

        if ctl1 is not None and ctl2 is not None and pid in ctl1.parity and pid in ctl2.parity:
            t1 = ctl1.parity[pid]["text"]
            t2 = ctl2.parity[pid]["text"]
            if t1 != t2:
                div_i, pref_c, sa, sb = first_token_divergence(t1, t2)
                warnings.append(
                    f"[PARITY WARN] prompt='{pid}' is restart-unstable on control (CTL1 != CTL2 at tok {div_i}, "
                    f"prefix={pref_c} chars); downgrading cross-restart digest check to WARN"
                )
            else:
                # Restart-deterministic prompt -> hard-fail on any divergence!
                if c_txt != t1:
                    div_i, pref_c, sa, sb = first_token_divergence(t1, c_txt)
                    failures.append(
                        f"[PARITY FAIL] prompt='{pid}' CAND != CTL1/CTL2 (first divergence tok={div_i}, "
                        f"prefix_chars={pref_c}, ctl={sa!r}, cand={sb!r})"
                    )
                if committed_sha and c_sha != committed_sha:
                    failures.append(
                        f"[DIGEST FAIL] prompt='{pid}' CAND sha256={c_sha[:16]} != golden={committed_sha[:16]}"
                    )
        elif committed_sha and c_sha != committed_sha:
            failures.append(
                f"[DIGEST FAIL] prompt='{pid}' CAND sha256={c_sha[:16]} != golden={committed_sha[:16]}"
            )

    # 3) Plain T=1 thresholds + paired regression ceiling
    if suite in ("plain", "all"):
        pt = thr["plain_t1"]
        checks = [
            ("t0_ns", pt["t0_ns_max_us_per_tok"], pt["t0_ns_min_tok_per_s"]),
            ("t1_ns", pt["t1_ns_max_us_per_tok"], pt["t1_ns_min_tok_per_s"]),
            ("t0_sse", pt["t0_sse_max_us_per_tok"], pt["t0_sse_min_tok_per_s"]),
        ]
        max_reg = float(pt.get("paired_cand_vs_ctl_max_regression_pct", 1.5))
        for cid, max_us, min_tps in checks:
            m = cand.plain_metrics.get(cid)
            if not m or m["median_tok_per_s"] <= 0.0:
                failures.append(f"[PLAIN FAIL] missing/zero timing for '{cid}'")
                continue
            if m["median_us_per_tok"] > max_us:
                failures.append(
                    f"[PLAIN FAIL] {cid}: {m['median_us_per_tok']:.1f} us/tok > ceiling {max_us:.1f} us/tok "
                    f"({m['median_tok_per_s']:.1f} t/s < {min_tps:.1f} t/s)"
                )
            if ctl1 and ctl2 and cid in ctl1.plain_metrics and cid in ctl2.plain_metrics:
                ctl_us = 0.5 * (ctl1.plain_metrics[cid]["median_us_per_tok"] + ctl2.plain_metrics[cid]["median_us_per_tok"])
                if ctl_us > 0.0:
                    reg_pct = 100.0 * (m["median_us_per_tok"] - ctl_us) / ctl_us
                    if reg_pct > max_reg:
                        failures.append(
                            f"[PAIRED FAIL] {cid}: CAND {m['median_us_per_tok']:.1f} us/tok vs CTL avg {ctl_us:.1f} us/tok "
                            f"(+{reg_pct:.2f}% > +{max_reg:.2f}% ceiling)"
                        )

    # 4) DMTP thresholds + paired regression ceiling
    if suite in ("dmtp", "all"):
        dt = thr["dmtp_5l_1k_k8v8"]
        max_dmtp_reg = float(dt.get("paired_cand_vs_ctl_max_regression_pct", 2.0))
        m = cand.dmtp_metrics.get("dmtp_1k_default")
        if not m or float(m.get("median_ms_per_round", 0.0)) <= 0.0:
            failures.append("[DMTP FAIL] missing/zero timing for 'dmtp_1k_default'")
        else:
            cand_ms = float(m["median_ms_per_round"])
            if cand_ms > dt["default_tau_max_ms_per_round"]:
                failures.append(
                    f"[DMTP FAIL] default_tau: {cand_ms:.3f} ms/r > {dt['default_tau_max_ms_per_round']:.3f} ms/r"
                )
            if ctl1 and ctl2 and "dmtp_1k_default" in ctl1.dmtp_metrics and "dmtp_1k_default" in ctl2.dmtp_metrics:
                c1_ms = float(ctl1.dmtp_metrics["dmtp_1k_default"].get("median_ms_per_round", 0.0))
                c2_ms = float(ctl2.dmtp_metrics["dmtp_1k_default"].get("median_ms_per_round", 0.0))
                ctl_ms = 0.5 * (c1_ms + c2_ms)
                if ctl_ms > 0.0:
                    reg_pct = 100.0 * (cand_ms - ctl_ms) / ctl_ms
                    if reg_pct > max_dmtp_reg:
                        failures.append(
                            f"[PAIRED DMTP FAIL] dmtp_1k_default: CAND {cand_ms:.3f} ms/r vs CTL avg {ctl_ms:.3f} ms/r "
                            f"(+{reg_pct:.2f}% > +{max_dmtp_reg:.2f}% ceiling)"
                        )

    # 5) 88.8K cold prefill thresholds
    if suite in ("prefill", "all"):
        pf_t = thr["prefill_88k_cold"]
        if not cand.prefill_metrics or float(cand.prefill_metrics.get("prompt_per_second", 0.0)) <= 0.0:
            failures.append("[PREFILL FAIL] missing/zero timing for 'prefill_88k_cold'")
        else:
            pps = float(cand.prefill_metrics.get("prompt_per_second", 0.0))
            needles_ok = int(cand.prefill_metrics.get("needles_passed", 0))
            if pps < pf_t["min_prompt_per_second"]:
                failures.append(f"[PREFILL FAIL] {pps:.1f} pp/s < {pf_t['min_prompt_per_second']:.1f} pp/s")
            if needles_ok < pf_t["min_needles_passed"]:
                failures.append(f"[PREFILL FAIL] needles {needles_ok}/{pf_t['total_needles']} < {pf_t['min_needles_passed']}")

    # 6) Peak VRAM ceiling
    max_vram = float(thr["long_ctx"]["peak_vram_max_gib"])
    if cand.peak_vram_gib > max_vram:
        failures.append(f"[VRAM FAIL] peak {cand.peak_vram_gib:.2f} GiB > {max_vram:.2f} GiB")

    return len(failures) == 0, failures, warnings


def run_self_test(golden_path: Path) -> None:
    """Pure-CPU unit tests for anti-flake CTL1==CTL2 parity, divergence reporting, and threshold checks."""
    golden = json.loads(golden_path.read_text(encoding="utf-8"))

    # 1) check_swap_running gracefully ignores ConnectionRefused on closed port
    check_swap_running(url="http://127.0.0.1:1/running", timeout_s=0.5)

    # 2) first_token_divergence reports exact token index
    div_i, pref_c, _, _ = first_token_divergence("one two three four", "one two FIVE four")
    assert div_i == 2 and pref_c == 8, f"Unexpected divergence: {div_i}, {pref_c}"

    def _mk_run(label: str, count_txt: str, us_t0: float = 2255.0, same_srv: bool = True) -> RunResult:
        return RunResult(
            label=label,
            parity={
                "count": {"text": count_txt, "sha256": sha256_text(count_txt), "predicted_n": 10},
                "42": {"text": "Answer 42", "sha256": sha256_text("Answer 42"), "predicted_n": 5},
                "1k": {"text": "Summary", "sha256": sha256_text("Summary"), "predicted_n": 5},
            },
            same_server_parity_ok=same_srv,
            plain_metrics={
                "t0_ns": {"median_us_per_tok": us_t0, "median_tok_per_s": 1e6 / us_t0},
                "t1_ns": {"median_us_per_tok": 2270.0, "median_tok_per_s": 1e6 / 2270.0},
                "t0_sse": {"median_us_per_tok": 2255.0, "median_tok_per_s": 1e6 / 2255.0},
            },
            peak_vram_gib=25.0,
        )

    # Use a synthetic copy of parity_prompts with mock digest matching "1 2 3" so committed real digests never break unit tests.
    test_golden = json.loads(json.dumps(golden))
    for pp in test_golden.get("parity_prompts", []):
        pp["expected_sha256"] = sha256_text("1 2 3") if pp["id"] == "count" else None

    # 3) Clean paired pass
    ok, fails, warns = evaluate_scorecard(
        test_golden, _mk_run("cand", "1 2 3"), _mk_run("ctl1", "1 2 3"), _mk_run("ctl2", "1 2 3"), "plain"
    )
    assert ok and not fails and not warns, f"Expected clean pass: fails={fails}, warns={warns}"

    # 4) Restart-deterministic prompt divergence hard-fails with first divergence token index
    ok, fails, _ = evaluate_scorecard(
        test_golden, _mk_run("cand", "1 2 9"), _mk_run("ctl1", "1 2 3"), _mk_run("ctl2", "1 2 3"), "plain"
    )
    assert not ok and any("first divergence tok=2" in f for f in fails), f"Expected divergence fail: {fails}"

    # 5) Restart-unstable control (CTL1 != CTL2) downgrades to WARN rather than false-fail
    ok, fails, warns = evaluate_scorecard(
        test_golden, _mk_run("cand", "1 2 9"), _mk_run("ctl1", "1 2 3"), _mk_run("ctl2", "1 2 4"), "plain"
    )
    assert ok and not fails and any("PARITY WARN" in w for w in warns), f"Expected WARN downgrade: {fails}, {warns}"

    # 6) Same-server/same-KV parity failure hard-fails
    ok, fails, _ = evaluate_scorecard(
        test_golden, _mk_run("cand", "1 2 3", same_srv=False), _mk_run("ctl1", "1 2 3"), _mk_run("ctl2", "1 2 3"), "plain"
    )
    assert not ok and any("same-server/same-KV" in f for f in fails), f"Expected same-server fail: {fails}"

    # 7) Latency regression ceiling hard-fails
    ok, fails, _ = evaluate_scorecard(
        test_golden, _mk_run("cand", "1 2 3", us_t0=2350.0), _mk_run("ctl1", "1 2 3"), _mk_run("ctl2", "1 2 3"), "plain"
    )
    assert not ok and any("PLAIN FAIL" in f for f in fails) and any("PAIRED FAIL" in f for f in fails), f"Expected latency fail: {fails}"

    # 8) DMTP zero/missing timing MUST fail hard (no false-green!)
    dmtp_zero = RunResult(label="cand", dmtp_metrics={"dmtp_1k_default": {"median_ms_per_round": 0.0, "median_tok_per_s": 0.0}})
    ok, fails, _ = evaluate_scorecard(golden, dmtp_zero, None, None, "dmtp")
    assert not ok and any("DMTP FAIL" in f for f in fails), f"Expected DMTP zero-timing fail: {fails}"

    dmtp_missing = RunResult(label="cand", dmtp_metrics={})
    ok, fails, _ = evaluate_scorecard(golden, dmtp_missing, None, None, "dmtp")
    assert not ok and any("DMTP FAIL" in f for f in fails), f"Expected DMTP missing fail: {fails}"

    # 9) DMTP paired regression > 2.0% MUST fail hard even when below absolute 4.65 ms/r ceiling
    dmtp_ctl1 = RunResult(label="ctl1", dmtp_metrics={"dmtp_1k_default": {"median_ms_per_round": 4.20, "median_tok_per_s": 900.0}})
    dmtp_ctl2 = RunResult(label="ctl2", dmtp_metrics={"dmtp_1k_default": {"median_ms_per_round": 4.20, "median_tok_per_s": 900.0}})
    dmtp_reg = RunResult(label="cand", dmtp_metrics={"dmtp_1k_default": {"median_ms_per_round": 4.35, "median_tok_per_s": 870.0}})
    ok, fails, _ = evaluate_scorecard(golden, dmtp_reg, dmtp_ctl1, dmtp_ctl2, "dmtp")
    assert not ok and any("PAIRED DMTP FAIL" in f for f in fails), f"Expected DMTP paired regression fail: {fails}"

    # 10) DMTP clean paired pass
    dmtp_ok = RunResult(label="cand", dmtp_metrics={"dmtp_1k_default": {"median_ms_per_round": 4.22, "median_tok_per_s": 895.0}})
    ok, fails, _ = evaluate_scorecard(golden, dmtp_ok, dmtp_ctl1, dmtp_ctl2, "dmtp")
    assert ok and not fails, f"Expected clean DMTP pass: {fails}"

    print("[PASS] verify_golden_qwen4.py --self-test OK (10/10 parity + anti-flake + plain/DMTP threshold checks)", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Paired CTL1 -> CAND -> CTL2 L3/L4 Golden Verification Harness for Qwen4-35B-A3B-MDD"
    )
    ap.add_argument("--candidate", type=Path, default=None, help="Path to candidate phylotic-server executable")
    ap.add_argument("--control", type=Path, default=None, help="Path to immutable golden control executable (enables paired CTL1->CAND->CTL2)")
    ap.add_argument("--model", type=Path, default=None, help="Path to target .jane / .optc model file")
    ap.add_argument("--ple-df11", type=Path, default=None, help="Optional path to Layer-1 PLE DFloat11 file")
    ap.add_argument("--tokenizer", type=Path, default=None, help="Path to tokenizer.json")
    ap.add_argument("--drafter", type=Path, default=None, help="Optional path to DMTP drafter .jane/.optc (required for --suite dmtp|all)")
    ap.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH, help="Path to golden scorecard JSON")
    ap.add_argument("--port", type=int, default=8191, help="Loopback server port (default: 8191)")
    ap.add_argument("--suite", choices=["plain", "dmtp", "prefill", "all"], default="plain", help="Benchmark suite to execute")
    ap.add_argument("--skip-swap-check", action="store_true", help="Skip http://127.0.0.1:8090/running GPU occupancy check")
    ap.add_argument("--log-dir", type=Path, default=None, help="Directory for server stdout/stderr logs (default: temp dir)")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to write structured JSON verification report")
    ap.add_argument("--record-digests", action="store_true", help="Print restart-verified CTL1==CTL2 greedy SHA-256 digests")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU unit tests on parity & threshold logic and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        run_self_test(args.golden)
        return 0

    if args.candidate is None or args.model is None or args.tokenizer is None:
        ap.error("--candidate, --model, and --tokenizer are required unless --self-test is passed")

    golden = json.loads(args.golden.read_text(encoding="utf-8"))
    if not args.skip_swap_check:
        check_swap_running()

    tmp_ctx = tempfile.TemporaryDirectory(prefix="phylotic_golden_") if args.log_dir is None else None
    try:
        log_dir = args.log_dir if args.log_dir is not None else Path(tmp_ctx.name)
        log_dir.mkdir(parents=True, exist_ok=True)

        ctl1: RunResult | None = None
        ctl2: RunResult | None = None

        if args.control is not None:
            print(f"[GOLDEN] Pass 1/3: CTL1 ({args.control.name}) suite={args.suite} port={args.port}", flush=True)
            ctl1 = execute_suite_on_binary(
                label="ctl1", binary=args.control, model=args.model, tokenizer=args.tokenizer,
                port=args.port, suite=args.suite, golden=golden, log_dir=log_dir,
                ple_df11=args.ple_df11, drafter=args.drafter,
            )

        print(f"[GOLDEN] Pass {'2/3' if args.control else '1/1'}: CAND ({args.candidate.name}) suite={args.suite} port={args.port}", flush=True)
        cand = execute_suite_on_binary(
            label="cand", binary=args.candidate, model=args.model, tokenizer=args.tokenizer,
            port=args.port, suite=args.suite, golden=golden, log_dir=log_dir,
            ple_df11=args.ple_df11, drafter=args.drafter, check_same_server_parity=True,
        )

        if args.control is not None:
            print(f"[GOLDEN] Pass 3/3: CTL2 ({args.control.name}) suite={args.suite} port={args.port}", flush=True)
            ctl2 = execute_suite_on_binary(
                label="ctl2", binary=args.control, model=args.model, tokenizer=args.tokenizer,
                port=args.port, suite=args.suite, golden=golden, log_dir=log_dir,
                ple_df11=args.ple_df11, drafter=args.drafter,
            )

        ok, failures, warnings = evaluate_scorecard(golden, cand, ctl1, ctl2, args.suite)

        if args.record_digests:
            print("\n=== Restart-Verified Greedy Digests ===")
            for pid, pinfo in cand.parity.items():
                det = (ctl1 is not None and ctl2 is not None and ctl1.parity.get(pid, {}).get("text") == ctl2.parity.get(pid, {}).get("text"))
                print(f"  {pid}: sha256={pinfo['sha256']} ctl1_eq_ctl2={det}")

        for w in warnings:
            print(w, flush=True)
        for f in failures:
            print(f, file=sys.stderr, flush=True)

        report = {
            "passed": ok,
            "suite": args.suite,
            "baseline_tag": golden.get("baseline_tag"),
            "candidate": str(args.candidate),
            "control": str(args.control) if args.control else None,
            "cand_plain": cand.plain_metrics,
            "cand_dmtp": cand.dmtp_metrics,
            "cand_prefill": cand.prefill_metrics,
            "cand_peak_vram_gib": cand.peak_vram_gib,
            "warnings": warnings,
            "failures": failures,
        }
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        if ok:
            print(f"[PASS] Golden scorecard verification PASSED (suite={args.suite}, warnings={len(warnings)})", flush=True)
            return 0
        print(f"[FAIL] Golden scorecard verification FAILED ({len(failures)} failure(s))", file=sys.stderr, flush=True)
        return 1
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
